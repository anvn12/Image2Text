"""LaDiC: sinh caption bằng khuếch tán trên không gian embedding của BERT.

Viết lại phần suy luận của https://github.com/wangyuchi369/LaDiC (Wang et al., NAACL 2024),
nạp trọng số do tác giả công bố. Tên các module giữ theo checkpoint.

Bản này theo đúng coco_eval.py của tác giả, vốn khác paper ở ba điểm:
- Text decoder: paper dùng 6 lớp trên của BERT; trong code, `BertHighEncoder` bỏ qua mọi lớp nên
  chỉ còn `lm_head`.
- Lịch nhiễu: paper ghi cosine, code mặc định tuyến tính.
- Back & Refine: có trong code nhưng bị tắt (`flag = False`).
"""

import itertools
import math
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import Tensor, nn
from transformers import AutoTokenizer

from captioning.core import CaptionResult, Runtime

WEIGHTS_DRIVE_ID = "1oJptCY4oGkMP-LSTIgfx0mFJfMDpH0uG"
STATS_URL = (
    "https://raw.githubusercontent.com/wangyuchi369/LaDiC/"
    "ab64b96267b42a941c0b9ac511f3411aec26338e/datasets/{name}_emb_split.pickle"
)
CACHE_DIR = Path(os.environ.get("IMAGE2TEXT_CACHE", Path.home() / ".cache" / "image2text"))

IMAGE_SIZE = 224
IMAGE_MEAN = (0.48145466, 0.4578275, 0.40821073)
IMAGE_STD = (0.26862954, 0.26130258, 0.27577711)

VIT_DIM = 768
TEXT_DIM = 768
DIFFUSER_DIM = 2 * TEXT_DIM  # x_t ghép với dự đoán x_0 của bước trước (self-conditioning)
MAX_LENGTH = 24
VOCAB_SIZE = 30522

TOTAL_TIMESTEPS = 1000
TIME_OFFSET = 5
GUIDANCE = 1.0
DEFAULT_STEPS = 34


class ViTAttention(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: Tensor) -> Tensor:
        q, k, v = self.qkv(x).unflatten(-1, (3, self.heads, -1)).permute(2, 0, 3, 1, 4)
        return self.proj(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).flatten(2))


class ViTBlock(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = ViTAttention(dim, heads)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = nn.ModuleDict({"fc1": nn.Linear(dim, 4 * dim), "fc2": nn.Linear(4 * dim, dim)})

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.attn(self.norm1(x))
        return x + self.mlp["fc2"](F.gelu(self.mlp["fc1"](self.norm2(x))))


class VisionTransformer(nn.Module):
    """ViT-B/16 của BLIP."""

    def __init__(self, dim: int = VIT_DIM, depth: int = 12, heads: int = 12, patch: int = 16):
        super().__init__()
        self.cls_token = nn.Parameter(torch.empty(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.empty(1, (IMAGE_SIZE // patch) ** 2 + 1, dim))
        self.patch_embed = nn.ModuleDict({"proj": nn.Conv2d(3, dim, patch, patch)})
        self.blocks = nn.ModuleList(ViTBlock(dim, heads) for _ in range(depth))
        self.norm = nn.LayerNorm(dim, eps=1e-6)

    def forward(self, images: Tensor) -> Tensor:
        x = self.patch_embed["proj"](images).flatten(2).transpose(1, 2)
        x = torch.cat([self.cls_token.expand(len(x), -1, -1), x], dim=1) + self.pos_embed
        for block in self.blocks:
            x = block(x)
        return self.norm(x)


class AddAndNorm(nn.Module):
    def __init__(self, in_dim: int, dim: int):
        super().__init__()
        self.dense = nn.Linear(in_dim, dim)
        self.LayerNorm = nn.LayerNorm(dim, eps=1e-12)

    def forward(self, x: Tensor, residual: Tensor) -> Tensor:
        return self.LayerNorm(self.dense(x) + residual)


class BertAttention(nn.Module):
    def __init__(self, dim: int, context_dim: int, heads: int):
        super().__init__()
        self.heads = heads
        self.self = nn.ModuleDict({
            "query": nn.Linear(dim, dim),
            "key": nn.Linear(context_dim, dim),
            "value": nn.Linear(context_dim, dim),
        })
        self.output = AddAndNorm(dim, dim)

    def forward(self, x: Tensor, context: Tensor) -> Tensor:
        q, k, v = (
            self.self[name](source).unflatten(-1, (self.heads, -1)).transpose(1, 2)
            for name, source in (("query", x), ("key", context), ("value", context))
        )
        return self.output(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).flatten(2), x)


class BertLayer(nn.Module):
    def __init__(self, dim: int, heads: int, ffn_dim: int):
        super().__init__()
        self.attention = BertAttention(dim, dim, heads)
        self.crossattention = BertAttention(dim, VIT_DIM, heads)
        self.intermediate = nn.ModuleDict({"dense": nn.Linear(dim, ffn_dim)})
        self.output = AddAndNorm(ffn_dim, dim)

    def forward(self, x: Tensor, image: Tensor) -> Tensor:
        x = self.attention(x, x)
        x = self.crossattention(x, image)
        return self.output(F.gelu(self.intermediate["dense"](x)), x)


class Diffuser(nn.Module):
    """BERT 12 lớp có cross-attention vào đặc trưng ảnh, dự đoán x_0 cho cả câu cùng lúc."""

    def __init__(self, dim: int = DIFFUSER_DIM, depth: int = 12, heads: int = 16, ffn_dim: int = 3072):
        super().__init__()
        self.embeddings = nn.ModuleDict({
            "position_embeddings": nn.Embedding(512, dim),
            "LayerNorm": nn.LayerNorm(dim, eps=1e-12),
        })
        self.encoder = nn.ModuleDict({"layer": nn.ModuleList(BertLayer(dim, heads, ffn_dim) for _ in range(depth))})

    def forward(self, x: Tensor, image: Tensor) -> Tensor:
        x = self.embeddings["LayerNorm"](x + self.embeddings["position_embeddings"].weight[: x.shape[1]])
        for layer in self.encoder["layer"]:
            x = layer(x, image)
        return x[..., :TEXT_DIM]


class LMHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.transform = nn.ModuleDict({
            "dense": nn.Linear(TEXT_DIM, TEXT_DIM),
            "LayerNorm": nn.LayerNorm(TEXT_DIM, eps=1e-12),
        })
        self.decoder = nn.Linear(TEXT_DIM, VOCAB_SIZE)

    def forward(self, x: Tensor) -> Tensor:
        return self.decoder(self.transform["LayerNorm"](F.gelu(self.transform["dense"](x))))


class LadicNetwork(nn.Module):
    def __init__(self, x_mean: Tensor, x_std: Tensor):
        super().__init__()
        self.visual_encoder = VisionTransformer()
        self.time_layer_norm = nn.LayerNorm(DIFFUSER_DIM, eps=1e-12)
        self.diffuser = Diffuser()
        self.lm_head = nn.ModuleDict({"predictions": LMHead()})
        self.register_buffer("x_mean", x_mean, persistent=False)
        self.register_buffer("x_std", x_std, persistent=False)
        self.register_buffer("time_table", _sinusoid(TOTAL_TIMESTEPS, DIFFUSER_DIM), persistent=False)
        self.register_buffer("alpha_cumprod", _alpha_cumprod(), persistent=False)

    def predict_x0(self, x_t: Tensor, previous_x0: Tensor, t: int, image: Tensor, blank: Tensor) -> Tensor:
        """Một bước khử nhiễu với classifier-free guidance; `blank` là đặc trưng của ảnh toàn 0."""
        time = self.time_layer_norm(self.time_table[min(TOTAL_TIMESTEPS - 1, t + TIME_OFFSET)])
        x = torch.cat([x_t, previous_x0], dim=-1) + time
        with_image, without_image = self.diffuser(x.expand(2, -1, -1), torch.cat([image, blank])).split(1)
        return (1 + GUIDANCE) * with_image - GUIDANCE * without_image

    def generate(self, pixels: Tensor, steps: int, noise: "NoiseSource") -> Tensor:
        """Trả về logits (1, MAX_LENGTH, VOCAB_SIZE)."""
        image, blank = self.visual_encoder(torch.cat([pixels, torch.zeros_like(pixels)])).split(1)
        x_t = noise()
        x_0 = torch.zeros_like(x_t)
        for t, next_t in itertools.pairwise([*timesteps(steps), 0]):
            x_0 = self.predict_x0(x_t, x_0, t, image, blank)
            if next_t > 0:
                a = self.alpha_cumprod[next_t]
                x_t = a.sqrt() * x_0 + (1 - a).sqrt() * noise()
        return self.lm_head["predictions"](x_0 * self.x_std + self.x_mean)


class NoiseSource:
    """Nhiễu Gauss sinh trên CPU, để cùng seed cho cùng câu trên mọi máy."""

    def __init__(self, seed: int, device: str):
        self.generator = torch.Generator().manual_seed(seed)
        self.device = device

    def __call__(self) -> Tensor:
        return torch.randn(1, MAX_LENGTH, TEXT_DIM, generator=self.generator).to(self.device)


def timesteps(steps: int) -> list[int]:
    """Các mốc t giảm dần từ 999. Bước nhảy là số nguyên nên có thể ít mốc hơn `steps`."""
    if not 1 <= steps < TOTAL_TIMESTEPS:
        raise ValueError(f"steps phải nằm trong khoảng 1 đến {TOTAL_TIMESTEPS - 1}")
    last = TOTAL_TIMESTEPS - 1
    return list(range(last, 0, -math.ceil(last / steps)))


def _sinusoid(length: int, dim: int) -> Tensor:
    angles = torch.arange(length).unsqueeze(1) * torch.exp(torch.arange(0, dim, 2) * -(math.log(10000.0) / dim))
    return torch.stack([angles.sin(), angles.cos()], dim=-1).flatten(1)


def _alpha_cumprod() -> Tensor:
    betas = torch.cat([torch.zeros(1), torch.linspace(1e-4, 0.02, TOTAL_TIMESTEPS)])
    return torch.cumprod(1 - betas[:-1], 0)


def preprocess(image: Image.Image) -> Tensor:
    resized = image.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BICUBIC)
    pixels = torch.from_numpy(np.array(resized)).permute(2, 0, 1).float() / 255
    mean, std = (torch.tensor(v).view(3, 1, 1) for v in (IMAGE_MEAN, IMAGE_STD))
    return ((pixels - mean) / std).unsqueeze(0)


def _load_network() -> LadicNetwork:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    weights_path = CACHE_DIR / "LaDiC.bin"
    if not weights_path.exists():
        import gdown

        gdown.download(id=WEIGHTS_DRIVE_ID, output=str(weights_path))
    stats = [
        torch.hub.load_state_dict_from_url(
            STATS_URL.format(name=name), model_dir=str(CACHE_DIR), map_location="cpu", weights_only=True
        )
        for name in ("mean", "std")
    ]
    network = LadicNetwork(*stats)

    state = torch.load(weights_path, map_location="cpu", weights_only=True, mmap=True)
    unused = (
        "space_encoder.",  # chỉ dùng lúc train
        "space_decoder.",  # không lớp nào được chạy, xem docstring đầu file
        "diffuser.embeddings.word_embeddings.",  # đầu vào là embedding, không phải token
        "diffuser.embeddings.position_ids",
        "lm_head.predictions.bias",  # trùng với predictions.decoder.bias
    )
    network.load_state_dict({k: v for k, v in state.items() if not k.startswith(unused)}, strict=True)
    return network


class Ladic:
    model_id = "LaDiC"

    def __init__(self, runtime: Runtime):
        self.runtime = runtime
        self.tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
        self.network = _load_network().to(runtime.device).eval()  # float32 như bản gốc

    @torch.inference_mode()
    def caption(self, image: Image.Image, *, steps: int = DEFAULT_STEPS, seed: int = 0) -> CaptionResult:
        pixels = preprocess(image).to(self.runtime.device)
        noise = NoiseSource(seed, self.runtime.device)
        logits, seconds = self.runtime.timed(lambda: self.network.generate(pixels, steps, noise))
        settings = {"steps": len(timesteps(steps)), "seed": seed}
        return CaptionResult(self.model_id, settings, self.decode(logits), seconds)

    def decode(self, logits: Tensor) -> str:
        """Câu có độ dài cố định, phần thừa được model lấp bằng token lặp lại nên cần gộp."""
        ids = logits.argmax(-1)[0].unique_consecutive().tolist()
        words = self.tokenizer.decode(ids, clean_up_tokenization_spaces=True).split()
        return " ".join(word for word, _ in itertools.groupby(words)).strip(".").strip() + "."
