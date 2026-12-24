"""Độ đo caption dùng trong Bảng kết quả COCO của báo cáo.

- BLEU-4, METEOR, CIDEr: pycocoevalcap, sau PTB tokenizer. Nhân 100 như trong báo cáo.
- CLIP-S, RefCLIP-S (Hessel et al., 2021): CLIP ViT-B/32.
- PAC-S++ (Sarto et al., 2024): cùng công thức CLIP-S, với CLIP ViT-B/32 đã fine-tune bằng LoRA.

Không có BRIDGE: https://github.com/aimagelab/bridge-score chưa công bố code hay trọng số.
"""

import re

import torch
import torch.nn.functional as F
from PIL import Image
from pycocoevalcap.bleu.bleu import Bleu
from pycocoevalcap.cider.cider import Cider
from pycocoevalcap.meteor.meteor import Meteor
from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer
from torch import Tensor
from torchvision import transforms
from transformers import CLIPModel, CLIPTokenizerFast

from captioning.core import cached_download

METRIC_NAMES = ("BLEU-4", "METEOR", "CIDEr", "CLIP-S", "RefCLIP-S", "PAC-S++")

CLIP_ID = "openai/clip-vit-base-patch32"
CLIP_SCORE_WEIGHT = 2.5
# Paper PAC-S++ (mục 5.7) dùng 2,5 cho ViT-B/32. Giá trị 2,0 trong code công bố là của PAC-S đời đầu.
PAC_SCORE_WEIGHT = 2.5
TEXT_PREFIX = "A photo depicts "

PACPP_URL = "https://ailb-web.ing.unimore.it/publicfiles/pac++/PAC++_clip_ViT-B-32.pth"
PACPP_LORA_SCALE = 1 / 4  # lora_alpha / r trong code gốc

BATCH_SIZE = 64


class CaptionScorer:
    """Giữ sẵn hai bản CLIP để chấm nhiều model liên tiếp."""

    def __init__(self, device: str):
        self.clip = ClipEncoder(CLIPModel.from_pretrained(CLIP_ID), device)
        self.pac = ClipEncoder(_load_pacpp_clip(), device)

    def score(
        self, images: list[Image.Image], candidates: list[str], references: list[list[str]]
    ) -> dict[str, float]:
        """Phần tử thứ i của ba danh sách thuộc về cùng một ảnh."""
        if not len(images) == len(candidates) == len(references):
            raise ValueError("images, candidates và references phải dài bằng nhau")
        clip_s = self.clip.image_text_scores(images, candidates, CLIP_SCORE_WEIGHT)
        ref_sim = self.clip.best_reference_similarity(candidates, references)
        ref_clip_s = 2 * clip_s * ref_sim / (clip_s + ref_sim).clamp_min(1e-8)
        pac_s = self.pac.image_text_scores(images, candidates, PAC_SCORE_WEIGHT)
        return {
            **ngram_scores(candidates, references),
            "CLIP-S": clip_s.mean().item(),
            "RefCLIP-S": ref_clip_s.mean().item(),
            "PAC-S++": pac_s.mean().item(),
        }


def ngram_scores(candidates: list[str], references: list[list[str]]) -> dict[str, float]:
    tokenizer = PTBTokenizer()
    gts = tokenizer.tokenize({i: [{"caption": r} for r in refs] for i, refs in enumerate(references)})
    res = tokenizer.tokenize({i: [{"caption": c}] for i, c in enumerate(candidates)})
    bleu, _ = Bleu(4).compute_score(gts, res, verbose=0)
    meteor, _ = Meteor().compute_score(gts, res)
    cider, _ = Cider().compute_score(gts, res)
    return {"BLEU-4": 100 * bleu[3], "METEOR": 100 * float(meteor), "CIDEr": 100 * float(cider)}


class ClipEncoder:
    def __init__(self, model: CLIPModel, device: str):
        self.model = model.to(device).eval()
        self.device = device
        self.tokenizer = CLIPTokenizerFast.from_pretrained(CLIP_ID)
        self.preprocess = transforms.Compose([
            transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
        ])

    @torch.inference_mode()
    def encode_images(self, images: list[Image.Image]) -> Tensor:
        batches = (images[i : i + BATCH_SIZE] for i in range(0, len(images), BATCH_SIZE))
        features = [
            self.model.get_image_features(
                pixel_values=torch.stack([self.preprocess(im.convert("RGB")) for im in batch]).to(self.device)
            ).pooler_output
            for batch in batches
        ]
        return F.normalize(torch.cat(features), dim=-1)

    @torch.inference_mode()
    def encode_texts(self, texts: list[str]) -> Tensor:
        batches = (texts[i : i + BATCH_SIZE] for i in range(0, len(texts), BATCH_SIZE))
        features = [
            self.model.get_text_features(
                **self.tokenizer(
                    [TEXT_PREFIX + t for t in batch], padding=True, truncation=True, max_length=77, return_tensors="pt"
                ).to(self.device)
            ).pooler_output
            for batch in batches
        ]
        return F.normalize(torch.cat(features), dim=-1)

    def image_text_scores(self, images: list[Image.Image], texts: list[str], weight: float) -> Tensor:
        return weight * (self.encode_images(images) * self.encode_texts(texts)).sum(-1).clamp_min(0)

    def best_reference_similarity(self, candidates: list[str], references: list[list[str]]) -> Tensor:
        cands = self.encode_texts(candidates)
        refs = self.encode_texts([r for group in references for r in group]).split([len(g) for g in references])
        return torch.stack([(group @ cand).max() for cand, group in zip(cands, refs)]).clamp_min(0)


def _load_pacpp_clip() -> CLIPModel:
    checkpoint = torch.load(cached_download(PACPP_URL, "PACpp_clip_ViT-B-32.pth"), map_location="cpu", weights_only=True)
    model = CLIPModel.from_pretrained(CLIP_ID)
    model.load_state_dict(_openai_to_hf(_merge_lora(checkpoint["state_dict"])), strict=True)
    return model


def _merge_lora(state: dict[str, Tensor]) -> dict[str, Tensor]:
    """Cộng phần LoRA vào trọng số gốc, để dùng được với kiến trúc CLIP thường.

    Checkpoint được lưu khi các lớp MLP đã cộng sẵn LoRA, còn attention và conv thì chưa.
    Cộng lại cho MLP sẽ ra điểm khác code gốc.
    """
    merged = {k: v for k, v in state.items() if "lora_" not in k}
    for key_a in (k for k in state if k.endswith("lora_A") and ".mlp." not in k):
        base = key_a.removesuffix("_lora_A") if key_a.endswith("_lora_A") else key_a.removesuffix("lora_A") + "weight"
        delta = state[key_a.removesuffix("A") + "B"] @ state[key_a]
        merged[base] = merged[base] + PACPP_LORA_SCALE * delta.view_as(merged[base])
    return merged


_HF_NAMES = (
    (r"^visual\.transformer\.resblocks\.", "vision_model.encoder.layers."),
    (r"^transformer\.resblocks\.", "text_model.encoder.layers."),
    (r"^visual\.class_embedding$", "vision_model.embeddings.class_embedding"),
    (r"^visual\.positional_embedding$", "vision_model.embeddings.position_embedding.weight"),
    (r"^visual\.conv1\.", "vision_model.embeddings.patch_embedding."),
    (r"^visual\.ln_pre\.", "vision_model.pre_layrnorm."),
    (r"^visual\.ln_post\.", "vision_model.post_layernorm."),
    (r"^token_embedding\.", "text_model.embeddings.token_embedding."),
    (r"^positional_embedding$", "text_model.embeddings.position_embedding.weight"),
    (r"^ln_final\.", "text_model.final_layer_norm."),
    (r"\.ln_1\.", ".layer_norm1."),
    (r"\.ln_2\.", ".layer_norm2."),
    (r"\.mlp\.c_fc\.", ".mlp.fc1."),
    (r"\.mlp\.c_proj\.", ".mlp.fc2."),
    (r"\.attn\.out_proj\.", ".self_attn.out_proj."),
)


def _openai_to_hf(state: dict[str, Tensor]) -> dict[str, Tensor]:
    converted: dict[str, Tensor] = {}
    for key, value in state.items():
        if key in ("visual.proj", "text_projection"):
            name = "visual_projection.weight" if key == "visual.proj" else "text_projection.weight"
            converted[name] = value.T.contiguous()
            continue
        for pattern, replacement in _HF_NAMES:
            key = re.sub(pattern, replacement, key)
        if match := re.fullmatch(r"(.*)\.attn\.in_proj_(weight|bias)", key):
            for name, part in zip("qkv", value.chunk(3)):
                converted[f"{match[1]}.self_attn.{name}_proj.{match[2]}"] = part.contiguous()
        else:
            converted[key] = value
    return converted
