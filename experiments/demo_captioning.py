"""
Kịch bản minh họa quy trình thực hiện Image Captioning với BLIP-2 và LLaVA-1.5.
Phục vụ Chương 3 (quy trình suy luận & prompting) và Chương 4 (đối chiếu định tính,
đo độ dài câu và độ trễ suy luận) của Đồ án 2.4 - Image2Text.

Cách chạy ví dụ:
    python experiments/demo_captioning.py --image path/to/sample.jpg --load-4bit
"""

import argparse
import json
import time
from pathlib import Path
from typing import Dict, Any

import torch
from PIL import Image


# Các câu lệnh chuẩn minh họa vai trò của Prompt ở BLIP-2 và LLaVA-1.5
BLIP2_DEFAULT_PREFIX = "a photo of"
LLAVA_CONCISE_PROMPT = "Provide a one-sentence caption for the provided image."
LLAVA_DETAILED_PROMPT = (
    "Describe this image in detail, including main objects, their attributes, "
    "spatial relationships, and background context."
)


def load_image(image_path: str) -> Image.Image:
    """Đọc ảnh RGB đầu vào."""
    return Image.open(image_path).convert("RGB")


def run_blip2_captioning(
    image: Image.Image,
    model_id: str = "Salesforce/blip2-opt-2.7b",
    prefix: str = BLIP2_DEFAULT_PREFIX,
    num_beams: int = 5,
    max_new_tokens: int = 40,
    load_4bit: bool = False,
) -> Dict[str, Any]:
    """
    Thực hiện Image Captioning bằng BLIP-2:
    - Không bắt buộc Chat Template; truyền trực tiếp ảnh + tiền tố mồi ("a photo of").
    - Nén ảnh thành M=32 visual tokens qua Q-Former, giải mã bằng Beam Search.
    """
    from transformers import AutoProcessor, Blip2ForConditionalGeneration

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    processor = AutoProcessor.from_pretrained(model_id)
    model_kwargs: Dict[str, Any] = {"torch_dtype": dtype}
    if load_4bit and device == "cuda":
        from transformers import BitsAndBytesConfig

        model_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True)
        model_kwargs["device_map"] = "auto"

    model = Blip2ForConditionalGeneration.from_pretrained(model_id, **model_kwargs)
    if not (load_4bit and device == "cuda"):
        model.to(device)
    model.eval()

    inputs = processor(images=image, text=prefix, return_tensors="pt").to(
        model.device, dtype=dtype if not load_4bit else None
    )

    t0 = time.perf_counter()
    with torch.no_grad():
        generated_ids = model.generate(
            **inputs,
            num_beams=num_beams,
            max_new_tokens=max_new_tokens,
        )
    latency_s = time.perf_counter() - t0

    caption = processor.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()
    if prefix and caption.lower().startswith(prefix.lower()):
        caption = caption[len(prefix) :].strip()

    return {
        "model": model_id,
        "mode": "prefix_beam_search",
        "prompt_or_prefix": prefix,
        "visual_tokens_M": 32,
        "caption": caption,
        "word_count": len(caption.split()),
        "latency_sec": round(latency_s, 3),
    }


def run_llava_captioning(
    image: Image.Image,
    prompt: str,
    model_id: str = "llava-hf/llava-1.5-7b-hf",
    max_new_tokens: int = 160,
    temperature: float = 0.0,
    load_4bit: bool = True,
) -> Dict[str, Any]:
    """
    Thực hiện Image Captioning bằng LLaVA-1.5:
    - BẮT BUỘC đóng gói đúng Chat Template ("USER: <image>\\n<prompt>\\nASSISTANT:")
      và cung cấp câu lệnh Prompt điều khiển độ dài / mức độ chi tiết.
    - Giữ nguyên lưới M=576 visual tokens (ảnh 336x336 qua CLIP ViT-L/14 + MLP).
    - Ưu tiên temperature=0.0 (Greedy decoding) để hạn chế ảo giác đối tượng.
    """
    from transformers import AutoProcessor, LlavaForConditionalGeneration

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    processor = AutoProcessor.from_pretrained(model_id)
    model_kwargs: Dict[str, Any] = {"torch_dtype": dtype}
    if load_4bit and device == "cuda":
        from transformers import BitsAndBytesConfig

        model_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True)
        model_kwargs["device_map"] = "auto"

    model = LlavaForConditionalGeneration.from_pretrained(model_id, **model_kwargs)
    if not (load_4bit and device == "cuda"):
        model.to(device)
    model.eval()

    conversation = f"USER: <image>\n{prompt}\nASSISTANT:"
    inputs = processor(images=image, text=conversation, return_tensors="pt").to(
        model.device
    )

    gen_kwargs: Dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": temperature > 0.0,
    }
    if temperature > 0.0:
        gen_kwargs["temperature"] = temperature

    t0 = time.perf_counter()
    with torch.no_grad():
        output_ids = model.generate(**inputs, **gen_kwargs)
    latency_s = time.perf_counter() - t0

    decoded = processor.decode(output_ids[0], skip_special_tokens=True)
    caption = decoded.split("ASSISTANT:")[-1].strip()

    return {
        "model": model_id,
        "mode": "chat_template_prompted",
        "prompt_or_prefix": prompt,
        "visual_tokens_M": 576,
        "caption": caption,
        "word_count": len(caption.split()),
        "latency_sec": round(latency_s, 3),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Minh họa sinh chú thích ảnh (Image Captioning) với BLIP-2 và LLaVA-1.5."
    )
    parser.add_argument("--image", type=str, required=True, help="Đường dẫn file ảnh đầu vào.")
    parser.add_argument(
        "--models",
        nargs="+",
        choices=["blip2", "llava-short", "llava-detail"],
        default=["blip2", "llava-short", "llava-detail"],
        help="Chọn các chế độ chạy đối chiếu.",
    )
    parser.add_argument(
        "--load-4bit",
        action="store_true",
        help="Bật lượng tử hóa 4-bit (tiết kiệm VRAM trên GPU phổ thông).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="",
        help="Đường dẫn file JSON lưu kết quả đối chiếu (tùy chọn).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    image = load_image(args.image)
    results = []

    if "blip2" in args.models:
        results.append(run_blip2_captioning(image, load_4bit=args.load_4bit))
    if "llava-short" in args.models:
        results.append(
            run_llava_captioning(
                image,
                prompt=LLAVA_CONCISE_PROMPT,
                max_new_tokens=60,
                load_4bit=args.load_4bit,
            )
        )
    if "llava-detail" in args.models:
        results.append(
            run_llava_captioning(
                image,
                prompt=LLAVA_DETAILED_PROMPT,
                max_new_tokens=180,
                load_4bit=args.load_4bit,
            )
        )

    print(json.dumps(results, ensure_ascii=False, indent=2))
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
