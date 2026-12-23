"""
Kịch bản minh họa Image Captioning với LaDiC (Diffusion), BLIP-2 và LLaVA-1.5.
Phục vụ Chương 3 (quy trình suy luận & prompting) và Chương 4 (đối chiếu định tính,
đo độ dài câu và độ trễ suy luận) của Đồ án 2.4 - Image2Text.

Cách chạy ví dụ:
    python experiments/demo_captioning.py --image path/to/sample.jpg
    python experiments/demo_captioning.py --image path/to/sample.jpg --models ladic --ladic-steps 5 10 34
"""

import argparse
import json
from pathlib import Path

from PIL import Image, ImageOps

from captioning import CaptionResult, ModelPool, Runtime
from captioning.ladic import DEFAULT_STEPS
from captioning.llava import DETAILED_MAX_TOKENS, DETAILED_PROMPT, SHORT_MAX_TOKENS, SHORT_PROMPT

MODES = ("ladic", "blip2", "llava-short", "llava-detail")


def run_mode(pool: ModelPool, mode: str, image: Image.Image, ladic_steps: list[int]) -> list[CaptionResult]:
    if mode == "ladic":
        return [pool.ladic.caption(image, steps=steps) for steps in ladic_steps]
    if mode == "blip2":
        return [pool.blip2.caption(image)]
    if mode == "llava-short":
        return [pool.llava.caption(image, prompt=SHORT_PROMPT, max_new_tokens=SHORT_MAX_TOKENS)]
    return [pool.llava.caption(image, prompt=DETAILED_PROMPT, max_new_tokens=DETAILED_MAX_TOKENS)]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sinh chú thích ảnh với LaDiC, BLIP-2 và LLaVA-1.5.")
    parser.add_argument("--image", type=Path, required=True, help="Đường dẫn file ảnh đầu vào.")
    parser.add_argument("--models", nargs="+", choices=MODES, default=list(MODES), help="Các chế độ cần chạy.")
    parser.add_argument(
        "--ladic-steps", nargs="+", type=int, default=[DEFAULT_STEPS], help="Số bước khử nhiễu của LaDiC."
    )
    parser.add_argument(
        "--load-4bit", action="store_true", default=None, help="Ép LLaVA chạy 4-bit (mặc định tự chọn theo VRAM)."
    )
    parser.add_argument("--output", type=Path, help="File JSON lưu kết quả (tùy chọn).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    image = ImageOps.exif_transpose(Image.open(args.image)).convert("RGB")
    pool = ModelPool(Runtime.detect(args.load_4bit))
    pool.warm_up(dict.fromkeys(mode.split("-")[0] for mode in args.models))

    results = [r.to_dict() for mode in args.models for r in run_mode(pool, mode, image, args.ladic_steps)]
    output = {"image": args.image.name, "environment": pool.runtime.describe(), "results": results}
    text = json.dumps(output, ensure_ascii=False, indent=2)
    print(text)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
