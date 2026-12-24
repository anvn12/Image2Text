"""
Chấm caption trên COCO Karpathy test (5.000 ảnh) bằng các độ đo của bảng kết quả COCO trong
Chương 4 (trừ BRIDGE, xem captioning/metrics.py). Mặc định chấm câu của người và LaDiC 5, 30 bước.

    python experiments/evaluate.py --output experiments/results/eval_ladic.json
    python experiments/evaluate.py --num-images 20     # chạy thử

CIDEr tính IDF trên chính tập ảnh được chấm, nên chỉ so với số trong paper khi chạy đủ 5.000 ảnh.
"""

import argparse
import json
import random
import shutil
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean

from PIL import Image
from tqdm import tqdm

from captioning import CaptionResult, ModelPool, Runtime
from captioning.core import cached_download
from captioning.metrics import METRIC_NAMES, CaptionScorer

ANNOTATIONS_URL = "https://storage.googleapis.com/sfr-vision-language-research/datasets/coco_karpathy_test.json"
IMAGES_URL = "http://images.cocodataset.org/"

# Prompt của bảng kết quả trong khảo sát IJCAI 2025 (Sarto et al.), khác prompt mặc định của app.
LLAVA_SHORT_PROMPT = "Briefly describe the image"
LLAVA_DEFAULT_PROMPT = "What is the content of the image?"
LLAVA_MAX_TOKENS = 180

HUMAN = "human"
DEFAULT_CONFIGS = [HUMAN, "ladic-5", "ladic-30"]
TEST_SIZE = 5000
DOWNLOAD_THREADS = 16
MODEL_CONFIGS: dict[str, Callable[[ModelPool, Image.Image], CaptionResult]] = {
    "ladic-5": lambda pool, image: pool.ladic.caption(image, steps=5),
    "ladic-30": lambda pool, image: pool.ladic.caption(image, steps=30),
    "blip2": lambda pool, image: pool.blip2.caption(image),
    "llava-short": lambda pool, image: pool.llava.caption(
        image, prompt=LLAVA_SHORT_PROMPT, max_new_tokens=LLAVA_MAX_TOKENS
    ),
    "llava-default": lambda pool, image: pool.llava.caption(
        image, prompt=LLAVA_DEFAULT_PROMPT, max_new_tokens=LLAVA_MAX_TOKENS
    ),
}


def load_samples(count: int, seed: int) -> list[dict]:
    """Chọn ngẫu nhiên nhưng cố định theo seed. Mỗi mẫu: {"image": đường dẫn COCO, "caption": [các câu của người]}."""
    annotations = json.loads(cached_download(ANNOTATIONS_URL, "coco/karpathy_test.json").read_text(encoding="utf-8"))
    return random.Random(seed).sample(annotations, count)


def load_image(coco_path: str) -> Image.Image:
    return Image.open(cached_download(IMAGES_URL + coco_path, f"coco/{coco_path}")).convert("RGB")


def print_table(metrics: dict[str, dict[str, float]]) -> None:
    columns = ("Độ dài", *METRIC_NAMES, "Giây/ảnh")
    print("| Cấu hình | " + " | ".join(columns) + " |")
    print("|---" * (len(columns) + 1) + "|")
    for name, row in metrics.items():
        cells = [
            "-" if row[c] is None else f"{row[c]:.3f}" if c in ("CLIP-S", "RefCLIP-S", "PAC-S++", "Giây/ảnh") else f"{row[c]:.1f}"
            for c in columns
        ]
        print(f"| {name} | " + " | ".join(cells) + " |")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--configs", nargs="+", choices=[HUMAN, *MODEL_CONFIGS], default=DEFAULT_CONFIGS)
    parser.add_argument("--num-images", type=int, default=TEST_SIZE)
    parser.add_argument("--seed", type=int, default=0, help="Seed chọn ảnh.")
    parser.add_argument("--load-4bit", action="store_true", default=None, help="Ép LLaVA chạy 4-bit.")
    parser.add_argument("--output", type=Path, help="File JSON lưu điểm và mọi caption.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if shutil.which("java") is None:
        raise SystemExit("Cần cài Java để tính BLEU, METEOR và CIDEr.")
    runtime = Runtime.detect(args.load_4bit)
    samples = load_samples(args.num_images, args.seed)
    with ThreadPoolExecutor(DOWNLOAD_THREADS) as threads:
        images = list(tqdm(threads.map(load_image, (s["image"] for s in samples)), "Tải ảnh", len(samples)))
    references = [s["caption"] for s in samples]

    pool = ModelPool(runtime)
    pool.warm_up(dict.fromkeys(name.split("-")[0] for name in args.configs if name != HUMAN))
    results: dict[str, list[CaptionResult]] = {}
    for name in args.configs:
        if name != HUMAN:
            results[name] = [MODEL_CONFIGS[name](pool, image) for image in tqdm(images, name)]

    print("Chấm điểm...", flush=True)
    scorer = CaptionScorer(runtime.device)
    metrics: dict[str, dict[str, float | None]] = {}
    for name in args.configs:
        if name == HUMAN:  # câu đầu của người chấm với các câu còn lại
            candidates, refs, latency = [r[0] for r in references], [r[1:] for r in references], None
        else:
            candidates, refs = [r.caption for r in results[name]], references
            latency = mean(r.latency_sec for r in results[name])
        metrics[name] = {
            "Độ dài": mean(len(c.split()) for c in candidates),
            **scorer.score(images, candidates, refs),
            "Giây/ảnh": latency,
        }

    print_table(metrics)
    if args.output:
        output = {
            "dataset": {"name": "COCO Karpathy test", "num_images": args.num_images, "seed": args.seed},
            "environment": runtime.describe(),
            "metrics": metrics,
            "samples": [
                {
                    "image": s["image"],
                    "references": s["caption"],
                    "captions": {name: rows[i].to_dict() for name, rows in results.items()},
                }
                for i, s in enumerate(samples)
            ],
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Đã lưu {args.output}")


if __name__ == "__main__":
    main()
