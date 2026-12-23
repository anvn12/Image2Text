"""App so sánh caption của LaDiC, BLIP-2 và LLaVA-1.5 trên cùng một ảnh.

    python app/gradio_app.py --share
    python app/gradio_app.py --models ladic        # máy yếu: chỉ nạp model cần dùng
"""

import argparse
from collections.abc import Callable, Iterator

import gradio as gr
from PIL import Image

from captioning import MODEL_NAMES, CaptionResult, ModelPool, Runtime
from captioning.ladic import DEFAULT_STEPS
from captioning.llava import DETAILED_MAX_TOKENS, DETAILED_PROMPT, SHORT_MAX_TOKENS, SHORT_PROMPT

STEP_CHOICES = [5, 10, 20, DEFAULT_STEPS]


def summarize(result: CaptionResult) -> str:
    return f"{result.word_count} từ, {result.latency_sec:.2f} giây".replace(".", ",")


def build_app(pool: ModelPool, models: list[str]) -> gr.Blocks:
    with gr.Blocks(title="Image2Text") as app:
        gr.Markdown(
            "# Image2Text\n"
            "Tải một ảnh lên để so sánh ba cách sinh chú thích: khuếch tán (LaDiC), "
            "VLM (BLIP-2) và MLLM theo chỉ dẫn (LLaVA-1.5)."
        )
        with gr.Row():
            with gr.Column(scale=2):
                image = gr.Image(type="pil", image_mode="RGB", label="Ảnh", height=380)
                submit = gr.Button("Tạo chú thích", variant="primary")
                with gr.Accordion("Tùy chọn", open=False):
                    steps = gr.Radio(
                        STEP_CHOICES, value=DEFAULT_STEPS, label="LaDiC: số bước khử nhiễu", visible="ladic" in models
                    )
                    seed = gr.Number(0, label="LaDiC: seed", precision=0, minimum=0, visible="ladic" in models)
                    prompt = gr.Textbox(
                        DETAILED_PROMPT, label="LLaVA: prompt cho mô tả chi tiết", lines=3, visible="llava" in models
                    )

            # Mỗi dòng: ô kết quả và hàm sinh caption cho ô đó.
            rows: list[tuple[gr.Textbox, Callable[[Image.Image, int, int, str], CaptionResult]]] = []
            with gr.Column(scale=3):
                if "ladic" in models:
                    rows.append((
                        gr.Textbox(label="LaDiC", info="Khuếch tán", lines=1),
                        lambda img, steps, seed, prompt: pool.ladic.caption(img, steps=steps, seed=seed),
                    ))
                if "blip2" in models:
                    rows.append((
                        gr.Textbox(label="BLIP-2", info="Câu ngắn kiểu COCO", lines=1),
                        lambda img, steps, seed, prompt: pool.blip2.caption(img),
                    ))
                if "llava" in models:
                    rows.append((
                        gr.Textbox(label="LLaVA-1.5, câu ngắn", info="Prompt yêu cầu một câu", lines=1),
                        lambda img, steps, seed, prompt: pool.llava.caption(
                            img, prompt=SHORT_PROMPT, max_new_tokens=SHORT_MAX_TOKENS
                        ),
                    ))
                    rows.append((
                        gr.Textbox(label="LLaVA-1.5, chi tiết", info="Prompt sửa được trong Tùy chọn", lines=6),
                        lambda img, steps, seed, prompt: pool.llava.caption(
                            img, prompt=prompt.strip() or DETAILED_PROMPT, max_new_tokens=DETAILED_MAX_TOKENS
                        ),
                    ))

        boxes = [box for box, _ in rows]

        def run(img: Image.Image | None, steps: int, seed: int | None, prompt: str) -> Iterator[dict]:
            """Chạy tuần tự để các model không tranh GPU và làm sai độ trễ của nhau."""
            if img is None:
                raise gr.Error("Hãy chọn một ảnh trước.")
            yield {box: gr.update(value="", info="Đang chờ...") for box in boxes}
            for box, caption in rows:
                yield {box: gr.update(info="Đang chạy...")}
                result = caption(img, steps, seed or 0, prompt)
                yield {box: gr.update(value=result.caption, info=summarize(result))}

        submit.click(run, [image, steps, seed, prompt], boxes, api_name="caption", concurrency_limit=1)
    return app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", choices=MODEL_NAMES, default=list(MODEL_NAMES))
    parser.add_argument("--load-4bit", action="store_true", default=None, help="Ép LLaVA chạy 4-bit.")
    parser.add_argument("--share", action="store_true", help="Tạo link công khai tạm thời (cần trên Colab).")
    args = parser.parse_args()

    runtime = Runtime.detect(args.load_4bit)
    print(f"Thiết bị: {runtime.device}, {runtime.dtype}, 4-bit: {runtime.load_4bit}")
    pool = ModelPool(runtime)
    pool.warm_up(args.models)
    build_app(pool, args.models).launch(share=args.share)


if __name__ == "__main__":
    main()
