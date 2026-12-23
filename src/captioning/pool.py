"""Nơi duy nhất giữ các model đã nạp. Mỗi model nạp một lần, khi được dùng lần đầu."""

from collections.abc import Iterable
from functools import cached_property

from PIL import Image

from captioning.blip2 import Blip2
from captioning.core import Runtime
from captioning.ladic import Ladic
from captioning.llava import SHORT_PROMPT, Llava

MODEL_NAMES = ("ladic", "blip2", "llava")


class ModelPool:
    def __init__(self, runtime: Runtime):
        self.runtime = runtime

    @cached_property
    def ladic(self) -> Ladic:
        return Ladic(self.runtime)

    @cached_property
    def blip2(self) -> Blip2:
        return Blip2(self.runtime)

    @cached_property
    def llava(self) -> Llava:
        return Llava(self.runtime)

    def warm_up(self, names: Iterable[str]) -> None:
        """Nạp model và chạy nháp một lần, để độ trễ đo sau đó không gồm chi phí khởi động."""
        blank = Image.new("RGB", (224, 224))
        runs = {
            "ladic": lambda: self.ladic.caption(blank, steps=2),
            "blip2": lambda: self.blip2.caption(blank),
            "llava": lambda: self.llava.caption(blank, prompt=SHORT_PROMPT, max_new_tokens=2),
        }
        for name in names:
            print(f"Đang nạp {name}...", flush=True)
            runs[name]()
