"""Những thứ dùng chung cho mọi model: cấu hình phần cứng, kết quả, cách đo độ trễ."""

import os
import platform
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

import torch
import transformers

T = TypeVar("T")

CACHE_DIR = Path(os.environ.get("IMAGE2TEXT_CACHE", Path.home() / ".cache" / "image2text"))

# LLaVA-1.5-7B ở 16-bit cần khoảng 14,5 GB VRAM.
MIN_VRAM_GB_FOR_16BIT_LLAVA = 20


def cached_download(url: str, relative_path: str) -> Path:
    """Tải `url` vào CACHE_DIR nếu chưa có. File chỉ xuất hiện khi đã tải xong."""
    path = CACHE_DIR / relative_path
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(url, str(path), progress=False)
    return path


@dataclass(frozen=True)
class Runtime:
    device: str
    dtype: torch.dtype
    load_4bit: bool

    @classmethod
    def detect(cls, load_4bit: bool | None = None) -> "Runtime":
        """`load_4bit=None` nghĩa là tự chọn theo VRAM."""
        if not torch.cuda.is_available():
            if load_4bit:
                raise ValueError("Chế độ 4-bit cần GPU NVIDIA.")
            return cls("cpu", torch.float32, False)
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
        if load_4bit is None:
            vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
            load_4bit = vram_gb < MIN_VRAM_GB_FOR_16BIT_LLAVA
        return cls("cuda", dtype, load_4bit)

    def timed(self, fn: Callable[[], T]) -> tuple[T, float]:
        """Chạy `fn` và trả về kết quả cùng số giây, đã chờ GPU làm xong."""
        self._synchronize()
        start = time.perf_counter()
        value = fn()
        self._synchronize()
        return value, time.perf_counter() - start

    def describe(self) -> dict[str, Any]:
        """Môi trường chạy, để ghi kèm mọi file kết quả."""
        gpu = torch.cuda.get_device_properties(0) if self.device == "cuda" else None
        return {
            "gpu": gpu.name if gpu else None,
            "vram_gb": round(gpu.total_memory / 1e9, 1) if gpu else None,
            "dtype": str(self.dtype),
            "llava_4bit": self.load_4bit,
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
        }

    def _synchronize(self) -> None:
        if self.device == "cuda":
            torch.cuda.synchronize()


@dataclass(frozen=True)
class CaptionResult:
    model: str
    settings: dict[str, Any]
    caption: str
    latency_sec: float

    @property
    def word_count(self) -> int:
        return len(self.caption.split())

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "settings": self.settings,
            "caption": self.caption,
            "word_count": self.word_count,
            "latency_sec": round(self.latency_sec, 3),
        }
