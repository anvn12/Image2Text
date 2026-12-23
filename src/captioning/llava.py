"""LLaVA-1.5-7B: độ dài và nội dung caption do prompt điều khiển."""

import torch
from PIL import Image
from transformers import AutoProcessor, BitsAndBytesConfig, LlavaForConditionalGeneration

from captioning.core import CaptionResult, Runtime

MODEL_ID = "llava-hf/llava-1.5-7b-hf"
SHORT_PROMPT = "Provide a one-sentence caption for the provided image."
DETAILED_PROMPT = (
    "Describe this image in detail, including main objects, their attributes, "
    "spatial relationships, and background context."
)
SHORT_MAX_TOKENS = 60
DETAILED_MAX_TOKENS = 180


class Llava:
    model_id = MODEL_ID

    def __init__(self, runtime: Runtime):
        self.runtime = runtime
        quantization = (
            BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=runtime.dtype) if runtime.load_4bit else None
        )
        self.processor = AutoProcessor.from_pretrained(MODEL_ID)
        self.model = LlavaForConditionalGeneration.from_pretrained(
            MODEL_ID, dtype=runtime.dtype, device_map={"": runtime.device}, quantization_config=quantization
        ).eval()

    @torch.inference_mode()
    def caption(self, image: Image.Image, *, prompt: str, max_new_tokens: int) -> CaptionResult:
        chat = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
        text = self.processor.apply_chat_template(chat, add_generation_prompt=True)
        inputs = self.processor(images=image.convert("RGB"), text=text, return_tensors="pt")
        inputs = inputs.to(self.runtime.device, self.runtime.dtype)
        ids, seconds = self.runtime.timed(
            lambda: self.model.generate(**inputs, do_sample=False, max_new_tokens=max_new_tokens)
        )
        answer = self.processor.decode(ids[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True).strip()
        settings = {"prompt": prompt, "max_new_tokens": max_new_tokens, "load_4bit": self.runtime.load_4bit}
        return CaptionResult(MODEL_ID, settings, answer, seconds)
