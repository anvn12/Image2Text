"""BLIP-2 (FlanT5-XL) đã fine-tune trên COCO: câu ngắn, giải mã beam search."""

import torch
from PIL import Image
from transformers import AutoConfig, AutoProcessor, Blip2ForConditionalGeneration

from captioning.core import CaptionResult, Runtime

MODEL_ID = "Salesforce/blip2-flan-t5-xl-coco"
PREFIX = "a photo of"
NUM_BEAMS = 5
MAX_NEW_TOKENS = 40


class Blip2:
    model_id = MODEL_ID

    def __init__(self, runtime: Runtime):
        self.runtime = runtime
        # Repo COCO thiếu processor_config.json và image_token_index nên generate() báo lỗi.
        # Processor của bản gốc dùng cùng tokenizer; chỉ khác kích thước ảnh.
        config = AutoConfig.from_pretrained(MODEL_ID)
        size = config.vision_config.image_size
        self.processor = AutoProcessor.from_pretrained(
            "Salesforce/blip2-flan-t5-xl", size={"height": size, "width": size}
        )
        config.image_token_index = self.processor.tokenizer.convert_tokens_to_ids("<image>")
        self.model = Blip2ForConditionalGeneration.from_pretrained(
            MODEL_ID, config=config, dtype=runtime.dtype, device_map={"": runtime.device}
        ).eval()

    @torch.inference_mode()
    def caption(self, image: Image.Image) -> CaptionResult:
        inputs = self.processor(images=image.convert("RGB"), text=PREFIX, return_tensors="pt")
        inputs = inputs.to(self.runtime.device, self.runtime.dtype)
        ids, seconds = self.runtime.timed(
            lambda: self.model.generate(**inputs, num_beams=NUM_BEAMS, max_new_tokens=MAX_NEW_TOKENS)
        )
        text = self.processor.batch_decode(ids, skip_special_tokens=True)[0].strip()
        return CaptionResult(MODEL_ID, {"prefix": PREFIX, "num_beams": NUM_BEAMS}, text, seconds)
