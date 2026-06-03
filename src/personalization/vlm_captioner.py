"""Stage 1 of PA-TI: produce a frozen attribute_prompt from reference images using BLIP-2."""
from __future__ import annotations

from typing import Iterable

import torch
from PIL import Image

from src.utils.logging import setup_logger

logger = setup_logger(__name__)


class VLMCaptioner:
    def __init__(
        self,
        model_name: str = "Salesforce/blip2-opt-2.7b",
        prompt: str = "Question: Describe the main subject's appearance and distinctive features. Answer:",
        max_new_tokens: int = 60,
    ):
        self.model_name = model_name
        self.prompt = prompt
        self.max_new_tokens = max_new_tokens
        self.processor = None
        self.model = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

    def load(self) -> "VLMCaptioner":
        from transformers import Blip2Processor, Blip2ForConditionalGeneration

        logger.info(f"Loading VLM: {self.model_name}")
        self.processor = Blip2Processor.from_pretrained(self.model_name)
        self.model = Blip2ForConditionalGeneration.from_pretrained(
            self.model_name,
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
        ).to(self.device)
        self.model.eval()
        return self

    @torch.no_grad()
    def caption(self, images: Iterable[Image.Image]) -> str:
        """Caption each image, then return the longest caption (most attribute-dense)."""
        if self.model is None:
            raise RuntimeError("VLM not loaded. Call .load() first.")
        captions = []
        for img in images:
            inputs = self.processor(images=img, text=self.prompt, return_tensors="pt").to(
                self.device, torch.float16 if self.device == "cuda" else torch.float32
            )
            out_ids = self.model.generate(
                **inputs, max_new_tokens=self.max_new_tokens, repetition_penalty=1.5
            )
            # BLIP2-OPT echoes the input prompt back in its output and does not follow
            # long free-form instructions; decode only the newly generated continuation
            # (everything after the prompt tokens) so we keep the description, not the
            # question. repetition_penalty curbs the model's tendency to loop phrases.
            input_len = inputs["input_ids"].shape[1]
            gen_ids = out_ids[:, input_len:]
            text = self.processor.batch_decode(gen_ids, skip_special_tokens=True)[0].strip()
            captions.append(text)
        # Pick the longest non-empty caption — heuristic for highest attribute coverage.
        best = max(captions, key=len) if captions else ""
        logger.info(f"VLM caption: {best!r}")
        return best

    def unload(self) -> None:
        if self.model is not None:
            del self.model
            del self.processor
            self.model = None
            self.processor = None
            torch.cuda.empty_cache()
            logger.info("VLM unloaded")


if __name__ == "__main__":
    # Smoke: skip model load (too heavy for unit-smoke), just check construction.
    cap = VLMCaptioner()
    assert cap.model_name == "Salesforce/blip2-opt-2.7b"
    assert cap.prompt.startswith("Question:")
    print("vlm_captioner smoke OK (construction only; full load requires GPU+download)")
