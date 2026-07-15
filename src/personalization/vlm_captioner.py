"""Stage 1 of PA-TI: produce a frozen attribute_prompt from reference images using BLIP-2."""
from __future__ import annotations

from typing import Iterable

import torch
from PIL import Image

from src.utils.logging import setup_logger

logger = setup_logger(__name__)

# The attribute prompt rides along with the token inside every training and
# generation prompt, so pose/location phrases in it override the actual scene
# ("sitting on the couch" put every generation on a couch). Cut them off.
_CONTEXT_MARKERS = (
    " sitting", " standing", " lying", " laying", " sleeping", " resting",
    " on top", " on the", " on a", " in the", " in a", " at the", " at a",
    " next to", " in front of", " behind", " looking", " staring", " playing",
    " against", " near",
)


def _strip_context(caption: str) -> str:
    """Keep the appearance segment of a caption: cut at the first pose/location phrase."""
    low = caption.lower()
    cut = len(caption)
    for marker in _CONTEXT_MARKERS:
        i = low.find(marker)
        if 0 < i < cut:
            cut = i
    out = caption[:cut].strip(" ,.")
    return out if out else caption.strip()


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
    def caption(self, images: Iterable[Image.Image], return_raw: bool = False):
        """Caption each image, strip pose/location context, return the longest cleaned
        caption (most attribute-dense). With return_raw, also return the raw captions."""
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
        # Pick the longest non-empty cleaned caption — heuristic for attribute coverage.
        cleaned = [_strip_context(c) for c in captions]
        best = max(cleaned, key=len) if cleaned else ""
        logger.info(f"VLM caption: {best!r} (raw: {captions!r})")
        if return_raw:
            return best, captions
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
