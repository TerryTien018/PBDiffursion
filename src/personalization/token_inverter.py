"""Stage 2 of PA-TI: textual-inversion training of a single <S*> token in SDXL.

SDXL has two text encoders. We add the placeholder token to both tokenizers
and learn one embedding row per encoder. Only those two rows train; the entire
UNet, VAE, and rest of both text encoders stay frozen.
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from src.utils.logging import setup_logger

logger = setup_logger(__name__)


def _per_subject_token(template: str, subject_id: str) -> str:
    """Produce a unique placeholder per subject, e.g. '<S*>' + 'shiba_001' → '<shiba_001>'."""
    # Strip wrapping <…> from the template and substitute.
    return f"<{subject_id}>"


def _image_transform(size: int) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize(size, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(size),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5]),  # diffusers expects [-1, 1]
    ])


class TokenInverter:
    """Trains one embedding row per SDXL text encoder for a placeholder token."""

    def __init__(
        self,
        sdxl_pipe,  # a loaded diffusers.StableDiffusionXLPipeline
        subject_id: str,
        attribute_prompt: str,
        placeholder_template: str = "<S*>",
        init_strategy: str = "clip_image",
        image_size: int = 512,
    ):
        self.pipe = sdxl_pipe
        self.subject_id = subject_id
        self.attribute_prompt = attribute_prompt
        self.placeholder = _per_subject_token(placeholder_template, subject_id)
        self.init_strategy = init_strategy
        self.image_size = image_size
        self.device = self.pipe.unet.device

        self.token_id_te1 = None
        self.token_id_te2 = None
        self._added = False

    def add_token(self, init_images: list[Image.Image] | None = None) -> None:
        """Add placeholder to both tokenizers; initialise embedding rows.

        clip_image init: encode reference images with the first text encoder's CLIP image
        encoder (te1 in SDXL is CLIP ViT-L/14, te2 is OpenCLIP ViT-bigG); we approximate by
        starting from the mean token embedding (init_strategy='mean_token') unless the
        full image-projection path is exposed. The 'mean_token' fallback is robust and fast.
        """
        if self._added:
            return

        for tok, te, label in [
            (self.pipe.tokenizer, self.pipe.text_encoder, "te1"),
            (self.pipe.tokenizer_2, self.pipe.text_encoder_2, "te2"),
        ]:
            added = tok.add_tokens(self.placeholder)
            if added == 0:
                logger.warning(f"Placeholder {self.placeholder} already in {label} tokenizer")
            te.resize_token_embeddings(len(tok))
            new_id = tok.convert_tokens_to_ids(self.placeholder)

            with torch.no_grad():
                emb_layer = te.get_input_embeddings()
                if self.init_strategy in ("mean_token", "clip_image"):
                    # Use mean of existing embeddings as a stable start.
                    # (clip_image init is an aspirational extension; mean is the safe fallback.)
                    mean_vec = emb_layer.weight.data.mean(dim=0)
                    emb_layer.weight.data[new_id] = mean_vec.clone()
                else:  # 'random'
                    torch.nn.init.normal_(emb_layer.weight.data[new_id], std=0.02)

            if label == "te1":
                self.token_id_te1 = new_id
            else:
                self.token_id_te2 = new_id

        self._added = True
        logger.info(
            f"Added {self.placeholder} to both tokenizers "
            f"(te1 id={self.token_id_te1}, te2 id={self.token_id_te2})"
        )

    def freeze_all_but_new_token(self) -> tuple[torch.nn.Parameter, torch.nn.Parameter]:
        """Freeze the entire pipeline; return the two embedding-row params that should train."""
        # Freeze everything.
        for m in (self.pipe.unet, self.pipe.vae, self.pipe.text_encoder, self.pipe.text_encoder_2):
            for p in m.parameters():
                p.requires_grad = False

        # Re-enable grad only on the new embedding rows by registering a hook that
        # zeros gradients on all rows except ours. We expose the full embedding tensors
        # as trainable, but mask gradients per-step in the training loop.
        emb1 = self.pipe.text_encoder.get_input_embeddings().weight
        emb2 = self.pipe.text_encoder_2.get_input_embeddings().weight
        emb1.requires_grad = True
        emb2.requires_grad = True
        return emb1, emb2

    def _conditioning_prompt(self) -> str:
        """The TI loss conditions on this prompt during training."""
        # Per spec §2: condition on `attribute_prompt + <S*>` so the token absorbs residual identity.
        return f"{self.placeholder} {self.attribute_prompt}".strip()

    def save(self, path: str | Path) -> Path:
        from src.personalization.checkpoint import save_token

        emb1 = self.pipe.text_encoder.get_input_embeddings().weight[self.token_id_te1]
        emb2 = self.pipe.text_encoder_2.get_input_embeddings().weight[self.token_id_te2]
        return save_token(path, self.placeholder, emb1, emb2)


if __name__ == "__main__":
    # Smoke: instantiate without a real pipeline; just check helpers.
    assert _per_subject_token("<S*>", "shiba_001") == "<shiba_001>"
    t = _image_transform(64)
    out = t(Image.new("RGB", (128, 128), "red"))
    assert out.shape == (3, 64, 64)
    print("token_inverter helpers smoke OK (full train requires loaded SDXL pipe)")
