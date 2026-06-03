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

    def train(
        self,
        reference_images: list[Image.Image],
        num_steps: int = 80,
        learning_rate: float = 5e-3,
        lr_min: float = 1e-3,
        lr_schedule: str = "cosine",
    ) -> dict:
        """Run TI optimisation. Returns a training_log dict with per-step loss + wall time."""
        if not self._added:
            raise RuntimeError("Call add_token() before train().")

        # Optimise the token embeddings in fp32. The text encoders load in fp16, but
        # fp16 AdamW is numerically unstable: its eps (1e-8) underflows to 0 in fp16, so
        # the first update can divide by ~0 and blow the embedding up to NaN (loss is
        # finite at step 0, then NaN from step 1). Upcast both text encoders to fp32 for
        # the duration of training; the UNet stays fp16 and we down-cast the conditioning
        # before each UNet call. Restored to their original dtype before returning.
        unet_dtype = self.pipe.unet.dtype
        te1_dtype = self.pipe.text_encoder.dtype
        te2_dtype = self.pipe.text_encoder_2.dtype
        self.pipe.text_encoder.to(torch.float32)
        self.pipe.text_encoder_2.to(torch.float32)

        emb1, emb2 = self.freeze_all_but_new_token()
        optim = torch.optim.AdamW([emb1, emb2], lr=learning_rate, weight_decay=0.0)

        # Pre-tokenize the conditioning prompt once (it doesn't change between steps).
        cond_text = self._conditioning_prompt()
        tok1 = self.pipe.tokenizer(
            cond_text, padding="max_length", max_length=self.pipe.tokenizer.model_max_length,
            truncation=True, return_tensors="pt"
        ).input_ids.to(self.device)
        tok2 = self.pipe.tokenizer_2(
            cond_text, padding="max_length", max_length=self.pipe.tokenizer_2.model_max_length,
            truncation=True, return_tensors="pt"
        ).input_ids.to(self.device)

        # Pre-encode reference images into VAE latents (frozen).
        # SDXL's VAE is numerically unstable in fp16 and emits NaN latents (the same
        # reason the generation path force-upcasts it). Encode in fp32, then restore the
        # VAE's dtype and bring the latents into the UNet's working dtype for training.
        tf = _image_transform(self.image_size)
        vae = self.pipe.vae
        vae_dtype = vae.dtype
        upcast_vae = vae_dtype == torch.float16
        with torch.no_grad():
            ref_tensors = torch.stack([tf(im) for im in reference_images]).to(self.device)
            if upcast_vae:
                vae.to(torch.float32)
            latents = vae.encode(ref_tensors.to(vae.dtype)).latent_dist.sample()
            latents = latents * vae.config.scaling_factor  # SDXL latent scale
            if upcast_vae:
                vae.to(vae_dtype)
            latents = latents.to(self.pipe.unet.dtype)

        scheduler = self.pipe.scheduler
        num_train_timesteps = scheduler.config.num_train_timesteps

        log = {"steps": [], "loss": [], "lr": [], "wall_seconds": None}
        t_start = time.time()

        # Save the initial embedding rows so we can mask updates to OTHER rows.
        emb1_initial = emb1.detach().clone()
        emb2_initial = emb2.detach().clone()

        for step in range(num_steps):
            # LR schedule
            if lr_schedule == "cosine":
                progress = step / max(num_steps - 1, 1)
                lr = lr_min + 0.5 * (learning_rate - lr_min) * (1 + math.cos(math.pi * progress))
            else:
                lr = learning_rate
            for g in optim.param_groups:
                g["lr"] = lr

            # Sample a random ref image and a random noise level.
            i = torch.randint(0, latents.shape[0], (1,)).item()
            z0 = latents[i : i + 1]
            noise = torch.randn_like(z0)
            t = torch.randint(0, num_train_timesteps, (1,), device=self.device).long()
            zt = scheduler.add_noise(z0, noise, t)

            # Text conditioning: SDXL needs (prompt_embeds, pooled_prompt_embeds).
            te1_out = self.pipe.text_encoder(tok1, output_hidden_states=True)
            te2_out = self.pipe.text_encoder_2(tok2, output_hidden_states=True)
            # SDXL convention: prompt_embeds = concat of penultimate hidden states from both encoders.
            pe1 = te1_out.hidden_states[-2]
            pe2 = te2_out.hidden_states[-2]
            # Down-cast the fp32 conditioning to the UNet's dtype (fp16). The cast is
            # differentiable, so gradients still flow back to the fp32 token embeddings.
            prompt_embeds = torch.cat([pe1, pe2], dim=-1).to(unet_dtype)
            pooled = te2_out[0].to(unet_dtype)  # pooled output of te2 is the SDXL pooled embed

            # SDXL UNet expects added_cond_kwargs with text_embeds + time_ids.
            add_time_ids = torch.tensor(
                [[self.image_size, self.image_size, 0, 0, self.image_size, self.image_size]],
                dtype=unet_dtype, device=self.device,
            )
            added = {"text_embeds": pooled, "time_ids": add_time_ids}

            noise_pred = self.pipe.unet(zt, t, encoder_hidden_states=prompt_embeds, added_cond_kwargs=added).sample
            loss = F.mse_loss(noise_pred.float(), noise.float())

            optim.zero_grad()
            loss.backward()

            # Mask gradients on all rows except our new tokens.
            with torch.no_grad():
                if emb1.grad is not None:
                    mask1 = torch.zeros_like(emb1.grad)
                    mask1[self.token_id_te1] = 1.0
                    emb1.grad *= mask1
                if emb2.grad is not None:
                    mask2 = torch.zeros_like(emb2.grad)
                    mask2[self.token_id_te2] = 1.0
                    emb2.grad *= mask2

            optim.step()

            # Defensive: restore any non-target rows that drifted from numerical noise.
            with torch.no_grad():
                row1 = emb1.data[self.token_id_te1].clone()
                emb1.data.copy_(emb1_initial)
                emb1.data[self.token_id_te1] = row1
                row2 = emb2.data[self.token_id_te2].clone()
                emb2.data.copy_(emb2_initial)
                emb2.data[self.token_id_te2] = row2

            log["steps"].append(step)
            log["loss"].append(float(loss.item()))
            log["lr"].append(float(lr))

        # Restore the text encoders to their original dtype; the learned row is cast
        # back to fp16 along with them, matching the dtype used at generation time.
        self.pipe.text_encoder.to(te1_dtype)
        self.pipe.text_encoder_2.to(te2_dtype)

        log["wall_seconds"] = time.time() - t_start
        logger.info(f"TI train done: {num_steps} steps in {log['wall_seconds']:.1f}s, final loss={log['loss'][-1]:.4f}")
        return log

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
