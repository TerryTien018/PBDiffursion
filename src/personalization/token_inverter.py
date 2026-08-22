"""Stage 2 of PA-TI: textual-inversion training of a single <S*> token in SDXL.

SDXL has two text encoders. We add the placeholder token to both tokenizers and
learn one embedding row per encoder; the UNet, VAE, and the rest of both text
encoders stay frozen. Each step conditions on a freshly sampled prompt from a
template bank, optionally augmented with the subject's VLM caption — prompt
augmentation is the "PA" in PA-TI.

Noising uses a DDPMScheduler built from the pipeline scheduler's config: the
inference scheduler's `add_noise` (e.g. Euler's `x0 + σ·ε`) is NOT the
variance-preserving form the UNet was trained on, so training through it
produces a mis-scaled loss at almost every timestep.
"""
from __future__ import annotations

import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from src.personalization.subject_prompt import compose_training_prompt
from src.utils.logging import setup_logger

logger = setup_logger(__name__)

# CLIP-style context templates (subset of the textual-inversion paper bank).
# {S} is replaced by the placeholder token (plus caption when augmentation fires).
DEFAULT_PROMPT_TEMPLATES = [
    "a photo of {S}",
    "a close-up photo of {S}",
    "a cropped photo of {S}",
    "a bright photo of {S}",
    "a dark photo of {S}",
    "a photo of the small {S}",
    "a photo of the large {S}",
    "a photo of {S} from the front",
    "a photo of {S} from the side",
    "a photo of {S} in a simple background",
    "a good photo of {S}",
    "a rendition of {S}",
]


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
        inversion_cfg,  # config.personalization.inversion (DictConfig)
        class_word: str | None = None,
    ):
        self.pipe = sdxl_pipe
        self.subject_id = subject_id
        self.attribute_prompt = (attribute_prompt or "").strip().rstrip(".")
        self.cfg = inversion_cfg
        self.class_word = class_word
        self.placeholder = _per_subject_token(str(inversion_cfg.placeholder_token), subject_id)
        self.image_size = int(inversion_cfg.image_size)
        self.device = self.pipe.unet.device

        self.token_id_te1 = None
        self.token_id_te2 = None
        # Trainable fp32 copies of the two embedding rows (the only parameters that train).
        self._row1: torch.nn.Parameter | None = None
        self._row2: torch.nn.Parameter | None = None
        # ratio * mean vocab row norm caps the learned row per encoder (0 disables).
        self._max_norm1 = 0.0
        self._max_norm2 = 0.0
        self._added = False

    def add_token(self) -> None:
        """Add placeholder to both tokenizers; initialise embedding rows.

        init_strategy 'class_word' starts from the class word's embedding (mean over its
        subword rows) — the standard TI initialisation. 'mean_token' starts from the mean
        of all vocab rows; 'random' from N(0, 0.02). Legacy value 'clip_image' maps to
        'class_word' (the image-projection init was never implemented).
        """
        if self._added:
            return

        strategy = str(self.cfg.get("init_strategy", "class_word"))
        if strategy == "clip_image":
            strategy = "class_word"
        norm_ratio = float(self.cfg.get("norm_clamp_ratio", 1.5))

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
                init_vec, used = None, strategy
                if strategy == "class_word" and self.class_word:
                    word_ids = tok(self.class_word, add_special_tokens=False)["input_ids"]
                    if word_ids:
                        init_vec = emb_layer.weight.data[word_ids].mean(dim=0)
                if init_vec is None and strategy != "random":
                    init_vec = emb_layer.weight.data.mean(dim=0)
                    used = "mean_token"
                if init_vec is not None:
                    emb_layer.weight.data[new_id] = init_vec.clone()
                else:
                    torch.nn.init.normal_(emb_layer.weight.data[new_id], std=0.02)

                vocab_norm = emb_layer.weight.data.norm(dim=-1).mean().item()
                max_norm = norm_ratio * vocab_norm if norm_ratio > 0 else 0.0

            if label == "te1":
                self.token_id_te1, self._max_norm1 = new_id, max_norm
            else:
                self.token_id_te2, self._max_norm2 = new_id, max_norm
            logger.info(
                f"{label}: {self.placeholder} id={new_id} init={used}"
                f" (word={self.class_word!r})"
                f" row_norm={emb_layer.weight.data[new_id].norm().item():.4f}"
                f" max_norm={max_norm:.4f}"
            )

        self._added = True

    def _sample_prompt(self, rng: random.Random, templates: list[str], p_attribute: float) -> str:
        """Draw one training prompt; with p_attribute, ride the caption along with the token.

        The p_attribute draw stays here so the trainer keeps sole ownership of the RNG
        stream (short-circuit intact: no caption means no draw is consumed). Composition
        itself belongs to the Subject Prompt module, shared with generation.
        """
        with_attribute = bool(self.attribute_prompt) and rng.random() < p_attribute
        return compose_training_prompt(
            rng.choice(templates),
            placeholder=self.placeholder,
            attribute_prompt=self.attribute_prompt,
            with_attribute=with_attribute,
        )

    def _register_row_hook(self, te, token_id: int, row: torch.nn.Parameter):
        """Route the placeholder's embedding lookups through the trainable fp32 row."""
        def hook(module, inputs, output):
            mask = inputs[0] == token_id
            if mask.any():
                output = output.clone()
                output[mask] = row.to(output.dtype)
            return output

        return te.get_input_embeddings().register_forward_hook(hook)

    def train(self, reference_images: list[Image.Image]) -> dict:
        """Run TI optimisation. Returns a training_log dict (loss/lr/norm trajectories)."""
        if not self._added:
            raise RuntimeError("Call add_token() before train().")

        cfg = self.cfg
        num_steps = int(cfg.get("num_steps", 1000))
        learning_rate = float(cfg.get("learning_rate", 1e-3))
        lr_min = float(cfg.get("lr_min", 1e-4))
        lr_schedule = str(cfg.get("lr_schedule", "cosine"))
        seed = int(cfg.get("seed", 42))
        bank = cfg.get("prompt_bank", None) or {}
        templates = list(bank.get("templates") or DEFAULT_PROMPT_TEMPLATES)
        p_attribute = float(bank.get("p_attribute", 0.5))

        # The UNet expects variance-preserving noising; build a DDPM scheduler from the
        # inference scheduler's beta config instead of borrowing its add_noise.
        from diffusers import DDPMScheduler
        train_sched = DDPMScheduler.from_config(self.pipe.scheduler.config)
        prediction_type = str(train_sched.config.prediction_type)

        # Optimise the token rows in fp32. The text encoders load in fp16, but fp16
        # AdamW is numerically unstable (eps underflows). Upcast both text encoders for
        # the duration of training; the UNet stays fp16 and the conditioning is
        # down-cast before each UNet call. Original dtypes are restored on exit.
        unet_dtype = self.pipe.unet.dtype
        te1, te2 = self.pipe.text_encoder, self.pipe.text_encoder_2
        te1_dtype, te2_dtype = te1.dtype, te2.dtype
        te1.to(torch.float32)
        te2.to(torch.float32)

        for m in (self.pipe.unet, self.pipe.vae, te1, te2):
            for p in m.parameters():
                p.requires_grad = False

        self._row1 = torch.nn.Parameter(
            te1.get_input_embeddings().weight.data[self.token_id_te1].detach().float().clone()
        )
        self._row2 = torch.nn.Parameter(
            te2.get_input_embeddings().weight.data[self.token_id_te2].detach().float().clone()
        )
        row1_init = self._row1.detach().clone()
        row2_init = self._row2.detach().clone()
        optim = torch.optim.AdamW([self._row1, self._row2], lr=learning_rate, weight_decay=0.0)

        # Pre-encode reference images into VAE latents (frozen). SDXL's VAE is
        # numerically unstable in fp16 (NaN latents) — encode in fp32, then restore.
        tf = _image_transform(self.image_size)
        vae = self.pipe.vae
        vae_dtype = vae.dtype
        upcast_vae = vae_dtype == torch.float16
        # Seed the VAE posterior sample: latent_dist.sample() draws mean + std*randn,
        # and without a generator it pulls from global RNG, so every run gets different
        # reference latents -> the learned token diverges run-to-run (cos ~0.63) and
        # identity metrics swing by ~0.16 DINO. A CPU generator keeps training
        # reproducible at fixed seed. randn_tensor moves the CPU draw to device.
        vae_gen = torch.Generator(device="cpu").manual_seed(seed)
        with torch.no_grad():
            ref_tensors = torch.stack([tf(im) for im in reference_images]).to(self.device)
            if upcast_vae:
                vae.to(torch.float32)
            latents = vae.encode(ref_tensors.to(vae.dtype)).latent_dist.sample(generator=vae_gen)
            latents = latents * vae.config.scaling_factor  # SDXL latent scale
            if upcast_vae:
                vae.to(vae_dtype)
            latents = latents.to(unet_dtype)

        num_train_timesteps = int(train_sched.config.num_train_timesteps)
        add_time_ids = torch.tensor(
            [[self.image_size, self.image_size, 0, 0, self.image_size, self.image_size]],
            dtype=unet_dtype, device=self.device,
        )

        gen = torch.Generator(device="cpu").manual_seed(seed)
        rng = random.Random(seed)

        log = {
            "steps": [], "loss": [], "loss_ema": [], "lr": [],
            "row_norm_te1": [], "row_norm_te2": [],
            "row_delta_te1": [], "row_delta_te2": [],
            "train_scheduler": type(train_sched).__name__,
            "prediction_type": prediction_type,
            "num_templates": len(templates),
            "p_attribute": p_attribute,
            "wall_seconds": None,
        }
        ema = None
        t_start = time.time()

        h1 = self._register_row_hook(te1, self.token_id_te1, self._row1)
        h2 = self._register_row_hook(te2, self.token_id_te2, self._row2)
        try:
            for step in range(num_steps):
                if lr_schedule == "cosine":
                    progress = step / max(num_steps - 1, 1)
                    lr = lr_min + 0.5 * (learning_rate - lr_min) * (1 + math.cos(math.pi * progress))
                else:
                    lr = learning_rate
                for g in optim.param_groups:
                    g["lr"] = lr

                # Sample a reference latent, a timestep, and a training prompt.
                i = int(torch.randint(0, latents.shape[0], (1,), generator=gen).item())
                z0 = latents[i : i + 1]
                noise = torch.randn(z0.shape, generator=gen, dtype=torch.float32).to(
                    self.device, dtype=z0.dtype
                )
                t = torch.randint(0, num_train_timesteps, (1,), generator=gen).to(self.device)
                zt = train_sched.add_noise(z0, noise, t)

                cond_text = self._sample_prompt(rng, templates, p_attribute)
                tok1 = self.pipe.tokenizer(
                    cond_text, padding="max_length",
                    max_length=self.pipe.tokenizer.model_max_length,
                    truncation=True, return_tensors="pt",
                ).input_ids.to(self.device)
                tok2 = self.pipe.tokenizer_2(
                    cond_text, padding="max_length",
                    max_length=self.pipe.tokenizer_2.model_max_length,
                    truncation=True, return_tensors="pt",
                ).input_ids.to(self.device)

                te1_out = te1(tok1, output_hidden_states=True)
                te2_out = te2(tok2, output_hidden_states=True)
                # SDXL convention: prompt_embeds = concat of penultimate hidden states;
                # pooled embed = te2's projected text_embeds. The fp32→fp16 cast is
                # differentiable, so gradients flow back to the fp32 rows.
                prompt_embeds = torch.cat(
                    [te1_out.hidden_states[-2], te2_out.hidden_states[-2]], dim=-1
                ).to(unet_dtype)
                pooled = te2_out[0].to(unet_dtype)
                added = {"text_embeds": pooled, "time_ids": add_time_ids}

                noise_pred = self.pipe.unet(
                    zt, t, encoder_hidden_states=prompt_embeds, added_cond_kwargs=added
                ).sample
                if prediction_type == "v_prediction":
                    target = train_sched.get_velocity(z0, noise, t)
                else:
                    target = noise
                loss = F.mse_loss(noise_pred.float(), target.float())

                optim.zero_grad()
                loss.backward()
                optim.step()

                # Cap the learned rows at a multiple of the mean vocab row norm — the
                # failure mode this guards against is the row blowing far out of the
                # embedding distribution and wrecking the text encoding.
                with torch.no_grad():
                    for row, max_n in ((self._row1, self._max_norm1), (self._row2, self._max_norm2)):
                        n = row.norm()
                        if max_n and n > max_n:
                            row.mul_(max_n / n)

                loss_val = float(loss.item())
                ema = loss_val if ema is None else 0.98 * ema + 0.02 * loss_val
                log["steps"].append(step)
                log["loss"].append(loss_val)
                log["loss_ema"].append(float(ema))
                log["lr"].append(float(lr))
                log["row_norm_te1"].append(float(self._row1.detach().norm()))
                log["row_norm_te2"].append(float(self._row2.detach().norm()))
                log["row_delta_te1"].append(float((self._row1.detach() - row1_init).norm()))
                log["row_delta_te2"].append(float((self._row2.detach() - row2_init).norm()))
        finally:
            h1.remove()
            h2.remove()
            # Persist the learned rows into the embedding tables, then restore dtypes
            # (the rows are cast to fp16 with the encoders, matching generation time).
            with torch.no_grad():
                if self._row1 is not None:
                    te1.get_input_embeddings().weight.data[self.token_id_te1] = self._row1.data
                if self._row2 is not None:
                    te2.get_input_embeddings().weight.data[self.token_id_te2] = self._row2.data
            te1.to(te1_dtype)
            te2.to(te2_dtype)

        log["wall_seconds"] = time.time() - t_start
        logger.info(
            f"TI train done: {num_steps} steps in {log['wall_seconds']:.1f}s, "
            f"loss_ema={log['loss_ema'][-1]:.4f}, "
            f"Δrow=({log['row_delta_te1'][-1]:.3f}, {log['row_delta_te2'][-1]:.3f}), "
            f"norm=({log['row_norm_te1'][-1]:.3f}, {log['row_norm_te2'][-1]:.3f})"
        )
        return log

    def save(self, path: str | Path) -> Path:
        from src.personalization.checkpoint import save_token

        emb1 = self.pipe.text_encoder.get_input_embeddings().weight[self.token_id_te1]
        emb2 = self.pipe.text_encoder_2.get_input_embeddings().weight[self.token_id_te2]
        return save_token(path, self.placeholder, emb1, emb2)


if __name__ == "__main__":
    # Smoke: check helpers without a real pipeline.
    assert _per_subject_token("<S*>", "shiba_001") == "<shiba_001>"
    t = _image_transform(64)
    out = t(Image.new("RGB", (128, 128), "red"))
    assert out.shape == (3, 64, 64)

    class _FakeInverter:
        placeholder = "<dog5>"
        attribute_prompt = "a reddish-brown long-haired dachshund"
        _sample_prompt = TokenInverter._sample_prompt

    fake, rng = _FakeInverter(), random.Random(0)
    with_attr = {fake._sample_prompt(rng, DEFAULT_PROMPT_TEMPLATES, 1.0) for _ in range(20)}
    without = {fake._sample_prompt(rng, DEFAULT_PROMPT_TEMPLATES, 0.0) for _ in range(20)}
    assert all("<dog5>, a reddish-brown" in p for p in with_attr)
    assert all("<dog5>" in p and "dachshund" not in p for p in without)
    assert len(with_attr | without) > 5, "template bank should produce varied prompts"
    print("token_inverter helpers smoke OK (full train requires loaded SDXL pipe)")
