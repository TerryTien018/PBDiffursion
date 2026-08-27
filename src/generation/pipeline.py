from __future__ import annotations

import json
from pathlib import Path

import torch
from PIL import Image
from omegaconf import DictConfig
from tqdm import tqdm

from src.generation.prompt_utils import DEFAULT_NEGATIVE_PROMPT
from src.personalization.subject_prompt import compose_subject_prompt
from src.utils.io import ensure_dir, save_image, save_metadata
from src.utils.logging import setup_logger

logger = setup_logger(__name__)

SCHEDULER_MAP = {
    "EulerDiscreteScheduler": "diffusers.EulerDiscreteScheduler",
    "EulerAncestralDiscreteScheduler": "diffusers.EulerAncestralDiscreteScheduler",
    "DPMSolverMultistepScheduler": "diffusers.DPMSolverMultistepScheduler",
    "DDIMScheduler": "diffusers.DDIMScheduler",
    "PNDMScheduler": "diffusers.PNDMScheduler",
    "LMSDiscreteScheduler": "diffusers.LMSDiscreteScheduler",
    "UniPCMultistepScheduler": "diffusers.UniPCMultistepScheduler",
}


def _import_scheduler(name: str):
    import importlib
    module_path = SCHEDULER_MAP.get(name, f"diffusers.{name}")
    module_name, cls_name = module_path.rsplit(".", 1)
    module = importlib.import_module(module_name)
    return getattr(module, cls_name)


class SDXLPipeline:
    def __init__(self, config: DictConfig):
        self.config = config
        self.pipe = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        # subject_id -> {"attribute_prompt": str, "placeholder": str, "token_path": str}
        self._personalization: dict[str, dict] = {}

    def load(self) -> "SDXLPipeline":
        from diffusers import StableDiffusionXLPipeline

        model_cfg = self.config.model
        dtype = getattr(torch, model_cfg.dtype)

        logger.info(f"Loading SDXL from {model_cfg.name} ({model_cfg.dtype})")
        self.pipe = StableDiffusionXLPipeline.from_pretrained(
            model_cfg.name,
            torch_dtype=dtype,
            variant=model_cfg.get("variant", "fp16"),
            use_safetensors=True,
        )
        self.pipe.to(self.device)

        scheduler_name = model_cfg.get("scheduler", "EulerDiscreteScheduler")
        scheduler_cls = _import_scheduler(scheduler_name)
        self.pipe.scheduler = scheduler_cls.from_config(self.pipe.scheduler.config)
        logger.info(f"Scheduler: {scheduler_name}")

        return self

    def load_personalization(self, registry: dict[str, dict]) -> "SDXLPipeline":
        """Register learned tokens. Each entry is {attribute_prompt, placeholder, token_path}."""
        if self.pipe is None:
            raise RuntimeError("Pipeline not loaded. Call .load() first.")
        from src.personalization.checkpoint import load_token

        for sid, entry in registry.items():
            state = load_token(entry["token_path"])
            placeholder = entry["placeholder"]

            for tok, te, key in [
                (self.pipe.tokenizer, self.pipe.text_encoder, "embed_te1"),
                (self.pipe.tokenizer_2, self.pipe.text_encoder_2, "embed_te2"),
            ]:
                added = tok.add_tokens(placeholder)
                if added > 0:
                    te.resize_token_embeddings(len(tok))
                tid = tok.convert_tokens_to_ids(placeholder)
                with torch.no_grad():
                    te.get_input_embeddings().weight.data[tid] = state[key].to(
                        te.get_input_embeddings().weight.device,
                        dtype=te.get_input_embeddings().weight.dtype,
                    )
            logger.info(f"Loaded personalization token {placeholder} for subject '{sid}'")

        self._personalization = dict(registry)
        return self

    def generate(
        self,
        prompt: str,
        negative_prompt: str = "",
        seed: int | None = None,
        **kwargs,
    ) -> Image.Image:
        if self.pipe is None:
            raise RuntimeError("Pipeline not loaded. Call .load() first.")

        gen_cfg = self.config.generation
        generator = None
        if seed is not None:
            generator = torch.Generator(device=self.device).manual_seed(seed)

        result = self.pipe(
            prompt=prompt,
            negative_prompt=negative_prompt or None,
            height=kwargs.get("height", gen_cfg.height),
            width=kwargs.get("width", gen_cfg.width),
            num_inference_steps=kwargs.get("num_inference_steps", gen_cfg.num_inference_steps),
            guidance_scale=kwargs.get("guidance_scale", gen_cfg.guidance_scale),
            generator=generator,
            # Analysis hook: the attention capture advances its step counter here rather
            # than inferring step boundaries from UNet call counts. None is the default
            # diffusers already uses, so normal generation is untouched.
            callback_on_step_end=kwargs.get("callback_on_step_end"),
        )
        return result.images[0]

    def inference_binding(self, subject_id: str | None) -> tuple[str | None, str | None, str]:
        """Resolve config + registry to (placeholder, attribute_prompt, position).

        The one place the inference-side ablation knobs are read. Anything that needs
        to reproduce a composed prompt — generation, or the attention analysis that
        must label which characters came from which segment — goes through here, so
        an ablation flag cannot reach one caller and miss another.
        """
        entry = self._personalization.get(subject_id) if subject_id else None
        if entry is None:
            return None, None, "prefix"

        pcfg = self.config.get("personalization", None)
        inference = pcfg.get("inference", {}) if pcfg else {}
        use_attr = bool(pcfg and inference.get("use_attribute_prompt", True))
        position = inference.get("attribute_prompt_position", "prefix") if pcfg else "prefix"
        return entry["placeholder"], (entry["attribute_prompt"] if use_attr else ""), position

    def compose_subject_text(
        self, prompt_text: str, subject_id: str | None
    ) -> tuple[str, str | None, str | None]:
        """Bind config + the loaded registry to the Subject Prompt module.

        This is the adapter, not the rule: it resolves the inference-side ablation
        knobs and hands them to `compose_subject_prompt`, which owns the composition
        itself and is shared with TI training.
        """
        placeholder, attribute_prompt, position = self.inference_binding(subject_id)
        if placeholder is None:
            return prompt_text, None, None

        result = compose_subject_prompt(
            prompt_text,
            placeholder=placeholder,
            attribute_prompt=attribute_prompt,
            position=position,
        )
        return result.text, result.placeholder, result.attribute_prompt

    def generate_batch(
        self,
        prompts: list[dict],
        output_dir: str | Path,
        experiment_name: str = "default",
    ) -> list[dict]:
        output_dir = ensure_dir(Path(output_dir) / experiment_name)
        gen_cfg = self.config.generation
        seeds = gen_cfg.get("seeds", [42])
        results = []

        total = len(prompts) * len(seeds)
        logger.info(f"Generating {total} images ({len(prompts)} prompts × {len(seeds)} seeds)")

        with tqdm(total=total, desc="Generating") as pbar:
            for prompt_entry in prompts:
                prompt_text = prompt_entry["prompt"]
                negative = prompt_entry.get("negative_prompt", "") or DEFAULT_NEGATIVE_PROMPT
                subject_id = prompt_entry.get("subject_id")

                composed, used_placeholder, used_attr = self.compose_subject_text(
                    prompt_text, subject_id
                )

                for seed in seeds:
                    image = self.generate(composed, negative, seed=seed)

                    filename = f"{prompt_entry['id']}_seed{seed}.png"
                    image_path = save_image(image, output_dir / filename)

                    metadata = {
                        "prompt_id": prompt_entry["id"],
                        "prompt": composed,
                        "raw_prompt": prompt_text,
                        "subject_id": subject_id,
                        "placeholder": used_placeholder,
                        "attribute_prompt": used_attr,
                        "negative_prompt": negative,
                        "seed": seed,
                        "height": gen_cfg.height,
                        "width": gen_cfg.width,
                        "num_inference_steps": gen_cfg.num_inference_steps,
                        "guidance_scale": gen_cfg.guidance_scale,
                        "scheduler": self.config.model.get("scheduler", "EulerDiscreteScheduler"),
                        "model": self.config.model.name,
                        "image_path": str(image_path),
                    }
                    results.append(metadata)
                    pbar.update(1)

        meta_path = output_dir / "generation_metadata.json"
        save_metadata(results, meta_path)
        logger.info(f"Saved {len(results)} images to {output_dir}")
        return results

    def unload(self) -> None:
        if self.pipe is not None:
            del self.pipe
            self.pipe = None
            torch.cuda.empty_cache()
            logger.info("Pipeline unloaded, VRAM freed")
