import re
from pathlib import Path

from omegaconf import OmegaConf, DictConfig


DEFAULT_CONFIG = {
    "model": {
        "name": "stabilityai/stable-diffusion-xl-base-1.0",
        "dtype": "float16",
        "variant": "fp16",
        "scheduler": "EulerDiscreteScheduler",
    },
    "generation": {
        "height": 1024,
        "width": 1024,
        "num_inference_steps": 50,
        "guidance_scale": 7.5,
        "seeds": [42],
        "batch_size": 1,
    },
    "evaluation": {
        "metrics": ["clip_score", "inception_score", "aesthetic_score", "image_reward"],
        "clip_model": "ViT-L-14",
        "clip_pretrained": "openai",
    },
    "analysis": {
        # Cross-attention capture (scripts/analyze_attention.py). `places` are UNet
        # attn_processor key prefixes; at 1024x1024 these three are the 32x32 blocks,
        # SDXL's semantic level. Adding the 64x64 blocks costs 30-50% more time.
        "attention": {
            "resolution": 32,
            "places": ["down_blocks.2", "mid_block", "up_blocks.0"],
            "store_raw": True,
            "top_tokens": 12,
            "overlay_alpha": 0.55,
        },
    },
    "paths": {
        "output_dir": "data/generated",
        "reference_dir": "data/reference",
        "results_dir": "results",
        "prompts_file": None,
    },
    "personalization": {
        "enabled": False,
        "reference_dir": "data/reference",
        "subjects": [],
        # subject_id -> class word, used for token init and evaluation text.
        # Unlisted subjects fall back to the id minus trailing digits/underscores.
        "class_words": {},
        "vlm": {
            "model": "Salesforce/blip2-opt-2.7b",
            "max_attr_tokens": 60,
            "prompt": "Question: Describe the main subject's appearance and distinctive features. Answer:",
            # CLIP re-rank of caption candidates against the reference photos, replacing
            # the longest-cleaned-caption heuristic (which picked BLIP-2's hallucinated
            # tail in exp011). null clip_model/pretrained -> reuse evaluation's CLIP.
            "rerank": {
                "enabled": False,
                "clip_model": None,
                "clip_pretrained": None,
            },
        },
        "inversion": {
            "num_steps": 1000,
            "learning_rate": 1.0e-3,
            "lr_schedule": "cosine",
            "lr_min": 1.0e-4,
            "init_strategy": "class_word",
            "placeholder_token": "<S*>",
            "norm_clamp_ratio": 1.5,
            "seed": 42,
            "image_size": 512,
            "prompt_bank": {
                # null templates -> DEFAULT_PROMPT_TEMPLATES in token_inverter.py
                "templates": None,
                # probability a training step's prompt carries the VLM caption
                # alongside the token; 0 = TI-only ablation
                "p_attribute": 0.5,
            },
        },
        "inference": {
            "use_attribute_prompt": True,
            "attribute_prompt_position": "prefix",
        },
    },
}


def class_word_for(subject_id: str, config: DictConfig) -> str:
    """Class word for a subject (token init + evaluation text)."""
    words = OmegaConf.select(config, "personalization.class_words") or {}
    if subject_id in words and words[subject_id]:
        return str(words[subject_id])
    return re.sub(r"[\d_]+$", "", subject_id).replace("_", " ") or "subject"


def load_config(config_path: str | Path | None = None, overrides: list[str] | None = None) -> DictConfig:
    base = OmegaConf.create(DEFAULT_CONFIG)

    if config_path:
        config_path = Path(config_path)
        if not config_path.exists():
            raise FileNotFoundError(f"Config file not found: {config_path}")
        user_cfg = OmegaConf.load(config_path)
        base = OmegaConf.merge(base, user_cfg)

    if overrides:
        cli_cfg = OmegaConf.from_dotlist(overrides)
        base = OmegaConf.merge(base, cli_cfg)

    return base


def save_config(config: DictConfig, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(config, path)
