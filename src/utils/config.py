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
        "vlm": {
            "model": "Salesforce/blip2-opt-2.7b",
            "max_attr_tokens": 60,
            "prompt": "Describe the subject in 1-2 sentences focusing on colour, shape, texture, distinctive markings, and pose. Do not describe the background.",
        },
        "inversion": {
            "num_steps": 80,
            "learning_rate": 5.0e-3,
            "lr_schedule": "cosine",
            "lr_min": 1.0e-3,
            "batch_size": 1,
            "init_strategy": "clip_image",
            "placeholder_token": "<S*>",
            "save_intermediate": False,
            "image_size": 512,
        },
        "inference": {
            "use_attribute_prompt": True,
            "attribute_prompt_position": "prefix",
        },
    },
}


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
