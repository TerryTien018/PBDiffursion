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
