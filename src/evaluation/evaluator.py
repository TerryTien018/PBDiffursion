"""Unified evaluator — runs selected metrics sequentially to conserve VRAM."""
from __future__ import annotations

import json
from pathlib import Path

import torch
from omegaconf import DictConfig

from src.utils.io import collect_images, ensure_dir, save_metadata
from src.utils.logging import setup_logger

logger = setup_logger(__name__)

AVAILABLE_METRICS = [
    "fid", "clip_score", "inception_score", "aesthetic_score", "image_reward",
    "clip_identity", "dino_identity",
]


def run_evaluation(
    image_dir: str | Path,
    config: DictConfig,
    prompts: list[dict] | None = None,
    reference_dir: str | Path | None = None,
) -> dict:
    image_dir = Path(image_dir)
    image_paths = collect_images(image_dir)
    if not image_paths:
        raise FileNotFoundError(f"No images found in {image_dir}")

    requested = config.evaluation.get("metrics", AVAILABLE_METRICS)
    logger.info(f"Running metrics: {requested} on {len(image_paths)} images")

    prompt_texts = None
    if prompts:
        prompt_texts = [p["prompt"] for p in prompts]
        if len(prompt_texts) != len(image_paths) and len(image_paths) % len(prompt_texts) == 0:
            repeat = len(image_paths) // len(prompt_texts)
            logger.info(f"Expanding {len(prompt_texts)} prompts × {repeat} to match {len(image_paths)} images")
            prompt_texts = [t for t in prompt_texts for _ in range(repeat)]

    results = {"image_count": len(image_paths), "image_dir": str(image_dir)}

    for metric_name in requested:
        logger.info(f"--- {metric_name} ---")
        try:
            if metric_name == "fid":
                ref_dir = reference_dir or config.paths.get("reference_dir")
                if ref_dir and Path(ref_dir).exists() and list(Path(ref_dir).iterdir()):
                    from src.evaluation.fid import compute_fid
                    results["fid"] = compute_fid(image_dir, ref_dir)
                else:
                    logger.warning("FID skipped: no reference images available")
                    results["fid"] = None

            elif metric_name == "clip_score":
                if prompt_texts and len(prompt_texts) == len(image_paths):
                    from src.evaluation.clip_score import compute_clip_score
                    results["clip_score"] = compute_clip_score(image_paths, prompt_texts)
                else:
                    logger.warning("CLIP Score skipped: prompt count != image count")
                    results["clip_score"] = None

            elif metric_name == "inception_score":
                from src.evaluation.inception_score import compute_inception_score
                results["inception_score"] = compute_inception_score(image_paths)

            elif metric_name == "aesthetic_score":
                from src.evaluation.aesthetic import compute_aesthetic_score
                results["aesthetic_score"] = compute_aesthetic_score(image_paths)

            elif metric_name == "image_reward":
                if prompt_texts and len(prompt_texts) == len(image_paths):
                    from src.evaluation.image_reward import compute_image_reward
                    results["image_reward"] = compute_image_reward(image_paths, prompt_texts)
                else:
                    logger.warning("ImageReward skipped: prompt count != image count")
                    results["image_reward"] = None

            elif metric_name == "clip_identity":
                subjects = [p.get("subject_id") for p in prompts] if prompts else None
                if subjects and len(subjects) == len(image_paths):
                    pass
                elif subjects and len(image_paths) % len(subjects) == 0:
                    repeat = len(image_paths) // len(subjects)
                    subjects = [s for s in subjects for _ in range(repeat)]
                else:
                    logger.warning("clip_identity skipped: cannot align subjects to images")
                    results["clip_identity"] = None
                    torch.cuda.empty_cache()
                    continue
                ref_dir = reference_dir or config.paths.get("reference_dir")
                from src.evaluation.clip_identity import compute_clip_identity
                results["clip_identity"] = compute_clip_identity(
                    image_paths, ref_dir, subjects,
                    clip_model=config.evaluation.get("clip_model", "ViT-L-14"),
                    clip_pretrained=config.evaluation.get("clip_pretrained", "openai"),
                )

            elif metric_name == "dino_identity":
                subjects = [p.get("subject_id") for p in prompts] if prompts else None
                if subjects and len(subjects) == len(image_paths):
                    pass
                elif subjects and len(image_paths) % len(subjects) == 0:
                    repeat = len(image_paths) // len(subjects)
                    subjects = [s for s in subjects for _ in range(repeat)]
                else:
                    logger.warning("dino_identity skipped: cannot align subjects to images")
                    results["dino_identity"] = None
                    torch.cuda.empty_cache()
                    continue
                ref_dir = reference_dir or config.paths.get("reference_dir")
                from src.evaluation.dino_identity import compute_dino_identity
                results["dino_identity"] = compute_dino_identity(image_paths, ref_dir, subjects)

            else:
                logger.warning(f"Unknown metric: {metric_name}")

        except Exception as e:
            logger.error(f"{metric_name} failed: {e}")
            results[metric_name] = {"error": str(e)}

        torch.cuda.empty_cache()

    return results


def save_results(results: dict, output_dir: str | Path, experiment_name: str = "default") -> Path:
    out = ensure_dir(Path(output_dir) / experiment_name)
    path = out / "metrics.json"
    save_metadata(results, path)
    logger.info(f"Results saved to {path}")
    return path
