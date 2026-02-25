from __future__ import annotations

from pathlib import Path

import torch

from src.utils.io import collect_images, load_image
from src.utils.logging import setup_logger

logger = setup_logger(__name__)


def compute_image_reward(
    image_paths: list[Path],
    prompts: list[str],
) -> dict:
    if len(image_paths) != len(prompts):
        raise ValueError(
            f"Mismatch: {len(image_paths)} images vs {len(prompts)} prompts"
        )

    import ImageReward as IR
    model = IR.load("ImageReward-v1.0")

    logger.info(f"Computing ImageReward for {len(image_paths)} images")
    scores = []

    for img_path, prompt in zip(image_paths, prompts):
        score = model.score(prompt, str(img_path))
        scores.append(score)

    mean_score = sum(scores) / len(scores)
    logger.info(f"ImageReward (mean): {mean_score:.4f}")

    del model
    torch.cuda.empty_cache()

    return {
        "mean": mean_score,
        "scores": scores,
    }
