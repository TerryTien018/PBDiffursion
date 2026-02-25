from __future__ import annotations

from pathlib import Path

import torch
from torchmetrics.image.inception import InceptionScore
import torchvision.transforms as T

from src.utils.io import collect_images, load_image
from src.utils.logging import setup_logger

logger = setup_logger(__name__)

IS_TRANSFORM = T.Compose([
    T.Resize((299, 299)),
    T.ToTensor(),
])


def compute_inception_score(
    image_paths: list[Path],
    splits: int = 10,
) -> dict:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    metric = InceptionScore(splits=splits).to(device)

    logger.info(f"Computing Inception Score for {len(image_paths)} images")

    for img_path in image_paths:
        image = load_image(img_path)
        tensor = IS_TRANSFORM(image).unsqueeze(0)
        tensor_uint8 = (tensor * 255).to(torch.uint8).to(device)
        metric.update(tensor_uint8)

    mean, std = metric.compute()
    logger.info(f"IS: {mean.item():.4f} ± {std.item():.4f}")

    return {
        "mean": mean.item(),
        "std": std.item(),
    }
