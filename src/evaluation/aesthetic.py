"""LAION Aesthetic Predictor v2.5 — MLP on CLIP ViT-L/14 embeddings.

Weights are auto-downloaded from the improved-aesthetic-predictor GitHub repo.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from src.utils.io import collect_images, load_image
from src.utils.logging import setup_logger

logger = setup_logger(__name__)

AESTHETIC_WEIGHTS_URL = (
    "https://github.com/christophschuhmann/improved-aesthetic-predictor"
    "/raw/main/sac%2Blogos%2Bava1-l14-linearMSE.pth"
)
WEIGHTS_CACHE = Path.home() / ".cache" / "aesthetic_predictor" / "sac+logos+ava1-l14-linearMSE.pth"


class AestheticMLP(nn.Module):
    """Lightweight MLP that maps CLIP embeddings to aesthetic scores."""

    def __init__(self, input_size: int = 768):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_size, 1024),
            nn.Dropout(0.2),
            nn.Linear(1024, 128),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.Dropout(0.1),
            nn.Linear(64, 16),
            nn.Linear(16, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


def _download_weights() -> Path:
    if WEIGHTS_CACHE.exists():
        return WEIGHTS_CACHE
    WEIGHTS_CACHE.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading aesthetic predictor weights...")
    import urllib.request
    urllib.request.urlretrieve(AESTHETIC_WEIGHTS_URL, WEIGHTS_CACHE)
    return WEIGHTS_CACHE


def _load_clip_and_mlp(device: str = "cuda"):
    import open_clip

    clip_model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-L-14", pretrained="openai", device=device,
    )
    clip_model.eval()

    weights_path = _download_weights()
    mlp = AestheticMLP(768)
    mlp.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
    mlp.to(device).eval()

    return clip_model, preprocess, mlp


def compute_aesthetic_score(
    image_paths: list[Path],
) -> dict:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    clip_model, preprocess, mlp = _load_clip_and_mlp(device)

    logger.info(f"Computing Aesthetic Score for {len(image_paths)} images")
    scores = []

    with torch.no_grad():
        for img_path in image_paths:
            image = load_image(img_path)
            tensor = preprocess(image).unsqueeze(0).to(device)
            features = clip_model.encode_image(tensor)

            # L2-normalize
            features = features / features.norm(dim=-1, keepdim=True)
            score = mlp(features.float()).item()
            scores.append(score)

    mean_score = sum(scores) / len(scores)
    logger.info(f"Aesthetic Score (mean): {mean_score:.4f}")

    return {
        "mean": mean_score,
        "scores": scores,
    }
