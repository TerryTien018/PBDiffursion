from __future__ import annotations

from pathlib import Path

import torch
import open_clip

from src.utils.io import collect_images, load_image
from src.utils.logging import setup_logger

logger = setup_logger(__name__)


def compute_clip_score(
    image_paths: list[Path],
    prompts: list[str],
    model_name: str = "ViT-L-14",
    pretrained: str = "openai",
) -> dict:
    """Compute CLIP cosine similarity between images and prompts using open_clip."""
    if len(image_paths) != len(prompts):
        raise ValueError(
            f"Mismatch: {len(image_paths)} images vs {len(prompts)} prompts"
        )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _, preprocess = open_clip.create_model_and_transforms(
        model_name, pretrained=pretrained, device=device,
    )
    tokenizer = open_clip.get_tokenizer(model_name)
    model.eval()

    logger.info(f"Computing CLIP Score for {len(image_paths)} images")
    scores = []

    with torch.no_grad():
        for img_path, prompt in zip(image_paths, prompts):
            image = load_image(img_path)
            img_tensor = preprocess(image).unsqueeze(0).to(device)
            text_tokens = tokenizer([prompt]).to(device)

            img_features = model.encode_image(img_tensor)
            txt_features = model.encode_text(text_tokens)

            img_features = img_features / img_features.norm(dim=-1, keepdim=True)
            txt_features = txt_features / txt_features.norm(dim=-1, keepdim=True)

            similarity = (img_features @ txt_features.T).item()
            # Scale to percentage (standard CLIP Score convention: cosine * 100)
            scores.append(similarity * 100)

    mean_score = sum(scores) / len(scores)
    logger.info(f"CLIP Score (mean): {mean_score:.4f}")

    return {
        "mean": mean_score,
        "scores": scores,
        "model": f"{model_name}/{pretrained}",
    }
