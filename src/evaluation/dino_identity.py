"""DINO-based identity metric. Measures instance-level identity (better than CLIP for
fine-grained subject preservation). Uses DINO ViT-S/16 via torch.hub."""
from __future__ import annotations

from pathlib import Path
from statistics import mean, stdev

import torch
from PIL import Image
from torchvision import transforms


def _l2(x: torch.Tensor) -> torch.Tensor:
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-8)


def _make_transform(image_size: int = 224) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize(int(image_size * 256 / 224), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])


def compute_dino_identity(
    image_paths: list[Path],
    reference_root: str | Path,
    subjects_per_image: list[str | None],
    model_name: str = "dino_vits16",
) -> dict:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = torch.hub.load("facebookresearch/dino:main", model_name).to(device).eval()
    tf = _make_transform()

    ref_root = Path(reference_root)
    unique_subjects = sorted({s for s in subjects_per_image if s})
    ref_means: dict[str, torch.Tensor | None] = {}
    for sid in unique_subjects:
        sub_dir = ref_root / sid
        if not sub_dir.is_dir():
            ref_means[sid] = None
            continue
        ref_imgs = [Image.open(p).convert("RGB") for p in sorted(sub_dir.iterdir())
                    if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp")]
        if not ref_imgs:
            ref_means[sid] = None
            continue
        with torch.no_grad():
            batch = torch.stack([tf(im) for im in ref_imgs]).to(device)
            feats = _l2(model(batch))
            ref_means[sid] = _l2(feats.mean(dim=0, keepdim=True))

    scores: list[float | None] = []
    with torch.no_grad():
        for path, sid in zip(image_paths, subjects_per_image):
            if not sid or ref_means.get(sid) is None:
                scores.append(None)
                continue
            img = tf(Image.open(path).convert("RGB")).unsqueeze(0).to(device)
            feat = _l2(model(img))
            sim = (feat @ ref_means[sid].T).squeeze().item()
            scores.append(float(sim))

    valid = [s for s in scores if s is not None]
    return {
        "mean": mean(valid) if valid else None,
        "std": stdev(valid) if len(valid) > 1 else 0.0,
        "scores": scores,
        "model": model_name,
    }


if __name__ == "__main__":
    print("dino_identity module loaded (full run requires DINO download + GPU)")
