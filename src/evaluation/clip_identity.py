"""Identity-preservation metric: cosine similarity between generated and reference images,
in CLIP image-embedding space. Reuses the same open_clip checkpoint the aesthetic metric uses
so a second CLIP doesn't have to load."""
from __future__ import annotations

from pathlib import Path
from statistics import mean, stdev

import torch
from PIL import Image


def _l2(x: torch.Tensor) -> torch.Tensor:
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-8)


def compute_clip_identity(
    image_paths: list[Path],
    reference_root: str | Path,
    subjects_per_image: list[str | None],
    clip_model: str = "ViT-L-14",
    clip_pretrained: str = "openai",
) -> dict:
    """For each image with a known subject_id, compare to the mean reference embedding of that subject.
    Images with no subject are skipped (their score is None and excluded from mean/std)."""
    import open_clip

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _, preprocess = open_clip.create_model_and_transforms(clip_model, pretrained=clip_pretrained)
    model = model.to(device).eval()

    # Precompute mean reference embedding per unique subject.
    ref_root = Path(reference_root)
    unique_subjects = sorted({s for s in subjects_per_image if s})
    ref_means: dict[str, torch.Tensor] = {}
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
            batch = torch.stack([preprocess(im) for im in ref_imgs]).to(device)
            feats = _l2(model.encode_image(batch))
            ref_means[sid] = _l2(feats.mean(dim=0, keepdim=True))

    scores: list[float | None] = []
    with torch.no_grad():
        for path, sid in zip(image_paths, subjects_per_image):
            if not sid or ref_means.get(sid) is None:
                scores.append(None)
                continue
            img = preprocess(Image.open(path).convert("RGB")).unsqueeze(0).to(device)
            feat = _l2(model.encode_image(img))
            sim = (feat @ ref_means[sid].T).squeeze().item()
            scores.append(float(sim))

    valid = [s for s in scores if s is not None]
    return {
        "mean": mean(valid) if valid else None,
        "std": stdev(valid) if len(valid) > 1 else 0.0,
        "scores": scores,
        "model": f"{clip_model}/{clip_pretrained}",
    }


if __name__ == "__main__":
    print("clip_identity module loaded (full run requires CLIP weights + GPU)")
