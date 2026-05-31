"""Load reference images for a subject from data/reference/<subject_id>/."""
from __future__ import annotations

from pathlib import Path

from PIL import Image

from src.utils.io import collect_images


def list_subjects(reference_dir: str | Path) -> list[str]:
    """Return all subject_ids = subdirectories under reference_dir that contain images."""
    reference_dir = Path(reference_dir)
    if not reference_dir.exists():
        return []
    subjects = []
    for child in sorted(reference_dir.iterdir()):
        if child.is_dir() and any(child.glob("*.png")) or any(child.glob("*.jpg")) or any(child.glob("*.jpeg")):
            subjects.append(child.name)
    return subjects


def load_reference_images(
    reference_dir: str | Path,
    subject_id: str,
    image_size: int = 512,
    min_images: int = 3,
    max_images: int = 5,
) -> list[Image.Image]:
    """Load 3–5 reference images for a subject, resized to image_size×image_size (center-cropped)."""
    subject_dir = Path(reference_dir) / subject_id
    if not subject_dir.is_dir():
        raise FileNotFoundError(f"No reference directory for subject '{subject_id}': {subject_dir}")

    paths = collect_images(subject_dir)
    if len(paths) < min_images:
        raise ValueError(
            f"Subject '{subject_id}' has {len(paths)} images, need ≥{min_images}"
        )
    paths = paths[:max_images]

    images = []
    for p in paths:
        img = Image.open(p).convert("RGB")
        # Center-crop to square then resize
        w, h = img.size
        side = min(w, h)
        left, top = (w - side) // 2, (h - side) // 2
        img = img.crop((left, top, left + side, top + side)).resize(
            (image_size, image_size), Image.BICUBIC
        )
        images.append(img)
    return images


if __name__ == "__main__":
    # Smoke: create a fake subject dir with 3 PNGs and load them.
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        sub = Path(tmp) / "fake_subject"
        sub.mkdir()
        for i in range(3):
            Image.new("RGB", (1024, 768), color=(i * 80, 50, 50)).save(sub / f"img{i}.png")
        imgs = load_reference_images(tmp, "fake_subject", image_size=256)
        assert len(imgs) == 3, f"expected 3, got {len(imgs)}"
        assert imgs[0].size == (256, 256), f"expected (256,256), got {imgs[0].size}"
        print("reference_loader smoke OK:", [im.size for im in imgs])
