from pathlib import Path
import json
from datetime import datetime

from PIL import Image


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_image(image: Image.Image, path: str | Path) -> Path:
    path = Path(path)
    ensure_dir(path.parent)
    image.save(path, quality=95)
    return path


def save_metadata(metadata: dict, path: str | Path) -> Path:
    path = Path(path)
    ensure_dir(path.parent)
    path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False))
    return path


def load_metadata(path: str | Path) -> dict:
    return json.loads(Path(path).read_text())


def load_image(path: str | Path) -> Image.Image:
    return Image.open(path).convert("RGB")


def collect_images(directory: str | Path, extensions=(".png", ".jpg", ".jpeg", ".webp")) -> list[Path]:
    directory = Path(directory)
    if not directory.exists():
        raise FileNotFoundError(f"Directory not found: {directory}")
    images = sorted(
        p for p in directory.iterdir()
        if p.suffix.lower() in extensions and p.is_file()
    )
    return images


def generate_experiment_id(prefix: str = "exp") -> str:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"{prefix}_{timestamp}"
