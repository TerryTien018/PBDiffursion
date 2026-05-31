from __future__ import annotations

import csv
import json
from pathlib import Path
from itertools import product


def load_prompts_csv(path: str | Path) -> list[dict]:
    path = Path(path)
    prompts = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            entry = {
                "id": row.get("id", f"p{i:04d}"),
                "prompt": row["prompt"],
                "negative_prompt": row.get("negative_prompt", ""),
            }
            if "category" in row:
                entry["category"] = row["category"]
            subject_id = row.get("subject_id", "").strip()
            if subject_id:
                entry["subject_id"] = subject_id
            prompts.append(entry)
    return prompts


def load_prompts_json(path: str | Path) -> list[dict]:
    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        for i, entry in enumerate(data):
            entry.setdefault("id", f"p{i:04d}")
            entry.setdefault("negative_prompt", "")
        return data
    raise ValueError(f"Expected a list of prompt dicts, got {type(data)}")


def load_prompts(path: str | Path) -> list[dict]:
    path = Path(path)
    if path.suffix == ".csv":
        return load_prompts_csv(path)
    elif path.suffix == ".json":
        return load_prompts_json(path)
    raise ValueError(f"Unsupported prompt file format: {path.suffix}")


def build_prompt_variants(
    subjects: list[str],
    styles: list[str] | None = None,
    quality_modifiers: list[str] | None = None,
    negative_prompt: str = "",
) -> list[dict]:
    """Generate prompt combinations from subject × style × quality modifier."""
    styles = styles or [""]
    quality_modifiers = quality_modifiers or [""]

    prompts = []
    for i, (subject, style, quality) in enumerate(product(subjects, styles, quality_modifiers)):
        parts = [p for p in [subject, style, quality] if p]
        prompt_text = ", ".join(parts)
        prompts.append({
            "id": f"v{i:04d}",
            "prompt": prompt_text,
            "negative_prompt": negative_prompt,
            "subject": subject,
            "style": style,
            "quality_modifier": quality,
        })
    return prompts


DEFAULT_NEGATIVE_PROMPT = (
    "lowres, bad anatomy, bad hands, text, error, missing fingers, "
    "extra digit, fewer digits, cropped, worst quality, low quality, "
    "normal quality, jpeg artifacts, signature, watermark, username, blurry"
)
