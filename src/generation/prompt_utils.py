from __future__ import annotations

import csv
import json
from collections import Counter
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


def select_prompts(
    prompts: list[dict],
    *,
    subjects: list[str] | None = None,
    limit: int | None = None,
    prompt_id: str | None = None,
) -> list[dict]:
    """Narrow a prompt file to the rows a run should process. The only place that happens.

    The obvious implementation — `prompts[:limit]` — silently disagrees with
    `personalization.subjects`, because prompt files are ordered by subject. On
    multisubject3.csv, `subjects=[dog5, cat2, duck_toy]` with `limit=4` used to
    select four dog5 rows and nothing else: three tokens loaded to analyse one
    subject, no error, and a report that looks entirely normal. So `limit` is
    per subject here, and the subject list filters the rows as well as the tokens.

    A subject-tagged file is one where any row carries `subject_id`. An untagged
    file (baseline.csv) ignores `subjects` and takes `limit` as a plain head().
    A named subject with no rows raises rather than quietly yielding an empty arm.
    """
    if prompt_id:
        selected = [p for p in prompts if p.get("id") == prompt_id]
        if not selected:
            known = ", ".join(str(p.get("id")) for p in prompts)
            raise ValueError(f"No prompt with id {prompt_id!r} (file has: {known})")
        return selected

    subjects = list(subjects or [])
    tagged = {p["subject_id"] for p in prompts if p.get("subject_id")}
    if subjects and tagged:
        missing = [s for s in subjects if s not in tagged]
        if missing:
            raise ValueError(
                f"personalization.subjects names {missing}, which the prompt file has no "
                f"rows for (it covers {sorted(tagged)}). Those subjects would get a trained "
                f"token that no prompt ever uses."
            )
        wanted = set(subjects)
        prompts = [p for p in prompts if p.get("subject_id") in wanted]

    if limit:
        kept: list[dict] = []
        seen: dict[str | None, int] = {}
        for entry in prompts:
            sid = entry.get("subject_id")
            seen[sid] = seen.get(sid, 0) + 1
            if seen[sid] <= limit:
                kept.append(entry)
        prompts = kept

    return prompts


def describe_prompts(prompts: list[dict]) -> str:
    """Count plus per-subject breakdown, so a run's scope is legible in its log."""
    counts = Counter(p.get("subject_id") for p in prompts)
    if set(counts) == {None}:
        return f"{len(prompts)} prompt(s)"
    breakdown = ", ".join(f"{sid or 'untagged'}:{n}" for sid, n in counts.items())
    return f"{len(prompts)} prompt(s) ({breakdown})"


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
