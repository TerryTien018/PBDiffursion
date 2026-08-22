"""Unified evaluator — runs selected metrics sequentially to conserve VRAM."""
from __future__ import annotations

import json
import re
from pathlib import Path
from statistics import mean, stdev

import torch
from omegaconf import DictConfig

from src.utils.config import class_word_for
from src.utils.io import collect_images, ensure_dir, load_metadata, save_metadata
from src.utils.logging import setup_logger

logger = setup_logger(__name__)

AVAILABLE_METRICS = [
    "fid", "clip_score", "inception_score", "aesthetic_score", "image_reward",
    "clip_identity", "dino_identity",
]

_PLACEHOLDER_RE = re.compile(r"<([^<>]+)>")


def _evaluation_text(text: str, config: DictConfig) -> str:
    """Replace <placeholder> tokens with 'a {class word}' — the evaluation CLIP/reward models
    never learned the personalization token, so the literal placeholder would distort scores."""
    text = _PLACEHOLDER_RE.sub(lambda m: f"a {class_word_for(m.group(1), config)}", text)
    return re.sub(r"\s{2,}", " ", text).strip(" ,")


def _align_from_metadata(image_paths: list[Path], image_dir: Path) -> list[dict | None] | None:
    """Match each image to its generation_metadata.json entry by filename.
    Returns None when no usable metadata exists (caller falls back to prompt expansion)."""
    meta_path = image_dir / "generation_metadata.json"
    if not meta_path.exists():
        return None
    try:
        entries = load_metadata(meta_path)
    except Exception as e:
        logger.warning(f"Could not read {meta_path}: {e}")
        return None
    if not isinstance(entries, list):
        return None
    by_name = {Path(e["image_path"]).name: e for e in entries if e.get("image_path")}
    aligned = [by_name.get(p.name) for p in image_paths]
    matched = sum(a is not None for a in aligned)
    if matched < len(aligned):
        logger.warning(
            f"{len(aligned) - matched}/{len(aligned)} images missing from metadata; "
            "prompt-conditioned metrics skip them"
        )
    logger.info(f"Aligned {matched}/{len(aligned)} images via generation_metadata.json")
    return aligned


def _align_prompts(
    image_paths: list[Path],
    image_dir: Path,
    prompts: list[dict] | None,
    config: DictConfig,
) -> tuple[list[str | None], list[str | None]]:
    """Per-image evaluation texts and subject_ids, aligned to image_paths.

    Prefers generation_metadata.json (exact, order-independent). Falls back to expanding
    the prompt list sorted by id, which matches the sorted `<id>_seed<seed>.png` filenames
    only when every prompt produced the same number of images — hence the warning."""
    aligned = _align_from_metadata(image_paths, image_dir)
    if aligned is not None:
        texts = [
            _evaluation_text(e.get("raw_prompt") or e["prompt"], config) if e else None
            for e in aligned
        ]
        subjects = [e.get("subject_id") if e else None for e in aligned]
        return texts, subjects

    if prompts:
        entries = sorted(prompts, key=lambda p: str(p["id"]))
        if len(image_paths) % len(entries) == 0:
            repeat = len(image_paths) // len(entries)
            logger.warning(
                "No generation_metadata.json — aligning by id-sorted filename convention "
                f"({len(entries)} prompts × {repeat}); regenerate metadata for exact alignment"
            )
            expanded = [e for e in entries for _ in range(repeat)]
            texts = [_evaluation_text(e["prompt"], config) for e in expanded]
            subjects = [e.get("subject_id") for e in expanded]
            return texts, subjects
        logger.warning(
            f"Cannot align {len(entries)} prompts to {len(image_paths)} images "
            "(no metadata, counts not a multiple) — prompt-conditioned metrics will skip"
        )

    return [None] * len(image_paths), [None] * len(image_paths)


# Metrics scored over the prompt-filtered image subset rather than every image; their
# `scores` align to `prompted_subjects`, not to the full `subjects_per_image`.
_PROMPT_FILTERED_METRICS = ("clip_score", "image_reward")


def _attach_by_subject(result, subjects: list[str | None]) -> None:
    """Add a per-subject breakdown to a metric result, in place.

    A multi-subject run only buys anything if an effect can be checked for consistency
    across subjects — a pooled mean hides the case where one subject carries the gain.
    Metrics without per-image `scores` (FID, Inception) are left untouched.
    """
    if not isinstance(result, dict) or not result.get("scores") or not any(subjects):
        return
    groups: dict[str, list[float]] = {}
    for score, sid in zip(result["scores"], subjects):
        if score is None or not sid:
            continue
        groups.setdefault(sid, []).append(float(score))
    if not groups:
        return
    result["by_subject"] = {
        sid: {
            "mean": mean(vals),
            "std": stdev(vals) if len(vals) > 1 else 0.0,
            "n": len(vals),
        }
        for sid, vals in sorted(groups.items())
    }


def run_evaluation(
    image_dir: str | Path,
    config: DictConfig,
    prompts: list[dict] | None = None,
    reference_dir: str | Path | None = None,
) -> dict:
    image_dir = Path(image_dir)
    image_paths = collect_images(image_dir)
    if not image_paths:
        raise FileNotFoundError(f"No images found in {image_dir}")

    requested = config.evaluation.get("metrics", AVAILABLE_METRICS)
    logger.info(f"Running metrics: {requested} on {len(image_paths)} images")

    prompt_texts, subjects_per_image = _align_prompts(image_paths, image_dir, prompts, config)
    prompted = [
        (p, t, s) for p, t, s in zip(image_paths, prompt_texts, subjects_per_image) if t
    ]
    prompted_pairs = [(p, t) for p, t, _ in prompted]
    prompted_subjects = [s for _, _, s in prompted]

    results = {"image_count": len(image_paths), "image_dir": str(image_dir)}

    for metric_name in requested:
        logger.info(f"--- {metric_name} ---")
        try:
            if metric_name == "fid":
                ref_dir = reference_dir or config.paths.get("reference_dir")
                if ref_dir and Path(ref_dir).exists() and list(Path(ref_dir).iterdir()):
                    from src.evaluation.fid import compute_fid
                    results["fid"] = compute_fid(image_dir, ref_dir)
                else:
                    logger.warning("FID skipped: no reference images available")
                    results["fid"] = None

            elif metric_name == "clip_score":
                if prompted_pairs:
                    from src.evaluation.clip_score import compute_clip_score
                    imgs, texts = zip(*prompted_pairs)
                    results["clip_score"] = compute_clip_score(list(imgs), list(texts))
                else:
                    logger.warning("CLIP Score skipped: no prompt-aligned images")
                    results["clip_score"] = None

            elif metric_name == "inception_score":
                from src.evaluation.inception_score import compute_inception_score
                results["inception_score"] = compute_inception_score(image_paths)

            elif metric_name == "aesthetic_score":
                from src.evaluation.aesthetic import compute_aesthetic_score
                results["aesthetic_score"] = compute_aesthetic_score(image_paths)

            elif metric_name == "image_reward":
                if prompted_pairs:
                    from src.evaluation.image_reward import compute_image_reward
                    imgs, texts = zip(*prompted_pairs)
                    results["image_reward"] = compute_image_reward(list(imgs), list(texts))
                else:
                    logger.warning("ImageReward skipped: no prompt-aligned images")
                    results["image_reward"] = None

            elif metric_name == "clip_identity":
                if any(subjects_per_image):
                    ref_dir = reference_dir or config.paths.get("reference_dir")
                    from src.evaluation.clip_identity import compute_clip_identity
                    results["clip_identity"] = compute_clip_identity(
                        image_paths, ref_dir, subjects_per_image,
                        clip_model=config.evaluation.get("clip_model", "ViT-L-14"),
                        clip_pretrained=config.evaluation.get("clip_pretrained", "openai"),
                    )
                else:
                    logger.warning("clip_identity skipped: no image has a subject_id")
                    results["clip_identity"] = None

            elif metric_name == "dino_identity":
                if any(subjects_per_image):
                    ref_dir = reference_dir or config.paths.get("reference_dir")
                    from src.evaluation.dino_identity import compute_dino_identity
                    results["dino_identity"] = compute_dino_identity(
                        image_paths, ref_dir, subjects_per_image
                    )
                else:
                    logger.warning("dino_identity skipped: no image has a subject_id")
                    results["dino_identity"] = None

            else:
                logger.warning(f"Unknown metric: {metric_name}")

            _attach_by_subject(
                results.get(metric_name),
                prompted_subjects if metric_name in _PROMPT_FILTERED_METRICS
                else subjects_per_image,
            )

        except Exception as e:
            logger.error(f"{metric_name} failed: {e}")
            results[metric_name] = {"error": str(e)}

        torch.cuda.empty_cache()

    return results


_SUMMARY_ORDER = [
    "fid", "clip_score", "inception_score", "aesthetic_score",
    "image_reward", "clip_identity", "dino_identity",
]


def print_summary(results: dict) -> None:
    """Print the evaluation summary. Shared by evaluate.py and run_experiment.py so the
    two cannot drift apart as metric result shapes change."""
    print("\n" + "=" * 60)
    print("EVALUATION SUMMARY")
    print("=" * 60)
    print(f"Images evaluated: {results.get('image_count', 'N/A')}")

    for key in _SUMMARY_ORDER:
        value = results.get(key)
        if value is None:
            continue
        if isinstance(value, (int, float)):
            print(f"  {key}: {value:.4f}")
            continue
        if not isinstance(value, dict):
            continue
        if "error" in value:
            print(f"  {key}: ERROR - {value['error']}")
        elif value.get("mean") is not None:
            std = value.get("std")
            extra = f" ± {std:.4f}" if isinstance(std, (int, float)) else ""
            print(f"  {key}: {value['mean']:.4f}{extra}")
        else:
            print(f"  {key}: n/a (no valid scores)")
        for sid, agg in (value.get("by_subject") or {}).items():
            print(f"      {sid:<16} {agg['mean']:.4f} ± {agg['std']:.4f}  (n={agg['n']})")

    personalization = results.get("personalization") or {}
    if personalization:
        print("-" * 60)
        total = sum(e.get("train_seconds") or 0.0 for e in personalization.values())
        print(f"Fine-tune cost: {total:.1f}s total for {len(personalization)} subject(s)")
        for sid, e in personalization.items():
            secs, steps = e.get("train_seconds"), e.get("train_steps")
            if secs is None:
                continue
            rate = f" ({secs / steps * 1000:.1f} ms/step)" if steps else ""
            print(f"      {sid:<16} {secs:.1f}s / {steps} steps{rate}")
    print("=" * 60)


def save_results(results: dict, output_dir: str | Path, experiment_name: str = "default") -> Path:
    out = ensure_dir(Path(output_dir) / experiment_name)
    path = out / "metrics.json"
    save_metadata(results, path)
    logger.info(f"Results saved to {path}")
    return path
