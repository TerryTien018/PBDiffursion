"""Unified evaluator — runs selected metrics sequentially to conserve VRAM.

Metrics are declared in `REGISTRY`, one `MetricSpec` each, next to nothing else.
A spec states its name, what inputs it needs, whether its scores align to the
prompt-filtered subset, and how config maps to its parameters. `run_evaluation`
is then a single loop: check needs, run, attach the per-subject breakdown, free
VRAM. Adding a metric is one entry — it used to be five edit sites (the metric
list, the if/elif chain, the summary order, the prompt-filtered tuple, and the
config default), which is how `config.evaluation.clip_model` came to reach
clip_identity but not clip_score.

The sequential lazy-load convention is unchanged and now enforced in one place:
each runner imports its model inside the call, and the loop empties the cache
after every metric. Loading FID + CLIP + Aesthetic + ImageReward at once OOMs
typical GPUs.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, stdev
from typing import Callable

import torch
from omegaconf import DictConfig

from src.utils.config import class_word_for
from src.utils.io import collect_images, ensure_dir, load_metadata, save_metadata
from src.utils.logging import setup_logger

logger = setup_logger(__name__)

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


@dataclass(frozen=True)
class EvaluationContext:
    """Everything the metrics draw on, resolved once before the loop."""

    image_dir: Path
    image_paths: list[Path]
    # (path, evaluation text) for images that could be aligned to a prompt.
    prompted_pairs: list[tuple[Path, str]]
    # subject_ids aligned to prompted_pairs (NOT to image_paths).
    prompted_subjects: list[str | None]
    # subject_ids aligned to image_paths.
    subjects_per_image: list[str | None]
    reference_dir: str | None
    config: DictConfig

    @property
    def prompted_images(self) -> list[Path]:
        return [p for p, _ in self.prompted_pairs]

    @property
    def prompted_texts(self) -> list[str]:
        return [t for _, t in self.prompted_pairs]

    def clip_checkpoint(self) -> tuple[str, str]:
        """The CLIP the evaluation is configured to use. Every CLIP-backed metric
        must read it from here — hand-wiring is what let clip_score drift."""
        ev = self.config.evaluation
        return (
            ev.get("clip_model", "ViT-L-14") or "ViT-L-14",
            ev.get("clip_pretrained", "openai") or "openai",
        )


# A requirement is a named precondition plus the reason logged when it is unmet.
# Unmet requirements skip the metric with a warning and a None result — partial
# results stay usable rather than failing the whole run.
_REQUIREMENTS: dict[str, tuple[Callable[[EvaluationContext], bool], str]] = {
    "prompts": (
        lambda ctx: bool(ctx.prompted_pairs),
        "no prompt-aligned images",
    ),
    "subjects": (
        lambda ctx: any(ctx.subjects_per_image),
        "no image has a subject_id",
    ),
    "reference_images": (
        lambda ctx: bool(
            ctx.reference_dir
            and Path(ctx.reference_dir).exists()
            and list(Path(ctx.reference_dir).iterdir())
        ),
        "no reference images available",
    ),
}


@dataclass(frozen=True)
class MetricSpec:
    """One metric's declaration. Lives next to the metric, not in a dispatcher."""

    name: str
    run: Callable[[EvaluationContext], object]
    # Preconditions from _REQUIREMENTS; unmet -> skipped with a warning.
    needs: tuple[str, ...] = ()
    # True when the metric scores the prompt-filtered subset, so its per-image
    # `scores` align to prompted_subjects rather than subjects_per_image.
    prompt_filtered: bool = False


def _run_fid(ctx: EvaluationContext):
    from src.evaluation.fid import compute_fid

    return compute_fid(ctx.image_dir, ctx.reference_dir)


def _run_clip_score(ctx: EvaluationContext):
    from src.evaluation.clip_score import compute_clip_score

    model, pretrained = ctx.clip_checkpoint()
    return compute_clip_score(
        ctx.prompted_images, ctx.prompted_texts,
        model_name=model, pretrained=pretrained,
    )


def _run_inception_score(ctx: EvaluationContext):
    from src.evaluation.inception_score import compute_inception_score

    return compute_inception_score(ctx.image_paths)


def _run_aesthetic_score(ctx: EvaluationContext):
    from src.evaluation.aesthetic import compute_aesthetic_score

    return compute_aesthetic_score(ctx.image_paths)


def _run_image_reward(ctx: EvaluationContext):
    from src.evaluation.image_reward import compute_image_reward

    return compute_image_reward(ctx.prompted_images, ctx.prompted_texts)


def _run_clip_identity(ctx: EvaluationContext):
    from src.evaluation.clip_identity import compute_clip_identity

    model, pretrained = ctx.clip_checkpoint()
    return compute_clip_identity(
        ctx.image_paths, ctx.reference_dir, ctx.subjects_per_image,
        clip_model=model, clip_pretrained=pretrained,
    )


def _run_dino_identity(ctx: EvaluationContext):
    from src.evaluation.dino_identity import compute_dino_identity

    return compute_dino_identity(
        ctx.image_paths, ctx.reference_dir, ctx.subjects_per_image
    )


# Registry order is execution order and summary order.
REGISTRY: tuple[MetricSpec, ...] = (
    MetricSpec("fid", _run_fid, needs=("reference_images",)),
    MetricSpec("clip_score", _run_clip_score, needs=("prompts",), prompt_filtered=True),
    MetricSpec("inception_score", _run_inception_score),
    MetricSpec("aesthetic_score", _run_aesthetic_score),
    MetricSpec("image_reward", _run_image_reward, needs=("prompts",), prompt_filtered=True),
    MetricSpec("clip_identity", _run_clip_identity, needs=("subjects",)),
    MetricSpec("dino_identity", _run_dino_identity, needs=("subjects",)),
)

_BY_NAME = {spec.name: spec for spec in REGISTRY}
AVAILABLE_METRICS = [spec.name for spec in REGISTRY]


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

    ctx = EvaluationContext(
        image_dir=image_dir,
        image_paths=image_paths,
        prompted_pairs=prompted_pairs,
        prompted_subjects=prompted_subjects,
        subjects_per_image=subjects_per_image,
        reference_dir=reference_dir or config.paths.get("reference_dir"),
        config=config,
    )

    results = {"image_count": len(image_paths), "image_dir": str(image_dir)}

    for metric_name in requested:
        spec = _BY_NAME.get(metric_name)
        if spec is None:
            logger.warning(f"Unknown metric: {metric_name}")
            continue

        logger.info(f"--- {metric_name} ---")

        unmet = [r for r in spec.needs if not _REQUIREMENTS[r][0](ctx)]
        if unmet:
            logger.warning(f"{metric_name} skipped: {_REQUIREMENTS[unmet[0]][1]}")
            results[metric_name] = None
            continue

        try:
            results[metric_name] = spec.run(ctx)
            _attach_by_subject(
                results[metric_name],
                ctx.prompted_subjects if spec.prompt_filtered else ctx.subjects_per_image,
            )
        except Exception as e:
            logger.error(f"{metric_name} failed: {e}")
            results[metric_name] = {"error": str(e)}

        torch.cuda.empty_cache()

    return results


_SUMMARY_ORDER = AVAILABLE_METRICS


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
