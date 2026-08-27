"""Cross-attention diagnosis: which part of a prompt actually acted on the image.

Regenerates a previous experiment's images with the SAME learned token, instrumenting
the denoising pass to record where each prompt segment's attention went. See
docs/../plan for the full rationale; the short version is that DINO/CLIP scores can
only say the result got worse, not which part of the conditioning stopped working.

    python scripts/analyze_attention.py --config configs/experiments/exp020_attention_multisubject.yaml \
        --reuse-personalization results/exp016_multisubject_baseline

The config's `personalization.subjects` selects which prompt rows are analysed, not
just which tokens are loaded; `--num-images` then caps prompts per subject.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.analysis.attention_metrics import HEADLINE, compute_metrics, span_map, summary_rows
from src.analysis.attention_store import AttentionStore, capture_cross_attention
from src.analysis.prompt_spans import build_token_spans
from src.generation.pipeline import SDXLPipeline
from src.generation.prompt_utils import (
    DEFAULT_NEGATIVE_PROMPT,
    describe_prompts,
    load_prompts,
    select_prompts,
)
from src.personalization.subject_prompt import segment_spans
from src.utils.config import load_config, save_config
from src.utils.io import collect_images, ensure_dir, load_metadata, save_image, save_metadata
from src.utils.logging import setup_logger

logger = setup_logger("analyze_attention")

# Spans that get their own overlay panel. "sep" and the specials have no spatial
# story worth a picture; their numbers are in the stats.
OVERLAY_SPANS = ("subject_token", "attribute", "scene")


def prepare_spans(pipeline: SDXLPipeline, entry: dict):
    """Composed prompt + token-index spans, cross-checked against the generation path.

    The spans are rebuilt from `inference_binding` rather than parsed out of the
    composed text, and then the text is required to match what `compose_subject_text`
    would have produced. If those two ever disagree the attention would be attributed
    to the wrong tokens while looking perfectly normal, so it fails here instead.
    """
    raw = entry["prompt"]
    subject_id = entry.get("subject_id")
    placeholder, attribute_prompt, position = pipeline.inference_binding(subject_id)

    composed, char_spans = segment_spans(
        raw, placeholder=placeholder, attribute_prompt=attribute_prompt, position=position
    )
    expected, _, _ = pipeline.compose_subject_text(raw, subject_id)
    if composed != expected:
        raise AssertionError(
            f"Span composition disagrees with the generation path:\n"
            f"  spans:      {composed!r}\n  generation: {expected!r}"
        )

    spans = build_token_spans(
        pipeline.pipe.tokenizer, composed, char_spans,
        tokenizer_2=pipeline.pipe.tokenizer_2,
    )
    return composed, spans


def analyze_one(
    pipeline: SDXLPipeline,
    entry: dict,
    seed: int,
    out_dir: Path,
    acfg,
    *,
    capture: bool = True,
) -> dict:
    """Generate one image, capture its cross-attention, write every artifact."""
    gen_cfg = pipeline.config.generation
    composed, spans = prepare_spans(pipeline, entry)
    negative = entry.get("negative_prompt", "") or DEFAULT_NEGATIVE_PROMPT

    if not capture:
        image = pipeline.generate(composed, negative, seed=seed)
        path = save_image(image, out_dir / f"{entry['id']}_seed{seed}.png")
        return {"image_path": str(path), "prompt": composed}

    store = AttentionStore(
        latent_height=gen_cfg.height // 8,
        latent_width=gen_cfg.width // 8,
        resolution=int(acfg.resolution),
        places=tuple(acfg.places),
        do_cfg=float(gen_cfg.guidance_scale) > 1.0,
    )
    with capture_cross_attention(pipeline.pipe.unet, store, tuple(acfg.places)):
        image = pipeline.generate(
            composed, negative, seed=seed, callback_on_step_end=store.on_step_end
        )

    if store.num_steps == 0:
        raise RuntimeError("No attention frames captured — check analysis.attention.places")

    case_dir = ensure_dir(out_dir / f"{entry['id']}_seed{seed}")
    image_path = save_image(image, case_dir / "image.png")

    stacked = store.stacked()
    metrics = compute_metrics(
        stacked, store.layers_per_step, spans, store.grid,
        top_tokens=int(acfg.top_tokens),
    )
    metrics["capture"] = store.summary()
    metrics["prompt"] = composed
    metrics["seed"] = seed
    metrics["prompt_id"] = entry["id"]
    metrics["subject_id"] = entry.get("subject_id")
    metrics["category"] = entry.get("category")

    save_metadata(metrics, case_dir / "attention_stats.json")
    save_metadata(spans.to_dict(), case_dir / "spans.json")

    _write_overlays(image, stacked, store, spans, metrics, case_dir, acfg)

    if bool(acfg.get("store_raw", True)):
        # The only artifact that cannot be recreated without another GPU run.
        np.savez(
            case_dir / "attention.npz",
            **{p: f.astype(np.float16) for p, f in stacked.items()},
        )

    total = metrics["scopes"][HEADLINE]["mass_total"]
    if abs(total - 1.0) > 1e-3:
        logger.warning(f"{entry['id']} seed{seed}: attention mass sums to {total:.4f}, not 1.0")

    return {
        "image_path": str(image_path),
        "prompt": composed,
        "metrics": metrics,
        "spans": spans,
    }


def _write_overlays(image, stacked, store, spans, metrics, case_dir, acfg) -> None:
    from src.analysis.attention_viz import overlay_grid

    alpha = float(acfg.overlay_alpha)
    headline = sum(stacked.values()).mean(axis=0) / float(store.total_layers)
    scope = metrics["scopes"][HEADLINE]["spans"]

    panels = []
    for label in OVERLAY_SPANS:
        idx = spans.groups.get(label)
        if not idx:
            continue
        stats = scope[label]
        panels.append((label, span_map(headline, idx), [
            label,
            f"mass {stats['mass_share']:.3f}  gini {stats['gini']:.3f}",
            f"top10 {stats['top10_mass']:.3f}",
        ]))
    if panels:
        overlay_grid(image, panels, store.grid, alpha=alpha).save(case_dir / "overlay_spans.png")

    token_panels = [
        (row["token"], span_map(headline, (row["index"],)),
         [f"{row['token']} [{row['label']}]", f"mass {row['mass_share']:.4f}"])
        for row in metrics["scopes"][HEADLINE]["per_token"][:8]
    ]
    if token_panels:
        overlay_grid(image, token_panels, store.grid, alpha=alpha, columns=3).save(
            case_dir / "overlay_tokens.png"
        )


def crosscheck_dino(cases: list[dict], config, source_results: Path) -> dict | None:
    """Score the regenerated images and compare with the source run's per-image scores.

    This is the plan's replacement for a byte-level image comparison: it verifies the
    equivalence that actually matters for the research claim — that the attention and
    the identity score describe the same image — and it is the only check that catches
    a wrong token being loaded, which leaves the attention maps looking entirely normal.
    """
    from src.evaluation.dino_identity import compute_dino_identity

    paths = [Path(c["image_path"]) for c in cases]
    subjects = [c["subject_id"] for c in cases]
    ours = compute_dino_identity(paths, config.paths.reference_dir, subjects)

    source_metrics = source_results / "metrics.json"
    source_images = Path(config.paths.output_dir) / source_results.name
    if not (source_metrics.exists() and source_images.is_dir()):
        logger.warning(f"No source run to cross-check against ({source_metrics})")
        return {"ours": ours, "reference": None}

    ref = (load_metadata(source_metrics).get("dino_identity") or {}).get("scores")
    if not ref:
        return {"ours": ours, "reference": None}
    by_name = dict(zip((p.name for p in collect_images(source_images)), ref))

    rows, deltas = [], []
    for case, score in zip(cases, ours["scores"]):
        name = Path(case["image_path"]).parent.name + ".png"
        theirs = by_name.get(name)
        delta = None if (theirs is None or score is None) else score - theirs
        if delta is not None:
            deltas.append(abs(delta))
        rows.append({"image": name, "ours": score, "source": theirs, "delta": delta})

    worst = max(deltas) if deltas else None
    logger.info(
        f"DINO cross-check vs {source_results.name}: "
        + (f"max |delta| = {worst:.4f} over {len(deltas)} images" if deltas
           else "no comparable images")
    )
    mismatches = _generation_mismatches(cases, source_images)
    if worst is not None and worst > 5e-3:
        if mismatches:
            # Attribute the difference to the settings that actually differ before
            # blaming the token — a shortened smoke run trips this every time.
            logger.warning(
                "Identity scores differ, explained by settings that differ from the "
                f"source run: {mismatches}"
            )
        else:
            logger.warning(
                "Regenerated images do not match the source run's identity scores "
                "despite identical settings — the token or caption differs from the "
                "run being explained, and the attention would describe a different image"
            )
    return {"ours": ours, "source_run": source_results.name, "per_image": rows,
            "max_abs_delta": worst, "generation_mismatches": mismatches}


def _generation_mismatches(cases: list[dict], source_images: Path) -> dict:
    """Generation settings where this run differs from the run it is explaining."""
    meta_path = source_images / "generation_metadata.json"
    if not meta_path.exists():
        return {}
    by_name = {
        Path(e["image_path"]).name: e
        for e in load_metadata(meta_path) if e.get("image_path")
    }
    diffs: dict[str, dict] = {}
    for case in cases:
        source = by_name.get(Path(case["image_path"]).parent.name + ".png")
        if not source:
            continue
        for key, value in (("prompt", case["prompt"]),
                           ("num_inference_steps", case["metrics"]["num_steps"])):
            if source.get(key) != value:
                entry = diffs.setdefault(key, {"images": 0, "source": source.get(key), "ours": value})
                entry["images"] += 1
    return diffs


def write_summary_csv(cases: list[dict], path: Path) -> None:
    rows = []
    for case in cases:
        metrics = case["metrics"]
        rows += summary_rows(metrics, case["spans"], {
            "prompt_id": metrics["prompt_id"],
            "seed": metrics["seed"],
            "subject_id": metrics["subject_id"],
            "category": metrics["category"],
            "dino": case.get("dino"),
            "prompt": metrics["prompt"],
        })
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    logger.info(f"Summary written to {path} ({len(rows)} rows)")


def main():
    parser = argparse.ArgumentParser(description="Capture and analyse SDXL cross-attention")
    parser.add_argument("--config", required=True, help="Experiment config YAML")
    parser.add_argument(
        "--reuse-personalization", required=True, metavar="RESULTS_DIR",
        help="Load learned tokens from a previous run. Required, not optional: at "
             "p_attribute>0 a retrained token is not the token whose behaviour is "
             "being explained, so the attention would not map back to that run's scores.",
    )
    parser.add_argument("--experiment-name", default=None)
    parser.add_argument(
        "--num-images", type=int, default=None,
        help="Limit prompts PER SUBJECT (not a head() over the file, which would drop "
             "whole subjects from a multisubject prompt file without saying so)",
    )
    parser.add_argument("--prompt-id", default=None, help="Analyse only this prompt id")
    parser.add_argument(
        "--no-capture", action="store_true",
        help="Generate without installing capture processors, into _nocapture/. The "
             "control arm proving capture does not alter the generated image.",
    )
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()

    config = load_config(args.config, args.overrides or None)
    experiment_name = args.experiment_name or Path(args.config).stem
    acfg = config.analysis.attention

    try:
        prompts = select_prompts(
            load_prompts(config.paths.prompts_file),
            subjects=list(config.personalization.subjects),
            limit=args.num_images,
            prompt_id=args.prompt_id,
        )
    except ValueError as exc:
        logger.error(str(exc))
        sys.exit(1)
    if not prompts:
        logger.error("No prompts selected")
        sys.exit(1)

    seeds = list(config.generation.seeds)
    results_dir = ensure_dir(Path(config.paths.results_dir) / experiment_name)
    save_config(config, results_dir / "config.yaml")

    logger.info(f"=== Attention analysis: {experiment_name} ===")
    logger.info(
        f"{describe_prompts(prompts)} x {len(seeds)} seed(s), capture={not args.no_capture}"
    )

    pipeline = SDXLPipeline(config)
    pipeline.load()

    cases: list[dict] = []
    try:
        from src.personalization.runner import load_registry

        registry = load_registry(args.reuse_personalization, config)
        pipeline.load_personalization(registry)

        out_dir = ensure_dir(
            results_dir / ("_nocapture" if args.no_capture else "attention")
        )
        with tqdm(total=len(prompts) * len(seeds), desc="Analysing") as pbar:
            for entry in prompts:
                for seed in seeds:
                    case = analyze_one(
                        pipeline, entry, seed, out_dir, acfg, capture=not args.no_capture
                    )
                    case["subject_id"] = entry.get("subject_id")
                    cases.append(case)
                    pbar.update(1)
    finally:
        pipeline.unload()

    if args.no_capture:
        logger.info(f"Wrote {len(cases)} uncaptured image(s) for comparison")
        return

    torch.cuda.empty_cache()
    crosscheck = crosscheck_dino(cases, config, Path(args.reuse_personalization))
    if crosscheck:
        save_metadata(crosscheck, results_dir / "dino_crosscheck.json")
        for case, score in zip(cases, crosscheck["ours"]["scores"]):
            case["dino"] = score

    write_summary_csv(cases, results_dir / "attention_summary.csv")
    _print_summary(cases)
    logger.info(f"=== Done: {results_dir} ===")


def _print_summary(cases: list[dict]) -> None:
    print("\n" + "=" * 78)
    print("CROSS-ATTENTION SUMMARY (headline scope: simple mean over all captured layers)")
    print("=" * 78)
    print(f"{'prompt':<14}{'seed':>6}{'DINO':>8}"
          f"{'token':>9}{'attr':>9}{'scene':>9}{'pad+eos':>9}{'tok.gini':>9}{'att.gini':>9}")
    print("-" * 78)
    def fmt(value: float | None, width: int = 9) -> str:
        return f"{value:{width}.3f}" if value is not None else "-".rjust(width)

    for case in cases:
        metrics = case["metrics"]
        spans = metrics["scopes"][HEADLINE]["spans"]

        def share(label: str) -> float | None:
            return (spans.get(label) or {}).get("content_share")

        special = sum(spans[l]["mass_share"] for l in ("eos", "pad") if l in spans)
        print(
            f"{metrics['prompt_id']:<14}{metrics['seed']:>6}"
            f"{fmt(case.get('dino'), 8)}"
            f"{fmt(share('subject_token'))}{fmt(share('attribute'))}{fmt(share('scene'))}"
            f"{fmt(special)}"
            f"{fmt((spans.get('subject_token') or {}).get('gini'))}"
            f"{fmt((spans.get('attribute') or {}).get('gini'))}"
        )
    print("=" * 78)
    print("token/attr/scene are content_share (renormalised over real words).")
    print("gini is spatial selectivity: 0 = attention spread flat, higher = pointing")
    print("somewhere. Normalised entropy saturates at this grid size; see the stats JSON.")


if __name__ == "__main__":
    main()
