"""Turn captured cross-attention into numbers that can be compared across prompts.

Cross-attention softmaxes over the 77 CLIP key positions, so each query's weights
sum to 1 and "how much attention did this part of the prompt get" is a share of a
fixed budget — a well-defined quantity, unlike anything read off a heatmap by eye.

Three corrections separate a meaningful share from a misleading one:

  - **Specials are their own category.** A dog5 prompt uses 16-19 of the 77 positions;
    the rest are EOS/pad. `content_share` renormalises over real words so segment
    differences are not divided by a term that moves with prompt length. Measured on
    SDXL these specials turn out to take only 6-8% of the mass (BOS ~0.000), so the
    correction is small here — but it is prompt-length dependent, which is exactly
    the confound a recontextualization comparison would otherwise walk into.

  - **Segments have very different token counts.** `<dog5>` is one token, its VLM
    caption is eleven. Under perfectly uniform attention the caption would score
    11x higher, so `per_token_share` (share divided by token count) is the fair
    cross-segment comparison; raw `mass_share` is the fair cross-prompt one.

  - **Mass is not focus.** A span can hold its share while spreading it over the
    whole canvas — separating "the token lost attention" from "the token kept
    attention but stopped pointing anywhere" is H1 versus H2 in the plan. Normalised
    entropy cannot do it here: across 1024 grid cells the `log(Q)` denominator maps
    every real attention map, structured or flat, into 0.99+. `gini` and `top10_mass`
    are reported instead and resolve the range that actually occurs.

Everything is reported for the headline scope (simple mean over all captured layers)
and per UNet place, because down/mid/up disagreeing is itself a finding: a token read
in the encoder but not used in the decoder is a different failure from one never read.
"""
from __future__ import annotations

import numpy as np

from src.analysis.prompt_spans import CONTENT_LABELS, SPECIAL_LABELS, TokenSpans

HEADLINE = "all"


def _entropy(weights: np.ndarray) -> float:
    """Spatial entropy of one span's attention map, normalised to [0, 1].

    Kept for completeness, but it saturates: over 1024 grid cells the `log(Q)`
    denominator pushes every real attention map into 0.99+, including maps with
    obvious structure. Read `gini` and `top10_mass` instead — this is why.
    """
    total = float(weights.sum())
    if total <= 0:
        return float("nan")
    p = weights.astype(np.float64) / total
    nz = p[p > 0]
    return float(-(nz * np.log(nz)).sum() / np.log(len(p)))


def _gini(weights: np.ndarray) -> float:
    """Inequality of one span's attention across the grid: 0 = flat, 1 = one cell.

    The measure of spatial selectivity that actually resolves at this grid size.
    Real maps here sit around 0.1-0.4, a range normalised entropy compresses into
    its last two decimal places.
    """
    total = float(weights.sum())
    if total <= 0:
        return float("nan")
    x = np.sort(weights.astype(np.float64))
    n = len(x)
    rank = np.arange(1, n + 1)
    return float(((2 * rank - n - 1) * x).sum() / (n * total))


def _top_mass(weights: np.ndarray, fraction: float = 0.1) -> float:
    """Share of a span's attention held by its most-attended `fraction` of cells.

    Directly readable: a flat map scores `fraction` itself (0.1), so anything above
    that is spatial selectivity, in the same units as the number it is compared to.
    """
    total = float(weights.sum())
    if total <= 0:
        return float("nan")
    k = max(1, round(fraction * len(weights)))
    return float(np.sort(weights.astype(np.float64))[-k:].sum() / total)


def _centroid(weights: np.ndarray, grid: tuple[int, int]) -> list[float] | None:
    total = float(weights.sum())
    if total <= 0:
        return None
    h, w = grid
    m = weights.reshape(h, w).astype(np.float64) / total
    ys = float((m.sum(axis=1) * np.arange(h)).sum() / max(h - 1, 1))
    xs = float((m.sum(axis=0) * np.arange(w)).sum() / max(w - 1, 1))
    return [ys, xs]


def span_map(attn: np.ndarray, indices: tuple[int, ...]) -> np.ndarray:
    """Per-query attention mass going to one span. `attn` is (queries, keys)."""
    if not indices:
        return np.zeros(attn.shape[0], dtype=np.float64)
    return attn[:, list(indices)].sum(axis=1).astype(np.float64)


def _span_stats(attn: np.ndarray, spans: TokenSpans, grid: tuple[int, int]) -> dict:
    """mass / content / per-token share and spatial statistics, per span label."""
    maps = {label: span_map(attn, idx) for label, idx in spans.groups.items()}
    mass = {label: float(m.mean()) for label, m in maps.items()}
    content_total = sum(mass.get(label, 0.0) for label in CONTENT_LABELS) or float("nan")

    out = {}
    for label, idx in spans.groups.items():
        n = len(idx)
        out[label] = {
            "n_tokens": n,
            "mass_share": mass[label],
            "per_token_share": mass[label] / n if n else None,
            "content_share": (
                mass[label] / content_total if label in CONTENT_LABELS else None
            ),
            "spatial_entropy": _entropy(maps[label]),
            "gini": _gini(maps[label]),
            "top10_mass": _top_mass(maps[label]),
            "centroid_yx": _centroid(maps[label], grid),
        }
    return out


def _per_token(attn: np.ndarray, spans: TokenSpans, top_k: int | None = None) -> list[dict]:
    """Mass share of each individual token position, most-attended first."""
    label_of = {i: label for label, idx in spans.groups.items() for i in idx}
    token_mass = attn.mean(axis=0)
    rows = [
        {
            "index": i,
            "token": spans.tokens[i],
            "label": label_of.get(i, "?"),
            "mass_share": float(token_mass[i]),
        }
        for i in range(attn.shape[1])
        if label_of.get(i) != "pad"
    ]
    rows.sort(key=lambda r: -r["mass_share"])
    return rows[:top_k] if top_k else rows


def headline_frames(stacked: dict[str, np.ndarray], total_layers: int) -> np.ndarray:
    """Simple mean over every captured layer, per step.

    Frames hold per-place *sums* over layers, so summing places and dividing by the
    total layer count is the exact unweighted mean over all of them — which means
    `up_blocks.0`'s 30 layers do carry half the headline. That weighting is a
    deliberate choice (plan Q10); the per-place breakdown is reported beside it.
    """
    return sum(stacked.values()) / float(total_layers)


def compute_metrics(
    stacked: dict[str, np.ndarray],
    layers_per_step: dict[str, int],
    spans: TokenSpans,
    grid: tuple[int, int],
    *,
    top_tokens: int = 12,
) -> dict:
    """Full metric bundle for one generated image.

    `stacked` maps place -> (steps, queries, keys) of per-step layer sums.
    """
    total_layers = sum(layers_per_step.get(p, 0) for p in stacked)
    scopes: dict[str, np.ndarray] = {HEADLINE: headline_frames(stacked, total_layers)}
    for place, frames in stacked.items():
        n = layers_per_step.get(place, 0)
        if n:
            scopes[place] = frames / float(n)

    result = {
        "grid": list(grid),
        "num_steps": int(next(iter(scopes.values())).shape[0]),
        "total_layers": total_layers,
        "layers_per_step": dict(layers_per_step),
        "n_content_tokens": spans.n_content,
        "scopes": {},
    }

    for scope, frames in scopes.items():
        overall = frames.mean(axis=0)
        per_step = {"mass_share": {}, "content_share": {}, "gini": {}, "top10_mass": {}}
        step_stats = [_span_stats(frames[s], spans, grid) for s in range(frames.shape[0])]
        for label in spans.groups:
            per_step["mass_share"][label] = [st[label]["mass_share"] for st in step_stats]
            per_step["gini"][label] = [st[label]["gini"] for st in step_stats]
            per_step["top10_mass"][label] = [st[label]["top10_mass"] for st in step_stats]
            if label in CONTENT_LABELS:
                per_step["content_share"][label] = [
                    st[label]["content_share"] for st in step_stats
                ]

        result["scopes"][scope] = {
            "spans": _span_stats(overall, spans, grid),
            "per_token": _per_token(overall, spans, top_k=top_tokens),
            # Every key position is in exactly one span, so this is the softmax
            # total and must be ~1.0. It is the cheapest check that the capture,
            # the span mapping, and the layer normalisation all agree.
            "mass_total": float(
                sum(span_map(overall, idx).mean() for idx in spans.groups.values())
            ),
            "per_step": per_step,
        }

    return result


def summary_rows(metrics: dict, spans: TokenSpans, context: dict) -> list[dict]:
    """Flatten one image's headline metrics into CSV rows, one per span label."""
    scope = metrics["scopes"][HEADLINE]
    rows = []
    for label in (*CONTENT_LABELS, *SPECIAL_LABELS):
        stats = scope["spans"].get(label)
        if stats is None:
            continue
        rows.append({
            **context,
            "span": label,
            "n_tokens": stats["n_tokens"],
            "mass_share": stats["mass_share"],
            "per_token_share": stats["per_token_share"],
            "content_share": stats["content_share"],
            "gini": stats["gini"],
            "top10_mass": stats["top10_mass"],
            "spatial_entropy": stats["spatial_entropy"],
            "centroid_y": (stats["centroid_yx"] or [None, None])[0],
            "centroid_x": (stats["centroid_yx"] or [None, None])[1],
        })
    return rows


if __name__ == "__main__":
    print("attention_metrics module loaded (see tests/test_attention_metrics.py)")
