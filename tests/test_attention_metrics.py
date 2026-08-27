"""Tests for the attention metrics, on synthetic tensors with known answers.

Run directly (no pytest needed):
    python tests/test_attention_metrics.py

GPU-free and model-free: every input is constructed so the correct output can be
worked out by hand, which is the only way to tell a working metric from one that
merely produces plausible numbers.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.analysis.attention_metrics import HEADLINE, compute_metrics, headline_frames
from src.analysis.prompt_spans import TokenSpans

GRID = (4, 4)
Q, K = 16, 8

# 8 key positions: bos, subject_token, attribute x2, scene, sep, eos, pad.
SPANS = TokenSpans(
    text="<x>, cap words scene",
    tokens=("<|startoftext|>", "<x>", "cap", "words", "scene", ",",
            "<|endoftext|>", "<|endoftext|>"),
    groups={
        "bos": (0,), "subject_token": (1,), "attribute": (2, 3),
        "scene": (4,), "sep": (5,), "eos": (6,), "pad": (7,),
    },
    n_content=5,
)


def rows_from(mass_per_key: dict[int, float], spatial: dict[int, np.ndarray] | None = None):
    """(1, Q, K) attention whose column means are `mass_per_key` and whose spatial
    profile per key is `spatial` (uniform when unspecified). Rows sum to 1."""
    attn = np.zeros((Q, K), dtype=np.float64)
    for key, mass in mass_per_key.items():
        profile = spatial.get(key) if spatial else None
        profile = np.ones(Q) / Q if profile is None else profile / profile.sum()
        attn[:, key] = mass * Q * profile
    return attn[None, :, :]


def metrics_for(attn, layers=1):
    """Run compute_metrics on one place holding `layers` identical layers."""
    return compute_metrics({"p": attn * layers}, {"p": layers}, SPANS, GRID)


UNIFORM = {0: 0.05, 1: 0.10, 2: 0.10, 3: 0.10, 4: 0.15, 5: 0.05, 6: 0.20, 7: 0.25}


def test_mass_total_is_one():
    """Spans partition the keys, so their shares must sum to the softmax total."""
    m = metrics_for(rows_from(UNIFORM))
    assert abs(m["scopes"][HEADLINE]["mass_total"] - 1.0) < 1e-9


def test_mass_share_matches_construction():
    spans = metrics_for(rows_from(UNIFORM))["scopes"][HEADLINE]["spans"]
    assert abs(spans["subject_token"]["mass_share"] - 0.10) < 1e-9
    assert abs(spans["attribute"]["mass_share"] - 0.20) < 1e-9, "two keys must be summed"
    assert abs(spans["pad"]["mass_share"] - 0.25) < 1e-9


def test_content_share_excludes_specials():
    """Content total here is 0.10+0.20+0.15+0.05 = 0.50, so the token's content
    share is double its raw share. Without this, EOS/pad would swamp everything."""
    spans = metrics_for(rows_from(UNIFORM))["scopes"][HEADLINE]["spans"]
    assert abs(spans["subject_token"]["content_share"] - 0.20) < 1e-9
    assert spans["pad"]["content_share"] is None
    total = sum(spans[l]["content_share"] for l in ("subject_token", "attribute", "scene", "sep"))
    assert abs(total - 1.0) < 1e-9


def test_per_token_share_removes_the_token_count_advantage():
    """The attribute span holds twice the mass but over twice the tokens, so per
    token the two segments are equal — the comparison raw mass_share gets wrong."""
    spans = metrics_for(rows_from(UNIFORM))["scopes"][HEADLINE]["spans"]
    assert abs(spans["attribute"]["per_token_share"]
               - spans["subject_token"]["per_token_share"]) < 1e-9


def test_entropy_is_zero_when_focused_and_one_when_flat():
    focused = np.zeros(Q); focused[5] = 1.0
    m = metrics_for(rows_from(UNIFORM, spatial={1: focused}))
    spans = m["scopes"][HEADLINE]["spans"]
    assert spans["subject_token"]["spatial_entropy"] < 1e-9, "single cell must be 0"
    assert abs(spans["scene"]["spatial_entropy"] - 1.0) < 1e-9, "uniform must be 1"


def test_gini_separates_lost_mass_from_lost_focus():
    """H1 vs H2: same mass, different spatial spread, must give different numbers."""
    focused = np.zeros(Q); focused[5] = 1.0
    half = np.zeros(Q); half[4:12] = 1.0
    a = metrics_for(rows_from(UNIFORM, spatial={1: focused}))["scopes"][HEADLINE]["spans"]
    b = metrics_for(rows_from(UNIFORM, spatial={1: half}))["scopes"][HEADLINE]["spans"]
    assert abs(a["subject_token"]["mass_share"] - b["subject_token"]["mass_share"]) < 1e-9
    assert b["subject_token"]["gini"] < a["subject_token"]["gini"]


def test_gini_spans_the_range_entropy_compresses():
    """The reason gini replaced entropy as the headline focus measure: on a realistic
    grid, entropy puts a structured map and a flat one within 0.01 of each other,
    while gini keeps them far apart."""
    from src.analysis.attention_metrics import _entropy, _gini

    n = 1024
    flat = np.ones(n)
    structured = np.ones(n)
    structured[: n // 8] = 4.0          # an eighth of the canvas at 4x the rest

    assert _entropy(structured) > 0.95, "entropy really is that compressed"
    assert _entropy(flat) - _entropy(structured) < 0.05, "entropy cannot resolve this"
    assert _gini(structured) - _gini(flat) > 0.15, "gini must resolve it"


def test_top10_mass_reads_against_a_known_baseline():
    """A flat map scores exactly the sampled fraction, so the number is directly
    interpretable without picking a threshold."""
    from src.analysis.attention_metrics import _top_mass

    assert abs(_top_mass(np.ones(1000), 0.1) - 0.1) < 1e-9
    spike = np.zeros(1000); spike[:100] = 1.0
    assert abs(_top_mass(spike, 0.1) - 1.0) < 1e-9


def test_centroid_follows_the_peak():
    corner = np.zeros(Q); corner[0] = 1.0          # grid (0, 0)
    far = np.zeros(Q); far[Q - 1] = 1.0            # grid (3, 3)
    a = metrics_for(rows_from(UNIFORM, spatial={1: corner}))["scopes"][HEADLINE]["spans"]
    b = metrics_for(rows_from(UNIFORM, spatial={1: far}))["scopes"][HEADLINE]["spans"]
    assert a["subject_token"]["centroid_yx"] == [0.0, 0.0]
    assert b["subject_token"]["centroid_yx"] == [1.0, 1.0]


def test_headline_is_the_mean_over_layers_not_the_sum():
    """Frames hold per-place layer sums; the headline divides by the layer count,
    so adding layers must not inflate the shares."""
    attn = rows_from(UNIFORM)
    one = metrics_for(attn, layers=1)["scopes"][HEADLINE]["spans"]
    thirty = metrics_for(attn, layers=30)["scopes"][HEADLINE]["spans"]
    assert abs(one["subject_token"]["mass_share"]
               - thirty["subject_token"]["mass_share"]) < 1e-9


def test_headline_weights_places_by_layer_count():
    """The chosen aggregation (plan Q10) is an unweighted mean over all layers, so a
    place with 3x the layers contributes 3x — deliberately, and checked here."""
    a = rows_from({**UNIFORM})
    b = rows_from({0: 0.05, 1: 0.30, 2: 0.10, 3: 0.10, 4: 0.15, 5: 0.05, 6: 0.10, 7: 0.15})
    head = headline_frames({"x": a * 1, "y": b * 3}, total_layers=4)
    expected = (a[0, :, 1].mean() * 1 + b[0, :, 1].mean() * 3) / 4
    assert abs(head[0, :, 1].mean() - expected) < 1e-9


def test_per_step_curves_have_one_point_per_step():
    """H4 reads these curves; a length mismatch would silently misalign the timeline."""
    steps = 7
    attn = np.repeat(rows_from(UNIFORM), steps, axis=0)
    m = metrics_for(attn)
    curve = m["scopes"][HEADLINE]["per_step"]["mass_share"]["subject_token"]
    assert m["num_steps"] == steps
    assert len(curve) == steps
    assert all(abs(v - 0.10) < 1e-9 for v in curve)


def test_per_token_rows_skip_padding_and_sort_by_mass():
    rows = metrics_for(rows_from(UNIFORM))["scopes"][HEADLINE]["per_token"]
    assert all(r["label"] != "pad" for r in rows), "padding must not crowd the top list"
    assert [r["mass_share"] for r in rows] == sorted(
        (r["mass_share"] for r in rows), reverse=True
    )
    assert rows[0]["index"] == 6, "eos holds the most mass here"


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"PASS {t.__name__}")
        except Exception as e:
            failed += 1
            print(f"FAIL {t.__name__}: {type(e).__name__}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
