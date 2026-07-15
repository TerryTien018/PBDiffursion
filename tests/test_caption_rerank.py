"""Tests for caption_reranker's pure logic (candidate expansion + selection).

Run directly (no pytest needed):
    python tests/test_caption_rerank.py

GPU-free: expand_candidates / pick_best are pure functions; CaptionReranker is
only constructed, never .load()ed.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.personalization.caption_reranker import (
    CaptionReranker,
    expand_candidates,
    pick_best,
)

# Real raw candidates from results/exp011_pati_dog5 (the motivating failure case).
RAW = [
    "A dachshund dog is a small, long-haired breed of German shepherd that originated in Germany",
    "A dog is lying on a couch in front of an open window",
    "A dachshund dog",
    "A dachshund dog",
    "A dachshund dog is a small, long-haired breed of German shepherd that originated in Germany",
]

P3_CLEAN = "A dachshund dog is a small, long-haired breed"


def test_p3_sentence_in_pool():
    """The probe-verified clean caption (raw sentence cut at ' of ') must be a candidate."""
    assert P3_CLEAN in expand_candidates(RAW)


def test_full_hallucinated_sentence_retained():
    """We don't pre-filter the hallucinated tail — CLIP decides, so the full raw stays."""
    assert RAW[0] in expand_candidates(RAW)


def test_no_scene_leakage():
    """Reference photos show the dog on a couch, so scene words must never reach CLIP —
    otherwise re-rank favors them and couch pollution returns."""
    for c in expand_candidates(RAW):
        low = c.lower()
        assert "couch" not in low and "lying" not in low, f"scene leaked: {c!r}"


def test_dedupe_and_no_empty():
    cands = expand_candidates(RAW)
    assert all(cands), "empty candidate in pool"
    lowered = [c.lower() for c in cands]
    assert len(lowered) == len(set(lowered)), "duplicate candidates"
    assert lowered.count("a dachshund dog") == 1


def test_no_mid_attribute_cut():
    """Commas separate attributes (small, long-haired), not clauses. Cutting there
    produced 'A dachshund dog is a small', which beat the full-attribute caption by a
    noise-level CLIP margin (0.008) in exp013 and dropped 'long-haired' from training."""
    assert "A dachshund dog is a small" not in expand_candidates(RAW)


def test_no_trailing_stopwords():
    """'A dog is lying...' strips to 'A dog is' — the dangling 'is' must be trimmed."""
    for c in expand_candidates(RAW):
        assert c.split()[-1].lower() not in {"is", "a", "an", "the", "and", "with", "of"}, (
            f"trailing stopword: {c!r}"
        )


def test_pick_best_argmax():
    assert pick_best(["a", "bb", "c"], [0.1, 0.5, 0.3]) == "bb"


def test_pick_best_tie_prefers_longer():
    """On ties, more attributes (longer caption) wins."""
    assert pick_best(["short", "longer caption"], [0.5, 0.5]) == "longer caption"


def test_reranker_constructs_without_load():
    r = CaptionReranker(clip_model="ViT-L-14", clip_pretrained="openai")
    assert r.model is None and r.clip_model == "ViT-L-14"


def test_config_defaults_rerank_disabled():
    """DEFAULT_CONFIG must keep rerank off so exp011 behavior stays reproducible."""
    from src.utils.config import load_config

    cfg = load_config(None)
    r = cfg.personalization.vlm.rerank
    assert r.enabled is False
    assert r.clip_model is None and r.clip_pretrained is None


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"\n{len(fns)} tests passed")
