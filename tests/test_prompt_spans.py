"""Tests for prompt-segment -> CLIP-token-index mapping.

Run directly (no pytest needed):
    python tests/test_prompt_spans.py

GPU-free: loads the SDXL tokenizer from the local HF cache, no model weights.

Why this file matters more than its size suggests: every attention number is
attributed to a token index. A span that is off by one still produces a complete,
plausible-looking report — it just describes the wrong words. No downstream check
catches it, so the alignment is pinned here.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from transformers import CLIPTokenizer

from src.analysis.prompt_spans import build_token_spans
from src.personalization.subject_prompt import Span, segment_spans

PLACEHOLDER = "<dog5>"
# The exact caption exp016 learned dog5's token with.
CAPTION = "A dachshund dog is a small, long-haired breed"
SDXL = "stabilityai/stable-diffusion-xl-base-1.0"

_TOKENIZER = None


def tokenizer():
    global _TOKENIZER
    if _TOKENIZER is None:
        tok = CLIPTokenizer.from_pretrained(SDXL, subfolder="tokenizer")
        tok.add_tokens(PLACEHOLDER)
        _TOKENIZER = tok
    return _TOKENIZER


def spans_for(raw: str, caption: str = CAPTION):
    text, char_spans = segment_spans(
        raw, placeholder=PLACEHOLDER, attribute_prompt=caption
    )
    return text, build_token_spans(tokenizer(), text, char_spans)


# --------------------------------------------------------------------------
# Character spans
# --------------------------------------------------------------------------

def test_char_spans_tile_the_text_exactly():
    """Every character belongs to exactly one span, so mass accounting is complete."""
    for raw in ("a photo of <dog5>", "<dog5> on a sandy beach at sunset", "a dog"):
        text, char_spans = segment_spans(
            raw, placeholder=PLACEHOLDER, attribute_prompt=CAPTION
        )
        assert "".join(text[s.start:s.end] for s in char_spans) == text, raw
        assert [s.start for s in char_spans[1:]] == [s.end for s in char_spans[:-1]], raw


def test_inline_placeholder_keeps_scene_on_both_sides():
    """'a photo of <dog5>' puts scene before the subject; the known-gap prompts after."""
    _, char_spans = segment_spans(
        "a photo of <dog5>", placeholder=PLACEHOLDER, attribute_prompt=CAPTION
    )
    assert [s.label for s in char_spans] == ["scene", "subject_token", "sep", "attribute"]


# --------------------------------------------------------------------------
# Token indices
# --------------------------------------------------------------------------

def test_placeholder_is_a_single_token():
    """add_tokens must make <dog5> atomic; if it splits, the 'subject token' span
    would silently become several subword positions."""
    _, spans = spans_for("a photo of <dog5>")
    assert len(spans.groups["subject_token"]) == 1
    idx = spans.groups["subject_token"][0]
    assert spans.tokens[idx] == PLACEHOLDER, spans.tokens[idx]


def test_scene_words_land_on_the_scene_span():
    text, spans = spans_for("<dog5> on a sandy beach at sunset")
    scene = [spans.tokens[i] for i in spans.groups["scene"]]
    assert scene == ["on", "a", "sandy", "beach", "at", "sunset"], scene
    assert "beach" not in [spans.tokens[i] for i in spans.groups["attribute"]]


def test_known_gap_shape_is_visible_in_the_spans():
    """The caption runs straight into the scene with no closing comma (see
    subject_prompt's documented gap) — the spans must show them adjacent."""
    _, spans = spans_for("<dog5> playing in the snow")
    attribute, scene = spans.groups["attribute"], spans.groups["scene"]
    assert scene[0] == attribute[-1] + 1, (attribute, scene)


def test_padding_dominates_the_key_positions():
    """~3/4 of the 77 key positions are padding for these prompts, and the count moves
    with prompt length — which is why the metrics renormalise over content tokens
    rather than comparing raw shares across prompts of different lengths. (It is the
    *count* that dominates: measured attention mass on the specials is only 6-8%.)"""
    _, spans = spans_for("<dog5> on a sandy beach at sunset")
    assert len(spans.groups["pad"]) > 50, len(spans.groups["pad"])
    assert spans.n_content < 25, spans.n_content


def test_special_tokens_are_labelled_separately():
    _, spans = spans_for("a photo of <dog5>")
    assert spans.groups["bos"] == (0,)
    assert spans.groups["eos"] == (spans.n_content + 1,)
    assert min(spans.groups["pad"]) == spans.n_content + 2


def test_every_key_position_is_claimed_once():
    """Spans must partition all 77 positions — the metrics' mass_total==1 check
    depends on it."""
    _, spans = spans_for("<dog5> wearing a tiny red hat")
    claimed = [i for idx in spans.groups.values() for i in idx]
    assert sorted(claimed) == list(range(77))
    assert len(claimed) == len(set(claimed)), "a position was claimed twice"


def test_no_placeholder_yields_one_scene_span():
    text, char_spans = segment_spans("a photo of a dog", placeholder=None, attribute_prompt=None)
    assert text == "a photo of a dog"
    spans = build_token_spans(tokenizer(), text, char_spans)
    assert [spans.tokens[i] for i in spans.groups["scene"]] == ["a", "photo", "of", "a", "dog"]


def test_misaligned_spans_raise_rather_than_mislabel():
    """A silently wrong mapping is the failure mode this module exists to prevent."""
    text = "a photo of <dog5>, " + CAPTION
    bogus = (Span("scene", 0, 5), Span("attribute", 5, len(text)))  # boundary mid-word
    try:
        build_token_spans(tokenizer(), text, bogus)
    except ValueError:
        return
    raise AssertionError("misaligned spans were accepted")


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
