"""Tests for the Subject Prompt module and its pipeline adapter (PA-TI train/inference
consistency).

Run directly (no pytest needed):
    python tests/test_prompt_composition.py

These tests are GPU-free: they exercise the composition rule directly, and construct
SDXLPipeline without calling .load() to check the config binding.

History: this file previously asserted a "<S*> {caption}" (space) separator against a
method that was never committed, so it failed 0/5 from the day it landed. The shipped
separator is ", " — apposition, not juxtaposition — and every exp011/013/016/018 result
was generated with it.
"""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.generation.pipeline import SDXLPipeline
from src.personalization.subject_prompt import (
    compose_subject_prompt,
    compose_training_prompt,
    subject_segment,
)
from src.personalization.token_inverter import DEFAULT_PROMPT_TEMPLATES, TokenInverter
from src.utils.config import load_config

CAPTION = "a small brown and white dog with long ears"
PLACEHOLDER = "<dog5>"
SEGMENT = f"{PLACEHOLDER}, {CAPTION}"


def _pipe(use_attribute_prompt=True, position="prefix"):
    cfg = load_config(None)
    cfg.personalization.inference.use_attribute_prompt = use_attribute_prompt
    cfg.personalization.inference.attribute_prompt_position = position
    p = SDXLPipeline(cfg)
    p._personalization = {
        "dog5": {
            "placeholder": PLACEHOLDER,
            "attribute_prompt": CAPTION,
            "token_path": "unused.pt",
        }
    }
    return p


# --------------------------------------------------------------------------
# The rule itself, tested at the module's seam
# --------------------------------------------------------------------------

def test_segment_uses_apposition_not_juxtaposition():
    """The comma is load-bearing (exp013): without it CLIP reads token and caption
    as one fused noun phrase."""
    assert subject_segment(PLACEHOLDER, CAPTION) == SEGMENT


def test_segment_without_caption_is_bare_token():
    """The use_attribute_prompt=False ablation arm, not an error."""
    assert subject_segment(PLACEHOLDER, "") == PLACEHOLDER
    assert subject_segment(PLACEHOLDER, None) == PLACEHOLDER


def test_training_closes_the_apposition():
    """A template continues after {S}, so training punctuates the caption closed."""
    out = compose_training_prompt(
        "a photo of {S} from the front",
        placeholder=PLACEHOLDER, attribute_prompt=CAPTION, with_attribute=True,
    )
    assert out == f"a photo of {SEGMENT}, from the front", out


def test_training_collapses_double_comma():
    """Templates that already punctuate must not end up with ',,'."""
    out = compose_training_prompt(
        "a photo of {S}, closeup",
        placeholder=PLACEHOLDER, attribute_prompt=CAPTION, with_attribute=True,
    )
    assert ",," not in out, out


def test_training_without_attribute_is_bare_token():
    """p_attribute=0 is the TI-only ablation: the caption must not appear at all."""
    out = compose_training_prompt(
        "a photo of {S}",
        placeholder=PLACEHOLDER, attribute_prompt=CAPTION, with_attribute=False,
    )
    assert out == "a photo of <dog5>", out


# --------------------------------------------------------------------------
# Train / inference parity — the invariant the module exists to protect
# --------------------------------------------------------------------------

def test_train_and_inference_share_one_separator():
    """The whole point of the module: the token/caption join cannot drift between
    the trainer and the pipeline, because there is only one implementation of it."""
    rng = random.Random(0)
    trained = {
        compose_training_prompt(
            t, placeholder=PLACEHOLDER, attribute_prompt=CAPTION, with_attribute=True
        )
        for t in DEFAULT_PROMPT_TEMPLATES
    }
    assert all(SEGMENT in p for p in trained), "trainer lost the apposition"

    composed, _, _ = _pipe()._compose_subject_prompt("a photo of <dog5>", "dog5")
    assert SEGMENT in composed, f"inference lost the apposition: {composed!r}"


def test_trainer_delegates_to_the_module():
    """TokenInverter._sample_prompt must go through the shared rule, not re-derive it."""
    class Fake:
        _sample_prompt = TokenInverter._sample_prompt
        placeholder, attribute_prompt = PLACEHOLDER, CAPTION

    rng = random.Random(0)
    prompts = [Fake()._sample_prompt(rng, DEFAULT_PROMPT_TEMPLATES, 1.0) for _ in range(20)]
    assert all(SEGMENT in p for p in prompts), prompts[:3]


def test_p_attribute_zero_consumes_no_rng_draw():
    """Reproducibility: the short-circuit means an empty caption must not advance the
    RNG stream, or TI-only runs would diverge from their seed."""
    class Fake:
        _sample_prompt = TokenInverter._sample_prompt
        placeholder, attribute_prompt = PLACEHOLDER, ""

    a, b = random.Random(7), random.Random(7)
    for _ in range(50):
        Fake()._sample_prompt(a, DEFAULT_PROMPT_TEMPLATES, 0.5)
        b.choice(DEFAULT_PROMPT_TEMPLATES)
    assert a.random() == b.random(), "RNG stream diverged"


# --------------------------------------------------------------------------
# Pipeline adapter: config binding + placement policy
# --------------------------------------------------------------------------

def test_caption_included_when_placeholder_in_prompt():
    """The core PA-TI bug: when the prompt already contains <S*>, the attribute
    prompt MUST still be injected so inference matches the training context."""
    p = _pipe()
    composed, placeholder, attr = p._compose_subject_prompt("a photo of <dog5>", "dog5")
    assert CAPTION in composed, f"caption missing from composed prompt: {composed!r}"
    assert SEGMENT in composed, f"token/caption context broken: {composed!r}"
    assert placeholder == PLACEHOLDER
    assert attr == CAPTION


def test_recontextualization_prompt_keeps_scene_and_caption():
    p = _pipe()
    composed, _, _ = p._compose_subject_prompt("<dog5> playing in the snow", "dog5")
    assert SEGMENT in composed, f"token/caption context broken: {composed!r}"
    assert "playing in the snow" in composed, f"scene dropped: {composed!r}"


def test_known_gap_inline_apposition_stays_open():
    """DOCUMENTED DIVERGENCE, not an endorsement.

    Training emits '<S*>, caption, from the front' (apposition closed). Inference
    on an inline recontextualization prompt emits '<S*>, caption playing in the
    snow' — open, so the caption fuses with the scene. Closing it would change
    generated output and break comparability with exp011/013/016/018, so it is
    pinned here until it can be run as its own ablation arm.

    If this test fails, the behaviour changed: that is a research decision, not a
    refactor, and prior results are no longer directly comparable.
    """
    composed, _, _ = _pipe()._compose_subject_prompt("<dog5> playing in the snow", "dog5")
    assert composed == f"{SEGMENT} playing in the snow", composed
    assert f"{CAPTION} playing" in composed, "apposition unexpectedly closed"


def test_caption_disabled_keeps_bare_token():
    p = _pipe(use_attribute_prompt=False)
    composed, _, attr = p._compose_subject_prompt("a photo of <dog5>", "dog5")
    assert composed == "a photo of <dog5>", f"unexpected composed: {composed!r}"
    assert CAPTION not in composed
    assert attr in ("", None)


def test_no_personalization_leaves_prompt_unchanged():
    p = _pipe()
    composed, placeholder, attr = p._compose_subject_prompt("a photo of a cat", "unknown_subject")
    assert composed == "a photo of a cat"
    assert placeholder is None
    assert attr is None


def test_no_subject_id_leaves_prompt_unchanged():
    composed, placeholder, attr = _pipe()._compose_subject_prompt("a photo of a cat", None)
    assert composed == "a photo of a cat"
    assert placeholder is None and attr is None


def test_placeholder_absent_prefixes_subject_segment():
    """If the author did not place <S*>, the subject segment is prepended."""
    p = _pipe(position="prefix")
    composed, _, _ = p._compose_subject_prompt("a dog on a beach", "dog5")
    assert composed == f"{SEGMENT}, a dog on a beach", composed


def test_placeholder_absent_suffix_appends_subject_segment():
    p = _pipe(position="suffix")
    composed, _, _ = p._compose_subject_prompt("a dog on a beach", "dog5")
    assert composed == f"a dog on a beach, {SEGMENT}", composed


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
