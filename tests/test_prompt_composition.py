"""Tests for SDXLPipeline._compose_subject_prompt (PA-TI train/inference consistency).

Run directly (no pytest needed):
    python tests/test_prompt_composition.py

These tests are GPU-free: they exercise only the pure prompt-composition logic,
constructing SDXLPipeline without calling .load().
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.generation.pipeline import SDXLPipeline
from src.utils.config import load_config

CAPTION = "a small brown and white dog with long ears"
PLACEHOLDER = "<dog5>"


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


def test_caption_included_when_placeholder_in_prompt():
    """The core PA-TI bug: when the prompt already contains <S*>, the attribute
    prompt MUST still be injected so inference matches the training context
    '<S*> {caption}'. Previously the caption was dropped here."""
    p = _pipe()
    composed, placeholder, attr = p._compose_subject_prompt("a photo of <dog5>", "dog5")
    assert CAPTION in composed, f"caption missing from composed prompt: {composed!r}"
    assert PLACEHOLDER in composed, f"placeholder missing: {composed!r}"
    # token must remain immediately followed by the caption it trained with
    assert f"{PLACEHOLDER} {CAPTION}" in composed, f"token/caption context broken: {composed!r}"
    assert placeholder == PLACEHOLDER
    assert attr == CAPTION


def test_recontextualization_prompt_keeps_scene_and_caption():
    p = _pipe()
    composed, _, _ = p._compose_subject_prompt("<dog5> playing in the snow", "dog5")
    assert CAPTION in composed, f"caption missing: {composed!r}"
    assert "playing in the snow" in composed, f"scene dropped: {composed!r}"
    assert f"{PLACEHOLDER} {CAPTION}" in composed, f"token/caption context broken: {composed!r}"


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


def test_placeholder_absent_prefixes_subject_segment():
    """If the author did not place <S*>, the subject segment (token + caption) is
    prepended (prefix mode), matching the trained '<S*> {caption}' ordering."""
    p = _pipe(position="prefix")
    composed, _, _ = p._compose_subject_prompt("a dog on a beach", "dog5")
    assert composed.startswith(f"{PLACEHOLDER} {CAPTION}"), f"prefix order wrong: {composed!r}"
    assert "a dog on a beach" in composed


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
