"""The one place a PA-TI subject segment is built.

A learned token is only worth what its context is worth: at generation time the
placeholder has to sit in the same syntactic frame it was trained in, or the
embedding is being read in a frame it never saw. That rule used to exist twice —
once in `TokenInverter._sample_prompt`, once inline in `SDXLPipeline.generate_batch` —
with a third variant asserted by tests that referenced a method which was never
committed (and so never ran). It lives here now, and both callers cross this seam.

Training and inference legitimately differ in exactly one respect: a training
template always continues after the subject, so training closes the apposition
with a trailing comma ("<S*>, brown dog, from the front"), while inference leaves
it open. That divergence is `close_apposition` — named, defaulted, and visible —
rather than a separator accident spread across two modules.

Known gap (deliberately preserved, see `compose_subject_prompt`): when a
recontextualization prompt places the token inline ("<S*> playing in the snow"),
inference does NOT close the apposition, so the caption fuses with the scene
("...long ears playing in the snow"). Training never produces that shape. Closing
it would change generated output and break comparability with exp011/013/016/018,
so it stays until it can be run as its own ablation arm.
"""
from __future__ import annotations

from dataclasses import dataclass

# The token and its caption are joined in apposition. Not a space: the caption is a
# noun phrase renaming the token, and exp013 showed that the comma is what keeps
# CLIP from reading the two as one fused phrase.
SEPARATOR = ", "


@dataclass(frozen=True)
class ComposedPrompt:
    """Conditioning text plus the two facts generation_metadata.json records about it."""

    text: str
    placeholder: str | None
    attribute_prompt: str | None


def subject_segment(
    placeholder: str,
    attribute_prompt: str | None,
    *,
    close_apposition: bool = False,
) -> str:
    """Join a placeholder with its attribute prompt.

    An empty/None `attribute_prompt` yields the bare placeholder — that is the
    `use_attribute_prompt=False` ablation arm, not an error.
    """
    if not attribute_prompt:
        return placeholder
    segment = f"{placeholder}{SEPARATOR}{attribute_prompt}"
    return f"{segment}," if close_apposition else segment


def compose_training_prompt(
    template: str,
    *,
    placeholder: str,
    attribute_prompt: str | None,
    with_attribute: bool,
) -> str:
    """Substitute the subject segment into a `{S}` training template.

    `with_attribute` is the per-step p_attribute draw, decided by the caller so the
    RNG stream stays owned by the trainer. The apposition is closed because a
    template can continue after `{S}` ("a photo of {S} from the front"); the
    `",," -> ","` collapse then repairs templates that already punctuate.
    """
    segment = subject_segment(
        placeholder,
        attribute_prompt if with_attribute else None,
        close_apposition=True,
    )
    return template.replace("{S}", segment).replace(",,", ",")


def compose_subject_prompt(
    text: str,
    *,
    placeholder: str | None,
    attribute_prompt: str | None,
    position: str = "prefix",
) -> ComposedPrompt:
    """Build the conditioning text for one generation prompt.

    Placement policy, in order:
      - `placeholder` falsy (no personalization for this subject) -> text untouched.
      - placeholder already present in `text` -> the author chose where the subject
        goes; the segment is substituted in place.
      - otherwise -> segment is prepended, or appended when `position="suffix"`.
    """
    if not placeholder:
        return ComposedPrompt(text, None, None)

    segment = subject_segment(placeholder, attribute_prompt, close_apposition=False)

    if placeholder in text:
        composed = text.replace(placeholder, segment)
    elif position == "suffix":
        composed = SEPARATOR.join([text, segment])
    else:
        composed = SEPARATOR.join([segment, text])

    return ComposedPrompt(composed, placeholder, attribute_prompt)


if __name__ == "__main__":
    ph, attr = "<dog5>", "a small brown dog"

    assert subject_segment(ph, attr) == "<dog5>, a small brown dog"
    assert subject_segment(ph, attr, close_apposition=True) == "<dog5>, a small brown dog,"
    assert subject_segment(ph, "") == "<dog5>"

    assert compose_training_prompt(
        "a photo of {S} from the front",
        placeholder=ph, attribute_prompt=attr, with_attribute=True,
    ) == "a photo of <dog5>, a small brown dog, from the front"

    assert compose_subject_prompt(
        "a photo of <dog5>", placeholder=ph, attribute_prompt=attr,
    ).text == "a photo of <dog5>, a small brown dog"

    print("subject_prompt smoke OK")
