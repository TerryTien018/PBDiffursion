"""Map the labelled character ranges of a composed prompt onto CLIP token indices.

Cross-attention keys are the 77 CLIP token positions. To say "the scene words took
attention away from <dog5>" we need to know which of those 77 positions are the
scene words — and to be *certain*, because a span that is off by one produces
numbers that look entirely plausible while being attributed to the wrong tokens.
No downstream check catches that, so the alignment is verified here and a mismatch
raises rather than degrading quietly.

Two CLIP-specific facts drive the design:

  - Segments are tokenized independently and their lengths accumulated. This is only
    valid because CLIP BPE marks word ends with `</w>`, and the segment boundaries
    are all at `", "` — real word boundaries. The result is checked against a
    single tokenization of the whole prompt anyway.

  - CLIP pads with the EOS id, so `eos_token_id` appears once as the true end of
    text and then repeatedly as padding. They are labelled separately so their share
    can be read rather than assumed — and measuring settled the question: on SDXL
    with these prompts BOS takes ~0.000 and EOS+pad together only 6-8% of the mass,
    despite occupying ~3/4 of the key positions. The "padding eats most of the
    budget" folklore from SD1.5 does not hold here.
"""
from __future__ import annotations

from dataclasses import dataclass

from src.personalization.subject_prompt import Span
from src.utils.logging import setup_logger

logger = setup_logger(__name__)

# Character-range labels that carry prompt meaning, in report order. "sep" is the
# ", " apposition joiner: it is a real token that takes real attention, so it is
# accounted for rather than dropped, but it is not a semantic segment.
CONTENT_LABELS = ("subject_token", "attribute", "scene", "sep")
SPECIAL_LABELS = ("bos", "eos", "pad")


@dataclass(frozen=True)
class TokenSpans:
    """Token-index groups for one composed prompt, plus the decoded tokens."""

    text: str
    tokens: tuple[str, ...]                      # length 77, decoded per position
    groups: dict[str, tuple[int, ...]]           # label -> token indices
    n_content: int                               # tokens between BOS and EOS

    @property
    def content_indices(self) -> tuple[int, ...]:
        return tuple(range(1, 1 + self.n_content))

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "n_content_tokens": self.n_content,
            "groups": {
                label: {
                    "indices": list(idx),
                    "tokens": [self.tokens[i] for i in idx],
                }
                for label, idx in self.groups.items()
            },
            "tokens": list(self.tokens),
        }


def _clean(token: str) -> str:
    """CLIP BPE tokens end word-final pieces with '</w>'; strip it for readability."""
    return token[:-4] if token.endswith("</w>") else token


def build_token_spans(
    tokenizer,
    text: str,
    spans: tuple[Span, ...],
    *,
    tokenizer_2=None,
) -> TokenSpans:
    """Group the 77 CLIP token positions by which prompt segment produced them.

    `spans` must tile `text` exactly — that is what `subject_prompt.segment_spans`
    returns. Raises ValueError if the per-segment tokenization does not reproduce
    the whole-prompt tokenization, because every number downstream depends on it.
    """
    max_len = tokenizer.model_max_length
    full = tokenizer(
        text, padding="max_length", max_length=max_len, truncation=True
    )["input_ids"]

    eos_id = tokenizer.eos_token_id
    try:
        eos_pos = full.index(eos_id, 1)
    except ValueError:  # prompt filled all 77 slots; no EOS survived truncation
        eos_pos = max_len - 1
        logger.warning(f"Prompt fills the full {max_len}-token window: {text!r}")
    n_content = eos_pos - 1

    # Per-segment token counts, accumulated into index ranges after the BOS.
    groups: dict[str, list[int]] = {}
    rebuilt: list[int] = []
    cursor = 1
    for span in spans:
        chunk = text[span.start:span.end]
        chunk_ids = tokenizer(chunk, add_special_tokens=False)["input_ids"]
        rebuilt.extend(chunk_ids)
        groups.setdefault(span.label, []).extend(range(cursor, cursor + len(chunk_ids)))
        cursor += len(chunk_ids)

    if rebuilt != full[1:eos_pos]:
        raise ValueError(
            "Segment-wise tokenization does not reproduce the whole-prompt "
            f"tokenization for {text!r}: {len(rebuilt)} vs {n_content} tokens. "
            "Attention could not be attributed to prompt segments reliably."
        )

    groups["bos"] = [0]
    groups["eos"] = [eos_pos]
    groups["pad"] = list(range(eos_pos + 1, max_len))

    tokens = tuple(_clean(t) for t in tokenizer.convert_ids_to_tokens(full))

    if tokenizer_2 is not None:
        # SDXL concatenates the two encoders along the feature axis, so both must
        # produce the same 77 positions for a position-indexed span to mean anything.
        # Only the content positions are compared: the two tokenizers legitimately
        # pad differently (CLIP reuses EOS as its pad, OpenCLIP uses '!'), and that
        # difference says nothing about whether the words line up.
        other = tokenizer_2(
            text, padding="max_length", max_length=tokenizer_2.model_max_length,
            truncation=True,
        )["input_ids"]
        other_tokens = tuple(_clean(t) for t in tokenizer_2.convert_ids_to_tokens(other))
        window = slice(0, eos_pos + 1)
        if other_tokens[window] != tokens[window]:
            first = next(
                (i for i, (a, b) in enumerate(zip(tokens[window], other_tokens[window]))
                 if a != b),
                None,
            )
            logger.warning(
                "The two SDXL tokenizers disagree on content token positions "
                f"(first at index {first}: {tokens[first]!r} vs {other_tokens[first]!r}); "
                "token-position spans are only valid for text_encoder 1"
            )

    return TokenSpans(
        text=text,
        tokens=tokens,
        groups={k: tuple(v) for k, v in groups.items() if v},
        n_content=n_content,
    )
