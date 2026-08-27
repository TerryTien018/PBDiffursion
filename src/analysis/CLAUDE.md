# Attention analysis

`src/analysis/` instruments the denoising run itself, where `src/evaluation/` scores finished images. `scripts/analyze_attention.py` regenerates a previous run's images with `--reuse-personalization` (required, not optional — at `p_attribute>0` a retrained token is not the token being explained) and records which prompt segment the UNet attended to.

`AttnProcessor2_0` runs fused SDPA and never materialises attention probabilities, so no hook can read them. `CrossAttnCaptureProcessor` computes a **side-channel** `softmax(q·kᵀ·scale)` and delegates the output path to the parent unchanged. That is what makes the generated image bit-identical to an uncaptured run — verified with `--no-capture` + `cmp`, and worth re-verifying after touching the processor, since a contaminated output means the attention describes a different image than the one being scored.

Spans are not parsed back out of the composed text. `subject_prompt._placed_parts` builds an ordered `(label, chunk)` list; `compose_subject_prompt` joins it and `segment_spans` labels it, so text and labels are two projections of one computation. `prompt_spans.build_token_spans` then maps character ranges to CLIP token indices and **raises** if per-segment tokenization does not reproduce the whole-prompt tokenization — a misaligned span yields a complete, plausible report about the wrong words, and nothing downstream catches it.

Two measurement facts, established by running it: normalised entropy **saturates** at 32×32 (every real map lands at 0.99+) — use `gini`/`top10_mass`, whose flat baseline is exactly 0.10. And EOS+pad take only 6-8% of the mass on SDXL, not the majority that SD1.5 folklore predicts.
