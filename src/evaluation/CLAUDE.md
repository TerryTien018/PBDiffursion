# Evaluation

Metrics are declared in `src/evaluation/evaluator.py:REGISTRY`, one `MetricSpec` each: name, runner, `needs` (preconditions from `_REQUIREMENTS`), and `prompt_filtered`. **Adding a metric is one registry entry** — `AVAILABLE_METRICS` and `_SUMMARY_ORDER` both derive from it. Registry order is execution order and summary order.

`run_evaluation` builds one `EvaluationContext`, then loops: check `needs`, run, attach the per-subject breakdown, `torch.cuda.empty_cache()`. Each runner imports its model **inside the call** — this sequential pattern is deliberate, since loading FID + CLIP + Aesthetic + ImageReward at once OOMs typical GPUs. Preserve it.

CLIP-backed metrics must read their checkpoint from `EvaluationContext.clip_checkpoint()`, never hardcode it — hand-wiring is how `config.evaluation.clip_model` once reached `clip_identity` but not `clip_score`.

Unmet `needs` **skip the metric with a warning** and a `None` result, never fail the run — keep that for partial-result resilience. Prompt-conditioned metrics (CLIP Score, ImageReward) auto-expand the prompt list when `len(images) % len(prompts) == 0` to cover multi-seed runs (one prompt → many seeds → many images).

Each metric module lives in its own file under `src/evaluation/`. They share a return contract: either a `float`, or a dict with at minimum a `mean` key (and optionally `std`, `scores`, `model`). The summary printers in `evaluate.py` / `run_experiment.py` rely on that shape.
