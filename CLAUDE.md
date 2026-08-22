# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

PBDiffusion is a research framework for evaluating how prompt engineering strategies affect SDXL (Stable Diffusion XL) image generation quality. It pairs a generation pipeline with a multi-metric evaluator so prompts/configs can be compared head-to-head.

## Environment

All Python commands must run in the `PBDiffusion` conda environment on macOS or WSL (never Windows native):

```bash
source $(conda info --base 2>/dev/null)/etc/profile.d/conda.sh && conda activate PBDiffusion && <command>
```

After any `pip install`, immediately re-freeze the manifest so experiments stay reproducible:

```bash
pip install <pkg> && pip freeze > requirements.txt
```

Rebuilding the env from `requirements.txt` needs two workarounds, both documented in README's Environment Setup — a plain `pip install -r requirements.txt` fails. In short: set `PIP_CONSTRAINT` to a file pinning `setuptools<81` (so `clip` and `image-reward` can build against `pkg_resources`), and install `image-reward` last with `--no-deps` (its `#egg=clip-1.0` URL conflicts with the `#sha256=` pin for the same package).

The env's `activate.d` hook points `HF_HOME`/`TORCH_HOME` at `/mnt/gen5_SSD/Terry/cache/`, and `~/.cache/ImageReward` is symlinked there too, since ImageReward hardcodes that path. Model caches must stay off `/home` — it is the smaller disk.

## Common Commands

```bash
# Generate only (uses prompts_file from config)
python scripts/generate.py --config configs/experiments/exp001_baseline.yaml

# Evaluate only (existing image dir)
python scripts/evaluate.py --image-dir data/generated/exp001_baseline --prompts data/prompts/baseline.csv

# Full pipeline (generate + evaluate)
python scripts/run_experiment.py --config configs/experiments/exp001_baseline.yaml

# Pipeline flags
#   --skip-generate   re-evaluate existing images
#   --skip-evaluate   generation only
#   --num-images N    cap number of prompts (smoke test)
#   --experiment-name override the auto-derived name (config stem)

# Override any config value via OmegaConf dotlist (positional args, AFTER --flags)
python scripts/generate.py --config configs/experiments/exp001_baseline.yaml \
    generation.guidance_scale=9.0 generation.num_inference_steps=30
```

There is no test suite, linter, or formatter wired up — running the scripts end-to-end is the validation path.

## Architecture

### Config layering (OmegaConf)
`src/utils/config.py:load_config` merges three sources in order: an in-code `DEFAULT_CONFIG` dict → the experiment YAML passed via `--config` → CLI dotlist overrides. Experiment YAMLs (e.g. `configs/experiments/exp001_baseline.yaml`) are intentionally tiny — they only declare what differs from defaults. `base.yaml` documents the defaults but is **not** auto-loaded; the source of truth is `DEFAULT_CONFIG` in `config.py`. Keep the two in sync when changing defaults.

Every experiment run snapshots its fully-merged config to `results/<experiment_name>/config.yaml` for reproducibility (`run_experiment.py:46`).

### Generation pipeline
`src/generation/pipeline.py:SDXLPipeline` is a thin wrapper around `diffusers.StableDiffusionXLPipeline` with explicit `.load()` / `.unload()` lifecycle so VRAM is reclaimed between phases. `generate_batch` iterates the cartesian product of prompts × seeds, saves PNGs as `<prompt_id>_seed<seed>.png`, and writes a `generation_metadata.json` alongside the images that records the exact prompt, seed, sampler, and inference params used.

Schedulers are selected by name via `SCHEDULER_MAP` and resolved dynamically through `importlib` — to add a new sampler, add an entry there rather than importing directly.

### Subject prompt composition (PA-TI)
`src/personalization/subject_prompt.py` is the **only** place the `<S*>, caption` subject segment is built. Both callers cross it: `TokenInverter._sample_prompt` (training) via `compose_training_prompt`, and `SDXLPipeline._compose_subject_prompt` (generation) via `compose_subject_prompt`. Never re-derive the join inline — the whole point is that train and inference cannot drift.

The separator is `", "` (apposition). Training closes the apposition with a trailing comma because a template continues after `{S}`; inference does not. That difference is the explicit `close_apposition` flag, and the resulting inline-recontextualization gap is pinned by `test_known_gap_inline_apposition_stays_open` — changing it changes generated output and breaks comparability with exp011/013/016/018.

`tests/test_prompt_composition.py` and `tests/test_caption_rerank.py` are GPU-free and run directly (`python tests/<file>.py`, no pytest). Run them after touching composition or captioning.

### Evaluation
Metrics are declared in `src/evaluation/evaluator.py:REGISTRY`, one `MetricSpec` each: name, runner, `needs` (preconditions from `_REQUIREMENTS`), and `prompt_filtered`. **Adding a metric is one registry entry** — `AVAILABLE_METRICS` and `_SUMMARY_ORDER` both derive from it. Registry order is execution order and summary order.

`run_evaluation` builds one `EvaluationContext`, then loops: check `needs`, run, attach the per-subject breakdown, `torch.cuda.empty_cache()`. Each runner imports its model **inside the call** — this sequential pattern is deliberate, since loading FID + CLIP + Aesthetic + ImageReward at once OOMs typical GPUs. Preserve it.

CLIP-backed metrics must read their checkpoint from `EvaluationContext.clip_checkpoint()`, never hardcode it — hand-wiring is how `config.evaluation.clip_model` once reached `clip_identity` but not `clip_score`.

Unmet `needs` **skip the metric with a warning** and a `None` result, never fail the run — keep that for partial-result resilience. Prompt-conditioned metrics (CLIP Score, ImageReward) auto-expand the prompt list when `len(images) % len(prompts) == 0` to cover multi-seed runs (one prompt → many seeds → many images).

Each metric module lives in its own file under `src/evaluation/`. They share a return contract: either a `float`, or a dict with at minimum a `mean` key (and optionally `std`, `scores`, `model`). The summary printers in `evaluate.py` / `run_experiment.py` rely on that shape.

### Prompts
`src/generation/prompt_utils.py:load_prompts` accepts CSV or JSON; CSVs need at least `prompt` (others default). `build_prompt_variants` generates a subject × style × quality-modifier grid for combinatorial sweeps. `DEFAULT_NEGATIVE_PROMPT` is the canonical negative prompt — use it instead of hand-rolling new ones.

## Output Layout

- `data/prompts/<set>.csv` — input prompt sets (gitignored except `.gitkeep`)
- `data/generated/<experiment_name>/` — generated images + `generation_metadata.json` (gitignored)
- `data/reference/` — FID reference images; if empty, FID is auto-skipped (gitignored)
- `results/<experiment_name>/metrics.json` + `config.yaml` — evaluation outputs (gitignored)

The `experiment_name` defaults to the config file's stem (e.g. `exp001_baseline.yaml` → `exp001_baseline`), so the three dirs above stay aligned automatically.