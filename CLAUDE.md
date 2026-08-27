# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Environment

All Python commands must run in the `PBDiffusion` conda environment on macOS or WSL (never Windows native):

```bash
source $(conda info --base 2>/dev/null)/etc/profile.d/conda.sh && conda activate PBDiffusion && <command>
```

After any `pip install`, immediately re-freeze the manifest so experiments stay reproducible:

```bash
pip install <pkg> && pip freeze > requirements.txt
```

Rebuilding the env from `requirements.txt` needs two workarounds — a plain `pip install -r requirements.txt` fails. Both are documented in README's Environment Setup; follow it rather than improvising.

The env's `activate.d` hook points `HF_HOME`/`TORCH_HOME` at `/mnt/gen5_SSD/Terry/cache/`, and `~/.cache/ImageReward` is symlinked there too, since ImageReward hardcodes that path. Model caches must stay off `/home` — it is the smaller disk.

## Common Commands

The generate / evaluate / full-pipeline invocations and their flags are in README's Usage section (and in each script's `--help`). Two things that section does not cover:

```bash
# Cross-attention diagnosis (regenerates a prior run's images, instrumented)
python scripts/analyze_attention.py --config configs/experiments/exp020_attention_multisubject.yaml \
    --reuse-personalization results/exp016_multisubject_baseline
#   --no-capture      same run without capture processors, for the bit-identical check
#   --prompt-id ID    analyse a single prompt
```

Config values are overridden via OmegaConf dotlist as positional args — they must come **after** the `--flags`.

### Prompt scope
`prompt_utils.py:select_prompts` is the **only** place a run's prompt scope is decided; all three scripts go through it. Two rules that are not the obvious ones:

- On a subject-tagged prompt file (one with a `subject_id` column), `personalization.subjects` filters the **rows**, not just which tokens get loaded. So `subjects: [dog5]` against `multisubject3.csv` selects dog5's four rows on its own — that is where exp019's scope now comes from.
- `--num-images N` is **N prompts per subject**, not a head() over the file. A head() silently deleted whole subjects from a multisubject run: `subjects=[dog5, cat2, duck_toy]` with `--num-images 4` used to load three tokens and analyse only dog5, with no error and a normal-looking report. An untagged file (`baseline.csv`) ignores `subjects` and takes `--num-images` as a plain head(), unchanged.

A subject named in the config with no rows in the prompt file raises rather than yielding a silently empty arm. `tests/test_prompt_selection.py` pins all of this.

There is no test suite, linter, or formatter wired up. The GPU-free tests under `tests/` run directly (`python tests/<file>.py`, no pytest); everything else is validated by running the scripts end-to-end.

## Architecture

### Config layering (OmegaConf)
`src/utils/config.py:load_config` merges three sources in order: an in-code `DEFAULT_CONFIG` dict → the experiment YAML passed via `--config` → CLI dotlist overrides. Experiment YAMLs (e.g. `configs/experiments/exp001_baseline.yaml`) are intentionally tiny — they only declare what differs from defaults. `base.yaml` documents the defaults but is **not** auto-loaded; the source of truth is `DEFAULT_CONFIG` in `config.py`. Keep the two in sync when changing defaults.

Every experiment run snapshots its fully-merged config to `results/<experiment_name>/config.yaml` for reproducibility (`run_experiment.py:46`).

### Generation pipeline
`src/generation/pipeline.py:SDXLPipeline` is a thin wrapper around `diffusers.StableDiffusionXLPipeline` with explicit `.load()` / `.unload()` lifecycle so VRAM is reclaimed between phases. `generate_batch` iterates the cartesian product of prompts × seeds, saves PNGs as `<prompt_id>_seed<seed>.png`, and writes a `generation_metadata.json` alongside the images that records the exact prompt, seed, sampler, and inference params used.

Schedulers are selected by name via `SCHEDULER_MAP` and resolved dynamically through `importlib` — to add a new sampler, add an entry there rather than importing directly.

### Subject prompt composition (PA-TI)
`src/personalization/subject_prompt.py` is the **only** place the `<S*>, caption` subject segment is built. Both callers cross it: `TokenInverter._sample_prompt` (training) via `compose_training_prompt`, and `SDXLPipeline.compose_subject_text` (generation) via `compose_subject_prompt`. Never re-derive the join inline — the whole point is that train and inference cannot drift.

The separator is `", "` (apposition). Training closes the apposition with a trailing comma because a template continues after `{S}`; inference does not. That difference is the explicit `close_apposition` flag, and the resulting inline-recontextualization gap is pinned by `test_known_gap_inline_apposition_stays_open` — changing it changes generated output and breaks comparability with exp011/013/016/018.

`tests/test_prompt_composition.py` and `tests/test_caption_rerank.py` are GPU-free and run directly (`python tests/<file>.py`, no pytest). Run them after touching composition or captioning — plus `tests/test_prompt_spans.py`, which pins how the composed text maps onto CLIP token positions.

### Evaluation
See `src/evaluation/CLAUDE.md` — registry contract, sequential model loading, `needs` skip semantics, metric return shape.

### Attention analysis
See `src/analysis/CLAUDE.md` — side-channel capture, span/token alignment, which entropy metrics are usable.

### Prompts
`src/generation/prompt_utils.py:load_prompts` accepts CSV or JSON; CSVs need at least `prompt` (others default). `build_prompt_variants` generates a subject × style × quality-modifier grid for combinatorial sweeps. `DEFAULT_NEGATIVE_PROMPT` is the canonical negative prompt — use it instead of hand-rolling new ones.

## Output Layout

The `experiment_name` defaults to the config file's stem (e.g. `exp001_baseline.yaml` → `exp001_baseline`), so `data/generated/`, `results/`, and the config stay aligned automatically. An empty `data/reference/` auto-skips FID rather than failing.