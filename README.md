# PEDiffusion — Prompt Engineering for Diffusion Models

Research framework for evaluating how complex prompt engineering strategies affect SDXL image generation quality.

## Project Structure

```
PEDiffusion/
├── configs/                    # Experiment configurations (YAML)
│   ├── base.yaml               # Default SDXL inference params
│   └── experiments/            # Per-experiment configs
├── src/
│   ├── generation/
│   │   ├── pipeline.py         # SDXL pipeline wrapper
│   │   └── prompt_utils.py     # Prompt loading & combinatorics
│   ├── evaluation/
│   │   ├── fid.py              # FID (clean-fid)
│   │   ├── clip_score.py       # CLIP Score (torchmetrics)
│   │   ├── inception_score.py  # Inception Score (torchmetrics)
│   │   ├── aesthetic.py        # LAION Aesthetic Predictor v2.5
│   │   ├── image_reward.py     # ImageReward
│   │   └── evaluator.py        # Unified evaluator
│   └── utils/
│       ├── config.py           # OmegaConf config loading
│       ├── io.py               # Image I/O utilities
│       └── logging.py          # Logger setup
├── scripts/
│   ├── generate.py             # Generate images from prompts
│   ├── evaluate.py             # Evaluate a directory of images
│   └── run_experiment.py       # Full pipeline: generate + evaluate
├── data/
│   ├── prompts/                # Prompt sets (CSV/JSON)
│   ├── reference/              # Reference images for FID
│   └── generated/              # Output images by experiment
├── results/                    # Metric results (JSON)
└── notebooks/                  # Analysis notebooks
```

## Setup

### Prerequisites

- Linux (WSL2) with NVIDIA GPU
- Conda package manager

### Environment Setup

```bash
conda create -n PEDiffusion python=3.13 -y
conda activate PEDiffusion
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
```

## Usage

### Generate Images

```bash
conda activate PEDiffusion
python scripts/generate.py --config configs/experiments/exp001_baseline.yaml
```

Options:
- `--num-images N` — Limit number of prompts
- `--experiment-name NAME` — Override experiment name

### Evaluate Images

```bash
python scripts/evaluate.py \
    --image-dir data/generated/exp001_baseline \
    --prompts data/prompts/baseline.csv
```

### Full Experiment Pipeline

```bash
python scripts/run_experiment.py \
    --config configs/experiments/exp001_baseline.yaml
```

Add `--skip-generate` to evaluate existing images, or `--skip-evaluate` to only generate.

### Config Overrides

Override any config parameter via CLI:

```bash
python scripts/generate.py \
    --config configs/experiments/exp001_baseline.yaml \
    generation.guidance_scale=9.0 \
    generation.num_inference_steps=30
```

## Evaluation Metrics

| Metric | Description | Range |
|--------|-------------|-------|
| **FID** | Distribution distance between generated and reference images | Lower is better (0 = identical) |
| **CLIP Score** | Text-image semantic alignment | Higher is better |
| **Inception Score** | Image quality and diversity | Higher is better |
| **Aesthetic Score** | LAION aesthetic predictor (1-10 scale) | Higher is better |
| **ImageReward** | Human preference-based scoring | Higher is better |

## Experiment Configuration

Configs use hierarchical YAML with `base.yaml` defaults. Example experiment config:

```yaml
paths:
  prompts_file: data/prompts/baseline.csv

generation:
  seeds: [42, 123, 456]
  guidance_scale: 7.5
  num_inference_steps: 50
```

## Prompt Format

CSV with columns: `id`, `prompt`, `negative_prompt`, `category`

```csv
id,prompt,negative_prompt,category
p0001,"A majestic lion at sunset","lowres, blurry",animal
```

Or JSON:

```json
[
  {"id": "p0001", "prompt": "A majestic lion at sunset", "negative_prompt": "lowres, blurry"}
]
```
