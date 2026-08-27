"""Generate images from prompts using SDXL pipeline."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.config import load_config
from src.utils.logging import setup_logger
from src.generation.pipeline import SDXLPipeline
from src.generation.prompt_utils import describe_prompts, load_prompts, select_prompts

logger = setup_logger("generate")


def main():
    parser = argparse.ArgumentParser(description="Generate images with SDXL")
    parser.add_argument("--config", type=str, required=True, help="Path to experiment config YAML")
    parser.add_argument(
        "--num-images", type=int, default=None,
        help="Limit prompts PER SUBJECT on a subject-tagged prompt file (a plain head() "
             "would drop whole subjects without saying so); a head() otherwise",
    )
    parser.add_argument("--experiment-name", type=str, default=None, help="Override experiment name")
    parser.add_argument("overrides", nargs="*", help="Config overrides (e.g. generation.guidance_scale=9.0)")
    args = parser.parse_args()

    config = load_config(args.config, args.overrides or None)
    experiment_name = args.experiment_name or Path(args.config).stem

    prompts_file = config.paths.get("prompts_file")
    if not prompts_file:
        logger.error("No prompts_file specified in config")
        sys.exit(1)

    try:
        prompts = select_prompts(
            load_prompts(prompts_file),
            subjects=list(config.personalization.subjects),
            limit=args.num_images,
        )
    except ValueError as exc:
        logger.error(str(exc))
        sys.exit(1)

    logger.info(f"Experiment: {experiment_name}")
    logger.info(f"Prompts: {describe_prompts(prompts)}, Seeds: {config.generation.seeds}")

    pcfg = config.get("personalization", None)
    if pcfg and bool(pcfg.get("enabled", False)):
        logger.warning(
            "personalization.enabled is set, but generate.py does not run Phase 0 — "
            "placeholder tokens would be treated as literal text. Use run_experiment.py."
        )

    pipeline = SDXLPipeline(config)
    pipeline.load()

    try:
        results = pipeline.generate_batch(
            prompts,
            output_dir=config.paths.output_dir,
            experiment_name=experiment_name,
        )
        logger.info(f"Generated {len(results)} images")
    finally:
        pipeline.unload()


if __name__ == "__main__":
    main()
