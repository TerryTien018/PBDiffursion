"""Full experiment pipeline: generate images + evaluate metrics."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.config import load_config, save_config
from src.utils.logging import setup_logger
from src.generation.pipeline import SDXLPipeline
from src.generation.prompt_utils import load_prompts
from src.evaluation.evaluator import run_evaluation, save_results

logger = setup_logger("experiment")


def main():
    parser = argparse.ArgumentParser(description="Run full experiment: generate + evaluate")
    parser.add_argument("--config", type=str, required=True, help="Experiment config YAML")
    parser.add_argument("--experiment-name", type=str, default=None)
    parser.add_argument("--skip-generate", action="store_true", help="Skip generation, evaluate existing images")
    parser.add_argument("--skip-evaluate", action="store_true", help="Skip evaluation, only generate")
    parser.add_argument("--num-images", type=int, default=None)
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()

    config = load_config(args.config, args.overrides or None)
    experiment_name = args.experiment_name or Path(args.config).stem

    prompts_file = config.paths.get("prompts_file")
    if not prompts_file:
        logger.error("No prompts_file in config")
        sys.exit(1)

    prompts = load_prompts(prompts_file)
    if args.num_images:
        prompts = prompts[: args.num_images]

    output_dir = Path(config.paths.output_dir) / experiment_name
    results_dir = Path(config.paths.results_dir) / experiment_name

    logger.info(f"=== Experiment: {experiment_name} ===")

    # Save experiment config for reproducibility
    results_dir.mkdir(parents=True, exist_ok=True)
    save_config(config, results_dir / "config.yaml")

    personalization_registry: dict = {}

    if not args.skip_generate:
        pipeline = SDXLPipeline(config)
        pipeline.load()
        try:
            pcfg = config.get("personalization", None)
            if pcfg and bool(pcfg.get("enabled", False)):
                logger.info("--- Phase 0: Personalization ---")
                from src.personalization.runner import run_phase0
                personalization_registry = run_phase0(config, pipeline.pipe, results_dir)
                pipeline.load_personalization(personalization_registry)

            logger.info("--- Phase 1: Generation ---")
            pipeline.generate_batch(prompts, config.paths.output_dir, experiment_name)
        finally:
            pipeline.unload()
    else:
        logger.info("Skipping generation (--skip-generate)")
        pcfg = config.get("personalization", None)
        if pcfg and bool(pcfg.get("enabled", False)):
            logger.warning(
                "--skip-generate also skips personalization Phase 0; "
                f"images in {output_dir} must already come from a personalized run"
            )

    if not args.skip_evaluate:
        logger.info("--- Phase 2: Evaluation ---")
        results = run_evaluation(
            image_dir=output_dir,
            config=config,
            prompts=prompts,
            reference_dir=config.paths.get("reference_dir"),
        )
        save_results(results, config.paths.results_dir, experiment_name)
        _print_summary(results)
    else:
        logger.info("Skipping evaluation (--skip-evaluate)")

    logger.info(f"=== Experiment {experiment_name} complete ===")


def _print_summary(results: dict):
    print("\n" + "=" * 50)
    print("EVALUATION SUMMARY")
    print("=" * 50)
    for key in ["fid", "clip_score", "inception_score", "aesthetic_score",
                "image_reward", "clip_identity", "dino_identity"]:
        value = results.get(key)
        if value is None:
            continue
        if isinstance(value, dict):
            if "error" in value:
                print(f"  {key}: ERROR - {value['error']}")
            elif value.get("mean") is not None:
                std = value.get("std")
                extra = f" ± {std:.4f}" if isinstance(std, (int, float)) else ""
                print(f"  {key}: {value['mean']:.4f}{extra}")
            else:
                print(f"  {key}: n/a (no valid scores)")
        elif isinstance(value, (int, float)):
            print(f"  {key}: {value:.4f}")
    print("=" * 50)


if __name__ == "__main__":
    main()
