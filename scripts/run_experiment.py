"""Full experiment pipeline: generate images + evaluate metrics."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.config import load_config, save_config
from src.utils.logging import setup_logger
from src.generation.pipeline import SDXLPipeline
from src.generation.prompt_utils import describe_prompts, load_prompts, select_prompts
from src.evaluation.evaluator import print_summary, run_evaluation, save_results

logger = setup_logger("experiment")


def main():
    parser = argparse.ArgumentParser(description="Run full experiment: generate + evaluate")
    parser.add_argument("--config", type=str, required=True, help="Experiment config YAML")
    parser.add_argument("--experiment-name", type=str, default=None)
    parser.add_argument("--skip-generate", action="store_true", help="Skip generation, evaluate existing images")
    parser.add_argument("--skip-evaluate", action="store_true", help="Skip evaluation, only generate")
    parser.add_argument(
        "--num-images", type=int, default=None,
        help="Limit prompts PER SUBJECT on a subject-tagged prompt file (a plain head() "
             "would drop whole subjects without saying so); a head() otherwise",
    )
    parser.add_argument(
        "--reuse-personalization", type=str, default=None, metavar="RESULTS_DIR",
        help="Load learned tokens from a previous run's results dir instead of retraining "
             "(required for inference-side ablations, which must hold the token fixed)",
    )
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()

    config = load_config(args.config, args.overrides or None)
    experiment_name = args.experiment_name or Path(args.config).stem

    prompts_file = config.paths.get("prompts_file")
    if not prompts_file:
        logger.error("No prompts_file in config")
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

    output_dir = Path(config.paths.output_dir) / experiment_name
    results_dir = Path(config.paths.results_dir) / experiment_name

    logger.info(f"=== Experiment: {experiment_name} ===")
    logger.info(f"Prompts: {describe_prompts(prompts)}")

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
                if args.reuse_personalization:
                    from src.personalization.runner import load_registry
                    personalization_registry = load_registry(args.reuse_personalization, config)
                else:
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
        if personalization_registry:
            results["personalization"] = {
                sid: {
                    "train_seconds": e.get("train_seconds"),
                    "train_steps": e.get("train_steps"),
                    "attribute_prompt": e.get("attribute_prompt"),
                }
                for sid, e in personalization_registry.items()
            }
        save_results(results, config.paths.results_dir, experiment_name)
        print_summary(results)
    else:
        logger.info("Skipping evaluation (--skip-evaluate)")

    logger.info(f"=== Experiment {experiment_name} complete ===")


if __name__ == "__main__":
    main()
