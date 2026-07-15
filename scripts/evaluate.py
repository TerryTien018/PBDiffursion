"""Evaluate a directory of generated images with selected metrics."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.config import load_config
from src.utils.logging import setup_logger
from src.evaluation.evaluator import run_evaluation, save_results
from src.generation.prompt_utils import load_prompts

logger = setup_logger("evaluate")


def main():
    parser = argparse.ArgumentParser(description="Evaluate generated images")
    parser.add_argument("--image-dir", type=str, required=True, help="Directory containing generated images")
    parser.add_argument("--config", type=str, default=None, help="Config YAML (for metric selection)")
    parser.add_argument("--prompts", type=str, default=None, help="Prompts file (CSV/JSON) for CLIP/ImageReward")
    parser.add_argument("--reference-dir", type=str, default=None, help="Reference images dir for FID")
    parser.add_argument("--experiment-name", type=str, default=None, help="Experiment name for results dir")
    parser.add_argument("overrides", nargs="*", help="Config overrides")
    args = parser.parse_args()

    config = load_config(args.config, args.overrides or None)
    experiment_name = args.experiment_name or Path(args.image_dir).name

    prompts = None
    if args.prompts:
        prompts = load_prompts(args.prompts)

    results = run_evaluation(
        image_dir=args.image_dir,
        config=config,
        prompts=prompts,
        reference_dir=args.reference_dir,
    )

    output_path = save_results(results, config.paths.results_dir, experiment_name)
    logger.info(f"Evaluation complete. Results: {output_path}")

    _print_summary(results)


def _print_summary(results: dict):
    print("\n" + "=" * 50)
    print("EVALUATION SUMMARY")
    print("=" * 50)
    print(f"Images evaluated: {results.get('image_count', 'N/A')}")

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
