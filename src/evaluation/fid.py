from __future__ import annotations

from pathlib import Path

from src.utils.logging import setup_logger

logger = setup_logger(__name__)


def compute_fid(generated_dir: str | Path, reference_dir: str | Path) -> float:
    """Compute FID between generated and reference image directories using clean-fid."""
    from cleanfid import fid

    generated_dir = str(Path(generated_dir))
    reference_dir = str(Path(reference_dir))

    logger.info(f"Computing FID: {generated_dir} vs {reference_dir}")
    score = fid.compute_fid(generated_dir, reference_dir)
    logger.info(f"FID: {score:.4f}")
    return score
