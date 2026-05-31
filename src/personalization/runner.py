"""Phase-0 orchestrator: for each subject, run VLM captioning then TI training.

Writes per-subject artifacts to results/<exp>/personalization/<subject_id>/:
  - token.pt           (learned embeddings)
  - attribute_prompt.txt (VLM output, frozen for reproducibility)
  - training_log.json  (per-step loss + wall time)
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
from omegaconf import DictConfig

from src.personalization.checkpoint import load_token
from src.personalization.reference_loader import list_subjects, load_reference_images
from src.personalization.token_inverter import TokenInverter
from src.personalization.vlm_captioner import VLMCaptioner
from src.utils.io import ensure_dir
from src.utils.logging import setup_logger

logger = setup_logger(__name__)


def run_phase0(
    config: DictConfig,
    sdxl_pipe,  # loaded diffusers.StableDiffusionXLPipeline
    results_dir: str | Path,
) -> dict[str, dict]:
    """For each subject in config.personalization.subjects (or auto-detected), produce artifacts.

    Returns a registry: {subject_id: {"attribute_prompt": str, "token_path": str}}.
    """
    pcfg = config.personalization
    ref_dir = Path(pcfg.reference_dir)
    subjects = list(pcfg.subjects) or list_subjects(ref_dir)
    if not subjects:
        logger.warning(f"No subjects found under {ref_dir}; skipping Phase 0")
        return {}

    out_root = ensure_dir(Path(results_dir) / "personalization")

    # --- Stage 1: VLM captioning for ALL subjects, then unload VLM before SDXL training ---
    captioner = VLMCaptioner(
        model_name=pcfg.vlm.model,
        prompt=pcfg.vlm.prompt,
        max_new_tokens=int(pcfg.vlm.max_attr_tokens),
    ).load()

    captions: dict[str, str] = {}
    try:
        for sid in subjects:
            imgs = load_reference_images(
                ref_dir, sid,
                image_size=int(pcfg.inversion.image_size),
            )
            captions[sid] = captioner.caption(imgs)
            sub_out = ensure_dir(out_root / sid)
            (sub_out / "attribute_prompt.txt").write_text(captions[sid], encoding="utf-8")
    finally:
        captioner.unload()
        torch.cuda.empty_cache()

    # --- Stage 2: TI training per subject. SDXL pipe is already loaded by caller. ---
    registry: dict[str, dict] = {}
    for sid in subjects:
        logger.info(f"[Phase 0] Inverting token for subject '{sid}'")
        imgs = load_reference_images(ref_dir, sid, image_size=int(pcfg.inversion.image_size))
        inverter = TokenInverter(
            sdxl_pipe=sdxl_pipe,
            subject_id=sid,
            attribute_prompt=captions[sid],
            placeholder_template=pcfg.inversion.placeholder_token,
            init_strategy=pcfg.inversion.init_strategy,
            image_size=int(pcfg.inversion.image_size),
        )
        inverter.add_token(imgs)
        log = inverter.train(
            reference_images=imgs,
            num_steps=int(pcfg.inversion.num_steps),
            learning_rate=float(pcfg.inversion.learning_rate),
            lr_min=float(pcfg.inversion.lr_min),
            lr_schedule=str(pcfg.inversion.lr_schedule),
        )
        sub_out = out_root / sid
        token_path = inverter.save(sub_out / "token.pt")
        (sub_out / "training_log.json").write_text(json.dumps(log, indent=2))

        registry[sid] = {
            "attribute_prompt": captions[sid],
            "token_path": str(token_path),
            "placeholder": inverter.placeholder,
        }

    # Verify each saved token round-trips.
    for sid, entry in registry.items():
        load_token(entry["token_path"])

    logger.info(f"[Phase 0] Done; {len(registry)} subject(s) personalized")
    return registry


if __name__ == "__main__":
    print("runner module loaded (full run requires SDXL pipeline + GPU)")
