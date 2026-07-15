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

from src.personalization.caption_reranker import CaptionReranker, expand_candidates, pick_best
from src.personalization.checkpoint import load_token
from src.personalization.reference_loader import list_subjects, load_reference_images
from src.personalization.token_inverter import TokenInverter
from src.personalization.vlm_captioner import VLMCaptioner
from src.utils.config import class_word_for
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
    raw_by_sid: dict[str, list[str]] = {}
    try:
        for sid in subjects:
            imgs = load_reference_images(
                ref_dir, sid,
                image_size=int(pcfg.inversion.image_size),
            )
            clean, raw = captioner.caption(imgs, return_raw=True)
            captions[sid] = clean
            raw_by_sid[sid] = raw
            sub_out = ensure_dir(out_root / sid)
            (sub_out / "attribute_prompt.txt").write_text(clean, encoding="utf-8")
            (sub_out / "attribute_prompt_raw.txt").write_text("\n".join(raw), encoding="utf-8")
    finally:
        captioner.unload()
        torch.cuda.empty_cache()

    # --- Stage 1.5: optional CLIP re-rank of caption candidates against reference
    # photos. Runs after the VLM is unloaded (sequential-load convention). Overwrites
    # attribute_prompt.txt so training and generation both consume the re-ranked pick.
    rcfg = pcfg.vlm.rerank
    if bool(rcfg.enabled):
        reranker = CaptionReranker(
            clip_model=rcfg.clip_model or config.evaluation.clip_model,
            clip_pretrained=rcfg.clip_pretrained or config.evaluation.clip_pretrained,
        ).load()
        try:
            for sid in subjects:
                candidates = expand_candidates(raw_by_sid[sid])
                imgs = load_reference_images(
                    ref_dir, sid,
                    image_size=int(pcfg.inversion.image_size),
                )
                scores = reranker.score(candidates, imgs)
                best = pick_best(candidates, scores)
                captions[sid] = best
                sub_out = out_root / sid
                (sub_out / "attribute_prompt.txt").write_text(best, encoding="utf-8")
                ranking = sorted(zip(candidates, scores), key=lambda cs: -cs[1])
                (sub_out / "attribute_prompt_rerank.json").write_text(
                    json.dumps(
                        {
                            "selected": best,
                            "candidates": [
                                {"caption": c, "clip_score": round(s, 4)}
                                for c, s in ranking
                            ],
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )
                logger.info(f"[Phase 0] Re-ranked caption for '{sid}': {best!r}")
        finally:
            reranker.unload()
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
            inversion_cfg=pcfg.inversion,
            class_word=class_word_for(sid, config),
        )
        inverter.add_token()
        log = inverter.train(reference_images=imgs)
        sub_out = out_root / sid
        token_path = inverter.save(sub_out / "token.pt")
        (sub_out / "training_log.json").write_text(json.dumps(log, indent=2))

        registry[sid] = {
            "attribute_prompt": captions[sid],
            "token_path": str(token_path),
            "placeholder": inverter.placeholder,
            "class_word": class_word_for(sid, config),
        }

    # Verify each saved token round-trips.
    for sid, entry in registry.items():
        load_token(entry["token_path"])

    logger.info(f"[Phase 0] Done; {len(registry)} subject(s) personalized")
    return registry


if __name__ == "__main__":
    print("runner module loaded (full run requires SDXL pipeline + GPU)")
