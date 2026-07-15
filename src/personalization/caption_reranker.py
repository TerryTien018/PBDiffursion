"""Stage 1.5 of PA-TI: pick the attribute caption whose CLIP embedding best matches
the reference photos, instead of trusting BLIP-2's longest sentence (which can carry
hallucinated tails like 'of German shepherd that originated in Germany')."""
from __future__ import annotations

from typing import Iterable

from PIL import Image

from src.personalization.vlm_captioner import _strip_context
from src.utils.logging import setup_logger

logger = setup_logger(__name__)

# Clause boundaries where a raw caption gets cut into prefix variants. Over-generation
# is mostly fine — CLIP re-ranking decides; the pool only has to *contain* the clean
# attribute prefix (both cut and uncut versions stay in). Commas are NOT boundaries:
# they separate attributes ("small, long-haired"), and a mid-list cut can win the
# re-rank by a noise-level CLIP margin while dropping the decisive attribute (exp013).
_CLAUSE_MARKERS = (" of ", " that ", " which ", " with ", " and ")

# A cut like "A dog is lying..." -> "A dog is" leaves a dangling function word; trim it.
_TRAILING_STOPWORDS = {"is", "are", "was", "were", "a", "an", "the", "and", "with", "of"}


def _trim_trailing_stopwords(text: str) -> str:
    words = text.split()
    while words and words[-1].lower() in _TRAILING_STOPWORDS:
        words.pop()
    return " ".join(words)


def expand_candidates(raw_captions: Iterable[str]) -> list[str]:
    """Every clause-boundary prefix of every raw caption, context-stripped and deduped.

    _strip_context runs on every variant because the reference photos themselves show
    the subject in a scene (dog on couch): letting scene phrases reach CLIP would make
    re-rank prefer them and reintroduce scene pollution into the attribute prompt.
    """
    out: list[str] = []
    seen: set[str] = set()
    for raw in raw_captions:
        variants = [raw]
        low = raw.lower()
        for marker in _CLAUSE_MARKERS:
            start = 0
            while (i := low.find(marker, start)) != -1:
                variants.append(raw[:i])
                start = i + 1
        for v in variants:
            v = _trim_trailing_stopwords(_strip_context(v).strip(" ,."))
            key = v.lower()
            if v and key not in seen:
                seen.add(key)
                out.append(v)
    return out


def pick_best(candidates: list[str], scores: list[float]) -> str:
    """Highest CLIP score wins; ties go to the longer caption (more attributes)."""
    return max(zip(candidates, scores), key=lambda cs: (cs[1], len(cs[0])))[0]


class CaptionReranker:
    """Scores candidate captions by mean cosine similarity to reference images in
    CLIP space. Same explicit load()/unload() lifecycle as the other model wrappers."""

    def __init__(self, clip_model: str = "ViT-L-14", clip_pretrained: str = "openai"):
        self.clip_model = clip_model
        self.clip_pretrained = clip_pretrained
        self.model = None
        self.preprocess = None
        self.tokenizer = None
        self.device = None

    def load(self) -> "CaptionReranker":
        import open_clip
        import torch

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"Loading re-rank CLIP: {self.clip_model}/{self.clip_pretrained}")
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            self.clip_model, pretrained=self.clip_pretrained
        )
        self.model = self.model.to(self.device).eval()
        self.tokenizer = open_clip.get_tokenizer(self.clip_model)
        return self

    def score(self, candidates: list[str], ref_images: list[Image.Image]) -> list[float]:
        """Mean cosine similarity of each candidate's text embedding to every reference
        image embedding."""
        import torch

        if self.model is None:
            raise RuntimeError("Re-rank CLIP not loaded. Call .load() first.")

        def _l2(x: torch.Tensor) -> torch.Tensor:
            return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-8)

        with torch.no_grad():
            batch = torch.stack([self.preprocess(im) for im in ref_images]).to(self.device)
            img_feats = _l2(self.model.encode_image(batch))
            tokens = self.tokenizer(candidates).to(self.device)
            txt_feats = _l2(self.model.encode_text(tokens))
            sims = txt_feats @ img_feats.T  # [n_candidates, n_refs]
            return sims.mean(dim=1).cpu().tolist()

    def unload(self) -> None:
        import torch

        if self.model is not None:
            del self.model
            del self.preprocess
            del self.tokenizer
            self.model = None
            self.preprocess = None
            self.tokenizer = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            logger.info("Re-rank CLIP unloaded")


if __name__ == "__main__":
    # Smoke: pure logic only (full load requires GPU + checkpoint download).
    pool = expand_candidates(
        ["A dachshund dog is a small, long-haired breed of German shepherd that originated in Germany"]
    )
    assert "A dachshund dog is a small, long-haired breed" in pool
    assert pick_best(["x", "yy"], [0.1, 0.2]) == "yy"
    print("caption_reranker smoke OK (pure logic; load requires GPU+download)")
