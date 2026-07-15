# CLIP Re-rank Caption Fix (exp013) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 修復 exp011 的 BLIP-2 幻覺尾巴問題 — 以「子句前綴展開 + CLIP 對參考照 re-rank」取代「最長清理句」的 caption 選擇邏輯，並以新實驗 exp013 全量驗收。

**Architecture:** 新增獨立模組 `src/personalization/caption_reranker.py`（純函式 `expand_candidates`/`pick_best` + 有 load/unload 生命週期的 `CaptionReranker`）。`runner.py` 的 Phase 0 在 Stage 1（BLIP-2 caption、unload）之後插入 Stage 1.5：載入 open_clip → re-rank → unload，維持專案「順序載入、用完釋放」慣例。`VLMCaptioner` 不動；rerank 預設關閉，exp011 行為可完整重現。

**Tech Stack:** Python、open_clip（ViT-L-14/openai，沿用評估端同款）、OmegaConf、測試直接 `python tests/xxx.py`（本專案無 pytest）。

**背景（來自 exp011 根因分析）：** BLIP-2 caption 尾巴「of German shepherd that originated in Germany」在推論端把毛色拉成德牧黑褐（DINO 0.522 < 門檻 0.55）；截尾後探針 DINO 0.79/0.81。P3 驗證過的乾淨句「A dachshund dog is a small, long-haired breed」不在 raw 候選內（是截尾產物），所以候選池必須含子句前綴展開。參考照本身是狗躺沙發，故所有候選都要先過 `_strip_context` 砍 pose/場景，否則 CLIP 會把 couch 句排前面、重新引入 couch 汙染。

**⚠ Commit 政策（使用者指示）：** 本輪一律**不 commit**——使用者要看完 exp013 實驗結果再決定。所有 Task 都沒有 commit 步驟。工作區另有使用者自己的未 commit 變更，勿動。

**環境：** 所有 Python 指令都要在 PBDiffusion conda env 內：

```bash
source $(conda info --base 2>/dev/null)/etc/profile.d/conda.sh && conda activate PBDiffusion && <command>
```

---

### Task 1: 候選展開與選擇的純函式（`expand_candidates` / `pick_best`）

**Files:**
- Create: `tests/test_caption_rerank.py`
- Create: `src/personalization/caption_reranker.py`

- [ ] **Step 1: 寫失敗測試**

建立 `tests/test_caption_rerank.py`（風格沿用 `tests/test_prompt_composition.py`：直接執行、sys.path hack、assert + print）：

```python
"""Tests for caption_reranker's pure logic (candidate expansion + selection).

Run directly (no pytest needed):
    python tests/test_caption_rerank.py

GPU-free: expand_candidates / pick_best are pure functions; CaptionReranker is
only constructed, never .load()ed.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.personalization.caption_reranker import (
    CaptionReranker,
    expand_candidates,
    pick_best,
)

# Real raw candidates from results/exp011_pati_dog5 (the motivating failure case).
RAW = [
    "A dachshund dog is a small, long-haired breed of German shepherd that originated in Germany",
    "A dog is lying on a couch in front of an open window",
    "A dachshund dog",
    "A dachshund dog",
    "A dachshund dog is a small, long-haired breed of German shepherd that originated in Germany",
]

P3_CLEAN = "A dachshund dog is a small, long-haired breed"


def test_p3_sentence_in_pool():
    """The probe-verified clean caption (raw sentence cut at ' of ') must be a candidate."""
    assert P3_CLEAN in expand_candidates(RAW)


def test_full_hallucinated_sentence_retained():
    """We don't pre-filter the hallucinated tail — CLIP decides, so the full raw stays."""
    assert RAW[0] in expand_candidates(RAW)


def test_no_scene_leakage():
    """Reference photos show the dog on a couch, so scene words must never reach CLIP —
    otherwise re-rank favors them and couch pollution returns."""
    for c in expand_candidates(RAW):
        low = c.lower()
        assert "couch" not in low and "lying" not in low, f"scene leaked: {c!r}"


def test_dedupe_and_no_empty():
    cands = expand_candidates(RAW)
    assert all(cands), "empty candidate in pool"
    lowered = [c.lower() for c in cands]
    assert len(lowered) == len(set(lowered)), "duplicate candidates"
    assert lowered.count("a dachshund dog") == 1


def test_no_trailing_stopwords():
    """'A dog is lying...' strips to 'A dog is' — the dangling 'is' must be trimmed."""
    for c in expand_candidates(RAW):
        assert c.split()[-1].lower() not in {"is", "a", "an", "the", "and", "with", "of"}, (
            f"trailing stopword: {c!r}"
        )


def test_pick_best_argmax():
    assert pick_best(["a", "bb", "c"], [0.1, 0.5, 0.3]) == "bb"


def test_pick_best_tie_prefers_longer():
    """On ties, more attributes (longer caption) wins."""
    assert pick_best(["short", "longer caption"], [0.5, 0.5]) == "longer caption"


def test_reranker_constructs_without_load():
    r = CaptionReranker(clip_model="ViT-L-14", clip_pretrained="openai")
    assert r.model is None and r.clip_model == "ViT-L-14"


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"\n{len(fns)} tests passed")
```

- [ ] **Step 2: 跑測試確認失敗**

Run: `source $(conda info --base 2>/dev/null)/etc/profile.d/conda.sh && conda activate PBDiffusion && python tests/test_caption_rerank.py`

Expected: FAIL — `ModuleNotFoundError: No module named 'src.personalization.caption_reranker'`

- [ ] **Step 3: 實作 `caption_reranker.py`（純函式部分 + class 骨架）**

建立 `src/personalization/caption_reranker.py`：

```python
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
# is fine — CLIP re-ranking decides; the pool only has to *contain* the clean attribute
# prefix (both cut and uncut versions stay in).
_CLAUSE_MARKERS = (" of ", " that ", " which ", " with ", " and ", ", ")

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
```

- [ ] **Step 4: 跑測試確認通過**

Run: `source $(conda info --base 2>/dev/null)/etc/profile.d/conda.sh && conda activate PBDiffusion && python tests/test_caption_rerank.py`

Expected: `8 tests passed`（若有 fail，先檢查 `_strip_context` 對 fixture 的實際切法，勿直接改測試遷就實作）

- [ ] **Step 5: 跑既有測試確認未破壞**

Run: `source $(conda info --base 2>/dev/null)/etc/profile.d/conda.sh && conda activate PBDiffusion && python tests/test_prompt_composition.py`

Expected: 原本的 PASS 輸出不變

---

### Task 2: Config 預設值（`config.py` + `base.yaml`）

**Files:**
- Modify: `src/utils/config.py:40-44`（`personalization.vlm` 區塊）
- Modify: `configs/base.yaml:37-40`（同步文件，CLAUDE.md 要求兩者一致）
- Test: `tests/test_caption_rerank.py`（追加）

- [ ] **Step 1: 追加失敗測試**

在 `tests/test_caption_rerank.py` 的 `if __name__` 之前追加：

```python
def test_config_defaults_rerank_disabled():
    """DEFAULT_CONFIG must keep rerank off so exp011 behavior stays reproducible."""
    from src.utils.config import load_config

    cfg = load_config(None)
    r = cfg.personalization.vlm.rerank
    assert r.enabled is False
    assert r.clip_model is None and r.clip_pretrained is None
```

Run: `source $(conda info --base 2>/dev/null)/etc/profile.d/conda.sh && conda activate PBDiffusion && python tests/test_caption_rerank.py`

Expected: FAIL — `ConfigAttributeError`（`rerank` 鍵不存在）

- [ ] **Step 2: 修改 `DEFAULT_CONFIG`**

`src/utils/config.py` 的 `"vlm"` 區塊（現為 40-44 行）改為：

```python
        "vlm": {
            "model": "Salesforce/blip2-opt-2.7b",
            "max_attr_tokens": 60,
            "prompt": "Question: Describe the main subject's appearance and distinctive features. Answer:",
            # CLIP re-rank of caption candidates against the reference photos, replacing
            # the longest-cleaned-caption heuristic (which picked BLIP-2's hallucinated
            # tail in exp011). null clip_model/pretrained -> reuse evaluation's CLIP.
            "rerank": {
                "enabled": False,
                "clip_model": None,
                "clip_pretrained": None,
            },
        },
```

- [ ] **Step 3: 同步 `configs/base.yaml`**

`configs/base.yaml` 的 `vlm:` 區塊（現為 37-40 行）改為：

```yaml
  vlm:
    model: Salesforce/blip2-opt-2.7b
    max_attr_tokens: 60
    prompt: "Question: Describe the main subject's appearance and distinctive features. Answer:"
    rerank:                  # CLIP re-rank of caption candidates vs reference photos
      enabled: false
      clip_model: null       # null -> evaluation.clip_model
      clip_pretrained: null  # null -> evaluation.clip_pretrained
```

- [ ] **Step 4: 跑測試確認通過**

Run: `source $(conda info --base 2>/dev/null)/etc/profile.d/conda.sh && conda activate PBDiffusion && python tests/test_caption_rerank.py`

Expected: `9 tests passed`

---

### Task 3: Runner 整合（Phase 0 的 Stage 1.5）

**Files:**
- Modify: `src/personalization/runner.py`（import 區 + Stage 1 迴圈 + 新 Stage 1.5）

沒有單元測試（此段需要 GPU + BLIP-2 + CLIP 實模型）；由 Task 5 的 exp013 端到端執行與 `attribute_prompt_rerank.json` 檢視驗證。

- [ ] **Step 1: 加 import**

`src/personalization/runner.py` 頂部：在既有 import 區加：

```python
import json
```

（放到既有標準庫 import 旁），以及在 `from src.personalization.reference_loader import ...` 附近加：

```python
from src.personalization.caption_reranker import CaptionReranker, expand_candidates, pick_best
```

- [ ] **Step 2: Stage 1 迴圈保留 raw captions**

現有（52-63 行）：

```python
    captions: dict[str, str] = {}
    try:
        for sid in subjects:
            imgs = load_reference_images(
                ref_dir, sid,
                image_size=int(pcfg.inversion.image_size),
            )
            clean, raw = captioner.caption(imgs, return_raw=True)
            captions[sid] = clean
            sub_out = ensure_dir(out_root / sid)
            (sub_out / "attribute_prompt.txt").write_text(clean, encoding="utf-8")
            (sub_out / "attribute_prompt_raw.txt").write_text("\n".join(raw), encoding="utf-8")
```

改為（只加 `raw_by_sid` 兩行）：

```python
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
```

（`finally: captioner.unload()` 區塊不動。）

- [ ] **Step 3: 插入 Stage 1.5**

在 `finally: captioner.unload(); torch.cuda.empty_cache()`（64-66 行）之後、`# --- Stage 2` 註解之前插入：

```python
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
```

- [ ] **Step 4: 驗證 import 與舊路徑不受影響**

Run: `source $(conda info --base 2>/dev/null)/etc/profile.d/conda.sh && conda activate PBDiffusion && python -c "from src.personalization.runner import run_phase0; print('import OK')" && python tests/test_caption_rerank.py && python tests/test_prompt_composition.py`

Expected: `import OK` + 兩個測試檔全 PASS

---

### Task 4: exp013 實驗 config

**Files:**
- Create: `configs/experiments/exp013_pati_dog5_rerank.yaml`

- [ ] **Step 1: 建立 config**

內容 = exp011 + rerank 開關（其餘不變，單變因對照）：

```yaml
# PA-TI on dog5 with CLIP re-ranked attribute caption (fixes exp011's hallucinated
# BLIP-2 tail "of German shepherd..." that dragged coat color to black-and-tan).
# Single-variable change vs exp011_pati_dog5: personalization.vlm.rerank.enabled.
# Scale: floor DINO 0.330 (exp012 class baseline) / gate 0.55 / probe P3 0.79-0.81 /
# ceiling 0.871 (leave-one-out).
paths:
  prompts_file: data/prompts/dog5.csv

generation:
  seeds: [42, 123]

personalization:
  enabled: true
  reference_dir: data/reference
  subjects: [dog5]
  class_words:
    dog5: dog
  vlm:
    rerank:
      enabled: true
  inversion:
    num_steps: 1500

evaluation:
  metrics:
    - clip_score
    - aesthetic_score
    - clip_identity
    - dino_identity
```

- [ ] **Step 2: 驗證 config 合併結果**

Run: `source $(conda info --base 2>/dev/null)/etc/profile.d/conda.sh && conda activate PBDiffusion && python -c "
from src.utils.config import load_config
cfg = load_config('configs/experiments/exp013_pati_dog5_rerank.yaml')
assert cfg.personalization.vlm.rerank.enabled is True
assert cfg.personalization.inversion.num_steps == 1500
assert cfg.personalization.vlm.rerank.clip_model is None
print('exp013 config OK')
"`

Expected: `exp013 config OK`

---

### Task 5: 跑 exp013 全量 + 驗收

**Files:**（無程式變更；產出 `results/exp013_pati_dog5_rerank/` 與 `data/generated/exp013_pati_dog5_rerank/`）

- [ ] **Step 1: 跑之前檢查 GPU 裕度**

Run: `nvidia-smi --query-gpu=memory.used,memory.total --format=csv`

Expected: 本實驗峰值約 19.4 GB（生成階段），確認剩餘 VRAM 足夠（32 GB 卡上他人程序若佔 >12 GB 需等待/協調）。

- [ ] **Step 2: 全量執行（訓練 ~3 分鐘 + 生成 ~1 分鐘 + 評估）**

Run: `source $(conda info --base 2>/dev/null)/etc/profile.d/conda.sh && conda activate PBDiffusion && python scripts/run_experiment.py --config configs/experiments/exp013_pati_dog5_rerank.yaml`

Expected: 正常結束，log 內出現 `Re-ranked caption for 'dog5'`。

- [ ] **Step 3: 檢查 re-rank 是否選對句**

Run: `cat results/exp013_pati_dog5_rerank/personalization/dog5/attribute_prompt.txt && echo --- && cat results/exp013_pati_dog5_rerank/personalization/dog5/attribute_prompt_rerank.json`

Expected: `selected` 是不含「German shepherd」尾巴、不含 couch/場景詞的屬性句（理想 = 「A dachshund dog is a small, long-haired breed」；BLIP-2 有隨機性，raw 候選可能與 exp011 不同，重點是**選中的句子乾淨**）。若選中句仍含幻覺尾巴 → 停下，回報 ranking 全表給使用者，勿自行堆疊修改（systematic-debugging 原則）。

- [ ] **Step 4: 四門檻驗收**

Run: `cat results/exp013_pati_dog5_rerank/metrics.json`

再用 Read 工具逐張目視 `data/generated/exp013_pati_dog5_rerank/` 的 8 張 PNG。

驗收門檻（全部要過）：
1. 目視為同一隻狗（均勻紅棕長毛臘腸犬，非黑褐德牧配色）
2. 場景服從 prompt、無 couch 汙染
3. `dino_identity.mean` ≥ 0.55（預期 0.7+，P3 探針已示範）
4. `clip_score.mean` ≥ ~24

若 DINO 仍 < 0.55：先比對 attribute_prompt.txt 與 P3 句差異、回顧 rerank.json 排序，回報使用者——**不要**動 norm cap / num_steps / p_attribute（前次已證據排除）。

---

### Task 6: TI-only 消融（驗收通過後才跑）

**Files:**（無程式變更；產出 `results/exp013_ti_only/`）

- [ ] **Step 1: 跑消融**

Run: `source $(conda info --base 2>/dev/null)/etc/profile.d/conda.sh && conda activate PBDiffusion && python scripts/run_experiment.py --config configs/experiments/exp013_pati_dog5_rerank.yaml --experiment-name exp013_ti_only personalization.inversion.prompt_bank.p_attribute=0`

Expected: 正常結束（p_attribute=0 → 訓練 prompt 不帶 caption，即純 TI 基準）。

- [ ] **Step 2: 彙整對照表回報使用者**

整理 DINO / CLIP-I / clip_score 對照：exp012 class baseline（0.330 floor）vs exp013_ti_only vs exp013_pati_dog5_rerank vs 天花板 0.871，附 exp011（0.522）作修復前對照。回報後由使用者決定是否 commit（commit 時修復與新功能分開、勿混入使用者自己的 README/CLAUDE.md 變更，訊息用 commit-convention）。
