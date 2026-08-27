"""Capture SDXL cross-attention during generation without changing what is generated.

`diffusers 0.38`'s `AttnProcessor2_0` runs `F.scaled_dot_product_attention`, a fused
kernel that never materialises the attention probabilities — so no forward hook can
read them. The only way to see them is to install a processor that computes a second,
side-channel `softmax(q·kᵀ·scale)` while leaving the *output* path on SDPA exactly as
it was. That is the contract this module keeps, and it is why the generated image is
expected to be bit-identical to a run without capture: the analysis must describe the
image the experiment actually produced, not a numerically adjacent one.

What is captured, and why only that (see the plan's Q3/Q4):

  - Only the 32x32 layers (`down_blocks.2`, `mid_block`, `up_blocks.0` at 1024x1024).
    These are SDXL's semantic level; 64x64 would cost 30-50% more time for a second,
    separate question.
  - Only the conditional half of the CFG batch. diffusers packs `[negative, positive]`
    into one UNet call, and the positive half is the one carrying the prompt.
  - Every denoising step, kept whole. Storage is ~24MB per image, and the raw tensor
    is the one artifact that cannot be recomputed without another GPU run — metrics
    and overlays are both downstream of it.

Per-place sums (not means) are stored alongside the layer count, so the headline
"simple mean over all 60 layers" is exactly `sum(all places) / total_layers`, while
the per-place breakdown comes free.
"""
from __future__ import annotations

import math
from contextlib import contextmanager

import numpy as np
import torch
from diffusers.models.attention_processor import AttnProcessor2_0

from src.utils.logging import setup_logger

logger = setup_logger(__name__)

# UNet attn_processor key prefixes for the 32x32 blocks at 1024x1024.
DEFAULT_PLACES = ("down_blocks.2", "mid_block", "up_blocks.0")


def _place_of(name: str, places: tuple[str, ...]) -> str | None:
    for place in places:
        if name.startswith(place):
            return place
    return None


class AttentionStore:
    """Accumulates head-averaged cross-attention, one frame per denoising step."""

    def __init__(
        self,
        latent_height: int,
        latent_width: int,
        resolution: int,
        places: tuple[str, ...] = DEFAULT_PLACES,
        do_cfg: bool = True,
    ):
        self.latent_hw = (latent_height, latent_width)
        self.resolution = resolution
        self.places = tuple(places)
        self.do_cfg = do_cfg

        self.grid: tuple[int, int] | None = None
        self.frames: dict[str, list[np.ndarray]] = {p: [] for p in self.places}
        self.layers_per_step: dict[str, int] = {p: 0 for p in self.places}
        self._acc: dict[str, torch.Tensor | None] = {p: None for p in self.places}
        self._acc_layers: dict[str, int] = {p: 0 for p in self.places}
        self.skipped: dict[str, str] = {}

    # -- capture side -------------------------------------------------------

    def grid_for(self, num_queries: int) -> tuple[int, int]:
        """Spatial grid of a query sequence, preserving the latent aspect ratio."""
        h, w = self.latent_hw
        factor = math.sqrt(num_queries / (h * w))
        return round(h * factor), round(w * factor)

    def wants(self, num_queries: int) -> bool:
        return max(self.grid_for(num_queries)) == self.resolution

    def record(self, place: str, probs: torch.Tensor) -> None:
        """`probs` is (queries, keys), already head-averaged and CFG-selected."""
        if self.grid is None:
            self.grid = self.grid_for(probs.shape[0])
        acc = self._acc[place]
        self._acc[place] = probs if acc is None else acc + probs
        self._acc_layers[place] += 1

    def note_skip(self, name: str, reason: str) -> None:
        self.skipped[name] = reason

    # -- step boundary ------------------------------------------------------

    def on_step_end(self, pipe, step_index, timestep, callback_kwargs):
        """diffusers `callback_on_step_end`. Closes the current step's frame.

        Step boundaries come from the pipeline's own callback rather than from
        counting UNet calls, so the capture does not depend on an undocumented
        one-forward-per-step assumption.
        """
        self.close_step()
        return callback_kwargs

    def close_step(self) -> None:
        for place in self.places:
            acc, layers = self._acc[place], self._acc_layers[place]
            self._acc[place] = None
            self._acc_layers[place] = 0
            if acc is None:
                continue
            expected = self.layers_per_step[place]
            if expected and layers != expected:
                # A step that saw a different number of layers is not comparable to
                # the others; dropping it beats silently rescaling the whole series.
                logger.warning(
                    f"Dropping partial frame for {place}: {layers} layers, expected {expected}"
                )
                continue
            self.frames[place].append(acc.to(torch.float32).cpu().numpy())
            self.layers_per_step[place] = layers

    # -- read side ----------------------------------------------------------

    @property
    def total_layers(self) -> int:
        return sum(self.layers_per_step.values())

    @property
    def num_steps(self) -> int:
        return min((len(f) for f in self.frames.values() if f), default=0)

    def stacked(self) -> dict[str, np.ndarray]:
        """place -> (steps, queries, keys) array of per-step *sums* over layers."""
        return {p: np.stack(f) for p, f in self.frames.items() if f}

    def summary(self) -> dict:
        return {
            "grid": list(self.grid) if self.grid else None,
            "resolution": self.resolution,
            "num_steps": self.num_steps,
            "layers_per_step": dict(self.layers_per_step),
            "total_layers": self.total_layers,
            "cfg_conditional_half_only": self.do_cfg,
            "skipped_layers": self.skipped,
        }


class CrossAttnCaptureProcessor(AttnProcessor2_0):
    """AttnProcessor2_0 plus a read-only side channel for the attention probabilities.

    The output path is delegated to the parent unchanged. The extra `to_q`/`to_k`
    are recomputed rather than intercepted precisely so that the parent's call is
    byte-for-byte the call it would have made without this class in the way.
    """

    def __init__(self, store: AttentionStore, place: str, name: str):
        super().__init__()
        self.store = store
        self.place = place
        self.name = name
        self._checked = False

    def _capturable(self, attn, hidden_states) -> bool:
        """Only capture where recomputing q/k needs no pre-normalisation we would
        have to mirror. SDXL's attn2 satisfies all of these; anything else is
        skipped with a note rather than silently mis-measured."""
        if hidden_states.ndim != 3:
            return self._reject("hidden_states is not (batch, seq, dim)")
        for attr in ("spatial_norm", "group_norm", "norm_q", "norm_k"):
            if getattr(attn, attr, None) is not None:
                return self._reject(f"{attr} is set")
        if getattr(attn, "norm_cross", None):
            return self._reject("norm_cross is set")
        return True

    def _reject(self, reason: str) -> bool:
        if not self._checked:
            self.store.note_skip(self.name, reason)
            logger.warning(f"Not capturing {self.name}: {reason}")
        return False

    def __call__(
        self,
        attn,
        hidden_states,
        encoder_hidden_states=None,
        attention_mask=None,
        temb=None,
        *args,
        **kwargs,
    ):
        if encoder_hidden_states is not None and self._capturable(attn, hidden_states):
            self._record(attn, hidden_states, encoder_hidden_states)
        self._checked = True
        return super().__call__(
            attn, hidden_states, encoder_hidden_states, attention_mask, temb,
            *args, **kwargs,
        )

    def _record(self, attn, hidden_states, encoder_hidden_states) -> None:
        if not self.store.wants(hidden_states.shape[1]):
            return
        query = attn.to_q(hidden_states)
        key = attn.to_k(encoder_hidden_states)

        batch, num_queries, inner = query.shape
        head_dim = inner // attn.heads
        query = query.view(batch, num_queries, attn.heads, head_dim).transpose(1, 2)
        key = key.view(batch, -1, attn.heads, head_dim).transpose(1, 2)

        if self.store.do_cfg and batch % 2 == 0:
            half = batch // 2
            query, key = query[half:], key[half:]

        probs = torch.softmax(
            query.float() @ key.float().transpose(-1, -2) * attn.scale, dim=-1
        )
        self.store.record(self.place, probs.mean(dim=(0, 1)))


@contextmanager
def capture_cross_attention(
    unet,
    store: AttentionStore,
    places: tuple[str, ...] = DEFAULT_PLACES,
):
    """Install capture processors on the selected cross-attention layers.

    Only `attn2` (cross-attention) processors in the named blocks are replaced;
    self-attention and every other block keep their original processor. The full
    original mapping is restored on exit, including on exception.
    """
    original = dict(unet.attn_processors)
    patched = dict(original)
    installed = 0
    for name in original:
        if not name.endswith("attn2.processor"):
            continue
        place = _place_of(name, places)
        if place is None:
            continue
        patched[name] = CrossAttnCaptureProcessor(store, place, name)
        installed += 1

    if installed == 0:
        logger.warning(f"No cross-attention layers matched places={places}")

    unet.set_attn_processor(patched)
    logger.info(f"Capturing cross-attention on {installed} layer(s) across {len(places)} place(s)")
    try:
        yield store
    finally:
        unet.set_attn_processor(original)
        store.close_step()  # flush a partial step if generation ended mid-callback
