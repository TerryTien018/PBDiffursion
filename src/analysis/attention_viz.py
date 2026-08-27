"""Heatmap overlays for captured attention, using only numpy + PIL.

`matplotlib` is not installed, and README documents that rebuilding this environment
from `requirements.txt` already needs two workarounds — adding a dependency to draw
pictures is a poor trade. Overlays are PIL's strength anyway; statistical plots are
not attempted here, the summary CSV covers those.

The colour ramp is a piecewise-linear approximation of Turbo: perceptually ordered
(so "brighter = more attention" reads correctly) and distinguishable on top of an
arbitrary photograph, which a plain red alpha wash is not.
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Turbo anchors at 1/8 intervals; linear interpolation between them is close enough
# for a diagnostic overlay and needs no dependency.
_TURBO_ANCHORS = np.array([
    (48, 18, 59), (70, 107, 227), (54, 174, 248), (49, 224, 190),
    (137, 248, 110), (216, 219, 55), (254, 152, 39), (232, 72, 10), (122, 4, 3),
], dtype=np.float64)


def _turbo_lut() -> np.ndarray:
    x = np.linspace(0, len(_TURBO_ANCHORS) - 1, 256)
    lo = np.floor(x).astype(int)
    hi = np.minimum(lo + 1, len(_TURBO_ANCHORS) - 1)
    t = (x - lo)[:, None]
    return (_TURBO_ANCHORS[lo] * (1 - t) + _TURBO_ANCHORS[hi] * t).astype(np.uint8)


TURBO = _turbo_lut()


def _font(size: int = 22):
    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


def heatmap(weights: np.ndarray, grid: tuple[int, int], size: tuple[int, int]) -> Image.Image:
    """Colourise one span's attention map and upsample it to image size.

    Normalised per-map to its own maximum: absolute magnitudes differ by an order of
    magnitude between spans, so a shared scale would render most maps black. The
    quantitative comparison lives in the metrics; this shows *where*, not *how much*.
    """
    m = weights.reshape(grid).astype(np.float64)
    peak = m.max()
    norm = m / peak if peak > 0 else np.zeros_like(m)
    rgb = TURBO[(norm * 255).astype(np.uint8)]
    return Image.fromarray(rgb, mode="RGB").resize(size, Image.BICUBIC)


def overlay(base: Image.Image, weights: np.ndarray, grid: tuple[int, int],
            alpha: float = 0.55) -> Image.Image:
    return Image.blend(base.convert("RGB"), heatmap(weights, grid, base.size), alpha)


def _label(img: Image.Image, lines: list[str]) -> Image.Image:
    draw = ImageDraw.Draw(img)
    font = _font(max(16, img.width // 26))
    y = 6
    for line in lines:
        # Cheap outline: legible over both a bright heatmap and a dark photo.
        for dx, dy in ((-2, 0), (2, 0), (0, -2), (0, 2)):
            draw.text((8 + dx, y + dy), line, font=font, fill=(0, 0, 0))
        draw.text((8, y), line, font=font, fill=(255, 255, 255))
        y += font.size + 4
    return img


def overlay_grid(
    base: Image.Image,
    panels: list[tuple[str, np.ndarray, list[str]]],
    grid: tuple[int, int],
    *,
    alpha: float = 0.55,
    thumb: int = 384,
    columns: int = 3,
) -> Image.Image:
    """Contact sheet: the source image first, then one overlay per panel."""
    small = base.convert("RGB").resize((thumb, thumb), Image.LANCZOS)
    cells = [_label(small.copy(), ["source"])]
    for _, weights, lines in panels:
        cells.append(_label(overlay(small, weights, grid, alpha), lines))

    cols = min(columns, len(cells))
    rows = (len(cells) + cols - 1) // cols
    pad = 6
    sheet = Image.new(
        "RGB",
        (cols * thumb + (cols + 1) * pad, rows * thumb + (rows + 1) * pad),
        (18, 18, 18),
    )
    for i, cell in enumerate(cells):
        r, c = divmod(i, cols)
        sheet.paste(cell, (pad + c * (thumb + pad), pad + r * (thumb + pad)))
    return sheet


if __name__ == "__main__":
    demo = Image.new("RGB", (256, 256), (60, 60, 90))
    w = np.zeros(32 * 32)
    w[32 * 10 + 12] = 1.0
    overlay_grid(demo, [("spike", w, ["spike", "share 1.000"])], (32, 32), thumb=128)
    print("attention_viz smoke OK")
