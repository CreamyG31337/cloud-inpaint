"""Pure numpy/scipy RGB inpainting for masked 2D view pixels.

The fill is a three-stage pipeline:

1. **Pyramid pull-push** (inverse-distance multi-scale fill) gives a smooth
   initial guess for arbitrarily large holes, without solving a global
   system.
2. **Harmonic relaxation** -- iterative Laplace smoothing restricted to the
   masked region -- relaxes the fill towards the true harmonic
   (thin-plate-like) interpolation of the known border.
3. **Grain matching** (optional) -- the high-frequency residual statistics of
   the unmasked ring around the hole are measured and used to add subtle
   noise inside the filled region, so painted-over concrete or rock does not
   look flat and plastic.

Everything operates on float images in [0, 1] so the same code serves both
8-bit and 16-bit LAS color ranges; the CLI handles the integer scaling.
Only pixels inside ``mask`` are changed.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

__all__ = ["inpaint_image"]


def _down2(a: np.ndarray) -> np.ndarray:
    """Box-filter downsample by 2 (keeps odd sizes)."""
    h, w = a.shape[:2]
    hh, ww = max(1, (h + 1) // 2), max(1, (w + 1) // 2)
    out = np.zeros((hh, ww) + a.shape[2:], dtype=np.float64)
    acc = np.zeros((hh, ww), dtype=np.float64)
    for i in (0, 1):
        for j in (0, 1):
            blk = a[i:h:2, j:w:2]
            oh = min(hh, blk.shape[0])
            ow = min(ww, blk.shape[1])
            out[:oh, :ow] += blk[:oh, :ow]
            acc[:oh, :ow] += 1.0
    if a.ndim == 3:
        return out / acc[..., None]
    return out / acc


def _up2(a: np.ndarray, shape) -> np.ndarray:
    """Nearest-neighbour upsample by 2, cropped/padded to ``shape``."""
    h, w = shape[:2]
    up = np.repeat(np.repeat(a, 2, axis=0), 2, axis=1)
    if up.shape[0] < h or up.shape[1] < w:
        pad_h = max(0, h - up.shape[0])
        pad_w = max(0, w - up.shape[1])
        up = np.pad(up, ((0, pad_h), (0, pad_w)) + ((0, 0),) * (up.ndim - 2), mode="edge")
    return up[:h, :w]


def _pyramid_fill(image: np.ndarray, known: np.ndarray) -> np.ndarray:
    """Pull-push multi-scale fill: unknown pixels inherit from coarser levels."""
    colors: list = []  # per level: (color, coverage) with unknown colors zeroed
    col = np.where(known[..., None], image, 0.0).astype(np.float64)
    cov = known.astype(np.float64)
    while True:
        colors.append((col, cov))
        if col.shape[0] <= 2 or col.shape[1] <= 2:
            break
        col, cov = _down2(col), _down2(cov)

    # Coarsest level: fall back to the mean of the known pixels.
    col, cov = colors[-1]
    if cov.sum() > 0:
        mean = col.sum(axis=(0, 1)) / cov.sum()
    else:
        mean = np.zeros(col.shape[2])
    fill = np.where(cov[..., None] > 0, col / np.maximum(cov[..., None], 1e-12), mean)

    for col, cov in reversed(colors[:-1]):
        up = _up2(fill, col.shape)
        lvl = np.where(cov[..., None] > 0, col / np.maximum(cov[..., None], 1e-12), up)
        fill = lvl
    return fill


def _harmonic_smooth(fill: np.ndarray, mask: np.ndarray, iterations: int) -> np.ndarray:
    """Iterative Laplace relaxation restricted to masked pixels (Jacobi)."""
    x = fill.copy()
    for _ in range(iterations):
        pad = np.pad(x, ((1, 1), (1, 1), (0, 0)), mode="edge")
        avg = (
            pad[:-2, 1:-1] + pad[2:, 1:-1] + pad[1:-1, :-2] + pad[1:-1, 2:]
        ) * 0.25
        x[mask] = avg[mask]
    return x


def _add_grain(
    image: np.ndarray,
    mask: np.ndarray,
    known: np.ndarray,
    strength: float,
    ring_radius: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Add grain matched to the unmasked ring so fills do not look plastic."""
    ring = ndimage.binary_dilation(mask, iterations=ring_radius) & known & ~mask
    if not ring.any() or strength <= 0:
        return image
    out = image.copy()
    noise = rng.standard_normal(image.shape)
    for c in range(image.shape[2]):
        local_mean = ndimage.uniform_filter(image[:, :, c], size=9)
        residual = image[:, :, c] - local_mean
        sigma = float(residual[ring].std())
        if sigma <= 0:
            continue
        out[:, :, c][mask] += strength * sigma * noise[:, :, c][mask]
    return out


def inpaint_image(
    image: np.ndarray,
    mask: np.ndarray,
    smooth_iterations: int = 200,
    texture: bool = True,
    texture_strength: float = 0.5,
    texture_radius: int = 6,
    rng: np.random.Generator | None = None,
    known: np.ndarray | None = None,
) -> np.ndarray:
    """Fill masked pixels of ``image`` (H, W, 3 float in [0, 1]).

    ``known`` (optional, same shape as ``mask``) marks pixels that hold real
    observed colors -- e.g. grid cells that actually contain points.  Pixels
    outside ``known`` (such as empty cells of a projected view) are treated as
    *unknown*, never as black data, and are solved along with the mask.

    Known pixels are never modified; the result is clipped to [0, 1].
    """
    image = np.asarray(image, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("image must be (H, W, 3)")
    if mask.shape != image.shape[:2]:
        raise ValueError("mask shape must match image")
    if not mask.any():
        return image.copy()

    if known is None:
        known = ~mask
    else:
        known = np.asarray(known, dtype=bool) & ~mask

    fill = _pyramid_fill(image, known)
    hole = mask | ~known
    fill = _harmonic_smooth(fill, hole, smooth_iterations)
    if texture:
        if rng is None:
            rng = np.random.default_rng(0)
        fill = _add_grain(fill, mask, known, texture_strength, texture_radius, rng)

    result = image.copy()
    result[mask] = fill[mask]
    return np.clip(result, 0.0, 1.0)
