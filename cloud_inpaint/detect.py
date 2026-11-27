"""Automatic detection of obvious colour ghosts (hi-vis, safety orange, ...).

Pipeline: per-pixel **chroma** (max - min of RGB) compared with the chroma
of the surrounding surface (a coarse median over a wide window) -> keep
pixels that are clearly *more vivid* than their surroundings -> closing /
opening -> drop small components.

Chroma rather than plain colour distance is deliberate: real structure such
as white window frames, dark glass or mortar lines differs from the wall in
brightness but is not more saturated, while hi-vis vests, hard hats and
painted vehicles are.  Dull ghosts (dark trousers, grey cars) are not found;
mark those by hand.  Only cells that actually contain points are considered.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

__all__ = ["auto_detect_mask", "robust_threshold"]


def _deviation(image: np.ndarray, occupied: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Color deviation from the local median and from the global median.

    Only occupied cells contribute to the global median, so empty view
    cells can never skew the background estimate.
    """
    local = np.empty_like(image)
    for c in range(3):
        local[:, :, c] = ndimage.median_filter(image[:, :, c], size=9, mode="nearest")
    dev_local = np.sqrt(((image - local) ** 2).sum(axis=2))
    global_median = np.median(image[occupied], axis=0)
    dev_global = np.sqrt(((image - global_median) ** 2).sum(axis=2))
    return dev_local, dev_global


def robust_threshold(values: np.ndarray) -> float:
    """median + 6 * MAD-scaled sigma -- ignores the outlier blob itself."""
    med = float(np.median(values))
    mad = float(np.median(np.abs(values - med)))
    sigma = 1.4826 * mad
    return med + 6.0 * sigma


def _vivid_excess(image: np.ndarray, occupied: np.ndarray) -> np.ndarray:
    """Chroma minus the coarse local median chroma of occupied cells."""
    chroma = image.max(axis=2) - image.min(axis=2)
    h, w = chroma.shape
    f = max(1, min(h, w) // 64)                 # work on a <= ~64-cell grid
    small = chroma[::f, ::f].copy()
    occ_s = occupied[::f, ::f]
    fill = float(np.median(chroma[occupied])) if occupied.any() else 0.0
    small[~occ_s] = fill
    win = max(5, int(min(small.shape) / 4) | 1)
    bg = ndimage.median_filter(small, size=win, mode="nearest")
    bg = np.repeat(np.repeat(bg, f, axis=0), f, axis=1)[:h, :w]
    # Clamp to the scene's own chroma range: floor at the median (next to
    # dark glass or shadow the local median drops, which would make ordinary
    # wall look "vivid"), cap at the 75th percentile (inside a ghost wider
    # than the window the local median *is* the ghost).
    hi = float(np.percentile(chroma[occupied], 75)) if occupied.any() else fill
    return chroma - np.clip(bg, fill, max(fill, hi))


def auto_detect_mask(
    image: np.ndarray,
    occupied: np.ndarray,
    threshold: float | None = None,
    min_area: int = 30,
    close_size: int = 5,
    open_size: int = 3,
) -> np.ndarray:
    """Find vivid colour-ghost blobs in ``image`` (H, W, 3 in [0, 1]).

    ``threshold`` (in [0, 1] chroma units) is how much more saturated than
    the surrounding surface a pixel must be; default 0.18.  ``min_area``
    drops connected components smaller than that many pixels.
    """
    image = np.asarray(image, dtype=np.float64)
    occupied = np.asarray(occupied, dtype=bool)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("image must be (H, W, 3)")
    if not occupied.any():
        return np.zeros(image.shape[:2], dtype=bool)

    if threshold is None:
        threshold = 0.18
    raw = (_vivid_excess(image, occupied) > threshold) & occupied

    struct_close = np.ones((close_size, close_size), dtype=bool)
    struct_open = np.ones((open_size, open_size), dtype=bool)
    raw = ndimage.binary_closing(raw, structure=struct_close, border_value=0)
    raw = ndimage.binary_opening(raw, structure=struct_open, border_value=0)
    raw = ndimage.binary_fill_holes(raw)

    labels, n = ndimage.label(raw)
    if n == 0:
        return np.zeros(image.shape[:2], dtype=bool)
    sizes = np.bincount(labels.ravel())
    keep = np.zeros(n + 1, dtype=bool)
    keep[1:] = sizes[1:] >= max(1, min_area)
    return keep[labels]
