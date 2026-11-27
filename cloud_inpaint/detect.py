"""Automatic detection of obvious RGB outlier blobs ("color ghosts").

Pipeline: robust deviation from both the local median color and the global
median color -> threshold -> morphological opening/closing -> connected
component minimum-area filter.  Only cells that actually contain points are
considered, and the returned mask is a plain boolean grid the caller can
dilate, combine with hand masks, and feed to the inpainter.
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


def auto_detect_mask(
    image: np.ndarray,
    occupied: np.ndarray,
    threshold: float | None = None,
    min_area: int = 30,
    close_size: int = 5,
    open_size: int = 3,
) -> np.ndarray:
    """Find obvious color-artifact blobs in ``image`` (H, W, 3 in [0, 1]).

    ``threshold`` (also in [0, 1]) overrides the automatic robust threshold.
    ``min_area`` drops connected components smaller than that many pixels.
    """
    image = np.asarray(image, dtype=np.float64)
    occupied = np.asarray(occupied, dtype=bool)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("image must be (H, W, 3)")

    dev_local, dev_global = _deviation(image, occupied)
    score = np.maximum(dev_local, dev_global)
    score_values = score[occupied]
    if score_values.size == 0:
        return np.zeros(image.shape[:2], dtype=bool)
    if threshold is None:
        threshold = robust_threshold(score_values)
    raw = (score > threshold) & occupied

    struct_close = np.ones((close_size, close_size), dtype=bool)
    struct_open = np.ones((open_size, open_size), dtype=bool)
    raw = ndimage.binary_closing(raw, structure=struct_close, border_value=0)
    raw = ndimage.binary_opening(raw, structure=struct_open, border_value=0)

    labels, n = ndimage.label(raw)
    if n == 0:
        return np.zeros(image.shape[:2], dtype=bool)
    sizes = np.bincount(labels.ravel())
    keep = np.zeros(n + 1, dtype=bool)
    keep[1:] = sizes[1:] >= max(1, min_area)
    return keep[labels]
