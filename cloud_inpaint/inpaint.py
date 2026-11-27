"""Pure numpy/scipy RGB inpainting for masked 2D view pixels.

Two fill strategies, chosen per connected mask component:

* **Offset clone** (default when it fits) -- search, with FFT correlations,
  for the single shift ``d`` whose source region best matches the ring of
  real pixels around the hole and fully covers it, copy the hole from
  ``I(x + d)``, then Poisson-correct it: the colour difference along the
  border is harmonically interpolated across the hole, so the clone takes
  on the local tone with no visible seam.  Real texture -- brick courses,
  mortar lines, asphalt grain -- comes along for free, aligned, because a
  good shift on a periodic surface is a multiple of its period.
* **Smooth fill** (fallback, or ``method="smooth"``) -- pyramid pull-push
  fill, harmonic relaxation and grain matched to the surrounding ring.  Used
  for holes too large to find a clean source for.

Everything works on float images in [0, 1] and on crops around each mask
component, so a small mask in a large view stays fast.  Only pixels inside
``mask`` change.
"""

from __future__ import annotations

import numpy as np
from scipy import fft as sfft
from scipy import ndimage

__all__ = ["inpaint_image"]


# --------------------------------------------------------------------------
# Smooth fill building blocks
# --------------------------------------------------------------------------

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
    levels: list = []
    col = np.where(known[..., None], image, 0.0).astype(np.float64)
    cov = known.astype(np.float64)
    while True:
        levels.append((col, cov))
        if col.shape[0] <= 2 or col.shape[1] <= 2:
            break
        col, cov = _down2(col), _down2(cov)

    col, cov = levels[-1]
    mean = col.sum(axis=(0, 1)) / cov.sum() if cov.sum() > 0 else np.zeros(col.shape[2])
    fill = np.where(cov[..., None] > 0, col / np.maximum(cov[..., None], 1e-12), mean)
    for col, cov in reversed(levels[:-1]):
        up = _up2(fill, col.shape)
        fill = np.where(cov[..., None] > 0, col / np.maximum(cov[..., None], 1e-12), up)
    return fill


def _harmonic_smooth(fill: np.ndarray, mask: np.ndarray, iterations: int) -> np.ndarray:
    """Iterative Laplace relaxation restricted to masked pixels (Jacobi)."""
    x = fill.copy()
    if not mask.any():
        return x
    for _ in range(iterations):
        pad = np.pad(x, ((1, 1), (1, 1), (0, 0)), mode="edge")
        avg = (pad[:-2, 1:-1] + pad[2:, 1:-1] + pad[1:-1, :-2] + pad[1:-1, 2:]) * 0.25
        x[mask] = avg[mask]
    return x


def _add_grain(image, mask, known, strength, ring_radius, rng):
    """Add grain matched to the unmasked ring so fills do not look plastic."""
    ring = ndimage.binary_dilation(mask, iterations=ring_radius) & known & ~mask
    if not ring.any() or strength <= 0:
        return image
    out = image.copy()
    noise = rng.standard_normal(image.shape)
    for c in range(image.shape[2]):
        local_mean = ndimage.uniform_filter(image[:, :, c], size=9)
        sigma = float((image[:, :, c] - local_mean)[ring].std())
        if sigma > 0:
            out[:, :, c][mask] += strength * sigma * noise[:, :, c][mask]
    return out


def _smooth_fill(img, hole, known, iterations, texture, strength, radius, rng):
    fill = _pyramid_fill(img, known)
    fill = _harmonic_smooth(fill, hole | ~known, iterations)
    if texture:
        fill = _add_grain(fill, hole, known, strength, radius, rng)
    return fill


# --------------------------------------------------------------------------
# Offset clone (FFT shift search + Poisson correction)
# --------------------------------------------------------------------------

def _corr_fn(shape):
    """Return corr(a, b)[d] = sum_x a(x) * b(x + d) for all 2D shifts d."""
    h, w = shape
    ph, pw = sfft.next_fast_len(2 * h - 1), sfft.next_fast_len(2 * w - 1)

    def F(a):
        return sfft.rfft2(a, (ph, pw), workers=-1)

    def inv(spec):
        return sfft.irfft2(spec, (ph, pw), workers=-1)

    iy = np.arange(ph)
    ix = np.arange(pw)
    dy = np.where(iy < h, iy, iy - ph)
    dx = np.where(ix < w, ix, ix - pw)
    ok = (np.abs(dy) < h)[:, None] & (np.abs(dx) < w)[None, :]
    return F, inv, dy, dx, ok


def _find_offset(img, target, valid, ring):
    """Best shift (dy, dx) so I(x+d) covers ``target`` and matches ``ring``."""
    F, inv, dy, dx, ok = _corr_fn(target.shape)
    R = ring.astype(np.float64)
    T = target.astype(np.float64)
    V = valid.astype(np.float64)
    vi = img * V[..., None]
    ri = img * R[..., None]
    fR, fV = F(R), F(V)

    n_ring = inv(np.conj(fR) * fV)
    cover = inv(np.conj(F(T)) * fV)
    a = inv(np.conj(fR) * F((vi * img).sum(axis=2)))
    c = inv(np.conj(F((ri * img).sum(axis=2))) * fV)
    b_spec = 0
    for ch in range(img.shape[2]):
        b_spec = b_spec + np.conj(F(ri[:, :, ch])) * F(vi[:, :, ch])
    b = inv(b_spec)

    need_cover = 0.97 * T.sum()
    need_ring = 0.7 * R.sum()
    good = ok & (cover >= need_cover - 0.5) & (n_ring >= need_ring - 0.5)
    if not good.any():
        return None
    ssd = (a - 2.0 * b + c) / np.maximum(n_ring, 1.0)
    # gentle preference for nearby sources (same lighting, same material)
    dist = np.hypot(dy[:, None], dx[None, :]) / max(target.shape)
    score = np.where(good, np.maximum(ssd, 0.0) * (1.0 + 0.25 * dist), np.inf)
    iy, ix = np.unravel_index(int(np.argmin(score)), score.shape)
    return int(dy[iy]), int(dx[ix])


def _shift(a, dy, dx, fill=0):
    """out[y, x] = a[y + dy, x + dx] (out-of-range -> ``fill``)."""
    out = np.full_like(a, fill)
    h, w = a.shape[:2]
    ys, yd = (slice(dy, h), slice(0, h - dy)) if dy >= 0 else (slice(0, h + dy), slice(-dy, h))
    xs, xd = (slice(dx, w), slice(0, w - dx)) if dx >= 0 else (slice(0, w + dx), slice(-dx, w))
    out[yd, xd] = a[ys, xs]
    return out


def _offset_clone(img, hole, valid, iterations):
    """Clone the hole from the best-matching shift, Poisson-corrected.

    Returns (fill, covered) for the crop, or None when no clean source exists.
    """
    hs = max(np.ptp(np.flatnonzero(hole.any(axis=1))), np.ptp(np.flatnonzero(hole.any(axis=0)))) + 1
    ring_w = int(np.clip(hs // 4, 3, 12))
    ring = ndimage.binary_dilation(hole, iterations=ring_w) & valid
    if ring.sum() < 8:
        return None
    target = hole & ndimage.binary_dilation(valid, iterations=2)  # cells that matter
    if not target.any():
        target = hole
    d = _find_offset(img, target, valid, ring)
    if d is None:
        return None
    dy, dx = d
    src = _shift(img, dy, dx)
    src_ok = _shift(valid, dy, dx, fill=False)

    # Poisson correction: smooth border difference, harmonically spread inward
    band = ring & src_ok
    diff = np.where(band[..., None], img - src, 0.0)
    wsum = ndimage.gaussian_filter(band.astype(np.float64), 1.5)
    diff = np.stack(
        [ndimage.gaussian_filter(diff[:, :, ch], 1.5) for ch in range(img.shape[2])], axis=2
    ) / np.maximum(wsum, 1e-9)[..., None]
    corr = _pyramid_fill(diff, band)
    corr = _harmonic_smooth(corr, hole, iterations)
    return src + corr, hole & src_ok


# --------------------------------------------------------------------------
# Public entry point
# --------------------------------------------------------------------------

def _crop(comp: np.ndarray, margin: int):
    rows = np.flatnonzero(comp.any(axis=1))
    cols = np.flatnonzero(comp.any(axis=0))
    h, w = comp.shape
    return (slice(max(0, rows[0] - margin), min(h, rows[-1] + margin + 1)),
            slice(max(0, cols[0] - margin), min(w, cols[-1] + margin + 1)))


def inpaint_image(
    image: np.ndarray,
    mask: np.ndarray,
    smooth_iterations: int = 200,
    texture: bool = True,
    texture_strength: float = 0.5,
    texture_radius: int = 6,
    rng: np.random.Generator | None = None,
    known: np.ndarray | None = None,
    method: str = "auto",
) -> np.ndarray:
    """Fill masked pixels of ``image`` (H, W, 3 float in [0, 1]).

    ``known`` (optional, same shape as ``mask``) marks pixels that hold real
    observed colors -- e.g. grid cells that contain points.  Pixels outside
    ``known`` are treated as unknown, never as black data.

    ``method``: ``"auto"`` (offset clone per component, smooth fallback),
    ``"clone"`` (same as auto) or ``"smooth"``.  ``texture=False`` implies
    ``"smooth"`` without grain.  Known pixels are never modified; the result
    is clipped to [0, 1].
    """
    image = np.asarray(image, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("image must be (H, W, 3)")
    if mask.shape != image.shape[:2]:
        raise ValueError("mask shape must match image")
    if method not in ("auto", "clone", "smooth"):
        raise ValueError(f"unknown method {method!r} (auto|clone|smooth)")
    if not mask.any():
        return image.copy()
    if rng is None:
        rng = np.random.default_rng(0)

    known = ~mask if known is None else (np.asarray(known, dtype=bool) & ~mask)
    use_clone = texture and method != "smooth"
    result = image.copy()

    labels, n = ndimage.label(mask, structure=np.ones((3, 3), dtype=bool))
    slices = ndimage.find_objects(labels)
    for i, sl in enumerate(slices, start=1):
        size = max(sl[0].stop - sl[0].start, sl[1].stop - sl[1].start)
        comp = labels == i
        filled = None
        if use_clone:
            margin = int(np.clip(2 * size, 40, max(40, (1400 - size) // 2)))
            cs = _crop(comp, margin)
            out = _offset_clone(image[cs], comp[cs], known[cs], smooth_iterations)
            if out is not None:
                fill, covered = out
                region = result[cs]
                region[covered] = fill[covered]
                rest = comp[cs] & ~covered
                if rest.any():  # few uncovered cells: smooth-fill them in place
                    k2 = known[cs] | covered
                    sm = _smooth_fill(region, rest, k2, smooth_iterations,
                                      False, 0, 0, rng)
                    region[rest] = sm[rest]
                filled = True
        if filled is None:
            margin = int(np.clip(size, 24, 400))
            cs = _crop(comp, margin)
            sm = _smooth_fill(image[cs], comp[cs], known[cs], smooth_iterations,
                              texture, texture_strength, texture_radius, rng)
            region = result[cs]
            region[comp[cs]] = sm[comp[cs]]
    return np.clip(result, 0.0, 1.0)
