"""Offset-clone inpainting, the vivid-colour detector and GUI helpers."""

import numpy as np

from cloud_inpaint.detect import auto_detect_mask
from cloud_inpaint.gui import suggest_pixel_size
from cloud_inpaint.inpaint import inpaint_image


def _bricks(h=160, w=240, seed=3):
    """Periodic brick texture in [0, 1] (mortar lines every 8 rows / 22 cols)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    course = yy // 8
    shift = (course % 2) * 11
    mortar = (yy % 8 == 0) | ((xx + shift) % 22 == 0)
    img = np.empty((h, w, 3))
    img[:] = (0.58, 0.29, 0.21)
    img[mortar] = (0.72, 0.70, 0.66)
    img += rng.normal(0, 0.015, (h, w, 1))
    return np.clip(img, 0, 1)


def test_clone_reproduces_periodic_texture():
    truth = _bricks()
    mask = np.zeros(truth.shape[:2], dtype=bool)
    mask[50:110, 90:150] = True
    ghost = truth.copy()
    ghost[mask] = (0.8, 0.9, 0.2)

    clone = inpaint_image(ghost, mask, method="auto")
    smooth = inpaint_image(ghost, mask, method="smooth")
    err_clone = np.abs(clone[mask] - truth[mask]).mean()
    err_smooth = np.abs(smooth[mask] - truth[mask]).mean()
    # the clone lines the mortar up; the smooth fill can only average it out
    assert err_clone < 0.5 * err_smooth, (err_clone, err_smooth)
    assert np.array_equal(clone[~mask], ghost[~mask])


def test_clone_handles_several_components_and_unknown_cells():
    truth = _bricks()
    known = np.ones(truth.shape[:2], dtype=bool)
    known[::17, ::13] = False                       # sparse empty cells
    mask = np.zeros_like(known)
    mask[20:40, 20:50] = True
    mask[100:140, 160:200] = True
    out = inpaint_image(truth, mask, known=known)
    assert np.array_equal(out[~mask], truth[~mask])
    assert np.abs(out[mask] - truth[mask]).mean() < 0.08


def test_huge_hole_falls_back_to_smooth():
    img = np.full((60, 60, 3), 0.3)
    mask = np.zeros((60, 60), dtype=bool)
    mask[2:58, 2:58] = True                         # no source can cover this
    out = inpaint_image(img, mask)
    assert np.abs(out[mask] - 0.3).max() < 0.1


def test_detector_finds_hivis_but_not_white_frame():
    img = _bricks()
    occ = np.ones(img.shape[:2], dtype=bool)
    frame = np.zeros(occ.shape, dtype=bool)
    frame[20:120, 20:26] = True
    frame[20:26, 20:80] = True
    img[frame] = (0.93, 0.93, 0.9)                  # white window frame
    vest = np.zeros(occ.shape, dtype=bool)
    vest[60:120, 150:200] = True
    img[vest] = (0.8, 0.9, 0.18)                    # hi-vis
    found = auto_detect_mask(img, occ)
    assert (found & vest).sum() > 0.9 * vest.sum()
    assert (found & frame).sum() == 0


def test_suggest_pixel_size():
    wall = {"mins": [0, 0, 0], "maxs": [5, 0.01, 3], "point_count": 150_000}
    assert suggest_pixel_size(wall) == 0.01
    big = {"mins": [0, 0, 0], "maxs": [1400, 1400, 30], "point_count": 100_000_000}
    assert suggest_pixel_size(big) == 0.2
