"""Synthetic demo cloud: a brick facade with two colour ghosts painted on.

What a real terrestrial scan of a building looks like when people moved
through the photo phase: the geometry is a clean wall, but the RGB carries

* a **worker in hi-vis** (vest, reflective stripes, hard hat), semi-transparent
  as if they walked through during the exposure, and
* a **red motion smear** low on the wall from something passing by.

Brick is a deliberately hard surface for inpainting: a blurry fill would be
obvious across the mortar lines.  Made-up local coordinates only (facade
along E 1997.5..2002.5 at N 2000, Z 100..103), safe for public examples.
"""

from __future__ import annotations

import numpy as np

__all__ = ["build_demo_cloud", "DEMO_PIXEL_SIZE"]

DEMO_PIXEL_SIZE = 0.01   # point spacing of the demo, metres

BRICK_W, BRICK_H, MORTAR = 0.215, 0.065, 0.01


def _facade_rgb(u, z, rng):
    """Brick-and-mortar colours with a window, for wall coordinates (u, z)."""
    course = np.floor(z / (BRICK_H + MORTAR)).astype(np.int64)
    shift = (course % 2) * (BRICK_W + MORTAR) / 2.0
    col = np.floor((u + shift) / (BRICK_W + MORTAR)).astype(np.int64)
    in_u = ((u + shift) % (BRICK_W + MORTAR)) < BRICK_W
    in_z = (z % (BRICK_H + MORTAR)) < BRICK_H
    brick = in_u & in_z

    # per-brick base colour (stable random per brick id)
    bid = (course * 7919 + col * 104729) % 100_003
    brng = np.random.default_rng(5)
    table = brng.normal(0.0, 1.0, (100_003, 3))
    base = np.array([150.0, 72.0, 52.0])
    tone = table[bid]
    brick_rgb = (base + tone[:, :1] * np.array([16.0, 9.0, 7.0])
                 + tone[:, 1:2] * np.array([6.0, -3.0, -4.0]))
    brick_rgb = brick_rgb + rng.normal(0.0, 6.0, (u.size, 1)) * np.array([1.0, 0.8, 0.7])
    mortar_rgb = np.array([186.0, 180.0, 168.0]) + rng.normal(0.0, 5.0, (u.size, 1))
    rgb = np.where(brick[:, None], brick_rgb, mortar_rgb)

    # window: white frame + dark glass with a soft sky reflection
    wu0, wu1, wz0, wz1, fr = 0.55, 1.85, 0.95, 2.35, 0.06
    win = (u >= wu0) & (u <= wu1) & (z >= wz0) & (z <= wz1)
    glass = (u >= wu0 + fr) & (u <= wu1 - fr) & (z >= wz0 + fr) & (z <= wz1 - fr)
    mullion = glass & (np.abs(u - (wu0 + wu1) / 2) < fr / 2)
    rgb[win] = np.array([232.0, 232.0, 226.0]) + rng.normal(0, 3, (int(win.sum()), 1))
    g = glass & ~mullion
    refl = np.clip((z[g] - wz0) / (wz1 - wz0), 0, 1)[:, None]
    rgb[g] = (np.array([38.0, 48.0, 62.0]) * (1 - refl) + np.array([110.0, 130.0, 150.0]) * refl
              + rng.normal(0, 3, (int(g.sum()), 1)))
    sill = (u >= wu0 - 0.05) & (u <= wu1 + 0.05) & (z >= wz0 - 0.07) & (z < wz0)
    rgb[sill] = np.array([170.0, 168.0, 160.0]) + rng.normal(0, 4, (int(sill.sum()), 1))

    # gentle lighting falloff across the facade (tests tone matching)
    light = 1.06 - 0.10 * (u / u.max()) - 0.05 * (1 - z / z.max())
    return rgb * light[:, None]


def _blend(rgb, sel, color, alpha, rng, noise=6.0):
    c = np.asarray(color, dtype=np.float64) + rng.normal(0, noise, (int(sel.sum()), 3))
    rgb[sel] = rgb[sel] * (1 - alpha) + c * alpha


def _paint_worker(rgb, u, z, rng, cu=3.55):
    """Hi-vis worker silhouette, ~1.8 m tall, standing at the wall foot."""
    a = 0.82
    legs = (np.abs(np.abs(u - cu) - 0.11) <= 0.085) & (z >= 0.0) & (z <= 0.85)
    torso = (((u - cu) / 0.27) ** 2 + ((z - 1.15) / 0.36) ** 2) <= 1.0
    arms = ((np.abs(u - cu) >= 0.22) & (np.abs(u - cu) <= 0.33)
            & (z >= 0.72) & (z <= 1.38))
    neck = (np.abs(u - cu) <= 0.05) & (z > 1.45) & (z <= 1.55)
    head = (((u - cu) / 0.10) ** 2 + ((z - 1.64) / 0.12) ** 2) <= 1.0
    hat = (((u - cu) / 0.13) ** 2 + ((z - 1.73) / 0.07) ** 2) <= 1.0
    hat &= z >= 1.70
    stripe = (torso | arms) & ((np.abs(z - 1.02) < 0.025) | (np.abs(z - 1.22) < 0.025))

    _blend(rgb, legs, (35, 40, 70), a, rng)
    _blend(rgb, arms, (205, 230, 45), a, rng)
    _blend(rgb, torso, (205, 230, 45), a, rng)
    _blend(rgb, stripe, (225, 225, 230), a, rng, 4)
    _blend(rgb, neck | head, (215, 165, 135), a, rng, 4)
    _blend(rgb, hat, (250, 120, 20), a, rng, 4)


def _paint_smear(rgb, u, z, rng):
    """Horizontal red motion streak from something passing close to the scanner."""
    core = (((u - 1.25) / 0.85) ** 2 + ((z - 0.42) / 0.20) ** 2)
    sel = core <= 1.0
    alpha = np.clip(0.75 * (1.0 - core[sel]) ** 0.6, 0, 0.75)
    c = np.array([200.0, 30.0, 35.0]) + rng.normal(0, 8, (int(sel.sum()), 3))
    rgb[sel] = rgb[sel] * (1 - alpha[:, None]) + c * alpha[:, None]


def build_demo_cloud(path) -> str:
    """Write the 5 m x 3 m brick facade demo LAZ (~150k points) to ``path``."""
    import laspy

    from .io import save_cloud

    rng = np.random.default_rng(11)
    s = DEMO_PIXEL_SIZE
    us = np.round(np.arange(0.0, 5.0 + 1e-9, s), 3)
    zs = np.round(np.arange(0.0, 3.0 + 1e-9, s), 3)
    U, Z = np.meshgrid(us, zs)
    u, z = U.ravel(), Z.ravel()

    rgb = _facade_rgb(u, z, rng)
    _paint_worker(rgb, u, z, rng)
    _paint_smear(rgb, u, z, rng)
    rgb = np.clip(np.rint(rgb), 0, 255).astype(np.uint16)

    x = 1997.5 + u
    y = 2000.0 + rng.normal(0.0, 0.002, u.size)   # scanner range noise
    zz = 100.0 + z

    las = laspy.create(point_format=3, file_version="1.4")
    las.header.offsets = [1990.0, 1990.0, 95.0]
    las.header.scales = [0.001, 0.001, 0.001]
    las.x, las.y, las.z = x, y, zz
    las.red, las.green, las.blue = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    las.intensity = rng.integers(0, 1000, x.size).astype(np.uint16)
    las.classification = np.zeros(x.size, dtype=np.uint8)
    save_cloud(las, str(path))
    return str(path)
