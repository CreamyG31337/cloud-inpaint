"""Synthetic demo cloud: textured concrete wall + bright ghost "person".

Made-up local coordinates only (wall centred around E 2000 / N 2000 / Z 100),
safe for public examples and for the GUI's one-click demo.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

__all__ = ["build_demo_cloud"]


def build_demo_cloud(path) -> str:
    """Write a 4 m x 3 m textured wall LAZ with an orange/blue ghost person."""
    import laspy

    from .io import save_cloud

    rng = np.random.default_rng(11)
    xs = np.round(np.arange(1998.0, 2002.0 + 1e-9, 0.02), 3)
    zs = np.round(np.arange(100.0, 103.0 + 1e-9, 0.02), 3)
    X, Z = np.meshgrid(xs, zs)
    x, z = X.ravel(), Z.ravel()
    y = np.full(x.size, 2000.0)

    # textured grey concrete with low-frequency tonal blotches
    nz, nx = len(zs), len(xs)
    grey = 120.0 + rng.normal(0.0, 6.0, (nz, nx))
    blotch = np.kron(rng.normal(0.0, 4.0, (10, 10)),
                     np.ones((nz // 10 + 1, nx // 10 + 1)))[:nz, :nx]
    grey = (grey + blotch).ravel()
    rgb = np.column_stack([grey, grey, grey + 4.0])

    # ghost "person": orange vest body, skin head, blue legs
    body = (((x - 2000.0) / 0.40) ** 2 + ((z - 101.45) / 0.45) ** 2) <= 1.0
    head = ((x - 2000.0) ** 2 + ((z - 102.15) * 2.0) ** 2) <= 0.12 ** 2
    legs = (np.abs(x - 2000.0) <= 0.18) & (z >= 100.55) & (z <= 101.00)
    out = rgb.astype(np.int64)
    out[body] = np.array([255, 140, 0]) + rng.normal(0, 5, (int(body.sum()), 3)).astype(np.int64)
    out[head] = np.array([230, 180, 150])
    out[legs] = np.array([40, 60, 120]) + rng.normal(0, 5, (int(legs.sum()), 3)).astype(np.int64)
    rgb = np.clip(np.rint(out), 0, 255).astype(np.uint16)

    las = laspy.create(point_format=3, file_version="1.4")
    las.header.offsets = [1990.0, 1990.0, 95.0]
    las.header.scales = [0.001, 0.001, 0.001]
    las.x, las.y, las.z = x, y, z
    las.red, las.green, las.blue = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    las.intensity = rng.integers(0, 1000, x.size).astype(np.uint16)
    las.classification = np.zeros(x.size, dtype=np.uint8)
    save_cloud(las, str(path))
    return str(path)
