"""Generate the synthetic before/after example used in the README.

Creates a demo wall cloud (made-up coordinates around N 1000 / E 2000 /
Z 100) with a bright "ghost person" painted onto the RGB, inpaints it with a
hand mask box, and writes ``docs/example_before_after.png``.

Usage::

    python examples/make_example.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from cloud_inpaint.cli import main  # noqa: E402


def build_demo_cloud(path: Path) -> None:
    import laspy
    from cloud_inpaint.io import save_cloud

    rng = np.random.default_rng(11)
    xs = np.round(np.arange(1998.0, 2002.0 + 1e-9, 0.02), 3)
    zs = np.round(np.arange(100.0, 103.0 + 1e-9, 0.02), 3)
    X, Z = np.meshgrid(xs, zs)
    x, z = X.ravel(), Z.ravel()
    y = np.full(x.size, 2000.0)

    # textured grey concrete with low-frequency tonal blotches
    nz, nx = len(zs), len(xs)  # grid rows (z) x cols (x)
    grey = 120.0 + rng.normal(0.0, 6.0, (nz, nx))
    coarse = rng.normal(0.0, 4.0, (10, 10))
    blotch = np.kron(coarse, np.ones((nz // 10 + 1, nx // 10 + 1)))[:nz, :nx]
    grey = (grey + blotch).ravel()
    rgb = np.column_stack([grey, grey, grey + 4.0])
    rgb = np.clip(np.rint(rgb), 0, 255).astype(np.uint16)

    # ghost "person": bright vest body, head, legs
    body = (((x - 2000.0) / 0.40) ** 2 + ((z - 101.45) / 0.45) ** 2) <= 1.0
    head = ((x - 2000.0) ** 2 + ((z - 102.15) * 2.0) ** 2) <= 0.12 ** 2
    legs = (np.abs(x - 2000.0) <= 0.18) & (z >= 100.55) & (z <= 101.00)
    vest = np.array([255, 140, 0], dtype=np.int64)
    skin = np.array([230, 180, 150], dtype=np.int64)
    pants = np.array([40, 60, 120], dtype=np.int64)
    out = rgb.astype(np.int64)
    out[body] = vest + rng.normal(0, 5, (int(body.sum()), 3)).astype(np.int64)
    out[head] = skin
    out[legs] = pants + rng.normal(0, 5, (int(legs.sum()), 3)).astype(np.int64)
    rgb = np.clip(out, 0, 255).astype(np.uint16)

    las = laspy.create(point_format=3, file_version="1.4")
    las.header.offsets = [1990.0, 1990.0, 95.0]
    las.header.scales = [0.001, 0.001, 0.001]
    las.x, las.y, las.z = x, y, z
    las.red, las.green, las.blue = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    las.intensity = rng.integers(0, 1000, x.size).astype(np.uint16)
    las.classification = np.zeros(x.size, dtype=np.uint8)
    save_cloud(las, str(path))


def main_example() -> int:
    docs = REPO / "docs"
    docs.mkdir(exist_ok=True)
    preview = docs / "example_before_after.png"

    with tempfile.TemporaryDirectory() as tmp:
        demo = Path(tmp) / "demo_wall.laz"
        build_demo_cloud(demo)

        # find the ghost center in view pixels, then mask generously around it
        import laspy
        from cloud_inpaint.projection import render_view

        las = laspy.read(str(demo))
        xyz = np.column_stack([np.asarray(las.x), np.asarray(las.y), np.asarray(las.z)])
        view = render_view(xyz, np.zeros((len(xyz), 3)), mode="plane", pixel_size=0.02)
        center = int(np.argmin((xyz[:, 0] - 2000.0) ** 2 + (xyz[:, 2] - 101.5) ** 2))
        r, c = view.rows[center], view.cols[center]
        box = [c - 34, r - 52, c + 34, r + 62]

        rc = main([
            "inpaint", str(demo), str(demo.with_suffix(".out.laz")),
            "--mode", "plane", "--pixel-size", "0.02",
            "--mask-box", *[str(v) for v in box],
            "--preview", str(preview),
        ])
    if rc == 0:
        print(f"wrote {preview}")
    return rc


if __name__ == "__main__":
    raise SystemExit(main_example())
