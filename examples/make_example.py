"""Generate the before/after example used in the README.

Builds the GUI's demo cloud (a synthetic brick facade at made-up coordinates
around E 2000 / N 2000 / Z 100 with a hi-vis worker and a red motion smear
painted onto the RGB), masks both ghosts with loose boxes -- the same thing a
lasso in the GUI does -- and writes ``docs/example_before_after.png`` with
three panels: before | smooth fill | clone fill (the default).

Usage::

    python examples/make_example.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from cloud_inpaint.cli import image_to_u8, view_to_u8  # noqa: E402
from cloud_inpaint.demo import DEMO_PIXEL_SIZE, build_demo_cloud  # noqa: E402
from cloud_inpaint.inpaint import inpaint_image  # noqa: E402
from cloud_inpaint.io import cloud_rgb01, load_cloud  # noqa: E402
from cloud_inpaint.projection import render_view  # noqa: E402


def _box_mask(view, xyz, x0, x1, z0, z1):
    """Loose rectangle in world X/Z -> view pixel mask (like a GUI lasso)."""
    sel = (xyz[:, 0] >= x0) & (xyz[:, 0] <= x1) & (xyz[:, 2] >= z0) & (xyz[:, 2] <= z1)
    mask = np.zeros((view.height, view.width), dtype=bool)
    mask[view.rows[sel], view.cols[sel]] = True
    return mask


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        path = build_demo_cloud(Path(tmp) / "demo.laz")
        las = load_cloud(path)
        xyz = np.column_stack([las.x, las.y, las.z])
        view = render_view(xyz, cloud_rgb01(las), pixel_size=DEMO_PIXEL_SIZE)

    mask = (_box_mask(view, xyz, 2000.65, 2001.45, 99.9, 101.9)       # worker
            | _box_mask(view, xyz, 1997.85, 1999.65, 100.15, 100.70))  # smear
    smooth = inpaint_image(view.image, mask, known=view.occupied, method="smooth")
    clone = inpaint_image(view.image, mask, known=view.occupied)

    gap = np.full((view.height, 6, 3), 255, dtype=np.uint8)
    panels = [view_to_u8(view), gap, image_to_u8(smooth, view.occupied), gap,
              image_to_u8(clone, view.occupied)]
    out = REPO / "docs" / "example_before_after.png"
    out.parent.mkdir(exist_ok=True)
    Image.fromarray(np.hstack(panels)).save(out)
    print(f"masked {int(view.masked_points(mask).size)} points -> {out}")


if __name__ == "__main__":
    main()
