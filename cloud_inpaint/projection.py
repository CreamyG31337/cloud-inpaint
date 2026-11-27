"""Projection of 3D point clouds onto 2D image grids.

Two modes are supported:

* **plane** -- PCA best-fit plane through the points (default) or an explicit
  axis-aligned plane (``xy``, ``xz`` or ``yz``).  Points are mapped to a 2D
  ``(u, v)`` coordinate system in metres; ``u`` grows to the right (columns)
  and ``v`` grows upwards (rows are flipped so ``v`` is up in the image).
* **spherical** -- equirectangular ``(azimuth, elevation)`` grid seen from a
  scanner origin, mimicking the panoramic photo a scanner captures.

Every projected point remembers which grid cell it landed in, so a 2D mask
painted on the rendered view can always be mapped back to exact point
indices.  Empty cells ("no points in this pixel") are tracked separately from
masked cells ("artifact pixel"), so inpainting never confuses the two.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["PlaneProjector", "SphericalProjector", "View", "render_view"]


# --------------------------------------------------------------------------
# Projectors
# --------------------------------------------------------------------------

_AXIS_PLANES = {
    "xy": ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
    "xz": ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    "yz": ((0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
}


class PlaneProjector:
    """Map points onto a best-fit plane (PCA) or an explicit axis plane."""

    mode = "plane"

    def __init__(self, plane: str = "auto"):
        if plane not in ("auto", "pca", "xy", "xz", "yz"):
            raise ValueError(f"unknown plane {plane!r} (auto|pca|xy|xz|yz)")
        self.plane = plane
        self.centroid: np.ndarray | None = None
        self.e1: np.ndarray | None = None
        self.e2: np.ndarray | None = None

    def fit(self, xyz: np.ndarray) -> None:
        self.centroid = xyz.mean(axis=0)
        if self.plane in ("auto", "pca"):
            centered = xyz - self.centroid
            if len(xyz) < 3:
                raise ValueError("plane projection needs at least 3 points")
            _, _, vt = np.linalg.svd(centered, full_matrices=False)
            self.e1, self.e2 = vt[0], vt[1]
        else:
            self.e1, self.e2 = (np.asarray(v, dtype=float) for v in _AXIS_PLANES[self.plane])

    def project(self, xyz: np.ndarray) -> np.ndarray:
        d = xyz - self.centroid
        return np.column_stack([d @ self.e1, d @ self.e2])

    def params(self) -> dict:
        return {
            "mode": self.mode,
            "plane": self.plane,
            "centroid": self.centroid.tolist(),
            "e1": self.e1.tolist(),
            "e2": self.e2.tolist(),
        }


class SphericalProjector:
    """Map points onto an equirectangular (azimuth, elevation) grid.

    ``origin`` is the scanner station.  When it is ``None`` the bounding-box
    center of the cloud is used, which is rarely what you want for real
    scans -- pass ``--origin X Y Z``.
    """

    mode = "spherical"

    def __init__(self, origin: tuple[float, float, float] | None = None):
        self.origin_in = origin
        self.origin: np.ndarray | None = None

    def fit(self, xyz: np.ndarray) -> None:
        if self.origin_in is None:
            self.origin = (xyz.min(axis=0) + xyz.max(axis=0)) / 2.0
        else:
            self.origin = np.asarray(self.origin_in, dtype=float)

    def project(self, xyz: np.ndarray) -> np.ndarray:
        d = xyz - self.origin
        az = np.degrees(np.arctan2(d[:, 1], d[:, 0]))
        radius = np.hypot(d[:, 0], d[:, 1])
        el = np.degrees(np.arctan2(d[:, 2], radius))
        return np.column_stack([az, el])

    def params(self) -> dict:
        return {"mode": self.mode, "origin": self.origin.tolist()}


# --------------------------------------------------------------------------
# View: a projected 2D image plus the point->pixel mapping
# --------------------------------------------------------------------------

@dataclass
class View:
    """A rendered 2D RGB image of the cloud plus the mapping back to points."""

    image: np.ndarray      # (H, W, 3) float64 in [0, 1]; empty cells are 0
    occupied: np.ndarray   # (H, W) bool -- cell contains at least one point
    rows: np.ndarray       # per-point grid row (0 = top of image)
    cols: np.ndarray       # per-point grid column
    u_min: float
    v_min: float
    v_max: float
    pixel_size: float
    params: dict

    @property
    def height(self) -> int:
        return self.image.shape[0]

    @property
    def width(self) -> int:
        return self.image.shape[1]

    def masked_points(self, mask: np.ndarray) -> np.ndarray:
        """Indices of the points whose projected cell is inside ``mask``."""
        if mask.shape != (self.height, self.width):
            raise ValueError(
                f"mask shape {mask.shape} does not match view {(self.height, self.width)}"
            )
        return np.flatnonzero(mask[self.rows, self.cols])

    def mask_from_box(self, u0: int, v0: int, u1: int, v1: int) -> np.ndarray:
        """Boolean mask from a pixel box (U = column, V = row, top-left origin)."""
        u0, u1 = sorted((u0, u1))
        v0, v1 = sorted((v0, v1))
        mask = np.zeros((self.height, self.width), dtype=bool)
        mask[
            max(v0, 0) : min(v1, self.height - 1) + 1,
            max(u0, 0) : min(u1, self.width - 1) + 1,
        ] = True
        return mask

    def sidecar(self) -> dict:
        """JSON-serialisable description of how this view was produced."""
        return {
            **self.params,
            "pixel_size": self.pixel_size,
            "pixel_size_units": (
                "degrees" if self.params.get("mode") == "spherical" else "metres"
            ),
            "image_shape": [self.height, self.width],
            "u_min": self.u_min,
            "v_min": self.v_min,
            "v_max": self.v_max,
        }

    def pixel_to_world(self, col: int, row: int) -> tuple[float, float]:
        """Grid pixel -> projection-plane coordinates (u to the right, v up)."""
        u = self.u_min + (col + 0.5) * self.pixel_size
        v = self.v_max - (row + 0.5) * self.pixel_size
        return u, v


def _accumulate(rows, cols, rgb, height, width):
    """Average RGB per grid cell; track which cells contain points."""
    flat = rows * width + cols
    counts = np.bincount(flat, minlength=height * width).reshape(height, width)
    occupied = counts > 0
    image = np.zeros((height, width, 3), dtype=np.float64)
    safe = np.where(occupied, counts, 1)
    for c in range(3):
        sums = np.bincount(flat, weights=rgb[:, c], minlength=height * width)
        image[:, :, c] = (sums.reshape(height, width) / safe).astype(np.float64)
    return image, occupied


def render_view(
    xyz: np.ndarray,
    rgb: np.ndarray,
    mode: str = "plane",
    plane: str = "auto",
    pixel_size: float = 0.02,
    origin: tuple[float, float, float] | None = None,
    max_pixels: int = 16_000_000,
    auto_coarsen: bool = False,
) -> View:
    """Project ``xyz`` (N,3) with colors ``rgb`` (N,3 in [0,1]) onto a 2D grid.

    ``pixel_size`` is in metres for plane mode and in degrees for spherical
    mode.  ``max_pixels`` caps the grid size: if ``width * height`` would
    exceed it, ``auto_coarsen=True`` grows ``pixel_size`` just enough to fit
    (used for overview rendering of huge clouds), while the default raises a
    ``ValueError`` telling the user to select a smaller region or a coarser
    pixel size.
    """
    xyz = np.asarray(xyz, dtype=np.float64)
    rgb = np.asarray(rgb, dtype=np.float64)
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError("xyz must be (N, 3)")
    if rgb.shape != xyz.shape:
        raise ValueError("rgb must be (N, 3)")
    if len(xyz) == 0:
        raise ValueError("cannot project an empty cloud")
    if pixel_size <= 0:
        raise ValueError("pixel size must be positive")

    if mode == "plane":
        projector = PlaneProjector(plane)
    elif mode == "spherical":
        projector = SphericalProjector(origin)
    else:
        raise ValueError(f"unknown mode {mode!r} (plane|spherical)")

    projector.fit(xyz)
    uv = projector.project(xyz)

    u_min = float(uv[:, 0].min())
    v_min = float(uv[:, 1].min())
    v_max = float(uv[:, 1].max())

    def grid_dims(ps: float) -> tuple[int, int]:
        # Snap before floor: (1998.02 - 1998.0) / 0.02 can evaluate to
        # 0.99999999999 or 1.0000000002 in binary, and a bare floor would
        # systematically collapse or skip grid cells on evenly-spaced scans.
        w = int(np.floor(np.round((float(uv[:, 0].max()) - u_min) / ps, 9))) + 1
        h = int(np.floor(np.round((v_max - v_min) / ps, 9))) + 1
        return max(1, w), max(1, h)

    width, height = grid_dims(pixel_size)
    if width * height > max_pixels:
        if not auto_coarsen:
            raise ValueError(
                f"projected view would be {width}x{height} = {width * height:,} "
                f"pixels, above the {max_pixels:,}-pixel cap. Select a smaller "
                f"region (--bbox) or use a larger --pixel-size."
            )
        # grow the pixel size until the grid fits (exponential, terminates fast)
        for _ in range(100):
            pixel_size *= 1.2
            width, height = grid_dims(pixel_size)
            if width * height <= max_pixels:
                break

    cols = np.clip(
        np.floor(np.round((uv[:, 0] - u_min) / pixel_size, 9)), 0, width - 1
    ).astype(np.int64)
    rows = np.clip(
        np.floor(np.round((v_max - uv[:, 1]) / pixel_size, 9)), 0, height - 1
    ).astype(np.int64)

    image, occupied = _accumulate(rows, cols, rgb, height, width)
    return View(
        image=image,
        occupied=occupied,
        rows=rows,
        cols=cols,
        u_min=u_min,
        v_min=v_min,
        v_max=v_max,
        pixel_size=float(pixel_size),
        params=projector.params(),
    )
