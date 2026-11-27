"""Reading and writing LAS/LAZ clouds with RGB, preserving every attribute.

The strict invariant of this package is that only ``red``/``green``/``blue``
of masked points may change.  Writing goes through the *same header* that
was read in, and laspy re-encodes from the original point record array, so
XYZ, intensity, classification, return numbers and GPS time round-trip
bit-for-bit.

The streaming helpers (``inspect_cloud``, ``load_overview``, ``load_roi``,
``save_rgb_updates_streaming``) keep RAM constant regardless of file size,
so a 2 km² / 100M+ point LAZ can be inspected, region-selected and written
without ever loading it whole.
"""

from __future__ import annotations

import numpy as np
import laspy

__all__ = [
    "load_cloud",
    "save_cloud",
    "rgb_scale_of",
    "cloud_rgb01",
    "set_rgb01",
    "inspect_cloud",
    "load_overview",
    "load_roi",
    "save_rgb_updates_streaming",
]


def load_cloud(path: str) -> laspy.LasData:
    """Read a .las/.laz file (lazrs backend handles compression)."""
    las = laspy.read(path)
    if "red" not in las.point_format.dimension_names:
        raise ValueError(f"{path}: point format {las.point_format.id} has no RGB")
    if len(las.points) == 0:
        raise ValueError(f"{path}: cloud contains no points")
    return las


def save_cloud(las: laspy.LasData, path: str) -> None:
    """Write the cloud; a ``.laz`` extension selects LAZ compression."""
    path = str(path)
    if path.lower().endswith(".laz"):
        with laspy.open(path, mode="w", header=las.header, do_compress=True) as writer:
            writer.write_points(las.points)
    else:
        las.write(path)


def rgb_scale_of(las: laspy.LasData) -> int:
    """LAS stores RGB as 16-bit but many files only use the 0..255 range.

    Heuristic: if any channel exceeds 255 the file uses the full 16-bit
    range (scale 65535), otherwise treat it as an 8-bit-range file (scale
    255).  Unmasked values always round-trip exactly either way.
    """
    return 65535 if max(int(las.red.max()), int(las.green.max()), int(las.blue.max())) > 255 else 255


def cloud_rgb01(las: laspy.LasData) -> np.ndarray:
    """RGB as float (N, 3) in [0, 1]."""
    scale = rgb_scale_of(las)
    rgb = np.column_stack(
        [np.asarray(las.red, dtype=np.float64),
         np.asarray(las.green, dtype=np.float64),
         np.asarray(las.blue, dtype=np.float64)]
    )
    return rgb / scale


def set_rgb01(las: laspy.LasData, indices: np.ndarray, rgb01: np.ndarray) -> None:
    """Write float [0, 1] colors back into the LAS integer fields."""
    scale = rgb_scale_of(las)
    values = np.clip(np.rint(rgb01 * scale), 0, scale).astype(np.uint16)
    indices = np.asarray(indices)
    las.red[indices] = values[:, 0]
    las.green[indices] = values[:, 1]
    las.blue[indices] = values[:, 2]


# --------------------------------------------------------------------------
# Streaming helpers for huge clouds (constant RAM, chunked I/O)
# --------------------------------------------------------------------------

_CHUNK = 1_000_000


def inspect_cloud(path: str) -> dict:
    """Read only the header of a LAS/LAZ file (fast, no point decoding).

    Returns ``point_count``, ``mins``, ``maxs`` (scaled XYZ), ``has_rgb``
    and ``point_format_id``.
    """
    with laspy.open(str(path)) as reader:
        h = reader.header
        fmt = h.point_format
        return {
            "path": str(path),
            "point_count": int(h.point_count),
            "mins": [float(v) for v in h.mins],
            "maxs": [float(v) for v in h.maxs],
            "has_rgb": "red" in fmt.dimension_names,
            "point_format_id": int(fmt.id),
        }


def _scale_from_sample(red, green, blue) -> int:
    m = max(int(red.max(initial=0)), int(green.max(initial=0)), int(blue.max(initial=0)))
    return 65535 if m > 255 else 255


def load_overview(path: str, max_points: int = 1_500_000):
    """Stream a uniform-stride subsample of a (possibly huge) cloud.

    Returns ``(xyz, rgb01, rgb_scale, meta)`` where ``meta`` is the
    ``inspect_cloud`` dict.  RAM stays proportional to ``max_points``, not to
    the file size.
    """
    meta = inspect_cloud(path)
    total = meta["point_count"]
    if total == 0:
        raise ValueError(f"{path}: cloud contains no points")
    stride = max(1, -(-total // max(1, max_points)))  # ceil division

    xyz_parts, rgb_parts = [], []
    offset = 0
    with laspy.open(str(path)) as reader:
        for chunk in reader.chunk_iterator(_CHUNK):
            take = np.arange(offset % stride, len(chunk), stride, dtype=np.int64)
            if take.size:
                xyz_parts.append(np.column_stack([
                    np.asarray(chunk["x"])[take],
                    np.asarray(chunk["y"])[take],
                    np.asarray(chunk["z"])[take],
                ]))
                rgb_parts.append(np.column_stack([
                    np.asarray(chunk["red"])[take],
                    np.asarray(chunk["green"])[take],
                    np.asarray(chunk["blue"])[take],
                ]))
            offset += len(chunk)

    rgb = np.concatenate(rgb_parts) if rgb_parts else np.zeros((0, 3), np.uint16)
    scale = _scale_from_sample(rgb[:, 0], rgb[:, 1], rgb[:, 2])
    xyz = np.concatenate(xyz_parts) if xyz_parts else np.zeros((0, 3))
    meta["overview_points"] = int(len(xyz))
    meta["stride"] = stride
    return xyz, rgb / scale, scale, meta


def load_roi(
    path: str,
    bbox_xy=None,
    bbox_xyz=None,
    max_points: int | None = None,
):
    """Stream only the points inside a bounding box.

    ``bbox_xy`` is ``(xmin, ymin, xmax, ymax)``; ``bbox_xyz`` adds a Z range.
    Returns ``(global_indices, xyz, rgb01, rgb_scale)`` where
    ``global_indices`` are the exact 64-bit indices of the kept points in the
    *full* file, so later writes can target them precisely.

    ``max_points`` (optional) uniform-stride subsamples the ROI while still
    keeping exact global indices -- use it for previews only, never for
    inpainting (it would skip points).
    """
    meta = inspect_cloud(path)
    if not meta["has_rgb"]:
        raise ValueError(f"{path}: point format {meta['point_format_id']} has no RGB")

    if bbox_xy is not None:
        xmin, ymin, xmax, ymax = (float(v) for v in bbox_xy)
        zmin = -np.inf
        zmax = np.inf
    elif bbox_xyz is not None:
        xmin, ymin, zmin, xmax, ymax, zmax = (float(v) for v in bbox_xyz)
    else:
        raise ValueError("load_roi needs bbox_xy or bbox_xyz")

    stride = 1
    if max_points is not None:
        # rough guess: assume bbox holds a proportional share of the points
        full = np.asarray(meta["maxs"]) - np.asarray(meta["mins"])
        if bbox_xy is not None:
            frac = ((xmax - xmin) * (ymax - ymin)) / max(full[0] * full[1], 1e-9)
        else:
            frac = np.prod(
                [xmax - xmin, ymax - ymin, zmax - zmin] / np.maximum(full, 1e-9)
            )
        est = max(1, int(meta["point_count"] * min(1.0, frac)))
        stride = max(1, -(-est // max(1, max_points)))

    idx_parts, xyz_parts, rgb_parts = [], [], []
    offset = 0
    with laspy.open(str(path)) as reader:
        for chunk in reader.chunk_iterator(_CHUNK):
            xs = np.asarray(chunk["x"])
            ys = np.asarray(chunk["y"])
            zs = np.asarray(chunk["z"])
            keep = (
                (xs >= xmin) & (xs <= xmax) & (ys >= ymin) & (ys <= ymax)
                & (zs >= zmin) & (zs <= zmax)
            )
            if stride > 1:
                local = np.flatnonzero(keep)
                local = local[(offset + local) % stride == 0]
                keep = np.zeros(len(chunk), dtype=bool)
                keep[local] = True
            if keep.any():
                idx_parts.append(np.flatnonzero(keep) + offset)
                xyz_parts.append(np.column_stack([xs[keep], ys[keep], zs[keep]]))
                rgb_parts.append(np.column_stack([
                    np.asarray(chunk["red"])[keep],
                    np.asarray(chunk["green"])[keep],
                    np.asarray(chunk["blue"])[keep],
                ]))
            offset += len(chunk)

    rgb = np.concatenate(rgb_parts) if rgb_parts else np.zeros((0, 3), np.uint16)
    scale = _scale_from_sample(rgb[:, 0], rgb[:, 1], rgb[:, 2])
    xyz = np.concatenate(xyz_parts) if xyz_parts else np.zeros((0, 3))
    gidx = (
        np.concatenate(idx_parts).astype(np.int64)
        if idx_parts
        else np.zeros(0, dtype=np.int64)
    )
    return gidx, xyz, rgb / scale, scale


def save_rgb_updates_streaming(
    in_path: str,
    out_path: str,
    global_indices: np.ndarray,
    new_rgb01: np.ndarray,
    rgb_scale: int | None = None,
    chunk_size: int = _CHUNK,
) -> int:
    """Stream ``in_path`` to ``out_path``, updating RGB at ``global_indices``.

    Only the red/green/blue of the listed points change; every other point
    record passes through bit-for-bit.  RAM stays constant regardless of
    file size (chunks of ``chunk_size`` points).

    ``rgb_scale`` (255 or 65535) should come from the ``load_roi`` /
    ``load_overview`` call that produced the indices.  When omitted, the
    first chunk is probed to guess it.

    Returns the number of points updated.
    """
    in_path, out_path = str(in_path), str(out_path)
    gidx = np.asarray(global_indices, dtype=np.int64)
    new_rgb01 = np.asarray(new_rgb01, dtype=np.float64)
    if gidx.ndim != 1 or new_rgb01.shape != (len(gidx), 3):
        raise ValueError("global_indices must be 1-D and new_rgb01 (N, 3)")
    if len(gidx) and (gidx.min() < 0 or gidx.max() < 0):
        raise ValueError("global indices must be non-negative")

    order = np.argsort(gidx, kind="stable")
    gidx = gidx[order]
    new_rgb01 = new_rgb01[order]
    if len(gidx) and np.any(np.diff(gidx) == 0):
        # keep the last occurrence per index
        _, last = np.unique(gidx, return_index=True)
        gidx, new_rgb01 = gidx[last], new_rgb01[last]

    if rgb_scale is None:
        with laspy.open(in_path) as probe:
            for chunk in probe.chunk_iterator(chunk_size):
                rgb_scale = _scale_from_sample(
                    np.asarray(chunk["red"]),
                    np.asarray(chunk["green"]),
                    np.asarray(chunk["blue"]),
                )
                break
        rgb_scale = rgb_scale or 65535

    values = np.clip(np.rint(new_rgb01 * rgb_scale), 0, rgb_scale).astype(np.uint16)

    compress = out_path.lower().endswith(".laz")
    offset = 0
    next_i = 0  # cursor into gidx/values (sorted)
    with laspy.open(in_path) as reader, laspy.open(
        out_path, mode="w", header=reader.header, do_compress=compress
    ) as writer:
        for chunk in reader.chunk_iterator(chunk_size):
            n = len(chunk)
            if next_i < len(gidx):
                stop = int(np.searchsorted(gidx, offset + n, side="left"))
                if stop > next_i:
                    local = gidx[next_i:stop] - offset
                    red = np.asarray(chunk["red"])
                    green = np.asarray(chunk["green"])
                    blue = np.asarray(chunk["blue"])
                    red[local] = values[next_i:stop, 0]
                    green[local] = values[next_i:stop, 1]
                    blue[local] = values[next_i:stop, 2]
                    next_i = stop
            writer.write_points(chunk)
            offset += n
    return int(len(gidx))
