"""Command-line interface: ``cloud-inpaint inpaint`` and ``export-view``.

Strict invariant: only the RGB values of masked points are modified in the
output file.  XYZ, intensity, classification, return numbers, GPS time, and
every unmasked point's RGB stay bit-for-bit identical.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

from .detect import auto_detect_mask
from .inpaint import inpaint_image
from .io import (
    cloud_rgb01,
    inspect_cloud,
    load_cloud,
    load_roi,
    rgb_scale_of,
    save_cloud,
    save_rgb_updates_streaming,
    set_rgb01,
)
from .projection import View, render_view

__all__ = ["main", "build_parser"]

# Empty (pointless) grid cells render as this dark tone so a painted white
# mask stroke can never be confused with background concrete.
EMPTY_COLOR = np.array([24, 24, 28], dtype=np.uint8)


def _add_projection_options(p: argparse.ArgumentParser) -> None:
    p.add_argument("--mode", choices=["plane", "spherical"], default="plane",
                   help="projection: plane (best-fit/axis plane) or spherical "
                        "(equirectangular from a scanner origin) [default: plane]")
    p.add_argument("--plane", choices=["auto", "pca", "xy", "xz", "yz"], default="auto",
                   help="plane orientation for --mode plane [default: auto PCA]")
    p.add_argument("--pixel-size", type=float, default=0.02,
                   help="grid resolution: metres in plane mode, degrees in "
                        "spherical mode [default: 0.02]")
    p.add_argument("--origin", nargs=3, type=float, metavar=("X", "Y", "Z"), default=None,
                   help="scanner station for spherical mode (default: bbox center)")
    p.add_argument("--bbox", nargs=4, type=float,
                   metavar=("XMIN", "YMIN", "XMAX", "YMAX"), default=None,
                   help="restrict to an XY region of a huge cloud (streaming: "
                        "constant RAM on 2 km2 LAZ files)")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="cloud-inpaint",
        description="Remove RGB color ghosts from colorized LAS/LAZ point clouds "
                    "without altering geometry or unmasked points.",
    )
    sub = p.add_subparsers(dest="command", required=True)

    pi = sub.add_parser("inpaint", help="remove masked color artifacts from a cloud")
    pi.add_argument("input", help="input .las or .laz")
    pi.add_argument("output", help="output .las or .laz")
    _add_projection_options(pi)
    pi.add_argument("--mask-image", metavar="MASK.png",
                    help="mask painted over an exported view PNG (white = remove)")
    pi.add_argument("--mask-box", nargs=4, type=int, metavar=("U0", "V0", "U1", "V1"),
                    help="mask rectangle in view pixel coords (U=column, V=row, "
                         "top-left origin), inclusive")
    pi.add_argument("--auto-detect", action="store_true",
                    help="detect obvious color-ghost blobs automatically")
    pi.add_argument("--threshold", type=float, default=None,
                    help="auto-detect sensitivity: how much more saturated than the "
                         "surrounding surface a pixel must be, in 0..255 units; "
                         "lower finds more [default: 46]")
    pi.add_argument("--min-area", type=int, default=30,
                    help="auto-detect minimum blob area in pixels [default: 30]")
    pi.add_argument("--dilate", type=int, default=0,
                    help="extra dilation margin in pixels applied to the final "
                         "mask [default: 0]")
    pi.add_argument("--preview", metavar="BEFORE_AFTER.png",
                    help="write a side-by-side before/after rendering")
    pi.add_argument("--no-texture", action="store_true",
                    help="disable grain matching (fills look smoother/flatter)")

    pe = sub.add_parser("export-view", help="render the projected RGB view for mask painting")
    pe.add_argument("input", help="input .las or .laz")
    pe.add_argument("view", help="output view PNG (a .json sidecar with the "
                                "projection parameters is written next to it)")
    _add_projection_options(pe)

    pa = sub.add_parser(
        "apply-image",
        help="apply an externally edited view PNG back onto the cloud",
        description="Round-trip workflow: export-view -> edit the PNG in "
                    "Photoshop / GIMP / etc. -> apply-image writes only the "
                    "edited pixels' colors back onto the matching 3D points.",
    )
    pa.add_argument("input", help="input .las or .laz")
    pa.add_argument("original_view", help="the PNG originally written by export-view")
    pa.add_argument("edited_view", help="the same PNG after your edits")
    pa.add_argument("output", help="output .las or .laz")
    pa.add_argument("--diff-threshold", type=int, default=3,
                    help="per-channel 8-bit difference that counts as an edit "
                         "[default: 3]")

    pg = sub.add_parser("gui", help="launch the interactive browser GUI")
    pg.add_argument("input", nargs="?", default=None, help="optional input .las/.laz")
    pg.add_argument("--port", type=int, default=8765, help="HTTP port [default: 8765]")
    pg.add_argument("--no-browser", action="store_true",
                    help="do not auto-open the browser")
    return p


# --------------------------------------------------------------------------
# Rendering helpers
# --------------------------------------------------------------------------

def _display_fill(image: np.ndarray, occupied: np.ndarray):
    """Display only: give isolated empty cells (>= 5 of 8 neighbours occupied)
    the mean of their neighbours, so sampling speckle on a slightly rotated
    plane does not pepper the view with dark dots.  Larger gaps stay dark.
    Returns (image, shown) where ``shown`` marks cells that get a colour."""
    k = np.ones((3, 3))
    k[1, 1] = 0
    occ = occupied.astype(np.float64)
    n = ndimage.convolve(occ, k, mode="constant")
    speck = ~occupied & (n >= 5)
    if not speck.any():
        return image, occupied
    out = image.copy()
    for c in range(3):
        s = ndimage.convolve(image[:, :, c] * occ, k, mode="constant")
        out[:, :, c][speck] = s[speck] / n[speck]
    return out, occupied | speck


def view_to_u8(view: View) -> np.ndarray:
    """Float view image -> 8-bit PNG array; empty cells get a dark tone."""
    return image_to_u8(view.image, view.occupied)


def image_to_u8(image: np.ndarray, occupied: np.ndarray) -> np.ndarray:
    """Float image -> 8-bit PNG array (empty cells dark, specks filled)."""
    image, shown = _display_fill(image, occupied)
    img = np.rint(np.clip(image, 0, 1) * 255.0).astype(np.uint8)
    img[~shown] = EMPTY_COLOR
    return img


def save_preview(path: str, before: np.ndarray, after: np.ndarray) -> None:
    """Side-by-side before/after PNG (u8 arrays) with a white divider."""
    h = max(before.shape[0], after.shape[0])
    w = max(before.shape[1], after.shape[1])

    def fit(img: np.ndarray) -> np.ndarray:
        out = np.empty((h, w, 3), dtype=np.uint8)
        out[:] = EMPTY_COLOR
        out[: img.shape[0], : img.shape[1]] = img
        return out

    divider = np.full((h, 4, 3), 255, dtype=np.uint8)
    canvas = np.hstack([fit(before), divider, fit(after)])
    Image.fromarray(canvas).save(str(path))


# --------------------------------------------------------------------------
# Cloud loading (whole-file or streaming ROI) + view rendering
# --------------------------------------------------------------------------

_MAX_WHOLE_FILE_POINTS = 2_000_000  # beyond this, require --bbox for CLI paths


def _xyz_rgb(las):
    xyz = np.column_stack([np.asarray(las.x), np.asarray(las.y), np.asarray(las.z)])
    return xyz, cloud_rgb01(las)


def _load_view_data(path: str, args):
    """Load a cloud (streaming ROI when --bbox given) for view rendering.

    Returns a dict with ``xyz``, ``rgb01``, ``scale``, ``gidx`` (exact global
    indices into the full file, or None when the whole file is loaded) and
    ``las`` (the in-memory LasData, or None for the ROI path).
    """
    bbox = args.bbox
    if bbox is not None:
        gidx, xyz, rgb01, scale = load_roi(str(path), bbox_xy=bbox)
        if len(xyz) == 0:
            raise SystemExit(f"error: --bbox {list(bbox)} contains no points")
        return {"gidx": gidx, "xyz": xyz, "rgb01": rgb01, "scale": scale, "las": None}

    meta = inspect_cloud(str(path))
    if meta["point_count"] > _MAX_WHOLE_FILE_POINTS:
        raise SystemExit(
            f"error: {path} has {meta['point_count']:,} points; loading it whole "
            f"would exhaust RAM. Add --bbox XMIN YMIN XMAX YMAX to work on a "
            f"region, or use `cloud-inpaint gui` (overview + ROI zoom)."
        )
    las = load_cloud(str(path))
    xyz, rgb01 = _xyz_rgb(las)
    return {
        "gidx": None, "xyz": xyz, "rgb01": rgb01,
        "scale": rgb_scale_of(las), "las": las,
    }


def _render_view(data: dict, args, auto_coarsen: bool = False):
    """Project the loaded data into a 2D view using CLI arguments."""
    origin = tuple(args.origin) if args.origin else None
    return render_view(
        data["xyz"], data["rgb01"], mode=args.mode, plane=args.plane,
        pixel_size=args.pixel_size, origin=origin, auto_coarsen=auto_coarsen,
    )


def _write_output(data: dict, args, masked_idx: np.ndarray, new_rgb01: np.ndarray) -> None:
    """Write the inpainted cloud: streaming for ROI, in-place for whole-file."""
    if data["las"] is None:
        save_rgb_updates_streaming(
            args.input, args.output, data["gidx"][masked_idx], new_rgb01,
            rgb_scale=data["scale"],
        )
    else:
        set_rgb01(data["las"], masked_idx, new_rgb01)
        save_cloud(data["las"], args.output)

# --------------------------------------------------------------------------
# Mask assembly
# --------------------------------------------------------------------------

def build_mask(view: View, args: argparse.Namespace) -> np.ndarray:
    mask = np.zeros((view.height, view.width), dtype=bool)
    sources = []

    if args.mask_box:
        u0, v0, u1, v1 = args.mask_box
        box = view.mask_from_box(u0, v0, u1, v1)
        mask |= box
        sources.append(f"--mask-box {args.mask_box}")

    if args.mask_image:
        img = np.asarray(Image.open(args.mask_image).convert("RGB"))
        if img.shape[:2] != (view.height, view.width):
            raise SystemExit(
                f"error: mask image is {img.shape[1]}x{img.shape[0]} but the "
                f"projected view is {view.width}x{view.height}; re-export the "
                f"view with matching --pixel-size/--origin or paint on the "
                f"exported view itself"
            )
        painted = (img >= 245).all(axis=2)  # white = remove
        mask |= painted
        sources.append(f"--mask-image {args.mask_image}")

    if args.auto_detect:
        threshold = None if args.threshold is None else args.threshold / 255.0
        detected = auto_detect_mask(
            view.image, view.occupied, threshold=threshold, min_area=args.min_area
        )
        mask |= detected
        sources.append("--auto-detect")

    if not sources:
        raise SystemExit(
            "error: no mask given -- use --mask-box, --mask-image or --auto-detect"
        )

    if args.dilate > 0:
        mask = ndimage.binary_dilation(mask, iterations=args.dilate)
    return mask


# --------------------------------------------------------------------------
# Commands
# --------------------------------------------------------------------------

def cmd_inpaint(args: argparse.Namespace) -> int:
    data = _load_view_data(args.input, args)
    before_view = _render_view(data, args)
    mask = build_mask(before_view, args)

    total = data["xyz"].shape[0]
    masked_idx = before_view.masked_points(mask)
    if masked_idx.size == 0:
        print(
            f"warning: the mask covers no points ({int(mask.sum())} masked pixels, "
            f"all empty); writing an unchanged copy",
            file=sys.stderr,
        )
        _write_output(data, args, masked_idx[:0], np.zeros((0, 3)))
        return 0

    filled = inpaint_image(
        before_view.image, mask,
        texture=not args.no_texture,
        rng=np.random.default_rng(0),
        known=before_view.occupied,
    )
    new_rgb01 = filled[before_view.rows[masked_idx], before_view.cols[masked_idx]]
    _write_output(data, args, masked_idx, new_rgb01)

    if args.preview:
        save_preview(args.preview, view_to_u8(before_view), image_to_u8(filled, before_view.occupied))

    print(
        f"inpainted {masked_idx.size}/{total} points "
        f"({100.0 * masked_idx.size / total:.1f}%) -> {args.output}"
    )
    return 0


def cmd_export_view(args: argparse.Namespace) -> int:
    data = _load_view_data(args.input, args)
    view = _render_view(data, args)
    Image.fromarray(view_to_u8(view)).save(str(args.view))

    sidecar = dict(view.sidecar())
    sidecar["bbox_xy"] = list(args.bbox) if args.bbox is not None else None
    sidecar_path = Path(str(args.view)).with_suffix(".json")
    sidecar_path.write_text(json.dumps(sidecar, indent=2), encoding="utf-8")
    print(f"view {view.width}x{view.height} -> {args.view} (params in {sidecar_path})")
    return 0


def cmd_apply_image(args: argparse.Namespace) -> int:
    """Apply pixels the user edited in an external tool back onto the cloud."""
    original = np.asarray(Image.open(args.original_view).convert("RGB"))
    edited = np.asarray(Image.open(args.edited_view).convert("RGB"))
    if original.shape != edited.shape:
        raise SystemExit(
            f"error: {args.edited_view} is {edited.shape[1]}x{edited.shape[0]} but "
            f"{args.original_view} is {original.shape[1]}x{original.shape[0]}; "
            f"the edited PNG must keep the view's dimensions"
        )

    sidecar_path = Path(str(args.original_view)).with_suffix(".json")
    if not sidecar_path.exists():
        raise SystemExit(
            f"error: projection sidecar {sidecar_path} is missing; it is written "
            f"by export-view next to the view PNG"
        )
    sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))

    proj_args = argparse.Namespace(
        mode=sidecar.get("mode", "plane"),
        plane=sidecar.get("plane", "auto"),
        pixel_size=sidecar.get("pixel_size", 0.02),
        origin=sidecar.get("origin"),
        bbox=sidecar.get("bbox_xy"),
    )
    if proj_args.bbox is None:
        meta = inspect_cloud(args.input)
        if meta["point_count"] > _MAX_WHOLE_FILE_POINTS:
            raise SystemExit(
                f"error: {args.input} has {meta['point_count']:,} points and the "
                f"view has no bbox_xy; re-export with --bbox so apply-image can "
                f"stream the region instead of loading the whole file"
            )

    data = _load_view_data(args.input, proj_args)
    view = _render_view(data, proj_args)
    if [view.height, view.width] != list(original.shape[:2]):
        raise SystemExit(
            f"error: the projection of {args.input} with the sidecar parameters "
            f"is {view.width}x{view.height}, but the view PNG is "
            f"{original.shape[1]}x{original.shape[0]}; the cloud or parameters "
            f"changed since export-view"
        )

    diff = np.abs(edited.astype(np.int16) - original.astype(np.int16)).max(axis=2)
    edited_px = diff > max(0, args.diff_threshold)
    masked_idx = view.masked_points(edited_px)
    if masked_idx.size == 0:
        print("no edited pixels matched any points; writing an unchanged copy")

    new_rgb01 = edited[view.rows[masked_idx], view.cols[masked_idx]].astype(np.float64) / 255.0
    _write_output(data, args, masked_idx, new_rgb01)
    print(
        f"applied {int(edited_px.sum())} edited pixels -> {masked_idx.size} "
        f"points -> {args.output}"
    )
    return 0


def cmd_gui(args: argparse.Namespace) -> int:
    from .gui import run_server

    run_server(
        input_path=args.input, port=args.port, open_browser=not args.no_browser
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "inpaint":
        return cmd_inpaint(args)
    if args.command == "export-view":
        return cmd_export_view(args)
    if args.command == "apply-image":
        return cmd_apply_image(args)
    if args.command == "gui":
        return cmd_gui(args)
    parser.error(f"unknown command {args.command!r}")
    return 2
