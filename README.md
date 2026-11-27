# cloud-inpaint

Remove RGB "color ghosts" from colorized LAS/LAZ point clouds — **without
touching geometry or any unmasked point**.

When a terrestrial laser scanner captures its panoramic photos, a person or
vehicle can walk through during the photo phase but be absent during the
LiDAR phase. The result is a geometrically clean point cloud whose projected
RGB values have a ghost painted onto it — a face or high-vis vest smeared
across a concrete wall, a truck flattened into the ground. `cloud-inpaint`
projects the cloud to a 2D view, inpaints the masked region of the image,
and writes the repaired colors back to the exact masked points.

**Strict invariant:** only the RGB values of masked points change. XYZ,
intensity, classification, return numbers, GPS time and every unmasked
point's RGB stay **bit-for-bit identical** in the output file.

![before and after inpainting a ghost person from a synthetic wall](docs/example_before_after.png)

*Synthetic demo wall (made-up coordinates around N 1000 / E 2000 / Z 100)
with a bright "ghost person" painted onto the RGB; right half is after
`cloud-inpaint inpaint` with `--mask-box`.*

## Installation

```bash
pip install .        # from this repository
```

Runtime dependencies: `numpy`, `scipy`, `laspy[lazrs]`, `pillow`.

## Quick start

```bash
# 1. Render the projected view of the cloud to paint a mask over
python -m cloud_inpaint export-view scan.laz view.png --mode plane --pixel-size 0.02
#    -> writes view.png (plus view.json with the projection parameters)

# 2. Open view.png in any image editor, paint WHITE over the ghost, save as mask.png

# 3. Inpaint and write a new LAZ
python -m cloud_inpaint inpaint scan.laz cleaned.laz \
    --mode plane --pixel-size 0.02 --mask-image mask.png --preview before_after.png
```

A `cloud-inpaint` console script is installed alongside the module form.

## Projection modes

### `plane` (default)

Fits a plane through the points and renders it head-on.

- `--plane auto` (default) uses a **PCA best-fit plane** — works for any
  orientation, no need to tell it which way the wall faces.
- `--plane xy | xz | yz` forces an axis-aligned plane instead.
- `--pixel-size` is the grid resolution in **metres** (default `0.02`).

### `spherical`

Renders an **equirectangular (azimuth, elevation) panorama** from the
scanner station, mirroring the photo the scanner actually took:

```bash
python -m cloud_inpaint inpaint scan.laz cleaned.laz \
    --mode spherical --origin 2000.0 1994.0 101.5 --pixel-size 0.1 \
    --mask-image mask.png
```

- `--origin X Y Z` is the scanner station. If omitted, the cloud's
  bounding-box center is used — for real scans, pass the station.
- `--pixel-size` is the angular resolution in **degrees**.

Empty grid cells are tracked separately from masked cells: a pixel with no
points in it is never treated as black "data" by the inpainter, and it is
rendered as a dark tone in exported views so it can't be confused with
background surface.

## Masking workflows

Masks are defined on the projected view. Multiple sources can be combined
(any pixel covered by any source is removed):

| Flag | Meaning |
|---|---|
| `--mask-image MASK.png` | White = remove. Paint over the exported `view.png` in any editor (same dimensions). |
| `--mask-box U0 V0 U1 V1` | Rectangle in view pixel coordinates (U = column, V = row, top-left origin, inclusive). |
| `--auto-detect` | Automatically find obvious color-ghost blobs (see below). |

### Automatic detection

```bash
python -m cloud_inpaint inpaint scan.laz cleaned.laz --auto-detect \
    --threshold 60 --dilate 3 --min-area 50
```

`--auto-detect` scores every occupied pixel by its color deviation from both
the local median and the global background, thresholds robustly (median +
6 MAD-scaled sigma, or `--threshold` in 0–255 units for manual control),
applies morphological opening/closing, drops connected components smaller
than `--min-area` pixels, and returns the blobs as the mask. It is meant for
*obvious* ghosts — a bright vest on grey concrete. Subtle artifacts are
better handled by painting a mask by hand.

`--dilate N` grows the final mask by N pixels as a safety margin; always use
a couple of pixels with `--auto-detect` so blob edges are fully covered.

## What the inpainter does

1. **Multi-scale pyramid fill** — pull-push interpolation across an image
   pyramid seeds even large holes with plausible colors.
2. **Harmonic relaxation** — iterative Laplace smoothing restricted to the
   masked region relaxes the fill towards a smooth membrane interpolation of
   the known border, so ghost silhouettes leave no shading gradients.
3. **Grain matching** (on by default, `--no-texture` to disable) — the
   high-frequency texture statistics of the unmasked ring are measured and
   re-injected, so painted-over concrete or rock doesn't look flat and
   plastic. The grain is seeded deterministically for reproducible runs.

Both 8-bit-range and full 16-bit LAS colors are supported: colors are
normalized to [0, 1] for the fill and written back with the correct integer
scaling (a file is treated as full 16-bit range when any channel exceeds
255).

## Huge clouds: 2 km² / 100M+ point LAZ files

Every read and write path can stream in constant RAM, so a 2 km² scan never
has to be loaded whole:

- `inspect_cloud(path)` reads only the header — point count, bounds, format —
  in well under a millisecond.
- `load_overview(path, max_points)` streams a uniform-stride subsample, so
  even a 100M-point LAZ yields a <=1.5M-point overview to browse.
- `load_roi(path, bbox_xy)` streams only the points inside a bounding box and
  returns their **exact 64-bit global indices**.
- `save_rgb_updates_streaming(in, out, global_indices, new_rgb01)` streams the
  file through in chunks, rewriting **only** the listed points' RGB — every
  untouched point in a 100M-point LAZ round-trips bit-for-bit.

In the CLI, add `--bbox XMIN YMIN XMAX YMAX` to `inpaint` or `export-view` to
work on a 20 m × 20 m patch inside a 2 km² file:

```bash
python -m cloud_inpaint inpaint huge.laz cleaned.laz \
    --bbox 1990 1990 2010 2010 --mode plane --pixel-size 0.02 \
    --auto-detect --dilate 3
```

Files above ~2M points *require* `--bbox` on the CLI (the whole-file path
refuses rather than exhausting RAM); the GUI handles them automatically via
overview + ROI zoom. Views are capped at 16M pixels (4M in the GUI) — the CLI
tells you to pick a smaller region or coarser pixel size, while overviews
auto-coarsen instead.

## Photoshop round-trip: `apply-image`

Fix the projected view in any external editor — Photoshop, GIMP, Windows
Photos' Generative Erase — and write exactly your edits back onto the 3D
points:

```bash
# 1. export the view (writes view.png + view.json sidecar)
python -m cloud_inpaint export-view scan.laz view.png --pixel-size 0.02

# 2. edit view.png however you like, save as view_edited.png

# 3. only the pixels you changed are projected back onto the matching points
python -m cloud_inpaint apply-image scan.laz view.png view_edited.png cleaned.laz \
    --diff-threshold 3
```

`--diff-threshold` (default 3) is the per-channel 8-bit difference that
counts as "edited", so re-saving a PNG never smears the whole cloud. The
sidecar (including `bbox_xy` if you exported with `--bbox`) makes the
projection reproducible; the write streams, so it works on 100M-point files
as long as the view had a bbox.

## Interactive GUI

```bash
python -m cloud_inpaint gui [scan.laz] [--port 8765] [--no-browser]
```

Opens a self-contained dark-mode web app (stdlib HTTP server, zero external
dependencies) at `http://127.0.0.1:8765/`:

- **Load Demo** — one click generates a synthetic textured concrete wall with
  an orange/blue ghost "person" so anyone can try the tool immediately.
- **Open LAZ path** — type a server-side path to open your own cloud.
- **Mode** — Plane (auto PCA / top-down XY / XZ / YZ) or Spherical; pixel
  size; for huge clouds the view automatically becomes a coarse overview.
- **Brush / Eraser** with a size slider, **Magic Wand** with a tolerance
  slider (server-side contiguous flood fill), **Auto-Detect** blob finder,
  **Undo**, **Clear Mask**.
- **Zoom Box** — drag a rectangle on a huge cloud to switch that region to
  full resolution (streaming `load_roi`); **Reset Zoom** returns to the
  overview.
- **Inpaint** — previews the fill immediately, with a draggable **before/after
  split divider** to compare with the original.
- **Save Cleaned LAZ** — writes the result via streaming RGB updates;
  refuses to save from an overview (zoom first) and refuses to overwrite the
  input without confirmation.
- Status bar: total points, points in view/ROI, grid dimensions, effective
  pixel size, and masked point count.

The strict invariant holds everywhere: only the RGB of masked points changes;
XYZ, intensity, classification, GPS time and all other points stay
bit-for-bit identical.

## Commands

```
python -m cloud_inpaint inpaint INPUT.laz OUTPUT.laz
    [--mode plane|spherical] [--plane auto|pca|xy|xz|yz] [--pixel-size S]
    [--origin X Y Z] [--bbox XMIN YMIN XMAX YMAX]
    [--mask-image MASK.png] [--mask-box U0 V0 U1 V1]
    [--auto-detect [--threshold T] [--min-area N] [--dilate N]]
    [--preview BEFORE_AFTER.png] [--no-texture]

python -m cloud_inpaint export-view INPUT.laz VIEW.png
    [--mode ...] [--plane ...] [--pixel-size S] [--origin X Y Z]
    [--bbox XMIN YMIN XMAX YMAX]
    # also writes VIEW.json with the projection parameters

python -m cloud_inpaint apply-image INPUT.laz ORIGINAL_VIEW.png EDITED_VIEW.png OUTPUT.laz
    [--diff-threshold 3]

python -m cloud_inpaint gui [INPUT.laz] [--port 8765] [--no-browser]
```

`--preview` writes a side-by-side before/after PNG of the projected RGB
view. All projection flags of `inpaint` and `export-view` must match, since
masks are defined in view pixels.

## Example

See `examples/make_example.py` — it builds a synthetic textured wall (made-up
coordinates around N 1000 / E 2000 / Z 100), paints a bright ghost person
onto the RGB, and produces the before/after image shown at the top:

```bash
python examples/make_example.py   # writes docs/example_before_after.png
```

## Development

```bash
python -m pytest -q tests
```

The test suite builds synthetic textured LAZ walls (made-up coordinates
around N 1000–2000 / E 2000 / Z 100) with ghost blobs and verifies:

- plane, spherical, mask-box, mask-image and auto-detect paths: XYZ /
  intensity / classification / GPS time unchanged, unmasked RGB bit-for-bit
  identical, masked RGB error reduced by more than 80%, valid `--preview` PNG;
- streaming: `inspect_cloud` / `load_overview` / `load_roi` keep exact global
  indices and bounds, `save_rgb_updates_streaming` round-trips untouched
  points bit-for-bit (including unsorted/duplicated update indices);
- the `max_pixels` guard raising vs. auto-coarsening;
- `apply-image` end-to-end: export -> edit -> apply writes only the edited
  points;
- the GUI server (`/`, `/api/load` demo, `/api/view`, `/api/magic-wand`,
  `/api/auto-detect`, `/api/inpaint`, `/api/save`) on an ephemeral port,
  including the overview -> ROI-zoom flow and the save-safety rules.

## License

MIT
