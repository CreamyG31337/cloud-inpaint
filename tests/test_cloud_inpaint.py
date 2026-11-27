import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np
import pytest

laspy = pytest.importorskip("laspy")

from cloud_inpaint.cli import main
from cloud_inpaint.inpaint import inpaint_image
from cloud_inpaint.io import save_cloud
from cloud_inpaint.projection import render_view

# Synthetic site: purely made-up local coordinates around N 1000 / E 2000 / Z 100.
WALL_X0, WALL_X1 = 1998.0, 2002.0   # E axis, 4 m wide
WALL_Y = 2000.0                     # N axis (scanner side is smaller N)
WALL_Z0, WALL_Z1 = 100.0, 103.0     # 3 m tall
SPACING = 0.02
GHOST_X, GHOST_Z = 2000.0, 101.6    # ghost "person" center on the wall
GHOST_A, GHOST_B = 0.45, 0.55       # ellipse radii (E, Z)


def build_wall(path, sixteen=False, seed=7):
    """Write a synthetic grey concrete wall LAZ with a bright ghost blob."""
    rng = np.random.default_rng(seed)
    xs = np.round(np.arange(WALL_X0, WALL_X1 + 1e-9, SPACING), 3)
    zs = np.round(np.arange(WALL_Z0, WALL_Z1 + 1e-9, SPACING), 3)
    X, Z = np.meshgrid(xs, zs)
    x, z = X.ravel(), Z.ravel()
    y = np.full(x.size, WALL_Y)
    n = x.size

    # textured grey concrete
    grey = 120.0 + rng.normal(0.0, 6.0, n)
    bg = np.column_stack([grey, grey, grey + 4.0])
    bg = np.clip(np.rint(bg), 0, 255).astype(np.uint16)

    # bright "high-vis vest / face" ghost painted onto the RGB
    rgb = bg.astype(np.int64).copy()
    inside = (((x - GHOST_X) / GHOST_A) ** 2 + ((z - GHOST_Z) / GHOST_B) ** 2) <= 1.0
    vest = np.array([255, 140, 0]) + rng.normal(0.0, 5.0, (int(inside.sum()), 3))
    rgb[inside] = np.clip(np.rint(vest), 0, 255).astype(np.int64)
    face = ((x - GHOST_X) ** 2 + (z - 102.05) ** 2) <= 0.15 ** 2
    rgb[face] = np.array([230, 180, 150])

    scale = 257 if sixteen else 1  # 16-bit LAS range uses the full 0..65535
    rgb = (np.clip(rgb, 0, 255).astype(np.uint16)) * scale
    bg = bg * scale

    las = laspy.create(point_format=3, file_version="1.4")
    las.header.offsets = [1990.0, 1990.0, 95.0]
    las.header.scales = [0.001, 0.001, 0.001]
    las.x, las.y, las.z = x, y, z
    las.red, las.green, las.blue = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    las.intensity = rng.integers(0, 1000, n).astype(np.uint16)
    las.classification = rng.integers(0, 3, n).astype(np.uint8)
    las.gps_time = 1.0e9 + np.arange(n) * 0.001
    save_cloud(las, str(path))

    ghost_idx = np.flatnonzero(inside)
    center_idx = int(np.argmin((x - GHOST_X) ** 2 + (z - GHOST_Z) ** 2))
    return {
        "path": path,
        "x": x, "y": y, "z": z,
        "bg": bg,
        "ghost_idx": ghost_idx,
        "center_idx": center_idx,
    }


@pytest.fixture(scope="module")
def wall(tmp_path_factory):
    path = tmp_path_factory.mktemp("wall") / "wall.laz"
    return build_wall(path)


@pytest.fixture(scope="module")
def wall16(tmp_path_factory):
    path = tmp_path_factory.mktemp("wall16") / "wall16.laz"
    return build_wall(path, sixteen=True)


def read_rgb(path):
    las = laspy.read(path)
    return np.column_stack(
        [np.asarray(las.red), np.asarray(las.green), np.asarray(las.blue)]
    )


def check_invariants(fixture, out_path, expected_changed=None):
    """Strict invariant checks + >80% RGB error reduction on the ghost."""
    src = laspy.read(fixture["path"])
    out = laspy.read(out_path)
    assert np.array_equal(out.x, src.x)
    assert np.array_equal(out.y, src.y)
    assert np.array_equal(out.z, src.z)
    assert np.array_equal(out.intensity, src.intensity)
    assert np.array_equal(out.classification, src.classification)
    assert np.array_equal(out.gps_time, src.gps_time)
    assert np.array_equal(out.return_number, src.return_number)
    assert out.point_format.id == src.point_format.id

    src_rgb, out_rgb = read_rgb(fixture["path"]), read_rgb(out_path)
    changed = np.any(out_rgb != src_rgb, axis=1)
    unchanged = ~changed
    # unmasked RGB must stay bit-for-bit identical
    assert np.array_equal(out_rgb[unchanged], src_rgb[unchanged])
    # and something must actually have been fixed
    assert changed.any()

    if expected_changed is not None:
        allowed = np.zeros(len(src_rgb), dtype=bool)
        allowed[expected_changed] = True
        assert np.all(allowed[changed]), "tool modified points outside the mask"

    # masked RGB error vs the true background must drop by more than 80%
    g = fixture["ghost_idx"]
    err_before = np.abs(src_rgb[g].astype(float) - fixture["bg"][g]).mean()
    err_after = np.abs(out_rgb[g].astype(float) - fixture["bg"][g]).mean()
    assert err_after < 0.2 * err_before, (err_before, err_after)
    return changed


def ghost_center_pixel(fixture, **view_kwargs):
    """(row, col) of the ghost center in the projected view."""
    xyz = np.column_stack([fixture["x"], fixture["y"], fixture["z"]])
    rgb = np.zeros((len(xyz), 3))
    view = render_view(xyz, rgb, **view_kwargs)
    return view, view.rows[fixture["center_idx"]], view.cols[fixture["center_idx"]]


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_inpaint_image_unit():
    """Flat fill through a hole, known pixels untouched, result in range."""
    img = np.full((40, 40, 3), 0.25)
    img[10:30, 10:30] = 0.9
    mask = np.zeros((40, 40), dtype=bool)
    mask[10:30, 10:30] = True
    out = inpaint_image(img, mask, smooth_iterations=300, texture=False)
    assert np.array_equal(out[~mask], img[~mask])
    hole = out[15:25, 15:25]
    assert np.abs(hole - 0.25).max() < 0.1
    assert out.min() >= 0.0 and out.max() <= 1.0


def test_plane_mode_mask_box(wall, tmp_path):
    out = tmp_path / "out_plane_box.laz"
    view, r, c = ghost_center_pixel(fixture=wall, mode="plane", pixel_size=0.02)
    box = [int(c - 30), int(r - 35), int(c + 30), int(r + 35)]
    rc = main([
        "inpaint", str(wall["path"]), str(out),
        "--mode", "plane", "--pixel-size", "0.02",
        "--mask-box", *[str(v) for v in box],
    ])
    assert rc == 0
    expected = view.masked_points(view.mask_from_box(*box))
    check_invariants(wall, out, expected_changed=expected)


def test_plane_mode_mask_image(wall, tmp_path):
    from PIL import Image, ImageDraw

    view, r, c = ghost_center_pixel(fixture=wall, mode="plane", pixel_size=0.02)
    view_png = tmp_path / "view.png"
    rc = main([
        "export-view", str(wall["path"]), str(view_png),
        "--mode", "plane", "--pixel-size", "0.02",
    ])
    assert rc == 0
    assert (tmp_path / "view.json").exists()
    import json
    params = json.loads((tmp_path / "view.json").read_text())
    assert params["mode"] == "plane"
    assert params["image_shape"] == [view.height, view.width]

    mask_png = tmp_path / "mask.png"
    img = Image.open(view_png).convert("RGB")
    draw = ImageDraw.Draw(img)
    draw.rectangle([c - 30, r - 35, c + 30, r + 35], fill=(255, 255, 255))
    img.save(mask_png)

    out = tmp_path / "out_plane_mask.laz"
    rc = main([
        "inpaint", str(wall["path"]), str(out),
        "--mode", "plane", "--pixel-size", "0.02",
        "--mask-image", str(mask_png),
    ])
    assert rc == 0
    check_invariants(wall, out)


def test_spherical_mode(wall, tmp_path):
    origin = [2000.0, 1994.0, 101.5]  # synthetic scanner station, 6 m from wall
    view, r, c = ghost_center_pixel(
        fixture=wall, mode="spherical", pixel_size=0.1, origin=origin
    )
    assert view.width > 100 and view.height > 100
    box = [int(c - 50), int(r - 60), int(c + 50), int(r + 60)]
    out = tmp_path / "out_spherical.laz"
    rc = main([
        "inpaint", str(wall["path"]), str(out),
        "--mode", "spherical", "--pixel-size", "0.1",
        "--origin", *[str(v) for v in origin],
        "--mask-box", *[str(v) for v in box],
    ])
    assert rc == 0
    expected = view.masked_points(view.mask_from_box(*box))
    check_invariants(wall, out, expected_changed=expected)


def test_auto_detect(wall, tmp_path):
    out = tmp_path / "out_auto.laz"
    rc = main([
        "inpaint", str(wall["path"]), str(out),
        "--mode", "plane", "--pixel-size", "0.02",
        "--auto-detect", "--dilate", "2",
    ])
    assert rc == 0
    changed = check_invariants(wall, out)
    # the ghost blob must have been found: nearly all ghost points modified
    assert changed[wall["ghost_idx"]].mean() > 0.95


def test_preview_png(wall, tmp_path):
    out = tmp_path / "out_prev.laz"
    preview = tmp_path / "before_after.png"
    view, r, c = ghost_center_pixel(fixture=wall, mode="plane", pixel_size=0.02)
    rc = main([
        "inpaint", str(wall["path"]), str(out),
        "--mask-box", str(c - 30), str(r - 35), str(c + 30), str(r + 35),
        "--preview", str(preview),
    ])
    assert rc == 0
    assert preview.exists()
    from PIL import Image
    with Image.open(preview) as img:
        assert img.size == (2 * view.width + 4, view.height)
        assert img.mode == "RGB"


def test_16bit_color_scaling(wall16, tmp_path):
    assert max(read_rgb(wall16["path"]).ravel()) > 255  # truly 16-bit range
    view, r, c = ghost_center_pixel(fixture=wall16, mode="plane", pixel_size=0.02)
    out = tmp_path / "out_16bit.laz"
    rc = main([
        "inpaint", str(wall16["path"]), str(out),
        "--mask-box", str(c - 30), str(r - 35), str(c + 30), str(r + 35),
    ])
    assert rc == 0
    check_invariants(wall16, out)
    assert max(read_rgb(out).ravel()) > 255  # output still 16-bit range


def test_module_cli_smoke():
    import subprocess
    import sys as _sys
    r = subprocess.run(
        [_sys.executable, "-m", "cloud_inpaint", "--help"],
        capture_output=True, cwd=str(REPO),
    )
    assert r.returncode == 0
    assert b"export-view" in r.stdout
