"""Phase 2 tests: streaming/ROI scaling, apply-image round-trip, GUI server."""

import base64
import io
import json
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np
import pytest

laspy = pytest.importorskip("laspy")

from PIL import Image

from cloud_inpaint import gui
from cloud_inpaint.cli import main
from cloud_inpaint.io import (
    inspect_cloud,
    load_overview,
    load_roi,
    save_cloud,
    save_rgb_updates_streaming,
)
from cloud_inpaint.projection import render_view

# Synthetic site: made-up local coordinates around N 2000 / E 2000 / Z 100.
WALL_X0, WALL_X1 = 1998.0, 2002.0
WALL_Y = 2000.0
WALL_Z0, WALL_Z1 = 100.0, 103.0
SPACING = 0.02
GHOST_X, GHOST_Z = 2000.0, 101.6
GHOST_A, GHOST_B = 0.45, 0.55


def make_wall(path, seed=7):
    """4 m x 3 m textured grey wall LAZ with a bright ghost blob in the RGB."""
    rng = np.random.default_rng(seed)
    xs = np.round(np.arange(WALL_X0, WALL_X1 + 1e-9, SPACING), 3)
    zs = np.round(np.arange(WALL_Z0, WALL_Z1 + 1e-9, SPACING), 3)
    X, Z = np.meshgrid(xs, zs)
    x, z = X.ravel(), Z.ravel()
    y = np.full(x.size, WALL_Y)
    n = x.size

    grey = 120.0 + rng.normal(0.0, 6.0, n)
    bg = np.column_stack([grey, grey, grey + 4.0])
    bg = np.clip(np.rint(bg), 0, 255).astype(np.uint16)

    rgb = bg.astype(np.int64).copy()
    inside = (((x - GHOST_X) / GHOST_A) ** 2 + ((z - GHOST_Z) / GHOST_B) ** 2) <= 1.0
    vest = np.array([255, 140, 0]) + rng.normal(0.0, 5.0, (int(inside.sum()), 3))
    rgb[inside] = np.clip(np.rint(vest), 0, 255).astype(np.int64)

    las = laspy.create(point_format=3, file_version="1.4")
    las.header.offsets = [1990.0, 1990.0, 95.0]
    las.header.scales = [0.001, 0.001, 0.001]
    las.x, las.y, las.z = x, y, z
    las.red, las.green, las.blue = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    las.intensity = rng.integers(0, 1000, n).astype(np.uint16)
    las.classification = rng.integers(0, 3, n).astype(np.uint8)
    las.gps_time = 1.0e9 + np.arange(n) * 0.001
    save_cloud(las, str(path))
    return {"path": path, "x": x, "y": y, "z": z, "bg": bg,
            "ghost_idx": np.flatnonzero(inside)}


def read_all(path):
    las = laspy.read(str(path))
    return las, np.column_stack(
        [np.asarray(las.red), np.asarray(las.green), np.asarray(las.blue)]
    )


# ---------------------------------------------------------------------------
# 1. Streaming I/O
# ---------------------------------------------------------------------------

def test_inspect_cloud(tmp_path):
    w = make_wall(tmp_path / "wall.laz")
    meta = inspect_cloud(str(w["path"]))
    assert meta["point_count"] == len(w["x"])
    assert meta["has_rgb"] is True
    assert meta["point_format_id"] == 3
    assert abs(meta["mins"][0] - WALL_X0) < 0.01
    assert abs(meta["maxs"][0] - WALL_X1) < 0.01
    assert abs(meta["mins"][2] - WALL_Z0) < 0.01


def test_load_overview(tmp_path):
    w = make_wall(tmp_path / "wall.laz")
    # strided subsample
    xyz, rgb01, scale, meta = load_overview(str(w["path"]), max_points=5000)
    assert len(xyz) <= 5000
    assert meta["stride"] > 1
    assert scale == 255
    assert rgb01.shape == (len(xyz), 3)
    assert rgb01.min() >= 0 and rgb01.max() <= 1
    # everything within wall bounds
    assert xyz[:, 0].min() >= WALL_X0 - 1e-6 and xyz[:, 0].max() <= WALL_X1 + 1e-6
    # full overview when max_points >= total
    xyz_full, rgb_full, _, _ = load_overview(str(w["path"]), max_points=1_000_000)
    assert len(xyz_full) == len(w["x"])


def test_load_roi(tmp_path):
    w = make_wall(tmp_path / "wall.laz")
    bbox = [1999.5, 1999.9, 2000.5, 2000.1]
    gidx, xyz, rgb01, scale = load_roi(str(w["path"]), bbox_xy=bbox)
    las, _ = read_all(w["path"])
    assert scale == 255
    assert np.all((xyz[:, 0] >= bbox[0]) & (xyz[:, 0] <= bbox[2]))
    assert np.all((xyz[:, 1] >= bbox[1]) & (xyz[:, 1] <= bbox[3]))
    # global indices are exact: they must reproduce the same points
    assert np.array_equal(np.asarray(las.x)[gidx], xyz[:, 0])
    assert np.array_equal(np.asarray(las.z)[gidx], xyz[:, 2])
    assert np.array_equal(gidx, np.sort(gidx))
    # bbox_xyz variant keeps the z filter
    gidx2, xyz2, _, _ = load_roi(str(w["path"]), bbox_xyz=[1999.5, 1999.9, 101.0, 2000.5, 2000.1, 102.0])
    assert np.all((xyz2[:, 2] >= 101.0) & (xyz2[:, 2] <= 102.0))
    assert len(gidx2) < len(gidx)  # z slice is smaller than the x/y box


def test_save_rgb_updates_streaming(tmp_path):
    w = make_wall(tmp_path / "wall.laz")
    out = tmp_path / "wall_patched.laz"
    ghost = w["ghost_idx"]
    new01 = np.full((len(ghost), 3), 0.5)
    n = save_rgb_updates_streaming(str(w["path"]), str(out), ghost, new01, rgb_scale=255)
    assert n == len(ghost)

    src_las, src_rgb = read_all(w["path"])
    out_las, out_rgb = read_all(out)
    # untouched attributes everywhere: bit-for-bit
    assert np.array_equal(out_las.x, src_las.x)
    assert np.array_equal(out_las.y, src_las.y)
    assert np.array_equal(out_las.z, src_las.z)
    assert np.array_equal(out_las.intensity, src_las.intensity)
    assert np.array_equal(out_las.classification, src_las.classification)
    assert np.array_equal(out_las.gps_time, src_las.gps_time)
    # RGB: exact update inside, bit-for-bit outside
    assert np.array_equal(out_rgb[ghost], np.full((len(ghost), 3), 128, np.uint16))
    keep = np.ones(len(src_rgb), dtype=bool)
    keep[ghost] = False
    assert np.array_equal(out_rgb[keep], src_rgb[keep])


def test_save_rgb_updates_streaming_unsorted(tmp_path):
    """Indices may arrive unsorted / duplicated; the writer must cope."""
    w = make_wall(tmp_path / "wall.laz")
    out = tmp_path / "wall_unsorted.laz"
    idx = np.array([200, 5, 100, 5], dtype=np.int64)
    new01 = np.tile(np.array([[26, 51, 102]], dtype=np.float64) / 255.0, (4, 1))
    n = save_rgb_updates_streaming(str(w["path"]), str(out), idx, new01, rgb_scale=255)
    assert n == 3  # duplicate collapsed
    _, out_rgb = read_all(out)
    assert np.array_equal(out_rgb[5], np.array([26, 51, 102], np.uint16))
    assert np.array_equal(out_rgb[100], np.array([26, 51, 102], np.uint16))
    assert np.array_equal(out_rgb[200], np.array([26, 51, 102], np.uint16))


# ---------------------------------------------------------------------------
# 2. max_pixels safety guard
# ---------------------------------------------------------------------------

def test_max_pixels_guard(tmp_path):
    w = make_wall(tmp_path / "wall.laz")
    xyz = np.column_stack([w["x"], w["y"], w["z"]])
    rgb = np.zeros((len(xyz), 3))
    # full view is 201 x 151 = 30351 pixels; cap it below that
    with pytest.raises(ValueError, match="pixel"):
        render_view(xyz, rgb, mode="plane", pixel_size=0.02, max_pixels=10_000)
    # auto_coarsen grows the pixel size to fit instead
    view = render_view(xyz, rgb, mode="plane", pixel_size=0.02,
                       max_pixels=10_000, auto_coarsen=True)
    assert view.width * view.height <= 10_000
    assert view.pixel_size > 0.02
    assert view.params["mode"] == "plane"


# ---------------------------------------------------------------------------
# 3. CLI --bbox streaming inpaint
# ---------------------------------------------------------------------------

def test_cli_bbox_inpaint(tmp_path):
    w = make_wall(tmp_path / "wall.laz")
    out = tmp_path / "wall_bbox.laz"
    bbox = [1999.0, 1999.9, 2001.0, 2000.1]

    # find the ghost center inside the ROI view
    gidx, xyz, _, _ = load_roi(str(w["path"]), bbox_xy=bbox)
    view = render_view(xyz, np.zeros((len(xyz), 3)), mode="plane", pixel_size=0.02)
    center = int(np.argmin((xyz[:, 0] - GHOST_X) ** 2 + (xyz[:, 2] - GHOST_Z) ** 2))
    r, c = view.rows[center], view.cols[center]
    box = [int(c) - 30, int(r) - 35, int(c) + 30, int(r) + 35]

    rc = main([
        "inpaint", str(w["path"]), str(out),
        "--bbox", *[str(v) for v in bbox],
        "--mask-box", *[str(v) for v in box],
    ])
    assert rc == 0

    src_las, src_rgb = read_all(w["path"])
    out_las, out_rgb = read_all(out)
    assert len(out_las.points) == len(src_las.points)
    for dim in ("x", "y", "z", "intensity", "classification", "gps_time"):
        assert np.array_equal(getattr(out_las, dim), getattr(src_las, dim)), dim
    changed = np.any(out_rgb != src_rgb, axis=1)
    # changes confined to the ROI
    assert changed.sum() > 0
    assert changed.sum() <= len(gidx)
    roi_mask = np.zeros(len(changed), dtype=bool)
    roi_mask[gidx] = True
    assert np.all(roi_mask[changed])
    # unmasked points untouched bit-for-bit
    assert np.array_equal(out_rgb[~changed], src_rgb[~changed])
    # ghost error inside ROI greatly reduced
    g = w["ghost_idx"]
    err_b = np.abs(src_rgb[g].astype(float) - w["bg"][g]).mean()
    err_a = np.abs(out_rgb[g].astype(float) - w["bg"][g]).mean()
    assert err_a < 0.2 * err_b


# ---------------------------------------------------------------------------
# 4. apply-image round-trip
# ---------------------------------------------------------------------------

def test_apply_image_roundtrip(tmp_path):
    w = make_wall(tmp_path / "wall.laz")
    view_png = tmp_path / "view.png"
    rc = main(["export-view", str(w["path"]), str(view_png),
               "--mode", "plane", "--pixel-size", "0.02"])
    assert rc == 0
    sidecar = json.loads((tmp_path / "view.json").read_text())
    assert sidecar["mode"] == "plane"
    assert sidecar["bbox_xy"] is None

    # "edit in Photoshop": paint a patch over the ghost with a distinct color
    orig = Image.open(view_png).convert("RGB")
    a = np.asarray(orig)
    # ghost center in view pixels (view was rendered from the same wall)
    xyz = np.column_stack([w["x"], w["y"], w["z"]])
    v0 = render_view(xyz, np.zeros((len(xyz), 3)), mode="plane", pixel_size=0.02)
    center = int(np.argmin((xyz[:, 0] - GHOST_X) ** 2 + (xyz[:, 2] - GHOST_Z) ** 2))
    r, c = v0.rows[center], v0.cols[center]
    ea = a.copy()
    patch = (slice(int(r) - 20, int(r) + 20), slice(int(c) - 20, int(c) + 20))
    ea[patch] = np.array([90, 200, 90])
    edited = Image.fromarray(ea)
    edited_png = tmp_path / "view_edited.png"
    edited.save(edited_png)

    out = tmp_path / "wall_applied.laz"
    rc = main(["apply-image", str(w["path"]), str(view_png), str(edited_png), str(out),
               "--diff-threshold", "3"])
    assert rc == 0

    src_las, src_rgb = read_all(w["path"])
    out_las, out_rgb = read_all(out)
    for dim in ("x", "y", "z", "intensity", "classification", "gps_time"):
        assert np.array_equal(getattr(out_las, dim), getattr(src_las, dim)), dim
    changed = np.any(out_rgb != src_rgb, axis=1)
    assert changed.sum() > 0
    assert np.array_equal(out_rgb[~changed], src_rgb[~changed])
    # changed points lie in the patched pixel box and get the edited color
    rows, cols = v0.rows, v0.cols
    in_patch = ((rows >= patch[0].start) & (rows < patch[0].stop)
                & (cols >= patch[1].start) & (cols < patch[1].stop))
    assert np.all(in_patch[changed])
    assert np.all(changed[in_patch])
    expected = np.array([90, 200, 90], dtype=np.uint16)
    assert np.array_equal(out_rgb[changed], np.tile(expected, (int(changed.sum()), 1)))


def test_apply_image_with_bbox(tmp_path):
    w = make_wall(tmp_path / "wall.laz")
    bbox = [1999.0, 1999.9, 2001.0, 2000.1]
    view_png = tmp_path / "view_roi.png"
    rc = main(["export-view", str(w["path"]), str(view_png),
               "--bbox", *[str(v) for v in bbox]])
    assert rc == 0
    sidecar = json.loads((tmp_path / "view_roi.json").read_text())
    assert sidecar["bbox_xy"] == bbox

    gidx, xyz, _, _ = load_roi(str(w["path"]), bbox_xy=bbox)
    v0 = render_view(xyz, np.zeros((len(xyz), 3)), mode="plane", pixel_size=0.02)
    center = int(np.argmin((xyz[:, 0] - GHOST_X) ** 2 + (xyz[:, 2] - GHOST_Z) ** 2))
    r, c = v0.rows[center], v0.cols[center]

    orig = Image.open(view_png).convert("RGB")
    ea = np.asarray(orig).copy()
    ea[int(r) - 10:int(r) + 10, int(c) - 10:int(c) + 10] = np.array([10, 10, 250])
    edited_png = tmp_path / "view_roi_edited.png"
    Image.fromarray(ea).save(edited_png)

    out = tmp_path / "wall_applied_roi.laz"
    rc = main(["apply-image", str(w["path"]), str(view_png), str(edited_png), str(out)])
    assert rc == 0

    src_las, src_rgb = read_all(w["path"])
    out_las, out_rgb = read_all(out)
    for dim in ("x", "y", "z", "intensity", "classification", "gps_time"):
        assert np.array_equal(getattr(out_las, dim), getattr(src_las, dim)), dim
    changed = np.any(out_rgb != src_rgb, axis=1)
    assert changed.sum() > 0
    assert changed.sum() <= len(gidx)
    roi_mask = np.zeros(len(changed), dtype=bool)
    roi_mask[gidx] = True
    assert np.all(roi_mask[changed])
    assert np.array_equal(out_rgb[~changed], src_rgb[~changed])
    assert np.all(out_rgb[changed][:, 2] == np.uint16(250))


def test_apply_image_dimension_mismatch(tmp_path):
    w = make_wall(tmp_path / "wall.laz")
    view_png = tmp_path / "view2.png"
    main(["export-view", str(w["path"]), str(view_png)])
    edited_png = tmp_path / "view2_small.png"
    Image.new("RGB", (10, 10), (0, 0, 0)).save(edited_png)
    with pytest.raises(SystemExit):
        main(["apply-image", str(w["path"]), str(view_png), str(edited_png),
              str(tmp_path / "no.laz")])
    assert not (tmp_path / "no.laz").exists()


# ---------------------------------------------------------------------------
# 5. GUI HTTP server
# ---------------------------------------------------------------------------

class GuiClient:
    def __init__(self, state=None):
        self.server, self.port = gui.make_server(0, state or gui.GuiState())
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base = f"http://127.0.0.1:{self.port}"

    def stop(self):
        self.server.shutdown()
        self.server.server_close()

    def get(self, path):
        with urllib.request.urlopen(self.base + path) as r:
            return r.status, r.read()

    def post(self, path, body):
        req = urllib.request.Request(
            self.base + path, data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req) as r:
                return json.loads(r.read()), r.status
        except urllib.error.HTTPError as e:
            return json.loads(e.read()), e.code


def _mask_b64_to_png_bytes(b64):
    return base64.b64decode(b64)


@pytest.fixture()
def client():
    c = GuiClient()
    yield c
    c.stop()


def test_gui_home(client):
    status, body = client.get("/")
    assert status == 200
    assert b"cloud-inpaint" in body
    assert b"Magic wand" in body and b"Lasso" in body and b"Try the demo" in body


def test_gui_load_and_view(client, tmp_path):
    r, st = client.post("/api/load", {"demo": True})
    assert st == 200 and r["ok"]
    assert r["meta"]["point_count"] > 10_000
    demo_path = r["path"]

    r, st = client.post("/api/view", {"mode": "plane", "plane": "auto", "pixel_size": 0.02})
    assert st == 200 and r["ok"]
    img = Image.open(io.BytesIO(_mask_b64_to_png_bytes(r["png"])))
    assert img.size == (r["stats"]["width"], r["stats"]["height"])
    assert r["stats"]["is_overview"] is False
    assert r["stats"]["view_points"] == r["stats"]["total_points"]

    # bad path load
    r, st = client.post("/api/load", {"path": str(tmp_path / "nope.laz")})
    assert st == 400 and not r["ok"]


def test_gui_magic_wand_and_inpaint_and_save(client, tmp_path):
    r, st = client.post("/api/load", {"demo": True})
    assert st == 200
    demo_path = r["path"]
    r, st = client.post("/api/view", {"mode": "plane", "plane": "auto", "pixel_size": 0.02})
    assert st == 200 and r["ok"]
    W, H = r["stats"]["width"], r["stats"]["height"]

    # wand on the ghost: seed at the most hi-vis (yellow-green) pixel of the view
    view = np.asarray(Image.open(io.BytesIO(_mask_b64_to_png_bytes(r["png"]))).convert("RGB"))
    hivis = view[:, :, 1].astype(int) - view[:, :, 2].astype(int)
    v_seed, u_seed = np.unravel_index(int(np.argmax(hivis)), hivis.shape)
    r, st = client.post("/api/magic-wand", {"u": int(u_seed), "v": int(v_seed), "tolerance": 45})
    assert st == 200 and r["ok"], r
    assert r["pixels"] > 10 and r["points"] > 10
    mask_png = _mask_b64_to_png_bytes(r["png"])

    # inpaint the wand selection
    r, st = client.post("/api/inpaint", {
        "mask_png": base64.b64encode(mask_png).decode()})
    assert st == 200 and r["ok"], r
    assert r["stats"]["masked_points"] > 10
    after = Image.open(io.BytesIO(_mask_b64_to_png_bytes(r["after_png"])))
    assert after.size == (W, H)

    # save to a real file, then verify the strict invariant on disk
    out = tmp_path / "cleaned.laz"
    r, st = client.post("/api/save", {
        "mask_png": base64.b64encode(mask_png).decode(), "output": str(out)})
    assert st == 200 and r["ok"], r
    assert r["points_updated"] > 10

    src_las, src_rgb = read_all(demo_path)
    out_las, out_rgb = read_all(out)
    assert len(out_las.points) == len(src_las.points)
    for dim in ("x", "y", "z", "intensity", "classification"):
        assert np.array_equal(getattr(out_las, dim), getattr(src_las, dim)), dim
    changed = np.any(out_rgb != src_rgb, axis=1)
    assert changed.sum() == r["points_updated"]
    assert np.array_equal(out_rgb[~changed], src_rgb[~changed])

    # refuse to overwrite the input without confirmation
    r, st = client.post("/api/save", {
        "mask_png": base64.b64encode(mask_png).decode(),
        "output": str(demo_path)})
    assert st == 400 and "overwrite" in r["error"]


def test_gui_auto_detect(client):
    r, st = client.post("/api/load", {"demo": True})
    assert st == 200
    r, st = client.post("/api/view", {"mode": "plane", "plane": "auto", "pixel_size": 0.02})
    assert st == 200 and r["ok"]
    r, st = client.post("/api/auto-detect", {"threshold": None, "dilate": 3})
    assert st == 200 and r["ok"], r
    # the hi-vis vest must register as a blob
    assert r["points"] > 500


def test_gui_overview_and_zoom(client, tmp_path, monkeypatch):
    """Small threshold forces the overview path; zoom switches to full-res ROI."""
    monkeypatch.setattr(gui, "_OVERVIEW_THRESHOLD", 10_000)

    w = make_wall(tmp_path / "wall.laz")
    r, st = client.post("/api/load", {"path": str(w["path"])})
    assert st == 200 and r["ok"]

    r, st = client.post("/api/view", {"mode": "plane", "plane": "auto", "pixel_size": 0.02})
    assert st == 200 and r["ok"]
    assert r["stats"]["is_overview"] is True
    assert r["stats"]["view_points"] < r["stats"]["total_points"]
    W, H = r["stats"]["width"], r["stats"]["height"]

    # saving from an overview must be refused
    empty = np.zeros((r["stats"]["height"], r["stats"]["width"]), dtype=bool)
    png_buf = io.BytesIO()
    Image.fromarray(gui._mask_png_rgba(empty)).save(png_buf, "PNG")
    r, st = client.post("/api/save", {
        "mask_png": base64.b64encode(png_buf.getvalue()).decode(),
        "output": str(tmp_path / "x.laz")})
    assert st == 400 and "overview" in r["error"]

    # zoom into a pixel box around the ghost -> full-res ROI
    roi = [W // 2 - 40, H // 2 - 40, W // 2 + 40, H // 2 + 40]
    r, st = client.post("/api/view", {
        "mode": "plane", "plane": "auto", "pixel_size": 0.02, "roi_pixels": roi})
    assert st == 200 and r["ok"], r
    assert r["stats"]["is_overview"] is False
    assert r["stats"]["bbox_xy"] is not None
    assert r["stats"]["view_points"] <= r["stats"]["total_points"]
