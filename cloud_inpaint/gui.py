"""Interactive browser GUI for cloud-inpaint.

A stdlib-only ThreadingHTTPServer serving a single self-contained dark-mode
HTML5 Canvas app (no external CDNs) plus a JSON API:

* ``POST /api/state``      -- the cloud preloaded from the command line, if any
* ``POST /api/load``       -- open a cloud by server-side path, or ``{"demo": true}``
* ``POST /api/view``       -- render the projected RGB view (overview + auto-coarsen
                              for huge clouds, full-res ROI when zoomed)
* ``POST /api/magic-wand`` -- server-side contiguous flood fill from a seed pixel
* ``POST /api/auto-detect``-- run the blob detector, return a mask PNG
* ``POST /api/inpaint``    -- inpaint the current mask, return the after-view PNG
* ``POST /api/save``       -- write the cleaned LAZ via streaming RGB updates

Masks travel as PNGs where any pixel with alpha > 127 counts as masked; the
frontend paints its mask in any color, so erasing is just clearing alpha.

Launch: ``python -m cloud_inpaint gui [INPUT.laz] [--port 8765] [--no-browser]``
"""

from __future__ import annotations

import base64
import io
import json
import os
import sys
import tempfile
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
from PIL import Image
from scipy import ndimage

from .demo import DEMO_PIXEL_SIZE, build_demo_cloud
from .detect import auto_detect_mask
from .inpaint import inpaint_image
from .io import (
    cloud_rgb01,
    inspect_cloud,
    load_cloud,
    load_overview,
    load_roi,
    rgb_scale_of,
    save_rgb_updates_streaming,
)
from .projection import render_view

from .cli import image_to_u8, view_to_u8

__all__ = ["GuiState", "make_server", "run_server"]

_OVERVIEW_THRESHOLD = 1_500_000  # beyond this, /api/view uses a strided overview
_MAX_GRID_PIXELS = 4_000_000     # per-view pixel cap (auto-coarsens to fit)


# --------------------------------------------------------------------------
# Server-side state
# --------------------------------------------------------------------------

class GuiState:
    """Everything the server remembers between API calls (locked)."""

    def __init__(self):
        self.lock = threading.RLock()
        self.reset()

    def reset(self):
        self.cloud_path: str | None = None
        self.total_points: int = 0
        self.demo_dir: tempfile.TemporaryDirectory | None = None
        # current view
        self.view = None
        self.xyz = None
        self.rgb01 = None          # current colors of the view's points
        self.rgb01_orig = None     # pristine copy (previews never compound)
        self.scale = 255
        self.gidx = None           # global indices; None == whole-file identity
        self.is_overview = False
        self.bbox_xy = None


STATE = GuiState()


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------

def _png_b64(arr: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _b64_png_to_bool_mask(b64: str, height: int, width: int) -> np.ndarray:
    """Decode a client mask PNG: alpha > 127 (any painted color) == masked."""
    raw = base64.b64decode(b64)
    img = Image.open(io.BytesIO(raw)).convert("RGBA")
    if img.size != (width, height):
        raise ValueError(
            f"mask is {img.size[0]}x{img.size[1]} but the view is {width}x{height}"
        )
    alpha = np.asarray(img)[:, :, 3]
    return alpha > 127


def _mask_png_rgba(mask: np.ndarray) -> np.ndarray:
    """Boolean mask -> RGBA PNG array (opaque white where masked)."""
    rgba = np.zeros((*mask.shape, 4), dtype=np.uint8)
    rgba[mask] = (255, 255, 255, 255)
    return rgba


def _flood_select(image: np.ndarray, occupied: np.ndarray, seed, tol01: float):
    """Contiguous magic-wand selection around a seed pixel."""
    h, w = image.shape[:2]
    r, c = int(seed[1]), int(seed[0])  # body sends (u, v) = (col, row)
    if not (0 <= r < h and 0 <= c < w):
        return None, "seed outside the view"
    if not occupied[r, c]:
        return None, "no point in that pixel"
    seed_color = image[r, c]
    dist = np.sqrt(((image - seed_color) ** 2).sum(axis=2))
    candidates = (dist <= tol01) & occupied
    labels, _ = ndimage.label(candidates, structure=np.ones((3, 3), dtype=bool))
    lbl = labels[r, c]
    if lbl == 0:
        return None, "seed not selectable"
    return labels == lbl, None


def _pixels_to_bbox_xy(view, roi_pixels) -> list:
    """Convert a pixel rect (u0, v0, u1, v1) on the current view to world XY."""
    if view.params.get("mode") == "spherical":
        raise ValueError("ROI zoom is only supported in plane mode")
    u0, v0, u1, v1 = (float(v) for v in roi_pixels)
    ua, ub = int(min(u0, u1)), int(max(u0, u1))
    va, vb = int(min(v0, v1)), int(max(v0, v1))
    corners = [view.pixel_to_world(c, r) for c in (ua, ub) for r in (va, vb)]
    e1 = np.asarray(view.params["e1"])
    e2 = np.asarray(view.params["e2"])
    c0 = np.asarray(view.params["centroid"])
    # all four corners: on a rotated (PCA) plane two diagonal corners can
    # under-cover the XY footprint of the box
    pts = [c0 + u * e1 + v * e2 for u, v in corners]
    xs = [float(p[0]) for p in pts]
    ys = [float(p[1]) for p in pts]
    m = 2 * view.pixel_size
    return [min(xs) - m, min(ys) - m, max(xs) + m, max(ys) + m]


_NICE_SIZES = (0.002, 0.003, 0.005, 0.01, 0.02, 0.03, 0.05, 0.1, 0.2, 0.5, 1.0)


def suggest_pixel_size(meta: dict) -> float:
    """Guess the point spacing from the header: sqrt(area / points).

    The area is the product of the two largest bbox extents, which is the
    surface of a wall scan or the footprint of an aerial/mobile cloud.
    """
    ext = sorted((b - a for a, b in zip(meta["mins"], meta["maxs"])), reverse=True)
    n = max(1, int(meta["point_count"]))
    spacing = float(np.sqrt(max(ext[0] * ext[1], 1e-12) / n))
    for s in _NICE_SIZES:
        if s >= spacing * 0.9:
            return s
    return _NICE_SIZES[-1]


def suggest_output(path: str, demo: bool) -> str:
    if demo:
        docs = os.path.join(os.path.expanduser("~"), "Documents")
        return os.path.join(docs if os.path.isdir(docs) else os.path.expanduser("~"),
                            "cloud-inpaint-demo_cleaned.laz")
    root, ext = os.path.splitext(path)
    return root + "_cleaned" + (ext or ".laz")


# --------------------------------------------------------------------------
# API operations (all return JSON-able dicts)
# --------------------------------------------------------------------------

def api_load(body: dict) -> tuple[dict, int]:
    with STATE.lock:
        STATE.reset()
        if body.get("demo"):
            STATE.demo_dir = tempfile.TemporaryDirectory(prefix="cloud-inpaint-demo-")
            path = os.path.join(STATE.demo_dir.name, "demo_wall.laz")
            build_demo_cloud(path)
            demo = True
        elif body.get("path"):
            path = str(body["path"])
            if not os.path.isfile(path):
                return {"ok": False, "error": f"file not found: {path}"}, 400
            demo = False
        else:
            return {"ok": False, "error": "load needs 'path' or 'demo': true"}, 400

        try:
            meta = inspect_cloud(path)
        except Exception as exc:
            return {"ok": False, "error": f"cannot open {path}: {exc}"}, 400
        if not meta["has_rgb"]:
            return {"ok": False, "error": "this cloud has no RGB colors"}, 400

        STATE.cloud_path = path
        STATE.total_points = meta["point_count"]
        return {
            "ok": True, "path": path, "demo": demo, "meta": meta,
            "suggested_pixel_size": DEMO_PIXEL_SIZE if demo else suggest_pixel_size(meta),
            "suggested_output": suggest_output(path, demo),
        }, 200


def api_state(body: dict) -> tuple[dict, int]:
    """What the server already has open (a cloud passed on the command line)."""
    with STATE.lock:
        return {"ok": True, "path": STATE.cloud_path if STATE.view is None else None}, 200


def api_view(body: dict) -> tuple[dict, int]:
    with STATE.lock:
        if not STATE.cloud_path:
            return {"ok": False, "error": "no cloud loaded"}, 400
        mode = body.get("mode", "plane")
        plane = body.get("plane", "auto")
        pixel_size = float(body.get("pixel_size", 0.02) or 0.02)
        origin = body.get("origin")
        origin = tuple(float(v) for v in origin) if origin else None
        roi_pixels = body.get("roi_pixels")

        bbox_xy = None
        if body.get("bbox_xy") is not None:
            bbox_xy = [float(v) for v in body["bbox_xy"]]
        elif roi_pixels is not None:
            if STATE.view is None:
                return {"ok": False, "error": "render a view before zooming"}, 400
            try:
                bbox_xy = _pixels_to_bbox_xy(STATE.view, roi_pixels)
            except ValueError as exc:
                return {"ok": False, "error": str(exc)}, 400

        is_overview = False
        stride = 1
        if bbox_xy is not None:
            gidx, xyz, rgb01, scale = load_roi(STATE.cloud_path, bbox_xy=bbox_xy)
            if len(xyz) == 0:
                return {"ok": False, "error": "that region contains no points"}, 400
        elif STATE.total_points > _OVERVIEW_THRESHOLD:
            xyz, rgb01, scale, meta = load_overview(
                STATE.cloud_path, max_points=_OVERVIEW_THRESHOLD
            )
            gidx = None
            is_overview = True
            stride = meta.get("stride", 1)
        else:
            las = load_cloud(STATE.cloud_path)
            xyz = np.column_stack([np.asarray(las.x), np.asarray(las.y), np.asarray(las.z)])
            rgb01 = cloud_rgb01(las)
            scale = rgb_scale_of(las)
            gidx = None

        try:
            view = render_view(
                xyz, rgb01, mode=mode, plane=plane, pixel_size=pixel_size,
                origin=origin, max_pixels=_MAX_GRID_PIXELS, auto_coarsen=True,
            )
        except ValueError as exc:
            return {"ok": False, "error": str(exc)}, 400

        STATE.view = view
        STATE.xyz = xyz
        STATE.rgb01 = rgb01.copy()
        STATE.rgb01_orig = rgb01.copy()
        STATE.scale = scale
        STATE.gidx = gidx
        STATE.is_overview = is_overview
        STATE.bbox_xy = bbox_xy

        return {
            "ok": True,
            "png": _png_b64(view_to_u8(view)),
            "params": view.sidecar(),
            "stats": {
                "total_points": STATE.total_points,
                "view_points": int(len(xyz)),
                "width": view.width,
                "height": view.height,
                "requested_pixel_size": pixel_size,
                "effective_pixel_size": view.pixel_size,
                "is_overview": is_overview,
                "overview_stride": stride,
                "bbox_xy": bbox_xy,
            },
        }, 200


def api_magic_wand(body: dict) -> tuple[dict, int]:
    with STATE.lock:
        if STATE.view is None:
            return {"ok": False, "error": "no view rendered"}, 400
        tol = int(body.get("tolerance", 30))
        tol = min(100, max(1, tol))
        # quadratic mapping: 1..100 -> tight..everything (max RGB dist ~ sqrt(3))
        tol01 = (tol / 100.0) ** 2 * np.sqrt(3.0)
        mask, err = _flood_select(
            STATE.view.image, STATE.view.occupied, (body.get("u", 0), body.get("v", 0)),
            tol01,
        )
        if mask is None:
            return {"ok": False, "error": err or "nothing selected"}, 400
        return {
            "ok": True,
            "png": _png_b64(_mask_png_rgba(mask)),
            "pixels": int(mask.sum()),
            "points": int(STATE.view.masked_points(mask).size),
        }, 200


def api_auto_detect(body: dict) -> tuple[dict, int]:
    with STATE.lock:
        if STATE.view is None:
            return {"ok": False, "error": "no view rendered"}, 400
        threshold = body.get("threshold")
        threshold = float(threshold) / 255.0 if threshold is not None else None
        dilate = int(body.get("dilate", 3))
        min_area = int(body.get("min_area", 30))
        mask = auto_detect_mask(
            STATE.view.image, STATE.view.occupied,
            threshold=threshold, min_area=min_area,
        )
        if dilate > 0:
            mask = ndimage.binary_dilation(mask, iterations=dilate)
        if not mask.any():
            return {"ok": False, "error": "auto-detect found no color blobs"}, 400
        return {
            "ok": True,
            "png": _png_b64(_mask_png_rgba(mask)),
            "pixels": int(mask.sum()),
            "points": int(STATE.view.masked_points(mask).size),
        }, 200


def _read_mask(body: dict) -> np.ndarray:
    """Client mask PNG, grown by ``grow`` pixels (safety margin round edges)."""
    mask = _b64_png_to_bool_mask(body.get("mask_png", ""), STATE.view.height, STATE.view.width)
    grow = max(0, min(30, int(body.get("grow", 0) or 0)))
    if grow and mask.any():
        mask = ndimage.binary_dilation(mask, iterations=grow)
    return mask


def _apply_mask(mask: np.ndarray, method: str = "auto"):
    """Shared by inpaint + save: inpaint the mask onto the pristine colors."""
    view = STATE.view
    idx = view.masked_points(mask)
    if idx.size == 0:
        return idx, None
    STATE.rgb01 = STATE.rgb01_orig.copy()
    if method not in ("auto", "smooth"):
        method = "auto"
    filled = inpaint_image(view.image, mask, known=view.occupied,
                           rng=np.random.default_rng(0), method=method)
    new01 = filled[view.rows[idx], view.cols[idx]]
    STATE.rgb01[idx] = new01
    return idx, filled


def api_inpaint(body: dict) -> tuple[dict, int]:
    with STATE.lock:
        if STATE.view is None:
            return {"ok": False, "error": "no view rendered"}, 400
        try:
            mask = _read_mask(body)
        except Exception as exc:
            return {"ok": False, "error": str(exc)}, 400
        idx, filled = _apply_mask(mask, body.get("method", "auto"))
        if idx.size == 0:
            return {"ok": False, "error": "the mask covers no points"}, 400
        after_png = _png_b64(image_to_u8(filled, STATE.view.occupied))
        return {
            "ok": True,
            "after_png": after_png,
            "stats": {
                "masked_points": int(idx.size),
                "masked_pixels": int(mask.sum()),
                "view_points": int(STATE.rgb01.shape[0]),
                "is_overview": STATE.is_overview,
            },
        }, 200


def api_save(body: dict) -> tuple[dict, int]:
    with STATE.lock:
        if STATE.view is None:
            return {"ok": False, "error": "no view rendered"}, 400
        if STATE.is_overview:
            return {
                "ok": False,
                "error": "this view is an overview sample; zoom into a region "
                         "(Zoom Box) and inpaint that before saving",
            }, 400
        output = str(body.get("output", "")).strip()
        if not output:
            return {"ok": False, "error": "choose an output path first"}, 400
        if os.path.abspath(output) == os.path.abspath(STATE.cloud_path) and not body.get("overwrite"):
            return {
                "ok": False,
                "error": "refusing to overwrite the input file; tick overwrite "
                         "or choose another output path",
            }, 400
        try:
            mask = _read_mask(body)
        except Exception as exc:
            return {"ok": False, "error": str(exc)}, 400
        idx, _ = _apply_mask(mask, body.get("method", "auto"))
        if idx.size == 0:
            return {"ok": False, "error": "the mask covers no points; nothing to save"}, 400
        if STATE.gidx is not None:
            gidx = STATE.gidx[idx]
        else:
            gidx = idx.astype(np.int64)
        try:
            n = save_rgb_updates_streaming(
                STATE.cloud_path, output, gidx, STATE.rgb01[idx], rgb_scale=STATE.scale,
            )
        except Exception as exc:
            return {"ok": False, "error": f"write failed: {exc}"}, 400
        return {"ok": True, "output": output, "points_updated": int(n)}, 200


# --------------------------------------------------------------------------
# HTTP plumbing
# --------------------------------------------------------------------------

class Handler(BaseHTTPRequestHandler):
    server_version = "cloud-inpaint-gui/0.1"

    def log_message(self, *a):  # keep the console clean
        pass

    def _reply(self, obj, code=200):
        data = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/" or self.path.startswith("/?"):
            html = PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)
        elif self.path == "/favicon.ico":
            self.send_response(204)
            self.end_headers()
        else:
            self._reply({"ok": False, "error": f"unknown GET {self.path}"}, 404)

    def do_POST(self):
        try:
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length) or b"{}")
        except Exception:
            self._reply({"ok": False, "error": "bad JSON body"}, 400)
            return
        route = {
            "/api/state": api_state,
            "/api/load": api_load,
            "/api/view": api_view,
            "/api/magic-wand": api_magic_wand,
            "/api/auto-detect": api_auto_detect,
            "/api/inpaint": api_inpaint,
            "/api/save": api_save,
        }.get(self.path)
        if route is None:
            self._reply({"ok": False, "error": f"unknown POST {self.path}"}, 404)
            return
        try:
            obj, code = route(body)
        except Exception as exc:  # surface unexpected errors as JSON
            obj, code = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}, 500
        self._reply(obj, code)


def make_server(port: int = 0, state: GuiState | None = None):
    """Build (server, actual_port). The server is NOT started."""
    global STATE
    if state is not None:
        STATE = state
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    return server, server.server_address[1]


def run_server(input_path=None, port=8765, open_browser=True):
    """Create the server, optionally open a browser, serve until Ctrl+C."""
    server, actual_port = make_server(port)
    url = f"http://127.0.0.1:{actual_port}/"
    if input_path:
        STATE.cloud_path = None
        try:
            meta = inspect_cloud(str(input_path))
            if not meta["has_rgb"]:
                raise ValueError("cloud has no RGB colors")
            STATE.cloud_path = str(input_path)
            STATE.total_points = meta["point_count"]
        except Exception as exc:
            print(f"warning: could not preload {input_path}: {exc}", file=sys.stderr)
    print(f"cloud-inpaint GUI at {url} (Ctrl+C to stop)")
    if open_browser:
        threading.Thread(target=lambda: webbrowser.open(url), daemon=True).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        if STATE.demo_dir:
            STATE.demo_dir.cleanup()


# --------------------------------------------------------------------------
# The single-page app (no external assets)
# --------------------------------------------------------------------------

PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>cloud-inpaint</title>
<style>
:root{
  --bg:#121418; --panel:#1b1e24; --panel2:#22262e; --line:#30343d;
  --text:#dfe2e8; --dim:#8d93a0; --accent:#4f9cff; --accent-h:#6eafff;
  --ok:#4fd18b; --warn:#ffb454; --danger:#ff6b6b; --mask:#ff4848;
}
*{box-sizing:border-box}
html,body{margin:0;height:100%}
body{background:var(--bg);color:var(--text);
  font:13px/1.45 system-ui,"Segoe UI",Roboto,sans-serif;display:grid;
  grid-template-columns:310px 1fr;grid-template-rows:auto 1fr auto;height:100vh;overflow:hidden}
header{grid-column:1/3;display:flex;align-items:center;gap:12px;padding:8px 14px;
  background:var(--panel);border-bottom:1px solid var(--line)}
header h1{font-size:15px;margin:0;font-weight:650;letter-spacing:.2px}
header h1 span{color:var(--accent)}
header .info{color:var(--dim);font-size:12px;flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
#side{background:var(--panel);border-right:1px solid var(--line);overflow-y:auto;padding:10px}
.step{border:1px solid var(--line);border-radius:10px;background:var(--panel2);
  padding:10px 12px;margin-bottom:10px;transition:opacity .15s}
.step.off{opacity:.45;pointer-events:none}
.step h2{font-size:13px;margin:0 0 8px;display:flex;align-items:center;gap:8px}
.step h2 .n{display:inline-grid;place-items:center;width:20px;height:20px;border-radius:50%;
  background:var(--line);font-size:11px}
.step.done h2 .n{background:var(--ok);color:#0b1a10}
.step.cur h2 .n{background:var(--accent);color:#fff}
.row{display:flex;gap:6px;align-items:center;margin:6px 0;flex-wrap:wrap}
.help{color:var(--dim);font-size:12px;margin:4px 0 6px}
button{background:#2d323c;color:var(--text);border:1px solid var(--line);
  border-radius:7px;padding:6px 10px;cursor:pointer;font:inherit}
button:hover{background:#383e4a}
button:disabled{opacity:.45;cursor:default}
button.primary{background:var(--accent);border-color:var(--accent);color:#fff;font-weight:600}
button.primary:hover{background:var(--accent-h)}
button.big{width:100%;padding:9px 10px;font-size:14px}
button.save{background:#1f6b45;border-color:#2c9c63;color:#fff;font-weight:600}
button.save:hover{background:#268556}
.tools{display:grid;grid-template-columns:1fr 1fr;gap:6px}
.tools button{display:flex;justify-content:space-between;align-items:center}
.tools button.active{background:var(--accent);border-color:var(--accent);color:#fff}
kbd{font:11px ui-monospace,Consolas,monospace;color:var(--dim);border:1px solid var(--line);
  border-radius:4px;padding:0 4px;background:#15171b}
.tools button.active kbd{color:#dfe9ff;border-color:#8fbfff;background:transparent}
.seg{display:flex;border:1px solid var(--line);border-radius:7px;overflow:hidden;width:100%}
.seg button{flex:1;border:0;border-radius:0;background:transparent}
.seg button.active{background:var(--accent);color:#fff}
input,select{background:#15171b;color:var(--text);border:1px solid var(--line);
  border-radius:6px;padding:6px 7px;font:inherit}
input[type=text]{width:100%}
input[type=number]{width:80px}
input[type=range]{flex:1;padding:0}
label{color:var(--dim);display:flex;gap:6px;align-items:center;white-space:nowrap}
details{margin-top:6px}
#s1.compact .big, #s1.compact .help{display:none}
summary{cursor:pointer;color:var(--dim);font-size:12px}
details[open] summary{margin-bottom:4px}
.callout{border-left:3px solid var(--warn);background:#2a2418;padding:6px 8px;border-radius:4px;
  font-size:12px;margin:6px 0;color:#f3dcb4}
.okmsg{color:var(--ok);font-size:12px;word-break:break-all}
.err{color:var(--danger)}
#wrap{position:relative;overflow:hidden;background:
  repeating-conic-gradient(#16181c 0% 25%, #131519 0% 50%) 0 0/24px 24px}
#screen{position:absolute;inset:0;width:100%;height:100%;touch-action:none}
#empty{position:absolute;inset:0;display:grid;place-items:center;pointer-events:none}
#empty .card{pointer-events:auto;max-width:520px;background:var(--panel);border:1px solid var(--line);
  border-radius:14px;padding:22px 26px;box-shadow:0 20px 60px rgba(0,0,0,.45)}
#empty h3{margin:0 0 6px;font-size:18px}
#empty p{color:var(--dim);margin:6px 0 14px}
#empty ol{color:var(--text);padding-left:20px;margin:0 0 16px}
#empty li{margin:3px 0}
#busy{position:absolute;inset:0;display:none;place-items:center;background:rgba(10,12,15,.55);z-index:5}
#busy.on{display:grid}
#busy div{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:12px 18px;
  display:flex;gap:10px;align-items:center}
.spin{width:16px;height:16px;border:2px solid var(--line);border-top-color:var(--accent);
  border-radius:50%;animation:sp 0.8s linear infinite}
@keyframes sp{to{transform:rotate(360deg)}}
#zoombar{position:absolute;right:12px;bottom:12px;display:flex;gap:4px;align-items:center;
  background:rgba(27,30,36,.92);border:1px solid var(--line);border-radius:8px;padding:4px}
#zoombar button{padding:3px 8px}
#zoomPct{min-width:48px;text-align:center;color:var(--dim);font-size:12px}
#toast{position:absolute;left:50%;top:12px;transform:translateX(-50%);max-width:80%;
  background:rgba(27,30,36,.95);border:1px solid var(--line);border-radius:8px;padding:7px 12px;
  display:none;z-index:4}
#toast.on{display:block}
#toast.err{border-color:var(--danger);color:#ffd0d0}
footer{grid-column:1/3;display:flex;gap:18px;padding:5px 14px;background:var(--panel);
  border-top:1px solid var(--line);color:var(--dim);font-size:12px;flex-wrap:wrap}
footer b{color:var(--text);font-weight:600}
</style>
</head>
<body>
<header>
  <h1>cloud<span>-</span>inpaint</h1>
  <span class="info" id="fileInfo">Remove colour ghosts (people, vehicles) from colourised point clouds. Geometry is never touched.</span>
  <button id="btnHelp" title="keyboard shortcuts">? Shortcuts</button>
</header>

<aside id="side">
  <section class="step cur" id="s1">
    <h2><span class="n">1</span>Open a scan</h2>
    <button class="primary big" id="btnDemo">Try the demo scan</button>
    <div class="help" style="margin-top:8px">or open your own colourised .las / .laz (path on this PC):</div>
    <div class="row"><input type="text" id="lazPath" placeholder="C:\scans\site.laz"></div>
    <div class="row"><button id="btnOpen">Open</button></div>
    <details id="viewOpts">
      <summary>View settings</summary>
      <div class="row"><label>Look at
        <select id="mode">
          <option value="plane:auto">Best-fit plane (walls)</option>
          <option value="plane:xy">Top-down (ground, roads)</option>
          <option value="plane:xz">Front, X-Z plane</option>
          <option value="plane:yz">Side, Y-Z plane</option>
          <option value="spherical">Panorama from scanner</option>
        </select></label></div>
      <div class="row"><label>Pixel size <input type="number" id="pixelSize" value="0.02" step="0.005" min="0.001"></label>
        <span class="help" id="pxUnit">m</span></div>
      <div class="row" id="originRow" style="display:none"><label style="width:100%">Scanner XYZ
        <input type="text" id="originXYZ" placeholder="2000 1994 101.5"></label></div>
      <div class="row"><button id="btnView">Re-render</button></div>
    </details>
  </section>

  <section class="step off" id="s2">
    <h2><span class="n">2</span>Mark the ghost</h2>
    <div id="overviewNote" class="callout" style="display:none"></div>
    <div class="tools">
      <button class="tool active" data-tool="lasso">Lasso <kbd>L</kbd></button>
      <button class="tool" data-tool="brush">Brush <kbd>B</kbd></button>
      <button class="tool" data-tool="wand">Magic wand <kbd>W</kbd></button>
      <button class="tool" data-tool="eraser">Eraser <kbd>E</kbd></button>
      <button class="tool" data-tool="region" id="tRegion" style="display:none;grid-column:1/3">Zoom into region <kbd>R</kbd></button>
    </div>
    <div class="help" id="toolHelp"></div>
    <div class="row" id="brushRow" style="display:none"><label style="flex:1">Size <input type="range" id="brushSize" min="2" max="120" value="24"></label></div>
    <div class="row" id="tolRow" style="display:none"><label style="flex:1">Tolerance <input type="range" id="tolerance" min="1" max="100" value="30"></label></div>
    <div class="row"><label style="flex:1" title="grow the mask outward so ghost edges are fully covered">Grow mask <input type="range" id="grow" min="0" max="10" value="2"></label><span id="growV" class="help">2 px</span></div>
    <div class="row">
      <button id="btnUndo" title="Ctrl+Z">Undo</button>
      <button id="btnClear">Clear</button>
      <label style="margin-left:auto"><input type="checkbox" id="showMask" checked> show mask <kbd>M</kbd></label>
    </div>
    <details>
      <summary>Advanced</summary>
      <div class="row"><button id="btnAuto" title="find saturated colour blobs (hi-vis etc.) automatically">Auto-detect bright blobs</button></div>
      <div class="row"><label>Fill style
        <select id="method">
          <option value="auto">Clone nearby texture (best)</option>
          <option value="smooth">Smooth blend</option>
        </select></label></div>
    </details>
  </section>

  <section class="step off" id="s3">
    <h2><span class="n">3</span>Remove it</h2>
    <button class="primary big" id="btnInpaint">Remove ghost <kbd style="color:#dfe9ff;border-color:#8fbfff">Enter</kbd></button>
    <div class="help" id="removeHelp">Fills the marked area from the surrounding surface.</div>
    <div class="seg" id="cmp" style="display:none">
      <button data-cmp="before">Before</button>
      <button data-cmp="split" class="active">Split</button>
      <button data-cmp="after">After</button>
    </div>
  </section>

  <section class="step off" id="s4">
    <h2><span class="n">4</span>Save</h2>
    <div class="help">Writes a copy. Only the colours of the marked points change.</div>
    <div class="row"><input type="text" id="savePath" placeholder="C:\scans\site_cleaned.laz"></div>
    <div class="row"><button class="save big" id="btnSave">Save cleaned LAZ</button></div>
    <div id="saveMsg" class="okmsg"></div>
  </section>
</aside>

<main id="wrap">
  <canvas id="screen"></canvas>
  <div id="empty"><div class="card">
    <h3>Remove ghosts from a point cloud</h3>
    <p>When someone walks past during a scan's photo pass, their colours get painted onto the wall or ground behind them. This tool repaints just those points from the surface around them. XYZ and every other point stay identical.</p>
    <ol>
      <li><b>Open</b> a scan, or try the demo (a brick wall with a hi-vis worker and a red motion smear).</li>
      <li><b>Lasso</b> loosely around a ghost. It doesn't need to be tight.</li>
      <li><b>Remove</b>, then drag the split line to compare.</li>
      <li><b>Save</b> a cleaned copy.</li>
    </ol>
    <button class="primary big" id="btnDemo2">Try the demo scan</button>
  </div></div>
  <div id="busy"><div><span class="spin"></span><span id="busyMsg">Working...</span></div></div>
  <div id="toast"></div>
  <div id="zoombar" style="display:none">
    <button id="zOut" title="zoom out (-)">&minus;</button><span id="zoomPct">100%</span>
    <button id="zIn" title="zoom in (+)">+</button><button id="zFit" title="fit to window (F)">Fit</button>
  </div>
</main>

<footer>
  <span id="stFile">no cloud</span><span id="stGrid"></span><span id="stPx"></span>
  <span id="stPts"></span><span id="stMask"></span>
  <span style="margin-left:auto">wheel = zoom &middot; right-drag or Space+drag = pan</span>
</footer>

<script>
"use strict";
const $ = id => document.getElementById(id);
const screen = $("screen"), ctx = screen.getContext("2d");

// ---- state -------------------------------------------------------------------
let viewW = 0, viewH = 0;
let beforeImg = null, afterImg = null;
const maskCanvas = document.createElement("canvas");
let maskCtx = null;
let tool = "lasso", cmp = "split", dividerX = 0;
let zs = 1, ox = 0, oy = 0;                 // view -> screen: s = o + p*zs
let drag = null;                            // {kind, ...}
let lasso = [];
let mouse = null, spaceDown = false;
let undoStack = [];
let stats = null, loaded = false, resultStale = false, hasResult = false;
const dpr = () => window.devicePixelRatio || 1;

const TOOL_HELP = {
  lasso: "Drag a loop around the ghost. Hold <kbd>Alt</kbd> to cut out instead.",
  brush: "Paint over the ghost. <kbd>[</kbd> <kbd>]</kbd> change size.",
  wand: "Click a colour patch of the ghost (vest, legs, ...) to select it. Raise tolerance to grab more.",
  eraser: "Paint to remove parts of the mask.",
  region: "Drag a box to load that area at full resolution.",
};

// ---- helpers -----------------------------------------------------------------
function postJSON(url, obj){
  return fetch(url, {method:"POST", headers:{"Content-Type":"application/json"},
                     body: JSON.stringify(obj)}).then(r => r.json())
    .catch(e => ({ok:false, error:String(e)}));
}
async function call(url, obj, msg){
  busy(msg);
  try { return await postJSON(url, obj); } finally { busy(null); }
}
function busy(msg){
  $("busy").classList.toggle("on", !!msg);
  if (msg) $("busyMsg").textContent = msg;
}
let toastTimer = null;
function toast(msg, isErr, ms){
  const t = $("toast");
  t.innerHTML = msg; t.classList.toggle("err", !!isErr); t.classList.add("on");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => t.classList.remove("on"), ms || (isErr ? 6000 : 3500));
}
function pngImg(b64){
  return new Promise((res, rej) => {
    const im = new Image(); im.onload = () => res(im); im.onerror = rej;
    im.src = "data:image/png;base64," + b64;
  });
}
function maskB64(){ return maskCanvas.toDataURL("image/png").split(",")[1]; }
function maskPixels(){
  if (!maskCtx) return 0;
  const d = maskCtx.getImageData(0, 0, viewW, viewH).data;
  let n = 0; for (let i = 3; i < d.length; i += 4) if (d[i] > 127) n++;
  return n;
}
function setStep(n){
  // steps <= n enabled; n is the current one
  for (let i = 1; i <= 4; i++){
    const s = $("s" + i);
    s.classList.toggle("off", i > n);
    s.classList.toggle("cur", i === n);
    s.classList.toggle("done", i < n);
  }
}
function refreshSteps(){
  if (!loaded){ setStep(1); return; }
  const px = maskPixels();
  $("stMask").innerHTML = "mask: <b>" + px.toLocaleString() + "</b> px";
  if (stats && stats.is_overview){ setStep(2); $("s3").classList.add("off"); return; }
  if (hasResult && !resultStale) setStep(4);
  else if (px > 0) setStep(3);
  else setStep(2);
  $("removeHelp").innerHTML = resultStale && hasResult
    ? "<span style='color:var(--warn)'>Mask changed. Press Remove again to update.</span>"
    : "Fills the marked area from the surrounding surface.";
}

// ---- viewport ----------------------------------------------------------------
function resizeCanvas(){
  const r = $("wrap").getBoundingClientRect();
  screen.width = Math.round(r.width * dpr()); screen.height = Math.round(r.height * dpr());
  draw();
}
function fit(){
  if (!viewW) return;
  const r = $("wrap").getBoundingClientRect();
  zs = Math.min((r.width - 40) / viewW, (r.height - 40) / viewH);
  zs = Math.max(zs, 0.02);
  ox = (r.width - viewW * zs) / 2; oy = (r.height - viewH * zs) / 2;
  draw();
}
function zoomAt(f, sx, sy){
  const nz = Math.min(64, Math.max(0.02, zs * f));
  ox = sx - (sx - ox) * nz / zs; oy = sy - (sy - oy) * nz / zs; zs = nz; draw();
}
function toView(e){
  const r = screen.getBoundingClientRect();
  const sx = e.clientX - r.left, sy = e.clientY - r.top;
  return {x: (sx - ox) / zs, y: (sy - oy) / zs, sx, sy};
}
window.addEventListener("resize", resizeCanvas);

function draw(){
  const d = dpr();
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.clearRect(0, 0, screen.width, screen.height);
  if (!beforeImg) return;
  ctx.setTransform(d * zs, 0, 0, d * zs, d * ox, d * oy);
  ctx.imageSmoothingEnabled = zs < 1;
  const showAfter = afterImg && hasResult;
  const base = showAfter && cmp === "after" ? afterImg : beforeImg;
  ctx.drawImage(base, 0, 0);
  if (showAfter && cmp === "split"){
    ctx.save(); ctx.beginPath(); ctx.rect(dividerX, 0, viewW - dividerX, viewH); ctx.clip();
    ctx.drawImage(afterImg, 0, 0); ctx.restore();
  }
  if ($("showMask").checked && maskCtx && !(showAfter && cmp === "after")){
    // mask only over the "before" side, so it never tints the result
    ctx.save(); ctx.globalAlpha = 0.5;
    if (showAfter && cmp === "split"){ ctx.beginPath(); ctx.rect(0, 0, dividerX, viewH); ctx.clip(); }
    ctx.drawImage(maskCanvas, 0, 0); ctx.restore();
  }
  // screen-space overlays
  ctx.setTransform(d, 0, 0, d, 0, 0);
  if (showAfter && cmp === "split"){
    const x = ox + dividerX * zs;
    ctx.strokeStyle = "#fff"; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.moveTo(x, oy); ctx.lineTo(x, oy + viewH * zs); ctx.stroke();
    ctx.fillStyle = "#fff"; ctx.beginPath(); ctx.arc(x, oy + viewH * zs / 2, 9, 0, 7); ctx.fill();
    ctx.fillStyle = "#222"; ctx.font = "bold 11px system-ui"; ctx.textAlign = "center";
    ctx.fillText("\u2194", x, oy + viewH * zs / 2 + 4);
    ctx.font = "11px system-ui"; ctx.fillStyle = "rgba(255,255,255,.85)";
    ctx.textAlign = "right"; ctx.fillText("before", x - 8, oy + 14);
    ctx.textAlign = "left"; ctx.fillText("after", x + 8, oy + 14);
  }
  if (lasso.length > 1){
    ctx.strokeStyle = drag && drag.cut ? "#ffd04f" : "#ff6b6b"; ctx.lineWidth = 1.5;
    ctx.setLineDash([6, 4]); ctx.beginPath();
    lasso.forEach((p, i) => { const X = ox + p.x * zs, Y = oy + p.y * zs; i ? ctx.lineTo(X, Y) : ctx.moveTo(X, Y); });
    ctx.closePath(); ctx.stroke(); ctx.setLineDash([]);
  }
  if (drag && drag.kind === "region" && drag.end){
    const a = drag.start, b = drag.end;
    ctx.strokeStyle = "#4f9cff"; ctx.setLineDash([5, 4]); ctx.lineWidth = 1.5;
    ctx.strokeRect(ox + Math.min(a.x, b.x) * zs, oy + Math.min(a.y, b.y) * zs,
                   Math.abs(b.x - a.x) * zs, Math.abs(b.y - a.y) * zs);
    ctx.setLineDash([]);
  }
  if (mouse && (tool === "brush" || tool === "eraser") && !panning()){
    const r = (parseInt($("brushSize").value) / 2) * zs;
    ctx.strokeStyle = tool === "eraser" ? "#ffd04f" : "#fff"; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.arc(mouse.sx, mouse.sy, Math.max(r, 2), 0, 7); ctx.stroke();
  }
  $("zoomPct").textContent = Math.round(zs * 100) + "%";
}
function panning(){ return drag && drag.kind === "pan"; }

// ---- loading -----------------------------------------------------------------
function modeBody(){
  const [m, plane] = $("mode").value.split(":");
  const body = {mode: m, plane: plane || "auto",
                pixel_size: parseFloat($("pixelSize").value) || 0.02};
  if (m === "spherical"){
    const o = $("originXYZ").value.trim().split(/[\s,]+/).map(Number);
    if (o.length === 3 && o.every(v => !isNaN(v))) body.origin = o;
  }
  return body;
}

async function loadView(body, msg){
  const r = await call("/api/view", body, msg || "Rendering view...");
  if (!r.ok){ toast(r.error, true); return false; }
  stats = r.stats;
  beforeImg = await pngImg(r.png);
  afterImg = null; hasResult = false; resultStale = false;
  viewW = stats.width; viewH = stats.height; dividerX = viewW / 2;
  maskCanvas.width = viewW; maskCanvas.height = viewH;
  maskCtx = maskCanvas.getContext("2d", {willReadFrequently: true});
  undoStack = []; lasso = [];
  loaded = true;
  $("s1").classList.add("compact");
  $("empty").style.display = "none"; $("zoombar").style.display = "flex";
  $("cmp").style.display = "none";
  $("stFile").innerHTML = "points: <b>" + stats.total_points.toLocaleString() + "</b>";
  $("stGrid").innerHTML = "view: <b>" + viewW + "&times;" + viewH + "</b>";
  $("stPx").innerHTML = "pixel: <b>" + (+stats.effective_pixel_size.toPrecision(3)) + "</b>"
    + ($("mode").value === "spherical" ? "&deg;" : " m") + (stats.bbox_xy ? " (region)" : "");
  $("stPts").innerHTML = "in view: <b>" + stats.view_points.toLocaleString() + "</b>";
  const ov = stats.is_overview;
  $("tRegion").style.display = (ov || stats.bbox_xy) ? "" : "none";
  $("overviewNote").style.display = ov ? "" : "none";
  if (ov){
    $("overviewNote").innerHTML = "This cloud is large, so you're looking at a preview (every "
      + stats.overview_stride + "th point). Use <b>Zoom into region</b> and drag a box around the "
      + "ghost to edit it at full resolution.";
    setTool("region");
  } else if (stats.bbox_xy){
    $("overviewNote").style.display = "";
    $("overviewNote").innerHTML = "Editing a region at full resolution. "
      + "<a href='#' id='backAll' style='color:#9cc7ff'>Back to whole cloud</a>";
    $("backAll").onclick = ev => { ev.preventDefault(); loadView(modeBody(), "Loading overview..."); };
    if (tool === "region") setTool("lasso");
  } else if (tool === "region") setTool("lasso");
  fit(); refreshSteps();
  return true;
}

async function loadCloud(body){
  const r = await call("/api/load", body, body.demo ? "Building demo scan..." : "Opening cloud...");
  if (!r.ok){ toast(r.error, true); return; }
  $("fileInfo").textContent = (r.demo ? "Demo: brick facade" : r.path) + "  \u00b7  "
    + r.meta.point_count.toLocaleString() + " points";
  if (r.suggested_pixel_size && $("mode").value !== "spherical")
    $("pixelSize").value = r.suggested_pixel_size;
  if (r.suggested_output) $("savePath").value = r.suggested_output;
  $("saveMsg").textContent = "";
  const ok = await loadView(modeBody(), "Rendering view...");
  if (ok && r.demo)
    toast("Demo loaded. Drag a <b>lasso</b> loosely around the hi-vis worker, then press <b>Remove ghost</b>.", false, 9000);
}

$("btnDemo").onclick = $("btnDemo2").onclick = () => loadCloud({demo: true});
$("btnOpen").onclick = () => {
  const p = $("lazPath").value.trim().replace(/^"|"$/g, "");
  if (p) loadCloud({path: p}); else toast("Type the path of a .las/.laz file first", true);
};
$("lazPath").addEventListener("keydown", e => { if (e.key === "Enter") $("btnOpen").click(); });
$("btnView").onclick = () => { if (loaded) loadView(modeBody()); };
$("mode").onchange = () => {
  const sph = $("mode").value === "spherical";
  $("originRow").style.display = sph ? "" : "none";
  $("pxUnit").textContent = sph ? "degrees" : "m";
  $("pixelSize").value = sph ? 0.1 : 0.02;
};

// ---- tools -------------------------------------------------------------------
function setTool(t){
  tool = t;
  document.querySelectorAll(".tool").forEach(b => b.classList.toggle("active", b.dataset.tool === t));
  $("toolHelp").innerHTML = TOOL_HELP[t] || "";
  $("brushRow").style.display = (t === "brush" || t === "eraser") ? "" : "none";
  $("tolRow").style.display = t === "wand" ? "" : "none";
  screen.style.cursor = t === "wand" ? "pointer" : (t === "brush" || t === "eraser") ? "none" : "crosshair";
  draw();
}
document.querySelectorAll(".tool").forEach(b => b.onclick = () => setTool(b.dataset.tool));
setTool("lasso");
$("grow").oninput = () => { $("growV").textContent = $("grow").value + " px"; maskChanged(); };
$("showMask").onchange = draw;
$("method").onchange = maskChanged;
document.querySelectorAll("#cmp button").forEach(b => b.onclick = () => setCmp(b.dataset.cmp));
function setCmp(c){
  cmp = c;
  document.querySelectorAll("#cmp button").forEach(b => b.classList.toggle("active", b.dataset.cmp === c));
  draw();
}

function pushUndo(){
  if (!maskCtx) return;
  undoStack.push(maskCtx.getImageData(0, 0, viewW, viewH));
  if (undoStack.length > 40) undoStack.shift();
}
function maskChanged(){ if (hasResult) resultStale = true; refreshSteps(); draw(); }
$("btnUndo").onclick = () => {
  const im = undoStack.pop();
  if (im && maskCtx){ maskCtx.putImageData(im, 0, 0); maskChanged(); }
};
$("btnClear").onclick = () => {
  if (!maskCtx) return;
  pushUndo(); maskCtx.clearRect(0, 0, viewW, viewH); maskChanged();
};

async function pasteMask(pngB64){
  const src = await pngImg(pngB64);
  const t = document.createElement("canvas"); t.width = viewW; t.height = viewH;
  const tc = t.getContext("2d"); tc.drawImage(src, 0, 0);
  tc.globalCompositeOperation = "source-in"; tc.fillStyle = "#ff4848"; tc.fillRect(0, 0, viewW, viewH);
  maskCtx.drawImage(t, 0, 0);
}

$("btnAuto").onclick = async () => {
  if (!loaded) return;
  const r = await call("/api/auto-detect", {threshold: null, dilate: 0}, "Looking for colour blobs...");
  if (!r.ok){ toast(r.error, true); return; }
  pushUndo(); await pasteMask(r.png); maskChanged();
  toast("Auto-detect marked " + r.pixels.toLocaleString() + " px. Check it: it can catch real objects too (use the Eraser).");
};

async function doInpaint(){
  if (!loaded) return;
  if (stats.is_overview){ toast("Zoom into a region first (this is a preview of a large cloud)", true); return; }
  if (!maskPixels()){ toast("Mark the ghost first: lasso around it", true); return; }
  const r = await call("/api/inpaint",
    {mask_png: maskB64(), grow: +$("grow").value, method: $("method").value}, "Removing...");
  if (!r.ok){ toast(r.error, true); return; }
  afterImg = await pngImg(r.after_png);
  hasResult = true; resultStale = false;
  $("cmp").style.display = "flex"; setCmp("split");
  if (dividerX <= 0 || dividerX >= viewW) dividerX = viewW / 2;
  refreshSteps(); draw();
  toast("Recoloured " + r.stats.masked_points.toLocaleString() + " points. Drag the white line to compare. "
    + "Not happy? Adjust the mask and press Remove again.");
}
$("btnInpaint").onclick = doInpaint;

$("btnSave").onclick = async () => {
  if (!loaded) return;
  const out = $("savePath").value.trim().replace(/^"|"$/g, "");
  if (!out){ toast("Enter an output path", true); return; }
  const r = await call("/api/save",
    {mask_png: maskB64(), output: out, grow: +$("grow").value, method: $("method").value},
    "Writing " + out + " ...");
  if (!r.ok){ toast(r.error, true); $("saveMsg").innerHTML = "<span class='err'>" + r.error + "</span>"; return; }
  $("saveMsg").textContent = "Saved " + r.points_updated.toLocaleString() + " recoloured points to " + r.output;
  toast("Saved " + r.output);
};

// ---- pointer -----------------------------------------------------------------
function strokeTo(p){
  const size = parseInt($("brushSize").value) || 24;
  maskCtx.lineCap = "round"; maskCtx.lineJoin = "round"; maskCtx.lineWidth = size;
  maskCtx.globalCompositeOperation = tool === "eraser" ? "destination-out" : "source-over";
  maskCtx.strokeStyle = "#ff4848";
  maskCtx.beginPath(); maskCtx.moveTo(drag.last.x, drag.last.y); maskCtx.lineTo(p.x, p.y); maskCtx.stroke();
  maskCtx.globalCompositeOperation = "source-over";
  drag.last = p;
}
function nearDivider(p){
  return afterImg && hasResult && cmp === "split" && Math.abs(p.sx - (ox + dividerX * zs)) < 10;
}

screen.addEventListener("contextmenu", e => e.preventDefault());
screen.addEventListener("pointerdown", e => {
  if (!loaded) return;
  const p = toView(e);
  screen.setPointerCapture(e.pointerId);
  if (e.button === 1 || e.button === 2 || spaceDown){
    drag = {kind: "pan", sx: p.sx, sy: p.sy, ox, oy}; screen.style.cursor = "grabbing"; return;
  }
  if (e.button !== 0) return;
  if (nearDivider(p)){ drag = {kind: "divider"}; return; }
  if (tool === "brush" || tool === "eraser"){
    pushUndo(); drag = {kind: "stroke", last: p}; strokeTo({x: p.x + 0.01, y: p.y + 0.01}); draw();
  } else if (tool === "lasso"){
    drag = {kind: "lasso", cut: e.altKey}; lasso = [p];
  } else if (tool === "region"){
    drag = {kind: "region", start: p, end: null};
  } else if (tool === "wand"){
    wand(p);
  }
});
screen.addEventListener("pointermove", e => {
  if (!loaded) return;
  const p = toView(e); mouse = p;
  if (!drag){
    screen.style.cursor = nearDivider(p) ? "col-resize"
      : spaceDown ? "grab" : (tool === "wand" ? "pointer" : (tool === "brush" || tool === "eraser") ? "none" : "crosshair");
    if (tool === "brush" || tool === "eraser") draw();
    return;
  }
  if (drag.kind === "pan"){ ox = drag.ox + p.sx - drag.sx; oy = drag.oy + p.sy - drag.sy; draw(); }
  else if (drag.kind === "divider"){ dividerX = Math.max(0, Math.min(viewW, p.x)); draw(); }
  else if (drag.kind === "stroke"){ strokeTo(p); draw(); }
  else if (drag.kind === "lasso"){
    const l = lasso[lasso.length - 1];
    if (Math.hypot((p.x - l.x) * zs, (p.y - l.y) * zs) > 2){ lasso.push(p); draw(); }
  }
  else if (drag.kind === "region"){ drag.end = p; draw(); }
});
screen.addEventListener("pointerup", async () => {
  if (!drag) return;
  const d = drag; drag = null;
  if (d.kind === "pan"){ setTool(tool); return; }
  if (d.kind === "stroke"){ maskChanged(); return; }
  if (d.kind === "lasso"){
    if (lasso.length > 2){
      pushUndo();
      maskCtx.globalCompositeOperation = d.cut ? "destination-out" : "source-over";
      maskCtx.fillStyle = "#ff4848"; maskCtx.beginPath();
      lasso.forEach((q, i) => i ? maskCtx.lineTo(q.x, q.y) : maskCtx.moveTo(q.x, q.y));
      maskCtx.closePath(); maskCtx.fill();
      maskCtx.globalCompositeOperation = "source-over";
    }
    lasso = []; maskChanged(); return;
  }
  if (d.kind === "region" && d.end){
    const u0 = Math.round(Math.min(d.start.x, d.end.x)), v0 = Math.round(Math.min(d.start.y, d.end.y));
    const u1 = Math.round(Math.max(d.start.x, d.end.x)), v1 = Math.round(Math.max(d.start.y, d.end.y));
    draw();
    if (u1 - u0 < 3 || v1 - v0 < 3) return;
    const body = modeBody(); body.roi_pixels = [u0, v0, u1, v1];
    await loadView(body, "Loading region at full resolution...");
  }
  draw();
});
screen.addEventListener("pointerleave", () => { mouse = null; if (!drag) draw(); });
screen.addEventListener("wheel", e => {
  if (!loaded) return;
  e.preventDefault();
  const p = toView(e);
  zoomAt(Math.exp(-e.deltaY * 0.0015), p.sx, p.sy);
}, {passive: false});

async function wand(p){
  const r = await postJSON("/api/magic-wand",
    {u: Math.floor(p.x), v: Math.floor(p.y), tolerance: parseInt($("tolerance").value) || 30});
  if (!r.ok){ toast(r.error, true); return; }
  pushUndo(); await pasteMask(r.png); maskChanged();
  toast("Selected " + r.pixels.toLocaleString() + " px. Click more patches to add them.");
}

$("zIn").onclick = () => { const r = $("wrap").getBoundingClientRect(); zoomAt(1.25, r.width / 2, r.height / 2); };
$("zOut").onclick = () => { const r = $("wrap").getBoundingClientRect(); zoomAt(0.8, r.width / 2, r.height / 2); };
$("zFit").onclick = fit;

// ---- keyboard ----------------------------------------------------------------
const KEYS = {l: "lasso", b: "brush", w: "wand", e: "eraser", r: "region"};
window.addEventListener("keydown", e => {
  if (e.target.tagName === "INPUT" || e.target.tagName === "SELECT") return;
  if (e.code === "Space"){ spaceDown = true; e.preventDefault(); return; }
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z"){ $("btnUndo").click(); e.preventDefault(); return; }
  const k = e.key.toLowerCase();
  if (KEYS[k] && (k !== "r" || $("tRegion").style.display !== "none")) setTool(KEYS[k]);
  else if (k === "enter") doInpaint();
  else if (k === "m"){ $("showMask").checked = !$("showMask").checked; draw(); }
  else if (k === "f") fit();
  else if (k === "c" && hasResult) setCmp(cmp === "before" ? "split" : cmp === "split" ? "after" : "before");
  else if (k === "+" || k === "="){ $("zIn").click(); }
  else if (k === "-"){ $("zOut").click(); }
  else if (k === "[" || k === "]"){
    const s = $("brushSize"); s.value = Math.max(2, Math.min(120, +s.value + (k === "]" ? 4 : -4))); draw();
  }
});
window.addEventListener("keyup", e => { if (e.code === "Space") spaceDown = false; });
$("btnHelp").onclick = () => toast(
  "<b>L</b> lasso &nbsp; <b>B</b> brush &nbsp; <b>W</b> wand &nbsp; <b>E</b> eraser &nbsp; <b>Alt</b>+lasso cut &nbsp; "
  + "<b>[ ]</b> brush size<br><b>Enter</b> remove &nbsp; <b>C</b> before/split/after &nbsp; <b>M</b> mask &nbsp; "
  + "<b>Ctrl+Z</b> undo<br>wheel zoom &nbsp; <b>F</b> fit &nbsp; right-drag or <b>Space</b>+drag pan", false, 9000);

resizeCanvas();
// a cloud passed on the command line is opened right away
postJSON("/api/state", {}).then(r => {
  if (r && r.ok && r.path){ $("lazPath").value = r.path; loadCloud({path: r.path}); }
});
</script>
</body>
</html>
"""
