"""Interactive browser GUI for cloud-inpaint.

A stdlib-only ThreadingHTTPServer serving a single self-contained dark-mode
HTML5 Canvas app (no external CDNs) plus a JSON API:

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

from .demo import build_demo_cloud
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
    corners = [
        view.pixel_to_world(int(min(u0, u1)), int(min(v0, v1))),
        view.pixel_to_world(int(max(u0, u1)), int(max(v0, v1))),
    ]
    us = [c[0] for c in corners]
    vs = [c[1] for c in corners]
    e1 = np.asarray(view.params["e1"])
    e2 = np.asarray(view.params["e2"])
    c0 = np.asarray(view.params["centroid"])
    pts = [c0 + us[i] * e1 + vs[i] * e2 for i in (0, 1)]
    xs = [float(p[0]) for p in pts]
    ys = [float(p[1]) for p in pts]
    m = 2 * view.pixel_size
    return [min(xs) - m, min(ys) - m, max(xs) + m, max(ys) + m]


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
        return {"ok": True, "path": path, "demo": demo, "meta": meta}, 200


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


def _apply_mask(mask: np.ndarray):
    """Shared by inpaint + save: inpaint the mask onto the pristine colors."""
    view = STATE.view
    idx = view.masked_points(mask)
    if idx.size == 0:
        return idx, None
    STATE.rgb01 = STATE.rgb01_orig.copy()
    filled = inpaint_image(view.image, mask, known=view.occupied,
                           rng=np.random.default_rng(0))
    new01 = filled[view.rows[idx], view.cols[idx]]
    STATE.rgb01[idx] = new01
    return idx, filled


def api_inpaint(body: dict) -> tuple[dict, int]:
    with STATE.lock:
        if STATE.view is None:
            return {"ok": False, "error": "no view rendered"}, 400
        try:
            mask = _b64_png_to_bool_mask(body.get("mask_png", ""), STATE.view.height, STATE.view.width)
        except Exception as exc:
            return {"ok": False, "error": str(exc)}, 400
        idx, filled = _apply_mask(mask)
        if idx.size == 0:
            return {"ok": False, "error": "the mask covers no points"}, 400
        after_png = _png_b64(image_to_u8(filled, STATE.view.occupied))
        return {
            "ok": True,
            "after_png": after_png,
            "stats": {
                "masked_points": int(idx.size),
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
            mask = _b64_png_to_bool_mask(body.get("mask_png", ""), STATE.view.height, STATE.view.width)
        except Exception as exc:
            return {"ok": False, "error": str(exc)}, 400
        idx, _ = _apply_mask(mask)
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
  --bg:#14161a; --panel:#1d2026; --panel2:#242830; --line:#33363e;
  --text:#d7dae0; --dim:#8b909b; --accent:#4f9cff; --accent2:#ffb454;
  --danger:#ff6b6b;
}
*{box-sizing:border-box}
html,body{margin:0;height:100%}
body{background:var(--bg);color:var(--text);
  font:13px/1.45 system-ui,Segoe UI,Roboto,sans-serif;display:flex;
  flex-direction:column;overflow:hidden}
header{display:flex;align-items:baseline;gap:10px;padding:8px 14px;
  background:var(--panel);border-bottom:1px solid var(--line)}
header h1{font-size:15px;margin:0;font-weight:600}
header .info{color:var(--dim);font-size:12px}
#toolbar{display:flex;flex-wrap:wrap;gap:6px;align-items:center;
  padding:8px 10px;background:var(--panel2);border-bottom:1px solid var(--line)}
#toolbar .grp{display:flex;gap:6px;align-items:center;
  padding:4px 8px;border:1px solid var(--line);border-radius:8px;background:var(--panel)}
button{background:#2e333d;color:var(--text);border:1px solid var(--line);
  border-radius:6px;padding:5px 10px;cursor:pointer;font:inherit}
button:hover{background:#3a4150}
button.active{background:var(--accent);border-color:var(--accent);color:#fff}
button.primary{background:var(--accent);border-color:var(--accent);color:#fff;font-weight:600}
button.primary:hover{background:#6db0ff}
button.warn{background:#7a4a1f;border-color:var(--accent2)}
input,select{background:#171a1f;color:var(--text);border:1px solid var(--line);
  border-radius:6px;padding:5px 7px;font:inherit}
input[type=number]{width:78px}
input[type=text]{width:200px}
input[type=range]{width:110px;padding:0}
label{color:var(--dim);display:flex;gap:5px;align-items:center;white-space:nowrap}
#wrap{flex:1;display:flex;align-items:center;justify-content:center;
  overflow:auto;position:relative;background:var(--bg)}
canvas{box-shadow:0 0 0 1px var(--line), 0 12px 40px rgba(0,0,0,.5);
  touch-action:none;cursor:crosshair}
#status{display:flex;gap:16px;padding:6px 14px;background:var(--panel);
  border-top:1px solid var(--line);color:var(--dim);font-size:12px;flex-wrap:wrap}
#status b{color:var(--text);font-weight:600}
#hint{color:var(--accent2)}
</style>
</head>
<body>
<header>
  <h1>cloud-inpaint</h1>
  <span class="info" id="fileInfo">no cloud loaded</span>
</header>

<div id="toolbar">
  <div class="grp">
    <button id="btnDemo">Load Demo</button>
    <input type="text" id="lazPath" placeholder="C:\path\to\cloud.laz">
    <button id="btnOpen">Open LAZ</button>
  </div>
  <div class="grp">
    <select id="mode">
      <option value="plane:auto">Plane: auto</option>
      <option value="plane:xy">Top-down XY</option>
      <option value="plane:xz">Plane XZ</option>
      <option value="plane:yz">Plane YZ</option>
      <option value="spherical">Spherical</option>
    </select>
    <label>px size <input type="number" id="pixelSize" value="0.02" step="0.01" min="0.001"></label>
    <label id="originGrp" style="display:none">origin
      <input type="text" id="originXYZ" placeholder="2000 1994 101.5" size="14"></label>
    <button id="btnView">Render View</button>
  </div>
  <div class="grp">
    <button class="tool active" id="tBrush" title="paint the removal mask">Brush</button>
    <button class="tool" id="tEraser">Eraser</button>
    <button class="tool" id="tWand" title="click a color blob to select it">Magic Wand</button>
    <button class="tool" id="tZoom" title="drag a box to zoom into that region">Zoom Box</button>
    <label>size <input type="range" id="brushSize" min="1" max="80" value="18"></label>
    <label>tolerance <input type="range" id="tolerance" min="1" max="100" value="30"></label>
    <label>dilate <input type="number" id="dilate" min="0" max="30" value="3" style="width:48px"></label>
  </div>
  <div class="grp">
    <button id="btnAuto">Auto-Detect</button>
    <button id="btnUndo">Undo</button>
    <button id="btnClear">Clear Mask</button>
    <button id="btnInpaint" class="primary">Inpaint</button>
    <button id="btnResetZoom" title="back to the full-cloud view">Reset Zoom</button>
    <input type="text" id="savePath" placeholder="C:\path\to\cleaned.laz">
    <button id="btnSave" class="warn">Save Cleaned LAZ</button>
  </div>
</div>

<div id="wrap"><canvas id="screen"></canvas></div>

<div id="status">
  <span id="stFile">-</span>
  <span id="stGrid">-</span>
  <span id="stPx">-</span>
  <span id="stPts">-</span>
  <span id="stMask">mask: 0 points</span>
  <span id="hint"></span>
</div>

<script>
"use strict";
const $ = id => document.getElementById(id);
const screen = $("screen"), sctx = screen.getContext("2d");

let viewW = 0, viewH = 0, scale = 1;
let beforeImg = null, afterImg = null;
let maskCanvas = document.createElement("canvas");
let maskCtx = null;
let dividerX = null;          // before/after split position in image px
let tool = "brush";
let stroking = false, zooming = false, dividerDrag = false;
let lastPt = null, zoomStart = null, zoomEnd = null;
let undoStack = [];
let lastStats = null;
let maskedPoints = 0;

function postJSON(url, obj){
  return fetch(url, {method:"POST", headers:{"Content-Type":"application/json"},
                     body: JSON.stringify(obj)}).then(r => r.json());
}
function pngImg(b64){
  return new Promise((res, rej) => {
    const im = new Image();
    im.onload = () => res(im);
    im.onerror = rej;
    im.src = "data:image/png;base64," + b64;
  });
}

function setTool(t){
  tool = t;
  for (const [id, name] of [["tBrush","brush"],["tEraser","eraser"],["tWand","wand"],["tZoom","zoom"]])
    $(id).classList.toggle("active", name === t);
  screen.style.cursor = t === "zoom" ? "cell" : (t === "wand" ? "pointer" : "crosshair");
}

function fitCanvas(){
  const wrap = $("wrap");
  const availW = wrap.clientWidth - 24, availH = wrap.clientHeight - 24;
  scale = Math.min(availW / viewW, availH / viewH, 2);
  screen.width = Math.max(1, Math.round(viewW * scale));
  screen.height = Math.max(1, Math.round(viewH * scale));
}
window.addEventListener("resize", () => { if (viewW) { fitCanvas(); draw(); } });

function draw(){
  if (!beforeImg) return;
  sctx.clearRect(0, 0, screen.width, screen.height);
  sctx.drawImage(beforeImg, 0, 0, screen.width, screen.height);
  if (afterImg && dividerX !== null){
    const dx = dividerX * scale;
    sctx.save();
    sctx.beginPath(); sctx.rect(dx, 0, screen.width - dx, screen.height); sctx.clip();
    sctx.drawImage(afterImg, 0, 0, screen.width, screen.height);
    sctx.restore();
    sctx.strokeStyle = "#fff"; sctx.lineWidth = 2;
    sctx.beginPath(); sctx.moveTo(dx, 0); sctx.lineTo(dx, screen.height); sctx.stroke();
  }
  if (maskCanvas) sctx.drawImage(maskCanvas, 0, 0, screen.width, screen.height);
  if (zooming && zoomStart && zoomEnd){
    const x0 = Math.min(zoomStart.x, zoomEnd.x) * scale;
    const y0 = Math.min(zoomStart.y, zoomEnd.y) * scale;
    sctx.strokeStyle = "#4f9cff"; sctx.lineWidth = 1.5; sctx.setLineDash([5,4]);
    sctx.strokeRect(x0, y0, Math.abs((zoomEnd.x - zoomStart.x) * scale), Math.abs((zoomEnd.y - zoomStart.y) * scale));
    sctx.setLineDash([]);
  }
}

function imgPt(e){
  const r = screen.getBoundingClientRect();
  return {x: (e.clientX - r.left) / scale, y: (e.clientY - r.top) / scale};
}

function pushUndo(){
  if (!maskCtx) return;
  undoStack.push(maskCtx.getImageData(0, 0, viewW, viewH));
  if (undoStack.length > 25) undoStack.shift();
}
function updateMaskCount(){
  // count painted image pixels by alpha
  if (!maskCtx) return;
  const d = maskCtx.getImageData(0, 0, viewW, viewH).data;
  let n = 0;
  for (let i = 3; i < d.length; i += 4) if (d[i] > 127) n++;
  $("stMask").textContent = "mask: " + n + " px, " + maskedPoints + " points";
}

async function loadView(body){
  const r = await postJSON("/api/view", body);
  if (!r.ok){ hint(r.error, true); return; }
  lastStats = r.stats;
  beforeImg = await pngImg(r.png);
  afterImg = null; dividerX = null; maskedPoints = 0;
  viewW = r.stats.width; viewH = r.stats.height;
  maskCanvas.width = viewW; maskCanvas.height = viewH;
  maskCtx = maskCanvas.getContext("2d", {willReadFrequently: true});
  undoStack = [];
  fitCanvas();
  fileInfo(r.stats.total_points + " points loaded");
  $("stFile").innerHTML = "total: <b>" + r.stats.total_points.toLocaleString() + "</b>"
    + (r.stats.is_overview ? " (overview sample)" : "");
  $("stGrid").innerHTML = "grid: <b>" + viewW + "&times;" + viewH + "</b>";
  $("stPx").innerHTML = "pixel size: <b>" + r.stats.effective_pixel_size
    + (r.stats.bbox_xy ? "</b> (ROI)" : "</b>");
  $("stPts").innerHTML = "in view: <b>" + r.stats.view_points.toLocaleString() + "</b>";
  $("stMask").textContent = "mask: 0 px, 0 points";
  hint(r.stats.is_overview
    ? "overview mode - drag a Zoom Box to edit a region at full resolution"
    : "");
  draw();
}

function modeBody(){
  const [m, plane] = $("mode").value.split(":");
  const body = {mode: m, plane: plane || "auto",
                pixel_size: parseFloat($("pixelSize").value) || 0.02};
  if (m === "spherical"){
    const o = $("originXYZ").value.trim().split(/\s+/).map(Number);
    if (o.length === 3 && o.every(v => !isNaN(v))) body.origin = o;
  }
  return body;
}

function hint(msg, isError){
  $("hint").textContent = msg || "";
  $("hint").style.color = isError ? "var(--danger)" : "var(--accent2)";
}
function fileInfo(t){ $("fileInfo").textContent = t; }

async function loadCloud(body){
  const r = await postJSON("/api/load", body);
  if (!r.ok){ hint(r.error, true); return; }
  fileInfo((r.demo ? "demo wall" : r.path) + " - " + r.meta.point_count.toLocaleString() + " points");
  await loadView(modeBody());
}

$("btnDemo").onclick = () => loadCloud({demo: true});
$("btnOpen").onclick = () => {
  const p = $("lazPath").value.trim();
  if (p) loadCloud({path: p});
};
$("btnView").onclick = () => loadView(modeBody());
$("btnResetZoom").onclick = () => loadView(modeBody());
$("mode").onchange = () => {
  $("originGrp").style.display = $("mode").value === "spherical" ? "flex" : "none";
};
for (const [id, t] of [["tBrush","brush"],["tEraser","eraser"],["tWand","wand"],["tZoom","zoom"]])
  $(id).onclick = () => setTool(t);

$("btnUndo").onclick = () => {
  const im = undoStack.pop();
  if (im && maskCtx){ maskCtx.putImageData(im, 0, 0); updateMaskCount(); draw(); }
};
$("btnClear").onclick = () => {
  if (!maskCtx) return;
  pushUndo();
  maskCtx.clearRect(0, 0, viewW, viewH);
  updateMaskCount(); draw();
};

$("btnAuto").onclick = async () => {
  if (!viewW) return;
  const r = await postJSON("/api/auto-detect",
    {threshold: null, dilate: parseInt($("dilate").value) || 0});
  if (!r.ok){ hint(r.error, true); return; }
  pushUndo();
  await pasteMask(r.png);
  maskedPoints = r.points; updateMaskCount(); draw();
};

async function pasteMask(pngB64){
  // recolor the server's white mask to translucent red, then union it in
  const src = await pngImg(pngB64);
  const t = document.createElement("canvas");
  t.width = viewW; t.height = viewH;
  const tc = t.getContext("2d");
  tc.drawImage(src, 0, 0);
  tc.globalCompositeOperation = "source-in";
  tc.fillStyle = "rgba(255,70,70,0.55)";
  tc.fillRect(0, 0, viewW, viewH);
  maskCtx.drawImage(t, 0, 0);
}

$("btnInpaint").onclick = async () => {
  if (!viewW) { hint("render a view first", true); return; }
  const r = await postJSON("/api/inpaint", {mask_png: maskCanvas.toDataURL("image/png").split(",")[1]});
  if (!r.ok){ hint(r.error, true); return; }
  afterImg = await pngImg(r.after_png);
  dividerX = viewW / 2;
  maskedPoints = r.stats.masked_points;
  updateMaskCount();
  hint("inpainted " + r.stats.masked_points.toLocaleString() + " points - drag the divider or paint more");
  draw();
};

$("btnSave").onclick = async () => {
  if (!viewW) { hint("render a view first", true); return; }
  const out = $("savePath").value.trim();
  if (!out){ hint("enter an output path first", true); return; }
  const r = await postJSON("/api/save", {mask_png: maskCanvas.toDataURL("image/png").split(",")[1], output: out});
  if (!r.ok){ hint(r.error, true); return; }
  hint("saved " + r.points_updated.toLocaleString() + " updated points -> " + r.output);
};

// ---- pointer interactions -------------------------------------------------
function strokeTo(p){
  const size = parseInt($("brushSize").value) || 18;
  maskCtx.lineCap = "round"; maskCtx.lineJoin = "round";
  maskCtx.lineWidth = size;
  if (tool === "eraser"){
    maskCtx.globalCompositeOperation = "destination-out";
    maskCtx.strokeStyle = "rgba(0,0,0,1)";
  } else {
    maskCtx.globalCompositeOperation = "source-over";
    maskCtx.strokeStyle = "rgba(255,70,70,0.55)";
  }
  maskCtx.beginPath();
  maskCtx.moveTo(lastPt.x, lastPt.y);
  maskCtx.lineTo(p.x, p.y);
  maskCtx.stroke();
  maskCtx.globalCompositeOperation = "source-over";
  lastPt = p;
}

screen.addEventListener("pointerdown", e => {
  if (!viewW) return;
  const p = imgPt(e);
  if (afterImg && dividerX !== null && Math.abs(p.x - dividerX) < 8 / scale){
    dividerDrag = true; return;
  }
  if (tool === "brush" || tool === "eraser"){
    pushUndo(); stroking = true; lastPt = p;
    strokeTo({x: p.x + 0.01, y: p.y + 0.01});
  } else if (tool === "zoom"){
    zooming = true; zoomStart = p; zoomEnd = null;
  }
  screen.setPointerCapture(e.pointerId);
});

screen.addEventListener("pointermove", e => {
  if (!viewW) return;
  const p = imgPt(e);
  if (dividerDrag){ dividerX = Math.max(0, Math.min(viewW, p.x)); draw(); return; }
  if (stroking){ strokeTo(p); draw(); return; }
  if (zooming){ zoomEnd = p; draw(); return; }
  if (afterImg && dividerX !== null)
    screen.style.cursor = Math.abs(p.x - dividerX) < 8 / scale ? "col-resize" : "";
});

screen.addEventListener("pointerup", async e => {
  const p = imgPt(e);
  if (dividerDrag){ dividerDrag = false; return; }
  if (stroking){ stroking = false; updateMaskCount(); draw(); return; }
  if (!zooming) return;
  zooming = false;
  screen.style.cursor = "";
  if (!zoomStart || !zoomEnd){ draw(); return; }
  const u0 = Math.round(Math.min(zoomStart.x, zoomEnd.x));
  const v0 = Math.round(Math.min(zoomStart.y, zoomEnd.y));
  const u1 = Math.round(Math.max(zoomStart.x, zoomEnd.x));
  const v1 = Math.round(Math.max(zoomStart.y, zoomEnd.y));
  zoomStart = zoomEnd = null;
  if (u1 - u0 < 4 || v1 - v0 < 4){ draw(); return; }
  const body = modeBody();
  body.roi_pixels = [u0, v0, u1, v1];
  await loadView(body);
});

screen.addEventListener("pointerleave", () => {
  if (stroking){ stroking = false; updateMaskCount(); }
  if (zooming){ zooming = false; zoomStart = zoomEnd = null; draw(); }
});

// magic wand acts on click (no drag)
screen.addEventListener("click", async e => {
  if (tool !== "wand" || !viewW) return;
  const p = imgPt(e);
  const r = await postJSON("/api/magic-wand", {
    u: Math.round(p.x), v: Math.round(p.y),
    tolerance: parseInt($("tolerance").value) || 30,
  });
  if (!r.ok){ hint(r.error, true); return; }
  pushUndo();
  await pasteMask(r.png);
  maskedPoints = r.points;
  updateMaskCount(); draw();
  hint("wand: " + r.pixels + " px / " + r.points + " points selected");
});
</script>
</body>
</html>
"""
