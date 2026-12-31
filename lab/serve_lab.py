#!/usr/bin/env python3
"""Minimal local HTTP server for the 50m x 50m Vilnius Walk-In 3D Quality Micro-Lab.

Implements strict path confinement and the exact HTTP contract for `viewer/index.html`:
  - GET /                       -> viewer/index.html
  - GET /vendor/<path>          -> viewer/vendor/<path>
  - GET /api/square             -> data/square_50m/square_manifest.json
  - GET /square/<path>          -> files strictly inside data/square_50m/
  - GET /api/experiments        -> auto-discovers data/experiments/*/metrics.json
  - GET /experiments/<id>/<file>-> files strictly inside data/experiments/<id>/

Usage:
  .venv/bin/python -m lab.serve_lab --host 127.0.0.1 --port 8788
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import re
import shutil
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
EXP_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,79}$")

MIME_OVERRIDES: dict[str, str] = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".mjs": "text/javascript; charset=utf-8",
    ".wasm": "application/wasm",
    ".json": "application/json; charset=utf-8",
    ".geojson": "application/json; charset=utf-8",
    ".glb": "model/gltf-binary",
    ".gltf": "model/gltf+json",
    ".ply": "application/octet-stream",
    ".spz": "application/octet-stream",
    ".sog": "application/octet-stream",
    ".laz": "application/octet-stream",
    ".zip": "application/zip",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".svg": "image/svg+xml",
    ".mp4": "video/mp4",
}

METRIC_KEYS = (
    "gaussians",
    "spz_bytes",
    "train_sec",
    "heldout_psnr_db",
    "heldout_ssim",
    "heldout_lpips",
    "heldout_sky_alpha",
    "lidar_ground_rmse_m",
    "lidar_facade_rmse_m",
    "scale_ratio",
)


def guess_content_type(path: Path) -> str:
    ext = path.suffix.lower()
    if ext in MIME_OVERRIDES:
        return MIME_OVERRIDES[ext]
    ctype, _ = mimetypes.guess_type(str(path))
    return ctype or "application/octet-stream"


def resolve_confined_file(base_dir: Path, rel_path: str) -> Path | None:
    """Resolve `rel_path` strictly inside `base_dir`, blocking `..`, null bytes, and symlink escapes."""
    if not rel_path or "\x00" in rel_path:
        return None
    unquoted = urllib.parse.unquote(rel_path)
    if "\x00" in unquoted or "\\" in unquoted:
        return None
    parts = [p for p in unquoted.split("/") if p != ""]
    if not parts or any(p in (".", "..") for p in parts):
        return None
    base_res = base_dir.resolve()
    if not base_res.is_dir():
        return None
    target = (base_res.joinpath(*parts)).resolve()
    if not target.is_relative_to(base_res) or not target.is_file():
        return None
    return target


def discover_experiments(experiments_dir: Path) -> list[dict[str, Any]]:
    """Auto-discover `data/experiments/*/metrics.json` and normalize each entry for the viewer API."""
    base = experiments_dir.resolve()
    if not base.is_dir():
        return []
    items: list[dict[str, Any]] = []
    for child in sorted(base.iterdir()):
        if not child.is_dir() or not EXP_ID_RE.fullmatch(child.name):
            continue
        metrics_path = (child / "metrics.json").resolve()
        if not metrics_path.is_relative_to(base) or not metrics_path.is_file():
            continue
        try:
            raw = json.loads(metrics_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(raw, dict):
            continue

        exp_id = str(raw.get("id") or child.name)
        splat_url = raw.get("splat_url")
        if not splat_url:
            for cand in ("model.spz", "model.ply"):
                if (child / cand).is_file():
                    splat_url = f"/experiments/{child.name}/{cand}"
                    break
            if not splat_url:
                for p in sorted(list(child.glob("*.spz")) + list(child.glob("*.ply"))):
                    splat_url = f"/experiments/{child.name}/{p.name}"
                    break

        fmt = raw.get("format")
        if not fmt and isinstance(splat_url, str):
            fmt = Path(splat_url).suffix.lstrip(".").lower() or "ply"

        preview_url = raw.get("preview_url")
        if not preview_url:
            for cand in ("preview.png", "preview_sheet.png", "previews/preview_sheet.png"):
                if (child / cand).is_file():
                    preview_url = f"/experiments/{child.name}/{cand}"
                    break

        nested_metrics = dict(raw["metrics"]) if isinstance(raw.get("metrics"), dict) else {}
        for k in METRIC_KEYS:
            if k not in nested_metrics and k in raw:
                nested_metrics[k] = raw[k]

        entry: dict[str, Any] = dict(raw)
        entry["id"] = exp_id
        entry["title"] = str(raw.get("title") or exp_id)
        entry["splat_url"] = splat_url
        entry["format"] = fmt or "ply"
        entry["up_axis"] = str(raw.get("up_axis") or "enu_yup_rhs")
        entry["preview_url"] = preview_url
        entry["metrics"] = nested_metrics
        for k, v in nested_metrics.items():
            entry.setdefault(k, v)
        items.append(entry)
    return items


class LabHandler(BaseHTTPRequestHandler):
    viewer_dir: Path = ROOT / "viewer"
    square_dir: Path = ROOT / "data" / "square_50m"
    experiments_dir: Path = ROOT / "data" / "experiments"

    def _send_bytes(self, body: bytes, content_type: str, status: int = 200, *, head_only: bool = False) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if not head_only:
            self.wfile.write(body)

    def _send_json(self, obj: Any, status: int = 200, *, head_only: bool = False) -> None:
        body = json.dumps(obj, separators=(",", ":")).encode("utf-8")
        self._send_bytes(body, "application/json; charset=utf-8", status=status, head_only=head_only)

    def _send_file(self, path: Path, *, head_only: bool = False) -> None:
        size = path.stat().st_size
        self.send_response(200)
        self.send_header("Content-Type", guess_content_type(path))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(size))
        self.end_headers()
        if head_only:
            return
        try:
            with path.open("rb") as fh:
                shutil.copyfileobj(fh, self.wfile, length=256 * 1024)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _handle_request(self, *, head_only: bool = False) -> None:
        clean_path = self.path.split("?", 1)[0]

        if clean_path == "/favicon.ico":
            self._send_bytes(b"", "image/x-icon", status=204, head_only=head_only)
            return

        if clean_path in ("/", "/index.html"):
            idx = resolve_confined_file(self.viewer_dir, "index.html")
            if idx is None:
                self._send_json({"error": "viewer/index.html not found"}, status=404, head_only=head_only)
                return
            self._send_file(idx, head_only=head_only)
            return

        if clean_path == "/pbr_scene.js":
            mod = resolve_confined_file(self.viewer_dir, "pbr_scene.js")
            if mod is None:
                self._send_json({"error": "viewer/pbr_scene.js not found"}, status=404, head_only=head_only)
                return
            self._send_file(mod, head_only=head_only)
            return

        if clean_path.startswith("/vendor/"):
            rel = clean_path[len("/vendor/") :]
            target = resolve_confined_file(self.viewer_dir / "vendor", rel)
            if target is None:
                self._send_json({"error": "vendor asset not found"}, status=404, head_only=head_only)
                return
            self._send_file(target, head_only=head_only)
            return

        if clean_path == "/api/square":
            manifest = resolve_confined_file(self.square_dir, "square_manifest.json")
            if manifest is None:
                self._send_json({"error": "square_manifest.json not built yet; run python -m lab.build_square"}, status=404, head_only=head_only)
                return
            self._send_file(manifest, head_only=head_only)
            return

        if clean_path.startswith("/square/"):
            rel = clean_path[len("/square/") :]
            target = resolve_confined_file(self.square_dir, rel)
            if target is None:
                self._send_json({"error": "square asset not found"}, status=404, head_only=head_only)
                return
            self._send_file(target, head_only=head_only)
            return

        if clean_path == "/api/experiments":
            self._send_json({"experiments": discover_experiments(self.experiments_dir)}, head_only=head_only)
            return

        if clean_path.startswith("/experiments/"):
            rel = clean_path[len("/experiments/") :]
            parts = rel.split("/", 1)
            if len(parts) != 2 or not EXP_ID_RE.fullmatch(parts[0]):
                self._send_json({"error": "invalid experiment path"}, status=400, head_only=head_only)
                return
            exp_id, sub = parts[0], parts[1]
            exp_base = (self.experiments_dir / exp_id).resolve()
            if not exp_base.is_relative_to(self.experiments_dir.resolve()) or not exp_base.is_dir():
                self._send_json({"error": "experiment not found"}, status=404, head_only=head_only)
                return
            target = resolve_confined_file(exp_base, sub)
            if target is None:
                self._send_json({"error": "experiment asset not found"}, status=404, head_only=head_only)
                return
            self._send_file(target, head_only=head_only)
            return

        self._send_json({"error": "not found"}, status=404, head_only=head_only)

    def do_GET(self) -> None:
        self._handle_request(head_only=False)

    def do_HEAD(self) -> None:
        self._handle_request(head_only=True)

    def log_message(self, format: str, *args: Any) -> None:
        pass


def make_lab_handler(
    *,
    viewer_dir: Path = ROOT / "viewer",
    square_dir: Path = ROOT / "data" / "square_50m",
    experiments_dir: Path = ROOT / "data" / "experiments",
):
    """Build an isolated LabHandler class bound to specific directories (for CLI or unit tests)."""

    class BoundLabHandler(LabHandler):
        pass

    BoundLabHandler.viewer_dir = viewer_dir.resolve()
    BoundLabHandler.square_dir = square_dir.resolve()
    BoundLabHandler.experiments_dir = experiments_dir.resolve()
    return BoundLabHandler


def main() -> None:
    ap = argparse.ArgumentParser(description="Serve the 50m x 50m Vilnius Walk-In 3D Quality Micro-Lab.")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8788)
    ap.add_argument("--viewer-dir", type=Path, default=ROOT / "viewer")
    ap.add_argument("--square-dir", type=Path, default=ROOT / "data" / "square_50m")
    ap.add_argument("--experiments-dir", type=Path, default=ROOT / "data" / "experiments")
    args = ap.parse_args()

    handler_cls = make_lab_handler(
        viewer_dir=args.viewer_dir,
        square_dir=args.square_dir,
        experiments_dir=args.experiments_dir,
    )
    server = ThreadingHTTPServer((args.host, args.port), handler_cls)
    sq_ok = (args.square_dir / "square_manifest.json").is_file()
    n_exp = len(discover_experiments(args.experiments_dir))
    print(
        f"Vilnius 50m Micro-Lab listening at http://{args.host}:{args.port}/ "
        f"(square={'ready' if sq_ok else 'missing'}, experiments={n_exp})",
        flush=True,
    )
    server.serve_forever()


if __name__ == "__main__":
    main()
