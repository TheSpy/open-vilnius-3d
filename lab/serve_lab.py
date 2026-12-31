#!/usr/bin/env python3
"""Minimal local HTTP server for the unified 50m Vilniaus g. PBR 3D Street-Walk App.

Implements strict path confinement and the exact HTTP contract for `viewer/`:
  - GET /                       -> viewer/index.html
  - GET /<module>.js            -> viewer/<module>.js (vilnius_walk.js, collision.js, actors.js)
  - GET /vendor/<path>          -> viewer/vendor/<path>
  - GET /api/square             -> data/square_50m/square_manifest.json
  - GET /square/<path>          -> files strictly inside data/square_50m/

Usage:
  .venv/bin/python -m lab.serve_lab --host 127.0.0.1 --port 8788
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import shutil
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent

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
    ".laz": "application/octet-stream",
    ".zip": "application/zip",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".svg": "image/svg+xml",
    ".mp4": "video/mp4",
}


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


class LabHandler(BaseHTTPRequestHandler):
    viewer_dir: Path = ROOT / "viewer"
    square_dir: Path = ROOT / "data" / "square_50m"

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

        if clean_path.startswith("/") and "/" not in clean_path[1:] and clean_path.endswith(".js"):
            mod = resolve_confined_file(self.viewer_dir, clean_path[1:])
            if mod is None:
                self._send_json({"error": "viewer module not found"}, status=404, head_only=head_only)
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
                self._send_json(
                    {"error": "square_manifest.json not built yet; run python -m lab.build_square"},
                    status=404,
                    head_only=head_only,
                )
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
):
    """Build an isolated LabHandler class bound to specific directories (for CLI or unit tests)."""

    class BoundLabHandler(LabHandler):
        pass

    BoundLabHandler.viewer_dir = viewer_dir.resolve()
    BoundLabHandler.square_dir = square_dir.resolve()
    return BoundLabHandler


def main() -> None:
    ap = argparse.ArgumentParser(description="Serve the unified 50m Vilniaus g. PBR 3D Street-Walk App.")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8788)
    ap.add_argument("--viewer-dir", type=Path, default=ROOT / "viewer")
    ap.add_argument("--square-dir", type=Path, default=ROOT / "data" / "square_50m")
    args = ap.parse_args()

    handler_cls = make_lab_handler(
        viewer_dir=args.viewer_dir,
        square_dir=args.square_dir,
    )
    server = ThreadingHTTPServer((args.host, args.port), handler_cls)
    pbr_ok = (args.square_dir / "vilnius_50m_pbr.glb").is_file()
    print(
        f"Open Vilnius 3D PBR Viewer listening at http://{args.host}:{args.port}/ "
        f"(pbr_glb={'ready' if pbr_ok else 'missing'})",
        flush=True,
    )
    server.serve_forever()


if __name__ == "__main__":
    main()
