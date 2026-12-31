#!/usr/bin/env python3
"""Standalone confined HTTP server for the Vilniaus g. 50m PBR Street-Walk Mini-Game.

Serves `game/` on top of the vendored Three.js pack (`viewer/vendor/`) and the 50m square
assets (`data/square_50m/`) without modifying the 50m Quality Lab viewer (`viewer/`).

Routes:
  - GET /                -> game/index.html
  - GET /<file>.js       -> files strictly inside game/
  - GET /vendor/<path>   -> files strictly inside viewer/vendor/
  - GET /square/<path>   -> files strictly inside data/square_50m/

Usage:
  python -m lab.serve_game --host 127.0.0.1 --port 8793
"""
from __future__ import annotations

import argparse
import json
import shutil
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from lab.serve_lab import guess_content_type, resolve_confined_file

ROOT = Path(__file__).resolve().parent.parent


class GameHandler(BaseHTTPRequestHandler):
    game_dir: Path = ROOT / "game"
    vendor_dir: Path = ROOT / "viewer" / "vendor"
    square_dir: Path = ROOT / "data" / "square_50m"

    def _send_json(self, obj: Any, status: int = 200, *, head_only: bool = False) -> None:
        body = json.dumps(obj, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if not head_only:
            self.wfile.write(body)

    def _send_file(self, path: Path, *, head_only: bool = False) -> None:
        self.send_response(200)
        self.send_header("Content-Type", guess_content_type(path))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(path.stat().st_size))
        self.end_headers()
        if head_only:
            return
        try:
            with path.open("rb") as fh:
                shutil.copyfileobj(fh, self.wfile, length=256 * 1024)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _handle(self, *, head_only: bool = False) -> None:
        clean_path = self.path.split("?", 1)[0]

        if clean_path == "/favicon.ico":
            self.send_response(204)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return

        if clean_path in ("/", "/index.html"):
            target = resolve_confined_file(self.game_dir, "index.html")
            if target is None:
                self._send_json({"error": "game/index.html not found"}, status=404, head_only=head_only)
                return
            self._send_file(target, head_only=head_only)
            return

        if clean_path.startswith("/vendor/"):
            target = resolve_confined_file(self.vendor_dir, clean_path[len("/vendor/") :])
            if target is None:
                self._send_json({"error": "vendor asset not found"}, status=404, head_only=head_only)
                return
            self._send_file(target, head_only=head_only)
            return

        if clean_path.startswith("/square/"):
            target = resolve_confined_file(self.square_dir, clean_path[len("/square/") :])
            if target is None:
                self._send_json({"error": "square asset not found"}, status=404, head_only=head_only)
                return
            self._send_file(target, head_only=head_only)
            return

        rel = clean_path.lstrip("/")
        if rel and "/" not in rel and rel.endswith((".js", ".mjs", ".css")):
            target = resolve_confined_file(self.game_dir, rel)
            if target is not None:
                self._send_file(target, head_only=head_only)
                return

        self._send_json({"error": "not found"}, status=404, head_only=head_only)

    def do_GET(self) -> None:
        self._handle(head_only=False)

    def do_HEAD(self) -> None:
        self._handle(head_only=True)

    def log_message(self, format: str, *args: Any) -> None:
        pass


def make_game_handler(
    *,
    game_dir: Path = ROOT / "game",
    vendor_dir: Path = ROOT / "viewer" / "vendor",
    square_dir: Path = ROOT / "data" / "square_50m",
):
    class BoundGameHandler(GameHandler):
        pass

    BoundGameHandler.game_dir = game_dir.resolve()
    BoundGameHandler.vendor_dir = vendor_dir.resolve()
    BoundGameHandler.square_dir = square_dir.resolve()
    return BoundGameHandler


def main() -> None:
    ap = argparse.ArgumentParser(description="Serve the Vilniaus g. 50m PBR Street-Walk Mini-Game.")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8793)
    ap.add_argument("--game-dir", type=Path, default=ROOT / "game")
    ap.add_argument("--vendor-dir", type=Path, default=ROOT / "viewer" / "vendor")
    ap.add_argument("--square-dir", type=Path, default=ROOT / "data" / "square_50m")
    args = ap.parse_args()

    handler_cls = make_game_handler(
        game_dir=args.game_dir,
        vendor_dir=args.vendor_dir,
        square_dir=args.square_dir,
    )
    server = ThreadingHTTPServer((args.host, args.port), handler_cls)
    pbr_ok = (args.square_dir / "vilnius_50m_pbr.glb").is_file()
    print(
        f"Vilniaus g. Walk Mini-Game listening at http://{args.host}:{args.port}/ "
        f"(pbr={'ready' if pbr_ok else 'missing'})",
        flush=True,
    )
    server.serve_forever()


if __name__ == "__main__":
    raise SystemExit(main())
