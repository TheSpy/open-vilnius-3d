#!/usr/bin/env python3
"""Minimal local HTTP server for open-vilnius-3d/viewer/ with local .spz and Open City GLB APIs.

Serves static files from viewer/ and exposes:
  - /api/local-scans              (discovers local gitignored .spz scans under data/raw/drills & data/review_out)
  - /api/spz/<scan_id>.spz        (raw local .spz binary)
  - /api/spz/<scan_id>.spz3       (SPZ v3 gzip bridge for viewers that only decode v2/v3)
  - /api/spz/<scan_id>.ply        (decoded 3DGS binary PLY bridge)
  - /api/spz/<scan_id>/meta.json  (cloud stats, COLMAP camera framing, and maintainer previews)
  - /api/spz/<scan_id>/previews/<file>.png (maintainer headless-rendered .spz preview images)
  - /api/open-city/status         (readiness summary of local gitignored open_city_v1 build assets)
  - /api/open-city/<asset>        (allowlisted local open_city_v1 JSON/GLB files: manifest, terrain, buildings, water/bridge)

Usage:
  .venv/bin/python -m pipeline.serve_viewer --port 8787
  .venv/bin/python -m pipeline.serve_viewer --port 8787 --open-city-dir data/build/open_city_v1
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from pipeline.review_scan import load_strict_points_npy
from pipeline.spz_preview import (
    SpzCloud,
    encode_spz_v3_bytes,
    estimate_viewer_framing,
    export_spz_as_ply_bytes,
    load_spz,
)

ROOT = Path(__file__).resolve().parent.parent
VIEWER_DIR = ROOT / "viewer"

SCAN_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{3,63}$")
PNG_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_.-]{0,80}\.png$")

OPEN_CITY_ALLOWED_FILES: dict[str, str] = {
    "dataset_manifest.json": "application/json; charset=utf-8",
    "terrain.glb": "model/gltf-binary",
    "buildings_lod2.glb": "model/gltf-binary",
    "buildings_index.json": "application/json; charset=utf-8",
    "vilnius_buildings.city.json": "application/json; charset=utf-8",
    "water_bridge.glb": "model/gltf-binary",
}
OPEN_CITY_REQUIRED_FILES: tuple[str, ...] = (
    "dataset_manifest.json",
    "terrain.glb",
    "buildings_lod2.glb",
    "buildings_index.json",
    "water_bridge.glb",
)

_SPZ_DECODE_CACHE: dict[tuple[str, int], tuple[SpzCloud, bytes | None, bytes | None]] = {}


def default_open_city_dir(root: Path = ROOT) -> Path:
    return (root / "data" / "build" / "open_city_v1").resolve()


def resolve_open_city_asset(filename: str, open_city_dir: Path) -> tuple[Path, str] | None:
    """Safely resolve an allowlisted open_city_v1 asset inside open_city_dir without path or symlink escape."""
    content_type = OPEN_CITY_ALLOWED_FILES.get(filename)
    if content_type is None:
        return None
    base = open_city_dir.resolve()
    if not base.is_dir():
        return None
    target = (base / filename).resolve()
    if not target.is_relative_to(base) or not target.is_file():
        return None
    return target, content_type


def build_open_city_status(open_city_dir: Path) -> dict[str, Any]:
    """Summarize availability of local gitignored open_city_v1 assets for viewer/city.html."""
    base = open_city_dir.resolve()
    present: list[str] = []
    missing: list[str] = []
    for fname in OPEN_CITY_ALLOWED_FILES:
        if resolve_open_city_asset(fname, base) is not None:
            present.append(fname)
        else:
            missing.append(fname)
    required_missing = [f for f in OPEN_CITY_REQUIRED_FILES if f not in present]
    out: dict[str, Any] = {
        "available": len(required_missing) == 0,
        "base_url": "/api/open-city",
        "manifest_url": "/api/open-city/dataset_manifest.json",
        "present_files": present,
        "missing_files": missing,
        "required_missing": required_missing,
    }
    manifest_resolved = resolve_open_city_asset("dataset_manifest.json", base)
    if manifest_resolved is not None:
        try:
            manifest = json.loads(manifest_resolved[0].read_text(encoding="utf-8"))
            out["dataset_id"] = manifest.get("dataset_id")
            out["dataset_version"] = manifest.get("dataset_version")
            out["tile_id"] = manifest.get("tile_id")
            out["license"] = manifest.get("license")
        except Exception:
            out["available"] = False
            out["manifest_error"] = "unreadable dataset_manifest.json"
    return out


def resolve_local_scan_paths(scan_id: str, root: Path = ROOT) -> dict[str, Path] | None:
    """Safely locate a local gitignored .spz scan without allowing path traversal."""
    if not SCAN_ID_RE.fullmatch(scan_id):
        return None
    drills_root = (root / "data" / "raw" / "drills").resolve()
    review_root = (root / "data" / "review_out").resolve()
    candidates = [
        drills_root / scan_id / f"{scan_id}.spz",
        review_root / scan_id / f"{scan_id}.spz",
    ]
    spz_path: Path | None = None
    scan_dir: Path | None = None
    for cand in candidates:
        resolved = cand.resolve()
        if not (resolved.is_relative_to(drills_root) or resolved.is_relative_to(review_root)):
            continue
        if resolved.is_file():
            spz_path = resolved
            scan_dir = resolved.parent
            break
    if spz_path is None or scan_dir is None:
        return None

    out: dict[str, Path] = {"spz": spz_path, "dir": scan_dir}
    for fname, key in (
        ("align_pts.npy", "align_pts"),
        ("camera_centers.npy", "camera_centers"),
        ("submission_draft.json", "draft"),
    ):
        p = (scan_dir / fname).resolve()
        if p.is_relative_to(scan_dir) and p.is_file():
            out[key] = p

    preview_dir = (review_root / scan_id / "previews").resolve()
    if preview_dir.is_relative_to(review_root) and preview_dir.is_dir():
        out["previews_dir"] = preview_dir
    return out


def list_local_scans(root: Path = ROOT) -> list[dict[str, Any]]:
    """Discover all local gitignored .spz drill scans available for preview."""
    found: dict[str, dict[str, Any]] = {}
    for base in (root / "data" / "raw" / "drills", root / "data" / "review_out"):
        if not base.is_dir():
            continue
        for child in sorted(base.iterdir()):
            if not child.is_dir() or not SCAN_ID_RE.fullmatch(child.name):
                continue
            scan_id = child.name
            if scan_id in found:
                continue
            paths = resolve_local_scan_paths(scan_id, root=root)
            if not paths:
                continue
            spz_p = paths["spz"]
            draft: dict[str, Any] = {}
            if "draft" in paths:
                try:
                    draft = json.loads(paths["draft"].read_text(encoding="utf-8"))
                except Exception:
                    draft = {}
            previews = []
            if "previews_dir" in paths:
                previews = sorted(p.name for p in paths["previews_dir"].glob("*.png") if PNG_NAME_RE.fullmatch(p.name))
            found[scan_id] = {
                "scan_id": scan_id,
                "size_bytes": spz_p.stat().st_size,
                "size_mb": round(spz_p.stat().st_size / 1e6, 2),
                "captured_at": draft.get("captured_at"),
                "license": draft.get("license"),
                "gps_prior_wgs84": draft.get("gps_prior_wgs84"),
                "has_cameras": "camera_centers" in paths,
                "previews": previews,
                "viewer_url": f"/spz.html?scan={scan_id}",
            }
    return list(found.values())


def _get_cached_cloud(spz_path: Path) -> SpzCloud:
    key = (str(spz_path), spz_path.stat().st_mtime_ns)
    hit = _SPZ_DECODE_CACHE.get(key)
    if hit is not None:
        return hit[0]
    cloud = load_spz(spz_path)
    _SPZ_DECODE_CACHE[key] = (cloud, None, None)
    return cloud


def _get_cached_bridge(spz_path: Path, fmt: str) -> bytes:
    key = (str(spz_path), spz_path.stat().st_mtime_ns)
    hit = _SPZ_DECODE_CACHE.get(key)
    if hit is None:
        cloud = load_spz(spz_path)
        spz3_b, ply_b = None, None
    else:
        cloud, spz3_b, ply_b = hit

    if fmt == "spz3":
        if spz3_b is None:
            spz3_b = encode_spz_v3_bytes(
                cloud.positions, cloud.scales_log, cloud.rotations_xyzw, cloud.alphas, cloud.rgb, cloud.fractional_bits
            )
            _SPZ_DECODE_CACHE[key] = (cloud, spz3_b, ply_b)
        return spz3_b

    if ply_b is None:
        ply_b = export_spz_as_ply_bytes(cloud)
        _SPZ_DECODE_CACHE[key] = (cloud, spz3_b, ply_b)
    return ply_b


def build_scan_meta(scan_id: str, root: Path = ROOT) -> dict[str, Any] | None:
    paths = resolve_local_scan_paths(scan_id, root=root)
    if not paths:
        return None
    spz_path = paths["spz"]
    raw_bytes = spz_path.read_bytes()
    cloud = _get_cached_cloud(spz_path)
    cams = load_strict_points_npy(paths["camera_centers"], min_points=2) if "camera_centers" in paths else None
    pts = load_strict_points_npy(paths["align_pts"], min_points=20) if "align_pts" in paths else None
    framing = estimate_viewer_framing(cloud, camera_centers=cams, align_pts=pts)

    draft: dict[str, Any] = {}
    if "draft" in paths:
        try:
            draft = json.loads(paths["draft"].read_text(encoding="utf-8"))
        except Exception:
            draft = {}
    previews = []
    if "previews_dir" in paths:
        previews = sorted(p.name for p in paths["previews_dir"].glob("*.png") if PNG_NAME_RE.fullmatch(p.name))

    return {
        "scan_id": scan_id,
        "local_only": True,
        "spz_version": cloud.version,
        "num_points": cloud.num_points,
        "sh_degree": cloud.sh_degree,
        "size_bytes": len(raw_bytes),
        "size_mb": round(len(raw_bytes) / 1e6, 2),
        "sha256": hashlib.sha256(raw_bytes).hexdigest(),
        "bbox_min": [round(float(v), 3) for v in cloud.positions.min(axis=0)],
        "bbox_max": [round(float(v), 3) for v in cloud.positions.max(axis=0)],
        "framing": framing,
        "draft": draft,
        "previews": previews,
        "urls": {
            "spz": f"/api/spz/{scan_id}.spz",
            "spz3": f"/api/spz/{scan_id}.spz3",
            "ply": f"/api/spz/{scan_id}.ply",
        },
    }


class ViewerHandler(SimpleHTTPRequestHandler):
    project_root: Path = ROOT
    open_city_dir: Path | None = None

    def _effective_open_city_dir(self) -> Path:
        if self.open_city_dir is not None:
            return self.open_city_dir
        return default_open_city_dir(self.project_root)

    def _send_bytes(self, body: bytes, content_type: str, status: int = 200) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, path: Path, content_type: str) -> None:
        size = path.stat().st_size
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(size))
        self.end_headers()
        try:
            with path.open("rb") as fh:
                shutil.copyfileobj(fh, self.wfile, length=256 * 1024)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _send_json(self, obj: Any, status: int = 200) -> None:
        body = json.dumps(obj, separators=(",", ":")).encode("utf-8")
        self._send_bytes(body, "application/json; charset=utf-8", status=status)

    def do_GET(self) -> None:
        clean_path = self.path.split("?", 1)[0]

        if clean_path in ("/spz", "/spz/"):
            self.send_response(302)
            qs = ("?" + self.path.split("?", 1)[1]) if "?" in self.path else ""
            self.send_header("Location", "/spz.html" + qs)
            self.end_headers()
            return

        if clean_path in ("/city", "/city/"):
            self.send_response(302)
            qs = ("?" + self.path.split("?", 1)[1]) if "?" in self.path else ""
            self.send_header("Location", "/city.html" + qs)
            self.end_headers()
            return

        if clean_path == "/api/local-scans":
            self._send_json({"scans": list_local_scans(self.project_root)})
            return

        if clean_path == "/api/open-city/status":
            self._send_json(build_open_city_status(self._effective_open_city_dir()))
            return

        if clean_path.startswith("/api/open-city/"):
            rel = clean_path[len("/api/open-city/") :]
            if rel not in OPEN_CITY_ALLOWED_FILES:
                self._send_json({"error": "invalid open-city asset path"}, status=400)
                return
            resolved = resolve_open_city_asset(rel, self._effective_open_city_dir())
            if resolved is None:
                self._send_json({"error": "open-city asset not found"}, status=404)
                return
            asset_path, content_type = resolved
            self._send_file(asset_path, content_type)
            return

        # /api/spz/<scan_id>.(spz|spz3|ply) | /api/spz/<scan_id>/meta.json | /api/spz/<scan_id>/previews/<name>.png
        if clean_path.startswith("/api/spz/"):
            rel = clean_path[len("/api/spz/") :]
            m_asset = re.fullmatch(r"([a-z0-9][a-z0-9_-]{3,63})\.(spz|spz3|ply)", rel)
            if m_asset:
                scan_id, ext = m_asset.group(1), m_asset.group(2)
                paths = resolve_local_scan_paths(scan_id, root=self.project_root)
                if not paths:
                    self._send_json({"error": "scan not found"}, status=404)
                    return
                if ext == "spz":
                    self._send_bytes(paths["spz"].read_bytes(), "application/octet-stream")
                else:
                    self._send_bytes(_get_cached_bridge(paths["spz"], ext), "application/octet-stream")
                return

            m_meta = re.fullmatch(r"([a-z0-9][a-z0-9_-]{3,63})/meta\.json", rel)
            if m_meta:
                meta = build_scan_meta(m_meta.group(1), root=self.project_root)
                if meta is None:
                    self._send_json({"error": "scan not found"}, status=404)
                    return
                self._send_json(meta)
                return

            m_prev = re.fullmatch(r"([a-z0-9][a-z0-9_-]{3,63})/previews/([a-z0-9][a-z0-9_.-]{0,80}\.png)", rel)
            if m_prev:
                scan_id, fname = m_prev.group(1), m_prev.group(2)
                paths = resolve_local_scan_paths(scan_id, root=self.project_root)
                if not paths or "previews_dir" not in paths:
                    self._send_json({"error": "preview not found"}, status=404)
                    return
                p = (paths["previews_dir"] / fname).resolve()
                if not p.is_relative_to(paths["previews_dir"]) or not p.is_file():
                    self._send_json({"error": "preview not found"}, status=404)
                    return
                self._send_bytes(p.read_bytes(), "image/png")
                return

            self._send_json({"error": "invalid spz api path"}, status=400)
            return

        super().do_GET()

    def log_message(self, format: str, *args) -> None:  # quiet stdout logs
        pass


def make_viewer_handler(
    *,
    viewer_dir: Path = VIEWER_DIR,
    project_root: Path = ROOT,
    open_city_dir: Path | None = None,
):
    """Build an isolated ViewerHandler factory for CLI or tests without mutating global class state."""
    bound_root = project_root.resolve()
    bound_open_city = open_city_dir.resolve() if open_city_dir is not None else default_open_city_dir(bound_root)

    class BoundViewerHandler(ViewerHandler):
        pass

    BoundViewerHandler.project_root = bound_root
    BoundViewerHandler.open_city_dir = bound_open_city
    return partial(BoundViewerHandler, directory=str(viewer_dir.resolve()))


def main() -> None:
    ap = argparse.ArgumentParser(description="Serve Open Vilnius 3D MapLibre + SPZ + Open City viewer.")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8787)
    ap.add_argument(
        "--open-city-dir",
        type=Path,
        default=None,
        help="Optional directory containing open_city_v1 build assets (default: data/build/open_city_v1).",
    )
    args = ap.parse_args()

    handler = make_viewer_handler(
        viewer_dir=VIEWER_DIR,
        project_root=ROOT,
        open_city_dir=args.open_city_dir,
    )
    server = ThreadingHTTPServer((args.host, args.port), handler)
    status = build_open_city_status(args.open_city_dir or default_open_city_dir(ROOT))
    oc_note = f"open-city={'ready' if status['available'] else 'missing'}"
    print(
        f"Open Vilnius 3D viewer listening at http://{args.host}:{args.port}/ "
        f"(SPZ: /spz.html, City: /city.html, {oc_note})",
        flush=True,
    )
    server.serve_forever()


if __name__ == "__main__":
    main()
