#!/usr/bin/env python3
"""Maintainer-side DIAGNOSTIC scan reviewer for phone-scan bundles (v1.2).

IMPORTANT TRUST BOUNDARY (enforced in code):
  This tool operates in DIAGNOSTIC-ONLY HOLD mode until real Lidar_DR_LT alignment
  receipts and human privacy sign-off workflow are finalized:
    - Always exits HOLD (never auto-emits a publishable scan_record.json).
    - Decodes the contributor-hashed `.spz` directly, verifies `.spz` geometry matches
      `align_pts.npy` (blocking spoofed bundles), and renders headless multi-angle
      maintainer preview PNGs directly from the hashed `.spz` (never trusting
      contributor-supplied preview images).
    - Validates submission_draft.json against submission_draft.schema.json BEFORE any
      filesystem output path creation or remote network request.
    - Performs metric-scaled crop sizing, gravity alignment, bounded Sim(3) ICP with
      pose-ambiguity rejection, convex-hull GRPK linkage, and manifest hash verification.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import os
import shutil
import sys
import tempfile
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
from scipy.spatial import cKDTree
from shapely import from_wkb
from shapely.geometry import MultiPoint, Polygon

from pipeline.build_lod2 import _wgs84_to_deckgl_meter_offsets
from pipeline.geo import (
    lks94_to_ecef,
    lks94_to_wgs84,
    sha256_file,
    wgs84_to_lks94,
)
from pipeline.spz_preview import render_spz_previews
from pipeline.validate_schemas import load_validator, strict_json_loads

ROOT = Path(__file__).resolve().parent.parent
ASPRS_GROUND = 2
ASPRS_BUILDING = 6
TARGET_PHONE_EYE_HEIGHT_M = 1.55
EYE_HEIGHT_CORROBORATED_SCALE_BOUNDS = (0.65, 1.50)
HANDHELD_SCALE_BOUNDS_WITH_UP_PRIOR = (0.42, 1.50)
TRAJECTORY_SIM3_SCALE_BOUNDS = (0.85, 1.15)
TRAJECTORY_MAX_GRAVITY_TILT_DEG = 10.0
TRAJECTORY_MAX_RANSAC_UP_ANGLE_DEG = 15.0
TRAJECTORY_CAM_HEIGHT_BOUNDS_M = (0.75, 2.45)
TRAJECTORY_RESAMPLE_POINTS = 32
MIN_TRAJECTORY_PATH_LENGTH_M = 5.0
VILNIUS_ENU_ORIGIN_WGS84 = (25.28044, 54.688947)
VILNIUS_ENU_CONVENTION = "three_yup_row_major_grounded_ovl2_origin"
DEFAULT_MAX_CAMERA_UP_ANGLE_DEG = 35.0
MAX_ICP_GRAVITY_TILT_DEG = 20.0
ALLOWED_REMOTE_HOSTS = frozenset({"cdn.open-vilnius-3d.example"})


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ValueError(f"Redirects are disallowed during remote asset verification ({code} -> {newurl}).")


# ─────────────────────────── 1. Pre-validation & safe extraction ───────────────────────────
def validate_submission_draft(draft: dict[str, Any]) -> None:
    """Validate contributor submission_draft.json against restricted schema before any side effects."""
    errors = [e.message for e in load_validator("submission_draft.schema.json").iter_errors(draft)]
    if errors:
        raise ValueError("Invalid submission_draft.json: " + "; ".join(errors[:5]))


def safe_extract_bundle(
    zip_path: Path,
    dest_dir: Path,
    max_entries: int = 64,
    max_uncompressed_bytes: int = 100 * 1024 * 1024,
) -> Path:
    """Safely extract a zip bundle into a clean directory with zip-slip and size caps."""
    if dest_dir.exists():
        shutil.rmtree(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_resolved = dest_dir.resolve()

    with zipfile.ZipFile(zip_path) as zf:
        infos = zf.infolist()
        if len(infos) > max_entries:
            raise ValueError(f"Bundle exceeds max zip entries ({len(infos)} > {max_entries}).")
        total_bytes = 0
        for info in infos:
            if info.is_dir():
                continue
            member_path = (dest_resolved / info.filename).resolve()
            if not str(member_path).startswith(str(dest_resolved) + os.sep):
                raise ValueError(f"Zip-slip path traversal detected in bundle entry: {info.filename}")
            total_bytes += info.file_size
            if total_bytes > max_uncompressed_bytes:
                raise ValueError(f"Bundle exceeds max uncompressed size ({total_bytes} > {max_uncompressed_bytes}).")
            member_path.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, member_path.open("wb") as dst:
                shutil.copyfileobj(src, dst)
    return dest_dir


def resolve_confined_output_dir(review_root: Path, scan_id: str) -> Path:
    """Ensure scan output path stays strictly confined inside review_root."""
    root_res = review_root.resolve()
    cand = (root_res / scan_id).resolve()
    if cand.parent != root_res:
        raise ValueError(f"Unsafe scan_id escapes review root: {scan_id!r}")
    return cand


def load_strict_points_npy(path: Path, min_points: int = 30, max_points: int = 500_000) -> np.ndarray:
    """Load an (N, 3) finite numeric array with allow_pickle=False and point count caps."""
    arr = np.load(path, allow_pickle=False)
    if not isinstance(arr, np.ndarray) or arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"{path.name}: expected 2D (N, 3) numeric array, got shape {getattr(arr, 'shape', None)}")
    if not np.issubdtype(arr.dtype, np.floating) and not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(f"{path.name}: unsupported dtype {arr.dtype}")
    if len(arr) < min_points or len(arr) > max_points:
        raise ValueError(f"{path.name}: point count {len(arr)} outside allowed [{min_points}, {max_points}].")
    pts = arr.astype(np.float64)
    if not np.all(np.isfinite(pts)):
        raise ValueError(f"{path.name}: contains NaN or Inf values.")
    return pts


def extract_camera_up_prior(
    sparse_cams: Any,
    max_cameras: int = 20_000,
    min_mean_norm: float = 0.5,
    min_valid_fraction: float = 0.5,
) -> np.ndarray | None:
    """Derive a unit world-up prior from COLMAP sparse_cams.json camera rotations.

    Uses explicit `down_xyz` when present, falling back to row 1 of `w2c_3x4`
    (COLMAP camera +Y points image-down, so world-up is `-mean(down_xyz)`).
    Returns None if fewer than `min_valid_fraction` of cameras carry orientations or
    camera down vectors are too dispersed/canceling (`||mean_down|| < min_mean_norm`).
    """
    if not isinstance(sparse_cams, list) or len(sparse_cams) == 0:
        raise ValueError("sparse_cams.json must be a non-empty JSON array of camera records.")
    if len(sparse_cams) > max_cameras:
        raise ValueError(f"sparse_cams.json exceeds max camera count ({len(sparse_cams)} > {max_cameras}).")

    downs: list[np.ndarray] = []
    for idx, entry in enumerate(sparse_cams):
        if not isinstance(entry, dict):
            raise ValueError(f"sparse_cams.json[{idx}] must be an object.")
        raw_vec: Any = None
        if "down_xyz" in entry and entry["down_xyz"] is not None:
            raw_vec = entry["down_xyz"]
        elif "w2c_3x4" in entry and entry["w2c_3x4"] is not None:
            w2c = entry["w2c_3x4"]
            if (
                not isinstance(w2c, list)
                or len(w2c) != 3
                or not all(isinstance(row, list) and len(row) == 4 for row in w2c)
            ):
                raise ValueError(f"sparse_cams.json[{idx}].w2c_3x4 must be a 3x4 numeric matrix.")
            raw_vec = w2c[1][:3]
        else:
            continue

        if not isinstance(raw_vec, list) or len(raw_vec) != 3:
            raise ValueError(f"sparse_cams.json[{idx}] camera-down vector must have length 3.")
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in raw_vec):
            raise ValueError(f"sparse_cams.json[{idx}] camera-down vector contains non-numeric values.")
        vec = np.asarray(raw_vec, dtype=np.float64)
        norm = float(np.linalg.norm(vec))
        if not np.all(np.isfinite(vec)) or norm < 1e-6:
            raise ValueError(f"sparse_cams.json[{idx}] camera-down vector is non-finite or near-zero.")
        downs.append(vec / norm)

    if not downs or (len(downs) / len(sparse_cams)) < min_valid_fraction:
        return None
    mean_down = np.mean(np.vstack(downs), axis=0)
    mean_norm = float(np.linalg.norm(mean_down))
    if not np.isfinite(mean_norm) or mean_norm < min_mean_norm:
        return None
    return (-mean_down / mean_norm).astype(np.float64)


def load_camera_up_prior(path: Path, max_bytes: int = 25 * 1024 * 1024) -> np.ndarray | None:
    """Load and validate optional sparse_cams.json to compute a unit camera-up prior."""
    if not path.exists():
        return None
    size = path.stat().st_size
    if size > max_bytes:
        raise ValueError(f"{path.name} exceeds max size ({size} > {max_bytes}).")
    raw = strict_json_loads(path.read_text(encoding="utf-8"))
    return extract_camera_up_prior(raw)


def verify_remote_asset_sha256(
    url: str,
    expected_sha256: str,
    allowed_hosts: frozenset[str] = ALLOWED_REMOTE_HOSTS,
    max_bytes: int = 25 * 1024 * 1024,
) -> bool:
    """Download asset_url ONLY from allowlisted HTTPS hosts (no redirects) and compare SHA-256."""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme != "https" or not parsed.hostname:
        raise ValueError(f"Disallowed remote asset URL scheme: {url}")
    if parsed.hostname.lower() not in allowed_hosts:
        raise ValueError(f"Remote host '{parsed.hostname}' is not in allowed asset hosts {sorted(allowed_hosts)}.")
    opener = urllib.request.build_opener(_NoRedirectHandler)
    req = urllib.request.Request(url, headers={"User-Agent": "open-vilnius-3d-reviewer/0.2"})
    h = hashlib.sha256()
    total = 0
    with opener.open(req, timeout=60) as resp:
        while True:
            chunk = resp.read(1 << 16)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise ValueError(f"Remote asset exceeds max size ({total} > {max_bytes}).")
            h.update(chunk)
    return h.hexdigest() == expected_sha256


# ─────────────────────────── 2. Target clouds & manifest integrity ───────────────────────────
def verify_release_parquet_hashes(
    manifest_path: Path,
    expected_release: str,
    expected_tile_id: str,
    parquet_files: dict[str, Path],
) -> None:
    """Verify buildings/walls GeoParquet artifacts match the pinned release manifest SHA-256."""
    manifest = strict_json_loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("release_id") != expected_release:
        raise ValueError(f"Manifest release '{manifest.get('release_id')}' != draft base_release '{expected_release}'.")
    if manifest.get("tile_id") != expected_tile_id:
        raise ValueError(f"Manifest tile_id '{manifest.get('tile_id')}' != draft tile_id '{expected_tile_id}'.")
    by_name = {a["name"]: a["sha256"] for a in manifest.get("artifacts", [])}
    for name, fpath in parquet_files.items():
        if name not in by_name:
            raise ValueError(f"Artifact '{name}' missing from release manifest {manifest_path}.")
        actual = sha256_file(fpath)
        if actual != by_name[name]:
            raise ValueError(f"SHA-256 mismatch for {name}: file={actual[:12]} != manifest={by_name[name][:12]}.")


def load_lidar_crop(
    lidar_dir: Path,
    center_e: float,
    center_n: float,
    radius_m: float = 80.0,
    max_points: int = 240_000,
) -> tuple[np.ndarray, np.ndarray]:
    """Load ASPRS ground (2) and building (6) points separately within radius_m of (center_e, center_n)."""
    try:
        import laspy
    except ImportError as exc:
        raise RuntimeError(
            "laspy[lazrs] is required to read Lidar_DR_LT .laz sheets. "
            "Install with: uv pip install --python .venv/bin/python -e '.[lidar]'"
        ) from exc

    laz_files = sorted(list(lidar_dir.glob("*.laz")) + list(lidar_dir.glob("*.las")))
    if not laz_files:
        raise FileNotFoundError(
            f"No .laz/.las files found in {lidar_dir}. "
            "Download the 6 M 1:2000 Lidar_DR_LT sheets for E 581..584 km, N 6061..6063 km from geoportal.lt."
        )

    xmin, xmax = center_e - radius_m, center_e + radius_m
    ymin, ymax = center_n - radius_m, center_n + radius_m
    ground_chunks: list[np.ndarray] = []
    bldg_chunks: list[np.ndarray] = []

    for fp in laz_files:
        with laspy.open(fp) as reader:
            hdr = reader.header
            if hdr.x_max < xmin or hdr.x_min > xmax or hdr.y_max < ymin or hdr.y_min > ymax:
                continue
            for chunk in reader.chunk_iterator(2_000_000):
                x = np.asarray(chunk.x, dtype=np.float64)
                y = np.asarray(chunk.y, dtype=np.float64)
                z = np.asarray(chunk.z, dtype=np.float64)
                cls = np.asarray(chunk.classification, dtype=np.uint8)
                in_box = (x >= xmin) & (x <= xmax) & (y >= ymin) & (y <= ymax)
                if not np.any(in_box):
                    continue
                g_mask = in_box & (cls == ASPRS_GROUND)
                b_mask = in_box & (cls == ASPRS_BUILDING)
                if np.any(g_mask):
                    ground_chunks.append(np.column_stack([x[g_mask], y[g_mask], z[g_mask]]))
                if np.any(b_mask):
                    bldg_chunks.append(np.column_stack([x[b_mask], y[b_mask], z[b_mask]]))

    if not ground_chunks:
        raise ValueError(f"No ground LiDAR points within {radius_m} m of EPSG:3346 ({center_e:.1f}, {center_n:.1f}).")
    ground_pts = np.vstack(ground_chunks)
    bldg_pts = np.vstack(bldg_chunks) if bldg_chunks else np.empty((0, 3), dtype=np.float64)

    rng = np.random.default_rng(42)
    if len(ground_pts) > max_points // 2:
        ground_pts = ground_pts[rng.choice(len(ground_pts), size=max_points // 2, replace=False)]
    if len(bldg_pts) > max_points // 2:
        bldg_pts = bldg_pts[rng.choice(len(bldg_pts), size=max_points // 2, replace=False)]
    return ground_pts, bldg_pts


def sample_extruded_grpk_walls(
    walls_parquet: Path,
    center_e: float,
    center_n: float,
    radius_m: float,
    ground_z_m: float,
    extrude_height_m: float = 12.0,
    spacing_m: float = 0.5,
    buildings_parquet: Path | None = None,
) -> np.ndarray:
    """Sample vertical wall plane points from GRPK building_walls.parquet to supplement airborne LiDAR.

    When buildings_parquet carries real Lidar_DR_LT `z_ground_las07_m` and `z_roof_p90_las07_m`,
    each wall is extruded between its building's true LAS07 base and roof height (capped at 25 m
    above base for street-level relevance).
    """
    if not walls_parquet.exists():
        return np.empty((0, 3), dtype=np.float64)
    con = duckdb.connect()

    bldg_z: dict[str, tuple[float, float]] = {}
    if buildings_parquet is not None and buildings_parquet.exists():
        b_cols = {
            r[0]
            for r in con.execute("DESCRIBE SELECT * FROM read_parquet(?)", [str(buildings_parquet)]).fetchall()
        }
        if {"building_id", "z_ground_las07_m", "z_roof_p90_las07_m"}.issubset(b_cols):
            for bid, zg, zr in con.execute(
                "SELECT building_id, z_ground_las07_m, z_roof_p90_las07_m FROM read_parquet(?)",
                [str(buildings_parquet)],
            ).fetchall():
                if zg is not None and zr is not None and float(zr) > float(zg) + 1.5:
                    bldg_z[str(bid)] = (float(zg), min(float(zr), float(zg) + 25.0))

    w_cols = {r[0] for r in con.execute("DESCRIBE SELECT * FROM read_parquet(?)", [str(walls_parquet)]).fetchall()}
    if "building_id" in w_cols:
        rows = con.execute("SELECT building_id, geometry FROM read_parquet(?)", [str(walls_parquet)]).fetchall()
    else:
        rows = [(None, r[0]) for r in con.execute("SELECT geometry FROM read_parquet(?)", [str(walls_parquet)]).fetchall()]

    pts: list[np.ndarray] = []
    default_zs = np.arange(ground_z_m + 0.8, ground_z_m + extrude_height_m + 0.01, spacing_m)
    xmin, xmax = center_e - radius_m, center_e + radius_m
    ymin, ymax = center_n - radius_m, center_n + radius_m
    for bid, wkb in rows:
        if wkb is None:
            continue
        line = from_wkb(bytes(wkb))
        bx0, by0, bx1, by1 = line.bounds
        if bx1 < xmin or bx0 > xmax or by1 < ymin or by0 > ymax:
            continue
        coords = list(line.coords)
        if len(coords) < 2:
            continue
        (x1, y1), (x2, y2) = coords[0][:2], coords[-1][:2]
        length = math.hypot(x2 - x1, y2 - y1)
        n_steps = max(2, int(math.ceil(length / spacing_m)) + 1)
        ts = np.linspace(0.0, 1.0, n_steps)
        xs = x1 + ts * (x2 - x1)
        ys = y1 + ts * (y2 - y1)
        if bid is not None and str(bid) in bldg_z:
            zb, zt = bldg_z[str(bid)]
            zs = np.arange(zb + 0.8, zt + 0.01, spacing_m)
        else:
            zs = default_zs
        xx, zz = np.meshgrid(xs, zs)
        yy, _ = np.meshgrid(ys, zs)
        pts.append(np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()]))
    return np.vstack(pts) if pts else np.empty((0, 3), dtype=np.float64)


# ─────────────────────────── 3. Gravity alignment + bounded Sim(3) ICP + ambiguity check ───────────────────────────
def _rotation_between_vectors(v_from: np.ndarray, v_to: np.ndarray) -> np.ndarray:
    a = v_from / (np.linalg.norm(v_from) + 1e-12)
    b = v_to / (np.linalg.norm(v_to) + 1e-12)
    dot = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if dot > 1.0 - 1e-8:
        return np.eye(3, dtype=np.float64)
    if dot < -1.0 + 1e-8:
        ortho = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        axis = np.cross(a, ortho)
        axis /= np.linalg.norm(axis) + 1e-12
        return 2.0 * np.outer(axis, axis) - np.eye(3, dtype=np.float64)
    axis = np.cross(a, b)
    s = np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + K + K @ K * ((1.0 - dot) / (s * s + 1e-12))


def _validate_unit_up_prior(camera_up_prior: np.ndarray | None) -> np.ndarray | None:
    if camera_up_prior is None:
        return None
    vec = np.asarray(camera_up_prior, dtype=np.float64)
    if vec.shape != (3,) or not np.all(np.isfinite(vec)):
        raise ValueError(f"camera_up_prior must be a finite (3,) vector, got shape {vec.shape}.")
    norm = float(np.linalg.norm(vec))
    if norm < 1e-6:
        raise ValueError("camera_up_prior norm must be > 1e-6.")
    return vec / norm


def _split_ground_facade(z_above_ground_m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return (z_above_ground_m <= 1.0), (z_above_ground_m >= 1.5)


def validate_path_wgs84(path_wgs84: Any, max_vertices: int = 500) -> list[list[float]]:
    """Validate a trajectory polyline of 2..max_vertices finite WGS84 [lon, lat] waypoints."""
    if not isinstance(path_wgs84, list) or len(path_wgs84) < 2 or len(path_wgs84) > max_vertices:
        raise ValueError(f"path_wgs84 must be a list of 2..{max_vertices} [lon, lat] pairs.")
    out: list[list[float]] = []
    for idx, pair in enumerate(path_wgs84):
        if (
            not isinstance(pair, (list, tuple))
            or len(pair) != 2
            or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in pair)
        ):
            raise ValueError(f"path_wgs84[{idx}] must be a numeric [lon, lat] pair.")
        lon, lat = float(pair[0]), float(pair[1])
        if not (math.isfinite(lon) and math.isfinite(lat) and -180.0 <= lon <= 180.0 and -90.0 <= lat <= 90.0):
            raise ValueError(f"path_wgs84[{idx}] out of WGS84 bounds: {pair!r}.")
        out.append([lon, lat])
    return out


def _resample_polyline_2d(pts_2d: np.ndarray, k: int = TRAJECTORY_RESAMPLE_POINTS) -> tuple[np.ndarray, float]:
    """Resample a 2D polyline to k equal-arc-length samples, returning (resampled_k2, total_arc_length)."""
    arr = np.asarray(pts_2d, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2 or len(arr) < 2 or not np.all(np.isfinite(arr)):
        raise ValueError("Expected finite (N>=2, 2) polyline for resampling.")
    segs = np.linalg.norm(np.diff(arr, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(segs)])
    total = float(cum[-1])
    if not math.isfinite(total) or total <= 1e-6:
        raise ValueError("Degenerate zero-length trajectory polyline.")
    ts = np.linspace(0.0, total, max(2, int(k)))
    out = np.column_stack([np.interp(ts, cum, arr[:, 0]), np.interp(ts, cum, arr[:, 1])])
    return out, total


def _resample_polyline_3d_by_xy(pts_3d: np.ndarray, k: int = TRAJECTORY_RESAMPLE_POINTS) -> tuple[np.ndarray, float]:
    """Resample a 3D trajectory to k equal horizontal (XY) arc-length samples."""
    arr = np.asarray(pts_3d, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 3 or len(arr) < 2 or not np.all(np.isfinite(arr)):
        raise ValueError("Expected finite (N>=2, 3) trajectory for resampling.")
    segs = np.linalg.norm(np.diff(arr[:, :2], axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(segs)])
    total = float(cum[-1])
    if not math.isfinite(total) or total <= 1e-6:
        raise ValueError("Degenerate zero-length horizontal camera trajectory.")
    ts = np.linspace(0.0, total, max(2, int(k)))
    out = np.column_stack(
        [
            np.interp(ts, cum, arr[:, 0]),
            np.interp(ts, cum, arr[:, 1]),
            np.interp(ts, cum, arr[:, 2]),
        ]
    )
    return out, total


def load_path_wgs84_from_json(path_json: Path, scan_id: str) -> list[list[float]]:
    """Load and validate a scan's path_wgs84 from a list JSON, object JSON, or published catalog (fail-closed)."""
    raw_p = strict_json_loads(path_json.read_text(encoding="utf-8"))
    if isinstance(raw_p, list):
        return validate_path_wgs84(raw_p)
    if isinstance(raw_p, dict) and isinstance(raw_p.get("scans"), list):
        matched = next(
            (s for s in raw_p["scans"] if isinstance(s, dict) and s.get("scan_id") == scan_id),
            None,
        )
        if matched is None:
            raise ValueError(f"--path-wgs84-json catalog {path_json} has no entry for scan_id {scan_id!r}.")
        if matched.get("path_wgs84") is None:
            raise ValueError(f"--path-wgs84-json catalog entry {scan_id!r} has no path_wgs84 trajectory.")
        return validate_path_wgs84(matched["path_wgs84"])
    if isinstance(raw_p, dict) and raw_p.get("path_wgs84") is not None:
        return validate_path_wgs84(raw_p["path_wgs84"])
    raise ValueError(f"Unsupported or empty --path-wgs84-json structure in {path_json} for scan_id {scan_id!r}.")


def _umeyama_2d_sim2(src_2d: np.ndarray, dst_2d: np.ndarray) -> tuple[np.ndarray, float, float, np.ndarray, float]:
    """Compute proper 2D similarity transform (det(R)=+1) mapping src_2d -> dst_2d."""
    cs = src_2d.mean(axis=0)
    cd = dst_2d.mean(axis=0)
    P = src_2d - cs
    Q = dst_2d - cd
    var_p = float(np.mean(np.sum(P * P, axis=1)))
    if var_p <= 1e-12:
        raise ValueError("Zero-variance 2D source trajectory.")
    cov = (Q.T @ P) / max(len(src_2d), 1)
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(2, dtype=np.float64)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[1, 1] = -1.0
    R = U @ S @ Vt
    scale = float(np.sum(D * np.diag(S)) / var_p)
    yaw_rad = math.atan2(float(R[1, 0]), float(R[0, 0]))
    t = cd - scale * (R @ cs)
    pred = scale * (src_2d @ R.T) + t
    rmse = float(np.sqrt(np.mean(np.sum((pred - dst_2d) ** 2, axis=1))))
    return R, yaw_rad, scale, t, rmse


def estimate_trajectory_sim3_init(
    camera_centers: np.ndarray,
    path_wgs84: list[list[float]],
    camera_up_prior: np.ndarray | None = None,
    R_level: np.ndarray | None = None,
    resample_k: int = TRAJECTORY_RESAMPLE_POINTS,
) -> dict[str, Any]:
    """Initialize metric scale, heading (yaw), and EN translation from camera_centers <-> path_wgs84."""
    if camera_centers is None or camera_centers.ndim != 2 or camera_centers.shape[1] != 3 or len(camera_centers) < 2:
        raise ValueError("camera_centers (>= 2 finite 3D points) is required for trajectory-anchored Sim(3).")
    if not np.all(np.isfinite(camera_centers)):
        raise ValueError("camera_centers contains non-finite values.")

    valid_path = validate_path_wgs84(path_wgs84)
    path_3346 = np.array([wgs84_to_lks94(lon, lat) for lon, lat in valid_path], dtype=np.float64)
    Q, path_arc_m = _resample_polyline_2d(path_3346, k=resample_k)
    if path_arc_m < MIN_TRAJECTORY_PATH_LENGTH_M:
        raise ValueError(
            f"path_wgs84 length ({path_arc_m:.2f} m) is shorter than minimum {MIN_TRAJECTORY_PATH_LENGTH_M:.1f} m."
        )

    if R_level is not None:
        R_up = np.asarray(R_level, dtype=np.float64)
    else:
        up_prior = _validate_unit_up_prior(camera_up_prior)
        R_up = (
            _rotation_between_vectors(up_prior, np.array([0.0, 0.0, 1.0], dtype=np.float64))
            if up_prior is not None
            else np.eye(3, dtype=np.float64)
        )

    cams_u = camera_centers @ R_up.T
    cams_u_res, cam_arc_xy = _resample_polyline_3d_by_xy(cams_u, k=resample_k)
    P = cams_u_res[:, :2]
    # Map the equal-XY-arc-length resampled camera polyline back to raw scan space for unbiased anchoring
    cam_resampled_3d_raw = cams_u_res @ R_up
    cam_resampled_center_raw = cam_resampled_3d_raw.mean(axis=0)
    s_arc = path_arc_m / cam_arc_xy
    R_2d, yaw_rad, s_um, _, traj_rmse_m = _umeyama_2d_sim2(P, Q)
    s_init = s_um if (0.75 * s_arc <= s_um <= 1.35 * s_arc) else s_arc
    t_xy_init = Q.mean(axis=0) - s_init * (R_2d @ P.mean(axis=0))
    path_center = (float(Q[:, 0].mean()), float(Q[:, 1].mean()))
    return {
        "R_up": R_up,
        "s_init": float(s_init),
        "s_arc": float(s_arc),
        "s_umeyama": float(s_um),
        "yaw_init_rad": float(yaw_rad),
        "t_xy_init": t_xy_init.astype(np.float64),
        "path_center_3346": path_center,
        "path_3346_resampled": Q,
        "cam_resampled_3d_raw": cam_resampled_3d_raw,
        "cam_resampled_center_raw": cam_resampled_center_raw,
        "path_length_m": float(path_arc_m),
        "trajectory_rmse_m": float(traj_rmse_m),
    }


def compute_enu_world_transform(
    T_3346: np.ndarray,
    ground_elevation_las07_m: float,
    origin_wgs84: tuple[float, float] = VILNIUS_ENU_ORIGIN_WGS84,
) -> dict[str, Any]:
    """Convert raw->EPSG:3346+LAS07 matrix into Three.js +Y-up grounded ENU 4x4 aligned with OVL2 origin."""
    M = np.asarray(T_3346, dtype=np.float64)
    if M.shape != (4, 4) or not np.all(np.isfinite(M)):
        raise ValueError("T_3346 must be a finite 4x4 matrix.")
    if not math.isfinite(ground_elevation_las07_m):
        raise ValueError("ground_elevation_las07_m must be finite.")
    orig_lon, orig_lat = float(origin_wgs84[0]), float(origin_wgs84[1])

    basis_raw = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    basis_3346 = (basis_raw @ M[:3, :3].T) + M[:3, 3]
    lons = np.empty(4, dtype=np.float64)
    lats = np.empty(4, dtype=np.float64)
    for i in range(4):
        lons[i], lats[i] = lks94_to_wgs84(float(basis_3346[i, 0]), float(basis_3346[i, 1]))
    east_m, north_m = _wgs84_to_deckgl_meter_offsets(lons, lats, orig_lon, orig_lat)
    up_m = basis_3346[:, 2] - float(ground_elevation_las07_m)

    # Three.js right-handed +Y-up frame: (X = East, Y = Up grounded, Z = -North), det = +1
    basis_enu = np.column_stack([east_m, up_m, -north_m])
    t_enu = basis_enu[0]
    A_enu = np.column_stack([basis_enu[1] - t_enu, basis_enu[2] - t_enu, basis_enu[3] - t_enu])
    if float(np.linalg.det(A_enu)) <= 0.0:
        raise ValueError("Computed world_transform_enu_4x4 has non-positive determinant.")
    T_enu = np.eye(4, dtype=np.float64)
    T_enu[:3, :3] = A_enu
    T_enu[:3, 3] = t_enu
    scale_to_meters = float(np.cbrt(max(float(np.linalg.det(M[:3, :3])), 1e-18)))
    return {
        "world_transform_enu_4x4": [round(float(v), 6) for v in T_enu.ravel()],
        "world_transform_enu_origin_wgs84": [round(orig_lon, 6), round(orig_lat, 6)],
        "world_transform_enu_convention": VILNIUS_ENU_CONVENTION,
        "scale_to_meters": round(scale_to_meters, 6),
        "ground_elevation_las07_m": round(float(ground_elevation_las07_m), 3),
    }


def estimate_gravity_and_scale(
    scan_pts: np.ndarray,
    camera_centers: np.ndarray,
    camera_up_prior: np.ndarray | None = None,
    max_up_angle_deg: float = DEFAULT_MAX_CAMERA_UP_ANGLE_DEG,
) -> tuple[np.ndarray, float, float, float]:
    """Fit ground plane via RANSAC using camera trajectory & up-vector constraints, align +Z, estimate metric scale.

    Rejects planes that are vertical walls parallel to the walking trajectory by requiring:
      1. All cameras sit on the +normal side with low height variance (walking at roughly constant height).
      2. When `camera_up_prior` is provided (from `sparse_cams.json`), the ground normal must lie within
         `max_up_angle_deg` of camera-up (failing closed rather than snapping to a street-canyon wall).
      3. The plane is a LOWER boundary of the scene (<= 8% of scene points lie significantly below it).
    Returns (R_grav, init_scale, ground_z_scaled, metric_xy_span_m).
    """
    if camera_centers is None or len(camera_centers) < 2:
        raise ValueError("camera_centers.npy (>= 2 camera positions) is required for non-metric scan alignment.")
    if not (0.0 < max_up_angle_deg <= 89.0):
        raise ValueError(f"max_up_angle_deg must be in (0, 89], got {max_up_angle_deg}.")
    up_prior = _validate_unit_up_prior(camera_up_prior)
    cos_max_up = math.cos(math.radians(max_up_angle_deg)) if up_prior is not None else -1.0

    rng = np.random.default_rng(17)
    n = len(scan_pts)
    sample = scan_pts[rng.choice(n, size=min(n, 4000), replace=False)]
    span = float(np.linalg.norm(np.percentile(sample, 95, axis=0) - np.percentile(sample, 5, axis=0)))
    # Keep tolerance tight enough for long (100+ m) walks with waist-height cameras while absorbing curb/slope noise
    inlier_tol = max(0.015, 0.005 * span)
    min_cam_clearance = max(1e-4, 0.5 * inlier_tol)

    # When camera-up is known, bias RANSAC triple sampling toward points underneath the walking corridor
    # (in narrow street canyons ~85% of SfM points sit on vertical facades, starving uniform 3-point sampling)
    pools: list[tuple[np.ndarray, int]] = []
    if up_prior is not None:
        R_prior = _rotation_between_vectors(up_prior, np.array([0.0, 0.0, 1.0], dtype=np.float64))
        pts_u = sample @ R_prior.T
        cams_u = camera_centers @ R_prior.T
        xy_tree = cKDTree(cams_u[:, :2])
        d_xy, idx_c = xy_tree.query(pts_u[:, :2])
        below_near = (pts_u[:, 2] < cams_u[idx_c, 2]) & (d_xy <= max(0.25 * span, 1.0))
        if int(below_near.sum()) >= 60:
            pools.append((sample[below_near], 400))
        pools.append((sample, 240))
    else:
        pools.append((sample, 320))

    best_normal: np.ndarray | None = None
    best_d = 0.0
    best_count = -1

    for cand_pool, n_iters in pools:
        if len(cand_pool) < 3:
            continue
        for _ in range(n_iters):
            i0, i1, i2 = rng.choice(len(cand_pool), size=3, replace=False)
            p0, p1, p2 = cand_pool[i0], cand_pool[i1], cand_pool[i2]
            normal = np.cross(p1 - p0, p2 - p0)
            norm_len = float(np.linalg.norm(normal))
            if norm_len < 1e-9:
                continue
            normal /= norm_len
            d = -float(np.dot(normal, p0))

            # Orient normal so cameras sit on +normal side
            cam_signed = camera_centers @ normal + d
            if float(np.median(cam_signed)) < 0:
                normal = -normal
                d = -d
                cam_signed = -cam_signed

            # Enforce camera-up orientation prior (rejects vertical street-canyon facades)
            if up_prior is not None and float(np.dot(normal, up_prior)) < cos_max_up:
                continue

            med_cam_h = float(np.median(cam_signed))
            if med_cam_h <= min_cam_clearance or float(np.percentile(cam_signed, 5)) <= 0:
                continue
            # Walking cameras stay roughly constant height above ground
            if float(np.std(cam_signed)) > 0.25 * med_cam_h:
                continue

            signed = sample @ normal + d
            # Ground plane must be a lower boundary: reject vertical walls with points on both sides
            below_frac = float((signed < -2.0 * inlier_tol).mean())
            if below_frac > 0.08:
                continue

            cnt = int((np.abs(signed) <= inlier_tol).sum())
            if cnt > best_count:
                best_count = cnt
                best_normal = normal
                best_d = d
        if best_normal is not None and best_count >= 20:
            break

    if best_normal is None or best_count < 20:
        if up_prior is not None:
            raise ValueError(
                f"Failed to find a valid ground plane within {max_up_angle_deg:.1f} deg of camera-up prior."
            )
        raise ValueError("Failed to find a valid ground plane supporting the camera trajectory.")

    # Refine normal via SVD on ground inliers (keeping camera-up & positive-clearance invariants)
    signed = sample @ best_normal + best_d
    inliers = np.abs(signed) <= inlier_tol
    if int(inliers.sum()) >= 20:
        inlier_pts = sample[inliers]
        centered = inlier_pts - inlier_pts.mean(axis=0)
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        refined_n = vt[-1]
        if float(np.dot(refined_n, best_normal)) < 0:
            refined_n = -refined_n
        refined_n = refined_n / (np.linalg.norm(refined_n) + 1e-12)
        refined_d = -float(np.dot(refined_n, inlier_pts.mean(axis=0)))
        refined_cams = camera_centers @ refined_n + refined_d
        refined_med_h = float(np.median(refined_cams))
        refined_signed = sample @ refined_n + refined_d
        if (
            (up_prior is None or float(np.dot(refined_n, up_prior)) >= cos_max_up)
            and refined_med_h > min_cam_clearance
            and float(np.percentile(refined_cams, 5)) > 0
            and float(np.std(refined_cams)) <= 0.25 * refined_med_h
            and float((refined_signed < -2.0 * inlier_tol).mean()) <= 0.08
        ):
            best_normal = refined_n
            best_d = refined_d

    R_grav = _rotation_between_vectors(best_normal, np.array([0.0, 0.0, 1.0], dtype=np.float64))
    pts_g = scan_pts @ R_grav.T
    all_signed = scan_pts @ best_normal + best_d
    g_in = np.abs(all_signed) <= inlier_tol
    ground_z_raw = float(np.median(pts_g[g_in, 2])) if int(g_in.sum()) >= 10 else float(np.percentile(pts_g[:, 2], 10))

    cams_g = camera_centers @ R_grav.T
    med_h = float(np.median(cams_g[:, 2] - ground_z_raw))
    if med_h <= 1e-4:
        raise ValueError("Invalid camera height above ground plane; cannot estimate metric scale.")
    init_scale = TARGET_PHONE_EYE_HEIGHT_M / med_h
    pts_scaled = pts_g * init_scale
    metric_xy_span = float(
        math.hypot(
            float(np.percentile(pts_scaled[:, 0], 95) - np.percentile(pts_scaled[:, 0], 5)),
            float(np.percentile(pts_scaled[:, 1], 95) - np.percentile(pts_scaled[:, 1], 5)),
        )
    )
    return R_grav, float(init_scale), ground_z_raw * init_scale, metric_xy_span


def _umeyama_sim3(src: np.ndarray, dst: np.ndarray, scale_bounds: tuple[float, float]) -> tuple[np.ndarray, float, np.ndarray]:
    cs = src.mean(axis=0)
    cd = dst.mean(axis=0)
    P = src - cs
    Q = dst - cd
    var_p = float(np.mean(np.sum(P * P, axis=1)))
    cov = (Q.T @ P) / max(len(src), 1)
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3, dtype=np.float64)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1.0
    R = U @ S @ Vt
    raw_scale = float(np.sum(D * np.diag(S)) / max(var_p, 1e-12))
    scale = float(np.clip(raw_scale, scale_bounds[0], scale_bounds[1]))
    t = cd - scale * (R @ cs)
    return R, scale, t


def evaluate_alignment_gates(align_res: dict[str, Any], gates: dict[str, Any], ecef_delta_m: float = 0.0) -> tuple[bool, list[str]]:
    """Shared production acceptance predicate for alignment & geodesy metrics."""
    reasons: list[str] = []
    if align_res.get("reject_reason"):
        reasons.append(str(align_res["reject_reason"]))
    if align_res["icp_rmse_m"] > gates["max_icp_rmse_m"]:
        reasons.append(f"icp_rmse_m {align_res['icp_rmse_m']} > {gates['max_icp_rmse_m']}")
    if align_res["p90_error_m"] > gates["max_p90_error_m"]:
        reasons.append(f"p90_error_m {align_res['p90_error_m']} > {gates['max_p90_error_m']}")
    if align_res["ground_fitness"] < gates["min_ground_fitness"]:
        reasons.append(f"ground_fitness {align_res['ground_fitness']} < {gates['min_ground_fitness']}")
    if align_res["facade_fitness"] < gates["min_facade_fitness"]:
        reasons.append(f"facade_fitness {align_res['facade_fitness']} < {gates['min_facade_fitness']}")
    if align_res["gps_displacement_m"] > gates["max_gps_displacement_m"]:
        reasons.append(f"gps_displacement_m {align_res['gps_displacement_m']} > {gates['max_gps_displacement_m']}")
    if align_res.get("pose_ambiguity_margin", 1.0) < gates.get("min_pose_ambiguity_margin", 0.05):
        reasons.append(
            f"ambiguous competing pose (margin {align_res.get('pose_ambiguity_margin')} < {gates.get('min_pose_ambiguity_margin', 0.05)})"
        )
    if ecef_delta_m > gates["max_ecef_gps_delta_m"]:
        reasons.append(f"ecef_delta_m {ecef_delta_m:.1f} > {gates['max_ecef_gps_delta_m']}")
    return len(reasons) == 0, reasons


def align_scan_to_lidar(
    scan_pts: np.ndarray,
    lidar_ground_3346: np.ndarray,
    lidar_facade_3346: np.ndarray,
    gps_prior_3346: tuple[float, float],
    camera_centers: np.ndarray,
    yaw_steps: int = 24,
    scale_tolerance: tuple[float, float] | None = None,
    camera_up_prior: np.ndarray | None = None,
    max_up_angle_deg: float = DEFAULT_MAX_CAMERA_UP_ANGLE_DEG,
    path_wgs84: list[list[float]] | None = None,
    enu_origin_wgs84: tuple[float, float] = VILNIUS_ENU_ORIGIN_WGS84,
) -> dict[str, Any]:
    """Gravity-align and register scan via 2-phase rigid SE(3) -> bounded Sim(3) ICP with pose ambiguity check.

    When `path_wgs84` (>= 2 WGS84 waypoints along the walk) is provided, initializes scale, heading, and
    horizontal translation via 2D Umeyama between resampled `camera_centers` and `path_wgs84`, keeping ICP
    tightly bounded around the trajectory prior and falling back cleanly to `camera_up_prior` leveling if
    ground-plane RANSAC has sparse road coverage.
    """
    if scan_pts.ndim != 2 or scan_pts.shape[1] != 3 or len(scan_pts) < 30:
        raise ValueError(f"Expected (N>=30, 3) scan point array, got shape {scan_pts.shape}")
    if len(lidar_ground_3346) < 20 or len(lidar_facade_3346) < 20:
        raise ValueError("Both ground and building/facade target clouds (>=20 pts each) are required.")

    up_prior = _validate_unit_up_prior(camera_up_prior)
    use_trajectory = path_wgs84 is not None
    alignment_mode = "trajectory_path_wgs84_sim3" if use_trajectory else "legacy_single_gps_sim3"

    if scale_tolerance is not None:
        effective_scale_tol = scale_tolerance
    elif use_trajectory:
        effective_scale_tol = TRAJECTORY_SIM3_SCALE_BOUNDS
    else:
        # Only widen the lower scale floor to waist-height handheld capture (0.42 -> ~0.65 m) when a
        # camera-up prior constrains gravity; without a prior, preserve the tighter legacy (0.65, 1.50) bracket.
        effective_scale_tol = (
            HANDHELD_SCALE_BOUNDS_WITH_UP_PRIOR if up_prior is not None else EYE_HEIGHT_CORROBORATED_SCALE_BOUNDS
        )

    rng = np.random.default_rng(7)
    src_raw = scan_pts.astype(np.float64)
    if len(src_raw) > 5000:
        src_raw = src_raw[rng.choice(len(src_raw), size=5000, replace=False)]

    traj_info: dict[str, Any] | None = None
    traj_summary: dict[str, Any] | None = None
    ground_fallback_used = False
    if use_trajectory:
        # Try refined RANSAC ground normal first; only fall back to camera_up_prior leveling when up_prior is present.
        # If neither camera_up_prior nor a valid ground plane exists, fail closed instead of treating raw Z as up.
        ransac_err: ValueError | None = None
        R_grav: np.ndarray | None = None
        s0 = 1.0
        gz_scaled = 0.0
        try:
            R_cand, s_cand, gz_cand, _ = estimate_gravity_and_scale(
                src_raw,
                camera_centers,
                camera_up_prior=up_prior,
                max_up_angle_deg=max_up_angle_deg,
            )
            cand_traj = estimate_trajectory_sim3_init(
                camera_centers,
                path_wgs84,  # type: ignore[arg-type]
                camera_up_prior=up_prior,
                R_level=R_cand,
            )
            med_cam_h_raw = TARGET_PHONE_EYE_HEIGHT_M / max(s_cand, 1e-9)
            implied_h_at_traj_scale = med_cam_h_raw * cand_traj["s_init"]
            ransac_up_deg = (
                math.degrees(math.acos(float(np.clip((R_cand @ up_prior)[2], -1.0, 1.0))))
                if up_prior is not None
                else 0.0
            )
            if 0.55 <= implied_h_at_traj_scale <= 2.50 and ransac_up_deg <= TRAJECTORY_MAX_RANSAC_UP_ANGLE_DEG:
                R_grav = R_cand
                traj_info = cand_traj
                s0 = cand_traj["s_init"]
                gz_scaled = (gz_cand / max(s_cand, 1e-9)) * s0
                ground_fallback_used = False
            else:
                ransac_err = ValueError(
                    f"Ground-plane RANSAC inconsistent with trajectory prior "
                    f"(implied_h={implied_h_at_traj_scale:.2f} m, up_angle={ransac_up_deg:.1f} deg)."
                )
        except ValueError as exc:
            ransac_err = exc

        if R_grav is None or traj_info is None:
            if up_prior is None:
                raise ValueError(
                    "Trajectory-anchored Sim(3) requires either camera_up_prior (sparse_cams.json) or a valid ground plane "
                    f"supporting the camera trajectory ({ransac_err})."
                )
            base_traj = estimate_trajectory_sim3_init(
                camera_centers,
                path_wgs84,  # type: ignore[arg-type]
                camera_up_prior=up_prior,
            )
            R_grav = base_traj["R_up"]
            traj_info = base_traj
            s0 = base_traj["s_init"]
            cams_u = (camera_centers @ R_grav.T) * s0
            gz_scaled = float(np.median(cams_u[:, 2])) - TARGET_PHONE_EYE_HEIGHT_M
            ground_fallback_used = True

        traj_summary = {
            "path_length_m": round(traj_info["path_length_m"], 2),
            "s_init": round(traj_info["s_init"], 5),
            "s_arc": round(traj_info["s_arc"], 5),
            "s_umeyama": round(traj_info["s_umeyama"], 5),
            "yaw_init_deg": round(math.degrees(traj_info["yaw_init_rad"]), 2),
            "trajectory_rmse_m": round(traj_info["trajectory_rmse_m"], 2),
            "ground_fallback_used": ground_fallback_used,
            "anchor_local_raw": [round(float(v), 6) for v in traj_info["cam_resampled_center_raw"]],
        }
    else:
        R_grav, s0, gz_scaled, _ = estimate_gravity_and_scale(
            src_raw,
            camera_centers,
            camera_up_prior=up_prior,
            max_up_angle_deg=max_up_angle_deg,
        )

    src_grav = (src_raw @ R_grav.T) * s0
    cams_grav = (camera_centers @ R_grav.T) * s0
    cams_res_grav = (
        (traj_info["cam_resampled_3d_raw"] @ R_grav.T) * s0
        if (use_trajectory and traj_info is not None)
        else cams_grav
    )
    src_h_base = src_grav[:, 2] - gz_scaled

    min_s, max_s = effective_scale_tol
    if use_trajectory:
        coarse_grid = (0.90, 1.0, 1.10)
    else:
        coarse_grid = (0.48, 0.62, 0.80, 1.0, 1.24, 1.45)
    coarse_scales = tuple(s for s in coarse_grid if min_s <= s <= max_s) or (1.0,)

    # Precompute scale-consistent ground/facade masks for each coarse rung
    scale_masks: dict[float, tuple[np.ndarray, np.ndarray]] = {}
    valid_coarse_scales: list[float] = []
    for s_init in coarse_scales:
        mg_s, mf_s = _split_ground_facade(src_h_base * s_init)
        if int(mf_s.sum()) >= 25 and int(mg_s.sum()) >= 15:
            scale_masks[s_init] = (mg_s, mf_s)
            valid_coarse_scales.append(s_init)

    if not valid_coarse_scales:
        mg_default, mf_default = _split_ground_facade(src_h_base)
        g_cnt, f_cnt = int(mg_default.sum()), int(mf_default.sum())
        shortages = []
        if g_cnt < 15:
            shortages.append(f"ground points ({g_cnt} < 15)")
        if f_cnt < 25:
            shortages.append(f"vertical facade points ({f_cnt} < 25)")
        reason_detail = " and ".join(shortages) if shortages else f"ground ({g_cnt}) / facade ({f_cnt}) points across candidate scales"
        return {
            "backend": "scipy_bounded_sim3_split",
            "alignment_mode": alignment_mode,
            "trajectory_init": traj_summary,
            "scale_factor": round(s0, 5),
            "scale_to_meters": None,
            "ground_elevation_las07_m": None,
            "scale_ratio_vs_eye_height": None,
            "implied_camera_height_m": None,
            "scale_uncorroborated_warning": False,
            "warnings": [],
            "icp_rmse_m": 99.0,
            "p90_error_m": 99.0,
            "ground_fitness": 0.0,
            "facade_fitness": 0.0,
            "gps_displacement_m": 999.0,
            "pose_ambiguity_margin": 0.0,
            "gravity_tilt_deg": None,
            "camera_up_tilt_deg": None,
            "vertical_datum": "LAS07_approx_EGM2008_diagnostic",
            "matrix_3346_row_major": [float(v) for v in np.eye(4).ravel()],
            "matrix_ecef_row_major": [float(v) for v in np.eye(4).ravel()],
            "world_transform_enu_4x4": None,
            "world_transform_enu_origin_wgs84": [round(float(enu_origin_wgs84[0]), 6), round(float(enu_origin_wgs84[1]), 6)],
            "world_transform_enu_convention": VILNIUS_ENU_CONVENTION,
            "aligned_centroid_3346": [0.0, 0.0, 0.0],
            "aligned_bbox_3346": [0.0, 0.0, 0.0, 0.0],
            "vertical_bounds_m": [0.0, 0.0],
            "clip_polygon_3346": [],
            "clip_polygon_wgs84": [],
            "reject_reason": f"Insufficient {reason_detail} in scan.",
        }

    if use_trajectory and traj_info is not None:
        lg_xy_tree = cKDTree(lidar_ground_3346[:, :2])
        _, g_near_idx = lg_xy_tree.query(traj_info["path_3346_resampled"])
        target_gz = float(np.median(lidar_ground_3346[g_near_idx, 2]))
        anchor_en = traj_info["path_center_3346"]
    else:
        target_gz = float(np.median(lidar_ground_3346[:, 2]))
        anchor_en = (float(gps_prior_3346[0]), float(gps_prior_3346[1]))

    origin_3346 = np.array([anchor_en[0], anchor_en[1], target_gz], dtype=np.float64)
    dst_g = lidar_ground_3346 - origin_3346
    dst_f = lidar_facade_3346 - origin_3346
    dst_all = np.vstack([dst_g, dst_f])

    tree_g = cKDTree(dst_g)
    tree_f = cKDTree(dst_f)
    tree_all = cKDTree(dst_all)

    if use_trajectory and traj_info is not None:
        yaw_list = [traj_info["yaw_init_rad"] + math.radians(d) for d in (-12.0, -8.0, -4.0, 0.0, 4.0, 8.0, 12.0)]
        xy_offsets = np.array(
            [(ox, oy) for ox in (-6.0, -2.0, 2.0, 6.0) for oy in (-6.0, -2.0, 2.0, 6.0)],
            dtype=np.float64,
        )
    else:
        yaw_list = [2.0 * math.pi * k / yaw_steps for k in range(yaw_steps)]
        xy_offsets = np.array(
            [(ox, oy) for ox in (-12.0, -4.0, 4.0, 12.0) for oy in (-12.0, -4.0, 4.0, 12.0)],
            dtype=np.float64,
        )

    max_icp_tilt_deg = (
        TRAJECTORY_MAX_GRAVITY_TILT_DEG
        if (use_trajectory and up_prior is not None)
        else MAX_ICP_GRAVITY_TILT_DEG
    )
    cos_max_icp_tilt = math.cos(math.radians(max_icp_tilt_deg))
    cos_max_up = math.cos(math.radians(max_up_angle_deg)) if up_prior is not None else -1.0
    lg_xy_cand_tree = cKDTree(lidar_ground_3346[:, :2]) if use_trajectory else None

    # Pre-subsample ground/facade clouds per coarse scale once outside yaw loop
    coarse_subs: dict[float, tuple[np.ndarray, np.ndarray]] = {}
    for s_init in valid_coarse_scales:
        mg_s, mf_s = scale_masks[s_init]
        g_pts = src_grav[mg_s]
        f_pts = src_grav[mf_s]
        coarse_subs[s_init] = (
            g_pts[:: max(1, len(g_pts) // 120)],
            f_pts[:: max(1, len(f_pts) // 180)],
        )

    candidates: list[tuple[float, np.ndarray, float, np.ndarray, np.ndarray]] = []
    n_off = len(xy_offsets)
    for yaw in yaw_list:
        cy, sy = math.cos(yaw), math.sin(yaw)
        R_yaw = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        # Use arc-length-resampled camera mean in trajectory mode so translation matches 2D Umeyama t_xy_init
        # without being biased by stationary frame clusters along the walk.
        anchor_xy_src = cams_res_grav[:, :2] if use_trajectory else src_grav[:, :2]
        rot_xy = (anchor_xy_src @ R_yaw[:2, :2].T).mean(axis=0)

        best_off = (0.0, 0.0)
        best_s_init = valid_coarse_scales[0]
        best_off_d = float("inf")
        for s_init in valid_coarse_scales:
            sub_g_raw, sub_f_raw = coarse_subs[s_init]
            scaled_sub_g = s_init * (sub_g_raw @ R_yaw.T)
            scaled_sub_f = s_init * (sub_f_raw @ R_yaw.T)
            t0s = np.column_stack(
                [
                    xy_offsets[:, 0] - s_init * rot_xy[0],
                    xy_offsets[:, 1] - s_init * rot_xy[1],
                    np.full(n_off, -s_init * gz_scaled, dtype=np.float64),
                ]
            )
            # Batch all xy_offsets into single KDTree queries (avoids per-offset thread-pool overhead)
            qg = (scaled_sub_g[None, :, :] + t0s[:, None, :]).reshape(-1, 3)
            qf = (scaled_sub_f[None, :, :] + t0s[:, None, :]).reshape(-1, 3)
            dg_all, _ = tree_g.query(qg, workers=-1)
            df_all, _ = tree_f.query(qf, workers=-1)
            med_dg = np.median(dg_all.reshape(n_off, len(scaled_sub_g)), axis=1)
            med_df = np.median(df_all.reshape(n_off, len(scaled_sub_f)), axis=1)
            # Regularize log-scale so scale-degenerate open corners prefer s_init=1.0 while
            # real waist-height canyons (~2+ m residual gap at 1.0) still lock onto lower scales
            costs = 0.35 * med_dg + 0.65 * med_df + 0.85 * abs(math.log(s_init))
            bi = int(np.argmin(costs))
            if float(costs[bi]) < best_off_d:
                best_off_d = float(costs[bi])
                best_off = (float(xy_offsets[bi, 0]), float(xy_offsets[bi, 1]))
                best_s_init = s_init

        R_cur = R_yaw.copy()
        s_cur = best_s_init
        t_cur = np.array(
            [best_off[0] - s_cur * rot_xy[0], best_off[1] - s_cur * rot_xy[1], -s_cur * gz_scaled],
            dtype=np.float64,
        )
        is_g_cur, is_f_cur = scale_masks[best_s_init]

        # Phase A: Rigid SE(3) coarse lock (scale locked to coarse s_cur)
        for it in range(18):
            pts_cur = s_cur * (src_grav @ R_cur.T) + t_cur
            dg, ig = tree_g.query(pts_cur[is_g_cur], workers=-1)
            df, if_ = tree_f.query(pts_cur[is_f_cur], workers=-1)
            thresh = 8.0 if it < 6 else (3.0 if it < 12 else 1.2)
            mg, mf = dg <= thresh, df <= thresh
            if int(mg.sum()) + int(mf.sum()) < 30 or int(mf.sum()) < 15:
                break
            src_m = np.vstack([src_grav[is_g_cur][mg], src_grav[is_f_cur][mf]])
            dst_m = np.vstack([dst_g[ig[mg]], dst_f[if_[mf]]])
            R_cur, s_cur, t_cur = _umeyama_sim3(src_m, dst_m, scale_bounds=(s_cur, s_cur))
            if use_trajectory:
                cam_z_med = float(np.median((s_cur * (cams_grav @ R_cur.T) + t_cur)[:, 2]))
                clamped_z = float(np.clip(cam_z_med, TRAJECTORY_CAM_HEIGHT_BOUNDS_M[0], TRAJECTORY_CAM_HEIGHT_BOUNDS_M[1]))
                t_cur[2] += clamped_z - cam_z_med

        # Phase B: Bounded Sim(3) refinement (2.0 -> 1.0 -> 0.5 m avoids narrow-street cross-wall grabs)
        for it in range(16):
            is_g_cur, is_f_cur = _split_ground_facade(src_h_base * s_cur)
            if int(is_g_cur.sum()) < 10 or int(is_f_cur.sum()) < 20:
                break
            pts_cur = s_cur * (src_grav @ R_cur.T) + t_cur
            dg, ig = tree_g.query(pts_cur[is_g_cur], workers=-1)
            df, if_ = tree_f.query(pts_cur[is_f_cur], workers=-1)
            thresh = 2.0 if it < 5 else (1.0 if it < 11 else 0.5)
            mg, mf = dg <= thresh, df <= thresh
            if int(mg.sum()) + int(mf.sum()) < 30 or int(mf.sum()) < 20:
                break
            src_m = np.vstack([src_grav[is_g_cur][mg], src_grav[is_f_cur][mf]])
            dst_m = np.vstack([dst_g[ig[mg]], dst_f[if_[mf]]])
            R_cur, s_cur, t_cur = _umeyama_sim3(src_m, dst_m, scale_bounds=(min_s, max_s))
            if use_trajectory:
                cam_z_med = float(np.median((s_cur * (cams_grav @ R_cur.T) + t_cur)[:, 2]))
                clamped_z = float(np.clip(cam_z_med, TRAJECTORY_CAM_HEIGHT_BOUNDS_M[0], TRAJECTORY_CAM_HEIGHT_BOUNDS_M[1]))
                t_cur[2] += clamped_z - cam_z_med

        # Reject candidates that ICP tipped away from gravity/camera-up or drove cameras underground
        if float(R_cur[2, 2]) < cos_max_icp_tilt:
            continue
        if up_prior is not None and float(((R_cur @ R_grav) @ up_prior)[2]) < cos_max_up:
            continue
        if use_trajectory and lg_xy_cand_tree is not None:
            cams_cand_3346 = s_cur * (cams_grav @ R_cur.T) + t_cur + origin_3346
            _, cg_idx = lg_xy_cand_tree.query(cams_cand_3346[:, :2])
            cand_cam_h = float(np.median(cams_cand_3346[:, 2] - lidar_ground_3346[cg_idx, 2]))
            if not (TRAJECTORY_CAM_HEIGHT_BOUNDS_M[0] <= cand_cam_h <= TRAJECTORY_CAM_HEIGHT_BOUNDS_M[1]):
                continue

        is_g_fin, is_f_fin = _split_ground_facade(src_h_base * s_cur)
        if int(is_f_fin.sum()) < 25:
            continue
        pts_final = s_cur * (src_grav @ R_cur.T) + t_cur
        dg, _ = tree_g.query(pts_final[is_g_fin], workers=-1) if int(is_g_fin.sum()) else (np.empty(0), None)
        df, _ = tree_f.query(pts_final[is_f_fin], workers=-1)
        g_fit = float((dg <= 0.75).mean()) if len(dg) else 0.0
        f_fit = float((df <= 0.75).mean()) if len(df) else 0.0
        p90 = float(np.percentile(np.concatenate([dg, df]), 90))
        score = 0.4 * g_fit + 0.6 * f_fit - 0.25 * min(p90, 5.0) - 0.08 * abs(math.log(max(s_cur, 1e-6)))
        candidates.append((score, R_cur, s_cur, t_cur, pts_final.mean(axis=0)))

    if not candidates:
        return {
            "backend": "scipy_bounded_sim3_split",
            "alignment_mode": alignment_mode,
            "trajectory_init": traj_summary,
            "scale_factor": round(s0, 5),
            "scale_to_meters": None,
            "ground_elevation_las07_m": None,
            "scale_ratio_vs_eye_height": None,
            "implied_camera_height_m": None,
            "scale_uncorroborated_warning": False,
            "warnings": [],
            "icp_rmse_m": 99.0,
            "p90_error_m": 99.0,
            "ground_fitness": 0.0,
            "facade_fitness": 0.0,
            "gps_displacement_m": 999.0,
            "pose_ambiguity_margin": 0.0,
            "gravity_tilt_deg": None,
            "camera_up_tilt_deg": None,
            "vertical_datum": "LAS07_approx_EGM2008_diagnostic",
            "matrix_3346_row_major": [float(v) for v in np.eye(4).ravel()],
            "matrix_ecef_row_major": [float(v) for v in np.eye(4).ravel()],
            "world_transform_enu_4x4": None,
            "world_transform_enu_origin_wgs84": [round(float(enu_origin_wgs84[0]), 6), round(float(enu_origin_wgs84[1]), 6)],
            "world_transform_enu_convention": VILNIUS_ENU_CONVENTION,
            "aligned_centroid_3346": [0.0, 0.0, 0.0],
            "aligned_bbox_3346": [0.0, 0.0, 0.0, 0.0],
            "vertical_bounds_m": [0.0, 0.0],
            "clip_polygon_3346": [],
            "clip_polygon_wgs84": [],
            "reject_reason": "No upright Sim(3) candidate remained within gravity/camera-up tilt bounds.",
        }

    candidates.sort(key=lambda c: c[0], reverse=True)
    best_score, R_rel, s_rel, t_rel, best_centroid = candidates[0]

    # Pose ambiguity check: compare best score against best spatially/angularly distinct competitor
    ambiguity_margin = 1.0
    for sc, Rc, _, _, cen in candidates[1:]:
        rot_diff_deg = math.degrees(math.acos(float(np.clip((np.trace(R_rel.T @ Rc) - 1.0) / 2.0, -1.0, 1.0))))
        xy_diff_m = float(np.linalg.norm(best_centroid[:2] - cen[:2]))
        if rot_diff_deg > 25.0 or xy_diff_m > 3.0:
            ambiguity_margin = max(0.0, best_score - sc)
            break

    total_scale = float(s_rel * s0)
    R_total = R_rel @ R_grav
    t_total = t_rel + origin_3346
    gravity_tilt_deg = math.degrees(math.acos(float(np.clip(R_rel[2, 2], -1.0, 1.0))))
    camera_up_tilt_deg = (
        round(math.degrees(math.acos(float(np.clip((R_total @ up_prior)[2], -1.0, 1.0)))), 2)
        if up_prior is not None
        else None
    )

    T_3346 = np.eye(4, dtype=np.float64)
    T_3346[:3, :3] = total_scale * R_total
    T_3346[:3, 3] = t_total

    aligned_3346 = (src_raw @ T_3346[:3, :3].T) + T_3346[:3, 3]
    aligned_cams_3346 = (camera_centers @ T_3346[:3, :3].T) + T_3346[:3, 3]
    aligned_local = aligned_3346 - origin_3346
    aligned_centroid_3346 = aligned_3346.mean(axis=0)

    # Measure physical ground elevation under the aligned footprint + true camera height above LiDAR ground
    lg_xy_final_tree = cKDTree(lidar_ground_3346[:, :2])
    _, cam_g_idx = lg_xy_final_tree.query(aligned_cams_3346[:, :2])
    ground_under_cams_z = lidar_ground_3346[cam_g_idx, 2]
    ground_elevation_las07_m = float(np.median(ground_under_cams_z))
    if use_trajectory:
        implied_cam_h_m = float(np.median(aligned_cams_3346[:, 2] - ground_under_cams_z))
        scale_ratio_eye = implied_cam_h_m / TARGET_PHONE_EYE_HEIGHT_M
    else:
        implied_cam_h_m = float(TARGET_PHONE_EYE_HEIGHT_M * s_rel)
        scale_ratio_eye = float(s_rel)

    corrob_lo, corrob_hi = EYE_HEIGHT_CORROBORATED_SCALE_BOUNDS
    scale_uncorroborated = bool(scale_ratio_eye < corrob_lo or scale_ratio_eye > corrob_hi)
    warnings: list[str] = []
    if scale_uncorroborated:
        warnings.append(
            f"Scale not independently corroborated: ratio_vs_eye_height={scale_ratio_eye:.3f} outside "
            f"[{corrob_lo:.2f}, {corrob_hi:.2f}] (implied camera height {implied_cam_h_m:.2f} m; "
            "verify street width/landmarks to rule out scale-down fit into a narrower nearby alley)."
        )
    if up_prior is None:
        warnings.append(
            "camera_up_prior unavailable (sparse_cams.json missing or degenerate); ground-plane RANSAC ran unconstrained."
        )
    if ground_fallback_used:
        warnings.append(
            "Ground-plane RANSAC skipped/inconsistent; leveled using camera_up_prior + trajectory scale."
        )
    if (
        use_trajectory
        and traj_info is not None
        and traj_info["trajectory_rmse_m"] > max(4.0, 0.06 * traj_info["path_length_m"])
    ):
        warnings.append(
            f"High trajectory_rmse_m ({traj_info['trajectory_rmse_m']:.2f} m over {traj_info['path_length_m']:.1f} m): "
            "verify path_wgs84 waypoint shape and start->end capture order."
        )

    is_src_ground, is_src_facade = _split_ground_facade(src_h_base * s_rel)
    dg, _ = tree_g.query(aligned_local[is_src_ground], workers=-1) if int(is_src_ground.sum()) else (np.empty(0), None)
    df, _ = tree_f.query(aligned_local[is_src_facade], workers=-1) if int(is_src_facade.sum()) else (np.empty(0), None)
    da, _ = tree_all.query(aligned_local, workers=-1)

    ground_fitness = float((dg <= 0.75).mean()) if len(dg) else 0.0
    facade_fitness = float((df <= 0.75).mean()) if len(df) else 0.0
    inliers = da <= 0.75
    icp_rmse = float(np.sqrt(np.mean(da[inliers] ** 2))) if np.any(inliers) else 99.0
    p90_error = float(np.percentile(da, 90))
    if use_trajectory and traj_info is not None:
        cam_res_3346 = (traj_info["cam_resampled_3d_raw"] @ T_3346[:3, :3].T) + T_3346[:3, 3]
        cam_centroid_en = cam_res_3346[:, :2].mean(axis=0)
        gps_disp = float(math.hypot(cam_centroid_en[0] - anchor_en[0], cam_centroid_en[1] - anchor_en[1]))
    else:
        gps_disp = float(math.hypot(aligned_centroid_3346[0] - gps_prior_3346[0], aligned_centroid_3346[1] - gps_prior_3346[1]))

    # Local -> geoid-corrected EPSG:4978 ECEF via 4 orthogonal basis points in raw frame
    basis_raw = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float64)
    basis_3346 = (basis_raw @ T_3346[:3, :3].T) + T_3346[:3, 3]
    ecef_pts = []
    datum_label = ""
    for p in basis_3346:
        ex, ey, ez, datum_label = lks94_to_ecef(float(p[0]), float(p[1]), float(p[2]))
        ecef_pts.append([ex, ey, ez])
    basis_ecef = np.array(ecef_pts, dtype=np.float64)
    t_ecef = basis_ecef[0]
    M_ecef = np.column_stack([basis_ecef[1] - t_ecef, basis_ecef[2] - t_ecef, basis_ecef[3] - t_ecef])
    T_ecef = np.eye(4, dtype=np.float64)
    T_ecef[:3, :3] = M_ecef
    T_ecef[:3, 3] = t_ecef

    enu_meta = compute_enu_world_transform(
        T_3346,
        ground_elevation_las07_m=ground_elevation_las07_m,
        origin_wgs84=enu_origin_wgs84,
    )

    hull = MultiPoint(aligned_3346[:, :2]).convex_hull.buffer(1.0, join_style="mitre").simplify(0.5)
    ring_3346 = [[round(float(x), 2), round(float(y), 2)] for x, y in hull.exterior.coords] if hasattr(hull, "exterior") else []
    ring_wgs84 = [[round(lon, 6), round(lat, 6)] for x, y in ring_3346 for lon, lat in [lks94_to_wgs84(x, y)]]

    return {
        "backend": "scipy_bounded_sim3_split",
        "alignment_mode": alignment_mode,
        "trajectory_init": traj_summary,
        "scale_factor": round(total_scale, 5),
        "scale_to_meters": enu_meta["scale_to_meters"],
        "ground_elevation_las07_m": enu_meta["ground_elevation_las07_m"],
        "scale_ratio_vs_eye_height": round(float(scale_ratio_eye), 4),
        "implied_camera_height_m": round(implied_cam_h_m, 2),
        "scale_uncorroborated_warning": scale_uncorroborated,
        "warnings": warnings,
        "icp_rmse_m": round(icp_rmse, 4),
        "p90_error_m": round(p90_error, 4),
        "ground_fitness": round(ground_fitness, 4),
        "facade_fitness": round(facade_fitness, 4),
        "gps_displacement_m": round(gps_disp, 2),
        "pose_ambiguity_margin": round(ambiguity_margin, 4),
        "gravity_tilt_deg": round(gravity_tilt_deg, 2),
        "camera_up_tilt_deg": camera_up_tilt_deg,
        "vertical_datum": datum_label,
        "matrix_3346_row_major": [round(float(v), 6) for v in T_3346.ravel()],
        "matrix_ecef_row_major": [round(float(v), 6) for v in T_ecef.ravel()],
        "world_transform_enu_4x4": enu_meta["world_transform_enu_4x4"],
        "world_transform_enu_origin_wgs84": enu_meta["world_transform_enu_origin_wgs84"],
        "world_transform_enu_convention": enu_meta["world_transform_enu_convention"],
        "aligned_centroid_3346": [round(float(v), 2) for v in aligned_centroid_3346],
        "aligned_bbox_3346": [
            round(float(aligned_3346[:, 0].min()), 2),
            round(float(aligned_3346[:, 1].min()), 2),
            round(float(aligned_3346[:, 0].max()), 2),
            round(float(aligned_3346[:, 1].max()), 2),
        ],
        "vertical_bounds_m": [
            round(float(np.percentile(aligned_3346[:, 2], 1)), 2),
            round(float(np.percentile(aligned_3346[:, 2], 99)), 2),
        ],
        "clip_polygon_3346": ring_3346,
        "clip_polygon_wgs84": ring_wgs84,
    }


def check_ecef_vs_gps_plausibility(
    matrix_ecef_row_major: list[float],
    gps_prior_wgs84: list[float],
    z_las07_approx_m: float,
    anchor_local: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> float:
    """Measure ECEF distance between transformed physical anchor point and geoid-corrected GPS prior."""
    e, n = wgs84_to_lks94(gps_prior_wgs84[0], gps_prior_wgs84[1])
    gx, gy, gz, _ = lks94_to_ecef(e, n, z_las07_approx_m)
    M = np.array(matrix_ecef_row_major, dtype=np.float64).reshape(4, 4)
    p_ecef = M @ np.array([anchor_local[0], anchor_local[1], anchor_local[2], 1.0], dtype=np.float64)
    return float(math.sqrt((p_ecef[0] - gx) ** 2 + (p_ecef[1] - gy) ** 2 + (p_ecef[2] - gz) ** 2))


def find_linked_buildings_and_walls(
    buildings_parquet: Path,
    walls_parquet: Path,
    clip_polygon_3346: list[list[float]],
    pad_m: float = 2.0,
) -> tuple[list[str], list[str]]:
    """Intersect actual aligned convex-hull footprint with GRPK building polygons & wall segments.

    Guarantees wall-parent consistency: every returned wall's parent building_id is included in
    linked_buildings, and conservative envelope filtering avoids dropping large buildings.
    """
    if len(clip_polygon_3346) < 4:
        return [], []
    scan_poly = Polygon(clip_polygon_3346).buffer(pad_m)
    sxmin, symin, sxmax, symax = scan_poly.bounds
    linked_buildings: set[str] = set()
    linked_walls: set[str] = set()
    con = duckdb.connect()

    if buildings_parquet.exists():
        rows = con.execute("SELECT building_id, geometry FROM read_parquet(?)", [str(buildings_parquet)]).fetchall()
        for bid, wkb in rows:
            if wkb is None:
                continue
            g = from_wkb(bytes(wkb))
            bx0, by0, bx1, by1 = g.bounds
            if bx1 < sxmin or bx0 > sxmax or by1 < symin or by0 > symax:
                continue
            if g.intersects(scan_poly):
                linked_buildings.add(str(bid))

    if walls_parquet.exists():
        rows = con.execute("SELECT wall_id, building_id, geometry FROM read_parquet(?)", [str(walls_parquet)]).fetchall()
        for wid, bid, wkb in rows:
            if wkb is None:
                continue
            g = from_wkb(bytes(wkb))
            bx0, by0, bx1, by1 = g.bounds
            if bx1 < sxmin or bx0 > sxmax or by1 < symin or by0 > symax:
                continue
            if g.intersects(scan_poly):
                linked_walls.add(str(wid))
                linked_buildings.add(str(bid))

    return sorted(linked_buildings), sorted(linked_walls)


# ─────────────────────────── 4. Strict VLM parser (used only on maintainer-rendered previews) ───────────────────────────
def parse_strict_vlm_verdict(raw: dict[str, Any], auditor: str) -> dict[str, Any]:
    """Fail-closed parser ensuring booleans are real JSON bools (rejects string 'false')."""
    out: dict[str, Any] = {
        "gdpr_clear": False,
        "geometry_ok": False,
        "location_match": False,
        "weather": "unknown",
        "auditor": auditor,
        "audited_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "notes": str(raw.get("notes", "")),
        "observed_street_attributes": raw.get("observed_street_attributes") if isinstance(raw.get("observed_street_attributes"), dict) else None,
    }
    for k in ("gdpr_clear", "geometry_ok", "location_match"):
        val = raw.get(k)
        if not isinstance(val, bool):
            out["notes"] = f"Fail-closed: VLM field '{k}' was non-boolean ({type(val).__name__}: {val!r}). " + out["notes"]
            out[k] = False
        else:
            out[k] = val
    w = raw.get("weather")
    if w in {"sunny", "overcast", "rain", "snow", "dusk_night", "unknown"}:
        out["weather"] = w
    return out


# ─────────────────────────── 5. Non-circular synthetic Sim(3) self-test ───────────────────────────
def run_synthetic_self_test() -> int:
    """Verify non-metric tilted Sim(3) true recovery + flat-ground rejection using production gate predicate."""
    rng = np.random.default_rng(123)
    cx, cy, cz = 582305.0, 6062936.0, 118.0
    gates = strict_json_loads((ROOT / "config" / "pilot_tile.json").read_text(encoding="utf-8"))["review_gates"]

    gx = rng.uniform(-22, 22, 18000)
    gy = rng.uniform(-18, 18, 18000)
    gz = np.zeros_like(gx) + rng.normal(0, 0.02, len(gx))
    lidar_g = np.column_stack([gx, gy, gz]) + np.array([cx, cy, cz])

    w1x = rng.uniform(-16, 16, 4500)
    w1y = np.full(4500, 10.0) + rng.normal(0, 0.02, 4500)
    w1z = rng.uniform(0.5, 14.0, 4500)
    w2x = np.full(3500, -16.0) + rng.normal(0, 0.02, 3500)
    w2y = rng.uniform(-12, 10, 3500)
    w2z = rng.uniform(0.5, 14.0, 3500)
    lidar_f = np.vstack([np.column_stack([w1x, w1y, w1z]), np.column_stack([w2x, w2y, w2z])]) + np.array([cx, cy, cz])

    true_scale = 0.37
    ay, ap_, ar = map(math.radians, (58.0, 18.0, -12.0))
    Rz = np.array([[math.cos(ay), -math.sin(ay), 0], [math.sin(ay), math.cos(ay), 0], [0, 0, 1]])
    Ry = np.array([[math.cos(ap_), 0, math.sin(ap_)], [0, 1, 0], [-math.sin(ap_), 0, math.cos(ap_)]])
    Rx = np.array([[1, 0, 0], [0, math.cos(ar), -math.sin(ar)], [0, math.sin(ar), math.cos(ar)]])
    R_true_to_raw = (Rx @ Ry @ Rz).T

    sg = np.column_stack([rng.uniform(-14, 14, 700), rng.uniform(-10, 9.5, 700), rng.normal(0, 0.03, 700)])
    sf1 = np.column_stack([rng.uniform(-14, 14, 600), np.full(600, 10.0) + rng.normal(0, 0.03, 600), rng.uniform(1.0, 11.0, 600)])
    sf2 = np.column_stack([np.full(500, -16.0) + rng.normal(0, 0.03, 500), rng.uniform(-10, 9.5, 500), rng.uniform(1.0, 11.0, 500)])
    true_world_local = np.vstack([sg, sf1, sf2])
    cams_world_local = np.column_stack([np.linspace(-10, 10, 40), np.full(40, 2.0), np.full(40, 1.55)])

    raw_offset = np.array([1.7, -2.3, 0.9])
    scan_raw = (true_world_local @ R_true_to_raw.T) * true_scale + raw_offset
    cams_raw = (cams_world_local @ R_true_to_raw.T) * true_scale + raw_offset

    res = align_scan_to_lidar(scan_raw, lidar_g, lidar_f, (cx + 4.5, cy - 3.8), camera_centers=cams_raw)
    T_rec = np.array(res["matrix_3346_row_major"]).reshape(4, 4)
    recovered_world = (scan_raw @ T_rec[:3, :3].T) + T_rec[:3, 3]
    true_world = true_world_local + np.array([cx, cy, cz])
    true_err_m = float(np.sqrt(np.mean(np.sum((recovered_world - true_world) ** 2, axis=1))))

    passed, reasons = evaluate_alignment_gates(res, gates)
    print(json.dumps({"synthetic_sim3_recovery": res, "true_3d_error_m": round(true_err_m, 4), "gate_passed": passed}, indent=2))
    if not passed or true_err_m > 0.25:
        print(f"FAIL: Sim(3) recovery error={true_err_m:.3f} m, reasons={reasons}", file=sys.stderr)
        return 1

    # Flat ground-only scan MUST be rejected by shared production gate
    flat_raw = (sg @ R_true_to_raw.T) * true_scale + raw_offset
    res_flat = align_scan_to_lidar(flat_raw, lidar_g, lidar_f, (cx, cy), camera_centers=cams_raw)
    flat_passed, _ = evaluate_alignment_gates(res_flat, gates)
    if flat_passed:
        print("FAIL: flat ground-only scan should have been rejected!", file=sys.stderr)
        return 1

    print(f"PASS: Sim(3) true-transform error={true_err_m:.3f} m; flat-ground scan cleanly rejected.")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Diagnostic LiDAR Sim(3) alignment reviewer (never auto-approves).")
    ap.add_argument("--bundle", type=Path, help="Path to contributor scan_bundle.zip (or trusted local dir).")
    ap.add_argument("--trust-local-dir", action="store_true", help="Required to pass an already-extracted directory.")
    ap.add_argument("--lidar-dir", type=Path, default=ROOT / "data" / "raw" / "lidar")
    ap.add_argument("--config", type=Path, default=ROOT / "config" / "pilot_tile.json")
    ap.add_argument("--parquet-dir", type=Path, default=ROOT / "data" / "parquet")
    ap.add_argument("--review-root", type=Path, default=ROOT / "data" / "review_out")
    ap.add_argument(
        "--path-wgs84-json",
        type=Path,
        default=None,
        help="Optional JSON file containing a [[lon, lat], ...] trajectory array (or a published_scans.json catalog matching scan_id) to anchor Sim(3) initialization.",
    )
    ap.add_argument("--verify-remote-url", action="store_true", help="Verify asset_url SHA-256 on allowlisted HTTPS CDN.")
    ap.add_argument(
        "--render-previews-only",
        action="store_true",
        help="Decode .spz, verify SHA-256 + align_pts consistency, and render headless maintainer previews without LiDAR alignment (always exits HOLD).",
    )
    ap.add_argument("--self-test-synthetic", action="store_true", help="Run non-circular Sim(3) self-test.")
    args = ap.parse_args()

    if args.self_test_synthetic:
        return run_synthetic_self_test()
    if not args.bundle:
        ap.error("--bundle is required unless --self-test-synthetic is set.")

    cfg = strict_json_loads(args.config.read_text(encoding="utf-8"))
    gates = cfg["review_gates"]

    # Extract into an isolated temp dir first so untrusted scan_id NEVER controls paths before validation
    with tempfile.TemporaryDirectory(prefix="ov3d_review_") as tmp:
        tmp_path = Path(tmp)
        if args.bundle.is_dir():
            if not args.trust_local_dir:
                raise ValueError("Directory input requires --trust-local-dir; zip bundles are recommended.")
            work_dir = args.bundle
        else:
            work_dir = safe_extract_bundle(
                args.bundle,
                tmp_path / "extracted",
                max_entries=int(gates["max_bundle_zip_entries"]),
                max_uncompressed_bytes=int(gates["max_bundle_uncompressed_mb"] * 1024 * 1024),
            )

        draft = strict_json_loads((work_dir / "submission_draft.json").read_text(encoding="utf-8"))
        validate_submission_draft(draft)

        # Now scan_id is schema-validated; confine output strictly inside review_root
        out_dir = resolve_confined_output_dir(args.review_root, draft["scan_id"])
        out_dir.mkdir(parents=True, exist_ok=True)

        splat_candidates = sorted(list(work_dir.glob("*.spz")) + list(work_dir.glob("*.glb")))
        if len(splat_candidates) != 1:
            raise ValueError(f"Expected exactly 1 .spz/.glb asset in bundle, found {len(splat_candidates)}.")
        asset_path = splat_candidates[0]
        asset_bytes = asset_path.read_bytes()
        size_mb = len(asset_bytes) / (1024 * 1024)
        if size_mb > gates["max_spz_mb"]:
            raise ValueError(f"Splat asset exceeds max_spz_mb ({size_mb:.2f} > {gates['max_spz_mb']}).")
        asset_sha = hashlib.sha256(asset_bytes).hexdigest()
        if asset_sha != draft["asset_sha256"]:
            raise ValueError(
                f"Bundle asset SHA-256 mismatch: actual {asset_sha[:16]}... != draft {draft['asset_sha256'][:16]}..."
            )

        align_pts = load_strict_points_npy(work_dir / "align_pts.npy", min_points=30)
        cam_pts = load_strict_points_npy(work_dir / "camera_centers.npy", min_points=2)
        camera_up_prior = load_camera_up_prior(work_dir / "sparse_cams.json")

        # Decode the actual hashed .spz, verify geometry consistency vs align_pts.npy, and render maintainer previews
        spz_audit: dict[str, Any] | None = None
        if asset_path.suffix.lower() == ".spz":
            spz_audit = render_spz_previews(
                asset_path,
                out_dir / "previews",
                camera_centers=cam_pts,
                align_pts=align_pts,
            )
            consistency = spz_audit.get("alignment_consistency") or {}
            if not consistency.get("consistent", False):
                raise ValueError(
                    "SPZ-to-align_pts consistency check failed: " + str(consistency.get("reason", "mismatch"))
                )

        if args.render_previews_only:
            diagnostic = {
                "mode": "diagnostic_previews_only_cannot_approve",
                "verdict": "HOLD",
                "hold_reason": (
                    "Preview-only run: LiDAR Sim(3) alignment and human GDPR sign-off have not been completed."
                ),
                "scan_id": draft["scan_id"],
                "tile_id": draft["tile_id"],
                "base_release": draft["base_release"],
                "asset_sha256": asset_sha,
                "asset_size_bytes": len(asset_bytes),
                "spz_audit": spz_audit,
            }
            (out_dir / "diagnostic_report.json").write_text(json.dumps(diagnostic, indent=2) + "\n", encoding="utf-8")
            sheet_name = ((spz_audit or {}).get("contact_sheet") or {}).get("file", "none")
            report = "\n".join(
                [
                    f"# Maintainer SPZ Preview Report: `{draft['scan_id']}`",
                    "",
                    "- **Verdict:** `HOLD (PREVIEWS RENDERED FROM HASHED .SPZ — LIDAR ALIGNMENT & HUMAN GDPR SIGNOFF PENDING)`",
                    f"- **Decoded SPZ:** v`{(spz_audit or {}).get('spz_version')}`, `{(spz_audit or {}).get('spz_num_points')}` Gaussians, SHA-256 `{asset_sha[:16]}...`",
                    f"- **SPZ vs align_pts consistency:** `PASS` (norm_median_nn=`{((spz_audit or {}).get('alignment_consistency') or {}).get('normalized_median_nn_error')}`)",
                    f"- **Maintainer contact sheet:** `{out_dir / 'previews' / sheet_name}`",
                ]
            )
            (out_dir / "REVIEW_REPORT.md").write_text(report + "\n", encoding="utf-8")
            print(report)
            return 2

        # Verify release manifest hashes before spatial linkage
        buildings_pq = args.parquet_dir / "buildings.parquet"
        walls_pq = args.parquet_dir / "building_walls.parquet"
        manifest_path = args.parquet_dir / "manifest.json"
        if manifest_path.exists():
            verify_release_parquet_hashes(
                manifest_path,
                draft["base_release"],
                draft["tile_id"],
                {"buildings.parquet": buildings_pq, "building_walls.parquet": walls_pq},
            )

        # Resolve optional path_wgs84 trajectory prior from CLI JSON or catalog (fail-closed if flag is passed)
        path_wgs84: list[list[float]] | None = None
        if args.path_wgs84_json is not None:
            path_wgs84 = load_path_wgs84_from_json(args.path_wgs84_json, draft["scan_id"])

        # Estimate metric span FIRST (in meters, not arbitrary COLMAP units) to size LiDAR crop safely
        if path_wgs84 is not None:
            R_pre_level: np.ndarray | None = None
            if camera_up_prior is None:
                R_pre_level, _, _, _ = estimate_gravity_and_scale(align_pts, cam_pts, camera_up_prior=None)
            traj_pre = estimate_trajectory_sim3_init(
                cam_pts, path_wgs84, camera_up_prior=camera_up_prior, R_level=R_pre_level
            )
            initial_metric_span_m = traj_pre["path_length_m"]
            ce, cn = traj_pre["path_center_3346"]
            crop_radius_m = max(75.0, min(260.0, initial_metric_span_m * 0.75 + 50.0))
            ecef_anchor_wgs84 = list(lks94_to_wgs84(ce, cn))
            ecef_anchor_local = tuple(float(v) for v in traj_pre["cam_resampled_center_raw"])
            init_s0 = traj_pre["s_init"]
        else:
            _, init_s0, _, initial_metric_span_m = estimate_gravity_and_scale(
                align_pts, cam_pts, camera_up_prior=camera_up_prior
            )
            crop_radius_m = max(65.0, min(220.0, initial_metric_span_m + 45.0))
            lon, lat = draft["gps_prior_wgs84"]
            ce, cn = wgs84_to_lks94(lon, lat)
            ecef_anchor_wgs84 = draft["gps_prior_wgs84"]
            ecef_anchor_local = tuple(float(v) for v in align_pts.mean(axis=0))

        lidar_g, lidar_b = load_lidar_crop(args.lidar_dir, ce, cn, radius_m=crop_radius_m)
        grpk_walls_pts = sample_extruded_grpk_walls(
            walls_pq,
            ce,
            cn,
            radius_m=crop_radius_m,
            ground_z_m=float(np.median(lidar_g[:, 2])),
            buildings_parquet=buildings_pq,
        )
        lidar_f = np.vstack([lidar_b, grpk_walls_pts]) if len(grpk_walls_pts) else lidar_b

        align_res = align_scan_to_lidar(
            align_pts,
            lidar_g,
            lidar_f,
            (ce, cn),
            camera_centers=cam_pts,
            camera_up_prior=camera_up_prior,
            path_wgs84=path_wgs84,
        )
        effective_init_s0 = (
            float(align_res["trajectory_init"]["s_init"])
            if (align_res.get("trajectory_init") and align_res["trajectory_init"].get("s_init"))
            else init_s0
        )
        if (
            path_wgs84 is not None
            and align_res.get("trajectory_init")
            and align_res["trajectory_init"].get("anchor_local_raw")
        ):
            ecef_anchor_local = tuple(float(v) for v in align_res["trajectory_init"]["anchor_local_raw"])
        metric_span_m = initial_metric_span_m * (align_res["scale_factor"] / max(effective_init_s0, 1e-9))
        ecef_z_ref = (
            float(align_res["ground_elevation_las07_m"])
            if (path_wgs84 is not None and align_res.get("ground_elevation_las07_m") is not None)
            else float(np.median(lidar_g[:, 2]))
        )
        ecef_delta = check_ecef_vs_gps_plausibility(
            align_res["matrix_ecef_row_major"],
            ecef_anchor_wgs84,
            ecef_z_ref,
            anchor_local=ecef_anchor_local,
        )
        geom_pass, geom_reasons = evaluate_alignment_gates(align_res, gates, ecef_delta_m=ecef_delta)
        linked_buildings, linked_walls = find_linked_buildings_and_walls(
            buildings_pq, walls_pq, align_res["clip_polygon_3346"]
        )

        remote_verified = False
        if args.verify_remote_url:
            remote_verified = verify_remote_asset_sha256(draft["asset_url"], asset_sha)

        # DIAGNOSTIC-ONLY: Previews are rendered directly from the hashed .spz; never emit publishable scan_record.json automatically
        diagnostic = {
            "mode": "diagnostic_only_cannot_approve",
            "verdict": "HOLD",
            "hold_reason": (
                "Maintainer headless .spz previews rendered; human GDPR sign-off and real Lidar_DR_LT calibration "
                "are required before enabling publishable scan_record.json emission."
            ),
            "scan_id": draft["scan_id"],
            "tile_id": draft["tile_id"],
            "base_release": draft["base_release"],
            "asset_sha256": asset_sha,
            "asset_size_bytes": len(asset_bytes),
            "remote_hash_verified": remote_verified,
            "spz_audit": spz_audit,
            "camera_up_prior_used": camera_up_prior is not None,
            "initial_metric_span_m": round(initial_metric_span_m, 2),
            "metric_span_m": round(metric_span_m, 2),
            "crop_radius_m": round(crop_radius_m, 2),
            "geometry_gates_passed": geom_pass,
            "geometry_gate_failures": geom_reasons,
            "ecef_centroid_delta_m": round(ecef_delta, 2),
            "alignment": align_res,
            "linked_building_ids": linked_buildings,
            "replaced_wall_ids": linked_walls,
        }
        (out_dir / "diagnostic_report.json").write_text(json.dumps(diagnostic, indent=2) + "\n", encoding="utf-8")
        report_lines = [
            f"# Diagnostic Review Report: `{draft['scan_id']}`",
            "",
            "- **Verdict:** `HOLD (DIAGNOSTIC-ONLY — HUMAN GDPR SIGNOFF REQUIRED)`",
            f"- **SPZ Audit & Previews:** v`{(spz_audit or {}).get('spz_version')}` (`{(spz_audit or {}).get('spz_num_points')}` Gaussians), contact sheet=`{out_dir / 'previews' / 'maintainer_preview_sheet.png'}`",
            f"- **Geometry Gates:** `{'PASS' if geom_pass else 'FAIL'}`" + (f" ({'; '.join(geom_reasons)})" if geom_reasons else ""),
            f"- **Sim(3) Alignment:** scale=`{align_res['scale_factor']}` (ratio_vs_1.55m=`{align_res.get('scale_ratio_vs_eye_height')}`, implied_cam_h=`{align_res.get('implied_camera_height_m')} m`), RMSE=`{align_res['icp_rmse_m']} m`, p90=`{align_res['p90_error_m']} m`, ground_fit=`{align_res['ground_fitness']}`, facade_fit=`{align_res['facade_fitness']}`, ambiguity_margin=`{align_res['pose_ambiguity_margin']}`, gravity_tilt=`{align_res.get('gravity_tilt_deg')}°`, camera_up_tilt=`{align_res.get('camera_up_tilt_deg')}°`",
            f"- **Geodesy:** datum=`{align_res['vertical_datum']}`, GPS disp=`{align_res['gps_displacement_m']} m`, ECEF centroid delta=`{ecef_delta:.1f} m`",
            f"- **Linked GRPK buildings / walls (hull intersection):** {len(linked_buildings)} buildings, {len(linked_walls)} walls",
        ]
        for warn in align_res.get("warnings") or []:
            report_lines.append(f"- **Warning:** {warn}")
        report = "\n".join(report_lines)
        (out_dir / "REVIEW_REPORT.md").write_text(report + "\n", encoding="utf-8")
        print(report)
        # Always exit 2 (HOLD) in diagnostic-only mode
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
