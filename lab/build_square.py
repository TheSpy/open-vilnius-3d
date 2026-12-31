#!/usr/bin/env python3
"""One-command 50m x 50m Vilnius Multi-Modal Micro-Lab dataset builder.

Builds git-ignored `data/square_50m/` entirely in metric right-handed Y-up ENU (`enu_yup_rhs`):
  +X = East (m), +Y = Up (m), -Z = North (m) centered at (E0=582500.0, N0=6061780.0, Z0=103.0).

Stages:
  1. Crop 2025 Lidar_DR_LT .laz -> `lidar_50m.laz`, fetch/cache 5cm/px `ortho_2024.png`
     (ORTO_2024_LKS with CC-BY-4.0 ORT10LT_2024_2026 fallback), colorize LiDAR RGB ->
     `lidar_50m.ply`, and build 0.5m gridded `ground_50m.glb`.
  2. Crop 5 LoD2.2 buildings from `vilnius_buildings.city.json` -> `buildings_lod2_50m.glb`
     and `footprints_50m.geojson`.
  3. Stream-copy `clip_50m.mp4` and extract sharpest 1600px BT.709 SDR frames via Apple
     VideoToolbox `scale_vt` (`#87`) + deterministic every-8th `train_eval_split.json`.
  4. Run one-time `pycolmap` (`OPENCV`, exhaustive matching, `global_mapping` GLOMAP with
     `incremental_mapping` fallback), anchor into exact metric `enu_yup_rhs` against 50m
     LiDAR + LoD2 walls, write `sparse/0/`, `cameras.json`, `alignment.json`,
     `square_manifest.json`, and pack `square_50m_colmap.zip`.

Usage:
  .venv/bin/python -m lab.build_square
  .venv/bin/python -m lab.build_square --config config/square_50m.json --out data/square_50m
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import shutil
import subprocess
import tempfile
import time
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import laspy
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, laplace
from shapely import constrained_delaunay_triangles
from shapely.geometry import Polygon, mapping
from shapely.ops import unary_union

from lab import COORD_FRAME
from lab.align_eval import align_points_to_lidar_enu, extract_camera_up_prior
from lab.geo import ENUOrigin, lks94_to_enu_yup, lks94_to_wgs84, sha256_file
from lab.glb_writer import GlbMaterial, GlbNodeMesh, read_glb_summary, write_glb
from lab.spz_io import write_pointcloud_ply

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = ROOT / "config" / "square_50m.json"
DEFAULT_OUT = ROOT / "data" / "square_50m"

ASPRS_UNCLASSIFIED = 1
ASPRS_GROUND = 2
ASPRS_BUILDING = 6
ASPRS_NOISE = 7
REPAIR_SNAP_TOL_M = 0.05


def _load_config(config_path: Path) -> dict[str, Any]:
    return json.loads(config_path.read_text(encoding="utf-8"))


# ─────────────────────────── Stage 1: Orthophoto + LiDAR + Ground GLB ───────────────────────────
def fetch_or_load_ortho(
    out_png: Path,
    bbox_lks94: list[float],
    primary_url: str,
    fallback_url: str,
    size_px: int = 1000,
    force: bool = False,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Fetch & cache 5cm/px orthophoto PNG covering exact EPSG:3346 bbox (primary ORTO_2024_LKS -> fallback ORT10LT)."""
    meta_path = out_png.with_suffix(".meta.json")
    want_bbox = [round(float(v), 3) for v in bbox_lks94]
    if out_png.is_file() and meta_path.is_file() and not force:
        raw = out_png.read_bytes()
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        cached_bbox = meta.get("bbox_lks94")
        cached_size = meta.get("size_px")
        cache_valid = (
            isinstance(cached_bbox, list)
            and cached_bbox == want_bbox
            and cached_size is not None
            and int(cached_size) == int(size_px)
        )
        if raw[:8] == b"\x89PNG\r\n\x1a\n" and cache_valid:
            img = np.asarray(Image.open(out_png).convert("RGB"))
            return img, {
                "source": meta.get("source", "cached_ortho_2024"),
                "url": meta.get("url", primary_url),
                "bbox_lks94": want_bbox,
                "size_px": int(size_px),
                "width": int(img.shape[1]),
                "height": int(img.shape[0]),
                "cm_per_px": round(100.0 * (bbox_lks94[2] - bbox_lks94[0]) / max(img.shape[1], 1), 2),
                "sha256": sha256_file(out_png),
                "cached": True,
            }

    bbox_str = ",".join(f"{v:.3f}" for v in bbox_lks94)
    params = urllib.parse.urlencode(
        {
            "bbox": bbox_str,
            "bboxSR": "3346",
            "imageSR": "3346",
            "size": f"{size_px},{size_px}",
            "format": "png",
            "f": "image",
        }
    )
    errors: list[str] = []
    for label, base_url in (("ORTO_2024_LKS", primary_url), ("ORT10LT_2024_2026", fallback_url)):
        full_url = f"{base_url}?{params}"
        try:
            req = urllib.request.Request(full_url, headers={"User-Agent": "open-vilnius-3d-50m-lab/0.2"})
            with urllib.request.urlopen(req, timeout=25) as resp:
                body = resp.read()
            if body[:8] != b"\x89PNG\r\n\x1a\n" or len(body) < 1024:
                raise ValueError(f"non-PNG response ({len(body)} bytes)")
            out_png.parent.mkdir(parents=True, exist_ok=True)
            tmp = out_png.with_suffix(".png.tmp")
            tmp.write_bytes(body)
            tmp.replace(out_png)
            img = np.asarray(Image.open(out_png).convert("RGB"))
            info = {
                "source": label,
                "url": base_url,
                "bbox_lks94": want_bbox,
                "size_px": int(size_px),
                "width": int(img.shape[1]),
                "height": int(img.shape[0]),
                "cm_per_px": round(100.0 * (bbox_lks94[2] - bbox_lks94[0]) / max(img.shape[1], 1), 2),
                "sha256": sha256_file(out_png),
                "cached": False,
            }
            meta_path.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
            return img, info
        except Exception as exc:
            errors.append(f"{label}: {exc}")

    raise RuntimeError("Failed to fetch orthophoto from primary and fallback endpoints: " + "; ".join(errors))


def _fill_terrain_holes(raw_z: np.ndarray, valid_mask: np.ndarray, smooth_iters: int = 24) -> np.ndarray:
    """Fill unpopulated ground cells smoothly while pinning measured ASPRS class-2 cells."""
    if not np.any(valid_mask):
        raise ValueError("Terrain grid has zero valid ASPRS class-2 ground points.")
    if np.all(valid_mask):
        return raw_z.astype(np.float64, copy=True)
    _, nearest_idx = distance_transform_edt(~valid_mask, return_indices=True)
    filled = raw_z[nearest_idx[0], nearest_idx[1]].astype(np.float64, copy=True)
    holes = ~valid_mask
    for _ in range(smooth_iters):
        padded = np.pad(filled, 1, mode="edge")
        avg4 = 0.25 * (padded[:-2, 1:-1] + padded[2:, 1:-1] + padded[1:-1, :-2] + padded[1:-1, 2:])
        filled[holes] = avg4[holes]
    return filled


def build_lidar_and_ground(
    lidar_laz: Path,
    bbox_lks94: list[float],
    origin: ENUOrigin,
    ortho_rgb: np.ndarray,
    out_dir: Path,
    grid_spacing_m: float = 0.5,
) -> dict[str, Any]:
    """Crop .laz to 50m box, colorize with orthophoto RGB, export `lidar_50m.ply` and 0.5m `ground_50m.glb`."""
    xmin, ymin, xmax, ymax = [float(v) for v in bbox_lks94]
    las = laspy.read(lidar_laz)
    x = np.asarray(las.x, dtype=np.float64)
    y = np.asarray(las.y, dtype=np.float64)
    z = np.asarray(las.z, dtype=np.float64)
    cls = np.asarray(las.classification, dtype=np.uint8)

    in_box = (x >= xmin) & (x <= xmax) & (y >= ymin) & (y <= ymax)
    if not np.any(in_box):
        raise ValueError(f"Zero LiDAR points inside {bbox_lks94} in {lidar_laz}")

    cropped_laz_path = out_dir / "lidar_50m.laz"
    cropped = laspy.LasData(las.header)
    cropped.points = las.points[in_box].copy()
    cropped.update_header()
    cropped.write(cropped_laz_path)

    # Filter ASPRS noise (class 7) for derived PLY & geometry evaluation
    keep = in_box & (cls != ASPRS_NOISE)
    ex, ey, ez, ec = x[keep], y[keep], z[keep], cls[keep]

    # Sample orthophoto RGB (row 0 = ymax North, col 0 = xmin West)
    oh, ow = ortho_rgb.shape[:2]
    u = np.clip((ex - xmin) / max(xmax - xmin, 1e-6), 0.0, 0.999999)
    v = np.clip((ymax - ey) / max(ymax - ymin, 1e-6), 0.0, 0.999999)
    cols = (u * ow).astype(np.int32)
    rows = (v * oh).astype(np.int32)
    rgb_u8 = ortho_rgb[rows, cols]

    pts_enu = lks94_to_enu_yup(np.column_stack([ex, ey, ez]), origin=origin)
    ply_path = out_dir / "lidar_50m.ply"
    write_pointcloud_ply(ply_path, pts_enu.astype(np.float32), rgb_u8, classification=ec)

    # Build 0.5m gridded LiDAR ground mesh in `enu_yup_rhs`
    step = float(grid_spacing_m)
    nx = int(round((xmax - xmin) / step)) + 1
    ny = int(round((ymax - ymin) / step)) + 1
    g_mask = ec == ASPRS_GROUND
    if int(g_mask.sum()) < 20:
        raise ValueError(f"Too few ASPRS ground points ({int(g_mask.sum())}) in 50m square.")

    sum_z = np.zeros((ny, nx), dtype=np.float64)
    cnt_z = np.zeros((ny, nx), dtype=np.int32)
    ix = np.clip(np.rint((ex[g_mask] - xmin) / step).astype(np.int32), 0, nx - 1)
    iy = np.clip(np.rint((ey[g_mask] - ymin) / step).astype(np.int32), 0, ny - 1)
    np.add.at(sum_z, (iy, ix), ez[g_mask])
    np.add.at(cnt_z, (iy, ix), 1)
    valid = cnt_z > 0
    raw_z = np.where(valid, sum_z / np.maximum(cnt_z, 1), 0.0)
    grid_z = _fill_terrain_holes(raw_z, valid, smooth_iters=24)

    dz_dn, dz_de = np.gradient(grid_z, step, step)
    n_x = -dz_de
    n_y = np.ones_like(grid_z)
    n_z = dz_dn
    n_len = np.sqrt(n_x * n_x + n_y * n_y + n_z * n_z)
    n_x /= n_len
    n_y /= n_len
    n_z /= n_len

    es = xmin + np.arange(nx, dtype=np.float64) * step
    ns = ymin + np.arange(ny, dtype=np.float64) * step
    ee, nn = np.meshgrid(es, ns)
    pos_grid = lks94_to_enu_yup(
        np.column_stack([ee.ravel(), nn.ravel(), grid_z.ravel()]), origin=origin
    ).astype(np.float32)
    nrm_grid = np.column_stack([n_x.ravel(), n_y.ravel(), n_z.ravel()]).astype(np.float32)
    uv_grid = np.column_stack(
        [(ee.ravel() - xmin) / (xmax - xmin), (ymax - nn.ravel()) / (ymax - ymin)]
    ).astype(np.float32)

    r_idx, c_idx = np.meshgrid(np.arange(ny - 1, dtype=np.uint32), np.arange(nx - 1, dtype=np.uint32), indexing="ij")
    v00 = (r_idx * nx + c_idx).ravel()
    v10 = v00 + 1
    v01 = v00 + nx
    v11 = v01 + 1
    tris = np.empty((len(v00) * 2, 3), dtype=np.uint32)
    tris[0::2, 0] = v00
    tris[0::2, 1] = v10
    tris[0::2, 2] = v11
    tris[1::2, 0] = v00
    tris[1::2, 1] = v11
    tris[1::2, 2] = v01

    ground_glb_path = out_dir / "ground_50m.glb"
    write_glb(
        ground_glb_path,
        nodes=[
            GlbNodeMesh(
                name="ground_50m",
                positions=pos_grid,
                normals=nrm_grid,
                uvs=uv_grid,
                indices=tris.ravel(),
                material_index=0,
                extras={"grid_spacing_m": step, "populated_fraction": round(float(valid.mean()), 4)},
            )
        ],
        materials=[
            GlbMaterial(
                name="vilnius_ground_cobblestone",
                base_color_factor=(0.45, 0.44, 0.42, 1.0),
                roughness_factor=0.92,
                double_sided=True,
            )
        ],
        scene_name="Vilnius50mGround",
        asset_extras={"coord_frame": COORD_FRAME},
    )
    glb_meta = read_glb_summary(ground_glb_path)

    # Split clouds for metric alignment & evaluation
    lidar_ground_enu = pts_enu[ec == ASPRS_GROUND]
    # Facade/structure points: buildings (cls=6) plus street-canyon elevated unclassified/facade returns
    lidar_facade_enu = pts_enu[(ec == ASPRS_BUILDING) | ((ec == ASPRS_UNCLASSIFIED) & (pts_enu[:, 1] >= 1.2))]

    area_m2 = (xmax - xmin) * (ymax - ymin)
    return {
        "lidar_points": int(len(pts_enu)),
        "lidar_raw_points_incl_noise": int(in_box.sum()),
        "lidar_ground_points": int((ec == ASPRS_GROUND).sum()),
        "lidar_building_points": int((ec == ASPRS_BUILDING).sum()),
        "lidar_unclassified_points": int((ec == ASPRS_UNCLASSIFIED).sum()),
        "lidar_density_pts_m2": round(float(len(pts_enu) / area_m2), 2),
        "ground_median_y_m": round(float(np.median(lidar_ground_enu[:, 1])), 3),
        "ground_triangles": int(glb_meta["triangle_count"]),
        "ground_vertices": int(glb_meta["vertex_count"]),
        "lidar_ground_enu": lidar_ground_enu,
        "lidar_facade_enu": lidar_facade_enu,
    }


# ─────────────────────────── Stage 2: LoD2.2 Buildings GLB + Footprints GeoJSON ───────────────────────────
def _newell_normal(pts: np.ndarray) -> np.ndarray:
    n = np.zeros(3, dtype=np.float64)
    if len(pts) < 3:
        return n
    nxt = np.roll(pts, -1, axis=0)
    n[0] = float(np.sum((pts[:, 1] - nxt[:, 1]) * (pts[:, 2] + nxt[:, 2])))
    n[1] = float(np.sum((pts[:, 2] - nxt[:, 2]) * (pts[:, 0] + nxt[:, 0])))
    n[2] = float(np.sum((pts[:, 0] - nxt[:, 0]) * (pts[:, 1] + nxt[:, 1])))
    norm = float(np.linalg.norm(n))
    return (n / norm) if norm > 1e-12 else np.zeros(3, dtype=np.float64)


def _dedup_ring(ring: list[int], coords: np.ndarray) -> list[int]:
    out: list[int] = []
    for idx in ring:
        if not out or (idx != out[-1] and float(np.linalg.norm(coords[idx] - coords[out[-1]])) > 1e-6):
            out.append(idx)
    while len(out) > 1 and (out[-1] == out[0] or float(np.linalg.norm(coords[out[-1]] - coords[out[0]])) <= 1e-6):
        out.pop()
    return out


def triangulate_cityjson_face(
    face: list[list[int]],
    coords: np.ndarray,
) -> tuple[list[tuple[int, int, int]], np.ndarray]:
    """Triangulate a planar 3D CityJSON face (concave or with holes) returning (triangles, unit_normal)."""
    if not face or not face[0]:
        return [], np.zeros(3, dtype=np.float64)
    ext = _dedup_ring(face[0], coords)
    if len(ext) < 3:
        return [], np.zeros(3, dtype=np.float64)

    ext_pts = coords[ext]
    normal = _newell_normal(ext_pts)
    if float(np.linalg.norm(normal)) < 1e-9:
        return [], np.zeros(3, dtype=np.float64)

    holes = [h for h in (_dedup_ring(r, coords) for r in face[1:]) if len(h) >= 3]
    if len(ext) == 3 and not holes:
        return [(ext[0], ext[1], ext[2])], normal

    ref = np.array([1.0, 0.0, 0.0]) if abs(normal[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(normal, ref)
    u /= float(np.linalg.norm(u))
    v = np.cross(normal, u)
    origin = ext_pts[0]

    def proj2d(indices: list[int]) -> list[tuple[float, float]]:
        rel = coords[indices] - origin
        return [(float(p @ u), float(p @ v)) for p in rel]

    ext_2d = proj2d(ext)
    if len(ext) == 4 and not holes:
        p0, p1, p2, p3 = ext_2d
        c0 = (p1[0] - p0[0]) * (p2[1] - p1[1]) - (p1[1] - p0[1]) * (p2[0] - p1[0])
        c1 = (p2[0] - p1[0]) * (p3[1] - p2[1]) - (p2[1] - p1[1]) * (p3[0] - p2[0])
        c2 = (p3[0] - p2[0]) * (p0[1] - p3[1]) - (p3[1] - p2[1]) * (p0[0] - p3[0])
        c3 = (p0[0] - p3[0]) * (p1[1] - p0[1]) - (p0[1] - p3[1]) * (p1[0] - p0[0])
        if (c0 > 0 and c1 > 0 and c2 > 0 and c3 > 0) or (c0 < 0 and c1 < 0 and c2 < 0 and c3 < 0):
            return [(ext[0], ext[1], ext[2]), (ext[0], ext[2], ext[3])], normal

    poly = Polygon(ext_2d, [proj2d(h) for h in holes])
    if not poly.is_valid:
        poly = poly.buffer(0)
    if poly.is_empty or poly.area < 1e-6:
        return [], normal

    all_idx = list(ext)
    all_2d = list(ext_2d)
    for h, h2 in zip(holes, [proj2d(h) for h in holes]):
        all_idx.extend(h)
        all_2d.extend(h2)
    pts_2d_arr = np.asarray(all_2d, dtype=np.float64)
    tol2 = REPAIR_SNAP_TOL_M * REPAIR_SNAP_TOL_M

    def lookup(px: float, py: float) -> int | None:
        d2 = (pts_2d_arr[:, 0] - px) ** 2 + (pts_2d_arr[:, 1] - py) ** 2
        best = int(np.argmin(d2))
        return all_idx[best] if float(d2[best]) <= tol2 else None

    tris: list[tuple[int, int, int]] = []
    geom_coll = constrained_delaunay_triangles(poly)
    for tri_poly in getattr(geom_coll, "geoms", [geom_coll]):
        if not isinstance(tri_poly, Polygon) or tri_poly.is_empty:
            continue
        tc = list(tri_poly.exterior.coords)
        if len(tc) < 4:
            continue
        i0, i1, i2 = lookup(tc[0][0], tc[0][1]), lookup(tc[1][0], tc[1][1]), lookup(tc[2][0], tc[2][1])
        if i0 is None or i1 is None or i2 is None or len({i0, i1, i2}) < 3:
            continue
        tn = np.cross(coords[i1] - coords[i0], coords[i2] - coords[i0])
        if float(np.linalg.norm(tn)) < 1e-6:
            continue
        if float(np.dot(tn, normal)) < 0.0:
            i1, i2 = i2, i1
        tris.append((i0, i1, i2))
    return tris, normal


def _collect_cityjson_faces(geom: dict[str, Any]) -> tuple[list[list[list[int]]], list[int | None], list[dict[str, Any]]]:
    gtype = geom.get("type")
    bounds = geom.get("boundaries") or []
    sem = geom.get("semantics") or {}
    surfaces = sem.get("surfaces") or []
    vals = sem.get("values")
    faces: list[list[list[int]]] = []
    sem_idx: list[int | None] = []

    if gtype in ("MultiSurface", "CompositeSurface"):
        for fi, face in enumerate(bounds):
            faces.append(face)
            sem_idx.append(vals[fi] if isinstance(vals, list) and fi < len(vals) else None)
    elif gtype == "Solid":
        for si, shell in enumerate(bounds):
            sv = vals[si] if isinstance(vals, list) and si < len(vals) else None
            for fi, face in enumerate(shell):
                faces.append(face)
                sem_idx.append(sv[fi] if isinstance(sv, list) and fi < len(sv) else None)
    elif gtype in ("MultiSolid", "CompositeSolid"):
        for mi, solid in enumerate(bounds):
            mv = vals[mi] if isinstance(vals, list) and mi < len(vals) else None
            for si, shell in enumerate(solid):
                sv = mv[si] if isinstance(mv, list) and si < len(mv) else None
                for fi, face in enumerate(shell):
                    faces.append(face)
                    sem_idx.append(sv[fi] if isinstance(sv, list) and fi < len(sv) else None)
    return faces, sem_idx, surfaces


def _sample_triangle_surface(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, spacing: float = 0.45) -> np.ndarray:
    e1 = p1 - p0
    e2 = p2 - p0
    area = 0.5 * float(np.linalg.norm(np.cross(e1, e2)))
    n_pts = max(1, min(120, int(math.ceil(area / (spacing * spacing)))))
    if n_pts == 1:
        return ((p0 + p1 + p2) / 3.0)[None, :]
    k = max(2, int(math.ceil(math.sqrt(2.0 * n_pts))))
    pts = []
    for i in range(k + 1):
        for j in range(k + 1 - i):
            u = i / k
            v = j / k
            pts.append(p0 + u * e1 + v * e2)
    return np.asarray(pts, dtype=np.float64)


def build_buildings_lod2(
    open_city_dir: Path,
    bbox_lks94: list[float],
    origin: ENUOrigin,
    out_dir: Path,
) -> dict[str, Any]:
    """Crop overlapping LoD2.2 buildings into `buildings_lod2_50m.glb`, `footprints_50m.geojson`, and sampled walls."""
    cj_path = open_city_dir / "vilnius_buildings.city.json"
    cj = json.loads(cj_path.read_text(encoding="utf-8"))
    tf = cj.get("transform") or {}
    scale = np.asarray(tf.get("scale", [1.0, 1.0, 1.0]), dtype=np.float64)
    trans = np.asarray(tf.get("translate", [0.0, 0.0, 0.0]), dtype=np.float64)
    verts_3346 = np.asarray(cj["vertices"], dtype=np.float64) * scale + trans
    verts_enu = lks94_to_enu_yup(verts_3346, origin=origin)

    xmin, ymin, xmax, ymax = [float(v) for v in bbox_lks94]

    wall_pos: list[np.ndarray] = []
    wall_nrm: list[np.ndarray] = []
    roof_pos: list[np.ndarray] = []
    roof_nrm: list[np.ndarray] = []
    wall_samples: list[np.ndarray] = []
    geojson_features: list[dict[str, Any]] = []
    building_summaries: list[dict[str, Any]] = []

    def _collect_indices(obj: Any, acc: list[int]) -> None:
        if isinstance(obj, int):
            acc.append(obj)
        elif isinstance(obj, list):
            for x in obj:
                _collect_indices(x, acc)

    for bid, co in sorted(cj.get("CityObjects", {}).items()):
        geoms = co.get("geometry") or []
        idxs: list[int] = []
        for g in geoms:
            _collect_indices(g.get("boundaries"), idxs)
        if not idxs:
            continue
        bv = verts_3346[idxs]
        if bv[:, 0].max() < xmin or bv[:, 0].min() > xmax or bv[:, 1].max() < ymin or bv[:, 1].min() > ymax:
            continue

        # Prefer highest LoD geometry
        geom = sorted(geoms, key=lambda g: float(g.get("lod", 0) or 0), reverse=True)[0]
        faces, sem_idx, surfaces = _collect_cityjson_faces(geom)
        attrs = co.get("attributes") or {}

        roof_polys_2d: list[Polygon] = []
        b_tri_cnt = 0
        for face, si in zip(faces, sem_idx):
            stype = str(surfaces[si].get("type", "WallSurface")) if (si is not None and si < len(surfaces)) else "WallSurface"
            tris, nrm_enu = triangulate_cityjson_face(face, verts_enu)
            if not tris:
                continue
            is_roof = stype.lower().startswith("roof")
            for i0, i1, i2 in tris:
                p0, p1, p2 = verts_enu[i0], verts_enu[i1], verts_enu[i2]
                tri_n = np.cross(p1 - p0, p2 - p0)
                tn_len = float(np.linalg.norm(tri_n))
                if tn_len < 1e-6:
                    continue
                if float(np.dot(tri_n, nrm_enu)) < 0.0:
                    p1, p2 = p2, p1
                    tri_n = -tri_n
                unit_n = (tri_n / tn_len).astype(np.float32)
                tri_v = np.vstack([p0, p1, p2]).astype(np.float32)
                tri_n3 = np.vstack([unit_n, unit_n, unit_n])
                if is_roof:
                    roof_pos.append(tri_v)
                    roof_nrm.append(tri_n3)
                    # Collect 2D footprint in EPSG:3346 for clean GeoJSON export
                    rpoly = Polygon([(verts_3346[i0, 0], verts_3346[i0, 1]), (verts_3346[i1, 0], verts_3346[i1, 1]), (verts_3346[i2, 0], verts_3346[i2, 1])])
                    if rpoly.is_valid and rpoly.area > 1e-4:
                        roof_polys_2d.append(rpoly)
                else:
                    wall_pos.append(tri_v)
                    wall_nrm.append(tri_n3)
                    # Sample vertical facade points near the 50m square for Sim(3) ICP locking
                    if abs(float(unit_n[1])) < 0.4:
                        samp = _sample_triangle_surface(p0, p1, p2, spacing=0.45)
                        near = (np.abs(samp[:, 0]) <= 32.0) & (np.abs(samp[:, 2]) <= 32.0)
                        if np.any(near):
                            wall_samples.append(samp[near])
                b_tri_cnt += 1

        b_enu = verts_enu[idxs]
        b_summary = {
            "building_id": bid,
            "rc_use_title": attrs.get("rc_use_title"),
            "height_m": attrs.get("height_m"),
            "z_ground_las07_m": attrs.get("z_ground_las07_m"),
            "z_roof_las07_m": attrs.get("z_roof_las07_m"),
            "triangles": b_tri_cnt,
            "bbox_enu_min": [round(float(v), 2) for v in b_enu.min(axis=0)],
            "bbox_enu_max": [round(float(v), 2) for v in b_enu.max(axis=0)],
        }
        building_summaries.append(b_summary)

        if roof_polys_2d:
            fp_3346 = unary_union(roof_polys_2d).buffer(0).simplify(0.03, preserve_topology=True)

            def _ring_to_wgs84(ring_coords) -> list[list[float]]:
                return [[round(lon, 7), round(lat, 7)] for lon, lat in (lks94_to_wgs84(e, n) for e, n in ring_coords)]

            polys = [fp_3346] if isinstance(fp_3346, Polygon) else list(getattr(fp_3346, "geoms", []))
            wgs_polys = []
            for p in polys:
                if not isinstance(p, Polygon) or p.is_empty:
                    continue
                rings = [_ring_to_wgs84(p.exterior.coords)] + [_ring_to_wgs84(ir.coords) for ir in p.interiors]
                wgs_polys.append(rings)
            if wgs_polys:
                geom_gj = (
                    {"type": "Polygon", "coordinates": wgs_polys[0]}
                    if len(wgs_polys) == 1
                    else {"type": "MultiPolygon", "coordinates": wgs_polys}
                )
                geojson_features.append({"type": "Feature", "id": bid, "properties": b_summary, "geometry": geom_gj})

    nodes: list[GlbNodeMesh] = []
    if wall_pos:
        wp = np.vstack(wall_pos)
        wn = np.vstack(wall_nrm)
        wuv = np.column_stack([(wp[:, 0] + 25.0) / 50.0, wp[:, 1] / 25.0]).astype(np.float32)
        nodes.append(
            GlbNodeMesh(
                name="buildings_walls_lod2",
                positions=wp,
                normals=wn,
                uvs=wuv,
                indices=np.arange(len(wp), dtype=np.uint32),
                material_index=0,
            )
        )
    if roof_pos:
        rp = np.vstack(roof_pos)
        rn = np.vstack(roof_nrm)
        ruv = np.column_stack([(rp[:, 0] + 25.0) / 50.0, (rp[:, 2] + 25.0) / 50.0]).astype(np.float32)
        nodes.append(
            GlbNodeMesh(
                name="buildings_roofs_lod2",
                positions=rp,
                normals=rn,
                uvs=ruv,
                indices=np.arange(len(rp), dtype=np.uint32),
                material_index=1,
            )
        )
    if not nodes:
        raise ValueError(f"No LoD2.2 buildings overlapped bbox {bbox_lks94} in {cj_path}")

    glb_path = out_dir / "buildings_lod2_50m.glb"
    write_glb(
        glb_path,
        nodes=nodes,
        materials=[
            GlbMaterial(name="old_town_plaster_walls", base_color_factor=(0.86, 0.82, 0.76, 1.0), roughness_factor=0.88, double_sided=True),
            GlbMaterial(name="old_town_terracotta_roofs", base_color_factor=(0.64, 0.33, 0.24, 1.0), roughness_factor=0.82, double_sided=True),
        ],
        scene_name="Vilnius50mBuildingsLoD2",
        asset_extras={"coord_frame": COORD_FRAME, "buildings": [b["building_id"] for b in building_summaries]},
    )
    glb_meta = read_glb_summary(glb_path)

    fp_path = out_dir / "footprints_50m.geojson"
    fp_doc = {"type": "FeatureCollection", "features": geojson_features}
    fp_path.write_text(json.dumps(fp_doc, indent=2) + "\n", encoding="utf-8")

    walls_arr = np.vstack(wall_samples) if wall_samples else np.empty((0, 3), dtype=np.float64)
    np.save(out_dir / "lod2_walls_enu.npy", walls_arr.astype(np.float32))

    return {
        "buildings_count": len(building_summaries),
        "buildings": building_summaries,
        "buildings_lod2_triangles": int(glb_meta["triangle_count"]),
        "buildings_lod2_vertices": int(glb_meta["vertex_count"]),
        "lod2_wall_samples_enu": walls_arr,
    }


# ─────────────────────────── Stage 3: Video Clip + Sharpest BT.709 Frames ───────────────────────────
def _frame_street_sharpness(jpg_path: Path) -> float:
    """Compute Laplacian variance on lower 70% street/facade crop (ignores overcast sky)."""
    img = Image.open(jpg_path).convert("L")
    w, h = img.size
    arr = np.asarray(img.resize((w // 2, h // 2), Image.Resampling.BILINEAR), dtype=np.float32)
    street = arr[int(arr.shape[0] * 0.30) :, :]
    return float(laplace(street).var())


def select_sharpest_frames_by_bin(scores: list[float], target_frames: int) -> list[int]:
    """Pick the sharpest frame index in each evenly spaced temporal bin (preserves continuous walk overlap)."""
    if not scores:
        return []
    n_pick = min(max(1, int(target_frames)), len(scores))
    edges = np.linspace(0, len(scores), n_pick + 1, dtype=int)
    chosen: list[int] = []
    for b in range(n_pick):
        lo = int(edges[b])
        hi = max(lo + 1, int(edges[b + 1]))
        best_i = max(range(lo, min(hi, len(scores))), key=lambda i: float(scores[i]))
        chosen.append(best_i)
    return chosen


def extract_frames_and_clip(
    video_path: Path,
    window_sec: list[float],
    out_dir: Path,
    *,
    sample_fps: float = 6.0,
    target_frames: int = 112,
    long_edge_px: int = 1600,
    eval_every: int = 8,
    eval_offset: int = 0,
    force: bool = False,
) -> dict[str, Any]:
    """Stream-copy `clip_50m.mp4` and extract sharpest BT.709 SDR frames via Apple VideoToolbox `scale_vt`."""
    t0, t1 = float(window_sec[0]), float(window_sec[1])
    dur = t1 - t0
    if dur <= 0.0:
        raise ValueError(f"Invalid video window {window_sec}")

    images_dir = out_dir / "images"
    split_path = out_dir / "train_eval_split.json"
    clip_path = out_dir / "clip_50m.mp4"
    v_stat = video_path.stat() if video_path.is_file() else None
    cfg_fp = {
        "video_name": video_path.name,
        "video_size": int(v_stat.st_size) if v_stat is not None else -1,
        "video_mtime_ns": int(v_stat.st_mtime_ns) if v_stat is not None else -1,
        "window_sec": [round(t0, 3), round(t1, 3)],
        "sample_fps": round(float(sample_fps), 3),
        "target_frames": int(target_frames),
        "long_edge_px": int(long_edge_px),
        "eval_every": int(eval_every),
        "eval_offset": int(eval_offset),
    }

    if not force and split_path.is_file() and images_dir.is_dir():
        existing = sorted(images_dir.glob("frame_*.jpg"))
        split_doc = json.loads(split_path.read_text(encoding="utf-8"))
        cached_fp = split_doc.get("extract_config")
        fp_matches = (
            isinstance(cached_fp, dict)
            and cached_fp == cfg_fp
            and int(split_doc.get("eval_every", -1)) == int(eval_every)
            and int(split_doc.get("eval_offset", -1)) == int(eval_offset)
        )
        if fp_matches and len(existing) == len(split_doc.get("train_frames", [])) + len(split_doc.get("eval_frames", [])) and len(existing) >= max(10, target_frames - 5):
            return {
                "frames_extracted": len(existing),
                "frames_train": len(split_doc.get("train_frames", [])),
                "frames_eval": len(split_doc.get("eval_frames", [])),
                "clip_bytes": clip_path.stat().st_size if clip_path.is_file() else 0,
                "cached": True,
                "split": split_doc,
            }

    # 1. Lossless stream copy of the 50m clip
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            f"{t0:.3f}",
            "-t",
            f"{dur:.3f}",
            "-i",
            str(video_path),
            "-c",
            "copy",
            "-avoid_negative_ts",
            "make_zero",
            "-y",
            str(clip_path),
        ],
        check=True,
    )

    # 2. Extract candidate BT.709 SDR frames using VideoToolbox HW `scale_vt` on macOS
    with tempfile.TemporaryDirectory(prefix="lab50m_frames_") as tmp:
        cand_dir = Path(tmp)
        is_mac = platform.system() == "Darwin"
        if is_mac:
            cmd = [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-hwaccel",
                "videotoolbox",
                "-hwaccel_output_format",
                "videotoolbox_vld",
                "-ss",
                f"{t0:.3f}",
                "-t",
                f"{dur:.3f}",
                "-i",
                str(video_path),
                "-vf",
                (
                    f"fps={sample_fps:.3f},"
                    f"scale_vt=w={long_edge_px}:h=-2:color_matrix=bt709:color_primaries=bt709:color_transfer=bt709,"
                    "hwdownload,format=p010le,format=yuvj420p"
                ),
                "-qmin",
                "1",
                "-q:v",
                "2",
                "-y",
                str(cand_dir / "cand_%04d.jpg"),
            ]
        else:
            cmd = [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-ss",
                f"{t0:.3f}",
                "-t",
                f"{dur:.3f}",
                "-i",
                str(video_path),
                "-vf",
                f"fps={sample_fps:.3f},scale={long_edge_px}:-2",
                "-qmin",
                "1",
                "-q:v",
                "2",
                "-y",
                str(cand_dir / "cand_%04d.jpg"),
            ]
        subprocess.run(cmd, check=True)
        cands = sorted(cand_dir.glob("cand_*.jpg"))
        if not cands:
            raise RuntimeError("FFmpeg extracted zero candidate frames.")

        # Pick sharpest frame in each evenly spaced temporal bin (preserves continuous walk overlap)
        scores = [_frame_street_sharpness(p) for p in cands]
        chosen_idx = select_sharpest_frames_by_bin(scores, target_frames)

        if images_dir.exists():
            shutil.rmtree(images_dir)
        images_dir.mkdir(parents=True, exist_ok=True)
        frame_names: list[str] = []
        selected_sharpness: list[float] = []
        for out_i, src_i in enumerate(chosen_idx):
            fname = f"frame_{out_i:04d}.jpg"
            shutil.copy2(cands[src_i], images_dir / fname)
            frame_names.append(fname)
            selected_sharpness.append(scores[src_i])

    train_frames = [f for i, f in enumerate(frame_names) if i % eval_every != eval_offset]
    eval_frames = [f for i, f in enumerate(frame_names) if i % eval_every == eval_offset]
    split_doc = {
        "eval_every": eval_every,
        "eval_offset": eval_offset,
        "total_frames": len(frame_names),
        "train_frames": train_frames,
        "eval_frames": eval_frames,
        "sharpness_median": round(float(np.median(selected_sharpness)), 2),
        "sharpness_p10": round(float(np.percentile(selected_sharpness, 10)), 2),
        "extract_config": cfg_fp,
    }
    split_path.write_text(json.dumps(split_doc, indent=2) + "\n", encoding="utf-8")
    return {
        "frames_extracted": len(frame_names),
        "frames_train": len(train_frames),
        "frames_eval": len(eval_frames),
        "clip_bytes": clip_path.stat().st_size if clip_path.is_file() else 0,
        "cached": False,
        "split": split_doc,
    }


def _compute_colmap_cache_fingerprint(
    images_dir: Path,
    origin: ENUOrigin,
    bbox_lks94: list[float] | None = None,
) -> dict[str, Any]:
    """Content-sensitive fingerprint tying cached COLMAP reconstruction to images, ENU origin, and bbox."""
    frame_files = sorted(images_dir.glob("frame_*.jpg"))
    return {
        "frames": [[p.name, int(p.stat().st_size)] for p in frame_files],
        "origin_enu": [round(float(origin.e), 3), round(float(origin.n), 3), round(float(origin.z_las07), 3)],
        "bbox_lks94": [round(float(v), 3) for v in bbox_lks94] if bbox_lks94 is not None else None,
    }


def _reconcile_skip_colmap_artifacts(
    out_dir: Path,
    origin: ENUOrigin,
    bbox_lks94: list[float] | None = None,
) -> bool:
    """Return True iff existing sparse/0 matches current images+origin+bbox; otherwise purge stale COLMAP artifacts."""
    want_fp = _compute_colmap_cache_fingerprint(out_dir / "images", origin, bbox_lks94)
    fp_path = out_dir / ".colmap_raw" / "frames_fingerprint.json"
    if (
        fp_path.is_file()
        and (out_dir / "sparse" / "0").is_dir()
        and json.loads(fp_path.read_text(encoding="utf-8")) == want_fp
    ):
        return True
    shutil.rmtree(out_dir / "sparse", ignore_errors=True)
    for stale_art in ("cameras.json", "alignment.json", "square_50m_colmap.zip"):
        (out_dir / stale_art).unlink(missing_ok=True)
    return False


# ─────────────────────────── Stage 4: pycolmap GLOMAP + Metric ENU Anchor + ZIP ───────────────────────────
def run_colmap_and_anchor(
    out_dir: Path,
    split_doc: dict[str, Any],
    lidar_ground_enu: np.ndarray,
    lidar_facade_enu: np.ndarray,
    lod2_wall_samples_enu: np.ndarray,
    walk_path_lks94: list[list[float]] | None,
    origin: ENUOrigin,
    *,
    bbox_lks94: list[float] | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Run pycolmap OPENCV + exhaustive + global_mapping (GLOMAP), anchor to LiDAR in `enu_yup_rhs`, export sparse/0 + cameras.json."""
    import pycolmap

    images_dir = out_dir / "images"
    sparse_dir = out_dir / "sparse" / "0"
    raw_cache_dir = out_dir / ".colmap_raw"
    cameras_json_path = out_dir / "cameras.json"
    alignment_json_path = out_dir / "alignment.json"
    n_total = len(sorted(images_dir.glob("frame_*.jpg")))

    t_sfm_start = time.perf_counter()
    mapper_used = "global_mapping"
    best_rec: Any = None
    frames_sig = _compute_colmap_cache_fingerprint(images_dir, origin, bbox_lks94)
    fp_path = raw_cache_dir / "frames_fingerprint.json"
    raw_cache_valid = (
        not force
        and (raw_cache_dir / "cameras.bin").is_file()
        and (raw_cache_dir / "images.bin").is_file()
        and fp_path.is_file()
        and json.loads(fp_path.read_text(encoding="utf-8")) == frames_sig
    )

    if raw_cache_valid:
        best_rec = pycolmap.Reconstruction(raw_cache_dir)
        meta_raw = raw_cache_dir / "mapper.txt"
        if meta_raw.is_file():
            mapper_used = meta_raw.read_text(encoding="utf-8").strip() or mapper_used
    else:
        with tempfile.TemporaryDirectory(prefix="lab50m_colmap_") as tmp:
            tmp_path = Path(tmp)
            db_path = tmp_path / "database.db"
            raw_sparse = tmp_path / "sparse_raw"
            raw_sparse.mkdir(parents=True, exist_ok=True)

            n_threads = max(1, os.cpu_count() or 8)
            reader_opts = pycolmap.ImageReaderOptions()
            reader_opts.camera_model = "OPENCV"
            ext_opts = pycolmap.FeatureExtractionOptions()
            ext_opts.num_threads = n_threads
            ext_opts.use_gpu = False
            ext_opts.sift.max_num_features = 4096

            pycolmap.extract_features(
                database_path=db_path,
                image_path=images_dir,
                camera_mode=pycolmap.CameraMode.SINGLE,
                reader_options=reader_opts,
                extraction_options=ext_opts,
            )

            match_opts = pycolmap.FeatureMatchingOptions()
            match_opts.num_threads = n_threads
            match_opts.use_gpu = False
            pycolmap.match_exhaustive(database_path=db_path, matching_options=match_opts)

            if hasattr(pycolmap, "calibrate_view_graph"):
                try:
                    pycolmap.calibrate_view_graph(db_path)
                except Exception as exc:
                    print(f"[build_square] calibrate_view_graph warning ({exc}); continuing.", flush=True)

            recs: dict[int, Any] = {}
            if hasattr(pycolmap, "global_mapping"):
                try:
                    g_opts = pycolmap.GlobalPipelineOptions()
                    g_opts.num_threads = n_threads
                    recs = pycolmap.global_mapping(
                        database_path=db_path,
                        image_path=images_dir,
                        output_path=raw_sparse,
                        options=g_opts,
                    )
                except Exception as exc:
                    print(f"[build_square] global_mapping failed ({exc}); falling back to incremental_mapping.", flush=True)
                    recs = {}

            best_rec = max(recs.values(), key=lambda r: r.num_reg_images()) if recs else None
            if best_rec is None or best_rec.num_reg_images() < int(0.8 * n_total):
                mapper_used = "incremental_mapping"
                inc_sparse = tmp_path / "sparse_inc"
                inc_sparse.mkdir(parents=True, exist_ok=True)
                inc_opts = pycolmap.IncrementalPipelineOptions()
                inc_opts.num_threads = n_threads
                inc_recs = pycolmap.incremental_mapping(
                    database_path=db_path,
                    image_path=images_dir,
                    output_path=inc_sparse,
                    options=inc_opts,
                )
                if inc_recs:
                    inc_best = max(inc_recs.values(), key=lambda r: r.num_reg_images())
                    if best_rec is None or inc_best.num_reg_images() > best_rec.num_reg_images():
                        best_rec = inc_best

            if best_rec is None or best_rec.num_reg_images() < 4:
                raise RuntimeError("COLMAP failed to reconstruct >= 4 images.")

            if raw_cache_dir.exists():
                shutil.rmtree(raw_cache_dir)
            raw_cache_dir.mkdir(parents=True, exist_ok=True)
            best_rec.write_binary(raw_cache_dir)
            (raw_cache_dir / "mapper.txt").write_text(mapper_used + "\n", encoding="utf-8")
            fp_path.write_text(json.dumps(frames_sig), encoding="utf-8")

    reproj_before = float(best_rec.compute_mean_reprojection_error())

    # Extract ordered camera centers & w2c matrices (chronological frame order for trajectory prior!)
    reg_images = sorted(
        [img for img in best_rec.images.values() if img.has_pose],
        key=lambda im: im.name,
    )
    cam_centers_raw = np.vstack([np.asarray(im.projection_center(), dtype=np.float64).reshape(3) for im in reg_images])
    w2c_list_raw = [np.asarray(im.cam_from_world().matrix(), dtype=np.float64) for im in reg_images]
    up_prior = extract_camera_up_prior(w2c_list_raw)

    # Extract clean SfM 3D points (filter noisy outliers)
    good_pts = [
        np.asarray(p.xyz, dtype=np.float64)
        for p in best_rec.points3D.values()
        if p.error <= 2.0 and p.track.length() >= 3
    ]
    if len(good_pts) < 500:
        good_pts = [np.asarray(p.xyz, dtype=np.float64) for p in best_rec.points3D.values()]
    sfm_pts_raw = np.vstack(good_pts)

    walk_xz_enu: np.ndarray | None = None
    if walk_path_lks94 and len(walk_path_lks94) >= 2:
        wp_enz = np.array([[e, n, origin.z_las07] for e, n in walk_path_lks94], dtype=np.float64)
        wp_enu = lks94_to_enu_yup(wp_enz, origin=origin)
        walk_xz_enu = wp_enu[:, [0, 2]]

    # Pass pure 2025 LiDAR facade returns as `lidar_facade_enu` and LoD2.2 wall samples strictly as `extra_facade_icp_enu`
    # so exported alignment metrics keep pure LiDAR building vs LoD2.2 facade provenance completely separated (B5).
    align_res = align_points_to_lidar_enu(
        sfm_pts_raw,
        cam_centers_raw,
        lidar_ground_enu,
        lidar_facade_enu,
        camera_up_prior=up_prior,
        walk_path_xz_enu=walk_xz_enu,
        extra_facade_icp_enu=lod2_wall_samples_enu if len(lod2_wall_samples_enu) > 0 else None,
        scale_bounds=(0.65, 1.55),
    )

    # Transform pycolmap Reconstruction directly into exact metric `enu_yup_rhs`!
    s_val = float(align_res["scale_to_meters"])
    R_mat = np.asarray(align_res["rotation_3x3"], dtype=np.float64)
    t_vec = np.asarray(align_res["translation_3"], dtype=np.float64)
    sim3 = pycolmap.Sim3d(s_val, pycolmap.Rotation3d(R_mat), t_vec)
    best_rec.transform(sim3)

    reproj_after = float(best_rec.compute_mean_reprojection_error())
    if abs(reproj_after - reproj_before) > 1e-2:
        raise RuntimeError(
            f"Metric Sim3d transform perturbed reprojection error: {reproj_before:.4f} -> {reproj_after:.4f} px"
        )

    if sparse_dir.exists():
        shutil.rmtree(sparse_dir)
    sparse_dir.mkdir(parents=True, exist_ok=True)
    best_rec.write_binary(sparse_dir)

    # Build clean cameras.json in `enu_yup_rhs` for lab-viewer and exp-engine
    eval_set = set(split_doc.get("eval_frames", []))
    cam0 = next(iter(best_rec.cameras.values()))
    params = [float(v) for v in cam0.params]
    model_name = str(cam0.model).split(".")[-1]
    fx = params[0] if len(params) >= 1 else 0.0
    fy = params[1] if len(params) >= 2 else fx
    cx = params[2] if len(params) >= 3 else cam0.width * 0.5
    cy = params[3] if len(params) >= 4 else cam0.height * 0.5
    dist_params = params[4:] if len(params) > 4 else []

    frames_out: list[dict[str, Any]] = []
    for im in sorted([img for img in best_rec.images.values() if img.has_pose], key=lambda x: x.name):
        w2c = np.asarray(im.cam_from_world().matrix(), dtype=np.float64)
        R_w2c = w2c[:, :3]
        t_w2c = w2c[:, 3]
        pos = (-R_w2c.T @ t_w2c).reshape(3)
        c2w = np.eye(4, dtype=np.float64)
        c2w[:3, :3] = R_w2c.T
        c2w[:3, 3] = pos
        frames_out.append(
            {
                "image_id": int(im.image_id),
                "name": im.name,
                "split": "eval" if im.name in eval_set else "train",
                "position_enu": [round(float(v), 4) for v in pos],
                "right_enu": [round(float(v), 5) for v in R_w2c[0]],
                "up_enu": [round(float(v), 5) for v in (-R_w2c[1])],
                "forward_enu": [round(float(v), 5) for v in R_w2c[2]],
                "w2c_3x4": [[round(float(v), 6) for v in row] for row in w2c],
                "c2w_4x4": [[round(float(v), 6) for v in row] for row in c2w],
            }
        )

    cameras_doc = {
        "coord_frame": COORD_FRAME,
        "colmap_sparse_already_metric_enu": True,
        "camera_model": model_name,
        "width": int(cam0.width),
        "height": int(cam0.height),
        "fx": round(fx, 4),
        "fy": round(fy, 4),
        "cx": round(cx, 4),
        "cy": round(cy, 4),
        "dist_params": [round(v, 6) for v in dist_params],
        "colmap_to_enu_4x4": align_res["matrix_enu_4x4"],
        "frames": frames_out,
    }
    cameras_json_path.write_text(json.dumps(cameras_doc, indent=2) + "\n", encoding="utf-8")

    align_out = {
        **align_res,
        "mapper": mapper_used,
        "registered_images": int(best_rec.num_reg_images()),
        "total_images": int(n_total),
        "registration_rate": round(float(best_rec.num_reg_images() / max(n_total, 1)), 4),
        "points3d": int(best_rec.num_points3D()),
        "mean_reproj_err_px": round(reproj_after, 4),
        "sfm_seconds": round(time.perf_counter() - t_sfm_start, 2),
    }
    alignment_json_path.write_text(json.dumps(align_out, indent=2) + "\n", encoding="utf-8")
    return align_out


def pack_colmap_zip(out_dir: Path) -> tuple[Path, int]:
    """Pack compact self-contained `square_50m_colmap.zip` for local `brush` and Colab `train_50m.py`."""
    zip_path = out_dir / "square_50m_colmap.zip"
    tmp_zip = out_dir / "square_50m_colmap.zip.tmp"
    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=4) as zf:
        for fname in (
            "square_manifest.json",
            "train_eval_split.json",
            "cameras.json",
            "alignment.json",
            "lidar_50m.ply",
            "lod2_walls_enu.npy",
            "ground_50m.glb",
            "buildings_lod2_50m.glb",
            "footprints_50m.geojson",
            "ortho_2024.png",
        ):
            fp = out_dir / fname
            if fp.is_file():
                zf.write(fp, arcname=fname)
        sparse_dir = out_dir / "sparse" / "0"
        if sparse_dir.is_dir():
            for fp in sorted(sparse_dir.iterdir()):
                if fp.is_file():
                    zf.write(fp, arcname=f"sparse/0/{fp.name}")
        images_dir = out_dir / "images"
        if images_dir.is_dir():
            for fp in sorted(images_dir.glob("*.jpg")):
                # Store JPEGs uncompressed inside zip (zero double-compression overhead, faster unpack)
                zf.write(fp, arcname=f"images/{fp.name}", compress_type=zipfile.ZIP_STORED)
    tmp_zip.replace(zip_path)
    return zip_path, zip_path.stat().st_size


def _resolve_source_path(raw_path: str | Path, data_root: Path | None = None) -> Path:
    """Resolve repo-relative source paths against data_root, ROOT, or the shared git worktree root."""
    p = Path(raw_path)
    if p.is_absolute():
        return p
    candidates: list[Path] = []
    if data_root is not None:
        candidates.append(data_root / p)
    env_root = os.environ.get("OPEN_VILNIUS_DATA_ROOT", "").strip()
    if env_root:
        candidates.append(Path(env_root) / p)
    candidates.append(ROOT / p)
    try:
        common = subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "--git-common-dir"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        if common:
            common_path = Path(common)
            if not common_path.is_absolute():
                common_path = (ROOT / common_path).resolve()
            candidates.append(common_path.parent / p)
    except Exception:
        pass
    for cand in candidates:
        if cand.exists():
            return cand
    return candidates[0]


def build_square(
    config_path: Path = DEFAULT_CONFIG,
    out_dir: Path = DEFAULT_OUT,
    *,
    data_root: Path | None = None,
    skip_colmap: bool = False,
    force: bool = False,
) -> dict[str, Any]:
    """Execute the full 50m x 50m Vilnius multi-modal square build."""
    t_total = time.perf_counter()
    cfg = _load_config(config_path)
    out_dir.mkdir(parents=True, exist_ok=True)

    orig_cfg = cfg["origin_enu"]
    origin = ENUOrigin(e=float(orig_cfg["e"]), n=float(orig_cfg["n"]), z_las07=float(orig_cfg["z_las07"]))
    bbox_lks94 = [float(v) for v in cfg["bbox_lks94"]]
    srcs = cfg["sources"]
    ext_cfg = cfg["extraction"]

    t0 = time.perf_counter()
    ortho_rgb, ortho_meta = fetch_or_load_ortho(
        out_dir / "ortho_2024.png",
        bbox_lks94=bbox_lks94,
        primary_url=srcs["ortho_primary_url"],
        fallback_url=srcs["ortho_fallback_url"],
        size_px=int(srcs.get("ortho_size_px", 1000)),
        force=force,
    )
    t_ortho = time.perf_counter() - t0

    t0 = time.perf_counter()
    lidar_res = build_lidar_and_ground(
        _resolve_source_path(srcs["lidar_laz"], data_root),
        bbox_lks94=bbox_lks94,
        origin=origin,
        ortho_rgb=ortho_rgb,
        out_dir=out_dir,
        grid_spacing_m=float(ext_cfg.get("ground_grid_m", 0.5)),
    )
    t_lidar = time.perf_counter() - t0

    t0 = time.perf_counter()
    bldg_res = build_buildings_lod2(
        _resolve_source_path(srcs["open_city_dir"], data_root),
        bbox_lks94=bbox_lks94,
        origin=origin,
        out_dir=out_dir,
    )
    t_bldg = time.perf_counter() - t0

    t0 = time.perf_counter()
    frame_res = extract_frames_and_clip(
        _resolve_source_path(srcs["video_path"], data_root),
        window_sec=srcs["video_window_sec"],
        out_dir=out_dir,
        sample_fps=float(ext_cfg.get("sample_fps", 6.0)),
        target_frames=int(ext_cfg.get("target_frames", 112)),
        long_edge_px=int(ext_cfg.get("long_edge_px", 1600)),
        eval_every=int(ext_cfg.get("eval_every", 8)),
        eval_offset=int(ext_cfg.get("eval_offset", 0)),
        force=force,
    )
    t_frames = time.perf_counter() - t0

    align_res: dict[str, Any] = {}
    sparse_is_consistent = False
    if not skip_colmap:
        align_res = run_colmap_and_anchor(
            out_dir=out_dir,
            split_doc=frame_res["split"],
            lidar_ground_enu=lidar_res["lidar_ground_enu"],
            lidar_facade_enu=lidar_res["lidar_facade_enu"],
            lod2_wall_samples_enu=bldg_res["lod2_wall_samples_enu"],
            walk_path_lks94=cfg.get("walk_path_lks94"),
            origin=origin,
            bbox_lks94=bbox_lks94,
            force=force,
        )
        sparse_is_consistent = True
    else:
        # In --skip-colmap mode, never package stale reconstruction artifacts that mismatch images, origin, or bbox (B7)
        sparse_is_consistent = _reconcile_skip_colmap_artifacts(out_dir, origin, bbox_lks94)

    half = 0.5 * float(cfg.get("size_m", 50.0))
    manifest: dict[str, Any] = {
        "square_id": cfg["square_id"],
        "name": cfg["name"],
        "coord_frame": COORD_FRAME,
        "axis_convention": cfg["axis_convention"],
        "bbox_lks94": bbox_lks94,
        "bbox_wgs84": cfg["bbox_wgs84"],
        "origin_enu": {
            "e": origin.e,
            "n": origin.n,
            "z_las07": origin.z_las07,
            "lon": orig_cfg["lon"],
            "lat": orig_cfg["lat"],
            "size_m": float(cfg.get("size_m", 50.0)),
        },
        "local_bounds_m": {"min": [-half, -1.0, -half], "max": [half, 25.0, half]},
        "assets": {
            "lidar_ply": "/square/lidar_50m.ply",
            "lidar_laz": "/square/lidar_50m.laz",
            "ground_glb": "/square/ground_50m.glb",
            "buildings_lod2_glb": "/square/buildings_lod2_50m.glb",
            "footprints_geojson": "/square/footprints_50m.geojson",
            "ortho_png": "/square/ortho_2024.png",
            "cameras_json": "/square/cameras.json" if (sparse_is_consistent and (out_dir / "cameras.json").is_file()) else None,
            "train_eval_split_json": "/square/train_eval_split.json",
            "colmap_zip": "/square/square_50m_colmap.zip" if sparse_is_consistent else None,
        },
        "buildings": bldg_res["buildings"],
        "stats": {
            "lidar_points": lidar_res["lidar_points"],
            "lidar_ground_points": lidar_res["lidar_ground_points"],
            "lidar_building_points": lidar_res["lidar_building_points"],
            "lidar_unclassified_points": lidar_res["lidar_unclassified_points"],
            "lidar_density_pts_m2": lidar_res["lidar_density_pts_m2"],
            "ground_median_y_m": lidar_res["ground_median_y_m"],
            "ground_triangles": lidar_res["ground_triangles"],
            "buildings_count": bldg_res["buildings_count"],
            "buildings_lod2_triangles": bldg_res["buildings_lod2_triangles"],
            "ortho_source": ortho_meta["source"],
            "ortho_px": [ortho_meta["width"], ortho_meta["height"]],
            "ortho_cm_per_px": ortho_meta["cm_per_px"],
            "frames_extracted": frame_res["frames_extracted"],
            "frames_train": frame_res["frames_train"],
            "frames_eval": frame_res["frames_eval"],
            "colmap_mapper": align_res.get("mapper"),
            "colmap_registered": align_res.get("registered_images"),
            "colmap_registration_rate": align_res.get("registration_rate"),
            "colmap_points3d": align_res.get("points3d"),
            "colmap_reproj_err_px": align_res.get("mean_reproj_err_px"),
            "alignment_scale_to_m": align_res.get("scale_to_meters"),
            "alignment_ground_rmse_m": align_res.get("lidar_ground_rmse_m"),
            "alignment_ground_p90_m": align_res.get("lidar_ground_p90_m"),
            "alignment_facade_rmse_m": align_res.get("lidar_facade_rmse_m"),
            "alignment_facade_p90_m": align_res.get("lidar_facade_p90_m"),
            "alignment_lod2_facade_rmse_m": align_res.get("lod2_facade_rmse_m"),
            "alignment_lod2_facade_p90_m": align_res.get("lod2_facade_p90_m"),
            "alignment_lod2_facade_fitness": align_res.get("lod2_facade_fitness"),
            "alignment_icp_rmse_m": align_res.get("icp_rmse_m"),
            "alignment_p90_m": align_res.get("p90_error_m"),
            "alignment_ground_fitness": align_res.get("lidar_ground_fitness"),
            "alignment_facade_fitness": align_res.get("lidar_facade_fitness"),
            "alignment_camera_height_m": align_res.get("implied_camera_height_m"),
            "timings_sec": {
                "ortho": round(t_ortho, 2),
                "lidar_ground": round(t_lidar, 2),
                "buildings_lod2": round(t_bldg, 2),
                "frames_clip": round(t_frames, 2),
                "colmap_align": align_res.get("sfm_seconds", 0.0),
                "total": round(time.perf_counter() - t_total, 2),
            },
        },
    }
    manifest_path = out_dir / "square_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    if sparse_is_consistent:
        _, zip_bytes = pack_colmap_zip(out_dir)
        manifest["stats"]["colmap_zip_bytes"] = zip_bytes
    else:
        manifest["stats"]["colmap_zip_bytes"] = 0
    manifest["stats"]["timings_sec"]["total"] = round(time.perf_counter() - t_total, 2)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description="Build the 50m x 50m Vilnius Micro-Lab multi-modal dataset.")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--data-root", type=Path, default=None, help="Optional root dir containing data/raw & data/build.")
    ap.add_argument("--skip-colmap", action="store_true", help="Build LiDAR/Ortho/LoD2/Frames without running pycolmap.")
    ap.add_argument("--force", action="store_true", help="Re-fetch ortho and re-extract frames even if cached.")
    args = ap.parse_args()

    manifest = build_square(args.config, args.out, data_root=args.data_root, skip_colmap=args.skip_colmap, force=args.force)
    print(json.dumps(manifest["stats"], indent=2), flush=True)


if __name__ == "__main__":
    main()
