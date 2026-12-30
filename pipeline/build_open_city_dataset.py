#!/usr/bin/env python3
"""Build the canonical Data-First Open Vilnius 3D city dataset (glTF 2.0 GLB + CityJSON 2.0 + manifest).

Exports standard, engine-agnostic CC BY 4.0 3D assets in ONE authoritative metric coordinate contract
(EPSG:3346 horizontal + EPSG:9666 LAS07 orthometric vertical -> right-handed glTF +Y-up local ENU):
  1. `terrain.glb`                  — 4 m grid true-LAS07 terrain from ASPRS class 2 LiDAR (2x2 quadrants)
  2. `buildings_lod2.glb`           — all reconciled GRPK buildings (LoD2.2 pitched roofs lifted to true
                                      LAS07 + LoD1.2 fallbacks), batched by material with world-metre UVs
  3. `buildings_index.json`         — complete reconciled building inventory preserving measured vs inferred provenance
  4. `vilnius_buildings.city.json`  — CityJSON 2.0 semantic building model (RoofSurface / WallSurface, EPSG:3346+LAS07)
  5. `water_bridge.glb`             — explicit Neris water surface + separate navigable Žaliasis tiltas deck & piers
  6. `dataset_manifest.json`        — schema-validated CRS contract, inventory counts, SHA-256 hashes, CC BY 4.0 credits

No game/viewer code is touched; downstream games, visualizations, and AI pipelines consume these standard files.

Usage:
  .venv/bin/python -m pipeline.build_open_city_dataset --out-dir data/build/open_city_v1
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
from pyproj import Transformer
from scipy.ndimage import distance_transform_edt, label as cc_label
from shapely import STRtree, constrained_delaunay_triangles, from_wkb
from shapely.geometry import MultiPolygon, Point, Polygon

from pipeline.build_lod2 import (
    DECKGL_EARTH_CIRCUMFERENCE_M,
    MAT_ROOF_FLAT,
    MAT_ROOF_SLANTED,
    MAT_WALL_OTHER,
    USE_TO_WALL_MAT,
    decode_ovl2_bytes,
)
from pipeline.export_viewer_data import USE_EST_HEIGHT_M
from pipeline.geo import wgs84_to_lks94
from pipeline.glb_writer import GlbMaterial, GlbNodeMesh, read_glb_summary, write_glb
from pipeline.validate_schemas import (
    load_validator,
    strict_json_loads,
    validate_json_file,
    validate_manifest_semantics,
)

ROOT = Path(__file__).resolve().parent.parent

# Canonical open-city origin & coordinate contract
CANONICAL_ORIGIN_WGS84: tuple[float, float] = (25.28044, 54.688947)
CANONICAL_ORIGIN_LAS07_M: float = 100.0
CANONICAL_AXIS_CONVENTION: str = "gltf_yup_right_handed_epsg3346_local"
ASPRS_GROUND = 2
ASPRS_BUILDING = 6
ASPRS_OVERLAP = 12

# Measured 2025 Lidar_DR_LT control stations along Žaliasis tiltas (EPSG:3346 E, N, default LAS07 Z)
ZALIASIS_TILTAS_CONTROL_EN_Z: tuple[tuple[float, float, float], ...] = (
    (582493.5, 6062358.0, 95.25),  # south street approach
    (582509.5, 6062373.0, 96.25),  # south abutment
    (582515.0, 6062398.0, 96.62),  # south quarter-span
    (582518.0, 6062420.0, 96.75),  # mid-span crest
    (582520.5, 6062442.0, 96.64),  # north quarter-span
    (582524.5, 6062466.0, 96.45),  # north abutment
    (582539.0, 6062482.0, 96.55),  # north street approach
)
ZALIASIS_TILTAS_WIDTH_M: float = 24.0
ZALIASIS_TILTAS_RIVER_MASK_BOX: tuple[float, float, float, float] = (582495.0, 6062374.0, 582540.0, 6062467.0)

# Semantic PBR materials for batched buildings GLB (indices match build_lod2.py material codes 0..9)
BUILDING_MATERIALS: list[GlbMaterial] = [
    GlbMaterial("roof_slanted", (0.64, 0.29, 0.22, 1.0), metallic_factor=0.0, roughness_factor=0.82),
    GlbMaterial("roof_flat", (0.45, 0.47, 0.50, 1.0), metallic_factor=0.05, roughness_factor=0.88),
    GlbMaterial("wall_multi_apartment", (0.86, 0.81, 0.72, 1.0), metallic_factor=0.0, roughness_factor=0.85),
    GlbMaterial("wall_administrative", (0.80, 0.83, 0.88, 1.0), metallic_factor=0.05, roughness_factor=0.78),
    GlbMaterial("wall_culture", (0.89, 0.78, 0.74, 1.0), metallic_factor=0.0, roughness_factor=0.82),
    GlbMaterial("wall_trade", (0.87, 0.82, 0.69, 1.0), metallic_factor=0.05, roughness_factor=0.80),
    GlbMaterial("wall_hotels", (0.90, 0.84, 0.73, 1.0), metallic_factor=0.0, roughness_factor=0.80),
    GlbMaterial("wall_science", (0.76, 0.84, 0.80, 1.0), metallic_factor=0.05, roughness_factor=0.82),
    GlbMaterial("wall_religious", (0.92, 0.90, 0.84, 1.0), metallic_factor=0.0, roughness_factor=0.85),
    GlbMaterial("wall_other", (0.82, 0.80, 0.76, 1.0), metallic_factor=0.0, roughness_factor=0.88),
]

TERRAIN_MATERIALS: list[GlbMaterial] = [
    GlbMaterial("terrain_ground_las07", (0.62, 0.64, 0.58, 1.0), metallic_factor=0.0, roughness_factor=0.95),
]

WATER_BRIDGE_MATERIALS: list[GlbMaterial] = [
    GlbMaterial("neris_water", (0.14, 0.34, 0.46, 0.88), metallic_factor=0.1, roughness_factor=0.18, alpha_mode="BLEND"),
    GlbMaterial("zaliasis_tiltas_deck", (0.34, 0.36, 0.38, 1.0), metallic_factor=0.0, roughness_factor=0.86),
    GlbMaterial("zaliasis_tiltas_structure", (0.18, 0.42, 0.30, 1.0), metallic_factor=0.25, roughness_factor=0.62),
]

_WGS84_TO_LKS94_VEC = Transformer.from_crs("EPSG:4326", "EPSG:3346", always_xy=True)


def canonical_origin_epsg3346(origin_wgs84: tuple[float, float] = CANONICAL_ORIGIN_WGS84) -> tuple[float, float]:
    """Return authoritative EPSG:3346 (east, north) metres for the canonical local ENU origin."""
    e0, n0 = wgs84_to_lks94(float(origin_wgs84[0]), float(origin_wgs84[1]))
    return round(e0, 3), round(n0, 3)


def epsg3346_las07_to_gltf_4x4(
    origin_en: tuple[float, float],
    origin_las07_m: float = CANONICAL_ORIGIN_LAS07_M,
) -> list[float]:
    """Row-major 4x4 exact right-handed transform: (E, N, Z_las07) -> glTF (+X=E-E0, +Y=Z-Z0, +Z=-(N-N0))."""
    e0, n0 = float(origin_en[0]), float(origin_en[1])
    z0 = float(origin_las07_m)
    return [
        1.0, 0.0, 0.0, -e0,
        0.0, 0.0, 1.0, -z0,
        0.0, -1.0, 0.0, n0,
        0.0, 0.0, 0.0, 1.0,
    ]


def epsg3346_las07_to_gltf_enu(
    pts_enz: np.ndarray,
    origin_en: tuple[float, float],
    origin_las07_m: float = CANONICAL_ORIGIN_LAS07_M,
) -> np.ndarray:
    """Map (N, 3) EPSG:3346 (E, N, Z_las07) metres into right-handed glTF +Y-up local ENU."""
    arr = np.asarray(pts_enz, dtype=np.float64)
    out = np.empty_like(arr, dtype=np.float64)
    out[:, 0] = arr[:, 0] - float(origin_en[0])
    out[:, 1] = arr[:, 2] - float(origin_las07_m)
    out[:, 2] = -(arr[:, 1] - float(origin_en[1]))
    return out


def gltf_enu_to_epsg3346_las07(
    pts_gltf: np.ndarray,
    origin_en: tuple[float, float],
    origin_las07_m: float = CANONICAL_ORIGIN_LAS07_M,
) -> np.ndarray:
    """Exact inverse of epsg3346_las07_to_gltf_enu: glTF (X, Y, Z) -> EPSG:3346+LAS07 (E, N, Z_las07)."""
    arr = np.asarray(pts_gltf, dtype=np.float64)
    out = np.empty_like(arr, dtype=np.float64)
    out[:, 0] = arr[:, 0] + float(origin_en[0])
    out[:, 1] = -arr[:, 2] + float(origin_en[1])
    out[:, 2] = arr[:, 1] + float(origin_las07_m)
    return out


def deckgl_meter_offsets_to_epsg3346(
    xs_m: np.ndarray,
    ys_m: np.ndarray,
    origin_lon: float,
    origin_lat: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Analytic inverse of pipeline.build_lod2._wgs84_to_deckgl_meter_offsets -> EPSG:3346 (E, N)."""
    cos_lat0 = math.cos(math.radians(origin_lat))
    lons = origin_lon + np.asarray(xs_m, dtype=np.float64) / ((DECKGL_EARTH_CIRCUMFERENCE_M / 360.0) * cos_lat0)
    y0 = math.log(math.tan(math.pi / 4.0 + math.radians(origin_lat) / 2.0))
    y_merc = y0 + np.asarray(ys_m, dtype=np.float64) / ((DECKGL_EARTH_CIRCUMFERENCE_M / (2.0 * math.pi)) * cos_lat0)
    lats = np.degrees(2.0 * np.arctan(np.exp(y_merc)) - math.pi / 2.0)
    e, n = _WGS84_TO_LKS94_VEC.transform(lons, lats)
    return np.asarray(e, dtype=np.float64), np.asarray(n, dtype=np.float64)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _estimate_rc_height(rc_use_title: str | None) -> float:
    return float(USE_EST_HEIGHT_M.get(rc_use_title or "", 10.0))


def _wall_mat_for_use(rc_use_title: str | None) -> int:
    return int(USE_TO_WALL_MAT.get(rc_use_title or "", MAT_WALL_OTHER))


def _sample_grid_bilinear(
    grid_z: np.ndarray,
    e: float,
    n: float,
    e0: float,
    n0: float,
    step: float,
) -> float:
    ny, nx = grid_z.shape
    fx = float(np.clip((e - e0) / step, 0.0, nx - 1.0001))
    fy = float(np.clip((n - n0) / step, 0.0, ny - 1.0001))
    ix0 = int(math.floor(fx))
    iy0 = int(math.floor(fy))
    ix1 = min(ix0 + 1, nx - 1)
    iy1 = min(iy0 + 1, ny - 1)
    tx = fx - ix0
    ty = fy - iy0
    z00 = float(grid_z[iy0, ix0])
    z10 = float(grid_z[iy0, ix1])
    z01 = float(grid_z[iy1, ix0])
    z11 = float(grid_z[iy1, ix1])
    return (1.0 - ty) * ((1.0 - tx) * z00 + tx * z10) + ty * ((1.0 - tx) * z01 + tx * z11)


def _fill_terrain_holes(raw_z: np.ndarray, valid_mask: np.ndarray, smooth_iters: int = 16) -> np.ndarray:
    """Fill unpopulated terrain cells smoothly while pinning all measured ASPRS class-2 cells."""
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


def build_terrain_grid_and_glb(
    lidar_dir: Path,
    bbox_epsg3346_en: tuple[float, float, float, float],
    origin_en: tuple[float, float],
    out_glb: Path,
    grid_spacing_m: float = 4.0,
    origin_las07_m: float = CANONICAL_ORIGIN_LAS07_M,
    bridge_mask_box: tuple[float, float, float, float] | None = ZALIASIS_TILTAS_RIVER_MASK_BOX,
) -> dict[str, Any]:
    """Bin ASPRS class-2 LiDAR points into a true-LAS07 grid and export a 2x2-tiled terrain.glb."""
    import laspy

    e0, n0, e1, n1 = [float(v) for v in bbox_epsg3346_en]
    step = float(grid_spacing_m)
    nx = int(round((e1 - e0) / step)) + 1
    ny = int(round((n1 - n0) / step)) + 1
    if nx < 3 or ny < 3:
        raise ValueError(f"Terrain grid too small ({nx}x{ny}) for bbox {bbox_epsg3346_en} at {step} m.")

    sum_z = np.zeros((ny, nx), dtype=np.float64)
    cnt_z = np.zeros((ny, nx), dtype=np.int32)
    bridge_pts_list: list[np.ndarray] = []

    laz_files = sorted(list(lidar_dir.glob("*.laz")) + list(lidar_dir.glob("*.las")))
    if not laz_files:
        raise FileNotFoundError(f"No .laz/.las files found in {lidar_dir}")

    for fp in laz_files:
        with laspy.open(fp) as reader:
            hdr = reader.header
            if hdr.x_max < e0 or hdr.x_min > e1 or hdr.y_max < n0 or hdr.y_min > n1:
                continue
            for ch in reader.chunk_iterator(2_000_000):
                x = np.asarray(ch.x, dtype=np.float64)
                y = np.asarray(ch.y, dtype=np.float64)
                z = np.asarray(ch.z, dtype=np.float64)
                c = np.asarray(ch.classification, dtype=np.uint8)
                in_b = (x >= e0) & (x <= e1) & (y >= n0) & (y <= n1)
                if not np.any(in_b):
                    continue

                g = in_b & (c == ASPRS_GROUND)
                if bridge_mask_box is not None and np.any(g):
                    be0, bn0, be1, bn1 = bridge_mask_box
                    # Exclude class-2 spillover on the Žaliasis tiltas deck (> 90 m) so the riverbed stays carved
                    on_deck = (x >= be0) & (x <= be1) & (y >= bn0) & (y <= bn1) & (z > 90.0)
                    g = g & (~on_deck)
                if np.any(g):
                    ix = np.clip(np.rint((x[g] - e0) / step).astype(np.int32), 0, nx - 1)
                    iy = np.clip(np.rint((y[g] - n0) / step).astype(np.int32), 0, ny - 1)
                    np.add.at(sum_z, (iy, ix), z[g])
                    np.add.at(cnt_z, (iy, ix), 1)

                if bridge_mask_box is not None:
                    be0, bn0, be1, bn1 = bridge_mask_box
                    br = (
                        in_b
                        & ((c == ASPRS_BUILDING) | (c == ASPRS_OVERLAP))
                        & (x >= be0 - 10.0)
                        & (x <= be1 + 10.0)
                        & (y >= bn0 - 16.0)
                        & (y <= bn1 + 16.0)
                        & (z >= 93.5)
                        & (z <= 99.5)
                    )
                    if np.any(br):
                        bridge_pts_list.append(np.column_stack([x[br], y[br], z[br]]))

    valid = cnt_z > 0
    raw_z = np.where(valid, sum_z / np.maximum(cnt_z, 1), 0.0)
    grid_z = _fill_terrain_holes(raw_z, valid, smooth_iters=16)

    # Compute smooth analytical terrain normals on full grid so shared quadrant boundaries match identically
    dz_dn, dz_de = np.gradient(grid_z, step, step)
    # In EPSG:3346+LAS07 outward normal is (-dz/dE, -dz/dN, 1); in glTF (+X=E, +Y=Z, +Z=-N) -> (-dz/dE, 1, +dz/dN)
    n_x = -dz_de
    n_y = np.ones_like(grid_z)
    n_z = dz_dn
    n_len = np.sqrt(n_x * n_x + n_y * n_y + n_z * n_z)
    n_x /= n_len
    n_y /= n_len
    n_z /= n_len

    es = e0 + np.arange(nx, dtype=np.float64) * step
    ns = n0 + np.arange(ny, dtype=np.float64) * step
    ee, nn = np.meshgrid(es, ns)

    # Split into 2x2 quadrants sharing the exact midline row/column (16-bit indices + tile frustum culling)
    mid_x = nx // 2
    mid_y = ny // 2
    quad_defs = [
        ("terrain_sw", 0, mid_x + 1, 0, mid_y + 1),
        ("terrain_se", mid_x, nx, 0, mid_y + 1),
        ("terrain_nw", 0, mid_x + 1, mid_y, ny),
        ("terrain_ne", mid_x, nx, mid_y, ny),
    ]
    nodes: list[GlbNodeMesh] = []
    for qname, ix0, ix1, iy0, iy1 in quad_defs:
        q_e = ee[iy0:iy1, ix0:ix1]
        q_n = nn[iy0:iy1, ix0:ix1]
        q_z = grid_z[iy0:iy1, ix0:ix1]
        qy, qx = q_z.shape

        pts_enz = np.column_stack([q_e.ravel(), q_n.ravel(), q_z.ravel()])
        pos = epsg3346_las07_to_gltf_enu(pts_enz, origin_en, origin_las07_m).astype(np.float32)
        nrm = np.column_stack(
            [n_x[iy0:iy1, ix0:ix1].ravel(), n_y[iy0:iy1, ix0:ix1].ravel(), n_z[iy0:iy1, ix0:ix1].ravel()]
        ).astype(np.float32)
        uv = np.column_stack([(q_e.ravel() - e0) / 10.0, (q_n.ravel() - n0) / 10.0]).astype(np.float32)

        r_idx, c_idx = np.meshgrid(np.arange(qy - 1, dtype=np.uint32), np.arange(qx - 1, dtype=np.uint32), indexing="ij")
        v00 = (r_idx * qx + c_idx).ravel()
        v10 = v00 + 1
        v01 = v00 + qx
        v11 = v01 + 1
        # CCW upward (+Y) winding in glTF
        tris = np.empty((len(v00) * 2, 3), dtype=np.uint32)
        tris[0::2, 0] = v00
        tris[0::2, 1] = v10
        tris[0::2, 2] = v11
        tris[1::2, 0] = v00
        tris[1::2, 1] = v11
        tris[1::2, 2] = v01

        nodes.append(
            GlbNodeMesh(
                name=qname,
                positions=pos,
                normals=nrm,
                uvs=uv,
                indices=tris.ravel(),
                material_index=0,
                extras={
                    "navigation_layer": "terrain",
                    "grid_spacing_m": step,
                    "bbox_epsg3346_en": [
                        float(es[ix0]),
                        float(ns[iy0]),
                        float(es[ix1 - 1]),
                        float(ns[iy1 - 1]),
                    ],
                },
            )
        )

    glb_bytes = write_glb(
        out_glb,
        nodes,
        TERRAIN_MATERIALS,
        scene_name="VilniusTerrainLAS07",
        asset_extras={
            "horizontal_crs": "EPSG:3346",
            "vertical_crs": "EPSG:9666",
            "vertical_datum": "LAS07",
            "origin_epsg3346_en": list(origin_en),
            "origin_las07_m": origin_las07_m,
            "axis_convention": CANONICAL_AXIS_CONVENTION,
            "grid_spacing_m": step,
        },
    )
    summary = read_glb_summary(glb_bytes)
    bridge_pts = np.vstack(bridge_pts_list) if bridge_pts_list else np.empty((0, 3), dtype=np.float64)
    return {
        "grid_z": grid_z,
        "valid_mask": valid,
        "e0": e0,
        "n0": n0,
        "step": step,
        "bridge_lidar_pts": bridge_pts,
        "glb_sha256": _sha256_bytes(glb_bytes),
        "glb_size_bytes": len(glb_bytes),
        "vertex_count": summary["vertex_count"],
        "triangle_count": summary["triangle_count"],
        "node_count": summary["node_count"],
        "bbox_y_min_las07_m": round(float(summary["bbox_min"][1]) + origin_las07_m, 2),
        "bbox_y_max_las07_m": round(float(summary["bbox_max"][1]) + origin_las07_m, 2),
        "elevation_min_las07_m": round(float(grid_z.min()), 2),
        "elevation_max_las07_m": round(float(grid_z.max()), 2),
        "populated_fraction": round(float(valid.mean()), 4),
    }


def reconcile_buildings(
    buildings_parquet: Path,
    lidar_heights_csv: Path,
    lod2_meta_json: Path,
    terrain_grid_z: np.ndarray,
    terrain_e0: float,
    terrain_n0: float,
    terrain_step: float,
) -> tuple[dict[str, dict[str, Any]], dict[str, int]]:
    """Reconcile every GRPK building ID against LiDAR heights and LoD2.2 coverage with explicit provenance."""
    con = duckdb.connect()
    rows = con.execute(
        "SELECT building_id, rc_use_title, centroid_e, centroid_n, footprint_area_m2, geometry "
        "FROM read_parquet(?)",
        [str(buildings_parquet)],
    ).fetchall()
    if not rows:
        raise ValueError(f"No buildings found in {buildings_parquet}")

    csv_heights: dict[str, dict[str, float]] = {}
    with lidar_heights_csv.open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            bid = str(r["building_id"])
            csv_heights[bid] = {
                "z_ground_las07_m": float(r["z_ground_las07_m"]),
                "z_roof_p90_las07_m": float(r["z_roof_p90_las07_m"]),
                "height_m": float(r["height_m"]),
            }

    meta = strict_json_loads(lod2_meta_json.read_text(encoding="utf-8"))
    covered = set(str(x) for x in meta.get("covered_building_ids", []))
    uncovered = set(str(x) for x in meta.get("uncovered_building_ids", []))
    if covered & uncovered:
        raise ValueError("LoD2 meta has overlapping covered and uncovered building IDs.")
    parquet_ids = {str(r[0]) for r in rows}
    if (covered | uncovered) != parquet_ids:
        missing_in_meta = len(parquet_ids - (covered | uncovered))
        extra_in_meta = len((covered | uncovered) - parquet_ids)
        raise ValueError(
            f"LoD2 meta building IDs do not match {buildings_parquet}: "
            f"missing_in_meta={missing_in_meta}, extra_in_meta={extra_in_meta}."
        )

    records: dict[str, dict[str, Any]] = {}
    counts = {
        "total_buildings": 0,
        "lod22_measured_lidar": 0,
        "lod22_lidar_mesh_terrain_ground": 0,
        "lod12_measured_lidar": 0,
        "lod12_inferred_rc_use": 0,
        "measured_height_count": 0,
        "inferred_height_count": 0,
    }

    for bid_raw, rc_use, ce, cn, area_m2, wkb in rows:
        bid = str(bid_raw)
        if bid in records:
            raise ValueError(f"Duplicate building_id in {buildings_parquet}: {bid}")
        geom = from_wkb(bytes(wkb))
        in_lod2 = bid in covered
        csv_h = csv_heights.get(bid)
        terrain_g = _sample_grid_bilinear(terrain_grid_z, float(ce), float(cn), terrain_e0, terrain_n0, terrain_step)

        if in_lod2 and csv_h is not None:
            lod = "2.2"
            z_ground = csv_h["z_ground_las07_m"]
            height_m = max(1.5, csv_h["height_m"])
            height_source = "lidar_dr_lt"
            provenance = "measured"
            bucket = "lod22_measured_lidar"
        elif in_lod2 and csv_h is None:
            # roofer reconstructed a real LiDAR LoD2.2 roof; sample ground from class-2 terrain
            lod = "2.2"
            z_ground = terrain_g
            height_m = _estimate_rc_height(rc_use)  # updated below from exact lifted LoD2.2 mesh max_z
            height_source = "lidar_roofer_mesh_terrain_ground"
            provenance = "measured"
            bucket = "lod22_lidar_mesh_terrain_ground"
        elif (not in_lod2) and csv_h is not None:
            lod = "1.2"
            z_ground = csv_h["z_ground_las07_m"]
            height_m = max(1.5, csv_h["height_m"])
            height_source = "lidar_dr_lt"
            provenance = "measured"
            bucket = "lod12_measured_lidar"
        else:
            lod = "1.2"
            z_ground = terrain_g
            height_m = _estimate_rc_height(rc_use)
            height_source = "estimated_from_rc_use"
            provenance = "inferred"
            bucket = "lod12_inferred_rc_use"

        counts["total_buildings"] += 1
        counts[bucket] += 1
        if provenance == "measured":
            counts["measured_height_count"] += 1
        else:
            counts["inferred_height_count"] += 1

        records[bid] = {
            "building_id": bid,
            "rc_use_title": rc_use or "Other / Unmapped",
            "geometry_lod": lod,
            "height_source": height_source,
            "provenance": provenance,
            "z_ground_las07_m": round(float(z_ground), 2),
            "height_m": round(float(height_m), 2),
            "z_roof_las07_m": round(float(z_ground + height_m), 2),
            "z_roof_p90_csv_las07_m": round(float(csv_h["z_roof_p90_las07_m"]), 2) if csv_h is not None else None,
            "footprint_area_m2": round(float(area_m2 or geom.area), 2),
            "centroid_epsg3346_en": [round(float(ce), 2), round(float(cn), 2)],
            "wall_mat": _wall_mat_for_use(rc_use),
            "geometry": geom,
        }

    if counts["measured_height_count"] + counts["inferred_height_count"] != counts["total_buildings"]:
        raise AssertionError("Reconciliation invariant failed: measured + inferred != total.")
    return records, counts


def _clean_ring_2d(coords: Any) -> list[tuple[float, float]]:
    pts = [(float(c[0]), float(c[1])) for c in coords]
    if len(pts) >= 2 and math.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]) < 1e-6:
        pts = pts[:-1]
    out: list[tuple[float, float]] = []
    for p in pts:
        if not out or math.hypot(p[0] - out[-1][0], p[1] - out[-1][1]) > 1e-4:
            out.append(p)
    if len(out) >= 2 and math.hypot(out[0][0] - out[-1][0], out[0][1] - out[-1][1]) <= 1e-4:
        out.pop()
    return out


def _signed_area_2d(ring: list[tuple[float, float]]) -> float:
    s = 0.0
    n = len(ring)
    for i in range(n):
        x0, y0 = ring[i]
        x1, y1 = ring[(i + 1) % n]
        s += x0 * y1 - x1 * y0
    return 0.5 * s


def _extrude_polygon_lod12(
    geom: Any,
    z_ground: float,
    z_roof: float,
    wall_mat: int,
) -> list[tuple[np.ndarray, int, bool]]:
    """Triangulate a Polygon/MultiPolygon into true-LAS07 LoD1.2 triangles: list of ((3,3) ENZ, mat_idx, is_roof)."""
    polys: list[Polygon] = []
    if isinstance(geom, Polygon):
        polys = [geom]
    elif isinstance(geom, MultiPolygon):
        polys = list(geom.geoms)
    else:
        return []

    out_tris: list[tuple[np.ndarray, int, bool]] = []
    for poly in polys:
        if poly.is_empty or poly.area < 0.1:
            continue
        rings: list[tuple[list[tuple[float, float]], bool]] = []
        ext = _clean_ring_2d(poly.exterior.coords)
        if len(ext) < 3:
            continue
        if _signed_area_2d(ext) < 0.0:
            ext = list(reversed(ext))  # CCW exterior
        rings.append((ext, False))
        for hole in poly.interiors:
            hr = _clean_ring_2d(hole.coords)
            if len(hr) >= 3:
                if _signed_area_2d(hr) > 0.0:
                    hr = list(reversed(hr))  # CW hole -> outward into courtyard
                rings.append((hr, True))

        # Extrude vertical walls
        for ring, _ in rings:
            n = len(ring)
            for i in range(n):
                e0, n0 = ring[i]
                e1, n1 = ring[(i + 1) % n]
                if math.hypot(e1 - e0, n1 - n0) < 1e-3:
                    continue
                p00 = np.array([e0, n0, z_ground], dtype=np.float64)
                p10 = np.array([e1, n1, z_ground], dtype=np.float64)
                p11 = np.array([e1, n1, z_roof], dtype=np.float64)
                p01 = np.array([e0, n0, z_roof], dtype=np.float64)
                out_tris.append((np.vstack([p00, p10, p11]), wall_mat, False))
                out_tris.append((np.vstack([p00, p11, p01]), wall_mat, False))

        # Triangulate flat roof using exact Shapely constrained Delaunay (fail closed on failure)
        cdt = constrained_delaunay_triangles(poly)
        tri_geoms = list(cdt.geoms) if hasattr(cdt, "geoms") else [cdt]
        roof_added = 0
        for tg in tri_geoms:
            if not isinstance(tg, Polygon) or tg.area < 1e-4:
                continue
            rc = _clean_ring_2d(tg.exterior.coords)
            if len(rc) != 3:
                continue
            if _signed_area_2d(rc) < 0.0:
                rc = [rc[0], rc[2], rc[1]]
            tri_pts = np.array([[p[0], p[1], z_roof] for p in rc], dtype=np.float64)
            out_tris.append((tri_pts, MAT_ROOF_FLAT, True))
            roof_added += 1
        if roof_added == 0:
            raise ValueError(f"Failed to triangulate LoD1.2 roof polygon (area={poly.area:.2f} m2).")
    return out_tris


def _dedup_triangle_mesh(
    pos: np.ndarray,
    nrm: np.ndarray,
    uv: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Deduplicate triangle-soup vertices sharing identical (position, normal, UV) within 1 mm / 1e-3."""
    n_v = len(pos)
    if n_v == 0 or n_v % 3 != 0:
        raise ValueError(f"Expected non-empty triangle soup divisible by 3, got {n_v}.")
    key = np.column_stack(
        [
            np.rint(pos.astype(np.float64) * 1000.0).astype(np.int64),
            np.rint(nrm.astype(np.float64) * 1000.0).astype(np.int64),
            np.rint(uv.astype(np.float64) * 1000.0).astype(np.int64),
        ]
    )
    key_c = np.ascontiguousarray(key)
    view = key_c.view(np.dtype((np.void, key_c.dtype.itemsize * key_c.shape[1]))).ravel()
    _, first_idx, inv = np.unique(view, return_index=True, return_inverse=True)
    idx_dtype = np.uint16 if len(first_idx) < 65535 else np.uint32
    return (
        pos[first_idx].astype(np.float32, copy=False),
        nrm[first_idx].astype(np.float32, copy=False),
        uv[first_idx].astype(np.float32, copy=False),
        inv.astype(idx_dtype, copy=False),
    )


def _compute_tri_normal_and_uv(
    tri_enz: np.ndarray,
    bldg_origin_e: float,
    bldg_origin_n: float,
    bldg_z_ground: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute outward unit normal in EPSG:3346+LAS07 and clean world-metre planar UVs."""
    e1 = tri_enz[1] - tri_enz[0]
    e2 = tri_enz[2] - tri_enz[0]
    n_vec = np.cross(e1, e2)
    n_len = float(np.linalg.norm(n_vec))
    if n_len < 1e-9:
        n_unit = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    else:
        n_unit = n_vec / n_len

    if abs(float(n_unit[2])) < 0.5:
        # Vertical wall: u = horizontal metres along wall tangent, v = height above building ground (m)
        horiz = math.hypot(float(n_unit[0]), float(n_unit[1]))
        if horiz > 1e-9:
            tx, ty = -float(n_unit[1]) / horiz, float(n_unit[0]) / horiz
        else:
            tx, ty = 1.0, 0.0
        u = (tri_enz[:, 0] - bldg_origin_e) * tx + (tri_enz[:, 1] - bldg_origin_n) * ty
        v = tri_enz[:, 2] - bldg_z_ground
    else:
        # Roof / horizontal surface: planar (E, N) metres
        u = tri_enz[:, 0] - bldg_origin_e
        v = tri_enz[:, 1] - bldg_origin_n
    return n_unit, np.column_stack([u, v])


def _write_bytes_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def build_buildings_glb_and_cityjson(
    records: dict[str, dict[str, Any]],
    ovl2_path: Path,
    origin_en: tuple[float, float],
    out_glb: Path,
    out_index_json: Path,
    out_cityjson: Path,
    origin_las07_m: float = CANONICAL_ORIGIN_LAS07_M,
    max_soup_verts_per_chunk: int = 60_000,
) -> dict[str, Any]:
    """Lift all LoD2.2 OVL2 roofs to true LAS07, extrude LoD1.2 fallbacks, and export GLB + index + CityJSON 2.0."""
    ovl = decode_ovl2_bytes(ovl2_path.read_bytes())
    ovl_verts = ovl["vertices_m"]
    ovl_tris = ovl["triangles"]
    ovl_mats = ovl["materials"]
    ovl_e, ovl_n = deckgl_meter_offsets_to_epsg3346(
        ovl_verts[:, 0], ovl_verts[:, 1], float(ovl["origin_lon"]), float(ovl["origin_lat"])
    )
    ovl_z_rel = ovl_verts[:, 2].astype(np.float64)
    ovl_enz_rel = np.column_stack([ovl_e, ovl_n, ovl_z_rel])

    # Build STRtree over all LoD2.2 covered GRPK polygons in EPSG:3346
    cov_bids = sorted(bid for bid, r in records.items() if r["geometry_lod"] == "2.2")
    cov_geoms = [records[bid]["geometry"] for bid in cov_bids]
    tree = STRtree(cov_geoms)

    # Match every OVL2 triangle cleanly to its parent building_id using inward-offset centroid
    t_v0 = ovl_enz_rel[ovl_tris[:, 0]]
    t_v1 = ovl_enz_rel[ovl_tris[:, 1]]
    t_v2 = ovl_enz_rel[ovl_tris[:, 2]]
    tri_nrm = np.cross(t_v1 - t_v0, t_v2 - t_v0)
    tri_nlen = np.maximum(np.linalg.norm(tri_nrm, axis=1, keepdims=True), 1e-9)
    tri_nunit = tri_nrm / tri_nlen
    tri_cen = (t_v0 + t_v1 + t_v2) / 3.0
    is_wall_tri = np.abs(tri_nunit[:, 2]) < 0.5
    xy_nlen = np.maximum(np.hypot(tri_nunit[:, 0], tri_nunit[:, 1]), 1e-9)
    # Step 5 cm inward along negative XY wall normal to separate shared row-house walls cleanly
    q_e = np.where(is_wall_tri, tri_cen[:, 0] - 0.05 * (tri_nunit[:, 0] / xy_nlen), tri_cen[:, 0])
    q_n = np.where(is_wall_tri, tri_cen[:, 1] - 0.05 * (tri_nunit[:, 1] / xy_nlen), tri_cen[:, 1])

    q_pts = [Point(float(e), float(n)) for e, n in zip(q_e, q_n)]
    nearest_idx = tree.nearest(q_pts)

    # Group lifted triangles per building_id: list of ((3, 3) ENZ, mat_idx, is_roof)
    bldg_tris: dict[str, list[tuple[np.ndarray, int, bool]]] = {bid: [] for bid in records}
    max_match_dist = 0.0
    for i in range(len(ovl_tris)):
        c_idx = int(nearest_idx[i])
        dist = float(cov_geoms[c_idx].distance(q_pts[i]))
        if dist > max_match_dist:
            max_match_dist = dist
        bid = cov_bids[c_idx]
        rec = records[bid]
        z_g = float(rec["z_ground_las07_m"])
        tri_pts = np.vstack([t_v0[i], t_v1[i], t_v2[i]]).copy()
        tri_pts[:, 2] += z_g
        mat = int(ovl_mats[i])
        is_roof = mat in (MAT_ROOF_SLANTED, MAT_ROOF_FLAT)
        bldg_tris[bid].append((tri_pts, mat, is_roof))

    if max_match_dist > 1.5:
        raise ValueError(f"OVL2 triangle matching exceeded 1.5 m tolerance: max_dist={max_match_dist:.3f} m")

    # Fail closed if any LoD2.2 covered building matched 0 OVL2 triangles, and check lifted roof residuals
    missing_ovl2_bids = [bid for bid in cov_bids if not bldg_tris[bid]]
    if missing_ovl2_bids:
        raise ValueError(
            f"Covered LoD2.2 building(s) matched 0 OVL2 triangles ({len(missing_ovl2_bids)}): {missing_ovl2_bids[:5]}"
        )

    roof_residuals_m: list[float] = []
    for bid in cov_bids:
        rec = records[bid]
        tris_b = bldg_tris[bid]
        z_max = max(float(t[0][:, 2].max()) for t in tris_b)
        z_g = float(rec["z_ground_las07_m"])
        if rec["height_source"] == "lidar_roofer_mesh_terrain_ground":
            rec["z_roof_las07_m"] = round(z_max, 2)
            rec["height_m"] = round(max(1.5, z_max - z_g), 2)
        elif rec.get("z_roof_p90_csv_las07_m") is not None:
            roof_residuals_m.append(abs(z_max - float(rec["z_roof_p90_csv_las07_m"])))

    # Extrude all LoD1.2 fallback buildings
    for bid, rec in records.items():
        if rec["geometry_lod"] == "1.2" and not bldg_tris[bid]:
            bldg_tris[bid] = _extrude_polygon_lod12(
                rec["geometry"],
                float(rec["z_ground_las07_m"]),
                float(rec["z_roof_las07_m"]),
                int(rec["wall_mat"]),
            )
            if not bldg_tris[bid]:
                raise ValueError(f"LoD1.2 extrusion produced 0 triangles for building {bid!r}.")

    # Batch into per-material building groups so split chunks carry exact per-chunk building_ids (Opus A5)
    mat_bldg_groups: dict[int, list[tuple[str, np.ndarray, np.ndarray, np.ndarray]]] = {
        m: [] for m in range(len(BUILDING_MATERIALS))
    }

    # CityJSON 2.0 global extent & millimetre quantized vertices
    all_e_min, all_n_min, all_z_min = math.inf, math.inf, math.inf
    all_e_max, all_n_max, all_z_max = -math.inf, -math.inf, -math.inf
    for tris_b in bldg_tris.values():
        for tri_pts, _, _ in tris_b:
            all_e_min = min(all_e_min, float(tri_pts[:, 0].min()))
            all_n_min = min(all_n_min, float(tri_pts[:, 1].min()))
            all_z_min = min(all_z_min, float(tri_pts[:, 2].min()))
            all_e_max = max(all_e_max, float(tri_pts[:, 0].max()))
            all_n_max = max(all_n_max, float(tri_pts[:, 1].max()))
            all_z_max = max(all_z_max, float(tri_pts[:, 2].max()))

    cj_translate = [round(all_e_min, 3), round(all_n_min, 3), round(all_z_min, 3)]
    cj_scale = [0.001, 0.001, 0.001]
    cj_vert_map: dict[tuple[int, int, int], int] = {}
    cj_vertices: list[list[int]] = []
    cj_objects: dict[str, Any] = {}
    index_entries: list[dict[str, Any]] = []

    def _cj_vert_idx(pt: np.ndarray) -> int:
        key = (
            int(round((float(pt[0]) - cj_translate[0]) * 1000.0)),
            int(round((float(pt[1]) - cj_translate[1]) * 1000.0)),
            int(round((float(pt[2]) - cj_translate[2]) * 1000.0)),
        )
        idx = cj_vert_map.get(key)
        if idx is None:
            idx = len(cj_vertices)
            cj_vert_map[key] = idx
            cj_vertices.append([key[0], key[1], key[2]])
        return idx

    for bid in sorted(records.keys()):
        rec = records[bid]
        tris_b = bldg_tris[bid]
        if not tris_b:
            continue
        b_e0, b_n0 = float(rec["centroid_epsg3346_en"][0]), float(rec["centroid_epsg3346_en"][1])
        b_zg = float(rec["z_ground_las07_m"])

        cj_boundaries: list[list[list[int]]] = []
        cj_sem_values: list[int] = []
        wall_tri_cnt = 0
        roof_tri_cnt = 0
        b_gltf_min = np.array([np.inf, np.inf, np.inf], dtype=np.float64)
        b_gltf_max = np.array([-np.inf, -np.inf, -np.inf], dtype=np.float64)

        per_mat_p: dict[int, list[np.ndarray]] = {}
        per_mat_n: dict[int, list[np.ndarray]] = {}
        per_mat_u: dict[int, list[np.ndarray]] = {}

        for tri_pts, mat_idx, is_roof in tris_b:
            n_enz, uv_tri = _compute_tri_normal_and_uv(tri_pts, b_e0, b_n0, b_zg)
            # Map triangle vertices & normal to glTF +Y-up local ENU
            pos_gltf = epsg3346_las07_to_gltf_enu(tri_pts, origin_en, origin_las07_m)
            n_gltf = np.array([n_enz[0], n_enz[2], -n_enz[1]], dtype=np.float32)

            b_gltf_min = np.minimum(b_gltf_min, pos_gltf.min(axis=0))
            b_gltf_max = np.maximum(b_gltf_max, pos_gltf.max(axis=0))

            m_safe = mat_idx if 0 <= mat_idx < len(BUILDING_MATERIALS) else MAT_WALL_OTHER
            per_mat_p.setdefault(m_safe, []).append(pos_gltf.astype(np.float32))
            per_mat_n.setdefault(m_safe, []).append(np.repeat(n_gltf[None, :], 3, axis=0))
            per_mat_u.setdefault(m_safe, []).append(uv_tri.astype(np.float32))

            i0 = _cj_vert_idx(tri_pts[0])
            i1 = _cj_vert_idx(tri_pts[1])
            i2 = _cj_vert_idx(tri_pts[2])
            if len({i0, i1, i2}) == 3:
                cj_boundaries.append([[i0, i1, i2]])
                cj_sem_values.append(0 if is_roof else 1)
            if is_roof:
                roof_tri_cnt += 1
            else:
                wall_tri_cnt += 1

        for m_safe, p_list in per_mat_p.items():
            mat_bldg_groups[m_safe].append(
                (bid, np.vstack(p_list), np.vstack(per_mat_n[m_safe]), np.vstack(per_mat_u[m_safe]))
            )

        cj_objects[bid] = {
            "type": "Building",
            "attributes": {
                "rc_use_title": rec["rc_use_title"],
                "height_m": rec["height_m"],
                "z_ground_las07_m": rec["z_ground_las07_m"],
                "z_roof_las07_m": rec["z_roof_las07_m"],
                "height_source": rec["height_source"],
                "provenance": rec["provenance"],
                "geometry_lod": rec["geometry_lod"],
                "footprint_area_m2": rec["footprint_area_m2"],
            },
            "geometry": [
                {
                    "type": "MultiSurface",
                    "lod": rec["geometry_lod"],
                    "boundaries": cj_boundaries,
                    "semantics": {
                        "surfaces": [{"type": "RoofSurface"}, {"type": "WallSurface"}],
                        "values": cj_sem_values,
                    },
                }
            ],
        }

        index_entries.append(
            {
                "building_id": bid,
                "rc_use_title": rec["rc_use_title"],
                "geometry_lod": rec["geometry_lod"],
                "height_source": rec["height_source"],
                "provenance": rec["provenance"],
                "z_ground_las07_m": rec["z_ground_las07_m"],
                "z_roof_las07_m": rec["z_roof_las07_m"],
                "height_m": rec["height_m"],
                "footprint_area_m2": rec["footprint_area_m2"],
                "centroid_epsg3346_en": rec["centroid_epsg3346_en"],
                "bbox_gltf_enu": [round(float(v), 2) for v in np.concatenate([b_gltf_min, b_gltf_max])],
                "triangle_count": wall_tri_cnt + roof_tri_cnt,
                "wall_triangles": wall_tri_cnt,
                "roof_triangles": roof_tri_cnt,
            }
        )

    # Pack batched GLB nodes per material, chunking on building boundaries so every _pN node carries
    # strictly its own building_ids and stays < 65,535 vertices (16-bit UNSIGNED_SHORT indices guaranteed).
    glb_nodes: list[GlbNodeMesh] = []
    chunk_limit = max(3, int(max_soup_verts_per_chunk))
    for m_idx, mat in enumerate(BUILDING_MATERIALS):
        groups = mat_bldg_groups[m_idx]
        if not groups:
            continue

        total_soup_v = sum(len(g[1]) for g in groups)
        chunks: list[list[tuple[str, np.ndarray, np.ndarray, np.ndarray]]] = []
        if total_soup_v <= chunk_limit:
            chunks = [groups]
        else:
            cur_chunk: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]] = []
            cur_v = 0
            for grp in groups:
                g_v = len(grp[1])
                if cur_chunk and cur_v + g_v > chunk_limit:
                    chunks.append(cur_chunk)
                    cur_chunk = []
                    cur_v = 0
                cur_chunk.append(grp)
                cur_v += g_v
            if cur_chunk:
                chunks.append(cur_chunk)

        for part, ch in enumerate(chunks):
            p_c, n_c, u_c, i_c = _dedup_triangle_mesh(
                np.vstack([g[1] for g in ch]),
                np.vstack([g[2] for g in ch]),
                np.vstack([g[3] for g in ch]),
            )
            ch_bids = sorted({g[0] for g in ch})
            node_name = mat.name if len(chunks) == 1 else f"{mat.name}_p{part}"
            glb_nodes.append(
                GlbNodeMesh(
                    name=node_name,
                    positions=p_c,
                    normals=n_c,
                    uvs=u_c,
                    indices=i_c,
                    material_index=m_idx,
                    extras={
                        "material_role": mat.name,
                        "building_count": len(ch_bids),
                        "building_ids": ch_bids,
                    },
                )
            )

    glb_bytes = write_glb(
        out_glb,
        glb_nodes,
        BUILDING_MATERIALS,
        scene_name="VilniusBuildingsLAS07",
        asset_extras={
            "horizontal_crs": "EPSG:3346",
            "vertical_crs": "EPSG:9666",
            "vertical_datum": "LAS07",
            "origin_epsg3346_en": list(origin_en),
            "origin_las07_m": origin_las07_m,
            "axis_convention": CANONICAL_AXIS_CONVENTION,
            "building_count": len(index_entries),
            "uv_convention": "world_metres_planar_wall_height_v",
        },
    )
    glb_summary = read_glb_summary(glb_bytes)

    roof_res_med = round(float(np.median(roof_residuals_m)), 2) if roof_residuals_m else None
    roof_res_p90 = round(float(np.percentile(roof_residuals_m, 90)), 2) if roof_residuals_m else None

    index_doc = {
        "schema_version": "1.0.0",
        "horizontal_crs": "EPSG:3346",
        "vertical_datum": "LAS07",
        "origin_epsg3346_en": list(origin_en),
        "origin_las07_m": origin_las07_m,
        "axis_convention": CANONICAL_AXIS_CONVENTION,
        "building_count": len(index_entries),
        "ovl2_max_match_dist_m": round(max_match_dist, 4),
        "lod22_roof_vs_csv_p90_median_diff_m": roof_res_med,
        "lod22_roof_vs_csv_p90_p90_diff_m": roof_res_p90,
        "buildings": index_entries,
    }
    index_bytes = (json.dumps(index_doc, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    _write_bytes_atomic(out_index_json, index_bytes)

    cityjson_doc = {
        "type": "CityJSON",
        "version": "2.0",
        "metadata": {
            "title": "Open Vilnius 3D Pilot Tile Buildings (LoD2.2 + LoD1.2)",
            "referenceSystem": "https://www.opengis.net/def/crs/EPSG/0/3346",
            "geographicalExtent": [
                round(all_e_min, 3),
                round(all_n_min, 3),
                round(all_z_min, 3),
                round(all_e_max, 3),
                round(all_n_max, 3),
                round(all_z_max, 3),
            ],
            "verticalDatum": "LAS07 (EPSG:9666)",
            "license": "CC-BY-4.0",
        },
        "transform": {"scale": cj_scale, "translate": cj_translate},
        "CityObjects": cj_objects,
        "vertices": cj_vertices,
    }
    cj_bytes = (json.dumps(cityjson_doc, separators=(",", ":"), ensure_ascii=False) + "\n").encode("utf-8")
    _write_bytes_atomic(out_cityjson, cj_bytes)

    return {
        "glb_sha256": _sha256_bytes(glb_bytes),
        "glb_size_bytes": len(glb_bytes),
        "glb_vertex_count": glb_summary["vertex_count"],
        "glb_triangle_count": glb_summary["triangle_count"],
        "glb_node_count": glb_summary["node_count"],
        "bbox_y_min_las07_m": round(float(glb_summary["bbox_min"][1]) + origin_las07_m, 2),
        "bbox_y_max_las07_m": round(float(glb_summary["bbox_max"][1]) + origin_las07_m, 2),
        "index_sha256": _sha256_bytes(index_bytes),
        "index_size_bytes": len(index_bytes),
        "cityjson_sha256": _sha256_bytes(cj_bytes),
        "cityjson_size_bytes": len(cj_bytes),
        "feature_count": len(index_entries),
        "ovl2_max_match_dist_m": round(max_match_dist, 4),
        "roof_vs_csv_p90_median_diff_m": roof_res_med,
        "roof_vs_csv_p90_p90_diff_m": roof_res_p90,
    }


def _append_quad(
    pos_list: list[np.ndarray],
    nrm_list: list[np.ndarray],
    uv_list: list[np.ndarray],
    p00: np.ndarray,
    p10: np.ndarray,
    p11: np.ndarray,
    p01: np.ndarray,
    u0: float,
    u1: float,
    v0: float,
    v1: float,
    origin_en: tuple[float, float],
    origin_las07_m: float,
) -> None:
    for tri, uv in (
        (np.vstack([p00, p10, p11]), np.array([[u0, v0], [u1, v0], [u1, v1]], dtype=np.float32)),
        (np.vstack([p00, p11, p01]), np.array([[u0, v0], [u1, v1], [u0, v1]], dtype=np.float32)),
    ):
        n_enz = np.cross(tri[1] - tri[0], tri[2] - tri[0])
        n_len = float(np.linalg.norm(n_enz))
        n_unit = (n_enz / n_len) if n_len > 1e-9 else np.array([0.0, 0.0, 1.0])
        n_gltf = np.array([n_unit[0], n_unit[2], -n_unit[1]], dtype=np.float32)
        pos_list.append(epsg3346_las07_to_gltf_enu(tri, origin_en, origin_las07_m).astype(np.float32))
        nrm_list.append(np.repeat(n_gltf[None, :], 3, axis=0))
        uv_list.append(uv)


def _append_box_enz(
    pos_list: list[np.ndarray],
    nrm_list: list[np.ndarray],
    uv_list: list[np.ndarray],
    c0: np.ndarray,
    c1: np.ndarray,
    right_xy: np.ndarray,
    half_w: float,
    z_bot: float,
    z_top: float,
    origin_en: tuple[float, float],
    origin_las07_m: float,
) -> None:
    """Append an oriented rectangular prism along segment c0 -> c1 in EPSG:3346+LAS07."""
    r = np.array([right_xy[0] * half_w, right_xy[1] * half_w, 0.0], dtype=np.float64)
    a_l_b = np.array([c0[0] - r[0], c0[1] - r[1], z_bot])
    a_r_b = np.array([c0[0] + r[0], c0[1] + r[1], z_bot])
    b_r_b = np.array([c1[0] + r[0], c1[1] + r[1], z_bot])
    b_l_b = np.array([c1[0] - r[0], c1[1] - r[1], z_bot])

    a_l_t = np.array([c0[0] - r[0], c0[1] - r[1], z_top])
    a_r_t = np.array([c0[0] + r[0], c0[1] + r[1], z_top])
    b_r_t = np.array([c1[0] + r[0], c1[1] + r[1], z_top])
    b_l_t = np.array([c1[0] - r[0], c1[1] - r[1], z_top])

    seg_len = float(math.hypot(c1[0] - c0[0], c1[1] - c0[1]))
    h = max(0.1, z_top - z_bot)
    # Top, bottom, right, left, start, end faces (outward CCW normals)
    _append_quad(pos_list, nrm_list, uv_list, a_l_t, a_r_t, b_r_t, b_l_t, 0.0, 2 * half_w, 0.0, seg_len, origin_en, origin_las07_m)
    _append_quad(pos_list, nrm_list, uv_list, a_r_b, a_l_b, b_l_b, b_r_b, 0.0, 2 * half_w, 0.0, seg_len, origin_en, origin_las07_m)
    _append_quad(pos_list, nrm_list, uv_list, a_r_b, b_r_b, b_r_t, a_r_t, 0.0, seg_len, 0.0, h, origin_en, origin_las07_m)
    _append_quad(pos_list, nrm_list, uv_list, b_l_b, a_l_b, a_l_t, b_l_t, 0.0, seg_len, 0.0, h, origin_en, origin_las07_m)
    _append_quad(pos_list, nrm_list, uv_list, a_l_b, a_r_b, a_r_t, a_l_t, 0.0, 2 * half_w, 0.0, h, origin_en, origin_las07_m)
    _append_quad(pos_list, nrm_list, uv_list, b_r_b, b_l_b, b_l_t, b_r_t, 0.0, 2 * half_w, 0.0, h, origin_en, origin_las07_m)


def _append_sloped_prism_enz(
    pos_list: list[np.ndarray],
    nrm_list: list[np.ndarray],
    uv_list: list[np.ndarray],
    l0_top: np.ndarray,
    r0_top: np.ndarray,
    r1_top: np.ndarray,
    l1_top: np.ndarray,
    l0_bot: np.ndarray,
    r0_bot: np.ndarray,
    r1_bot: np.ndarray,
    l1_bot: np.ndarray,
    seg_len: float,
    origin_en: tuple[float, float],
    origin_las07_m: float,
    cap_start: bool = False,
    cap_end: bool = False,
) -> None:
    """Append a continuous sloped prism sharing exact station cross-sections (zero gaps, exact deck slope)."""
    width = max(0.1, float(np.linalg.norm(r0_top[:2] - l0_top[:2])))
    h = max(0.1, float(l0_top[2] - l0_bot[2]))
    _append_quad(pos_list, nrm_list, uv_list, l0_top, r0_top, r1_top, l1_top, 0.0, width, 0.0, seg_len, origin_en, origin_las07_m)
    _append_quad(pos_list, nrm_list, uv_list, r0_bot, l0_bot, l1_bot, r1_bot, 0.0, width, 0.0, seg_len, origin_en, origin_las07_m)
    _append_quad(pos_list, nrm_list, uv_list, r0_bot, r1_bot, r1_top, r0_top, 0.0, seg_len, 0.0, h, origin_en, origin_las07_m)
    _append_quad(pos_list, nrm_list, uv_list, l1_bot, l0_bot, l0_top, l1_top, 0.0, seg_len, 0.0, h, origin_en, origin_las07_m)
    if cap_start:
        _append_quad(pos_list, nrm_list, uv_list, l0_bot, r0_bot, r0_top, l0_top, 0.0, width, 0.0, h, origin_en, origin_las07_m)
    if cap_end:
        _append_quad(pos_list, nrm_list, uv_list, r1_bot, l1_bot, l1_top, r1_top, 0.0, width, 0.0, h, origin_en, origin_las07_m)


def build_water_and_bridge_glb(
    terrain_grid_z: np.ndarray,
    terrain_e0: float,
    terrain_n0: float,
    terrain_step: float,
    bridge_lidar_pts: np.ndarray,
    origin_en: tuple[float, float],
    out_glb: Path,
    origin_las07_m: float = CANONICAL_ORIGIN_LAS07_M,
    water_threshold_las07_m: float = 88.2,
    water_offset_above_channel_m: float = 0.15,
) -> dict[str, Any]:
    """Export derived Neris water surface + continuous mitred Žaliasis tiltas deck & piers."""
    ny, nx = terrain_grid_z.shape
    es = terrain_e0 + np.arange(nx, dtype=np.float64) * terrain_step
    ns = terrain_n0 + np.arange(ny, dtype=np.float64) * terrain_step

    # 1. Derive Neris river channel as largest low-elevation connected component (fail closed if absent)
    low_mask = terrain_grid_z <= water_threshold_las07_m
    labeled, n_comp = cc_label(low_mask)
    if n_comp == 0:
        raise ValueError(
            f"No low-elevation river channel cells found <= {water_threshold_las07_m:.2f} m LAS07 "
            f"(terrain min={float(terrain_grid_z.min()):.2f} m)."
        )
    comp_sizes = np.bincount(labeled.ravel())[1:]
    main_comp = int(np.argmax(comp_sizes)) + 1
    river_mask = labeled == main_comp

    riv_iy, riv_ix = np.where(river_mask)
    riv_es = es[riv_ix]
    riv_zs = terrain_grid_z[riv_iy, riv_ix]
    if len(riv_es) >= 10 and float(riv_es.max() - riv_es.min()) > 10.0:
        # Linear hydraulic slope fitted to low-elevation ground/gap-filled channel cells + explicit offset
        slope, intercept = np.polyfit(riv_es, riv_zs, 1)
        water_fn = lambda e_val: float(
            np.clip(
                slope * e_val + intercept + water_offset_above_channel_m,
                float(np.percentile(riv_zs, 5)),
                water_threshold_las07_m,
            )
        )
    else:
        med_w = float(np.median(riv_zs)) + water_offset_above_channel_m
        water_fn = lambda _e_val: med_w

    # Dilate water mask by 1 cell so water plane tucks cleanly under embankments with zero edge cracks
    water_cell_mask = np.zeros((ny - 1, nx - 1), dtype=bool)
    water_cell_mask |= river_mask[:-1, :-1] | river_mask[:-1, 1:] | river_mask[1:, :-1] | river_mask[1:, 1:]
    padded_wc = np.pad(water_cell_mask, 1, mode="constant", constant_values=False)
    water_cell_mask = padded_wc[1:-1, 1:-1] | padded_wc[:-2, 1:-1] | padded_wc[2:, 1:-1]

    w_pos: list[np.ndarray] = []
    w_nrm: list[np.ndarray] = []
    w_uv: list[np.ndarray] = []
    w_zs_used: list[float] = []
    c_iy, c_ix = np.where(water_cell_mask)
    for iy, ix in zip(c_iy, c_ix):
        ea, eb = float(es[ix]), float(es[ix + 1])
        na, nb = float(ns[iy]), float(ns[iy + 1])
        za, zb = water_fn(ea), water_fn(eb)
        w_zs_used.extend([za, zb])
        _append_quad(
            w_pos,
            w_nrm,
            w_uv,
            np.array([ea, na, za]),
            np.array([eb, na, zb]),
            np.array([eb, nb, zb]),
            np.array([ea, nb, za]),
            (ea - terrain_e0) / 10.0,
            (eb - terrain_e0) / 10.0,
            (na - terrain_n0) / 10.0,
            (nb - terrain_n0) / 10.0,
            origin_en,
            origin_las07_m,
        )

    water_z_min = round(min(w_zs_used), 2)
    water_z_max = round(max(w_zs_used), 2)
    w_p, w_n, w_u, w_i = _dedup_triangle_mesh(np.vstack(w_pos), np.vstack(w_nrm), np.vstack(w_uv))
    water_node = GlbNodeMesh(
        name="neris_water_surface",
        positions=w_p,
        normals=w_n,
        uvs=w_u,
        indices=w_i,
        material_index=0,
        extras={
            "navigation_layer": "water_non_walkable",
            "walkable": False,
            "provenance": "derived_from_lidar_ground_channel",
            "water_offset_above_channel_m": water_offset_above_channel_m,
            "water_elevation_range_las07_m": [water_z_min, water_z_max],
        },
    )

    # 2. Žaliasis tiltas deck: refine control Zs from real LiDAR class 6/12 points when present,
    #    and snap both north/south approach endpoints cleanly to the terrain mesh for 0.00 m transition step.
    ctrl = [list(pt) for pt in ZALIASIS_TILTAS_CONTROL_EN_Z]
    lidar_refined_stations = 0
    for idx in range(1, len(ctrl) - 1):
        ce, cn, _ = ctrl[idx]
        if len(bridge_lidar_pts) > 0:
            m = (np.abs(bridge_lidar_pts[:, 0] - ce) <= 14.0) & (np.abs(bridge_lidar_pts[:, 1] - cn) <= 8.0)
            if int(m.sum()) >= 30:
                ctrl[idx][2] = float(np.median(bridge_lidar_pts[m, 2]))
                lidar_refined_stations += 1

    # Snap south (idx=0) and north (idx=-1) approach ends to terrain grid elevation if inside tile
    for end_idx in (0, len(ctrl) - 1):
        ce, cn, _ = ctrl[end_idx]
        if terrain_e0 <= ce <= es[-1] and terrain_n0 <= cn <= ns[-1]:
            ctrl[end_idx][2] = _sample_grid_bilinear(terrain_grid_z, ce, cn, terrain_e0, terrain_n0, terrain_step)

    ctrl_arr = np.asarray(ctrl, dtype=np.float64)
    # Resample bridge centerline smoothly to 25 stations (~5.74 m spacing along ~138 m deck)
    seg_lens = np.linalg.norm(np.diff(ctrl_arr[:, :2], axis=0), axis=1)
    cum_s = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total_len = float(cum_s[-1])
    sample_s = np.linspace(0.0, total_len, 25)
    cl_e = np.interp(sample_s, cum_s, ctrl_arr[:, 0])
    cl_n = np.interp(sample_s, cum_s, ctrl_arr[:, 1])
    cl_z = np.interp(sample_s, cum_s, ctrl_arr[:, 2])

    # Compute shared mitred cross-sections at every station so adjacent segments share exact edges (zero wedge holes)
    n_st = len(sample_s)
    cl_pts = np.column_stack([cl_e, cl_n, cl_z])
    seg_dirs = np.diff(cl_pts[:, :2], axis=0)
    seg_dirs /= np.maximum(np.linalg.norm(seg_dirs, axis=1, keepdims=True), 1e-9)
    seg_rights = np.column_stack([seg_dirs[:, 1], -seg_dirs[:, 0]])

    mitre_rights = np.empty((n_st, 2), dtype=np.float64)
    mitre_rights[0] = seg_rights[0]
    mitre_rights[-1] = seg_rights[-1]
    for i in range(1, n_st - 1):
        bis = seg_rights[i - 1] + seg_rights[i]
        b_len = float(np.linalg.norm(bis))
        if b_len < 1e-9:
            mitre_rights[i] = seg_rights[i]
        else:
            b_unit = bis / b_len
            cos_half = max(float(np.dot(b_unit, seg_rights[i])), 0.5)
            mitre_rights[i] = b_unit / cos_half

    half_w = ZALIASIS_TILTAS_WIDTH_M / 2.0
    parapet_w = 0.50
    girder_drop = 0.02
    girder_depth = 1.40

    # Precompute shared station edge points (outer left/right + parapet inner left/right)
    deck_L = np.column_stack([cl_e - mitre_rights[:, 0] * half_w, cl_n - mitre_rights[:, 1] * half_w, cl_z])
    deck_R = np.column_stack([cl_e + mitre_rights[:, 0] * half_w, cl_n + mitre_rights[:, 1] * half_w, cl_z])
    par_in_L = np.column_stack(
        [cl_e - mitre_rights[:, 0] * (half_w - parapet_w), cl_n - mitre_rights[:, 1] * (half_w - parapet_w), cl_z]
    )
    par_in_R = np.column_stack(
        [cl_e + mitre_rights[:, 0] * (half_w - parapet_w), cl_n + mitre_rights[:, 1] * (half_w - parapet_w), cl_z]
    )

    deck_pos: list[np.ndarray] = []
    deck_nrm: list[np.ndarray] = []
    deck_uv: list[np.ndarray] = []
    struct_pos: list[np.ndarray] = []
    struct_nrm: list[np.ndarray] = []
    struct_uv: list[np.ndarray] = []

    z_off_top = np.array([0.0, 0.0, -girder_drop])
    z_off_bot = np.array([0.0, 0.0, -(girder_drop + girder_depth)])
    z_off_par = np.array([0.0, 0.0, 1.05])

    for i in range(n_st - 1):
        seg_l = float(sample_s[i + 1] - sample_s[i])
        # Navigable top deck surface sharing exact mitred cross-sections across every station
        _append_quad(
            deck_pos,
            deck_nrm,
            deck_uv,
            deck_L[i],
            deck_R[i],
            deck_R[i + 1],
            deck_L[i + 1],
            0.0,
            ZALIASIS_TILTAS_WIDTH_M,
            float(sample_s[i]),
            float(sample_s[i + 1]),
            origin_en,
            origin_las07_m,
        )

        # Continuous sloped girder strictly 2 cm below deck across entire span & approaches
        _append_sloped_prism_enz(
            struct_pos,
            struct_nrm,
            struct_uv,
            deck_L[i] + z_off_top,
            deck_R[i] + z_off_top,
            deck_R[i + 1] + z_off_top,
            deck_L[i + 1] + z_off_top,
            deck_L[i] + z_off_bot,
            deck_R[i] + z_off_bot,
            deck_R[i + 1] + z_off_bot,
            deck_L[i + 1] + z_off_bot,
            seg_l,
            origin_en,
            origin_las07_m,
            cap_start=(i == 0),
            cap_end=(i == n_st - 2),
        )
        # Continuous mitred green heritage parapets along left and right outer edges
        _append_sloped_prism_enz(
            struct_pos,
            struct_nrm,
            struct_uv,
            deck_L[i] + z_off_par,
            par_in_L[i] + z_off_par,
            par_in_L[i + 1] + z_off_par,
            deck_L[i + 1] + z_off_par,
            deck_L[i],
            par_in_L[i],
            par_in_L[i + 1],
            deck_L[i + 1],
            seg_l,
            origin_en,
            origin_las07_m,
            cap_start=(i == 0),
            cap_end=(i == n_st - 2),
        )
        _append_sloped_prism_enz(
            struct_pos,
            struct_nrm,
            struct_uv,
            par_in_R[i] + z_off_par,
            deck_R[i] + z_off_par,
            deck_R[i + 1] + z_off_par,
            par_in_R[i + 1] + z_off_par,
            par_in_R[i],
            deck_R[i],
            deck_R[i + 1],
            par_in_R[i + 1],
            seg_l,
            origin_en,
            origin_las07_m,
            cap_start=(i == 0),
            cap_end=(i == n_st - 2),
        )

    # Add 2 river piers beneath the main span (at 34% and 66% of bridge length) down into riverbed
    z_pier_base = water_z_min - 2.5
    t_all = ctrl_arr[-1, :2] - ctrl_arr[0, :2]
    t_all /= max(float(np.linalg.norm(t_all)), 1e-9)
    r_all = np.array([t_all[1], -t_all[0]], dtype=np.float64)
    for frac in (0.34, 0.66):
        pe = float(np.interp(frac * total_len, sample_s, cl_e))
        pn = float(np.interp(frac * total_len, sample_s, cl_n))
        pz = float(np.interp(frac * total_len, sample_s, cl_z)) - (girder_drop + girder_depth)
        _append_box_enz(
            struct_pos,
            struct_nrm,
            struct_uv,
            np.array([pe - t_all[0] * 1.8, pn - t_all[1] * 1.8, pz]),
            np.array([pe + t_all[0] * 1.8, pn + t_all[1] * 1.8, pz]),
            r_all,
            half_w - 1.0,
            z_pier_base,
            pz,
            origin_en,
            origin_las07_m,
        )

    deck_z_min = round(float(cl_z.min()), 2)
    deck_z_max = round(float(cl_z.max()), 2)
    clearance_m = round(float(cl_z[len(cl_z) // 2]) - water_z_max, 2)

    d_p, d_n, d_u, d_i = _dedup_triangle_mesh(np.vstack(deck_pos), np.vstack(deck_nrm), np.vstack(deck_uv))
    s_p, s_n, s_u, s_i = _dedup_triangle_mesh(np.vstack(struct_pos), np.vstack(struct_nrm), np.vstack(struct_uv))
    deck_node = GlbNodeMesh(
        name="zaliasis_tiltas_deck",
        positions=d_p,
        normals=d_n,
        uvs=d_u,
        indices=d_i,
        material_index=1,
        extras={
            "navigation_layer": "bridge_deck",
            "walkable": True,
            "provenance": "measured_lidar_with_authored_deck_mesh",
            "lidar_refined_stations": lidar_refined_stations,
            "deck_width_m": ZALIASIS_TILTAS_WIDTH_M,
            "deck_length_m": round(total_len, 2),
            "deck_elevation_range_las07_m": [deck_z_min, deck_z_max],
            "clearance_above_neris_m": clearance_m,
        },
    )
    struct_node = GlbNodeMesh(
        name="zaliasis_tiltas_structure",
        positions=s_p,
        normals=s_n,
        uvs=s_u,
        indices=s_i,
        material_index=2,
        extras={
            "navigation_layer": "bridge_structure",
            "walkable": False,
            "provenance": "measured_lidar_with_authored_deck_mesh",
        },
    )

    glb_bytes = write_glb(
        out_glb,
        [water_node, deck_node, struct_node],
        WATER_BRIDGE_MATERIALS,
        scene_name="VilniusNerisAndZaliasisTiltas",
        asset_extras={
            "horizontal_crs": "EPSG:3346",
            "vertical_crs": "EPSG:9666",
            "vertical_datum": "LAS07",
            "origin_epsg3346_en": list(origin_en),
            "origin_las07_m": origin_las07_m,
            "axis_convention": CANONICAL_AXIS_CONVENTION,
        },
    )
    summary = read_glb_summary(glb_bytes)
    return {
        "glb_sha256": _sha256_bytes(glb_bytes),
        "glb_size_bytes": len(glb_bytes),
        "vertex_count": summary["vertex_count"],
        "triangle_count": summary["triangle_count"],
        "node_count": summary["node_count"],
        "bbox_y_min_las07_m": round(float(summary["bbox_min"][1]) + origin_las07_m, 2),
        "bbox_y_max_las07_m": round(float(summary["bbox_max"][1]) + origin_las07_m, 2),
        "water_elevation_range_las07_m": [water_z_min, water_z_max],
        "bridge_deck_elevation_range_las07_m": [deck_z_min, deck_z_max],
        "bridge_clearance_above_neris_m": clearance_m,
        "lidar_refined_stations": lidar_refined_stations,
    }


def build_open_city_dataset(
    lidar_dir: Path,
    buildings_parquet: Path,
    lidar_heights_csv: Path,
    ovl2_path: Path,
    lod2_meta_json: Path,
    pilot_config_json: Path,
    out_dir: Path,
    grid_spacing_m: float = 4.0,
    dataset_version: str = "v2026.1",
) -> dict[str, Any]:
    """Run the full Data-First Slice 1 offline export and validate dataset_manifest.json before atomic write."""
    cfg = strict_json_loads(pilot_config_json.read_text(encoding="utf-8"))
    bbox_en = tuple(float(v) for v in cfg["bbox_epsg3346_en"])
    origin_en = canonical_origin_epsg3346(CANONICAL_ORIGIN_WGS84)
    out_dir.mkdir(parents=True, exist_ok=True)

    terrain_res = build_terrain_grid_and_glb(
        lidar_dir=lidar_dir,
        bbox_epsg3346_en=bbox_en,
        origin_en=origin_en,
        out_glb=out_dir / "terrain.glb",
        grid_spacing_m=grid_spacing_m,
        origin_las07_m=CANONICAL_ORIGIN_LAS07_M,
    )
    records, inv_counts = reconcile_buildings(
        buildings_parquet=buildings_parquet,
        lidar_heights_csv=lidar_heights_csv,
        lod2_meta_json=lod2_meta_json,
        terrain_grid_z=terrain_res["grid_z"],
        terrain_e0=terrain_res["e0"],
        terrain_n0=terrain_res["n0"],
        terrain_step=terrain_res["step"],
    )
    bldg_res = build_buildings_glb_and_cityjson(
        records=records,
        ovl2_path=ovl2_path,
        origin_en=origin_en,
        out_glb=out_dir / "buildings_lod2.glb",
        out_index_json=out_dir / "buildings_index.json",
        out_cityjson=out_dir / "vilnius_buildings.city.json",
        origin_las07_m=CANONICAL_ORIGIN_LAS07_M,
    )
    wb_res = build_water_and_bridge_glb(
        terrain_grid_z=terrain_res["grid_z"],
        terrain_e0=terrain_res["e0"],
        terrain_n0=terrain_res["n0"],
        terrain_step=terrain_res["step"],
        bridge_lidar_pts=terrain_res["bridge_lidar_pts"],
        origin_en=origin_en,
        out_glb=out_dir / "water_bridge.glb",
        origin_las07_m=CANONICAL_ORIGIN_LAS07_M,
    )

    # Compute exact elevation bounds directly from all exported GLB geometry extrema (includes piers & roof peaks)
    elev_range = [
        round(min(terrain_res["bbox_y_min_las07_m"], bldg_res["bbox_y_min_las07_m"], wb_res["bbox_y_min_las07_m"]), 2),
        round(max(terrain_res["bbox_y_max_las07_m"], bldg_res["bbox_y_max_las07_m"], wb_res["bbox_y_max_las07_m"]), 2),
    ]

    bldg_notes = f"OVL2 max match dist={bldg_res['ovl2_max_match_dist_m']} m"
    if bldg_res["roof_vs_csv_p90_median_diff_m"] is not None:
        bldg_notes += (
            f"; LoD2.2 mesh apex vs CSV p90 roof median diff={bldg_res['roof_vs_csv_p90_median_diff_m']} m "
            f"(p90={bldg_res['roof_vs_csv_p90_p90_diff_m']} m)."
        )

    manifest = {
        "schema_version": "1.0.0",
        "dataset_id": "vilnius_open_city_pilot_v1",
        "dataset_version": dataset_version,
        "tile_id": str(cfg["tile_id"]),
        "license": "CC-BY-4.0",
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "coordinate_system": {
            "horizontal_crs": "EPSG:3346",
            "vertical_crs": "EPSG:9666",
            "vertical_datum": "LAS07",
            "geographic_crs": "EPSG:4326",
            "units": "metre",
            "origin_epsg3346_en": list(origin_en),
            "origin_wgs84": [CANONICAL_ORIGIN_WGS84[0], CANONICAL_ORIGIN_WGS84[1]],
            "origin_las07_m": CANONICAL_ORIGIN_LAS07_M,
            "axis_convention": CANONICAL_AXIS_CONVENTION,
            "epsg3346_las07_to_gltf_4x4": epsg3346_las07_to_gltf_4x4(origin_en, CANONICAL_ORIGIN_LAS07_M),
            "bbox_epsg3346_en": list(bbox_en),
            "elevation_range_las07_m": elev_range,
            "vertical_transform_note": (
                "Heights are LAS07 (EPSG:9666) orthometric metres; apply an explicit geoid separation "
                "(~24.2 m EGM2008/LIT20G in Vilnius) before comparing against WGS84 ellipsoidal height. "
                "epsg3346_las07_to_gltf_4x4 is stored row-major."
            ),
        },
        "building_inventory": inv_counts,
        "assets": {
            "terrain_glb": {
                "path": "terrain.glb",
                "format": "glb_2_0",
                "sha256": terrain_res["glb_sha256"],
                "size_bytes": terrain_res["glb_size_bytes"],
                "provenance": "measured_with_gap_fill",
                "vertex_count": terrain_res["vertex_count"],
                "triangle_count": terrain_res["triangle_count"],
                "node_count": terrain_res["node_count"],
                "grid_spacing_m": float(grid_spacing_m),
                "populated_fraction": terrain_res["populated_fraction"],
            },
            "buildings_glb": {
                "path": "buildings_lod2.glb",
                "format": "glb_2_0",
                "sha256": bldg_res["glb_sha256"],
                "size_bytes": bldg_res["glb_size_bytes"],
                "provenance": "mixed_measured_inferred",
                "vertex_count": bldg_res["glb_vertex_count"],
                "triangle_count": bldg_res["glb_triangle_count"],
                "node_count": bldg_res["glb_node_count"],
                "feature_count": bldg_res["feature_count"],
                "notes": bldg_notes,
            },
            "buildings_index_json": {
                "path": "buildings_index.json",
                "format": "json",
                "sha256": bldg_res["index_sha256"],
                "size_bytes": bldg_res["index_size_bytes"],
                "provenance": "mixed_measured_inferred",
                "feature_count": bldg_res["feature_count"],
            },
            "buildings_cityjson": {
                "path": "vilnius_buildings.city.json",
                "format": "cityjson_2_0",
                "sha256": bldg_res["cityjson_sha256"],
                "size_bytes": bldg_res["cityjson_size_bytes"],
                "provenance": "mixed_measured_inferred",
                "feature_count": bldg_res["feature_count"],
            },
            "water_bridge_glb": {
                "path": "water_bridge.glb",
                "format": "glb_2_0",
                "sha256": wb_res["glb_sha256"],
                "size_bytes": wb_res["glb_size_bytes"],
                "provenance": "derived_with_authored_bridge",
                "vertex_count": wb_res["vertex_count"],
                "triangle_count": wb_res["triangle_count"],
                "node_count": wb_res["node_count"],
                "notes": (
                    f"Neris water derived from low-elevation class-2 channel + 0.15 m offset "
                    f"(LAS07 {wb_res['water_elevation_range_las07_m']} m); "
                    f"Žaliasis tiltas mitred deck LAS07 {wb_res['bridge_deck_elevation_range_las07_m']} m "
                    f"(clearance {wb_res['bridge_clearance_above_neris_m']} m, "
                    f"LiDAR-refined stations={wb_res['lidar_refined_stations']}/5)."
                ),
            },
        },
        "attributions": [
            {
                "dataset": "Lidar_DR_LT (ASPRS ground & building point cloud)",
                "provider": "© Nacionalinė žemės tarnyba prie Aplinkos ministerijos, 2025",
                "license": "CC-BY-4.0",
                "source_url": "https://www.geoportal.lt/geoportal/",
            },
            {
                "dataset": "GRPK Building Footprints & RC Building Uses",
                "provider": "© Lietuvos Respublikos aplinkos ministerija / SSVA / VĮ Registrų centras via geoportal.lt",
                "license": "CC-BY-4.0",
                "source_url": "https://www.inspire-geoportal.lt/geoserver/bu/wfs",
            },
        ],
        "privacy_status": {
            "contains_street_imagery": False,
            "gdpr_clearance": "not_applicable_aerial_cadastral_only",
        },
    }

    # Validate in memory BEFORE atomically writing dataset_manifest.json last
    manifest_path = out_dir / "dataset_manifest.json"
    v = load_validator("dataset_manifest.schema.json")
    schema_errors = [
        f"{manifest_path}: {e.message} (at {'/'.join(map(str, e.absolute_path)) or '<root>'})"
        for e in v.iter_errors(manifest)
    ]
    schema_errors.extend(validate_manifest_semantics(manifest, manifest_path))
    if schema_errors:
        raise ValueError("Generated dataset_manifest.json failed schema validation: " + "; ".join(schema_errors[:5]))
    _write_bytes_atomic(manifest_path, (json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser(description="Build canonical Open Vilnius 3D open-city dataset (GLB + CityJSON 2.0).")
    ap.add_argument("--lidar-dir", type=Path, default=ROOT / "data" / "raw" / "lidar")
    ap.add_argument("--buildings-parquet", type=Path, default=ROOT / "data" / "parquet" / "buildings.parquet")
    ap.add_argument("--lidar-heights-csv", type=Path, default=ROOT / "data" / "derived" / "lidar_heights_2025.csv")
    ap.add_argument("--ovl2", type=Path, default=ROOT / "data" / "derived" / "vilnius_lod2_2025.ovl2")
    ap.add_argument("--lod2-meta", type=Path, default=ROOT / "data" / "derived" / "vilnius_lod2_2025.meta.json")
    ap.add_argument("--config", type=Path, default=ROOT / "config" / "pilot_tile.json")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data" / "build" / "open_city_v1")
    ap.add_argument("--grid-spacing-m", type=float, default=4.0)
    ap.add_argument("--dataset-version", default="v2026.1")
    args = ap.parse_args()

    manifest = build_open_city_dataset(
        lidar_dir=args.lidar_dir,
        buildings_parquet=args.buildings_parquet,
        lidar_heights_csv=args.lidar_heights_csv,
        ovl2_path=args.ovl2,
        lod2_meta_json=args.lod2_meta,
        pilot_config_json=args.config,
        out_dir=args.out_dir,
        grid_spacing_m=args.grid_spacing_m,
        dataset_version=args.dataset_version,
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
