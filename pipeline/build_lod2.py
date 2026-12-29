#!/usr/bin/env python3
"""Generate open CC-BY-4.0 CityJSON 2.0 LoD2.2 pitched-roof buildings via 3DBAG roofer and pack a compact viewer mesh.

Pipeline:
  1. Exports GRPK buildings.parquet (EPSG:3346) -> temporary EPSG:3346 GeoJSON.
  2. Runs native 3DBAG `roofer` (--lod12 --lod22 --id-attribute building_id --srs EPSG:3346)
     against local Lidar_DR_LT .laz sheets -> CityJSON 2.0 sequence (*.city.jsonl in data/build/lod2/).
  3. Triangulates every LoD2.2 RoofSurface / WallSurface (exact Shapely constrained Delaunay for
     concave faces and interior rings/holes), converts EPSG:3346 -> deck.gl Web Mercator meter
     offsets centered on the pilot tile (zero meridian-convergence drift vs MapLibre), subtracts
     each building's own rf_h_ground so every structure sits flush on flat MapLibre z=0, and writes
     an ultra-compact gzip-wrapped OVL2 binary mesh (`data/derived/vilnius_lod2_2025.ovl2`, < 2 MB
     for ~1,000 buildings) plus a SHA-256-bound coverage sidecar (`.meta.json`).

Usage:
  # Run roofer + pack OVL2 mesh
  python3 -m pipeline.build_lod2 --roofer-bin /path/to/roofer --lidar-dir data/raw/lidar

  # Pack OVL2 mesh from an already-generated CityJSONSeq generation directory
  # (pass the printed cityjson_dir / gen_<hex> path when multiple generations exist)
  python3 -m pipeline.build_lod2 --pack-only --cityjson-dir data/build/lod2/cityjson/gen_<hex> --out-mesh data/derived/vilnius_lod2_2025.ovl2
"""
from __future__ import annotations

import argparse
import collections
import gzip
import hashlib
import json
import math
import os
import shutil
import struct
import subprocess
import tempfile
import uuid
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
from pyproj import Transformer
from shapely import constrained_delaunay_triangles, from_wkb
from shapely.geometry import Polygon, mapping

ROOT = Path(__file__).resolve().parent.parent
OVL2_MAGIC = b"OVL2"
OVL2_VERSION = 1
OVL2_HEADER_FMT = "<4sIII2d2f"
OVL2_HEADER_SIZE = struct.calcsize(OVL2_HEADER_FMT)  # 40 bytes
# Matches @math.gl/web-mercator EARTH_CIRCUMFERENCE (40.03e6 m) used by deck.gl METER_OFFSETS
DECKGL_EARTH_CIRCUMFERENCE_M = 40_030_000.0
REPAIR_SNAP_TOL_M = 0.05

# Material palette indices (must match viewer/index.html OVL2_PALETTE)
MAT_ROOF_SLANTED = 0
MAT_ROOF_FLAT = 1
USE_TO_WALL_MAT = {
    "Multi-apartment": 2,
    "Administrative": 3,
    "Culture": 4,
    "Culture and education": 4,
    "Trade": 5,
    "Hotels": 6,
    "Science": 7,
    "Religious": 8,
}
MAT_WALL_OTHER = 9


def _newell_normal(pts: np.ndarray) -> np.ndarray:
    """Compute robust unit Newell normal for a 3D planar polygon ring."""
    n = np.zeros(3, dtype=np.float64)
    k = len(pts)
    if k < 3:
        return n
    nxt = np.roll(pts, -1, axis=0)
    n[0] = float(np.sum((pts[:, 1] - nxt[:, 1]) * (pts[:, 2] + nxt[:, 2])))
    n[1] = float(np.sum((pts[:, 2] - nxt[:, 2]) * (pts[:, 0] + nxt[:, 0])))
    n[2] = float(np.sum((pts[:, 0] - nxt[:, 0]) * (pts[:, 1] + nxt[:, 1])))
    norm = float(np.linalg.norm(n))
    return (n / norm) if norm > 1e-12 else np.zeros(3, dtype=np.float64)


def _dedup_ring(ring: list[int], coords: np.ndarray) -> list[int]:
    """Strip consecutive duplicate vertex indices (including closing wrap)."""
    out: list[int] = []
    for idx in ring:
        if not out or (idx != out[-1] and float(np.linalg.norm(coords[idx] - coords[out[-1]])) > 1e-6):
            out.append(idx)
    while len(out) > 1 and (out[-1] == out[0] or float(np.linalg.norm(coords[out[-1]] - coords[out[0]])) <= 1e-6):
        out.pop()
    return out


def _wgs84_to_deckgl_meter_offsets(
    lons: np.ndarray,
    lats: np.ndarray,
    origin_lon: float,
    origin_lat: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Project WGS84 (lon, lat) into deck.gl COORDINATE_SYSTEM.METER_OFFSETS around (origin_lon, origin_lat)."""
    cos_lat0 = math.cos(math.radians(origin_lat))
    xs_m = (lons - origin_lon) * (DECKGL_EARTH_CIRCUMFERENCE_M / 360.0) * cos_lat0
    y0 = math.log(math.tan(math.pi / 4.0 + math.radians(origin_lat) / 2.0))
    ys_m = (DECKGL_EARTH_CIRCUMFERENCE_M / (2.0 * math.pi)) * cos_lat0 * (
        np.log(np.tan(math.pi / 4.0 + np.radians(lats) / 2.0)) - y0
    )
    return xs_m, ys_m


def triangulate_cityjson_face(
    face: list[list[int]],
    coords: np.ndarray,
    stats: dict[str, int] | None = None,
) -> tuple[list[tuple[int, int, int]], np.ndarray]:
    """Triangulate a 3D planar CityJSON face (possibly concave or with holes) returning (triangles, unit_normal)."""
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

    # Fast path 1: simple triangle
    if len(ext) == 3 and not holes:
        return [(ext[0], ext[1], ext[2])], normal

    # Build orthonormal 2D basis (u, v) in the face plane
    ref = np.array([1.0, 0.0, 0.0]) if abs(normal[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(normal, ref)
    u /= float(np.linalg.norm(u))
    v = np.cross(normal, u)
    origin = ext_pts[0]

    def proj2d(indices: list[int]) -> list[tuple[float, float]]:
        rel = coords[indices] - origin
        return [(float(p @ u), float(p @ v)) for p in rel]

    ext_2d = proj2d(ext)

    # Fast path 2: convex quad with no holes
    if len(ext) == 4 and not holes:
        p0, p1, p2, p3 = ext_2d
        c0 = (p1[0] - p0[0]) * (p2[1] - p1[1]) - (p1[1] - p0[1]) * (p2[0] - p1[0])
        c1 = (p2[0] - p1[0]) * (p3[1] - p2[1]) - (p2[1] - p1[1]) * (p3[0] - p2[0])
        c2 = (p3[0] - p2[0]) * (p0[1] - p3[1]) - (p3[1] - p2[1]) * (p0[0] - p3[0])
        c3 = (p0[0] - p3[0]) * (p1[1] - p0[1]) - (p0[1] - p3[1]) * (p1[0] - p0[0])
        if (c0 > 0 and c1 > 0 and c2 > 0 and c3 > 0) or (c0 < 0 and c1 < 0 and c2 < 0 and c3 < 0):
            return [(ext[0], ext[1], ext[2]), (ext[0], ext[2], ext[3])], normal

    # General path: exact Shapely constrained Delaunay triangulation (handles concave faces & holes)
    holes_2d = [proj2d(h) for h in holes]
    poly = Polygon(ext_2d, holes_2d)
    if not poly.is_valid:
        poly = poly.buffer(0)
        if stats is not None:
            stats["repaired_faces"] = stats.get("repaired_faces", 0) + 1
    if poly.is_empty or poly.area < 1e-6:
        return [], normal

    # Map projected 2D vertices back to exact original vertex indices (bounded by REPAIR_SNAP_TOL_M)
    all_idx = list(ext)
    all_2d = list(ext_2d)
    for h, h2 in zip(holes, holes_2d):
        all_idx.extend(h)
        all_2d.extend(h2)
    pts_2d_arr = np.asarray(all_2d, dtype=np.float64)
    tol2 = REPAIR_SNAP_TOL_M * REPAIR_SNAP_TOL_M

    def lookup_idx(x: float, y: float) -> int | None:
        d2 = (pts_2d_arr[:, 0] - x) ** 2 + (pts_2d_arr[:, 1] - y) ** 2
        best = int(np.argmin(d2))
        if float(d2[best]) > tol2:
            return None
        return all_idx[best]

    tris: list[tuple[int, int, int]] = []
    geom_coll = constrained_delaunay_triangles(poly)
    for tri_poly in getattr(geom_coll, "geoms", [geom_coll]):
        if not isinstance(tri_poly, Polygon) or tri_poly.is_empty:
            continue
        tcoords = list(tri_poly.exterior.coords)
        if len(tcoords) < 4:
            continue
        i0 = lookup_idx(tcoords[0][0], tcoords[0][1])
        i1 = lookup_idx(tcoords[1][0], tcoords[1][1])
        i2 = lookup_idx(tcoords[2][0], tcoords[2][1])
        if i0 is None or i1 is None or i2 is None:
            if stats is not None:
                stats["dropped_repair_tris"] = stats.get("dropped_repair_tris", 0) + 1
            continue
        if len({i0, i1, i2}) < 3:
            continue
        # Ensure triangle winding agrees with face outward Newell normal
        tn = np.cross(coords[i1] - coords[i0], coords[i2] - coords[i0])
        area2 = float(np.linalg.norm(tn))
        if area2 < 1e-6:
            continue
        if float(np.dot(tn, normal)) < 0.0:
            i1, i2 = i2, i1
        tris.append((i0, i1, i2))
    return tris, normal


def encode_ovl2_bytes(
    vertices_m: np.ndarray,
    triangles: np.ndarray,
    materials: np.ndarray,
    origin_lon: float,
    origin_lat: float,
    compress: bool = True,
) -> bytes:
    """Encode deck.gl Web Mercator meter-offset triangulated LoD2.2 mesh into compact OVL2 binary format."""
    if vertices_m.ndim != 2 or vertices_m.shape[1] != 3 or len(vertices_m) == 0:
        raise ValueError("vertices_m must be non-empty (V, 3)")
    if triangles.ndim != 2 or triangles.shape[1] != 3 or len(triangles) == 0:
        raise ValueError("triangles must be non-empty (T, 3)")
    if len(materials) != len(triangles):
        raise ValueError("materials length must match triangles length")

    n_verts = int(len(vertices_m))
    n_tris = int(len(triangles))
    max_abs_xy = float(np.max(np.abs(vertices_m[:, :2])))
    max_z = float(np.max(np.maximum(vertices_m[:, 2], 0.0)))
    xy_scale_m = max(0.02, max_abs_xy / 32000.0)
    z_scale_m = max(0.01, max_z / 65000.0)

    q_xy = np.clip(np.rint(vertices_m[:, :2] / xy_scale_m), -32767, 32767).astype("<i2")
    q_z = np.clip(np.rint(np.maximum(vertices_m[:, 2], 0.0) / z_scale_m), 0, 65535).astype("<u2")
    tri_u32 = triangles.astype("<u4")
    mat_u8 = materials.astype("u1")

    header = struct.pack(
        OVL2_HEADER_FMT,
        OVL2_MAGIC,
        OVL2_VERSION,
        n_verts,
        n_tris,
        float(origin_lon),
        float(origin_lat),
        float(xy_scale_m),
        float(z_scale_m),
    )
    pad_len = (4 - ((n_verts * 6) % 4)) % 4
    raw = b"".join([header, q_xy.tobytes(), q_z.tobytes(), b"\x00" * pad_len, tri_u32.tobytes(), mat_u8.tobytes()])
    return gzip.compress(raw, compresslevel=9, mtime=0) if compress else raw


def decode_ovl2_bytes(blob: bytes) -> dict[str, Any]:
    """Decode an OVL2 binary mesh (gzip-wrapped or raw) back into float32 vertices, triangles, and materials."""
    raw = gzip.decompress(blob) if blob[:2] == b"\x1f\x8b" else blob
    if len(raw) < OVL2_HEADER_SIZE:
        raise ValueError("Truncated OVL2 buffer")
    magic, version, n_verts, n_tris, origin_lon, origin_lat, xy_scale, z_scale = struct.unpack_from(
        OVL2_HEADER_FMT, raw, 0
    )
    if magic != OVL2_MAGIC or version != OVL2_VERSION:
        raise ValueError(f"Unsupported OVL2 header: magic={magic!r}, version={version}")
    if n_verts == 0 or n_tris == 0:
        raise ValueError(f"OVL2 mesh must be non-empty: n_verts={n_verts}, n_tris={n_tris}")
    if not (
        math.isfinite(origin_lon)
        and math.isfinite(origin_lat)
        and math.isfinite(xy_scale)
        and math.isfinite(z_scale)
    ):
        raise ValueError("OVL2 header contains non-finite numeric fields")
    if not (-180.0 <= origin_lon <= 180.0 and -85.051129 <= origin_lat <= 85.051129):
        raise ValueError(f"OVL2 origin out of Web Mercator bounds: ({origin_lon}, {origin_lat})")
    if xy_scale <= 0.0 or z_scale <= 0.0:
        raise ValueError(f"OVL2 scales must be positive: xy_scale={xy_scale}, z_scale={z_scale}")

    off = OVL2_HEADER_SIZE
    xy_bytes = n_verts * 4
    z_bytes = n_verts * 2
    pad_len = (4 - ((n_verts * 6) % 4)) % 4
    tri_bytes = n_tris * 12
    mat_bytes = n_tris
    expected = off + xy_bytes + z_bytes + pad_len + tri_bytes + mat_bytes
    if len(raw) != expected:
        raise ValueError(f"OVL2 byte length mismatch: got {len(raw)}, expected {expected}")

    q_xy = np.frombuffer(raw, dtype="<i2", count=n_verts * 2, offset=off).reshape(n_verts, 2)
    off += xy_bytes
    q_z = np.frombuffer(raw, dtype="<u2", count=n_verts, offset=off)
    off += z_bytes + pad_len
    tris = np.frombuffer(raw, dtype="<u4", count=n_tris * 3, offset=off).reshape(n_tris, 3)
    off += tri_bytes
    mats = np.frombuffer(raw, dtype="u1", count=n_tris, offset=off)
    if n_tris > 0 and int(np.max(tris)) >= n_verts:
        raise ValueError(f"OVL2 triangle index out of bounds: max={int(np.max(tris))} >= n_verts={n_verts}")
    if n_tris > 0 and int(np.max(mats)) > MAT_WALL_OTHER:
        raise ValueError(f"OVL2 material index out of range: max={int(np.max(mats))} > {MAT_WALL_OTHER}")

    verts = np.column_stack(
        [
            q_xy[:, 0].astype(np.float32) * np.float32(xy_scale),
            q_xy[:, 1].astype(np.float32) * np.float32(xy_scale),
            q_z.astype(np.float32) * np.float32(z_scale),
        ]
    )
    return {
        "origin_lon": origin_lon,
        "origin_lat": origin_lat,
        "xy_scale_m": xy_scale,
        "z_scale_m": z_scale,
        "vertices_m": verts,
        "triangles": tris.copy(),
        "materials": mats.copy(),
    }


def _collect_solids(geom: dict[str, Any]) -> tuple[list[list[list[int]]], list[int | None], list[dict[str, Any]]]:
    """Flatten Solid / MultiSolid / CompositeSolid CityJSON geometry into (faces, semantic_indices, surfaces)."""
    gtype = geom.get("type")
    bounds = geom.get("boundaries") or []
    sem = geom.get("semantics") or {}
    surfaces = sem.get("surfaces") or []
    vals = sem.get("values")

    faces: list[list[list[int]]] = []
    sem_idx: list[int | None] = []

    if gtype == "Solid":
        for si, shell in enumerate(bounds):
            svals = vals[si] if isinstance(vals, list) and si < len(vals) else None
            for fi, face in enumerate(shell):
                faces.append(face)
                sem_idx.append(svals[fi] if isinstance(svals, list) and fi < len(svals) else None)
    elif gtype in ("MultiSolid", "CompositeSolid"):
        for mi, solid in enumerate(bounds):
            mvals = vals[mi] if isinstance(vals, list) and mi < len(vals) else None
            for si, shell in enumerate(solid):
                svals = mvals[si] if isinstance(mvals, list) and si < len(mvals) else None
                for fi, face in enumerate(shell):
                    faces.append(face)
                    sem_idx.append(svals[fi] if isinstance(svals, list) and fi < len(svals) else None)
    elif gtype in ("MultiSurface", "CompositeSurface"):
        for fi, face in enumerate(bounds):
            faces.append(face)
            sem_idx.append(vals[fi] if isinstance(vals, list) and fi < len(vals) else None)
    return faces, sem_idx, surfaces


def pack_cityjson_dir_to_ovl2(
    cityjson_dir: Path,
    out_mesh: Path,
    origin_lon: float | None = None,
    origin_lat: float | None = None,
    use_map: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Convert roofer CityJSON 2.0 sequence (*.city.jsonl) into a compact deck.gl Web Mercator meter-offset OVL2 mesh."""
    cj_files = sorted(cityjson_dir.rglob("*.city.jsonl"))
    if not cj_files:
        raise FileNotFoundError(f"No *.city.jsonl files found under {cityjson_dir}")

    tf_3346_to_4326 = Transformer.from_crs("EPSG:3346", "EPSG:4326", always_xy=True)

    # First pass: read CityJSON transform & collect per-building vertices + features
    parsed_buildings: list[tuple[dict[str, Any], np.ndarray]] = []
    all_e: list[float] = []
    all_n: list[float] = []
    roof_types: collections.Counter[str] = collections.Counter()
    rmse_lod12: list[float] = []
    rmse_lod22: list[float] = []

    for cf in cj_files:
        scale = np.array([1.0, 1.0, 1.0], dtype=np.float64)
        translate = np.array([0.0, 0.0, 0.0], dtype=np.float64)
        for line in cf.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            otype = obj.get("type")
            if otype == "CityJSON":
                t = obj.get("transform") or {}
                if "scale" in t:
                    scale = np.asarray(t["scale"], dtype=np.float64)
                if "translate" in t:
                    translate = np.asarray(t["translate"], dtype=np.float64)
                continue
            if otype != "CityJSONFeature":
                continue
            raw_v = obj.get("vertices") or []
            if raw_v:
                verts_3346 = np.asarray(raw_v, dtype=np.float64) * scale + translate
                all_e.append(float(np.mean(verts_3346[:, 0])))
                all_n.append(float(np.mean(verts_3346[:, 1])))
            else:
                verts_3346 = np.empty((0, 3), dtype=np.float64)
            parsed_buildings.append((obj, verts_3346))

    if not parsed_buildings:
        raise ValueError(f"No CityJSONFeature buildings found in {cityjson_dir}")

    if origin_lon is None or origin_lat is None:
        if not all_e:
            raise ValueError(f"No vertex-bearing CityJSONFeature buildings found in {cityjson_dir}")
        ol, oa = tf_3346_to_4326.transform(float(np.mean(all_e)), float(np.mean(all_n)))
        origin_lon = float(ol)
        origin_lat = float(oa)

    vertex_chunks: list[np.ndarray] = []
    tri_chunks: list[np.ndarray] = []
    mat_chunks: list[np.ndarray] = []
    vert_offset = 0
    buildings_lod22 = 0
    buildings_fallback_lod12 = 0
    covered_building_ids: list[str] = []
    uncovered_building_ids: list[str] = []
    seen_bids: set[str] = set()
    roof_tri_count = 0
    wall_tri_count = 0
    tri_stats: dict[str, int] = {"repaired_faces": 0, "dropped_repair_tris": 0}

    for obj, verts_3346 in parsed_buildings:
        city_objs = obj.get("CityObjects") or {}
        b_attrs: dict[str, Any] = {}
        bid = str(obj.get("id") or "")
        for cid, co in city_objs.items():
            if co.get("type") == "Building":
                b_attrs = co.get("attributes") or {}
                if not bid:
                    bid = str(b_attrs.get("building_id") or cid)
                roof_types[str(b_attrs.get("rf_roof_type") or "unknown")] += 1
                if b_attrs.get("rf_rmse_lod12") is not None:
                    rmse_lod12.append(float(b_attrs["rf_rmse_lod12"]))
                if b_attrs.get("rf_rmse_lod22") is not None:
                    rmse_lod22.append(float(b_attrs["rf_rmse_lod22"]))
                break
        if bid and bid in seen_bids:
            raise ValueError(f"Duplicate building_id {bid!r} across CityJSONSeq inputs in {cityjson_dir}")
        if bid:
            seen_bids.add(bid)

        use_title = (use_map or {}).get(bid) or b_attrs.get("rc_use_title")
        wall_mat = USE_TO_WALL_MAT.get(str(use_title or ""), MAT_WALL_OTHER)

        if len(verts_3346) == 0:
            if bid:
                uncovered_building_ids.append(bid)
            continue

        z_base = float(b_attrs["rf_h_ground"]) if b_attrs.get("rf_h_ground") is not None else float(np.min(verts_3346[:, 2]))

        # Convert EPSG:3346 (E, N) -> EPSG:4326 -> exact deck.gl METER_OFFSETS around (origin_lon, origin_lat)
        lons, lats = tf_3346_to_4326.transform(verts_3346[:, 0], verts_3346[:, 1])
        xs_m, ys_m = _wgs84_to_deckgl_meter_offsets(
            np.asarray(lons, dtype=np.float64),
            np.asarray(lats, dtype=np.float64),
            origin_lon,
            origin_lat,
        )
        zs_m = np.maximum(0.0, verts_3346[:, 2] - z_base)
        verts_offset = np.column_stack([xs_m, ys_m, zs_m])

        b_tris: list[tuple[int, int, int]] = []
        b_mats: list[int] = []
        used_lod22 = False

        for co in city_objs.values():
            if co.get("type") not in ("BuildingPart", "Building"):
                continue
            geoms = co.get("geometry") or []
            if not geoms:
                continue
            lod22_geoms = [g for g in geoms if str(g.get("lod")) == "2.2"]
            chosen_geoms = lod22_geoms or [g for g in geoms if str(g.get("lod")) == "1.2"]
            if lod22_geoms:
                used_lod22 = True
            for g in chosen_geoms:
                faces, sem_idx, surfaces = _collect_solids(g)
                for face, sidx in zip(faces, sem_idx):
                    stype = ""
                    if sidx is not None and 0 <= sidx < len(surfaces):
                        stype = str((surfaces[sidx] or {}).get("type") or "")
                    if stype == "GroundSurface":
                        continue
                    ftri, normal = triangulate_cityjson_face(face, verts_offset, stats=tri_stats)
                    if not ftri:
                        continue
                    if stype == "RoofSurface" and abs(float(normal[2])) >= 0.25:
                        mat = MAT_ROOF_FLAT if abs(float(normal[2])) >= 0.985 else MAT_ROOF_SLANTED
                        roof_tri_count += len(ftri)
                    else:
                        mat = wall_mat
                        wall_tri_count += len(ftri)
                    for i0, i1, i2 in ftri:
                        b_tris.append((i0 + vert_offset, i1 + vert_offset, i2 + vert_offset))
                        b_mats.append(mat)

        if b_tris:
            if used_lod22:
                buildings_lod22 += 1
            else:
                buildings_fallback_lod12 += 1
            if bid:
                covered_building_ids.append(bid)
            vertex_chunks.append(verts_offset)
            tri_chunks.append(np.asarray(b_tris, dtype=np.uint32))
            mat_chunks.append(np.asarray(b_mats, dtype=np.uint8))
            vert_offset += len(verts_offset)
        elif bid:
            uncovered_building_ids.append(bid)

    if not tri_chunks:
        raise ValueError(f"No triangulated LoD2.2/LoD1.2 faces generated from {cityjson_dir}")

    all_verts = np.vstack(vertex_chunks)
    all_tris = np.vstack(tri_chunks)
    all_mats = np.concatenate(mat_chunks)

    blob = encode_ovl2_bytes(all_verts, all_tris, all_mats, origin_lon, origin_lat, compress=True)
    mesh_sha256 = hashlib.sha256(blob).hexdigest()
    out_mesh.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out_mesh.with_suffix(out_mesh.suffix + ".tmp")
    tmp_out.write_bytes(blob)

    meta_path = out_mesh.with_suffix(".meta.json")
    meta_payload = {
        "schema_version": "1.0.0",
        "mesh_file": out_mesh.name,
        "mesh_sha256": mesh_sha256,
        "origin_wgs84": [round(origin_lon, 6), round(origin_lat, 6)],
        "vertices": int(len(all_verts)),
        "triangles": int(len(all_tris)),
        "buildings_total": len(parsed_buildings),
        "buildings_lod22": buildings_lod22,
        "buildings_fallback_lod12": buildings_fallback_lod12,
        "buildings_uncovered": len(uncovered_building_ids),
        "covered_building_ids": sorted(covered_building_ids),
        "uncovered_building_ids": sorted(uncovered_building_ids),
    }
    tmp_meta = meta_path.with_suffix(".json.tmp")
    tmp_meta.write_text(json.dumps(meta_payload, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp_out, out_mesh)
    os.replace(tmp_meta, meta_path)

    return {
        "cityjson_dir": str(cityjson_dir),
        "out_mesh": str(out_mesh),
        "out_meta": str(meta_path),
        "mesh_bytes": len(blob),
        "mesh_sha256": mesh_sha256,
        "origin_wgs84": [round(origin_lon, 6), round(origin_lat, 6)],
        "buildings_total": len(parsed_buildings),
        "buildings_lod22": buildings_lod22,
        "buildings_fallback_lod12": buildings_fallback_lod12,
        "buildings_uncovered": len(uncovered_building_ids),
        "vertices": int(len(all_verts)),
        "triangles": int(len(all_tris)),
        "roof_triangles": roof_tri_count,
        "wall_triangles": wall_tri_count,
        "repaired_faces": tri_stats["repaired_faces"],
        "dropped_repair_tris": tri_stats["dropped_repair_tris"],
        "roof_types": dict(roof_types),
        "rmse_lod12_median_m": round(float(np.median(rmse_lod12)), 3) if rmse_lod12 else None,
        "rmse_lod22_median_m": round(float(np.median(rmse_lod22)), 3) if rmse_lod22 else None,
        "rmse_lod22_p90_m": round(float(np.percentile(rmse_lod22, 90)), 3) if rmse_lod22 else None,
    }


def run_roofer(
    buildings_parquet: Path,
    lidar_dir: Path,
    cityjson_dir: Path,
    roofer_bin: Path,
    jobs: int = 0,
) -> Path:
    """Export buildings.parquet to temp EPSG:3346 GeoJSON, invoke roofer in an isolated staging dir,
    and publish only the new generation under cityjson_dir without deleting prior outputs.
    """
    if not roofer_bin.is_file():
        raise FileNotFoundError(f"roofer binary not found: {roofer_bin}")
    if not buildings_parquet.is_file():
        raise FileNotFoundError(f"buildings parquet not found: {buildings_parquet}")
    laz_files = list(lidar_dir.glob("*.laz")) + list(lidar_dir.glob("*.las"))
    if not laz_files:
        raise FileNotFoundError(f"No .laz/.las files found in {lidar_dir}")

    con = duckdb.connect()
    rows = con.execute(
        "SELECT building_id, rc_use_title, geometry FROM read_parquet(?)",
        [str(buildings_parquet)],
    ).fetchall()
    feats = [
        {
            "type": "Feature",
            "properties": {"building_id": str(bid), "rc_use_title": str(use_t or "Unmapped")},
            "geometry": mapping(from_wkb(bytes(wkb))),
        }
        for bid, use_t, wkb in rows
        if wkb is not None
    ]

    with tempfile.TemporaryDirectory(prefix="ov3d_roofer_") as tmp:
        tmp_path = Path(tmp)
        gj_path = tmp_path / "buildings_3346.geojson"
        stage_dir = tmp_path / "cityjson_stage"
        stage_dir.mkdir(parents=True, exist_ok=True)
        gj_path.write_text(
            json.dumps(
                {
                    "type": "FeatureCollection",
                    "crs": {"type": "name", "properties": {"name": "urn:ogc:def:crs:EPSG::3346"}},
                    "features": feats,
                }
            ),
            encoding="utf-8",
        )
        env = dict(os.environ)
        share_dir = roofer_bin.resolve().parent.parent / "share"
        if (share_dir / "proj").is_dir():
            env.setdefault("PROJ_DATA", str(share_dir / "proj"))
        if (share_dir / "gdal").is_dir():
            env.setdefault("GDAL_DATA", str(share_dir / "gdal"))

        cmd = [
            str(roofer_bin),
            "--lod12",
            "--lod22",
            "--id-attribute",
            "building_id",
            "--srs",
            "EPSG:3346",
        ]
        if jobs > 0:
            cmd.extend(["-j", str(jobs)])
        cmd.extend([str(lidar_dir), str(gj_path), str(stage_dir)])
        subprocess.run(cmd, env=env, check=True)

        produced = list(stage_dir.rglob("*.city.jsonl"))
        if not produced:
            raise RuntimeError(f"roofer completed without emitting any *.city.jsonl files in {stage_dir}")

        cityjson_dir.mkdir(parents=True, exist_ok=True)
        gen_dir = cityjson_dir / f"gen_{uuid.uuid4().hex[:12]}"
        shutil.move(str(stage_dir), str(gen_dir))
        return gen_dir


def main() -> int:
    ap = argparse.ArgumentParser(description="Build CityJSON 2.0 LoD2.2 buildings via roofer and pack OVL2 mesh.")
    ap.add_argument("--parquet-dir", type=Path, default=ROOT / "data" / "parquet")
    ap.add_argument("--lidar-dir", type=Path, default=ROOT / "data" / "raw" / "lidar")
    ap.add_argument("--cityjson-dir", type=Path, default=ROOT / "data" / "build" / "lod2" / "cityjson")
    ap.add_argument("--out-mesh", type=Path, default=ROOT / "data" / "derived" / "vilnius_lod2_2025.ovl2")
    ap.add_argument("--roofer-bin", type=Path, default=None, help="Path to roofer binary (or ROOFER_BIN / PATH).")
    ap.add_argument("--jobs", type=int, default=0, help="Worker thread count for roofer (0 = roofer default).")
    ap.add_argument("--pack-only", action="store_true", help="Skip roofer run and pack existing --cityjson-dir.")
    args = ap.parse_args()

    buildings_pq = args.parquet_dir / "buildings.parquet"
    pack_dir = args.cityjson_dir
    if not args.pack_only:
        rbin = args.roofer_bin or (Path(os.environ["ROOFER_BIN"]) if "ROOFER_BIN" in os.environ else None)
        if rbin is None:
            found = shutil.which("roofer")
            if not found:
                raise FileNotFoundError("roofer binary not found. Pass --roofer-bin or install from github.com/3DBAG/roofer.")
            rbin = Path(found)
        pack_dir = run_roofer(buildings_pq, args.lidar_dir, args.cityjson_dir, rbin, jobs=args.jobs)

    use_map: dict[str, str] = {}
    if buildings_pq.exists():
        con = duckdb.connect()
        for bid, use_t in con.execute("SELECT building_id, rc_use_title FROM read_parquet(?)", [str(buildings_pq)]).fetchall():
            if use_t:
                use_map[str(bid)] = str(use_t)

    summary = pack_cityjson_dir_to_ovl2(pack_dir, args.out_mesh, use_map=use_map)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
