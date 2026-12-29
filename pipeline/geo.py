"""Coordinate transforms (with fail-closed geoid handling), release-scoped edge keys, and GeoParquet 1.1 writer."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Iterable

import pyarrow as pa
import pyarrow.parquet as pq
import pyproj
from pyproj import CRS, Transformer
from shapely import to_wkb
from shapely.geometry import LineString, MultiPolygon, Polygon
from shapely.geometry.base import BaseGeometry

_TF_3346_TO_4326 = Transformer.from_crs("EPSG:3346", "EPSG:4326", always_xy=True)
_TF_4326_TO_3346 = Transformer.from_crs("EPSG:4326", "EPSG:3346", always_xy=True)
_TF_4979_TO_4978 = Transformer.from_crs("EPSG:4979", "EPSG:4978", always_xy=True)

_VERTICAL_TRANSFORMER_CACHE: tuple[Transformer, str] | None = None


def _get_vertical_transformer() -> tuple[Transformer, str]:
    """Resolve LAS07 orthometric -> WGS84 ellipsoidal height transformer with fail-closed geoid check.

    Prefers compound EPSG:3346+9666 (LKS-94 + LAS07 using authoritative Lithuanian LIT20G grid if installed).
    Falls back to EPSG:3346+3855 (EGM2008 grid via PROJ cache/network) labeled explicitly as diagnostic
    (`LAS07_approx_EGM2008_diagnostic`) since EGM2008 is an approximation of LAS07/LIT20G until quantified
    against official NŽT vertical control benchmarks. Fails closed if PROJ silently returns a 0 m ballpark offset.
    """
    global _VERTICAL_TRANSFORMER_CACHE
    if _VERTICAL_TRANSFORMER_CACHE is not None:
        return _VERTICAL_TRANSFORMER_CACHE

    pyproj.network.set_network_enabled(True)
    probe_e, probe_n, probe_h = 582305.0, 6062936.0, 118.0  # Konstitucijos pr., Vilnius

    for compound_crs, datum_label in [
        ("EPSG:3346+9666", "LAS07_LIT20G_to_WGS84_ellipsoidal"),
        ("EPSG:3346+3855", "LAS07_approx_EGM2008_diagnostic"),
    ]:
        try:
            tf_4979 = Transformer.from_crs(compound_crs, "EPSG:4979", always_xy=True)
            _, _, h_ellip = tf_4979.transform(probe_e, probe_n, probe_h)
            undulation = float(h_ellip) - probe_h
            if math.isfinite(undulation) and 15.0 <= undulation <= 35.0:
                _VERTICAL_TRANSFORMER_CACHE = (tf_4979, datum_label)
                return _VERTICAL_TRANSFORMER_CACHE
        except Exception:
            continue

    raise RuntimeError(
        "Failed to resolve a non-ballpark geoid grid for LAS07 -> WGS84 ellipsoidal conversion in Vilnius. "
        "Install the Lithuanian LIT20G PROJ grid or ensure EGM2008 (us_nga_egm08_25.tif) is cached/accessible."
    )


def lks94_to_wgs84(easting: float, northing: float) -> tuple[float, float]:
    """Convert EPSG:3346 (E, N) meters to WGS84 (lon, lat) degrees."""
    lon, lat = _TF_3346_TO_4326.transform(easting, northing)
    return float(lon), float(lat)


def wgs84_to_lks94(lon: float, lat: float) -> tuple[float, float]:
    """Convert WGS84 (lon, lat) degrees to EPSG:3346 (E, N) meters."""
    e, n = _TF_4326_TO_3346.transform(lon, lat)
    return float(e), float(n)


def lks94_las07_to_wgs84_ellipsoidal(
    easting: float, northing: float, z_las07_m: float
) -> tuple[float, float, float, str]:
    """Convert EPSG:3346 + LAS07 height (m) to validated WGS84 (lon, lat, h_ellipsoidal_m, datum_label)."""
    tf_4979, datum_label = _get_vertical_transformer()
    lon, lat, h_ellip = tf_4979.transform(easting, northing, z_las07_m)
    out = (float(lon), float(lat), float(h_ellip))
    if not all(math.isfinite(v) for v in out):
        raise ValueError(f"Non-finite result converting ({easting}, {northing}, {z_las07_m}) to EPSG:4979.")
    return out[0], out[1], out[2], datum_label


def wgs84_ellipsoidal_to_ecef(lon: float, lat: float, h_ellip_m: float) -> tuple[float, float, float]:
    """Convert WGS84 (lon, lat, h_ellipsoidal_m) to EPSG:4978 ECEF (X, Y, Z)."""
    x, y, z = _TF_4979_TO_4978.transform(lon, lat, h_ellip_m)
    out = (float(x), float(y), float(z))
    if not all(math.isfinite(v) for v in out):
        raise ValueError(f"Non-finite ECEF result for ({lon}, {lat}, {h_ellip_m}).")
    return out


def lks94_to_ecef(easting: float, northing: float, z_las07_m: float) -> tuple[float, float, float, str]:
    """Convert EPSG:3346 + LAS07 height (m) to EPSG:4978 ECEF by chaining through validated EPSG:4979."""
    lon, lat, h_ellip, datum_label = lks94_las07_to_wgs84_ellipsoidal(easting, northing, z_las07_m)
    x, y, z = wgs84_ellipsoidal_to_ecef(lon, lat, h_ellip)
    return x, y, z, datum_label


def deterministic_wall_id(
    building_id: str,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    quantize_m: float = 0.1,
) -> str:
    """Compute a release-scoped wall edge key from quantized EPSG:3346 endpoints.

    Note: Quantization to 0.1 m canonicalizes endpoint direction within a release,
    but values crossing a 0.05 m bin boundary or GRPK vertex edits produce a new hash.
    Cross-release persistence requires geometric edge matching and a migration map.
    """
    p1 = (round(x1 / quantize_m) * quantize_m, round(y1 / quantize_m) * quantize_m)
    p2 = (round(x2 / quantize_m) * quantize_m, round(y2 / quantize_m) * quantize_m)
    a, b = (p1, p2) if p1 <= p2 else (p2, p1)
    payload = f"{a[0]:.1f},{a[1]:.1f}|{b[0]:.1f},{b[1]:.1f}".encode("ascii")
    digest = hashlib.sha1(payload).hexdigest()[:8]
    return f"{building_id}:e{digest}"


def extract_exterior_walls(
    building_id: str,
    geom: BaseGeometry,
    min_edge_length_m: float = 1.5,
) -> list[dict]:
    """Extract exterior and courtyard wall segments in EPSG:3346 with outward normals."""
    polys: list[Polygon] = []
    if isinstance(geom, Polygon):
        polys = [geom]
    elif isinstance(geom, MultiPolygon):
        polys = list(geom.geoms)
    else:
        return []

    walls: list[dict] = []
    seen_ids: set[str] = set()
    for poly in polys:
        rings: list[tuple[list[tuple[float, float]], bool]] = []
        ext_coords = list(poly.exterior.coords)
        if not poly.exterior.is_ccw:
            ext_coords = ext_coords[::-1]
        rings.append((ext_coords, False))
        for interior in poly.interiors:
            icoords = list(interior.coords)
            if interior.is_ccw:
                icoords = icoords[::-1]
            rings.append((icoords, True))

        for coords, is_courtyard in rings:
            for (x1, y1), (x2, y2) in zip(coords[:-1], coords[1:]):
                dx, dy = x2 - x1, y2 - y1
                length = math.hypot(dx, dy)
                if length < min_edge_length_m:
                    continue
                wall_id = deterministic_wall_id(building_id, x1, y1, x2, y2)
                if wall_id in seen_ids:
                    continue
                seen_ids.add(wall_id)
                nx, ny = dy / length, -dx / length
                azimuth_deg = (math.degrees(math.atan2(nx, ny)) + 360.0) % 360.0
                mx, my = (x1 + x2) / 2.0, (y1 + y2) / 2.0
                mid_lon, mid_lat = lks94_to_wgs84(mx, my)
                walls.append(
                    {
                        "wall_id": wall_id,
                        "building_id": building_id,
                        "is_courtyard": is_courtyard,
                        "length_m": round(length, 2),
                        "normal_e": round(nx, 4),
                        "normal_n": round(ny, 4),
                        "azimuth_deg": round(azimuth_deg, 1),
                        "mid_e": round(mx, 2),
                        "mid_n": round(my, 2),
                        "mid_lon": round(mid_lon, 6),
                        "mid_lat": round(mid_lat, 6),
                        "geometry": LineString([(x1, y1), (x2, y2)]),
                    }
                )
    return walls


def write_geoparquet(
    rows: list[dict],
    out_path: Path,
    crs_epsg: str,
    geometry_col: str = "geometry",
    schema_fields: list[pa.Field] | None = None,
) -> dict:
    """Write rows with Shapely geometries to standards-compliant GeoParquet 1.1.0."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    geoms: list[BaseGeometry] = [r[geometry_col] for r in rows]
    geom_types = sorted({g.geom_type for g in geoms if g is not None and not g.is_empty})

    xmin = ymin = float("inf")
    xmax = ymax = float("-inf")
    wkb_values: list[bytes | None] = []
    for g in geoms:
        if g is None or g.is_empty:
            wkb_values.append(None)
            continue
        bx0, by0, bx1, by1 = g.bounds
        xmin = min(xmin, bx0)
        ymin = min(ymin, by0)
        xmax = max(xmax, bx1)
        ymax = max(ymax, by1)
        wkb_values.append(to_wkb(g, include_srid=False))

    bbox = [xmin, ymin, xmax, ymax] if math.isfinite(xmin) else None

    columns: dict[str, list] = {}
    if rows:
        keys = [k for k in rows[0].keys() if k != geometry_col]
        for k in keys:
            columns[k] = [r.get(k) for r in rows]
        columns[geometry_col] = wkb_values
    elif schema_fields:
        for f in schema_fields:
            columns[f.name] = []
    else:
        columns[geometry_col] = []

    if schema_fields is not None:
        table = pa.table(columns, schema=pa.schema(schema_fields))
    else:
        table = pa.table(columns)

    geo_meta = {
        "version": "1.1.0",
        "primary_column": geometry_col,
        "columns": {
            geometry_col: {
                "encoding": "WKB",
                "geometry_types": geom_types,
                "crs": CRS.from_user_input(crs_epsg).to_json_dict(),
                **({"bbox": bbox} if bbox is not None else {}),
            }
        },
    }
    existing_meta = dict(table.schema.metadata or {})
    existing_meta[b"geo"] = json.dumps(geo_meta, separators=(",", ":")).encode("utf-8")
    table = table.replace_schema_metadata(existing_meta)

    pq.write_table(table, out_path, compression="zstd")
    raw = out_path.read_bytes()
    return {
        "path": str(out_path),
        "size_bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "feature_count": len(rows),
        "bbox": bbox,
    }


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_iterable(val: Iterable | None) -> list:
    return list(val) if val is not None else []
