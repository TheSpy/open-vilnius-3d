#!/usr/bin/env python3
"""Export live GeoParquet layers (EPSG:3346/4326) to compact WGS84 GeoJSON for viewer/.

Reads data/parquet/{buildings,transit_stops,panoramax_images}.parquet plus
config/pilot_tile.json and examples/sample_{proposal,scan}.json, writing
viewer/data/*.geojson (gitignored).

Note: Building heights in viewer output are clearly marked `height_source: "estimated_from_rc_use"`
until Lidar_DR_LT LAZ sheets are processed.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path

import duckdb
import numpy as np
from pyproj import Transformer
from shapely import from_wkb, transform as shapely_transform
from shapely.geometry import mapping

from pipeline.validate_schemas import strict_json_loads, validate_json_file

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_HEIGHTS_CSV = ROOT / "data" / "derived" / "lidar_heights_2025.csv"
LIDAR_DERIVED_ATTRIBUTION = {
    "dataset": "Derived per-building LAS07 heights from Lidar_DR_LT (2025, sheet 76/32)",
    "provider": "VšĮ Statybos sektoriaus vystymo agentūra (SSVA) / geoportal.lt",
    "license": "CC-BY-4.0",
    "version_date": "2025",
}

# Coarse fallback extrusion heights (m) for 3D visual exploration BEFORE Lidar_DR_LT is ingested
USE_EST_HEIGHT_M = {
    "Administrative": 18.0,
    "Hotels": 16.0,
    "Multi-apartment": 15.0,
    "Culture": 14.0,
    "Science": 13.0,
    "Trade": 12.0,
    "Medical treatment": 12.0,
    "Religious": 16.0,
    "Services": 10.0,
    "Catering": 8.0,
    "Single-family": 7.0,
    "Two-family": 7.5,
    "Garages": 3.5,
    "Other auxiliary": 4.0,
}


def est_height(use_title: str | None, area_m2: float) -> float:
    if use_title and use_title in USE_EST_HEIGHT_M:
        return USE_EST_HEIGHT_M[use_title]
    if area_m2 > 2000:
        return 16.0
    if area_m2 > 500:
        return 11.0
    if area_m2 > 120:
        return 7.5
    return 4.5


EXPECTED_HEIGHTS_CSV_COLUMNS = [
    "building_id",
    "z_ground_las07_m",
    "z_roof_p90_las07_m",
    "height_m",
    "lidar_point_count",
]


def load_derived_heights_csv(csv_path: Path) -> dict[str, tuple[float, float, float, int]]:
    """Load and strictly validate a compact CC-BY-4.0 per-building LiDAR heights CSV.

    Enforces exact 5-column schema (no missing/extra/duplicate headers or surplus row fields),
    non-empty dataset, unique non-empty building_ids without URLs, finite elevations,
    height_m >= 1.8, lidar_point_count >= 1, and |((z_roof - z_ground) - height_m)| <= 0.02 m.
    """
    lookup: dict[str, tuple[float, float, float, int]] = {}
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        try:
            header = next(reader)
        except StopIteration as exc:
            raise ValueError(f"{csv_path}: empty CSV file") from exc
        if header != EXPECTED_HEIGHTS_CSV_COLUMNS:
            raise ValueError(
                f"{csv_path}: header mismatch: expected exact columns {EXPECTED_HEIGHTS_CSV_COLUMNS}, got {header}"
            )
        for lineno, row in enumerate(reader, 2):
            if len(row) != 5:
                raise ValueError(f"{csv_path}:{lineno}: expected 5 fields, got {len(row)}")
            bid = row[0].strip()
            if not bid:
                raise ValueError(f"{csv_path}:{lineno}: empty building_id")
            if "://" in bid:
                raise ValueError(f"{csv_path}:{lineno}: unexpected URL in building_id")
            if bid in lookup:
                raise ValueError(f"{csv_path}:{lineno}: duplicate building_id {bid!r}")
            zg = float(row[1])
            zr = float(row[2])
            h = float(row[3])
            cnt = int(row[4])
            if not (math.isfinite(zg) and math.isfinite(zr) and math.isfinite(h)):
                raise ValueError(f"{csv_path}:{lineno}: non-finite elevation value")
            if h < 1.8 or cnt < 1:
                raise ValueError(f"{csv_path}:{lineno}: invalid height_m={h} or lidar_point_count={cnt}")
            if abs((zr - zg) - h) > 0.02:
                raise ValueError(
                    f"{csv_path}:{lineno}: inconsistent height_m={h} vs roof-ground={zr - zg:.2f} for {bid!r}"
                )
            lookup[bid] = (round(zg, 2), round(zr, 2), round(h, 2), cnt)
    if not lookup:
        raise ValueError(f"{csv_path}: header-only CSV with 0 data rows")
    return lookup


def export_all(
    parquet_dir: Path,
    out_dir: Path,
    config_path: Path,
    heights_csv: Path | None = None,
    manifest_in: Path | None = None,
    min_lidar_coverage: float = 0.0,
) -> dict[str, int]:
    if not (0.0 <= min_lidar_coverage <= 1.0):
        raise ValueError(f"min_lidar_coverage must be in [0.0, 1.0], got {min_lidar_coverage}")
    manifest_data: dict | None = None
    if manifest_in is not None:
        if not manifest_in.is_file():
            raise FileNotFoundError(f"Explicitly requested --manifest-in does not exist: {manifest_in}")
        manifest_data = strict_json_loads(manifest_in.read_text(encoding="utf-8"))

    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    derived_heights = load_derived_heights_csv(heights_csv) if heights_csv is not None else {}
    tf_obj = Transformer.from_crs("EPSG:3346", "EPSG:4326", always_xy=True)

    def _to_wgs84(coords: np.ndarray) -> np.ndarray:
        lon, lat = tf_obj.transform(coords[:, 0], coords[:, 1])
        return np.column_stack([lon, lat])

    con = duckdb.connect()

    # 1. Buildings (reprojected EPSG:3346 -> WGS84; uses real Lidar_DR_LT heights from parquet or derived CSV)
    b_path = str(parquet_dir / "buildings.parquet")
    b_cols = {r[0] for r in con.execute("DESCRIBE SELECT * FROM read_parquet(?)", [b_path]).fetchall()}
    has_lidar_cols = {"height_m", "z_ground_las07_m", "z_roof_p90_las07_m", "height_source"}.issubset(b_cols)
    if has_lidar_cols:
        lidar_pts_expr = "lidar_point_count" if "lidar_point_count" in b_cols else "0"
        b_rows = con.execute(
            f"""
            SELECT building_id, rc_use_title, footprint_area_m2, wall_count,
                   number_of_dwellings, grpk_version,
                   height_m, z_ground_las07_m, z_roof_p90_las07_m, {lidar_pts_expr}, height_source,
                   geometry
            FROM read_parquet(?)
            """,
            [b_path],
        ).fetchall()
    else:
        b_rows = [
            (*row[:6], None, None, None, 0, None, row[6])
            for row in con.execute(
                """
                SELECT building_id, rc_use_title, footprint_area_m2, wall_count,
                       number_of_dwellings, grpk_version, geometry
                FROM read_parquet(?)
                """,
                [b_path],
            ).fetchall()
        ]

    has_any_lidar_source = has_lidar_cols or bool(derived_heights)
    b_feats = []
    lidar_matched = 0
    csv_matched = 0
    for (
        bid,
        use_title,
        area_m2,
        wall_cnt,
        dwellings,
        ver,
        lidar_h,
        z_ground,
        z_roof_p90,
        lidar_pts,
        h_src,
        wkb,
    ) in b_rows:
        if wkb is None:
            continue
        geom_wgs = shapely_transform(from_wkb(bytes(wkb)), _to_wgs84)
        area = float(area_m2 or 0.0)
        use_lidar = h_src == "lidar_dr_lt" and lidar_h is not None
        # Only apply derived CSV when buildings.parquet lacks LiDAR columns so freshly enriched
        # local runs never resurrect stale 2025 heights for buildings rejected by a newer scan.
        if not has_lidar_cols and bid in derived_heights:
            z_ground, z_roof_p90, lidar_h, lidar_pts = derived_heights[bid]
            use_lidar = True
            csv_matched += 1
        if use_lidar:
            lidar_matched += 1
        render_h = round(float(lidar_h), 2) if use_lidar else est_height(use_title, area)
        props = {
            "building_id": bid,
            "rc_use_title": use_title or "Unmapped",
            "footprint_area_m2": round(area, 1),
            "wall_count": int(wall_cnt or 0),
            "number_of_dwellings": dwellings,
            "grpk_version": ver,
            "est_height_m": render_h,
            "height_m": round(float(lidar_h), 2) if use_lidar else None,
            "z_ground_las07_m": round(float(z_ground), 2) if z_ground is not None else None,
            "z_roof_p90_las07_m": round(float(z_roof_p90), 2) if z_roof_p90 is not None else None,
            "lidar_point_count": int(lidar_pts or 0),
            "height_source": (
                "lidar_dr_lt"
                if use_lidar
                else ("estimated_from_rc_use" if has_any_lidar_source else "estimated_from_rc_use_pending_lidar")
            ),
        }
        b_feats.append(
            {
                "type": "Feature",
                "properties": props,
                "geometry": mapping(geom_wgs),
            }
        )

    if min_lidar_coverage > 0.0:
        coverage = (lidar_matched / len(b_feats)) if b_feats else 0.0
        if coverage < min_lidar_coverage:
            raise ValueError(
                f"LiDAR height coverage gate failed: {lidar_matched}/{len(b_feats)} ({coverage:.1%}) "
                f"< required {min_lidar_coverage:.1%}."
            )

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "buildings.geojson").write_text(
        json.dumps({"type": "FeatureCollection", "features": b_feats}, separators=(",", ":")),
        encoding="utf-8",
    )

    # 2. GTFS transit stops
    s_rows = con.execute(
        """
        SELECT stop_id, stop_name, route_count, routes_csv, scheduled_stop_events, lon, lat
        FROM read_parquet(?)
        """,
        [str(parquet_dir / "transit_stops.parquet")],
    ).fetchall()
    s_feats = [
        {
            "type": "Feature",
            "properties": {
                "stop_id": sid,
                "stop_name": name,
                "route_count": int(rcnt),
                "routes_csv": rcsv,
                "scheduled_stop_events": int(evts),
            },
            "geometry": {"type": "Point", "coordinates": [float(lon), float(lat)]},
        }
        for sid, name, rcnt, rcsv, evts, lon, lat in s_rows
    ]
    (out_dir / "transit_stops.geojson").write_text(
        json.dumps({"type": "FeatureCollection", "features": s_feats}, separators=(",", ":")),
        encoding="utf-8",
    )

    # 3. Panoramax street imagery points
    p_rows = con.execute(
        """
        SELECT image_id, captured_at, azimuth_deg, producer, license, camera_model, asset_hd_url, lon, lat
        FROM read_parquet(?)
        """,
        [str(parquet_dir / "panoramax_images.parquet")],
    ).fetchall()
    p_feats = [
        {
            "type": "Feature",
            "properties": {
                "image_id": iid,
                "captured_at": (cap or "")[:10],
                "azimuth_deg": az,
                "producer": prod or "unknown",
                "license": lic or "CC-BY-SA-4.0",
                "camera_model": cam or "",
                "asset_hd_url": hd or "",
            },
            "geometry": {"type": "Point", "coordinates": [float(lon), float(lat)]},
        }
        for iid, cap, az, prod, lic, cam, hd, lon, lat in p_rows
    ]
    (out_dir / "panoramax.geojson").write_text(
        json.dumps({"type": "FeatureCollection", "features": p_feats}, separators=(",", ":")),
        encoding="utf-8",
    )

    # 4. Pilot tile bbox + Sample Proposal + Sample Scan footprint
    w, s, e, n = cfg["bbox_wgs84"]
    sample_prop = json.loads((ROOT / "examples" / "sample_proposal.json").read_text(encoding="utf-8"))
    sample_scan = json.loads((ROOT / "examples" / "sample_scan.json").read_text(encoding="utf-8"))

    overlays = {
        "pilot_tile": {
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "properties": {"tile_id": cfg["tile_id"], "name": cfg["name"], "area_km2": cfg["area_km2"]},
                    "geometry": {"type": "Polygon", "coordinates": [[[w, s], [e, s], [e, n], [w, n], [w, s]]]},
                }
            ],
        },
        "proposal": {
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "properties": {
                        "kind": "clip_volume",
                        "slug": sample_prop["slug"],
                        "title": sample_prop["title"],
                        "summary": sample_prop["summary"],
                        "z_min_m": sample_prop["clip_volume_wgs84"]["z_min_m"],
                        "z_max_m": sample_prop["clip_volume_wgs84"]["z_max_m"],
                        "height_m": 11.0,
                    },
                    "geometry": {
                        "type": "Polygon",
                        "coordinates": [sample_prop["clip_volume_wgs84"]["polygon_wgs84"]],
                    },
                },
                {
                    "type": "Feature",
                    "properties": {
                        "kind": "corridor",
                        "slug": sample_prop["slug"],
                        "title": "Proposed Tram/Metro Alignment (Sample PR Overlay)",
                    },
                    "geometry": {
                        "type": "LineString",
                        "coordinates": [
                            [25.2768, 54.6961],
                            [25.2799, 54.6933],
                            [25.2802, 54.69235],
                            [25.2805, 54.6908],
                            [25.2801, 54.6878],
                            [25.2845, 54.6858],
                        ],
                    },
                },
            ],
        },
        "sample_scan": {
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "properties": {
                        "scan_id": sample_scan["scan_id"],
                        "capture_method": sample_scan["capture_method"],
                        "icp_rmse_m": sample_scan["alignment"]["icp_rmse_m"],
                        "status": "example_placeholder",
                    },
                    "geometry": {"type": "Polygon", "coordinates": [sample_scan["clip_polygon_wgs84"]]},
                }
            ],
        },
        "config": cfg,
    }
    (out_dir / "overlays.json").write_text(json.dumps(overlays, separators=(",", ":")), encoding="utf-8")

    # 5. Optional viewer provenance manifest (semantically deduplicated CC-BY-4.0 Lidar_DR_LT attribution)
    if manifest_data is not None:
        if csv_matched > 0:
            attrs = manifest_data.setdefault("attributions", [])
            has_exact_derived = any(
                a.get("dataset") == LIDAR_DERIVED_ATTRIBUTION["dataset"]
                and a.get("provider") == LIDAR_DERIVED_ATTRIBUTION["provider"]
                and a.get("license") == LIDAR_DERIVED_ATTRIBUTION["license"]
                and a.get("version_date") == LIDAR_DERIVED_ATTRIBUTION["version_date"]
                for a in attrs
            )
            if not has_exact_derived:
                attrs.append(dict(LIDAR_DERIVED_ATTRIBUTION))
        out_manifest = out_dir / "manifest.json"
        tmp_manifest = out_manifest.with_suffix(".json.tmp")
        tmp_manifest.write_text(json.dumps(manifest_data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        errs = validate_json_file(tmp_manifest, "manifest.schema.json")
        if errs:
            tmp_manifest.unlink(missing_ok=True)
            raise ValueError("Exported viewer manifest failed schema validation: " + "; ".join(errs))
        os.replace(tmp_manifest, out_manifest)

    return {
        "buildings": len(b_feats),
        "buildings_lidar_height": lidar_matched,
        "buildings_lidar_from_csv": csv_matched,
        "transit_stops": len(s_feats),
        "panoramax": len(p_feats),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Export GeoParquet pilot layers to static viewer GeoJSON.")
    ap.add_argument("--parquet-dir", type=Path, default=ROOT / "data" / "parquet")
    ap.add_argument("--out", type=Path, default=ROOT / "viewer" / "data")
    ap.add_argument("--config", type=Path, default=ROOT / "config" / "pilot_tile.json")
    ap.add_argument(
        "--heights-csv",
        type=Path,
        default=DEFAULT_HEIGHTS_CSV if DEFAULT_HEIGHTS_CSV.exists() else None,
        help="Optional derived CC-BY-4.0 per-building LiDAR heights CSV (applied only when buildings.parquet lacks LiDAR columns).",
    )
    ap.add_argument(
        "--no-heights-csv",
        action="store_true",
        help="Disable automatic fallback to data/derived/lidar_heights_2025.csv.",
    )
    ap.add_argument(
        "--manifest-in",
        type=Path,
        default=None,
        help="Optional release manifest.json to copy into --out/manifest.json with Lidar_DR_LT CC-BY-4.0 attribution (fails if missing).",
    )
    ap.add_argument(
        "--min-lidar-coverage",
        type=float,
        default=0.0,
        help="Optional minimum fraction (0.0..1.0) of buildings required to have real lidar_dr_lt heights (e.g. 0.80 in Pages CI).",
    )
    args = ap.parse_args()
    hcsv = None if args.no_heights_csv else args.heights_csv
    counts = export_all(
        args.parquet_dir,
        args.out,
        args.config,
        heights_csv=hcsv,
        manifest_in=args.manifest_in,
        min_lidar_coverage=args.min_lidar_coverage,
    )
    print(f"Exported viewer data -> {args.out}: {counts}")


if __name__ == "__main__":
    main()
