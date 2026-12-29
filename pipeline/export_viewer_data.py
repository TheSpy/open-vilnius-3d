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
import json
from pathlib import Path

import duckdb
from pyproj import Transformer
from shapely import from_wkb
from shapely.geometry import mapping
from shapely.ops import transform

ROOT = Path(__file__).resolve().parent.parent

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


def export_all(parquet_dir: Path, out_dir: Path, config_path: Path) -> dict[str, int]:
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    tf = Transformer.from_crs("EPSG:3346", "EPSG:4326", always_xy=True).transform
    con = duckdb.connect()

    # 1. Buildings (reprojected EPSG:3346 -> WGS84)
    b_rows = con.execute(
        """
        SELECT building_id, rc_use_title, footprint_area_m2, wall_count,
               number_of_dwellings, grpk_version, geometry
        FROM read_parquet(?)
        """,
        [str(parquet_dir / "buildings.parquet")],
    ).fetchall()
    b_feats = []
    for bid, use_title, area_m2, wall_cnt, dwellings, ver, wkb in b_rows:
        if wkb is None:
            continue
        geom_wgs = transform(tf, from_wkb(bytes(wkb)))
        area = float(area_m2 or 0.0)
        b_feats.append(
            {
                "type": "Feature",
                "properties": {
                    "building_id": bid,
                    "rc_use_title": use_title or "Unmapped",
                    "footprint_area_m2": round(area, 1),
                    "wall_count": int(wall_cnt or 0),
                    "number_of_dwellings": dwellings,
                    "grpk_version": ver,
                    "est_height_m": est_height(use_title, area),
                    "height_source": "estimated_from_rc_use_pending_lidar",
                },
                "geometry": mapping(geom_wgs),
            }
        )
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

    return {"buildings": len(b_feats), "transit_stops": len(s_feats), "panoramax": len(p_feats)}


def main() -> None:
    ap = argparse.ArgumentParser(description="Export GeoParquet pilot layers to static viewer GeoJSON.")
    ap.add_argument("--parquet-dir", type=Path, default=ROOT / "data" / "parquet")
    ap.add_argument("--out", type=Path, default=ROOT / "viewer" / "data")
    ap.add_argument("--config", type=Path, default=ROOT / "config" / "pilot_tile.json")
    args = ap.parse_args()
    counts = export_all(args.parquet_dir, args.out, args.config)
    print(f"Exported viewer data -> {args.out}: {counts}")


if __name__ == "__main__":
    main()
