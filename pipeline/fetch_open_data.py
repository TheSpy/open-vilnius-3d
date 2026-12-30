#!/usr/bin/env python3
"""Fetch verified unauthenticated Vilnius CC-BY-4.0 3D base data for the 2.1 km² pilot tile into GeoParquet.

Sources (all live-verified, CC-BY-4.0, zero auth required):
  1. INSPIRE GRPK Building Polygons (bu:BU.Building_polygon, EPSG:3346, CC BY 4.0 —
     © Lietuvos Respublikos aplinkos ministerija / SSVA via geoportal.lt)
  2. INSPIRE RC Building Points / Uses (bu:BU.Building_point, EPSG:3346, CC BY 4.0 — VĮ Registrų centras)

Downstream airborne LiDAR enrichment (pipeline/enrich_lidar_heights.py & pipeline/export_viewer_data.py)
adds Lidar_DR_LT attribution: © Nacionalinė žemės tarnyba prie Aplinkos ministerijos, 2025 (CC BY 4.0,
Minister of Environment Order Nr. D1-395 Art. 20 (CC BY 4.0) & Art. 21-22 (attribution), and Order Nr. D1-261 Item 14.1).

Usage:
  python3 -m pipeline.fetch_open_data --config config/pilot_tile.json --out data/parquet
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

from shapely.geometry import shape
from shapely.strtree import STRtree

from pipeline.geo import (
    extract_exterior_walls,
    lks94_to_wgs84,
    write_geoparquet,
)

USER_AGENT = "open-vilnius-3d/0.1 (+https://github.com/TheSpy/open-vilnius-3d)"

# Priority order when multiple RC use points fall inside one GRPK building polygon
AUX_USES = {"Garages", "Other auxiliary", "Auxiliary farm"}


def http_get(url: str, timeout: int = 30) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def fetch_inspire_wfs_geojson(
    wfs_base: str,
    type_name: str,
    bbox_epsg3346_ne: list[float],
    page_size: int = 2000,
) -> list[dict]:
    """Fetch all features from Lithuania INSPIRE WFS 2.0.0 using required N,E axis order."""
    bbox_str = ",".join(str(x) for x in bbox_epsg3346_ne) + ",urn:ogc:def:crs:EPSG::3346"
    features: list[dict] = []
    start_index = 0
    while True:
        q: dict[str, str | int] = {
            "service": "WFS",
            "version": "2.0.0",
            "request": "GetFeature",
            "typeNames": type_name,
            "bbox": bbox_str,
            "srsName": "EPSG:3346",
            "outputFormat": "application/json",
            "count": page_size,
            "sortBy": "ogc_fid",
        }
        if start_index > 0:
            q["startIndex"] = start_index
        params = urllib.parse.urlencode(q)
        data = json.loads(http_get(f"{wfs_base}?{params}", timeout=45))
        batch = data.get("features", [])
        features.extend(batch)
        total = data.get("numberMatched")
        if total is None:
            total = data.get("totalFeatures")
        if not batch:
            break
        if isinstance(total, int) and len(features) >= total:
            break
        start_index += len(batch)
    if isinstance(total, int) and len(features) != total:
        raise RuntimeError(
            f"WFS pagination mismatch for {type_name}: fetched {len(features)} features, server reported numberMatched={total}."
        )
    return features


def build_buildings_and_walls(
    grpk_features: list[dict],
    rc_features: list[dict],
) -> tuple[list[dict], list[dict], str | None]:
    """Join GRPK polygons with RC building use points and extract deterministic wall edges."""
    rc_geoms = []
    rc_props = []
    for feat in rc_features:
        if not feat.get("geometry"):
            continue
        rc_geoms.append(shape(feat["geometry"]))
        rc_props.append(feat.get("properties") or {})
    rc_tree = STRtree(rc_geoms) if rc_geoms else None

    buildings: list[dict] = []
    walls: list[dict] = []
    latest_version: str | None = None

    for feat in grpk_features:
        if not feat.get("geometry"):
            continue
        geom = shape(feat["geometry"])
        if geom.is_empty:
            continue
        props = feat.get("properties") or {}
        localid = str(props.get("localid") or props.get("ogc_fid"))
        building_id = f"grpk:{localid}"
        versionid = props.get("versionid")
        if versionid and (latest_version is None or versionid > latest_version):
            latest_version = str(versionid)

        # Match RC points strictly inside or touching the building polygon
        matched_rc: list[dict] = []
        if rc_tree is not None:
            for idx in rc_tree.query(geom, predicate="intersects"):
                matched_rc.append(rc_props[int(idx)])

        primary_use = None
        rc_localid = None
        dwellings = props.get("numberofdwellings")
        condition = props.get("conditionofconstruction_href")

        if matched_rc:
            non_aux = [
                p for p in matched_rc
                if p.get("currentuse_title") and p.get("currentuse_title") not in AUX_USES
            ]
            pool = non_aux or matched_rc
            uses = [p.get("currentuse_title") for p in pool if p.get("currentuse_title")]
            if uses:
                primary_use = Counter(uses).most_common(1)[0][0]
            rc_localid = str(pool[0].get("localid")) if pool[0].get("localid") is not None else None
            if dwellings is None:
                dw = [p.get("numberofdwellings") for p in matched_rc if p.get("numberofdwellings") is not None]
                if dw:
                    dwellings = int(sum(int(x) for x in dw))
            if not condition:
                condition = pool[0].get("conditionofconstruction_href")

        b_walls = extract_exterior_walls(building_id, geom)
        walls.extend(b_walls)

        c = geom.representative_point()
        clon, clat = lks94_to_wgs84(c.x, c.y)

        buildings.append(
            {
                "building_id": building_id,
                "grpk_localid": localid,
                "rc_localid": rc_localid,
                "rc_use_title": primary_use,
                "rc_point_count": len(matched_rc),
                "number_of_dwellings": int(dwellings) if dwellings is not None else None,
                "condition_href": condition,
                "footprint_area_m2": round(float(geom.area), 2),
                "perimeter_m": round(float(geom.length), 2),
                "wall_count": len(b_walls),
                "centroid_e": round(float(c.x), 2),
                "centroid_n": round(float(c.y), 2),
                "centroid_lon": round(clon, 6),
                "centroid_lat": round(clat, 6),
                "grpk_version": versionid,
                "geometry": geom,
            }
        )

    return buildings, walls, latest_version


def main() -> None:
    ap = argparse.ArgumentParser(description="Fetch live Vilnius CC-BY-4.0 building open data to GeoParquet.")
    ap.add_argument("--config", default="config/pilot_tile.json", help="Pilot tile config JSON.")
    ap.add_argument("--out", default="data/parquet", help="Output directory for GeoParquet files.")
    ap.add_argument("--release-id", default="v2026.1", help="Release tag for manifest.")
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    ep = cfg["endpoints"]

    print("1/2 Fetching INSPIRE GRPK building polygons (EPSG:3346, N,E bbox)...", flush=True)
    grpk = fetch_inspire_wfs_geojson(
        ep["inspire_wfs_base"],
        ep["grpk_building_polygon_typename"],
        cfg["bbox_epsg3346_ne"],
    )
    print(f"    -> {len(grpk)} GRPK building polygons", flush=True)

    print("2/2 Fetching INSPIRE RC building use points (EPSG:3346, N,E bbox)...", flush=True)
    rc = fetch_inspire_wfs_geojson(
        ep["inspire_wfs_base"],
        ep["rc_building_point_typename"],
        cfg["bbox_epsg3346_ne"],
    )
    print(f"    -> {len(rc)} RC building points", flush=True)

    buildings, walls, grpk_ver = build_buildings_and_walls(grpk, rc)
    b_meta = write_geoparquet(buildings, out_dir / "buildings.parquet", "EPSG:3346")
    w_meta = write_geoparquet(walls, out_dir / "building_walls.parquet", "EPSG:3346")
    print(
        f"    -> wrote buildings.parquet ({b_meta['feature_count']} rows, {b_meta['size_bytes']:,} B) "
        f"and building_walls.parquet ({w_meta['feature_count']} walls, {w_meta['size_bytes']:,} B)",
        flush=True,
    )

    manifest = {
        "schema_version": "1.0.0",
        "release_id": args.release_id,
        "tile_id": cfg["tile_id"],
        "created_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "bbox_epsg3346_en": cfg["bbox_epsg3346_en"],
        "bbox_wgs84": cfg["bbox_wgs84"],
        "attributions": [
            {
                "dataset": "GRPK Building Polygons (bu:BU.Building_polygon)",
                "provider": "© Lietuvos Respublikos aplinkos ministerija / VšĮ Statybos sektoriaus vystymo agentūra (SSVA) (via geoportal.lt)",
                "license": "CC-BY-4.0",
                "version_date": grpk_ver or "unknown",
            },
            {
                "dataset": "RC Building Points (bu:BU.Building_point)",
                "provider": "VĮ Registrų centras / inspire-geoportal.lt",
                "license": "CC-BY-4.0",
            },
        ],
        "artifacts": [
            {
                "name": "buildings.parquet",
                "format": "geoparquet",
                "url": "local://data/parquet/buildings.parquet",
                "sha256": b_meta["sha256"],
                "size_bytes": b_meta["size_bytes"],
                "feature_count": b_meta["feature_count"],
                "license": "CC-BY-4.0",
            },
            {
                "name": "building_walls.parquet",
                "format": "geoparquet",
                "url": "local://data/parquet/building_walls.parquet",
                "sha256": w_meta["sha256"],
                "size_bytes": w_meta["size_bytes"],
                "feature_count": w_meta["feature_count"],
                "license": "CC-BY-4.0",
            },
        ],
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote release manifest -> {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
