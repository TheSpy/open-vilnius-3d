#!/usr/bin/env python3
"""Fetch verified unauthenticated Vilnius open data for the 2.1 km² pilot tile into GeoParquet.

Sources (all live-verified, zero auth required):
  1. INSPIRE GRPK Building Polygons (bu:BU.Building_polygon, EPSG:3346, CC BY 4.0 —
     © Lietuvos Respublikos aplinkos ministerija / SSVA via geoportal.lt)
  2. INSPIRE RC Building Points / Uses (bu:BU.Building_point, EPSG:3346, CC BY 4.0 — VĮ Registrų centras)
  3. Vilnius Static GTFS Schedule (LTSA / visimarsrutai.lt/gtfs/VilniausM.zip,
     data.gov.lt/datasets/1929/, CC BY 4.0)
  4. Panoramax Street-Level Imagery (api.panoramax.xyz/api/search, CC-BY-SA-4.0 —
     strictly segregated into manifest companion_attributions / companion_artifacts)

Downstream airborne LiDAR enrichment (pipeline/enrich_lidar_heights.py & pipeline/export_viewer_data.py)
adds Lidar_DR_LT attribution: © Nacionalinė žemės tarnyba prie Aplinkos ministerijos, 2025 (CC BY 4.0,
Minister of Environment Order Nr. D1-395 Art. 20 (CC BY 4.0) & Art. 21-22 (attribution), and Order Nr. D1-261 Item 14.1).

Usage:
  python3 -m pipeline.fetch_open_data --config config/pilot_tile.json --out data/parquet
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import io
import json
import urllib.parse
import urllib.request
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from shapely.geometry import Point, shape
from shapely.strtree import STRtree

from pipeline.geo import (
    extract_exterior_walls,
    lks94_to_wgs84,
    write_geoparquet,
)

USER_AGENT = "open-vilnius-3d/0.1 (+https://github.com/open-vilnius-3d)"

# Only verified CC-BY-4.0 LTSA static GTFS endpoints may be bundled into CC-BY-4.0 release manifests.
APPROVED_STATIC_GTFS_URLS = frozenset({"https://www.visimarsrutai.lt/gtfs/VilniausM.zip"})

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


def fetch_gtfs_stops_in_bbox(gtfs_url: str, bbox_wgs84: list[float]) -> list[dict]:
    """Download Vilnius GTFS zip in memory and compute stop-level route & departure counts."""
    if gtfs_url not in APPROVED_STATIC_GTFS_URLS:
        raise ValueError(
            f"Unapproved static GTFS URL {gtfs_url!r}; only CC-BY-4.0 LTSA endpoints "
            f"{sorted(APPROVED_STATIC_GTFS_URLS)} are allowed (do not use revocable stops.lt static feeds)."
        )
    west, south, east, north = bbox_wgs84
    raw = http_get(gtfs_url, timeout=45)
    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        stops_in: dict[str, dict] = {}
        with zf.open("stops.txt") as f:
            for row in csv.DictReader(io.TextIOWrapper(f, encoding="utf-8-sig")):
                lat = float(row["stop_lat"])
                lon = float(row["stop_lon"])
                if south <= lat <= north and west <= lon <= east:
                    stops_in[row["stop_id"]] = {
                        "stop_id": row["stop_id"],
                        "stop_code": row.get("stop_code") or None,
                        "stop_name": row["stop_name"],
                        "lon": round(lon, 6),
                        "lat": round(lat, 6),
                        "geometry": Point(lon, lat),
                    }

        routes: dict[str, tuple[str, str]] = {}
        with zf.open("routes.txt") as f:
            for row in csv.DictReader(io.TextIOWrapper(f, encoding="utf-8-sig")):
                routes[row["route_id"]] = (
                    row.get("route_short_name") or row["route_id"],
                    row.get("route_type") or "",
                )

        trip_to_route: dict[str, str] = {}
        with zf.open("trips.txt") as f:
            for row in csv.DictReader(io.TextIOWrapper(f, encoding="utf-8-sig")):
                trip_to_route[row["trip_id"]] = row["route_id"]

        stop_routes: dict[str, set[str]] = defaultdict(set)
        stop_departures: Counter[str] = Counter()
        with zf.open("stop_times.txt") as f:
            for row in csv.DictReader(io.TextIOWrapper(f, encoding="utf-8-sig")):
                sid = row["stop_id"]
                if sid not in stops_in:
                    continue
                stop_departures[sid] += 1
                rid = trip_to_route.get(row["trip_id"])
                if rid and rid in routes:
                    stop_routes[sid].add(routes[rid][0])

    out: list[dict] = []
    for sid, rec in sorted(stops_in.items()):
        rnames = sorted(stop_routes.get(sid, set()))
        rec["route_count"] = len(rnames)
        rec["routes_csv"] = ",".join(rnames)
        rec["scheduled_stop_events"] = int(stop_departures.get(sid, 0))
        out.append(rec)
    return out


def fetch_panoramax_in_bbox(stac_url: str, bbox_wgs84: list[float], max_pages: int = 20) -> list[dict]:
    """Fetch all Panoramax street-level image metadata inside the pilot bbox."""
    bbox_str = ",".join(str(x) for x in bbox_wgs84)
    url: str | None = f"{stac_url}?bbox={bbox_str}&limit=500"
    rows: list[dict] = []
    pages = 0
    while url and pages < max_pages:
        data = json.loads(http_get(url, timeout=30))
        for feat in data.get("features", []):
            coords = (feat.get("geometry") or {}).get("coordinates")
            if not coords or len(coords) < 2:
                continue
            lon, lat = float(coords[0]), float(coords[1])
            p = feat.get("properties") or {}
            io_meta = p.get("pers:interior_orientation") or {}
            assets = feat.get("assets") or {}
            hd_url = (assets.get("hd") or assets.get("sd") or {}).get("href")
            fov = io_meta.get("field_of_view")
            rows.append(
                {
                    "image_id": str(feat.get("id")),
                    "collection_id": feat.get("collection"),
                    "captured_at": p.get("datetime"),
                    "azimuth_deg": float(p["view:azimuth"]) if p.get("view:azimuth") is not None else None,
                    "is_360": bool(fov == 360),
                    "camera_model": io_meta.get("camera_model"),
                    "focal_length_mm": float(io_meta["focal_length"]) if io_meta.get("focal_length") is not None else None,
                    "producer": p.get("geovisio:producer"),
                    "license": p.get("license"),
                    "asset_hd_url": hd_url,
                    "lon": round(lon, 6),
                    "lat": round(lat, 6),
                    "geometry": Point(lon, lat),
                }
            )
        nxt = [l["href"] for l in data.get("links", []) if l.get("rel") == "next"]
        url = nxt[0] if nxt else None
        pages += 1
    return rows


def verify_panoramax_licenses(rows: list[dict], expected: str = "CC-BY-SA-4.0") -> None:
    """Fail closed if any Panoramax row has a missing, blank, or unexpected license."""
    bad: set[str] = set()
    for r in rows:
        lic = r.get("license")
        if not isinstance(lic, str) or not lic.strip():
            bad.add("<missing>")
        elif lic.strip() != expected:
            bad.add(lic.strip())
    if bad:
        raise ValueError(
            f"Unexpected or missing Panoramax row license(s) {sorted(bad)!r}; expected only {expected!r}."
        )


def main() -> None:
    ap = argparse.ArgumentParser(description="Fetch live Vilnius pilot open data to GeoParquet.")
    ap.add_argument("--config", default="config/pilot_tile.json", help="Pilot tile config JSON.")
    ap.add_argument("--out", default="data/parquet", help="Output directory for GeoParquet files.")
    ap.add_argument("--release-id", default="v2026.1", help="Release tag for manifest.")
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    ep = cfg["endpoints"]

    print("1/4 Fetching INSPIRE GRPK building polygons (EPSG:3346, N,E bbox)...", flush=True)
    grpk = fetch_inspire_wfs_geojson(
        ep["inspire_wfs_base"],
        ep["grpk_building_polygon_typename"],
        cfg["bbox_epsg3346_ne"],
    )
    print(f"    -> {len(grpk)} GRPK building polygons", flush=True)

    print("2/4 Fetching INSPIRE RC building use points (EPSG:3346, N,E bbox)...", flush=True)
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

    print("3/4 Fetching Vilnius GTFS schedule (LTSA / visimarsrutai.lt, CC-BY-4.0)...", flush=True)
    stops = fetch_gtfs_stops_in_bbox(ep["vilnius_gtfs_zip"], cfg["bbox_wgs84"])
    s_meta = write_geoparquet(stops, out_dir / "transit_stops.parquet", "EPSG:4326")
    print(f"    -> wrote transit_stops.parquet ({s_meta['feature_count']} stops, {s_meta['size_bytes']:,} B)", flush=True)

    print("4/4 Fetching Panoramax street imagery index (CC-BY-SA-4.0 companion)...", flush=True)
    pano = fetch_panoramax_in_bbox(ep["panoramax_stac_search"], cfg["bbox_wgs84"])
    verify_panoramax_licenses(pano)
    p_meta = write_geoparquet(pano, out_dir / "panoramax_images.parquet", "EPSG:4326")
    print(f"    -> wrote panoramax_images.parquet ({p_meta['feature_count']} images, {p_meta['size_bytes']:,} B)", flush=True)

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
            {
                "dataset": "Vilnius Public Transport GTFS (VilniausM.zip)",
                "provider": "LTSA / visimarsrutai.lt (data.gov.lt/datasets/1929/)",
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
            {
                "name": "transit_stops.parquet",
                "format": "geoparquet",
                "url": "local://data/parquet/transit_stops.parquet",
                "sha256": s_meta["sha256"],
                "size_bytes": s_meta["size_bytes"],
                "feature_count": s_meta["feature_count"],
                "license": "CC-BY-4.0",
            },
        ],
        "companion_attributions": [
            {
                "dataset": "Panoramax Street-Level Imagery Metadata",
                "provider": "Panoramax Contributors (api.panoramax.xyz)",
                "license": "CC-BY-SA-4.0",
                "isolation_note": "Share-alike companion dataset; strictly segregated from CC-BY-4.0 core release artifacts.",
            },
        ],
        "companion_artifacts": [
            {
                "name": "panoramax_images.parquet",
                "format": "geoparquet",
                "url": "local://data/parquet/panoramax_images.parquet",
                "sha256": p_meta["sha256"],
                "size_bytes": p_meta["size_bytes"],
                "feature_count": p_meta["feature_count"],
                "license": "CC-BY-SA-4.0",
            },
        ],
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote release manifest -> {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
