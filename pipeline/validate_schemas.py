#!/usr/bin/env python3
"""Validate scan, facade, proposal, and manifest JSON/JSONL records against project schemas.

Enforces strict RFC 8259 JSON (rejects NaN/Infinity) and Draft 2020-12 format checks
(date, date-time, uri via jsonschema[format-nongpl]).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from jsonschema import Draft202012Validator, FormatChecker

ROOT = Path(__file__).resolve().parent.parent
SCHEMAS_DIR = ROOT / "schemas"
NZT_ATTRIBUTION_MARKER = "nacionalinė žemės tarnyba prie aplinkos ministerijos"
AM_GRPK_ATTRIBUTION_MARKER = "lietuvos respublikos aplinkos ministerija"
YEAR_RE = re.compile(r"\b20\d{2}\b")
JUDU_RE = re.compile(r"(?:^|[^a-z0-9])judu(?:$|[^a-z0-9])", re.IGNORECASE)


def _reject_nonstandard_json_constant(token: str) -> None:
    raise ValueError(f"Non-standard JSON constant not allowed: {token}")


def strict_json_loads(text: str):
    return json.loads(text, parse_constant=_reject_nonstandard_json_constant)


def load_validator(schema_name: str) -> Draft202012Validator:
    schema = strict_json_loads((SCHEMAS_DIR / schema_name).read_text(encoding="utf-8"))
    return Draft202012Validator(schema, format_checker=FormatChecker())


def _has_share_alike_marker(*values: str) -> bool:
    for val in values:
        low = val.lower()
        if "panoramax" in low or "cc-by-sa" in low:
            return True
    return False


def _has_revocable_transit_marker(*values: str) -> bool:
    for val in values:
        if "stops.lt" in val.lower() or JUDU_RE.search(val):
            return True
    return False


def _has_non_3d_transit_marker(*values: str) -> bool:
    for val in values:
        low = val.lower()
        if "transit_stops" in low or "gtfs" in low or "visimarsrutai" in low:
            return True
    return False


def validate_manifest_semantics(data: object, path: Path) -> list[str]:
    """Enforce pure CC-BY-4.0 legal license-hygiene invariants on release manifests."""
    if not isinstance(data, dict):
        return []
    errors: list[str] = []

    has_grpk_attr = False
    core_attrs = data.get("attributions")
    if isinstance(core_attrs, list):
        for idx, attr in enumerate(core_attrs):
            if not isinstance(attr, dict):
                continue
            ds = str(attr.get("dataset") or "")
            prov = str(attr.get("provider") or "")
            lic = str(attr.get("license") or "")
            ds_low = ds.lower()
            prov_low = prov.lower()
            if lic != "CC-BY-4.0":
                errors.append(
                    f"{path}: attribution must be CC-BY-4.0, got {lic!r} (at attributions/{idx}/license)"
                )
            if _has_share_alike_marker(ds, prov):
                errors.append(
                    f"{path}: share-alike/Panoramax dataset is disallowed in pure CC-BY-4.0 release manifests (at attributions/{idx})"
                )
            elif _has_revocable_transit_marker(ds, prov):
                errors.append(
                    f"{path}: revocable JUDU/stops.lt dataset is disallowed in CC-BY-4.0 release manifests (at attributions/{idx})"
                )
            elif _has_non_3d_transit_marker(ds, prov):
                errors.append(
                    f"{path}: non-3D transit/GTFS dataset is disallowed in pure CC-BY-4.0 3D release manifests (at attributions/{idx})"
                )
            if "lidar_dr_lt" in ds_low or "lidar dr lt" in ds_low:
                if "©" not in prov or NZT_ATTRIBUTION_MARKER not in prov_low or not YEAR_RE.search(prov):
                    errors.append(
                        f"{path}: Lidar_DR_LT attribution must credit '© Nacionalinė žemės tarnyba prie Aplinkos ministerijos, <YYYY>' (Order Nr. D1-395 Art. 21-22) (at attributions/{idx}/provider)"
                    )
            if "grpk" in ds_low:
                has_grpk_attr = True
                has_am = AM_GRPK_ATTRIBUTION_MARKER in prov_low
                has_ssva = "ssva" in prov_low or "statybos sektoriaus vystymo agentūra" in prov_low
                if not (has_am and has_ssva):
                    errors.append(
                        f"{path}: GRPK attribution must credit '© Lietuvos Respublikos aplinkos ministerija' and SSVA (at attributions/{idx}/provider)"
                    )

    core_names: set[str] = set()
    core_arts = data.get("artifacts")
    if isinstance(core_arts, list):
        for idx, art in enumerate(core_arts):
            if not isinstance(art, dict):
                continue
            name = str(art.get("name") or "")
            url = str(art.get("url") or "")
            if name in core_names:
                errors.append(f"{path}: duplicate artifact name {name!r} (at artifacts/{idx}/name)")
            core_names.add(name)
            if _has_share_alike_marker(name, url):
                errors.append(
                    f"{path}: share-alike Panoramax artifact {name!r} is disallowed in pure CC-BY-4.0 release manifests (at artifacts/{idx})"
                )
            elif _has_revocable_transit_marker(name, url):
                errors.append(
                    f"{path}: revocable JUDU/stops.lt artifact {name!r} is disallowed in pure CC-BY-4.0 release manifests (at artifacts/{idx})"
                )
            elif _has_non_3d_transit_marker(name, url):
                errors.append(
                    f"{path}: non-3D transit/GTFS artifact {name!r} is disallowed in pure CC-BY-4.0 3D release manifests (at artifacts/{idx})"
                )

    if ("buildings.parquet" in core_names or "building_walls.parquet" in core_names) and not has_grpk_attr:
        errors.append(
            f"{path}: core buildings/walls artifact requires a matching GRPK CC-BY-4.0 attribution (at attributions)"
        )

    # Dataset manifest inventory-sum & feature-count invariants
    inv = data.get("building_inventory")
    if isinstance(inv, dict):
        tot = inv.get("total_buildings")
        b_sum = (
            int(inv.get("lod22_measured_lidar", 0))
            + int(inv.get("lod22_lidar_mesh_terrain_ground", 0))
            + int(inv.get("lod12_measured_lidar", 0))
            + int(inv.get("lod12_inferred_rc_use", 0))
        )
        m_sum = int(inv.get("measured_height_count", 0)) + int(inv.get("inferred_height_count", 0))
        if isinstance(tot, int):
            if b_sum != tot:
                errors.append(
                    f"{path}: building_inventory bucket sum ({b_sum}) != total_buildings ({tot}) (at building_inventory)"
                )
            if m_sum != tot:
                errors.append(
                    f"{path}: measured_height_count + inferred_height_count ({m_sum}) != total_buildings ({tot}) (at building_inventory)"
                )
            assets_map = data.get("assets")
            if isinstance(assets_map, dict):
                for a_key in ("buildings_glb", "buildings_index_json", "buildings_cityjson"):
                    a_ent = assets_map.get(a_key)
                    if isinstance(a_ent, dict) and a_ent.get("feature_count") != tot:
                        errors.append(
                            f"{path}: assets.{a_key}.feature_count ({a_ent.get('feature_count')}) != total_buildings ({tot}) (at assets/{a_key}/feature_count)"
                        )

    return errors


def validate_published_open_city_semantics(data: object, path: Path) -> list[str]:
    """Enforce referential integrity & canonical filename/URL invariants on published_open_city catalogs."""
    if not isinstance(data, dict):
        return []
    errors: list[str] = []
    expected_filenames = {
        "dataset_manifest_json": "dataset_manifest.json",
        "terrain_glb": "terrain.glb",
        "buildings_glb": "buildings_lod2.glb",
        "buildings_index_json": "buildings_index.json",
        "water_bridge_glb": "water_bridge.glb",
        "buildings_cityjson": "vilnius_buildings.city.json",
    }
    releases = data.get("releases")
    seen_tags: set[str] = set()
    if isinstance(releases, list):
        for idx, rel in enumerate(releases):
            if not isinstance(rel, dict):
                continue
            tag = rel.get("release_tag")
            if isinstance(tag, str):
                if tag in seen_tags:
                    errors.append(f"{path}: duplicate release_tag {tag!r} (at releases/{idx}/release_tag)")
                seen_tags.add(tag)
                expected_page = f"https://github.com/TheSpy/open-vilnius-3d/releases/tag/{tag}"
                if rel.get("release_url") != expected_page:
                    errors.append(
                        f"{path}: release_url must equal {expected_page!r} (at releases/{idx}/release_url)"
                    )
                assets = rel.get("assets")
                if isinstance(assets, dict):
                    for key, expected_fn in expected_filenames.items():
                        ent = assets.get(key)
                        if not isinstance(ent, dict):
                            continue
                        if ent.get("filename") != expected_fn:
                            errors.append(
                                f"{path}: assets.{key}.filename must equal {expected_fn!r} (at releases/{idx}/assets/{key}/filename)"
                            )
                        expected_url = f"https://github.com/TheSpy/open-vilnius-3d/releases/download/{tag}/{expected_fn}"
                        if ent.get("url") != expected_url:
                            errors.append(
                                f"{path}: assets.{key}.url must equal {expected_url!r} (at releases/{idx}/assets/{key}/url)"
                            )
    active = data.get("active_release")
    if isinstance(active, str) and active not in seen_tags:
        errors.append(f"{path}: active_release {active!r} does not match any entry in releases (at active_release)")
    return errors


def validate_json_file(path: Path, schema_name: str) -> list[str]:
    v = load_validator(schema_name)
    try:
        data = strict_json_loads(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        return [f"{path}: invalid JSON ({exc})"]
    errors = [
        f"{path}: {e.message} (at {'/'.join(map(str, e.absolute_path)) or '<root>'})"
        for e in v.iter_errors(data)
    ]
    if schema_name in ("manifest.schema.json", "dataset_manifest.schema.json"):
        errors.extend(validate_manifest_semantics(data, path))
    elif schema_name == "published_open_city.schema.json":
        errors.extend(validate_published_open_city_semantics(data, path))
    return errors


def validate_jsonl_file(path: Path, schema_name: str) -> list[str]:
    v = load_validator(schema_name)
    errors: list[str] = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            rec = strict_json_loads(line)
        except ValueError as exc:
            errors.append(f"{path}:{lineno}: invalid JSON ({exc})")
            continue
        for e in v.iter_errors(rec):
            errors.append(f"{path}:{lineno}: {e.message} (at {'/'.join(map(str, e.absolute_path)) or '<root>'})")
    return errors


def main() -> int:
    ap = argparse.ArgumentParser(description="Validate open-vilnius-3d JSON/JSONL artifacts.")
    ap.add_argument("--scan", action="append", default=[], help="Scan JSON file(s) to validate.")
    ap.add_argument("--facade", action="append", default=[], help="Facade JSONL file(s) to validate.")
    ap.add_argument("--proposal", action="append", default=[], help="Proposal JSON file(s) to validate.")
    ap.add_argument("--manifest", action="append", default=[], help="Manifest JSON file(s) to validate.")
    ap.add_argument(
        "--dataset-manifest",
        action="append",
        default=[],
        help="Open city dataset_manifest.json file(s) to validate.",
    )
    ap.add_argument(
        "--published-open-city",
        action="append",
        default=[],
        help="Published open-city release catalog JSON file(s) to validate.",
    )
    ap.add_argument("--all-examples", action="store_true", help="Validate all files in examples/.")
    args = ap.parse_args()

    errors: list[str] = []
    if args.all_examples:
        args.scan.append(str(ROOT / "examples" / "sample_scan.json"))
        args.facade.append(str(ROOT / "examples" / "sample_facade.jsonl"))
        args.proposal.append(str(ROOT / "examples" / "sample_proposal.json"))
        args.manifest.append(str(ROOT / "examples" / "sample_manifest.json"))
        args.dataset_manifest.append(str(ROOT / "examples" / "sample_dataset_manifest.json"))
        args.published_open_city.append(str(ROOT / "examples" / "sample_published_open_city.json"))

    for p in args.scan:
        errors.extend(validate_json_file(Path(p), "scan.schema.json"))
    for p in args.facade:
        errors.extend(validate_jsonl_file(Path(p), "facade.schema.json"))
    for p in args.proposal:
        errors.extend(validate_json_file(Path(p), "proposal.schema.json"))
    for p in args.manifest:
        errors.extend(validate_json_file(Path(p), "manifest.schema.json"))
    for p in args.dataset_manifest:
        errors.extend(validate_json_file(Path(p), "dataset_manifest.schema.json"))
    for p in args.published_open_city:
        errors.extend(validate_json_file(Path(p), "published_open_city.schema.json"))

    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1

    checked = (
        len(args.scan)
        + len(args.facade)
        + len(args.proposal)
        + len(args.manifest)
        + len(args.dataset_manifest)
        + len(args.published_open_city)
    )
    print(f"OK: validated {checked} file(s) with 0 schema errors.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
