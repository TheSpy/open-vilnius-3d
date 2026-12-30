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
JUDU_RE = re.compile(r"\bjudu\b", re.IGNORECASE)


def _reject_nonstandard_json_constant(token: str) -> None:
    raise ValueError(f"Non-standard JSON constant not allowed: {token}")


def strict_json_loads(text: str):
    return json.loads(text, parse_constant=_reject_nonstandard_json_constant)


def load_validator(schema_name: str) -> Draft202012Validator:
    schema = strict_json_loads((SCHEMAS_DIR / schema_name).read_text(encoding="utf-8"))
    return Draft202012Validator(schema, format_checker=FormatChecker())


def validate_manifest_semantics(data: object, path: Path) -> list[str]:
    """Enforce legal license-hygiene invariants on release manifests beyond JSON Schema structure."""
    if not isinstance(data, dict):
        return []
    errors: list[str] = []

    has_grpk_attr = False
    has_ltsa_gtfs_attr = False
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
                    f"{path}: core attribution must be CC-BY-4.0, got {lic!r} (at attributions/{idx}/license)"
                )
            if (
                "panoramax" in ds_low
                or "panoramax" in prov_low
                or "cc-by-sa" in ds_low
                or "cc-by-sa" in prov_low
            ):
                errors.append(
                    f"{path}: share-alike/Panoramax dataset must be in companion_attributions, not core attributions (at attributions/{idx})"
                )
            if "stops.lt" in ds_low or "stops.lt" in prov_low or JUDU_RE.search(ds) or JUDU_RE.search(prov):
                errors.append(
                    f"{path}: static GTFS attribution must not use revocable JUDU/stops.lt terms; use LTSA CC-BY-4.0 (at attributions/{idx})"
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
            if (
                "gtfs" in ds_low
                and ("ltsa" in prov_low or "lietuvos transporto saugos administracija" in prov_low)
                and "data.gov.lt/datasets/1929" in prov_low
            ):
                has_ltsa_gtfs_attr = True

    core_names: set[str] = set()
    core_arts = data.get("artifacts")
    if isinstance(core_arts, list):
        for idx, art in enumerate(core_arts):
            if not isinstance(art, dict):
                continue
            name = str(art.get("name") or "")
            url = str(art.get("url") or "")
            if name in core_names:
                errors.append(f"{path}: duplicate core artifact name {name!r} (at artifacts/{idx}/name)")
            core_names.add(name)
            if "panoramax" in name.lower() or "panoramax" in url.lower():
                errors.append(
                    f"{path}: share-alike Panoramax artifact {name!r} must be in companion_artifacts, not core artifacts (at artifacts/{idx})"
                )

    if ("buildings.parquet" in core_names or "building_walls.parquet" in core_names) and not has_grpk_attr:
        errors.append(
            f"{path}: core buildings/walls artifact requires a matching GRPK CC-BY-4.0 attribution (at attributions)"
        )
    if "transit_stops.parquet" in core_names and not has_ltsa_gtfs_attr:
        errors.append(
            f"{path}: core transit_stops.parquet artifact requires a matching LTSA GTFS CC-BY-4.0 attribution citing data.gov.lt/datasets/1929 (at attributions)"
        )

    comp_attrs = data.get("companion_attributions")
    comp_arts = data.get("companion_artifacts")
    comp_attr_list = comp_attrs if isinstance(comp_attrs, list) else []
    comp_attr_licenses = {
        str(a.get("license") or "")
        for a in comp_attr_list
        if isinstance(a, dict)
    }
    has_panoramax_comp_attr = any(
        isinstance(a, dict)
        and str(a.get("license") or "") == "CC-BY-SA-4.0"
        and (
            "panoramax" in str(a.get("dataset") or "").lower()
            or "panoramax" in str(a.get("provider") or "").lower()
        )
        for a in comp_attr_list
    )
    comp_names: set[str] = set()
    if isinstance(comp_arts, list) and comp_arts:
        if not comp_attr_list:
            errors.append(
                f"{path}: companion_artifacts present without matching companion_attributions (at companion_attributions)"
            )
        for idx, art in enumerate(comp_arts):
            if not isinstance(art, dict):
                continue
            name = str(art.get("name") or "")
            url = str(art.get("url") or "")
            lic = str(art.get("license") or "")
            if name in core_names:
                errors.append(
                    f"{path}: companion artifact {name!r} must not also appear in core artifacts (at companion_artifacts/{idx}/name)"
                )
            if name in comp_names:
                errors.append(
                    f"{path}: duplicate companion artifact name {name!r} (at companion_artifacts/{idx}/name)"
                )
            comp_names.add(name)
            if lic and comp_attr_licenses and lic not in comp_attr_licenses:
                errors.append(
                    f"{path}: companion artifact license {lic!r} has no matching companion_attributions entry (at companion_artifacts/{idx}/license)"
                )
            if ("panoramax" in name.lower() or "panoramax" in url.lower()) and comp_attr_list and not has_panoramax_comp_attr:
                errors.append(
                    f"{path}: Panoramax companion artifact {name!r} requires a matching Panoramax CC-BY-SA-4.0 entry in companion_attributions (at companion_attributions)"
                )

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
    if schema_name == "manifest.schema.json":
        errors.extend(validate_manifest_semantics(data, path))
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
    ap.add_argument("--all-examples", action="store_true", help="Validate all files in examples/.")
    args = ap.parse_args()

    errors: list[str] = []
    if args.all_examples:
        args.scan.append(str(ROOT / "examples" / "sample_scan.json"))
        args.facade.append(str(ROOT / "examples" / "sample_facade.jsonl"))
        args.proposal.append(str(ROOT / "examples" / "sample_proposal.json"))
        args.manifest.append(str(ROOT / "examples" / "sample_manifest.json"))

    for p in args.scan:
        errors.extend(validate_json_file(Path(p), "scan.schema.json"))
    for p in args.facade:
        errors.extend(validate_jsonl_file(Path(p), "facade.schema.json"))
    for p in args.proposal:
        errors.extend(validate_json_file(Path(p), "proposal.schema.json"))
    for p in args.manifest:
        errors.extend(validate_json_file(Path(p), "manifest.schema.json"))

    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1

    checked = len(args.scan) + len(args.facade) + len(args.proposal) + len(args.manifest)
    print(f"OK: validated {checked} file(s) with 0 schema errors.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
