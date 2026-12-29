#!/usr/bin/env python3
"""Validate scan, facade, proposal, and manifest JSON/JSONL records against project schemas.

Enforces strict RFC 8259 JSON (rejects NaN/Infinity) and Draft 2020-12 format checks
(date, date-time, uri via jsonschema[format-nongpl]).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from jsonschema import Draft202012Validator, FormatChecker

ROOT = Path(__file__).resolve().parent.parent
SCHEMAS_DIR = ROOT / "schemas"


def _reject_nonstandard_json_constant(token: str) -> None:
    raise ValueError(f"Non-standard JSON constant not allowed: {token}")


def strict_json_loads(text: str):
    return json.loads(text, parse_constant=_reject_nonstandard_json_constant)


def load_validator(schema_name: str) -> Draft202012Validator:
    schema = strict_json_loads((SCHEMAS_DIR / schema_name).read_text(encoding="utf-8"))
    return Draft202012Validator(schema, format_checker=FormatChecker())


def validate_json_file(path: Path, schema_name: str) -> list[str]:
    v = load_validator(schema_name)
    try:
        data = strict_json_loads(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        return [f"{path}: invalid JSON ({exc})"]
    return [
        f"{path}: {e.message} (at {'/'.join(map(str, e.absolute_path)) or '<root>'})"
        for e in v.iter_errors(data)
    ]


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
