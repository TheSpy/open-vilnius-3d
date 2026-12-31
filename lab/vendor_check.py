#!/usr/bin/env python3
"""Offline SHA-256 integrity verifier for the trimmed 50m Lab viewer/vendor/ pack."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
VENDOR_DIR = ROOT / "viewer" / "vendor"
MANIFEST_NAME = "manifest.json"
MANIFEST_SCHEMA_VERSION = "1.0.0"
NON_ASSET_NAMES = frozenset({"README.md", MANIFEST_NAME})

EXPECTED_ASSETS: tuple[tuple[str, str, str, str, str], ...] = (
    ("three-0.188.0/three.module.js", "three", "0.188.0", "MIT", "library"),
    ("three-0.188.0/three.core.js", "three", "0.188.0", "MIT", "library"),
    ("three-0.188.0/addons/controls/OrbitControls.js", "three", "0.188.0", "MIT", "library"),
    ("three-0.188.0/addons/loaders/GLTFLoader.js", "three", "0.188.0", "MIT", "library"),
    ("three-0.188.0/addons/utils/BufferGeometryUtils.js", "three", "0.188.0", "MIT", "library"),
    ("three-0.188.0/addons/utils/SkeletonUtils.js", "three", "0.188.0", "MIT", "library"),
    ("three-0.188.0/addons/postprocessing/Pass.js", "three", "0.188.0", "MIT", "library"),
    ("three-0.188.0/LICENSE", "three", "0.188.0", "MIT", "license"),
    ("spark-2.5.0/spark.module.js", "@sparkjsdev/spark", "2.5.0", "MIT", "library"),
    ("spark-2.5.0/LICENSE", "@sparkjsdev/spark", "2.5.0", "MIT", "license"),
)


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_manifest(vendor_dir: Path = VENDOR_DIR) -> dict[str, Any]:
    manifest_path = vendor_dir / MANIFEST_NAME
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def check_vendor_integrity(vendor_dir: Path = VENDOR_DIR) -> list[str]:
    """Verify vendored Three.js + SparkJS assets offline; empty list means valid."""
    vendor_root = vendor_dir.resolve()
    manifest_path = vendor_root / MANIFEST_NAME
    if not manifest_path.is_file():
        return [f"missing manifest: {manifest_path}"]

    try:
        manifest = load_manifest(vendor_root)
    except (OSError, json.JSONDecodeError) as exc:
        return [f"invalid manifest JSON: {exc}"]

    problems: list[str] = []
    if manifest.get("schema_version") != MANIFEST_SCHEMA_VERSION:
        problems.append(f"unsupported schema_version: {manifest.get('schema_version')!r}")

    entries = manifest.get("assets")
    if not isinstance(entries, list) or not entries:
        return problems + ["manifest has no assets"]

    expected_pins = set(EXPECTED_ASSETS)
    actual_pins = {
        (e.get("file"), e.get("package"), e.get("version"), e.get("license"), e.get("kind", "library"))
        for e in entries
        if isinstance(e, dict)
    }
    if actual_pins != expected_pins:
        missing = sorted(expected_pins - actual_pins)
        extra = sorted(actual_pins - expected_pins)
        if missing:
            problems.append(f"missing pinned assets in manifest: {[m[0] for m in missing]}")
        if extra:
            problems.append(f"unexpected assets in manifest: {[x[0] for x in extra]}")

    seen: set[str] = set()
    for entry in entries:
        if not isinstance(entry, dict) or not isinstance(entry.get("file"), str) or not entry["file"]:
            problems.append(f"malformed manifest entry: {entry!r}")
            continue
        rel = entry["file"]
        if rel in seen:
            problems.append(f"duplicate manifest entry: {rel}")
            continue
        seen.add(rel)

        target = (vendor_root / rel).resolve()
        if vendor_root not in target.parents:
            problems.append(f"manifest path escapes vendor dir: {rel}")
            continue
        if not target.is_file():
            problems.append(f"missing vendored file: {rel}")
            continue

        raw = target.read_bytes()
        if len(raw) != entry.get("size_bytes"):
            problems.append(f"size mismatch for {rel}: disk={len(raw)} manifest={entry.get('size_bytes')}")
        digest = sha256_hex(raw)
        if digest != entry.get("sha256"):
            problems.append(f"SHA-256 mismatch for {rel}")

    for disk_file in sorted(p.relative_to(vendor_root).as_posix() for p in vendor_root.rglob("*") if p.is_file()):
        if disk_file not in seen and disk_file not in NON_ASSET_NAMES:
            problems.append(f"untracked file in viewer/vendor/: {disk_file}")

    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Offline SHA-256 check for viewer/vendor/ (Three.js + SparkJS).")
    parser.add_argument("--check", action="store_true", help="Run offline check (default behavior).")
    parser.add_argument("--vendor-dir", type=Path, default=VENDOR_DIR, help="Path to viewer/vendor directory.")
    args = parser.parse_args(argv)

    problems = check_vendor_integrity(args.vendor_dir)
    if problems:
        for problem in problems:
            print(f"ERROR: {problem}")
        print(f"vendor check FAILED ({len(problems)} problem(s))")
        return 1

    assets = load_manifest(args.vendor_dir)["assets"]
    total_bytes = sum(int(a["size_bytes"]) for a in assets)
    print(f"vendor check OK ({len(assets)} pinned assets, {total_bytes / 1_048_576:.2f} MiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
