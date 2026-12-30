#!/usr/bin/env python3
"""Vendor pinned third-party viewer libraries into viewer/vendor/ so the viewer never loads a CDN at runtime.

viewer/index.html, viewer/spz.html, and viewer/city.html reference these same-origin copies instead of unpkg / jsDelivr.
This module is the single source of truth for the pinned versions:
  - Default mode downloads every pinned file from its original CDN URL into viewer/vendor/ and rewrites
    viewer/vendor/manifest.json (package, version, license, source URL, size, SHA-256) atomically.
  - --check mode (run by tests/CI) is fully offline: every manifest entry must exist on disk with a matching
    size + SHA-256, and no file outside the manifest is allowed inside viewer/vendor/.

Usage:
  .venv/bin/python -m pipeline.vendor_viewer_assets          # (re)download pinned files + rewrite manifest
  .venv/bin/python -m pipeline.vendor_viewer_assets --check  # offline integrity check
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
VENDOR_DIR = ROOT / "viewer" / "vendor"
MANIFEST_NAME = "manifest.json"
MANIFEST_SCHEMA_VERSION = "1.0.0"
NON_ASSET_NAMES = frozenset({"README.md", MANIFEST_NAME})
MAX_ASSET_BYTES = 8 * 1024 * 1024
MIN_ASSET_BYTES = 1024
USER_AGENT = "open-vilnius-3d-vendor-assets (+https://github.com/TheSpy/open-vilnius-3d)"
HTTP_TIMEOUT_S = 120


@dataclass(frozen=True)
class VendoredAsset:
    package: str
    version: str
    license: str
    source_url: str
    dest: str  # path relative to viewer/vendor/
    kind: str = "library"  # "library" (loaded by the viewer) or "license" (upstream license text, never loaded)


# One entry per <script>, <link>, or import-map target used by viewer/index.html / viewer/spz.html, plus the
# upstream license text of every redistributed package (MIT / BSD-3-Clause require the notice to ship with copies).
ASSETS: tuple[VendoredAsset, ...] = (
    VendoredAsset(
        "maplibre-gl", "4.7.1", "BSD-3-Clause",
        "https://unpkg.com/maplibre-gl@4.7.1/dist/maplibre-gl.css", "maplibre-gl-4.7.1/maplibre-gl.css",
    ),
    VendoredAsset(
        "maplibre-gl", "4.7.1", "BSD-3-Clause",
        "https://unpkg.com/maplibre-gl@4.7.1/dist/maplibre-gl.js", "maplibre-gl-4.7.1/maplibre-gl.js",
    ),
    VendoredAsset(
        "maplibre-gl", "4.7.1", "BSD-3-Clause",
        "https://cdn.jsdelivr.net/npm/maplibre-gl@4.7.1/LICENSE.txt", "maplibre-gl-4.7.1/LICENSE.txt", "license",
    ),
    VendoredAsset(
        "deck.gl", "9.1.14", "MIT",
        "https://cdn.jsdelivr.net/npm/deck.gl@9.1.14/dist.min.js", "deck-gl-9.1.14/dist.min.js",
    ),
    VendoredAsset(
        "deck.gl", "9.1.14", "MIT",
        "https://cdn.jsdelivr.net/npm/deck.gl@9.1.14/LICENSE", "deck-gl-9.1.14/LICENSE", "license",
    ),
    VendoredAsset(
        "@loaders.gl/i3s", "4.3.4", "MIT",
        "https://cdn.jsdelivr.net/npm/@loaders.gl/i3s@4.3.4/dist/dist.min.js", "loaders-gl-i3s-4.3.4/dist.min.js",
    ),
    VendoredAsset(
        "@loaders.gl/i3s", "4.3.4", "MIT",
        "https://cdn.jsdelivr.net/npm/@loaders.gl/i3s@4.3.4/LICENSE", "loaders-gl-i3s-4.3.4/LICENSE", "license",
    ),
    VendoredAsset(
        "three", "0.188.0", "MIT",
        "https://cdn.jsdelivr.net/npm/three@0.188.0/build/three.module.js", "three-0.188.0/three.module.js",
    ),
    VendoredAsset(
        "three", "0.188.0", "MIT",
        "https://cdn.jsdelivr.net/npm/three@0.188.0/build/three.core.js", "three-0.188.0/three.core.js",
    ),
    VendoredAsset(
        "three", "0.188.0", "MIT",
        "https://cdn.jsdelivr.net/npm/three@0.188.0/examples/jsm/controls/OrbitControls.js",
        "three-0.188.0/addons/controls/OrbitControls.js",
    ),
    VendoredAsset(
        "three", "0.188.0", "MIT",
        "https://cdn.jsdelivr.net/npm/three@0.188.0/examples/jsm/loaders/GLTFLoader.js",
        "three-0.188.0/addons/loaders/GLTFLoader.js",
    ),
    VendoredAsset(
        "three", "0.188.0", "MIT",
        "https://cdn.jsdelivr.net/npm/three@0.188.0/examples/jsm/utils/BufferGeometryUtils.js",
        "three-0.188.0/addons/utils/BufferGeometryUtils.js",
    ),
    VendoredAsset(
        "three", "0.188.0", "MIT",
        "https://cdn.jsdelivr.net/npm/three@0.188.0/examples/jsm/utils/SkeletonUtils.js",
        "three-0.188.0/addons/utils/SkeletonUtils.js",
    ),
    VendoredAsset(
        "three", "0.188.0", "MIT",
        "https://cdn.jsdelivr.net/npm/three@0.188.0/examples/jsm/postprocessing/Pass.js",
        "three-0.188.0/addons/postprocessing/Pass.js",
    ),
    VendoredAsset(
        "three", "0.188.0", "MIT",
        "https://cdn.jsdelivr.net/npm/three@0.188.0/LICENSE", "three-0.188.0/LICENSE", "license",
    ),
    VendoredAsset(
        "@sparkjsdev/spark", "2.5.0", "MIT",
        "https://cdn.jsdelivr.net/npm/@sparkjsdev/spark@2.5.0/dist/spark.module.js", "spark-2.5.0/spark.module.js",
    ),
    VendoredAsset(
        "@sparkjsdev/spark", "2.5.0", "MIT",
        "https://cdn.jsdelivr.net/npm/@sparkjsdev/spark@2.5.0/LICENSE", "spark-2.5.0/LICENSE", "license",
    ),
)


def _sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _validated_asset_bytes(raw: bytes, asset: VendoredAsset) -> bytes:
    if not MIN_ASSET_BYTES <= len(raw) <= MAX_ASSET_BYTES:
        raise ValueError(f"{asset.dest}: implausible size {len(raw)} bytes from {asset.source_url}")
    if b"\x00" in raw:
        raise ValueError(f"{asset.dest}: NUL byte in text asset from {asset.source_url}")
    try:
        raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"{asset.dest}: not UTF-8 text from {asset.source_url}") from exc
    return raw


def download_asset(asset: VendoredAsset) -> bytes:
    req = urllib.request.Request(asset.source_url, headers={"User-Agent": USER_AGENT, "Accept-Encoding": "identity"})
    with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT_S) as resp:
        resp_url = resp.geturl()
        raw = resp.read(MAX_ASSET_BYTES + 1)
    if not resp_url.startswith("https://"):
        raise ValueError(f"{asset.dest}: non-HTTPS response URL {resp_url!r}")
    return _validated_asset_bytes(raw, asset)


def vendor_dest(asset: VendoredAsset) -> Path:
    dest = (VENDOR_DIR / asset.dest).resolve()
    if VENDOR_DIR.resolve() not in dest.parents:
        raise ValueError(f"{asset.dest}: destination escapes {VENDOR_DIR}")
    return dest


def build_manifest(records: list[dict[str, Any]]) -> dict[str, Any]:
    return {"schema_version": MANIFEST_SCHEMA_VERSION, "generated_by": "pipeline/vendor_viewer_assets.py", "assets": records}


def write_manifest(payload: dict[str, Any]) -> Path:
    VENDOR_DIR.mkdir(parents=True, exist_ok=True)
    dest = VENDOR_DIR / MANIFEST_NAME
    tmp = dest.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, dest)
    return dest


def vendor_all() -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    for asset in ASSETS:
        raw = download_asset(asset)
        dest = vendor_dest(asset)
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(dest.name + ".tmp")
        tmp.write_bytes(raw)
        os.replace(tmp, dest)
        records.append(
            {
                "file": asset.dest,
                "package": asset.package,
                "version": asset.version,
                "license": asset.license,
                "kind": asset.kind,
                "source_url": asset.source_url,
                "size_bytes": len(raw),
                "sha256": _sha256_hex(raw),
            }
        )
        print(f"vendored {asset.dest} ({len(raw):,} bytes, {asset.package} {asset.version}, {asset.license}{', license text' if asset.kind == 'license' else ''})")
    manifest = build_manifest(records)
    write_manifest(manifest)
    print(f"wrote {VENDOR_DIR / MANIFEST_NAME} with {len(records)} pinned asset(s)")
    return manifest


def check_vendor_integrity() -> list[str]:
    """Offline integrity check; returns a list of human-readable problems (empty means OK)."""
    problems: list[str] = []
    manifest_path = VENDOR_DIR / MANIFEST_NAME
    if not manifest_path.is_file():
        return [f"missing {manifest_path.relative_to(ROOT)}"]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != MANIFEST_SCHEMA_VERSION:
        problems.append(f"unsupported manifest schema_version {manifest.get('schema_version')!r}")
    entries = manifest.get("assets")
    if not isinstance(entries, list) or not entries:
        return problems + ["manifest has no assets"]

    expected_pins = {(a.dest, a.package, a.version, a.license, a.source_url, a.kind) for a in ASSETS}
    actual_pins = {
        (e.get("file"), e.get("package"), e.get("version"), e.get("license"), e.get("source_url"), e.get("kind", "library"))
        for e in entries
        if isinstance(e, dict)
    }
    if actual_pins != expected_pins:
        problems.append("viewer/vendor/manifest.json does not match pipeline.vendor_viewer_assets.ASSETS pins")

    seen: set[str] = set()
    for entry in entries:
        if not isinstance(entry, dict):
            problems.append(f"malformed manifest entry {entry!r}")
            continue
        rel = entry.get("file")
        if not isinstance(rel, str) or not rel:
            problems.append(f"manifest entry without file: {entry!r}")
            continue
        if rel in seen:
            problems.append(f"duplicate manifest entry {rel}")
        seen.add(rel)
        path = VENDOR_DIR / rel
        if not path.is_file():
            problems.append(f"missing vendored file viewer/vendor/{rel}")
            continue
        raw = path.read_bytes()
        if len(raw) != entry.get("size_bytes"):
            problems.append(f"size mismatch for viewer/vendor/{rel}")
        if _sha256_hex(raw) != entry.get("sha256"):
            problems.append(f"SHA-256 mismatch for viewer/vendor/{rel}")

    for stray in sorted(p.relative_to(VENDOR_DIR).as_posix() for p in VENDOR_DIR.rglob("*") if p.is_file()):
        if stray not in seen and stray not in NON_ASSET_NAMES:
            problems.append(f"untracked file in viewer/vendor/: {stray}")
    return problems


def main() -> int:
    ap = argparse.ArgumentParser(description="Vendor pinned viewer libraries into viewer/vendor/ (or verify them offline).")
    ap.add_argument("--check", action="store_true", help="Offline: verify vendored files + manifest instead of downloading.")
    args = ap.parse_args()
    if args.check:
        problems = check_vendor_integrity()
        for problem in problems:
            print(f"ERROR: {problem}")
        print("vendor check OK" if not problems else f"vendor check FAILED ({len(problems)} problem(s))")
        return 0 if not problems else 1
    vendor_all()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
