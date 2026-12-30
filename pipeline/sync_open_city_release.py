#!/usr/bin/env python3
"""Sync SHA-256-verified published Open City 3D release packs into viewer/data/open_city_v1/ for GitHub Pages.

Keeps binary GLB / CityJSON packs completely out of Git history:
  - config/published_open_city.json pins small JSON metadata, CC-BY-4.0 licensing,
    aerial/cadastral-only privacy status, and exact SHA-256 + size_bytes GitHub Release URLs.
  - At GitHub Pages deploy time (or local testing with --local-cache-dir), this module
    downloads the 5 viewer-required files (dataset_manifest.json, terrain.glb, buildings_lod2.glb,
    buildings_index.json, water_bridge.glb) from allowlisted GitHub Release hosts, verifies
    exact size + SHA-256 + GLB v2 headers + dataset_manifest cross-consistency in memory before
    touching the output directory, and writes each file atomically (.tmp + os.replace) into
    viewer/data/open_city_v1/ together with release_meta.json.
  - When active_release is null (before the first release is published), sync is a clean no-op
    (removing any previously synced owned files if present) so Pages deploys stay green.
  - Also provides --generate-entry to build a verified published_open_city.json entry directly
    from a local data/build/open_city_v1/ directory without hand-copying SHA-256 hashes.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import http.client
import json
import os
import struct
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from pipeline.validate_schemas import (
    load_validator,
    strict_json_loads,
    validate_manifest_semantics,
    validate_published_open_city_semantics,
)

ROOT = Path(__file__).resolve().parent.parent

ALLOWED_RELEASE_URL_PREFIX = "https://github.com/TheSpy/open-vilnius-3d/releases/download/"
ALLOWED_RELEASE_PAGE_PREFIX = "https://github.com/TheSpy/open-vilnius-3d/releases/tag/"
ALLOWED_REDIRECT_HOSTS = frozenset(
    {
        "github.com",
        "objects.githubusercontent.com",
        "release-assets.githubusercontent.com",
    }
)

CANONICAL_ASSET_FILENAMES: dict[str, str] = {
    "dataset_manifest_json": "dataset_manifest.json",
    "terrain_glb": "terrain.glb",
    "buildings_glb": "buildings_lod2.glb",
    "buildings_index_json": "buildings_index.json",
    "water_bridge_glb": "water_bridge.glb",
    "buildings_cityjson": "vilnius_buildings.city.json",
}

PAGES_SYNC_ASSET_KEYS: tuple[str, ...] = (
    "dataset_manifest_json",
    "terrain_glb",
    "buildings_glb",
    "buildings_index_json",
    "water_bridge_glb",
)

GLB_ASSET_KEYS: frozenset[str] = frozenset({"terrain_glb", "buildings_glb", "water_bridge_glb"})

MANIFEST_ASSET_KEYS: tuple[str, ...] = (
    "terrain_glb",
    "buildings_glb",
    "buildings_index_json",
    "water_bridge_glb",
    "buildings_cityjson",
)

OWNED_OUTPUT_FILENAMES: tuple[str, ...] = (
    "dataset_manifest.json",
    "terrain.glb",
    "buildings_lod2.glb",
    "buildings_index.json",
    "water_bridge.glb",
    "release_meta.json",
)

MAX_ASSET_BYTES = 50 * 1024 * 1024
MAX_TOTAL_PAGES_BYTES = 80 * 1024 * 1024
MANAGED_BY_MARKER = "pipeline.sync_open_city_release"


class _AllowlistedRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Allow GitHub Release redirects only to HTTPS allowlisted GitHub asset hosts."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        parsed = urllib.parse.urlparse(newurl)
        host = (parsed.hostname or "").lower()
        if parsed.scheme != "https" or host not in ALLOWED_REDIRECT_HOSTS:
            raise ValueError(f"Disallowed redirect target during release download: {parsed.scheme}://{host}")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _reject_dot_segments(url: str, field: str) -> None:
    parsed = urllib.parse.urlparse(url)
    segs = [urllib.parse.unquote(s) for s in parsed.path.split("/")]
    if any(s in (".", "..") or "\\" in s for s in segs):
        raise ValueError(f"{field} contains forbidden path segment: {url!r}.")


def _sha256_hex(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _verify_bytes_integrity(raw: bytes, expected_size: int, expected_sha: str, label: str) -> bytes:
    if len(raw) > expected_size:
        raise ValueError(f"Asset {label} exceeded declared size_bytes ({len(raw)} > {expected_size}).")
    if len(raw) < expected_size:
        raise ValueError(f"Asset {label} truncated: got {len(raw)} bytes, expected {expected_size}.")
    actual_sha = _sha256_hex(raw)
    if actual_sha != expected_sha:
        raise ValueError(f"Asset {label} SHA-256 mismatch: actual {actual_sha[:12]} != expected {expected_sha[:12]}.")
    return raw


def _verify_glb_header(raw: bytes, label: str) -> None:
    if len(raw) < 12:
        raise ValueError(f"GLB asset {label} is too short ({len(raw)} bytes).")
    magic, version, declared_len = struct.unpack("<4sII", raw[:12])
    if magic != b"glTF" or version != 2:
        raise ValueError(f"GLB asset {label} has invalid header (magic={magic!r}, version={version}).")
    if declared_len != len(raw):
        raise ValueError(
            f"GLB asset {label} header length ({declared_len}) != byte length ({len(raw)})."
        )


def validate_open_city_catalog(catalog: Any, source_label: str = "published_open_city.json") -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """Fail-closed schema + semantic + budget validation of config/published_open_city.json."""
    validator = load_validator("published_open_city.schema.json")
    schema_errors = [
        f"{e.message} (at {'/'.join(map(str, e.absolute_path)) or '<root>'})"
        for e in validator.iter_errors(catalog)
    ]
    if schema_errors:
        raise ValueError(f"{source_label} schema validation failed: {'; '.join(schema_errors)}")

    sem_errors = validate_published_open_city_semantics(catalog, Path(source_label))
    if sem_errors:
        raise ValueError(f"{source_label} semantic validation failed: {'; '.join(sem_errors)}")

    releases: list[dict[str, Any]] = catalog["releases"]
    by_tag: dict[str, dict[str, Any]] = {}
    for idx, rel in enumerate(releases):
        tag = rel["release_tag"]
        dt.date.fromisoformat(rel["published_at"])
        _reject_dot_segments(rel["release_url"], f"releases[{idx}].release_url")
        pages_total = 0
        for key, expected_fn in CANONICAL_ASSET_FILENAMES.items():
            asset = rel["assets"][key]
            _reject_dot_segments(asset["url"], f"releases[{idx}].assets.{key}.url")
            sz = int(asset["size_bytes"])
            if sz <= 0 or sz > MAX_ASSET_BYTES:
                raise ValueError(
                    f"releases[{idx}].assets.{key}.size_bytes ({sz}) outside (0, {MAX_ASSET_BYTES}]."
                )
            if key in PAGES_SYNC_ASSET_KEYS:
                pages_total += sz
            if asset["filename"] != expected_fn:
                raise ValueError(
                    f"releases[{idx}].assets.{key}.filename must equal {expected_fn!r}, got {asset['filename']!r}."
                )
        if pages_total > MAX_TOTAL_PAGES_BYTES:
            raise ValueError(
                f"Release {tag!r} Pages sync total ({pages_total} bytes) exceeds budget ({MAX_TOTAL_PAGES_BYTES} bytes)."
            )
        by_tag[tag] = rel

    active_tag = catalog.get("active_release")
    if active_tag is None:
        return None, releases
    return by_tag[active_tag], releases


def _fetch_verified_asset(
    asset: dict[str, Any],
    *,
    local_cache_dir: Path | None = None,
    timeout: int = 120,
    max_attempts: int = 3,
    retry_delay_sec: float = 1.0,
) -> bytes:
    expected_sha = str(asset["sha256"])
    expected_size = int(asset["size_bytes"])
    url = str(asset["url"])
    fname = str(asset["filename"])

    if local_cache_dir is not None:
        cache_root = local_cache_dir.resolve()
        cached = (cache_root / fname).resolve()
        if cached.is_relative_to(cache_root) and cached.is_file():
            return _verify_bytes_integrity(cached.read_bytes(), expected_size, expected_sha, fname)

    if not url.startswith(ALLOWED_RELEASE_URL_PREFIX):
        raise ValueError(f"Refusing to fetch non-allowlisted URL: {url}")

    opener = urllib.request.build_opener(_AllowlistedRedirectHandler)
    req = urllib.request.Request(url, headers={"User-Agent": "open-vilnius-3d-open-city-sync/1.0"})

    last_net_err: Exception | None = None
    for attempt in range(1, max(1, max_attempts) + 1):
        try:
            buf = bytearray()
            with opener.open(req, timeout=timeout) as resp:
                while True:
                    chunk = resp.read(1 << 16)
                    if not chunk:
                        break
                    if len(buf) + len(chunk) > expected_size:
                        raise ValueError(f"Asset {fname} exceeded declared size_bytes ({expected_size}).")
                    buf.extend(chunk)
            if len(buf) < expected_size:
                trunc_err = ValueError(f"Asset {fname} truncated: got {len(buf)} bytes, expected {expected_size}.")
                if attempt >= max_attempts:
                    raise trunc_err
                last_net_err = trunc_err
            else:
                return _verify_bytes_integrity(bytes(buf), expected_size, expected_sha, fname)
        except urllib.error.HTTPError as exc:
            if exc.code < 500 or attempt >= max_attempts:
                raise
            last_net_err = exc
        except (urllib.error.URLError, http.client.IncompleteRead, TimeoutError, OSError) as exc:
            if attempt >= max_attempts:
                raise
            last_net_err = exc
        if retry_delay_sec > 0:
            time.sleep(retry_delay_sec * attempt)

    raise RuntimeError(f"Failed to download {fname} after {max_attempts} attempts: {last_net_err}")


def _validate_synced_payloads(release: dict[str, Any], payloads: dict[str, bytes]) -> dict[str, Any]:
    """Cross-verify dataset_manifest.json, GLB headers, and buildings_index.json against catalog pins."""
    manifest_raw = payloads["dataset_manifest_json"]
    manifest = strict_json_loads(manifest_raw.decode("utf-8"))

    manifest_validator = load_validator("dataset_manifest.schema.json")
    m_errors = [
        f"{e.message} (at {'/'.join(map(str, e.absolute_path)) or '<root>'})"
        for e in manifest_validator.iter_errors(manifest)
    ]
    m_errors.extend(validate_manifest_semantics(manifest, Path("dataset_manifest.json")))
    if m_errors:
        raise ValueError(f"Downloaded dataset_manifest.json failed validation: {'; '.join(m_errors)}")

    for fld in ("dataset_id", "dataset_version", "tile_id", "license"):
        if manifest.get(fld) != release.get(fld):
            raise ValueError(
                f"dataset_manifest.json {fld} ({manifest.get(fld)!r}) != catalog release {fld} ({release.get(fld)!r})."
            )
    if manifest.get("privacy_status", {}).get("gdpr_clearance") != release.get("privacy_status"):
        raise ValueError(
            "dataset_manifest.json privacy_status.gdpr_clearance disagrees with catalog privacy_status."
        )

    # Every asset entry inside dataset_manifest.json must match the SHA-256-pinned release catalog
    for key in MANIFEST_ASSET_KEYS:
        m_asset = manifest["assets"][key]
        c_asset = release["assets"][key]
        if m_asset.get("path") != c_asset["filename"]:
            raise ValueError(
                f"dataset_manifest.json assets.{key}.path ({m_asset.get('path')!r}) != {c_asset['filename']!r}."
            )
        if m_asset.get("sha256") != c_asset["sha256"]:
            raise ValueError(
                f"dataset_manifest.json assets.{key}.sha256 disagrees with catalog pin."
            )
        if int(m_asset.get("size_bytes", -1)) != int(c_asset["size_bytes"]):
            raise ValueError(
                f"dataset_manifest.json assets.{key}.size_bytes disagrees with catalog pin."
            )

    for glb_key in GLB_ASSET_KEYS:
        _verify_glb_header(payloads[glb_key], CANONICAL_ASSET_FILENAMES[glb_key])

    bidx = strict_json_loads(payloads["buildings_index_json"].decode("utf-8"))
    if not isinstance(bidx, dict) or not isinstance(bidx.get("buildings"), list):
        raise ValueError("buildings_index.json must be a JSON object with a 'buildings' array.")
    expected_bldg_count = int(manifest["building_inventory"]["total_buildings"])
    if len(bidx["buildings"]) != expected_bldg_count or bidx.get("building_count") != expected_bldg_count:
        raise ValueError(
            f"buildings_index.json count ({len(bidx['buildings'])} / {bidx.get('building_count')}) "
            f"!= manifest total_buildings ({expected_bldg_count})."
        )

    return manifest


def _owned_lexical_path(out_root: Path, fname: str) -> Path:
    """Return a canonical lexical child path under out_root without following leaf symlinks."""
    if fname not in OWNED_OUTPUT_FILENAMES or "/" in fname or "\\" in fname or fname in (".", ".."):
        raise ValueError(f"Unsafe managed filename: {fname!r}")
    dest = out_root / fname
    if dest.parent != out_root:
        raise ValueError(f"Unsafe output filename escapes out_dir: {fname!r}")
    return dest


def _preflight_managed_destinations(out_root: Path) -> None:
    """Fail closed before any write if any managed leaf path (or its .tmp) is a symlink or non-regular entry."""
    for fname in OWNED_OUTPUT_FILENAMES:
        dest = _owned_lexical_path(out_root, fname)
        if dest.is_symlink():
            raise ValueError(f"Refusing to write through symlinked managed path: {dest.name}")
        if dest.exists() and not dest.is_file():
            raise ValueError(f"Refusing to overwrite non-regular managed path: {dest.name}")
        tmp = dest.with_name(dest.name + ".tmp")
        if tmp.is_symlink():
            raise ValueError(f"Refusing to write through symlinked temp path: {tmp.name}")
        if tmp.exists() and not tmp.is_file():
            raise ValueError(f"Refusing to overwrite non-regular temp path: {tmp.name}")


def _atomic_write_bytes(dest: Path, raw: bytes) -> None:
    if dest.is_symlink():
        raise ValueError(f"Refusing to write through symlinked path: {dest.name}")
    tmp = dest.with_name(dest.name + ".tmp")
    if tmp.is_symlink():
        raise ValueError(f"Refusing to write through symlinked temp path: {tmp.name}")
    tmp.write_bytes(raw)
    os.replace(tmp, dest)


def _cleanup_owned_outputs(out_dir: Path) -> list[str]:
    """Remove only known regular files created by a previous sync_open_city_release run (never follow symlinks)."""
    removed: list[str] = []
    if not out_dir.is_dir():
        return removed
    out_root = out_dir.resolve()
    meta_path = _owned_lexical_path(out_root, "release_meta.json")
    if meta_path.is_symlink() or not meta_path.is_file():
        return removed
    try:
        meta = strict_json_loads(meta_path.read_text(encoding="utf-8"))
    except (ValueError, OSError):
        return removed
    if not isinstance(meta, dict) or meta.get("managed_by") != MANAGED_BY_MARKER:
        return removed

    for fname in OWNED_OUTPUT_FILENAMES:
        p = _owned_lexical_path(out_root, fname)
        if not p.is_symlink() and p.is_file():
            p.unlink()
            removed.append(fname)
    return removed


def sync_open_city_release(
    catalog_path: Path,
    out_dir: Path,
    *,
    local_cache_dir: Path | None = None,
) -> dict[str, Any]:
    """Download, SHA-256-verify, cross-check, and stage the active Open City release into out_dir."""
    catalog = strict_json_loads(catalog_path.read_text(encoding="utf-8"))
    active_release, _ = validate_open_city_catalog(catalog, source_label=str(catalog_path))

    if active_release is None:
        removed = _cleanup_owned_outputs(out_dir)
        return {
            "synced": False,
            "active_release": None,
            "removed_stale_files": removed,
        }

    # Fetch and validate ALL 5 viewer files completely BEFORE mutating out_dir
    payloads: dict[str, bytes] = {}
    for key in PAGES_SYNC_ASSET_KEYS:
        payloads[key] = _fetch_verified_asset(
            active_release["assets"][key],
            local_cache_dir=local_cache_dir,
        )
    _validate_synced_payloads(active_release, payloads)

    out_dir.mkdir(parents=True, exist_ok=True)
    out_root = out_dir.resolve()
    # Preflight all managed filenames lexically before touching any file on disk
    _preflight_managed_destinations(out_root)

    synced_files: list[str] = []
    for key in PAGES_SYNC_ASSET_KEYS:
        fname = CANONICAL_ASSET_FILENAMES[key]
        dest = _owned_lexical_path(out_root, fname)
        _atomic_write_bytes(dest, payloads[key])
        synced_files.append(fname)

    release_meta = {
        "schema_version": "1.0.0",
        "managed_by": MANAGED_BY_MARKER,
        "release_tag": active_release["release_tag"],
        "release_url": active_release["release_url"],
        "dataset_id": active_release["dataset_id"],
        "dataset_version": active_release["dataset_version"],
        "tile_id": active_release["tile_id"],
        "license": active_release["license"],
        "published_at": active_release["published_at"],
        "privacy_status": active_release["privacy_status"],
        "synced_files": synced_files,
        "download_assets": {
            key: {
                "filename": active_release["assets"][key]["filename"],
                "url": active_release["assets"][key]["url"],
                "sha256": active_release["assets"][key]["sha256"],
                "size_bytes": active_release["assets"][key]["size_bytes"],
                "synced_to_pages": key in PAGES_SYNC_ASSET_KEYS,
            }
            for key in CANONICAL_ASSET_FILENAMES
        },
    }
    _atomic_write_bytes(
        _owned_lexical_path(out_root, "release_meta.json"),
        (json.dumps(release_meta, indent=2) + "\n").encode("utf-8"),
    )

    return {
        "synced": True,
        "active_release": active_release["release_tag"],
        "synced_files": synced_files,
        "total_bytes": sum(len(raw) for raw in payloads.values()),
        "release_meta": release_meta,
    }


def build_catalog_from_build_dir(
    build_dir: Path,
    *,
    release_tag: str,
    published_at: str,
    notes: str | None = None,
    existing_catalog: dict[str, Any] | None = None,
    overwrite_existing: bool = False,
) -> dict[str, Any]:
    """Build a verified published_open_city.json catalog from a local data/build/open_city_v1/ build."""
    base = build_dir.resolve()
    if not base.is_dir():
        raise FileNotFoundError(f"Open-city build directory does not exist: {base}")

    payloads: dict[str, bytes] = {}
    assets_obj: dict[str, dict[str, Any]] = {}
    for key, fname in CANONICAL_ASSET_FILENAMES.items():
        p = (base / fname).resolve()
        if not p.is_relative_to(base) or not p.is_file():
            raise FileNotFoundError(f"Missing required open-city build file inside {base}: {fname}")
        raw = p.read_bytes()
        payloads[key] = raw
        assets_obj[key] = {
            "filename": fname,
            "url": f"{ALLOWED_RELEASE_URL_PREFIX}{release_tag}/{fname}",
            "sha256": _sha256_hex(raw),
            "size_bytes": len(raw),
        }

    manifest = strict_json_loads(payloads["dataset_manifest_json"].decode("utf-8"))
    entry: dict[str, Any] = {
        "release_tag": release_tag,
        "release_url": f"{ALLOWED_RELEASE_PAGE_PREFIX}{release_tag}",
        "dataset_id": manifest["dataset_id"],
        "dataset_version": manifest["dataset_version"],
        "tile_id": manifest["tile_id"],
        "license": manifest["license"],
        "published_at": published_at,
        "privacy_status": manifest["privacy_status"]["gdpr_clearance"],
        "assets": assets_obj,
    }
    if notes:
        entry["notes"] = notes

    # Cross-validate the generated entry against the exact sync invariants before emitting
    _validate_synced_payloads(entry, payloads)

    prior_releases = []
    if existing_catalog is not None:
        _, existing_list = validate_open_city_catalog(existing_catalog, source_label="existing_catalog")
        if any(r["release_tag"] == release_tag for r in existing_list) and not overwrite_existing:
            raise ValueError(
                f"Release tag {release_tag!r} already exists in catalog (pass --overwrite-existing to replace pins)."
            )
        prior_releases = [r for r in existing_list if r["release_tag"] != release_tag]

    catalog = {
        "schema_version": "1.0.0",
        "active_release": release_tag,
        "releases": prior_releases + [entry],
    }
    validate_open_city_catalog(catalog, source_label="generated_catalog")
    return catalog


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Sync SHA-256-verified published Open City 3D release assets (or generate a catalog entry)."
    )
    ap.add_argument("--catalog", type=Path, default=ROOT / "config" / "published_open_city.json")
    ap.add_argument("--out", type=Path, default=ROOT / "viewer" / "data" / "open_city_v1")
    ap.add_argument(
        "--local-cache-dir",
        type=Path,
        default=None,
        help="Optional local directory (e.g. data/build/open_city_v1) checked before downloading from GitHub Releases.",
    )
    ap.add_argument(
        "--generate-entry",
        action="store_true",
        help="Generate a validated published_open_city.json catalog from --build-dir instead of syncing.",
    )
    ap.add_argument("--build-dir", type=Path, default=ROOT / "data" / "build" / "open_city_v1")
    ap.add_argument("--release-tag", default=None, help="GitHub Release tag (e.g. open-city-v2026.1) for --generate-entry.")
    ap.add_argument("--published-at", default=dt.date.today().isoformat(), help="ISO date YYYY-MM-DD for --generate-entry.")
    ap.add_argument("--notes", default=None, help="Optional release notes summary for --generate-entry.")
    ap.add_argument(
        "--overwrite-existing",
        action="store_true",
        help="Allow --generate-entry to replace pins for an existing release_tag.",
    )
    ap.add_argument(
        "--write-catalog",
        type=Path,
        default=None,
        help="Optional output path when using --generate-entry (prints JSON to stdout if omitted).",
    )
    args = ap.parse_args()

    if args.generate_entry:
        if not args.release_tag:
            ap.error("--generate-entry requires --release-tag (e.g. open-city-v2026.1).")
        existing = strict_json_loads(args.catalog.read_text(encoding="utf-8")) if args.catalog.is_file() else None
        catalog = build_catalog_from_build_dir(
            args.build_dir,
            release_tag=args.release_tag,
            published_at=args.published_at,
            notes=args.notes,
            existing_catalog=existing,
            overwrite_existing=args.overwrite_existing,
        )
        rendered = json.dumps(catalog, indent=2) + "\n"
        if args.write_catalog is not None:
            _atomic_write_bytes(args.write_catalog, rendered.encode("utf-8"))
            print(f"Wrote validated open-city release catalog to {args.write_catalog} (active={args.release_tag})")
        else:
            print(rendered, end="")
        return 0

    res = sync_open_city_release(args.catalog, args.out, local_cache_dir=args.local_cache_dir)
    if not res["synced"]:
        print("No active open-city release configured; skipping viewer/data/open_city_v1 sync.")
        return 0
    print(
        f"Synced open-city release {res['active_release']} ({len(res['synced_files'])} files, "
        f"{res['total_bytes'] / 1e6:.2f} MB) -> {args.out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
