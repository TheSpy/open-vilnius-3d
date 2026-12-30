"""Tests for Slice 3: SHA-256-pinned Open City GitHub Release catalog, Pages sync, and city.html fallback."""
from __future__ import annotations

import copy
import hashlib
import http.client
import io
import json
import shutil
import struct
import subprocess
import urllib.error
import urllib.request
from pathlib import Path

import pytest

import pipeline.sync_open_city_release as sync_mod
from pipeline.sync_open_city_release import (
    CANONICAL_ASSET_FILENAMES,
    MAX_ASSET_BYTES,
    PAGES_SYNC_ASSET_KEYS,
    _AllowlistedRedirectHandler,
    build_catalog_from_build_dir,
    sync_open_city_release,
    validate_open_city_catalog,
)
from pipeline.validate_schemas import strict_json_loads, validate_json_file

ROOT = Path(__file__).resolve().parent.parent


def _make_minimal_glb_bytes() -> bytes:
    """Return a structurally valid minimal GLB 2.0 binary with matching header length."""
    json_chunk = b'{"asset":{"version":"2.0"}} '
    assert len(json_chunk) % 4 == 0
    total_len = 12 + 8 + len(json_chunk)
    header = struct.pack("<4sII", b"glTF", 2, total_len)
    chunk_hdr = struct.pack("<I4s", len(json_chunk), b"JSON")
    return header + chunk_hdr + json_chunk


def _create_synthetic_open_city_build(build_dir: Path) -> Path:
    build_dir.mkdir(parents=True, exist_ok=True)
    glb_bytes = _make_minimal_glb_bytes()
    (build_dir / "terrain.glb").write_bytes(glb_bytes)
    (build_dir / "buildings_lod2.glb").write_bytes(glb_bytes)
    (build_dir / "water_bridge.glb").write_bytes(glb_bytes)

    bidx = {
        "schema_version": "1.0.0",
        "building_count": 2,
        "buildings": [
            {"building_id": "grpk:1", "bbox_gltf_enu": [0, 0, 0, 10, 12, 10]},
            {"building_id": "grpk:2", "bbox_gltf_enu": [20, 0, 0, 30, 15, 10]},
        ],
    }
    bidx_bytes = (json.dumps(bidx, indent=2) + "\n").encode("utf-8")
    (build_dir / "buildings_index.json").write_bytes(bidx_bytes)

    cityjson = {
        "type": "CityJSON",
        "version": "2.0",
        "CityObjects": {"grpk:1": {"type": "Building"}, "grpk:2": {"type": "Building"}},
        "vertices": [],
    }
    cj_bytes = (json.dumps(cityjson) + "\n").encode("utf-8")
    (build_dir / "vilnius_buildings.city.json").write_bytes(cj_bytes)

    def _meta(fname: str, raw: bytes) -> tuple[str, int]:
        return hashlib.sha256(raw).hexdigest(), len(raw)

    t_sha, t_sz = _meta("terrain.glb", glb_bytes)
    b_sha, b_sz = _meta("buildings_lod2.glb", glb_bytes)
    i_sha, i_sz = _meta("buildings_index.json", bidx_bytes)
    w_sha, w_sz = _meta("water_bridge.glb", glb_bytes)
    c_sha, c_sz = _meta("vilnius_buildings.city.json", cj_bytes)

    manifest = {
        "schema_version": "1.0.0",
        "dataset_id": "vilnius_open_city_pilot_v1",
        "dataset_version": "v2026.1",
        "tile_id": "vilnius_582_6062",
        "license": "CC-BY-4.0",
        "generated_at": "2026-12-30T18:00:00Z",
        "coordinate_system": {
            "horizontal_crs": "EPSG:3346",
            "vertical_crs": "EPSG:9666",
            "vertical_datum": "LAS07",
            "geographic_crs": "EPSG:4326",
            "units": "metre",
            "origin_epsg3346_en": [582554.531, 6062143.97],
            "origin_wgs84": [25.28044, 54.688947],
            "origin_las07_m": 100.0,
            "axis_convention": "gltf_yup_right_handed_epsg3346_local",
            "epsg3346_las07_to_gltf_4x4": [1, 0, 0, -582554.531, 0, 0, 1, -100, 0, -1, 0, 6062143.97, 0, 0, 0, 1],
            "bbox_epsg3346_en": [581800.0, 6061500.0, 583200.0, 6063000.0],
            "elevation_range_las07_m": [84.26, 233.96],
            "vertical_transform_note": "LAS07 orthometric metres.",
        },
        "building_inventory": {
            "total_buildings": 2,
            "lod22_measured_lidar": 2,
            "lod22_lidar_mesh_terrain_ground": 0,
            "lod12_measured_lidar": 0,
            "lod12_inferred_rc_use": 0,
            "measured_height_count": 2,
            "inferred_height_count": 0,
        },
        "assets": {
            "terrain_glb": {
                "path": "terrain.glb",
                "format": "glb_2_0",
                "sha256": t_sha,
                "size_bytes": t_sz,
                "provenance": "measured_with_gap_fill",
                "vertex_count": 4,
                "triangle_count": 2,
                "node_count": 1,
                "grid_spacing_m": 4.0,
            },
            "buildings_glb": {
                "path": "buildings_lod2.glb",
                "format": "glb_2_0",
                "sha256": b_sha,
                "size_bytes": b_sz,
                "provenance": "measured",
                "vertex_count": 8,
                "triangle_count": 4,
                "node_count": 1,
                "feature_count": 2,
            },
            "buildings_index_json": {
                "path": "buildings_index.json",
                "format": "json",
                "sha256": i_sha,
                "size_bytes": i_sz,
                "provenance": "measured",
                "feature_count": 2,
            },
            "buildings_cityjson": {
                "path": "vilnius_buildings.city.json",
                "format": "cityjson_2_0",
                "sha256": c_sha,
                "size_bytes": c_sz,
                "provenance": "measured",
                "feature_count": 2,
            },
            "water_bridge_glb": {
                "path": "water_bridge.glb",
                "format": "glb_2_0",
                "sha256": w_sha,
                "size_bytes": w_sz,
                "provenance": "derived_with_authored_bridge",
                "vertex_count": 4,
                "triangle_count": 2,
                "node_count": 2,
            },
        },
        "attributions": [
            {
                "dataset": "Lidar_DR_LT",
                "provider": "© Nacionalinė žemės tarnyba prie Aplinkos ministerijos, 2025",
                "license": "CC-BY-4.0",
                "source_url": "https://www.geoportal.lt/geoportal/",
            },
            {
                "dataset": "GRPK Building Footprints",
                "provider": "© Lietuvos Respublikos aplinkos ministerija / SSVA via geoportal.lt",
                "license": "CC-BY-4.0",
                "source_url": "https://www.inspire-geoportal.lt/geoserver/bu/wfs",
            },
        ],
        "privacy_status": {
            "contains_street_imagery": False,
            "gdpr_clearance": "not_applicable_aerial_cadastral_only",
        },
    }
    (build_dir / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return build_dir


def test_committed_catalog_example_schema_and_fail_closed_validation(tmp_path: Path) -> None:
    # 1. Committed config/published_open_city.json and example must both pass strict schema validation
    assert validate_json_file(ROOT / "config" / "published_open_city.json", "published_open_city.schema.json") == []
    assert validate_json_file(ROOT / "examples" / "sample_published_open_city.json", "published_open_city.schema.json") == []

    real_cat = strict_json_loads((ROOT / "config" / "published_open_city.json").read_text(encoding="utf-8"))
    active, _ = validate_open_city_catalog(real_cat)
    # Before open-city-v2026.1 is published, active_release is null and sync must be a clean no-op
    if active is None:
        res = sync_open_city_release(ROOT / "config" / "published_open_city.json", tmp_path / "out")
        assert res["synced"] is False
        assert res["active_release"] is None

    # 2. Fail-closed validation checks on tampered catalog variants
    sample = strict_json_loads((ROOT / "examples" / "sample_published_open_city.json").read_text(encoding="utf-8"))
    active_sample, _ = validate_open_city_catalog(sample)
    assert active_sample is not None and active_sample["release_tag"] == "open-city-v2026.1"

    def _mut(fn):
        obj = copy.deepcopy(sample)
        fn(obj)
        return obj

    bad_cases = [
        ("bad_license", _mut(lambda c: c["releases"][0].__setitem__("license", "CC-BY-SA-4.0"))),
        ("bad_privacy", _mut(lambda c: c["releases"][0].__setitem__("privacy_status", "street_imagery"))),
        ("ssrf_url", _mut(lambda c: c["releases"][0]["assets"]["terrain_glb"].__setitem__("url", "https://evil.example/terrain.glb"))),
        ("wrong_tag_url", _mut(lambda c: c["releases"][0]["assets"]["terrain_glb"].__setitem__("url", "https://github.com/TheSpy/open-vilnius-3d/releases/download/other-tag/terrain.glb"))),
        ("bad_filename", _mut(lambda c: c["releases"][0]["assets"]["terrain_glb"].__setitem__("filename", "evil.glb"))),
        ("bad_sha", _mut(lambda c: c["releases"][0]["assets"]["terrain_glb"].__setitem__("sha256", "not-a-sha"))),
        ("oversize_asset", _mut(lambda c: c["releases"][0]["assets"]["terrain_glb"].__setitem__("size_bytes", MAX_ASSET_BYTES + 1))),
        ("oversize_total", _mut(lambda c: (
            c["releases"][0]["assets"]["terrain_glb"].__setitem__("size_bytes", 45 * 1024 * 1024),
            c["releases"][0]["assets"]["buildings_glb"].__setitem__("size_bytes", 45 * 1024 * 1024),
        ))),
        ("dangling_active", _mut(lambda c: c.__setitem__("active_release", "nonexistent-v9"))),
        ("dup_tag", _mut(lambda c: c["releases"].append(copy.deepcopy(c["releases"][0])))),
    ]
    for label, broken in bad_cases:
        with pytest.raises(ValueError, match=r".+"):
            validate_open_city_catalog(broken, source_label=label)

    # 3. Redirect handler allowlist check
    handler = _AllowlistedRedirectHandler()
    dummy_req = urllib.request.Request("https://github.com/TheSpy/open-vilnius-3d/releases/download/open-city-v2026.1/terrain.glb")
    allowed = handler.redirect_request(
        dummy_req, None, 302, "Found", {},
        "https://release-assets.githubusercontent.com/github-production-release-asset/12345",
    )
    assert allowed is not None and allowed.full_url.startswith("https://release-assets.githubusercontent.com/")
    with pytest.raises(ValueError, match="Disallowed redirect"):
        handler.redirect_request(dummy_req, None, 302, "Found", {}, "https://evil.example/terrain.glb")
    with pytest.raises(ValueError, match="Disallowed redirect"):
        handler.redirect_request(dummy_req, None, 302, "Found", {}, "http://release-assets.githubusercontent.com/a")


def test_build_catalog_and_offline_sync_integrity_and_owned_cleanup(tmp_path: Path) -> None:
    build_dir = _create_synthetic_open_city_build(tmp_path / "build")
    catalog = build_catalog_from_build_dir(
        build_dir,
        release_tag="open-city-v2026.1",
        published_at="2026-12-30",
        notes="Test release",
    )
    cat_path = tmp_path / "published_open_city.json"
    cat_path.write_text(json.dumps(catalog, indent=2) + "\n", encoding="utf-8")
    assert validate_json_file(cat_path, "published_open_city.schema.json") == []

    # Sync offline using local_cache_dir = build_dir
    out_dir = tmp_path / "viewer_open_city"
    out_dir.mkdir()
    unrelated = out_dir / "keep_me.txt"
    unrelated.write_text("unrelated file must survive cleanup\n", encoding="utf-8")

    res = sync_open_city_release(cat_path, out_dir, local_cache_dir=build_dir)
    assert res["synced"] is True
    assert res["active_release"] == "open-city-v2026.1"
    for key in PAGES_SYNC_ASSET_KEYS:
        assert (out_dir / CANONICAL_ASSET_FILENAMES[key]).is_file()
    # CityJSON is pinned in download_assets for GitHub Release downloads, NOT copied into Pages static output
    assert not (out_dir / "vilnius_buildings.city.json").exists()
    meta = strict_json_loads((out_dir / "release_meta.json").read_text(encoding="utf-8"))
    assert meta["download_assets"]["buildings_cityjson"]["synced_to_pages"] is False
    assert meta["download_assets"]["terrain_glb"]["synced_to_pages"] is True

    # Tampering a cached GLB must fail closed WITHOUT corrupting existing out_dir
    bad_cache = tmp_path / "bad_cache"
    shutil.copytree(build_dir, bad_cache)
    (bad_cache / "terrain.glb").write_bytes(b"X" * len(_make_minimal_glb_bytes()))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        sync_open_city_release(cat_path, out_dir, local_cache_dir=bad_cache)
    # Existing valid terrain.glb in out_dir remains intact!
    assert (out_dir / "terrain.glb").read_bytes().startswith(b"glTF")

    # Bad GLB magic with matching catalog & manifest SHA-256 must ALSO fail closed
    bad_glb_dir = tmp_path / "bad_glb_build"
    shutil.copytree(build_dir, bad_glb_dir)
    bad_glb = b"NOTG" + b"\x00" * 36
    (bad_glb_dir / "water_bridge.glb").write_bytes(bad_glb)
    m_obj = strict_json_loads((bad_glb_dir / "dataset_manifest.json").read_text(encoding="utf-8"))
    m_obj["assets"]["water_bridge_glb"]["sha256"] = hashlib.sha256(bad_glb).hexdigest()
    m_obj["assets"]["water_bridge_glb"]["size_bytes"] = len(bad_glb)
    (bad_glb_dir / "dataset_manifest.json").write_text(json.dumps(m_obj), encoding="utf-8")
    with pytest.raises(ValueError, match="invalid header"):
        build_catalog_from_build_dir(bad_glb_dir, release_tag="open-city-v2026.1", published_at="2026-12-30")

    # Overwriting an existing release_tag must require overwrite_existing=True
    with pytest.raises(ValueError, match="already exists"):
        build_catalog_from_build_dir(
            build_dir,
            release_tag="open-city-v2026.1",
            published_at="2026-12-30",
            existing_catalog=catalog,
        )
    replaced = build_catalog_from_build_dir(
        build_dir,
        release_tag="open-city-v2026.1",
        published_at="2026-12-30",
        existing_catalog=catalog,
        overwrite_existing=True,
    )
    assert replaced["active_release"] == "open-city-v2026.1"

    # Switching active_release -> null cleans ONLY owned generated files and preserves unrelated files
    empty_cat = tmp_path / "empty_cat.json"
    empty_cat.write_text('{"schema_version":"1.0.0","active_release":null,"releases":[]}\n', encoding="utf-8")
    clean_res = sync_open_city_release(empty_cat, out_dir)
    assert clean_res["synced"] is False
    assert set(clean_res["removed_stale_files"]) >= {"dataset_manifest.json", "terrain.glb", "release_meta.json"}
    assert unrelated.is_file() and unrelated.read_text(encoding="utf-8") == "unrelated file must survive cleanup\n"


def test_network_download_streaming_retries_truncation_oversize_and_404(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise the network branch of _fetch_verified_asset (local_cache_dir=None) used by GitHub Pages."""
    build_dir = _create_synthetic_open_city_build(tmp_path / "build")
    catalog = build_catalog_from_build_dir(
        build_dir,
        release_tag="open-city-v2026.1",
        published_at="2026-12-30",
    )
    cat_path = tmp_path / "published_open_city.json"
    cat_path.write_text(json.dumps(catalog, indent=2) + "\n", encoding="utf-8")
    monkeypatch.setattr(sync_mod.time, "sleep", lambda _s: None)

    url_to_bytes = {
        catalog["releases"][0]["assets"][k]["url"]: (build_dir / CANONICAL_ASSET_FILENAMES[k]).read_bytes()
        for k in PAGES_SYNC_ASSET_KEYS
    }

    class _ChunkedResponse:
        def __init__(self, payload: bytes, chunk_size: int = 11) -> None:
            self._buf = io.BytesIO(payload)
            self._chunk_size = chunk_size

        def read(self, n: int = -1) -> bytes:
            return self._buf.read(min(n, self._chunk_size) if n > 0 else self._chunk_size)

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

    # (a) Full multi-chunk streaming download with local_cache_dir=None + 5xx & URLError retries on terrain.glb
    terrain_url = catalog["releases"][0]["assets"]["terrain_glb"]["url"]
    attempts: dict[str, int] = {}

    class _RetryOpener:
        def open(self, req: urllib.request.Request, timeout: int = 120):
            url = req.full_url
            attempts[url] = attempts.get(url, 0) + 1
            if url == terrain_url and attempts[url] == 1:
                raise urllib.error.HTTPError(url, 503, "Service Unavailable", {}, None)
            if url == terrain_url and attempts[url] == 2:
                raise urllib.error.URLError("transient reset")
            return _ChunkedResponse(url_to_bytes[url], chunk_size=13)

    monkeypatch.setattr(urllib.request, "build_opener", lambda *handlers: _RetryOpener())
    out_dir = tmp_path / "pages_out"
    res = sync_open_city_release(cat_path, out_dir, local_cache_dir=None)
    assert res["synced"] is True
    assert attempts[terrain_url] == 3
    for key in PAGES_SYNC_ASSET_KEYS:
        assert (out_dir / CANONICAL_ASSET_FILENAMES[key]).read_bytes() == url_to_bytes[
            catalog["releases"][0]["assets"][key]["url"]
        ]
    assert (out_dir / "release_meta.json").is_file()
    orig_terrain = (out_dir / "terrain.glb").read_bytes()

    # (b) Mid-stream oversize aborts and leaves existing out_dir unchanged
    class _OversizeOpener:
        def open(self, req: urllib.request.Request, timeout: int = 120):
            raw = url_to_bytes[req.full_url]
            if req.full_url == terrain_url:
                return _ChunkedResponse(raw + b"EXTRA_BYTES", chunk_size=7)
            return _ChunkedResponse(raw, chunk_size=13)

    monkeypatch.setattr(urllib.request, "build_opener", lambda *handlers: _OversizeOpener())
    with pytest.raises(ValueError, match="exceeded declared size_bytes"):
        sync_open_city_release(cat_path, out_dir, local_cache_dir=None)
    assert (out_dir / "terrain.glb").read_bytes() == orig_terrain

    # (c) Truncated stream retries up to max_attempts, then raises and leaves out_dir unchanged
    trunc_calls = {"n": 0}

    class _TruncatedOpener:
        def open(self, req: urllib.request.Request, timeout: int = 120):
            raw = url_to_bytes[req.full_url]
            if req.full_url == terrain_url:
                trunc_calls["n"] += 1
                return _ChunkedResponse(raw[:-5], chunk_size=7)
            return _ChunkedResponse(raw, chunk_size=13)

    monkeypatch.setattr(urllib.request, "build_opener", lambda *handlers: _TruncatedOpener())
    with pytest.raises(ValueError, match="truncated"):
        sync_open_city_release(cat_path, out_dir, local_cache_dir=None)
    assert trunc_calls["n"] == 3
    assert (out_dir / "terrain.glb").read_bytes() == orig_terrain

    # (d) http.client.IncompleteRead during chunked read is retried and recovers cleanly
    inc_calls = {"n": 0}

    class _IncompleteReadResp:
        def read(self, _n: int = -1) -> bytes:
            raise http.client.IncompleteRead(b"partial")

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

    class _IncompleteOpener:
        def open(self, req: urllib.request.Request, timeout: int = 120):
            if req.full_url == terrain_url:
                inc_calls["n"] += 1
                if inc_calls["n"] == 1:
                    return _IncompleteReadResp()
            return _ChunkedResponse(url_to_bytes[req.full_url], chunk_size=13)

    monkeypatch.setattr(urllib.request, "build_opener", lambda *handlers: _IncompleteOpener())
    inc_res = sync_open_city_release(cat_path, out_dir, local_cache_dir=None)
    assert inc_res["synced"] is True
    assert inc_calls["n"] == 2

    # (e) HTTP 404 fails immediately on attempt 1 with zero retries
    notfound_calls = {"n": 0}

    class _NotFoundOpener:
        def open(self, req: urllib.request.Request, timeout: int = 120):
            if req.full_url == terrain_url:
                notfound_calls["n"] += 1
                raise urllib.error.HTTPError(req.full_url, 404, "Not Found", {}, None)
            return _ChunkedResponse(url_to_bytes[req.full_url], chunk_size=13)

    monkeypatch.setattr(urllib.request, "build_opener", lambda *handlers: _NotFoundOpener())
    with pytest.raises(urllib.error.HTTPError) as exc_404:
        sync_open_city_release(cat_path, out_dir, local_cache_dir=None)
    assert exc_404.value.code == 404
    assert notfound_calls["n"] == 1
    assert (out_dir / "terrain.glb").read_bytes() == orig_terrain


def test_output_ownership_rejects_same_dir_symlinks_and_managed_aliases(tmp_path: Path) -> None:
    """B1 regression: active sync and deactivation cleanup must never follow managed leaf symlinks."""
    build_dir = _create_synthetic_open_city_build(tmp_path / "build")
    catalog = build_catalog_from_build_dir(
        build_dir,
        release_tag="open-city-v2026.1",
        published_at="2026-12-30",
    )
    cat_path = tmp_path / "published_open_city.json"
    cat_path.write_text(json.dumps(catalog, indent=2) + "\n", encoding="utf-8")
    empty_cat = tmp_path / "empty_cat.json"
    empty_cat.write_text('{"schema_version":"1.0.0","active_release":null,"releases":[]}\n', encoding="utf-8")

    # 1. Active sync with terrain.glb -> unrelated sibling personal-terrain.glb must fail closed
    #    before touching ANY file, leaving sibling bytes intact.
    dir_sibling = tmp_path / "out_sibling"
    dir_sibling.mkdir()
    personal = dir_sibling / "personal-terrain.glb"
    personal.write_bytes(b"PERSONAL_USER_DATA_DO_NOT_OVERWRITE")
    (dir_sibling / "terrain.glb").symlink_to(personal)
    with pytest.raises(ValueError, match="symlinked managed path"):
        sync_open_city_release(cat_path, dir_sibling, local_cache_dir=build_dir)
    assert personal.read_bytes() == b"PERSONAL_USER_DATA_DO_NOT_OVERWRITE"
    assert not (dir_sibling / "dataset_manifest.json").exists()

    # 2. Active sync with alias between two managed filenames (terrain.glb -> water_bridge.glb) must fail closed.
    dir_alias = tmp_path / "out_alias"
    dir_alias.mkdir()
    (dir_alias / "water_bridge.glb").write_bytes(b"PRIOR_BRIDGE")
    (dir_alias / "terrain.glb").symlink_to(dir_alias / "water_bridge.glb")
    with pytest.raises(ValueError, match="symlinked managed path"):
        sync_open_city_release(cat_path, dir_alias, local_cache_dir=build_dir)
    assert (dir_alias / "water_bridge.glb").read_bytes() == b"PRIOR_BRIDGE"

    # 3. Deactivation cleanup when terrain.glb -> personal-terrain.glb must NOT delete personal-terrain.glb
    #    (and leaves the symlink intact rather than unlinking its target).
    dir_clean = tmp_path / "out_clean"
    sync_open_city_release(cat_path, dir_clean, local_cache_dir=build_dir)
    personal_clean = dir_clean / "personal-terrain.glb"
    personal_clean.write_bytes(b"KEEP_SIBLING_BYTES")
    (dir_clean / "terrain.glb").unlink()
    (dir_clean / "terrain.glb").symlink_to(personal_clean)

    clean_res = sync_open_city_release(empty_cat, dir_clean)
    assert clean_res["synced"] is False
    assert personal_clean.is_file() and personal_clean.read_bytes() == b"KEEP_SIBLING_BYTES"
    assert "terrain.glb" not in clean_res["removed_stale_files"]
    assert (dir_clean / "terrain.glb").is_symlink()
    assert not (dir_clean / "dataset_manifest.json").exists()

    # 4. Deactivation cleanup must refuse to trust a symlinked release_meta.json marker
    dir_fake_meta = tmp_path / "out_fake_meta"
    dir_fake_meta.mkdir()
    external_meta = tmp_path / "external_meta.json"
    external_meta.write_text(
        json.dumps({"schema_version": "1.0.0", "managed_by": sync_mod.MANAGED_BY_MARKER}),
        encoding="utf-8",
    )
    (dir_fake_meta / "release_meta.json").symlink_to(external_meta)
    precious = dir_fake_meta / "terrain.glb"
    precious.write_bytes(b"UNMANAGED_LOCAL_TERRAIN")
    fake_res = sync_open_city_release(empty_cat, dir_fake_meta)
    assert fake_res["removed_stale_files"] == []
    assert precious.read_bytes() == b"UNMANAGED_LOCAL_TERRAIN"


def test_real_local_open_city_build_pack_roundtrip_if_present(tmp_path: Path) -> None:
    """When data/build/open_city_v1/ exists locally, verify catalog generation + offline sync on the real 20 MB pack."""
    real_build = ROOT / "data" / "build" / "open_city_v1"
    if not (real_build / "dataset_manifest.json").is_file():
        pytest.skip("Local gitignored data/build/open_city_v1 not present on clean clone.")
    cat = build_catalog_from_build_dir(real_build, release_tag="open-city-v2026.1", published_at="2026-12-30")
    cat_path = tmp_path / "real_catalog.json"
    cat_path.write_text(json.dumps(cat, indent=2) + "\n", encoding="utf-8")
    res = sync_open_city_release(cat_path, tmp_path / "synced", local_cache_dir=real_build)
    assert res["synced"] is True
    assert len(res["synced_files"]) == 5
    assert res["total_bytes"] > 15_000_000


def test_dataset_loader_fallback_and_workflow_wiring() -> None:
    # 1. Workflow & .gitignore wiring assertions
    pages_yml = (ROOT / ".github" / "workflows" / "pages.yml").read_text(encoding="utf-8")
    ci_yml = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    gitignore = (ROOT / ".gitignore").read_text(encoding="utf-8")
    assert "pipeline.sync_open_city_release" in pages_yml
    assert "config/published_open_city.json" in pages_yml and "viewer/data/open_city_v1" in pages_yml
    assert "--published-open-city config/published_open_city.json" in pages_yml
    assert "--published-open-city config/published_open_city.json" in ci_yml
    assert "viewer/data/" in gitignore

    # 2. Node.js ES module tests for viewer/city/dataset_loader.js auto-fallback
    node_bin = shutil.which("node")
    if not node_bin:
        pytest.skip("node binary not available")

    loader_url = (ROOT / "viewer" / "city" / "dataset_loader.js").resolve().as_uri()
    script = f"""
import assert from "node:assert/strict";
import {{
  discoverOpenCityManifest,
  fetchOptionalReleaseMeta,
  resolveCandidateBases,
  safeReleaseTagUrl,
}} from {json.dumps(loader_url)};

assert.deepEqual(resolveCandidateBases("", "127.0.0.1"), ["/api/open-city", "./data/open_city_v1"]);
assert.deepEqual(resolveCandidateBases("", "thespy.github.io"), ["./data/open_city_v1", "/api/open-city"]);
assert.deepEqual(resolveCandidateBases("?base=./custom_pack/", "thespy.github.io"), ["./custom_pack"]);

assert.equal(
  safeReleaseTagUrl("https://github.com/TheSpy/open-vilnius-3d/releases/tag/open-city-v2026.1"),
  "https://github.com/TheSpy/open-vilnius-3d/releases/tag/open-city-v2026.1",
);
assert.equal(safeReleaseTagUrl("https://evil.example/tag/open-city-v2026.1"), null);
assert.equal(safeReleaseTagUrl("javascript:alert(1)"), null);

const validManifest = {{
  coordinate_system: {{ origin_epsg3346_en: [582554.531, 6062143.97], origin_las07_m: 100.0 }},
  assets: {{
    terrain_glb: {{ path: "terrain.glb" }},
    buildings_glb: {{ path: "buildings_lod2.glb" }},
    water_bridge_glb: {{ path: "water_bridge.glb" }},
    buildings_index_json: {{ path: "buildings_index.json" }},
  }},
}};

// Simulate static GitHub Pages: /api/open-city returns 404, ./data/open_city_v1 returns 200
const pagesFetch = async (url) => {{
  if (url === "/api/open-city/dataset_manifest.json") return {{ ok: false, status: 404 }};
  if (url === "./data/open_city_v1/dataset_manifest.json") return {{ ok: true, status: 200, json: async () => validManifest }};
  if (url === "./data/open_city_v1/release_meta.json") {{
    return {{
      ok: true,
      status: 200,
      json: async () => ({{
        release_tag: "open-city-v2026.1",
        release_url: "https://github.com/TheSpy/open-vilnius-3d/releases/tag/open-city-v2026.1",
        license: "CC-BY-4.0",
      }}),
    }};
  }}
  return {{ ok: false, status: 404 }};
}};

const found = await discoverOpenCityManifest(resolveCandidateBases(""), pagesFetch);
assert.equal(found.base, "./data/open_city_v1");
assert.equal(found.attempts.length, 1);
const rel = await fetchOptionalReleaseMeta(found.base, pagesFetch);
assert.equal(rel.releaseTag, "open-city-v2026.1");

// Simulate local serve_viewer: /api/open-city succeeds immediately on first try
const localFetch = async (url) => {{
  if (url === "/api/open-city/dataset_manifest.json") return {{ ok: true, status: 200, json: async () => validManifest }};
  throw new Error("should not fall back when local API succeeds");
}};
const localFound = await discoverOpenCityManifest(resolveCandidateBases(""), localFetch);
assert.equal(localFound.base, "/api/open-city");
assert.equal(localFound.attempts.length, 0);

// Corrupt 200 manifest on primary source must NOT silently fall back to secondary source
let corruptErr = "";
try {{
  await discoverOpenCityManifest(resolveCandidateBases("", "127.0.0.1"), async (url) => {{
    if (url === "/api/open-city/dataset_manifest.json") return {{ ok: true, status: 200, json: async () => ({{ broken: true }}) }};
    if (url === "./data/open_city_v1/dataset_manifest.json") return {{ ok: true, status: 200, json: async () => validManifest }};
    return {{ ok: false, status: 404 }};
  }});
}} catch (err) {{
  corruptErr = err.message;
}}
assert.ok(corruptErr.includes("missing required coordinate_system"), `expected loud manifest error, got ${{corruptErr}}`);

// Simulate both unavailable -> rejects cleanly listing both bases
let failedMsg = "";
try {{
  await discoverOpenCityManifest(resolveCandidateBases(""), async () => ({{ ok: false, status: 404 }}));
}} catch (err) {{
  failedMsg = err.message;
}}
assert.ok(failedMsg.includes("/api/open-city") && failedMsg.includes("./data/open_city_v1"));
console.log("NODE_DATASET_LOADER_TESTS_OK");
"""
    proc = subprocess.run(
        [node_bin, "--input-type=module", "-e", script],
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert proc.returncode == 0, f"Node dataset_loader tests failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "NODE_DATASET_LOADER_TESTS_OK" in proc.stdout
