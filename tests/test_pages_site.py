"""Unit tests for static GitHub Pages PBR bundle packing, download verification, and staging."""
from __future__ import annotations

import hashlib
import io
import json
import sys
import urllib.error
from pathlib import Path

import laspy
import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lab import pages_site


class _FakeResp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
        return False


class _StubOpener:
    def __init__(self, actions):
        self._actions = list(actions)
        self.calls = 0

    def open(self, req, timeout=120):
        idx = min(self.calls, len(self._actions) - 1)
        self.calls += 1
        act = self._actions[idx]
        if isinstance(act, Exception):
            raise act
        return _FakeResp(act)


def test_download_verified_asset_success_failures_retries_and_cleanup(tmp_path: Path) -> None:
    payload = b"hello-verified-pbr-glb-payload" * 20
    sha = hashlib.sha256(payload).hexdigest()
    url = "https://github.com/TheSpy/open-vilnius-3d/releases/download/pbr-50m-v3/vilnius_50m_pbr.glb"

    # 1. Success on first attempt
    dest_ok = tmp_path / "ok" / "a.glb"
    pages_site._download_verified_asset(
        url,
        dest_ok,
        expected_bytes=len(payload),
        expected_sha256=sha,
        retry_delay_sec=0.0,
        opener=_StubOpener([payload]),
    )
    assert dest_ok.read_bytes() == payload
    assert not dest_ok.with_suffix(".glb.tmp").exists()

    # 2. Oversize response fails immediately with zero leftover files
    dest_over = tmp_path / "over" / "a.glb"
    with pytest.raises(ValueError, match="exceeds expected"):
        pages_site._download_verified_asset(
            url,
            dest_over,
            expected_bytes=len(payload),
            expected_sha256=sha,
            retry_delay_sec=0.0,
            opener=_StubOpener([payload + b"EXTRA"]),
        )
    assert not dest_over.exists()
    assert not dest_over.with_suffix(".glb.tmp").exists()

    # 3. Truncated response retries then fails with zero leftover files
    dest_trunc = tmp_path / "trunc" / "a.glb"
    stub_trunc = _StubOpener([payload[:10], payload[:10], payload[:10]])
    with pytest.raises(pages_site._TruncatedDownloadError, match="truncated response"):
        pages_site._download_verified_asset(
            url,
            dest_trunc,
            expected_bytes=len(payload),
            expected_sha256=sha,
            max_attempts=3,
            retry_delay_sec=0.0,
            opener=stub_trunc,
        )
    assert stub_trunc.calls == 3
    assert not dest_trunc.exists()

    # 4. SHA-256 mismatch fails immediately with zero leftover files
    dest_bad = tmp_path / "badsha" / "a.glb"
    stub_bad = _StubOpener([b"X" * len(payload)])
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        pages_site._download_verified_asset(
            url,
            dest_bad,
            expected_bytes=len(payload),
            expected_sha256=sha,
            retry_delay_sec=0.0,
            opener=stub_bad,
        )
    assert stub_bad.calls == 1
    assert not dest_bad.exists()

    # 5. Transient TimeoutError + HTTP 503 recover on attempt 3
    dest_retry = tmp_path / "retry" / "a.glb"
    stub_retry = _StubOpener(
        [
            TimeoutError("read timed out"),
            urllib.error.HTTPError(url, 503, "Service Unavailable", {}, None),
            payload,
        ]
    )
    pages_site._download_verified_asset(
        url,
        dest_retry,
        expected_bytes=len(payload),
        expected_sha256=sha,
        max_attempts=3,
        retry_delay_sec=0.0,
        opener=stub_retry,
    )
    assert stub_retry.calls == 3
    assert dest_retry.read_bytes() == payload


def _make_minimal_pbr_release(tmp_path: Path) -> tuple[Path, Path]:
    rel_dir = tmp_path / "release_assets"
    rel_dir.mkdir(parents=True)

    (rel_dir / "vilnius_50m_pbr.glb").write_bytes(b"glTF\x02\x00\x00\x00PBR3D")
    (rel_dir / "pbr_lights.json").write_text(json.dumps({"lights": []}), encoding="utf-8")
    (rel_dir / "ground_50m.glb").write_bytes(b"glTF\x02\x00\x00\x00")
    (rel_dir / "buildings_lod2_50m.glb").write_bytes(b"glTF\x02\x00\x00\x00")
    (rel_dir / "lidar_50m.ply").write_bytes(b"ply\nformat ascii 1.0\nend_header\n")
    (rel_dir / "ortho_ort10lt_ccby.png").write_bytes(b"\x89PNG\r\n\x1a\nfake")
    (rel_dir / "cameras.json").write_text(json.dumps({"frames": []}), encoding="utf-8")
    (rel_dir / "footprints_50m.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": []}), encoding="utf-8")

    sq_man = {
        "square_id": "vilnius_vilniaus_g_50m",
        "coord_frame": "enu_yup_rhs",
        "assets": {
            "pbr_glb": "./square/vilnius_50m_pbr.glb",
            "pbr_lights_json": "./square/pbr/pbr_lights.json",
            "lidar_ply": "./square/lidar_50m.ply",
            "ground_glb": "./square/ground_50m.glb",
            "buildings_lod2_glb": "./square/buildings_lod2_50m.glb",
            "footprints_geojson": "./square/footprints_50m.geojson",
            "ortho_png": "./square/ortho_ort10lt_ccby.png",
            "cameras_json": "./square/cameras.json",
        },
    }
    (rel_dir / "square_manifest.json").write_text(json.dumps(sq_man), encoding="utf-8")

    specs = [
        ("square_manifest.json", "data/square_manifest.json"),
        ("vilnius_50m_pbr.glb", "square/vilnius_50m_pbr.glb"),
        ("pbr_lights.json", "square/pbr/pbr_lights.json"),
        ("ground_50m.glb", "square/ground_50m.glb"),
        ("buildings_lod2_50m.glb", "square/buildings_lod2_50m.glb"),
        ("lidar_50m.ply", "square/lidar_50m.ply"),
        ("ortho_ort10lt_ccby.png", "square/ortho_ort10lt_ccby.png"),
        ("cameras.json", "square/cameras.json"),
        ("footprints_50m.geojson", "square/footprints_50m.geojson"),
    ]
    assets = []
    for name, rel in specs:
        p = rel_dir / name
        assets.append(
            {
                "name": name,
                "target_relpath": rel,
                "bytes": p.stat().st_size,
                "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                "download_url": f"https://github.com/TheSpy/open-vilnius-3d/releases/download/pbr-50m-v3/{name}",
            }
        )

    cat_path = tmp_path / "catalog.json"
    cat_path.write_text(
        json.dumps({"schema_version": 2, "repo": "TheSpy/open-vilnius-3d", "release_tag": "pbr-50m-v3", "assets": assets}),
        encoding="utf-8",
    )
    return rel_dir, cat_path


def test_stage_static_site_via_download_local_and_restage_marker(tmp_path: Path) -> None:
    rel_dir, cat_path = _make_minimal_pbr_release(tmp_path)
    site_dir = tmp_path / "_site"

    class _MapOpener:
        def open(self, req, timeout=120):
            fname = req.full_url.rsplit("/", 1)[-1]
            return _FakeResp((rel_dir / fname).read_bytes())

    summary = pages_site.stage_static_site(
        viewer_dir=ROOT / "viewer",
        catalog_path=cat_path,
        out_dir=site_dir,
        local_assets_dir=None,
        opener=_MapOpener(),
    )
    assert summary["asset_count"] == 9
    assert (site_dir / ".nojekyll").is_file()
    assert (site_dir / pages_site.STAGED_MARKER).is_file()
    html = (site_dir / "index.html").read_text(encoding="utf-8")
    assert pages_site.STATIC_META_TRUE in html
    assert pages_site.STATIC_META_FALSE not in html
    for js_name in pages_site.VIEWER_REQUIRED_JS:
        assert (site_dir / js_name).is_file()
    # Legacy /walk/ path is preserved as a tiny static redirect to /
    walk_redirect = (site_dir / "walk" / "index.html").read_text(encoding="utf-8")
    assert 'url=../' in walk_redirect
    assert not (site_dir / "experiments").exists()

    # Re-staging over an already-staged directory succeeds
    summary2 = pages_site.stage_static_site(
        viewer_dir=ROOT / "viewer",
        catalog_path=cat_path,
        out_dir=site_dir,
        local_assets_dir=rel_dir,
    )
    assert summary2["asset_count"] == 9

    # Refuses to wipe an arbitrary non-empty directory lacking .lab-pages-staged
    foreign = tmp_path / "foreign_non_empty"
    foreign.mkdir()
    (foreign / "keep.txt").write_text("precious", encoding="utf-8")
    with pytest.raises(ValueError, match=pages_site.STAGED_MARKER):
        pages_site.stage_static_site(
            viewer_dir=ROOT / "viewer",
            catalog_path=cat_path,
            out_dir=foreign,
            local_assets_dir=rel_dir,
        )
    assert (foreign / "keep.txt").is_file()


def test_stage_static_site_fails_closed_on_hash_traversal_host_and_legacy_v2_leak(tmp_path: Path) -> None:
    rel_dir, cat_path = _make_minimal_pbr_release(tmp_path)

    # 1. Tampered PBR GLB fails SHA-256 check
    (rel_dir / "vilnius_50m_pbr.glb").write_bytes(b"glTF\x02\x00\x00\x00XXXXX")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        pages_site.stage_static_site(
            viewer_dir=ROOT / "viewer",
            catalog_path=cat_path,
            out_dir=tmp_path / "site_hash",
            local_assets_dir=rel_dir,
        )

    # 2. Traversal in target_relpath fails closed
    rel_dir2, cat_path2 = _make_minimal_pbr_release(tmp_path / "case2")
    cat = json.loads(cat_path2.read_text(encoding="utf-8"))
    cat["assets"][0]["target_relpath"] = "../escape.json"
    cat_path2.write_text(json.dumps(cat), encoding="utf-8")
    with pytest.raises(ValueError, match="Path traversal"):
        pages_site.stage_static_site(
            viewer_dir=ROOT / "viewer",
            catalog_path=cat_path2,
            out_dir=tmp_path / "site_trav",
            local_assets_dir=rel_dir2,
        )

    # 3. Disallowed host fails closed
    rel_dir3, cat_path3 = _make_minimal_pbr_release(tmp_path / "case3")
    cat3 = json.loads(cat_path3.read_text(encoding="utf-8"))
    cat3["assets"][0]["download_url"] = "https://evil.example.com/square_manifest.json"
    cat_path3.write_text(json.dumps(cat3), encoding="utf-8")
    with pytest.raises(ValueError, match="Disallowed download host"):
        pages_site.stage_static_site(
            viewer_dir=ROOT / "viewer",
            catalog_path=cat_path3,
            out_dir=tmp_path / "site_host",
            local_assets_dir=rel_dir3,
        )

    # 4. Schema v2 catalog rejects legacy experiments/ entries
    rel_dir4, cat_path4 = _make_minimal_pbr_release(tmp_path / "case4")
    cat4 = json.loads(cat_path4.read_text(encoding="utf-8"))
    cat4["assets"].append(
        {
            "name": "exp0_50m.spz",
            "target_relpath": "experiments/exp0_50m/model.spz",
            "bytes": 10,
            "sha256": "0" * 64,
            "download_url": "https://github.com/TheSpy/open-vilnius-3d/releases/download/pbr-50m-v3/exp0_50m.spz",
        }
    )
    cat_path4.write_text(json.dumps(cat4), encoding="utf-8")
    with pytest.raises(ValueError, match="Unexpected legacy 3DGS asset"):
        pages_site.stage_static_site(
            viewer_dir=ROOT / "viewer",
            catalog_path=cat_path4,
            out_dir=tmp_path / "site_legacy_err",
            local_assets_dir=rel_dir4,
        )

    # 5. Legacy schema v1 catalog (e.g. lab-50m-v2 before pbr-50m-v3 upload) cleanly skips experiments/
    cat4["schema_version"] = 1
    cat_path4.write_text(json.dumps(cat4), encoding="utf-8")
    summary_v1 = pages_site.stage_static_site(
        viewer_dir=ROOT / "viewer",
        catalog_path=cat_path4,
        out_dir=tmp_path / "site_v1_compat",
        local_assets_dir=rel_dir4,
    )
    assert summary_v1["asset_count"] == 9
    assert not (tmp_path / "site_v1_compat" / "experiments").exists()

    # 6. Redirect allowlist & protected ancestor check
    handler = pages_site._GitHubReleaseRedirectHandler()
    with pytest.raises(ValueError, match="Disallowed redirect target"):
        handler.redirect_request(None, None, 302, "Found", {}, "https://evil.example.com/a.glb")
    with pytest.raises(ValueError, match="Refusing to overwrite"):
        pages_site.stage_static_site(
            viewer_dir=ROOT / "viewer",
            catalog_path=cat_path3,
            out_dir=tmp_path / "case3",
            local_assets_dir=rel_dir3,
        )


def test_pack_to_stage_pbr_roundtrip_and_leak_scan(tmp_path: Path) -> None:
    sq_dir = tmp_path / "square_50m"
    (sq_dir / "pbr").mkdir(parents=True)

    hdr = laspy.LasHeader(point_format=3, version="1.2")
    las = laspy.LasData(hdr)
    las.x = np.array([582495.0, 582500.0, 582505.0])
    las.y = np.array([6061775.0, 6061780.0, 6061785.0])
    las.z = np.array([103.2, 103.5, 110.0])
    las.classification = np.array([2, 2, 6], dtype=np.uint8)
    las.write(sq_dir / "lidar_50m.laz")

    ortho_png = tmp_path / "ort10lt.png"
    Image.new("RGB", (32, 32), color=(40, 120, 200)).save(ortho_png)

    (sq_dir / "vilnius_50m_pbr.glb").write_bytes(b"glTF\x02\x00\x00\x00" + b"PBR!" * 64)
    (sq_dir / "pbr" / "pbr_lights.json").write_text(json.dumps({"lights": []}), encoding="utf-8")
    (sq_dir / "ground_50m.glb").write_bytes(b"glTF\x02\x00\x00\x00")
    (sq_dir / "buildings_lod2_50m.glb").write_bytes(b"glTF\x02\x00\x00\x00")
    (sq_dir / "cameras.json").write_text(json.dumps({"frames": []}), encoding="utf-8")
    (sq_dir / "footprints_50m.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": []}), encoding="utf-8")
    (sq_dir / "square_manifest.json").write_text(
        json.dumps({"square_id": "vilnius_vilniaus_g_50m", "coord_frame": "enu_yup_rhs", "stats": {"colmap_zip_bytes": 123}}),
        encoding="utf-8",
    )

    rel_out = tmp_path / "release_out"
    cat_out = tmp_path / "published.json"
    cat = pages_site.pack_release_bundle(
        square_config_path=ROOT / "config" / "square_50m.json",
        square_dir=sq_dir,
        out_release_dir=rel_out,
        out_catalog_path=cat_out,
        release_tag="pbr-50m-v3",
        cached_ccby_ortho_png=ortho_png,
        max_pbr_glb_mb=6.0,
    )
    assert cat["schema_version"] == 2
    assert len(cat["assets"]) == 9
    asset_names = {a["name"] for a in cat["assets"]}
    assert "vilnius_50m_pbr.glb" in asset_names
    assert not any(n.endswith(".spz") for n in asset_names)

    stage_summary = pages_site.stage_static_site(
        viewer_dir=ROOT / "viewer",
        catalog_path=cat_out,
        out_dir=tmp_path / "staged_site",
        local_assets_dir=rel_out,
    )
    assert stage_summary["asset_count"] == 9
    assert stage_summary["release_tag"] == "pbr-50m-v3"

    # Local path leak scanner fails closed on /Users/ or file://
    with pytest.raises(ValueError, match="Leaked local path"):
        pages_site.assert_no_local_paths({"nested": [{"p": "/Users/alice/secret"}]})


def test_published_catalog_integrity_when_present() -> None:
    cat_path = ROOT / "config" / "published_lab_50m.json"
    if not cat_path.is_file():
        return
    cat = json.loads(cat_path.read_text(encoding="utf-8"))
    pages_site.assert_no_local_paths(cat, context="published_lab_50m")
    assert cat["repo"] == "TheSpy/open-vilnius-3d"
    assert cat["license"] == "CC BY 4.0"
    names = set()
    for a in cat["assets"]:
        pages_site.validate_release_url(a["download_url"], allowed_repo="TheSpy/open-vilnius-3d")
        assert len(a["sha256"]) == 64
        assert int(a["bytes"]) > 0
        assert a["name"] not in names
        names.add(a["name"])
    assert {"square_manifest.json", "vilnius_50m_pbr.glb", "pbr_lights.json", "ground_50m.glb", "buildings_lod2_50m.glb"}.issubset(names)
