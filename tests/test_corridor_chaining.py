"""Tests for corridor chaining catalog validation, sync propagation, responsive FOV, and spz.html streaming wiring."""
from __future__ import annotations

import copy
import hashlib
import json
import math
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pytest

from pipeline.spz_preview import encode_spz_v3_bytes
from pipeline.sync_published_scans import (
    ALLOWED_RELEASE_URL_PREFIX,
    sync_published_scans,
    validate_published_catalog,
)
from pipeline.validate_schemas import strict_json_loads

ROOT = Path(__file__).resolve().parent.parent


def _make_catalog_entry(scan_id: str, **extra: object) -> dict:
    entry = {
        "scan_id": scan_id,
        "title": f"Block {scan_id}",
        "release_tag": "scans-v0.1",
        "release_url": "https://github.com/TheSpy/open-vilnius-3d/releases/tag/scans-v0.1",
        "license": "CC-BY-4.0",
        "captured_at": "2026-12-30",
        "contributor": "test-user",
        "capture_method": "colab_pycolmap_gsplat_v1.3",
        "gps_prior_wgs84": [25.2795, 54.6864],
        "gdpr_signoff": {"reviewer": "test-user", "signed_at": "2026-12-30", "status": "approved_zero_pii"},
        "assets": {
            "spz": {
                "filename": f"{scan_id}.spz",
                "url": f"{ALLOWED_RELEASE_URL_PREFIX}scans-v0.1/{scan_id}.spz",
                "sha256": "a" * 64,
                "size_bytes": 1024,
            },
            "sparse_cams": {
                "filename": f"{scan_id}.sparse_cams.json",
                "url": f"{ALLOWED_RELEASE_URL_PREFIX}scans-v0.1/{scan_id}.sparse_cams.json",
                "sha256": "b" * 64,
                "size_bytes": 512,
            },
            "align_pts": {
                "filename": f"{scan_id}.align_pts.npy",
                "url": f"{ALLOWED_RELEASE_URL_PREFIX}scans-v0.1/{scan_id}.align_pts.npy",
                "sha256": "c" * 64,
                "size_bytes": 512,
            },
            "camera_centers": {
                "filename": f"{scan_id}.camera_centers.npy",
                "url": f"{ALLOWED_RELEASE_URL_PREFIX}scans-v0.1/{scan_id}.camera_centers.npy",
                "sha256": "d" * 64,
                "size_bytes": 256,
            },
        },
    }
    entry.update(extra)
    return entry


def test_committed_catalog_links_gedimino_and_vilniaus_corridor() -> None:
    catalog = strict_json_loads((ROOT / "config" / "published_scans.json").read_text(encoding="utf-8"))
    scans = validate_published_catalog(catalog)
    by_id = {entry["scan_id"]: entry for entry in scans}

    gedimino = by_id["vilnius_gedimino_pr_pixel_v13"]
    vilniaus = by_id["vilnius_vilniaus_g_pixel_v13"]

    assert gedimino.get("prev_scan_id") is None
    assert gedimino.get("next_scan_id") == "vilnius_vilniaus_g_pixel_v13"
    assert vilniaus.get("prev_scan_id") == "vilnius_gedimino_pr_pixel_v13"
    assert vilniaus.get("next_scan_id") is None
    assert gedimino.get("corridor_id") == vilniaus.get("corridor_id") == "vilniaus_g_corridor"
    assert isinstance(gedimino.get("corridor_label"), str) and gedimino["corridor_label"].strip()
    assert gedimino["corridor_label"] == vilniaus["corridor_label"]


def test_validate_published_catalog_corridor_links_and_fail_closed_rules() -> None:
    # 1. Backwards compatibility: synthetic catalog with NO corridor fields passes
    legacy_cat = {"schema_version": "1.0.0", "scans": [_make_catalog_entry("vilnius_solo_01")]}
    assert len(validate_published_catalog(legacy_cat)) == 1

    # 2. Valid 3-block doubly linked corridor + explicit null endpoints pass
    chain_cat = {
        "schema_version": "1.0.0",
        "scans": [
            _make_catalog_entry(
                "vilnius_blk_01",
                corridor_id="oldtown_walk",
                corridor_label="Old Town Walk",
                prev_scan_id=None,
                next_scan_id="vilnius_blk_02",
            ),
            _make_catalog_entry(
                "vilnius_blk_02",
                corridor_id="oldtown_walk",
                corridor_label="Old Town Walk",
                prev_scan_id="vilnius_blk_01",
                next_scan_id="vilnius_blk_03",
            ),
            _make_catalog_entry(
                "vilnius_blk_03",
                corridor_id="oldtown_walk",
                corridor_label="Old Town Walk",
                prev_scan_id="vilnius_blk_02",
                next_scan_id=None,
            ),
        ],
    }
    assert len(validate_published_catalog(chain_cat)) == 3

    # 3. Fail-closed rejections: self-links, invalid regex, dangling targets, asymmetric links, mismatched corridor_id
    bad_cases = [
        (
            "self_next",
            [_make_catalog_entry("vilnius_self_01", next_scan_id="vilnius_self_01")],
            "cannot reference itself",
        ),
        (
            "self_prev",
            [_make_catalog_entry("vilnius_self_01", prev_scan_id="vilnius_self_01")],
            "cannot reference itself",
        ),
        (
            "same_prev_and_next",
            [
                _make_catalog_entry("vilnius_loop_01", prev_scan_id="vilnius_loop_02", next_scan_id="vilnius_loop_02"),
                _make_catalog_entry("vilnius_loop_02", prev_scan_id="vilnius_loop_01", next_scan_id="vilnius_loop_01"),
            ],
            "cannot reference the same scan",
        ),
        (
            "invalid_next_regex",
            [_make_catalog_entry("vilnius_bad_01", next_scan_id="../../escape")],
            "next_scan_id is invalid",
        ),
        (
            "invalid_prev_newline",
            [_make_catalog_entry("vilnius_bad_01", prev_scan_id="vilnius_bad_02\n")],
            "prev_scan_id is invalid",
        ),
        (
            "dangling_next",
            [_make_catalog_entry("vilnius_dangling_01", next_scan_id="vilnius_missing_99")],
            "references unknown scan_id",
        ),
        (
            "dangling_prev",
            [_make_catalog_entry("vilnius_dangling_01", prev_scan_id="vilnius_missing_99")],
            "references unknown scan_id",
        ),
        (
            "asymmetric_next_only",
            [
                _make_catalog_entry("vilnius_asym_01", next_scan_id="vilnius_asym_02"),
                _make_catalog_entry("vilnius_asym_02"),
            ],
            "Asymmetric corridor link",
        ),
        (
            "asymmetric_prev_only",
            [
                _make_catalog_entry("vilnius_asym_01"),
                _make_catalog_entry("vilnius_asym_02", prev_scan_id="vilnius_asym_01"),
            ],
            "Asymmetric corridor link",
        ),
        (
            "asymmetric_cross_target",
            [
                _make_catalog_entry("vilnius_asym_01", next_scan_id="vilnius_asym_02"),
                _make_catalog_entry("vilnius_asym_02", prev_scan_id="vilnius_asym_03"),
                _make_catalog_entry("vilnius_asym_03", next_scan_id="vilnius_asym_02"),
            ],
            "Asymmetric corridor link",
        ),
        (
            "corridor_id_mismatch",
            [
                _make_catalog_entry("vilnius_cid_01", corridor_id="corr_north", next_scan_id="vilnius_cid_02"),
                _make_catalog_entry("vilnius_cid_02", corridor_id="corr_south", prev_scan_id="vilnius_cid_01"),
            ],
            "Corridor ID mismatch",
        ),
        (
            "invalid_corridor_id",
            [_make_catalog_entry("vilnius_cid_01", corridor_id="Bad Corridor!")],
            "corridor_id is invalid",
        ),
        (
            "invalid_corridor_label_empty",
            [_make_catalog_entry("vilnius_cid_01", corridor_label="   ")],
            "corridor_label is invalid",
        ),
        (
            "invalid_corridor_label_ctrl",
            [_make_catalog_entry("vilnius_cid_01", corridor_label="Line1\nLine2")],
            "corridor_label is invalid",
        ),
    ]
    for case_name, scans, pattern in bad_cases:
        with pytest.raises(ValueError, match=pattern):
            validate_published_catalog({"schema_version": "1.0.0", "scans": scans})


def test_sync_published_scans_propagates_corridor_metadata(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    n = 240
    pos = np.column_stack([rng.uniform(-4, 4, n), rng.uniform(-3, 0, n), rng.uniform(2, 8, n)]).astype(np.float32)
    spz_b = encode_spz_v3_bytes(
        pos,
        np.full((n, 3), -1.8, dtype=np.float32),
        np.tile(np.array([[0.0, 0.0, 0.0, 1.0]], dtype=np.float32), (n, 1)),
        np.full(n, 0.9, dtype=np.float32),
        np.full((n, 3), 0.6, dtype=np.float32),
    )
    cams_arr = np.column_stack([np.linspace(-2, 2, 6), np.full(6, -1.0), np.full(6, 1.0)]).astype(np.float64)
    sc_bytes = json.dumps([{"name": f"{i:04d}.jpg", "down_xyz": [0.0, 1.0, 0.0]} for i in range(6)]).encode("utf-8")

    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()

    def _seed(sid: str, title: str, **extra: object) -> dict:
        (cache_dir / f"{sid}.spz").write_bytes(spz_b)
        np.save(cache_dir / f"{sid}.align_pts.npy", pos[:100])
        np.save(cache_dir / f"{sid}.camera_centers.npy", cams_arr)
        (cache_dir / f"{sid}.sparse_cams.json").write_bytes(sc_bytes)

        def _asset(fname: str) -> dict:
            raw = (cache_dir / fname).read_bytes()
            return {
                "filename": fname,
                "url": f"{ALLOWED_RELEASE_URL_PREFIX}scans-v0.1/{fname}",
                "sha256": hashlib.sha256(raw).hexdigest(),
                "size_bytes": len(raw),
            }

        entry = _make_catalog_entry(sid, title=title, **extra)
        entry["assets"] = {
            "spz": _asset(f"{sid}.spz"),
            "sparse_cams": _asset(f"{sid}.sparse_cams.json"),
            "align_pts": _asset(f"{sid}.align_pts.npy"),
            "camera_centers": _asset(f"{sid}.camera_centers.npy"),
        }
        return entry

    e1 = _seed(
        "vilnius_chain_a",
        "Gedimino Block",
        corridor_id="vilniaus_g_corridor",
        corridor_label="Kudirkos → Vilniaus g.",
        next_scan_id="vilnius_chain_b",
    )
    e2 = _seed(
        "vilnius_chain_b",
        "Vilniaus Block",
        corridor_id="vilniaus_g_corridor",
        corridor_label="Kudirkos → Vilniaus g.",
        prev_scan_id="vilnius_chain_a",
    )
    e3 = _seed("vilnius_standalone_c", "Standalone Block")

    cat_path = tmp_path / "catalog.json"
    cat_path.write_text(json.dumps({"schema_version": "1.0.0", "scans": [e1, e2, e3]}, indent=2), encoding="utf-8")
    out_dir = tmp_path / "out_scans"

    idx = sync_published_scans(cat_path, out_dir, local_cache_dir=cache_dir)
    idx_by_id = {item["scan_id"]: item for item in idx["scans"]}

    assert idx_by_id["vilnius_chain_a"]["prev_scan_id"] is None
    assert idx_by_id["vilnius_chain_a"]["next_scan_id"] == "vilnius_chain_b"
    assert idx_by_id["vilnius_chain_a"]["corridor_id"] == "vilniaus_g_corridor"
    assert idx_by_id["vilnius_chain_a"]["corridor_label"] == "Kudirkos → Vilniaus g."

    assert idx_by_id["vilnius_chain_b"]["prev_scan_id"] == "vilnius_chain_a"
    assert idx_by_id["vilnius_chain_b"]["next_scan_id"] is None
    assert idx_by_id["vilnius_standalone_c"]["prev_scan_id"] is None
    assert idx_by_id["vilnius_standalone_c"]["next_scan_id"] is None
    assert idx_by_id["vilnius_standalone_c"]["corridor_id"] is None

    meta_a = json.loads((out_dir / "vilnius_chain_a" / "meta.json").read_text(encoding="utf-8"))
    meta_b = json.loads((out_dir / "vilnius_chain_b" / "meta.json").read_text(encoding="utf-8"))
    meta_c = json.loads((out_dir / "vilnius_standalone_c" / "meta.json").read_text(encoding="utf-8"))

    assert meta_a["next_scan_id"] == "vilnius_chain_b"
    assert meta_a["next_scan_title"] == "Vilniaus Block"
    assert meta_a["prev_scan_id"] is None and meta_a["prev_scan_title"] is None
    assert meta_a["corridor_id"] == "vilniaus_g_corridor"

    assert meta_b["prev_scan_id"] == "vilnius_chain_a"
    assert meta_b["prev_scan_title"] == "Gedimino Block"
    assert meta_b["next_scan_id"] is None and meta_b["next_scan_title"] is None

    assert meta_c["prev_scan_id"] is None and meta_c["next_scan_id"] is None
    assert meta_c["corridor_id"] is None and meta_c["corridor_label"] is None


def test_spz_viewer_responsive_fov_corridor_streaming_and_idle_invariants() -> None:
    spz_html = (ROOT / "viewer" / "spz.html").read_text(encoding="utf-8")

    # 1. Responsive FOV helper constants & wiring
    m_base = re.search(r"const BASE_LANDSCAPE_VFOV_DEG\s*=\s*(\d+(?:\.\d+)?);", spz_html)
    m_hfov = re.search(r"const TARGET_PORTRAIT_HFOV_DEG\s*=\s*(\d+(?:\.\d+)?);", spz_html)
    m_maxv = re.search(r"const MAX_VERTICAL_FOV_DEG\s*=\s*(\d+(?:\.\d+)?);", spz_html)
    assert m_base and m_hfov and m_maxv
    base_vfov = float(m_base.group(1))
    target_hfov = float(m_hfov.group(1))
    max_vfov = float(m_maxv.group(1))
    assert base_vfov == 56.0
    assert 65.0 <= target_hfov <= 72.0
    assert 84.0 <= max_vfov <= 92.0

    def _py_responsive_vfov(w: float, h: float) -> float:
        aspect = w / h
        needed = 2.0 * math.degrees(math.atan(math.tan(math.radians(target_hfov / 2.0)) / aspect))
        return max(base_vfov, min(max_vfov, needed))

    def _py_hfov(vfov: float, w: float, h: float) -> float:
        return 2.0 * math.degrees(math.atan(math.tan(math.radians(vfov / 2.0)) * (w / h)))

    # Desktop 1280x800 keeps 56 deg vertical FOV (~80.8 deg horizontal)
    desk_v = _py_responsive_vfov(1280, 800)
    desk_h = _py_hfov(desk_v, 1280, 800)
    assert desk_v == 56.0
    assert 75.0 <= desk_h <= 85.0

    # Portrait tablet 768x1024 reaches full ~68 deg horizontal FOV without clamping
    tab_v = _py_responsive_vfov(768, 1024)
    tab_h = _py_hfov(tab_v, 768, 1024)
    assert 65.0 <= tab_h <= 72.0
    assert tab_v < max_vfov

    # Tall portrait phone 412x915 clamps cleanly at max_vfov (88 deg) -> ~47 deg hFOV (no 112 deg fisheye, much wider than 26.8 deg)
    mob_v = _py_responsive_vfov(412, 915)
    mob_h = _py_hfov(mob_v, 412, 915)
    assert mob_v == pytest.approx(max_vfov, abs=1e-6)
    assert 44.0 <= mob_h <= 52.0

    # Ultra-tall split 240x915 clamps cleanly to max_vfov
    assert _py_responsive_vfov(240, 915) == max_vfov

    # Verify JS implementation directly with Node if available (syntax + exact numerical match)
    if shutil.which("node"):
        m_mod = re.search(r'<script type="module">(.*?)</script>', spz_html, re.S)
        assert m_mod
        mod_js = m_mod.group(1)
        with tempfile.NamedTemporaryFile("w", suffix=".mjs", delete=False, encoding="utf-8") as tf:
            tf.write(mod_js)
            tmp_js = Path(tf.name)
        try:
            chk = subprocess.run(["node", "--check", str(tmp_js)], capture_output=True, text=True)
            assert chk.returncode == 0, f"spz.html module JS syntax error: {chk.stderr}"
        finally:
            tmp_js.unlink(missing_ok=True)

        m_fn = re.search(
            r"(const BASE_LANDSCAPE_VFOV_DEG.*?function computeHorizontalFov\(vfovDeg, aspect\)\s*\{.*?\})",
            mod_js,
            re.S,
        )
        assert m_fn, "Could not locate computeResponsiveVerticalFov helper block"
        probe = (
            m_fn.group(1)
            + "\nconst cases = [[1280,800],[768,1024],[412,915],[390,844],[240,915],[0,0]];"
            + "\nconsole.log(JSON.stringify(cases.map(([w,h]) => {"
            + " const v = computeResponsiveVerticalFov(w,h);"
            + " const hf = (w>0&&h>0) ? computeHorizontalFov(v, w/h) : null;"
            + " return {w,h,v,hf};"
            + "})));"
        )
        out = subprocess.run(["node", "-e", probe], capture_output=True, text=True, check=True)
        rows = json.loads(out.stdout)
        assert rows[0]["v"] == pytest.approx(56.0, abs=1e-6)
        assert 75.0 <= rows[0]["hf"] <= 85.0
        assert 65.0 <= rows[1]["hf"] <= 72.0
        assert rows[2]["v"] == pytest.approx(max_vfov, abs=1e-6)
        assert 44.0 <= rows[2]["hf"] <= 52.0
        assert rows[3]["v"] == pytest.approx(max_vfov, abs=1e-6)
        assert 44.0 <= rows[3]["hf"] <= 52.0
        assert rows[4]["v"] == pytest.approx(max_vfov, abs=1e-6)
        assert rows[5]["v"] == pytest.approx(56.0, abs=1e-6)

    # 2. Static wiring assertions: responsive FOV, bounded prefetch, smooth transition, controls, idle invariant
    for needle in (
        "function computeResponsiveVerticalFov(",
        "function applyResponsiveCameraFov(",
        "window.__SPZ_CAMERA__",
        "window.__SPZ_COMPUTE_VFOV__",
        "window.__SPZ_PREFETCH__",
        "MAX_PREFETCH_CACHE_ITEMS = 2",
        "new AbortController()",
        "evictPrefetchCache",
        "cancelIrrelevantPrefetches",
        "scheduleNeighborPrefetch",
        "new SplatMesh({ fileBytes, fileType })",
        'id="transition-canvas"',
        'id="corridor-banner"',
        "captureTransitionSnapshot",
        "beginTransitionDissolve",
        "spark.display.mapping",
        "stopTransition(",
        "startEntryGlide(",
        "prefers-reduced-motion",
        'id="corridor-nav-group"',
        'id="btn-corridor-prev"',
        'id="btn-corridor-next"',
        "updateCorridorControls",
        "stepCorridorBlock",
        "entryProgress: 0",
        "resumePlay: true",
        "Continuing →",
        "Returning ←",
        "if (document.hidden) return;",
        "fromPrefetch: true",
        "usedPrefetch = Boolean(att.fromPrefetch)",
        "prefetched.fileBytes.slice(0)",
        "hit.fileBytes.byteLength === 0",
        "navigator.connection && navigator.connection.saveData",
        "else hideCorridorBanner();",
        "clearGlide: false",
    ):
        assert needle in spz_html, f"Expected {needle!r} in viewer/spz.html"

    # Orbit drag/look-around during street walk must keep walkPlaying running (preserveLook UX)
    m_ctrl_start = re.search(r"controls\.addEventListener\('start',\s*\(\)\s*=>\s*\{(.*?)\}\);", spz_html, re.S)
    assert m_ctrl_start, "Missing controls 'start' listener"
    assert "setWalkPlaying(false)" not in m_ctrl_start.group(1)
    assert "entryGlide = null" in m_ctrl_start.group(1)

    # Never call manual spark.update(...) while spark.autoUpdate is true (2-accumulator pool safety)
    assert "spark.update(" not in spz_html
    # Preserve PR #14 on-demand rendering invariant (no unconditional animate loop)
    assert "requestAnimationFrame(animate)" not in spz_html
    assert "function animate(" not in spz_html
    assert "requestAnimationFrame(renderFrame)" in spz_html
    assert "spark.onDirty = requestRender" in spz_html
