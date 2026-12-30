"""Offline unit tests for HQ Colab preset, held-out PSNR/SSIM, capture self-check, straight-walk guard, and Tier A/B/C badges."""
from __future__ import annotations

import ast
import copy
import hashlib
import json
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
NOTEBOOK_PATH = ROOT / "colab" / "phone_to_spz_contributor.ipynb"
SPZ_HTML_PATH = ROOT / "viewer" / "spz.html"
INDEX_HTML_PATH = ROOT / "viewer" / "index.html"


def _load_colab_helpers() -> dict:
    nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    for cell in nb["cells"]:
        if cell.get("cell_type") != "code":
            continue
        src = "".join(cell.get("source", []))
        if "# --- PURE_HELPERS_START ---" in src and "# --- PURE_HELPERS_END ---" in src:
            start = src.index("# --- PURE_HELPERS_START ---")
            end = src.index("# --- PURE_HELPERS_END ---") + len("# --- PURE_HELPERS_END ---")
            ns: dict = {}
            exec(compile(src[start:end], "colab_pure_helpers", "exec"), ns)
            return ns
    raise AssertionError("PURE_HELPERS block not found in Colab notebook")


def _make_base_entry(scan_id: str = "vilnius_tier_test_01") -> dict:
    return {
        "scan_id": scan_id,
        "title": "Tier test street corridor",
        "release_tag": "scans-v0.1",
        "release_url": "https://github.com/TheSpy/open-vilnius-3d/releases/tag/scans-v0.1",
        "license": "CC-BY-4.0",
        "captured_at": "2026-12-30",
        "contributor": "test-user",
        "capture_method": "colab_pycolmap_gsplat_v1.5",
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


def test_l4_hq_preset_and_backwards_compatibility() -> None:
    ns = _load_colab_helpers()
    resolve_gpu_preset = ns["resolve_gpu_preset"]

    hq = resolve_gpu_preset("l4_hq", vram_gb=22.0, cpu_count=12)
    assert hq["effective_preset"] == "l4_hq"
    assert (hq["max_dim"], hq["target_frames"], hq["iterations"], hq["max_jobs"]) == (2048, 300, 20000, 8)

    hq_override = resolve_gpu_preset("l4_hq", vram_gb=22.0, cpu_count=4, target_frames=240, iterations=18000)
    assert (hq_override["max_dim"], hq_override["target_frames"], hq_override["iterations"], hq_override["max_jobs"]) == (
        2048,
        240,
        18000,
        4,
    )

    # auto on L4 still maps to l4_a100_hq (1600 / 100 / 10000)
    auto_l4 = resolve_gpu_preset("auto", vram_gb=22.0, cpu_count=12)
    assert auto_l4["effective_preset"] == "l4_a100_hq"
    assert (auto_l4["max_dim"], auto_l4["target_frames"], auto_l4["iterations"]) == (1600, 100, 10000)


def test_split_train_eval_indices_every_eighth_frame() -> None:
    ns = _load_colab_helpers()
    split_fn = ns["split_train_eval_indices"]

    for n in (8, 13, 100, 300):
        res = split_fn(n, eval_every=8)
        tr = res["train_indices"]
        ev = res["eval_indices"]
        assert len(ev) >= 1
        assert set(tr).isdisjoint(set(ev))
        assert sorted(tr + ev) == list(range(n))
        # Corridor endpoints always stay in training
        assert 0 in tr and (n - 1) in tr

    assert len(split_fn(100, eval_every=8)["eval_indices"]) == 12
    assert len(split_fn(300, eval_every=8)["eval_indices"]) == 37

    small = split_fn(6, eval_every=8)
    assert small["train_indices"] == [0, 1, 2, 3, 4, 5]
    assert small["eval_indices"] == []

    with pytest.raises(ValueError, match="num_views"):
        split_fn(0, eval_every=8)
    with pytest.raises(ValueError, match="eval_every"):
        split_fn(16, eval_every=1)


def test_compute_masked_psnr_ssim_honors_mask() -> None:
    ns = _load_colab_helpers()
    metric_fn = ns["compute_masked_psnr_ssim"]

    rng = np.random.default_rng(42)
    gt = rng.uniform(0.15, 0.85, size=(48, 64, 3))
    mask = np.ones((48, 64), dtype=np.float32)
    mask[:16, :20] = 0.0  # masked pedestrian/car box

    # Corrupt ONLY the masked-out region heavily -> BOTH masked PSNR and mask-normalized SSIM must remain perfect!
    ident = metric_fn(gt, gt, mask)
    assert ident["psnr_db"] == pytest.approx(80.0, abs=1e-4)
    assert ident["ssim"] == pytest.approx(1.0, abs=1e-6)
    assert 0.8 < ident["valid_pixel_frac"] < 0.95

    pred_masked_corrupt = gt.copy()
    pred_masked_corrupt[:16, :20] = 1.0 - pred_masked_corrupt[:16, :20]
    m_corrupt = metric_fn(pred_masked_corrupt, gt, mask)
    assert m_corrupt["psnr_db"] == pytest.approx(80.0, abs=1e-4)
    assert m_corrupt["ssim"] == pytest.approx(1.0, abs=1e-6)

    # Even with non-trivial noise in the valid region, corrupting masked-out pixels leaves BOTH PSNR and SSIM unchanged
    noisy_lo = np.clip(gt + rng.normal(0.0, 0.03, size=gt.shape), 0.0, 1.0)
    noisy_lo_corrupt_mask = noisy_lo.copy()
    noisy_lo_corrupt_mask[:16, :20] = 0.0
    m_lo = metric_fn(noisy_lo, gt, mask)
    m_lo_cm = metric_fn(noisy_lo_corrupt_mask, gt, mask)
    assert m_lo["psnr_db"] == pytest.approx(m_lo_cm["psnr_db"], abs=1e-4)
    assert m_lo["ssim"] == pytest.approx(m_lo_cm["ssim"], abs=1e-6)

    noisy_hi = np.clip(gt + rng.normal(0.0, 0.12, size=gt.shape), 0.0, 1.0)
    m_hi = metric_fn(noisy_hi, gt, mask)
    assert m_lo["psnr_db"] > m_hi["psnr_db"]
    assert m_lo["ssim"] > m_hi["ssim"]
    assert 0.0 < m_hi["ssim"] < m_lo["ssim"] < 1.0

    # All-masked image returns safe zeros without ZeroDivisionError
    zero_m = metric_fn(gt, gt, np.zeros((48, 64), dtype=np.float32))
    assert zero_m["valid_pixel_frac"] == 0.0


def test_evaluate_capture_self_check_pass_warn_fail() -> None:
    ns = _load_colab_helpers()
    check_fn = ns["evaluate_capture_self_check"]

    ok = check_fn(
        laplacian_vars=[420.0, 510.0, 610.0, 390.0],
        mean_lumas=[128.0, 132.0, 125.0, 130.0],
        clipped_dark_fracs=[0.01, 0.02, 0.01, 0.01],
        clipped_bright_fracs=[0.02, 0.03, 0.01, 0.02],
        candidate_count=600,
        selected_count=100,
        has_exif_gps=True,
    )
    assert ok["status"] == "PASS"
    assert ok["warnings"] == [] and ok["errors"] == []
    assert ok["metrics"]["gps_source"] == "exif"

    warn = check_fn(
        laplacian_vars=[80.0, 95.0, 110.0, 90.0],
        mean_lumas=[32.0, 35.0, 30.0, 38.0],
        clipped_dark_fracs=[0.30, 0.35, 0.28, 0.32],
        clipped_bright_fracs=[0.0, 0.0, 0.0, 0.0],
        candidate_count=200,
        selected_count=24,
        has_exif_gps=False,
        has_manual_gps=True,
    )
    assert warn["status"] == "WARN"
    assert warn["errors"] == []
    assert any("sharpness" in w.lower() for w in warn["warnings"])
    assert any("underexposed" in w.lower() for w in warn["warnings"])
    assert any("manual gps" in w.lower() for w in warn["warnings"])
    assert warn["metrics"]["gps_source"] == "manual"

    fail = check_fn(
        laplacian_vars=[300.0, 350.0],
        mean_lumas=[120.0, 125.0],
        clipped_dark_fracs=[0.01, 0.01],
        clipped_bright_fracs=[0.01, 0.01],
        candidate_count=20,
        selected_count=10,
        has_exif_gps=False,
        has_manual_gps=False,
    )
    assert fail["status"] == "FAIL"
    assert len(fail["errors"]) >= 3


def test_straight_walk_gravity_guard_skips_pca_and_warns() -> None:
    ns = _load_colab_helpers()
    level_fn = ns["compute_horizon_level_rotation"]

    # Degenerate opposing camera-down vectors (mean_norm == 0) + straight walk (near-rank-1, s2/s1 ~= 0.01 < 0.15)
    R_up = np.eye(3)
    R_down = np.diag([1.0, -1.0, -1.0])
    deg_rots = np.stack([R_up, R_down] * 10, axis=0)
    rng = np.random.default_rng(11)
    straight_cams = np.column_stack(
        [
            rng.normal(0.0, 0.05, size=20),
            rng.normal(0.0, 0.05, size=20),
            np.linspace(0.0, 40.0, 20),
        ]
    )
    R_straight, info = level_fn(deg_rots, camera_centers=straight_cams, return_info=True)
    assert np.allclose(R_straight, np.eye(3), atol=1e-9)
    assert info["skipped_straight_walk_fallback"] is True
    assert info["method"] == "skipped_straight_walk_fallback"
    assert info["warning"] and "near-rank-1" in info["warning"]

    # Default return_info=False remains a raw (3, 3) ndarray for backwards compatibility
    R_compat = level_fn(deg_rots, camera_centers=straight_cams)
    assert isinstance(R_compat, np.ndarray) and R_compat.shape == (3, 3)
    assert np.allclose(R_compat, np.eye(3), atol=1e-9)

    # Genuine 2D ring walk (s2/s1 ~= 1.0 >= 0.15) still runs PCA plane fallback cleanly
    ang = np.linspace(0.0, 2.0 * np.pi, 24, endpoint=False)
    tilt = np.radians(20.0)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, np.cos(tilt), -np.sin(tilt)], [0.0, np.sin(tilt), np.cos(tilt)]])
    ring = np.column_stack([5.0 * np.cos(ang), np.zeros_like(ang), 5.0 * np.sin(ang)]) @ Rx.T
    R_ring, ring_info = level_fn(deg_rots[:24] if len(deg_rots) >= 24 else np.stack([R_up, R_down] * 12, axis=0), camera_centers=ring, return_info=True)
    assert ring_info["skipped_straight_walk_fallback"] is False
    assert ring_info["method"] == "trajectory_plane_pca"
    assert ring_info["warning"] is None
    assert abs(np.linalg.det(R_ring) - 1.0) < 1e-6


def test_colab_upload_inside_try_finally_and_hq_wiring(tmp_path: Path) -> None:
    import os

    nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
    for idx, c in enumerate(code_cells):
        assert c.get("outputs") == [] and c.get("execution_count") is None
        ast.parse("".join(c["source"]), filename=f"cell_{idx}.py")

    cell2 = "".join(code_cells[1]["source"])
    assert "GPU_PRESET = 'auto' #@param ['auto', 't4_fast', 'l4_a100_hq', 'l4_hq']" in cell2
    # Upload MUST sit strictly inside the outer try: block via upload_video_in_workdir
    idx_try = cell2.index("\ntry:\n")
    idx_upload = cell2.index("upload_video_in_workdir(files.upload, WORK)")
    idx_outer_finally = cell2.rindex("\nfinally:\n")
    assert idx_try < idx_upload < idx_outer_finally
    assert "uploaded_paths" in cell2[idx_upload:idx_outer_finally]
    assert "uploaded_paths" in cell2[idx_outer_finally:]
    # Wired new helpers and CPU uint8 / hv cleanup in Cell 2
    for symbol in (
        "split_train_eval_indices(",
        "compute_masked_psnr_ssim(",
        "evaluate_capture_self_check(",
        "upload_video_in_workdir(",
        "return_info=True",
        "post_prune_heldout_masked_psnr_db",
        "post_prune_heldout_masked_ssim",
        "SELF-CHECK ERROR:",
        "'hv'",
    ):
        assert symbol in cell2, f"Missing {symbol} in Cell 2"

    # Behavioral test: when files.upload() writes a partial raw video to CWD and raises, cwd is restored and WORK cleanup removes it
    ns = _load_colab_helpers()
    upload_in_work = ns["upload_video_in_workdir"]
    orig_cwd = os.getcwd()
    work_dir = tmp_path / "scan_work"
    work_dir.mkdir()
    written_paths: list[Path] = []

    def _failing_upload() -> dict:
        partial = Path(os.getcwd()) / "partial_raw_phone.mp4"
        partial.write_bytes(b"RAW_VIDEO_BYTES")
        written_paths.append(partial)
        raise RuntimeError("Simulated interrupted upload")

    try:
        with pytest.raises(RuntimeError, match="Simulated interrupted upload"):
            upload_in_work(_failing_upload, work_dir)
        assert os.getcwd() == orig_cwd
        assert len(written_paths) == 1 and written_paths[0].is_relative_to(work_dir)
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
    assert not written_paths[0].exists()

    # Behavioral test: valid upload moves cleanly to work_dir and wipes upload_staging
    work_dir2 = tmp_path / "scan_work_ok"
    work_dir2.mkdir()
    name, vpath = upload_in_work(lambda: {"clip.mp4": b"FAKE_MP4_DATA"}, work_dir2)
    assert os.getcwd() == orig_cwd
    assert name == "clip.mp4" and vpath == work_dir2 / "clip.mp4" and vpath.read_bytes() == b"FAKE_MP4_DATA"
    assert not (work_dir2 / "upload_staging").exists()


def test_quality_tier_catalog_validation_and_sync(tmp_path: Path) -> None:
    # 1. Committed catalog validates and fails-closed defaults unverified scans to Tier B visual preview
    real_cat = strict_json_loads((ROOT / "config" / "published_scans.json").read_text(encoding="utf-8"))
    assert len(validate_published_catalog(real_cat)) >= 2

    # 2. Tier C (rejected) MUST fail closed
    c_entry = _make_base_entry("vilnius_tier_c_01")
    c_entry["quality_tier"] = "C"
    with pytest.raises(ValueError, match="quality_tier 'C'"):
        validate_published_catalog({"schema_version": "1.0.0", "scans": [c_entry]})

    # 3. Unknown tier fails closed
    bad_entry = _make_base_entry("vilnius_tier_bad_01")
    bad_entry["quality_tier"] = "D"
    with pytest.raises(ValueError, match="quality_tier must be one of"):
        validate_published_catalog({"schema_version": "1.0.0", "scans": [bad_entry]})

    # 4. Tier A without geometry PASS + held-out evidence MUST fail closed
    a_no_ev = _make_base_entry("vilnius_tier_a_noev")
    a_no_ev["quality_tier"] = "A"
    with pytest.raises(ValueError, match="geometry_gate == 'PASS'"):
        validate_published_catalog({"schema_version": "1.0.0", "scans": [a_no_ev]})

    a_fail_gate = copy.deepcopy(a_no_ev)
    a_fail_gate["quality_evidence"] = {
        "geometry_gate": "FAIL",
        "heldout_masked_psnr_db": 26.5,
        "heldout_frame_count": 12,
    }
    with pytest.raises(ValueError, match="geometry_gate == 'PASS'"):
        validate_published_catalog({"schema_version": "1.0.0", "scans": [a_fail_gate]})

    a_no_heldout = copy.deepcopy(a_no_ev)
    a_no_heldout["quality_evidence"] = {"geometry_gate": "PASS", "heldout_frame_count": 0}
    with pytest.raises(ValueError, match="heldout_masked_psnr_db"):
        validate_published_catalog({"schema_version": "1.0.0", "scans": [a_no_heldout]})

    # 5. End-to-end local sync propagates Tier A (verified) and defaulted Tier B (visual_preview)
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    out_dir = tmp_path / "out"

    rng = np.random.default_rng(19)
    pos = rng.normal(0.0, 2.0, size=(120, 3)).astype(np.float32)
    scales = np.full((120, 3), -2.5, dtype=np.float32)
    quats = np.tile(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32), (120, 1))
    alpha = np.full(120, 2.0, dtype=np.float32)
    rgb = rng.uniform(0.2, 0.8, size=(120, 3)).astype(np.float32)
    spz_bytes = encode_spz_v3_bytes(pos, scales, quats, alpha, rgb)
    cams = np.column_stack([np.zeros(8), np.full(8, -1.5), np.linspace(0.0, 12.0, 8)]).astype(np.float32)
    sparse_cams_bytes = json.dumps(
        [{"name": f"{i:04d}.jpg", "w2c_3x4": [[1, 0, 0, 0], [0, 1, 0, 1.5], [0, 0, 1, -float(i)]]} for i in range(8)]
    ).encode("utf-8")

    def _stage_entry(scan_id: str, extra: dict) -> dict:
        (cache_dir / f"{scan_id}.spz").write_bytes(spz_bytes)
        (cache_dir / f"{scan_id}.sparse_cams.json").write_bytes(sparse_cams_bytes)
        np.save(cache_dir / f"{scan_id}.align_pts.npy", pos)
        np.save(cache_dir / f"{scan_id}.camera_centers.npy", cams)
        e = _make_base_entry(scan_id)
        for k, fname in (
            ("spz", f"{scan_id}.spz"),
            ("sparse_cams", f"{scan_id}.sparse_cams.json"),
            ("align_pts", f"{scan_id}.align_pts.npy"),
            ("camera_centers", f"{scan_id}.camera_centers.npy"),
        ):
            raw = (cache_dir / fname).read_bytes()
            e["assets"][k]["sha256"] = hashlib.sha256(raw).hexdigest()
            e["assets"][k]["size_bytes"] = len(raw)
        e.update(extra)
        return e

    e_default_b = _stage_entry("vilnius_demo_b_01", {})
    e_failed_b = _stage_entry(
        "vilnius_fail_b_01",
        {"quality_tier": "B", "quality_evidence": {"geometry_gate": "FAIL", "heldout_masked_psnr_db": 19.5, "heldout_frame_count": 12}},
    )
    e_verified_a = _stage_entry(
        "vilnius_verified_a_01",
        {
            "quality_tier": "A",
            "quality_evidence": {
                "geometry_gate": "PASS",
                "heldout_masked_psnr_db": 27.4,
                "heldout_masked_ssim": 0.892,
                "heldout_frame_count": 37,
            },
        },
    )
    cat_path = tmp_path / "catalog.json"
    cat_path.write_text(json.dumps({"schema_version": "1.0.0", "scans": [e_default_b, e_failed_b, e_verified_a]}), encoding="utf-8")

    idx_out = sync_published_scans(cat_path, out_dir, local_cache_dir=cache_dir)
    by_id = {s["scan_id"]: s for s in idx_out["scans"]}
    assert by_id["vilnius_demo_b_01"]["quality_tier"] == "B"
    assert by_id["vilnius_demo_b_01"]["quality_status"] == "visual_preview"
    assert by_id["vilnius_fail_b_01"]["quality_tier"] == "B"
    assert "failed" in by_id["vilnius_fail_b_01"]["quality_note"].lower()
    assert by_id["vilnius_verified_a_01"]["quality_tier"] == "A"
    assert by_id["vilnius_verified_a_01"]["quality_status"] == "verified"
    assert by_id["vilnius_verified_a_01"]["quality_evidence"]["heldout_masked_psnr_db"] == pytest.approx(27.4)

    meta_b = strict_json_loads((out_dir / "vilnius_demo_b_01" / "meta.json").read_text(encoding="utf-8"))
    meta_a = strict_json_loads((out_dir / "vilnius_verified_a_01" / "meta.json").read_text(encoding="utf-8"))
    assert meta_b["quality_tier"] == "B" and "not yet verified" in meta_b["quality_note"].lower()
    assert meta_a["quality_tier"] == "A" and meta_a["quality_evidence"]["heldout_frame_count"] == 37


def test_viewer_honest_quality_tier_badges_and_js_syntax() -> None:
    spz_html = SPZ_HTML_PATH.read_text(encoding="utf-8")
    idx_html = INDEX_HTML_PATH.read_text(encoding="utf-8")

    for needle in (
        'id="quality-badge"',
        "function resolveQualityInfo(",
        "function updateQualityBadge(",
        "Tier B · Visual preview",
        "Tier A · Verified",
        "Held-out Eval",
        "qualityTier: qInfo.tier",
    ):
        assert needle in spz_html, f"Missing {needle!r} in viewer/spz.html"

    for needle in (
        "function resolveScanQuality(",
        "Tier B · Visual preview",
        "Tier A · Verified",
        "tier-pill",
        "pop-quality-note",
        "data-quality-tier=",
        "qualityTiers:",
    ):
        assert needle in idx_html, f"Missing {needle!r} in viewer/index.html"

    if shutil.which("node"):
        for html_path, html_text in ((SPZ_HTML_PATH, spz_html), (INDEX_HTML_PATH, idx_html)):
            m_mod = re.search(r'<script(?: type="module")?>(.*?)</script>', html_text, re.S)
            # Check all inline scripts in the HTML file
            for idx_s, script_body in enumerate(re.findall(r"<script(?:\s+type=\"module\")?>(.*?)</script>", html_text, re.S)):
                if not script_body.strip():
                    continue
                is_mod = 'type="module"' in html_text
                suffix = ".mjs" if (html_path == SPZ_HTML_PATH or "import " in script_body) else ".js"
                with tempfile.NamedTemporaryFile("w", suffix=suffix, delete=False, encoding="utf-8") as tf:
                    tf.write(script_body)
                    tmp_js = Path(tf.name)
                try:
                    chk = subprocess.run(["node", "--check", str(tmp_js)], capture_output=True, text=True)
                    assert chk.returncode == 0, f"{html_path.name} script #{idx_s} syntax error: {chk.stderr}"
                finally:
                    tmp_js.unlink(missing_ok=True)
