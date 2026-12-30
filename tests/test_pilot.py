"""Unit, security, geodetic, Sim(3) alignment, and optional live-GeoParquet tests (passes on clean clone)."""
from __future__ import annotations

import json
import math
import zipfile
from pathlib import Path

import duckdb
import numpy as np
import pyarrow.parquet as pq
import pytest
from shapely.geometry import LineString, Polygon

from pipeline.geo import (
    deterministic_wall_id,
    extract_exterior_walls,
    lks94_las07_to_wgs84_ellipsoidal,
    lks94_to_ecef,
    wgs84_to_lks94,
    write_geoparquet,
)
from pipeline.review_scan import (
    align_scan_to_lidar,
    check_ecef_vs_gps_plausibility,
    estimate_gravity_and_scale,
    evaluate_alignment_gates,
    extract_camera_up_prior,
    find_linked_buildings_and_walls,
    load_camera_up_prior,
    load_strict_points_npy,
    parse_strict_vlm_verdict,
    resolve_confined_output_dir,
    run_synthetic_self_test,
    safe_extract_bundle,
    validate_submission_draft,
    verify_remote_asset_sha256,
)
from pipeline.validate_schemas import strict_json_loads, validate_json_file, validate_jsonl_file

ROOT = Path(__file__).resolve().parent.parent
GATES = strict_json_loads((ROOT / "config" / "pilot_tile.json").read_text(encoding="utf-8"))["review_gates"]


def test_all_example_schemas_pass_and_wall_parent_consistent() -> None:
    assert validate_json_file(ROOT / "examples" / "sample_scan.json", "scan.schema.json") == []
    assert validate_jsonl_file(ROOT / "examples" / "sample_facade.jsonl", "facade.schema.json") == []
    assert validate_json_file(ROOT / "examples" / "sample_proposal.json", "proposal.schema.json") == []
    assert validate_json_file(ROOT / "examples" / "sample_manifest.json", "manifest.schema.json") == []

    sample = strict_json_loads((ROOT / "examples" / "sample_scan.json").read_text(encoding="utf-8"))
    linked = set(sample["linked_building_ids"])
    for wid in sample["replaced_wall_ids"]:
        parent_bid = wid.rsplit(":e", 1)[0]
        assert parent_bid in linked, f"replaced wall {wid} parent {parent_bid} missing from linked_building_ids"


def test_submission_draft_blocks_smuggled_signoff_traversal_and_ssrf(tmp_path: Path) -> None:
    base_draft = {
        "schema_version": "1.1.0",
        "scan_id": "vilnius_valid_01",
        "tile_id": "vilnius_582_6062",
        "base_release": "v2026.1",
        "asset_url": "https://cdn.open-vilnius-3d.example/scans/vilnius_valid_01.spz",
        "asset_sha256": "0" * 64,
        "asset_format": "spz",
        "asset_size_bytes": 4096,
        "license": "CC-BY-4.0",
        "captured_at": "2026-07-19",
        "contributor": {"github_handle": "contributor-1"},
        "capture_method": "colab_pycolmap_gsplat",
        "source_frame": "colmap_unnormalized_local",
        "axis_convention": "colmap_arbitrary_unaligned",
        "gps_prior_wgs84": [25.2772, 54.6945],
    }
    validate_submission_draft(base_draft)

    # Smuggling human_privacy_signoff in draft must fail
    smuggled = {**base_draft, "human_privacy_signoff": {"reviewer_handle": "fake", "signed_at": "2026-12-29T00:00:00Z"}}
    with pytest.raises(ValueError, match="Invalid submission_draft"):
        validate_submission_draft(smuggled)

    # Path traversal scan_id must fail BOTH schema validation and confinement check
    bad_id = {**base_draft, "scan_id": "../../escape"}
    with pytest.raises(ValueError):
        validate_submission_draft(bad_id)
    with pytest.raises(ValueError, match="escapes review root"):
        resolve_confined_output_dir(tmp_path, "../../escape")

    # Non-HTTPS and non-allowlisted SSRF URLs must be rejected before any network I/O
    with pytest.raises(ValueError, match="Disallowed"):
        verify_remote_asset_sha256("file:///etc/passwd", "0" * 64)
    with pytest.raises(ValueError, match="not in allowed"):
        verify_remote_asset_sha256("https://169.254.169.254/latest/meta-data/", "0" * 64)


def test_schema_enforces_formats_strict_json_and_privacy_gates(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        strict_json_loads('{"x": NaN}')

    bad_scan = json.loads((ROOT / "examples" / "sample_scan.json").read_text(encoding="utf-8"))
    bad_scan["captured_at"] = "not-a-date"
    p = tmp_path / "bad_scan.json"
    p.write_text(json.dumps(bad_scan), encoding="utf-8")
    assert validate_json_file(p, "scan.schema.json") != []

    bad_gdpr = json.loads((ROOT / "examples" / "sample_scan.json").read_text(encoding="utf-8"))
    bad_gdpr["qa_audit"]["gdpr_clear"] = False
    p.write_text(json.dumps(bad_gdpr), encoding="utf-8")
    assert validate_json_file(p, "scan.schema.json") != []

    bad_prop = json.loads((ROOT / "examples" / "sample_proposal.json").read_text(encoding="utf-8"))
    bad_prop["overlays"] = ["../secret.geojson"]
    p2 = tmp_path / "bad_prop.json"
    p2.write_text(json.dumps(bad_prop), encoding="utf-8")
    assert validate_json_file(p2, "proposal.schema.json") != []


def test_strict_vlm_parser_zip_slip_and_strict_npy(tmp_path: Path) -> None:
    res = parse_strict_vlm_verdict(
        {"gdpr_clear": "false", "geometry_ok": "true", "location_match": True, "weather": "sunny"},
        auditor="test",
    )
    assert res["gdpr_clear"] is False and res["geometry_ok"] is False and res["location_match"] is True

    zpath = tmp_path / "evil.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr("../escape.txt", "boom")
    with pytest.raises(ValueError, match="Zip-slip"):
        safe_extract_bundle(zpath, tmp_path / "out")

    bad_npy = tmp_path / "nan.npy"
    np.save(bad_npy, np.array([[0.0, 0.0, np.nan]] * 40))
    with pytest.raises(ValueError, match="NaN"):
        load_strict_points_npy(bad_npy)


def _load_colab_pure_helpers() -> dict:
    """Extract and execute the standalone pure-Python/NumPy helpers from colab/phone_to_spz_contributor.ipynb."""
    nb = json.loads((ROOT / "colab" / "phone_to_spz_contributor.ipynb").read_text(encoding="utf-8"))
    blocks: list[str] = []
    for cell in nb["cells"]:
        if cell.get("cell_type") != "code":
            continue
        src = "".join(cell.get("source", []))
        if "# --- PURE_HELPERS_START ---" in src and "# --- PURE_HELPERS_END ---" in src:
            start = src.index("# --- PURE_HELPERS_START ---")
            end = src.index("# --- PURE_HELPERS_END ---") + len("# --- PURE_HELPERS_END ---")
            blocks.append(src[start:end])
    assert len(blocks) == 1, f"Expected exactly 1 PURE_HELPERS block in Colab notebook, found {len(blocks)}"
    ns: dict = {}
    exec(compile(blocks[0], "colab/phone_to_spz_contributor.ipynb:pure_helpers", "exec"), ns)
    return ns


def test_colab_notebook_validity_and_cleanup_contract() -> None:
    import ast
    import re

    nb = json.loads((ROOT / "colab" / "phone_to_spz_contributor.ipynb").read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
    assert len(code_cells) >= 2
    for idx, cell in enumerate(code_cells):
        assert cell.get("outputs") == [], f"Code cell {idx} must have empty outputs"
        assert cell.get("execution_count") is None, f"Code cell {idx} must have null execution_count"
        ast.parse("".join(cell["source"]), filename=f"colab_cell_{idx}.py")

    joined = "\n".join("".join(c["source"]) for c in nb["cells"])
    assert "res.masks.xy" in joined
    assert "reader_opts.mask_path" in joined
    assert "SIMPLE_PINHOLE" in joined
    assert "match_exhaustive" in joined and "match_sequential" in joined
    assert "packed=False" in joined
    assert "torch.abs(pred - gt) * msk" in joined
    assert "ply_to_spz" in joined
    assert "camera_centers.npy" in joined
    assert "sparse_cams.json" in joined
    assert "colmap_arbitrary_unaligned" in joined
    assert "GPU_PRESET" in joined and "MAX_DIM" in joined and "TARGET_FRAMES" in joined and "ITERATIONS" in joined
    assert "finally:" in joined
    before_finally, after_finally = joined.split("finally:", 1)
    assert "VIDEO_PATH.unlink(missing_ok=True)" in before_finally
    assert "COLAB_DEFAULT_UPLOAD.unlink(missing_ok=True)" in before_finally
    assert "VIDEO_PATH.unlink(missing_ok=True)" in after_finally
    assert "COLAB_DEFAULT_UPLOAD.unlink(missing_ok=True)" in after_finally
    assert "preview" not in joined.split("ZipFile(BUNDLE_ZIP")[1].split("finally:")[0].lower()
    assert "reg_image_ids" in joined
    assert "post_prune_masked_PSNR" in joined

    # Standalone & privacy invariants: zero repo imports, zero Google Drive mounts/IDs or email addresses
    assert "import pipeline" not in joined and "from pipeline" not in joined
    for forbidden in (
        "open_vilnius_3d_drill",
        "drive.mount",
        "/content/drive",
        "google.colab import drive",
        "drive.google.com",
        "colab.research.google.com/drive/",
        "gdown",
    ):
        assert forbidden not in joined, f"Forbidden personal/Drive token leaked into notebook: {forbidden!r}"
    assert "GITHUB_HANDLE = '' #@param" in joined
    assert not re.search(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", joined), "Email address leaked into notebook"
    assert not re.search(
        r"(?:drive/folders/|/file/d/|/drive/|[?&]id=)[A-Za-z0-9_-]{20,}", joined
    ), "Google Drive ID pattern leaked into notebook"

    # Every pure helper defined in Cell 1 must be wired into Cell 1/Cell 2 execution
    ns = _load_colab_pure_helpers()
    expected_helpers = (
        "resolve_gpu_preset",
        "detect_hdr_stream",
        "build_ffmpeg_extract_vf",
        "choose_colmap_matcher",
        "prune_outlier_cameras",
        "compute_robust_scene_scale",
        "compute_means_lr",
        "rotmat_to_quat_wxyz",
        "quat_to_rotmat_wxyz",
        "quat_mul_wxyz",
        "compute_horizon_level_rotation",
        "apply_level_rotation_to_scene",
        "prune_gaussians_for_export",
    )
    for fn_name in expected_helpers:
        assert callable(ns.get(fn_name)), f"Missing pure helper {fn_name} in notebook"
    cell2_src = "".join(code_cells[1]["source"])
    for fn_name in (
        "resolve_gpu_preset",
        "detect_hdr_stream",
        "build_ffmpeg_extract_vf",
        "choose_colmap_matcher",
        "prune_outlier_cameras",
        "compute_robust_scene_scale",
        "compute_means_lr",
        "compute_horizon_level_rotation",
        "apply_level_rotation_to_scene",
        "prune_gaussians_for_export",
    ):
        assert f"{fn_name}(" in cell2_src, f"Pure helper {fn_name} is defined but not called in Cell 2"


def test_colab_hdr_tonemap_matcher_and_gpu_presets() -> None:
    ns = _load_colab_pure_helpers()
    detect_hdr_stream = ns["detect_hdr_stream"]
    build_ffmpeg_extract_vf = ns["build_ffmpeg_extract_vf"]
    choose_colmap_matcher = ns["choose_colmap_matcher"]
    resolve_gpu_preset = ns["resolve_gpu_preset"]

    # 1. HLG (Pixel 11 Pro / iPhone Dolby Vision 8.4) HDR -> BT.709 SDR Hable filter
    hlg_probe = {
        "streams": [
            {"codec_type": "audio", "codec_name": "aac"},
            {
                "codec_type": "video",
                "codec_name": "hevc",
                "pix_fmt": "yuv420p10le",
                "color_transfer": "arib-std-b67",
                "color_primaries": "bt2020",
                "color_space": "bt2020nc",
                "color_range": "tv",
            },
        ]
    }
    hlg_meta = detect_hdr_stream(hlg_probe)
    assert hlg_meta["is_hdr"] is True and hlg_meta["color_transfer"] == "arib-std-b67"
    vf_hlg, tm_hlg = build_ffmpeg_extract_vf(
        1600,
        color_transfer=hlg_meta["color_transfer"],
        color_primaries=hlg_meta["color_primaries"],
        color_space=hlg_meta["color_space"],
        color_range=hlg_meta["color_range"],
    )
    assert tm_hlg is True
    assert "fps=8," in vf_hlg and "min(1600,iw)" in vf_hlg
    assert "zscale=tin=arib-std-b67:pin=bt2020:min=bt2020nc:rin=tv:t=linear:npl=100" in vf_hlg
    assert "tonemap=tonemap=hable:desat=0" in vf_hlg
    assert "zscale=t=bt709:m=bt709:r=tv,format=yuv420p" in vf_hlg

    # 2. PQ (HDR10) with full range -> BT.709 SDR Hable filter
    pq_probe = {
        "streams": [
            {
                "codec_type": "video",
                "codec_name": "hevc",
                "pix_fmt": "yuv420p10le",
                "color_transfer": "smpte2084",
                "color_primaries": "bt2020",
                "color_space": "bt2020nc",
                "color_range": "pc",
            }
        ]
    }
    pq_meta = detect_hdr_stream(pq_probe)
    assert pq_meta["is_hdr"] is True
    vf_pq, tm_pq = build_ffmpeg_extract_vf(
        1280,
        color_transfer=pq_meta["color_transfer"],
        color_primaries=pq_meta["color_primaries"],
        color_space=pq_meta["color_space"],
        color_range=pq_meta["color_range"],
    )
    assert tm_pq is True
    assert "zscale=tin=smpte2084:pin=bt2020:min=bt2020nc:rin=pc:t=linear:npl=100" in vf_pq
    assert "tonemap=tonemap=hable:desat=0" in vf_pq and "zscale=t=bt709:m=bt709:r=tv,format=yuv420p" in vf_pq

    # 3. SDR video, odd MAX_DIM even-rounding, untagged 10-bit BT.2020 warning, & HDR fallback
    sdr_meta = detect_hdr_stream({"streams": [{"codec_type": "video", "codec_name": "h264", "color_transfer": "bt709"}]})
    assert sdr_meta["is_hdr"] is False and sdr_meta["warn_untagged_bt2020"] is False
    vf_sdr, tm_sdr = build_ffmpeg_extract_vf(1281, color_transfer=sdr_meta["color_transfer"])
    assert tm_sdr is False
    assert vf_sdr.startswith("fps=8,scale=") and "min(1280,iw)" in vf_sdr
    assert "zscale" not in vf_sdr and "tonemap" not in vf_sdr

    untagged_bt2020 = detect_hdr_stream(
        {"streams": [{"codec_type": "video", "codec_name": "hevc", "pix_fmt": "yuv420p10le", "color_primaries": "bt2020"}]}
    )
    assert untagged_bt2020["is_hdr"] is False and untagged_bt2020["warn_untagged_bt2020"] is True

    vf_fb, tm_fb = build_ffmpeg_extract_vf(1600, color_transfer="arib-std-b67", enable_hdr_tonemap=False)
    assert tm_fb is False and "zscale" not in vf_fb
    with pytest.raises(ValueError, match="No video stream"):
        detect_hdr_stream({"streams": [{"codec_type": "audio"}]})

    # 4. COLMAP matcher threshold
    assert choose_colmap_matcher(80) == "exhaustive"
    assert choose_colmap_matcher(150) == "exhaustive"
    assert choose_colmap_matcher(151) == "sequential"

    # 5. GPU presets (T4 < 20 GB vs L4/A100 >= 20 GB) + explicit non-zero overrides
    p_t4 = resolve_gpu_preset("auto", vram_gb=14.6, cpu_count=2)
    assert p_t4["effective_preset"] == "t4_fast"
    assert (p_t4["max_dim"], p_t4["target_frames"], p_t4["iterations"], p_t4["max_jobs"]) == (1280, 80, 7000, 2)

    p_t4_8cpu = resolve_gpu_preset("auto", vram_gb=15.0, cpu_count=8)
    assert p_t4_8cpu["max_jobs"] == 4

    p_l4 = resolve_gpu_preset("auto", vram_gb=22.0, cpu_count=12)
    assert p_l4["effective_preset"] == "l4_a100_hq"
    assert (p_l4["max_dim"], p_l4["target_frames"], p_l4["iterations"], p_l4["max_jobs"]) == (1600, 100, 10000, 8)

    p_a100_fast = resolve_gpu_preset("t4_fast", vram_gb=40.0, cpu_count=12)
    assert p_a100_fast["effective_preset"] == "t4_fast"
    assert (p_a100_fast["max_dim"], p_a100_fast["target_frames"], p_a100_fast["iterations"], p_a100_fast["max_jobs"]) == (1280, 80, 7000, 4)

    p_override = resolve_gpu_preset("auto", vram_gb=14.6, cpu_count=2, max_dim=1440, target_frames=90, iterations=8500)
    assert (p_override["max_dim"], p_override["target_frames"], p_override["iterations"]) == (1440, 90, 8500)

    p_partial = resolve_gpu_preset("l4_a100_hq", vram_gb=22.0, cpu_count=12, max_dim=1280, target_frames=0, iterations=5000)
    assert (p_partial["max_dim"], p_partial["target_frames"], p_partial["iterations"]) == (1280, 100, 5000)

    with pytest.raises(ValueError, match="Unsupported GPU_PRESET"):
        resolve_gpu_preset("h200_turbo", vram_gb=80.0)
    with pytest.raises(ValueError, match=">= 0"):
        resolve_gpu_preset("auto", vram_gb=22.0, max_dim=-1)


def test_colab_outlier_camera_pruning_scene_scale_and_lr_decay() -> None:
    ns = _load_colab_pure_helpers()
    prune_outlier_cameras = ns["prune_outlier_cameras"]
    compute_robust_scene_scale = ns["compute_robust_scene_scale"]
    compute_means_lr = ns["compute_means_lr"]

    # 1. Survives real Kareiviu Run-1 failure mode: 99 normal walk cameras + 1 camera at 12,000 units
    t = np.linspace(-5.0, 5.0, 99)
    good_cams = np.column_stack([t, np.sin(t) * 0.2, t * 0.4])
    cams_with_outlier = np.vstack([good_cams, np.array([[12000.0, -3000.0, 2000.0]])])
    keep_mask, stats = prune_outlier_cameras(cams_with_outlier)
    assert stats["kept_count"] == 99 and stats["dropped_count"] == 1
    assert keep_mask[:99].all() and not keep_mask[99]
    assert stats["safety_guard_triggered"] is False

    pruned_cams = cams_with_outlier[keep_mask]
    scene_scale, cam_med = compute_robust_scene_scale(pruned_cams)
    assert 4.0 <= scene_scale <= 7.5, f"Expected robust scene_scale ~5.6, got {scene_scale}"
    assert np.allclose(cam_med, np.median(good_cams, axis=0), atol=1e-6)

    # 2. 10% wild outliers (10 of 100 cameras at 12,000 units) are ALL dropped cleanly without contaminating p85
    good_90 = np.column_stack([np.linspace(-5.0, 5.0, 90), np.zeros(90), np.linspace(-2.0, 2.0, 90)])
    outliers_10 = np.tile(np.array([[12000.0, -4000.0, 3000.0]]), (10, 1))
    keep_10pct, stats_10pct = prune_outlier_cameras(np.vstack([good_90, outliers_10]))
    assert stats_10pct["kept_count"] == 90 and stats_10pct["dropped_count"] == 10
    assert keep_10pct[:90].all() and not keep_10pct[90:].any()

    # 3. Small trajectory (8 good + 1 12,000-unit outlier) uses p75 so single outlier cannot contaminate threshold
    small_cams = np.vstack([np.column_stack([np.linspace(-2.0, 2.0, 8), np.zeros(8), np.zeros(8)]), [[12000.0, 0.0, 0.0]]])
    keep_small, stats_small = prune_outlier_cameras(small_cams)
    assert stats_small["kept_count"] == 8 and keep_small[:8].all() and not keep_small[8]

    # 3. Valid pause-and-walk trajectory (60 clustered + 40 walking away smoothly) keeps all 100 cameras
    paused = np.column_stack([np.linspace(-0.2, 0.2, 60), np.zeros(60), np.zeros(60)])
    walk = np.column_stack([np.linspace(0.5, 15.0, 40), np.zeros(40), np.zeros(40)])
    keep_valid, stats_valid = prune_outlier_cameras(np.vstack([paused, walk]))
    assert stats_valid["dropped_count"] == 0 and keep_valid.all()

    # 4. Non-finite camera is dropped cleanly; tiny camera cloud clamps scene_scale floor to 1.0
    cams_nan = np.vstack([good_cams[:20], [[np.nan, 0.0, 0.0]]])
    keep_nan, _ = prune_outlier_cameras(cams_nan)
    assert keep_nan[:20].all() and not keep_nan[20]
    tiny_scale, _ = compute_robust_scene_scale(np.zeros((10, 3)))
    assert tiny_scale == 1.0

    # 5. Exponential means LR decay: 1.6e-4 * scale -> 1.6e-6 * scale
    lr0 = compute_means_lr(0, 10000, 6.34)
    lr_mid = compute_means_lr(4999, 10000, 6.34)
    lr_end = compute_means_lr(9999, 10000, 6.34)
    assert abs(lr0 - 1.6e-4 * 6.34) < 1e-12
    assert abs(lr_end - 1.6e-6 * 6.34) < 1e-12
    assert abs(lr_mid - 1.6e-5 * 6.34) < 1e-7
    assert lr0 > lr_mid > lr_end


def test_colab_so3_horizon_leveling_and_floater_pruning() -> None:
    from scipy.spatial.transform import Rotation
    from pipeline.spz_preview import encode_spz_v3_bytes, load_spz_bytes, verify_spz_against_align_pts

    ns = _load_colab_pure_helpers()
    rotmat_to_quat_wxyz = ns["rotmat_to_quat_wxyz"]
    quat_to_rotmat_wxyz = ns["quat_to_rotmat_wxyz"]
    quat_mul_wxyz = ns["quat_mul_wxyz"]
    compute_horizon_level_rotation = ns["compute_horizon_level_rotation"]
    apply_level_rotation_to_scene = ns["apply_level_rotation_to_scene"]
    prune_gaussians_for_export = ns["prune_gaussians_for_export"]

    rng = np.random.default_rng(2026)

    # 1. Build a handheld walk tilted by 28 deg roll + 19 deg pitch in COLMAP (-Y up / +Y down)
    R_tilt = Rotation.from_euler("xz", [19.0, 28.0], degrees=True).as_matrix()
    n_cams = 32
    yaws = np.linspace(-0.35, 0.35, n_cams)
    # Level cameras walk horizontally in XZ (y=0) with canonical camera-down = [0, 1, 0], then world is tilted by R_tilt
    cams_flat = np.column_stack([np.linspace(-6.0, 6.0, n_cams), rng.normal(0.0, 0.05, n_cams), np.sin(yaws) * 2.0])
    cams_tilted = cams_flat @ R_tilt.T
    w2c_rots = []
    sparse_cams_raw = []
    for i, yaw in enumerate(yaws):
        # Level camera-to-world: yaw around Y keeps camera +Y == [0, 1, 0]
        R_c2w_flat = Rotation.from_euler("y", float(yaw), degrees=False).as_matrix()
        R_c2w_tilted = R_tilt @ R_c2w_flat
        R_w2c_tilted = R_c2w_tilted.T
        t_w2c = -(R_w2c_tilted @ cams_tilted[i])
        w2c_rots.append(R_w2c_tilted)
        sparse_cams_raw.append(
            {
                "name": f"{i:04d}.jpg",
                "camera_id": 1,
                "model": "SIMPLE_PINHOLE",
                "width": 900,
                "height": 1600,
                "params": [1360.0, 450.0, 800.0],
                "center_xyz": cams_tilted[i].tolist(),
                "w2c_3x4": np.hstack([R_w2c_tilted, t_w2c[:, None]]).tolist(),
            }
        )
    w2c_rots_arr = np.stack(w2c_rots, axis=0)

    R_level = compute_horizon_level_rotation(w2c_rots_arr, camera_centers=cams_tilted)
    assert abs(float(np.linalg.det(R_level)) - 1.0) < 1e-10
    assert float(np.max(np.abs(R_level.T @ R_level - np.eye(3)))) < 1e-10
    # Mean camera-down in leveled world must align with canonical [0, 1, 0]
    leveled_downs = np.array([R_level @ (R.T[:, 1]) for R in w2c_rots_arr])
    mean_leveled_down = leveled_downs.mean(axis=0)
    mean_leveled_down /= np.linalg.norm(mean_leveled_down)
    assert np.allclose(mean_leveled_down, [0.0, 1.0, 0.0], atol=1e-6)

    # 2. Verify ellipsoid covariance invariance (R(q') S^2 R(q')^T == R_level Sigma R_level^T),
    #    sparse_cams projection invariance, AND verify_spz_against_align_pts consistency!
    n_pts = 400
    means_tilted = (
        np.column_stack([rng.uniform(-6, 6, n_pts), rng.uniform(-3, 0.5, n_pts), rng.uniform(3, 9, n_pts)]) @ R_tilt.T
    ).astype(np.float32)
    align_pts_tilted = means_tilted[:200].copy()
    rots_rand = Rotation.random(n_pts, random_state=rng).as_matrix()
    quats_wxyz = np.array([rotmat_to_quat_wxyz(Rm) for Rm in rots_rand], dtype=np.float32)
    scales_lin = rng.uniform(0.05, 0.4, size=(n_pts, 3)).astype(np.float64)

    leveled = apply_level_rotation_to_scene(
        R_level,
        means_tilted,
        quats_wxyz,
        align_pts_tilted,
        cams_tilted,
        sparse_cams=sparse_cams_raw,
    )
    assert np.allclose(leveled["means"], means_tilted @ R_level.T, atol=1e-5)
    assert np.allclose(leveled["align_pts"], align_pts_tilted @ R_level.T, atol=1e-5)
    assert np.allclose(leveled["camera_centers"], cams_tilted @ R_level.T, atol=1e-5)

    # Ellipsoid covariance invariance across sampled Gaussians (plus scipy cross-check)
    for k in range(25):
        R_old = quat_to_rotmat_wxyz(quats_wxyz[k])
        R_new = quat_to_rotmat_wxyz(leveled["quats_wxyz"][k])
        q_new_xyzw = [leveled["quats_wxyz"][k, 1], leveled["quats_wxyz"][k, 2], leveled["quats_wxyz"][k, 3], leveled["quats_wxyz"][k, 0]]
        R_new_scipy = Rotation.from_quat(q_new_xyzw).as_matrix()
        assert np.allclose(R_new, R_new_scipy, atol=1e-5)
        S2 = np.diag(scales_lin[k] ** 2)
        sigma_expected = R_level @ (R_old @ S2 @ R_old.T) @ R_level.T
        sigma_actual = R_new @ S2 @ R_new.T
        assert np.allclose(sigma_actual, sigma_expected, atol=1e-5)

    # Every sparse_cam must keep exact camera-space projection of world points AND center_xyz == -R^T t
    sample_w = means_tilted[:10].astype(np.float64)
    sample_w_lev = sample_w @ R_level.T
    for old_c, new_c in zip(sparse_cams_raw, leveled["sparse_cams"]):
        w2c_old = np.array(old_c["w2c_3x4"], dtype=np.float64)
        w2c_new = np.array(new_c["w2c_3x4"], dtype=np.float64)
        c_new = np.array(new_c["center_xyz"], dtype=np.float64)
        assert np.allclose(c_new, R_level @ np.array(old_c["center_xyz"]), atol=1e-6)
        assert np.allclose(-(w2c_new[:, :3].T @ w2c_new[:, 3]), c_new, atol=1e-6)
        proj_old = (sample_w @ w2c_old[:, :3].T) + w2c_old[:, 3]
        proj_new = (sample_w_lev @ w2c_new[:, :3].T) + w2c_new[:, 3]
        assert np.allclose(proj_new, proj_old, atol=1e-6)
        assert np.allclose(new_c["down_xyz"], w2c_new[1, :3], atol=1e-10)
        assert np.allclose(new_c["forward_xyz"], w2c_new[2, :3], atol=1e-10)
    assert np.allclose(np.mean([c["down_xyz"] for c in leveled["sparse_cams"]], axis=0), [0.0, 1.0, 0.0], atol=1e-6)

    # SPZ round-trip consistency check (matches review_scan.py verify_spz_against_align_pts)
    q_xyzw_lev = np.column_stack([leveled["quats_wxyz"][:, 1:4], leveled["quats_wxyz"][:, 0]])
    spz_bytes = encode_spz_v3_bytes(
        leveled["means"],
        np.log(scales_lin).astype(np.float32),
        q_xyzw_lev.astype(np.float32),
        np.full(n_pts, 0.9, dtype=np.float32),
        np.full((n_pts, 3), 0.6, dtype=np.float32),
    )
    cloud = load_spz_bytes(spz_bytes)
    consistency = verify_spz_against_align_pts(cloud, leveled["align_pts"])
    assert consistency["consistent"] is True and consistency["normalized_median_nn_error"] < 0.005

    # 3. Consistent upward camera pitch (10 deg) + 20 deg world roll: still SO(3) and removes roll cleanly
    R_pitch_roll_world = Rotation.from_euler("z", 20.0, degrees=True).as_matrix()
    R_cam_pitch = Rotation.from_euler("x", 10.0, degrees=True).as_matrix()
    pitched_w2cs = np.stack([(R_pitch_roll_world @ Rotation.from_euler("y", float(y)).as_matrix() @ R_cam_pitch).T for y in np.linspace(-0.2, 0.2, 12)], axis=0)
    R_level_pr = compute_horizon_level_rotation(pitched_w2cs)
    assert abs(float(np.linalg.det(R_level_pr)) - 1.0) < 1e-10
    pr_leveled_down = np.mean([R_level_pr @ (R.T[:, 1]) for R in pitched_w2cs], axis=0)
    pr_leveled_down /= np.linalg.norm(pr_leveled_down)
    assert np.allclose(pr_leveled_down, [0.0, 1.0, 0.0], atol=1e-6)

    # 4. 180-deg upside-down edge case + degenerate mean-down PCA fallback
    R_upside_down = np.diag([1.0, -1.0, -1.0])  # camera +Y points to [0, -1, 0], det=+1
    R_flip = compute_horizon_level_rotation(np.repeat(R_upside_down[None, :, :], 5, axis=0))
    assert abs(float(np.linalg.det(R_flip)) - 1.0) < 1e-10
    assert np.allclose(R_flip @ np.array([0.0, -1.0, 0.0]), [0.0, 1.0, 0.0], atol=1e-10)

    angles = np.linspace(0.0, 2.0 * math.pi, 8, endpoint=False)
    ring_flat = np.column_stack([3.0 * np.cos(angles), np.zeros(8), 3.0 * np.sin(angles)])
    ring_tilted = ring_flat @ R_tilt.T
    # Half cameras upright, half inverted -> mean_down == [0, 0, 0] triggers camera-trajectory PCA fallback
    deg_rots = []
    for idx in range(8):
        R_base = R_tilt if idx % 2 == 0 else (R_tilt @ np.diag([1.0, -1.0, -1.0]))
        deg_rots.append(R_base.T)
    R_pca = compute_horizon_level_rotation(np.stack(deg_rots, axis=0), camera_centers=ring_tilted)
    assert abs(float(np.linalg.det(R_pca)) - 1.0) < 1e-10
    assert np.allclose(R_pca @ (R_tilt @ np.array([0.0, 1.0, 0.0])), [0.0, 1.0, 0.0], atol=1e-6)

    # Reject improper reflection in apply_level_rotation_to_scene
    with pytest.raises(ValueError, match="SO\\(3\\)"):
        apply_level_rotation_to_scene(np.diag([1.0, -1.0, 1.0]), means_tilted, quats_wxyz, align_pts_tilted, cams_tilted)

    # 4. Large-floater pruning + 50% safety floor + max_gaussians cap
    scene_scale = 6.0
    cam_med = np.array([0.0, 0.0, 0.0])
    n_good = 1000
    good_m = rng.uniform(-8.0, 8.0, size=(n_good, 3))
    good_s = np.log(rng.uniform(0.02, 0.15, size=(n_good, 3)))
    good_o = np.full(n_good, 2.0)  # sigmoid(2.0) ~ 0.88

    low_op_m, low_op_s, low_op_o = np.zeros((30, 3)), np.full((30, 3), -3.0), np.full(30, -5.0)
    big_s_m, big_s_s, big_s_o = np.zeros((25, 3)), np.log(np.full((25, 3), 0.25 * scene_scale)), np.full(25, 3.0)
    far_m, far_s, far_o = np.full((20, 3), 30.0), np.full((20, 3), -3.0), np.full(20, 3.0)
    nan_m, nan_s, nan_o = np.full((5, 3), np.nan), np.full((5, 3), -3.0), np.full(5, 3.0)

    all_m = np.vstack([good_m, low_op_m, big_s_m, far_m, nan_m])
    all_s = np.vstack([good_s, low_op_s, big_s_s, far_s, nan_s])
    all_o = np.concatenate([good_o, low_op_o, big_s_o, far_o, nan_o])
    idx_keep, pstats = prune_gaussians_for_export(all_m, all_s, all_o, cam_median=cam_med, scene_scale=scene_scale)
    assert pstats["safety_floor_triggered"] is False
    assert pstats["dropped_nonfinite"] == 5
    assert pstats["dropped_low_opacity"] == 30
    assert pstats["dropped_large_scale"] == 25
    assert pstats["dropped_far_dist"] == 20
    assert len(idx_keep) == n_good and np.array_equal(idx_keep, np.arange(n_good))

    # Safety floor case A: 80% of scene sits past 4*scene_scale -> relaxes dist while still dropping giant scales
    unusual_m = np.vstack([np.zeros((150, 3)), np.full((800, 3), 40.0), np.zeros((50, 3))])
    unusual_s = np.vstack([np.full((950, 3), -3.0), np.log(np.full((50, 3), 0.5 * scene_scale))])
    unusual_o = np.full(1000, 2.5)
    idx_u, ustats = prune_gaussians_for_export(unusual_m, unusual_s, unusual_o, cam_median=cam_med, scene_scale=scene_scale)
    assert ustats["safety_floor_triggered"] is True and ustats["fallback_mode"] == "relaxed_dist"
    assert len(idx_u) == 950  # dropped the 50 giant scales, preserved >= 50% of scene

    # Safety floor case B: >50% of total Gaussians are low-opacity (alpha <= 0.05) AND opaque ones fail scale+dist:
    # opaque-set floor keeps ALL opaque Gaussians without ever re-adding near-transparent ones!
    mix_m = np.vstack([np.zeros((100, 3)), np.full((200, 3), 50.0), np.zeros((700, 3))])
    mix_s = np.vstack([np.full((100, 3), -3.0), np.log(np.full((200, 3), 0.5 * scene_scale)), np.full((700, 3), -3.0)])
    mix_o = np.concatenate([np.full(300, 3.0), np.full(700, -4.5)])  # 300 opaque, 700 transparent (alpha~0.011)
    idx_m, mstats = prune_gaussians_for_export(mix_m, mix_s, mix_o, cam_median=cam_med, scene_scale=scene_scale)
    assert mstats["safety_floor_triggered"] is True and mstats["fallback_mode"] == "relaxed_scale_and_dist"
    assert len(idx_m) == 300 and np.array_equal(idx_m, np.arange(300))

    # Safety floor case C: degenerate all-low-opacity cloud falls back to top 50% finite (non-empty export)
    all_low_m = np.vstack([np.zeros((100, 3)), np.full((900, 3), 50.0)])
    all_low_s = np.vstack([np.full((100, 3), -3.0), np.log(np.full((900, 3), 0.5 * scene_scale))])
    all_low_o = np.concatenate([np.full(100, -3.2), np.linspace(-5.0, -3.5, 900)])
    idx_h, hstats = prune_gaussians_for_export(all_low_m, all_low_s, all_low_o, cam_median=cam_med, scene_scale=scene_scale)
    assert hstats["safety_floor_triggered"] is True and hstats["fallback_mode"] == "top_ranked_floor"
    assert len(idx_h) == 500
    assert set(range(100)).issubset(set(idx_h.tolist()))  # all 100 in-bounds finite Gaussians preserved first

    # Max-Gaussian cap selects top-K by opacity
    idx_cap, _ = prune_gaussians_for_export(good_m, good_s, np.linspace(0.5, 5.0, n_good), cam_median=cam_med, scene_scale=scene_scale, max_gaussians=120)
    assert len(idx_cap) == 120 and idx_cap.min() >= n_good - 120

    # Quick quaternion product sanity
    q_a = rotmat_to_quat_wxyz(Rotation.from_euler("x", 37, degrees=True).as_matrix())
    q_b = rotmat_to_quat_wxyz(Rotation.from_euler("z", -61, degrees=True).as_matrix())
    assert np.allclose(quat_to_rotmat_wxyz(quat_mul_wxyz(q_a, q_b)), quat_to_rotmat_wxyz(q_a) @ quat_to_rotmat_wxyz(q_b), atol=1e-12)


def test_wall_id_boundary_vertex_edit_and_courtyards() -> None:
    w1 = deterministic_wall_id("grpk:TEST-1", 582305.02, 6062936.04, 582320.01, 6062940.03)
    w2 = deterministic_wall_id("grpk:TEST-1", 582320.03, 6062939.98, 582304.99, 6062936.01)
    assert w1 == w2
    # Quantization bin crossing & vertex edit both change release-scoped edge hash
    assert deterministic_wall_id("grpk:T", 582305.049, 6062936.0, 582320.0, 6062940.0) != deterministic_wall_id(
        "grpk:T", 582305.051, 6062936.0, 582320.0, 6062940.0
    )
    assert deterministic_wall_id("grpk:T", 582305.0, 6062936.0, 582320.0, 6062940.0) != deterministic_wall_id(
        "grpk:T", 582305.0, 6062936.0, 582320.5, 6062940.0
    )

    courtyard_poly = Polygon(
        [(582000, 6062000), (582040, 6062000), (582040, 6062040), (582000, 6062040)],
        [[(582010, 6062010), (582010, 6062030), (582030, 6062030), (582030, 6062010)]],
    )
    walls = extract_exterior_walls("grpk:COURTYARD", courtyard_poly)
    assert sum(1 for w in walls if not w["is_courtyard"]) == 4
    assert sum(1 for w in walls if w["is_courtyard"]) == 4


def test_vilnius_geoid_ecef_position_and_orientation_physics() -> None:
    lon, lat, h_ellip, datum = lks94_las07_to_wgs84_ellipsoidal(582305.0, 6062936.0, 118.0)
    assert abs(lon - 25.2768) < 0.001 and abs(lat - 54.6961) < 0.001
    assert 24.0 <= (h_ellip - 118.0) <= 26.5
    assert "LAS07" in datum

    # Verify sample_scan.json ECEF BOTH sits at Municipality AND maps local +Z to Vilnius outward vertical!
    sample = strict_json_loads((ROOT / "examples" / "sample_scan.json").read_text(encoding="utf-8"))
    M = np.array(sample["alignment"]["matrix_4x4_row_major"], dtype=np.float64).reshape(4, 4)
    delta = check_ecef_vs_gps_plausibility(sample["alignment"]["matrix_4x4_row_major"], sample["gps_prior_wgs84"], 118.4)
    assert delta < 15.0

    # Local +Z column in ENU->ECEF rotation must align with unit outward normal at (lon, lat)
    z_col = M[:3, 2]
    lam, phi = math.radians(sample["gps_prior_wgs84"][0]), math.radians(sample["gps_prior_wgs84"][1])
    expected_up = np.array([math.cos(phi) * math.cos(lam), math.cos(phi) * math.sin(lam), math.sin(phi)])
    assert float(np.dot(z_col, expected_up)) > 0.9999
    assert abs(float(np.linalg.det(M[:3, :3])) - 1.0) < 1e-4


def test_production_alignment_gate_positive_and_negative_cases() -> None:
    # 1. Positive non-metric tilted recovery + flat-ground rejection
    assert run_synthetic_self_test() == 0

    rng = np.random.default_rng(99)
    cx, cy, cz = 582305.0, 6062936.0, 118.0
    lidar_g = np.column_stack([rng.uniform(-25, 25, 10000), rng.uniform(-25, 25, 10000), np.zeros(10000)]) + [cx, cy, cz]

    # 2. Wrong-street rejection via shared production gate predicate
    lidar_f_single = np.column_stack([rng.uniform(-20, 20, 3000), np.full(3000, 22.0), rng.uniform(1, 12, 3000)]) + [cx, cy, cz]
    sg = np.column_stack([rng.uniform(-4, 4, 400), rng.uniform(-12, 12, 400), np.zeros(400)])
    sf_alley = np.vstack([
        np.column_stack([np.full(500, -4.0), rng.uniform(-12, 12, 500), rng.uniform(1, 12, 500)]),
        np.column_stack([np.full(500, 4.0), rng.uniform(-12, 12, 500), rng.uniform(1, 12, 500)]),
    ])
    cams = np.column_stack([np.zeros(20), np.linspace(-8, 8, 20), np.full(20, 1.55)])
    res_wrong = align_scan_to_lidar(np.vstack([sg, sf_alley]), lidar_g, lidar_f_single, (cx, cy), camera_centers=cams)
    ok_wrong, reasons_wrong = evaluate_alignment_gates(res_wrong, GATES)
    assert not ok_wrong, f"Wrong-street scan unexpectedly passed production gate: {res_wrong}"
    assert reasons_wrong

    # 3. Deliberately wrong-scale (camera height lied by 4x) MUST be rejected by production gate
    cams_bad_scale = np.column_stack([np.zeros(20), np.linspace(-8, 8, 20), np.full(20, 6.2)])
    res_scale = align_scan_to_lidar(np.vstack([sg, sf_alley]), lidar_g, lidar_f_single, (cx, cy), camera_centers=cams_bad_scale)
    ok_scale, _ = evaluate_alignment_gates(res_scale, GATES)
    assert not ok_scale

    # 4. Symmetric/ambiguous corridor (identical 180° rotated pose) MUST fail ambiguity gate
    lidar_f_sym = np.vstack([
        np.column_stack([np.full(2500, -6.0), rng.uniform(-18, 18, 2500), rng.uniform(1, 12, 2500)]),
        np.column_stack([np.full(2500, 6.0), rng.uniform(-18, 18, 2500), rng.uniform(1, 12, 2500)]),
    ]) + [cx, cy, cz]
    scan_sym = np.vstack([
        np.column_stack([rng.uniform(-5.5, 5.5, 600), rng.uniform(-10, 10, 600), np.zeros(600)]),
        np.column_stack([np.full(500, -6.0), rng.uniform(-10, 10, 500), rng.uniform(1, 10, 500)]),
        np.column_stack([np.full(500, 6.0), rng.uniform(-10, 10, 500), rng.uniform(1, 10, 500)]),
    ])
    res_sym = align_scan_to_lidar(scan_sym, lidar_g, lidar_f_sym, (cx, cy), camera_centers=cams)
    ok_sym, sym_reasons = evaluate_alignment_gates(res_sym, GATES)
    assert not ok_sym and any("ambiguous" in r for r in sym_reasons)


def test_convex_hull_linkage_avoids_diagonal_bbox_false_positives(tmp_path: Path) -> None:
    b_path = tmp_path / "buildings.parquet"
    w_path = tmp_path / "walls.parquet"
    # Diagonal walk from (0,0) to (40,40): building A touches the diagonal, building B sits at (0,38) inside bbox but OFF hull
    b_a = Polygon([(582018, 6062018), (582026, 6062018), (582026, 6062026), (582018, 6062026)])
    b_b = Polygon([(582000, 6062035), (582006, 6062035), (582006, 6062040), (582000, 6062040)])
    write_geoparquet(
        [
            {"building_id": "grpk:ON-DIAG", "geometry": b_a},
            {"building_id": "grpk:OFF-DIAG", "geometry": b_b},
        ],
        b_path,
        "EPSG:3346",
    )
    write_geoparquet(
        [
            {"wall_id": "grpk:ON-DIAG:e11111111", "building_id": "grpk:ON-DIAG", "geometry": LineString([(582018, 6062018), (582026, 6062018)])},
            {"wall_id": "grpk:OFF-DIAG:e22222222", "building_id": "grpk:OFF-DIAG", "geometry": LineString([(582000, 6062035), (582006, 6062035)])},
        ],
        w_path,
        "EPSG:3346",
    )
    diag_hull = [
        [582000.0, 6062000.0],
        [582040.0, 6062036.0],
        [582036.0, 6062040.0],
        [581998.0, 6062004.0],
        [582000.0, 6062000.0],
    ]
    b_ids, w_ids = find_linked_buildings_and_walls(b_path, w_path, diag_hull, pad_m=1.0)
    assert b_ids == ["grpk:ON-DIAG"]
    assert w_ids == ["grpk:ON-DIAG:e11111111"]


def test_optional_live_geoparquet_if_present() -> None:
    pdir = ROOT / "data" / "parquet"
    if not (pdir / "manifest.json").exists():
        pytest.skip("Live data/parquet not fetched on this clean clone.")
    assert validate_json_file(pdir / "manifest.json", "manifest.schema.json") == []
    for name, expected_crs_code in [
        ("buildings.parquet", "3346"),
        ("building_walls.parquet", "3346"),
    ]:
        pf = pq.read_metadata(pdir / name)
        geo = json.loads(pf.metadata[b"geo"].decode("utf-8"))
        assert geo["version"] == "1.1.0"
        assert str(geo["columns"]["geometry"]["crs"]["id"]["code"]) == expected_crs_code

    con = duckdb.connect()
    orphans = con.execute(
        f"""
        SELECT count(*)
        FROM read_parquet('{pdir / 'building_walls.parquet'}') w
        LEFT JOIN read_parquet('{pdir / 'buildings.parquet'}') b
          ON w.building_id = b.building_id
        WHERE b.building_id IS NULL
        """
    ).fetchone()[0]
    assert orphans == 0


def test_spz_v3_roundtrip_consistency_and_headless_preview_renderer(tmp_path: Path) -> None:
    from pipeline.spz_preview import (
        encode_spz_v3_bytes,
        export_spz_as_ply_bytes,
        load_spz_bytes,
        render_spz_previews,
        verify_spz_against_align_pts,
    )

    rng = np.random.default_rng(42)
    n = 600
    # Synthetic colored building facade + road in COLMAP (-Y up, +Z forward)
    wall_pts = np.column_stack([rng.uniform(-4, 4, 350), rng.uniform(-3.5, 0.0, 350), np.full(350, 8.0)])
    road_pts = np.column_stack([rng.uniform(-4, 4, 250), np.zeros(250), rng.uniform(3.0, 8.0, 250)])
    pos = np.vstack([wall_pts, road_pts]).astype(np.float32)
    scales_log = np.full((n, 3), -1.8, dtype=np.float32)
    quats = np.tile(np.array([[0.0, 0.0, 0.0, 1.0]], dtype=np.float32), (n, 1))
    alphas = np.full(n, 0.85, dtype=np.float32)
    rgb = np.vstack([np.tile([0.85, 0.25, 0.2], (350, 1)), np.tile([0.75, 0.75, 0.78], (250, 1))]).astype(np.float32)

    spz_bytes = encode_spz_v3_bytes(pos, scales_log, quats, alphas, rgb)
    cloud = load_spz_bytes(spz_bytes)
    assert cloud.version == 3 and cloud.num_points == n
    assert float(np.max(np.abs(cloud.positions - pos))) < 2e-3
    assert float(np.mean(np.abs(cloud.rgb - rgb))) < 0.03

    ply_bytes = export_spz_as_ply_bytes(cloud)
    assert ply_bytes.startswith(b"ply\nformat binary_little_endian 1.0\n")

    # Matching align_pts passes; spoofed shifted align_pts fails closed
    ok_check = verify_spz_against_align_pts(cloud, pos[:150])
    assert ok_check["consistent"] is True
    bad_check = verify_spz_against_align_pts(cloud, pos[:150] + np.array([25.0, 0.0, 0.0]))
    assert bad_check["consistent"] is False

    spz_path = tmp_path / "synthetic_test.spz"
    spz_path.write_bytes(spz_bytes)
    cams = np.column_stack([np.linspace(-2.5, 2.5, 10), np.full(10, -1.2), np.full(10, 0.5)]).astype(np.float32)
    audit = render_spz_previews(spz_path, tmp_path / "previews", camera_centers=cams, align_pts=pos, width=256, height=144)
    assert len(audit["previews"]) == 4
    sheet = tmp_path / "previews" / "maintainer_preview_sheet.png"
    assert sheet.exists() and sheet.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert all(p["rgb_std"] > 5.0 for p in audit["previews"])


def test_review_scan_preview_only_and_hash_tamper_rejection(tmp_path: Path) -> None:
    import hashlib
    import subprocess
    import sys
    from pipeline.spz_preview import encode_spz_v3_bytes

    rng = np.random.default_rng(7)
    n = 320
    pos = np.column_stack([rng.uniform(-3, 3, n), rng.uniform(-2, 0.5, n), rng.uniform(4, 9, n)]).astype(np.float32)
    spz_bytes = encode_spz_v3_bytes(
        pos,
        np.full((n, 3), -1.7, dtype=np.float32),
        np.tile(np.array([[0.0, 0.0, 0.0, 1.0]], dtype=np.float32), (n, 1)),
        np.full(n, 0.9, dtype=np.float32),
        np.tile(np.array([[0.2, 0.6, 0.85]], dtype=np.float32), (n, 1)),
    )
    cams = np.column_stack([np.linspace(-2, 2, 8), np.full(8, -1.0), np.zeros(8)]).astype(np.float32)
    np.save(tmp_path / "align_pts.npy", pos)
    np.save(tmp_path / "camera_centers.npy", cams)

    draft = {
        "schema_version": "1.1.0",
        "scan_id": "vilnius_unit_preview_01",
        "tile_id": "vilnius_582_6062",
        "base_release": "v2026.1",
        "asset_url": "https://cdn.open-vilnius-3d.example/scans/vilnius_unit_preview_01.spz",
        "asset_sha256": hashlib.sha256(spz_bytes).hexdigest(),
        "asset_format": "spz",
        "asset_size_bytes": len(spz_bytes),
        "license": "CC-BY-4.0",
        "captured_at": "2025-01-15",
        "weather": "overcast",
        "contributor": {"github_handle": "unit-tester"},
        "capture_method": "colab_pycolmap_gsplat",
        "source_frame": "colmap_unnormalized_local",
        "axis_convention": "colmap_arbitrary_unaligned",
        "gps_prior_wgs84": [25.2718, 54.6913],
    }

    bundle_ok = tmp_path / "ok_bundle.zip"
    with zipfile.ZipFile(bundle_ok, "w") as zf:
        zf.writestr("vilnius_unit_preview_01.spz", spz_bytes)
        zf.write(tmp_path / "align_pts.npy", "align_pts.npy")
        zf.write(tmp_path / "camera_centers.npy", "camera_centers.npy")
        zf.writestr("submission_draft.json", json.dumps(draft))

    review_root = tmp_path / "review_out"
    p = subprocess.run(
        [sys.executable, "-m", "pipeline.review_scan", "--bundle", str(bundle_ok), "--review-root", str(review_root), "--render-previews-only"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    assert p.returncode == 2, f"Expected HOLD exit code 2, got {p.returncode}: {p.stderr}"
    diag = json.loads((review_root / "vilnius_unit_preview_01" / "diagnostic_report.json").read_text(encoding="utf-8"))
    assert diag["verdict"] == "HOLD"
    assert diag["spz_audit"]["alignment_consistency"]["consistent"] is True
    assert (review_root / "vilnius_unit_preview_01" / "previews" / "maintainer_preview_sheet.png").is_file()

    # Tampered SHA-256 must fail closed
    draft_bad = dict(draft, asset_sha256="0" * 64)
    bundle_bad = tmp_path / "bad_bundle.zip"
    with zipfile.ZipFile(bundle_bad, "w") as zf:
        zf.writestr("vilnius_unit_preview_01.spz", spz_bytes)
        zf.write(tmp_path / "align_pts.npy", "align_pts.npy")
        zf.write(tmp_path / "camera_centers.npy", "camera_centers.npy")
        zf.writestr("submission_draft.json", json.dumps(draft_bad))
    p_bad = subprocess.run(
        [sys.executable, "-m", "pipeline.review_scan", "--bundle", str(bundle_bad), "--review-root", str(review_root), "--render-previews-only"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    assert p_bad.returncode != 0 and p_bad.returncode != 2


def test_serve_viewer_spz_path_sanitization(tmp_path: Path) -> None:
    from pipeline.serve_viewer import resolve_local_scan_paths

    scan_dir = tmp_path / "data" / "review_out" / "vilnius_test_scan"
    scan_dir.mkdir(parents=True)
    (scan_dir / "vilnius_test_scan.spz").write_bytes(b"SPZ")
    assert resolve_local_scan_paths("vilnius_test_scan", root=tmp_path) is not None

    for bad in ("../etc/passwd", "scan/../../secret", "BAD_UPPER", "a", "foo;rm -rf", "vilnius_test_scan\n"):
        assert resolve_local_scan_paths(bad, root=tmp_path) is None


def test_github_pages_static_safety_and_workflows() -> None:
    ci_yml = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    pages_yml = (ROOT / ".github" / "workflows" / "pages.yml").read_text(encoding="utf-8")
    assert "pytest -v" in ci_yml
    assert "upload-pages-artifact" in pages_yml and "deploy-pages" in pages_yml
    assert "--out viewer/data" in pages_yml
    assert "--heights-csv data/derived/lidar_heights_2025.csv" in pages_yml
    assert "--lod2-mesh data/derived/vilnius_lod2_2025.ovl2" in pages_yml
    assert "--manifest-in data/parquet/manifest.json" in pages_yml
    assert "--min-lidar-coverage 0.80" in pages_yml

    # Committed CC-BY-4.0 derived heights CSV + OVL2 LoD2.2 mesh must stay compact, valid, and free of URLs/secrets
    from pipeline.build_lod2 import decode_ovl2_bytes
    from pipeline.export_viewer_data import load_derived_heights_csv

    heights_csv = ROOT / "data" / "derived" / "lidar_heights_2025.csv"
    assert heights_csv.is_file() and heights_csv.stat().st_size <= 100_000
    raw_csv = heights_csv.read_text(encoding="utf-8")
    assert "http://" not in raw_csv and "https://" not in raw_csv and "geoportal" not in raw_csv.lower()
    lookup = load_derived_heights_csv(heights_csv)
    assert len(lookup) >= 900
    # Verify exact Europa Tower GRPK building_id and 2025 LiDAR height
    assert lookup["grpk:d1866950-e94c-43c7-8d05-b9f6d9d5fe51"][2] == 123.36

    lod2_mesh = ROOT / "data" / "derived" / "vilnius_lod2_2025.ovl2"
    lod2_meta = ROOT / "data" / "derived" / "vilnius_lod2_2025.meta.json"
    assert lod2_mesh.is_file() and lod2_mesh.stat().st_size <= 1_500_000
    assert lod2_meta.is_file()
    import hashlib

    raw_ovl2 = lod2_mesh.read_bytes()
    lmeta = json.loads(lod2_meta.read_text(encoding="utf-8"))
    assert lmeta["mesh_sha256"] == hashlib.sha256(raw_ovl2).hexdigest()
    assert len(lmeta["covered_building_ids"]) + len(lmeta["uncovered_building_ids"]) == lmeta["buildings_total"]
    assert len(lmeta["covered_building_ids"]) >= 900
    dec = decode_ovl2_bytes(raw_ovl2)
    assert len(dec["vertices_m"]) >= 80_000 and len(dec["triangles"]) >= 120_000
    assert 25.26 <= dec["origin_lon"] <= 25.30 and 54.68 <= dec["origin_lat"] <= 54.70

    attr_md = (ROOT / "data" / "derived" / "ATTRIBUTION.md").read_text(encoding="utf-8")
    assert "https://creativecommons.org/licenses/by/4.0/" in attr_md
    assert "vilnius_lod2_2025.ovl2" in attr_md
    assert "© Nacionalinė žemės tarnyba prie Aplinkos ministerijos, 2025" in attr_md
    assert "© Lietuvos Respublikos aplinkos ministerija" in attr_md

    idx_html = (ROOT / "viewer" / "index.html").read_text(encoding="utf-8")
    spz_html = (ROOT / "viewer" / "spz.html").read_text(encoding="utf-8")
    assert "https://creativecommons.org/licenses/by/4.0/" in idx_html
    assert "© Nacionalinė žemės tarnyba prie Aplinkos ministerijos, 2025" in idx_html
    assert "© Lietuvos Respublikos aplinkos ministerija" in idx_html
    assert 'id="lyr-lod2" />' in idx_html and 'id="lyr-lod2" checked' not in idx_html
    assert "buildings-3d-lod2-fallback" in idx_html and "onAfterRender" in idx_html and "handleDeckError" in idx_html
    import re

    m_popup_z = re.search(r"\.maplibregl-popup\s*\{\s*z-index:\s*(\d+)\s*;", idx_html)
    assert m_popup_z is not None and 2 < int(m_popup_z.group(1)) < 10
    assert "console.error('[deck.gl]" in idx_html and "console.error('[deck.gl setProps]'" in idx_html
    assert "IS_LOCAL_SERVER" in idx_html
    assert "IS_LOCAL_SERVER" in spz_html
    assert 'href="/"' not in spz_html
    assert 'href="./"' in spz_html
    # Optional live-streamed OGC I3S layers must stay off by default with ID Vilnius attribution
    for cid in ("lyr-i3s-pastatai", "lyr-i3s-bp2021", "lyr-i3s-projektiniai"):
        assert f'id="{cid}" />' in idx_html and f'id="{cid}" checked' not in idx_html
    assert "3d.vilnius.lt" in idx_html and "I3SLoader" in idx_html


def _make_synthetic_shp_dbf_zip(zip_path: Path, entries: list[tuple[tuple[float, float, float, float], str, str]]) -> None:
    """Build a minimal valid ESRI .shp + .dbf inside a .zip for offline unit tests."""
    import struct

    # Build .shp (Polygon shapeType = 5, 1 part, 5 vertices per rectangle)
    records_bytes = bytearray()
    all_x = [e[0][0] for e in entries] + [e[0][2] for e in entries]
    all_y = [e[0][1] for e in entries] + [e[0][3] for e in entries]
    for rec_no, ((x0, y0, x1, y1), _, _) in enumerate(entries, 1):
        content = struct.pack("<I4dII", 5, x0, y0, x1, y1, 1, 5) + struct.pack("<I", 0)
        for px, py in [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]:
            content += struct.pack("<2d", px, py)
        records_bytes += struct.pack(">II", rec_no, len(content) // 2) + content

    file_len_words = (100 + len(records_bytes)) // 2
    shp_hdr = struct.pack(">IIIIIII", 9994, 0, 0, 0, 0, 0, file_len_words)
    shp_hdr += struct.pack("<II8d", 1000, 5, min(all_x), min(all_y), max(all_x), max(all_y), 0.0, 0.0, 0.0, 0.0)
    shp_bytes = shp_hdr + bytes(records_bytes)

    # Build .dbf with two C fields: LAPAS (16) and URL (96)
    nrec = len(entries)
    hdr_len = 32 + 2 * 32 + 1
    rec_len = 1 + 16 + 96
    dbf = bytearray(struct.pack("<BBBBIHH20x", 3, 26, 12, 29, nrec, hdr_len, rec_len))
    dbf += struct.pack("<11sc4xBB14x", b"LAPAS".ljust(11, b"\x00"), b"C", 16, 0)
    dbf += struct.pack("<11sc4xBB14x", b"URL".ljust(11, b"\x00"), b"C", 96, 0)
    dbf += b"\x0d"
    for _, lapas, url in entries:
        dbf += b" " + lapas.encode("ascii").ljust(16, b" ")[:16] + url.encode("ascii").ljust(96, b" ")[:96]
    dbf += b"\x1a"

    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("lidar_index.shp", shp_bytes)
        zf.writestr("lidar_index.dbf", bytes(dbf))


def test_parse_geoportal_lidar_index_zip_filters_strict_overlap(tmp_path: Path) -> None:
    from pipeline.enrich_lidar_heights import parse_geoportal_lidar_index_zip

    zpath = tmp_path / "lidar_index.zip"
    _make_synthetic_shp_dbf_zip(
        zpath,
        [
            # Strictly overlapping pilot bbox [581800, 6061500, 583200, 6063000]
            ((582000, 6062000, 583000, 6063000), "582_6062", "https://example.geoportal.lt/laz/582_6062.laz"),
            # Boundary-touching north neighbor (ymin == 6063000) -> MUST NOT be selected
            ((582000, 6063000, 583000, 6064000), "582_6063", "https://example.geoportal.lt/laz/582_6063.laz"),
            # Far away tile -> MUST NOT be selected
            ((580000, 6060000, 581000, 6061000), "580_6060", "https://example.geoportal.lt/laz/580_6060.laz"),
        ],
    )
    selected = parse_geoportal_lidar_index_zip(zpath, [581800, 6061500, 583200, 6063000])
    assert len(selected) == 1
    assert selected[0]["filename"] == "582_6062.laz"
    assert selected[0]["url"] == "https://example.geoportal.lt/laz/582_6062.laz"


def test_select_m1_2000_subtiles_picks_exact_six_pilot_sheets() -> None:
    from pipeline.enrich_lidar_heights import parse_zip64_central_directory, select_m1_2000_subtiles

    # Verify M 1:10,000 sheet 76/32 (580..585 km, 6060..6065 km) selects exact 6 pilot 1 km² tiles
    entries = [{"name": f"76_32/76_32-{i:02d}.laz"} for i in range(1, 26)]
    chosen = select_m1_2000_subtiles(entries, [580000, 6060000, 585000, 6065000], [581800, 6061500, 583200, 6063000])
    assert [e["name"] for e in chosen] == [
        "76_32/76_32-12.laz",
        "76_32/76_32-13.laz",
        "76_32/76_32-14.laz",
        "76_32/76_32-17.laz",
        "76_32/76_32-18.laz",
        "76_32/76_32-19.laz",
    ]

    # Verify Central Directory parser round-trips a real zip buffer AND a synthetic ZIP64 (>4 GB offset) buffer
    import io
    import struct
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("76_32/76_32-12.laz", b"LASF" + b"\x00" * 64)
    raw = buf.getvalue()
    parsed = parse_zip64_central_directory(raw, len(raw))
    assert len(parsed) == 1 and parsed[0]["name"] == "76_32/76_32-12.laz" and parsed[0]["file_size"] == 68

    # Synthetic ZIP64 EOCD + Locator + CD entry with >4 GB local header offset
    fname = b"76_32/76_32-19.laz"
    big_uncomp = 393_700_000
    big_comp = 393_470_000
    big_lh_off = 6_781_259_267
    z64_extra = struct.pack("<HHQQQ", 0x0001, 24, big_uncomp, big_comp, big_lh_off)
    cd = struct.pack(
        "<IHHHHHHIIIHHHHHII",
        0x02014B50, 45, 45, 0, 8, 0, 0, 0x12345678,
        0xFFFFFFFF, 0xFFFFFFFF, len(fname), len(z64_extra), 0, 0, 0, 0, 0xFFFFFFFF,
    ) + fname + z64_extra
    cd_off_abs = 9_301_000_000
    z64_eocd_off_abs = cd_off_abs + len(cd)
    z64_eocd = struct.pack(
        "<IQHHIIQQQQ",
        0x06064B50, 44, 45, 45, 0, 0, 1, 1, len(cd), cd_off_abs,
    )
    z64_loc = struct.pack("<IIQI", 0x07064B50, 0, z64_eocd_off_abs, 1)
    eocd = struct.pack("<IHHHHIIH", 0x06054B50, 0, 0, 0xFFFF, 0xFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 0)
    tail_buf = cd + z64_eocd + z64_loc + eocd
    total_archive_size = cd_off_abs + len(tail_buf)
    z64_parsed = parse_zip64_central_directory(tail_buf, total_archive_size)
    assert len(z64_parsed) == 1
    assert z64_parsed[0]["name"] == "76_32/76_32-19.laz"
    assert z64_parsed[0]["header_offset"] == big_lh_off
    assert z64_parsed[0]["compress_size"] == big_comp
    assert z64_parsed[0]["file_size"] == big_uncomp
    assert z64_parsed[0]["crc32"] == 0x12345678


def test_sim3_eye_height_scale_error_narrow_street_rejection_and_wall_z_range(tmp_path: Path) -> None:
    from pipeline.review_scan import sample_extruded_grpk_walls

    # 1. Per-building wall Z range: 60 m tower capped at +25 m, 8 m low-rise exact, unmatched ID falls back to 12 m
    b_pq = tmp_path / "buildings.parquet"
    w_pq = tmp_path / "walls.parquet"
    write_geoparquet(
        [
            {
                "building_id": "grpk:TOWER",
                "z_ground_las07_m": 110.0,
                "z_roof_p90_las07_m": 170.0,
                "geometry": Polygon([(582000, 6062000), (582010, 6062000), (582010, 6062010), (582000, 6062010)]),
            },
            {
                "building_id": "grpk:LOW",
                "z_ground_las07_m": 100.0,
                "z_roof_p90_las07_m": 108.0,
                "geometry": Polygon([(582020, 6062000), (582030, 6062000), (582030, 6062010), (582020, 6062010)]),
            },
        ],
        b_pq,
        "EPSG:3346",
    )
    write_geoparquet(
        [
            {"wall_id": "grpk:TOWER:e1", "building_id": "grpk:TOWER", "geometry": LineString([(582000, 6062000), (582010, 6062000)])},
            {"wall_id": "grpk:LOW:e1", "building_id": "grpk:LOW", "geometry": LineString([(582020, 6062000), (582030, 6062000)])},
            {"wall_id": "grpk:UNMATCHED:e1", "building_id": "grpk:UNMATCHED", "geometry": LineString([(582040, 6062000), (582050, 6062000)])},
        ],
        w_pq,
        "EPSG:3346",
    )
    wpts = sample_extruded_grpk_walls(w_pq, 582025.0, 6062005.0, radius_m=40.0, ground_z_m=95.0, buildings_parquet=b_pq)
    tower_z = wpts[wpts[:, 0] <= 582011.0][:, 2]
    low_z = wpts[(wpts[:, 0] >= 582019.0) & (wpts[:, 0] <= 582031.0)][:, 2]
    unm_z = wpts[wpts[:, 0] >= 582039.0][:, 2]
    assert abs(float(tower_z.min()) - 110.8) < 0.05 and abs(float(tower_z.max()) - 134.8) < 0.25  # +25 m cap
    assert abs(float(low_z.min()) - 100.8) < 0.05 and abs(float(low_z.max()) - 107.8) < 0.25
    assert abs(float(unm_z.min()) - 95.8) < 0.05 and abs(float(unm_z.max()) - 106.8) < 0.25

    # 2. Recovery under both +24% (cam_h=1.25 m) and -20.5% (cam_h=1.95 m) initial eye-height scale errors
    #    Uses an asymmetric U-shaped street block (y=10, x=-16, x=+12) so metric scale is geometrically observable
    #    (an open 2-wall L-corner is scale-degenerate around its corner vertex).
    rng = np.random.default_rng(77)
    cx, cy, cz = 582305.0, 6062936.0, 118.0
    lidar_g = np.column_stack([rng.uniform(-22, 22, 14000), rng.uniform(-18, 18, 14000), rng.normal(0, 0.02, 14000)]) + [cx, cy, cz]
    lidar_f = np.vstack([
        np.column_stack([rng.uniform(-16, 12, 3500), np.full(3500, 10.0) + rng.normal(0, 0.02, 3500), rng.uniform(0.5, 14.0, 3500)]),
        np.column_stack([np.full(3000, -16.0) + rng.normal(0, 0.02, 3000), rng.uniform(-12, 10, 3000), rng.uniform(0.5, 14.0, 3000)]),
        np.column_stack([np.full(2500, 12.0) + rng.normal(0, 0.02, 2500), rng.uniform(-6, 10, 2500), rng.uniform(0.5, 14.0, 2500)]),
    ]) + [cx, cy, cz]
    sg = np.column_stack([rng.uniform(-15, 11.5, 700), rng.uniform(-10, 9.5, 700), rng.normal(0, 0.02, 700)])
    sf1 = np.column_stack([rng.uniform(-15, 11.5, 600), np.full(600, 10.0) + rng.normal(0, 0.02, 600), rng.uniform(1.0, 11.0, 600)])
    sf2 = np.column_stack([np.full(500, -16.0) + rng.normal(0, 0.02, 500), rng.uniform(-10, 9.5, 500), rng.uniform(1.0, 11.0, 500)])
    sf3 = np.column_stack([np.full(450, 12.0) + rng.normal(0, 0.02, 450), rng.uniform(-5, 9.5, 450), rng.uniform(1.0, 11.0, 450)])
    true_local = np.vstack([sg, sf1, sf2, sf3])
    true_world = true_local + [cx, cy, cz]

    true_scale = 0.40
    ay, ap_, ar = map(math.radians, (42.0, 12.0, -8.0))
    Rz = np.array([[math.cos(ay), -math.sin(ay), 0], [math.sin(ay), math.cos(ay), 0], [0, 0, 1]])
    Ry = np.array([[math.cos(ap_), 0, math.sin(ap_)], [0, 1, 0], [-math.sin(ap_), 0, math.cos(ap_)]])
    Rx = np.array([[1, 0, 0], [0, math.cos(ar), -math.sin(ar)], [0, math.sin(ar), math.cos(ar)]])
    R_w2c = (Rx @ Ry @ Rz).T

    for cam_h_m in (1.25, 1.95):
        cams_local = np.column_stack([np.linspace(-10, 10, 30), np.full(30, 2.0), np.full(30, cam_h_m)])
        scan_raw = (true_local @ R_w2c.T) * true_scale + np.array([1.2, -0.9, 0.5])
        cams_raw = (cams_local @ R_w2c.T) * true_scale + np.array([1.2, -0.9, 0.5])
        res = align_scan_to_lidar(scan_raw, lidar_g, lidar_f, (cx + 4.0, cy - 3.0), camera_centers=cams_raw)
        T_rec = np.array(res["matrix_3346_row_major"]).reshape(4, 4)
        rec = (scan_raw @ T_rec[:3, :3].T) + T_rec[:3, 3]
        true_err = float(np.sqrt(np.mean(np.sum((rec - true_world) ** 2, axis=1))))
        ok, reasons = evaluate_alignment_gates(res, GATES)
        assert ok, f"Failed recovery at cam_h={cam_h_m} m: reasons={reasons}, res={res}"
        assert true_err < 0.35, f"High true 3D RMSE ({true_err:.3f} m) at cam_h={cam_h_m} m"

    # 3. Narrow Old Town street near-miss: 12 m target street vs 5.5 m scan alley (4 m Phase B radius must NOT false-accept)
    narrow_target_f = np.vstack([
        np.column_stack([np.full(2500, -6.0), rng.uniform(-16, 16, 2500), rng.uniform(1, 11, 2500)]),
        np.column_stack([np.full(2500, 6.0), rng.uniform(-16, 16, 2500), rng.uniform(1, 11, 2500)]),
        np.column_stack([rng.uniform(-6.0, 6.0, 1200), np.full(1200, 16.0), rng.uniform(1, 11, 1200)]),
    ]) + [cx, cy, cz]
    wrong_alley_scan = np.vstack([
        np.column_stack([rng.uniform(-2.6, 2.6, 600), rng.uniform(-10, 10, 600), np.zeros(600)]),
        np.column_stack([np.full(500, -2.75), rng.uniform(-10, 10, 500), rng.uniform(1, 10, 500)]),
        np.column_stack([np.full(500, 2.75), rng.uniform(-10, 10, 500), rng.uniform(1, 10, 500)]),
        np.column_stack([rng.uniform(-2.75, 2.75, 300), np.full(300, 10.0), rng.uniform(1, 10, 300)]),
    ])
    cams_alley = np.column_stack([np.zeros(20), np.linspace(-8, 8, 20), np.full(20, 1.55)])
    res_near = align_scan_to_lidar(wrong_alley_scan, lidar_g, narrow_target_f, (cx, cy), camera_centers=cams_alley)
    ok_near, near_reasons = evaluate_alignment_gates(res_near, GATES)
    assert not ok_near and near_reasons, f"Near-miss narrow alley unexpectedly accepted: {res_near}"


def test_camera_up_prior_loading_and_street_canyon_waist_height_regression(tmp_path: Path) -> None:
    # 1. sparse_cams.json up-prior parsing (v1.3 down_xyz, v1.2 w2c_3x4 fallback, missing/canceling/malformed)
    assert load_camera_up_prior(tmp_path / "missing_sparse_cams.json") is None

    v13_cams = [
        {"name": "0000.jpg", "down_xyz": [0.1, 0.99, 0.0]},
        {"name": "0001.jpg", "down_xyz": [-0.1, 0.99, 0.0]},
    ]
    v13_path = tmp_path / "sparse_cams_v13.json"
    v13_path.write_text(json.dumps(v13_cams), encoding="utf-8")
    up_v13 = load_camera_up_prior(v13_path)
    assert up_v13 is not None and np.allclose(up_v13, [0.0, -1.0, 0.0], atol=1e-6)

    v12_cams = [
        {"name": "0000.jpg", "w2c_3x4": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]]},
        {"name": "0001.jpg", "w2c_3x4": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]]},
    ]
    up_v12 = extract_camera_up_prior(v12_cams)
    assert up_v12 is not None and np.allclose(up_v12, [0.0, -1.0, 0.0], atol=1e-6)

    # Opposing camera down vectors cancel out -> returns None rather than garbage;
    # similarly, <50% oriented entries in sparse_cams.json returns None
    assert extract_camera_up_prior([{"down_xyz": [0, 1, 0]}, {"down_xyz": [0, -1, 0]}]) is None
    assert extract_camera_up_prior([{"down_xyz": [0, 1, 0]}, {"name": "a"}, {"name": "b"}]) is None

    for bad_payload in (
        [],
        {"cameras": []},
        [{"down_xyz": [True, 1.0, 0.0]}],
        [{"down_xyz": [0.0, 0.0, 0.0]}],
        [{"w2c_3x4": [[1, 0, 0], [0, 1, 0]]}],
    ):
        with pytest.raises(ValueError):
            extract_camera_up_prior(bad_payload)

    # 2. Street-canyon regression (reproduces real Vilniaus g. failure mode):
    #    Long (~80 m) walk parallel to a dense flat brick wall with sparse cobblestones and waist-height (0.80 m)
    #    handheld capture with 8 deg roll. Without camera_up_prior, dense wall wins; WITH camera_up_prior,
    #    ground plane locks upright (<5 deg) and Sim(3) recovers true waist-height scale (~0.52x of 1.55 m).
    rng = np.random.default_rng(314)
    cx, cy, cz = 582499.0, 6061859.0, 101.5
    lidar_g = np.column_stack([rng.uniform(-25, 25, 16000), rng.uniform(-55, 55, 16000), rng.normal(0, 0.02, 16000)]) + [cx, cy, cz]
    # Asymmetric street corridor (west wall x=-6, east wall x=+6, cross-street end facade y=+42)
    lidar_f = np.vstack([
        np.column_stack([np.full(5000, -6.0) + rng.normal(0, 0.02, 5000), rng.uniform(-45, 42, 5000), rng.uniform(0.5, 15.0, 5000)]),
        np.column_stack([np.full(5000, 6.0) + rng.normal(0, 0.02, 5000), rng.uniform(-45, 42, 5000), rng.uniform(0.5, 15.0, 5000)]),
        np.column_stack([rng.uniform(-6.0, 6.0, 2000), np.full(2000, 42.0) + rng.normal(0, 0.02, 2000), rng.uniform(0.5, 15.0, 2000)]),
    ]) + [cx, cy, cz]

    # Sparse cobblestone ground (700 pts) vs super-dense flat east wall (2800 pts) + west wall (900 pts) + end wall (500 pts)
    sg = np.column_stack([rng.uniform(-5.5, 5.5, 700), rng.uniform(-38, 40, 700), rng.normal(0, 0.03, 700)])
    sf_east = np.column_stack([np.full(2800, 6.0) + rng.normal(0, 0.02, 2800), rng.uniform(-38, 40, 2800), rng.uniform(0.5, 13.5, 2800)])
    sf_west = np.column_stack([np.full(900, -6.0) + rng.normal(0, 0.02, 900), rng.uniform(-38, 40, 900), rng.uniform(0.5, 13.5, 900)])
    sf_end = np.column_stack([rng.uniform(-5.8, 5.8, 500), np.full(500, 42.0) + rng.normal(0, 0.02, 500), rng.uniform(0.5, 13.5, 500)])
    true_local = np.vstack([sg, sf_east, sf_west, sf_end])
    true_world = true_local + [cx, cy, cz]

    # Waist-height (0.80 m) phone walking parallel to east wall (x = 4.6 -> constant 1.4 m distance from wall!)
    cams_local = np.column_stack([np.full(40, 4.6), np.linspace(-35, 35, 40), np.full(40, 0.80)])
    true_scale = 0.11  # raw units ~ 1/9 m, matching real Vilniaus g. scale (~9.1 m/unit)
    # Arbitrary COLMAP orientation with 8 deg handheld roll relative to true world +Z
    ay, ap_, ar = map(math.radians, (27.0, 14.0, -9.0))
    Rz = np.array([[math.cos(ay), -math.sin(ay), 0], [math.sin(ay), math.cos(ay), 0], [0, 0, 1]])
    Ry = np.array([[math.cos(ap_), 0, math.sin(ap_)], [0, 1, 0], [-math.sin(ap_), 0, math.cos(ap_)]])
    Rx = np.array([[1, 0, 0], [0, math.cos(ar), -math.sin(ar)], [0, math.sin(ar), math.cos(ar)]])
    R_w2c = (Rx @ Ry @ Rz).T

    scan_raw = (true_local @ R_w2c.T) * true_scale + np.array([0.4, -0.7, 1.1])
    cams_raw = (cams_local @ R_w2c.T) * true_scale + np.array([0.4, -0.7, 1.1])

    # Camera-up prior carries an 8 deg handheld roll offset from true world +Z
    roll_8 = math.radians(8.0)
    up_world_rolled = np.array([math.sin(roll_8), 0.0, math.cos(roll_8)], dtype=np.float64)
    cam_up_raw = R_w2c @ up_world_rolled

    # Negative control: WITHOUT camera_up_prior, the denser parallel brick wall beats sparse cobblestones
    R_grav_unconstrained, _, _, _ = estimate_gravity_and_scale(scan_raw, cams_raw, camera_up_prior=None)
    true_up_raw = R_w2c @ np.array([0.0, 0.0, 1.0])
    unconstrained_err_deg = math.degrees(math.acos(float(np.clip((R_grav_unconstrained @ true_up_raw)[2], -1.0, 1.0))))
    assert unconstrained_err_deg > 45.0, (
        f"Expected unconstrained RANSAC to tip onto dense wall (>45 deg), got {unconstrained_err_deg:.1f} deg"
    )

    R_grav, s0, _, _ = estimate_gravity_and_scale(scan_raw, cams_raw, camera_up_prior=cam_up_raw)
    grav_err_deg = math.degrees(math.acos(float(np.clip((R_grav @ true_up_raw)[2], -1.0, 1.0))))
    assert grav_err_deg < 3.0, f"Gravity alignment tipped onto wall: {grav_err_deg:.1f} deg off true vertical"
    # s0 assumes 1.55 m eye height while phone was at 0.80 m -> s0 ~ 1.94x true (1/true_scale)
    assert s0 > (1.5 / true_scale), f"Expected eye-height s0 overshoot for 0.80 m capture, got {s0}"

    res = align_scan_to_lidar(
        scan_raw,
        lidar_g,
        lidar_f,
        (cx + 5.0, cy - 4.0),
        camera_centers=cams_raw,
        camera_up_prior=cam_up_raw,
    )
    ok, reasons = evaluate_alignment_gates(res, GATES)
    assert ok, f"Waist-height street-canyon scan failed gates: {reasons}, res={res}"
    assert res["gravity_tilt_deg"] < 5.0
    assert res["camera_up_tilt_deg"] is not None and res["camera_up_tilt_deg"] < 15.0
    assert res["scale_uncorroborated_warning"] is True
    assert res["scale_ratio_vs_eye_height"] < 0.65
    assert 0.65 <= res["implied_camera_height_m"] <= 0.95
    assert any("not independently corroborated" in w for w in res["warnings"])
    T_rec = np.array(res["matrix_3346_row_major"]).reshape(4, 4)
    rec = (scan_raw @ T_rec[:3, :3].T) + T_rec[:3, 3]
    true_err = float(np.sqrt(np.mean(np.sum((rec - true_world) ** 2, axis=1))))
    assert true_err < 0.35, f"High 3D recovery RMSE on waist-height street canyon: {true_err:.3f} m"

    # 3. Fail-closed: wall-only scan (same raw frame as cams_raw) with upright camera_up_prior MUST raise
    wall_only_raw = (sf_east @ R_w2c.T) * true_scale + np.array([0.4, -0.7, 1.1])
    with pytest.raises(ValueError, match="camera-up prior"):
        estimate_gravity_and_scale(wall_only_raw, cams_raw, camera_up_prior=cam_up_raw)

    # 4. Mirrored scale-down wrong-street check (M1): 12 m street scan at 1.55 m cameras against a target
    #    containing ONLY a 5.5 m alley (required shrink ratio 5.5/12 = 0.458).
    #    - Without camera_up_prior (legacy 0.65 floor): MUST fail geometry gates.
    #    - With camera_up_prior (0.42 handheld floor): MUST either fail geometry gates OR surface the explicit
    #      uncorroborated-scale warning + implied camera height < 1.0 m so reviewers inspect scale.
    narrow_alley_target_f = np.vstack([
        np.column_stack([np.full(2500, -2.75), rng.uniform(-16, 16, 2500), rng.uniform(1, 12, 2500)]),
        np.column_stack([np.full(2500, 2.75), rng.uniform(-16, 16, 2500), rng.uniform(1, 12, 2500)]),
        np.column_stack([rng.uniform(-2.75, 2.75, 1200), np.full(1200, 16.0), rng.uniform(1, 12, 1200)]),
    ]) + [cx, cy, cz]
    wide_street_scan = np.vstack([
        np.column_stack([rng.uniform(-5.8, 5.8, 600), rng.uniform(-10, 10, 600), np.zeros(600)]),
        np.column_stack([np.full(500, -6.0), rng.uniform(-10, 10, 500), rng.uniform(1, 10, 500)]),
        np.column_stack([np.full(500, 6.0), rng.uniform(-10, 10, 500), rng.uniform(1, 10, 500)]),
        np.column_stack([rng.uniform(-6.0, 6.0, 300), np.full(300, 10.0), rng.uniform(1, 10, 300)]),
    ])
    cams_wide = np.column_stack([np.zeros(20), np.linspace(-8, 8, 20), np.full(20, 1.55)])
    res_mirror_no_prior = align_scan_to_lidar(
        wide_street_scan, lidar_g, narrow_alley_target_f, (cx, cy), camera_centers=cams_wide
    )
    ok_mirror_no_prior, _ = evaluate_alignment_gates(res_mirror_no_prior, GATES)
    assert not ok_mirror_no_prior, f"12m->5.5m shrink unexpectedly passed without camera_up_prior: {res_mirror_no_prior}"
    assert any("camera_up_prior unavailable" in w for w in res_mirror_no_prior["warnings"])

    res_mirror_with_prior = align_scan_to_lidar(
        wide_street_scan,
        lidar_g,
        narrow_alley_target_f,
        (cx, cy),
        camera_centers=cams_wide,
        camera_up_prior=np.array([0.0, 0.0, 1.0]),
    )
    ok_mirror_with_prior, _ = evaluate_alignment_gates(res_mirror_with_prior, GATES)
    assert (not ok_mirror_with_prior) or (
        res_mirror_with_prior["scale_uncorroborated_warning"] is True
        and res_mirror_with_prior["implied_camera_height_m"] is not None
        and res_mirror_with_prior["implied_camera_height_m"] < 1.0
        and any("not independently corroborated" in w for w in res_mirror_with_prior["warnings"])
    ), f"12m->5.5m shrink neither failed gates nor emitted uncorroborated-scale warning: {res_mirror_with_prior}"

    # 5. Unaligned early-return reports null tilt (not 0.0/90.0) and specific shortage
    flat_only = np.column_stack([rng.uniform(-5, 5, 200), rng.uniform(-5, 5, 200), np.zeros(200)])
    res_flat = align_scan_to_lidar(
        flat_only, lidar_g, narrow_alley_target_f, (cx, cy), camera_centers=cams_wide, camera_up_prior=np.array([0.0, 0.0, 1.0])
    )
    assert res_flat["gravity_tilt_deg"] is None and res_flat["scale_ratio_vs_eye_height"] is None
    assert "vertical facade points" in res_flat["reject_reason"]


def test_enrich_buildings_with_lidar_and_export_viewer(tmp_path: Path) -> None:
    laspy = pytest.importorskip("laspy")
    from pipeline.enrich_lidar_heights import enrich_buildings_with_lidar
    from pipeline.export_viewer_data import export_all
    from shapely.geometry import Point

    pdir = tmp_path / "parquet"
    ldir = tmp_path / "lidar"
    vdir = tmp_path / "viewer_data"
    pdir.mkdir()
    ldir.mkdir()

    # Two GRPK buildings: B1 has LiDAR roof points at 118.5 m above 100.0 m ground; B2 has no roof points
    b1 = Polygon([(582100, 6062100), (582120, 6062100), (582120, 6062120), (582100, 6062120)])
    b2 = Polygon([(582200, 6062200), (582210, 6062200), (582210, 6062210), (582200, 6062210)])
    write_geoparquet(
        [
            {
                "building_id": "grpk:B1",
                "rc_use_title": "Administrative",
                "footprint_area_m2": 400.0,
                "wall_count": 4,
                "number_of_dwellings": None,
                "grpk_version": "2026-11-29Z",
                "geometry": b1,
            },
            {
                "building_id": "grpk:B2",
                "rc_use_title": "Garages",
                "footprint_area_m2": 100.0,
                "wall_count": 4,
                "number_of_dwellings": None,
                "grpk_version": "2026-11-29Z",
                "geometry": b2,
            },
        ],
        pdir / "buildings.parquet",
        "EPSG:3346",
    )

    # Create synthetic .las file with ground (class 2, z=100.0) and B1 roof (class 6, z=118.5)
    rng = np.random.default_rng(11)
    gx = rng.uniform(582090, 582220, 400)
    gy = rng.uniform(6062090, 6062220, 400)
    gz = np.full(400, 100.0)
    rx = rng.uniform(582102, 582118, 80)
    ry = rng.uniform(6062102, 6062118, 80)
    rz = np.full(80, 118.5)

    hdr = laspy.LasHeader(point_format=6, version="1.4")
    hdr.offsets = np.array([582000.0, 6062000.0, 0.0])
    hdr.scales = np.array([0.001, 0.001, 0.001])
    las = laspy.LasData(hdr)
    las.x = np.concatenate([gx, rx])
    las.y = np.concatenate([gy, ry])
    las.z = np.concatenate([gz, rz])
    las.classification = np.concatenate([np.full(400, 2, dtype=np.uint8), np.full(80, 6, dtype=np.uint8)])
    las.write(ldir / "synthetic_582_6062.las")

    man_path = pdir / "manifest.json"
    base_man = strict_json_loads((ROOT / "examples" / "sample_manifest.json").read_text(encoding="utf-8"))
    base_man["attributions"] = [a for a in base_man["attributions"] if "Lidar_DR_LT" not in a.get("dataset", "")]
    man_path.write_text(json.dumps(base_man, indent=2, ensure_ascii=False), encoding="utf-8")

    summary = enrich_buildings_with_lidar(pdir / "buildings.parquet", ldir, manifest_path=man_path)
    assert summary["buildings_enriched_lidar"] == 1
    assert summary["buildings_fallback_estimate"] == 1
    assert summary["height_max_m"] == 18.5
    assert summary["manifest_updated"] is True
    assert validate_json_file(man_path, "manifest.schema.json") == []
    updated_man = strict_json_loads(man_path.read_text(encoding="utf-8"))
    assert any(
        "Lidar_DR_LT" in a.get("dataset", "")
        and "© Nacionalinė žemės tarnyba prie Aplinkos ministerijos, 2025" in a.get("provider", "")
        and a.get("license") == "CC-BY-4.0"
        for a in updated_man["attributions"]
    )

    export_all(pdir, vdir, ROOT / "config" / "pilot_tile.json")
    gj = json.loads((vdir / "buildings.geojson").read_text(encoding="utf-8"))
    by_id = {f["properties"]["building_id"]: f["properties"] for f in gj["features"]}
    assert by_id["grpk:B1"]["height_source"] == "lidar_dr_lt"
    assert by_id["grpk:B1"]["height_m"] == 18.5
    assert by_id["grpk:B1"]["est_height_m"] == 18.5
    assert by_id["grpk:B1"]["z_ground_las07_m"] == 100.0
    assert by_id["grpk:B2"]["height_source"] == "estimated_from_rc_use"
    assert by_id["grpk:B2"]["est_height_m"] == 3.5


def test_derived_heights_csv_roundtrip_precedence_manifest_and_fail_closed(tmp_path: Path) -> None:
    from pipeline.enrich_lidar_heights import export_heights_csv
    from pipeline.export_viewer_data import export_all, load_derived_heights_csv
    from shapely.geometry import Point

    pdir = tmp_path / "parquet"
    vdir = tmp_path / "viewer_data"
    pdir.mkdir()

    b1 = Polygon([(582100, 6062100), (582120, 6062100), (582120, 6062120), (582100, 6062120)])
    b2 = Polygon([(582200, 6062200), (582210, 6062200), (582210, 6062210), (582200, 6062210)])

    # 1. Export compact CSV from an enriched parquet
    enriched_pq = tmp_path / "enriched.parquet"
    write_geoparquet(
        [
            {
                "building_id": "grpk:B1",
                "z_ground_las07_m": 107.8,
                "z_roof_p90_las07_m": 231.16,
                "height_m": 123.36,
                "lidar_point_count": 17220,
                "height_source": "lidar_dr_lt",
                "geometry": b1,
            },
            {
                "building_id": "grpk:B2",
                "z_ground_las07_m": 101.0,
                "z_roof_p90_las07_m": None,
                "height_m": None,
                "lidar_point_count": 0,
                "height_source": "estimated_from_rc_use",
                "geometry": b2,
            },
        ],
        enriched_pq,
        "EPSG:3346",
    )
    csv_path = tmp_path / "heights.csv"
    exp_meta = export_heights_csv(enriched_pq, csv_path)
    assert exp_meta["rows_exported"] == 1

    # 2. Apply CSV onto a clean non-LiDAR buildings.parquet (like GitHub Pages build) + emit attributed manifest
    write_geoparquet(
        [
            {
                "building_id": "grpk:B1",
                "rc_use_title": "Administrative",
                "footprint_area_m2": 612.6,
                "wall_count": 15,
                "number_of_dwellings": None,
                "grpk_version": "2026-11-29Z",
                "geometry": b1,
            },
            {
                "building_id": "grpk:B2",
                "rc_use_title": "Garages",
                "footprint_area_m2": 100.0,
                "wall_count": 4,
                "number_of_dwellings": None,
                "grpk_version": "2026-11-29Z",
                "geometry": b2,
            },
        ],
        pdir / "buildings.parquet",
        "EPSG:3346",
    )
    manifest_in = pdir / "manifest.json"
    manifest_in.write_text((ROOT / "examples" / "sample_manifest.json").read_text(encoding="utf-8"), encoding="utf-8")

    counts = export_all(pdir, vdir, ROOT / "config" / "pilot_tile.json", heights_csv=csv_path, manifest_in=manifest_in)
    assert counts["buildings_lidar_height"] == 1 and counts["buildings_lidar_from_csv"] == 1
    gj = json.loads((vdir / "buildings.geojson").read_text(encoding="utf-8"))
    by_id = {f["properties"]["building_id"]: f["properties"] for f in gj["features"]}
    assert by_id["grpk:B1"]["height_source"] == "lidar_dr_lt"
    assert by_id["grpk:B1"]["height_m"] == 123.36 and by_id["grpk:B1"]["est_height_m"] == 123.36
    assert by_id["grpk:B1"]["z_ground_las07_m"] == 107.8 and by_id["grpk:B1"]["lidar_point_count"] == 17220
    assert by_id["grpk:B2"]["height_source"] == "estimated_from_rc_use" and by_id["grpk:B2"]["est_height_m"] == 3.5

    # Exported viewer manifest must carry NŽT CC-BY-4.0 derived Lidar_DR_LT attribution and pass schema validation
    assert validate_json_file(vdir / "manifest.json", "manifest.schema.json") == []
    out_man = json.loads((vdir / "manifest.json").read_text(encoding="utf-8"))
    assert any(
        "2025, sheet 76/32" in a.get("dataset", "")
        and "© Nacionalinė žemės tarnyba prie Aplinkos ministerijos, 2025" in a.get("provider", "")
        and a.get("license") == "CC-BY-4.0"
        for a in out_man["attributions"]
    )

    # 3. Live parquet with LiDAR columns takes precedence AND never resurrects a rejected/estimated row from stale CSV
    write_geoparquet(
        [
            {
                "building_id": "grpk:B1",
                "rc_use_title": "Administrative",
                "footprint_area_m2": 612.6,
                "wall_count": 15,
                "number_of_dwellings": None,
                "grpk_version": "2026-11-29Z",
                "z_ground_las07_m": 107.5,
                "z_roof_p90_las07_m": 235.5,
                "height_m": 128.0,
                "lidar_point_count": 18000,
                "height_source": "lidar_dr_lt",
                "geometry": b1,
            },
            {
                "building_id": "grpk:B2",
                "rc_use_title": "Garages",
                "footprint_area_m2": 100.0,
                "wall_count": 4,
                "number_of_dwellings": None,
                "grpk_version": "2026-11-29Z",
                "z_ground_las07_m": 101.0,
                "z_roof_p90_las07_m": None,
                "height_m": None,
                "lidar_point_count": 0,
                "height_source": "estimated_from_rc_use",
                "geometry": b2,
            },
        ],
        pdir / "buildings.parquet",
        "EPSG:3346",
    )
    stale_csv = tmp_path / "stale_both.csv"
    stale_csv.write_text(
        "building_id,z_ground_las07_m,z_roof_p90_las07_m,height_m,lidar_point_count\n"
        "grpk:B1,107.80,231.16,123.36,17220\n"
        "grpk:B2,100.00,115.00,15.00,500\n",
        encoding="utf-8",
    )
    counts2 = export_all(pdir, vdir, ROOT / "config" / "pilot_tile.json", heights_csv=stale_csv)
    assert counts2["buildings_lidar_height"] == 1 and counts2["buildings_lidar_from_csv"] == 0
    gj2 = json.loads((vdir / "buildings.geojson").read_text(encoding="utf-8"))
    by_id2 = {f["properties"]["building_id"]: f["properties"] for f in gj2["features"]}
    assert by_id2["grpk:B1"]["height_m"] == 128.0
    assert by_id2["grpk:B2"]["height_source"] == "estimated_from_rc_use" and by_id2["grpk:B2"]["height_m"] is None

    # 4. Semantic attribution deduplication: unrelated 2019 LiDAR entry does NOT suppress 2025 derived attribution,
    #    and repeating export with the already-attributed manifest does NOT duplicate the 2025 entry.
    write_geoparquet(
        [
            {
                "building_id": "grpk:B1",
                "rc_use_title": "Administrative",
                "footprint_area_m2": 612.6,
                "wall_count": 15,
                "number_of_dwellings": None,
                "grpk_version": "2026-11-29Z",
                "geometry": b1,
            },
        ],
        pdir / "buildings.parquet",
        "EPSG:3346",
    )
    man_2019 = json.loads((ROOT / "examples" / "sample_manifest.json").read_text(encoding="utf-8"))
    man_2019["attributions"].append(
        {
            "dataset": "Legacy Lidar_DR_LT 2019 test subset",
            "provider": "© Nacionalinė žemės tarnyba prie Aplinkos ministerijos, 2019",
            "license": "CC-BY-4.0",
            "version_date": "2019",
        }
    )
    man_2019_path = pdir / "manifest_2019.json"
    man_2019_path.write_text(json.dumps(man_2019), encoding="utf-8")
    vdir_attr = tmp_path / "viewer_attr"
    export_all(pdir, vdir_attr, ROOT / "config" / "pilot_tile.json", heights_csv=csv_path, manifest_in=man_2019_path, min_lidar_coverage=0.80)
    attrs_after = json.loads((vdir_attr / "manifest.json").read_text(encoding="utf-8"))["attributions"]
    assert sum(1 for a in attrs_after if "2025, sheet 76/32" in a.get("dataset", "")) == 1
    assert any("2019" in a.get("dataset", "") for a in attrs_after)
    # Idempotent repeat does not duplicate
    export_all(pdir, vdir_attr, ROOT / "config" / "pilot_tile.json", heights_csv=csv_path, manifest_in=vdir_attr / "manifest.json", min_lidar_coverage=0.80)
    attrs_repeat = json.loads((vdir_attr / "manifest.json").read_text(encoding="utf-8"))["attributions"]
    assert sum(1 for a in attrs_repeat if "2025, sheet 76/32" in a.get("dataset", "")) == 1

    # 5. Explicitly missing --manifest-in fails closed even when out_dir/manifest.json already exists
    with pytest.raises(FileNotFoundError, match="manifest-in"):
        export_all(pdir, vdir_attr, ROOT / "config" / "pilot_tile.json", heights_csv=csv_path, manifest_in=tmp_path / "does_not_exist.json")

    # 6. Pages coverage gate & CLI subprocess integration: disjoint GRPK IDs MUST fail non-zero without writing output
    import subprocess
    import sys

    disjoint_csv = tmp_path / "disjoint.csv"
    disjoint_csv.write_text(
        "building_id,z_ground_las07_m,z_roof_p90_las07_m,height_m,lidar_point_count\n"
        "grpk:NONEXISTENT,100.00,115.00,15.00,200\n",
        encoding="utf-8",
    )
    vdir_fail = tmp_path / "viewer_fail"
    proc_fail = subprocess.run(
        [
            sys.executable, "-m", "pipeline.export_viewer_data",
            "--parquet-dir", str(pdir), "--out", str(vdir_fail),
            "--config", str(ROOT / "config" / "pilot_tile.json"),
            "--heights-csv", str(disjoint_csv),
            "--no-lod2-mesh",
            "--manifest-in", str(manifest_in),
            "--min-lidar-coverage", "0.80",
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    assert proc_fail.returncode != 0 and "coverage gate failed" in proc_fail.stderr
    assert not (vdir_fail / "buildings.geojson").exists()

    # Exact Pages CLI happy path + validate_schemas --manifest
    vdir_cli = tmp_path / "viewer_cli_ok"
    proc_ok = subprocess.run(
        [
            sys.executable, "-m", "pipeline.export_viewer_data",
            "--parquet-dir", str(pdir), "--out", str(vdir_cli),
            "--config", str(ROOT / "config" / "pilot_tile.json"),
            "--heights-csv", str(csv_path),
            "--no-lod2-mesh",
            "--manifest-in", str(manifest_in),
            "--min-lidar-coverage", "0.80",
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    assert proc_ok.returncode == 0, proc_ok.stderr
    proc_val = subprocess.run(
        [sys.executable, "-m", "pipeline.validate_schemas", "--manifest", str(vdir_cli / "manifest.json")],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    assert proc_val.returncode == 0, proc_val.stderr

    # 7. Fail-closed CSV contract validation (URL, NaN, header-only, duplicate ID, extra col, dup header, surplus field, inconsistent height)
    hdr = "building_id,z_ground_las07_m,z_roof_p90_las07_m,height_m,lidar_point_count\n"
    bad_cases = [
        (hdr + "https://evil.example/a,100.0,110.0,10.0,50\n", "URL"),
        (hdr + "grpk:X,100.0,NaN,10.0,50\n", "non-finite"),
        (hdr, "header-only"),
        (hdr + "grpk:X,100.0,110.0,10.0,50\ngrpk:X,100.0,112.0,12.0,60\n", "duplicate"),
        ("building_id,z_ground_las07_m,z_roof_p90_las07_m,height_m,lidar_point_count,extra\ngrpk:X,100,110,10,50,foo\n", "header mismatch"),
        ("building_id,z_ground_las07_m,z_roof_p90_las07_m,height_m,height_m\ngrpk:X,100,110,10,50\n", "header mismatch"),
        (hdr + "grpk:X,100.0,110.0,10.0,50,surplus\n", "expected 5 fields"),
        (hdr + "grpk:X,100.0,110.0,130.0,50\n", "inconsistent"),
    ]
    bad_csv = tmp_path / "bad.csv"
    for content, pattern in bad_cases:
        bad_csv.write_text(content, encoding="utf-8")
        with pytest.raises(ValueError, match=pattern):
            load_derived_heights_csv(bad_csv)


def test_lod2_concave_hole_triangulation_ovl2_roundtrip_and_cityjson_pack(tmp_path: Path) -> None:
    import struct
    from pipeline.build_lod2 import (
        MAT_ROOF_SLANTED,
        OVL2_HEADER_FMT,
        USE_TO_WALL_MAT,
        decode_ovl2_bytes,
        encode_ovl2_bytes,
        pack_cityjson_dir_to_ovl2,
        triangulate_cityjson_face,
    )
    from pipeline.export_viewer_data import export_all
    from shapely.geometry import Point

    # 1. Concave L-shaped face with interior hole on tilted roof plane (z = 10 + 0.5*x)
    coords = np.array(
        [
            [0.0, 0.0, 10.0],
            [6.0, 0.0, 13.0],
            [6.0, 6.0, 13.0],
            [3.0, 6.0, 11.5],
            [3.0, 3.0, 11.5],
            [0.0, 3.0, 10.0],
            # Hole inside [3.5..5.5, 0.5..2.5]
            [3.5, 0.5, 11.75],
            [3.5, 2.5, 11.75],
            [5.5, 2.5, 12.75],
            [5.5, 0.5, 12.75],
        ],
        dtype=np.float64,
    )
    tris, normal = triangulate_cityjson_face([[0, 1, 2, 3, 4, 5], [6, 7, 8, 9]], coords)
    assert len(tris) >= 8
    tri_area_3d = sum(0.5 * float(np.linalg.norm(np.cross(coords[b] - coords[a], coords[c] - coords[a]))) for a, b, c in tris)
    # 2D area = 6*6 - 3*3 - 2*2 = 23 m^2; plane slope dz/dx = 0.5 -> 3D area = 23 * sqrt(1 + 0.25)
    expected_3d_area = 23.0 * math.sqrt(1.25)
    assert abs(tri_area_3d - expected_3d_area) < 1e-4
    assert normal[2] > 0.85

    # 2. OVL2 encode/decode roundtrip with odd vertex count (exercises 4-byte alignment padding) + corruption rejection
    odd_verts = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [10.0, 8.0, 0.0], [0.0, 8.0, 0.0], [5.0, 4.0, 12.5]], dtype=np.float32)
    odd_tris = np.array([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]], dtype=np.uint32)
    odd_mats = np.array([0, 0, 0, 0], dtype=np.uint8)
    blob = encode_ovl2_bytes(odd_verts, odd_tris, odd_mats, 25.28, 54.69)
    dec = decode_ovl2_bytes(blob)
    assert dec["vertices_m"].shape == (5, 3) and dec["triangles"].shape == (4, 3)
    assert float(np.max(np.abs(dec["vertices_m"] - odd_verts))) < 0.03
    assert np.array_equal(dec["triangles"], odd_tris) and np.array_equal(dec["materials"], odd_mats)
    with pytest.raises(ValueError, match="Unsupported OVL2"):
        decode_ovl2_bytes(b"BAD!" + b"\x00" * 64)
    # Out-of-bounds triangle index & invalid material index must fail closed
    oob_blob = encode_ovl2_bytes(odd_verts, np.array([[0, 1, 99]], dtype=np.uint32), np.array([0], dtype=np.uint8), 25.28, 54.69)
    with pytest.raises(ValueError, match="out of bounds"):
        decode_ovl2_bytes(oob_blob)
    bad_mat_blob = encode_ovl2_bytes(odd_verts, np.array([[0, 1, 2]], dtype=np.uint32), np.array([42], dtype=np.uint8), 25.28, 54.69)
    with pytest.raises(ValueError, match="material index"):
        decode_ovl2_bytes(bad_mat_blob)

    # Reject empty meshes, invalid origins, and zero/negative/non-finite scales
    hdr_empty = struct.pack(OVL2_HEADER_FMT, b"OVL2", 1, 0, 0, 25.28, 54.69, 0.02, 0.01)
    with pytest.raises(ValueError, match="non-empty"):
        decode_ovl2_bytes(hdr_empty)
    for bad_hdr, err_pat in [
        (struct.pack(OVL2_HEADER_FMT, b"OVL2", 1, 3, 1, float("nan"), 54.69, 0.02, 0.01), "non-finite"),
        (struct.pack(OVL2_HEADER_FMT, b"OVL2", 1, 3, 1, 25.28, 91.0, 0.02, 0.01), "bounds"),
        (struct.pack(OVL2_HEADER_FMT, b"OVL2", 1, 3, 1, 25.28, 54.69, 0.0, 0.01), "positive"),
        (struct.pack(OVL2_HEADER_FMT, b"OVL2", 1, 3, 1, 25.28, 54.69, 0.02, -0.01), "positive"),
        (struct.pack(OVL2_HEADER_FMT, b"OVL2", 1, 3, 1, 25.28, 54.69, float("inf"), 0.01), "non-finite"),
    ]:
        payload = bad_hdr + b"\x00" * (3 * 6 + 2 + 12 + 1)
        with pytest.raises(ValueError, match=err_pat):
            decode_ovl2_bytes(payload)

    # 3. Synthetic CityJSON 2.0 sequence with gable roof (skips GroundSurface, subtracts rf_h_ground, colors slanted roof + wall)
    cj_dir = tmp_path / "cityjson"
    cj_dir.mkdir()
    cj_meta = {
        "type": "CityJSON",
        "version": "2.0",
        "transform": {"scale": [0.001, 0.001, 0.001], "translate": [582500.0, 6062500.0, 100.0]},
        "CityObjects": {},
        "vertices": [],
    }
    # 10m x 8m house from z=100 (ground) to z=106 (eaves) to z=110 (ridge along x)
    verts_int = [
        [0, 0, 0], [10000, 0, 0], [10000, 8000, 0], [0, 8000, 0],
        [0, 0, 6000], [10000, 0, 6000], [10000, 8000, 6000], [0, 8000, 6000],
        [0, 4000, 10000], [10000, 4000, 10000],
    ]
    cj_feat = {
        "type": "CityJSONFeature",
        "id": "grpk:GABLE-1",
        "vertices": verts_int,
        "CityObjects": {
            "grpk:GABLE-1": {
                "type": "Building",
                "attributes": {
                    "building_id": "grpk:GABLE-1",
                    "rc_use_title": "Culture",
                    "rf_h_ground": 100.0,
                    "rf_roof_type": "slanted",
                    "rf_rmse_lod12": 1.4,
                    "rf_rmse_lod22": 0.18,
                },
                "children": ["grpk:GABLE-1-0"],
            },
            "grpk:GABLE-1-0": {
                "type": "BuildingPart",
                "parents": ["grpk:GABLE-1"],
                "geometry": [
                    {
                        "type": "Solid",
                        "lod": "2.2",
                        "boundaries": [[
                            [[0, 3, 2, 1]],       # ground
                            [[0, 1, 5, 4]],       # south wall
                            [[2, 3, 7, 6]],       # north wall
                            [[4, 5, 9, 8]],       # south pitched roof
                            [[6, 7, 8, 9]],       # north pitched roof
                        ]],
                        "semantics": {
                            "surfaces": [
                                {"type": "GroundSurface"},
                                {"type": "WallSurface"},
                                {"type": "RoofSurface"},
                            ],
                            "values": [[0, 1, 1, 2, 2]],
                        },
                    }
                ],
            },
        },
    }
    cj_uncovered = {
        "type": "CityJSONFeature",
        "id": "grpk:UNCOVERED-1",
        "vertices": [[0, 0, 0]],
        "CityObjects": {
            "grpk:UNCOVERED-1": {
                "type": "Building",
                "attributes": {"building_id": "grpk:UNCOVERED-1", "rf_roof_type": "unknown"},
                "children": ["grpk:UNCOVERED-1-0"],
            },
            "grpk:UNCOVERED-1-0": {"type": "BuildingPart", "parents": ["grpk:UNCOVERED-1"], "geometry": []},
        },
    }
    cj_vertexless = {
        "type": "CityJSONFeature",
        "id": "grpk:UNCOVERED-EMPTY",
        "vertices": [],
        "CityObjects": {
            "grpk:UNCOVERED-EMPTY": {
                "type": "Building",
                "attributes": {"building_id": "grpk:UNCOVERED-EMPTY", "rf_roof_type": "unknown"},
                "children": [],
            },
        },
    }
    (cj_dir / "tile.city.jsonl").write_text(
        json.dumps(cj_meta)
        + "\n"
        + json.dumps(cj_feat)
        + "\n"
        + json.dumps(cj_uncovered)
        + "\n"
        + json.dumps(cj_vertexless)
        + "\n",
        encoding="utf-8",
    )
    out_ovl2 = tmp_path / "test_lod2.ovl2"
    # Anchor origin ~750m southwest of the building to assert exact deck.gl METER_OFFSETS placement
    from pyproj import Transformer

    tf_3346_4326 = Transformer.from_crs("EPSG:3346", "EPSG:4326", always_xy=True)
    orig_lon, orig_lat = tf_3346_4326.transform(581750.0, 6061750.0)
    summary = pack_cityjson_dir_to_ovl2(cj_dir, out_ovl2, origin_lon=orig_lon, origin_lat=orig_lat)
    assert summary["buildings_total"] == 3 and summary["buildings_lod22"] == 1
    assert summary["buildings_fallback_lod12"] == 0 and summary["buildings_uncovered"] == 2
    assert summary["roof_triangles"] == 4 and summary["wall_triangles"] == 4
    sidecar = json.loads(out_ovl2.with_suffix(".meta.json").read_text(encoding="utf-8"))
    assert sidecar["covered_building_ids"] == ["grpk:GABLE-1"]
    assert sidecar["uncovered_building_ids"] == ["grpk:UNCOVERED-1", "grpk:UNCOVERED-EMPTY"]
    assert set(sidecar["covered_building_ids"]).isdisjoint(sidecar["uncovered_building_ids"])
    assert set(sidecar["covered_building_ids"]) | set(sidecar["uncovered_building_ids"]) == {
        "grpk:GABLE-1",
        "grpk:UNCOVERED-1",
        "grpk:UNCOVERED-EMPTY",
    }
    dec_cj = decode_ovl2_bytes(out_ovl2.read_bytes())
    assert float(dec_cj["vertices_m"][:, 2].min()) == 0.0 and abs(float(dec_cj["vertices_m"][:, 2].max()) - 10.0) < 0.05
    assert set(dec_cj["materials"].tolist()) == {MAT_ROOF_SLANTED, USE_TO_WALL_MAT["Culture"]}

    # Verify decoded corner [0] (~750m NE of origin) re-projects via deck.gl's 40.03e6 Web Mercator formula within 0.05m
    c0_lon_true, c0_lat_true = tf_3346_4326.transform(582500.0, 6062500.0)
    vx, vy = float(dec_cj["vertices_m"][0, 0]), float(dec_cj["vertices_m"][0, 1])
    cos_lat0 = math.cos(math.radians(orig_lat))
    units_per_m = 512.0 / (40_030_000.0 * cos_lat0)
    orig_merc_x = (orig_lon + 180.0) / 360.0 * 512.0
    orig_merc_y = (math.pi + math.log(math.tan(math.pi / 4.0 + math.radians(orig_lat) / 2.0))) / (2.0 * math.pi) * 512.0
    pred_lon = ((orig_merc_x + vx * units_per_m) / 512.0) * 360.0 - 180.0
    pred_lat = math.degrees(2.0 * math.atan(math.exp(((orig_merc_y + vy * units_per_m) / 512.0) * 2.0 * math.pi - math.pi)) - math.pi / 2.0)
    err_e_m = abs(pred_lon - c0_lon_true) * (40_030_000.0 / 360.0) * cos_lat0
    err_n_m = abs(pred_lat - c0_lat_true) * (40_030_000.0 / 360.0)
    assert err_e_m < 0.05 and err_n_m < 0.05, f"deck.gl placement drift too high: E={err_e_m:.4f}m N={err_n_m:.4f}m"

    # 4. export_all copies valid lod2_mesh, emits uncovered_building_ids + CC-BY-4.0 manifest entry, and fails on missing/corrupt mesh
    pdir = tmp_path / "parquet"
    vdir = tmp_path / "viewer_out"
    pdir.mkdir()
    write_geoparquet(
        [
            {"building_id": "grpk:GABLE-1", "rc_use_title": "Culture", "footprint_area_m2": 80.0, "wall_count": 4, "number_of_dwellings": None, "grpk_version": "2026-11-29Z", "geometry": Polygon([(582500, 6062500), (582510, 6062500), (582510, 6062508), (582500, 6062508)])},
            {"building_id": "grpk:UNCOVERED-1", "rc_use_title": "Garages", "footprint_area_m2": 40.0, "wall_count": 4, "number_of_dwellings": None, "grpk_version": "2026-11-29Z", "geometry": Polygon([(582520, 6062500), (582528, 6062500), (582528, 6062505), (582520, 6062505)])},
        ],
        pdir / "buildings.parquet",
        "EPSG:3346",
    )
    man_in = pdir / "manifest.json"
    man_in.write_text((ROOT / "examples" / "sample_manifest.json").read_text(encoding="utf-8"), encoding="utf-8")

    counts = export_all(pdir, vdir, ROOT / "config" / "pilot_tile.json", manifest_in=man_in, lod2_mesh=out_ovl2)
    assert counts["lod2_triangles"] == 8
    assert (vdir / "test_lod2.ovl2").is_file()
    ov = json.loads((vdir / "overlays.json").read_text(encoding="utf-8"))
    assert set(ov.keys()) == {"pilot_tile", "config", "lod2_mesh"}
    assert not (vdir / "transit_stops.geojson").exists()
    assert not (vdir / "panoramax.geojson").exists()
    assert ov["lod2_mesh"]["file"] == "data/test_lod2.ovl2" and ov["lod2_mesh"]["triangles"] == 8
    assert ov["lod2_mesh"]["covered_buildings"] == 1
    assert ov["lod2_mesh"]["uncovered_building_ids"] == ["grpk:UNCOVERED-1"]
    man_out = json.loads((vdir / "manifest.json").read_text(encoding="utf-8"))
    assert any(
        "roofer" in a.get("dataset", "")
        and "© Nacionalinė žemės tarnyba prie Aplinkos ministerijos, 2025" in a.get("provider", "")
        and "© Lietuvos Respublikos aplinkos ministerija" in a.get("provider", "")
        and a.get("license") == "CC-BY-4.0"
        for a in man_out["attributions"]
    )
    assert validate_json_file(vdir / "manifest.json", "manifest.schema.json") == []

    with pytest.raises(FileNotFoundError, match="lod2-mesh"):
        export_all(pdir, vdir, ROOT / "config" / "pilot_tile.json", lod2_mesh=tmp_path / "missing.ovl2")
    corrupt_ovl2 = tmp_path / "corrupt.ovl2"
    corrupt_ovl2.write_bytes(b"NOT_A_VALID_OVL2_FILE_00000000000000000000")
    with pytest.raises(ValueError, match="Unsupported OVL2"):
        export_all(pdir, vdir, ROOT / "config" / "pilot_tile.json", lod2_mesh=corrupt_ovl2)

    # 5. Stale / malformed sidecar rejections happen BEFORE writing any viewer output
    for case_name, mutate, pat in [
        ("stale_sha", lambda m: m.update({"mesh_sha256": "0" * 64}), "mesh_sha256"),
        ("overlap", lambda m: m.update({"uncovered_building_ids": ["grpk:GABLE-1"], "buildings_uncovered": 1, "buildings_total": 2}), "overlap"),
        ("bad_id", lambda m: m.update({"covered_building_ids": [123]}), "non-empty trimmed string"),
        ("bad_counts", lambda m: m.update({"buildings_total": 999}), "buildings_total"),
    ]:
        bad_mesh = tmp_path / f"{case_name}.ovl2"
        bad_mesh.write_bytes(out_ovl2.read_bytes())
        bad_meta = json.loads(out_ovl2.with_suffix(".meta.json").read_text(encoding="utf-8"))
        bad_meta["mesh_file"] = bad_mesh.name
        mutate(bad_meta)
        bad_mesh.with_suffix(".meta.json").write_text(json.dumps(bad_meta), encoding="utf-8")
        vdir_bad = tmp_path / f"vdir_{case_name}"
        with pytest.raises(ValueError, match=pat):
            export_all(pdir, vdir_bad, ROOT / "config" / "pilot_tile.json", lod2_mesh=bad_mesh)
        assert not (vdir_bad / "buildings.geojson").exists()

    # 6. run_roofer isolates each generation and preserves pre-existing outputs on both failure and success
    from pipeline.build_lod2 import run_roofer

    roofer_out_root = tmp_path / "roofer_runs"
    roofer_out_root.mkdir()
    stale_file = roofer_out_root / "prior_run.city.jsonl"
    stale_content = (
        json.dumps(cj_meta)
        + "\n"
        + json.dumps({**cj_feat, "id": "grpk:STALE-OLD", "CityObjects": {"grpk:STALE-OLD": {"type": "Building", "attributes": {"building_id": "grpk:STALE-OLD"}, "children": []}}})
        + "\n"
    )
    stale_file.write_text(stale_content, encoding="utf-8")
    lidar_dir = tmp_path / "lidar_dummy"
    lidar_dir.mkdir()
    (lidar_dir / "tile.laz").write_bytes(b"LASF")

    fail_roofer = tmp_path / "mock_roofer_fail.sh"
    fail_roofer.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
    fail_roofer.chmod(0o755)
    with pytest.raises(FileNotFoundError):
        run_roofer(tmp_path / "missing.parquet", lidar_dir, roofer_out_root, fail_roofer)
    assert stale_file.read_text(encoding="utf-8") == stale_content
    with pytest.raises(Exception):
        run_roofer(pdir / "buildings.parquet", lidar_dir, roofer_out_root, fail_roofer)
    assert stale_file.read_text(encoding="utf-8") == stale_content

    ok_roofer = tmp_path / "mock_roofer_ok.sh"
    ok_roofer.write_text(
        f"#!/bin/sh\nfor OUT in \"$@\"; do :; done\ncp \"{cj_dir / 'tile.city.jsonl'}\" \"$OUT/fresh.city.jsonl\"\n",
        encoding="utf-8",
    )
    ok_roofer.chmod(0o755)
    gen_dir = run_roofer(pdir / "buildings.parquet", lidar_dir, roofer_out_root, ok_roofer)
    assert stale_file.is_file() and stale_file.read_text(encoding="utf-8") == stale_content
    assert gen_dir.parent == roofer_out_root and (gen_dir / "fresh.city.jsonl").is_file()
    gen_summary = pack_cityjson_dir_to_ovl2(gen_dir, tmp_path / "gen_only.ovl2")
    assert gen_summary["cityjson_dir"] == str(gen_dir)
    assert gen_summary["buildings_total"] == 3  # excludes grpk:STALE-OLD from parent dir!

    # 7. LoD2 building-ID coverage gate fails closed BEFORE writing output when below threshold, 0 matches, or invalid threshold
    for bad_thr in (-0.1, 1.5, float("nan")):
        with pytest.raises(ValueError, match="min_lod2_coverage"):
            export_all(pdir, tmp_path / "vdir_bad_thr", ROOT / "config" / "pilot_tile.json", lod2_mesh=out_ovl2, min_lod2_coverage=bad_thr)

    vdir_low_cov = tmp_path / "vdir_low_cov"
    with pytest.raises(ValueError, match="LoD2 mesh building-ID coverage gate failed"):
        export_all(pdir, vdir_low_cov, ROOT / "config" / "pilot_tile.json", lod2_mesh=out_ovl2, min_lod2_coverage=0.80)
    assert not (vdir_low_cov / "buildings.geojson").exists()

    pdir_disjoint = tmp_path / "parquet_disjoint"
    pdir_disjoint.mkdir()
    write_geoparquet(
        [{"building_id": "grpk:DRIFTED-999", "rc_use_title": "Culture", "footprint_area_m2": 80.0, "wall_count": 4, "number_of_dwellings": None, "grpk_version": "2026-11-29Z", "geometry": Polygon([(582500, 6062500), (582510, 6062500), (582510, 6062508), (582500, 6062508)])}],
        pdir_disjoint / "buildings.parquet",
        "EPSG:3346",
    )
    vdir_zero_cov = tmp_path / "vdir_zero_cov"
    with pytest.raises(ValueError, match="LoD2 mesh building-ID coverage gate failed"):
        export_all(pdir_disjoint, vdir_zero_cov, ROOT / "config" / "pilot_tile.json", lod2_mesh=out_ovl2, min_lod2_coverage=0.0)
    assert not (vdir_zero_cov / "buildings.geojson").exists()


def test_legal_attribution_and_pure_cc_by_manifest_hygiene(tmp_path: Path) -> None:
    import copy

    from pipeline.enrich_lidar_heights import LIDAR_RAW_ATTRIBUTION, enrich_buildings_with_lidar
    from pipeline.export_viewer_data import LIDAR_DERIVED_ATTRIBUTION, LOD2_DERIVED_ATTRIBUTION, export_all

    nzt_credit = "© Nacionalinė žemės tarnyba prie Aplinkos ministerijos, 2025"
    am_credit = "© Lietuvos Respublikos aplinkos ministerija"

    # 1. Mandatory NŽT + AM/SSVA attributions across code, docs, config, and viewer
    for entry in (LIDAR_RAW_ATTRIBUTION, LIDAR_DERIVED_ATTRIBUTION, LOD2_DERIVED_ATTRIBUTION):
        assert nzt_credit in entry["provider"]
        assert entry["license"] == "CC-BY-4.0"
    assert am_credit in LOD2_DERIVED_ATTRIBUTION["provider"]

    for rel in (
        "data/derived/ATTRIBUTION.md",
        "pipeline/export_viewer_data.py",
        "pipeline/fetch_open_data.py",
        "pipeline/enrich_lidar_heights.py",
        "examples/sample_manifest.json",
        "viewer/index.html",
        "README.md",
    ):
        text = (ROOT / rel).read_text(encoding="utf-8")
        assert nzt_credit in text, f"Missing NŽT attribution in {rel}"

    for rel in (
        "data/derived/ATTRIBUTION.md",
        "pipeline/export_viewer_data.py",
        "pipeline/fetch_open_data.py",
        "examples/sample_manifest.json",
        "viewer/index.html",
        "README.md",
    ):
        text = (ROOT / rel).read_text(encoding="utf-8")
        assert am_credit in text, f"Missing AM GRPK attribution in {rel}"

    # Visible HUD attribution + zero Panoramax / GTFS / live-transit / CC-BY-SA baggage
    idx_text = (ROOT / "viewer" / "index.html").read_text(encoding="utf-8")
    assert 'id="data-attribution"' in idx_text
    assert 'href="data/manifest.json"' in idx_text
    for rel in (
        "config/pilot_tile.json",
        "pipeline/fetch_open_data.py",
        "pipeline/export_viewer_data.py",
        "pipeline/serve_viewer.py",
        "examples/sample_manifest.json",
        "viewer/index.html",
    ):
        rel_low = (ROOT / rel).read_text(encoding="utf-8").lower()
        for forbidden in ("panoramax", "cc-by-sa", "stops.lt", "visimarsrutai", "transit_stops", "live-transit"):
            assert forbidden not in rel_low, f"Unexpected removed dataset marker {forbidden!r} in {rel}"

    # 2. Config endpoints keep ONLY pure CC-BY-4.0 INSPIRE GRPK + RC building layers
    cfg = strict_json_loads((ROOT / "config" / "pilot_tile.json").read_text(encoding="utf-8"))
    assert set(cfg["endpoints"].keys()) == {
        "inspire_wfs_base",
        "grpk_building_polygon_typename",
        "rc_building_point_typename",
    }

    # 3. Sample manifest is strictly pure CC-BY-4.0 (no companion share-alike arrays)
    sample_man = strict_json_loads((ROOT / "examples" / "sample_manifest.json").read_text(encoding="utf-8"))
    assert validate_json_file(ROOT / "examples" / "sample_manifest.json", "manifest.schema.json") == []
    assert all(a["license"] == "CC-BY-4.0" for a in sample_man["attributions"])
    assert all(a["license"] == "CC-BY-4.0" for a in sample_man["artifacts"])
    assert "companion_attributions" not in sample_man and "companion_artifacts" not in sample_man

    # 4. Schema + semantic validator reject every license-contamination / bad-attribution regression
    def _write_and_validate(mutated: dict, name: str) -> list[str]:
        p = tmp_path / f"{name}.json"
        p.write_text(json.dumps(mutated, indent=2, ensure_ascii=False), encoding="utf-8")
        return validate_json_file(p, "manifest.schema.json")

    def _find_attr(man: dict, needle: str) -> dict:
        return next(a for a in man["attributions"] if needle in a["dataset"].lower())

    bad_cases: list[tuple[str, dict, str, bool]] = []

    m_sa = copy.deepcopy(sample_man)
    m_sa["attributions"].append({"dataset": "Panoramax", "provider": "Panoramax", "license": "CC-BY-SA-4.0"})
    bad_cases.append(("cc_by_sa_in_core", m_sa, "attribution must be CC-BY-4.0", False))

    m_od = copy.deepcopy(sample_man)
    m_od["attributions"].append({"dataset": "Vilnius GTFS", "provider": "JUDU / stops.lt", "license": "Open Data"})
    bad_cases.append(("open_data_in_core", m_od, "attribution must be CC-BY-4.0", False))

    m_pano_fake = copy.deepcopy(sample_man)
    m_pano_fake["attributions"].append({"dataset": "Panoramax Metadata", "provider": "Panoramax", "license": "CC-BY-4.0"})
    bad_cases.append(("panoramax_relabelled_cc_by", m_pano_fake, "share-alike/Panoramax dataset is disallowed", True))

    m_pano_art = copy.deepcopy(sample_man)
    m_pano_art["artifacts"].append(
        {
            "name": "panoramax_images.parquet",
            "format": "geoparquet",
            "url": "local://data/parquet/panoramax_images.parquet",
            "sha256": "1" * 64,
            "size_bytes": 100,
            "license": "CC-BY-4.0",
        }
    )
    bad_cases.append(("panoramax_artifact_in_core", m_pano_art, "share-alike Panoramax artifact", True))

    m_judu = copy.deepcopy(sample_man)
    m_judu["attributions"].append({"dataset": "Vilnius GTFS", "provider": "JUDU / stops.lt", "license": "CC-BY-4.0"})
    bad_cases.append(("judu_stops_lt_in_core", m_judu, "revocable JUDU/stops.lt", True))

    m_ltsa_gtfs = copy.deepcopy(sample_man)
    m_ltsa_gtfs["attributions"].append(
        {
            "dataset": "Vilnius Public Transport GTFS (VilniausM.zip)",
            "provider": "LTSA / visimarsrutai.lt (data.gov.lt/datasets/1929/)",
            "license": "CC-BY-4.0",
        }
    )
    bad_cases.append(("ltsa_gtfs_attribution_in_core", m_ltsa_gtfs, "non-3D transit/GTFS dataset", True))

    m_stops_art = copy.deepcopy(sample_man)
    m_stops_art["artifacts"].append(
        {
            "name": "vilnius_feed.parquet",
            "format": "geoparquet",
            "url": "https://www.stops.lt/vilnius/vilnius/feed.zip",
            "sha256": "2" * 64,
            "size_bytes": 8801,
            "license": "CC-BY-4.0",
        }
    )
    bad_cases.append(("stops_lt_artifact_url_in_core", m_stops_art, "revocable JUDU/stops.lt artifact", True))

    m_judu_art = copy.deepcopy(sample_man)
    m_judu_art["artifacts"].append(
        {
            "name": "judu_realtime.parquet",
            "format": "geoparquet",
            "url": "https://cdn.open-vilnius-3d.example/releases/v2026.1/realtime.parquet",
            "sha256": "3" * 64,
            "size_bytes": 512,
            "license": "CC-BY-4.0",
        }
    )
    bad_cases.append(("judu_artifact_name_in_core", m_judu_art, "revocable JUDU/stops.lt artifact", True))

    m_transit_art = copy.deepcopy(sample_man)
    m_transit_art["artifacts"].append(
        {
            "name": "transit_stops.parquet",
            "format": "geoparquet",
            "url": "https://cdn.open-vilnius-3d.example/releases/v2026.1/layer_a.parquet",
            "sha256": "4" * 64,
            "size_bytes": 8801,
            "license": "CC-BY-4.0",
        }
    )
    bad_cases.append(("transit_stops_artifact_name_only", m_transit_art, "non-3D transit/GTFS artifact", True))

    m_gtfs_art = copy.deepcopy(sample_man)
    m_gtfs_art["artifacts"].append(
        {
            "name": "layer_b.parquet",
            "format": "geoparquet",
            "url": "https://cdn.open-vilnius-3d.example/releases/v2026.1/vilnius_gtfs.parquet",
            "sha256": "5" * 64,
            "size_bytes": 4096,
            "license": "CC-BY-4.0",
        }
    )
    bad_cases.append(("gtfs_artifact_url_only", m_gtfs_art, "non-3D transit/GTFS artifact", True))

    m_comp_disallowed = copy.deepcopy(sample_man)
    m_comp_disallowed["companion_attributions"] = [
        {"dataset": "Panoramax", "provider": "Panoramax", "license": "CC-BY-SA-4.0"}
    ]
    bad_cases.append(("companion_field_disallowed", m_comp_disallowed, "Additional properties are not allowed", True))

    m_nzt = copy.deepcopy(sample_man)
    _find_attr(m_nzt, "lidar_dr_lt")["provider"] = "SSVA / geoportal.lt"
    bad_cases.append(("lidar_missing_nzt", m_nzt, "Nacionalinė žemės tarnyba prie Aplinkos ministerijos", True))

    m_nzt_nocopy = copy.deepcopy(sample_man)
    _find_attr(m_nzt_nocopy, "lidar_dr_lt")["provider"] = "Nacionalinė žemės tarnyba prie Aplinkos ministerijos, 2025 (via geoportal.lt)"
    bad_cases.append(("lidar_missing_copyright", m_nzt_nocopy, "Order Nr. D1-395 Art. 21-22", True))

    m_nzt_noyear = copy.deepcopy(sample_man)
    _find_attr(m_nzt_noyear, "lidar_dr_lt")["provider"] = "© Nacionalinė žemės tarnyba prie Aplinkos ministerijos (via geoportal.lt)"
    bad_cases.append(("lidar_missing_year", m_nzt_noyear, "Order Nr. D1-395 Art. 21-22", True))

    m_grpk_noam = copy.deepcopy(sample_man)
    _find_attr(m_grpk_noam, "grpk")["provider"] = "VšĮ Statybos sektoriaus vystymo agentūra (SSVA) / geoportal.lt"
    bad_cases.append(("grpk_missing_ministry", m_grpk_noam, "Lietuvos Respublikos aplinkos ministerija", True))

    m_grpk_nossva = copy.deepcopy(sample_man)
    _find_attr(m_grpk_nossva, "grpk")["provider"] = "© Lietuvos Respublikos aplinkos ministerija (via geoportal.lt)"
    bad_cases.append(("grpk_missing_ssva", m_grpk_nossva, "and SSVA", True))

    m_missing_grpk = copy.deepcopy(sample_man)
    m_missing_grpk["attributions"] = [a for a in m_missing_grpk["attributions"] if "grpk" not in a["dataset"].lower()]
    bad_cases.append(("missing_grpk_attribution_for_buildings", m_missing_grpk, "core buildings/walls artifact requires a matching GRPK", True))

    m_no_lic = copy.deepcopy(sample_man)
    del m_no_lic["artifacts"][0]["license"]
    bad_cases.append(("core_artifact_missing_license", m_no_lic, "'license' is a required property", True))

    m_dup_core = copy.deepcopy(sample_man)
    m_dup_core["artifacts"].append(copy.deepcopy(m_dup_core["artifacts"][0]))
    bad_cases.append(("duplicate_core_artifact", m_dup_core, "duplicate artifact name", True))

    for cname, payload, expected_substr, expect_single in bad_cases:
        errs = _write_and_validate(payload, cname)
        assert errs, f"Expected manifest validation failure for {cname}, got 0 errors"
        assert any(expected_substr in e for e in errs), (
            f"Case {cname}: expected substring {expected_substr!r} in errors, got {errs}"
        )
        if expect_single:
            assert len(errs) == 1, f"Expected isolated single error for {cname}, got {errs}"

    # 5. export_all and enrich_buildings_with_lidar both fail closed on entry when manifest is contaminated or missing
    pdir = tmp_path / "pdir_contam"
    vdir = tmp_path / "vdir_contam"
    pdir.mkdir()
    write_geoparquet(
        [{"building_id": "grpk:C1", "rc_use_title": "Culture", "footprint_area_m2": 50.0, "wall_count": 4, "number_of_dwellings": None, "grpk_version": "2026-11-29Z", "geometry": Polygon([(582500, 6062500), (582510, 6062500), (582510, 6062508), (582500, 6062508)])}],
        pdir / "buildings.parquet",
        "EPSG:3346",
    )
    bad_man_path = pdir / "bad_manifest.json"
    bad_man_path.write_text(json.dumps(m_sa), encoding="utf-8")
    with pytest.raises(ValueError, match="Input --manifest-in failed schema validation"):
        export_all(pdir, vdir, ROOT / "config" / "pilot_tile.json", manifest_in=bad_man_path)
    assert not (vdir / "buildings.geojson").exists()

    empty_lidar_dir = tmp_path / "empty_lidar"
    empty_lidar_dir.mkdir()
    with pytest.raises(ValueError, match="Input manifest failed schema validation"):
        enrich_buildings_with_lidar(pdir / "buildings.parquet", empty_lidar_dir, manifest_path=bad_man_path)
    with pytest.raises(FileNotFoundError, match="Explicitly requested manifest does not exist"):
        enrich_buildings_with_lidar(pdir / "buildings.parquet", empty_lidar_dir, manifest_path=tmp_path / "missing_manifest.json")


def test_published_scans_catalog_and_sync_pipeline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import copy
    import hashlib
    import io
    import urllib.error
    import urllib.request

    from pipeline.spz_preview import encode_spz_v3_bytes
    from pipeline.sync_published_scans import (
        ALLOWED_RELEASE_URL_PREFIX,
        MAX_SPZ_BYTES,
        MAX_TOTAL_PAGES_SPZ_BYTES,
        _AllowlistedRedirectHandler,
        _fetch_verified_asset,
        sync_published_scans,
        validate_published_catalog,
    )

    # 1. Committed config/published_scans.json must pass strict validation (no hardcoded cardinality)
    real_cat = strict_json_loads((ROOT / "config" / "published_scans.json").read_text(encoding="utf-8"))
    validated = validate_published_catalog(real_cat)
    assert len(validated) >= 1

    # 2. Isolated synthetic catalog fixture for fail-closed validation & exact size-budget boundary checks
    base_entry = {
        "scan_id": "vilnius_fixture_01",
        "title": "Fixture scan",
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
                "filename": "vilnius_fixture_01.spz",
                "url": f"{ALLOWED_RELEASE_URL_PREFIX}scans-v0.1/vilnius_fixture_01.spz",
                "sha256": "a" * 64,
                "size_bytes": 1024,
            },
            "sparse_cams": {
                "filename": "vilnius_fixture_01.sparse_cams.json",
                "url": f"{ALLOWED_RELEASE_URL_PREFIX}scans-v0.1/vilnius_fixture_01.sparse_cams.json",
                "sha256": "b" * 64,
                "size_bytes": 512,
            },
            "align_pts": {
                "filename": "vilnius_fixture_01.align_pts.npy",
                "url": f"{ALLOWED_RELEASE_URL_PREFIX}scans-v0.1/vilnius_fixture_01.align_pts.npy",
                "sha256": "c" * 64,
                "size_bytes": 512,
            },
            "camera_centers": {
                "filename": "vilnius_fixture_01.camera_centers.npy",
                "url": f"{ALLOWED_RELEASE_URL_PREFIX}scans-v0.1/vilnius_fixture_01.camera_centers.npy",
                "sha256": "d" * 64,
                "size_bytes": 256,
            },
        },
    }
    base_cat = {"schema_version": "1.0.0", "scans": [base_entry]}

    def _mut(fn):
        c = copy.deepcopy(base_cat)
        fn(c)
        return c

    bad_catalogs = [
        ("non_cc_by", _mut(lambda c: c["scans"][0].__setitem__("license", "CC-BY-SA-4.0")), "CC-BY-4.0"),
        ("missing_gdpr", _mut(lambda c: c["scans"][0]["gdpr_signoff"].__setitem__("status", "pending")), "approved_zero_pii"),
        ("traversal_id", _mut(lambda c: c["scans"][0].__setitem__("scan_id", "../../escape")), "scan_id is invalid"),
        ("ssrf_url", _mut(lambda c: c["scans"][0]["assets"]["spz"].__setitem__("url", "https://evil.example/a.spz")), "must equal"),
        ("tag_mismatch", _mut(lambda c: c["scans"][0].__setitem__("release_tag", "scans-v9.9")), "release_url must equal"),
        ("bad_sha", _mut(lambda c: c["scans"][0]["assets"]["spz"].__setitem__("sha256", "not-a-sha")), "64 lowercase hex"),
        ("dup_id", _mut(lambda c: c["scans"].append(copy.deepcopy(c["scans"][0]))), "Duplicate scan_id"),
        ("spz_over_cap", _mut(lambda c: c["scans"][0]["assets"]["spz"].__setitem__("size_bytes", MAX_SPZ_BYTES + 1)), "outside"),
    ]
    for label, payload, needle in bad_catalogs:
        with pytest.raises(ValueError, match=needle):
            validate_published_catalog(payload)

    # Exact MAX_SPZ_BYTES boundary passes; 28 x 25 MB == 700 MB passes; 29 x 25 MB exceeds 700 MB budget
    exact_cap = _mut(lambda c: c["scans"][0]["assets"]["spz"].__setitem__("size_bytes", MAX_SPZ_BYTES))
    assert len(validate_published_catalog(exact_cap)) == 1
    assert MAX_TOTAL_PAGES_SPZ_BYTES == 28 * MAX_SPZ_BYTES
    scans_28 = []
    for i in range(28):
        e = copy.deepcopy(exact_cap["scans"][0])
        e["scan_id"] = f"vilnius_budget_{i:02d}"
        scans_28.append(e)
    assert len(validate_published_catalog({"schema_version": "1.0.0", "scans": scans_28})) == 28
    e29 = copy.deepcopy(exact_cap["scans"][0])
    e29["scan_id"] = "vilnius_budget_28"
    with pytest.raises(ValueError, match="exceeds Pages budget"):
        validate_published_catalog({"schema_version": "1.0.0", "scans": scans_28 + [e29]})

    # Redirect allowlist blocks non-GitHub hosts and non-HTTPS schemes
    redir = _AllowlistedRedirectHandler()
    dummy_req = urllib.request.Request(ALLOWED_RELEASE_URL_PREFIX + "scans-v0.1/a.spz")
    with pytest.raises(ValueError, match="Disallowed redirect"):
        redir.redirect_request(dummy_req, None, 302, "Found", {}, "https://evil.example/a.spz")
    with pytest.raises(ValueError, match="Disallowed redirect"):
        redir.redirect_request(dummy_req, None, 302, "Found", {}, "http://github.com/a.spz")
    allowed_req = redir.redirect_request(
        dummy_req, None, 302, "Found", {}, "https://release-assets.githubusercontent.com/github-production-release-asset/123"
    )
    assert allowed_req is not None and allowed_req.full_url.startswith("https://release-assets.githubusercontent.com/")

    # 3. Direct network-branch tests of _fetch_verified_asset via stubbed opener (happy, tamper, oversize, truncated, retry counts)
    good_payload = b"vilnius-3dgs-release-bytes-payload"
    good_asset = {
        "filename": "vilnius_net_test.spz",
        "url": f"{ALLOWED_RELEASE_URL_PREFIX}scans-v0.1/vilnius_net_test.spz",
        "sha256": hashlib.sha256(good_payload).hexdigest(),
        "size_bytes": len(good_payload),
    }

    def _stub_sequence(outcomes: list):
        calls = {"n": 0}

        class _Resp(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        class _Opener:
            def open(self, req, timeout=90):
                idx = min(calls["n"], len(outcomes) - 1)
                calls["n"] += 1
                item = outcomes[idx]
                if isinstance(item, Exception):
                    raise item
                return _Resp(item)

        return (lambda *handlers: _Opener()), calls

    # Happy path
    opener_fn, calls = _stub_sequence([good_payload])
    monkeypatch.setattr(urllib.request, "build_opener", opener_fn)
    assert _fetch_verified_asset(good_asset, retry_delay_sec=0.0) == good_payload
    assert calls["n"] == 1

    # Transient HTTP 503 retries and succeeds on attempt 2
    err_503 = urllib.error.HTTPError(good_asset["url"], 503, "Unavailable", {}, None)
    opener_fn, calls = _stub_sequence([err_503, good_payload])
    monkeypatch.setattr(urllib.request, "build_opener", opener_fn)
    assert _fetch_verified_asset(good_asset, retry_delay_sec=0.0) == good_payload
    assert calls["n"] == 2

    # Non-retryable HTTP 404 fails immediately on attempt 1
    err_404 = urllib.error.HTTPError(good_asset["url"], 404, "Not Found", {}, None)
    opener_fn, calls = _stub_sequence([err_404, good_payload])
    monkeypatch.setattr(urllib.request, "build_opener", opener_fn)
    with pytest.raises(urllib.error.HTTPError):
        _fetch_verified_asset(good_asset, retry_delay_sec=0.0)
    assert calls["n"] == 1

    # Same-size SHA-256 tamper fails immediately (no retry)
    same_size_tampered = bytes([good_payload[0] ^ 0xFF]) + good_payload[1:]
    opener_fn, calls = _stub_sequence([same_size_tampered])
    monkeypatch.setattr(urllib.request, "build_opener", opener_fn)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        _fetch_verified_asset(good_asset, retry_delay_sec=0.0)
    assert calls["n"] == 1

    # Oversize and truncated responses fail immediately
    opener_fn, calls = _stub_sequence([good_payload + b"EXTRA"])
    monkeypatch.setattr(urllib.request, "build_opener", opener_fn)
    with pytest.raises(ValueError, match="exceeded declared size_bytes"):
        _fetch_verified_asset(good_asset, retry_delay_sec=0.0)
    assert calls["n"] == 1

    opener_fn, calls = _stub_sequence([good_payload[:-3]])
    monkeypatch.setattr(urllib.request, "build_opener", opener_fn)
    with pytest.raises(ValueError, match="truncated"):
        _fetch_verified_asset(good_asset, retry_delay_sec=0.0)
    assert calls["n"] == 1

    # 4. End-to-end offline sync_published_scans: inventory-owned cleanup, preserving unrelated meta.json & extra files,
    #    preserving prior outputs when a multi-scan sync fails, and empty-catalog cleanup
    rng = np.random.default_rng(7)
    n = 300
    pos = np.column_stack([rng.uniform(-4, 4, n), rng.uniform(-3, 0, n), rng.uniform(2, 8, n)]).astype(np.float32)
    spz_b = encode_spz_v3_bytes(
        pos,
        np.full((n, 3), -1.8, dtype=np.float32),
        np.tile(np.array([[0.0, 0.0, 0.0, 1.0]], dtype=np.float32), (n, 1)),
        np.full(n, 0.9, dtype=np.float32),
        np.full((n, 3), 0.6, dtype=np.float32),
    )
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    cams_arr = np.column_stack([np.linspace(-2, 2, 6), np.full(6, -1.0), np.full(6, 1.0)]).astype(np.float64)
    sc_bytes = json.dumps([{"name": f"{i:04d}.jpg", "down_xyz": [0.0, 1.0, 0.0]} for i in range(6)]).encode("utf-8")

    def _seed_scan(sid: str) -> dict:
        (cache_dir / f"{sid}.spz").write_bytes(spz_b)
        np.save(cache_dir / f"{sid}.align_pts.npy", pos[:120])
        np.save(cache_dir / f"{sid}.camera_centers.npy", cams_arr)
        (cache_dir / f"{sid}.sparse_cams.json").write_bytes(sc_bytes)

        def _asset(fname: str) -> dict:
            b = (cache_dir / fname).read_bytes()
            return {
                "filename": fname,
                "url": f"{ALLOWED_RELEASE_URL_PREFIX}scans-v0.1/{fname}",
                "sha256": hashlib.sha256(b).hexdigest(),
                "size_bytes": len(b),
            }

        return {
            "scan_id": sid,
            "title": f"Synthetic {sid}",
            "release_tag": "scans-v0.1",
            "release_url": "https://github.com/TheSpy/open-vilnius-3d/releases/tag/scans-v0.1",
            "license": "CC-BY-4.0",
            "captured_at": "2026-12-30",
            "contributor": "test-user",
            "capture_method": "colab_pycolmap_gsplat_v1.3",
            "gps_prior_wgs84": [25.2795, 54.6864],
            "gdpr_signoff": {"reviewer": "test-user", "signed_at": "2026-12-30", "status": "approved_zero_pii"},
            "assets": {
                "spz": _asset(f"{sid}.spz"),
                "sparse_cams": _asset(f"{sid}.sparse_cams.json"),
                "align_pts": _asset(f"{sid}.align_pts.npy"),
                "camera_centers": _asset(f"{sid}.camera_centers.npy"),
            },
        }

    scan_a = "vilnius_test_pub_01"
    scan_b = "vilnius_test_pub_02"
    entry_a = _seed_scan(scan_a)
    entry_b = _seed_scan(scan_b)

    out_dir = tmp_path / "viewer_scans"
    # Pre-seed an UNRELATED directory with matching scan-id name AND meta.json (not in prior index.json)
    unrelated_meta_dir = out_dir / "draft_unrelated_scan"
    unrelated_meta_dir.mkdir(parents=True)
    (unrelated_meta_dir / "meta.json").write_text('{"custom": true}', encoding="utf-8")
    (unrelated_meta_dir / "working.txt").write_text("do not delete", encoding="utf-8")

    # Initial sync publishes scan_a + scan_b
    cat_ab = tmp_path / "cat_ab.json"
    cat_ab.write_text(json.dumps({"schema_version": "1.0.0", "scans": [entry_a, entry_b]}, indent=2), encoding="utf-8")
    idx_ab = sync_published_scans(cat_ab, out_dir, local_cache_dir=cache_dir)
    assert len(idx_ab["scans"]) == 2
    assert (unrelated_meta_dir / "working.txt").is_file() and (unrelated_meta_dir / "meta.json").is_file()

    # Add an extra user file inside formerly-published scan_b, then remove scan_b from catalog:
    # generated scan_b.spz & meta.json must be removed, while extra user file & directory stay intact!
    (out_dir / scan_b / "user_notes.txt").write_text("preserve me", encoding="utf-8")
    cat_a = tmp_path / "cat_a.json"
    cat_a.write_text(json.dumps({"schema_version": "1.0.0", "scans": [entry_a]}, indent=2), encoding="utf-8")
    idx = sync_published_scans(cat_a, out_dir, local_cache_dir=cache_dir)
    assert len(idx["scans"]) == 1 and idx["scans"][0]["scan_id"] == scan_a
    assert not (out_dir / scan_b / f"{scan_b}.spz").exists()
    assert not (out_dir / scan_b / "meta.json").exists()
    assert (out_dir / scan_b / "user_notes.txt").is_file()
    assert (unrelated_meta_dir / "working.txt").is_file() and (unrelated_meta_dir / "meta.json").is_file()

    assert idx["scans"][0]["meta_url"] == f"./data/scans/{scan_a}/meta.json"
    assert (out_dir / scan_a / f"{scan_a}.spz").read_bytes() == spz_b
    meta = json.loads((out_dir / scan_a / "meta.json").read_text(encoding="utf-8"))
    assert meta["published"] is True and meta["license"] == "CC-BY-4.0"
    assert meta["urls"]["spz"] == f"./data/scans/{scan_a}/{scan_a}.spz"
    assert len(meta["framing"]["views"]) >= 1
    assert set(meta["download_assets"].keys()) == {"spz", "sparse_cams", "align_pts", "camera_centers"}

    # Two-scan sync where scan #2 fails SHA-256 MUST preserve existing out_dir snapshot completely
    prev_index_bytes = (out_dir / "index.json").read_bytes()
    tampered = bytearray(spz_b)
    tampered[0] ^= 0xFF
    (cache_dir / f"{scan_b}.spz").write_bytes(bytes(tampered))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        sync_published_scans(cat_ab, out_dir, local_cache_dir=cache_dir)
    assert (out_dir / "index.json").read_bytes() == prev_index_bytes
    assert (out_dir / scan_a / f"{scan_a}.spz").read_bytes() == spz_b
    (cache_dir / f"{scan_b}.spz").write_bytes(spz_b)

    # Empty catalog cleans owned scan_a (removing empty dir) while preserving unrelated_meta_dir
    cat_empty = tmp_path / "cat_empty.json"
    cat_empty.write_text(json.dumps({"schema_version": "1.0.0", "scans": []}), encoding="utf-8")
    idx_empty = sync_published_scans(cat_empty, out_dir, local_cache_dir=cache_dir)
    assert idx_empty["scans"] == []
    assert not (out_dir / scan_a).exists()
    assert (unrelated_meta_dir / "working.txt").is_file()

    # Malformed sparse_cams.json, non-finite camera_centers.npy, and shifted align_pts.npy all fail closed
    (cache_dir / f"{scan_a}.sparse_cams.json").write_bytes(b"{}")
    bad_sc_entry = copy.deepcopy(entry_a)
    bad_sc_entry["assets"]["sparse_cams"]["size_bytes"] = 2
    bad_sc_entry["assets"]["sparse_cams"]["sha256"] = hashlib.sha256(b"{}").hexdigest()
    bad_sc_cat = tmp_path / "bad_sc.json"
    bad_sc_cat.write_text(json.dumps({"schema_version": "1.0.0", "scans": [bad_sc_entry]}), encoding="utf-8")
    with pytest.raises(ValueError, match="non-empty JSON array"):
        sync_published_scans(bad_sc_cat, out_dir, local_cache_dir=cache_dir)
    (cache_dir / f"{scan_a}.sparse_cams.json").write_bytes(sc_bytes)

    bad_cams = cams_arr.copy()
    bad_cams[0, 0] = np.nan
    np.save(cache_dir / f"{scan_a}.camera_centers.npy", bad_cams)
    bad_cams_bytes = (cache_dir / f"{scan_a}.camera_centers.npy").read_bytes()
    bad_cams_entry = copy.deepcopy(entry_a)
    bad_cams_entry["assets"]["camera_centers"]["size_bytes"] = len(bad_cams_bytes)
    bad_cams_entry["assets"]["camera_centers"]["sha256"] = hashlib.sha256(bad_cams_bytes).hexdigest()
    bad_cams_cat = tmp_path / "bad_cams.json"
    bad_cams_cat.write_text(json.dumps({"schema_version": "1.0.0", "scans": [bad_cams_entry]}), encoding="utf-8")
    with pytest.raises(ValueError, match="NaN or Inf"):
        sync_published_scans(bad_cams_cat, out_dir, local_cache_dir=cache_dir)
    np.save(cache_dir / f"{scan_a}.camera_centers.npy", cams_arr)

    np.save(cache_dir / f"{scan_a}.align_pts.npy", pos[:120] + np.array([30.0, 0.0, 0.0], dtype=np.float32))
    bad_pts_bytes = (cache_dir / f"{scan_a}.align_pts.npy").read_bytes()
    bad_pts_entry = copy.deepcopy(entry_a)
    bad_pts_entry["assets"]["align_pts"]["size_bytes"] = len(bad_pts_bytes)
    bad_pts_entry["assets"]["align_pts"]["sha256"] = hashlib.sha256(bad_pts_bytes).hexdigest()
    bad_pts_cat = tmp_path / "bad_pts.json"
    bad_pts_cat.write_text(json.dumps({"schema_version": "1.0.0", "scans": [bad_pts_entry]}), encoding="utf-8")
    with pytest.raises(ValueError, match="consistency check"):
        sync_published_scans(bad_pts_cat, out_dir, local_cache_dir=cache_dir)
    np.save(cache_dir / f"{scan_a}.align_pts.npy", pos[:120])

    # 5. Wiring & safety checks on pages.yml, viewer/spz.html, and viewer/index.html
    pages_yml = (ROOT / ".github" / "workflows" / "pages.yml").read_text(encoding="utf-8")
    assert "pipeline.sync_published_scans" in pages_yml and "config/published_scans.json" in pages_yml
    spz_html = (ROOT / "viewer" / "spz.html").read_text(encoding="utf-8")
    idx_html = (ROOT / "viewer" / "index.html").read_text(encoding="utf-8")
    assert "./data/scans/index.json" in spz_html and "./data/scans/index.json" in idx_html
    assert "safeHttpsUrl" in spz_html and "download_assets" in spz_html
    assert "handleLoadError" in spz_html and "bootSeq" in spz_html and "setLocalSelectPlaceholder" in spz_html
    assert "Local file (unverified, not uploaded)" in spz_html and "u.searchParams.delete('scan')" in spz_html
    assert 'id="btn-toggle-hud"' in spz_html and 'id="spz-hud-body"' in spz_html
    assert "setHudCollapsed(true)" in spz_html and "setHudCollapsed(false)" in spz_html
    assert "touch-action: none" in spz_html and "(max-width: 900px), (max-height: 560px)" in spz_html
    assert "THREE.TOUCH.DOLLY_PAN" in spz_html
    assert 'id="walk-dock"' in spz_html and 'id="walk-slider"' in spz_html
    assert 'id="btn-walk-play"' in spz_html and 'id="btn-walk-fwd"' in spz_html and 'id="btn-walk-back"' in spz_html
    assert "applyWalkProgress" in spz_html and "rebuildWalkPath" in spz_html and "visibilitychange" in spz_html
    assert "Array.isArray(framing.walk_path)" in spz_html and "v.name !== '03_end_overview'" in spz_html
    assert "nearestWalkT" in spz_html and "e.pointerType === 'mouse' && e.button !== 0" in spz_html

    # Verify estimate_viewer_framing exports monotonic walk_path (forward, reversed, 3-cam, and [] without cameras)
    from pipeline.spz_preview import estimate_viewer_framing as _evf, load_spz_bytes as _lsb
    _cloud = _lsb((cache_dir / f"{scan_a}.spz").read_bytes())
    _cams_40 = np.column_stack([np.zeros(40), np.full(40, -1.5), np.linspace(0.0, 20.0, 40)])
    _fr_with = _evf(_cloud, camera_centers=_cams_40)
    assert isinstance(_fr_with.get("walk_path"), list) and len(_fr_with["walk_path"]) == 32
    _z_fwd = [p[2] for p in _fr_with["walk_path"]]
    assert all(_z_fwd[i] <= _z_fwd[i + 1] for i in range(len(_z_fwd) - 1)) and _z_fwd[0] < _z_fwd[-1]
    _fr_rev = _evf(_cloud, camera_centers=_cams_40[::-1])
    _z_rev = [p[2] for p in _fr_rev["walk_path"]]
    assert len(_z_rev) == 32 and all(_z_rev[i] >= _z_rev[i + 1] for i in range(len(_z_rev) - 1)) and _z_rev[0] > _z_rev[-1]
    _fr_3 = _evf(_cloud, camera_centers=_cams_40[:3])
    assert len(_fr_3.get("walk_path", [])) == 3
    _fr_without = _evf(_cloud, camera_centers=None)
    assert _fr_without.get("walk_path") == []
    assert all(not v["name"].endswith("end_overview") for v in _fr_without["views"])

    # 6. Optional path_wgs84 corridor + spz_download_url + fullmatch() hardening + redesigned viewer/index.html UX
    real_cat = strict_json_loads((ROOT / "config" / "published_scans.json").read_text(encoding="utf-8"))
    validate_published_catalog(real_cat)
    real_by_id = {s["scan_id"]: s for s in real_cat["scans"]}
    assert {"vilnius_vilniaus_g_pixel_v13", "vilnius_gedimino_pr_pixel_v13"} <= set(real_by_id)
    for sid in ("vilnius_vilniaus_g_pixel_v13", "vilnius_gedimino_pr_pixel_v13"):
        assert isinstance(real_by_id[sid].get("path_wgs84"), list) and len(real_by_id[sid]["path_wgs84"]) >= 2
    for entry in real_cat["scans"]:
        v_path = entry.get("path_wgs84")
        if v_path is not None:
            for lon, lat in v_path:
                assert 25.25 <= lon <= 25.31 and 54.67 <= lat <= 54.71

    entry_with_path = copy.deepcopy(entry_a)
    entry_with_path["path_wgs84"] = [[25.2796, 54.6870], [25.2795, 54.6864], [25.27947, 54.68595]]
    cat_path = tmp_path / "cat_path.json"
    cat_path.write_text(json.dumps({"schema_version": "1.0.0", "scans": [entry_with_path]}), encoding="utf-8")
    idx_path = sync_published_scans(cat_path, out_dir, local_cache_dir=cache_dir)
    assert idx_path["scans"][0]["path_wgs84"] == entry_with_path["path_wgs84"]
    assert idx_path["scans"][0]["spz_download_url"] == entry_with_path["assets"]["spz"]["url"]
    meta_path = json.loads((out_dir / scan_a / "meta.json").read_text(encoding="utf-8"))
    assert meta_path["path_wgs84"] == entry_with_path["path_wgs84"]

    # Fail-closed path_wgs84 & fullmatch() validation checks
    for bad_path, pattern in (
        ([[25.2795, 54.6864]], "2\\.\\.500"),
        ([[25.2795, 54.6864]] * 501, "2\\.\\.500"),
        ([[25.2795, 95.0], [25.2794, 54.6860]], "WGS84 bounds"),
        ([[True, 54.6864], [25.2794, 54.6860]], "\\[lon, lat\\]"),
        ([[float("nan"), 54.6864], [25.2794, 54.6860]], "WGS84 bounds"),
    ):
        bad_entry = copy.deepcopy(entry_a)
        bad_entry["path_wgs84"] = bad_path
        with pytest.raises(ValueError, match=pattern):
            validate_published_catalog({"schema_version": "1.0.0", "scans": [bad_entry]})

    bad_nl = copy.deepcopy(entry_a)
    bad_nl["scan_id"] = f"{scan_a}\n"
    with pytest.raises(ValueError, match="scan_id is invalid"):
        validate_published_catalog({"schema_version": "1.0.0", "scans": [bad_nl]})

    bad_tag_nl = copy.deepcopy(entry_a)
    bad_tag_nl["release_tag"] = "scans-v0.1\n"
    with pytest.raises(ValueError, match="release_tag is invalid"):
        validate_published_catalog({"schema_version": "1.0.0", "scans": [bad_tag_nl]})

    # Redesigned Map-First Floating Chrome viewer/index.html invariants (pure CC-BY-4.0 3D + 3DGS)
    assert 'id="hud-spotlight"' in idx_html and 'id="hud-layers"' in idx_html
    assert 'id="btn-toggle-layers"' in idx_html and 'id="btn-toggle-spotlight"' in idx_html
    assert '<details class="ref-drawer" id="ref-compare-drawer">' in idx_html
    assert 'id="lyr-scans" checked />' in idx_html and 'id="lyr-pilot-tile" checked />' in idx_html
    assert "published-scans-corridors" in idx_html and "scan-map-pin" in idx_html
    assert "safeHttpsUrl" in idx_html and "safeViewerUrl" in idx_html
    assert "@media (max-width: 900px)" in idx_html
    # Removed legacy placeholder, transit, Panoramax, and duplicate-banner clutter
    for removed in (
        "Scan Slot: Municipality",
        "Proposal: Žaliasis tiltas Tram",
        "sample-scan-fill",
        "proposal-corridor",
        'id="height-notice"',
        'id="lyr-stops"',
        'id="lyr-pano"',
        'id="row-live-transit"',
    ):
        assert removed not in idx_html, f"Legacy clutter {removed!r} must stay removed from viewer/index.html"


def test_vendored_viewer_assets_lazy_loading_credit_line_and_resilient_deploy(tmp_path) -> None:
    """Same-origin vendored libraries, lazy deck.gl, render-on-demand splats, visible credit, cached open data."""
    from pipeline.vendor_viewer_assets import check_vendor_integrity

    # 1. Vendored files + manifest are intact (offline size + SHA-256; no stray files, pins match ASSETS)
    assert check_vendor_integrity() == []

    idx_html = (ROOT / "viewer" / "index.html").read_text(encoding="utf-8")
    spz_html = (ROOT / "viewer" / "spz.html").read_text(encoding="utf-8")

    # 2. No CDN at runtime; every vendored reference points at a manifest entry
    for html_name, html in (("index.html", idx_html), ("spz.html", spz_html)):
        for cdn_host in ("unpkg.com", "cdn.jsdelivr.net", "jsdelivr", "unpkg"):
            assert cdn_host not in html, f"viewer/{html_name} must not reference {cdn_host}"
    manifest = json.loads((ROOT / "viewer" / "vendor" / "manifest.json").read_text(encoding="utf-8"))
    vendored_files = {entry["file"] for entry in manifest["assets"]}
    import re

    # (three.core.js and the three addons are resolved via relative imports / the import-map prefix)
    for ref in set(re.findall(r"vendor/([A-Za-z0-9@._/-]+)", idx_html + spz_html)) - {"manifest.json", "README.md"}:
        assert any(f == ref or f.startswith(ref) for f in vendored_files), f"viewer references unknown vendor path {ref!r}"
    for direct in (
        "maplibre-gl-4.7.1/maplibre-gl.css", "maplibre-gl-4.7.1/maplibre-gl.js", "deck-gl-9.1.14/dist.min.js",
        "loaders-gl-i3s-4.3.4/dist.min.js", "three-0.188.0/three.module.js", "spark-2.5.0/spark.module.js",
    ):
        assert direct in vendored_files and (direct in idx_html or direct in spz_html), f"{direct} must be referenced by the viewer"
    assert 'href="vendor/maplibre-gl-4.7.1/maplibre-gl.css"' in idx_html
    assert '<script src="vendor/maplibre-gl-4.7.1/maplibre-gl.js"></script>' in idx_html
    assert '"three": "./vendor/three-0.188.0/three.module.js"' in spz_html
    assert '"three/addons/": "./vendor/three-0.188.0/addons/"' in spz_html
    assert '"@sparkjsdev/spark": "./vendor/spark-2.5.0/spark.module.js"' in spz_html

    # 3. deck.gl + @loaders.gl/i3s load lazily on the first LoD2 / I3S toggle, never at page load; the I3S loader
    #    is a separate step so a failed loaders.gl download neither blocks the LoD2.2 layer nor prevents a retry
    assert "<script src=\"vendor/deck-gl" not in idx_html and "<script src=\"vendor/loaders-gl" not in idx_html
    assert "function ensureDeckLibs()" in idx_html and "function ensureI3sLibs()" in idx_html
    assert idx_html.count("await ensureDeckLibs()") == 1, "the LoD2.2 toggle must await the lazy deck.gl load"
    assert idx_html.count("await ensureI3sLibs()") == 1, "the I3S toggles must await the lazy deck.gl + loaders.gl load"
    # 5. Always-visible one-line CC BY 4.0 credit (no click needed; no wrapping above phone width) carrying the mandatory NŽT credit
    assert 'id="attr-strip"' in idx_html and "attr-popover-wrap" not in idx_html and "attr-chip" not in idx_html
    strip = idx_html.split('id="attr-strip"', 1)[1].split("</div>", 1)[0]
    assert "© Nacionalinė žemės tarnyba prie Aplinkos ministerijos, 2025" in strip
    assert "© Lietuvos Respublikos aplinkos ministerija" in strip
    assert "https://creativecommons.org/licenses/by/4.0/" in strip
    strip_css = idx_html.split(".attr-strip {", 1)[1].split("}", 1)[0]
    assert "white-space: nowrap" in strip_css
    assert '@media (max-width: 640px)' in idx_html  # the only breakpoint where the NŽT credit may wrap (phones)

    # 4. spz.html renders on demand (no unconditional animation loop; SparkJS + OrbitControls request frames)
    assert "requestAnimationFrame(animate)" not in spz_html and "function animate(" not in spz_html
    assert "requestAnimationFrame(renderFrame)" in spz_html and "spark.onDirty = requestRender" in spz_html

    # 6. Pages deploy survives a live WFS outage via the cached last-good open-data snapshot
    pages_yml = (ROOT / ".github" / "workflows" / "pages.yml").read_text(encoding="utf-8")
    for needle in (
        "actions/cache/restore@v4",
        "actions/cache/save@v4",
        "id: open-data-cache",
        "id: fetch_open_data",
        "continue-on-error: true",
        "timeout-minutes:",
        "if: steps.fetch_open_data.outcome == 'success'",
        "pipeline.vendor_viewer_assets --check",
    ):
        assert needle in pages_yml, f"pages.yml must keep {needle!r}"
    # The snapshot must be saved and restored under the SAME path (GitHub keys cache entries by key and path) and the
    # save key must be the restore step's primary key, whose prefix is the widest restore-keys entry.
    restore_block = pages_yml.split("actions/cache/restore@v4", 1)[1].split("- name:", 1)[0]
    save_block = pages_yml.split("actions/cache/save@v4", 1)[1].split("- name:", 1)[0]

    m_restore_path = re.search(r"^\s*path:\s*(\S+)\s*$", restore_block, re.M)
    m_save_path = re.search(r"^\s*path:\s*(\S+)\s*$", save_block, re.M)
    assert m_restore_path and m_save_path and m_restore_path.group(1) == m_save_path.group(1) == "data/parquet-last-good"
    m_key = re.search(r"^\s*key:\s*(.+?)\s*$", restore_block, re.M)
    restore_keys_block = restore_block.split("restore-keys:", 1)[1]
    restore_keys = [ln.strip() for ln in restore_keys_block.splitlines() if ln.strip() and ln.strip() != "|"]
    assert len(restore_keys) == 1, "no broader restore prefix: only the exact tile-config + fetcher snapshot may be reused"
    first_restore_key = restore_keys[0]
    assert m_key
    key = m_key.group(1)
    assert key.startswith(first_restore_key) and key.endswith("-${{ github.run_id }}-${{ github.run_attempt }}")
    assert "hashFiles('config/pilot_tile.json', 'pipeline/fetch_open_data.py')" in first_restore_key
    assert "key: ${{ steps.open-data-cache.outputs.cache-primary-key }}" in save_block
    # A fresh fetch must never be deleted by the fallback, and an empty fetch must count as a failure.
    assert re.search(r"rm -rf data/parquet\s*\n\s*cp -R data/parquet-last-good data/parquet", pages_yml)
    # The zero-buildings guard embedded in pages.yml must fail on an empty fetch and pass on a non-empty one.
    import subprocess
    import sys
    import textwrap

    import pyarrow as pa

    guard = textwrap.dedent(pages_yml.split("<<'PY'", 1)[1].split("PY", 1)[0])
    assert "FROM 'data/parquet/buildings.parquet'" in guard
    for rows, expected_code in ((0, 1), (3, 0)):
        guard_dir = tmp_path / f"guard{rows}"
        (guard_dir / "data" / "parquet").mkdir(parents=True)
        pq.write_table(
            pa.table({"building_id": ["b"] * rows, "height_m": [10.0] * rows}),
            guard_dir / "data" / "parquet" / "buildings.parquet",
        )
        result = subprocess.run([sys.executable, "-c", guard], cwd=guard_dir, capture_output=True, text=True)
        assert result.returncode == expected_code, result.stderr
    ci_yml = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "concurrency:" in ci_yml and "group: ci-${{ github.ref }}" in ci_yml
    assert "enable-cache: true" in ci_yml and "pipeline.vendor_viewer_assets --check" in ci_yml

    # 7. LICENSE is the plain MIT text; the data-licensing scope note lives in the README next to the screenshot
    license_text = (ROOT / "LICENSE").read_text(encoding="utf-8")
    assert license_text.startswith("MIT License") and "Note on Data Licensing" not in license_text
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "## Licensing" in readme and "Data is not covered by the MIT license" in readme
    assert "docs/pipeline-metrics.md" in readme and "docs/img/viewer-pilot.png" in readme
    shot = ROOT / "docs" / "img" / "viewer-pilot.png"
    assert shot.is_file() and shot.stat().st_size <= 2_500_000



def test_vendor_integrity_check_rejects_corruption_missing_stray_and_pin_drift(tmp_path, monkeypatch) -> None:
    """The offline vendored-asset check must fail closed on tampered, missing, stray, or re-pinned files."""
    import shutil

    from pipeline import vendor_viewer_assets as vva

    src_vendor = vva.VENDOR_DIR.resolve()

    def fresh_copy() -> Path:
        dst = tmp_path / "vendor"
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src_vendor, dst)
        monkeypatch.setattr(vva, "VENDOR_DIR", dst)
        return dst

    fresh_copy()
    assert vva.check_vendor_integrity() == []

    root = fresh_copy()
    tampered = root / "deck-gl-9.1.14" / "dist.min.js"
    tampered.write_bytes(tampered.read_bytes()[:-1] + b"x")
    assert any("SHA-256 mismatch" in p for p in vva.check_vendor_integrity())

    root = fresh_copy()
    (root / "spark-2.5.0" / "spark.module.js").unlink()
    assert any("missing vendored file" in p for p in vva.check_vendor_integrity())

    root = fresh_copy()
    (root / "maplibre-gl-4.7.1" / "backdoor.js").write_text("fetch('https://evil.example')", encoding="utf-8")
    assert any("untracked file" in p for p in vva.check_vendor_integrity())

    root = fresh_copy()
    manifest_path = root / vva.MANIFEST_NAME
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["assets"][0]["version"] = "0.0.0"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    assert any("does not match" in p for p in vva.check_vendor_integrity())

    # Every redistributed package ships its upstream license text next to the library files.
    manifest = json.loads((vva.VENDOR_DIR.resolve() / vva.MANIFEST_NAME).read_text(encoding="utf-8"))
    packages = {e["package"] for e in manifest["assets"]}
    licensed = {e["package"] for e in manifest["assets"] if e.get("kind") == "license"}
    assert packages == licensed
