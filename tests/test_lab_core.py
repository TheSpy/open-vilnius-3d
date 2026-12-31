"""Core unit tests for the 50m x 50m Vilnius Walk-In 3D Quality Micro-Lab (`lab/`)."""
from __future__ import annotations

import json
import math
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest

from lab import COORD_FRAME
from lab.align_eval import (
    align_points_to_lidar_enu,
    compute_masked_psnr,
    compute_masked_ssim,
    estimate_cloud_scale_ratio,
    evaluate_lidar_geometry,
    extract_camera_up_prior,
    load_square_geometry_targets,
    load_square_lidar_targets,
)
from lab.build_square import (
    _compute_colmap_cache_fingerprint,
    _fill_terrain_holes,
    _reconcile_skip_colmap_artifacts,
    extract_frames_and_clip,
    fetch_or_load_ortho,
    select_sharpest_frames_by_bin,
    triangulate_cityjson_face,
)
from lab.geo import (
    DEFAULT_ORIGIN,
    ENUOrigin,
    enu_to_lks94_4x4,
    enu_yup_to_lks94,
    enu_yup_to_wgs84,
    lks94_to_enu_4x4,
    lks94_to_enu_yup,
    lks94_to_wgs84,
    wgs84_to_enu_yup,
    wgs84_to_lks94,
)
from lab.glb_writer import GlbMaterial, GlbNodeMesh, encode_glb_bytes, read_glb_summary
from lab.serve_lab import discover_experiments, make_lab_handler, resolve_confined_file
from lab.spz_io import (
    SpzCloud,
    encode_png_rgb,
    encode_spz_v3_bytes,
    load_spz_bytes,
    read_3dgs_ply,
    read_pointcloud_ply,
    render_spz_previews,
    write_3dgs_ply,
    write_pointcloud_ply,
)

ROOT = Path(__file__).resolve().parent.parent


def test_square_50m_config_contract():
    cfg_path = ROOT / "config" / "square_50m.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert cfg["square_id"] == "vilnius_vilniaus_g_50m"
    assert cfg["coord_frame"] == COORD_FRAME == "enu_yup_rhs"
    bbox = cfg["bbox_lks94"]
    assert bbox == [582475.0, 6061755.0, 582525.0, 6061805.0]
    assert math.isclose(bbox[2] - bbox[0], 50.0, abs_tol=1e-6)
    assert math.isclose(bbox[3] - bbox[1], 50.0, abs_tol=1e-6)
    assert cfg["origin_enu"]["e"] == 582500.0
    assert cfg["origin_enu"]["n"] == 6061780.0
    assert cfg["origin_enu"]["z_las07"] == 103.0
    assert cfg["sources"]["video_window_sec"] == [176.5, 202.5]
    assert cfg["sources"]["lidar_laz"].endswith("76_32-18.laz")
    for k in ("video_path", "lidar_laz", "open_city_dir", "parquet_dir"):
        assert not Path(cfg["sources"][k]).is_absolute(), f"config source {k} must be repo-relative"


def test_geo_lks94_wgs84_and_enu_yup_roundtrip():
    e0, n0, z0 = DEFAULT_ORIGIN.e, DEFAULT_ORIGIN.n, DEFAULT_ORIGIN.z_las07
    lon, lat = lks94_to_wgs84(e0, n0)
    assert 25.27 < lon < 25.29
    assert 54.68 < lat < 54.69
    e_back, n_back = wgs84_to_lks94(lon, lat)
    assert math.isclose(e_back, e0, abs_tol=1e-3)
    assert math.isclose(n_back, n0, abs_tol=1e-3)

    # Check exact right-handed Y-up ENU axes (+X=East, +Y=Up, -Z=North)
    M = lks94_to_enu_4x4(DEFAULT_ORIGIN)
    M_inv = enu_to_lks94_4x4(DEFAULT_ORIGIN)
    assert math.isclose(float(np.linalg.det(M[:3, :3])), 1.0, abs_tol=1e-9)
    assert np.allclose(M @ M_inv, np.eye(4), atol=1e-9)

    pts_enz = np.array(
        [
            [e0, n0, z0],               # origin -> (0, 0, 0)
            [e0 + 10.0, n0, z0],        # +10m East -> (+10, 0, 0)
            [e0, n0 + 15.0, z0],        # +15m North -> (0, 0, -15)
            [e0, n0, z0 + 7.5],         # +7.5m Up -> (0, +7.5, 0)
        ],
        dtype=np.float64,
    )
    pts_enu = lks94_to_enu_yup(pts_enz, origin=DEFAULT_ORIGIN)
    expected = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 0.0, -15.0], [0.0, 7.5, 0.0]])
    assert np.allclose(pts_enu, expected, atol=1e-9)
    assert np.allclose(enu_yup_to_lks94(pts_enu, origin=DEFAULT_ORIGIN), pts_enz, atol=1e-9)

    x, y, z = wgs84_to_enu_yup(lon, lat, 110.5, origin=DEFAULT_ORIGIN)
    assert abs(x) < 1e-3 and abs(z) < 1e-3 and math.isclose(y, 7.5, abs_tol=1e-6)
    lon2, lat2, z2 = enu_yup_to_wgs84(x, y, z, origin=DEFAULT_ORIGIN)
    assert math.isclose(lon2, lon, abs_tol=1e-6)
    assert math.isclose(lat2, lat, abs_tol=1e-6)
    assert math.isclose(z2, 110.5, abs_tol=1e-6)


def test_glb_writer_roundtrip():
    pos = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float32)
    nrm = np.array([[0.0, 1.0, 0.0]] * 3, dtype=np.float32)
    uv = np.array([[0.0, 1.0], [1.0, 1.0], [0.0, 0.0]], dtype=np.float32)
    idx = np.array([0, 1, 2], dtype=np.uint16)
    blob = encode_glb_bytes(
        nodes=[GlbNodeMesh("tri", pos, nrm, uv, idx, 0)],
        materials=[GlbMaterial("mat0", (0.5, 0.5, 0.5, 1.0))],
        asset_extras={"coord_frame": COORD_FRAME},
    )
    summary = read_glb_summary(blob)
    assert summary["vertex_count"] == 3
    assert summary["triangle_count"] == 1
    assert summary["bbox_min"] == [0.0, 0.0, -1.0]
    assert summary["bbox_max"] == [1.0, 0.0, 0.0]
    assert summary["asset"]["extras"]["coord_frame"] == COORD_FRAME


def test_spz_v3_and_3dgs_ply_sh3_roundtrip(tmp_path: Path):
    rng = np.random.default_rng(42)
    n = 64
    pos = rng.uniform(-15.0, 15.0, size=(n, 3)).astype(np.float32)
    scl = rng.uniform(-6.0, -1.5, size=(n, 3)).astype(np.float32)
    q = rng.normal(size=(n, 4)).astype(np.float32)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    alp = rng.uniform(0.2, 0.95, size=(n,)).astype(np.float32)
    rgb = rng.uniform(0.1, 0.9, size=(n, 3)).astype(np.float32)
    sh_rest = rng.uniform(-0.3, 0.3, size=(n, 15, 3)).astype(np.float32)

    blob = encode_spz_v3_bytes(pos, scl, q, alp, rgb, sh_rest=sh_rest, antialiased=True)
    dec = load_spz_bytes(blob)
    assert dec.version == 3
    assert dec.num_points == n
    assert dec.sh_degree == 3
    assert dec.antialiased is True
    assert dec.sh_rest is not None and dec.sh_rest.shape == (n, 15, 3)
    assert np.max(np.abs(dec.positions - pos)) < 0.002
    assert np.max(np.abs(dec.rgb - rgb)) < 0.03
    assert np.max(np.abs(dec.alphas - alp)) < 0.01
    # Verify quantized rotations, scales, and higher-order SH values round-trip accurately
    q_dot = np.abs(np.sum(dec.rotations_xyzw * q, axis=1))
    assert float(np.min(q_dot)) > 0.999
    assert float(np.max(np.abs(dec.scales_log - scl))) < 0.08
    assert float(np.max(np.abs(dec.sh_rest - sh_rest))) < 0.08

    # Round-trip through 3DGS binary PLY (checks f_rest channel-major <-> interleaved transpose!)
    ply_path = tmp_path / "model.ply"
    write_3dgs_ply(ply_path, dec)
    reloaded = read_3dgs_ply(ply_path)
    assert reloaded.num_points == n
    assert reloaded.sh_degree == 3
    assert reloaded.sh_rest is not None
    assert np.allclose(reloaded.positions, dec.positions, atol=1e-5)
    assert np.allclose(reloaded.sh_rest, dec.sh_rest, atol=1e-5)

    # Headless CPU preview rendering
    spz_path = tmp_path / "model.spz"
    spz_path.write_bytes(blob)
    audit = render_spz_previews(spz_path, tmp_path / "previews", width=160, height=90)
    assert len(audit["previews"]) == 4
    assert (tmp_path / "previews" / "preview_sheet.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_pointcloud_ply_roundtrip(tmp_path: Path):
    pos = np.array([[1.0, 2.0, -3.0], [-4.5, 0.25, 8.0]], dtype=np.float32)
    rgb = np.array([[255, 128, 0], [10, 20, 30]], dtype=np.uint8)
    cls = np.array([2, 6], dtype=np.uint8)
    p = tmp_path / "lidar.ply"
    write_pointcloud_ply(p, pos, rgb, classification=cls)
    out = read_pointcloud_ply(p)
    assert np.allclose(out["positions"], pos)
    assert np.array_equal(out["rgb_u8"], rgb)
    assert np.array_equal(out["classification"], cls)


def test_align_points_to_lidar_enu_synthetic_sim3():
    rng = np.random.default_rng(99)
    # Build synthetic 50m street canyon in `enu_yup_rhs`: X in [-7, +7], Z in [-20, +20], ground Y = 0
    gx = rng.uniform(-7.0, 7.0, 3000)
    gz = rng.uniform(-22.0, 22.0, 3000)
    gy = rng.normal(0.0, 0.015, 3000)
    lidar_g = np.column_stack([gx, gy, gz])

    # Two opposing facades at X = -7 and X = +7, plus a cross-wall at Z = +20 (~20 pts/m2)
    w1 = np.column_stack([np.full(8000, -7.0), rng.uniform(1.0, 14.0, 8000), rng.uniform(-20.0, 20.0, 8000)])
    w2 = np.column_stack([np.full(8000, 7.0), rng.uniform(1.0, 14.0, 8000), rng.uniform(-20.0, 20.0, 8000)])
    w3 = np.column_stack([rng.uniform(-7.0, 7.0, 3500), rng.uniform(1.0, 14.0, 3500), np.full(3500, 20.0)])
    lidar_f = np.vstack([w1, w2, w3])

    # Ground-truth SfM subset & walking trajectory along X=0 from Z=-18 to Z=+14 at Y=1.55m
    sg = np.column_stack([rng.uniform(-6.0, 6.0, 500), rng.normal(0.0, 0.02, 500), rng.uniform(-18.0, 18.0, 500)])
    sf1 = np.column_stack([np.full(400, -7.0), rng.uniform(1.5, 11.0, 400), rng.uniform(-18.0, 18.0, 400)])
    sf2 = np.column_stack([np.full(400, 7.0), rng.uniform(1.5, 11.0, 400), rng.uniform(-18.0, 18.0, 400)])
    sf3 = np.column_stack([rng.uniform(-6.5, 6.5, 250), rng.uniform(1.5, 11.0, 250), np.full(250, 20.0)])
    true_enu = np.vstack([sg, sf1, sf2, sf3])
    cams_enu = np.column_stack([np.zeros(30), np.full(30, 1.55), np.linspace(-18.0, 14.0, 30)])

    # Scramble into unscaled tilted COLMAP raw space
    true_scale_raw_to_enu = 2.4
    ay, ax, az = map(math.radians, (37.0, 12.0, -9.0))
    Ry = np.array([[math.cos(ay), 0, math.sin(ay)], [0, 1, 0], [-math.sin(ay), 0, math.cos(ay)]])
    Rx = np.array([[1, 0, 0], [0, math.cos(ax), -math.sin(ax)], [0, math.sin(ax), math.cos(ax)]])
    Rz = np.array([[math.cos(az), -math.sin(az), 0], [math.sin(az), math.cos(az), 0], [0, 0, 1]])
    R_raw_to_enu = Ry @ Rx @ Rz
    t_raw_to_enu = np.array([3.2, -1.8, 4.5])

    scan_raw = ((true_enu - t_raw_to_enu) @ R_raw_to_enu) / true_scale_raw_to_enu
    cams_raw = ((cams_enu - t_raw_to_enu) @ R_raw_to_enu) / true_scale_raw_to_enu

    # In raw space, world +Y (0,1,0) maps to R_raw_to_enu.T @ [0,1,0]
    w2c_fake = [np.hstack([np.vstack([[1, 0, 0], -(R_raw_to_enu.T @ np.array([0, 1, 0])), [0, 0, 1]]), np.zeros((3, 1))]) for _ in range(5)]
    up_prior = extract_camera_up_prior(w2c_fake)
    assert up_prior is not None

    walk_path_xz = np.array([[0.3, -18.5], [-0.2, 14.2]])
    res = align_points_to_lidar_enu(
        scan_raw,
        cams_raw,
        lidar_g,
        lidar_f,
        camera_up_prior=up_prior,
        walk_path_xz_enu=walk_path_xz,
    )
    T = np.asarray(res["matrix_enu_4x4"], dtype=np.float64).reshape(4, 4)
    recovered = (scan_raw @ T[:3, :3].T) + T[:3, 3]
    true_err = float(np.sqrt(np.mean(np.sum((recovered - true_enu) ** 2, axis=1))))
    assert true_err < 0.20, f"Sim(3) recovery error too high: {true_err:.3f} m"
    assert abs(res["scale_to_meters"] - true_scale_raw_to_enu) / true_scale_raw_to_enu < 0.03
    assert res["lidar_ground_rmse_m"] < 0.15
    assert res["lidar_facade_rmse_m"] < 0.15

    direct = evaluate_lidar_geometry(recovered, lidar_g, lidar_f)
    assert direct["lidar_ground_rmse_m"] < 0.15
    assert direct["lidar_facade_rmse_m"] < 0.15


def test_masked_psnr_ssim():
    rng = np.random.default_rng(7)
    gt = rng.uniform(0.1, 0.9, size=(64, 64, 3)).astype(np.float32)
    mask = np.ones((64, 64), dtype=bool)
    mask[:16, :] = False  # masked sky region

    # Corrupt ONLY sky region -> masked PSNR/SSIM must stay perfect!
    pred = gt.copy()
    pred[:16, :] = 0.0
    assert compute_masked_psnr(pred, gt, mask=mask) == 100.0
    assert compute_masked_ssim(pred, gt, mask=mask) > 0.999
    assert compute_masked_psnr(pred, gt, mask=None) < 25.0

    # Mild noise in valid region
    pred_noisy = np.clip(gt + 0.02, 0.0, 1.0)
    psnr = compute_masked_psnr(pred_noisy, gt, mask=mask)
    ssim = compute_masked_ssim(pred_noisy, gt, mask=mask)
    assert 30.0 < psnr < 40.0
    assert 0.95 < ssim < 1.0


def test_b5_unified_geometry_eval_scale_negative_and_lod2_separation(tmp_path: Path):
    """B5: Negative scale tests on 0.5x/1.8x mis-scaled clouds, strict LiDAR vs LoD2 separation, and p90/fitness reporting."""
    rng = np.random.default_rng(31)
    lg = np.column_stack([rng.uniform(-12, 12, 400), np.zeros(400), rng.uniform(-12, 12, 400)])
    lb = np.column_stack([np.full(400, 6.0), rng.uniform(2.0, 12.0, 400), rng.uniform(-12, 12, 400)])
    lod2_clean = lb + np.array([0.05, 0.0, 0.0])
    lod2_shifted = lod2_clean + np.array([3.0, 0.0, 0.0])

    # Write lidar_50m.ply + lod2_walls_enu.npy and verify load_square_geometry_targets separates them cleanly
    all_l = np.vstack([lg, lb]).astype(np.float32)
    cls_l = np.array([2] * len(lg) + [6] * len(lb), dtype=np.uint8)
    write_pointcloud_ply(tmp_path / "lidar_50m.ply", all_l, np.full((len(all_l), 3), 128, dtype=np.uint8), classification=cls_l)
    np.save(tmp_path / "lod2_walls_enu.npy", lod2_clean.astype(np.float32))
    targets = load_square_geometry_targets(tmp_path)
    assert len(targets["lidar_ground_enu"]) == len(lg)
    assert len(targets["lidar_building_enu"]) == len(lb)
    assert len(targets["lod2_facade_enu"]) == len(lod2_clean)
    pure_g, pure_b = load_square_lidar_targets(tmp_path)
    assert len(pure_g) == len(lg) and len(pure_b) == len(lb)

    anchor = np.median(np.vstack([lg, lb]), axis=0)
    cloud_1x = np.vstack([lg, lb]) + rng.normal(0.0, 0.02, size=(len(lg) + len(lb), 3))
    cloud_half = anchor + 0.5 * (cloud_1x - anchor)
    cloud_big = anchor + 1.8 * (cloud_1x - anchor)

    ev_1x = evaluate_lidar_geometry(cloud_1x, lg, lb, lod2_facade_enu=lod2_clean)
    ev_shifted_lod2 = evaluate_lidar_geometry(cloud_1x, lg, lb, lod2_facade_enu=lod2_shifted)
    ev_half = evaluate_lidar_geometry(cloud_half, lg, lb, lod2_facade_enu=lod2_clean)
    ev_big = evaluate_lidar_geometry(cloud_big, lg, lb, lod2_facade_enu=lod2_clean)

    # Pure LiDAR building scores MUST be bit-for-bit immune to LoD2 wall perturbations
    assert ev_1x["lidar_building_rmse_m"] == ev_shifted_lod2["lidar_building_rmse_m"]
    assert ev_1x["lidar_building_p90_m"] == ev_shifted_lod2["lidar_building_p90_m"]
    assert ev_1x["lidar_building_fitness"] == ev_shifted_lod2["lidar_building_fitness"]
    assert ev_1x["lod2_facade_rmse_m"] < 0.15 and ev_shifted_lod2["lod2_facade_p90_m"] > 2.5
    # Zero inliers MUST return null (None) for truncated RMSE instead of switching definitions or emitting 99.0 (B5)
    assert ev_shifted_lod2["lod2_facade_fitness"] == 0.0
    assert ev_shifted_lod2["lod2_facade_rmse_m"] is None

    # Empty ground/facade slice MUST return None (not fabricated 99.0)
    ev_no_facade = evaluate_lidar_geometry(lg, lg, lb, lod2_facade_enu=lod2_clean)
    assert ev_no_facade["evaluated_facade_pts"] == 0
    assert ev_no_facade["lidar_building_rmse_m"] is None and ev_no_facade["lidar_building_p90_m"] is None

    # Non-circular scale ratio MUST catch 0.5x and 1.8x mis-scaling
    assert 0.95 <= ev_1x["estimated_scale_ratio"] <= 1.05
    assert 0.45 <= ev_half["estimated_scale_ratio"] <= 0.55
    assert 1.70 <= ev_big["estimated_scale_ratio"] <= 1.90
    assert 0.45 <= estimate_cloud_scale_ratio(cloud_half, np.vstack([lg, lb]), anchor_enu=anchor) <= 0.55

    # Builder alignment separation: passing LoD2 via extra_facade_icp_enu preserves pure LiDAR building scores separately
    cams = np.column_stack([np.zeros(10), np.full(10, 1.55), np.linspace(-8.0, 8.0, 10)])
    lod2_sep = lb + np.array([0.25, 0.0, 0.0])
    al = align_points_to_lidar_enu(
        cloud_1x,
        cams,
        lg,
        lb,
        camera_up_prior=np.array([0.0, 1.0, 0.0]),
        extra_facade_icp_enu=lod2_sep,
        scale_bounds=(0.95, 1.05),
    )
    assert al["lidar_used_for_alignment"] is True and al["lod2_used_for_alignment_icp"] is True
    assert al["lidar_building_rmse_m"] is not None and al["lod2_facade_rmse_m"] is not None
    assert al["lidar_building_rmse_m"] != al["lod2_facade_rmse_m"]


def test_b7_cache_invalidation_on_config_and_video_change(tmp_path: Path, monkeypatch):
    """B7: Content-sensitive cache reuse vs invalidation for ortho metadata and video extraction fingerprints."""
    # 1. Orthophoto cache reuses only when bbox_lks94 & size_px match saved metadata
    ortho_png = tmp_path / "ortho_2024.png"
    ortho_png.write_bytes(encode_png_rgb(np.zeros((8, 8, 3), dtype=np.uint8)))
    bbox1 = [582475.0, 6061755.0, 582525.0, 6061805.0]
    (tmp_path / "ortho_2024.meta.json").write_text(
        json.dumps({"source": "ORTO_2024_LKS", "bbox_lks94": bbox1, "size_px": 1000}), encoding="utf-8"
    )
    _, info_hit = fetch_or_load_ortho(ortho_png, bbox1, "http://invalid.local", "http://invalid2.local", size_px=1000)
    assert info_hit["cached"] is True

    # Changed bbox MUST invalidate cache and attempt re-fetch (which fails on invalid test URL instead of reusing stale PNG)
    bbox2 = [582480.0, 6061755.0, 582530.0, 6061805.0]
    with pytest.raises(RuntimeError, match="Failed to fetch orthophoto"):
        fetch_or_load_ortho(ortho_png, bbox2, "http://127.0.0.1:1/nope", "http://127.0.0.1:1/nope2", size_px=1000)

    # 2. Video extraction cache reuses when video stat + settings match, invalidates when video changes
    vid = tmp_path / "walk.mp4"
    vid.write_bytes(b"fake-mp4-v1")
    out_dir = tmp_path / "sq"
    (out_dir / "images").mkdir(parents=True)
    frames = [f"frame_{i:04d}.jpg" for i in range(12)]
    for fn in frames:
        (out_dir / "images" / fn).write_bytes(b"\xff\xd8\xff\xd9")
    st = vid.stat()
    (out_dir / "train_eval_split.json").write_text(
        json.dumps(
            {
                "eval_every": 4,
                "eval_offset": 0,
                "total_frames": 12,
                "train_frames": [f for i, f in enumerate(frames) if i % 4 != 0],
                "eval_frames": [f for i, f in enumerate(frames) if i % 4 == 0],
                "extract_config": {
                    "video_name": vid.name,
                    "video_size": int(st.st_size),
                    "video_mtime_ns": int(st.st_mtime_ns),
                    "window_sec": [10.0, 20.0],
                    "sample_fps": 6.0,
                    "target_frames": 12,
                    "long_edge_px": 1600,
                    "eval_every": 4,
                    "eval_offset": 0,
                },
            }
        ),
        encoding="utf-8",
    )
    res_hit = extract_frames_and_clip(vid, [10.0, 20.0], out_dir, target_frames=12, eval_every=4, eval_offset=0)
    assert res_hit["cached"] is True

    # Mutate video file bytes -> MUST invalidate cache and invoke ffmpeg!
    vid.write_bytes(b"fake-mp4-v2-different-size")
    ffmpeg_called = {"n": 0}

    def fake_run(cmd, **kwargs):
        ffmpeg_called["n"] += 1
        raise RuntimeError("ffmpeg_invoked_as_expected")

    monkeypatch.setattr("lab.build_square.subprocess.run", fake_run)
    with pytest.raises(RuntimeError, match="ffmpeg_invoked_as_expected"):
        extract_frames_and_clip(vid, [10.0, 20.0], out_dir, target_frames=12, eval_every=4, eval_offset=0)
    assert ffmpeg_called["n"] == 1

    # 3. Verify COLMAP fingerprint includes images + origin + bbox and --skip-colmap purges stale artifacts on mismatch
    orig1 = ENUOrigin(e=582500.0, n=6061780.0, z_las07=103.0)
    orig2 = ENUOrigin(e=582510.0, n=6061780.0, z_las07=103.0)
    (out_dir / ".colmap_raw").mkdir(parents=True, exist_ok=True)
    (out_dir / "sparse" / "0").mkdir(parents=True, exist_ok=True)
    (out_dir / "cameras.json").write_text("{}", encoding="utf-8")
    (out_dir / "alignment.json").write_text("{}", encoding="utf-8")
    (out_dir / "square_50m_colmap.zip").write_bytes(b"PK")
    fp1 = _compute_colmap_cache_fingerprint(out_dir / "images", orig1, bbox1)
    (out_dir / ".colmap_raw" / "frames_fingerprint.json").write_text(json.dumps(fp1), encoding="utf-8")
    # Matching images + origin + bbox keeps sparse artifacts intact
    assert _reconcile_skip_colmap_artifacts(out_dir, orig1, bbox1) is True
    assert (out_dir / "sparse" / "0").is_dir() and (out_dir / "square_50m_colmap.zip").is_file()
    # Changed origin invalidates and purges stale sparse/cameras/alignment/zip
    assert _reconcile_skip_colmap_artifacts(out_dir, orig2, bbox1) is False
    assert not (out_dir / "sparse").exists()
    assert not (out_dir / "cameras.json").exists()
    assert not (out_dir / "alignment.json").exists()
    assert not (out_dir / "square_50m_colmap.zip").exists()


def test_build_square_helpers_triangulation_terrain_holes_and_frame_bins():
    """Unit tests for build_square.py face triangulation, terrain hole filling, and temporal frame selection."""
    # 1. Convex quad, concave L-shape, and square with interior hole
    coords = np.array(
        [
            [0.0, 0.0, 0.0],
            [4.0, 0.0, 0.0],
            [4.0, 0.0, -4.0],
            [0.0, 0.0, -4.0],
            # Concave L-shape vertices (indices 4..9)
            [0.0, 2.0, 0.0],
            [4.0, 2.0, 0.0],
            [4.0, 2.0, -1.0],
            [1.0, 2.0, -1.0],
            [1.0, 2.0, -4.0],
            [0.0, 2.0, -4.0],
            # Interior hole (indices 10..13) inside [0..4] x [0..-4]
            [1.0, 0.0, -1.0],
            [1.0, 0.0, -3.0],
            [3.0, 0.0, -3.0],
            [3.0, 0.0, -1.0],
        ],
        dtype=np.float64,
    )
    quad_tris, q_nrm = triangulate_cityjson_face([[0, 1, 2, 3]], coords)
    assert len(quad_tris) == 2 and q_nrm[1] > 0.99

    l_tris, l_nrm = triangulate_cityjson_face([[4, 5, 6, 7, 8, 9]], coords)
    assert len(l_tris) >= 4 and l_nrm[1] > 0.99
    l_area = sum(0.5 * float(np.linalg.norm(np.cross(coords[b] - coords[a], coords[c] - coords[a]))) for a, b, c in l_tris)
    assert math.isclose(l_area, 7.0, abs_tol=1e-4)

    hole_tris, h_nrm = triangulate_cityjson_face([[0, 1, 2, 3], [10, 11, 12, 13]], coords)
    assert len(hole_tris) >= 6 and h_nrm[1] > 0.99
    h_area = sum(0.5 * float(np.linalg.norm(np.cross(coords[b] - coords[a], coords[c] - coords[a]))) for a, b, c in hole_tris)
    assert math.isclose(h_area, 12.0, abs_tol=1e-4)

    # 2. Terrain hole filling pins valid cells and interpolates missing interior smoothly
    raw = np.full((7, 7), 103.5, dtype=np.float64)
    raw[2:5, 2:5] = 0.0
    valid = np.ones((7, 7), dtype=bool)
    valid[2:5, 2:5] = False
    filled = _fill_terrain_holes(raw, valid, smooth_iters=16)
    assert np.allclose(filled[valid], 103.5)
    assert np.allclose(filled[~valid], 103.5, atol=1e-3)
    with pytest.raises(ValueError, match="zero valid"):
        _fill_terrain_holes(raw, np.zeros_like(valid))

    # 3. Sharpest-per-bin frame selection
    scores = [10.0, 95.0, 20.0, 30.0, 12.0, 88.0, 40.0, 77.0, 5.0]
    picked = select_sharpest_frames_by_bin(scores, target_frames=3)
    assert picked == [1, 5, 7]
    assert select_sharpest_frames_by_bin([], target_frames=3) == []


def test_serve_lab_api_and_path_confinement(tmp_path: Path):
    viewer_dir = tmp_path / "viewer"
    (viewer_dir / "vendor" / "three").mkdir(parents=True)
    (viewer_dir / "index.html").write_text("<h1>50m Lab</h1>", encoding="utf-8")
    (viewer_dir / "vendor" / "three" / "three.js").write_text("export const V = 1;", encoding="utf-8")

    square_dir = tmp_path / "square_50m"
    square_dir.mkdir()
    (square_dir / "square_manifest.json").write_text(json.dumps({"square_id": "vilnius_vilniaus_g_50m", "coord_frame": COORD_FRAME}), encoding="utf-8")
    (square_dir / "ortho_2024.png").write_bytes(encode_png_rgb(np.zeros((4, 4, 3), dtype=np.uint8)))

    exp_dir = tmp_path / "experiments"
    (exp_dir / "exp0_test").mkdir(parents=True)
    (exp_dir / "exp0_test" / "model.ply").write_bytes(b"ply\nend_header\n")
    (exp_dir / "exp0_test" / "metrics.json").write_text(
        json.dumps({"id": "exp0_test", "title": "Test Exp", "heldout_psnr_db": 25.1}),
        encoding="utf-8",
    )

    secret_file = tmp_path / "secret.txt"
    secret_file.write_text("TOP_SECRET", encoding="utf-8")
    (square_dir / "escape_link.txt").symlink_to(secret_file)

    assert resolve_confined_file(square_dir, "../secret.txt") is None
    assert resolve_confined_file(square_dir, "escape_link.txt") is None
    assert resolve_confined_file(square_dir, "ortho_2024.png") == (square_dir / "ortho_2024.png").resolve()

    exps = discover_experiments(exp_dir)
    assert len(exps) == 1
    assert exps[0]["splat_url"] == "/experiments/exp0_test/model.ply"
    assert exps[0]["metrics"]["heldout_psnr_db"] == 25.1

    handler = make_lab_handler(viewer_dir=viewer_dir, square_dir=square_dir, experiments_dir=exp_dir)
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{port}"
        with urllib.request.urlopen(f"{base}/") as r:
            assert r.status == 200 and b"50m Lab" in r.read()
        with urllib.request.urlopen(f"{base}/vendor/three/three.js") as r:
            assert r.status == 200 and "javascript" in r.headers["Content-Type"]
        with urllib.request.urlopen(f"{base}/api/square") as r:
            assert json.loads(r.read())["coord_frame"] == COORD_FRAME
        with urllib.request.urlopen(f"{base}/square/ortho_2024.png") as r:
            assert r.status == 200 and r.headers["Content-Type"] == "image/png"
        with urllib.request.urlopen(f"{base}/api/experiments") as r:
            data = json.loads(r.read())
            assert len(data["experiments"]) == 1
        with urllib.request.urlopen(f"{base}/experiments/exp0_test/model.ply") as r:
            assert r.status == 200 and r.read().startswith(b"ply\n")

        # Symlink & traversal escapes MUST return 404/400
        for bad in ("/square/escape_link.txt", "/square/%2e%2e/secret.txt", "/vendor/%2e%2e/secret.txt"):
            with pytest.raises(urllib.error.HTTPError) as exc:
                urllib.request.urlopen(f"{base}{bad}")
            assert exc.value.code in (400, 404)
    finally:
        server.shutdown()
        server.server_close()
