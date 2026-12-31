"""Comprehensive offline + CPU PyTorch/OpenCV tests for the 50m Experiment Engine (`Exp 0 -> Exp 6`).

Covers:
1. All harvested peer-reviewed v1.6 primitives (`B1`–`B5` regressions):
   - B1: Block-extrema sky mask sparing 1-2 px winter branches/wires at 2048 px across every phase offset.
   - B2: Geometric SfM sky veto protecting pale smooth facades touching row 0 while preserving true sky.
   - B3: CPU PyTorch `compute_v16_loss_torch` exact parity, zero masked-pixel gradient, empty-mask finite grads,
         and OpenCV `cv2.remap` parity with SciPy reference in `undistort_frame_and_masks`.
   - B4: `SIMPLE_RADIAL` COLMAP +0.5 pixel centers, barrel/pincushion recovery, `sky_enabled=False`, fail-closed guard.
   - B5: Exact zero masked-source bilinear contribution on (1/32, 5/32) & (1/32, 1/32) counterexamples.
   - Tuned `resolve_densification_config` presets & bounds.
2. `experiments/train_50m.py` `Exp 0..Exp 6` preset ladder, CLI overrides, COLMAP bin/txt roundtrip,
   SfM U Ortho-RGB LiDAR merger, sparse LiDAR depth projection, full SH0/SH3 PLY writer/reader,
   LiDAR Ground/Facade RMSE evaluation, and CPU PyTorch Exp 0/3/5/6 losses & modules.
3. `experiments/colab_50m_lab.ipynb` nbformat 4 schema, empty outputs, AST static undefined-name scope check,
   thin line budget, and zero personal email / Drive ID leakage.
4. `experiments/run_local_brush.py` preset resolution, capability-aware CLI assembly, COLMAP staging,
   log parsing, and standardized `metrics.json` scorecard schema (`#89`, `#90`, `#91`).
"""
from __future__ import annotations

import ast
import builtins
import json
import re
import struct
from pathlib import Path

import numpy as np
import pytest

from experiments.run_local_brush import (
    LOCAL_BRUSH_PRESETS,
    _evaluate_saved_eval_renders,
    build_brush_cli_args,
    parse_brush_eval_logs,
    resolve_local_brush_preset,
    stage_brush_dataset,
    validate_brush_split,
)
from experiments.train_50m import (
    ALL_PRESETS,
    COORD_FRAME,
    EXP_PRESETS,
    PRESET_ORDER,
    STANDALONE_PRESETS,
    build_camera_pose_opt_torch,
    build_fallback_bilagrid_torch,
    build_gsplat_raster_kwargs,
    build_metrics_scorecard,
    compute_bilagrid_identity_loss_torch,
    compute_color_corrected_psnr,
    compute_exp0_l1_mse_loss_torch,
    compute_masked_depth_loss_torch,
    compute_scale_flattening_loss_torch,
    evaluate_cloud_against_lidar,
    init_gsplat_strategy,
    load_colmap_sparse,
    load_glb_triangles_enu,
    load_lidar_ply,
    load_train_eval_split,
    main as train_50m_main,
    merge_sfm_and_lidar_init,
    prepare_camera_undistort_info,
    project_lidar_depth_map,
    read_ply_vertices,
    resolve_experiment_config,
    save_3dgs_ply_sh,
    score_post_decode_spz,
    train_gsplat_experiment,
    write_colmap_points3d_txt,
    write_metrics_json,
)
from experiments.v16_primitives import (
    build_gaussian_ssim_kernels_torch,
    compute_opencv_undistort_maps,
    compute_simple_radial_undistort_maps,
    compute_v16_loss_components_np,
    compute_v16_loss_torch,
    estimate_sky_mask,
    resolve_densification_config,
    undistort_frame_and_masks,
    veto_sky_mask_with_sfm_points,
)

ROOT = Path(__file__).resolve().parent.parent
COLAB_50M_NOTEBOOK = ROOT / "experiments" / "colab_50m_lab.ipynb"


def _make_synthetic_street_scene(h: int = 180, w: int = 240, *, overcast: bool = True) -> np.ndarray:
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:65, :, :] = (212, 218, 226) if overcast else (108, 156, 228)
    img[65:125, :, :] = (162, 138, 118)
    for y in range(72, 120, 12):
        for x in range(10, w - 10, 16):
            img[y : y + 6, x : x + 8, :] = (45, 50, 62)
    img[75:110, 170:220, :] = (228, 230, 234)
    img[125:, :, :] = (95, 98, 104)
    img[140:175, 40:140, :] = (225, 228, 232)
    img[22:65, 118:122, :] = (38, 34, 30)
    return img


# ---------------------------------------------------------------------------
# 1. Harvested v1.6 Primitives (B1–B5 Regressions)
# ---------------------------------------------------------------------------


def test_b1_estimate_sky_mask_top_connected_and_2048px_all_phase_offsets() -> None:
    """B1: Block-extrema pooling spares 1-2 px winter branches & wires at 2048 px across every phase offset."""
    for overcast in (True, False):
        img = _make_synthetic_street_scene(180, 240, overcast=overcast)
        dyn_keep = np.full((180, 240), 255, dtype=np.uint8)
        dyn_keep[0:50, 20:55] = 0
        sky_u8, info = estimate_sky_mask(img, dyn_keep_u8=dyn_keep, max_sky_y_frac=0.65, erode_px=5, max_work_dim=512)
        assert sky_u8.shape == (180, 240) and sky_u8.dtype == np.uint8
        assert info["top_border_connected"] is True
        assert sky_u8[5, 2] == 255 and sky_u8[5, 237] == 255
        assert np.all(sky_u8[dyn_keep == 0] == 0)
        assert np.all(sky_u8[20:65, 115:125] == 0)
        assert np.all(sky_u8[65:, :] == 0)

    h, w = 1152, 2048
    img = np.full((h, w, 3), (120, 112, 104), dtype=np.uint8)
    img[:520, :, :] = (214, 220, 228)
    v_lines_1px = [400, 501, 602, 703]
    v_lines_2px = [(900, 902), (1001, 1003), (1102, 1104), (1203, 1205)]
    for col in v_lines_1px:
        img[80:520, col, :] = (32, 30, 28)
    for c0, c1 in v_lines_2px:
        img[80:520, c0:c1, :] = (32, 30, 28)
    h_lines_1px = [120, 181, 242, 303]
    h_lines_2px = [(360, 362), (401, 403), (442, 444), (483, 485)]
    for row in h_lines_1px:
        img[row, 100:1900, :] = (30, 28, 28)
    for r0, r1 in h_lines_2px:
        img[r0:r1, 100:1900, :] = (30, 28, 28)

    sky_u8, info = estimate_sky_mask(img, max_sky_y_frac=0.65, erode_px=5, max_work_dim=512)
    assert info["downsample_factor"] == 4 and info["top_border_connected"] is True
    assert sky_u8[30, 200] == 255 and sky_u8[30, 1700] == 255
    for col in v_lines_1px:
        assert np.all(sky_u8[80:520, col] == 0)
    for c0, c1 in v_lines_2px:
        assert np.all(sky_u8[80:520, c0:c1] == 0)
    for row in h_lines_1px:
        assert np.all(sky_u8[row, 100:1900] == 0)
    for r0, r1 in h_lines_2px:
        assert np.all(sky_u8[r0:r1, 100:1900] == 0)


def test_b2_sfm_geometric_sky_veto_protects_pale_facade() -> None:
    """B2: Pale plaster facade touching row 0 with enclosed window keypoints is vetoed; adjacent true sky stays."""
    h, w = 240, 320
    img = np.full((h, w, 3), (110, 106, 100), dtype=np.uint8)
    img[:160, :135, :] = (228, 230, 234)
    img[40:75, 25:55, :] = (40, 44, 52)
    img[40:75, 78:108, :] = (40, 44, 52)
    img[:160, 135:148, :] = (58, 52, 46)
    img[:110, 148:, :] = (212, 218, 226)

    raw_sky, _ = estimate_sky_mask(img, max_sky_y_frac=0.65, erode_px=5, max_work_dim=512)
    assert raw_sky[12, 60] == 255 and raw_sky[20, 240] == 255

    sfm_obs_xy = np.array(
        [
            [26.5, 41.5],
            [53.5, 73.5],
            [80.5, 42.5],
            [180.5, 111.5],
            [240.5, 112.5],
            [220.5, 25.5],  # Single stray outlier in genuine sky (< min_obs_to_veto=2)
        ],
        dtype=np.float64,
    )
    vetoed_sky, v_info = veto_sky_mask_with_sfm_points(raw_sky, sfm_obs_xy, min_obs_to_veto=2, obs_dilate_px=2)
    assert v_info["vetoed_components"] == 1 and v_info["kept_components"] == 1
    assert np.all(vetoed_sky[:, :135] == 0)
    assert vetoed_sky[20, 240] == 255 and vetoed_sky[60, 280] == 255


def test_b4_simple_radial_plus_half_pixel_centers_and_fail_closed() -> None:
    """B4: Exact COLMAP +0.5 pixel centers, barrel/pincushion recovery, sky off switch, and fail-closed ValueError."""
    w, h = 160, 120
    fx, cx, cy = 140.0, 80.0, 60.0

    id_info = compute_simple_radial_undistort_maps(w, h, "SIMPLE_PINHOLE", [fx, cx, cy])
    assert id_info["undistortion_applied"] is False and id_info["valid_pixel_frac"] == 1.0

    k1_chk = -0.10
    chk_info = compute_simple_radial_undistort_maps(w, h, "SIMPLE_RADIAL", [fx, cx, cy, k1_chk])
    u0, v0 = (10.5 - cx) / fx, (20.5 - cy) / fx
    r2_0 = u0 * u0 + v0 * v0
    assert chk_info["map_x"][20, 10] == pytest.approx(fx * u0 * (1.0 + k1_chk * r2_0) + cx - 0.5, abs=1e-4)
    assert chk_info["map_y"][20, 10] == pytest.approx(fx * v0 * (1.0 + k1_chk * r2_0) + cy - 0.5, abs=1e-4)

    with pytest.raises(ValueError, match="CAMERA_MODEL='SIMPLE_PINHOLE'"):
        compute_simple_radial_undistort_maps(w, h, "SIMPLE_RADIAL", [fx, cx, cy, -0.60])
    with pytest.raises(ValueError, match="retained only.*CAMERA_MODEL='SIMPLE_PINHOLE'"):
        compute_simple_radial_undistort_maps(w, h, "SIMPLE_RADIAL", [60.0, cx, cy, 0.30])
    with pytest.raises(ValueError, match="Unsupported"):
        compute_simple_radial_undistort_maps(w, h, "OPENCV_FISHEYE", [fx, fx, cx, cy, 0.0, 0.0, 0.0, 0.0])

    # OPENCV radial + tangential undistortion numeric check (asymmetric p1 != p2 catches swapped tangential terms!)
    k1, k2, p1, p2 = -0.08, 0.02, 0.009, -0.004
    ocv_info = compute_opencv_undistort_maps(w, h, [fx, fx, cx, cy, k1, k2, p1, p2])
    assert ocv_info["undistortion_applied"] is True and ocv_info["pinhole_model"] == "PINHOLE"
    assert ocv_info["valid_pixel_frac"] > 0.90
    px_i, py_i = 15, 28  # asymmetric u != v so swapping p1 and p2 produces a large measurable error
    u1, v1 = (px_i + 0.5 - cx) / fx, (py_i + 0.5 - cy) / fx
    r2_1 = u1 * u1 + v1 * v1
    rad1 = 1.0 + k1 * r2_1 + k2 * r2_1 * r2_1
    exp_mx = fx * (u1 * rad1 + 2.0 * p1 * u1 * v1 + p2 * (r2_1 + 2.0 * u1 * u1)) + cx - 0.5
    exp_my = fx * (v1 * rad1 + p1 * (r2_1 + 2.0 * v1 * v1) + 2.0 * p2 * u1 * v1) + cy - 0.5
    swapped_mx = fx * (u1 * rad1 + 2.0 * p2 * u1 * v1 + p1 * (r2_1 + 2.0 * u1 * u1)) + cx - 0.5
    assert ocv_info["map_x"][py_i, px_i] == pytest.approx(exp_mx, abs=1e-4)
    assert ocv_info["map_y"][py_i, px_i] == pytest.approx(exp_my, abs=1e-4)
    assert abs(float(ocv_info["map_x"][py_i, px_i]) - swapped_mx) > 0.5
    with pytest.raises(ValueError, match="8 finite params"):
        compute_opencv_undistort_maps(w, h, [fx, fx, cx, cy])
    with pytest.raises(ValueError, match="radial distortion.*exceeds limit"):
        compute_opencv_undistort_maps(w, h, [fx, fx, cx, cy, 0.95, 0.4, 0.0, 0.0])
    with pytest.raises(ValueError, match="retained only"):
        compute_opencv_undistort_maps(w, h, [40.0, 40.0, cx, cy, 0.35, 0.15, 0.0, 0.0])


def test_b5_zero_masked_source_bleed_fractional_counterexamples() -> None:
    """B5: Exact zero masked-source bilinear contribution on (1/32, 5/32) and (1/32, 1/32) counterexamples."""
    try:
        import cv2 as cv2_mod
    except ImportError:
        cv2_mod = None

    h, w = 8, 8
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    dyn = np.full((h, w), 255, dtype=np.uint8)
    dyn[2, 2] = 0
    rgb[2, 2] = (128, 128, 128)
    sky = np.full((h, w), 255, dtype=np.uint8)
    sky[5, 5] = 0

    for dx, dy in ((1.0 / 32.0, 5.0 / 32.0), (1.0 / 32.0, 1.0 / 32.0)):
        gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        mx, my = gx.copy(), gy.copy()
        mx[1, 1], my[1, 1] = np.float32(1.0 + dx), np.float32(1.0 + dy)
        mx[4, 4], my[4, 4] = np.float32(4.0 + dx), np.float32(4.0 + dy)
        u_info = {
            "map_x": mx,
            "map_y": my,
            "valid_u8": np.full((h, w), 255, dtype=np.uint8),
            "undistortion_applied": True,
        }
        backends = [None, cv2_mod] if cv2_mod is not None else [None]
        for backend in backends:
            out = undistort_frame_and_masks(rgb, dyn, sky, u_info, sky_enabled=True, cv2_mod=backend)
            assert out["dyn_keep_u8"][1, 1] == 0
            assert out["recon_u8"][1, 1] == 0
            assert out["sky_u8"][1, 1] == 0
            assert out["sky_u8"][4, 4] == 0
            assert out["dyn_keep_u8"][4, 4] == 255 and out["recon_u8"][4, 4] == 255
            assert out["sky_u8"][0, 6] == 255


def test_b3_torch_loss_parity_zero_masked_grads_and_empty_masks() -> None:
    """B3: CPU PyTorch `compute_v16_loss_torch` exact parity, zero masked grads, and empty-mask finite grads."""
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F

    rng = np.random.default_rng(77)
    h, w = 64, 80
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    gt_np = np.clip(
        np.stack(
            [
                0.2 + 0.5 * (xx / w) + 0.1 * np.sin(xx * 0.35),
                0.25 + 0.4 * (yy / h) + 0.1 * np.cos(yy * 0.3),
                0.3 + 0.3 * ((xx + yy) / (w + h)),
            ],
            axis=-1,
        ),
        0.0,
        1.0,
    ).astype(np.float32)
    pred_np = np.clip(gt_np + rng.normal(0.0, 0.07, size=gt_np.shape).astype(np.float32), 0.0, 1.0)
    sky_np = np.zeros((h, w), dtype=np.float32)
    sky_np[:18, :] = 1.0
    dyn_excl = np.zeros((h, w), dtype=bool)
    dyn_excl[26:44, 30:54] = True
    recon_np = ((sky_np < 0.5) & (~dyn_excl)).astype(np.float32)
    alpha_np = np.where(sky_np > 0.5, 0.35, 0.92).astype(np.float32)

    kernels = build_gaussian_ssim_kernels_torch(torch.device("cpu"), kernel_size=11, sigma=1.5, torch_mod=torch)
    pred_t = torch.tensor(pred_np, dtype=torch.float32, requires_grad=True)
    alpha_t = torch.tensor(alpha_np, dtype=torch.float32, requires_grad=True)
    gt_t = torch.tensor(gt_np, dtype=torch.float32)
    recon_t = torch.tensor(recon_np, dtype=torch.float32)
    sky_t = torch.tensor(sky_np, dtype=torch.float32)

    total_t, l1_t, mse_t, ssim_loss_t, sky_loss_t = compute_v16_loss_torch(
        pred_t, alpha_t, gt_t, recon_t, sky_t, kernels, ssim_weight=0.2, sky_alpha_weight=0.05, torch_mod=torch, F_mod=F
    )
    ref = compute_v16_loss_components_np(pred_np, alpha_np, gt_np, recon_np, sky_np, ssim_weight=0.2, sky_alpha_weight=0.05)

    assert float(total_t.item()) == pytest.approx(ref["total_loss"], abs=1e-5)
    assert float(l1_t.item()) == pytest.approx(ref["l1_loss"], abs=1e-5)
    assert float(ssim_loss_t.item()) == pytest.approx(ref["ssim_loss"], abs=1e-5)
    assert float(sky_loss_t.item()) == pytest.approx(ref["sky_alpha_mean"], abs=1e-5)
    assert float(mse_t.item()) > 0.0

    total_t.backward()
    assert pred_t.grad is not None and alpha_t.grad is not None
    assert float(pred_t.grad[recon_t < 0.5].abs().max().item()) == 0.0
    assert float(alpha_t.grad[sky_t < 0.5].abs().max().item()) == 0.0

    # Empty masks stay finite with zero grad
    p_e = torch.tensor(pred_np, dtype=torch.float32, requires_grad=True)
    a_e = torch.tensor(alpha_np, dtype=torch.float32, requires_grad=True)
    tot_e, _, _, _, _ = compute_v16_loss_torch(
        p_e, a_e, gt_t, torch.zeros_like(recon_t), torch.zeros_like(sky_t), kernels, torch_mod=torch, F_mod=F
    )
    assert torch.isfinite(tot_e).all()
    tot_e.backward()
    assert float(p_e.grad.abs().max().item()) == 0.0 and float(a_e.grad.abs().max().item()) == 0.0


def test_b3_cv2_undistort_parity_with_scipy() -> None:
    """B3: OpenCV cv2.remap parity with SciPy reference + sky_enabled=False off switch."""
    cv2 = pytest.importorskip("cv2")
    w, h = 160, 120
    img = _make_synthetic_street_scene(h, w, overcast=True)
    dyn = np.full((h, w), 255, dtype=np.uint8)
    dyn[50:90, 60:100] = 0
    sky = np.zeros((h, w), dtype=np.uint8)
    sky[:45, :] = 255

    for k1 in (-0.11, 0.13):
        u_info = compute_simple_radial_undistort_maps(w, h, "SIMPLE_RADIAL", [140.0, 80.0, 60.0, k1])
        out_cv2 = undistort_frame_and_masks(img, dyn, sky, u_info, sky_enabled=True, cv2_mod=cv2)
        out_np = undistort_frame_and_masks(img, dyn, sky, u_info, sky_enabled=True, cv2_mod=None)
        valid_b = out_cv2["valid_undist_u8"] > 127
        diff = np.abs(out_cv2["rgb_u8"].astype(np.int16) - out_np["rgb_u8"].astype(np.int16))
        assert float(diff[valid_b].mean()) < 1.5
        assert float((out_cv2["dyn_keep_u8"] == out_np["dyn_keep_u8"]).mean()) > 0.99
        assert float((out_cv2["sky_u8"] == out_np["sky_u8"]).mean()) > 0.99

        out_off = undistort_frame_and_masks(img, dyn, sky, u_info, sky_enabled=False, cv2_mod=cv2)
        assert np.all(out_off["sky_u8"] == 0)
        assert np.array_equal(out_off["recon_u8"], out_off["dyn_keep_u8"])


def test_resolve_densification_config_bounds() -> None:
    hq = resolve_densification_config(20000, scene_scale=40.0, preset_name="l4_hq", use_absgrad=True)
    assert hq["absgrad"] is True and hq["grow_grad2d"] == pytest.approx(0.0004)
    assert hq["grow_scale3d"] == pytest.approx(0.0025) and hq["reset_every"] == 3000
    with pytest.raises(ValueError, match="iterations"):
        resolve_densification_config(50, scene_scale=10.0)


# ---------------------------------------------------------------------------
# 2. `train_50m.py` Exp 0 -> Exp 6 Presets, I/O, LiDAR & PyTorch Modules
# ---------------------------------------------------------------------------


def test_exp0_through_exp6_preset_ladder_progression() -> None:
    """Verify every rung of the #85 Exp 0 -> Exp 6 ablation ladder resolves cleanly with expected toggles."""
    assert tuple(EXP_PRESETS.keys()) == PRESET_ORDER
    cfgs = {name: resolve_experiment_config(name) for name in PRESET_ORDER}

    # Exp 0: v1.5 control baseline
    c0 = cfgs["exp0"]
    assert c0.coord_frame == COORD_FRAME and c0.up_axis == COORD_FRAME
    assert c0.loss_mode == "l1_mse" and c0.ssim_weight == 0.0 and c0.mse_weight == pytest.approx(0.2)
    assert c0.sh_degree == 0 and c0.strategy == "default"
    assert c0.sky_mask_mode == "none" and c0.sky_alpha_weight == 0.0 and c0.rasterize_mode == "classic"

    # Exp 1: 1-SSIM + SfM-vetoed sky alpha suppression
    c1 = cfgs["exp1"]
    assert c1.loss_mode == "l1_ssim" and c1.ssim_weight == pytest.approx(0.2)
    assert c1.sky_mask_mode == "v16_sfm_veto" and c1.sky_alpha_weight == pytest.approx(0.05)
    assert c1.sh_degree == 0 and c1.rasterize_mode == "classic"

    # Exp 2: SH3 progressive + Mip-Splatting antialiased
    c2 = cfgs["exp2"]
    assert c2.sh_degree == 3 and c2.sh_warmup_every == 1000 and c2.rasterize_mode == "antialiased"
    assert c2.spz_sh1_bits == 6 and c2.spz_sh_rest_bits == 5 and c2.use_bilagrid is False

    # Exp 3: fused_bilagrid + TV=10.0 + identity anchor (0.1)
    c3 = cfgs["exp3"]
    assert c3.use_bilagrid is True and c3.bilagrid_shape == (16, 16, 8) and c3.bilagrid_tv_weight == pytest.approx(10.0)
    assert c3.bilagrid_identity_weight == pytest.approx(0.1)
    assert c3.strategy == "default"

    # Exp 4: MCMCStrategy 500k + opacity/scale reg
    c4 = cfgs["exp4"]
    assert c4.strategy == "mcmc" and c4.mcmc_cap_max == 500_000
    assert c4.opacity_reg == pytest.approx(0.01) and c4.scale_reg == pytest.approx(0.01)
    assert c4.init_source == "sfm"

    # Exp 5: Pre-aligned metric LiDAR + RGB+ED depth + scale-flattening
    c5 = cfgs["exp5"]
    assert c5.init_source == "sfm_plus_lidar" and c5.render_mode == "RGB+ED"
    assert c5.lidar_depth_weight == pytest.approx(0.2) and c5.lambda_flat == pytest.approx(0.01)
    assert c5.use_3dgut is False and c5.pose_opt is False

    # Exp 6: OPENCV + 3DGUT (MCMC, 3-ch RGB, no pose_opt per gsplat 1.5.3 limits) + PLY vs SPZ real post-decode audit
    c6 = cfgs["exp6"]
    assert c6.camera_model == "OPENCV" and c6.use_3dgut is True and c6.strategy == "mcmc"
    assert c6.with_ut is True and c6.with_eval3d is True
    assert c6.pose_opt is False and c6.pose_opt_lr == 0.0
    assert c6.render_mode == "RGB" and c6.lidar_depth_weight == 0.0
    assert c6.export_formats == ("ply", "spz") and c6.eval_post_decode is True

    # Empirically proven champion_50m synthesis preset (exact parity with measured exp5_default_50m at 10k)
    assert "champion_50m" in STANDALONE_PRESETS and "champion_50m" in ALL_PRESETS
    champ = resolve_experiment_config("champion_50m")
    assert champ.exp_id == "champion_50m" and champ.steps == 10_000
    assert champ.strategy == "default" and champ.sh_degree == 3 and champ.rasterize_mode == "antialiased"
    assert champ.use_bilagrid is False and champ.bilagrid_identity_weight == 0.0
    assert champ.opacity_reg == 0.0 and champ.scale_reg == 0.0
    assert champ.init_source == "sfm_plus_lidar" and champ.render_mode == "RGB+ED"
    assert champ.lidar_depth_weight == pytest.approx(0.2) and champ.lambda_flat == pytest.approx(0.01)
    assert champ.use_3dgut is False and champ.pose_opt is False

    # Overrides + fail-fast gsplat 1.5.3 3DGUT & regularization guards (negative/NaN/Inf) + inert flags rejected
    c5_seg = resolve_experiment_config("exp5", overrides={"sky_mask_mode": "segformer"})
    assert c5_seg.sky_mask_mode == "segformer"
    c1_pose = resolve_experiment_config("exp1", overrides={"pose_opt": True})
    assert c1_pose.pose_opt is True and c1_pose.pose_opt_lr == pytest.approx(1e-4)
    c5_nod = resolve_experiment_config("exp5", overrides={"lidar_depth_weight": 0.0})
    assert c5_nod.render_mode == "RGB"
    with pytest.raises(ValueError, match="pose_opt_lr > 0"):
        resolve_experiment_config("exp1", overrides={"pose_opt": True, "pose_opt_lr": 0.0})
    with pytest.raises(ValueError, match="use_3dgut=True requires camera_model='OPENCV'"):
        resolve_experiment_config("exp4", overrides={"use_3dgut": True, "camera_model": "SIMPLE_PINHOLE"})
    with pytest.raises(ValueError, match="incompatible with strategy='default'"):
        resolve_experiment_config("exp2", overrides={"use_3dgut": True})
    with pytest.raises(ValueError, match="incompatible with strategy='default'"):
        resolve_experiment_config("exp2", overrides={"with_eval3d": True})
    with pytest.raises(ValueError, match="incompatible with pose_opt=True"):
        resolve_experiment_config("exp6", overrides={"pose_opt": True})
    with pytest.raises(ValueError, match="only supports render_mode='RGB'"):
        resolve_experiment_config("exp6", overrides={"lidar_depth_weight": 0.2})
    for bad_reg in (
        {"opacity_reg": -0.01},
        {"scale_reg": -0.01},
        {"bilagrid_identity_weight": -0.1},
        {"opacity_reg": float("nan")},
        {"scale_reg": float("inf")},
        {"bilagrid_identity_weight": float("nan")},
        {"lambda_flat": float("inf")},
    ):
        with pytest.raises(ValueError, match="must be finite and >= 0"):
            resolve_experiment_config("exp4", overrides=bad_reg)
    for removed_flag in ("use_moge2", "render_2dgs", "moge_depth_weight"):
        with pytest.raises(ValueError, match="Unknown ExperimentConfig override"):
            resolve_experiment_config("exp5", overrides={removed_flag: True})
    with pytest.raises(ValueError, match="Unsupported experiment preset"):
        resolve_experiment_config("exp99")


def test_b3_cli_dry_run_json_wiring_and_no_3dgut_raster_kwargs(capsys: pytest.CaptureFixture[str]) -> None:
    """B3: Parse --dry-run JSON for all new CLI flags and verify --exp exp6 --no-3dgut clears with_ut/with_eval3d."""
    def _dry(argv: list[str]) -> dict:
        assert train_50m_main([*argv, "--dry-run"]) == 0
        return json.loads(capsys.readouterr().out)

    d_champ = _dry(["--exp", "champion_50m", "--steps", "20000", "--eval-post-decode"])
    assert d_champ["exp_id"] == "champion_50m" and d_champ["steps"] == 20000 and d_champ["eval_post_decode"] is True
    assert d_champ["strategy"] == "default" and d_champ["opacity_reg"] == 0.0 and d_champ["scale_reg"] == 0.0

    d_exp4 = _dry(["--exp", "exp4", "--steps", "5000", "--opacity-reg", "0.002", "--scale-reg", "0.003", "--no-bilagrid"])
    assert d_exp4["steps"] == 5000 and d_exp4["opacity_reg"] == pytest.approx(0.002)
    assert d_exp4["scale_reg"] == pytest.approx(0.003) and d_exp4["use_bilagrid"] is False

    d_exp3 = _dry(["--exp", "exp3", "--bilagrid-identity-weight", "0.25"])
    assert d_exp3["use_bilagrid"] is True and d_exp3["bilagrid_identity_weight"] == pytest.approx(0.25)

    d_pose_on = _dry(["--exp", "exp2", "--pose-opt"])
    assert d_pose_on["pose_opt"] is True and d_pose_on["pose_opt_lr"] == pytest.approx(1e-4)
    d_pose_off = _dry(["--exp", "exp2", "--pose-opt", "--no-pose-opt"])
    assert d_pose_off["pose_opt"] is False

    d_exp6_noeval = _dry(["--exp", "exp6", "--no-eval-post-decode"])
    assert d_exp6_noeval["eval_post_decode"] is False and d_exp6_noeval["use_3dgut"] is True

    # Crucial B3 guard: --exp exp6 --no-3dgut --strategy default MUST clear with_ut & with_eval3d in config & rasterizer kwargs
    d_exp6_no3dgut = _dry(["--exp", "exp6", "--no-3dgut", "--strategy", "default"])
    assert d_exp6_no3dgut["strategy"] == "default"
    assert d_exp6_no3dgut["use_3dgut"] is False
    assert d_exp6_no3dgut["with_ut"] is False
    assert d_exp6_no3dgut["with_eval3d"] is False

    cfg_no3dgut = resolve_experiment_config("exp6", overrides={"use_3dgut": False, "strategy": "default"})
    assert cfg_no3dgut.use_3dgut is False and cfg_no3dgut.with_ut is False and cfg_no3dgut.with_eval3d is False
    dummy_view = {"width": 64, "height": 48, "K": np.eye(3, dtype=np.float32), "radial_coeffs": [0.01] * 6, "tangential_coeffs": [0.0, 0.0]}
    rk = build_gsplat_raster_kwargs(
        dummy_view,
        cfg_no3dgut,
        means=None,
        quats=None,
        scales=None,
        opacities=None,
        colors=None,
        viewmat=np.eye(4, dtype=np.float32),
        sh_degree=3,
        device="cpu",
        torch_mod=None,
        is_eval=False,
    )
    assert "with_ut" not in rk and "with_eval3d" not in rk and "radial_coeffs" not in rk


def test_b1_split_schema_contract_and_fail_loud(tmp_path: Path) -> None:
    """B1: Canonical train_eval_split.json schema shared across build_square, train_50m, and Brush; fails loudly on drift."""
    names = [f"frame_{i:04d}.jpg" for i in range(24)]
    # Exact schema written by lab/build_square.py (eval_offset=0 matching Brush --eval-split-every 8)
    split_doc = {
        "eval_every": 8,
        "eval_offset": 0,
        "total_frames": len(names),
        "train_frames": [f for i, f in enumerate(names) if i % 8 != 0],
        "eval_frames": [f for i, f in enumerate(names) if i % 8 == 0],
    }
    (tmp_path / "train_eval_split.json").write_text(json.dumps(split_doc), encoding="utf-8")
    sp = load_train_eval_split(tmp_path, names, eval_every=8)
    assert sp["eval_indices"] == [0, 8, 16]
    assert sp["eval_frames"] == ["frame_0000.jpg", "frame_0008.jpg", "frame_0016.jpg"]
    assert len(sp["train_indices"]) == 21
    assert validate_brush_split(tmp_path, names, eval_every=8)["eval_indices"] == [0, 8, 16]

    # Brush split validator MUST fail loudly if eval_offset drifts (e.g. offset 4 vs Brush offset 0)
    (tmp_path / "train_eval_split.json").write_text(
        json.dumps(
            {
                "eval_every": 8,
                "eval_offset": 4,
                "train_frames": [f for i, f in enumerate(names) if i % 8 != 4],
                "eval_frames": [f for i, f in enumerate(names) if i % 8 == 4],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="do not match Brush"):
        validate_brush_split(tmp_path, names, eval_every=8)

    # Existing split file with zero matches MUST fail loudly instead of silently falling back
    (tmp_path / "train_eval_split.json").write_text(
        json.dumps({"eval_frames": ["other_1.jpg"]}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="matched 0"):
        load_train_eval_split(tmp_path, names, eval_every=8)

    # Empty eval_frames list MUST fail loudly
    (tmp_path / "train_eval_split.json").write_text(json.dumps({"train_frames": names, "eval_frames": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="no non-empty 'eval_frames'"):
        load_train_eval_split(tmp_path, names, eval_every=8)

    # Overlapping train_frames & eval_frames MUST fail loudly (B1)
    (tmp_path / "train_eval_split.json").write_text(
        json.dumps({"train_frames": names, "eval_frames": ["frame_0000.jpg"]}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="overlapping"):
        load_train_eval_split(tmp_path, names, eval_every=8)

    # Unaccounted registered frame in neither train_frames nor eval_frames MUST fail loudly (B1)
    (tmp_path / "train_eval_split.json").write_text(
        json.dumps({"train_frames": names[2:], "eval_frames": [names[0]]}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="does not partition"):
        load_train_eval_split(tmp_path, names, eval_every=8)

    # Missing train_eval_split.json MUST fail loudly in validate_brush_split before training starts
    (tmp_path / "train_eval_split.json").unlink()
    with pytest.raises(FileNotFoundError, match="Missing canonical"):
        validate_brush_split(tmp_path, names, eval_every=8)


def test_b1_brush_eval_render_exact_population_and_failures(tmp_path: Path) -> None:
    """B1: Brush eval scoring requires exact 1-to-1 fresh renders matching pinned eval_frames (missing/dup/extra fail)."""
    from PIL import Image

    data_dir = tmp_path / "sq"
    (data_dir / "images").mkdir(parents=True)
    export_dir = tmp_path / "exp"
    eval_dir = export_dir / "eval_7000"
    eval_dir.mkdir(parents=True)

    img_u8 = _make_synthetic_street_scene(48, 64)
    sparse = {
        "cameras": {1: {"width": 64, "height": 48, "model": "SIMPLE_PINHOLE", "params": [60.0, 32.0, 24.0]}},
        "images": [],
    }
    for i in range(4):
        nm = f"frame_{i:04d}.jpg"
        Image.fromarray(img_u8).save(data_dir / "images" / nm)
        sparse["images"].append({"name": nm, "camera_id": 1, "obs_xy": np.zeros((0, 2))})

    expected_eval = ["frame_0000.jpg", "frame_0002.jpg"]

    # 1. Exact 1-to-1 match passes
    for nm in expected_eval:
        Image.fromarray(img_u8).save(eval_dir / f"view_0_{Path(nm).stem}.png")
    ok = _evaluate_saved_eval_renders(export_dir, data_dir, sparse, expected_eval_frames=expected_eval)
    assert ok["num_eval_views"] == 2 and ok["matched_eval_frames"] == expected_eval and ok["psnr_db"] > 35.0

    # 2. Missing one expected render MUST fail loudly
    (eval_dir / "view_0_frame_0002.png").unlink()
    with pytest.raises(RuntimeError, match="Incomplete Brush eval renders"):
        _evaluate_saved_eval_renders(export_dir, data_dir, sparse, expected_eval_frames=expected_eval)

    # 3. Duplicate render for the same eval frame MUST fail loudly
    Image.fromarray(img_u8).save(eval_dir / "view_0_frame_0002.png")
    Image.fromarray(img_u8).save(eval_dir / "dup_frame_0002.png")
    with pytest.raises(RuntimeError, match="Duplicate eval render"):
        _evaluate_saved_eval_renders(export_dir, data_dir, sparse, expected_eval_frames=expected_eval)
    (eval_dir / "dup_frame_0002.png").unlink()

    # 4. Unexpected non-eval (training) frame render MUST fail loudly
    Image.fromarray(img_u8).save(eval_dir / "view_1_frame_0001.png")
    with pytest.raises(RuntimeError, match="Unexpected render"):
        _evaluate_saved_eval_renders(export_dir, data_dir, sparse, expected_eval_frames=expected_eval)


def test_b2_b3_faithful_gsplat153_end_to_end_exp0_to_exp6(tmp_path: Path) -> None:
    """B2/B3/B6: End-to-end CPU PyTorch train_gsplat_experiment across exp0..exp6 against STRICT gsplat 1.5.3 signatures."""
    torch = pytest.importorskip("torch")
    from PIL import Image
    from lab.glb_writer import GlbMaterial, GlbNodeMesh, encode_glb_bytes
    from lab.spz_io import write_pointcloud_ply

    # Build strict gsplat 1.5.3 contract module (ZERO **kwargs catch-alls!)
    lifecycle_log: dict[str, list] = {"raster_calls": [], "pre_steps": [], "post_steps": []}

    class StrictDefaultStrategy:
        def __init__(
            self,
            *,
            refine_start_iter: int,
            refine_stop_iter: int,
            refine_every: int,
            reset_every: int,
            absgrad: bool,
            grow_grad2d: float,
            grow_scale3d: float,
            prune_scale3d: float,
            prune_opa: float,
        ):
            self.grow_grad2d = grow_grad2d
            self.absgrad = absgrad
            self.init_scene_scale = None

        def check_sanity(self, params, optimizers):
            for k in ("means", "scales", "quats", "opacities", "sh0"):
                assert k in params and k in optimizers

        def initialize_state(self, scene_scale: float = 1.0):
            self.init_scene_scale = scene_scale
            return {"kind": "default", "scene_scale": scene_scale}

        def step_pre_backward(self, params, optimizers, state, step: int, info: dict):
            assert state["kind"] == "default"
            lifecycle_log["pre_steps"].append(("default", step))

        def step_post_backward(self, params, optimizers, state, step: int, info: dict, *, packed: bool):
            assert state["kind"] == "default" and packed is False
            lifecycle_log["post_steps"].append(("default", step))

    class StrictMCMCStrategy:
        def __init__(
            self,
            *,
            cap_max: int,
            noise_lr: float,
            refine_start_iter: int,
            refine_stop_iter: int,
            refine_every: int,
            min_opacity: float,
        ):
            self.cap_max = cap_max
            self.init_called = False

        def check_sanity(self, params, optimizers):
            for k in ("means", "scales", "quats", "opacities", "sh0"):
                assert k in params and k in optimizers

        def initialize_state(self):  # Strict 0-arg gsplat 1.5.3 signature!
            self.init_called = True
            return {"kind": "mcmc"}

        def step_pre_backward(self, params, optimizers, state, step: int, info: dict):
            assert state["kind"] == "mcmc"
            lifecycle_log["pre_steps"].append(("mcmc", step))

        def step_post_backward(self, params, optimizers, state, step: int, info: dict, *, lr: float):
            assert state["kind"] == "mcmc" and lr > 0.0
            lifecycle_log["post_steps"].append(("mcmc", step))

    def strict_rasterization(
        *,
        means,
        quats,
        scales,
        opacities,
        colors,
        viewmats,
        Ks,
        width: int,
        height: int,
        sh_degree: int,
        packed: bool = False,
        absgrad: bool = False,
        rasterize_mode: str = "classic",
        render_mode: str = "RGB",
        camera_model: str = "pinhole",
        with_ut: bool = False,
        with_eval3d: bool = False,
        radial_coeffs=None,
        tangential_coeffs=None,
    ):
        # Verify real gsplat 1.5.3 tensor shapes (including 16-coeff SH3 and 6-coeff radial distortion!)
        assert means.ndim == 2 and means.shape[1] == 3
        assert quats.shape == (means.shape[0], 4) and scales.shape == (means.shape[0], 3)
        assert opacities.shape == (means.shape[0],)
        expected_sh_coeffs = (sh_degree + 1) ** 2
        assert colors.ndim == 3 and colors.shape[0] == means.shape[0] and colors.shape[1] >= expected_sh_coeffs and colors.shape[2] == 3
        assert viewmats.shape == (1, 4, 4) and Ks.shape == (1, 3, 3)
        if with_ut:
            assert camera_model == "pinhole" and with_eval3d is True
            assert radial_coeffs is not None and tuple(radial_coeffs.shape) == (1, 6)
            assert tangential_coeffs is not None and tuple(tangential_coeffs.shape) == (1, 2)
        if with_eval3d:
            # Mirror real gsplat 1.5.3 kernel limits (3-ch RGB only; viewmats backward raises NotImplementedError)
            if render_mode != "RGB":
                raise ValueError("gsplat 1.5.3 with_eval3d only supports 3-channel RGB")
            if viewmats.requires_grad:
                raise NotImplementedError("gsplat 1.5.3 with_eval3d viewmats backward not implemented")
        lifecycle_log["raster_calls"].append(
            {
                "sh_degree": sh_degree,
                "colors_k": int(colors.shape[1]),
                "rasterize_mode": rasterize_mode,
                "render_mode": render_mode,
                "with_ut": with_ut,
                "with_eval3d": with_eval3d,
                "absgrad": absgrad,
            }
        )
        # Differentiable synthetic render tied to means/scales/opacities/colors/viewmats so loss.backward() exercises grads!
        base = (
            means.mean() * 0.01
            + scales.mean() * 0.01
            + opacities.mean() * 0.1
            + colors[:, 0, :].mean() * 0.1
            + viewmats.mean() * 0.01
            + (colors[:, 1:, :].mean() * 0.01 if colors.shape[1] > 1 else 0.0)
        )
        rgb = torch.sigmoid(base).expand(1, height, width, 3).contiguous()
        alpha = torch.sigmoid(opacities.mean()).expand(1, height, width, 1).contiguous()
        if render_mode == "RGB+ED":
            depth = (5.0 + scales.mean() * 0.1 + viewmats[0, 2, 3] * 0.01).expand(1, height, width, 1).contiguous()
            out = torch.cat([rgb, depth], dim=-1)
        else:
            out = rgb
        return out, alpha, {"width": width, "height": height}

    class StrictGsplatModule:
        DefaultStrategy = StrictDefaultStrategy
        MCMCStrategy = StrictMCMCStrategy
        rasterization = staticmethod(strict_rasterization)

    # Build minimal real synthetic 50m square dataset (4 OPENCV frames, LiDAR, LoD2 wall GLB, split offset 0)
    sq = tmp_path / "sq"
    (sq / "sparse" / "0").mkdir(parents=True)
    (sq / "images").mkdir(parents=True)
    w, h = 48, 36
    (sq / "sparse" / "0" / "cameras.txt").write_text(
        f"1 OPENCV {w} {h} 42.0 42.0 24.0 18.0 -0.06 0.01 0.002 -0.001\n", encoding="utf-8"
    )
    img_lines = []
    frame_names = [f"frame_{i:04d}.jpg" for i in range(4)]
    img_u8 = _make_synthetic_street_scene(h, w)
    for i, nm in enumerate(frame_names):
        Image.fromarray(img_u8).save(sq / "images" / nm)
        img_lines.append(f"{i + 1} 1 0 0 0 {0.2 * i:.2f} 0 0 1 {nm}\n\n")
    (sq / "sparse" / "0" / "images.txt").write_text("".join(img_lines), encoding="utf-8")
    rng = np.random.default_rng(5)
    sfm_pts = np.column_stack([rng.uniform(-2, 2, 24), rng.uniform(0.0, 4.0, 24), rng.uniform(3.0, 8.0, 24)]).astype(np.float32)
    write_colmap_points3d_txt(sq / "sparse" / "0" / "points3D.txt", sfm_pts, np.full((24, 3), 0.5, dtype=np.float32))
    (sq / "train_eval_split.json").write_text(
        json.dumps({"eval_every": 4, "eval_offset": 0, "train_frames": frame_names[1:], "eval_frames": [frame_names[0]]}),
        encoding="utf-8",
    )

    # B6: Exp 5 without lidar_50m.ply MUST fail loudly (never silently degrade to SfM-only!)
    cfg5_missing = resolve_experiment_config("exp5", overrides={"steps": 100})
    with pytest.raises(FileNotFoundError, match="lidar_50m.ply"):
        train_gsplat_experiment(cfg5_missing, sq, tmp_path / "out_fail", gsplat_mod=StrictGsplatModule, device_override="cpu")

    # Now add lidar_50m.ply, lod2_walls_enu.npy, and buildings_lod2_50m.glb
    lg = np.column_stack([rng.uniform(-4, 4, 20), np.zeros(20), rng.uniform(2, 9, 20)]).astype(np.float32)
    lb = np.column_stack([np.full(20, 3.0), rng.uniform(2, 6, 20), rng.uniform(2, 9, 20)]).astype(np.float32)
    write_pointcloud_ply(
        sq / "lidar_50m.ply",
        np.vstack([lg, lb]),
        np.full((40, 3), 140, dtype=np.uint8),
        classification=np.array([2] * 20 + [6] * 20, dtype=np.uint8),
    )
    np.save(sq / "lod2_walls_enu.npy", lb)
    wall_pos = np.array([[3.0, 0.0, 2.0], [3.0, 0.0, 9.0], [3.0, 6.0, 9.0], [3.0, 6.0, 2.0]], dtype=np.float32)
    (sq / "buildings_lod2_50m.glb").write_bytes(
        encode_glb_bytes(
            [GlbNodeMesh("w", wall_pos, np.zeros_like(wall_pos), np.zeros((4, 2), dtype=np.float32), np.array([0, 1, 2, 0, 2, 3], dtype=np.uint16), 0)],
            [GlbMaterial("m", (0.5, 0.5, 0.5, 1.0))],
        )
    )

    # Execute ALL ladder presets (exp0..exp6) + champion_50m + pose_opt on exp2 end-to-end through train_gsplat_experiment!
    out_root = tmp_path / "runs"
    for preset in ALL_PRESETS:
        lifecycle_log["raster_calls"].clear()
        lifecycle_log["pre_steps"].clear()
        lifecycle_log["post_steps"].clear()
        cfg = resolve_experiment_config(preset, overrides={"steps": 100, "sh_warmup_every": 10})
        card = train_gsplat_experiment(cfg, sq, out_root, gsplat_mod=StrictGsplatModule, device_override="cpu")
        assert len(lifecycle_log["pre_steps"]) == 100 and len(lifecycle_log["post_steps"]) == 100
        expected_strat = "mcmc" if preset in ("exp4", "exp5", "exp6") else "default"
        assert all(s[0] == expected_strat for s in lifecycle_log["post_steps"])
        assert card["config"]["effective_spz_version"] == 3 and card["config"]["spz_encoder"] == "python_v3"
        if preset in ("exp2", "exp3", "exp4", "exp5", "exp6", "champion_50m"):
            assert any(rc["colors_k"] == 16 and rc["sh_degree"] == 3 for rc in lifecycle_log["raster_calls"])
            assert card["config"]["spz_antialiased_flag"] is True
        if preset in ("exp3", "exp4", "exp5", "exp6"):
            assert card["heldout_cc_psnr_db"] is not None
        if preset in ("exp5", "champion_50m"):
            assert card["lidar_init_used"] is True and card["config"]["lidar_used_for_depth"] is True
        if preset == "exp6":
            assert card["lidar_init_used"] is True and card["config"]["lidar_used_for_depth"] is False
            # Both train AND eval AND post-decode SPZ eval used 3DGUT (`with_ut=True, with_eval3d=True`)
            assert all(rc["with_ut"] and rc["with_eval3d"] for rc in lifecycle_log["raster_calls"])
            assert card["post_decode"]["spz_decode_eval"]["post_decode_spz_psnr_db"] is not None

    # Verify pose_opt=True works cleanly end-to-end on undistorted DefaultStrategy (exp2)
    cfg_pose = resolve_experiment_config("exp2", exp_id="exp2_pose_50m", overrides={"steps": 100, "pose_opt": True})
    card_pose = train_gsplat_experiment(cfg_pose, sq, out_root, gsplat_mod=StrictGsplatModule, device_override="cpu")
    assert card_pose["config"]["pose_opt"] is True and card_pose["config"]["use_3dgut"] is False


def test_b3_b4_lidar_depth_occlusion_and_opencv_distortion(tmp_path: Path) -> None:
    """B3/B4: Behind-wall LiDAR points are occluded by LoD2 mesh; OPENCV distortion matches forward camera model."""
    from lab.glb_writer import GlbMaterial, GlbNodeMesh, encode_glb_bytes

    # Wall at z=5.0m spanning x in [-4, 4], y in [-3, 3]
    pos = np.array(
        [[-4.0, -3.0, 5.0], [4.0, -3.0, 5.0], [4.0, 3.0, 5.0], [-4.0, 3.0, 5.0]],
        dtype=np.float32,
    )
    nrm = np.array([[0.0, 0.0, -1.0]] * 4, dtype=np.float32)
    uv = np.zeros((4, 2), dtype=np.float32)
    idx = np.array([0, 1, 2, 0, 2, 3], dtype=np.uint16)
    glb_path = tmp_path / "wall.glb"
    glb_path.write_bytes(encode_glb_bytes([GlbNodeMesh("wall", pos, nrm, uv, idx, 0)], [GlbMaterial("w", (0.5, 0.5, 0.5, 1.0))]))
    tris = load_glb_triangles_enu(glb_path)
    assert tris.shape == (2, 3, 3)

    K = np.array([[100.0, 0.0, 50.0], [0.0, 100.0, 40.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    w2c = np.eye(4, dtype=np.float64)

    # Point A at (0, 0, 12.0) is BEHIND the z=5m wall -> MUST be rejected!
    # Point B at (0.5, 0, 4.0) is IN FRONT of the z=5m wall -> MUST survive!
    pts = np.array([[0.0, 0.0, 12.0], [0.5, 0.0, 4.0]], dtype=np.float64)
    cls = np.array([6, 2], dtype=np.int32)
    d_occ, v_occ = project_lidar_depth_map(
        pts, K, w2c, width=100, height=80, lidar_classification=cls, occluder_triangles_enu=tris
    )
    assert not v_occ[40, 50], "Behind-wall airborne LiDAR point MUST be occluded by LoD2 wall!"
    u_front = int(round(100.0 * (0.5 / 4.0) + 50.0 - 0.5))
    assert v_occ[40, u_front] and d_occ[40, u_front] == pytest.approx(4.0, abs=1e-4)

    # Without occluder mesh OR with an empty (0, 3, 3) triangle array, default allowed_classes falls back safely to ground (2)
    d_no_mesh, v_no_mesh = project_lidar_depth_map(pts, K, w2c, width=100, height=80, lidar_classification=cls)
    assert not v_no_mesh[40, 50] and v_no_mesh[40, u_front]
    _, v_empty_mesh = project_lidar_depth_map(
        pts, K, w2c, width=100, height=80, lidar_classification=cls, occluder_triangles_enu=np.zeros((0, 3, 3))
    )
    assert not v_empty_mesh[40, 50] and v_empty_mesh[40, u_front]

    # B4 near-plane side wall: wall at x=1.0 extending from z=-1.0 (behind camera!) to z=6.0 MUST occlude (2.0, 0.0, 8.0)!
    side_wall = np.array(
        [
            [[1.0, -3.0, -1.0], [1.0, -3.0, 6.0], [1.0, 3.0, 6.0]],
            [[1.0, -3.0, -1.0], [1.0, 3.0, 6.0], [1.0, 3.0, -1.0]],
        ],
        dtype=np.float64,
    )
    near_pts = np.array([[2.0, 0.0, 8.0], [0.2, 0.0, 6.0]], dtype=np.float64)
    near_cls = np.array([6, 2], dtype=np.int32)
    d_side, v_side = project_lidar_depth_map(
        near_pts, K, w2c, width=100, height=80, lidar_classification=near_cls, occluder_triangles_enu=side_wall
    )
    u_behind = int(round(100.0 * (2.0 / 8.0) + 50.0 - 0.5))
    u_clear = int(round(100.0 * (0.2 / 6.0) + 50.0 - 0.5))
    assert not v_side[40, u_behind], "Near-plane-crossing side wall MUST occlude behind-wall LiDAR point!"
    assert v_side[40, u_clear] and d_side[40, u_clear] == pytest.approx(6.0, abs=1e-4)

    # B4 perturbed pose check: shifted w2c shifts projected depth pixel consistently
    w2c_shifted = np.eye(4, dtype=np.float64)
    w2c_shifted[0, 3] = -0.6
    d_sh, v_sh = project_lidar_depth_map(np.array([[0.2, 0.0, 6.0]]), K, w2c_shifted, width=100, height=80)
    u_sh = int(round(100.0 * ((0.2 - 0.6) / 6.0) + 50.0 - 0.5))
    assert u_sh != u_clear and v_sh[40, u_sh] and not v_sh[40, u_clear] and d_sh[40, u_sh] == pytest.approx(6.0, abs=1e-4)

    # N1 OPENCV non-monotonic radial folding guard: k1=0.1, k2=-0.2 folds (0, 1.55, 0.98) onto principal point (r^2=2.5)!
    # Guard MUST reject out-of-domain point before applying forward polynomial so NO false 0.98m depth is written!
    fold_dist = (0.1, -0.2, 0.0, 0.0)
    fold_pts = np.array([[0.0, 1.55, 0.98], [0.0, 0.0, 5.0]], dtype=np.float64)
    d_fold, v_fold = project_lidar_depth_map(fold_pts, K, w2c, width=100, height=80, distortion_coeffs=fold_dist)
    # Without the valid in-FOV point, principal point (50, 40) MUST have zero depth; with it, true 5.0m wins (not 0.98m!)
    d_fold_only, v_fold_only = project_lidar_depth_map(
        np.array([[0.0, 1.55, 0.98]], dtype=np.float64), K, w2c, width=100, height=80, distortion_coeffs=fold_dist
    )
    assert not np.any(v_fold_only), "Out-of-FOV folded point MUST NOT write any depth pixel!"
    assert v_fold[40, 50] and d_fold[40, 50] == pytest.approx(5.0, abs=1e-4)

    # B3: OPENCV distortion shifts off-axis projected depth pixel consistently with forward distortion model
    pt_off = np.array([[2.0, 1.5, 5.0]], dtype=np.float64)
    dist = (-0.22, 0.06, 0.008, -0.005)
    _, v_pin = project_lidar_depth_map(pt_off, K, w2c, width=100, height=80)
    d_dist, v_dist = project_lidar_depth_map(pt_off, K, w2c, width=100, height=80, distortion_coeffs=dist)
    u_n, v_n = 2.0 / 5.0, 1.5 / 5.0
    r2 = u_n * u_n + v_n * v_n
    rad = 1.0 + dist[0] * r2 + dist[1] * r2 * r2
    ud = u_n * rad + 2.0 * dist[2] * u_n * v_n + dist[3] * (r2 + 2.0 * u_n * u_n)
    vd = v_n * rad + dist[2] * (r2 + 2.0 * v_n * v_n) + 2.0 * dist[3] * u_n * v_n
    eu, ev = int(round(100.0 * ud + 50.0 - 0.5)), int(round(100.0 * vd + 40.0 - 0.5))
    pu, pv = int(round(100.0 * u_n + 50.0 - 0.5)), int(round(100.0 * v_n + 40.0 - 0.5))
    assert (eu, ev) != (pu, pv)
    assert v_pin[pv, pu] and v_dist[ev, eu] and not v_dist[pv, pu]
    assert d_dist[ev, eu] == pytest.approx(5.0, abs=1e-4)


def test_b6_real_post_decode_spz_scoring_and_cc_psnr(tmp_path: Path) -> None:
    """B6: score_post_decode_spz genuinely decodes model.spz & scores held-out renders; Exp 3+ CC PSNR works."""
    torch = pytest.importorskip("torch")
    from lab.spz_io import encode_spz_v3_bytes

    rng = np.random.default_rng(19)
    n = 16
    pos = rng.uniform(-5.0, 5.0, size=(n, 3)).astype(np.float32)
    scl = np.full((n, 3), -3.0, dtype=np.float32)
    q_xyzw = np.tile(np.array([[0.0, 0.0, 0.0, 1.0]], dtype=np.float32), (n, 1))
    alp = np.full((n,), 0.8, dtype=np.float32)
    rgb = np.full((n, 3), 0.5, dtype=np.float32)
    sh_rest = rng.uniform(-0.1, 0.1, size=(n, 15, 3)).astype(np.float32)

    spz_path = tmp_path / "model.spz"
    spz_path.write_bytes(encode_spz_v3_bytes(pos, scl, q_xyzw, alp, rgb, sh_rest=sh_rest, antialiased=True))

    gt_u8 = np.full((32, 40, 3), 128, dtype=np.uint8)
    view = {
        "width": 40,
        "height": 32,
        "K": torch.eye(3, dtype=torch.float32),
        "w2c": torch.eye(4, dtype=torch.float32),
        "rgb_u8": gt_u8,
        "recon_01": np.ones((32, 40), dtype=np.uint8),
        "radial_coeffs": [-0.05, 0.01, 0.0, 0.0, 0.0, 0.0],
        "tangential_coeffs": [0.001, -0.001],
    }
    seen_calls: list[dict] = []

    def fake_raster(**kwargs):
        seen_calls.append(kwargs)
        # Verify SPZ xyzw -> gsplat wxyz conversion happened (w=1 at index 0)
        assert float(kwargs["quats"][0, 0].item()) == pytest.approx(1.0, abs=0.02)
        assert kwargs["sh_degree"] == 3 and kwargs["colors"].shape == (n, 16, 3)
        render = torch.full((1, 32, 40, 3), 0.48, dtype=torch.float32)
        alpha = torch.ones((1, 32, 40, 1), dtype=torch.float32)
        return render, alpha, {}

    cfg6 = resolve_experiment_config("exp6")
    dec = score_post_decode_spz(
        spz_path,
        [view],
        cfg6,
        rasterization_fn=fake_raster,
        device=torch.device("cpu"),
        torch_mod=torch,
        pre_psnr_db=35.0,
        pre_ssim=0.99,
    )
    assert len(seen_calls) == 1 and seen_calls[0]["with_ut"] is True
    assert dec["decoded_gaussians"] == n and dec["decoded_sh_degree"] == 3 and dec["spz_version"] == 3
    assert dec["post_decode_spz_psnr_db"] is not None and dec["post_decode_spz_psnr_db"] > 30.0
    assert dec["delta_psnr_spz_db"] == pytest.approx(dec["post_decode_spz_psnr_db"] - 35.0, abs=1e-3)

    # Exp 3+ color-corrected held-out PSNR recovers global exposure shift
    base_img = rng.uniform(0.15, 0.85, size=(48, 64, 3)).astype(np.float32)
    exposed_pred = np.clip(0.75 * base_img + 0.08, 0.0, 1.0)
    cc_psnr = compute_color_corrected_psnr(exposed_pred, base_img, np.ones((48, 64), dtype=np.uint8))
    assert cc_psnr > 60.0

    # B6: External SPZ CLI reads effective_spz_version & spz_antialiased_flag from exported file header (not hardcoded 4/None)
    import stat, sys as sys_mod
    from experiments.train_50m import _export_formats_and_score_post_decode

    fake_cli = tmp_path / "fake_ply_to_spz.py"
    fake_cli.write_text(
        f"#!{sys_mod.executable}\nimport shutil, sys\nshutil.copyfile({str(spz_path)!r}, sys.argv[2])\n",
        encoding="utf-8",
    )
    fake_cli.chmod(fake_cli.stat().st_mode | stat.S_IXUSR)
    dummy_ply = tmp_path / "dummy.ply"
    dummy_ply.write_bytes(b"ply\nend_header\n")
    cli_out = tmp_path / "cli_out"
    cli_out.mkdir(parents=True, exist_ok=True)
    exp_out = _export_formats_and_score_post_decode(
        cfg6,
        cli_out,
        dummy_ply,
        spz_cli=fake_cli,
        heldout_views=[view],
        rasterization_fn=fake_raster,
        device=torch.device("cpu"),
        torch_mod=torch,
        pre_psnr_db=35.0,
        pre_ssim=0.99,
    )
    assert exp_out["spz_encoder"] == "niantic_cli"
    assert exp_out["effective_spz_version"] == 3
    assert exp_out["spz_antialiased_flag"] is True
    assert exp_out["spz_decode_eval"]["decoded_gaussians"] == n

    # Pre-training zstd guard: if --spz-cli + eval_post_decode=True has no zstd decoder, fail BEFORE step 0!
    from unittest.mock import patch

    with patch("experiments.train_50m._has_zstd_decoder", return_value=False):
        with pytest.raises(RuntimeError, match="zstandard"):
            train_gsplat_experiment(
                cfg6,
                tmp_path / "nonexistent_sq",
                tmp_path / "zstd_fail",
                spz_cli=fake_cli,
                gsplat_mod=type("G", (), {"DefaultStrategy": object, "MCMCStrategy": object, "rasterization": object}),
                device_override="cpu",
            )


def test_ply_sh3_roundtrip_lidar_merge_depth_projection_and_eval(tmp_path: Path) -> None:
    """Verify full SH3 `f_rest_0..44` PLY ordering, SfM U LiDAR merge, z-buffered depth, and RMSE scoring."""
    rng = np.random.default_rng(11)
    n = 48
    means = rng.uniform(-10.0, 10.0, size=(n, 3)).astype(np.float32)
    quats = np.tile(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32), (n, 1))
    scales = np.full((n, 3), -2.5, dtype=np.float32)
    opac = np.full((n,), 2.0, dtype=np.float32)
    sh0 = rng.uniform(-1.0, 1.0, size=(n, 3)).astype(np.float32)
    shN = rng.uniform(-0.2, 0.2, size=(n, 15, 3)).astype(np.float32)

    ply_path = save_3dgs_ply_sh(tmp_path / "model_sh3.ply", means, quats, scales, opac, sh0, shN)
    verts, prop_names = read_ply_vertices(ply_path)
    assert "f_rest_0" in prop_names and "f_rest_44" in prop_names
    assert len(verts["x"]) == n
    # Channel-major check: f_rest_0..14 = R channel of shN[:, :, 0]; f_rest_15 = shN[:, 0, 1]; f_rest_30 = shN[:, 0, 2]
    assert np.allclose(verts["f_rest_0"], shN[:, 0, 0], atol=1e-6)
    assert np.allclose(verts["f_rest_15"], shN[:, 0, 1], atol=1e-6)
    assert np.allclose(verts["f_rest_30"], shN[:, 0, 2], atol=1e-6)
    assert np.allclose(verts["f_rest_44"], shN[:, 14, 2], atol=1e-6)

    # Synthetic metric LiDAR PLY (`enu_yup_rhs`: ground y~0, facade y in [2..12])
    gnd_pts = np.column_stack([rng.uniform(-10, 10, 150), np.zeros(150), rng.uniform(-10, 10, 150)]).astype(np.float32)
    fac_pts = np.column_stack([np.full(150, 5.0), rng.uniform(2, 12, 150), rng.uniform(-10, 10, 150)]).astype(np.float32)
    lidar_xyz = np.vstack([gnd_pts, fac_pts])
    lidar_cls = np.array([2] * 150 + [6] * 150, dtype=np.int32)
    lidar_rgb = np.full((300, 3), 0.6, dtype=np.float32)

    # Write ASCII LiDAR PLY & reload via load_lidar_ply
    l_ply = tmp_path / "lidar_50m.ply"
    lines = [
        "ply",
        "format ascii 1.0",
        f"element vertex {len(lidar_xyz)}",
        "property float x",
        "property float y",
        "property float z",
        "property uchar red",
        "property uchar green",
        "property uchar blue",
        "property uchar classification",
        "end_header",
    ]
    for p, c in zip(lidar_xyz, lidar_cls):
        lines.append(f"{p[0]:.4f} {p[1]:.4f} {p[2]:.4f} 153 153 153 {int(c)}")
    l_ply.write_text("\n".join(lines) + "\n", encoding="utf-8")
    loaded_l = load_lidar_ply(l_ply)
    assert loaded_l["xyz"].shape == (300, 3) and int((loaded_l["classification"] == 2).sum()) == 150

    merged_xyz, merged_rgb, m_stats = merge_sfm_and_lidar_init(
        means[:10], np.full((10, 3), 0.5, dtype=np.float32), loaded_l["xyz"], loaded_l["rgb"], loaded_l["classification"]
    )
    assert m_stats["sfm_points"] == 10 and m_stats["lidar_points_added"] > 100
    assert merged_xyz.shape[0] == merged_rgb.shape[0] == m_stats["total_init_points"]

    # Z-buffered projection test: two collinear points at z=5m and z=12m -> closer 5m wins
    K = np.array([[100.0, 0.0, 50.0], [0.0, 100.0, 40.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    w2c = np.eye(4, dtype=np.float64)
    d_hw, v_hw = project_lidar_depth_map(np.array([[0.0, 0.0, 12.0], [0.0, 0.0, 5.0]]), K, w2c, width=100, height=80)
    assert v_hw[40, 50] and d_hw[40, 50] == pytest.approx(5.0, abs=1e-4)

    # Metric LiDAR evaluation on slightly noisy copy of ground+facade points + negative 0.5x scale check (B5)
    noisy_splats = lidar_xyz + rng.normal(0.0, 0.02, size=lidar_xyz.shape)
    ev = evaluate_cloud_against_lidar(noisy_splats, lidar_xyz, lidar_cls, splat_alpha=np.ones(len(noisy_splats)))
    assert ev["lidar_ground_rmse_m"] is not None and ev["lidar_ground_rmse_m"] < 0.06
    assert ev["lidar_building_rmse_m"] is not None and ev["lidar_building_rmse_m"] < 0.06
    assert ev["lidar_building_p90_m"] is not None and ev["lidar_building_fitness"] > 0.95
    assert 0.95 <= ev["estimated_scale_ratio"] <= 1.05
    anchor = np.median(lidar_xyz, axis=0)
    ev_half = evaluate_cloud_against_lidar(anchor + 0.5 * (noisy_splats - anchor), lidar_xyz, lidar_cls)
    assert 0.45 <= ev_half["estimated_scale_ratio"] <= 0.55


def test_torch_exp0_exp3_exp5_exp6_losses_and_modules() -> None:
    """Verify CPU PyTorch Exp 0 L1+MSE, Exp 3 fallback bilagrid + TV, Exp 5 flat/depth losses, Exp 6 pose_opt."""
    torch = pytest.importorskip("torch")
    h, w = 24, 32
    pred = torch.rand((h, w, 3), dtype=torch.float32, requires_grad=True)
    gt = torch.rand((h, w, 3), dtype=torch.float32)
    mask = torch.ones((h, w), dtype=torch.float32)

    tot0, l1_0, mse_0 = compute_exp0_l1_mse_loss_torch(pred, gt, mask, mse_weight=0.2, torch_mod=torch)
    assert float(tot0.item()) == pytest.approx(0.8 * float(l1_0.item()) + 0.2 * float(mse_0.item()), abs=1e-6)

    # Exp 3 fallback bilateral grid identity at init + zero TV & identity-anchor loss at init
    bg = build_fallback_bilagrid_torch(num_views=4, grid_shape=(4, 4, 4), device="cpu")
    rgb_in = torch.rand((h, w, 3), dtype=torch.float32)
    rgb_out = bg.apply(1, rgb_in)
    assert torch.allclose(rgb_out, rgb_in, atol=1e-5)
    assert float(bg.tv_loss().item()) == pytest.approx(0.0, abs=1e-8)
    assert float(compute_bilagrid_identity_loss_torch(bg.grids, torch_mod=torch).item()) == pytest.approx(0.0, abs=1e-8)
    shifted = (bg.grids.detach() + 0.25).requires_grad_(True)
    id_loss = compute_bilagrid_identity_loss_torch(shifted, torch_mod=torch)
    assert float(id_loss.item()) == pytest.approx(0.0625, abs=1e-6)
    id_loss.backward()
    assert shifted.grad is not None and torch.isfinite(shifted.grad).all() and float(shifted.grad.abs().max().item()) > 0.0
    with pytest.raises(ValueError, match="Expected bilateral grids shape"):
        compute_bilagrid_identity_loss_torch(torch.zeros((4, 3, 2, 2, 2)), torch_mod=torch)

    # Exp 5 thin-axis scale-flattening & sparse LiDAR depth loss
    scales_log = torch.tensor([[-2.0, -2.0, -5.0], [-1.0, -4.0, -1.0]], dtype=torch.float32, requires_grad=True)
    flat_l = compute_scale_flattening_loss_torch(scales_log, torch_mod=torch)
    flat_l.backward()
    assert scales_log.grad is not None and float(scales_log.grad[0, 2].item()) > 0.0 and float(scales_log.grad[0, 0].item()) == 0.0

    pred_d = torch.full((h, w), 6.0, dtype=torch.float32, requires_grad=True)
    gt_d = torch.full((h, w), 5.0, dtype=torch.float32)
    valid_d = torch.zeros((h, w), dtype=torch.bool)
    valid_d[5:10, 5:10] = True
    dl = compute_masked_depth_loss_torch(pred_d, gt_d, valid_d, torch_mod=torch)
    assert float(dl.item()) == pytest.approx(0.2, abs=1e-5)
    dl.backward()
    assert float(pred_d.grad[~valid_d].abs().max().item()) == 0.0

    # Exp 6 SE(3) pose refinement preserves identity at init and stays proper SO(3) when perturbed
    pose_opt = build_camera_pose_opt_torch(num_views=3, device="cpu")
    w2c0 = torch.eye(4, dtype=torch.float32)
    assert torch.allclose(pose_opt.refine_viewmat(0, w2c0), w2c0, atol=1e-6)
    with torch.no_grad():
        pose_opt.delta_rot[0] = torch.tensor([0.05, -0.03, 0.02])
        pose_opt.delta_trans[0] = torch.tensor([0.1, -0.2, 0.05])
    w2c_ref = pose_opt.refine_viewmat(0, w2c0)
    R = w2c_ref[:3, :3]
    assert torch.allclose(R.T @ R, torch.eye(3), atol=1e-5)
    assert float(torch.linalg.det(R).item()) == pytest.approx(1.0, abs=1e-5)


# ---------------------------------------------------------------------------
# 3. Thin `colab_50m_lab.ipynb` Schema, AST Scope & Zero-Leakage Audit
# ---------------------------------------------------------------------------


def test_colab_50m_notebook_schema_ast_thinness_and_zero_leakage() -> None:
    nb = json.loads(COLAB_50M_NOTEBOOK.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
    assert len(code_cells) == 2

    total_code_lines = 0
    combined_parts: list[str] = []
    for idx, cell in enumerate(code_cells):
        assert cell.get("outputs") == []
        assert cell.get("execution_count") is None
        src = "".join(cell.get("source", []))
        total_code_lines += len(src.splitlines())
        ast.parse(src, filename=f"colab_50m_cell_{idx}.py")
        combined_parts.append(src)

    # Thin launcher (not a 2,600-line monolith!)
    assert 40 <= total_code_lines <= 110, f"Expected thin ~60-90 line notebook, got {total_code_lines} lines"

    joined = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
    assert "experiments.train_50m" in joined
    assert "square_50m_colmap.zip" in joined
    assert "gsplat==1.5.3" in joined
    assert "BUILD_SPZ_CLI = False" in joined and "zstandard" in joined
    assert "ARCH_CACHE_DIR" in joined and "EXP_PRESET = 'champion_50m'" in joined
    # Zero personal email addresses or Google Drive file/folder IDs
    assert not re.search(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", joined)
    assert not re.search(r"drive\.google\.com/(?:file/d|drive/folders)/[A-Za-z0-9_-]{15,}", joined)

    # Static AST undefined-name check across Cell 1 + Cell 2
    combined_tree = ast.parse("\n\n".join(combined_parts), filename="colab_50m_combined.py")
    builtin_names = set(dir(builtins)) | {"__name__", "__file__"}
    bound: set[str] = set(builtin_names)
    for node in ast.walk(combined_tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                bound.add(a.asname or a.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            for a in node.names:
                bound.add(a.asname or a.name)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            bound.add(node.id)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            bound.add(node.name)
    undefined = [
        (getattr(n, "lineno", 0), n.id)
        for n in ast.walk(combined_tree)
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.id not in bound
    ]
    assert undefined == [], f"Undefined names in colab_50m_lab.ipynb: {undefined}"


# ---------------------------------------------------------------------------
# 4. Local Brush Runner & Standardized `metrics.json` Scorecard
# ---------------------------------------------------------------------------


def test_local_brush_presets_cli_colmap_staging_and_scorecard(tmp_path: Path) -> None:
    assert "local_exp0_sfm_sh0" in LOCAL_BRUSH_PRESETS
    assert "local_exp1_lidar_ssim_sh3" in LOCAL_BRUSH_PRESETS

    c0 = resolve_local_brush_preset("local_exp0_sfm_sh0", overrides={"steps": 6000})
    c1 = resolve_local_brush_preset("local_exp1_lidar_ssim_sh3", overrides={"steps": 6000})
    assert c0["sh_degree"] == 0 and c0["init_source"] == "sfm" and c0["mip_splatting"] is False
    assert c1["sh_degree"] == 3 and c1["init_source"] == "sfm_plus_lidar" and c1["ssim_weight"] == pytest.approx(0.2)
    assert c1["mip_splatting"] is False  # Honest B6: Brush 0.3.0 has no --splat-mode mip

    cmd_v030 = build_brush_cli_args(
        Path("/tmp/brush_bin/brush_app"),
        tmp_path / "stage",
        tmp_path / "out",
        c1,
        {"has_splat_mode": False, "has_ssim_weight": True, "has_match_alpha_weight": True, "has_eval_save_to_disk": True},
    )
    assert "--sh-degree" in cmd_v030 and "3" in cmd_v030 and "--splat-mode" not in cmd_v030
    c1_mip = resolve_local_brush_preset("local_exp1_lidar_ssim_sh3", overrides={"steps": 6000, "mip_splatting": True})
    cmd_future = build_brush_cli_args(
        Path("/tmp/brush_bin/brush_app"),
        tmp_path / "stage",
        tmp_path / "out",
        c1_mip,
        {"has_splat_mode": True, "has_ssim_weight": True, "has_match_alpha_weight": True, "has_eval_save_to_disk": True},
    )
    assert "--splat-mode" in cmd_future and "mip" in cmd_future

    parsed = parse_brush_eval_logs("step 5000 | Eval PSNR: 24.18 dB, SSIM: 0.8123\nstep 7000 | Eval PSNR: 25.44, SSIM: 0.841")
    assert parsed["psnr_db"] == pytest.approx(25.44) and parsed["ssim"] == pytest.approx(0.841)

    # Minimal synthetic COLMAP text dataset + staging test (including B1 split-offset mismatch guard)
    data_dir = tmp_path / "square_50m"
    (data_dir / "sparse" / "0").mkdir(parents=True)
    (data_dir / "images").mkdir(parents=True)
    (data_dir / "sparse" / "0" / "cameras.txt").write_text("1 SIMPLE_PINHOLE 64 48 60.0 32.0 24.0\n", encoding="utf-8")
    (data_dir / "sparse" / "0" / "images.txt").write_text(
        "1 1 0 0 0 0 0 0 1 0000.png\n\n2 1 0 0 0 1 0 0 1 0001.png\n\n", encoding="utf-8"
    )
    write_colmap_points3d_txt(
        data_dir / "sparse" / "0" / "points3D.txt",
        np.array([[0.0, 1.0, 5.0], [1.0, 1.0, 5.0]], dtype=np.float32),
        np.array([[0.5, 0.5, 0.5], [0.6, 0.4, 0.3]], dtype=np.float32),
    )
    for fn in ("0000.png", "0001.png"):
        (data_dir / "images" / fn).write_bytes(b"")
    loaded_sp = load_colmap_sparse(data_dir / "sparse")
    assert len(loaded_sp["images"]) == 2 and len(loaded_sp["points_xyz"]) == 2

    # Stage local_exp0 (symlink path) + B6 missing LiDAR guard on local_exp1_lidar_ssim_sh3
    st_info = stage_brush_dataset(data_dir, tmp_path / "stage_exp0", c0)
    assert st_info["num_images"] == 2 and (tmp_path / "stage_exp0" / "sparse" / "0" / "points3D.txt").exists()
    with pytest.raises(FileNotFoundError, match="lidar_50m.ply"):
        stage_brush_dataset(data_dir, tmp_path / "stage_exp1_fail", c1)

    # Verify COLMAP binary reader too
    bin_dir = tmp_path / "sparse_bin" / "0"
    bin_dir.mkdir(parents=True)
    with (bin_dir / "cameras.bin").open("wb") as f:
        f.write(struct.pack("<Q", 1))
        f.write(struct.pack("<iiQQ", 1, 0, 64, 48))
        f.write(struct.pack("<3d", 60.0, 32.0, 24.0))
    with (bin_dir / "images.bin").open("wb") as f:
        f.write(struct.pack("<Q", 1))
        f.write(struct.pack("<i4d3di", 1, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1))
        f.write(b"0000.png\x00")
        f.write(struct.pack("<Q", 1))
        f.write(struct.pack("<ddq", 10.5, 12.5, 1))
    with (bin_dir / "points3D.bin").open("wb") as f:
        f.write(struct.pack("<Q", 1))
        f.write(struct.pack("<QdddBBBdQ", 1, 0.0, 1.0, 5.0, 128, 128, 128, 0.1, 0))
    loaded_bin = load_colmap_sparse(tmp_path / "sparse_bin")
    assert len(loaded_bin["images"]) == 1 and loaded_bin["images"][0]["obs_xy"].shape == (1, 2)

    # Standardized `metrics.json` scorecard verification (unified B5/B6 schema)
    card = build_metrics_scorecard(
        exp_id="local_exp1_lidar_ssim_sh3",
        title="Local Exp 1",
        exp_preset="local_exp1_lidar_ssim_sh3",
        splat_url="/experiments/local_exp1_lidar_ssim_sh3/model.spz",
        fmt="spz",
        gaussians=125_000,
        spz_bytes=4_500_000,
        ply_bytes=12_345_678,
        train_sec=142.5,
        heldout_psnr_db=24.85,
        heldout_ssim=0.8312,
        heldout_lpips=0.214,
        heldout_sky_alpha=0.008,
        lidar_ground_rmse_m=0.042,
        lidar_ground_p90_m=0.14,
        lidar_ground_fitness=0.96,
        lidar_building_rmse_m=0.215,
        lidar_building_p90_m=0.72,
        lidar_building_fitness=0.82,
        lod2_facade_rmse_m=0.195,
        lod2_facade_p90_m=0.65,
        lod2_facade_fitness=0.85,
        estimated_scale_ratio=1.003,
        lidar_init_used=True,
        config={"sh_degree": 3, "spz_antialiased_flag": False},
    )
    m_path = write_metrics_json(tmp_path / "exp_out", card)
    parsed_card = json.loads(m_path.read_text(encoding="utf-8"))
    required_keys = (
        "id",
        "title",
        "exp_preset",
        "splat_url",
        "format",
        "up_axis",
        "gaussians",
        "spz_bytes",
        "train_sec",
        "heldout_psnr_db",
        "heldout_ssim",
        "heldout_lpips",
        "heldout_sky_alpha",
        "lidar_ground_rmse_m",
        "lidar_ground_p90_m",
        "lidar_ground_fitness",
        "lidar_building_rmse_m",
        "lidar_building_p90_m",
        "lidar_building_fitness",
        "lod2_facade_rmse_m",
        "lod2_facade_p90_m",
        "lod2_facade_fitness",
        "estimated_scale_ratio",
        "lidar_init_used",
        "geometry_eval_note",
        "config",
        "metrics",
    )
    for k in required_keys:
        assert k in parsed_card, f"Missing required metrics.json key: {k}"
    assert parsed_card["up_axis"] == "enu_yup_rhs"
    assert parsed_card["lidar_init_used"] is True and "circular" in parsed_card["geometry_eval_note"].lower()
    assert parsed_card["metrics"]["heldout_psnr_db"] == pytest.approx(24.85)
    assert parsed_card["metrics"]["lidar_building_rmse_m"] == pytest.approx(0.215)
    assert parsed_card["metrics"]["lod2_facade_rmse_m"] == pytest.approx(0.195)
