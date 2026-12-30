"""Offline + CPU Torch/OpenCV unit tests for Colab v1.6 photoreal 3DGS quality upgrades:
1. Block-extrema sky mask sparing 1-2 px winter branches/wires at 2048 px across all phase offsets (B1),
2. Geometric SfM sky veto protecting pale smooth facades touching the top border + SKY_ALPHA_WEIGHT==0 off switch (B2 + Rec 1),
3. SIMPLE_RADIAL calibration with COLMAP +0.5 pixel centers, sanity fallback, and shared undistort_frame_and_masks (Rec 2 + Rec 6),
4. Shipped PyTorch compute_v16_loss_torch and cv2.remap parity, zero masked-pixel gradient, and empty-mask finite loss/grads (B3),
5. Tuned DefaultStrategy densification config & soft cap telemetry (Rec 3 + Rec 4),
6. Notebook Cell 0/1/2 wiring + AST static undefined-name scope verification (Rec 7).
"""
from __future__ import annotations

import ast
import builtins
import json
import re
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK_PATH = ROOT / "colab" / "phone_to_spz_contributor.ipynb"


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
            exec(compile(src[start:end], "colab_pure_helpers_v16", "exec"), ns)
            return ns
    raise AssertionError("PURE_HELPERS block not found in Colab notebook")


def _make_synthetic_street_scene(h: int = 180, w: int = 240, *, overcast: bool = True) -> np.ndarray:
    """Create a synthetic street scene: top smooth sky, textured brick facade, thin winter branch, bright lower road patch."""
    img = np.zeros((h, w, 3), dtype=np.uint8)
    if overcast:
        img[:65, :, :] = (212, 218, 226)
    else:
        img[:65, :, :] = (108, 156, 228)

    img[65:125, :, :] = (162, 138, 118)
    for y in range(72, 120, 12):
        for x in range(10, w - 10, 16):
            img[y : y + 6, x : x + 8, :] = (45, 50, 62)

    # Disconnected bright plaster wall panel below skyline
    img[75:110, 170:220, :] = (228, 230, 234)
    # Lower road with bright glare patch
    img[125:, :, :] = (95, 98, 104)
    img[140:175, 40:140, :] = (225, 228, 232)
    # Thin dark winter tree branch protruding into upper sky
    img[22:65, 118:122, :] = (38, 34, 30)
    return img


def test_estimate_sky_mask_top_connected_spares_branches_facades_and_dynamic_masks() -> None:
    ns = _load_colab_helpers()
    estimate_sky_mask = ns["estimate_sky_mask"]

    for overcast in (True, False):
        img = _make_synthetic_street_scene(180, 240, overcast=overcast)
        dyn_keep = np.full((180, 240), 255, dtype=np.uint8)
        dyn_keep[0:50, 20:55] = 0

        sky_u8, info = estimate_sky_mask(img, dyn_keep_u8=dyn_keep, max_sky_y_frac=0.65, erode_px=5, max_work_dim=512)
        assert sky_u8.shape == (180, 240) and sky_u8.dtype == np.uint8
        assert set(np.unique(sky_u8)).issubset({0, 255})
        assert info["top_border_connected"] is True
        assert 0.15 < info["sky_pixel_frac"] < 0.45

        # Top/left/right sky frame edges preserved (no edge erosion floater strip)
        assert sky_u8[5, 2] == 255
        assert sky_u8[5, 237] == 255
        assert sky_u8[20, 80] == 255
        assert sky_u8[20, 180] == 255

        # Dynamic privacy mask ALWAYS takes precedence
        assert np.all(sky_u8[dyn_keep == 0] == 0)
        # Thin winter branch + erosion buffer spared
        assert np.all(sky_u8[20:65, 115:125] == 0)
        # Roofline edge buffer spared
        assert np.all(sky_u8[61:65, :] == 0)
        # Facade, bright disconnected plaster wall, and bright lower road never tagged as sky
        assert np.all(sky_u8[65:, :] == 0)


def test_estimate_sky_mask_2048px_spares_1px_and_2px_branches_at_every_phase_offset() -> None:
    """Regression test for B1: block-extrema pooling must preserve 1-2 px vertical/horizontal dark lines at every offset mod ds."""
    ns = _load_colab_helpers()
    estimate_sky_mask = ns["estimate_sky_mask"]

    h, w = 1152, 2048  # Exact production 2048 px 16:9 frame (ds = 4 at default max_work_dim = 512)
    img = np.full((h, w, 3), (120, 112, 104), dtype=np.uint8)
    img[:520, :, :] = (214, 220, 228)  # Smooth overcast upper sky

    # Place 1-px and 2-px vertical dark branches/poles at EVERY phase offset 0, 1, 2, 3 mod 4
    v_lines_1px = [400, 501, 602, 703]  # offsets 0, 1, 2, 3 mod 4
    v_lines_2px = [(900, 902), (1001, 1003), (1102, 1104), (1203, 1205)]
    for col in v_lines_1px:
        img[80:520, col, :] = (32, 30, 28)
    for c0, c1 in v_lines_2px:
        img[80:520, c0:c1, :] = (32, 30, 28)

    # Place 1-px and 2-px horizontal overhead tram/street wires at EVERY phase offset 0, 1, 2, 3 mod 4
    h_lines_1px = [120, 181, 242, 303]  # offsets 0, 1, 2, 3 mod 4
    h_lines_2px = [(360, 362), (401, 403), (442, 444), (483, 485)]
    for row in h_lines_1px:
        img[row, 100:1900, :] = (30, 28, 28)
    for r0, r1 in h_lines_2px:
        img[r0:r1, 100:1900, :] = (30, 28, 28)

    sky_u8, info = estimate_sky_mask(img, max_sky_y_frac=0.65, erode_px=5, max_work_dim=512)
    assert info["downsample_factor"] == 4
    assert info["top_border_connected"] is True

    # Open sky patches well away from wires/branches ARE still detected
    assert sky_u8[30, 200] == 255
    assert sky_u8[30, 1700] == 255
    assert sky_u8[210, 1600] == 255

    # ZERO pixels of any 1-px or 2-px vertical branch/pole at ANY phase offset may be tagged as sky
    for col in v_lines_1px:
        assert np.all(sky_u8[80:520, col] == 0), f"1-px vertical line at col={col} (mod4={col%4}) was tagged as sky!"
    for c0, c1 in v_lines_2px:
        assert np.all(sky_u8[80:520, c0:c1] == 0), f"2-px vertical line at cols {c0}:{c1} was tagged as sky!"

    # ZERO pixels of any 1-px or 2-px horizontal wire at ANY phase offset may be tagged as sky
    for row in h_lines_1px:
        assert np.all(sky_u8[row, 100:1900] == 0), f"1-px horizontal wire at row={row} (mod4={row%4}) was tagged as sky!"
    for r0, r1 in h_lines_2px:
        assert np.all(sky_u8[r0:r1, 100:1900] == 0), f"2-px horizontal wire at rows {r0}:{r1} was tagged as sky!"

    # All-dark frame & validation checks
    dark = np.full((64, 64, 3), 24, dtype=np.uint8)
    sky_dark, dark_info = estimate_sky_mask(dark)
    assert np.all(sky_dark == 0) and dark_info["top_border_connected"] is False
    with pytest.raises(ValueError, match="RGB"):
        estimate_sky_mask(np.zeros((32, 32), dtype=np.uint8))
    with pytest.raises(ValueError, match="dyn_keep_u8"):
        estimate_sky_mask(dark, dyn_keep_u8=np.zeros((32, 32), dtype=np.uint8))
    with pytest.raises(ValueError, match="max_sky_y_frac"):
        estimate_sky_mask(dark, max_sky_y_frac=0.01)


def test_sfm_geometric_sky_veto_protects_pale_facade_touching_top_border() -> None:
    """Regression test for B2: pale white/grey plaster facade touching row 0 with enclosed windows is vetoed via SfM points while adjacent true sky stays intact."""
    ns = _load_colab_helpers()
    estimate_sky_mask = ns["estimate_sky_mask"]
    veto_fn = ns["veto_sky_mask_with_sfm_points"]

    h, w = 240, 320
    img = np.full((h, w, 3), (110, 106, 100), dtype=np.uint8)

    # Left half (cols 0..135, rows 0..160): smooth pale plaster facade running past row 0, with two dark windows enclosed inside it
    img[:160, :135, :] = (228, 230, 234)
    img[40:75, 25:55, :] = (40, 44, 52)
    img[40:75, 78:108, :] = (40, 44, 52)
    # Dark vertical drainpipe / building edge separating the pale facade from the open street sky on the right
    img[:160, 135:148, :] = (58, 52, 46)

    # Right half (cols 148..320, rows 0..110): genuine smooth overcast sky above a lower dark roofline (rows 110..240)
    img[:110, 148:, :] = (212, 218, 226)

    raw_sky, _ = estimate_sky_mask(img, max_sky_y_frac=0.65, erode_px=5, max_work_dim=512)
    # Confirm raw pixel-only classifier DID tag the pale top-reaching facade (reproducing B2!)
    assert raw_sky[12, 60] == 255
    assert raw_sky[20, 240] == 255

    # Triangulated SfM observations:
    # - Window corners inside the hole-filled pale plaster facade component
    # - Roofline corners at row 110 below genuine sky (eroded sky ends <= row 105, so >= 5 px clearance from obs_dilate_px=2)
    # - One stray outlier point in genuine sky (< min_obs_to_veto=2) must NOT veto genuine sky
    sfm_obs_xy = np.array(
        [
            [26.5, 41.5],  # Enclosed window corner #1 on pale facade
            [53.5, 73.5],  # Enclosed window corner #2 on pale facade
            [80.5, 42.5],  # Enclosed window corner #3 on pale facade
            [180.5, 111.5],  # Lower building roofline below genuine sky
            [240.5, 112.5],  # Lower building roofline below genuine sky
            [290.5, 111.5],  # Lower building roofline below genuine sky
            [220.5, 25.5],  # Single stray outlier in genuine sky (< min_obs_to_veto=2)
        ],
        dtype=np.float64,
    )

    vetoed_sky, v_info = veto_fn(raw_sky, sfm_obs_xy, min_obs_to_veto=2, obs_dilate_px=2)
    assert v_info["vetoed_components"] == 1
    assert v_info["kept_components"] == 1
    assert v_info["vetoed_pixels"] > 2000

    # Pale plaster facade touching row 0 is COMPLETELY vetoed (0 sky pixels!)
    assert np.all(vetoed_sky[:, :135] == 0)
    # Genuine sky on the right remains intact!
    assert vetoed_sky[20, 240] == 255
    assert vetoed_sky[60, 280] == 255

    # Empty obs array keeps sky intact cleanly
    kept_sky, k_info = veto_fn(raw_sky, np.empty((0, 2), dtype=np.float64))
    assert np.array_equal(kept_sky, raw_sky) and k_info["vetoed_components"] == 0


def test_simple_radial_undistortion_colmap_half_pixel_centers_fallback_and_sky_off_switch() -> None:
    ns = _load_colab_helpers()
    compute_maps = ns["compute_simple_radial_undistort_maps"]
    undistort_fn = ns["undistort_frame_and_masks"]

    w, h = 160, 120
    fx, cx, cy = 140.0, 80.0, 60.0

    # 1. SIMPLE_PINHOLE -> exact identity
    id_info = compute_maps(w, h, "SIMPLE_PINHOLE", [fx, cx, cy])
    assert id_info["undistortion_applied"] is False
    assert id_info["valid_pixel_frac"] == 1.0
    assert np.allclose(id_info["K_new"], [[fx, 0.0, cx], [0.0, fx, cy], [0.0, 0.0, 1.0]])

    # 2. COLMAP +0.5 pixel-center exactness check for SIMPLE_RADIAL (Rec 2)
    k1_chk = -0.10
    chk_info = compute_maps(w, h, "SIMPLE_RADIAL", [fx, cx, cy, k1_chk])
    # Pixel (col=10, row=20) has COLMAP center (10.5, 20.5)
    u0, v0 = (10.5 - cx) / fx, (20.5 - cy) / fx
    r2_0 = u0 * u0 + v0 * v0
    exp_mx = fx * u0 * (1.0 + k1_chk * r2_0) + cx - 0.5
    exp_my = fx * v0 * (1.0 + k1_chk * r2_0) + cy - 0.5
    assert chk_info["map_x"][20, 10] == pytest.approx(exp_mx, abs=1e-4)
    assert chk_info["map_y"][20, 10] == pytest.approx(exp_my, abs=1e-4)

    # 3. Barrel (k1 < 0) and pincushion (k1 > 0) geometric recovery + mask alignment + sky_enabled off switch (Rec 1)
    xs = np.arange(w, dtype=np.float64)
    ys = np.arange(h, dtype=np.float64)
    gx, gy = np.meshgrid(xs, ys)

    for k1 in (-0.12, 0.14):
        u_info = compute_maps(w, h, "SIMPLE_RADIAL", [fx, cx, cy, k1])
        assert u_info["undistortion_applied"] is True

        if k1 > 0:
            assert u_info["valid_u8"][0, 0] == 0
            assert 0.70 <= u_info["valid_pixel_frac"] < 1.0
        else:
            assert u_info["valid_pixel_frac"] == 1.0

        # Invert COLMAP +0.5 radial distortion on source grid to synthesize exact distorted frame
        ud = (gx + 0.5 - cx) / fx
        vd = (gy + 0.5 - cy) / fx
        rd = np.hypot(ud, vd)
        ru = rd.copy()
        for _ in range(12):
            f_val = ru * (1.0 + k1 * ru * ru) - rd
            df_val = np.maximum(1.0 + 3.0 * k1 * ru * ru, 0.15)
            ru = np.maximum(ru - f_val / df_val, 0.0)
        scale = np.where(rd > 1e-12, ru / np.maximum(rd, 1e-12), 1.0)
        xu_at_src = cx + fx * ud * scale - 0.5
        yu_at_src = cy + fx * vd * scale - 0.5

        src_rgb = np.zeros((h, w, 3), dtype=np.uint8)
        src_rgb[:, :, 0] = np.clip(np.rint(255.0 * xu_at_src / (w - 1)), 0, 255).astype(np.uint8)
        src_rgb[:, :, 1] = np.clip(np.rint(255.0 * yu_at_src / (h - 1)), 0, 255).astype(np.uint8)
        src_rgb[:, :, 2] = 128

        src_dyn = np.where((xu_at_src >= 60.0) & (xu_at_src <= 95.0) & (yu_at_src >= 45.0) & (yu_at_src <= 85.0), 0, 255).astype(np.uint8)
        src_sky = np.where(yu_at_src < 28.0, 255, 0).astype(np.uint8)
        src_rgb[src_dyn == 0] = (128, 128, 128)

        out = undistort_fn(src_rgb, src_dyn, src_sky, u_info, sky_enabled=True, cv2_mod=None)
        valid_b = out["valid_undist_u8"] > 127
        recon_b = out["recon_u8"] > 127
        dyn_b = out["dyn_keep_u8"] > 127
        sky_b = out["sky_u8"] > 127

        assert np.array_equal(recon_b, dyn_b & (~sky_b))
        assert np.all(~dyn_b[~valid_b])
        assert np.all(~sky_b[~dyn_b])
        assert np.all(out["rgb_u8"][~valid_b] == 0)

        exp_r = 255.0 * gx / (w - 1)
        exp_g = 255.0 * gy / (h - 1)
        interior_check = recon_b & (gx >= 15) & (gx <= w - 16) & (gy >= 32) & (gy <= h - 16)
        assert interior_check.sum() > 2000
        assert float(np.abs(out["rgb_u8"][:, :, 0].astype(np.float64) - exp_r)[interior_check].mean()) < 1.0
        assert float(np.abs(out["rgb_u8"][:, :, 1].astype(np.float64) - exp_g)[interior_check].mean()) < 1.0
        assert np.all(out["dyn_keep_u8"][50:80, 65:90] == 0)
        assert np.all(out["sky_u8"][10:22, 60:100] == 255)

        # Rec 1 true off switch: sky_enabled=False returns ALL sky pixels to recon_u8!
        out_nosky = undistort_fn(src_rgb, src_dyn, src_sky, u_info, sky_enabled=False, cv2_mod=None)
        assert np.all(out_nosky["sky_u8"] == 0)
        assert np.array_equal(out_nosky["recon_u8"], out_nosky["dyn_keep_u8"])

    # 4. B4 fail-closed calibration sanity guard: rejected radial calibration MUST raise ValueError
    # so radial poses/points can never proceed into training or export with inconsistent identity pinhole maps
    with pytest.raises(ValueError, match="CAMERA_MODEL='SIMPLE_PINHOLE'"):
        compute_maps(w, h, "SIMPLE_RADIAL", [fx, cx, cy, -0.60])

    with pytest.raises(ValueError, match="retained only.*CAMERA_MODEL='SIMPLE_PINHOLE'"):
        compute_maps(w, h, "SIMPLE_RADIAL", [60.0, cx, cy, 0.30])

    # 5. Monotonicity guard directly (with sanity threshold raised) blocks fold-back wraparound
    extreme = compute_maps(w, h, "SIMPLE_RADIAL", [fx, cx, cy, -0.95], max_abs_k1=2.0, min_valid_pixel_frac=0.0)
    assert extreme["undistortion_applied"] is True
    assert extreme["valid_u8"][0, 0] == 0 and extreme["valid_u8"][h // 2, w // 2] == 255

    with pytest.raises(ValueError, match="Unsupported"):
        compute_maps(w, h, "OPENCV_FISHEYE", [fx, fx, cx, cy, 0.0, 0.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="4 params"):
        compute_maps(w, h, "SIMPLE_RADIAL", [fx, cx, cy])
    with pytest.raises(ValueError, match="Focal length"):
        compute_maps(w, h, "SIMPLE_RADIAL", [0.0, cx, cy, -0.05])
    with pytest.raises(ValueError, match="Non-finite"):
        compute_maps(w, h, "SIMPLE_RADIAL", [fx, cx, cy, float("nan")])


def test_v16_loss_components_sign_direction_mask_isolation_and_sky_alpha() -> None:
    ns = _load_colab_helpers()
    loss_fn = ns["compute_v16_loss_components_np"]

    rng = np.random.default_rng(123)
    h, w = 64, 80
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    gt = np.clip(
        np.stack(
            [
                0.2 + 0.5 * (xx / w) + 0.1 * np.sin(xx * 0.4),
                0.25 + 0.4 * (yy / h) + 0.1 * np.cos(yy * 0.35),
                0.3 + 0.3 * ((xx + yy) / (w + h)),
            ],
            axis=-1,
        ),
        0.0,
        1.0,
    )
    sky_mask = np.zeros((h, w), dtype=np.float32)
    sky_mask[:18, :] = 1.0
    dyn_excl = np.zeros((h, w), dtype=bool)
    dyn_excl[25:45, 30:55] = True
    recon_mask = ((sky_mask < 0.5) & (~dyn_excl)).astype(np.float32)
    alpha_zero_sky = np.where(sky_mask > 0.5, 0.0, 0.95).astype(np.float32)

    exact = loss_fn(gt, alpha_zero_sky, gt, recon_mask, sky_mask, ssim_weight=0.2, sky_alpha_weight=0.05)
    assert exact["total_loss"] == pytest.approx(0.0, abs=1e-9)
    assert exact["ssim"] == pytest.approx(1.0, abs=1e-9)
    assert exact["ssim_loss"] == pytest.approx(0.0, abs=1e-9)

    pred_mild = np.clip(gt + rng.normal(0.0, 0.04, size=gt.shape), 0.0, 1.0)
    pred_heavy = np.clip(gt + rng.normal(0.0, 0.16, size=gt.shape), 0.0, 1.0)
    m_mild = loss_fn(pred_mild, alpha_zero_sky, gt, recon_mask, sky_mask, ssim_weight=0.2, sky_alpha_weight=0.05)
    m_heavy = loss_fn(pred_heavy, alpha_zero_sky, gt, recon_mask, sky_mask, ssim_weight=0.2, sky_alpha_weight=0.05)
    assert 0.0 < m_mild["ssim_loss"] < m_heavy["ssim_loss"] < 1.0
    assert 0.0 < m_mild["total_loss"] < m_heavy["total_loss"]
    assert m_mild["ssim_loss"] == pytest.approx(1.0 - m_mild["ssim"], abs=1e-9)

    pred_corrupt_masked = pred_mild.copy()
    pred_corrupt_masked[recon_mask < 0.5] = 1.0 - pred_corrupt_masked[recon_mask < 0.5]
    m_corrupt = loss_fn(pred_corrupt_masked, alpha_zero_sky, gt, recon_mask, sky_mask, ssim_weight=0.2, sky_alpha_weight=0.05)
    assert m_corrupt["total_loss"] == pytest.approx(m_mild["total_loss"], abs=1e-9)

    alpha_leaky_sky = alpha_zero_sky.copy()
    alpha_leaky_sky[sky_mask > 0.5] = 0.40
    m_leaky = loss_fn(pred_mild, alpha_leaky_sky, gt, recon_mask, sky_mask, ssim_weight=0.2, sky_alpha_weight=0.05)
    assert m_leaky["sky_alpha_mean"] == pytest.approx(0.40, abs=1e-6)
    assert m_leaky["total_loss"] == pytest.approx(m_mild["total_loss"] + 0.05 * 0.40, abs=1e-9)

    empty = np.zeros((h, w), dtype=np.float32)
    m_empty_all = loss_fn(pred_mild, alpha_leaky_sky, gt, empty, empty)
    assert all(np.isfinite(v) for v in m_empty_all.values()) and m_empty_all["total_loss"] == 0.0


def test_shipped_torch_loss_parity_zero_masked_gradients_and_empty_masks() -> None:
    """Regression test for B3: exercises the EXACT shipped compute_v16_loss_torch called by Cell 2 on CPU PyTorch."""
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F

    ns = _load_colab_helpers()
    build_kernels = ns["build_gaussian_ssim_kernels_torch"]
    loss_torch_fn = ns["compute_v16_loss_torch"]
    loss_np_fn = ns["compute_v16_loss_components_np"]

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

    kernels = build_kernels(torch.device("cpu"), kernel_size=11, sigma=1.5, torch_mod=torch)
    pred_t = torch.tensor(pred_np, dtype=torch.float32, requires_grad=True)
    alpha_t = torch.tensor(alpha_np, dtype=torch.float32, requires_grad=True)
    gt_t = torch.tensor(gt_np, dtype=torch.float32)
    recon_t = torch.tensor(recon_np, dtype=torch.float32)
    sky_t = torch.tensor(sky_np, dtype=torch.float32)

    total_t, l1_t, mse_t, ssim_loss_t, sky_loss_t = loss_torch_fn(
        pred_t, alpha_t, gt_t, recon_t, sky_t, kernels, ssim_weight=0.2, sky_alpha_weight=0.05, torch_mod=torch, F_mod=F
    )
    ref = loss_np_fn(pred_np, alpha_np, gt_np, recon_np, sky_np, ssim_weight=0.2, sky_alpha_weight=0.05)

    # 1. Exact numerical parity between shipped PyTorch helper and NumPy reference
    assert float(total_t.item()) == pytest.approx(ref["total_loss"], abs=1e-5)
    assert float(l1_t.item()) == pytest.approx(ref["l1_loss"], abs=1e-5)
    assert float(ssim_loss_t.item()) == pytest.approx(ref["ssim_loss"], abs=1e-5)
    assert float(sky_loss_t.item()) == pytest.approx(ref["sky_alpha_mean"], abs=1e-5)
    assert float(mse_t.item()) > 0.0

    # 2. Backward pass: STRICTLY ZERO gradient on masked-out dynamic/sky pixels & non-sky alpha pixels
    total_t.backward()
    assert pred_t.grad is not None and alpha_t.grad is not None
    assert torch.isfinite(pred_t.grad).all() and torch.isfinite(alpha_t.grad).all()
    assert float(pred_t.grad[recon_t < 0.5].abs().max().item()) == 0.0
    assert float(pred_t.grad[recon_t > 0.5].abs().mean().item()) > 0.0
    assert float(alpha_t.grad[sky_t < 0.5].abs().max().item()) == 0.0
    assert float(alpha_t.grad[sky_t > 0.5].min().item()) > 0.0

    # 3. Empty recon_mask & empty sky_mask: finite zero loss AND finite zero gradients (no NaN, no grad error)
    for r_mask, s_mask in (
        (np.zeros((h, w), dtype=np.float32), np.zeros((h, w), dtype=np.float32)),
        (np.zeros((h, w), dtype=np.float32), sky_np),
        (recon_np, np.zeros((h, w), dtype=np.float32)),
    ):
        p_e = torch.tensor(pred_np, dtype=torch.float32, requires_grad=True)
        a_e = torch.tensor(alpha_np, dtype=torch.float32, requires_grad=True)
        tot_e, _, _, _, _ = loss_torch_fn(
            p_e, a_e, gt_t, torch.tensor(r_mask), torch.tensor(s_mask), kernels, ssim_weight=0.2, sky_alpha_weight=0.05, torch_mod=torch, F_mod=F
        )
        assert torch.isfinite(tot_e).all()
        tot_e.backward()
        assert torch.isfinite(p_e.grad).all() and torch.isfinite(a_e.grad).all()
        if r_mask.sum() == 0:
            assert float(p_e.grad.abs().max().item()) == 0.0
        if s_mask.sum() == 0:
            assert float(a_e.grad.abs().max().item()) == 0.0


def test_shipped_cv2_undistort_parity_with_scipy_reference() -> None:
    """Regression test for B3: exercises the EXACT shipped undistort_frame_and_masks(..., cv2_mod=cv2) called by Cell 2."""
    cv2 = pytest.importorskip("cv2")
    ns = _load_colab_helpers()
    compute_maps = ns["compute_simple_radial_undistort_maps"]
    undistort_fn = ns["undistort_frame_and_masks"]

    w, h = 160, 120
    img = _make_synthetic_street_scene(h, w, overcast=True)
    dyn = np.full((h, w), 255, dtype=np.uint8)
    dyn[50:90, 60:100] = 0
    img[dyn == 0] = (128, 128, 128)
    sky = np.zeros((h, w), dtype=np.uint8)
    sky[:45, :] = 255

    for k1 in (-0.11, 0.13):
        u_info = compute_maps(w, h, "SIMPLE_RADIAL", [140.0, 80.0, 60.0, k1])
        out_cv2 = undistort_fn(img, dyn, sky, u_info, sky_enabled=True, cv2_mod=cv2)
        out_np = undistort_fn(img, dyn, sky, u_info, sky_enabled=True, cv2_mod=None)

        # RGB values match within 1-2 uint8 rounding levels (OpenCV fixed-point vs SciPy float bilinear)
        valid_b = out_cv2["valid_undist_u8"] > 127
        diff = np.abs(out_cv2["rgb_u8"].astype(np.int16) - out_np["rgb_u8"].astype(np.int16))
        assert float(diff[valid_b].mean()) < 1.5
        assert np.all(out_cv2["rgb_u8"][~valid_b] == 0)

        # Masks agree on >99% of pixels and satisfy exact algebra invariants
        assert float((out_cv2["dyn_keep_u8"] == out_np["dyn_keep_u8"]).mean()) > 0.99
        assert float((out_cv2["sky_u8"] == out_np["sky_u8"]).mean()) > 0.99
        assert np.array_equal(
            out_cv2["recon_u8"] > 127,
            (out_cv2["dyn_keep_u8"] > 127) & (out_cv2["sky_u8"] == 0),
        )

        # sky_enabled=False returns all sky pixels to recon_u8 on cv2 path too
        out_cv2_off = undistort_fn(img, dyn, sky, u_info, sky_enabled=False, cv2_mod=cv2)
        assert np.all(out_cv2_off["sky_u8"] == 0)
        assert np.array_equal(out_cv2_off["recon_u8"], out_cv2_off["dyn_keep_u8"])


def test_b5_exact_zero_masked_source_contribution_fractional_counterexample() -> None:
    """Regression test for B5: deterministic (1/32, 5/32) = 5/1024 and (1/32, 1/32) = 1/1024 fractional counterexamples
    MUST be excluded from dyn_keep_u8, recon_u8, and sky_u8 on SciPy and (when installed) OpenCV paths."""
    ns = _load_colab_helpers()
    undistort_fn = ns["undistort_frame_and_masks"]

    try:
        import cv2 as cv2_mod
    except ImportError:
        cv2_mod = None

    h, w = 8, 8
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    # Single masked gray source pixel at (row=2, col=2) and single non-sky source pixel at (row=5, col=5)
    dyn = np.full((h, w), 255, dtype=np.uint8)
    dyn[2, 2] = 0
    rgb[2, 2] = (128, 128, 128)

    sky = np.full((h, w), 255, dtype=np.uint8)
    sky[5, 5] = 0

    for dx, dy in ((1.0 / 32.0, 5.0 / 32.0), (1.0 / 32.0, 1.0 / 32.0)):
        # Output pixel (1, 1) samples source (x=1+dx, y=1+dy): bottom-right neighbor (2, 2) has weight dx*dy (5/1024 or 1/1024)
        # Output pixel (4, 4) samples source (x=4+dx, y=4+dy): bottom-right neighbor (5, 5) is non-sky with weight dx*dy
        gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        map_x = gx.copy()
        map_y = gy.copy()
        map_x[1, 1] = np.float32(1.0 + dx)
        map_y[1, 1] = np.float32(1.0 + dy)
        map_x[4, 4] = np.float32(4.0 + dx)
        map_y[4, 4] = np.float32(4.0 + dy)
        u_info = {
            "map_x": map_x,
            "map_y": map_y,
            "valid_u8": np.full((h, w), 255, dtype=np.uint8),
            "undistortion_applied": True,
        }

        backends = [None, cv2_mod] if cv2_mod is not None else [None]
        for backend in backends:
            out = undistort_fn(rgb, dyn, sky, u_info, sky_enabled=True, cv2_mod=backend)
            # Counterexample pixel (1, 1) touches masked gray pixel (2, 2) with weight dx*dy -> MUST be excluded!
            assert out["dyn_keep_u8"][1, 1] == 0, f"backend={backend} accepted masked-source weight {dx*dy}"
            assert out["recon_u8"][1, 1] == 0
            assert out["sky_u8"][1, 1] == 0
            # Counterexample pixel (4, 4) touches non-sky pixel (5, 5) with weight dx*dy -> MUST be excluded from sky!
            assert out["sky_u8"][4, 4] == 0, f"backend={backend} accepted non-sky weight {dx*dy} into sky_u8"
            assert out["dyn_keep_u8"][4, 4] == 255
            assert out["recon_u8"][4, 4] == 255
            # Clean interior pixel (0, 6) touching zero masked/non-sky pixels stays valid sky
            assert out["dyn_keep_u8"][0, 6] == 255
            assert out["sky_u8"][0, 6] == 255


def test_resolve_densification_config_presets_absgrad_and_bounds() -> None:
    ns = _load_colab_helpers()
    resolve_dens = ns["resolve_densification_config"]

    hq = resolve_dens(20000, scene_scale=40.0, preset_name="l4_hq", use_absgrad=True)
    assert hq["absgrad"] is True
    assert hq["grow_grad2d"] == pytest.approx(0.0004)
    assert hq["grow_scale3d"] == pytest.approx(0.0025)
    assert hq["prune_scale3d"] == pytest.approx(0.05)
    assert hq["reset_every"] == 3000
    assert hq["max_gaussians_cap"] == 1_200_000

    std = resolve_dens(10000, scene_scale=20.0, preset_name="l4_a100_hq", use_absgrad=True)
    assert std["grow_scale3d"] == pytest.approx(0.005)

    signed = resolve_dens(10000, scene_scale=20.0, preset_name="t4_fast", use_absgrad=False)
    assert signed["absgrad"] is False and signed["grow_grad2d"] == pytest.approx(0.0002)

    custom = resolve_dens(15000, scene_scale=30.0, preset_name="l4_hq", grow_scale3d_override=0.004)
    assert custom["grow_scale3d"] == pytest.approx(0.004)

    with pytest.raises(ValueError, match="iterations"):
        resolve_dens(50, scene_scale=10.0)
    with pytest.raises(ValueError, match="scene_scale"):
        resolve_dens(1000, scene_scale=0.0)
    with pytest.raises(ValueError, match="grow_scale3d_override"):
        resolve_dens(1000, scene_scale=10.0, grow_scale3d_override=0.5)
    with pytest.raises(ValueError, match="prune_scale3d"):
        resolve_dens(1000, scene_scale=10.0, prune_scale3d=0.0)
    with pytest.raises(ValueError, match="max_gaussians_cap"):
        resolve_dens(1000, scene_scale=10.0, max_gaussians_cap=500)


def test_colab_v16_notebook_contract_wiring_and_zero_undefined_names() -> None:
    """Verifies Cell 0/1/2 wiring AND runs a static AST scope check across combined Cell 1 + Cell 2 for undefined names (Rec 7)."""
    nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
    assert len(code_cells) == 2
    for idx, cell in enumerate(code_cells):
        assert cell.get("outputs") == []
        assert cell.get("execution_count") is None
        ast.parse("".join(cell["source"]), filename=f"colab_v16_cell_{idx}.py")

    cell0_md = "".join(nb["cells"][0]["source"])
    assert "v1.6" in cell0_md and "SIMPLE_RADIAL" in cell0_md and "1 - SSIM" in cell0_md
    assert "offline" in cell0_md.lower() and "soft growth pause" in cell0_md.lower()

    cell1 = "".join(code_cells[0]["source"])
    cell2 = "".join(code_cells[1]["source"])
    required_markers = (
        "CAMERA_MODEL = 'SIMPLE_RADIAL' #@param ['SIMPLE_RADIAL', 'SIMPLE_PINHOLE']",
        "SSIM_WEIGHT = 0.2 #@param {type:'number'}",
        "SKY_ALPHA_WEIGHT = 0.05 #@param {type:'number'}",
        "USE_ABSGRAD = True #@param {type:'boolean'}",
        "GROW_SCALE3D = 0.0 #@param {type:'number'}",
        "estimate_sky_mask(",
        "veto_sky_mask_with_sfm_points(",
        "compute_simple_radial_undistort_maps(",
        "undistort_frame_and_masks(",
        "build_gaussian_ssim_kernels_torch(",
        "compute_v16_loss_torch(",
        "resolve_densification_config(",
        "reader_opts.camera_model = CAMERA_MODEL",
        "absgrad=dens_cfg['absgrad']",
        "reset_every=dens_cfg['reset_every']",
        "grow_grad2d=dens_cfg['grow_grad2d']",
        "grow_scale3d=dens_cfg['grow_scale3d']",
        "prune_scale3d=dens_cfg['prune_scale3d']",
        "strategy.grow_grad2d = float('inf')",
        "rng.permutation(len(train_views))",
        "'heldout_eval_mask_domain':",
        "'sky_pixel_pct_std':",
        "'sky_vetoed_frames':",
        "'cap_first_hit_step':",
        "'ssim_kernels'",
    )
    for marker in required_markers:
        assert marker in cell2, f"Missing v1.6 marker in Cell 2: {marker!r}"

    # Verify Cell 2 delegates directly to Cell 1 helpers instead of keeping duplicate inline copies
    assert "def _compute_v16_loss_torch" not in cell2
    assert "cv2.remap(" not in cell2

    joined = "\n".join("".join(c["source"]) for c in nb["cells"])
    assert "1 - d_ssim" not in joined.lower() and "1.0 - d_ssim" not in joined.lower()
    assert not re.search(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", joined)

    # Static AST undefined-name check across combined Cell 1 + Cell 2 execution scope (Rec 7)
    combined_tree = ast.parse(cell1 + "\n\n" + cell2, filename="colab_combined.py")
    builtin_names = set(dir(builtins)) | {"__name__", "__file__"}

    def _collect_targets(node: ast.AST) -> set[str]:
        out: set[str] = set()
        if isinstance(node, ast.Name):
            out.add(node.id)
        elif isinstance(node, (ast.Tuple, ast.List)):
            for elt in node.elts:
                out |= _collect_targets(elt)
        elif isinstance(node, ast.Starred):
            out |= _collect_targets(node.value)
        return out

    def _collect_bound_in_block(stmts: list[ast.stmt]) -> set[str]:
        """Collect names bound in the current lexical scope only (never descending into nested def/class/lambda scopes)."""
        bound: set[str] = set()

        def _visit_stmt(st: ast.stmt) -> None:
            if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                bound.add(st.name)
                return
            if isinstance(st, ast.Import):
                for a in st.names:
                    bound.add(a.asname or a.name.split(".")[0])
                return
            if isinstance(st, ast.ImportFrom):
                for a in st.names:
                    bound.add(a.asname or a.name)
                return
            if isinstance(st, ast.Assign):
                for t in st.targets:
                    bound.update(_collect_targets(t))
                return
            if isinstance(st, (ast.AugAssign, ast.AnnAssign)):
                bound.update(_collect_targets(st.target))
                return
            if isinstance(st, (ast.For, ast.AsyncFor)):
                bound.update(_collect_targets(st.target))
                for child_st in st.body + st.orelse:
                    _visit_stmt(child_st)
                return
            if isinstance(st, (ast.If, ast.While)):
                for child_st in st.body + st.orelse:
                    _visit_stmt(child_st)
                return
            if isinstance(st, (ast.With, ast.AsyncWith)):
                for item in st.items:
                    if item.optional_vars is not None:
                        bound.update(_collect_targets(item.optional_vars))
                for child_st in st.body:
                    _visit_stmt(child_st)
                return
            if isinstance(st, ast.Try):
                for child_st in st.body + st.orelse + st.finalbody:
                    _visit_stmt(child_st)
                for h in st.handlers:
                    if h.name:
                        bound.add(h.name)
                    for child_st in h.body:
                        _visit_stmt(child_st)
                return

        for st in stmts:
            _visit_stmt(st)
        return bound

    module_bound = builtin_names | _collect_bound_in_block(combined_tree.body)
    undefined: list[tuple[int, str]] = []

    def _check_scope(node: ast.AST, visible: set[str]) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for d in node.args.defaults + [x for x in node.args.kw_defaults if x is not None]:
                _check_scope(d, visible)
            arg_names = {a.arg for a in node.args.posonlyargs + node.args.args + node.args.kwonlyargs}
            if node.args.vararg:
                arg_names.add(node.args.vararg.arg)
            if node.args.kwarg:
                arg_names.add(node.args.kwarg.arg)
            fn_visible = visible | arg_names | _collect_bound_in_block(node.body)
            for st in node.body:
                _check_scope(st, fn_visible)
            return
        if isinstance(node, ast.Lambda):
            arg_names = {a.arg for a in node.args.posonlyargs + node.args.args + node.args.kwonlyargs}
            if node.args.vararg:
                arg_names.add(node.args.vararg.arg)
            if node.args.kwarg:
                arg_names.add(node.args.kwarg.arg)
            _check_scope(node.body, visible | arg_names)
            return
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
            comp_vis = set(visible)
            for gen in node.generators:
                _check_scope(gen.iter, comp_vis)
                comp_vis |= _collect_targets(gen.target)
                for cond in gen.ifs:
                    _check_scope(cond, comp_vis)
            if isinstance(node, ast.DictComp):
                _check_scope(node.key, comp_vis)
                _check_scope(node.value, comp_vis)
            else:
                _check_scope(node.elt, comp_vis)
            return
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            if node.id not in visible:
                undefined.append((getattr(node, "lineno", 0), node.id))
            return
        for child in ast.iter_child_nodes(node):
            _check_scope(child, visible)

    for st in combined_tree.body:
        _check_scope(st, module_bound)
    assert undefined == [], f"Undefined names detected in Cell 1 + Cell 2: {undefined}"
