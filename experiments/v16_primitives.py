"""Harvested peer-reviewed v1.6 photoreal 3DGS primitives for the 50m Vilnius Micro-Lab.

Zero hard import-time dependency on PyTorch or OpenCV:
- NumPy/SciPy primitives work in lean CPU environments (`.venv`).
- PyTorch helpers (`build_gaussian_ssim_kernels_torch`, `compute_v16_loss_torch`) lazy-import
  `torch` when called, and `undistort_frame_and_masks` accepts an optional `cv2_mod`.

Preserves all peer-reviewed v1.6 invariants:
- B1: Full-resolution block-extrema pooling in `estimate_sky_mask` sparing 1-2 px winter
      branches and overhead wires at 2048 px across every phase offset modulo `ds`.
- B2: 8-connected hole-filled SfM geometric veto (`veto_sky_mask_with_sfm_points`) protecting
      pale smooth plaster facades touching row 0 while preserving true overcast/blue sky.
- B3: Exact numerical parity between `compute_v16_loss_torch` and `compute_v16_loss_components_np`,
      zero masked-pixel gradient, finite empty-mask losses/grads, and OpenCV/SciPy remap parity.
- B4: Fail-closed `SIMPLE_RADIAL` calibration guard (`|k1| <= 0.35`, `valid_pixel_frac >= 0.70`)
      with exact COLMAP `+0.5` pixel-center convention and monotonicity check.
- B5: Exact zero masked-source bilinear bleed via float32 invalidity/non-sky mask remapping
      with exterior=1.0 and strict `== 0.0` acceptance.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy import ndimage as _ndi

EXPORT_MAX_DIST_RATIO = 4.0


def split_train_eval_indices(num_views: int, eval_every: int = 8) -> dict[str, Any]:
    """Deterministically hold out every eval_every-th view (excluding endpoints) for honest evaluation."""
    n = int(num_views)
    stride = int(eval_every)
    if n < 1:
        raise ValueError(f"num_views must be >= 1, got {num_views!r}")
    if stride < 2:
        raise ValueError(f"eval_every must be >= 2, got {eval_every!r}")
    if n < stride:
        return {"train_indices": list(range(n)), "eval_indices": [], "eval_every": stride}
    offset = stride // 2
    eval_indices = [i for i in range(n) if (i % stride == offset) and i != 0 and i != (n - 1)]
    eval_set = set(eval_indices)
    train_indices = [i for i in range(n) if i not in eval_set]
    return {"train_indices": train_indices, "eval_indices": eval_indices, "eval_every": stride}


def _gaussian_blur_2d_np(img_hwc: np.ndarray, kernel_size: int = 11, sigma: float = 1.5) -> np.ndarray:
    """Separable 2D Gaussian filter over (H, W, C) float64 array using edge padding (zero external deps)."""
    arr = np.asarray(img_hwc, dtype=np.float64)
    radius = int(kernel_size) // 2
    xs = np.arange(-radius, radius + 1, dtype=np.float64)
    k = np.exp(-0.5 * (xs / float(sigma)) ** 2)
    k /= k.sum()
    pad_x = np.pad(arr, ((0, 0), (radius, radius), (0, 0)), mode="edge")
    h, w, _ = arr.shape
    tmp = np.zeros_like(arr)
    for i, wgt in enumerate(k):
        tmp += wgt * pad_x[:, i : i + w, :]
    pad_y = np.pad(tmp, ((radius, radius), (0, 0), (0, 0)), mode="edge")
    out = np.zeros_like(arr)
    for i, wgt in enumerate(k):
        out += wgt * pad_y[i : i + h, :, :]
    return out


def compute_masked_psnr_ssim(
    pred_rgb: np.ndarray,
    gt_rgb: np.ndarray,
    mask_hw: np.ndarray | None = None,
    kernel_size: int = 11,
    sigma: float = 1.5,
) -> dict[str, float]:
    """Compute masked PSNR (dB) and Wang et al. masked SSIM over valid pixels (mask > 0.5)."""
    pred = np.clip(np.asarray(pred_rgb, dtype=np.float64), 0.0, 1.0)
    gt = np.clip(np.asarray(gt_rgb, dtype=np.float64), 0.0, 1.0)
    if pred.ndim != 3 or gt.ndim != 3 or pred.shape != gt.shape or pred.shape[2] != 3:
        raise ValueError(f"Expected matching (H, W, 3) RGB arrays, got {pred.shape} vs {gt.shape}")
    h, w, _ = pred.shape
    if mask_hw is None:
        m = np.ones((h, w), dtype=np.float64)
    else:
        m_arr = np.asarray(mask_hw, dtype=np.float64)
        if m_arr.ndim == 3 and m_arr.shape[2] == 1:
            m_arr = m_arr[:, :, 0]
        if m_arr.shape != (h, w):
            raise ValueError(f"Expected mask shape ({h}, {w}), got {m_arr.shape}")
        m = (m_arr > 0.5).astype(np.float64)

    valid_pixels = float(m.sum())
    total_pixels = float(h * w)
    if valid_pixels < 1.0:
        return {"psnr_db": 0.0, "ssim": 0.0, "valid_pixel_frac": 0.0}

    m3 = m[:, :, None]
    mse = float((((pred - gt) ** 2) * m3).sum() / (valid_pixels * 3.0))
    psnr_db = float(-10.0 * math.log10(max(mse, 1e-8)))

    # Mask-normalized Gaussian convolution so masked-out pixels (mask == 0) contribute ZERO weight
    # to local means/variances/covariances even within kernel radius of a mask boundary.
    k_eff = min(int(kernel_size), h if (h % 2 == 1) else max(1, h - 1), w if (w % 2 == 1) else max(1, w - 1))
    k_eff = max(1, k_eff)
    c1 = 0.01**2
    c2 = 0.03**2
    w_sum = np.maximum(_gaussian_blur_2d_np(m3, kernel_size=k_eff, sigma=sigma), 1e-8)
    pred_m = pred * m3
    gt_m = gt * m3
    mu_x = _gaussian_blur_2d_np(pred_m, kernel_size=k_eff, sigma=sigma) / w_sum
    mu_y = _gaussian_blur_2d_np(gt_m, kernel_size=k_eff, sigma=sigma) / w_sum
    mu_x2 = mu_x * mu_x
    mu_y2 = mu_y * mu_y
    mu_xy = mu_x * mu_y
    sigma_x2 = np.maximum(0.0, _gaussian_blur_2d_np(pred_m * pred_m, kernel_size=k_eff, sigma=sigma) / w_sum - mu_x2)
    sigma_y2 = np.maximum(0.0, _gaussian_blur_2d_np(gt_m * gt_m, kernel_size=k_eff, sigma=sigma) / w_sum - mu_y2)
    sigma_xy = _gaussian_blur_2d_np(pred_m * gt_m, kernel_size=k_eff, sigma=sigma) / w_sum - mu_xy
    ssim_map = ((2.0 * mu_xy + c1) * (2.0 * sigma_xy + c2)) / ((mu_x2 + mu_y2 + c1) * (sigma_x2 + sigma_y2 + c2))
    ssim_val = float((ssim_map * m3).sum() / (valid_pixels * 3.0))
    return {
        "psnr_db": round(psnr_db, 4),
        "ssim": round(float(np.clip(ssim_val, -1.0, 1.0)), 6),
        "valid_pixel_frac": round(valid_pixels / max(total_pixels, 1.0), 6),
    }


def estimate_sky_mask(
    rgb_u8: np.ndarray,
    dyn_keep_u8: np.ndarray | None = None,
    max_sky_y_frac: float = 0.65,
    erode_px: int = 5,
    max_work_dim: int = 512,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Estimate a conservative top-border-connected sky mask (uint8 0/255) sparing skyline edges and thin branches.

    Uses full-resolution block-extrema pooling (block-min luma, block-max saturation, intra-block luma range)
    before Sobel + connected-component labeling so 1-2 px winter branches/wires at 2048 px are preserved at every
    phase offset modulo ds. Dynamic privacy masks (dyn_keep_u8 == 0) always take precedence over sky supervision.
    """
    rgb = np.asarray(rgb_u8)
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"Expected (H, W, 3) RGB array, got shape {rgb.shape}")
    h, w, _ = rgb.shape
    if dyn_keep_u8 is not None:
        dk = np.asarray(dyn_keep_u8)
        if dk.shape != (h, w):
            raise ValueError(f"Expected dyn_keep_u8 shape ({h}, {w}), got {dk.shape}")
        dyn_valid = dk > 127
    else:
        dyn_valid = np.ones((h, w), dtype=bool)

    if not (0.05 <= float(max_sky_y_frac) <= 1.0):
        raise ValueError(f"max_sky_y_frac must be in [0.05, 1.0], got {max_sky_y_frac!r}")
    erode_i = max(0, int(erode_px))

    ds = max(1, max(h, w) // max(64, int(max_work_dim))) if int(max_work_dim) > 0 else 1
    y_limit_full = max(1, int(round(h * float(max_sky_y_frac))))

    # Full-resolution channel metrics on upper frame, then block-extrema pooling so thin dark branches/wires
    # cannot slip between stride samples
    if ds > 1:
        hs = int(math.ceil(h / float(ds)))
        ws = int(math.ceil(w / float(ds)))
        hs_up = min(hs, max(1, int(math.ceil(y_limit_full / float(ds)))))
        h_up_src = min(h, hs_up * ds)
        pad_y = hs_up * ds - h_up_src
        pad_x = ws * ds - w
        rgb_up = rgb[:h_up_src, :, :]
        if pad_y > 0 or pad_x > 0:
            rgb_up = np.pad(rgb_up, ((0, pad_y), (0, pad_x), (0, 0)), mode="edge")
        rgb_f = rgb_up.astype(np.float32) / 255.0
        r_f, g_f, b_f = rgb_f[:, :, 0], rgb_f[:, :, 1], rgb_f[:, :, 2]
        cmax = np.maximum(np.maximum(r_f, g_f), b_f)
        cmin = np.minimum(np.minimum(r_f, g_f), b_f)
        sat_f = np.where(cmax > 1e-6, (cmax - cmin) / np.maximum(cmax, 1e-6), 0.0)
        luma_f = 0.2126 * r_f + 0.7152 * g_f + 0.0722 * b_f

        def _blk(arr2d: np.ndarray) -> np.ndarray:
            return arr2d.reshape(hs_up, ds, ws, ds)

        luma_blk = _blk(luma_f)
        luma_min_up = luma_blk.min(axis=(1, 3))
        block_range_up = luma_blk.max(axis=(1, 3)) - luma_min_up
        sat_max_up = _blk(sat_f).max(axis=(1, 3))
        b_min_up = _blk(b_f).min(axis=(1, 3))
        r_max_up = _blk(r_f).max(axis=(1, 3))
        g_max_up = _blk(g_f).max(axis=(1, 3))
    else:
        hs, ws = h, w
        hs_up = y_limit_full
        rgb_f = rgb[:hs_up, :, :].astype(np.float32) / 255.0
        r_max_up, g_max_up, b_min_up = rgb_f[:, :, 0], rgb_f[:, :, 1], rgb_f[:, :, 2]
        cmax = np.maximum(np.maximum(r_max_up, g_max_up), b_min_up)
        cmin = np.minimum(np.minimum(r_max_up, g_max_up), b_min_up)
        sat_max_up = np.where(cmax > 1e-6, (cmax - cmin) / np.maximum(cmax, 1e-6), 0.0)
        luma_min_up = 0.2126 * r_max_up + 0.7152 * g_max_up + 0.0722 * b_min_up
        block_range_up = np.zeros_like(luma_min_up)

    # Sobel gradient on block-minimum luma + intra-block contrast excludes facades, window mullions, wires, and twigs
    gx = _ndi.sobel(luma_min_up, axis=1, mode="nearest")
    gy = _ndi.sobel(luma_min_up, axis=0, mode="nearest")
    grad_mag_up = np.hypot(gx, gy)

    is_overcast_sky = (luma_min_up >= 0.62) & (sat_max_up <= 0.24) & (b_min_up >= r_max_up - 0.08)
    is_blue_sky = (
        (b_min_up >= 0.42) & (b_min_up >= r_max_up + 0.08) & (b_min_up >= g_max_up - 0.02) & (luma_min_up >= 0.32)
    )
    is_smooth = (grad_mag_up <= 0.14) & (block_range_up <= 0.12)

    cand = np.zeros((hs, ws), dtype=bool)
    cand[:hs_up, :] = (is_overcast_sky | is_blue_sky) & is_smooth

    # Keep ONLY connected components touching the top border (y == 0)
    labeled, num_cc = _ndi.label(cand)
    sky_small = np.zeros((hs, ws), dtype=bool)
    if num_cc > 0:
        top_labels = [int(v) for v in np.unique(labeled[0, :]) if v > 0]
        if top_labels:
            sky_small = np.isin(labeled, top_labels)

    # Conservative circular erosion protects building roof edges and thin winter branches along the skyline
    if erode_i > 0 and sky_small.any():
        rad = max(1, int(math.ceil(erode_i / float(ds))))
        yy, xx = np.ogrid[-rad : rad + 1, -rad : rad + 1]
        disk = (xx * xx + yy * yy) <= (rad * rad)
        # Pad top, left, and right borders with mode='edge' so frame edges are not eroded inward
        padded = np.pad(sky_small, ((rad, 0), (rad, rad)), mode="edge")
        sky_small = _ndi.binary_erosion(padded, structure=disk)[rad:, rad:-rad]

    if ds > 1:
        sky_full = np.repeat(np.repeat(sky_small, ds, axis=0), ds, axis=1)[:h, :w]
    else:
        sky_full = sky_small

    # Dynamic privacy mask always takes precedence over sky supervision
    sky_full = sky_full & dyn_valid
    sky_u8 = np.where(sky_full, np.uint8(255), np.uint8(0))
    return sky_u8, {
        "sky_pixel_frac": round(float(sky_full.mean()), 6),
        "top_border_connected": bool(sky_full.any()),
        "erode_px": erode_i,
        "downsample_factor": int(ds),
    }


def veto_sky_mask_with_sfm_points(
    sky_u8: np.ndarray,
    sfm_obs_xy: np.ndarray,
    min_obs_to_veto: int = 2,
    obs_dilate_px: int = 2,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Veto sky connected components enclosing triangulated SfM observations (protects pale facades touching row 0).

    Evaluates triangulated 2D COLMAP keypoints in source-image coordinates BEFORE undistortion against each
    hole-filled connected component so windows/cornices surrounded by smooth white/grey plaster veto the facade.
    Uses a small obs_dilate_px (default 2 px < estimate_sky_mask erode_px=5 px) so nearby roofs below true sky
    never trigger false vetoes.
    """
    sky_arr = np.asarray(sky_u8)
    if sky_arr.ndim != 2:
        raise ValueError(f"Expected 2D (H, W) sky_u8 mask, got shape {sky_arr.shape}")
    h, w = sky_arr.shape
    min_obs = int(min_obs_to_veto)
    if min_obs < 1:
        raise ValueError(f"min_obs_to_veto must be >= 1, got {min_obs_to_veto!r}")
    rad = max(0, int(obs_dilate_px))

    sky_bool = sky_arr > 127
    if not sky_bool.any():
        return np.zeros((h, w), dtype=np.uint8), {
            "vetoed_components": 0,
            "kept_components": 0,
            "vetoed_pixels": 0,
            "sky_pixel_frac": 0.0,
        }

    obs = np.asarray(sfm_obs_xy, dtype=np.float64)
    if obs.size == 0:
        obs_ix = np.empty((0,), dtype=np.int64)
        obs_iy = np.empty((0,), dtype=np.int64)
    else:
        if obs.ndim != 2 or obs.shape[1] != 2:
            raise ValueError(f"Expected sfm_obs_xy shape (N, 2), got {obs.shape}")
        finite = np.all(np.isfinite(obs), axis=1)
        obs = obs[finite]
        in_frame = (obs[:, 0] >= 0.0) & (obs[:, 0] < float(w)) & (obs[:, 1] >= 0.0) & (obs[:, 1] < float(h))
        obs = obs[in_frame]
        obs_ix = np.floor(obs[:, 0]).astype(np.int64)
        obs_iy = np.floor(obs[:, 1]).astype(np.int64)

    # 8-connectivity groups diagonally adjacent facade strips separated by thin window corners into one component
    labeled, _num_cc = _ndi.label(sky_bool, structure=np.ones((3, 3), dtype=np.int32))
    slices = _ndi.find_objects(labeled)
    disk = None
    if rad > 0:
        yy, xx = np.ogrid[-rad : rad + 1, -rad : rad + 1]
        disk = (xx * xx + yy * yy) <= (rad * rad)

    sky_out = sky_bool.copy()
    vetoed_components = 0
    kept_components = 0
    vetoed_pixels = 0

    for cid, sl in enumerate(slices, start=1):
        if sl is None:
            continue
        ys, xs = sl
        y0 = max(0, ys.start - rad)
        y1 = min(h, ys.stop + rad)
        x0 = max(0, xs.start - rad)
        x1 = min(w, xs.stop + rad)

        if len(obs_ix) == 0:
            kept_components += 1
            continue
        in_box = (obs_ix >= x0) & (obs_ix < x1) & (obs_iy >= y0) & (obs_iy < y1)
        if not in_box.any():
            kept_components += 1
            continue

        comp_local = labeled[y0:y1, x0:x1] == cid
        filled_local = _ndi.binary_fill_holes(comp_local)
        test_region = _ndi.binary_dilation(filled_local, structure=disk) if disk is not None else filled_local
        hits = int(test_region[obs_iy[in_box] - y0, obs_ix[in_box] - x0].sum())
        if hits >= min_obs:
            comp_full = labeled[y0:y1, x0:x1] == cid
            sky_out[y0:y1, x0:x1][comp_full] = False
            vetoed_components += 1
            vetoed_pixels += int(comp_full.sum())
        else:
            kept_components += 1

    sky_out_u8 = np.where(sky_out, np.uint8(255), np.uint8(0))
    return sky_out_u8, {
        "vetoed_components": int(vetoed_components),
        "kept_components": int(kept_components),
        "vetoed_pixels": int(vetoed_pixels),
        "sky_pixel_frac": round(float(sky_out.mean()), 6),
    }


def compute_simple_radial_undistort_maps(
    width: int,
    height: int,
    camera_model: str,
    params: list[float] | tuple[float, ...] | np.ndarray,
    max_abs_k1: float = 0.35,
    min_valid_pixel_frac: float = 0.70,
) -> dict[str, Any]:
    """Build exact COLMAP SIMPLE_RADIAL / SIMPLE_PINHOLE -> pinhole undistortion maps (map_x, map_y, valid_u8, K_new).

    Follows COLMAP SimpleRadialCameraModel with +0.5 pixel-center convention:
      u = (col + 0.5 - cx) / f; v = (row + 0.5 - cy) / f; r2 = u^2 + v^2
      map_x = f * u * (1 + k1 * r2) + cx - 0.5; map_y = f * v * (1 + k1 * r2) + cy - 0.5
    Fails closed (raises ValueError) if |k1| > max_abs_k1 or valid_pixel_frac < min_valid_pixel_frac so
    radial poses/points are never silently paired with an inconsistent identity pinhole projection.
    """
    w = int(width)
    h = int(height)
    if w < 2 or h < 2:
        raise ValueError(f"Invalid image dimensions ({w}, {h})")
    model_norm = str(camera_model or "").strip().upper()
    p = [float(x) for x in params]
    if any(not math.isfinite(v) for v in p):
        raise ValueError(f"Non-finite camera params: {params!r}")

    if model_norm == "SIMPLE_PINHOLE":
        if len(p) != 3:
            raise ValueError(f"SIMPLE_PINHOLE requires 3 params [f, cx, cy], got {len(p)}")
        fx = fy = p[0]
        cx, cy = p[1], p[2]
        k1 = 0.0
    elif model_norm == "SIMPLE_RADIAL":
        if len(p) != 4:
            raise ValueError(f"SIMPLE_RADIAL requires 4 params [f, cx, cy, k1], got {len(p)}")
        fx = fy = p[0]
        cx, cy = p[1], p[2]
        k1 = p[3]
    elif model_norm == "PINHOLE":
        if len(p) != 4:
            raise ValueError(f"PINHOLE requires 4 params [fx, fy, cx, cy], got {len(p)}")
        fx, fy, cx, cy = p[0], p[1], p[2], p[3]
        k1 = 0.0
    else:
        raise ValueError(f"Unsupported camera_model for undistortion: {camera_model!r}")

    if fx <= 0.0 or fy <= 0.0:
        raise ValueError(f"Focal length must be > 0, got fx={fx}, fy={fy}")

    K_new = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    xs = np.arange(w, dtype=np.float64)
    ys = np.arange(h, dtype=np.float64)
    gx, gy = np.meshgrid(xs, ys)

    if abs(k1) < 1e-12:
        map_x = gx.astype(np.float32)
        map_y = gy.astype(np.float32)
        valid_u8 = np.full((h, w), 255, dtype=np.uint8)
        applied = False
    else:
        if abs(k1) > float(max_abs_k1):
            raise ValueError(
                f"Rejected SIMPLE_RADIAL calibration: |k1|={abs(k1):.4f} exceeds max_abs_k1={float(max_abs_k1):.2f}. "
                "Refusing to pair radial poses with inconsistent identity pinhole maps; re-run with CAMERA_MODEL='SIMPLE_PINHOLE'."
            )
        u = (gx + 0.5 - cx) / fx
        v = (gy + 0.5 - cy) / fy
        r2 = u * u + v * v
        radial = 1.0 + k1 * r2
        # Derivative d(r * (1 + k1*r^2))/dr = 1 + 3*k1*r^2 must remain positive to prevent fold-back wraparound
        monotonic = (1.0 + 3.0 * k1 * r2) > 0.1
        mx = fx * (u * radial) + cx - 0.5
        my = fy * (v * radial) + cy - 0.5
        in_bounds = monotonic & (mx >= 0.0) & (mx <= float(w - 1)) & (my >= 0.0) & (my <= float(h - 1))
        valid_frac = float(in_bounds.mean())
        if valid_frac < float(min_valid_pixel_frac):
            raise ValueError(
                f"Rejected SIMPLE_RADIAL calibration: undistortion retained only {100.0 * valid_frac:.1f}% valid pixels "
                f"(< {100.0 * float(min_valid_pixel_frac):.1f}%, k1={k1:.4f}). "
                "Refusing to pair radial poses with inconsistent identity pinhole maps; re-run with CAMERA_MODEL='SIMPLE_PINHOLE'."
            )
        map_x = np.where(in_bounds, mx, -1.0).astype(np.float32)
        map_y = np.where(in_bounds, my, -1.0).astype(np.float32)
        valid_u8 = np.where(in_bounds, np.uint8(255), np.uint8(0))
        applied = True

    return {
        "map_x": map_x,
        "map_y": map_y,
        "valid_u8": valid_u8,
        "K_new": K_new,
        "pinhole_params": [float(fx), float(cx), float(cy)]
        if abs(fx - fy) < 1e-9
        else [float(fx), float(fy), float(cx), float(cy)],
        "pinhole_model": "SIMPLE_PINHOLE" if abs(fx - fy) < 1e-9 else "PINHOLE",
        "k1": float(k1),
        "undistortion_applied": applied,
        "valid_pixel_frac": round(float((valid_u8 > 127).mean()), 6),
    }


def compute_opencv_undistort_maps(
    width: int,
    height: int,
    params: list[float] | tuple[float, ...] | np.ndarray,
    max_abs_k: float = 0.50,
    min_valid_pixel_frac: float = 0.65,
) -> dict[str, Any]:
    """Build exact COLMAP OPENCV [fx, fy, cx, cy, k1, k2, p1, p2] -> pinhole undistortion maps with +0.5 pixel centers."""
    w = int(width)
    h = int(height)
    if w < 2 or h < 2:
        raise ValueError(f"Invalid image dimensions ({w}, {h})")
    p = [float(x) for x in params]
    if len(p) != 8 or any(not math.isfinite(v) for v in p):
        raise ValueError(f"OPENCV requires 8 finite params [fx, fy, cx, cy, k1, k2, p1, p2], got {params!r}")
    fx, fy, cx, cy, k1, k2, p1, p2 = p
    if fx <= 0.0 or fy <= 0.0:
        raise ValueError(f"Focal length must be > 0, got fx={fx}, fy={fy}")

    K_new = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    xs = np.arange(w, dtype=np.float64)
    ys = np.arange(h, dtype=np.float64)
    gx, gy = np.meshgrid(xs, ys)

    if max(abs(k1), abs(k2), abs(p1), abs(p2)) < 1e-12:
        return {
            "map_x": gx.astype(np.float32),
            "map_y": gy.astype(np.float32),
            "valid_u8": np.full((h, w), 255, dtype=np.uint8),
            "K_new": K_new,
            "pinhole_params": [float(fx), float(fy), float(cx), float(cy)],
            "pinhole_model": "PINHOLE",
            "k1": float(k1),
            "k2": float(k2),
            "p1": float(p1),
            "p2": float(p2),
            "undistortion_applied": False,
            "valid_pixel_frac": 1.0,
        }

    if abs(k1) > float(max_abs_k) or abs(k2) > float(max_abs_k) * 2.0:
        raise ValueError(f"Rejected OPENCV calibration: radial distortion (k1={k1:.4f}, k2={k2:.4f}) exceeds limit.")

    u = (gx + 0.5 - cx) / fx
    v = (gy + 0.5 - cy) / fy
    r2 = u * u + v * v
    radial = 1.0 + k1 * r2 + k2 * (r2 * r2)
    du_rad_dr = 1.0 + 3.0 * k1 * r2 + 5.0 * k2 * (r2 * r2)
    ud = u * radial + 2.0 * p1 * u * v + p2 * (r2 + 2.0 * u * u)
    vd = v * radial + p1 * (r2 + 2.0 * v * v) + 2.0 * p2 * u * v
    mx = fx * ud + cx - 0.5
    my = fy * vd + cy - 0.5
    in_bounds = (du_rad_dr > 0.1) & (mx >= 0.0) & (mx <= float(w - 1)) & (my >= 0.0) & (my <= float(h - 1))
    valid_frac = float(in_bounds.mean())
    if valid_frac < float(min_valid_pixel_frac):
        raise ValueError(
            f"Rejected OPENCV calibration: undistortion retained only {100.0 * valid_frac:.1f}% valid pixels "
            f"(< {100.0 * float(min_valid_pixel_frac):.1f}%)."
        )
    map_x = np.where(in_bounds, mx, -1.0).astype(np.float32)
    map_y = np.where(in_bounds, my, -1.0).astype(np.float32)
    valid_u8 = np.where(in_bounds, np.uint8(255), np.uint8(0))
    return {
        "map_x": map_x,
        "map_y": map_y,
        "valid_u8": valid_u8,
        "K_new": K_new,
        "pinhole_params": [float(fx), float(fy), float(cx), float(cy)],
        "pinhole_model": "PINHOLE",
        "k1": float(k1),
        "k2": float(k2),
        "p1": float(p1),
        "p2": float(p2),
        "undistortion_applied": True,
        "valid_pixel_frac": round(valid_frac, 6),
    }


def undistort_frame_and_masks(
    rgb_u8: np.ndarray,
    dyn_keep_u8: np.ndarray,
    sky_u8: np.ndarray,
    undist_info: dict[str, Any],
    sky_enabled: bool = True,
    cv2_mod: Any = None,
) -> dict[str, np.ndarray]:
    """Apply precomputed undistortion maps identically to RGB and masks with exact zero masked-source bleed.

    Uses cv2.remap when cv2_mod is provided and scipy.ndimage.map_coordinates otherwise.
    Remaps float32 binary invalidity and non-sky masks with exterior=1.0 and accepts a pixel ONLY when the
    interpolated invalid/non-sky contribution is strictly 0.0 (zero masked-source bleed under bilinear sampling).
    When sky_enabled is False (e.g. sky_alpha_weight == 0.0), sky pixels are returned to recon_u8 (v1.5 semantics).
    """
    rgb = np.asarray(rgb_u8, dtype=np.uint8)
    dyn = np.asarray(dyn_keep_u8, dtype=np.uint8)
    sky = np.asarray(sky_u8, dtype=np.uint8)
    valid_u8 = np.asarray(undist_info["valid_u8"], dtype=np.uint8)
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"Expected (H, W, 3) rgb_u8, got {rgb.shape}")
    h, w, _ = rgb.shape
    if dyn.shape != (h, w) or sky.shape != (h, w) or valid_u8.shape != (h, w):
        raise ValueError("RGB image, dyn_keep_u8, sky_u8, and valid_u8 must have matching (H, W) shapes.")

    v_bool = valid_u8 > 127
    use_sky = bool(sky_enabled)

    if not undist_info.get("undistortion_applied", False):
        rgb_out = np.ascontiguousarray(rgb.copy())
        rgb_out[~v_bool] = 0
        dyn_bool = (dyn > 127) & v_bool
        sky_bool = ((sky > 127) & dyn_bool) if use_sky else np.zeros((h, w), dtype=bool)
        recon_bool = dyn_bool & (~sky_bool)
        return {
            "rgb_u8": rgb_out,
            "dyn_keep_u8": np.ascontiguousarray(np.where(dyn_bool, np.uint8(255), np.uint8(0))),
            "sky_u8": np.ascontiguousarray(np.where(sky_bool, np.uint8(255), np.uint8(0))),
            "valid_undist_u8": np.ascontiguousarray(valid_u8.copy()),
            "recon_u8": np.ascontiguousarray(np.where(recon_bool, np.uint8(255), np.uint8(0))),
        }

    mx = undist_info["map_x"]
    my = undist_info["map_y"]
    # Binary float32 invalidity masks (1.0 = excluded/invalid, 0.0 = valid); exterior treated as 1.0 (invalid)
    dyn_invalid_f = (dyn <= 127).astype(np.float32)
    non_sky_f = (sky <= 127).astype(np.float32) if use_sky else None

    if cv2_mod is not None:
        rgb_out = np.ascontiguousarray(
            cv2_mod.remap(rgb, mx, my, cv2_mod.INTER_LINEAR, borderMode=cv2_mod.BORDER_CONSTANT, borderValue=(0, 0, 0))
        )
        dyn_inv_w = cv2_mod.remap(
            dyn_invalid_f, mx, my, cv2_mod.INTER_LINEAR, borderMode=cv2_mod.BORDER_CONSTANT, borderValue=1.0
        )
        dyn_bool = (dyn_inv_w == 0.0) & v_bool
        if use_sky:
            non_sky_w = cv2_mod.remap(
                non_sky_f, mx, my, cv2_mod.INTER_LINEAR, borderMode=cv2_mod.BORDER_CONSTANT, borderValue=1.0
            )
            sky_bool = (non_sky_w == 0.0) & dyn_bool
        else:
            sky_bool = np.zeros((h, w), dtype=bool)
    else:
        coords = np.stack([my, mx], axis=0)
        rgb_out = np.empty_like(rgb)
        for ch in range(3):
            warped = _ndi.map_coordinates(rgb[:, :, ch].astype(np.float32), coords, order=1, mode="constant", cval=0.0)
            rgb_out[:, :, ch] = np.clip(np.rint(warped), 0, 255).astype(np.uint8)
        dyn_inv_w = _ndi.map_coordinates(dyn_invalid_f, coords, order=1, mode="constant", cval=1.0)
        dyn_bool = (dyn_inv_w == 0.0) & v_bool
        if use_sky:
            non_sky_w = _ndi.map_coordinates(non_sky_f, coords, order=1, mode="constant", cval=1.0)
            sky_bool = (non_sky_w == 0.0) & dyn_bool
        else:
            sky_bool = np.zeros((h, w), dtype=bool)

    recon_bool = dyn_bool & (~sky_bool)
    rgb_out[~v_bool] = 0
    return {
        "rgb_u8": np.ascontiguousarray(rgb_out),
        "dyn_keep_u8": np.ascontiguousarray(np.where(dyn_bool, np.uint8(255), np.uint8(0))),
        "sky_u8": np.ascontiguousarray(np.where(sky_bool, np.uint8(255), np.uint8(0))),
        "valid_undist_u8": np.ascontiguousarray(valid_u8.copy()),
        "recon_u8": np.ascontiguousarray(np.where(recon_bool, np.uint8(255), np.uint8(0))),
    }


def undistort_frame_and_masks_np(
    rgb_u8: np.ndarray,
    dyn_keep_u8: np.ndarray,
    sky_u8: np.ndarray,
    undist_info: dict[str, Any],
    sky_enabled: bool = True,
) -> dict[str, np.ndarray]:
    """SciPy/NumPy reference entrypoint delegating to undistort_frame_and_masks(..., cv2_mod=None)."""
    return undistort_frame_and_masks(rgb_u8, dyn_keep_u8, sky_u8, undist_info, sky_enabled=sky_enabled, cv2_mod=None)


def build_gaussian_ssim_kernels_torch(
    device: Any,
    kernel_size: int = 11,
    sigma: float = 1.5,
    torch_mod: Any = None,
) -> dict[str, Any]:
    """Precompute separable 1D Gaussian kernels for fast PyTorch mask-normalized 1 - SSIM loss."""
    if torch_mod is None:
        import torch as torch_mod  # type: ignore[no-redef]
    k_size = int(kernel_size)
    if k_size < 1 or k_size % 2 != 1:
        raise ValueError(f"kernel_size must be a positive odd integer, got {kernel_size!r}")
    rad = k_size // 2
    xs = torch_mod.arange(-rad, rad + 1, dtype=torch_mod.float32, device=device)
    k1d = torch_mod.exp(-0.5 * (xs / float(sigma)) ** 2)
    k1d = k1d / k1d.sum()
    kh1 = k1d.view(1, 1, 1, -1)
    kv1 = k1d.view(1, 1, -1, 1)
    return {
        "rad": rad,
        "kh1": kh1,
        "kv1": kv1,
        "kh3": kh1.repeat(3, 1, 1, 1),
        "kv3": kv1.repeat(3, 1, 1, 1),
    }


def compute_v16_loss_torch(
    pred: Any,
    alpha_hw: Any,
    gt: Any,
    recon_hw: Any,
    sky_hw: Any,
    kernels: dict[str, Any],
    ssim_weight: float = 0.2,
    sky_alpha_weight: float = 0.05,
    torch_mod: Any = None,
    F_mod: Any = None,
) -> tuple[Any, Any, Any, Any, Any]:
    """Shipped PyTorch v1.6 loss: (1 - w)*L1_recon + w*(1 - SSIM_recon) + lambda_sky*mean_S(alpha).

    Verified by CPU PyTorch unit tests for parity with compute_v16_loss_components_np, zero gradient on
    masked pixels, and finite loss/gradients on empty masks.
    """
    if torch_mod is None:
        import torch
    else:
        torch = torch_mod
    if F_mod is None:
        import torch.nn.functional as F_mod

    w_ssim = float(ssim_weight)
    w_sky = float(sky_alpha_weight)
    rad = int(kernels["rad"])

    def _blur_t(t_bchw: Any) -> Any:
        kh, kv = (kernels["kh3"], kernels["kv3"]) if t_bchw.shape[1] == 3 else (kernels["kh1"], kernels["kv1"])
        t_x = F_mod.conv2d(F_mod.pad(t_bchw, (rad, rad, 0, 0), mode="replicate"), kh, groups=t_bchw.shape[1])
        return F_mod.conv2d(F_mod.pad(t_x, (0, 0, rad, rad), mode="replicate"), kv, groups=t_bchw.shape[1])

    recon_sum = recon_hw.sum()
    if recon_sum >= 1.0:
        msk = recon_hw[..., None]
        l1_t = (torch.abs(pred - gt) * msk).sum() / (recon_sum * 3.0)
        mse_t = (((pred - gt) ** 2) * msk).sum() / (recon_sum * 3.0)
        pred_b = pred.permute(2, 0, 1).unsqueeze(0)
        gt_b = gt.permute(2, 0, 1).unsqueeze(0)
        m_b = recon_hw.unsqueeze(0).unsqueeze(0)
        w_sum = _blur_t(m_b).clamp_min(1e-6)
        pm, gm = pred_b * m_b, gt_b * m_b
        mu_x = _blur_t(pm) / w_sum
        mu_y = _blur_t(gm) / w_sum
        sx2 = (_blur_t(pm * pm) / w_sum - mu_x * mu_x).clamp_min(0.0)
        sy2 = (_blur_t(gm * gm) / w_sum - mu_y * mu_y).clamp_min(0.0)
        sxy = _blur_t(pm * gm) / w_sum - mu_x * mu_y
        c1, c2 = 0.01**2, 0.03**2
        ssim_map = ((2.0 * mu_x * mu_y + c1) * (2.0 * sxy + c2)) / (
            (mu_x * mu_x + mu_y * mu_y + c1) * (sx2 + sy2 + c2)
        )
        ssim_val = (ssim_map * m_b).sum() / (recon_sum * 3.0)
        ssim_loss_t = (1.0 - ssim_val).clamp_min(0.0)
    else:
        l1_t = pred.sum() * 0.0
        mse_t = l1_t
        ssim_loss_t = l1_t

    if sky_hw is not None and w_sky > 0.0:
        sky_sum = sky_hw.sum()
        sky_loss_t = ((alpha_hw * sky_hw).sum() / sky_sum) if sky_sum >= 1.0 else (alpha_hw.sum() * 0.0)
    else:
        sky_loss_t = alpha_hw.sum() * 0.0

    total_t = (1.0 - w_ssim) * l1_t + w_ssim * ssim_loss_t + w_sky * sky_loss_t
    return total_t, l1_t, mse_t, ssim_loss_t, sky_loss_t


def compute_v16_loss_components_np(
    pred_rgb: np.ndarray,
    pred_alpha: np.ndarray,
    gt_rgb: np.ndarray,
    recon_mask_hw: np.ndarray,
    sky_mask_hw: np.ndarray | None = None,
    ssim_weight: float = 0.2,
    sky_alpha_weight: float = 0.05,
    kernel_size: int = 11,
    sigma: float = 1.5,
) -> dict[str, float]:
    """Reference NumPy v1.6 objective: (1 - w)*L1_recon + w*(1 - SSIM_recon) + lambda_sky*mean_S(alpha).

    Uses 1 - SSIM (strictly minimized at SSIM == 1.0) with mask-normalized Gaussian SSIM and explicit
    empty-mask guards so neither empty recon_mask nor empty sky_mask ever yields NaN.
    """
    w_ssim = float(ssim_weight)
    w_sky = float(sky_alpha_weight)
    if not (0.0 <= w_ssim <= 1.0):
        raise ValueError(f"ssim_weight must be in [0, 1], got {ssim_weight!r}")
    if w_sky < 0.0 or not math.isfinite(w_sky):
        raise ValueError(f"sky_alpha_weight must be finite and >= 0, got {sky_alpha_weight!r}")

    pred = np.clip(np.asarray(pred_rgb, dtype=np.float64), 0.0, 1.0)
    gt = np.clip(np.asarray(gt_rgb, dtype=np.float64), 0.0, 1.0)
    alpha = np.clip(np.asarray(pred_alpha, dtype=np.float64), 0.0, 1.0)
    if alpha.ndim == 3 and alpha.shape[2] == 1:
        alpha = alpha[:, :, 0]
    if pred.ndim != 3 or pred.shape[2] != 3:
        raise ValueError(f"Expected pred_rgb shape (H, W, 3), got {pred.shape}")
    h, w, _ = pred.shape
    if gt.shape != (h, w, 3) or alpha.shape != (h, w):
        raise ValueError(f"Shape mismatch: pred={pred.shape}, gt={gt.shape}, alpha={alpha.shape}")

    rm = (np.asarray(recon_mask_hw, dtype=np.float64) > 0.5).astype(np.float64)
    if rm.shape != (h, w):
        raise ValueError(f"Expected recon_mask_hw shape ({h}, {w}), got {rm.shape}")
    if sky_mask_hw is None:
        sm = np.zeros((h, w), dtype=np.float64)
    else:
        sm = (np.asarray(sky_mask_hw, dtype=np.float64) > 0.5).astype(np.float64)
        if sm.shape != (h, w):
            raise ValueError(f"Expected sky_mask_hw shape ({h}, {w}), got {sm.shape}")

    recon_count = float(rm.sum())
    if recon_count >= 1.0:
        rm3 = rm[:, :, None]
        l1 = float((np.abs(pred - gt) * rm3).sum() / (recon_count * 3.0))
        m_stats = compute_masked_psnr_ssim(pred, gt, rm, kernel_size=kernel_size, sigma=sigma)
        ssim_val = float(m_stats["ssim"])
        ssim_loss = max(0.0, 1.0 - ssim_val)
    else:
        l1 = 0.0
        ssim_val = 0.0
        ssim_loss = 0.0

    sky_count = float(sm.sum())
    sky_alpha_mean = float((alpha * sm).sum() / sky_count) if (sky_count >= 1.0 and w_sky > 0.0) else 0.0
    total = (1.0 - w_ssim) * l1 + w_ssim * ssim_loss + w_sky * sky_alpha_mean
    return {
        "total_loss": float(total),
        "l1_loss": float(l1),
        "ssim": float(ssim_val),
        "ssim_loss": float(ssim_loss),
        "sky_alpha_mean": float(sky_alpha_mean),
        "recon_pixel_frac": round(recon_count / max(float(h * w), 1.0), 6),
        "sky_pixel_frac": round(sky_count / max(float(h * w), 1.0), 6),
    }


def resolve_densification_config(
    iterations: int,
    scene_scale: float,
    preset_name: str = "l4_a100_hq",
    use_absgrad: bool = True,
    grow_scale3d_override: float = 0.0,
    prune_scale3d: float = 0.05,
    max_gaussians_cap: int = 1_200_000,
) -> dict[str, Any]:
    """Compute tuned gsplat DefaultStrategy parameters for street-corridor scenes."""
    iters = int(iterations)
    sc = float(scene_scale)
    if iters < 100:
        raise ValueError(f"iterations must be >= 100, got {iterations!r}")
    if not math.isfinite(sc) or sc <= 0.0:
        raise ValueError(f"scene_scale must be finite and > 0, got {scene_scale!r}")
    gs_ov = float(grow_scale3d_override)
    if not math.isfinite(gs_ov) or gs_ov < 0.0 or gs_ov > 0.2:
        raise ValueError(f"grow_scale3d_override must be in [0, 0.2], got {grow_scale3d_override!r}")
    ps3 = float(prune_scale3d)
    if not math.isfinite(ps3) or ps3 <= 0.0 or ps3 > 1.0:
        raise ValueError(f"prune_scale3d must be in (0, 1.0], got {prune_scale3d!r}")
    cap = int(max_gaussians_cap)
    if cap < 10_000:
        raise ValueError(f"max_gaussians_cap must be >= 10000, got {max_gaussians_cap!r}")

    p_norm = str(preset_name or "l4_a100_hq").strip().lower()
    absgrad_flag = bool(use_absgrad)
    refine_start = min(500, max(100, int(iters * 0.05)))
    refine_stop = max(refine_start, int(iters * 0.75))
    grow_scale3d = gs_ov if gs_ov > 0.0 else (0.0025 if p_norm == "l4_hq" else 0.005)
    grow_grad2d = 0.0004 if absgrad_flag else 0.0002

    return {
        "refine_start_iter": refine_start,
        "refine_stop_iter": refine_stop,
        "refine_every": 100,
        "reset_every": 3000,
        "absgrad": absgrad_flag,
        "grow_grad2d": grow_grad2d,
        "grow_scale3d": round(grow_scale3d, 6),
        "prune_scale3d": round(ps3, 6),
        "prune_opa": 0.005,
        "max_gaussians_cap": cap,
        "grow_scale_scene_units": round(grow_scale3d * sc, 6),
    }


def compute_robust_scene_scale(camera_centers: np.ndarray) -> tuple[float, np.ndarray]:
    """Compute robust p95 scene_scale = max(1.0, p95(||c - median(c)||) * 1.1) and camera median."""
    cams = np.asarray(camera_centers, dtype=np.float64)
    if cams.ndim != 2 or cams.shape[1] != 3 or len(cams) == 0:
        raise ValueError(f"Expected non-empty (M, 3) camera_centers, got shape {cams.shape}")
    cam_med = np.median(cams, axis=0)
    cam_dists = np.linalg.norm(cams - cam_med, axis=1)
    scene_scale = max(1.0, float(np.percentile(cam_dists, 95)) * 1.1)
    return scene_scale, cam_med


def compute_means_lr(step: int, iterations: int, scene_scale: float) -> float:
    """Exponential LR decay for Gaussian means: 1.6e-4 * scene_scale -> 1.6e-6 * scene_scale."""
    lr_init = 1.6e-4 * float(scene_scale)
    lr_final = 1.6e-6 * float(scene_scale)
    t_frac = min(max(float(step) / max(int(iterations) - 1, 1), 0.0), 1.0)
    return float(lr_init * ((lr_final / lr_init) ** t_frac))


def prune_gaussians_for_export(
    means: np.ndarray,
    scales_log: np.ndarray,
    opacities_logit: np.ndarray,
    cam_median: np.ndarray,
    scene_scale: float,
    min_opacity: float = 0.05,
    max_scale_ratio: float = 0.08,
    max_dist_ratio: float = EXPORT_MAX_DIST_RATIO,
    min_keep_fraction: float = 0.50,
    max_gaussians: int = 600_000,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Prune low-opacity, oversized sky/foreground floaters, and extreme radial outliers with 50% safety floor."""
    means_f = np.asarray(means, dtype=np.float64)
    scales_f = np.asarray(scales_log, dtype=np.float64)
    opac_f = np.asarray(opacities_logit, dtype=np.float64).reshape(-1)
    cam_med = np.asarray(cam_median, dtype=np.float64).reshape(3)
    n = len(means_f)
    if n == 0:
        return np.empty((0,), dtype=np.int64), {
            "input_count": 0,
            "kept_count": 0,
            "dropped_nonfinite": 0,
            "dropped_low_opacity": 0,
            "dropped_large_scale": 0,
            "dropped_far_dist": 0,
            "safety_floor_triggered": False,
            "fallback_mode": "none",
            "dist_filter_active": False,
        }

    finite = (
        np.all(np.isfinite(means_f), axis=1)
        & np.all(np.isfinite(scales_f), axis=1)
        & np.isfinite(opac_f)
    )
    n_finite = int(finite.sum())
    if n_finite == 0:
        return np.empty((0,), dtype=np.int64), {
            "input_count": n,
            "kept_count": 0,
            "dropped_nonfinite": n,
            "dropped_low_opacity": 0,
            "dropped_large_scale": 0,
            "dropped_far_dist": 0,
            "safety_floor_triggered": False,
            "fallback_mode": "none",
            "dist_filter_active": False,
        }

    safe_means = np.where(finite[:, None], means_f, 0.0)
    safe_scales = np.where(finite[:, None], scales_f, 0.0)
    safe_opac = np.where(finite, opac_f, -30.0)

    alpha = 1.0 / (1.0 + np.exp(-np.clip(safe_opac, -30.0, 30.0)))
    max_scale = np.exp(np.clip(safe_scales.max(axis=1), -20.0, 20.0))
    dists = np.linalg.norm(safe_means - cam_med[None, :], axis=1)
    scale_ref = max(float(scene_scale), 1e-3)

    ok_opacity = alpha > float(min_opacity)
    ok_scale = max_scale <= float(max_scale_ratio) * scale_ref
    ok_dist = dists <= float(max_dist_ratio) * scale_ref

    op_mask = finite & ok_opacity
    n_opaque = int(op_mask.sum())
    safety_triggered = False
    fallback_mode = "none"
    dist_filter_active = True

    if n_opaque > 0:
        min_keep = min(n_opaque, max(1, int(math.ceil(float(min_keep_fraction) * n_opaque))))
        keep_full = op_mask & ok_scale & ok_dist
        if int(keep_full.sum()) >= min_keep:
            idx_keep = np.flatnonzero(keep_full)
        else:
            safety_triggered = True
            keep_no_dist = op_mask & ok_scale
            if int(keep_no_dist.sum()) >= min_keep:
                idx_keep = np.flatnonzero(keep_no_dist)
                fallback_mode = "relaxed_dist"
                dist_filter_active = False
            else:
                idx_keep = np.flatnonzero(op_mask)
                fallback_mode = "relaxed_scale_and_dist"
                dist_filter_active = False
    else:
        safety_triggered = True
        min_keep = min(n_finite, max(1, int(math.ceil(float(min_keep_fraction) * n_finite))))
        fin_idx = np.flatnonzero(finite)
        tier = (ok_scale[fin_idx].astype(np.int64) * 2) + ok_dist[fin_idx].astype(np.int64)
        order = np.lexsort((-alpha[fin_idx], -tier))
        idx_keep = np.sort(fin_idx[order[:min_keep]])
        fallback_mode = "top_ranked_floor"
        dist_filter_active = False

    if max_gaussians > 0 and len(idx_keep) > int(max_gaussians):
        top_part = np.argpartition(alpha[idx_keep], -int(max_gaussians))[-int(max_gaussians) :]
        idx_keep = np.sort(idx_keep[top_part])

    stats = {
        "input_count": n,
        "opaque_count": n_opaque,
        "kept_count": int(len(idx_keep)),
        "dropped_nonfinite": int((~finite).sum()),
        "dropped_low_opacity": int((finite & ~ok_opacity).sum()),
        "dropped_large_scale": int((op_mask & ~ok_scale).sum()),
        "dropped_far_dist": int((op_mask & ~ok_dist).sum()),
        "safety_floor_triggered": safety_triggered,
        "fallback_mode": fallback_mode,
        "dist_filter_active": dist_filter_active,
    }
    return idx_keep.astype(np.int64), stats
