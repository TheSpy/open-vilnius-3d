"""Metric Sim(3) LiDAR ICP alignment in `enu_yup_rhs`, unified 3D RMSE/p90 evaluation, and masked PSNR/SSIM."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

TARGET_EYE_HEIGHT_M = 1.55
TRAJ_RESAMPLE_K = 32
CAM_HEIGHT_BOUNDS_M = (0.85, 2.35)


def _rotation_between_vectors(v_from: np.ndarray, v_to: np.ndarray) -> np.ndarray:
    a = np.asarray(v_from, dtype=np.float64)
    b = np.asarray(v_to, dtype=np.float64)
    a = a / (np.linalg.norm(a) + 1e-12)
    b = b / (np.linalg.norm(b) + 1e-12)
    dot = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if dot > 1.0 - 1e-8:
        return np.eye(3, dtype=np.float64)
    if dot < -1.0 + 1e-8:
        ortho = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 0.0, 1.0])
        axis = np.cross(a, ortho)
        axis /= np.linalg.norm(axis) + 1e-12
        return 2.0 * np.outer(axis, axis) - np.eye(3, dtype=np.float64)
    axis = np.cross(a, b)
    s = float(np.linalg.norm(axis))
    K = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + K + (K @ K) * ((1.0 - dot) / (s * s + 1e-12))


def _rot_y(yaw_rad: float) -> np.ndarray:
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _clamp_rotation_upright(R: np.ndarray, cos_max_tilt: float) -> np.ndarray:
    """Keep a 3D rotation within gravity tilt budget around +Y by projecting to nearest yaw if tipped."""
    if float(R[1, 1]) >= cos_max_tilt:
        return R
    yaw = math.atan2(float(R[0, 2] - R[2, 0]), float(R[0, 0] + R[2, 2]))
    return _rot_y(yaw)


def _umeyama_sim3(src: np.ndarray, dst: np.ndarray, scale_bounds: tuple[float, float]) -> tuple[np.ndarray, float, np.ndarray]:
    """Proper 3D similarity transform (det(R)=+1) mapping src -> dst with bounded scale."""
    cs = src.mean(axis=0)
    cd = dst.mean(axis=0)
    P = src - cs
    Q = dst - cd
    var_p = float(np.mean(np.sum(P * P, axis=1)))
    if var_p <= 1e-12:
        return np.eye(3, dtype=np.float64), float(np.clip(1.0, scale_bounds[0], scale_bounds[1])), cd - cs
    cov = (Q.T @ P) / max(len(src), 1)
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3, dtype=np.float64)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0.0:
        S[2, 2] = -1.0
    R = U @ S @ Vt
    raw_scale = float(np.sum(D * np.diag(S)) / var_p)
    scale = float(np.clip(raw_scale, scale_bounds[0], scale_bounds[1]))
    t = cd - scale * (R @ cs)
    return R, scale, t


def _umeyama_2d_xz(src_xz: np.ndarray, dst_xz: np.ndarray) -> tuple[float, float, np.ndarray, float]:
    """Proper 2D similarity in horizontal (X, Z) plane returning (yaw_rad, scale, t_xz, rmse_m).

    Uses right-handed +Y-up rotation: [x', z'] = scale * [[cos y, sin y], [-sin y, cos y]] @ [x, z] + t_xz.
    """
    cs = src_xz.mean(axis=0)
    cd = dst_xz.mean(axis=0)
    P = src_xz - cs
    Q = dst_xz - cd
    var_p = float(np.mean(np.sum(P * P, axis=1)))
    if var_p <= 1e-12:
        raise ValueError("Zero-variance 2D horizontal trajectory.")
    cov = (Q.T @ P) / max(len(src_xz), 1)
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(2, dtype=np.float64)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0.0:
        S[1, 1] = -1.0
    R = U @ S @ Vt
    scale = float(np.sum(D * np.diag(S)) / var_p)
    # R = [[cos(yaw), sin(yaw)], [-sin(yaw), cos(yaw)]]
    yaw_rad = math.atan2(float(R[0, 1]), float(R[0, 0]))
    t = cd - scale * (R @ cs)
    pred = scale * (src_xz @ R.T) + t
    rmse = float(np.sqrt(np.mean(np.sum((pred - dst_xz) ** 2, axis=1))))
    return yaw_rad, scale, t, rmse


def _resample_polyline_2d(pts_2d: np.ndarray, k: int = TRAJ_RESAMPLE_K) -> tuple[np.ndarray, float]:
    arr = np.asarray(pts_2d, dtype=np.float64)
    segs = np.linalg.norm(np.diff(arr, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(segs)])
    total = float(cum[-1])
    if total <= 1e-6:
        raise ValueError("Degenerate zero-length 2D polyline.")
    ts = np.linspace(0.0, total, max(2, k))
    return np.column_stack([np.interp(ts, cum, arr[:, 0]), np.interp(ts, cum, arr[:, 1])]), total


def extract_camera_up_prior(w2c_matrices: list[np.ndarray] | np.ndarray) -> np.ndarray | None:
    """Derive unit world-up vector from COLMAP w2c matrices (row 1 is image-down -> world-up is -mean(row 1))."""
    if len(w2c_matrices) == 0:
        return None
    downs: list[np.ndarray] = []
    for m in w2c_matrices:
        arr = np.asarray(m, dtype=np.float64)
        vec = arr[1, :3]
        n = float(np.linalg.norm(vec))
        if np.all(np.isfinite(vec)) and n > 1e-6:
            downs.append(vec / n)
    if not downs:
        return None
    mean_down = np.mean(np.vstack(downs), axis=0)
    mn = float(np.linalg.norm(mean_down))
    if mn < 0.5:
        return None
    return (-mean_down / mn).astype(np.float64)


def _estimate_gravity_plane_yup(
    pts_raw: np.ndarray,
    camera_centers: np.ndarray,
    camera_up_prior: np.ndarray | None = None,
    max_up_angle_deg: float = 20.0,
) -> tuple[np.ndarray, float, float]:
    """Fit ground plane via RANSAC in raw space and return (R_level_to_yup, init_scale, ground_y_scaled)."""
    up_prior = None
    if camera_up_prior is not None:
        v = np.asarray(camera_up_prior, dtype=np.float64)
        up_prior = v / (np.linalg.norm(v) + 1e-12)
    cos_max = math.cos(math.radians(max_up_angle_deg)) if up_prior is not None else -1.0

    rng = np.random.default_rng(17)
    sample = pts_raw[rng.choice(len(pts_raw), size=min(len(pts_raw), 4000), replace=False)]
    span = max(float(np.linalg.norm(np.percentile(sample, 95, axis=0) - np.percentile(sample, 5, axis=0))), 1e-3)
    inlier_tol = max(0.015, 0.005 * span)
    min_cam_h = max(1e-4, 0.5 * inlier_tol)

    pools: list[tuple[np.ndarray, int]] = []
    if up_prior is not None:
        R_p = _rotation_between_vectors(up_prior, np.array([0.0, 1.0, 0.0]))
        pts_u = sample @ R_p.T
        cams_u = camera_centers @ R_p.T
        xz_tree = cKDTree(cams_u[:, [0, 2]])
        d_xz, idx_c = xz_tree.query(pts_u[:, [0, 2]])
        below_near = (pts_u[:, 1] < cams_u[idx_c, 1]) & (d_xz <= max(0.25 * span, 1.0))
        if int(below_near.sum()) >= 60:
            pools.append((sample[below_near], 400))
        pools.append((sample, 240))
    else:
        pools.append((sample, 360))

    best_n: np.ndarray | None = None
    best_d = 0.0
    best_cnt = -1

    for pool, n_iters in pools:
        if len(pool) < 3:
            continue
        for _ in range(n_iters):
            i0, i1, i2 = rng.choice(len(pool), size=3, replace=False)
            p0, p1, p2 = pool[i0], pool[i1], pool[i2]
            nrm = np.cross(p1 - p0, p2 - p0)
            nl = float(np.linalg.norm(nrm))
            if nl < 1e-9:
                continue
            nrm /= nl
            d = -float(np.dot(nrm, p0))
            cam_s = camera_centers @ nrm + d
            if float(np.median(cam_s)) < 0.0:
                nrm, d, cam_s = -nrm, -d, -cam_s
            if up_prior is not None and float(np.dot(nrm, up_prior)) < cos_max:
                continue
            med_h = float(np.median(cam_s))
            if med_h <= min_cam_h or float(np.percentile(cam_s, 5)) <= 0.0:
                continue
            if float(np.std(cam_s)) > 0.25 * med_h:
                continue
            signed = sample @ nrm + d
            if float((signed < -2.0 * inlier_tol).mean()) > 0.08:
                continue
            cnt = int((np.abs(signed) <= inlier_tol).sum())
            if cnt > best_cnt:
                best_cnt, best_n, best_d = cnt, nrm, d
        if best_n is not None and best_cnt >= 20:
            break

    if best_n is None or best_cnt < 20:
        if up_prior is None:
            raise ValueError("Failed to find ground plane and no camera_up_prior provided.")
        R_level = _rotation_between_vectors(up_prior, np.array([0.0, 1.0, 0.0]))
        cams_u = camera_centers @ R_level.T
        pts_u = pts_raw @ R_level.T
        gz_raw = float(np.percentile(pts_u[:, 1], 5))
        med_h = max(float(np.median(cams_u[:, 1] - gz_raw)), 0.1)
        s0 = TARGET_EYE_HEIGHT_M / med_h
        return R_level, float(s0), float(gz_raw * s0)

    # Refine normal via SVD on inliers
    inliers = np.abs(sample @ best_n + best_d) <= inlier_tol
    if int(inliers.sum()) >= 20:
        ip = sample[inliers]
        _, _, vt = np.linalg.svd(ip - ip.mean(axis=0), full_matrices=False)
        rn = vt[-1]
        if float(np.dot(rn, best_n)) < 0.0:
            rn = -rn
        rn /= np.linalg.norm(rn) + 1e-12
        rd = -float(np.dot(rn, ip.mean(axis=0)))
        if up_prior is None or float(np.dot(rn, up_prior)) >= cos_max:
            best_n, best_d = rn, rd

    R_level = _rotation_between_vectors(best_n, np.array([0.0, 1.0, 0.0]))
    pts_g = pts_raw @ R_level.T
    g_in = np.abs(pts_raw @ best_n + best_d) <= inlier_tol
    gz_raw = float(np.median(pts_g[g_in, 1])) if int(g_in.sum()) >= 10 else float(np.percentile(pts_g[:, 1], 10))
    cams_g = camera_centers @ R_level.T
    med_h = max(float(np.median(cams_g[:, 1] - gz_raw)), 1e-4)
    s0 = TARGET_EYE_HEIGHT_M / med_h
    return R_level, float(s0), float(gz_raw * s0)


def estimate_cloud_scale_ratio(
    points_enu: np.ndarray,
    reference_enu: np.ndarray,
    anchor_enu: np.ndarray | None = None,
) -> float:
    """Non-circular radial extent diagnostic: p90 radial dispersion of cloud vs full reference around a shared anchor.

    Note: reflects scene coverage/composition as well as metric scale, and responds reliably to uniform rescaling
    (unlike nearest-neighbor-filtered span ratios, a 0.5x or 1.8x mis-scaled cloud yields ~0.50 or ~1.80).
    """
    pts = np.asarray(points_enu, dtype=np.float64).reshape(-1, 3)
    ref = np.asarray(reference_enu, dtype=np.float64).reshape(-1, 3)
    pts = pts[np.all(np.isfinite(pts), axis=1)]
    ref = ref[np.all(np.isfinite(ref), axis=1)]
    if len(pts) < 10 or len(ref) < 10:
        return 1.0
    if anchor_enu is not None:
        center = np.asarray(anchor_enu, dtype=np.float64).reshape(3)
    else:
        center = np.median(ref, axis=0)
    r_pts = float(np.percentile(np.linalg.norm(pts - center[None, :], axis=1), 90))
    r_ref = float(np.percentile(np.linalg.norm(ref - center[None, :], axis=1), 90))
    if r_ref <= 1e-4:
        return 1.0
    return float(r_pts / r_ref)


def evaluate_lidar_geometry(
    points_enu: np.ndarray,
    lidar_ground_enu: np.ndarray,
    lidar_facade_enu: np.ndarray,
    *,
    lod2_facade_enu: np.ndarray | None = None,
    camera_centers_enu: np.ndarray | None = None,
    ground_y_max_m: float = 1.0,
    facade_y_min_m: float = 1.5,
    inlier_thresh_m: float = 0.75,
    max_eval_points: int = 40_000,
) -> dict[str, Any]:
    """Canonical unified 3D metric geometry evaluator shared by `train_50m.py` and `run_local_brush.py`.

    Reports BOTH truncated inlier RMSE (<= `inlier_thresh_m`) AND untruncated p50/p90 + inlier fitness,
    keeps pure 2025 LiDAR building points strictly separate from LoD2.2 wall samples (`lod2_facade_*`),
    and computes a non-circular `estimated_scale_ratio` over the un-cropped point cloud.
    """
    pts_full = np.asarray(points_enu, dtype=np.float64)
    lg = np.asarray(lidar_ground_enu, dtype=np.float64)
    lf = np.asarray(lidar_facade_enu, dtype=np.float64)
    if pts_full.ndim != 2 or pts_full.shape[1] != 3 or len(pts_full) == 0:
        raise ValueError("points_enu must be non-empty (N, 3).")
    if len(lg) < 5 or len(lf) < 5:
        raise ValueError("Both lidar_ground_enu and lidar_facade_enu need >= 5 points.")

    all_ref = np.vstack([lg, lf])
    anchor = np.median(np.asarray(camera_centers_enu, dtype=np.float64).reshape(-1, 3), axis=0) if camera_centers_enu is not None and len(camera_centers_enu) > 0 else np.median(all_ref, axis=0)
    # Non-circular scale check on the raw cloud BEFORE envelope cropping so mis-scaled clouds cannot hide behind cropping
    est_scale = estimate_cloud_scale_ratio(pts_full, all_ref, anchor_enu=anchor)

    pts = pts_full
    if len(pts) > max_eval_points:
        rng = np.random.default_rng(13)
        pts = pts[rng.choice(len(pts), size=max_eval_points, replace=False)]

    # Restrict per-surface distance stats to points inside the 50m horizontal envelope
    xmin, zmin = all_ref[:, 0].min() - 0.5, all_ref[:, 2].min() - 0.5
    xmax, zmax = all_ref[:, 0].max() + 0.5, all_ref[:, 2].max() + 0.5
    in_env = (pts[:, 0] >= xmin) & (pts[:, 0] <= xmax) & (pts[:, 2] >= zmin) & (pts[:, 2] <= zmax)
    if int(in_env.sum()) >= 20:
        pts = pts[in_env]

    # Measure vertical height relative to IDW-interpolated local LiDAR ground
    k_g = min(4, len(lg))
    lg_xz_tree = cKDTree(lg[:, [0, 2]])
    d_xz, near_g = lg_xz_tree.query(pts[:, [0, 2]], k=k_g)
    if k_g == 1:
        d_xz = d_xz[:, None]
        near_g = near_g[:, None]
    w_g = 1.0 / np.maximum(d_xz, 1e-4)
    local_gy = np.sum(w_g * lg[near_g, 1], axis=1) / np.sum(w_g, axis=1)
    min_dxz = d_xz[:, 0]
    h_above_ground = pts[:, 1] - local_gy

    is_g = (h_above_ground <= ground_y_max_m) & (min_dxz <= 1.5)
    is_f = h_above_ground >= facade_y_min_m

    tree_g = cKDTree(lg)
    tree_f = cKDTree(lf)
    tree_all = cKDTree(all_ref)

    def _stats(dists: np.ndarray) -> tuple[float | None, float | None, float | None, float]:
        if len(dists) == 0:
            return None, None, None, 0.0
        inl = dists <= inlier_thresh_m
        rmse = float(np.sqrt(np.mean(dists[inl] ** 2))) if np.any(inl) else None
        p50 = float(np.percentile(dists, 50))
        p90 = float(np.percentile(dists, 90))
        fit = float(inl.mean())
        return rmse, p50, p90, fit

    def _r4(val: float | None) -> float | None:
        return round(float(val), 4) if val is not None else None

    dg_vert = np.abs(h_above_ground[is_g]) if np.any(is_g) else np.empty(0)
    dg_nn = tree_g.query(pts[is_g], workers=-1)[0] if np.any(is_g) else np.empty(0)
    df_lidar = tree_f.query(pts[is_f], workers=-1)[0] if np.any(is_f) else np.empty(0)
    da = tree_all.query(pts, workers=-1)[0]

    g_rmse, g_p50, g_p90, g_fit = _stats(dg_vert)
    g_nn_rmse, _, _, _ = _stats(dg_nn)
    lb_rmse, lb_p50, lb_p90, lb_fit = _stats(df_lidar)
    all_rmse, all_p50, all_p90, all_fit = _stats(da)

    out: dict[str, Any] = {
        "inlier_thresh_m": float(inlier_thresh_m),
        "lidar_ground_rmse_m": _r4(g_rmse),
        "lidar_ground_p50_m": _r4(g_p50),
        "lidar_ground_p90_m": _r4(g_p90),
        "lidar_ground_fitness": round(g_fit, 4),
        "lidar_ground_nn3d_rmse_m": _r4(g_nn_rmse),
        # Pure 2025 LiDAR building/wall metrics (ZERO LoD2 mixed in)
        "lidar_building_rmse_m": _r4(lb_rmse),
        "lidar_building_p50_m": _r4(lb_p50),
        "lidar_building_p90_m": _r4(lb_p90),
        "lidar_building_fitness": round(lb_fit, 4),
        # Legacy alias kept strictly identical to pure LiDAR building metrics
        "lidar_facade_rmse_m": _r4(lb_rmse),
        "lidar_facade_p50_m": _r4(lb_p50),
        "lidar_facade_p90_m": _r4(lb_p90),
        "lidar_facade_fitness": round(lb_fit, 4),
        "lod2_facade_rmse_m": None,
        "lod2_facade_p50_m": None,
        "lod2_facade_p90_m": None,
        "lod2_facade_fitness": None,
        "icp_rmse_m": _r4(all_rmse),
        "p50_error_m": _r4(all_p50),
        "p90_error_m": _r4(all_p90),
        "overall_fitness": round(all_fit, 4),
        "estimated_scale_ratio": round(est_scale, 4),
        "evaluated_ground_pts": int(is_g.sum()),
        "evaluated_facade_pts": int(is_f.sum()),
    }

    if lod2_facade_enu is not None:
        lw = np.asarray(lod2_facade_enu, dtype=np.float64)
        if lw.ndim == 2 and lw.shape[1] == 3 and len(lw) >= 5 and np.any(is_f):
            df_lod2 = cKDTree(lw).query(pts[is_f], workers=-1)[0]
            l2_rmse, l2_p50, l2_p90, l2_fit = _stats(df_lod2)
            out["lod2_facade_rmse_m"] = _r4(l2_rmse)
            out["lod2_facade_p50_m"] = _r4(l2_p50)
            out["lod2_facade_p90_m"] = _r4(l2_p90)
            out["lod2_facade_fitness"] = round(l2_fit, 4)

    return out


def align_points_to_lidar_enu(
    scan_pts: np.ndarray,
    camera_centers: np.ndarray,
    lidar_ground_enu: np.ndarray,
    lidar_facade_enu: np.ndarray,
    *,
    camera_up_prior: np.ndarray | None = None,
    walk_path_xz_enu: np.ndarray | None = None,
    extra_facade_icp_enu: np.ndarray | None = None,
    scale_bounds: tuple[float, float] | None = None,
    max_gravity_tilt_deg: float = 12.0,
    yaw_steps: int = 24,
) -> dict[str, Any]:
    """Register arbitrary-scale SfM points & cameras to 50m LiDAR directly in `enu_yup_rhs`.

    Returns exact right-handed Sim(3) (`scale`, `rotation_3x3`, `translation_3`, `matrix_enu_4x4`)
    plus ground/facade RMSE & p90 measured strictly against `lidar_ground_enu` and `lidar_facade_enu`.
    """
    pts = np.asarray(scan_pts, dtype=np.float64)
    cams = np.asarray(camera_centers, dtype=np.float64)
    lg = np.asarray(lidar_ground_enu, dtype=np.float64)
    lf = np.asarray(lidar_facade_enu, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) < 30:
        raise ValueError(f"Expected (N>=30, 3) scan_pts, got {pts.shape}.")
    if cams.ndim != 2 or cams.shape[1] != 3 or len(cams) < 2:
        raise ValueError(f"Expected (M>=2, 3) camera_centers, got {cams.shape}.")
    if len(lg) < 20 or len(lf) < 20:
        raise ValueError("Both lidar_ground_enu and lidar_facade_enu require >= 20 points.")

    rng = np.random.default_rng(7)
    src_raw = pts[rng.choice(len(pts), size=min(len(pts), 6000), replace=False)]

    # Step 1: Level raw cloud to +Y up using camera_up_prior + ground-plane RANSAC
    R_level, s_eye, gy_eye = _estimate_gravity_plane_yup(
        src_raw, cams, camera_up_prior=camera_up_prior, max_up_angle_deg=20.0
    )
    use_traj = walk_path_xz_enu is not None and len(walk_path_xz_enu) >= 2
    s0 = s_eye
    gy_scaled = gy_eye
    yaw_list: list[float]
    xz_offsets: np.ndarray
    anchor_xz_target: np.ndarray

    cams_lvl = cams @ R_level.T
    if use_traj:
        path_q, path_len_m = _resample_polyline_2d(np.asarray(walk_path_xz_enu, dtype=np.float64))
        cams_xz_res, cam_len = _resample_polyline_2d(cams_lvl[:, [0, 2]])
        yaw_init, s_um, _, _ = _umeyama_2d_xz(cams_xz_res, path_q)
        s_arc = path_len_m / max(cam_len, 1e-6)
        s0 = s_um if (0.65 * s_arc <= s_um <= 1.45 * s_arc) else s_arc
        gy_scaled = (gy_eye / max(s_eye, 1e-9)) * s0
        # Ensure camera height above gy_scaled is sensible; if not, re-anchor gy_scaled from eye height
        cam_h_chk = float(np.median(cams_lvl[:, 1] * s0 - gy_scaled))
        if not (0.75 <= cam_h_chk <= 2.45):
            gy_scaled = float(np.median(cams_lvl[:, 1] * s0)) - TARGET_EYE_HEIGHT_M
        yaw_list = [yaw_init + math.radians(d) for d in (-20.0, -12.0, -6.0, 0.0, 6.0, 12.0, 20.0)]
        xz_offsets = np.array([(ox, oz) for ox in (-8.0, -4.0, 0.0, 4.0, 8.0) for oz in (-8.0, -4.0, 0.0, 4.0, 8.0)], dtype=np.float64)
        anchor_xz_target = path_q.mean(axis=0)
        eff_scale_bounds = scale_bounds or (0.50, 1.50)
        coarse_scales = (0.60, 0.78, 0.95, 1.12, 1.32)
    else:
        yaw_list = [2.0 * math.pi * k / yaw_steps for k in range(yaw_steps)]
        xz_offsets = np.array([(ox, oz) for ox in (-10.0, -3.5, 3.5, 10.0) for oz in (-10.0, -3.5, 3.5, 10.0)], dtype=np.float64)
        anchor_xz_target = lg[:, [0, 2]].mean(axis=0)
        eff_scale_bounds = scale_bounds or (0.55, 1.55)
        coarse_scales = (0.65, 0.82, 1.0, 1.22, 1.45)

    coarse_scales = tuple(s for s in coarse_scales if eff_scale_bounds[0] <= s <= eff_scale_bounds[1]) or (1.0,)

    src_grav = (src_raw @ R_level.T) * s0
    cams_grav = cams_lvl * s0
    src_h_base = src_grav[:, 1] - gy_scaled

    dst_g = lg
    dst_f_icp = np.vstack([lf, np.asarray(extra_facade_icp_enu, dtype=np.float64)]) if extra_facade_icp_enu is not None and len(extra_facade_icp_enu) > 0 else lf
    tree_g = cKDTree(dst_g)
    tree_f = cKDTree(dst_f_icp)
    lg_xz_tree = cKDTree(dst_g[:, [0, 2]])
    target_gy = float(np.median(dst_g[:, 1]))

    scale_masks: dict[float, tuple[np.ndarray, np.ndarray]] = {}
    coarse_subs: dict[float, tuple[np.ndarray, np.ndarray]] = {}
    valid_scales: list[float] = []
    for sc in coarse_scales:
        mg = (src_h_base * sc) <= 1.0
        mf = (src_h_base * sc) >= 1.5
        if int(mg.sum()) >= 15 and int(mf.sum()) >= 25:
            scale_masks[sc] = (mg, mf)
            gp, fp = src_grav[mg], src_grav[mf]
            coarse_subs[sc] = (gp[:: max(1, len(gp) // 140)], fp[:: max(1, len(fp) // 220)])
            valid_scales.append(sc)
    if not valid_scales:
        raise ValueError("Insufficient ground or vertical facade points in scan for Sim(3) alignment.")

    cos_max_tilt = math.cos(math.radians(max_gravity_tilt_deg))
    n_off = len(xz_offsets)
    candidates: list[tuple[float, np.ndarray, float, np.ndarray]] = []

    for yaw in yaw_list:
        R_yaw = _rot_y(yaw)
        anchor_src_xz = (cams_grav if use_traj else src_grav) @ R_yaw.T
        rot_xz = anchor_src_xz[:, [0, 2]].mean(axis=0)

        best_off = (0.0, 0.0)
        best_sc = valid_scales[0]
        best_cost = float("inf")
        for sc in valid_scales:
            sub_g, sub_f = coarse_subs[sc]
            sg_r = sc * (sub_g @ R_yaw.T)
            sf_r = sc * (sub_f @ R_yaw.T)
            t0s = np.column_stack(
                [
                    anchor_xz_target[0] + xz_offsets[:, 0] - sc * rot_xz[0],
                    np.full(n_off, target_gy - sc * gy_scaled, dtype=np.float64),
                    anchor_xz_target[1] + xz_offsets[:, 1] - sc * rot_xz[1],
                ]
            )
            dg_all = tree_g.query((sg_r[None, :, :] + t0s[:, None, :]).reshape(-1, 3), workers=-1)[0]
            df_all = tree_f.query((sf_r[None, :, :] + t0s[:, None, :]).reshape(-1, 3), workers=-1)[0]
            med_dg = np.median(dg_all.reshape(n_off, len(sg_r)), axis=1)
            med_df = np.median(df_all.reshape(n_off, len(sf_r)), axis=1)
            costs = 0.35 * med_dg + 0.65 * med_df + 0.35 * abs(math.log(sc))
            bi = int(np.argmin(costs))
            if float(costs[bi]) < best_cost:
                best_cost = float(costs[bi])
                best_off = (float(xz_offsets[bi, 0]), float(xz_offsets[bi, 1]))
                best_sc = sc

        R_cur = R_yaw.copy()
        s_cur = best_sc
        t_cur = np.array(
            [
                anchor_xz_target[0] + best_off[0] - s_cur * rot_xz[0],
                target_gy - s_cur * gy_scaled,
                anchor_xz_target[1] + best_off[1] - s_cur * rot_xz[1],
            ],
            dtype=np.float64,
        )
        is_g, is_f = scale_masks[best_sc]

        # Phase A: Rigid SE(3) coarse lock (with gravity & camera-height stabilization)
        for it in range(16):
            pts_cur = s_cur * (src_grav @ R_cur.T) + t_cur
            dg, ig = tree_g.query(pts_cur[is_g], workers=-1)
            df, if_ = tree_f.query(pts_cur[is_f], workers=-1)
            thr = 6.0 if it < 5 else (2.5 if it < 11 else 1.0)
            mg, mf = dg <= thr, df <= thr
            if int(mg.sum()) + int(mf.sum()) < 30 or int(mf.sum()) < 15:
                break
            src_m = np.vstack([src_grav[is_g][mg], src_grav[is_f][mf]])
            dst_m = np.vstack([dst_g[ig[mg]], dst_f_icp[if_[mf]]])
            R_cur, s_cur, t_cur = _umeyama_sim3(src_m, dst_m, scale_bounds=(s_cur, s_cur))
            R_cur = _clamp_rotation_upright(R_cur, cos_max_tilt)
            cams_now = s_cur * (cams_grav @ R_cur.T) + t_cur
            _, cg_idx = lg_xz_tree.query(cams_now[:, [0, 2]])
            cam_h_now = float(np.median(cams_now[:, 1] - dst_g[cg_idx, 1]))
            clamped_h = float(np.clip(cam_h_now, CAM_HEIGHT_BOUNDS_M[0], CAM_HEIGHT_BOUNDS_M[1]))
            t_cur[1] += clamped_h - cam_h_now

        # Phase B: Bounded Sim(3) fine lock (with gravity & camera-height stabilization)
        for it in range(28):
            is_g = (src_h_base * s_cur) <= 1.0
            is_f = (src_h_base * s_cur) >= 1.5
            if int(is_g.sum()) < 10 or int(is_f.sum()) < 20:
                break
            pts_cur = s_cur * (src_grav @ R_cur.T) + t_cur
            dg, ig = tree_g.query(pts_cur[is_g], workers=-1)
            df, if_ = tree_f.query(pts_cur[is_f], workers=-1)
            thr = 2.0 if it < 6 else (1.0 if it < 14 else (0.5 if it < 22 else 0.3))
            mg, mf = dg <= thr, df <= thr
            if int(mg.sum()) + int(mf.sum()) < 30 or int(mf.sum()) < 20:
                break
            src_m = np.vstack([src_grav[is_g][mg], src_grav[is_f][mf]])
            dst_m = np.vstack([dst_g[ig[mg]], dst_f_icp[if_[mf]]])
            R_cur, s_cur, t_cur = _umeyama_sim3(src_m, dst_m, scale_bounds=eff_scale_bounds)
            R_cur = _clamp_rotation_upright(R_cur, cos_max_tilt)
            cams_now = s_cur * (cams_grav @ R_cur.T) + t_cur
            _, cg_idx = lg_xz_tree.query(cams_now[:, [0, 2]])
            cam_h_now = float(np.median(cams_now[:, 1] - dst_g[cg_idx, 1]))
            clamped_h = float(np.clip(cam_h_now, CAM_HEIGHT_BOUNDS_M[0], CAM_HEIGHT_BOUNDS_M[1]))
            t_cur[1] += clamped_h - cam_h_now

        # Gravity tilt & physical camera height guard
        if float(R_cur[1, 1]) < cos_max_tilt:
            continue
        cams_cand = s_cur * (cams_grav @ R_cur.T) + t_cur
        _, cg_idx = lg_xz_tree.query(cams_cand[:, [0, 2]])
        cam_h = float(np.median(cams_cand[:, 1] - dst_g[cg_idx, 1]))
        if not (CAM_HEIGHT_BOUNDS_M[0] <= cam_h <= CAM_HEIGHT_BOUNDS_M[1]):
            continue

        pts_fin = s_cur * (src_grav @ R_cur.T) + t_cur
        is_g_f = (src_h_base * s_cur) <= 1.0
        is_f_f = (src_h_base * s_cur) >= 1.5
        if int(is_f_f.sum()) < 20:
            continue
        dg = tree_g.query(pts_fin[is_g_f], workers=-1)[0] if np.any(is_g_f) else np.array([9.0])
        df = tree_f.query(pts_fin[is_f_f], workers=-1)[0]
        g_fit = float((dg <= 0.5).mean())
        f_fit = float((df <= 0.5).mean())
        p90 = float(np.percentile(np.concatenate([dg, df]), 90))
        score = 0.4 * g_fit + 0.6 * f_fit - 0.25 * min(p90, 5.0) - 0.05 * abs(math.log(max(s_cur, 1e-6)))
        candidates.append((score, R_cur, s_cur, t_cur))

    if not candidates:
        raise RuntimeError("Sim(3) alignment failed: no upright candidate within gravity/height bounds.")

    candidates.sort(key=lambda c: c[0], reverse=True)
    _, R_rel, s_rel, t_rel = candidates[0]

    total_scale = float(s_rel * s0)
    R_total = R_rel @ R_level
    t_total = t_rel.astype(np.float64)
    T_enu = np.eye(4, dtype=np.float64)
    T_enu[:3, :3] = total_scale * R_total
    T_enu[:3, 3] = t_total

    aligned_pts = total_scale * (src_raw @ R_total.T) + t_total
    aligned_cams = total_scale * (cams @ R_total.T) + t_total
    _, cam_g_idx = lg_xz_tree.query(aligned_cams[:, [0, 2]])
    cam_h_med = float(np.median(aligned_cams[:, 1] - dst_g[cam_g_idx, 1]))
    gravity_tilt_deg = math.degrees(math.acos(float(np.clip(R_rel[1, 1], -1.0, 1.0))))

    geom_eval = evaluate_lidar_geometry(
        aligned_pts,
        lg,
        lf,
        lod2_facade_enu=extra_facade_icp_enu,
        camera_centers_enu=aligned_cams,
    )
    out = {
        "coord_frame": "enu_yup_rhs",
        "lidar_used_for_alignment": True,
        "lod2_used_for_alignment_icp": bool(extra_facade_icp_enu is not None and len(extra_facade_icp_enu) > 0),
        "scale_to_meters": round(total_scale, 6),
        "rotation_3x3": [[round(float(v), 8) for v in row] for row in R_total],
        "translation_3": [round(float(v), 6) for v in t_total],
        "matrix_enu_4x4": [round(float(v), 6) for v in T_enu.ravel()],
        "gravity_tilt_deg": round(gravity_tilt_deg, 2),
        "implied_camera_height_m": round(cam_h_med, 3),
        "aligned_bbox_min_enu": [round(float(v), 3) for v in aligned_pts.min(axis=0)],
        "aligned_bbox_max_enu": [round(float(v), 3) for v in aligned_pts.max(axis=0)],
        **geom_eval,
    }
    return out


def load_square_geometry_targets(square_dir: Path) -> dict[str, np.ndarray | None]:
    """Load strictly separated pure 2025 LiDAR ground/building clouds AND LoD2.2 wall samples."""
    from lab.spz_io import read_pointcloud_ply

    pc = read_pointcloud_ply(square_dir / "lidar_50m.ply")
    pos = pc["positions"].astype(np.float64)
    cls = pc.get("classification")
    if cls is None:
        raise ValueError("lidar_50m.ply missing classification property.")
    lg = pos[cls == 2]
    lb = pos[(cls == 6) | ((cls == 1) & (pos[:, 1] >= 1.2))]
    walls_npy = square_dir / "lod2_walls_enu.npy"
    lod2_walls = np.load(walls_npy, allow_pickle=False).astype(np.float64) if walls_npy.is_file() else None
    if lod2_walls is not None and len(lod2_walls) == 0:
        lod2_walls = None
    return {
        "lidar_ground_enu": lg,
        "lidar_building_enu": lb,
        "lod2_facade_enu": lod2_walls,
    }


def load_square_lidar_targets(square_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load pure 2025 LiDAR `(lidar_ground_enu, lidar_building_enu)` clouds (ZERO LoD2 mixed in)."""
    t = load_square_geometry_targets(square_dir)
    assert t["lidar_ground_enu"] is not None and t["lidar_building_enu"] is not None
    return t["lidar_ground_enu"], t["lidar_building_enu"]


# ─────────────────────────── Photometric Evaluation (PSNR / SSIM) ───────────────────────────
def _to_float01(img: np.ndarray) -> np.ndarray:
    arr = np.asarray(img)
    if arr.dtype == np.uint8:
        return arr.astype(np.float64) / 255.0
    out = arr.astype(np.float64)
    if out.max() > 1.5:
        out = out / 255.0
    return np.clip(out, 0.0, 1.0)


def compute_masked_psnr(pred: np.ndarray, gt: np.ndarray, mask: np.ndarray | None = None) -> float:
    """Compute PSNR (dB) over valid pixels (mask == True or > 0.5). Returns 100.0 for exact match."""
    p = _to_float01(pred)
    g = _to_float01(gt)
    if p.shape != g.shape:
        raise ValueError(f"pred shape {p.shape} != gt shape {g.shape}")
    diff2 = (p - g) ** 2
    if mask is not None:
        m = np.asarray(mask) > 0.5
        if m.ndim == 2 and p.ndim == 3:
            m = np.broadcast_to(m[:, :, None], p.shape)
        if not np.any(m):
            return 0.0
        mse = float(np.mean(diff2[m]))
    else:
        mse = float(np.mean(diff2))
    if mse <= 1e-12:
        return 100.0
    return float(-10.0 * math.log10(mse))


def compute_masked_ssim(
    pred: np.ndarray,
    gt: np.ndarray,
    mask: np.ndarray | None = None,
    sigma: float = 1.5,
) -> float:
    """Compute zero-bleed structural similarity (SSIM) over valid pixels via normalized Gaussian convolution."""
    p = _to_float01(pred)
    g = _to_float01(gt)
    if p.shape != g.shape or p.ndim != 3:
        raise ValueError(f"Expected matching (H, W, C) images, got {p.shape} and {g.shape}.")
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2

    if mask is not None:
        m_bool = np.asarray(mask) > 0.5
        if m_bool.ndim == 3:
            m_bool = m_bool[:, :, 0]
        if not np.any(m_bool):
            return 0.0
        m_f = m_bool.astype(np.float64)
        w = np.maximum(gaussian_filter(m_f, sigma=sigma), 1e-12)
    else:
        m_bool = None
        m_f = None
        w = None

    ssim_channels = []
    for ch in range(p.shape[2]):
        x, y = p[:, :, ch], g[:, :, ch]
        if m_f is not None and w is not None:
            xm = x * m_f
            ym = y * m_f
            mu_x = gaussian_filter(xm, sigma=sigma) / w
            mu_y = gaussian_filter(ym, sigma=sigma) / w
            sig_x2 = np.maximum(gaussian_filter(xm * x, sigma=sigma) / w - mu_x * mu_x, 0.0)
            sig_y2 = np.maximum(gaussian_filter(ym * y, sigma=sigma) / w - mu_y * mu_y, 0.0)
            sig_xy = gaussian_filter(xm * y, sigma=sigma) / w - mu_x * mu_y
        else:
            mu_x = gaussian_filter(x, sigma=sigma)
            mu_y = gaussian_filter(y, sigma=sigma)
            sig_x2 = np.maximum(gaussian_filter(x * x, sigma=sigma) - mu_x * mu_x, 0.0)
            sig_y2 = np.maximum(gaussian_filter(y * y, sigma=sigma) - mu_y * mu_y, 0.0)
            sig_xy = gaussian_filter(x * y, sigma=sigma) - mu_x * mu_y
        num = (2.0 * mu_x * mu_y + c1) * (2.0 * sig_xy + c2)
        den = (mu_x * mu_x + mu_y * mu_y + c1) * (sig_x2 + sig_y2 + c2)
        ssim_channels.append(num / np.maximum(den, 1e-12))

    ssim_map = np.mean(np.stack(ssim_channels, axis=-1), axis=-1)
    if m_bool is not None:
        return float(np.mean(ssim_map[m_bool]))
    return float(np.mean(ssim_map))


def evaluate_heldout_renders(
    pred_dir: Path,
    gt_dir: Path,
    frame_names: list[str],
    mask_dir: Path | None = None,
) -> dict[str, Any]:
    """Evaluate a list of held-out frame renders against ground-truth frames (with optional binary masks)."""
    per_frame: list[dict[str, Any]] = []
    for name in frame_names:
        gt_p = gt_dir / name
        pred_p = pred_dir / name
        if not pred_p.exists():
            # Allow PNG prediction matching JPG ground truth stem
            alt = pred_dir / (Path(name).stem + ".png")
            if alt.exists():
                pred_p = alt
        if not gt_p.exists() or not pred_p.exists():
            continue
        gt_arr = np.asarray(Image.open(gt_p).convert("RGB"))
        pred_img = Image.open(pred_p).convert("RGB")
        if pred_img.size != (gt_arr.shape[1], gt_arr.shape[0]):
            pred_img = pred_img.resize((gt_arr.shape[1], gt_arr.shape[0]), Image.Resampling.BILINEAR)
        pred_arr = np.asarray(pred_img)
        mask_arr: np.ndarray | None = None
        if mask_dir is not None:
            for cand in (mask_dir / name, mask_dir / (Path(name).stem + ".png")):
                if cand.exists():
                    m_img = Image.open(cand).convert("L")
                    if m_img.size != (gt_arr.shape[1], gt_arr.shape[0]):
                        m_img = m_img.resize((gt_arr.shape[1], gt_arr.shape[0]), Image.Resampling.NEAREST)
                    mask_arr = np.asarray(m_img) > 127
                    break
        psnr = compute_masked_psnr(pred_arr, gt_arr, mask=mask_arr)
        ssim = compute_masked_ssim(pred_arr, gt_arr, mask=mask_arr)
        per_frame.append({"frame": name, "psnr_db": round(psnr, 3), "ssim": round(ssim, 4)})

    if not per_frame:
        return {"count": 0, "heldout_psnr_db": None, "heldout_ssim": None, "frames": []}
    return {
        "count": len(per_frame),
        "heldout_psnr_db": round(float(np.mean([f["psnr_db"] for f in per_frame])), 3),
        "heldout_ssim": round(float(np.mean([f["ssim"] for f in per_frame])), 4),
        "frames": per_frame,
    }
