#!/usr/bin/env python3
"""Fast 50m x 50m Vilnius Walk-In 3DGS Experiment Runner (`Exp 0 -> Exp 6`).

Pure-Python implementation of the scientific ablation ladder on the pre-aligned metric
`enu_yup_rhs` 50m Vilniaus g. square (`data/square_50m/`):
  - exp0: v1.5 baseline (L1+MSE, SH0, DefaultStrategy, no sky mask, classic rasterizer)
  - exp1: 0.8*L1 + 0.2*(1-SSIM) + sky alpha suppression (0.05, v1.6 SfM-vetoed / SegFormer-b0)
  - exp2: SH degree 3 (progressive warmup + f_rest_0..44) + Mip-Splatting (`antialiased`)
  - exp3: Per-image exposure harmonization (`fused_bilagrid`) + TV loss (10.0) + identity anchor (0.1)
  - exp4: `MCMCStrategy(cap_max=500_000, opacity_reg=0.01, scale_reg=0.01)`
  - exp5: Pre-aligned metric LiDAR (`SfM U Ortho-RGB LiDAR` init) + `RGB+ED` occluded LiDAR depth
          + thin-axis scale-flattening (`lambda_flat`)
  - exp6: `OPENCV` + `3DGUT` (`with_ut=True, with_eval3d=True`, `MCMCStrategy`, 3-ch `RGB`, `pose_opt=False`)
          + `.ply` vs `.spz` real post-decode evaluation
  - champion_50m: Empirically proven synthesis (`exp2` `DefaultStrategy` + `SH3` + Mip `antialiased`
          + `SfM U Ortho-RGB LiDAR` init + `RGB+ED` occluded depth + `lambda_flat=0.01`, `10,000` steps default / `20,000` HQ)

Works without PyTorch/CUDA for config resolution, COLMAP/PLY/LiDAR utilities, dry-run checks,
and offline evaluation; lazy-imports `torch` and `gsplat` only when GPU training executes.
"""
from __future__ import annotations

import argparse
import dataclasses
import importlib.util
import json
import math
import shutil
import struct
import subprocess
import sys
import time
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from experiments.v16_primitives import (
    build_gaussian_ssim_kernels_torch,
    compute_masked_psnr_ssim,
    compute_means_lr,
    compute_opencv_undistort_maps,
    compute_robust_scene_scale,
    compute_simple_radial_undistort_maps,
    compute_v16_loss_torch,
    estimate_sky_mask,
    prune_gaussians_for_export,
    resolve_densification_config,
    split_train_eval_indices,
    undistort_frame_and_masks,
    veto_sky_mask_with_sfm_points,
)

COORD_FRAME = "enu_yup_rhs"
SH_C0 = 0.28209479177387814

# COLMAP binary camera model IDs -> (name, num_params)
COLMAP_CAMERA_MODELS: dict[int, tuple[str, int]] = {
    0: ("SIMPLE_PINHOLE", 3),
    1: ("PINHOLE", 4),
    2: ("SIMPLE_RADIAL", 4),
    3: ("RADIAL", 5),
    4: ("OPENCV", 8),
    5: ("OPENCV_FISHEYE", 8),
    6: ("FULL_OPENCV", 12),
    7: ("FOV", 5),
    8: ("SIMPLE_RADIAL_FISHEYE", 4),
    9: ("RADIAL_FISHEYE", 5),
    10: ("THIN_PRISM_FISHEYE", 12),
}


@dataclass(frozen=True)
class ExperimentConfig:
    """Resolved, immutable configuration for one 50m square experiment run."""

    exp_preset: str
    exp_id: str
    title: str
    coord_frame: str = COORD_FRAME
    up_axis: str = COORD_FRAME
    steps: int = 10_000
    eval_every_n_views: int = 8
    seed: int = 7

    # Photometric loss & sky supervision
    loss_mode: str = "l1_mse"  # "l1_mse" | "l1_ssim"
    ssim_weight: float = 0.0
    mse_weight: float = 0.2
    sky_mask_mode: str = "none"  # "none" | "v16_sfm_veto" | "segformer"
    sky_alpha_weight: float = 0.0

    # Appearance & anti-aliasing
    sh_degree: int = 0
    sh_warmup_every: int = 0
    rasterize_mode: str = "classic"  # "classic" | "antialiased"

    # Exposure harmonization (Exp 3+)
    use_bilagrid: bool = False
    bilagrid_shape: tuple[int, int, int] = (16, 16, 8)
    bilagrid_tv_weight: float = 0.0
    bilagrid_identity_weight: float = 0.0
    bilagrid_lr: float = 2e-3

    # Density control (DefaultStrategy vs MCMCStrategy)
    strategy: str = "default"  # "default" | "mcmc"
    use_absgrad: bool = False
    grow_grad2d: float = 0.0002
    grow_scale3d: float = 0.01
    prune_scale3d: float = 0.05
    max_gaussians: int = 500_000
    mcmc_cap_max: int = 500_000
    mcmc_noise_lr: float = 5e5
    mcmc_min_opacity: float = 0.005
    opacity_reg: float = 0.0
    scale_reg: float = 0.0

    # Pre-aligned metric LiDAR + depth + surfel flattening (Exp 5+)
    init_source: str = "sfm"  # "sfm" | "sfm_plus_lidar"
    lidar_max_init_points: int = 60_000
    lidar_voxel_m: float = 0.15
    render_mode: str = "RGB"  # "RGB" | "RGB+ED"
    lidar_depth_weight: float = 0.0
    lambda_flat: float = 0.0

    # Camera model, 3DGUT, pose refinement & post-decode format scoring (Exp 6)
    camera_model: str = "SIMPLE_PINHOLE"  # "SIMPLE_PINHOLE" | "SIMPLE_RADIAL" | "OPENCV"
    use_3dgut: bool = False
    with_ut: bool = False
    with_eval3d: bool = False
    pose_opt: bool = False
    pose_opt_lr: float = 0.0
    export_formats: tuple[str, ...] = field(default_factory=lambda: ("ply", "spz"))
    spz_version: int = 4
    spz_sh1_bits: int = 5
    spz_sh_rest_bits: int = 4
    eval_post_decode: bool = False

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["bilagrid_shape"] = list(self.bilagrid_shape)
        d["export_formats"] = list(self.export_formats)
        return d


# Cumulative single-variable progression matching board #85
EXP_PRESETS: dict[str, dict[str, Any]] = {
    "exp0": {
        "title": "Exp 0: v1.5 Baseline (L1+MSE, SH0, DefaultStrategy)",
        "loss_mode": "l1_mse",
        "ssim_weight": 0.0,
        "mse_weight": 0.2,
        "sky_mask_mode": "none",
        "sky_alpha_weight": 0.0,
        "sh_degree": 0,
        "sh_warmup_every": 0,
        "rasterize_mode": "classic",
        "use_bilagrid": False,
        "bilagrid_tv_weight": 0.0,
        "bilagrid_identity_weight": 0.0,
        "strategy": "default",
        "use_absgrad": False,
        "grow_grad2d": 0.0002,
        "grow_scale3d": 0.01,
        "max_gaussians": 500_000,
        "opacity_reg": 0.0,
        "scale_reg": 0.0,
        "init_source": "sfm",
        "render_mode": "RGB",
        "lidar_depth_weight": 0.0,
        "lambda_flat": 0.0,
        "camera_model": "SIMPLE_PINHOLE",
        "use_3dgut": False,
        "with_ut": False,
        "with_eval3d": False,
        "pose_opt": False,
        "pose_opt_lr": 0.0,
        "export_formats": ("ply", "spz"),
        "spz_sh1_bits": 5,
        "spz_sh_rest_bits": 4,
        "eval_post_decode": False,
    },
    "exp1": {
        "title": "Exp 1: 1-SSIM + SfM-Vetoed Sky Alpha + OPENCV Undistortion + AbsGrad",
        "loss_mode": "l1_ssim",
        "ssim_weight": 0.2,
        "mse_weight": 0.0,
        "sky_mask_mode": "v16_sfm_veto",
        "sky_alpha_weight": 0.05,
        "use_absgrad": True,
        "grow_grad2d": 0.0004,
        "grow_scale3d": 0.005,
        "camera_model": "OPENCV",
    },
    "exp2": {
        "title": "Exp 2: SH3 Progressive + Mip-Splatting Antialiased",
        "sh_degree": 3,
        "sh_warmup_every": 1000,
        "rasterize_mode": "antialiased",
        "spz_sh1_bits": 6,
        "spz_sh_rest_bits": 5,
    },
    "exp3": {
        "title": "Exp 3: Exposure Harmonization (fused_bilagrid + TV=10 + Identity Anchor)",
        "use_bilagrid": True,
        "bilagrid_shape": (16, 16, 8),
        "bilagrid_tv_weight": 10.0,
        "bilagrid_identity_weight": 0.1,
        "bilagrid_lr": 2e-3,
    },
    "exp4": {
        "title": "Exp 4: MCMC Density Control (500k cap + opacity/scale reg)",
        "strategy": "mcmc",
        "mcmc_cap_max": 500_000,
        "max_gaussians": 500_000,
        "mcmc_noise_lr": 5e5,
        "opacity_reg": 0.01,
        "scale_reg": 0.01,
    },
    "exp5": {
        "title": "Exp 5: Metric LiDAR Init + RGB+ED Depth + Surfel Flattening",
        "init_source": "sfm_plus_lidar",
        "render_mode": "RGB+ED",
        "lidar_depth_weight": 0.2,
        "lambda_flat": 0.01,
    },
    "exp6": {
        "title": "Exp 6: OPENCV + 3DGUT (MCMC) + PLY vs SPZ Post-Decode Audit",
        "camera_model": "OPENCV",
        "use_3dgut": True,
        "with_ut": True,
        "with_eval3d": True,
        "pose_opt": False,
        "pose_opt_lr": 0.0,
        "lidar_depth_weight": 0.0,
        "render_mode": "RGB",
        "export_formats": ("ply", "spz"),
        "eval_post_decode": True,
    },
}

PRESET_ORDER: tuple[str, ...] = ("exp0", "exp1", "exp2", "exp3", "exp4", "exp5", "exp6")

# Empirically proven non-cumulative synthesis presets (built on top of an explicit ladder base)
STANDALONE_PRESETS: dict[str, dict[str, Any]] = {
    "champion_50m": {
        "_base_preset": "exp2",
        "title": "Champion 50m: Exp2 Default + SH3 Mip + LiDAR Init + RGB+ED Depth + Surfel Flat",
        "steps": 10_000,
        "use_bilagrid": False,
        "bilagrid_tv_weight": 0.0,
        "bilagrid_identity_weight": 0.0,
        "strategy": "default",
        "opacity_reg": 0.0,
        "scale_reg": 0.0,
        "init_source": "sfm_plus_lidar",
        "render_mode": "RGB+ED",
        "lidar_depth_weight": 0.2,
        "lambda_flat": 0.01,
        "eval_post_decode": False,
    },
}

ALL_PRESETS: tuple[str, ...] = (*PRESET_ORDER, *STANDALONE_PRESETS.keys())


def resolve_experiment_config(
    preset: str = "exp0",
    *,
    exp_id: str | None = None,
    title: str | None = None,
    overrides: dict[str, Any] | None = None,
) -> ExperimentConfig:
    """Resolve cumulative `exp0`..`exp6` ladder or standalone `champion_50m` preset plus validated overrides."""
    preset_norm = str(preset or "").strip().lower()
    if preset_norm in EXP_PRESETS:
        merged: dict[str, Any] = {}
        target_idx = PRESET_ORDER.index(preset_norm)
        for name in PRESET_ORDER[: target_idx + 1]:
            merged.update(EXP_PRESETS[name])
    elif preset_norm in STANDALONE_PRESETS:
        spec = dict(STANDALONE_PRESETS[preset_norm])
        base_name = str(spec.pop("_base_preset", "exp0"))
        merged = {}
        target_idx = PRESET_ORDER.index(base_name)
        for name in PRESET_ORDER[: target_idx + 1]:
            merged.update(EXP_PRESETS[name])
        merged.update(spec)
    else:
        raise ValueError(f"Unsupported experiment preset {preset!r}; expected one of {ALL_PRESETS}.")

    merged["exp_preset"] = preset_norm
    default_exp_id = preset_norm if preset_norm.endswith("_50m") else f"{preset_norm}_50m"
    merged["exp_id"] = str(exp_id).strip() if exp_id else default_exp_id
    if title:
        merged["title"] = str(title).strip()

    if overrides:
        valid_fields = {f.name for f in dataclasses.fields(ExperimentConfig)}
        for k, v in overrides.items():
            if v is None:
                continue
            if k not in valid_fields:
                raise ValueError(f"Unknown ExperimentConfig override: {k!r}")
            merged[k] = v

    # Harmonize coupled flags when individual overrides are supplied
    if merged.get("use_3dgut"):
        merged["with_ut"] = True
        merged["with_eval3d"] = True
    elif overrides and overrides.get("use_3dgut") is False:
        merged["with_ut"] = False
        merged["with_eval3d"] = False

    if (
        overrides
        and overrides.get("pose_opt") is True
        and overrides.get("pose_opt_lr") is None
        and float(merged.get("pose_opt_lr", 0.0)) <= 0.0
    ):
        merged["pose_opt_lr"] = 1e-4

    if float(merged.get("lidar_depth_weight", 0.0)) > 0.0:
        merged["render_mode"] = "RGB+ED"
    elif (
        overrides
        and overrides.get("lidar_depth_weight") is not None
        and float(overrides["lidar_depth_weight"]) == 0.0
        and overrides.get("render_mode") is None
    ):
        merged["render_mode"] = "RGB"

    if isinstance(merged.get("bilagrid_shape"), list):
        merged["bilagrid_shape"] = tuple(int(x) for x in merged["bilagrid_shape"])
    if isinstance(merged.get("export_formats"), list):
        merged["export_formats"] = tuple(str(x).lower() for x in merged["export_formats"])

    cfg = ExperimentConfig(**merged)
    _validate_experiment_config(cfg)
    return cfg


def _validate_experiment_config(cfg: ExperimentConfig) -> None:
    if cfg.steps < 100:
        raise ValueError(f"steps must be >= 100, got {cfg.steps}")
    if cfg.loss_mode not in ("l1_mse", "l1_ssim"):
        raise ValueError(f"Unsupported loss_mode: {cfg.loss_mode!r}")
    if not (0.0 <= cfg.ssim_weight <= 1.0):
        raise ValueError(f"ssim_weight must be in [0, 1], got {cfg.ssim_weight}")
    if cfg.sky_alpha_weight < 0.0 or not math.isfinite(cfg.sky_alpha_weight):
        raise ValueError(f"sky_alpha_weight must be finite and >= 0, got {cfg.sky_alpha_weight}")
    if cfg.sky_mask_mode not in ("none", "v16_sfm_veto", "segformer"):
        raise ValueError(f"Unsupported sky_mask_mode: {cfg.sky_mask_mode!r}")
    if cfg.sh_degree not in (0, 1, 2, 3):
        raise ValueError(f"sh_degree must be in 0..3, got {cfg.sh_degree}")
    if cfg.rasterize_mode not in ("classic", "antialiased"):
        raise ValueError(f"Unsupported rasterize_mode: {cfg.rasterize_mode!r}")
    if cfg.strategy not in ("default", "mcmc"):
        raise ValueError(f"Unsupported strategy: {cfg.strategy!r}")
    if cfg.init_source not in ("sfm", "sfm_plus_lidar"):
        raise ValueError(f"Unsupported init_source: {cfg.init_source!r}")
    if cfg.render_mode not in ("RGB", "RGB+ED"):
        raise ValueError(f"Unsupported render_mode: {cfg.render_mode!r}")
    if cfg.camera_model not in ("SIMPLE_PINHOLE", "PINHOLE", "SIMPLE_RADIAL", "OPENCV"):
        raise ValueError(f"Unsupported camera_model: {cfg.camera_model!r}")
    uses_3dgut = bool(cfg.use_3dgut or cfg.with_ut or cfg.with_eval3d)
    if uses_3dgut and cfg.camera_model != "OPENCV":
        raise ValueError(f"use_3dgut=True requires camera_model='OPENCV', got {cfg.camera_model!r}.")
    if uses_3dgut and cfg.strategy == "default":
        raise ValueError(
            "use_3dgut=True (with_eval3d=True) is incompatible with strategy='default' on gsplat 1.5.3 "
            "(means2d.requires_grad is False, crashing DefaultStrategy.step_pre_backward); use --strategy mcmc."
        )
    if uses_3dgut and cfg.pose_opt:
        raise ValueError(
            "use_3dgut=True (with_eval3d=True) is incompatible with pose_opt=True on gsplat 1.5.3 "
            "(viewmats backward raises NotImplementedError in gsplat/cuda/_wrapper.py); disable --pose-opt or --use-3dgut."
        )
    if uses_3dgut and cfg.render_mode != "RGB":
        raise ValueError(
            "use_3dgut=True (with_eval3d=True) only supports render_mode='RGB' (3 channels) on gsplat 1.5.3; "
            "set --lidar-depth-weight 0.0."
        )
    if cfg.pose_opt and cfg.pose_opt_lr <= 0.0:
        raise ValueError(f"pose_opt=True requires pose_opt_lr > 0, got {cfg.pose_opt_lr}.")
    if cfg.eval_post_decode and "spz" not in cfg.export_formats:
        raise ValueError("eval_post_decode=True requires 'spz' in export_formats.")
    for name, val in (
        ("lambda_flat", cfg.lambda_flat),
        ("lidar_depth_weight", cfg.lidar_depth_weight),
        ("bilagrid_tv_weight", cfg.bilagrid_tv_weight),
        ("bilagrid_identity_weight", cfg.bilagrid_identity_weight),
        ("opacity_reg", cfg.opacity_reg),
        ("scale_reg", cfg.scale_reg),
    ):
        if not math.isfinite(val) or val < 0.0:
            raise ValueError(f"Regularization weight {name} must be finite and >= 0, got {val!r}.")
    if cfg.max_gaussians < 1000 or cfg.mcmc_cap_max < 1000:
        raise ValueError("Gaussian cap must be >= 1000.")


# ---------------------------------------------------------------------------
# Standardized `metrics.json` scorecard helper
# ---------------------------------------------------------------------------


def build_metrics_scorecard(
    *,
    exp_id: str,
    title: str,
    exp_preset: str,
    splat_url: str,
    fmt: str,
    gaussians: int,
    train_sec: float,
    spz_bytes: int | None = None,
    ply_bytes: int | None = None,
    heldout_psnr_db: float | None = None,
    heldout_cc_psnr_db: float | None = None,
    heldout_ssim: float | None = None,
    heldout_lpips: float | None = None,
    heldout_sky_alpha: float | None = None,
    lidar_ground_rmse_m: float | None = None,
    lidar_facade_rmse_m: float | None = None,
    lidar_ground_p90_m: float | None = None,
    lidar_facade_p90_m: float | None = None,
    lidar_ground_fitness: float | None = None,
    lidar_facade_fitness: float | None = None,
    lidar_building_rmse_m: float | None = None,
    lidar_building_p90_m: float | None = None,
    lidar_building_fitness: float | None = None,
    lod2_facade_rmse_m: float | None = None,
    lod2_facade_p90_m: float | None = None,
    lod2_facade_fitness: float | None = None,
    estimated_scale_ratio: float | None = None,
    scale_ratio: float | None = None,
    lidar_init_used: bool = False,
    geometry_eval_note: str | None = None,
    up_axis: str = COORD_FRAME,
    preview_url: str | None = None,
    post_decode: dict[str, Any] | None = None,
    config: dict[str, Any] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build standardized `data/experiments/<exp_id>/metrics.json` using ONE canonical geometry schema."""

    def _opt_round(val: float | None, ndigits: int) -> float | None:
        if val is None:
            return None
        f = float(val)
        if not math.isfinite(f):
            return None
        return round(f, ndigits)

    splat_bytes_primary = int(spz_bytes) if (fmt == "spz" and spz_bytes is not None) else int(ply_bytes or spz_bytes or 0)
    g_rmse = _opt_round(lidar_ground_rmse_m, 4)
    g_p90 = _opt_round(lidar_ground_p90_m, 4)
    g_fit = _opt_round(lidar_ground_fitness, 4)
    # Keep pure 2025 LiDAR building scores strictly separated from LoD2.2 wall scores
    lb_rmse = _opt_round(lidar_building_rmse_m if lidar_building_rmse_m is not None else lidar_facade_rmse_m, 4)
    lb_p90 = _opt_round(lidar_building_p90_m if lidar_building_p90_m is not None else lidar_facade_p90_m, 4)
    lb_fit = _opt_round(lidar_building_fitness if lidar_building_fitness is not None else lidar_facade_fitness, 4)
    l2_rmse = _opt_round(lod2_facade_rmse_m, 4)
    l2_p90 = _opt_round(lod2_facade_p90_m, 4)
    l2_fit = _opt_round(lod2_facade_fitness, 4)
    psnr = _opt_round(heldout_psnr_db, 4)
    cc_psnr = _opt_round(heldout_cc_psnr_db, 4)
    ssim = _opt_round(heldout_ssim, 6)
    lpips_v = _opt_round(heldout_lpips, 6)
    sky_a = _opt_round(heldout_sky_alpha, 6)
    s_ratio = _opt_round(estimated_scale_ratio if estimated_scale_ratio is not None else scale_ratio, 4)
    t_sec = round(float(train_sec), 2)
    geom_note = geometry_eval_note
    if geom_note is None and lidar_init_used:
        geom_note = (
            "Partially circular geometry check: model initialized from the same 2025 LiDAR cloud used for evaluation; "
            "compare against SfM-only init or an independent survey for holdout geometric independence."
        )

    metrics_body: dict[str, Any] = {
        "gaussians": int(gaussians),
        "splat_bytes": splat_bytes_primary,
        "spz_bytes": int(spz_bytes) if spz_bytes is not None else None,
        "ply_bytes": int(ply_bytes) if ply_bytes is not None else None,
        "train_sec": t_sec,
        "heldout_psnr_db": psnr,
        "heldout_cc_psnr_db": cc_psnr,
        "heldout_ssim": ssim,
        "heldout_lpips": lpips_v,
        "heldout_sky_alpha": sky_a,
        "lidar_ground_rmse_m": g_rmse,
        "lidar_ground_p90_m": g_p90,
        "lidar_ground_fitness": g_fit,
        "lidar_building_rmse_m": lb_rmse,
        "lidar_building_p90_m": lb_p90,
        "lidar_building_fitness": lb_fit,
        "lidar_facade_rmse_m": lb_rmse,
        "lidar_facade_p90_m": lb_p90,
        "lidar_facade_fitness": lb_fit,
        "lod2_facade_rmse_m": l2_rmse,
        "lod2_facade_p90_m": l2_p90,
        "lod2_facade_fitness": l2_fit,
        "estimated_scale_ratio": s_ratio,
        "scale_ratio": s_ratio,
        "lidar_init_used": bool(lidar_init_used),
        "geometry_eval_note": geom_note,
    }

    scorecard: dict[str, Any] = {
        "id": str(exp_id),
        "title": str(title),
        "exp_preset": str(exp_preset),
        "splat_url": str(splat_url),
        "format": str(fmt).lower(),
        "up_axis": str(up_axis),
        "coord_frame": COORD_FRAME,
        "preview_url": preview_url,
        **metrics_body,
        "metrics": dict(metrics_body),
        "config": dict(config or {}),
    }
    if post_decode:
        scorecard["post_decode"] = post_decode
    if extra:
        scorecard.update(extra)
    return scorecard


def write_metrics_json(out_dir: Path, scorecard: dict[str, Any]) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "metrics.json"
    path.write_text(json.dumps(scorecard, indent=2) + "\n", encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# Pure-Python COLMAP (bin/txt) + PLY + Metric LiDAR Utilities
# ---------------------------------------------------------------------------


def _qvec_wxyz_to_rotmat(qvec: np.ndarray) -> np.ndarray:
    q = np.asarray(qvec, dtype=np.float64)
    q = q / max(float(np.linalg.norm(q)), 1e-12)
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _read_cameras_bin(path: Path) -> dict[int, dict[str, Any]]:
    cams: dict[int, dict[str, Any]] = {}
    with path.open("rb") as f:
        num_cams = struct.unpack("<Q", f.read(8))[0]
        for _ in range(num_cams):
            cam_id, model_id, width, height = struct.unpack("<iiQQ", f.read(24))
            model_name, n_params = COLMAP_CAMERA_MODELS[int(model_id)]
            params = list(struct.unpack(f"<{n_params}d", f.read(8 * n_params)))
            cams[int(cam_id)] = {
                "camera_id": int(cam_id),
                "model": model_name,
                "width": int(width),
                "height": int(height),
                "params": params,
            }
    return cams


def _read_cameras_txt(path: Path) -> dict[int, dict[str, Any]]:
    cams: dict[int, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.split()
        cam_id = int(parts[0])
        cams[cam_id] = {
            "camera_id": cam_id,
            "model": parts[1].upper(),
            "width": int(parts[2]),
            "height": int(parts[3]),
            "params": [float(x) for x in parts[4:]],
        }
    return cams


def _read_images_bin(path: Path) -> list[dict[str, Any]]:
    images: list[dict[str, Any]] = []
    with path.open("rb") as f:
        num_imgs = struct.unpack("<Q", f.read(8))[0]
        for _ in range(num_imgs):
            img_id = struct.unpack("<i", f.read(4))[0]
            qvec = np.array(struct.unpack("<4d", f.read(32)), dtype=np.float64)
            tvec = np.array(struct.unpack("<3d", f.read(24)), dtype=np.float64)
            cam_id = struct.unpack("<i", f.read(4))[0]
            name_bytes = bytearray()
            while True:
                ch = f.read(1)
                if not ch or ch == b"\x00":
                    break
                name_bytes.extend(ch)
            name = name_bytes.decode("utf-8")
            num_pts2d = struct.unpack("<Q", f.read(8))[0]
            obs_xy = []
            obs_pt3d_ids = []
            if num_pts2d > 0:
                raw = f.read(num_pts2d * 24)
                for off in range(0, len(raw), 24):
                    x, y, pt3d_id = struct.unpack_from("<ddq", raw, off)
                    if pt3d_id >= 0:
                        obs_xy.append((x, y))
                        obs_pt3d_ids.append(int(pt3d_id))
            R = _qvec_wxyz_to_rotmat(qvec)
            w2c = np.eye(4, dtype=np.float64)
            w2c[:3, :3] = R
            w2c[:3, 3] = tvec
            center = -(R.T @ tvec)
            images.append(
                {
                    "image_id": int(img_id),
                    "camera_id": int(cam_id),
                    "name": name,
                    "qvec_wxyz": qvec,
                    "tvec": tvec,
                    "w2c_4x4": w2c,
                    "center_xyz": center,
                    "obs_xy": np.array(obs_xy, dtype=np.float64).reshape(-1, 2),
                    "obs_pt3d_ids": np.array(obs_pt3d_ids, dtype=np.int64),
                }
            )
    images.sort(key=lambda im: im["name"])
    return images


def _read_images_txt(path: Path) -> list[dict[str, Any]]:
    raw_lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if not ln.lstrip().startswith("#")]
    # Drop trailing blank lines after the last image entry while preserving empty POINTS2D lines inside pairs
    while raw_lines and not raw_lines[-1]:
        raw_lines.pop()
    images: list[dict[str, Any]] = []
    idx = 0
    while idx < len(raw_lines):
        if not raw_lines[idx]:
            idx += 1
            continue
        hdr = raw_lines[idx].split()
        idx += 1
        pts_line = raw_lines[idx].split() if idx < len(raw_lines) else []
        idx += 1
        img_id = int(hdr[0])
        qvec = np.array([float(x) for x in hdr[1:5]], dtype=np.float64)
        tvec = np.array([float(x) for x in hdr[5:8]], dtype=np.float64)
        cam_id = int(hdr[8])
        name = " ".join(hdr[9:])
        obs_xy = []
        obs_pt3d_ids = []
        for j in range(0, len(pts_line) - 2, 3):
            pt3d_id = int(pts_line[j + 2])
            if pt3d_id >= 0:
                obs_xy.append((float(pts_line[j]), float(pts_line[j + 1])))
                obs_pt3d_ids.append(pt3d_id)
        R = _qvec_wxyz_to_rotmat(qvec)
        w2c = np.eye(4, dtype=np.float64)
        w2c[:3, :3] = R
        w2c[:3, 3] = tvec
        center = -(R.T @ tvec)
        images.append(
            {
                "image_id": img_id,
                "camera_id": cam_id,
                "name": name,
                "qvec_wxyz": qvec,
                "tvec": tvec,
                "w2c_4x4": w2c,
                "center_xyz": center,
                "obs_xy": np.array(obs_xy, dtype=np.float64).reshape(-1, 2),
                "obs_pt3d_ids": np.array(obs_pt3d_ids, dtype=np.int64),
            }
        )
    images.sort(key=lambda im: im["name"])
    return images


def _read_points3d_bin(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ids: list[int] = []
    xyz: list[tuple[float, float, float]] = []
    rgb: list[tuple[int, int, int]] = []
    with path.open("rb") as f:
        num_pts = struct.unpack("<Q", f.read(8))[0]
        for _ in range(num_pts):
            pt_id, x, y, z, r, g, b, _err = struct.unpack("<QdddBBBd", f.read(43))
            track_len = struct.unpack("<Q", f.read(8))[0]
            if track_len > 0:
                f.seek(track_len * 8, 1)
            ids.append(int(pt_id))
            xyz.append((x, y, z))
            rgb.append((r, g, b))
    return (
        np.array(ids, dtype=np.int64),
        np.array(xyz, dtype=np.float32).reshape(-1, 3),
        (np.array(rgb, dtype=np.float32).reshape(-1, 3) / 255.0),
    )


def _read_points3d_txt(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ids: list[int] = []
    xyz: list[tuple[float, float, float]] = []
    rgb: list[tuple[int, int, int]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.split()
        ids.append(int(parts[0]))
        xyz.append((float(parts[1]), float(parts[2]), float(parts[3])))
        rgb.append((int(parts[4]), int(parts[5]), int(parts[6])))
    return (
        np.array(ids, dtype=np.int64),
        np.array(xyz, dtype=np.float32).reshape(-1, 3),
        (np.array(rgb, dtype=np.float32).reshape(-1, 3) / 255.0),
    )


def load_colmap_sparse(sparse_dir: Path) -> dict[str, Any]:
    """Load COLMAP sparse/0/ reconstruction from either binary (.bin) or text (.txt) files."""
    sdir = Path(sparse_dir)
    if (sdir / "0").is_dir():
        sdir = sdir / "0"
    if (sdir / "cameras.bin").exists() and (sdir / "images.bin").exists():
        cameras = _read_cameras_bin(sdir / "cameras.bin")
        images = _read_images_bin(sdir / "images.bin")
        p3d_bin = sdir / "points3D.bin"
        p3d_txt = sdir / "points3D.txt"
        if p3d_bin.exists():
            pt_ids, pt_xyz, pt_rgb = _read_points3d_bin(p3d_bin)
        elif p3d_txt.exists():
            pt_ids, pt_xyz, pt_rgb = _read_points3d_txt(p3d_txt)
        else:
            pt_ids = np.empty((0,), dtype=np.int64)
            pt_xyz = np.empty((0, 3), dtype=np.float32)
            pt_rgb = np.empty((0, 3), dtype=np.float32)
    elif (sdir / "cameras.txt").exists() and (sdir / "images.txt").exists():
        cameras = _read_cameras_txt(sdir / "cameras.txt")
        images = _read_images_txt(sdir / "images.txt")
        p3d_txt = sdir / "points3D.txt"
        p3d_bin = sdir / "points3D.bin"
        if p3d_txt.exists():
            pt_ids, pt_xyz, pt_rgb = _read_points3d_txt(p3d_txt)
        elif p3d_bin.exists():
            pt_ids, pt_xyz, pt_rgb = _read_points3d_bin(p3d_bin)
        else:
            pt_ids = np.empty((0,), dtype=np.int64)
            pt_xyz = np.empty((0, 3), dtype=np.float32)
            pt_rgb = np.empty((0, 3), dtype=np.float32)
    else:
        raise FileNotFoundError(f"No COLMAP cameras/images (.bin or .txt) found in {sdir}")
    return {
        "sparse_dir": sdir,
        "cameras": cameras,
        "images": images,
        "point_ids": pt_ids,
        "points_xyz": pt_xyz,
        "points_rgb": pt_rgb,
    }


def write_colmap_points3d_txt(path: Path, xyz: np.ndarray, rgb_01: np.ndarray) -> None:
    """Write a clean COLMAP text `points3D.txt` file for SfM U LiDAR initialization."""
    pts = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
    rgb = np.clip(np.rint(np.asarray(rgb_01, dtype=np.float64).reshape(-1, 3) * 255.0), 0, 255).astype(np.int32)
    lines = ["# 3D point list with one line of data per point:", "#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[]"]
    for i in range(len(pts)):
        x, y, z = pts[i]
        r, g, b = rgb[i]
        lines.append(f"{i + 1} {x:.6f} {y:.6f} {z:.6f} {r} {g} {b} 0.0")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


_PLY_TYPE_MAP: dict[str, str] = {
    "char": "i1",
    "int8": "i1",
    "uchar": "u1",
    "uint8": "u1",
    "short": "<i2",
    "int16": "<i2",
    "ushort": "<u2",
    "uint16": "<u2",
    "int": "<i4",
    "int32": "<i4",
    "uint": "<u4",
    "uint32": "<u4",
    "float": "<f4",
    "float32": "<f4",
    "double": "<f8",
    "float64": "<f8",
}


def read_ply_vertices(path: Path) -> tuple[dict[str, np.ndarray], list[str]]:
    """Pure-Python binary little-endian or ASCII PLY vertex reader (works for LiDAR & 3DGS PLYs)."""
    raw = Path(path).read_bytes()
    marker = b"end_header\n"
    hdr_idx = raw.find(marker)
    if hdr_idx < 0:
        marker = b"end_header\r\n"
        hdr_idx = raw.find(marker)
    if hdr_idx < 0:
        raise ValueError(f"Invalid PLY file (missing end_header): {path}")

    header_text = raw[:hdr_idx].decode("ascii", errors="replace")
    body = raw[hdr_idx + len(marker) :]
    fmt = "ascii"
    vertex_count = 0
    in_vertex = False
    props: list[tuple[str, str]] = []
    for line in header_text.splitlines():
        parts = line.strip().split()
        if not parts:
            continue
        if parts[0] == "format":
            fmt = parts[1]
        elif parts[0] == "element":
            in_vertex = parts[1] == "vertex"
            if in_vertex:
                vertex_count = int(parts[2])
        elif parts[0] == "property" and in_vertex and parts[1] != "list":
            props.append((parts[2], parts[1]))

    prop_names = [p[0] for p in props]
    if vertex_count == 0 or not props:
        return {}, prop_names

    if fmt == "binary_little_endian":
        dt = np.dtype([(name, _PLY_TYPE_MAP[ptype]) for name, ptype in props])
        arr = np.frombuffer(body, dtype=dt, count=vertex_count)
        return {name: np.array(arr[name]) for name in prop_names}, prop_names
    if fmt == "ascii":
        text_lines = [ln for ln in body.decode("ascii", errors="replace").splitlines() if ln.strip()][:vertex_count]
        cols = np.loadtxt(text_lines, dtype=np.float64).reshape(len(text_lines), len(props))
        out: dict[str, np.ndarray] = {}
        for i, (name, ptype) in enumerate(props):
            out[name] = cols[:, i].astype(np.dtype(_PLY_TYPE_MAP[ptype]))
        return out, prop_names
    raise ValueError(f"Unsupported PLY format {fmt!r} in {path}")


def load_lidar_ply(path: Path) -> dict[str, np.ndarray]:
    """Load metric local-ENU (`enu_yup_rhs`) LiDAR PLY (`x, y, z`, optional RGB and ASPRS classification)."""
    verts, _ = read_ply_vertices(path)
    xyz = np.stack([verts["x"], verts["y"], verts["z"]], axis=-1).astype(np.float32)
    n = len(xyz)
    if all(k in verts for k in ("red", "green", "blue")):
        rgb = np.stack([verts["red"], verts["green"], verts["blue"]], axis=-1).astype(np.float32)
        if rgb.max(initial=0.0) > 1.0:
            rgb = rgb / 255.0
    elif all(k in verts for k in ("r", "g", "b")):
        rgb = np.stack([verts["r"], verts["g"], verts["b"]], axis=-1).astype(np.float32)
        if rgb.max(initial=0.0) > 1.0:
            rgb = rgb / 255.0
    else:
        rgb = np.full((n, 3), 0.5, dtype=np.float32)
    rgb = np.clip(rgb, 0.0, 1.0)

    cls_key = next((k for k in ("classification", "class", "scalar_Classification", "label") if k in verts), None)
    cls_arr = verts[cls_key].astype(np.int32) if cls_key is not None else np.zeros((n,), dtype=np.int32)
    return {"xyz": xyz, "rgb": rgb, "classification": cls_arr}


def merge_sfm_and_lidar_init(
    sfm_xyz: np.ndarray,
    sfm_rgb: np.ndarray,
    lidar_xyz: np.ndarray,
    lidar_rgb: np.ndarray,
    lidar_cls: np.ndarray | None = None,
    *,
    max_lidar_points: int = 60_000,
    voxel_size_m: float = 0.15,
    exclude_noise_classes: tuple[int, ...] = (7, 18),
    seed: int = 7,
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Merge metric SfM points U voxel-subsampled Ortho-RGB LiDAR points in `enu_yup_rhs` meters."""
    s_xyz = np.asarray(sfm_xyz, dtype=np.float32).reshape(-1, 3)
    s_rgb = np.clip(np.asarray(sfm_rgb, dtype=np.float32).reshape(-1, 3), 0.0, 1.0)
    l_xyz = np.asarray(lidar_xyz, dtype=np.float32).reshape(-1, 3)
    l_rgb = np.clip(np.asarray(lidar_rgb, dtype=np.float32).reshape(-1, 3), 0.0, 1.0)

    finite = np.all(np.isfinite(l_xyz), axis=1) & np.all(np.isfinite(l_rgb), axis=1)
    if lidar_cls is not None and len(lidar_cls) == len(l_xyz):
        cls_arr = np.asarray(lidar_cls, dtype=np.int32)
        finite &= ~np.isin(cls_arr, list(exclude_noise_classes))
    l_xyz = l_xyz[finite]
    l_rgb = l_rgb[finite]

    if len(l_xyz) > 0 and float(voxel_size_m) > 0.0:
        vox = np.floor(l_xyz / float(voxel_size_m)).astype(np.int64)
        _, uniq_idx = np.unique(vox, axis=0, return_index=True)
        uniq_idx = np.sort(uniq_idx)
        l_xyz = l_xyz[uniq_idx]
        l_rgb = l_rgb[uniq_idx]

    if len(l_xyz) > int(max_lidar_points):
        rng = np.random.default_rng(int(seed))
        pick = np.sort(rng.choice(len(l_xyz), size=int(max_lidar_points), replace=False))
        l_xyz = l_xyz[pick]
        l_rgb = l_rgb[pick]

    merged_xyz = np.vstack([s_xyz, l_xyz]) if (len(s_xyz) and len(l_xyz)) else (s_xyz if len(s_xyz) else l_xyz)
    merged_rgb = np.vstack([s_rgb, l_rgb]) if (len(s_rgb) and len(l_rgb)) else (s_rgb if len(s_rgb) else l_rgb)
    stats = {
        "sfm_points": int(len(s_xyz)),
        "lidar_points_added": int(len(l_xyz)),
        "total_init_points": int(len(merged_xyz)),
    }
    return merged_xyz.astype(np.float32), merged_rgb.astype(np.float32), stats


def load_glb_triangles_enu(glb_path: Path) -> np.ndarray:
    """Minimal pure-Python glTF 2.0 `.glb` triangle reader returning `(T, 3, 3)` float64 vertices for occlusion checks."""
    raw = Path(glb_path).read_bytes()
    if len(raw) < 20 or raw[:4] != b"glTF":
        raise ValueError(f"Not a valid glTF 2.0 binary file: {glb_path}")
    json_len, json_type = struct.unpack_from("<II", raw, 12)
    if json_type != 0x4E4F534A:
        raise ValueError(f"Missing JSON chunk in {glb_path}")
    gltf = json.loads(raw[20 : 20 + json_len].decode("utf-8"))
    bin_off = 20 + json_len
    bin_len, bin_type = struct.unpack_from("<II", raw, bin_off)
    if bin_type != 0x004E4942:
        raise ValueError(f"Missing BIN chunk in {glb_path}")
    bin_buf = raw[bin_off + 8 : bin_off + 8 + bin_len]

    comp_dt = {5120: "<i1", 5121: "<u1", 5122: "<i2", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
    type_n = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}

    def _read_accessor(idx: int) -> np.ndarray:
        acc = gltf["accessors"][idx]
        bv = gltf["bufferViews"][acc["bufferView"]]
        off = int(bv.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
        cnt = int(acc["count"])
        nc = type_n[acc["type"]]
        dt = np.dtype(comp_dt[int(acc["componentType"])])
        arr = np.frombuffer(bin_buf, dtype=dt, count=cnt * nc, offset=off)
        return arr.reshape(cnt, nc) if nc > 1 else arr

    tris_list: list[np.ndarray] = []
    for mesh in gltf.get("meshes", []):
        for prim in mesh.get("primitives", []):
            pos_idx = prim.get("attributes", {}).get("POSITION")
            if pos_idx is None:
                continue
            verts = _read_accessor(int(pos_idx)).astype(np.float64)
            if "indices" in prim:
                idxs = _read_accessor(int(prim["indices"])).astype(np.int64).reshape(-1, 3)
                tris_list.append(verts[idxs])
            else:
                n_t = len(verts) // 3
                if n_t > 0:
                    tris_list.append(verts[: n_t * 3].reshape(n_t, 3, 3))
    return np.concatenate(tris_list, axis=0) if tris_list else np.zeros((0, 3, 3), dtype=np.float64)


def _max_valid_opencv_r2(
    K_3x3: np.ndarray,
    width: int,
    height: int,
    distortion_coeffs: tuple[float, float, float, float],
) -> float:
    """Upper bound on normalized `r^2 = u^2 + v^2` inside both the FOV and the monotonic OPENCV radial domain (N1).

    Prevents out-of-FOV points from folding back into the image when `r * (1 + k1*r^2 + k2*r^4)` turns over:
    the first turning point satisfies `d/dr [r*(1 + k1*r^2 + k2*r^4)] = 1 + 3*k1*s + 5*k2*s^2 = 0` (`s = r^2 > 0`).
    """
    fx = max(abs(float(K_3x3[0, 0])), 1e-6)
    fy = max(abs(float(K_3x3[1, 1])), 1e-6)
    cx = float(K_3x3[0, 2])
    cy = float(K_3x3[1, 2])
    max_u = max(abs(0.0 - cx), abs(float(width) - cx)) / fx
    max_v = max(abs(0.0 - cy), abs(float(height) - cy)) / fy
    r2_fov = 1.25 * (max_u * max_u + max_v * max_v)

    k1, k2 = float(distortion_coeffs[0]), float(distortion_coeffs[1])
    s_turn = float("inf")
    if abs(k2) < 1e-12:
        if k1 < 0.0:
            s_turn = -1.0 / (3.0 * k1)
    else:
        a = 5.0 * k2
        b = 3.0 * k1
        disc = b * b - 4.0 * a
        if disc >= 0.0:
            sq = math.sqrt(disc)
            roots = [(-b - sq) / (2.0 * a), (-b + sq) / (2.0 * a)]
            pos_roots = [r for r in roots if r > 0.0]
            if pos_roots:
                s_turn = min(pos_roots)
    return float(min(r2_fov, 0.95 * s_turn))


def _distort_normalized_opencv(
    u: np.ndarray,
    v: np.ndarray,
    distortion_coeffs: tuple[float, float, float, float] | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply OPENCV radial+tangential forward distortion `(k1, k2, p1, p2)` to normalized camera coordinates."""
    if distortion_coeffs is None:
        return u, v
    k1, k2, p1, p2 = (float(c) for c in distortion_coeffs)
    if abs(k1) < 1e-12 and abs(k2) < 1e-12 and abs(p1) < 1e-12 and abs(p2) < 1e-12:
        return u, v
    r2 = u * u + v * v
    radial = 1.0 + k1 * r2 + k2 * r2 * r2
    ud = u * radial + 2.0 * p1 * u * v + p2 * (r2 + 2.0 * u * u)
    vd = v * radial + p1 * (r2 + 2.0 * v * v) + 2.0 * p2 * u * v
    return ud, vd


def _filter_occluded_lidar_rays_cam(
    cam_pts: np.ndarray,
    triangles_enu: np.ndarray,
    w2c_4x4: np.ndarray,
    *,
    occlusion_margin_m: float = 0.35,
    chunk_tris: int = 128,
) -> np.ndarray:
    """Exact 3D Möller-Trumbore ray-triangle occlusion test from camera origin (0,0,0) to each `cam_pts` point.

    Handles triangles intersecting the near plane (`z <= 0` vertices) with zero clipping loss or Z-buffer discretization:
    a point `P` is rejected if ANY triangle intersects segment `(0 -> P)` at `t in (1e-4, 1 - margin / ||P||)`.
    """
    n_pts = len(cam_pts)
    visible = np.ones((n_pts,), dtype=bool)
    tris = np.asarray(triangles_enu, dtype=np.float64).reshape(-1, 3, 3)
    if n_pts == 0 or len(tris) == 0:
        return visible

    R = np.asarray(w2c_4x4[:3, :3], dtype=np.float64)
    t_vec = np.asarray(w2c_4x4[:3, 3], dtype=np.float64)
    cam_t = np.einsum("tvi,ji->tvj", tris, R) + t_vec[None, None, :]
    # Drop only triangles completely behind the camera (`max_z <= 0`); near-plane-crossing triangles STAY!
    in_front = np.any(cam_t[:, :, 2] > 1e-4, axis=1)
    cam_t = cam_t[in_front]
    if len(cam_t) == 0:
        return visible

    v0 = cam_t[:, 0, :]
    e1 = cam_t[:, 1, :] - v0
    e2 = cam_t[:, 2, :] - v0
    # Signed triangle plane constants: for ray O=0, D=P, Q = cross(-v0, e1) is point-independent!
    neg_v0 = -v0
    qvec = np.cross(neg_v0, e1)  # (T, 3)
    t_num_all = np.einsum("ti,ti->t", e2, qvec)  # (T,)

    # Point ray lengths and max occlusion t-fraction (`1 - margin / dist`)
    p_dist = np.linalg.norm(cam_pts, axis=1)
    t_max = np.clip(1.0 - float(occlusion_margin_m) / np.maximum(p_dist, 1e-6), 0.0, 1.0)
    # Chunk over triangles to keep peak RAM tiny even for thousands of points
    eps = 1e-8
    for t0 in range(0, len(cam_t), int(chunk_tris)):
        t1 = min(len(cam_t), t0 + int(chunk_tris))
        alive_idx = np.flatnonzero(visible)
        if len(alive_idx) == 0:
            break
        P = cam_pts[alive_idx]  # (A, 3)
        tm = t_max[alive_idx]  # (A,)

        e1_c = e1[t0:t1]
        e2_c = e2[t0:t1]
        nv0_c = neg_v0[t0:t1]
        qv_c = qvec[t0:t1]
        tnum_c = t_num_all[t0:t1]

        # hvec[a, k] = cross(P[a], e2[k]) -> shape (A, K, 3)
        hvec = np.cross(P[:, None, :], e2_c[None, :, :])
        det = np.einsum("aki,ki->ak", hvec, e1_c)
        valid_det = np.abs(det) > eps
        inv_det = np.where(valid_det, 1.0 / np.where(valid_det, det, 1.0), 0.0)

        u = np.einsum("aki,ki->ak", hvec, nv0_c) * inv_det
        v = np.einsum("ai,ki->ak", P, qv_c) * inv_det
        t_hit = tnum_c[None, :] * inv_det

        hit = (
            valid_det
            & (u >= -1e-5)
            & (v >= -1e-5)
            & ((u + v) <= 1.0 + 1e-5)
            & (t_hit > 1e-4)
            & (t_hit < tm[:, None])
        )
        if np.any(hit):
            visible[alive_idx[np.any(hit, axis=1)]] = False
    return visible


def project_lidar_depth_map(
    lidar_xyz: np.ndarray,
    K_3x3: np.ndarray,
    w2c_4x4: np.ndarray,
    width: int,
    height: int,
    *,
    lidar_classification: np.ndarray | None = None,
    allowed_classes: tuple[int, ...] | None = None,
    distortion_coeffs: tuple[float, float, float, float] | None = None,
    occluder_triangles_enu: np.ndarray | None = None,
    occlusion_margin_m: float = 0.35,
    min_depth_m: float = 0.5,
    max_depth_m: float = 80.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Visibility-filtered, distortion-aware z-buffered projection of metric LiDAR into a view -> (depth_hw, valid_hw).

    Prevents airborne behind-wall roof/courtyard points from supervising facade pixels:
      - If a non-empty `occluder_triangles_enu` (e.g. LoD2.2 buildings) is supplied, performs exact 3D ray-triangle
        visibility testing (handles near-plane-crossing side walls with zero clipping loss) and rejects points
        occluded behind any surface (`hit_dist < pt_dist - occlusion_margin_m`).
      - If `occluder_triangles_enu` is None OR empty and `lidar_classification` is supplied with `allowed_classes is None`,
        defaults safely to `allowed_classes=(2,)` (visible street ground only).
      - Applies OPENCV `(k1, k2, p1, p2)` forward distortion when `distortion_coeffs` is provided (Exp 6 3DGUT parity).
    """
    w, h = int(width), int(height)
    pts = np.asarray(lidar_xyz, dtype=np.float64).reshape(-1, 3)
    w2c = np.asarray(w2c_4x4, dtype=np.float64)
    K = np.asarray(K_3x3, dtype=np.float64)

    depth_hw = np.zeros((h, w), dtype=np.float32)
    valid_hw = np.zeros((h, w), dtype=bool)
    if len(pts) == 0:
        return depth_hw, valid_hw

    has_occluder = occluder_triangles_enu is not None and len(np.asarray(occluder_triangles_enu).reshape(-1, 3, 3)) > 0

    if lidar_classification is not None and len(lidar_classification) == len(pts):
        cls_arr = np.asarray(lidar_classification, dtype=np.int32)
        eff_classes = allowed_classes if allowed_classes is not None else ((2, 6, 1) if has_occluder else (2,))
        keep_cls = np.isin(cls_arr, list(eff_classes))
        pts = pts[keep_cls]
        if len(pts) == 0:
            return depth_hw, valid_hw

    cam_pts = (pts @ w2c[:3, :3].T) + w2c[:3, 3]
    z = cam_pts[:, 2]
    in_z = (z >= float(min_depth_m)) & (z <= float(max_depth_m))
    if not np.any(in_z):
        return depth_hw, valid_hw

    cam_v = cam_pts[in_z]
    z_v = z[in_z]
    un, vn = cam_v[:, 0] / z_v, cam_v[:, 1] / z_v
    if distortion_coeffs is not None:
        r2_limit = _max_valid_opencv_r2(K, w, h, distortion_coeffs)
        in_dom = (un * un + vn * vn) <= r2_limit
        if not np.any(in_dom):
            return depth_hw, valid_hw
        cam_v, z_v, un, vn = cam_v[in_dom], z_v[in_dom], un[in_dom], vn[in_dom]
    ud, vd = _distort_normalized_opencv(un, vn, distortion_coeffs)
    u = K[0, 0] * ud + K[0, 2] - 0.5
    v = K[1, 1] * vd + K[1, 2] - 0.5
    ui = np.rint(u).astype(np.int64)
    vi = np.rint(v).astype(np.int64)
    in_img = (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)
    if not np.any(in_img):
        return depth_hw, valid_hw

    cam_v, ui, vi, z_v = cam_v[in_img], ui[in_img], vi[in_img], z_v[in_img]

    if has_occluder:
        vis = _filter_occluded_lidar_rays_cam(
            cam_v,
            np.asarray(occluder_triangles_enu, dtype=np.float64),
            w2c,
            occlusion_margin_m=occlusion_margin_m,
        )
        ui, vi, z_v = ui[vis], vi[vis], z_v[vis]
        if len(z_v) == 0:
            return depth_hw, valid_hw

    # Sort far-to-near so nearer points overwrite farther ones in the z-buffer
    order = np.argsort(-z_v)
    depth_hw[vi[order], ui[order]] = z_v[order].astype(np.float32)
    valid_hw[vi[order], ui[order]] = True
    return depth_hw, valid_hw


def save_3dgs_ply_sh(
    path: Path,
    means: np.ndarray,
    quats_wxyz: np.ndarray,
    scales_log: np.ndarray,
    opacities_logit: np.ndarray,
    sh0: np.ndarray,
    shN: np.ndarray | None = None,
) -> Path:
    """Write standard binary little-endian 3DGS PLY supporting SH0 (`shN=None`) through SH3 (`f_rest_0..44`).

    Follows exact INRIA / gsplat / nianticlabs/spz / SparkJS channel-major `f_rest` ordering:
    `shN` shape `(N, K, 3)` is transposed to `(N, 3, K)` and flattened to `3*K` floats (`f_rest_0..3*K-1`).
    """
    m = np.asarray(means, dtype="<f4").reshape(-1, 3)
    n = len(m)
    q = np.asarray(quats_wxyz, dtype="<f4").reshape(n, 4)
    s = np.asarray(scales_log, dtype="<f4").reshape(n, 3)
    op = np.asarray(opacities_logit, dtype="<f4").reshape(n)
    dc = np.asarray(sh0, dtype="<f4").reshape(n, 3)

    if shN is not None and np.asarray(shN).size > 0:
        shn_arr = np.asarray(shN, dtype="<f4")
        if shn_arr.ndim != 3 or shn_arr.shape[0] != n or shn_arr.shape[2] != 3:
            raise ValueError(f"Expected shN shape ({n}, K, 3), got {shn_arr.shape}")
        n_rest = int(shn_arr.shape[1] * 3)
        f_rest_flat = shn_arr.transpose(0, 2, 1).reshape(n, n_rest)
    else:
        n_rest = 0
        f_rest_flat = None

    prop_lines = [
        "property float x",
        "property float y",
        "property float z",
        "property float nx",
        "property float ny",
        "property float nz",
        "property float f_dc_0",
        "property float f_dc_1",
        "property float f_dc_2",
    ]
    for i in range(n_rest):
        prop_lines.append(f"property float f_rest_{i}")
    prop_lines.extend(
        [
            "property float opacity",
            "property float scale_0",
            "property float scale_1",
            "property float scale_2",
            "property float rot_0",
            "property float rot_1",
            "property float rot_2",
            "property float rot_3",
        ]
    )
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {n}\n"
        + "\n".join(prop_lines)
        + "\nend_header\n"
    ).encode("ascii")

    n_cols = 17 + n_rest
    rec = np.zeros((n, n_cols), dtype="<f4")
    rec[:, 0:3] = m
    rec[:, 6:9] = dc
    off = 9
    if f_rest_flat is not None:
        rec[:, off : off + n_rest] = f_rest_flat
        off += n_rest
    rec[:, off] = op
    rec[:, off + 1 : off + 4] = s
    rec[:, off + 4 : off + 8] = q

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(header + rec.tobytes())
    return out_path


def evaluate_cloud_against_lidar(
    splat_xyz: np.ndarray,
    lidar_xyz: np.ndarray,
    lidar_cls: np.ndarray | None = None,
    *,
    lod2_facade_enu: np.ndarray | None = None,
    camera_centers_enu: np.ndarray | None = None,
    splat_alpha: np.ndarray | None = None,
    min_alpha: float = 0.15,
    inlier_thresh_m: float = 0.75,
    max_samples: int = 40_000,
) -> dict[str, Any]:
    """Canonical unified geometry evaluation delegating directly to `lab.align_eval.evaluate_lidar_geometry`.

    Ensures both `train_50m.py` and `run_local_brush.py` share ONE definition per metric key,
    separate pure 2025 LiDAR building scores from LoD2.2 wall scores, and compute a non-circular
    `estimated_scale_ratio` over the un-cropped cloud.
    """
    from lab.align_eval import evaluate_lidar_geometry  # type: ignore[import-not-found]

    pts = np.asarray(splat_xyz, dtype=np.float64).reshape(-1, 3)
    l_pts = np.asarray(lidar_xyz, dtype=np.float64).reshape(-1, 3)
    if len(pts) < 10 or len(l_pts) < 10:
        return {
            "lidar_ground_rmse_m": None,
            "lidar_ground_p90_m": None,
            "lidar_ground_fitness": None,
            "lidar_building_rmse_m": None,
            "lidar_building_p90_m": None,
            "lidar_building_fitness": None,
            "lidar_facade_rmse_m": None,
            "lidar_facade_p90_m": None,
            "lidar_facade_fitness": None,
            "lod2_facade_rmse_m": None,
            "lod2_facade_p90_m": None,
            "lod2_facade_fitness": None,
            "estimated_scale_ratio": None,
            "scale_ratio": None,
            "opaque_splats_evaluated": int(len(pts)),
        }

    valid = np.all(np.isfinite(pts), axis=1)
    if splat_alpha is not None and len(splat_alpha) == len(pts):
        valid &= np.asarray(splat_alpha, dtype=np.float64) >= float(min_alpha)
    pts_eval = pts[valid] if int(valid.sum()) >= 50 else pts[np.all(np.isfinite(pts), axis=1)]

    if lidar_cls is not None and len(lidar_cls) == len(l_pts):
        cls_arr = np.asarray(lidar_cls, dtype=np.int32)
        lg = l_pts[cls_arr == 2]
        lb = l_pts[(cls_arr == 6) | ((cls_arr == 1) & (l_pts[:, 1] >= 1.2))]
    else:
        y_p20 = float(np.percentile(l_pts[:, 1], 20))
        lg = l_pts[l_pts[:, 1] <= y_p20 + 0.5]
        lb = l_pts[l_pts[:, 1] > y_p20 + 1.0]

    if len(lg) < 5 or len(lb) < 5:
        return {
            "lidar_ground_rmse_m": None,
            "lidar_ground_p90_m": None,
            "lidar_ground_fitness": None,
            "lidar_building_rmse_m": None,
            "lidar_building_p90_m": None,
            "lidar_building_fitness": None,
            "lidar_facade_rmse_m": None,
            "lidar_facade_p90_m": None,
            "lidar_facade_fitness": None,
            "lod2_facade_rmse_m": None,
            "lod2_facade_p90_m": None,
            "lod2_facade_fitness": None,
            "estimated_scale_ratio": None,
            "scale_ratio": None,
            "opaque_splats_evaluated": int(len(pts_eval)),
        }

    res = evaluate_lidar_geometry(
        pts_eval,
        lg,
        lb,
        lod2_facade_enu=lod2_facade_enu,
        camera_centers_enu=camera_centers_enu,
        inlier_thresh_m=inlier_thresh_m,
        max_eval_points=max_samples,
    )
    res["scale_ratio"] = res["estimated_scale_ratio"]
    res["opaque_splats_evaluated"] = int(len(pts_eval))
    return res


# ---------------------------------------------------------------------------
# Lazy PyTorch Losses & Modules (Exp 0..6 — testable on CPU PyTorch!)
# ---------------------------------------------------------------------------


def compute_color_corrected_psnr(
    pred_rgb: np.ndarray,
    gt_rgb: np.ndarray,
    recon_mask: np.ndarray | None = None,
) -> float:
    """Compute held-out PSNR after per-view 3x4 affine color alignment on valid pixels (fair Exp 3+ bilagrid check)."""
    p = np.clip(np.asarray(pred_rgb, dtype=np.float64), 0.0, 1.0)
    g = np.clip(np.asarray(gt_rgb, dtype=np.float64), 0.0, 1.0)
    if recon_mask is not None:
        m = np.asarray(recon_mask) > 0.5
        if m.ndim == 3:
            m = m[..., 0]
    else:
        m = np.ones(p.shape[:2], dtype=bool)
    n_valid = int(m.sum())
    if n_valid < 16:
        return compute_masked_psnr_ssim(p.astype(np.float32), g.astype(np.float32), m.astype(np.uint8))["psnr_db"]
    X = np.concatenate([p[m], np.ones((n_valid, 1), dtype=np.float64)], axis=1)
    Y = g[m]
    coef, _, _, _ = np.linalg.lstsq(X, Y, rcond=None)
    pred_cc = np.clip(p @ coef[:3, :] + coef[3:4, :], 0.0, 1.0)
    mse = float(np.mean((pred_cc[m] - Y) ** 2))
    if mse <= 1e-12:
        return 100.0
    return float(-10.0 * math.log10(mse))


def compute_exp0_l1_mse_loss_torch(
    pred: Any,
    gt: Any,
    recon_hw: Any,
    mse_weight: float = 0.2,
    torch_mod: Any = None,
) -> tuple[Any, Any, Any]:
    """v1.5 Exp 0 baseline masked objective: (1 - w)*L1 + w*MSE."""
    torch = torch_mod if torch_mod is not None else __import__("torch")
    w_mse = float(mse_weight)
    recon_sum = recon_hw.sum()
    if recon_sum >= 1.0:
        msk = recon_hw[..., None]
        l1_t = (torch.abs(pred - gt) * msk).sum() / (recon_sum * 3.0)
        mse_t = (((pred - gt) ** 2) * msk).sum() / (recon_sum * 3.0)
    else:
        l1_t = pred.sum() * 0.0
        mse_t = l1_t
    total_t = (1.0 - w_mse) * l1_t + w_mse * mse_t
    return total_t, l1_t, mse_t


def compute_scale_flattening_loss_torch(scales_log: Any, torch_mod: Any = None) -> Any:
    """Exp 5 thin-axis scale-flattening loss encouraging Gaussians to behave as flat surfels on walls/roads."""
    torch = torch_mod if torch_mod is not None else __import__("torch")
    min_scale = torch.exp(scales_log.clamp(-12.0, 4.0)).min(dim=-1).values
    return min_scale.mean()


def compute_masked_depth_loss_torch(
    pred_depth_hw: Any,
    target_depth_hw: Any,
    valid_mask_hw: Any,
    torch_mod: Any = None,
) -> Any:
    """Exp 5 sparse metric LiDAR / MoGe-2 depth supervision loss (Huber/L1 on valid pixels)."""
    torch = torch_mod if torch_mod is not None else __import__("torch")
    m = valid_mask_hw.to(dtype=pred_depth_hw.dtype)
    cnt = m.sum()
    if cnt < 1.0:
        return pred_depth_hw.sum() * 0.0
    diff = torch.abs(pred_depth_hw - target_depth_hw) * m
    # Normalize by depth so far/near surfaces contribute balanced relative geometry gradients
    rel = diff / target_depth_hw.clamp_min(1.0)
    return rel.sum() / cnt


def build_fallback_bilagrid_torch(num_views: int, grid_shape: tuple[int, int, int] = (16, 16, 8), device: Any = "cpu") -> Any:
    """Pure-PyTorch per-view affine bilateral grid fallback when `fused_bilagrid` CUDA extension is unavailable."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    gx, gy, gl = (int(grid_shape[0]), int(grid_shape[1]), int(grid_shape[2]))

    class FallbackBilateralGrid(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            # Per-view 3x4 affine color matrices arranged on a (L, Y, X) 3D grid, identity-initialized
            eye34 = torch.tensor(
                [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
                dtype=torch.float32,
                device=device,
            )
            init = eye34.view(1, 12, 1, 1, 1).repeat(int(num_views), 1, gl, gy, gx)
            self.grids = nn.Parameter(init)

        def apply(self, view_idx: int, rgb_hwc: torch.Tensor) -> torch.Tensor:
            h, w, _ = rgb_hwc.shape
            dev = rgb_hwc.device
            luma = (0.2126 * rgb_hwc[..., 0] + 0.7152 * rgb_hwc[..., 1] + 0.0722 * rgb_hwc[..., 2]).clamp(0.0, 1.0)
            xs = torch.linspace(-1.0, 1.0, w, device=dev).view(1, w).expand(h, w)
            ys = torch.linspace(-1.0, 1.0, h, device=dev).view(h, 1).expand(h, w)
            zs = luma * 2.0 - 1.0
            sample_grid = torch.stack([xs, ys, zs], dim=-1).view(1, 1, h, w, 3)
            g = self.grids[int(view_idx) : int(view_idx) + 1]
            sampled = F.grid_sample(g, sample_grid, mode="bilinear", padding_mode="border", align_corners=True)
            aff = sampled[0, :, 0].permute(1, 2, 0).view(h, w, 3, 4)
            ones = torch.ones((h, w, 1), dtype=rgb_hwc.dtype, device=dev)
            rgb1 = torch.cat([rgb_hwc, ones], dim=-1)[..., None]
            out = torch.matmul(aff, rgb1).squeeze(-1)
            return out.clamp(0.0, 1.0)

        def tv_loss(self) -> torch.Tensor:
            dx = (self.grids[:, :, :, :, 1:] - self.grids[:, :, :, :, :-1]).pow(2).mean()
            dy = (self.grids[:, :, :, 1:, :] - self.grids[:, :, :, :-1, :]).pow(2).mean()
            dz = (self.grids[:, :, 1:, :, :] - self.grids[:, :, :-1, :, :]).pow(2).mean()
            return dx + dy + dz

    return FallbackBilateralGrid().to(device)


def compute_bilagrid_identity_loss_torch(grids: Any, torch_mod: Any = None) -> Any:
    """Identity-anchor penalty `mean((grids - I_3x4)^2)` preventing global exposure/contrast washout drift."""
    torch = torch_mod if torch_mod is not None else __import__("torch")
    if grids.ndim != 5 or int(grids.shape[1]) != 12:
        raise ValueError(f"Expected bilateral grids shape (N, 12, L, Y, X), got {tuple(grids.shape)}")
    eye12 = torch.tensor(
        [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        dtype=grids.dtype,
        device=grids.device,
    ).view(1, 12, 1, 1, 1)
    return (grids - eye12).pow(2).mean()


def build_camera_pose_opt_torch(num_views: int, device: Any = "cpu") -> Any:
    """Exp 6 SE(3) tangent-space per-camera pose refinement module (`delta_rot`, `delta_trans`)."""
    import torch
    import torch.nn as nn

    class CameraOptModule(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.delta_rot = nn.Parameter(torch.zeros((int(num_views), 3), dtype=torch.float32, device=device))
            self.delta_trans = nn.Parameter(torch.zeros((int(num_views), 3), dtype=torch.float32, device=device))

        def refine_viewmat(self, view_idx: int, w2c_4x4: torch.Tensor) -> torch.Tensor:
            w = self.delta_rot[int(view_idx)]
            t = self.delta_trans[int(view_idx)]
            theta2 = (w * w).sum()
            zero = w.new_zeros(())
            K = torch.stack(
                [
                    torch.stack([zero, -w[2], w[1]]),
                    torch.stack([w[2], zero, -w[0]]),
                    torch.stack([-w[1], w[0], zero]),
                ]
            )
            eye3 = torch.eye(3, dtype=w.dtype, device=w.device)
            # Taylor-safe Rodrigues exp(K)
            theta = torch.sqrt(theta2 + 1e-12)
            a = torch.where(theta2 > 1e-8, torch.sin(theta) / theta, 1.0 - theta2 / 6.0)
            b = torch.where(theta2 > 1e-8, (1.0 - torch.cos(theta)) / (theta2 + 1e-12), 0.5 - theta2 / 24.0)
            R_delta = eye3 + a * K + b * (K @ K)
            delta = torch.eye(4, dtype=w2c_4x4.dtype, device=w2c_4x4.device)
            delta[:3, :3] = R_delta
            delta[:3, 3] = t
            return delta @ w2c_4x4

    return CameraOptModule().to(device)


# ---------------------------------------------------------------------------
# GPU Training Pipeline (`gsplat 1.5.3` on Colab L4 / A100 / CUDA)
# ---------------------------------------------------------------------------


def _load_image_rgb_u8(path: Path) -> np.ndarray:
    try:
        import cv2  # type: ignore[import-not-found]

        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"Could not read image: {path}")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    except ImportError:
        from PIL import Image  # type: ignore[import-not-found]

        return np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)


def _compute_segformer_sky_mask(rgb_u8: np.ndarray, pipeline_obj: Any) -> np.ndarray:
    """Optional SegFormer-b0 ADE20K sky segmentation (class label == 'sky')."""
    from PIL import Image  # type: ignore[import-not-found]

    pil_im = Image.fromarray(rgb_u8)
    segs = pipeline_obj(pil_im)
    h, w = rgb_u8.shape[:2]
    sky = np.zeros((h, w), dtype=np.uint8)
    for item in segs:
        if str(item.get("label", "")).strip().lower() == "sky":
            m = np.asarray(item["mask"], dtype=np.uint8)
            sky = np.maximum(sky, np.where(m > 127, np.uint8(255), np.uint8(0)))
    return sky


def load_train_eval_split(
    data_dir: Path,
    image_names: list[str],
    *,
    eval_every: int = 8,
) -> dict[str, Any]:
    """Load canonical `train_eval_split.json` (`train_frames`/`eval_frames`) or build a deterministic split.

    Fails loudly (`ValueError`) if `train_eval_split.json` exists but yields zero matching eval frames
    against `image_names` (preventing silent schema drift between `build_square.py`, `train_50m.py`, and Brush).
    """
    names = list(image_names)
    if not names:
        raise ValueError("image_names must be non-empty.")
    split_json = Path(data_dir) / "train_eval_split.json"
    if split_json.exists():
        split_doc = json.loads(split_json.read_text(encoding="utf-8"))
        raw_eval = split_doc.get("eval_frames")
        if raw_eval is None:
            raw_eval = split_doc.get("eval_images") or split_doc.get("heldout_images")
        if not isinstance(raw_eval, list) or len(raw_eval) == 0:
            raise ValueError(
                f"{split_json} exists but has no non-empty 'eval_frames' list (keys={sorted(split_doc.keys())})."
            )
        eval_set = set(str(x) for x in raw_eval)
        raw_train = split_doc.get("train_frames")
        if raw_train is not None:
            if not isinstance(raw_train, list) or len(raw_train) == 0:
                raise ValueError(f"{split_json} has invalid or empty 'train_frames'.")
            train_set = set(str(x) for x in raw_train)
            overlap = sorted(eval_set & train_set)
            if overlap:
                raise ValueError(f"{split_json} has overlapping train/eval frames: {overlap[:5]}")
            unaccounted = [nm for nm in names if nm not in eval_set and nm not in train_set]
            if unaccounted:
                raise ValueError(
                    f"{split_json} does not partition registered images: {len(unaccounted)} unexpected images "
                    f"(e.g. {unaccounted[:5]}) are in neither train_frames nor eval_frames."
                )
            unregistered_eval = sorted(eval_set - set(names))
            unregistered_train = sorted(train_set - set(names))
        else:
            train_set = set(names) - eval_set
            unregistered_eval = sorted(eval_set - set(names))
            unregistered_train = []

        eval_indices = [i for i, nm in enumerate(names) if nm in eval_set]
        train_indices = [i for i, nm in enumerate(names) if nm in train_set]
        if not eval_indices:
            raise ValueError(
                f"{split_json} eval_frames ({len(eval_set)} entries) matched 0 of {len(names)} registered images."
            )
        if not train_indices:
            raise ValueError(f"{split_json} left 0 training images out of {len(names)} registered images.")
        return {
            "source": str(split_json),
            "train_indices": train_indices,
            "eval_indices": eval_indices,
            "train_frames": [names[i] for i in train_indices],
            "eval_frames": [names[i] for i in eval_indices],
            "unregistered_eval_frames": unregistered_eval,
            "unregistered_train_frames": unregistered_train,
            "eval_every": int(split_doc.get("eval_every", eval_every)),
            "eval_offset": int(split_doc.get("eval_offset", 0)),
        }

    sp = split_train_eval_indices(len(names), eval_every=int(eval_every))
    return {
        "source": "fallback_stride",
        "train_indices": sp["train_indices"],
        "eval_indices": sp["eval_indices"],
        "train_frames": [names[i] for i in sp["train_indices"]],
        "eval_frames": [names[i] for i in sp["eval_indices"]],
        "eval_every": int(sp["eval_every"]),
        "eval_offset": int(sp["eval_every"]) // 2,
    }


def prepare_camera_undistort_info(cam: dict[str, Any], cfg: ExperimentConfig) -> dict[str, Any]:
    """Honor `cfg.camera_model` & `cfg.use_3dgut` and return aligned intrinsics, undistortion maps & distortion metadata."""
    w, h = int(cam["width"]), int(cam["height"])
    src_model = str(cam["model"]).upper()
    params = [float(x) for x in cam["params"]]

    if src_model in ("OPENCV", "PINHOLE"):
        fx, fy, cx, cy = params[0], params[1], params[2], params[3]
    else:
        fx = fy = params[0]
        cx, cy = params[1], params[2]
    K_pinhole = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)

    # Exp 6 3DGUT natively renders distorted OPENCV cameras (gsplat 1.5.3 expects radial_coeffs shape [C, 6], tangential [C, 2])
    if cfg.use_3dgut and src_model == "OPENCV":
        k1, k2, p1, p2 = params[4:8]
        return {
            "map_x": None,
            "map_y": None,
            "valid_u8": np.full((h, w), 255, dtype=np.uint8),
            "K_new": K_pinhole,
            "radial_coeffs": [k1, k2, 0.0, 0.0, 0.0, 0.0],
            "tangential_coeffs": [p1, p2],
            "distortion_coeffs": (k1, k2, p1, p2),
            "undistortion_applied": False,
            "actual_camera_model": "OPENCV",
            "colmap_source_model": src_model,
            "undistortion_mode": "opencv_native_3dgut",
        }

    # Exp 0 baseline: SIMPLE_PINHOLE passthrough (raw images without undistortion)
    if cfg.camera_model == "SIMPLE_PINHOLE":
        return {
            "map_x": None,
            "map_y": None,
            "valid_u8": np.full((h, w), 255, dtype=np.uint8),
            "K_new": K_pinhole,
            "radial_coeffs": None,
            "tangential_coeffs": None,
            "distortion_coeffs": None,
            "undistortion_applied": False,
            "actual_camera_model": "SIMPLE_PINHOLE",
            "colmap_source_model": src_model,
            "undistortion_mode": "pinhole_passthrough",
        }

    if cfg.camera_model == "SIMPLE_RADIAL":
        if src_model == "SIMPLE_RADIAL":
            info = compute_simple_radial_undistort_maps(w, h, "SIMPLE_RADIAL", params)
        elif src_model == "OPENCV":
            f_avg = 0.5 * (fx + fy)
            info = compute_simple_radial_undistort_maps(w, h, "SIMPLE_RADIAL", [f_avg, cx, cy, params[4]])
        else:
            info = compute_simple_radial_undistort_maps(w, h, src_model, params)
        info["radial_coeffs"] = None
        info["tangential_coeffs"] = None
        info["distortion_coeffs"] = None
        info["actual_camera_model"] = "SIMPLE_RADIAL"
        info["colmap_source_model"] = src_model
        info["undistortion_mode"] = "simple_radial_to_pinhole" if info["undistortion_applied"] else "pinhole_passthrough"
        return info

    # Default OPENCV / PINHOLE undistortion to pinhole
    if src_model == "OPENCV":
        info = compute_opencv_undistort_maps(w, h, params)
        info["radial_coeffs"] = None
        info["tangential_coeffs"] = None
        info["distortion_coeffs"] = None
        info["actual_camera_model"] = "OPENCV"
        info["colmap_source_model"] = src_model
        info["undistortion_mode"] = "opencv_to_pinhole" if info["undistortion_applied"] else "pinhole_passthrough"
        return info

    info = compute_simple_radial_undistort_maps(w, h, src_model, params)
    info["radial_coeffs"] = None
    info["tangential_coeffs"] = None
    info["distortion_coeffs"] = None
    info["actual_camera_model"] = src_model
    info["colmap_source_model"] = src_model
    info["undistortion_mode"] = "simple_radial_to_pinhole" if info["undistortion_applied"] else "pinhole_passthrough"
    return info


def init_gsplat_strategy(
    cfg: ExperimentConfig,
    scene_scale: float,
    params_dict: Any,
    optimizers: dict[str, Any],
    default_strategy_cls: Any,
    mcmc_strategy_cls: Any,
) -> tuple[Any, Any]:
    """Instantiate & initialize `DefaultStrategy` or `MCMCStrategy` matching exact gsplat 1.5.3 signatures.

    Crucially, `MCMCStrategy.initialize_state()` takes NO arguments, whereas `DefaultStrategy.initialize_state`
    accepts `scene_scale=scene_scale`.
    """
    if cfg.strategy == "mcmc":
        strategy = mcmc_strategy_cls(
            cap_max=cfg.mcmc_cap_max,
            noise_lr=cfg.mcmc_noise_lr,
            refine_start_iter=min(500, max(100, int(cfg.steps * 0.05))),
            refine_stop_iter=max(500, int(cfg.steps * 0.85)),
            refine_every=100,
            min_opacity=cfg.mcmc_min_opacity,
        )
        strategy.check_sanity(params_dict, optimizers)
        strategy_state = strategy.initialize_state()
        return strategy, strategy_state

    dens = resolve_densification_config(
        cfg.steps,
        scene_scale,
        use_absgrad=cfg.use_absgrad,
        grow_scale3d_override=cfg.grow_scale3d,
        prune_scale3d=cfg.prune_scale3d,
        max_gaussians_cap=cfg.max_gaussians,
    )
    strategy = default_strategy_cls(
        refine_start_iter=dens["refine_start_iter"],
        refine_stop_iter=dens["refine_stop_iter"],
        refine_every=dens["refine_every"],
        reset_every=dens["reset_every"],
        absgrad=cfg.use_absgrad,
        grow_grad2d=cfg.grow_grad2d,
        grow_scale3d=cfg.grow_scale3d,
        prune_scale3d=cfg.prune_scale3d,
        prune_opa=dens["prune_opa"],
    )
    strategy.check_sanity(params_dict, optimizers)
    strategy_state = strategy.initialize_state(scene_scale=scene_scale)
    return strategy, strategy_state


def build_gsplat_raster_kwargs(
    view: dict[str, Any],
    cfg: ExperimentConfig,
    *,
    means: Any,
    quats: Any,
    scales: Any,
    opacities: Any,
    colors: Any,
    viewmat: Any,
    sh_degree: int,
    device: Any,
    torch_mod: Any,
    is_eval: bool = False,
) -> dict[str, Any]:
    """Build consistent gsplat 1.5.3 `rasterization(**kwargs)` for BOTH training and held-out evaluation.

    Ensures Exp 6 `with_ut` / `with_eval3d` / `radial_coeffs` (`[1, 6]`) / `tangential_coeffs` (`[1, 2]`)
    are applied identically during training AND held-out evaluation against distorted photos.
    """
    rast_kwargs: dict[str, Any] = {
        "means": means,
        "quats": quats,
        "scales": scales,
        "opacities": opacities,
        "colors": colors,
        "viewmats": viewmat[None],
        "Ks": view["K"][None],
        "width": int(view["width"]),
        "height": int(view["height"]),
        "sh_degree": int(sh_degree),
        "packed": False,
        "absgrad": False if is_eval else bool(cfg.use_absgrad and cfg.strategy == "default"),
        "rasterize_mode": cfg.rasterize_mode,
        "render_mode": "RGB" if is_eval else cfg.render_mode,
    }
    if cfg.use_3dgut:
        rast_kwargs["camera_model"] = "pinhole"
        rast_kwargs["with_ut"] = True
        rast_kwargs["with_eval3d"] = True
        if view.get("radial_coeffs") is not None:
            rc = list(view["radial_coeffs"])
            if len(rc) < 6:
                rc = rc + [0.0] * (6 - len(rc))
            rast_kwargs["radial_coeffs"] = torch_mod.tensor(rc[:6], dtype=torch_mod.float32, device=device)[None]
        if view.get("tangential_coeffs") is not None:
            tc = list(view["tangential_coeffs"])[:2]
            rast_kwargs["tangential_coeffs"] = torch_mod.tensor(tc, dtype=torch_mod.float32, device=device)[None]
    return rast_kwargs


def score_post_decode_spz(
    spz_path: Path,
    heldout_views: list[dict[str, Any]],
    cfg: ExperimentConfig,
    *,
    rasterization_fn: Any,
    device: Any,
    torch_mod: Any,
    pre_psnr_db: float | None = None,
    pre_ssim: float | None = None,
) -> dict[str, Any]:
    """Actually decode exported `.spz` via `lab.spz_io.load_spz`, re-render held-out views, and measure quantization delta."""
    from lab.spz_io import load_spz  # type: ignore[import-not-found]

    cloud = load_spz(spz_path)
    if cloud.num_points == 0 or not heldout_views:
        return {
            "decoded_gaussians": int(cloud.num_points),
            "decoded_sh_degree": int(cloud.sh_degree),
            "spz_version": int(cloud.version),
            "post_decode_spz_psnr_db": None,
            "post_decode_spz_ssim": None,
            "delta_psnr_spz_db": None,
            "delta_ssim_spz": None,
        }

    # `load_spz` returns rotations_xyzw; gsplat expects wxyz
    q_wxyz = np.concatenate([cloud.rotations_xyzw[:, 3:4], cloud.rotations_xyzw[:, :3]], axis=-1).astype(np.float32)
    m_t = torch_mod.from_numpy(cloud.positions.astype(np.float32)).to(device)
    q_t = torch_mod.from_numpy(q_wxyz).to(device)
    s_t = torch_mod.exp(torch_mod.from_numpy(cloud.scales_log.astype(np.float32)).to(device))
    o_t = torch_mod.from_numpy(cloud.alphas.astype(np.float32)).to(device)
    if cloud.sh_rest is not None and cloud.sh_rest.size > 0 and cloud.sh_degree > 0:
        sh_rest = cloud.sh_rest.astype(np.float32)
        c_t = torch_mod.cat(
            [torch_mod.from_numpy(cloud.sh0[:, None, :].astype(np.float32)).to(device), torch_mod.from_numpy(sh_rest).to(device)],
            dim=1,
        )
        eff_sh = int(cloud.sh_degree)
    else:
        c_t = torch_mod.from_numpy(cloud.sh0[:, None, :].astype(np.float32)).to(device)
        eff_sh = 0

    psnrs, ssims = [], []
    with torch_mod.no_grad():
        for v in heldout_views:
            rk = build_gsplat_raster_kwargs(
                v,
                cfg,
                means=m_t,
                quats=q_t,
                scales=s_t,
                opacities=o_t,
                colors=c_t,
                viewmat=v["w2c"],
                sh_degree=eff_sh,
                device=device,
                torch_mod=torch_mod,
                is_eval=True,
            )
            r_out, _, _ = rasterization_fn(**rk)
            pred_np = r_out[0, ..., :3].clamp(0.0, 1.0).cpu().numpy()
            gt_np = v["rgb_u8"].astype(np.float32) / 255.0
            m_res = compute_masked_psnr_ssim(pred_np, gt_np, v["recon_01"])
            psnrs.append(m_res["psnr_db"])
            ssims.append(m_res["ssim"])

    dec_psnr = float(np.mean(psnrs)) if psnrs else None
    dec_ssim = float(np.mean(ssims)) if ssims else None
    return {
        "decoded_gaussians": int(cloud.num_points),
        "decoded_sh_degree": int(eff_sh),
        "spz_version": int(cloud.version),
        "post_decode_spz_psnr_db": round(dec_psnr, 4) if dec_psnr is not None else None,
        "post_decode_spz_ssim": round(dec_ssim, 6) if dec_ssim is not None else None,
        "delta_psnr_spz_db": round(dec_psnr - pre_psnr_db, 4) if (dec_psnr is not None and pre_psnr_db is not None) else None,
        "delta_ssim_spz": round(dec_ssim - pre_ssim, 6) if (dec_ssim is not None and pre_ssim is not None) else None,
    }


def _has_zstd_decoder() -> bool:
    """Return True if either the `zstandard` Python package or `zstd` CLI binary is available for SPZ v4 decode."""
    return importlib.util.find_spec("zstandard") is not None or shutil.which("zstd") is not None


def _export_formats_and_score_post_decode(
    cfg: ExperimentConfig,
    exp_dir: Path,
    ply_path: Path,
    spz_cli: Path | None = None,
    *,
    heldout_views: list[dict[str, Any]] | None = None,
    rasterization_fn: Any = None,
    device: Any = None,
    torch_mod: Any = None,
    pre_psnr_db: float | None = None,
    pre_ssim: float | None = None,
) -> dict[str, Any]:
    """Export `.spz` (Niantic CLI v4 or pure-Python v3) + optional `.sog`, and score post-decode `.spz` when requested."""
    results: dict[str, Any] = {
        "ply_path": str(ply_path),
        "ply_bytes": int(ply_path.stat().st_size),
        "spz_path": None,
        "spz_bytes": None,
        "spz_encoder": None,
        "effective_spz_version": None,
        "spz_antialiased_flag": None,
        "spz_export_error": None,
    }
    spz_path = exp_dir / "model.spz"
    if "spz" in cfg.export_formats:
        cli = spz_cli or (Path("/content/spz_build/ply_to_spz") if Path("/content/spz_build/ply_to_spz").exists() else None)
        if cli is not None and Path(cli).exists():
            cmd = [str(cli), str(ply_path), str(spz_path)]
            subprocess.run(cmd, check=True)
            results["spz_path"] = str(spz_path)
            results["spz_bytes"] = int(spz_path.stat().st_size)
            results["spz_encoder"] = "niantic_cli"
            # Read actual SPZ version and antialiased flag directly from the exported binary header (B6)
            from lab.spz_io import load_spz  # type: ignore[import-not-found]

            hdr_cloud = load_spz(spz_path)
            results["effective_spz_version"] = int(hdr_cloud.version)
            results["spz_antialiased_flag"] = bool(hdr_cloud.antialiased)
        else:
            try:
                from lab.spz_io import encode_spz_v3_bytes, load_spz, read_3dgs_ply  # type: ignore[import-not-found]

                cloud_ply = read_3dgs_ply(ply_path)
                anti = cfg.rasterize_mode == "antialiased"
                spz_bytes_raw = encode_spz_v3_bytes(
                    cloud_ply.positions,
                    cloud_ply.scales_log,
                    cloud_ply.rotations_xyzw,
                    cloud_ply.alphas,
                    sh0=cloud_ply.sh0,
                    sh_rest=cloud_ply.sh_rest,
                    antialiased=anti,
                    sh1_bits=cfg.spz_sh1_bits,
                    sh_rest_bits=cfg.spz_sh_rest_bits,
                )
                spz_path.write_bytes(spz_bytes_raw)
                hdr_cloud = load_spz(spz_path)
                results["spz_path"] = str(spz_path)
                results["spz_bytes"] = int(len(spz_bytes_raw))
                results["spz_encoder"] = "python_v3"
                results["effective_spz_version"] = int(hdr_cloud.version)
                results["spz_antialiased_flag"] = bool(hdr_cloud.antialiased)
            except Exception as exc:
                results["spz_export_error"] = f"{type(exc).__name__}: {exc}"
                warnings.warn(f"SPZ export failed for {ply_path}: {exc}", RuntimeWarning, stacklevel=2)

    if cfg.eval_post_decode:
        if not results["spz_path"]:
            raise RuntimeError(
                f"eval_post_decode=True requested for {cfg.exp_id}, but SPZ export failed: {results['spz_export_error']}"
            )
        if not heldout_views or rasterization_fn is None or torch_mod is None:
            raise RuntimeError(f"eval_post_decode=True requires held-out views and rasterizer for {cfg.exp_id}.")
        results["spz_decode_eval"] = score_post_decode_spz(
            Path(results["spz_path"]),
            heldout_views,
            cfg,
            rasterization_fn=rasterization_fn,
            device=device,
            torch_mod=torch_mod,
            pre_psnr_db=pre_psnr_db,
            pre_ssim=pre_ssim,
        )

    return results


def train_gsplat_experiment(
    cfg: ExperimentConfig,
    data_dir: Path,
    out_root: Path,
    *,
    spz_cli: Path | None = None,
    gsplat_mod: Any = None,
    device_override: Any = None,
) -> dict[str, Any]:
    """Execute one full `Exp 0..Exp 6` training + evaluation run on CUDA (`gsplat 1.5.3`).

    `gsplat_mod` and `device_override` allow end-to-end CPU integration testing against a strict
    gsplat 1.5.3 signature substitute without relaxing CUDA checks in production runs.
    """
    import torch
    import torch.nn.functional as F

    if gsplat_mod is None:
        import gsplat as gsplat_pkg  # type: ignore[import-not-found]
    else:
        gsplat_pkg = gsplat_mod
    DefaultStrategy = gsplat_pkg.DefaultStrategy
    MCMCStrategy = gsplat_pkg.MCMCStrategy
    rasterization = gsplat_pkg.rasterization

    if device_override is not None:
        device = torch.device(device_override)
    else:
        if not torch.cuda.is_available():
            raise RuntimeError("gsplat 1.5.3 training requires a CUDA GPU (use experiments/run_local_brush.py on Apple Silicon).")
        device = torch.device("cuda")

    torch.manual_seed(int(cfg.seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(cfg.seed))

    # Preflight SPZ v4 decode dependency before training starts when an external CLI will produce SPZ for post-decode eval (B6)
    resolved_cli = spz_cli or (Path("/content/spz_build/ply_to_spz") if Path("/content/spz_build/ply_to_spz").exists() else None)
    if cfg.eval_post_decode and "spz" in cfg.export_formats and resolved_cli is not None and Path(resolved_cli).exists():
        if not _has_zstd_decoder():
            raise RuntimeError(
                f"Experiment {cfg.exp_id} uses external SPZ CLI ({resolved_cli}) with eval_post_decode=True, "
                "which requires `zstandard` or the `zstd` binary to decode SPZ v4. Install `zstandard` or omit --spz-cli to use Python SPZ v3."
            )

    t0 = time.time()
    data_path = Path(data_dir)
    exp_dir = Path(out_root) / cfg.exp_id
    exp_dir.mkdir(parents=True, exist_ok=True)

    sparse = load_colmap_sparse(data_path / "sparse")
    cameras = sparse["cameras"]
    images = sparse["images"]
    if len(images) < 2:
        raise RuntimeError(f"Expected >= 2 registered COLMAP images in {data_path / 'sparse'}, got {len(images)}")

    # Pre-aligned metric LiDAR cloud (`enu_yup_rhs`) — fail loudly if a LiDAR preset lacks lidar_50m.ply (B6)
    lidar_ply = data_path / "lidar_50m.ply"
    needs_lidar = cfg.init_source == "sfm_plus_lidar" or cfg.lidar_depth_weight > 0.0
    if needs_lidar and not lidar_ply.is_file():
        raise FileNotFoundError(
            f"Experiment {cfg.exp_id} requires {lidar_ply} (init_source={cfg.init_source}, "
            f"lidar_depth_weight={cfg.lidar_depth_weight}), but file does not exist."
        )
    lidar_data = load_lidar_ply(lidar_ply) if lidar_ply.is_file() else None

    # Build initialization point cloud (SfM-only vs SfM U Ortho-RGB LiDAR)
    if cfg.init_source == "sfm_plus_lidar":
        assert lidar_data is not None
        pts_np, rgb_np, init_stats = merge_sfm_and_lidar_init(
            sparse["points_xyz"],
            sparse["points_rgb"],
            lidar_data["xyz"],
            lidar_data["rgb"],
            lidar_data["classification"],
            max_lidar_points=cfg.lidar_max_init_points,
            voxel_size_m=cfg.lidar_voxel_m,
            seed=cfg.seed,
        )
    else:
        pts_np = sparse["points_xyz"]
        rgb_np = sparse["points_rgb"]
        init_stats = {"sfm_points": int(len(pts_np)), "lidar_points_added": 0, "total_init_points": int(len(pts_np))}

    cams_np = np.stack([im["center_xyz"] for im in images], axis=0).astype(np.float64)
    scene_scale, cam_med = compute_robust_scene_scale(cams_np)

    # Undistortion maps per camera (skipped when Exp 6 3DGUT natively handles OPENCV distortion)
    try:
        import cv2 as cv2_mod  # type: ignore[import-not-found]
    except ImportError:
        cv2_mod = None

    undist_by_cam: dict[int, dict[str, Any]] = {}
    for cid, cam in cameras.items():
        undist_by_cam[cid] = prepare_camera_undistort_info(cam, cfg)

    # Load LoD2.2 building mesh triangles for visibility-filtered LiDAR depth occlusion (B4)
    lod2_glb = data_path / "buildings_lod2_50m.glb"
    occluder_tris_enu = load_glb_triangles_enu(lod2_glb) if (cfg.lidar_depth_weight > 0.0 and lod2_glb.is_file()) else None
    lod2_walls_path = data_path / "lod2_walls_enu.npy"
    lod2_walls_enu = np.load(lod2_walls_path, allow_pickle=False).astype(np.float64) if lod2_walls_path.is_file() else None

    segformer_pipe = None
    if cfg.sky_mask_mode == "segformer" and cfg.sky_alpha_weight > 0.0:
        from transformers import pipeline as hf_pipeline  # type: ignore[import-not-found]

        segformer_pipe = hf_pipeline("image-segmentation", model="nvidia/segformer-b0-finetuned-ade-512-512", device=0)

    # Load views, compute sky masks + SfM veto, undistort, and optionally project occluded + distortion-consistent LiDAR depth
    images_dir = data_path / "images"
    masks_dir = data_path / "masks"
    sky_enabled = cfg.sky_mask_mode != "none" and cfg.sky_alpha_weight > 0.0
    all_views: list[dict[str, Any]] = []
    for idx, im in enumerate(images):
        cam = cameras[im["camera_id"]]
        u_info = undist_by_cam[im["camera_id"]]
        rgb_raw = _load_image_rgb_u8(images_dir / im["name"])
        h, w = rgb_raw.shape[:2]

        mask_file = masks_dir / f"{im['name']}.png"
        if mask_file.exists():
            dyn_raw = np.asarray(_load_image_rgb_u8(mask_file)[:, :, 0], dtype=np.uint8)
        else:
            dyn_raw = np.full((h, w), 255, dtype=np.uint8)

        if sky_enabled:
            if segformer_pipe is not None:
                sky_raw = _compute_segformer_sky_mask(rgb_raw, segformer_pipe)
                sky_raw = np.where((sky_raw > 127) & (dyn_raw > 127), np.uint8(255), np.uint8(0))
            else:
                sky_raw, _ = estimate_sky_mask(rgb_raw, dyn_keep_u8=dyn_raw)
                sky_raw, _ = veto_sky_mask_with_sfm_points(sky_raw, im["obs_xy"])
        else:
            sky_raw = np.zeros((h, w), dtype=np.uint8)

        u_frame = undistort_frame_and_masks(rgb_raw, dyn_raw, sky_raw, u_info, sky_enabled=sky_enabled, cv2_mod=cv2_mod)
        lidar_depth_hw = None
        lidar_valid_hw = None
        if cfg.lidar_depth_weight > 0.0 and lidar_data is not None and not cfg.pose_opt:
            lidar_depth_hw, lidar_valid_hw = project_lidar_depth_map(
                lidar_data["xyz"],
                u_info["K_new"],
                im["w2c_4x4"],
                w,
                h,
                lidar_classification=lidar_data["classification"],
                distortion_coeffs=u_info.get("distortion_coeffs"),
                occluder_triangles_enu=occluder_tris_enu,
            )

        all_views.append(
            {
                "view_idx": idx,
                "name": im["name"],
                "width": w,
                "height": h,
                "K_np": u_info["K_new"],
                "K": torch.tensor(u_info["K_new"], dtype=torch.float32, device=device),
                "w2c": torch.tensor(im["w2c_4x4"], dtype=torch.float32, device=device),
                "radial_coeffs": u_info.get("radial_coeffs"),
                "tangential_coeffs": u_info.get("tangential_coeffs"),
                "distortion_coeffs": u_info.get("distortion_coeffs"),
                "rgb_u8": u_frame["rgb_u8"],
                "recon_01": np.ascontiguousarray((u_frame["recon_u8"] > 127).astype(np.uint8)),
                "sky_01": np.ascontiguousarray((u_frame["sky_u8"] > 127).astype(np.uint8)),
                "lidar_depth_hw": lidar_depth_hw,
                "lidar_valid_hw": lidar_valid_hw,
            }
        )

    # Canonical train/eval split (reads train_frames/eval_frames from square_50m/train_eval_split.json; fails loudly on mismatch)
    split_res = load_train_eval_split(data_path, [v["name"] for v in all_views], eval_every=cfg.eval_every_n_views)
    train_views = [all_views[i] for i in split_res["train_indices"]]
    heldout_views = [all_views[i] for i in split_res["eval_indices"]]

    # Initialize Gaussian parameters
    tree = cKDTree(pts_np)
    dists, _ = tree.query(pts_np, k=min(4, len(pts_np)))
    avg_dist = np.clip(dists[:, 1:].mean(axis=1), 1e-4, scene_scale * 0.15)
    sh0_init = (rgb_np - 0.5) / SH_C0
    n_sh_rest = (cfg.sh_degree + 1) ** 2 - 1

    param_map: dict[str, torch.nn.Parameter] = {
        "means": torch.nn.Parameter(torch.from_numpy(pts_np).to(device)),
        "scales": torch.nn.Parameter(
            torch.log(torch.from_numpy(np.repeat(avg_dist[:, None], 3, axis=1).astype(np.float32))).to(device)
        ),
        "quats": torch.nn.Parameter(
            torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32, device=device).repeat(len(pts_np), 1)
        ),
        "opacities": torch.nn.Parameter(torch.logit(torch.full((len(pts_np),), 0.1, dtype=torch.float32, device=device))),
        "sh0": torch.nn.Parameter(torch.from_numpy(sh0_init[:, None, :]).to(device)),
    }
    if n_sh_rest > 0:
        param_map["shN"] = torch.nn.Parameter(torch.zeros((len(pts_np), n_sh_rest, 3), dtype=torch.float32, device=device))

    params_dict = torch.nn.ParameterDict(param_map)
    lrs = {
        "means": compute_means_lr(0, cfg.steps, scene_scale),
        "scales": 5e-3,
        "quats": 1e-3,
        "opacities": 5e-2,
        "sh0": 2.5e-3,
    }
    if n_sh_rest > 0:
        lrs["shN"] = 2.5e-3 / 20.0
    optimizers = {k: torch.optim.Adam([params_dict[k]], lr=v, eps=1e-15) for k, v in lrs.items()}

    # Strategy: DefaultStrategy vs MCMCStrategy (exact gsplat 1.5.3 initialize_state signatures)
    strategy, strategy_state = init_gsplat_strategy(cfg, scene_scale, params_dict, optimizers, DefaultStrategy, MCMCStrategy)

    # Optional Exp 3 BilateralGrid
    bilagrid_mod = None
    bilagrid_opt = None
    bilagrid_backend = "none"
    if cfg.use_bilagrid:
        try:
            from fused_bilagrid import BilateralGrid, slice as bg_slice, total_variation_loss  # type: ignore[import-not-found]

            bilagrid_mod = BilateralGrid(
                len(all_views),
                grid_X=cfg.bilagrid_shape[0],
                grid_Y=cfg.bilagrid_shape[1],
                grid_W=cfg.bilagrid_shape[2],
            ).to(device)
            bilagrid_backend = "fused_bilagrid"
        except ImportError:
            bilagrid_mod = build_fallback_bilagrid_torch(len(all_views), cfg.bilagrid_shape, device=device)
            bg_slice = None
            total_variation_loss = None
            bilagrid_backend = "torch_fallback"
        bilagrid_opt = torch.optim.Adam(bilagrid_mod.parameters(), lr=cfg.bilagrid_lr)

    # Optional Exp 6 pose_opt
    pose_opt_mod = None
    pose_opt_optim = None
    if cfg.pose_opt and cfg.pose_opt_lr > 0.0:
        pose_opt_mod = build_camera_pose_opt_torch(len(all_views), device=device)
        pose_opt_optim = torch.optim.Adam(pose_opt_mod.parameters(), lr=cfg.pose_opt_lr)

    ssim_kernels = build_gaussian_ssim_kernels_torch(device, kernel_size=11, sigma=1.5, torch_mod=torch)
    rng = np.random.default_rng(cfg.seed)
    epoch_order = rng.permutation(len(train_views))
    epoch_ptr = 0

    for step in range(cfg.steps):
        lr_now = compute_means_lr(step, cfg.steps, scene_scale)
        for pg in optimizers["means"].param_groups:
            pg["lr"] = lr_now

        if epoch_ptr >= len(epoch_order):
            epoch_order = rng.permutation(len(train_views))
            epoch_ptr = 0
        view = train_views[int(epoch_order[epoch_ptr])]
        epoch_ptr += 1

        gt = torch.from_numpy(view["rgb_u8"]).to(device=device, dtype=torch.float32) / 255.0
        recon_msk = torch.from_numpy(view["recon_01"]).to(device=device, dtype=torch.float32)
        sky_msk = torch.from_numpy(view["sky_01"]).to(device=device, dtype=torch.float32)
        w2c = pose_opt_mod.refine_viewmat(view["view_idx"], view["w2c"]) if pose_opt_mod is not None else view["w2c"]

        if n_sh_rest > 0:
            colors = torch.cat([params_dict["sh0"], params_dict["shN"]], dim=1)
            active_sh = min(cfg.sh_degree, step // max(cfg.sh_warmup_every, 1)) if cfg.sh_warmup_every > 0 else cfg.sh_degree
        else:
            colors = params_dict["sh0"]
            active_sh = 0

        rast_kwargs = build_gsplat_raster_kwargs(
            view,
            cfg,
            means=params_dict["means"],
            quats=F.normalize(params_dict["quats"], dim=-1),
            scales=torch.exp(params_dict["scales"]),
            opacities=torch.sigmoid(params_dict["opacities"]),
            colors=colors,
            viewmat=w2c,
            sh_degree=active_sh,
            device=device,
            torch_mod=torch,
            is_eval=False,
        )

        renders, alphas, info = rasterization(**rast_kwargs)
        strategy.step_pre_backward(params_dict, optimizers, strategy_state, step, info)

        pred_rgb = renders[0, ..., :3]
        pred_depth = renders[0, ..., 3] if (cfg.render_mode == "RGB+ED" and renders.shape[-1] >= 4) else None
        alpha_hw = alphas[0, ..., 0]

        if bilagrid_mod is not None:
            if bilagrid_backend == "fused_bilagrid":
                grid_y, grid_x = torch.meshgrid(
                    (torch.arange(view["height"], device=device) + 0.5) / view["height"],
                    (torch.arange(view["width"], device=device) + 0.5) / view["width"],
                    indexing="ij",
                )
                grid_xy = torch.stack([grid_x, grid_y], dim=-1).unsqueeze(0)
                pred_rgb = bg_slice(bilagrid_mod, grid_xy, pred_rgb.unsqueeze(0), torch.tensor([view["view_idx"]], device=device))["rgb"][0]
            else:
                pred_rgb = bilagrid_mod.apply(view["view_idx"], pred_rgb)

        if cfg.loss_mode == "l1_mse":
            loss, _l1, _mse = compute_exp0_l1_mse_loss_torch(pred_rgb, gt, recon_msk, mse_weight=cfg.mse_weight, torch_mod=torch)
        else:
            loss, _l1, _mse, _ssim_l, _sky_l = compute_v16_loss_torch(
                pred_rgb,
                alpha_hw,
                gt,
                recon_msk,
                sky_msk,
                ssim_kernels,
                ssim_weight=cfg.ssim_weight,
                sky_alpha_weight=cfg.sky_alpha_weight,
                torch_mod=torch,
                F_mod=F,
            )

        if bilagrid_mod is not None and cfg.bilagrid_tv_weight > 0.0:
            tv_val = total_variation_loss(bilagrid_mod.grids) if bilagrid_backend == "fused_bilagrid" else bilagrid_mod.tv_loss()
            loss = loss + cfg.bilagrid_tv_weight * tv_val
        if bilagrid_mod is not None and cfg.bilagrid_identity_weight > 0.0:
            loss = loss + cfg.bilagrid_identity_weight * compute_bilagrid_identity_loss_torch(
                bilagrid_mod.grids, torch_mod=torch
            )

        if cfg.opacity_reg > 0.0:
            loss = loss + cfg.opacity_reg * torch.sigmoid(params_dict["opacities"]).mean()
        if cfg.scale_reg > 0.0:
            loss = loss + cfg.scale_reg * torch.exp(params_dict["scales"]).mean()
        if cfg.lambda_flat > 0.0:
            loss = loss + cfg.lambda_flat * compute_scale_flattening_loss_torch(params_dict["scales"], torch_mod=torch)
        if cfg.lidar_depth_weight > 0.0 and pred_depth is not None and lidar_data is not None:
            if pose_opt_mod is not None:
                # Re-project LiDAR depth against the effective refined camera pose so rays stay aligned (B4)
                d_np, v_np = project_lidar_depth_map(
                    lidar_data["xyz"],
                    view["K_np"],
                    w2c.detach().cpu().numpy(),
                    view["width"],
                    view["height"],
                    lidar_classification=lidar_data["classification"],
                    distortion_coeffs=view.get("distortion_coeffs"),
                    occluder_triangles_enu=occluder_tris_enu,
                )
            else:
                d_np, v_np = view["lidar_depth_hw"], view["lidar_valid_hw"]
            if d_np is not None and v_np is not None:
                d_gt = torch.from_numpy(d_np).to(device=device)
                d_v = torch.from_numpy(v_np).to(device=device) & (recon_msk > 0.5)
                loss = loss + cfg.lidar_depth_weight * compute_masked_depth_loss_torch(pred_depth, d_gt, d_v, torch_mod=torch)

        loss.backward()
        for opt in optimizers.values():
            opt.step()
            opt.zero_grad(set_to_none=True)
        if bilagrid_opt is not None:
            bilagrid_opt.step()
            bilagrid_opt.zero_grad(set_to_none=True)
        if pose_opt_optim is not None:
            pose_opt_optim.step()
            pose_opt_optim.zero_grad(set_to_none=True)

        if cfg.strategy == "mcmc":
            strategy.step_post_backward(params_dict, optimizers, strategy_state, step, info, lr=lr_now)
        else:
            if len(params_dict["means"]) >= cfg.max_gaussians:
                strategy.grow_grad2d = float("inf")
            elif len(params_dict["means"]) < int(0.9 * cfg.max_gaussians):
                strategy.grow_grad2d = cfg.grow_grad2d
            strategy.step_post_backward(params_dict, optimizers, strategy_state, step, info, packed=False)

    train_sec = time.time() - t0

    # Extract & prune Gaussians
    with torch.no_grad():
        means_raw = params_dict["means"].cpu().numpy()
        quats_raw = F.normalize(params_dict["quats"], dim=-1).cpu().numpy()
        scales_raw = params_dict["scales"].cpu().numpy()
        opac_raw = params_dict["opacities"].cpu().numpy()
        sh0_raw = params_dict["sh0"][:, 0, :].cpu().numpy()
        shN_raw = params_dict["shN"].cpu().numpy() if "shN" in params_dict else None

    idx_keep, prune_stats = prune_gaussians_for_export(
        means_raw, scales_raw, opac_raw, cam_median=cam_med, scene_scale=scene_scale, max_gaussians=cfg.max_gaussians
    )
    means_p = means_raw[idx_keep]
    quats_p = quats_raw[idx_keep]
    scales_p = scales_raw[idx_keep]
    opac_p = opac_raw[idx_keep]
    sh0_p = sh0_raw[idx_keep]
    shN_p = shN_raw[idx_keep] if shN_raw is not None else None

    # Held-out evaluation (PSNR, SSIM, optional LPIPS, sky alpha leakage)
    lpips_fn = None
    try:
        import lpips as lpips_pkg  # type: ignore[import-not-found]

        lpips_fn = lpips_pkg.LPIPS(net="alex").to(device).eval()
    except Exception:
        lpips_fn = None

    psnrs, cc_psnrs, ssims, lpips_vals, sky_alphas = [], [], [], [], []
    with torch.no_grad():
        m_t = torch.from_numpy(means_p).to(device)
        q_t = torch.from_numpy(quats_p).to(device)
        s_t = torch.exp(torch.from_numpy(scales_p).to(device))
        o_t = torch.sigmoid(torch.from_numpy(opac_p).to(device))
        c_t = (
            torch.cat([torch.from_numpy(sh0_p[:, None, :]).to(device), torch.from_numpy(shN_p).to(device)], dim=1)
            if shN_p is not None
            else torch.from_numpy(sh0_p[:, None, :]).to(device)
        )
        for v in heldout_views:
            eval_rk = build_gsplat_raster_kwargs(
                v,
                cfg,
                means=m_t,
                quats=q_t,
                scales=s_t,
                opacities=o_t,
                colors=c_t,
                viewmat=v["w2c"],
                sh_degree=cfg.sh_degree,
                device=device,
                torch_mod=torch,
                is_eval=True,
            )
            r_out, a_out, _ = rasterization(**eval_rk)
            pred_np = r_out[0, ..., :3].clamp(0.0, 1.0).cpu().numpy()
            gt_np = v["rgb_u8"].astype(np.float32) / 255.0
            m_res = compute_masked_psnr_ssim(pred_np, gt_np, v["recon_01"])
            psnrs.append(m_res["psnr_db"])
            if cfg.use_bilagrid:
                cc_psnrs.append(compute_color_corrected_psnr(pred_np, gt_np, v["recon_01"]))
            ssims.append(m_res["ssim"])
            if v["sky_01"].sum() >= 1:
                sky_alphas.append(float((a_out[0, ..., 0].cpu().numpy() * v["sky_01"]).sum() / v["sky_01"].sum()))
            if lpips_fn is not None:
                p_b = (r_out[0, ..., :3].clamp(0.0, 1.0).permute(2, 0, 1).unsqueeze(0) * 2.0 - 1.0)
                g_b = (torch.from_numpy(gt_np).to(device).permute(2, 0, 1).unsqueeze(0) * 2.0 - 1.0)
                lpips_vals.append(float(lpips_fn(p_b, g_b).item()))

    mean_psnr = float(np.mean(psnrs)) if psnrs else None
    mean_cc_psnr = float(np.mean(cc_psnrs)) if cc_psnrs else None
    mean_ssim = float(np.mean(ssims)) if ssims else None

    # Export PLY + SPZ/SOG and actually decode + re-score SPZ when eval_post_decode=True (B6)
    ply_path = save_3dgs_ply_sh(exp_dir / "model.ply", means_p, quats_p, scales_p, opac_p, sh0_p, shN_p)
    exp_files = _export_formats_and_score_post_decode(
        cfg,
        exp_dir,
        ply_path,
        spz_cli=spz_cli,
        heldout_views=heldout_views,
        rasterization_fn=rasterization,
        device=device,
        torch_mod=torch,
        pre_psnr_db=mean_psnr,
        pre_ssim=mean_ssim,
    )

    # Canonical unified 3D metric geometry evaluation in `enu_yup_rhs` (B5)
    alpha_lin = 1.0 / (1.0 + np.exp(-np.clip(opac_p, -30.0, 30.0)))
    lidar_eval = (
        evaluate_cloud_against_lidar(
            means_p,
            lidar_data["xyz"],
            lidar_data["classification"],
            lod2_facade_enu=lod2_walls_enu,
            camera_centers_enu=cams_np,
            splat_alpha=alpha_lin,
        )
        if lidar_data is not None
        else {}
    )

    first_u_info = undist_by_cam[images[0]["camera_id"]]
    primary_fmt = "spz" if exp_files["spz_path"] else "ply"
    primary_file = "model.spz" if primary_fmt == "spz" else "model.ply"
    scorecard = build_metrics_scorecard(
        exp_id=cfg.exp_id,
        title=cfg.title,
        exp_preset=cfg.exp_preset,
        splat_url=f"/experiments/{cfg.exp_id}/{primary_file}",
        fmt=primary_fmt,
        gaussians=len(means_p),
        spz_bytes=exp_files["spz_bytes"],
        ply_bytes=exp_files["ply_bytes"],
        train_sec=train_sec,
        heldout_psnr_db=mean_psnr,
        heldout_cc_psnr_db=mean_cc_psnr,
        heldout_ssim=mean_ssim,
        heldout_lpips=float(np.mean(lpips_vals)) if lpips_vals else None,
        heldout_sky_alpha=float(np.mean(sky_alphas)) if sky_alphas else None,
        lidar_ground_rmse_m=lidar_eval.get("lidar_ground_rmse_m"),
        lidar_ground_p90_m=lidar_eval.get("lidar_ground_p90_m"),
        lidar_ground_fitness=lidar_eval.get("lidar_ground_fitness"),
        lidar_building_rmse_m=lidar_eval.get("lidar_building_rmse_m"),
        lidar_building_p90_m=lidar_eval.get("lidar_building_p90_m"),
        lidar_building_fitness=lidar_eval.get("lidar_building_fitness"),
        lod2_facade_rmse_m=lidar_eval.get("lod2_facade_rmse_m"),
        lod2_facade_p90_m=lidar_eval.get("lod2_facade_p90_m"),
        lod2_facade_fitness=lidar_eval.get("lod2_facade_fitness"),
        estimated_scale_ratio=lidar_eval.get("estimated_scale_ratio"),
        lidar_init_used=bool(init_stats.get("lidar_points_added", 0) > 0),
        up_axis=cfg.up_axis,
        post_decode=exp_files if cfg.eval_post_decode else None,
        config={
            **cfg.to_dict(),
            "trainer": "gsplat_cuda",
            "actual_camera_model": first_u_info.get("actual_camera_model"),
            "colmap_source_model": first_u_info.get("colmap_source_model"),
            "undistortion_mode": first_u_info.get("undistortion_mode"),
            "gt_domain": "raw_distorted" if not first_u_info.get("undistortion_applied") else "undistorted_pinhole",
            "spz_encoder": exp_files.get("spz_encoder"),
            "effective_spz_version": exp_files.get("effective_spz_version"),
            "spz_antialiased_flag": exp_files.get("spz_antialiased_flag"),
            "lidar_used_for_init": bool(init_stats.get("lidar_points_added", 0) > 0),
            "lidar_used_for_depth": bool(cfg.lidar_depth_weight > 0.0),
            "sky_alpha_method": "cuda_rendered_alpha",
            "split_source": split_res["source"],
            "eval_frame_count": len(heldout_views),
            "occluder_triangles": int(len(occluder_tris_enu)) if occluder_tris_enu is not None else 0,
            "init_stats": init_stats,
            "prune_stats": prune_stats,
            "bilagrid_backend": bilagrid_backend,
            "lidar_eval": lidar_eval,
        },
    )
    write_metrics_json(exp_dir, scorecard)
    return scorecard


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="50m x 50m Vilnius Walk-In 3DGS Experiment Runner (Exp 0 -> Exp 6 + champion_50m)")
    p.add_argument("--exp", default="exp0", choices=list(ALL_PRESETS), help="Experiment preset (exp0..exp6 or champion_50m)")
    p.add_argument("--exp-id", default=None, help="Output experiment folder ID (default: <exp>_50m or champion_50m)")
    p.add_argument("--title", default=None, help="Human-readable experiment title for viewer HUD")
    p.add_argument("--data-dir", type=Path, default=Path("data/square_50m"), help="Pre-built 50m square dataset dir")
    p.add_argument("--out-dir", type=Path, default=Path("data/experiments"), help="Experiments output root directory")
    p.add_argument("--steps", type=int, default=None, help="Training iterations (default 10000; use 20000 for HQ LPIPS)")
    p.add_argument("--sh-degree", type=int, default=None, choices=[0, 1, 2, 3])
    p.add_argument("--ssim-weight", type=float, default=None)
    p.add_argument("--sky-alpha-weight", type=float, default=None)
    p.add_argument("--sky-mask-mode", default=None, choices=["none", "v16_sfm_veto", "segformer"])
    p.add_argument("--rasterize-mode", default=None, choices=["classic", "antialiased"])
    p.add_argument("--strategy", default=None, choices=["default", "mcmc"])
    p.add_argument("--opacity-reg", type=float, default=None)
    p.add_argument("--scale-reg", type=float, default=None)
    p.add_argument("--bilagrid", dest="use_bilagrid", action="store_true", default=None)
    p.add_argument("--no-bilagrid", dest="use_bilagrid", action="store_false")
    p.add_argument("--bilagrid-tv-weight", type=float, default=None)
    p.add_argument("--bilagrid-identity-weight", type=float, default=None)
    p.add_argument("--init-source", default=None, choices=["sfm", "sfm_plus_lidar"])
    p.add_argument("--lidar-depth-weight", type=float, default=None)
    p.add_argument("--lambda-flat", type=float, default=None)
    p.add_argument("--camera-model", default=None, choices=["SIMPLE_PINHOLE", "PINHOLE", "SIMPLE_RADIAL", "OPENCV"])
    p.add_argument("--use-3dgut", dest="use_3dgut", action="store_true", default=None)
    p.add_argument("--no-3dgut", dest="use_3dgut", action="store_false")
    p.add_argument("--pose-opt", dest="pose_opt", action="store_true", default=None)
    p.add_argument("--no-pose-opt", dest="pose_opt", action="store_false")
    p.add_argument("--eval-post-decode", dest="eval_post_decode", action="store_true", default=None)
    p.add_argument("--no-eval-post-decode", dest="eval_post_decode", action="store_false")
    p.add_argument("--spz-cli", type=Path, default=None, help="Optional path to Niantic ply_to_spz binary")
    p.add_argument("--dry-run", action="store_true", help="Print resolved config JSON and exit without GPU training")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    overrides = {
        "steps": args.steps,
        "sh_degree": args.sh_degree,
        "ssim_weight": args.ssim_weight,
        "sky_alpha_weight": args.sky_alpha_weight,
        "sky_mask_mode": args.sky_mask_mode,
        "rasterize_mode": args.rasterize_mode,
        "strategy": args.strategy,
        "opacity_reg": args.opacity_reg,
        "scale_reg": args.scale_reg,
        "use_bilagrid": args.use_bilagrid,
        "bilagrid_tv_weight": args.bilagrid_tv_weight,
        "bilagrid_identity_weight": args.bilagrid_identity_weight,
        "init_source": args.init_source,
        "lidar_depth_weight": args.lidar_depth_weight,
        "lambda_flat": args.lambda_flat,
        "camera_model": args.camera_model,
        "use_3dgut": args.use_3dgut,
        "pose_opt": args.pose_opt,
        "eval_post_decode": args.eval_post_decode,
    }
    cfg = resolve_experiment_config(args.exp, exp_id=args.exp_id, title=args.title, overrides=overrides)
    if args.dry_run:
        print(json.dumps(cfg.to_dict(), indent=2))
        return 0

    scorecard = train_gsplat_experiment(cfg, args.data_dir, args.out_dir, spz_cli=args.spz_cli)
    print(json.dumps(scorecard, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
