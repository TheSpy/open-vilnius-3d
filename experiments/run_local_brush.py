#!/usr/bin/env python3
"""Local Apple Silicon (M2 Pro Metal/WebGPU) 50m Experiment Runner via `brush_app`.

Wraps the prebuilt macOS ARM64 `ArthurBrussee/brush` v0.3.0 binary (cached under
`~/.cache/open-vilnius-3d/brush` — NEVER committed to git) to execute real 50m Vilniaus g. walk-in
3DGS experiments directly in the metric `enu_yup_rhs` coordinate frame:
  - `local_exp0_sfm_sh0`: SfM-only init, SH0, L1 baseline (no SSIM, no sky alpha mask)
  - `local_exp1_lidar_ssim_sh3`: Ortho-RGB LiDAR U SfM init + OPENCV undistortion + v1.6 SfM-vetoed
    sky alpha suppression + SSIM (0.2) + SH3 (Brush 0.3.0 CLI has no `--splat-mode mip`)

After training, evaluates real held-out masked PSNR/SSIM, held-out sky alpha leakage,
and unified 3D metric LiDAR + LoD2 geometry metrics (`lab.align_eval.evaluate_lidar_geometry`)
directly in `enu_yup_rhs`, exports `model.ply` + `model.spz` (with honest `antialiased` flag matching
whether Brush actually enabled mip mode), renders `preview.png`, and writes standardized
`data/experiments/<exp_id>/metrics.json`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

from experiments.train_50m import (
    COORD_FRAME,
    SH_C0,
    build_metrics_scorecard,
    evaluate_cloud_against_lidar,
    load_colmap_sparse,
    load_lidar_ply,
    load_train_eval_split,
    merge_sfm_and_lidar_init,
    read_ply_vertices,
    write_colmap_points3d_txt,
    write_metrics_json,
)
from experiments.v16_primitives import (
    compute_masked_psnr_ssim,
    compute_opencv_undistort_maps,
    compute_simple_radial_undistort_maps,
    estimate_sky_mask,
    undistort_frame_and_masks,
    veto_sky_mask_with_sfm_points,
)

BRUSH_RELEASE_TAG = "v0.3.0"
BRUSH_DARWIN_ARM64_URL = (
    f"https://github.com/ArthurBrussee/brush/releases/download/{BRUSH_RELEASE_TAG}/"
    "brush-app-aarch64-apple-darwin.tar.xz"
)
BRUSH_DARWIN_ARM64_SHA256 = "65b2631398c839be3c1d4d7160fe2326389dec87830aac0710985e6690a1048c"
DEFAULT_BRUSH_CACHE_DIR = Path.home() / ".cache" / "open-vilnius-3d" / "brush"

LOCAL_BRUSH_PRESETS: dict[str, dict[str, Any]] = {
    "local_exp0_sfm_sh0": {
        "exp_id": "local_exp0_sfm_sh0",
        "title": "Local M2 Pro Exp 0: SfM-Init + SH0 Baseline (Brush Metal)",
        "exp_preset": "local_exp0_sfm_sh0",
        "init_source": "sfm",
        "sh_degree": 0,
        "ssim_weight": 0.0,
        "sky_alpha_mask": False,
        "match_alpha_weight": 0.0,
        "undistort": False,
        "mip_splatting": False,
        "steps": 7000,
        "growth_stop_iter": 5000,
        "max_splats": 350_000,
        "max_resolution": 1280,
        "eval_split_every": 8,
        "opac_loss_weight": 1e-9,
        "scale_loss_weight": 1e-8,
        "seed": 42,
    },
    "local_exp1_lidar_ssim_sh3": {
        "exp_id": "local_exp1_lidar_ssim_sh3",
        "title": "Local M2 Pro Exp 1: Ortho-RGB LiDAR+SfM + Undistort + SSIM + Sky Alpha + SH3 (Brush Metal, no Mip)",
        "exp_preset": "local_exp1_lidar_ssim_sh3",
        "init_source": "sfm_plus_lidar",
        "lidar_max_init_points": 60_000,
        "lidar_voxel_m": 0.15,
        "sh_degree": 3,
        "ssim_weight": 0.2,
        "sky_alpha_mask": True,
        "match_alpha_weight": 0.05,
        "undistort": True,
        "mip_splatting": False,
        "steps": 7000,
        "growth_stop_iter": 5500,
        "max_splats": 450_000,
        "max_resolution": 1280,
        "eval_split_every": 8,
        "opac_loss_weight": 1e-9,
        "scale_loss_weight": 1e-8,
        "seed": 42,
    },
}


def resolve_local_brush_preset(preset: str, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    key = str(preset or "").strip()
    if key not in LOCAL_BRUSH_PRESETS:
        raise ValueError(f"Unsupported local brush preset {preset!r}; expected one of {tuple(LOCAL_BRUSH_PRESETS)}.")
    cfg = dict(LOCAL_BRUSH_PRESETS[key])
    if overrides:
        for k, v in overrides.items():
            if v is not None:
                cfg[k] = v
    if int(cfg["steps"]) < 100:
        raise ValueError(f"steps must be >= 100, got {cfg['steps']}")
    if int(cfg["sh_degree"]) not in (0, 1, 2, 3):
        raise ValueError(f"sh_degree must be in 0..3, got {cfg['sh_degree']}")
    if int(cfg["growth_stop_iter"]) >= int(cfg["steps"]):
        cfg["growth_stop_iter"] = max(50, int(int(cfg["steps"]) * 0.75))
    return cfg


def ensure_brush_binary(cache_dir: Path = DEFAULT_BRUSH_CACHE_DIR) -> Path:
    """Locate or download + SHA-256 verify the prebuilt macOS ARM64 `brush_app` binary."""
    env_bin = os.environ.get("BRUSH_BIN", "").strip()
    if env_bin and Path(env_bin).is_file() and os.access(env_bin, os.X_OK):
        return Path(env_bin)

    cdir = Path(cache_dir)
    for name in ("brush_app", "brush"):
        cand = cdir / name
        if cand.is_file() and os.access(cand, os.X_OK):
            sha_file = cdir / f"{name}.sha256"
            if sha_file.is_file():
                expected_bin_sha = sha_file.read_text(encoding="utf-8").strip().split()[0]
                actual_bin_sha = hashlib.sha256(cand.read_bytes()).hexdigest()
                if actual_bin_sha != expected_bin_sha:
                    raise RuntimeError(
                        f"Cached {cand} failed SHA-256 verification (got {actual_bin_sha}, expected {expected_bin_sha})."
                    )
            return cand

    for name in ("brush_app", "brush"):
        which_p = shutil.which(name)
        if which_p:
            return Path(which_p)

    if sys.platform != "darwin" or platform.machine().lower() not in ("arm64", "aarch64"):
        raise RuntimeError(
            f"Automatic brush download supports macOS ARM64 only (got {sys.platform}/{platform.machine()}); "
            "set BRUSH_BIN=/path/to/brush_app."
        )

    cdir.mkdir(parents=True, exist_ok=True)
    archive = cdir / "brush-app-aarch64-apple-darwin.tar.xz"
    print(f"[brush] Downloading {BRUSH_DARWIN_ARM64_URL} -> {archive}", flush=True)
    urllib.request.urlretrieve(BRUSH_DARWIN_ARM64_URL, archive)
    got_sha = hashlib.sha256(archive.read_bytes()).hexdigest()
    if got_sha != BRUSH_DARWIN_ARM64_SHA256:
        archive.unlink(missing_ok=True)
        raise RuntimeError(f"SHA-256 mismatch for brush archive: got {got_sha}, expected {BRUSH_DARWIN_ARM64_SHA256}")

    with tarfile.open(archive, mode="r:xz") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            base = Path(member.name).name
            if base in ("brush_app", "brush"):
                target = cdir / base
                src = tf.extractfile(member)
                assert src is not None
                bin_bytes = src.read()
                target.write_bytes(bin_bytes)
                target.chmod(0o755)
                (cdir / f"{base}.sha256").write_text(hashlib.sha256(bin_bytes).hexdigest() + "\n", encoding="utf-8")
    for name in ("brush_app", "brush"):
        cand = cdir / name
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand
    raise RuntimeError(f"Extracted brush archive in {cdir} but found no brush_app executable.")


def detect_brush_capabilities(brush_bin: Path) -> dict[str, Any]:
    """Inspect `brush_app --help` and `--version` so CLI flags match the installed release."""
    help_proc = subprocess.run([str(brush_bin), "--help"], capture_output=True, text=True, check=False)
    ver_proc = subprocess.run([str(brush_bin), "--version"], capture_output=True, text=True, check=False)
    help_txt = (help_proc.stdout or "") + "\n" + (help_proc.stderr or "")
    version_str = ((ver_proc.stdout or "") + " " + (ver_proc.stderr or "")).strip()
    return {
        "version": version_str or BRUSH_RELEASE_TAG,
        "has_splat_mode": "--splat-mode" in help_txt,
        "has_render_mode": "--render-mode" in help_txt,
        "has_ssim_weight": "--ssim-weight" in help_txt,
        "has_match_alpha_weight": "--match-alpha-weight" in help_txt,
        "has_eval_save_to_disk": "--eval-save-to-disk" in help_txt,
    }


def _write_colmap_cameras_txt(path: Path, cameras: dict[int, dict[str, Any]]) -> None:
    lines = ["# Camera list with one line of data per camera:", "#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]"]
    for cid in sorted(cameras):
        c = cameras[cid]
        params_str = " ".join(f"{float(v):.8f}" for v in c["params"])
        lines.append(f"{cid} {c['model']} {int(c['width'])} {int(c['height'])} {params_str}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_colmap_images_txt(path: Path, images: list[dict[str, Any]], name_map: dict[str, str] | None = None) -> None:
    lines = [
        "# Image list with two lines of data per image:",
        "#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME",
        "#   POINTS2D[] as (X, Y, POINT3D_ID)",
    ]
    for im in images:
        q = im["qvec_wxyz"]
        t = im["tvec"]
        out_name = name_map.get(im["name"], im["name"]) if name_map else im["name"]
        lines.append(
            f"{int(im['image_id'])} {q[0]:.8f} {q[1]:.8f} {q[2]:.8f} {q[3]:.8f} "
            f"{t[0]:.8f} {t[1]:.8f} {t[2]:.8f} {int(im['camera_id'])} {out_name}"
        )
        lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _read_rgb_image(path: Path) -> np.ndarray:
    try:
        from PIL import Image  # type: ignore[import-not-found]

        return np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)
    except ImportError:
        import cv2  # type: ignore[import-not-found]

        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"Unable to read image: {path}")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _write_rgba_png(path: Path, rgb_u8: np.ndarray, alpha_u8: np.ndarray) -> None:
    rgba = np.dstack([rgb_u8, alpha_u8])
    try:
        from PIL import Image  # type: ignore[import-not-found]

        Image.fromarray(rgba, mode="RGBA").save(path, compress_level=1)
    except ImportError:
        import cv2  # type: ignore[import-not-found]

        bgra = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA)
        cv2.imwrite(str(path), bgra, [cv2.IMWRITE_PNG_COMPRESSION, 1])


def stage_brush_dataset(
    data_dir: Path,
    stage_dir: Path,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Create a Brush-ready COLMAP staging dir (handling LiDAR U SfM init, undistortion & sky alpha)."""
    dpath = Path(data_dir)
    sdir = Path(stage_dir)
    if sdir.exists():
        shutil.rmtree(sdir)
    sparse_out = sdir / "sparse" / "0"
    images_out = sdir / "images"
    sparse_out.mkdir(parents=True, exist_ok=True)
    images_out.mkdir(parents=True, exist_ok=True)

    sparse = load_colmap_sparse(dpath / "sparse")
    cameras = {cid: dict(cam) for cid, cam in sparse["cameras"].items()}
    images = sparse["images"]

    # Point cloud init: SfM-only vs SfM U Ortho-RGB LiDAR (fail loudly if LiDAR preset lacks lidar_50m.ply - B6)
    lidar_ply = dpath / "lidar_50m.ply"
    if cfg.get("init_source") == "sfm_plus_lidar":
        if not lidar_ply.is_file():
            raise FileNotFoundError(
                f"Preset {cfg.get('exp_id')} requires {lidar_ply} (init_source='sfm_plus_lidar'), but file is missing."
            )
        lidar = load_lidar_ply(lidar_ply)
        pts_xyz, pts_rgb, init_stats = merge_sfm_and_lidar_init(
            sparse["points_xyz"],
            sparse["points_rgb"],
            lidar["xyz"],
            lidar["rgb"],
            lidar["classification"],
            max_lidar_points=int(cfg.get("lidar_max_init_points", 60_000)),
            voxel_size_m=float(cfg.get("lidar_voxel_m", 0.15)),
            seed=int(cfg.get("seed", 42)),
        )
    else:
        pts_xyz = sparse["points_xyz"]
        pts_rgb = sparse["points_rgb"]
        init_stats = {
            "sfm_points": int(len(pts_xyz)),
            "lidar_points_added": 0,
            "total_init_points": int(len(pts_xyz)),
        }

    # Write COLMAP text files (note: Brush's PathKey lowercases filenames, so points3D.txt matches cleanly)
    write_colmap_points3d_txt(sparse_out / "points3D.txt", pts_xyz, pts_rgb)

    use_undist = bool(cfg.get("undistort", False))
    use_sky_alpha = bool(cfg.get("sky_alpha_mask", False))
    src_images_dir = dpath / "images"
    src_masks_dir = dpath / "masks"

    name_map: dict[str, str] = {}
    sky_fracs: list[float] = []
    undist_applied_any = False

    if not use_undist and not use_sky_alpha:
        _write_colmap_cameras_txt(sparse_out / "cameras.txt", cameras)
        _write_colmap_images_txt(sparse_out / "images.txt", images)
        for im in images:
            src_im = src_images_dir / im["name"]
            dst_im = images_out / im["name"]
            dst_im.parent.mkdir(parents=True, exist_ok=True)
            os.symlink(src_im.resolve(), dst_im)
        if src_masks_dir.is_dir():
            os.symlink(src_masks_dir.resolve(), sdir / "masks")
    else:
        try:
            import cv2 as cv2_mod  # type: ignore[import-not-found]
        except ImportError:
            cv2_mod = None

        undist_by_cam: dict[int, dict[str, Any]] = {}
        out_cameras: dict[int, dict[str, Any]] = {}
        for cid, cam in cameras.items():
            if use_undist and cam["model"] == "OPENCV":
                u_info = compute_opencv_undistort_maps(cam["width"], cam["height"], cam["params"])
                out_cameras[cid] = {
                    **cam,
                    "model": u_info["pinhole_model"],
                    "params": list(u_info["pinhole_params"]),
                }
            elif use_undist and cam["model"] in ("SIMPLE_RADIAL", "SIMPLE_PINHOLE", "PINHOLE"):
                u_info = compute_simple_radial_undistort_maps(cam["width"], cam["height"], cam["model"], cam["params"])
                out_cameras[cid] = {
                    **cam,
                    "model": u_info["pinhole_model"],
                    "params": list(u_info["pinhole_params"]),
                }
            else:
                u_info = {
                    "valid_u8": np.full((cam["height"], cam["width"]), 255, dtype=np.uint8),
                    "undistortion_applied": False,
                }
                out_cameras[cid] = dict(cam)
            undist_by_cam[cid] = u_info
            undist_applied_any = undist_applied_any or bool(u_info.get("undistortion_applied", False))

        _write_colmap_cameras_txt(sparse_out / "cameras.txt", out_cameras)
        for im in images:
            src_im = src_images_dir / im["name"]
            rgb_raw = _read_rgb_image(src_im)
            h, w = rgb_raw.shape[:2]
            mask_p = src_masks_dir / f"{im['name']}.png"
            if mask_p.exists():
                dyn_raw = _read_rgb_image(mask_p)[:, :, 0]
            else:
                dyn_raw = np.full((h, w), 255, dtype=np.uint8)

            if use_sky_alpha:
                sky_raw, _ = estimate_sky_mask(rgb_raw, dyn_keep_u8=dyn_raw)
                sky_raw, _ = veto_sky_mask_with_sfm_points(sky_raw, im["obs_xy"])
            else:
                sky_raw = np.zeros((h, w), dtype=np.uint8)

            u_frame = undistort_frame_and_masks(
                rgb_raw, dyn_raw, sky_raw, undist_by_cam[im["camera_id"]], sky_enabled=use_sky_alpha, cv2_mod=cv2_mod
            )
            sky_fracs.append(float((u_frame["sky_u8"] > 127).mean()))
            # Write RGBA PNG so Brush's `--match-alpha-weight` drives sky alpha -> 0 natively
            stem_png = str(Path(im["name"]).with_suffix(".png"))
            name_map[im["name"]] = stem_png
            alpha_u8 = u_frame["recon_u8"] if use_sky_alpha else u_frame["valid_undist_u8"]
            dst_im = images_out / stem_png
            dst_im.parent.mkdir(parents=True, exist_ok=True)
            _write_rgba_png(dst_im, u_frame["rgb_u8"], alpha_u8)

        _write_colmap_images_txt(sparse_out / "images.txt", images, name_map=name_map)

    return {
        "stage_dir": str(sdir),
        "num_images": len(images),
        "init_stats": init_stats,
        "undistortion_applied": undist_applied_any,
        "avg_sky_frac": round(float(np.mean(sky_fracs)), 4) if sky_fracs else 0.0,
        "name_map": name_map,
    }


def build_brush_cli_args(
    brush_bin: Path,
    stage_dir: Path,
    export_dir: Path,
    cfg: dict[str, Any],
    capabilities: dict[str, Any],
) -> list[str]:
    """Construct verified CLI command line for `brush_app`."""
    steps = int(cfg["steps"])
    cmd = [
        str(brush_bin),
        str(stage_dir),
        "--total-steps",
        str(steps),
        "--sh-degree",
        str(int(cfg["sh_degree"])),
        "--max-splats",
        str(int(cfg["max_splats"])),
        "--max-resolution",
        str(int(cfg["max_resolution"])),
        "--growth-stop-iter",
        str(int(cfg["growth_stop_iter"])),
        "--eval-split-every",
        str(int(cfg.get("eval_split_every", 8))),
        "--eval-every",
        str(steps),
        "--export-every",
        str(steps),
        "--export-path",
        str(export_dir),
        "--export-name",
        "model.ply",
        "--opac-loss-weight",
        str(float(cfg.get("opac_loss_weight", 1e-9))),
        "--scale-loss-weight",
        str(float(cfg.get("scale_loss_weight", 1e-8))),
        "--seed",
        str(int(cfg.get("seed", 42))),
    ]
    if capabilities.get("has_ssim_weight", True):
        cmd.extend(["--ssim-weight", str(float(cfg.get("ssim_weight", 0.2)))])
    if capabilities.get("has_match_alpha_weight", True) and cfg.get("sky_alpha_mask"):
        cmd.extend(["--match-alpha-weight", str(float(cfg.get("match_alpha_weight", 0.05)))])
    if capabilities.get("has_eval_save_to_disk", True):
        cmd.append("--eval-save-to-disk")
    if cfg.get("mip_splatting") and capabilities.get("has_splat_mode", False):
        cmd.extend(["--splat-mode", "mip"])
    return cmd


def parse_brush_eval_logs(log_text: str) -> dict[str, float | None]:
    """Extract the last reported held-out PSNR (dB) and SSIM from Brush stdout/stderr."""
    psnr_matches = re.findall(r"(?i)psnr[^0-9\-]*([0-9]+(?:\.[0-9]+)?)", log_text)
    ssim_matches = re.findall(r"(?i)ssim[^0-9\-]*([0-9]+(?:\.[0-9]+)?)", log_text)
    psnr = float(psnr_matches[-1]) if psnr_matches else None
    ssim = float(ssim_matches[-1]) if ssim_matches else None
    if ssim is not None and ssim > 1.0:
        ssim = None
    return {"psnr_db": psnr, "ssim": ssim}


def _evaluate_saved_eval_renders(
    export_dir: Path,
    data_dir: Path,
    sparse: dict[str, Any],
    *,
    expected_eval_frames: list[str] | None = None,
    stage_dir: Path | None = None,
    name_map: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Score Brush's `--eval-save-to-disk` rendered eval PNGs against the EXACT pinned held-out population (B1).

    Requires a strict 1-to-1 match between fresh rendered images and `expected_eval_frames`: raises `RuntimeError`
    if renders are missing, duplicated, or belong to non-eval frames instead of silently averaging partial/stale views.
    """
    eval_dirs = sorted(export_dir.glob("eval_*"), key=lambda p: p.stat().st_mtime)
    if not eval_dirs:
        if expected_eval_frames:
            raise RuntimeError(f"Expected {len(expected_eval_frames)} fresh eval renders in {export_dir}/eval_*, found none.")
        return {"psnr_db": None, "ssim": None, "num_eval_views": 0, "matched_eval_frames": []}
    latest_eval = eval_dirs[-1]
    rendered_files = sorted(list(latest_eval.glob("*.png")) + list(latest_eval.glob("*.jpg")))
    if not rendered_files:
        if expected_eval_frames:
            raise RuntimeError(f"Latest eval dir {latest_eval} contains 0 images (expected {len(expected_eval_frames)}).")
        return {"psnr_db": None, "ssim": None, "num_eval_views": 0, "matched_eval_frames": []}

    img_by_name = {im["name"]: im for im in sparse["images"]}
    eval_names = list(expected_eval_frames) if expected_eval_frames is not None else [im["name"] for im in sparse["images"]]
    eval_set = set(eval_names)

    gt_by_stem: dict[str, tuple[str, Path, dict[str, Any]]] = {}
    images_dir = Path(data_dir) / "images"
    staged_images_dir = (Path(stage_dir) / "images") if stage_dir is not None else None
    for orig_name in eval_names:
        im = img_by_name.get(orig_name)
        if im is None:
            raise RuntimeError(f"Expected eval frame {orig_name!r} is missing from registered sparse images.")
        staged_name = name_map.get(orig_name, orig_name) if name_map else orig_name
        p_staged = (staged_images_dir / staged_name) if staged_images_dir is not None else None
        p = p_staged if (p_staged is not None and p_staged.exists()) else (images_dir / orig_name)
        if not p.exists():
            raise FileNotFoundError(f"Ground-truth eval image missing on disk: {p}")
        gt_by_stem[Path(staged_name).stem] = (orig_name, p, im)
        gt_by_stem[Path(orig_name).stem] = (orig_name, p, im)

    # Sort keys longest-first for deterministic unambiguous stem matching (`<stem>` or `<prefix>_<stem>`)
    sorted_keys = sorted(gt_by_stem.keys(), key=len, reverse=True)
    matched_frames: dict[str, Path] = {}
    psnrs: list[float] = []
    ssims: list[float] = []
    for r_path in rendered_files:
        stem = r_path.stem
        matched = gt_by_stem.get(stem)
        if matched is None:
            for k in sorted_keys:
                if stem.endswith(f"_{k}") or stem.endswith(f"-{k}"):
                    matched = gt_by_stem[k]
                    break
        if matched is None:
            raise RuntimeError(
                f"Unexpected render {r_path.name!r} in {latest_eval.name} does not match any pinned eval frame."
            )
        orig_name, gt_path, im_meta = matched
        if orig_name in matched_frames:
            raise RuntimeError(
                f"Duplicate eval render for pinned frame {orig_name!r}: {matched_frames[orig_name].name!r} and {r_path.name!r}."
            )
        matched_frames[orig_name] = r_path
        pred_u8 = _read_rgb_image(r_path)
        gt_alpha_u8: np.ndarray | None = None
        if stage_dir is not None and gt_path.suffix.lower() == ".png":
            try:
                from PIL import Image  # type: ignore[import-not-found]

                im_pil = Image.open(gt_path)
                if im_pil.mode == "RGBA":
                    arr_rgba = np.asarray(im_pil, dtype=np.uint8)
                    gt_u8 = arr_rgba[:, :, :3]
                    gt_alpha_u8 = arr_rgba[:, :, 3]
                else:
                    gt_u8 = np.asarray(im_pil.convert("RGB"), dtype=np.uint8)
            except Exception:
                gt_u8 = _read_rgb_image(gt_path)
        else:
            gt_u8 = _read_rgb_image(gt_path)

        if pred_u8.shape[:2] != gt_u8.shape[:2]:
            try:
                from PIL import Image  # type: ignore[import-not-found]

                gt_u8 = np.asarray(
                    Image.fromarray(gt_u8).resize((pred_u8.shape[1], pred_u8.shape[0]), Image.BILINEAR),
                    dtype=np.uint8,
                )
                if gt_alpha_u8 is not None:
                    gt_alpha_u8 = np.asarray(
                        Image.fromarray(gt_alpha_u8).resize((pred_u8.shape[1], pred_u8.shape[0]), Image.NEAREST),
                        dtype=np.uint8,
                    )
            except ImportError:
                import cv2  # type: ignore[import-not-found]

                gt_u8 = cv2.resize(gt_u8, (pred_u8.shape[1], pred_u8.shape[0]), interpolation=cv2.INTER_LINEAR)
                if gt_alpha_u8 is not None:
                    gt_alpha_u8 = cv2.resize(
                        gt_alpha_u8, (pred_u8.shape[1], pred_u8.shape[0]), interpolation=cv2.INTER_NEAREST
                    )

        if gt_alpha_u8 is not None:
            recon_mask = (gt_alpha_u8 > 127).astype(np.float64)
        else:
            # Compute v1.6 SfM-vetoed sky mask at rendered resolution so Exp 0 & Exp 1 share exact eval domain
            sky_u8, _ = estimate_sky_mask(gt_u8)
            if len(im_meta["obs_xy"]) > 0:
                cam = sparse["cameras"][im_meta["camera_id"]]
                sx = pred_u8.shape[1] / float(cam["width"])
                sy = pred_u8.shape[0] / float(cam["height"])
                obs_scaled = im_meta["obs_xy"] * np.array([[sx, sy]], dtype=np.float64)
                sky_u8, _ = veto_sky_mask_with_sfm_points(sky_u8, obs_scaled)
            recon_mask = (sky_u8 <= 127).astype(np.float64)
        res = compute_masked_psnr_ssim(
            pred_u8.astype(np.float64) / 255.0,
            gt_u8.astype(np.float64) / 255.0,
            recon_mask,
        )
        psnrs.append(res["psnr_db"])
        ssims.append(res["ssim"])

    missing = sorted(eval_set - set(matched_frames.keys()))
    if missing:
        raise RuntimeError(
            f"Incomplete Brush eval renders in {latest_eval.name}: missing {len(missing)} of {len(eval_set)} "
            f"pinned eval frames (e.g. {missing[:5]})."
        )

    return {
        "psnr_db": round(float(np.mean(psnrs)), 4) if psnrs else None,
        "ssim": round(float(np.mean(ssims)), 6) if ssims else None,
        "num_eval_views": len(psnrs),
        "matched_eval_frames": sorted(matched_frames.keys()),
    }


def _estimate_heldout_sky_alpha_from_ply(
    verts: dict[str, np.ndarray],
    sparse: dict[str, Any],
    data_dir: Path,
    eval_split_every: int = 8,
    eval_indices: list[int] | None = None,
) -> float | None:
    """Fast vectorized sky-region opacity leakage check across held-out views by projecting splat footprints."""
    xyz = np.stack([verts["x"], verts["y"], verts["z"]], axis=-1).astype(np.float64)
    alp = 1.0 / (1.0 + np.exp(-np.clip(verts["opacity"].astype(np.float64), -30.0, 30.0)))
    vis_alp = alp >= 0.05
    xyz = xyz[vis_alp]
    alp = alp[vis_alp]
    if len(xyz) == 0:
        return 0.0

    images = sparse["images"]
    cameras = sparse["cameras"]
    if eval_indices is not None:
        eval_imgs = [images[i] for i in eval_indices if 0 <= i < len(images)]
    else:
        eval_imgs = [im for i, im in enumerate(images) if i % max(2, int(eval_split_every)) == 0]
    if not eval_imgs:
        return None

    images_dir = Path(data_dir) / "images"
    sky_alphas: list[float] = []
    for im in eval_imgs[:6]:
        im_path = images_dir / im["name"]
        if not im_path.exists():
            continue
        rgb = _read_rgb_image(im_path)
        h, w = rgb.shape[:2]
        sky_u8, _ = estimate_sky_mask(rgb)
        if len(im["obs_xy"]) > 0:
            sky_u8, _ = veto_sky_mask_with_sfm_points(sky_u8, im["obs_xy"])
        sky_b = sky_u8 > 127
        if sky_b.sum() < 100:
            continue

        # Downsample 4x for fast sky-region transmittance estimate
        ds = 4
        hs, ws = max(1, h // ds), max(1, w // ds)
        sky_s = sky_b[::ds, ::ds][:hs, :ws]
        cam = cameras[im["camera_id"]]
        p = cam["params"]
        fx = float(p[0])
        fy = float(p[1]) if cam["model"] in ("PINHOLE", "OPENCV", "FULL_OPENCV") else fx
        cx = float(p[2]) if cam["model"] in ("PINHOLE", "OPENCV", "FULL_OPENCV") else float(p[1])
        cy = float(p[3]) if cam["model"] in ("PINHOLE", "OPENCV", "FULL_OPENCV") else float(p[2])

        w2c = im["w2c_4x4"]
        c_pts = (xyz @ w2c[:3, :3].T) + w2c[:3, 3]
        z = c_pts[:, 2]
        in_z = z > 0.25
        if not np.any(in_z):
            sky_alphas.append(0.0)
            continue
        cv = c_pts[in_z]
        av = alp[in_z]
        u = ((fx * cv[:, 0] / cv[:, 2] + cx) / ds).astype(np.int64)
        v = ((fy * cv[:, 1] / cv[:, 2] + cy) / ds).astype(np.int64)
        inb = (u >= 0) & (u < ws) & (v >= 0) & (v < hs)
        acc = np.zeros((hs, ws), dtype=np.float64)
        np.add.at(acc, (v[inb], u[inb]), av[inb])
        alpha_map = 1.0 - np.exp(-acc)
        sky_alphas.append(float(alpha_map[sky_s].mean()))

    return round(float(np.mean(sky_alphas)), 6) if sky_alphas else None


def _render_preview_png(
    ply_verts: dict[str, np.ndarray],
    sparse: dict[str, Any],
    out_png: Path,
) -> bool:
    """Render a quick street-level preview PNG directly from the trained `enu_yup_rhs` splats."""
    try:
        from lab.spz_io import SpzCloud, encode_png_rgb, render_splat_view_rgb  # type: ignore[import-not-found]
    except ImportError:
        return False

    xyz = np.stack([ply_verts["x"], ply_verts["y"], ply_verts["z"]], axis=-1).astype(np.float32)
    scl = np.stack([ply_verts["scale_0"], ply_verts["scale_1"], ply_verts["scale_2"]], axis=-1).astype(np.float32)
    q_wxyz = np.stack([ply_verts["rot_0"], ply_verts["rot_1"], ply_verts["rot_2"], ply_verts["rot_3"]], axis=-1).astype(np.float32)
    q_xyzw = np.concatenate([q_wxyz[:, 1:4], q_wxyz[:, 0:1]], axis=-1)
    alp = (1.0 / (1.0 + np.exp(-np.clip(ply_verts["opacity"].astype(np.float32), -30.0, 30.0)))).astype(np.float32)
    sh0 = np.stack([ply_verts["f_dc_0"], ply_verts["f_dc_1"], ply_verts["f_dc_2"]], axis=-1).astype(np.float32)
    rgb = np.clip(0.5 + SH_C0 * sh0, 0.0, 1.0).astype(np.float32)
    cloud = SpzCloud(
        version=3,
        num_points=len(xyz),
        sh_degree=0,
        fractional_bits=12,
        antialiased=False,
        positions=xyz,
        scales_log=scl,
        rotations_xyzw=q_xyzw,
        alphas=alp,
        sh0=sh0,
        rgb=rgb,
    )
    cams = np.stack([im["center_xyz"] for im in sparse["images"]], axis=0)
    eye = cams[len(cams) // 4]
    target = cams[min(len(cams) - 1, (3 * len(cams)) // 4)]
    up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    img = render_splat_view_rgb(cloud, eye=eye, target=target, up=up, width=640, height=360)
    out_png.write_bytes(encode_png_rgb(img))
    return True


def validate_brush_split(data_dir: Path, image_names: list[str], eval_every: int = 8) -> dict[str, Any]:
    """Validate canonical `train_eval_split.json` exists and aligns with Brush's `--eval-split-every N` (offset 0)."""
    dpath = Path(data_dir)
    split_path = dpath / "train_eval_split.json"
    if not split_path.is_file():
        raise FileNotFoundError(
            f"Missing canonical {split_path}: Brush uses offset-0 eval stride while fallback stride uses offset "
            f"{int(eval_every) // 2}. Run lab.build_square to generate train_eval_split.json with eval_offset=0."
        )
    split_res = load_train_eval_split(dpath, image_names, eval_every=eval_every)
    brush_expected_eval = [i for i in range(len(image_names)) if i % max(2, int(eval_every)) == 0]
    if split_res["eval_indices"] != brush_expected_eval:
        raise ValueError(
            f"Pinned train_eval_split.json eval_indices={split_res['eval_indices']} do not match Brush "
            f"--eval-split-every {eval_every} (offset 0 -> {brush_expected_eval}). Rebuild split with eval_offset=0."
        )
    return split_res


def run_local_brush_experiment(
    preset: str,
    data_dir: Path,
    out_root: Path,
    *,
    overrides: dict[str, Any] | None = None,
    cache_dir: Path = DEFAULT_BRUSH_CACHE_DIR,
    keep_stage: bool = False,
) -> dict[str, Any]:
    """Run one complete local M2 Pro Brush experiment and write standardized `metrics.json`."""
    cfg = resolve_local_brush_preset(preset, overrides=overrides)
    brush_bin = ensure_brush_binary(cache_dir=cache_dir)
    caps = detect_brush_capabilities(brush_bin)

    dpath = Path(data_dir)
    exp_id = str(cfg["exp_id"])
    exp_dir = Path(out_root) / exp_id
    exp_dir.mkdir(parents=True, exist_ok=True)
    stage_dir = exp_dir / "_brush_stage"

    print(f"[{exp_id}] Staging Brush dataset (init={cfg['init_source']}, sh={cfg['sh_degree']}, ssim={cfg['ssim_weight']}, sky_alpha={cfg['sky_alpha_mask']})...", flush=True)
    # Remove any stale exports & stale eval_* render directories BEFORE running Brush (B1)
    for stale_name in ("model.ply", "model.spz"):
        (exp_dir / stale_name).unlink(missing_ok=True)
    for stale_ply in exp_dir.glob("export_*.ply"):
        stale_ply.unlink(missing_ok=True)
    for stale_eval in exp_dir.glob("eval_*"):
        if stale_eval.is_dir():
            shutil.rmtree(stale_eval, ignore_errors=True)

    # Validate canonical train_eval_split.json matches Brush's `--eval-split-every N` (offset 0) rule (B1)
    sparse = load_colmap_sparse(dpath / "sparse")
    eval_every = int(cfg.get("eval_split_every", 8))
    split_res = validate_brush_split(dpath, [im["name"] for im in sparse["images"]], eval_every=eval_every)

    stage_info = stage_brush_dataset(dpath, stage_dir, cfg)
    cmd = build_brush_cli_args(brush_bin, stage_dir.resolve(), exp_dir.resolve(), cfg, caps)

    print(f"[{exp_id}] Running: {' '.join(cmd)}", flush=True)
    t0 = time.time()
    # Run brush_app with cwd=cache_dir so Burn's `target/autotune` cache stays out of the git worktree
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(cmd, cwd=str(cache_dir), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False)
    train_sec = time.time() - t0
    log_text = proc.stdout or ""
    (exp_dir / "brush.log").write_text(log_text, encoding="utf-8")
    if proc.returncode != 0:
        raise RuntimeError(f"brush_app failed ({proc.returncode}) for {exp_id}:\n{log_text[-2500:]}")

    # Locate exported PLY (`model.ply` or `export_<iter>.ply`)
    ply_path = exp_dir / "model.ply"
    if not ply_path.exists():
        cands = sorted(exp_dir.glob("*.ply"), key=lambda p: p.stat().st_mtime)
        if not cands:
            raise FileNotFoundError(f"No exported .ply found in {exp_dir} after brush_app finished.")
        cands[-1].rename(ply_path)

    verts, _ = read_ply_vertices(ply_path)
    n_gaussians = int(len(verts["x"]))
    ply_bytes = int(ply_path.stat().st_size)
    brush_mip_flag_used = bool(cfg.get("mip_splatting") and caps["has_splat_mode"])

    # Export compact SPZ v3 with honest `antialiased` flag matching whether Brush actually enabled mip mode (B6)
    spz_path = exp_dir / "model.spz"
    spz_bytes: int | None = None
    try:
        from lab.spz_io import encode_spz_v3_bytes, read_3dgs_ply  # type: ignore[import-not-found]

        cloud_ply = read_3dgs_ply(ply_path)
        raw_spz = encode_spz_v3_bytes(
            cloud_ply.positions,
            cloud_ply.scales_log,
            cloud_ply.rotations_xyzw,
            cloud_ply.alphas,
            sh0=cloud_ply.sh0,
            sh_rest=cloud_ply.sh_rest,
            antialiased=brush_mip_flag_used,
            sh1_bits=6 if int(cfg["sh_degree"]) >= 1 else 5,
            sh_rest_bits=5 if int(cfg["sh_degree"]) >= 2 else 4,
        )
        spz_path.write_bytes(raw_spz)
        spz_bytes = int(len(raw_spz))
    except Exception as exc:
        print(f"[{exp_id}] Note: SPZ v3 export skipped ({exc}); using model.ply", flush=True)

    # Real held-out masked PSNR/SSIM over the EXACT pinned eval frames (never silently substituted with Brush log metrics)
    eval_img_stats = _evaluate_saved_eval_renders(
        exp_dir,
        dpath,
        sparse,
        expected_eval_frames=split_res["eval_frames"],
        stage_dir=stage_dir if stage_info.get("undistortion_applied") else None,
        name_map=stage_info.get("name_map"),
    )
    eval_log_stats = parse_brush_eval_logs(log_text)
    heldout_psnr = eval_img_stats["psnr_db"]
    heldout_ssim = eval_img_stats["ssim"]
    heldout_sky_alpha = _estimate_heldout_sky_alpha_from_ply(
        verts, sparse, dpath, eval_split_every=eval_every, eval_indices=split_res["eval_indices"]
    )

    # Canonical unified 3D metric geometry evaluation (shared with train_50m.py via lab.align_eval.evaluate_lidar_geometry)
    lidar_ply = dpath / "lidar_50m.ply"
    lidar_eval: dict[str, Any] = {}
    if lidar_ply.exists():
        lidar_data = load_lidar_ply(lidar_ply)
        splat_xyz = np.stack([verts["x"], verts["y"], verts["z"]], axis=-1).astype(np.float64)
        splat_alpha = 1.0 / (1.0 + np.exp(-np.clip(verts["opacity"].astype(np.float64), -30.0, 30.0)))
        cams_enu = np.stack([im["center_xyz"] for im in sparse["images"]], axis=0).astype(np.float64)
        walls_npy = dpath / "lod2_walls_enu.npy"
        lod2_walls_enu = np.load(walls_npy, allow_pickle=False).astype(np.float64) if walls_npy.is_file() else None
        lidar_eval = evaluate_cloud_against_lidar(
            splat_xyz,
            lidar_data["xyz"],
            lidar_data["classification"],
            lod2_facade_enu=lod2_walls_enu,
            camera_centers_enu=cams_enu,
            splat_alpha=splat_alpha,
        )

    # Render preview PNG
    preview_path = exp_dir / "preview.png"
    has_preview = _render_preview_png(verts, sparse, preview_path)

    primary_fmt = "spz" if spz_bytes is not None else "ply"
    primary_name = "model.spz" if primary_fmt == "spz" else "model.ply"
    lidar_init_used = bool(stage_info.get("init_stats", {}).get("lidar_points_added", 0) > 0)

    scorecard = build_metrics_scorecard(
        exp_id=exp_id,
        title=str(cfg["title"]),
        exp_preset=str(cfg["exp_preset"]),
        splat_url=f"/experiments/{exp_id}/{primary_name}",
        fmt=primary_fmt,
        gaussians=n_gaussians,
        spz_bytes=spz_bytes,
        ply_bytes=ply_bytes,
        train_sec=train_sec,
        heldout_psnr_db=heldout_psnr,
        heldout_ssim=heldout_ssim,
        heldout_lpips=None,
        heldout_sky_alpha=heldout_sky_alpha,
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
        lidar_init_used=lidar_init_used,
        up_axis=COORD_FRAME,
        preview_url=f"/experiments/{exp_id}/preview.png" if has_preview else None,
        config={
            **cfg,
            "trainer": "brush_metal",
            "brush_version": caps["version"],
            "brush_mip_flag_used": brush_mip_flag_used,
            "spz_encoder": "python_v3" if spz_bytes is not None else None,
            "effective_spz_version": 3 if spz_bytes is not None else None,
            "spz_antialiased_flag": brush_mip_flag_used,
            "lidar_used_for_init": lidar_init_used,
            "lidar_used_for_depth": False,
            "sky_alpha_method": "approx_center_projection_top6",
            "split_source": split_res["source"],
            "gt_domain": "undistorted_pinhole" if stage_info.get("undistortion_applied") else "raw_distorted",
            "brush_log_psnr_db": eval_log_stats["psnr_db"],
            "brush_log_ssim": eval_log_stats["ssim"],
            "eval_renders_scored": eval_img_stats["num_eval_views"],
            "matched_eval_frames": eval_img_stats.get("matched_eval_frames", []),
            "stage_info": {k: v for k, v in stage_info.items() if k != "name_map"},
            "lidar_eval": lidar_eval,
        },
    )
    write_metrics_json(exp_dir, scorecard)

    if not keep_stage:
        shutil.rmtree(stage_dir, ignore_errors=True)
        for ev_d in exp_dir.glob("eval_*"):
            if ev_d.is_dir():
                shutil.rmtree(ev_d, ignore_errors=True)

    return scorecard


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run local Apple Silicon Metal 3DGS experiments via Brush")
    p.add_argument(
        "--preset",
        default="local_exp0_sfm_sh0",
        choices=list(LOCAL_BRUSH_PRESETS.keys()) + ["both"],
        help="Local preset to run (or 'both' to run A vs B comparison)",
    )
    p.add_argument("--data-dir", type=Path, default=Path("data/square_50m"))
    p.add_argument("--out-dir", type=Path, default=Path("data/experiments"))
    p.add_argument("--cache-dir", type=Path, default=DEFAULT_BRUSH_CACHE_DIR)
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--max-resolution", type=int, default=None)
    p.add_argument("--max-splats", type=int, default=None)
    p.add_argument("--no-sky-alpha", action="store_true", help="Disable sky alpha masking on local_exp1")
    p.add_argument("--keep-stage", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    presets = list(LOCAL_BRUSH_PRESETS.keys()) if args.preset == "both" else [args.preset]
    overrides: dict[str, Any] = {
        "steps": args.steps,
        "max_resolution": args.max_resolution,
        "max_splats": args.max_splats,
    }
    if args.no_sky_alpha:
        overrides["sky_alpha_mask"] = False

    if args.dry_run:
        out = [resolve_local_brush_preset(pr, overrides=overrides) for pr in presets]
        print(json.dumps(out, indent=2))
        return 0

    results = []
    for pr in presets:
        res = run_local_brush_experiment(
            pr,
            args.data_dir,
            args.out_dir,
            overrides=overrides,
            cache_dir=args.cache_dir,
            keep_stage=args.keep_stage,
        )
        results.append(res)
    print(json.dumps(results if len(results) > 1 else results[0], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
