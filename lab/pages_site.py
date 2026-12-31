#!/usr/bin/env python3
"""Build and stage the static GitHub Pages bundle for the 50m Walk-In Quality Lab.

Two subcommands:
  1. `pack`  (maintainer, local):
     - Builds an open 50m dataset using NŽT CC BY 4.0 `ORT10LT_2024_2026` orthophoto
       and re-colorizes `lidar_50m.ply` from that orthophoto.
     - Irreversibly deletes Gaussians centered inside configured 3D ENU GDPR redaction
       boxes from each published `.spz` copy, failing closed if any box matches zero splats.
     - Scans generated manifests for leaked local filesystem paths and emits flat release
       assets + SHA-256 catalog `config/published_lab_50m.json`.
  2. `stage` (CI / offline preview):
     - Verifies `viewer/vendor/` SHA-256 integrity via `lab.vendor_check`.
     - Copies `viewer/index.html` (activating static mode via `<meta name="lab-static" content="true" />`),
       `viewer/vendor/`, `.nojekyll`, and `.lab-pages-staged` into `--out`.
     - Downloads (or copies from `--local-assets-dir`) every SHA-256-verified asset listed
       in `config/published_lab_50m.json` strictly inside `--out`.
     - Cross-checks that every relative asset referenced by `square_manifest.json` and
       `experiments.json` exists on disk.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import shutil
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

from lab import geo, spz_io, vendor_check

ROOT = Path(__file__).resolve().parent.parent
ASPRS_NOISE = 7
STATIC_META_FALSE = '<meta name="lab-static" content="false" />'
STATIC_META_TRUE = '<meta name="lab-static" content="true" />'
GAME_STATIC_META_FALSE = '<meta name="game-static" content="false" />'
GAME_STATIC_META_TRUE = '<meta name="game-static" content="true" />'
GAME_VENDOR_LOCAL = '"./vendor/three-0.188.0/'
GAME_VENDOR_PARENT = '"../vendor/three-0.188.0/'
GAME_REQUIRED_JS: tuple[str, ...] = ("vilnius_walk.js", "collision.js", "actors.js")
STAGED_MARKER = ".lab-pages-staged"
CC_BY_4_URL = "https://creativecommons.org/licenses/by/4.0/"

DEFAULT_REDACTION_BOXES: tuple[dict[str, Any], ...] = (
    {
        "label": "vilniaus_g_23_archway_vehicle_plate",
        "min": [-8.38, 0.55, 16.05],
        "max": [-7.35, 0.99, 16.80],
    },
)

DEFAULT_CURATED_EXPERIMENTS: tuple[tuple[str, str], ...] = (
    ("exp5_default_50m", "Champion 10k — SH3 Mip + LiDAR Init & Occluded Depth + Flat"),
    ("exp5_default_20k_50m", "Champion 20k HQ — Sharpest LPIPS (0.247)"),
    ("exp2_50m", "SfM-Only SH3 + Mip — Independent Non-LiDAR Reference"),
    ("exp0_50m", "Control Baseline — SH0 L1+MSE (Before Ablations)"),
)

PUBLIC_ATTRIBUTION = (
    "CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/) · "
    "Lidar_DR_LT & ORT10LT_2024_2026 © Nacionalinė žemės tarnyba prie Aplinkos ministerijos (NŽT) "
    "· GRPK © AM / SSVA via geoportal.lt (cropped to 50m ENU square, recolored from ORT10LT) "
    "· Handheld 3DGS scans © Open Vilnius 3D contributors (plate-redacted; LiDAR-init runs seeded with "
    "Vilnius municipal ORTO_2024_LKS © SĮ „Vilniaus planas“ / Vilniaus m. savivaldybė)"
)

FORBIDDEN_LOCAL_PATH_PATTERNS: tuple[str, ...] = (
    "/Users/",
    "/content/",
    "/home/",
    "file://",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(256 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def assert_no_local_paths(obj: Any, *, context: str = "manifest") -> None:
    """Fail closed if any string value contains local filesystem paths or file:// URIs."""
    if isinstance(obj, str):
        for pat in FORBIDDEN_LOCAL_PATH_PATTERNS:
            if pat in obj:
                raise ValueError(f"Leaked local path pattern {pat!r} in {context}: {obj!r}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            assert_no_local_paths(v, context=f"{context}.{k}")
    elif isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            assert_no_local_paths(item, context=f"{context}[{idx}]")


def resolve_confined_relpath(base_dir: Path, rel_path: str) -> Path:
    """Resolve `rel_path` strictly inside `base_dir`, rejecting absolute paths and `..` escapes."""
    if not rel_path or "\x00" in rel_path or "\\" in rel_path or rel_path.startswith("/"):
        raise ValueError(f"Unsafe relative path: {rel_path!r}")
    parts = [p for p in rel_path.split("/") if p != ""]
    if not parts or any(p in (".", "..") for p in parts):
        raise ValueError(f"Path traversal segment in relative path: {rel_path!r}")
    base_res = base_dir.resolve()
    target = (base_res.joinpath(*parts)).resolve()
    if not target.is_relative_to(base_res) or target == base_res:
        raise ValueError(f"Path escapes destination root: {rel_path!r}")
    return target


def validate_release_url(url: str, *, allowed_repo: str) -> None:
    """Enforce strict HTTPS GitHub Release download URL allowlist for a single repository."""
    if not allowed_repo or "/" not in allowed_repo or ".." in allowed_repo:
        raise ValueError(f"Invalid repository specifier: {allowed_repo!r}")
    prefix = f"https://github.com/{allowed_repo}/releases/download/"
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme != "https" or parsed.netloc != "github.com":
        raise ValueError(f"Disallowed download host/scheme: {url!r}")
    if not url.startswith(prefix) or ".." in parsed.path or parsed.query or parsed.fragment:
        raise ValueError(f"Download URL outside allowed release prefix {prefix!r}: {url!r}")


def redact_spz_boxes(
    cloud: spz_io.SpzCloud,
    boxes: list[dict[str, Any]] | tuple[dict[str, Any], ...],
    *,
    require_non_empty: bool = True,
) -> tuple[spz_io.SpzCloud, int]:
    """Irreversibly delete Gaussians whose centers fall inside 3D ENU redaction boxes.

    Deleting the splats removes position, scale, rotation, opacity, SH0, and SH_rest
    completely so no plate geometry or texture can be recovered from the published `.spz`.
    When `require_non_empty=True` (default), every configured box must match at least one
    splat or a ValueError is raised so mis-aligned models fail closed.
    """
    if not boxes:
        if require_non_empty:
            raise ValueError("Redaction requires at least one configured 3D box.")
        return cloud, 0

    pos = np.asarray(cloud.positions, dtype=np.float32)
    # Pad boundary by 2 SPZ fixed-point steps so post-quantization positions never round back inside the box
    q_pad = np.float32(2.0 / float(1 << max(int(cloud.fractional_bits), 1)))
    mask = np.zeros(len(pos), dtype=bool)
    for box in boxes:
        lo = np.asarray(box["min"], dtype=np.float32)
        hi = np.asarray(box["max"], dtype=np.float32)
        if lo.shape != (3,) or hi.shape != (3,) or not np.all(np.isfinite(lo)) or not np.all(np.isfinite(hi)):
            raise ValueError(f"Invalid redaction box: {box!r}")
        if np.any(lo > hi):
            raise ValueError(f"Redaction box min > max: {box!r}")
        box_mask = np.all((pos >= (lo - q_pad)) & (pos <= (hi + q_pad)), axis=1)
        box_count = int(box_mask.sum())
        if require_non_empty and box_count == 0:
            label = box.get("label", "unnamed")
            raise ValueError(
                f"Redaction box {label!r} ({lo.tolist()}..{hi.tolist()}) matched 0 splats; "
                "refusing to certify unredacted cloud."
            )
        mask |= box_mask

    removed = int(mask.sum())
    keep = ~mask
    kept_count = int(keep.sum())
    if kept_count == 0:
        raise ValueError("Redaction boxes removed every Gaussian in the cloud.")

    sh_rest = None if cloud.sh_rest is None else np.asarray(cloud.sh_rest, dtype=np.float32)[keep].copy()
    redacted = spz_io.SpzCloud(
        version=cloud.version,
        num_points=kept_count,
        sh_degree=cloud.sh_degree,
        fractional_bits=cloud.fractional_bits,
        antialiased=cloud.antialiased,
        positions=np.asarray(cloud.positions, dtype=np.float32)[keep].copy(),
        scales_log=np.asarray(cloud.scales_log, dtype=np.float32)[keep].copy(),
        rotations_xyzw=np.asarray(cloud.rotations_xyzw, dtype=np.float32)[keep].copy(),
        alphas=np.asarray(cloud.alphas, dtype=np.float32)[keep].copy(),
        sh0=np.asarray(cloud.sh0, dtype=np.float32)[keep].copy(),
        rgb=np.asarray(cloud.rgb, dtype=np.float32)[keep].copy(),
        sh_rest=sh_rest,
    )
    return redacted, removed


def fetch_ccby_ort10lt_png(
    bbox_lks94: list[float],
    ortho_url: str,
    *,
    size_px: int = 1000,
    cached_png: Path | None = None,
) -> tuple[bytes, str]:
    """Return `(png_bytes, source_mode)` for NŽT CC BY 4.0 ORT10LT_2024_2026 covering `bbox_lks94`."""
    if cached_png is not None and cached_png.is_file():
        data = cached_png.read_bytes()
        if data[:8] != b"\x89PNG\r\n\x1a\n":
            raise ValueError(f"Cached ortho file is not a valid PNG: {cached_png}")
        return data, "cached_png"

    xmin, ymin, xmax, ymax = [float(v) for v in bbox_lks94]
    params = urllib.parse.urlencode(
        {
            "bbox": f"{xmin},{ymin},{xmax},{ymax}",
            "bboxSR": "3346",
            "imageSR": "3346",
            "size": f"{int(size_px)},{int(size_px)}",
            "format": "png",
            "f": "image",
        }
    )
    req = urllib.request.Request(f"{ortho_url}?{params}", headers={"User-Agent": "open-vilnius-3d-pages/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = resp.read()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise RuntimeError(f"Unexpected non-PNG response from {ortho_url} ({len(data)} bytes)")
    return data, "live_ort10lt_fetch"


def recolor_lidar_ply_from_ccby_ortho(
    lidar_laz: Path,
    bbox_lks94: list[float],
    origin: geo.ENUOrigin,
    ortho_png_bytes: bytes,
    out_ply: Path,
) -> tuple[int, tuple[int, int]]:
    """Build a CC BY 4.0 `lidar_50m.ply` colored strictly from NŽT `ORT10LT_2024_2026`."""
    import laspy
    from PIL import Image

    ortho_rgb = np.asarray(Image.open(io.BytesIO(ortho_png_bytes)).convert("RGB"), dtype=np.uint8)
    oh, ow = ortho_rgb.shape[:2]
    xmin, ymin, xmax, ymax = [float(v) for v in bbox_lks94]

    las = laspy.read(lidar_laz)
    x = np.asarray(las.x, dtype=np.float64)
    y = np.asarray(las.y, dtype=np.float64)
    z = np.asarray(las.z, dtype=np.float64)
    cls = np.asarray(las.classification, dtype=np.uint8)

    keep = (x >= xmin) & (x <= xmax) & (y >= ymin) & (y <= ymax) & (cls != ASPRS_NOISE)
    if not np.any(keep):
        raise ValueError(f"Zero non-noise LiDAR points inside {bbox_lks94} in {lidar_laz}")

    ex, ey, ez, ec = x[keep], y[keep], z[keep], cls[keep]
    u = np.clip((ex - xmin) / max(xmax - xmin, 1e-6), 0.0, 0.999999)
    v = np.clip((ymax - ey) / max(ymax - ymin, 1e-6), 0.0, 0.999999)
    cols = (u * ow).astype(np.int32)
    rows = (v * oh).astype(np.int32)
    rgb_u8 = ortho_rgb[rows, cols]

    pts_enu = geo.lks94_to_enu_yup(np.column_stack([ex, ey, ez]), origin=origin).astype(np.float32)
    spz_io.write_pointcloud_ply(out_ply, pts_enu, rgb_u8, classification=ec)
    return int(len(pts_enu)), (int(ow), int(oh))


def _sanitize_published_metrics(
    raw: dict[str, Any],
    *,
    exp_id: str,
    title: str,
    kept_gaussians: int,
    spz_bytes: int,
    redacted_splats: int,
) -> dict[str, Any]:
    """Build clean public experiment entry for `data/experiments.json` with relative URL and zero local paths."""
    entry = json.loads(json.dumps(raw))
    entry["id"] = exp_id
    entry["title"] = title
    entry["splat_url"] = f"./experiments/{exp_id}/model.spz"
    entry["format"] = "spz"
    entry["up_axis"] = str(raw.get("up_axis") or "enu_yup_rhs")
    entry["preview_url"] = None
    entry["gaussians"] = int(kept_gaussians)
    entry["splat_bytes"] = int(spz_bytes)
    entry["spz_bytes"] = int(spz_bytes)
    entry["privacy_redacted"] = True
    entry["redaction_method"] = "delete_inside_3d_enu_box"
    entry["redacted_splat_count"] = int(redacted_splats)
    entry["metrics_measured_before_redaction"] = True
    entry["license"] = "CC BY 4.0"
    entry["license_url"] = CC_BY_4_URL

    if isinstance(entry.get("metrics"), dict):
        entry["metrics"]["gaussians"] = int(kept_gaussians)
        entry["metrics"]["splat_bytes"] = int(spz_bytes)
        entry["metrics"]["spz_bytes"] = int(spz_bytes)
    if isinstance(entry.get("config"), dict):
        entry["config"].pop("split_source", None)
    assert_no_local_paths(entry, context=f"experiment[{exp_id}]")
    return entry


def pack_release_bundle(
    *,
    square_config_path: Path,
    square_dir: Path,
    experiments_dir: Path,
    out_release_dir: Path,
    out_catalog_path: Path,
    release_tag: str = "lab-50m-v1",
    repo: str = "TheSpy/open-vilnius-3d",
    curated_experiments: tuple[tuple[str, str], ...] = DEFAULT_CURATED_EXPERIMENTS,
    default_exp: str = "exp5_default_50m",
    baseline_exp: str = "exp0_50m",
    redaction_boxes: tuple[dict[str, Any], ...] = DEFAULT_REDACTION_BOXES,
    cached_ccby_ortho_png: Path | None = None,
    include_pbr: bool = False,
    max_pbr_glb_mb: float = 8.0,
) -> dict[str, Any]:
    """Create GDPR-redacted open-data flat release assets and SHA-256 catalog JSON."""
    sq_cfg = json.loads(square_config_path.read_text(encoding="utf-8"))
    sq_man_src = json.loads((square_dir / "square_manifest.json").read_text(encoding="utf-8"))

    out_release_dir.mkdir(parents=True, exist_ok=True)
    bbox_lks94 = [float(v) for v in sq_cfg["bbox_lks94"]]
    orig_d = sq_cfg["origin_enu"]
    origin = geo.ENUOrigin(e=float(orig_d["e"]), n=float(orig_d["n"]), z_las07=float(orig_d["z_las07"]))

    # 1. CC BY 4.0 orthophoto + re-colored LiDAR PLY
    ortho_bytes, ortho_source_mode = fetch_ccby_ort10lt_png(
        bbox_lks94,
        str(sq_cfg["sources"]["ortho_fallback_url"]),
        size_px=int(sq_cfg["sources"].get("ortho_size_px", 1000)),
        cached_png=cached_ccby_ortho_png,
    )
    ortho_out = out_release_dir / "ortho_ort10lt_ccby.png"
    ortho_out.write_bytes(ortho_bytes)
    ortho_sha256 = hashlib.sha256(ortho_bytes).hexdigest()

    lidar_laz = square_dir / "lidar_50m.laz"
    lidar_ply_out = out_release_dir / "lidar_50m.ply"
    lidar_pts, ortho_px = recolor_lidar_ply_from_ccby_ortho(lidar_laz, bbox_lks94, origin, ortho_bytes, lidar_ply_out)

    # 2. Copy open-data square assets (and scan JSON assets for leaked local paths)
    square_static_copies = [
        ("ground_50m.glb", "square/ground_50m.glb"),
        ("buildings_lod2_50m.glb", "square/buildings_lod2_50m.glb"),
        ("cameras.json", "square/cameras.json"),
        ("footprints_50m.geojson", "square/footprints_50m.geojson"),
    ]
    for fname, _ in square_static_copies:
        src = square_dir / fname
        if not src.is_file():
            raise FileNotFoundError(f"Required square asset missing: {src}")
        if fname.endswith((".json", ".geojson")):
            assert_no_local_paths(json.loads(src.read_text(encoding="utf-8")), context=fname)
        shutil.copy2(src, out_release_dir / fname)

    pbr_static_copies: list[tuple[str, str]] = []
    if include_pbr:
        if release_tag == "lab-50m-v1":
            raise ValueError("Refusing to bundle --include-pbr under release_tag='lab-50m-v1'; use a new tag (e.g. lab-50m-v2).")
        pbr_glb_src = square_dir / "vilnius_50m_pbr.glb"
        pbr_lights_src = square_dir / "pbr" / "pbr_lights.json"
        if not pbr_glb_src.is_file():
            raise FileNotFoundError(f"Required PBR GLB asset missing: {pbr_glb_src}")
        if not pbr_lights_src.is_file():
            raise FileNotFoundError(f"Required PBR lights JSON missing: {pbr_lights_src}")
        pbr_mb = pbr_glb_src.stat().st_size / 1_048_576
        if pbr_mb > float(max_pbr_glb_mb):
            raise ValueError(f"PBR GLB ({pbr_mb:.2f} MiB) exceeds max_pbr_glb_mb={max_pbr_glb_mb:.2f} MiB")
        assert_no_local_paths(json.loads(pbr_lights_src.read_text(encoding="utf-8")), context="pbr_lights.json")
        shutil.copy2(pbr_glb_src, out_release_dir / "vilnius_50m_pbr.glb")
        shutil.copy2(pbr_lights_src, out_release_dir / "pbr_lights.json")
        pbr_static_copies = [
            ("vilnius_50m_pbr.glb", "square/vilnius_50m_pbr.glb"),
            ("pbr_lights.json", "square/pbr/pbr_lights.json"),
        ]

    # 3. Clean public square_manifest.json (relative paths, CC BY 4.0 provenance)
    pub_sq = json.loads(json.dumps(sq_man_src))
    pub_sq["license"] = "CC BY 4.0"
    pub_sq["license_url"] = CC_BY_4_URL
    pub_sq["attribution"] = PUBLIC_ATTRIBUTION
    pub_sq["assets"] = {
        "lidar_ply": "./square/lidar_50m.ply",
        "ground_glb": "./square/ground_50m.glb",
        "buildings_lod2_glb": "./square/buildings_lod2_50m.glb",
        "footprints_geojson": "./square/footprints_50m.geojson",
        "ortho_png": "./square/ortho_ort10lt_ccby.png",
        "cameras_json": "./square/cameras.json",
    }
    if include_pbr:
        pub_sq["assets"]["pbr_glb"] = "./square/vilnius_50m_pbr.glb"
        pub_sq["assets"]["pbr_lights_json"] = "./square/pbr/pbr_lights.json"
        pub_sq["pbr_provenance"] = (
            "Blender-assembled 2025 NŽT LiDAR + LoD2.2 mesh with Gemini/Nano Banana 3 orthographic PBR textures "
            "(vehicles, license plates, and pedestrians excluded during orthographic facade synthesis)."
        )
    if isinstance(pub_sq.get("stats"), dict):
        ew_m = max(bbox_lks94[2] - bbox_lks94[0], 1e-6)
        pub_sq["stats"]["lidar_points"] = int(lidar_pts)
        pub_sq["stats"]["ortho_source"] = "ORT10LT_2024_2026"
        pub_sq["stats"]["ortho_source_mode"] = ortho_source_mode
        pub_sq["stats"]["ortho_sha256"] = ortho_sha256
        pub_sq["stats"]["ortho_px"] = [int(ortho_px[0]), int(ortho_px[1])]
        pub_sq["stats"]["ortho_cm_per_px"] = round((ew_m / max(int(ortho_px[0]), 1)) * 100.0, 2)
        pub_sq["stats"].pop("colmap_zip_bytes", None)
    assert_no_local_paths(pub_sq, context="square_manifest")
    (out_release_dir / "square_manifest.json").write_text(
        json.dumps(pub_sq, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    # 4. Redact (delete inside 3D ENU boxes, fail closed on 0 matches) & pack curated experiments (.spz)
    pub_experiments: list[dict[str, Any]] = []
    asset_specs: list[tuple[str, str]] = [
        ("square_manifest.json", "data/square_manifest.json"),
        ("experiments.json", "data/experiments.json"),
        ("lidar_50m.ply", "square/lidar_50m.ply"),
        ("ortho_ort10lt_ccby.png", "square/ortho_ort10lt_ccby.png"),
        *square_static_copies,
        *pbr_static_copies,
    ]

    for exp_id, title in curated_experiments:
        exp_dir = experiments_dir / exp_id
        metrics_path = exp_dir / "metrics.json"
        spz_src = exp_dir / "model.spz"
        ply_src = exp_dir / "model.ply"
        if not metrics_path.is_file() or not spz_src.is_file():
            raise FileNotFoundError(f"Experiment artifacts missing in {exp_dir}")

        raw_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        spz_meta_cloud = spz_io.load_spz(spz_src)
        antialiased = bool(spz_meta_cloud.antialiased)

        if ply_src.is_file():
            ply_cloud = spz_io.read_3dgs_ply(ply_src)
            if ply_cloud.num_points == spz_meta_cloud.num_points:
                source_cloud = spz_io.SpzCloud(
                    version=3,
                    num_points=ply_cloud.num_points,
                    sh_degree=ply_cloud.sh_degree,
                    fractional_bits=spz_meta_cloud.fractional_bits,
                    antialiased=antialiased,
                    positions=ply_cloud.positions,
                    scales_log=ply_cloud.scales_log,
                    rotations_xyzw=ply_cloud.rotations_xyzw,
                    alphas=ply_cloud.alphas,
                    sh0=ply_cloud.sh0,
                    rgb=ply_cloud.rgb,
                    sh_rest=ply_cloud.sh_rest,
                )
            else:
                source_cloud = spz_meta_cloud
        else:
            source_cloud = spz_meta_cloud

        redacted_cloud, n_redacted = redact_spz_boxes(source_cloud, redaction_boxes, require_non_empty=True)
        out_spz_name = f"{exp_id}.spz"
        out_spz_path = out_release_dir / out_spz_name
        sh1_bits = int((raw_metrics.get("config") or {}).get("spz_sh1_bits", 6))
        sh_rest_bits = int((raw_metrics.get("config") or {}).get("spz_sh_rest_bits", 5))
        blob = spz_io.save_spz_v3(out_spz_path, redacted_cloud, sh1_bits=sh1_bits, sh_rest_bits=sh_rest_bits)

        pub_experiments.append(
            _sanitize_published_metrics(
                raw_metrics,
                exp_id=exp_id,
                title=title,
                kept_gaussians=redacted_cloud.num_points,
                spz_bytes=len(blob),
                redacted_splats=n_redacted,
            )
        )
        asset_specs.append((out_spz_name, f"experiments/{exp_id}/model.spz"))

    exp_payload = {
        "default_exp": default_exp,
        "baseline_exp": baseline_exp,
        "license": "CC BY 4.0",
        "license_url": CC_BY_4_URL,
        "attribution": PUBLIC_ATTRIBUTION,
        "privacy_redacted": True,
        "redaction_method": "delete_inside_3d_enu_box",
        "metrics_note": "Held-out PSNR/SSIM/LPIPS and LiDAR metrics were evaluated before plate-box splat deletion and final SPZ v3 export.",
        "redaction_boxes_enu": list(redaction_boxes),
        "experiments": pub_experiments,
    }
    assert_no_local_paths(exp_payload, context="experiments")
    (out_release_dir / "experiments.json").write_text(
        json.dumps(exp_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    # 5. Build SHA-256-pinned catalog JSON
    base_url = f"https://github.com/{repo}/releases/download/{release_tag}"
    catalog_assets: list[dict[str, Any]] = []
    for rel_name, target_relpath in asset_specs:
        fpath = out_release_dir / rel_name
        url = f"{base_url}/{rel_name}"
        validate_release_url(url, allowed_repo=repo)
        catalog_assets.append(
            {
                "name": rel_name,
                "target_relpath": target_relpath,
                "bytes": int(fpath.stat().st_size),
                "sha256": sha256_file(fpath),
                "download_url": url,
            }
        )

    catalog = {
        "schema_version": 1,
        "repo": repo,
        "release_tag": release_tag,
        "site_title": "Vilniaus g. 50m × 50m Walk-In Quality Lab",
        "default_exp": default_exp,
        "baseline_exp": baseline_exp,
        "license": "CC BY 4.0",
        "license_url": CC_BY_4_URL,
        "attribution": PUBLIC_ATTRIBUTION,
        "ortho_source": "ORT10LT_2024_2026",
        "ortho_source_mode": ortho_source_mode,
        "ortho_sha256": ortho_sha256,
        "privacy_redacted": True,
        "redaction_method": "delete_inside_3d_enu_box",
        "redacted_splats_by_exp": {e["id"]: int(e["redacted_splat_count"]) for e in pub_experiments},
        "redaction_boxes_enu": list(redaction_boxes),
        "assets": catalog_assets,
    }
    assert_no_local_paths(catalog, context="published_lab_50m")
    out_catalog_path.parent.mkdir(parents=True, exist_ok=True)
    out_catalog_path.write_text(json.dumps(catalog, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return catalog


class _GitHubReleaseRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Allow HTTPS redirects only to github.com or *.githubusercontent.com asset hosts."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        parsed = urllib.parse.urlsplit(newurl)
        host = (parsed.hostname or "").lower()
        if parsed.scheme != "https" or not (host == "github.com" or host.endswith(".githubusercontent.com")):
            raise ValueError(f"Disallowed redirect target: {newurl!r}")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


class _TruncatedDownloadError(OSError):
    """Retryable transport error when remote stream ends before expected_bytes."""


def _download_verified_asset(
    url: str,
    dest: Path,
    *,
    expected_bytes: int,
    expected_sha256: str,
    max_attempts: int = 3,
    retry_delay_sec: float = 2.0,
    opener: Any = None,
) -> None:
    """Download `url` to `dest` with redirect allowlist, bounded size check, retries, and exact SHA-256 verification."""
    active_opener = opener if opener is not None else urllib.request.build_opener(_GitHubReleaseRedirectHandler())
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")

    last_err: Exception | None = None
    attempts = max(1, int(max_attempts))
    for attempt in range(1, attempts + 1):
        h = hashlib.sha256()
        total = 0
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "open-vilnius-3d-pages-sync/1.0"})
            with active_opener.open(req, timeout=120) as resp, tmp.open("wb") as out:
                while True:
                    chunk = resp.read(256 * 1024)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > expected_bytes:
                        raise ValueError(f"{url}: response exceeds expected {expected_bytes} bytes")
                    h.update(chunk)
                    out.write(chunk)
            if total < expected_bytes:
                raise _TruncatedDownloadError(f"{url}: truncated response ({total} < {expected_bytes} bytes)")
            digest = h.hexdigest()
            if digest != expected_sha256.lower():
                raise ValueError(f"{url}: SHA-256 mismatch ({digest} != {expected_sha256})")
            tmp.replace(dest)
            return
        except urllib.error.HTTPError as exc:
            last_err = exc
            tmp.unlink(missing_ok=True)
            if exc.code not in (429, 500, 502, 503, 504) or attempt >= attempts:
                raise
            if retry_delay_sec > 0:
                time.sleep(min(retry_delay_sec * attempt, 5.0))
        except (urllib.error.URLError, TimeoutError, ConnectionResetError, _TruncatedDownloadError) as exc:
            last_err = exc
            tmp.unlink(missing_ok=True)
            if attempt >= attempts:
                raise
            if retry_delay_sec > 0:
                time.sleep(min(retry_delay_sec * attempt, 5.0))
        except Exception:
            tmp.unlink(missing_ok=True)
            raise
    if last_err is not None:
        raise last_err


def _validate_safe_out_dir(out_dir: Path, *, protected_paths: tuple[Path, ...]) -> None:
    """Prevent destructive cleanup of root, home, input ancestors, or non-empty non-staged directories."""
    out_res = out_dir.resolve()
    if out_res in (Path("/"), Path.home().resolve(), ROOT.resolve()):
        raise ValueError(f"Refusing to overwrite protected directory: {out_res}")
    for p in protected_paths:
        p_res = p.resolve()
        if p_res == out_res or p_res.is_relative_to(out_res):
            raise ValueError(f"Refusing to overwrite directory containing input path {p_res}: {out_res}")
    if out_res.exists():
        if not out_res.is_dir():
            raise ValueError(f"Output path exists and is not a directory: {out_res}")
        has_entries = any(out_res.iterdir())
        if has_entries and not (out_res / STAGED_MARKER).is_file():
            raise ValueError(
                f"Refusing to overwrite non-empty directory without {STAGED_MARKER!r} marker: {out_res}"
            )


def stage_static_site(
    *,
    viewer_dir: Path,
    catalog_path: Path,
    out_dir: Path,
    local_assets_dir: Path | None = None,
    allowed_repo: str = "TheSpy/open-vilnius-3d",
    opener: Any = None,
    game_dir: Path | None = None,
) -> dict[str, Any]:
    """Assemble and verify a standalone static GitHub Pages site in `out_dir`."""
    problems = vendor_check.check_vendor_integrity(viewer_dir / "vendor")
    if problems:
        raise RuntimeError("Vendor integrity check failed:\n  - " + "\n  - ".join(problems))

    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    if catalog.get("repo") != allowed_repo:
        raise ValueError(f"Catalog repo {catalog.get('repo')!r} does not match allowed_repo {allowed_repo!r}")

    index_src = viewer_dir / "index.html"
    html = index_src.read_text(encoding="utf-8")
    if html.count(STATIC_META_FALSE) != 1:
        raise ValueError(f"Expected exactly one {STATIC_META_FALSE!r} tag in {index_src}")
    static_html = html.replace(STATIC_META_FALSE, STATIC_META_TRUE, 1)

    auto_game_dir = viewer_dir.resolve().parent / "game"
    protected = [viewer_dir, catalog_path]
    if local_assets_dir is not None:
        protected.append(local_assets_dir)
    if game_dir is not None:
        protected.append(game_dir)
    elif auto_game_dir.is_dir():
        protected.append(auto_game_dir)
    _validate_safe_out_dir(out_dir, protected_paths=tuple(protected))

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / STAGED_MARKER).write_text("open-vilnius-3d-pages-stage\n", encoding="utf-8")
    (out_dir / "index.html").write_text(static_html, encoding="utf-8")
    pbr_js_src = viewer_dir / "pbr_scene.js"
    if not pbr_js_src.is_file():
        raise FileNotFoundError(f"Required viewer module missing: {pbr_js_src}")
    shutil.copy2(pbr_js_src, out_dir / "pbr_scene.js")
    shutil.copytree(viewer_dir / "vendor", out_dir / "vendor")
    (out_dir / ".nojekyll").write_text("", encoding="utf-8")

    assets = catalog.get("assets")
    if not isinstance(assets, list) or not assets:
        raise ValueError(f"Catalog {catalog_path} has no assets")

    total_bytes = 0
    for entry in assets:
        name = str(entry["name"])
        target_relpath = str(entry["target_relpath"])
        expected_bytes = int(entry["bytes"])
        expected_sha = str(entry["sha256"]).lower()
        url = str(entry["download_url"])
        validate_release_url(url, allowed_repo=allowed_repo)
        dest = resolve_confined_relpath(out_dir, target_relpath)

        if local_assets_dir is not None:
            src = resolve_confined_relpath(local_assets_dir, name)
            if not src.is_file():
                raise FileNotFoundError(f"Local asset missing: {src}")
            actual_bytes = int(src.stat().st_size)
            actual_sha = sha256_file(src)
            if actual_bytes != expected_bytes:
                raise ValueError(f"{name}: local size mismatch ({actual_bytes} != {expected_bytes})")
            if actual_sha != expected_sha:
                raise ValueError(f"{name}: local SHA-256 mismatch ({actual_sha} != {expected_sha})")
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dest)
        else:
            _download_verified_asset(
                url,
                dest,
                expected_bytes=expected_bytes,
                expected_sha256=expected_sha,
                opener=opener,
            )
        total_bytes += expected_bytes

    # Cross-check that every relative asset referenced in staged manifests exists on disk
    sq_man = json.loads((out_dir / "data" / "square_manifest.json").read_text(encoding="utf-8"))
    for key, rel in (sq_man.get("assets") or {}).items():
        if not isinstance(rel, str) or not rel.startswith("./"):
            raise ValueError(f"square_manifest asset {key!r} must be a relative './' path, got {rel!r}")
        p = resolve_confined_relpath(out_dir, rel[2:])
        if not p.is_file() or p.stat().st_size == 0:
            raise FileNotFoundError(f"Missing or empty staged square asset for {key!r}: {rel}")

    exp_man = json.loads((out_dir / "data" / "experiments.json").read_text(encoding="utf-8"))
    exps = exp_man.get("experiments") or []
    if not exps:
        raise ValueError("Staged data/experiments.json contains zero experiments")
    exp_ids = set()
    for exp in exps:
        exp_ids.add(exp["id"])
        rel = exp.get("splat_url")
        if not isinstance(rel, str) or not rel.startswith("./"):
            raise ValueError(f"Experiment {exp['id']!r} splat_url must be relative './', got {rel!r}")
        p = resolve_confined_relpath(out_dir, rel[2:])
        if not p.is_file() or p.stat().st_size == 0:
            raise FileNotFoundError(f"Missing or empty staged splat for {exp['id']!r}: {rel}")
    for key in ("default_exp", "baseline_exp"):
        val = exp_man.get(key)
        if val and val not in exp_ids:
            raise ValueError(f"experiments.json {key}={val!r} not in experiments {sorted(exp_ids)}")

    # Optionally stage standalone /walk/ PBR mini-game reusing ../vendor/ and ../square/
    sq_assets = sq_man.get("assets") or {}
    walk_staged = False
    explicit_game = game_dir is not None
    active_game_dir = game_dir if explicit_game else (auto_game_dir if auto_game_dir.is_dir() and "pbr_glb" in sq_assets else None)
    if active_game_dir is not None:
        required_sq = (
            "square/vilnius_50m_pbr.glb",
            "square/ground_50m.glb",
            "square/buildings_lod2_50m.glb",
            "square/pbr/pbr_lights.json",
        )
        for req_rel in required_sq:
            rp = resolve_confined_relpath(out_dir, req_rel)
            if not rp.is_file() or rp.stat().st_size == 0:
                raise FileNotFoundError(f"Cannot stage /walk/: missing required square asset {req_rel!r}")
        game_index = active_game_dir / "index.html"
        if not game_index.is_file():
            raise FileNotFoundError(f"Required game entry missing: {game_index}")
        g_html = game_index.read_text(encoding="utf-8")
        if g_html.count(GAME_STATIC_META_FALSE) != 1:
            raise ValueError(f"Expected exactly one {GAME_STATIC_META_FALSE!r} tag in {game_index}")
        if g_html.count(GAME_VENDOR_LOCAL) != 2:
            raise ValueError(f"Expected 2 vendored Three.js importmap entries ({GAME_VENDOR_LOCAL}) in {game_index}")
        g_static = g_html.replace(GAME_STATIC_META_FALSE, GAME_STATIC_META_TRUE, 1).replace(
            GAME_VENDOR_LOCAL, GAME_VENDOR_PARENT
        )
        walk_dir = out_dir / "walk"
        walk_dir.mkdir(parents=True, exist_ok=True)
        (walk_dir / "index.html").write_text(g_static, encoding="utf-8")
        for js_name in GAME_REQUIRED_JS:
            js_src = active_game_dir / js_name
            if not js_src.is_file():
                raise FileNotFoundError(f"Required game module missing: {js_src}")
            shutil.copy2(js_src, walk_dir / js_name)
        walk_staged = True

    return {
        "out_dir": str(out_dir),
        "asset_count": len(assets),
        "asset_bytes": total_bytes,
        "experiments": [e["id"] for e in exps],
        "default_exp": exp_man.get("default_exp"),
        "baseline_exp": exp_man.get("baseline_exp"),
        "walk_staged": walk_staged,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Pack and stage the 50m Walk-In Quality Lab for GitHub Pages.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_pack = sub.add_parser("pack", help="Build GDPR-redacted open release assets and SHA-256 catalog.")
    p_pack.add_argument("--square-config", type=Path, default=ROOT / "config" / "square_50m.json")
    p_pack.add_argument("--square-dir", type=Path, default=ROOT / "data" / "square_50m")
    p_pack.add_argument("--experiments-dir", type=Path, default=ROOT / "data" / "experiments")
    p_pack.add_argument("--out-release-dir", type=Path, required=True)
    p_pack.add_argument("--out-catalog", type=Path, default=ROOT / "config" / "published_lab_50m.json")
    p_pack.add_argument("--release-tag", default="lab-50m-v1")
    p_pack.add_argument("--repo", default="TheSpy/open-vilnius-3d")
    p_pack.add_argument("--cached-ccby-ortho", type=Path, default=None)
    p_pack.add_argument("--include-pbr", action="store_true", help="Bundle compact <8 MiB PBR GLB & ENU lights.")
    p_pack.add_argument("--max-pbr-glb-mb", type=float, default=8.0)

    p_stage = sub.add_parser("stage", help="Stage SHA-256-verified static site for GitHub Pages.")
    p_stage.add_argument("--viewer-dir", type=Path, default=ROOT / "viewer")
    p_stage.add_argument("--catalog", type=Path, default=ROOT / "config" / "published_lab_50m.json")
    p_stage.add_argument("--out", type=Path, required=True)
    p_stage.add_argument("--local-assets-dir", type=Path, default=None)
    p_stage.add_argument("--allowed-repo", default="TheSpy/open-vilnius-3d")
    p_stage.add_argument("--game-dir", type=Path, default=None)

    args = ap.parse_args(argv)
    if args.cmd == "pack":
        cat = pack_release_bundle(
            square_config_path=args.square_config,
            square_dir=args.square_dir,
            experiments_dir=args.experiments_dir,
            out_release_dir=args.out_release_dir,
            out_catalog_path=args.out_catalog,
            release_tag=args.release_tag,
            repo=args.repo,
            cached_ccby_ortho_png=args.cached_ccby_ortho,
            include_pbr=bool(args.include_pbr),
            max_pbr_glb_mb=float(args.max_pbr_glb_mb),
        )
        total_mb = sum(a["bytes"] for a in cat["assets"]) / 1_048_576
        print(
            f"Packed {len(cat['assets'])} release assets ({total_mb:.2f} MiB) "
            f"-> {args.out_release_dir} and catalog {args.out_catalog}; "
            f"redacted_splats={cat['redacted_splats_by_exp']}, include_pbr={bool(args.include_pbr)}"
        )
        return 0

    summary = stage_static_site(
        viewer_dir=args.viewer_dir,
        catalog_path=args.catalog,
        out_dir=args.out,
        local_assets_dir=args.local_assets_dir,
        allowed_repo=args.allowed_repo,
        game_dir=args.game_dir,
    )
    print(
        f"Staged static Pages site in {summary['out_dir']} "
        f"({summary['asset_count']} assets, {summary['asset_bytes'] / 1_048_576:.2f} MiB, "
        f"default={summary['default_exp']}, experiments={summary['experiments']}, walk_staged={summary['walk_staged']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
