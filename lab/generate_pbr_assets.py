#!/usr/bin/env python3
"""Generate 2K orthographic PBR facade textures, seamless cobblestone/roof maps, Nano Banana 3 props, and ENU streetlamps.

Uses `GEMINI_API_KEY` from `.env` (or environment):
  - `gemini-nano-banana-3` (default image model): 2K orthographic PBR facade sheets, 1-to-1 night-emissive
    window/lantern maps, seamless cobblestone/sidewalk/roof tiles, and isolated street prop cutouts
  - `gemini-3.8-flash`: structured 2D streetlamp/wall-lantern detection raycast through `cameras.json`
    onto `lidar_50m.ply` to produce exact metric ENU light coordinates (`pbr_lights.json`)
  - Deterministic NumPy/SciPy post-processing: tangent-space normal maps, glTF metallic-roughness maps
    (glossy glass & wet cobblestone puddles, matte plaster/masonry), clean black-masked emissive maps,
    and border-connected + interior-hole transparent PNG prop cutouts.
"""
from __future__ import annotations

import argparse
import base64
import concurrent.futures
import hashlib
import io
import json
import os
import shutil
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, sobel
from scipy.spatial import cKDTree

from lab import spz_io

ROOT = Path(__file__).resolve().parent.parent


def load_gemini_api_key(repo_root: Path = ROOT) -> str:
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if key:
        return key
    for candidate in (repo_root / ".env", Path.cwd() / ".env"):
        if candidate.is_file():
            for ln in candidate.read_text(encoding="utf-8").splitlines():
                s = ln.strip()
                if s.startswith("GEMINI_API_KEY="):
                    val = s.split("=", 1)[1].strip().strip('"').strip("'")
                    if val:
                        return val
    raise RuntimeError("GEMINI_API_KEY not found in environment or .env")


def call_gemini_rest(api_key: str, model: str, payload: dict[str, Any], *, timeout: int = 180) -> dict[str, Any]:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Gemini HTTP {exc.code} on {model}: {body[:500]}") from exc


def _b64_file(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def _extract_image_bytes(resp: dict[str, Any]) -> bytes:
    for cand in resp.get("candidates", []):
        for part in cand.get("content", {}).get("parts", []):
            inline = part.get("inlineData") or part.get("inline_data")
            if inline and inline.get("data"):
                return base64.b64decode(inline["data"])
    raise RuntimeError(f"No image bytes returned in Gemini response: {str(resp)[:400]}")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(256 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def depth_cache_hash_path(depth_path: Path) -> Path:
    return depth_path.with_suffix(depth_path.suffix + ".albedo_sha256")


def is_depth_cache_valid(albedo_path: Path, depth_path: Path) -> bool:
    """Return True only when depth_path exists, matches albedo dimensions, and matches albedo SHA-256."""
    if not albedo_path.is_file() or not depth_path.is_file():
        return False
    hash_path = depth_cache_hash_path(depth_path)
    if not hash_path.is_file():
        return False
    expected_sha = hash_path.read_text(encoding="utf-8").strip().lower()
    if expected_sha != _sha256_file(albedo_path):
        return False
    with Image.open(albedo_path) as alb_im, Image.open(depth_path) as dep_im:
        return alb_im.size == dep_im.size


def validate_and_align_depth_image(
    raw_depth_im: Image.Image,
    albedo_size: tuple[int, int],
    *,
    min_long_edge_px: int = 1800,
    max_aspect_rel_diff: float = 0.03,
) -> Image.Image:
    """Validate returned Gemini depth map resolution/aspect ratio and align exact pixel dimensions to albedo."""
    dw, dh = int(raw_depth_im.size[0]), int(raw_depth_im.size[1])
    aw, ah = int(albedo_size[0]), int(albedo_size[1])
    if dw <= 0 or dh <= 0 or aw <= 0 or ah <= 0:
        raise ValueError(f"Invalid image dimensions: depth={(dw, dh)}, albedo={(aw, ah)}")
    if max(dw, dh) < int(min_long_edge_px):
        raise ValueError(
            f"Generated depth map too small ({dw}x{dh} < {min_long_edge_px}px long edge); refusing low-res depth"
        )
    aspect_a = aw / float(ah)
    aspect_d = dw / float(dh)
    rel_diff = abs(aspect_d - aspect_a) / max(aspect_a, 1e-6)
    if rel_diff > float(max_aspect_rel_diff):
        raise ValueError(
            f"Depth map aspect ratio mismatch: depth={dw}x{dh} ({aspect_d:.4f}) vs "
            f"albedo={aw}x{ah} ({aspect_a:.4f}, diff={rel_diff:.2%} > {max_aspect_rel_diff:.1%})"
        )
    gray = raw_depth_im.convert("L")
    if gray.size != (aw, ah):
        gray = gray.resize((aw, ah), Image.Resampling.LANCZOS)
    return gray


def derive_pbr_maps(
    albedo_path: Path,
    *,
    out_normal: Path,
    out_mr: Path,
    emissive_raw_path: Path | None = None,
    out_emissive_clean: Path | None = None,
    depth_path: Path | None = None,
    kind: str = "facade",
    matte_rects_uv: list[tuple[float, float, float, float]] | None = None,
) -> None:
    """Derive +Y-up tangent-space normal map, glTF ORM map (R=AO, G=rough, B=metal), and clean night emissive."""
    im = Image.open(albedo_path).convert("RGB")
    rgb = np.asarray(im, dtype=np.float32) / 255.0
    lum = 0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2]

    depth_field: np.ndarray | None = None
    if depth_path is not None and depth_path.is_file():
        d_im = Image.open(depth_path).convert("L")
        if d_im.size != im.size:
            raise ValueError(
                f"Depth map dimensions {d_im.size} do not match albedo dimensions {im.size}: {depth_path}"
            )
        depth_field = np.asarray(d_im, dtype=np.float32) / 255.0

    # Tangent-space normal map: prefer architectural depth map when available (+ micro-grain from albedo)
    if depth_field is not None:
        d_smooth = gaussian_filter(depth_field, sigma=1.1)
        micro = lum - gaussian_filter(lum, sigma=3.0)
        height = 0.85 * d_smooth + 0.15 * np.clip(0.5 + micro * 1.4, 0.0, 1.0)
        strength = 5.4
    else:
        smooth = gaussian_filter(lum, sigma=1.2)
        detail = lum - gaussian_filter(lum, sigma=4.0)
        height = 0.65 * smooth + 0.35 * detail
        strength = {"facade": 2.6, "cobblestone": 4.2, "sidewalk": 2.0, "roof": 3.8}.get(kind, 2.5)

    gx = sobel(height, axis=1) * strength
    gy = sobel(height, axis=0) * strength
    # glTF / OpenGL / Blender tangent-space normal maps use +Y up; axis=0 grows downward so ny = +gy
    nx = -gx
    ny = gy
    nz = np.ones_like(nx)
    inv_len = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-8)
    nrm = np.stack([nx * inv_len * 0.5 + 0.5, ny * inv_len * 0.5 + 0.5, nz * inv_len * 0.5 + 0.5], axis=-1)
    Image.fromarray(np.clip(nrm * 255.0, 0, 255).astype(np.uint8)).save(out_normal, optimize=True)

    # Clean night-emissive mask (zero out dim ambient masonry so only lit windows/lanterns emit)
    em_glow = np.zeros_like(lum)
    if emissive_raw_path is not None and emissive_raw_path.is_file() and out_emissive_clean is not None:
        em_im = Image.open(emissive_raw_path).convert("RGB")
        if em_im.size != im.size:
            em_im = em_im.resize(im.size, Image.Resampling.LANCZOS)
        em_rgb = np.asarray(em_im, dtype=np.float32) / 255.0
        em_lum = 0.2126 * em_rgb[:, :, 0] + 0.7152 * em_rgb[:, :, 1] + 0.0722 * em_rgb[:, :, 2]
        warmth = np.clip(em_rgb[:, :, 0] - 0.55 * em_rgb[:, :, 2], 0.0, 1.0)
        gate = np.clip((em_lum - 0.16) / 0.20, 0.0, 1.0)
        warm_gate = np.clip((warmth - 0.08) / 0.15, 0.0, 1.0)
        mask = np.clip(gate * (0.45 + 0.55 * warm_gate), 0.0, 1.0)
        clean_em = np.clip(em_rgb * mask[:, :, None] * 1.15, 0.0, 1.0)
        em_glow = np.max(clean_em, axis=-1)
        Image.fromarray(np.clip(clean_em * 255.0, 0, 255).astype(np.uint8)).save(out_emissive_clean, optimize=True)

    # glTF ORM texture: R=Ambient Occlusion, G=Roughness, B=Metallic
    if kind == "cobblestone":
        # Wet Vilnius Old Town granite setts: glistening damp crowns (0.11..0.34), slightly rougher mortar (<=0.48),
        # with wrap-seamless organic puddle/dampness bands so sky & warm shop reflections shimmer naturally.
        grout_cav = np.maximum(0.0, gaussian_filter(lum, sigma=4.5, mode="wrap") - lum)
        puddle = gaussian_filter(lum, sigma=24.0, mode="wrap")
        p_lo, p_hi = float(np.percentile(puddle, 15)), float(np.percentile(puddle, 85))
        puddle_norm = np.clip((puddle - p_lo) / max(p_hi - p_lo, 1e-3), 0.0, 1.0)
        stone_rough = 0.11 + 0.14 * np.clip((lum - 0.16) / 0.42, 0.0, 1.0) + 0.09 * puddle_norm
        rough = np.clip(stone_rough + 0.55 * grout_cav, 0.10, 0.48)
        metal = np.full_like(rough, 0.04)
        ao = np.clip(1.0 - 1.45 * grout_cav, 0.38, 1.0)
    elif kind == "sidewalk":
        # Smooth rain-damp flamed Vilnius granite slabs: wrap-seamless silky specular reflection (0.14..0.34)
        grout_cav = np.maximum(0.0, gaussian_filter(lum, sigma=3.5, mode="wrap") - lum)
        damp_var = gaussian_filter(lum, sigma=28.0, mode="wrap")
        d_lo, d_hi = float(np.percentile(damp_var, 15)), float(np.percentile(damp_var, 85))
        damp_norm = np.clip((damp_var - d_lo) / max(d_hi - d_lo, 1e-3), 0.0, 1.0)
        rough = np.clip(0.14 + 0.11 * damp_norm + 0.07 * lum + 0.35 * grout_cav, 0.12, 0.42)
        metal = np.full_like(rough, 0.03)
        ao = np.clip(1.0 - 0.65 * grout_cav, 0.68, 1.0)
    elif kind == "roof":
        rough = np.clip(0.55 + 0.30 * lum, 0.48, 0.88)
        metal = np.full_like(rough, 0.06)
        tile_cav = np.maximum(0.0, gaussian_filter(lum, sigma=5.0) - lum)
        ao = np.clip(1.0 - 1.1 * tile_cav, 0.45, 1.0)
    else:
        dark_glass = np.clip((0.28 - lum) / 0.18, 0.0, 1.0) * (1.0 - np.clip(np.abs(rgb[:, :, 0] - rgb[:, :, 2]) * 2.0, 0.0, 1.0))
        if depth_field is not None:
            d_s = gaussian_filter(depth_field, sigma=1.0)
            # Multi-scale horizon cavity occlusion + deep recess darkening inside window reveals & archways
            cav_fine = np.maximum(0.0, gaussian_filter(d_s, sigma=5.0) - d_s)
            cav_wide = np.maximum(0.0, gaussian_filter(d_s, sigma=20.0) - d_s)
            recess = np.clip((0.52 - d_s) / 0.52, 0.0, 1.0)
            ao = np.clip(1.0 - 1.7 * cav_fine - 1.15 * cav_wide - 0.28 * recess, 0.24, 1.0)
            # Only treat deeply recessed pixels as glossy glass when backed by dark neutral glass or interior glow;
            # recessed stone thresholds, cobblestones, and shadowed masonry stay matte.
            glass_evidence = np.maximum(dark_glass, np.clip(em_glow * 1.6, 0.0, 1.0))
            deep_window = np.clip((0.28 - d_s) / 0.18, 0.0, 1.0) * glass_evidence
            glass_mask = np.maximum(np.maximum(np.clip(em_glow * 1.5, 0.0, 1.0), 0.85 * deep_window), 0.55 * dark_glass)
            stone_trim = np.clip((d_s - 0.72) / 0.22, 0.0, 1.0)
        else:
            ao = np.ones_like(lum)
            glass_mask = np.maximum(np.clip(em_glow * 1.5, 0.0, 1.0), 0.65 * dark_glass)
            stone_trim = None

        if matte_rects_uv:
            h_px, w_px = glass_mask.shape
            for u0, v0, u1, v1 in matte_rects_uv:
                x0 = max(0, min(w_px, int(round(min(u0, u1) * w_px))))
                x1 = max(0, min(w_px, int(round(max(u0, u1) * w_px))))
                y0 = max(0, min(h_px, int(round((1.0 - max(v0, v1)) * h_px))))
                y1 = max(0, min(h_px, int(round((1.0 - min(v0, v1)) * h_px))))
                glass_mask[y0:y1, x0:x1] = 0.0

        if stone_trim is not None:
            rough = np.clip(0.86 - 0.14 * stone_trim - 0.74 * glass_mask, 0.08, 0.92)
            metal = np.clip(0.02 + 0.09 * glass_mask, 0.02, 0.12)
        else:
            rough = np.clip(0.84 - 0.72 * glass_mask, 0.08, 0.90)
            metal = np.clip(0.02 + 0.08 * glass_mask, 0.02, 0.12)

    mr = np.stack([ao, rough, metal], axis=-1)
    Image.fromarray(np.clip(mr * 255.0, 0, 255).astype(np.uint8)).save(out_mr, optimize=True)


DEFAULT_IMAGE_MODEL = "gemini-nano-banana-3"


def generate_facade_pair(
    api_key: str,
    *,
    bldg_key: str,
    ref_images: list[Path],
    albedo_prompt: str,
    emissive_prompt: str,
    depth_prompt: str,
    out_dir: Path,
    image_model: str = DEFAULT_IMAGE_MODEL,
    reuse_albedo: Path | None = None,
    reuse_emissive: Path | None = None,
    matte_rects_uv: list[tuple[float, float, float, float]] | None = None,
) -> dict[str, str]:
    albedo_path = out_dir / f"{bldg_key}_albedo.png"
    emissive_raw = out_dir / f"{bldg_key}_emissive_raw.png"
    emissive_clean = out_dir / f"{bldg_key}_emissive.png"
    depth_path = out_dir / f"{bldg_key}_depth.png"
    normal_path = out_dir / f"{bldg_key}_normal.png"
    mr_path = out_dir / f"{bldg_key}_mr.png"

    if reuse_albedo is not None and reuse_albedo.is_file() and not albedo_path.is_file():
        shutil.copy2(reuse_albedo, albedo_path)
    if not albedo_path.is_file():
        existing_refs = [p for p in ref_images if p.is_file()]
        if not existing_refs:
            raise FileNotFoundError(f"No reference images available to generate {bldg_key}: {ref_images}")
        parts: list[dict[str, Any]] = [
            {"inlineData": {"mimeType": "image/jpeg", "data": _b64_file(p)}} for p in existing_refs
        ]
        parts.append({"text": albedo_prompt})
        resp = call_gemini_rest(
            api_key,
            image_model,
            {
                "contents": [{"role": "user", "parts": parts}],
                "generationConfig": {
                    "responseModalities": ["TEXT", "IMAGE"],
                    "imageConfig": {"aspectRatio": "16:9", "imageSize": "2K"},
                },
            },
        )
        albedo_path.write_bytes(_extract_image_bytes(resp))
        print(f"Generated {albedo_path.name} ({albedo_path.stat().st_size // 1024} KB)", flush=True)

    if reuse_emissive is not None and reuse_emissive.is_file() and not emissive_raw.is_file():
        shutil.copy2(reuse_emissive, emissive_raw)
    if not emissive_raw.is_file():
        resp2 = call_gemini_rest(
            api_key,
            image_model,
            {
                "contents": [
                    {
                        "role": "user",
                        "parts": [
                            {"inlineData": {"mimeType": "image/png", "data": _b64_file(albedo_path)}},
                            {"text": emissive_prompt},
                        ],
                    }
                ],
                "generationConfig": {
                    "responseModalities": ["IMAGE"],
                    "imageConfig": {"aspectRatio": "16:9", "imageSize": "2K"},
                },
            },
        )
        emissive_raw.write_bytes(_extract_image_bytes(resp2))
        print(f"Generated {emissive_raw.name} ({emissive_raw.stat().st_size // 1024} KB)", flush=True)

    if not is_depth_cache_valid(albedo_path, depth_path):
        resp3 = call_gemini_rest(
            api_key,
            image_model,
            {
                "contents": [
                    {
                        "role": "user",
                        "parts": [
                            {"inlineData": {"mimeType": "image/png", "data": _b64_file(albedo_path)}},
                            {"text": depth_prompt},
                        ],
                    }
                ],
                "generationConfig": {
                    "responseModalities": ["IMAGE"],
                    "imageConfig": {"aspectRatio": "16:9", "imageSize": "2K"},
                },
            },
        )
        with Image.open(albedo_path) as alb_im:
            alb_size = alb_im.size
        aligned_depth = validate_and_align_depth_image(
            Image.open(io.BytesIO(_extract_image_bytes(resp3))),
            alb_size,
        )
        aligned_depth.save(depth_path, optimize=True)
        depth_cache_hash_path(depth_path).write_text(_sha256_file(albedo_path) + "\n", encoding="utf-8")
        print(
            f"Generated {depth_path.name} ({aligned_depth.size[0]}x{aligned_depth.size[1]}, "
            f"{depth_path.stat().st_size // 1024} KB)",
            flush=True,
        )

    derive_pbr_maps(
        albedo_path,
        out_normal=normal_path,
        out_mr=mr_path,
        emissive_raw_path=emissive_raw,
        out_emissive_clean=emissive_clean,
        depth_path=depth_path,
        kind="facade",
        matte_rects_uv=matte_rects_uv,
    )
    return {
        "albedo": albedo_path.name,
        "emissive": emissive_clean.name,
        "depth": depth_path.name,
        "normal": normal_path.name,
        "mr": mr_path.name,
    }


def generate_tile_material(
    api_key: str,
    *,
    mat_key: str,
    kind: str,
    ref_image: Path | None,
    prompt: str,
    out_dir: Path,
    image_model: str = DEFAULT_IMAGE_MODEL,
) -> dict[str, str]:
    albedo_path = out_dir / f"{mat_key}_albedo.png"
    normal_path = out_dir / f"{mat_key}_normal.png"
    mr_path = out_dir / f"{mat_key}_mr.png"

    if not albedo_path.is_file():
        parts: list[dict[str, Any]] = []
        if ref_image is not None and ref_image.is_file():
            parts.append({"inlineData": {"mimeType": "image/jpeg", "data": _b64_file(ref_image)}})
        parts.append({"text": prompt})
        resp = call_gemini_rest(
            api_key,
            image_model,
            {
                "contents": [{"role": "user", "parts": parts}],
                "generationConfig": {
                    "responseModalities": ["IMAGE"],
                    "imageConfig": {"aspectRatio": "1:1", "imageSize": "2K"},
                },
            },
        )
        raw_tile = Image.open(io.BytesIO(_extract_image_bytes(resp))).convert("RGB")
        # Deepen sRGB albedo for rain-soaked Vilnius granite so bright overcast sky specular reflections pop cleanly
        if kind == "cobblestone":
            arr = np.asarray(raw_tile, dtype=np.float32) / 255.0
            arr = np.clip((arr ** 1.25) * 0.54, 0.0, 1.0)
            raw_tile = Image.fromarray(np.clip(arr * 255.0, 0, 255).astype(np.uint8))
        elif kind == "sidewalk":
            arr = np.asarray(raw_tile, dtype=np.float32) / 255.0
            arr = np.clip((arr ** 1.10) * 0.78, 0.0, 1.0)
            raw_tile = Image.fromarray(np.clip(arr * 255.0, 0, 255).astype(np.uint8))
        raw_tile.save(albedo_path, optimize=True)
        print(f"Generated {albedo_path.name} ({albedo_path.stat().st_size // 1024} KB)", flush=True)

    derive_pbr_maps(albedo_path, out_normal=normal_path, out_mr=mr_path, kind=kind)
    return {"albedo": albedo_path.name, "normal": normal_path.name, "mr": mr_path.name}


def clean_transparent_cutout(
    raw_bytes: bytes,
    out_png: Path,
    *,
    bg_tol: int = 28,
    remove_interior_white: bool = False,
    trim_transparent: bool = True,
) -> dict[str, Any]:
    """Ensure a prop cutout PNG has true RGBA transparency (preserving native alpha or keying white backdrop + holes)."""
    from scipy.ndimage import binary_dilation, distance_transform_edt, label as cc_label

    im = Image.open(io.BytesIO(raw_bytes)).convert("RGBA")
    arr = np.asarray(im, dtype=np.uint8).copy()
    alpha = arr[:, :, 3]
    transparent_frac = float(np.mean(alpha < 16))
    used_fallback_key = False

    if transparent_frac < 0.15:
        used_fallback_key = True
        rgb = arr[:, :, :3].astype(np.int16)
        corners = np.concatenate(
            [
                rgb[:8, :8].reshape(-1, 3),
                rgb[:8, -8:].reshape(-1, 3),
                rgb[-8:, :8].reshape(-1, 3),
                rgb[-8:, -8:].reshape(-1, 3),
            ],
            axis=0,
        )
        bg = np.median(corners, axis=0)
        dist = np.sqrt(np.sum((rgb - bg[None, None, :]) ** 2, axis=-1))
        cand_bg = dist <= float(bg_tol)
        lbl, _ = cc_label(cand_bg)
        border_labels = set(np.unique(np.concatenate([lbl[0, :], lbl[-1, :], lbl[:, 0], lbl[:, -1]]))) - {0}
        bg_mask = np.isin(lbl, list(border_labels))
        if remove_interior_white:
            # Punch out enclosed pure neutral-white holes inside iron scrollwork/bars while keeping warm cream plaques
            chroma = np.max(rgb, axis=-1) - np.min(rgb, axis=-1)
            pure_white_hole = (rgb[:, :, 0] > 235) & (rgb[:, :, 1] > 235) & (rgb[:, :, 2] > 235) & (chroma < 16)
            bg_mask = bg_mask | pure_white_hole
        fringe = binary_dilation(bg_mask, iterations=1) & (~bg_mask)
        # Keep fringe alpha below the 0.45 glTF MASK cutoff and bleed foreground RGB into transparent pixels
        # so mipmapping and WebP downscaling never create white halos around wrought iron or foliage.
        alpha = np.where(bg_mask, 0, np.where(fringe, 90, 255)).astype(np.uint8)
        fg_mask = alpha >= 128
        if np.any(fg_mask) and np.any(~fg_mask):
            _, nearest_idx = distance_transform_edt(~fg_mask, return_indices=True)
            arr[:, :, :3] = np.where(fg_mask[:, :, None], arr[:, :, :3], arr[nearest_idx[0], nearest_idx[1], :3])
        arr[:, :, 3] = alpha

    if trim_transparent:
        ys, xs = np.where(arr[:, :, 3] > 24)
        if len(ys) > 0 and len(xs) > 0:
            pad = 4
            y0, y1 = max(0, int(ys.min()) - pad), min(arr.shape[0], int(ys.max()) + pad + 1)
            x0, x1 = max(0, int(xs.min()) - pad), min(arr.shape[1], int(xs.max()) + pad + 1)
            arr = arr[y0:y1, x0:x1]

    transparent_frac = float(np.mean(arr[:, :, 3] < 16))
    Image.fromarray(arr, mode="RGBA").save(out_png, optimize=True)
    return {
        "file": out_png.name,
        "width": int(arr.shape[1]),
        "height": int(arr.shape[0]),
        "transparent_fraction": round(transparent_frac, 4),
        "fallback_key_used": used_fallback_key,
    }


def generate_transparent_prop(
    api_key: str,
    *,
    prop_key: str,
    prompt: str,
    out_dir: Path,
    image_model: str = DEFAULT_IMAGE_MODEL,
    remove_interior_white: bool = False,
) -> dict[str, Any]:
    out_png = out_dir / f"{prop_key}.png"
    raw_png = out_dir / f"{prop_key}_raw.png"
    if not raw_png.is_file():
        resp = call_gemini_rest(
            api_key,
            image_model,
            {
                "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                "generationConfig": {
                    "responseModalities": ["IMAGE"],
                    "imageConfig": {"aspectRatio": "1:1", "imageSize": "1K"},
                },
            },
        )
        raw_bytes = _extract_image_bytes(resp)
        raw_png.write_bytes(raw_bytes)
        print(f"Generated prop {prop_key} via {image_model} ({len(raw_bytes) // 1024} KB)", flush=True)
    else:
        raw_bytes = raw_png.read_bytes()
    return clean_transparent_cutout(raw_bytes, out_png, remove_interior_white=remove_interior_white)


def raycast_first_lidar_hit(
    origin: np.ndarray,
    ray_world: np.ndarray,
    tree: cKDTree,
    *,
    t_min: float = 2.5,
    t_max: float = 28.0,
    step_m: float = 0.20,
    hit_radius_m: float = 0.65,
) -> tuple[np.ndarray, float] | None:
    """March a camera ray and return `(hit_xyz, dist_m)` for the FIRST LiDAR surface intersection.

    Finds the first contiguous depth span where `dists <= hit_radius_m` and picks the local minimum
    within that first span, preventing a dense distant building wall from overriding a closer sparse
    streetlamp pole.
    """
    ray = np.asarray(ray_world, dtype=np.float64)
    norm = float(np.linalg.norm(ray))
    if norm <= 1e-12:
        return None
    ray = ray / norm
    orig = np.asarray(origin, dtype=np.float64)

    ts = np.arange(float(t_min), float(t_max) + 1e-6, float(step_m), dtype=np.float64)
    if len(ts) == 0:
        return None
    samples = orig[None, :] + ts[:, None] * ray[None, :]
    dists, _ = tree.query(samples, k=1)

    in_hit = np.where(dists <= float(hit_radius_m))[0]
    if len(in_hit) == 0:
        return None
    # Restrict to the first contiguous hit segment along the ray
    start = int(in_hit[0])
    end = start
    while end + 1 < len(dists) and dists[end + 1] <= float(hit_radius_m):
        end += 1
    best_i = start + int(np.argmin(dists[start : end + 1]))
    return samples[best_i], float(dists[best_i])


def _snap_light_position(category: str, pt: np.ndarray) -> list[float]:
    """Snap detected lights once onto curb (streetlamp) or facade wall (wall_lantern) for Blender + viewer parity."""
    px, py, pz = float(pt[0]), float(pt[1]), float(pt[2])
    if category == "streetlamp":
        if -5.5 <= px <= 3.5:
            px = 3.72 if px >= -1.0 else -5.75
        py = min(max(py, 4.0), 5.8)
    else:
        px = -8.05 if px < 0.0 else 5.45
        py = min(max(py, 3.2), 5.2)
    return [round(px, 2), round(py, 2), round(pz, 2)]


def extract_and_raycast_lights(
    api_key: str,
    *,
    square_dir: Path,
    out_json: Path,
) -> list[dict[str, Any]]:
    """Detect streetlamps & wall lanterns across 5 frames via gemini-3.8-flash and raycast onto 2025 LiDAR."""
    cams = json.loads((square_dir / "cameras.json").read_text(encoding="utf-8"))
    frames = cams["frames"]
    fx, fy, cx, cy = float(cams["fx"]), float(cams["fy"]), float(cams["cx"]), float(cams["cy"])
    w_img, h_img = float(cams["width"]), float(cams["height"])

    pc = spz_io.read_pointcloud_ply(square_dir / "lidar_50m.ply")
    lidar_xyz = pc["positions"] if isinstance(pc, dict) else pc[0]
    tree = cKDTree(lidar_xyz)

    sample_indices = [10, 35, 60, 86, 104]
    raw_cache = out_json.with_name("pbr_lights_raw_detections.json")

    def _detect_one(fidx: int) -> tuple[int, list[dict[str, Any]]]:
        fr = frames[fidx]
        img_path = square_dir / "images" / fr["name"]
        resp = call_gemini_rest(
            api_key,
            "gemini-3.8-flash",
            {
                "contents": [
                    {
                        "role": "user",
                        "parts": [
                            {"inlineData": {"mimeType": "image/jpeg", "data": _b64_file(img_path)}},
                            {
                                "text": (
                                    "Detect ONLY street light fixtures in this Vilnius Old Town street image: "
                                    "pole-mounted streetlamps (`streetlamp`) and building-mounted warm lanterns (`wall_lantern`). "
                                    "Return JSON list of objects with keys `category` (`streetlamp`|`wall_lantern`), "
                                    "`label`, and `box_2d` ([ymin, xmin, ymax, xmax] normalized 0..1000 focused tightly on the glowing lamp head)."
                                )
                            },
                        ],
                    }
                ],
                "generationConfig": {"responseMimeType": "application/json"},
            },
        )
        txt = resp["candidates"][0]["content"]["parts"][0]["text"]
        parsed = json.loads(txt)
        items = parsed.get("objects", parsed) if isinstance(parsed, dict) else parsed
        return fidx, items if isinstance(items, list) else []

    if raw_cache.is_file():
        cached = json.loads(raw_cache.read_text(encoding="utf-8"))
        results = [(int(item["frame_index"]), item["detections"]) for item in cached]
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=5) as ex:
            results = list(ex.map(_detect_one, sample_indices))
        raw_cache.write_text(
            json.dumps([{"frame_index": fi, "detections": dets} for fi, dets in results], indent=2) + "\n",
            encoding="utf-8",
        )

    raw_hits: list[dict[str, Any]] = []
    for fidx, items in results:
        fr = frames[fidx]
        origin = np.array(fr["position_enu"], dtype=np.float64)
        c2w = np.array(fr["c2w_4x4"], dtype=np.float64)
        rot = c2w[:3, :3]
        for it in items:
            box = it.get("box_2d")
            if not isinstance(box, list) or len(box) != 4:
                continue
            ymin, xmin, ymax, xmax = [float(v) for v in box]
            u = 0.5 * (xmin + xmax) * 0.001 * w_img
            v = 0.5 * (ymin + ymax) * 0.001 * h_img
            ray_cam = np.array([(u - cx) / fx, (v - cy) / fy, 1.0], dtype=np.float64)
            ray_world = rot @ ray_cam
            hit = raycast_first_lidar_hit(origin, ray_world, tree)
            if hit is None:
                continue
            pt, dist_m = hit
            if not (-10.5 <= pt[0] <= 7.5 and 1.8 <= pt[1] <= 8.5 and -25.0 <= pt[2] <= 24.0):
                continue
            cat = str(it.get("category") or "streetlamp")
            raw_hits.append(
                {
                    "category": cat,
                    "label": str(it.get("label") or cat),
                    "source_frame": fr["name"],
                    "position_enu": _snap_light_position(cat, pt),
                    "lidar_dist_m": round(dist_m, 2),
                }
            )

    # Deduplicate nearby hits within 2.4m (same lamp seen across multiple frames)
    clustered: list[dict[str, Any]] = []
    for h in raw_hits:
        p = np.array(h["position_enu"], dtype=np.float64)
        merged = False
        for c in clustered:
            cp = np.array(c["position_enu"], dtype=np.float64)
            if c["category"] == h["category"] and float(np.linalg.norm(p - cp)) < 2.4:
                merged = True
                break
        if not merged:
            clustered.append(h)

    detected_count = len(clustered)
    poles = [c for c in clustered if c["category"] == "streetlamp"]
    cadence_added = 0
    if len(poles) < 4:
        for z_pos in (-18.0, -6.0, 6.0, 18.0):
            if not any(abs(c["position_enu"][2] - z_pos) < 4.5 and c["position_enu"][0] > 0 for c in poles):
                clustered.append(
                    {
                        "category": "streetlamp",
                        "label": "Vilniaus g. cast-iron streetlamp (regular cadence)",
                        "source_frame": "cadence_fill",
                        "position_enu": [3.72, 5.2, float(z_pos)],
                        "lidar_dist_m": None,
                    }
                )
                cadence_added += 1

    out_json.write_text(
        json.dumps(
            {
                "coord_frame": "enu_yup_rhs",
                "detected_count": detected_count,
                "cadence_fill_count": cadence_added,
                "lights": clustered,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    print(
        f"Extracted {len(raw_hits)} raw lamp hits -> {detected_count} detected + {cadence_added} cadence_fill "
        f"= {len(clustered)} ENU lights ({out_json.name})",
        flush=True,
    )
    return clustered


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate 2K PBR facades, cobblestone/roof textures, and ENU streetlamps via Gemini API.")
    ap.add_argument("--square-dir", type=Path, default=ROOT / "data" / "square_50m")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data" / "square_50m" / "pbr")
    ap.add_argument("--reuse-pinavija-dir", type=Path, default=None)
    args = ap.parse_args()

    api_key = load_gemini_api_key()
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    img_dir = args.square_dir / "images"
    extra_dir = args.square_dir / "ref_extra"

    def _ref_list(*candidates: Path) -> list[Path]:
        missing = [p for p in candidates if not p.is_file()]
        if missing:
            print(f"Note: optional reference frame(s) not present locally: {[m.name for m in missing]}", flush=True)
        return list(candidates)

    emissive_base_prompt = (
        "Create a 1-to-1 pixel-aligned NIGHT EMISSIVE texture map matching this exact orthographic building facade layout. "
        "Make all solid stone walls, plaster, roofs, awnings, solid doors, and frames pure pitch black (#000000). "
        "Make ONLY ground-floor restaurant/shopfront glass windows, entrance wall lanterns, holiday string lights, and "
        "roughly half of the upper-floor apartment windows glow with realistic warm amber/tungsten interior light. "
        "Exact pixel alignment is mandatory — do not move or resize any window or edge."
    )

    depth_base_prompt = (
        "Create a strictly 1-to-1 pixel-aligned grayscale ARCHITECTURAL DEPTH / HEIGHT MAP for 3D mesh displacement "
        "and normal-map generation matching this exact orthographic building facade. "
        "Exact pixel registration is mandatory — do not move, resize, or shift any window, door, cornice, or pilaster. "
        "Encode ONLY true geometric surface depth as clean grayscale (zero lighting, zero cast shadows, zero paint contrast): "
        "BRIGHT WHITE (#E8E8E8-#FFFFFF) for outward-protruding rusticated stone pilasters, window sills, classical triangular "
        "pediments, cornices, string courses, and stone block faces; "
        "MID-LIGHT GREY (#9A9A9A-#B6B6B6) for the flat main plaster/stucco facade wall; "
        "MID-DARK GREY (#4A4A4A-#707070) for recessed window frames, mullions, masonry mortar grooves, and wooden door panels; "
        "NEAR-BLACK (#000000-#242424) for deeply recessed shopfront & apartment window glass panes, recessed doorways, and "
        "deep courtyard archway tunnel openings. Fill the entire frame tightly wall-to-wall."
    )

    facade_jobs = [
        {
            "bldg_key": "bldg_1_west_pinavija",
            "building_index": 1,
            "ref_images": _ref_list(img_dir / "frame_0000.jpg", img_dir / "frame_0010.jpg", img_dir / "frame_0030.jpg", img_dir / "frame_0048.jpg"),
            "reuse_albedo": (args.reuse_pinavija_dir / "pinavija_ortho_albedo_2k.png") if args.reuse_pinavija_dir else None,
            "reuse_emissive": (args.reuse_pinavija_dir / "pinavija_ortho_emissive_2k.png") if args.reuse_pinavija_dir else None,
            "albedo_prompt": (
                "Convert the right-hand historic Vilnius Old Town building facade (Vilniaus g. 21) shown across these four photos "
                "into ONE perfectly flat, front-facing ORTHOGRAPHIC 2D architectural facade texture sheet for 3D UV mapping. "
                "Follow the EXACT real left-to-right ground-floor layout seen in the video (left = South, right = North): "
                "LEFT 42%: boutique shopfront with 3 large rectangular dark-framed glass display windows (warm interior glow, NO arched windows), "
                "central tall glass-and-brass entrance doorway with a warm yellow hanging wall lantern above it, cream horizontally-rusticated banded stone piers, "
                "and a dark reddish-brown/burgundy rough stone base plinth with small basement vents. "
                "CENTER 12% (43% to 55% from left): recessed light grey-blue paneled double wooden entrance door with tall glass transom, "
                "crowned by a crisp triangular classical pediment. "
                "RIGHT 45% (55% to 100% from left): 'PINAVIJA' bakery with 3 large rectangular dark-framed display windows (cozy warm pastry displays "
                "and hanging evergreen Christmas wreaths inside the glass), central double wooden bakery door, classic warm wall coach lanterns on the beige "
                "banded piers, rough grey-brown stone plinth, small crisp white-and-black house number '21' near the upper right ground-floor corner, "
                "and a slim straight horizontal red fabric valance strip reading 'PINAVIJA' above the bakery windows (no perspective protrusion). "
                "UPPER FLOORS spanning continuously across 100% of width: 2nd floor with heavy rough-cut dark-grey granite rusticated pilasters framing "
                "tall wide multi-pane rectangular windows; 3rd floor in warm ochre-beige neoclassical plaster with fluted pilasters, circular frieze medallions, "
                "tall windows, and top cornice. Strictly 0-degree horizontal/vertical lines, shadow-free overcast diffuse PBR albedo, completely remove all "
                "sidewalk planters, chalkboard signs, pedestrians, sidewalk, road, and sky, filling the entire frame tightly wall-to-wall flush to bottom edge."
            ),
            "emissive_prompt": emissive_base_prompt,
        },
        {
            "bldg_key": "bldg_2_west_archway_daantonio",
            "building_index": 2,
            "ref_images": _ref_list(
                img_dir / "frame_0065.jpg",
                img_dir / "frame_0076.jpg",
                img_dir / "frame_0088.jpg",
                img_dir / "frame_0106.jpg",
                extra_dir / "t_205.jpg",
            ),
            "matte_rects_uv": [(0.49, 0.0, 0.66, 0.36)],
            "albedo_prompt": (
                "Fuse the ENTIRE 3-story right-hand historic Vilnius Old Town building facade (Vilniaus g. 23, ~29 m wide x 15 m tall) shown across these "
                "five photos into ONE seamless, continuous, front-facing ORTHOGRAPHIC 2D architectural facade texture sheet for 3D UV mapping. "
                "Preserve the EXACT real left-to-right architectural order (left = South, right = North) with unified warm sandy-beige plaster, "
                "distinctive rough-pebbled / vermiculated rusticated sandstone ground-floor piers, and continuous 2nd and 3rd story classical windows with "
                "ornate carved triangular pediments and top dentil cornice across 100% of the width (ZERO vertical seam breaks!). "
                "LEFT 50% (0% to 50% from left = DA ANTONIO Ristorante): ground floor has a centered classical sandstone entrance portico with triangular "
                "pediment reading 'DA ANTONIO' and twin stone columns, flanked on both sides by 4 tall dark-bronze framed restaurant display windows "
                "(warm dark cozy dining interiors, subtle thin straight black valance strip reading 'DA ANTONIO' in crisp gold lettering — no projecting awning flaps), "
                "and delicate cascading warm fairy-light curtains below the 2nd-floor window sills. "
                "CENTER-RIGHT (51.5% to 63.5% from left, centered strictly at 57.4% from left = Vilniaus g. 23 Courtyard Archway): ground floor has a wide "
                "segmental / basket-handle pale limestone carriage archway rising from the very bottom edge to 29% of image height, topped by a carved "
                "circular stone medallion above the keystone and ONE small crisp white house number plaque '23' on its upper-right spandrel (NO '#' sign and NO '25' plaque!). "
                "COMPLETELY REMOVE the white Ford van, red-white traffic barrier, planters, people, poles, road, and sky — show a clean empty dark-shadowed "
                "archway opening flush to the bottom edge (ZERO grey strip or sidewalk at the bottom!). On the 2nd floor directly above the arch, show tall "
                "French balcony doors with ornate dark wrought-iron railing. "
                "RIGHT 36% (64% to 100% from left = North Boutiques): same continuous sandy-beige vermiculated rusticated stone piers with 3 tall clean "
                "dark-bronze framed boutique display windows (warm bright boutique interiors, hanging evergreen Christmas wreath in the glass nearest the arch, "
                "ZERO awnings and ZERO 'DA ANTONIO' signs!). Strictly 0-degree horizontal/vertical lines, even overcast diffuse PBR albedo, filling the entire frame wall-to-wall."
            ),
            "emissive_prompt": emissive_base_prompt,
        },
        {
            "bldg_key": "bldg_3_east_north",
            "building_index": 3,
            "ref_images": _ref_list(img_dir / "frame_0000.jpg", img_dir / "frame_0010.jpg", img_dir / "frame_0030.jpg", img_dir / "frame_0048.jpg"),
            "albedo_prompt": (
                "Convert the LEFT-HAND historic Vilnius Old Town building facade (Vilniaus g. 16, 'Černomorka' building) visible on the left side of these "
                "four photos into a perfectly flat, front-facing ORTHOGRAPHIC 2D architectural facade texture sheet for 3D UV mapping. "
                "Match its REAL distinctive 3-tier historic appearance accurately: "
                "GROUND FLOOR (bottom 33%): soft dusty blush-pink / pale salmon horizontally-grooved rusticated plaster wall, tall dark-framed rectangular "
                "restaurant display windows topped by slim straight dark-charcoal canopy fascia trim reading 'Černomorka' in subtle light script, and a "
                "recessed dark-grey double entrance doorway framed by a stepped light-grey keystone stone architrave, grounded on a low pale grey stone plinth. "
                "SECOND FLOOR (middle 33%): warm muted ochre-yellow historic plaster walls divided by vertical light-grey rusticated stone pilasters/quoins, "
                "tall dark-framed 2-pane rectangular windows with carved decorative stone frieze panels under each sill, and a clean moulded cornice above. "
                "ATTIC MANSARD (top 34%): steep weathered dark brown-grey standing-seam metal mansard roof slope punctuated by neat dark-framed attic dormer windows. "
                "Strictly 0-degree horizontal/vertical lines, remove all perspective skew, streetlamps, black trash bins, planters, pedestrians, sidewalk, road, and sky. "
                "Even shadow-free overcast diffuse PBR albedo lighting, filling the entire frame tightly wall-to-wall."
            ),
            "emissive_prompt": emissive_base_prompt,
        },
        {
            "bldg_key": "bldg_0_east_mid",
            "building_index": 0,
            "ref_images": _ref_list(
                img_dir / "frame_0048.jpg",
                img_dir / "frame_0065.jpg",
                img_dir / "frame_0076.jpg",
                img_dir / "frame_0088.jpg",
                img_dir / "frame_0106.jpg",
            ),
            "albedo_prompt": (
                "Convert the LEFT-HAND reconstructed Vilnius Old Town building facade (Vilniaus g. 18, the pale cream-stone building with contemporary "
                "balconies visible along the left side of these five photos) into ONE perfectly flat, front-facing ORTHOGRAPHIC 2D architectural facade "
                "texture sheet for 3D UV mapping. Follow the REAL left-to-right layout (left = North, right = South): "
                "LEFT 18% (north end): smooth pale warm-ivory / travertine limestone panel pier with a small crisp white 'Vilniaus g. 18' street sign, "
                "next to a wide tall rectangular recessed drive-through/entry portal with dark wrought-iron gate visible inside (as seen on the left of frame_0076). "
                "MAIN 82% (southward): clean smooth pale warm-ivory / cream travertine limestone facade cladding panels with crisp rectilinear ashlar seams; "
                "ground floor has large contemporary floor-to-ceiling dark-anthracite metal-framed restaurant and bar windows (warm glowing dark interiors, "
                "delicate golden Christmas fairy lights inside windows, clean modern rectilinear black mullions — NOT old Parisian paneled wooden cafe doors!); "
                "2nd and 3rd floors have tall clean contemporary grey-green/anthracite framed multi-pane windows and flat minimalist French balcony railings "
                "(NO classical pediments, NO ornate historic stone moldings, NO protruding perspective balcony slabs since 3D balconies attach separately); "
                "clean simple modern pale cornice band at top. Strictly 0-degree horizontal/vertical lines, remove streetlamps, planters, pedestrians, road, and sky. "
                "Even overcast diffuse PBR albedo, filling the entire frame tightly wall-to-wall flush to the bottom edge."
            ),
            "emissive_prompt": emissive_base_prompt,
        },
        {
            "bldg_key": "bldg_4_east_south",
            "building_index": 4,
            "ref_images": _ref_list(
                extra_dir / "t_209.jpg",
                extra_dir / "t_214.jpg",
                img_dir / "frame_0106.jpg",
            ),
            "albedo_prompt": (
                "Convert ONLY the LEFT-HAND pale cream-ivory limestone contemporary Old Town building facade (Vilniaus g. 18 South / 'Dvaras' restaurant "
                "section visible on the LEFT side of these photos — IGNORE the ornate grey neoclassical palace on the right side of the street!) into a "
                "perfectly flat, front-facing ORTHOGRAPHIC 2D architectural facade texture sheet for 3D UV mapping. "
                "Match the seamless architectural continuation of the left-hand pale warm-ivory / cream travertine limestone panel cladding building: "
                "ground floor features large contemporary floor-to-ceiling dark-anthracite metal-framed restaurant and shopfront windows ('DVARAS' style "
                "with cozy warm glowing restaurant interiors and clean dark transom bars) between smooth pale cream limestone piers; "
                "2nd and 3rd floors feature matching tall clean modern dark-grey framed residential windows, subtle rectilinear limestone cladding seams, "
                "and sleek thin dark-iron French railings (NO classical triangular pediments, NO grey neoclassical rustication, NO protruding perspective slabs). "
                "Strictly 0-degree horizontal/vertical lines, remove all streetlamps, cars, planters, pedestrians, road, and sky. "
                "Even overcast diffuse PBR albedo matching Vilniaus g. 18 seamlessly, filling the entire frame tightly wall-to-wall flush to the bottom edge."
            ),
            "emissive_prompt": emissive_base_prompt,
        },
    ]

    tile_jobs = [
        {
            "mat_key": "ground_cobblestone",
            "kind": "cobblestone",
            "ref_image": img_dir / "frame_0076.jpg",
            "prompt": (
                "Create a strictly top-down (90-degree orthographic) SEAMLESS TILEABLE 2K PBR albedo texture of real Vilnius Old Town wet dark charcoal-grey "
                "granite cobblestone street setts matching the authentic wet granite carriageway in this photo. "
                "Use realistic irregular hand-cut rectangular granite setts laid in slightly uneven running courses with natural mineral variation "
                "(deep wet charcoal, slate grey, occasional subtle brownish-grey quartz granite tones, chipped organic edges, tight dark wet mortar joints) — "
                "NOT uniform identical cartoon squares. Uniform shadow-free overcast diffuse albedo lighting, zero perspective tilt, zero white stripes/curbs/people, "
                "seamlessly wrapping on all 4 edges."
            ),
        },
        {
            "mat_key": "ground_sidewalk",
            "kind": "sidewalk",
            "ref_image": img_dir / "frame_0010.jpg",
            "prompt": (
                "Create a strictly top-down (90-degree orthographic) SEAMLESS TILEABLE 2K PBR albedo texture of real Vilnius Old Town rain-damp smooth flamed "
                "grey natural granite sidewalk slabs matching the wide glistening grey granite pedestrian pavement visible on the right of this photo. "
                "Large-format rectangular grey granite slabs (about 3x4 large slabs across the entire image) with natural fine crystalline salt-and-pepper "
                "granite speckling, subtle natural slab-to-slab grey tone variation, and VERY FINE, low-contrast hairline joints (NO thick dark black tile borders, "
                "NO brick-wall grid lines). Even shadow-free diffuse overcast PBR albedo, zero perspective tilt, zero planters/people/curbs, seamlessly wrapping on all 4 edges."
            ),
        },
        {
            "mat_key": "roof_terracotta",
            "kind": "roof",
            "ref_image": None,
            "prompt": (
                "Create a strictly top-down (90-degree orthographic) SEAMLESS TILEABLE 2K PBR albedo texture of historic "
                "Vilnius Old Town weathered terracotta orange-red clay roof tiles with subtle winter dampness and moss variation. "
                "Even diffuse shadow-free lighting, crisp tile rows, seamlessly wrapping on all 4 edges."
            ),
        },
    ]

    prop_jobs = [
        {
            "prop_key": "prop_hanging_sign",
            "remove_interior_white": True,
            "prompt": (
                "Generate an isolated front-facing orthographic 2D cutout sprite of a historic Vilnius Old Town black "
                "wrought-iron hanging café blade sign with an ornate scroll bracket on the left and a warm vintage cream "
                "oval signboard plaque with subtle brass trim reading 'KAVINĖ / VILNIUS • OLD TOWN'. Isolated on a pure "
                "solid flat bright-white (#FFFFFF) background with crisp silhouette edges, zero cast shadows, zero wall."
            ),
        },
        {
            "prop_key": "prop_christmas_planter",
            "remove_interior_white": False,
            "prompt": (
                "Generate an isolated front-facing orthographic 2D cutout sprite of a Vilnius Old Town winter street "
                "miniature spruce/conifer shrub decorated with tiny warm golden fairy lights and red berries inside a sleek "
                "matte dark-charcoal rectangular sidewalk planter box. Isolated on a pure solid flat bright-white (#FFFFFF) "
                "background with crisp clean silhouette edges, zero floor shadows, zero background objects."
            ),
        },
        {
            "prop_key": "prop_balcony_railing",
            "remove_interior_white": True,
            "prompt": (
                "Generate an isolated strictly front-facing orthographic 2D cutout sprite of a historic European Old Town "
                "black wrought-iron balcony balustrade railing (horizontal rectangular railing panel with classical vertical "
                "bars, subtle iron scrollwork, and delicate warm-white winter fairy-light strands along the top rail). "
                "Isolated on a pure solid flat bright-white (#FFFFFF) background, strictly 0-degree level, crisp edges, "
                "zero shadows, zero wall behind it."
            ),
        },
    ]

    manifest: dict[str, Any] = {"facades": {}, "materials": {}, "props": {}, "lights_file": "pbr_lights.json"}
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        f_futs = {
            pool.submit(
                generate_facade_pair,
                api_key,
                bldg_key=j["bldg_key"],
                ref_images=j["ref_images"],
                albedo_prompt=j["albedo_prompt"],
                emissive_prompt=j["emissive_prompt"],
                depth_prompt=depth_base_prompt,
                out_dir=out_dir,
                reuse_albedo=j.get("reuse_albedo"),
                reuse_emissive=j.get("reuse_emissive"),
                matte_rects_uv=j.get("matte_rects_uv"),
            ): j
            for j in facade_jobs
        }
        t_futs = {
            pool.submit(
                generate_tile_material,
                api_key,
                mat_key=j["mat_key"],
                kind=j["kind"],
                ref_image=j["ref_image"],
                prompt=j["prompt"],
                out_dir=out_dir,
            ): j
            for j in tile_jobs
        }
        p_futs = {
            pool.submit(
                generate_transparent_prop,
                api_key,
                prop_key=j["prop_key"],
                prompt=j["prompt"],
                out_dir=out_dir,
                remove_interior_white=bool(j.get("remove_interior_white", False)),
            ): j
            for j in prop_jobs
        }
        l_fut = pool.submit(extract_and_raycast_lights, api_key, square_dir=args.square_dir, out_json=out_dir / "pbr_lights.json")

        for fut, j in f_futs.items():
            manifest["facades"][str(j["building_index"])] = {"key": j["bldg_key"], **fut.result()}
        for fut, j in t_futs.items():
            manifest["materials"][j["mat_key"]] = fut.result()
        for fut, j in p_futs.items():
            manifest["props"][j["prop_key"]] = fut.result()
        lights = l_fut.result()
        manifest["lights_count"] = len(lights)

    (out_dir / "pbr_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"All PBR assets generated cleanly -> {out_dir / 'pbr_manifest.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
