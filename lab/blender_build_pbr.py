#!/usr/bin/env python3
"""Headless Blender 5.3+ builder: turns 50m LiDAR ground + LoD2.2 buildings + Gemini/Nano Banana 3 PBR maps
into a physically displaced, <6 MiB metric `enu_yup_rhs` PBR glTF (`vilnius_50m_pbr.glb`) + full-2K `.blend`.

Features:
  - Exact 2025 NŽT LiDAR `ground_50m.glb` + LoD2.2 `buildings_lod2_50m.glb` coordinates (`enu_yup_rhs`).
  - Axis-aligned `bmesh.ops.bisect_plane` grid subdivision on welded street-facing walls + physical 3D vertex
    displacement from 1-to-1 pixel-aligned 2K architectural depth maps (-28 cm recessed windows/archway,
    +12 cm projecting stone pilasters, sills, pediments, and cornices) with pinned corner/roof seams.
  - Official glTF 2.0 ORM textures (`R=AO` cavity occlusion wired via `glTF Material Output`, `G=Roughness`,
    `B=Metallic`) + depth-derived `+Y`-up normal maps.
  - Physical 3D Pinavija & Da Antonio awnings, projecting 2nd-floor stone balconies with Nano Banana 3
    wrought-iron railings, solid 3D rectangular planter boxes with spruce foliage, hanging café blade signs,
    and generator-snapped cast-iron streetlamps.
  - Full-2K textures packed into `.blend`, crisp 1600px/1024px WebP textures packed into `.glb` with a
    fail-closed `--max-glb-mb 6.0` size budget check.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

try:
    import bmesh
    import bpy
except ImportError:  # Allows offline unit tests to import pure-Python validators without Blender
    bmesh = None  # type: ignore[assignment]
    bpy = None  # type: ignore[assignment]


ARCH23_SPEC: dict[str, float] = {
    "z_center": 9.69,
    "half_w": 1.62,
    "y_spring": 3.42,
    "ry": 0.56,
    "collar_w": 0.24,
    "tunnel_depth": 6.80,
    "courtyard_depth": 4.65,
    "courtyard_half_w": 3.85,
    "courtyard_height": 11.4,
}


def point_inside_arch23_opening(
    z_g: float,
    y_g: float,
    spec: dict[str, float] = ARCH23_SPEC,
    *,
    margin_m: float = 0.0,
) -> bool:
    """Return True if ENU `(z_g, y_g)` lies inside the Vilniaus g. 23 arched courtyard passage opening."""
    hw = float(spec["half_w"]) - float(margin_m)
    ry = float(spec["ry"]) - float(margin_m)
    if hw <= 1e-4 or ry <= 1e-4 or y_g < -1.0:
        return False
    dz = abs(float(z_g) - float(spec["z_center"]))
    if dz >= hw:
        return False
    ys = float(spec["y_spring"])
    if y_g <= ys:
        return True
    dy = float(y_g) - ys
    return ((dz / hw) ** 2 + (dy / ry) ** 2) < 1.0


def arch23_rim_clearance(
    z_g: float,
    y_g: float,
    spec: dict[str, float] = ARCH23_SPEC,
) -> float:
    """Approximate outward clearance (m) from the Vilniaus g. 23 arch perimeter (0.0 inside)."""
    if point_inside_arch23_opening(z_g, y_g, spec):
        return 0.0
    dz = abs(float(z_g) - float(spec["z_center"]))
    hw = float(spec["half_w"])
    ys = float(spec["y_spring"])
    ry = float(spec["ry"])
    if y_g <= ys:
        return max(0.0, dz - hw)
    r_norm = math.hypot(dz / max(hw, 1e-4), (float(y_g) - ys) / max(ry, 1e-4))
    return max(0.0, (r_norm - 1.0) * 0.5 * (hw + ry))


def build_ground_height_sampler(
    ground_pts_enu: np.ndarray,
    *,
    fallback_y: float = 0.14,
    k_nearest: int = 4,
):
    """Build a fast IDW ground-height sampler `(x_g, z_g) -> y_g` from ENU ground vertices `(N, 3)`."""
    pts = np.asarray(ground_pts_enu, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) == 0:
        return lambda _x, _z: float(fallback_y)
    xs = pts[:, 0]
    ys = pts[:, 1]
    zs = pts[:, 2]
    k = max(1, min(int(k_nearest), len(pts)))

    def sample(x_g: float, z_g: float) -> float:
        d2 = (xs - float(x_g)) ** 2 + (zs - float(z_g)) ** 2
        if k == 1:
            return float(ys[int(np.argmin(d2))])
        idx = np.argpartition(d2, k - 1)[:k]
        d_sel = np.sqrt(d2[idx])
        if float(d_sel.min()) < 1e-6:
            return float(ys[idx[int(np.argmin(d_sel))]])
        w = 1.0 / (d_sel + 0.04)
        return float(np.sum(w * ys[idx]) / np.sum(w))

    return sample


def sample_curb_profile(
    sample_y,
    x_curb: float,
    *,
    z_min: float = -25.0,
    z_max: float = 25.0,
    step_m: float = 1.0,
    top_offset_m: float = 0.09,
    bottom_depth_m: float = 0.12,
) -> list[tuple[float, float, float]]:
    """Sample `(z, y_bot, y_top)` vertices for a terrain-following granite curb ribbon along `x_curb`."""
    n_seg = max(1, int(round((float(z_max) - float(z_min)) / max(float(step_m), 0.25))))
    zs = np.linspace(float(z_min), float(z_max), n_seg + 1)
    profile: list[tuple[float, float, float]] = []
    for z in zs:
        zg = float(z)
        yg = float(sample_y(x_curb, zg))
        profile.append((zg, yg - float(bottom_depth_m), yg + float(top_offset_m)))
    return profile


def compute_streetlamp_vertical_layout(
    ground_y: float,
    target_globe_y: float,
    *,
    embed_m: float = 0.02,
    globe_offset_m: float = 0.14,
    min_pole_h: float = 3.6,
    max_pole_h: float = 5.8,
) -> tuple[float, float, float]:
    """Return `(lamp_base_y, pole_h, globe_y)` seating a streetlamp base on `ground_y` with globe near `target_globe_y`."""
    lamp_y = float(ground_y) - float(embed_m)
    pole_h = max(float(min_pole_h), min(float(target_globe_y) - lamp_y - float(globe_offset_m), float(max_pole_h)))
    globe_y = lamp_y + pole_h + float(globe_offset_m)
    return lamp_y, pole_h, globe_y


def build_horizon_facade_quad(
    x_w: float,
    z_a: float,
    z_b: float,
    y_lo: float,
    y_hi: float,
    *,
    face_east: bool,
    tile_w_m: float = 26.0,
) -> tuple[list[tuple[float, float, float]], tuple[tuple[float, float], ...]]:
    """Build Blender-space `(verts, uvs)` for a distant street-facing corridor wall with guaranteed outward normal & UV direction.

    In Blender `(x=East, y=-South, z=Up)`:
      - West wall (`face_east=True`, normal `+X`): `u=0` at South (`z_south`), `u` increases northward (`z_north`).
      - East wall (`face_east=False`, normal `-X`): `u=0` at North (`z_north`), `u` increases southward (`z_south`).
    """
    z_north = min(float(z_a), float(z_b))
    z_south = max(float(z_a), float(z_b))
    u_rep = max(z_south - z_north, 1e-3) / max(float(tile_w_m), 1e-3)
    if face_east:
        # CCW from +X: South-bottom -> North-bottom -> North-top -> South-top => normal (+1, 0, 0)
        verts = [(x_w, -z_south, y_lo), (x_w, -z_north, y_lo), (x_w, -z_north, y_hi), (x_w, -z_south, y_hi)]
    else:
        # CCW from -X: North-bottom -> South-bottom -> South-top -> North-top => normal (-1, 0, 0)
        verts = [(x_w, -z_north, y_lo), (x_w, -z_south, y_lo), (x_w, -z_south, y_hi), (x_w, -z_north, y_hi)]
    uvs = ((0.0, 0.0), (u_rep, 0.0), (u_rep, 1.0), (0.0, 1.0))
    return verts, uvs


def build_horizon_ground_quad(
    x_west: float,
    x_east: float,
    z_a: float,
    y_a: float,
    z_b: float,
    y_b: float,
    *,
    tile_x_m: float = 3.0,
    tile_z_m: float = 3.0,
) -> tuple[list[tuple[float, float, float]], tuple[tuple[float, float], ...]]:
    """Build Blender-space `(verts, uvs)` for a distant road/sidewalk quad with guaranteed upward `+Z` (+Y ENU) normal."""
    if float(z_a) <= float(z_b):
        z_north, y_north = float(z_a), float(y_a)
        z_south, y_south = float(z_b), float(y_b)
    else:
        z_north, y_north = float(z_b), float(y_b)
        z_south, y_south = float(z_a), float(y_a)
    xw, xe = min(float(x_west), float(x_east)), max(float(x_west), float(x_east))
    # CCW from +Z (Blender Up): (xw, -z_south) -> (xe, -z_south) -> (xe, -z_north) -> (xw, -z_north) => normal (0, 0, +1)
    verts = [(xw, -z_south, y_south), (xe, -z_south, y_south), (xe, -z_north, y_north), (xw, -z_north, y_north)]
    u_span = (xe - xw) / max(float(tile_x_m), 1e-3)
    v_span = max(z_south - z_north, 1e-3) / max(float(tile_z_m), 1e-3)
    uvs = ((0.0, 0.0), (u_span, 0.0), (u_span, v_span), (0.0, v_span))
    return verts, uvs


def validate_expected_depth_grids(
    expected_facades: list[int],
    depth_grids: dict[int, np.ndarray],
) -> None:
    """Fail closed if any expected street-facing facade lacks a valid finite 2D depth grid."""
    if not expected_facades:
        raise RuntimeError("No street-facing building facades found for 3D wall displacement.")
    missing = [b for b in expected_facades if b not in depth_grids or depth_grids[b] is None]
    if missing:
        raise FileNotFoundError(
            f"Missing required architectural depth map(s) for street-facing facade(s): {missing}"
        )
    for b in expected_facades:
        grid = np.asarray(depth_grids[b], dtype=np.float32)
        if grid.ndim != 2 or grid.size == 0 or not np.all(np.isfinite(grid)):
            raise ValueError(f"Unusable or non-finite depth grid for facade {b}: shape={grid.shape}")


def validate_facade_displacement_results(
    expected_facades: list[int],
    moved_per_facade: dict[int, int],
) -> None:
    """Fail closed if any expected street-facing facade had zero effective vertex displacement."""
    if not expected_facades:
        raise RuntimeError("No street-facing building facades found for 3D wall displacement.")
    zero_moved = [b for b in expected_facades if int(moved_per_facade.get(b, 0)) <= 0]
    if zero_moved:
        raise RuntimeError(
            f"Expected 3D displacement on all street-facing facades {expected_facades}, "
            f"but facade(s) {zero_moved} had 0 effectively moved vertices (counts={moved_per_facade})."
        )


def parse_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--square-dir", type=Path, required=True)
    ap.add_argument("--pbr-dir", type=Path, required=True)
    ap.add_argument("--out-glb", type=Path, required=True)
    ap.add_argument("--out-blend", type=Path, required=True)
    ap.add_argument("--max-glb-mb", type=float, default=6.0)
    return ap.parse_args(argv)


def clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def load_image(path: Path, *, colorspace: str = "sRGB") -> bpy.types.Image:
    img = bpy.data.images.load(str(path), check_existing=True)
    img.colorspace_settings.name = colorspace
    img.pack()
    return img


def _get_or_create_gltf_ao_group() -> bpy.types.ShaderNodeTree:
    """Create the official Blender glTF 2.0 exporter `glTF Material Output` group exposing `Occlusion`."""
    name = "glTF Material Output"
    existing = bpy.data.node_groups.get(name)
    if existing is not None:
        return existing
    ng = bpy.data.node_groups.new(name, "ShaderNodeTree")
    ng.interface.new_socket(name="Occlusion", in_out="INPUT", socket_type="NodeSocketFloat")
    return ng


def make_pbr_material(
    name: str,
    *,
    albedo: Path,
    normal: Path | None = None,
    mr: Path | None = None,
    emissive: Path | None = None,
    normal_strength: float = 0.85,
    emissive_strength: float = 1.0,
    roughness_fallback: float = 0.75,
    wire_ao: bool = True,
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (620, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (260, 0)
    bsdf.inputs["Roughness"].default_value = roughness_fallback
    bsdf.inputs["Metallic"].default_value = 0.0
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    tex_col = nt.nodes.new("ShaderNodeTexImage")
    tex_col.location = (-360, 260)
    tex_col.image = load_image(albedo, colorspace="sRGB")
    nt.links.new(tex_col.outputs["Color"], bsdf.inputs["Base Color"])

    if mr is not None and mr.is_file():
        tex_mr = nt.nodes.new("ShaderNodeTexImage")
        tex_mr.location = (-360, 0)
        tex_mr.image = load_image(mr, colorspace="Non-Color")
        sep = nt.nodes.new("ShaderNodeSeparateColor")
        sep.location = (-60, 0)
        nt.links.new(tex_mr.outputs["Color"], sep.inputs["Color"])
        nt.links.new(sep.outputs["Green"], bsdf.inputs["Roughness"])
        nt.links.new(sep.outputs["Blue"], bsdf.inputs["Metallic"])
        if wire_ao:
            ao_group = nt.nodes.new("ShaderNodeGroup")
            ao_group.node_tree = _get_or_create_gltf_ao_group()
            ao_group.location = (260, 260)
            nt.links.new(sep.outputs["Red"], ao_group.inputs["Occlusion"])

    if normal is not None and normal.is_file():
        tex_nrm = nt.nodes.new("ShaderNodeTexImage")
        tex_nrm.location = (-360, -260)
        tex_nrm.image = load_image(normal, colorspace="Non-Color")
        nrm_node = nt.nodes.new("ShaderNodeNormalMap")
        nrm_node.location = (-60, -260)
        nrm_node.inputs["Strength"].default_value = normal_strength
        nt.links.new(tex_nrm.outputs["Color"], nrm_node.inputs["Color"])
        nt.links.new(nrm_node.outputs["Normal"], bsdf.inputs["Normal"])

    if emissive is not None and emissive.is_file():
        tex_em = nt.nodes.new("ShaderNodeTexImage")
        tex_em.location = (-360, -520)
        tex_em.image = load_image(emissive, colorspace="sRGB")
        nt.links.new(tex_em.outputs["Color"], bsdf.inputs["Emission Color"])
        bsdf.inputs["Emission Strength"].default_value = emissive_strength

    return mat


def make_alpha_cutout_material(
    name: str,
    rgba_path: Path,
    *,
    roughness: float = 0.52,
    metallic: float = 0.15,
    emissive_strength: float = 0.18,
) -> bpy.types.Material:
    """Create a double-sided glTF alphaMode=MASK material from a Nano Banana 3 transparent PNG."""
    mat = bpy.data.materials.new(name=name)
    mat.use_backface_culling = False
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (560, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (220, 0)
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.location = (-320, 120)
    tex.image = load_image(rgba_path, colorspace="sRGB")
    tex.extension = "CLIP"
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    if emissive_strength > 0:
        nt.links.new(tex.outputs["Color"], bsdf.inputs["Emission Color"])
        bsdf.inputs["Emission Strength"].default_value = emissive_strength

    math_gt = nt.nodes.new("ShaderNodeMath")
    math_gt.operation = "GREATER_THAN"
    math_gt.location = (-40, -120)
    math_gt.inputs[1].default_value = 0.45
    nt.links.new(tex.outputs["Alpha"], math_gt.inputs[0])
    nt.links.new(math_gt.outputs["Value"], bsdf.inputs["Alpha"])
    return mat


def make_simple_material(
    name: str,
    rgba: tuple[float, float, float, float],
    *,
    roughness: float = 0.45,
    metallic: float = 0.05,
    emission: tuple[float, float, float, float] | None = None,
    emission_strength: float = 0.0,
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = rgba
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    if emission is not None:
        bsdf.inputs["Emission Color"].default_value = emission
        bsdf.inputs["Emission Strength"].default_value = emission_strength
    return mat


def _find_building_index(cx_gltf: float, cz_gltf: float, buildings_meta: list[dict[str, Any]]) -> int:
    best_idx = 0
    best_dist = 1e9
    for idx, b in enumerate(buildings_meta):
        mn, mx = b["bbox_enu_min"], b["bbox_enu_max"]
        dx = max(mn[0] - cx_gltf, 0.0, cx_gltf - mx[0])
        dz = max(mn[2] - cz_gltf, 0.0, cz_gltf - mx[2])
        d = math.hypot(dx, dz)
        if d < best_dist:
            best_dist = d
            best_idx = idx
    return best_idx


def _compute_building_z_ranges(
    bm: bmesh.types.BMesh, buildings_meta: list[dict[str, Any]]
) -> dict[int, tuple[float, float, float, float]]:
    ranges: dict[int, list[float]] = {}
    for face in bm.faces:
        c = face.calc_center_median()
        bidx = _find_building_index(c.x, -c.y, buildings_meta)
        for v in face.verts:
            z_g, y_g = -v.co.y, v.co.z
            if bidx not in ranges:
                ranges[bidx] = [z_g, z_g, y_g, y_g]
            else:
                r = ranges[bidx]
                r[0] = min(r[0], z_g)
                r[1] = max(r[1], z_g)
                r[2] = min(r[2], y_g)
                r[3] = max(r[3], y_g)
    return {k: (v[0], v[1], v[2], v[3]) for k, v in ranges.items()}


def _erode_2d(arr: np.ndarray, radius: int) -> np.ndarray:
    """Separable 2D grayscale morphological erosion (square kernel of half-width `radius`)."""
    r = int(radius)
    if r <= 0 or arr.size == 0:
        return arr.copy()
    k = 2 * r + 1
    p_x = np.pad(arr, ((0, 0), (r, r)), mode="edge")
    h_min = np.minimum.reduce([p_x[:, i : i + arr.shape[1]] for i in range(k)])
    p_y = np.pad(h_min, ((r, r), (0, 0)), mode="edge")
    return np.minimum.reduce([p_y[i : i + arr.shape[0], :] for i in range(k)])


def _dilate_2d(arr: np.ndarray, radius: int) -> np.ndarray:
    """Separable 2D grayscale morphological dilation (square kernel of half-width `radius`)."""
    r = int(radius)
    if r <= 0 or arr.size == 0:
        return arr.copy()
    k = 2 * r + 1
    p_x = np.pad(arr, ((0, 0), (r, r)), mode="edge")
    h_max = np.maximum.reduce([p_x[:, i : i + arr.shape[1]] for i in range(k)])
    p_y = np.pad(h_max, ((r, r), (0, 0)), mode="edge")
    return np.maximum.reduce([p_y[i : i + arr.shape[0], :] for i in range(k)])


def _fill_enclosed_holes_2d(mask: np.ndarray) -> np.ndarray:
    """Fill enclosed interior holes inside a 2D boolean mask (pure NumPy, e.g. bright wreaths inside dark windows)."""
    m = np.asarray(mask, dtype=bool)
    if m.ndim != 2 or m.size == 0 or not np.any(m):
        return m.copy()
    h, w = m.shape
    outside = np.zeros((h, w), dtype=bool)
    outside[0, :] = ~m[0, :]
    outside[-1, :] = ~m[-1, :]
    outside[:, 0] = ~m[:, 0]
    outside[:, -1] = ~m[:, -1]
    not_m = ~m
    # 4-connected iterative frontier growth from border (fast vectorized pure NumPy; converges quickly on facades)
    while True:
        grown = outside.copy()
        grown[1:, :] |= outside[:-1, :]
        grown[:-1, :] |= outside[1:, :]
        grown[:, 1:] |= outside[:, :-1]
        grown[:, :-1] |= outside[:, 1:]
        grown &= not_m
        if np.array_equal(grown, outside):
            break
        outside = grown
    return ~outside


def prepare_facade_displacement_grid(
    raw_depth: np.ndarray,
    *,
    target_width: int = 512,
    spike_radius_px: int = 1,
    glass_seed_max: float = 0.30,
    joinery_max: float = 0.50,
    bay_flat_depth: float = 0.16,
    flood_steps: int = 12,
    flood_radius_px: int = 2,
) -> np.ndarray:
    """Prepare a facade depth grid for crisp 3D architectural relief without wavy mullions or door-crack leaks.

    1. Removes needle-thin spikes (e.g. 1-2px painted balcony railing bars) via `spike_radius_px` opening.
    2. Opens the joinery mask (`d < joinery_max`) by 1 px to reject 1-2 px door hinge cracks and panel
       grooves, then runs bounded geodesic dilation from genuine deep glass/doorway seeds (`d < glass_seed_max`)
       through solid window/shopfront joinery (mullions, transoms, wooden door kick-panels) stopping strictly
       at masonry walls (`d >= joinery_max`).
    3. Flattens every detected window/door bay (plus narrow mullions directly sandwiched between glass panes)
       onto one dead-flat recessed plane (`bay_flat_depth`), leaving masonry piers, rusticated blocks, isolated
       mortar grooves, solid painted doors, sills, cornices, and pediments untouched.
    """
    arr = np.asarray(raw_depth, dtype=np.float32)
    if arr.ndim != 2 or arr.size == 0:
        raise ValueError(f"Expected non-empty 2D depth array, got shape={arr.shape}")
    w = arr.shape[1]
    stride = max(1, w // max(int(target_width), 1))
    grid = arr[::stride, ::stride].copy()

    # 1. Remove 1-2px needle spikes (e.g. painted balcony iron bars) without touching wider stone trim
    if spike_radius_px > 0:
        spike_clean = _dilate_2d(_erode_2d(grid, spike_radius_px), spike_radius_px)
    else:
        spike_clean = grid

    # 2. Reject 1-2px hairline cracks (e.g. door hinge seams) before geodesic flood from glass seeds
    j_raw = (spike_clean < float(joinery_max)).astype(np.float32)
    j_solid = _dilate_2d(_erode_2d(j_raw, 1), 1) > 0.5
    in_bay = (spike_clean < float(glass_seed_max)).astype(np.float32)
    if np.any(in_bay > 0.5) and int(flood_steps) > 0 and int(flood_radius_px) > 0:
        for _ in range(int(flood_steps)):
            grown = (_dilate_2d(in_bay, int(flood_radius_px)) > 0.5) & j_solid
            if np.array_equal(grown, in_bay > 0.5):
                break
            in_bay = grown.astype(np.float32)

    # 3. Close enclosed interior objects inside window glass (e.g. hanging Christmas wreaths, chandeliers)
    #    and snap connected window/shopfront bays (+ narrow mullions between glass) to one dead-flat recessed plane.
    in_bay_filled = _fill_enclosed_holes_2d(in_bay > 0.5)
    flat_d = np.float32(bay_flat_depth)
    recess_open = _dilate_2d(_erode_2d(spike_clean, 2), 2)
    out = np.where(in_bay_filled, flat_d, spike_clean)
    out = np.where((out < float(joinery_max)) & (recess_open < 0.25), flat_d, out)
    return out.astype(np.float32, copy=False)


def _load_prepared_depth_grid(depth_path: Path) -> np.ndarray | None:
    """Load linear Non-Color grayscale depth PNG and flatten sub-grid window bays for crisp 3D relief."""
    if not depth_path.is_file():
        return None
    img = bpy.data.images.load(str(depth_path), check_existing=False)
    try:
        img.colorspace_settings.name = "Non-Color"
        w, h = int(img.size[0]), int(img.size[1])
        if w <= 0 or h <= 0:
            return None
        px = np.asarray(img.pixels[:], dtype=np.float32).reshape((h, w, 4))[:, :, 0].copy()
    finally:
        bpy.data.images.remove(img)

    return prepare_facade_displacement_grid(px)


def _is_street_facing_wall(face: bmesh.types.BMFace) -> bool:
    """Return True if a LoD2.2 wall face directly faces into the Vilniaus g. 50m street corridor."""
    n = face.normal
    if abs(n.x) < 0.72:
        return False
    zs = [-v.co.y for v in face.verts]
    if max(zs) < -26.5 or min(zs) > 26.5:
        return False
    c = face.calc_center_median()
    is_west_wall = (-9.5 <= c.x <= -7.0) and (n.x > 0.72)
    is_east_wall = (4.5 <= c.x <= 6.8) and (n.x < -0.72)
    return is_west_wall or is_east_wall


def _assign_wall_uvs(
    bm: bmesh.types.BMesh,
    uv_layer: bmesh.types.BMLayerItem,
    buildings_meta: list[dict[str, Any]],
    b_ranges: dict[int, tuple[float, float, float, float]],
) -> None:
    """Assign exact continuous metric planar UVs to all building wall faces before vertex displacement."""
    FACADE_TILE_W_M = 22.0
    FACADE_TILE_H_M = 14.2
    for face in bm.faces:
        bidx = int(face.material_index)
        z_min_g, z_max_g, y_min_g, y_max_g = b_ranges.get(bidx, (-25.0, 25.0, 0.1, 14.5))
        base_y = max(y_min_g, 0.05)
        if bidx == 0:
            span_h = 14.0
        elif bidx == 1:
            span_h = 14.8
        elif bidx == 2:
            span_h = 15.2
        elif bidx == 3:
            span_h = 14.2
        else:
            span_h = 14.2
        n = face.normal

        for loop in face.loops:
            vx, vy_b, vz_b = loop.vert.co.x, loop.vert.co.y, loop.vert.co.z
            z_g, y_g = -vy_b, vz_b
            if abs(n.x) >= abs(n.y):
                wall_len = max(z_max_g - z_min_g, 1.0)
                if bidx == 1 and n.x > 0:
                    # Vilniaus g. 21 (Pinavija + Boutique): exact 0..1 non-wrapping wall span
                    u = (z_max_g - z_g) / wall_len
                elif bidx == 2 and n.x > 0:
                    # Vilniaus g. 23 (Da Antonio + #23 Archway + North Boutiques): exact 0..1 non-wrapping span
                    u = (z_max_g - z_g) / wall_len
                elif bidx == 0 and n.x < 0:
                    # Vilniaus g. 18 North street wall runs z=[-16.47..+9.78] (26.25 m); crop 3.2% left edge margin
                    u = 0.032 + 0.968 * ((z_g - (-16.47)) / 26.25)
                elif bidx == 3 and n.x < 0:
                    # Vilniaus g. 16 (Černomorka) street wall
                    u = (z_g - (-30.35)) / 18.0
                elif bidx == 4 and n.x < 0:
                    # Vilniaus g. 18 South (Dvaras continuation) starts at z=+9.62
                    u = (z_g - 9.62) / FACADE_TILE_W_M
                else:
                    along_m = (z_max_g - z_g) if n.x > 0 else (z_g - z_min_g)
                    u = along_m / FACADE_TILE_W_M
            else:
                u = (vx - buildings_meta[bidx]["bbox_enu_min"][0]) / FACADE_TILE_W_M

            v = max(0.0, min(1.0, (y_g - base_y) / span_h))
            loop[uv_layer].uv = (u, v)


def _subdivide_and_displace_street_facades(
    bm: bmesh.types.BMesh,
    uv_layer: bmesh.types.BMLayerItem,
    buildings_meta: list[dict[str, Any]],
    b_ranges: dict[int, tuple[float, float, float, float]],
    pbr_dir: Path,
    pbr_manifest: dict[str, Any],
    *,
    grid_step_m: float = 0.20,
    protrude_max_m: float = 0.08,
    recess_max_m: float = 0.16,
    wall_baseline: float = 0.62,
    sharp_crease_deg: float = 16.0,
) -> tuple[int, float]:
    """Weld LoD2.2 wall triangles, cut regular grid, carve #23 arch opening, and displace street facades."""
    # Derive expected street-facing facade IDs independently of loaded depth maps (fail closed on missing maps!)
    expected_facades = sorted({int(f.material_index) for f in bm.faces if _is_street_facing_wall(f)})
    depth_grids: dict[int, np.ndarray] = {}
    for bidx in expected_facades:
        finfo = (pbr_manifest.get("facades") or {}).get(str(bidx)) or {}
        d_name = finfo.get("depth")
        if d_name:
            grid = _load_prepared_depth_grid(pbr_dir / d_name)
            if grid is not None:
                depth_grids[bidx] = grid
    validate_expected_depth_grids(expected_facades, depth_grids)

    # 0. Weld split-vertex glTF triangles into manifold wall geometry, then dissolve coplanar interior diagonals
    bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=1e-3)
    bm.faces.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.normal_update()

    initial_street = {f for f in bm.faces if _is_street_facing_wall(f)}
    interior_edges = [
        e
        for e in bm.edges
        if len(e.link_faces) == 2
        and e.link_faces[0] in initial_street
        and e.link_faces[1] in initial_street
        and e.link_faces[0].material_index == e.link_faces[1].material_index
    ]
    if interior_edges:
        interior_verts = list({v for e in interior_edges for v in e.verts})
        bmesh.ops.dissolve_limit(
            bm,
            angle_limit=math.radians(2.0),
            use_dissolve_boundaries=False,
            verts=interior_verts,
            edges=interior_edges,
            delimit={"MATERIAL"},
        )
        bm.normal_update()

    def _collect_street_geom() -> list[Any]:
        faces = [f for f in bm.faces if _is_street_facing_wall(f)]
        edges = list({e for f in faces for e in f.edges})
        verts = list({v for f in faces for v in f.verts})
        return faces + edges + verts

    # 1. Clean vertical cuts along Blender Y (street Z) every `grid_step_m`
    for cut_y in np.arange(-25.5, 25.51, grid_step_m):
        geom = _collect_street_geom()
        if not geom:
            break
        bmesh.ops.bisect_plane(
            bm,
            geom=geom,
            dist=1e-4,
            plane_co=(0.0, float(cut_y), 0.0),
            plane_no=(0.0, 1.0, 0.0),
            use_snap_center=False,
            clear_inner=False,
            clear_outer=False,
        )

    # 2. Clean horizontal cuts along Blender Z (height Y) every `grid_step_m` up to 13.8m
    for cut_z in np.arange(0.30, 13.81, grid_step_m):
        geom = _collect_street_geom()
        if not geom:
            break
        bmesh.ops.bisect_plane(
            bm,
            geom=geom,
            dist=1e-4,
            plane_co=(0.0, 0.0, float(cut_z)),
            plane_no=(0.0, 0.0, 1.0),
            use_snap_center=False,
            clear_inner=False,
            clear_outer=False,
        )

    bm.faces.ensure_lookup_table()
    bm.verts.ensure_lookup_table()
    bm.normal_update()

    # Assign exact planar UVs on the clean regular grid BEFORE carving & vertex displacement
    _assign_wall_uvs(bm, uv_layer, buildings_meta, b_ranges)

    # 2b. Carve a true 3D walk-in opening through Building [2] at the Vilniaus g. 23 courtyard archway.
    # Delete any street face whose center OR any vertex falls inside the arch opening so zero 20cm grid
    # stair-step corners poke into the curved bore (the 38cm limestone collar covers the outer rim cleanly).
    arch23_faces = []
    for f in bm.faces:
        if f.material_index != 2 or not _is_street_facing_wall(f):
            continue
        c = f.calc_center_median()
        if point_inside_arch23_opening(-c.y, c.z, ARCH23_SPEC, margin_m=-0.02) or any(
            point_inside_arch23_opening(-v.co.y, v.co.z, ARCH23_SPEC, margin_m=0.01) for v in f.verts
        ):
            arch23_faces.append(f)
    if len(arch23_faces) < 200:
        raise RuntimeError(
            f"Expected to carve >=200 street-facing wall faces for #23 archway on bldg_2, found {len(arch23_faces)}"
        )
    carved_zs = [-f.calc_center_median().y for f in arch23_faces]
    zc_arch = float(ARCH23_SPEC["z_center"])
    if not (min(carved_zs) < zc_arch - 1.2 and max(carved_zs) > zc_arch + 1.2):
        raise RuntimeError(
            f"Partial #23 archway carve detected (z span [{min(carved_zs):.2f}, {max(carved_zs):.2f}] around {zc_arch:.2f})"
        )
    arch23_front_x = float(np.median([v.co.x for f in arch23_faces for v in f.verts]))
    bmesh.ops.delete(bm, geom=arch23_faces, context="FACES")
    bm.faces.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.verts.ensure_lookup_table()
    bm.normal_update()
    print(f"Carved {len(arch23_faces)} faces from bldg_2 for #23 walk-in archway (front_x={arch23_front_x:.3f}m)", flush=True)

    # 3. Identify pinned boundary vertices (connected to any non-street face or true outer/carved open edge)
    street_face_set = {f for f in bm.faces if _is_street_facing_wall(f)}
    pinned_verts = set()
    for f in bm.faces:
        if f not in street_face_set:
            for v in f.verts:
                pinned_verts.add(v)
        else:
            f.smooth = True

    for e in bm.edges:
        if len(e.link_faces) < 2:
            pinned_verts.add(e.verts[0])
            pinned_verts.add(e.verts[1])

    # 4. Compute per-vertex displacement along outward street normal (+X West walls, -X East walls)
    displaced_count = 0
    displaced_per_facade: dict[int, int] = {bidx: 0 for bidx in depth_grids}
    for v in bm.verts:
        if v in pinned_verts:
            continue
        linked_street = [f for f in v.link_faces if f in street_face_set]
        if not linked_street:
            continue
        bidx = linked_street[0].material_index
        grid = depth_grids.get(bidx)
        if grid is None:
            continue

        us, vs, nxs = [], [], []
        for f in linked_street:
            nxs.append(1.0 if f.normal.x > 0 else -1.0)
            for loop in f.loops:
                if loop.vert == v:
                    uv = loop[uv_layer].uv
                    us.append(float(uv[0]))
                    vs.append(float(uv[1]))
                    break
        if not us:
            continue

        u_avg = sum(us) / len(us)
        v_avg = sum(vs) / len(vs)
        n_out_x = 1.0 if (sum(nxs) >= 0) else -1.0

        # Smooth falloff near ground, roofline, 50m square limits, and building Z ends so transitions never tear
        z_min_g, z_max_g, y_min_g, y_max_g = b_ranges.get(bidx, (-25.0, 25.0, 0.1, 14.5))
        z_g, y_g = -v.co.y, v.co.z
        if not (-25.8 <= z_g <= 25.8):
            continue
        z_lo = max(z_min_g, -25.8)
        z_hi = min(z_max_g, 25.8)
        margin_z = min(z_g - z_lo, z_hi - z_g)
        margin_y_bot = y_g - max(y_min_g, 0.15)
        margin_y_top = min(y_max_g, 13.8) - y_g
        w_z = max(0.0, min(1.0, (margin_z - 0.12) / 0.35))
        w_bot = max(0.0, min(1.0, (margin_y_bot - 0.08) / 0.28))
        w_top = max(0.0, min(1.0, (margin_y_top - 0.15) / 0.45))
        w_arch = 1.0
        if bidx == 2:
            # Keep wall flush behind the sculpted 3D #23 limestone archivolt collar so there are zero seams
            w_arch = max(0.0, min(1.0, (arch23_rim_clearance(z_g, y_g) - 0.34) / 0.28))
        edge_weight = w_z * w_bot * w_top * w_arch
        if edge_weight <= 1e-4:
            continue

        gh, gw = grid.shape
        u_wrap = u_avg - math.floor(u_avg)
        v_clamped = max(0.0, min(1.0, v_avg))
        col = min(gw - 1, max(0, int(round(u_wrap * (gw - 1)))))
        row = min(gh - 1, max(0, int(round(v_clamped * (gh - 1)))))
        d = float(grid[row, col])

        if d >= wall_baseline:
            disp = ((d - wall_baseline) / max(1.0 - wall_baseline, 1e-4)) * protrude_max_m
        else:
            disp = -((wall_baseline - d) / max(wall_baseline, 1e-4)) * recess_max_m

        delta_x = n_out_x * disp * edge_weight
        if not math.isfinite(delta_x) or abs(delta_x) <= 1e-4:
            continue
        v.co.x += delta_x
        displaced_count += 1
        displaced_per_facade[bidx] = displaced_per_facade.get(bidx, 0) + 1

    # Merge coplanar displaced quads (flat walls & flat recessed window bays) before triangulation:
    # linear planar UVs remain exact while cutting ~40k redundant coplanar triangles & ~0.6 MiB of GLB bytes.
    bm.normal_update()
    coplanar_edges = [
        e
        for e in bm.edges
        if len(e.link_faces) == 2
        and e.link_faces[0] in street_face_set
        and e.link_faces[1] in street_face_set
        and e.link_faces[0].material_index == e.link_faces[1].material_index
        and e.calc_face_angle(0.0) <= math.radians(1.0)
    ]
    if coplanar_edges:
        coplanar_verts = [v for v in {v for e in coplanar_edges for v in e.verts} if v not in pinned_verts]
        bmesh.ops.dissolve_limit(
            bm,
            angle_limit=math.radians(1.0),
            use_dissolve_boundaries=False,
            verts=coplanar_verts,
            edges=coplanar_edges,
            delimit={"MATERIAL", "UV"},
        )
        bm.normal_update()

    # Triangulate street faces cleanly, then split sharp reveal creases (> sharp_crease_deg) so flat glossy
    # window glass panes and flat plaster walls keep parallel flat normals with zero bowed reflections.
    tri_targets = [f for f in bm.faces if f.smooth]
    bmesh.ops.triangulate(bm, faces=tri_targets)
    bm.normal_update()
    crease_rad = math.radians(float(sharp_crease_deg))
    sharp_edges = [
        e
        for e in bm.edges
        if len(e.link_faces) == 2
        and e.link_faces[0].smooth
        and e.link_faces[1].smooth
        and e.calc_face_angle(0.0) > crease_rad
    ]
    if sharp_edges:
        bmesh.ops.split_edges(bm, edges=sharp_edges)
        bm.normal_update()
    validate_facade_displacement_results(expected_facades, displaced_per_facade)
    print(
        f"Displaced {displaced_count} welded street-facing wall vertices across "
        f"{len(expected_facades)} facades (split {len(sharp_edges)} sharp reveal edges; per_facade={displaced_per_facade})",
        flush=True,
    )
    return displaced_count, arch23_front_x


def process_buildings(
    walls_obj: bpy.types.Object,
    roofs_obj: bpy.types.Object,
    buildings_meta: list[dict[str, Any]],
    pbr_dir: Path,
    pbr_manifest: dict[str, Any],
) -> float:
    walls_obj.data.materials.clear()
    for bidx in range(len(buildings_meta)):
        finfo = pbr_manifest["facades"][str(bidx)]
        mat = make_pbr_material(
            f"pbr_facade_{bidx}_{finfo['key']}",
            albedo=pbr_dir / finfo["albedo"],
            normal=pbr_dir / finfo["normal"],
            mr=pbr_dir / finfo["mr"],
            emissive=pbr_dir / finfo["emissive"],
            normal_strength=0.95,
            emissive_strength=1.0,
            wire_ao=True,
        )
        walls_obj.data.materials.append(mat)

    bm = bmesh.new()
    bm.from_mesh(walls_obj.data)
    bm.faces.ensure_lookup_table()
    uv_layer = bm.loops.layers.uv.verify()

    b_ranges = _compute_building_z_ranges(bm, buildings_meta)
    for face in bm.faces:
        c = face.calc_center_median()
        face.material_index = _find_building_index(c.x, -c.y, buildings_meta)

    # Weld triangles, dissolve diagonal seams, slice regular grid, carve #23 arch, assign UVs & physically displace
    _, arch23_front_x = _subdivide_and_displace_street_facades(
        bm, uv_layer, buildings_meta, b_ranges, pbr_dir, pbr_manifest
    )

    bm.to_mesh(walls_obj.data)
    bm.free()
    walls_obj.data.update()

    rinfo = pbr_manifest["materials"]["roof_terracotta"]
    roof_mat = make_pbr_material(
        "pbr_roof_terracotta",
        albedo=pbr_dir / rinfo["albedo"],
        normal=pbr_dir / rinfo["normal"],
        mr=pbr_dir / rinfo["mr"],
        normal_strength=0.9,
        roughness_fallback=0.68,
        wire_ao=True,
    )
    roofs_obj.data.materials.clear()
    roofs_obj.data.materials.append(roof_mat)

    bm_r = bmesh.new()
    bm_r.from_mesh(roofs_obj.data)
    uv_r = bm_r.loops.layers.uv.verify()
    for face in bm_r.faces:
        face.material_index = 0
        for loop in face.loops:
            loop[uv_r].uv = (loop.vert.co.x / 4.5, loop.vert.co.y / 4.5)
    bm_r.to_mesh(roofs_obj.data)
    bm_r.free()
    roofs_obj.data.update()
    return arch23_front_x


def process_ground(ground_obj: bpy.types.Object, pbr_dir: Path, pbr_manifest: dict[str, Any]) -> None:
    cinfo = pbr_manifest["materials"]["ground_cobblestone"]
    sinfo = pbr_manifest["materials"]["ground_sidewalk"]

    cobble_mat = make_pbr_material(
        "pbr_ground_cobblestone",
        albedo=pbr_dir / cinfo["albedo"],
        normal=pbr_dir / cinfo["normal"],
        mr=pbr_dir / cinfo["mr"],
        normal_strength=1.05,
        roughness_fallback=0.18,
        wire_ao=True,
    )
    sidewalk_mat = make_pbr_material(
        "pbr_ground_sidewalk",
        albedo=pbr_dir / sinfo["albedo"],
        normal=pbr_dir / sinfo["normal"],
        mr=pbr_dir / sinfo["mr"],
        normal_strength=0.42,
        roughness_fallback=0.20,
        wire_ao=True,
    )
    ground_obj.data.materials.clear()
    ground_obj.data.materials.append(cobble_mat)
    ground_obj.data.materials.append(sidewalk_mat)

    bm = bmesh.new()
    bm.from_mesh(ground_obj.data)
    uv_layer = bm.loops.layers.uv.verify()

    for face in bm.faces:
        cx = face.calc_center_median().x
        is_road = -5.5 <= cx <= 3.5
        face.material_index = 0 if is_road else 1
        # Authentic Vilnius granite setts (3.0 m) & large-format flamed granite sidewalk slabs (4.2 m)
        tile_m = 3.0 if is_road else 4.2
        for loop in face.loops:
            loop[uv_layer].uv = (loop.vert.co.x / tile_m, loop.vert.co.y / tile_m)

    bm.to_mesh(ground_obj.data)
    bm.free()
    ground_obj.data.update()


def _create_uv_quad(
    name: str,
    verts_b: list[tuple[float, float, float]],
    mat: bpy.types.Material,
    uvs: tuple[tuple[float, float], ...] = ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)),
) -> bpy.types.Object:
    mesh = bpy.data.meshes.new(name)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    bm = bmesh.new()
    bverts = [bm.verts.new(co) for co in verts_b]
    face = bm.faces.new(bverts)
    uv_layer = bm.loops.layers.uv.verify()
    for loop, uv in zip(face.loops, uvs):
        loop[uv_layer].uv = uv
    bm.to_mesh(mesh)
    bm.free()
    obj.data.materials.append(mat)
    return obj


def _add_box(
    name: str,
    *,
    center_enu: tuple[float, float, float],
    size_enu: tuple[float, float, float],
    mat: bpy.types.Material,
    rot_z_deg: float = 0.0,
) -> bpy.types.Object:
    cx, cy_up, cz_s = center_enu
    sx, sy_up, sz_s = size_enu
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(cx, -cz_s, cy_up))
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = (sx, sz_s, sy_up)
    if rot_z_deg:
        obj.rotation_euler = (0.0, 0.0, math.radians(rot_z_deg))
    bpy.ops.object.transform_apply(scale=True)
    obj.data.materials.append(mat)
    return obj


def _add_terrain_curb_ribbon(
    name: str,
    *,
    x_curb: float,
    sample_y,
    mat: bpy.types.Material,
    width_x: float = 0.18,
    z_min: float = -25.0,
    z_max: float = 25.0,
    step_m: float = 1.0,
    top_offset_m: float = 0.09,
    bottom_depth_m: float = 0.12,
) -> bpy.types.Object:
    """Build a continuous terrain-following granite curbstone ribbon hugging exact LiDAR `ground_50m.glb` heights."""
    profile = sample_curb_profile(
        sample_y,
        x_curb,
        z_min=z_min,
        z_max=z_max,
        step_m=step_m,
        top_offset_m=top_offset_m,
        bottom_depth_m=bottom_depth_m,
    )
    hw = float(width_x) * 0.5
    x_w, x_e = float(x_curb) - hw, float(x_curb) + hw
    tile_m = 1.8

    mesh = bpy.data.meshes.new(name)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    bm = bmesh.new()
    uv = bm.loops.layers.uv.verify()

    for i in range(len(profile) - 1):
        z0, yb0, yt0 = profile[i]
        z1, yb1, yt1 = profile[i + 1]
        u0, u1 = z0 / tile_m, z1 / tile_m
        # Top granite face (+Y)
        _add_oriented_quad(
            bm, uv,
            [(x_w, yt0, z0), (x_e, yt0, z0), (x_e, yt1, z1), (x_w, yt1, z1)],
            (0.0, 1.0, 0.0),
            uvs=((0.0, u0), (width_x / tile_m, u0), (width_x / tile_m, u1), (0.0, u1)),
        )
        # East face (+X)
        _add_oriented_quad(
            bm, uv,
            [(x_e, yb0, z0), (x_e, yb1, z1), (x_e, yt1, z1), (x_e, yt0, z0)],
            (1.0, 0.0, 0.0),
            uvs=((u0, 0.0), (u1, 0.0), (u1, (yt1 - yb1) / tile_m), (u0, (yt0 - yb0) / tile_m)),
        )
        # West face (-X)
        _add_oriented_quad(
            bm, uv,
            [(x_w, yb0, z0), (x_w, yt0, z0), (x_w, yt1, z1), (x_w, yb1, z1)],
            (-1.0, 0.0, 0.0),
            uvs=((u0, 0.0), (u0, (yt0 - yb0) / tile_m), (u1, (yt1 - yb1) / tile_m), (u1, 0.0)),
        )

    # North (-Z) and South (+Z) end caps
    z_n, ybn, ytn = profile[0]
    _add_oriented_quad(bm, uv, [(x_w, ybn, z_n), (x_e, ybn, z_n), (x_e, ytn, z_n), (x_w, ytn, z_n)], (0.0, 0.0, -1.0))
    z_s, ybs, yts = profile[-1]
    _add_oriented_quad(bm, uv, [(x_w, ybs, z_s), (x_w, yts, z_s), (x_e, yts, z_s), (x_e, ybs, z_s)], (0.0, 0.0, 1.0))

    bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=1e-4)
    bm.normal_update()
    bm.to_mesh(mesh)
    bm.free()
    obj.data.materials.append(mat)
    return obj


def add_architectural_relief_and_props(
    pbr_dir: Path,
    pbr_manifest: dict[str, Any],
    lights_data: dict[str, Any],
    ground_obj: bpy.types.Object | None = None,
    ground_y_m: float = 0.14,
) -> None:
    """Add 3D awnings, projecting balconies, terrain-following curbs, solid 3D planters, blade signs & streetlamps."""
    if ground_obj is not None:
        bpy.context.view_layer.update()
        mat_w = ground_obj.matrix_world
        ground_pts_enu = np.array(
            [[(mat_w @ v.co).x, (mat_w @ v.co).z, -(mat_w @ v.co).y] for v in ground_obj.data.vertices],
            dtype=np.float64,
        )
        if len(ground_pts_enu) == 0:
            raise RuntimeError("ground_obj has 0 vertices; refusing to fall back to flat curb height")
    else:
        print("WARNING: ground_obj not provided to add_architectural_relief_and_props; using flat ground_y_m", flush=True)
        ground_pts_enu = np.empty((0, 3), dtype=np.float64)
    sample_y = build_ground_height_sampler(ground_pts_enu, fallback_y=ground_y_m)

    sidewalk_nrm_name = ((pbr_manifest.get("materials") or {}).get("ground_sidewalk") or {}).get("normal")
    stone_nrm_path = (pbr_dir / sidewalk_nrm_name) if sidewalk_nrm_name else None

    iron_mat = make_simple_material("pbr_cast_iron", (0.048, 0.052, 0.060, 1.0), roughness=0.36, metallic=0.84)
    curb_mat = _make_grained_masonry_material(
        "pbr_granite_curb", (0.34, 0.36, 0.38, 1.0), roughness=0.28, metallic=0.04, normal_path=stone_nrm_path, normal_strength=0.36
    )
    stone_mat = make_simple_material("pbr_vilnius_stone", (0.58, 0.53, 0.46, 1.0), roughness=0.84, metallic=0.02)
    concrete_mat = make_simple_material("pbr_balcony_slab", (0.74, 0.72, 0.68, 1.0), roughness=0.76, metallic=0.02)
    planter_box_mat = make_simple_material("pbr_planter_pot_slate", (0.11, 0.12, 0.13, 1.0), roughness=0.68, metallic=0.08)
    planter_sage_mat = make_simple_material("pbr_planter_pot_sage", (0.20, 0.28, 0.25, 1.0), roughness=0.46, metallic=0.04)
    soil_mat = make_simple_material("pbr_planter_soil", (0.08, 0.065, 0.05, 1.0), roughness=0.95, metallic=0.0)
    red_awning_mat = make_simple_material("pbr_awning_pinavija_red", (0.48, 0.055, 0.075, 1.0), roughness=0.78, metallic=0.02)
    dark_awning_mat = make_simple_material("pbr_awning_daantonio_dark", (0.065, 0.070, 0.078, 1.0), roughness=0.80, metallic=0.04)
    stripe_mat = make_simple_material("pbr_road_lane_stripe", (0.68, 0.70, 0.72, 1.0), roughness=0.58, metallic=0.02)
    plaque_dark_mat = make_simple_material("pbr_shop_plaque_dark", (0.07, 0.075, 0.085, 1.0), roughness=0.42, metallic=0.15)
    plaque_cream_mat = make_simple_material("pbr_shop_plaque_cream", (0.78, 0.74, 0.65, 1.0), roughness=0.48, metallic=0.04)
    brass_trim_mat = make_simple_material("pbr_shop_plaque_brass", (0.68, 0.54, 0.28, 1.0), roughness=0.34, metallic=0.82)
    bulb_mat = make_simple_material(
        "pbr_lamp_bulb_warm",
        (1.0, 0.90, 0.68, 1.0),
        roughness=0.15,
        metallic=0.0,
        emission=(1.0, 0.78, 0.44, 1.0),
        emission_strength=6.0,
    )

    props_meta = pbr_manifest.get("props") or {}
    planter_mat = (
        make_alpha_cutout_material("pbr_prop_christmas_planter", pbr_dir / props_meta["prop_christmas_planter"]["file"], roughness=0.70, metallic=0.02, emissive_strength=0.35)
        if "prop_christmas_planter" in props_meta
        else None
    )
    railing_mat = (
        make_alpha_cutout_material("pbr_prop_balcony_railing", pbr_dir / props_meta["prop_balcony_railing"]["file"], roughness=0.40, metallic=0.72, emissive_strength=0.18)
        if "prop_balcony_railing" in props_meta
        else None
    )

    # 1. Sleek terrain-following wet granite curbstones along X=-5.5m (West) and X=+3.5m (East)
    for label, x_curb in (("curb_west", -5.5), ("curb_east", 3.5)):
        _add_terrain_curb_ribbon(
            label,
            x_curb=x_curb,
            sample_y=sample_y,
            mat=curb_mat,
            width_x=0.16,
            z_min=-25.0,
            z_max=25.0,
            step_m=1.0,
            top_offset_m=0.068,
            bottom_depth_m=0.12,
        )

    # 1b. Subtle terrain-following weathered white road edge stripe (x=-4.92m) + flush cast-iron drain grates & manholes
    stripe_mesh = bpy.data.meshes.new("road_edge_stripe_west")
    stripe_obj = bpy.data.objects.new("road_edge_stripe_west", stripe_mesh)
    bpy.context.collection.objects.link(stripe_obj)
    bm_st = bmesh.new()
    uv_st = bm_st.loops.layers.uv.verify()
    st_zs = np.linspace(-24.5, 24.5, 50)
    for i in range(len(st_zs) - 1):
        za, zb = float(st_zs[i]), float(st_zs[i + 1])
        ya = sample_y(-4.92, za) + 0.012
        yb = sample_y(-4.92, zb) + 0.012
        _add_oriented_quad(
            bm_st, uv_st,
            [(-4.965, ya, za), (-4.875, ya, za), (-4.875, yb, zb), (-4.965, yb, zb)],
            (0.0, 1.0, 0.0),
        )
    bmesh.ops.remove_doubles(bm_st, verts=bm_st.verts[:], dist=1e-4)
    bm_st.normal_update()
    bm_st.to_mesh(stripe_mesh)
    bm_st.free()
    stripe_obj.data.materials.append(stripe_mat)

    for idx_g, (gx, gz) in enumerate(((-5.24, -18.5), (-5.24, 2.5), (3.24, -8.0))):
        gy = sample_y(gx, gz) + 0.008
        _add_box(f"gutter_grate_{idx_g}", center_enu=(gx, gy, gz), size_enu=(0.32, 0.018, 0.48), mat=iron_mat)
    for idx_m, (mx, mz) in enumerate(((-1.15, -3.5), (-0.85, 13.5))):
        my = sample_y(mx, mz) + 0.008
        bpy.ops.mesh.primitive_cylinder_add(vertices=16, radius=0.34, depth=0.016, location=_enu_to_b((mx, my, mz)))
        mh = bpy.context.active_object
        mh.name = f"road_manhole_{idx_m}"
        mh.data.materials.append(iron_mat)

    # 2. Physical 3D Pinavija Red Awning on Building [1] West wall (seated at true ground-floor transom height)
    def add_slanted_awning(name: str, x_wall: float, z0: float, z1: float, y_top: float, proj_m: float, drop_m: float, mat: bpy.types.Material) -> None:
        x_front = x_wall + proj_m
        y_front = y_top - drop_m
        _create_uv_quad(
            f"{name}_canopy",
            [(x_wall, -z1, y_top), (x_wall, -z0, y_top), (x_front, -z0, y_front), (x_front, -z1, y_front)],
            mat,
        )
        _create_uv_quad(
            f"{name}_valance",
            [(x_front, -z1, y_front - 0.22), (x_front, -z0, y_front - 0.22), (x_front, -z0, y_front), (x_front, -z1, y_front)],
            mat,
        )
        for z_end in (z0 + 0.15, z1 - 0.15):
            _add_box(f"{name}_strut_{z_end:.1f}", center_enu=(x_wall + proj_m * 0.48, y_front + 0.06, z_end), size_enu=(proj_m * 0.92, 0.035, 0.035), mat=iron_mat)

    add_slanted_awning("awning_pinavija", x_wall=-8.10, z0=-25.5, z1=-15.65, y_top=4.52, proj_m=0.88, drop_m=0.38, mat=red_awning_mat)

    # 3. Physical 3D Da Antonio Sleek Charcoal Awnings flanking the carved sandstone entrance portico (exact pixel-aligned!)
    for idx, (z0, z1) in enumerate(((11.75, 18.65), (20.05, 25.20))):
        add_slanted_awning(f"awning_daantonio_{idx}", x_wall=-8.25, z0=z0, z1=z1, y_top=3.66, proj_m=0.82, drop_m=0.36, mat=dark_awning_mat)

    # 4. Projecting 2nd & 3rd Floor Balconies (exact pixel-aligned to regenerated facades!)
    arch_balc_mat = make_simple_material("pbr_arch23_balcony_stone", (0.42, 0.37, 0.31, 1.0), roughness=0.84, metallic=0.02)

    def add_balcony(
        name: str,
        *,
        x_wall: float,
        proj_dir: float,
        z_center: float,
        width_z: float,
        y_floor: float,
        depth_x: float = 0.95,
        corbels: bool = True,
        iron_brackets: bool = False,
        slab_thick: float = 0.14,
        slab_mat: bpy.types.Material | None = None,
    ) -> None:
        cx = x_wall + proj_dir * (depth_x * 0.5)
        _add_box(f"{name}_slab", center_enu=(cx, y_floor, z_center), size_enu=(depth_x, slab_thick, width_z), mat=slab_mat or concrete_mat)
        if iron_brackets:
            for dz in (-width_z * 0.40, 0.0, width_z * 0.40):
                _add_box(f"{name}_bracket_{dz:.1f}", center_enu=(x_wall + proj_dir * (depth_x * 0.42), y_floor - 0.16, z_center + dz), size_enu=(depth_x * 0.78, 0.055, 0.055), mat=iron_mat)
        elif corbels:
            for dz in (-width_z * 0.36, width_z * 0.36):
                _add_box(f"{name}_corbel_{dz:.1f}", center_enu=(x_wall + proj_dir * (depth_x * 0.32), y_floor - 0.24, z_center + dz), size_enu=(depth_x * 0.62, 0.30, 0.18), mat=stone_mat)
        if railing_mat is not None:
            rail_h = 0.98
            y0, y1 = y_floor + slab_thick * 0.5, y_floor + slab_thick * 0.5 + rail_h
            x_out = x_wall + proj_dir * (depth_x - 0.04)
            z0, z1 = z_center - width_z * 0.49, z_center + width_z * 0.49
            _create_uv_quad(f"{name}_rail_front", [(x_out, -z1, y0), (x_out, -z0, y0), (x_out, -z0, y1), (x_out, -z1, y1)], railing_mat)
            _create_uv_quad(f"{name}_rail_n", [(x_wall, -z0, y0), (x_out, -z0, y0), (x_out, -z0, y1), (x_wall, -z0, y1)], railing_mat)
            _create_uv_quad(f"{name}_rail_s", [(x_out, -z1, y0), (x_wall, -z1, y0), (x_wall, -z1, y1), (x_out, -z1, y1)], railing_mat)

    add_balcony(
        "balcony_arch23",
        x_wall=-8.25,
        proj_dir=+1.0,
        z_center=9.69,
        width_z=5.4,
        y_floor=5.82,
        depth_x=0.88,
        corbels=False,
        iron_brackets=True,
        slab_thick=0.12,
        slab_mat=arch_balc_mat,
    )
    for idx_p, z_p in enumerate((-14.2, -6.2)):
        add_balcony(f"balcony_pinavija_{idx_p}", x_wall=-8.10, proj_dir=+1.0, z_center=z_p, width_z=3.0, y_floor=8.85, depth_x=0.86, corbels=True, slab_mat=stone_mat)
    # Modern Vilniaus g. 18 East cantilevered thin balconies aligned 1-to-1 to bldg_0 2nd-floor doors (zero roof clip!)
    for idx, (z_b, w_b) in enumerate(((-11.4, 4.6), (-3.0, 4.6), (6.6, 4.6))):
        add_balcony(f"balcony_east_2f_{idx}", x_wall=5.65, proj_dir=-1.0, z_center=z_b, width_z=w_b, y_floor=5.15, depth_x=0.72, corbels=False, slab_thick=0.10)

    # 5. Authentic Double-Sided Hanging Shop Plaques on Wrought-Iron Brackets (replaces reversed fake KAVINĖ sprites!)
    def add_hanging_shop_sign(sname: str, x_wall: float, proj_dir: float, z_s: float, y_s: float, *, shape: str = "square", cream: bool = False) -> None:
        bracket_len = 0.72
        xc = x_wall + proj_dir * (bracket_len * 0.5)
        _add_box(f"{sname}_arm", center_enu=(xc, y_s + 0.30, z_s), size_enu=(bracket_len, 0.032, 0.032), mat=iron_mat)
        _add_box(f"{sname}_brace", center_enu=(x_wall + proj_dir * 0.22, y_s + 0.16, z_s), size_enu=(0.44, 0.024, 0.024), mat=iron_mat, rot_z_deg=0.0)
        p_mat = plaque_cream_mat if cream else plaque_dark_mat
        x_plaque = x_wall + proj_dir * (bracket_len * 0.62)
        if shape == "round":
            bpy.ops.mesh.primitive_cylinder_add(vertices=20, radius=0.26, depth=0.038, location=_enu_to_b((x_plaque, y_s, z_s)))
            pl = bpy.context.active_object
            pl.name = f"{sname}_plaque"
            pl.rotation_euler = (math.radians(90), 0.0, 0.0)
            pl.data.materials.append(p_mat)
        else:
            _add_box(f"{sname}_frame", center_enu=(x_plaque, y_s, z_s), size_enu=(0.52, 0.58, 0.055), mat=brass_trim_mat)
            _add_box(f"{sname}_plaque", center_enu=(x_plaque, y_s, z_s), size_enu=(0.46, 0.52, 0.064), mat=p_mat)

    add_hanging_shop_sign("sign_west_pinkpoodle", -8.24, +1.0, 1.4, 3.45, shape="round", cream=False)
    add_hanging_shop_sign("sign_west_pretty", -8.24, +1.0, 5.8, 3.55, shape="round", cream=True)
    add_hanging_shop_sign("sign_west_daantonio", -8.24, +1.0, 24.4, 3.85, shape="square", cream=False)
    add_hanging_shop_sign("sign_east_meatlovers", 5.64, -1.0, -4.5, 3.60, shape="square", cream=False)
    add_hanging_shop_sign("sign_east_dvaras", 5.64, -1.0, 13.5, 3.60, shape="square", cream=False)

    # 6. Solid 3D Sidewalk Planter Boxes + Winter Spruce Foliage (exact planter_box_0..9 / planter_rim_0..9 contract!)
    if planter_mat is not None:
        planter_spots = [
            (-7.35, -22.2), (-7.35, -16.8), (-7.35, -11.2), (-7.45, 4.8),
            (-7.45, 12.6), (-7.45, 17.2), (-7.45, 22.8),
            (4.85, -13.0), (4.85, -2.5), (4.85, 9.2),
        ]
        tree_w, tree_h = 0.84, 0.88
        tree_uvs = ((0.0, 0.38), (1.0, 0.38), (1.0, 1.0), (0.0, 1.0))
        for idx, (px, pz) in enumerate(planter_spots):
            is_pinavija = idx < 3
            box_w = 0.48 if is_pinavija else 0.50
            box_h = 0.44 if is_pinavija else 0.56
            p_box_mat = planter_sage_mat if is_pinavija else planter_box_mat
            local_y = sample_y(px, pz) - 0.015
            _add_box(f"planter_box_{idx}", center_enu=(px, local_y + box_h * 0.5, pz), size_enu=(box_w, box_h, box_w), mat=p_box_mat)
            _add_box(f"planter_rim_{idx}", center_enu=(px, local_y + box_h - 0.005, pz), size_enu=(box_w + 0.04, 0.03, box_w + 0.04), mat=p_box_mat)
            _add_box(f"planter_soil_{idx}", center_enu=(px, local_y + box_h + 0.004, pz), size_enu=(box_w - 0.06, 0.025, box_w - 0.06), mat=soil_mat)
            y0, y1 = local_y + box_h + 0.014, local_y + box_h + 0.014 + tree_h
            hr = tree_w * 0.5
            _create_uv_quad(
                f"planter_{idx}_a",
                [(px - hr, -pz, y0), (px + hr, -pz, y0), (px + hr, -pz, y1), (px - hr, -pz, y1)],
                planter_mat,
                uvs=tree_uvs,
            )
            _create_uv_quad(
                f"planter_{idx}_b",
                [(px, -(pz - hr), y0), (px, -(pz + hr), y0), (px, -(pz + hr), y1), (px, -(pz - hr), y1)],
                planter_mat,
                uvs=tree_uvs,
            )

    # 7. Real Vilnius Old Town Double-Arm Curved Cast-Iron Streetlamps (matching frame_0076 & t_214) + Street Trash Bins
    def _add_curved_lamp_arm(prefix: str, bx: float, by: float, z_attach: float, reach_x: float, arch_h: float) -> tuple[float, float, float]:
        """Build a graceful segmented cast-iron arched scroll arm returning the pendant lamp head `(x, y_b, z_up)`."""
        n_seg = 7
        pts = []
        for k in range(n_seg + 1):
            t = k / float(n_seg)
            ax = bx + reach_x * t
            az = z_attach + math.sin(t * math.pi * 0.85) * arch_h - 0.14 * (t ** 2)
            pts.append((ax, by, az))
        for k in range(n_seg):
            p0 = np.asarray(pts[k])
            p1 = np.asarray(pts[k + 1])
            mid = 0.5 * (p0 + p1)
            d = p1 - p0
            seg_len = float(np.linalg.norm(d))
            bpy.ops.mesh.primitive_cylinder_add(vertices=8, radius=0.022, depth=seg_len + 0.015, location=tuple(mid))
            seg = bpy.context.active_object
            seg.name = f"{prefix}_arm_{k}"
            # Align cylinder Z axis with vector `d` in XZ plane (d[1] == 0)
            seg.rotation_euler = (0.0, math.atan2(d[0], d[2]), 0.0)
            seg.data.materials.append(iron_mat)
        # Decorative under-scroll brace
        b_mid = (bx + reach_x * 0.28, by, z_attach - 0.16)
        bpy.ops.mesh.primitive_cylinder_add(vertices=8, radius=0.014, depth=abs(reach_x) * 0.52, location=b_mid)
        brace = bpy.context.active_object
        brace.name = f"{prefix}_scroll"
        brace.rotation_euler = (0.0, math.radians(52 if reach_x > 0 else -52), 0.0)
        brace.data.materials.append(iron_mat)
        return pts[-1]

    for idx, light in enumerate(lights_data.get("lights", [])):
        px, py_up, pz_south = [float(v) for v in light["position_enu"]]
        cat = light.get("category", "streetlamp")
        if cat == "streetlamp":
            lamp_y, pole_h, globe_y = compute_streetlamp_vertical_layout(sample_y(px, pz_south), py_up)
            bx, by = px, -pz_south
            # Fluted stepped cast-iron pedestal base + tapered main pole + decorative crown finial
            bpy.ops.mesh.primitive_cylinder_add(vertices=10, radius=0.145, depth=0.34, location=(bx, by, lamp_y + 0.17))
            bpy.context.active_object.name = f"streetlamp_plinth_{idx}"
            bpy.context.active_object.data.materials.append(iron_mat)

            bpy.ops.mesh.primitive_cone_add(vertices=10, radius1=0.125, radius2=0.072, depth=0.78, location=(bx, by, lamp_y + 0.72))
            bpy.context.active_object.name = f"streetlamp_base_{idx}"
            bpy.context.active_object.data.materials.append(iron_mat)

            shaft_h = max(2.6, pole_h - 0.85)
            bpy.ops.mesh.primitive_cone_add(vertices=10, radius1=0.068, radius2=0.046, depth=shaft_h, location=(bx, by, lamp_y + 1.05 + shaft_h * 0.5))
            bpy.context.active_object.name = f"streetlamp_pole_{idx}"
            bpy.context.active_object.data.materials.append(iron_mat)

            top_z = lamp_y + 1.05 + shaft_h
            bpy.ops.mesh.primitive_cone_add(vertices=10, radius1=0.055, radius2=0.012, depth=0.34, location=(bx, by, top_z + 0.17))
            bpy.context.active_object.name = f"streetlamp_finial_{idx}"
            bpy.context.active_object.data.materials.append(iron_mat)

            # Iconic Vilnius double-arm curved S-scroll lanterns (roadside arm West -X + sidewalk arm East +X)
            arm_specs = (("road", -0.92, 0.36, top_z - 0.25), ("walk", +0.62, 0.28, top_z - 0.45))
            for tag, reach_x, arch_h, z_att in arm_specs:
                hx, hy, hz = _add_curved_lamp_arm(f"streetlamp_{idx}_{tag}", bx, by, z_att, reach_x, arch_h)
                # Downward-facing black bell dome hood + warm glowing pendant glass globe underneath
                bpy.ops.mesh.primitive_cone_add(vertices=12, radius1=0.22, radius2=0.04, depth=0.18, location=(hx, hy, hz - 0.04))
                bpy.context.active_object.name = f"streetlamp_hood_{idx}_{tag}"
                bpy.context.active_object.data.materials.append(iron_mat)
                bpy.ops.mesh.primitive_uv_sphere_add(segments=10, ring_count=8, radius=0.115, location=(hx, hy, hz - 0.18))
                bpy.context.active_object.name = f"streetlamp_globe_{idx}_{tag}"
                bpy.context.active_object.data.materials.append(bulb_mat)
        else:
            bx, by, bz = px, -pz_south, py_up
            bpy.ops.mesh.primitive_uv_sphere_add(segments=10, ring_count=6, radius=0.085, location=(bx, by, bz))
            l_obj = bpy.context.active_object
            l_obj.name = f"wall_lantern_{idx}"
            l_obj.data.materials.append(bulb_mat)

    # Authentic Vilnius Old Town black cast-iron street trash bins on the East sidewalk edge (frame_0048, 0065)
    for idx_b, (tx, tz) in enumerate(((4.15, -15.2), (4.15, 2.2))):
        ty = sample_y(tx, tz)
        _add_box(f"street_bin_body_{idx_b}", center_enu=(tx, ty + 0.42, tz), size_enu=(0.42, 0.84, 0.42), mat=iron_mat)
        _add_box(f"street_bin_cap_{idx_b}", center_enu=(tx, ty + 0.88, tz), size_enu=(0.46, 0.08, 0.46), mat=iron_mat)

    # 8. Textured Distant Street Corridor Horizon Continuation (reuses existing packed facade materials = 0 extra bytes!)
    cobble_reuse = bpy.data.materials.get("pbr_ground_cobblestone") or curb_mat
    sidewalk_reuse = bpy.data.materials.get("pbr_ground_sidewalk") or curb_mat
    mat_b1 = bpy.data.materials.get("pbr_facade_1_bldg_1_west_pinavija") or stone_mat
    mat_b2 = bpy.data.materials.get("pbr_facade_2_bldg_2_west_archway_daantonio") or stone_mat
    mat_b3 = bpy.data.materials.get("pbr_facade_3_bldg_3_east_north") or stone_mat
    mat_b4 = bpy.data.materials.get("pbr_facade_4_bldg_4_east_south") or stone_mat

    for tag, z_edge, z_far, y_edge, y_far, mat_w, mat_e in (
        ("north", -25.0, -76.0, sample_y(-1.0, -24.8), sample_y(-1.0, -24.8) - 0.65, mat_b1, mat_b3),
        ("south", 25.0, 76.0, sample_y(-1.0, 24.8), sample_y(-1.0, 24.8) + 0.65, mat_b2, mat_b4),
    ):
        # Roadway & sidewalks with guaranteed upward normals (+Z Blender / +Y ENU) for both North & South ends
        r_verts, r_uvs = build_horizon_ground_quad(-5.5, 3.5, z_edge, y_edge, z_far, y_far, tile_x_m=3.0, tile_z_m=3.0)
        _create_uv_quad(f"horizon_road_{tag}", r_verts, cobble_reuse, uvs=r_uvs)
        for s_tag, sx0, sx1 in (("w", -8.6, -5.5), ("e", 3.5, 6.2)):
            w_verts, w_uvs = build_horizon_ground_quad(sx0, sx1, z_edge, y_edge + 0.05, z_far, y_far + 0.05, tile_x_m=3.1, tile_z_m=4.2)
            _create_uv_quad(f"horizon_walk_{tag}_{s_tag}", w_verts, sidewalk_reuse, uvs=w_uvs)
        # Textured distant street-facing corridor walls with guaranteed street-facing normals & non-mirrored UVs
        z_wall_w0 = -26.2 if tag == "north" else 26.9
        z_wall_e0 = -30.4 if tag == "north" else 71.9
        for w_tag, x_w, z0_w, z1_w, m_use, face_east in (
            ("west", -8.32, z_wall_w0, z_far, mat_w, True),
            ("east", 5.60, z_wall_e0, z_far, mat_e, False),
        ):
            if abs(z1_w - z0_w) < 1.0:
                continue
            y_lo = min(y_edge, y_far) - 0.1
            y_hi = y_lo + 14.8
            f_verts, f_uvs = build_horizon_facade_quad(x_w, z0_w, z1_w, y_lo, y_hi, face_east=face_east, tile_w_m=26.0)
            _create_uv_quad(f"horizon_facade_{tag}_{w_tag}", f_verts, m_use, uvs=f_uvs)

    # Merge static decorative street furniture & horizon meshes by material to cut ~180 WebGL draw calls & glTF JSON overhead
    # while preserving every collision-contract mesh (`planter_box_*`, `planter_rim_*`, `curb_*`, `buildings_*`, `ground_*`, `arch23_*`).
    decor_prefixes = (
        "streetlamp_",
        "balcony_",
        "awning_",
        "sign_",
        "street_bin_",
        "gutter_grate_",
        "road_manhole_",
        "horizon_",
        "road_edge_stripe_",
    )
    decor_by_mat: dict[str, list[bpy.types.Object]] = {}
    for obj in list(bpy.data.objects):
        if obj.type != "MESH" or not obj.name.startswith(decor_prefixes):
            continue
        m_name = obj.data.materials[0].name if obj.data.materials else "default"
        decor_by_mat.setdefault(m_name, []).append(obj)
    merged_props = 0
    for m_name, objs in decor_by_mat.items():
        if len(objs) < 2:
            continue
        bpy.ops.object.select_all(action="DESELECT")
        for o in objs:
            o.select_set(True)
        bpy.context.view_layer.objects.active = objs[0]
        bpy.ops.object.join()
        bpy.context.active_object.name = f"street_decor_{m_name}"
        merged_props += len(objs) - 1
    if merged_props:
        print(f"Merged {merged_props} decorative street furniture/horizon meshes by material", flush=True)


def _enu_to_b(p: tuple[float, float, float]) -> tuple[float, float, float]:
    """Convert glTF ENU (x=East, y=Up, z=South) to Blender (x=East, y=-South, z=Up)."""
    return (float(p[0]), -float(p[2]), float(p[1]))


def _add_oriented_quad(
    bm: bmesh.types.BMesh,
    uv_layer: bmesh.types.BMLayerItem,
    pts_enu: list[tuple[float, float, float]],
    normal_hint_enu: tuple[float, float, float],
    uvs: tuple[tuple[float, float], ...] | None = None,
    *,
    smooth: bool = False,
) -> bmesh.types.BMFace:
    p0, p1, p2 = np.asarray(pts_enu[0]), np.asarray(pts_enu[1]), np.asarray(pts_enu[2])
    n = np.cross(p1 - p0, p2 - p0)
    ordered = list(pts_enu)
    ordered_uvs = list(uvs) if uvs is not None else [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    if float(np.dot(n, np.asarray(normal_hint_enu))) < 0.0:
        ordered = [ordered[0], ordered[3], ordered[2], ordered[1]]
        ordered_uvs = [ordered_uvs[0], ordered_uvs[3], ordered_uvs[2], ordered_uvs[1]]
    bverts = [bm.verts.new(_enu_to_b(p)) for p in ordered]
    face = bm.faces.new(bverts)
    face.smooth = smooth
    for loop, uv in zip(face.loops, ordered_uvs):
        loop[uv_layer].uv = uv
    return face


def _add_arch_ring_extrusion(
    name: str,
    *,
    x_outer: float,
    x_inner: float,
    z_center: float,
    hw_in: float,
    hw_out: float,
    y_bot: float,
    y_spring: float,
    ry_in: float,
    ry_out: float,
    mat: bpy.types.Material,
    n_arc: int = 24,
) -> bpy.types.Object:
    """Build a solid 3D arch surround collar (vertical stone jambs + curved semi-elliptical archivolt)."""
    x_lo, x_hi = min(x_outer, x_inner), max(x_outer, x_inner)

    # Profile polyline from South floor jamb -> South springline -> curved arch crown -> North springline -> North floor jamb
    in_pts: list[tuple[float, float]] = [(z_center + hw_in, y_bot)]
    out_pts: list[tuple[float, float]] = [(z_center + hw_out, y_bot)]
    for k in range(n_arc + 1):
        ang = math.pi * (k / float(n_arc))
        c, s = math.cos(ang), math.sin(ang)
        in_pts.append((z_center + hw_in * c, y_spring + ry_in * s))
        out_pts.append((z_center + hw_out * c, y_spring + ry_out * s))
    in_pts.append((z_center - hw_in, y_bot))
    out_pts.append((z_center - hw_out, y_bot))

    mesh = bpy.data.meshes.new(name)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    bm = bmesh.new()
    uv = bm.loops.layers.uv.verify()

    for i in range(len(in_pts) - 1):
        z_i0, y_i0 = in_pts[i]
        z_i1, y_i1 = in_pts[i + 1]
        z_o0, y_o0 = out_pts[i]
        z_o1, y_o1 = out_pts[i + 1]
        is_curved = 1 <= i <= n_arc

        # Front (+X) and Back (-X) ring faces
        _add_oriented_quad(
            bm, uv,
            [(x_hi, y_i0, z_i0), (x_hi, y_o0, z_o0), (x_hi, y_o1, z_o1), (x_hi, y_i1, z_i1)],
            (1.0, 0.0, 0.0),
            smooth=False,
        )
        _add_oriented_quad(
            bm, uv,
            [(x_lo, y_i0, z_i0), (x_lo, y_i1, z_i1), (x_lo, y_o1, z_o1), (x_lo, y_o0, z_o0)],
            (-1.0, 0.0, 0.0),
            smooth=False,
        )
        # Inner intrados face (pointing inward toward tunnel center axis)
        zm = 0.5 * (z_i0 + z_i1)
        ym = 0.5 * (y_i0 + y_i1)
        in_dir_z = z_center - zm
        in_dir_y = (y_spring - ym) if is_curved else 0.0
        _add_oriented_quad(
            bm, uv,
            [(x_lo, y_i0, z_i0), (x_hi, y_i0, z_i0), (x_hi, y_i1, z_i1), (x_lo, y_i1, z_i1)],
            (0.0, in_dir_y, in_dir_z),
            smooth=is_curved,
        )
        # Outer extrados face (pointing outward away from tunnel center axis)
        _add_oriented_quad(
            bm, uv,
            [(x_lo, y_o0, z_o0), (x_lo, y_o1, z_o1), (x_hi, y_o1, z_o1), (x_hi, y_o0, z_o0)],
            (0.0, -in_dir_y, -in_dir_z),
            smooth=is_curved,
        )

    bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=1e-4)
    bm.normal_update()
    bm.to_mesh(mesh)
    bm.free()
    obj.data.materials.append(mat)
    return obj


def _make_grained_masonry_material(
    name: str,
    rgba: tuple[float, float, float, float],
    *,
    roughness: float = 0.85,
    metallic: float = 0.02,
    normal_path: Path | None = None,
    normal_strength: float = 0.42,
) -> bpy.types.Material:
    """Create a matte architectural stone/plaster material reusing an already-packed normal map (0 extra GLB bytes)."""
    mat = bpy.data.materials.new(name=name)
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = rgba
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    if normal_path is not None and normal_path.is_file():
        tex_nrm = nt.nodes.new("ShaderNodeTexImage")
        tex_nrm.location = (-360, -260)
        tex_nrm.image = load_image(normal_path, colorspace="Non-Color")
        nrm_node = nt.nodes.new("ShaderNodeNormalMap")
        nrm_node.location = (-60, -260)
        nrm_node.inputs["Strength"].default_value = normal_strength
        nt.links.new(tex_nrm.outputs["Color"], nrm_node.inputs["Color"])
        nt.links.new(nrm_node.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def _assign_world_box_uvs(obj: bpy.types.Object, tile_m: float = 2.4) -> None:
    """Assign clean metric triplanar-style UVs to a box mesh so reused stone/plaster normal maps never stretch."""
    bpy.context.view_layer.update()
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    uv = bm.loops.layers.uv.verify()
    mat_w = obj.matrix_world
    for face in bm.faces:
        n = face.normal
        ax, ay, az = abs(n.x), abs(n.y), abs(n.z)
        for loop in face.loops:
            p = mat_w @ loop.vert.co
            if ax >= ay and ax >= az:
                loop[uv].uv = (p.y / tile_m, p.z / tile_m)
            elif ay >= ax and ay >= az:
                loop[uv].uv = (p.x / tile_m, p.z / tile_m)
            else:
                loop[uv].uv = (p.x / tile_m, p.y / tile_m)
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()


def add_arch23_walkin_tunnel_and_courtyard(
    ground_obj: bpy.types.Object,
    x_front: float,
    pbr_dir: Path,
    pbr_manifest: dict[str, Any],
    spec: dict[str, float] = ARCH23_SPEC,
) -> None:
    """Build a real 3D walk-in vaulted passage & Old Town courtyard behind the carved Vilniaus g. 23 arch."""
    zc = float(spec["z_center"])
    hw = float(spec["half_w"])
    ys = float(spec["y_spring"])
    ry = float(spec["ry"])
    collar_w = float(spec["collar_w"])
    t_depth = float(spec["tunnel_depth"])
    cy_depth = float(spec["courtyard_depth"])
    cy_hw = float(spec["courtyard_half_w"])
    cy_h = float(spec["courtyard_height"])

    x_back = x_front - t_depth
    x_cy_back = x_back - cy_depth

    # Reuse already-packed fine granite normal map (`ground_sidewalk_normal.png`) for tactile stone/plaster grain (0 extra bytes!)
    sidewalk_nrm_name = ((pbr_manifest.get("materials") or {}).get("ground_sidewalk") or {}).get("normal")
    stone_nrm_path = (pbr_dir / sidewalk_nrm_name) if sidewalk_nrm_name else None

    cobble_mat = bpy.data.materials.get("pbr_ground_cobblestone") or make_simple_material(
        "pbr_arch23_cobble_fallback", (0.24, 0.24, 0.26, 1.0), roughness=0.35
    )
    iron_mat = bpy.data.materials.get("pbr_cast_iron") or make_simple_material(
        "pbr_arch23_iron", (0.055, 0.06, 0.07, 1.0), roughness=0.40, metallic=0.84
    )
    bulb_mat = bpy.data.materials.get("pbr_lamp_bulb_warm") or make_simple_material(
        "pbr_arch23_bulb", (1.0, 0.88, 0.65, 1.0), roughness=0.15, emission=(1.0, 0.76, 0.42, 1.0), emission_strength=6.0
    )
    limestone_mat = _make_grained_masonry_material(
        "pbr_arch23_limestone", (0.44, 0.39, 0.32, 1.0), roughness=0.86, metallic=0.02, normal_path=stone_nrm_path, normal_strength=0.62
    )
    tunnel_plaster_mat = _make_grained_masonry_material(
        "pbr_arch23_tunnel_plaster", (0.44, 0.38, 0.31, 1.0), roughness=0.88, metallic=0.01, normal_path=stone_nrm_path, normal_strength=0.38
    )
    courtyard_plaster_mat = _make_grained_masonry_material(
        "pbr_arch23_courtyard_plaster", (0.68, 0.62, 0.52, 1.0), roughness=0.86, metallic=0.01, normal_path=stone_nrm_path, normal_strength=0.35
    )
    plinth_mat = _make_grained_masonry_material(
        "pbr_arch23_plinth_stone", (0.34, 0.30, 0.26, 1.0), roughness=0.86, metallic=0.02, normal_path=stone_nrm_path, normal_strength=0.50
    )
    door_mat = make_simple_material("pbr_arch23_door_slate", (0.20, 0.23, 0.27, 1.0), roughness=0.56, metallic=0.06)
    door_panel_mat = make_simple_material("pbr_arch23_door_panel", (0.16, 0.19, 0.22, 1.0), roughness=0.52, metallic=0.06)
    brass_mat = make_simple_material("pbr_arch23_brass", (0.72, 0.56, 0.26, 1.0), roughness=0.32, metallic=0.85)
    trim_white_mat = make_simple_material("pbr_arch23_window_trim", (0.84, 0.82, 0.77, 1.0), roughness=0.58, metallic=0.02)
    eave_mat = make_simple_material("pbr_arch23_eave_slate", (0.15, 0.14, 0.14, 1.0), roughness=0.68, metallic=0.12)
    # Prefix `pbr_facade_` so viewer Day/Night controller scales courtyard window glow automatically
    courtyard_window_glow_mat = make_simple_material(
        "pbr_facade_arch23_courtyard_window",
        (0.24, 0.23, 0.22, 1.0),
        roughness=0.14,
        metallic=0.08,
        emission=(1.0, 0.78, 0.45, 1.0),
        emission_strength=1.0,
    )

    def add_grained_box(
        name: str,
        *,
        center_enu: tuple[float, float, float],
        size_enu: tuple[float, float, float],
        mat: bpy.types.Material,
        tile_m: float = 2.2,
    ) -> bpy.types.Object:
        obj = _add_box(name, center_enu=center_enu, size_enu=size_enu, mat=mat)
        _assign_world_box_uvs(obj, tile_m=tile_m)
        return obj

    # Sample exact LiDAR ground_50m.glb heights across the tunnel + courtyard so floor never clips or floats
    g_verts = np.array([[v.co.x, v.co.z, -v.co.y] for v in ground_obj.data.vertices], dtype=np.float64)
    in_patch = (
        (g_verts[:, 0] >= x_cy_back - 2.0)
        & (g_verts[:, 0] <= x_front + 2.5)
        & (g_verts[:, 2] >= zc - cy_hw - 2.0)
        & (g_verts[:, 2] <= zc + cy_hw + 2.0)
    )
    patch_pts = g_verts[in_patch] if np.any(in_patch) else g_verts

    def sample_floor_y(x_g: float, z_g: float) -> float:
        d2 = (patch_pts[:, 0] - x_g) ** 2 + (patch_pts[:, 2] - z_g) ** 2
        k = min(6, len(d2))
        idx = np.argpartition(d2, k - 1)[:k]
        w = 1.0 / (np.sqrt(d2[idx]) + 0.08)
        y_idw = float(np.sum(w * patch_pts[idx, 1]) / np.sum(w))
        near = d2 <= 0.45 ** 2
        y_local_max = float(np.max(patch_pts[near, 1])) if np.any(near) else y_idw
        # Sit +3.5 cm proud of LiDAR ground_50m.glb (matches collider.sampleGroundY +4.0 cm sidewalk offset)
        return max(y_idw + 0.035, y_local_max + 0.018)

    y_entry = sample_floor_y(x_front, zc)
    y_back_floor = sample_floor_y(x_back, zc)
    y_cy_floor = sample_floor_y(x_cy_back + 0.4, zc)

    # 1. Sculpted 3D limestone archivolt surround collars (stepped 3cm proud of inner tunnel plaster -> 0 Z-fighting!)
    collar_f = _add_arch_ring_extrusion(
        "arch23_collar_front",
        x_outer=x_front + 0.11,
        x_inner=x_front - 0.28,
        z_center=zc,
        hw_in=hw - 0.03,
        hw_out=hw + collar_w,
        y_bot=y_entry - 0.15,
        y_spring=ys,
        ry_in=ry - 0.03,
        ry_out=ry + collar_w,
        mat=limestone_mat,
        n_arc=24,
    )
    _assign_world_box_uvs(collar_f, tile_m=2.0)
    # Sculpted keystone seated neatly in the arch crown
    add_grained_box(
        "arch23_keystone_front",
        center_enu=(x_front + 0.09, ys + ry + collar_w * 0.48, zc),
        size_enu=(0.14, collar_w * 1.02, 0.36),
        mat=limestone_mat,
        tile_m=1.8,
    )
    collar_b = _add_arch_ring_extrusion(
        "arch23_collar_back",
        x_outer=x_back - 0.11,
        x_inner=x_back + 0.20,
        z_center=zc,
        hw_in=hw - 0.03,
        hw_out=hw + 0.32,
        y_bot=y_back_floor - 0.15,
        y_spring=ys,
        ry_in=ry - 0.03,
        ry_out=ry + 0.32,
        mat=limestone_mat,
        n_arc=24,
    )
    _assign_world_box_uvs(collar_b, tile_m=2.0)

    # 2. Structural tunnel side walls (`arch23_wall_n` & `arch23_wall_s` — Box3 bounds drive collision.js portal!)
    wall_thick = 0.22
    add_grained_box(
        "arch23_wall_n",
        center_enu=(0.5 * (x_front + x_back), 0.5 * ys, zc - hw - wall_thick * 0.5),
        size_enu=(t_depth, ys + 0.2, wall_thick),
        mat=tunnel_plaster_mat,
        tile_m=2.6,
    )
    add_grained_box(
        "arch23_wall_s",
        center_enu=(0.5 * (x_front + x_back), 0.5 * ys, zc + hw + wall_thick * 0.5),
        size_enu=(t_depth, ys + 0.2, wall_thick),
        mat=tunnel_plaster_mat,
        tile_m=2.6,
    )

    # 3. Smooth curved barrel-vault ceiling (`arch23_vault` — Box3.max.y drives portal headroom in collision.js!)
    v_mesh = bpy.data.meshes.new("arch23_vault")
    v_obj = bpy.data.objects.new("arch23_vault", v_mesh)
    bpy.context.collection.objects.link(v_obj)
    bm_v = bmesh.new()
    uv_v = bm_v.loops.layers.uv.verify()
    n_v = 24
    for k in range(n_v):
        a0 = math.pi * (k / float(n_v))
        a1 = math.pi * ((k + 1) / float(n_v))
        z0, y0 = zc + hw * math.cos(a0), ys + ry * math.sin(a0)
        z1, y1 = zc + hw * math.cos(a1), ys + ry * math.sin(a1)
        am = 0.5 * (a0 + a1)
        u_a0, u_a1 = (a0 * hw) / 2.4, (a1 * hw) / 2.4
        _add_oriented_quad(
            bm_v,
            uv_v,
            [(x_front, y0, z0), (x_back, y0, z0), (x_back, y1, z1), (x_front, y1, z1)],
            (0.0, -math.sin(am), -math.cos(am)),
            uvs=((0.0, u_a0), (t_depth / 2.4, u_a0), (t_depth / 2.4, u_a1), (0.0, u_a1)),
            smooth=True,
        )
    bmesh.ops.remove_doubles(bm_v, verts=bm_v.verts[:], dist=1e-4)
    bm_v.normal_update()
    bm_v.to_mesh(v_mesh)
    bm_v.free()
    v_obj.data.materials.append(tunnel_plaster_mat)

    # 4. Three projecting stone pilasters + curved transverse ceiling ribs + lower stone plinth + open wrought-iron gates
    for idx, frac in enumerate((0.24, 0.50, 0.76)):
        rx = x_front - frac * t_depth
        rib_obj = _add_arch_ring_extrusion(
            f"arch23_rib_{idx}",
            x_outer=rx + 0.13,
            x_inner=rx - 0.13,
            z_center=zc,
            hw_in=hw - 0.10,
            hw_out=hw + 0.04,
            y_bot=sample_floor_y(rx, zc) - 0.10,
            y_spring=ys,
            ry_in=ry - 0.10,
            ry_out=ry + 0.04,
            mat=limestone_mat,
            n_arc=20,
        )
        _assign_world_box_uvs(rib_obj, tile_m=2.0)
    for side, z_p in (("n", zc - hw + 0.035), ("s", zc + hw - 0.035)):
        add_grained_box(
            f"arch23_plinth_{side}",
            center_enu=(0.5 * (x_front + x_back), 0.90, z_p),
            size_enu=(t_depth - 0.56, 1.76, 0.065),
            mat=plinth_mat,
            tile_m=2.0,
        )
        # Authentic open wrought-iron courtyard gate frame folded subtly deeper inside the tunnel jamb
        z_gate = z_p + (0.042 if side == "n" else -0.042)
        gx0, gx1 = x_front - 0.55, x_front - 1.55
        gxm = 0.5 * (gx0 + gx1)
        gy0, gy1 = y_entry + 0.10, y_entry + 2.45
        gh = gy1 - gy0
        gw = abs(gx0 - gx1)
        _add_box(f"arch23_gate_{side}_post_a", center_enu=(gx0, gy0 + gh * 0.5, z_gate), size_enu=(0.055, gh, 0.045), mat=iron_mat)
        _add_box(f"arch23_gate_{side}_post_b", center_enu=(gx1, gy0 + gh * 0.5, z_gate), size_enu=(0.055, gh, 0.045), mat=iron_mat)
        for ry_frac in (0.02, 0.28, 0.62, 0.98):
            _add_box(
                f"arch23_gate_{side}_rail_{ry_frac:.2f}",
                center_enu=(gxm, gy0 + gh * ry_frac, z_gate),
                size_enu=(gw, 0.048, 0.042),
                mat=iron_mat,
            )
        # Solid lower kick-plate at very bottom (classic Vilnius carriage gate) + slender wrought-iron bars above
        _add_box(f"arch23_gate_{side}_kick", center_enu=(gxm, gy0 + gh * 0.15, z_gate), size_enu=(gw - 0.06, gh * 0.24, 0.025), mat=iron_mat)
        for b_i in range(1, 6):
            bx_bar = gx0 - gw * (b_i / 6.0)
            _add_box(f"arch23_gate_{side}_bar_{b_i}", center_enu=(bx_bar, gy0 + gh * 0.50, z_gate), size_enu=(0.024, gh - 0.04, 0.024), mat=iron_mat)

    # 5. Hanging Old Town wrought-iron tunnel lantern suspended from the central vault crown
    lx = x_front - 0.50 * t_depth
    ly_bulb = ys + ry - 0.54
    _add_box("arch23_lantern_rod", center_enu=(lx, ys + ry - 0.22, zc), size_enu=(0.04, 0.44, 0.04), mat=iron_mat)
    _add_box("arch23_lantern_cap", center_enu=(lx, ly_bulb + 0.18, zc), size_enu=(0.34, 0.08, 0.34), mat=iron_mat)
    _add_box("arch23_lantern_base", center_enu=(lx, ly_bulb - 0.18, zc), size_enu=(0.24, 0.05, 0.24), mat=iron_mat)
    for dx in (-0.11, 0.11):
        for dz in (-0.11, 0.11):
            _add_box(
                f"arch23_lantern_strut_{dx:+.2f}_{dz:+.2f}",
                center_enu=(lx + dx, ly_bulb, zc + dz),
                size_enu=(0.025, 0.34, 0.025),
                mat=iron_mat,
            )
    bpy.ops.mesh.primitive_uv_sphere_add(segments=12, ring_count=8, radius=0.11, location=_enu_to_b((lx, ly_bulb, zc)))
    lb_obj = bpy.context.active_object
    lb_obj.name = "arch23_lantern_bulb"
    lb_obj.data.materials.append(bulb_mat)

    # 6. Continuous sloped wet cobblestone floor through tunnel + courtyard (follows LiDAR slope +3.5 cm)
    fl_mesh = bpy.data.meshes.new("arch23_floor")
    fl_obj = bpy.data.objects.new("arch23_floor", fl_mesh)
    bpy.context.collection.objects.link(fl_obj)
    bm_fl = bmesh.new()
    uv_fl = bm_fl.loops.layers.uv.verify()
    tile_m = 2.8

    def add_floor_grid(x0: float, x1: float, nx: int, z0: float, z1: float, nz: int) -> None:
        xs = np.linspace(x0, x1, nx + 1)
        zs = np.linspace(z0, z1, nz + 1)
        for ix in range(nx):
            for iz in range(nz):
                xa, xb = float(xs[ix]), float(xs[ix + 1])
                za, zb = float(zs[iz]), float(zs[iz + 1])
                pts = [
                    (xa, sample_floor_y(xa, za), za),
                    (xb, sample_floor_y(xb, za), za),
                    (xb, sample_floor_y(xb, zb), zb),
                    (xa, sample_floor_y(xa, zb), zb),
                ]
                uvs = tuple((p[0] / tile_m, -p[2] / tile_m) for p in pts)
                _add_oriented_quad(bm_fl, uv_fl, pts, (0.0, 1.0, 0.0), uvs=uvs, smooth=True)

    # Tunnel cobblestone strip (slight +0.16 m overlap into sidewalk threshold with subtle bevel)
    add_floor_grid(x_front + 0.16, x_back, 14, zc - hw - 0.06, zc + hw + 0.06, 4)
    # Rear courtyard cobblestone plaza
    add_floor_grid(x_back, x_cy_back - 0.04, 10, zc - cy_hw - 0.06, zc + cy_hw + 0.06, 8)
    bmesh.ops.remove_doubles(bm_fl, verts=bm_fl.verts[:], dist=1e-4)
    bm_fl.normal_update()
    bm_fl.to_mesh(fl_mesh)
    bm_fl.free()
    fl_obj.data.materials.append(cobble_mat)

    # 7. Real 3D Old Town Courtyard Enclosure (structural walls drive collision.js courtyard bounds!)
    cy_wall_t = 0.24
    # Rear courtyard facade facing +X (straight ahead as seen from Vilniaus g.!)
    add_grained_box(
        "arch23_courtyard_back",
        center_enu=(x_cy_back - cy_wall_t * 0.5, 0.5 * cy_h, zc),
        size_enu=(cy_wall_t, cy_h, cy_hw * 2.0 + cy_wall_t * 2.0),
        mat=courtyard_plaster_mat,
        tile_m=2.6,
    )
    # North & South flanking courtyard walls
    add_grained_box(
        "arch23_courtyard_wall_n",
        center_enu=(0.5 * (x_back + x_cy_back), 0.5 * cy_h, zc - cy_hw - cy_wall_t * 0.5),
        size_enu=(cy_depth + 0.2, cy_h, cy_wall_t),
        mat=courtyard_plaster_mat,
        tile_m=2.6,
    )
    add_grained_box(
        "arch23_courtyard_wall_s",
        center_enu=(0.5 * (x_back + x_cy_back), 0.5 * cy_h, zc + cy_hw + cy_wall_t * 0.5),
        size_enu=(cy_depth + 0.2, cy_h, cy_wall_t),
        mat=courtyard_plaster_mat,
        tile_m=2.6,
    )
    # Rear wall of bldg_2 facing -X into the courtyard (overlap extends strictly outward, zero bore intrusion)
    side_wing_w = cy_hw - hw
    add_grained_box(
        "arch23_courtyard_return_n",
        center_enu=(x_back + 0.14, 0.5 * cy_h, zc - hw - side_wing_w * 0.5 - 0.05),
        size_enu=(0.28, cy_h, side_wing_w + 0.1),
        mat=courtyard_plaster_mat,
        tile_m=2.6,
    )
    add_grained_box(
        "arch23_courtyard_return_s",
        center_enu=(x_back + 0.14, 0.5 * cy_h, zc + hw + side_wing_w * 0.5 + 0.05),
        size_enu=(0.28, cy_h, side_wing_w + 0.1),
        mat=courtyard_plaster_mat,
        tile_m=2.6,
    )
    # Spandrel wall closing the space between the curved tunnel vault and upper rear courtyard wall
    sp_mesh = bpy.data.meshes.new("arch23_courtyard_return_spandrel")
    sp_obj = bpy.data.objects.new("arch23_courtyard_return_spandrel", sp_mesh)
    bpy.context.collection.objects.link(sp_obj)
    bm_sp = bmesh.new()
    uv_sp = bm_sp.loops.layers.uv.verify()
    n_sp = 24
    for k in range(n_sp):
        a0 = math.pi * (k / float(n_sp))
        a1 = math.pi * ((k + 1) / float(n_sp))
        z0, y0 = zc + hw * math.cos(a0), ys + ry * math.sin(a0)
        z1, y1 = zc + hw * math.cos(a1), ys + ry * math.sin(a1)
        _add_oriented_quad(
            bm_sp, uv_sp,
            [(x_back, y0, z0), (x_back, cy_h, z0), (x_back, cy_h, z1), (x_back, y1, z1)],
            (-1.0, 0.0, 0.0),
            uvs=((z0 / 2.6, y0 / 2.6), (z0 / 2.6, cy_h / 2.6), (z1 / 2.6, cy_h / 2.6), (z1 / 2.6, y1 / 2.6)),
        )
    bmesh.ops.remove_doubles(bm_sp, verts=bm_sp.verts[:], dist=1e-4)
    bm_sp.normal_update()
    bm_sp.to_mesh(sp_mesh)
    bm_sp.free()
    sp_obj.data.materials.append(courtyard_plaster_mat)

    # 8. Authentic 3D Vilnius Courtyard Facade Details on `arch23_courtyard_back` (matching Vilniaus g. 23 courtyard)
    fx = x_cy_back
    dz_door = zc - 0.42
    door_w, door_h = 1.46, 2.86
    # Split stone plinth cleanly around the doorway so the lower door panels stay completely uncovered!
    z_cy_n, z_cy_s = zc - cy_hw, zc + cy_hw
    z_dn, z_ds = dz_door - door_w * 0.5 - 0.14, dz_door + door_w * 0.5 + 0.14
    add_grained_box("arch23_cy_plinth_n", center_enu=(fx + 0.05, y_cy_floor + 0.34, 0.5 * (z_cy_n + z_dn)), size_enu=(0.10, 0.72, max(0.2, z_dn - z_cy_n)), mat=plinth_mat, tile_m=2.0)
    add_grained_box("arch23_cy_plinth_s", center_enu=(fx + 0.05, y_cy_floor + 0.34, 0.5 * (z_ds + z_cy_s)), size_enu=(0.10, 0.72, max(0.2, z_cy_s - z_ds)), mat=plinth_mat, tile_m=2.0)
    add_grained_box("arch23_cy_belt", center_enu=(fx + 0.09, 4.95, zc), size_enu=(0.18, 0.18, cy_hw * 2.0), mat=limestone_mat, tile_m=2.0)
    add_grained_box("arch23_cy_cornice", center_enu=(fx + 0.16, 9.65, zc), size_enu=(0.32, 0.24, cy_hw * 2.0), mat=limestone_mat, tile_m=2.0)
    _add_box("arch23_cy_eave_roof", center_enu=(fx + 0.38, 9.95, zc), size_enu=(0.95, 0.16, cy_hw * 2.0), mat=eave_mat)

    # Slate-grey paneled double door with recessed 3-piece surround, molded leaf panels, brass handles & warm lit transom
    _add_box("arch23_cy_door_jamb_n", center_enu=(fx + 0.075, y_cy_floor + door_h * 0.5 + 0.05, dz_door - door_w * 0.5 - 0.06), size_enu=(0.15, door_h + 0.12, 0.12), mat=trim_white_mat)
    _add_box("arch23_cy_door_jamb_s", center_enu=(fx + 0.075, y_cy_floor + door_h * 0.5 + 0.05, dz_door + door_w * 0.5 + 0.06), size_enu=(0.15, door_h + 0.12, 0.12), mat=trim_white_mat)
    _add_box("arch23_cy_door_lintel", center_enu=(fx + 0.075, y_cy_floor + door_h + 0.10, dz_door), size_enu=(0.16, 0.12, door_w + 0.24), mat=trim_white_mat)
    _add_box("arch23_cy_door_slab", center_enu=(fx + 0.035, y_cy_floor + 1.15, dz_door), size_enu=(0.07, 2.24, door_w), mat=door_mat)
    for side_sign in (-1.0, 1.0):
        z_leaf = dz_door + side_sign * (door_w * 0.25)
        _add_box(f"arch23_cy_door_panel_hi_{side_sign:+.0f}", center_enu=(fx + 0.075, y_cy_floor + 1.62, z_leaf), size_enu=(0.025, 0.88, door_w * 0.34), mat=door_panel_mat)
        _add_box(f"arch23_cy_door_panel_lo_{side_sign:+.0f}", center_enu=(fx + 0.075, y_cy_floor + 0.62, z_leaf), size_enu=(0.025, 0.72, door_w * 0.34), mat=door_panel_mat)
        _add_box(f"arch23_cy_door_handle_{side_sign:+.0f}", center_enu=(fx + 0.095, y_cy_floor + 1.08, dz_door + side_sign * 0.09), size_enu=(0.04, 0.14, 0.03), mat=brass_mat)
    _add_box("arch23_cy_door_transom_bar", center_enu=(fx + 0.065, y_cy_floor + 2.28, dz_door), size_enu=(0.09, 0.08, door_w), mat=trim_white_mat)
    _add_box("arch23_cy_door_seam", center_enu=(fx + 0.08, y_cy_floor + 1.15, dz_door), size_enu=(0.03, 2.20, 0.035), mat=iron_mat)
    _add_box("arch23_cy_door_transom", center_enu=(fx + 0.03, y_cy_floor + 2.58, dz_door), size_enu=(0.05, 0.54, door_w - 0.06), mat=courtyard_window_glow_mat)
    _add_box("arch23_cy_door_hood", center_enu=(fx + 0.36, y_cy_floor + door_h + 0.26, dz_door), size_enu=(0.74, 0.08, door_w + 0.54), mat=iron_mat)
    _add_box("arch23_cy_door_step", center_enu=(fx + 0.24, y_cy_floor + 0.05, dz_door), size_enu=(0.48, 0.10, door_w + 0.36), mat=plinth_mat)
    bpy.ops.mesh.primitive_uv_sphere_add(
        segments=10, ring_count=6, radius=0.07,
        location=_enu_to_b((fx + 0.22, y_cy_floor + door_h + 0.07, dz_door)),
    )
    dl_obj = bpy.context.active_object
    dl_obj.name = "arch23_cy_door_lantern"
    dl_obj.data.materials.append(bulb_mat)

    # Helper for recessed 3D Old Town courtyard windows with open 4-sided frame, mullions, limestone sills & glowing glass
    def add_cy_window(wname: str, z_w: float, y_center: float, ww: float, wh: float) -> None:
        ft = 0.09
        _add_box(f"{wname}_glass", center_enu=(fx + 0.025, y_center, z_w), size_enu=(0.04, wh, ww), mat=courtyard_window_glow_mat)
        _add_box(f"{wname}_jamb_n", center_enu=(fx + 0.07, y_center, z_w - ww * 0.5 - ft * 0.5), size_enu=(0.14, wh + ft * 2.0, ft), mat=trim_white_mat)
        _add_box(f"{wname}_jamb_s", center_enu=(fx + 0.07, y_center, z_w + ww * 0.5 + ft * 0.5), size_enu=(0.14, wh + ft * 2.0, ft), mat=trim_white_mat)
        _add_box(f"{wname}_lintel", center_enu=(fx + 0.07, y_center + wh * 0.5 + ft * 0.5, z_w), size_enu=(0.14, ft, ww + ft * 2.0), mat=trim_white_mat)
        _add_box(f"{wname}_mullion_v", center_enu=(fx + 0.06, y_center, z_w), size_enu=(0.05, wh, 0.05), mat=trim_white_mat)
        _add_box(f"{wname}_mullion_h", center_enu=(fx + 0.06, y_center + wh * 0.18, z_w), size_enu=(0.05, 0.05, ww), mat=trim_white_mat)
        _add_box(f"{wname}_sill", center_enu=(fx + 0.13, y_center - wh * 0.5 - 0.05, z_w), size_enu=(0.26, 0.10, ww + 0.28), mat=limestone_mat)

    # Ground-floor courtyard windows (left/South visible through arch + right/North)
    add_cy_window("arch23_cy_win_gf_s", zc + 1.55, y_cy_floor + 1.92, 1.12, 1.82)
    add_cy_window("arch23_cy_win_gf_n", zc - 2.35, y_cy_floor + 1.92, 1.12, 1.82)
    # 2nd-floor courtyard windows
    for idx_w, z_w in enumerate((zc - 2.35, zc - 0.42, zc + 1.55)):
        add_cy_window(f"arch23_cy_win_2f_{idx_w}", z_w, 6.95, 1.14, 1.95)

    # Sloped South-wing side eave roof jutting into the courtyard (authentic Vilnius Old Town courtyard silhouette)
    _add_box(
        "arch23_cy_side_eave_s",
        center_enu=(0.5 * (x_back + x_cy_back), 5.35, zc + cy_hw - 0.42),
        size_enu=(cy_depth - 0.3, 0.18, 0.88),
        mat=eave_mat,
    )

    # Merge static decorative arch23_* meshes by material to cut ~90 WebGL draw calls while preserving
    # the 6 collision-contract structural meshes (`arch23_wall_n/s`, `arch23_vault`, `arch23_courtyard_*`).
    keep_separate = {
        "arch23_wall_n",
        "arch23_wall_s",
        "arch23_vault",
        "arch23_courtyard_back",
        "arch23_courtyard_wall_n",
        "arch23_courtyard_wall_s",
        "arch23_floor",
    }
    by_mat: dict[str, list[bpy.types.Object]] = {}
    for obj in list(bpy.data.objects):
        if obj.type != "MESH" or not obj.name.startswith("arch23_") or obj.name in keep_separate:
            continue
        mat_name = obj.data.materials[0].name if obj.data.materials else "default"
        by_mat.setdefault(mat_name, []).append(obj)
    merged_count = 0
    for mat_name, objs in by_mat.items():
        if len(objs) < 2:
            continue
        bpy.ops.object.select_all(action="DESELECT")
        for o in objs:
            o.select_set(True)
        bpy.context.view_layer.objects.active = objs[0]
        bpy.ops.object.join()
        bpy.context.active_object.name = f"arch23_decor_{mat_name}"
        merged_count += len(objs) - 1

    print(
        f"Built 3D #23 vaulted tunnel (x={x_front:.2f}..{x_back:.2f}) & courtyard (x={x_back:.2f}..{x_cy_back:.2f}, "
        f"z={zc - cy_hw:.2f}..{zc + cy_hw:.2f}; merged {merged_count} decor meshes)",
        flush=True,
    )


def downscale_images_for_web_glb() -> None:
    """Downscale packed images in-memory prior to WebP glTF export for crisp close-ups within <6 MiB budget."""
    for img in bpy.data.images:
        w, h = img.size[0], img.size[1]
        if w <= 0 or h <= 0:
            continue
        nm = img.name.lower()
        if "prop_" in nm:
            max_edge = 640
        elif "_normal" in nm or "_mr" in nm:
            max_edge = 1024
        elif "ground_" in nm or "roof_" in nm:
            max_edge = 1024
        else:
            # Facade albedo & emissive stay crisp at 1600px wide for eye-level close-ups
            max_edge = 1600
        cur_max = max(w, h)
        if cur_max > max_edge:
            scale = max_edge / float(cur_max)
            nw = max(64, int(round(w * scale)))
            nh = max(64, int(round(h * scale)))
            img.scale(nw, nh)
            img.pack()


def main() -> int:
    args = parse_args()
    sq_man = json.loads((args.square_dir / "square_manifest.json").read_text(encoding="utf-8"))
    pbr_man = json.loads((args.pbr_dir / "pbr_manifest.json").read_text(encoding="utf-8"))
    lights_data = json.loads((args.pbr_dir / pbr_man["lights_file"]).read_text(encoding="utf-8"))

    clear_scene()
    bpy.ops.import_scene.gltf(filepath=str(args.square_dir / "buildings_lod2_50m.glb"))
    bpy.ops.import_scene.gltf(filepath=str(args.square_dir / "ground_50m.glb"))

    walls_obj = bpy.data.objects.get("buildings_walls_lod2")
    roofs_obj = bpy.data.objects.get("buildings_roofs_lod2")
    ground_obj = bpy.data.objects.get("ground_50m")
    if not all((walls_obj, roofs_obj, ground_obj)):
        raise RuntimeError(f"Expected imported glTF objects missing; found {list(bpy.data.objects.keys())}")

    arch23_front_x = process_buildings(walls_obj, roofs_obj, sq_man["buildings"], args.pbr_dir, pbr_man)
    process_ground(ground_obj, args.pbr_dir, pbr_man)
    add_architectural_relief_and_props(
        args.pbr_dir,
        pbr_man,
        lights_data,
        ground_obj=ground_obj,
        ground_y_m=float(sq_man.get("stats", {}).get("ground_median_y_m", 0.14)),
    )
    add_arch23_walkin_tunnel_and_courtyard(ground_obj, arch23_front_x, args.pbr_dir, pbr_man)

    sun_data = bpy.data.lights.new(name="VilniusSun", type="SUN")
    sun_data.energy = 2.5
    sun_obj = bpy.data.objects.new(name="VilniusSun", object_data=sun_data)
    sun_obj.rotation_euler = (math.radians(48), math.radians(15), math.radians(-35))
    bpy.context.collection.objects.link(sun_obj)

    args.out_blend.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(args.out_blend))
    print(f"Saved full-2K Blender scene -> {args.out_blend} ({args.out_blend.stat().st_size / 1_048_576:.2f} MiB)", flush=True)

    downscale_images_for_web_glb()
    args.out_glb.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.export_scene.gltf(
        filepath=str(args.out_glb),
        export_format="GLB",
        export_yup=True,
        export_materials="EXPORT",
        export_image_format="WEBP",
        export_image_quality=76,
        export_texcoords=True,
        export_normals=True,
        export_lights=False,
    )
    glb_mb = args.out_glb.stat().st_size / 1_048_576
    print(f"Exported compact WebP PBR GLB -> {args.out_glb} ({glb_mb:.2f} MiB)", flush=True)
    if glb_mb > float(args.max_glb_mb):
        raise RuntimeError(f"Exported GLB ({glb_mb:.2f} MiB) exceeded --max-glb-mb={args.max_glb_mb:.2f} MiB budget!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
