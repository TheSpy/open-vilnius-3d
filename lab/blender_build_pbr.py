#!/usr/bin/env python3
"""Headless Blender 5.3+ builder: turns 50m LiDAR ground + LoD2.2 buildings + Gemini/Nano Banana 3 PBR textures
into a production-grade, <8 MiB metric `enu_yup_rhs` PBR glTF (`vilnius_50m_pbr.glb`) + native `.blend` scene.

Features:
  - Exact 2025 NŽT LiDAR `ground_50m.glb` + LoD2.2 `buildings_lod2_50m.glb` coordinates (`enu_yup_rhs`).
  - Metric wall UVs + razor-straight 0.5m grid granite curb separation (zero sawtooth).
  - Physical 3D architectural relief: Pinavija red slanted awning, Da Antonio slanted charcoal awnings,
    and projecting 2nd-floor stone balconies with corbels above #23 archway, Pinavija, and East facades.
  - Nano Banana 3 alpha-cutout (`MASK`) street props: wrought-iron balcony railings, cross-card winter
    spruce planters, and historic Lithuanian hanging café blade signs + cast-iron streetlamps.
  - Full-resolution 2K textures packed into `.blend`, downscaled WebP textures packed into `.glb` with
    a fail-closed `--max-glb-mb 8.0` size budget check.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import bmesh
import bpy


def parse_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--square-dir", type=Path, required=True)
    ap.add_argument("--pbr-dir", type=Path, required=True)
    ap.add_argument("--out-glb", type=Path, required=True)
    ap.add_argument("--out-blend", type=Path, required=True)
    ap.add_argument("--max-glb-mb", type=float, default=8.0)
    return ap.parse_args(argv)


def clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def load_image(path: Path, *, colorspace: str = "sRGB") -> bpy.types.Image:
    img = bpy.data.images.load(str(path), check_existing=True)
    img.colorspace_settings.name = colorspace
    img.pack()
    return img


def make_pbr_material(
    name: str,
    *,
    albedo: Path,
    normal: Path | None = None,
    mr: Path | None = None,
    emissive: Path | None = None,
    normal_strength: float = 0.75,
    emissive_strength: float = 1.0,
    roughness_fallback: float = 0.75,
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (600, 0)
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

    # Hard threshold at 0.45 triggers clean glTF alphaMode="MASK" in Blender glTF exporter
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


def process_buildings(
    walls_obj: bpy.types.Object,
    roofs_obj: bpy.types.Object,
    buildings_meta: list[dict[str, Any]],
    pbr_dir: Path,
    pbr_manifest: dict[str, Any],
) -> None:
    walls_obj.data.materials.clear()
    for bidx in range(len(buildings_meta)):
        finfo = pbr_manifest["facades"][str(bidx)]
        mat = make_pbr_material(
            f"pbr_facade_{bidx}_{finfo['key']}",
            albedo=pbr_dir / finfo["albedo"],
            normal=pbr_dir / finfo["normal"],
            mr=pbr_dir / finfo["mr"],
            emissive=pbr_dir / finfo["emissive"],
            normal_strength=0.65,
            emissive_strength=1.0,
        )
        walls_obj.data.materials.append(mat)

    bm = bmesh.new()
    bm.from_mesh(walls_obj.data)
    bm.faces.ensure_lookup_table()
    uv_layer = bm.loops.layers.uv.verify()

    b_ranges = _compute_building_z_ranges(bm, buildings_meta)
    FACADE_TILE_W_M = 22.5
    FACADE_TILE_H_M = 13.2

    for face in bm.faces:
        c = face.calc_center_median()
        bidx = _find_building_index(c.x, -c.y, buildings_meta)
        face.material_index = bidx

        z_min_g, z_max_g, y_min_g, y_max_g = b_ranges.get(bidx, (-25.0, 25.0, 0.1, 14.5))
        base_y = max(y_min_g, 0.05)
        span_h = 11.8 if bidx == 2 else max(min(y_max_g - base_y, 16.5), FACADE_TILE_H_M)
        n = face.normal

        for loop in face.loops:
            vx, vy_b, vz_b = loop.vert.co.x, loop.vert.co.y, loop.vert.co.z
            z_g, y_g = -vy_b, vz_b
            if abs(n.x) >= abs(n.y):
                along_m = (z_max_g - z_g) if n.x > 0 else (z_g - z_min_g)
                wall_len = max(z_max_g - z_min_g, 1.0)
                u = (along_m / wall_len) if (bidx == 1 and wall_len <= 32.0) else (along_m / FACADE_TILE_W_M)
            else:
                u = (vx - buildings_meta[bidx]["bbox_enu_min"][0]) / FACADE_TILE_W_M

            v_raw = max(0.0, min(1.0, (y_g - base_y) / span_h))
            v = (0.09 + 0.91 * v_raw) if bidx == 2 else v_raw
            loop[uv_layer].uv = (u, v)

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


def process_ground(ground_obj: bpy.types.Object, pbr_dir: Path, pbr_manifest: dict[str, Any]) -> None:
    cinfo = pbr_manifest["materials"]["ground_cobblestone"]
    sinfo = pbr_manifest["materials"]["ground_sidewalk"]

    cobble_mat = make_pbr_material(
        "pbr_ground_cobblestone",
        albedo=pbr_dir / cinfo["albedo"],
        normal=pbr_dir / cinfo["normal"],
        mr=pbr_dir / cinfo["mr"],
        normal_strength=1.1,
        roughness_fallback=0.22,
    )
    sidewalk_mat = make_pbr_material(
        "pbr_ground_sidewalk",
        albedo=pbr_dir / sinfo["albedo"],
        normal=pbr_dir / sinfo["normal"],
        mr=pbr_dir / sinfo["mr"],
        normal_strength=0.7,
        roughness_fallback=0.35,
    )
    ground_obj.data.materials.clear()
    ground_obj.data.materials.append(cobble_mat)
    ground_obj.data.materials.append(sidewalk_mat)

    bm = bmesh.new()
    bm.from_mesh(ground_obj.data)
    uv_layer = bm.loops.layers.uv.verify()

    # Exact 0.5m ground_50m grid lines (-5.5m West curb, +3.5m East curb) for razor-straight curb edges
    for face in bm.faces:
        cx = face.calc_center_median().x
        is_road = -5.5 <= cx <= 3.5
        face.material_index = 0 if is_road else 1
        tile_m = 3.2 if is_road else 2.8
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
    # Convert glTF ENU (X, Y_up, Z_south) -> Blender Z-up (X, -Z_south, Y_up)
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(cx, -cz_s, cy_up))
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = (sx, sz_s, sy_up)
    if rot_z_deg:
        obj.rotation_euler = (0.0, 0.0, math.radians(rot_z_deg))
    bpy.ops.object.transform_apply(scale=True)
    obj.data.materials.append(mat)
    return obj


def add_architectural_relief_and_props(
    pbr_dir: Path,
    pbr_manifest: dict[str, Any],
    lights_data: dict[str, Any],
    ground_y_m: float = 0.14,
) -> None:
    """Add 3D awnings, recessed #23 archway piers/balcony, East balconies, Nano Banana 3 alpha props & streetlamps."""
    iron_mat = make_simple_material("pbr_cast_iron", (0.055, 0.06, 0.07, 1.0), roughness=0.40, metallic=0.84)
    curb_mat = make_simple_material("pbr_granite_curb", (0.40, 0.41, 0.42, 1.0), roughness=0.48, metallic=0.04)
    stone_mat = make_simple_material("pbr_vilnius_stone", (0.58, 0.52, 0.44, 1.0), roughness=0.84, metallic=0.02)
    concrete_mat = make_simple_material("pbr_balcony_slab", (0.45, 0.42, 0.37, 1.0), roughness=0.80, metallic=0.02)
    red_awning_mat = make_simple_material("pbr_awning_pinavija_red", (0.56, 0.06, 0.08, 1.0), roughness=0.76, metallic=0.02)
    dark_awning_mat = make_simple_material("pbr_awning_daantonio_dark", (0.07, 0.075, 0.085, 1.0), roughness=0.78, metallic=0.04)
    bulb_mat = make_simple_material(
        "pbr_lamp_bulb_warm",
        (1.0, 0.88, 0.65, 1.0),
        roughness=0.15,
        metallic=0.0,
        emission=(1.0, 0.76, 0.42, 1.0),
        emission_strength=6.0,
    )

    props_meta = pbr_manifest.get("props") or {}
    sign_mat = (
        make_alpha_cutout_material("pbr_prop_hanging_sign", pbr_dir / props_meta["prop_hanging_sign"]["file"], roughness=0.42, metallic=0.35, emissive_strength=0.22)
        if "prop_hanging_sign" in props_meta
        else None
    )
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

    # 1. Exact 0.5m grid raised granite curbs along X=-5.5m (West) and X=+3.5m (East)
    for label, x_curb in (("curb_west", -5.5), ("curb_east", 3.5)):
        _add_box(label, center_enu=(x_curb, ground_y_m + 0.05, 0.0), size_enu=(0.18, 0.12, 50.0), mat=curb_mat)

    # 2. Physical 3D Pinavija Red Awning on Building [1] West wall (X=-8.1m, Z=-24.2..-14.6m)
    def add_slanted_awning(name: str, x_wall: float, z0: float, z1: float, y_top: float, proj_m: float, drop_m: float, mat: bpy.types.Material) -> None:
        # Slanted roof plane + vertical front valance + end brackets (West wall projects +X into street)
        x_front = x_wall + proj_m
        y_front = y_top - drop_m
        # Blender coords: (X, -Z, Y)
        _create_uv_quad(
            f"{name}_canopy",
            [(x_wall, -z1, y_top), (x_wall, -z0, y_top), (x_front, -z0, y_front), (x_front, -z1, y_front)],
            mat,
        )
        # Front vertical valance lip
        _create_uv_quad(
            f"{name}_valance",
            [(x_front, -z1, y_front - 0.24), (x_front, -z0, y_front - 0.24), (x_front, -z0, y_front), (x_front, -z1, y_front)],
            mat,
        )
        # Side triangles / iron strut bars
        for z_end in (z0 + 0.15, z1 - 0.15):
            _add_box(f"{name}_strut_{z_end:.1f}", center_enu=(x_wall + proj_m * 0.48, y_front + 0.06, z_end), size_enu=(proj_m * 0.92, 0.04, 0.04), mat=iron_mat)

    add_slanted_awning("awning_pinavija", x_wall=-8.10, z0=-24.8, z1=-14.6, y_top=5.68, proj_m=1.15, drop_m=0.72, mat=red_awning_mat)

    # 3. Physical 3D Da Antonio Charcoal Awnings aligned to Building [2] UV bays (X=-8.25m)
    for idx, (z0, z1) in enumerate(((1.8, 4.7), (16.8, 19.8), (21.0, 23.4))):
        add_slanted_awning(f"awning_daantonio_{idx}", x_wall=-8.25, z0=z0, z1=z1, y_top=7.15, proj_m=1.02, drop_m=1.40, mat=dark_awning_mat)

    # 4. Projecting 2nd-Floor Stone Balconies & Nano Banana 3 Wrought-Iron Railings
    def add_balcony(name: str, *, x_wall: float, proj_dir: float, z_center: float, width_z: float, y_floor: float, depth_x: float = 1.0) -> None:
        cx = x_wall + proj_dir * (depth_x * 0.5)
        _add_box(f"{name}_slab", center_enu=(cx, y_floor, z_center), size_enu=(depth_x, 0.16, width_z), mat=concrete_mat)
        # Supporting stone corbels underneath slab
        for dz in (-width_z * 0.36, width_z * 0.36):
            _add_box(f"{name}_corbel_{dz:.1f}", center_enu=(x_wall + proj_dir * (depth_x * 0.32), y_floor - 0.26, z_center + dz), size_enu=(depth_x * 0.64, 0.34, 0.20), mat=stone_mat)
        if railing_mat is not None:
            rail_h = 1.02
            y0, y1 = y_floor + 0.08, y_floor + 0.08 + rail_h
            x_out = x_wall + proj_dir * (depth_x - 0.04)
            z0, z1 = z_center - width_z * 0.49, z_center + width_z * 0.49
            _create_uv_quad(f"{name}_rail_front", [(x_out, -z1, y0), (x_out, -z0, y0), (x_out, -z0, y1), (x_out, -z1, y1)], railing_mat)
            _create_uv_quad(f"{name}_rail_n", [(x_wall, -z0, y0), (x_out, -z0, y0), (x_out, -z0, y1), (x_wall, -z0, y1)], railing_mat)
            _create_uv_quad(f"{name}_rail_s", [(x_out, -z1, y0), (x_wall, -z1, y0), (x_wall, -z1, y1), (x_out, -z1, y1)], railing_mat)

    # Balcony cleanly perched above the curved #23/#25 archway crown + Pinavija pediment balcony
    add_balcony("balcony_arch23", x_wall=-8.25, proj_dir=+1.0, z_center=9.84, width_z=6.2, y_floor=8.42, depth_x=1.05)
    add_balcony("balcony_pinavija", x_wall=-8.10, proj_dir=+1.0, z_center=-13.8, width_z=3.4, y_floor=8.15, depth_x=0.95)
    # 2nd-floor balconies along East Vilniaus g. 18 wall (projecting -X into street)
    for idx, z_b in enumerate((-11.5, -1.5, 8.5)):
        add_balcony(f"balcony_east_{idx}", x_wall=5.65, proj_dir=-1.0, z_center=z_b, width_z=5.6, y_floor=4.65, depth_x=0.90)

    # 5. Nano Banana 3 Transparent-PNG Hanging Blade Signs ("KAVINĖ") projecting perpendicular to facades
    if sign_mat is not None:
        sign_spots = [
            ("sign_west_pinavija", -8.08, +1.0, -12.6, 3.85),
            ("sign_west_arch23", -8.22, +1.0, 5.4, 4.10),
            ("sign_east_cafe", 5.62, -1.0, -5.5, 3.70),
        ]
        for sname, xw, pdir, z_s, y_s in sign_spots:
            sw, sh = 1.05, 0.92
            x0 = xw
            x1 = xw + pdir * sw
            # Bracket side sits against x0 (UV u=0 at wall, u=1 at tip)
            _create_uv_quad(
                sname,
                [(x0, -z_s, y_s - sh * 0.5), (x1, -z_s, y_s - sh * 0.5), (x1, -z_s, y_s + sh * 0.5), (x0, -z_s, y_s + sh * 0.5)],
                sign_mat,
            )

    # 6. Nano Banana 3 Festive Winter Spruce Planters (crossed 3D X-cards along both sidewalks)
    if planter_mat is not None:
        planter_spots = [
            (-7.35, -22.2), (-7.35, -16.8), (-7.35, -11.2), (-7.45, 4.8),
            (-7.45, 11.4), (-7.45, 17.2), (-7.45, 22.8),
            (4.85, -13.0), (4.85, -2.5), (4.85, 9.2),
        ]
        pw, ph = 0.88, 1.18
        for idx, (px, pz) in enumerate(planter_spots):
            y0, y1 = ground_y_m + 0.04, ground_y_m + 0.04 + ph
            hr = pw * 0.5
            # Two orthogonal vertical cards centered at (px, -pz) so the spruce looks volumetric from every angle
            _create_uv_quad(
                f"planter_{idx}_a",
                [(px - hr, -pz, y0), (px + hr, -pz, y0), (px + hr, -pz, y1), (px - hr, -pz, y1)],
                planter_mat,
            )
            _create_uv_quad(
                f"planter_{idx}_b",
                [(px, -(pz - hr), y0), (px, -(pz + hr), y0), (px, -(pz + hr), y1), (px, -(pz - hr), y1)],
                planter_mat,
            )

    # 7. Cast-iron Vilnius streetlamps & glowing lanterns placed directly at generator-snapped ENU coordinates
    for idx, light in enumerate(lights_data.get("lights", [])):
        px, py_up, pz_south = [float(v) for v in light["position_enu"]]
        cat = light.get("category", "streetlamp")
        if cat == "streetlamp":
            pole_h = max(3.8, min(py_up, 5.8))
            bx, by = px, -pz_south
            bpy.ops.mesh.primitive_cylinder_add(vertices=12, radius=0.065, depth=pole_h, location=(bx, by, ground_y_m + pole_h * 0.5))
            p_obj = bpy.context.active_object
            p_obj.name = f"streetlamp_pole_{idx}"
            p_obj.data.materials.append(iron_mat)

            bpy.ops.mesh.primitive_cylinder_add(vertices=12, radius=0.135, depth=0.72, location=(bx, by, ground_y_m + 0.36))
            b_obj = bpy.context.active_object
            b_obj.name = f"streetlamp_base_{idx}"
            b_obj.data.materials.append(iron_mat)

            bpy.ops.mesh.primitive_uv_sphere_add(segments=12, ring_count=8, radius=0.16, location=(bx, by, ground_y_m + pole_h + 0.14))
            g_obj = bpy.context.active_object
            g_obj.name = f"streetlamp_globe_{idx}"
            g_obj.data.materials.append(bulb_mat)

            bpy.ops.mesh.primitive_cone_add(vertices=12, radius1=0.22, radius2=0.03, depth=0.22, location=(bx, by, ground_y_m + pole_h + 0.36))
            c_obj = bpy.context.active_object
            c_obj.name = f"streetlamp_cap_{idx}"
            c_obj.data.materials.append(iron_mat)
        else:
            bx, by, bz = px, -pz_south, py_up
            bpy.ops.mesh.primitive_uv_sphere_add(segments=10, ring_count=6, radius=0.09, location=(bx, by, bz))
            l_obj = bpy.context.active_object
            l_obj.name = f"wall_lantern_{idx}"
            l_obj.data.materials.append(bulb_mat)


def downscale_images_for_web_glb() -> None:
    """Downscale packed images in-memory prior to WebP glTF export to keep vilnius_50m_pbr.glb < 8 MiB."""
    for img in bpy.data.images:
        w, h = img.size[0], img.size[1]
        if w <= 0 or h <= 0:
            continue
        nm = img.name.lower()
        if "prop_" in nm:
            max_edge = 512
        elif "_normal" in nm or "_mr" in nm:
            max_edge = 640
        elif "ground_" in nm or "roof_" in nm:
            max_edge = 768
        else:
            # Facade albedo & emissive stay crisp at 1280px wide (~720px tall)
            max_edge = 1280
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

    process_buildings(walls_obj, roofs_obj, sq_man["buildings"], args.pbr_dir, pbr_man)
    process_ground(ground_obj, args.pbr_dir, pbr_man)
    add_architectural_relief_and_props(
        args.pbr_dir,
        pbr_man,
        lights_data,
        ground_y_m=float(sq_man.get("stats", {}).get("ground_median_y_m", 0.14)),
    )

    sun_data = bpy.data.lights.new(name="VilniusSun", type="SUN")
    sun_data.energy = 2.5
    sun_obj = bpy.data.objects.new(name="VilniusSun", object_data=sun_data)
    sun_obj.rotation_euler = (math.radians(48), math.radians(15), math.radians(-35))
    bpy.context.collection.objects.link(sun_obj)

    # Save full-resolution lossless 2K Blender scene BEFORE web downscaling
    args.out_blend.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(args.out_blend))
    print(f"Saved full-2K Blender scene -> {args.out_blend} ({args.out_blend.stat().st_size / 1_048_576:.2f} MiB)", flush=True)

    # Downscale images cleanly in-memory for compact web/game glTF (<8 MiB budget)
    downscale_images_for_web_glb()
    args.out_glb.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.export_scene.gltf(
        filepath=str(args.out_glb),
        export_format="GLB",
        export_yup=True,
        export_materials="EXPORT",
        export_image_format="WEBP",
        export_image_quality=78,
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
