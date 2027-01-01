"""Offline unit tests for the 50m Blender PBR asset generator (depth normals, ORM AO, cutouts, pack bounds)."""
from __future__ import annotations

import io
import json
import py_compile
import sys
from pathlib import Path

import laspy
import numpy as np
import pytest
from PIL import Image
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lab import blender_build_pbr, generate_pbr_assets, pages_site


def _png_bytes(arr: np.ndarray, mode: str) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr, mode=mode).save(buf, format="PNG")
    return buf.getvalue()


def test_derive_pbr_maps_directional_normals_depth_ao_mr_and_emissive_clean(tmp_path: Path) -> None:
    # 1. Directional tangent-space normal convention check (+X right, +Y up for glTF / Blender):
    block = np.full((64, 64, 3), 30, dtype=np.uint8)
    block[20:44, 20:44] = 230
    block_path = tmp_path / "block.png"
    Image.fromarray(block, mode="RGB").save(block_path)
    out_bnrm = tmp_path / "block_nrm.png"
    out_bmr = tmp_path / "block_mr.png"
    generate_pbr_assets.derive_pbr_maps(block_path, out_normal=out_bnrm, out_mr=out_bmr, kind="facade")
    bnrm = np.asarray(Image.open(out_bnrm).convert("RGB"), dtype=np.float32) / 255.0
    assert float(bnrm[:, :, 2].min()) > 0.5
    assert float(bnrm[20, 32, 1]) > 0.60, "top edge of raised block must point +Y up (green > 0.5)"
    assert float(bnrm[44, 32, 1]) < 0.40, "bottom edge of raised block must point -Y down (green < 0.5)"
    assert float(bnrm[32, 20, 0]) < 0.40, "left edge of raised block must point -X left (red < 0.5)"
    assert float(bnrm[32, 44, 0]) > 0.60, "right edge of raised block must point +X right (red > 0.5)"

    # 2. Architectural depth map drives normal edges AND darkens Red-channel glTF ORM cavity AO in recesses
    flat_albedo = np.full((64, 64, 3), [210, 198, 178], dtype=np.uint8)
    flat_alb_path = tmp_path / "flat_albedo.png"
    Image.fromarray(flat_albedo, mode="RGB").save(flat_alb_path)

    depth = np.full((64, 64), 165, dtype=np.uint8)  # wall plane (~0.65)
    depth[20:44, 20:44] = 28                        # deeply recessed window cavity (~0.11)
    depth_path = tmp_path / "depth.png"
    Image.fromarray(depth, mode="L").save(depth_path)

    out_dnrm = tmp_path / "depth_nrm.png"
    out_dmr = tmp_path / "depth_mr.png"
    generate_pbr_assets.derive_pbr_maps(
        flat_alb_path,
        out_normal=out_dnrm,
        out_mr=out_dmr,
        depth_path=depth_path,
        kind="facade",
    )
    dnrm = np.asarray(Image.open(out_dnrm).convert("RGB"), dtype=np.float32) / 255.0
    dmr = np.asarray(Image.open(out_dmr).convert("RGB"), dtype=np.float32) / 255.0
    # Top edge of a RECESSED cavity slopes downward (-Y, green < 0.45); bottom edge slopes upward (+Y, green > 0.55)
    assert float(dnrm[20, 32, 1]) < 0.45, "top reveal of recessed window must slope -Y down"
    assert float(dnrm[44, 32, 1]) > 0.55, "bottom sill of recessed window must slope +Y up"
    # Red channel (glTF AO) must be noticeably darker inside the recessed window corner than on the open wall
    ao_wall = float(dmr[6, 6, 0])
    ao_cavity = float(dmr[22, 22, 0])
    assert ao_wall > 0.85 and ao_cavity < ao_wall - 0.12, f"expected AO cavity darkening (wall={ao_wall:.2f}, cavity={ao_cavity:.2f})"

    # 3. Facade metallic-roughness + clean night emissive masking
    albedo = np.full((64, 64, 3), [215, 200, 175], dtype=np.uint8)
    albedo[34:58, 6:28] = [28, 30, 34]   # dark reflective glass
    albedo[34:58, 36:58] = [95, 70, 45]  # lit cafe window
    alb_path = tmp_path / "facade_albedo.png"
    Image.fromarray(albedo, mode="RGB").save(alb_path)

    em_raw = np.full((64, 64, 3), [24, 22, 24], dtype=np.uint8)
    em_raw[34:58, 36:58] = [250, 185, 75]
    em_raw_path = tmp_path / "facade_emissive_raw.png"
    Image.fromarray(em_raw, mode="RGB").save(em_raw_path)

    out_nrm = tmp_path / "nrm.png"
    out_mr = tmp_path / "mr.png"
    out_em = tmp_path / "em.png"

    generate_pbr_assets.derive_pbr_maps(
        alb_path,
        out_normal=out_nrm,
        out_mr=out_mr,
        emissive_raw_path=em_raw_path,
        out_emissive_clean=out_em,
        kind="facade",
    )

    mr = np.asarray(Image.open(out_mr).convert("RGB"), dtype=np.float32) / 255.0
    em = np.asarray(Image.open(out_em).convert("RGB"), dtype=np.uint8)
    assert int(em[8, 8].max()) == 0
    assert int(em[45, 45, 0]) > 200
    assert float(mr[8, 8, 1]) > 0.72
    assert float(mr[45, 45, 1]) < 0.25
    assert float(mr[45, 16, 1]) < 0.45

    # 4. Recessed matte stone/cobble (low depth, non-dark non-glow) must NOT leak into glossy glass,
    # and matte_rects_uv must force stone archways/jambs matte even in dark shadows.
    arch_alb = np.full((64, 64, 3), [138, 122, 102], dtype=np.uint8)  # warm matte stone (~lum 0.49)
    arch_alb[36:56, 40:56] = [32, 33, 35]                             # dark shadowed stone inside matte rect
    arch_alb_path = tmp_path / "arch_alb.png"
    Image.fromarray(arch_alb, mode="RGB").save(arch_alb_path)
    arch_dep = np.full((64, 64), 24, dtype=np.uint8)                  # deeply recessed (d ~ 0.09)
    arch_dep_path = tmp_path / "arch_dep.png"
    Image.fromarray(arch_dep, mode="L").save(arch_dep_path)
    arch_mr = tmp_path / "arch_mr.png"
    generate_pbr_assets.derive_pbr_maps(
        arch_alb_path,
        out_normal=tmp_path / "arch_nrm.png",
        out_mr=arch_mr,
        depth_path=arch_dep_path,
        kind="facade",
        matte_rects_uv=[(0.55, 0.0, 0.95, 0.50)],
    )
    amr = np.asarray(Image.open(arch_mr).convert("RGB"), dtype=np.float32) / 255.0
    assert float(amr[16, 16, 1]) > 0.78, f"recessed matte stone leaked gloss: rough={amr[16, 16, 1]:.3f}"
    assert float(amr[46, 48, 1]) > 0.78, f"matte_rects_uv failed to zero dark archway gloss: rough={amr[46, 48, 1]:.3f}"

    out_c_nrm = tmp_path / "c_nrm.png"
    out_c_mr = tmp_path / "c_mr.png"
    generate_pbr_assets.derive_pbr_maps(alb_path, out_normal=out_c_nrm, out_mr=out_c_mr, kind="cobblestone")
    c_mr = np.asarray(Image.open(out_c_mr).convert("RGB"), dtype=np.float32) / 255.0
    assert float(c_mr[:, :, 1].max()) <= 0.50


def test_raycast_first_lidar_hit_prefers_closer_sparse_lamp_over_dense_wall() -> None:
    lamp_pts = np.array([[0.28, 5.0, 8.0], [-0.30, 5.1, 8.1]], dtype=np.float64)
    wall_ys, wall_xs = np.meshgrid(np.linspace(0.0, 12.0, 25), np.linspace(-3.0, 3.0, 25))
    wall_pts = np.column_stack([wall_xs.ravel(), wall_ys.ravel(), np.full(wall_xs.size, 15.0)])
    tree = cKDTree(np.vstack([lamp_pts, wall_pts]))

    origin = np.array([0.0, 5.0, 0.0], dtype=np.float64)
    ray_forward = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    hit = generate_pbr_assets.raycast_first_lidar_hit(origin, ray_forward, tree)
    assert hit is not None
    pt, dist_m = hit
    assert 7.5 <= pt[2] <= 8.5, f"expected first hit near z=8m lamp, got {pt}"
    assert dist_m <= 0.35

    ray_sky = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    assert generate_pbr_assets.raycast_first_lidar_hit(origin, ray_sky, tree) is None


def test_clean_transparent_cutout_keys_backdrop_holes_bleeds_rgb_and_preserves_cream(tmp_path: Path) -> None:
    img = np.full((64, 64, 3), 255, dtype=np.uint8)
    img[12:52, 12:52] = [24, 24, 26]
    img[18:30, 18:30] = [252, 252, 252]  # neutral white hole inside scrollwork
    img[34:46, 20:46] = [248, 240, 212]  # warm cream signboard plaque

    out_with_holes = tmp_path / "sign_clean.png"
    meta = generate_pbr_assets.clean_transparent_cutout(
        _png_bytes(img, "RGB"),
        out_with_holes,
        remove_interior_white=True,
        trim_transparent=True,
    )
    assert meta["fallback_key_used"] is True
    assert meta["transparent_fraction"] > 0.10
    assert meta["width"] == 48 and meta["height"] == 48

    rgba = np.asarray(Image.open(out_with_holes).convert("RGBA"), dtype=np.uint8)
    assert int(rgba[0, 0, 3]) == 0
    assert int(rgba[0, 0, 0]) < 60
    assert int(rgba[16, 16, 3]) == 0
    assert int(rgba[32, 24, 3]) == 255

    native = np.zeros((40, 40, 4), dtype=np.uint8)
    native[10:30, 10:30] = [200, 50, 50, 255]
    out_native = tmp_path / "native_rgba.png"
    meta_native = generate_pbr_assets.clean_transparent_cutout(
        _png_bytes(native, "RGBA"),
        out_native,
        remove_interior_white=True,
        trim_transparent=True,
    )
    assert meta_native["fallback_key_used"] is False
    assert meta_native["width"] == 28 and meta_native["height"] == 28


def test_load_gemini_api_key_precedence_and_missing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY not found"):
        generate_pbr_assets.load_gemini_api_key(repo_root=tmp_path)

    (tmp_path / ".env").write_text('# comment\nGEMINI_API_KEY="test-key-from-dotenv"\n', encoding="utf-8")
    assert generate_pbr_assets.load_gemini_api_key(repo_root=tmp_path) == "test-key-from-dotenv"

    monkeypatch.setenv("GEMINI_API_KEY", "test-key-from-env")
    assert generate_pbr_assets.load_gemini_api_key(repo_root=tmp_path) == "test-key-from-env"


def test_pbr_python_modules_compile_cleanly_with_3d_wall_displacement_and_gltf_ao() -> None:
    for rel in ("lab/generate_pbr_assets.py", "lab/blender_build_pbr.py"):
        path = ROOT / rel
        py_compile.compile(str(path), doraise=True)
        src = path.read_text(encoding="utf-8")
        assert "/Users/" not in src, f"hardcoded local /Users/ path found in {rel}"
        assert "use_nodes" not in src, f"Blender 5.3 deprecated Material.use_nodes found in {rel}"

    blender_src = (ROOT / "lab" / "blender_build_pbr.py").read_text(encoding="utf-8")
    assert "_subdivide_and_displace_street_facades" in blender_src
    assert "glTF Material Output" in blender_src
    assert "bisect_plane" in blender_src
    assert 'colorspace_settings.name = "Non-Color"' in blender_src


def test_prepare_facade_displacement_grid_flattens_subgrid_mullions_and_keeps_masonry() -> None:
    """Regression: connected window mullions, transoms & kick-panels flatten to one plane while isolated stone relief stays crisp."""
    # Synthetic 128x256 facade depth grid (~4.4 cm/px at 512px equivalent scale):
    # - Main plaster wall: 0.70
    # - Wide projecting rusticated stone pier (20 px wide): 0.90 with isolated horizontal mortar groove (0.42)
    # - Thin 2 px balcony iron spike on wall: 0.98
    # - Wide recessed cafe window bay: glass 0.14, 3 px vertical mullion (0.44), 5 px horizontal transom (0.44),
    #   and 18 px tall lower wooden door kick-panel (0.44)
    raw = np.full((128, 256), 0.70, dtype=np.float32)
    raw[:, 12:32] = 0.90                    # wide rusticated stone pier (20 px)
    raw[58:61, 12:32] = 0.42                # isolated stone mortar groove (not touching glass!)
    raw[20:22, 60:180] = 0.98               # needle-thin 2 px painted railing bar spike
    raw[36:112, 80:132] = 0.14              # recessed cafe shopfront glass bay
    raw[36:112, 104:106] = 0.44             # narrow 2 px vertical wooden mullion (tests recess_open snap)
    raw[54:59, 80:132] = 0.44               # thicker 5 px horizontal wooden transom bar
    raw[94:112, 80:132] = 0.44              # 18 px tall lower wooden kick-panel below glass
    raw[66:82, 88:100] = 0.92               # bright hanging Christmas wreath completely enclosed inside window glass
    # Solid painted doorway with glass transom above and 1 px + 2 px hinge cracks well inside 24 px flood reach
    raw[36:56, 170:210] = 0.14              # upper door transom glass (ends at row 55)
    raw[56:112, 170:210] = 0.58             # solid painted wooden door slab
    raw[56:104, 172:173] = 0.44             # 1 px hairline hinge seam touching transom glass (rows 56..79 in flood reach)
    raw[56:76, 178:180] = 0.44              # 2 px vertical door seam also within 24 px flood reach

    out = blender_build_pbr.prepare_facade_displacement_grid(raw, target_width=256)
    assert out.shape == raw.shape
    # 1. Narrow 2 px mullion, thicker 5 px transom bar, 18 px kick-panel, AND enclosed window wreath collapse flat
    assert float(out[46, 104]) == pytest.approx(0.16, abs=1e-4)
    assert float(out[56, 92]) == pytest.approx(0.16, abs=1e-4)
    assert float(out[104, 100]) == pytest.approx(0.16, abs=1e-4)
    assert float(out[74, 94]) == pytest.approx(0.16, abs=1e-4), "enclosed window wreath failed to flatten onto glass plane"
    # 2. Entire shopfront opening (glass + mullions + transom + kick-panel) is strictly flat (0 variance)
    assert float(out[38:110, 82:130].max() - out[38:110, 82:130].min()) < 1e-5
    # 3. Wide masonry pier, main plaster wall, AND isolated stone mortar groove stay completely untouched
    assert float(out[64, 22]) == pytest.approx(0.90, abs=1e-4)
    assert float(out[59, 22]) == pytest.approx(0.42, abs=1e-4)
    assert float(out[64, 60]) == pytest.approx(0.70, abs=1e-4)
    assert float(out[64, 140]) == pytest.approx(0.70, abs=1e-4)
    # 4. Needle-thin 2 px railing bar spike is suppressed to wall plane
    assert float(out[21, 100]) == pytest.approx(0.70, abs=1e-4)
    # 5. Door transom flattens cleanly, while 1 px and 2 px hinge cracks WITHIN flood reach (rows 58..74) stay intact
    assert float(out[45, 190]) == pytest.approx(0.16, abs=1e-4)
    assert float(out[58:78, 172].min()) > 0.40, "1 px hinge crack within flood reach leaked onto painted door"
    assert float(out[58:74, 178:180].min()) > 0.40, "2 px hinge seam within flood reach leaked onto painted door"
    assert float(out[80, 190]) == pytest.approx(0.58, abs=1e-4)

    # 6. Invalid empty or non-2D depth arrays fail closed
    with pytest.raises(ValueError, match="2D depth array"):
        blender_build_pbr.prepare_facade_displacement_grid(np.empty((0, 0), dtype=np.float32))
    with pytest.raises(ValueError, match="2D depth array"):
        blender_build_pbr.prepare_facade_displacement_grid(np.zeros((16,), dtype=np.float32))

    # 7. Direct unit tests for _fill_enclosed_holes_2d (empty, border-touching bay stays open, enclosed hole fills)
    assert blender_build_pbr._fill_enclosed_holes_2d(np.zeros((8, 8), dtype=bool)).sum() == 0
    ring = np.zeros((16, 16), dtype=bool)
    ring[2:14, 2:14] = True
    ring[5:11, 5:11] = False  # enclosed hole -> must fill
    filled_ring = blender_build_pbr._fill_enclosed_holes_2d(ring)
    assert bool(filled_ring[8, 8]) is True and bool(filled_ring[0, 0]) is False
    open_c = ring.copy()
    open_c[0:6, 7:9] = False  # channel connecting interior to top border -> must NOT fill
    filled_c = blender_build_pbr._fill_enclosed_holes_2d(open_c)
    assert bool(filled_c[8, 8]) is False


def test_horizon_corridor_quad_normals_and_uv_directions_both_street_ends() -> None:
    """Regression: both North & South horizon walls must face into the street with non-mirrored UVs, and roads face +Up."""
    def quad_normal(verts: list[tuple[float, float, float]]) -> np.ndarray:
        p0, p1, p2 = np.asarray(verts[0]), np.asarray(verts[1]), np.asarray(verts[2])
        n = np.cross(p1 - p0, p2 - p0)
        return n / max(float(np.linalg.norm(n)), 1e-12)

    # All 4 horizon corridor facades (including North where z_far = -76 < z0_w!)
    cases = [
        ("north_west", -8.32, -26.2, -76.0, True, (1.0, 0.0, 0.0)),
        ("north_east", 5.60, -30.4, -76.0, False, (-1.0, 0.0, 0.0)),
        ("south_west", -8.32, 26.9, 76.0, True, (1.0, 0.0, 0.0)),
        ("south_east", 5.60, 71.9, 76.0, False, (-1.0, 0.0, 0.0)),
    ]
    for label, x_w, z0, z1, face_east, want_n in cases:
        verts, uvs = blender_build_pbr.build_horizon_facade_quad(x_w, z0, z1, 0.0, 14.8, face_east=face_east)
        n = quad_normal(verts)
        assert float(np.dot(n, np.asarray(want_n))) > 0.99, f"{label} normal reversed: {n}"
        # Blender y = -z_enu; West walls must increase u northward (y increases -> z_enu decreases); East walls southward
        dy_u = verts[1][1] - verts[0][1]
        assert uvs[1][0] > uvs[0][0]
        if face_east:
            assert dy_u > 0, f"{label} west UV mirrored (expected u increasing northward, dy={dy_u})"
        else:
            assert dy_u < 0, f"{label} east UV mirrored (expected u increasing southward, dy={dy_u})"

    # Both North & South horizon road quads must have upward +Z Blender normals and paired endpoint heights
    for label, ze, ye, zf, yf in (
        ("north_road", -25.0, -0.30, -76.0, -0.95),
        ("south_road", 25.0, 0.45, 76.0, 1.10),
    ):
        verts, uvs = blender_build_pbr.build_horizon_ground_quad(-5.5, 3.5, ze, ye, zf, yf)
        n = quad_normal(verts)
        assert n[2] > 0.99, f"{label} road normal points downward: {n}"
        # Verify heights stayed paired with their exact Z endpoints (v0/v1 are South, v2/v3 are North)
        y_expected_south = ye if ze >= zf else yf
        y_expected_north = yf if ze >= zf else ye
        assert verts[0][2] == pytest.approx(y_expected_south)
        assert verts[2][2] == pytest.approx(y_expected_north)
        assert uvs[2][1] > 0.0


def test_terrain_following_curb_profile_and_ground_sampler_track_street_slope() -> None:
    """Regression: curbs, planters & lamp bases must follow the 0.89m N-S LiDAR slope rather than a flat median Y."""
    xs = np.array([-6.0, -5.5, -5.0, 3.0, 3.5, 4.0], dtype=np.float64)
    zs = np.linspace(-25.0, 25.0, 101, dtype=np.float64)
    gx, gz = np.meshgrid(xs, zs)
    # Realistic Vilniaus g. N->S upward slope (-0.42m at z=-25m to +0.48m at z=+25m)
    gy = 0.03 + 0.018 * gz
    pts = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])

    sampler = blender_build_pbr.build_ground_height_sampler(pts, fallback_y=0.14)
    # On-grid exact lookup
    assert abs(sampler(-5.5, -16.0) - (0.03 + 0.018 * -16.0)) < 0.01
    assert abs(sampler(3.5, 18.0) - (0.03 + 0.018 * 18.0)) < 0.01
    # Off-grid IDW interpolation branch (used by planters & streetlamps between 0.5m grid vertices)
    assert abs(sampler(-5.3, -16.2) - (0.03 + 0.018 * -16.2)) < 0.015
    assert abs(sampler(3.7, 18.3) - (0.03 + 0.018 * 18.3)) < 0.015

    # Streetlamp vertical layout tracks sloped sidewalk while keeping globe aligned in-range and clamped at bounds
    base_n, pole_n, globe_n = blender_build_pbr.compute_streetlamp_vertical_layout(-0.36, 5.20)
    assert base_n == pytest.approx(-0.38)
    assert globe_n == pytest.approx(5.20)
    assert 3.6 <= pole_n <= 5.8
    _, pole_lo, _ = blender_build_pbr.compute_streetlamp_vertical_layout(0.40, 2.00)
    _, pole_hi, _ = blender_build_pbr.compute_streetlamp_vertical_layout(-0.40, 8.00)
    assert pole_lo == pytest.approx(3.6) and pole_hi == pytest.approx(5.8)

    # Fallback on empty ground points returns fallback_y cleanly
    empty_sampler = blender_build_pbr.build_ground_height_sampler(np.empty((0, 3)), fallback_y=0.22)
    assert empty_sampler(-5.5, -16.0) == pytest.approx(0.22)

    profile = blender_build_pbr.sample_curb_profile(
        sampler, -5.5, z_min=-25.0, z_max=25.0, step_m=1.0, top_offset_m=0.09, bottom_depth_m=0.12
    )
    assert len(profile) == 51
    for z, y_bot, y_top in profile:
        y_true = 0.03 + 0.018 * z
        # Curb base must stay buried below pavement and curb top must stay ~9 cm proud everywhere
        assert y_bot < y_true - 0.08, f"curb floated at z={z}: y_bot={y_bot:.3f} vs ground={y_true:.3f}"
        assert abs((y_top - y_true) - 0.09) < 0.015, f"curb height drifted at z={z}: top={y_top:.3f} vs ground={y_true:.3f}"
    # North vs South curb top must reflect the full ~0.90 m street grade
    assert profile[-1][2] - profile[0][2] > 0.85


def test_arch23_opening_geometry_and_rim_clearance_helpers() -> None:
    """Verify pure-Python #23 arched opening test and collar rim clearance falloff."""
    spec = blender_build_pbr.ARCH23_SPEC
    zc = spec["z_center"]
    ys = spec["y_spring"]
    # Inside vertical jambs and curved arch crown
    assert blender_build_pbr.point_inside_arch23_opening(zc, 1.5) is True
    assert blender_build_pbr.point_inside_arch23_opening(zc, ys + spec["ry"] - 0.15) is True
    # Outside jambs, above crown, and at upper corner outside ellipse
    assert blender_build_pbr.point_inside_arch23_opening(zc + spec["half_w"] + 0.15, 2.0) is False
    assert blender_build_pbr.point_inside_arch23_opening(zc, ys + spec["ry"] + 0.15) is False
    assert blender_build_pbr.point_inside_arch23_opening(zc + spec["half_w"] - 0.1, ys + spec["ry"] - 0.1) is False
    # Rim clearance: 0 inside, small right behind collar, large at #23 plaque
    assert blender_build_pbr.arch23_rim_clearance(zc, 2.0) == 0.0
    assert blender_build_pbr.arch23_rim_clearance(zc + spec["half_w"] + 0.20, 2.0) < 0.30
    assert blender_build_pbr.arch23_rim_clearance(zc + spec["half_w"] + 0.80, 2.0) > 0.70


def test_b2_facade_displacement_validators_fail_closed_on_missing_maps_and_zero_movement() -> None:
    """B2 regression: missing 1 depth map, missing all depth maps, or 0 effective vertex movement must fail closed."""
    expected = [0, 1, 2, 3, 4]
    valid_grids = {b: np.full((8, 8), 0.5, dtype=np.float32) for b in expected}

    # All 5 valid grids pass
    blender_build_pbr.validate_expected_depth_grids(expected, valid_grids)
    blender_build_pbr.validate_facade_displacement_results(expected, {b: 10 for b in expected})

    # 1 missing depth map fails closed
    one_missing = {b: g for b, g in valid_grids.items() if b != 2}
    with pytest.raises(FileNotFoundError, match=r"\[2\]"):
        blender_build_pbr.validate_expected_depth_grids(expected, one_missing)

    # All depth maps missing fails closed
    with pytest.raises(FileNotFoundError, match=r"\[0, 1, 2, 3, 4\]"):
        blender_build_pbr.validate_expected_depth_grids(expected, {})

    # Non-finite depth grid fails closed
    bad_grid = dict(valid_grids)
    bad_grid[1] = np.full((8, 8), np.nan, dtype=np.float32)
    with pytest.raises(ValueError, match="non-finite"):
        blender_build_pbr.validate_expected_depth_grids(expected, bad_grid)

    # Zero effective vertex movement on any expected facade fails closed
    with pytest.raises(RuntimeError, match=r"\[4\]"):
        blender_build_pbr.validate_facade_displacement_results(expected, {0: 500, 1: 400, 2: 600, 3: 300, 4: 0})


def test_b3_depth_dimension_validation_and_albedo_hash_cache_invalidation(tmp_path: Path) -> None:
    """B3 regression: mismatched depth dimensions fail closed, and albedo mutation invalidates cached depth."""
    alb = tmp_path / "bldg_albedo.png"
    dep = tmp_path / "bldg_depth.png"
    Image.new("RGB", (64, 36), color=(180, 170, 155)).save(alb)
    Image.new("L", (48, 36), color=140).save(dep)  # wrong width

    # 1. derive_pbr_maps fails closed on mismatched depth vs albedo dimensions
    with pytest.raises(ValueError, match="do not match albedo dimensions"):
        generate_pbr_assets.derive_pbr_maps(
            alb,
            out_normal=tmp_path / "nrm.png",
            out_mr=tmp_path / "mr.png",
            depth_path=dep,
            kind="facade",
        )

    # 2. validate_and_align_depth_image rejects low-res or mismatched aspect, accepts 2K matching aspect
    with pytest.raises(ValueError, match="too small"):
        generate_pbr_assets.validate_and_align_depth_image(Image.new("L", (1024, 576), color=128), (2752, 1536))
    with pytest.raises(ValueError, match="aspect ratio mismatch"):
        generate_pbr_assets.validate_and_align_depth_image(Image.new("L", (2048, 2048), color=128), (2752, 1536))
    aligned = generate_pbr_assets.validate_and_align_depth_image(Image.new("L", (2720, 1530), color=128), (2752, 1536))
    assert aligned.size == (2752, 1536) and aligned.mode == "L"

    # 3. Albedo SHA-256 cache validation invalidates depth whenever albedo changes
    Image.new("L", (64, 36), color=140).save(dep)
    assert generate_pbr_assets.is_depth_cache_valid(alb, dep) is False  # missing hash sidecar
    generate_pbr_assets.depth_cache_hash_path(dep).write_text(
        generate_pbr_assets._sha256_file(alb) + "\n", encoding="utf-8"
    )
    assert generate_pbr_assets.is_depth_cache_valid(alb, dep) is True

    # Mutate albedo under same filename -> cached depth MUST be invalidated
    Image.new("RGB", (64, 36), color=(120, 110, 100)).save(alb)
    assert generate_pbr_assets.is_depth_cache_valid(alb, dep) is False


def _setup_synthetic_pack_inputs(tmp_path: Path) -> tuple[Path, Path]:
    sq_dir = tmp_path / "square_50m"
    (sq_dir / "pbr").mkdir(parents=True)

    hdr = laspy.LasHeader(point_format=3, version="1.2")
    las = laspy.LasData(hdr)
    las.x = np.array([582495.0, 582500.0])
    las.y = np.array([6061775.0, 6061780.0])
    las.z = np.array([103.2, 103.5])
    las.classification = np.array([2, 2], dtype=np.uint8)
    las.write(sq_dir / "lidar_50m.laz")

    ortho_png = tmp_path / "ort10lt.png"
    Image.new("RGB", (16, 16), color=(60, 100, 140)).save(ortho_png)

    (sq_dir / "ground_50m.glb").write_bytes(b"glTF\x02\x00\x00\x00")
    (sq_dir / "buildings_lod2_50m.glb").write_bytes(b"glTF\x02\x00\x00\x00")
    (sq_dir / "cameras.json").write_text(json.dumps({"frames": []}), encoding="utf-8")
    (sq_dir / "footprints_50m.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": []}), encoding="utf-8")
    (sq_dir / "square_manifest.json").write_text(json.dumps({"square_id": "vilnius_vilniaus_g_50m", "coord_frame": "enu_yup_rhs"}), encoding="utf-8")
    (sq_dir / "vilnius_50m_pbr.glb").write_bytes(b"glTF\x02\x00\x00\x00" + b"PBR!" * 64)
    (sq_dir / "pbr" / "pbr_lights.json").write_text(
        json.dumps({"coord_frame": "enu_yup_rhs", "lights": [{"category": "streetlamp", "position_enu": [3.72, 5.2, -18.0]}]}),
        encoding="utf-8",
    )
    return sq_dir, ortho_png


def test_pages_pack_pbr_fail_closed_size_missing_and_leak_checks(tmp_path: Path) -> None:
    sq_dir, ortho_png = _setup_synthetic_pack_inputs(tmp_path)
    common = dict(
        square_config_path=ROOT / "config" / "square_50m.json",
        square_dir=sq_dir,
        cached_ccby_ortho_png=ortho_png,
        release_tag="pbr-50m-v3",
    )

    # 1. Exceeding max_pbr_glb_mb fails closed
    with pytest.raises(ValueError, match="exceeds max_pbr_glb_mb"):
        pages_site.pack_release_bundle(
            **common,
            out_release_dir=tmp_path / "rel_size_fail",
            out_catalog_path=tmp_path / "cat_size_fail.json",
            max_pbr_glb_mb=0.0001,
        )

    # 2. Missing PBR GLB or lights JSON fails closed
    glb_bytes = (sq_dir / "vilnius_50m_pbr.glb").read_bytes()
    (sq_dir / "vilnius_50m_pbr.glb").unlink()
    with pytest.raises(FileNotFoundError, match="vilnius_50m_pbr.glb"):
        pages_site.pack_release_bundle(
            **common,
            out_release_dir=tmp_path / "rel_noglb",
            out_catalog_path=tmp_path / "cat_noglb.json",
        )
    (sq_dir / "vilnius_50m_pbr.glb").write_bytes(glb_bytes)

    lights_txt = (sq_dir / "pbr" / "pbr_lights.json").read_text(encoding="utf-8")
    (sq_dir / "pbr" / "pbr_lights.json").unlink()
    with pytest.raises(FileNotFoundError, match="pbr_lights.json"):
        pages_site.pack_release_bundle(
            **common,
            out_release_dir=tmp_path / "rel_nolights",
            out_catalog_path=tmp_path / "cat_nolights.json",
        )

    # 3. Leaked local path inside pbr_lights.json fails closed
    (sq_dir / "pbr" / "pbr_lights.json").write_text(
        json.dumps({"lights": [{"source_frame": "/Users/alice/frame.jpg"}]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Leaked local path"):
        pages_site.pack_release_bundle(
            **common,
            out_release_dir=tmp_path / "rel_leak",
            out_catalog_path=tmp_path / "cat_leak.json",
        )
    (sq_dir / "pbr" / "pbr_lights.json").write_text(lights_txt, encoding="utf-8")

    # 4. Clean pack + stage roundtrip produces 9 assets and unified viewer at /
    rel_out = tmp_path / "rel_ok"
    cat_out = tmp_path / "cat_ok.json"
    cat = pages_site.pack_release_bundle(
        **common,
        out_release_dir=rel_out,
        out_catalog_path=cat_out,
        max_pbr_glb_mb=6.0,
    )
    assert len(cat["assets"]) == 9
    site_dir = tmp_path / "site_v3"
    summary = pages_site.stage_static_site(
        viewer_dir=ROOT / "viewer",
        catalog_path=cat_out,
        out_dir=site_dir,
        local_assets_dir=rel_out,
    )
    assert summary["asset_count"] == 9
    assert (site_dir / "vilnius_walk.js").is_file()
    assert (site_dir / "square" / "vilnius_50m_pbr.glb").is_file()
    assert (site_dir / "square" / "pbr" / "pbr_lights.json").is_file()
    sq_man = json.loads((site_dir / "data" / "square_manifest.json").read_text(encoding="utf-8"))
    assert sq_man["assets"]["pbr_glb"] == "./square/vilnius_50m_pbr.glb"
    assert "pbr_provenance" in sq_man
