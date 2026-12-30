"""Tests for Data-First Slice 1: canonical ENU+LAS07 manifest, building reconciliation, GLB 2.0, and CityJSON 2.0."""
from __future__ import annotations

import csv
import hashlib
import json
import struct
from pathlib import Path

import numpy as np
import pytest
from shapely.geometry import Polygon

from pipeline.build_lod2 import (
    MAT_ROOF_SLANTED,
    MAT_WALL_OTHER,
    _wgs84_to_deckgl_meter_offsets,
    encode_ovl2_bytes,
)
from pipeline.build_open_city_dataset import (
    CANONICAL_ORIGIN_LAS07_M,
    CANONICAL_ORIGIN_WGS84,
    ZALIASIS_TILTAS_CONTROL_EN_Z,
    build_buildings_glb_and_cityjson,
    build_open_city_dataset,
    build_water_and_bridge_glb,
    canonical_origin_epsg3346,
    deckgl_meter_offsets_to_epsg3346,
    epsg3346_las07_to_gltf_4x4,
    epsg3346_las07_to_gltf_enu,
    gltf_enu_to_epsg3346_las07,
    reconcile_buildings,
)
from pipeline.geo import lks94_to_wgs84, write_geoparquet
from pipeline.glb_writer import (
    COMPONENT_UNSIGNED_SHORT,
    GlbMaterial,
    GlbNodeMesh,
    encode_glb_bytes,
    read_glb_summary,
)
from pipeline.validate_schemas import strict_json_loads, validate_json_file

ROOT = Path(__file__).resolve().parent.parent


def _decode_glb_node_arrays(glb_path: Path, node_name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Decode raw (positions, normals, uvs, indices) arrays for a named node from a .glb file."""
    raw = glb_path.read_bytes()
    j_len, _ = struct.unpack_from("<2I", raw, 12)
    doc = json.loads(raw[20 : 20 + j_len].decode("utf-8"))
    b_off = 20 + j_len
    b_len, _ = struct.unpack_from("<2I", raw, b_off)
    bin_bytes = raw[b_off + 8 : b_off + 8 + b_len]
    bvs = doc["bufferViews"]
    accs = doc["accessors"]
    node = next(n for n in doc["nodes"] if n["name"] == node_name)
    prim = doc["meshes"][node["mesh"]]["primitives"][0]

    def _arr(acc_idx: int, dtype: str, cols: int | None = None) -> np.ndarray:
        acc = accs[acc_idx]
        bv = bvs[acc["bufferView"]]
        cnt = acc["count"] * (cols or 1)
        out = np.frombuffer(bin_bytes, dtype=dtype, count=cnt, offset=bv["byteOffset"])
        return out.reshape(-1, cols) if cols else out

    pos = _arr(prim["attributes"]["POSITION"], "<f4", 3)
    nrm = _arr(prim["attributes"]["NORMAL"], "<f4", 3)
    uv = _arr(prim["attributes"]["TEXCOORD_0"], "<f4", 2)
    i_acc = accs[prim["indices"]]
    idx_dt = "<u2" if i_acc["componentType"] == COMPONENT_UNSIGNED_SHORT else "<u4"
    idx = _arr(prim["indices"], idx_dt)
    return pos, nrm, uv, idx


def _make_gable_ovl2_building(
    e0: float,
    n0: float,
    size_m: float,
    eave_h: float,
    ridge_h: float,
    orig_lon: float,
    orig_lat: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    corners_en = [
        (e0, n0),
        (e0 + size_m, n0),
        (e0 + size_m, n0 + size_m),
        (e0, n0 + size_m),
        (e0 + size_m / 2.0, n0),
        (e0 + size_m / 2.0, n0 + size_m),
    ]
    lons = np.array([lks94_to_wgs84(e, n)[0] for e, n in corners_en])
    lats = np.array([lks94_to_wgs84(e, n)[1] for e, n in corners_en])
    ox, oy = _wgs84_to_deckgl_meter_offsets(lons, lats, orig_lon, orig_lat)
    v = np.array(
        [
            [ox[0], oy[0], 0.0], [ox[1], oy[1], 0.0], [ox[2], oy[2], 0.0], [ox[3], oy[3], 0.0],
            [ox[0], oy[0], eave_h], [ox[1], oy[1], eave_h], [ox[2], oy[2], eave_h], [ox[3], oy[3], eave_h],
            [ox[4], oy[4], ridge_h], [ox[5], oy[5], ridge_h],
        ],
        dtype=np.float32,
    )
    t = np.array(
        [
            [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7],
            [4, 8, 9], [4, 9, 7], [8, 5, 6], [8, 6, 9],
        ],
        dtype=np.uint32,
    )
    m = np.array([MAT_WALL_OTHER] * 8 + [MAT_ROOF_SLANTED] * 4, dtype=np.uint8)
    return v, t, m


def test_coordinate_roundtrip_and_pinned_canonical_origin() -> None:
    meta = strict_json_loads((ROOT / "data" / "derived" / "vilnius_lod2_2025.meta.json").read_text(encoding="utf-8"))
    assert meta["origin_wgs84"] == pytest.approx(list(CANONICAL_ORIGIN_WGS84), abs=1e-6)

    # Opus A3: Pin numeric EPSG:3346 canonical origin and verify sample manifest matches it exactly
    origin_en = canonical_origin_epsg3346(CANONICAL_ORIGIN_WGS84)
    assert origin_en == pytest.approx((582554.531, 6062143.97), abs=0.01)

    sample = strict_json_loads((ROOT / "examples" / "sample_dataset_manifest.json").read_text(encoding="utf-8"))
    assert sample["coordinate_system"]["origin_epsg3346_en"] == pytest.approx(list(origin_en), abs=0.01)

    M = np.asarray(epsg3346_las07_to_gltf_4x4(origin_en, CANONICAL_ORIGIN_LAS07_M), dtype=np.float64).reshape(4, 4)
    assert float(np.linalg.det(M[:3, :3])) == pytest.approx(1.0, abs=1e-12)

    pts_enz = np.array(
        [
            [581800.0, 6061500.0, 86.5],
            [582518.0, 6062420.0, 96.75],
            [583200.0, 6063000.0, 140.9],
        ],
        dtype=np.float64,
    )
    pts_gltf = epsg3346_las07_to_gltf_enu(pts_enz, origin_en, CANONICAL_ORIGIN_LAS07_M)
    pts_mat = (pts_enz @ M[:3, :3].T) + M[:3, 3]
    assert np.allclose(pts_gltf, pts_mat, atol=1e-9)

    recovered = gltf_enu_to_epsg3346_las07(pts_gltf, origin_en, CANONICAL_ORIGIN_LAS07_M)
    assert np.allclose(recovered, pts_enz, atol=1e-9)

    # Analytic inverse of deck.gl meter offsets back to EPSG:3346 (< 1 mm over pilot tile)
    lons = np.array([lks94_to_wgs84(float(e), float(n))[0] for e, n in pts_enz[:, :2]])
    lats = np.array([lks94_to_wgs84(float(e), float(n))[1] for e, n in pts_enz[:, :2]])
    xs_m, ys_m = _wgs84_to_deckgl_meter_offsets(lons, lats, CANONICAL_ORIGIN_WGS84[0], CANONICAL_ORIGIN_WGS84[1])
    inv_e, inv_n = deckgl_meter_offsets_to_epsg3346(xs_m, ys_m, CANONICAL_ORIGIN_WGS84[0], CANONICAL_ORIGIN_WGS84[1])
    assert np.allclose(inv_e, pts_enz[:, 0], atol=1e-3)
    assert np.allclose(inv_n, pts_enz[:, 1], atol=1e-3)


def test_glb_writer_roundtrip_and_fail_closed_validation() -> None:
    mats = [GlbMaterial("test_mat", (0.5, 0.5, 0.5, 1.0))]
    pos = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 3.0, 0.0]], dtype=np.float32)
    nrm = np.array([[0.0, 0.0, 1.0]] * 3, dtype=np.float32)
    uv = np.array([[0.0, 0.0], [2.0, 0.0], [0.0, 3.0]], dtype=np.float32)
    idx = np.array([0, 1, 2], dtype=np.uint16)

    blob = encode_glb_bytes([GlbNodeMesh("tri", pos, nrm, uv, idx, 0, extras={"id": "b1"})], mats)
    summary = read_glb_summary(blob)
    assert summary["vertex_count"] == 3
    assert summary["triangle_count"] == 1
    assert summary["node_names"] == ["tri"]
    assert summary["bbox_min"] == [0.0, 0.0, 0.0]
    assert summary["bbox_max"] == [2.0, 3.0, 0.0]
    assert summary["nodes"][0]["extras"] == {"id": "b1"}

    bad_pos = pos.copy()
    bad_pos[0, 0] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        encode_glb_bytes([GlbNodeMesh("bad", bad_pos, nrm, uv, idx, 0)], mats)
    with pytest.raises(ValueError, match="index out of vertex bounds"):
        encode_glb_bytes([GlbNodeMesh("bad", pos, nrm, uv, np.array([0, 1, 9], dtype=np.uint16), 0)], mats)
    with pytest.raises(ValueError, match="Truncated GLB"):
        read_glb_summary(blob[:12])


def test_reconcile_buildings_provenance_and_fail_closed_mismatch(tmp_path: Path) -> None:
    p1 = Polygon([(582400, 6062100), (582420, 6062100), (582420, 6062120), (582400, 6062120)])
    p2 = Polygon([(582430, 6062100), (582450, 6062100), (582450, 6062120), (582430, 6062120)])
    p3 = Polygon([(582460, 6062100), (582480, 6062100), (582480, 6062120), (582460, 6062120)])
    p4 = Polygon([(582490, 6062100), (582510, 6062100), (582510, 6062120), (582490, 6062120)])

    pq = tmp_path / "buildings.parquet"
    write_geoparquet(
        [
            {"building_id": "grpk:b_lod2_csv", "rc_use_title": "Administrative", "centroid_e": 582410.0, "centroid_n": 6062110.0, "footprint_area_m2": 400.0, "geometry": p1},
            {"building_id": "grpk:b_lod2_nocsv", "rc_use_title": None, "centroid_e": 582440.0, "centroid_n": 6062110.0, "footprint_area_m2": 400.0, "geometry": p2},
            {"building_id": "grpk:b_lod1_csv", "rc_use_title": "Trade", "centroid_e": 582470.0, "centroid_n": 6062110.0, "footprint_area_m2": 400.0, "geometry": p3},
            {"building_id": "grpk:b_lod1_inferred", "rc_use_title": "Culture", "centroid_e": 582500.0, "centroid_n": 6062110.0, "footprint_area_m2": 400.0, "geometry": p4},
        ],
        pq,
        "EPSG:3346",
    )

    csv_p = tmp_path / "heights.csv"
    with csv_p.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["building_id", "z_ground_las07_m", "z_roof_p90_las07_m", "height_m", "lidar_point_count"])
        w.writerow(["grpk:b_lod2_csv", "98.5", "114.5", "16.0", "1200"])
        w.writerow(["grpk:b_lod1_csv", "99.0", "107.0", "8.0", "900"])

    meta_p = tmp_path / "meta.json"
    meta_p.write_text(
        json.dumps(
            {
                "covered_building_ids": ["grpk:b_lod2_csv", "grpk:b_lod2_nocsv"],
                "uncovered_building_ids": ["grpk:b_lod1_csv", "grpk:b_lod1_inferred"],
            }
        ),
        encoding="utf-8",
    )

    grid = np.full((10, 10), 100.25, dtype=np.float64)
    recs, counts = reconcile_buildings(pq, csv_p, meta_p, grid, 582380.0, 6062080.0, 20.0)
    assert counts == {
        "total_buildings": 4,
        "lod22_measured_lidar": 1,
        "lod22_lidar_mesh_terrain_ground": 1,
        "lod12_measured_lidar": 1,
        "lod12_inferred_rc_use": 1,
        "measured_height_count": 3,
        "inferred_height_count": 1,
    }
    assert recs["grpk:b_lod1_inferred"]["provenance"] == "inferred"
    assert recs["grpk:b_lod1_inferred"]["height_source"] == "estimated_from_rc_use"
    assert recs["grpk:b_lod1_inferred"]["z_ground_las07_m"] == 100.25

    # Fail closed if meta IDs do not match parquet
    bad_meta = tmp_path / "bad_meta.json"
    bad_meta.write_text(json.dumps({"covered_building_ids": ["grpk:b_lod2_csv"], "uncovered_building_ids": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="do not match"):
        reconcile_buildings(pq, csv_p, bad_meta, grid, 582380.0, 6062080.0, 20.0)


def test_fail_closed_fallbacks_and_split_node_building_ids(tmp_path: Path) -> None:
    """Opus A2 & A5: Fail closed on missing river / missing OVL2 mesh, and verify exact per-chunk building_ids."""
    origin_en = canonical_origin_epsg3346(CANONICAL_ORIGIN_WGS84)

    # 1. Missing river channel must fail closed instead of fabricating a fake water strip
    high_grid = np.full((12, 12), 102.0, dtype=np.float64)
    with pytest.raises(ValueError, match="No low-elevation river channel"):
        build_water_and_bridge_glb(
            high_grid, 582420.0, 6062320.0, 10.0, np.empty((0, 3)), origin_en, tmp_path / "wb.glb"
        )

    # 2. Covered building matching 0 OVL2 triangles must fail closed
    orig_lon, orig_lat = CANONICAL_ORIGIN_WGS84
    b1_poly = Polygon([(582440, 6062335), (582460, 6062335), (582460, 6062355), (582440, 6062355)])
    b2_poly = Polygon([(582480, 6062335), (582500, 6062335), (582500, 6062355), (582480, 6062355)])
    v1, t1, m1 = _make_gable_ovl2_building(582440, 6062335, 20.0, 10.0, 14.0, orig_lon, orig_lat)
    ovl1 = tmp_path / "one.ovl2"
    ovl1.write_bytes(encode_ovl2_bytes(v1, t1, m1, orig_lon, orig_lat))

    recs_missing = {
        "grpk:b1": {"building_id": "grpk:b1", "rc_use_title": "Other", "geometry_lod": "2.2", "height_source": "lidar_dr_lt", "provenance": "measured", "z_ground_las07_m": 96.0, "height_m": 14.0, "z_roof_las07_m": 110.0, "z_roof_p90_csv_las07_m": 110.0, "footprint_area_m2": 400.0, "centroid_epsg3346_en": [582450.0, 6062345.0], "wall_mat": MAT_WALL_OTHER, "geometry": b1_poly},
        "grpk:b2_empty": {"building_id": "grpk:b2_empty", "rc_use_title": "Other", "geometry_lod": "2.2", "height_source": "lidar_dr_lt", "provenance": "measured", "z_ground_las07_m": 96.0, "height_m": 14.0, "z_roof_las07_m": 110.0, "z_roof_p90_csv_las07_m": 110.0, "footprint_area_m2": 400.0, "centroid_epsg3346_en": [582490.0, 6062345.0], "wall_mat": MAT_WALL_OTHER, "geometry": b2_poly},
    }
    with pytest.raises(ValueError, match="matched 0 OVL2 triangles"):
        build_buildings_glb_and_cityjson(
            recs_missing, ovl1, origin_en, tmp_path / "b.glb", tmp_path / "i.json", tmp_path / "c.json"
        )

    # 3. Forced split into _p0 / _p1 nodes carries disjoint, exact per-chunk building_ids (Opus A5)
    v2, t2, m2 = _make_gable_ovl2_building(582480, 6062335, 20.0, 9.0, 12.0, orig_lon, orig_lat)
    v_both = np.vstack([v1, v2])
    t_both = np.vstack([t1, t2 + len(v1)])
    m_both = np.concatenate([m1, m2])
    ovl2 = tmp_path / "two.ovl2"
    ovl2.write_bytes(encode_ovl2_bytes(v_both, t_both, m_both, orig_lon, orig_lat))
    recs_two = {
        "grpk:b1": recs_missing["grpk:b1"],
        "grpk:b2": {**recs_missing["grpk:b2_empty"], "building_id": "grpk:b2"},
    }
    b_res = build_buildings_glb_and_cityjson(
        recs_two,
        ovl2,
        origin_en,
        tmp_path / "split.glb",
        tmp_path / "split_idx.json",
        tmp_path / "split.city.json",
        max_soup_verts_per_chunk=24,  # 8 wall tris = 24 soup verts per building -> forces 2 chunks!
    )
    s_sum = read_glb_summary(tmp_path / "split.glb")
    assert b_res["glb_node_count"] == s_sum["node_count"]
    wall_nodes = [n for n in s_sum["nodes"] if n["name"].startswith("wall_other_p")]
    assert len(wall_nodes) == 2
    ids_p0 = set(wall_nodes[0]["extras"]["building_ids"])
    ids_p1 = set(wall_nodes[1]["extras"]["building_ids"])
    assert ids_p0.isdisjoint(ids_p1)
    assert ids_p0 | ids_p1 == {"grpk:b1", "grpk:b2"}
    assert wall_nodes[0]["extras"]["building_count"] == 1
    assert wall_nodes[1]["extras"]["building_count"] == 1


def test_build_open_city_dataset_e2e_synthetic_tile(tmp_path: Path) -> None:
    """Opus A1-A4 E2E: mitred bridge, spillover mask at exact cells, shifted LiDAR deck, mesh height update, seams."""
    laspy = pytest.importorskip("laspy")
    e0, n0, e1, n1 = 582420.0, 6062320.0, 582620.0, 6062520.0
    step = 10.0

    # 1. Synthetic .las with Neris river (86.5 m) and banks (96 m), shifted LiDAR bridge (+1.2 m over defaults),
    #    and dense class-2 deck spillover RIGHT at (582518, 6062420) that MUST be masked out of terrain.
    es = np.arange(e0, e1 + 0.1, 4.0)
    ns = np.arange(n0, n1 + 0.1, 4.0)
    ee, nn = np.meshgrid(es, ns)
    zz = np.where((nn >= 6062385.0) & (nn <= 6062455.0), 86.5 + 0.001 * (ee - e0), 96.0 + 0.01 * (nn - n0))
    cls_g = np.full(ee.size, 2, dtype=np.uint8)

    bridge_shift_m = 1.20
    br_x, br_y, br_z, br_c = [], [], [], []
    for ce, cn, cz in ZALIASIS_TILTAS_CONTROL_EN_Z[1:-1]:
        for dx in np.linspace(-10.0, 10.0, 7):
            for dy in np.linspace(-6.0, 6.0, 5):
                br_x.append(ce + dx)
                br_y.append(cn + dy)
                br_z.append(cz + bridge_shift_m)
                br_c.append(6)
    # Dense class-2 spillover directly over mid-river deck cell (582520, 6062420)
    for dx in np.linspace(-4.0, 4.0, 9):
        for dy in np.linspace(-4.0, 4.0, 9):
            br_x.append(582520.0 + dx)
            br_y.append(6062420.0 + dy)
            br_z.append(97.95)
            br_c.append(2)

    lidar_dir = tmp_path / "lidar"
    lidar_dir.mkdir()
    hdr = laspy.LasHeader(point_format=6, version="1.4")
    hdr.offsets = np.array([e0, n0, 0.0])
    hdr.scales = np.array([0.001, 0.001, 0.001])
    las = laspy.LasData(hdr)
    las.x = np.concatenate([ee.ravel(), np.array(br_x)])
    las.y = np.concatenate([nn.ravel(), np.array(br_y)])
    las.z = np.concatenate([zz.ravel(), np.array(br_z)])
    las.classification = np.concatenate([cls_g, np.array(br_c, dtype=np.uint8)])
    las.write(lidar_dir / "synthetic_neris_bridge.las")

    # 2. Three synthetic buildings covering CSV-measured LoD2.2, mesh-derived LoD2.2 (no CSV!), and LoD1.2 courtyard hole
    b1_poly = Polygon([(582440, 6062335), (582460, 6062335), (582460, 6062355), (582440, 6062355)])
    b2_poly = Polygon([(582470, 6062335), (582490, 6062335), (582490, 6062355), (582470, 6062355)])
    b3_poly = Polygon(
        [(582560, 6062480), (582590, 6062480), (582590, 6062510), (582560, 6062510)],
        [[(582570, 6062490), (582580, 6062490), (582580, 6062500), (582570, 6062500)]],
    )
    pq_path = tmp_path / "buildings.parquet"
    write_geoparquet(
        [
            {"building_id": "grpk:syn_lod2_csv", "rc_use_title": "Administrative", "centroid_e": 582450.0, "centroid_n": 6062345.0, "footprint_area_m2": 400.0, "geometry": b1_poly},
            {"building_id": "grpk:syn_lod2_nocsv", "rc_use_title": None, "centroid_e": 582480.0, "centroid_n": 6062345.0, "footprint_area_m2": 400.0, "geometry": b2_poly},
            {"building_id": "grpk:syn_lod1_hole", "rc_use_title": "Trade", "centroid_e": 582575.0, "centroid_n": 6062495.0, "footprint_area_m2": 800.0, "geometry": b3_poly},
        ],
        pq_path,
        "EPSG:3346",
    )

    csv_path = tmp_path / "lidar_heights.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["building_id", "z_ground_las07_m", "z_roof_p90_las07_m", "height_m", "lidar_point_count"])
        w.writerow(["grpk:syn_lod2_csv", "96.2", "110.2", "14.0", "500"])

    orig_lon, orig_lat = CANONICAL_ORIGIN_WGS84
    v1, t1, m1 = _make_gable_ovl2_building(582440, 6062335, 20.0, 10.0, 14.0, orig_lon, orig_lat)
    v2, t2, m2 = _make_gable_ovl2_building(582470, 6062335, 20.0, 8.0, 11.5, orig_lon, orig_lat)
    ovl_path = tmp_path / "syn.ovl2"
    ovl_path.write_bytes(encode_ovl2_bytes(np.vstack([v1, v2]), np.vstack([t1, t2 + len(v1)]), np.concatenate([m1, m2]), orig_lon, orig_lat))

    meta_path = tmp_path / "syn.meta.json"
    meta_path.write_text(
        json.dumps(
            {
                "origin_wgs84": [orig_lon, orig_lat],
                "covered_building_ids": ["grpk:syn_lod2_csv", "grpk:syn_lod2_nocsv"],
                "uncovered_building_ids": ["grpk:syn_lod1_hole"],
            }
        ),
        encoding="utf-8",
    )

    cfg_path = tmp_path / "pilot.json"
    cfg_path.write_text(
        json.dumps({"tile_id": "vilnius_syn_test", "bbox_epsg3346_en": [e0, n0, e1, n1]}),
        encoding="utf-8",
    )

    out_dir = tmp_path / "open_city_out"
    manifest = build_open_city_dataset(
        lidar_dir=lidar_dir,
        buildings_parquet=pq_path,
        lidar_heights_csv=csv_path,
        ovl2_path=ovl_path,
        lod2_meta_json=meta_path,
        pilot_config_json=cfg_path,
        out_dir=out_dir,
        grid_spacing_m=step,
    )

    # 3. Validate manifest schema, SHA-256 hashes, inventory counts, and true geometry elevation bounds
    assert validate_json_file(out_dir / "dataset_manifest.json", "dataset_manifest.schema.json") == []
    assert manifest["building_inventory"] == {
        "total_buildings": 3,
        "lod22_measured_lidar": 1,
        "lod22_lidar_mesh_terrain_ground": 1,
        "lod12_measured_lidar": 0,
        "lod12_inferred_rc_use": 1,
        "measured_height_count": 2,
        "inferred_height_count": 1,
    }
    assert manifest["assets"]["terrain_glb"]["provenance"] == "measured_with_gap_fill"
    assert manifest["assets"]["terrain_glb"]["populated_fraction"] > 0.9

    for entry in manifest["assets"].values():
        fp = out_dir / entry["path"]
        raw = fp.read_bytes()
        assert len(raw) == entry["size_bytes"]
        assert hashlib.sha256(raw).hexdigest() == entry["sha256"]

    # Opus A4: Assert terrain height AT the spillover cell (582520, 6062420) stays carved at river level (< 88 m)
    origin_en = canonical_origin_epsg3346(CANONICAL_ORIGIN_WGS84)
    all_t_pos = []
    for qname in ("terrain_sw", "terrain_se", "terrain_nw", "terrain_ne"):
        p, _, _, _ = _decode_glb_node_arrays(out_dir / "terrain.glb", qname)
        all_t_pos.append(gltf_enu_to_epsg3346_las07(p, origin_en, CANONICAL_ORIGIN_LAS07_M))
    t_enz = np.vstack(all_t_pos)
    spill_mask = (np.abs(t_enz[:, 0] - 582520.0) <= 1.0) & (np.abs(t_enz[:, 1] - 6062420.0) <= 1.0)
    assert np.any(spill_mask)
    assert float(t_enz[spill_mask, 2].max()) < 88.0

    # Verify exact shared vertex positions & normals across terrain_sw and terrain_se seam
    sw_p, sw_n, _, _ = _decode_glb_node_arrays(out_dir / "terrain.glb", "terrain_sw")
    se_p, se_n, _, _ = _decode_glb_node_arrays(out_dir / "terrain.glb", "terrain_se")
    seam_x = float(sw_p[:, 0].max())
    sw_edge = sw_p[np.isclose(sw_p[:, 0], seam_x, atol=1e-4)]
    se_edge = se_p[np.isclose(se_p[:, 0], seam_x, atol=1e-4)]
    sw_enrm = sw_n[np.isclose(sw_p[:, 0], seam_x, atol=1e-4)]
    se_enrm = se_n[np.isclose(se_p[:, 0], seam_x, atol=1e-4)]
    assert len(sw_edge) == len(se_edge) and len(sw_edge) >= 3
    ord_sw = np.argsort(sw_edge[:, 2])
    ord_se = np.argsort(se_edge[:, 2])
    assert np.allclose(sw_edge[ord_sw], se_edge[ord_se], atol=1e-5)
    assert np.allclose(sw_enrm[ord_sw], se_enrm[ord_se], atol=1e-5)

    # Opus A4: Assert lidar_roofer_mesh_terrain_ground building height was updated from lifted OVL2 mesh (11.5 m)
    idx_doc = strict_json_loads((out_dir / "buildings_index.json").read_text(encoding="utf-8"))
    by_id = {b["building_id"]: b for b in idx_doc["buildings"]}
    assert by_id["grpk:syn_lod2_nocsv"]["height_source"] == "lidar_roofer_mesh_terrain_ground"
    assert by_id["grpk:syn_lod2_nocsv"]["height_m"] == pytest.approx(11.5, abs=0.2)
    assert by_id["grpk:syn_lod1_hole"]["provenance"] == "inferred"

    # CityJSON 2.0 integrity
    cj = strict_json_loads((out_dir / "vilnius_buildings.city.json").read_text(encoding="utf-8"))
    assert cj["type"] == "CityJSON" and cj["version"] == "2.0"
    assert set(cj["CityObjects"].keys()) == {"grpk:syn_lod2_csv", "grpk:syn_lod2_nocsv", "grpk:syn_lod1_hole"}

    # Opus A1 & A4: Bridge LiDAR refinement, continuous shared-edge deck (no holes!), and girder strictly below deck
    wb_sum = read_glb_summary(out_dir / "water_bridge.glb")
    assert wb_sum["node_names"] == ["neris_water_surface", "zaliasis_tiltas_deck", "zaliasis_tiltas_structure"]
    water_extras = wb_sum["nodes"][0]["extras"]
    assert water_extras["provenance"] == "derived_from_lidar_ground_channel"
    assert water_extras["water_offset_above_channel_m"] == pytest.approx(0.15, abs=1e-6)

    deck_extras = wb_sum["nodes"][1]["extras"]
    assert deck_extras["lidar_refined_stations"] == 5
    assert deck_extras["deck_elevation_range_las07_m"][1] == pytest.approx(96.75 + bridge_shift_m, abs=0.15)
    assert deck_extras["clearance_above_neris_m"] > 9.0

    # Check continuous shared edges across all 24 deck quads (48 triangles): 25 stations -> 50 unique XY edge points
    d_pos, _, _, d_idx = _decode_glb_node_arrays(out_dir / "water_bridge.glb", "zaliasis_tiltas_deck")
    d_tris = d_pos[d_idx].reshape(-1, 3, 3)
    assert len(d_tris) == 48
    # Consecutive quads (pairs of 2 tris) must share exact station edge endpoints (distance == 0)
    for seg in range(23):
        quad_a_pts = np.unique(np.round(d_tris[2 * seg : 2 * seg + 2].reshape(-1, 3), 3), axis=0)
        quad_b_pts = np.unique(np.round(d_tris[2 * seg + 2 : 2 * seg + 4].reshape(-1, 3), 3), axis=0)
        shared = sum(
            1 for pa in quad_a_pts if np.any(np.linalg.norm(quad_b_pts - pa, axis=1) < 1e-3)
        )
        assert shared == 2, f"Bridge deck discontinuity between segment {seg} and {seg + 1}: shared={shared}"

    # Verify girder interior vertices NEVER rise above the sloped deck surface (only outer parapets rise above deck)
    s_pos, _, _, _ = _decode_glb_node_arrays(out_dir / "water_bridge.glb", "zaliasis_tiltas_structure")
    d_enz = gltf_enu_to_epsg3346_las07(d_pos, origin_en, CANONICAL_ORIGIN_LAS07_M)
    s_enz = gltf_enu_to_epsg3346_las07(s_pos, origin_en, CANONICAL_ORIGIN_LAS07_M)
    # Any structure vertex with Z > deck_min that sits > 1.0 m inside the outer edges must be <= nearest deck Z - 0.01
    # Check centerline strip (within 8 m of centerline, well clear of the 0.5 m outer parapets at +-12 m)
    ctrl_arr = np.asarray(ZALIASIS_TILTAS_CONTROL_EN_Z, dtype=np.float64)
    for sv in s_enz:
        # Interpolate expected centerline E at sv's N
        if not (ctrl_arr[0, 1] <= sv[1] <= ctrl_arr[-1, 1]):
            continue
        ce_at_n = float(np.interp(sv[1], ctrl_arr[:, 1], ctrl_arr[:, 0]))
        if abs(sv[0] - ce_at_n) < 8.0:
            # Nearest deck triangle vertex elevation along same N band
            near_d = d_enz[np.abs(d_enz[:, 1] - sv[1]) <= 6.5]
            if len(near_d):
                # Interpolate exact deck Z at sv's N from the 2 adjacent stations
                order = np.argsort(np.abs(near_d[:, 1] - sv[1]))
                local_deck_z = float(np.interp(sv[1], sorted(set(near_d[:, 1])), [float(np.median(near_d[near_d[:, 1] == ny_v, 2])) for ny_v in sorted(set(near_d[:, 1]))]))
                assert sv[2] <= local_deck_z - 0.01, f"Girder intrudes above walkable deck: {sv[2]:.3f} vs deck {local_deck_z:.3f}"

    # Opus A3: elevation_range_las07_m must strictly enclose ALL exported GLB vertices (including pier bases!)
    ev_min, ev_max = manifest["coordinate_system"]["elevation_range_las07_m"]
    for glb_name in ("terrain.glb", "buildings_lod2.glb", "water_bridge.glb"):
        gs = read_glb_summary(out_dir / glb_name)
        assert ev_min <= round(gs["bbox_min"][1] + CANONICAL_ORIGIN_LAS07_M, 2) + 0.02
        assert ev_max >= round(gs["bbox_max"][1] + CANONICAL_ORIGIN_LAS07_M, 2) - 0.02


def test_dataset_manifest_schema_accepts_sample_and_rejects_invalid(tmp_path: Path) -> None:
    sample = ROOT / "examples" / "sample_dataset_manifest.json"
    assert validate_json_file(sample, "dataset_manifest.schema.json") == []

    bad_sa = strict_json_loads(sample.read_text(encoding="utf-8"))
    bad_sa["attributions"][0]["dataset"] = "Panoramax CC-BY-SA"
    bad_p = tmp_path / "bad_sa.json"
    bad_p.write_text(json.dumps(bad_sa), encoding="utf-8")
    errs = validate_json_file(bad_p, "dataset_manifest.schema.json")
    assert any("share-alike" in e.lower() for e in errs)

    bad_crs = strict_json_loads(sample.read_text(encoding="utf-8"))
    bad_crs["coordinate_system"]["horizontal_crs"] = "EPSG:3857"
    bad_p2 = tmp_path / "bad_crs.json"
    bad_p2.write_text(json.dumps(bad_crs), encoding="utf-8")
    assert validate_json_file(bad_p2, "dataset_manifest.schema.json") != []

    # Semantic inventory sum rejection
    bad_sum = strict_json_loads(sample.read_text(encoding="utf-8"))
    bad_sum["building_inventory"]["total_buildings"] = 999
    bad_p3 = tmp_path / "bad_sum.json"
    bad_p3.write_text(json.dumps(bad_sum), encoding="utf-8")
    errs3 = validate_json_file(bad_p3, "dataset_manifest.schema.json")
    assert any("bucket sum" in e for e in errs3)
