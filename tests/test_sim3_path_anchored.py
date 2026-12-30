"""Tests for path_wgs84-anchored Sim(3) initialization, Three.js ENU transforms, and sync propagation."""
from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
from shapely.geometry import LineString, Polygon

from pipeline.build_lod2 import _wgs84_to_deckgl_meter_offsets
from pipeline.geo import lks94_to_wgs84, wgs84_to_lks94, write_geoparquet
from pipeline.review_scan import (
    VILNIUS_ENU_CONVENTION,
    VILNIUS_ENU_ORIGIN_WGS84,
    align_scan_to_lidar,
    compute_enu_world_transform,
    estimate_trajectory_sim3_init,
    evaluate_alignment_gates,
    load_path_wgs84_from_json,
    main as review_scan_main,
    validate_path_wgs84,
)
from pipeline.spz_preview import encode_spz_v3_bytes
from pipeline.sync_published_scans import (
    ALLOWED_RELEASE_URL_PREFIX,
    sync_published_scans,
    validate_published_catalog,
)
from pipeline.validate_schemas import strict_json_loads

ROOT = Path(__file__).resolve().parent.parent


def _make_catalog_entry(scan_id: str, **extra: object) -> dict:
    entry = {
        "scan_id": scan_id,
        "title": f"Block {scan_id}",
        "release_tag": "scans-v0.1",
        "release_url": "https://github.com/TheSpy/open-vilnius-3d/releases/tag/scans-v0.1",
        "license": "CC-BY-4.0",
        "captured_at": "2026-12-30",
        "contributor": "test-user",
        "capture_method": "colab_pycolmap_gsplat_v1.5",
        "gps_prior_wgs84": [25.2795, 54.6864],
        "gdpr_signoff": {"reviewer": "test-user", "signed_at": "2026-12-30", "status": "approved_zero_pii"},
        "assets": {
            "spz": {
                "filename": f"{scan_id}.spz",
                "url": f"{ALLOWED_RELEASE_URL_PREFIX}scans-v0.1/{scan_id}.spz",
                "sha256": "a" * 64,
                "size_bytes": 1024,
            },
            "sparse_cams": {
                "filename": f"{scan_id}.sparse_cams.json",
                "url": f"{ALLOWED_RELEASE_URL_PREFIX}scans-v0.1/{scan_id}.sparse_cams.json",
                "sha256": "b" * 64,
                "size_bytes": 512,
            },
            "align_pts": {
                "filename": f"{scan_id}.align_pts.npy",
                "url": f"{ALLOWED_RELEASE_URL_PREFIX}scans-v0.1/{scan_id}.align_pts.npy",
                "sha256": "c" * 64,
                "size_bytes": 512,
            },
            "camera_centers": {
                "filename": f"{scan_id}.camera_centers.npy",
                "url": f"{ALLOWED_RELEASE_URL_PREFIX}scans-v0.1/{scan_id}.camera_centers.npy",
                "sha256": "d" * 64,
                "size_bytes": 256,
            },
        },
    }
    entry.update(extra)
    return entry


def test_validate_path_wgs84_and_trajectory_sim3_init() -> None:
    for bad in (
        [],
        [[25.27, 54.68]],
        [[25.27, True], [25.28, 54.69]],
        [[200.0, 54.68], [25.28, 54.69]],
        [[25.27, float("nan")], [25.28, 54.69]],
    ):
        with pytest.raises(ValueError):
            validate_path_wgs84(bad)

    # Synthetic 95 m curved Vilnius walk in EPSG:3346 -> transformed to non-metric tilted raw space
    t = np.linspace(0.0, 1.0, 40)
    base_e = 582495.0 + 18.0 * np.sin(t * math.pi)
    base_n = 6061900.0 - 90.0 * t
    cams_world = np.column_stack([base_e, base_n, np.full_like(t, 101.55)])
    sample_idx = np.linspace(0, len(t) - 1, 10, dtype=int)
    path_wgs84 = [list(lks94_to_wgs84(float(base_e[i]), float(base_n[i]))) for i in sample_idx]

    true_world_per_raw = 7.8
    yaw = math.radians(137.0)
    pitch = math.radians(11.0)
    roll = math.radians(-7.0)
    Rz = np.array([[math.cos(yaw), -math.sin(yaw), 0], [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1]])
    Ry = np.array([[math.cos(pitch), 0, math.sin(pitch)], [0, 1, 0], [-math.sin(pitch), 0, math.cos(pitch)]])
    Rx = np.array([[1, 0, 0], [0, math.cos(roll), -math.sin(roll)], [0, math.sin(roll), math.cos(roll)]])
    R_raw_to_world = Rz @ Ry @ Rx
    cams_raw = ((cams_world - np.array([582500.0, 6061850.0, 100.0])) @ R_raw_to_world) / true_world_per_raw + np.array(
        [2.0, -1.5, 0.4]
    )
    up_prior_raw = R_raw_to_world.T @ np.array([0.0, 0.0, 1.0])

    init = estimate_trajectory_sim3_init(cams_raw, path_wgs84, camera_up_prior=up_prior_raw)
    assert init["s_init"] == pytest.approx(true_world_per_raw, rel=0.02)
    assert init["path_length_m"] > 90.0
    assert init["trajectory_rmse_m"] < 0.8

    # Too-short path (< 5 m) must fail closed
    short_path = [list(lks94_to_wgs84(582500.0, 6061850.0)), list(lks94_to_wgs84(582501.0, 6061851.0))]
    with pytest.raises(ValueError, match="shorter than minimum"):
        estimate_trajectory_sim3_init(cams_raw, short_path, camera_up_prior=up_prior_raw)


def test_compute_enu_world_transform_matches_ovl2_frame() -> None:
    # Build a known proper Sim(3) raw -> EPSG:3346+LAS07 transform near Vilniaus g.
    scale = 9.5
    ang = math.radians(32.0)
    R = np.array([[math.cos(ang), -math.sin(ang), 0], [math.sin(ang), math.cos(ang), 0], [0, 0, 1]], dtype=np.float64)
    # Apply COLMAP -Y up flip (180 deg around X, det=+1)
    R_colmap = np.diag([1.0, -1.0, -1.0])
    T_3346 = np.eye(4, dtype=np.float64)
    T_3346[:3, :3] = scale * (R @ R_colmap)
    T_3346[:3, 3] = np.array([582499.1, 6061859.4, 102.5])
    ground_z = 101.25

    enu = compute_enu_world_transform(T_3346, ground_elevation_las07_m=ground_z)
    assert enu["world_transform_enu_convention"] == VILNIUS_ENU_CONVENTION
    assert enu["world_transform_enu_origin_wgs84"] == [round(VILNIUS_ENU_ORIGIN_WGS84[0], 6), round(VILNIUS_ENU_ORIGIN_WGS84[1], 6)]
    assert enu["scale_to_meters"] == pytest.approx(scale, rel=1e-4)
    assert enu["ground_elevation_las07_m"] == pytest.approx(ground_z, abs=1e-3)

    M_enu = np.asarray(enu["world_transform_enu_4x4"], dtype=np.float64).reshape(4, 4)
    assert np.allclose(M_enu[3], [0.0, 0.0, 0.0, 1.0], atol=1e-6)
    assert float(np.linalg.det(M_enu[:3, :3])) > 0.0

    # Verify arbitrary raw points map identically to direct EPSG:3346 -> WGS84 -> OVL2 Three.js +Y-up projection
    rng = np.random.default_rng(77)
    raw_pts = rng.uniform(-3.0, 3.0, size=(20, 3))
    pts_enu = (raw_pts @ M_enu[:3, :3].T) + M_enu[:3, 3]
    pts_3346 = (raw_pts @ T_3346[:3, :3].T) + T_3346[:3, 3]
    for i in range(len(raw_pts)):
        lon, lat = lks94_to_wgs84(float(pts_3346[i, 0]), float(pts_3346[i, 1]))
        ex, ny = _wgs84_to_deckgl_meter_offsets(
            np.array([lon]), np.array([lat]), VILNIUS_ENU_ORIGIN_WGS84[0], VILNIUS_ENU_ORIGIN_WGS84[1]
        )
        expected = np.array([float(ex[0]), float(pts_3346[i, 2]) - ground_z, -float(ny[0])])
        assert np.linalg.norm(pts_enu[i] - expected) < 0.02


def test_path_wgs84_anchored_sim3_recovers_corridor_and_passes_production_gates() -> None:
    rng = np.random.default_rng(2026)
    cx, cy, cz = 582500.0, 6061860.0, 101.0
    gates = strict_json_loads((ROOT / "config" / "pilot_tile.json").read_text(encoding="utf-8"))["review_gates"]

    # 80 m synthetic Vilnius street corridor with asymmetric facade recess (unambiguous along-street lock)
    gx = rng.uniform(-8.0, 8.0, 14000)
    gy = rng.uniform(-45.0, 45.0, 14000)
    gz = np.zeros_like(gx) + rng.normal(0.0, 0.015, len(gx))
    lidar_g = np.column_stack([gx, gy, gz]) + np.array([cx, cy, cz])

    # East wall at x=+6 (with a recess at y in [10, 25] -> x=+9) and west wall at x=-6
    wy_e1 = rng.uniform(-42.0, 10.0, 4000)
    wy_e2 = rng.uniform(10.0, 25.0, 1800)
    wy_e3 = rng.uniform(25.0, 42.0, 2000)
    wy_w = rng.uniform(-42.0, 42.0, 5000)
    lidar_f = np.vstack(
        [
            np.column_stack([np.full(len(wy_e1), 6.0), wy_e1, rng.uniform(0.5, 13.0, len(wy_e1))]),
            np.column_stack([np.full(len(wy_e2), 9.0), wy_e2, rng.uniform(0.5, 13.0, len(wy_e2))]),
            np.column_stack([np.full(len(wy_e3), 6.0), wy_e3, rng.uniform(0.5, 13.0, len(wy_e3))]),
            np.column_stack([np.full(len(wy_w), -6.0), wy_w, rng.uniform(0.5, 13.0, len(wy_w))]),
            np.column_stack([rng.uniform(6.0, 9.0, 600), np.full(600, 10.0), rng.uniform(0.5, 13.0, 600)]),
            np.column_stack([rng.uniform(6.0, 9.0, 600), np.full(600, 25.0), rng.uniform(0.5, 13.0, 600)]),
        ]
    ) + np.array([cx, cy, cz])

    # Scan points & cameras in true world local coordinates
    sg = np.column_stack([rng.uniform(-4.5, 4.5, 700), rng.uniform(-35.0, 35.0, 700), rng.normal(0.0, 0.02, 700)])
    sf_e1 = np.column_stack([np.full(500, 6.0), rng.uniform(-35.0, 10.0, 500), rng.uniform(1.5, 11.0, 500)])
    sf_e2 = np.column_stack([np.full(300, 9.0), rng.uniform(10.0, 25.0, 300), rng.uniform(1.5, 11.0, 300)])
    sf_e3 = np.column_stack([np.full(300, 6.0), rng.uniform(25.0, 35.0, 300), rng.uniform(1.5, 11.0, 300)])
    sf_w = np.column_stack([np.full(600, -6.0), rng.uniform(-35.0, 35.0, 600), rng.uniform(1.5, 11.0, 600)])
    sf_ret1 = np.column_stack([rng.uniform(6.0, 9.0, 220), np.full(220, 10.0), rng.uniform(1.5, 11.0, 220)])
    sf_ret2 = np.column_stack([rng.uniform(6.0, 9.0, 220), np.full(220, 25.0), rng.uniform(1.5, 11.0, 220)])
    true_world_local = np.vstack([sg, sf_e1, sf_e2, sf_e3, sf_w, sf_ret1, sf_ret2])

    cam_y = np.linspace(34.0, -34.0, 50)
    cam_x = 1.5 * np.sin(np.linspace(0.0, math.pi, 50))
    cams_world_local = np.column_stack([cam_x, cam_y, np.full(50, 1.55)])

    # Non-metric ~9.2x raw scale (typical unnormalized COLMAP scale) + yaw & slight tilt
    true_world_per_raw = 9.2
    yaw, pitch, roll = map(math.radians, (163.0, 4.0, -3.0))
    Rz = np.array([[math.cos(yaw), -math.sin(yaw), 0], [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1]])
    Ry = np.array([[math.cos(pitch), 0, math.sin(pitch)], [0, 1, 0], [-math.sin(pitch), 0, math.cos(pitch)]])
    Rx = np.array([[1, 0, 0], [0, math.cos(roll), -math.sin(roll)], [0, math.sin(roll), math.cos(roll)]])
    R_raw_to_world = Rz @ Ry @ Rx
    raw_offset = np.array([1.2, -0.8, 0.5])

    scan_raw = (true_world_local @ R_raw_to_world) / true_world_per_raw + raw_offset
    cams_raw = (cams_world_local @ R_raw_to_world) / true_world_per_raw + raw_offset
    up_prior_raw = R_raw_to_world.T @ np.array([0.0, 0.0, 1.0])

    # Build noisy phone GPS path_wgs84 (~0.8 m jitter) spanning full walk, plus a badly off-corridor legacy gps_prior (120 m away!)
    sample_idx = np.linspace(0, len(cams_world_local) - 1, 10, dtype=int)
    gps_noise = rng.normal(0.0, 0.8, size=(len(sample_idx), 2))
    path_3346 = cams_world_local[sample_idx, :2] + np.array([cx, cy]) + gps_noise
    path_wgs84 = [list(lks94_to_wgs84(float(e), float(n))) for e, n in path_3346]

    res = align_scan_to_lidar(
        scan_raw,
        lidar_g,
        lidar_f,
        (cx + 120.0, cy + 90.0),  # deliberately off-corridor legacy prior ignored when path_wgs84 is supplied
        camera_centers=cams_raw,
        camera_up_prior=up_prior_raw,
        path_wgs84=path_wgs84,
    )
    assert res["alignment_mode"] == "trajectory_path_wgs84_sim3"
    assert res["scale_to_meters"] == pytest.approx(true_world_per_raw, rel=0.02)
    assert res["ground_elevation_las07_m"] == pytest.approx(cz, abs=0.15)
    assert 1.35 <= res["implied_camera_height_m"] <= 1.75
    assert isinstance(res["world_transform_enu_4x4"], list) and len(res["world_transform_enu_4x4"]) == 16

    T_rec = np.asarray(res["matrix_3346_row_major"], dtype=np.float64).reshape(4, 4)
    recovered_world = (scan_raw @ T_rec[:3, :3].T) + T_rec[:3, 3]
    true_world = true_world_local + np.array([cx, cy, cz])
    true_err_m = float(np.sqrt(np.mean(np.sum((recovered_world - true_world) ** 2, axis=1))))
    assert true_err_m < 0.25

    passed, reasons = evaluate_alignment_gates(res, gates)
    assert passed, f"Expected trajectory-anchored Sim(3) to pass production gates, got {reasons}"


def test_sync_published_scans_validates_and_propagates_enu_alignment_metadata(tmp_path: Path) -> None:
    # Build a valid isotropic Sim(3) ENU 4x4 matrix with scale=8.5
    scale = 8.5
    M = np.eye(4, dtype=np.float64)
    M[:3, :3] = scale * np.diag([1.0, -1.0, -1.0])
    M[:3, 3] = [12.5, 0.2, -340.0]
    mat_flat = [float(v) for v in M.ravel()]

    # 1. Valid optional alignment fields pass catalog validation
    good = _make_catalog_entry(
        "vilnius_enu_ok",
        world_transform_enu_4x4=mat_flat,
        scale_to_meters=scale,
        ground_elevation_las07_m=101.25,
        linked_building_ids=["grpk:abc-1", "grpk:abc-2", "grpk:abc-1"],
        corridor_half_width_m=3.2,
        overlap_t_start=0.10,
        overlap_t_end=0.90,
    )
    assert len(validate_published_catalog({"schema_version": "1.0.0", "scans": [good]})) == 1

    # 2. Fail-closed rejections for malformed ENU / scale / elevation / overlap fields
    bad_col_major = [
        scale, 0.0, 0.0, 0.0,
        0.0, -scale, 0.0, 0.0,
        0.0, 0.0, -scale, 0.0,
        12.5, 0.2, -340.0, 1.0,
    ]
    bad_reflection = [float(v) for v in np.diag([scale, scale, -scale, 1.0]).ravel()]
    bad_shear = [
        scale, scale * 0.5, 0.0, 0.0,
        0.0, scale, 0.0, 0.0,
        0.0, 0.0, scale, 0.0,
        0.0, 0.0, 0.0, 1.0,
    ]
    bad_too_large = [float(v) for v in np.diag([250.0, 250.0, 250.0, 1.0]).ravel()]
    bad_too_small = [float(v) for v in np.diag([0.005, 0.005, 0.005, 1.0]).ravel()]
    bad_cases = [
        ({"world_transform_enu_4x4": [1.0, 2.0]}, "16-element numeric row-major"),
        ({"world_transform_enu_4x4": bad_col_major}, "bottom row must be"),
        ({"world_transform_enu_4x4": bad_reflection}, "determinant must be > 0"),
        ({"world_transform_enu_4x4": bad_shear}, "isotropic Sim\\(3\\)"),
        ({"world_transform_enu_4x4": bad_too_large}, "derived scale .* outside"),
        ({"world_transform_enu_4x4": bad_too_small}, "derived scale .* outside"),
        ({"world_transform_enu_4x4": mat_flat, "world_transform_enu_origin_wgs84": [25.27, 54.68]}, "must equal"),
        ({"world_transform_enu_4x4": mat_flat, "world_transform_enu_convention": "wrong_conv"}, "must equal"),
        ({"world_transform_enu_4x4": mat_flat, "scale_to_meters": 2.0}, "disagrees with"),
        ({"scale_to_meters": 0.0}, "scale_to_meters must be"),
        ({"ground_elevation_las07_m": 999.0}, "ground_elevation_las07_m must be"),
        ({"corridor_half_width_m": 0.2}, "corridor_half_width_m must be"),
        ({"overlap_t_start": 0.7, "overlap_t_end": 0.3}, "must be < overlap_t_end"),
        ({"linked_building_ids": ["ok\nbad"]}, "linked_building_ids\\[0\\] is invalid"),
    ]
    for extra, pattern in bad_cases:
        with pytest.raises(ValueError, match=pattern):
            validate_published_catalog({"schema_version": "1.0.0", "scans": [_make_catalog_entry("vilnius_bad_enu", **extra)]})

    # 3. End-to-end sync propagation into meta.json and index.json
    rng = np.random.default_rng(321)
    n = 200
    pos = np.column_stack([rng.uniform(-3, 3, n), rng.uniform(-2, 0, n), rng.uniform(1, 7, n)]).astype(np.float32)
    spz_b = encode_spz_v3_bytes(
        pos,
        np.full((n, 3), -1.8, dtype=np.float32),
        np.tile(np.array([[0.0, 0.0, 0.0, 1.0]], dtype=np.float32), (n, 1)),
        np.full(n, 0.9, dtype=np.float32),
        np.full((n, 3), 0.6, dtype=np.float32),
    )
    cams_arr = np.column_stack([np.linspace(-2, 2, 6), np.full(6, -1.0), np.full(6, 1.0)]).astype(np.float64)
    sc_bytes = json.dumps([{"name": f"{i:04d}.jpg", "down_xyz": [0.0, 1.0, 0.0]} for i in range(6)]).encode("utf-8")

    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    sid = "vilnius_enu_sync"
    (cache_dir / f"{sid}.spz").write_bytes(spz_b)
    np.save(cache_dir / f"{sid}.align_pts.npy", pos[:100])
    np.save(cache_dir / f"{sid}.camera_centers.npy", cams_arr)
    (cache_dir / f"{sid}.sparse_cams.json").write_bytes(sc_bytes)

    def _asset(fname: str) -> dict:
        raw = (cache_dir / fname).read_bytes()
        return {
            "filename": fname,
            "url": f"{ALLOWED_RELEASE_URL_PREFIX}scans-v0.1/{fname}",
            "sha256": hashlib.sha256(raw).hexdigest(),
            "size_bytes": len(raw),
        }

    entry = _make_catalog_entry(
        sid,
        world_transform_enu_4x4=mat_flat,
        ground_elevation_las07_m=101.25,
        linked_building_ids=["grpk:b1", "grpk:b2"],
        corridor_half_width_m=3.0,
        overlap_t_start=0.08,
        overlap_t_end=0.92,
    )
    entry["assets"] = {
        "spz": _asset(f"{sid}.spz"),
        "sparse_cams": _asset(f"{sid}.sparse_cams.json"),
        "align_pts": _asset(f"{sid}.align_pts.npy"),
        "camera_centers": _asset(f"{sid}.camera_centers.npy"),
    }
    cat_path = tmp_path / "catalog.json"
    cat_path.write_text(json.dumps({"schema_version": "1.0.0", "scans": [entry]}, indent=2), encoding="utf-8")
    out_dir = tmp_path / "out"

    idx = sync_published_scans(cat_path, out_dir, local_cache_dir=cache_dir)
    idx_item = idx["scans"][0]
    assert idx_item["has_world_transform_enu"] is True
    assert idx_item["scale_to_meters"] == pytest.approx(scale, abs=1e-5)
    assert idx_item["ground_elevation_las07_m"] == pytest.approx(101.25, abs=1e-3)

    meta = json.loads((out_dir / sid / "meta.json").read_text(encoding="utf-8"))
    assert meta["world_transform_enu_4x4"] == pytest.approx(mat_flat, abs=1e-5)
    assert meta["world_transform_enu_convention"] == VILNIUS_ENU_CONVENTION
    assert meta["scale_to_meters"] == pytest.approx(scale, abs=1e-5)
    assert meta["ground_elevation_las07_m"] == pytest.approx(101.25, abs=1e-3)
    assert meta["linked_building_ids"] == ["grpk:b1", "grpk:b2"]
    assert meta["corridor_half_width_m"] == pytest.approx(3.0, abs=1e-3)
    assert meta["overlap_t_start"] == pytest.approx(0.08, abs=1e-4)
    assert meta["overlap_t_end"] == pytest.approx(0.92, abs=1e-4)


def _make_synthetic_corridor(
    rng: np.random.Generator,
    cx: float = 582500.0,
    cy: float = 6061860.0,
    cz: float = 101.0,
    n_ground_scan: int = 700,
    underground_outliers: int = 0,
    clustered_start_cams: int = 0,
    true_world_per_raw: float = 9.2,
    yaw_deg: float = 163.0,
    pitch_deg: float = 4.0,
    roll_deg: float = -3.0,
) -> dict:
    """Build a synthetic 80 m Vilnius street corridor with asymmetric recess and known ground truth."""
    gx = rng.uniform(-8.0, 8.0, 14000)
    gy = rng.uniform(-45.0, 45.0, 14000)
    gz = rng.normal(0.0, 0.015, len(gx))
    lidar_g = np.column_stack([gx, gy, gz]) + np.array([cx, cy, cz])

    wy_e1 = rng.uniform(-42.0, 10.0, 4000)
    wy_e2 = rng.uniform(10.0, 25.0, 1800)
    wy_e3 = rng.uniform(25.0, 42.0, 2000)
    wy_w = rng.uniform(-42.0, 42.0, 5000)
    lidar_f = np.vstack(
        [
            np.column_stack([np.full(len(wy_e1), 6.0), wy_e1, rng.uniform(0.5, 13.0, len(wy_e1))]),
            np.column_stack([np.full(len(wy_e2), 9.0), wy_e2, rng.uniform(0.5, 13.0, len(wy_e2))]),
            np.column_stack([np.full(len(wy_e3), 6.0), wy_e3, rng.uniform(0.5, 13.0, len(wy_e3))]),
            np.column_stack([np.full(len(wy_w), -6.0), wy_w, rng.uniform(0.5, 13.0, len(wy_w))]),
            np.column_stack([rng.uniform(6.0, 9.0, 600), np.full(600, 10.0), rng.uniform(0.5, 13.0, 600)]),
            np.column_stack([rng.uniform(6.0, 9.0, 600), np.full(600, 25.0), rng.uniform(0.5, 13.0, 600)]),
        ]
    ) + np.array([cx, cy, cz])

    parts = []
    if n_ground_scan > 0:
        parts.append(
            np.column_stack(
                [rng.uniform(-4.5, 4.5, n_ground_scan), rng.uniform(-35.0, 35.0, n_ground_scan), rng.normal(0.0, 0.02, n_ground_scan)]
            )
        )
    if underground_outliers > 0:
        parts.append(
            np.column_stack(
                [
                    rng.uniform(-4.0, 4.0, underground_outliers),
                    rng.uniform(-30.0, 30.0, underground_outliers),
                    rng.uniform(-2.5, -1.2, underground_outliers),
                ]
            )
        )
    parts.extend(
        [
            np.column_stack([np.full(500, 6.0), rng.uniform(-35.0, 10.0, 500), rng.uniform(1.5, 11.0, 500)]),
            np.column_stack([np.full(300, 9.0), rng.uniform(10.0, 25.0, 300), rng.uniform(1.5, 11.0, 300)]),
            np.column_stack([np.full(300, 6.0), rng.uniform(25.0, 35.0, 300), rng.uniform(1.5, 11.0, 300)]),
            np.column_stack([np.full(600, -6.0), rng.uniform(-35.0, 35.0, 600), rng.uniform(1.5, 11.0, 600)]),
            np.column_stack([rng.uniform(6.0, 9.0, 220), np.full(220, 10.0), rng.uniform(1.5, 11.0, 220)]),
            np.column_stack([rng.uniform(6.0, 9.0, 220), np.full(220, 25.0), rng.uniform(1.5, 11.0, 220)]),
        ]
    )
    true_world_local = np.vstack(parts)

    cam_y_walk = np.linspace(34.0, -34.0, 50)
    cam_x_walk = 1.5 * np.sin(np.linspace(0.0, math.pi, 50))
    cams_walk = np.column_stack([cam_x_walk, cam_y_walk, np.full(50, 1.55)])
    if clustered_start_cams > 0:
        start_cluster = np.column_stack(
            [
                cam_x_walk[0] + rng.normal(0.0, 0.03, clustered_start_cams),
                cam_y_walk[0] + rng.normal(0.0, 0.03, clustered_start_cams),
                np.full(clustered_start_cams, 1.55),
            ]
        )
        cams_world_local = np.vstack([start_cluster, cams_walk])
    else:
        cams_world_local = cams_walk

    yaw, pitch, roll = map(math.radians, (yaw_deg, pitch_deg, roll_deg))
    Rz = np.array([[math.cos(yaw), -math.sin(yaw), 0], [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1]])
    Ry = np.array([[math.cos(pitch), 0, math.sin(pitch)], [0, 1, 0], [-math.sin(pitch), 0, math.cos(pitch)]])
    Rx = np.array([[1, 0, 0], [0, math.cos(roll), -math.sin(roll)], [0, math.sin(roll), math.cos(roll)]])
    R_raw_to_world = Rz @ Ry @ Rx
    raw_offset = np.array([1.2, -0.8, 0.5])

    scan_raw = (true_world_local @ R_raw_to_world) / true_world_per_raw + raw_offset
    cams_raw = (cams_world_local @ R_raw_to_world) / true_world_per_raw + raw_offset
    up_prior_raw = R_raw_to_world.T @ np.array([0.0, 0.0, 1.0])

    sample_idx = np.linspace(0, len(cams_walk) - 1, 10, dtype=int)
    path_3346 = cams_walk[sample_idx, :2] + np.array([cx, cy]) + rng.normal(0.0, 0.5, size=(len(sample_idx), 2))
    path_wgs84 = [list(lks94_to_wgs84(float(e), float(n))) for e, n in path_3346]
    return {
        "cx": cx,
        "cy": cy,
        "cz": cz,
        "lidar_g": lidar_g,
        "lidar_f": lidar_f,
        "true_world_local": true_world_local,
        "scan_raw": scan_raw,
        "cams_raw": cams_raw,
        "up_prior_raw": up_prior_raw,
        "path_wgs84": path_wgs84,
        "true_world_per_raw": true_world_per_raw,
    }


def test_vilnius_enu_origin_matches_lod2_meta() -> None:
    meta_path = ROOT / "data" / "derived" / "vilnius_lod2_2025.meta.json"
    meta = strict_json_loads(meta_path.read_text(encoding="utf-8"))
    assert meta["origin_wgs84"] == pytest.approx(list(VILNIUS_ENU_ORIGIN_WGS84), abs=1e-6)


def test_path_wgs84_sim3_handles_nonuniform_camera_clustering() -> None:
    """Opus A1: 25% stationary frame cluster at start must not bias translation or gps_displacement_m."""
    rng = np.random.default_rng(4201)
    gates = strict_json_loads((ROOT / "config" / "pilot_tile.json").read_text(encoding="utf-8"))["review_gates"]
    syn = _make_synthetic_corridor(rng, clustered_start_cams=20)

    res = align_scan_to_lidar(
        syn["scan_raw"],
        syn["lidar_g"],
        syn["lidar_f"],
        (syn["cx"] + 150.0, syn["cy"] - 120.0),
        camera_centers=syn["cams_raw"],
        camera_up_prior=syn["up_prior_raw"],
        path_wgs84=syn["path_wgs84"],
    )
    assert res["alignment_mode"] == "trajectory_path_wgs84_sim3"
    assert res["gps_displacement_m"] < 1.5
    T_rec = np.asarray(res["matrix_3346_row_major"], dtype=np.float64).reshape(4, 4)
    recovered_world = (syn["scan_raw"] @ T_rec[:3, :3].T) + T_rec[:3, 3]
    true_world = syn["true_world_local"] + np.array([syn["cx"], syn["cy"], syn["cz"]])
    true_err_m = float(np.sqrt(np.mean(np.sum((recovered_world - true_world) ** 2, axis=1))))
    assert true_err_m < 0.25
    passed, reasons = evaluate_alignment_gates(res, gates)
    assert passed, f"Expected clustered-camera trajectory Sim(3) to pass gates, got {reasons}"


def test_path_wgs84_sim3_fails_closed_without_up_prior_or_ground_plane() -> None:
    """Opus A2: Without camera_up_prior, a RANSAC failure must raise ValueError instead of identity leveling."""
    rng = np.random.default_rng(4202)
    syn = _make_synthetic_corridor(rng, n_ground_scan=0)
    with pytest.raises(ValueError, match="requires either camera_up_prior"):
        align_scan_to_lidar(
            syn["scan_raw"],
            syn["lidar_g"],
            syn["lidar_f"],
            (syn["cx"], syn["cy"]),
            camera_centers=syn["cams_raw"],
            camera_up_prior=None,
            path_wgs84=syn["path_wgs84"],
        )


def test_path_wgs84_sim3_sparse_ground_uses_camera_up_prior_fallback() -> None:
    """Opus A3: Sparse road points cause RANSAC failure -> camera_up_prior fallback recovers corridor & passes gates."""
    rng = np.random.default_rng(4203)
    gates = strict_json_loads((ROOT / "config" / "pilot_tile.json").read_text(encoding="utf-8"))["review_gates"]
    # 35 road points among ~2,200 facade points causes RANSAC ground fit to fail while leaving enough road points
    # for ICP after camera_up_prior + trajectory-scale leveling.
    syn = _make_synthetic_corridor(rng, n_ground_scan=35, pitch_deg=3.0, roll_deg=-2.0)

    res = align_scan_to_lidar(
        syn["scan_raw"],
        syn["lidar_g"],
        syn["lidar_f"],
        (syn["cx"], syn["cy"]),
        camera_centers=syn["cams_raw"],
        camera_up_prior=syn["up_prior_raw"],
        path_wgs84=syn["path_wgs84"],
    )
    assert res["trajectory_init"]["ground_fallback_used"] is True
    assert any("leveled using camera_up_prior" in w for w in res["warnings"])
    T_rec = np.asarray(res["matrix_3346_row_major"], dtype=np.float64).reshape(4, 4)
    recovered_world = (syn["scan_raw"] @ T_rec[:3, :3].T) + T_rec[:3, 3]
    true_world = syn["true_world_local"] + np.array([syn["cx"], syn["cy"], syn["cz"]])
    true_err_m = float(np.sqrt(np.mean(np.sum((recovered_world - true_world) ** 2, axis=1))))
    assert true_err_m < 0.30
    passed, reasons = evaluate_alignment_gates(res, gates)
    assert passed, f"Expected camera_up_prior fallback to pass production gates, got {reasons}"


def test_load_path_wgs84_from_json_shapes_and_fail_closed(tmp_path: Path) -> None:
    """Opus A3: All 3 accepted JSON shapes succeed; missing scan_id / null path / invalid object fail closed."""
    pts = [[25.279, 54.686], [25.280, 54.687]]

    p_list = tmp_path / "list.json"
    p_list.write_text(json.dumps(pts), encoding="utf-8")
    assert load_path_wgs84_from_json(p_list, "any_scan") == pts

    p_obj = tmp_path / "obj.json"
    p_obj.write_text(json.dumps({"path_wgs84": pts}), encoding="utf-8")
    assert load_path_wgs84_from_json(p_obj, "any_scan") == pts

    p_cat = tmp_path / "catalog.json"
    p_cat.write_text(
        json.dumps(
            {
                "scans": [
                    {"scan_id": "scan_with_path", "path_wgs84": pts},
                    {"scan_id": "scan_without_path"},
                ]
            }
        ),
        encoding="utf-8",
    )
    assert load_path_wgs84_from_json(p_cat, "scan_with_path") == pts

    with pytest.raises(ValueError, match="has no entry for scan_id"):
        load_path_wgs84_from_json(p_cat, "missing_scan")
    with pytest.raises(ValueError, match="has no path_wgs84"):
        load_path_wgs84_from_json(p_cat, "scan_without_path")

    p_bad = tmp_path / "empty.json"
    p_bad.write_text(json.dumps({"unrelated": 123}), encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported or empty"):
        load_path_wgs84_from_json(p_bad, "any_scan")


def test_review_scan_main_path_wgs84_e2e(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Opus A3: End-to-end review_scan.main() with --path-wgs84-json catalog, synthetic .las, and SPZ v3."""
    laspy = pytest.importorskip("laspy")
    rng = np.random.default_rng(4204)
    syn = _make_synthetic_corridor(rng, clustered_start_cams=15)
    scan_id = "vilnius_cli_e2e_test"

    # 1. Write synthetic .las file (ASPRS class 2 ground + class 6 building facades)
    lidar_dir = tmp_path / "lidar"
    lidar_dir.mkdir()
    hdr = laspy.LasHeader(point_format=6, version="1.4")
    hdr.offsets = np.array([syn["cx"] - 100.0, syn["cy"] - 100.0, 0.0])
    hdr.scales = np.array([0.001, 0.001, 0.001])
    las = laspy.LasData(hdr)
    all_pts = np.vstack([syn["lidar_g"], syn["lidar_f"]])
    las.x = all_pts[:, 0]
    las.y = all_pts[:, 1]
    las.z = all_pts[:, 2]
    las.classification = np.concatenate(
        [np.full(len(syn["lidar_g"]), 2, dtype=np.uint8), np.full(len(syn["lidar_f"]), 6, dtype=np.uint8)]
    )
    las.write(lidar_dir / "synthetic_corridor.las")

    # 2. Write synthetic buildings.parquet & building_walls.parquet intersecting the corridor
    pdir = tmp_path / "parquet"
    pdir.mkdir()
    cx, cy = syn["cx"], syn["cy"]
    b_east = Polygon([(cx + 6.0, cy - 35.0), (cx + 16.0, cy - 35.0), (cx + 16.0, cy + 35.0), (cx + 6.0, cy + 35.0)])
    write_geoparquet(
        [{"building_id": "grpk:e2e-east", "est_height_m": 12.0, "geometry": b_east}],
        pdir / "buildings.parquet",
        "EPSG:3346",
    )
    write_geoparquet(
        [
            {
                "wall_id": "wall:e2e-east-0",
                "building_id": "grpk:e2e-east",
                "est_height_m": 12.0,
                "geometry": LineString([(cx + 6.0, cy - 35.0), (cx + 6.0, cy + 35.0)]),
            }
        ],
        pdir / "building_walls.parquet",
        "EPSG:3346",
    )

    # 3. Build synthetic extracted contributor bundle (SPZ v3 matching align_pts + sparse_cams + draft)
    bundle_dir = tmp_path / "bundle"
    bundle_dir.mkdir()
    n_pts = len(syn["scan_raw"])
    spz_bytes = encode_spz_v3_bytes(
        syn["scan_raw"].astype(np.float32),
        np.full((n_pts, 3), -2.2, dtype=np.float32),
        np.tile(np.array([[0.0, 0.0, 0.0, 1.0]], dtype=np.float32), (n_pts, 1)),
        np.full(n_pts, 0.9, dtype=np.float32),
        np.full((n_pts, 3), 0.55, dtype=np.float32),
    )
    (bundle_dir / f"{scan_id}.spz").write_bytes(spz_bytes)
    np.save(bundle_dir / "align_pts.npy", syn["scan_raw"].astype(np.float32))
    np.save(bundle_dir / "camera_centers.npy", syn["cams_raw"].astype(np.float32))
    down_xyz = (-syn["up_prior_raw"]).tolist()
    (bundle_dir / "sparse_cams.json").write_text(
        json.dumps([{"name": f"{i:04d}.jpg", "down_xyz": down_xyz} for i in range(len(syn["cams_raw"]))]),
        encoding="utf-8",
    )
    draft = {
        "schema_version": "1.1.0",
        "scan_id": scan_id,
        "tile_id": "vilnius_pilot_v1",
        "base_release": "v2026.1",
        "asset_url": f"https://cdn.open-vilnius-3d.example/{scan_id}.spz",
        "asset_sha256": hashlib.sha256(spz_bytes).hexdigest(),
        "asset_format": "spz",
        "asset_size_bytes": len(spz_bytes),
        "license": "CC-BY-4.0",
        "captured_at": "2026-12-30",
        "contributor": {"github_handle": "test-user", "device": "Pixel"},
        "capture_method": "colab_pycolmap_gsplat",
        "source_frame": "colmap_unnormalized_local",
        "axis_convention": "colmap_arbitrary_unaligned",
        # Deliberately off-corridor legacy GPS prior; path_wgs84 catalog must override cleanly
        "gps_prior_wgs84": list(lks94_to_wgs84(cx + 120.0, cy + 120.0)),
    }
    (bundle_dir / "submission_draft.json").write_text(json.dumps(draft, indent=2), encoding="utf-8")

    # 4. Write catalog-shaped --path-wgs84-json and invoke review_scan.main()
    cat_path = tmp_path / "paths.json"
    cat_path.write_text(
        json.dumps({"schema_version": "1.0.0", "scans": [{"scan_id": scan_id, "path_wgs84": syn["path_wgs84"]}]}),
        encoding="utf-8",
    )
    review_root = tmp_path / "review_out"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "review_scan.py",
            "--bundle",
            str(bundle_dir),
            "--trust-local-dir",
            "--lidar-dir",
            str(lidar_dir),
            "--parquet-dir",
            str(pdir),
            "--review-root",
            str(review_root),
            "--path-wgs84-json",
            str(cat_path),
        ],
    )
    rc = review_scan_main()
    assert rc == 2  # HOLD (diagnostic-only)

    diag = strict_json_loads((review_root / scan_id / "diagnostic_report.json").read_text(encoding="utf-8"))
    assert diag["geometry_gates_passed"] is True, f"Unexpected gate failures: {diag['geometry_gate_failures']}"
    assert diag["ecef_centroid_delta_m"] < 5.0
    assert diag["alignment"]["alignment_mode"] == "trajectory_path_wgs84_sim3"
    assert len(diag["alignment"]["world_transform_enu_4x4"]) == 16
    assert diag["alignment"]["scale_to_meters"] == pytest.approx(syn["true_world_per_raw"], rel=0.03)
    assert diag["alignment"]["ground_elevation_las07_m"] == pytest.approx(syn["cz"], abs=0.2)
    assert "grpk:e2e-east" in diag["linked_building_ids"]
    assert "wall:e2e-east-0" in diag["replaced_wall_ids"]
