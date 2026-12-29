"""Unit, security, geodetic, Sim(3) alignment, and optional live-GeoParquet tests (passes on clean clone)."""
from __future__ import annotations

import json
import math
import zipfile
from pathlib import Path

import duckdb
import numpy as np
import pyarrow.parquet as pq
import pytest
from shapely.geometry import LineString, Polygon

from pipeline.geo import (
    deterministic_wall_id,
    extract_exterior_walls,
    lks94_las07_to_wgs84_ellipsoidal,
    lks94_to_ecef,
    wgs84_to_lks94,
    write_geoparquet,
)
from pipeline.review_scan import (
    align_scan_to_lidar,
    check_ecef_vs_gps_plausibility,
    evaluate_alignment_gates,
    find_linked_buildings_and_walls,
    load_strict_points_npy,
    parse_strict_vlm_verdict,
    resolve_confined_output_dir,
    run_synthetic_self_test,
    safe_extract_bundle,
    validate_submission_draft,
    verify_remote_asset_sha256,
)
from pipeline.validate_schemas import strict_json_loads, validate_json_file, validate_jsonl_file

ROOT = Path(__file__).resolve().parent.parent
GATES = strict_json_loads((ROOT / "config" / "pilot_tile.json").read_text(encoding="utf-8"))["review_gates"]


def test_all_example_schemas_pass_and_wall_parent_consistent() -> None:
    assert validate_json_file(ROOT / "examples" / "sample_scan.json", "scan.schema.json") == []
    assert validate_jsonl_file(ROOT / "examples" / "sample_facade.jsonl", "facade.schema.json") == []
    assert validate_json_file(ROOT / "examples" / "sample_proposal.json", "proposal.schema.json") == []
    assert validate_json_file(ROOT / "examples" / "sample_manifest.json", "manifest.schema.json") == []

    sample = strict_json_loads((ROOT / "examples" / "sample_scan.json").read_text(encoding="utf-8"))
    linked = set(sample["linked_building_ids"])
    for wid in sample["replaced_wall_ids"]:
        parent_bid = wid.rsplit(":e", 1)[0]
        assert parent_bid in linked, f"replaced wall {wid} parent {parent_bid} missing from linked_building_ids"


def test_submission_draft_blocks_smuggled_signoff_traversal_and_ssrf(tmp_path: Path) -> None:
    base_draft = {
        "schema_version": "1.1.0",
        "scan_id": "vilnius_valid_01",
        "tile_id": "vilnius_582_6062",
        "base_release": "v2026.1",
        "asset_url": "https://cdn.open-vilnius-3d.example/scans/vilnius_valid_01.spz",
        "asset_sha256": "0" * 64,
        "asset_format": "spz",
        "asset_size_bytes": 4096,
        "license": "CC-BY-4.0",
        "captured_at": "2026-07-19",
        "contributor": {"github_handle": "contributor-1"},
        "capture_method": "colab_pycolmap_gsplat",
        "source_frame": "colmap_unnormalized_local",
        "axis_convention": "colmap_arbitrary_unaligned",
        "gps_prior_wgs84": [25.2772, 54.6945],
    }
    validate_submission_draft(base_draft)

    # Smuggling human_privacy_signoff in draft must fail
    smuggled = {**base_draft, "human_privacy_signoff": {"reviewer_handle": "fake", "signed_at": "2026-12-29T00:00:00Z"}}
    with pytest.raises(ValueError, match="Invalid submission_draft"):
        validate_submission_draft(smuggled)

    # Path traversal scan_id must fail BOTH schema validation and confinement check
    bad_id = {**base_draft, "scan_id": "../../escape"}
    with pytest.raises(ValueError):
        validate_submission_draft(bad_id)
    with pytest.raises(ValueError, match="escapes review root"):
        resolve_confined_output_dir(tmp_path, "../../escape")

    # Non-HTTPS and non-allowlisted SSRF URLs must be rejected before any network I/O
    with pytest.raises(ValueError, match="Disallowed"):
        verify_remote_asset_sha256("file:///etc/passwd", "0" * 64)
    with pytest.raises(ValueError, match="not in allowed"):
        verify_remote_asset_sha256("https://169.254.169.254/latest/meta-data/", "0" * 64)


def test_schema_enforces_formats_strict_json_and_privacy_gates(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        strict_json_loads('{"x": NaN}')

    bad_scan = json.loads((ROOT / "examples" / "sample_scan.json").read_text(encoding="utf-8"))
    bad_scan["captured_at"] = "not-a-date"
    p = tmp_path / "bad_scan.json"
    p.write_text(json.dumps(bad_scan), encoding="utf-8")
    assert validate_json_file(p, "scan.schema.json") != []

    bad_gdpr = json.loads((ROOT / "examples" / "sample_scan.json").read_text(encoding="utf-8"))
    bad_gdpr["qa_audit"]["gdpr_clear"] = False
    p.write_text(json.dumps(bad_gdpr), encoding="utf-8")
    assert validate_json_file(p, "scan.schema.json") != []

    bad_prop = json.loads((ROOT / "examples" / "sample_proposal.json").read_text(encoding="utf-8"))
    bad_prop["overlays"] = ["../secret.geojson"]
    p2 = tmp_path / "bad_prop.json"
    p2.write_text(json.dumps(bad_prop), encoding="utf-8")
    assert validate_json_file(p2, "proposal.schema.json") != []


def test_strict_vlm_parser_zip_slip_and_strict_npy(tmp_path: Path) -> None:
    res = parse_strict_vlm_verdict(
        {"gdpr_clear": "false", "geometry_ok": "true", "location_match": True, "weather": "sunny"},
        auditor="test",
    )
    assert res["gdpr_clear"] is False and res["geometry_ok"] is False and res["location_match"] is True

    zpath = tmp_path / "evil.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr("../escape.txt", "boom")
    with pytest.raises(ValueError, match="Zip-slip"):
        safe_extract_bundle(zpath, tmp_path / "out")

    bad_npy = tmp_path / "nan.npy"
    np.save(bad_npy, np.array([[0.0, 0.0, np.nan]] * 40))
    with pytest.raises(ValueError, match="NaN"):
        load_strict_points_npy(bad_npy)


def test_colab_notebook_validity_and_cleanup_contract() -> None:
    nb = json.loads((ROOT / "colab" / "phone_to_spz_contributor.ipynb").read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    joined = "\n".join("".join(c["source"]) for c in nb["cells"])
    assert "res.masks.xy" in joined
    assert "reader_opts.mask_path" in joined
    assert "packed=False" in joined
    assert "torch.abs(pred - gt) * msk" in joined
    assert "ply_to_spz" in joined
    assert "camera_centers.npy" in joined
    assert "colmap_arbitrary_unaligned" in joined
    assert "finally:" in joined
    assert "COLAB_DEFAULT_UPLOAD.unlink" in joined
    assert "preview" not in joined.split("ZipFile(BUNDLE_ZIP")[1].split("finally:")[0].lower()


def test_wall_id_boundary_vertex_edit_and_courtyards() -> None:
    w1 = deterministic_wall_id("grpk:TEST-1", 582305.02, 6062936.04, 582320.01, 6062940.03)
    w2 = deterministic_wall_id("grpk:TEST-1", 582320.03, 6062939.98, 582304.99, 6062936.01)
    assert w1 == w2
    # Quantization bin crossing & vertex edit both change release-scoped edge hash
    assert deterministic_wall_id("grpk:T", 582305.049, 6062936.0, 582320.0, 6062940.0) != deterministic_wall_id(
        "grpk:T", 582305.051, 6062936.0, 582320.0, 6062940.0
    )
    assert deterministic_wall_id("grpk:T", 582305.0, 6062936.0, 582320.0, 6062940.0) != deterministic_wall_id(
        "grpk:T", 582305.0, 6062936.0, 582320.5, 6062940.0
    )

    courtyard_poly = Polygon(
        [(582000, 6062000), (582040, 6062000), (582040, 6062040), (582000, 6062040)],
        [[(582010, 6062010), (582010, 6062030), (582030, 6062030), (582030, 6062010)]],
    )
    walls = extract_exterior_walls("grpk:COURTYARD", courtyard_poly)
    assert sum(1 for w in walls if not w["is_courtyard"]) == 4
    assert sum(1 for w in walls if w["is_courtyard"]) == 4


def test_vilnius_geoid_ecef_position_and_orientation_physics() -> None:
    lon, lat, h_ellip, datum = lks94_las07_to_wgs84_ellipsoidal(582305.0, 6062936.0, 118.0)
    assert abs(lon - 25.2768) < 0.001 and abs(lat - 54.6961) < 0.001
    assert 24.0 <= (h_ellip - 118.0) <= 26.5
    assert "LAS07" in datum

    # Verify sample_scan.json ECEF BOTH sits at Municipality AND maps local +Z to Vilnius outward vertical!
    sample = strict_json_loads((ROOT / "examples" / "sample_scan.json").read_text(encoding="utf-8"))
    M = np.array(sample["alignment"]["matrix_4x4_row_major"], dtype=np.float64).reshape(4, 4)
    delta = check_ecef_vs_gps_plausibility(sample["alignment"]["matrix_4x4_row_major"], sample["gps_prior_wgs84"], 118.4)
    assert delta < 15.0

    # Local +Z column in ENU->ECEF rotation must align with unit outward normal at (lon, lat)
    z_col = M[:3, 2]
    lam, phi = math.radians(sample["gps_prior_wgs84"][0]), math.radians(sample["gps_prior_wgs84"][1])
    expected_up = np.array([math.cos(phi) * math.cos(lam), math.cos(phi) * math.sin(lam), math.sin(phi)])
    assert float(np.dot(z_col, expected_up)) > 0.9999
    assert abs(float(np.linalg.det(M[:3, :3])) - 1.0) < 1e-4


def test_production_alignment_gate_positive_and_negative_cases() -> None:
    # 1. Positive non-metric tilted recovery + flat-ground rejection
    assert run_synthetic_self_test() == 0

    rng = np.random.default_rng(99)
    cx, cy, cz = 582305.0, 6062936.0, 118.0
    lidar_g = np.column_stack([rng.uniform(-25, 25, 10000), rng.uniform(-25, 25, 10000), np.zeros(10000)]) + [cx, cy, cz]

    # 2. Wrong-street rejection via shared production gate predicate
    lidar_f_single = np.column_stack([rng.uniform(-20, 20, 3000), np.full(3000, 22.0), rng.uniform(1, 12, 3000)]) + [cx, cy, cz]
    sg = np.column_stack([rng.uniform(-4, 4, 400), rng.uniform(-12, 12, 400), np.zeros(400)])
    sf_alley = np.vstack([
        np.column_stack([np.full(500, -4.0), rng.uniform(-12, 12, 500), rng.uniform(1, 12, 500)]),
        np.column_stack([np.full(500, 4.0), rng.uniform(-12, 12, 500), rng.uniform(1, 12, 500)]),
    ])
    cams = np.column_stack([np.zeros(20), np.linspace(-8, 8, 20), np.full(20, 1.55)])
    res_wrong = align_scan_to_lidar(np.vstack([sg, sf_alley]), lidar_g, lidar_f_single, (cx, cy), camera_centers=cams)
    ok_wrong, reasons_wrong = evaluate_alignment_gates(res_wrong, GATES)
    assert not ok_wrong, f"Wrong-street scan unexpectedly passed production gate: {res_wrong}"
    assert reasons_wrong

    # 3. Deliberately wrong-scale (camera height lied by 4x) MUST be rejected by production gate
    cams_bad_scale = np.column_stack([np.zeros(20), np.linspace(-8, 8, 20), np.full(20, 6.2)])
    res_scale = align_scan_to_lidar(np.vstack([sg, sf_alley]), lidar_g, lidar_f_single, (cx, cy), camera_centers=cams_bad_scale)
    ok_scale, _ = evaluate_alignment_gates(res_scale, GATES)
    assert not ok_scale

    # 4. Symmetric/ambiguous corridor (identical 180° rotated pose) MUST fail ambiguity gate
    lidar_f_sym = np.vstack([
        np.column_stack([np.full(2500, -6.0), rng.uniform(-18, 18, 2500), rng.uniform(1, 12, 2500)]),
        np.column_stack([np.full(2500, 6.0), rng.uniform(-18, 18, 2500), rng.uniform(1, 12, 2500)]),
    ]) + [cx, cy, cz]
    scan_sym = np.vstack([
        np.column_stack([rng.uniform(-5.5, 5.5, 600), rng.uniform(-10, 10, 600), np.zeros(600)]),
        np.column_stack([np.full(500, -6.0), rng.uniform(-10, 10, 500), rng.uniform(1, 10, 500)]),
        np.column_stack([np.full(500, 6.0), rng.uniform(-10, 10, 500), rng.uniform(1, 10, 500)]),
    ])
    res_sym = align_scan_to_lidar(scan_sym, lidar_g, lidar_f_sym, (cx, cy), camera_centers=cams)
    ok_sym, sym_reasons = evaluate_alignment_gates(res_sym, GATES)
    assert not ok_sym and any("ambiguous" in r for r in sym_reasons)


def test_convex_hull_linkage_avoids_diagonal_bbox_false_positives(tmp_path: Path) -> None:
    b_path = tmp_path / "buildings.parquet"
    w_path = tmp_path / "walls.parquet"
    # Diagonal walk from (0,0) to (40,40): building A touches the diagonal, building B sits at (0,38) inside bbox but OFF hull
    b_a = Polygon([(582018, 6062018), (582026, 6062018), (582026, 6062026), (582018, 6062026)])
    b_b = Polygon([(582000, 6062035), (582006, 6062035), (582006, 6062040), (582000, 6062040)])
    write_geoparquet(
        [
            {"building_id": "grpk:ON-DIAG", "geometry": b_a},
            {"building_id": "grpk:OFF-DIAG", "geometry": b_b},
        ],
        b_path,
        "EPSG:3346",
    )
    write_geoparquet(
        [
            {"wall_id": "grpk:ON-DIAG:e11111111", "building_id": "grpk:ON-DIAG", "geometry": LineString([(582018, 6062018), (582026, 6062018)])},
            {"wall_id": "grpk:OFF-DIAG:e22222222", "building_id": "grpk:OFF-DIAG", "geometry": LineString([(582000, 6062035), (582006, 6062035)])},
        ],
        w_path,
        "EPSG:3346",
    )
    diag_hull = [
        [582000.0, 6062000.0],
        [582040.0, 6062036.0],
        [582036.0, 6062040.0],
        [581998.0, 6062004.0],
        [582000.0, 6062000.0],
    ]
    b_ids, w_ids = find_linked_buildings_and_walls(b_path, w_path, diag_hull, pad_m=1.0)
    assert b_ids == ["grpk:ON-DIAG"]
    assert w_ids == ["grpk:ON-DIAG:e11111111"]


def test_optional_live_geoparquet_if_present() -> None:
    pdir = ROOT / "data" / "parquet"
    if not (pdir / "manifest.json").exists():
        pytest.skip("Live data/parquet not fetched on this clean clone.")
    assert validate_json_file(pdir / "manifest.json", "manifest.schema.json") == []
    for name, expected_crs_code in [
        ("buildings.parquet", "3346"),
        ("building_walls.parquet", "3346"),
        ("transit_stops.parquet", "4326"),
        ("panoramax_images.parquet", "4326"),
    ]:
        pf = pq.read_metadata(pdir / name)
        geo = json.loads(pf.metadata[b"geo"].decode("utf-8"))
        assert geo["version"] == "1.1.0"
        assert str(geo["columns"]["geometry"]["crs"]["id"]["code"]) == expected_crs_code

    con = duckdb.connect()
    orphans = con.execute(
        f"""
        SELECT count(*)
        FROM read_parquet('{pdir / 'building_walls.parquet'}') w
        LEFT JOIN read_parquet('{pdir / 'buildings.parquet'}') b
          ON w.building_id = b.building_id
        WHERE b.building_id IS NULL
        """
    ).fetchone()[0]
    assert orphans == 0


def test_spz_v3_roundtrip_consistency_and_headless_preview_renderer(tmp_path: Path) -> None:
    from pipeline.spz_preview import (
        encode_spz_v3_bytes,
        export_spz_as_ply_bytes,
        load_spz_bytes,
        render_spz_previews,
        verify_spz_against_align_pts,
    )

    rng = np.random.default_rng(42)
    n = 600
    # Synthetic colored building facade + road in COLMAP (-Y up, +Z forward)
    wall_pts = np.column_stack([rng.uniform(-4, 4, 350), rng.uniform(-3.5, 0.0, 350), np.full(350, 8.0)])
    road_pts = np.column_stack([rng.uniform(-4, 4, 250), np.zeros(250), rng.uniform(3.0, 8.0, 250)])
    pos = np.vstack([wall_pts, road_pts]).astype(np.float32)
    scales_log = np.full((n, 3), -1.8, dtype=np.float32)
    quats = np.tile(np.array([[0.0, 0.0, 0.0, 1.0]], dtype=np.float32), (n, 1))
    alphas = np.full(n, 0.85, dtype=np.float32)
    rgb = np.vstack([np.tile([0.85, 0.25, 0.2], (350, 1)), np.tile([0.75, 0.75, 0.78], (250, 1))]).astype(np.float32)

    spz_bytes = encode_spz_v3_bytes(pos, scales_log, quats, alphas, rgb)
    cloud = load_spz_bytes(spz_bytes)
    assert cloud.version == 3 and cloud.num_points == n
    assert float(np.max(np.abs(cloud.positions - pos))) < 2e-3
    assert float(np.mean(np.abs(cloud.rgb - rgb))) < 0.03

    ply_bytes = export_spz_as_ply_bytes(cloud)
    assert ply_bytes.startswith(b"ply\nformat binary_little_endian 1.0\n")

    # Matching align_pts passes; spoofed shifted align_pts fails closed
    ok_check = verify_spz_against_align_pts(cloud, pos[:150])
    assert ok_check["consistent"] is True
    bad_check = verify_spz_against_align_pts(cloud, pos[:150] + np.array([25.0, 0.0, 0.0]))
    assert bad_check["consistent"] is False

    spz_path = tmp_path / "synthetic_test.spz"
    spz_path.write_bytes(spz_bytes)
    cams = np.column_stack([np.linspace(-2.5, 2.5, 10), np.full(10, -1.2), np.full(10, 0.5)]).astype(np.float32)
    audit = render_spz_previews(spz_path, tmp_path / "previews", camera_centers=cams, align_pts=pos, width=256, height=144)
    assert len(audit["previews"]) == 4
    sheet = tmp_path / "previews" / "maintainer_preview_sheet.png"
    assert sheet.exists() and sheet.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert all(p["rgb_std"] > 5.0 for p in audit["previews"])


def test_review_scan_preview_only_and_hash_tamper_rejection(tmp_path: Path) -> None:
    import hashlib
    import subprocess
    import sys
    from pipeline.spz_preview import encode_spz_v3_bytes

    rng = np.random.default_rng(7)
    n = 320
    pos = np.column_stack([rng.uniform(-3, 3, n), rng.uniform(-2, 0.5, n), rng.uniform(4, 9, n)]).astype(np.float32)
    spz_bytes = encode_spz_v3_bytes(
        pos,
        np.full((n, 3), -1.7, dtype=np.float32),
        np.tile(np.array([[0.0, 0.0, 0.0, 1.0]], dtype=np.float32), (n, 1)),
        np.full(n, 0.9, dtype=np.float32),
        np.tile(np.array([[0.2, 0.6, 0.85]], dtype=np.float32), (n, 1)),
    )
    cams = np.column_stack([np.linspace(-2, 2, 8), np.full(8, -1.0), np.zeros(8)]).astype(np.float32)
    np.save(tmp_path / "align_pts.npy", pos)
    np.save(tmp_path / "camera_centers.npy", cams)

    draft = {
        "schema_version": "1.1.0",
        "scan_id": "vilnius_unit_preview_01",
        "tile_id": "vilnius_582_6062",
        "base_release": "v2026.1",
        "asset_url": "https://cdn.open-vilnius-3d.example/scans/vilnius_unit_preview_01.spz",
        "asset_sha256": hashlib.sha256(spz_bytes).hexdigest(),
        "asset_format": "spz",
        "asset_size_bytes": len(spz_bytes),
        "license": "CC-BY-4.0",
        "captured_at": "2025-01-15",
        "weather": "overcast",
        "contributor": {"github_handle": "unit-tester"},
        "capture_method": "colab_pycolmap_gsplat",
        "source_frame": "colmap_unnormalized_local",
        "axis_convention": "colmap_arbitrary_unaligned",
        "gps_prior_wgs84": [25.2718, 54.6913],
    }

    bundle_ok = tmp_path / "ok_bundle.zip"
    with zipfile.ZipFile(bundle_ok, "w") as zf:
        zf.writestr("vilnius_unit_preview_01.spz", spz_bytes)
        zf.write(tmp_path / "align_pts.npy", "align_pts.npy")
        zf.write(tmp_path / "camera_centers.npy", "camera_centers.npy")
        zf.writestr("submission_draft.json", json.dumps(draft))

    review_root = tmp_path / "review_out"
    p = subprocess.run(
        [sys.executable, "-m", "pipeline.review_scan", "--bundle", str(bundle_ok), "--review-root", str(review_root), "--render-previews-only"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    assert p.returncode == 2, f"Expected HOLD exit code 2, got {p.returncode}: {p.stderr}"
    diag = json.loads((review_root / "vilnius_unit_preview_01" / "diagnostic_report.json").read_text(encoding="utf-8"))
    assert diag["verdict"] == "HOLD"
    assert diag["spz_audit"]["alignment_consistency"]["consistent"] is True
    assert (review_root / "vilnius_unit_preview_01" / "previews" / "maintainer_preview_sheet.png").is_file()

    # Tampered SHA-256 must fail closed
    draft_bad = dict(draft, asset_sha256="0" * 64)
    bundle_bad = tmp_path / "bad_bundle.zip"
    with zipfile.ZipFile(bundle_bad, "w") as zf:
        zf.writestr("vilnius_unit_preview_01.spz", spz_bytes)
        zf.write(tmp_path / "align_pts.npy", "align_pts.npy")
        zf.write(tmp_path / "camera_centers.npy", "camera_centers.npy")
        zf.writestr("submission_draft.json", json.dumps(draft_bad))
    p_bad = subprocess.run(
        [sys.executable, "-m", "pipeline.review_scan", "--bundle", str(bundle_bad), "--review-root", str(review_root), "--render-previews-only"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    assert p_bad.returncode != 0 and p_bad.returncode != 2


def test_serve_viewer_spz_path_sanitization() -> None:
    from pipeline.serve_viewer import resolve_local_scan_paths

    for bad in ("../etc/passwd", "scan/../../secret", "BAD_UPPER", "a", "foo;rm -rf"):
        assert resolve_local_scan_paths(bad) is None


def test_github_pages_static_safety_and_workflows() -> None:
    ci_yml = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    pages_yml = (ROOT / ".github" / "workflows" / "pages.yml").read_text(encoding="utf-8")
    assert "pytest -v" in ci_yml
    assert "upload-pages-artifact" in pages_yml and "deploy-pages" in pages_yml
    assert "--out viewer/data" in pages_yml

    idx_html = (ROOT / "viewer" / "index.html").read_text(encoding="utf-8")
    spz_html = (ROOT / "viewer" / "spz.html").read_text(encoding="utf-8")
    assert "IS_LOCAL_SERVER" in idx_html
    assert "IS_LOCAL_SERVER" in spz_html
    assert 'href="/"' not in spz_html
    assert 'href="./"' in spz_html
    # Optional live-streamed OGC I3S layers must stay off by default with ID Vilnius attribution
    for cid in ("lyr-i3s-pastatai", "lyr-i3s-bp2021", "lyr-i3s-projektiniai"):
        assert f'id="{cid}" />' in idx_html and f'id="{cid}" checked' not in idx_html
    assert "3d.vilnius.lt" in idx_html and "I3SLoader" in idx_html
