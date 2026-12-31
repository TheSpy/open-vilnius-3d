"""Unit tests for static GitHub Pages bundle packing, GDPR 3D-box redaction, download verification, and staging."""
from __future__ import annotations

import hashlib
import io
import json
import re
import subprocess
import sys
import urllib.error
from pathlib import Path

import laspy
import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lab import pages_site, spz_io


def _make_sample_cloud() -> spz_io.SpzCloud:
    positions = np.array(
        [
            [-7.9, 0.78, 16.4],   # inside plate redaction box
            [-8.1, 0.72, 16.2],   # inside plate redaction box
            [0.0, 1.5, -10.0],    # outside box
            [5.0, 4.0, 2.0],      # outside box
        ],
        dtype=np.float32,
    )
    rgb = np.array(
        [
            [0.10, 0.20, 0.90],
            [0.95, 0.05, 0.05],
            [0.30, 0.60, 0.40],
            [0.80, 0.70, 0.20],
        ],
        dtype=np.float32,
    )
    sh0 = ((rgb - 0.5) / float(spz_io.SH_C0)).astype(np.float32)
    sh_rest = np.ones((4, 15, 3), dtype=np.float32) * 0.25
    scales_log = np.full((4, 3), -4.0, dtype=np.float32)
    rots = np.zeros((4, 4), dtype=np.float32)
    rots[:, 3] = 1.0
    alphas = np.array([0.9, 0.95, 0.8, 0.85], dtype=np.float32)
    return spz_io.SpzCloud(
        version=3,
        num_points=4,
        sh_degree=3,
        fractional_bits=12,
        antialiased=True,
        positions=positions,
        scales_log=scales_log,
        rotations_xyzw=rots,
        alphas=alphas,
        sh0=sh0,
        rgb=rgb,
        sh_rest=sh_rest,
    )


def test_redact_spz_boxes_deletes_inside_and_preserves_outside(tmp_path: Path) -> None:
    cloud = _make_sample_cloud()
    redacted, removed = pages_site.redact_spz_boxes(
        cloud,
        pages_site.DEFAULT_REDACTION_BOXES,
        require_non_empty=True,
    )
    assert removed == 2
    assert redacted.num_points == 2
    assert redacted.antialiased is True
    assert redacted.sh_degree == 3
    # Outside-box splats are preserved bit-for-bit; zero inside-box points survive
    np.testing.assert_array_equal(redacted.positions, cloud.positions[2:])
    np.testing.assert_array_equal(redacted.rgb, cloud.rgb[2:])
    np.testing.assert_array_equal(redacted.sh0, cloud.sh0[2:])
    assert redacted.sh_rest is not None
    np.testing.assert_array_equal(redacted.sh_rest, cloud.sh_rest[2:])

    # Round-trip through SPZ v3 preserves reduced point count and antialiased flag
    spz_path = tmp_path / "redacted.spz"
    spz_io.save_spz_v3(spz_path, redacted, sh1_bits=6, sh_rest_bits=5)
    loaded = spz_io.load_spz(spz_path)
    assert loaded.num_points == 2
    assert loaded.antialiased is True
    box = pages_site.DEFAULT_REDACTION_BOXES[0]
    lo, hi = np.array(box["min"]), np.array(box["max"])
    assert not np.any(np.all((loaded.positions >= lo) & (loaded.positions <= hi), axis=1))


def test_redact_spz_boxes_fails_closed_on_zero_matches_or_bad_bounds() -> None:
    cloud = _make_sample_cloud()
    with pytest.raises(ValueError, match="min > max"):
        pages_site.redact_spz_boxes(cloud, [{"label": "bad", "min": [1, 0, 0], "max": [0, 1, 1]}])
    # Misaligned box matching 0 splats MUST fail closed
    with pytest.raises(ValueError, match="matched 0 splats"):
        pages_site.redact_spz_boxes(
            cloud,
            [{"label": "miss_plate", "min": [100.0, 100.0, 100.0], "max": [101.0, 101.0, 101.0]}],
            require_non_empty=True,
        )


class _FakeResp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
        return False


class _StubOpener:
    def __init__(self, actions):
        self._actions = list(actions)
        self.calls = 0

    def open(self, req, timeout=120):
        idx = min(self.calls, len(self._actions) - 1)
        self.calls += 1
        act = self._actions[idx]
        if isinstance(act, Exception):
            raise act
        return _FakeResp(act)


def test_download_verified_asset_success_failures_retries_and_cleanup(tmp_path: Path) -> None:
    payload = b"hello-verified-spz-payload" * 20
    sha = hashlib.sha256(payload).hexdigest()
    url = "https://github.com/TheSpy/open-vilnius-3d/releases/download/lab-50m-v1/a.spz"

    # 1. Success on first attempt
    dest_ok = tmp_path / "ok" / "a.spz"
    pages_site._download_verified_asset(
        url,
        dest_ok,
        expected_bytes=len(payload),
        expected_sha256=sha,
        retry_delay_sec=0.0,
        opener=_StubOpener([payload]),
    )
    assert dest_ok.read_bytes() == payload
    assert not dest_ok.with_suffix(".spz.tmp").exists()

    # 2. Oversize response fails immediately with zero leftover files
    dest_over = tmp_path / "over" / "a.spz"
    with pytest.raises(ValueError, match="exceeds expected"):
        pages_site._download_verified_asset(
            url,
            dest_over,
            expected_bytes=len(payload),
            expected_sha256=sha,
            retry_delay_sec=0.0,
            opener=_StubOpener([payload + b"EXTRA"]),
        )
    assert not dest_over.exists()
    assert not dest_over.with_suffix(".spz.tmp").exists()

    # 3. Truncated response retries then fails with zero leftover files
    dest_trunc = tmp_path / "trunc" / "a.spz"
    stub_trunc = _StubOpener([payload[:10], payload[:10], payload[:10]])
    with pytest.raises(pages_site._TruncatedDownloadError, match="truncated response"):
        pages_site._download_verified_asset(
            url,
            dest_trunc,
            expected_bytes=len(payload),
            expected_sha256=sha,
            max_attempts=3,
            retry_delay_sec=0.0,
            opener=stub_trunc,
        )
    assert stub_trunc.calls == 3
    assert not dest_trunc.exists()
    assert not dest_trunc.with_suffix(".spz.tmp").exists()

    # 4. SHA-256 mismatch fails immediately with zero leftover files
    dest_bad = tmp_path / "badsha" / "a.spz"
    tampered = b"X" * len(payload)
    stub_bad = _StubOpener([tampered])
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        pages_site._download_verified_asset(
            url,
            dest_bad,
            expected_bytes=len(payload),
            expected_sha256=sha,
            retry_delay_sec=0.0,
            opener=stub_bad,
        )
    assert stub_bad.calls == 1
    assert not dest_bad.exists()
    assert not dest_bad.with_suffix(".spz.tmp").exists()

    # 5. Transient TimeoutError + HTTP 503 recover on attempt 3
    dest_retry = tmp_path / "retry" / "a.spz"
    stub_retry = _StubOpener(
        [
            TimeoutError("read timed out"),
            urllib.error.HTTPError(url, 503, "Service Unavailable", {}, None),
            payload,
        ]
    )
    pages_site._download_verified_asset(
        url,
        dest_retry,
        expected_bytes=len(payload),
        expected_sha256=sha,
        max_attempts=3,
        retry_delay_sec=0.0,
        opener=stub_retry,
    )
    assert stub_retry.calls == 3
    assert dest_retry.read_bytes() == payload


def _make_minimal_local_release(tmp_path: Path) -> tuple[Path, Path]:
    rel_dir = tmp_path / "release_assets"
    rel_dir.mkdir(parents=True)

    (rel_dir / "ground_50m.glb").write_bytes(b"glTF\x02\x00\x00\x00")
    (rel_dir / "buildings_lod2_50m.glb").write_bytes(b"glTF\x02\x00\x00\x00")
    (rel_dir / "lidar_50m.ply").write_bytes(b"ply\nformat ascii 1.0\nend_header\n")
    (rel_dir / "ortho_ort10lt_ccby.png").write_bytes(b"\x89PNG\r\n\x1a\nfake")
    (rel_dir / "cameras.json").write_text(json.dumps({"frames": []}), encoding="utf-8")
    (rel_dir / "footprints_50m.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": []}), encoding="utf-8")
    (rel_dir / "exp5_default_50m.spz").write_bytes(b"\x1f\x8b0123456789")
    (rel_dir / "exp0_50m.spz").write_bytes(b"\x1f\x8babcdefghij")

    sq_man = {
        "square_id": "vilnius_vilniaus_g_50m",
        "coord_frame": "enu_yup_rhs",
        "assets": {
            "lidar_ply": "./square/lidar_50m.ply",
            "ground_glb": "./square/ground_50m.glb",
            "buildings_lod2_glb": "./square/buildings_lod2_50m.glb",
            "footprints_geojson": "./square/footprints_50m.geojson",
            "ortho_png": "./square/ortho_ort10lt_ccby.png",
            "cameras_json": "./square/cameras.json",
        },
    }
    (rel_dir / "square_manifest.json").write_text(json.dumps(sq_man), encoding="utf-8")

    exp_man = {
        "default_exp": "exp5_default_50m",
        "baseline_exp": "exp0_50m",
        "experiments": [
            {"id": "exp5_default_50m", "title": "Champion", "splat_url": "./experiments/exp5_default_50m/model.spz", "format": "spz"},
            {"id": "exp0_50m", "title": "Baseline", "splat_url": "./experiments/exp0_50m/model.spz", "format": "spz"},
        ],
    }
    (rel_dir / "experiments.json").write_text(json.dumps(exp_man), encoding="utf-8")

    specs = [
        ("square_manifest.json", "data/square_manifest.json"),
        ("experiments.json", "data/experiments.json"),
        ("ground_50m.glb", "square/ground_50m.glb"),
        ("buildings_lod2_50m.glb", "square/buildings_lod2_50m.glb"),
        ("lidar_50m.ply", "square/lidar_50m.ply"),
        ("ortho_ort10lt_ccby.png", "square/ortho_ort10lt_ccby.png"),
        ("cameras.json", "square/cameras.json"),
        ("footprints_50m.geojson", "square/footprints_50m.geojson"),
        ("exp5_default_50m.spz", "experiments/exp5_default_50m/model.spz"),
        ("exp0_50m.spz", "experiments/exp0_50m/model.spz"),
    ]
    assets = []
    for name, rel in specs:
        p = rel_dir / name
        assets.append(
            {
                "name": name,
                "target_relpath": rel,
                "bytes": p.stat().st_size,
                "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                "download_url": f"https://github.com/TheSpy/open-vilnius-3d/releases/download/lab-50m-v1/{name}",
            }
        )

    cat_path = tmp_path / "catalog.json"
    cat_path.write_text(
        json.dumps({"schema_version": 1, "repo": "TheSpy/open-vilnius-3d", "release_tag": "lab-50m-v1", "assets": assets}),
        encoding="utf-8",
    )
    return rel_dir, cat_path


def test_stage_static_site_via_download_and_local_paths_and_restage_marker(tmp_path: Path) -> None:
    rel_dir, cat_path = _make_minimal_local_release(tmp_path)
    site_dir = tmp_path / "_site"

    # Exercise the real download branch via stubbed opener (same code path as CI!)
    class _MapOpener:
        def open(self, req, timeout=120):
            fname = req.full_url.rsplit("/", 1)[-1]
            return _FakeResp((rel_dir / fname).read_bytes())

    summary = pages_site.stage_static_site(
        viewer_dir=ROOT / "viewer",
        catalog_path=cat_path,
        out_dir=site_dir,
        local_assets_dir=None,
        opener=_MapOpener(),
    )
    assert summary["asset_count"] == 10
    assert (site_dir / ".nojekyll").is_file()
    assert (site_dir / pages_site.STAGED_MARKER).is_file()
    html = (site_dir / "index.html").read_text(encoding="utf-8")
    assert pages_site.STATIC_META_TRUE in html
    assert pages_site.STATIC_META_FALSE not in html

    # Re-staging over an already-staged directory succeeds
    summary2 = pages_site.stage_static_site(
        viewer_dir=ROOT / "viewer",
        catalog_path=cat_path,
        out_dir=site_dir,
        local_assets_dir=rel_dir,
    )
    assert summary2["asset_count"] == 10

    # Refuses to wipe an arbitrary non-empty directory lacking .lab-pages-staged
    foreign = tmp_path / "foreign_non_empty"
    foreign.mkdir()
    (foreign / "keep.txt").write_text("precious", encoding="utf-8")
    with pytest.raises(ValueError, match=pages_site.STAGED_MARKER):
        pages_site.stage_static_site(
            viewer_dir=ROOT / "viewer",
            catalog_path=cat_path,
            out_dir=foreign,
            local_assets_dir=rel_dir,
        )
    assert (foreign / "keep.txt").is_file()


def test_stage_static_site_fails_closed_on_hash_traversal_and_host(tmp_path: Path) -> None:
    rel_dir, cat_path = _make_minimal_local_release(tmp_path)

    (rel_dir / "exp0_50m.spz").write_bytes(b"\x1f\x8bXXXXXXXXXX")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        pages_site.stage_static_site(
            viewer_dir=ROOT / "viewer",
            catalog_path=cat_path,
            out_dir=tmp_path / "site_hash",
            local_assets_dir=rel_dir,
        )

    rel_dir2, cat_path2 = _make_minimal_local_release(tmp_path / "case2")
    cat = json.loads(cat_path2.read_text(encoding="utf-8"))
    cat["assets"][0]["target_relpath"] = "../escape.json"
    cat_path2.write_text(json.dumps(cat), encoding="utf-8")
    with pytest.raises(ValueError, match="Path traversal"):
        pages_site.stage_static_site(
            viewer_dir=ROOT / "viewer",
            catalog_path=cat_path2,
            out_dir=tmp_path / "site_trav",
            local_assets_dir=rel_dir2,
        )

    rel_dir3, cat_path3 = _make_minimal_local_release(tmp_path / "case3")
    cat3 = json.loads(cat_path3.read_text(encoding="utf-8"))
    cat3["assets"][0]["download_url"] = "https://evil.example.com/square_manifest.json"
    cat_path3.write_text(json.dumps(cat3), encoding="utf-8")
    with pytest.raises(ValueError, match="Disallowed download host"):
        pages_site.stage_static_site(
            viewer_dir=ROOT / "viewer",
            catalog_path=cat_path3,
            out_dir=tmp_path / "site_host",
            local_assets_dir=rel_dir3,
        )

    handler = pages_site._GitHubReleaseRedirectHandler()
    with pytest.raises(ValueError, match="Disallowed redirect target"):
        handler.redirect_request(None, None, 302, "Found", {}, "https://evil.example.com/a.spz")
    with pytest.raises(ValueError, match="Refusing to overwrite"):
        pages_site.stage_static_site(
            viewer_dir=ROOT / "viewer",
            catalog_path=cat_path3,
            out_dir=tmp_path / "case3",
            local_assets_dir=rel_dir3,
        )


def test_pack_to_stage_synthetic_roundtrip_and_leak_scan(tmp_path: Path) -> None:
    sq_dir = tmp_path / "square_50m"
    exp_dir = tmp_path / "experiments"
    sq_dir.mkdir()
    (exp_dir / "exp5_default_50m").mkdir(parents=True)
    (exp_dir / "exp0_50m").mkdir(parents=True)

    # Synthetic 3-point LAS inside the 50m square bbox
    hdr = laspy.LasHeader(point_format=3, version="1.2")
    las = laspy.LasData(hdr)
    las.x = np.array([582495.0, 582500.0, 582505.0])
    las.y = np.array([6061775.0, 6061780.0, 6061785.0])
    las.z = np.array([103.2, 103.5, 110.0])
    las.classification = np.array([2, 2, 6], dtype=np.uint8)
    las.write(sq_dir / "lidar_50m.laz")

    ortho_png = tmp_path / "ort10lt.png"
    Image.new("RGB", (32, 32), color=(40, 120, 200)).save(ortho_png)

    (sq_dir / "ground_50m.glb").write_bytes(b"glTF\x02\x00\x00\x00")
    (sq_dir / "buildings_lod2_50m.glb").write_bytes(b"glTF\x02\x00\x00\x00")
    (sq_dir / "cameras.json").write_text(json.dumps({"frames": []}), encoding="utf-8")
    (sq_dir / "footprints_50m.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": []}), encoding="utf-8")
    (sq_dir / "square_manifest.json").write_text(
        json.dumps({"square_id": "vilnius_vilniaus_g_50m", "coord_frame": "enu_yup_rhs", "stats": {"colmap_zip_bytes": 123}}),
        encoding="utf-8",
    )

    cloud = _make_sample_cloud()
    for eid in ("exp5_default_50m", "exp0_50m"):
        spz_io.save_spz_v3(exp_dir / eid / "model.spz", cloud, sh1_bits=6, sh_rest_bits=5)
        (exp_dir / eid / "metrics.json").write_text(
            json.dumps(
                {
                    "id": eid,
                    "gaussians": cloud.num_points,
                    "config": {"split_source": "/content/square_50m/train_eval_split.json", "spz_sh1_bits": 6, "spz_sh_rest_bits": 5},
                }
            ),
            encoding="utf-8",
        )

    rel_out = tmp_path / "release_out"
    cat_out = tmp_path / "published.json"
    cat = pages_site.pack_release_bundle(
        square_config_path=ROOT / "config" / "square_50m.json",
        square_dir=sq_dir,
        experiments_dir=exp_dir,
        out_release_dir=rel_out,
        out_catalog_path=cat_out,
        curated_experiments=(("exp5_default_50m", "Champion"), ("exp0_50m", "Baseline")),
        cached_ccby_ortho_png=ortho_png,
    )
    assert cat["redacted_splats_by_exp"] == {"exp5_default_50m": 2, "exp0_50m": 2}
    # Verify leaked local paths were stripped and re-colored PLY has 3 points
    exps_json = (rel_out / "experiments.json").read_text(encoding="utf-8")
    assert "/content/" not in exps_json and "/Users/" not in exps_json
    packed_spz = spz_io.load_spz(rel_out / "exp5_default_50m.spz")
    assert packed_spz.num_points == 2

    # Stage from packed release assets
    stage_summary = pages_site.stage_static_site(
        viewer_dir=ROOT / "viewer",
        catalog_path=cat_out,
        out_dir=tmp_path / "staged_site",
        local_assets_dir=rel_out,
    )
    assert stage_summary["experiments"] == ["exp5_default_50m", "exp0_50m"]

    # Local path leak scanner fails closed on /Users/ or file://
    with pytest.raises(ValueError, match="Leaked local path"):
        pages_site.assert_no_local_paths({"nested": [{"p": "/Users/alice/secret"}]})


def test_published_catalog_integrity_when_present() -> None:
    cat_path = ROOT / "config" / "published_lab_50m.json"
    if not cat_path.is_file():
        return
    cat = json.loads(cat_path.read_text(encoding="utf-8"))
    pages_site.assert_no_local_paths(cat, context="published_lab_50m")
    assert cat["repo"] == "TheSpy/open-vilnius-3d"
    assert cat["license"] == "CC BY 4.0"
    assert cat["privacy_redacted"] is True
    assert cat["redaction_method"] == "delete_inside_3d_enu_box"
    assert cat["default_exp"] == "exp5_default_50m"
    assert cat["baseline_exp"] == "exp0_50m"
    redacted_map = cat.get("redacted_splats_by_exp") or {}
    for eid in ("exp5_default_50m", "exp5_default_20k_50m", "exp2_50m", "exp0_50m"):
        assert int(redacted_map.get(eid, 0)) > 0, f"expected positive redacted count for {eid}"
    names = set()
    for a in cat["assets"]:
        pages_site.validate_release_url(a["download_url"], allowed_repo="TheSpy/open-vilnius-3d")
        assert len(a["sha256"]) == 64
        assert int(a["bytes"]) > 0
        assert a["name"] not in names
        names.add(a["name"])
    assert {"square_manifest.json", "experiments.json", "exp5_default_50m.spz", "exp0_50m.spz"}.issubset(names)


def test_viewer_real_load_experiments_and_static_mode_via_node() -> None:
    """Extract real loadExperiments() from viewer/index.html and verify static default_exp/baseline_exp in Node."""
    html = (ROOT / "viewer" / "index.html").read_text(encoding="utf-8")
    assert pages_site.STATIC_META_FALSE in html
    assert "./data/square_manifest.json" in html
    assert "./data/experiments.json" in html
    assert "CC BY 4.0" in html and "NŽT" in html

    m = re.search(r"async function loadExperiments\(\)\s*\{[\s\S]*?\n    \}", html)
    assert m is not None, "could not extract loadExperiments() from viewer/index.html"
    harness = f"""
const els = {{}};
const mkEl = (id) => ({{ id, innerHTML: '', hidden: false, disabled: false, textContent: '', options: [], appendChild(o) {{ this.options.push(o); }}, classList: {{ add(){{}}, remove(){{}} }} }});
const $ = (id) => (els[id] ||= mkEl(id));
const document = {{ createElement: () => ({{ value: '', textContent: '' }}) }};
const state = {{ experiments: [], slotA: -1, slotB: -1 }};
let selectedIdx = null;
const selectExperiment = async (idx) => {{ selectedIdx = idx; }};
const setLayer = () => {{}}, applyMeshMode = () => {{}}, renderMetrics = () => {{}}, syncDebug = () => {{}};
const EXP_API = './data/experiments.json';
let location = {{ search: '' }};
let payload = {{
  default_exp: 'exp5_default_50m',
  baseline_exp: 'exp0_50m',
  experiments: [{{id:'exp5_default_50m'}}, {{id:'exp5_default_20k_50m'}}, {{id:'exp2_50m'}}, {{id:'exp0_50m'}}],
}};
const fetch = async (url) => ({{ ok: true, json: async () => payload }});
{m.group(0)}
(async () => {{
  // 1. Static Pages payload: default=exp5_default_50m (0), baseline=exp0_50m (3)
  await loadExperiments();
  if (state.slotA !== 3 || state.slotB !== 0 || selectedIdx !== 0) {{
    throw new Error('case 1 failed: ' + JSON.stringify({{slotA: state.slotA, slotB: state.slotB, selectedIdx}}));
  }}
  // 2. Query override ?exp=exp2_50m selects index 2 while keeping slotA=3
  location = {{ search: '?exp=exp2_50m' }};
  await loadExperiments();
  if (state.slotA !== 3 || selectedIdx !== 2) {{
    throw new Error('case 2 failed: ' + JSON.stringify({{slotA: state.slotA, selectedIdx}}));
  }}
  // 3. Local server payload (no default_exp/baseline_exp) preserves legacy A=0, B=1, start=0
  location = {{ search: '' }};
  payload = {{ experiments: [{{id:'exp0_50m'}}, {{id:'exp1_50m'}}] }};
  await loadExperiments();
  if (state.slotA !== 0 || state.slotB !== 1 || selectedIdx !== 0) {{
    throw new Error('case 3 failed: ' + JSON.stringify({{slotA: state.slotA, slotB: state.slotB, selectedIdx}}));
  }}
  console.log('REAL_LOAD_EXPERIMENTS_OK');
}})().catch((e) => {{ console.error(e); process.exit(1); }});
"""
    res = subprocess.run(["node", "-e", harness], capture_output=True, text=True, check=False)
    assert res.returncode == 0 and "REAL_LOAD_EXPERIMENTS_OK" in res.stdout, f"Node test failed:\n{res.stdout}\n{res.stderr}"
