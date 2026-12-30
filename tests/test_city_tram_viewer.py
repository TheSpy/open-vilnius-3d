"""Tests for Slice 2: vendored GLTFLoader, serve_viewer /api/open-city/*, and city.html navigation & tram logic."""
from __future__ import annotations

import json
import shutil
import subprocess
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from pipeline.serve_viewer import (
    OPEN_CITY_REQUIRED_FILES,
    build_open_city_status,
    make_viewer_handler,
    resolve_open_city_asset,
)
from pipeline.vendor_viewer_assets import check_vendor_integrity

ROOT = Path(__file__).resolve().parent.parent


def test_gltfloader_and_transitive_addons_are_vendored_and_offline_clean() -> None:
    assert check_vendor_integrity() == []
    manifest = json.loads((ROOT / "viewer" / "vendor" / "manifest.json").read_text(encoding="utf-8"))
    files = {entry["file"] for entry in manifest["assets"]}
    for required in (
        "three-0.188.0/addons/loaders/GLTFLoader.js",
        "three-0.188.0/addons/utils/BufferGeometryUtils.js",
        "three-0.188.0/addons/utils/SkeletonUtils.js",
    ):
        assert required in files, f"missing vendored Three.js GLTFLoader closure file {required}"

    city_html = (ROOT / "viewer" / "city.html").read_text(encoding="utf-8")
    for cdn_host in ("unpkg.com", "cdn.jsdelivr.net", "jsdelivr", "unpkg", "cdnjs"):
        assert cdn_host not in city_html, f"viewer/city.html must never reference CDN host {cdn_host}"
    assert '"three": "./vendor/three-0.188.0/three.module.js"' in city_html
    assert '"three/addons/": "./vendor/three-0.188.0/addons/"' in city_html
    assert "GLTFLoader" in city_html
    assert "fetchStrictJson" in city_html and "showLoadError" in city_html
    assert "extractWallSegmentsFromMeshes" in city_html
    assert "© Nacionalinė žemės tarnyba prie Aplinkos ministerijos, 2025" in city_html
    assert "https://creativecommons.org/licenses/by/4.0/" in city_html
    assert "simulated" in city_html.lower()


def test_serve_viewer_open_city_allowlist_status_and_symlink_confinement(tmp_path: Path) -> None:
    oc_dir = tmp_path / "open_city_v1"
    oc_dir.mkdir()
    secret = tmp_path / "outside_secret.json"
    secret.write_text('{"secret":true}', encoding="utf-8")

    # 1. Missing required files -> available=False with explicit required_missing list
    empty_status = build_open_city_status(oc_dir)
    assert empty_status["available"] is False
    assert set(empty_status["required_missing"]) == set(OPEN_CITY_REQUIRED_FILES)

    # 2. Populate required open_city_v1 files, but with corrupt JSON manifest -> available=False
    (oc_dir / "dataset_manifest.json").write_text("{corrupt-json", encoding="utf-8")
    for fname in ("terrain.glb", "buildings_lod2.glb", "water_bridge.glb"):
        (oc_dir / fname).write_bytes(b"glTF\x02\x00\x00\x00" + b"\x00" * 16)
    (oc_dir / "buildings_index.json").write_text('{"building_count":0,"buildings":[]}', encoding="utf-8")
    corrupt_status = build_open_city_status(oc_dir)
    assert corrupt_status["available"] is False
    assert corrupt_status.get("manifest_error") == "unreadable dataset_manifest.json"

    # 3. Valid manifest + symlink escaping open_city_dir under an allowlisted filename MUST be rejected
    (oc_dir / "dataset_manifest.json").write_text(
        json.dumps({"dataset_id": "test_city", "dataset_version": "v1", "tile_id": "t1", "license": "CC-BY-4.0"}),
        encoding="utf-8",
    )
    (oc_dir / "vilnius_buildings.city.json").symlink_to(secret)

    status = build_open_city_status(oc_dir)
    assert status["available"] is True
    assert status["dataset_id"] == "test_city"
    assert set(OPEN_CITY_REQUIRED_FILES).issubset(set(status["present_files"]))
    assert "vilnius_buildings.city.json" in status["missing_files"]

    # Direct resolver rejects traversal, unknown filenames, and symlink escapes
    assert resolve_open_city_asset("../outside_secret.json", oc_dir) is None
    assert resolve_open_city_asset("evil.glb", oc_dir) is None
    assert resolve_open_city_asset("vilnius_buildings.city.json", oc_dir) is None
    resolved_glb = resolve_open_city_asset("terrain.glb", oc_dir)
    assert resolved_glb is not None and resolved_glb[1] == "model/gltf-binary"

    # Spin up isolated HTTP server on an ephemeral port and verify HTTP status/headers
    handler = make_viewer_handler(viewer_dir=ROOT / "viewer", project_root=tmp_path, open_city_dir=oc_dir)
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{port}"
        with urllib.request.urlopen(f"{base}/api/open-city/status", timeout=5) as resp:
            assert resp.status == 200
            payload = json.loads(resp.read().decode("utf-8"))
            assert payload["available"] is True
            assert payload["manifest_url"] == "/api/open-city/dataset_manifest.json"

        with urllib.request.urlopen(f"{base}/api/open-city/terrain.glb", timeout=5) as resp:
            assert resp.status == 200
            assert resp.headers.get("Content-Type") == "model/gltf-binary"
            assert resp.read().startswith(b"glTF")

        with pytest.raises(urllib.error.HTTPError) as exc_sym:
            urllib.request.urlopen(f"{base}/api/open-city/vilnius_buildings.city.json", timeout=5)
        assert exc_sym.value.code == 404

        with pytest.raises(urllib.error.HTTPError) as exc_bad:
            urllib.request.urlopen(f"{base}/api/open-city/not_allowed.txt", timeout=5)
        assert exc_bad.value.code == 400

        class _NoRedirect(urllib.request.HTTPRedirectHandler):
            def redirect_request(self, req, fp, code, msg, headers, newurl):
                return None

        opener = urllib.request.build_opener(_NoRedirect)
        with pytest.raises(urllib.error.HTTPError) as exc_redir:
            opener.open(f"{base}/city?base=/api/open-city", timeout=5)
        assert exc_redir.value.code == 302
        assert exc_redir.value.headers.get("Location") == "/city.html?base=/api/open-city"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)


def test_navigation_and_tram_route_es_modules_via_node() -> None:
    node_bin = shutil.which("node")
    if not node_bin:
        pytest.skip("node binary not available")

    nav_url = (ROOT / "viewer" / "city" / "navigation.js").resolve().as_uri()
    tram_url = (ROOT / "viewer" / "city" / "tram_route.js").resolve().as_uri()

    script = f"""
import assert from "node:assert/strict";
import {{
  SURFACE_TERRAIN,
  SURFACE_BRIDGE,
  buildWallSegmentSpatialIndex,
  createBridgeApproachPredicate,
  createTerrainGridSampler,
  extractWallSegmentsFromMeshes,
  resolveWallSegmentCollision,
  stepConnectedWalk,
}} from {json.dumps(nav_url)};
import {{
  SIMULATED_PROPOSAL,
  VILNIUS_LANDMARKS,
  buildTramTrack,
  createTramSimulation,
  sampleTrackAtDistance,
}} from {json.dumps(tram_url)};

// 1. Separate terrain & bridge_deck navigation, INCLUDING sloped embankment under mid-span
const sampleTerrainY = (x, z) => {{
  if (z >= -10 && z <= 10) return -13.5;  // riverbed
  if (z > 10 && z <= 32) {{
    // Sloped riverbank rising up to -3.8 m right under the bridge mid-span (within 0.5 m of deck!)
    return -11.0 + ((z - 10) / 22.0) * 7.2;
  }}
  return -3.4;                            // street level flush with bridge approach at z > 32 or z < -10
}};
const sampleBridgeY = (x, z) => {{
  if (Math.abs(x) <= 12 && z >= -26 && z <= 40) return -3.3;
  return null;
}};
const sampleWaterY = (x, z) => (z >= -10 && z <= 10 ? -13.0 : null);
const isBridgeApproach = createBridgeApproachPredicate([{{ x: 0, z: -26 }}, {{ x: 0, z: 40 }}], 8.0);

// Sloped embankment under bridge (z=28, terrain=-5.1, next z=30 terrain=-4.45 -> delta to bridge ~1.15m, and at z=31 terrain=-4.12 -> delta=0.82m <= 1.05m!)
// Because z=31 is OUTSIDE the 8m approach zone around z=40, walker MUST stay on terrain and NEVER lift through bridge!
const slopeStart = {{ x: 0, y: -4.45, z: 30, surface: SURFACE_TERRAIN }};
const slopeStep = stepConnectedWalk(slopeStart, 0, 1, {{
  sampleTerrainY, sampleBridgeY, sampleWaterY, isBridgeApproach, wallIndex: null,
}});
assert.equal(slopeStep.ok, true);
assert.equal(slopeStep.surface, SURFACE_TERRAIN);

// Entering bridge inside the real street approach zone (z=42 -> z=38, terrain=-3.4, bridge=-3.3) -> transitions cleanly!
const approachStart = {{ x: 0, y: -3.4, z: 42, surface: SURFACE_TERRAIN }};
const onBridge = stepConnectedWalk(approachStart, 0, -4, {{
  sampleTerrainY, sampleBridgeY, sampleWaterY, isBridgeApproach, wallIndex: null,
}});
assert.equal(onBridge.ok, true);
assert.equal(onBridge.surface, SURFACE_BRIDGE);
assert.equal(onBridge.y, -3.3);

// Crossing over river on bridge deck stays solidly on bridge_deck
const midSpan = stepConnectedWalk({{ x: 0, y: -3.3, z: 5, surface: SURFACE_BRIDGE }}, 0, -5, {{
  sampleTerrainY, sampleBridgeY, sampleWaterY, isBridgeApproach, wallIndex: null,
}});
assert.equal(midSpan.ok, true);
assert.equal(midSpan.surface, SURFACE_BRIDGE);

// Stepping sideways off bridge parapet over river is blocked
const parapetTry = stepConnectedWalk({{ x: 11, y: -3.3, z: 0, surface: SURFACE_BRIDGE }}, 4, 0, {{
  sampleTerrainY, sampleBridgeY, sampleWaterY, isBridgeApproach, wallIndex: null,
}});
assert.equal(parapetTry.ok, false);
assert.equal(parapetTry.blockedBy, "bridge_parapet");

// Walking on terrain into water is blocked
const waterTry = stepConnectedWalk({{ x: 25, y: -11.0, z: 11, surface: SURFACE_TERRAIN }}, 0, -3, {{
  sampleTerrainY, sampleBridgeY, sampleWaterY, isBridgeApproach, wallIndex: null,
}});
assert.equal(waterTry.ok, false);
assert.equal(waterTry.blockedBy, "water");

// 2. Rotated diagonal building facade wall-segment extraction & collision (Gedimino pr. ~25° scenario)
const angle = (25 * Math.PI) / 180;
const cosA = Math.cos(angle);
const sinA = Math.sin(angle);
// 40 m long × 12 m deep building rotated 25°; its axis-aligned bbox projects ~17 m into the street!
const cornersLocal = [[-20, 0], [20, 0], [20, 12], [-20, 12]];
const corners = cornersLocal.map(([lx, lz]) => [lx * cosA - lz * sinA, lx * sinA + lz * cosA]);
const wallVerts = [];
for (let i = 0; i < 4; i++) {{
  const [x0, z0] = corners[i];
  const [x1, z1] = corners[(i + 1) % 4];
  // Two vertical triangles forming each wall panel from y=0 to y=15
  wallVerts.push(x0, 0, z0,  x1, 0, z1,  x1, 15, z1);
  wallVerts.push(x0, 0, z0,  x1, 15, z1,  x0, 15, z0);
}}
// Also include a horizontal roof triangle (must be ignored by wall extractor)
const roofVerts = [corners[0][0], 15, corners[0][1], corners[1][0], 15, corners[1][1], corners[2][0], 15, corners[2][1]];
const segs = extractWallSegmentsFromMeshes([
  {{ positions: new Float32Array(wallVerts), indices: null, isRoof: false }},
  {{ positions: new Float32Array(roofVerts), indices: null, isRoof: true }},
]);
assert.equal(segs.length, 4, `expected 4 deduplicated wall segments, got ${{segs.length}}`);
const wallIndex = buildWallSegmentSpatialIndex(segs, 24);

// Walk parallel to the 25°-rotated facade 1.5 m in front of it (deep INSIDE the building's AABB, which spans z in [-8.4, +19.3]!)
let walkState = {{
  x: -14 * cosA - (-1.5) * sinA,
  z: -14 * sinA + (-1.5) * cosA,
  y: 0.5,
  surface: SURFACE_TERRAIN,
}};
const flatTerrain = () => 0.5;
for (let step = 0; step < 18; step++) {{
  const res = stepConnectedWalk(walkState, 1.5 * cosA, 1.5 * sinA, {{
    sampleTerrainY: flatTerrain, sampleBridgeY: () => null, sampleWaterY: () => null, wallIndex,
  }});
  assert.equal(res.ok, true, `step ${{step}} along diagonal street must be unobstructed`);
  assert.equal(res.collided, false, `step ${{step}} 1.5m from diagonal facade must have zero false collision`);
  walkState = {{ ...walkState, x: res.x, z: res.z, y: res.y }};
}}

// Attempting to walk straight THROUGH the diagonal facade from 1.0 m in front to 1.0 m inside MUST be blocked!
const frontX = 0 - (-1.0) * sinA;
const frontZ = 0 + (-1.0) * cosA;
const intoFacade = stepConnectedWalk(
  {{ x: frontX, y: 0.5, z: frontZ, surface: SURFACE_TERRAIN }},
  -2.0 * sinA,
  2.0 * cosA,
  {{ sampleTerrainY: flatTerrain, sampleBridgeY: () => null, sampleWaterY: () => null, wallIndex }},
);
// Either blocked or slid cleanly without crossing the facade normal (signed dot with outward normal <= -0.45 m)
const signedOut = (intoFacade.x * sinA - intoFacade.z * cosA);
assert.ok(signedOut >= 0.45, `player crossed diagonal facade! signedOut=${{signedOut}}`);

// Displacement cap check: even if placed near a wall corner, single-call push-out never exceeds maxDisplacementM
const capped = resolveWallSegmentCollision(0.05, 0.05, 1.0, wallIndex, {{ playerRadius: 0.48, maxDisplacementM: 0.35 }});
assert.ok(Math.hypot(capped.x - 0.05, capped.z - 0.05) <= 0.351);

// Above roof height -> zero wall collision
const aboveRoof = resolveWallSegmentCollision(0, 0, 16.0, wallIndex, {{ playerRadius: 0.48 }});
assert.equal(aboveRoof.collided, false);

// 3. Terrain bilinear grid sampler
const gridSampler = createTerrainGridSampler({{
  heights: new Float32Array([0, 4, 2, 6]),
  minX: 0, minZ: 0, step: 4, nx: 2, nz: 2,
}});
assert.ok(Math.abs(gridSampler(2, 2) - 3.0) < 1e-6);
assert.equal(gridSampler(-1, 2), null);

// 4. Simulated tram route & full round-trip kinematics (stop dwell, terminus reversal, return journey)
assert.equal(SIMULATED_PROPOSAL, true);
assert.ok(VILNIUS_LANDMARKS.length >= 5);
const track = buildTramTrack([582554.531, 6062143.97], (_x, _z, isBridge) => (isBridge ? -3.3 : -1.0));
assert.equal(track.simulated, true);
assert.ok(track.totalLengthM > 1150 && track.totalLengthM < 1400, `unexpected track length ${{track.totalLengthM}}`);
assert.equal(track.stops.length, 5);
for (const s of [0, track.totalLengthM * 0.25, track.totalLengthM * 0.6, track.totalLengthM]) {{
  const p = sampleTrackAtDistance(track, s);
  assert.ok(Number.isFinite(p.x) && Number.isFinite(p.y) && Number.isFinite(p.z));
  assert.ok(Math.abs(Math.hypot(p.tx, p.ty, p.tz) - 1) < 1e-4);
}}

const sim = createTramSimulation(track, {{ initialS: 145, cruiseSpeedMs: 12.0 }});
let sawDwell = false;
let sawReversal = false;
let maxReachedS = sim.state.s;
for (let i = 0; i < 4000; i++) {{
  sim.step(0.05);
  if (sim.state.dwellTimer > 0) sawDwell = true;
  if (sim.state.s > maxReachedS) maxReachedS = sim.state.s;
  if (sim.state.direction === -1 && maxReachedS > track.totalLengthM - 40) {{
    sawReversal = true;
    break;
  }}
}}
assert.equal(sawDwell, true, "auto-pilot tram must dwell at stops");
assert.equal(sawReversal, true, "auto-pilot tram must reach Katedra terminus and reverse direction");
const sAtRev = sim.state.s;
for (let i = 0; i < 120; i++) sim.step(0.05);
assert.ok(sim.state.s < sAtRev - 5, "reversed tram must travel back toward Žaliasis tiltas");

sim.state.mode = "manual";
sim.state.speed = 0;
sim.step(0.1, {{ throttle: 1 }});
assert.ok(sim.state.speed > 0, "manual throttle must accelerate tram");
console.log("NODE_CITY_TESTS_OK");
"""
    proc = subprocess.run(
        [node_bin, "--input-type=module", "-e", script],
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert proc.returncode == 0, f"Node ES module tests failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "NODE_CITY_TESTS_OK" in proc.stdout
