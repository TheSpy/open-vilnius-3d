"""Offline unit tests for the standalone 50m Vilniaus g. PBR Street-Walk Mini-Game."""
from __future__ import annotations

import json
import py_compile
import re
import subprocess
import sys
import tempfile
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lab import pages_site, serve_game, spz_io

GAME_DIR = ROOT / "game"
VENDOR_DIR = ROOT / "viewer" / "vendor"
THREE_MOD_URI = (VENDOR_DIR / "three-0.188.0" / "three.module.js").resolve().as_uri()


def _run_game_node_esm(js_script: str) -> str:
    """Run an ES module test in Node using the REAL vendored Three.js + real game/*.js modules."""
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        # Copy game JS modules and rewrite bare `'three'` import to the vendored Three.js file URI
        for src_file in GAME_DIR.glob("*.js"):
            rewritten = src_file.read_text(encoding="utf-8").replace(
                "from 'three';", f"from '{THREE_MOD_URI}';"
            )
            (tmp / src_file.name).write_text(rewritten, encoding="utf-8")
        runner = tmp / "run_test.mjs"
        runner.write_text(
            js_script.replace("from 'three';", f"from '{THREE_MOD_URI}';"),
            encoding="utf-8",
        )
        res = subprocess.run(["node", str(runner)], capture_output=True, text=True, check=False)
        assert res.returncode == 0, f"Node ESM test failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        return res.stdout


def test_game_assets_syntax_zero_cdns_and_local_importmap() -> None:
    html_path = GAME_DIR / "index.html"
    html = html_path.read_text(encoding="utf-8")
    assert not re.search(r"https?://", html, re.IGNORECASE), "game/index.html must not contain external URLs"

    m = re.search(r'<script\s+type="importmap">([\s\S]*?)</script>', html)
    assert m is not None
    imports = json.loads(m.group(1))["imports"]
    assert set(imports.keys()) == {"three", "three/addons/"}
    for key, target in imports.items():
        assert target.startswith("./vendor/"), f"importmap {key} must point to local ./vendor/, got {target}"
        resolved = (ROOT / "viewer" / target[2:]).resolve()
        assert resolved.exists(), f"vendored target missing on disk: {target}"

    for js_file in sorted(GAME_DIR.glob("*.js")):
        src = js_file.read_text(encoding="utf-8")
        assert not re.search(r"https?://", src, re.IGNORECASE), f"{js_file.name} must not contain external URLs"
        chk = subprocess.run(["node", "--check", str(js_file)], capture_output=True, text=True, check=False)
        assert chk.returncode == 0, f"node --check failed on {js_file.name}:\n{chk.stderr}"


def test_collision_wall_heightfield_and_360_camera_anticlip_with_real_three() -> None:
    out = _run_game_node_esm(
        """
import * as THREE from 'three';
import {
  extractWallSegmentsFromTriangles,
  buildGroundHeightfield,
  resolveCircleMovement,
  sweepCircleMovement,
  createWorldCollider,
} from './collision.js';

// 1. Deduplicated vertical wall extraction (rejects horizontal roof and high balcony above maxY)
const tris = [
  [[-8.1, 0, -20], [-8.1, 15, -20], [-8.1, 15, 0]],
  [[-8.1, 0, -20], [-8.1, 15, 0], [-8.1, 0, 0]],
  [[-20, 15, -20], [-8.1, 15, -20], [-8.1, 15, 0]],
  [[-7.5, 5, -10], [-7.5, 6, -10], [-7.5, 6, -5]],
];
const segs = extractWallSegmentsFromTriangles(tris);
if (segs.length !== 1) throw new Error('expected 1 deduplicated wall segment, got ' + segs.length);
if (Math.abs(segs[0].ax - (-8.1)) > 1e-3 || Math.abs(segs[0].bx - (-8.1)) > 1e-3) {
  throw new Error('wrong wall X: ' + JSON.stringify(segs[0]));
}

// 2. Wall sliding, pole obstacle, swept anti-tunneling, and outer bounds
const rWall = resolveCircleMovement(-8.0, -10.0, 0.42, segs, []);
if (!rWall.hitWall || rWall.x < -7.69) throw new Error('wall collision failed: ' + JSON.stringify(rWall));
const rPole = resolveCircleMovement(3.55, -6.0, 0.42, segs, [{ x: 3.72, z: -6.0, radius: 0.22 }]);
if (!rPole.hitObstacle || Math.hypot(rPole.x - 3.72, rPole.z + 6.0) < 0.635) throw new Error('pole obstacle failed');
const rSweep = sweepCircleMovement(-6.5, -10.0, -10.0, -10.0, 0.42, segs, []);
if (!rSweep.hitWall || rSweep.x < -7.69) throw new Error('swept wall anti-tunneling failed');
const rBound = resolveCircleMovement(0.0, 30.0, 0.42, segs, []);
if (!rBound.hitWall || rBound.z > 24.0 - 0.41) throw new Error('outer bound clamp failed');

// 3. Real Three.js sloped ground heightfield with a missing hole filled from nearest valid neighbor (not global mean)
const pts = [];
for (let gz = -2; gz <= 2; gz++) {
  for (let gx = -2; gx <= 2; gx++) {
    // Deliberately omit corner (gx=2, gz=2) to test nearest-neighbor fill instead of global mean 0.0
    if (gx === 2 && gz === 2) continue;
    const x = gx * 0.5;
    const z = gz * 0.5;
    const y = 1.0 + 0.4 * z; // slopes from 0.6 at z=-1 to 1.4 at z=+1
    pts.push(x, y, z);
  }
}
const gGeo = new THREE.BufferGeometry();
gGeo.setAttribute('position', new THREE.Float32BufferAttribute(pts, 3));
const gMesh = new THREE.Mesh(gGeo, new THREE.MeshBasicMaterial());
const hf = buildGroundHeightfield(gMesh, { minX: -1, maxX: 1, minZ: -1, maxZ: 1, step: 0.5 });
if (!hf || Math.abs(hf.filledRatio - 24 / 25) > 1e-6) throw new Error('bad filledRatio: ' + hf?.filledRatio);
const yMid = hf.sample(0.0, 0.25);
if (Math.abs(yMid - 1.1) > 1e-3) throw new Error('bilinear height mismatch: ' + yMid);
// Missing corner (1, 1) must inherit nearest neighbor (~1.4 or ~1.2), NOT global mean (~0.98)
const yHole = hf.sample(1.0, 1.0);
if (yHole < 1.18) throw new Error('missing cell fell back to global mean instead of nearest neighbor: ' + yHole);

// 4. Real Three.js 360-degree camera anti-clip test with player hugging West facade at X=-7.68 (wall at X=-8.10)
const wallGeo = new THREE.BoxGeometry(0.1, 12.0, 40.0);
const wallMesh = new THREE.Mesh(wallGeo, new THREE.MeshBasicMaterial({ side: THREE.DoubleSide }));
wallMesh.position.set(-8.15, 6.0, 0.0); // street-facing wall plane sits at X = -8.10
const bldgGroup = new THREE.Group();
bldgGroup.add(wallMesh);

const col = createWorldCollider();
col.setGroundMesh(gMesh);
col.setBuildingsMesh(bldgGroup);

const playerAnchor = new THREE.Vector3(-7.68, 1.54, 0.0); // 0.42m from wall plane X=-8.10
for (let i = 0; i < 16; i++) {
  const yaw = (i / 16) * Math.PI * 2;
  const pitch = -0.14;
  const rightX = Math.cos(yaw);
  const rightZ = -Math.sin(yaw);
  const pivot = new THREE.Vector3(playerAnchor.x + rightX * 0.36, playerAnchor.y, playerAnchor.z + rightZ * 0.36);
  const horiz = Math.cos(pitch) * 3.6;
  const desired = new THREE.Vector3(
    pivot.x + Math.sin(yaw) * horiz,
    pivot.y - Math.sin(pitch) * 3.6 + 0.35,
    pivot.z + Math.cos(yaw) * horiz,
  );
  const safe = col.clampCamera(pivot, desired, 0.28, playerAnchor);
  if (safe.x <= -8.08) {
    throw new Error(`camera clipped behind wall at yaw=${yaw.toFixed(2)}: safe.x=${safe.x.toFixed(3)}`);
  }
}
console.log('COLLISION_REAL_THREE_OK');
"""
    )
    assert "COLLISION_REAL_THREE_OK" in out


def test_traffic_yielding_resume_and_wrap_anti_stacking_with_real_three() -> None:
    out = _run_game_node_esm(
        """
import * as THREE from 'three';
globalThis.document = {
  createElement: () => ({
    width: 64,
    height: 64,
    getContext: () => ({
      createRadialGradient: () => ({ addColorStop() {} }),
      fillRect() {},
    }),
  }),
};
import { createTrafficSystem } from './actors.js';

const scene = new THREE.Scene();
const traffic = createTrafficSystem(scene, () => 0.14);

// Scenario from peer review Finding B: player stands in Southbound lane at (-3.0, -18.5) for 16 simulated seconds
const playerInLane = { x: -3.0, y: 0.14, z: -18.5 };
const dt = 0.05;
for (let step = 0; step < 320; step++) {
  traffic.update(dt, playerInLane);
  const sb = traffic.getCarsState().filter((c) => c.dir === 1);
  // Southbound cars must NEVER overlap each other anywhere on the 54m loop (including across +/-27m seam)
  const rawGap = Math.abs(sb[0].z - sb[1].z);
  const loopGap = Math.min(rawGap, 54.0 - rawGap);
  if (loopGap < 5.0) {
    throw new Error(`cars overlapped at step ${step}: gap=${loopGap.toFixed(2)}m, state=${JSON.stringify(sb)}`);
  }
  // Neither car may hit the player at z = -18.5
  for (const c of sb) {
    if (Math.abs(c.z - playerInLane.z) < 2.0 && c.speed > 0.2) {
      throw new Error(`car hit player at step ${step}: ${JSON.stringify(c)}`);
    }
  }
}

// Verify at least one southbound car came to a full yielding stop before the player
const stoppedBefore = traffic.getCarsState().filter((c) => c.dir === 1 && c.braking && c.speed < 0.05);
if (stoppedBefore.length === 0) {
  throw new Error('expected at least one car to stop and yield: ' + JSON.stringify(traffic.getCarsState()));
}

// Move player safely back onto sidewalk -> stopped cars must resume cruising
const playerOnSidewalk = { x: -6.5, y: 0.18, z: -18.5 };
for (let step = 0; step < 80; step++) {
  traffic.update(dt, playerOnSidewalk);
}
const resumed = traffic.getCarsState().filter((c) => c.dir === 1 && c.speed > 2.0);
if (resumed.length === 0) {
  throw new Error('cars failed to resume after player cleared lane: ' + JSON.stringify(traffic.getCarsState()));
}
console.log('TRAFFIC_REAL_THREE_OK');
"""
    )
    assert "TRAFFIC_REAL_THREE_OK" in out


def test_serve_game_routes_mime_types_and_confinement(tmp_path: Path) -> None:
    py_compile.compile(str(ROOT / "lab" / "serve_game.py"), doraise=True)
    sq_dir = tmp_path / "square"
    sq_dir.mkdir()
    (sq_dir / "vilnius_50m_pbr.glb").write_bytes(b"glTF\x02\x00\x00\x00")
    vend_dir = tmp_path / "vendor"
    vend_dir.mkdir()
    (vend_dir / "ok.js").write_text("export const x = 1;\n", encoding="utf-8")
    # Real secret file sitting directly above square/ and vendor/ to prove traversal is genuinely blocked
    (tmp_path / "secret.txt").write_text("do-not-serve", encoding="utf-8")

    handler_cls = serve_game.make_game_handler(
        game_dir=GAME_DIR,
        vendor_dir=vend_dir,
        square_dir=sq_dir,
    )
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        base = f"http://127.0.0.1:{port}"
        with urllib.request.urlopen(f"{base}/", timeout=5) as r:
            assert r.status == 200
            assert "text/html" in r.headers.get("Content-Type", "")
            assert "Vilniaus g." in r.read().decode("utf-8")

        for mod in ("vilnius_walk.js", "collision.js", "actors.js"):
            with urllib.request.urlopen(f"{base}/{mod}", timeout=5) as r:
                assert r.status == 200
                assert "javascript" in r.headers.get("Content-Type", "").lower()

        with urllib.request.urlopen(f"{base}/vendor/ok.js", timeout=5) as r:
            assert r.status == 200
            assert "javascript" in r.headers.get("Content-Type", "").lower()

        with urllib.request.urlopen(f"{base}/square/vilnius_50m_pbr.glb", timeout=5) as r:
            assert r.status == 200
            assert r.headers.get("Content-Type", "") == "model/gltf-binary"

        # Both percent-encoded and raw parent traversals on /square/ and /vendor/ must fail closed (404)
        for bad_path in (
            "/square/%2e%2e/secret.txt",
            "/square/../secret.txt",
            "/vendor/%2e%2e/secret.txt",
            "/vendor/../secret.txt",
        ):
            with pytest.raises(urllib.error.HTTPError) as exc:
                urllib.request.urlopen(f"{base}{bad_path}", timeout=5)
            assert exc.value.code == 404, f"expected 404 for {bad_path}, got {exc.value.code}"
    finally:
        server.shutdown()
        server.server_close()


def test_pages_stage_includes_walk_subpath_for_pbr_release_and_skips_v1(tmp_path: Path) -> None:
    import laspy
    import numpy as np
    from PIL import Image

    sq_dir = tmp_path / "square_50m"
    exp_dir = tmp_path / "experiments"
    (sq_dir / "pbr").mkdir(parents=True)
    (exp_dir / "exp5_default_50m").mkdir(parents=True)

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
    (sq_dir / "vilnius_50m_pbr.glb").write_bytes(b"glTF\x02\x00\x00\x00" + b"PBR!" * 32)
    (sq_dir / "pbr" / "pbr_lights.json").write_text(json.dumps({"lights": []}), encoding="utf-8")

    cloud = spz_io.SpzCloud(
        version=3,
        num_points=2,
        sh_degree=0,
        fractional_bits=12,
        antialiased=True,
        positions=np.array([[-7.9, 0.78, 16.4], [0.0, 1.5, -10.0]], dtype=np.float32),
        scales_log=np.full((2, 3), -4.0, dtype=np.float32),
        rotations_xyzw=np.array([[0, 0, 0, 1]] * 2, dtype=np.float32),
        alphas=np.array([0.9, 0.9], dtype=np.float32),
        sh0=np.zeros((2, 3), dtype=np.float32),
        rgb=np.full((2, 3), 0.5, dtype=np.float32),
        sh_rest=None,
    )
    spz_io.save_spz_v3(exp_dir / "exp5_default_50m" / "model.spz", cloud)
    (exp_dir / "exp5_default_50m" / "metrics.json").write_text(json.dumps({"id": "exp5_default_50m"}), encoding="utf-8")

    # 1. With PBR release (lab-50m-v2): stage_static_site automatically stages /walk/ with parent-relative vendor & static flag
    rel_v2 = tmp_path / "rel_v2"
    cat_v2 = tmp_path / "cat_v2.json"
    pages_site.pack_release_bundle(
        square_config_path=ROOT / "config" / "square_50m.json",
        square_dir=sq_dir,
        experiments_dir=exp_dir,
        out_release_dir=rel_v2,
        out_catalog_path=cat_v2,
        release_tag="lab-50m-v2",
        curated_experiments=(("exp5_default_50m", "Champion"),),
        default_exp="exp5_default_50m",
        baseline_exp="exp5_default_50m",
        cached_ccby_ortho_png=ortho_png,
        include_pbr=True,
    )
    site_v2 = tmp_path / "site_v2"
    summary_v2 = pages_site.stage_static_site(
        viewer_dir=ROOT / "viewer",
        catalog_path=cat_v2,
        out_dir=site_v2,
        local_assets_dir=rel_v2,
    )
    assert summary_v2["walk_staged"] is True
    walk_html = (site_v2 / "walk" / "index.html").read_text(encoding="utf-8")
    assert pages_site.GAME_STATIC_META_TRUE in walk_html
    assert pages_site.GAME_STATIC_META_FALSE not in walk_html
    m = re.search(r'<script\s+type="importmap">([\s\S]*?)</script>', walk_html)
    assert m is not None
    imports = json.loads(m.group(1))["imports"]
    for target in imports.values():
        assert target.startswith("../vendor/")
        assert (site_v2 / "walk" / target).resolve().exists()
    for js_name in pages_site.GAME_REQUIRED_JS:
        assert (site_v2 / "walk" / js_name).is_file()

    # 2. Without PBR release (lab-50m-v1): auto-staging skips /walk/, while explicit game_dir fails closed
    rel_v1 = tmp_path / "rel_v1"
    cat_v1 = tmp_path / "cat_v1.json"
    pages_site.pack_release_bundle(
        square_config_path=ROOT / "config" / "square_50m.json",
        square_dir=sq_dir,
        experiments_dir=exp_dir,
        out_release_dir=rel_v1,
        out_catalog_path=cat_v1,
        release_tag="lab-50m-v1",
        curated_experiments=(("exp5_default_50m", "Champion"),),
        default_exp="exp5_default_50m",
        baseline_exp="exp5_default_50m",
        cached_ccby_ortho_png=ortho_png,
        include_pbr=False,
    )
    site_v1 = tmp_path / "site_v1"
    summary_v1 = pages_site.stage_static_site(
        viewer_dir=ROOT / "viewer",
        catalog_path=cat_v1,
        out_dir=site_v1,
        local_assets_dir=rel_v1,
    )
    assert summary_v1["walk_staged"] is False
    assert not (site_v1 / "walk").exists()

    with pytest.raises(FileNotFoundError, match="vilnius_50m_pbr.glb"):
        pages_site.stage_static_site(
            viewer_dir=ROOT / "viewer",
            catalog_path=cat_v1,
            out_dir=tmp_path / "site_v1_fail",
            local_assets_dir=rel_v1,
            game_dir=GAME_DIR,
        )
