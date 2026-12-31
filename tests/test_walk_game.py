"""Offline unit tests for the unified 50m Vilniaus g. PBR Street-Walk App (collision, traffic, server)."""
from __future__ import annotations

import json
import py_compile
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

from lab import serve_lab

VIEWER_DIR = ROOT / "viewer"
VENDOR_DIR = VIEWER_DIR / "vendor"


def _run_viewer_node_esm(js_script: str) -> str:
    """Run an ES module test in Node using the REAL vendored Three.js + addons + real viewer/*.js modules."""
    import shutil

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        # Expose vendored three-0.188.0 as a real Node ESM package so both viewer/*.js and three/addons/* resolve natively
        three_pkg = tmp / "node_modules" / "three"
        shutil.copytree(VENDOR_DIR / "three-0.188.0", three_pkg)
        (three_pkg / "package.json").write_text(
            json.dumps(
                {
                    "name": "three",
                    "version": "0.188.0",
                    "type": "module",
                    "exports": {
                        ".": "./three.module.js",
                        "./addons/*": "./addons/*",
                    },
                }
            ),
            encoding="utf-8",
        )
        for src_file in VIEWER_DIR.glob("*.js"):
            shutil.copy2(src_file, tmp / src_file.name)
        runner = tmp / "run_test.mjs"
        runner.write_text(js_script, encoding="utf-8")
        res = subprocess.run(["node", str(runner)], capture_output=True, text=True, check=False)
        assert res.returncode == 0, f"Node ESM test failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        return res.stdout


def test_collision_wall_heightfield_and_360_camera_anticlip_with_real_three() -> None:
    out = _run_viewer_node_esm(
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

// 3. Real Three.js sloped ground heightfield with a missing hole filled from nearest valid neighbor
const pts = [];
for (let gz = -2; gz <= 2; gz++) {
  for (let gx = -2; gx <= 2; gx++) {
    if (gx === 2 && gz === 2) continue;
    const x = gx * 0.5;
    const z = gz * 0.5;
    const y = 1.0 + 0.4 * z;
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
const yHole = hf.sample(1.0, 1.0);
if (yHole < 1.18) throw new Error('missing cell fell back to global mean instead of nearest neighbor: ' + yHole);

// 4. Real Three.js 360-degree near-plane clearance + moving-corner interpolation anti-clip test
const wallGeo = new THREE.BoxGeometry(5.9, 12.0, 40.0);
const wallMesh = new THREE.Mesh(wallGeo, new THREE.MeshBasicMaterial({ side: THREE.DoubleSide }));
wallMesh.position.set(-11.05, 6.0, 0.0);
const bldgGroup = new THREE.Group();
bldgGroup.add(wallMesh);

const col = createWorldCollider();
col.setGroundMesh(gMesh);
col.setBuildingsMesh(bldgGroup);

const nearHalfW = Math.tan(THREE.MathUtils.degToRad(58 / 2)) * 0.08 * (16 / 9);
const playerAnchor = new THREE.Vector3(-7.68, 1.54, 0.0);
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
  if (safe.x < -8.10 + nearHalfW + 0.05) {
    throw new Error(`grazing/near-plane violation at yaw=${yaw.toFixed(2)}: safe.x=${safe.x.toFixed(3)}`);
  }
}

const yawCorner = -Math.PI / 2;
const pitchCorner = -0.14;
const rightX_c = Math.cos(yawCorner);
const rightZ_c = -Math.sin(yawCorner);
const makeCamTargets = (z) => {
  const anc = new THREE.Vector3(-7.68, 1.54, z);
  const piv = new THREE.Vector3(anc.x + rightX_c * 0.36, anc.y, anc.z + rightZ_c * 0.36);
  const h = Math.cos(pitchCorner) * 3.6;
  const des = new THREE.Vector3(piv.x + Math.sin(yawCorner) * h, piv.y - Math.sin(pitchCorner) * 3.6 + 0.35, piv.z + Math.cos(yawCorner) * h);
  return { anc, piv, des };
};
const t0 = makeCamTargets(-20.48);
const camPos = col.clampCamera(t0.piv, t0.des, 0.28, t0.anc).clone();
for (const nextZ of [-20.24, -20.0, -19.76, -19.52]) {
  const tk = makeCamTargets(nextZ);
  camPos.lerp(tk.des, Math.min(1, 0.05 * 16));
  camPos.copy(col.clampCamera(tk.piv, camPos, 0.28, tk.anc));
  if (camPos.x < -8.10 && camPos.z > -20.0 && camPos.z < 20.0) {
    throw new Error(`rendered camera interpolated inside building at z=${nextZ}: ${JSON.stringify(camPos)}`);
  }
}
console.log('COLLISION_REAL_THREE_OK');
"""
    )
    assert "COLLISION_REAL_THREE_OK" in out


def test_traffic_yielding_resume_and_wrap_anti_stacking_with_real_three() -> None:
    out = _run_viewer_node_esm(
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

const playerInLane = { x: -3.0, y: 0.14, z: -18.5 };
const dt = 0.05;
for (let step = 0; step < 320; step++) {
  traffic.update(dt, playerInLane);
  const sb = traffic.getCarsState().filter((c) => c.dir === 1);
  const rawGap = Math.abs(sb[0].z - sb[1].z);
  const loopGap = Math.min(rawGap, 54.0 - rawGap);
  if (loopGap < 5.0) {
    throw new Error(`cars overlapped at step ${step}: gap=${loopGap.toFixed(2)}m, state=${JSON.stringify(sb)}`);
  }
  for (const c of sb) {
    if (Math.abs(c.z - playerInLane.z) < 2.0 && c.speed > 0.2) {
      throw new Error(`car hit player at step ${step}: ${JSON.stringify(c)}`);
    }
  }
}

const stoppedIndices = traffic.getCarsState()
  .map((c, idx) => ({ c, idx }))
  .filter(({ c }) => c.dir === 1 && c.braking && c.speed < 0.05)
  .map(({ idx }) => idx);
if (stoppedIndices.length === 0) {
  throw new Error('expected at least one car to stop and yield: ' + JSON.stringify(traffic.getCarsState()));
}

const playerOnSidewalk = { x: -6.5, y: 0.18, z: -18.5 };
for (let step = 0; step < 80; step++) {
  traffic.update(dt, playerOnSidewalk);
}
const afterState = traffic.getCarsState();
if (!stoppedIndices.some((idx) => afterState[idx].speed > 2.0)) {
  throw new Error('yielding car failed to resume: ' + JSON.stringify(afterState));
}

// Northbound loop boundary regression at 60 Hz
const trafficB1 = createTrafficSystem(new THREE.Scene(), () => 0.14);
const playerBoundary = { x: 1.1, y: 0.14, z: 23.58 };
const dt60 = 1 / 60;
const minRequiredCircleDist = 0.95 + 0.42;
let nbYielded = false;
for (let step = 0; step < 1200; step++) {
  trafficB1.update(dt60, playerBoundary);
  for (const obs of trafficB1.getObstacles()) {
    const d = Math.hypot(obs.x - playerBoundary.x, obs.z - playerBoundary.z);
    if (d < minRequiredCircleDist) {
      throw new Error(`wrapping car penetrated player at boundary step ${step}: dist=${d.toFixed(3)}m`);
    }
  }
  const nb = trafficB1.getCarsState().find((c) => c.dir === -1);
  if (nb && nb.braking && nb.speed < 0.05) nbYielded = true;
}
if (!nbYielded) throw new Error('expected northbound car to brake & yield before boundary player');
for (let step = 0; step < 180; step++) {
  trafficB1.update(dt60, { x: 4.5, y: 0.18, z: 23.58 });
}
const nbAfter = trafficB1.getCarsState().find((c) => c.dir === -1);
if (!nbAfter || nbAfter.speed < 2.0) throw new Error('northbound car failed to resume after boundary clear');
console.log('TRAFFIC_REAL_THREE_OK');
"""
    )
    assert "TRAFFIC_REAL_THREE_OK" in out


def test_free_orbit_null_player_updates_pedestrians_and_traffic_cleanly() -> None:
    """B1 regression: Free Orbit with Ambient On passes null playerPos to peds.update and traffic.update."""
    out = _run_viewer_node_esm(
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
import { createPedestrianSystem, createTrafficSystem } from './actors.js';

const scene = new THREE.Scene();
const peds = createPedestrianSystem(scene, () => 0.14);
const traffic = createTrafficSystem(scene, () => 0.14);

const pedsBefore = peds.getObstacles().map((o) => ({ x: o.x, z: o.z }));
const carsBefore = traffic.getCarsState().map((c) => ({ x: c.x, z: c.z }));

for (let step = 0; step < 60; step++) {
  peds.update(0.05, null);
  traffic.update(0.05, null);
}

const pedsAfter = peds.getObstacles();
const carsAfter = traffic.getCarsState();
if (pedsAfter.length !== pedsBefore.length || carsAfter.length !== carsBefore.length) {
  throw new Error('actor count changed unexpectedly');
}
for (const p of pedsAfter) {
  if (!Number.isFinite(p.x) || !Number.isFinite(p.z)) throw new Error('non-finite pedestrian position');
}
for (const c of carsAfter) {
  if (!Number.isFinite(c.x) || !Number.isFinite(c.z) || !Number.isFinite(c.speed)) {
    throw new Error('non-finite car state');
  }
}
const pedsMoved = pedsAfter.some((p, i) => Math.abs(p.z - pedsBefore[i].z) > 0.5);
const carsMoved = carsAfter.some((c, i) => Math.abs(c.z - carsBefore[i].z) > 2.0);
if (!pedsMoved || !carsMoved) {
  throw new Error(`actors failed to advance with null playerPos: pedsMoved=${pedsMoved}, carsMoved=${carsMoved}`);
}
console.log('FREE_ORBIT_NULL_PLAYER_OK');
"""
    )
    assert "FREE_ORBIT_NULL_PLAYER_OK" in out


def test_b4_gltf_loader_tangent_free_normal_scale_handedness_preserved() -> None:
    """B4 regression: GLTFLoader negates normalScale.y on tangent-free glTF meshes; scaleFacadeNormalMap preserves sign."""
    out = _run_viewer_node_esm(
        """
import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { scaleFacadeNormalMap } from './vilnius_walk.js';

// Build a minimal valid glTF 2.0 JSON with a tangent-free triangle mesh + normalTexture (scale 0.95)
const pos = new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]);
const nrm = new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1]);
const uv = new Float32Array([0, 0, 1, 0, 0, 1]);
const bin = new Uint8Array(pos.byteLength + nrm.byteLength + uv.byteLength);
bin.set(new Uint8Array(pos.buffer), 0);
bin.set(new Uint8Array(nrm.buffer), pos.byteLength);
bin.set(new Uint8Array(uv.buffer), pos.byteLength + nrm.byteLength);
const binB64 = Buffer.from(bin).toString('base64');
// 1x1 neutral normal PNG (128,128,255)
const pngB64 = 'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGNg+M8AAAICAQB7CYF4AAAAAElFTkSuQmCC';

const gltfJson = {
  asset: { version: '2.0' },
  scene: 0,
  scenes: [{ nodes: [0] }],
  nodes: [{ mesh: 0 }],
  meshes: [{ primitives: [{ attributes: { POSITION: 0, NORMAL: 1, TEXCOORD_0: 2 }, material: 0 }] }],
  materials: [{ name: 'pbr_facade_1_west_pinavija', normalTexture: { index: 0, scale: 0.95 } }],
  textures: [{ source: 0 }],
  images: [{ uri: 'data:image/png;base64,' + pngB64 }],
  buffers: [{ uri: 'data:application/octet-stream;base64,' + binB64, byteLength: bin.byteLength }],
  bufferViews: [
    { buffer: 0, byteOffset: 0, byteLength: 36 },
    { buffer: 0, byteOffset: 36, byteLength: 36 },
    { buffer: 0, byteOffset: 72, byteLength: 24 },
  ],
  accessors: [
    { bufferView: 0, componentType: 5126, count: 3, type: 'VEC3', min: [0, 0, 0], max: [1, 1, 0] },
    { bufferView: 1, componentType: 5126, count: 3, type: 'VEC3' },
    { bufferView: 2, componentType: 5126, count: 3, type: 'VEC2' },
  ],
};

// Stub browser globals minimally so real GLTFLoader.parse() runs in headless Node
const origCreateImageBitmap = globalThis.createImageBitmap;
const origSelf = globalThis.self;
const origProgressEvent = globalThis.ProgressEvent;
globalThis.self = globalThis;
globalThis.ProgressEvent = class ProgressEvent { constructor(type, init) { Object.assign(this, { type }, init); } };
globalThis.createImageBitmap = async () => ({ width: 1, height: 1, close() {} });
try {
  const loader = new GLTFLoader();
  const gltf = await new Promise((resolve, reject) => loader.parse(JSON.stringify(gltfJson), '', resolve, reject));
  let mat = null;
  gltf.scene.traverse((o) => { if (o.isMesh) mat = o.material; });
  if (!mat || !mat.normalMap) throw new Error('expected loaded normalMap material');
  // Verify GLTFLoader established negative Y handedness for tangent-free derivative-tangent mesh
  if (!(mat.normalScale.x > 0 && mat.normalScale.y < 0)) {
    throw new Error(`expected GLTFLoader (+x, -y) normalScale, got (${mat.normalScale.x}, ${mat.normalScale.y})`);
  }
  const beforeX = mat.normalScale.x;
  const beforeY = mat.normalScale.y;
  scaleFacadeNormalMap(mat, 1.2);
  if (Math.abs(mat.normalScale.x - beforeX * 1.2) > 1e-5 || Math.abs(mat.normalScale.y - beforeY * 1.2) > 1e-5) {
    throw new Error(`scaleFacadeNormalMap corrupted scale: (${mat.normalScale.x}, ${mat.normalScale.y})`);
  }
  if (!(mat.normalScale.x > 0 && mat.normalScale.y < 0)) {
    throw new Error(`scaleFacadeNormalMap flipped sign: (${mat.normalScale.x}, ${mat.normalScale.y})`);
  }
  console.log(`NORMAL_HANDEDNESS_OK before=(${beforeX.toFixed(2)},${beforeY.toFixed(2)}) after=(${mat.normalScale.x.toFixed(2)},${mat.normalScale.y.toFixed(2)})`);
} finally {
  globalThis.createImageBitmap = origCreateImageBitmap;
  globalThis.self = origSelf;
  globalThis.ProgressEvent = origProgressEvent;
}
"""
    )
    assert "NORMAL_HANDEDNESS_OK" in out


def test_planter_box_colliders_and_curbside_pedestrian_avoidance_with_real_three() -> None:
    """Verify 10 planter AABB extraction, player box-sliding/anti-tunneling, and zero pedestrian planter clipping."""
    out = _run_viewer_node_esm(
        """
import * as THREE from 'three';
globalThis.document = {
  createElement: () => ({
    width: 64,
    height: 64,
    getContext: () => ({
      createRadialGradient: () => ({ addColorStop() {} }),
      createLinearGradient: () => ({ addColorStop() {} }),
      fillRect() {},
    }),
  }),
};
import {
  extractBoxObstaclesFromObject3D,
  createWorldCollider,
} from './collision.js';
import {
  createPedestrianSystem,
  createTrafficSystem,
  createWinterPerson,
  animateWinterPerson,
} from './actors.js';

// 1. Build a scene containing all 10 canonical planter_rim_0..9 boxes matching lab/blender_build_pbr.py
const spots = [
  [-7.35, -22.2], [-7.35, -16.8], [-7.35, -11.2], [-7.45, 4.8],
  [-7.45, 12.6], [-7.45, 17.2], [-7.45, 22.8],
  [4.85, -13.0], [4.85, -2.5], [4.85, 9.2],
];
const pbrMock = new THREE.Group();
const rimGeo = new THREE.BoxGeometry(0.58, 0.03, 0.58);
const rimMat = new THREE.MeshBasicMaterial();
spots.forEach(([px, pz], idx) => {
  const m = new THREE.Mesh(rimGeo, rimMat);
  m.name = `planter_rim_${idx}`;
  m.position.set(px, 0.55, pz);
  pbrMock.add(m);
});

const boxes = extractBoxObstaclesFromObject3D(pbrMock);
if (boxes.length !== 10) throw new Error(`expected 10 planter boxes, got ${boxes.length}`);
if (Math.abs(boxes[0].minX - (-7.64)) > 1e-3 || Math.abs(boxes[0].maxX - (-7.06)) > 1e-3) {
  throw new Error('wrong planter_rim_0 X bounds: ' + JSON.stringify(boxes[0]));
}

// 2. Player collision against planter AABB (direct center recovery, side push-out, and swept anti-tunneling)
const col = createWorldCollider();
col.setStaticBoxes(boxes);
if (col.getStats().staticBoxCount !== 10) throw new Error('staticBoxCount mismatch');

const rDirect = col.resolvePlayer(-7.35, -16.8, 0.42);
if (!rDirect.hitObstacle) throw new Error('expected hitObstacle on direct planter center');
const dx0 = Math.max(boxes[1].minX - rDirect.x, 0, rDirect.x - boxes[1].maxX);
const dz0 = Math.max(boxes[1].minZ - rDirect.z, 0, rDirect.z - boxes[1].maxZ);
if (Math.hypot(dx0, dz0) < 0.415) throw new Error('player remained inside planter AABB: ' + JSON.stringify(rDirect));

// Swept move straight through planter_rim_7 at (4.85, -13.0) must stop cleanly outside
const rSweep = col.resolvePlayer(4.85, -11.5, 0.42, [], 4.85, -14.5);
if (!rSweep.hitObstacle || rSweep.z > boxes[7].minZ - 0.41) {
  throw new Error('swept move tunneled through East planter: ' + JSON.stringify(rSweep));
}

// 3. Upgraded articulated winter person knee/elbow animation & smooth curb-side pedestrian planter avoidance
const walker = createWinterPerson({ hatStyle: 'cap', coatStyle: 'parka', hasBag: true, hasCoffee: false });
for (let i = 0; i < 20; i++) animateWinterPerson(walker, 0.05, 2.2);
if (!Number.isFinite(walker.leftLeg.knee.rotation.x) || walker.leftLeg.knee.rotation.x < 0.02) {
  throw new Error('expected articulated knee bend on walking stride');
}

const scene = new THREE.Scene();
const peds = createPedestrianSystem(scene, () => 0.14, boxes);
let westPasses = 0;
let eastPasses = 0;
for (let step = 0; step < 300; step++) {
  peds.update(0.05, null);
  const st = peds.getPedestriansState();
  for (const p of st) {
    for (const b of boxes) {
      const cx = Math.max(b.minX, Math.min(b.maxX, p.x));
      const cz = Math.max(b.minZ, Math.min(b.maxZ, p.z));
      const dist = Math.hypot(p.x - cx, p.z - cz);
      if (dist < 0.28) {
        throw new Error(`pedestrian clipped planter ${b.id} at step ${step}: dist=${dist.toFixed(3)}m`);
      }
    }
  }
  // Verify opposing same-sidewalk walkers diverge & maintain >= 0.60m center separation when passing
  for (let i = 0; i < st.length; i++) {
    for (let j = i + 1; j < st.length; j++) {
      if (st[i].isWest !== st[j].isWest || st[i].dir === st[j].dir) continue;
      if (Math.abs(st[i].z - st[j].z) < 0.45) {
        if (st[i].isWest) westPasses++;
        else eastPasses++;
        const sep = Math.hypot(st[i].x - st[j].x, st[i].z - st[j].z);
        if (sep < 0.60) {
          throw new Error(`opposing walkers interpenetrated on ${st[i].isWest ? 'West' : 'East'} at step ${step}: sep=${sep.toFixed(3)}m (${JSON.stringify(st[i])} vs ${JSON.stringify(st[j])})`);
        }
      }
    }
  }
}
if (westPasses === 0 || eastPasses === 0) {
  throw new Error(`expected opposing passes on both sidewalks (west=${westPasses}, east=${eastPasses})`);
}

// Verify planter steering & hard push-out even when a player pushes a pedestrian toward an encroaching planter box
const wideBox = [{ id: 'planter_wide', minX: -7.5, maxX: -6.55, minZ: -17.2, maxZ: -16.4, cx: -7.025, cz: -16.8 }];
const pedsPush = createPedestrianSystem(new THREE.Scene(), () => 0.14, wideBox);
for (let step = 0; step < 60; step++) {
  pedsPush.update(0.05, { x: -5.9, y: 0.18, z: -16.8 });
  for (const p of pedsPush.getPedestriansState()) {
    const cx = Math.max(wideBox[0].minX, Math.min(wideBox[0].maxX, p.x));
    const cz = Math.max(wideBox[0].minZ, Math.min(wideBox[0].maxZ, p.z));
    if (Math.hypot(p.x - cx, p.z - cz) < 0.29) {
      throw new Error(`player-pushed pedestrian clipped wide planter box at step ${step}: ${JSON.stringify(p)}`);
    }
  }
}

// 4. Upgraded Old Town cars: reflective MeshPhysicalMaterial glass, clearcoat paint, and night volumetric headlight cones
const traffic = createTrafficSystem(scene, () => 0.14);
let physicalCount = 0;
let additiveConeCount = 0;
traffic.group.traverse((o) => {
  if (!o.isMesh || !o.material) return;
  if (o.material.isMeshPhysicalMaterial) physicalCount++;
  if (o.material.blending === THREE.AdditiveBlending) {
    additiveConeCount++;
    if (!o.userData?.noShadow) throw new Error('additive headlight effect must opt out of shadow casting');
  }
});
if (physicalCount < 6) throw new Error(`expected physical paint + glass meshes across 3 cars, got ${physicalCount}`);
if (additiveConeCount < 9) throw new Error(`expected 2 headlight cones + 1 pool per car (>=9), got ${additiveConeCount}`);

traffic.setNightMode(false);
let visibleConesDay = 0;
traffic.group.traverse((o) => { if (o.isMesh && o.material?.blending === THREE.AdditiveBlending && o.parent?.visible) visibleConesDay++; });
if (visibleConesDay !== 0) throw new Error('headlight cones should be hidden in Day mode');

traffic.setNightMode(true);
let visibleConesNight = 0;
traffic.group.traverse((o) => { if (o.isMesh && o.material?.blending === THREE.AdditiveBlending && o.parent?.visible) visibleConesNight++; });
if (visibleConesNight < 9) throw new Error('headlight cones should be visible in Night mode');

console.log(`PLANTERS_AND_ACTORS_OK boxes=${boxes.length} physical=${physicalCount} cones=${additiveConeCount}`);
"""
    )
    assert "PLANTERS_AND_ACTORS_OK" in out


def test_arch23_walkin_portal_carving_tunnel_courtyard_and_camera_with_real_three() -> None:
    """Verify #23 portal extraction, street-wall carving, walking into tunnel & courtyard, and 3rd-person camera glide."""
    out = _run_viewer_node_esm(
        """
import * as THREE from 'three';
import {
  extractArchPortalFromObject3D,
  carveWallPortalOpening,
  createWorldCollider,
} from './collision.js';

// 1. Build mock PBR scene with canonical arch23_* meshes matching lab/blender_build_pbr.py
const pbr = new THREE.Group();
const mat = new THREE.MeshBasicMaterial();
const addBox = (name, cx, cy, cz, sx, sy, sz) => {
  const m = new THREE.Mesh(new THREE.BoxGeometry(sx, sy, sz), mat);
  m.name = name;
  m.position.set(cx, cy, cz);
  pbr.add(m);
};
const frontX = -8.33, backX = -15.13, cyBackX = -19.78, zc = 9.78, hw = 1.80, cyHw = 3.85;
addBox('arch23_wall_n', 0.5 * (frontX + backX), 2.5, zc - hw - 0.11, 6.80, 5.2, 0.22);
addBox('arch23_wall_s', 0.5 * (frontX + backX), 2.5, zc + hw + 0.11, 6.80, 5.2, 0.22);
addBox('arch23_vault', 0.5 * (frontX + backX), 5.94, zc, 6.80, 1.78, hw * 2);
addBox('arch23_courtyard_back', cyBackX - 0.12, 5.7, zc, 0.24, 11.4, cyHw * 2 + 0.48);
addBox('arch23_courtyard_wall_n', 0.5 * (backX + cyBackX), 5.7, zc - cyHw - 0.12, 4.85, 11.4, 0.24);
addBox('arch23_courtyard_wall_s', 0.5 * (backX + cyBackX), 5.7, zc + cyHw + 0.12, 4.85, 11.4, 0.24);

const portal = extractArchPortalFromObject3D(pbr);
if (!portal) throw new Error('failed to extract arch23 portal');
if (Math.abs(portal.frontX - frontX) > 1e-2 || Math.abs(portal.backX - backX) > 1e-2) {
  throw new Error('wrong portal X bounds: ' + JSON.stringify(portal));
}
if (!(portal.minZ > 8.0 && portal.maxZ < 11.55 && portal.courtyardBackX < -19.5)) {
  throw new Error('wrong portal Z/courtyard bounds: ' + JSON.stringify(portal));
}

// 2. Carve across split LoD2 front wall segments including reversed direction (az > bz)
const baseSegs = [
  { ax: -8.33, az: 10.3, bx: -8.33, bz: -2.3 },
  { ax: -8.33, az: 10.3, bx: -8.33, bz: 12.8 },
];
const carved = carveWallPortalOpening(baseSegs, portal);
if (carved.length !== 9) throw new Error(`expected 2 clipped front segs + 7 tunnel/courtyard segs = 9, got ${carved.length}`);

// Missing or degenerate arch23 meshes must return null safely
if (extractArchPortalFromObject3D(new THREE.Group()) !== null) {
  throw new Error('expected null portal when arch23 meshes are missing');
}
const degPbr = new THREE.Group();
const addDeg = (name, cx, cy, cz, sx, sy, sz) => {
  const m = new THREE.Mesh(new THREE.BoxGeometry(sx, sy, sz), mat);
  m.name = name;
  m.position.set(cx, cy, cz);
  degPbr.add(m);
};
addDeg('arch23_wall_n', -10, 2, 9.7, 0.5, 4, 0.2);
addDeg('arch23_wall_s', -10, 2, 9.9, 0.5, 4, 0.2);
addDeg('arch23_courtyard_back', -10.5, 2, 9.8, 0.2, 4, 1.0);
addDeg('arch23_courtyard_wall_n', -10.2, 2, 9.5, 0.5, 4, 0.2);
addDeg('arch23_courtyard_wall_s', -10.2, 2, 10.1, 0.5, 4, 0.2);
if (extractArchPortalFromObject3D(degPbr) !== null) {
  throw new Error('expected null portal for degenerate arch23 bounds');
}

// 3. Full Three.js collider with UNCUT LoD2 building wall at x=-8.33 + walkable arch23 portal
const bldgGroup = new THREE.Group();
const bldgMesh = new THREE.Mesh(
  new THREE.BoxGeometry(12.2, 14.0, 29.0),
  new THREE.MeshBasicMaterial({ side: THREE.DoubleSide }),
);
bldgMesh.position.set(-14.43, 7.0, 12.0); // front face at x = -8.33!
bldgGroup.add(bldgMesh);

const col = createWorldCollider();
col.setBuildingsMesh(bldgGroup);
col.setWalkablePortals([portal]);
if (col.getStats().portalCount !== 1) throw new Error('portalCount mismatch');

// 3a. Player walks straight from sidewalk (-6.5, 9.78) through #23 tunnel into courtyard (-17.5, 9.78)
const rTunnel = col.resolvePlayer(-12.0, zc, 0.42, [], -6.5, zc);
if (rTunnel.hitWall || Math.abs(rTunnel.x - (-12.0)) > 0.05) {
  throw new Error('player blocked walking into #23 tunnel: ' + JSON.stringify(rTunnel));
}
const rCourtyard = col.resolvePlayer(-17.5, zc + 2.0, 0.42, [], -12.0, zc);
if (rCourtyard.hitWall || Math.abs(rCourtyard.x - (-17.5)) > 0.05) {
  throw new Error('player blocked walking into #23 courtyard: ' + JSON.stringify(rCourtyard));
}

// 3b. Tunnel side walls & rear courtyard back wall still stop player cleanly
const rSide = col.resolvePlayer(-12.0, zc + 2.5, 0.42, [], -12.0, zc);
if (!rSide.hitWall || rSide.z > portal.maxZ - 0.40) {
  throw new Error('player escaped tunnel South wall: ' + JSON.stringify(rSide));
}
const rBack = col.resolvePlayer(-21.5, zc, 0.42, [], -17.5, zc);
if (!rBack.hitWall || rBack.x < portal.courtyardBackX + 0.40) {
  throw new Error('player passed through rear courtyard back wall: ' + JSON.stringify(rBack));
}
// Street wall outside the archway (e.g. z=5.0) must STILL block player!
const rOutside = col.resolvePlayer(-9.5, 5.0, 0.42, [], -6.5, 5.0);
if (!rOutside.hitWall || rOutside.x < -7.95) {
  throw new Error('carved portal leaked wall outside #23 opening: ' + JSON.stringify(rOutside));
}

// 3c. 3rd-person camera glides smoothly across the uncut LoD2 threshold at x=-8.33 without snapping!
const anchor = new THREE.Vector3(-10.0, 1.54, zc);
const pivot = new THREE.Vector3(-10.0, 1.54, zc);
const desiredBehindInStreet = new THREE.Vector3(-6.4, 2.2, zc);
const camSafe = col.clampCamera(pivot, desiredBehindInStreet, 0.28, anchor);
if (camSafe.x < -6.6) {
  throw new Error(`3rd-person camera erroneously clipped uncut LoD2 wall at #23 portal: camSafe.x=${camSafe.x.toFixed(3)}`);
}
// And inside the tunnel, camera MUST still clamp before the tunnel side wall
const desiredThroughTunnelWall = new THREE.Vector3(-11.5, 2.2, zc + 3.2);
const camTunnelSide = col.clampCamera(new THREE.Vector3(-11.5, 1.54, zc), desiredThroughTunnelWall, 0.28, new THREE.Vector3(-11.5, 1.54, zc));
if (camTunnelSide.z > portal.maxZ - 0.18) {
  throw new Error(`3rd-person camera penetrated tunnel South wall: camTunnelSide.z=${camTunnelSide.z.toFixed(3)}`);
}
// Camera ray crossing the front plane ABOVE portal.maxY (solid 2nd-floor wall) must still be blocked!
const highPivot = new THREE.Vector3(-6.5, portal.maxY + 1.5, zc);
const highDesired = new THREE.Vector3(-10.5, portal.maxY + 1.5, zc);
const camHighWall = col.clampCamera(highPivot, highDesired, 0.28, highPivot);
if (camHighWall.x < -8.33 + 0.18) {
  throw new Error(`camera penetrated solid wall above portal.maxY: camHighWall.x=${camHighWall.x.toFixed(3)}`);
}

console.log(`ARCH23_PORTAL_OK frontX=${portal.frontX} backX=${portal.backX} cyBackX=${portal.courtyardBackX}`);
"""
    )
    assert "ARCH23_PORTAL_OK" in out


def test_serve_lab_unified_viewer_routes_mime_types_and_confinement(tmp_path: Path) -> None:
    py_compile.compile(str(ROOT / "lab" / "serve_lab.py"), doraise=True)
    sq_dir = tmp_path / "square"
    sq_dir.mkdir()
    (sq_dir / "vilnius_50m_pbr.glb").write_bytes(b"glTF\x02\x00\x00\x00")
    (sq_dir / "square_manifest.json").write_text(json.dumps({"square_id": "vilnius_vilniaus_g_50m"}), encoding="utf-8")
    (tmp_path / "secret.txt").write_text("do-not-serve", encoding="utf-8")

    handler_cls = serve_lab.make_lab_handler(
        viewer_dir=VIEWER_DIR,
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

        with urllib.request.urlopen(f"{base}/vendor/three-0.188.0/three.module.js", timeout=5) as r:
            assert r.status == 200
            assert "javascript" in r.headers.get("Content-Type", "").lower()

        with urllib.request.urlopen(f"{base}/square/vilnius_50m_pbr.glb", timeout=5) as r:
            assert r.status == 200
            assert r.headers.get("Content-Type", "") == "model/gltf-binary"

        # Traversal attempts and removed 3DGS endpoints must return 404
        for bad_path in (
            "/square/%2e%2e/secret.txt",
            "/square/../secret.txt",
            "/vendor/%2e%2e/secret.txt",
            "/api/experiments",
            "/experiments/exp0_50m/model.spz",
        ):
            with pytest.raises(urllib.error.HTTPError) as exc:
                urllib.request.urlopen(f"{base}{bad_path}", timeout=5)
            assert exc.value.code == 404, f"expected 404 for {bad_path}, got {exc.value.code}"
    finally:
        server.shutdown()
        server.server_close()
