/**
 * 3D geometry builders for the SIMULATED Žaliasis tiltas → Katedra tram overlay:
 *  - Twin 1.435 m standard-gauge steel rails + ballast bed + instanced sleepers
 *  - Overhead catenary poles + contact wire
 *  - Minimalist Vilnius glass-and-emerald tram stop shelters with stop signs
 *  - 3-section articulated modern Vilnius green/silver low-floor tram
 *  - Optional stylized avenue street lamps & boulevard trees (strictly outside buildings/bridge)
 *
 * All meshes live in a single toggleable `THREE.Group` marked `userData.simulated = true`
 * so the demo overlay stays cleanly separated from the measured CC BY 4.0 Open City dataset.
 */

import * as THREE from "three";
import { sampleTrackAtDistance, SIMULATED_PROPOSAL } from "./tram_route.js";
import { pointToSegmentDistanceSq2D, queryNearbyWallSegments } from "./navigation.js";

const GAUGE_HALF_M = 0.7175; // 1.435 m standard gauge
const WIRE_HEIGHT_M = 5.35;

function buildRibbonGeometry(samples, halfWidth, yOffset, lateralOffset = 0) {
  const n = samples.length;
  const positions = new Float32Array(n * 2 * 3);
  const normals = new Float32Array(n * 2 * 3);
  const uvs = new Float32Array(n * 2 * 2);
  const indices = new Uint32Array((n - 1) * 6);

  for (let i = 0; i < n; i++) {
    const p = samples[i];
    // Right vector in XZ plane: cross(tangent, +Y) = (-tz, 0, tx) normalized
    const hLen = Math.max(1e-6, Math.hypot(p.tx, p.tz));
    const rx = -p.tz / hLen;
    const rz = p.tx / hLen;

    const cx = p.x + rx * lateralOffset;
    const cy = p.y + yOffset;
    const cz = p.z + rz * lateralOffset;

    const lx = cx - rx * halfWidth;
    const lz = cz - rz * halfWidth;
    const rrx = cx + rx * halfWidth;
    const rrz = cz + rz * halfWidth;

    const v0 = i * 2;
    const v1 = v0 + 1;
    positions[v0 * 3] = lx;
    positions[v0 * 3 + 1] = cy;
    positions[v0 * 3 + 2] = lz;
    positions[v1 * 3] = rrx;
    positions[v1 * 3 + 1] = cy;
    positions[v1 * 3 + 2] = rrz;

    normals[v0 * 3 + 1] = 1;
    normals[v1 * 3 + 1] = 1;

    uvs[v0 * 2] = 0;
    uvs[v0 * 2 + 1] = p.s / 6.0;
    uvs[v1 * 2] = 1;
    uvs[v1 * 2 + 1] = p.s / 6.0;
  }

  for (let i = 0; i < n - 1; i++) {
    const a = i * 2;
    const b = a + 1;
    const c = a + 2;
    const d = a + 3;
    const k = i * 6;
    // Counter-clockwise when viewed from +Y (front-facing upward)
    indices[k] = a;
    indices[k + 1] = b;
    indices[k + 2] = c;
    indices[k + 3] = b;
    indices[k + 4] = d;
    indices[k + 5] = c;
  }

  const geom = new THREE.BufferGeometry();
  geom.setAttribute("position", new THREE.BufferAttribute(positions, 3));
  geom.setAttribute("normal", new THREE.BufferAttribute(normals, 3));
  geom.setAttribute("uv", new THREE.BufferAttribute(uvs, 2));
  geom.setIndex(new THREE.BufferAttribute(indices, 1));
  return geom;
}

function makeStopSignTexture(name, subtitle) {
  const canvas = document.createElement("canvas");
  canvas.width = 512;
  canvas.height = 160;
  const ctx = canvas.getContext("2d");

  ctx.fillStyle = "#0e2920";
  ctx.fillRect(0, 0, 512, 160);
  ctx.fillStyle = "#188f64";
  ctx.fillRect(0, 0, 112, 160);

  ctx.fillStyle = "#ffffff";
  ctx.font = "bold 54px -apple-system, BlinkMacSystemFont, sans-serif";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText("T1", 56, 68);
  ctx.font = "bold 18px -apple-system, BlinkMacSystemFont, sans-serif";
  ctx.fillStyle = "#a7f3d0";
  ctx.fillText("SIM", 56, 118);

  ctx.textAlign = "left";
  ctx.fillStyle = "#f8fafc";
  ctx.font = "bold 34px -apple-system, BlinkMacSystemFont, sans-serif";
  ctx.fillText(name, 134, 62);
  ctx.fillStyle = "#94a3b8";
  ctx.font = "500 22px -apple-system, BlinkMacSystemFont, sans-serif";
  ctx.fillText(subtitle, 134, 108);

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function makeDestinationTexture(text) {
  const canvas = document.createElement("canvas");
  canvas.width = 512;
  canvas.height = 96;
  const ctx = canvas.getContext("2d");
  ctx.fillStyle = "#0b1116";
  ctx.fillRect(0, 0, 512, 96);
  ctx.fillStyle = "#fbbf24";
  ctx.font = "bold 46px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(text, 256, 50);
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function buildStopShelter(stop) {
  const grp = new THREE.Group();
  grp.name = `sim_tram_stop_${stop.id}`;

  const hLen = Math.max(1e-6, Math.hypot(stop.tx, stop.tz));
  const rx = -stop.tz / hLen;
  const rz = stop.tx / hLen;
  const side = stop.side || 1;
  const offsetDist = 3.15 * side;

  grp.position.set(stop.x + rx * offsetDist, stop.y, stop.z + rz * offsetDist);
  grp.rotation.y = Math.atan2(stop.tx, stop.tz) + (side > 0 ? Math.PI : 0);

  const frameMat = new THREE.MeshStandardMaterial({ color: "#154734", roughness: 0.42, metalness: 0.55 });
  const glassMat = new THREE.MeshStandardMaterial({
    color: "#b7d8e8",
    roughness: 0.14,
    metalness: 0.12,
    transparent: true,
    opacity: 0.48,
  });
  const platMat = new THREE.MeshStandardMaterial({ color: "#b6b9be", roughness: 0.85, metalness: 0.04 });

  // Raised low-floor boarding platform
  const plat = new THREE.Mesh(new THREE.BoxGeometry(2.1, 0.24, 9.5), platMat);
  plat.position.set(-0.45, 0.12, 0);
  plat.receiveShadow = true;
  plat.castShadow = true;
  grp.add(plat);

  // Tactile yellow boarding edge strip
  const strip = new THREE.Mesh(
    new THREE.BoxGeometry(0.18, 0.25, 9.5),
    new THREE.MeshStandardMaterial({ color: "#eab308", roughness: 0.7 }),
  );
  strip.position.set(-1.38, 0.125, 0);
  grp.add(strip);

  // Shelter canopy + columns + glass back
  const roof = new THREE.Mesh(new THREE.BoxGeometry(1.75, 0.14, 5.4), frameMat);
  roof.position.set(0.0, 2.72, 0);
  roof.castShadow = true;
  grp.add(roof);

  const backGlass = new THREE.Mesh(new THREE.BoxGeometry(0.06, 2.2, 5.0), glassMat);
  backGlass.position.set(0.68, 1.48, 0);
  grp.add(backGlass);

  for (const dz of [-2.35, 0, 2.35]) {
    const post = new THREE.Mesh(new THREE.BoxGeometry(0.11, 2.55, 0.11), frameMat);
    post.position.set(0.68, 1.42, dz);
    post.castShadow = true;
    grp.add(post);
  }

  // Bench
  const bench = new THREE.Mesh(
    new THREE.BoxGeometry(0.45, 0.1, 2.6),
    new THREE.MeshStandardMaterial({ color: "#7c5a3c", roughness: 0.72 }),
  );
  bench.position.set(0.32, 0.65, 0);
  grp.add(bench);

  // Illuminated stop header sign (both faces readable)
  const signTex = makeStopSignTexture(stop.name, stop.subtitle);
  const signMat = new THREE.MeshStandardMaterial({
    map: signTex,
    emissive: new THREE.Color("#ffffff"),
    emissiveMap: signTex,
    emissiveIntensity: 0.32,
    roughness: 0.35,
  });
  const signBoard = new THREE.Mesh(new THREE.BoxGeometry(0.12, 0.52, 2.6), [
    signMat,
    signMat,
    frameMat,
    frameMat,
    frameMat,
    frameMat,
  ]);
  signBoard.position.set(-0.68, 2.86, 0);
  grp.add(signBoard);

  return grp;
}

/**
 * Build the simulated tram corridor infrastructure: track bed, rails, sleepers,
 * catenary poles & wire, stop shelters, and street trees/lamps along avenues.
 */
export function buildTramInfrastructureGroup(track, { sampleTerrainY, wallIndex } = {}) {
  const group = new THREE.Group();
  group.name = "simulated_tram_infrastructure";
  group.userData = { simulated: SIMULATED_PROPOSAL };

  // 1. Subtle track corridor bed (0.04 m above terrain, flush on bridge)
  const bedMat = new THREE.MeshStandardMaterial({
    color: "#52575e",
    roughness: 0.92,
    metalness: 0.04,
    side: THREE.DoubleSide,
    polygonOffset: true,
    polygonOffsetFactor: -1,
    polygonOffsetUnits: -1,
  });
  const bedMesh = new THREE.Mesh(buildRibbonGeometry(track.samples, 1.38, 0.025, 0), bedMat);
  bedMesh.receiveShadow = true;
  group.add(bedMesh);

  // 2. Twin brushed-steel 1.435 m rails (elevated steel flange + dark rail groove)
  const grooveMat = new THREE.MeshStandardMaterial({
    color: "#2a2f36",
    roughness: 0.88,
    metalness: 0.15,
    side: THREE.DoubleSide,
  });
  const railMat = new THREE.MeshStandardMaterial({
    color: "#dbe3ec",
    roughness: 0.26,
    metalness: 0.86,
    side: THREE.DoubleSide,
  });
  const leftGroove = new THREE.Mesh(buildRibbonGeometry(track.samples, 0.11, 0.06, -GAUGE_HALF_M), grooveMat);
  const rightGroove = new THREE.Mesh(buildRibbonGeometry(track.samples, 0.11, 0.06, GAUGE_HALF_M), grooveMat);
  const leftRail = new THREE.Mesh(buildRibbonGeometry(track.samples, 0.055, 0.095, -GAUGE_HALF_M), railMat);
  const rightRail = new THREE.Mesh(buildRibbonGeometry(track.samples, 0.055, 0.095, GAUGE_HALF_M), railMat);
  group.add(leftGroove, rightGroove, leftRail, rightRail);

  // 3. Instanced sleepers every 1.4 m (off-bridge)
  const sleeperSpacing = 1.4;
  const sleeperPositions = [];
  for (let s = 2; s < track.totalLengthM - 2; s += sleeperSpacing) {
    const p = sampleTrackAtDistance(track, s);
    if (!p.isBridge) sleeperPositions.push(p);
  }
  const sleeperGeom = new THREE.BoxGeometry(2.15, 0.06, 0.22);
  const sleeperMat = new THREE.MeshStandardMaterial({ color: "#707478", roughness: 0.9, metalness: 0.05 });
  const sleepers = new THREE.InstancedMesh(sleeperGeom, sleeperMat, sleeperPositions.length);
  sleepers.receiveShadow = true;
  const dummy = new THREE.Object3D();
  for (let i = 0; i < sleeperPositions.length; i++) {
    const p = sleeperPositions[i];
    dummy.position.set(p.x, p.y + 0.04, p.z);
    dummy.rotation.set(0, p.headingRad, 0);
    dummy.updateMatrix();
    sleepers.setMatrixAt(i, dummy.matrix);
  }
  sleepers.instanceMatrix.needsUpdate = true;
  group.add(sleepers);

  // 4. Overhead catenary poles (every 34 m) + cantilever arms + contact wire
  const poleSpacing = 34.0;
  const poleMats = new THREE.MeshStandardMaterial({ color: "#1d4b3a", roughness: 0.45, metalness: 0.55 });
  const poleSamples = [];
  for (let s = 12; s < track.totalLengthM - 10; s += poleSpacing) {
    poleSamples.push(sampleTrackAtDistance(track, s));
  }

  const mastGeom = new THREE.CylinderGeometry(0.09, 0.13, 6.2, 8);
  const armGeom = new THREE.BoxGeometry(3.2, 0.08, 0.08);
  const masts = new THREE.InstancedMesh(mastGeom, poleMats, poleSamples.length);
  const arms = new THREE.InstancedMesh(armGeom, poleMats, poleSamples.length);
  masts.castShadow = true;

  for (let i = 0; i < poleSamples.length; i++) {
    const p = poleSamples[i];
    const hLen = Math.max(1e-6, Math.hypot(p.tx, p.tz));
    const rx = -p.tz / hLen;
    const rz = p.tx / hLen;
    const side = 2.65;
    const mx = p.x + rx * side;
    const mz = p.z + rz * side;

    dummy.position.set(mx, p.y + 3.05, mz);
    dummy.rotation.set(0, p.headingRad, 0);
    dummy.updateMatrix();
    masts.setMatrixAt(i, dummy.matrix);

    dummy.position.set(p.x + rx * (side * 0.45), p.y + WIRE_HEIGHT_M + 0.12, p.z + rz * (side * 0.45));
    dummy.rotation.set(0, p.headingRad, 0);
    dummy.updateMatrix();
    arms.setMatrixAt(i, dummy.matrix);
  }
  masts.instanceMatrix.needsUpdate = true;
  arms.instanceMatrix.needsUpdate = true;
  group.add(masts, arms);

  // Overhead contact wire
  const wirePts = track.samples.map((p) => new THREE.Vector3(p.x, p.y + WIRE_HEIGHT_M, p.z));
  const wireGeom = new THREE.BufferGeometry().setFromPoints(wirePts);
  const wireLine = new THREE.Line(wireGeom, new THREE.LineBasicMaterial({ color: "#1f2937" }));
  group.add(wireLine);

  // 5. Named stop shelters
  for (const stop of track.stops) {
    group.add(buildStopShelter(stop));
  }

  // 6. Stylized boulevard trees & lamps along avenues (strictly off bridge & clear of buildings)
  const treeCoords = [];
  for (let s = 18; s < track.totalLengthM - 18; s += 26) {
    const p = sampleTrackAtDistance(track, s);
    if (p.isBridge) continue;
    const hLen = Math.max(1e-6, Math.hypot(p.tx, p.tz));
    const rx = -p.tz / hLen;
    const rz = p.tx / hLen;
    for (const side of [-1, 1]) {
      const dist = 5.4 * side;
      const tx = p.x + rx * dist;
      const tz = p.z + rz * dist;
      // Avoid blocking stop shelters
      if (track.stops.some((st) => Math.hypot(st.x - tx, st.z - tz) < 11.0)) continue;
      // Avoid colliding with any building facade wall segment (keep >= 2.8 m margin)
      if (wallIndex) {
        const near = queryNearbyWallSegments(wallIndex, tx, tz, 3.0);
        const tooClose = near.some((seg) => pointToSegmentDistanceSq2D(tx, tz, seg).distSq < 2.8 * 2.8);
        if (tooClose) continue;
      }
      const ty = sampleTerrainY ? sampleTerrainY(tx, tz) : p.y;
      if (ty !== null && Number.isFinite(ty)) {
        treeCoords.push({ x: tx, y: ty, z: tz, scale: 0.85 + ((s * 17) % 35) / 100 });
      }
    }
  }

  if (treeCoords.length > 0) {
    const trunkGeom = new THREE.CylinderGeometry(0.12, 0.21, 2.6, 6);
    const crownGeom = new THREE.IcosahedronGeometry(1.35, 1);
    const trunkMat = new THREE.MeshStandardMaterial({ color: "#5c4636", roughness: 0.92 });
    const crownMatA = new THREE.MeshStandardMaterial({ color: "#4b7b42", roughness: 0.88 });
    const crownMatB = new THREE.MeshStandardMaterial({ color: "#5c8c4f", roughness: 0.88 });
    const crownMatC = new THREE.MeshStandardMaterial({ color: "#3d6a38", roughness: 0.88 });
    const trunks = new THREE.InstancedMesh(trunkGeom, trunkMat, treeCoords.length);
    const crownsA = new THREE.InstancedMesh(crownGeom, crownMatA, treeCoords.length);
    const crownsB = new THREE.InstancedMesh(crownGeom, crownMatB, treeCoords.length);
    const crownsC = new THREE.InstancedMesh(crownGeom, crownMatC, treeCoords.length);
    for (const c of [crownsA, crownsB, crownsC]) {
      c.castShadow = true;
      c.receiveShadow = true;
    }

    for (let i = 0; i < treeCoords.length; i++) {
      const tc = treeCoords[i];
      const ang = i * 1.9;
      dummy.position.set(tc.x, tc.y + 1.3 * tc.scale, tc.z);
      dummy.rotation.set(0, ang, 0);
      dummy.scale.set(tc.scale, tc.scale, tc.scale);
      dummy.updateMatrix();
      trunks.setMatrixAt(i, dummy.matrix);

      // 3-puff organic Vilnius linden canopy
      dummy.position.set(tc.x, tc.y + 4.15 * tc.scale, tc.z);
      dummy.rotation.set(0.2, ang, 0.1);
      dummy.scale.set(tc.scale * 1.15, tc.scale * 1.05, tc.scale * 1.1);
      dummy.updateMatrix();
      crownsA.setMatrixAt(i, dummy.matrix);

      dummy.position.set(
        tc.x + Math.cos(ang) * 0.85 * tc.scale,
        tc.y + 3.45 * tc.scale,
        tc.z + Math.sin(ang) * 0.85 * tc.scale,
      );
      dummy.scale.set(tc.scale * 0.92, tc.scale * 0.86, tc.scale * 0.95);
      dummy.updateMatrix();
      crownsB.setMatrixAt(i, dummy.matrix);

      dummy.position.set(
        tc.x - Math.cos(ang) * 0.78 * tc.scale,
        tc.y + 3.35 * tc.scale,
        tc.z - Math.sin(ang) * 0.78 * tc.scale,
      );
      dummy.scale.set(tc.scale * 0.88, tc.scale * 0.84, tc.scale * 0.9);
      dummy.updateMatrix();
      crownsC.setMatrixAt(i, dummy.matrix);
    }
    trunks.instanceMatrix.needsUpdate = true;
    crownsA.instanceMatrix.needsUpdate = true;
    crownsB.instanceMatrix.needsUpdate = true;
    crownsC.instanceMatrix.needsUpdate = true;
    group.add(trunks, crownsA, crownsB, crownsC);
  }

  return group;
}

function buildTramSectionMesh({ length, isFront = false, isRear = false, hasPantograph = false, destMat }) {
  const sec = new THREE.Group();
  const W = 2.46;
  const H = 3.12;
  const floorY = 0.42;

  const greenMat = new THREE.MeshStandardMaterial({ color: "#156d4f", roughness: 0.34, metalness: 0.28 });
  const silverMat = new THREE.MeshStandardMaterial({ color: "#e8edf2", roughness: 0.36, metalness: 0.34 });
  const roofMat = new THREE.MeshStandardMaterial({ color: "#36404a", roughness: 0.65, metalness: 0.25 });
  const skirtMat = new THREE.MeshStandardMaterial({ color: "#202830", roughness: 0.72, metalness: 0.3 });
  const glassMat = new THREE.MeshStandardMaterial({
    color: "#1e3242",
    roughness: 0.12,
    metalness: 0.42,
    emissive: new THREE.Color("#2b2416"),
    emissiveIntensity: 0.28,
  });

  // Lower emerald skirt & bogie shroud
  const lower = new THREE.Mesh(new THREE.BoxGeometry(W, 0.96, length), greenMat);
  lower.position.set(0, floorY + 0.48, 0);
  lower.castShadow = true;
  lower.receiveShadow = true;
  sec.add(lower);

  const bogieSkirt = new THREE.Mesh(new THREE.BoxGeometry(W - 0.16, 0.36, length - 0.4), skirtMat);
  bogieSkirt.position.set(0, 0.26, 0);
  sec.add(bogieSkirt);

  // Mid panoramic window band
  const mid = new THREE.Mesh(new THREE.BoxGeometry(W - 0.04, 1.48, length - 0.1), glassMat);
  mid.position.set(0, floorY + 1.66, 0);
  mid.castShadow = true;
  sec.add(mid);

  // Subtle vertical window pillars
  const pillarCount = Math.max(2, Math.floor(length / 2.2));
  for (let i = 0; i <= pillarCount; i++) {
    const pz = -length * 0.46 + (i / pillarCount) * (length * 0.92);
    const pillar = new THREE.Mesh(new THREE.BoxGeometry(W + 0.02, 1.5, 0.14), silverMat);
    pillar.position.set(0, floorY + 1.66, pz);
    sec.add(pillar);
  }

  // Upper silver header & roof fairing
  const upper = new THREE.Mesh(new THREE.BoxGeometry(W, 0.46, length), silverMat);
  upper.position.set(0, floorY + 2.62, 0);
  upper.castShadow = true;
  sec.add(upper);

  const roofPod = new THREE.Mesh(new THREE.BoxGeometry(W - 0.55, 0.28, length * 0.72), roofMat);
  roofPod.position.set(0, floorY + 2.98, 0);
  sec.add(roofPod);

  // Front/Rear cab nose, headlights, taillights & LED destination sign
  if (isFront || isRear) {
    const dir = isFront ? 1 : -1;
    const zEnd = (length * 0.5 + 0.12) * dir;

    const headMat = new THREE.MeshStandardMaterial({
      color: isFront ? "#fef3c7" : "#ef4444",
      emissive: new THREE.Color(isFront ? "#fde68a" : "#dc2626"),
      emissiveIntensity: 1.4,
    });
    for (const sx of [-0.78, 0.78]) {
      const lamp = new THREE.Mesh(new THREE.BoxGeometry(0.32, 0.18, 0.12), headMat);
      lamp.position.set(sx, floorY + 0.68, zEnd);
      sec.add(lamp);
    }

    if (destMat) {
      const sign = new THREE.Mesh(new THREE.PlaneGeometry(1.48, 0.28), destMat);
      sign.position.set(0, floorY + 2.58, (length * 0.5 + 0.02) * dir);
      if (isRear) sign.rotation.y = Math.PI;
      sec.add(sign);
    }
  }

  // Diamond pantograph reaching up to WIRE_HEIGHT_M (5.35 m)
  if (hasPantograph) {
    const pantoMat = new THREE.MeshStandardMaterial({ color: "#334155", roughness: 0.4, metalness: 0.7 });
    const baseY = floorY + H;
    const topY = WIRE_HEIGHT_M - 0.04;
    const h = topY - baseY;

    const lowerArm = new THREE.Mesh(new THREE.BoxGeometry(0.08, h * 0.62, 0.08), pantoMat);
    lowerArm.position.set(0, baseY + h * 0.28, -0.35);
    lowerArm.rotation.x = 0.45;
    sec.add(lowerArm);

    const upperArm = new THREE.Mesh(new THREE.BoxGeometry(0.07, h * 0.62, 0.07), pantoMat);
    upperArm.position.set(0, baseY + h * 0.72, -0.35);
    upperArm.rotation.x = -0.45;
    sec.add(upperArm);

    const collector = new THREE.Mesh(new THREE.BoxGeometry(1.42, 0.06, 0.14), pantoMat);
    collector.position.set(0, topY, 0);
    sec.add(collector);
  }

  return sec;
}

/**
 * Create a 3-section articulated Vilnius low-floor tram that follows curved track spline smoothly.
 */
export function createArticulatedTram() {
  const root = new THREE.Group();
  root.name = "simulated_vilnius_tram_t1";
  root.userData = { simulated: SIMULATED_PROPOSAL };

  const destTex = makeDestinationTexture("T1 · KATEDRA");
  const destMat = new THREE.MeshStandardMaterial({
    map: destTex,
    emissive: new THREE.Color("#fbbf24"),
    emissiveMap: destTex,
    emissiveIntensity: 0.85,
    roughness: 0.3,
  });

  const frontCar = buildTramSectionMesh({ length: 7.8, isFront: true, destMat });
  const centerCar = buildTramSectionMesh({ length: 6.2, hasPantograph: true });
  const rearCar = buildTramSectionMesh({ length: 7.8, isRear: true, destMat });

  const bellowsMat = new THREE.MeshStandardMaterial({ color: "#1e242b", roughness: 0.85 });
  const bellows1 = new THREE.Mesh(new THREE.BoxGeometry(2.26, 2.75, 0.95), bellowsMat);
  const bellows2 = new THREE.Mesh(new THREE.BoxGeometry(2.26, 2.75, 0.95), bellowsMat);

  root.add(frontCar, centerCar, rearCar, bellows1, bellows2);

  const offsets = [
    { mesh: frontCar, ds: 7.45 },
    { mesh: bellows1, ds: 3.55, yOff: 1.82 },
    { mesh: centerCar, ds: 0.0 },
    { mesh: bellows2, ds: -3.55, yOff: 1.82 },
    { mesh: rearCar, ds: -7.45 },
  ];

  const _up = new THREE.Vector3(0, 1, 0);
  const _target = new THREE.Vector3();

  function updatePose(track, s, direction = 1) {
    let leadPose = null;
    for (const part of offsets) {
      const p = sampleTrackAtDistance(track, s + part.ds);
      part.mesh.position.set(p.x, p.y + (part.yOff || 0), p.z);
      _target.set(p.x + p.tx, p.y + (part.yOff || 0) + p.ty, p.z + p.tz);
      part.mesh.up.copy(_up);
      part.mesh.lookAt(_target);
      if (part.mesh === (direction >= 0 ? frontCar : rearCar)) {
        leadPose = p;
      }
    }
    return {
      centerPose: sampleTrackAtDistance(track, s),
      leadPose: leadPose || sampleTrackAtDistance(track, s + 7.45 * direction),
    };
  }

  return { root, updatePose, frontCar, centerCar, rearCar };
}
