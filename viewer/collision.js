/**
 * Metric ENU collision engine for the 50m Vilniaus g. Walk-In Mini-Game.
 * Builds an O(1) bilinear terrain heightfield from `ground_50m.glb` (exact LiDAR surface),
 * extracts deduplicated 2D XZ wall segments from `buildings_lod2_50m.glb`, resolves substepped
 * circle-vs-segment sliding + circle obstacle avoidance, and prevents 3rd-person camera clip.
 */
import * as THREE from 'three';

export const DEFAULT_PLAY_BOUNDS = Object.freeze({
  minX: -24.2,
  maxX: 24.2,
  minZ: -24.0,
  maxZ: 24.0,
});

/**
 * Extract deduplicated 2D XZ wall segments from world-space triangles `[a, b, c]`
 * belonging to nearly vertical building walls overlapping pedestrian height `[minY, maxY]`.
 */
export function extractWallSegmentsFromTriangles(
  triangles,
  { minY = 0.15, maxY = 2.8, minLen = 0.08 } = {},
) {
  const segments = [];
  const seen = new Set();

  for (const tri of triangles) {
    const [a, b, c] = tri;
    const ux = b[0] - a[0], uy = b[1] - a[1], uz = b[2] - a[2];
    const vx = c[0] - a[0], vy = c[1] - a[1], vz = c[2] - a[2];
    const nx = uy * vz - uz * vy;
    const ny = uz * vx - ux * vz;
    const nz = ux * vy - uy * vx;
    const nLen = Math.hypot(nx, ny, nz);
    if (nLen < 1e-6) continue;
    // Reject horizontal roofs, floors, and shallow slopes
    if (Math.abs(ny / nLen) > 0.45) continue;

    const triMinY = Math.min(a[1], b[1], c[1]);
    const triMaxY = Math.max(a[1], b[1], c[1]);
    if (triMaxY < minY || triMinY > maxY || triMaxY - triMinY < 0.05) continue;

    // For a vertical wall triangle, its longest XZ edge is the exact 2D wall footprint segment
    const pts = [[a[0], a[2]], [b[0], b[2]], [c[0], c[2]]];
    let bestP = pts[0], bestQ = pts[1], bestD2 = 0;
    for (let i = 0; i < 3; i++) {
      for (let j = i + 1; j < 3; j++) {
        const dx = pts[j][0] - pts[i][0];
        const dz = pts[j][1] - pts[i][1];
        const d2 = dx * dx + dz * dz;
        if (d2 > bestD2) {
          bestD2 = d2;
          bestP = pts[i];
          bestQ = pts[j];
        }
      }
    }
    if (bestD2 < minLen * minLen) continue;

    const q = (v) => Math.round(v * 50);
    const k1 = `${q(bestP[0])},${q(bestP[1])}|${q(bestQ[0])},${q(bestQ[1])}`;
    const k2 = `${q(bestQ[0])},${q(bestQ[1])}|${q(bestP[0])},${q(bestP[1])}`;
    const key = k1 < k2 ? k1 : k2;
    if (seen.has(key)) continue;
    seen.add(key);

    segments.push({ ax: bestP[0], az: bestP[1], bx: bestQ[0], bz: bestQ[1] });
  }
  return segments;
}

/**
 * Traverse a loaded Three.js Object3D (`buildings_lod2_50m.glb`) and extract 2D wall segments.
 */
export function extractWallSegmentsFromObject3D(root, opts = {}) {
  if (!root) return [];
  root.updateMatrixWorld(true);
  const triangles = [];
  const vA = new THREE.Vector3();
  const vB = new THREE.Vector3();
  const vC = new THREE.Vector3();

  root.traverse((obj) => {
    if (!obj.isMesh || !obj.geometry) return;
    const pos = obj.geometry.getAttribute('position');
    if (!pos) return;
    const idx = obj.geometry.getIndex();
    const mat = obj.matrixWorld;
    const triCount = idx ? Math.floor(idx.count / 3) : Math.floor(pos.count / 3);
    for (let t = 0; t < triCount; t++) {
      const i0 = idx ? idx.getX(t * 3) : t * 3;
      const i1 = idx ? idx.getX(t * 3 + 1) : t * 3 + 1;
      const i2 = idx ? idx.getX(t * 3 + 2) : t * 3 + 2;
      vA.fromBufferAttribute(pos, i0).applyMatrix4(mat);
      vB.fromBufferAttribute(pos, i1).applyMatrix4(mat);
      vC.fromBufferAttribute(pos, i2).applyMatrix4(mat);
      triangles.push([[vA.x, vA.y, vA.z], [vB.x, vB.y, vB.z], [vC.x, vC.y, vC.z]]);
    }
  });
  return extractWallSegmentsFromTriangles(triangles, opts);
}

/**
 * Rasterize `ground_50m.glb` vertex positions into a fast O(1) bilinear heightfield grid.
 */
export function buildGroundHeightfield(root, { minX = -25, maxX = 25, minZ = -25, maxZ = 25, step = 0.5 } = {}) {
  if (!root) return null;
  root.updateMatrixWorld(true);
  const nx = Math.round((maxX - minX) / step) + 1;
  const nz = Math.round((maxZ - minZ) / step) + 1;
  const sum = new Float32Array(nx * nz);
  const cnt = new Uint16Array(nx * nz);
  const v = new THREE.Vector3();

  root.traverse((obj) => {
    if (!obj.isMesh || !obj.geometry) return;
    const pos = obj.geometry.getAttribute('position');
    if (!pos) return;
    const mat = obj.matrixWorld;
    for (let i = 0; i < pos.count; i++) {
      v.fromBufferAttribute(pos, i).applyMatrix4(mat);
      const ix = Math.round((v.x - minX) / step);
      const iz = Math.round((v.z - minZ) / step);
      if (ix >= 0 && ix < nx && iz >= 0 && iz < nz) {
        const k = iz * nx + ix;
        sum[k] += v.y;
        cnt[k] += 1;
      }
    }
  });

  const grid = new Float32Array(nx * nz);
  const valid = new Uint8Array(nx * nz);
  let filled = 0;
  let totalY = 0;
  for (let i = 0; i < grid.length; i++) {
    if (cnt[i] > 0) {
      grid[i] = sum[i] / cnt[i];
      valid[i] = 1;
      totalY += grid[i];
      filled++;
    } else {
      grid[i] = Number.NaN;
    }
  }
  if (filled === 0) return null;
  const fallback = totalY / filled;
  const filledRatio = filled / grid.length;

  // Fill any missing cells from nearest valid neighbors via multi-source BFS (avoids global-mean steps)
  if (filled < grid.length) {
    const queue = new Int32Array(grid.length);
    let qHead = 0;
    let qTail = 0;
    for (let i = 0; i < grid.length; i++) {
      if (valid[i]) queue[qTail++] = i;
    }
    const dirs = [-1, 1, -nx, nx];
    while (qHead < qTail) {
      const idx = queue[qHead++];
      const ix = idx % nx;
      const iz = (idx - ix) / nx;
      for (let d = 0; d < 4; d++) {
        const nIdx = idx + dirs[d];
        if (nIdx < 0 || nIdx >= grid.length || valid[nIdx]) continue;
        if (d === 0 && ix === 0) continue;
        if (d === 1 && ix === nx - 1) continue;
        if (d === 2 && iz === 0) continue;
        if (d === 3 && iz === nz - 1) continue;
        grid[nIdx] = grid[idx];
        valid[nIdx] = 1;
        queue[qTail++] = nIdx;
      }
    }
  }

  return {
    minX,
    minZ,
    step,
    nx,
    nz,
    filledRatio,
    grid,
    sample(x, z, defaultY = fallback) {
      const fx = Math.max(0, Math.min(nx - 1.0001, (x - minX) / step));
      const fz = Math.max(0, Math.min(nz - 1.0001, (z - minZ) / step));
      const x0 = Math.floor(fx);
      const z0 = Math.floor(fz);
      const tx = fx - x0;
      const tz = fz - z0;
      const i00 = z0 * nx + x0;
      const h00 = grid[i00];
      const h10 = grid[i00 + 1];
      const h01 = grid[i00 + nx];
      const h11 = grid[i00 + nx + 1];
      const h0 = h00 + (h10 - h00) * tx;
      const h1 = h01 + (h11 - h01) * tx;
      const y = h0 + (h1 - h0) * tz;
      return Number.isFinite(y) ? y : defaultY;
    },
  };
}

/**
 * Extract world-space 2D XZ AABB box obstacles from named Three.js meshes (e.g. `planter_rim_0..9`).
 */
export function extractBoxObstaclesFromObject3D(
  root,
  { namePattern = /^planter_rim_\d+$/i, pad = 0.0 } = {},
) {
  if (!root) return [];
  root.updateMatrixWorld(true);
  const byId = new Map();
  const box3 = new THREE.Box3();

  root.traverse((obj) => {
    if (!obj.isMesh || !obj.geometry) return;
    const matchName = namePattern.test(obj.name || '')
      ? obj.name
      : (obj.parent && namePattern.test(obj.parent.name || '') ? obj.parent.name : null);
    if (!matchName) return;
    box3.setFromObject(obj);
    if (box3.isEmpty()) return;
    const prev = byId.get(matchName);
    if (prev) {
      prev.minX = Math.min(prev.minX, box3.min.x - pad);
      prev.maxX = Math.max(prev.maxX, box3.max.x + pad);
      prev.minZ = Math.min(prev.minZ, box3.min.z - pad);
      prev.maxZ = Math.max(prev.maxZ, box3.max.z + pad);
    } else {
      byId.set(matchName, {
        id: matchName,
        minX: box3.min.x - pad,
        maxX: box3.max.x + pad,
        minZ: box3.min.z - pad,
        maxZ: box3.max.z + pad,
      });
    }
  });

  return Array.from(byId.values())
    .sort((a, b) => a.id.localeCompare(b.id, undefined, { numeric: true }))
    .map((b) => ({
      id: b.id,
      minX: Number(b.minX.toFixed(4)),
      maxX: Number(b.maxX.toFixed(4)),
      minZ: Number(b.minZ.toFixed(4)),
      maxZ: Number(b.maxZ.toFixed(4)),
      cx: Number(((b.minX + b.maxX) * 0.5).toFixed(4)),
      cz: Number(((b.minZ + b.maxZ) * 0.5).toFixed(4)),
    }));
}

/**
 * Extract walkable archway portal bounds (e.g. Vilniaus g. 23 tunnel + courtyard) directly from named
 * structural meshes in `vilnius_50m_pbr.glb` so 3D geometry and collision bounds share one source of truth.
 */
export function extractArchPortalFromObject3D(root, { prefix = 'arch23' } = {}) {
  if (!root) return null;
  root.updateMatrixWorld(true);
  const parts = new Map();
  const box3 = new THREE.Box3();
  const wanted = new Set([
    `${prefix}_wall_n`,
    `${prefix}_wall_s`,
    `${prefix}_vault`,
    `${prefix}_courtyard_back`,
    `${prefix}_courtyard_wall_n`,
    `${prefix}_courtyard_wall_s`,
  ]);

  root.traverse((obj) => {
    if (!obj.isMesh || !obj.geometry) return;
    const nm = wanted.has(obj.name || '')
      ? obj.name
      : (obj.parent && wanted.has(obj.parent.name || '') ? obj.parent.name : null);
    if (!nm) return;
    box3.setFromObject(obj);
    if (box3.isEmpty()) return;
    const prev = parts.get(nm);
    if (prev) prev.union(box3);
    else parts.set(nm, box3.clone());
  });

  const wallN = parts.get(`${prefix}_wall_n`);
  const wallS = parts.get(`${prefix}_wall_s`);
  const vault = parts.get(`${prefix}_vault`);
  const cyBack = parts.get(`${prefix}_courtyard_back`);
  const cyN = parts.get(`${prefix}_courtyard_wall_n`);
  const cyS = parts.get(`${prefix}_courtyard_wall_s`);
  if (!wallN || !wallS || !cyBack || !cyN || !cyS) return null;

  const frontX = Number(Math.max(wallN.max.x, wallS.max.x).toFixed(4));
  const backX = Number(Math.min(wallN.min.x, wallS.min.x).toFixed(4));
  const pilasterInset = 0.08;
  const minZ = Number((wallN.max.z + pilasterInset).toFixed(4));
  const maxZ = Number((wallS.min.z - pilasterInset).toFixed(4));
  const maxY = Number((vault ? vault.max.y : Math.max(wallN.max.y, wallS.max.y) + 1.75).toFixed(4));
  const courtyardBackX = Number(cyBack.max.x.toFixed(4));
  const courtyardMinZ = Number(cyN.max.z.toFixed(4));
  const courtyardMaxZ = Number(cyS.min.z.toFixed(4));

  if (!(maxZ > minZ + 1.0 && frontX > backX + 1.0 && backX > courtyardBackX + 1.0 && courtyardMaxZ > courtyardMinZ + 2.0)) {
    return null;
  }

  return {
    id: prefix,
    frontX,
    backX,
    minZ,
    maxZ,
    centerZ: Number(((minZ + maxZ) * 0.5).toFixed(4)),
    maxY,
    courtyardBackX,
    courtyardMinZ,
    courtyardMaxZ,
  };
}

/**
 * Carve a walkable portal opening out of vertical street-facing wall segments at `portal.frontX`
 * and append the real 3D tunnel side walls + rear courtyard enclosure perimeter walls.
 */
export function carveWallPortalOpening(wallSegments, portal, { frontTolX = 0.55 } = {}) {
  if (!portal) return Array.isArray(wallSegments) ? wallSegments.slice() : [];
  const out = [];
  for (const s of (wallSegments || [])) {
    const nearFront = Math.abs(s.ax - portal.frontX) <= frontTolX && Math.abs(s.bx - portal.frontX) <= frontTolX;
    if (!nearFront) {
      out.push(s);
      continue;
    }
    const swapped = s.az > s.bz;
    const ax = swapped ? s.bx : s.ax;
    const az = swapped ? s.bz : s.az;
    const bx = swapped ? s.ax : s.bx;
    const bz = swapped ? s.az : s.bz;
    if (bz <= portal.minZ || az >= portal.maxZ) {
      out.push(s);
      continue;
    }
    const spanZ = Math.max(bz - az, 1e-6);
    const xAt = (z) => ax + ((z - az) / spanZ) * (bx - ax);
    if (portal.minZ - az > 0.05) {
      out.push({ ax, az, bx: xAt(portal.minZ), bz: portal.minZ });
    }
    if (bz - portal.maxZ > 0.05) {
      out.push({ ax: xAt(portal.maxZ), az: portal.maxZ, bx, bz });
    }
  }

  // Append tunnel side walls + rear return walls + rear courtyard enclosure walls
  const { frontX, backX, minZ, maxZ, courtyardBackX, courtyardMinZ, courtyardMaxZ } = portal;
  out.push(
    { ax: frontX, az: minZ, bx: backX, bz: minZ },
    { ax: frontX, az: maxZ, bx: backX, bz: maxZ },
    { ax: backX, az: courtyardMinZ, bx: backX, bz: minZ },
    { ax: backX, az: maxZ, bx: backX, bz: courtyardMaxZ },
    { ax: backX, az: courtyardMinZ, bx: courtyardBackX, bz: courtyardMinZ },
    { ax: backX, az: courtyardMaxZ, bx: courtyardBackX, bz: courtyardMaxZ },
    { ax: courtyardBackX, az: courtyardMinZ, bx: courtyardBackX, bz: courtyardMaxZ },
  );
  return out;
}

/**
 * 2D XZ ray vs wall-segment intersection returning the closest parametric distance `t in [0, maxDist]` or `null`.
 */
function raycastWallSegments2D(ox, oz, dx, dz, maxDist, segments) {
  let bestT = null;
  for (let i = 0; i < segments.length; i++) {
    const s = segments[i];
    const sx = s.bx - s.ax;
    const sz = s.bz - s.az;
    const denom = dx * sz - dz * sx;
    if (Math.abs(denom) < 1e-8) continue;
    const qpx = s.ax - ox;
    const qpz = s.az - oz;
    const t = (qpx * sz - qpz * sx) / denom;
    if (t < 0.01 || t > maxDist) continue;
    const u = (qpx * dz - qpz * dx) / denom;
    if (u < 0.0 || u > 1.0) continue;
    if (bestT === null || t < bestT) bestT = t;
  }
  return bestT;
}

/**
 * Push a circle `(x, z, radius)` smoothly out of 2D wall segments, circular obstacles,
 * axis-aligned box obstacles (e.g. sidewalk planters), and outer playable bounds.
 */
export function resolveCircleMovement(
  x,
  z,
  radius,
  wallSegments,
  circleObstacles = [],
  bounds = DEFAULT_PLAY_BOUNDS,
  iterations = 4,
  boxObstacles = [],
) {
  let px = x;
  let pz = z;
  let hitWall = false;
  let hitObstacle = false;
  const r2 = radius * radius;

  for (let iter = 0; iter < iterations; iter++) {
    for (let i = 0; i < wallSegments.length; i++) {
      const s = wallSegments[i];
      const abx = s.bx - s.ax;
      const abz = s.bz - s.az;
      const abLen2 = abx * abx + abz * abz;
      if (abLen2 < 1e-8) continue;
      let t = ((px - s.ax) * abx + (pz - s.az) * abz) / abLen2;
      if (t < 0) t = 0;
      else if (t > 1) t = 1;
      const cx = s.ax + t * abx;
      const cz = s.az + t * abz;
      const dx = px - cx;
      const dz = pz - cz;
      const d2 = dx * dx + dz * dz;
      if (d2 < r2) {
        hitWall = true;
        if (d2 > 1e-10) {
          const d = Math.sqrt(d2);
          const push = radius - d + 0.002;
          px += (dx / d) * push;
          pz += (dz / d) * push;
        } else {
          const invL = 1 / Math.sqrt(abLen2);
          let nx = -abz * invL;
          let nz = abx * invL;
          if (nx * (-1 - cx) + nz * (0 - cz) < 0) {
            nx = -nx;
            nz = -nz;
          }
          px += nx * (radius + 0.002);
          pz += nz * (radius + 0.002);
        }
      }
    }

    for (let i = 0; i < circleObstacles.length; i++) {
      const o = circleObstacles[i];
      const minD = radius + (o.radius || 0.25);
      const dx = px - o.x;
      const dz = pz - o.z;
      const d2 = dx * dx + dz * dz;
      if (d2 < minD * minD) {
        hitObstacle = true;
        const d = Math.sqrt(d2);
        if (d > 1e-6) {
          const push = minD - d + 0.002;
          px += (dx / d) * push;
          pz += (dz / d) * push;
        } else {
          px += minD;
        }
      }
    }

    for (let i = 0; i < boxObstacles.length; i++) {
      const b = boxObstacles[i];
      const cx = Math.max(b.minX, Math.min(b.maxX, px));
      const cz = Math.max(b.minZ, Math.min(b.maxZ, pz));
      const dx = px - cx;
      const dz = pz - cz;
      const d2 = dx * dx + dz * dz;
      if (d2 < r2) {
        hitObstacle = true;
        if (d2 > 1e-10) {
          const d = Math.sqrt(d2);
          const push = radius - d + 0.002;
          px += (dx / d) * push;
          pz += (dz / d) * push;
        } else {
          // Center lies directly inside the AABB: push out across the nearest face
          const dLeft = Math.abs(px - b.minX);
          const dRight = Math.abs(b.maxX - px);
          const dMinZ = Math.abs(pz - b.minZ);
          const dMaxZ = Math.abs(b.maxZ - pz);
          const m = Math.min(dLeft, dRight, dMinZ, dMaxZ);
          if (m === dLeft) px = b.minX - radius - 0.002;
          else if (m === dRight) px = b.maxX + radius + 0.002;
          else if (m === dMinZ) pz = b.minZ - radius - 0.002;
          else pz = b.maxZ + radius + 0.002;
        }
      }
    }

    if (bounds) {
      if (px < bounds.minX + radius) { px = bounds.minX + radius; hitWall = true; }
      if (px > bounds.maxX - radius) { px = bounds.maxX - radius; hitWall = true; }
      if (pz < bounds.minZ + radius) { pz = bounds.minZ + radius; hitWall = true; }
      if (pz > bounds.maxZ - radius) { pz = bounds.maxZ - radius; hitWall = true; }
    }
  }

  return { x: px, z: pz, hitWall, hitObstacle };
}

/**
 * Substepped swept movement from `(fromX, fromZ)` toward `(toX, toZ)` so fast motion
 * or large steps never tunnel through thin LoD2.2 wall segments.
 */
export function sweepCircleMovement(
  fromX,
  fromZ,
  toX,
  toZ,
  radius,
  wallSegments,
  circleObstacles = [],
  bounds = DEFAULT_PLAY_BOUNDS,
  boxObstacles = [],
) {
  const dx = toX - fromX;
  const dz = toZ - fromZ;
  const dist = Math.hypot(dx, dz);
  const maxStep = Math.max(0.12, radius * 0.45);
  const steps = Math.max(1, Math.min(32, Math.ceil(dist / maxStep)));

  let cx = fromX;
  let cz = fromZ;
  let hitWall = false;
  let hitObstacle = false;
  const stepX = dx / steps;
  const stepZ = dz / steps;

  for (let s = 0; s < steps; s++) {
    const r = resolveCircleMovement(cx + stepX, cz + stepZ, radius, wallSegments, circleObstacles, bounds, 4, boxObstacles);
    cx = r.x;
    cz = r.z;
    if (r.hitWall) hitWall = true;
    if (r.hitObstacle) hitObstacle = true;
  }
  return { x: cx, z: cz, hitWall, hitObstacle };
}

/**
 * Stateful Three.js collider backed by `ground_50m.glb` (O(1) heightfield) and `buildings_lod2_50m.glb`.
 */
export function createWorldCollider({ bounds = DEFAULT_PLAY_BOUNDS } = {}) {
  let groundRoot = null;
  let heightfield = null;
  let buildingsRoot = null;
  let rawWallSegments = [];
  let wallSegments = [];
  let walkablePortals = [];
  let staticCircles = [];
  let staticBoxes = [];

  const camRay = new THREE.Raycaster();
  const tmpDir = new THREE.Vector3();
  const tmpPivotSafe = new THREE.Vector3();
  const tmpOut = new THREE.Vector3();

  function rebuildWallSegments() {
    let segs = rawWallSegments.slice();
    for (const portal of walkablePortals) {
      segs = carveWallPortalOpening(segs, portal);
    }
    wallSegments = segs;
  }

  function isPointInOpenPortal(pt) {
    for (let i = 0; i < walkablePortals.length; i++) {
      const p = walkablePortals[i];
      if (
        Math.abs(pt.x - p.frontX) <= 0.55
        && pt.z >= p.minZ
        && pt.z <= p.maxZ
        && pt.y <= p.maxY
      ) {
        return true;
      }
    }
    return false;
  }

  function raycastSolidWallDist(startPos, dirNorm, maxDist) {
    let bestDist = null;
    if (buildingsRoot) {
      camRay.set(startPos, dirNorm);
      camRay.near = 0.01;
      camRay.far = maxDist;
      const hits = camRay.intersectObject(buildingsRoot, true);
      for (let i = 0; i < hits.length; i++) {
        if (!isPointInOpenPortal(hits[i].point)) {
          bestDist = hits[i].distance;
          break;
        }
      }
    }
    // Also clip 3rd-person camera cleanly against carved tunnel & courtyard walls in wallSegments
    if (walkablePortals.length && wallSegments.length) {
      const horizLen = Math.hypot(dirNorm.x, dirNorm.z);
      if (horizLen > 1e-4) {
        const hit2d = raycastWallSegments2D(
          startPos.x,
          startPos.z,
          dirNorm.x / horizLen,
          dirNorm.z / horizLen,
          maxDist * horizLen,
          wallSegments,
        );
        if (hit2d !== null) {
          const dist3d = hit2d / horizLen;
          if (bestDist === null || dist3d < bestDist) bestDist = dist3d;
        }
      }
    }
    return bestDist;
  }

  function setGroundMesh(root) {
    groundRoot = root;
    heightfield = buildGroundHeightfield(root);
  }

  function setBuildingsMesh(root) {
    buildingsRoot = root;
    rawWallSegments = extractWallSegmentsFromObject3D(root);
    rebuildWallSegments();
  }

  function setWalkablePortals(portals) {
    walkablePortals = Array.isArray(portals) ? portals.filter(Boolean) : [];
    rebuildWallSegments();
  }

  function setStaticObstacles(circles) {
    staticCircles = Array.isArray(circles) ? circles.slice() : [];
  }

  function setStaticBoxes(boxes) {
    staticBoxes = Array.isArray(boxes) ? boxes.slice() : [];
  }

  function sampleGroundY(x, z, fallbackY = 0.14) {
    const baseY = heightfield ? heightfield.sample(x, z, fallbackY) : fallbackY;
    const onSidewalk = x < -5.5 || x > 3.5;
    return baseY + (onSidewalk ? 0.04 : 0.0);
  }

  function resolvePlayer(x, z, radius = 0.42, dynamicCircles = [], fromX = null, fromZ = null) {
    const allCircles = dynamicCircles.length ? staticCircles.concat(dynamicCircles) : staticCircles;
    if (fromX !== null && fromZ !== null) {
      return sweepCircleMovement(fromX, fromZ, x, z, radius, wallSegments, allCircles, bounds, staticBoxes);
    }
    return resolveCircleMovement(x, z, radius, wallSegments, allCircles, bounds, 4, staticBoxes);
  }

  function clampCamera(pivotPos, desiredCamPos, margin = 0.28, anchorPos = null, camRadius = 0.22) {
    // 1. Ensure the shoulder pivot itself never sits inside/behind a wall (no per-frame clone)
    let origin = pivotPos;
    if (anchorPos) {
      tmpPivotSafe.copy(pivotPos);
      if (buildingsRoot || walkablePortals.length) {
        tmpDir.subVectors(pivotPos, anchorPos);
        const pDist = tmpDir.length();
        if (pDist >= 0.02) {
          tmpDir.divideScalar(pDist);
          const pHitDist = raycastSolidWallDist(anchorPos, tmpDir, pDist + camRadius);
          if (pHitDist !== null) {
            const clampedPivotDist = Math.max(0.0, pHitDist - camRadius);
            tmpPivotSafe.copy(anchorPos).addScaledVector(tmpDir, Math.min(pDist, clampedPivotDist));
          }
        }
      }
      if (wallSegments.length) {
        const pSlide = resolveCircleMovement(tmpPivotSafe.x, tmpPivotSafe.z, camRadius, wallSegments, [], null, 2);
        tmpPivotSafe.x = pSlide.x;
        tmpPivotSafe.z = pSlide.z;
      }
      origin = tmpPivotSafe;
    }

    // 2. Raycast from safe pivot toward desired camera position (strictly before any wall hit)
    tmpOut.copy(desiredCamPos);
    if (buildingsRoot || walkablePortals.length) {
      tmpDir.subVectors(desiredCamPos, origin);
      const dist = tmpDir.length();
      if (dist >= 0.02) {
        tmpDir.divideScalar(dist);
        const hitDist = raycastSolidWallDist(origin, tmpDir, dist);
        if (hitDist !== null) {
          const clearance = Math.min(margin, Math.max(camRadius, hitDist * 0.5));
          const safeDist = Math.max(0.0, hitDist - clearance);
          tmpOut.copy(origin).addScaledVector(tmpDir, safeDist);
        }
      }
    }

    // 3. Enforce perpendicular near-plane wall clearance (prevents grazing-angle frustum corner clip)
    if (wallSegments.length && camRadius > 0) {
      const cSlide = resolveCircleMovement(tmpOut.x, tmpOut.z, camRadius, wallSegments, [], null, 3);
      tmpOut.x = cSlide.x;
      tmpOut.z = cSlide.z;
      // Re-verify line-of-sight from anchor/origin after lateral push-out so corners stay outside buildings
      if (buildingsRoot || walkablePortals.length) {
        const losStart = anchorPos || origin;
        tmpDir.subVectors(tmpOut, losStart);
        const losDist = tmpDir.length();
        if (losDist >= 0.02) {
          tmpDir.divideScalar(losDist);
          const losHitDist = raycastSolidWallDist(losStart, tmpDir, losDist);
          if (losHitDist !== null) {
            const safeDist = Math.max(0.0, losHitDist - camRadius);
            tmpOut.copy(losStart).addScaledVector(tmpDir, safeDist);
          }
        }
      }
    }

    const floorY = sampleGroundY(tmpOut.x, tmpOut.z, 0.14) + 0.35;
    if (tmpOut.y < floorY) tmpOut.y = floorY;
    return tmpOut;
  }

  return {
    setGroundMesh,
    setBuildingsMesh,
    setWalkablePortals,
    setStaticObstacles,
    setStaticBoxes,
    sampleGroundY,
    resolvePlayer,
    clampCamera,
    getWallSegments: () => wallSegments,
    getStaticBoxes: () => staticBoxes,
    getWalkablePortals: () => walkablePortals,
    getStats: () => ({
      wallSegmentCount: wallSegments.length,
      portalCount: walkablePortals.length,
      staticObstacleCount: staticCircles.length,
      staticBoxCount: staticBoxes.length,
      groundReady: Boolean(groundRoot && heightfield),
      groundFilledRatio: heightfield ? Number(heightfield.filledRatio.toFixed(4)) : 0,
      buildingsReady: Boolean(buildingsRoot),
    }),
  };
}
