/**
 * Pure ES module for connected-surface walk navigation & exact 2D wall-segment collision.
 *
 * Key invariants:
 *  - Keeps `terrain` and `bridge_deck` as explicit navigation surfaces; entering `bridge_deck`
 *    requires BOTH a small elevation delta AND being inside an approach zone so a rising sloped
 *    embankment underneath Žaliasis tiltas can never lift a walker through the bridge underside.
 *  - Collides against actual 2D building facade wall segments extracted from `buildings_lod2.glb`
 *    (zero invisible axis-aligned bbox walls along diagonal streets like Gedimino pr.), with
 *    wall-tunneling rejection and a hard cap on per-step push-out displacement.
 */

export const SURFACE_TERRAIN = "terrain";
export const SURFACE_BRIDGE = "bridge_deck";

export function createTerrainGridSampler({ heights, minX, minZ, step, nx, nz }) {
  return function sampleTerrainY(x, z) {
    const fx = (x - minX) / step;
    const fz = (z - minZ) / step;
    if (fx < 0 || fz < 0 || fx > nx - 1 || fz > nz - 1) return null;
    const ix = Math.min(nx - 2, Math.floor(fx));
    const iz = Math.min(nz - 2, Math.floor(fz));
    const tx = fx - ix;
    const tz = fz - iz;
    const h00 = heights[iz * nx + ix];
    const h10 = heights[iz * nx + (ix + 1)];
    const h01 = heights[(iz + 1) * nx + ix];
    const h11 = heights[(iz + 1) * nx + (ix + 1)];
    if (!Number.isFinite(h00) || !Number.isFinite(h10) || !Number.isFinite(h01) || !Number.isFinite(h11)) {
      const nearest = heights[Math.round(fz) * nx + Math.round(fx)];
      return Number.isFinite(nearest) ? nearest : null;
    }
    const h0 = h00 * (1 - tx) + h10 * tx;
    const h1 = h01 * (1 - tx) + h11 * tx;
    return h0 * (1 - tz) + h1 * tz;
  };
}

/**
 * Extract deduplicated vertical facade 2D wall segments `{ x0, z0, x1, z1, minY, maxY }`
 * directly from triangle mesh buffers (`buildings_lod2.glb` wall nodes).
 */
export function extractWallSegmentsFromMeshes(meshBuffers, { minEdgeLengthM = 0.2, maxAbsNormalY = 0.45 } = {}) {
  const dedup = new Map();
  const minLenSq = minEdgeLengthM * minEdgeLengthM;

  for (let m = 0; m < meshBuffers.length; m++) {
    const { positions, indices, isRoof } = meshBuffers[m];
    if (isRoof || !positions || positions.length < 9) continue;
    const triCount = indices ? Math.floor(indices.length / 3) : Math.floor(positions.length / 9);

    for (let t = 0; t < triCount; t++) {
      const i0 = indices ? indices[t * 3] : t * 3;
      const i1 = indices ? indices[t * 3 + 1] : t * 3 + 1;
      const i2 = indices ? indices[t * 3 + 2] : t * 3 + 2;

      const x0 = positions[i0 * 3];
      const y0 = positions[i0 * 3 + 1];
      const z0 = positions[i0 * 3 + 2];
      const x1 = positions[i1 * 3];
      const y1 = positions[i1 * 3 + 1];
      const z1 = positions[i1 * 3 + 2];
      const x2 = positions[i2 * 3];
      const y2 = positions[i2 * 3 + 1];
      const z2 = positions[i2 * 3 + 2];

      // Skip near-horizontal triangles (roofs, terraces, floors)
      const ux = x1 - x0;
      const uy = y1 - y0;
      const uz = z1 - z0;
      const vx = x2 - x0;
      const vy = y2 - y0;
      const vz = z2 - z0;
      const nx = uy * vz - uz * vy;
      const ny = uz * vx - ux * vz;
      const nz = ux * vy - uy * vx;
      const nLen = Math.hypot(nx, ny, nz);
      if (nLen < 1e-6 || Math.abs(ny) / nLen >= maxAbsNormalY) continue;

      const minY = Math.min(y0, y1, y2);
      const maxY = Math.max(y0, y1, y2);
      if (maxY - minY < 0.2) continue;

      // Pick the longest horizontal projection among the triangle's 3 edges (the true facade line)
      const e01 = (x1 - x0) * (x1 - x0) + (z1 - z0) * (z1 - z0);
      const e12 = (x2 - x1) * (x2 - x1) + (z2 - z1) * (z2 - z1);
      const e20 = (x0 - x2) * (x0 - x2) + (z0 - z2) * (z0 - z2);

      let ax, az, bx, bz, bestSq;
      if (e01 >= e12 && e01 >= e20) {
        ax = x0; az = z0; bx = x1; bz = z1; bestSq = e01;
      } else if (e12 >= e20) {
        ax = x1; az = z1; bx = x2; bz = z2; bestSq = e12;
      } else {
        ax = x2; az = z2; bx = x0; bz = z0; bestSq = e20;
      }
      if (bestSq < minLenSq) continue;

      // Canonical key (5 cm quantization) merges co-located triangle edges of the same wall panel
      const qax = Math.round(ax * 20);
      const qaz = Math.round(az * 20);
      const qbx = Math.round(bx * 20);
      const qbz = Math.round(bz * 20);
      const key =
        qax < qbx || (qax === qbx && qaz <= qbz)
          ? `${qax},${qaz}:${qbx},${qbz}`
          : `${qbx},${qbz}:${qax},${qaz}`;

      const existing = dedup.get(key);
      if (existing) {
        if (minY < existing.minY) existing.minY = minY;
        if (maxY > existing.maxY) existing.maxY = maxY;
      } else {
        dedup.set(key, { x0: ax, z0: az, x1: bx, z1: bz, minY, maxY });
      }
    }
  }

  return Array.from(dedup.values());
}

export function buildWallSegmentSpatialIndex(segments, cellSize = 24) {
  const cells = new Map();
  for (let i = 0; i < segments.length; i++) {
    const s = segments[i];
    const cx0 = Math.floor(Math.min(s.x0, s.x1) / cellSize);
    const cx1 = Math.floor(Math.max(s.x0, s.x1) / cellSize);
    const cz0 = Math.floor(Math.min(s.z0, s.z1) / cellSize);
    const cz1 = Math.floor(Math.max(s.z0, s.z1) / cellSize);
    for (let cx = cx0; cx <= cx1; cx++) {
      for (let cz = cz0; cz <= cz1; cz++) {
        const key = `${cx},${cz}`;
        let list = cells.get(key);
        if (!list) {
          list = [];
          cells.set(key, list);
        }
        list.push(i);
      }
    }
  }
  return { segments, cells, cellSize };
}

export function queryNearbyWallSegments(wallIndex, x, z, radius = 1.0) {
  if (!wallIndex || !wallIndex.cells) return [];
  const { segments, cells, cellSize } = wallIndex;
  const cx0 = Math.floor((x - radius) / cellSize);
  const cx1 = Math.floor((x + radius) / cellSize);
  const cz0 = Math.floor((z - radius) / cellSize);
  const cz1 = Math.floor((z + radius) / cellSize);
  const seen = new Set();
  const out = [];
  for (let cx = cx0; cx <= cx1; cx++) {
    for (let cz = cz0; cz <= cz1; cz++) {
      const list = cells.get(`${cx},${cz}`);
      if (!list) continue;
      for (let i = 0; i < list.length; i++) {
        const idx = list[i];
        if (!seen.has(idx)) {
          seen.add(idx);
          out.push(segments[idx]);
        }
      }
    }
  }
  return out;
}

export function pointToSegmentDistanceSq2D(px, pz, s) {
  const sx = s.x1 - s.x0;
  const sz = s.z1 - s.z0;
  const lenSq = sx * sx + sz * sz;
  let t = 0;
  if (lenSq > 1e-10) {
    t = Math.max(0, Math.min(1, ((px - s.x0) * sx + (pz - s.z0) * sz) / lenSq));
  }
  const cx = s.x0 + sx * t;
  const cz = s.z0 + sz * t;
  const dx = px - cx;
  const dz = pz - cz;
  return { distSq: dx * dx + dz * dz, dx, dz, cx, cz };
}

function segmentsIntersect2D(ax, az, bx, bz, cx, cz, dx, dz) {
  const cross = (px, pz, qx, qz, rx, rz) => (qx - px) * (rz - pz) - (qz - pz) * (rx - px);
  const d1 = cross(cx, cz, dx, dz, ax, az);
  const d2 = cross(cx, cz, dx, dz, bx, bz);
  const d3 = cross(ax, az, bx, bz, cx, cz);
  const d4 = cross(ax, az, bx, bz, dx, dz);
  return ((d1 > 0 && d2 < 0) || (d1 < 0 && d2 > 0)) && ((d3 > 0 && d4 < 0) || (d3 < 0 && d4 > 0));
}

/**
 * Push a circular pedestrian footprint out of nearby building facade wall segments whose
 * vertical extent overlaps the player. Re-queries the grid on every pass and strictly caps
 * total push-out displacement so a player can never teleport across a street.
 */
export function resolveWallSegmentCollision(
  x,
  z,
  footY,
  wallIndex,
  { playerRadius = 0.48, playerHeight = 1.75, maxDisplacementM = 1.25 } = {},
) {
  if (!wallIndex || !wallIndex.segments || wallIndex.segments.length === 0) {
    return { x, z, collided: false };
  }

  let px = x;
  let pz = z;
  let collided = false;
  const rSq = playerRadius * playerRadius;

  for (let pass = 0; pass < 3; pass++) {
    const nearby = queryNearbyWallSegments(wallIndex, px, pz, playerRadius + 0.5);
    if (nearby.length === 0) break;
    let movedThisPass = false;

    for (let i = 0; i < nearby.length; i++) {
      const s = nearby[i];
      if (footY + playerHeight <= s.minY + 0.15 || footY >= s.maxY - 0.15) continue;

      const hit = pointToSegmentDistanceSq2D(px, pz, s);
      if (hit.distSq >= rSq) continue;

      collided = true;
      movedThisPass = true;
      if (hit.distSq > 1e-10) {
        const dist = Math.sqrt(hit.distSq);
        const push = playerRadius - dist;
        px += (hit.dx / dist) * push;
        pz += (hit.dz / dist) * push;
      } else {
        // Exactly on segment: push along segment perpendicular
        const sx = s.x1 - s.x0;
        const sz = s.z1 - s.z0;
        const sLen = Math.max(1e-6, Math.hypot(sx, sz));
        px += (-sz / sLen) * playerRadius;
        pz += (sx / sLen) * playerRadius;
      }
    }
    if (!movedThisPass) break;
  }

  // Cap total per-step displacement to prevent single-frame teleportation
  const totalDx = px - x;
  const totalDz = pz - z;
  const totalDist = Math.hypot(totalDx, totalDz);
  if (totalDist > maxDisplacementM) {
    const scale = maxDisplacementM / totalDist;
    px = x + totalDx * scale;
    pz = z + totalDz * scale;
  }

  return { x: px, z: pz, collided };
}

/**
 * Create an approach-zone predicate for a bridge given its north/south entrance centers.
 */
export function createBridgeApproachPredicate(approachPoints, radiusM = 18.0) {
  const rSq = radiusM * radiusM;
  return function isBridgeApproach(x, z) {
    for (let i = 0; i < approachPoints.length; i++) {
      const dx = x - approachPoints[i].x;
      const dz = z - approachPoints[i].z;
      if (dx * dx + dz * dz <= rSq) return true;
    }
    return false;
  };
}

/**
 * Resolve one horizontal walk step with connected-surface transitions (`terrain` <-> `bridge_deck`),
 * Neris water embankment clamping, exact facade wall-segment collision, and wall-tunneling prevention.
 */
export function stepConnectedWalk(
  state,
  dx,
  dz,
  {
    sampleTerrainY,
    sampleBridgeY,
    sampleWaterY,
    isBridgeApproach = null,
    wallIndex = null,
    worldBounds = null,
    playerRadius = 0.48,
    playerHeight = 1.75,
    bridgeApproachDeltaM = 1.05,
    bridgeStepOffDeltaM = 1.25,
    waterClearanceM = 0.18,
    maxDisplacementM = 1.25,
  },
) {
  let targetX = state.x + dx;
  let targetZ = state.z + dz;
  if (worldBounds) {
    targetX = Math.max(worldBounds.minX, Math.min(worldBounds.maxX, targetX));
    targetZ = Math.max(worldBounds.minZ, Math.min(worldBounds.maxZ, targetZ));
  }

  const attempt = (candX, candZ) => {
    // Reject tunneling straight through a facade wall segment on large movement steps
    if (wallIndex && Math.hypot(candX - state.x, candZ - state.z) > 1e-4) {
      const midX = (state.x + candX) * 0.5;
      const midZ = (state.z + candZ) * 0.5;
      const halfStep = Math.hypot(candX - state.x, candZ - state.z) * 0.5 + playerRadius;
      const nearby = queryNearbyWallSegments(wallIndex, midX, midZ, halfStep);
      for (let i = 0; i < nearby.length; i++) {
        const s = nearby[i];
        if (state.y + playerHeight <= s.minY + 0.15 || state.y >= s.maxY - 0.15) continue;
        if (segmentsIntersect2D(state.x, state.z, candX, candZ, s.x0, s.z0, s.x1, s.z1)) {
          return { ok: false, blockedBy: "building_wall" };
        }
      }
    }

    const col = resolveWallSegmentCollision(candX, candZ, state.y, wallIndex, {
      playerRadius,
      playerHeight,
      maxDisplacementM,
    });
    const x = col.x;
    const z = col.z;
    const terrainY = sampleTerrainY ? sampleTerrainY(x, z) : null;
    const bridgeY = sampleBridgeY ? sampleBridgeY(x, z) : null;
    const waterY = sampleWaterY ? sampleWaterY(x, z) : null;

    if (state.surface === SURFACE_BRIDGE) {
      if (bridgeY !== null) {
        return { ok: true, x, z, y: bridgeY, surface: SURFACE_BRIDGE, blockedBy: null, collided: col.collided };
      }
      // Left bridge polygon: only permit exit to terrain near approach elevation (prevents clipping off parapets)
      if (terrainY !== null && Math.abs(terrainY - state.y) <= bridgeStepOffDeltaM) {
        if (waterY !== null && terrainY <= waterY + waterClearanceM) {
          return { ok: false, blockedBy: "water" };
        }
        return { ok: true, x, z, y: terrainY, surface: SURFACE_TERRAIN, blockedBy: null, collided: col.collided };
      }
      return { ok: false, blockedBy: "bridge_parapet" };
    }

    // Current surface is SURFACE_TERRAIN
    const approachAllowed = isBridgeApproach ? isBridgeApproach(x, z) : true;
    if (terrainY === null) {
      if (bridgeY !== null && approachAllowed && Math.abs(bridgeY - state.y) <= bridgeApproachDeltaM) {
        return { ok: true, x, z, y: bridgeY, surface: SURFACE_BRIDGE, blockedBy: null, collided: col.collided };
      }
      return { ok: false, blockedBy: "out_of_bounds" };
    }

    // Transition onto bridge_deck ONLY inside a real street approach zone at matching height
    // (never lift a walker through the bridge underside on a rising sloped riverbank!)
    if (
      bridgeY !== null &&
      approachAllowed &&
      Math.abs(bridgeY - terrainY) <= bridgeApproachDeltaM &&
      Math.abs(bridgeY - state.y) <= bridgeApproachDeltaM + 0.35
    ) {
      return { ok: true, x, z, y: bridgeY, surface: SURFACE_BRIDGE, blockedBy: null, collided: col.collided };
    }

    if (waterY !== null && terrainY <= waterY + waterClearanceM) {
      return { ok: false, blockedBy: "water" };
    }

    return { ok: true, x, z, y: terrainY, surface: SURFACE_TERRAIN, blockedBy: null, collided: col.collided };
  };

  const res = attempt(targetX, targetZ);
  if (res.ok) return res;

  // Slide along X or Z axis when blocked by a wall, bridge parapet, or riverbank
  const slideX = Math.abs(dx) > 1e-6 ? attempt(targetX, state.z) : { ok: false };
  if (slideX.ok) return slideX;

  const slideZ = Math.abs(dz) > 1e-6 ? attempt(state.x, targetZ) : { ok: false };
  if (slideZ.ok) return slideZ;

  return {
    ok: false,
    x: state.x,
    z: state.z,
    y: state.y,
    surface: state.surface,
    blockedBy: res.blockedBy || "blocked",
    collided: false,
  };
}
