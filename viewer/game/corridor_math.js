/**
 * Pure geometry, calibration, capsule-rail collision, FOV, and minimap math for
 * Open Vilnius 3D Game 1 (GTA-style Vilnius street walk over chained .spz corridors).
 *
 * Zero external dependencies so it runs natively in browsers and in Node unit tests.
 */

export const BASE_LANDSCAPE_VFOV_DEG = 56;
export const TARGET_PORTRAIT_HFOV_DEG = 68;
export const MAX_VERTICAL_FOV_DEG = 88;

export const DEFAULT_EYE_HEIGHT_M = 1.55;
export const DEFAULT_CORRIDOR_HALF_WIDTH_M = 2.6;
export const WALK_SPEED_MPS = 1.8;
export const SPRINT_SPEED_MPS = 4.5;
export const AUTO_HANDOFF_HI = 0.985;
export const AUTO_HANDOFF_LO = 0.015;
export const HANDOFF_DIRECTION_DOT_MIN = 0.25;
export const MIN_CAMERA_BOOM_M = 1.4;

const EARTH_RADIUS_M = 6371008.8;

export function clamp(value, min, max) {
  return Math.max(min, Math.min(max, value));
}

export function normalizeAngleRad(rad) {
  let a = rad;
  while (a > Math.PI) a -= Math.PI * 2;
  while (a < -Math.PI) a += Math.PI * 2;
  return a;
}

export function computeResponsiveVerticalFov(width, height) {
  if (!Number.isFinite(width) || !Number.isFinite(height) || width <= 0 || height <= 0) {
    return BASE_LANDSCAPE_VFOV_DEG;
  }
  const aspect = width / height;
  const halfTargetRad = (TARGET_PORTRAIT_HFOV_DEG * Math.PI) / 360;
  const neededVfov = (2 * Math.atan(Math.tan(halfTargetRad) / aspect) * 180) / Math.PI;
  return Math.max(BASE_LANDSCAPE_VFOV_DEG, Math.min(MAX_VERTICAL_FOV_DEG, neededVfov));
}

export function computeHorizontalFov(vfovDeg, aspect) {
  if (!Number.isFinite(vfovDeg) || !Number.isFinite(aspect) || aspect <= 0) return BASE_LANDSCAPE_VFOV_DEG;
  const halfVRad = (vfovDeg * Math.PI) / 360;
  return (2 * Math.atan(Math.tan(halfVRad) * aspect) * 180) / Math.PI;
}

/**
 * Pure proper rotation (det = +1) from raw SPZ coordinates into Three.js +Y-up scene space.
 */
export function rawToSceneCoords(pt, upMode = 'colmap') {
  const x = Number(pt[0]) || 0;
  const y = Number(pt[1]) || 0;
  const z = Number(pt[2]) || 0;
  if (upMode === 'colmap') return [x, -y, -z];
  if (upMode === 'zup') return [x, z, -y];
  return [x, y, z];
}

export function isValidWgs84Pair(pair) {
  return (
    Array.isArray(pair) &&
    pair.length === 2 &&
    typeof pair[0] === 'number' &&
    typeof pair[1] === 'number' &&
    Number.isFinite(pair[0]) &&
    Number.isFinite(pair[1]) &&
    pair[0] >= -180 &&
    pair[0] <= 180 &&
    pair[1] >= -90 &&
    pair[1] <= 90
  );
}

export function haversineMeters(a, b) {
  if (!isValidWgs84Pair(a) || !isValidWgs84Pair(b)) return 0;
  const lon1 = (a[0] * Math.PI) / 180;
  const lat1 = (a[1] * Math.PI) / 180;
  const lon2 = (b[0] * Math.PI) / 180;
  const lat2 = (b[1] * Math.PI) / 180;
  const dLat = lat2 - lat1;
  const dLon = lon2 - lon1;
  const sinLat = Math.sin(dLat / 2);
  const sinLon = Math.sin(dLon / 2);
  const h = sinLat * sinLat + Math.cos(lat1) * Math.cos(lat2) * sinLon * sinLon;
  return 2 * EARTH_RADIUS_M * Math.asin(Math.min(1, Math.sqrt(h)));
}

export function computePathWgs84LengthMeters(pathWgs84) {
  if (!Array.isArray(pathWgs84)) return 0;
  const pts = pathWgs84.filter(isValidWgs84Pair);
  if (pts.length < 2) return 0;
  let total = 0;
  for (let i = 1; i < pts.length; i++) {
    total += haversineMeters(pts[i - 1], pts[i]);
  }
  return total;
}

export function projectWgs84ToLocalMeters(lon, lat, refLon, refLat) {
  const cosLat = Math.cos((refLat * Math.PI) / 180);
  const degToRad = Math.PI / 180;
  const eastM = (lon - refLon) * degToRad * EARTH_RADIUS_M * cosLat;
  const northM = (lat - refLat) * degToRad * EARTH_RADIUS_M;
  return { eastM, northM };
}

/**
 * Interpolate WGS84 position and clockwise-from-North bearing (radians) along path_wgs84.
 */
export function interpolatePathWgs84(pathWgs84, t, fallbackPoint = null) {
  const pts = Array.isArray(pathWgs84) ? pathWgs84.filter(isValidWgs84Pair) : [];
  if (pts.length === 0) {
    if (isValidWgs84Pair(fallbackPoint)) {
      return { lon: fallbackPoint[0], lat: fallbackPoint[1], bearingRad: 0, totalMeters: 0 };
    }
    return null;
  }
  if (pts.length === 1) {
    return { lon: pts[0][0], lat: pts[0][1], bearingRad: 0, totalMeters: 0 };
  }
  const cum = [0];
  let total = 0;
  for (let i = 1; i < pts.length; i++) {
    total += haversineMeters(pts[i - 1], pts[i]);
    cum.push(total);
  }
  const clampedT = clamp(Number.isFinite(t) ? t : 0, 0, 1);
  if (total <= 1e-6) {
    return { lon: pts[0][0], lat: pts[0][1], bearingRad: 0, totalMeters: 0 };
  }
  const target = clampedT * total;
  let lo = 0;
  let hi = cum.length - 1;
  while (lo + 1 < hi) {
    const mid = (lo + hi) >> 1;
    if (cum[mid] <= target) lo = mid;
    else hi = mid;
  }
  const segLen = Math.max(cum[hi] - cum[lo], 1e-9);
  const frac = clamp((target - cum[lo]) / segLen, 0, 1);
  const a = pts[lo];
  const b = pts[hi];
  const lon = a[0] + (b[0] - a[0]) * frac;
  const lat = a[1] + (b[1] - a[1]) * frac;

  // Smooth tangent over +/- 6% of path length to reduce GPS vertex jitter on the minimap
  const sampleAt = (dist) => {
    const d = clamp(dist, 0, total);
    let l = 0;
    let r = cum.length - 1;
    while (l + 1 < r) {
      const m = (l + r) >> 1;
      if (cum[m] <= d) l = m;
      else r = m;
    }
    const sl = Math.max(cum[r] - cum[l], 1e-9);
    const f = clamp((d - cum[l]) / sl, 0, 1);
    return [pts[l][0] + (pts[r][0] - pts[l][0]) * f, pts[l][1] + (pts[r][1] - pts[l][1]) * f];
  };
  const win = Math.max(2.0, total * 0.05);
  const pBack = sampleAt(target - win);
  const pFwd = sampleAt(target + win);
  const delta = projectWgs84ToLocalMeters(pFwd[0], pFwd[1], pBack[0], pBack[1]);
  const bearingRad = Math.hypot(delta.eastM, delta.northM) > 1e-4 ? Math.atan2(delta.eastM, delta.northM) : 0;
  return { lon, lat, bearingRad, totalMeters: total };
}

/**
 * Extract valid 3D raw walk path points from scan meta.json framing.
 * Respects authoritative empty framing.walk_path = [] semantics (falls back only when absent).
 */
export function extractRawWalkPoints(meta) {
  const framing = meta && meta.framing;
  let rawPts = [];
  if (framing && Array.isArray(framing.walk_path)) {
    rawPts = framing.walk_path;
  } else if (
    framing &&
    Array.isArray(framing.views) &&
    framing.views.some(v => v && v.name === '03_end_overview')
  ) {
    rawPts = framing.views
      .filter(v => v && v.name !== '03_end_overview' && v.eye)
      .map(v => v.eye);
  }
  return rawPts.filter(
    p => Array.isArray(p) && p.length === 3 && p.every(n => typeof n === 'number' && Number.isFinite(n))
  );
}

/**
 * Build calibrated corridor path structure in Three.js scene space (+Y up).
 */
export function buildCorridorPath(
  scenePoints,
  {
    pathWgs84 = null,
    scaleToMeters = null,
    corridorHalfWidthM = DEFAULT_CORRIDOR_HALF_WIDTH_M,
    eyeHeightM = DEFAULT_EYE_HEIGHT_M,
  } = {}
) {
  const pts = (Array.isArray(scenePoints) ? scenePoints : [])
    .filter(p => Array.isArray(p) && p.length === 3 && p.every(Number.isFinite))
    .map(p => [p[0], p[1], p[2]]);

  // Deduplicate consecutive near-zero segments so tangents stay well-defined
  const clean = [];
  for (const p of pts) {
    if (!clean.length) {
      clean.push(p);
      continue;
    }
    const prev = clean[clean.length - 1];
    const dist = Math.hypot(p[0] - prev[0], p[1] - prev[1], p[2] - prev[2]);
    if (dist > 1e-4) clean.push(p);
  }

  if (clean.length < 2) {
    return null;
  }

  // Compute cumulative 3D and XZ lengths
  const cumLen = [0];
  const cumLenXZ = [0];
  let totalLen = 0;
  let totalLenXZ = 0;
  for (let i = 1; i < clean.length; i++) {
    const a = clean[i - 1];
    const b = clean[i];
    const dx = b[0] - a[0];
    const dy = b[1] - a[1];
    const dz = b[2] - a[2];
    totalLen += Math.hypot(dx, dy, dz);
    totalLenXZ += Math.hypot(dx, dz);
    cumLen.push(totalLen);
    cumLenXZ.push(totalLenXZ);
  }
  if (totalLen <= 1e-4 || totalLenXZ <= 1e-4) {
    return null;
  }

  // Smooth vertical eye profile slightly (3-point moving average) to remove handheld step wobble
  const smoothY = clean.map((p, idx) => {
    const y0 = clean[Math.max(0, idx - 1)][1];
    const y1 = p[1];
    const y2 = clean[Math.min(clean.length - 1, idx + 1)][1];
    return 0.25 * y0 + 0.5 * y1 + 0.25 * y2;
  });

  const wgsLenM = computePathWgs84LengthMeters(pathWgs84);
  let metersPerUnit;
  if (typeof scaleToMeters === 'number' && Number.isFinite(scaleToMeters) && scaleToMeters > 0) {
    metersPerUnit = clamp(scaleToMeters, 0.05, 80.0);
  } else if (wgsLenM > 5.0) {
    metersPerUnit = clamp(wgsLenM / totalLenXZ, 0.05, 80.0);
  } else {
    // Graceful fallback when no WGS84 path is attached
    metersPerUnit = clamp(45.0 / totalLenXZ, 0.2, 40.0);
  }

  const unitsPerMeter = 1.0 / metersPerUnit;
  const halfWidthM = clamp(
    Number.isFinite(corridorHalfWidthM) ? corridorHalfWidthM : DEFAULT_CORRIDOR_HALF_WIDTH_M,
    1.2,
    8.0
  );
  const clampedEyeM = clamp(Number.isFinite(eyeHeightM) ? eyeHeightM : DEFAULT_EYE_HEIGHT_M, 1.0, 2.2);

  return {
    points: clean,
    smoothY,
    cumLen,
    cumLenXZ,
    totalLenScene: totalLen,
    totalLenXZScene: totalLenXZ,
    wgsLenM,
    metersPerUnit,
    unitsPerMeter,
    totalMeters: totalLenXZ * metersPerUnit,
    corridorHalfWidthM: halfWidthM,
    corridorHalfWidthScene: halfWidthM * unitsPerMeter,
    eyeHeightM: clampedEyeM,
    eyeHeightScene: clampedEyeM * unitsPerMeter,
  };
}

/**
 * Sample eye-level position, ground-level Y, and unit horizontal forward tangent at normalized progress t in [0, 1].
 */
export function sampleCorridorAtT(corridor, t) {
  if (!corridor || corridor.points.length < 2) return null;
  const clampedT = clamp(Number.isFinite(t) ? t : 0, 0, 1);
  const target = clampedT * corridor.totalLenXZScene;
  const cum = corridor.cumLenXZ;
  let lo = 0;
  let hi = cum.length - 1;
  while (lo + 1 < hi) {
    const mid = (lo + hi) >> 1;
    if (cum[mid] <= target) lo = mid;
    else hi = mid;
  }
  const segLen = Math.max(cum[hi] - cum[lo], 1e-9);
  const frac = clamp((target - cum[lo]) / segLen, 0, 1);
  const a = corridor.points[lo];
  const b = corridor.points[hi];
  const x = a[0] + (b[0] - a[0]) * frac;
  const eyeY = corridor.smoothY[lo] + (corridor.smoothY[hi] - corridor.smoothY[lo]) * frac;
  const z = a[2] + (b[2] - a[2]) * frac;
  const groundY = eyeY - corridor.eyeHeightScene;

  // Smooth horizontal forward tangent across a small window along the path
  const sampleXZ = (u) => {
    const d = clamp(u, 0, 1) * corridor.totalLenXZScene;
    let l = 0;
    let r = cum.length - 1;
    while (l + 1 < r) {
      const m = (l + r) >> 1;
      if (cum[m] <= d) l = m;
      else r = m;
    }
    const sl = Math.max(cum[r] - cum[l], 1e-9);
    const f = clamp((d - cum[l]) / sl, 0, 1);
    const p0 = corridor.points[l];
    const p1 = corridor.points[r];
    return [p0[0] + (p1[0] - p0[0]) * f, p0[2] + (p1[2] - p0[2]) * f];
  };
  const pBack = sampleXZ(clampedT - 0.03);
  const pFwd = sampleXZ(clampedT + 0.06);
  let tx = pFwd[0] - pBack[0];
  let tz = pFwd[1] - pBack[1];
  let tLen = Math.hypot(tx, tz);
  if (tLen < 1e-6) {
    tx = b[0] - a[0];
    tz = b[2] - a[2];
    tLen = Math.hypot(tx, tz);
  }
  if (tLen < 1e-6) {
    tx = 0;
    tz = -1;
  } else {
    tx /= tLen;
    tz /= tLen;
  }
  return { x, eyeY, groundY, z, tx, tz, t: clampedT };
}

/**
 * Project horizontal (x, z) onto the nearest point on the corridor XZ polyline.
 */
export function projectXZToCorridor(corridor, x, z) {
  if (!corridor || corridor.points.length < 2) return null;
  const pts = corridor.points;
  const cum = corridor.cumLenXZ;
  let bestDistSq = Infinity;
  let bestAlong = 0;
  let bestCx = pts[0][0];
  let bestCz = pts[0][2];
  let bestEyeY = corridor.smoothY[0];
  let bestTx = 0;
  let bestTz = -1;

  for (let i = 1; i < pts.length; i++) {
    const a = pts[i - 1];
    const b = pts[i];
    const abx = b[0] - a[0];
    const abz = b[2] - a[2];
    const lenSq = abx * abx + abz * abz;
    if (lenSq <= 1e-10) continue;
    const apx = x - a[0];
    const apz = z - a[2];
    const u = clamp((apx * abx + apz * abz) / lenSq, 0, 1);
    const cx = a[0] + abx * u;
    const cz = a[2] + abz * u;
    const dx = x - cx;
    const dz = z - cz;
    const dSq = dx * dx + dz * dz;
    if (dSq < bestDistSq) {
      bestDistSq = dSq;
      const segLen = Math.sqrt(lenSq);
      bestAlong = cum[i - 1] + u * segLen;
      bestCx = cx;
      bestCz = cz;
      bestEyeY = corridor.smoothY[i - 1] + (corridor.smoothY[i] - corridor.smoothY[i - 1]) * u;
      bestTx = abx / segLen;
      bestTz = abz / segLen;
    }
  }

  const lateralDistScene = Math.sqrt(bestDistSq);
  const t = clamp(bestAlong / corridor.totalLenXZScene, 0, 1);
  // Right-hand perpendicular to (tx, tz) in XZ plane is (-tz, tx)
  const rightX = -bestTz;
  const rightZ = bestTx;
  const lateralSignedScene = (x - bestCx) * rightX + (z - bestCz) * rightZ;

  return {
    t,
    alongScene: bestAlong,
    cx: bestCx,
    cz: bestCz,
    eyeY: bestEyeY,
    groundY: bestEyeY - corridor.eyeHeightScene,
    tx: bestTx,
    tz: bestTz,
    lateralDistScene,
    lateralSignedScene,
  };
}

/**
 * Capsule-rail collision: clamps horizontal position (x, z) inside corridor half-width around walk_path.
 */
export function constrainToCorridor(corridor, x, z, maxHalfWidthScene = null) {
  const proj = projectXZToCorridor(corridor, x, z);
  if (!proj) return null;
  const limit =
    typeof maxHalfWidthScene === 'number' && Number.isFinite(maxHalfWidthScene) && maxHalfWidthScene > 0
      ? maxHalfWidthScene
      : corridor.corridorHalfWidthScene;

  let outX = x;
  let outZ = z;
  let clamped = false;
  if (proj.lateralDistScene > limit && proj.lateralDistScene > 1e-8) {
    const scale = limit / proj.lateralDistScene;
    outX = proj.cx + (x - proj.cx) * scale;
    outZ = proj.cz + (z - proj.cz) * scale;
    clamped = true;
  }
  return {
    x: outX,
    z: outZ,
    eyeY: proj.eyeY,
    groundY: proj.groundY,
    t: proj.t,
    tx: proj.tx,
    tz: proj.tz,
    clamped,
    lateralDistScene: clamped ? limit : proj.lateralDistScene,
    lateralDistM: (clamped ? limit : proj.lateralDistScene) * corridor.metersPerUnit,
  };
}

/**
 * Constrain 3rd-person camera boom inside the corridor rail envelope without collapsing into the avatar.
 * Slides the desired boom laterally into the corridor envelope first, then preserves minimum
 * horizontal clearance from the focus/avatar along the corridor tangent when the player stands on a rail.
 */
export function computeConstrainedCameraPos(
  corridor,
  focusX,
  focusY,
  focusZ,
  desiredX,
  desiredY,
  desiredZ,
  camHalfWidthScene = null
) {
  if (!corridor) {
    return { x: desiredX, y: desiredY, z: desiredZ, pullFactor: 1.0 };
  }
  const limit =
    typeof camHalfWidthScene === 'number' && Number.isFinite(camHalfWidthScene) && camHalfWidthScene > 0
      ? camHalfWidthScene
      : corridor.corridorHalfWidthScene * 0.9;

  const endProj = projectXZToCorridor(corridor, desiredX, desiredZ);
  if (endProj && endProj.lateralDistScene <= limit) {
    return { x: desiredX, y: desiredY, z: desiredZ, pullFactor: 1.0 };
  }

  // Slide desired camera position laterally inward to the corridor camera envelope
  const slid = constrainToCorridor(corridor, desiredX, desiredZ, limit);
  let camX = slid ? slid.x : desiredX;
  let camZ = slid ? slid.z : desiredZ;
  let camY = desiredY;

  const rawBoomXZ = Math.hypot(desiredX - focusX, desiredZ - focusZ);
  const minBoomScene = Math.min(rawBoomXZ, MIN_CAMERA_BOOM_M * corridor.unitsPerMeter);
  const slidDistXZ = Math.hypot(camX - focusX, camZ - focusZ);

  // If sliding straight to the rail collapses boom distance (e.g. facing straight away from a wall),
  // step the camera along the corridor tangent inside the envelope to maintain clearance from the avatar.
  if (slid && slidDistXZ < minBoomScene && minBoomScene > 1e-6) {
    const bx = desiredX - focusX;
    const bz = desiredZ - focusZ;
    const tanSign = (bx * slid.tx + bz * slid.tz) >= 0 ? 1 : -1;
    const candA = constrainToCorridor(
      corridor,
      camX + slid.tx * tanSign * minBoomScene,
      camZ + slid.tz * tanSign * minBoomScene,
      limit
    );
    const candB = constrainToCorridor(
      corridor,
      camX - slid.tx * tanSign * minBoomScene,
      camZ - slid.tz * tanSign * minBoomScene,
      limit
    );
    const dA = candA ? Math.hypot(candA.x - focusX, candA.z - focusZ) : 0;
    const dB = candB ? Math.hypot(candB.x - focusX, candB.z - focusZ) : 0;
    const best = dA >= dB ? candA : candB;
    if (best && Math.max(dA, dB) > slidDistXZ) {
      camX = best.x;
      camZ = best.z;
    }
  }

  const finalDistXZ = Math.hypot(camX - focusX, camZ - focusZ);
  const pullFactor = rawBoomXZ > 1e-6 ? clamp(finalDistXZ / rawBoomXZ, 0, 1) : 1.0;
  return { x: camX, y: camY, z: camZ, pullFactor };
}

/**
 * Pure decision function for automatic corridor-boundary handoff while walking.
 * Returns { targetScanId, direction } or null when threshold, heading, neighbor, or cooldown guards reject.
 */
export function evaluateBoundaryHandoff({
  walkT,
  moveX,
  moveZ,
  tx,
  tz,
  prevScanId = null,
  nextScanId = null,
  nowMs = 0,
  cooldownUntilMs = 0,
  transitionPending = false,
}) {
  if (transitionPending || nowMs < cooldownUntilMs) return null;
  if (!Number.isFinite(walkT)) return null;
  const moveLen = Math.hypot(moveX, moveZ);
  const tanLen = Math.hypot(tx, tz);
  if (moveLen <= 1e-6 || tanLen <= 1e-6) return null;
  const alongDot = (moveX * tx + moveZ * tz) / (moveLen * tanLen);
  if (walkT >= AUTO_HANDOFF_HI && nextScanId && alongDot > HANDOFF_DIRECTION_DOT_MIN) {
    return { targetScanId: nextScanId, direction: 1 };
  }
  if (walkT <= AUTO_HANDOFF_LO && prevScanId && alongDot < -HANDOFF_DIRECTION_DOT_MIN) {
    return { targetScanId: prevScanId, direction: -1 };
  }
  return null;
}

/**
 * Compute clockwise-from-North geographic heading (radians) for the heading-up GTA minimap
 * by aligning the local corridor forward tangent at progress t to path_wgs84's bearing at t.
 */
export function computeCameraGeoBearingRad(corridor, pathWgs84, t, camForwardX, camForwardZ) {
  const geo = interpolatePathWgs84(pathWgs84, t);
  const pathBearing = geo ? geo.bearingRad : 0;
  if (!corridor) return pathBearing;
  const sample = sampleCorridorAtT(corridor, t);
  if (!sample) return pathBearing;
  const camLen = Math.hypot(camForwardX, camForwardZ);
  if (camLen < 1e-6) return pathBearing;
  // Clockwise angle from -Z in Three.js XZ matches clockwise-from-North compass handedness
  const corridorAngle = Math.atan2(sample.tx, -sample.tz);
  const camAngle = Math.atan2(camForwardX / camLen, -camForwardZ / camLen);
  const yawDelta = normalizeAngleRad(camAngle - corridorAngle);
  return normalizeAngleRad(pathBearing + yawDelta);
}

/**
 * Pick initial scan for Game 1: honor requested ?scan=, otherwise start at the head
 * of a linked multi-block corridor so the player can walk seamlessly across blocks.
 */
export function pickDefaultGameScanId(scans, requestedScanId = null) {
  if (!Array.isArray(scans) || scans.length === 0) return null;
  if (requestedScanId && scans.some(s => s && s.scan_id === requestedScanId)) {
    return requestedScanId;
  }
  const corridorHead = scans.find(s => s && !s.prev_scan_id && s.next_scan_id);
  if (corridorHead) return corridorHead.scan_id;
  const anyLinked = scans.find(s => s && (s.next_scan_id || s.prev_scan_id));
  if (anyLinked) return anyLinked.scan_id;
  return scans[0].scan_id;
}

/**
 * Compute entry progress t in [0, 1] when crossing between linked corridor blocks,
 * honoring optional overlap_t_start / overlap_t_end and staying clear of immediate re-trigger bands.
 */
export function computeEntryProgress(meta, direction) {
  if (direction > 0) {
    const raw = meta && typeof meta.overlap_t_start === 'number' ? meta.overlap_t_start : null;
    if (raw !== null && Number.isFinite(raw)) return clamp(raw, 0.06, 0.45);
    return 0.08;
  }
  if (direction < 0) {
    const raw = meta && typeof meta.overlap_t_end === 'number' ? meta.overlap_t_end : null;
    if (raw !== null && Number.isFinite(raw)) return clamp(raw, 0.55, 0.94);
    return 0.92;
  }
  return 0.08;
}
