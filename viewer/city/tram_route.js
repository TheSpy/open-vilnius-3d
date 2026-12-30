/**
 * Simulated Žaliasis tiltas → Katedra tram corridor & kinematics.
 *
 * IMPORTANT ARCHITECTURAL BOUNDARY:
 * This tram route and vehicle simulation are a SIMULATED DEMO OVERLAY living strictly
 * inside `viewer/city/`. They are NEVER written into the canonical CC BY 4.0 measured
 * open dataset (`data/build/open_city_v1/`).
 *
 * All control coordinates are expressed in authoritative EPSG:3346 (E, N) metres verified
 * against the 995 GRPK footprints (>= 6.85 m minimum clearance along the rendered 1,247.9 m
 * Catmull-Rom spline) and transformed into local glTF ENU metres using `dataset_manifest.json`'s origin.
 */

export const SIMULATED_PROPOSAL = true;
export const SIMULATED_LABEL = "Simulated Žaliasis tiltas → Katedra Tram Proposal (Demo Overlay)";

/**
 * Control waypoints in EPSG:3346 (Easting, Northing) metres:
 * Kalvarijų g. → Žaliasis tiltas (LiDAR-aligned centerline) → Vilniaus g. → Gedimino pr. → Vinco Kudirkos a. → Katedros a.
 */
export const TRAM_CONTROL_POINTS_EPSG3346 = Object.freeze([
  { e: 582564.0, n: 6062580.0, bridge: false }, // 0: Kalvarijų g. north terminus
  { e: 582552.0, n: 6062535.0, bridge: false }, // 1: Žaliasis tiltas N stop
  { e: 582539.0, n: 6062482.0, bridge: true },  // 2: Bridge north approach
  { e: 582524.5, n: 6062466.0, bridge: true },  // 3: Bridge north abutment
  { e: 582520.5, n: 6062442.0, bridge: true },  // 4: Bridge north quarter
  { e: 582518.0, n: 6062420.0, bridge: true },  // 5: Bridge mid-span crest
  { e: 582515.0, n: 6062398.0, bridge: true },  // 6: Bridge south quarter
  { e: 582509.5, n: 6062373.0, bridge: true },  // 7: Bridge south abutment
  { e: 582493.5, n: 6062358.0, bridge: true },  // 8: Bridge south approach
  { e: 582492.0, n: 6062310.0, bridge: false }, // 9: Opera / Žaliasis tiltas S stop
  { e: 582498.0, n: 6062230.0, bridge: false }, // 10: A. Vienuolio / Opera plaza
  { e: 582502.0, n: 6062140.0, bridge: false }, // 11: Vilniaus g. north
  { e: 582502.0, n: 6062088.0, bridge: false }, // 12: Vilniaus g. entry
  { e: 582510.0, n: 6062068.0, bridge: false }, // 13: Vilniaus g. curve
  { e: 582524.0, n: 6062044.0, bridge: false }, // 14: Vilniaus g. canyon north
  { e: 582520.0, n: 6062018.0, bridge: false }, // 15: Vilniaus g. canyon mid
  { e: 582513.0, n: 6061985.0, bridge: false }, // 16: Vilniaus g. south
  { e: 582506.0, n: 6061950.0, bridge: false }, // 17: Vilniaus g. × Gedimino pr.
  { e: 582530.0, n: 6061932.0, bridge: false }, // 18: Gedimino pr. west
  { e: 582575.0, n: 6061918.0, bridge: false }, // 19: Vinco Kudirkos a. stop
  { e: 582640.0, n: 6061902.0, bridge: false }, // 20: Gedimino pr. mid-west
  { e: 582725.0, n: 6061877.0, bridge: false }, // 21: Gedimino pr. mid
  { e: 582815.0, n: 6061851.0, bridge: false }, // 22: Gedimino pr. mid-east
  { e: 582895.0, n: 6061826.0, bridge: false }, // 23: Gedimino pr. east
  { e: 582935.0, n: 6061812.0, bridge: false }, // 24: Katedros a. entry
  { e: 582940.0, n: 6061770.0, bridge: false }, // 25: Bell Tower west bend
  { e: 582965.0, n: 6061742.0, bridge: false }, // 26: Katedros a. esplanade
  { e: 583020.0, n: 6061740.0, bridge: false }, // 27: Katedros a. terminus
]);

export const TRAM_STOPS_EPSG3346 = Object.freeze([
  { id: "zaliasis_north", name: "Žaliasis tiltas (Š)", subtitle: "Kalvarijų g.", e: 582552.0, n: 6062535.0, side: 1 },
  { id: "opera", name: "Operos teatras", subtitle: "Žaliasis tiltas (P)", e: 582492.0, n: 6062310.0, side: 1 },
  { id: "vilniaus_g", name: "Vilniaus g.", subtitle: "Senamiestis", e: 582520.0, n: 6062018.0, side: -1 },
  { id: "kudirkos_a", name: "V. Kudirkos aikštė", subtitle: "Gedimino pr.", e: 582575.0, n: 6061918.0, side: -1 },
  { id: "katedros_a", name: "Katedros aikštė", subtitle: "Arkikatedra (Galinė)", e: 583008.0, n: 6061741.0, side: -1 },
]);

export const VILNIUS_LANDMARKS = Object.freeze([
  {
    id: "zaliasis_bridge",
    label: "Žaliasis tiltas",
    e: 582522.0,
    n: 6062384.0,
    yawDeg: 18,
    pitchDeg: -5,
    preferBridge: true,
    note: "On Žaliasis tiltas east sidewalk looking diagonally across the bridge & Neris toward Šnipiškės",
  },
  {
    id: "vilniaus_street",
    label: "Vilniaus g.",
    e: 582519.0,
    n: 6062028.0,
    yawDeg: 170,
    pitchDeg: -3,
    preferBridge: false,
    note: "Historic Vilniaus g. canyon toward Gedimino pr.",
  },
  {
    id: "kudirkos_square",
    label: "V. Kudirkos a.",
    e: 582572.0,
    n: 6061926.0,
    yawDeg: -107,
    pitchDeg: -2,
    preferBridge: false,
    note: "Gedimino pr. boulevard facing Katedros aikštė",
  },
  {
    id: "cathedral_square",
    label: "Katedros a.",
    e: 582968.0,
    n: 6061748.0,
    yawDeg: -46,
    pitchDeg: 5,
    preferBridge: false,
    note: "Katedros aikštė facing Vilnius Cathedral, Bell Tower & Gediminas Hill",
  },
  {
    id: "under_bridge",
    label: "Neris Under Bridge",
    e: 582534.0,
    n: 6062462.0,
    yawDeg: 158,
    pitchDeg: 12,
    preferBridge: false,
    note: "North Neris embankment directly beneath Žaliasis tiltas (tests separate terrain surface)",
  },
]);

export function epsg3346ToGltfXZ(e, n, originEN) {
  return {
    x: e - originEN[0],
    z: -(n - originEN[1]),
  };
}

function catmullRom1D(p0, p1, p2, p3, t) {
  const t2 = t * t;
  const t3 = t2 * t;
  return (
    0.5 *
    (2 * p1 +
      (-p0 + p2) * t +
      (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 +
      (-p0 + 3 * p1 - 3 * p2 + p3) * t3)
  );
}

/**
 * Build an arc-length-parameterized 3D tram track along the verified EPSG:3346 corridor.
 * `sampleSurfaceY(x, z, preferBridge)` returns local glTF Y in metres.
 */
export function buildTramTrack(originEN, sampleSurfaceY, { spacingM = 1.5, railHeightOffsetM = 0.04 } = {}) {
  const ctrl = TRAM_CONTROL_POINTS_EPSG3346.map((p) => {
    const xz = epsg3346ToGltfXZ(p.e, p.n, originEN);
    return { x: xz.x, z: xz.z, bridge: p.bridge };
  });

  // Dense Catmull-Rom oversampling
  const dense = [];
  const substeps = 12;
  for (let i = 0; i < ctrl.length - 1; i++) {
    const p0 = ctrl[Math.max(0, i - 1)];
    const p1 = ctrl[i];
    const p2 = ctrl[i + 1];
    const p3 = ctrl[Math.min(ctrl.length - 1, i + 2)];
    for (let k = 0; k < substeps; k++) {
      if (i > 0 && k === 0) continue;
      const t = k / substeps;
      dense.push({
        x: catmullRom1D(p0.x, p1.x, p2.x, p3.x, t),
        z: catmullRom1D(p0.z, p1.z, p2.z, p3.z, t),
        bridge: Boolean(p1.bridge && p2.bridge),
      });
    }
  }
  const lastCtrl = ctrl[ctrl.length - 1];
  dense.push({ x: lastCtrl.x, z: lastCtrl.z, bridge: Boolean(lastCtrl.bridge) });

  // Arc-length accumulation & uniform resampling
  const cum = [0];
  for (let i = 1; i < dense.length; i++) {
    const dx = dense[i].x - dense[i - 1].x;
    const dz = dense[i].z - dense[i - 1].z;
    cum.push(cum[i - 1] + Math.hypot(dx, dz));
  }
  const totalLen = cum[cum.length - 1];
  const count = Math.max(2, Math.round(totalLen / spacingM));

  const samples = [];
  let seg = 0;
  for (let i = 0; i <= count; i++) {
    const targetS = (i / count) * totalLen;
    while (seg < cum.length - 2 && cum[seg + 1] < targetS) seg++;
    const segLen = Math.max(1e-6, cum[seg + 1] - cum[seg]);
    const alpha = Math.max(0, Math.min(1, (targetS - cum[seg]) / segLen));
    const a = dense[seg];
    const b = dense[seg + 1];
    const x = a.x + (b.x - a.x) * alpha;
    const z = a.z + (b.z - a.z) * alpha;
    const isBridge = Boolean(a.bridge || b.bridge);
    const rawY = sampleSurfaceY ? sampleSurfaceY(x, z, isBridge) : 0;
    samples.push({
      s: targetS,
      x,
      y: (Number.isFinite(rawY) ? rawY : 0) + railHeightOffsetM,
      z,
      isBridge,
    });
  }

  // Gentle vertical smoothing (window=5) so LiDAR 4 m grid steps become rail-grade vertical curves
  const smoothedY = samples.map((_, idx) => {
    let sum = 0;
    let wsum = 0;
    for (let k = -2; k <= 2; k++) {
      const j = Math.max(0, Math.min(samples.length - 1, idx + k));
      const w = k === 0 ? 3 : Math.abs(k) === 1 ? 2 : 1;
      sum += samples[j].y * w;
      wsum += w;
    }
    return sum / wsum;
  });
  for (let i = 0; i < samples.length; i++) {
    // Never pull convex bridge crest downward below deck surface so rails stay visibly flush on Žaliasis tiltas
    samples[i].y = samples[i].isBridge ? Math.max(samples[i].y, smoothedY[i]) : smoothedY[i];
  }

  // Compute unit 3D tangents & heading/pitch
  for (let i = 0; i < samples.length; i++) {
    const prev = samples[Math.max(0, i - 1)];
    const next = samples[Math.min(samples.length - 1, i + 1)];
    const dx = next.x - prev.x;
    const dy = next.y - prev.y;
    const dz = next.z - prev.z;
    const len = Math.max(1e-6, Math.hypot(dx, dy, dz));
    samples[i].tx = dx / len;
    samples[i].ty = dy / len;
    samples[i].tz = dz / len;
  }

  // Map named stops to nearest arc-length distance `s`
  const stops = TRAM_STOPS_EPSG3346.map((st) => {
    const xz = epsg3346ToGltfXZ(st.e, st.n, originEN);
    let bestIdx = 0;
    let bestDistSq = Infinity;
    for (let i = 0; i < samples.length; i++) {
      const dx = samples[i].x - xz.x;
      const dz = samples[i].z - xz.z;
      const d2 = dx * dx + dz * dz;
      if (d2 < bestDistSq) {
        bestDistSq = d2;
        bestIdx = i;
      }
    }
    const p = samples[bestIdx];
    return {
      ...st,
      s: p.s,
      x: p.x,
      y: p.y,
      z: p.z,
      tx: p.tx,
      ty: p.ty,
      tz: p.tz,
    };
  });

  return {
    simulated: SIMULATED_PROPOSAL,
    label: SIMULATED_LABEL,
    totalLengthM: totalLen,
    spacingM: totalLen / count,
    samples,
    stops,
  };
}

export function sampleTrackAtDistance(track, s) {
  const clamped = Math.max(0, Math.min(track.totalLengthM, s));
  const fIdx = clamped / track.spacingM;
  const i0 = Math.min(track.samples.length - 2, Math.max(0, Math.floor(fIdx)));
  const i1 = i0 + 1;
  const t = Math.max(0, Math.min(1, fIdx - i0));
  const a = track.samples[i0];
  const b = track.samples[i1];

  const x = a.x + (b.x - a.x) * t;
  const y = a.y + (b.y - a.y) * t;
  const z = a.z + (b.z - a.z) * t;
  let tx = a.tx + (b.tx - a.tx) * t;
  let ty = a.ty + (b.ty - a.ty) * t;
  let tz = a.tz + (b.tz - a.tz) * t;
  const len = Math.max(1e-6, Math.hypot(tx, ty, tz));
  tx /= len;
  ty /= len;
  tz /= len;

  return {
    s: clamped,
    x,
    y,
    z,
    tx,
    ty,
    tz,
    headingRad: Math.atan2(tx, tz),
    pitchRad: Math.asin(Math.max(-1, Math.min(1, ty))),
    isBridge: t < 0.5 ? a.isBridge : b.isBridge,
  };
}

/**
 * Pure simulation controller for a 3-section articulated Vilnius tram running
 * either on smooth auto-pilot (with stop dwell) or player manual throttle/brake.
 */
export function createTramSimulation(track, { initialS = 140, cruiseSpeedMs = 9.0, maxSpeedMs = 13.5 } = {}) {
  const margin = 16.0;
  const minS = Math.min(margin, track.totalLengthM * 0.1);
  const maxS = Math.max(minS + 10, track.totalLengthM - margin);

  const state = {
    s: Math.max(minS, Math.min(maxS, initialS)),
    speed: 0,
    direction: 1, // +1 toward Katedra, -1 toward Žaliasis tiltas N
    mode: "auto", // "auto" | "manual"
    dwellTimer: 0,
    activeStopId: null,
    lastDepartedStopId: null,
    nextStopName: "Operos teatras",
    nextStopDistM: 0,
  };

  function findNextStop() {
    let best = null;
    let bestDist = Infinity;
    for (const st of track.stops) {
      const delta = (st.s - state.s) * state.direction;
      if (delta > 3.5 && delta < bestDist) {
        bestDist = delta;
        best = st;
      }
    }
    if (!best) {
      const fallback = state.direction > 0 ? track.stops[track.stops.length - 1] : track.stops[0];
      return { stop: fallback, dist: Math.abs(fallback.s - state.s) };
    }
    return { stop: best, dist: bestDist };
  }

  function step(dt, { throttle = 0, brake = false } = {}) {
    const safeDt = Math.max(0, Math.min(0.1, dt));
    if (safeDt === 0) return state;

    if (state.mode === "manual") {
      state.dwellTimer = 0;
      const accel = brake ? -6.5 * Math.sign(state.speed) : throttle * 3.4;
      if (brake && Math.abs(state.speed) < 0.3) {
        state.speed = 0;
      } else {
        state.speed += accel * safeDt;
        if (Math.abs(throttle) < 0.05 && !brake) {
          // Gentle rolling drag
          const drag = 0.7 * safeDt;
          state.speed = Math.abs(state.speed) <= drag ? 0 : state.speed - Math.sign(state.speed) * drag;
        }
      }
      state.speed = Math.max(-maxSpeedMs, Math.min(maxSpeedMs, state.speed));
      state.s += state.speed * safeDt;
      if (state.s <= minS) {
        state.s = minS;
        if (state.speed < 0) state.speed = 0;
      } else if (state.s >= maxS) {
        state.s = maxS;
        if (state.speed > 0) state.speed = 0;
      }
      if (Math.abs(state.speed) > 0.1) {
        state.direction = state.speed >= 0 ? 1 : -1;
      }
    } else {
      // Auto-pilot with smooth braking into stops & termini
      if (state.dwellTimer > 0) {
        state.dwellTimer = Math.max(0, state.dwellTimer - safeDt);
        state.speed = 0;
        if (state.dwellTimer === 0) {
          state.lastDepartedStopId = state.activeStopId;
          state.activeStopId = null;
          if (state.s <= minS + 3) state.direction = 1;
          else if (state.s >= maxS - 3) state.direction = -1;
        }
      } else {
        // Find nearest upcoming stop or terminus
        let targetDist = state.direction > 0 ? maxS - state.s : state.s - minS;
        let approachingStop = null;
        for (const st of track.stops) {
          if (st.id === state.lastDepartedStopId && Math.abs(st.s - state.s) < 12) continue;
          const d = (st.s - state.s) * state.direction;
          if (d >= 0 && d < targetDist) {
            targetDist = d;
            approachingStop = st;
          }
        }
        // Smooth braking profile v = sqrt(2 * a * d)
        const desiredMag = Math.min(cruiseSpeedMs, Math.sqrt(Math.max(0, 2 * 1.45 * targetDist)));
        const targetVel = desiredMag * state.direction;
        const maxDeltaV = (Math.abs(targetVel) > Math.abs(state.speed) ? 2.1 : 2.8) * safeDt;
        const diff = targetVel - state.speed;
        state.speed += Math.max(-maxDeltaV, Math.min(maxDeltaV, diff));
        state.s += state.speed * safeDt;

        if (targetDist <= 1.2 && Math.abs(state.speed) <= 1.2) {
          state.speed = 0;
          state.dwellTimer = 2.8;
          state.activeStopId = approachingStop ? approachingStop.id : "terminus";
          if (state.s <= minS + 2) state.s = minS;
          if (state.s >= maxS - 2) state.s = maxS;
        } else {
          state.s = Math.max(minS, Math.min(maxS, state.s));
        }
      }
    }

    const upcoming = findNextStop();
    state.nextStopName = upcoming.stop.name;
    state.nextStopDistM = Math.round(upcoming.dist);
    return state;
  }

  return { state, step, minS, maxS };
}
