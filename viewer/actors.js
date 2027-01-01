/**
 * Rich multi-part articulated Vilnius winter walkers (player & smooth curb-side pedestrians)
 * and European Old Town sedans/hatchbacks/taxis with clearcoat paint, reflective glass cabins,
 * volumetric night headlight cones, yielding/braking AI, and planter-box steering avoidance.
 */
import * as THREE from 'three';

let sharedShadowTex = null;
let sharedBeamConeTex = null;
let sharedBeamPoolTex = null;

function getShadowTexture() {
  if (sharedShadowTex) return sharedShadowTex;
  const c = document.createElement('canvas');
  c.width = 64;
  c.height = 64;
  const ctx = c.getContext('2d');
  const g = ctx.createRadialGradient(32, 32, 4, 32, 32, 30);
  g.addColorStop(0, 'rgba(0,0,0,0.52)');
  g.addColorStop(0.55, 'rgba(0,0,0,0.22)');
  g.addColorStop(1, 'rgba(0,0,0,0)');
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, 64, 64);
  sharedShadowTex = new THREE.CanvasTexture(c);
  return sharedShadowTex;
}

function getHeadlightConeTexture() {
  if (sharedBeamConeTex) return sharedBeamConeTex;
  const c = document.createElement('canvas');
  c.width = 64;
  c.height = 128;
  const ctx = c.getContext('2d');
  if (typeof ctx.createLinearGradient === 'function') {
    const g = ctx.createLinearGradient(0, 0, 0, 128);
    g.addColorStop(0.0, 'rgba(255, 240, 200, 0.42)');
    g.addColorStop(0.28, 'rgba(255, 228, 175, 0.18)');
    g.addColorStop(0.72, 'rgba(255, 215, 155, 0.05)');
    g.addColorStop(1.0, 'rgba(255, 210, 145, 0.0)');
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, 64, 128);
  } else {
    const g = ctx.createRadialGradient(32, 16, 4, 32, 64, 60);
    g.addColorStop(0, 'rgba(255, 238, 196, 0.36)');
    g.addColorStop(1, 'rgba(255, 210, 145, 0.0)');
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, 64, 128);
  }
  sharedBeamConeTex = new THREE.CanvasTexture(c);
  return sharedBeamConeTex;
}

function getHeadlightPoolTexture() {
  if (sharedBeamPoolTex) return sharedBeamPoolTex;
  const c = document.createElement('canvas');
  c.width = 128;
  c.height = 128;
  const ctx = c.getContext('2d');
  const g = ctx.createRadialGradient(64, 36, 6, 64, 64, 60);
  g.addColorStop(0.0, 'rgba(255, 236, 188, 0.44)');
  g.addColorStop(0.45, 'rgba(255, 220, 160, 0.18)');
  g.addColorStop(1.0, 'rgba(255, 205, 140, 0.0)');
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, 128, 128);
  sharedBeamPoolTex = new THREE.CanvasTexture(c);
  return sharedBeamPoolTex;
}

function makeMat(color, { roughness = 0.78, metalness = 0.06, emissive = null, emissiveIntensity = 0 } = {}) {
  const opts = { color, roughness, metalness };
  if (emissive !== null) {
    opts.emissive = emissive;
    opts.emissiveIntensity = emissiveIntensity;
  }
  return new THREE.MeshStandardMaterial(opts);
}

/**
 * Build a ~1.74 m tall articulated multi-part Vilnius winter walker grounded at y = 0, facing +Z.
 * Features tailored wool coat lapels/belt/buttons, ribbed scarf, knee-bent legs, elbow-bent arms,
 * detailed winter boots, optional coffee cup or leather shoulder bag, and beanie/wool cap.
 */
export function createWinterPerson({
  coatColor = 0x263142,
  scarfColor = 0xa83232,
  hatColor = 0x1e2530,
  pantsColor = 0x1f242b,
  sweaterColor = 0x3b4250,
  skinColor = 0xe8c4a6,
  hairColor = 0x332419,
  hatStyle = 'beanie', // 'beanie' | 'cap'
  coatStyle = 'long_coat', // 'long_coat' | 'parka'
  hasCoffee = false,
  hasBag = false,
} = {}) {
  const root = new THREE.Group();
  const rig = new THREE.Group();
  root.add(rig);

  const coatMat = makeMat(coatColor, { roughness: 0.88, metalness: 0.03 });
  const trimCoatMat = makeMat(new THREE.Color(coatColor).multiplyScalar(0.76), { roughness: 0.90, metalness: 0.04 });
  const sweaterMat = makeMat(sweaterColor, { roughness: 0.94, metalness: 0.02 });
  const scarfMat = makeMat(scarfColor, { roughness: 0.95, metalness: 0.01 });
  const hatMat = makeMat(hatColor, { roughness: 0.92, metalness: 0.02 });
  const pantsMat = makeMat(pantsColor, { roughness: 0.84, metalness: 0.03 });
  const leatherMat = makeMat(0x221914, { roughness: 0.44, metalness: 0.12 });
  const soleMat = makeMat(0x111215, { roughness: 0.88, metalness: 0.04 });
  const buttonMat = makeMat(0x181512, { roughness: 0.36, metalness: 0.18 });
  const buckleMat = makeMat(0x9a8c6c, { roughness: 0.32, metalness: 0.78 });
  const skinMat = makeMat(skinColor, { roughness: 0.68, metalness: 0.02 });
  const hairMat = makeMat(hairColor, { roughness: 0.82, metalness: 0.04 });
  const eyeMat = makeMat(0x16181e, { roughness: 0.25, metalness: 0.10 });

  const shadow = new THREE.Mesh(
    new THREE.PlaneGeometry(0.95, 0.95),
    new THREE.MeshBasicMaterial({ map: getShadowTexture(), transparent: true, depthWrite: false }),
  );
  shadow.rotation.x = -Math.PI / 2;
  shadow.position.y = 0.025;
  shadow.userData.noShadow = true;
  root.add(shadow);

  // Two-segment articulated legs (hip -> smooth tapered thigh + knee joint -> calf -> sculpted boot)
  function buildLeg(xOff) {
    const hip = new THREE.Group();
    hip.position.set(xOff, 0.86, 0);

    const thigh = new THREE.Mesh(new THREE.CylinderGeometry(0.074, 0.066, 0.39, 10), pantsMat);
    thigh.position.y = -0.19;
    const kneeCap = new THREE.Mesh(new THREE.SphereGeometry(0.065, 10, 8), pantsMat);
    kneeCap.position.y = -0.37;
    hip.add(thigh, kneeCap);

    const knee = new THREE.Group();
    knee.position.set(0, -0.37, 0);
    const calf = new THREE.Mesh(new THREE.CylinderGeometry(0.063, 0.056, 0.36, 10), pantsMat);
    calf.position.y = -0.18;
    const bootShaft = new THREE.Mesh(new THREE.CylinderGeometry(0.062, 0.058, 0.12, 10), leatherMat);
    bootShaft.position.y = -0.37;
    const bootToe = new THREE.Mesh(new THREE.CapsuleGeometry(0.052, 0.11, 5, 8), leatherMat);
    bootToe.rotation.x = Math.PI / 2;
    bootToe.position.set(0, -0.435, 0.052);
    const bootSole = new THREE.Mesh(new THREE.BoxGeometry(0.108, 0.028, 0.225), soleMat);
    bootSole.position.set(0, -0.472, 0.036);
    knee.add(calf, bootShaft, bootToe, bootSole);
    hip.add(knee);

    rig.add(hip);
    return { hip, knee };
  }
  const leftLeg = buildLeg(-0.105);
  const rightLeg = buildLeg(0.105);

  // Tailored multi-part winter torso with coat lapels, inner knit sweater, waist belt, buttons & scarf
  const torso = new THREE.Group();
  torso.position.y = 0.86;

  const chest = new THREE.Mesh(new THREE.CylinderGeometry(0.195, 0.168, 0.44, 14), coatMat);
  chest.position.y = 0.36;
  chest.scale.set(1.16, 1.0, 0.72);
  torso.add(chest);

  // Rounded shoulders bridge torso smoothly into upper arms
  const shoulderBar = new THREE.Mesh(new THREE.CapsuleGeometry(0.088, 0.34, 6, 10), coatMat);
  shoulderBar.rotation.z = Math.PI / 2;
  shoulderBar.position.y = 0.54;
  shoulderBar.scale.set(1.0, 1.0, 0.85);
  torso.add(shoulderBar);

  // Coat skirt (longer flared silhouette for wool coat, slightly trimmer for winter parka)
  const skirtH = coatStyle === 'parka' ? 0.30 : 0.42;
  const coatSkirt = new THREE.Mesh(
    new THREE.CylinderGeometry(0.172, coatStyle === 'parka' ? 0.205 : 0.232, skirtH, 14),
    coatMat,
  );
  coatSkirt.position.y = 0.16 - (skirtH - 0.30) * 0.5;
  coatSkirt.scale.set(1.15, 1.0, 0.76);
  torso.add(coatSkirt);

  // Inner turtleneck V-insert + angled coat lapels
  const sweaterV = new THREE.Mesh(new THREE.CylinderGeometry(0.072, 0.048, 0.22, 10), sweaterMat);
  sweaterV.position.set(0, 0.50, 0.102);
  sweaterV.scale.set(1.0, 1.0, 0.48);
  torso.add(sweaterV);

  for (const side of [-1, 1]) {
    const lapel = new THREE.Mesh(new THREE.BoxGeometry(0.056, 0.21, 0.022), trimCoatMat);
    lapel.position.set(side * 0.068, 0.48, 0.128);
    lapel.rotation.z = -side * 0.26;
    lapel.rotation.y = side * 0.18;
    torso.add(lapel);
  }

  // Waist belt + brass buckle + front buttons
  const belt = new THREE.Mesh(new THREE.CylinderGeometry(0.176, 0.179, 0.046, 14), trimCoatMat);
  belt.position.y = 0.18;
  belt.scale.set(1.16, 1.0, 0.77);
  const buckle = new THREE.Mesh(new THREE.BoxGeometry(0.052, 0.042, 0.024), buckleMat);
  buckle.position.set(0, 0.18, 0.145);
  torso.add(belt, buckle);

  for (const by of [0.36, 0.27, 0.08]) {
    const btn = new THREE.Mesh(new THREE.CylinderGeometry(0.013, 0.013, 0.012, 8), buttonMat);
    btn.rotation.x = Math.PI / 2;
    btn.position.set(0.022, by, 0.142);
    torso.add(btn);
  }

  // Layered winter knit scarf (neck wrap + draped front tail + fringe hem)
  const scarfWrap = new THREE.Mesh(new THREE.TorusGeometry(0.112, 0.048, 8, 16), scarfMat);
  scarfWrap.rotation.x = Math.PI / 2;
  scarfWrap.position.y = 0.615;
  scarfWrap.scale.set(1.06, 0.96, 1.0);
  const scarfFront = new THREE.Mesh(new THREE.BoxGeometry(0.072, 0.24, 0.032), scarfMat);
  scarfFront.position.set(0.052, 0.47, 0.142);
  scarfFront.rotation.z = -0.07;
  const scarfBack = new THREE.Mesh(new THREE.BoxGeometry(0.070, 0.18, 0.028), scarfMat);
  scarfBack.position.set(-0.045, 0.50, -0.132);
  torso.add(scarfWrap, scarfFront, scarfBack);

  // Optional side leather tote / messenger bag tucked cleanly at hip
  if (hasBag) {
    const strapFront = new THREE.Mesh(new THREE.BoxGeometry(0.028, 0.48, 0.016), leatherMat);
    strapFront.position.set(-0.04, 0.34, 0.146);
    strapFront.rotation.z = 0.56;
    const bag = new THREE.Mesh(new THREE.BoxGeometry(0.095, 0.24, 0.28), leatherMat);
    bag.position.set(-0.235, 0.08, -0.02);
    const flap = new THREE.Mesh(new THREE.BoxGeometry(0.102, 0.09, 0.285), trimCoatMat);
    flap.position.set(-0.235, 0.155, -0.02);
    torso.add(strapFront, bag, flap);
  }

  // Articulated head group (allows subtle natural glance toward shopfronts)
  const headGroup = new THREE.Group();
  headGroup.position.y = 0.66;

  const neck = new THREE.Mesh(new THREE.CylinderGeometry(0.046, 0.052, 0.08, 10), skinMat);
  neck.position.y = 0.02;
  const head = new THREE.Mesh(new THREE.SphereGeometry(0.108, 14, 12), skinMat);
  head.position.y = 0.125;
  head.scale.set(0.93, 1.08, 0.98);
  const nose = new THREE.Mesh(new THREE.ConeGeometry(0.016, 0.036, 6), skinMat);
  nose.rotation.x = Math.PI / 2;
  nose.position.set(0, 0.115, 0.106);
  const hairBack = new THREE.Mesh(
    new THREE.SphereGeometry(0.112, 12, 10, 0, Math.PI * 2, 0.15, Math.PI * 0.58),
    hairMat,
  );
  hairBack.position.set(0, 0.128, -0.015);
  hairBack.scale.set(0.95, 1.06, 0.96);
  headGroup.add(neck, head, nose, hairBack);

  for (const sx of [-0.036, 0.036]) {
    const eye = new THREE.Mesh(new THREE.SphereGeometry(0.011, 6, 6), eyeMat);
    eye.position.set(sx, 0.138, 0.094);
    headGroup.add(eye);
  }

  if (hatStyle === 'cap') {
    const crown = new THREE.Mesh(new THREE.SphereGeometry(0.116, 14, 10, 0, Math.PI * 2, 0, Math.PI * 0.52), hatMat);
    crown.position.set(0, 0.145, -0.005);
    crown.scale.set(0.96, 0.92, 1.06);
    const brim = new THREE.Mesh(new THREE.CylinderGeometry(0.11, 0.115, 0.016, 12, 1, false, -Math.PI * 0.38, Math.PI * 0.76), hatMat);
    brim.position.set(0, 0.155, 0.068);
    brim.rotation.x = 0.14;
    headGroup.add(crown, brim);
  } else {
    const beanie = new THREE.Mesh(new THREE.SphereGeometry(0.116, 14, 10, 0, Math.PI * 2, 0, Math.PI * 0.58), hatMat);
    beanie.position.y = 0.148;
    beanie.scale.set(0.96, 1.05, 1.0);
    const cuff = new THREE.Mesh(new THREE.TorusGeometry(0.106, 0.024, 8, 16), hatMat);
    cuff.rotation.x = Math.PI / 2;
    cuff.position.y = 0.155;
    cuff.scale.set(0.96, 1.0, 1.0);
    const pom = new THREE.Mesh(new THREE.SphereGeometry(0.032, 8, 8), scarfMat);
    pom.position.y = 0.275;
    headGroup.add(beanie, cuff, pom);
  }
  torso.add(headGroup);
  rig.add(torso);

  // Two-segment articulated arms (shoulder -> upper arm -> elbow -> forearm -> cuff + glove)
  function buildArm(xOff, holdCup) {
    const sh = new THREE.Group();
    sh.position.set(xOff, 1.40, 0);

    const upper = new THREE.Mesh(new THREE.CapsuleGeometry(0.052, 0.20, 6, 10), coatMat);
    upper.position.y = -0.13;
    sh.add(upper);

    const elbow = new THREE.Group();
    elbow.position.set(0, -0.26, 0);
    const forearm = new THREE.Mesh(new THREE.CapsuleGeometry(0.044, 0.18, 6, 10), coatMat);
    forearm.position.y = -0.11;
    const cuff = new THREE.Mesh(new THREE.CylinderGeometry(0.049, 0.051, 0.036, 10), trimCoatMat);
    cuff.position.y = -0.21;
    const glove = new THREE.Mesh(new THREE.SphereGeometry(0.044, 8, 8), leatherMat);
    glove.position.y = -0.255;
    glove.scale.set(0.92, 1.08, 1.05);
    elbow.add(forearm, cuff, glove);

    if (holdCup) {
      const cup = new THREE.Mesh(
        new THREE.CylinderGeometry(0.038, 0.028, 0.12, 10),
        makeMat(0xf5efe6, { roughness: 0.48, emissive: 0xffd2a0, emissiveIntensity: 0.22 }),
      );
      cup.position.set(0, -0.245, 0.068);
      const sleeve = new THREE.Mesh(new THREE.CylinderGeometry(0.036, 0.032, 0.048, 10), makeMat(0x9b7248, { roughness: 0.85 }));
      sleeve.position.set(0, -0.245, 0.068);
      const lid = new THREE.Mesh(new THREE.CylinderGeometry(0.041, 0.041, 0.018, 10), makeMat(0x232323, { roughness: 0.35 }));
      lid.position.set(0, -0.180, 0.068);
      elbow.add(cup, sleeve, lid);
    }

    sh.add(elbow);
    rig.add(sh);
    return { sh, elbow };
  }
  const leftArm = buildArm(-0.245, false);
  const rightArm = buildArm(0.245, hasCoffee);

  return {
    root,
    rig,
    torso,
    headGroup,
    leftLeg,
    rightLeg,
    leftArm,
    rightArm,
    hasCoffee,
    phase: Math.random() * Math.PI * 2,
  };
}

export function animateWinterPerson(person, dt, speedMps) {
  const moving = speedMps > 0.08;
  if (moving) person.phase += dt * Math.min(11.5, 4.4 + speedMps * 2.1);
  const amp = moving ? Math.min(0.58, speedMps * 0.15) : 0;
  const s = Math.sin(person.phase);
  const c = Math.cos(person.phase);
  const targetLeg = s * amp;
  const blend = Math.min(1, dt * 12);

  // Hip swing + natural knee bend on leg lift/recovery
  person.leftLeg.hip.rotation.x += (targetLeg - person.leftLeg.hip.rotation.x) * blend;
  person.rightLeg.hip.rotation.x += (-targetLeg - person.rightLeg.hip.rotation.x) * blend;
  const leftKneeTarget = moving ? Math.max(0.04, (-c * 0.45 + 0.25) * amp * 1.45) : 0.03;
  const rightKneeTarget = moving ? Math.max(0.04, (c * 0.45 + 0.25) * amp * 1.45) : 0.03;
  person.leftLeg.knee.rotation.x += (leftKneeTarget - person.leftLeg.knee.rotation.x) * blend;
  person.rightLeg.knee.rotation.x += (rightKneeTarget - person.rightLeg.knee.rotation.x) * blend;

  // Shoulder counter-swing + natural forward elbow flexion (extra bend on forward arm swing)
  const leftArmTarget = -targetLeg * 0.72;
  const leftElbowTarget = moving ? -0.22 - Math.max(0, s) * 0.32 : -0.10;
  person.leftArm.sh.rotation.x += (leftArmTarget - person.leftArm.sh.rotation.x) * blend;
  person.leftArm.elbow.rotation.x += (leftElbowTarget - person.leftArm.elbow.rotation.x) * blend;

  const rightShTarget = person.hasCoffee ? (-0.28 + targetLeg * 0.16) : (targetLeg * 0.72);
  const rightElbTarget = person.hasCoffee ? -0.78 : (moving ? -0.22 - Math.max(0, -s) * 0.32 : -0.10);
  person.rightArm.sh.rotation.x += (rightShTarget - person.rightArm.sh.rotation.x) * blend;
  person.rightArm.elbow.rotation.x += (rightElbTarget - person.rightArm.elbow.rotation.x) * blend;

  // Subtle vertical stride bounce + natural hip/shoulder twist
  const bob = moving
    ? Math.abs(c) * 0.042 * Math.min(1, speedMps / 2.2)
    : Math.sin(performance.now() * 0.002 + person.phase) * 0.005;
  person.rig.position.y += (bob - person.rig.position.y) * blend;
  const torsoTwist = moving ? s * 0.065 * Math.min(1, speedMps / 2.0) : 0;
  person.torso.rotation.y += (torsoTwist - person.torso.rotation.y) * blend;
  const torsoLean = moving ? 0.035 * Math.min(1, speedMps / 2.5) : 0;
  person.torso.rotation.x += (torsoLean - person.torso.rotation.x) * blend;
}

/**
 * Smooth curb-side Vilnius sidewalk pedestrians that steer around the player,
 * oncoming walkers, and all static sidewalk planter box AABBs.
 */
export function createPedestrianSystem(scene, sampleGroundY, planterBoxes = []) {
  const group = new THREE.Group();
  scene.add(group);

  const boxes = Array.isArray(planterBoxes) ? planterBoxes : [];
  // Curb-side sidewalk lanes cleanly clear of West (-7.74..-7.06) & East (4.56..5.14) planters
  // with opposing lanes separated >= 0.60m so passing pedestrians never interpenetrate
  const specs = [
    { laneX: -6.58, z: -18.0, dir: 1, speed: 1.24, coat: 0x7c5c43, scarf: 0x992b2b, hat: 0x2c241d, hatStyle: 'beanie', coatStyle: 'long_coat', hasBag: true, pauseZ: -15.5 },
    { laneX: -5.88, z: -4.0, dir: -1, speed: 1.36, coat: 0x253549, scarf: 0xd9a74a, hat: 0x1a222d, hatStyle: 'cap', coatStyle: 'parka', hasCoffee: true, pauseZ: null },
    { laneX: -6.62, z: 9.0, dir: 1, speed: 1.14, coat: 0x4b2430, scarf: 0xe6dcc8, hat: 0x2d171f, hatStyle: 'beanie', coatStyle: 'long_coat', hasBag: true, pauseZ: 17.5 },
    { laneX: -5.90, z: 20.5, dir: -1, speed: 1.28, coat: 0x2c3b2f, scarf: 0xc96838, hat: 0x1c261e, hatStyle: 'beanie', coatStyle: 'parka', hasCoffee: true, pauseZ: null },
    { laneX: 3.64, z: -14.5, dir: 1, speed: 1.26, coat: 0x3a3e46, scarf: 0x3b6e8c, hat: 0x22252a, hatStyle: 'cap', coatStyle: 'long_coat', hasBag: false, pauseZ: -5.0 },
    { laneX: 4.24, z: 1.0, dir: -1, speed: 1.18, coat: 0x6b4b3e, scarf: 0xe2d8c5, hat: 0x3a2a22, hatStyle: 'beanie', coatStyle: 'long_coat', hasBag: true, pauseZ: null },
    { laneX: 3.64, z: 13.5, dir: 1, speed: 1.34, coat: 0x1f2836, scarf: 0xa63a3a, hat: 0x141a24, hatStyle: 'cap', coatStyle: 'parka', hasCoffee: true, pauseZ: null },
    { laneX: 4.24, z: -22.0, dir: -1, speed: 1.22, coat: 0x54594a, scarf: 0xd8a855, hat: 0x2a2d24, hatStyle: 'beanie', coatStyle: 'parka', hasBag: false, pauseZ: null },
  ];

  const PED_RADIUS = 0.30;
  const peds = specs.map((sp) => {
    const person = createWinterPerson({
      coatColor: sp.coat,
      scarfColor: sp.scarf,
      hatColor: sp.hat,
      hatStyle: sp.hatStyle,
      coatStyle: sp.coatStyle,
      hasCoffee: Boolean(sp.hasCoffee),
      hasBag: Boolean(sp.hasBag),
    });
    const y = sampleGroundY(sp.laneX, sp.z);
    person.root.position.set(sp.laneX, y, sp.z);
    person.root.rotation.y = sp.dir > 0 ? 0 : Math.PI;
    group.add(person.root);
    return {
      person,
      laneX: sp.laneX,
      isWest: sp.laneX < 0,
      x: sp.laneX,
      z: sp.z,
      dir: sp.dir,
      baseSpeed: sp.speed,
      pauseZ: sp.pauseZ,
      pauseTimer: 0,
      pausedOnce: false,
    };
  });

  function clampSidewalkX(isWest, x) {
    return isWest
      ? Math.max(-6.74, Math.min(-5.72, x))
      : Math.max(3.58, Math.min(4.26, x));
  }

  function update(dt, playerPos) {
    for (let i = 0; i < peds.length; i++) {
      const p = peds[i];
      let speed = p.baseSpeed;
      if (p.pauseTimer > 0) {
        p.pauseTimer -= dt;
        speed = 0;
      } else if (p.pauseZ !== null && !p.pausedOnce && Math.abs(p.z - p.pauseZ) < 0.35) {
        p.pausedOnce = true;
        p.pauseTimer = 2.4;
        speed = 0;
      }

      let targetX = p.laneX;

      // 1. Steer AWAY from oncoming same-sidewalk pedestrians so opposing walkers pass >= 0.60m apart
      for (let j = 0; j < peds.length; j++) {
        if (i === j || peds[j].isWest !== p.isWest || peds[j].dir === p.dir) continue;
        const dz = (peds[j].z - p.z) * p.dir;
        if (dz > -0.4 && dz < 2.6) {
          const dx = p.x - peds[j].x;
          if (Math.abs(dx) < 0.72) {
            const awaySign = Math.abs(dx) > 0.02 ? Math.sign(dx) : (p.dir > 0 ? -1 : 1);
            targetX += awaySign * 0.28;
          }
        }
      }

      // 2. Yield smoothly around the player when close (null-safe for Free Orbit)
      if (playerPos) {
        const dx = p.x - playerPos.x;
        const dz = p.z - playerPos.z;
        const dist = Math.hypot(dx, dz);
        if (dist < 1.35) {
          const pushSign = dx >= 0 ? 1 : -1;
          targetX = p.laneX + pushSign * 0.45;
          if (dist < 1.05) speed *= 0.25;
        }
      }

      // 3. Smoothly curve curb-side around same-sidewalk static planter boxes
      for (let b = 0; b < boxes.length; b++) {
        const box = boxes[b];
        if ((box.cx < 0) !== p.isWest) continue;
        if (p.z < box.minZ - 1.05 || p.z > box.maxZ + 1.05) continue;
        if (p.isWest) {
          const safeMinX = box.maxX + PED_RADIUS + 0.06;
          if (targetX < safeMinX) targetX = safeMinX;
        } else {
          const safeMaxX = box.minX - PED_RADIUS - 0.06;
          if (targetX > safeMaxX) targetX = safeMaxX;
        }
      }

      targetX = clampSidewalkX(p.isWest, targetX);
      const prevX = p.x;
      const prevZ = p.z;
      p.x += (targetX - p.x) * Math.min(1, dt * 5.0);
      p.z += p.dir * speed * dt;

      // Hard safety push-out from planter boxes so no pedestrian ever clips into a box
      for (let b = 0; b < boxes.length; b++) {
        const box = boxes[b];
        const cx = Math.max(box.minX, Math.min(box.maxX, p.x));
        const cz = Math.max(box.minZ, Math.min(box.maxZ, p.z));
        const dx = p.x - cx;
        const dz = p.z - cz;
        const d2 = dx * dx + dz * dz;
        if (d2 < PED_RADIUS * PED_RADIUS) {
          p.x = p.isWest ? Math.max(p.x, box.maxX + PED_RADIUS + 0.01) : Math.min(p.x, box.minX - PED_RADIUS - 0.01);
        }
      }

      if (p.z > 24.4) { p.z = -24.2; p.pausedOnce = false; }
      else if (p.z < -24.4) { p.z = 24.2; p.pausedOnce = false; }

      const gy = sampleGroundY(p.x, p.z);
      p.person.root.position.set(p.x, gy, p.z);

      // Turn smoothly along actual travel vector (or toward shopfront when paused)
      let targetYaw = p.dir > 0 ? 0 : Math.PI;
      if (p.pauseTimer > 0) {
        targetYaw = p.isWest ? -Math.PI / 2 : Math.PI / 2;
      } else if (dt > 1e-4 && speed > 0.1) {
        const vx = (p.x - prevX) / dt;
        const vz = (p.z - prevZ) / dt;
        if (Math.hypot(vx, vz) > 0.1) targetYaw = Math.atan2(vx, vz);
      }
      const diff = Math.atan2(Math.sin(targetYaw - p.person.root.rotation.y), Math.cos(targetYaw - p.person.root.rotation.y));
      p.person.root.rotation.y += diff * Math.min(1, dt * 6.5);

      // Subtle natural head glance toward shopfront when pausing
      const headLook = p.pauseTimer > 0 ? (p.isWest ? -0.22 : 0.22) : 0;
      p.person.headGroup.rotation.y += (headLook - p.person.headGroup.rotation.y) * Math.min(1, dt * 4.5);

      animateWinterPerson(p.person, dt, speed);
    }
  }

  function getObstacles() {
    return peds.map((p) => ({ x: p.x, z: p.z, radius: 0.34 }));
  }

  function getPedestriansState() {
    return peds.map((p) => ({ x: p.x, z: p.z, dir: p.dir, isWest: p.isWest }));
  }

  return { group, count: peds.length, update, getObstacles, getPedestriansState };
}

/**
 * Build a multi-part European sedan / hatchback / Vilnius taxi grounded at y = 0, facing +Z.
 * Features clearcoat paint, reflective tinted greenhouse over a dark cabin interior, A/B/C pillars,
 * side mirrors, chrome grille, multi-spoke alloy wheels, LED lighting, and volumetric night headlight cones.
 */
function buildCarMesh({ bodyColor, isTaxi = false, isHatchback = false }) {
  const root = new THREE.Group();

  const bodyMat = new THREE.MeshPhysicalMaterial({
    color: bodyColor,
    roughness: 0.18,
    metalness: 0.58,
    clearcoat: 0.95,
    clearcoatRoughness: 0.08,
    envMapIntensity: 1.75,
  });
  const glassMat = new THREE.MeshPhysicalMaterial({
    color: 0x070d16,
    roughness: 0.04,
    metalness: 0.14,
    clearcoat: 1.0,
    clearcoatRoughness: 0.03,
    reflectivity: 0.96,
    envMapIntensity: 2.2,
    transparent: true,
    opacity: 0.90,
  });
  const cabinMat = makeMat(0x111318, { roughness: 0.92, metalness: 0.04 });
  const trimMat = makeMat(0x16191f, { roughness: 0.62, metalness: 0.25 });
  const chromeMat = makeMat(0xcbd5e1, { roughness: 0.18, metalness: 0.92 });
  const tireMat = makeMat(0x141518, { roughness: 0.88, metalness: 0.05 });
  const rimMat = makeMat(0xb6c0cc, { roughness: 0.24, metalness: 0.86 });
  const rotorMat = makeMat(0x3a3f47, { roughness: 0.55, metalness: 0.70 });
  const headMat = makeMat(0xfff6dc, { roughness: 0.08, metalness: 0.0, emissive: 0xffe7b3, emissiveIntensity: 3.8 });
  const drlMat = makeMat(0xffffff, { roughness: 0.1, metalness: 0.0, emissive: 0xeaf4ff, emissiveIntensity: 2.8 });
  const tailMat = makeMat(0x991111, { roughness: 0.18, metalness: 0.1, emissive: 0xff2218, emissiveIntensity: 2.4 });
  const plateWhiteMat = makeMat(0xf1f5f9, { roughness: 0.45, metalness: 0.05 });
  const plateBlueMat = makeMat(0x1d4ed8, { roughness: 0.45, metalness: 0.05 });

  // Soft contact ground shadow blob (never casts shadow)
  const shadow = new THREE.Mesh(
    new THREE.PlaneGeometry(2.40, 4.85),
    new THREE.MeshBasicMaterial({ map: getShadowTexture(), transparent: true, depthWrite: false }),
  );
  shadow.rotation.x = -Math.PI / 2;
  shadow.position.y = 0.028;
  shadow.userData.noShadow = true;
  root.add(shadow);

  // Lower sculpted European fastback/sedan body (smooth aerodynamic hood, tucked lower bumpers)
  const lowerShape = new THREE.Shape();
  lowerShape.moveTo(-2.02, 0.25);
  lowerShape.lineTo(1.98, 0.25);
  lowerShape.lineTo(2.14, 0.44);
  lowerShape.lineTo(2.06, 0.68);
  lowerShape.lineTo(1.88, 0.78); // low sleek front hood lip
  lowerShape.lineTo(1.06, 0.89); // windshield base
  lowerShape.lineTo(-1.58, 0.92); // rising shoulder beltline
  lowerShape.lineTo(-2.08, 0.84); // sculpted rear deck
  lowerShape.lineTo(-2.12, 0.48);
  lowerShape.closePath();

  const lowerGeo = new THREE.ExtrudeGeometry(lowerShape, {
    depth: 1.62,
    bevelEnabled: true,
    bevelThickness: 0.11,
    bevelSize: 0.06,
    bevelSegments: 3,
  });
  lowerGeo.translate(0, 0, -0.81);
  lowerGeo.rotateY(-Math.PI / 2);
  root.add(new THREE.Mesh(lowerGeo, bodyMat));

  // Separate sculpted body-color roof panel cap (sits cleanly atop the reflective greenhouse!)
  const roofBackZ = isHatchback ? -1.16 : -0.82;
  const roofLen = 0.46 - roofBackZ;
  const roofCap = new THREE.Mesh(new THREE.BoxGeometry(1.50, 0.075, roofLen), bodyMat);
  roofCap.position.set(0, 1.405, (0.46 + roofBackZ) * 0.5);
  root.add(roofCap);

  // Recessed lower interior cabin tub + visible seatbacks/headrests cleanly inside the sloped windshield
  const cabinTub = new THREE.Mesh(new THREE.BoxGeometry(1.32, 0.20, isHatchback ? 1.44 : 1.24), cabinMat);
  cabinTub.position.set(0, 0.99, isHatchback ? -0.34 : -0.22);
  root.add(cabinTub);
  for (const hx of [-0.34, 0.34]) {
    const seatBack = new THREE.Mesh(new THREE.BoxGeometry(0.36, 0.20, 0.10), cabinMat);
    seatBack.position.set(hx, 1.12, -0.08);
    const headrest = new THREE.Mesh(new THREE.BoxGeometry(0.22, 0.13, 0.09), trimMat);
    headrest.position.set(hx, 1.26, -0.09);
    root.add(seatBack, headrest);
  }

  // Reflective tinted greenhouse glass sitting proudly above the lower body beltline (zero bevel clipping!)
  const rearBaseZ = isHatchback ? -1.90 : -1.52;
  const glassShape = new THREE.Shape();
  glassShape.moveTo(1.06, 0.90);
  glassShape.lineTo(0.45, 1.38);
  glassShape.lineTo(roofBackZ, 1.39);
  glassShape.lineTo(rearBaseZ, 0.91);
  glassShape.closePath();
  const glassGeo = new THREE.ExtrudeGeometry(glassShape, {
    depth: 1.54,
    bevelEnabled: true,
    bevelThickness: 0.04,
    bevelSize: 0.02,
    bevelSegments: 1,
  });
  glassGeo.translate(0, 0, -0.77);
  glassGeo.rotateY(-Math.PI / 2);
  const glassMesh = new THREE.Mesh(glassGeo, glassMat);
  glassMesh.userData.noShadow = true;
  root.add(glassMesh);

  // Body-color A-pillars & C-pillars + slim dark B-pillars + chrome beltline + lower rocker skirts + wing mirrors
  for (const sx of [-0.79, 0.79]) {
    const aPillar = new THREE.Mesh(new THREE.BoxGeometry(0.06, 0.56, 0.08), bodyMat);
    aPillar.position.set(sx, 1.15, 0.75);
    aPillar.rotation.x = -0.84;
    const cPillar = new THREE.Mesh(new THREE.BoxGeometry(0.07, 0.58, 0.12), bodyMat);
    cPillar.position.set(sx, 1.15, (roofBackZ + rearBaseZ) * 0.5);
    cPillar.rotation.x = isHatchback ? 0.92 : 0.88;
    const bPillar = new THREE.Mesh(new THREE.BoxGeometry(0.04, 0.48, 0.09), trimMat);
    bPillar.position.set(sx * 1.02, 1.15, -0.14);
    const chromeBelt = new THREE.Mesh(new THREE.BoxGeometry(0.028, 0.028, 2.48), chromeMat);
    chromeBelt.position.set(Math.sign(sx) * 0.91, 0.91, -0.22);
    const rocker = new THREE.Mesh(new THREE.BoxGeometry(0.08, 0.12, 2.18), trimMat);
    rocker.position.set(Math.sign(sx) * 0.87, 0.25, 0.0);
    // Wing side mirror on angled stalk
    const stalk = new THREE.Mesh(new THREE.BoxGeometry(0.12, 0.032, 0.045), trimMat);
    stalk.position.set(Math.sign(sx) * 0.95, 0.96, 0.54);
    const mirrorCap = new THREE.Mesh(new THREE.BoxGeometry(0.16, 0.10, 0.12), bodyMat);
    mirrorCap.position.set(Math.sign(sx) * 1.02, 0.98, 0.52);
    root.add(aPillar, cPillar, bPillar, chromeBelt, rocker, stalk, mirrorCap);
  }

  // Front grille, chrome slats, lower splitter, rear diffuser & twin exhaust tips
  const grille = new THREE.Mesh(new THREE.BoxGeometry(0.96, 0.24, 0.08), trimMat);
  grille.position.set(0, 0.57, 2.15);
  const grilleBar = new THREE.Mesh(new THREE.BoxGeometry(0.86, 0.028, 0.09), chromeMat);
  grilleBar.position.set(0, 0.60, 2.16);
  const splitter = new THREE.Mesh(new THREE.BoxGeometry(1.74, 0.08, 0.14), trimMat);
  splitter.position.set(0, 0.27, 2.10);
  const bumperR = new THREE.Mesh(new THREE.BoxGeometry(1.76, 0.18, 0.12), trimMat);
  bumperR.position.set(0, 0.34, -2.14);
  const exhaust = new THREE.Mesh(new THREE.CylinderGeometry(0.042, 0.042, 0.12, 10), chromeMat);
  exhaust.rotation.x = Math.PI / 2;
  exhaust.position.set(-0.56, 0.27, -2.19);
  const antenna = new THREE.Mesh(new THREE.ConeGeometry(0.032, 0.09, 6), trimMat);
  antenna.position.set(0, 1.50, -0.68);
  antenna.rotation.x = -0.35;
  root.add(grille, grilleBar, splitter, bumperR, exhaust, antenna);

  // Generic non-PII EU/LT-style blank license plate bars (front & rear)
  for (const [pz, py] of [[2.19, 0.41], [-2.19, 0.56]]) {
    const plate = new THREE.Mesh(new THREE.BoxGeometry(0.46, 0.10, 0.02), plateWhiteMat);
    plate.position.set(0, py, pz);
    const euBand = new THREE.Mesh(new THREE.BoxGeometry(0.06, 0.10, 0.024), plateBlueMat);
    euBand.position.set(pz > 0 ? 0.20 : -0.20, py, pz);
    root.add(plate, euBand);
  }

  let roofSignMat = null;
  if (isTaxi) {
    const stripe = new THREE.Mesh(
      new THREE.BoxGeometry(1.86, 0.09, 3.88),
      makeMat(0x28b86a, { roughness: 0.30, metalness: 0.18 }),
    );
    stripe.position.set(0, 0.58, 0);
    roofSignMat = makeMat(0xfff4bc, { roughness: 0.25, emissive: 0xffe066, emissiveIntensity: 2.6 });
    const roofSign = new THREE.Mesh(new THREE.BoxGeometry(0.48, 0.14, 0.18), roofSignMat);
    roofSign.position.set(0, 1.54, -0.10);
    const roofBase = new THREE.Mesh(new THREE.BoxGeometry(0.52, 0.03, 0.21), trimMat);
    roofBase.position.set(0, 1.46, -0.10);
    root.add(stripe, roofSign, roofBase);
  }

  // Dual LED headlights + DRL strips + rear LED lightbar + 3rd center brake light
  for (const sx of [-0.64, 0.64]) {
    const hl = new THREE.Mesh(new THREE.BoxGeometry(0.34, 0.12, 0.10), headMat);
    hl.position.set(sx, 0.64, 2.13);
    const drl = new THREE.Mesh(new THREE.BoxGeometry(0.36, 0.03, 0.11), drlMat);
    drl.position.set(sx, 0.71, 2.13);
    const tl = new THREE.Mesh(new THREE.BoxGeometry(0.42, 0.11, 0.10), tailMat);
    tl.position.set(sx, 0.72, -2.14);
    root.add(hl, drl, tl);
  }
  const brakeBar = new THREE.Mesh(new THREE.BoxGeometry(0.48, 0.035, 0.05), tailMat);
  brakeBar.position.set(0, 1.36, isHatchback ? -1.16 : -0.90);
  root.add(brakeBar);

  // Volumetric Night Headlight Cones + Soft Cobblestone Light Pool (zero extra shadow/light overhead!)
  const beamEffects = new THREE.Group();
  const coneGeo = new THREE.CylinderGeometry(0.11, 1.15, 7.2, 16, 1, true);
  // Orient cylinder top (+Y) at headlight origin -> flared bottom (-Y) projecting along +Z
  coneGeo.translate(0, -3.6, 0);
  coneGeo.rotateX(-Math.PI / 2);
  const coneMat = new THREE.MeshBasicMaterial({
    map: getHeadlightConeTexture(),
    color: 0xffe8b8,
    transparent: true,
    opacity: 0.26,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
    side: THREE.DoubleSide,
  });
  for (const sx of [-0.64, 0.64]) {
    const cone = new THREE.Mesh(coneGeo, coneMat);
    cone.position.set(sx, 0.64, 2.16);
    cone.rotation.x = 0.065; // pitch slightly downward onto the wet cobblestones
    cone.userData.noShadow = true;
    beamEffects.add(cone);
  }
  const poolMat = new THREE.MeshBasicMaterial({
    map: getHeadlightPoolTexture(),
    color: 0xffdf9e,
    transparent: true,
    opacity: 0.46,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
  });
  const poolMesh = new THREE.Mesh(new THREE.PlaneGeometry(3.4, 7.4), poolMat);
  poolMesh.rotation.x = -Math.PI / 2;
  poolMesh.position.set(0, 0.045, 5.75);
  poolMesh.userData.noShadow = true;
  beamEffects.add(poolMesh);
  root.add(beamEffects);

  const beamLight = new THREE.PointLight(0xffe9c2, 13.5, 14.0, 1.75);
  beamLight.position.set(0, 0.72, 3.20);
  root.add(beamLight);

  // Multi-spoke alloy wheels + brake rotors inside wheel wells
  const wheels = [];
  for (const [wx, wz] of [[-0.86, 1.28], [0.86, 1.28], [-0.86, -1.28], [0.86, -1.28]]) {
    const wg = new THREE.Group();
    wg.position.set(wx, 0.32, wz);

    const tire = new THREE.Mesh(new THREE.CylinderGeometry(0.32, 0.32, 0.23, 16), tireMat);
    tire.rotation.z = Math.PI / 2;
    const rotor = new THREE.Mesh(new THREE.CylinderGeometry(0.21, 0.21, 0.236, 12), rotorMat);
    rotor.rotation.z = Math.PI / 2;
    const hub = new THREE.Mesh(new THREE.CylinderGeometry(0.065, 0.065, 0.25, 10), rimMat);
    hub.rotation.z = Math.PI / 2;
    wg.add(tire, rotor, hub);

    const sideSign = Math.sign(wx);
    for (let sp = 0; sp < 5; sp++) {
      const ang = (sp / 5) * Math.PI * 2;
      const spoke = new THREE.Mesh(new THREE.BoxGeometry(0.025, 0.38, 0.032), rimMat);
      spoke.position.x = sideSign * 0.115;
      spoke.rotation.x = ang;
      wg.add(spoke);
    }

    root.add(wg);
    wheels.push(wg);
  }

  return { root, wheels, beamLight, beamEffects, headMat, drlMat, tailMat, roofSignMat };
}

export function createTrafficSystem(scene, sampleGroundY) {
  const group = new THREE.Group();
  scene.add(group);

  // Realistic Vilnius Old Town winter street cars (inspired by the metallic silver fastback in the footage + dark European sedans)
  const specs = [
    { laneX: -3.0, z: -16.0, dir: 1, maxSpeed: 4.1, bodyColor: 0xb6bec8, isTaxi: false, isHatchback: false },
    { laneX: -3.0, z: 11.0, dir: 1, maxSpeed: 3.7, bodyColor: 0x1c2533, isTaxi: false, isHatchback: false },
    { laneX: 1.1, z: 15.0, dir: -1, maxSpeed: 4.3, bodyColor: 0x4b535e, isTaxi: false, isHatchback: true },
  ];

  const cars = specs.map((sp) => {
    const mesh = buildCarMesh({
      bodyColor: sp.bodyColor,
      isTaxi: sp.isTaxi,
      isHatchback: sp.isHatchback,
    });
    const y = sampleGroundY(sp.laneX, sp.z);
    mesh.root.position.set(sp.laneX, y, sp.z);
    mesh.root.rotation.y = sp.dir > 0 ? 0 : Math.PI;
    group.add(mesh.root);
    return { ...sp, x: sp.laneX, speed: sp.maxSpeed * 0.7, braking: false, mesh };
  });

  function setNightMode(isNight) {
    for (const c of cars) {
      c.mesh.beamLight.visible = isNight;
      c.mesh.beamEffects.visible = isNight;
      c.mesh.headMat.emissiveIntensity = isNight ? 4.2 : 0.9;
      c.mesh.drlMat.emissiveIntensity = isNight ? 3.2 : 1.4;
      c.mesh.tailMat.emissiveIntensity = isNight ? 2.5 : 0.95;
      if (c.mesh.roofSignMat) c.mesh.roofSignMat.emissiveIntensity = isNight ? 2.8 : 0.35;
    }
  }

  const LOOP_HALF = 27.0;
  const LOOP_LEN = LOOP_HALF * 2.0;
  const SAFE_CAR_GAP_M = 9.5;

  function update(dt, playerPos) {
    for (let i = 0; i < cars.length; i++) {
      const c = cars[i];
      let blocked = false;

      // Yield politely if player is in the car's lane ahead (circular 54m loop so seam stays safe)
      if (playerPos && Math.abs(playerPos.x - c.x) < 1.55) {
        const aheadPlayer = (((playerPos.z - c.z) * c.dir) % LOOP_LEN + LOOP_LEN) % LOOP_LEN;
        if (aheadPlayer > 0.5 && aheadPlayer < 7.8) blocked = true;
      }

      // Loop-aware spacing check against every same-direction car across the +/-27m wrap seam
      for (let j = 0; j < cars.length; j++) {
        if (i === j || cars[j].dir !== c.dir) continue;
        const aheadCar = (((cars[j].z - c.z) * c.dir) % LOOP_LEN + LOOP_LEN) % LOOP_LEN;
        if (aheadCar > 0 && aheadCar < SAFE_CAR_GAP_M) blocked = true;
      }

      c.braking = blocked;
      const targetSpeed = blocked ? 0 : c.maxSpeed;
      const accel = blocked ? 8.5 : 2.6;
      c.speed += Math.sign(targetSpeed - c.speed) * Math.min(Math.abs(targetSpeed - c.speed), accel * dt);

      const nextZ = c.z + c.dir * c.speed * dt;
      if (nextZ > LOOP_HALF || nextZ < -LOOP_HALF) {
        const entryZ = nextZ > LOOP_HALF ? -LOOP_HALF : LOOP_HALF;
        const carEntryClear = cars.every(
          (other, j) => j === i || other.dir !== c.dir || Math.abs(other.z - entryZ) >= SAFE_CAR_GAP_M,
        );
        const playerEntryBlocked = Boolean(
          playerPos
            && Math.abs(playerPos.x - c.x) < 1.55
            && (playerPos.z - entryZ) * c.dir > 0
            && (playerPos.z - entryZ) * c.dir < 7.8,
        );
        if (carEntryClear && !playerEntryBlocked) {
          c.z = entryZ;
        } else {
          c.z = nextZ > LOOP_HALF ? LOOP_HALF : -LOOP_HALF;
          c.speed = 0;
          c.braking = true;
        }
      } else {
        c.z = nextZ;
      }

      const yMid = sampleGroundY(c.x, c.z);
      const yFront = sampleGroundY(c.x, c.z + c.dir * 1.4);
      const yBack = sampleGroundY(c.x, c.z - c.dir * 1.4);
      c.mesh.root.position.set(c.x, yMid, c.z);
      c.mesh.root.rotation.set(-Math.atan2(yFront - yBack, 2.8), c.dir > 0 ? 0 : Math.PI, 0, 'YXZ');

      const wheelSpin = (c.speed * dt) / 0.32;
      for (const w of c.mesh.wheels) w.rotation.x += wheelSpin;
      c.mesh.tailMat.emissiveIntensity = c.braking ? 6.0 : (c.mesh.beamLight.visible ? 2.5 : 0.95);
    }
  }

  function getCarsState() {
    return cars.map((c) => ({ x: c.x, z: c.z, dir: c.dir, speed: c.speed, braking: c.braking }));
  }

  function getObstacles() {
    const out = [];
    for (const c of cars) {
      out.push({ x: c.x, z: c.z + c.dir * 1.05, radius: 0.95 });
      out.push({ x: c.x, z: c.z - c.dir * 1.05, radius: 0.95 });
    }
    return out;
  }

  return { group, count: cars.length, setNightMode, update, getObstacles, getCarsState };
}
