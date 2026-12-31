/**
 * Articulated Vilnius winter walker (player), ambient sidewalk pedestrians,
 * and sloped-silhouette Old Town cars with yielding/braking AI and wet-road headlights.
 */
import * as THREE from 'three';

let sharedShadowTex = null;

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

function makeMat(color, { roughness = 0.78, metalness = 0.06, emissive = null, emissiveIntensity = 0 } = {}) {
  const opts = { color, roughness, metalness };
  if (emissive !== null) {
    opts.emissive = emissive;
    opts.emissiveIntensity = emissiveIntensity;
  }
  return new THREE.MeshStandardMaterial(opts);
}

/**
 * Build a ~1.74 m tall articulated Vilnius winter walker grounded at y = 0, facing +Z.
 */
export function createWinterPerson({
  coatColor = 0x263142,
  scarfColor = 0xa83232,
  hatColor = 0x1e2530,
  pantsColor = 0x1f242b,
  skinColor = 0xe8c4a6,
  hasCoffee = false,
} = {}) {
  const root = new THREE.Group();
  const rig = new THREE.Group();
  root.add(rig);

  const coatMat = makeMat(coatColor, { roughness: 0.86, metalness: 0.04 });
  const scarfMat = makeMat(scarfColor, { roughness: 0.92, metalness: 0.02 });
  const hatMat = makeMat(hatColor, { roughness: 0.9, metalness: 0.02 });
  const pantsMat = makeMat(pantsColor, { roughness: 0.82, metalness: 0.04 });
  const bootMat = makeMat(0x181512, { roughness: 0.55, metalness: 0.08 });
  const skinMat = makeMat(skinColor, { roughness: 0.68, metalness: 0.02 });

  const shadow = new THREE.Mesh(
    new THREE.PlaneGeometry(0.95, 0.95),
    new THREE.MeshBasicMaterial({ map: getShadowTexture(), transparent: true, depthWrite: false }),
  );
  shadow.rotation.x = -Math.PI / 2;
  shadow.position.y = 0.025;
  root.add(shadow);

  function buildLeg(xOff) {
    const hip = new THREE.Group();
    hip.position.set(xOff, 0.82, 0);
    const leg = new THREE.Mesh(new THREE.CapsuleGeometry(0.072, 0.56, 6, 10), pantsMat);
    leg.position.y = -0.35;
    const boot = new THREE.Mesh(new THREE.CapsuleGeometry(0.062, 0.11, 5, 8), bootMat);
    boot.rotation.x = Math.PI / 2;
    boot.position.set(0, -0.75, 0.045);
    hip.add(leg, boot);
    rig.add(hip);
    return hip;
  }
  const leftLeg = buildLeg(-0.105);
  const rightLeg = buildLeg(0.105);

  const torso = new THREE.Group();
  torso.position.y = 0.82;
  const coatUpper = new THREE.Mesh(new THREE.CapsuleGeometry(0.165, 0.36, 8, 12), coatMat);
  coatUpper.position.y = 0.38;
  coatUpper.scale.set(1.22, 1.0, 0.82);
  const coatHem = new THREE.Mesh(new THREE.CylinderGeometry(0.18, 0.225, 0.34, 14), coatMat);
  coatHem.position.y = 0.12;
  coatHem.scale.set(1.14, 1.0, 0.84);
  const scarf = new THREE.Mesh(new THREE.TorusGeometry(0.115, 0.046, 8, 16), scarfMat);
  scarf.rotation.x = Math.PI / 2;
  scarf.position.y = 0.65;
  const scarfTail = new THREE.Mesh(new THREE.CapsuleGeometry(0.032, 0.18, 4, 8), scarfMat);
  scarfTail.position.set(0.06, 0.52, 0.14);
  torso.add(coatUpper, coatHem, scarf, scarfTail);

  const head = new THREE.Mesh(new THREE.SphereGeometry(0.115, 14, 12), skinMat);
  head.position.y = 0.79;
  const beanie = new THREE.Mesh(new THREE.SphereGeometry(0.123, 14, 10, 0, Math.PI * 2, 0, Math.PI * 0.62), hatMat);
  beanie.position.y = 0.805;
  const beanieCuff = new THREE.Mesh(new THREE.TorusGeometry(0.118, 0.022, 8, 16), hatMat);
  beanieCuff.rotation.x = Math.PI / 2;
  beanieCuff.position.y = 0.815;
  torso.add(head, beanie, beanieCuff);
  rig.add(torso);

  function buildArm(xOff, holdCup) {
    const sh = new THREE.Group();
    sh.position.set(xOff, 1.40, 0);
    const sleeve = new THREE.Mesh(new THREE.CapsuleGeometry(0.052, 0.40, 6, 10), coatMat);
    sleeve.position.y = -0.24;
    const glove = new THREE.Mesh(new THREE.SphereGeometry(0.046, 8, 8), bootMat);
    glove.position.y = -0.50;
    sh.add(sleeve, glove);
    if (holdCup) {
      const cup = new THREE.Mesh(
        new THREE.CylinderGeometry(0.038, 0.028, 0.12, 10),
        makeMat(0xf5efe6, { roughness: 0.5, emissive: 0xffd2a0, emissiveIntensity: 0.25 }),
      );
      cup.position.set(0, -0.49, 0.065);
      const lid = new THREE.Mesh(new THREE.CylinderGeometry(0.041, 0.041, 0.018, 10), makeMat(0x232323, { roughness: 0.4 }));
      lid.position.set(0, -0.425, 0.065);
      sh.add(cup, lid);
    }
    rig.add(sh);
    return sh;
  }
  const leftArm = buildArm(-0.23, false);
  const rightArm = buildArm(0.23, hasCoffee);

  return {
    root,
    rig,
    torso,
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
  if (moving) person.phase += dt * Math.min(11.5, 4.2 + speedMps * 2.1);
  const amp = moving ? Math.min(0.62, speedMps * 0.16) : 0;
  const s = Math.sin(person.phase);
  const targetLeg = s * amp;
  const blend = Math.min(1, dt * 12);

  person.leftLeg.rotation.x += (targetLeg - person.leftLeg.rotation.x) * blend;
  person.rightLeg.rotation.x += (-targetLeg - person.rightLeg.rotation.x) * blend;
  person.leftArm.rotation.x += (-targetLeg * 0.78 - person.leftArm.rotation.x) * blend;
  const rightBase = person.hasCoffee ? -0.42 : 0;
  const rightTarget = rightBase + (person.hasCoffee ? targetLeg * 0.22 : targetLeg * 0.78);
  person.rightArm.rotation.x += (rightTarget - person.rightArm.rotation.x) * blend;

  const bob = moving ? Math.abs(Math.cos(person.phase)) * 0.045 * Math.min(1, speedMps / 2.2) : Math.sin(performance.now() * 0.002) * 0.006;
  person.rig.position.y += (bob - person.rig.position.y) * blend;
}

export function createPedestrianSystem(scene, sampleGroundY) {
  const group = new THREE.Group();
  scene.add(group);

  const specs = [
    { laneX: -6.7, z: -18.0, dir: 1, speed: 1.25, coat: 0x7c5c43, scarf: 0x992b2b, hat: 0x2c241d, pauseZ: -15.5 },
    { laneX: -6.15, z: -4.0, dir: -1, speed: 1.38, coat: 0x253549, scarf: 0xd9a74a, hat: 0x1a222d, pauseZ: null },
    { laneX: -6.85, z: 9.0, dir: 1, speed: 1.12, coat: 0x4b2430, scarf: 0xdcd3c4, hat: 0x2d171f, pauseZ: 17.5 },
    { laneX: -6.25, z: 20.5, dir: -1, speed: 1.30, coat: 0x2c3b2f, scarf: 0xc96838, hat: 0x1c261e, pauseZ: null },
    { laneX: 4.35, z: -14.5, dir: 1, speed: 1.28, coat: 0x3a3e46, scarf: 0x3b6e8c, hat: 0x22252a, pauseZ: -5.0 },
    { laneX: 4.85, z: 1.0, dir: -1, speed: 1.18, coat: 0x6b4b3e, scarf: 0xe2d8c5, hat: 0x3a2a22, pauseZ: null },
    { laneX: 4.4, z: 13.5, dir: 1, speed: 1.35, coat: 0x1f2836, scarf: 0xa63a3a, hat: 0x141a24, pauseZ: null },
    { laneX: 4.8, z: -22.0, dir: -1, speed: 1.22, coat: 0x54594a, scarf: 0xd8a855, hat: 0x2a2d24, pauseZ: null },
  ];

  const peds = specs.map((sp) => {
    const person = createWinterPerson({
      coatColor: sp.coat,
      scarfColor: sp.scarf,
      hatColor: sp.hat,
      hasCoffee: Math.random() < 0.35,
    });
    const y = sampleGroundY(sp.laneX, sp.z);
    person.root.position.set(sp.laneX, y, sp.z);
    person.root.rotation.y = sp.dir > 0 ? 0 : Math.PI;
    group.add(person.root);
    return {
      person,
      laneX: sp.laneX,
      x: sp.laneX,
      z: sp.z,
      dir: sp.dir,
      baseSpeed: sp.speed,
      pauseZ: sp.pauseZ,
      pauseTimer: 0,
      pausedOnce: false,
    };
  });

  function update(dt, playerPos) {
    for (const p of peds) {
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
      if (playerPos) {
        const dx = p.x - playerPos.x;
        const dz = p.z - playerPos.z;
        const dist = Math.hypot(dx, dz);
        if (dist < 1.35) {
          const pushSign = dx >= 0 ? 1 : -1;
          targetX = p.laneX + pushSign * 0.48;
          targetX = p.laneX < 0
            ? Math.max(-7.35, Math.min(-5.85, targetX))
            : Math.max(4.05, Math.min(5.15, targetX));
          if (dist < 1.05) speed *= 0.25;
        }
      }

      p.x += (targetX - p.x) * Math.min(1, dt * 4.5);
      p.z += p.dir * speed * dt;
      if (p.z > 24.4) { p.z = -24.2; p.pausedOnce = false; }
      else if (p.z < -24.4) { p.z = 24.2; p.pausedOnce = false; }

      const gy = sampleGroundY(p.x, p.z);
      p.person.root.position.set(p.x, gy, p.z);
      const targetYaw = p.pauseTimer > 0 ? (p.laneX < 0 ? -Math.PI / 2 : Math.PI / 2) : (p.dir > 0 ? 0 : Math.PI);
      const diff = Math.atan2(Math.sin(targetYaw - p.person.root.rotation.y), Math.cos(targetYaw - p.person.root.rotation.y));
      p.person.root.rotation.y += diff * Math.min(1, dt * 6);
      animateWinterPerson(p.person, dt, speed);
    }
  }

  function getObstacles() {
    return peds.map((p) => ({ x: p.x, z: p.z, radius: 0.34 }));
  }

  return { group, count: peds.length, update, getObstacles };
}

/**
 * Build a sloped-windshield European sedan/taxi grounded at y = 0, facing +Z.
 */
function buildCarMesh({ bodyColor, isTaxi = false }) {
  const root = new THREE.Group();
  const bodyMat = makeMat(bodyColor, { roughness: 0.24, metalness: 0.56 });
  const trimMat = makeMat(0x16191f, { roughness: 0.65, metalness: 0.25 });
  const glassMat = makeMat(0x182536, { roughness: 0.06, metalness: 0.88 });
  const tireMat = makeMat(0x141518, { roughness: 0.88, metalness: 0.05 });
  const rimMat = makeMat(0xa5aeb8, { roughness: 0.28, metalness: 0.82 });
  const headMat = makeMat(0xfff6dc, { roughness: 0.1, metalness: 0.0, emissive: 0xffe7b3, emissiveIntensity: 3.5 });
  const tailMat = makeMat(0x991111, { roughness: 0.2, metalness: 0.1, emissive: 0xff2218, emissiveIntensity: 2.2 });

  const shadow = new THREE.Mesh(
    new THREE.PlaneGeometry(2.35, 4.75),
    new THREE.MeshBasicMaterial({ map: getShadowTexture(), transparent: true, depthWrite: false }),
  );
  shadow.rotation.x = -Math.PI / 2;
  shadow.position.y = 0.03;
  root.add(shadow);

  // Extruded side profile (X = along car length +Z, Y = height) rotated onto +Z axis
  const bodyShape = new THREE.Shape();
  bodyShape.moveTo(-2.06, 0.28);
  bodyShape.lineTo(2.04, 0.28);
  bodyShape.lineTo(2.10, 0.54);
  bodyShape.lineTo(1.96, 0.78); // sloped front nose
  bodyShape.lineTo(1.02, 0.88); // hood
  bodyShape.lineTo(0.42, 1.38); // raked windshield
  bodyShape.lineTo(-0.82, 1.40); // roof
  bodyShape.lineTo(-1.55, 0.94); // sloped rear glass
  bodyShape.lineTo(-2.05, 0.84); // trunk lip
  bodyShape.lineTo(-2.10, 0.48);
  bodyShape.closePath();

  const bodyGeo = new THREE.ExtrudeGeometry(bodyShape, {
    depth: 1.62,
    bevelEnabled: true,
    bevelThickness: 0.08,
    bevelSize: 0.06,
    bevelSegments: 2,
  });
  bodyGeo.translate(0, 0, -0.81);
  bodyGeo.rotateY(-Math.PI / 2); // local +X profile -> +Z forward
  root.add(new THREE.Mesh(bodyGeo, bodyMat));

  // Sloped tinted greenhouse glass insert (protrudes cleanly outside the beveled body shell)
  const glassShape = new THREE.Shape();
  glassShape.moveTo(1.00, 0.89);
  glassShape.lineTo(0.45, 1.36);
  glassShape.lineTo(-0.80, 1.37);
  glassShape.lineTo(-1.52, 0.94);
  glassShape.closePath();
  const glassGeo = new THREE.ExtrudeGeometry(glassShape, { depth: 1.78, bevelEnabled: false });
  glassGeo.translate(0, 0, -0.89);
  glassGeo.rotateY(-Math.PI / 2);
  const glassMesh = new THREE.Mesh(glassGeo, glassMat);
  glassMesh.scale.set(1.01, 0.97, 1.03);
  root.add(glassMesh);

  // Front grille + lower bumpers
  const grille = new THREE.Mesh(new THREE.BoxGeometry(0.92, 0.22, 0.08), trimMat);
  grille.position.set(0, 0.56, 2.14);
  const bumperR = new THREE.Mesh(new THREE.BoxGeometry(1.74, 0.18, 0.10), trimMat);
  bumperR.position.set(0, 0.36, -2.14);
  root.add(grille, bumperR);

  if (isTaxi) {
    const stripe = new THREE.Mesh(
      new THREE.BoxGeometry(1.80, 0.10, 3.85),
      makeMat(0x2fb36d, { roughness: 0.35, metalness: 0.2 }),
    );
    stripe.position.set(0, 0.56, 0);
    const roofSign = new THREE.Mesh(
      new THREE.BoxGeometry(0.44, 0.15, 0.18),
      makeMat(0xfff3b0, { roughness: 0.3, emissive: 0xffe066, emissiveIntensity: 2.2 }),
    );
    roofSign.position.set(0, 1.54, -0.15);
    root.add(stripe, roofSign);
  }

  for (const sx of [-0.62, 0.62]) {
    const hl = new THREE.Mesh(new THREE.BoxGeometry(0.32, 0.13, 0.10), headMat);
    hl.position.set(sx, 0.64, 2.14);
    const tl = new THREE.Mesh(new THREE.BoxGeometry(0.40, 0.12, 0.10), tailMat);
    tl.position.set(sx, 0.70, -2.14);
    root.add(hl, tl);
  }

  const beamLight = new THREE.PointLight(0xffe9c2, 13.0, 13.5, 1.75);
  beamLight.position.set(0, 0.72, 3.15);
  root.add(beamLight);

  const wheels = [];
  for (const [wx, wz] of [[-0.86, 1.28], [0.86, 1.28], [-0.86, -1.28], [0.86, -1.28]]) {
    const wg = new THREE.Group();
    wg.position.set(wx, 0.32, wz);
    const tire = new THREE.Mesh(new THREE.CylinderGeometry(0.32, 0.32, 0.22, 14), tireMat);
    tire.rotation.z = Math.PI / 2;
    const rim = new THREE.Mesh(new THREE.CylinderGeometry(0.19, 0.19, 0.23, 10), rimMat);
    rim.rotation.z = Math.PI / 2;
    wg.add(tire, rim);
    root.add(wg);
    wheels.push(wg);
  }

  return { root, wheels, beamLight, headMat, tailMat };
}

export function createTrafficSystem(scene, sampleGroundY) {
  const group = new THREE.Group();
  scene.add(group);

  const specs = [
    { laneX: -3.0, z: -16.0, dir: 1, maxSpeed: 4.1, bodyColor: 0xeef2f6, isTaxi: true },
    { laneX: -3.0, z: 11.0, dir: 1, maxSpeed: 3.7, bodyColor: 0x1e293b, isTaxi: false },
    { laneX: 1.1, z: 15.0, dir: -1, maxSpeed: 4.3, bodyColor: 0x8a95a5, isTaxi: false },
  ];

  const cars = specs.map((sp) => {
    const mesh = buildCarMesh({ bodyColor: sp.bodyColor, isTaxi: sp.isTaxi });
    const y = sampleGroundY(sp.laneX, sp.z);
    mesh.root.position.set(sp.laneX, y, sp.z);
    mesh.root.rotation.y = sp.dir > 0 ? 0 : Math.PI;
    group.add(mesh.root);
    return { ...sp, x: sp.laneX, speed: sp.maxSpeed * 0.7, braking: false, mesh };
  });

  function setNightMode(isNight) {
    for (const c of cars) {
      c.mesh.beamLight.visible = isNight;
      c.mesh.headMat.emissiveIntensity = isNight ? 3.8 : 0.8;
      c.mesh.tailMat.emissiveIntensity = isNight ? 2.4 : 0.9;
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
      c.mesh.tailMat.emissiveIntensity = c.braking ? 5.2 : (c.mesh.beamLight.visible ? 2.4 : 0.9);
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
