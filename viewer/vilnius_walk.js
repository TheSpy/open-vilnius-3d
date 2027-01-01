/**
 * Unified 50m Vilniaus g. PBR Street-Walk & Architectural Inspection App.
 * Built directly on top of physically displaced `vilnius_50m_pbr.glb`,
 * `ground_50m.glb`, `buildings_lod2_50m.glb`, and `pbr_lights.json`.
 */
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import {
  createWorldCollider,
  extractArchPortalFromObject3D,
  extractBoxObstaclesFromObject3D,
} from './collision.js';
import {
  createWinterPerson,
  animateWinterPerson,
  createPedestrianSystem,
  createTrafficSystem,
} from './actors.js';

const PLAYER_RADIUS_M = 0.42;
const FIRST_PERSON_EYE_M = 1.62;
const GRAVITY = -16.5;
const VIEW_ORDER = ['third', 'first', 'orbit'];
const VIEW_LABELS = { third: '3rd Person', first: '1st Person', orbit: 'Free Orbit' };

const LANDMARKS = [
  { id: 'pinavija', name: 'Vilniaus g. 21 · Pinavija Bakery', minX: -8.5, maxX: -4.2, minZ: -20.5, maxZ: -11.5 },
  { id: 'arch23', name: 'Vilniaus g. 23 · Old Town Courtyard Arch', minX: -20.5, maxX: -4.2, minZ: 4.5, maxZ: 14.0 },
  { id: 'daantonio', name: 'Vilniaus g. 25 · Da Antonio Trattoria', minX: -8.5, maxX: -4.2, minZ: 14.0, maxZ: 24.5 },
  { id: 'east_cafes', name: 'Vilniaus g. 18 · Old Town Cafés', minX: 2.8, maxX: 6.2, minZ: -15.0, maxZ: 6.0 },
];

const $ = (id) => document.getElementById(id);

function buildGradientSky(stops, addLampSpots = false) {
  const c = document.createElement('canvas');
  c.width = 512;
  c.height = 256;
  const ctx = c.getContext('2d');
  const g = ctx.createLinearGradient(0, 0, 0, c.height);
  for (const [s, col] of stops) g.addColorStop(s, col);
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, c.width, c.height);
  if (addLampSpots) {
    for (let i = 0; i < 10; i++) {
      const x = (i + 0.5) * (c.width / 10);
      const y = c.height * 0.49 + ((i % 2) ? 6 : -4);
      const rg = ctx.createRadialGradient(x, y, 2, x, y, 36);
      rg.addColorStop(0, 'rgba(255, 205, 130, 0.95)');
      rg.addColorStop(0.35, 'rgba(255, 150, 70, 0.35)');
      rg.addColorStop(1, 'rgba(255, 140, 60, 0.0)');
      ctx.fillStyle = rg;
      ctx.fillRect(x - 36, y - 36, 72, 72);
    }
  }
  const tex = new THREE.CanvasTexture(c);
  tex.mapping = THREE.EquirectangularReflectionMapping;
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.needsUpdate = true;
  return tex;
}

function buildSnowfall(scene) {
  const N = 650;
  const pos = new Float32Array(N * 3);
  const vel = new Float32Array(N * 3);
  for (let i = 0; i < N; i++) {
    pos[i * 3] = (Math.random() - 0.5) * 24 - 1.2;
    pos[i * 3 + 1] = Math.random() * 14 + 0.3;
    pos[i * 3 + 2] = (Math.random() - 0.5) * 52;
    vel[i * 3] = (Math.random() - 0.5) * 0.25;
    vel[i * 3 + 1] = -(0.65 + Math.random() * 0.75);
    vel[i * 3 + 2] = (Math.random() - 0.5) * 0.25;
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  const sc = document.createElement('canvas');
  sc.width = 32;
  sc.height = 32;
  const sctx = sc.getContext('2d');
  const sg = sctx.createRadialGradient(16, 16, 1, 16, 16, 15);
  sg.addColorStop(0, 'rgba(255,255,255,0.95)');
  sg.addColorStop(0.5, 'rgba(230,238,252,0.45)');
  sg.addColorStop(1, 'rgba(230,238,252,0)');
  sctx.fillStyle = sg;
  sctx.fillRect(0, 0, 32, 32);
  const mat = new THREE.PointsMaterial({
    color: 0xe6eefc,
    map: new THREE.CanvasTexture(sc),
    size: 0.085,
    transparent: true,
    opacity: 0.68,
    depthWrite: false,
  });
  const points = new THREE.Points(geo, mat);
  scene.add(points);
  return {
    points,
    update(dt) {
      if (!points.visible) return;
      const attr = points.geometry.getAttribute('position');
      const arr = attr.array;
      for (let i = 0; i < arr.length; i += 3) {
        arr[i] += vel[i] * dt;
        arr[i + 1] += vel[i + 1] * dt;
        arr[i + 2] += vel[i + 2] * dt;
        if (arr[i + 1] < 0.15) arr[i + 1] = 14.0;
      }
      attr.needsUpdate = true;
    },
  };
}

/** Enable real-time cast/receive shadows on opaque actor meshes while leaving blobs, glass & beam cones untouched. */
function enableActorShadows(root) {
  root.traverse((o) => {
    if (!o.isMesh || !o.material) return;
    const mats = Array.isArray(o.material) ? o.material : [o.material];
    const skipShadow = Boolean(o.userData?.noShadow) || mats.some((m) => m.transparent || m.isMeshBasicMaterial);
    o.castShadow = !skipShadow;
    o.receiveShadow = !skipShadow;
  });
}

/** Build a lightweight metric wireframe overlay from the canonical LoD2.2 building mesh. */
function buildLod2Wireframe(bldgScene) {
  const group = new THREE.Group();
  const wireMat = new THREE.MeshBasicMaterial({
    color: 0x38bdf8,
    wireframe: true,
    transparent: true,
    opacity: 0.35,
    depthTest: false,
    depthWrite: false,
  });
  bldgScene.updateMatrixWorld(true);
  bldgScene.traverse((o) => {
    if (!o.isMesh || !o.geometry) return;
    const m = new THREE.Mesh(o.geometry, wireMat);
    m.applyMatrix4(o.matrixWorld);
    group.add(m);
  });
  group.visible = false;
  return group;
}

/** Scale a glTF material's normalMap intensity while preserving loader-established handedness signs. */
export function scaleFacadeNormalMap(material, factor = 1.2) {
  if (!material || !material.normalMap || !material.normalScale) return;
  material.normalScale.multiplyScalar(factor);
}

/** Optional WebAudio procedural cobblestone footsteps (unlocked only on user click). */
function createStepAudio() {
  let ctx = null;
  let enabled = false;
  let stepAccum = 0;

  function toggle() {
    enabled = !enabled;
    if (enabled && !ctx) {
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      if (AudioCtx) ctx = new AudioCtx();
    }
    if (ctx && ctx.state === 'suspended' && enabled) ctx.resume().catch(() => {});
    return enabled;
  }

  function tick(dt, speedMps, onGround) {
    if (!enabled || !ctx || !onGround || speedMps < 0.35) return;
    stepAccum += dt * (1.2 + speedMps * 0.45);
    if (stepAccum < 1.0) return;
    stepAccum = 0;
    const now = ctx.currentTime;
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = 'triangle';
    osc.frequency.setValueAtTime(115 + Math.random() * 35, now);
    osc.frequency.exponentialRampToValueAtTime(48, now + 0.055);
    gain.gain.setValueAtTime(0.06, now);
    gain.gain.exponentialRampToValueAtTime(0.001, now + 0.06);
    osc.connect(gain).connect(ctx.destination);
    osc.start(now);
    osc.stop(now + 0.065);
  }

  return { toggle, isEnabled: () => enabled, tick };
}

export async function bootVilniusWalkGame() {
  const isStatic = Boolean(document.querySelector('meta[name="pbr-static"][content="true"]'));
  const squarePrefix = isStatic ? './square' : '/square';

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(58, Math.max(1, innerWidth) / Math.max(1, innerHeight), 0.08, 350);
  const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.setSize(innerWidth, innerHeight);
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFShadowMap;
  $('viewport').appendChild(renderer.domElement);

  const orbitControls = new OrbitControls(camera, renderer.domElement);
  orbitControls.enableDamping = true;
  orbitControls.dampingFactor = 0.08;
  orbitControls.minDistance = 0.8;
  orbitControls.maxDistance = 85.0;
  orbitControls.maxPolarAngle = Math.PI * 0.495;
  orbitControls.enabled = false;

  const pmrem = new THREE.PMREMGenerator(renderer);
  pmrem.compileEquirectangularShader();
  // Silvery Baltic overcast winter sky matching the real Vilniaus g. 4K footage: bright cool-grey cloud deck
  // that reflects brilliantly off wet dark granite cobblestones & flamed granite sidewalks.
  const skyDayBgTex = buildGradientSky([
    [0.0, '#b9c4cf'], [0.24, '#ced6de'], [0.46, '#e2e7ec'],
    [0.50, '#d8dfe6'], [0.58, '#8d96a0'], [1.0, '#2a313a'],
  ], false);
  const skyDayEnvTex = buildGradientSky([
    [0.0, '#cdd7e0'], [0.28, '#e3e8ee'], [0.47, '#f2f5f8'],
    [0.51, '#c8d0d8'], [0.64, '#5a636d'], [1.0, '#1e242c'],
  ], false);
  // Crisp Baltic winter blue-hour night background (ZERO fake giant orange sun orbs hovering at street ends!)
  const skyNightBgTex = buildGradientSky([
    [0.0, '#040710'], [0.30, '#0a1224'], [0.46, '#152036'],
    [0.51, '#1c1d28'], [0.62, '#0c0f17'], [1.0, '#05070c'],
  ], false);
  // Separate PMREM reflection probe keeps subtle warm streetlamp & shopwindow shimmer on wet cobbles
  const skyNightEnvTex = buildGradientSky([
    [0.0, '#050914'], [0.32, '#0c152b'], [0.47, '#1a253d'],
    [0.51, '#2a2224'], [0.62, '#0e111a'], [1.0, '#05070c'],
  ], true);
  const envDay = pmrem.fromEquirectangular(skyDayEnvTex).texture;
  const envNight = pmrem.fromEquirectangular(skyNightEnvTex).texture;
  const fogDay = new THREE.FogExp2(0xd8dfe6, 0.0175);
  const fogNight = new THREE.FogExp2(0x0b101c, 0.0195);

  const hemi = new THREE.HemisphereLight(0x3a5284, 0x12151f, 0.44);
  const sun = new THREE.DirectionalLight(0x6b8cff, 0.30);
  sun.position.set(22, 26, -16);
  sun.castShadow = true;
  sun.shadow.mapSize.set(2048, 2048);
  sun.shadow.camera.left = -28;
  sun.shadow.camera.right = 28;
  sun.shadow.camera.top = 28;
  sun.shadow.camera.bottom = -28;
  sun.shadow.camera.near = 2;
  sun.shadow.camera.far = 115;
  sun.shadow.bias = -0.00045;
  sun.shadow.normalBias = 0.032;

  const pbrGroup = new THREE.Group();
  const lightsGroup = new THREE.Group();
  scene.add(hemi, sun, pbrGroup, lightsGroup);

  const snow = buildSnowfall(scene);
  const collider = createWorldCollider();
  const audio = createStepAudio();

  // Articulated winter player (starts on West sidewalk facing South along Vilniaus g.)
  const player = createWinterPerson({
    coatColor: 0x1b212b,
    scarfColor: 0x7d282b,
    hatColor: 0x151920,
    hasCoffee: true,
  });
  enableActorShadows(player.root);
  scene.add(player.root);

  const state = {
    ready: false,
    viewMode: 'third', // 'third' | 'first' | 'orbit'
    timeOfDay: 'night', // 'night' | 'day'
    ambientOn: true,
    lod2Wireframe: false,
    aoMaterialsCount: 0,
    pbrTriangles: 0,
    pos: new THREE.Vector3(-6.25, 0.14, -18.5),
    velY: 0,
    onGround: true,
    playerYaw: 0, // 0 faces +Z (South down Vilniaus g.)
    camYaw: Math.PI, // looking toward +Z from behind player
    camPitch: -0.14,
    camDist: 3.6,
    speedMps: 0,
    walkBobPhase: 0,
    landmarksFound: new Set(),
    lastZone: 'Vilniaus g. · Old Town',
    fps: { p50: 0, p1: 0 },
    errors: [],
    lastCollision: { hitWall: false, hitObstacle: false },
  };

  let peds = null;
  let traffic = null;
  let lod2WireGroup = null;

  function applyTimeOfDay(nextMode) {
    const m = nextMode === 'day' ? 'day' : 'night';
    state.timeOfDay = m;
    const isNight = m === 'night';
    lightsGroup.visible = isNight;
    snow.points.visible = isNight;
    scene.environment = isNight ? envNight : envDay;
    scene.background = isNight ? skyNightBgTex : skyDayBgTex;
    scene.fog = isNight ? fogNight : fogDay;
    renderer.toneMappingExposure = isNight ? 1.14 : 1.04;

    if (isNight) {
      hemi.color.setHex(0x3a5284);
      hemi.groundColor.setHex(0x12151f);
      hemi.intensity = 0.46;
      sun.color.setHex(0x6b8cff);
      sun.intensity = 0.26;
      sun.position.set(16, 30, -14);
    } else {
      // Authentic overcast Vilnius winter daylight (matching the 4K footage: cool diffuse skylight,
      // soft directional modeling without harsh yellow sun, warm shopfronts still glowing softly!)
      hemi.color.setHex(0xdce5ef);
      hemi.groundColor.setHex(0x3b424c);
      hemi.intensity = 1.28;
      sun.color.setHex(0xedf2f8);
      sun.intensity = 1.18;
      sun.position.set(18, 30, -14);
    }
    sun.shadow.camera.updateProjectionMatrix();

    pbrGroup.traverse((o) => {
      if (!o.isMesh || !o.material) return;
      const mats = Array.isArray(o.material) ? o.material : [o.material];
      for (const mat of mats) {
        const nm = String(mat.name || '');
        if (nm.startsWith('pbr_facade_')) mat.emissiveIntensity = isNight ? 1.85 : 0.62;
        else if (nm === 'pbr_lamp_bulb_warm') mat.emissiveIntensity = isNight ? 6.5 : 1.15;
        else if (nm.startsWith('pbr_prop_')) mat.emissiveIntensity = isNight ? 0.48 : 0.16;
        mat.needsUpdate = true;
      }
    });
    traffic?.setNightMode(isNight);
    $('btn-time').textContent = isNight ? '[N] Night' : '[N] Day';
    $('pill-time').textContent = isNight ? 'Night' : 'Day';
    syncDebug();
    return m;
  }

  function applyViewMode(nextMode) {
    const prev = state.viewMode;
    const m = VIEW_ORDER.includes(nextMode) ? nextMode : 'third';
    state.viewMode = m;
    const isOrbit = m === 'orbit';
    orbitControls.enabled = isOrbit;
    player.root.visible = m === 'third';

    if (m === 'first') {
      if (prev === 'third') {
        state.camYaw = state.playerYaw + Math.PI;
        state.camPitch = Math.max(-0.6, Math.min(0.6, state.camPitch));
      }
    } else if (isOrbit) {
      if (document.pointerLockElement === renderer.domElement) {
        document.exitPointerLock?.();
      }
      if (prev !== 'orbit') {
        orbitControls.target.set(state.pos.x - 1.2, state.pos.y + 3.2, state.pos.z + 2.5);
        camera.position.set(state.pos.x + 8.5, state.pos.y + 6.5, state.pos.z - 8.5);
        orbitControls.update();
      }
    }

    const label = VIEW_LABELS[m];
    $('btn-view').textContent = `[V] ${label}`;
    $('pill-view').textContent = label;
    $('btn-lock').style.display = isOrbit ? 'none' : '';
    $('touch-pad').classList.toggle('hidden', isOrbit);
    syncDebug();
    return m;
  }

  function applyAmbient(on) {
    const enabled = Boolean(on);
    state.ambientOn = enabled;
    if (peds) peds.group.visible = enabled;
    if (traffic) traffic.group.visible = enabled;
    $('btn-ambient').textContent = enabled ? '[C] Ambient: On' : '[C] Ambient: Off';
    $('btn-ambient').classList.toggle('active', !enabled);
    syncDebug();
    return enabled;
  }

  function applyLod2Wireframe(on) {
    const enabled = Boolean(on);
    state.lod2Wireframe = enabled;
    if (lod2WireGroup) lod2WireGroup.visible = enabled;
    syncDebug();
    return enabled;
  }

  function setOrbitCamera(posArr, targetArr) {
    if (state.viewMode !== 'orbit') applyViewMode('orbit');
    if (Array.isArray(posArr) && posArr.length >= 3) {
      camera.position.set(Number(posArr[0]), Number(posArr[1]), Number(posArr[2]));
    }
    if (Array.isArray(targetArr) && targetArr.length >= 3) {
      orbitControls.target.set(Number(targetArr[0]), Number(targetArr[1]), Number(targetArr[2]));
    }
    orbitControls.update();
    syncDebug();
    return {
      cameraPos: camera.position.toArray(),
      target: orbitControls.target.toArray(),
    };
  }

  function showToast(text) {
    const el = $('toast');
    el.textContent = text;
    el.classList.add('show');
    clearTimeout(showToast._t);
    showToast._t = setTimeout(() => el.classList.remove('show'), 2800);
  }

  function updateZoneAndLandmarks() {
    const { x, z } = state.pos;
    let zone = (x >= -5.5 && x <= 3.5) ? 'Vilniaus g. · Wet Cobblestone Roadway' : 'Vilniaus g. · Old Town Sidewalk';
    for (const lm of LANDMARKS) {
      if (x >= lm.minX && x <= lm.maxX && z >= lm.minZ && z <= lm.maxZ) {
        zone = lm.name;
        if (!state.landmarksFound.has(lm.id)) {
          state.landmarksFound.add(lm.id);
          showToast(`Discovered (${state.landmarksFound.size}/${LANDMARKS.length}): ${lm.name}`);
          $('pill-quest').textContent = `Landmarks ${state.landmarksFound.size}/${LANDMARKS.length}`;
        }
        break;
      }
    }
    if (zone !== state.lastZone) {
      state.lastZone = zone;
      $('zone-label').textContent = zone;
    }
  }

  function teleport(x, z, yaw = null) {
    const dynObs = (state.ambientOn && traffic) ? traffic.getObstacles() : [];
    const res = collider.resolvePlayer(x, z, PLAYER_RADIUS_M, dynObs);
    state.pos.set(res.x, collider.sampleGroundY(res.x, res.z), res.z);
    state.velY = 0;
    state.onGround = true;
    if (yaw !== null) {
      state.playerYaw = yaw;
      state.camYaw = yaw + Math.PI;
    }
    player.root.position.copy(state.pos);
    player.root.rotation.y = state.playerYaw;
    updateZoneAndLandmarks();
    syncDebug();
    return res;
  }

  // Input listeners (WASD / Arrows / Shift Sprint / Space Hop / Drag or Pointer-Lock Look / Wheel Zoom)
  const keys = new Set();
  const touchMove = { fwd: 0, back: 0, left: 0, right: 0 };
  let dragLook = null;

  renderer.domElement.addEventListener('pointerdown', (e) => {
    if (state.viewMode === 'orbit') return;
    if (e.pointerType !== 'mouse' || e.button === 0) dragLook = { id: e.pointerId, x: e.clientX, y: e.clientY };
  });
  window.addEventListener('pointermove', (e) => {
    if (state.viewMode === 'orbit') return;
    if (document.pointerLockElement === renderer.domElement) {
      state.camYaw -= e.movementX * 0.0026;
      state.camPitch = Math.max(-1.05, Math.min(0.65, state.camPitch - e.movementY * 0.0024));
    } else if (dragLook && e.pointerId === dragLook.id) {
      state.camYaw -= (e.clientX - dragLook.x) * 0.0042;
      state.camPitch = Math.max(-1.05, Math.min(0.65, state.camPitch - (e.clientY - dragLook.y) * 0.0036));
      dragLook.x = e.clientX;
      dragLook.y = e.clientY;
    }
  });
  window.addEventListener('pointerup', (e) => { if (dragLook && e.pointerId === dragLook.id) dragLook = null; });
  window.addEventListener('pointercancel', () => { dragLook = null; });
  renderer.domElement.addEventListener('wheel', (e) => {
    if (state.viewMode !== 'third') return;
    state.camDist = Math.max(2.0, Math.min(6.5, state.camDist + e.deltaY * 0.003));
  }, { passive: true });

  function cycleViewMode() {
    const idx = VIEW_ORDER.indexOf(state.viewMode);
    return applyViewMode(VIEW_ORDER[(idx + 1) % VIEW_ORDER.length]);
  }

  window.addEventListener('keydown', (e) => {
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    if (e.code === 'Space' && state.viewMode !== 'orbit') {
      e.preventDefault();
      if (state.onGround && !e.repeat) {
        state.velY = 5.2;
        state.onGround = false;
      }
      return;
    }
    if (!e.repeat) {
      if (e.code === 'KeyV') { cycleViewMode(); return; }
      if (e.code === 'KeyN') { applyTimeOfDay(state.timeOfDay === 'night' ? 'day' : 'night'); return; }
      if (e.code === 'KeyC') { applyAmbient(!state.ambientOn); return; }
      if (e.code === 'KeyL') { applyLod2Wireframe(!state.lod2Wireframe); return; }
      if (e.code === 'KeyH') { $('help-card').classList.toggle('hidden'); return; }
      if (e.code === 'KeyU') {
        const on = audio.toggle();
        $('btn-sound').textContent = on ? '[U] Sound: On' : '[U] Sound: Off';
        return;
      }
    }
    keys.add(e.code);
  });
  window.addEventListener('keyup', (e) => keys.delete(e.code));
  window.addEventListener('blur', () => { keys.clear(); dragLook = null; });
  window.addEventListener('resize', () => {
    camera.aspect = Math.max(1, innerWidth) / Math.max(1, innerHeight);
    camera.updateProjectionMatrix();
    renderer.setSize(innerWidth, innerHeight);
  });

  $('btn-view').onclick = () => cycleViewMode();
  $('btn-time').onclick = () => applyTimeOfDay(state.timeOfDay === 'night' ? 'day' : 'night');
  $('btn-ambient').onclick = () => applyAmbient(!state.ambientOn);
  $('btn-lock').onclick = () => { if (state.viewMode !== 'orbit') renderer.domElement.requestPointerLock?.(); };
  $('btn-help').onclick = () => $('help-card').classList.toggle('hidden');
  $('btn-sound').onclick = () => {
    const on = audio.toggle();
    $('btn-sound').textContent = on ? '[U] Sound: On' : '[U] Sound: Off';
  };
  document.querySelectorAll('[data-move]').forEach((btn) => {
    const dir = btn.dataset.move;
    const stop = () => { touchMove[dir] = 0; };
    btn.addEventListener('pointerdown', (e) => { e.preventDefault(); touchMove[dir] = 1; btn.setPointerCapture?.(e.pointerId); });
    for (const ev of ['pointerup', 'pointercancel', 'lostpointercapture']) btn.addEventListener(ev, stop);
  });

  function syncDebug() {
    window.__GAME_DEBUG__ = {
      ready: state.ready,
      viewMode: state.viewMode,
      timeOfDay: state.timeOfDay,
      ambientOn: state.ambientOn,
      lod2Wireframe: state.lod2Wireframe,
      shadowsEnabled: renderer.shadowMap.enabled,
      aoMaterialsCount: state.aoMaterialsCount,
      pbrTriangles: state.pbrTriangles,
      playerPos: [Number(state.pos.x.toFixed(3)), Number(state.pos.y.toFixed(3)), Number(state.pos.z.toFixed(3))],
      cameraPos: [Number(camera.position.x.toFixed(3)), Number(camera.position.y.toFixed(3)), Number(camera.position.z.toFixed(3))],
      colliders: collider.getStats(),
      lastCollision: { ...state.lastCollision },
      pedestrianCount: peds ? peds.count : 0,
      carCount: traffic ? traffic.count : 0,
      landmarksFound: Array.from(state.landmarksFound),
      zone: state.lastZone,
      fps: { ...state.fps },
      errors: [...state.errors],
      setViewMode: applyViewMode,
      setTimeOfDay: applyTimeOfDay,
      setAmbient: applyAmbient,
      setLod2Wireframe: applyLod2Wireframe,
      setOrbitCamera,
      teleport,
      resolveTestMove: (x, z, fromX = null, fromZ = null) =>
        collider.resolvePlayer(
          x,
          z,
          PLAYER_RADIUS_M,
          (state.ambientOn && traffic) ? traffic.getObstacles() : [],
          fromX,
          fromZ,
        ),
    };
  }

  // Load physically displaced Blender PBR world + canonical LiDAR ground & LoD2.2 building colliders + ENU lights
  const gltf = new GLTFLoader();
  const maxAniso = Math.min(8, renderer.capabilities.getMaxAnisotropy());
  const [pbrG, groundG, bldgG, lightsJson] = await Promise.all([
    gltf.loadAsync(`${squarePrefix}/vilnius_50m_pbr.glb`),
    gltf.loadAsync(`${squarePrefix}/ground_50m.glb`),
    gltf.loadAsync(`${squarePrefix}/buildings_lod2_50m.glb`),
    fetch(`${squarePrefix}/pbr/pbr_lights.json`).then((r) => {
      if (!r.ok) {
        state.errors.push(`pbr_lights: HTTP ${r.status}`);
        return { lights: [] };
      }
      return r.json();
    }).catch((e) => {
      state.errors.push(`pbr_lights: ${e.message}`);
      return { lights: [] };
    }),
  ]);

  pbrGroup.add(pbrG.scene);
  const aoMatsSeen = new Set();
  const scaledNormalMats = new Set();
  let triTotal = 0;
  pbrG.scene.traverse((o) => {
    if (!o.isMesh || !o.material) return;
    if (o.geometry) {
      const idx = o.geometry.index;
      const posAttr = o.geometry.attributes?.position;
      if (idx) triTotal += Math.floor(idx.count / 3);
      else if (posAttr) triTotal += Math.floor(posAttr.count / 3);
    }
    const mats = Array.isArray(o.material) ? o.material : [o.material];
    const isGround = mats.every((m) => String(m.name || '').startsWith('pbr_ground_'));
    const hasAlphaBlend = mats.some((m) => m.transparent && !(m.alphaTest > 0));
    o.castShadow = !isGround && !hasAlphaBlend;
    o.receiveShadow = true;

    for (const m of mats) {
      const nm = String(m.name || '');
      // Strong wet-granite specular reflections on cobblestone road & rain-damp granite sidewalk slabs
      m.envMapIntensity = nm.includes('cobblestone') ? 2.15 : (nm.includes('sidewalk') || nm.includes('granite_curb') ? 1.70 : 0.88);
      if (m.map) m.map.anisotropy = maxAniso;
      if (m.normalMap) {
        m.normalMap.anisotropy = maxAniso;
        if (nm.startsWith('pbr_facade_') && !scaledNormalMats.has(m)) {
          scaleFacadeNormalMap(m, 1.15);
          scaledNormalMats.add(m);
        }
      }
      if (m.aoMap) {
        m.aoMap.anisotropy = maxAniso;
        m.aoMapIntensity = nm.startsWith('pbr_facade_') ? 0.90 : 0.72;
        aoMatsSeen.add(nm || m.uuid);
      }
    }
  });
  state.aoMaterialsCount = aoMatsSeen.size;
  state.pbrTriangles = triTotal;

  // Register exact LiDAR ground, LoD2.2 building hulls, walkable #23 archway portal, and 10 planter boxes
  collider.setGroundMesh(groundG.scene);
  collider.setBuildingsMesh(bldgG.scene);
  const arch23Portal = extractArchPortalFromObject3D(pbrG.scene, { prefix: 'arch23' });
  if (arch23Portal) {
    collider.setWalkablePortals([arch23Portal]);
  } else {
    console.warn('No arch23 walk-in tunnel meshes found in PBR GLB; #23 portal collision disabled');
  }
  let planterBoxes = extractBoxObstaclesFromObject3D(pbrG.scene, { namePattern: /^planter_rim_\d+$/i });
  if (planterBoxes.length === 0) {
    planterBoxes = extractBoxObstaclesFromObject3D(pbrG.scene, { namePattern: /^planter_box_\d+$/i });
  }
  if (planterBoxes.length === 0) {
    console.warn('No planter_rim_*/planter_box_* meshes found in PBR GLB; planter box collisions disabled');
  }
  collider.setStaticBoxes(planterBoxes);
  lod2WireGroup = buildLod2Wireframe(bldgG.scene);
  scene.add(lod2WireGroup);

  // Place geolocated ENU streetlamps + shopfront bounce lights + register streetlamp pole colliders
  const poleObstacles = [];
  for (const l of (lightsJson.lights || [])) {
    if (!Array.isArray(l.position_enu) || l.position_enu.length < 3) continue;
    const [px, py, pz] = l.position_enu;
    const isPole = l.category === 'streetlamp';
    const pt = new THREE.PointLight(isPole ? 0xffae52 : 0xffb866, isPole ? 28.0 : 12.0, isPole ? 26.0 : 14.0, 1.65);
    pt.position.set(px, py, pz);
    lightsGroup.add(pt);
    if (isPole) poleObstacles.push({ x: px, z: pz, radius: 0.22 });
  }
  // Consolidated sidewalk bounce lights (net -4 PointLights vs prior 8 bounce lights for smoother Night FPS)
  for (const [lx, ly, lz, intensity] of [[-6.3, 2.7, -15.5, 11.0], [-6.3, 2.7, 17.0, 11.0], [4.1, 2.7, -3.5, 9.0]]) {
    const f = new THREE.PointLight(0xffad52, intensity, 18.0, 1.75);
    f.position.set(lx, ly, lz);
    lightsGroup.add(f);
  }
  if (arch23Portal) {
    // Warm hanging tunnel lantern illuminating the 3D vaulted stone ribs, cobblestones, and rear courtyard doorway
    const tunnelLamp = new THREE.PointLight(0xffa84c, 13.0, 19.0, 1.65);
    const vaultTop = Number.isFinite(arch23Portal.maxY) ? arch23Portal.maxY : 4.0;
    tunnelLamp.position.set(0.5 * (arch23Portal.frontX + arch23Portal.backX) - 0.6, Math.min(3.75, vaultTop - 0.55), arch23Portal.centerZ);
    lightsGroup.add(tunnelLamp);
  }
  collider.setStaticObstacles(poleObstacles);

  // Spawn ambient Vilnius pedestrians (steering around planter boxes) & cars with real shadows
  peds = createPedestrianSystem(scene, (x, z) => collider.sampleGroundY(x, z), planterBoxes);
  traffic = createTrafficSystem(scene, (x, z) => collider.sampleGroundY(x, z));
  enableActorShadows(peds.group);
  enableActorShadows(traffic.group);

  const qs = new URLSearchParams(location.search);
  applyTimeOfDay(qs.get('time') === 'day' ? 'day' : 'night');
  applyAmbient(qs.get('ambient') !== 'off');
  const qView = qs.get('view');
  applyViewMode(VIEW_ORDER.includes(qView) ? qView : 'third');
  // Start just North of Pinavija so discovering landmark 1/4 is earned by strolling forward
  teleport(-6.25, -21.8, 0);

  $('loader').classList.add('hidden');
  state.ready = true;
  syncDebug();

  // Main simulation loop
  const frameTimes = [];
  const tmpAnchor = new THREE.Vector3();
  const tmpPivot = new THREE.Vector3();
  const tmpDesiredCam = new THREE.Vector3();
  const tmpOrbFwd = new THREE.Vector3();
  const tmpOrbRight = new THREE.Vector3();
  const tmpOrbDelta = new THREE.Vector3();
  let lastMs = performance.now();
  let lastHudMs = 0;

  function animate(nowMs) {
    requestAnimationFrame(animate);
    if (document.hidden) { lastMs = nowMs; return; }
    const dtMs = nowMs - lastMs;
    lastMs = nowMs;
    if (dtMs > 0.5 && dtMs < 500) { frameTimes.push(dtMs); if (frameTimes.length > 120) frameTimes.shift(); }
    const dt = Math.min(dtMs / 1000, 0.06);

    if (state.viewMode === 'orbit') {
      // Free Orbit fly pan via WASD / Arrows / Q / E
      const fIn = (keys.has('KeyW') || keys.has('ArrowUp') ? 1 : 0) - (keys.has('KeyS') || keys.has('ArrowDown') ? 1 : 0);
      const rIn = (keys.has('KeyD') || keys.has('ArrowRight') ? 1 : 0) - (keys.has('KeyA') || keys.has('ArrowLeft') ? 1 : 0);
      const uIn = (keys.has('KeyE') ? 1 : 0) - (keys.has('KeyQ') ? 1 : 0);
      if (fIn || rIn || uIn) {
        const flySpeed = (keys.has('ShiftLeft') || keys.has('ShiftRight')) ? 14.0 : 6.5;
        camera.getWorldDirection(tmpOrbFwd);
        tmpOrbFwd.y = 0;
        if (tmpOrbFwd.lengthSq() > 1e-6) tmpOrbFwd.normalize();
        else tmpOrbFwd.set(0, 0, 1);
        tmpOrbRight.crossVectors(tmpOrbFwd, camera.up).normalize();
        tmpOrbDelta.set(0, 0, 0)
          .addScaledVector(tmpOrbFwd, fIn)
          .addScaledVector(tmpOrbRight, rIn);
        tmpOrbDelta.y += uIn;
        if (tmpOrbDelta.lengthSq() > 1e-6) {
          tmpOrbDelta.normalize().multiplyScalar(flySpeed * dt);
          camera.position.add(tmpOrbDelta);
          orbitControls.target.add(tmpOrbDelta);
        }
      }
      orbitControls.update();
    } else {
      // 1. Player movement relative to camera yaw
      const fIn = (keys.has('KeyW') || keys.has('ArrowUp') || touchMove.fwd ? 1 : 0)
        - (keys.has('KeyS') || keys.has('ArrowDown') || touchMove.back ? 1 : 0);
      const rIn = (keys.has('KeyD') || keys.has('ArrowRight') || touchMove.right ? 1 : 0)
        - (keys.has('KeyA') || keys.has('ArrowLeft') || touchMove.left ? 1 : 0);

      const maxSpeed = (keys.has('ShiftLeft') || keys.has('ShiftRight')) ? 4.8 : 2.55;
      let moveX = 0;
      let moveZ = 0;
      if (fIn || rIn) {
        const fwdX = -Math.sin(state.camYaw);
        const fwdZ = -Math.cos(state.camYaw);
        const rightX = Math.cos(state.camYaw);
        const rightZ = -Math.sin(state.camYaw);
        const rawX = fwdX * fIn + rightX * rIn;
        const rawZ = fwdZ * fIn + rightZ * rIn;
        const len = Math.hypot(rawX, rawZ) || 1;
        moveX = (rawX / len) * maxSpeed;
        moveZ = (rawZ / len) * maxSpeed;

        // Smoothly turn character toward travel vector in 3rd-person
        const desiredYaw = Math.atan2(moveX, moveZ);
        const dYaw = Math.atan2(Math.sin(desiredYaw - state.playerYaw), Math.cos(desiredYaw - state.playerYaw));
        state.playerYaw += dYaw * Math.min(1, dt * 11);
      }

      const dynObs = state.ambientOn ? traffic.getObstacles().concat(peds.getObstacles()) : [];
      const nextX = state.pos.x + moveX * dt;
      const nextZ = state.pos.z + moveZ * dt;
      const res = collider.resolvePlayer(nextX, nextZ, PLAYER_RADIUS_M, dynObs, state.pos.x, state.pos.z);
      state.lastCollision = { hitWall: res.hitWall, hitObstacle: res.hitObstacle };
      const actualDist = Math.hypot(res.x - state.pos.x, res.z - state.pos.z);
      state.speedMps = dt > 1e-4 ? actualDist / dt : 0;
      state.pos.x = res.x;
      state.pos.z = res.z;

      // Vertical gravity & exact LiDAR ground snap
      const groundY = collider.sampleGroundY(state.pos.x, state.pos.z);
      if (!state.onGround || state.velY > 0) {
        state.velY += GRAVITY * dt;
        state.pos.y += state.velY * dt;
        if (state.pos.y <= groundY) {
          state.pos.y = groundY;
          state.velY = 0;
          state.onGround = true;
        }
      } else {
        state.pos.y += (groundY - state.pos.y) * Math.min(1, dt * 18);
      }

      player.root.position.copy(state.pos);
      player.root.rotation.y = state.playerYaw;
      animateWinterPerson(player, dt, state.onGround ? state.speedMps : 0.4);
      audio.tick(dt, state.speedMps, state.onGround);
      updateZoneAndLandmarks();

      // 3. Camera positioning (3rd-Person wall-clipped over-the-shoulder OR 1st-Person eye-level)
      if (state.viewMode === 'first') {
        if (state.speedMps > 0.15 && state.onGround) state.walkBobPhase += dt * (5.5 + state.speedMps * 1.4);
        const bob = state.speedMps > 0.15 && state.onGround ? Math.sin(state.walkBobPhase) * 0.032 : 0;
        camera.position.set(state.pos.x, state.pos.y + FIRST_PERSON_EYE_M + bob, state.pos.z);
        camera.rotation.order = 'YXZ';
        camera.rotation.set(state.camPitch, state.camYaw, 0);
        state.playerYaw = state.camYaw + Math.PI;
      } else {
        const rightX = Math.cos(state.camYaw);
        const rightZ = -Math.sin(state.camYaw);
        tmpAnchor.set(state.pos.x, state.pos.y + 1.54, state.pos.z);
        tmpPivot.set(state.pos.x + rightX * 0.36, state.pos.y + 1.54, state.pos.z + rightZ * 0.36);
        const horiz = Math.cos(state.camPitch) * state.camDist;
        const vert = -Math.sin(state.camPitch) * state.camDist;
        tmpDesiredCam.set(
          tmpPivot.x + Math.sin(state.camYaw) * horiz,
          tmpPivot.y + vert + 0.35,
          tmpPivot.z + Math.cos(state.camYaw) * horiz,
        );
        // Smooth camera first, THEN enforce wall collision & near-plane clearance on the final rendered position
        camera.position.lerp(tmpDesiredCam, Math.min(1, dt * 16));
        const safeCam = collider.clampCamera(tmpPivot, camera.position, 0.28, tmpAnchor);
        camera.position.copy(safeCam);
        player.root.visible = camera.position.distanceTo(tmpAnchor) > 0.72;
        camera.lookAt(tmpPivot.x - Math.sin(state.camYaw) * 2.5, tmpPivot.y + Math.sin(state.camPitch) * 1.8, tmpPivot.z - Math.cos(state.camYaw) * 2.5);
      }
    }

    // 2. Ambient Vilnius traffic, pedestrians & snowfall
    if (state.ambientOn) {
      const playerAvoidPos = state.viewMode === 'orbit' ? null : state.pos;
      peds.update(dt, playerAvoidPos);
      traffic.update(dt, playerAvoidPos);
    }
    snow.update(dt);

    renderer.render(scene, camera);

    if (nowMs - lastHudMs > 300) {
      lastHudMs = nowMs;
      if (frameTimes.length >= 4) {
        const s = [...frameTimes].sort((a, b) => a - b);
        const p50 = s[Math.floor(s.length * 0.5)];
        const p99 = s[Math.min(s.length - 1, Math.floor(s.length * 0.99))];
        state.fps.p50 = p50 > 0 ? 1000 / p50 : 0;
        state.fps.p1 = p99 > 0 ? 1000 / p99 : 0;
        $('pill-fps').textContent = `${state.fps.p50.toFixed(0)} fps`;
      }
      const refPos = state.viewMode === 'orbit' ? camera.position : state.pos;
      $('coords').textContent = `XYZ (${refPos.x.toFixed(1)}, ${refPos.y.toFixed(1)}, ${refPos.z.toFixed(1)})m`;
      syncDebug();
    }
  }

  requestAnimationFrame(animate);
}
