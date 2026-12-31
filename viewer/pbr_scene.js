/**
 * Relightable Day / Night PBR Mesh module for the 50m Vilniaus g. Walk-In Lab.
 * Loads Blender-assembled `vilnius_50m_pbr.glb` + Gemini-raycast `pbr_lights.json`,
 * builds procedural PMREM wet-reflection cubemaps, dynamic warm streetlamp PointLights,
 * ACES Filmic tone mapping, atmospheric winter fog, and subtle night snowfall particles.
 */
import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';

export function createPbrController({
  scene,
  renderer,
  sun,
  hemi,
  resolveAssetUrls,
  onSkyRestore,
  getSplatsVisible,
  setSplatsVisible,
  onWarn,
}) {
  const pbrGroup = new THREE.Group();
  const lightsGroup = new THREE.Group();
  pbrGroup.visible = false;
  lightsGroup.visible = false;
  scene.add(pbrGroup, lightsGroup);

  const pmrem = new THREE.PMREMGenerator(renderer);
  pmrem.compileEquirectangularShader();

  let loaded = false;
  let loading = null;
  let mode = 'off'; // 'off' | 'day' | 'night'
  let reqSeq = 0;
  let savedSplatsVisible = null;
  let snowPoints = null;
  let snowVel = null;
  let envDay = null;
  let envNight = null;
  let skyNightTex = null;
  let skyDayTex = null;
  const fogDay = new THREE.FogExp2(0xc8d2dc, 0.0085);
  const fogNight = new THREE.FogExp2(0x0b101d, 0.019);

  function getUrls() {
    const u = resolveAssetUrls?.() || {};
    return {
      glbUrl: u.glbUrl || '/square/vilnius_50m_pbr.glb',
      lightsUrl: u.lightsUrl || '/square/pbr/pbr_lights.json',
    };
  }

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

  function ensureEnvs() {
    if (!envDay) {
      skyDayTex = buildGradientSky([
        [0.0, '#9db1c7'], [0.30, '#c2cedb'], [0.47, '#dde4eb'],
        [0.52, '#b8c3ce'], [0.64, '#56616e'], [1.0, '#1e2631'],
      ], false);
      envDay = pmrem.fromEquirectangular(skyDayTex).texture;
    }
    if (!envNight) {
      skyNightTex = buildGradientSky([
        [0.0, '#040711'], [0.32, '#0a1226'], [0.47, '#19233b'],
        [0.51, '#261e22'], [0.62, '#0d1018'], [1.0, '#05070c'],
      ], true);
      envNight = pmrem.fromEquirectangular(skyNightTex).texture;
    }
  }

  function buildSnow() {
    if (snowPoints) return;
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
    sc.width = 32; sc.height = 32;
    const sctx = sc.getContext('2d');
    const sg = sctx.createRadialGradient(16, 16, 1, 16, 16, 15);
    sg.addColorStop(0, 'rgba(255,255,255,0.95)');
    sg.addColorStop(0.5, 'rgba(230,238,252,0.45)');
    sg.addColorStop(1, 'rgba(230,238,252,0)');
    sctx.fillStyle = sg; sctx.fillRect(0, 0, 32, 32);
    const snowTex = new THREE.CanvasTexture(sc);
    const mat = new THREE.PointsMaterial({
      color: 0xe6eefc,
      map: snowTex,
      size: 0.085,
      transparent: true,
      opacity: 0.65,
      depthWrite: false,
    });
    snowPoints = new THREE.Points(geo, mat);
    snowPoints.visible = false;
    snowVel = vel;
    scene.add(snowPoints);
  }

  async function ensureLoaded() {
    if (loaded) return true;
    if (loading) return loading;
    const { glbUrl, lightsUrl } = getUrls();
    loading = (async () => {
      try {
        const gltf = new GLTFLoader();
        const g = await gltf.loadAsync(glbUrl);
        pbrGroup.clear();
        pbrGroup.add(g.scene);
        const maxAniso = Math.min(8, renderer.capabilities.getMaxAnisotropy());
        g.scene.traverse((o) => {
          if (!o.isMesh || !o.material) return;
          const mats = Array.isArray(o.material) ? o.material : [o.material];
          for (const m of mats) {
            const nm = String(m.name || '');
            m.envMapIntensity = nm.includes('cobblestone') ? 1.55 : (nm.includes('sidewalk') ? 1.15 : 0.85);
            if (m.map) m.map.anisotropy = maxAniso;
            if (m.normalMap) m.normalMap.anisotropy = maxAniso;
          }
        });

        lightsGroup.clear();
        try {
          const resp = await fetch(lightsUrl);
          if (!resp.ok) {
            onWarn?.(`pbr_lights(${lightsUrl}): HTTP ${resp.status}`);
          } else {
            const data = await resp.json();
            for (const l of (data.lights || [])) {
              if (!Array.isArray(l.position_enu) || l.position_enu.length < 3) continue;
              const [px, py, pz] = l.position_enu;
              const isPole = l.category === 'streetlamp';
              const pt = new THREE.PointLight(
                isPole ? 0xffae52 : 0xffb866,
                isPole ? 28.0 : 12.0,
                isPole ? 26.0 : 14.0,
                1.65,
              );
              pt.position.set(px, py, pz);
              lightsGroup.add(pt);
            }
          }
        } catch (lightErr) {
          onWarn?.(`pbr_lights(${lightsUrl}): ${lightErr.message}`);
        }

        // Warm cozy shopfront sidewalk bounce lights along West & East cafes
        for (const z of [-19, -11, 2, 13, 21]) {
          const shopFill = new THREE.PointLight(0xffa94d, 9.5, 13.0, 1.8);
          shopFill.position.set(-6.4, 2.3, z);
          lightsGroup.add(shopFill);
        }
        for (const z of [-14, -2, 10]) {
          const eastFill = new THREE.PointLight(0xffb566, 7.5, 12.0, 1.8);
          eastFill.position.set(4.1, 2.4, z);
          lightsGroup.add(eastFill);
        }

        ensureEnvs();
        buildSnow();
        loaded = true;
        return true;
      } catch (err) {
        loading = null;
        throw err;
      }
    })();
    return loading;
  }

  async function setMode(nextMode) {
    const m = ['off', 'day', 'night'].includes(nextMode) ? nextMode : 'off';
    const seq = ++reqSeq;
    if (m !== 'off') {
      await ensureLoaded();
      if (seq !== reqSeq) return mode;
    }
    const prevMode = mode;
    mode = m;
    if (m === 'off') {
      pbrGroup.visible = false;
      lightsGroup.visible = false;
      if (snowPoints) snowPoints.visible = false;
      scene.environment = null;
      scene.fog = null;
      renderer.toneMapping = THREE.NoToneMapping;
      renderer.toneMappingExposure = 1.0;
      hemi.color.setHex(0xdbeafe);
      hemi.groundColor.setHex(0x1e293b);
      hemi.intensity = 0.95;
      sun.color.setHex(0xffffff);
      sun.intensity = 0.85;
      onSkyRestore?.();
      if (prevMode !== 'off') {
        const restoreSplats = savedSplatsVisible === null ? true : savedSplatsVisible;
        savedSplatsVisible = null;
        setSplatsVisible?.(restoreSplats);
      }
      return m;
    }

    ensureEnvs();
    if (prevMode === 'off') {
      savedSplatsVisible = getSplatsVisible ? Boolean(getSplatsVisible()) : true;
    }
    setSplatsVisible?.(false);
    pbrGroup.visible = true;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;

    const isNight = m === 'night';
    lightsGroup.visible = isNight;
    if (snowPoints) snowPoints.visible = isNight;
    scene.environment = isNight ? envNight : envDay;
    scene.background = isNight ? skyNightTex : skyDayTex;
    scene.fog = isNight ? fogNight : fogDay;
    renderer.toneMappingExposure = isNight ? 1.12 : 1.05;

    if (isNight) {
      hemi.color.setHex(0x3a5284);
      hemi.groundColor.setHex(0x12151f);
      hemi.intensity = 0.42;
      sun.color.setHex(0x6b8cff);
      sun.intensity = 0.28;
    } else {
      hemi.color.setHex(0xdde8f5);
      hemi.groundColor.setHex(0x3d4652);
      hemi.intensity = 1.25;
      sun.color.setHex(0xfff6ea);
      sun.intensity = 1.45;
    }

    pbrGroup.traverse((o) => {
      if (!o.isMesh || !o.material) return;
      const mats = Array.isArray(o.material) ? o.material : [o.material];
      for (const mat of mats) {
        const nm = String(mat.name || '');
        if (nm.startsWith('pbr_facade_')) {
          mat.emissiveIntensity = isNight ? 1.85 : 0.22;
        } else if (nm === 'pbr_lamp_bulb_warm') {
          mat.emissiveIntensity = isNight ? 6.5 : 0.6;
        } else if (nm.startsWith('pbr_prop_')) {
          mat.emissiveIntensity = isNight ? 0.48 : 0.06;
        }
        mat.needsUpdate = true;
      }
    });
    return m;
  }

  function update(dt) {
    if (!snowPoints || !snowPoints.visible || !snowVel) return;
    const attr = snowPoints.geometry.getAttribute('position');
    const arr = attr.array;
    for (let i = 0; i < arr.length; i += 3) {
      arr[i] += snowVel[i] * dt;
      arr[i + 1] += snowVel[i + 1] * dt;
      arr[i + 2] += snowVel[i + 2] * dt;
      if (arr[i + 1] < 0.15) arr[i + 1] = 14.0;
    }
    attr.needsUpdate = true;
  }

  return {
    getMode: () => mode,
    isLoaded: () => loaded,
    setMode,
    cycleMode: () => setMode(mode === 'off' ? 'day' : (mode === 'day' ? 'night' : 'off')),
    update,
  };
}
