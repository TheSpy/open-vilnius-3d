/**
 * Procedural world-metre PBR facade, roof, terrain, and Neris water materials.
 *
 * `buildings_lod2.glb` encodes exact world-metre UVs on vertical walls:
 *   - u = horizontal metres along wall tangent
 *   - v = vertical metres above building ground base (z_las07 - z_ground_las07_m)
 * Mapping repeating architectural CanvasTextures at (1 / tileW, 1 / tileH) produces
 * consistent ~3.2 m Vilnius floor heights and realistic ground-floor shopfronts across
 * all 995 buildings with zero external texture downloads.
 */

import * as THREE from "three";

const FACADE_SPECS = {
  wall_multi_apartment: {
    tileW: 12.0,
    tileH: 12.8, // 4 floors × 3.2 m
    cols: 4,
    rows: 4,
    style: "vilnius_plaster",
    baseHex: "#d9ccb8",
    trimHex: "#efe6d8",
    plinthHex: "#9b9287",
    winHex: "#2d3c4e",
    winLitHex: "#d6b984",
    roughness: 0.84,
    metalness: 0.04,
  },
  wall_administrative: {
    tileW: 12.0,
    tileH: 14.0, // 4 office floors × 3.5 m
    cols: 5,
    rows: 4,
    style: "glass_curtain",
    baseHex: "#7b8c9d",
    trimHex: "#c6d3df",
    plinthHex: "#55616d",
    winHex: "#314d68",
    winLitHex: "#89adc7",
    roughness: 0.24,
    metalness: 0.42,
  },
  wall_science: {
    tileW: 12.0,
    tileH: 14.0,
    cols: 4,
    rows: 4,
    style: "glass_curtain",
    baseHex: "#6f8682",
    trimHex: "#bfd1cd",
    plinthHex: "#4d5d5a",
    winHex: "#2a494b",
    winLitHex: "#7fb1ae",
    roughness: 0.30,
    metalness: 0.35,
  },
  wall_culture: {
    tileW: 14.0,
    tileH: 14.4,
    cols: 4,
    rows: 3,
    style: "neoclassical",
    baseHex: "#e6dcc8",
    trimHex: "#f5efe2",
    plinthHex: "#b3a998",
    winHex: "#2a3544",
    winLitHex: "#dfc48c",
    roughness: 0.78,
    metalness: 0.05,
  },
  wall_religious: {
    tileW: 16.0,
    tileH: 18.0,
    cols: 3,
    rows: 2,
    style: "cathedral_classical",
    baseHex: "#f2ede4",
    trimHex: "#fbf8f2",
    plinthHex: "#d5cec2",
    winHex: "#495360",
    winLitHex: "#c9baa0",
    roughness: 0.76,
    metalness: 0.02,
  },
  wall_trade: {
    tileW: 12.0,
    tileH: 12.8,
    cols: 4,
    rows: 4,
    style: "old_town_shop",
    baseHex: "#d8b89a",
    trimHex: "#eee1d0",
    plinthHex: "#6e6258",
    winHex: "#283444",
    winLitHex: "#f0c988",
    roughness: 0.80,
    metalness: 0.06,
  },
  wall_hotels: {
    tileW: 12.0,
    tileH: 12.8,
    cols: 4,
    rows: 4,
    style: "old_town_shop",
    baseHex: "#cfbda7",
    trimHex: "#ebe2d4",
    plinthHex: "#746b63",
    winHex: "#2c3849",
    winLitHex: "#ebd09c",
    roughness: 0.76,
    metalness: 0.08,
  },
  wall_other: {
    tileW: 12.0,
    tileH: 12.8,
    cols: 4,
    rows: 4,
    style: "vilnius_plaster",
    baseHex: "#cbc5ba",
    trimHex: "#e3dfd7",
    plinthHex: "#8d8880",
    winHex: "#313c4a",
    winLitHex: "#c9b894",
    roughness: 0.88,
    metalness: 0.03,
  },
};

function seededRand(seed) {
  let s = seed >>> 0;
  return () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

function makeFacadeTextures(spec, seed) {
  const size = 512;
  const albedoCanvas = document.createElement("canvas");
  albedoCanvas.width = size;
  albedoCanvas.height = size;
  const ctx = albedoCanvas.getContext("2d");

  const roughCanvas = document.createElement("canvas");
  roughCanvas.width = size;
  roughCanvas.height = size;
  const rctx = roughCanvas.getContext("2d");

  const rand = seededRand(seed);

  // Base wall fill
  ctx.fillStyle = spec.baseHex;
  ctx.fillRect(0, 0, size, size);

  const baseRoughGray = Math.round(spec.roughness * 255);
  rctx.fillStyle = `rgb(${baseRoughGray},${baseRoughGray},${baseRoughGray})`;
  rctx.fillRect(0, 0, size, size);

  // Subtle architectural plaster / stone grain
  for (let i = 0; i < 1600; i++) {
    const gx = rand() * size;
    const gy = rand() * size;
    const gw = 2 + rand() * 8;
    const gh = 1 + rand() * 4;
    const v = rand() > 0.5 ? 255 : 0;
    ctx.fillStyle = `rgba(${v},${v},${v},0.025)`;
    ctx.fillRect(gx, gy, gw, gh);
  }

  const rowH = size / spec.rows;
  const colW = size / spec.cols;

  // Note: Canvas y=0 is TOP (high v), Canvas y=size is BOTTOM (v=0 ground level!)
  for (let r = 0; r < spec.rows; r++) {
    const yTop = r * rowH;
    const isGroundFloor = r === spec.rows - 1;

    // Horizontal floor cornice / stringcourse
    ctx.fillStyle = spec.trimHex;
    ctx.fillRect(0, yTop, size, spec.style === "glass_curtain" ? 7 : 6);
    ctx.fillStyle = "rgba(35,32,28,0.16)";
    ctx.fillRect(0, yTop + 6, size, 3);

    if (isGroundFloor && spec.style !== "glass_curtain") {
      // Stone plinth & slightly darker base zone
      ctx.fillStyle = spec.plinthHex;
      ctx.fillRect(0, size - 22, size, 22);
      ctx.fillStyle = "rgba(255,255,255,0.14)";
      ctx.fillRect(0, size - 24, size, 2);
    }

    for (let c = 0; c < spec.cols; c++) {
      const xLeft = c * colW;

      if (spec.style === "glass_curtain") {
        // Curtain-wall glass bay with aluminum mullions
        const padX = 5;
        const padTop = 10;
        const padBot = 14;
        const wx = xLeft + padX;
        const wy = yTop + padTop;
        const ww = colW - padX * 2;
        const wh = rowH - padTop - padBot;

        const grad = ctx.createLinearGradient(wx, wy, wx, wy + wh);
        const lit = rand() < 0.28;
        grad.addColorStop(0, lit ? spec.winLitHex : "#527697");
        grad.addColorStop(0.55, spec.winHex);
        grad.addColorStop(1, "#1f3244");
        ctx.fillStyle = grad;
        ctx.fillRect(wx, wy, ww, wh);

        // Glazing specular highlight strip
        ctx.fillStyle = "rgba(230,244,255,0.18)";
        ctx.fillRect(wx + 4, wy + 4, ww * 0.28, wh - 8);

        // Center mullion
        ctx.fillStyle = spec.trimHex;
        ctx.fillRect(wx + ww * 0.5 - 1.5, wy, 3, wh);

        // Very glossy glass in roughness map
        rctx.fillStyle = "rgb(36,36,36)";
        rctx.fillRect(wx, wy, ww, wh);
      } else if (spec.style === "cathedral_classical") {
        // Vilnius neoclassical limestone facade: tall slender arched windows & crisp white pilasters
        const ww = colW * 0.28;
        const wh = rowH * 0.46;
        const wx = xLeft + (colW - ww) * 0.5;
        const wy = yTop + (rowH - wh) * 0.52;
        const rArch = ww * 0.5;

        // Fluted stone pilaster framing each bay
        ctx.fillStyle = spec.trimHex;
        ctx.fillRect(xLeft + 4, yTop + 6, 12, rowH - 8);
        ctx.fillStyle = "rgba(40,35,28,0.10)";
        ctx.fillRect(xLeft + 16, yTop + 6, 3, rowH - 8);

        // Arched recess
        ctx.fillStyle = "rgba(55,50,42,0.22)";
        ctx.beginPath();
        ctx.arc(wx + rArch, wy + rArch, rArch + 4, Math.PI, 0);
        ctx.lineTo(wx + ww + 4, wy + wh + 4);
        ctx.lineTo(wx - 4, wy + wh + 4);
        ctx.closePath();
        ctx.fill();

        ctx.fillStyle = spec.winHex;
        ctx.beginPath();
        ctx.arc(wx + rArch, wy + rArch, rArch, Math.PI, 0);
        ctx.lineTo(wx + ww, wy + wh);
        ctx.lineTo(wx, wy + wh);
        ctx.closePath();
        ctx.fill();

        rctx.fillStyle = "rgb(60,60,60)";
        rctx.fillRect(wx, wy, ww, wh);
      } else {
        // Heritage Vilnius recessed window / ground-floor shopfront
        const winRatioW = isGroundFloor && spec.style === "old_town_shop" ? 0.66 : 0.46;
        const winRatioH = isGroundFloor && spec.style === "old_town_shop" ? 0.66 : 0.56;
        const ww = colW * winRatioW;
        const wh = rowH * winRatioH;
        const wx = xLeft + (colW - ww) * 0.5;
        const wy = yTop + (rowH - wh) * (isGroundFloor ? 0.42 : 0.52);

        // Outer limestone frame / surround
        ctx.fillStyle = spec.trimHex;
        ctx.fillRect(wx - 5, wy - 6, ww + 10, wh + 11);

        // Deep reveal shadow
        ctx.fillStyle = "rgba(25,22,20,0.42)";
        ctx.fillRect(wx - 2, wy - 2, ww + 4, wh + 3);

        // Window pane gradient
        const lit = rand() < (isGroundFloor && spec.style === "old_town_shop" ? 0.55 : 0.22);
        const grad = ctx.createLinearGradient(wx, wy, wx, wy + wh);
        if (lit) {
          grad.addColorStop(0, spec.winLitHex);
          grad.addColorStop(1, "#6c5942");
        } else {
          grad.addColorStop(0, "#4c6279");
          grad.addColorStop(0.5, spec.winHex);
          grad.addColorStop(1, "#1b2430");
        }
        ctx.fillStyle = grad;
        ctx.fillRect(wx, wy, ww, wh);

        // Mullions & muntins
        ctx.fillStyle = "#e7e1d6";
        ctx.fillRect(wx + ww * 0.5 - 1.5, wy, 3, wh);
        ctx.fillRect(wx, wy + wh * 0.36, ww, 2.5);

        // Window sill
        ctx.fillStyle = spec.trimHex;
        ctx.fillRect(wx - 7, wy + wh + 2, ww + 14, 5);
        ctx.fillStyle = "rgba(20,18,16,0.22)";
        ctx.fillRect(wx - 7, wy + wh + 7, ww + 14, 3);

        // Neoclassical pilasters between bays
        if (spec.style === "neoclassical") {
          ctx.fillStyle = "rgba(255,252,245,0.24)";
          ctx.fillRect(xLeft + 2, yTop + 6, 8, rowH - 8);
          ctx.fillStyle = "rgba(40,35,28,0.12)";
          ctx.fillRect(xLeft + 10, yTop + 6, 2, rowH - 8);
        }

        // Low roughness on window glass
        rctx.fillStyle = "rgb(45,45,45)";
        rctx.fillRect(wx, wy, ww, wh);
      }
    }
  }

  const map = new THREE.CanvasTexture(albedoCanvas);
  map.colorSpace = THREE.SRGBColorSpace;
  map.wrapS = THREE.RepeatWrapping;
  map.wrapT = THREE.RepeatWrapping;
  map.repeat.set(1 / spec.tileW, 1 / spec.tileH);
  map.anisotropy = 8;

  const roughnessMap = new THREE.CanvasTexture(roughCanvas);
  roughnessMap.wrapS = THREE.RepeatWrapping;
  roughnessMap.wrapT = THREE.RepeatWrapping;
  roughnessMap.repeat.set(1 / spec.tileW, 1 / spec.tileH);
  roughnessMap.anisotropy = 4;

  return { map, roughnessMap };
}

function makeRoofTexture(kind) {
  const size = 256;
  const canvas = document.createElement("canvas");
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext("2d");
  const rand = seededRand(kind === "slanted" ? 701 : 907);

  if (kind === "slanted") {
    // Classic Vilnius Old Town terracotta clay tiles
    ctx.fillStyle = "#9d503c";
    ctx.fillRect(0, 0, size, size);
    const rows = 16;
    const cols = 12;
    const rh = size / rows;
    const cw = size / cols;
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const shade = Math.round((rand() - 0.5) * 26);
        const rr = Math.max(95, Math.min(195, 162 + shade));
        const gg = Math.max(55, Math.min(120, 82 + Math.round(shade * 0.6)));
        const bb = Math.max(42, Math.min(95, 62 + Math.round(shade * 0.5)));
        ctx.fillStyle = `rgb(${rr},${gg},${bb})`;
        ctx.fillRect(c * cw, r * rh, cw - 1, rh - 1.5);
      }
      ctx.fillStyle = "rgba(45,18,12,0.28)";
      ctx.fillRect(0, (r + 1) * rh - 2, size, 2);
    }
  } else {
    // Flat gravel/membrane roof
    ctx.fillStyle = "#777c84";
    ctx.fillRect(0, 0, size, size);
    for (let i = 0; i < 2200; i++) {
      const v = 95 + Math.round(rand() * 48);
      ctx.fillStyle = `rgba(${v},${v + 2},${v + 5},0.35)`;
      ctx.fillRect(rand() * size, rand() * size, 2.5, 2.5);
    }
    ctx.strokeStyle = "rgba(45,48,54,0.28)";
    ctx.lineWidth = 2;
    for (let k = 0; k < 4; k++) {
      const p = (k + 0.5) * (size / 4);
      ctx.beginPath();
      ctx.moveTo(0, p);
      ctx.lineTo(size, p);
      ctx.stroke();
    }
  }

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(1 / 6.0, 1 / 6.0);
  tex.anisotropy = 8;
  return tex;
}

export function createBuildingMaterialLibrary() {
  const lib = new Map();
  let seed = 101;
  for (const [name, spec] of Object.entries(FACADE_SPECS)) {
    const { map, roughnessMap } = makeFacadeTextures(spec, seed);
    seed += 37;
    lib.set(
      name,
      new THREE.MeshStandardMaterial({
        name,
        map,
        roughnessMap,
        roughness: 1.0,
        metalness: spec.metalness,
      }),
    );
  }

  lib.set(
    "roof_slanted",
    new THREE.MeshStandardMaterial({
      name: "roof_slanted",
      map: makeRoofTexture("slanted"),
      roughness: 0.86,
      metalness: 0.04,
    }),
  );
  lib.set(
    "roof_flat",
    new THREE.MeshStandardMaterial({
      name: "roof_flat",
      map: makeRoofTexture("flat"),
      roughness: 0.92,
      metalness: 0.05,
    }),
  );

  return lib;
}

export function applyBuildingFacadeMaterials(buildingsRoot, materialLib) {
  let replaced = 0;
  buildingsRoot.traverse((obj) => {
    if (!obj.isMesh) return;
    obj.castShadow = true;
    obj.receiveShadow = true;
    const matName = obj.material?.name || obj.name || "";
    const replacement = materialLib.get(matName);
    if (replacement) {
      if (obj.material && obj.material.dispose) obj.material.dispose();
      obj.material = replacement;
      replaced++;
    }
  });
  return replaced;
}

/**
 * Bake elevation + slope vertex colors onto `terrain.glb` and add subtle paved-ground grain
 * so Gediminas Hill reads as lush green slopes, flat center reads as crisp Baltic stone/asphalt,
 * and riverbanks transition naturally down to the Neris water line.
 */
export function enhanceTerrainMeshes(terrainRoot, { waterApproxY = -13.0 } = {}) {
  const grainSize = 256;
  const gCanvas = document.createElement("canvas");
  gCanvas.width = grainSize;
  gCanvas.height = grainSize;
  const gctx = gCanvas.getContext("2d");
  const rand = seededRand(404);
  gctx.fillStyle = "#e6e6e6";
  gctx.fillRect(0, 0, grainSize, grainSize);
  for (let i = 0; i < 3600; i++) {
    const shade = 200 + Math.round(rand() * 48);
    gctx.fillStyle = `rgb(${shade},${shade},${shade})`;
    gctx.fillRect(rand() * grainSize, rand() * grainSize, 2.2, 2.2);
  }
  const grainTex = new THREE.CanvasTexture(gCanvas);
  grainTex.colorSpace = THREE.SRGBColorSpace;
  grainTex.wrapS = THREE.RepeatWrapping;
  grainTex.wrapT = THREE.RepeatWrapping;
  grainTex.anisotropy = 8;

  const terrainMat = new THREE.MeshStandardMaterial({
    name: "vilnius_terrain_enhanced",
    vertexColors: true,
    map: grainTex,
    roughness: 0.94,
    metalness: 0.02,
  });

  const cUrban = new THREE.Color("#9e9c96");
  const cPark = new THREE.Color("#6a8658");
  const cHill = new THREE.Color("#577548");
  const cBank = new THREE.Color("#7b7b6c");
  const cTmp = new THREE.Color();

  terrainRoot.traverse((obj) => {
    if (!obj.isMesh || !obj.geometry) return;
    const geom = obj.geometry;
    const pos = geom.attributes.position;
    if (!geom.attributes.normal) geom.computeVertexNormals();
    const norm = geom.attributes.normal;

    const colors = new Float32Array(pos.count * 3);
    const uvs = new Float32Array(pos.count * 2);

    for (let i = 0; i < pos.count; i++) {
      const x = pos.getX(i);
      const y = pos.getY(i);
      const z = pos.getZ(i);
      const ny = norm ? Math.max(0, Math.min(1, norm.getY(i))) : 1;

      uvs[i * 2] = x / 18.0;
      uvs[i * 2 + 1] = z / 18.0;

      const slope = 1 - ny; // 0 = flat, >0.08 = hill/embankment
      cTmp.copy(cUrban);

      // Gentle green tint on slopes (Gediminas Hill, Kalnų parkas, river embankments)
      const hillFactor = Math.max(0, Math.min(1, (y - 6.0) / 14.0)) * 0.85 + Math.max(0, Math.min(1, (slope - 0.03) * 8.0)) * 0.9;
      if (hillFactor > 0.01) {
        cTmp.lerp(y > 14 ? cHill : cPark, Math.min(0.92, hillFactor));
      }

      // Riverbank & low embankment near Neris
      if (y < waterApproxY + 2.8) {
        const bankT = Math.max(0, Math.min(1, (waterApproxY + 2.8 - y) / 3.5));
        cTmp.lerp(cBank, bankT * 0.72);
      }

      colors[i * 3] = cTmp.r;
      colors[i * 3 + 1] = cTmp.g;
      colors[i * 3 + 2] = cTmp.b;
    }

    geom.setAttribute("color", new THREE.BufferAttribute(colors, 3));
    geom.setAttribute("uv", new THREE.BufferAttribute(uvs, 2));
    obj.material = terrainMat;
    obj.receiveShadow = true;
    obj.castShadow = false;
  });

  return terrainMat;
}

/**
 * Enhance `water_bridge.glb` nodes: shimmering Neris water, asphalt + walkway deck,
 * and Vilnius heritage dark-emerald Žaliasis tiltas steel structure.
 */
export function enhanceWaterBridgeMeshes(wbRoot) {
  // Animated subtle water ripple texture
  const wSize = 256;
  const wCanvas = document.createElement("canvas");
  wCanvas.width = wSize;
  wCanvas.height = wSize;
  const wctx = wCanvas.getContext("2d");
  const rand = seededRand(888);
  wctx.fillStyle = "#265973";
  wctx.fillRect(0, 0, wSize, wSize);
  for (let i = 0; i < 420; i++) {
    const x = rand() * wSize;
    const y = rand() * wSize;
    const len = 10 + rand() * 34;
    wctx.fillStyle = rand() > 0.45 ? "rgba(130,192,222,0.14)" : "rgba(14,44,62,0.16)";
    wctx.fillRect(x, y, len, 1.8);
  }
  const waterTex = new THREE.CanvasTexture(wCanvas);
  waterTex.colorSpace = THREE.SRGBColorSpace;
  waterTex.wrapS = THREE.RepeatWrapping;
  waterTex.wrapT = THREE.RepeatWrapping;
  waterTex.repeat.set(16, 16);

  const waterMat = new THREE.MeshStandardMaterial({
    name: "neris_water_enhanced",
    map: waterTex,
    color: new THREE.Color("#2a6885"),
    roughness: 0.22,
    metalness: 0.28,
  });

  // Asphalt deck with subtle center lane stripe
  const dCanvas = document.createElement("canvas");
  dCanvas.width = 256;
  dCanvas.height = 256;
  const dctx = dCanvas.getContext("2d");
  dctx.fillStyle = "#484c52";
  dctx.fillRect(0, 0, 256, 256);
  // Concrete pedestrian sidewalks along edges (u ~ 0..0.14 and 0.86..1.0)
  dctx.fillStyle = "#95989c";
  dctx.fillRect(0, 0, 34, 256);
  dctx.fillRect(222, 0, 34, 256);
  dctx.fillStyle = "#cfd2d6";
  dctx.fillRect(34, 0, 3, 256);
  dctx.fillRect(219, 0, 3, 256);
  // Subtle road lane dashes
  dctx.fillStyle = "rgba(236,240,245,0.65)";
  for (let y = 10; y < 256; y += 36) {
    dctx.fillRect(88, y, 3, 18);
    dctx.fillRect(165, y, 3, 18);
  }
  const deckTex = new THREE.CanvasTexture(dCanvas);
  deckTex.colorSpace = THREE.SRGBColorSpace;
  deckTex.wrapS = THREE.ClampToEdgeWrapping;
  deckTex.wrapT = THREE.RepeatWrapping;
  // water_bridge.glb encodes u in [0, 24] metres across width and v in metres along span
  deckTex.repeat.set(1 / 24.0, 1 / 12.0);
  deckTex.anisotropy = 8;

  const deckMat = new THREE.MeshStandardMaterial({
    name: "zaliasis_deck_enhanced",
    map: deckTex,
    roughness: 0.88,
    metalness: 0.04,
  });

  const bridgeStructMat = new THREE.MeshStandardMaterial({
    name: "zaliasis_structure_enhanced",
    color: new THREE.Color("#1f5a44"),
    roughness: 0.52,
    metalness: 0.36,
  });

  const refs = { waterMesh: null, deckMesh: null, structureMesh: null, waterTex };

  wbRoot.traverse((obj) => {
    if (!obj.isMesh) return;
    const n = (obj.name || "").toLowerCase();
    if (n.includes("water")) {
      // Assign world-space UVs for smooth water ripple scrolling
      const pos = obj.geometry.attributes.position;
      const uvs = new Float32Array(pos.count * 2);
      for (let i = 0; i < pos.count; i++) {
        uvs[i * 2] = pos.getX(i) / 48.0;
        uvs[i * 2 + 1] = pos.getZ(i) / 48.0;
      }
      obj.geometry.setAttribute("uv", new THREE.BufferAttribute(uvs, 2));
      obj.material = waterMat;
      obj.receiveShadow = true;
      refs.waterMesh = obj;
    } else if (n.includes("deck")) {
      obj.material = deckMat;
      obj.receiveShadow = true;
      obj.castShadow = true;
      refs.deckMesh = obj;
    } else if (n.includes("structure")) {
      obj.material = bridgeStructMat;
      obj.receiveShadow = true;
      obj.castShadow = true;
      refs.structureMesh = obj;
    }
  });

  return refs;
}
