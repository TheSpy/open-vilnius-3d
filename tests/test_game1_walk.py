"""Offline unit, JS syntax, and wiring tests for Game 1 MVP (viewer/game.html + viewer/game/corridor_math.js)."""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
GAME_HTML_PATH = ROOT / "viewer" / "game.html"
CORRIDOR_MATH_PATH = ROOT / "viewer" / "game" / "corridor_math.js"


def test_game1_vendor_safety_idle_rendering_and_ui_wiring() -> None:
    game_html = GAME_HTML_PATH.read_text(encoding="utf-8")
    index_html = (ROOT / "viewer" / "index.html").read_text(encoding="utf-8")
    spz_html = (ROOT / "viewer" / "spz.html").read_text(encoding="utf-8")

    # 1. Zero CDN runtime references and exact same-origin vendored importmap
    for cdn_host in ("unpkg.com", "cdn.jsdelivr.net", "jsdelivr", "unpkg"):
        assert cdn_host not in game_html, f"viewer/game.html must not reference {cdn_host}"

    manifest = json.loads((ROOT / "viewer" / "vendor" / "manifest.json").read_text(encoding="utf-8"))
    vendored_files = {entry["file"] for entry in manifest["assets"]}
    for ref in set(re.findall(r"vendor/([A-Za-z0-9@._/-]+)", game_html)) - {"manifest.json"}:
        assert any(f == ref or f.startswith(ref) for f in vendored_files), f"Unknown vendor ref {ref!r} in game.html"

    assert '"three": "./vendor/three-0.188.0/three.module.js"' in game_html
    assert '"three/addons/": "./vendor/three-0.188.0/addons/"' in game_html
    assert '"@sparkjsdev/spark": "./vendor/spark-2.5.0/spark.module.js"' in game_html

    # 2. SparkJS 2.5.0 safety & PR #14 on-demand render invariants
    assert "spark.update(" not in game_html
    assert "requestAnimationFrame(animate)" not in game_html
    assert "function animate(" not in game_html
    assert "requestAnimationFrame(renderFrame)" in game_html
    assert "spark.onDirty = requestRender" in game_html
    assert "if (document.hidden)" in game_html
    assert "window.addEventListener('blur'" in game_html
    assert "document.addEventListener('visibilitychange'" in game_html

    # 3. Verified Game 1 MVP mechanics & controls
    for needle in (
        "./game/corridor_math.js",
        "MAX_PREFETCH_CACHE_ITEMS = 2",
        "prefetched.fileBytes.slice(0)",
        "new AbortController()",
        "navigator.connection && navigator.connection.saveData",
        "captureTransitionSnapshot",
        "beginTransitionDissolve",
        "spark.display.mapping",
        "buildPedestrianAvatar",
        "createContactShadowTexture",
        "constrainToCorridor",
        "computeConstrainedCameraPos",
        "evaluateBoundaryHandoff",
        "@media (max-width: 900px), (max-height: 560px), (pointer: coarse)",
        "e.ctrlKey || e.metaKey || e.altKey",
        'id="minimap-canvas"',
        'id="thumbstick-zone"',
        'id="btn-toggle-cam"',
        'id="btn-prev-block"',
        'id="btn-next-block"',
        'id="badge-quality"',
        "window.__GAME_STATE__",
        "window.__GAME_CAMERA__",
        "window.__GAME_PREFETCH__",
        "prefers-reduced-motion",
        "Entering:",
        "KeyV",
        "BracketLeft",
        "BracketRight",
    ):
        assert needle in game_html, f"Missing expected Game 1 symbol/wiring {needle!r} in viewer/game.html"

    # 4. Entry links from main pilot map and .spz inspector
    assert 'href="game.html"' in index_html
    assert "game.html?scan=" in index_html
    assert 'href="game.html"' in spz_html
    assert "game.html?scan=" in spz_html


@pytest.mark.skipif(not shutil.which("node"), reason="node binary not available")
def test_game1_js_syntax_and_corridor_math_behavior() -> None:
    # 1. Syntax-check corridor_math.js and game.html inline module script
    chk_math = subprocess.run(["node", "--check", str(CORRIDOR_MATH_PATH)], capture_output=True, text=True)
    assert chk_math.returncode == 0, f"corridor_math.js syntax error: {chk_math.stderr}"

    game_html = GAME_HTML_PATH.read_text(encoding="utf-8")
    m_mod = re.search(r'<script type="module">(.*?)</script>', game_html, re.S)
    assert m_mod, "Missing module script in viewer/game.html"
    with tempfile.NamedTemporaryFile("w", suffix=".mjs", delete=False, encoding="utf-8") as tf:
        tf.write(m_mod.group(1))
        tmp_game_js = Path(tf.name)
    try:
        chk_game = subprocess.run(["node", "--check", str(tmp_game_js)], capture_output=True, text=True)
        assert chk_game.returncode == 0, f"game.html module JS syntax error: {chk_game.stderr}"
    finally:
        tmp_game_js.unlink(missing_ok=True)

    # 2. Execute real behavior assertions against viewer/game/corridor_math.js using committed catalog data
    catalog = json.loads((ROOT / "config" / "published_scans.json").read_text(encoding="utf-8"))
    by_id = {s["scan_id"]: s for s in catalog["scans"]}
    gedimino_path = by_id["vilnius_gedimino_pr_pixel_v13"]["path_wgs84"]
    vilniaus_path = by_id["vilnius_vilniaus_g_pixel_v13"]["path_wgs84"]

    math_url = CORRIDOR_MATH_PATH.resolve().as_uri()
    probe = f"""
import * as M from {json.dumps(math_url)};

const gediminoPath = {json.dumps(gedimino_path)};
const vilniausPath = {json.dumps(vilniaus_path)};

// 1. Responsive FOV matches mobile 412x915 & desktop 1280x800 targets
const deskV = M.computeResponsiveVerticalFov(1280, 800);
const deskH = M.computeHorizontalFov(deskV, 1280 / 800);
const mobV = M.computeResponsiveVerticalFov(412, 915);
const mobH = M.computeHorizontalFov(mobV, 412 / 915);
const tabV = M.computeResponsiveVerticalFov(768, 1024);
const tabH = M.computeHorizontalFov(tabV, 768 / 1024);

// 2. Real Vilnius corridor WGS84 lengths
const gedLen = M.computePathWgs84LengthMeters(gediminoPath);
const vilLen = M.computePathWgs84LengthMeters(vilniausPath);

// 3. Corridor path calibration + capsule-rail collision + boom camera pull-in
const scenePts = [
  [0, 1.55, 0],
  [0, 1.58, -5],
  [0, 1.52, -10],
];
const corridor = M.buildCorridorPath(scenePts, {{
  pathWgs84: vilniausPath,
  corridorHalfWidthM: 2.6,
}});

// Point inside rail stays unchanged; far lateral point clamps to exact half-width
const inside = M.constrainToCorridor(corridor, 0.05, -5.0);
const outside = M.constrainToCorridor(corridor, 3.0, -5.0);

// 3rd-person camera boom extending past wall stays inside limit AND keeps safe clearance from avatar
const u = corridor.unitsPerMeter;
const camLimit = corridor.corridorHalfWidthScene * 0.9;
const boomDist = 2.2 * u;
const shoulder = 0.24 * u;
const railCameraChecks = [];
for (const railSign of [-1, 0, 1]) {{
  const px = railSign * corridor.corridorHalfWidthScene;
  const pz = -5.0;
  for (const deg of [0, 10, -10, 90, -90]) {{
    const yaw = (deg * Math.PI) / 180;
    const lookX = Math.sin(yaw);
    const lookZ = -Math.cos(yaw);
    const rightX = Math.cos(yaw);
    const rightZ = Math.sin(yaw);
    const focusX = px + rightX * shoulder;
    const focusZ = pz + rightZ * shoulder;
    const desiredX = focusX - lookX * boomDist;
    const desiredZ = focusZ - lookZ * boomDist;
    const safe = M.computeConstrainedCameraPos(corridor, focusX, 1.24 * u, focusZ, desiredX, 1.44 * u, desiredZ, camLimit);
    const proj = M.projectXZToCorridor(corridor, safe.x, safe.z);
    const distToPlayer = Math.hypot(safe.x - px, safe.z - pz);
    const distToFocus = Math.hypot(safe.x - focusX, safe.z - focusZ);
    railCameraChecks.push({{
      railSign, deg,
      lateral: proj.lateralDistScene,
      distToPlayerM: distToPlayer * corridor.metersPerUnit,
      distToFocusM: distToFocus * corridor.metersPerUnit,
      pullFactor: safe.pullFactor,
    }});
  }}
}}

// 3b. Pure boundary handoff decision logic (thresholds, direction dot, cooldown, pending, neighbors)
const handoffChecks = {{
  fwdTrigger: M.evaluateBoundaryHandoff({{ walkT: 0.99, moveX: 0, moveZ: -1, tx: 0, tz: -1, nextScanId: 'blk_b', nowMs: 5000, cooldownUntilMs: 2000 }}),
  fwdWrongDir: M.evaluateBoundaryHandoff({{ walkT: 0.99, moveX: 0, moveZ: 1, tx: 0, tz: -1, nextScanId: 'blk_b', nowMs: 5000, cooldownUntilMs: 2000 }}),
  backTrigger: M.evaluateBoundaryHandoff({{ walkT: 0.01, moveX: 0, moveZ: 1, tx: 0, tz: -1, prevScanId: 'blk_a', nowMs: 5000, cooldownUntilMs: 2000 }}),
  backWrongDir: M.evaluateBoundaryHandoff({{ walkT: 0.01, moveX: 0, moveZ: -1, tx: 0, tz: -1, prevScanId: 'blk_a', nowMs: 5000, cooldownUntilMs: 2000 }}),
  cooldownBlocked: M.evaluateBoundaryHandoff({{ walkT: 0.99, moveX: 0, moveZ: -1, tx: 0, tz: -1, nextScanId: 'blk_b', nowMs: 1500, cooldownUntilMs: 2000 }}),
  pendingBlocked: M.evaluateBoundaryHandoff({{ walkT: 0.99, moveX: 0, moveZ: -1, tx: 0, tz: -1, nextScanId: 'blk_b', nowMs: 5000, cooldownUntilMs: 2000, transitionPending: true }}),
  noNeighbor: M.evaluateBoundaryHandoff({{ walkT: 0.99, moveX: 0, moveZ: -1, tx: 0, tz: -1, nextScanId: null, nowMs: 5000, cooldownUntilMs: 2000 }}),
  midCorridor: M.evaluateBoundaryHandoff({{ walkT: 0.5, moveX: 0, moveZ: -1, tx: 0, tz: -1, nextScanId: 'blk_b', prevScanId: 'blk_a', nowMs: 5000, cooldownUntilMs: 2000 }}),
}};

// 3c. Degenerate corridor & WGS84 inputs fail gracefully
const degShort = M.buildCorridorPath([[0, 0, 0]]);
const degZero = M.buildCorridorPath([[1, 2, 3], [1, 2, 3]]);
const degNoWgs = M.buildCorridorPath([[0, 1, 0], [0, 1, -10]], {{ pathWgs84: [['bad', null]] }});
const degGeo = M.interpolatePathWgs84([['bad', 999]], 0.5, [25.28, 54.68]);

// 4. Heading-up geographic bearing alignment (Vilniaus g. runs roughly south ~185 deg)
const geoMid = M.interpolatePathWgs84(vilniausPath, 0.5);
const bearStraight = M.computeCameraGeoBearingRad(corridor, vilniausPath, 0.5, 0, -1);
const bearRight90 = M.computeCameraGeoBearingRad(corridor, vilniausPath, 0.5, 1, 0);
const bearDeltaDeg = M.normalizeAngleRad(bearRight90 - bearStraight) * 180 / Math.PI;

// 5. Default scan picker selects corridor head when no ?scan= requested
const scansList = [
  {{ scan_id: 'vilnius_vilniaus_g_pixel_v13', prev_scan_id: 'vilnius_gedimino_pr_pixel_v13', next_scan_id: null }},
  {{ scan_id: 'vilnius_gedimino_pr_pixel_v13', prev_scan_id: null, next_scan_id: 'vilnius_vilniaus_g_pixel_v13' }},
];
const defaultHead = M.pickDefaultGameScanId(scansList, null);
const explicitPick = M.pickDefaultGameScanId(scansList, 'vilnius_vilniaus_g_pixel_v13');

// 6. Entry progress respects overlap_t_start/end and stays clear of re-trigger bands
const entryFwdDefault = M.computeEntryProgress({{}}, 1);
const entryBackDefault = M.computeEntryProgress({{}}, -1);
const entryOverlap = M.computeEntryProgress({{ overlap_t_start: 0.12, overlap_t_end: 0.88 }}, 1);

// 7. Authoritative empty walk_path vs legacy views fallback
const emptyWalk = M.extractRawWalkPoints({{ framing: {{ walk_path: [], views: [{{ name: '00_start', eye: [0,0,0] }}] }} }});
const legacyWalk = M.extractRawWalkPoints({{
  framing: {{
    views: [
      {{ name: '00_start', eye: [0, 0, 0] }},
      {{ name: '01_mid', eye: [1, 0, 0] }},
      {{ name: '03_end_overview', eye: [5, 10, 5] }},
    ],
  }},
}});

console.log(JSON.stringify({{
  deskV, deskH, mobV, mobH, tabV, tabH,
  gedLen, vilLen,
  metersPerUnit: corridor.metersPerUnit,
  halfWidthScene: corridor.corridorHalfWidthScene,
  inside, outside,
  railCameraChecks, camLimit,
  handoffChecks,
  degShort, degZero,
  degNoWgsMetersPerUnit: degNoWgs ? degNoWgs.metersPerUnit : null,
  degGeo,
  geoMid,
  bearStraightDeg: ((bearStraight * 180 / Math.PI) + 360) % 360,
  bearDeltaDeg,
  defaultHead, explicitPick,
  entryFwdDefault, entryBackDefault, entryOverlap,
  emptyWalkLen: emptyWalk.length,
  legacyWalkLen: legacyWalk.length,
  colmapPt: M.rawToSceneCoords([1, 2, 3], 'colmap'),
  zupPt: M.rawToSceneCoords([1, 2, 3], 'zup'),
}}));
"""
    res = subprocess.run(["node", "--input-type=module", "-e", probe], capture_output=True, text=True)
    assert res.returncode == 0, f"Node corridor_math probe failed: {res.stderr}"
    data = json.loads(res.stdout)

    assert data["deskV"] == pytest.approx(56.0, abs=1e-6)
    assert 75.0 <= data["deskH"] <= 85.0
    assert data["mobV"] == pytest.approx(88.0, abs=1e-6)
    assert 44.0 <= data["mobH"] <= 52.0
    assert 65.0 <= data["tabH"] <= 72.0

    assert 95.0 <= data["gedLen"] <= 125.0
    assert 105.0 <= data["vilLen"] <= 135.0
    assert data["metersPerUnit"] == pytest.approx(data["vilLen"] / 10.0, rel=1e-3)

    assert data["inside"]["clamped"] is False
    assert data["inside"]["x"] == pytest.approx(0.05, abs=1e-6)
    assert data["inside"]["t"] == pytest.approx(0.5, abs=1e-4)

    assert data["outside"]["clamped"] is True
    assert data["outside"]["x"] == pytest.approx(data["halfWidthScene"], abs=1e-5)
    assert data["outside"]["lateralDistM"] == pytest.approx(2.6, abs=1e-4)

    assert len(data["railCameraChecks"]) == 15
    for chk in data["railCameraChecks"]:
        assert chk["lateral"] <= data["camLimit"] + 1e-4, f"Camera exceeded corridor envelope: {chk}"
        # Never collapses inside the 0.30 m radius avatar even when pressed against either rail
        assert chk["distToPlayerM"] >= 1.0, f"Camera collapsed too close to player: {chk}"
        assert chk["distToFocusM"] >= 1.0, f"Camera collapsed too close to focus: {chk}"

    hc = data["handoffChecks"]
    assert hc["fwdTrigger"] == {"targetScanId": "blk_b", "direction": 1}
    assert hc["fwdWrongDir"] is None
    assert hc["backTrigger"] == {"targetScanId": "blk_a", "direction": -1}
    assert hc["backWrongDir"] is None
    assert hc["cooldownBlocked"] is None
    assert hc["pendingBlocked"] is None
    assert hc["noNeighbor"] is None
    assert hc["midCorridor"] is None

    assert data["degShort"] is None
    assert data["degZero"] is None
    assert data["degNoWgsMetersPerUnit"] is not None and data["degNoWgsMetersPerUnit"] > 0
    assert data["degGeo"]["lon"] == pytest.approx(25.28, abs=1e-6)
    assert data["degGeo"]["lat"] == pytest.approx(54.68, abs=1e-6)

    # Vilniaus g. runs approximately south (~170..205 deg)
    assert 165.0 <= data["bearStraightDeg"] <= 210.0
    assert data["bearDeltaDeg"] == pytest.approx(90.0, abs=1.0)

    assert data["defaultHead"] == "vilnius_gedimino_pr_pixel_v13"
    assert data["explicitPick"] == "vilnius_vilniaus_g_pixel_v13"
    assert 0.02 < data["entryFwdDefault"] < 0.2
    assert 0.85 < data["entryBackDefault"] < 0.98
    assert data["entryOverlap"] == pytest.approx(0.12, abs=1e-6)

    assert data["emptyWalkLen"] == 0
    assert data["legacyWalkLen"] == 2
    assert data["colmapPt"] == [1, -2, -3]
    assert data["zupPt"] == [1, 3, -2]
