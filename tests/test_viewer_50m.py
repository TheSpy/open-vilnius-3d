"""Offline tests for the 50m Walk-In Quality Lab Viewer and trimmed vendor pack."""
from __future__ import annotations

import json
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lab import vendor_check

VIEWER_DIR = ROOT / "viewer"
VENDOR_DIR = VIEWER_DIR / "vendor"
INDEX_HTML = VIEWER_DIR / "index.html"


def _extract_module_js() -> str:
    html = INDEX_HTML.read_text(encoding="utf-8")
    m = re.search(r'<script\s+type="module">([\s\S]*?)</script>', html)
    assert m is not None, "viewer/index.html must contain an inline ES module script"
    return m.group(1)


def _extract_importmap() -> dict[str, str]:
    html = INDEX_HTML.read_text(encoding="utf-8")
    m = re.search(r'<script\s+type="importmap">([\s\S]*?)</script>', html)
    assert m is not None, "viewer/index.html must contain an importmap"
    data = json.loads(m.group(1))
    assert "imports" in data and isinstance(data["imports"], dict)
    return data["imports"]


def test_trimmed_vendor_integrity_passes() -> None:
    problems = vendor_check.check_vendor_integrity(VENDOR_DIR)
    assert problems == []
    assert vendor_check.main(["--check"]) == 0
    assert vendor_check.main([]) == 0


def test_vendor_manifest_keeps_only_three_and_spark() -> None:
    manifest = vendor_check.load_manifest(VENDOR_DIR)
    packages = {entry["package"] for entry in manifest["assets"]}
    assert packages == {"three", "@sparkjsdev/spark"}
    assert len(manifest["assets"]) == 10
    for forbidden in ("maplibre-gl", "deck.gl", "@loaders.gl/i3s"):
        assert forbidden not in packages


def test_legacy_viewer_files_and_unused_vendors_removed() -> None:
    removed = [
        VIEWER_DIR / "city.html",
        VIEWER_DIR / "city",
        VIEWER_DIR / "game.html",
        VIEWER_DIR / "game",
        VIEWER_DIR / "spz.html",
        VIEWER_DIR / "data",
        VENDOR_DIR / "maplibre-gl-4.7.1",
        VENDOR_DIR / "deck-gl-9.1.14",
        VENDOR_DIR / "loaders-gl-i3s-4.3.4",
    ]
    for path in removed:
        assert not path.exists(), f"legacy viewer artifact should be removed: {path.relative_to(ROOT)}"


def test_vendor_check_detects_tampering_and_stray_files(tmp_path: Path) -> None:
    vcopy = tmp_path / "vendor"
    shutil.copytree(VENDOR_DIR, vcopy)
    assert vendor_check.check_vendor_integrity(vcopy) == []

    # Stray file fails check
    stray = vcopy / "stray.js"
    stray.write_text("console.log('nope');\n", encoding="utf-8")
    probs = vendor_check.check_vendor_integrity(vcopy)
    assert any("untracked file" in p for p in probs)
    stray.unlink()

    # Tampered asset fails SHA-256 / size check
    target = vcopy / "spark-2.5.0" / "LICENSE"
    target.write_bytes(target.read_bytes() + b"\n# tampered\n")
    probs = vendor_check.check_vendor_integrity(vcopy)
    assert any("SHA-256 mismatch" in p for p in probs)
    assert any("size mismatch" in p for p in probs)


def test_viewer_html_lean_and_zero_external_cdns() -> None:
    html = INDEX_HTML.read_text(encoding="utf-8")
    lines = html.splitlines()
    assert 300 <= len(lines) <= 650, f"expected lean ~400-620 LOC viewer, got {len(lines)} lines"

    # Zero external URLs or CDN references anywhere in viewer/index.html
    assert not re.search(r"https?://", html, re.IGNORECASE), "viewer/index.html must not contain external URLs"
    for cdn in ("unpkg.com", "jsdelivr.net", "cdnjs.cloudflare.com", "esm.sh", "googleapis.com"):
        assert cdn not in html.lower()

    # Importmap resolves strictly to local vendored files that exist on disk
    imports = _extract_importmap()
    assert set(imports.keys()) == {"three", "three/addons/", "@sparkjsdev/spark"}
    for key, target in imports.items():
        assert target.startswith("./vendor/"), f"importmap {key} must be local ./vendor/ path, got {target}"
        resolved = (VIEWER_DIR / target).resolve()
        assert VENDOR_DIR.resolve() in resolved.parents or resolved == VENDOR_DIR.resolve()
        assert resolved.exists(), f"importmap target missing on disk: {target}"


def test_viewer_inline_js_passes_node_check() -> None:
    js = _extract_module_js()
    with tempfile.NamedTemporaryFile("w", suffix=".mjs", delete=False, encoding="utf-8") as tmp:
        tmp.write(js)
        tmp_path = Path(tmp.name)
    try:
        res = subprocess.run(["node", "--check", str(tmp_path)], capture_output=True, text=True, check=False)
        assert res.returncode == 0, f"node --check failed:\n{res.stderr}"
    finally:
        tmp_path.unlink(missing_ok=True)


def test_viewer_api_spark_and_hud_contracts() -> None:
    html = INDEX_HTML.read_text(encoding="utf-8")
    js = _extract_module_js()

    # Exact HTTP API + SparkJS rendering rules
    assert "'/api/square'" in js or '"/api/square"' in js
    assert "'/api/experiments'" in js or '"/api/experiments"' in js
    assert "antialias: false" in js
    assert "SparkRenderer" in js and "SplatMesh" in js and "GLTFLoader" in js and "OrbitControls" in js
    assert "enu_yup_rhs" in js and "colmap_ydown" in js and "splat_transform_4x4" in js

    # Multi-modal layers, occluder depthWrite/colorWrite, ortho plane at Y=-0.02m, cameras
    assert "colorWrite: false, depthWrite: true" in js
    assert "-0.02" in js
    assert "ground_glb" in js and "buildings_lod2_glb" in js and "lidar_ply" in js and "ortho_png" in js and "cameras_json" in js

    # 6 required camera presets + Walk-In 1.6m + Orbit Tab + A/B switcher + debug hook
    assert "EYE_HEIGHT_M = 1.6" in js
    for preset in ("Street Entry", "Pinavija Facade", "#23 Archway", "Cobblestone", "Skyline Check", "Top-Down 50m"):
        assert preset in js, f"missing camera preset {preset!r}"
    assert "window.__LAB_DEBUG__" in js
    assert "zero-exp-notice" in html
    assert "touch-pad" in html
    assert "btn-sky" in html and "buildOvercastSkyTexture" in js
    assert "[G] Splats" in html and "Alt+A" in html
    for metric_lbl in ("FPS (p50 / p1)", "Active Splats", "Held-out PSNR", "Held-out SSIM", "Held-out LPIPS", "LiDAR Ground", "LiDAR Bldg", "LoD2 Facade", "Extent / Sky"):
        assert metric_lbl in js


def test_viewer_ply_parser_binary_and_ascii_via_node() -> None:
    """Extract parsePlyPoints from viewer/index.html and verify real binary + ASCII PLY decoding in Node."""
    js = _extract_module_js()
    m = re.search(r"function parsePlyPoints\(buffer\)\s*\{[\s\S]*?\n    \}", js)
    assert m is not None, "could not extract parsePlyPoints from viewer/index.html"
    fn_src = m.group(0)

    # Build a 2-vertex binary_little_endian PLY (x,y,z float32 + red,green,blue uchar + classification uchar)
    bin_header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        "element vertex 2\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "property uchar classification\n"
        "end_header\n"
    ).encode("ascii")
    bin_body = struct.pack("<fffBBBB", 1.5, 0.25, -3.0, 255, 128, 0, 2) + struct.pack(
        "<fffBBBB", -2.0, 10.5, 4.25, 0, 255, 64, 6
    )
    bin_ply = bin_header + bin_body

    ascii_ply = (
        "ply\nformat ascii 1.0\nelement vertex 2\n"
        "property float x\nproperty float y\nproperty float z\nproperty uchar classification\nend_header\n"
        "0.5 0.0 -1.5 2\n"
        "2.0 8.0 3.0 6\n"
    ).encode("ascii")

    harness = f"""
const THREE = {{
  BufferAttribute: class {{ constructor(array, itemSize) {{ this.array = array; this.itemSize = itemSize; }} }},
  BufferGeometry: class {{ constructor() {{ this.attrs = {{}}; }} setAttribute(k, v) {{ this.attrs[k] = v; return this; }} }},
}};
{fn_src}
const binBuf = Uint8Array.from({list(bin_ply)}).buffer;
const r1 = parsePlyPoints(binBuf);
if (r1.count !== 2) throw new Error("bin count " + r1.count);
const p1 = Array.from(r1.geo.attrs.position.array);
if (Math.abs(p1[0] - 1.5) > 1e-5 || Math.abs(p1[4] - 10.5) > 1e-5) throw new Error("bin pos " + p1);
if (r1.geo.attrs.color.array[0] < 0.99 || r1.geo.attrs.color.array[4] < 0.99) throw new Error("bin rgb");

const ascBuf = Uint8Array.from({list(ascii_ply)}).buffer;
const r2 = parsePlyPoints(ascBuf);
if (r2.count !== 2) throw new Error("asc count " + r2.count);
const p2 = Array.from(r2.geo.attrs.position.array);
if (Math.abs(p2[0] - 0.5) > 1e-5 || Math.abs(p2[4] - 8.0) > 1e-5) throw new Error("asc pos " + p2);
if (r2.geo.attrs.color.array[5] < 0.8) throw new Error("asc class 6 color");
console.log("PLY_OK");
"""
    res = subprocess.run(["node", "-e", harness], capture_output=True, text=True, check=False)
    assert res.returncode == 0 and "PLY_OK" in res.stdout, f"Node PLY test failed:\n{res.stdout}\n{res.stderr}"


def test_viewer_cameras_frustums_and_metrics_via_node() -> None:
    """Verify buildCameraFrustums (exact build_square.py cameras.json schema) and extractMetrics in Node."""
    js = _extract_module_js()
    cam_m = re.search(r"function buildCameraFrustums\(data\)\s*\{[\s\S]*?\n    \}", js)
    met_m = re.search(r"function extractMetrics\(exp\)\s*\{[\s\S]*?\n    \}", js)
    dlt_m = re.search(r"const dlt = \([\s\S]*?\n    \};", js)
    fmt_m = re.search(r"const fmtGeom = \([\s\S]*?\n    \};", js)
    assert cam_m is not None and met_m is not None and dlt_m is not None and fmt_m is not None

    harness = f"""
class Vec3 {{
  constructor(x=0,y=0,z=0) {{ this.x=x; this.y=y; this.z=z; }}
  set(x,y,z) {{ this.x=x; this.y=y; this.z=z; return this; }}
  clone() {{ return new Vec3(this.x, this.y, this.z); }}
  lengthSq() {{ return this.x*this.x + this.y*this.y + this.z*this.z; }}
  normalize() {{ const l = Math.sqrt(this.lengthSq()) || 1; this.x/=l; this.y/=l; this.z/=l; return this; }}
  multiplyScalar(s) {{ this.x*=s; this.y*=s; this.z*=s; return this; }}
  addScaledVector(v, s) {{ this.x+=v.x*s; this.y+=v.y*s; this.z+=v.z*s; return this; }}
  crossVectors(a, b) {{ return this.set(a.y*b.z-a.z*b.y, a.z*b.x-a.x*b.z, a.x*b.y-a.y*b.x); }}
}}
const THREE = {{
  Vector3: Vec3,
  Float32BufferAttribute: class {{ constructor(arr, n) {{ this.array = arr; this.itemSize = n; }} }},
  BufferGeometry: class {{ constructor() {{ this.attrs = {{}}; }} setAttribute(k, v) {{ this.attrs[k] = v; return this; }} }},
  LineBasicMaterial: class {{ constructor(opts) {{ this.color = opts.color; }} }},
  LineSegments: class {{ constructor(g, m) {{ this.geo = g; this.mat = m; }} }},
}};
const camerasGroup = {{ items: [], clear() {{ this.items = []; }}, add(x) {{ this.items.push(x); }} }};
const state = {{ cameraCount: 0 }};
const num = (v) => (v !== null && v !== undefined && v !== '' && Number.isFinite(Number(v)) ? Number(v) : null);
{cam_m.group(0)}
{met_m.group(0)}
{dlt_m.group(0)}
{fmt_m.group(0)}

// Exact lab/build_square.py cameras.json frame format (train + eval)
buildCameraFrustums({{
  coord_frame: "enu_yup_rhs",
  frames: [
    {{ image_id: 1, name: "f0.png", split: "train", position_enu: [0, 1.6, -10], right_enu: [1, 0, 0], up_enu: [0, 1, 0], forward_enu: [0, 0, 1] }},
    {{ image_id: 2, name: "f1.png", split: "eval", c2w_4x4: [[1,0,0,0],[0,-1,0,1.6],[0,0,1,-8],[0,0,0,1]] }},
  ],
}});
if (state.cameraCount !== 2) throw new Error("cam count " + state.cameraCount);
if (camerasGroup.items.length !== 2) throw new Error("expected train + eval line groups");
// Each frustum = 8 edges * 2 verts * 3 coords = 48 floats
if (camerasGroup.items[0].geo.attrs.position.array.length !== 48) throw new Error("train segs");
if (camerasGroup.items[1].geo.attrs.position.array.length !== 48) throw new Error("eval segs");

// Exact train_50m.py / serve_lab.py metrics.json shape
const mNull = extractMetrics(null);
for (const k of ['psnr', 'ccPsnr', 'ssim', 'lpips', 'groundRmse', 'buildingRmse', 'lod2Rmse', 'scaleRatio', 'skyAlpha', 'gaussians', 'sizeMb']) {{
  if (mNull[k] !== null) throw new Error("extractMetrics(null)." + k + " must be null, got " + mNull[k]);
}}
const m = extractMetrics({{
  id: "local_exp1_lidar_ssim_sh3", format: "spz", ply_bytes: 2097152,
  metrics: {{
    heldout_psnr_db: 24.5, heldout_cc_psnr_db: 26.1, heldout_ssim: 0.88, heldout_lpips: 0.14,
    lidar_ground_rmse_m: 0.04, lidar_ground_p90_m: 0.12, lidar_ground_fitness: 0.94,
    lidar_building_rmse_m: 0.31, lidar_building_p90_m: 1.15, lidar_building_fitness: 0.72,
    lod2_facade_rmse_m: 0.25, lod2_facade_p90_m: 0.95, lod2_facade_fitness: 0.80,
    estimated_scale_ratio: 1.01, lidar_init_used: true,
    heldout_sky_alpha: 0.005, gaussians: 250000, splat_bytes: 2097152,
  }},
}});
if (Math.abs(m.sizeMb - 2.0) > 1e-6 || m.psnr !== 24.5 || m.ccPsnr !== 26.1 || m.groundRmse !== 0.04 || m.buildingRmse !== 0.31 || m.lod2Rmse !== 0.25 || !m.lidarInit) throw new Error("metrics mismatch");
const fg = fmtGeom(m.buildingRmse, m.buildingP90, m.buildingFit, 0.35, true);
if (!fg.includes('0.310m') || !fg.includes('p90 1.15') || !fg.includes('72%')) throw new Error("bad fmtGeom: " + fg);
// Verify neutral-zero rounding suppresses red -0.00 dB artifacts while preserving real improvements
const dZero = dlt(24.6797, 24.6800, ' dB', true, 2);
if (!dZero.includes('neutral') || dZero.includes('-0.00')) throw new Error("bad zero delta: " + dZero);
const dGood = dlt(0.8201, 0.7232, '', true, 3);
if (!dGood.includes('good') || !dGood.includes('+0.097')) throw new Error("bad good delta: " + dGood);
const dRmse = dlt(0.1150, 0.1359, 'm', false, 3);
if (!dRmse.includes('good') || !dRmse.includes('-0.021m')) throw new Error("bad rmse delta: " + dRmse);
// Non-comparable GT domains MUST render neutral delta color
const dNonCmp = dlt(0.8201, 0.7232, '', true, 3, false);
if (!dNonCmp.includes('neutral') || dNonCmp.includes('good')) throw new Error("bad non-comparable delta: " + dNonCmp);
// Zero-inlier null RMSE renders 'n/a' with p90 and 0% fitness intact
const fgNull = fmtGeom(null, 2.85, 0.0, 0.35, true);
if (!fgNull.includes('n/a') || !fgNull.includes('p90 2.85') || !fgNull.includes('0%')) throw new Error("bad null rmse fmtGeom: " + fgNull);
console.log("CAM_METRICS_OK");
"""
    res = subprocess.run(["node", "-e", harness], capture_output=True, text=True, check=False)
    assert res.returncode == 0 and "CAM_METRICS_OK" in res.stdout, f"Node cam/metrics test failed:\n{res.stdout}\n{res.stderr}"


def test_b8_atomic_select_experiment_success_failure_and_out_of_order_via_node() -> None:
    """B8: selectExperiment commits mesh + activeIdx + metrics atomically; failure & out-of-order loads preserve state."""
    js = _extract_module_js()
    sync_ui_m = re.search(r"function _syncSelectedUi\(idx\)\s*\{[\s\S]*?\n    \}", js)
    sel_m = re.search(r"async function selectExperiment\(idOrIdx\)\s*\{[\s\S]*?\n    \}", js)
    assert sync_ui_m is not None and sel_m is not None

    harness = f"""
const els = {{}};
const mkEl = (id) => {{
  const cls = new Set();
  return {{
    id, value: '', textContent: '', hidden: false, src: '', href: '',
    classList: {{ toggle(k, v) {{ v ? cls.add(k) : cls.delete(k); }}, add(k) {{ cls.add(k); }}, remove(k) {{ cls.delete(k); }}, has(k) {{ return cls.has(k); }} }},
  }};
}};
const $ = (id) => (els[id] ||= mkEl(id));
const splatGroup = {{
  items: [],
  add(m) {{ this.items.push(m); }},
  remove(m) {{ this.items = this.items.filter((x) => x !== m); }},
}};
const state = {{
  experiments: [
    {{ id: 'expA', title: 'Exp A', splat_url: '/a.spz', preview_url: '/a.png' }},
    {{ id: 'expB', title: 'Exp B', splat_url: '/b.spz', preview_url: '/b.png' }},
    {{ id: 'expBad', title: 'Exp Bad', splat_url: '/bad.spz' }},
    {{ id: 'expNoUrl', title: 'Exp NoUrl', splat_url: '' }},
    {{ id: 'expSlow', title: 'Exp Slow', splat_url: '/slow.spz' }},
  ],
  activeIdx: -1, slotA: 0, slotB: 1, currentSplat: null, loadSeq: 0, splatOpacity: 1.0, errors: [],
}};
let slowResolve = null;
const disposed = [];
class SplatMesh {{
  constructor({{ url }}) {{
    this.url = url;
    this.disposed = false;
    this.dispose = () => {{ this.disposed = true; disposed.push(url); }};
    if (url === '/bad.spz') this.initialized = Promise.reject(new Error('404 not found'));
    else if (url === '/slow.spz') this.initialized = new Promise((res) => {{ slowResolve = res; }});
    else this.initialized = Promise.resolve();
  }}
}}
const resolveFileType = () => 'spz';
const applySplatTransform = () => {{}};
let lastRenderedActive = null, lastDebugActive = null;
const renderMetrics = () => {{ lastRenderedActive = state.activeIdx >= 0 ? state.experiments[state.activeIdx].id : null; }};
const syncDebug = () => {{ lastDebugActive = state.activeIdx >= 0 ? state.experiments[state.activeIdx].id : null; }};

{sync_ui_m.group(0)}
{sel_m.group(0)}

(async () => {{
  // 1. Successful initial load A
  const okA = await selectExperiment('expA');
  if (!okA || state.activeIdx !== 0 || state.currentSplat.url !== '/a.spz' || lastRenderedActive !== 'expA' || $('pill-exp').textContent !== 'Exp A') {{
    throw new Error('step 1 failed');
  }}

  // 2. Failed load expBad MUST keep expA mesh, title, select value, metrics & debug hook intact!
  const okBad = await selectExperiment('expBad');
  if (okBad || state.activeIdx !== 0 || state.currentSplat.url !== '/a.spz' || lastRenderedActive !== 'expA' || lastDebugActive !== 'expA' || $('pill-exp').textContent !== 'Exp A' || $('exp-select').value !== 'expA') {{
    throw new Error('step 2 failed: state corrupted on failed load');
  }}

  // 3. Missing splat_url MUST keep expA intact!
  const okNo = await selectExperiment('expNoUrl');
  if (okNo || state.activeIdx !== 0 || state.currentSplat.url !== '/a.spz' || $('pill-exp').textContent !== 'Exp A') {{
    throw new Error('step 3 failed: missing URL corrupted state');
  }}

  // 4. Out-of-order completion: start slow load, then fast expB finishes first, then slow resolves and is disposed!
  const pSlow = selectExperiment('expSlow');
  const okB = await selectExperiment('expB');
  if (!okB || state.activeIdx !== 1 || state.currentSplat.url !== '/b.spz' || lastRenderedActive !== 'expB') {{
    throw new Error('step 4a failed');
  }}
  slowResolve();
  const okSlow = await pSlow;
  if (okSlow || state.activeIdx !== 1 || state.currentSplat.url !== '/b.spz' || lastRenderedActive !== 'expB' || !disposed.includes('/slow.spz')) {{
    throw new Error('step 4b failed: stale slow load overwrote expB or leaked');
  }}
  console.log('ATOMIC_SELECT_OK');
}})().catch((e) => {{ console.error(e); process.exit(1); }});
"""
    res = subprocess.run(["node", "-e", harness], capture_output=True, text=True, check=False)
    assert res.returncode == 0 and "ATOMIC_SELECT_OK" in res.stdout, f"Node atomic select test failed:\n{res.stdout}\n{res.stderr}"

