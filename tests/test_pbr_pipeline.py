"""Offline unit tests for the 50m Blender PBR asset generator, viewer module, serve_lab route, and Pages PBR bundling."""
from __future__ import annotations

import io
import json
import py_compile
import re
import subprocess
import sys
import threading
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import laspy
import numpy as np
import pytest
from PIL import Image
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lab import generate_pbr_assets, pages_site, serve_lab, spz_io


def _png_bytes(arr: np.ndarray, mode: str) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr, mode=mode).save(buf, format="PNG")
    return buf.getvalue()


def test_derive_pbr_maps_directional_normals_mr_and_emissive_clean(tmp_path: Path) -> None:
    # 1. Directional tangent-space normal convention check (+X right, +Y up for glTF / Blender):
    # Bright raised square block [20:44, 20:44] on a dark field ->
    #   top edge faces UP (G > 0.5), bottom edge faces DOWN (G < 0.5),
    #   left edge faces LEFT (R < 0.5), right edge faces RIGHT (R > 0.5).
    block = np.full((64, 64, 3), 30, dtype=np.uint8)
    block[20:44, 20:44] = 230
    block_path = tmp_path / "block.png"
    Image.fromarray(block, mode="RGB").save(block_path)
    out_bnrm = tmp_path / "block_nrm.png"
    out_bmr = tmp_path / "block_mr.png"
    generate_pbr_assets.derive_pbr_maps(block_path, out_normal=out_bnrm, out_mr=out_bmr, kind="facade")
    bnrm = np.asarray(Image.open(out_bnrm).convert("RGB"), dtype=np.float32) / 255.0
    assert float(bnrm[:, :, 2].min()) > 0.5
    assert float(bnrm[20, 32, 1]) > 0.60, "top edge of raised block must point +Y up (green > 0.5)"
    assert float(bnrm[44, 32, 1]) < 0.40, "bottom edge of raised block must point -Y down (green < 0.5)"
    assert float(bnrm[32, 20, 0]) < 0.40, "left edge of raised block must point -X left (red < 0.5)"
    assert float(bnrm[32, 44, 0]) > 0.60, "right edge of raised block must point +X right (red > 0.5)"

    # 2. Facade metallic-roughness + clean night emissive masking
    albedo = np.full((64, 64, 3), [215, 200, 175], dtype=np.uint8)
    albedo[34:58, 6:28] = [28, 30, 34]   # dark reflective glass
    albedo[34:58, 36:58] = [95, 70, 45]  # lit cafe window
    alb_path = tmp_path / "facade_albedo.png"
    Image.fromarray(albedo, mode="RGB").save(alb_path)

    em_raw = np.full((64, 64, 3), [24, 22, 24], dtype=np.uint8)
    em_raw[34:58, 36:58] = [250, 185, 75]
    em_raw_path = tmp_path / "facade_emissive_raw.png"
    Image.fromarray(em_raw, mode="RGB").save(em_raw_path)

    out_nrm = tmp_path / "nrm.png"
    out_mr = tmp_path / "mr.png"
    out_em = tmp_path / "em.png"

    generate_pbr_assets.derive_pbr_maps(
        alb_path,
        out_normal=out_nrm,
        out_mr=out_mr,
        emissive_raw_path=em_raw_path,
        out_emissive_clean=out_em,
        kind="facade",
    )

    mr = np.asarray(Image.open(out_mr).convert("RGB"), dtype=np.float32) / 255.0
    em = np.asarray(Image.open(out_em).convert("RGB"), dtype=np.uint8)
    assert int(em[8, 8].max()) == 0
    assert int(em[45, 45, 0]) > 200
    assert float(mr[8, 8, 1]) > 0.72
    assert float(mr[45, 45, 1]) < 0.25
    assert float(mr[45, 16, 1]) < 0.45

    out_c_nrm = tmp_path / "c_nrm.png"
    out_c_mr = tmp_path / "c_mr.png"
    generate_pbr_assets.derive_pbr_maps(alb_path, out_normal=out_c_nrm, out_mr=out_c_mr, kind="cobblestone")
    c_mr = np.asarray(Image.open(out_c_mr).convert("RGB"), dtype=np.float32) / 255.0
    assert float(c_mr[:, :, 1].max()) <= 0.50


def test_raycast_first_lidar_hit_prefers_closer_sparse_lamp_over_dense_wall() -> None:
    # Sparse streetlamp cluster at z = 8.0m (offset 0.28m from ray) in front of dense facade wall at z = 15.0m (dist 0.01m)
    lamp_pts = np.array([[0.28, 5.0, 8.0], [-0.30, 5.1, 8.1]], dtype=np.float64)
    wall_ys, wall_xs = np.meshgrid(np.linspace(0.0, 12.0, 25), np.linspace(-3.0, 3.0, 25))
    wall_pts = np.column_stack([wall_xs.ravel(), wall_ys.ravel(), np.full(wall_xs.size, 15.0)])
    tree = cKDTree(np.vstack([lamp_pts, wall_pts]))

    origin = np.array([0.0, 5.0, 0.0], dtype=np.float64)
    ray_forward = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    hit = generate_pbr_assets.raycast_first_lidar_hit(origin, ray_forward, tree)
    assert hit is not None
    pt, dist_m = hit
    # Must stop at the closer ~8m lamp cluster instead of passing through to the 15m wall
    assert 7.5 <= pt[2] <= 8.5, f"expected first hit near z=8m lamp, got {pt}"
    assert dist_m <= 0.35

    # Ray pointing into empty sky returns None
    ray_sky = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    assert generate_pbr_assets.raycast_first_lidar_hit(origin, ray_sky, tree) is None


def test_clean_transparent_cutout_keys_backdrop_holes_bleeds_rgb_and_preserves_cream(tmp_path: Path) -> None:
    img = np.full((64, 64, 3), 255, dtype=np.uint8)
    img[12:52, 12:52] = [24, 24, 26]
    img[18:30, 18:30] = [252, 252, 252]  # neutral white hole inside scrollwork
    img[34:46, 20:46] = [248, 240, 212]  # warm cream signboard plaque

    out_with_holes = tmp_path / "sign_clean.png"
    meta = generate_pbr_assets.clean_transparent_cutout(
        _png_bytes(img, "RGB"),
        out_with_holes,
        remove_interior_white=True,
        trim_transparent=True,
    )
    assert meta["fallback_key_used"] is True
    assert meta["transparent_fraction"] > 0.10
    assert meta["width"] == 48 and meta["height"] == 48

    rgba = np.asarray(Image.open(out_with_holes).convert("RGBA"), dtype=np.uint8)
    # Outer corner is transparent AND its RGB is bled from dark iron foreground (no white mipmap halo!)
    assert int(rgba[0, 0, 3]) == 0
    assert int(rgba[0, 0, 0]) < 60
    # Interior pure-white hole is punched transparent
    assert int(rgba[16, 16, 3]) == 0
    # Warm cream signboard plaque stays 100% opaque
    assert int(rgba[32, 24, 3]) == 255

    # Native RGBA alpha is preserved without fallback keying
    native = np.zeros((40, 40, 4), dtype=np.uint8)
    native[10:30, 10:30] = [200, 50, 50, 255]
    out_native = tmp_path / "native_rgba.png"
    meta_native = generate_pbr_assets.clean_transparent_cutout(
        _png_bytes(native, "RGBA"),
        out_native,
        remove_interior_white=True,
        trim_transparent=True,
    )
    assert meta_native["fallback_key_used"] is False
    assert meta_native["width"] == 28 and meta_native["height"] == 28


def test_load_gemini_api_key_precedence_and_missing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY not found"):
        generate_pbr_assets.load_gemini_api_key(repo_root=tmp_path)

    (tmp_path / ".env").write_text('# comment\nGEMINI_API_KEY="test-key-from-dotenv"\n', encoding="utf-8")
    assert generate_pbr_assets.load_gemini_api_key(repo_root=tmp_path) == "test-key-from-dotenv"

    monkeypatch.setenv("GEMINI_API_KEY", "test-key-from-env")
    assert generate_pbr_assets.load_gemini_api_key(repo_root=tmp_path) == "test-key-from-env"


def test_pbr_python_modules_compile_cleanly_without_local_paths_or_blender_deprecations() -> None:
    for rel in ("lab/generate_pbr_assets.py", "lab/blender_build_pbr.py"):
        path = ROOT / rel
        py_compile.compile(str(path), doraise=True)
        src = path.read_text(encoding="utf-8")
        assert "/Users/" not in src, f"hardcoded local /Users/ path found in {rel}"
        assert "use_nodes" not in src, f"Blender 5.3 deprecated Material.use_nodes found in {rel}"


def test_serve_lab_serves_pbr_scene_js_with_javascript_mime(tmp_path: Path) -> None:
    handler_cls = serve_lab.make_lab_handler(
        viewer_dir=ROOT / "viewer",
        square_dir=tmp_path,
        experiments_dir=tmp_path,
    )
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/pbr_scene.js", timeout=5) as resp:
            assert resp.status == 200
            ctype = resp.headers.get("Content-Type", "")
            assert "javascript" in ctype.lower(), f"expected JS MIME type, got {ctype!r}"
            body = resp.read().decode("utf-8")
            assert "export function createPbrController" in body
    finally:
        server.shutdown()
        server.server_close()


def test_viewer_pbr_scene_js_syntax_zero_cdns_lifecycle_and_race_guard_via_node() -> None:
    pbr_js = ROOT / "viewer" / "pbr_scene.js"
    src = pbr_js.read_text(encoding="utf-8")
    assert not re.search(r"https?://", src, re.IGNORECASE), "viewer/pbr_scene.js must not contain external URLs"

    chk = subprocess.run(["node", "--check", str(pbr_js)], capture_output=True, text=True, check=False)
    assert chk.returncode == 0, f"node --check failed on viewer/pbr_scene.js:\n{chk.stderr}"

    body = re.sub(r"^import\s+.*?;\s*$", "", src, flags=re.MULTILINE)
    body = body.replace("export function createPbrController", "function createPbrController")

    harness = f"""
class Color {{ constructor(hex=0) {{ this.hex = hex; }} setHex(h) {{ this.hex = h; }} }}
class Group {{ constructor() {{ this.visible = true; this.children = []; }} add(...xs) {{ this.children.push(...xs); }} clear() {{ this.children = []; }} traverse(fn) {{ fn(this); for (const c of this.children) c.traverse?.(fn); }} }}
class BufferGeometry {{ setAttribute(k, v) {{ this[k] = v; }} getAttribute(k) {{ return this[k]; }} }}
class BufferAttribute {{ constructor(arr, n) {{ this.array = arr; this.itemSize = n; this.needsUpdate = false; }} }}
class CanvasTexture {{ constructor() {{ this.needsUpdate = false; }} }}
class PointsMaterial {{ constructor(o) {{ Object.assign(this, o); }} }}
class Points {{ constructor(g, m) {{ this.geometry = g; this.material = m; this.visible = true; }} }}
class PointLight {{ constructor(c, i, d, dec) {{ this.color=c; this.intensity=i; this.distance=d; this.decay=dec; this.position={{ set(x,y,z){{ this.x=x; this.y=y; this.z=z; }} }}; }} }}
class FogExp2 {{ constructor(c, d) {{ this.color=c; this.density=d; }} }}
class PMREMGenerator {{ compileEquirectangularShader() {{}} fromEquirectangular() {{ return {{ texture: {{ isEnv: true }} }}; }} }}
const THREE = {{
  Group, BufferGeometry, BufferAttribute, CanvasTexture, PointsMaterial, Points, PointLight, FogExp2, PMREMGenerator,
  EquirectangularReflectionMapping: 1, SRGBColorSpace: 2, NoToneMapping: 0, ACESFilmicToneMapping: 4,
}};
let loadBehavior = 'fail'; // 'fail' | 'defer' | 'ok'
let deferredResolve = null;
const loadedUrls = [];
const mockMesh = {{ isMesh: true, material: [
  {{ name: 'pbr_facade_1_west', emissiveIntensity: 1.0, map: {{}}, normalMap: {{}} }},
  {{ name: 'pbr_ground_cobblestone', emissiveIntensity: 0.0 }},
  {{ name: 'pbr_prop_hanging_sign', emissiveIntensity: 0.22 }},
], traverse(fn) {{ fn(this); }} }};
class GLTFLoader {{
  loadAsync(url) {{
    loadedUrls.push(url);
    if (loadBehavior === 'fail') return Promise.reject(new Error('404 Not Found'));
    if (loadBehavior === 'defer') {{
      return new Promise((resolve) => {{ deferredResolve = () => resolve({{ scene: {{ traverse: (fn) => fn(mockMesh) }} }}); }});
    }}
    return Promise.resolve({{ scene: {{ traverse: (fn) => fn(mockMesh) }} }});
  }}
}}
const document = {{
  createElement: () => ({{ width: 0, height: 0, getContext: () => ({{
    createLinearGradient: () => ({{ addColorStop() {{}} }}),
    createRadialGradient: () => ({{ addColorStop() {{}} }}),
    fillRect() {{}},
  }}) }}),
}};
let lightsStatus = 200;
const fetch = async () => ({{ ok: lightsStatus === 200, status: lightsStatus, json: async () => ({{ lights: [{{ category: 'streetlamp', position_enu: [3.72, 5.2, -7.0] }}] }}) }});
{body}

(async () => {{
  const scene = {{ items: [], add(...xs) {{ this.items.push(...xs); }}, environment: null, background: null, fog: null }};
  const renderer = {{ toneMapping: 0, toneMappingExposure: 1, capabilities: {{ getMaxAnisotropy: () => 8 }} }};
  const sun = {{ color: new Color(0xffffff), intensity: 0.85 }};
  const hemi = {{ color: new Color(0xdbeafe), groundColor: new Color(0x1e293b), intensity: 0.95 }};
  let splatsVis = true, skyRestored = 0;
  const warnings = [];
  const ctrl = createPbrController({{
    scene, renderer, sun, hemi,
    resolveAssetUrls: () => ({{ glbUrl: './square/vilnius_50m_pbr.glb', lightsUrl: './square/pbr/pbr_lights.json' }}),
    onSkyRestore: () => {{ skyRestored++; }},
    getSplatsVisible: () => splatsVis,
    setSplatsVisible: (v) => {{ splatsVis = v; }},
    onWarn: (w) => warnings.push(w),
  }});
  const pbrGroup = scene.items[0];

  // 1. First load fails cleanly without locking loading forever or hiding splats
  let caught = false;
  try {{ await ctrl.setMode('day'); }} catch (_) {{ caught = true; }}
  if (!caught || ctrl.getMode() !== 'off' || ctrl.isLoaded() || !splatsVis) throw new Error('failure recovery failed');

  // 2. Request-sequence race guard: start setMode('day') without awaiting, cancel via setMode('off') before GLB resolves
  loadBehavior = 'defer';
  lightsStatus = 404; // also verifies non-OK pbr_lights.json triggers onWarn
  const pRace = ctrl.setMode('day');
  const mCancel = await ctrl.setMode('off');
  if (mCancel !== 'off') throw new Error('cancel off failed');
  deferredResolve();
  const mAfterRace = await pRace;
  if (mAfterRace !== 'off' || ctrl.getMode() !== 'off' || pbrGroup.visible !== false || !splatsVis) {{
    throw new Error('race guard failed: stale day load overwrote off state');
  }}
  if (!warnings.some((w) => w.includes('HTTP 404'))) throw new Error('expected lights 404 warning');

  // 3. Entering Day mode while splats were manually hidden remembers false and restores false on Off
  splatsVis = false;
  const mDay = await ctrl.setMode('day');
  if (mDay !== 'day' || !ctrl.isLoaded() || splatsVis || loadedUrls[1] !== './square/vilnius_50m_pbr.glb') throw new Error('day mode failed');
  if (mockMesh.material[0].emissiveIntensity !== 0.22 || mockMesh.material[2].emissiveIntensity !== 0.06) throw new Error('day emissive mismatch');

  // 4. Cycle to Night mode turns on night emissives, ACES, fog, and environment
  const mNight = await ctrl.cycleMode();
  if (mNight !== 'night' || renderer.toneMapping !== THREE.ACESFilmicToneMapping || !scene.fog || !scene.environment) throw new Error('night mode failed');
  if (mockMesh.material[0].emissiveIntensity !== 1.85 || mockMesh.material[2].emissiveIntensity !== 0.48) throw new Error('night emissive mismatch');
  ctrl.update(0.05);

  // 5. Cycle back to Off restores fog=null, env=null, sun/hemi, tone mapping, and previous splatsVis=false
  const mOff = await ctrl.cycleMode();
  if (mOff !== 'off' || splatsVis !== false || scene.fog !== null || scene.environment !== null || sun.intensity !== 0.85 || hemi.intensity !== 0.95 || renderer.toneMapping !== THREE.NoToneMapping) {{
    throw new Error('off restore failed');
  }}
  console.log('PBR_SCENE_JS_OK');
}})().catch((e) => {{ console.error(e); process.exit(1); }});
"""
    res = subprocess.run(["node", "-e", harness], capture_output=True, text=True, check=False)
    assert res.returncode == 0 and "PBR_SCENE_JS_OK" in res.stdout, f"Node PBR controller test failed:\n{res.stdout}\n{res.stderr}"


def _setup_synthetic_pack_inputs(tmp_path: Path) -> tuple[Path, Path, Path]:
    sq_dir = tmp_path / "square_50m"
    exp_dir = tmp_path / "experiments"
    (sq_dir / "pbr").mkdir(parents=True)
    (exp_dir / "exp5_default_50m").mkdir(parents=True)

    hdr = laspy.LasHeader(point_format=3, version="1.2")
    las = laspy.LasData(hdr)
    las.x = np.array([582495.0, 582500.0])
    las.y = np.array([6061775.0, 6061780.0])
    las.z = np.array([103.2, 103.5])
    las.classification = np.array([2, 2], dtype=np.uint8)
    las.write(sq_dir / "lidar_50m.laz")

    ortho_png = tmp_path / "ort10lt.png"
    Image.new("RGB", (16, 16), color=(60, 100, 140)).save(ortho_png)

    (sq_dir / "ground_50m.glb").write_bytes(b"glTF\x02\x00\x00\x00")
    (sq_dir / "buildings_lod2_50m.glb").write_bytes(b"glTF\x02\x00\x00\x00")
    (sq_dir / "cameras.json").write_text(json.dumps({"frames": []}), encoding="utf-8")
    (sq_dir / "footprints_50m.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": []}), encoding="utf-8")
    (sq_dir / "square_manifest.json").write_text(json.dumps({"square_id": "vilnius_vilniaus_g_50m", "coord_frame": "enu_yup_rhs"}), encoding="utf-8")
    (sq_dir / "vilnius_50m_pbr.glb").write_bytes(b"glTF\x02\x00\x00\x00" + b"PBR!" * 64)
    (sq_dir / "pbr" / "pbr_lights.json").write_text(
        json.dumps({"coord_frame": "enu_yup_rhs", "lights": [{"category": "streetlamp", "position_enu": [3.72, 5.2, -18.0]}]}),
        encoding="utf-8",
    )

    positions = np.array([[-7.9, 0.78, 16.4], [0.0, 1.5, -10.0], [5.0, 4.0, 2.0]], dtype=np.float32)
    cloud = spz_io.SpzCloud(
        version=3,
        num_points=3,
        sh_degree=0,
        fractional_bits=12,
        antialiased=True,
        positions=positions,
        scales_log=np.full((3, 3), -4.0, dtype=np.float32),
        rotations_xyzw=np.array([[0, 0, 0, 1]] * 3, dtype=np.float32),
        alphas=np.array([0.9, 0.9, 0.9], dtype=np.float32),
        sh0=np.zeros((3, 3), dtype=np.float32),
        rgb=np.full((3, 3), 0.5, dtype=np.float32),
        sh_rest=None,
    )
    spz_io.save_spz_v3(exp_dir / "exp5_default_50m" / "model.spz", cloud)
    (exp_dir / "exp5_default_50m" / "metrics.json").write_text(json.dumps({"id": "exp5_default_50m"}), encoding="utf-8")
    return sq_dir, exp_dir, ortho_png


def test_pages_pack_and_stage_with_include_pbr_and_fail_closed_checks(tmp_path: Path) -> None:
    sq_dir, exp_dir, ortho_png = _setup_synthetic_pack_inputs(tmp_path)
    common = dict(
        square_config_path=ROOT / "config" / "square_50m.json",
        square_dir=sq_dir,
        experiments_dir=exp_dir,
        curated_experiments=(("exp5_default_50m", "Champion"),),
        default_exp="exp5_default_50m",
        baseline_exp="exp5_default_50m",
        cached_ccby_ortho_png=ortho_png,
        include_pbr=True,
    )

    # 1. Refuses --include-pbr under default lab-50m-v1 tag
    with pytest.raises(ValueError, match="lab-50m-v1"):
        pages_site.pack_release_bundle(
            **common,
            out_release_dir=tmp_path / "rel_v1_fail",
            out_catalog_path=tmp_path / "cat_v1_fail.json",
            release_tag="lab-50m-v1",
        )

    # 2. Exceeding max_pbr_glb_mb fails closed
    with pytest.raises(ValueError, match="exceeds max_pbr_glb_mb"):
        pages_site.pack_release_bundle(
            **common,
            out_release_dir=tmp_path / "rel_size_fail",
            out_catalog_path=tmp_path / "cat_size_fail.json",
            release_tag="lab-50m-v2",
            max_pbr_glb_mb=0.0001,
        )

    # 3. Missing PBR GLB or lights JSON fails closed
    glb_bytes = (sq_dir / "vilnius_50m_pbr.glb").read_bytes()
    (sq_dir / "vilnius_50m_pbr.glb").unlink()
    with pytest.raises(FileNotFoundError, match="vilnius_50m_pbr.glb"):
        pages_site.pack_release_bundle(
            **common,
            out_release_dir=tmp_path / "rel_noglb",
            out_catalog_path=tmp_path / "cat_noglb.json",
            release_tag="lab-50m-v2",
        )
    (sq_dir / "vilnius_50m_pbr.glb").write_bytes(glb_bytes)

    lights_txt = (sq_dir / "pbr" / "pbr_lights.json").read_text(encoding="utf-8")
    (sq_dir / "pbr" / "pbr_lights.json").unlink()
    with pytest.raises(FileNotFoundError, match="pbr_lights.json"):
        pages_site.pack_release_bundle(
            **common,
            out_release_dir=tmp_path / "rel_nolights",
            out_catalog_path=tmp_path / "cat_nolights.json",
            release_tag="lab-50m-v2",
        )

    # 4. Leaked local path inside pbr_lights.json fails closed
    (sq_dir / "pbr" / "pbr_lights.json").write_text(
        json.dumps({"lights": [{"source_frame": "/Users/alice/frame.jpg"}]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Leaked local path"):
        pages_site.pack_release_bundle(
            **common,
            out_release_dir=tmp_path / "rel_leak",
            out_catalog_path=tmp_path / "cat_leak.json",
            release_tag="lab-50m-v2",
        )
    (sq_dir / "pbr" / "pbr_lights.json").write_text(lights_txt, encoding="utf-8")

    # 5. Clean pack + stage roundtrip under lab-50m-v2 includes pbr_scene.js, vilnius_50m_pbr.glb, and pbr_lights.json
    rel_out = tmp_path / "rel_ok"
    cat_out = tmp_path / "cat_ok.json"
    cat = pages_site.pack_release_bundle(
        **common,
        out_release_dir=rel_out,
        out_catalog_path=cat_out,
        release_tag="lab-50m-v2",
        max_pbr_glb_mb=8.0,
    )
    asset_names = {a["name"] for a in cat["assets"]}
    assert {"vilnius_50m_pbr.glb", "pbr_lights.json"}.issubset(asset_names)

    site_dir = tmp_path / "site_v2"
    summary = pages_site.stage_static_site(
        viewer_dir=ROOT / "viewer",
        catalog_path=cat_out,
        out_dir=site_dir,
        local_assets_dir=rel_out,
    )
    assert summary["asset_count"] == len(cat["assets"])
    assert (site_dir / "pbr_scene.js").is_file()
    assert (site_dir / "square" / "vilnius_50m_pbr.glb").is_file()
    assert (site_dir / "square" / "pbr" / "pbr_lights.json").is_file()
    sq_man = json.loads((site_dir / "data" / "square_manifest.json").read_text(encoding="utf-8"))
    assert sq_man["assets"]["pbr_glb"] == "./square/vilnius_50m_pbr.glb"
    assert sq_man["assets"]["pbr_lights_json"] == "./square/pbr/pbr_lights.json"
    assert "pbr_provenance" in sq_man
