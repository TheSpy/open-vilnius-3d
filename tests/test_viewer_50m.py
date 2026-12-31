"""Offline tests for the consolidated Three.js PBR viewer and trimmed vendor pack."""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lab import vendor_check

VIEWER_DIR = ROOT / "viewer"
VENDOR_DIR = VIEWER_DIR / "vendor"
INDEX_HTML = VIEWER_DIR / "index.html"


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


def test_vendor_manifest_keeps_only_three() -> None:
    manifest = vendor_check.load_manifest(VENDOR_DIR)
    packages = {entry["package"] for entry in manifest["assets"]}
    assert packages == {"three"}
    assert len(manifest["assets"]) == 8
    for forbidden in ("@sparkjsdev/spark", "maplibre-gl", "deck.gl", "@loaders.gl/i3s"):
        assert forbidden not in packages


def test_obsolete_3dgs_and_duplicate_game_artifacts_removed() -> None:
    removed = [
        ROOT / "game",
        ROOT / "experiments",
        ROOT / "docs" / "50m-lab-results.md",
        ROOT / "lab" / "serve_game.py",
        VIEWER_DIR / "pbr_scene.js",
        VIEWER_DIR / "city.html",
        VIEWER_DIR / "spz.html",
        VENDOR_DIR / "spark-2.5.0",
        VENDOR_DIR / "maplibre-gl-4.7.1",
        VENDOR_DIR / "deck-gl-9.1.14",
        VENDOR_DIR / "loaders-gl-i3s-4.3.4",
    ]
    for path in removed:
        assert not path.exists(), f"obsolete artifact should be removed: {path.relative_to(ROOT)}"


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
    target = vcopy / "three-0.188.0" / "LICENSE"
    target.write_bytes(target.read_bytes() + b"\n# tampered\n")
    probs = vendor_check.check_vendor_integrity(vcopy)
    assert any("SHA-256 mismatch" in p for p in probs)
    assert any("size mismatch" in p for p in probs)


def test_viewer_html_and_modules_zero_external_cdns_and_valid_syntax() -> None:
    html = INDEX_HTML.read_text(encoding="utf-8")
    assert not re.search(r"https?://", html, re.IGNORECASE), "viewer/index.html must not contain external URLs"
    for cdn in ("unpkg.com", "jsdelivr.net", "cdnjs.cloudflare.com", "esm.sh", "googleapis.com"):
        assert cdn not in html.lower()

    imports = _extract_importmap()
    assert set(imports.keys()) == {"three", "three/addons/"}
    for key, target in imports.items():
        assert target.startswith("./vendor/"), f"importmap {key} must be local ./vendor/ path, got {target}"
        resolved = (VIEWER_DIR / target).resolve()
        assert VENDOR_DIR.resolve() in resolved.parents or resolved == VENDOR_DIR.resolve()
        assert resolved.exists(), f"importmap target missing on disk: {target}"

    for js_name in ("vilnius_walk.js", "collision.js", "actors.js"):
        js_file = VIEWER_DIR / js_name
        assert js_file.is_file(), f"missing viewer module: {js_name}"
        src = js_file.read_text(encoding="utf-8")
        assert not re.search(r"https?://", src, re.IGNORECASE), f"{js_name} must not contain external URLs"
        chk = subprocess.run(["node", "--check", str(js_file)], capture_output=True, text=True, check=False)
        assert chk.returncode == 0, f"node --check failed on {js_name}:\n{chk.stderr}"


def test_viewer_pbr_shadows_orbit_ambient_and_hud_contracts() -> None:
    html = INDEX_HTML.read_text(encoding="utf-8")
    js = (VIEWER_DIR / "vilnius_walk.js").read_text(encoding="utf-8")

    assert '<meta name="pbr-static" content="false" />' in html
    assert "CC BY 4.0" in html and "NŽT" in html
    assert "btn-view" in html and "btn-time" in html and "btn-ambient" in html and "touch-pad" in html

    # Real-time PCF shadows, AO map intensity, 3-way OrbitControls, Ambient toggle, LoD2 wireframe, debug hook
    assert "PCFShadowMap" in js and "renderer.shadowMap.enabled = true" in js
    assert "OrbitControls" in js and "'orbit'" in js
    assert "aoMapIntensity" in js and "aoMaterialsCount" in js
    assert "applyAmbient" in js and "applyLod2Wireframe" in js
    assert "window.__GAME_DEBUG__" in js
    assert "SparkRenderer" not in js and "SplatMesh" not in js
