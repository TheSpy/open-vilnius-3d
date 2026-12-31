# Open Vilnius 3D — Vilniaus g. 50m PBR Street Walk

**Live Demo (GitHub Pages):** https://thespy.github.io/open-vilnius-3d/ *(unified Three.js `0.188.0` 3rd-Person / 1st-Person / Free-Orbit PBR street-walk viewer with real-time shadows, Day/Night lighting, and toggleable Vilnius street life; `pbr-50m-v3` adds physically displaced 3D wall relief)*

A lean, metric-accurate **50.0 m × 50.0 m** interactive 3D slice of historic Vilnius Old Town (`vilnius_vilniaus_g_50m`, Vilniaus g. 14–25: Pinavija Bakery → #23 Courtyard Archway → Da Antonio Trattoria), built on **2025 NŽT airborne LiDAR**, **LoD2.2 pitched-roof buildings**, **NŽT CC BY 4.0 orthophoto**, and **Blender 5.3 + Gemini (`gemini-nano-banana-3`)** physically displaced PBR facade assets.

## Coordinate Convention (`enu_yup_rhs`)

Every 3D asset in `data/square_50m/` (`vilnius_50m_pbr.glb`, `ground_50m.glb`, `buildings_lod2_50m.glb`, `lidar_50m.ply`, `cameras.json`, and `pbr/pbr_lights.json`) shares one right-handed metric glTF / Three.js frame centered at `EPSG:3346 (E0=582500.0, N0=6061780.0)` and `LAS07 Z0=103.0 m`:

- `+X = East (m)` (`E - E0`)
- `+Y = Up (m)` (`Z_las07 - Z0`)
- `-Z = North (m)` (`-(N - N0)`)
- 50 m square spans `X ∈ [-25, +25]`, `Z ∈ [-25, +25]`, wet cobblestone roadway around `Y ≈ +0.14 m`.

## Quickstart

```bash
# 1. Create Python 3.12 virtual environment
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"

# 2. Verify tests and offline Three.js vendor integrity
.venv/bin/pytest -v
.venv/bin/python -m lab.vendor_check

# 3. Preview locally straight from the published SHA-256 catalog (works on a fresh clone!)
.venv/bin/python -m lab.pages_site stage --viewer-dir viewer --catalog config/published_lab_50m.json --out _site
.venv/bin/python -m http.server 8788 --directory _site

# 4. (Optional) Rebuild from raw local data + Gemini 2K albedo/depth/emissive maps + Blender 3D displaced GLB
# Requires SfM extra (`uv pip install -e ".[dev,sfm]"`), local NŽT LiDAR/LoD2 inputs in `data/`,
# and `GEMINI_API_KEY` in `.env` (or environment).
.venv/bin/python -m lab.build_square
.venv/bin/python -m lab.generate_pbr_assets
/Applications/Blender.app/Contents/MacOS/Blender --background --python lab/blender_build_pbr.py -- \
  --square-dir data/square_50m --pbr-dir data/square_50m/pbr \
  --out-glb data/square_50m/vilnius_50m_pbr.glb --out-blend data/square_50m/vilnius_50m_pbr.blend

# 5. Launch the local dev server against local data/square_50m/
.venv/bin/python -m lab.serve_lab --host 127.0.0.1 --port 8788
```

## Controls (`viewer/`)

- **`WASD` / Arrows**: Walk along Vilniaus g. (or fly-pan in Free Orbit) · **`Shift`**: Jog / faster fly · **`Space`**: Hop
- **Drag / Look / Scroll**: Camera orbit & zoom · **`Q` / `E`**: Move down / up in Free Orbit
- **`[V]`**: Cycle `3rd Person` → `1st Person` → `Free Orbit`
- **`[N]`**: Toggle `Night` (warm geolocated ENU streetlamps + snowfall) / `Day` (oblique winter sunlight + real-time PCF shadows)
- **`[C]`**: Toggle Ambient pedestrians & yielding traffic `On` / `Off`
- **`[L]`**: Toggle canonical NŽT LoD2.2 metric wireframe overlay
- **`[U]`**: Toggle procedural cobblestone footstep audio

## Repository Layout

| Path | Role |
| :--- | :--- |
| `config/square_50m.json` | Locked 50m × 50m site spec (`vilnius_vilniaus_g_50m`), EPSG:3346/WGS84 bounds, ENU origin, and source paths. |
| `config/published_lab_50m.json` | SHA-256-pinned catalog of CC BY 4.0 GitHub Release assets staged by `.github/workflows/pages.yml`. |
| `lab/` | Geospatial/ENU transforms (`geo.py`), zero-dep glTF writer (`glb_writer.py`), PLY/SPZ I/O (`spz_io.py`), metric LiDAR/LoD2 geometry evaluator (`align_eval.py`), 50m dataset builder (`build_square.py`), Gemini/Nano Banana 3 2K PBR albedo/depth/emissive + depth-normal/ORM AO generator (`generate_pbr_assets.py`), Blender 5.3 displaced-facade GLB builder (`blender_build_pbr.py`), local HTTP server (`serve_lab.py`), static Pages packer/stager (`pages_site.py`), and offline vendor verifier (`vendor_check.py`). |
| `viewer/` | Unified Three.js `0.188.0` PBR street-walk & architectural inspection app (`index.html`, `vilnius_walk.js`, `collision.js`, `actors.js`) + 100% offline SHA-256-verified Three.js `vendor/` pack. |
| `tests/` | Offline zero-skip unit test suite covering core geospatial/server (`test_lab_core.py`), PBR depth/normal/AO/Blender checks (`test_pbr_pipeline.py`), viewer & collision/traffic invariants (`test_walk_game.py`, `test_viewer_50m.py`), and Pages pack/stage integrity (`test_pages_site.py`). |
| `data/` *(gitignored)* | Local build workspace (`data/square_50m/`). |

## Licensing

- **Code:** MIT (`LICENSE`). Vendored Three.js `0.188.0` retains its upstream MIT license (`viewer/vendor/manifest.json`).
- **Open Geospatial Data (CC BY 4.0, https://creativecommons.org/licenses/by/4.0/):** 2025 `Lidar_DR_LT` © Nacionalinė žemės tarnyba prie Aplinkos ministerijos (NŽT) via geoportal.lt; GRPK footprints © AM / SSVA; NŽT `ORT10LT_2024_2026` orthophoto (cropped to the 50 m ENU square and used to colorize `lidar_50m.ply`).
- **History archive:** Git tag `archive/pilot-2.1km2-v1` preserves the earlier 2.1 km² MapLibre/deck.gl viewer, and prior commits on `main` preserve the earlier 3DGS ablation benchmarks.
