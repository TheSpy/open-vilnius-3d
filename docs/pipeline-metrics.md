# Pipeline metrics and verification log

Numbers behind the short status table in the `README`. Every figure was measured by the maintainer on the named data; nothing here is estimated. Update this file when a measurement changes.

Last updated: 2026-12-30 (`main` at `794deac`).

## 1. Open-data fetcher (`pipeline/fetch_open_data.py`)

- Pulls 2D GRPK building footprints (`bu:BU.Building_polygon`) and Registry Centre building uses (`bu:BU.Building_point`) into `CC-BY-4.0` GeoParquet 1.1 (`buildings.parquet`, `building_walls.parquet`) plus a SHA-256 manifest.
- State: built and live-verified. The GitHub Pages deploy re-fetches on every push to `main`.
- Outage fallback: when the live fetch fails or returns zero buildings, the deploy continues from the last validated snapshot stored in the GitHub Actions cache (`data/parquet-last-good`, saved only after validation and viewer export succeeded) and prints a warning. GitHub deletes cache entries that were not used for 7 days, so the first failed fetch after a quiet week fails the deploy until a successful fetch stores a new snapshot. Verified on 2026-12-30 with a temporary workflow that mirrors the deploy steps: run one fetched 995 buildings and saved the snapshot; run two restored it, forced the fetch to fail, and finished validation and export from the snapshot (runs `52760981774` and `52761152758` in this repository's Actions history). A real geoportal outage has not yet exercised it.

## 2. LiDAR heights and LoD2.2 roofs (`pipeline/enrich_lidar_heights.py`, `pipeline/build_lod2.py`)

- Streams only the 6 pilot 1 km² `.laz` sheets via HTTP Range (`2.14 GB` downloaded instead of `9.30 GB`).
- Enriches `972 / 995` (`97.7 %`) GRPK buildings with real LAS07 heights: median `13.29 m`, maximum `123.36 m` (Europa Tower).
- Reconstructs `944 / 995` CityJSON 2.0 LoD2.2 buildings: `888` slanted, `42` horizontal, `14` multiple-horizontal roofs; `0` LoD1.2 mesh fallbacks; `51` uncovered buildings stay visible through the LoD1 fallback.
- `roofer 1.0.0` run: `2 min 24 s` locally; roof fit residual median `0.269 m` versus `1.542 m` for a flat LoD1.2 roof.
- Output: `977 KB` `CC-BY-4.0` mesh in `data/derived/vilnius_lod2_2025.ovl2` and the per-building heights table `data/derived/lidar_heights_2025.csv`.

### Rebuilding the LiDAR products

The deploy reuses the committed derived files above; they are rebuilt only when the source data changes. Both steps need the six free `Lidar_DR_LT` 1 km² `.laz` sheets covering `E 581000..584000, N 6061000..6063000` from [geoportal.lt](https://www.geoportal.lt/) (never commit personal download links) and the optional extra:

```bash
uv pip install --python .venv/bin/python -e ".[lidar]"

# Per-building LAS07 heights (streams only the 6 pilot sheets via HTTP Range when --index-zip is given)
.venv/bin/python -m pipeline.enrich_lidar_heights --index-zip ~/Downloads/LIDAR_DRLT_*.zip

# LoD2.2 pitched roofs via the 3DBAG roofer binary, packed into the viewer mesh
.venv/bin/python -m pipeline.build_lod2 --roofer-bin /path/to/roofer --lidar-dir data/raw/lidar
```

## 3. Schemas and validator (`schemas/`, `pipeline/validate_schemas.py`)

- JSON Schema Draft 2020-12 with real `date`, `date-time`, and `uri` format checks.
- Strict JSON loading: `NaN` and `Infinity` are rejected.
- Merged scans require a GDPR sign-off and a human sign-off before they validate.

## 4. Scan review gate (`pipeline/review_scan.py`)

The gate aligns a contributor scan to the 2025 `Lidar_DR_LT` point cloud with a Sim(3) ICP fit (geoid-corrected ECEF) and checks the residuals against the thresholds in `config/pilot_tile.json`.

- **Simulated walk on real LiDAR (Konstitucijos pr. block):** a street-walk point cloud sampled from the LiDAR (`0.42x` scale, 3D tilt, `0.04 m` noise, `8.3 m` GPS offset). True 3D RMSE `0.97 m`, scale error `1.0 %`. Gate residuals: `0.28 m` ICP RMSE, `0.52 m` p90, `97.3 %` ground fitness, `96.3 %` facade fitness. The gate rejected a deliberately misplaced scan (Cathedral Square) and an elevated drone clip.
- **First real phone scan (`vilnius_vilniaus_g_pixel_v13`, Vilniaus g., Pixel 11 Pro):** reviewed on 2026-12-30. The report verdict is `HOLD`: ICP RMSE `0.408 m` (limit `0.35 m`), p90 error `1.83 m` (limit `1.0 m`), implied camera height `0.74 m`, which suggests the reconstructed scale is about half of reality. The scan is published as a preview; it does not pass the gate.

## 5. Contributor notebook (`colab/phone_to_spz_contributor.ipynb`)

- **v1.2 on a free Colab T4** (Python `3.13.18`, Torch `2.14.1+cu130`, `pycolmap 4.2.1`, mask-aware `gsplat 1.5.3` with `packed=False`, `nianticlabs/spz` `ply_to_spz`), 4K Lukiškės walk: `60 / 60` frames, `241,022` Gaussians, `23.64 dB` mean masked PSNR, `4.09 MB` `.spz`. Training `82.6 s`, `8.0 min` total with a warm cache, `848 s` one-time CUDA JIT compile.
- **Real Pixel 11 Pro 4K HLG HDR walk (Kareivių g.) on a Colab L4:** `zscale` + `hable` HDR-to-BT.709 conversion, `SIMPLE_PINHOLE` camera with exhaustive matching, `p95` scene scale, exponential learning-rate decay on means. `100 / 100` frames, `432,747` Gaussians before export pruning, `23.85 dB` pre-pruning mean masked PSNR, `7.12 MB` SPZ v4. Training `139.2 s`.
- **v1.3** ports the L4 fixes into the standalone notebook and adds automatic GPU presets (`t4_fast`, `l4_a100_hq`), rigid horizon levelling, and large-floater pruning. v1.3 is unit-tested and smoke-tested on the Kareivių g. scan; a fresh end-to-end Colab run is pending.

## 6. Viewer (`viewer/index.html`, `viewer/spz.html`)

- Live on GitHub Pages and rebuilt on every push to `main`.
- MapLibre 3D map with `995` GRPK buildings; `972 / 995` carry real 2025 LiDAR heights.
- Optional LoD2.2 roof toggle: deck.gl `SimpleMeshLayer` decoding the `977 KB` mesh for `944` buildings; `51` uncovered buildings remain as LoD1 boxes.
- Published 3D Gaussian Splat corridors and clickable pins, synced from `config/published_scans.json` (one scan, release `scans-v0.1`).
- Optional read-only comparison layers streamed from ID Vilnius (`3d.vilnius.lt`); they are never copied into the repository.
- All third-party libraries are vendored copies in `viewer/vendor/`; deck.gl and loaders.gl load only when a roof or comparison layer is switched on.

## 7. Maintainer preview renderer (`pipeline/spz_preview.py`)

- Pure-Python SPZ v2 / v3 / v4 decoder.
- Checks that the `.spz` geometry matches the submitted `align_pts.npy` (spoof detection).
- Headless CPU renderer: `2.9 s` for 4 views plus a 2×2 contact sheet.

## Known gaps (review of 2026-12-30)

Not yet fixed, in priority order:

1. The published scan does not pass the review gate (section 4). Re-capture or re-run it, or decide to publish it explicitly as an unverified preview.
2. SPZ v4 files are decompressed through a system `zstd` fallback that is not declared in `pyproject.toml`, has no output size cap, and has no unit test.
3. Geoid correction downloads PROJ grid chunks from `cdn.proj.org` at runtime; offline runs fail, and CI passes only because `PROJ_NETWORK=ON`.
4. In the notebook, the upload step runs outside the `try/finally` that deletes raw video, so a failed upload check leaves raw files in the Colab workspace.
5. `fetch_open_data.py` writes empty parquet files and a manifest when the WFS returns no features.
6. The package installs only from a source checkout (`schemas/` and `config/` are not packaged).

## Policy notes

- **Pure `CC-BY-4.0` data boundary:** release manifests (`schemas/manifest.schema.json`, `pipeline/validate_schemas.py`) accept only `CC-BY-4.0` core 3D datasets and reject share-alike (`CC-BY-SA-4.0`), revocable, or non-3D attributions.
- **Wall IDs:** `wall_id` (`grpk:<localid>:e<sha1[:8]>`) is scoped to one `base_release`; carrying IDs across releases needs geometric edge matching and a published migration map.
- **GDPR and freedom of panorama:** YOLO masking (`ultralytics`, AGPL-3.0) before training lowers the risk but does not remove it (reflections, distant faces). Publication requires maintainer-rendered previews from the hashed `.spz`, a human privacy sign-off, and a takedown path. Lithuanian freedom-of-panorama limits need legal review before any commercial licence when protected architecture or sculpture is the main subject.
