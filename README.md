# Open Vilnius 3D (2.1 km² Pilot)

**Live Demo (GitHub Pages):** https://thespy.github.io/open-vilnius-3d/ *(static MapLibre 3D pilot built automatically from live Vilnius open data + client-side SparkJS `.spz` drop viewer at [`spz.html`](https://thespy.github.io/open-vilnius-3d/spz.html))*

An open-source pilot for central Vilnius (`EPSG:3346`: `E 581800..583200, N 6061500..6063000` — Cathedral Sq, Neris riverfront, wooden Šnipiškės, Konstitucijos pr.) separating **open, AI-queryable urban datasets** from **contributor-processed street-level 3D Gaussian Splat scans**.

## Implementation Status (Honest Boundaries)

| Component | Status | Notes |
| :--- | :--- | :--- |
| **Open-data GeoParquet fetcher** (`pipeline/fetch_open_data.py`) | **Built & live-verified** | Pulls 2D GRPK building footprints, RC uses, LTSA CC BY 4.0 GTFS stops (`visimarsrutai.lt/gtfs/VilniausM.zip`), and segregated `CC-BY-SA-4.0` Panoramax companion metadata into GeoParquet 1.1 + SHA-256 manifest. |
| **Real `Lidar_DR_LT` height enrichment & LoD2.2 roofs** (`pipeline/enrich_lidar_heights.py`, `pipeline/build_lod2.py`) | **Built & verified locally on 2025 Vilnius LiDAR** | Selectively streams only the 6 pilot 1 km² `.laz` sheets via HTTP Range (`2.14 GB` vs `9.30 GB`), enriches **972 / 995 (97.7%)** GRPK buildings with real LAS07 heights (`median 13.29 m`, `max 123.36 m` Europa Tower), and reconstructs **944 / 995** CityJSON 2.0 LoD2.2 buildings (`888` slanted, `42` horizontal, `14` multiple-horizontal roofs; `0` LoD1.2 mesh fallbacks, `51` uncovered buildings rendered via LoD1 fallback) via native `roofer 1.0.0` (`2m24s` local, `0.269 m` roofer fit residual median vs `1.542 m` flat LoD1.2), packed into `977 KB` CC-BY-4.0 [`data/derived/vilnius_lod2_2025.ovl2`](data/derived/vilnius_lod2_2025.ovl2). |
| **JSON Schemas & validator** (`schemas/`, `pipeline/validate_schemas.py`) | **Built & unit-tested** | Draft 2020-12 with real `date`/`date-time`/`uri` format checks, strict JSON (`NaN`/`Inf` rejected), mandatory GDPR + human sign-off on merged scans. |
| **Geoid-corrected ECEF & Sim(3) ICP gate** (`pipeline/review_scan.py`) | **Simulated-scan tested on real 2025 `Lidar_DR_LT`** | Chunk-streamed for 55M-point 2025 RIEGL tiles; tested against real Konstitucijos pr. 2025 `Lidar_DR_LT` + GRPK walls using a simulated street-walk point cloud sampled from that block (`0.42x` scale, 3D tilt, `0.04 m` noise, `8.3 m` GPS offset): **true 3D RMSE `0.97 m`**, **scale error `1.0%`**, gate residuals `0.28 m` ICP RMSE / `0.52 m` p90 / `97.3%` ground / `96.3%` facade fitness; cleanly rejects Cathedral Sq misplacement and elevated drone clips. **Not yet run on a real street-level phone walk.** |
| **Contributor Colab notebook** (`colab/phone_to_spz_contributor.ipynb`) | **v1.2 verified on T4; L4 real-phone fixes ported (v1.3 re-run pending)** | v1.2 verified on Colab T4 (Python `3.13.18` + Torch `2.14.1+cu130`, `pycolmap 4.2.1`, mask-aware `gsplat 1.5.3` with `packed=False`, pure-C++ `nianticlabs/spz` `ply_to_spz`) on a 4K Lukiškės drill: `60/60` frames, `241,022` Gaussians, `23.64 dB` mean masked PSNR, `4.09 MB` `.spz` (`82.6 s` training / `8.0 min` cached total; `848 s` one-time CUDA JIT compile). Real Pixel 11 Pro 4K HLG HDR Kareivių g. drill verified on Colab L4 (`zscale`+`hable` HDR→BT.709 SDR, `SIMPLE_PINHOLE` + `match_exhaustive`, `p95` `scene_scale`, exponential `means` LR decay): `100/100` frames, `432,747` pre-export-pruning Gaussians, `23.85 dB` pre-prune mean masked PSNR, `7.12 MB` SPZ v4 (`139.2 s` training). v1.3 ports these fixes into the standalone contributor notebook alongside auto `GPU_PRESET` (`t4_fast` / `l4_a100_hq`), rigid `SO(3)` horizon leveling, and large-floater pruning (unit-tested and smoke-tested on the Kareivių g. SPZ; fresh end-to-end Colab T4/L4 re-run of ported v1.3 pending). |
| **3D Pilot Viewer + Open LoD2.2 + `.spz` + Optional Live I3S** (`viewer/index.html`, `viewer/spz.html`, `pipeline/serve_viewer.py`) | **Built & verified locally; main viewer + LoD2.2 live-verified on GitHub Pages** | MapLibre GL JS 3D viewer (`995` GRPK buildings with `972 / 995` real 2025 `Lidar_DR_LT` heights via [`data/derived/lidar_heights_2025.csv`](data/derived/lidar_heights_2025.csv)), optional **Open LoD2.2 Roofs (`roofer`)** toggle (`deck.gl` `SimpleMeshLayer` decoding `977 KB` CC-BY-4.0 `vilnius_lod2_2025.ovl2` for `944` reconstructed buildings + `51` uncovered LoD1 fallback; live-verified on GitHub Pages at `b3d78a8` with Europa Tower `123.36 m` popup), `34` GTFS stops, live transit GPS on localhost, `152` Panoramax photos, Žaliasis tiltas proposal, optional read-only ID Vilnius I3S layers, and Three.js / SparkJS `/spz.html`. |
| **Maintainer headless `.spz` decoder & preview renderer** (`pipeline/spz_preview.py`, `pipeline/review_scan.py`) | **Built & verified on real SPZ v4** | Pure-Python SPZ v2/v3/v4 decoder + `.spz`-vs-`align_pts.npy` spoof check + headless CPU multi-angle preview PNG renderer (`2.9 s` for 4 views + 2×2 sheet). |
| **First real street-walk `.spz` & contributor intake** | **Pending 60 s phone walk** | One steady eye-level downtown phone walk + human GDPR sign-off remain before opening external contributor intake. |

## Quickstart

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"

# 1. Run unit & synthetic Sim(3) tests (works on a clean clone without live data)
.venv/bin/pytest -v

# 2. Fetch live unauthenticated Vilnius pilot datasets -> DuckDB-ready GeoParquet
.venv/bin/python -m pipeline.fetch_open_data --config config/pilot_tile.json --out data/parquet

# 3. Optional (after free geoportal.lt Lidar_DR_LT order for sheet 76/32):
#    install .[lidar], stream only the 6 pilot 1 km² .laz sheets, and extract real LAS07 heights
uv pip install --python .venv/bin/python -e ".[lidar]"
.venv/bin/python -m pipeline.enrich_lidar_heights --index-zip ~/Downloads/LIDAR_DRLT_*.zip

# 4. Validate JSON Schemas & generated manifest
.venv/bin/python -m pipeline.validate_schemas --all-examples --manifest data/parquet/manifest.json
```

## Licensing, Privacy & Contributing

- **Code license:** MIT ([`LICENSE`](LICENSE)). Contributed scan data carries explicit per-scan licenses (`CC0-1.0` / `CC-BY-4.0`); see [`CONTRIBUTING.md`](CONTRIBUTING.md) for the full Colab T4/L4 workflow, capture rules, and PR bundle checklist.
- **Core open-data attributions (`CC-BY-4.0`):**
  - **Airborne LiDAR (`Lidar_DR_LT` 2025, derived heights & LoD2.2 mesh):** `© Nacionalinė žemės tarnyba prie Aplinkos ministerijos, 2025` (Minister of Environment Order Nr. D1-395 Art. 20 (CC BY 4.0), Art. 21 (full graphic/print displays must also include the official NŽT logo — government logo binaries are not bundled in this MIT repository), and Art. 22 (logo-free textual form used in compact HUD / text-only / JSON manifest surfaces), and Order Nr. D1-261 Item 14.1; via [geoportal.lt](https://www.geoportal.lt/); details in [`data/derived/ATTRIBUTION.md`](data/derived/ATTRIBUTION.md)).
  - **GRPK building footprints (`bu:BU.Building_polygon`):** `© Lietuvos Respublikos aplinkos ministerija` / VšĮ Statybos sektoriaus vystymo agentūra (SSVA) via [geoportal.lt](https://www.geoportal.lt/), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) *(combined credit per project attribution policy reflecting `geoportal.lt/stac/collections` licensor and producer roles)*.
  - **Registry Centre building points (`bu:BU.Building_point`):** VĮ Registrų centras via [inspire-geoportal.lt](https://www.inspire-geoportal.lt/), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
  - **Static Vilnius GTFS transit stops (`transit_stops.parquet`):** Lietuvos transporto saugos administracija (LTSA) / [visimarsrutai.lt](https://www.visimarsrutai.lt/gtfs/VilniausM.zip) ([`data.gov.lt/datasets/1929/`](https://data.gov.lt/datasets/1929/)), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). *(Optional live bus/trolleybus GPS from `stops.lt/vilnius/gps_full.txt` via `pipeline/serve_viewer.py` is a local live-fetch proxy, 5s memory cache; never persisted or included in release artifacts.)*
- **Share-alike isolation (`CC-BY-SA-4.0`):** Panoramax street-level imagery metadata (`panoramax_images.parquet`) is `CC-BY-SA-4.0` and is strictly segregated from `CC-BY-4.0` core `attributions`/`artifacts` in `manifest.json` (`companion_attributions` / `companion_artifacts`, enforced by `schemas/manifest.schema.json` and `pipeline/validate_schemas.py`; legacy pre-PR local manifests must be regenerated via `pipeline.fetch_open_data` because `artifacts[].license` is now required under `schema_version` `1.0.0`). Keep CC-BY-SA facade outputs in separate files from `CC-BY-4.0` / `CC0-1.0` releases.
- **GDPR & Freedom of Panorama:** Pre-training YOLO masking (`ultralytics`, AGPL-3.0) reduces risk but does not guarantee GDPR compliance (reflections, distant faces). External publication requires maintainer-rendered previews from the hashed `.spz`, human privacy sign-off, a takedown path, and legal review of Lithuanian freedom-of-panorama limits for commercial licenses (`CC-BY-4.0` / `CC0-1.0`) when protected architecture/sculptures are the main subject.
- **Wall IDs:** `wall_id` (`grpk:<localid>:e<sha1[:8]>`) is scoped to `base_release`; cross-release persistence requires geometric edge matching and a published migration map.

## Next Milestone (Maintainer Proof-of-Concept Before Opening to Contributors)

1. Log into free [geoportal.lt](https://www.geoportal.lt/geoportal/), search **`Lidar_DR_LT`**, and download the **6 one-km² M 1:2000 `.laz` sheets** covering `E 581000..584000, N 6061000..6063000` into `data/raw/lidar/` *(never commit personal download URLs)*.
2. Install optional LiDAR + VLM extras: `uv pip install --python .venv/bin/python -e ".[lidar,ai-review]"`.
3. Run `colab/phone_to_spz_contributor.ipynb` on 1–3 of your own Vilnius street walks and verify `review_scan.py` accepts an accurately located walk and rejects a deliberately misplaced one.
