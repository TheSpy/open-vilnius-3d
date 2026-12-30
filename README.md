# Open Vilnius 3D

**Live demo: <https://thespy.github.io/open-vilnius-3d/>** — a 3D map of a 2.1 km² tile of central Vilnius (Cathedral Square, the Neris riverfront, wooden Šnipiškės, Konstitucijos pr.) built automatically from open data, plus a browser viewer for street-level 3D Gaussian Splat scans.

![Open Vilnius 3D pilot viewer: buildings with real LiDAR heights, reconstructed pitched roofs, and a published 3D Gaussian Splat street corridor](docs/img/viewer-pilot.png)

## What it is

The project keeps two kinds of 3D data separate:

- **Open city base (CC BY 4.0).** Building footprints from the national registry, raised to their real heights from the 2025 national airborne LiDAR survey, with optional reconstructed pitched roofs and an optional side-by-side view of the city's own 3D model. Lithuanian geoportals are the source; the data is fetched, validated, and published as GeoParquet and viewer layers.
- **Street-level 3D Gaussian Splat scans (CC BY 4.0).** Contributors record a phone walk, reconstruct it on their own computer or a free Google Colab GPU with the project notebook, and submit a small `.spz` file. A maintainer pipeline checks each scan against the LiDAR base before it is published. Raw video is excluded from scan submissions. Contributors using Google Colab upload their footage to a hosted runtime and should verify its removal after processing, particularly following an interrupted upload.

## Status (30 December 2026)

| Part | State |
| :--- | :--- |
| Open-data fetcher, schema validator, map viewer | **Working.** The viewer is rebuilt and deployed on every push to `main` from freshly fetched footprints plus the committed LiDAR building heights and pitched-roof mesh (see below). |
| LiDAR building heights and pitched-roof reconstruction | **Done once; results committed** in `data/derived/`. They are not rebuilt on every push. |
| Contributor notebook (`colab/phone_to_spz_contributor.ipynb`) | **v1.3.** Earlier versions ran end to end on Colab T4 and L4 GPUs. v1.3 is unit-tested; a fresh end-to-end Colab run is still pending. |
| Scan review gate (`pipeline/review_scan.py`) | **Runs on real scans. The one published scan does not pass it yet** (see below). |
| External contributor intake | **Closed** until the first scan passes the review gate. |

The published scan (`vilnius_vilniaus_g_pixel_v13`, Vilniaus g.) is a preview. Its review report is on hold: the alignment error against the LiDAR base is `0.41 m` where the limit is `0.35 m`, and the reconstruction looks about half the real size. It should not be treated as a correctly scaled model.

Measured numbers, thresholds, and the full verification record are in [`docs/pipeline-metrics.md`](docs/pipeline-metrics.md).

## Quickstart

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"

# Unit tests, including the offline check of the vendored viewer libraries (works on a clean clone)
.venv/bin/pytest -v
.venv/bin/python -m pipeline.vendor_viewer_assets --check

# Fetch the live Vilnius open-data layers into GeoParquet
.venv/bin/python -m pipeline.fetch_open_data --config config/pilot_tile.json --out data/parquet
.venv/bin/python -m pipeline.validate_schemas --all-examples --manifest data/parquet/manifest.json

# Serve the same 3D map and scan viewer locally
.venv/bin/python -m pipeline.export_viewer_data \
  --parquet-dir data/parquet --out viewer/data --config config/pilot_tile.json \
  --heights-csv data/derived/lidar_heights_2025.csv --lod2-mesh data/derived/vilnius_lod2_2025.ovl2 \
  --manifest-in data/parquet/manifest.json
.venv/bin/python -m pipeline.sync_published_scans --catalog config/published_scans.json --out viewer/data/scans
.venv/bin/python -m pipeline.serve_viewer --port 8787
```

LiDAR building heights and the roof mesh are committed derived files in `data/derived/`; the Pages deploy reuses them and only re-fetches building footprints and building uses. Rebuilding them needs the optional `.[lidar]` extra and six free `.laz` sheets ordered from [geoportal.lt](https://www.geoportal.lt/); the commands are in [`docs/pipeline-metrics.md`](docs/pipeline-metrics.md#rebuilding-the-lidar-products), and capture rules for new scans are in `CONTRIBUTING.md`.

## Licensing

- **Code: MIT** (`LICENSE`) for the original project material: the Python pipeline, schemas, notebook, and viewer code. The third-party libraries in `viewer/vendor/` keep their own upstream licenses (MIT or BSD-3-Clause); see `viewer/vendor/manifest.json` and the license file inside each library directory.
- **Data is not covered by the MIT license.** Geospatial datasets and contributed 3D scans carry their own licenses and are credited in every manifest and scan record. The open-data layers are all [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/):
  - Airborne LiDAR `Lidar_DR_LT` (2025), the derived building heights, and the reconstructed roofs: © Nacionalinė žemės tarnyba prie Aplinkos ministerijos, 2025, via [geoportal.lt](https://www.geoportal.lt/), under Minister of Environment Order Nr. D1-395. This repository uses the order's text-only attribution form; full graphic or print displays must also show the official NŽT logo, which is not bundled here.
  - GRPK building footprints: © Lietuvos Respublikos aplinkos ministerija / SSVA, via [geoportal.lt](https://www.geoportal.lt/).
  - Registry Centre building points: VĮ Registrų centras, via [inspire-geoportal.lt](https://www.inspire-geoportal.lt/).
  - Published contributor scans: each scan record in `config/published_scans.json` states its own license (`CC BY 4.0` or `CC0-1.0`); the currently published scan is CC BY 4.0.
- Full attributions and how each derived product was made: [`data/derived/ATTRIBUTION.md`](data/derived/ATTRIBUTION.md).
- Release manifests accept only CC BY 4.0 sources for the core 3D datasets. Share-alike, revocable, or non-3D sources are rejected.

## Privacy

Street scans can contain people, faces, and licence plates. The notebook masks people and vehicles before training, but that does not guarantee GDPR compliance. A scan is published only after a maintainer checks rendered previews of the exact file that gets published. Any published scan is removed on request — open a GitHub issue.

## Contributing

Capture rules, the Colab workflow, the bundle format, and which sources are allowed are in [`CONTRIBUTING.md`](CONTRIBUTING.md).
