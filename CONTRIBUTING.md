# Contributing to Open Vilnius 3D

> **Current status:** External contributor intake is **closed** until real `Lidar_DR_LT` `.laz` alignment and first maintainer phone-walk receipts are verified. You can already test the pipeline locally or on Google Colab today.

## 1. Architecture: BYO-Compute, Maintainer-Verified

Contributors run GPU reconstruction themselves using our verified Google Colab notebook ([`colab/phone_to_spz_contributor.ipynb`](colab/phone_to_spz_contributor.ipynb)) and submit only the compact compressed 3D Gaussian Splat bundle (`*_bundle.zip`). Raw street videos are **never** uploaded to GitHub or shared with maintainers.

### Verified Colab Toolchain (Tested Live on Tesla T4)
- **Runtime:** Google Colab GPU — works on free-tier **Tesla T4** (`14.6 GB VRAM`, Python `3.13.18`, Torch `2.14.1+cu130`, CUDA `13.0`) as well as **L4 / A100 / H100**.
- **Stack:** `ultralytics==8.4.265` (`yolo11m-seg.pt`), `pycolmap==4.2.1`, native mask-aware `gsplat==1.5.3` (`packed=False`), and Niantic's pure-C++ `nianticlabs/spz` (`ply_to_spz` / `spz_info`, `CoordinateSystem::UNSPECIFIED`).
- **Expected wall time (60–80 keyframes):**
  - **T4 (free tier):** ~8 min per scan once `gsplat_cuda.so` is cached (`~6 min` CPU SfM + `~1.5 min` GPU training). *First run in a fresh T4 session compiles `gsplat`'s CUDA extension once (~6–14 min, single-arch `TORCH_CUDA_ARCH_LIST` enabled).*
  - **L4 / A100:** ~2–3.5 min per scan (more vCPUs speed up `pycolmap` SfM by ~3–4×).

## 2. How to Capture a Good Street Scan

1. **Lighting:** Overcast daylight is best (avoids harsh moving shadows and blown-out facades).
2. **Motion:** Walk steadily for **60–120 seconds** at 4K or 1080p (`30 fps`), keeping the phone pointed ~30–45° toward building facades. Avoid rapid pans, walking backwards, or spinning in place.
3. **Metadata:** Leave GPS location and capture timestamp enabled in your camera app (or record the exact approximate WGS84 `lon, lat` and `YYYY-MM-DD` date manually — the notebook fails closed if missing).
4. **Stay inside the 2.1 km² pilot tile:** `EPSG:3346` `E 581800..583200, N 6061500..6063000` (`WGS84` `25.26856, 54.683285` to `25.290693, 54.69653` — Cathedral Sq, Neris riverfront, Šnipiškės, Konstitucijos pr., Lukiškės).

## 3. Privacy & GDPR Rules (Hard Gates)

- **Automatic pre-training masking:** Cell 2 runs un-letterboxed YOLO-seg (`classes=[0,1,2,3,5,7]` — people, bicycles, cars, motorcycles, buses, trucks) with 15 px dilation, excludes masked regions from COLMAP SfM (`reader_opts.mask_path`), burns neutral grey into working frames, and applies a **true per-pixel loss mask** (`torch.abs(pred - gt) * msk`) during `gsplat` training so moving people and vehicles contribute zero gradient.
- **Guaranteed raw cleanup:** Uploaded raw videos and working frames are deleted inside a `try/finally` block even if a Colab run fails mid-way.
- **Zero contributor preview images:** Never attach raw photos or contributor-rendered preview screenshots to a scan bundle. The maintainer pipeline (`pipeline/review_scan.py`) decodes the hashed `.spz` directly, verifies `.spz` geometry matches `align_pts.npy`, and renders headless maintainer preview PNGs from the `.spz` for human GDPR sign-off.
- **Takedown:** Any scan containing an identifiable face, license plate, or private interior will be rejected or removed upon request via a GitHub issue.

## 4. Licensing & Allowed Sources

- **Your own original captures only:** Submit scans reconstructed only from videos/photos you personally recorded (or explicitly verified open-licensed footage compatible with `CC0-1.0` / `CC-BY-4.0`).
- **Strictly prohibited sources:**
  - **Google Street View / Google Earth / Google Maps:** Prohibited under Google Maps Platform Terms of Service (§3.2.3).
  - **YouTube videos:** Prohibited under YouTube Terms of Service unless you own the original footage or hold an explicit compatible license and download permission.
  - **Stock clips (e.g. Pexels / Pixabay):** Local technical testing only — never submit or commit stock-derived `.spz` assets.
- **Share-alike isolation:** Panoramax-derived facade metadata (`CC-BY-SA-4.0`) must remain isolated in separate files from `CC0-1.0` / `CC-BY-4.0` releases.
- **Lithuanian Freedom of Panorama:** Avoid making protected contemporary architecture or sculptures the sole commercial subject when publishing under `CC0-1.0` / `CC-BY-4.0`.

## 5. Bundle Format & What Never Goes Into Git

A valid `*_bundle.zip` contains five files (no images, no videos):
1. `<scan_id>.spz` — Niantic SPZ (`<= 20 MB`), matching `asset_sha256` in `submission_draft.json`.
2. `align_pts.npy` — unnormalized (horizon-leveled) COLMAP 3D sparse points (`float32`, finite).
3. `camera_centers.npy` — unnormalized (horizon-leveled) COLMAP camera centers (`float32`, finite).
4. `sparse_cams.json` — leveled COLMAP camera intrinsics and poses (`w2c_3x4`, `center_xyz`, `forward_xyz`, `down_xyz`) for downstream viewers/tools.
5. `submission_draft.json` — valid against [`schemas/submission_draft.schema.json`](schemas/submission_draft.schema.json) (must **never** include `qa_audit` or `human_privacy_signoff`).

**Never commit to Git:**
- `data/raw/`, `data/parquet/`, `data/review_out/`, `viewer/data/`
- Raw `.mp4`/`.mov` videos, `.laz`/`.las` LiDAR sheets, `.spz`/`.ply`/`.glb` binaries, or personal `geoportal.lt` download links.

## 6. Local Development & Verification

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"

# Run full unit, schema, geoid, Sim(3), and SPZ preview tests
.venv/bin/pytest -v

# Fetch live unauthenticated Vilnius open-data GeoParquet layers
.venv/bin/python -m pipeline.fetch_open_data --config config/pilot_tile.json --out data/parquet

# Validate schemas & manifest
.venv/bin/python -m pipeline.validate_schemas --all-examples --manifest data/parquet/manifest.json

# Export GeoJSON overlays & launch the local 3D MapLibre + SparkJS .spz viewer
.venv/bin/python -m pipeline.export_viewer_data
.venv/bin/python -m pipeline.serve_viewer --port 8787
```
