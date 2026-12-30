#!/usr/bin/env python3
"""Download pilot Lidar_DR_LT LAZ sheets from a geoportal.lt index zip and enrich buildings.parquet with real heights.

Security & privacy:
  - Personal geoportal.lt download URLs live only inside the local (gitignored) index zip;
    never write raw download URLs into tracked repo files or manifests.
  - Streams each .laz sheet in memory-bounded chunks using laspy[lazrs].
  - Computes exact polygon-contained building roof elevations (ASPRS class 6) minus
    local ground DEM elevation (ASPRS class 2) in LAS07 meters.
  - Updates data/parquet/manifest.json SHA-256 hashes so review_scan.py verification stays intact.

Usage:
  # 1) Fetch only the 6 pilot-tile .laz sheets from a downloaded geoportal.lt shapefile index zip
  python3 -m pipeline.enrich_lidar_heights --index-zip ~/Downloads/order.zip --lidar-dir data/raw/lidar

  # 2) Enrich buildings.parquet from local data/raw/lidar/*.laz and update manifest.json
  python3 -m pipeline.enrich_lidar_heights --lidar-dir data/raw/lidar --parquet-dir data/parquet
"""
from __future__ import annotations

import argparse
import csv
import io
import ipaddress
import json
import math
import os
import re
import socket
import struct
import time
import urllib.parse
import urllib.request
import zipfile
import zlib
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
from scipy.spatial import cKDTree
from shapely import contains_xy, from_wkb

from pipeline.geo import write_geoparquet
from pipeline.validate_schemas import strict_json_loads, validate_json_file

ROOT = Path(__file__).resolve().parent.parent
ASPRS_GROUND = 2
ASPRS_BUILDING = 6
USER_AGENT = "open-vilnius-3d/0.2 (+https://github.com/TheSpy/open-vilnius-3d)"
SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")
LIDAR_RAW_ATTRIBUTION = {
    "dataset": "Lidar_DR_LT Airborne Laser Scanning Point Cloud (2025)",
    "provider": "© Nacionalinė žemės tarnyba prie Aplinkos ministerijos, 2025 (via geoportal.lt)",
    "license": "CC-BY-4.0",
    "version_date": "2025",
}


# ─────────────────────────── 1. Pure-Python ESRI Shapefile (.shp/.dbf) index reader ───────────────────────────
def _read_dbf_records(raw: bytes) -> list[dict[str, str]]:
    """Parse an ESRI .dbf table without external shapefile libraries."""
    if len(raw) < 33:
        raise ValueError("Truncated DBF file.")
    num_records = struct.unpack_from("<I", raw, 4)[0]
    header_len = struct.unpack_from("<H", raw, 8)[0]
    record_len = struct.unpack_from("<H", raw, 10)[0]

    fields: list[tuple[str, int]] = []
    pos = 32
    while pos < header_len and raw[pos] != 0x0D:
        desc = raw[pos : pos + 32]
        if len(desc) < 32:
            break
        name_raw = desc[:11].split(b"\x00", 1)[0]
        name = name_raw.decode("ascii", errors="ignore").strip()
        flen = desc[16]
        fields.append((name, flen))
        pos += 32

    records: list[dict[str, str]] = []
    offset = header_len
    for _ in range(num_records):
        if offset + record_len > len(raw):
            break
        rec_bytes = raw[offset : offset + record_len]
        offset += record_len
        if rec_bytes[0:1] == b"*":  # deleted DBF row
            records.append({"__deleted__": "1"})
            continue
        cur = 1
        row: dict[str, str] = {}
        for fname, flen in fields:
            cell = rec_bytes[cur : cur + flen]
            cur += flen
            try:
                val = cell.decode("utf-8").strip()
            except UnicodeDecodeError:
                val = cell.decode("cp1257", errors="replace").strip()
            row[fname] = val
        records.append(row)
    return records


def _read_shp_bboxes(raw: bytes) -> list[tuple[float, float, float, float] | None]:
    """Read per-record 2D bounding boxes from an ESRI .shp file."""
    if len(raw) < 100 or struct.unpack_from(">I", raw, 0)[0] != 9994:
        raise ValueError("Invalid ESRI .shp header.")
    bboxes: list[tuple[float, float, float, float] | None] = []
    offset = 100
    while offset + 8 <= len(raw):
        _rec_no, content_words = struct.unpack_from(">II", raw, offset)
        offset += 8
        content_len = content_words * 2
        if offset + content_len > len(raw):
            break
        shape_type = struct.unpack_from("<I", raw, offset)[0]
        if shape_type in (3, 5, 8, 13, 15, 18, 23, 25, 28, 31) and content_len >= 36:
            xmin, ymin, xmax, ymax = struct.unpack_from("<4d", raw, offset + 4)
            bboxes.append((float(xmin), float(ymin), float(xmax), float(ymax)))
        elif shape_type in (1, 11, 21) and content_len >= 20:
            x, y = struct.unpack_from("<2d", raw, offset + 4)
            bboxes.append((float(x), float(y), float(x), float(y)))
        else:
            bboxes.append(None)
        offset += content_len
    return bboxes


def parse_geoportal_lidar_index_zip(
    index_zip: Path,
    bbox_epsg3346_en: list[float],
) -> list[dict[str, Any]]:
    """Extract only Lidar_DR_LT tiles overlapping bbox_epsg3346_en from a geoportal.lt index .zip.

    Handles both flat zips (`*.shp` + `*.dbf`) and nested zip-inside-zip exports.
    Strict interior overlap (`xmax > ex0 and xmin < ex1 and ymax > ey0 and ymin < ey1`)
    avoids fetching adjacent boundary-touching tiles.
    """
    ex0, ey0, ex1, ey1 = (float(v) for v in bbox_epsg3346_en)

    def _collect_shp_dbf(zf: zipfile.ZipFile) -> list[tuple[str, bytes, bytes]]:
        by_stem: dict[str, dict[str, bytes]] = {}
        nested_zips: list[bytes] = []
        for info in zf.infolist():
            if info.is_dir():
                continue
            low = info.filename.lower()
            if low.endswith(".zip"):
                nested_zips.append(zf.read(info))
            elif low.endswith(".shp") or low.endswith(".dbf"):
                stem = info.filename[:-4]
                ext = low[-4:]
                by_stem.setdefault(stem, {})[ext] = zf.read(info)
        pairs = [
            (stem, parts[".shp"], parts[".dbf"])
            for stem, parts in sorted(by_stem.items())
            if ".shp" in parts and ".dbf" in parts
        ]
        for nz in nested_zips:
            with zipfile.ZipFile(io.BytesIO(nz)) as inner:
                pairs.extend(_collect_shp_dbf(inner))
        return pairs

    with zipfile.ZipFile(index_zip) as zf:
        pairs = _collect_shp_dbf(zf)
    if not pairs:
        raise ValueError(f"No .shp/.dbf pairs found inside {index_zip}")

    matches: list[dict[str, Any]] = []
    seen_urls: set[str] = set()
    for stem, shp_bytes, dbf_bytes in pairs:
        bboxes = _read_shp_bboxes(shp_bytes)
        records = _read_dbf_records(dbf_bytes)
        if len(bboxes) != len(records):
            raise ValueError(f"Shapefile/DBF record count mismatch in {stem}: {len(bboxes)} != {len(records)}")
        for bbox, rec in zip(bboxes, records):
            if bbox is None or rec.get("__deleted__"):
                continue
            xmin, ymin, xmax, ymax = bbox
            if not (xmax > ex0 and xmin < ex1 and ymax > ey0 and ymin < ey1):
                continue
            url = None
            for val in rec.values():
                if isinstance(val, str) and (val.startswith("https://") or val.startswith("http://")):
                    url = val.strip()
                    break
            if not url or url in seen_urls:
                continue
            seen_urls.add(url)
            parsed = urllib.parse.urlparse(url)
            raw_name = Path(urllib.parse.unquote(parsed.path)).name
            is_zip_bundle = raw_name.lower().endswith(".zip")
            if not is_zip_bundle and not raw_name.lower().endswith((".laz", ".las")):
                sheet_hint = (
                    rec.get("INDEKSAS")
                    or rec.get("LAPAS")
                    or rec.get("KODAS")
                    or rec.get("PAVAD")
                    or rec.get("NAME")
                    or f"{int(round(xmin / 1000))}_{int(round(ymin / 1000))}"
                )
                raw_name = f"{sheet_hint}.laz"
            safe_name = SAFE_NAME_RE.sub("_", raw_name).lstrip(".")
            if not is_zip_bundle and not safe_name.lower().endswith((".laz", ".las")):
                safe_name += ".laz"
            matches.append(
                {
                    "filename": safe_name,
                    "url": url,
                    "is_zip_bundle": is_zip_bundle,
                    "bbox_epsg3346": [round(xmin, 2), round(ymin, 2), round(xmax, 2), round(ymax, 2)],
                    "attributes": {k: v for k, v in rec.items() if not v.startswith(("http://", "https://"))},
                }
            )
    return matches


def parse_zip64_central_directory(tail: bytes, total_size: int) -> list[dict[str, Any]]:
    """Parse ZIP / ZIP64 Central Directory entries from the trailing bytes of an archive."""
    tail_start = total_size - len(tail)
    eocd_pos = tail.rfind(b"PK\x05\x06")
    if eocd_pos < 0:
        raise ValueError("ZIP EOCD signature not found in archive tail.")
    z64_loc = tail.rfind(b"PK\x06\x07")
    if z64_loc >= 0:
        _, z64_eocd_off, _ = struct.unpack_from("<IQI", tail, z64_loc + 4)
        z64_rel = z64_eocd_off - tail_start
        if z64_rel < 0 or tail[z64_rel : z64_rel + 4] != b"PK\x06\x06":
            raise ValueError("ZIP64 EOCD falls outside fetched tail buffer.")
        cd_entries = struct.unpack_from("<Q", tail, z64_rel + 32)[0]
        cd_off = struct.unpack_from("<Q", tail, z64_rel + 48)[0]
    else:
        cd_entries, _cd_size, cd_off = struct.unpack_from("<HII", tail, eocd_pos + 10)

    pos = cd_off - tail_start
    if pos < 0:
        raise ValueError("ZIP Central Directory starts before fetched tail buffer.")

    out: list[dict[str, Any]] = []
    for _ in range(cd_entries):
        if tail[pos : pos + 4] != b"PK\x01\x02":
            raise ValueError(f"Corrupt ZIP Central Directory entry at tail offset {pos}")
        comp_method = struct.unpack_from("<H", tail, pos + 10)[0]
        crc32 = struct.unpack_from("<I", tail, pos + 16)[0]
        comp_sz, uncomp_sz = struct.unpack_from("<II", tail, pos + 20)
        fname_len, extra_len, comm_len = struct.unpack_from("<HHH", tail, pos + 28)
        lh_off = struct.unpack_from("<I", tail, pos + 42)[0]
        fname = tail[pos + 46 : pos + 46 + fname_len].decode("utf-8", errors="replace")
        extra = tail[pos + 46 + fname_len : pos + 46 + fname_len + extra_len]
        ep = 0
        while ep + 4 <= len(extra):
            eid, esz = struct.unpack_from("<HH", extra, ep)
            ep += 4
            if eid == 0x0001:
                eoff = 0
                if uncomp_sz == 0xFFFFFFFF and eoff + 8 <= esz:
                    uncomp_sz = struct.unpack_from("<Q", extra, ep + eoff)[0]
                    eoff += 8
                if comp_sz == 0xFFFFFFFF and eoff + 8 <= esz:
                    comp_sz = struct.unpack_from("<Q", extra, ep + eoff)[0]
                    eoff += 8
                if lh_off == 0xFFFFFFFF and eoff + 8 <= esz:
                    lh_off = struct.unpack_from("<Q", extra, ep + eoff)[0]
                    eoff += 8
            ep += esz
        out.append(
            {
                "name": fname,
                "compress_type": comp_method,
                "crc32": crc32,
                "compress_size": comp_sz,
                "file_size": uncomp_sz,
                "header_offset": lh_off,
            }
        )
        pos += 46 + fname_len + extra_len + comm_len
    return out


def select_m1_2000_subtiles(
    entries: list[dict[str, Any]],
    sheet_bbox_3346: list[float],
    target_bbox_3346: list[float],
) -> list[dict[str, Any]]:
    """Select only the overlapping 1 km² sub-tiles (`*-01.laz`..`*-25.laz`) from a 5×5 km M 1:10,000 sheet.

    Lithuanian M 1:10,000 sheets (5 km × 5 km) number 1 km² sub-tiles 01..25 top-to-bottom,
    left-to-right (row 0 = northernmost 1 km strip, col 0 = westernmost 1 km strip).
    """
    sx0, sy0, sx1, sy1 = (float(v) for v in sheet_bbox_3346)
    ex0, ey0, ex1, ey1 = (float(v) for v in target_bbox_3346)
    if abs((sx1 - sx0) - 5000.0) > 10.0 or abs((sy1 - sy0) - 5000.0) > 10.0:
        return [e for e in entries if e["name"].lower().endswith((".laz", ".las"))]

    selected: list[dict[str, Any]] = []
    for e in entries:
        low = e["name"].lower()
        if not low.endswith((".laz", ".las")):
            continue
        m = re.search(r"-(\d{2})\.(laz|las)$", low)
        if not m:
            selected.append(e)
            continue
        idx = int(m.group(1))
        if not (1 <= idx <= 25):
            selected.append(e)
            continue
        row = (idx - 1) // 5  # 0 = north (sy1 - 1000 .. sy1)
        col = (idx - 1) % 5   # 0 = west  (sx0 .. sx0 + 1000)
        tx0 = sx0 + col * 1000.0
        tx1 = tx0 + 1000.0
        ty1 = sy1 - row * 1000.0
        ty0 = ty1 - 1000.0
        if tx1 > ex0 and tx0 < ex1 and ty1 > ey0 and ty0 < ey1:
            selected.append({**e, "subtile_bbox_3346": [tx0, ty0, tx1, ty1]})
    return selected


def _http_range_bytes(url: str, start: int, end: int, timeout: int = 30) -> bytes:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": USER_AGENT, "Range": f"bytes={start}-{end}"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        if resp.status != 206:
            raise RuntimeError(f"Expected HTTP 206 Partial Content for range request, got {resp.status}")
        return resp.read()


def _has_lasf_magic(path: Path) -> bool:
    try:
        with path.open("rb") as f:
            return f.read(4) == b"LASF"
    except OSError:
        return False


def _download_zip_subtiles_via_range(
    tile: dict[str, Any],
    target_bbox_3346: list[float],
    lidar_dir: Path,
    timeout: int = 300,
) -> list[Path]:
    """Stream only overlapping 1 km² .laz entries from a remote M 1:10,000 ZIP64 bundle via HTTP Range."""
    url = tile["url"]
    _validate_public_http_url(url)
    head_req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(head_req, timeout=20) as resp:
        total_size = int(resp.headers["Content-Length"])
    tail_len = min(total_size, 65536)
    tail = _http_range_bytes(url, total_size - tail_len, total_size - 1, timeout=30)
    entries = parse_zip64_central_directory(tail, total_size)
    chosen = select_m1_2000_subtiles(entries, tile["bbox_epsg3346"], target_bbox_3346)

    downloaded: list[Path] = []
    for i, e in enumerate(chosen, 1):
        safe_name = SAFE_NAME_RE.sub("_", Path(e["name"]).name).lstrip(".")
        dest = (lidar_dir / safe_name).resolve()
        if dest.parent != lidar_dir.resolve():
            raise ValueError(f"Unsafe zip member filename: {e['name']!r}")
        if dest.exists() and dest.stat().st_size == e["file_size"] and _has_lasf_magic(dest):
            print(f"[{i}/{len(chosen)}] Reusing existing {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)", flush=True)
            downloaded.append(dest)
            continue

        lh_off = e["header_offset"]
        lfh = _http_range_bytes(url, lh_off, lh_off + 255, timeout=30)
        if lfh[:4] != b"PK\x03\x04":
            raise ValueError(f"Invalid ZIP local file header for {e['name']}")
        fn_len, ex_len = struct.unpack_from("<HH", lfh, 26)
        data_start = lh_off + 30 + fn_len + ex_len
        data_end = data_start + e["compress_size"] - 1

        req = urllib.request.Request(
            url,
            headers={"User-Agent": USER_AGENT, "Range": f"bytes={data_start}-{data_end}"},
        )
        part = dest.with_suffix(dest.suffix + ".part")
        decomp = zlib.decompressobj(-15) if e["compress_type"] == 8 else None
        crc = 0
        written = 0
        magic = b""
        with urllib.request.urlopen(req, timeout=timeout) as resp, part.open("wb") as out:
            if resp.status != 206:
                raise RuntimeError(f"Expected HTTP 206 for {dest.name}, got {resp.status}")
            while True:
                buf = resp.read(1 << 20)
                if not buf:
                    break
                chunk = decomp.decompress(buf) if decomp else buf
                if chunk:
                    if len(magic) < 4:
                        magic += chunk[: 4 - len(magic)]
                    out.write(chunk)
                    crc = zlib.crc32(chunk, crc)
                    written += len(chunk)
            if decomp:
                rem = decomp.flush()
                if rem:
                    out.write(rem)
                    crc = zlib.crc32(rem, crc)
                    written += len(rem)
        crc &= 0xFFFFFFFF
        if written != e["file_size"] or crc != e["crc32"] or magic != b"LASF":
            part.unlink(missing_ok=True)
            raise ValueError(
                f"Integrity check failed for {dest.name}: bytes {written}/{e['file_size']}, crc {crc:#x}/{e['crc32']:#x}"
            )
        os.replace(part, dest)
        print(f"[{i}/{len(chosen)}] Downloaded {dest.name} ({written / 1e6:.1f} MB, CRC32 OK)", flush=True)
        downloaded.append(dest)
        time.sleep(0.4)
    return downloaded


def _validate_public_http_url(url: str) -> None:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("https", "http") or not parsed.hostname:
        raise ValueError(f"Unsupported download URL scheme: {parsed.scheme!r}")
    host = parsed.hostname.lower()
    if host in ("localhost", "127.0.0.1", "::1"):
        raise ValueError(f"Refusing loopback download host: {host}")
    for info in socket.getaddrinfo(host, None):
        ip = ipaddress.ip_address(info[4][0])
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved:
            raise ValueError(f"Refusing non-public IP {ip} for host {host}")


def download_lidar_tiles(
    tiles: list[dict[str, Any]],
    lidar_dir: Path,
    target_bbox_3346: list[float] | None = None,
    timeout: int = 120,
) -> list[Path]:
    """Download selected .laz sheets (or overlapping 1 km² sub-tiles from M 1:10,000 .zip bundles)."""
    lidar_dir.mkdir(parents=True, exist_ok=True)
    downloaded: list[Path] = []
    for i, tile in enumerate(tiles, 1):
        if tile.get("is_zip_bundle"):
            bbox = target_bbox_3346 or tile["bbox_epsg3346"]
            downloaded.extend(_download_zip_subtiles_via_range(tile, bbox, lidar_dir, timeout=max(timeout, 300)))
            continue

        dest = (lidar_dir / tile["filename"]).resolve()
        if dest.parent != lidar_dir.resolve():
            raise ValueError(f"Unsafe tile filename: {tile['filename']!r}")
        if dest.exists() and dest.stat().st_size > 256 and _has_lasf_magic(dest):
            print(f"[{i}/{len(tiles)}] Reusing existing {dest.name} ({dest.stat().st_size / (1024*1024):.1f} MB)", flush=True)
            downloaded.append(dest)
            continue

        _validate_public_http_url(tile["url"])
        part = dest.with_suffix(dest.suffix + ".part")
        req = urllib.request.Request(tile["url"], headers={"User-Agent": USER_AGENT})
        total = 0
        magic = b""
        expected_len: int | None = None
        with urllib.request.urlopen(req, timeout=timeout) as resp, part.open("wb") as out:
            cl = resp.headers.get("Content-Length")
            if cl and cl.isdigit():
                expected_len = int(cl)
            while True:
                chunk = resp.read(1 << 18)
                if not chunk:
                    break
                if len(magic) < 4:
                    magic += chunk[: 4 - len(magic)]
                out.write(chunk)
                total += len(chunk)
        if magic != b"LASF" or (expected_len is not None and total != expected_len):
            part.unlink(missing_ok=True)
            raise ValueError(
                f"Downloaded file for {dest.name} failed validation (magic={magic!r}, bytes={total}/{expected_len})."
            )
        os.replace(part, dest)
        print(f"[{i}/{len(tiles)}] Downloaded {dest.name} ({total / (1024*1024):.1f} MB)", flush=True)
        downloaded.append(dest)
    return downloaded


# ─────────────────────────── 2. Real LiDAR building height enrichment ───────────────────────────
def enrich_buildings_with_lidar(
    buildings_parquet: Path,
    lidar_dir: Path,
    out_parquet: Path | None = None,
    manifest_path: Path | None = None,
    ground_cell_m: float = 2.0,
    ground_ring_m: float = 6.0,
    min_building_points: int = 5,
    chunk_size: int = 2_000_000,
) -> dict[str, Any]:
    """Enrich GRPK buildings.parquet with real LAS07 ground/roof elevations and heights from Lidar_DR_LT.

    Uses ASPRS class 2 (ground) on a 2 m grid and exact polygon containment (`shapely.contains_xy`)
    on ASPRS class 6 (building) points streamed from .laz/.las sheets.
    """
    if manifest_path is not None:
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Explicitly requested manifest does not exist: {manifest_path}")
        errs_in = validate_json_file(manifest_path, "manifest.schema.json")
        if errs_in:
            raise ValueError("Input manifest failed schema validation: " + "; ".join(errs_in))

    try:
        import laspy
    except ImportError as exc:
        raise RuntimeError(
            "laspy[lazrs] is required to process Lidar_DR_LT .laz files. "
            "Install with: uv pip install --python .venv/bin/python -e '.[lidar]'"
        ) from exc

    laz_files = sorted(list(lidar_dir.glob("*.laz")) + list(lidar_dir.glob("*.las")))
    if not laz_files:
        raise FileNotFoundError(f"No .laz/.las files found in {lidar_dir}")

    con = duckdb.connect()
    cols = [r[0] for r in con.execute("DESCRIBE SELECT * FROM read_parquet(?)", [str(buildings_parquet)]).fetchall()]
    raw_rows = con.execute(
        f"SELECT {', '.join(cols)} FROM read_parquet(?)",
        [str(buildings_parquet)],
    ).fetchall()

    geom_idx = cols.index("geometry")
    records: list[dict[str, Any]] = []
    geoms = []
    bboxes = []
    for row in raw_rows:
        rec = {k: row[i] for i, k in enumerate(cols) if i != geom_idx}
        geom = from_wkb(bytes(row[geom_idx])) if row[geom_idx] is not None else None
        rec["geometry"] = geom
        records.append(rec)
        geoms.append(geom)
        bboxes.append(geom.bounds if geom is not None and not geom.is_empty else None)

    valid_bboxes = [b for b in bboxes if b is not None]
    if not valid_bboxes:
        raise ValueError(f"No valid building geometries in {buildings_parquet}")

    pad = ground_ring_m + 10.0
    g_xmin = min(b[0] for b in valid_bboxes) - pad
    g_ymin = min(b[1] for b in valid_bboxes) - pad
    g_xmax = max(b[2] for b in valid_bboxes) + pad
    g_ymax = max(b[3] for b in valid_bboxes) + pad

    nx = max(1, int(math.ceil((g_xmax - g_xmin) / ground_cell_m)))
    ny = max(1, int(math.ceil((g_ymax - g_ymin) / ground_cell_m)))
    ground_sum = np.zeros((ny, nx), dtype=np.float64)
    ground_cnt = np.zeros((ny, nx), dtype=np.uint32)

    roof_zs: list[list[np.ndarray]] = [[] for _ in records]
    files_used = 0
    total_points_scanned = 0
    ground_points_used = 0
    building_points_used = 0

    for fp in laz_files:
        with laspy.open(fp) as reader:
            hdr = reader.header
            if hdr.x_max < g_xmin or hdr.x_min > g_xmax or hdr.y_max < g_ymin or hdr.y_min > g_ymax:
                continue
            files_used += 1

            # Pre-filter candidate buildings whose bbox overlaps this LAZ sheet
            sheet_bldgs = [
                idx
                for idx, b in enumerate(bboxes)
                if b is not None and b[2] >= hdr.x_min and b[0] <= hdr.x_max and b[3] >= hdr.y_min and b[1] <= hdr.y_max
            ]

            for chunk in reader.chunk_iterator(chunk_size):
                total_points_scanned += len(chunk)
                x = np.asarray(chunk.x, dtype=np.float64)
                y = np.asarray(chunk.y, dtype=np.float64)
                z = np.asarray(chunk.z, dtype=np.float64)
                cls = np.asarray(chunk.classification, dtype=np.uint8)

                in_roi = (x >= g_xmin) & (x <= g_xmax) & (y >= g_ymin) & (y <= g_ymax)
                if not np.any(in_roi):
                    continue

                # Accumulate ASPRS class 2 ground points into 2 m DEM grid
                g_mask = in_roi & (cls == ASPRS_GROUND)
                if np.any(g_mask):
                    gx = x[g_mask]
                    gy = y[g_mask]
                    gz = z[g_mask]
                    ground_points_used += len(gz)
                    ix = np.clip(((gx - g_xmin) / ground_cell_m).astype(np.int32), 0, nx - 1)
                    iy = np.clip(((gy - g_ymin) / ground_cell_m).astype(np.int32), 0, ny - 1)
                    np.add.at(ground_sum, (iy, ix), gz)
                    np.add.at(ground_cnt, (iy, ix), 1)

                # Assign ASPRS class 6 building points via x-sorted binary slice + exact shapely.contains_xy
                b_mask = in_roi & (cls == ASPRS_BUILDING)
                if not np.any(b_mask) or not sheet_bldgs:
                    continue
                bx = x[b_mask]
                by = y[b_mask]
                bz = z[b_mask].astype(np.float32)
                building_points_used += len(bz)

                order = np.argsort(bx)
                bx = bx[order]
                by = by[order]
                bz = bz[order]
                c_xmin, c_xmax = float(bx[0]), float(bx[-1])
                c_ymin, c_ymax = float(by.min()), float(by.max())

                for idx in sheet_bldgs:
                    bx0, by0, bx1, by1 = bboxes[idx]  # type: ignore[misc]
                    if bx1 < c_xmin or bx0 > c_xmax or by1 < c_ymin or by0 > c_ymax:
                        continue
                    lo = int(np.searchsorted(bx, bx0, side="left"))
                    hi = int(np.searchsorted(bx, bx1, side="right"))
                    if hi <= lo:
                        continue
                    sy = by[lo:hi]
                    ymask = (sy >= by0) & (sy <= by1)
                    if not np.any(ymask):
                        continue
                    sx = bx[lo:hi][ymask]
                    sy = sy[ymask]
                    sz = bz[lo:hi][ymask]
                    inside = contains_xy(geoms[idx], sx, sy)
                    if np.any(inside):
                        roof_zs[idx].append(sz[inside])

    if files_used == 0 or ground_points_used == 0:
        raise ValueError(f"No overlapping Lidar_DR_LT ground points found in {lidar_dir}")

    pop_y, pop_x = np.nonzero(ground_cnt > 0)
    ground_grid = np.full((ny, nx), np.nan, dtype=np.float64)
    ground_grid[pop_y, pop_x] = ground_sum[pop_y, pop_x] / ground_cnt[pop_y, pop_x]

    pop_coords = np.column_stack(
        [
            g_xmin + (pop_x.astype(np.float64) + 0.5) * ground_cell_m,
            g_ymin + (pop_y.astype(np.float64) + 0.5) * ground_cell_m,
        ]
    )
    pop_vals = ground_grid[pop_y, pop_x]
    ground_tree = cKDTree(pop_coords)

    enriched_count = 0
    fallback_count = 0
    heights_out: list[float] = []

    for idx, rec in enumerate(records):
        b = bboxes[idx]
        z_ground: float | None = None
        if b is not None:
            bx0, by0, bx1, by1 = b
            ix0 = max(0, int(math.floor((bx0 - ground_ring_m - g_xmin) / ground_cell_m)))
            ix1 = min(nx, int(math.ceil((bx1 + ground_ring_m - g_xmin) / ground_cell_m)) + 1)
            iy0 = max(0, int(math.floor((by0 - ground_ring_m - g_ymin) / ground_cell_m)))
            iy1 = min(ny, int(math.ceil((by1 + ground_ring_m - g_ymin) / ground_cell_m)) + 1)
            sub_g = ground_grid[iy0:iy1, ix0:ix1]
            valid_g = sub_g[np.isfinite(sub_g)]
            if len(valid_g) > 0:
                z_ground = round(float(np.median(valid_g)), 2)
            else:
                k = min(5, len(pop_vals))
                dists, nn_idx = ground_tree.query([(bx0 + bx1) * 0.5, (by0 + by1) * 0.5], k=k)
                dists_arr = np.atleast_1d(dists)
                if float(np.min(dists_arr)) <= 50.0:
                    z_ground = round(float(np.median(pop_vals[np.atleast_1d(nn_idx)])), 2)

        zs = np.concatenate(roof_zs[idx]) if roof_zs[idx] else np.empty(0, dtype=np.float32)
        n_pts = int(len(zs))
        z_p50: float | None = None
        z_p90: float | None = None
        z_p99: float | None = None
        height_m: float | None = None
        source = "estimated_from_rc_use"

        if n_pts >= min_building_points and z_ground is not None:
            z_p50 = round(float(np.percentile(zs, 50)), 2)
            z_p90 = round(float(np.percentile(zs, 90)), 2)
            z_p99 = round(float(np.percentile(zs, 99)), 2)
            rel_h = round(z_p90 - z_ground, 2)
            if rel_h >= 1.8:
                height_m = rel_h
                source = "lidar_dr_lt"
                enriched_count += 1
                heights_out.append(height_m)
            else:
                fallback_count += 1
        else:
            fallback_count += 1

        rec["z_ground_las07_m"] = z_ground
        rec["z_roof_p50_las07_m"] = z_p50
        rec["z_roof_p90_las07_m"] = z_p90
        rec["z_roof_p99_las07_m"] = z_p99
        rec["height_m"] = height_m
        rec["lidar_point_count"] = n_pts
        rec["height_source"] = source

    target_path = out_parquet or buildings_parquet
    meta = write_geoparquet(records, target_path, "EPSG:3346")

    manifest_updated = False
    if manifest_path is not None:
        manifest = strict_json_loads(manifest_path.read_text(encoding="utf-8"))
        matched_art = False
        for art in manifest.get("artifacts", []):
            if art.get("name") == target_path.name:
                art["sha256"] = meta["sha256"]
                art["size_bytes"] = meta["size_bytes"]
                art["feature_count"] = meta["feature_count"]
                matched_art = True
        if not matched_art:
            raise ValueError(f"Artifact {target_path.name!r} not found in {manifest_path}")
        attrs = manifest.setdefault("attributions", [])
        has_exact = any(
            a.get("dataset") == LIDAR_RAW_ATTRIBUTION["dataset"]
            and a.get("provider") == LIDAR_RAW_ATTRIBUTION["provider"]
            and a.get("license") == LIDAR_RAW_ATTRIBUTION["license"]
            and a.get("version_date") == LIDAR_RAW_ATTRIBUTION["version_date"]
            for a in attrs
        )
        if not has_exact:
            attrs.append(dict(LIDAR_RAW_ATTRIBUTION))
        tmp_manifest = manifest_path.with_suffix(".json.tmp")
        tmp_manifest.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        errs = validate_json_file(tmp_manifest, "manifest.schema.json")
        if errs:
            tmp_manifest.unlink(missing_ok=True)
            raise ValueError("Updated manifest failed schema validation: " + "; ".join(errs))
        os.replace(tmp_manifest, manifest_path)
        manifest_updated = True

    return {
        "laz_files_used": files_used,
        "total_points_scanned": total_points_scanned,
        "ground_points_used": ground_points_used,
        "building_points_used": building_points_used,
        "buildings_total": len(records),
        "buildings_enriched_lidar": enriched_count,
        "buildings_fallback_estimate": fallback_count,
        "height_median_m": round(float(np.median(heights_out)), 2) if heights_out else None,
        "height_max_m": round(float(max(heights_out)), 2) if heights_out else None,
        "output_parquet": str(target_path),
        "output_sha256": meta["sha256"],
        "manifest_updated": manifest_updated,
    }


def export_heights_csv(buildings_parquet: Path, out_csv: Path) -> dict[str, Any]:
    """Export a compact, deterministic CC-BY-4.0 derived per-building LiDAR heights CSV.

    Contains only aggregate per-building scalars (zero raw points, geometries, or URLs) and
    enforces uniqueness, finite numeric values, and roof-minus-ground consistency before writing.
    """
    con = duckdb.connect()
    rows = con.execute(
        """
        SELECT building_id, z_ground_las07_m, z_roof_p90_las07_m, height_m, lidar_point_count
        FROM read_parquet(?)
        WHERE height_source = 'lidar_dr_lt'
          AND height_m IS NOT NULL
          AND z_ground_las07_m IS NOT NULL
          AND z_roof_p90_las07_m IS NOT NULL
        ORDER BY building_id ASC
        """,
        [str(buildings_parquet)],
    ).fetchall()
    if not rows:
        raise ValueError(f"No lidar_dr_lt rows found in {buildings_parquet}")

    validated: list[tuple[str, str, str, str, int]] = []
    seen_ids: set[str] = set()
    for bid_raw, zg_raw, zr_raw, h_raw, cnt_raw in rows:
        bid = str(bid_raw or "").strip()
        if not bid or "://" in bid or bid in seen_ids:
            raise ValueError(f"Invalid or duplicate building_id during CSV export: {bid!r}")
        zg, zr, h = float(zg_raw), float(zr_raw), float(h_raw)
        cnt = int(cnt_raw)
        if not (math.isfinite(zg) and math.isfinite(zr) and math.isfinite(h)):
            raise ValueError(f"Non-finite elevation value for {bid!r}")
        if h < 1.8 or cnt < 1 or abs((zr - zg) - h) > 0.02:
            raise ValueError(f"Inconsistent LiDAR metrics for {bid!r}: ground={zg}, roof={zr}, height={h}, pts={cnt}")
        seen_ids.add(bid)
        validated.append((bid, f"{zg:.2f}", f"{zr:.2f}", f"{h:.2f}", cnt))

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    tmp_csv = out_csv.with_suffix(".csv.tmp")
    with tmp_csv.open("w", encoding="utf-8", newline="\n") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["building_id", "z_ground_las07_m", "z_roof_p90_las07_m", "height_m", "lidar_point_count"])
        for row in validated:
            w.writerow(row)
    os.replace(tmp_csv, out_csv)
    return {
        "heights_csv": str(out_csv),
        "rows_exported": len(validated),
        "size_bytes": out_csv.stat().st_size,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Download pilot Lidar_DR_LT sheets and enrich buildings.parquet.")
    ap.add_argument("--index-zip", type=Path, help="Optional geoportal.lt shapefile index .zip to fetch pilot .laz sheets.")
    ap.add_argument("--config", type=Path, default=ROOT / "config" / "pilot_tile.json")
    ap.add_argument("--lidar-dir", type=Path, default=ROOT / "data" / "raw" / "lidar")
    ap.add_argument("--parquet-dir", type=Path, default=ROOT / "data" / "parquet")
    ap.add_argument("--download-only", action="store_true", help="Only fetch .laz tiles from --index-zip, skip enrichment.")
    ap.add_argument(
        "--export-heights-csv",
        type=Path,
        help="Optional output path to export compact derived per-building LiDAR heights CSV.",
    )
    ap.add_argument(
        "--export-csv-only",
        action="store_true",
        help="Skip .laz processing and export --export-heights-csv from an already-enriched buildings.parquet.",
    )
    args = ap.parse_args()

    cfg = strict_json_loads(args.config.read_text(encoding="utf-8"))
    buildings_pq = args.parquet_dir / "buildings.parquet"

    if args.export_csv_only:
        if not args.export_heights_csv:
            ap.error("--export-csv-only requires --export-heights-csv")
        print(json.dumps(export_heights_csv(buildings_pq, args.export_heights_csv), indent=2))
        return 0

    if args.index_zip:
        tiles = parse_geoportal_lidar_index_zip(args.index_zip, cfg["bbox_epsg3346_en"])
        if not tiles:
            print(f"ERROR: No pilot-overlapping Lidar_DR_LT sheets matched in {args.index_zip.name}.", flush=True)
            return 1
        print(f"Selected {len(tiles)} pilot-overlapping Lidar_DR_LT sheet(s) from {args.index_zip.name}:", flush=True)
        for t in tiles:
            print(f"  - {t['filename']} bbox={t['bbox_epsg3346']}", flush=True)
        download_lidar_tiles(tiles, args.lidar_dir, target_bbox_3346=cfg["bbox_epsg3346_en"])
        if args.download_only:
            return 0

    manifest_path = args.parquet_dir / "manifest.json"
    summary = enrich_buildings_with_lidar(
        buildings_pq,
        args.lidar_dir,
        out_parquet=buildings_pq,
        manifest_path=manifest_path if manifest_path.exists() else None,
    )
    if args.export_heights_csv:
        summary["heights_csv_export"] = export_heights_csv(buildings_pq, args.export_heights_csv)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
