#!/usr/bin/env python3
"""Pure-Python Niantic SPZ (v2/v3 gzip & v4 NGSP/Zstd) decoder, PLY bridge, and headless CPU preview renderer.

Allows the maintainer pipeline (`review_scan.py`) to:
  1. Decode the actual contributor-hashed `.spz` asset without C++ or headless-browser dependencies.
  2. Cross-check decoded `.spz` Gaussian positions against `align_pts.npy` (blocking spoofed alignment files).
  3. Render multi-angle perspective 3D Gaussian Splat preview PNGs directly from the hashed `.spz`
     along the `camera_centers.npy` trajectory for human / VLM GDPR and quality inspection.
  4. Bridge SPZ v4 streams to binary 3DGS `.ply` for browser viewers when needed.
"""
from __future__ import annotations

import gzip
import hashlib
import io
import math
import shutil
import struct
import subprocess
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

NGSP_MAGIC = 0x5053474E  # b"NGSP" little-endian
NGSP_MAGIC_BYTES = b"NGSP"
GZIP_MAGIC_BYTES = b"\x1f\x8b"
COLOR_SCALE = 0.15
SH_C0 = 0.28209479177387814
SQRT1_2 = 0.707106781186547524401
MAX_COMPRESSION_RATIO = 1024
MIN_BYTES_PER_POINT = 9
MAX_DEFAULT_SPZ_BYTES = 50 * 1024 * 1024


@dataclass(frozen=True)
class SpzCloud:
    version: int
    num_points: int
    sh_degree: int
    fractional_bits: int
    antialiased: bool
    positions: np.ndarray      # (N, 3) float32
    scales_log: np.ndarray     # (N, 3) float32 (log-space scales as in 3DGS PLY)
    rotations_xyzw: np.ndarray # (N, 4) float32 unit quaternions in (x, y, z, w)
    alphas: np.ndarray         # (N,) float32 linear opacity in [0, 1]
    sh0: np.ndarray            # (N, 3) float32 SH DC coefficients
    rgb: np.ndarray            # (N, 3) float32 linear/display RGB in [0, 1]


def _sh_dim_for_degree(degree: int) -> int:
    return {0: 0, 1: 3, 2: 8, 3: 15, 4: 24}[degree]


def _decompress_zstd(chunk: bytes, expected_size: int) -> bytes:
    """Decompress a single Zstd frame using `zstandard` if installed, else the `zstd` CLI."""
    try:
        import zstandard  # type: ignore[import-not-found]

        dctx = zstandard.ZstdDecompressor()
        out = dctx.decompress(chunk, max_output_size=expected_size + 65536)
        return out
    except ImportError:
        pass

    zstd_bin = shutil.which("zstd")
    if not zstd_bin:
        raise RuntimeError(
            "SPZ v4 requires Zstd decompression: install `zstandard` in Python or `zstd` on PATH."
        )
    proc = subprocess.run(
        [zstd_bin, "-dc", "--no-check"],
        input=chunk,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if proc.returncode != 0:
        raise ValueError(f"zstd decompression failed: {proc.stderr.decode('utf-8', errors='replace').strip()}")
    return proc.stdout


def _decompress_gzip_bounded(data: bytes, max_out_bytes: int) -> bytes:
    out = bytearray()
    with gzip.GzipFile(fileobj=io.BytesIO(data), mode="rb") as gz:
        while True:
            chunk = gz.read(1024 * 1024)
            if not chunk:
                break
            out.extend(chunk)
            if len(out) > max_out_bytes:
                raise ValueError(f"SPZ gzip stream exceeds decompression cap ({max_out_bytes} bytes).")
    return bytes(out)


def _unpack_positions_24bit(raw: bytes, num_points: int, fractional_bits: int) -> np.ndarray:
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(num_points * 3, 3).astype(np.int32)
    fixed = arr[:, 0] | (arr[:, 1] << 8) | (arr[:, 2] << 16)
    fixed = np.where((fixed & 0x800000) != 0, fixed | -0x1000000, fixed)
    scale = np.float32(1.0 / float(1 << fractional_bits))
    return (fixed.astype(np.float32) * scale).reshape(num_points, 3)


def _unpack_quaternions_smallest_three(raw: bytes, num_points: int) -> np.ndarray:
    comp = np.frombuffer(raw, dtype="<u4").copy()
    if len(comp) != num_points:
        raise ValueError(f"Unexpected rotation stream size: {len(comp)} vs {num_points}")
    c_mask = np.uint32((1 << 9) - 1)
    i_largest = (comp >> np.uint32(30)).astype(np.int32)
    q = np.zeros((num_points, 4), dtype=np.float32)
    sum_sq = np.zeros(num_points, dtype=np.float32)

    # Matches Niantic's splat-utils.h loop: i = 3 down to 0
    for i in (3, 2, 1, 0):
        active = i_largest != i
        mag = (comp & c_mask).astype(np.float32)
        negbit = ((comp >> np.uint32(9)) & np.uint32(1)) != 0
        val = (SQRT1_2 * mag / float(c_mask)).astype(np.float32)
        val = np.where(negbit, -val, val)
        q[:, i] = np.where(active, val, 0.0)
        sum_sq += np.where(active, val * val, 0.0)
        comp = np.where(active, comp >> np.uint32(10), comp)

    largest_val = np.sqrt(np.clip(1.0 - sum_sq, 0.0, 1.0)).astype(np.float32)
    q[np.arange(num_points), i_largest] = largest_val
    norms = np.linalg.norm(q, axis=1, keepdims=True)
    norms = np.where(norms > 1e-8, norms, 1.0)
    return (q / norms).astype(np.float32)


def _unpack_quaternions_first_three(raw: bytes, num_points: int) -> np.ndarray:
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(num_points, 3).astype(np.float32)
    xyz = arr / 127.5 - 1.0
    w = np.sqrt(np.clip(1.0 - np.sum(xyz * xyz, axis=1, keepdims=True), 0.0, 1.0))
    q = np.hstack([xyz, w]).astype(np.float32)
    norms = np.linalg.norm(q, axis=1, keepdims=True)
    norms = np.where(norms > 1e-8, norms, 1.0)
    return (q / norms).astype(np.float32)


def load_spz_bytes(data: bytes, max_bytes: int = MAX_DEFAULT_SPZ_BYTES) -> SpzCloud:
    """Decode Niantic SPZ v2/v3 (gzip) or v4 (NGSP + Zstd) bytes into float32 Gaussian arrays."""
    if len(data) < 16:
        raise ValueError(f"SPZ data too short ({len(data)} bytes).")
    if len(data) > max_bytes:
        raise ValueError(f"SPZ file exceeds max allowed size ({len(data)} > {max_bytes} bytes).")

    if data[:4] == NGSP_MAGIC_BYTES:
        # SPZ v4+ container (32-byte header + TOC + Zstd per-attribute streams)
        if len(data) < 32:
            raise ValueError("SPZ v4 NGSP file shorter than 32-byte header.")
        magic, version, num_points, sh_degree, frac_bits, flags, num_streams, toc_offset = struct.unpack_from(
            "<IIIBBBBI", data, 0
        )
        if magic != NGSP_MAGIC or version < 4 or version > 4:
            raise ValueError(f"Unsupported NGSP SPZ version: {version}")
        if num_points == 0 or sh_degree > 4:
            raise ValueError(f"Invalid SPZ v4 header: num_points={num_points}, sh_degree={sh_degree}")
        max_pts = (len(data) * MAX_COMPRESSION_RATIO) // MIN_BYTES_PER_POINT
        if num_points > max_pts:
            raise ValueError(f"SPZ v4 num_points ({num_points}) fails decompression ratio check.")
        sh_dim = _sh_dim_for_degree(sh_degree)
        expected_sizes = [
            num_points * 9,  # positions
            num_points * 1,  # alphas
            num_points * 3,  # colors
            num_points * 3,  # scales
            num_points * 4,  # rotations (smallest-three)
        ]
        if sh_dim > 0:
            expected_sizes.append(num_points * sh_dim * 3)
        if num_streams != len(expected_sizes):
            raise ValueError(f"SPZ v4 stream count mismatch: got {num_streams}, expected {len(expected_sizes)}.")
        toc_end = toc_offset + num_streams * 16
        if toc_offset < 32 or toc_end > len(data):
            raise ValueError("SPZ v4 invalid TOC bounds.")

        streams: list[bytes] = []
        comp_off = toc_end
        for i in range(num_streams):
            comp_sz, uncomp_sz = struct.unpack_from("<QQ", data, toc_offset + i * 16)
            if uncomp_sz != expected_sizes[i]:
                raise ValueError(
                    f"SPZ v4 stream {i} uncompressed size mismatch: {uncomp_sz} vs {expected_sizes[i]}"
                )
            if comp_off + comp_sz > len(data):
                raise ValueError(f"SPZ v4 stream {i} extends past EOF.")
            raw_stream = _decompress_zstd(data[comp_off : comp_off + comp_sz], uncomp_sz)
            if len(raw_stream) < uncomp_sz:
                raise ValueError(f"SPZ v4 stream {i} truncated after zstd decode ({len(raw_stream)} < {uncomp_sz}).")
            streams.append(raw_stream[:uncomp_sz])
            comp_off += comp_sz

        pos_raw, alpha_raw, color_raw, scale_raw, rot_raw = streams[:5]
        uses_f16 = False
        uses_smallest_three = True
    elif data[:2] == GZIP_MAGIC_BYTES:
        # Legacy SPZ v1/v2/v3 single gzipped stream
        raw = _decompress_gzip_bounded(data, max_out_bytes=min(len(data) * MAX_COMPRESSION_RATIO, 512 * 1024 * 1024))
        if len(raw) < 16:
            raise ValueError("Decompressed SPZ legacy payload shorter than 16 bytes.")
        magic, version, num_points, sh_degree, frac_bits, flags, _reserved = struct.unpack_from("<IIIBBBB", raw, 0)
        if magic != NGSP_MAGIC:
            raise ValueError("Decompressed SPZ missing NGSP magic header.")
        if version not in (1, 2, 3):
            raise ValueError(f"Unsupported legacy SPZ version: {version}")
        if num_points == 0 or sh_degree > 4:
            raise ValueError(f"Invalid legacy SPZ header: num_points={num_points}, sh_degree={sh_degree}")
        uses_f16 = version == 1
        uses_smallest_three = version >= 3
        pos_len = num_points * (6 if uses_f16 else 9)
        alpha_len = num_points
        color_len = num_points * 3
        scale_len = num_points * 3
        rot_len = num_points * (4 if uses_smallest_three else 3)
        off = 16
        needed = off + pos_len + alpha_len + color_len + scale_len + rot_len
        if len(raw) < needed:
            raise ValueError(f"Truncated legacy SPZ payload: {len(raw)} < {needed}")
        pos_raw = raw[off : off + pos_len]; off += pos_len
        alpha_raw = raw[off : off + alpha_len]; off += alpha_len
        color_raw = raw[off : off + color_len]; off += color_len
        scale_raw = raw[off : off + scale_len]; off += scale_len
        rot_raw = raw[off : off + rot_len]
    else:
        raise ValueError("Unrecognized SPZ magic bytes (expected NGSP or gzip header).")

    if uses_f16:
        positions = np.frombuffer(pos_raw, dtype="<f2").reshape(num_points, 3).astype(np.float32)
    else:
        positions = _unpack_positions_24bit(pos_raw, num_points, frac_bits)

    alphas = (np.frombuffer(alpha_raw, dtype=np.uint8).astype(np.float32) / 255.0).copy()
    colors_u8 = np.frombuffer(color_raw, dtype=np.uint8).reshape(num_points, 3).astype(np.float32)
    sh0 = (((colors_u8 / 255.0) - 0.5) / COLOR_SCALE).astype(np.float32)
    rgb = np.clip(0.5 + SH_C0 * sh0, 0.0, 1.0).astype(np.float32)
    scales_log = (np.frombuffer(scale_raw, dtype=np.uint8).reshape(num_points, 3).astype(np.float32) / 16.0 - 10.0)
    if uses_smallest_three:
        rotations_xyzw = _unpack_quaternions_smallest_three(rot_raw, num_points)
    else:
        rotations_xyzw = _unpack_quaternions_first_three(rot_raw, num_points)

    if not (np.all(np.isfinite(positions)) and np.all(np.isfinite(scales_log)) and np.all(np.isfinite(rgb))):
        raise ValueError("Decoded SPZ contains NaN or Inf values.")

    return SpzCloud(
        version=int(version),
        num_points=int(num_points),
        sh_degree=int(sh_degree),
        fractional_bits=int(frac_bits),
        antialiased=bool(flags & 0x1),
        positions=positions,
        scales_log=scales_log,
        rotations_xyzw=rotations_xyzw,
        alphas=alphas,
        sh0=sh0,
        rgb=rgb,
    )


def load_spz(path: Path, max_bytes: int = MAX_DEFAULT_SPZ_BYTES) -> SpzCloud:
    return load_spz_bytes(path.read_bytes(), max_bytes=max_bytes)


def encode_spz_v3_bytes(
    positions: np.ndarray,
    scales_log: np.ndarray,
    rotations_xyzw: np.ndarray,
    alphas_linear: np.ndarray,
    rgb_01: np.ndarray,
    fractional_bits: int = 12,
) -> bytes:
    """Encode SH0 Gaussians into a standards-compliant SPZ v3 (gzip) binary for tests & browser interop."""
    pos = np.asarray(positions, dtype=np.float32)
    scl = np.asarray(scales_log, dtype=np.float32)
    rot = np.asarray(rotations_xyzw, dtype=np.float32)
    alp = np.asarray(alphas_linear, dtype=np.float32)
    rgb = np.asarray(rgb_01, dtype=np.float32)
    n = len(pos)
    if n == 0 or pos.shape != (n, 3) or scl.shape != (n, 3) or rot.shape != (n, 4) or rgb.shape != (n, 3):
        raise ValueError("Invalid Gaussian array shapes for SPZ v3 encoding.")

    # 24-bit signed fixed point positions
    scale_mult = float(1 << fractional_bits)
    fixed = np.clip(np.rint(pos.reshape(-1) * scale_mult), -(1 << 23), (1 << 23) - 1).astype(np.int32)
    fixed_u = fixed & 0xFFFFFF
    pos_bytes = np.stack([fixed_u & 0xFF, (fixed_u >> 8) & 0xFF, (fixed_u >> 16) & 0xFF], axis=-1).astype(np.uint8)

    alpha_u8 = np.clip(np.rint(alp * 255.0), 0, 255).astype(np.uint8)
    sh0 = (rgb - 0.5) / SH_C0
    color_u8 = np.clip(np.rint(sh0 * (COLOR_SCALE * 255.0) + (0.5 * 255.0)), 0, 255).astype(np.uint8)
    scale_u8 = np.clip(np.rint((scl + 10.0) * 16.0), 0, 255).astype(np.uint8)

    # Pack unit quaternions via smallest-three (v3)
    norms = np.linalg.norm(rot, axis=1, keepdims=True)
    q = rot / np.where(norms > 1e-8, norms, 1.0)
    i_largest = np.argmax(np.abs(q), axis=1).astype(np.uint32)
    negate = q[np.arange(n), i_largest] < 0
    comp = i_largest.copy()
    c_mask = np.uint32((1 << 9) - 1)
    for i in (0, 1, 2, 3):
        active = i_largest != i
        negbit = ((q[:, i] < 0) ^ negate).astype(np.uint32)
        mag = np.clip(np.floor(float(c_mask) * (np.abs(q[:, i]) / SQRT1_2) + 0.5), 0, c_mask).astype(np.uint32)
        packed_val = (comp << np.uint32(10)) | (negbit << np.uint32(9)) | mag
        comp = np.where(active, packed_val, comp)
    rot_bytes = comp.astype("<u4").tobytes()

    header = struct.pack("<IIIBBBB", NGSP_MAGIC, 3, n, 0, fractional_bits, 0, 0)
    payload = b"".join([header, pos_bytes.tobytes(), alpha_u8.tobytes(), color_u8.tobytes(), scale_u8.tobytes(), rot_bytes])
    return gzip.compress(payload, compresslevel=6)


def export_spz_as_ply_bytes(cloud: SpzCloud) -> bytes:
    """Export a decoded SpzCloud into standard binary little-endian 3DGS PLY bytes (for SparkJS / Three.js)."""
    n = cloud.num_points
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {n}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property float nx\nproperty float ny\nproperty float nz\n"
        "property float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\n"
        "property float opacity\n"
        "property float scale_0\nproperty float scale_1\nproperty float scale_2\n"
        "property float rot_0\nproperty float rot_1\nproperty float rot_2\nproperty float rot_3\n"
        "end_header\n"
    ).encode("ascii")

    rec = np.zeros((n, 17), dtype="<f4")
    rec[:, 0:3] = cloud.positions
    rec[:, 6:9] = cloud.sh0
    a_clip = np.clip(cloud.alphas, 1e-4, 1.0 - 1e-4)
    rec[:, 9] = np.log(a_clip / (1.0 - a_clip))
    rec[:, 10:13] = cloud.scales_log
    # PLY stores rot_0..3 as (w, x, y, z), whereas SPZ internal arrays use (x, y, z, w)
    rec[:, 13] = cloud.rotations_xyzw[:, 3]
    rec[:, 14:17] = cloud.rotations_xyzw[:, 0:3]
    return header + rec.tobytes()


def verify_spz_against_align_pts(
    cloud: SpzCloud,
    align_pts: np.ndarray,
    max_norm_median_error: float = 0.08,
    min_bbox_inlier_ratio: float = 0.85,
) -> dict[str, Any]:
    """Verify decoded .spz geometry matches align_pts.npy in the same frame (blocks spoofed bundles)."""
    pts = np.asarray(align_pts, dtype=np.float64)
    spz_pos = cloud.positions.astype(np.float64)
    if len(pts) < 10 or len(spz_pos) < 10:
        return {"consistent": False, "reason": "Too few points in SPZ or align_pts."}

    p05, p95 = np.percentile(pts, [5, 95], axis=0)
    robust_span = float(np.linalg.norm(p95 - p05))
    robust_span = max(robust_span, 1e-3)

    spz_min = spz_pos.min(axis=0) - 0.05 * robust_span
    spz_max = spz_pos.max(axis=0) + 0.05 * robust_span
    in_box = np.all((pts >= spz_min) & (pts <= spz_max), axis=1)
    in_box_ratio = float(in_box.mean())

    rng = np.random.default_rng(17)
    sub_idx = rng.choice(len(pts), size=min(4000, len(pts)), replace=False)
    tree = cKDTree(spz_pos)
    dists, _ = tree.query(pts[sub_idx], workers=-1)
    med_d = float(np.median(dists))
    p90_d = float(np.percentile(dists, 90))
    norm_med = med_d / robust_span

    consistent = in_box_ratio >= min_bbox_inlier_ratio and norm_med <= max_norm_median_error
    reason = ""
    if not consistent:
        reason = (
            f"Decoded .spz does not match align_pts.npy (in_bbox={in_box_ratio:.2f} < {min_bbox_inlier_ratio}, "
            f"norm_median_nn={norm_med:.4f} > {max_norm_median_error})."
        )
    return {
        "consistent": consistent,
        "reason": reason,
        "spz_version": cloud.version,
        "spz_num_points": cloud.num_points,
        "spz_sh_degree": cloud.sh_degree,
        "spz_bbox_min": [round(float(v), 3) for v in spz_pos.min(axis=0)],
        "spz_bbox_max": [round(float(v), 3) for v in spz_pos.max(axis=0)],
        "align_pts_in_spz_bbox_ratio": round(in_box_ratio, 4),
        "median_nn_dist_raw_units": round(med_d, 4),
        "p90_nn_dist_raw_units": round(p90_d, 4),
        "normalized_median_nn_error": round(norm_med, 5),
    }


def _encode_png_rgb(rgb_u8: np.ndarray) -> bytes:
    """Minimal zero-dependency RGB PNG encoder using Python stdlib zlib."""
    h, w, c = rgb_u8.shape
    if c != 3 or rgb_u8.dtype != np.uint8:
        raise ValueError("Expected (H, W, 3) uint8 RGB image.")

    def _chunk(tag: bytes, body: bytes) -> bytes:
        crc = zlib.crc32(tag + body) & 0xFFFFFFFF
        return struct.pack(">I", len(body)) + tag + body + struct.pack(">I", crc)

    raw_rows = b"".join(b"\x00" + rgb_u8[y].tobytes() for y in range(h))
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", zlib.compress(raw_rows, level=6))
        + _chunk(b"IEND", b"")
    )


def estimate_viewer_framing(
    cloud: SpzCloud,
    camera_centers: np.ndarray | None = None,
    align_pts: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute a clean right-side-up framing and 4 representative camera viewpoints for COLMAP/SPZ clouds."""
    ref_pts = np.asarray(align_pts, dtype=np.float64) if align_pts is not None and len(align_pts) >= 20 else cloud.positions.astype(np.float64)
    # Robust dense target (median of inner 80% avoids distant background/sky outliers)
    lo, hi = np.percentile(ref_pts, [10, 90], axis=0)
    core = ref_pts[np.all((ref_pts >= lo) & (ref_pts <= hi), axis=1)]
    target = np.median(core if len(core) >= 20 else ref_pts, axis=0)
    span = float(np.linalg.norm(hi - lo))
    span = max(span, 1.0)

    # COLMAP local frame starts with camera 0 looking +Z with +Y pointing down -> world up is [0, -1, 0].
    # Only switch to Z-up when camera trajectory is strictly flatter in Z than in Y (e.g. ENU/LKS94).
    up = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    if camera_centers is not None and len(camera_centers) >= 3:
        cams = np.asarray(camera_centers, dtype=np.float64)
        cam_span = cams.max(axis=0) - cams.min(axis=0)
        if cam_span[2] < 0.5 * cam_span[1] and cam_span[2] < 0.2 * max(cam_span[0], cam_span[1], 1e-6):
            up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    else:
        cams = None

    views: list[dict[str, Any]] = []
    walk_path: list[list[float]] = []
    if cams is not None and len(cams) >= 4:
        # Order cameras along their principal motion axis so start -> mid_a -> mid_b traverse the capture path
        c_mean = cams.mean(axis=0)
        centered = cams - c_mean
        _, _, vh = np.linalg.svd(centered, full_matrices=False)
        axis = vh[0]
        if float(np.dot(cams[-1] - cams[0], axis)) < 0.0:
            axis = -axis
        order = np.argsort(centered @ axis)
        cams_ord = cams[order]
        idx_start = 0
        idx_mid_a = len(cams_ord) // 3
        idx_mid_b = (2 * len(cams_ord)) // 3
        idx_end = len(cams_ord) - 1

        # Evenly resampled corridor trajectory (<= 32 pts) for smooth street-walk scrubbing in viewer/spz.html
        n_walk = min(len(cams_ord), 32)
        walk_idx = np.linspace(0, len(cams_ord) - 1, n_walk).round().astype(int)
        walk_path = [[round(float(v), 4) for v in pt] for pt in cams_ord[walk_idx]]

        # Push overview slightly back and elevated along `up`
        mean_dir = c_mean - target
        dist_m = max(float(np.linalg.norm(mean_dir)), 0.35 * span)
        dir_u = mean_dir / max(float(np.linalg.norm(mean_dir)), 1e-6)
        overview_eye = target + dir_u * (dist_m * 1.35) + up * (0.28 * dist_m)

        views = [
            {"name": "00_start", "eye": cams_ord[idx_start].tolist(), "target": target.tolist()},
            {"name": "01_mid_a", "eye": cams_ord[idx_mid_a].tolist(), "target": target.tolist()},
            {"name": "02_mid_b", "eye": cams_ord[idx_mid_b].tolist(), "target": target.tolist()},
            {"name": "03_end_overview", "eye": (0.5 * cams_ord[idx_end] + 0.5 * overview_eye).tolist(), "target": target.tolist()},
        ]
    else:
        if cams is not None and len(cams) >= 2:
            walk_path = [[round(float(v), 4) for v in pt] for pt in cams]
        r = 0.85 * span
        for i, ang in enumerate((0.0, 60.0, 120.0, 210.0)):
            rad = math.radians(ang)
            if abs(up[2]) > 0.5:
                eye = target + np.array([r * math.cos(rad), r * math.sin(rad), 0.3 * r])
            else:
                eye = target + np.array([r * math.sin(rad), -0.22 * r, -r * math.cos(rad)])
            views.append({"name": f"0{i}_orbit_{int(ang)}deg", "eye": eye.tolist(), "target": target.tolist()})

    return {
        "up": up.tolist(),
        "target": target.tolist(),
        "robust_span": round(span, 3),
        "views": views,
        "walk_path": walk_path,
    }


def _look_at_w2c(eye: np.ndarray, target: np.ndarray, up: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Build world-to-camera (R, t) where camera looks along +Z, +X is right, +Y is image-down."""
    fwd = target - eye
    fn = float(np.linalg.norm(fwd))
    if fn < 1e-6:
        fwd = np.array([0.0, 0.0, 1.0])
    else:
        fwd = fwd / fn
    up_u = up / max(float(np.linalg.norm(up)), 1e-6)
    right = np.cross(fwd, up_u)
    rn = float(np.linalg.norm(right))
    if rn < 1e-6:
        alt = np.array([1.0, 0.0, 0.0]) if abs(fwd[0]) < 0.9 else np.array([0.0, 0.0, 1.0])
        right = np.cross(fwd, alt)
        rn = float(np.linalg.norm(right))
    right = right / rn
    cam_down = np.cross(fwd, right)
    R = np.vstack([right, cam_down, fwd])
    t = -(R @ eye)
    return R, t


_KERNEL_CACHE: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}


def _gaussian_kernel_offsets(radius: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if radius in _KERNEL_CACHE:
        return _KERNEL_CACHE[radius]
    if radius <= 0:
        out = (np.array([0], dtype=np.int32), np.array([0], dtype=np.int32), np.array([1.0], dtype=np.float32))
        _KERNEL_CACHE[radius] = out
        return out
    ys, xs = np.mgrid[-radius : radius + 1, -radius : radius + 1]
    d2 = (xs * xs + ys * ys).astype(np.float32)
    sigma = max(0.62 * radius, 0.85)
    w = np.exp(-0.5 * d2 / (sigma * sigma)).astype(np.float32)
    keep = w >= 0.06
    out = (ys[keep].astype(np.int32), xs[keep].astype(np.int32), w[keep].astype(np.float32))
    _KERNEL_CACHE[radius] = out
    return out


def render_splat_view_rgb(
    cloud: SpzCloud,
    eye: np.ndarray,
    target: np.ndarray,
    up: np.ndarray,
    width: int = 640,
    height: int = 360,
    fov_deg: float = 56.0,
    n_slabs: int = 56,
    bg_rgb: tuple[float, float, float] = (0.07, 0.09, 0.13),
) -> np.ndarray:
    """Fast vectorized CPU depth-slab perspective 3D Gaussian Splat renderer -> (H, W, 3) uint8 RGB."""
    R, t = _look_at_w2c(np.asarray(eye, dtype=np.float64), np.asarray(target, dtype=np.float64), np.asarray(up, dtype=np.float64))
    cam_pts = (cloud.positions.astype(np.float64) @ R.T) + t
    z = cam_pts[:, 2]

    fx = 0.5 * width / math.tan(math.radians(fov_deg) * 0.5)
    fy = fx
    cx, cy = 0.5 * width, 0.5 * height

    vis = (z > 0.15) & (cloud.alphas >= 0.04)
    if not np.any(vis):
        canvas = np.empty((height, width, 3), dtype=np.uint8)
        canvas[:, :] = np.rint(np.array(bg_rgb) * 255.0).astype(np.uint8)
        return canvas

    cam_v = cam_pts[vis]
    z_v = cam_v[:, 2].astype(np.float32)
    u_v = (fx * cam_v[:, 0] / cam_v[:, 2] + cx).astype(np.float32)
    v_v = (fy * cam_v[:, 1] / cam_v[:, 2] + cy).astype(np.float32)

    pad = 12.0
    in_frust = (u_v >= -pad) & (u_v < width + pad) & (v_v >= -pad) & (v_v < height + pad)
    if not np.any(in_frust):
        canvas = np.empty((height, width, 3), dtype=np.uint8)
        canvas[:, :] = np.rint(np.array(bg_rgb) * 255.0).astype(np.uint8)
        return canvas

    z_v = z_v[in_frust]
    u_i = np.rint(u_v[in_frust]).astype(np.int32)
    v_i = np.rint(v_v[in_frust]).astype(np.int32)
    rgb_v = cloud.rgb[vis][in_frust]
    alpha_v = cloud.alphas[vis][in_frust]
    # Use average of top-2 axes in log-scale so planar wall/road splats cover smoothly without thin gaps
    sorted_scales = np.sort(cloud.scales_log[vis][in_frust], axis=1)
    eff_log_scale = 0.5 * (sorted_scales[:, 1] + sorted_scales[:, 2])
    world_r = np.exp(np.clip(eff_log_scale, -10.0, 3.5)).astype(np.float32)
    px_r = np.clip(1.95 * fx * world_r / z_v, 0.8, 7.5)

    # Discretize radii into 5 fast buckets: 0 (1x1), 1 (3x3), 2 (5x5), 3 (7x7), 5 (11x11)
    r_bucket = np.zeros(len(z_v), dtype=np.int32)
    r_bucket[px_r >= 1.0] = 1
    r_bucket[px_r >= 1.85] = 2
    r_bucket[px_r >= 3.0] = 3
    r_bucket[px_r >= 4.8] = 5

    # Sort back-to-front in quantile depth slabs for accurate occlusion & clean alpha compositing
    order = np.argsort(-z_v)
    u_i = u_i[order]
    v_i = v_i[order]
    rgb_v = rgb_v[order]
    alpha_v = alpha_v[order]
    r_bucket = r_bucket[order]

    canvas = np.empty((height, width, 3), dtype=np.float32)
    canvas[:, :] = np.array(bg_rgb, dtype=np.float32)

    n_vis = len(order)
    actual_slabs = min(n_slabs, max(1, n_vis // 400))
    edges = np.linspace(0, n_vis, actual_slabs + 1, dtype=np.int64)

    for s in range(actual_slabs):
        a0, a1 = int(edges[s]), int(edges[s + 1])
        if a1 <= a0:
            continue
        slab_rgb = np.zeros((height, width, 3), dtype=np.float32)
        slab_w = np.zeros((height, width), dtype=np.float32)

        su = u_i[a0:a1]
        sv = v_i[a0:a1]
        srgb = rgb_v[a0:a1]
        salp = alpha_v[a0:a1]
        srb = r_bucket[a0:a1]

        for rad in (0, 1, 2, 3, 5):
            mask_r = srb == rad
            if not np.any(mask_r):
                continue
            bu = su[mask_r]
            bv = sv[mask_r]
            brgb = srgb[mask_r]
            balp = salp[mask_r]
            dys, dxs, kws = _gaussian_kernel_offsets(rad)
            for dy, dx, kw in zip(dys, dxs, kws):
                yy = bv + int(dy)
                xx = bu + int(dx)
                inb = (yy >= 0) & (yy < height) & (xx >= 0) & (xx < width)
                if not np.any(inb):
                    continue
                w_eff = balp[inb] * kw
                np.add.at(slab_w, (yy[inb], xx[inb]), w_eff)
                np.add.at(slab_rgb, (yy[inb], xx[inb]), brgb[inb] * w_eff[:, None])

        # Beer-Lambert transmittance inside each slab -> smooth, artifact-free over compositing
        occ = 1.0 - np.exp(-slab_w)
        nz = slab_w > 1e-6
        mean_col = np.zeros_like(slab_rgb)
        mean_col[nz] = slab_rgb[nz] / slab_w[nz, None]
        canvas = mean_col * occ[:, :, None] + canvas * (1.0 - occ[:, :, None])

    return np.clip(np.rint(canvas * 255.0), 0, 255).astype(np.uint8)


def render_spz_previews(
    spz_path: Path,
    out_dir: Path,
    camera_centers: np.ndarray | None = None,
    align_pts: np.ndarray | None = None,
    width: int = 640,
    height: int = 360,
) -> dict[str, Any]:
    """Decode a hashed .spz file, verify geometry consistency if align_pts given, and render 4 PNG views + 2x2 sheet."""
    cloud = load_spz(spz_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    framing = estimate_viewer_framing(cloud, camera_centers=camera_centers, align_pts=align_pts)
    up = np.array(framing["up"], dtype=np.float64)

    rendered_imgs: list[np.ndarray] = []
    preview_files: list[dict[str, Any]] = []
    for v in framing["views"]:
        img = render_splat_view_rgb(
            cloud,
            eye=np.array(v["eye"], dtype=np.float64),
            target=np.array(v["target"], dtype=np.float64),
            up=up,
            width=width,
            height=height,
        )
        rendered_imgs.append(img)
        png_bytes = _encode_png_rgb(img)
        p = out_dir / f"preview_{v['name']}.png"
        p.write_bytes(png_bytes)
        preview_files.append(
            {
                "view": v["name"],
                "file": p.name,
                "sha256": hashlib.sha256(png_bytes).hexdigest(),
                "width": width,
                "height": height,
                "rgb_std": round(float(img.std()), 2),
            }
        )

    # Assemble 2x2 maintainer contact sheet (with a 4px dark divider)
    pad = 4
    sheet = np.full((height * 2 + pad, width * 2 + pad, 3), 18, dtype=np.uint8)
    coords = [(0, 0), (0, width + pad), (height + pad, 0), (height + pad, width + pad)]
    for img, (y0, x0) in zip(rendered_imgs[:4], coords):
        sheet[y0 : y0 + height, x0 : x0 + width] = img
    sheet_bytes = _encode_png_rgb(sheet)
    sheet_path = out_dir / "maintainer_preview_sheet.png"
    sheet_path.write_bytes(sheet_bytes)

    audit: dict[str, Any] = {
        "spz_version": cloud.version,
        "spz_num_points": cloud.num_points,
        "spz_sh_degree": cloud.sh_degree,
        "framing": framing,
        "contact_sheet": {
            "file": sheet_path.name,
            "sha256": hashlib.sha256(sheet_bytes).hexdigest(),
            "width": int(sheet.shape[1]),
            "height": int(sheet.shape[0]),
        },
        "previews": preview_files,
    }
    if align_pts is not None:
        audit["alignment_consistency"] = verify_spz_against_align_pts(cloud, align_pts)
    return audit
