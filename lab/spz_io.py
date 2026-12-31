"""Pure-Python Niantic SPZ (v1/v2/v3 gzip & v4 NGSP/Zstd) + 3DGS/PointCloud PLY I/O and CPU preview renderer."""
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

NGSP_MAGIC = 0x5053474E  # b"NGSP" little-endian
NGSP_MAGIC_BYTES = b"NGSP"
GZIP_MAGIC_BYTES = b"\x1f\x8b"
COLOR_SCALE = 0.15
SH_C0 = 0.28209479177387814
SQRT1_2 = 0.707106781186547524401
MAX_COMPRESSION_RATIO = 1024
MIN_BYTES_PER_POINT = 9
MAX_DEFAULT_SPZ_BYTES = 100 * 1024 * 1024

_PLY_TYPE_MAP: dict[str, tuple[str, int]] = {
    "char": ("i1", 1),
    "int8": ("i1", 1),
    "uchar": ("u1", 1),
    "uint8": ("u1", 1),
    "short": ("<i2", 2),
    "int16": ("<i2", 2),
    "ushort": ("<u2", 2),
    "uint16": ("<u2", 2),
    "int": ("<i4", 4),
    "int32": ("<i4", 4),
    "uint": ("<u4", 4),
    "uint32": ("<u4", 4),
    "float": ("<f4", 4),
    "float32": ("<f4", 4),
    "double": ("<f8", 8),
    "float64": ("<f8", 8),
}


@dataclass(frozen=True)
class SpzCloud:
    version: int
    num_points: int
    sh_degree: int
    fractional_bits: int
    antialiased: bool
    positions: np.ndarray            # (N, 3) float32
    scales_log: np.ndarray           # (N, 3) float32
    rotations_xyzw: np.ndarray       # (N, 4) float32 unit quaternions (x, y, z, w)
    alphas: np.ndarray               # (N,) float32 linear opacity in [0, 1]
    sh0: np.ndarray                  # (N, 3) float32 SH DC coefficients
    rgb: np.ndarray                  # (N, 3) float32 display RGB in [0, 1]
    sh_rest: np.ndarray | None = None  # optional (N, sh_dim, 3) float32 higher-order SH


def sh_dim_for_degree(degree: int) -> int:
    if degree not in (0, 1, 2, 3, 4):
        raise ValueError(f"Unsupported SH degree: {degree}")
    return {0: 0, 1: 3, 2: 8, 3: 15, 4: 24}[degree]


def sh_degree_for_dim(sh_dim: int) -> int:
    inv = {0: 0, 3: 1, 8: 2, 15: 3, 24: 4}
    if sh_dim not in inv:
        raise ValueError(f"Unsupported SH rest basis count: {sh_dim}")
    return inv[sh_dim]


def _decompress_zstd(chunk: bytes, expected_size: int) -> bytes:
    try:
        import zstandard  # type: ignore[import-not-found]

        dctx = zstandard.ZstdDecompressor()
        return dctx.decompress(chunk, max_output_size=expected_size + 65536)
    except ImportError:
        pass

    zstd_bin = shutil.which("zstd")
    if not zstd_bin:
        raise RuntimeError("SPZ v4 requires `zstandard` Python package or `zstd` binary on PATH.")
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


def _quantize_sh_u8(sh_rest: np.ndarray, sh1_bits: int = 5, sh_rest_bits: int = 4) -> np.ndarray:
    """Quantize (N, sh_dim, 3) float32 SH coefficients into Niantic SPZ uint8 buckets."""
    sh = np.asarray(sh_rest, dtype=np.float32)
    raw = np.rint(sh * 128.0 + 128.0).astype(np.int32)
    out = np.empty_like(raw, dtype=np.uint8)
    n_basis = sh.shape[1]
    for k in range(n_basis):
        bits = sh1_bits if k < 3 else sh_rest_bits
        bucket = 1 << (8 - bits)
        q = ((raw[:, k, :] + bucket // 2) // bucket) * bucket
        out[:, k, :] = np.clip(q, 0, 255).astype(np.uint8)
    return out


def load_spz_bytes(data: bytes, max_bytes: int = MAX_DEFAULT_SPZ_BYTES) -> SpzCloud:
    """Decode Niantic SPZ v1/v2/v3 (gzip) or v4 (NGSP + Zstd) bytes into float32 Gaussian arrays."""
    if len(data) < 16:
        raise ValueError(f"SPZ data too short ({len(data)} bytes).")
    if len(data) > max_bytes:
        raise ValueError(f"SPZ file exceeds max allowed size ({len(data)} > {max_bytes} bytes).")

    sh_raw: bytes | None = None
    if data[:4] == NGSP_MAGIC_BYTES:
        if len(data) < 32:
            raise ValueError("SPZ v4 NGSP file shorter than 32-byte header.")
        magic, version, num_points, sh_degree, frac_bits, flags, num_streams, toc_offset = struct.unpack_from(
            "<IIIBBBBI", data, 0
        )
        if magic != NGSP_MAGIC or version != 4:
            raise ValueError(f"Unsupported NGSP SPZ version: {version}")
        if num_points == 0 or sh_degree > 4:
            raise ValueError(f"Invalid SPZ v4 header: num_points={num_points}, sh_degree={sh_degree}")
        max_pts = (len(data) * MAX_COMPRESSION_RATIO) // MIN_BYTES_PER_POINT
        if num_points > max_pts:
            raise ValueError(f"SPZ v4 num_points ({num_points}) fails decompression ratio check.")
        sh_dim = sh_dim_for_degree(sh_degree)
        expected_sizes = [
            num_points * 9,
            num_points * 1,
            num_points * 3,
            num_points * 3,
            num_points * 4,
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
        if sh_dim > 0:
            sh_raw = streams[5]
        uses_f16 = False
        uses_smallest_three = True
    elif data[:2] == GZIP_MAGIC_BYTES:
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
        sh_dim = sh_dim_for_degree(sh_degree)
        uses_f16 = version == 1
        uses_smallest_three = version >= 3
        pos_len = num_points * (6 if uses_f16 else 9)
        alpha_len = num_points
        color_len = num_points * 3
        scale_len = num_points * 3
        rot_len = num_points * (4 if uses_smallest_three else 3)
        sh_len = num_points * sh_dim * 3
        off = 16
        needed = off + pos_len + alpha_len + color_len + scale_len + rot_len + sh_len
        if len(raw) < needed:
            raise ValueError(f"Truncated legacy SPZ payload: {len(raw)} < {needed}")
        pos_raw = raw[off : off + pos_len]; off += pos_len
        alpha_raw = raw[off : off + alpha_len]; off += alpha_len
        color_raw = raw[off : off + color_len]; off += color_len
        scale_raw = raw[off : off + scale_len]; off += scale_len
        rot_raw = raw[off : off + rot_len]; off += rot_len
        if sh_dim > 0:
            sh_raw = raw[off : off + sh_len]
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

    sh_rest: np.ndarray | None = None
    if sh_raw is not None:
        sh_dim = sh_dim_for_degree(sh_degree)
        sh_u8 = np.frombuffer(sh_raw, dtype=np.uint8).reshape(num_points, sh_dim, 3).astype(np.float32)
        sh_rest = ((sh_u8 - 128.0) / 128.0).astype(np.float32)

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
        sh_rest=sh_rest,
    )


def load_spz(path: Path, max_bytes: int = MAX_DEFAULT_SPZ_BYTES) -> SpzCloud:
    return load_spz_bytes(path.read_bytes(), max_bytes=max_bytes)


def encode_spz_v3_bytes(
    positions: np.ndarray,
    scales_log: np.ndarray,
    rotations_xyzw: np.ndarray,
    alphas_linear: np.ndarray,
    rgb_01: np.ndarray | None = None,
    fractional_bits: int = 12,
    *,
    sh0: np.ndarray | None = None,
    sh_rest: np.ndarray | None = None,
    antialiased: bool = False,
    sh1_bits: int = 5,
    sh_rest_bits: int = 4,
) -> bytes:
    """Encode SH0..SH4 Gaussians into a standards-compliant SPZ v3 (gzip) binary."""
    pos = np.asarray(positions, dtype=np.float32)
    scl = np.asarray(scales_log, dtype=np.float32)
    rot = np.asarray(rotations_xyzw, dtype=np.float32)
    alp = np.asarray(alphas_linear, dtype=np.float32)
    n = len(pos)
    if n == 0 or pos.shape != (n, 3) or scl.shape != (n, 3) or rot.shape != (n, 4) or alp.shape != (n,):
        raise ValueError("Invalid Gaussian array shapes for SPZ v3 encoding.")

    if sh0 is not None:
        sh0_arr = np.asarray(sh0, dtype=np.float32)
        if sh0_arr.shape != (n, 3):
            raise ValueError(f"Expected sh0 shape {(n, 3)}, got {sh0_arr.shape}.")
    elif rgb_01 is not None:
        rgb_arr = np.asarray(rgb_01, dtype=np.float32)
        if rgb_arr.shape != (n, 3):
            raise ValueError(f"Expected rgb_01 shape {(n, 3)}, got {rgb_arr.shape}.")
        sh0_arr = (rgb_arr - 0.5) / SH_C0
    else:
        raise ValueError("Provide either rgb_01 or sh0 for SPZ v3 encoding.")

    sh_degree = 0
    sh_bytes = b""
    if sh_rest is not None:
        sh_rest_arr = np.asarray(sh_rest, dtype=np.float32)
        if sh_rest_arr.ndim != 3 or sh_rest_arr.shape[0] != n or sh_rest_arr.shape[2] != 3:
            raise ValueError(f"Expected sh_rest shape (N, sh_dim, 3), got {sh_rest_arr.shape}.")
        sh_degree = sh_degree_for_dim(int(sh_rest_arr.shape[1]))
        sh_bytes = _quantize_sh_u8(sh_rest_arr, sh1_bits=sh1_bits, sh_rest_bits=sh_rest_bits).tobytes()

    scale_mult = float(1 << fractional_bits)
    fixed = np.clip(np.rint(pos.reshape(-1) * scale_mult), -(1 << 23), (1 << 23) - 1).astype(np.int32)
    fixed_u = fixed & 0xFFFFFF
    pos_bytes = np.stack([fixed_u & 0xFF, (fixed_u >> 8) & 0xFF, (fixed_u >> 16) & 0xFF], axis=-1).astype(np.uint8)

    alpha_u8 = np.clip(np.rint(alp * 255.0), 0, 255).astype(np.uint8)
    color_u8 = np.clip(np.rint(sh0_arr * (COLOR_SCALE * 255.0) + (0.5 * 255.0)), 0, 255).astype(np.uint8)
    scale_u8 = np.clip(np.rint((scl + 10.0) * 16.0), 0, 255).astype(np.uint8)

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

    flags = 0x1 if antialiased else 0x0
    header = struct.pack("<IIIBBBB", NGSP_MAGIC, 3, n, sh_degree, fractional_bits, flags, 0)
    payload = b"".join(
        [header, pos_bytes.tobytes(), alpha_u8.tobytes(), color_u8.tobytes(), scale_u8.tobytes(), rot_bytes, sh_bytes]
    )
    return gzip.compress(payload, compresslevel=6)


def save_spz_v3(path: Path, cloud: SpzCloud, *, sh1_bits: int = 5, sh_rest_bits: int = 4) -> bytes:
    """Write a SpzCloud to an SPZ v3 file atomically and return bytes."""
    blob = encode_spz_v3_bytes(
        cloud.positions,
        cloud.scales_log,
        cloud.rotations_xyzw,
        cloud.alphas,
        fractional_bits=cloud.fractional_bits,
        sh0=cloud.sh0,
        sh_rest=cloud.sh_rest,
        antialiased=cloud.antialiased,
        sh1_bits=sh1_bits,
        sh_rest_bits=sh_rest_bits,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(blob)
    tmp.replace(path)
    return blob


def export_spz_as_ply_bytes(cloud: SpzCloud) -> bytes:
    """Export a SpzCloud into standard binary little-endian 3DGS PLY bytes (including f_rest_* when SH>0)."""
    n = cloud.num_points
    has_rest = cloud.sh_rest is not None and cloud.sh_degree > 0
    n_rest = int(cloud.sh_rest.shape[1] * 3) if has_rest and cloud.sh_rest is not None else 0

    lines = [
        "ply",
        "format binary_little_endian 1.0",
        f"element vertex {n}",
        "property float x",
        "property float y",
        "property float z",
        "property float nx",
        "property float ny",
        "property float nz",
        "property float f_dc_0",
        "property float f_dc_1",
        "property float f_dc_2",
    ]
    for i in range(n_rest):
        lines.append(f"property float f_rest_{i}")
    lines.extend(
        [
            "property float opacity",
            "property float scale_0",
            "property float scale_1",
            "property float scale_2",
            "property float rot_0",
            "property float rot_1",
            "property float rot_2",
            "property float rot_3",
            "end_header\n",
        ]
    )
    header = "\n".join(lines).encode("ascii")

    cols = 17 + n_rest
    rec = np.zeros((n, cols), dtype="<f4")
    rec[:, 0:3] = cloud.positions
    rec[:, 6:9] = cloud.sh0
    off = 9
    if has_rest and cloud.sh_rest is not None:
        # 3DGS PLY stores f_rest channel-major: [R_0..R_{K-1}, G_0..G_{K-1}, B_0..B_{K-1}]
        rec[:, off : off + n_rest] = np.transpose(cloud.sh_rest, (0, 2, 1)).reshape(n, n_rest)
        off += n_rest
    a_clip = np.clip(cloud.alphas, 1e-4, 1.0 - 1e-4)
    rec[:, off] = np.log(a_clip / (1.0 - a_clip))
    rec[:, off + 1 : off + 4] = cloud.scales_log
    # PLY stores rot_0..3 as (w, x, y, z)
    rec[:, off + 4] = cloud.rotations_xyzw[:, 3]
    rec[:, off + 5 : off + 8] = cloud.rotations_xyzw[:, 0:3]
    return header + rec.tobytes()


def write_3dgs_ply(path: Path, cloud: SpzCloud) -> bytes:
    """Atomically write a 3DGS SpzCloud as binary little-endian PLY."""
    blob = export_spz_as_ply_bytes(cloud)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(blob)
    tmp.replace(path)
    return blob


def _parse_ply_vertex_table(raw: bytes) -> tuple[np.ndarray, int]:
    """Parse binary_little_endian or ASCII PLY vertex element into a structured numpy array."""
    marker = b"end_header\n"
    idx = raw.find(marker)
    if idx < 0:
        marker = b"end_header\r\n"
        idx = raw.find(marker)
    if idx < 0:
        raise ValueError("Invalid PLY: missing end_header.")
    hdr_text = raw[:idx].decode("ascii", errors="strict")
    body = raw[idx + len(marker) :]

    fmt: str | None = None
    n_verts: int | None = None
    in_vertex = False
    fields: list[tuple[str, str]] = []
    for line in hdr_text.splitlines():
        parts = line.strip().split()
        if not parts:
            continue
        if parts[0] == "format" and len(parts) >= 2:
            fmt = parts[1]
        elif parts[0] == "element":
            in_vertex = parts[1] == "vertex"
            if in_vertex:
                n_verts = int(parts[2])
        elif parts[0] == "property" and in_vertex:
            if parts[1] == "list":
                raise ValueError("List properties on vertex element are not supported.")
            ptype, pname = parts[1], parts[2]
            if ptype not in _PLY_TYPE_MAP:
                raise ValueError(f"Unsupported PLY property type: {ptype}")
            fields.append((pname, _PLY_TYPE_MAP[ptype][0]))

    if fmt is None or n_verts is None or not fields:
        raise ValueError("Malformed PLY header.")

    dtype = np.dtype(fields)
    if fmt == "binary_little_endian":
        needed = n_verts * dtype.itemsize
        if len(body) < needed:
            raise ValueError(f"Truncated binary PLY body: {len(body)} < {needed}")
        arr = np.frombuffer(body[:needed], dtype=dtype).copy()
        return arr, n_verts
    if fmt == "ascii":
        rows = body.decode("ascii").splitlines()[:n_verts]
        if len(rows) < n_verts:
            raise ValueError(f"Truncated ASCII PLY: {len(rows)} < {n_verts}")
        arr = np.empty(n_verts, dtype=dtype)
        for i, row in enumerate(rows):
            vals = row.split()
            for (pname, dt), tok in zip(fields, vals):
                arr[pname][i] = float(tok) if "f" in dt else int(tok)
        return arr, n_verts
    raise ValueError(f"Unsupported PLY format: {fmt}")


def read_3dgs_ply(path: Path) -> SpzCloud:
    """Read a binary_little_endian or ASCII 3DGS PLY (from gsplat, brush, or spz_io) into SpzCloud."""
    arr, n = _parse_ply_vertex_table(path.read_bytes())
    names = set(arr.dtype.names or ())
    if not {"x", "y", "z"}.issubset(names):
        raise ValueError(f"{path.name}: missing x/y/z vertex properties.")

    positions = np.column_stack([arr["x"], arr["y"], arr["z"]]).astype(np.float32)

    if {"f_dc_0", "f_dc_1", "f_dc_2"}.issubset(names):
        sh0 = np.column_stack([arr["f_dc_0"], arr["f_dc_1"], arr["f_dc_2"]]).astype(np.float32)
        rgb = np.clip(0.5 + SH_C0 * sh0, 0.0, 1.0).astype(np.float32)
    elif {"red", "green", "blue"}.issubset(names):
        rgb = np.column_stack([arr["red"], arr["green"], arr["blue"]]).astype(np.float32) / 255.0
        sh0 = ((rgb - 0.5) / SH_C0).astype(np.float32)
    else:
        rgb = np.full((n, 3), 0.5, dtype=np.float32)
        sh0 = np.zeros((n, 3), dtype=np.float32)

    rest_names = sorted(
        (nm for nm in names if nm.startswith("f_rest_")),
        key=lambda s: int(s.split("_")[-1]),
    )
    sh_rest: np.ndarray | None = None
    sh_degree = 0
    if rest_names:
        if len(rest_names) % 3 != 0:
            raise ValueError(f"{path.name}: f_rest count ({len(rest_names)}) not divisible by 3.")
        sh_dim = len(rest_names) // 3
        sh_degree = sh_degree_for_dim(sh_dim)
        flat = np.column_stack([arr[nm] for nm in rest_names]).astype(np.float32)
        # Convert PLY channel-major (N, 3, sh_dim) -> canonical (N, sh_dim, 3)
        sh_rest = np.transpose(flat.reshape(n, 3, sh_dim), (0, 2, 1)).copy()

    if "opacity" in names:
        logit = np.clip(arr["opacity"].astype(np.float32), -20.0, 20.0)
        alphas = (1.0 / (1.0 + np.exp(-logit))).astype(np.float32)
    else:
        alphas = np.ones(n, dtype=np.float32)

    if {"scale_0", "scale_1", "scale_2"}.issubset(names):
        scales_log = np.column_stack([arr["scale_0"], arr["scale_1"], arr["scale_2"]]).astype(np.float32)
    else:
        scales_log = np.full((n, 3), -4.5, dtype=np.float32)

    if {"rot_0", "rot_1", "rot_2", "rot_3"}.issubset(names):
        # PLY (w, x, y, z) -> SpzCloud (x, y, z, w)
        q = np.column_stack([arr["rot_1"], arr["rot_2"], arr["rot_3"], arr["rot_0"]]).astype(np.float32)
        norms = np.linalg.norm(q, axis=1, keepdims=True)
        rotations_xyzw = (q / np.where(norms > 1e-8, norms, 1.0)).astype(np.float32)
    else:
        rotations_xyzw = np.zeros((n, 4), dtype=np.float32)
        rotations_xyzw[:, 3] = 1.0

    return SpzCloud(
        version=3,
        num_points=n,
        sh_degree=sh_degree,
        fractional_bits=12,
        antialiased=False,
        positions=positions,
        scales_log=scales_log,
        rotations_xyzw=rotations_xyzw,
        alphas=alphas,
        sh0=sh0,
        rgb=rgb,
        sh_rest=sh_rest,
    )


def write_pointcloud_ply(
    path: Path,
    positions: np.ndarray,
    rgb_u8: np.ndarray,
    classification: np.ndarray | None = None,
) -> bytes:
    """Write a compact binary little-endian RGB (+ optional ASPRS classification) point-cloud PLY."""
    pos = np.ascontiguousarray(positions, dtype="<f4")
    rgb = np.ascontiguousarray(rgb_u8, dtype="u1")
    n = len(pos)
    if pos.ndim != 2 or pos.shape[1] != 3 or rgb.shape != (n, 3):
        raise ValueError(f"Expected positions (N,3) and rgb_u8 (N,3), got {pos.shape} and {rgb.shape}.")

    fields: list[tuple[str, str]] = [
        ("x", "<f4"),
        ("y", "<f4"),
        ("z", "<f4"),
        ("red", "u1"),
        ("green", "u1"),
        ("blue", "u1"),
    ]
    lines = [
        "ply",
        "format binary_little_endian 1.0",
        f"element vertex {n}",
        "property float x",
        "property float y",
        "property float z",
        "property uchar red",
        "property uchar green",
        "property uchar blue",
    ]
    if classification is not None:
        cls = np.ascontiguousarray(classification, dtype="u1").reshape(-1)
        if len(cls) != n:
            raise ValueError(f"classification length {len(cls)} != {n}")
        fields.append(("classification", "u1"))
        lines.append("property uchar classification")
    else:
        cls = None
    lines.append("end_header\n")

    rec = np.empty(n, dtype=np.dtype(fields))
    rec["x"] = pos[:, 0]
    rec["y"] = pos[:, 1]
    rec["z"] = pos[:, 2]
    rec["red"] = rgb[:, 0]
    rec["green"] = rgb[:, 1]
    rec["blue"] = rgb[:, 2]
    if cls is not None:
        rec["classification"] = cls

    blob = "\n".join(lines).encode("ascii") + rec.tobytes()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(blob)
    tmp.replace(path)
    return blob


def read_pointcloud_ply(path: Path) -> dict[str, np.ndarray]:
    """Read an RGB (+ optional classification) point-cloud PLY written by write_pointcloud_ply."""
    arr, _ = _parse_ply_vertex_table(path.read_bytes())
    names = set(arr.dtype.names or ())
    out: dict[str, np.ndarray] = {
        "positions": np.column_stack([arr["x"], arr["y"], arr["z"]]).astype(np.float32),
    }
    if {"red", "green", "blue"}.issubset(names):
        out["rgb_u8"] = np.column_stack([arr["red"], arr["green"], arr["blue"]]).astype(np.uint8)
    if "classification" in names:
        out["classification"] = arr["classification"].astype(np.uint8)
    return out


def encode_png_rgb(rgb_u8: np.ndarray) -> bytes:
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
    up_axis: str = "enu_yup_rhs",
) -> dict[str, Any]:
    """Compute clean right-side-up framing and 4 representative viewpoints."""
    ref_pts = cloud.positions.astype(np.float64)
    lo, hi = np.percentile(ref_pts, [10, 90], axis=0)
    core = ref_pts[np.all((ref_pts >= lo) & (ref_pts <= hi), axis=1)]
    target = np.median(core if len(core) >= 20 else ref_pts, axis=0)
    span = max(float(np.linalg.norm(hi - lo)), 1.0)

    if up_axis == "enu_yup_rhs":
        up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    elif up_axis == "colmap_ydown":
        up = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    else:
        up = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    views: list[dict[str, Any]] = []
    if camera_centers is not None and len(camera_centers) >= 4:
        cams = np.asarray(camera_centers, dtype=np.float64)
        c_mean = cams.mean(axis=0)
        centered = cams - c_mean
        _, _, vh = np.linalg.svd(centered, full_matrices=False)
        axis = vh[0]
        if float(np.dot(cams[-1] - cams[0], axis)) < 0.0:
            axis = -axis
        cams_ord = cams[np.argsort(centered @ axis)]
        mean_dir = c_mean - target
        dist_m = max(float(np.linalg.norm(mean_dir)), 0.35 * span)
        dir_u = mean_dir / max(float(np.linalg.norm(mean_dir)), 1e-6)
        overview_eye = target + dir_u * (dist_m * 1.35) + up * (0.35 * dist_m)
        views = [
            {"name": "00_start", "eye": cams_ord[0].tolist(), "target": target.tolist()},
            {"name": "01_mid_a", "eye": cams_ord[len(cams_ord) // 3].tolist(), "target": target.tolist()},
            {"name": "02_mid_b", "eye": cams_ord[(2 * len(cams_ord)) // 3].tolist(), "target": target.tolist()},
            {"name": "03_overview", "eye": (0.5 * cams_ord[-1] + 0.5 * overview_eye).tolist(), "target": target.tolist()},
        ]
    else:
        r = 0.85 * span
        for i, ang in enumerate((0.0, 60.0, 120.0, 210.0)):
            rad = math.radians(ang)
            if abs(up[2]) > 0.5:
                eye = target + np.array([r * math.cos(rad), r * math.sin(rad), 0.3 * r])
            else:
                eye = target + np.array([r * math.sin(rad), up[1] * 0.25 * r, r * math.cos(rad)])
            views.append({"name": f"0{i}_orbit_{int(ang)}deg", "eye": eye.tolist(), "target": target.tolist()})

    return {"up": up.tolist(), "target": target.tolist(), "robust_span": round(span, 3), "views": views}


def _look_at_w2c(eye: np.ndarray, target: np.ndarray, up: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    fwd = target - eye
    fn = float(np.linalg.norm(fwd))
    fwd = np.array([0.0, 0.0, 1.0]) if fn < 1e-6 else fwd / fn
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
    sorted_scales = np.sort(cloud.scales_log[vis][in_frust], axis=1)
    eff_log_scale = 0.5 * (sorted_scales[:, 1] + sorted_scales[:, 2])
    world_r = np.exp(np.clip(eff_log_scale, -10.0, 3.5)).astype(np.float32)
    px_r = np.clip(1.95 * fx * world_r / z_v, 0.8, 7.5)

    r_bucket = np.zeros(len(z_v), dtype=np.int32)
    r_bucket[px_r >= 1.0] = 1
    r_bucket[px_r >= 1.85] = 2
    r_bucket[px_r >= 3.0] = 3
    r_bucket[px_r >= 4.8] = 5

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
        su, sv = u_i[a0:a1], v_i[a0:a1]
        srgb, salp, srb = rgb_v[a0:a1], alpha_v[a0:a1], r_bucket[a0:a1]

        for rad in (0, 1, 2, 3, 5):
            mask_r = srb == rad
            if not np.any(mask_r):
                continue
            bu, bv, brgb, balp = su[mask_r], sv[mask_r], srgb[mask_r], salp[mask_r]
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

        occ = 1.0 - np.exp(-slab_w)
        nz = slab_w > 1e-6
        mean_col = np.zeros_like(slab_rgb)
        mean_col[nz] = slab_rgb[nz] / slab_w[nz, None]
        canvas = mean_col * occ[:, :, None] + canvas * (1.0 - occ[:, :, None])

    return np.clip(np.rint(canvas * 255.0), 0, 255).astype(np.uint8)


def render_spz_previews(
    splat_path: Path,
    out_dir: Path,
    camera_centers: np.ndarray | None = None,
    up_axis: str = "enu_yup_rhs",
    width: int = 640,
    height: int = 360,
) -> dict[str, Any]:
    """Decode a `.spz` or `.ply` Gaussian cloud and render 4 headless PNG views + 2x2 contact sheet."""
    cloud = read_3dgs_ply(splat_path) if splat_path.suffix.lower() == ".ply" else load_spz(splat_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    framing = estimate_viewer_framing(cloud, camera_centers=camera_centers, up_axis=up_axis)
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
        png_bytes = encode_png_rgb(img)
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

    pad = 4
    sheet = np.full((height * 2 + pad, width * 2 + pad, 3), 18, dtype=np.uint8)
    coords = [(0, 0), (0, width + pad), (height + pad, 0), (height + pad, width + pad)]
    for img, (y0, x0) in zip(rendered_imgs[:4], coords):
        sheet[y0 : y0 + height, x0 : x0 + width] = img
    sheet_bytes = encode_png_rgb(sheet)
    sheet_path = out_dir / "preview_sheet.png"
    sheet_path.write_bytes(sheet_bytes)

    return {
        "num_points": cloud.num_points,
        "sh_degree": cloud.sh_degree,
        "framing": framing,
        "contact_sheet": {
            "file": sheet_path.name,
            "sha256": hashlib.sha256(sheet_bytes).hexdigest(),
            "width": int(sheet.shape[1]),
            "height": int(sheet.shape[0]),
        },
        "previews": preview_files,
    }
