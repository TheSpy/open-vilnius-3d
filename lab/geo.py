"""Coordinate transforms between LKS94/LAS07 (EPSG:3346), WGS84 (EPSG:4326), and local Y-up ENU (`enu_yup_rhs`).

Canonical local metric world frame (`enu_yup_rhs`, right-handed glTF / Three.js):
  +X = East (m)  = E - E0
  +Y = Up (m)    = Z_las07 - Z0
  -Z = North (m) => z = -(N - N0)
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from pyproj import Transformer

_TF_3346_TO_4326 = Transformer.from_crs("EPSG:3346", "EPSG:4326", always_xy=True)
_TF_4326_TO_3346 = Transformer.from_crs("EPSG:4326", "EPSG:3346", always_xy=True)


@dataclass(frozen=True)
class ENUOrigin:
    """Metric origin in EPSG:3346 + LAS07 orthometric height (m)."""

    e: float = 582500.0
    n: float = 6061780.0
    z_las07: float = 103.0


DEFAULT_ORIGIN = ENUOrigin(e=582500.0, n=6061780.0, z_las07=103.0)


def lks94_to_wgs84(easting: float, northing: float) -> tuple[float, float]:
    """Convert EPSG:3346 (E, N) meters to WGS84 (lon, lat) degrees."""
    lon, lat = _TF_3346_TO_4326.transform(easting, northing)
    return float(lon), float(lat)


def wgs84_to_lks94(lon: float, lat: float) -> tuple[float, float]:
    """Convert WGS84 (lon, lat) degrees to EPSG:3346 (E, N) meters."""
    e, n = _TF_4326_TO_3346.transform(lon, lat)
    return float(e), float(n)


def lks94_to_enu_yup(pts_enz: np.ndarray, origin: ENUOrigin = DEFAULT_ORIGIN) -> np.ndarray:
    """Transform EPSG:3346+LAS07 (E, N, Z) -> right-handed glTF/Three.js Y-up ENU (X=E-E0, Y=Z-Z0, Z=-(N-N0))."""
    arr = np.asarray(pts_enz, dtype=np.float64)
    single = arr.ndim == 1
    if single:
        if arr.shape != (3,):
            raise ValueError(f"Expected (3,) or (N, 3) array, got {arr.shape}.")
        arr = arr[None, :]
    elif arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"Expected (3,) or (N, 3) array, got {arr.shape}.")
    out = np.empty_like(arr, dtype=np.float64)
    out[:, 0] = arr[:, 0] - origin.e
    out[:, 1] = arr[:, 2] - origin.z_las07
    out[:, 2] = -(arr[:, 1] - origin.n)
    return out[0] if single else out


def enu_yup_to_lks94(pts_xyz: np.ndarray, origin: ENUOrigin = DEFAULT_ORIGIN) -> np.ndarray:
    """Inverse transform: right-handed glTF/Three.js Y-up ENU (X, Y, Z) -> EPSG:3346+LAS07 (E, N, Z)."""
    arr = np.asarray(pts_xyz, dtype=np.float64)
    single = arr.ndim == 1
    if single:
        if arr.shape != (3,):
            raise ValueError(f"Expected (3,) or (N, 3) array, got {arr.shape}.")
        arr = arr[None, :]
    elif arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"Expected (3,) or (N, 3) array, got {arr.shape}.")
    out = np.empty_like(arr, dtype=np.float64)
    out[:, 0] = arr[:, 0] + origin.e
    out[:, 1] = origin.n - arr[:, 2]
    out[:, 2] = arr[:, 1] + origin.z_las07
    return out[0] if single else out


def wgs84_to_enu_yup(
    lon: float, lat: float, z_las07_m: float, origin: ENUOrigin = DEFAULT_ORIGIN
) -> tuple[float, float, float]:
    """Convert WGS84 (lon, lat) + LAS07 height (m) to local `enu_yup_rhs` (X, Y, Z) meters."""
    e, n = wgs84_to_lks94(lon, lat)
    p = lks94_to_enu_yup(np.array([e, n, z_las07_m], dtype=np.float64), origin=origin)
    return float(p[0]), float(p[1]), float(p[2])


def enu_yup_to_wgs84(
    x: float, y: float, z: float, origin: ENUOrigin = DEFAULT_ORIGIN
) -> tuple[float, float, float]:
    """Convert local `enu_yup_rhs` (X, Y, Z) meters to WGS84 (lon, lat) + LAS07 height (m)."""
    enz = enu_yup_to_lks94(np.array([x, y, z], dtype=np.float64), origin=origin)
    lon, lat = lks94_to_wgs84(float(enz[0]), float(enz[1]))
    return lon, lat, float(enz[2])


def lks94_to_enu_4x4(origin: ENUOrigin = DEFAULT_ORIGIN) -> np.ndarray:
    """Return exact right-handed 4x4 matrix mapping [E, N, Z, 1]^T -> [X, Y, Z_enu, 1]^T."""
    return np.array(
        [
            [1.0, 0.0, 0.0, -origin.e],
            [0.0, 0.0, 1.0, -origin.z_las07],
            [0.0, -1.0, 0.0, origin.n],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def enu_to_lks94_4x4(origin: ENUOrigin = DEFAULT_ORIGIN) -> np.ndarray:
    """Return exact inverse 4x4 matrix mapping [X, Y, Z_enu, 1]^T -> [E, N, Z, 1]^T."""
    return np.array(
        [
            [1.0, 0.0, 0.0, origin.e],
            [0.0, 0.0, -1.0, origin.n],
            [0.0, 1.0, 0.0, origin.z_las07],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def sha256_file(path: Path) -> str:
    """Stream SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
