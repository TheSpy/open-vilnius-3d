#!/usr/bin/env python3
"""Sync SHA-256-verified published 3DGS release scans into static viewer/data/scans/ for GitHub Pages.

Keeps binary .spz scans completely out of Git history:
  - config/published_scans.json stores only small JSON metadata, human GDPR clearance, CC-BY-4.0 license,
    and SHA-256-pinned GitHub Release URLs.
  - At GitHub Pages deploy time (or local dev), this script downloads each release asset from allowlisted
    GitHub Release hosts, verifies exact size + SHA-256 + SPZ-to-align_pts consistency, computes COLMAP
    viewer framing, and writes same-origin viewer/data/scans/index.json + <scan_id>/{<scan_id>.spz,meta.json}.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import io
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

from pipeline.review_scan import (
    VILNIUS_ENU_CONVENTION,
    VILNIUS_ENU_ORIGIN_WGS84,
    extract_camera_up_prior,
)
from pipeline.spz_preview import estimate_viewer_framing, load_spz_bytes, verify_spz_against_align_pts
from pipeline.validate_schemas import strict_json_loads

ROOT = Path(__file__).resolve().parent.parent
SCAN_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{3,63}$")
CORRIDOR_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{2,63}$")
RELEASE_TAG_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{1,63}$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
ASSET_FILENAME_RE = re.compile(r"^[a-z0-9][a-z0-9_.-]{2,120}$")

ALLOWED_RELEASE_URL_PREFIX = "https://github.com/TheSpy/open-vilnius-3d/releases/download/"
ALLOWED_RELEASE_PAGE_PREFIX = "https://github.com/TheSpy/open-vilnius-3d/releases/tag/"
ALLOWED_REDIRECT_HOSTS = frozenset(
    {
        "github.com",
        "objects.githubusercontent.com",
        "release-assets.githubusercontent.com",
    }
)
REQUIRED_ASSET_KEYS = ("spz", "sparse_cams", "align_pts", "camera_centers")
MAX_SPZ_BYTES = 25 * 1024 * 1024
MAX_AUX_BYTES = 10 * 1024 * 1024
MAX_TOTAL_PAGES_SPZ_BYTES = 700 * 1024 * 1024


class _AllowlistedRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Allow GitHub Release redirects only to HTTPS allowlisted GitHub asset hosts."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        parsed = urllib.parse.urlparse(newurl)
        host = (parsed.hostname or "").lower()
        if parsed.scheme != "https" or host not in ALLOWED_REDIRECT_HOSTS:
            raise ValueError(f"Disallowed redirect target during release asset download: {parsed.scheme}://{host}")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _validate_iso_date(value: Any, field: str) -> str:
    if not isinstance(value, str) or not DATE_RE.fullmatch(value):
        raise ValueError(f"{field} must be YYYY-MM-DD, got {value!r}.")
    dt.date.fromisoformat(value)
    return value


def _validate_wgs84_pair(pair: Any, field: str) -> list[float]:
    if (
        not isinstance(pair, list)
        or len(pair) != 2
        or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in pair)
    ):
        raise ValueError(f"{field} must be [lon, lat].")
    lon, lat = float(pair[0]), float(pair[1])
    if not (np.isfinite(lon) and np.isfinite(lat) and -180.0 <= lon <= 180.0 and -90.0 <= lat <= 90.0):
        raise ValueError(f"{field} coordinates out of WGS84 bounds: {pair!r}.")
    return [lon, lat]


def _validate_optional_path_wgs84(value: Any, field: str, max_vertices: int = 500) -> list[list[float]] | None:
    if value is None:
        return None
    if not isinstance(value, list) or len(value) < 2 or len(value) > max_vertices:
        raise ValueError(f"{field} must be a list of 2..{max_vertices} [lon, lat] coordinates.")
    return [_validate_wgs84_pair(pt, f"{field}[{i}]") for i, pt in enumerate(value)]


def _validate_optional_corridor_fields(entry: dict[str, Any], idx: int, scan_id: str) -> None:
    for link_field in ("prev_scan_id", "next_scan_id"):
        target = entry.get(link_field)
        if target is None:
            continue
        if not isinstance(target, str) or not SCAN_ID_RE.fullmatch(target):
            raise ValueError(f"scans[{idx}] ({scan_id}) {link_field} is invalid: {target!r}.")
        if target == scan_id:
            raise ValueError(f"scans[{idx}] ({scan_id}) {link_field} cannot reference itself.")

    prev_id = entry.get("prev_scan_id")
    next_id = entry.get("next_scan_id")
    if prev_id is not None and next_id is not None and prev_id == next_id:
        raise ValueError(
            f"scans[{idx}] ({scan_id}) prev_scan_id and next_scan_id cannot reference the same scan {prev_id!r}."
        )

    corridor_id = entry.get("corridor_id")
    if corridor_id is not None:
        if not isinstance(corridor_id, str) or not CORRIDOR_ID_RE.fullmatch(corridor_id):
            raise ValueError(f"scans[{idx}] ({scan_id}) corridor_id is invalid: {corridor_id!r}.")

    corridor_label = entry.get("corridor_label")
    if corridor_label is not None:
        if (
            not isinstance(corridor_label, str)
            or not corridor_label.strip()
            or len(corridor_label) > 120
            or any(ord(ch) < 32 for ch in corridor_label)
        ):
            raise ValueError(f"scans[{idx}] ({scan_id}) corridor_label is invalid: {corridor_label!r}.")


def _validate_corridor_graph(scans: list[dict[str, Any]]) -> None:
    """Fail-closed referential and bidirectional symmetry checks across corridor-linked scans."""
    by_id = {entry["scan_id"]: entry for entry in scans}
    for entry in scans:
        sid = entry["scan_id"]
        prev_id = entry.get("prev_scan_id")
        next_id = entry.get("next_scan_id")
        cid = entry.get("corridor_id")

        if prev_id is not None:
            if prev_id not in by_id:
                raise ValueError(f"Scan {sid!r} prev_scan_id references unknown scan_id {prev_id!r}.")
            prev_entry = by_id[prev_id]
            if prev_entry.get("next_scan_id") != sid:
                raise ValueError(
                    f"Asymmetric corridor link: {sid!r}.prev_scan_id is {prev_id!r}, "
                    f"but {prev_id!r}.next_scan_id is {prev_entry.get('next_scan_id')!r}."
                )
            prev_cid = prev_entry.get("corridor_id")
            if cid is not None and prev_cid is not None and cid != prev_cid:
                raise ValueError(
                    f"Corridor ID mismatch between linked scans {prev_id!r} ({prev_cid!r}) and {sid!r} ({cid!r})."
                )

        if next_id is not None:
            if next_id not in by_id:
                raise ValueError(f"Scan {sid!r} next_scan_id references unknown scan_id {next_id!r}.")
            next_entry = by_id[next_id]
            if next_entry.get("prev_scan_id") != sid:
                raise ValueError(
                    f"Asymmetric corridor link: {sid!r}.next_scan_id is {next_id!r}, "
                    f"but {next_id!r}.prev_scan_id is {next_entry.get('prev_scan_id')!r}."
                )
            next_cid = next_entry.get("corridor_id")
            if cid is not None and next_cid is not None and cid != next_cid:
                raise ValueError(
                    f"Corridor ID mismatch between linked scans {sid!r} ({cid!r}) and {next_id!r} ({next_cid!r})."
                )


ALLOWED_QUALITY_TIERS = frozenset({"A", "B", "C"})
ALLOWED_GEOMETRY_GATES = frozenset({"PASS", "FAIL", "HOLD", "PENDING"})
DEFAULT_TIER_A_NOTE = "Geometry alignment and held-out reconstruction quality verified."
DEFAULT_TIER_B_NOTE = "Visual preview only — geometry alignment and held-out quality are not yet verified."
DEFAULT_TIER_B_FAIL_NOTE = "Visual preview only — geometry alignment gate failed; not a metric city model."


def _validate_optional_quality_fields(entry: dict[str, Any], idx: int, scan_id: str) -> dict[str, Any]:
    """Validate optional quality_tier (A verified / B visual preview / C rejected) fail-closed."""
    raw_tier = entry.get("quality_tier")
    if raw_tier is not None:
        if not isinstance(raw_tier, str) or raw_tier not in ALLOWED_QUALITY_TIERS:
            raise ValueError(
                f"scans[{idx}] ({scan_id}) quality_tier must be one of 'A', 'B', 'C', got {raw_tier!r}."
            )
        if raw_tier == "C":
            raise ValueError(
                f"scans[{idx}] ({scan_id}) has quality_tier 'C' (rejected) and cannot be published."
            )

    raw_note = entry.get("quality_note")
    if raw_note is not None:
        if (
            not isinstance(raw_note, str)
            or not raw_note.strip()
            or len(raw_note) > 200
            or any(ord(ch) < 32 for ch in raw_note)
        ):
            raise ValueError(f"scans[{idx}] ({scan_id}) quality_note is invalid: {raw_note!r}.")

    raw_ev = entry.get("quality_evidence")
    norm_ev: dict[str, Any] | None = None
    if raw_ev is not None:
        if not isinstance(raw_ev, dict):
            raise ValueError(f"scans[{idx}] ({scan_id}) quality_evidence must be an object.")
        gate = raw_ev.get("geometry_gate")
        if gate is not None:
            if not isinstance(gate, str) or gate not in ALLOWED_GEOMETRY_GATES:
                raise ValueError(
                    f"scans[{idx}] ({scan_id}) quality_evidence.geometry_gate invalid: {gate!r}."
                )
        psnr = raw_ev.get("heldout_masked_psnr_db")
        if psnr is not None:
            if isinstance(psnr, bool) or not isinstance(psnr, (int, float)) or not np.isfinite(float(psnr)) or float(psnr) <= 0.0:
                raise ValueError(
                    f"scans[{idx}] ({scan_id}) quality_evidence.heldout_masked_psnr_db must be > 0, got {psnr!r}."
                )
        ssim = raw_ev.get("heldout_masked_ssim")
        if ssim is not None:
            if isinstance(ssim, bool) or not isinstance(ssim, (int, float)) or not np.isfinite(float(ssim)) or not (0.0 <= float(ssim) <= 1.0):
                raise ValueError(
                    f"scans[{idx}] ({scan_id}) quality_evidence.heldout_masked_ssim must be in [0, 1], got {ssim!r}."
                )
        h_cnt = raw_ev.get("heldout_frame_count")
        if h_cnt is not None:
            if isinstance(h_cnt, bool) or not isinstance(h_cnt, int) or h_cnt < 0:
                raise ValueError(
                    f"scans[{idx}] ({scan_id}) quality_evidence.heldout_frame_count must be int >= 0, got {h_cnt!r}."
                )
        norm_ev = {
            k: v
            for k, v in (
                ("geometry_gate", gate),
                ("heldout_masked_psnr_db", round(float(psnr), 4) if psnr is not None else None),
                ("heldout_masked_ssim", round(float(ssim), 6) if ssim is not None else None),
                ("heldout_frame_count", int(h_cnt) if h_cnt is not None else None),
            )
            if v is not None
        }

    if raw_tier == "A":
        if not norm_ev or norm_ev.get("geometry_gate") != "PASS":
            raise ValueError(
                f"scans[{idx}] ({scan_id}) quality_tier 'A' requires quality_evidence.geometry_gate == 'PASS'."
            )
        if "heldout_masked_psnr_db" not in norm_ev or int(norm_ev.get("heldout_frame_count", 0)) < 1:
            raise ValueError(
                f"scans[{idx}] ({scan_id}) quality_tier 'A' requires heldout_masked_psnr_db and heldout_frame_count >= 1."
            )
        return {
            "quality_tier": "A",
            "quality_status": "verified",
            "quality_label": "Tier A · Verified",
            "quality_note": raw_note.strip() if isinstance(raw_note, str) else DEFAULT_TIER_A_NOTE,
            "quality_evidence": norm_ev,
        }

    # Unverified or explicit Tier B defaults fail-closed to honest visual preview
    default_b_note = (
        DEFAULT_TIER_B_FAIL_NOTE
        if (norm_ev and norm_ev.get("geometry_gate") == "FAIL")
        else DEFAULT_TIER_B_NOTE
    )
    return {
        "quality_tier": "B",
        "quality_status": "visual_preview",
        "quality_label": "Tier B · Visual preview",
        "quality_note": raw_note.strip() if isinstance(raw_note, str) else default_b_note,
        "quality_evidence": norm_ev,
    }


def _validate_optional_alignment_fields(entry: dict[str, Any], idx: int, scan_id: str) -> dict[str, Any]:
    """Fail-closed validation of optional Game 2 / ENU world-placement fields in published_scans.json."""
    raw_mat = entry.get("world_transform_enu_4x4")
    norm_mat: list[float] | None = None
    mat_scale: float | None = None
    if raw_mat is not None:
        if (
            not isinstance(raw_mat, list)
            or len(raw_mat) != 16
            or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in raw_mat)
        ):
            raise ValueError(
                f"scans[{idx}] ({scan_id}) world_transform_enu_4x4 must be a 16-element numeric row-major array."
            )
        arr = np.asarray(raw_mat, dtype=np.float64).reshape(4, 4)
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"scans[{idx}] ({scan_id}) world_transform_enu_4x4 contains non-finite values.")
        if not np.allclose(arr[3], [0.0, 0.0, 0.0, 1.0], atol=1e-6):
            raise ValueError(
                f"scans[{idx}] ({scan_id}) world_transform_enu_4x4 bottom row must be [0, 0, 0, 1] (row-major)."
            )
        upper = arr[:3, :3]
        det = float(np.linalg.det(upper))
        if det <= 1e-9:
            raise ValueError(
                f"scans[{idx}] ({scan_id}) world_transform_enu_4x4 upper 3x3 determinant must be > 0, got {det:.6g}."
            )
        sv = np.linalg.svd(upper, compute_uv=False)
        if float(sv[-1]) <= 1e-6 or (float(sv[0]) / float(sv[-1])) > 1.05:
            raise ValueError(
                f"scans[{idx}] ({scan_id}) world_transform_enu_4x4 upper 3x3 must be an isotropic Sim(3) transform."
            )
        mat_scale = float(np.cbrt(det))
        if not (0.01 < mat_scale <= 200.0):
            raise ValueError(
                f"scans[{idx}] ({scan_id}) world_transform_enu_4x4 derived scale ({mat_scale:.6g}) outside (0.01, 200.0]."
            )
        norm_mat = [round(float(v), 6) for v in arr.ravel()]

    raw_origin = entry.get("world_transform_enu_origin_wgs84")
    if raw_origin is not None:
        expected_orig = [round(float(VILNIUS_ENU_ORIGIN_WGS84[0]), 6), round(float(VILNIUS_ENU_ORIGIN_WGS84[1]), 6)]
        pair = _validate_wgs84_pair(raw_origin, f"scans[{idx}] ({scan_id}) world_transform_enu_origin_wgs84")
        if abs(pair[0] - expected_orig[0]) > 1e-6 or abs(pair[1] - expected_orig[1]) > 1e-6:
            raise ValueError(
                f"scans[{idx}] ({scan_id}) world_transform_enu_origin_wgs84 {pair!r} must equal {expected_orig!r}."
            )
    raw_conv = entry.get("world_transform_enu_convention")
    if raw_conv is not None and raw_conv != VILNIUS_ENU_CONVENTION:
        raise ValueError(
            f"scans[{idx}] ({scan_id}) world_transform_enu_convention {raw_conv!r} must equal {VILNIUS_ENU_CONVENTION!r}."
        )

    raw_scale = entry.get("scale_to_meters")
    norm_scale: float | None = None
    if raw_scale is not None:
        if (
            isinstance(raw_scale, bool)
            or not isinstance(raw_scale, (int, float))
            or not np.isfinite(float(raw_scale))
            or not (0.01 < float(raw_scale) <= 200.0)
        ):
            raise ValueError(
                f"scans[{idx}] ({scan_id}) scale_to_meters must be in (0.01, 200.0], got {raw_scale!r}."
            )
        norm_scale = round(float(raw_scale), 6)
        if mat_scale is not None and abs(mat_scale - norm_scale) / max(norm_scale, 1e-9) > 0.05:
            raise ValueError(
                f"scans[{idx}] ({scan_id}) scale_to_meters ({norm_scale}) disagrees with "
                f"world_transform_enu_4x4 scale ({mat_scale:.6f})."
            )
    elif mat_scale is not None:
        norm_scale = round(mat_scale, 6)

    raw_elev = entry.get("ground_elevation_las07_m")
    norm_elev: float | None = None
    if raw_elev is not None:
        if (
            isinstance(raw_elev, bool)
            or not isinstance(raw_elev, (int, float))
            or not np.isfinite(float(raw_elev))
            or not (-50.0 <= float(raw_elev) <= 500.0)
        ):
            raise ValueError(
                f"scans[{idx}] ({scan_id}) ground_elevation_las07_m must be in [-50, 500], got {raw_elev!r}."
            )
        norm_elev = round(float(raw_elev), 3)

    raw_bldgs = entry.get("linked_building_ids")
    norm_bldgs: list[str] | None = None
    if raw_bldgs is not None:
        if not isinstance(raw_bldgs, list) or len(raw_bldgs) > 500:
            raise ValueError(f"scans[{idx}] ({scan_id}) linked_building_ids must be a list of <= 500 IDs.")
        seen_b: set[str] = set()
        cleaned_b: list[str] = []
        for b_idx, bid in enumerate(raw_bldgs):
            if (
                not isinstance(bid, str)
                or not bid.strip()
                or len(bid) > 128
                or any(ord(ch) < 32 for ch in bid)
            ):
                raise ValueError(f"scans[{idx}] ({scan_id}) linked_building_ids[{b_idx}] is invalid: {bid!r}.")
            if bid not in seen_b:
                seen_b.add(bid)
                cleaned_b.append(bid)
        norm_bldgs = cleaned_b

    raw_hw = entry.get("corridor_half_width_m")
    norm_hw: float | None = None
    if raw_hw is not None:
        if (
            isinstance(raw_hw, bool)
            or not isinstance(raw_hw, (int, float))
            or not np.isfinite(float(raw_hw))
            or not (1.0 <= float(raw_hw) <= 20.0)
        ):
            raise ValueError(
                f"scans[{idx}] ({scan_id}) corridor_half_width_m must be in [1.0, 20.0], got {raw_hw!r}."
            )
        norm_hw = round(float(raw_hw), 3)

    ov_start = entry.get("overlap_t_start")
    ov_end = entry.get("overlap_t_end")
    norm_ov_start: float | None = None
    norm_ov_end: float | None = None
    for fld, raw_v in (("overlap_t_start", ov_start), ("overlap_t_end", ov_end)):
        if raw_v is None:
            continue
        if (
            isinstance(raw_v, bool)
            or not isinstance(raw_v, (int, float))
            or not np.isfinite(float(raw_v))
            or not (0.0 <= float(raw_v) <= 1.0)
        ):
            raise ValueError(f"scans[{idx}] ({scan_id}) {fld} must be in [0.0, 1.0], got {raw_v!r}.")
        if fld == "overlap_t_start":
            norm_ov_start = round(float(raw_v), 4)
        else:
            norm_ov_end = round(float(raw_v), 4)
    if norm_ov_start is not None and norm_ov_end is not None and norm_ov_start >= norm_ov_end:
        raise ValueError(
            f"scans[{idx}] ({scan_id}) overlap_t_start ({norm_ov_start}) must be < overlap_t_end ({norm_ov_end})."
        )

    return {
        "world_transform_enu_4x4": norm_mat,
        "world_transform_enu_origin_wgs84": (
            [round(float(VILNIUS_ENU_ORIGIN_WGS84[0]), 6), round(float(VILNIUS_ENU_ORIGIN_WGS84[1]), 6)]
            if norm_mat is not None
            else None
        ),
        "world_transform_enu_convention": VILNIUS_ENU_CONVENTION if norm_mat is not None else None,
        "scale_to_meters": norm_scale,
        "ground_elevation_las07_m": norm_elev,
        "linked_building_ids": norm_bldgs,
        "corridor_half_width_m": norm_hw,
        "overlap_t_start": norm_ov_start,
        "overlap_t_end": norm_ov_end,
    }


def _reject_dot_segments(url: str, field: str) -> None:
    parsed = urllib.parse.urlparse(url)
    segs = [urllib.parse.unquote(s) for s in parsed.path.split("/")]
    if any(s in (".", "..") or "\\" in s for s in segs):
        raise ValueError(f"{field} contains forbidden path segment: {url!r}.")


def validate_published_catalog(catalog: Any) -> list[dict[str, Any]]:
    """Fail-closed validation of config/published_scans.json before any network or disk I/O."""
    if not isinstance(catalog, dict) or catalog.get("schema_version") != "1.0.0":
        raise ValueError("published_scans.json must be an object with schema_version == '1.0.0'.")
    scans = catalog.get("scans")
    if not isinstance(scans, list):
        raise ValueError("published_scans.json 'scans' must be a list.")

    seen_ids: set[str] = set()
    total_spz_bytes = 0
    for idx, entry in enumerate(scans):
        if not isinstance(entry, dict):
            raise ValueError(f"scans[{idx}] must be an object.")
        scan_id = entry.get("scan_id")
        if not isinstance(scan_id, str) or not SCAN_ID_RE.fullmatch(scan_id):
            raise ValueError(f"scans[{idx}].scan_id is invalid: {scan_id!r}.")
        if scan_id in seen_ids:
            raise ValueError(f"Duplicate scan_id in published catalog: {scan_id!r}.")
        seen_ids.add(scan_id)

        if entry.get("license") != "CC-BY-4.0":
            raise ValueError(f"scans[{idx}] ({scan_id}) must be licensed CC-BY-4.0, got {entry.get('license')!r}.")
        _validate_iso_date(entry.get("captured_at"), f"scans[{idx}].captured_at")

        signoff = entry.get("gdpr_signoff")
        if not isinstance(signoff, dict) or signoff.get("status") != "approved_zero_pii":
            raise ValueError(f"scans[{idx}] ({scan_id}) requires gdpr_signoff.status == 'approved_zero_pii'.")
        if not isinstance(signoff.get("reviewer"), str) or not signoff["reviewer"].strip():
            raise ValueError(f"scans[{idx}] ({scan_id}) requires non-empty gdpr_signoff.reviewer.")
        _validate_iso_date(signoff.get("signed_at"), f"scans[{idx}].gdpr_signoff.signed_at")

        release_tag = entry.get("release_tag")
        if not isinstance(release_tag, str) or not RELEASE_TAG_RE.fullmatch(release_tag):
            raise ValueError(f"scans[{idx}] ({scan_id}) release_tag is invalid: {release_tag!r}.")

        release_url = entry.get("release_url")
        expected_rel_url = f"{ALLOWED_RELEASE_PAGE_PREFIX}{release_tag}"
        if not isinstance(release_url, str) or release_url != expected_rel_url:
            raise ValueError(
                f"scans[{idx}] ({scan_id}) release_url must equal {expected_rel_url!r}, got {release_url!r}."
            )
        _reject_dot_segments(release_url, f"scans[{idx}].release_url")

        _validate_wgs84_pair(entry.get("gps_prior_wgs84"), f"scans[{idx}] ({scan_id}) gps_prior_wgs84")
        _validate_optional_path_wgs84(entry.get("path_wgs84"), f"scans[{idx}] ({scan_id}) path_wgs84")
        _validate_optional_corridor_fields(entry, idx, scan_id)
        _validate_optional_quality_fields(entry, idx, scan_id)
        _validate_optional_alignment_fields(entry, idx, scan_id)

        assets = entry.get("assets")
        if not isinstance(assets, dict):
            raise ValueError(f"scans[{idx}] ({scan_id}) missing assets object.")
        expected_asset_prefix = f"{ALLOWED_RELEASE_URL_PREFIX}{release_tag}/"
        for key in REQUIRED_ASSET_KEYS:
            meta = assets.get(key)
            if not isinstance(meta, dict):
                raise ValueError(f"scans[{idx}] ({scan_id}) missing required asset '{key}'.")
            fname = meta.get("filename")
            if not isinstance(fname, str) or not ASSET_FILENAME_RE.fullmatch(fname):
                raise ValueError(f"scans[{idx}].assets.{key}.filename invalid: {fname!r}.")
            url = meta.get("url")
            expected_url = f"{expected_asset_prefix}{fname}"
            if not isinstance(url, str) or url != expected_url:
                raise ValueError(
                    f"scans[{idx}].assets.{key}.url must equal {expected_url!r}, got {url!r}."
                )
            _reject_dot_segments(url, f"scans[{idx}].assets.{key}.url")
            sha = meta.get("sha256")
            if not isinstance(sha, str) or not SHA256_RE.fullmatch(sha):
                raise ValueError(f"scans[{idx}].assets.{key}.sha256 must be 64 lowercase hex chars.")
            sz = meta.get("size_bytes")
            cap = MAX_SPZ_BYTES if key == "spz" else MAX_AUX_BYTES
            if isinstance(sz, bool) or not isinstance(sz, int) or sz <= 0 or sz > cap:
                raise ValueError(f"scans[{idx}].assets.{key}.size_bytes {sz!r} outside (0, {cap}].")
            if key == "spz":
                total_spz_bytes += sz

    _validate_corridor_graph(scans)

    if total_spz_bytes > MAX_TOTAL_PAGES_SPZ_BYTES:
        raise ValueError(
            f"Published .spz total ({total_spz_bytes} bytes) exceeds Pages budget ({MAX_TOTAL_PAGES_SPZ_BYTES} bytes)."
        )
    return scans


def _verify_bytes_integrity(raw: bytes, expected_size: int, expected_sha: str, label: str) -> bytes:
    """Shared strict size + SHA-256 verifier used by both local-cache and network download paths."""
    if len(raw) > expected_size:
        raise ValueError(f"Asset {label} exceeded declared size_bytes ({len(raw)} > {expected_size}).")
    if len(raw) < expected_size:
        raise ValueError(f"Asset {label} truncated: got {len(raw)} bytes, expected {expected_size}.")
    actual_sha = hashlib.sha256(raw).hexdigest()
    if actual_sha != expected_sha:
        raise ValueError(f"Asset {label} SHA-256 mismatch: actual {actual_sha[:12]} != expected {expected_sha[:12]}.")
    return raw


def _fetch_verified_asset(
    asset: dict[str, Any],
    *,
    local_cache_dir: Path | None = None,
    timeout: int = 90,
    max_attempts: int = 3,
    retry_delay_sec: float = 1.0,
) -> bytes:
    expected_sha = str(asset["sha256"])
    expected_size = int(asset["size_bytes"])
    url = str(asset["url"])
    fname = str(asset["filename"])

    if local_cache_dir is not None:
        cached = (local_cache_dir / fname).resolve()
        cache_root = local_cache_dir.resolve()
        if cached.is_relative_to(cache_root) and cached.is_file():
            return _verify_bytes_integrity(cached.read_bytes(), expected_size, expected_sha, fname)

    if not url.startswith(ALLOWED_RELEASE_URL_PREFIX):
        raise ValueError(f"Refusing to fetch non-allowlisted URL: {url}")

    opener = urllib.request.build_opener(_AllowlistedRedirectHandler)
    req = urllib.request.Request(url, headers={"User-Agent": "open-vilnius-3d-pages-sync/0.1"})

    last_net_err: Exception | None = None
    for attempt in range(1, max(1, max_attempts) + 1):
        try:
            buf = bytearray()
            with opener.open(req, timeout=timeout) as resp:
                while True:
                    chunk = resp.read(1 << 16)
                    if not chunk:
                        break
                    if len(buf) + len(chunk) > expected_size:
                        raise ValueError(f"Asset {fname} exceeded declared size_bytes ({expected_size}).")
                    buf.extend(chunk)
            return _verify_bytes_integrity(bytes(buf), expected_size, expected_sha, fname)
        except urllib.error.HTTPError as exc:
            if exc.code < 500 or attempt >= max_attempts:
                raise
            last_net_err = exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            if attempt >= max_attempts:
                raise
            last_net_err = exc
        if retry_delay_sec > 0:
            time.sleep(retry_delay_sec * attempt)

    raise RuntimeError(f"Failed to download {fname} after {max_attempts} attempts: {last_net_err}")


def _load_strict_points_bytes(raw: bytes, label: str, min_points: int, max_points: int = 500_000) -> np.ndarray:
    arr = np.load(io.BytesIO(raw), allow_pickle=False)
    if not isinstance(arr, np.ndarray) or arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"{label}: expected 2D (N, 3) numeric array, got shape {getattr(arr, 'shape', None)}.")
    if not (np.issubdtype(arr.dtype, np.floating) or np.issubdtype(arr.dtype, np.integer)):
        raise ValueError(f"{label}: unsupported dtype {arr.dtype}.")
    if len(arr) < min_points or len(arr) > max_points:
        raise ValueError(f"{label}: point count {len(arr)} outside [{min_points}, {max_points}].")
    pts = arr.astype(np.float64)
    if not np.all(np.isfinite(pts)):
        raise ValueError(f"{label}: contains NaN or Inf values.")
    return pts


def sync_published_scans(
    catalog_path: Path,
    out_dir: Path,
    *,
    local_cache_dir: Path | None = None,
) -> dict[str, Any]:
    """Download, SHA-256-verify, geometry-check, and stage published scans for static viewer hosting."""
    catalog = strict_json_loads(catalog_path.read_text(encoding="utf-8"))
    scans = validate_published_catalog(catalog)

    # Verify ALL scans completely BEFORE mutating out_dir (prevents half-synced outputs or premature pruning)
    titles_by_id = {entry["scan_id"]: (entry.get("title") or entry["scan_id"]) for entry in scans}
    staged: list[tuple[str, bytes, dict[str, Any], dict[str, Any]]] = []
    for entry in scans:
        scan_id = entry["scan_id"]
        assets = entry["assets"]
        spz_bytes = _fetch_verified_asset(assets["spz"], local_cache_dir=local_cache_dir)
        sparse_cams_bytes = _fetch_verified_asset(assets["sparse_cams"], local_cache_dir=local_cache_dir)
        align_pts_bytes = _fetch_verified_asset(assets["align_pts"], local_cache_dir=local_cache_dir)
        cam_centers_bytes = _fetch_verified_asset(assets["camera_centers"], local_cache_dir=local_cache_dir)

        # Validate decoded geometry & metadata integrity before staging into viewer/data/scans/
        cloud = load_spz_bytes(spz_bytes)
        align_pts = _load_strict_points_bytes(align_pts_bytes, f"{scan_id}.align_pts.npy", min_points=30)
        cam_pts = _load_strict_points_bytes(cam_centers_bytes, f"{scan_id}.camera_centers.npy", min_points=2)
        consistency = verify_spz_against_align_pts(cloud, align_pts)
        if not consistency.get("consistent", False):
            raise ValueError(
                f"Published scan {scan_id} failed SPZ-to-align_pts consistency check: {consistency.get('reason')}"
            )
        sparse_cams_obj = strict_json_loads(sparse_cams_bytes.decode("utf-8"))
        extract_camera_up_prior(sparse_cams_obj)

        framing = estimate_viewer_framing(cloud, camera_centers=cam_pts, align_pts=align_pts)
        size_mb = round(len(spz_bytes) / 1e6, 2)
        path_wgs84 = entry.get("path_wgs84")
        corridor_id = entry.get("corridor_id")
        corridor_label = entry.get("corridor_label")
        prev_scan_id = entry.get("prev_scan_id")
        next_scan_id = entry.get("next_scan_id")
        prev_scan_title = titles_by_id.get(prev_scan_id) if prev_scan_id else None
        next_scan_title = titles_by_id.get(next_scan_id) if next_scan_id else None
        quality_meta = _validate_optional_quality_fields(entry, len(staged), scan_id)
        align_meta = _validate_optional_alignment_fields(entry, len(staged), scan_id)
        meta = {
            "scan_id": scan_id,
            "title": entry.get("title") or scan_id,
            "quality_tier": quality_meta["quality_tier"],
            "quality_status": quality_meta["quality_status"],
            "quality_label": quality_meta["quality_label"],
            "quality_note": quality_meta["quality_note"],
            "quality_evidence": quality_meta["quality_evidence"],
            "corridor_id": corridor_id,
            "corridor_label": corridor_label,
            "prev_scan_id": prev_scan_id,
            "prev_scan_title": prev_scan_title,
            "next_scan_id": next_scan_id,
            "next_scan_title": next_scan_title,
            "world_transform_enu_4x4": align_meta["world_transform_enu_4x4"],
            "world_transform_enu_origin_wgs84": align_meta["world_transform_enu_origin_wgs84"],
            "world_transform_enu_convention": align_meta["world_transform_enu_convention"],
            "scale_to_meters": align_meta["scale_to_meters"],
            "ground_elevation_las07_m": align_meta["ground_elevation_las07_m"],
            "linked_building_ids": align_meta["linked_building_ids"],
            "corridor_half_width_m": align_meta["corridor_half_width_m"],
            "overlap_t_start": align_meta["overlap_t_start"],
            "overlap_t_end": align_meta["overlap_t_end"],
            "published": True,
            "local_only": False,
            "release_tag": entry.get("release_tag"),
            "release_url": entry["release_url"],
            "license": entry["license"],
            "captured_at": entry["captured_at"],
            "contributor": entry.get("contributor"),
            "capture_method": entry.get("capture_method"),
            "gdpr_signoff": entry["gdpr_signoff"],
            "spz_version": cloud.version,
            "num_points": cloud.num_points,
            "sh_degree": cloud.sh_degree,
            "size_bytes": len(spz_bytes),
            "size_mb": size_mb,
            "sha256": assets["spz"]["sha256"],
            "bbox_min": [round(float(v), 3) for v in cloud.positions.min(axis=0)],
            "bbox_max": [round(float(v), 3) for v in cloud.positions.max(axis=0)],
            "path_wgs84": path_wgs84,
            "framing": framing,
            "draft": {
                "gps_prior_wgs84": entry["gps_prior_wgs84"],
                "license": entry["license"],
                "captured_at": entry["captured_at"],
            },
            "previews": [],
            "urls": {
                "spz": f"./data/scans/{scan_id}/{scan_id}.spz",
            },
            "download_assets": {
                k: {
                    "filename": assets[k]["filename"],
                    "url": assets[k]["url"],
                    "sha256": assets[k]["sha256"],
                    "size_bytes": assets[k]["size_bytes"],
                }
                for k in REQUIRED_ASSET_KEYS
            },
        }
        index_item = {
            "scan_id": scan_id,
            "title": meta["title"],
            "quality_tier": quality_meta["quality_tier"],
            "quality_status": quality_meta["quality_status"],
            "quality_label": quality_meta["quality_label"],
            "quality_note": quality_meta["quality_note"],
            "quality_evidence": quality_meta["quality_evidence"],
            "corridor_id": corridor_id,
            "corridor_label": corridor_label,
            "prev_scan_id": prev_scan_id,
            "next_scan_id": next_scan_id,
            "published": True,
            "release_tag": meta["release_tag"],
            "release_url": meta["release_url"],
            "license": meta["license"],
            "captured_at": meta["captured_at"],
            "size_bytes": len(spz_bytes),
            "size_mb": size_mb,
            "sha256": meta["sha256"],
            "num_points": cloud.num_points,
            "spz_version": cloud.version,
            "gps_prior_wgs84": entry["gps_prior_wgs84"],
            "path_wgs84": path_wgs84,
            "has_world_transform_enu": align_meta["world_transform_enu_4x4"] is not None,
            "scale_to_meters": align_meta["scale_to_meters"],
            "ground_elevation_las07_m": align_meta["ground_elevation_las07_m"],
            "spz_download_url": assets["spz"]["url"],
            "meta_url": f"./data/scans/{scan_id}/meta.json",
            "viewer_url": f"spz.html?scan={scan_id}",
        }
        staged.append((scan_id, spz_bytes, meta, index_item))

    out_dir.mkdir(parents=True, exist_ok=True)
    out_root = out_dir.resolve()
    valid_scan_ids = {s[0] for s in staged}

    # Read prior validated inventory BEFORE overwriting index.json so cleanup touches ONLY previously owned scan IDs
    prior_owned_ids: set[str] = set()
    prior_index_path = out_root / "index.json"
    if prior_index_path.is_file():
        try:
            prior_index = strict_json_loads(prior_index_path.read_text(encoding="utf-8"))
            if isinstance(prior_index, dict) and prior_index.get("schema_version") == "1.0.0":
                prior_scans = prior_index.get("scans")
                if isinstance(prior_scans, list):
                    for item in prior_scans:
                        if isinstance(item, dict):
                            pid = item.get("scan_id")
                            if isinstance(pid, str) and SCAN_ID_RE.fullmatch(pid):
                                prior_owned_ids.add(pid)
        except (ValueError, OSError):
            # Refuse to guess ownership from a malformed/unrecognized index.json
            prior_owned_ids = set()

    index_entries: list[dict[str, Any]] = []
    for scan_id, spz_bytes, meta, index_item in staged:
        scan_dir = (out_root / scan_id).resolve()
        if scan_dir.parent != out_root:
            raise ValueError(f"Unsafe scan_id escapes output dir: {scan_id!r}")
        scan_dir.mkdir(parents=True, exist_ok=True)
        (scan_dir / f"{scan_id}.spz").write_bytes(spz_bytes)
        (scan_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        index_entries.append(index_item)

    index_payload = {
        "schema_version": "1.0.0",
        "scans": index_entries,
    }
    (out_root / "index.json").write_text(json.dumps(index_payload, indent=2) + "\n", encoding="utf-8")

    # Remove ONLY known generated files from scan IDs owned by the prior validated index.json;
    # never recursively delete arbitrary subdirectories or unrecognized user files.
    for stale_id in sorted(prior_owned_ids - valid_scan_ids):
        stale_dir = (out_root / stale_id).resolve()
        if stale_dir.parent != out_root or not stale_dir.is_dir():
            continue
        for gen_name in (f"{stale_id}.spz", "meta.json"):
            gen_path = (stale_dir / gen_name).resolve()
            if gen_path.parent == stale_dir and gen_path.is_file():
                gen_path.unlink()
        if not any(stale_dir.iterdir()):
            stale_dir.rmdir()

    return index_payload


def main() -> int:
    ap = argparse.ArgumentParser(description="Sync SHA-256-verified published 3DGS release scans for GitHub Pages.")
    ap.add_argument("--catalog", type=Path, default=ROOT / "config" / "published_scans.json")
    ap.add_argument("--out", type=Path, default=ROOT / "viewer" / "data" / "scans")
    ap.add_argument(
        "--local-cache-dir",
        type=Path,
        default=None,
        help="Optional local directory containing release asset files (still strictly SHA-256 verified).",
    )
    args = ap.parse_args()
    idx = sync_published_scans(args.catalog, args.out, local_cache_dir=args.local_cache_dir)
    print(f"Synced {len(idx['scans'])} published scan(s) into {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
