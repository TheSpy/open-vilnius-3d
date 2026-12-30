"""Offline unit tests for Colab multi-chunk overlapping corridor batch mode."""
from __future__ import annotations

import ast
import json
import math
import re
from pathlib import Path

import pytest

from pipeline.review_scan import validate_submission_draft

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK_PATH = ROOT / "colab" / "phone_to_spz_contributor.ipynb"


def _load_colab_pure_helpers() -> dict:
    """Extract and execute the PURE_HELPERS block directly from the Colab notebook."""
    nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    blocks: list[str] = []
    for cell in nb["cells"]:
        if cell.get("cell_type") != "code":
            continue
        src = "".join(cell.get("source", []))
        if "# --- PURE_HELPERS_START ---" in src and "# --- PURE_HELPERS_END ---" in src:
            start = src.index("# --- PURE_HELPERS_START ---")
            end = src.index("# --- PURE_HELPERS_END ---") + len("# --- PURE_HELPERS_END ---")
            blocks.append(src[start:end])
    assert len(blocks) == 1, f"Expected exactly 1 PURE_HELPERS block, found {len(blocks)}"
    ns: dict = {}
    exec(compile(blocks[0], "colab/phone_to_spz_contributor.ipynb:pure_helpers", "exec"), ns)
    return ns


def test_plan_video_chunks_single_clip_and_short_video() -> None:
    ns = _load_colab_pure_helpers()
    plan_video_chunks = ns["plan_video_chunks"]

    # 1. Default backwards-compatible single-clip mode (chunk_sec=0) ignores default overlap_sec=10
    single_full = plan_video_chunks(520.0, chunk_sec=0.0)
    assert single_full == [
        {
            "chunk_index": 0,
            "chunk_count": 1,
            "start_sec": 0.0,
            "end_sec": 520.0,
            "overlap_prev_sec": 0.0,
            "overlap_next_sec": 0.0,
        }
    ]

    # 2. Single-clip mode with explicit sub-window [120, 195]
    single_sub = plan_video_chunks(581.02, start_sec=120.0, end_sec=195.0, chunk_sec=0.0)
    assert single_sub == [
        {
            "chunk_index": 0,
            "chunk_count": 1,
            "start_sec": 120.0,
            "end_sec": 195.0,
            "overlap_prev_sec": 0.0,
            "overlap_next_sec": 0.0,
        }
    ]

    # 3. Negative chunk_sec also stays in 1-chunk single-clip mode
    single_neg = plan_video_chunks(180.0, chunk_sec=-5.0)
    assert len(single_neg) == 1 and single_neg[0]["start_sec"] == 0.0 and single_neg[0]["end_sec"] == 180.0

    # 4. Short video (< chunk_sec) and exact-length video (== chunk_sec) both yield 1 chunk
    short = plan_video_chunks(62.5, chunk_sec=85.0, overlap_sec=10.0)
    assert short == [
        {
            "chunk_index": 0,
            "chunk_count": 1,
            "start_sec": 0.0,
            "end_sec": 62.5,
            "overlap_prev_sec": 0.0,
            "overlap_next_sec": 0.0,
        }
    ]
    exact = plan_video_chunks(85.0, chunk_sec=85.0, overlap_sec=10.0)
    assert len(exact) == 1 and exact[0]["start_sec"] == 0.0 and exact[0]["end_sec"] == 85.0


def test_plan_video_chunks_long_520s_walk_with_85s_10s_overlap() -> None:
    ns = _load_colab_pure_helpers()
    plan_video_chunks = ns["plan_video_chunks"]

    plan = plan_video_chunks(520.0, chunk_sec=85.0, overlap_sec=10.0, min_tail_sec=25.0)
    expected_windows = [
        (0.0, 85.0),
        (75.0, 160.0),
        (150.0, 235.0),
        (225.0, 310.0),
        (300.0, 385.0),
        (375.0, 460.0),
        (450.0, 520.0),
    ]
    assert len(plan) == 7
    assert [(c["start_sec"], c["end_sec"]) for c in plan] == expected_windows
    for i, c in enumerate(plan):
        assert c["chunk_index"] == i
        assert c["chunk_count"] == 7
        assert c["overlap_prev_sec"] == (0.0 if i == 0 else 10.0)
        assert c["overlap_next_sec"] == (0.0 if i == 6 else 10.0)
        if i > 0:
            assert math.isclose(plan[i - 1]["end_sec"] - c["start_sec"], 10.0, abs_tol=1e-6)


def test_plan_video_chunks_custom_segment_195_to_530_kudirkos_klaipedos_caffeine() -> None:
    ns = _load_colab_pure_helpers()
    plan_video_chunks = ns["plan_video_chunks"]

    # Matches remaining Kudirkos -> Klaipedos -> Caffeine walk segment (195..530s of 581.02s video)
    plan = plan_video_chunks(
        581.02,
        start_sec=195.0,
        end_sec=530.0,
        chunk_sec=85.0,
        overlap_sec=10.0,
        min_tail_sec=25.0,
    )
    expected_windows = [
        (195.0, 280.0),
        (270.0, 355.0),
        (345.0, 430.0),
        (420.0, 505.0),
        (495.0, 530.0),
    ]
    assert len(plan) == 5
    assert [(c["start_sec"], c["end_sec"]) for c in plan] == expected_windows
    assert plan[0]["overlap_prev_sec"] == 0.0
    assert plan[-1]["overlap_next_sec"] == 0.0
    for i in range(len(plan) - 1):
        assert plan[i]["overlap_next_sec"] == 10.0
        assert plan[i + 1]["overlap_prev_sec"] == 10.0
        assert math.isclose(plan[i]["end_sec"] - plan[i + 1]["start_sec"], 10.0, abs_tol=1e-6)

    # 1s shorter (end_sec=529) leaves 24s < min_tail_sec=25s, so tail merges into chunk 4
    merged_plan = plan_video_chunks(
        581.02,
        start_sec=195.0,
        end_sec=529.0,
        chunk_sec=85.0,
        overlap_sec=10.0,
        min_tail_sec=25.0,
    )
    assert [(c["start_sec"], c["end_sec"]) for c in merged_plan] == [
        (195.0, 280.0),
        (270.0, 355.0),
        (345.0, 430.0),
        (420.0, 529.0),
    ]
    assert all(c["chunk_count"] == 4 for c in merged_plan)


def test_plan_video_chunks_tail_merge_and_zero_overlap_edge_cases() -> None:
    ns = _load_colab_pure_helpers()
    plan_video_chunks = ns["plan_video_chunks"]

    # 100s clip with 85s chunk -> 15s trailing remainder < 25s merges into single 100s chunk
    merged_single = plan_video_chunks(100.0, chunk_sec=85.0, overlap_sec=10.0, min_tail_sec=25.0)
    assert merged_single == [
        {
            "chunk_index": 0,
            "chunk_count": 1,
            "start_sec": 0.0,
            "end_sec": 100.0,
            "overlap_prev_sec": 0.0,
            "overlap_next_sec": 0.0,
        }
    ]

    # 184s clip -> 24s remainder after 160s merges into chunk 1 -> 2 chunks
    merged_two = plan_video_chunks(184.0, chunk_sec=85.0, overlap_sec=10.0, min_tail_sec=25.0)
    assert [(c["start_sec"], c["end_sec"]) for c in merged_two] == [(0.0, 85.0), (75.0, 184.0)]

    # 185s clip -> exact 25s remainder equals min_tail_sec -> kept as 3rd chunk (35s total w/ 10s overlap)
    exact_tail = plan_video_chunks(185.0, chunk_sec=85.0, overlap_sec=10.0, min_tail_sec=25.0)
    assert [(c["start_sec"], c["end_sec"]) for c in exact_tail] == [(0.0, 85.0), (75.0, 160.0), (150.0, 185.0)]

    # min_tail_sec=0 disables merging so even a 5s remainder forms its own chunk
    no_merge = plan_video_chunks(90.0, chunk_sec=85.0, overlap_sec=10.0, min_tail_sec=0.0)
    assert [(c["start_sec"], c["end_sec"]) for c in no_merge] == [(0.0, 85.0), (75.0, 90.0)]

    # overlap_sec=0 produces contiguous non-overlapping chunks
    contiguous = plan_video_chunks(170.0, chunk_sec=85.0, overlap_sec=0.0, min_tail_sec=25.0)
    assert [(c["start_sec"], c["end_sec"]) for c in contiguous] == [(0.0, 85.0), (85.0, 170.0)]
    assert all(c["overlap_prev_sec"] == 0.0 and c["overlap_next_sec"] == 0.0 for c in contiguous)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"duration_sec": 0.0},
        {"duration_sec": -10.0},
        {"duration_sec": float("nan")},
        {"duration_sec": float("inf")},
        {"duration_sec": 120.0, "start_sec": -1.0},
        {"duration_sec": 120.0, "start_sec": 120.0},
        {"duration_sec": 120.0, "start_sec": 150.0},
        {"duration_sec": 120.0, "end_sec": -5.0},
        {"duration_sec": 120.0, "end_sec": 125.0},
        {"duration_sec": 120.0, "start_sec": 80.0, "end_sec": 80.0},
        {"duration_sec": 120.0, "start_sec": 90.0, "end_sec": 50.0},
        {"duration_sec": 120.0, "chunk_sec": 85.0, "overlap_sec": -1.0},
        {"duration_sec": 120.0, "chunk_sec": 85.0, "overlap_sec": 85.0},
        {"duration_sec": 120.0, "chunk_sec": 85.0, "overlap_sec": 90.0},
        {"duration_sec": 40.0, "chunk_sec": 50.0, "overlap_sec": 50.0},
        {"duration_sec": 120.0, "chunk_sec": 85.0, "min_tail_sec": -1.0},
        {"duration_sec": 120.0, "chunk_sec": 0.0, "overlap_sec": -2.0},
    ],
)
def test_plan_video_chunks_invalid_inputs_raise_value_error(kwargs: dict) -> None:
    ns = _load_colab_pure_helpers()
    plan_video_chunks = ns["plan_video_chunks"]
    with pytest.raises(ValueError):
        plan_video_chunks(**kwargs)


def test_build_corridor_batch_manifest_linking_and_validation() -> None:
    ns = _load_colab_pure_helpers()
    plan_video_chunks = ns["plan_video_chunks"]
    build_corridor_batch_manifest = ns["build_corridor_batch_manifest"]

    plan = plan_video_chunks(581.02, start_sec=195.0, end_sec=530.0, chunk_sec=85.0, overlap_sec=10.0, min_tail_sec=25.0)
    # Deliberately pass records out of order & omit scan_id/bundle_filename to verify sorting + auto-naming
    raw_records = [
        {
            "chunk_index": spec["chunk_index"],
            "start_sec": spec["start_sec"],
            "end_sec": spec["end_sec"],
            "spz_sha256": f"{spec['chunk_index']:064x}",
            "spz_bytes": 5_000_000 + spec["chunk_index"] * 123_456,
            "gaussians": 350_000 + spec["chunk_index"] * 1_000,
            "post_prune_masked_psnr_db": 21.15 + spec["chunk_index"] * 0.1,
            "horizon_tilt_deg": 2.8,
        }
        for spec in reversed(plan)
    ]

    base_id = "vilnius_kudirkos_klaipedos_v14"
    manifest = build_corridor_batch_manifest(base_id, raw_records, overlap_sec=10.0)

    # Must round-trip cleanly as strict JSON (zero NaN/Inf, plain Python types)
    dumped = json.dumps(manifest, allow_nan=False)
    loaded = json.loads(dumped)
    assert loaded == manifest

    assert manifest["corridor_id"] == base_id
    assert manifest["base_scan_id"] == base_id
    assert manifest["chunk_count"] == 5
    assert manifest["overlap_sec"] == 10.0
    assert manifest["total_span_sec"] == [195.0, 530.0]

    chunks = manifest["chunks"]
    expected_ids = [f"{base_id}_c{i:02d}" for i in range(1, 6)]
    assert [c["scan_id"] for c in chunks] == expected_ids
    assert [c["chunk_index"] for c in chunks] == [0, 1, 2, 3, 4]

    for i, c in enumerate(chunks):
        assert c["prev_scan_id"] == (None if i == 0 else expected_ids[i - 1])
        assert c["next_scan_id"] == (None if i == 4 else expected_ids[i + 1])
        assert c["time_range_sec"] == [plan[i]["start_sec"], plan[i]["end_sec"]]
        assert c["overlap_sec"] == 10.0
        assert c["overlap_prev_sec"] == (0.0 if i == 0 else 10.0)
        assert c["overlap_next_sec"] == (0.0 if i == 4 else 10.0)
        assert c["bundle_filename"] == f"{expected_ids[i]}_bundle.zip"
        assert c["spz_sha256"] == f"{i:064x}"
        assert c["spz_bytes"] == 5_000_000 + i * 123_456

        # Every chunk's generated submission_draft payload must pass the canonical repo schema
        validate_submission_draft(
            {
                "schema_version": "1.1.0",
                "scan_id": c["scan_id"],
                "tile_id": "vilnius_582_6062",
                "base_release": "v2026.1",
                "asset_url": f"https://cdn.open-vilnius-3d.example/scans/{c['scan_id']}.spz",
                "asset_sha256": c["spz_sha256"],
                "asset_format": "spz",
                "asset_size_bytes": c["spz_bytes"],
                "license": "CC-BY-4.0",
                "captured_at": "2026-12-30",
                "weather": "overcast",
                "contributor": {"github_handle": "contributor-1"},
                "capture_method": "colab_pycolmap_gsplat",
                "source_frame": "colmap_unnormalized_local",
                "axis_convention": "colmap_arbitrary_unaligned",
                "gps_prior_wgs84": [25.2795, 54.6864],
                "priority": 10,
            }
        )

    # Single-chunk manifest sets both prev/next to None and overlap_sec to 0.0
    single_manifest = build_corridor_batch_manifest(
        "vilnius_short_block",
        [
            {
                "scan_id": "vilnius_short_block",
                "time_range_sec": [0.0, 60.0],
                "spz_sha256": "a" * 64,
                "spz_bytes": 4_200_000,
            }
        ],
        overlap_sec=10.0,
    )
    assert single_manifest["chunk_count"] == 1
    assert single_manifest["chunks"][0]["prev_scan_id"] is None
    assert single_manifest["chunks"][0]["next_scan_id"] is None
    assert single_manifest["chunks"][0]["overlap_sec"] == 0.0

    # Validation failures must raise ValueError
    valid_one = {"chunk_index": 0, "time_range_sec": [0.0, 85.0], "spz_sha256": "b" * 64, "spz_bytes": 2048}
    with pytest.raises(ValueError, match="base_scan_id"):
        build_corridor_batch_manifest("BAD/ID", [valid_one])
    with pytest.raises(ValueError, match="non-empty"):
        build_corridor_batch_manifest("vilnius_walk_01", [])
    with pytest.raises(ValueError, match="overlap_sec"):
        build_corridor_batch_manifest("vilnius_walk_01", [valid_one], overlap_sec=-1.0)
    with pytest.raises(ValueError, match="chunk scan_id"):
        # 61-char base_scan_id + "_c01" = 65 chars > 64-char schema max
        build_corridor_batch_manifest("a" * 61, [valid_one])
    with pytest.raises(ValueError, match="duplicate chunk_index"):
        build_corridor_batch_manifest("vilnius_walk_01", [valid_one, valid_one])
    with pytest.raises(ValueError, match="Duplicate chunk scan_id"):
        build_corridor_batch_manifest(
            "vilnius_walk_01",
            [
                {**valid_one, "chunk_index": 0, "scan_id": "vilnius_same_01"},
                {**valid_one, "chunk_index": 1, "scan_id": "vilnius_same_01"},
            ],
        )
    with pytest.raises(ValueError, match="spz_sha256"):
        build_corridor_batch_manifest("vilnius_walk_01", [{**valid_one, "spz_sha256": "not-a-sha"}])
    with pytest.raises(ValueError, match="spz_bytes"):
        build_corridor_batch_manifest("vilnius_walk_01", [{**valid_one, "spz_bytes": 0}])
    with pytest.raises(ValueError, match="spz_bytes"):
        build_corridor_batch_manifest("vilnius_walk_01", [{**valid_one, "spz_bytes": True}])
    with pytest.raises(ValueError, match="time range"):
        build_corridor_batch_manifest("vilnius_walk_01", [{**valid_one, "time_range_sec": [85.0, 85.0]}])
    with pytest.raises(ValueError, match="Unsafe bundle_filename"):
        build_corridor_batch_manifest("vilnius_walk_01", [{**valid_one, "bundle_filename": "../escape.zip"}])


def test_build_corridor_batch_manifest_never_bridges_missing_chunk_gaps() -> None:
    ns = _load_colab_pure_helpers()
    build_corridor_batch_manifest = ns["build_corridor_batch_manifest"]

    base_id = "vilnius_gap_test_v14"

    # 1. Gap [0, 2] (chunk 1 failed/missing): neither chunk may link across the gap
    gap_manifest = build_corridor_batch_manifest(
        base_id,
        [
            {"chunk_index": 0, "time_range_sec": [0.0, 85.0], "spz_sha256": "1" * 64, "spz_bytes": 4_100_000},
            {"chunk_index": 2, "time_range_sec": [150.0, 235.0], "spz_sha256": "3" * 64, "spz_bytes": 4_300_000},
        ],
        overlap_sec=10.0,
        failed_chunks=[
            {
                "chunk_index": 1,
                "scan_id": f"{base_id}_c02",
                "time_range_sec": [75.0, 160.0],
                "error": "AssertionError: COLMAP reconstruction failed",
            }
        ],
    )
    assert gap_manifest["chunk_count"] == 2
    c0, c2 = gap_manifest["chunks"]
    assert c0["scan_id"] == f"{base_id}_c01"
    assert c0["prev_scan_id"] is None and c0["next_scan_id"] is None
    assert c0["overlap_prev_sec"] == 0.0 and c0["overlap_next_sec"] == 0.0 and c0["overlap_sec"] == 0.0
    assert c2["scan_id"] == f"{base_id}_c03"
    assert c2["prev_scan_id"] is None and c2["next_scan_id"] is None
    assert c2["overlap_prev_sec"] == 0.0 and c2["overlap_next_sec"] == 0.0 and c2["overlap_sec"] == 0.0
    assert gap_manifest["failed_chunks"] == [
        {
            "chunk_index": 1,
            "scan_id": f"{base_id}_c02",
            "time_range_sec": [75.0, 160.0],
            "error": "AssertionError: COLMAP reconstruction failed",
        }
    ]
    assert json.loads(json.dumps(gap_manifest, allow_nan=False)) == gap_manifest

    # 2. Split corridor [0, 1, 3, 4] (chunk 2 failed): links 0<->1 and 3<->4, breaks cleanly at 1|3
    split_manifest = build_corridor_batch_manifest(
        base_id,
        [
            {"chunk_index": 0, "time_range_sec": [195.0, 280.0], "spz_sha256": "a" * 64, "spz_bytes": 5_000_000},
            {"chunk_index": 1, "time_range_sec": [270.0, 355.0], "spz_sha256": "b" * 64, "spz_bytes": 5_100_000},
            {"chunk_index": 3, "time_range_sec": [420.0, 505.0], "spz_sha256": "d" * 64, "spz_bytes": 5_300_000},
            {"chunk_index": 4, "time_range_sec": [495.0, 530.0], "spz_sha256": "e" * 64, "spz_bytes": 4_200_000},
        ],
        overlap_sec=10.0,
    )
    links = [(c["scan_id"], c["prev_scan_id"], c["next_scan_id"]) for c in split_manifest["chunks"]]
    assert links == [
        (f"{base_id}_c01", None, f"{base_id}_c02"),
        (f"{base_id}_c02", f"{base_id}_c01", None),
        (f"{base_id}_c04", None, f"{base_id}_c05"),
        (f"{base_id}_c05", f"{base_id}_c04", None),
    ]
    assert "failed_chunks" not in split_manifest

    with pytest.raises(ValueError, match="failed_chunks"):
        build_corridor_batch_manifest(
            base_id,
            [{"chunk_index": 0, "time_range_sec": [0.0, 85.0], "spz_sha256": "a" * 64, "spz_bytes": 2048}],
            failed_chunks=[{"chunk_index": -1, "error": "bad"}],
        )


def test_colab_notebook_batch_wiring_and_privacy_cleanup_markers() -> None:
    nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
    assert len(code_cells) >= 2
    for idx, cell in enumerate(code_cells):
        assert cell.get("outputs") == []
        assert cell.get("execution_count") is None
        ast.parse("".join(cell["source"]), filename=f"colab_cell_{idx}.py")

    ns = _load_colab_pure_helpers()
    assert callable(ns.get("plan_video_chunks"))
    assert callable(ns.get("build_corridor_batch_manifest"))

    cell0_md = "".join(nb["cells"][0]["source"])
    assert "offline unit-tested only" in cell0_md
    assert "pending" in cell0_md.lower()
    assert "100% backwards-compatible" not in cell0_md
    assert "keyframe" in cell0_md.lower()
    assert "ephemeral" in cell0_md.lower() and "OUTPUT_DIR" in cell0_md

    cell2_src = "".join(code_cells[1]["source"])
    # Optional Colab form params with exact backwards-compatible defaults
    assert "CHUNK_SEC = 0 #@param" in cell2_src
    assert "OVERLAP_SEC = 10 #@param" in cell2_src
    assert "MIN_TAIL_SEC = 25 #@param" in cell2_src
    assert "CLIP_START_SEC = 0 #@param" in cell2_src
    assert "CLIP_END_SEC = 0 #@param" in cell2_src
    assert "OUTPUT_DIR = '' #@param" in cell2_src

    # Batch planning, lossless ffmpeg slice, per-chunk persistence, and corridor manifest wiring
    assert "plan_video_chunks(" in cell2_src
    assert "build_corridor_batch_manifest(" in cell2_src
    assert "'-ss'" in cell2_src and "'-to'" in cell2_src and "'-c', 'copy'" in cell2_src
    assert "_bundle.zip" in cell2_src
    assert "_metrics.json" in cell2_src
    assert "_corridor_manifest.json" in cell2_src

    # Per-chunk failure isolation, immediate ephemeral /content downloads, partial manifest emission, & GPU ref cleanup
    assert "is_ephemeral_out = (OUT_DIR.resolve() == Path('/content').resolve())" in cell2_src
    assert "except Exception as chunk_err:" in cell2_src
    assert "if not is_batch_mode:\n                raise" in cell2_src
    assert "failed_chunks.append(" in cell2_src
    assert "failed_chunks=failed_chunks or None" in cell2_src
    assert "if len(chunk_records) > 0:" in cell2_src
    assert "files.download(str(_dl_p))" in cell2_src
    assert "files.download(str(manifest_path))" in cell2_src
    for gpu_var in ("'m_all'", "'q_all'", "'s_all'", "'o_all'", "'c_all'", "'m_pruned'", "'opt'", "'pg'", "'train_views'"):
        assert gpu_var in cell2_src, f"Missing GPU reference cleanup for {gpu_var}"
    assert "gc.collect()" in cell2_src
    assert "torch.cuda.empty_cache()" in cell2_src

    # Strict privacy cleanup: per-chunk slice/work deletion AND outer try/finally raw upload/slice/work deletion
    assert cell2_src.count("finally:") >= 2
    inner_fin_block, outer_fin_block = cell2_src.rsplit("finally:", 1)
    assert "chunk_slice_path.unlink(missing_ok=True)" in inner_fin_block
    assert "shutil.rmtree(chunk_work, ignore_errors=True)" in inner_fin_block
    assert "VIDEO_PATH.unlink(missing_ok=True)" in outer_fin_block
    assert "COLAB_DEFAULT_UPLOAD.unlink(missing_ok=True)" in outer_fin_block
    assert "shutil.rmtree(WORK, ignore_errors=True)" in outer_fin_block
    assert "slice_f.unlink(missing_ok=True)" in outer_fin_block

    # Zero raw preview frames in any bundle and zero personal/Drive leakage
    joined = "\n".join("".join(c["source"]) for c in nb["cells"])
    assert "preview" not in joined.split("ZipFile(BUNDLE_ZIP")[1].split("finally:")[0].lower()
    for forbidden in (
        "open_vilnius_3d_drill",
        "drive.mount",
        "/content/drive",
        "google.colab import drive",
        "drive.google.com",
        "colab.research.google.com/drive/",
        "gdown",
    ):
        assert forbidden not in joined
    assert not re.search(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", joined)
