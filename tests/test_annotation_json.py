# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Annotation JSON export/import tests."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from labeling_tool.io.annotation_json import (
    PROCESS_LABEL_CODES,
    _classification_segments_from_arrays,
    _segments_from_arrays,
    compute_annotation_label_stats,
    export_label_tracks_to_annotation_json,
    is_annotation_json_data,
    load_classification_sets_from_annotation_json,
    load_file_tags_from_annotation_json,
    load_label_comment_from_annotation_json,
    load_label_training_metadata_from_annotation_json,
    load_label_tracks_from_annotation_json,
)
from labeling_tool.io.label_errors import LabelLoadStatus
from labeling_tool.io.label_io import (
    load_label_tracks_for_measurement,
    resolve_label_json_path,
)
from labeling_tool.label_schema import (
    ENGAGEMENT_MATERIAL_ENTRY_EXIT,
    ENGAGEMENT_OUTSIDE_MATERIAL,
    ENGAGEMENT_STEADY,
    ENGAGEMENT_UNKNOWN_CUTTING,
    HUMAN_CONFIDENCE_HIGH,
    HUMAN_CONFIDENCE_UNSET,
    LABEL_REVIEW_UNREVIEWED,
    LABEL_REVIEW_MANUAL,
    LABEL_SOURCE_HEURISTIC_AUTO,
    LABEL_SOURCE_MANUAL_OVERRIDE,
    STABILITY_CHATTER,
    STABILITY_NA,
    STABILITY_STABLE,
)
from labeling_tool.runtime_config import infer_project_key_from_relpath
from labeling_tool.services.file_scan_service import is_file_labeled


def test_project_key_inference_accepts_project_machine_layout() -> None:
    assert infer_project_key_from_relpath("Example Mill One/10.mat", "Example Mill One") is None
    assert (
        infer_project_key_from_relpath("Benchmark 2026/Example Mill One/10.mat", "Example Mill One")
        == "benchmark-2026"
    )

def test_vectorized_label_segments_split_on_every_exported_field() -> None:
    labels = np.asarray([0, 0, 0, 0, 0, 0, 0], dtype=np.int8)
    confidence = np.asarray([0.8, 0.8, 0.9, 0.9, 0.9, 0.9, 0.9], dtype=np.float32)
    source = np.asarray([1, 1, 1, 2, 2, 2, 2], dtype=np.int8)
    review = np.asarray([0, 0, 0, 0, 1, 1, 1], dtype=np.int8)
    human = np.asarray(["", "", "", "", "", "high", "high"], dtype="<U8")

    segments = _segments_from_arrays(
        labels,
        confidence,
        10.0,
        PROCESS_LABEL_CODES,
        source=source,
        review_status=review,
        human_confidence=human,
    )

    assert [(item["start_sample"], item["end_sample"]) for item in segments] == [
        (0, 2),
        (2, 3),
        (3, 4),
        (4, 5),
        (5, 7),
    ]
    assert all(item["label_code"] == "outside_material" for item in segments)


def test_vectorized_label_segments_preserve_skip_behavior() -> None:
    segments = _segments_from_arrays(
        np.asarray([-1, -1, 1, 1, -1], dtype=np.int8),
        np.ones(5, dtype=np.float32),
        1.0,
        PROCESS_LABEL_CODES,
        skip_label_ids={-1},
    )

    assert [(item["start_sample"], item["end_sample"]) for item in segments] == [(2, 4)]


def test_vectorized_classification_segments_preserve_ranges_and_confidence() -> None:
    labels = np.asarray([0, 0, 1, 1, 1, -1, -1], dtype=np.int8)
    probabilities = np.asarray(
        [
            [0.8, 0.2],
            [0.6, 0.4],
            [0.1, 0.9],
            [0.2, 0.8],
            [0.3, 0.7],
            [0.5, 0.5],
            [0.5, 0.5],
        ],
        dtype=float,
    )

    segments = _classification_segments_from_arrays(
        labels,
        10.0,
        PROCESS_LABEL_CODES,
        auto_proba=probabilities,
        skip_label_ids={-1},
    )

    assert [(item["start_sample"], item["end_sample"]) for item in segments] == [(0, 2), (2, 5)]
    assert np.isclose(segments[0]["classification_confidence"], 0.7)
    assert np.isclose(segments[1]["classification_confidence"], 0.8)


def test_annotation_json_roundtrip_exports_process_and_classification_sets(tmp_path: Path) -> None:
    data_root = tmp_path / "measurement_data"
    measurement_path = data_root / "Benchmark 2026" / "Example Mill One" / "10.mat"
    measurement_path.parent.mkdir(parents=True)
    measurement_path.touch()

    output_dir = tmp_path / "labels"
    fs = 2.0
    engagement = np.array(
        [
            ENGAGEMENT_OUTSIDE_MATERIAL,
            ENGAGEMENT_OUTSIDE_MATERIAL,
            ENGAGEMENT_UNKNOWN_CUTTING,
            ENGAGEMENT_UNKNOWN_CUTTING,
            ENGAGEMENT_UNKNOWN_CUTTING,
            ENGAGEMENT_STEADY,
            ENGAGEMENT_STEADY,
            ENGAGEMENT_STEADY,
            ENGAGEMENT_STEADY,
            ENGAGEMENT_STEADY,
        ],
        dtype=int,
    )
    stability = np.array(
        [
            STABILITY_NA,
            STABILITY_NA,
            STABILITY_STABLE,
            STABILITY_STABLE,
            STABILITY_STABLE,
            STABILITY_CHATTER,
            STABILITY_CHATTER,
            STABILITY_CHATTER,
            STABILITY_CHATTER,
            STABILITY_CHATTER,
        ],
        dtype=int,
    )
    confidence = np.ones(engagement.size, dtype=float) * 0.9
    source = np.full(engagement.size, LABEL_SOURCE_MANUAL_OVERRIDE, dtype=np.int8)
    review = np.full(engagement.size, LABEL_REVIEW_MANUAL, dtype=np.int8)
    human_confidence = np.full(engagement.size, HUMAN_CONFIDENCE_HIGH, dtype="<U8")

    json_path = export_label_tracks_to_annotation_json(
        str(measurement_path),
        "Example Mill One",
        18000.0,
        engagement=engagement,
        engagement_confidence=confidence,
        engagement_source=source,
        engagement_review_status=review,
        engagement_human_confidence=human_confidence,
        stability=stability,
        stability_confidence=confidence,
        stability_source=source,
        stability_review_status=review,
        stability_human_confidence=human_confidence,
        fs=fs,
        output_dir=str(output_dir),
        labeler_id="user-two",
        data_dir=str(data_root),
        metadata={
            "sample_rate_source": "json",
            "rpm_source": "filename",
            "ap": 2.5,
            "ap_source": "filename",
            "material": "Aluminium 7075-T6",
            "time_origin_utc": "2026-06-01T10:00:00Z",
            "time_origin_utc_is_synthetic": True,
        },
        auto_stability=stability,
        auto_model_id="ml_model_lite_v1",
        label_comment="Check the transition near the final cut.",
        file_tags=["irrelevant", "relevant", "usable", "unusable", "usable", "reference"],
    )

    with open(json_path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)

    assert payload["schema_version"] == "2026-07-12"
    assert payload["label_model"] == "process_stability"
    assert payload["project_key"] == "benchmark-2026"
    assert payload["measurement"]["relative_source_path"] == "Benchmark 2026/Example Mill One/10.mat"
    assert payload["measurement"]["source_checksum_sha256"] == hashlib.sha256(
        measurement_path.read_bytes()
    ).hexdigest()
    assert "source_checksum_algorithm" not in payload["measurement"]
    assert payload["measurement"]["source_checksum_scope"] == "source_file_bytes"
    assert payload["measurement"]["source_size_bytes"] == measurement_path.stat().st_size
    assert payload["measurement"]["sample_rate_hz"]["nominal"] == fs
    assert payload["measurement"]["time_origin_utc_is_synthetic"] is True

    label_set = payload["label_sets"][0]
    assert label_set["labeler_id"] == "user-two"
    assert label_set["comment"] == "Check the transition near the final cut."
    assert label_set["file_tags"] == ["relevant", "usable", "reference"]
    assert "label_set_key" not in label_set
    assert "process_segments" in label_set
    assert "engagement_segments" not in label_set
    assert label_set["process_segments"][0]["label_code"] == "outside_material"
    assert label_set["process_segments"][0]["end_sample"] == 2
    assert payload["measurement"]["time_origin_utc"] == "2026-06-01T10:00:00.000000Z"
    assert label_set["process_segments"][0]["start_time_utc"] == "2026-06-01T10:00:00.000000Z"
    assert label_set["process_segments"][0]["end_time_utc"] == "2026-06-01T10:00:01.000000Z"
    assert label_set["stability_segments"][0]["label_code"] == "stable"

    classification_set = payload["classification_sets"][0]
    assert classification_set["model_key"] == "ml_model_lite_v1"
    assert "stability_segments" in classification_set

    loaded = load_label_tracks_from_annotation_json(json_path, engagement.size, fs)
    assert loaded is not None
    assert loaded.engagement.tolist() == engagement.tolist()
    assert loaded.stability.tolist() == stability.tolist()
    assert load_label_comment_from_annotation_json(
        json_path,
        labeler_id="user-two",
    ) == "Check the transition near the final cut."
    assert load_file_tags_from_annotation_json(json_path, labeler_id="user-two") == [
        "relevant",
        "usable",
        "reference",
    ]

    stats = compute_annotation_label_stats(json_path, label_ids=[0, 1, 2, 3, 4, 5])
    assert stats["exists"] is True
    assert stats["segments"] == 3
    assert stats["total_duration_s"] == 5.0
    assert stats["label_share_pct"]["0"] == 50.0
    assert stats["label_share_pct"]["1"] == 30.0
    assert stats["label_share_pct"]["3"] == 20.0

    track_stats = compute_annotation_label_stats(
        json_path,
        label_ids=["stability:1", "stability:0", "process:0", "process:6", "process:7"],
    )
    assert track_stats["segments"] == 5
    assert track_stats["total_duration_s"] == 9.0
    assert track_stats["track_total_duration_s"]["stability"] == 4.0
    assert track_stats["track_total_duration_s"]["process"] == 5.0
    assert track_stats["label_share_pct"]["stability:1"] == 37.5
    assert track_stats["label_share_pct"]["stability:0"] == 62.5
    assert track_stats["label_share_pct"]["process:0"] == 20.0
    assert track_stats["label_share_pct"]["process:6"] == 30.0
    assert track_stats["label_share_pct"]["process:7"] == 50.0


def test_annotation_json_export_keeps_null_nominal_rpm(tmp_path: Path) -> None:
    data_root = tmp_path / "measurement_data"
    measurement_path = data_root / "Project A" / "Machine A" / "encoder.mat"
    output_dir = tmp_path / "labels"
    measurement_path.parent.mkdir(parents=True)
    measurement_path.write_bytes(b"encoder-backed measurement")

    engagement = np.array([ENGAGEMENT_OUTSIDE_MATERIAL, ENGAGEMENT_OUTSIDE_MATERIAL], dtype=int)
    stability = np.array([STABILITY_NA, STABILITY_NA], dtype=int)
    confidence = np.ones(engagement.size, dtype=float)
    source = np.full(engagement.size, LABEL_SOURCE_MANUAL_OVERRIDE, dtype=np.int8)
    review = np.full(engagement.size, LABEL_REVIEW_MANUAL, dtype=np.int8)
    human_confidence = np.full(engagement.size, HUMAN_CONFIDENCE_HIGH, dtype="<U8")

    json_path = export_label_tracks_to_annotation_json(
        str(measurement_path),
        "Machine A",
        None,
        engagement=engagement,
        engagement_confidence=confidence,
        engagement_source=source,
        engagement_review_status=review,
        engagement_human_confidence=human_confidence,
        stability=stability,
        stability_confidence=confidence,
        stability_source=source,
        stability_review_status=review,
        stability_human_confidence=human_confidence,
        fs=1000.0,
        output_dir=str(output_dir),
        labeler_id="user-two",
        data_dir=str(data_root),
        metadata={"rpm_source": "unknown"},
    )

    with open(json_path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)

    assert payload["measurement"]["spindle_rpm"]["nominal"] is None


def test_unreviewed_auto_labels_keep_model_and_human_confidence_separate(
    tmp_path: Path,
) -> None:
    data_root = tmp_path / "measurement_data"
    measurement_path = data_root / "Project A" / "Machine A" / "auto.mat"
    measurement_path.parent.mkdir(parents=True)
    measurement_path.touch()

    engagement = np.array(
        [
            ENGAGEMENT_OUTSIDE_MATERIAL,
            ENGAGEMENT_OUTSIDE_MATERIAL,
            ENGAGEMENT_UNKNOWN_CUTTING,
            ENGAGEMENT_UNKNOWN_CUTTING,
        ],
        dtype=int,
    )
    stability = np.array(
        [STABILITY_NA, STABILITY_NA, STABILITY_STABLE, STABILITY_STABLE],
        dtype=int,
    )
    confidence = np.array([0.95, 0.95, 0.8, 0.8], dtype=float)
    source = np.full(engagement.size, LABEL_SOURCE_HEURISTIC_AUTO, dtype=np.int8)
    review = np.full(engagement.size, LABEL_REVIEW_UNREVIEWED, dtype=np.int8)
    human_confidence = np.full(
        engagement.size,
        HUMAN_CONFIDENCE_UNSET,
        dtype="<U8",
    )
    auto_proba = np.array(
        [
            [0.95, 0.05],
            [0.95, 0.05],
            [0.20, 0.80],
            [0.20, 0.80],
        ],
        dtype=float,
    )

    json_path = export_label_tracks_to_annotation_json(
        str(measurement_path),
        "Machine A",
        1000.0,
        engagement=engagement,
        engagement_confidence=confidence,
        engagement_source=source,
        engagement_review_status=review,
        engagement_human_confidence=human_confidence,
        stability=stability,
        stability_confidence=confidence,
        stability_source=source,
        stability_review_status=review,
        stability_human_confidence=human_confidence,
        fs=1.0,
        output_dir=str(tmp_path / "labels"),
        labeler_id="user-two",
        data_dir=str(data_root),
        auto_proba=auto_proba,
        auto_model_id="test-model",
        auto_engagement=engagement,
        auto_stability=stability,
        label_provenance={
            "algorithm": "rf_only",
            "model_path": "/models/example-rf.pkl",
            "postprocessing": {
                "seq_decode_enabled": True,
                "seq_decode_mode": "viterbi",
                "seq_proba_smooth_windows": 3,
                "seq_min_run_windows": 2,
                "seq_use_strict_rules": True,
                "seq_boundary_snap": False,
                "paint_alignment": "center",
            },
        },
    )

    with open(json_path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)

    label_segments = payload["label_sets"][0]["process_segments"]
    assert all(segment["source"] == "heuristic_auto" for segment in label_segments)
    assert all(segment["review_status"] == "unreviewed" for segment in label_segments)
    assert all("labeler_confidence" not in segment for segment in label_segments)
    assert (
        payload["classification_sets"][0]["process_segments"][0][
            "classification_confidence"
        ]
        == 0.95
    )

    metadata = load_label_training_metadata_from_annotation_json(
        json_path,
        engagement.size,
        1.0,
    )
    assert metadata["auto_model_id"] == "test-model"
    assert metadata["label_provenance"]["algorithm"] == "rf_only"
    assert (
        metadata["label_provenance"]["postprocessing"][
            "seq_decode_mode"
        ]
        == "viterbi"
    )
    assert metadata["human_confidence"].tolist() == [
        HUMAN_CONFIDENCE_UNSET,
    ] * engagement.size
    np.testing.assert_allclose(metadata["auto_confidence"], [0.95, 0.95, 0.8, 0.8])

    loaded = load_label_tracks_from_annotation_json(
        json_path,
        engagement.size,
        1.0,
    )
    np.testing.assert_allclose(
        loaded.engagement_confidence,
        [0.95, 0.95, 0.8, 0.8],
    )
    np.testing.assert_allclose(
        loaded.stability_confidence,
        [0.0, 0.0, 0.8, 0.8],
    )
    assert loaded.engagement_human_confidence.tolist() == [
        HUMAN_CONFIDENCE_UNSET,
    ] * engagement.size


def test_classification_sets_survive_load_and_resave(tmp_path: Path) -> None:
    data_root = tmp_path / "measurement_data"
    measurement_path = data_root / "Project A" / "Machine A" / "proposal.mat"
    measurement_path.parent.mkdir(parents=True)
    measurement_path.touch()
    engagement = np.array(
        [ENGAGEMENT_OUTSIDE_MATERIAL, ENGAGEMENT_UNKNOWN_CUTTING],
        dtype=int,
    )
    stability = np.array([STABILITY_NA, STABILITY_STABLE], dtype=int)
    confidence = np.array([0.9, 0.8], dtype=float)
    base_args = {
        "engagement": engagement,
        "engagement_confidence": confidence,
        "stability": stability,
        "stability_confidence": confidence,
        "fs": 1.0,
        "output_dir": str(tmp_path / "labels"),
        "labeler_id": "user-two",
        "data_dir": str(data_root),
    }
    json_path = export_label_tracks_to_annotation_json(
        str(measurement_path),
        "Machine A",
        1000.0,
        **base_args,
        auto_proba=np.array([[0.9, 0.1], [0.2, 0.8]], dtype=float),
        auto_model_id="test-model",
        auto_engagement=engagement,
        auto_stability=stability,
    )
    stored = load_classification_sets_from_annotation_json(json_path)

    export_label_tracks_to_annotation_json(
        str(measurement_path),
        "Machine A",
        1000.0,
        **base_args,
        classification_sets=stored,
    )

    assert load_classification_sets_from_annotation_json(json_path) == stored


def test_current_annotation_without_comment_remains_loadable(tmp_path: Path) -> None:
    data_root = tmp_path / "measurement_data"
    measurement_path = data_root / "Project A" / "Machine A" / "old-current.mat"
    measurement_path.parent.mkdir(parents=True)
    measurement_path.touch()
    json_path = export_label_tracks_to_annotation_json(
        str(measurement_path),
        "Machine A",
        1000.0,
        engagement=np.array([ENGAGEMENT_OUTSIDE_MATERIAL], dtype=int),
        engagement_confidence=np.array([0.9], dtype=float),
        stability=np.array([STABILITY_NA], dtype=int),
        stability_confidence=np.array([0.0], dtype=float),
        fs=1.0,
        output_dir=str(tmp_path / "labels"),
        labeler_id="user-two",
        data_dir=str(data_root),
    )

    with open(json_path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    payload["label_sets"][0].pop("comment")
    Path(json_path).write_text(json.dumps(payload), encoding="utf-8")

    assert is_annotation_json_data(payload)
    assert load_label_comment_from_annotation_json(
        json_path,
        labeler_id="user-two",
    ) == ""


def test_previous_annotation_schema_without_file_tags_remains_loadable(tmp_path: Path) -> None:
    data_root = tmp_path / "measurement_data"
    measurement_path = data_root / "Project A" / "Machine A" / "previous-schema.mat"
    measurement_path.parent.mkdir(parents=True)
    measurement_path.touch()
    json_path = export_label_tracks_to_annotation_json(
        str(measurement_path),
        "Machine A",
        1000.0,
        engagement=np.array([ENGAGEMENT_OUTSIDE_MATERIAL, ENGAGEMENT_STEADY], dtype=int),
        engagement_confidence=np.array([0.9, 0.8], dtype=float),
        stability=np.array([STABILITY_NA, STABILITY_STABLE], dtype=int),
        stability_confidence=np.array([0.0, 0.7], dtype=float),
        fs=2.0,
        output_dir=str(tmp_path / "labels"),
        labeler_id="user-two",
        data_dir=str(data_root),
        label_comment="older export",
        file_tags=["relevant"],
    )

    payload = json.loads(Path(json_path).read_text(encoding="utf-8"))
    payload["schema_version"] = "2026-06-09"
    payload["label_sets"][0].pop("file_tags")
    Path(json_path).write_text(json.dumps(payload), encoding="utf-8")

    loaded = load_label_tracks_from_annotation_json(
        json_path,
        n_samples=2,
        fs=2.0,
        labeler_id="user-two",
    )

    assert is_annotation_json_data(payload)
    assert loaded.engagement.tolist() == [ENGAGEMENT_OUTSIDE_MATERIAL, ENGAGEMENT_STEADY]
    assert loaded.stability.tolist() == [STABILITY_NA, STABILITY_STABLE]
    assert load_label_comment_from_annotation_json(json_path, labeler_id="user-two") == "older export"
    assert load_file_tags_from_annotation_json(json_path, labeler_id="user-two") == []


def test_annotation_json_resolves_legacy_material_entry_exit_on_export(tmp_path: Path) -> None:
    measurement_path = (
        tmp_path / "measurement_data" / "Project A" / "Example Mill One" / "entry_exit.mat"
    )
    measurement_path.parent.mkdir(parents=True)
    measurement_path.touch()
    engagement = np.array(
        [
            ENGAGEMENT_OUTSIDE_MATERIAL,
            ENGAGEMENT_MATERIAL_ENTRY_EXIT,
            ENGAGEMENT_STEADY,
            ENGAGEMENT_STEADY,
            ENGAGEMENT_MATERIAL_ENTRY_EXIT,
            ENGAGEMENT_OUTSIDE_MATERIAL,
        ],
        dtype=int,
    )
    stability = np.array(
        [STABILITY_NA, STABILITY_NA, STABILITY_STABLE, STABILITY_STABLE, STABILITY_NA, STABILITY_NA],
        dtype=int,
    )
    confidence = np.ones(engagement.size, dtype=float)

    json_path = export_label_tracks_to_annotation_json(
        str(measurement_path),
        "Example Mill One",
        18000.0,
        engagement=engagement,
        engagement_confidence=confidence,
        stability=stability,
        stability_confidence=confidence,
        fs=2.0,
        output_dir=str(tmp_path / "labels"),
        labeler_id="user-two",
        data_dir=str(tmp_path / "measurement_data"),
    )

    with open(json_path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    process_codes = [
        segment["label_code"]
        for segment in payload["label_sets"][0]["process_segments"]
    ]

    assert "material_entry_exit" not in process_codes
    assert process_codes == [
        "outside_material",
        "material_entry",
        "steady_engagement",
        "material_exit",
        "outside_material",
    ]


def test_annotation_json_synthesizes_time_origin_when_missing(tmp_path: Path) -> None:
    measurement_path = (
        tmp_path / "measurement_data" / "Project A" / "Example Mill One" / "11.mat"
    )
    measurement_path.parent.mkdir(parents=True)
    measurement_path.touch()
    output_dir = tmp_path / "labels"
    engagement = np.array([ENGAGEMENT_OUTSIDE_MATERIAL, ENGAGEMENT_OUTSIDE_MATERIAL], dtype=int)
    stability = np.array([STABILITY_NA, STABILITY_NA], dtype=int)
    confidence = np.ones(2, dtype=float)

    json_path = export_label_tracks_to_annotation_json(
        str(measurement_path),
        "Example Mill One",
        18000.0,
        engagement=engagement,
        engagement_confidence=confidence,
        stability=stability,
        stability_confidence=confidence,
        fs=2.0,
        output_dir=str(output_dir),
        labeler_id="user-two",
        data_dir=str(tmp_path / "measurement_data"),
    )

    with open(json_path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)

    assert payload["measurement"]["time_origin_utc"]
    assert payload["measurement"]["time_origin_utc_is_synthetic"] is True
    assert payload["label_sets"][0]["process_segments"][0]["start_time_utc"]


def test_annotation_json_emits_microsecond_utc_for_high_sample_rates(tmp_path: Path) -> None:
    measurement_path = (
        tmp_path / "measurement_data" / "Project A" / "Machine A" / "100khz.mat"
    )
    measurement_path.parent.mkdir(parents=True)
    measurement_path.touch()
    output_dir = tmp_path / "labels"

    fs = 100_000.0
    engagement = np.array(
        [
            ENGAGEMENT_OUTSIDE_MATERIAL,
            ENGAGEMENT_STEADY,
            ENGAGEMENT_STEADY,
        ],
        dtype=int,
    )
    stability = np.array([STABILITY_NA, STABILITY_STABLE, STABILITY_STABLE], dtype=int)
    confidence = np.ones(engagement.size, dtype=float)

    json_path = export_label_tracks_to_annotation_json(
        str(measurement_path),
        "Machine A",
        1000.0,
        engagement=engagement,
        engagement_confidence=confidence,
        stability=stability,
        stability_confidence=confidence,
        fs=fs,
        output_dir=str(output_dir),
        labeler_id="user-two",
        data_dir=str(tmp_path / "measurement_data"),
        metadata={"time_origin_utc": "2026-06-01T10:00:00Z"},
    )

    with open(json_path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)

    process_segments = payload["label_sets"][0]["process_segments"]
    assert process_segments[0]["end_sample"] == 1
    assert process_segments[0]["end_time_utc"] == "2026-06-01T10:00:00.000010Z"
    assert process_segments[1]["start_sample"] == 1
    assert process_segments[1]["start_time_utc"] == "2026-06-01T10:00:00.000010Z"
    assert process_segments[1]["end_time_utc"] == "2026-06-01T10:00:00.000030Z"


def test_label_load_finds_matching_source_by_sha256_after_path_change(tmp_path: Path) -> None:
    source_root = tmp_path / "computer-a" / "measurement_data"
    source_path = source_root / "Project A" / "Machine A" / "measurement.mat"
    source_path.parent.mkdir(parents=True)
    source_path.write_bytes(b"portable measurement bytes")
    output_dir = tmp_path / "labels"
    engagement = np.array([ENGAGEMENT_OUTSIDE_MATERIAL, ENGAGEMENT_STEADY], dtype=int)
    stability = np.array([STABILITY_NA, STABILITY_STABLE], dtype=int)
    confidence = np.ones(2, dtype=float)

    exported_path = export_label_tracks_to_annotation_json(
        str(source_path),
        "Machine A",
        1000.0,
        engagement=engagement,
        engagement_confidence=confidence,
        stability=stability,
        stability_confidence=confidence,
        fs=2.0,
        output_dir=str(output_dir),
        labeler_id="portable",
        data_dir=str(source_root),
    )

    target_root = tmp_path / "computer-b" / "measurement_data"
    target_path = target_root / "Different Project" / "Renamed Machine Folder" / "renamed.mat"
    target_path.parent.mkdir(parents=True)
    target_path.write_bytes(source_path.read_bytes())

    result = load_label_tracks_for_measurement(
        str(target_path),
        "Machine A",
        2,
        2.0,
        output_dir=str(output_dir),
        labeler_id="portable",
        data_dir=str(target_root),
    )

    assert result.status is LabelLoadStatus.LOADED
    assert result.path == exported_path
    assert result.tracks is not None
    assert result.tracks.engagement.tolist() == engagement.tolist()
    assert result.tracks.stability.tolist() == stability.tolist()


def test_label_load_rejects_path_match_when_source_file_changed(tmp_path: Path) -> None:
    data_root = tmp_path / "measurement_data"
    measurement_path = data_root / "Project A" / "Machine A" / "measurement.mat"
    measurement_path.parent.mkdir(parents=True)
    measurement_path.write_bytes(b"original bytes")
    output_dir = tmp_path / "labels"
    engagement = np.array([ENGAGEMENT_OUTSIDE_MATERIAL, ENGAGEMENT_STEADY], dtype=int)
    stability = np.array([STABILITY_NA, STABILITY_STABLE], dtype=int)
    confidence = np.ones(2, dtype=float)

    exported_path = export_label_tracks_to_annotation_json(
        str(measurement_path),
        "Machine A",
        1000.0,
        engagement=engagement,
        engagement_confidence=confidence,
        stability=stability,
        stability_confidence=confidence,
        fs=2.0,
        output_dir=str(output_dir),
        labeler_id="portable",
        data_dir=str(data_root),
    )
    measurement_path.write_bytes(b"different source bytes")

    result = load_label_tracks_for_measurement(
        str(measurement_path),
        "Machine A",
        2,
        2.0,
        output_dir=str(output_dir),
        labeler_id="portable",
        data_dir=str(data_root),
    )

    assert os.path.exists(exported_path)
    assert result.status is LabelLoadStatus.SOURCE_MISMATCH
    assert result.tracks is None
    assert result.path == exported_path
    # The save target is diverted so the mismatched file cannot be overwritten.
    assert result.target_path != exported_path
    assert ".source-mismatch-" in result.target_path


def test_hash_lookup_does_not_substitute_a_different_label_set(tmp_path: Path) -> None:
    source_root = tmp_path / "computer-a"
    source_path = source_root / "Project A" / "Machine A" / "measurement.mat"
    source_path.parent.mkdir(parents=True)
    source_path.write_bytes(b"same measurement")
    output_dir = tmp_path / "labels"
    engagement = np.array([ENGAGEMENT_OUTSIDE_MATERIAL], dtype=int)
    stability = np.array([STABILITY_NA], dtype=int)
    confidence = np.ones(1, dtype=float)
    export_label_tracks_to_annotation_json(
        str(source_path),
        "Machine A",
        1000.0,
        engagement=engagement,
        engagement_confidence=confidence,
        stability=stability,
        stability_confidence=confidence,
        fs=1.0,
        output_dir=str(output_dir),
        labeler_id="user-two",
        data_dir=str(source_root),
    )

    target_root = tmp_path / "computer-b"
    target_path = target_root / "Project B" / "Other" / "renamed.mat"
    target_path.parent.mkdir(parents=True)
    target_path.write_bytes(source_path.read_bytes())

    resolved_path = resolve_label_json_path(
        str(target_path),
        "Machine A",
        output_dir=str(output_dir),
        labeler_id="labeler-c",
        data_dir=str(target_root),
    )

    # Content-addressed aggregate storage intentionally resolves both paths to
    # one measurement file, but it must not substitute User Two's set for Labeler-c.
    assert os.path.exists(resolved_path)
    result = load_label_tracks_for_measurement(
        str(target_path),
        "Machine A",
        1,
        1.0,
        output_dir=str(output_dir),
        labeler_id="labeler-c",
        data_dir=str(target_root),
    )
    assert result.status is LabelLoadStatus.MISSING


def test_runtime_rejects_aas_and_intermediate_annotation_files(
    tmp_path: Path,
    monkeypatch,
) -> None:
    data_root = tmp_path / "measurement_data"
    measurement_path = data_root / "Project A" / "Machine A" / "measurement.mat"
    measurement_path.parent.mkdir(parents=True)
    measurement_path.write_bytes(b"measurement")
    output_dir = tmp_path / "labels"
    output_dir.mkdir()

    canonical_path = Path(
        resolve_label_json_path(
            str(measurement_path),
            "Machine A",
            output_dir=str(output_dir),
            labeler_id="user-two",
            data_dir=str(data_root),
        )
    )
    monkeypatch.setattr(
        "labeling_tool.io.label_io.get_default_labeler_id",
        lambda: "user-two",
    )

    aas_payload = {
        "idShort": "TimeSeriesData",
        "submodelElements": [{"idShort": "Segments", "value": []}],
    }
    canonical_path.write_text(json.dumps(aas_payload), encoding="utf-8")
    result = load_label_tracks_for_measurement(
        str(measurement_path),
        "Machine A",
        1,
        1.0,
        output_dir=str(output_dir),
        labeler_id="user-two",
        data_dir=str(data_root),
    )
    assert result.status is LabelLoadStatus.CORRUPT
    assert result.tracks is None
    assert result.path == str(canonical_path)
    assert not is_file_labeled(
        str(measurement_path),
        "Machine A",
        output_dir=str(output_dir),
        data_dir=str(data_root),
    )

    intermediate_payload = {
        "schema_version": "2026-06-04",
        "label_model": "process_stability",
        "project_key": "project-a",
        "measurement": {
            "measurement_key": "old",
            "relative_source_path": "Project A/Machine A/measurement.mat",
        },
        "label_sets": [
            {
                "label_set_key": "user-two",
                "process_segments": [],
                "stability_segments": [],
            }
        ],
    }
    canonical_path.write_text(json.dumps(intermediate_payload), encoding="utf-8")
    assert not is_annotation_json_data(intermediate_payload)
    result = load_label_tracks_for_measurement(
        str(measurement_path),
        "Machine A",
        1,
        1.0,
        output_dir=str(output_dir),
        labeler_id="user-two",
        data_dir=str(data_root),
    )
    assert result.status is LabelLoadStatus.UNSUPPORTED_SCHEMA
    assert result.tracks is None
