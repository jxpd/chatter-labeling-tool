# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Comparison source normalization and metric tests."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

PROJECT_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from labeling_tool.label_schema import (
    ENGAGEMENT_MATERIAL_ENTRY,
    ENGAGEMENT_OUTSIDE_MATERIAL,
    ENGAGEMENT_SPINDLE_OFF,
    ENGAGEMENT_STEADY,
    ENGAGEMENT_UNKNOWN_CUTTING,
    ENGAGEMENT_VARYING,
    STABILITY_CHATTER,
    STABILITY_NA,
    STABILITY_STABLE,
    STABILITY_TRANSITION,
)
from labeling_tool.io.annotation_json import (
    export_label_tracks_to_annotation_json,
)
from labeling_tool.services.label_source_engine import (
    compute_label_track_agreement,
    CURRENT_LABEL_SOURCE_ID,
    find_label_source_path_for_file,
    get_file_label_source_agreement,
    get_file_label_source_stats,
    get_label_presence_source_display_name,
    LABEL_AGREEMENT_STABILITY_SCOPE_ALL,
    LABEL_AGREEMENT_STABILITY_SCOPE_ENGAGED_BOTH,
    LABEL_AGREEMENT_TRACK_BOTH,
    LABEL_AGREEMENT_TRACK_PROCESS,
    LABEL_AGREEMENT_TRACK_STABILITY,
    LABEL_AGREEMENT_TRANSITION_CHATTER,
    LABEL_AGREEMENT_TRANSITION_EXCLUDE,
    LABEL_AGREEMENT_TRANSITION_STABLE,
    list_label_presence_sources,
    list_label_sources,
    list_saved_labeler_ids_for_files,
)
from labeling_tool.services import label_source_engine as label_source_engine_module
from labeling_tool.ui.widgets.label_comparison_widget import (
    ComparisonSourceView,
    build_comparison_source_view,
    build_label_comparison_stats,
)


def _descriptor(source_id: str, display_name: str):
    return SimpleNamespace(
        source_id=source_id,
        display_name=display_name,
        role="reference_manual",
    )


def _document(tmp_path: Path):
    file_path = tmp_path / "Project A" / "Test Machine" / "measurement.mat"
    file_path.parent.mkdir(parents=True)
    file_path.touch()
    n = 6
    return SimpleNamespace(
        file_path=str(file_path),
        data_dir=str(tmp_path),
        signal_x=np.zeros(n),
        fs=2.0,
        metadata={"machine": "Test Machine"},
        stability_labels=np.array([STABILITY_STABLE, STABILITY_STABLE, STABILITY_CHATTER, STABILITY_NA, STABILITY_NA, STABILITY_NA]),
        stability_confidence=np.ones(n),
        engagement_labels=np.array([
            ENGAGEMENT_UNKNOWN_CUTTING,
            ENGAGEMENT_UNKNOWN_CUTTING,
            ENGAGEMENT_UNKNOWN_CUTTING,
            ENGAGEMENT_OUTSIDE_MATERIAL,
            ENGAGEMENT_MATERIAL_ENTRY,
            ENGAGEMENT_SPINDLE_OFF,
        ]),
        engagement_confidence=np.ones(n),
        labels=np.array([1, 1, 0, 3, 4, 5]),
        confidence=np.ones(n),
        label_export_dir=str(tmp_path / "labels"),
    )


def test_legacy_source_view_uses_schema_migration_for_comparison_tracks(tmp_path: Path) -> None:
    document = _document(tmp_path)
    result = SimpleNamespace(
        descriptor=_descriptor("imported:manual", "Manual Import"),
        labels=np.array([1, 1, 0, 3, 4, 5]),
        confidence=np.ones(6),
        meta={},
    )

    stability = build_comparison_source_view(document, result, "stability")
    engagement = build_comparison_source_view(document, result, "engagement")

    assert stability.labels.tolist() == [
        STABILITY_STABLE,
        STABILITY_STABLE,
        STABILITY_CHATTER,
        STABILITY_NA,
        STABILITY_NA,
        STABILITY_NA,
    ]
    assert engagement.labels.tolist() == [
        ENGAGEMENT_UNKNOWN_CUTTING,
        ENGAGEMENT_UNKNOWN_CUTTING,
        ENGAGEMENT_UNKNOWN_CUTTING,
        ENGAGEMENT_OUTSIDE_MATERIAL,
        ENGAGEMENT_MATERIAL_ENTRY,
        ENGAGEMENT_SPINDLE_OFF,
    ]


def test_current_source_view_uses_native_document_tracks(tmp_path: Path) -> None:
    document = _document(tmp_path)
    result = SimpleNamespace(
        descriptor=_descriptor(CURRENT_LABEL_SOURCE_ID, "Current Label State"),
        labels=document.labels,
        confidence=document.confidence,
        meta={},
    )

    view = build_comparison_source_view(document, result, "engagement")

    assert view.labels.tolist() == document.engagement_labels.tolist()


def test_comparison_lane_name_identifies_model_and_postprocessing(
    tmp_path: Path,
) -> None:
    document = _document(tmp_path)
    result = SimpleNamespace(
        descriptor=_descriptor(CURRENT_LABEL_SOURCE_ID, "Current Label State"),
        labels=document.labels,
        confidence=document.confidence,
        meta={
            "current_label_origin": {
                "model_path": "/models/example-rf.pkl",
                "postprocessing": {
                    "seq_decode_enabled": True,
                    "seq_decode_mode": "viterbi",
                    "seq_proba_smooth_windows": 3,
                    "seq_min_run_windows": 2,
                    "seq_boundary_snap": False,
                },
            }
        },
    )

    view = build_comparison_source_view(document, result, "stability")

    assert view.display_name == (
        "Current labels · example-rf.pkl · "
        "viterbi, smooth 3, min-run 2, snap off"
    )


def test_label_comparison_stats_report_pairwise_disagreement_intervals() -> None:
    sources = [
        ComparisonSourceView(
            source_id="a",
            display_name="A",
            role_text="manual",
            labels=np.array([1, 1, 0, 0]),
            confidence=np.ones(4),
        ),
        ComparisonSourceView(
            source_id="b",
            display_name="B",
            role_text="manual",
            labels=np.array([1, 0, 0, 1]),
            confidence=np.ones(4),
        ),
    ]

    stats = build_label_comparison_stats(sources, fs=2.0, label_track="stability")

    assert stats.pairwise_agreement[0].agreement_count == 2
    assert stats.pairwise_agreement[0].agreement_pct == 50.0
    assert [(item.start_sample, item.end_sample) for item in stats.disagreement_intervals] == [
        (1, 2),
        (3, 4),
    ]


def test_file_agreement_can_compare_process_stability_or_joint_tracks() -> None:
    source_a = SimpleNamespace(
        engagement=np.array([
            ENGAGEMENT_OUTSIDE_MATERIAL,
            ENGAGEMENT_STEADY,
            ENGAGEMENT_STEADY,
            ENGAGEMENT_STEADY,
        ]),
        stability=np.array([
            STABILITY_NA,
            STABILITY_STABLE,
            STABILITY_TRANSITION,
            STABILITY_CHATTER,
        ]),
    )
    source_b = SimpleNamespace(
        engagement=np.array([
            ENGAGEMENT_OUTSIDE_MATERIAL,
            ENGAGEMENT_OUTSIDE_MATERIAL,
            ENGAGEMENT_STEADY,
            ENGAGEMENT_VARYING,
        ]),
        stability=np.array([
            STABILITY_NA,
            STABILITY_NA,
            STABILITY_STABLE,
            STABILITY_STABLE,
        ]),
    )

    process = compute_label_track_agreement(
        source_a,
        source_b,
        track=LABEL_AGREEMENT_TRACK_PROCESS,
    )
    stability_engaged = compute_label_track_agreement(
        source_a,
        source_b,
        track=LABEL_AGREEMENT_TRACK_STABILITY,
        stability_scope=LABEL_AGREEMENT_STABILITY_SCOPE_ENGAGED_BOTH,
    )
    stability_all = compute_label_track_agreement(
        source_a,
        source_b,
        track=LABEL_AGREEMENT_TRACK_STABILITY,
        stability_scope=LABEL_AGREEMENT_STABILITY_SCOPE_ALL,
    )
    both = compute_label_track_agreement(
        source_a,
        source_b,
        track=LABEL_AGREEMENT_TRACK_BOTH,
        stability_scope=LABEL_AGREEMENT_STABILITY_SCOPE_ENGAGED_BOTH,
    )

    assert (process["agreement_count"], process["sample_count"]) == (2, 4)
    assert (stability_engaged["agreement_count"], stability_engaged["sample_count"]) == (0, 2)
    assert (stability_all["agreement_count"], stability_all["sample_count"]) == (1, 4)
    assert (both["agreement_count"], both["sample_count"]) == (1, 4)
    assert both["stability_sample_count"] == 2


def test_file_agreement_transition_modes_are_explicit() -> None:
    source_a = SimpleNamespace(
        engagement=np.full(3, ENGAGEMENT_STEADY),
        stability=np.array([STABILITY_TRANSITION, STABILITY_TRANSITION, STABILITY_STABLE]),
    )
    source_b = SimpleNamespace(
        engagement=np.full(3, ENGAGEMENT_STEADY),
        stability=np.array([STABILITY_STABLE, STABILITY_CHATTER, STABILITY_STABLE]),
    )

    as_is = compute_label_track_agreement(
        source_a,
        source_b,
        track=LABEL_AGREEMENT_TRACK_STABILITY,
    )
    as_stable = compute_label_track_agreement(
        source_a,
        source_b,
        track=LABEL_AGREEMENT_TRACK_STABILITY,
        transition_mode=LABEL_AGREEMENT_TRANSITION_STABLE,
    )
    as_chatter = compute_label_track_agreement(
        source_a,
        source_b,
        track=LABEL_AGREEMENT_TRACK_STABILITY,
        transition_mode=LABEL_AGREEMENT_TRANSITION_CHATTER,
    )
    excluded = compute_label_track_agreement(
        source_a,
        source_b,
        track=LABEL_AGREEMENT_TRACK_STABILITY,
        transition_mode=LABEL_AGREEMENT_TRANSITION_EXCLUDE,
    )

    assert (as_is["agreement_count"], as_is["sample_count"]) == (1, 3)
    assert (as_stable["agreement_count"], as_stable["sample_count"]) == (2, 3)
    assert (as_chatter["agreement_count"], as_chatter["sample_count"]) == (2, 3)
    assert (excluded["agreement_count"], excluded["sample_count"]) == (1, 1)
    assert excluded["excluded_transition_count"] == 2


def test_joint_agreement_still_counts_process_mismatch_when_transition_is_excluded() -> None:
    source_a = SimpleNamespace(
        engagement=np.array([ENGAGEMENT_STEADY, ENGAGEMENT_STEADY]),
        stability=np.array([STABILITY_TRANSITION, STABILITY_STABLE]),
    )
    source_b = SimpleNamespace(
        engagement=np.array([ENGAGEMENT_VARYING, ENGAGEMENT_STEADY]),
        stability=np.array([STABILITY_STABLE, STABILITY_STABLE]),
    )

    result = compute_label_track_agreement(
        source_a,
        source_b,
        track=LABEL_AGREEMENT_TRACK_BOTH,
        transition_mode=LABEL_AGREEMENT_TRANSITION_EXCLUDE,
    )

    assert (result["agreement_count"], result["sample_count"]) == (1, 2)
    assert result["excluded_transition_count"] == 1


def test_file_agreement_preserves_both_saved_label_tracks(
    tmp_path: Path,
    monkeypatch,
) -> None:
    measurement_path = tmp_path / "measurement.mat"
    measurement_path.touch()
    saved_path = tmp_path / "saved.json"
    reviewer_path = tmp_path / "reviewer.json"
    saved_path.touch()
    reviewer_path.touch()
    saved_tracks = SimpleNamespace(
        engagement=np.array([ENGAGEMENT_STEADY, ENGAGEMENT_OUTSIDE_MATERIAL]),
        stability=np.array([STABILITY_STABLE, STABILITY_NA]),
    )
    reviewer_tracks = SimpleNamespace(
        engagement=np.array([ENGAGEMENT_UNKNOWN_CUTTING, ENGAGEMENT_OUTSIDE_MATERIAL]),
        stability=np.array([STABILITY_STABLE, STABILITY_NA]),
    )

    monkeypatch.setattr(
        label_source_engine_module,
        "find_label_source_path_for_file",
        lambda _file_path, _machine, source_id, **_kwargs: (
            str(saved_path) if source_id == "saved:annotation_json" else str(reviewer_path)
        ),
    )
    monkeypatch.setattr(
        label_source_engine_module,
        "load_label_tracks_from_annotation_json",
        lambda path, *_args, **_kwargs: saved_tracks if path == str(saved_path) else reviewer_tracks,
    )

    result = get_file_label_source_agreement(
        str(measurement_path),
        "Test Machine",
        "saved:annotation_json",
        "saved:reviewer",
        scan_entry={"len": 2, "fs": 1000.0},
        track=LABEL_AGREEMENT_TRACK_PROCESS,
    )

    # The saved process label remains Steady instead of being flattened to the
    # legacy Stable class and re-expanded as Unknown Cutting.
    assert (result["agreement_count"], result["sample_count"]) == (1, 2)
    assert result["agreement_pct"] == 50.0


def test_file_presence_sources_include_discovered_non_default_labelers(monkeypatch) -> None:
    monkeypatch.setattr(label_source_engine_module, "get_default_labeler_id", lambda: "labeler-a")

    sources = list_label_presence_sources(["reviewer-2", "labeler-a", "reviewer-2"])

    assert sources == [
        ("saved:annotation_json", "Saved Labels (Default: labeler-a)"),
        ("saved:reviewer-2", "Saved Labels (reviewer-2)"),
    ]
    assert get_label_presence_source_display_name("saved:reviewer-2") == "Saved Labels (reviewer-2)"


def test_saved_labeler_discovery_is_limited_to_the_current_measurement_set(
    tmp_path: Path,
    monkeypatch,
) -> None:
    matching_path = tmp_path / "label_current_key__reviewer_2.json"
    reference_path = tmp_path / "renamed_annotation.json"
    unrelated_path = tmp_path / "label_other_key__outsider.json"
    for path in (matching_path, reference_path, unrelated_path):
        path.touch()

    monkeypatch.setattr(
        label_source_engine_module,
        "build_measurement_identity",
        lambda *_args, **_kwargs: {"measurement_key": "current_key"},
    )
    references = {
        str(matching_path): None,
        str(reference_path): {
            "measurement_key": "current_key",
            "labeler_ids": ("labeler-a",),
        },
        str(unrelated_path): {
            "measurement_key": "other_key",
            "labeler_ids": ("outsider",),
        },
    }
    monkeypatch.setattr(
        label_source_engine_module,
        "read_annotation_source_reference",
        lambda path: references[str(path)],
    )

    labeler_ids = list_saved_labeler_ids_for_files(
        [(str(tmp_path / "measurement.mat"), "Test Machine")],
        output_dir=str(tmp_path),
        data_dir=str(tmp_path),
    )

    assert labeler_ids == ["labeler-a", "reviewer-2"]


def test_saved_labeler_discovery_finds_relocated_measurement_labelers(
    tmp_path: Path,
    monkeypatch,
) -> None:
    measurement_path = tmp_path / "measurement.mat"
    measurement_path.write_bytes(b"same measurement bytes")
    relocated_path = tmp_path / "relocated_annotation.json"
    wrong_size_path = tmp_path / "wrong_size_annotation.json"
    relocated_path.touch()
    wrong_size_path.touch()

    monkeypatch.setattr(
        label_source_engine_module,
        "build_measurement_identity",
        lambda *_args, **_kwargs: {
            "measurement_key": "test-machine__measurement__new-path-digest"
        },
    )
    references = {
        str(relocated_path): {
            "measurement_key": "test-machine__measurement__old-path-digest",
            "source_size_bytes": measurement_path.stat().st_size,
            "labeler_ids": ("labeler-three",),
        },
        str(wrong_size_path): {
            "measurement_key": "test-machine__measurement__another-digest",
            "source_size_bytes": measurement_path.stat().st_size + 1,
            "labeler_ids": ("unrelated-labeler",),
        },
    }
    monkeypatch.setattr(
        label_source_engine_module,
        "read_annotation_source_reference",
        lambda path: references[str(path)],
    )

    labeler_ids = list_saved_labeler_ids_for_files(
        [(str(measurement_path), "Test Machine")],
        output_dir=str(tmp_path),
        data_dir=str(tmp_path),
    )

    assert labeler_ids == ["labeler-three"]


def test_labeler_specific_file_source_resolves_and_loads_requested_labeler(
    tmp_path: Path,
    monkeypatch,
) -> None:
    measurement_path = tmp_path / "measurement.mat"
    labeler_a_path = tmp_path / "labeler-a.json"
    labeler_b_path = tmp_path / "labeler-b.json"
    for path in (measurement_path, labeler_a_path, labeler_b_path):
        path.touch()
    requested_labelers: list[str] = []

    monkeypatch.setattr(
        label_source_engine_module,
        "find_label_source_path_for_file",
        lambda _file_path, _machine, source_id, **_kwargs: (
            str(labeler_a_path) if source_id == "saved:labeler-a" else str(labeler_b_path)
        ),
    )

    def fake_load_tracks(_path, _n, _fs, *, labeler_id):
        requested_labelers.append(labeler_id)
        if labeler_id == "labeler-a":
            return SimpleNamespace(
                engagement=np.array([ENGAGEMENT_STEADY, ENGAGEMENT_OUTSIDE_MATERIAL]),
                stability=np.array([STABILITY_STABLE, STABILITY_NA]),
            )
        return SimpleNamespace(
            engagement=np.array([ENGAGEMENT_STEADY, ENGAGEMENT_STEADY]),
            stability=np.array([STABILITY_STABLE, STABILITY_STABLE]),
        )

    monkeypatch.setattr(
        label_source_engine_module,
        "load_label_tracks_from_annotation_json",
        fake_load_tracks,
    )

    result = get_file_label_source_agreement(
        str(measurement_path),
        "Test Machine",
        "saved:labeler-a",
        "saved:labeler-b",
        scan_entry={"len": 2, "fs": 1000.0},
        track=LABEL_AGREEMENT_TRACK_PROCESS,
    )

    assert requested_labelers == ["labeler-a", "labeler-b"]
    assert (result["agreement_count"], result["sample_count"]) == (1, 2)


def test_file_source_path_for_explicit_labeler_uses_that_labeler(
    tmp_path: Path,
    monkeypatch,
) -> None:
    label_path = tmp_path / "reviewer.json"
    label_path.touch()
    requested_labelers: list[str] = []

    def fake_paths(*_args, labeler_id, **_kwargs):
        requested_labelers.append(labeler_id)
        return [str(label_path)]

    monkeypatch.setattr(label_source_engine_module, "iter_label_json_paths", fake_paths)

    result = find_label_source_path_for_file(
        str(tmp_path / "measurement.mat"),
        "Test Machine",
        "saved:reviewer-2",
        output_dir=str(tmp_path),
    )

    assert result == str(label_path.resolve())
    assert requested_labelers == ["reviewer-2"]


def test_file_source_path_falls_back_to_checksum_matched_relocated_json(
    tmp_path: Path,
    monkeypatch,
) -> None:
    measurement_path = tmp_path / "measurement.mat"
    relocated_path = tmp_path / "relocated_annotation.json"
    measurement_path.touch()
    relocated_path.touch()
    monkeypatch.setattr(
        label_source_engine_module,
        "iter_label_json_paths",
        lambda *_args, **_kwargs: [str(tmp_path / "missing_canonical.json")],
    )
    monkeypatch.setattr(
        label_source_engine_module,
        "find_label_json_paths_for_measurement",
        lambda *_args, **_kwargs: [str(relocated_path)],
    )
    monkeypatch.setattr(
        label_source_engine_module,
        "read_annotation_source_reference",
        lambda _path: {"labeler_ids": ("labeler-three",)},
    )

    result = find_label_source_path_for_file(
        str(measurement_path),
        "Test Machine",
        "saved:labeler_three",
        output_dir=str(tmp_path),
    )

    assert result == str(relocated_path.resolve())


def test_file_source_path_can_skip_legacy_directory_fallback_with_known_checksum(
    tmp_path: Path,
    monkeypatch,
) -> None:
    checksum = "b" * 64
    requested_checksums: list[str | None] = []

    def fake_paths(*_args, source_sha256=None, **_kwargs):
        requested_checksums.append(source_sha256)
        return [str(tmp_path / "missing_canonical.json")]

    def unexpected_fallback(*_args, **_kwargs):
        raise AssertionError("Known canonical checksums must not trigger a full directory scan")

    monkeypatch.setattr(label_source_engine_module, "iter_label_json_paths", fake_paths)
    monkeypatch.setattr(
        label_source_engine_module,
        "find_label_json_paths_for_measurement",
        unexpected_fallback,
    )

    result = find_label_source_path_for_file(
        str(tmp_path / "measurement.mat"),
        "Test Machine",
        "saved:reviewer-2",
        output_dir=str(tmp_path),
        source_sha256=checksum,
        allow_checksum_fallback=False,
    )

    assert result is None
    assert requested_checksums == [checksum]


def test_default_saved_alias_cannot_be_compared_with_the_same_explicit_labeler(
    monkeypatch,
) -> None:
    monkeypatch.setattr(label_source_engine_module, "get_default_labeler_id", lambda: "labeler-a")

    result = get_file_label_source_agreement(
        "measurement.mat",
        "Test Machine",
        "saved:annotation_json",
        "saved:labeler-a",
        scan_entry={"len": 2, "fs": 1000.0},
    )

    assert result["exists"] is False
    assert result["error"] == "Choose two different label sources."


def test_cross_labeler_file_agreement_is_unavailable_when_one_label_set_is_missing(
    tmp_path: Path,
    monkeypatch,
) -> None:
    labeler_a_path = tmp_path / "labeler-a.json"
    labeler_a_path.touch()
    monkeypatch.setattr(
        label_source_engine_module,
        "find_label_source_path_for_file",
        lambda _file_path, _machine, source_id, **_kwargs: (
            str(labeler_a_path) if source_id == "saved:labeler-a" else None
        ),
    )
    monkeypatch.setattr(
        label_source_engine_module,
        "load_label_tracks_from_annotation_json",
        lambda *_args, **_kwargs: SimpleNamespace(
            engagement=np.array([ENGAGEMENT_STEADY]),
            stability=np.array([STABILITY_STABLE]),
        ),
    )

    result = get_file_label_source_agreement(
        str(tmp_path / "measurement.mat"),
        "Test Machine",
        "saved:labeler-a",
        "saved:labeler-b",
        scan_entry={"len": 1, "fs": 1000.0},
    )

    assert result["exists"] is False
    assert result["agreement_pct"] is None
    assert result["error"] == "Label source is not available for this file."


def test_file_statistics_resolve_an_explicit_saved_labeler(
    tmp_path: Path,
    monkeypatch,
) -> None:
    label_path = tmp_path / "reviewer.json"
    label_path.touch()
    requested_labelers: list[str] = []

    def fake_paths(*_args, labeler_id, **_kwargs):
        requested_labelers.append(labeler_id)
        return [str(label_path)]

    monkeypatch.setattr(label_source_engine_module, "iter_label_json_paths", fake_paths)
    monkeypatch.setattr(
        label_source_engine_module,
        "compute_saved_label_stats",
        lambda *_args, **_kwargs: {"exists": True, "segments": 3},
    )

    result = get_file_label_source_stats(
        str(tmp_path / "measurement.mat"),
        "Test Machine",
        "saved:reviewer-2",
        output_dir=str(tmp_path),
        scan_entry={"len": 10, "fs": 1000.0},
    )

    assert result["exists"] is True
    assert result["confidence_is_synthetic"] is False
    assert requested_labelers == ["reviewer-2"]


def test_file_statistics_reuses_the_scan_checksum(tmp_path: Path, monkeypatch) -> None:
    label_path = tmp_path / "reviewer.json"
    label_path.touch()
    checksum = "c" * 64
    requested_checksums: list[str | None] = []

    def fake_paths(*_args, source_sha256=None, **_kwargs):
        requested_checksums.append(source_sha256)
        return [str(label_path)]

    monkeypatch.setattr(label_source_engine_module, "iter_label_json_paths", fake_paths)
    monkeypatch.setattr(
        label_source_engine_module,
        "compute_saved_label_stats",
        lambda *_args, **_kwargs: {"exists": True},
    )

    result = get_file_label_source_stats(
        str(tmp_path / "measurement.mat"),
        "Test Machine",
        "saved:reviewer-2",
        output_dir=str(tmp_path),
        scan_entry={},
        source_sha256=checksum,
    )

    assert result["exists"] is True
    assert requested_checksums == [checksum]


def test_saved_label_sets_are_listed_as_comparison_sources(tmp_path: Path) -> None:
    document = _document(tmp_path)
    export_dir = Path(document.label_export_dir)
    export_dir.mkdir()
    export_label_tracks_to_annotation_json(
        document.file_path,
        document.metadata["machine"],
        1000.0,
        engagement=document.engagement_labels,
        engagement_confidence=document.engagement_confidence,
        stability=document.stability_labels,
        stability_confidence=document.stability_confidence,
        fs=document.fs,
        output_dir=str(export_dir),
        labeler_id="user-two",
        data_dir=document.data_dir,
    )

    sources = list_label_sources(document)
    source_ids = {source.source_id for source in sources}

    assert "saved:user-two" in source_ids


def test_legacy_csv_sidecars_are_ignored_by_comparison(tmp_path: Path) -> None:
    document = _document(tmp_path)
    measurement = Path(document.file_path)
    for prefix in ("hand_made", "matlab_app", "labeled", "acc_threshold", "fft_minus_harmonic_frequencies_a_x"):
        measurement.with_name(f"{prefix}_{measurement.stem}.csv").write_text("0\n2\n", encoding="utf-8")

    sources = list_label_sources(document)

    assert CURRENT_LABEL_SOURCE_ID in {source.source_id for source in sources}
    assert all(source.storage_kind != "imported" for source in sources)
