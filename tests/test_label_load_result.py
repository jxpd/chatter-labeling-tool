# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Status-model tests for saved-label loading and overwrite protection.

Covers the agreed P0 behavior: unreadable, unsupported, mismatched, or
length-inconsistent label files are reported explicitly and can never be
silently replaced by empty or auto-generated labels.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from labeling_tool.atomic_io import backup_path_for
from labeling_tool.io.annotation_json import (
    export_label_tracks_to_annotation_json,
    load_flat_labels_from_annotation_json,
)
from labeling_tool.io.label_errors import (
    AnnotationOverwriteError,
    AnnotationParseError,
    LabelLoadStatus,
)
from labeling_tool.io.label_io import (
    load_label_tracks_for_measurement,
)
from labeling_tool.label_schema import (
    ENGAGEMENT_OUTSIDE_MATERIAL,
    ENGAGEMENT_STEADY,
    STABILITY_NA,
    STABILITY_STABLE,
    UNLABELED_LABEL_ID,
)

N_SAMPLES = 4
FS = 2.0


def _make_measurement(tmp_path: Path) -> tuple[Path, Path]:
    data_root = tmp_path / "measurement_data"
    measurement_path = data_root / "Project A" / "Machine A" / "measurement.mat"
    measurement_path.parent.mkdir(parents=True)
    measurement_path.write_bytes(b"measurement bytes")
    output_dir = tmp_path / "labels"
    return measurement_path, output_dir


def _export_labels(measurement_path: Path, output_dir: Path, **overrides) -> str:
    engagement = np.array(
        [ENGAGEMENT_OUTSIDE_MATERIAL, ENGAGEMENT_STEADY, ENGAGEMENT_STEADY, ENGAGEMENT_STEADY],
        dtype=int,
    )
    stability = np.array(
        [STABILITY_NA, STABILITY_STABLE, STABILITY_STABLE, STABILITY_STABLE], dtype=int
    )
    confidence = np.ones(N_SAMPLES, dtype=float)
    kwargs = dict(
        engagement=engagement,
        engagement_confidence=confidence,
        stability=stability,
        stability_confidence=confidence,
        fs=FS,
        output_dir=str(output_dir),
        labeler_id="user-two",
        data_dir=str(measurement_path.parents[2]),
    )
    kwargs.update(overrides)
    return export_label_tracks_to_annotation_json(
        str(measurement_path),
        "Machine A",
        1000.0,
        **kwargs,
    )


def _load(measurement_path: Path, output_dir: Path, n_samples: int = N_SAMPLES):
    return load_label_tracks_for_measurement(
        str(measurement_path),
        "Machine A",
        n_samples,
        FS,
        output_dir=str(output_dir),
        labeler_id="user-two",
        data_dir=str(measurement_path.parents[2]),
    )


def test_missing_labels_report_missing_status(tmp_path: Path) -> None:
    measurement_path, output_dir = _make_measurement(tmp_path)

    result = _load(measurement_path, output_dir)

    assert result.status is LabelLoadStatus.MISSING
    assert result.tracks is None
    assert not result.blocks_loading
    expected_checksum = hashlib.sha256(measurement_path.read_bytes()).hexdigest()
    assert result.target_path.endswith(f"measurement_annotation_{expected_checksum}.json")


def test_valid_labels_report_loaded_status(tmp_path: Path) -> None:
    measurement_path, output_dir = _make_measurement(tmp_path)
    exported_path = _export_labels(measurement_path, output_dir)

    result = _load(measurement_path, output_dir)

    assert result.status is LabelLoadStatus.LOADED
    assert result.path == exported_path
    assert result.target_path == exported_path
    assert not result.blocks_loading
    assert result.tracks is not None
    assert result.tracks.engagement.tolist()[1] == ENGAGEMENT_STEADY


def test_previous_annotation_schema_still_loads(tmp_path: Path) -> None:
    measurement_path, output_dir = _make_measurement(tmp_path)
    exported_path = Path(_export_labels(measurement_path, output_dir))
    payload = json.loads(exported_path.read_text(encoding="utf-8"))
    payload["schema_version"] = "2026-06-09"
    payload["label_sets"][0].pop("file_tags", None)
    exported_path.write_text(json.dumps(payload), encoding="utf-8")

    result = _load(measurement_path, output_dir)

    assert result.status is LabelLoadStatus.LOADED
    assert not result.blocks_loading
    assert result.tracks is not None
    assert result.tracks.engagement.tolist()[1] == ENGAGEMENT_STEADY


def test_corrupt_label_file_is_never_treated_as_missing(tmp_path: Path) -> None:
    measurement_path, output_dir = _make_measurement(tmp_path)
    exported_path = Path(_export_labels(measurement_path, output_dir))
    exported_path.write_text('{"schema_version": "2026-07-12", "trunc', encoding="utf-8")

    result = _load(measurement_path, output_dir)

    assert result.status is LabelLoadStatus.CORRUPT
    assert result.blocks_loading
    assert result.tracks is None
    assert result.path == str(exported_path)
    assert result.error and "JSON" in result.error


def test_unsupported_schema_is_reported_distinctly(tmp_path: Path) -> None:
    measurement_path, output_dir = _make_measurement(tmp_path)
    exported_path = Path(_export_labels(measurement_path, output_dir))
    payload = json.loads(exported_path.read_text(encoding="utf-8"))
    payload["schema_version"] = "2099-01-01"
    exported_path.write_text(json.dumps(payload), encoding="utf-8")

    result = _load(measurement_path, output_dir)

    assert result.status is LabelLoadStatus.UNSUPPORTED_SCHEMA
    assert result.blocks_loading
    assert result.error and "2099-01-01" in result.error


def test_length_mismatch_is_reported_distinctly(tmp_path: Path) -> None:
    measurement_path, output_dir = _make_measurement(tmp_path)
    _export_labels(measurement_path, output_dir)

    result = _load(measurement_path, output_dir, n_samples=N_SAMPLES + 2)

    assert result.status is LabelLoadStatus.LENGTH_MISMATCH
    assert result.blocks_loading
    assert result.tracks is None
    assert result.error and str(N_SAMPLES) in result.error
    assert str(N_SAMPLES + 2) in result.error


def test_loaded_result_reports_existing_backup(tmp_path: Path) -> None:
    measurement_path, output_dir = _make_measurement(tmp_path)
    exported_path = _export_labels(measurement_path, output_dir)
    # Second save creates a .bak of the first version.
    _export_labels(measurement_path, output_dir, label_comment="updated")

    result = _load(measurement_path, output_dir)

    assert result.status is LabelLoadStatus.LOADED
    assert result.backup_path == backup_path_for(exported_path)
    assert Path(result.backup_path).exists()


def test_save_creates_backup_of_previous_version(tmp_path: Path) -> None:
    measurement_path, output_dir = _make_measurement(tmp_path)
    exported_path = Path(_export_labels(measurement_path, output_dir, label_comment="first"))
    first_version = json.loads(exported_path.read_text(encoding="utf-8"))

    _export_labels(measurement_path, output_dir, label_comment="second")

    backup = Path(backup_path_for(exported_path))
    assert backup.exists()
    backup_payload = json.loads(backup.read_text(encoding="utf-8"))
    assert backup_payload["label_sets"][0]["comment"] == "first"
    assert backup_payload["label_sets"][0]["comment"] == first_version["label_sets"][0]["comment"]
    current_payload = json.loads(exported_path.read_text(encoding="utf-8"))
    assert current_payload["label_sets"][0]["comment"] == "second"


def test_save_replaces_only_active_labeler_in_aggregate_file(tmp_path: Path) -> None:
    measurement_path, output_dir = _make_measurement(tmp_path)
    aggregate_path = Path(
        _export_labels(
            measurement_path,
            output_dir,
            labeler_id="labeler-a",
            label_comment="labeler-a stays",
        )
    )

    second_path = Path(
        _export_labels(
            measurement_path,
            output_dir,
            labeler_id="user-two",
            label_comment="user-two first",
        )
    )
    assert second_path == aggregate_path
    payload = json.loads(aggregate_path.read_text(encoding="utf-8"))
    assert [item["labeler_id"] for item in payload["label_sets"]] == [
        "labeler-a",
        "user-two",
    ]
    assert (
        next(item for item in payload["label_sets"] if item["labeler_id"] == "labeler-a")["comment"]
        == "labeler-a stays"
    )

    _export_labels(
        measurement_path,
        output_dir,
        labeler_id="user-two",
        label_comment="user-two updated",
    )
    updated = json.loads(aggregate_path.read_text(encoding="utf-8"))
    assert len(updated["label_sets"]) == 2
    comments = {item["labeler_id"]: item["comment"] for item in updated["label_sets"]}
    assert comments == {"labeler-a": "labeler-a stays", "user-two": "user-two updated"}

def test_save_refuses_to_overwrite_corrupt_file(tmp_path: Path) -> None:
    measurement_path, output_dir = _make_measurement(tmp_path)
    exported_path = Path(_export_labels(measurement_path, output_dir))
    exported_path.write_text("not json at all", encoding="utf-8")

    with pytest.raises(AnnotationOverwriteError):
        _export_labels(measurement_path, output_dir)

    assert exported_path.read_text(encoding="utf-8") == "not json at all"


def test_save_overwrites_corrupt_file_only_when_explicitly_allowed(tmp_path: Path) -> None:
    measurement_path, output_dir = _make_measurement(tmp_path)
    exported_path = Path(_export_labels(measurement_path, output_dir))
    exported_path.write_text("not json at all", encoding="utf-8")

    _export_labels(measurement_path, output_dir, allow_overwrite_invalid=True)

    payload = json.loads(exported_path.read_text(encoding="utf-8"))
    assert payload["label_sets"][0]["labeler_id"] == "user-two"


def test_save_refuses_to_overwrite_labels_of_other_measurement_version(tmp_path: Path) -> None:
    measurement_path, output_dir = _make_measurement(tmp_path)
    exported_path = Path(_export_labels(measurement_path, output_dir))
    original_payload = exported_path.read_text(encoding="utf-8")
    measurement_path.write_bytes(b"changed measurement bytes")

    with pytest.raises(AnnotationOverwriteError):
        _export_labels(measurement_path, output_dir)

    assert exported_path.read_text(encoding="utf-8") == original_payload


def test_flat_label_batch_loader_skips_unusable_files(tmp_path: Path) -> None:
    measurement_path, output_dir = _make_measurement(tmp_path)
    exported_path = Path(_export_labels(measurement_path, output_dir))
    exported_path.write_text("garbage", encoding="utf-8")

    labels, confidence = load_flat_labels_from_annotation_json(
        str(exported_path), N_SAMPLES, FS
    )

    assert labels is None
    assert confidence is None


def test_flat_label_batch_loader_honors_labeler_id(tmp_path: Path) -> None:
    """Regression: the flat loader must accept and forward ``labeler_id``.

    The training audit and the trainer call it as
    ``load_flat_labels_from_annotation_json(path, n, fs, labeler_id=...)``
    whenever a specific labeler is selected. Before the fix the parameter was
    missing, so every such call raised
    ``TypeError: ... unexpected keyword argument 'labeler_id'``; each
    measurement was then skipped and no training windows survived.
    """
    measurement_path, output_dir = _make_measurement(tmp_path)
    exported_path = _export_labels(measurement_path, output_dir)

    labels, confidence = load_flat_labels_from_annotation_json(
        str(exported_path), N_SAMPLES, FS, labeler_id="user-two"
    )

    # The selected labeler's labels are reconstructed (no TypeError, no skip).
    assert labels is not None and confidence is not None
    assert labels.shape == (N_SAMPLES,)
    assert STABILITY_STABLE in labels.tolist()

    # A labeler that has no label set in this file selects nothing, proving the
    # argument is honoured for selection instead of being silently ignored.
    ghost_labels, _ = load_flat_labels_from_annotation_json(
        str(exported_path), N_SAMPLES, FS, labeler_id="not-a-labeler"
    )
    assert np.all(ghost_labels == UNLABELED_LABEL_ID)
    assert not np.array_equal(labels, ghost_labels)


def test_strict_loader_raises_typed_parse_error(tmp_path: Path) -> None:
    measurement_path, output_dir = _make_measurement(tmp_path)
    exported_path = Path(_export_labels(measurement_path, output_dir))
    exported_path.write_text("garbage", encoding="utf-8")

    from labeling_tool.io.annotation_json import (
        load_label_tracks_from_annotation_json,
    )

    with pytest.raises(AnnotationParseError):
        load_label_tracks_from_annotation_json(str(exported_path), N_SAMPLES, FS)
