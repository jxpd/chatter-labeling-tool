# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Tests for label-file recovery: quarantine, backup restore, load-anyway."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from labeling_tool.io.annotation_json import (
    export_label_tracks_to_annotation_json,
    load_label_comment_from_annotation_json,
)
from labeling_tool.io.label_errors import (
    LabelLoadResult,
    LabelLoadStatus,
)
from labeling_tool.io.label_io import (
    load_label_tracks_for_measurement,
)
from labeling_tool.io.label_recovery import (
    BackupInspection,
    LabelRecoveryAction,
    available_recovery_actions,
    inspect_label_backup,
    quarantine_label_file,
    restore_label_backup,
)
from labeling_tool.label_schema import (
    ENGAGEMENT_OUTSIDE_MATERIAL,
    ENGAGEMENT_STEADY,
    STABILITY_NA,
    STABILITY_STABLE,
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


def _load(measurement_path: Path, output_dir: Path, n_samples: int = N_SAMPLES, **kwargs):
    return load_label_tracks_for_measurement(
        str(measurement_path),
        "Machine A",
        n_samples,
        FS,
        output_dir=str(output_dir),
        labeler_id="user-two",
        data_dir=str(measurement_path.parents[2]),
        **kwargs,
    )


def _corrupt_with_backup(measurement_path: Path, output_dir: Path) -> LabelLoadResult:
    """Export twice (creating a .bak), corrupt the main file, return the load result."""

    _export_labels(measurement_path, output_dir, label_comment="first")
    exported_path = Path(_export_labels(measurement_path, output_dir, label_comment="second"))
    exported_path.write_text("garbage", encoding="utf-8")
    result = _load(measurement_path, output_dir)
    assert result.status is LabelLoadStatus.CORRUPT
    return result


def test_quarantine_moves_file_and_frees_the_load(tmp_path: Path) -> None:
    measurement_path, output_dir = _make_measurement(tmp_path)
    exported_path = Path(_export_labels(measurement_path, output_dir))
    exported_path.write_text("garbage", encoding="utf-8")

    quarantine_path = quarantine_label_file(str(exported_path))

    assert not exported_path.exists()
    assert Path(quarantine_path).read_text(encoding="utf-8") == "garbage"
    assert not quarantine_path.endswith(".json")
    result = _load(measurement_path, output_dir)
    assert result.status is LabelLoadStatus.MISSING


def test_quarantine_of_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        quarantine_label_file(str(tmp_path / "does_not_exist.json"))


def test_restore_backup_recovers_previous_version(tmp_path: Path) -> None:
    measurement_path, output_dir = _make_measurement(tmp_path)
    result = _corrupt_with_backup(measurement_path, output_dir)

    inspection = inspect_label_backup(result, str(measurement_path))
    assert inspection.usable

    restored_path = restore_label_backup(result)

    comment = load_label_comment_from_annotation_json(restored_path, labeler_id="user-two")
    assert comment == "first"
    # The corrupt content is preserved under a quarantine name.
    quarantined = list(Path(restored_path).parent.glob("*.quarantined-*"))
    assert len(quarantined) == 1
    assert quarantined[0].read_text(encoding="utf-8") == "garbage"
    # The measurement now loads normally again.
    reloaded = _load(measurement_path, output_dir)
    assert reloaded.status is LabelLoadStatus.LOADED


def test_inspect_rejects_missing_backup(tmp_path: Path) -> None:
    measurement_path, output_dir = _make_measurement(tmp_path)
    exported_path = Path(_export_labels(measurement_path, output_dir))
    exported_path.write_text("garbage", encoding="utf-8")
    result = _load(measurement_path, output_dir)
    assert result.status is LabelLoadStatus.CORRUPT
    assert result.backup_path is None

    inspection = inspect_label_backup(result, str(measurement_path))

    assert not inspection.usable
    with pytest.raises(FileNotFoundError):
        restore_label_backup(result)


def test_inspect_rejects_backup_of_changed_measurement(tmp_path: Path) -> None:
    measurement_path, output_dir = _make_measurement(tmp_path)
    result = _corrupt_with_backup(measurement_path, output_dir)
    measurement_path.write_bytes(b"changed measurement bytes")

    inspection = inspect_label_backup(result, str(measurement_path))

    assert not inspection.usable
    assert "different version" in (inspection.reason or "")


def test_inspect_rejects_backup_with_wrong_sample_count(tmp_path: Path) -> None:
    measurement_path, output_dir = _make_measurement(tmp_path)
    result = _corrupt_with_backup(measurement_path, output_dir)
    backup = Path(result.backup_path)
    payload = json.loads(backup.read_text(encoding="utf-8"))
    payload["measurement"]["sample_count"] = 999
    backup.write_text(json.dumps(payload), encoding="utf-8")

    inspection = inspect_label_backup(result, str(measurement_path))

    assert not inspection.usable
    assert "999" in (inspection.reason or "")


def test_load_anyway_clamps_length_mismatched_labels(tmp_path: Path) -> None:
    measurement_path, output_dir = _make_measurement(tmp_path)
    _export_labels(measurement_path, output_dir)

    blocked = _load(measurement_path, output_dir, n_samples=N_SAMPLES + 2)
    assert blocked.status is LabelLoadStatus.LENGTH_MISMATCH

    result = _load(
        measurement_path,
        output_dir,
        n_samples=N_SAMPLES + 2,
        allow_length_mismatch=True,
    )

    assert result.status is LabelLoadStatus.LOADED
    assert result.tracks is not None
    assert len(result.tracks.engagement) == N_SAMPLES + 2
    assert result.tracks.engagement.tolist()[:N_SAMPLES] == [
        ENGAGEMENT_OUTSIDE_MATERIAL,
        ENGAGEMENT_STEADY,
        ENGAGEMENT_STEADY,
        ENGAGEMENT_STEADY,
    ]


def test_available_actions_depend_on_status_and_backup(tmp_path: Path) -> None:
    label_file = tmp_path / "label_x.json"
    label_file.write_text("garbage", encoding="utf-8")

    def result_for(status: LabelLoadStatus) -> LabelLoadResult:
        return LabelLoadResult(
            status=status,
            tracks=None,
            path=str(label_file),
            target_path=str(label_file),
            expected_n_samples=N_SAMPLES,
        )

    no_backup = BackupInspection(None, False, "No backup file exists.")
    usable_backup = BackupInspection(str(tmp_path / "label_x.json.bak"), True)

    assert available_recovery_actions(result_for(LabelLoadStatus.CORRUPT), no_backup) == [
        LabelRecoveryAction.QUARANTINE,
        LabelRecoveryAction.CANCEL,
    ]
    assert available_recovery_actions(result_for(LabelLoadStatus.CORRUPT), usable_backup) == [
        LabelRecoveryAction.RESTORE_BACKUP,
        LabelRecoveryAction.QUARANTINE,
        LabelRecoveryAction.CANCEL,
    ]
    assert available_recovery_actions(
        result_for(LabelLoadStatus.LENGTH_MISMATCH), no_backup
    ) == [
        LabelRecoveryAction.LOAD_ANYWAY,
        LabelRecoveryAction.QUARANTINE,
        LabelRecoveryAction.CANCEL,
    ]
    assert available_recovery_actions(
        result_for(LabelLoadStatus.SOURCE_MISMATCH), no_backup
    ) == [
        LabelRecoveryAction.QUARANTINE,
        LabelRecoveryAction.CANCEL,
    ]
