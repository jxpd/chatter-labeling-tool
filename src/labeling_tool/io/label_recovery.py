# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Restore, quarantine, and inspection operations for unusable label files.

These helpers implement the recovery side of the label-load status model:
no operation here ever destroys bytes. Files that are replaced or moved
aside are kept under a ``.quarantined-<timestamp>`` name next to the
original, so every recovery decision can be undone manually.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum

from labeling_tool.atomic_io import atomic_write_bytes
from labeling_tool.io.annotation_json import (
    annotation_sample_count,
    annotation_source_matches_file,
    read_annotation_json_data,
)
from labeling_tool.io.label_errors import (
    AnnotationFileError,
    LabelLoadResult,
    LabelLoadStatus,
)


class LabelRecoveryAction(StrEnum):
    """User decisions offered for an unusable saved label file."""

    RESTORE_BACKUP = "restore_backup"
    QUARANTINE = "quarantine"
    LOAD_ANYWAY = "load_anyway"
    CANCEL = "cancel"


@dataclass(frozen=True)
class BackupInspection:
    """Whether the ``.bak`` next to an unusable label file is restorable."""

    backup_path: str | None
    usable: bool
    reason: str | None = None


def _timestamp_suffix() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S")


def build_quarantine_path(path: str) -> str:
    """Return a non-existing quarantine name next to ``path``.

    The name intentionally does not end in ``.json`` so quarantined files are
    invisible to the label-directory scans.
    """

    base = f"{path}.quarantined-{_timestamp_suffix()}"
    candidate = base
    counter = 1
    while os.path.exists(candidate):
        candidate = f"{base}-{counter}"
        counter += 1
    return candidate


def quarantine_label_file(path: str) -> str:
    """Move an unusable label file aside and return its quarantine path."""

    if not os.path.exists(path):
        raise FileNotFoundError(f"Label file to quarantine does not exist: {path}")
    quarantine_path = build_quarantine_path(path)
    os.replace(path, quarantine_path)
    return quarantine_path


def inspect_label_backup(result: LabelLoadResult, measurement_path: str) -> BackupInspection:
    """Check whether the backup of an unusable label file can be restored.

    A backup is only offered for restore when it parses as a current-format
    annotation, belongs to the same measurement bytes, and matches the loaded
    sample count — otherwise restoring would simply produce the next blocking
    load status.
    """

    backup_path = result.backup_path
    if not backup_path or not os.path.exists(backup_path):
        return BackupInspection(None, False, "No backup file exists.")
    try:
        data = read_annotation_json_data(backup_path)
    except AnnotationFileError as exc:
        return BackupInspection(backup_path, False, f"Backup is not usable: {exc.message}")
    if annotation_source_matches_file(backup_path, measurement_path) is False:
        return BackupInspection(
            backup_path,
            False,
            "Backup belongs to a different version of the measurement file.",
        )
    stored_samples = annotation_sample_count(data)
    expected_samples = result.expected_n_samples
    if (
        stored_samples is not None
        and expected_samples is not None
        and int(expected_samples) > 0
        and stored_samples != int(expected_samples)
    ):
        return BackupInspection(
            backup_path,
            False,
            f"Backup stores {stored_samples} samples, but the loaded "
            f"measurement has {int(expected_samples)} samples.",
        )
    return BackupInspection(backup_path, True)


def restore_label_backup(result: LabelLoadResult) -> str:
    """Replace the unusable label file with its backup.

    The unusable file is quarantined first, so its bytes stay recoverable.
    Returns the restored label path.
    """

    backup_path = result.backup_path
    if not backup_path or not os.path.exists(backup_path):
        raise FileNotFoundError(f"No backup file to restore: {backup_path}")
    with open(backup_path, "rb") as handle:
        backup_bytes = handle.read()
    if os.path.exists(result.path):
        quarantine_label_file(result.path)
    atomic_write_bytes(result.path, backup_bytes)
    return result.path


def available_recovery_actions(
    result: LabelLoadResult,
    backup: BackupInspection,
) -> list[LabelRecoveryAction]:
    """Return the recovery actions that are valid for this load result."""

    actions: list[LabelRecoveryAction] = []
    if backup.usable:
        actions.append(LabelRecoveryAction.RESTORE_BACKUP)
    if result.status is LabelLoadStatus.LENGTH_MISMATCH:
        # The file is valid and belongs to this measurement; only the sample
        # count differs. Loading clamps segments to the loaded length.
        actions.append(LabelRecoveryAction.LOAD_ANYWAY)
    if os.path.exists(result.path):
        actions.append(LabelRecoveryAction.QUARANTINE)
    actions.append(LabelRecoveryAction.CANCEL)
    return actions
