# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Modal recovery dialog for unusable saved label files.

Rendered on top of the pure recovery logic in ``io/label_recovery.py``: the
dialog only presents the actions that ``available_recovery_actions`` reports
as valid for the concrete load result.
"""

from __future__ import annotations

import os

from PySide6 import QtWidgets

from labeling_tool.io.label_errors import (
    LabelLoadResult,
    LabelLoadStatus,
)
from labeling_tool.io.label_recovery import (
    BackupInspection,
    LabelRecoveryAction,
    available_recovery_actions,
    inspect_label_backup,
)

_STATUS_HEADLINES = {
    LabelLoadStatus.CORRUPT: "The saved label file is corrupt and cannot be read.",
    LabelLoadStatus.UNSUPPORTED_SCHEMA: (
        "The saved label file was written in a format this version of the "
        "tool does not support."
    ),
    LabelLoadStatus.SOURCE_MISMATCH: (
        "The saved label file belongs to a different version of this "
        "measurement file."
    ),
    LabelLoadStatus.LENGTH_MISMATCH: (
        "The saved label file stores a different sample count than the "
        "loaded measurement."
    ),
}

_ACTION_LABELS = {
    LabelRecoveryAction.RESTORE_BACKUP: "Restore Backup",
    LabelRecoveryAction.LOAD_ANYWAY: "Load Anyway (Adjust Length)",
    LabelRecoveryAction.QUARANTINE: "Quarantine File",
    LabelRecoveryAction.CANCEL: "Cancel",
}


def _dialog_text(result: LabelLoadResult, backup: BackupInspection) -> str:
    lines = [
        _STATUS_HEADLINES.get(result.status, "The saved label file cannot be used."),
        "",
        f"File: {result.path}",
    ]
    if result.error:
        lines += ["", result.error]
    lines += [
        "",
        "The file has not been modified. Choose how to continue:",
    ]
    if backup.usable:
        lines.append(
            f"• Restore Backup: replace it with the last saved version "
            f"({os.path.basename(backup.backup_path or '')}). The current "
            "file is kept under a quarantine name."
        )
    elif backup.backup_path:
        lines.append(f"• A backup exists but cannot be restored: {backup.reason}")
    if result.status is LabelLoadStatus.LENGTH_MISMATCH:
        lines.append(
            "• Load Anyway: load the labels and clamp them to the "
            "loaded measurement length. The next save rewrites the file "
            "(the previous version is kept as backup)."
        )
    lines.append(
        "• Quarantine File: move the file aside so the measurement "
        "opens without saved labels. Nothing is deleted."
    )
    lines.append("• Cancel: do not open this measurement.")
    return "\n".join(lines)


def run_label_recovery_dialog(
    parent: QtWidgets.QWidget | None,
    result: LabelLoadResult,
    measurement_path: str,
) -> LabelRecoveryAction:
    """Ask the user how to handle an unusable saved label file."""

    backup = inspect_label_backup(result, measurement_path)
    actions = available_recovery_actions(result, backup)

    box = QtWidgets.QMessageBox(parent)
    box.setIcon(QtWidgets.QMessageBox.Warning)
    box.setWindowTitle("Saved Labels Cannot Be Used")
    box.setText(_dialog_text(result, backup))

    buttons: dict[QtWidgets.QAbstractButton, LabelRecoveryAction] = {}
    for action in actions:
        if action is LabelRecoveryAction.CANCEL:
            button = box.addButton(QtWidgets.QMessageBox.Cancel)
        else:
            button = box.addButton(
                _ACTION_LABELS[action], QtWidgets.QMessageBox.ActionRole
            )
        buttons[button] = action
    box.setDefaultButton(
        next(button for button, action in buttons.items() if action is LabelRecoveryAction.CANCEL)
    )

    box.exec()
    clicked = box.clickedButton()
    return buttons.get(clicked, LabelRecoveryAction.CANCEL)
