# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Developer page showing the raw saved annotation JSON for the current file."""

from __future__ import annotations

import os
from pathlib import Path

from PySide6 import QtCore, QtGui, QtWidgets

from labeling_tool.io.annotation_json import is_annotation_json_file
from labeling_tool.io.label_io import resolve_label_json_path
from labeling_tool.runtime_config import get_default_labeler_id
from labeling_tool.ui.constants import (
    PAGE_TITLE_STYLE_LARGE,
    SECONDARY_TEXT_COLOR,
)


class LabelJsonPage(QtWidgets.QWidget):
    """Read-only raw view of the current measurement's saved label file."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._document = None
        self._data_dir: str | None = None
        self._export_dir: str | None = None
        self._resolved_path: str | None = None

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)

        header = QtWidgets.QHBoxLayout()
        title = QtWidgets.QLabel("Label JSON")
        title.setStyleSheet(PAGE_TITLE_STYLE_LARGE)
        header.addWidget(title)
        header.addStretch(1)

        self.refresh_button = QtWidgets.QPushButton("Refresh")
        self.refresh_button.clicked.connect(self.refresh)
        header.addWidget(self.refresh_button)

        self.copy_button = QtWidgets.QPushButton("Copy")
        self.copy_button.clicked.connect(self._copy_to_clipboard)
        header.addWidget(self.copy_button)

        self.open_file_button = QtWidgets.QPushButton("Open File")
        self.open_file_button.clicked.connect(self._open_file)
        header.addWidget(self.open_file_button)
        layout.addLayout(header)

        self.status_label = QtWidgets.QLabel()
        self.status_label.setWordWrap(True)
        self.status_label.setStyleSheet(f"color: {SECONDARY_TEXT_COLOR};")
        layout.addWidget(self.status_label)

        self.path_label = QtWidgets.QLabel()
        self.path_label.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        self.path_label.setWordWrap(True)
        layout.addWidget(self.path_label)

        self.text = QtWidgets.QPlainTextEdit()
        self.text.setReadOnly(True)
        self.text.setLineWrapMode(QtWidgets.QPlainTextEdit.NoWrap)
        self.text.setFont(QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.FixedFont))
        self.text.setMinimumWidth(0)
        self.text.setSizePolicy(
            QtWidgets.QSizePolicy.Expanding,
            QtWidgets.QSizePolicy.Expanding,
        )
        layout.addWidget(self.text, stretch=1)
        self.refresh()

    def set_context(
        self,
        *,
        document,
        data_dir: str | None,
        export_dir: str | None,
    ) -> None:
        self._document = document
        self._data_dir = data_dir
        self._export_dir = export_dir
        self.refresh()

    def refresh(self) -> None:
        self._resolved_path = None
        self.text.clear()
        self.path_label.clear()

        document = self._document
        if document is None:
            self._set_status("No measurement is loaded.")
            return

        labeler_id = get_default_labeler_id()
        if not labeler_id:
            self._set_status("No labeler ID is configured.")
            return

        metadata = getattr(document, "metadata", {}) or {}
        machine_name = str(metadata.get("machine") or "").strip()
        file_path = str(getattr(document, "file_path", "") or "").strip()
        if not file_path or not machine_name:
            self._set_status("The current measurement has no resolvable file or machine.")
            return

        try:
            json_path = resolve_label_json_path(
                file_path,
                machine_name,
                output_dir=self._export_dir,
                labeler_id=labeler_id,
                data_dir=self._data_dir,
            )
        except Exception as exc:
            self._set_status(f"Label path could not be resolved: {exc}")
            return

        self.path_label.setText(json_path)
        if not os.path.isfile(json_path):
            self._set_status(
                f"No saved current-format label exists for labeler '{labeler_id}'."
            )
            return
        if not is_annotation_json_file(json_path):
            self._set_status("The resolved file does not use the current label schema.")
            return

        try:
            raw_text = Path(json_path).read_text(encoding="utf-8")
        except OSError as exc:
            self._set_status(f"Label JSON could not be read: {exc}")
            return

        self._resolved_path = json_path
        self.text.setPlainText(raw_text)
        self.text.moveCursor(QtGui.QTextCursor.Start)
        self._set_status(
            f"Raw saved label for {os.path.basename(file_path)} and labeler '{labeler_id}'."
        )

    def _set_status(self, text: str) -> None:
        self.status_label.setText(str(text))
        has_content = bool(self._resolved_path and self.text.toPlainText())
        self.copy_button.setEnabled(has_content)
        self.open_file_button.setEnabled(bool(self._resolved_path))

    def _copy_to_clipboard(self) -> None:
        QtWidgets.QApplication.clipboard().setText(self.text.toPlainText())

    def _open_file(self) -> None:
        if not self._resolved_path:
            return
        QtGui.QDesktopServices.openUrl(
            QtCore.QUrl.fromLocalFile(self._resolved_path)
        )
