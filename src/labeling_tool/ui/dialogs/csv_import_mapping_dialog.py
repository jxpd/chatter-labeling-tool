# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Dialog for configuring CSV measurement column mappings."""

from __future__ import annotations

import os

from PySide6 import QtCore, QtWidgets

from labeling_tool.io.csv_import import (
    NO_COLUMN,
    CsvImportError,
    infer_csv_import_profile,
    inspect_csv_file,
    normalize_csv_import_profile,
)


def _display_delimiter(value: str) -> str:
    if value == "\t":
        return "Tab"
    if value == ";":
        return "Semicolon (;)"
    return "Comma (,)"


class CsvImportMappingDialog(QtWidgets.QDialog):
    """Let the user choose a reusable CSV import mapping for one machine."""

    def __init__(self, file_path: str, machine_name: str, parent=None) -> None:
        super().__init__(parent)
        self._file_path = str(file_path)
        self._machine_name = str(machine_name or "Unknown")
        self._profile: dict | None = None

        try:
            self._preview = inspect_csv_file(file_path)
            inferred = infer_csv_import_profile(file_path, machine_name=machine_name)
        except CsvImportError as exc:
            raise
        except Exception as exc:  # noqa: BLE001
            raise CsvImportError(str(exc)) from exc

        self.setWindowTitle("CSV Import Mapping")
        self.setMinimumWidth(680)
        self.setWindowModality(QtCore.Qt.WindowModal)

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(12)

        intro = QtWidgets.QLabel(
            "Configure how this machine's CSV files should be read."
        )
        intro.setWordWrap(True)
        layout.addWidget(intro)

        info = QtWidgets.QLabel(
            f"Machine: {self._machine_name}\nFile: {os.path.basename(file_path)}"
        )
        info.setWordWrap(True)
        layout.addWidget(info)

        form = QtWidgets.QFormLayout()
        form.setLabelAlignment(QtCore.Qt.AlignRight)
        form.setFormAlignment(QtCore.Qt.AlignLeft | QtCore.Qt.AlignTop)
        layout.addLayout(form)

        self.delimiter_combo = QtWidgets.QComboBox()
        for delimiter in (",", ";", "\t"):
            self.delimiter_combo.addItem(_display_delimiter(delimiter), delimiter)
        self._set_combo_data(self.delimiter_combo, inferred.get("delimiter") or self._preview.delimiter)
        form.addRow("Delimiter", self.delimiter_combo)

        self.decimal_combo = QtWidgets.QComboBox()
        self.decimal_combo.addItem("Point (.)", ".")
        self.decimal_combo.addItem("Comma (,)", ",")
        self._set_combo_data(self.decimal_combo, inferred.get("decimal") or ".")
        form.addRow("Decimal", self.decimal_combo)

        self.time_combo = self._column_combo(allow_none=True)
        self._set_combo_text(self.time_combo, inferred.get("time_column"))
        form.addRow("Time / index", self.time_combo)

        self.time_unit_combo = QtWidgets.QComboBox()
        for label, value in (
            ("Seconds", "s"),
            ("Milliseconds", "ms"),
            ("Microseconds", "us"),
            ("Nanoseconds", "ns"),
            ("Sample index", "index"),
        ):
            self.time_unit_combo.addItem(label, value)
        self._set_combo_data(self.time_unit_combo, inferred.get("time_unit") or "s")
        form.addRow("Time unit", self.time_unit_combo)

        self.sample_rate_edit = QtWidgets.QLineEdit()
        sample_rate = inferred.get("sample_rate_hz")
        self.sample_rate_edit.setPlaceholderText("Optional; inferred from time column when empty")
        self.sample_rate_edit.setText("" if sample_rate in (None, "") else str(sample_rate))
        form.addRow("Sample rate Hz", self.sample_rate_edit)

        self.x_combo = self._column_combo(allow_none=False)
        self._set_combo_text(self.x_combo, inferred.get("x_column"))
        form.addRow("X signal", self.x_combo)

        self.y_combo = self._column_combo(allow_none=True)
        self._set_combo_text(self.y_combo, inferred.get("y_column"))
        form.addRow("Y signal", self.y_combo)

        self.z_combo = self._column_combo(allow_none=True)
        self._set_combo_text(self.z_combo, inferred.get("z_column"))
        form.addRow("Z signal", self.z_combo)

        self.encoder_combo = self._column_combo(allow_none=True)
        self._set_combo_text(self.encoder_combo, inferred.get("encoder_column"))
        form.addRow("Encoder angle", self.encoder_combo)

        preview_label = QtWidgets.QLabel("Preview")
        layout.addWidget(preview_label)
        self.preview_table = QtWidgets.QTableWidget()
        self.preview_table.setColumnCount(len(self._preview.columns))
        self.preview_table.setHorizontalHeaderLabels(list(self._preview.columns))
        self.preview_table.setRowCount(len(self._preview.rows))
        for row_idx, row in enumerate(self._preview.rows):
            for col_idx, value in enumerate(row[: len(self._preview.columns)]):
                self.preview_table.setItem(row_idx, col_idx, QtWidgets.QTableWidgetItem(str(value)))
        self.preview_table.horizontalHeader().setStretchLastSection(True)
        self.preview_table.setMinimumHeight(150)
        layout.addWidget(self.preview_table)

        button_box = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.Save | QtWidgets.QDialogButtonBox.Cancel
        )
        button_box.accepted.connect(self._accept_mapping)
        button_box.rejected.connect(self.reject)
        layout.addWidget(button_box)

    def _column_combo(self, *, allow_none: bool) -> QtWidgets.QComboBox:
        combo = QtWidgets.QComboBox()
        if allow_none:
            combo.addItem("(none)", NO_COLUMN)
        for column in self._preview.columns:
            combo.addItem(str(column), str(column))
        return combo

    @staticmethod
    def _set_combo_data(combo: QtWidgets.QComboBox, value: object) -> None:
        idx = combo.findData(value)
        if idx >= 0:
            combo.setCurrentIndex(idx)

    @staticmethod
    def _set_combo_text(combo: QtWidgets.QComboBox, value: object) -> None:
        if value in (None, ""):
            value = NO_COLUMN
        idx = combo.findData(str(value))
        if idx >= 0:
            combo.setCurrentIndex(idx)

    def _column_value(self, combo: QtWidgets.QComboBox) -> str:
        return str(combo.currentData() or "")

    def _accept_mapping(self) -> None:
        x_column = self._column_value(self.x_combo)
        if not x_column:
            QtWidgets.QMessageBox.warning(
                self,
                "Missing X Signal",
                "Choose at least one X signal column before saving the mapping.",
            )
            return
        sample_rate_text = self.sample_rate_edit.text().strip()
        sample_rate_hz = None
        if sample_rate_text:
            try:
                sample_rate_hz = float(sample_rate_text.replace(",", "."))
            except ValueError:
                QtWidgets.QMessageBox.warning(
                    self,
                    "Invalid Sample Rate",
                    "Sample rate must be a positive number in Hz.",
                )
                return
            if sample_rate_hz <= 0:
                QtWidgets.QMessageBox.warning(
                    self,
                    "Invalid Sample Rate",
                    "Sample rate must be greater than zero.",
                )
                return
        self._profile = normalize_csv_import_profile(
            {
                "delimiter": self.delimiter_combo.currentData(),
                "decimal": self.decimal_combo.currentData(),
                "has_header": self._preview.has_header,
                "header_row": 0,
                "time_column": self._column_value(self.time_combo),
                "time_unit": self.time_unit_combo.currentData(),
                "sample_rate_hz": sample_rate_hz,
                "x_column": x_column,
                "y_column": self._column_value(self.y_combo),
                "z_column": self._column_value(self.z_combo),
                "encoder_column": self._column_value(self.encoder_combo),
            }
        )
        self.accept()

    def profile(self) -> dict | None:
        return dict(self._profile) if self._profile is not None else None


def run_csv_import_mapping_dialog(parent, file_path: str, machine_name: str) -> dict | None:
    dialog = CsvImportMappingDialog(file_path, machine_name, parent=parent)
    if dialog.exec() != QtWidgets.QDialog.Accepted:
        return None
    return dialog.profile()
