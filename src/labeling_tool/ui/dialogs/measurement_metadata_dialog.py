# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""One-load-only input dialog for unresolved measurement metadata."""

from __future__ import annotations

import math
import os

from PySide6 import QtCore, QtGui, QtWidgets

from labeling_tool.core.data_utils import (
    parse_metadata_from_filename,
    set_config_entry_value,
)
from labeling_tool.ui.document_loader import (
    MeasurementMetadataConfirmationRequired,
    REQUIRED_METADATA_FIELDS,
)
from labeling_tool.services.machine_identity import project_reference_from_metadata


_CONFIG_BY_FIELD = {
    "rpm": "rpm_override.json",
    "sample_rate": "sample_rate.json",
    "num_teeth": "number_of_cutters.json",
    "sensor_factor": "sensor_factor.json",
}


class MeasurementMetadataDialog(QtWidgets.QDialog):
    """Collect unresolved metadata and optionally persist it to JSON config."""

    def __init__(self, error: MeasurementMetadataConfirmationRequired, parent=None) -> None:
        super().__init__(parent)
        self._fields = tuple(getattr(error, "fields", None) or error.missing_fields)
        self._missing_fields = tuple(error.missing_fields)
        self._optional_fields = set(getattr(error, "optional_fields", ()) or ())
        self._suggested_values = dict(getattr(error, "suggested_values", {}) or {})
        self._field_sources = dict(getattr(error, "field_sources", {}) or {})
        self._editors: dict[str, QtWidgets.QLineEdit] = {}
        self._source_combos: dict[str, QtWidgets.QComboBox] = {}
        self._values: dict[str, float | int | None] = {}
        self._json_save_results: list[dict] = []
        self._file_path = str(error.file_path)

        self.setWindowTitle("Review Measurement Metadata")
        self.setWindowModality(QtCore.Qt.WindowModal)
        self.setMinimumWidth(540)

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(12)

        if self._missing_fields:
            message_text = (
                "Required metadata could not be determined for\n"
                f"{os.path.basename(error.file_path)}.\n\n"
                "Enter the missing values. Prefilled values come from metadata inference "
                "and can be changed before loading."
            )
        else:
            message_text = (
                "Some metadata was inferred from the file name or title for\n"
                f"{os.path.basename(error.file_path)}.\n\n"
                "Confirm or correct the prefilled values before loading."
            )
        message = QtWidgets.QLabel(
            message_text
            + " Values can be used only for this load or saved as measurement-specific JSON entries."
        )
        message.setWordWrap(True)
        layout.addWidget(message)

        form = QtWidgets.QFormLayout()
        form.setFieldGrowthPolicy(QtWidgets.QFormLayout.AllNonFixedFieldsGrow)
        for field in self._fields:
            editor = QtWidgets.QLineEdit(self)
            if field == "num_teeth":
                editor.setValidator(QtGui.QIntValidator(1, 10000, editor))
            else:
                validator = QtGui.QDoubleValidator(0.000001, 1_000_000_000.0, 8, editor)
                validator.setNotation(QtGui.QDoubleValidator.StandardNotation)
                editor.setValidator(validator)
            placeholder = "Optional" if field in self._optional_fields else "Required"
            editor.setPlaceholderText(placeholder)
            if field in self._suggested_values and self._suggested_values[field] is not None:
                editor.setText(self._format_prefill_value(field, self._suggested_values[field]))
            editor.textChanged.connect(self._update_accept_state)
            self._editors[field] = editor
            label = REQUIRED_METADATA_FIELDS.get(field, field)
            source = self._field_sources.get(field)
            if source:
                label = f"{label} ({self._display_source_name(source)})"
            if field in self._optional_fields:
                label = f"{label} - optional"
            row_widget = QtWidgets.QWidget(self)
            row_layout = QtWidgets.QHBoxLayout(row_widget)
            row_layout.setContentsMargins(0, 0, 0, 0)
            row_layout.setSpacing(8)
            row_layout.addWidget(editor, stretch=1)
            source_combo = QtWidgets.QComboBox(row_widget)
            source_combo.addItem("Temporary", "temporary")
            source_combo.addItem("JSON", "json")
            source_combo.setToolTip(
                "Temporary uses the value for this load only. JSON saves it as a measurement-specific entry in the config JSON files."
            )
            if self._source_is_json(source):
                source_combo.setCurrentIndex(source_combo.findData("json"))
            self._source_combos[field] = source_combo
            row_layout.addWidget(source_combo)
            form.addRow(label, row_widget)
        layout.addLayout(form)

        self._validation_label = QtWidgets.QLabel(
            "Required values must be greater than zero. Optional values may be left blank."
        )
        self._validation_label.setStyleSheet("color: #9a6700;")
        layout.addWidget(self._validation_label)

        buttons = QtWidgets.QDialogButtonBox(self)
        self._use_button = buttons.addButton(
            "Apply",
            QtWidgets.QDialogButtonBox.AcceptRole,
        )
        cancel_button = buttons.addButton(
            "Cancel Loading",
            QtWidgets.QDialogButtonBox.RejectRole,
        )
        self._use_button.clicked.connect(self._accept_values)
        cancel_button.clicked.connect(self.reject)
        layout.addWidget(buttons)

        self._update_accept_state()
        if self._editors:
            next(iter(self._editors.values())).setFocus()

    @property
    def values(self) -> dict[str, float | int | None]:
        return dict(self._values)

    @property
    def json_save_results(self) -> list[dict]:
        return list(self._json_save_results)

    @staticmethod
    def _display_source_name(source: object) -> str:
        text = str(source or "").strip()
        return "JSON" if text.lower() == "database" else text

    @staticmethod
    def _source_is_json(source: object) -> bool:
        return str(source or "").strip().lower() in {"json", "database"}

    def _format_prefill_value(self, field: str, value: object) -> str:
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            return str(value)
        if not math.isfinite(numeric):
            return ""
        if field == "num_teeth" and numeric.is_integer():
            return str(int(numeric))
        return f"{numeric:g}"

    def _parsed_values(self) -> dict[str, float | int | None] | None:
        values: dict[str, float | int | None] = {}
        for field, editor in self._editors.items():
            text = editor.text().strip().replace(",", ".")
            if not text and field in self._optional_fields:
                values[field] = None
                continue
            try:
                value = float(text)
            except ValueError:
                return None
            if not math.isfinite(value) or value <= 0:
                return None
            if field == "num_teeth":
                if not value.is_integer():
                    return None
                values[field] = int(value)
            else:
                values[field] = float(value)
        return values

    def _update_accept_state(self, *_args) -> None:
        valid = self._parsed_values() is not None
        self._use_button.setEnabled(valid)
        self._validation_label.setVisible(not valid)

    def _accept_values(self) -> None:
        values = self._parsed_values()
        if values is None:
            return
        temporary_values: dict[str, float | int | None] = {}
        json_results: list[dict] = []
        try:
            metadata = parse_metadata_from_filename(self._file_path)
        except Exception:
            metadata = {}
        machine = str(metadata.get("machine") or "Unknown")
        for field, value in values.items():
            mode = self._source_combos.get(field).currentData() if field in self._source_combos else "temporary"
            if mode == "json" and value is not None and field in _CONFIG_BY_FIELD:
                stored_value = int(value) if field in {"sample_rate", "num_teeth"} else float(value)
                try:
                    json_results.append(
                        set_config_entry_value(
                            _CONFIG_BY_FIELD[field],
                            machine,
                            os.path.basename(self._file_path),
                            stored_value,
                            **(
                                {"project_key": project_reference_from_metadata(metadata)}
                                if project_reference_from_metadata(metadata)
                                else {}
                            ),
                        )
                    )
                except Exception as exc:  # noqa: BLE001 - surface config write errors in the dialog.
                    QtWidgets.QMessageBox.warning(
                        self,
                        "JSON Save Failed",
                        f"Could not save {REQUIRED_METADATA_FIELDS.get(field, field)} to JSON:\n{exc}",
                    )
                    return
                continue
            temporary_values[field] = value
        self._values = temporary_values
        self._json_save_results = json_results
        self.accept()


def request_temporary_measurement_metadata(
    parent: QtWidgets.QWidget,
    error: MeasurementMetadataConfirmationRequired,
) -> dict[str, float | int | None] | None:
    dialog = MeasurementMetadataDialog(error, parent)
    if dialog.exec() != QtWidgets.QDialog.Accepted:
        return None
    return dialog.values
