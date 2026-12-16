# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Info-page label comment behavior."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

PROJECT_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from PySide6 import QtCore, QtWidgets

from labeling_tool import __version__
from labeling_tool.services.encoder_factor_estimator import (
    SpectralEncoderFactorEstimate,
)
from labeling_tool.ui.pages import info_page as info_page_module
from labeling_tool.ui.pages.info_page import InfoPage


class DummyDocument:
    def __init__(self) -> None:
        self.file_name = "25.mat"
        self.fs = 1000.0
        self.rpm = 6000.0
        self.num_teeth = 4
        self.signal_x = np.zeros(100, dtype=float)
        self.metadata = {"machine": "Machine A", "ap": 1.0}
        self.batch_plan = {"batch_ranges": [(0, 80)], "sensor_factor": 1.0, "source": "test"}
        self.tooth_frequency_profile = {}
        self.label_comment = "Initial note"
        self.file_tags = ["relevant"]
        self.dirty = False

    @property
    def batch_ranges(self):
        return list(self.batch_plan["batch_ranges"])

    @property
    def total_duration_s(self):
        return len(self.signal_x) / self.fs


def _app() -> QtWidgets.QApplication:
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _table_value(
    table: QtWidgets.QTableWidget,
    parameter: str,
) -> str:
    for row in range(table.rowCount()):
        item = table.item(row, 0)
        if item is not None and item.text() == parameter:
            value = table.item(row, 1)
            return value.text() if value is not None else ""
    raise AssertionError(f"Missing Info row: {parameter}")


def _table_row(
    table: QtWidgets.QTableWidget,
    parameter: str,
) -> int | None:
    for row in range(table.rowCount()):
        item = table.item(row, 0)
        if item is not None and item.text() == parameter:
            return row
    return None


def test_info_page_separates_metadata_label_and_status() -> None:
    _app()
    page = InfoPage()
    document = DummyDocument()
    document.fs = 51_200.0
    document.current_label_origin = {
        "display_name": "ML",
        "algorithm": "rf_only",
        "model_path": "/models/example-rf.pkl",
        "postprocessing": {
            "source": "model_sidecar_override",
            "seq_decode_enabled": True,
            "seq_decode_mode": "viterbi",
            "seq_proba_smooth_windows": 3,
            "seq_min_run_windows": 2,
            "seq_use_strict_rules": True,
            "seq_boundary_snap": False,
            "paint_alignment": "center",
        },
    }

    page.set_document(document)

    assert [
        page.info_tabs.tabText(index)
        for index in range(page.info_tabs.count())
    ] == ["Metadata", "Label", "Status"]
    assert _table_value(page.metadata_table, "File") == "25.mat"
    assert _table_value(page.label_table, "Displayed Label Source") == "ML"
    assert "seq_decode_mode=viterbi" in _table_value(
        page.label_table,
        "Post-processing",
    )
    assert _table_value(page.status_table, "Unsaved Changes") == "No"
    assert _table_value(page.status_table, "Batch Eligibility") == "Short"
    assert _table_row(page.status_table, "High-FS Mode") is None
    page.close()


def test_info_page_applies_label_comment_and_marks_document_dirty() -> None:
    _app()
    page = InfoPage()
    document = DummyDocument()
    dirty_events = []
    page.documentDirtyChanged.connect(dirty_events.append)
    page.set_document(document)

    assert not hasattr(page, "apply_comment_button")
    assert page.app_version_label.text() == f"Version {__version__}"
    assert page.comment_edit.toPlainText() == "Initial note"
    page.comment_edit.setPlainText("Reviewed final partial batch.")
    assert page.apply_button.isEnabled()
    assert page.change_hint_label.text() == "Pending: Label Comment"

    page._apply_changes()

    assert document.label_comment == "Reviewed final partial batch."
    assert document.dirty is True
    assert dirty_events == [True]


def test_info_page_applies_manual_file_tags_and_excludes_opposites() -> None:
    _app()
    page = InfoPage()
    document = DummyDocument()
    dirty_events = []
    page.documentDirtyChanged.connect(dirty_events.append)
    page.set_document(document)

    assert not hasattr(page, "apply_tags_button")
    assert page._tag_checkboxes["relevant"].isChecked()
    page._tag_checkboxes["irrelevant"].setChecked(True)
    page._tag_checkboxes["usable"].setChecked(True)

    assert not page._tag_checkboxes["relevant"].isChecked()
    assert page.apply_button.isEnabled()
    assert page.change_hint_label.text() == "Pending: File Tags"

    page._apply_changes()

    assert document.file_tags == ["irrelevant", "usable"]
    assert document.dirty is True
    assert dirty_events == [True]


def test_info_page_can_mark_document_as_reference_file() -> None:
    _app()
    page = InfoPage()
    document = DummyDocument()
    page.set_document(document)

    assert "reference" in page._tag_checkboxes
    page._tag_checkboxes["reference"].setChecked(True)
    page._apply_changes()

    assert document.file_tags == ["relevant", "reference"]
    assert document.dirty is True


def test_info_page_applies_metadata_as_temporary_value() -> None:
    _app()
    page = InfoPage()
    document = DummyDocument()
    reload_events = []
    page.documentReloadRequested.connect(lambda: reload_events.append(True))
    page.set_document(document)

    rpm_binding = page._editor_bindings["rpm"]
    assert rpm_binding["source_combo"].currentData() == "temporary"
    rpm_binding["editor"].setValue(6100.0)

    assert page.apply_button.isEnabled()
    assert page.change_hint_label.text() == "Pending: Spindle Speed (n)"

    page._apply_changes()

    assert document.rpm == 6100.0
    assert document.metadata["rpm"] == 6100.0
    assert document.metadata["rpm_source"] == "Temporary input"
    assert reload_events == []
    assert page.apply_button.isEnabled() is False


def test_info_page_writes_metadata_change_to_json(monkeypatch) -> None:
    _app()
    saved: list[tuple[str, str, str, object]] = []
    monkeypatch.setattr(
        info_page_module,
        "get_config_entry_match",
        lambda config, machine, filename: {
            "config_filename": config,
            "machine_key": machine,
            "entry_key": filename,
            "value": None,
            "found": False,
        },
    )
    monkeypatch.setattr(
        info_page_module,
        "set_config_entry_value",
        lambda config, machine, filename, value: saved.append((config, machine, filename, value)) or {
            "config_filename": config,
            "entry_key": filename,
        },
    )
    monkeypatch.setattr(
        info_page_module.QtWidgets.QMessageBox,
        "question",
        lambda *_args, **_kwargs: QtWidgets.QMessageBox.Yes,
    )
    page = InfoPage()
    document = DummyDocument()
    events = []
    page.jsonMetadataFieldsChanged.connect(
        lambda fields: events.append(("json", tuple(fields)))
    )
    page.documentReloadRequested.connect(lambda: events.append(("reload",)))
    page.set_document(document)

    rpm_binding = page._editor_bindings["rpm"]
    rpm_binding["editor"].setValue(6200.0)
    rpm_binding["source_combo"].setCurrentIndex(rpm_binding["source_combo"].findData("json"))

    page._apply_changes()

    assert saved == [("rpm_override.json", "Machine A", "25.mat", 6200.0)]
    assert events == [("json", ("rpm",)), ("reload",)]


def test_info_page_can_persist_unchanged_temporary_metadata_to_json(monkeypatch) -> None:
    _app()
    saved: list[tuple[str, str, str, object]] = []
    monkeypatch.setattr(
        info_page_module,
        "get_config_entry_match",
        lambda config, machine, filename: {
            "config_filename": config,
            "machine_key": machine,
            "entry_key": filename,
            "value": None,
            "found": False,
        },
    )
    monkeypatch.setattr(
        info_page_module,
        "set_config_entry_value",
        lambda config, machine, filename, value: saved.append((config, machine, filename, value)) or {
            "config_filename": config,
            "entry_key": filename,
        },
    )
    monkeypatch.setattr(
        info_page_module.QtWidgets.QMessageBox,
        "question",
        lambda *_args, **_kwargs: QtWidgets.QMessageBox.Yes,
    )
    page = InfoPage()
    document = DummyDocument()
    document.metadata["rpm_source"] = "Temporary input"
    page.set_document(document)

    rpm_binding = page._editor_bindings["rpm"]
    assert rpm_binding["editor"].value() == 6000.0
    rpm_binding["source_combo"].setCurrentIndex(rpm_binding["source_combo"].findData("json"))

    assert page.apply_button.isEnabled()
    assert page.change_hint_label.text() == "Pending: Spindle Speed (n)"

    page._apply_changes()

    assert saved == [("rpm_override.json", "Machine A", "25.mat", 6000.0)]


def test_info_page_does_not_mark_display_rounded_sensor_factor_pending() -> None:
    _app()
    page = InfoPage()
    document = DummyDocument()
    document.batch_plan["sensor_factor"] = 0.087890625
    document.metadata["sensor_factor"] = 0.087890625
    document.metadata["sensor_factor_source"] = "JSON"

    page.set_document(document)

    sensor_factor_binding = page._editor_bindings["sensor_factor"]
    assert sensor_factor_binding["editor"].value() == 0.087890625
    assert sensor_factor_binding["editor"].text() == "0.087890625"
    assert page.pending_change_labels() == []
    assert page.has_pending_changes() is False
    assert page.apply_button.isEnabled() is False


def test_info_page_float_editors_use_dot_locale_and_accept_precise_values() -> None:
    _app()
    previous_locale = QtCore.QLocale()
    try:
        QtCore.QLocale.setDefault(
            QtCore.QLocale(QtCore.QLocale.German, QtCore.QLocale.Germany)
        )
        page = InfoPage()
        document = DummyDocument()
        document.batch_plan["sensor_factor"] = 0.087890625
        document.metadata["sensor_factor"] = 0.087890625
        document.metadata["sensor_factor_source"] = "JSON"
        page.set_document(document)

        sensor_factor_editor = page._editor_bindings["sensor_factor"]["editor"]
        assert sensor_factor_editor.locale().name() == "C"
        assert sensor_factor_editor.text() == "0.087890625"
        assert "," not in sensor_factor_editor.text()

        sensor_factor_editor.lineEdit().setText("0.123456789012345")
        sensor_factor_editor.interpretText()

        assert sensor_factor_editor.value() == 0.123456789012345
        assert sensor_factor_editor.text() == "0.123456789012345"
        assert page.pending_change_labels() == ["Encoder Scale Factor"]
    finally:
        QtCore.QLocale.setDefault(previous_locale)


def test_info_page_summarizes_constant_encoder_rpm_without_global_mean(monkeypatch) -> None:
    _app()
    monkeypatch.setattr(info_page_module, "is_developer_mode", lambda: False)
    page = InfoPage()
    document = DummyDocument()
    document.signal_x = np.zeros(2_000, dtype=float)
    document.batch_plan["source"] = "encoder"
    document.metadata["batch_source"] = "encoder"
    document.tooth_frequency_profile = {
        "rev_starts": np.arange(0, 2_000, 100, dtype=int),
        "rev_ends": np.arange(100, 2_100, 100, dtype=int),
        "rotation_hz": np.linspace(49.8, 50.2, 20),
    }

    page.set_document(document)

    assert _table_value(page.metadata_table, "Encoder RPM") == "Approximately 3000.0 rpm"
    assert _table_row(page.metadata_table, "Computed RPM (mean)") is None
    details_row = _table_row(page.metadata_table, "Encoder RPM Statistics")
    comparison_row = _table_row(page.metadata_table, "Nominal RPM Comparison")
    assert details_row is not None and page.metadata_table.isRowHidden(details_row)
    assert comparison_row is not None and page.metadata_table.isRowHidden(comparison_row)
    page.close()


def test_info_page_marks_variable_encoder_rpm_and_skips_nominal_comparison(monkeypatch) -> None:
    _app()
    monkeypatch.setattr(info_page_module, "is_developer_mode", lambda: True)
    page = InfoPage()
    document = DummyDocument()
    document.signal_x = np.zeros(2_000, dtype=float)
    document.batch_plan["source"] = "encoder"
    document.metadata["batch_source"] = "encoder"
    document.tooth_frequency_profile = {
        "rev_starts": np.arange(0, 2_000, 100, dtype=int),
        "rev_ends": np.arange(100, 2_100, 100, dtype=int),
        "rotation_hz": np.linspace(10.0, 50.0, 20),
    }

    page.set_document(document)

    assert _table_value(page.metadata_table, "Encoder RPM").startswith(
        "Variable (typical range:"
    )
    comparison_row = _table_row(page.metadata_table, "Nominal RPM Comparison")
    assert comparison_row is not None and not page.metadata_table.isRowHidden(comparison_row)
    assert _table_value(page.metadata_table, "Nominal RPM Comparison").startswith(
        "Not evaluated for variable speed"
    )
    page.close()


def test_info_page_does_not_repeat_nominal_rpm_as_computed_value(monkeypatch) -> None:
    _app()
    monkeypatch.setattr(info_page_module, "is_developer_mode", lambda: False)
    page = InfoPage()
    document = DummyDocument()
    document.signal_x = np.zeros(2_000, dtype=float)
    document.batch_plan["source"] = "reconstructed_rpm"
    document.metadata["batch_source"] = "reconstructed_rpm"
    document.tooth_frequency_profile = {
        "rev_starts": np.arange(0, 2_000, 100, dtype=int),
        "rev_ends": np.arange(100, 2_100, 100, dtype=int),
        "rotation_hz": np.full(20, 100.0),
    }

    page.set_document(document)

    assert _table_row(page.metadata_table, "Encoder RPM") is None
    assert _table_row(page.metadata_table, "Computed RPM (mean)") is None
    page.close()


def test_info_page_displays_and_uses_vibration_backed_factor_proposal(monkeypatch) -> None:
    _app()
    monkeypatch.setattr(info_page_module, "is_developer_mode", lambda: True)
    page = InfoPage()
    # Keep this UI test deterministic; the numerical worker is covered by the
    # dedicated estimator tests.
    page._start_spectral_encoder_factor_estimation = lambda: None
    document = DummyDocument()
    document.signal_x = np.zeros(4096, dtype=float)
    document.batch_plan["source"] = "encoder"
    document.metadata["batch_source"] = "encoder"
    document.tooth_frequency_profile = {
        "rev_starts": np.array([0, 200, 400, 600], dtype=int),
        "rev_ends": np.array([200, 400, 600, 800], dtype=int),
        "center_samples": np.array([100, 300, 500, 700], dtype=float),
        "center_times_s": np.array([0.1, 0.3, 0.5, 0.7], dtype=float),
        "rotation_hz": np.full(4, 1302.521 / 60.0, dtype=float),
    }
    page.set_document(document)

    result = SpectralEncoderFactorEstimate(
        available=True,
        reason=None,
        current_factor=1.0,
        proposed_factor=0.998059,
        scale_ratio=0.998059,
        encoder_rpm_mean=1302.521,
        vibration_rpm_mean=1299.993,
        confidence="high",
        confidence_score=0.94,
        ci95_half_width=0.00002,
        residual_rms_hz=0.014,
        harmonic_count=16,
        axis_count=3,
        matched_peak_count=120,
        time_frame_count=32,
        frequency_resolution_hz=0.15625,
    )
    page._on_spectral_encoder_factor_finished(page._spectral_estimate_generation, result)

    proposal_row = page._spectral_proposal_row
    fit_row = page._spectral_fit_row
    assert proposal_row is not None
    assert fit_row is not None
    assert page.table.item(proposal_row, 1).text() == ""
    assert page.table.cellWidget(proposal_row, 1) is not None
    assert page.table.cellWidget(proposal_row, 2) is None
    assert page._spectral_proposal_value_label is not None
    assert "0.998059000" in page._spectral_proposal_value_label.text()
    assert "high confidence" in page._spectral_proposal_value_label.text()
    assert isinstance(page._spectral_use_button, QtWidgets.QPushButton)
    assert page._spectral_use_button.icon().isNull()
    assert page._spectral_use_button.autoDefault() is False
    if sys.platform == "darwin":
        assert page._spectral_use_button.testAttribute(
            QtCore.Qt.WidgetAttribute.WA_MacSmallSize
        )
    assert "16 harmonics, 3 axes" in page.table.item(fit_row, 1).text()
    assert "Nominal RPM wrong" not in " ".join(
        page.table.item(row, 1).text()
        for row in range(page.table.rowCount())
        if page.table.item(row, 1) is not None
    )

    page._use_spectral_encoder_factor_proposal()

    assert page._editor_bindings["sensor_factor"]["editor"].value() == 0.998059
    assert page.pending_change_labels() == ["Encoder Scale Factor"]


def test_info_page_hides_spectral_factor_diagnostics_outside_developer_mode(
    monkeypatch,
) -> None:
    _app()
    mode = {"enabled": False}
    monkeypatch.setattr(
        info_page_module,
        "is_developer_mode",
        lambda: mode["enabled"],
    )
    page = InfoPage()
    document = DummyDocument()
    document.signal_x = np.zeros(4096, dtype=float)
    document.batch_plan["source"] = "encoder"
    document.metadata["batch_source"] = "encoder"
    document.tooth_frequency_profile = {
        "rev_starts": np.arange(0, 4_000, 200, dtype=int),
        "rev_ends": np.arange(200, 4_200, 200, dtype=int),
        "center_samples": np.arange(100, 4_100, 200, dtype=float),
        "center_times_s": np.arange(100, 4_100, 200, dtype=float) / document.fs,
        "rotation_hz": np.full(20, 5.0),
    }

    page.set_document(document)

    proposal_row = _table_row(page.metadata_table, "Spectral Factor Proposal")
    fit_row = _table_row(page.metadata_table, "Spectral Fit Quality")
    assert proposal_row is not None and page.metadata_table.isRowHidden(proposal_row)
    assert fit_row is not None and page.metadata_table.isRowHidden(fit_row)
    assert page._spectral_estimate_workers == {}

    starts = []
    page._start_spectral_encoder_factor_estimation = lambda: starts.append(True)
    mode["enabled"] = True
    page.set_developer_mode_visibility(True)

    assert not page.metadata_table.isRowHidden(proposal_row)
    assert not page.metadata_table.isRowHidden(fit_row)
    assert starts == [True]
    page.close()


def test_info_page_can_delete_confirmed_json_metadata_entry(monkeypatch) -> None:
    _app()
    deleted: list[tuple[str, str, str]] = []
    match = {
        "config_filename": "sensor_factor.json",
        "config_path": "/tmp/sensor_factor.json",
        "machine_key": "Machine A/",
        "entry_key": "25",
        "value": 0.998,
        "found": True,
    }
    monkeypatch.setattr(
        info_page_module,
        "get_config_entry_match",
        lambda *_args, **_kwargs: dict(match),
    )
    monkeypatch.setattr(
        info_page_module,
        "delete_config_entry_value",
        lambda config, machine, filename: deleted.append((config, machine, filename))
        or {
            "config_filename": config,
            "entry_key": "25",
            "deleted": True,
        },
    )
    page = InfoPage()
    page._confirm_delete_json_entry = lambda _binding, _match: True
    document = DummyDocument()
    document.metadata["sensor_factor_source"] = "JSON"
    page.set_document(document)
    events: list[tuple] = []
    page.jsonMetadataFieldsChanged.connect(
        lambda fields: events.append(("json", tuple(fields)))
    )
    page.documentReloadRequested.connect(lambda: events.append(("reload",)))

    binding = page._editor_bindings["sensor_factor"]
    delete_button = binding["delete_button"]
    assert isinstance(delete_button, QtWidgets.QPushButton)
    assert delete_button.text() == "Delete..."
    assert delete_button.icon().isNull()
    assert delete_button.autoDefault() is False
    if sys.platform == "darwin":
        assert delete_button.testAttribute(QtCore.Qt.WidgetAttribute.WA_MacSmallSize)

    delete_button.click()

    assert deleted == [("sensor_factor.json", "Machine A", "25.mat")]
    assert events == [("json", ("sensor_factor",)), ("reload",)]


def test_info_page_persists_unedited_sensor_factor_with_full_precision(monkeypatch) -> None:
    _app()
    saved: list[tuple[str, str, str, object]] = []
    monkeypatch.setattr(
        info_page_module,
        "get_config_entry_match",
        lambda config, machine, filename: {
            "config_filename": config,
            "machine_key": machine,
            "entry_key": filename,
            "value": None,
            "found": False,
        },
    )
    monkeypatch.setattr(
        info_page_module,
        "set_config_entry_value",
        lambda config, machine, filename, value: saved.append((config, machine, filename, value)) or {
            "config_filename": config,
            "entry_key": filename,
        },
    )
    monkeypatch.setattr(
        info_page_module.QtWidgets.QMessageBox,
        "question",
        lambda *_args, **_kwargs: QtWidgets.QMessageBox.Yes,
    )
    page = InfoPage()
    document = DummyDocument()
    document.batch_plan["sensor_factor"] = 0.087890625
    document.metadata["sensor_factor"] = 0.087890625
    document.metadata["sensor_factor_source"] = "Temporary input"
    json_field_events: list[tuple[str, ...]] = []
    page.jsonMetadataFieldsChanged.connect(
        lambda fields: json_field_events.append(tuple(fields))
    )
    page.set_document(document)

    sensor_factor_binding = page._editor_bindings["sensor_factor"]
    sensor_factor_binding["source_combo"].setCurrentIndex(
        sensor_factor_binding["source_combo"].findData("json")
    )

    page._apply_changes()

    assert saved == [("sensor_factor.json", "Machine A", "25.mat", 0.087890625)]
    assert json_field_events == [("sensor_factor",)]


def test_info_page_exposes_and_discards_pending_changes() -> None:
    _app()
    page = InfoPage()
    document = DummyDocument()
    pending_events: list[bool] = []
    page.pendingChangesChanged.connect(pending_events.append)
    page.set_document(document)

    page.comment_edit.setPlainText("Unsaved note")

    assert page.has_pending_changes() is True
    assert page.pending_change_labels() == ["Label Comment"]
    assert pending_events == [True]

    assert page.discard_pending_changes() is True

    assert page.comment_edit.toPlainText() == "Initial note"
    assert page.has_pending_changes() is False
    assert page.apply_button.isEnabled() is False
    assert pending_events == [True, False]


def test_info_page_apply_pending_changes_reports_json_cancel(monkeypatch) -> None:
    _app()
    monkeypatch.setattr(
        info_page_module.QtWidgets.QMessageBox,
        "question",
        lambda *_args, **_kwargs: QtWidgets.QMessageBox.Cancel,
    )
    page = InfoPage()
    document = DummyDocument()
    page.set_document(document)

    rpm_binding = page._editor_bindings["rpm"]
    rpm_binding["editor"].setValue(6200.0)
    rpm_binding["source_combo"].setCurrentIndex(rpm_binding["source_combo"].findData("json"))

    assert page.has_pending_changes() is True
    assert page.apply_pending_changes() is False
    assert page.has_pending_changes() is True
