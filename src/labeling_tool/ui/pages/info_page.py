# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Info page for the Qt UI."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import sys

from PySide6 import QtCore, QtGui, QtWidgets

from labeling_tool import __version__
from labeling_tool.core.data_utils import (
    delete_config_entry_value,
    get_config_entry_match,
    set_config_entry_value,
)
from labeling_tool.io.annotation_json import (
    MANUAL_FILE_TAGS,
    normalize_file_tags,
)
from labeling_tool.runtime_config import get_min_valid_batches, is_developer_mode
from labeling_tool.ml.postprocessing_override import (
    format_postprocessing_details,
)
from labeling_tool.services.encoder_factor_estimator import (
    SpectralEncoderFactorEstimate,
    estimate_encoder_factor_from_vibration,
)
from labeling_tool.services.frequency_guide_service import (
    summarize_rotation_profile_for_range,
)
from labeling_tool.services.machine_identity import project_reference_from_metadata
from labeling_tool.ui.background_tasks import (
    get_background_task_manager,
)
from labeling_tool.ui.constants import (
    INFO_HINT_TEXT_COLOR,
    PAGE_TITLE_STYLE_LARGE,
    SECONDARY_TEXT_COLOR,
)
from labeling_tool.ui.styles import apply_warning_item_style

RPM_WARNING_DEVIATION_PCT = 2.0
# This threshold affects only the wording on the Info page. Signal processing,
# batching, plots, and ML always retain the complete local RPM profile.
RPM_VARIABLE_SPAN_PCT = 2.0
TABLE_TEXT_COLOR = "#000000"
PRECISE_FLOAT_DECIMALS = 17


@dataclass(frozen=True)
class _SpectralEncoderFactorRequest:
    generation: int
    signal_x: object
    signal_y: object
    signal_z: object
    fs: float
    num_teeth: int
    current_sensor_factor: float
    tooth_frequency_profile: dict | None
    encoder_rpm: float | None


class _SpectralEncoderFactorWorker(QtCore.QObject):
    """Run the vibration-backed encoder-factor estimate off the GUI thread."""

    finished = QtCore.Signal(int, object)
    failed = QtCore.Signal(int, str)

    def __init__(self, request: _SpectralEncoderFactorRequest, parent=None):
        super().__init__(parent)
        self._request = request
        self._cancel_requested = False

    def request_cancel(self) -> None:
        self._cancel_requested = True

    @QtCore.Slot()
    def run(self) -> None:
        try:
            result = estimate_encoder_factor_from_vibration(
                signal_x=self._request.signal_x,
                signal_y=self._request.signal_y,
                signal_z=self._request.signal_z,
                fs=self._request.fs,
                num_teeth=self._request.num_teeth,
                current_sensor_factor=self._request.current_sensor_factor,
                tooth_frequency_profile=self._request.tooth_frequency_profile,
                encoder_rpm=self._request.encoder_rpm,
                cancel_callback=lambda: self._cancel_requested,
            )
        except InterruptedError:
            self.failed.emit(self._request.generation, "Spectral encoder-factor estimation canceled.")
        except Exception as exc:  # pragma: no cover - exercised by the GUI failure path.
            self.failed.emit(self._request.generation, str(exc))
        else:
            self.finished.emit(self._request.generation, result)


def _format_precise_decimal(value: float) -> str:
    text = repr(float(value))
    if "e" not in text.lower():
        return text
    try:
        return format(Decimal(text), "f")
    except InvalidOperation:
        return text


class PreciseDoubleSpinBox(QtWidgets.QDoubleSpinBox):
    def textFromValue(self, value: float) -> str:  # noqa: N802 - Qt override name.
        if self.decimals() == 0:
            return str(int(round(float(value))))
        return _format_precise_decimal(value)


class InfoPage(QtWidgets.QWidget):
    documentReloadRequested = QtCore.Signal()
    jsonMetadataFieldsChanged = QtCore.Signal(object)
    documentDirtyChanged = QtCore.Signal(bool)
    pendingChangesChanged = QtCore.Signal(bool)
    statusMessage = QtCore.Signal(str)

    _EDITABLE_FIELDS = {
        "rpm": {
            "label": "Spindle Speed (n)",
            "config": "rpm_override.json",
            "suffix": " rpm",
            "decimals": 1,
            "minimum": 1.0,
            "maximum": 200000.0,
            "step": 10.0,
            "value_getter": lambda doc: float(doc.rpm) if doc.rpm is not None else None,
        },
        "num_teeth": {
            "label": "Teeth (z)",
            "config": "number_of_cutters.json",
            "suffix": "",
            "decimals": 0,
            "minimum": 1.0,
            "maximum": 64.0,
            "step": 1.0,
            "value_getter": lambda doc: int(doc.num_teeth),
        },
        "fs": {
            "label": "Sampling (fs)",
            "config": "sample_rate.json",
            "suffix": " Hz",
            "decimals": 1,
            "minimum": 1.0,
            "maximum": 500000.0,
            "step": 10.0,
            "value_getter": lambda doc: float(doc.fs),
        },
        "sensor_factor": {
            "label": "Encoder Scale Factor",
            "config": "sensor_factor.json",
            "suffix": "",
            "decimals": 6,
            "minimum": 0.000001,
            "maximum": 1000000.0,
            "step": 0.1,
            "value_getter": lambda doc: float(doc.batch_plan["sensor_factor"]),
        },
    }

    _TEMPORARY_OVERRIDE_FIELDS = {
        "rpm": "rpm",
        "num_teeth": "num_teeth",
        "fs": "sample_rate",
        "sensor_factor": "sensor_factor",
    }

    def __init__(self, parent=None):
        super().__init__(parent)
        self.document = None
        self._editor_bindings = {}
        self._populating = False
        self._comment_populating = False
        self._tags_populating = False
        self._tag_checkboxes: dict[str, QtWidgets.QCheckBox] = {}
        self._pending_changes = False
        self._spectral_estimate_generation = 0
        self._spectral_estimate_workers: dict[int, _SpectralEncoderFactorWorker] = {}
        self._spectral_estimate: SpectralEncoderFactorEstimate | None = None
        self._spectral_proposal_row: int | None = None
        self._spectral_fit_row: int | None = None
        self._spectral_proposal_value_label: QtWidgets.QLabel | None = None
        self._spectral_use_button: QtWidgets.QPushButton | None = None
        self._rpm_diagnostic_rows: list[int] = []

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)

        title_row = QtWidgets.QHBoxLayout()
        title = QtWidgets.QLabel("Measurement Information")
        title.setStyleSheet(PAGE_TITLE_STYLE_LARGE)
        title_row.addWidget(title)
        title_row.addStretch(1)
        self.app_version_label = QtWidgets.QLabel(f"Version {__version__}")
        self.app_version_label.setStyleSheet(f"color: {SECONDARY_TEXT_COLOR};")
        self.app_version_label.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        title_row.addWidget(self.app_version_label)
        layout.addLayout(title_row)

        hint = QtWidgets.QLabel(
            "Directly editable: spindle speed, teeth, sampling, and encoder factor when available. "
            "Use the Source selector to apply values only to the current file load or save them to JSON."
        )
        hint.setWordWrap(True)
        hint.setStyleSheet(f"color: {INFO_HINT_TEXT_COLOR};")
        layout.addWidget(hint)

        self.info_tabs = QtWidgets.QTabWidget()
        self.info_tabs.setDocumentMode(True)
        self._section_tables: dict[str, QtWidgets.QTableWidget] = {}

        metadata_page = QtWidgets.QWidget()
        metadata_layout = QtWidgets.QVBoxLayout(metadata_page)
        metadata_layout.setContentsMargins(6, 6, 6, 6)
        self.metadata_table = self._create_info_table()
        # ``table`` remains an alias for compatibility with established tests
        # and helper methods that edit asynchronous encoder-estimation rows.
        self.table = self.metadata_table
        self._section_tables["metadata"] = self.metadata_table
        metadata_layout.addWidget(self.metadata_table)
        self.info_tabs.addTab(metadata_page, "Metadata")

        label_page = QtWidgets.QWidget()
        label_layout = QtWidgets.QVBoxLayout(label_page)
        label_layout.setContentsMargins(6, 6, 6, 6)
        self.label_table = self._create_info_table()
        self._section_tables["label"] = self.label_table
        label_layout.addWidget(self.label_table, stretch=1)

        tags_group = QtWidgets.QGroupBox("File Tags")
        tags_layout = QtWidgets.QVBoxLayout(tags_group)
        tags_hint = QtWidgets.QLabel(
            "Computed tags are derived automatically. Manual tags are stored in the current labeler's "
            "annotation JSON. Files marked Irrelevant or Unusable can be saved without complete segment labels."
        )
        tags_hint.setStyleSheet(f"color: {SECONDARY_TEXT_COLOR};")
        tags_hint.setWordWrap(True)
        tags_layout.addWidget(tags_hint)

        self.computed_tags_label = QtWidgets.QLabel("-")
        self.computed_tags_label.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        tags_layout.addWidget(self.computed_tags_label)

        manual_row = QtWidgets.QHBoxLayout()
        for tag in MANUAL_FILE_TAGS:
            display_name = "Reference File" if tag == "reference" else tag.replace("_", " ").title()
            checkbox = QtWidgets.QCheckBox(display_name)
            checkbox.setProperty("file_tag", tag)
            checkbox.toggled.connect(self._on_file_tag_toggled)
            self._tag_checkboxes[tag] = checkbox
            manual_row.addWidget(checkbox)
        manual_row.addStretch(1)
        tags_layout.addLayout(manual_row)
        label_layout.addWidget(tags_group)

        comment_group = QtWidgets.QGroupBox("Label Comment")
        comment_layout = QtWidgets.QVBoxLayout(comment_group)
        comment_hint = QtWidgets.QLabel(
            "Free text stored in the current labeler's annotation JSON."
        )
        comment_hint.setStyleSheet(f"color: {SECONDARY_TEXT_COLOR};")
        comment_layout.addWidget(comment_hint)
        self.comment_edit = QtWidgets.QPlainTextEdit()
        self.comment_edit.setPlaceholderText("Add notes about this labeling decision or measurement...")
        self.comment_edit.setMaximumHeight(110)
        self.comment_edit.textChanged.connect(self._update_comment_state)
        comment_layout.addWidget(self.comment_edit)
        label_layout.addWidget(comment_group)
        self.info_tabs.addTab(label_page, "Label")

        status_page = QtWidgets.QWidget()
        status_layout = QtWidgets.QVBoxLayout(status_page)
        status_layout.setContentsMargins(6, 6, 6, 6)
        self.status_table = self._create_info_table()
        self._section_tables["status"] = self.status_table
        status_layout.addWidget(self.status_table)
        self.info_tabs.addTab(status_page, "Status")

        layout.addWidget(self.info_tabs, stretch=1)

        button_row = QtWidgets.QHBoxLayout()
        self.change_hint_label = QtWidgets.QLabel("No pending changes.")
        self.change_hint_label.setStyleSheet(f"color: {SECONDARY_TEXT_COLOR};")
        button_row.addWidget(self.change_hint_label)
        button_row.addStretch(1)
        self.apply_button = QtWidgets.QPushButton("Apply Changes")
        self.apply_button.clicked.connect(self._apply_changes)
        self.apply_button.setEnabled(False)
        button_row.addWidget(self.apply_button)
        layout.addLayout(button_row)

        self.set_document(None)

    @staticmethod
    def _create_info_table() -> QtWidgets.QTableWidget:
        """Create one consistently configured Info-section table."""

        table = QtWidgets.QTableWidget(0, 3)
        table.setHorizontalHeaderLabels(["Parameter", "Value", "Source"])
        table.verticalHeader().setVisible(False)
        table.setAlternatingRowColors(True)
        table.setSelectionMode(QtWidgets.QAbstractItemView.NoSelection)
        table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        table.setFocusPolicy(QtCore.Qt.NoFocus)
        table.setMinimumWidth(0)
        table.setSizePolicy(
            QtWidgets.QSizePolicy.Expanding,
            QtWidgets.QSizePolicy.Expanding,
        )
        header = table.horizontalHeader()
        header.setSectionResizeMode(0, QtWidgets.QHeaderView.ResizeToContents)
        header.setSectionResizeMode(1, QtWidgets.QHeaderView.Stretch)
        header.setSectionResizeMode(2, QtWidgets.QHeaderView.ResizeToContents)
        return table

    def set_document(self, document) -> None:
        self._cancel_spectral_encoder_factor_estimation()
        self._spectral_estimate_generation += 1
        self._spectral_estimate = None
        self._spectral_proposal_row = None
        self._spectral_fit_row = None
        self._spectral_proposal_value_label = None
        self._spectral_use_button = None
        self._rpm_diagnostic_rows = []
        self.document = document
        self._populating = True
        self._editor_bindings = {}
        for table in self._section_tables.values():
            table.setRowCount(0)
        self._comment_populating = True
        self.comment_edit.setPlainText(
            "" if document is None else str(getattr(document, "label_comment", "") or "")
        )
        self._comment_populating = False
        self._tags_populating = True
        manual_tags = [] if document is None else normalize_file_tags(getattr(document, "file_tags", []))
        for tag, checkbox in self._tag_checkboxes.items():
            checkbox.setChecked(tag in manual_tags)
            checkbox.setEnabled(document is not None)
        self._tags_populating = False

        if document is None:
            self._append_text_row("File", "No file loaded.", "-")
            self._append_text_row(
                "Measurement Status",
                "No file loaded.",
                "-",
                section="status",
            )
            self.apply_button.setEnabled(False)
            self.change_hint_label.setText("No file loaded.")
            self.comment_edit.setEnabled(False)
            self.computed_tags_label.setText("Computed: -")
            self._set_pending_changes_state(False)
            self._populating = False
            return
        self.comment_edit.setEnabled(True)

        metadata = document.metadata

        self._append_text_row("File", document.file_name, "Filesystem")
        self._append_text_row("Machine", metadata.get("machine", "Unknown"), "Path/Name")
        self._append_measured_rpm_rows()
        self._append_editor_row("rpm", metadata.get("rpm_source") or "Unknown")
        if document.batch_plan.get("sensor_factor") is not None:
            self._append_editor_row("sensor_factor", metadata.get("sensor_factor_source") or "Unknown")
        else:
            self._append_text_row("Encoder Scale Factor", "-", "No encoder signal")
        self._append_spectral_encoder_factor_rows()
        self._append_editor_row("num_teeth", metadata.get("teeth_source") or "Unknown")
        self._append_editor_row("fs", metadata.get("fs_source") or "Unknown")
        self._append_text_row("Batch Source", metadata.get("batch_source", "Unknown"), "Batch plan")
        self._append_text_row("Batches", str(len(document.batch_ranges)), "Batch plan")
        self._append_text_row("Duration", f"{document.total_duration_s:.2f} s", "Signal")
        label_origin = dict(
            getattr(document, "current_label_origin", {}) or {}
        )
        self._append_text_row(
            "Displayed Label Source",
            str(
                label_origin.get("display_name")
                or label_origin.get("source_id")
                or "-"
            ),
            (
                "Saved annotation"
                if label_origin.get("loaded_from_saved_labels")
                else "Current workspace"
            ),
            section="label",
        )
        proposal_model_id = str(
            label_origin.get("auto_model_id")
            or getattr(document, "auto_model_id", None)
            or ""
        )
        proposal_model_lower = proposal_model_id.lower()
        inferred_algorithm = (
            "Support Vector Machine (SVM)"
            if "-svm-" in proposal_model_lower
            else "Random Forest"
            if "-rf_only-" in proposal_model_lower
            else "Trained ML model"
            if proposal_model_id
            else "Human/manual"
        )
        self._append_text_row(
            "Label Algorithm",
            str(
                label_origin.get("algorithm")
                or label_origin.get("auto_label_mode")
                or label_origin.get("method_family")
                or inferred_algorithm
            ),
            "Label provenance",
            section="label",
        )
        self._append_text_row(
            "Proposal Model",
            str(
                proposal_model_id
                or "-"
            ),
            "Label provenance",
            section="label",
        )
        self._append_text_row(
            "Post-processing",
            format_postprocessing_details(
                label_origin.get("postprocessing"),
                separator="\n",
            ),
            "Effective ML inference parameters",
            section="label",
        )
        ap_value = metadata.get("ap")
        self._append_text_row(
            "Depth (ap)",
            f"{ap_value} mm" if ap_value is not None else "-",
            metadata.get("ap_source") or "Unknown",
        )
        self._append_text_row(
            "Measurement Status",
            str(metadata.get("label_status") or "open"),
            "Annotation metadata",
            section="status",
        )
        self._append_text_row(
            "Unsaved Changes",
            "Yes" if bool(document.dirty) else "No",
            "Current workspace",
            section="status",
        )
        self._append_text_row(
            "Batch Eligibility",
            (
                "Valid"
                if len(document.batch_ranges) >= get_min_valid_batches()
                else "Short"
            ),
            (
                f"{len(document.batch_ranges)} batches; "
                f"minimum {get_min_valid_batches()}"
            ),
            section="status",
        )
        load_warning = getattr(document, "load_warning", None)
        if load_warning:
            warning_text = (
                str(load_warning.get("message") or load_warning)
                if isinstance(load_warning, dict)
                else str(load_warning)
            )
            self._append_text_row(
                "Load Warning",
                warning_text,
                "Document loader",
                warning=True,
                section="status",
            )

        self._populating = False
        self._update_apply_state()
        self._update_file_tag_state()
        self._update_comment_state()
        self._start_spectral_encoder_factor_estimation()

    def _computed_file_tags(self) -> list[str]:
        if self.document is None:
            return []
        tags = []
        batch_count = len(getattr(self.document, "batch_ranges", []) or [])
        tags.append("short" if batch_count < get_min_valid_batches() else "valid")
        origin = getattr(self.document, "current_label_origin", {}) or {}
        if bool(origin.get("loaded_from_saved_labels")) or bool(getattr(self.document, "label_json_path", "")):
            tags.append("has labels")
        if str(getattr(self.document, "label_comment", "") or "").strip():
            tags.append("has comment")
        return tags

    def _selected_file_tags(self) -> list[str]:
        return normalize_file_tags(
            [tag for tag, checkbox in self._tag_checkboxes.items() if checkbox.isChecked()]
        )

    def _on_file_tag_toggled(self, checked: bool) -> None:
        if self._tags_populating:
            return
        sender = self.sender()
        tag = str(sender.property("file_tag") or "") if sender is not None else ""
        opposites = {
            "relevant": "irrelevant",
            "irrelevant": "relevant",
            "usable": "unusable",
            "unusable": "usable",
        }
        opposite = opposites.get(tag)
        if checked and opposite in self._tag_checkboxes:
            blocker = QtCore.QSignalBlocker(self._tag_checkboxes[opposite])
            self._tag_checkboxes[opposite].setChecked(False)
            del blocker
        self._update_file_tag_state()

    def _update_file_tag_state(self) -> None:
        if self.document is None:
            return
        computed = self._computed_file_tags()
        self.computed_tags_label.setText("Computed: " + (", ".join(computed) if computed else "-"))
        self._update_apply_state()

    def _apply_file_tags(self) -> None:
        if self.document is None:
            return
        self.document.file_tags = self._selected_file_tags()
        self.document.dirty = True
        self.documentDirtyChanged.emit(True)
        self._update_file_tag_state()
        self.statusMessage.emit("File tags applied. Save the labels to write them to JSON.")

    def _update_comment_state(self) -> None:
        if self._comment_populating or self.document is None:
            return
        self._update_apply_state()

    def _apply_comment(self) -> None:
        if self.document is None:
            return
        self.document.label_comment = self.comment_edit.toPlainText()
        self.document.dirty = True
        self.documentDirtyChanged.emit(True)
        self._update_comment_state()
        self._update_file_tag_state()
        self.statusMessage.emit("Label comment applied. Save the labels to write it to JSON.")

    def _append_measured_rpm_rows(self) -> None:
        batch_source = str(self.document.metadata.get("batch_source", "Unknown"))
        if not batch_source.startswith("encoder"):
            # A profile reconstructed from the nominal RPM is not an independent
            # measurement and must not be presented as a computed RPM result.
            return

        rpm_summary = summarize_rotation_profile_for_range(
            self.document.tooth_frequency_profile,
            total_samples=len(self.document.signal_x),
        )
        if not rpm_summary or not rpm_summary.get("rpm_median"):
            return

        median_rpm = float(rpm_summary["rpm_median"])
        p05_rpm = float(rpm_summary.get("rpm_p05", rpm_summary["rpm_min"]))
        p95_rpm = float(rpm_summary.get("rpm_p95", rpm_summary["rpm_max"]))
        relative_span_pct = (
            100.0 * (p95_rpm - p05_rpm) / median_rpm
            if median_rpm > 0.0
            else float("inf")
        )
        variable_speed = bool(relative_span_pct > RPM_VARIABLE_SPAN_PCT)
        if variable_speed:
            # The central 90 % range avoids turning isolated encoder outliers
            # into an alarming min/max range in the normal user interface.
            value = f"Variable (typical range: {p05_rpm:.1f}-{p95_rpm:.1f} rpm)"
        else:
            value = f"Approximately {median_rpm:.1f} rpm"
        self._append_text_row(
            "Encoder RPM",
            value,
            "Encoder profile",
        )
        self._append_rpm_diagnostic_rows(
            rpm_summary,
            relative_span_pct=relative_span_pct,
            variable_speed=variable_speed,
        )

    def _append_rpm_diagnostic_rows(
        self,
        rpm_summary: dict,
        *,
        relative_span_pct: float,
        variable_speed: bool,
    ) -> None:
        """Append detailed RPM statistics hidden outside developer mode."""

        details_row = self.metadata_table.rowCount()
        self._append_text_row(
            "Encoder RPM Statistics",
            (
                f"mean/rev {float(rpm_summary['rpm_mean']):.1f}, "
                f"median {float(rpm_summary['rpm_median']):.1f}, "
                f"P5 {float(rpm_summary['rpm_p05']):.1f}, "
                f"P95 {float(rpm_summary['rpm_p95']):.1f}, "
                f"min {float(rpm_summary['rpm_min']):.1f}, "
                f"max {float(rpm_summary['rpm_max']):.1f} rpm"
            ),
            "Developer diagnostic",
        )
        self._rpm_diagnostic_rows.append(details_row)

        nominal_rpm = float(self.document.rpm) if self.document.rpm is not None else None
        comparison_row = self.metadata_table.rowCount()
        if variable_speed:
            comparison_value = (
                "Not evaluated for variable speed "
                f"(P5-P95 span {relative_span_pct:.2f} %)"
            )
            warning = False
        elif nominal_rpm is None or nominal_rpm <= 0.0:
            comparison_value = "Not available: no nominal RPM"
            warning = False
        else:
            median_rpm = float(rpm_summary["rpm_median"])
            deviation_pct = ((median_rpm / nominal_rpm) - 1.0) * 100.0
            comparison_value = f"Encoder median vs nominal: {deviation_pct:+.2f} %"
            warning = abs(deviation_pct) > RPM_WARNING_DEVIATION_PCT
        self._append_text_row(
            "Nominal RPM Comparison",
            comparison_value,
            "Developer diagnostic",
            warning=warning,
        )
        self._rpm_diagnostic_rows.append(comparison_row)
        self._set_developer_row_visibility(is_developer_mode())

    def _set_developer_row_visibility(self, enabled: bool) -> None:
        rows = list(self._rpm_diagnostic_rows)
        rows.extend(
            row
            for row in (self._spectral_proposal_row, self._spectral_fit_row)
            if row is not None
        )
        for row in rows:
            if 0 <= int(row) < self.metadata_table.rowCount():
                self.metadata_table.setRowHidden(int(row), not bool(enabled))

    def set_developer_mode_visibility(self, enabled: bool) -> None:
        """Update optional diagnostics without rebuilding pending metadata edits."""

        enabled = bool(enabled)
        self._set_developer_row_visibility(enabled)
        if enabled:
            self._start_spectral_encoder_factor_estimation()
            return
        self._spectral_estimate_generation += 1
        self._spectral_estimate = None
        self._cancel_spectral_encoder_factor_estimation()

    def _spectral_encoder_factor_inputs(self) -> tuple[float, float] | None:
        """Return ``(current factor, encoder RPM)`` when spectral fitting is possible."""

        if self.document is None:
            return None
        batch_plan = getattr(self.document, "batch_plan", {}) or {}
        if not str(batch_plan.get("source", "")).startswith("encoder"):
            return None
        try:
            current_factor = float(batch_plan["sensor_factor"])
        except (KeyError, TypeError, ValueError):
            return None
        rpm_summary = summarize_rotation_profile_for_range(
            self.document.tooth_frequency_profile,
            total_samples=len(self.document.signal_x),
        )
        if not rpm_summary or not rpm_summary.get("rpm_mean"):
            return None
        encoder_rpm = float(rpm_summary["rpm_mean"])
        if current_factor <= 0.0 or encoder_rpm <= 0.0:
            return None
        signals = (
            getattr(self.document, "signal_x", None),
            getattr(self.document, "signal_y", None),
            getattr(self.document, "signal_z", None),
        )
        if not any(signal is not None and len(signal) >= 1024 for signal in signals):
            return None
        return current_factor, encoder_rpm

    def _append_spectral_encoder_factor_rows(self) -> None:
        """Reserve Info-table rows for the asynchronous spectral proposal."""

        if self._spectral_encoder_factor_inputs() is None:
            return
        self._spectral_proposal_row = self.table.rowCount()
        self._append_text_row(
            "Spectral Factor Proposal",
            "Computing persistent vibration harmonics ...",
            "Spectrogram harmonic comb",
        )
        self._spectral_fit_row = self.table.rowCount()
        self._append_text_row(
            "Spectral Fit Quality",
            "-",
            "Vibration/encoder comparison",
        )
        self._set_developer_row_visibility(is_developer_mode())

    def _start_spectral_encoder_factor_estimation(self) -> None:
        if not is_developer_mode():
            return
        inputs = self._spectral_encoder_factor_inputs()
        if inputs is None or self.document is None or self._spectral_proposal_row is None:
            return
        if int(self._spectral_estimate_generation) in self._spectral_estimate_workers:
            return
        self._replace_text_row(
            self._spectral_proposal_row,
            label="Spectral Factor Proposal",
            value="Computing persistent vibration harmonics ...",
            source="Spectrogram harmonic comb",
        )
        self._replace_text_row(
            self._spectral_fit_row,
            label="Spectral Fit Quality",
            value="-",
            source="Vibration/encoder comparison",
        )
        current_factor, encoder_rpm = inputs
        generation = int(self._spectral_estimate_generation)
        request = _SpectralEncoderFactorRequest(
            generation=generation,
            signal_x=self.document.signal_x,
            signal_y=getattr(self.document, "signal_y", None),
            signal_z=getattr(self.document, "signal_z", None),
            fs=float(self.document.fs),
            num_teeth=int(self.document.num_teeth),
            current_sensor_factor=float(current_factor),
            # Preserve the raw profile mean: the display-oriented median filter
            # can shift a quantized constant-speed profile slightly, while the
            # estimator already distinguishes constant from varying speed.
            tooth_frequency_profile=self.document.tooth_frequency_profile,
            encoder_rpm=float(encoder_rpm),
        )
        worker = _SpectralEncoderFactorWorker(request)
        worker.finished.connect(self._on_spectral_encoder_factor_finished)
        worker.failed.connect(self._on_spectral_encoder_factor_failed)
        self._spectral_estimate_workers[generation] = worker
        get_background_task_manager().start_task(
            worker,
            name="Spectral encoder-factor estimation",
            finish_signals=(worker.finished, worker.failed),
            cancel=worker.request_cancel,
        )

    def _cancel_spectral_encoder_factor_estimation(self) -> None:
        for worker in self._spectral_estimate_workers.values():
            worker.request_cancel()
        self._spectral_estimate_workers.clear()

    def _replace_text_row(
        self,
        row: int | None,
        *,
        label: str,
        value: str,
        source: str,
        warning: bool = False,
    ) -> None:
        if row is None or row < 0 or row >= self.table.rowCount():
            return
        self.table.removeCellWidget(row, 1)
        self.table.removeCellWidget(row, 2)
        self.table.setItem(row, 0, self._make_item(label, warning=warning))
        self.table.setItem(row, 1, self._make_item(value, warning=warning))
        self.table.setItem(row, 2, self._make_item(source, warning=warning))

    @QtCore.Slot(int, object)
    def _on_spectral_encoder_factor_finished(self, generation: int, result: object) -> None:
        self._spectral_estimate_workers.pop(int(generation), None)
        if int(generation) != self._spectral_estimate_generation or self.document is None:
            return
        if not isinstance(result, SpectralEncoderFactorEstimate):
            self._on_spectral_encoder_factor_failed(generation, "Invalid spectral estimate result.")
            return
        self._spectral_estimate = result
        if not result.available or result.proposed_factor is None or result.scale_ratio is None:
            self._replace_text_row(
                self._spectral_proposal_row,
                label="Spectral Factor Proposal",
                value=f"Unavailable: {result.reason or 'insufficient harmonic evidence'}",
                source="Spectrogram harmonic comb",
                warning=True,
            )
            self._replace_text_row(
                self._spectral_fit_row,
                label="Spectral Fit Quality",
                value="No factor proposed",
                source="Vibration/encoder comparison",
                warning=True,
            )
            return

        correction_pct = (float(result.scale_ratio) - 1.0) * 100.0
        proposal_text = (
            f"{float(result.proposed_factor):.9f} "
            f"({correction_pct:+.4f} %, {result.confidence} confidence)"
        )
        warning = result.confidence == "low"
        self._replace_text_row(
            self._spectral_proposal_row,
            label="Spectral Factor Proposal",
            value=proposal_text,
            source="Spectrogram harmonic comb",
            warning=warning,
        )
        ci_text = (
            f", 95 % CI ±{float(result.ci95_half_width):.6f}"
            if result.ci95_half_width is not None
            else ""
        )
        rpm_text = (
            f", corrected RPM {float(result.vibration_rpm_mean):.3f}"
            if result.vibration_rpm_mean is not None
            else ""
        )
        residual_text = (
            f", residual {float(result.residual_rms_hz):.3f} Hz"
            if result.residual_rms_hz is not None
            else ""
        )
        self._replace_text_row(
            self._spectral_fit_row,
            label="Spectral Fit Quality",
            value=(
                f"{result.harmonic_count} harmonics, {result.axis_count} axes, "
                f"{result.matched_peak_count} persistent peaks"
                f"{residual_text}{rpm_text}{ci_text}"
            ),
            source="Vibration/encoder comparison",
            warning=warning,
        )

        # Keep proposal application explicit.  The estimator never silently
        # changes metadata; this button only transfers the value into the normal
        # Encoder Scale Factor editor, where Temporary/JSON and Apply Changes still
        # govern persistence.
        if self._spectral_proposal_row is not None and "sensor_factor" in self._editor_bindings:
            value_widget = QtWidgets.QWidget(self.table)
            value_layout = QtWidgets.QHBoxLayout(value_widget)
            value_layout.setContentsMargins(6, 1, 4, 1)
            value_layout.setSpacing(8)
            proposal_label = QtWidgets.QLabel(proposal_text, value_widget)
            proposal_label.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
            proposal_label.setSizePolicy(
                QtWidgets.QSizePolicy.Expanding,
                QtWidgets.QSizePolicy.Preferred,
            )
            value_layout.addWidget(proposal_label, stretch=1)
            use_button = QtWidgets.QPushButton("Use Proposal", value_widget)
            self._configure_native_small_button(use_button)
            use_button.setAccessibleName("Use spectral factor proposal")
            use_button.setToolTip(
                "Copy the spectral proposal into the Encoder Scale Factor editor. "
                "Apply Changes still decides whether it is temporary or saved to JSON."
            )
            use_button.clicked.connect(self._use_spectral_encoder_factor_proposal)
            value_layout.addWidget(use_button)
            # A cell widget is transparent on macOS.  Clear the underlying item
            # text before installing it, otherwise both texts are painted and
            # appear to overlap (the bug visible in the reported screenshot).
            self.table.setItem(
                self._spectral_proposal_row,
                1,
                self._make_item("", warning=warning),
            )
            self.table.setCellWidget(self._spectral_proposal_row, 1, value_widget)
            self.table.resizeRowToContents(self._spectral_proposal_row)
            self._spectral_proposal_value_label = proposal_label
            self._spectral_use_button = use_button

    @QtCore.Slot(int, str)
    def _on_spectral_encoder_factor_failed(self, generation: int, message: str) -> None:
        self._spectral_estimate_workers.pop(int(generation), None)
        if int(generation) != self._spectral_estimate_generation or self.document is None:
            return
        self._replace_text_row(
            self._spectral_proposal_row,
            label="Spectral Factor Proposal",
            value=f"Unavailable: {str(message) or 'estimation failed'}",
            source="Spectrogram harmonic comb",
            warning=True,
        )
        self._replace_text_row(
            self._spectral_fit_row,
            label="Spectral Fit Quality",
            value="No factor proposed",
            source="Vibration/encoder comparison",
            warning=True,
        )

    def _use_spectral_encoder_factor_proposal(self) -> None:
        result = self._spectral_estimate
        binding = self._editor_bindings.get("sensor_factor")
        if result is None or not result.available or result.proposed_factor is None or binding is None:
            return
        binding["editor"].setValue(float(result.proposed_factor))
        self._update_apply_state()
        self.statusMessage.emit(
            "Spectral encoder-factor proposal copied to the editor; choose Temporary or JSON, then apply."
        )

    def _append_text_row(
        self,
        label: str,
        value: str,
        source: str,
        *,
        foreground_color: str | None = None,
        background_color: str | None = None,
        warning: bool = False,
        section: str = "metadata",
    ) -> None:
        table = self._section_tables.get(section, self.metadata_table)
        row = table.rowCount()
        table.insertRow(row)
        table.setItem(
            row,
            0,
            self._make_item(
                label,
                foreground_color=foreground_color,
                background_color=background_color,
                warning=warning,
            ),
        )
        table.setItem(
            row,
            1,
            self._make_item(
                str(value),
                foreground_color=foreground_color,
                background_color=background_color,
                warning=warning,
            ),
        )
        table.setItem(
            row,
            2,
            self._make_item(
                str(source),
                foreground_color=foreground_color,
                background_color=background_color,
                warning=warning,
            ),
        )
        table.resizeRowToContents(row)

    def _append_editor_row(self, field: str, source: str) -> None:
        config = self._EDITABLE_FIELDS[field]
        row = self.table.rowCount()
        original_value = config["value_getter"](self.document)
        if original_value is None:
            self._append_text_row(config["label"], "-", source)
            return

        self.table.insertRow(row)
        self.table.setItem(row, 0, self._make_item(config["label"]))
        source_combo = QtWidgets.QComboBox(self.table)
        source_combo.addItem("Temporary", "temporary")
        source_combo.addItem("JSON", "json")
        source_combo.setToolTip(
            "Temporary applies the value only to the currently loaded file. "
            "JSON saves it as a measurement-specific entry in the config JSON files."
        )
        if self._source_is_json(source):
            source_combo.setCurrentIndex(source_combo.findData("json"))
        source_combo.currentIndexChanged.connect(self._update_apply_state)
        json_match = None
        if self._source_is_json(source):
            try:
                candidate_match = get_config_entry_match(
                    config["config"],
                    self.document.metadata.get("machine", "Unknown"),
                    self.document.file_name,
                    **(
                        {
                            "project_key": project_reference_from_metadata(
                                self.document.metadata
                            )
                        }
                        if project_reference_from_metadata(self.document.metadata)
                        else {}
                    ),
                )
            except (OSError, ValueError):
                candidate_match = None
            if candidate_match and candidate_match.get("found"):
                json_match = candidate_match

        delete_button = None
        if json_match is None:
            self.table.setCellWidget(row, 2, source_combo)
        else:
            source_widget = QtWidgets.QWidget(self.table)
            source_layout = QtWidgets.QHBoxLayout(source_widget)
            source_layout.setContentsMargins(2, 0, 2, 0)
            source_layout.setSpacing(3)
            source_layout.addWidget(source_combo, stretch=1)
            delete_button = QtWidgets.QPushButton("Delete...", source_widget)
            self._configure_native_small_button(delete_button)
            delete_button.setAccessibleName(f"Delete {config['label']} JSON entry")
            delete_button.setToolTip(
                f"Delete the measurement-specific entry '{json_match.get('entry_key')}' "
                f"from {config['config']}."
            )
            delete_button.clicked.connect(
                lambda _checked=False, current_field=field: self._delete_json_entry(current_field)
            )
            source_layout.addWidget(delete_button)
            self.table.setCellWidget(row, 2, source_widget)

        editor = PreciseDoubleSpinBox(self.table)
        decimals = 0 if field == "num_teeth" else PRECISE_FLOAT_DECIMALS
        editor.setDecimals(decimals)
        editor.setLocale(QtCore.QLocale.c())
        editor.setRange(float(config["minimum"]), float(config["maximum"]))
        editor.setSingleStep(float(config["step"]))
        editor.setSuffix(config["suffix"])
        editor.setButtonSymbols(QtWidgets.QAbstractSpinBox.UpDownArrows)
        editor.setFrame(False)
        editor.setAlignment(QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter)
        editor.setValue(float(original_value))
        original_editor_value = float(editor.value())
        editor.valueChanged.connect(self._update_apply_state)
        self.table.setCellWidget(row, 1, editor)

        self._editor_bindings[field] = {
            "label": config["label"],
            "config_filename": config["config"],
            "editor": editor,
            "source_combo": source_combo,
            "original_value": float(original_value),
            "original_editor_value": original_editor_value,
            "original_source": self._display_source_name(source),
            "json_match": json_match,
            "delete_button": delete_button,
        }
        self.table.resizeRowToContents(row)

    def _make_item(
        self,
        text: str,
        *,
        foreground_color: str | None = None,
        background_color: str | None = None,
        warning: bool = False,
    ) -> QtWidgets.QTableWidgetItem:
        item = QtWidgets.QTableWidgetItem(text)
        item.setFlags(QtCore.Qt.ItemIsEnabled)
        item.setForeground(QtGui.QBrush(QtGui.QColor(TABLE_TEXT_COLOR)))
        if foreground_color:
            item.setForeground(QtGui.QBrush(QtGui.QColor(foreground_color)))
        if background_color:
            item.setBackground(QtGui.QBrush(QtGui.QColor(background_color)))
        if warning:
            apply_warning_item_style(item, highlight=True)
        return item

    @staticmethod
    def _display_source_name(source: object) -> str:
        text = str(source or "").strip()
        return "JSON" if text.lower() == "database" else text

    @staticmethod
    def _source_is_json(source: object) -> bool:
        return str(source or "").strip().lower() in {"json", "database"}

    @staticmethod
    def _configure_native_small_button(button: QtWidgets.QPushButton) -> None:
        """Keep table actions on Qt's platform-native push-button path."""

        button.setAutoDefault(False)
        button.setDefault(False)
        button.setSizePolicy(
            QtWidgets.QSizePolicy.Minimum,
            QtWidgets.QSizePolicy.Fixed,
        )
        if sys.platform == "darwin":
            button.setAttribute(QtCore.Qt.WidgetAttribute.WA_MacSmallSize, True)

    def _confirm_delete_json_entry(self, binding: dict, match: dict) -> bool:
        pending_note = ""
        if self.has_pending_changes():
            pending_note = (
                "\n\nThere are unapplied changes on this page. Reloading after deletion "
                "will discard them."
            )
        message = (
            f"Delete this measurement-specific JSON entry?\n\n"
            f"Parameter: {binding['label']}\n"
            f"Config: {match.get('config_filename')}\n"
            f"Machine key: {match.get('machine_key')}\n"
            f"Entry key: {match.get('entry_key')}\n"
            f"Current value: {match.get('value')!r}\n\n"
            "The measurement will be reloaded and the value will fall back to "
            "filename metadata or machine defaults. If no fallback exists, it "
            "will need to be entered again."
            f"{pending_note}"
        )
        dialog = QtWidgets.QMessageBox(self)
        dialog.setIcon(QtWidgets.QMessageBox.Icon.Warning)
        dialog.setWindowTitle("Delete JSON Entry?")
        dialog.setText(message)
        delete_button = dialog.addButton(
            "Delete Entry",
            QtWidgets.QMessageBox.ButtonRole.DestructiveRole,
        )
        cancel_button = dialog.addButton(QtWidgets.QMessageBox.StandardButton.Cancel)
        dialog.setDefaultButton(cancel_button)
        dialog.exec()
        return dialog.clickedButton() is delete_button

    def _delete_json_entry(self, field: str) -> None:
        if self.document is None:
            return
        binding = self._editor_bindings.get(str(field))
        if binding is None:
            return
        machine_name = self.document.metadata.get("machine", "Unknown")
        project_key = project_reference_from_metadata(self.document.metadata)
        filename = self.document.file_name
        try:
            match = get_config_entry_match(
                binding["config_filename"],
                machine_name,
                filename,
                **({"project_key": project_key} if project_key else {}),
            )
        except (OSError, ValueError) as exc:
            QtWidgets.QMessageBox.critical(self, "JSON Entry Could Not Be Read", str(exc))
            return
        if not match.get("found"):
            QtWidgets.QMessageBox.information(
                self,
                "JSON Entry Not Found",
                f"No matching {binding['label']} entry exists in {binding['config_filename']}.",
            )
            return
        if not self._confirm_delete_json_entry(binding, match):
            return
        try:
            result = delete_config_entry_value(
                binding["config_filename"],
                machine_name,
                filename,
                **({"project_key": project_key} if project_key else {}),
            )
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, "JSON Entry Could Not Be Deleted", str(exc))
            return
        if not result.get("deleted"):
            QtWidgets.QMessageBox.information(
                self,
                "JSON Entry Not Found",
                "The entry no longer exists; no file was changed.",
            )
            return
        self.statusMessage.emit(
            f"Deleted {binding['label']} JSON entry "
            f"'{result.get('entry_key')}' from {result.get('config_filename')}."
        )
        self.jsonMetadataFieldsChanged.emit(
            (self._TEMPORARY_OVERRIDE_FIELDS.get(str(field), str(field)),)
        )
        self.documentReloadRequested.emit()

    def _collect_changes(self):
        changes = []
        for field, binding in self._editor_bindings.items():
            editor = binding["editor"]
            source_combo = binding.get("source_combo")
            target_source = (
                str(source_combo.currentData() or "temporary")
                if source_combo is not None
                else "temporary"
            )
            if field == "num_teeth":
                new_value = int(round(editor.value()))
                original_value = int(round(binding["original_value"]))
                changed = new_value != original_value
            else:
                editor_value = float(editor.value())
                original_value = float(binding["original_value"])
                original_editor_value = float(
                    binding.get("original_editor_value", original_value)
                )
                changed = abs(editor_value - original_editor_value) > 1e-12
                new_value = editor_value if changed else original_value
            source_changed_to_json = (
                target_source == "json"
                and not self._source_is_json(binding.get("original_source"))
            )
            if not changed and not source_changed_to_json:
                continue
            changes.append(
                {
                    "field": field,
                    "label": binding["label"],
                    "config_filename": binding["config_filename"],
                    "new_value": new_value,
                    "original_value": original_value,
                    "target_source": target_source,
                    "source_changed_to_json": source_changed_to_json,
                }
            )
        return changes

    def _collect_document_changes(self):
        if self.document is None:
            return []
        changes = []
        next_comment = self.comment_edit.toPlainText()
        current_comment = str(getattr(self.document, "label_comment", "") or "")
        if next_comment != current_comment:
            changes.append({"field": "label_comment", "label": "Label Comment"})
        next_tags = self._selected_file_tags()
        current_tags = normalize_file_tags(getattr(self.document, "file_tags", []))
        if next_tags != current_tags:
            changes.append({"field": "file_tags", "label": "File Tags"})
        return changes

    def pending_change_labels(self) -> list[str]:
        if self.document is None:
            return []
        return [
            str(change["label"])
            for change in (self._collect_changes() + self._collect_document_changes())
        ]

    def has_pending_changes(self) -> bool:
        return bool(self.pending_change_labels())

    def _set_pending_changes_state(self, pending: bool) -> None:
        pending = bool(pending)
        if pending == self._pending_changes:
            return
        self._pending_changes = pending
        self.pendingChangesChanged.emit(pending)

    def _update_apply_state(self, *_args) -> None:
        if self._populating or self.document is None:
            self.apply_button.setEnabled(False)
            self._set_pending_changes_state(False)
            return

        changes = self._collect_changes() + self._collect_document_changes()
        has_changes = bool(changes)
        self.apply_button.setEnabled(has_changes)
        self._set_pending_changes_state(has_changes)
        if not changes:
            self.change_hint_label.setText("No pending changes.")
            return
        labels = ", ".join(change["label"] for change in changes)
        self.change_hint_label.setText(f"Pending: {labels}")

    def _apply_document_changes(self) -> list[str]:
        if self.document is None:
            return []
        applied: list[str] = []
        next_comment = self.comment_edit.toPlainText()
        if next_comment != str(getattr(self.document, "label_comment", "") or ""):
            self.document.label_comment = next_comment
            applied.append("Label Comment")
        next_tags = self._selected_file_tags()
        if next_tags != normalize_file_tags(getattr(self.document, "file_tags", [])):
            self.document.file_tags = next_tags
            applied.append("File Tags")
        if applied:
            self.document.dirty = True
            self.documentDirtyChanged.emit(True)
        return applied

    def _metadata_value_for_document(self, field: str, value):
        if field == "num_teeth":
            return int(round(float(value)))
        return float(value)

    def _metadata_value_for_json(self, field: str, value):
        if field == "num_teeth":
            return int(round(float(value)))
        if field == "fs":
            numeric = float(value)
            return int(round(numeric)) if abs(numeric - round(numeric)) < 1e-9 else numeric
        return float(value)

    def _apply_metadata_change_to_document(self, change: dict, source_label: str) -> None:
        if self.document is None:
            return
        field = str(change["field"])
        value = self._metadata_value_for_document(field, change["new_value"])
        metadata = getattr(self.document, "metadata", None)
        if not isinstance(metadata, dict):
            metadata = {}
            self.document.metadata = metadata

        if field == "rpm":
            self.document.rpm = value
            metadata["rpm"] = value
            metadata["rpm_source"] = source_label
        elif field == "num_teeth":
            self.document.num_teeth = value
            metadata["num_teeth"] = value
            metadata["teeth_source"] = source_label
        elif field == "fs":
            self.document.fs = value
            metadata["sample_rate"] = value
            metadata["fs"] = value
            metadata["sample_rate_source"] = source_label
            metadata["fs_source"] = source_label
        elif field == "sensor_factor":
            batch_plan = getattr(self.document, "batch_plan", None)
            if isinstance(batch_plan, dict):
                batch_plan["sensor_factor"] = value
            metadata["sensor_factor"] = value
            metadata["sensor_factor_source"] = source_label

    def _confirm_json_changes(
        self,
        json_changes: list[dict],
        machine_name: str,
        filename: str,
        project_key: str | None,
    ) -> bool:
        overwrite_lines = []
        create_lines = []
        for change in json_changes:
            match = get_config_entry_match(
                change["config_filename"],
                machine_name,
                filename,
                **({"project_key": project_key} if project_key else {}),
            )
            change["match"] = match
            if match["found"]:
                overwrite_lines.append(
                    f"- {change['label']}: {match['config_filename']} | "
                    f"key '{match['entry_key']}' | {match['value']} -> {change['new_value']}"
                )
            else:
                create_lines.append(
                    f"- {change['label']}: new entry in {change['config_filename']}"
                )

        if overwrite_lines:
            message = (
                "At least one matching JSON entry already exists.\n\n"
                + "\n".join(overwrite_lines + create_lines)
                + "\n\nOverwrite?"
            )
            result = QtWidgets.QMessageBox.warning(
                self,
                "JSON Entry Already Exists",
                message,
                QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.Cancel,
                QtWidgets.QMessageBox.Cancel,
            )
            return result == QtWidgets.QMessageBox.Yes

        message = (
            "The following changes will be written to JSON:\n\n"
            + "\n".join(create_lines)
            + "\n\nApply?"
        )
        result = QtWidgets.QMessageBox.question(
            self,
            "Apply JSON Changes",
            message,
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.Cancel,
            QtWidgets.QMessageBox.Yes,
        )
        return result == QtWidgets.QMessageBox.Yes

    def _write_json_changes(
        self,
        json_changes: list[dict],
        machine_name: str,
        filename: str,
        project_key: str | None,
    ) -> list[str]:
        write_results = []
        for change in json_changes:
            value = self._metadata_value_for_json(change["field"], change["new_value"])
            result = set_config_entry_value(
                change["config_filename"],
                machine_name,
                filename,
                value,
                **({"project_key": project_key} if project_key else {}),
            )
            write_results.append(f"{change['label']} -> {result['config_filename']}:{result['entry_key']}")
        return write_results

    def apply_pending_changes(self) -> bool:
        return self._apply_changes()

    def discard_pending_changes(self) -> bool:
        if self.document is None:
            self._update_apply_state()
            return True
        self.set_document(self.document)
        self.statusMessage.emit("Pending Info changes discarded.")
        return True

    def _apply_changes(self) -> bool:
        if self.document is None:
            return True

        changes = self._collect_changes()
        document_changes = self._collect_document_changes()
        if not changes and not document_changes:
            QtWidgets.QMessageBox.information(self, "No Changes", "There is nothing to save.")
            return True

        applied_document_changes: list[str] = []
        if not changes:
            applied_document_changes = self._apply_document_changes()
            self._update_file_tag_state()
            self._update_apply_state()
            self.statusMessage.emit(
                "Updated: " + ", ".join(applied_document_changes) + ". Save labels to write them to JSON."
            )
            return True

        json_changes = [change for change in changes if change.get("target_source") == "json"]
        temporary_changes = [
            change for change in changes if change.get("target_source") != "json"
        ]

        machine_name = self.document.metadata.get("machine", "Unknown")
        project_key = project_reference_from_metadata(self.document.metadata)
        filename = self.document.file_name
        if json_changes and not self._confirm_json_changes(
            json_changes,
            machine_name,
            filename,
            project_key,
        ):
            return False

        write_results = []
        try:
            if json_changes:
                write_results = self._write_json_changes(
                    json_changes,
                    machine_name,
                    filename,
                    project_key,
                )
        except Exception as exc:
            QtWidgets.QMessageBox.critical(
                self,
                "JSON Could Not Be Written",
                str(exc),
            )
            return False

        for change in temporary_changes:
            self._apply_metadata_change_to_document(change, "Temporary input")

        if document_changes:
            applied_document_changes = self._apply_document_changes()
        status_parts = []
        if write_results:
            status_parts.append("JSON updated: " + ", ".join(write_results))
        if temporary_changes:
            status_parts.append(
                "Temporary metadata applied: "
                + ", ".join(change["label"] for change in temporary_changes)
            )
        if applied_document_changes:
            status_parts.append(
                "Updated: " + ", ".join(applied_document_changes) + ". Save labels to write them to JSON."
            )
        self.statusMessage.emit(" | ".join(status_parts))
        if json_changes:
            self.jsonMetadataFieldsChanged.emit(
                tuple(
                    self._TEMPORARY_OVERRIDE_FIELDS.get(
                        str(change["field"]),
                        str(change["field"]),
                    )
                    for change in json_changes
                )
            )
        if json_changes and not temporary_changes:
            self.documentReloadRequested.emit()
        else:
            self.set_document(self.document)
        return True
