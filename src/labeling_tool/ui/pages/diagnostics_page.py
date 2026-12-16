# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Show the current labeling workspace and runtime details for troubleshooting."""

from __future__ import annotations

import importlib.metadata
import math
import platform
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from PySide6 import QtCore, QtGui, QtWidgets

from labeling_tool import __version__
from labeling_tool.app_logging import get_session_log_path
from labeling_tool.ml.model_gate import load_model_manifest
from labeling_tool.ml.model_registry import get_ml_model_path, get_ml_model_paths_by_machine
from labeling_tool.runtime_config import (
    RUNTIME_CONFIG_PATH,
    get_default_labeler_id,
    get_default_log_dir,
    get_runtime_config_load_warnings,
    is_developer_mode,
    is_packaged_runtime,
)
from labeling_tool.services.file_scan_service import summarize_scan_entries
from labeling_tool.services.labeling_logic import get_detection_mode_display_name
from labeling_tool.services.machine_identity import (
    machine_scope_lookup_keys,
    project_reference_from_metadata,
)
from labeling_tool.ui.constants import PAGE_TITLE_STYLE_LARGE

if TYPE_CHECKING:
    from labeling_tool.services.project_service import ProjectInfo
    from labeling_tool.ui.document_loader import MeasurementDocument


class DiagnosticsPage(QtWidgets.QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._data_dir: str | None = None
        self._label_workspace_dir: str | None = None
        self._export_dir: str | None = None
        self._project: ProjectInfo | None = None
        self._file_list: list[str] = []
        self._current_index: int = 0
        self._document: MeasurementDocument | None = None
        self._cache_file: str | None = None
        self._file_status_cache: dict[str, Any] = {}

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)

        header = QtWidgets.QHBoxLayout()
        title = QtWidgets.QLabel("Diagnostics")
        title.setStyleSheet(PAGE_TITLE_STYLE_LARGE)
        header.addWidget(title)
        header.addStretch(1)

        self.refresh_button = QtWidgets.QPushButton("Refresh")
        self.refresh_button.clicked.connect(self.refresh)
        header.addWidget(self.refresh_button)

        self.copy_button = QtWidgets.QPushButton("Copy Report")
        self.copy_button.setToolTip("Copy the report, including local file paths.")
        self.copy_button.clicked.connect(self._copy_to_clipboard)
        header.addWidget(self.copy_button)

        self.open_log_dir_button = QtWidgets.QPushButton("Open Log Folder")
        self.open_log_dir_button.clicked.connect(self._open_log_dir)
        header.addWidget(self.open_log_dir_button)
        layout.addLayout(header)

        self.text = QtWidgets.QPlainTextEdit()
        self.text.setReadOnly(True)
        self.text.setMinimumWidth(0)
        self.text.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)
        self.text.setFont(QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.FixedFont))
        layout.addWidget(self.text, stretch=1)
        self.refresh()

    def set_context(
        self,
        *,
        data_dir: str | None,
        export_dir: str | None,
        file_list: list[str] | None,
        current_index: int,
        document: MeasurementDocument | None,
        cache_file: str | None,
        file_status_cache: dict[str, Any] | None,
        project: ProjectInfo | None = None,
        label_workspace_dir: str | None = None,
    ) -> None:
        """Use the context already resolved by the main window."""

        self._data_dir = data_dir
        self._label_workspace_dir = label_workspace_dir
        self._export_dir = export_dir
        self._project = project
        self._file_list = list(file_list or [])
        self._current_index = current_index
        self._document = document
        self._cache_file = cache_file
        # The file page updates this cache in place when a scan finishes.
        self._file_status_cache = file_status_cache if file_status_cache is not None else {}
        self.refresh()

    def refresh(self) -> None:
        self.text.setPlainText(self._build_report())

    def _copy_to_clipboard(self) -> None:
        QtWidgets.QApplication.clipboard().setText(self.text.toPlainText())

    def _open_log_dir(self) -> None:
        session_log = get_session_log_path()
        path = session_log.parent if session_log else Path(get_default_log_dir())
        path.mkdir(parents=True, exist_ok=True)
        QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(path)))

    def _build_report(self) -> str:
        return "\n\n".join((
            self._build_runtime_section(),
            self._build_paths_section(),
            self._build_dataset_section(),
            self._build_document_section(),
            self._build_model_section(),
            self._build_dependencies_section(),
        ))

    def _build_runtime_section(self) -> str:
        return _section("Runtime", (
            ("App version", __version__),
            ("Platform", platform.platform()),
            ("Python", platform.python_version()),
            ("Python executable", sys.executable),
            ("Qt", QtCore.qVersion()),
            ("Launch type", "Packaged app" if is_packaged_runtime() else "Python environment"),
            ("Developer mode", "On" if is_developer_mode() else "Off"),
        ))

    def _build_paths_section(self) -> str:
        session_log = get_session_log_path()
        fields = [
            ("Active project", self._project.display_name if self._project else "None selected"),
            ("Measurement root", self._data_dir or "-"),
            ("Label workspace", self._label_workspace_dir or "-"),
            ("Project annotations", self._export_dir or "-"),
            ("Scan cache", self._cache_file or "-"),
            ("Runtime settings", str(RUNTIME_CONFIG_PATH)),
            ("Session log", str(session_log) if session_log else "-"),
            ("Log folder", str(session_log.parent) if session_log else get_default_log_dir()),
        ]
        for warning in get_runtime_config_load_warnings():
            fields.append(("Settings warning", warning))
        return _section("Project and Storage", fields)

    def _build_dataset_section(self) -> str:
        summary = summarize_scan_entries(self._file_list, self._file_status_cache)
        total = len(self._file_list)
        scanned = summary["scanned_count"]
        ready = summary["valid_count"]
        short = summary["short_count"]
        errors = summary["error_count"]
        other = scanned - ready - short - errors
        position = "-"
        if self._document is not None and 0 <= self._current_index < total:
            position = f"{self._current_index + 1} of {total}"
        return _section("Project Files", (
            ("Discovered files", str(total)),
            ("Loaded position", position),
            ("Cached scans", f"{scanned} of {total}"),
            ("Cached scan results", f"{ready} valid, {short} too short, {errors} errors, {other} need review"),
        ))

    def _build_document_section(self) -> str:
        document = self._document
        if document is None:
            return "Current Measurement\n-------------------\nNo measurement loaded."

        metadata = document.metadata
        batch_plan = document.batch_plan
        axes = ", ".join(
            axis.upper() for axis in ("x", "y", "z")
            if getattr(document, f"signal_{axis}", None) is not None
        )
        batch_source = batch_plan.get("source")
        angle_basis = {
            "encoder": "Measured spindle angle (encoder)",
            "reconstructed_rpm": "Reconstructed from nominal RPM",
            "rpm_fallback": "No usable angle",
        }.get(batch_source, batch_source or "-")
        fields = [
            ("File", document.file_path),
            ("Format", Path(document.file_path).suffix.lstrip(".").upper() or "-"),
            ("Machine folder", metadata.get("machine") or "-"),
            ("Signal axes", axes or "-"),
            ("Samples", str(len(document.signal_x))),
            ("Duration", _quantity(document.total_duration_s, "s")),
            ("Sample rate", _quantity(document.fs, "Hz", metadata.get("fs_source"))),
            ("Nominal RPM", _quantity(document.rpm, "rpm", metadata.get("rpm_source"))),
            ("Tool teeth", _quantity(document.num_teeth, "", metadata.get("teeth_source"), decimals=0)),
            ("Batch angle basis", angle_basis),
            ("Batches", str(len(batch_plan.get("batch_ranges", ())))),
        ]
        warning = document.load_warning
        if warning:
            fields.append(("Load warning", warning.get("title") or "Measurement load warning"))
            if message := warning.get("message"):
                fields.append(("Details", message))
        return _section("Current Measurement", fields)

    def _build_model_section(self) -> str:
        document = self._document
        fields = [
            ("Labeler ID", get_default_labeler_id() or "Not set"),
            ("Prelabel on open", get_detection_mode_display_name()),
        ]
        if document is not None:
            origin = document.current_label_origin
            fields.extend((
                ("Current label source", origin.get("display_name") or "-"),
                ("Annotation path", document.label_json_path or "-"),
                ("Unsaved edits", "Yes" if document.dirty else "No"),
                ("Label source model", origin.get("auto_model_id") or document.auto_model_id or "-"),
            ))
            metadata = document.metadata
            configured = get_ml_model_paths_by_machine()
            scopes = machine_scope_lookup_keys(
                project_reference_from_metadata(metadata),
                metadata.get("machine"),
            )
            machine_path = next((configured[key] for key in scopes if key in configured), None)
            fields.append(("Machine model file", _model_file_status(machine_path)))

        # Report file availability and approvals without opening any model bundle.
        fields.extend((
            ("Global model file", _model_file_status(get_ml_model_path())),
            ("Approved model entries", str(len(load_model_manifest()))),
        ))
        return _section("Labels and ML", fields)

    def _build_dependencies_section(self) -> str:
        packages = ("PySide6", "pyqtgraph", "PyOpenGL", "numpy", "scipy", "pandas", "scikit-learn")
        fields = []
        for package in packages:
            try:
                version = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:
                version = "Unavailable"
            fields.append((package, version))
        return _section("Dependencies", fields)


def _section(title: str, fields: Iterable[tuple[str, str]]) -> str:
    """Format the copyable report consistently across sections."""

    lines = [title, "-" * len(title)]
    lines.extend(f"{label + ':':23} {value}" for label, value in fields)
    return "\n".join(lines)


def _quantity(value, unit: str, source: str | None = None, *, decimals: int = 3) -> str:
    """Format an optional measurement value with its metadata source."""

    try:
        number = float(value)
    except (TypeError, ValueError):
        return "-"
    if not math.isfinite(number):
        return "-"
    result = f"{number:.{decimals}f}"
    if unit:
        result += f" {unit}"
    if source:
        result += f" ({source})"
    return result


def _model_file_status(path: str | None) -> str:
    if not path:
        return "Not configured"
    state = "present" if Path(path).is_file() else "missing"
    return f"{path} ({state})"
