# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Files page for the native Qt UI."""

from __future__ import annotations

import math
import os
import subprocess
import sys
from statistics import median

from PySide6 import QtCore, QtGui, QtWidgets

from labeling_tool.io.annotation_json import (
    MANUAL_FILE_TAGS,
    load_file_tags_from_annotation_json,
    load_label_comment_from_annotation_json,
    normalize_file_tags,
    update_file_tags_in_annotation_json,
)
from labeling_tool.io.label_io import find_label_json_paths_for_measurement
from labeling_tool.io.annotation_json import compute_file_sha256
from labeling_tool.io.data_exchange_json import (
    DataExchangeValidationError,
    default_label_bundle_filename,
    read_label_bundle,
    write_label_bundle,
)
from labeling_tool.io.label_bundle_io import (
    build_bundle_from_preflight,
    commit_label_bundle_import,
    plan_label_bundle_import,
    preflight_label_bundle_export,
)
from labeling_tool.runtime_config import (
    get_default_labeler_id,
    get_runtime_value,
    is_show_valid_files_only_enabled,
    set_runtime_value,
)
from labeling_tool.services.file_scan_service import (
    get_cached_metadata,
    get_cached_machine,
    get_rpm_trend_symbol,
    get_sampling_observability_for_scan_entry,
    duplicate_hashes,
    get_scan_cache_entry,
    get_scan_source_sha256,
    is_scan_entry_too_short,
    summarize_scan_entries,
)
from labeling_tool.services.file_similarity_service import (
    FileCompatibilityResult,
    build_file_condition_signature,
    compare_file_conditions,
)
from labeling_tool.services.labeling_logic import (
    get_detection_mode,
    get_detection_mode_display_name,
    list_detection_mode_options,
)
from labeling_tool.services.label_source_engine import (
    LABEL_AGREEMENT_STABILITY_SCOPE_ALL,
    LABEL_AGREEMENT_STABILITY_SCOPE_ENGAGED_BOTH,
    LABEL_AGREEMENT_TRACK_BOTH,
    LABEL_AGREEMENT_TRACK_PROCESS,
    LABEL_AGREEMENT_TRACK_STABILITY,
    LABEL_AGREEMENT_TRANSITION_AS_IS,
    LABEL_AGREEMENT_TRANSITION_CHATTER,
    LABEL_AGREEMENT_TRANSITION_EXCLUDE,
    LABEL_AGREEMENT_TRANSITION_STABLE,
    SAVED_LABEL_SOURCE_ID,
    find_label_source_path_for_file,
    get_file_label_source_agreement,
    get_file_label_source_stats,
    get_label_presence_source_display_name,
    list_label_presence_sources,
    list_saved_labeler_ids_for_files,
    normalize_label_agreement_stability_scope,
    normalize_label_agreement_track,
    normalize_label_agreement_transition_mode,
)
from labeling_tool.label_schema import (
    LABEL_METRIC_TRACKS,
    label_metric_display_name,
    label_metric_key,
    label_metric_options,
    label_metric_track_display_name,
    legacy_label_metric_key_for_track_label,
)
from labeling_tool.ui.styles import apply_warning_item_style


ROW_MARKER_COLUMN_INDEX = 0
ROW_MARKER_COLUMN_PADDING_PX = 24
DURATION_COLUMN_INDEX = 3
LABEL_COLUMN_INDEX = 4
STATUS_COLUMN_INDEX = 5
BATCHES_COLUMN_INDEX = 6
TAGS_COLUMN_INDEX = 7
COMMENT_COLUMN_INDEX = 8
RPM_COLUMN_INDEX = 9
RPM_NOMINAL_COLUMN_INDEX = 10
AVG_CONF_COLUMN_INDEX = 11
LABEL_SHARE_COLUMN_INDEX = 12
LABEL_CONF_COLUMN_INDEX = 13
LABEL_AGREEMENT_COLUMN_INDEX = 14
# Backward-compatible alias for integrations/tests that imported the old name.
LABEL_DISAGREEMENT_COLUMN_INDEX = LABEL_AGREEMENT_COLUMN_INDEX
BASIC_COLUMN_INDICES = {
    ROW_MARKER_COLUMN_INDEX,
    1,
    2,
    DURATION_COLUMN_INDEX,
    LABEL_COLUMN_INDEX,
}
OPTIONAL_COLUMN_DEFAULT_VISIBILITY = {
    STATUS_COLUMN_INDEX: True,
    BATCHES_COLUMN_INDEX: False,
    TAGS_COLUMN_INDEX: True,
    COMMENT_COLUMN_INDEX: False,
    RPM_COLUMN_INDEX: False,
    RPM_NOMINAL_COLUMN_INDEX: False,
    AVG_CONF_COLUMN_INDEX: False,
    LABEL_SHARE_COLUMN_INDEX: False,
    LABEL_AGREEMENT_COLUMN_INDEX: False,
}
FILES_PAGE_COLUMN_VISIBILITY_CONFIG_KEY = "files_page_column_visibility"
OPTIONAL_COLUMN_SETTING_KEYS = {
    STATUS_COLUMN_INDEX: "status",
    BATCHES_COLUMN_INDEX: "batches",
    TAGS_COLUMN_INDEX: "tags",
    COMMENT_COLUMN_INDEX: "comment",
    RPM_COLUMN_INDEX: "rpm_change",
    RPM_NOMINAL_COLUMN_INDEX: "nominal_rpm_change",
    AVG_CONF_COLUMN_INDEX: "average_confidence",
    LABEL_SHARE_COLUMN_INDEX: "class_distribution",
    LABEL_AGREEMENT_COLUMN_INDEX: "label_agreement",
}
INITIAL_COLUMN_FIT_SAFETY_PX = 4
METRIC_CONTEXT_COLUMNS = (
    AVG_CONF_COLUMN_INDEX,
    LABEL_SHARE_COLUMN_INDEX,
)

LABEL_AGREEMENT_TRACK_OPTIONS = (
    (LABEL_AGREEMENT_TRACK_PROCESS, "Process"),
    (LABEL_AGREEMENT_TRACK_STABILITY, "Stability"),
    (LABEL_AGREEMENT_TRACK_BOTH, "Both"),
)
LABEL_AGREEMENT_STABILITY_SCOPE_OPTIONS = (
    (
        LABEL_AGREEMENT_STABILITY_SCOPE_ENGAGED_BOTH,
        "Tool Engagement in Both Sources",
    ),
    (LABEL_AGREEMENT_STABILITY_SCOPE_ALL, "Whole File Including N/A"),
)
LABEL_AGREEMENT_TRANSITION_OPTIONS = (
    (LABEL_AGREEMENT_TRANSITION_AS_IS, "As Transition"),
    (LABEL_AGREEMENT_TRANSITION_STABLE, "Treat as Stable"),
    (LABEL_AGREEMENT_TRANSITION_CHATTER, "Treat as Chatter"),
    (LABEL_AGREEMENT_TRANSITION_EXCLUDE, "Exclude from Stability"),
)

FILE_SET_ALL = "all"
FILE_SET_SIMILAR = "similar"
FILE_SET_SIMILAR_LABELED = "similar_labeled"
FILE_SET_REFERENCES = "references"
FILE_SET_MODES = (
    FILE_SET_ALL,
    FILE_SET_SIMILAR,
    FILE_SET_SIMILAR_LABELED,
    FILE_SET_REFERENCES,
)


def _format_sampling_count_for_markdown(value: float | None) -> str:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return "-"
    return f"{numeric:.2f}" if math.isfinite(numeric) and numeric > 0 else "-"


def _format_sampling_frequency_for_markdown(value_hz: float | None) -> str:
    try:
        numeric = float(value_hz)
    except (TypeError, ValueError):
        return "-"
    if not math.isfinite(numeric) or numeric <= 0:
        return "-"
    if numeric >= 1000.0:
        return f"{numeric / 1000.0:.2f} kHz"
    return f"{numeric:.1f} Hz"


class NumericTableWidgetItem(QtWidgets.QTableWidgetItem):
    """
    Specialized item that interprets strings as floats for sorting.
    Used for numeric columns that are displayed as text, such as duration.
    __lt__ is a magic method that lets you change the behavior of the < operator.
    """
    def __init__(self, text: str, sort_value: float | None = None):
        super().__init__(text)
        self._sort_value = sort_value

    @staticmethod
    def _numeric_sort_key(item) -> tuple[bool, float]:
        if isinstance(item, NumericTableWidgetItem) and item._sort_value is not None:
            return (False, float(item._sort_value))

        text_getter = getattr(item, "text", None)
        text = text_getter() if callable(text_getter) else ""
        text = str(text or "").strip()
        if text in {"", "-", "–", "?"}:
            return (True, 0.0)
        try:
            return (False, float(text))
        except (TypeError, ValueError):
            return (True, 0.0)

    def __lt__(self, other):
        self_key = self._numeric_sort_key(self)
        other_key = self._numeric_sort_key(other)
        return self_key < other_key


class _CollapsibleStatisticsSection(QtWidgets.QWidget):
    """Small Qt-native disclosure section used by the file statistics side panel."""

    def __init__(self, title: str, *, expanded: bool = True, parent=None):
        super().__init__(parent)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 2, 0, 2)
        layout.setSpacing(4)

        self.toggle_button = QtWidgets.QToolButton()
        self.toggle_button.setText(str(title or "Section"))
        self.toggle_button.setCheckable(True)
        self.toggle_button.setChecked(bool(expanded))
        self.toggle_button.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon)
        self.toggle_button.setArrowType(
            QtCore.Qt.DownArrow if expanded else QtCore.Qt.RightArrow
        )
        self.toggle_button.setStyleSheet(
            "QToolButton {"
            "border: none;"
            "font-size: 13px;"
            "font-weight: 700;"
            "padding: 4px 0;"
            "text-align: left;"
            "}"
        )
        self.toggle_button.toggled.connect(self._set_expanded)
        layout.addWidget(self.toggle_button)

        self.content_widget = QtWidgets.QWidget()
        self.content_layout = QtWidgets.QVBoxLayout(self.content_widget)
        self.content_layout.setContentsMargins(18, 0, 0, 8)
        self.content_layout.setSpacing(5)
        self.content_widget.setVisible(bool(expanded))
        layout.addWidget(self.content_widget)

    def _set_expanded(self, expanded: bool) -> None:
        self.toggle_button.setArrowType(
            QtCore.Qt.DownArrow if expanded else QtCore.Qt.RightArrow
        )
        self.content_widget.setVisible(bool(expanded))


class FilesStatisticsView(QtWidgets.QWidget):
    """Qt-native side panel for Files page statistics."""

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        self.scroll_area = QtWidgets.QScrollArea()
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setFrameShape(QtWidgets.QFrame.NoFrame)
        self.scroll_widget = QtWidgets.QWidget()
        self.scroll_layout = QtWidgets.QVBoxLayout(self.scroll_widget)
        self.scroll_layout.setContentsMargins(10, 8, 10, 12)
        self.scroll_layout.setSpacing(10)
        self.scroll_area.setWidget(self.scroll_widget)
        layout.addWidget(self.scroll_area, stretch=1)
        self.set_markdown("No file statistics available.")

    def set_markdown(self, markdown: str) -> None:
        self.set_sections(self.sections_from_markdown(markdown))

    def set_sections(self, categories: list[dict]) -> None:
        self._clear_layout(self.scroll_layout)
        if not categories:
            self._add_plain_label(self.scroll_layout, "No file statistics available.")
            self.scroll_layout.addStretch(1)
            return
        for category in categories:
            title = str(category.get("title") or "").strip()
            if title:
                heading = QtWidgets.QLabel(title)
                heading.setStyleSheet("font-size: 19px; font-weight: 800; margin-top: 4px;")
                heading.setWordWrap(True)
                self.scroll_layout.addWidget(heading)
            for section in category.get("sections", []):
                section_widget = _CollapsibleStatisticsSection(
                    str(section.get("title") or "Section"),
                    expanded=bool(section.get("expanded", True)),
                )
                self._add_content_lines(
                    section_widget.content_layout,
                    [str(line) for line in section.get("lines", [])],
                )
                self.scroll_layout.addWidget(section_widget)
        self.scroll_layout.addStretch(1)

    @classmethod
    def sections_from_markdown(cls, markdown: str) -> list[dict]:
        text = str(markdown or "").strip()
        if not text:
            return []
        parts = cls._split_markdown_parts(text)
        categories: list[dict] = []
        selected_lines = parts[0] if parts else []
        selected_is_file_set = any(
            line.strip() == "# Selected File Set" for line in selected_lines[:3]
        )
        selected_sections = (
            cls._file_set_sections_from_lines(selected_lines)
            if selected_is_file_set
            else cls._selected_sections_from_lines(selected_lines)
        )
        if selected_sections:
            categories.append(
                {
                    "title": "Selected File Set" if selected_is_file_set else "Selected File",
                    "sections": selected_sections,
                }
            )
        visible_lines = parts[1] if len(parts) > 1 else []
        visible_sections = cls._file_set_sections_from_lines(visible_lines)
        if visible_sections:
            categories.append({"title": "Visible File Set", "sections": visible_sections})
        if not categories:
            categories.append(
                {
                    "title": "",
                    "sections": [
                        {
                            "title": "Statistics",
                            "expanded": True,
                            "lines": [line for line in text.splitlines() if line.strip()],
                        }
                    ],
                }
            )
        return categories

    @staticmethod
    def _split_markdown_parts(text: str) -> list[list[str]]:
        parts: list[list[str]] = [[]]
        for raw_line in text.splitlines():
            line = raw_line.rstrip()
            if line.strip() == "---":
                parts.append([])
                continue
            parts[-1].append(line)
        return parts

    @classmethod
    def _selected_sections_from_lines(cls, lines: list[str]) -> list[dict]:
        sections: list[dict] = []
        current_title: str | None = None
        current_lines: list[str] = []

        def flush() -> None:
            nonlocal current_title, current_lines
            if current_title is None:
                return
            title = current_title
            sections.append(
                {
                    "title": title,
                    "expanded": title != "Misc",
                    "lines": cls._trim_empty(current_lines),
                }
            )
            current_title = None
            current_lines = []

        for line in lines:
            stripped = line.strip()
            if stripped.startswith("# ") and not stripped.startswith("## "):
                flush()
                current_title = stripped[2:].strip() or "Section"
                current_lines = []
            else:
                current_lines.append(line)
        flush()
        if sections:
            return sections
        fallback = cls._trim_empty(lines)
        return [{"title": "Summary", "expanded": True, "lines": fallback}] if fallback else []

    @classmethod
    def _file_set_sections_from_lines(cls, lines: list[str]) -> list[dict]:
        cleaned = list(lines)
        while cleaned and not cleaned[0].strip():
            cleaned.pop(0)
        if cleaned and cleaned[0].strip() in {"# Visible File Set", "# Selected File Set"}:
            cleaned.pop(0)
        sections: list[dict] = []
        summary_lines: list[str] = []
        current_title: str | None = None
        current_lines: list[str] = []

        def flush_current() -> None:
            nonlocal current_title, current_lines
            if current_title is None:
                return
            sections.append(
                {
                    "title": current_title,
                    "expanded": current_title in {"Summary", "Label Statistics"},
                    "lines": cls._trim_empty(current_lines),
                }
            )
            current_title = None
            current_lines = []

        for line in cleaned:
            stripped = line.strip()
            if stripped.startswith("## "):
                if current_title is None and summary_lines:
                    sections.append(
                        {
                            "title": "Summary",
                            "expanded": True,
                            "lines": cls._trim_empty(summary_lines),
                        }
                    )
                    summary_lines = []
                flush_current()
                current_title = stripped[3:].strip() or "Section"
                current_lines = []
            elif current_title is None:
                summary_lines.append(line)
            else:
                current_lines.append(line)
        if current_title is None and summary_lines:
            sections.append(
                {
                    "title": "Summary",
                    "expanded": True,
                    "lines": cls._trim_empty(summary_lines),
                }
            )
        flush_current()
        return [section for section in sections if section.get("lines")]

    @staticmethod
    def _trim_empty(lines: list[str]) -> list[str]:
        cleaned = list(lines)
        while cleaned and not cleaned[0].strip():
            cleaned.pop(0)
        while cleaned and not cleaned[-1].strip():
            cleaned.pop()
        return cleaned

    @classmethod
    def _add_content_lines(cls, layout: QtWidgets.QVBoxLayout, lines: list[str]) -> None:
        previous_blank = False
        for raw_line in lines:
            line = str(raw_line or "").strip()
            if not line:
                if not previous_blank:
                    layout.addSpacing(4)
                previous_blank = True
                continue
            previous_blank = False
            if line.startswith("### "):
                cls._add_plain_label(
                    layout,
                    cls._clean_display_text(line[4:]),
                    style="font-size: 12px; font-weight: 700; margin-top: 4px;",
                )
            elif line.startswith("## "):
                cls._add_plain_label(
                    layout,
                    cls._clean_display_text(line[3:]),
                    style="font-size: 13px; font-weight: 700; margin-top: 4px;",
                )
            elif line.startswith("- "):
                cls._add_plain_label(
                    layout,
                    "\u2022 " + cls._clean_display_text(line[2:]),
                    left_margin=12,
                )
            else:
                cls._add_plain_label(layout, cls._clean_display_text(line))

    @staticmethod
    def _clean_display_text(text: str) -> str:
        return str(text or "").replace("`", "").strip()

    @staticmethod
    def _add_plain_label(
        layout: QtWidgets.QVBoxLayout,
        text: str,
        *,
        style: str = "",
        left_margin: int = 0,
    ) -> None:
        label = QtWidgets.QLabel(str(text or ""))
        label.setTextFormat(QtCore.Qt.PlainText)
        label.setWordWrap(True)
        label.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        if style:
            label.setStyleSheet(style)
        if left_margin:
            wrapper = QtWidgets.QWidget()
            wrapper_layout = QtWidgets.QVBoxLayout(wrapper)
            wrapper_layout.setContentsMargins(left_margin, 0, 0, 0)
            wrapper_layout.setSpacing(0)
            wrapper_layout.addWidget(label)
            layout.addWidget(wrapper)
            return
        layout.addWidget(label)

    @classmethod
    def _clear_layout(cls, layout: QtWidgets.QLayout) -> None:
        while layout.count():
            item = layout.takeAt(0)
            child = item.widget()
            child_layout = item.layout()
            if child is not None:
                child.deleteLater()
            elif child_layout is not None:
                cls._clear_layout(child_layout)


class FilesPage(QtWidgets.QWidget):
    fileActivated = QtCore.Signal(int)
    scanRequested = QtCore.Signal()
    precomputeMlRequested = QtCore.Signal()
    autoLabelModeChangeRequested = QtCore.Signal(str)
    visibleFileSetChanged = QtCore.Signal()
    statusMessage = QtCore.Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.file_list = []
        self.current_index = 0
        self._metadata_cache = {}
        self._machine_cache = {}
        self._label_stats_cache = {}
        self._file_annotation_meta_cache = {}
        self._label_source_path_cache = {}
        self._file_label_source_stats_cache = {}
        self._file_label_agreement_cache = {}
        self._saved_labeler_ids_cache: tuple[str, ...] | None = None
        self._file_status_cache = {}
        self._source_sha256_cache: dict[str, str] = {}
        self._export_dir = None
        self._data_dir = ""
        self._label_presence_source_id = SAVED_LABEL_SOURCE_ID
        self._visible_entries: list[tuple[int, str, str, dict | None]] = []
        self._auto_label_mode = get_detection_mode()
        self._show_valid_files_only = is_show_valid_files_only_enabled()
        self._metric_track = LABEL_METRIC_TRACKS[0]
        self._avg_conf_metric_mode = "overall"
        self._agreement_source_a_id: str | None = None
        self._agreement_source_b_id: str | None = None
        self._agreement_track = LABEL_AGREEMENT_TRACK_BOTH
        self._agreement_stability_scope = LABEL_AGREEMENT_STABILITY_SCOPE_ENGAGED_BOTH
        self._agreement_transition_mode = LABEL_AGREEMENT_TRANSITION_AS_IS
        self._metric_filter_widgets: tuple[QtWidgets.QWidget, ...] = ()
        self._optional_column_visibility = self._load_optional_column_visibility()
        self._auto_sized_columns: set[int] = set()
        self._initial_column_fit_complete = False
        self._initial_column_fit_pending = False
        self._file_set_mode = FILE_SET_ALL
        self._similarity_anchor_path: str | None = None
        self._compatibility_by_index: dict[int, FileCompatibilityResult] = {}
        self._shortcuts: list[QtGui.QShortcut] = []
        self._build_ui()
        self._install_shortcuts()

    def _build_ui(self) -> None:
        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(8)

        filter_row = QtWidgets.QHBoxLayout()
        filter_row.addWidget(QtWidgets.QLabel("Filter"))
        self.search_edit = QtWidgets.QLineEdit()
        self.search_edit.setPlaceholderText("Filter filename ...")
        self.search_edit.textChanged.connect(self.refresh)
        filter_row.addWidget(self.search_edit, stretch=2)

        filter_row.addWidget(QtWidgets.QLabel("Machine"))
        self.machine_combo = QtWidgets.QComboBox()
        self.machine_combo.currentTextChanged.connect(self.refresh)
        filter_row.addWidget(self.machine_combo)

        filter_row.addWidget(QtWidgets.QLabel("Auto Prelabeling"))
        self.auto_label_mode_combo = QtWidgets.QComboBox()
        for mode, display_name in list_detection_mode_options():
            self.auto_label_mode_combo.addItem(display_name, mode)
        self.auto_label_mode_combo.currentIndexChanged.connect(self._on_auto_label_mode_changed)
        filter_row.addWidget(self.auto_label_mode_combo)

        self.scan_button = QtWidgets.QPushButton("Scan Files")
        self.scan_button.setToolTip(
            "Scan all measurement files for metadata, batch count, RPM checks, and saved-label statistics."
        )
        self.scan_button.clicked.connect(self.scanRequested.emit)
        filter_row.addWidget(self.scan_button)

        self.precompute_ml_button = QtWidgets.QPushButton("Precompute ML labels")
        self.precompute_ml_button.setToolTip(
            "Run ML inference once for the files currently shown (filter first to "
            "target specific files) and cache the extracted features, so opening "
            "them and re-decoding become fast. The model bundle and the saved "
            "labels are not changed."
        )
        self.precompute_ml_button.clicked.connect(self.precomputeMlRequested.emit)
        filter_row.addWidget(self.precompute_ml_button)

        # A menu-bearing QPushButton is rendered by the active platform style
        # (macOS, Windows, and Linux). QToolButton is intended for toolbars and
        # appears flat/non-native in this ordinary form row on macOS.
        self.data_exchange_button = QtWidgets.QPushButton("Data Exchange")
        self.data_exchange_menu = QtWidgets.QMenu(self.data_exchange_button)
        self.export_selected_labels_action = self.data_exchange_menu.addAction(
            "Export Selected Labels…"
        )
        self.export_selected_labels_action.triggered.connect(
            self._export_selected_labels
        )
        self.import_label_bundle_action = self.data_exchange_menu.addAction(
            "Import Label Bundle…"
        )
        self.import_label_bundle_action.triggered.connect(self._import_label_bundle)
        self.data_exchange_button.setMenu(self.data_exchange_menu)
        filter_row.addWidget(self.data_exchange_button)

        self.refresh_button = QtWidgets.QPushButton("Refresh")
        self.refresh_button.setToolTip("Refresh this file list and clear cached label-source metadata.")
        self.refresh_button.clicked.connect(self._refresh_from_button)
        filter_row.addWidget(self.refresh_button)

        self.statistics_button = QtWidgets.QPushButton("Statistics")
        self.statistics_button.clicked.connect(self._show_visible_statistics)
        self.statistics_button.setToolTip("Show file-page statistics in the side panel (shortcut: I).")
        filter_row.addWidget(self.statistics_button)

        self.open_button = QtWidgets.QPushButton("Open File")
        self.open_button.clicked.connect(self._emit_open_selected)
        filter_row.addWidget(self.open_button)
        root.addLayout(filter_row)

        self.metric_context_controls = QtWidgets.QWidget()
        self.metric_context_controls.hide()
        metric_row = QtWidgets.QHBoxLayout(self.metric_context_controls)
        metric_row.setContentsMargins(0, 0, 0, 0)
        metric_row.addWidget(QtWidgets.QLabel("Label Metrics For"))
        self.label_metric_track_combo = QtWidgets.QComboBox()
        for track in LABEL_METRIC_TRACKS:
            self.label_metric_track_combo.addItem(label_metric_track_display_name(track), track)
        self.label_metric_track_combo.currentIndexChanged.connect(self._on_metric_track_changed)
        self.label_metric_track_combo.setToolTip(
            "Chooses whether label share and label-specific confidence refer to process or stability labels."
        )
        metric_row.addWidget(self.label_metric_track_combo)

        self.label_metric_label_combo = QtWidgets.QComboBox()
        self._populate_metric_label_combo()
        self.label_metric_label_combo.currentIndexChanged.connect(self._on_metric_label_changed)
        self.label_metric_label_combo.setToolTip(
            "Determines which label the share and label-specific average confidence refer to."
        )
        metric_row.addWidget(self.label_metric_label_combo)

        self.labeled_only_checkbox = QtWidgets.QCheckBox("Only files with selected label source")
        self.labeled_only_checkbox.toggled.connect(self.refresh)
        metric_row.addWidget(self.labeled_only_checkbox)
        metric_row.addStretch(1)
        root.addWidget(self.metric_context_controls)

        tag_filter_row = QtWidgets.QHBoxLayout()
        tag_filter_row.addWidget(QtWidgets.QLabel("Tags"))
        self.tag_filter_combo = QtWidgets.QComboBox()
        self.tag_filter_combo.setToolTip(
            "Filters by computed file tags from scan/label metadata or by manual file tags stored in the annotation JSON."
        )
        self.tag_filter_combo.addItem("All tags", "")
        self.tag_filter_combo.addItem("No tags", "special:untagged")
        for tag in ("valid", "short", "has labels", "has comment", "duplicate"):
            self.tag_filter_combo.addItem(f"Computed: {tag.title()}", f"computed:{tag}")
        for tag in MANUAL_FILE_TAGS:
            display_name = "Reference File" if tag == "reference" else tag.title()
            self.tag_filter_combo.addItem(f"Manual: {display_name}", f"manual:{tag}")
        self.tag_filter_combo.currentIndexChanged.connect(self.refresh)
        tag_filter_row.addWidget(self.tag_filter_combo)

        tag_filter_row.addStretch(1)
        root.addLayout(tag_filter_row)

        (
            avg_conf_widget,
            self.avg_conf_filter_checkbox,
            self.avg_conf_min_spin,
            self.avg_conf_max_spin,
        ) = self._create_range_filter(
            "Avg. Confidence",
            minimum=0.0,
            maximum=1.0,
            step=0.05,
            decimals=3,
        )
        (
            share_widget,
            self.label_share_filter_checkbox,
            self.label_share_min_spin,
            self.label_share_max_spin,
        ) = self._create_range_filter(
            "Class Distribution",
            minimum=0.0,
            maximum=100.0,
            step=1.0,
            decimals=1,
        )
        (
            label_conf_widget,
            self.label_conf_filter_checkbox,
            self.label_conf_min_spin,
            self.label_conf_max_spin,
        ) = self._create_range_filter(
            "Class Avg. Confidence",
            minimum=0.0,
            maximum=1.0,
            step=0.05,
            decimals=3,
        )
        self._metric_filter_widgets = (avg_conf_widget, share_widget, label_conf_widget)

        self.summary_label = QtWidgets.QLabel("No scan yet.")
        root.addWidget(self.summary_label)

        self.table = QtWidgets.QTableWidget(0, 15)
        self.table.setHorizontalHeaderLabels(
            [
                "#",
                "File",
                "Machine",
                "Duration / s",
                "",
                "Status",
                "Batches",
                "Tags",
                "Comment",
                "ΔRPM",
                "ΔNominal RPM",
                "Avg. Conf.",
                "Class Distribution",
                "",
                "Label agreement",
            ]
        )
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.setAlternatingRowColors(True)
        self.table.setHorizontalScrollMode(QtWidgets.QAbstractItemView.ScrollPerPixel)

        # Sorting is enabled after the table has been populated in refresh().
        self.table.setSortingEnabled(False) # Pause sorting for faster data import in refresh().
        self.table.horizontalHeader().setSortIndicator(1, QtCore.Qt.AscendingOrder) # Sort filenames ascending by default.

        self.table.verticalHeader().setVisible(False)
        header = self.table.horizontalHeader()
        # Keep every section interactive so users can resize any visible column.
        # Stretch sections are controlled by Qt and ignore mouse-drag resizing.
        header.setStretchLastSection(False)
        header.setSectionResizeMode(QtWidgets.QHeaderView.Interactive)
        header.setContextMenuPolicy(QtCore.Qt.CustomContextMenu)
        header.customContextMenuRequested.connect(self._show_header_context_menu)
        self.table.model().layoutChanged.connect(self._queue_update_row_marker_column)
        self.table.setContextMenuPolicy(QtCore.Qt.CustomContextMenu)
        self.table.customContextMenuRequested.connect(self._show_file_context_menu)
        self.table.itemSelectionChanged.connect(self._update_details)
        self.table.itemDoubleClicked.connect(lambda _item: self._emit_open_selected_queued())
        root.addWidget(self.table, stretch=3)
        self._update_label_column_header()
        self._update_metric_column_headers()

        self.set_auto_label_mode(self._auto_label_mode)
        self._apply_column_visibility()

    def _install_shortcuts(self) -> None:
        shortcut = QtGui.QShortcut(QtGui.QKeySequence("I"), self)
        shortcut.setContext(QtCore.Qt.WidgetWithChildrenShortcut)
        shortcut.activated.connect(self._toggle_visible_statistics)
        self._shortcuts.append(shortcut)

        select_all_shortcut = QtGui.QShortcut(QtGui.QKeySequence.SelectAll, self.table)
        select_all_shortcut.setContext(QtCore.Qt.WidgetWithChildrenShortcut)
        select_all_shortcut.activated.connect(self.table.selectAll)
        self._shortcuts.append(select_all_shortcut)

    def _create_range_filter(
        self,
        title: str,
        *,
        minimum: float,
        maximum: float,
        step: float,
        decimals: int,
    ) -> tuple[QtWidgets.QWidget, QtWidgets.QCheckBox, QtWidgets.QDoubleSpinBox, QtWidgets.QDoubleSpinBox]:
        widget = QtWidgets.QFrame()
        widget.setFrameShape(QtWidgets.QFrame.StyledPanel)
        layout = QtWidgets.QHBoxLayout(widget)
        layout.setContentsMargins(6, 4, 6, 4)
        layout.setSpacing(6)

        checkbox = QtWidgets.QCheckBox(title)
        checkbox.setToolTip("Enables a value-range filter.")
        layout.addWidget(checkbox)

        layout.addWidget(QtWidgets.QLabel("min"))
        min_spin = QtWidgets.QDoubleSpinBox()
        min_spin.setDecimals(decimals)
        min_spin.setRange(minimum, maximum)
        min_spin.setSingleStep(step)
        min_spin.setValue(minimum)
        min_spin.setButtonSymbols(QtWidgets.QAbstractSpinBox.NoButtons)
        min_spin.setMaximumWidth(84)
        layout.addWidget(min_spin)

        layout.addWidget(QtWidgets.QLabel("max"))
        max_spin = QtWidgets.QDoubleSpinBox()
        max_spin.setDecimals(decimals)
        max_spin.setRange(minimum, maximum)
        max_spin.setSingleStep(step)
        max_spin.setValue(maximum)
        max_spin.setButtonSymbols(QtWidgets.QAbstractSpinBox.NoButtons)
        max_spin.setMaximumWidth(84)
        layout.addWidget(max_spin)

        def _sync_enabled_state(enabled: bool) -> None:
            min_spin.setEnabled(enabled)
            max_spin.setEnabled(enabled)

        def _clamp_min_to_max(value: float) -> None:
            if value > max_spin.value():
                max_spin.setValue(value)

        def _clamp_max_to_min(value: float) -> None:
            if value < min_spin.value():
                min_spin.setValue(value)

        checkbox.toggled.connect(_sync_enabled_state)
        checkbox.toggled.connect(self.refresh)
        min_spin.valueChanged.connect(_clamp_min_to_max)
        max_spin.valueChanged.connect(_clamp_max_to_min)
        min_spin.valueChanged.connect(self.refresh)
        max_spin.valueChanged.connect(self.refresh)
        _sync_enabled_state(False)
        return widget, checkbox, min_spin, max_spin

    def set_context(
        self,
        *,
        file_list: list[str],
        current_index: int,
        metadata_cache: dict,
        machine_cache: dict,
        label_stats_cache: dict,
        file_status_cache: dict,
        export_dir: str | None,
        data_dir: str | None = None,
    ) -> None:
        previous_paths = {os.path.abspath(path) for path in self.file_list}
        next_paths = {os.path.abspath(path) for path in file_list}
        previous_export_dir = (
            os.path.abspath(str(self._export_dir)) if self._export_dir else ""
        )
        next_export_dir = os.path.abspath(str(export_dir)) if export_dir else ""
        previous_data_dir = (
            os.path.abspath(str(self._data_dir)) if self._data_dir else ""
        )
        next_data_dir = os.path.abspath(str(data_dir)) if data_dir else ""
        label_context_changed = (
            previous_paths != next_paths
            or previous_export_dir != next_export_dir
            or previous_data_dir != next_data_dir
        )
        if previous_data_dir != next_data_dir:
            self._source_sha256_cache.clear()
        else:
            for file_path in self.file_list:
                entry = get_scan_cache_entry(self._file_status_cache, file_path)
                checksum = get_scan_source_sha256(entry)
                if checksum:
                    self._source_sha256_cache[os.path.abspath(file_path)] = checksum
        if previous_paths and previous_paths != next_paths:
            self._file_set_mode = FILE_SET_ALL
            self._similarity_anchor_path = None
        elif (
            self._similarity_anchor_path is not None
            and os.path.abspath(self._similarity_anchor_path) not in next_paths
        ):
            self._similarity_anchor_path = None
            if self._file_set_mode in {FILE_SET_SIMILAR, FILE_SET_SIMILAR_LABELED}:
                self._file_set_mode = FILE_SET_ALL

        self.file_list = file_list
        self.current_index = current_index
        self._metadata_cache = metadata_cache
        self._machine_cache = machine_cache
        self._label_stats_cache = label_stats_cache
        if label_context_changed:
            self._clear_file_page_caches()
        self._file_status_cache = file_status_cache
        self._export_dir = export_dir
        self._data_dir = str(data_dir or "")
        for file_path in self.file_list:
            entry = get_scan_cache_entry(self._file_status_cache, file_path)
            checksum = get_scan_source_sha256(entry)
            if checksum:
                self._source_sha256_cache[os.path.abspath(file_path)] = checksum
        self._source_sha256_cache = {
            path: checksum
            for path, checksum in self._source_sha256_cache.items()
            if path in next_paths
        }
        self.set_auto_label_mode(get_detection_mode())
        self._refresh_machine_filter()
        self.refresh()

    def set_current_index(self, index: int) -> None:
        """Move the current-file marker without rebuilding the file table.

        Opening another measurement does not change the project, filters, or
        annotation inventory represented by the existing rows. Re-running
        ``refresh()`` here would resolve annotation metadata for every file
        again, which is especially expensive on synchronized/network storage.
        """

        previous_index = int(self.current_index)
        self.current_index = int(index)
        affected_indices = {previous_index, self.current_index}
        self.table.setUpdatesEnabled(False)
        try:
            for row in range(self.table.rowCount()):
                original_index = self._row_original_index(row)
                if original_index not in affected_indices:
                    continue
                self._update_current_file_row_style(
                    row,
                    is_current=original_index == self.current_index,
                )
            self._update_row_marker_column()
            self._select_current_row()
        finally:
            self.table.setUpdatesEnabled(True)
        self._update_details()

    def _update_current_file_row_style(
        self,
        row: int,
        *,
        is_current: bool,
    ) -> None:
        """Restore one row's normal state or apply the current-file state."""

        original_index = self._row_original_index(row)
        if original_index is None or not (0 <= original_index < len(self.file_list)):
            return
        entry = get_scan_cache_entry(
            self._file_status_cache,
            self.file_list[original_index],
        )
        entry = entry if isinstance(entry, dict) else None
        status = str(entry.get("status") or "unknown") if entry else "unknown"
        label_item = self.table.item(row, LABEL_COLUMN_INDEX)
        labeled = bool(label_item is not None and label_item.text() == "Yes")

        row_color: QtGui.QColor | None = None
        if is_current:
            row_color = QtGui.QColor("#ccffcc")
        elif self._is_too_short_entry(entry):
            row_color = QtGui.QColor("#eeeeee")
        elif status == "error":
            row_color = QtGui.QColor("#ffcccc")
        elif labeled:
            row_color = QtGui.QColor("#dff0ff")

        background = (
            QtGui.QBrush(row_color)
            if row_color is not None
            else QtGui.QBrush()
        )
        for column in range(self.table.columnCount()):
            item = self.table.item(row, column)
            if item is None:
                continue
            font = item.font()
            font.setBold(bool(is_current))
            item.setFont(font)
            item.setBackground(background)

        if entry and self._is_column_visible(RPM_COLUMN_INDEX):
            if bool(entry.get("rpm_change_significant")):
                apply_warning_item_style(
                    self.table.item(row, RPM_COLUMN_INDEX),
                    highlight=True,
                )
            if bool(entry.get("rpm_nominal_mismatch_significant")):
                apply_warning_item_style(
                    self.table.item(row, RPM_NOMINAL_COLUMN_INDEX),
                    highlight=True,
                )

    def set_show_valid_files_only(self, enabled: bool) -> None:
        enabled = bool(enabled)
        if self._show_valid_files_only == enabled:
            return
        self._show_valid_files_only = enabled
        self.refresh()

    def _clear_file_page_caches(self) -> None:
        self._file_annotation_meta_cache.clear()
        self._label_source_path_cache.clear()
        self._file_label_source_stats_cache.clear()
        self._file_label_agreement_cache.clear()
        self._saved_labeler_ids_cache = None

    def _refresh_from_button(self) -> None:
        self.refresh_saved_annotation_metadata()

    def refresh_saved_annotation_metadata(self) -> None:
        """Clear saved-label/tag caches and rebuild the visible file set."""

        self._clear_file_page_caches()
        self.refresh()

    def _is_column_visible(self, column: int) -> bool:
        if int(column) == LABEL_CONF_COLUMN_INDEX:
            return False
        if int(column) in BASIC_COLUMN_INDICES:
            return True
        return bool(self._optional_column_visibility.get(int(column), False))

    @staticmethod
    def _persisted_visibility_value(value, default: bool) -> bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)):
            return bool(value)
        text = str(value or "").strip().lower()
        if text in {"1", "true", "yes", "on"}:
            return True
        if text in {"0", "false", "no", "off"}:
            return False
        return bool(default)

    def _load_optional_column_visibility(self) -> dict[int, bool]:
        visibility = dict(OPTIONAL_COLUMN_DEFAULT_VISIBILITY)
        persisted = get_runtime_value(
            FILES_PAGE_COLUMN_VISIBILITY_CONFIG_KEY,
            default={},
        )
        if not isinstance(persisted, dict):
            return visibility
        for column, setting_key in OPTIONAL_COLUMN_SETTING_KEYS.items():
            if setting_key not in persisted:
                continue
            visibility[column] = self._persisted_visibility_value(
                persisted[setting_key],
                visibility[column],
            )
        return visibility

    def _persist_optional_column_visibility(self) -> None:
        payload = {
            setting_key: bool(self._optional_column_visibility.get(column, False))
            for column, setting_key in OPTIONAL_COLUMN_SETTING_KEYS.items()
        }
        set_runtime_value(FILES_PAGE_COLUMN_VISIBILITY_CONFIG_KEY, payload)

    def _apply_column_visibility(self) -> None:
        for column in range(self.table.columnCount()):
            self.table.setColumnHidden(column, not self._is_column_visible(column))

    def _set_optional_column_visible(self, column: int, visible: bool) -> None:
        column = int(column)
        if column in BASIC_COLUMN_INDICES:
            return
        self._optional_column_visibility[column] = bool(visible)
        self._persist_optional_column_visibility()
        self.refresh()

    def _reset_columns_to_defaults(self) -> None:
        """Restore default column visibility and refit widths to the viewport."""

        self._optional_column_visibility = dict(OPTIONAL_COLUMN_DEFAULT_VISIBILITY)
        self._persist_optional_column_visibility()

        # Treat every column as unseen so the normal initial-fit path replaces
        # manual widths without changing the interactive resize mode.
        self._auto_sized_columns.clear()
        self._initial_column_fit_complete = False
        self._initial_column_fit_pending = False
        self.refresh()
        self.table.horizontalScrollBar().setValue(0)

    @property
    def file_set_mode(self) -> str:
        return str(self._file_set_mode)

    @property
    def similarity_anchor_path(self) -> str | None:
        return self._similarity_anchor_path

    def file_set_state(self) -> dict:
        """Return the active browse-set state for the main toolbar."""

        anchor_name = (
            os.path.basename(self._similarity_anchor_path)
            if self._similarity_anchor_path
            else None
        )
        return {
            "mode": self._file_set_mode,
            "anchor_path": self._similarity_anchor_path,
            "anchor_name": anchor_name,
            "visible_count": len(self._visible_entries),
        }

    def set_file_set_mode(self, mode: str, *, anchor_index: int | None = None) -> bool:
        """Activate one of the four Files-page navigation sets.

        For the two similarity modes, ``anchor_index`` implicitly makes the
        corresponding file the fixed comparison measurement.  The anchor does
        not change while Previous/Next navigation loads other files.
        """

        normalized_mode = str(mode or FILE_SET_ALL).strip().lower()
        if normalized_mode not in FILE_SET_MODES:
            normalized_mode = FILE_SET_ALL

        if anchor_index is not None:
            try:
                resolved_index = int(anchor_index)
            except (TypeError, ValueError):
                resolved_index = -1
            if 0 <= resolved_index < len(self.file_list):
                self._similarity_anchor_path = os.path.abspath(self.file_list[resolved_index])

        if normalized_mode in {FILE_SET_SIMILAR, FILE_SET_SIMILAR_LABELED}:
            anchor = self._similarity_anchor_signature()
            if anchor is None:
                self.statusMessage.emit(
                    "Open a file or right-click a Files-page row to select the comparison measurement."
                )
                return False
            if not anchor.has_known_machine:
                self.statusMessage.emit(
                    "Similar files cannot be filtered because the comparison file's machine is unknown."
                )
                return False

        self._file_set_mode = normalized_mode
        self.refresh()
        state = self.file_set_state()
        if normalized_mode == FILE_SET_ALL:
            message = f"File set: all {state['visible_count']} files shown on the Files page."
        elif normalized_mode == FILE_SET_REFERENCES:
            message = f"File set: {state['visible_count']} reference file(s)."
        elif normalized_mode == FILE_SET_SIMILAR_LABELED:
            message = (
                f"File set: {state['visible_count']} labeled file(s) compatible with "
                f"{state['anchor_name']}."
            )
        else:
            message = (
                f"File set: {state['visible_count']} file(s) compatible with "
                f"{state['anchor_name']}."
            )
        self.statusMessage.emit(message)
        return True

    def _condition_signature(self, file_path: str, machine: str, entry: dict | None):
        metadata = dict(
            get_cached_metadata(
                self._metadata_cache,
                file_path,
                data_dir=self._data_dir,
            )
        )
        active_document = getattr(self.window(), "document", None)
        if (
            active_document is not None
            and os.path.abspath(str(getattr(active_document, "file_path", "")))
            == os.path.abspath(file_path)
        ):
            metadata.update(dict(getattr(active_document, "metadata", {}) or {}))
            metadata["rpm"] = getattr(active_document, "rpm", metadata.get("rpm"))
            metadata["num_teeth"] = getattr(
                active_document,
                "num_teeth",
                metadata.get("num_teeth"),
            )
        return build_file_condition_signature(
            file_path,
            machine_name=machine,
            metadata=metadata,
            scan_entry=entry,
        )

    def _similarity_anchor_signature(self):
        if not self._similarity_anchor_path:
            return None
        anchor_path = os.path.abspath(self._similarity_anchor_path)
        try:
            anchor_index = next(
                index
                for index, file_path in enumerate(self.file_list)
                if os.path.abspath(file_path) == anchor_path
            )
        except StopIteration:
            return None
        context = self._context_for_original_index(anchor_index)
        if context is None:
            return None
        _index, file_path, machine, entry = context
        return self._condition_signature(file_path, machine, entry)

    def _matches_active_file_set(
        self,
        *,
        original_index: int,
        file_path: str,
        machine: str,
        entry: dict | None,
        manual_tags: list[str],
        labeled: bool,
        anchor_signature,
    ) -> bool:
        requires_reference = self._file_set_mode == FILE_SET_REFERENCES
        if requires_reference and "reference" not in set(manual_tags):
            return False
        if self._file_set_mode == FILE_SET_SIMILAR_LABELED and not labeled:
            return False

        if self._file_set_mode not in {FILE_SET_SIMILAR, FILE_SET_SIMILAR_LABELED}:
            return True
        if anchor_signature is None:
            return False

        candidate = self._condition_signature(file_path, machine, entry)
        result = compare_file_conditions(anchor_signature, candidate)
        self._compatibility_by_index[int(original_index)] = result
        return bool(result.compatible)

    def _column_display_name(self, column: int) -> str:
        item = self.table.horizontalHeaderItem(int(column))
        text = item.text() if item is not None else ""
        if not text and int(column) == LABEL_COLUMN_INDEX:
            return self._selected_label_source_name()
        return str(text or f"Column {int(column) + 1}")

    def visible_file_indices(self) -> list[int]:
        indices: list[int] = []
        for row in range(self.table.rowCount()):
            item = self.table.item(row, ROW_MARKER_COLUMN_INDEX)
            if item is None:
                continue
            original_index = item.data(QtCore.Qt.ItemDataRole.UserRole)
            try:
                index = int(original_index)
            except (TypeError, ValueError):
                continue
            if 0 <= index < len(self.file_list):
                indices.append(index)
        if indices:
            return indices
        return [
            int(original_index)
            for original_index, _file_path, _machine, _entry in self._visible_entries
            if 0 <= int(original_index) < len(self.file_list)
        ]

    def visible_file_paths(self) -> list[str]:
        """Paths of the files currently shown (after search/machine/tag filters)."""
        return [
            self.file_list[index]
            for index in self.visible_file_indices()
            if 0 <= index < len(self.file_list)
        ]

    def adjacent_visible_file_index(self, current_index: int, offset: int) -> int | None:
        indices = self.visible_file_indices()
        if not indices:
            return None
        step = 1 if int(offset) >= 0 else -1
        try:
            current_row = indices.index(int(current_index))
        except ValueError:
            return indices[0] if step > 0 else indices[-1]
        target_row = max(0, min(current_row + step, len(indices) - 1))
        return indices[target_row]

    def _refresh_machine_filter(self) -> None:
        machines = {"All"}
        for file_path in self.file_list:
            try:
                machines.add(
                    get_cached_machine(
                        self._metadata_cache,
                        self._machine_cache,
                        file_path,
                        data_dir=self._data_dir,
                    )
                )
            except Exception:
                machines.add("Unknown")
        current = self.machine_combo.currentText() or "All"
        self.machine_combo.blockSignals(True)
        self.machine_combo.clear()
        self.machine_combo.addItems(sorted(machines, key=lambda item: (item != "All", item)))
        idx = self.machine_combo.findText(current)
        self.machine_combo.setCurrentIndex(max(0, idx))
        self.machine_combo.blockSignals(False)

    def refresh(self) -> None:
        search_text = self.search_edit.text().strip().lower()
        machine_filter = self.machine_combo.currentText() or "All"
        tag_filter = str(self.tag_filter_combo.currentData() or "")
        anchor_signature = (
            self._similarity_anchor_signature()
            if self._file_set_mode in {FILE_SET_SIMILAR, FILE_SET_SIMILAR_LABELED}
            else None
        )
        self._compatibility_by_index = {}
        show_rpm = self._is_column_visible(RPM_COLUMN_INDEX) or self._is_column_visible(RPM_NOMINAL_COLUMN_INDEX)
        show_label_metrics = any(
            self._is_column_visible(column)
            for column in METRIC_CONTEXT_COLUMNS
        )
        show_label_agreement = (
            self._is_column_visible(LABEL_AGREEMENT_COLUMN_INDEX)
            and bool(self._agreement_source_a_id)
            and bool(self._agreement_source_b_id)
            and self._agreement_source_a_id != self._agreement_source_b_id
        )
        self._apply_column_visibility()
        self._update_label_column_header()
        self._update_metric_filter_ui()
        self._update_metric_column_headers()

        avg_conf_filter_active = self.avg_conf_filter_checkbox.isChecked()
        share_filter_active = self.label_share_filter_checkbox.isChecked()
        labeled_only = self.labeled_only_checkbox.isChecked()
        needs_label_stats = (
            show_label_metrics
            or labeled_only
            or avg_conf_filter_active
            or share_filter_active
            or tag_filter == "computed:has labels"
            or self._file_set_mode == FILE_SET_SIMILAR_LABELED
        )

        visible_entries = []
        visible_label_stats: dict[int, dict | None] = {}
        visible_label_agreement: dict[int, dict | None] = {}
        duplicate_hash_set = duplicate_hashes(self._file_status_cache)
        visible_has_labels: dict[int, bool] = {}
        visible_computed_tags: dict[int, list[str]] = {}
        visible_manual_tags: dict[int, list[str]] = {}
        for original_index, file_path in enumerate(self.file_list):
            file_name = os.path.basename(file_path)
            if search_text and search_text not in file_name.lower():
                continue
            machine = get_cached_machine(
                self._metadata_cache,
                self._machine_cache,
                file_path,
                data_dir=self._data_dir,
            )
            if machine_filter != "All" and machine != machine_filter:
                continue
            entry = get_scan_cache_entry(self._file_status_cache, file_path)
            if self._show_valid_files_only and self._is_too_short_entry(entry):
                continue
            label_stats = None
            labeled = False
            if needs_label_stats:
                label_stats = self._get_file_label_stats(file_path, machine, entry)
                labeled = self._has_label_source(label_stats)
                if labeled_only and not self._has_label_source(label_stats):
                    continue
                if not self._matches_metric_filters(label_stats):
                    continue
            else:
                labeled = self._find_label_source_path_cached(file_path, machine) is not None
            annotation_meta = self._annotation_metadata_for_file(file_path, machine)
            is_duplicate = bool(
                isinstance(entry, dict)
                and entry.get("source_sha256")
                and entry.get("source_sha256") in duplicate_hash_set
            )
            computed_tags = self._computed_tags_for_entry(
                entry, labeled, annotation_meta, duplicate=is_duplicate
            )
            manual_tags = list(annotation_meta.get("manual_tags") or [])
            if not self._matches_tag_filter(computed_tags, manual_tags, tag_filter):
                continue
            if not self._matches_active_file_set(
                original_index=original_index,
                file_path=file_path,
                machine=machine,
                entry=entry,
                manual_tags=manual_tags,
                labeled=labeled,
                anchor_signature=anchor_signature,
            ):
                continue
            if show_label_agreement:
                visible_label_agreement[original_index] = self._get_file_label_agreement(
                    file_path,
                    machine,
                    entry,
                )
            visible_entries.append((original_index, file_path, machine, entry))
            visible_label_stats[original_index] = label_stats
            visible_has_labels[original_index] = labeled
            visible_computed_tags[original_index] = computed_tags
            visible_manual_tags[original_index] = manual_tags
        self._visible_entries = list(visible_entries)

        summary = summarize_scan_entries(self.file_list, self._file_status_cache)
        file_set_text = self._file_set_summary_text()
        self.summary_label.setText(
            f"File set: {file_set_text} | Scan: "
            f"{len(visible_entries)} shown / {len(self.file_list)} total | "
            f"{summary['scanned_count']} scanned | "
            f"{summary['valid_count']} valid | "
            f"{summary['short_count']} short | "
            f"{summary['error_count']} errors"
        )

        self.table.setUpdatesEnabled(False)
        self.table.setSortingEnabled(False) # Disable sorting before populating for performance.
        try:
            self.table.setRowCount(len(visible_entries))
            for row, (original_index, file_path, machine, entry) in enumerate(visible_entries):
                file_name = os.path.basename(file_path)
                label_stats = visible_label_stats.get(original_index)
                if label_stats is not None:
                    labeled = self._has_label_source(label_stats)
                else:
                    labeled = bool(visible_has_labels.get(original_index))
                computed_tags = visible_computed_tags.get(original_index) or []
                manual_tags = visible_manual_tags.get(original_index) or []
                has_comment = "has comment" in computed_tags
                rpm_change_significant = bool(entry.get("rpm_change_significant")) if isinstance(entry, dict) else False
                rpm_nominal_significant = (
                    bool(entry.get("rpm_nominal_mismatch_significant"))
                    if isinstance(entry, dict)
                    else False
                )

                status = entry.get("status", "unknown") if isinstance(entry, dict) else "unknown"
                duration = entry.get("duration", 0.0) if isinstance(entry, dict) else 0.0
                try:
                    duration_text = f"{float(duration):.2f}"
                except (TypeError, ValueError):
                    duration_text = "-"
                batches = entry.get("batches", 0) if isinstance(entry, dict) else 0
                rpm_symbol = get_rpm_trend_symbol(entry) if show_rpm and isinstance(entry, dict) else ""
                rpm_delta = entry.get("rpm_delta_pct_est") if isinstance(entry, dict) else None
                rpm_text = f"{rpm_symbol} {rpm_delta:+.2f}%" if (show_rpm and rpm_delta is not None) else ""
                rpm_nominal_delta = entry.get("rpm_nominal_delta_pct") if isinstance(entry, dict) else None
                rpm_nominal_text = (
                    f"{rpm_nominal_delta:+.2f}%"
                    if (show_rpm and rpm_nominal_delta is not None)
                    else ""
                )
                avg_conf, label_share, label_conf = self._extract_metric_values(label_stats)
                avg_conf_display = label_conf if self._avg_conf_metric_mode == "class" else avg_conf
                avg_conf_text = f"{avg_conf_display:.4f}" if avg_conf_display is not None else "-"
                label_share_text = f"{label_share:.1f}" if label_share is not None else "-"
                label_conf_text = ""
                agreement = visible_label_agreement.get(original_index)
                agreement_pct = agreement.get("agreement_pct") if isinstance(agreement, dict) else None
                agreement_text = f"{float(agreement_pct):.1f}%" if agreement_pct is not None else ""

                labels_text = "Yes" if labeled else "No"

                display_tags = list(manual_tags)
                if "duplicate" in computed_tags:
                    display_tags.append("duplicate")

                values = [
                    "",
                    file_name,
                    machine,
                    duration_text,
                    labels_text,
                    status,
                    str(batches),
                    self._format_tag_list(display_tags),
                    "Yes" if has_comment else "No",
                    rpm_text,
                    rpm_nominal_text,
                    avg_conf_text,
                    label_share_text,
                    label_conf_text,
                    agreement_text,
                ]
                for col, value in enumerate(values):
                    if col == ROW_MARKER_COLUMN_INDEX:
                        item = NumericTableWidgetItem(value, sort_value=float(original_index))
                    elif col == DURATION_COLUMN_INDEX:
                        item = NumericTableWidgetItem(value, sort_value=duration)
                    elif col == BATCHES_COLUMN_INDEX:
                        item = NumericTableWidgetItem(value, sort_value=float(batches))
                    elif col == AVG_CONF_COLUMN_INDEX:
                        item = NumericTableWidgetItem(value, sort_value=avg_conf_display)
                    elif col == LABEL_SHARE_COLUMN_INDEX:
                        item = NumericTableWidgetItem(value, sort_value=label_share)
                    elif col == LABEL_CONF_COLUMN_INDEX:
                        item = NumericTableWidgetItem(value, sort_value=label_conf)
                    elif col == LABEL_AGREEMENT_COLUMN_INDEX:
                        item = NumericTableWidgetItem(value, sort_value=agreement_pct)
                    else: # All other columns use normal text items.
                        item = QtWidgets.QTableWidgetItem(value)

                    if col == 1 and original_index in self._compatibility_by_index:
                        item.setToolTip(
                            self._compatibility_tooltip(
                                self._compatibility_by_index[original_index]
                            )
                        )
                    elif col == LABEL_AGREEMENT_COLUMN_INDEX:
                        item.setToolTip(self._label_agreement_tooltip(agreement))

                    if col == ROW_MARKER_COLUMN_INDEX: # Any column would work, as long as lookup is consistent.
                        item.setData(QtCore.Qt.UserRole, original_index) # Store original row index for lookup after sorting.

                    if col in (
                        ROW_MARKER_COLUMN_INDEX,
                        DURATION_COLUMN_INDEX,
                        LABEL_COLUMN_INDEX,
                        STATUS_COLUMN_INDEX,
                        BATCHES_COLUMN_INDEX,
                        COMMENT_COLUMN_INDEX,
                        RPM_COLUMN_INDEX,
                        RPM_NOMINAL_COLUMN_INDEX,
                        AVG_CONF_COLUMN_INDEX,
                        LABEL_SHARE_COLUMN_INDEX,
                        LABEL_CONF_COLUMN_INDEX,
                        LABEL_AGREEMENT_COLUMN_INDEX,
                    ): # Center these columns.
                        item.setTextAlignment(QtCore.Qt.AlignCenter)
                    if original_index == self.current_index: # Highlight the current file in bold.
                        item.setFont(QtGui.QFont(item.font().family(), item.font().pointSize(), QtGui.QFont.Bold))
                    self.table.setItem(row, col, item)

                row_color = None
                if original_index == self.current_index:
                    row_color = QtGui.QColor("#ccffcc")
                elif self._is_too_short_entry(entry):
                    row_color = QtGui.QColor("#eeeeee")
                elif status == "error":
                    row_color = QtGui.QColor("#ffcccc")
                elif labeled:
                    row_color = QtGui.QColor("#dff0ff")

                if row_color is not None:
                    for col in range(self.table.columnCount()):
                        self.table.item(row, col).setBackground(row_color)
                if show_rpm and rpm_change_significant:
                    apply_warning_item_style(self.table.item(row, RPM_COLUMN_INDEX), highlight=True)
                if show_rpm and rpm_nominal_significant:
                    apply_warning_item_style(self.table.item(row, RPM_NOMINAL_COLUMN_INDEX), highlight=True)

            self._auto_size_newly_visible_columns()
            self.table.setSortingEnabled(True) # Re-enable sorting after populating.
            sort_section = self.table.horizontalHeader().sortIndicatorSection()
            sort_order = self.table.horizontalHeader().sortIndicatorOrder()
            if self.table.isColumnHidden(sort_section):
                sort_section = 1
                sort_order = QtCore.Qt.AscendingOrder
                self.table.horizontalHeader().setSortIndicator(sort_section, sort_order)
            self.table.sortItems(sort_section, sort_order)
            self._update_row_marker_column()
            self._select_current_row()
        finally:
            self.table.setUpdatesEnabled(True)
        self._update_details()
        self.visibleFileSetChanged.emit()

    def _file_set_summary_text(self) -> str:
        anchor_name = (
            os.path.basename(self._similarity_anchor_path)
            if self._similarity_anchor_path
            else "comparison file"
        )
        if self._file_set_mode == FILE_SET_REFERENCES:
            return "Reference Files"
        if self._file_set_mode == FILE_SET_SIMILAR_LABELED:
            return f"Similar (labeled) to {anchor_name}{self._compatibility_grade_summary()}"
        if self._file_set_mode == FILE_SET_SIMILAR:
            return f"Similar to {anchor_name}{self._compatibility_grade_summary()}"
        return "All Files Shown on Files Page"

    def _compatibility_grade_summary(self) -> str:
        visible_indices = {
            int(original_index)
            for original_index, _file_path, _machine, _entry in self._visible_entries
        }
        counts = {"verified": 0, "partial": 0, "machine_only": 0}
        for original_index in visible_indices:
            result = self._compatibility_by_index.get(original_index)
            if result is not None and result.grade in counts:
                counts[result.grade] += 1
        return (
            " ["
            f"verified {counts['verified']}, "
            f"partial {counts['partial']}, "
            f"machine only {counts['machine_only']}"
            "]"
        )

    @staticmethod
    def _compatibility_tooltip(result: FileCompatibilityResult) -> str:
        display_names = {
            "machine": "machine",
            "rpm": "RPM",
            "num_teeth": "tooth count",
            "axial_depth": "axial depth (ap)",
        }
        grade_names = {
            "verified": "Verified compatibility",
            "partial": "Partial compatibility",
            "machine_only": "Same-machine candidate",
        }
        matched = ", ".join(display_names.get(field, field) for field in result.matched_fields)
        missing = ", ".join(display_names.get(field, field) for field in result.missing_fields)
        lines = [grade_names.get(result.grade, result.grade.replace("_", " ").title())]
        if matched:
            lines.append(f"Matched: {matched}")
        if missing:
            lines.append(f"Not verified: {missing}")
        return "\n".join(lines)

    def _queue_update_row_marker_column(self, *_args) -> None:
        QtCore.QTimer.singleShot(0, self._update_row_marker_column)

    def _auto_size_newly_visible_columns(self) -> None:
        """Fit each visible column once without overwriting later user resizing."""

        if self.table.rowCount() <= 0:
            return
        if not self._initial_column_fit_complete:
            self._schedule_initial_column_fit()
            return
        for column in range(self.table.columnCount()):
            if column in self._auto_sized_columns or self.table.isColumnHidden(column):
                continue
            self.table.resizeColumnToContents(column)
            self._auto_sized_columns.add(column)

    def _schedule_initial_column_fit(self) -> None:
        if self._initial_column_fit_complete or self._initial_column_fit_pending:
            return
        self._initial_column_fit_pending = True
        QtCore.QTimer.singleShot(0, self._fit_visible_columns_to_viewport_once)

    def _fit_visible_columns_to_viewport_once(self) -> None:
        """Fit the initial visible column set without constraining later resizing."""

        self._initial_column_fit_pending = False
        if self._initial_column_fit_complete or self.table.rowCount() <= 0:
            return
        if not self.isVisible() or not self.table.isVisible():
            return

        visible_columns = [
            column
            for column in range(self.table.columnCount())
            if not self.table.isColumnHidden(column)
        ]
        available_width = max(
            0,
            int(self.table.viewport().width()) - INITIAL_COLUMN_FIT_SAFETY_PX,
        )
        if not visible_columns or available_width <= 0:
            return

        header = self.table.horizontalHeader()
        self.table.setUpdatesEnabled(False)
        try:
            for column in visible_columns:
                self.table.resizeColumnToContents(column)
            self._resize_row_marker_column()

            ideal_widths = {
                column: int(header.sectionSize(column))
                for column in visible_columns
            }
            if sum(ideal_widths.values()) > available_width:
                minimum_section_width = max(1, int(header.minimumSectionSize()))
                minimum_widths = {
                    column: (
                        ideal_widths[column]
                        if column == ROW_MARKER_COLUMN_INDEX
                        else minimum_section_width
                    )
                    for column in visible_columns
                }
                minimum_total = sum(minimum_widths.values())
                if minimum_total < available_width:
                    flexible_total = sum(
                        max(0, ideal_widths[column] - minimum_widths[column])
                        for column in visible_columns
                    )
                    flexible_budget = available_width - minimum_total
                    scale = (
                        min(1.0, flexible_budget / flexible_total)
                        if flexible_total > 0
                        else 0.0
                    )
                    fitted_widths = {
                        column: minimum_widths[column]
                        + int(
                            (ideal_widths[column] - minimum_widths[column])
                            * scale
                        )
                        for column in visible_columns
                    }
                    spare_width = available_width - sum(fitted_widths.values())
                    for column in sorted(
                        visible_columns,
                        key=lambda item: ideal_widths[item] - fitted_widths[item],
                        reverse=True,
                    ):
                        if spare_width <= 0:
                            break
                        if fitted_widths[column] >= ideal_widths[column]:
                            continue
                        fitted_widths[column] += 1
                        spare_width -= 1
                    for column, width in fitted_widths.items():
                        self.table.setColumnWidth(column, width)
                else:
                    for column, width in minimum_widths.items():
                        self.table.setColumnWidth(column, width)
        finally:
            self.table.setUpdatesEnabled(True)

        self._auto_sized_columns.update(visible_columns)
        self._initial_column_fit_complete = True

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        self._schedule_initial_column_fit()

    def _update_row_marker_column(self, *_args) -> None:
        for row in range(self.table.rowCount()):
            item = self.table.item(row, ROW_MARKER_COLUMN_INDEX)
            if item is None:
                continue
            original_index = item.data(QtCore.Qt.ItemDataRole.UserRole)
            marker = "▶" if original_index == self.current_index else str(row + 1)
            if item.text() != marker:
                item.setText(marker)
        self._resize_row_marker_column()

    def _resize_row_marker_column(self) -> None:
        row_count = max(1, self.table.rowCount())
        widest_number_text = "9" * len(str(row_count))
        header_item = self.table.horizontalHeaderItem(ROW_MARKER_COLUMN_INDEX)
        header_text = header_item.text() if header_item is not None else "#"
        metrics = QtGui.QFontMetrics(self.table.font())
        header_metrics = QtGui.QFontMetrics(self.table.horizontalHeader().font())
        required_width = max(
            metrics.horizontalAdvance(widest_number_text),
            metrics.horizontalAdvance("▶"),
            header_metrics.horizontalAdvance(header_text),
        ) + ROW_MARKER_COLUMN_PADDING_PX
        if self.table.columnWidth(ROW_MARKER_COLUMN_INDEX) < required_width:
            self.table.setColumnWidth(ROW_MARKER_COLUMN_INDEX, required_width)

    @staticmethod
    def _is_too_short_entry(entry: dict | None) -> bool:
        return is_scan_entry_too_short(entry)

    def _selected_metric_track(self) -> str:
        current_data = self.label_metric_track_combo.currentData()
        if current_data is None:
            return self._metric_track or LABEL_METRIC_TRACKS[0]
        return str(current_data)

    def _populate_metric_label_combo(self, selected_label_id: int | None = None, *, preserve_current: bool = True) -> None:
        track = self._metric_track or LABEL_METRIC_TRACKS[0]
        current_data = self.label_metric_label_combo.currentData()
        try:
            current_label = int(
                selected_label_id
                if selected_label_id is not None
                else current_data
                if preserve_current
                else None
            )
        except (TypeError, ValueError):
            current_label = None

        blocker = QtCore.QSignalBlocker(self.label_metric_label_combo)
        self.label_metric_label_combo.clear()
        options = label_metric_options(track)
        for label_id, label_name in options:
            self.label_metric_label_combo.addItem(label_name, int(label_id))
        if current_label is not None:
            index = self.label_metric_label_combo.findData(int(current_label))
            if index >= 0:
                self.label_metric_label_combo.setCurrentIndex(index)
        del blocker

    def _label_name(self, label_id: int, track: str | None = None) -> str:
        return label_metric_display_name(track or self._selected_metric_track(), int(label_id))

    def _selected_metric_label_id(self) -> int:
        current_data = self.label_metric_label_combo.currentData()
        if current_data is None:
            options = label_metric_options(self._selected_metric_track())
            return int(options[0][0]) if options else 0
        return int(current_data)

    def _selected_metric_label_key(self) -> str:
        return label_metric_key(self._selected_metric_track(), self._selected_metric_label_id())

    def _selected_metric_label_name(self) -> str:
        track = self._selected_metric_track()
        return f"{label_metric_track_display_name(track)}: {self._label_name(self._selected_metric_label_id(), track)}"

    def _selected_label_source_name(self) -> str:
        return get_label_presence_source_display_name(self._label_presence_source_id)

    def _source_sha256_for_file(self, file_path: str) -> str | None:
        normalized_path = os.path.abspath(str(file_path))
        entry = get_scan_cache_entry(self._file_status_cache, file_path)
        checksum = get_scan_source_sha256(entry)
        if checksum:
            self._source_sha256_cache[normalized_path] = checksum
            return checksum
        return self._source_sha256_cache.get(normalized_path)

    def _saved_labeler_ids_for_file_set(self) -> tuple[str, ...]:
        if self._saved_labeler_ids_cache is not None:
            return self._saved_labeler_ids_cache
        contexts: list[tuple[str, str] | tuple[str, str, str]] = []
        for file_path in self.file_list:
            try:
                machine_name = get_cached_machine(
                    self._metadata_cache,
                    self._machine_cache,
                    file_path,
                    data_dir=self._data_dir,
                )
            except Exception:
                machine_name = "Unknown"
            source_sha256 = self._source_sha256_for_file(file_path)
            context = (str(file_path), str(machine_name or "Unknown"))
            contexts.append((*context, source_sha256) if source_sha256 else context)
        try:
            labeler_ids = list_saved_labeler_ids_for_files(
                contexts,
                output_dir=self._export_dir,
                data_dir=self._data_dir,
            )
        except (OSError, TypeError, ValueError):
            labeler_ids = []
        self._saved_labeler_ids_cache = tuple(labeler_ids)
        return self._saved_labeler_ids_cache

    def _label_presence_source_options(self) -> list[tuple[str, str]]:
        return list_label_presence_sources(self._saved_labeler_ids_for_file_set())

    def _label_source_cache_key(self, file_path: str, machine_name: str, source_id: str | None = None) -> tuple:
        current_source = str(source_id or self._label_presence_source_id)
        if current_source == SAVED_LABEL_SOURCE_ID:
            labeler_id = get_default_labeler_id()
        elif current_source.startswith("saved:"):
            labeler_id = current_source.split(":", 1)[1]
        else:
            labeler_id = ""
        return (
            os.path.abspath(str(file_path or "")),
            str(machine_name or ""),
            current_source,
            str(labeler_id or ""),
            str(self._export_dir or ""),
            str(self._data_dir or ""),
            str(self._source_sha256_for_file(file_path) or ""),
        )

    def _find_label_source_path_cached(
        self,
        file_path: str,
        machine_name: str,
        source_id: str | None = None,
    ) -> str | None:
        current_source = str(source_id or self._label_presence_source_id)
        cache_key = self._label_source_cache_key(file_path, machine_name, current_source)
        if cache_key in self._label_source_path_cache:
            return self._label_source_path_cache[cache_key]
        source_sha256 = self._source_sha256_for_file(file_path)
        path = find_label_source_path_for_file(
            file_path,
            machine_name,
            current_source,
            output_dir=self._export_dir,
            data_dir=self._data_dir,
            source_sha256=source_sha256,
            allow_checksum_fallback=False,
        )
        self._label_source_path_cache[cache_key] = path
        return path

    def _get_file_label_stats(
        self,
        file_path: str,
        machine_name: str,
        entry: dict | None,
    ) -> dict | None:
        cache_key = self._label_source_cache_key(file_path, machine_name)
        cached = self._file_label_source_stats_cache.get(cache_key)
        if cached is not None:
            return cached
        stats = get_file_label_source_stats(
            file_path,
            machine_name,
            self._label_presence_source_id,
            output_dir=self._export_dir,
            data_dir=self._data_dir,
            label_stats_cache=self._label_stats_cache,
            scan_entry=entry,
            source_sha256=self._source_sha256_for_file(file_path),
        )
        self._file_label_source_stats_cache[cache_key] = stats
        return stats

    def _get_file_label_agreement(
        self,
        file_path: str,
        machine_name: str,
        entry: dict | None,
    ) -> dict | None:
        source_a = str(self._agreement_source_a_id or "")
        source_b = str(self._agreement_source_b_id or "")
        if not source_a or not source_b or source_a == source_b:
            return None
        try:
            entry_len = int(entry.get("len", 0) or 0) if isinstance(entry, dict) else 0
        except (TypeError, ValueError):
            entry_len = 0
        entry_fs = self._finite_float(entry.get("fs")) if isinstance(entry, dict) else None
        cache_key = (
            self._label_source_cache_key(file_path, machine_name, source_a),
            self._label_source_cache_key(file_path, machine_name, source_b),
            entry_len,
            float(entry_fs or 0.0),
            self._agreement_track,
            self._agreement_stability_scope,
            self._agreement_transition_mode,
        )
        cached = self._file_label_agreement_cache.get(cache_key)
        if cached is not None:
            return cached
        stats = get_file_label_source_agreement(
            file_path,
            machine_name,
            source_a,
            source_b,
            output_dir=self._export_dir,
            data_dir=self._data_dir,
            scan_entry=entry,
            track=self._agreement_track,
            stability_scope=self._agreement_stability_scope,
            transition_mode=self._agreement_transition_mode,
        )
        self._file_label_agreement_cache[cache_key] = stats
        return stats

    def _has_label_source(self, label_stats: dict | None) -> bool:
        return bool(isinstance(label_stats, dict) and label_stats.get("exists"))

    def _annotation_metadata_for_file(self, file_path: str, machine_name: str) -> dict:
        """Return comment/manual-tag metadata from the saved annotation JSON."""

        label_path = self._find_label_source_path_cached(file_path, machine_name, SAVED_LABEL_SOURCE_ID)
        empty = {"path": label_path, "manual_tags": [], "has_comment": False, "comment": ""}
        if not label_path:
            return empty

        normalized_path = os.path.abspath(str(label_path))
        if not normalized_path.lower().endswith(".json") or not os.path.isfile(normalized_path):
            return {"path": normalized_path, "manual_tags": [], "has_comment": False, "comment": ""}

        try:
            stat = os.stat(normalized_path)
        except OSError:
            return {"path": normalized_path, "manual_tags": [], "has_comment": False, "comment": ""}
        labeler_id = get_default_labeler_id()
        cache_key = (
            normalized_path,
            int(stat.st_mtime_ns),
            int(stat.st_size),
            str(labeler_id or ""),
        )
        cached = self._file_annotation_meta_cache.get(cache_key)
        if cached is not None:
            return {
                "path": cached.get("path"),
                "manual_tags": list(cached.get("manual_tags") or []),
                "has_comment": bool(cached.get("has_comment")),
                "comment": str(cached.get("comment") or ""),
            }

        try:
            manual_tags = load_file_tags_from_annotation_json(
                normalized_path,
                labeler_id=labeler_id,
            )
            comment = load_label_comment_from_annotation_json(
                normalized_path,
                labeler_id=labeler_id,
            )
        except Exception:  # noqa: BLE001 - bad label files should not break the file list.
            manual_tags = []
            comment = ""
        result = {
            "path": normalized_path,
            "manual_tags": normalize_file_tags(manual_tags),
            "has_comment": bool(str(comment or "").strip()),
            "comment": str(comment or ""),
        }
        self._file_annotation_meta_cache[cache_key] = result
        return {
            "path": result["path"],
            "manual_tags": list(result["manual_tags"]),
            "has_comment": bool(result["has_comment"]),
            "comment": str(result["comment"]),
        }

    @staticmethod
    def _computed_tags_for_entry(
        entry: dict | None,
        labeled: bool,
        annotation_meta: dict | None,
        duplicate: bool = False,
    ) -> list[str]:
        tags: list[str] = []
        status = str(entry.get("status") or "").strip().lower() if isinstance(entry, dict) else ""
        if is_scan_entry_too_short(entry):
            tags.append("short")
        elif status == "valid":
            tags.append("valid")
        if labeled:
            tags.append("has labels")
        if isinstance(annotation_meta, dict) and annotation_meta.get("has_comment"):
            tags.append("has comment")
        if duplicate:
            tags.append("duplicate")
        return tags

    @staticmethod
    def _matches_tag_filter(computed_tags: list[str], manual_tags: list[str], tag_filter: str) -> bool:
        if not tag_filter:
            return True
        try:
            filter_kind, filter_value = tag_filter.split(":", 1)
        except ValueError:
            return True
        if filter_kind == "special":
            if filter_value == "untagged":
                # "No tags" = the Tags cell is empty (no manual tags, not a duplicate).
                return not manual_tags and "duplicate" not in set(computed_tags)
            return True
        if filter_kind == "computed":
            return filter_value in set(computed_tags)
        if filter_kind == "manual":
            return filter_value in set(manual_tags)
        return True

    @staticmethod
    def _format_tag_list(tags: list[str]) -> str:
        return ", ".join(str(tag) for tag in tags)

    @staticmethod
    def _tag_filter_display_name(tag_filter: str) -> str:
        if not tag_filter:
            return "all"
        try:
            filter_kind, filter_value = tag_filter.split(":", 1)
        except ValueError:
            return str(tag_filter)
        return f"{filter_kind} {filter_value}"

    def _extract_metric_values(self, label_stats: dict | None) -> tuple[float | None, float | None, float | None]:
        if not self._has_label_source(label_stats):
            return None, None, None
        track = self._selected_metric_track()
        label_id = self._selected_metric_label_id()
        metric_key = self._selected_metric_label_key()
        fallback_key = legacy_label_metric_key_for_track_label(track, label_id)
        avg_conf = label_stats.get("avg_confidence")
        share_map = label_stats.get("label_share_pct", {})
        conf_map = label_stats.get("label_avg_confidence", {})
        share = share_map.get(metric_key)
        label_conf = conf_map.get(metric_key)
        if share is None and fallback_key is not None:
            share = share_map.get(fallback_key, 0.0)
        if label_conf is None and fallback_key is not None:
            label_conf = conf_map.get(fallback_key)
        if share is None:
            share = 0.0
        return (
            float(avg_conf) if avg_conf is not None else None,
            float(share) if share is not None else None,
            float(label_conf) if label_conf is not None else None,
        )

    def _matches_metric_filters(self, label_stats: dict | None) -> bool:
        avg_conf, label_share, label_conf = self._extract_metric_values(label_stats)
        avg_conf_value = label_conf if self._avg_conf_metric_mode == "class" else avg_conf

        if self.avg_conf_filter_checkbox.isChecked():
            if avg_conf_value is None:
                return False
            if not (self.avg_conf_min_spin.value() <= avg_conf_value <= self.avg_conf_max_spin.value()):
                return False

        if self.label_share_filter_checkbox.isChecked():
            if label_share is None:
                return False
            if not (
                self.label_share_min_spin.value()
                <= label_share
                <= self.label_share_max_spin.value()
            ):
                return False

        return True

    def set_auto_label_mode(self, mode: str) -> None:
        self._auto_label_mode = str(mode or get_detection_mode())
        blocker = QtCore.QSignalBlocker(self.auto_label_mode_combo)
        mode_index = self.auto_label_mode_combo.findData(self._auto_label_mode)
        if mode_index < 0:
            mode_index = self.auto_label_mode_combo.findData(get_detection_mode())
        self.auto_label_mode_combo.setCurrentIndex(max(0, mode_index))
        self.auto_label_mode_combo.setToolTip(
            f"Active auto prelabeling: {get_detection_mode_display_name(self._auto_label_mode)}"
        )
        del blocker

    def _select_current_row(self) -> None:
        target_row = None

        # Search all rows for the matching original_index because sorting may have changed the row order.
        for row in range(self.table.rowCount()):
            item = self.table.item(row, ROW_MARKER_COLUMN_INDEX) # Read the marker item of the current row.
            if item is not None and item.data(QtCore.Qt.UserRole) == self.current_index: # Compare stored original index with the current index.
                target_row = row
                break

        if target_row is None and self.table.rowCount() > 0:
            target_row = 0

        if target_row is not None:
            self.table.blockSignals(True)
            self.table.selectRow(target_row)
            self.table.blockSignals(False)

    def _selected_original_index(self):
        selected = self._selected_original_indices()
        if selected:
            return selected[0]
        return None

    def _selected_original_indices(self) -> list[int]:
        selection_model = self.table.selectionModel()
        if selection_model is None:
            return []
        rows = selection_model.selectedRows()
        if not rows:
            current_row = self.table.currentRow()
            if current_row >= 0:
                rows = [self.table.model().index(current_row, ROW_MARKER_COLUMN_INDEX)]

        indices: list[int] = []
        seen: set[int] = set()
        for model_index in sorted(rows, key=lambda item: item.row()):
            item = self.table.item(model_index.row(), ROW_MARKER_COLUMN_INDEX)
            if item is None:
                continue
            try:
                original_index = int(item.data(QtCore.Qt.UserRole))
            except (TypeError, ValueError):
                continue
            if original_index in seen or not (0 <= original_index < len(self.file_list)):
                continue
            indices.append(original_index)
            seen.add(original_index)
        return indices

    def _row_original_index(self, row: int) -> int | None:
        item = self.table.item(int(row), ROW_MARKER_COLUMN_INDEX)
        if item is None:
            return None
        try:
            return int(item.data(QtCore.Qt.UserRole))
        except (TypeError, ValueError):
            return None

    def _context_for_original_index(self, original_index: int) -> tuple[int, str, str, dict | None] | None:
        try:
            original_index = int(original_index)
        except (TypeError, ValueError):
            return None
        if not (0 <= original_index < len(self.file_list)):
            return None
        file_path = self.file_list[original_index]
        machine = get_cached_machine(
            self._metadata_cache,
            self._machine_cache,
            file_path,
            data_dir=self._data_dir,
        )
        entry = get_scan_cache_entry(self._file_status_cache, file_path)
        return original_index, file_path, machine, entry

    def _selected_file_statistics_contexts(self) -> list[tuple[int, str, str, dict | None]]:
        indices = self._selected_original_indices()
        if not indices and 0 <= int(self.current_index) < len(self.file_list):
            indices = [int(self.current_index)]
        contexts: list[tuple[int, str, str, dict | None]] = []
        for original_index in indices:
            context = self._context_for_original_index(original_index)
            if context is not None:
                contexts.append(context)
        return contexts

    def _emit_open_selected(self) -> None:
        original_index = self._selected_original_index()
        if original_index is not None:
            self.fileActivated.emit(original_index)

    def _emit_open_selected_queued(self) -> None:
        QtCore.QTimer.singleShot(0, self._emit_open_selected)

    def _update_details(self) -> None:
        self._refresh_hosted_statistics_panel()

    def _refresh_hosted_statistics_panel(self) -> None:
        window = self.window()
        current_widget = None
        if hasattr(window, "segment_stats_stack"):
            current_widget = window.segment_stats_stack.currentWidget()
        if (
            hasattr(window, "files_stats_view")
            and current_widget is getattr(window, "files_stats_view")
            and hasattr(window, "refresh_files_statistics_for_page")
        ):
            window.refresh_files_statistics_for_page(self)

    def _update_label_column_header(self) -> None:
        header_item = self.table.horizontalHeaderItem(LABEL_COLUMN_INDEX)
        if header_item is None:
            header_item = QtWidgets.QTableWidgetItem()
            self.table.setHorizontalHeaderItem(LABEL_COLUMN_INDEX, header_item)
        display_name = get_label_presence_source_display_name(self._label_presence_source_id)
        header_item.setText(f"Labels ({display_name})")
        header_item.setToolTip(
            "Right-click to choose which label source is checked.\n"
            f"Active: {display_name}"
        )

    def _update_metric_column_headers(self) -> None:
        label_name = self._selected_metric_label_name()
        source_name = self._selected_label_source_name()
        confidence_note = "Confidence values come from the saved segment data for the source."
        avg_mode_text = (
            f"class-specific average for {label_name}"
            if self._avg_conf_metric_mode == "class"
            else "overall average across all classes"
        )

        avg_header_item = self.table.horizontalHeaderItem(AVG_CONF_COLUMN_INDEX)
        if avg_header_item is None:
            avg_header_item = QtWidgets.QTableWidgetItem()
            self.table.setHorizontalHeaderItem(AVG_CONF_COLUMN_INDEX, avg_header_item)
        avg_header_item.setText("Avg. Conf.")
        avg_header_item.setToolTip(
            f"Average confidence for source '{source_name}' ({avg_mode_text}).\n{confidence_note}"
        )

        share_header_item = self.table.horizontalHeaderItem(LABEL_SHARE_COLUMN_INDEX)
        if share_header_item is None:
            share_header_item = QtWidgets.QTableWidgetItem()
            self.table.setHorizontalHeaderItem(LABEL_SHARE_COLUMN_INDEX, share_header_item)
        share_header_item.setText("Class Distribution")
        share_header_item.setToolTip(
            f"Label share for '{label_name}' within source '{source_name}'."
        )

        label_conf_header_item = self.table.horizontalHeaderItem(LABEL_CONF_COLUMN_INDEX)
        if label_conf_header_item is None:
            label_conf_header_item = QtWidgets.QTableWidgetItem()
            self.table.setHorizontalHeaderItem(LABEL_CONF_COLUMN_INDEX, label_conf_header_item)
        label_conf_header_item.setText("")
        label_conf_header_item.setToolTip("")

        agreement_header_item = self.table.horizontalHeaderItem(LABEL_AGREEMENT_COLUMN_INDEX)
        if agreement_header_item is None:
            agreement_header_item = QtWidgets.QTableWidgetItem()
            self.table.setHorizontalHeaderItem(LABEL_AGREEMENT_COLUMN_INDEX, agreement_header_item)
        agreement_header_item.setText("Label agreement")
        source_a = (
            get_label_presence_source_display_name(self._agreement_source_a_id)
            if self._agreement_source_a_id
            else "not set"
        )
        source_b = (
            get_label_presence_source_display_name(self._agreement_source_b_id)
            if self._agreement_source_b_id
            else "not set"
        )
        agreement_tooltip_lines = [
            "Shows sample-by-sample agreement for two selected label sources. "
            "Right-click this header to configure sources and comparison rules.",
            f"Current: {source_a} vs. {source_b}",
            f"Track: {self._agreement_track_display_name()}",
        ]
        if self._agreement_track != LABEL_AGREEMENT_TRACK_PROCESS:
            agreement_tooltip_lines.extend(
                [
                    f"Stability scope: {self._agreement_stability_scope_display_name()}",
                    f"Transitions: {self._agreement_transition_display_name()}",
                ]
            )
        agreement_header_item.setToolTip("\n".join(agreement_tooltip_lines))

    def _update_metric_filter_ui(self) -> None:
        source_name = self._selected_label_source_name()
        confidence_note = "The confidence values of the selected saved label set are used."
        self.labeled_only_checkbox.setToolTip(
            f"Only shows files for which source '{source_name}' is present."
        )
        self.avg_conf_filter_checkbox.setToolTip(
            f"Filters by the global average confidence of source '{source_name}'.\n{confidence_note}"
        )
        self.label_share_filter_checkbox.setToolTip(
            f"Filters by the share of the selected label within source '{source_name}'."
        )
        self.label_conf_filter_checkbox.setToolTip(
            f"Filters by the label-specific average confidence of source '{source_name}'.\n{confidence_note}"
        )

    def _set_label_presence_source(self, source_id: str) -> None:
        if not source_id or source_id == self._label_presence_source_id:
            return
        self._label_presence_source_id = str(source_id)
        self.refresh()

    def _set_metric_track(self, track: str) -> None:
        track = str(track or LABEL_METRIC_TRACKS[0])
        if track == self._metric_track:
            return
        self._metric_track = track
        index = self.label_metric_track_combo.findData(track)
        if index >= 0 and index != self.label_metric_track_combo.currentIndex():
            blocker = QtCore.QSignalBlocker(self.label_metric_track_combo)
            self.label_metric_track_combo.setCurrentIndex(index)
            del blocker
        self._populate_metric_label_combo(preserve_current=False)
        self.refresh()

    def _set_metric_label(self, label_id: int) -> None:
        index = self.label_metric_label_combo.findData(int(label_id))
        if index < 0 or index == self.label_metric_label_combo.currentIndex():
            return
        self.label_metric_label_combo.setCurrentIndex(index)

    def _set_avg_conf_metric_mode(self, mode: str) -> None:
        normalized = str(mode or "overall").strip().lower()
        if normalized not in {"overall", "class"}:
            normalized = "overall"
        if normalized == self._avg_conf_metric_mode:
            return
        self._avg_conf_metric_mode = normalized
        self.refresh()

    def _set_labeled_only_filter(self, checked: bool) -> None:
        if self.labeled_only_checkbox.isChecked() == bool(checked):
            return
        self.labeled_only_checkbox.setChecked(bool(checked))

    @staticmethod
    def _agreement_option_display_name(options, current: str) -> str:
        return next(
            (display_name for value, display_name in options if value == current),
            str(current or "").replace("_", " ").title(),
        )

    def _agreement_track_display_name(self) -> str:
        return self._agreement_option_display_name(
            LABEL_AGREEMENT_TRACK_OPTIONS,
            self._agreement_track,
        )

    def _agreement_stability_scope_display_name(self) -> str:
        return self._agreement_option_display_name(
            LABEL_AGREEMENT_STABILITY_SCOPE_OPTIONS,
            self._agreement_stability_scope,
        )

    def _agreement_transition_display_name(self) -> str:
        return self._agreement_option_display_name(
            LABEL_AGREEMENT_TRANSITION_OPTIONS,
            self._agreement_transition_mode,
        )

    def _label_agreement_tooltip(self, stats: dict | None) -> str:
        source_a = (
            get_label_presence_source_display_name(self._agreement_source_a_id)
            if self._agreement_source_a_id
            else "not set"
        )
        source_b = (
            get_label_presence_source_display_name(self._agreement_source_b_id)
            if self._agreement_source_b_id
            else "not set"
        )
        lines = [
            f"{source_a} vs. {source_b}",
            f"Track: {self._agreement_track_display_name()}",
        ]
        if self._agreement_track != LABEL_AGREEMENT_TRACK_PROCESS:
            lines.extend(
                [
                    f"Stability scope: {self._agreement_stability_scope_display_name()}",
                    f"Transitions: {self._agreement_transition_display_name()}",
                ]
            )
        if not isinstance(stats, dict):
            lines.append("Select two different sources to calculate agreement.")
            return "\n".join(lines)

        agreement_pct = self._finite_float(stats.get("agreement_pct"))
        agreement_count = stats.get("agreement_count")
        sample_count = stats.get("sample_count")
        if agreement_pct is not None:
            lines.append(
                f"Agreement: {agreement_pct:.1f}% "
                f"({int(agreement_count or 0)}/{int(sample_count or 0)} samples)"
            )
        if self._agreement_track == LABEL_AGREEMENT_TRACK_BOTH:
            lines.append(
                "Process component: "
                f"{int(stats.get('process_agreement_count') or 0)}/"
                f"{int(stats.get('process_sample_count') or 0)} samples"
            )
            lines.append(
                "Stability component: "
                f"{int(stats.get('stability_agreement_count') or 0)}/"
                f"{int(stats.get('stability_sample_count') or 0)} compared samples"
            )
        excluded_count = int(stats.get("excluded_transition_count") or 0)
        if excluded_count:
            lines.append(
                f"Excluded transition samples from stability: {excluded_count}"
            )
        if stats.get("error"):
            lines.append(str(stats["error"]))
        return "\n".join(lines)

    def _agreement_options_changed(self) -> None:
        self._file_label_agreement_cache.clear()
        self.refresh()

    def _set_agreement_track(self, track: str) -> None:
        normalized = normalize_label_agreement_track(track)
        if normalized == self._agreement_track:
            return
        self._agreement_track = normalized
        self._agreement_options_changed()

    def _set_agreement_stability_scope(self, scope: str) -> None:
        normalized = normalize_label_agreement_stability_scope(scope)
        if normalized == self._agreement_stability_scope:
            return
        self._agreement_stability_scope = normalized
        self._agreement_options_changed()

    def _set_agreement_transition_mode(self, mode: str) -> None:
        normalized = normalize_label_agreement_transition_mode(mode)
        if normalized == self._agreement_transition_mode:
            return
        self._agreement_transition_mode = normalized
        self._agreement_options_changed()

    def _set_agreement_source(self, slot: str, source_id: str | None) -> None:
        normalized = str(source_id or "").strip() or None
        if slot == "a":
            if normalized == self._agreement_source_a_id:
                return
            self._agreement_source_a_id = normalized
        else:
            if normalized == self._agreement_source_b_id:
                return
            self._agreement_source_b_id = normalized
        self._agreement_options_changed()

    def _clear_agreement_sources(self) -> None:
        if self._agreement_source_a_id is None and self._agreement_source_b_id is None:
            return
        self._agreement_source_a_id = None
        self._agreement_source_b_id = None
        self._agreement_options_changed()

    def _add_column_visibility_context_actions(
        self,
        menu: QtWidgets.QMenu,
    ) -> QtWidgets.QMenu:
        columns_menu = menu.addMenu("Columns")
        for column in range(self.table.columnCount()):
            if column == LABEL_CONF_COLUMN_INDEX:
                continue
            label = self._column_display_name(column)
            action = columns_menu.addAction(label)
            action.setCheckable(True)
            action.setChecked(self._is_column_visible(column))
            if column in BASIC_COLUMN_INDICES:
                action.setEnabled(False)
                action.setToolTip("This basic column is always shown.")
            else:
                action.triggered.connect(
                    lambda checked=False, current_column=column: self._set_optional_column_visible(
                        current_column,
                        bool(checked),
                    )
                )
        columns_menu.addSeparator()
        reset_action = columns_menu.addAction("Reset Columns to Default")
        reset_action.setToolTip(
            "Restore the default visible columns and fit their widths to the table."
        )
        reset_action.triggered.connect(
            lambda _checked=False: self._reset_columns_to_defaults()
        )
        return columns_menu

    def _add_label_source_context_actions(self, menu: QtWidgets.QMenu) -> None:
        source_menu = menu.addMenu("Label Source")
        action_group = QtGui.QActionGroup(source_menu)
        action_group.setExclusive(True)
        for source_id, display_name in self._label_presence_source_options():
            action = source_menu.addAction(display_name)
            action.setCheckable(True)
            action.setChecked(source_id == self._label_presence_source_id)
            action_group.addAction(action)
            action.triggered.connect(
                lambda _checked=False, current_source=source_id: self._set_label_presence_source(current_source)
            )

    def _add_agreement_source_context_actions(self, menu: QtWidgets.QMenu) -> QtWidgets.QMenu:
        agreement_menu = QtWidgets.QMenu("Label Agreement", menu)
        menu.addMenu(agreement_menu)
        managed_submenus: dict[str, QtWidgets.QMenu] = {}
        managed_action_groups: list[QtGui.QActionGroup] = []
        sources = self._label_presence_source_options()
        for slot, label, current in (
            ("a", "Source A", self._agreement_source_a_id),
            ("b", "Source B", self._agreement_source_b_id),
        ):
            source_menu = QtWidgets.QMenu(label, agreement_menu)
            agreement_menu.addMenu(source_menu)
            managed_submenus[label] = source_menu
            action_group = QtGui.QActionGroup(source_menu)
            managed_action_groups.append(action_group)
            action_group.setExclusive(True)
            unset_action = source_menu.addAction("Not set")
            unset_action.setCheckable(True)
            unset_action.setChecked(current is None)
            action_group.addAction(unset_action)
            unset_action.triggered.connect(
                lambda _checked=False, current_slot=slot: self._set_agreement_source(current_slot, None)
            )
            for source_id, display_name in sources:
                action = source_menu.addAction(display_name)
                action.setCheckable(True)
                action.setChecked(source_id == current)
                action_group.addAction(action)
                action.triggered.connect(
                    lambda _checked=False,
                    current_slot=slot,
                    current_source=source_id: self._set_agreement_source(current_slot, current_source)
                )

        agreement_menu.addSeparator()
        track_menu = QtWidgets.QMenu("Track", agreement_menu)
        agreement_menu.addMenu(track_menu)
        managed_submenus["Track"] = track_menu
        track_group = QtGui.QActionGroup(track_menu)
        managed_action_groups.append(track_group)
        track_group.setExclusive(True)
        for track, display_name in LABEL_AGREEMENT_TRACK_OPTIONS:
            action = track_menu.addAction(display_name)
            action.setCheckable(True)
            action.setChecked(track == self._agreement_track)
            track_group.addAction(action)
            action.triggered.connect(
                lambda _checked=False, current_track=track: self._set_agreement_track(current_track)
            )

        scope_menu = QtWidgets.QMenu("Stability Scope", agreement_menu)
        agreement_menu.addMenu(scope_menu)
        managed_submenus["Stability Scope"] = scope_menu
        scope_menu.setEnabled(self._agreement_track != LABEL_AGREEMENT_TRACK_PROCESS)
        scope_menu.setToolTipsVisible(True)
        scope_group = QtGui.QActionGroup(scope_menu)
        managed_action_groups.append(scope_group)
        scope_group.setExclusive(True)
        for scope, display_name in LABEL_AGREEMENT_STABILITY_SCOPE_OPTIONS:
            action = scope_menu.addAction(display_name)
            action.setCheckable(True)
            action.setChecked(scope == self._agreement_stability_scope)
            if scope == LABEL_AGREEMENT_STABILITY_SCOPE_ENGAGED_BOTH:
                action.setToolTip(
                    "Compare stability only where both sources describe tool engagement."
                )
            else:
                action.setToolTip(
                    "Compare stability at every sample; N/A is treated as a regular state."
                )
            scope_group.addAction(action)
            action.triggered.connect(
                lambda _checked=False,
                current_scope=scope: self._set_agreement_stability_scope(current_scope)
            )

        transition_menu = QtWidgets.QMenu("Transition Handling", agreement_menu)
        agreement_menu.addMenu(transition_menu)
        managed_submenus["Transition Handling"] = transition_menu
        transition_menu.setEnabled(self._agreement_track != LABEL_AGREEMENT_TRACK_PROCESS)
        transition_group = QtGui.QActionGroup(transition_menu)
        managed_action_groups.append(transition_group)
        transition_group.setExclusive(True)
        for transition_mode, display_name in LABEL_AGREEMENT_TRANSITION_OPTIONS:
            action = transition_menu.addAction(display_name)
            action.setCheckable(True)
            action.setChecked(transition_mode == self._agreement_transition_mode)
            transition_group.addAction(action)
            action.triggered.connect(
                lambda _checked=False,
                current_mode=transition_mode: self._set_agreement_transition_mode(current_mode)
            )

        agreement_menu.addSeparator()
        clear_action = agreement_menu.addAction("Clear Sources")
        clear_action.triggered.connect(self._clear_agreement_sources)
        # PySide can release submenu wrappers after this helper returns even
        # though their C++ objects are parented. Keep explicit Python
        # references for the lifetime of the root context menu.
        agreement_menu._managed_submenus = managed_submenus
        agreement_menu._managed_action_groups = managed_action_groups
        return agreement_menu

    def _add_metric_track_label_context_actions(self, menu: QtWidgets.QMenu) -> None:
        track_menu = menu.addMenu("Class")
        current_track = self._selected_metric_track()
        for track in LABEL_METRIC_TRACKS:
            track_submenu = track_menu.addMenu(label_metric_track_display_name(track))
            for label_id, label_name in label_metric_options(track):
                action = track_submenu.addAction(label_name)
                action.setCheckable(True)
                action.setChecked(track == current_track and int(label_id) == self._selected_metric_label_id())
                action.triggered.connect(
                    lambda _checked=False, current_track=track, current_label=int(label_id): (
                        self._set_metric_track(current_track),
                        self._set_metric_label(current_label),
                    )
                )

    def _add_metric_filter_context_actions(self, menu: QtWidgets.QMenu, *, kind: str) -> None:
        if kind == "avg_conf":
            title = "Avg. Conf. Filter"
            checkbox = self.avg_conf_filter_checkbox
            min_spin = self.avg_conf_min_spin
            max_spin = self.avg_conf_max_spin
            decimals = 3
            step = 0.05
            maximum = 1.0
        else:
            title = "Class Distribution Filter"
            checkbox = self.label_share_filter_checkbox
            min_spin = self.label_share_min_spin
            max_spin = self.label_share_max_spin
            decimals = 1
            step = 1.0
            maximum = 100.0

        filter_menu = menu.addMenu(title)
        enabled_action = filter_menu.addAction("Enable filter")
        enabled_action.setCheckable(True)
        enabled_action.setChecked(checkbox.isChecked())
        enabled_action.triggered.connect(lambda checked=False, target=checkbox: target.setChecked(bool(checked)))

        widget = QtWidgets.QWidget(filter_menu)
        layout = QtWidgets.QFormLayout(widget)
        layout.setContentsMargins(8, 4, 8, 4)
        layout.setSpacing(4)
        local_min = QtWidgets.QDoubleSpinBox(widget)
        local_max = QtWidgets.QDoubleSpinBox(widget)
        for spin, source in ((local_min, min_spin), (local_max, max_spin)):
            spin.setLocale(QtCore.QLocale.c())
            spin.setDecimals(decimals)
            spin.setRange(0.0, maximum)
            spin.setSingleStep(step)
            spin.setValue(float(source.value()))
        local_min.valueChanged.connect(lambda value, target=min_spin: target.setValue(float(value)))
        local_max.valueChanged.connect(lambda value, target=max_spin: target.setValue(float(value)))
        layout.addRow("Min", local_min)
        layout.addRow("Max", local_max)
        range_action = QtWidgets.QWidgetAction(filter_menu)
        range_action.setDefaultWidget(widget)
        filter_menu.addAction(range_action)

        reset_action = filter_menu.addAction("Clear filter")
        reset_action.triggered.connect(
            lambda _checked=False, target=checkbox: target.setChecked(False)
        )

    def _add_metric_context_actions(self, menu: QtWidgets.QMenu, *, column: int) -> None:
        if column == AVG_CONF_COLUMN_INDEX:
            mode_menu = menu.addMenu("Average Confidence")
            mode_group = QtGui.QActionGroup(mode_menu)
            mode_group.setExclusive(True)
            overall_action = mode_menu.addAction("Overall average")
            overall_action.setCheckable(True)
            overall_action.setChecked(self._avg_conf_metric_mode == "overall")
            mode_group.addAction(overall_action)
            overall_action.triggered.connect(lambda _checked=False: self._set_avg_conf_metric_mode("overall"))
            class_action = mode_menu.addAction(f"Class average: {self._selected_metric_label_name()}")
            class_action.setCheckable(True)
            class_action.setChecked(self._avg_conf_metric_mode == "class")
            mode_group.addAction(class_action)
            class_action.triggered.connect(lambda _checked=False: self._set_avg_conf_metric_mode("class"))
            self._add_metric_track_label_context_actions(menu)
            self._add_metric_filter_context_actions(menu, kind="avg_conf")
        elif column == LABEL_SHARE_COLUMN_INDEX:
            self._add_metric_track_label_context_actions(menu)
            self._add_metric_filter_context_actions(menu, kind="class_distribution")
        labeled_only_action = menu.addAction("Only files with selected label source")
        labeled_only_action.setCheckable(True)
        labeled_only_action.setChecked(self.labeled_only_checkbox.isChecked())
        labeled_only_action.triggered.connect(self._set_labeled_only_filter)

    def _on_auto_label_mode_changed(self, _index: int) -> None:
        mode = self.auto_label_mode_combo.currentData()
        if not mode:
            return
        mode = str(mode)
        self._auto_label_mode = mode
        self.auto_label_mode_combo.setToolTip(
            f"Active auto prelabeling: {get_detection_mode_display_name(mode)}"
        )
        self.autoLabelModeChangeRequested.emit(mode)

    def _on_metric_track_changed(self, _index: int) -> None:
        self._metric_track = self._selected_metric_track()
        self._populate_metric_label_combo(preserve_current=False)
        self._update_metric_column_headers()
        self.refresh()

    def _on_metric_label_changed(self, _index: int) -> None:
        self._update_metric_column_headers()
        self.refresh()

    def _show_visible_statistics(self) -> None:
        window = self.window()
        if hasattr(window, "show_files_statistics_for_page"):
            window.show_files_statistics_for_page(self)

    def _toggle_visible_statistics(self) -> None:
        window = self.window()
        if hasattr(window, "toggle_files_statistics_for_page"):
            window.toggle_files_statistics_for_page(self)

    def files_statistics_markdown(self) -> str:
        lines: list[str] = []
        self._append_selected_file_statistics(lines)
        lines.extend(["", "---", ""])
        self._append_visible_file_statistics(lines)
        return "\n".join(lines).strip()

    @staticmethod
    def _labeler_id_from_label_path(label_path: str) -> str | None:
        stem = os.path.splitext(os.path.basename(str(label_path or "")))[0]
        if "__" not in stem:
            return None
        labeler = stem.rsplit("__", 1)[-1].strip()
        return labeler or None

    @staticmethod
    def _format_optional_number(value, fmt: str = ".1f", *, suffix: str = "") -> str:
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            return "-"
        if not math.isfinite(numeric):
            return "-"
        return f"{format(numeric, fmt)}{suffix}"

    @staticmethod
    def _format_optional_int(value, *, suffix: str = "") -> str:
        try:
            numeric = int(value)
        except (TypeError, ValueError):
            return "-"
        return f"{numeric}{suffix}"

    def _selected_file_statistics_context(self) -> tuple[int, str, str, dict | None] | None:
        contexts = self._selected_file_statistics_contexts()
        return contexts[0] if contexts else None

    def _append_selected_file_statistics(self, lines: list[str]) -> None:
        contexts = self._selected_file_statistics_contexts()
        if len(contexts) > 1:
            self._append_file_set_statistics(lines, "# Selected File Set", contexts, count_label="Selected files")
            return
        context = self._selected_file_statistics_context()
        if context is None:
            lines.extend(["# Metadata", "No file selected."])
            return
        _index, file_path, machine, entry = context
        entry = entry if isinstance(entry, dict) else None
        annotation_meta = self._annotation_metadata_for_file(file_path, machine)
        manual_tags = annotation_meta.get("manual_tags") or []
        comment = str(annotation_meta.get("comment") or "").strip()
        source_name = self._selected_label_source_name()
        label_stats = self._get_file_label_stats(file_path, machine, entry)
        available_sets = self._available_label_set_lines(file_path, machine)

        duration = entry.get("duration") if entry is not None else None
        length_text = self._format_optional_int(entry.get("len"), suffix=" Samples") if entry is not None else "-"
        duration_text = self._format_optional_number(duration, ".3f", suffix=" s")
        length_line = length_text
        if duration_text != "-":
            length_line += f" (Calculated: {duration_text})"
        batch_source = str(entry.get("batch_source") or "unknown") if entry is not None else "unknown"
        batch_source_text = "from encoder" if batch_source.startswith("encoder") else "from nominal RPM"

        lines.extend(
            [
                "# Metadata",
                f"File: `{os.path.basename(file_path)}`",
                f"Machine: {machine}",
                "Tags: " + (", ".join(manual_tags) if manual_tags else "-"),
            ]
        )
        if comment:
            lines.append(f"Comment: {comment}")
        lines.extend(
            [
                f"Sample Rate: {self._format_optional_number(entry.get('fs') if entry else None, '.1f', suffix=' Hz')}",
                f"Length: {length_line}",
                f"Nominal RPM: {self._format_optional_number(entry.get('rpm') if entry else None, '.1f')}",
                f"Batches: {self._format_optional_int(entry.get('batches') if entry else None)} (calculated {batch_source_text})",
                f"Number of teeth: {self._format_optional_int(entry.get('num_teeth') if entry else None)}",
                f"Encoder Factor: {self._format_optional_number(entry.get('sensor_factor') if entry else None, '.6f')}",
                "",
                "# Label Statistics",
                "## Label sets available",
            ]
        )
        if available_sets:
            lines.extend(f"- {item}" for item in available_sets)
        else:
            lines.append("- No saved label JSON or imported label source found for this file.")
        default_labeler = get_default_labeler_id() or "-"
        lines.extend(
            [
                "",
                f"## Statistics for label source: {source_name}",
                f"Current labeler ID: `{default_labeler}`",
            ]
        )
        if not self._has_label_source(label_stats):
            lines.append("No labels are available for the selected label source.")
        else:
            self._append_track_statistics(lines, label_stats, "stability", heading_level=3)
            self._append_track_statistics(lines, label_stats, "process", heading_level=3)
        lines.extend(["", "# Misc"])
        self._append_entry_misc_statistics(lines, file_path, machine, entry)

    def _available_label_set_lines(self, file_path: str, machine: str) -> list[str]:
        lines: list[str] = []
        try:
            saved_paths = find_label_json_paths_for_measurement(
                file_path,
                machine,
                output_dir=self._export_dir,
                data_dir=self._data_dir,
            )
        except Exception:
            saved_paths = []
        for path in saved_paths:
            labeler = self._labeler_id_from_label_path(path) or os.path.basename(path)
            lines.append(f"Saved Labels ({labeler})")
        return sorted(dict.fromkeys(lines))

    def _append_entry_misc_statistics(
        self,
        lines: list[str],
        file_path: str,
        machine: str,
        entry: dict | None,
    ) -> None:
        lines.append("## Sampling Observability")
        sampling = get_sampling_observability_for_scan_entry(file_path, machine, entry)
        lines.extend(
            [
                f"Samples/Revolution: {_format_sampling_count_for_markdown(sampling.get('samples_per_revolution'))}",
                f"Samples/Tooth: {_format_sampling_count_for_markdown(sampling.get('samples_per_tooth'))}",
                f"Nyquist: {_format_sampling_frequency_for_markdown(sampling.get('nyquist_hz'))}",
                "",
                "## Nominal RPM vs. Encoder",
            ]
        )
        if not isinstance(entry, dict):
            lines.append("No scan data available.")
            return
        if entry.get("rpm_encoder_ok"):
            encoder_text = (
                f"avg. {self._format_optional_number(entry.get('rpm_encoder_mean'), '.1f')} "
                f"[min. {self._format_optional_number(entry.get('rpm_encoder_min'), '.1f')}, "
                f"max. {self._format_optional_number(entry.get('rpm_encoder_max'), '.1f')}]"
            )
            lines.append(f"Encoder RPM: {encoder_text}")
            if entry.get("rpm_nominal_delta_pct") is not None:
                lines.append(
                    "Deviation from nominal: "
                    f"{self._format_optional_number(entry.get('rpm_nominal_delta_pct'), '+.3f', suffix=' %')}"
                )
        else:
            lines.append(f"No encoder-based RPM available: {entry.get('rpm_encoder_error', 'not available')}")
        lines.extend(["", "## RPM Check"])
        if entry.get("rpm_scan_ok"):
            lines.extend(
                [
                    f"Delta RPM: {self._format_optional_number(entry.get('rpm_delta_pct_est'), '+.3f', suffix=' %')}",
                    f"Trend end/start: {self._format_optional_number(entry.get('rpm_trend_end_start'), '.5f')}",
                    f"Ratio95/5: {self._format_optional_number(entry.get('rpm_ratio_95_5'), '.5f')}",
                    f"Active windows: {self._format_optional_int(entry.get('rpm_active_windows'))}",
                    f"Significant: {'yes' if entry.get('rpm_change_significant') else 'no'}",
                ]
            )
        else:
            lines.append(f"No robust estimate: {entry.get('rpm_scan_error', 'not available')}")

    def _append_visible_file_statistics(self, lines: list[str]) -> None:
        self._append_file_set_statistics(
            lines,
            "# Visible File Set",
            self._visible_entries,
            count_label="Visible files",
            empty_text="No files are visible for the current filter.",
        )

    def _append_file_set_statistics(
        self,
        lines: list[str],
        title: str,
        entries: list[tuple[int, str, str, dict | None]],
        *,
        count_label: str,
        empty_text: str = "No files selected.",
    ) -> None:
        lines.append(title)
        if not entries:
            lines.append(empty_text)
            return
        stability_stats = self._summarize_label_stats_for_entries(entries, "stability")
        process_stats = self._summarize_label_stats_for_entries(entries, "process")
        source_name = self._selected_label_source_name()
        lines.extend(
            [
                f"{count_label}: {stability_stats['visible_count']}",
                f"Scanned: {stability_stats['scanned_visible_count']}",
                f"Not scanned: {stability_stats['unscanned_visible_count']}",
                f"Total scanned duration: {float(stability_stats['all_duration_s']):.3f} s",
                f"Label source: {source_name}",
                f"Files with selected source: {stability_stats['labeled_count']}",
                "",
                "## Label Statistics",
            ]
        )
        self._append_track_statistics(lines, stability_stats, "stability", heading_level=3)
        self._append_track_statistics(lines, process_stats, "process", heading_level=3)
        sampling = stability_stats.get("sampling_observability") or {}
        if any(sampling.get(key) for key in ("samples_per_revolution", "samples_per_tooth", "nyquist_hz")):
            lines.extend(
                [
                    "",
                    "## Sampling Observability",
                    "Samples/Revolution: "
                    + self._format_distribution(sampling.get("samples_per_revolution"), decimals=2),
                    "Samples/Tooth: "
                    + self._format_distribution(sampling.get("samples_per_tooth"), decimals=2),
                    "Nyquist: "
                    + self._format_frequency_distribution(sampling.get("nyquist_hz")),
                ]
            )

    def _track_average_confidence(self, stats: dict, track: str) -> float | None:
        duration_map = stats.get("label_duration_s", {})
        confidence_map = stats.get("label_avg_confidence", {})
        weighted = 0.0
        total = 0.0
        for label_id, _name in label_metric_options(track):
            key = label_metric_key(track, label_id)
            duration = self._finite_float(duration_map.get(key)) or 0.0
            confidence = self._finite_float(confidence_map.get(key))
            if duration <= 0.0 or confidence is None:
                continue
            weighted += duration * confidence
            total += duration
        if total <= 0.0:
            return None
        return float(weighted / total)

    def _append_track_statistics(
        self,
        lines: list[str],
        stats: dict,
        track: str,
        *,
        heading_level: int,
    ) -> None:
        title = label_metric_track_display_name(track)
        prefix = "#" * int(heading_level) # for markdown heading
        track_segments = "-"
        segment_map = stats.get("track_segment_count", {})
        if isinstance(segment_map, dict) and segment_map.get(track) is not None:
            track_segments = str(int(segment_map.get(track, 0) or 0))
        avg_conf = self._track_average_confidence(stats, track)
        avg_conf_text = f"{avg_conf:.4f}" if avg_conf is not None else "-"
        lines.extend(
            [
                "",
                "",
                f"{prefix} {title} segments: {track_segments}",
                f"{prefix} Avg. {title.lower()} confidence: {avg_conf_text}",
                f"{prefix} {title} shares in %:",
                "",
            ]
        )
        share_map = stats.get("label_share_pct", {}) if isinstance(stats, dict) else {}
        conf_map = stats.get("label_avg_confidence", {}) if isinstance(stats, dict) else {}
        for label_id, label_name in label_metric_options(track):
            key = label_metric_key(track, label_id)
            share = self._finite_float(share_map.get(key))
            confidence = self._finite_float(conf_map.get(key))
            share_text = f"{float(share or 0.0):5.1f}"
            conf_text = f"{confidence:.3f}" if confidence is not None else "-"
            lines.append(f"- {label_name}: {share_text} % (avg. confidence: {conf_text})")

    def _show_header_context_menu(self, pos: QtCore.QPoint) -> None:
        header = self.table.horizontalHeader()
        logical_index = header.logicalIndexAt(pos)
        menu = QtWidgets.QMenu(self)
        self._add_column_visibility_context_actions(menu)
        if logical_index == LABEL_COLUMN_INDEX:
            menu.addSeparator()
            self._add_label_source_context_actions(menu)
            labeled_only_action = menu.addAction("Only files with selected label source")
            labeled_only_action.setCheckable(True)
            labeled_only_action.setChecked(self.labeled_only_checkbox.isChecked())
            labeled_only_action.triggered.connect(self._set_labeled_only_filter)
        elif logical_index in METRIC_CONTEXT_COLUMNS:
            menu.addSeparator()
            self._add_metric_context_actions(menu, column=logical_index)
            menu.addSeparator()
            self._add_label_source_context_actions(menu)
        elif logical_index == LABEL_AGREEMENT_COLUMN_INDEX:
            menu.addSeparator()
            self._add_agreement_source_context_actions(menu)
        menu.exec(header.mapToGlobal(pos))

    def _show_file_context_menu(self, pos: QtCore.QPoint) -> None:
        row = self.table.rowAt(pos.y())
        column = self.table.columnAt(pos.x())
        if row < 0:
            return
        original_index = self._row_original_index(row)
        if original_index is None:
            return
        file_index = int(original_index)
        if file_index < 0 or file_index >= len(self.file_list):
            return

        selected_rows = {model_index.row() for model_index in self.table.selectionModel().selectedRows()}
        if row not in selected_rows:
            self.table.selectRow(row)
        selected_indices = self._selected_original_indices()
        if file_index not in selected_indices:
            selected_indices = [file_index]
        file_path = os.path.abspath(self.file_list[file_index])

        machine = get_cached_machine(
            self._metadata_cache,
            self._machine_cache,
            file_path,
            data_dir=self._data_dir,
        )
        menu = self._build_file_context_menu(
            file_index=file_index,
            file_path=file_path,
            machine_name=machine,
            column=column,
            selected_indices=selected_indices,
        )
        menu.exec(self.table.viewport().mapToGlobal(pos))

    def _build_file_context_menu(
        self,
        *,
        file_index: int,
        file_path: str,
        machine_name: str,
        column: int,
        selected_indices: list[int] | None = None,
    ) -> QtWidgets.QMenu:
        menu = QtWidgets.QMenu(self)
        selected_indices = list(selected_indices or [int(file_index)])
        selected_count = len(selected_indices)
        open_action = menu.addAction("Open File")
        open_action.triggered.connect(
            lambda _checked=False, index=int(file_index): self.fileActivated.emit(index)
        )
        stats_label = "Show Statistics for Selected Files" if selected_count > 1 else "Show Statistics"
        statistics_action = menu.addAction(stats_label)
        statistics_action.triggered.connect(self._show_visible_statistics)
        tag_action = menu.addAction(
            f"Set Tags for {selected_count} File{'s' if selected_count != 1 else ''}..."
        )
        tag_action.triggered.connect(
            lambda _checked=False, indices=list(selected_indices): self._set_tags_for_file_indices(indices)
        )
        if selected_count > 1:
            export_action = menu.addAction("Export Selected Labels…")
            export_action.triggered.connect(
                lambda _checked=False, indices=list(selected_indices): self._export_selected_labels(
                    indices
                )
            )

        menu.addSeparator()
        if selected_count == 1:
            similar_action = menu.addAction(f"Show Similar to {os.path.basename(file_path)}")
            similar_action.setToolTip(
                "Use this file implicitly as the fixed comparison measurement and show compatible files."
            )
            similar_action.triggered.connect(
                lambda _checked=False, index=int(file_index): self.set_file_set_mode(
                    FILE_SET_SIMILAR,
                    anchor_index=index,
                )
            )
            similar_labeled_action = menu.addAction(
                f"Show Similar (labeled) to {os.path.basename(file_path)}"
            )
            similar_labeled_action.setToolTip(
                "Show only compatible files that contain the label source selected on the Files page."
            )
            similar_labeled_action.triggered.connect(
                lambda _checked=False, index=int(file_index): self.set_file_set_mode(
                    FILE_SET_SIMILAR_LABELED,
                    anchor_index=index,
                )
            )
        reference_files_action = menu.addAction("Show Reference Files")
        reference_files_action.triggered.connect(
            lambda _checked=False: self.set_file_set_mode(FILE_SET_REFERENCES)
        )
        if self._file_set_mode != FILE_SET_ALL:
            all_files_action = menu.addAction("Show All Files on Files Page")
            all_files_action.triggered.connect(
                lambda _checked=False: self.set_file_set_mode(FILE_SET_ALL)
            )

        menu.addSeparator()
        reveal_action = menu.addAction("Show in Folder")
        reveal_action.triggered.connect(
            lambda _checked=False, path=file_path: self._show_file_in_folder(path)
        )
        label_path = self._find_label_source_path_cached(file_path, machine_name)
        if label_path is not None:
            reveal_label_action = menu.addAction("Show Label in Folder")
            reveal_label_action.triggered.connect(
                lambda _checked=False, path=label_path: self._show_file_in_folder(path)
            )
        if column == LABEL_COLUMN_INDEX:
            menu.addSeparator()
            self._add_label_source_context_actions(menu)
        elif column in METRIC_CONTEXT_COLUMNS:
            menu.addSeparator()
            self._add_metric_context_actions(menu, column=column)
            self._add_label_source_context_actions(menu)
        elif column == LABEL_AGREEMENT_COLUMN_INDEX:
            menu.addSeparator()
            self._add_agreement_source_context_actions(menu)
        return menu

    def _selected_exchange_file_paths(self, indices=None) -> list[str]:
        if isinstance(indices, bool):
            indices = None
        selected_indices = (
            list(indices)
            if indices is not None
            else self._selected_original_indices()
        )
        return [
            os.path.abspath(self.file_list[index])
            for index in selected_indices
            if 0 <= int(index) < len(self.file_list)
        ]

    def _confirm_bundle_export_preflight(self, preflight) -> bool:
        dialog = QtWidgets.QDialog(self)
        dialog.setWindowTitle("Export Selected Labels")
        layout = QtWidgets.QVBoxLayout(dialog)
        layout.addWidget(
            QtWidgets.QLabel(
                "Only label sets belonging to the active labeler are exported."
            )
        )
        table = QtWidgets.QTableWidget(len(preflight.rows), 6, dialog)
        table.setHorizontalHeaderLabels(
            [
                "Filename",
                "SHA-256",
                "Label status",
                "Process segments",
                "Stability segments",
                "Export status",
            ]
        )
        for row_index, row in enumerate(preflight.rows):
            values = (
                row.filename,
                row.source_checksum_sha256 or "-",
                row.label_status,
                str(row.process_segment_count),
                str(row.stability_segment_count),
                row.export_status,
            )
            for column, value in enumerate(values):
                table.setItem(row_index, column, QtWidgets.QTableWidgetItem(value))
        table.resizeColumnsToContents()
        table.horizontalHeader().setStretchLastSection(True)
        layout.addWidget(table)
        skip_checkbox = QtWidgets.QCheckBox(
            "Skip files marked as not exportable.", dialog
        )
        skip_checkbox.setVisible(preflight.skipped_count > 0)
        layout.addWidget(skip_checkbox)
        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel,
            parent=dialog,
        )
        ok_button = buttons.button(QtWidgets.QDialogButtonBox.Ok)
        ok_button.setEnabled(
            preflight.exportable_count > 0 and preflight.skipped_count == 0
        )
        skip_checkbox.toggled.connect(
            lambda checked: ok_button.setEnabled(
                preflight.exportable_count > 0
                and (preflight.skipped_count == 0 or checked)
            )
        )
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        return dialog.exec() == QtWidgets.QDialog.Accepted

    def _choose_duplicate_export_sources(self, preflight) -> dict[str, str] | None:
        choices: dict[str, str] = {}
        for checksum, paths in preflight.duplicate_hashes.items():
            labels = [os.path.basename(path) + " — " + path for path in paths]
            selected, accepted = QtWidgets.QInputDialog.getItem(
                self,
                "Duplicate Source Bytes",
                f"Choose one file for SHA-256 {checksum}:",
                labels,
                0,
                False,
            )
            if not accepted:
                return None
            choices[checksum] = paths[labels.index(selected)]
        return choices

    @QtCore.Slot()
    def _export_selected_labels(self, indices=None) -> None:
        file_paths = self._selected_exchange_file_paths(indices)
        if not file_paths:
            QtWidgets.QMessageBox.information(
                self, "Export Selected Labels", "Select at least one measurement file."
            )
            return
        labeler_id = get_default_labeler_id()
        if not labeler_id:
            QtWidgets.QMessageBox.warning(
                self, "Export Selected Labels", "Configure an active labeler ID first."
            )
            return
        try:
            preflight = preflight_label_bundle_export(
                file_paths,
                labeler_id=labeler_id,
                output_dir=self._export_dir,
                data_dir=self._data_dir,
            )
            if not self._confirm_bundle_export_preflight(preflight):
                return
            choices = self._choose_duplicate_export_sources(preflight)
            if choices is None:
                return
            bundle = build_bundle_from_preflight(
                preflight,
                selected_file_by_hash=choices,
                confirm_skip_unexportable=True,
            )
            suggested = default_label_bundle_filename(labeler_id)
            target, _selected_filter = QtWidgets.QFileDialog.getSaveFileName(
                self,
                "Export Label Bundle",
                suggested,
                "JSON files (*.json)",
            )
            if not target:
                return
            overwrite = False
            if os.path.exists(target):
                answer = QtWidgets.QMessageBox.question(
                    self,
                    "Replace Label Bundle",
                    "The selected file exists. Replace it and keep a .bak backup?",
                    QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
                    QtWidgets.QMessageBox.No,
                )
                if answer != QtWidgets.QMessageBox.Yes:
                    return
                overwrite = True
            write_label_bundle(target, bundle, overwrite=overwrite)
        except (DataExchangeValidationError, OSError, ValueError) as exc:
            QtWidgets.QMessageBox.warning(self, "Export Failed", str(exc))
            return
        self.statusMessage.emit(
            f"Exported {len(bundle['measurements'])} label set(s) to {os.path.basename(target)}."
        )

    def _resolve_import_decisions(self, bundle, project_files):
        target_choices: dict[str, str] = {}
        conflict_resolutions: dict[str, str] = {}
        initial = plan_label_bundle_import(
            bundle,
            project_files,
            output_dir=self._export_dir,
            data_dir=self._data_dir,
        )
        for action in initial.actions:
            if action.action == "duplicate_target":
                candidates = [
                    path
                    for path in project_files
                    if compute_file_sha256(path) == action.checksum
                ]
                labels = [os.path.basename(path) + " — " + path for path in candidates]
                selected, accepted = QtWidgets.QInputDialog.getItem(
                    self,
                    "Duplicate Local Measurement",
                    f"Choose the target for {action.checksum}:",
                    labels,
                    0,
                    False,
                )
                if not accepted:
                    return None
                target_choices[action.checksum] = candidates[labels.index(selected)]
            elif action.action == "conflict":
                answer = QtWidgets.QMessageBox.question(
                    self,
                    "Label Conflict",
                    f"{action.bundle_filename}\n{action.checksum}\n\n"
                    "Replace the different local label set? Choose No to discard the incoming one.",
                    QtWidgets.QMessageBox.Yes
                    | QtWidgets.QMessageBox.No
                    | QtWidgets.QMessageBox.Cancel,
                    QtWidgets.QMessageBox.Cancel,
                )
                if answer == QtWidgets.QMessageBox.Cancel:
                    return None
                conflict_resolutions[action.checksum] = (
                    "replace" if answer == QtWidgets.QMessageBox.Yes else "discard"
                )
        # Duplicate selection can reveal a conflict, so plan once more before
        # applying conflict choices and prompt for any newly visible conflict.
        intermediate = plan_label_bundle_import(
            bundle,
            project_files,
            output_dir=self._export_dir,
            data_dir=self._data_dir,
            target_file_by_hash=target_choices,
            conflict_resolutions=conflict_resolutions,
        )
        for action in intermediate.actions:
            if action.action != "conflict" or action.checksum in conflict_resolutions:
                continue
            answer = QtWidgets.QMessageBox.question(
                self,
                "Label Conflict",
                f"{action.bundle_filename}\n{action.checksum}\n\nReplace the local label set?",
                QtWidgets.QMessageBox.Yes
                | QtWidgets.QMessageBox.No
                | QtWidgets.QMessageBox.Cancel,
                QtWidgets.QMessageBox.Cancel,
            )
            if answer == QtWidgets.QMessageBox.Cancel:
                return None
            conflict_resolutions[action.checksum] = (
                "replace" if answer == QtWidgets.QMessageBox.Yes else "discard"
            )
        return target_choices, conflict_resolutions

    @QtCore.Slot()
    def _import_label_bundle(self) -> None:
        source, _selected_filter = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Import Label Bundle",
            "",
            "JSON files (*.json)",
        )
        if not source:
            return
        project_files = [os.path.abspath(path) for path in self.file_list]
        try:
            bundle = read_label_bundle(source)
            decisions = self._resolve_import_decisions(bundle, project_files)
            if decisions is None:
                return
            target_choices, conflict_resolutions = decisions
            plan = plan_label_bundle_import(
                bundle,
                project_files,
                output_dir=self._export_dir,
                data_dir=self._data_dir,
                target_file_by_hash=target_choices,
                conflict_resolutions=conflict_resolutions,
            )
            if not plan.valid:
                errors = "\n".join(
                    action.message or action.action
                    for action in plan.actions
                    if action.action in {"error", "conflict", "duplicate_target"}
                )
                raise DataExchangeValidationError(errors or "The import plan is invalid.")
            summary = commit_label_bundle_import(plan)
        except (DataExchangeValidationError, OSError, ValueError) as exc:
            QtWidgets.QMessageBox.warning(self, "Import Failed", str(exc))
            return
        self._clear_file_page_caches()
        self.refresh()
        summary_text = "\n".join(
            f"{key}: {value}"
            for key, value in summary.items()
        )
        detail_lines = [
            f"{action.action}: {action.bundle_filename} — {action.checksum}"
            for action in plan.actions
            if action.action in {"missing", "error"}
        ]
        if detail_lines:
            summary_text += "\n\n" + "\n".join(detail_lines)
        QtWidgets.QMessageBox.information(
            self,
            "Label Bundle Import Complete",
            f"Bundle: {os.path.basename(source)}\n\n{summary_text}",
        )

    def _set_tags_for_file_indices(self, indices: list[int]) -> None:
        contexts = [
            context
            for index in indices
            for context in [self._context_for_original_index(index)]
            if context is not None
        ]
        if not contexts:
            return

        labeler_id = get_default_labeler_id()
        writable: list[tuple[str, dict]] = []
        for _index, file_path, machine, _entry in contexts:
            meta = self._annotation_metadata_for_file(file_path, machine)
            path = str(meta.get("path") or "")
            if path.lower().endswith(".json") and os.path.isfile(path):
                writable.append((path, meta))

        if not writable:
            QtWidgets.QMessageBox.information(
                self,
                "Set Tags",
                "No saved annotation JSON was found for the selected file(s).",
            )
            return

        all_tag_sets = [set(meta.get("manual_tags") or []) for _path, meta in writable]
        common_tags = set.intersection(*all_tag_sets) if all_tag_sets else set()

        dialog = QtWidgets.QDialog(self)
        dialog.setWindowTitle("Set File Tags")
        layout = QtWidgets.QVBoxLayout(dialog)
        description = QtWidgets.QLabel(
            f"Set manual tags for {len(writable)} of {len(contexts)} selected file(s). "
            "The selected tags replace the current manual tag set in each saved annotation JSON."
        )
        description.setWordWrap(True)
        layout.addWidget(description)

        checkboxes: dict[str, QtWidgets.QCheckBox] = {}
        opposites = {
            "relevant": "irrelevant",
            "irrelevant": "relevant",
            "usable": "unusable",
            "unusable": "usable",
        }
        populating_tags = {"value": True}

        def _on_tag_toggled(tag: str, checked: bool) -> None:
            if populating_tags["value"] or not checked:
                return
            opposite = opposites.get(tag)
            if opposite not in checkboxes:
                return
            blocker = QtCore.QSignalBlocker(checkboxes[opposite])
            checkboxes[opposite].setChecked(False)
            del blocker

        for tag in MANUAL_FILE_TAGS:
            display_name = "Reference File" if tag == "reference" else tag.title()
            checkbox = QtWidgets.QCheckBox(display_name, dialog)
            checkbox.setChecked(tag in common_tags)
            checkboxes[tag] = checkbox
            layout.addWidget(checkbox)
            checkbox.toggled.connect(
                lambda checked=False, current_tag=tag: _on_tag_toggled(current_tag, bool(checked))
            )
        populating_tags["value"] = False

        button_box = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel,
            parent=dialog,
        )
        layout.addWidget(button_box)
        button_box.accepted.connect(dialog.accept)
        button_box.rejected.connect(dialog.reject)
        if dialog.exec() != QtWidgets.QDialog.Accepted:
            return

        selected_tags = [tag for tag, checkbox in checkboxes.items() if checkbox.isChecked()]
        updated = 0
        failed = 0
        for path, _meta in writable:
            try:
                update_file_tags_in_annotation_json(path, selected_tags, labeler_id=labeler_id)
            except Exception:  # noqa: BLE001 - keep one bad JSON from blocking the rest.
                failed += 1
                continue
            updated += 1
        self._clear_file_page_caches()
        self.refresh()
        message = f"Updated tags for {updated} file(s)."
        skipped = len(contexts) - len(writable)
        if skipped:
            message += f" {skipped} file(s) had no saved annotation JSON."
        if failed:
            message += f" {failed} update(s) failed."
        window = self.window()
        if hasattr(window, "statusBar"):
            window.statusBar().showMessage(message, 5000)

    def _show_file_in_folder(self, file_path: str) -> None:
        normalized = os.path.abspath(str(file_path or ""))
        if not normalized:
            return
        if sys.platform == "darwin":
            subprocess.run(["open", "-R", normalized], check=False)
            return
        if sys.platform.startswith("win"):
            subprocess.run(["explorer", f"/select,{os.path.normpath(normalized)}"], check=False)
            return
        folder = normalized if os.path.isdir(normalized) else os.path.dirname(normalized)
        QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(folder))

    @staticmethod
    def _finite_float(value) -> float | None:
        """Return a finite float for numeric summary metrics, otherwise ``None``."""

        try:
            numeric = float(value)
        except (TypeError, ValueError):
            return None
        return numeric if math.isfinite(numeric) else None

    @classmethod
    def _numeric_distribution(cls, values: list[float]) -> dict | None:
        """Summarize a numeric list without exposing raw per-file data in the dialog."""

        clean = sorted(
            value
            for value in (cls._finite_float(item) for item in values)
            if value is not None
        )
        if not clean:
            return None
        return {
            "count": len(clean),
            "min": clean[0],
            "median": float(median(clean)),
            "max": clean[-1],
        }

    @staticmethod
    def _format_distribution(distribution: dict | None, *, decimals: int = 2, unit: str = "") -> str:
        """Format median/min/max summaries consistently for the statistics dialog."""

        if not distribution:
            return "-"
        median_value = float(distribution["median"])
        min_value = float(distribution["min"])
        max_value = float(distribution["max"])
        return (
            f"median {median_value:.{decimals}f}{unit} "
            f"[min {min_value:.{decimals}f}{unit}, max {max_value:.{decimals}f}{unit}]"
        )

    @classmethod
    def _format_frequency_distribution(cls, distribution: dict | None) -> str:
        """Format frequency distributions in Hz or kHz depending on the observed range."""

        if not distribution:
            return "-"
        max_value = abs(float(distribution["max"]))
        if max_value >= 1000.0:
            scaled = {
                key: (float(value) / 1000.0 if key in {"min", "median", "max"} else value)
                for key, value in distribution.items()
            }
            return cls._format_distribution(scaled, decimals=2, unit=" kHz")
        return cls._format_distribution(distribution, decimals=1, unit=" Hz")

    def _summarize_visible_label_stats(self, track: str | None = None) -> dict:
        return self._summarize_label_stats_for_entries(self._visible_entries, track)

    def _summarize_label_stats_for_entries(
        self,
        entries: list[tuple[int, str, str, dict | None]],
        track: str | None = None,
    ) -> dict:
        current_track = str(track or self._selected_metric_track())
        metric_keys = [label_metric_key(current_track, label_id) for label_id, _name in label_metric_options(current_track)]
        label_duration_s = {metric_key: 0.0 for metric_key in metric_keys}
        label_conf_weighted_duration = {metric_key: 0.0 for metric_key in metric_keys}
        sampling_values = {
            "samples_per_revolution": [],
            "samples_per_tooth": [],
            "nyquist_hz": [],
        }
        summary = {
            "visible_count": 0,
            "scanned_visible_count": 0,
            "unscanned_visible_count": 0,
            "all_segment_count": 0,
            "all_duration_s": 0.0,
            "labeled_count": 0,
            "labeled_unscanned_count": 0,
            "segment_count": 0,
            "track_segment_count": {current_track: 0},
            "total_duration_s": 0.0,
            "selected_track_duration_s": 0.0,
            "avg_confidence": None,
            "label_share_pct": {metric_key: 0.0 for metric_key in metric_keys},
            "label_avg_confidence": {metric_key: None for metric_key in metric_keys},
            "confidence_is_synthetic": False,
            "sampling_observability": {},
        }
        conf_weighted_duration = 0.0

        for _original_index, file_path, machine_name, entry in entries:
            summary["visible_count"] += 1
            if isinstance(entry, dict):
                summary["scanned_visible_count"] += 1
                summary["all_segment_count"] += int(entry.get("batches", 0) or 0)
                summary["all_duration_s"] += float(entry.get("duration", 0.0) or 0.0)
                sampling = get_sampling_observability_for_scan_entry(file_path, machine_name, entry)
                for key in sampling_values:
                    value = self._finite_float(sampling.get(key))
                    if value is not None:
                        sampling_values[key].append(value)
            else:
                summary["unscanned_visible_count"] += 1

            label_stats = self._get_file_label_stats(file_path, machine_name, entry)
            if not self._has_label_source(label_stats):
                continue

            summary["labeled_count"] += 1
            if not isinstance(entry, dict):
                summary["labeled_unscanned_count"] += 1
            summary["segment_count"] += int(label_stats.get("segments", 0) or 0)
            track_segment_map = label_stats.get("track_segment_count", {})
            if isinstance(track_segment_map, dict):
                summary["track_segment_count"][current_track] += int(track_segment_map.get(current_track, 0) or 0)
            duration_s = float(label_stats.get("total_duration_s", 0.0) or 0.0)
            summary["total_duration_s"] += duration_s
            track_duration_map = label_stats.get("track_total_duration_s", {})
            track_duration_s = track_duration_map.get(current_track)
            if track_duration_s is None:
                track_duration_s = duration_s
            track_duration_s = float(track_duration_s or 0.0)
            summary["selected_track_duration_s"] += track_duration_s

            avg_conf = label_stats.get("avg_confidence")
            if avg_conf is not None and duration_s > 0:
                conf_weighted_duration += float(avg_conf) * duration_s

            share_pct = label_stats.get("label_share_pct", {})
            label_avg_conf = label_stats.get("label_avg_confidence", {})
            label_duration_map = label_stats.get("label_duration_s", {})
            for label_id, _name in label_metric_options(current_track):
                metric_key = label_metric_key(current_track, label_id)
                fallback_key = legacy_label_metric_key_for_track_label(current_track, label_id)
                share_value = share_pct.get(metric_key)
                avg_label_conf = label_avg_conf.get(metric_key)
                label_duration_value = label_duration_map.get(metric_key)
                if share_value is None and fallback_key is not None:
                    share_value = share_pct.get(fallback_key, 0.0)
                if avg_label_conf is None and fallback_key is not None:
                    avg_label_conf = label_avg_conf.get(fallback_key)
                if label_duration_value is None and fallback_key is not None:
                    label_duration_value = label_duration_map.get(fallback_key)
                if label_duration_value is None:
                    label_duration = track_duration_s * float(share_value or 0.0) / 100.0
                else:
                    label_duration = float(label_duration_value or 0.0)
                label_duration_s[metric_key] += label_duration
                if avg_label_conf is not None and label_duration > 0:
                    label_conf_weighted_duration[metric_key] += float(avg_label_conf) * label_duration

        total_duration_s = float(summary["total_duration_s"])
        if total_duration_s > 0:
            summary["avg_confidence"] = float(conf_weighted_duration / total_duration_s)
        selected_track_duration_s = float(summary["selected_track_duration_s"])
        if selected_track_duration_s > 0:
            summary["label_share_pct"] = {
                metric_key: float(label_duration_s[metric_key] / selected_track_duration_s * 100.0)
                for metric_key in metric_keys
            }
        summary["label_avg_confidence"] = {
            metric_key: (
                float(label_conf_weighted_duration[metric_key] / label_duration_s[metric_key])
                if label_duration_s[metric_key] > 0
                else None
            )
            for metric_key in metric_keys
        }
        summary["sampling_observability"] = {
            key: self._numeric_distribution(values)
            for key, values in sampling_values.items()
        }
        return summary
