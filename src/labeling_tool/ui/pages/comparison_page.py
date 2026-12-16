# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Comparison page for the native Qt UI.

The Comparison page lets the user compare multiple label sources side-by-side:
saved user label sets, imported CSVs, algorithm outputs, and the current
workspace state. It is structured around three secondary tabs:

* **Gantt** - acceleration context on top, stacked source lanes below, with a
  Stability/Process mode toggle and per-row dropdown selectors. A `+ Add`
  button adds extra lanes; each row carries an ``x`` button to remove it.
* **Confusion Matrix** - confusion matrix for any pair of selected sources.
* **Label Agreement Plot** - timeline of agreement/disagreement plus a
  per-pair agreement table.

Pressing ``I`` while this page is active opens the *Comparison Statistics*
side panel on the right - distinct from the regular *Segment Statistics*
panel used on the Dashboard and Analysis pages.

The page also keeps the legacy source preview/apply workflow at the bottom:
a source list, an "Apply Current Labels" button, and a details text panel.
"""

from __future__ import annotations

from collections import Counter

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from labeling_tool.label_state import (
    UNLABELED_LABEL_NAME,
    is_unlabeled_label,
)
from labeling_tool.services.label_source_engine import (
    CURRENT_LABEL_SOURCE_ID,
    ROLE_DISPLAY_NAMES,
    STORAGE_DISPLAY_NAMES,
    clear_label_source_cache,
    format_label_source_badges,
    format_label_source_list_text,
    format_label_source_result_display_name,
    list_label_sources,
    record_label_source_application,
    resolve_label_source,
)
from labeling_tool.ml.postprocessing_override import (
    format_postprocessing_details,
)
from labeling_tool.ui.background_tasks import (
    get_background_task_manager,
)
from labeling_tool.ui.constants import (
    CONFIDENCE_COLORS,
    CONFIDENCE_COMBO_TOOLTIP,
    CONFIDENCE_LEVELS,
    LABEL_COLOR_MAP,
    PAGE_TITLE_STYLE,
    format_confidence_level_label,
)
from labeling_tool.ui.dialogs.segment_statistics_dialog import (
    refresh_segment_statistics_dialog,
)
from labeling_tool.ui.pages.dashboard_page import DashboardPage
from labeling_tool.ui.label_display import label_name
from labeling_tool.ui.widgets import (
    AgreementTimelineWidget,
    LabelComparisonTimelineWidget,
    MaximizablePanel,
    OverviewPlotWidget,
)
from labeling_tool.ui.widgets.label_comparison_widget import (
    build_comparison_source_view,
    build_confusion_matrix,
    build_label_comparison_stats,
    comparison_track_title,
    normalize_comparison_track,
)


def _centered_table_item(text: str) -> QtWidgets.QTableWidgetItem:
    """Return a non-editable, center-aligned table cell."""

    item = QtWidgets.QTableWidgetItem(text)
    item.setTextAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
    return item


class _LabelSourceResolveWorker(QtCore.QObject):
    """Resolve one built-in or extension label source off the GUI thread.

    Live resolution can run model inference over the full measurement and
    must not block the UI. The worker only reads document fields that are
    immutable after loading (signals, fs, rpm, metadata); results carry the
    page's source generation so stale completions are discarded.
    """

    finished = QtCore.Signal(str, int, object)
    failed = QtCore.Signal(str, int, str)

    def __init__(self, document, source_id: str, generation: int, parent=None) -> None:
        super().__init__(parent)
        self._document = document
        self._source_id = str(source_id)
        self._generation = int(generation)
        self._cancel_requested = False

    def request_cancel(self) -> None:
        self._cancel_requested = True

    def is_cancel_requested(self) -> bool:
        return bool(self._cancel_requested)

    @QtCore.Slot()
    def run(self) -> None:
        try:
            result = resolve_label_source(
                self._document,
                self._source_id,
                cancel_callback=self.is_cancel_requested,
            )
        except InterruptedError:
            self.failed.emit(
                self._source_id,
                self._generation,
                "Source computation canceled.",
            )
            return
        except Exception as exc:  # noqa: BLE001 - reported per source in the UI.
            self.failed.emit(self._source_id, self._generation, str(exc))
            return
        self.finished.emit(self._source_id, self._generation, result)


class ComparisonPage(DashboardPage):
    """Comparison page - inherits the selection/zoom/batch toolbar from the dashboard.

    The dashboard parent owns: ``overview_view``, ``label_tracks_view``, the
    selection toolbar widgets (start/end spins, batch controls, axis checkboxes,
    track combo, confidence combo, undo/redo/save buttons), and a long list of
    shortcut/event-handling methods. We override ``_build_ui`` to assemble a
    different page layout, but we keep the parent's attribute names so the
    inherited methods (selection sync, batch switching, label editing, ...)
    keep working unchanged.
    """

    labelsChanged = QtCore.Signal()

    # construction

    def __init__(self, parent=None):
        # Preview state: when a non-current source is selected, its labels are
        # mirrored locally and the overview shows the preview overlay.
        self.source_results: dict[str, object] = {}
        self._source_order: list[str] = []
        self._source_descriptors: dict[str, object] = {}
        self._source_errors: dict[str, str] = {}
        self._sources_document_id: int | None = None
        # Track the document generation so stale lookup results can be discarded.
        self._pending_source_ids: set[str] = set()
        self._pending_source_workers: dict[tuple[int, str], _LabelSourceResolveWorker] = {}
        self._source_generation = 0
        self._apply_source_after_resolve: str | None = None
        self.preview_source_id: str | None = None
        self.preview_source_name: str | None = None
        self.preview_source_result = None
        self.preview_labels: np.ndarray | None = None
        self.preview_confidence: np.ndarray | None = None
        self._preview_original_labels: np.ndarray | None = None
        self._preview_original_confidence: np.ndarray | None = None
        self.preview_undo_stack: list[tuple[int, int, object, object]] = []
        self.preview_redo_stack: list[tuple[int, int, object, object]] = []

        # Use the dashboard's active track so the track selector and T agree.
        self._comparison_source_combos: list[QtWidgets.QComboBox] = []
        # Hold strong references to per-row delete buttons so they survive
        # layout rebuilds without the C++ side being destroyed early.
        self._comparison_source_remove_buttons: list[QtWidgets.QToolButton] = []
        self._comparison_source_labels: list[QtWidgets.QLabel] = []

        super().__init__(parent)

    @property
    def _comparison_track(self) -> str:
        """Track used by the Gantt lanes, matrix, agreement and statistics views.

        Always mirrors :pyattr:`active_label_track` so the single Track combo
        (and the T keyboard shortcut inherited from the dashboard) drives
        every comparison view at once. Normalised via
        :func:`normalize_comparison_track` to guard against unexpected values
        getting in from saved settings.
        """

        return normalize_comparison_track(getattr(self, "active_label_track", "stability"))

    def _performance_page_label(self) -> str:
        return "Comparison"

    # The page is busier than the dashboard - allow somewhat larger selections
    # before the warning fires, since we mostly drive aggregated views here.
    def _selection_guard_plot_factor(self) -> int:
        visible_axis_count = max(1, sum(1 for visible in self.visible_axes.values() if visible))
        return visible_axis_count + 1

    # hooks from the dashboard parent

    def _sync_label_tracks_to_overview(self) -> None:
        """Keep the Gantt lanes and the Agreement timeline aligned with the overview."""

        super()._sync_label_tracks_to_overview()
        if self.document is None:
            return
        # The Agreement tab uses an independent widget; mirror the same
        # viewport state to keep its time axis identical to the Gantt lanes.
        if hasattr(self, "agreement_timeline_view"):
            x_min, x_max = self.overview_view.viewRange()[0]
            self.agreement_timeline_view.set_view_range(float(x_min), float(x_max))
            bounds = self.overview_view.data_viewport_x_bounds()
            if bounds is not None:
                self.agreement_timeline_view.set_plot_viewport_x_bounds(*bounds)
            if self._last_crosshair_time_s is None:
                self.agreement_timeline_view.clear_synced_time_cursor()
            else:
                self.agreement_timeline_view.set_synced_time_cursor(float(self._last_crosshair_time_s))

    def _set_label_tracks_time_cursor(self, time_s: float) -> None:
        super()._set_label_tracks_time_cursor(time_s)
        if hasattr(self, "agreement_timeline_view"):
            self.agreement_timeline_view.set_synced_time_cursor(float(time_s))

    def _clear_label_tracks_hover_status(self) -> None:
        super()._clear_label_tracks_hover_status()
        if hasattr(self, "agreement_timeline_view"):
            self.agreement_timeline_view.clear_hover_status()

    def _sync_selection_visuals(self) -> None:
        super()._sync_selection_visuals()
        if hasattr(self, "agreement_timeline_view"):
            self.agreement_timeline_view.set_selection(self.current_selection)

    # layout

    def _build_ui(self) -> None:
        """Assemble the page widgets.

        Layout (top → bottom):
            * Title
            * Header row (file label, mode/zoom/statistics buttons, status)
            * Preview state label
            * Tabs (Gantt / Confusion Matrix / Label Agreement Plot)
            * Selection toolbar (axis, batch, start/end, swap, track, confidence)
            * Bottom splitter (Source preview + Apply | Details)
        """

        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(8)

        title = QtWidgets.QLabel("Comparison")
        title.setStyleSheet(PAGE_TITLE_STYLE)
        root.addWidget(title)

        # A preview updates the current labels only when applied.
        self.preview_state_label = QtWidgets.QLabel("Preview: Current Label State")
        self.preview_state_label.setStyleSheet("font-weight: 600;")
        root.addWidget(self.preview_state_label)

        # Header row
        header_row = QtWidgets.QHBoxLayout()
        self.file_label = QtWidgets.QLabel("No file loaded")
        self.file_label.setStyleSheet("font-weight: 600;")
        header_row.addWidget(self.file_label)

        self.mode_button = QtWidgets.QPushButton()
        self.mode_button.setToolTip("Switch between Batch Mode and Free Mode.")
        self.mode_button.clicked.connect(lambda: self.batch_mode_checkbox.toggle())
        header_row.addWidget(self.mode_button)

        self.zoom_mode_button = QtWidgets.QPushButton("Zoom: Pan")
        self.zoom_mode_button.setToolTip("Switch between pan and rectangle zoom.")
        self.zoom_mode_button.clicked.connect(self._toggle_zoom_mode)
        header_row.addWidget(self.zoom_mode_button)

        self.segment_stats_button = QtWidgets.QPushButton("Statistics")
        self.segment_stats_button.setToolTip(
            "Show comparison statistics for the currently selected source lanes (shortcut: I)."
        )
        self.segment_stats_button.clicked.connect(self._show_segment_statistics)
        header_row.addWidget(self.segment_stats_button)

        header_row.addStretch(1)
        self.status_label = QtWidgets.QLabel("")
        header_row.addWidget(self.status_label)
        root.addLayout(header_row)

        # Tabs
        # The dashboard parent needs the Gantt widgets before set_document().
        self.comparison_tabs = QtWidgets.QTabWidget()
        self.comparison_tabs.addTab(self._build_gantt_tab(), "Gantt")
        self.comparison_tabs.addTab(self._build_comparison_matrix_tab(), "Comparison Matrix")
        self.comparison_tabs.addTab(self._build_confusion_matrix_tab(), "Confusion Matrix")
        self.comparison_tabs.addTab(self._build_agreement_tab(), "Label Agreement Plot")
        self.comparison_tabs.currentChanged.connect(lambda _idx: self._refresh_comparison_views())
        root.addWidget(self.comparison_tabs, stretch=4)

        # Selection toolbar
        # Keep the shared selection toolbar visible across comparison tabs.
        selection_row = QtWidgets.QHBoxLayout()
        self._add_selection_toolbar_to_layout(selection_row)
        root.addLayout(selection_row)

        # Bottom: source list + details
        bottom_splitter = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        bottom_splitter.setChildrenCollapsible(False)

        source_box = QtWidgets.QGroupBox("Source Preview and Apply")
        source_layout = QtWidgets.QVBoxLayout(source_box)
        self.source_list = QtWidgets.QListWidget()
        self.source_list.currentItemChanged.connect(self._on_source_selected)
        source_layout.addWidget(self.source_list, stretch=1)

        reload_button = QtWidgets.QPushButton("Reload sources")
        reload_button.clicked.connect(self._reload_sources)
        source_layout.addWidget(reload_button)

        self.apply_source_button = QtWidgets.QPushButton("Apply Current Labels")
        self.apply_source_button.clicked.connect(self._apply_selected_source_to_document)
        self.apply_source_button.setEnabled(False)
        source_layout.addWidget(self.apply_source_button)

        bottom_splitter.addWidget(source_box)

        details_box = QtWidgets.QGroupBox("Details")
        details_layout = QtWidgets.QVBoxLayout(details_box)
        self.details_edit = QtWidgets.QPlainTextEdit()
        self.details_edit.setReadOnly(True)
        self.details_edit.setMinimumWidth(0)
        details_layout.addWidget(self.details_edit, stretch=1)
        bottom_splitter.addWidget(details_box)

        bottom_splitter.setSizes([420, 640])
        root.addWidget(bottom_splitter, stretch=2)

        self._update_confidence_visual()
        self._update_mode_button()

    # Gantt tab

    # Width (in pixels) reserved for the row labels in the source picker AND
    # for the acceleration plot's left Y-axis. Locking both to the same value
    # is what makes the acceleration trace align horizontally with the source
    # lanes below.
    LANE_LABEL_WIDTH = LabelComparisonTimelineWidget.LANE_LABEL_WIDTH

    def _build_gantt_tab(self) -> QtWidgets.QWidget:
        """Build the primary Gantt comparison tab.

        Vertical layout (top → bottom):

            * Source picker box (scrollable) - one row per lane
              (``Track N:`` label, source combo, ``x`` remove button), then
              a single ``+ Add track`` button placed in the dropdown column.
              The picker is wrapped in a scroll area so many lanes never
              push the plot below the visible area.
            * Acceleration context plot (``OverviewPlotWidget`` with no
              label overlay) and stacked source lanes
              (``LabelComparisonTimelineWidget``).

        The acceleration plot's left Y-axis is locked to
        :pyattr:`LANE_LABEL_WIDTH` so the data area on both widgets starts at
        the same x-pixel, giving pixel-aligned time axes.

        The Stability/Process axis is controlled by the shared ``Track``
        combo in the selection toolbar (and the T keyboard shortcut), so no
        separate mode toggle lives here.
        """

        tab = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(tab)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(8)

        # Source picker box (scrollable)
        controls_box = QtWidgets.QGroupBox("Comparison Sources")
        controls_outer_layout = QtWidgets.QVBoxLayout(controls_box)
        controls_outer_layout.setContentsMargins(8, 8, 8, 8)
        controls_outer_layout.setSpacing(6)

        # Scrollable inner area for the per-lane rows + Add button.
        rows_scroll = QtWidgets.QScrollArea()
        rows_scroll.setWidgetResizable(True)
        rows_scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        rows_scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        rows_scroll.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarAsNeeded)
        # Cap the scroll area so adding many sources doesn't shrink the plot
        # below it - users can scroll within the picker instead.
        rows_scroll.setMaximumHeight(180)

        rows_container = QtWidgets.QWidget()
        rows_container_layout = QtWidgets.QVBoxLayout(rows_container)
        rows_container_layout.setContentsMargins(0, 0, 0, 0)
        rows_container_layout.setSpacing(4)

        # Per-lane picker grid. The remove buttons are stored as instance
        # attributes so layout rebuilds don't destroy them prematurely.
        self.comparison_source_rows_layout = QtWidgets.QGridLayout()
        self.comparison_source_rows_layout.setContentsMargins(0, 0, 0, 0)
        self.comparison_source_rows_layout.setHorizontalSpacing(8)
        self.comparison_source_rows_layout.setVerticalSpacing(4)
        self.comparison_source_rows_layout.setColumnStretch(0, 0)
        self.comparison_source_rows_layout.setColumnStretch(1, 1)
        self.comparison_source_rows_layout.setColumnStretch(2, 0)
        rows_container_layout.addLayout(self.comparison_source_rows_layout)

        # Trailing "+ Add track" row - placed under the source rows in the
        # combo column so it lines up with the dropdowns above.
        add_row = QtWidgets.QHBoxLayout()
        add_row.setContentsMargins(0, 0, 0, 0)
        add_row.addSpacing(self._track_label_indent())
        self.add_comparison_source_button = QtWidgets.QPushButton("+ Add track")
        self.add_comparison_source_button.setToolTip("Add another lane to the Gantt comparison.")
        self.add_comparison_source_button.clicked.connect(lambda: self._add_comparison_source_row())
        add_row.addWidget(self.add_comparison_source_button)
        add_row.addStretch(1)
        rows_container_layout.addLayout(add_row)
        rows_container_layout.addStretch(1)

        rows_scroll.setWidget(rows_container)
        controls_outer_layout.addWidget(rows_scroll)
        layout.addWidget(controls_box)

        # Acceleration + lane stack
        stack_widget = QtWidgets.QWidget()
        stack_layout = QtWidgets.QVBoxLayout(stack_widget)
        stack_layout.setContentsMargins(0, 0, 0, 0)
        stack_layout.setSpacing(2)

        self.overview_view = OverviewPlotWidget()
        self.overview_view.set_legend_config_key("comparison_overview_plot")
        self.overview_view.set_label_track(self.active_label_track)
        # The acceleration context is intentionally label-free - the
        # comparison lanes below carry the label information.
        self.overview_view.set_label_overlay_visible(False)
        self.overview_view.set_boundary_mode(self.label_boundary_mode)
        # Align the plot and label lanes by giving them the same left gutter.
        self.overview_view.getAxis("left").setWidth(self.LANE_LABEL_WIDTH)
        self.overview_view.selectionChanged.connect(self._on_overview_selection_changed)
        self.overview_view.viewportChanged.connect(self._on_overview_viewport_changed)
        self.overview_view.pointActivated.connect(self._on_overview_point_clicked)
        self.overview_view.modifiedPointActivated.connect(self._on_overview_modified_point_clicked)
        self.overview_view.pendingAnchorMoved.connect(self._on_free_selection_anchor_moved)
        self.overview_view.labelContextRequested.connect(self._show_overview_label_context_menu)
        # Realign the lanes when a resize changes the viewport geometry.
        self.overview_view.viewportGeometryChanged.connect(
            lambda _left, _right: self._sync_label_tracks_to_overview()
        )
        stack_layout.addWidget(self.overview_view, stretch=2)

        self.label_tracks_view = LabelComparisonTimelineWidget()
        self.label_tracks_view.set_boundary_mode(self.label_boundary_mode)
        self.label_tracks_view.segmentRangeSelected.connect(self._on_comparison_segment_selected)
        stack_layout.addWidget(self.label_tracks_view, stretch=3)

        self.overview_panel = MaximizablePanel(stack_widget, title="Acceleration Context + Source Lanes")
        self.overview_view.set_maximizable_panel(self.overview_panel)
        layout.addWidget(self.overview_panel, stretch=1)

        return tab

    def _track_label_indent(self) -> int:
        """Pixel indent used to align the ``+`` button under the dropdown column."""

        return self.LANE_LABEL_WIDTH - 96  # leave room for the row label & gap

    # Comparison Matrix tab

    # Metric rows in the comparison matrix - ``(display name, formatter)``.
    # The formatter receives a :class:`SourceSummary` and returns a string.
    _MATRIX_METRIC_ROWS: tuple[tuple[str, "callable"], ...] = (
        ("Samples", lambda s: f"{s.sample_count}"),
        ("Segments", lambda s: f"{s.segment_count}"),
        ("Duration", lambda s: f"{s.duration_s:.3f} s"),
        (
            "Avg. Confidence",
            lambda s: "-" if s.avg_confidence is None else f"{s.avg_confidence:.3f}",
        ),
    )

    def _build_comparison_matrix_tab(self) -> QtWidgets.QWidget:
        """Side-by-side comparison matrix: rows = metrics, columns = sources.

        Lives on its own tab because the matrix needs a lot of horizontal
        space - one column per lane - and previously got squashed inside
        the narrow right-side statistics panel.
        """

        tab = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(tab)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(8)

        self.comparison_matrix_summary = QtWidgets.QLabel(
            "Select one or more comparison lanes on the Gantt tab to populate this matrix."
        )
        self.comparison_matrix_summary.setWordWrap(True)
        layout.addWidget(self.comparison_matrix_summary)

        self.comparison_matrix_table = QtWidgets.QTableWidget(0, 0)
        self.comparison_matrix_table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.comparison_matrix_table.setSelectionMode(QtWidgets.QAbstractItemView.NoSelection)
        self.comparison_matrix_table.setAlternatingRowColors(True)
        self.comparison_matrix_table.horizontalHeader().setStretchLastSection(True)
        self.comparison_matrix_table.verticalHeader().setDefaultAlignment(
            QtCore.Qt.AlignmentFlag.AlignLeft | QtCore.Qt.AlignmentFlag.AlignVCenter
        )
        layout.addWidget(self.comparison_matrix_table, stretch=1)
        return tab

    def _refresh_comparison_matrix_tab(self) -> None:
        """Re-fill the standalone Comparison Matrix tab from the current sources."""

        if not hasattr(self, "comparison_matrix_table") or self.document is None:
            return
        sources = self._selected_comparison_source_views()
        if not sources:
            self.comparison_matrix_table.setRowCount(0)
            self.comparison_matrix_table.setColumnCount(0)
            self.comparison_matrix_summary.setText(
                "Select one or more comparison lanes on the Gantt tab to populate this matrix."
            )
            return

        stats = build_label_comparison_stats(
            sources,
            fs=float(self.document.fs),
            label_track=self._comparison_track,
        )
        self.comparison_matrix_summary.setText(
            f"{comparison_track_title(self._comparison_track)} comparison | {len(sources)} "
            f"lane{'s' if len(sources) != 1 else ''}"
        )

        column_headers = [source.display_name for source in sources]
        self.comparison_matrix_table.setColumnCount(len(column_headers))
        self.comparison_matrix_table.setHorizontalHeaderLabels(column_headers)
        # Sources occupy the column header now, so we want generous,
        # content-driven width per column rather than stretching just the
        # last one out.
        header = self.comparison_matrix_table.horizontalHeader()
        for col_index in range(len(column_headers)):
            header.setSectionResizeMode(col_index, QtWidgets.QHeaderView.ResizeToContents)

        # Collect labels seen across all sources so every source gets a row
        # per label (with "-" when absent) - a true side-by-side comparison.
        all_label_ids: set[int] = set()
        for summary in stats.source_summaries:
            all_label_ids.update(summary.label_counts.keys())
        ordered_label_ids = sorted(all_label_ids)

        row_headers: list[str] = [key for key, _fmt in self._MATRIX_METRIC_ROWS]
        row_headers.extend(
            f"Share - {label_name(label_id, self._comparison_track)}"
            for label_id in ordered_label_ids
        )
        pairwise = list(stats.pairwise_agreement)
        if pairwise:
            row_headers.append("")  # spacer row
            for pair in pairwise:
                row_headers.append(f"Agreement: {pair.source_a} vs {pair.source_b}")
                row_headers.append(f"Cohen's Kappa: {pair.source_a} vs {pair.source_b}")

        self.comparison_matrix_table.setRowCount(len(row_headers))
        self.comparison_matrix_table.setVerticalHeaderLabels(row_headers)
        self.comparison_matrix_table.verticalHeader().setSectionResizeMode(
            QtWidgets.QHeaderView.ResizeToContents
        )

        for row_index, (_metric_name, formatter) in enumerate(self._MATRIX_METRIC_ROWS):
            for col_index, summary in enumerate(stats.source_summaries):
                item = QtWidgets.QTableWidgetItem(formatter(summary))
                item.setTextAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
                self.comparison_matrix_table.setItem(row_index, col_index, item)

        # Share rows - one row per label seen.
        base_row = len(self._MATRIX_METRIC_ROWS)
        for label_offset, label_id in enumerate(ordered_label_ids):
            for col_index, summary in enumerate(stats.source_summaries):
                count = summary.label_counts.get(label_id, 0)
                duration = summary.label_duration_s.get(label_id, 0.0)
                share = summary.label_share_pct.get(label_id, 0.0)
                text = f"{share:.1f}%  ({count}, {duration:.2f} s)" if count else "-"
                item = QtWidgets.QTableWidgetItem(text)
                item.setTextAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
                self.comparison_matrix_table.setItem(base_row + label_offset, col_index, item)

        # Pairwise rows - the source-pair value is shown in the first column
        # only (it's a scalar, not per-column data).
        if pairwise:
            spacer_row = base_row + len(ordered_label_ids)
            for col_index in range(len(column_headers)):
                self.comparison_matrix_table.setItem(
                    spacer_row, col_index, QtWidgets.QTableWidgetItem("")
                )
            pair_row = spacer_row + 1
            for pair in pairwise:
                agreement_text = (
                    f"{pair.agreement_pct:.1f}%  ({pair.agreement_count}/{pair.sample_count})"
                )
                kappa_text = "-" if pair.kappa is None else f"{pair.kappa:.3f}"
                for col_index in range(len(column_headers)):
                    self.comparison_matrix_table.setItem(
                        pair_row,
                        col_index,
                        _centered_table_item(agreement_text if col_index == 0 else ""),
                    )
                    self.comparison_matrix_table.setItem(
                        pair_row + 1,
                        col_index,
                        _centered_table_item(kappa_text if col_index == 0 else ""),
                    )
                pair_row += 2

    # Confusion Matrix tab

    def _build_confusion_matrix_tab(self) -> QtWidgets.QWidget:
        """Reference/Candidate dropdowns plus a confusion matrix table."""

        tab = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(tab)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(8)

        controls = QtWidgets.QHBoxLayout()
        controls.addWidget(QtWidgets.QLabel("Reference"))
        self.matrix_reference_combo = QtWidgets.QComboBox()
        self.matrix_reference_combo.setMinimumWidth(200)
        self.matrix_reference_combo.currentIndexChanged.connect(self._refresh_confusion_matrix)
        controls.addWidget(self.matrix_reference_combo)
        controls.addSpacing(12)
        controls.addWidget(QtWidgets.QLabel("Candidate"))
        self.matrix_candidate_combo = QtWidgets.QComboBox()
        self.matrix_candidate_combo.setMinimumWidth(200)
        self.matrix_candidate_combo.currentIndexChanged.connect(self._refresh_confusion_matrix)
        controls.addWidget(self.matrix_candidate_combo)
        controls.addStretch(1)
        layout.addLayout(controls)

        self.matrix_summary_label = QtWidgets.QLabel("Select two sources to build a confusion matrix.")
        self.matrix_summary_label.setWordWrap(True)
        layout.addWidget(self.matrix_summary_label)

        self.confusion_matrix_table = QtWidgets.QTableWidget()
        self.confusion_matrix_table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.confusion_matrix_table.setSelectionMode(QtWidgets.QAbstractItemView.NoSelection)
        layout.addWidget(self.confusion_matrix_table, stretch=1)
        return tab

    # Agreement tab

    def _build_agreement_tab(self) -> QtWidgets.QWidget:
        """Agreement timeline plus a per-pair agreement table."""

        tab = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(tab)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(8)
        self.agreement_timeline_view = AgreementTimelineWidget()
        self.agreement_timeline_view.segmentRangeSelected.connect(self._on_comparison_segment_selected)
        layout.addWidget(self.agreement_timeline_view, stretch=2)

        self.agreement_details_table = QtWidgets.QTableWidget(0, 4)
        self.agreement_details_table.setHorizontalHeaderLabels(["Sources", "Agreement", "Samples", "Kappa"])
        self.agreement_details_table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.agreement_details_table.horizontalHeader().setStretchLastSection(True)
        layout.addWidget(self.agreement_details_table, stretch=1)
        return tab

    # Comparison track (Stability/Process)

    def _set_active_label_track(
        self,
        track: str,
        *,
        emit_status: bool = True,
        refresh_views: bool = True,
    ) -> None:
        """Override so changing the active track also refreshes comparison views.

        The Track combo and the T keyboard shortcut funnel through this
        method (inherited from :class:`DashboardPage`). The dashboard
        version updates the overview overlay and the segment statistics
        dialog; we extend it to push the new track into the Gantt lanes,
        the matrix, the agreement table, and the side-panel statistics.
        """

        super()._set_active_label_track(track, emit_status=emit_status, refresh_views=refresh_views)
        if not refresh_views:
            return
        # ``_refresh_comparison_views`` reads ``self._comparison_track`` which
        # is a property mirroring ``active_label_track``, so it picks up the
        # change automatically.
        self._refresh_comparison_views()

    # Source picker rows

    def _default_comparison_source_ids(self) -> list[str]:
        """Pick two initial lanes: the current label state, then the next available source."""

        if not self._source_order:
            return []
        defaults: list[str] = []
        if CURRENT_LABEL_SOURCE_ID in self._source_order:
            defaults.append(CURRENT_LABEL_SOURCE_ID)
        for source_id in self._source_order:
            if source_id in defaults:
                continue
            defaults.append(source_id)
            if len(defaults) >= 2:
                break
        return defaults

    def _populate_comparison_source_combo(
        self,
        combo: QtWidgets.QComboBox,
        selected_source_id: str | None,
    ) -> None:
        """Fill the dropdown with every known source, keeping the prior selection if possible."""

        blocker = QtCore.QSignalBlocker(combo)
        combo.clear()
        for source_id in self._source_order:
            descriptor = self._source_descriptors.get(source_id)
            if descriptor is None:
                continue
            combo.addItem(format_label_source_list_text(descriptor), source_id)
        if selected_source_id:
            index = combo.findData(selected_source_id)
            combo.setCurrentIndex(max(0, index))
        elif combo.count() > 0:
            combo.setCurrentIndex(0)
        del blocker

    def _add_comparison_source_row(self, source_id: str | None = None) -> None:
        """Append a new ``Track N:`` row at the end of the grid.

        When ``source_id`` is ``None`` the new lane defaults to the first
        source that isn't already shown in another lane, so adding a row
        gives the user something they don't already have on screen.
        """

        if not hasattr(self, "comparison_source_rows_layout"):
            return
        row_index = len(self._comparison_source_combos)
        label = QtWidgets.QLabel(f"Track {row_index + 1}:")
        label.setMinimumWidth(self._track_label_indent())
        combo = QtWidgets.QComboBox()
        combo.setMinimumWidth(240)
        combo.currentIndexChanged.connect(
            lambda _idx, current=combo: self._on_comparison_source_changed(current)
        )
        remove_button = QtWidgets.QToolButton()
        remove_button.setText("x")
        remove_button.setToolTip("Remove this lane.")
        remove_button.clicked.connect(
            lambda _checked=False, current=combo: self._remove_comparison_source_row(current)
        )

        self.comparison_source_rows_layout.addWidget(label, row_index, 0)
        self.comparison_source_rows_layout.addWidget(combo, row_index, 1)
        self.comparison_source_rows_layout.addWidget(remove_button, row_index, 2)

        self._comparison_source_combos.append(combo)
        self._comparison_source_labels.append(label)
        self._comparison_source_remove_buttons.append(remove_button)

        # Default to a source not already shown if the caller didn't specify one.
        target_id = source_id
        if target_id is None:
            used = set(self._selected_comparison_source_ids())
            for candidate in self._source_order:
                if candidate not in used:
                    target_id = candidate
                    break
            if target_id is None and self._source_order:
                target_id = self._source_order[0]

        self._populate_comparison_source_combo(combo, target_id)
        self._refresh_comparison_source_remove_buttons()
        self._update_add_track_button_visibility()
        self._refresh_comparison_views()

    def _remove_comparison_source_row(self, combo: QtWidgets.QComboBox) -> None:
        """Remove a lane row, then re-pack remaining rows so the grid stays compact."""

        if len(self._comparison_source_combos) <= 1:
            # Always keep at least one lane visible.
            return
        remaining: list[str] = []
        for current_combo in self._comparison_source_combos:
            if current_combo is combo:
                continue
            data = current_combo.currentData()
            if data:
                remaining.append(str(data))
        self._rebuild_comparison_source_rows(remaining)

    def _refresh_comparison_source_remove_buttons(self) -> None:
        """Disable the remove button when only one lane remains."""

        can_remove = len(self._comparison_source_remove_buttons) > 1
        for button in self._comparison_source_remove_buttons:
            button.setEnabled(can_remove)

    def _update_add_track_button_visibility(self) -> None:
        """Show ``+ Add track`` only while there are sources not yet on screen.

        If every available source is already displayed as a lane the button
        is hidden and re-appears when the user removes a lane (or new
        sources become available, e.g. after saving a new label set).
        """

        if not hasattr(self, "add_comparison_source_button"):
            return
        available = set(self._source_order)
        used = set(self._selected_comparison_source_ids())
        can_add = bool(available - used)
        self.add_comparison_source_button.setVisible(can_add)

    def _clear_comparison_source_rows(self) -> None:
        """Detach all per-row widgets so the grid can be rebuilt from scratch."""

        if not hasattr(self, "comparison_source_rows_layout"):
            return
        for widget in (
            self._comparison_source_combos
            + self._comparison_source_labels
            + self._comparison_source_remove_buttons
        ):
            self.comparison_source_rows_layout.removeWidget(widget)
            widget.setParent(None)
            widget.deleteLater()
        self._comparison_source_combos.clear()
        self._comparison_source_labels.clear()
        self._comparison_source_remove_buttons.clear()

    def _rebuild_comparison_source_rows(self, source_ids: list[str] | None = None) -> None:
        """Replace the visible lane rows with the given source-id sequence."""

        requested = [
            source_id
            for source_id in (source_ids or self._default_comparison_source_ids())
            if source_id in self._source_descriptors
        ]
        if not requested and self._source_order:
            requested = [self._source_order[0]]
        self._clear_comparison_source_rows()
        for source_id in requested:
            self._add_comparison_source_row(source_id)
        self._refresh_matrix_source_combos(self._selected_comparison_source_ids())
        self._update_add_track_button_visibility()
        if not requested:
            # Even with no rows, downstream views should clear themselves.
            self._refresh_comparison_views()

    def _refresh_comparison_source_combo_options(self) -> None:
        """Re-populate each dropdown with the latest source list, preserving selections."""

        selected = self._selected_comparison_source_ids()
        if not selected:
            selected = self._default_comparison_source_ids()
        if len(selected) != len(self._comparison_source_combos):
            self._rebuild_comparison_source_rows(selected)
            return
        for combo, source_id in zip(self._comparison_source_combos, selected):
            self._populate_comparison_source_combo(combo, source_id)
        self._refresh_matrix_source_combos(selected)

    def _on_comparison_source_changed(self, _combo: QtWidgets.QComboBox) -> None:
        self._refresh_matrix_source_combos(self._selected_comparison_source_ids())
        self._update_add_track_button_visibility()
        self._refresh_comparison_views()

    def _selected_comparison_source_ids(self) -> list[str]:
        selected: list[str] = []
        for combo in self._comparison_source_combos:
            source_id = combo.currentData()
            if source_id:
                selected.append(str(source_id))
        return selected

    # Source resolution & view materialization

    def _resolve_source_result(self, source_id: str):
        """Resolve and cache a source result, refreshing the current-state snapshot every call.

        Computed sources are resolved in a background task so
        model inference never blocks the UI; until the result arrives this
        returns ``None`` and callers skip the source.
        """

        if self.document is None:
            return None
        if source_id == CURRENT_LABEL_SOURCE_ID:
            self.source_results[source_id] = resolve_label_source(
                self.document,
                source_id,
                force_refresh=True,
            )
            return self.source_results[source_id]
        if source_id not in self.source_results:
            if str(source_id).startswith("live:"):
                if source_id in self._source_errors:
                    return None
                self._request_live_source_resolve(str(source_id))
                return None
            self.source_results[source_id] = resolve_label_source(self.document, source_id)
        return self.source_results[source_id]

    # Async live-source resolution

    def _request_live_source_resolve(self, source_id: str) -> None:
        """Start a background resolve for a live source unless one is running."""

        if (
            self.document is None
            or source_id in self._pending_source_ids
            or source_id in self._source_errors
        ):
            return
        self._pending_source_ids.add(source_id)
        descriptor = self._source_descriptors.get(source_id)
        display_name = getattr(descriptor, "display_name", source_id)
        self.statusMessage.emit(f"Computing {display_name} in background ...")
        worker = _LabelSourceResolveWorker(self.document, source_id, self._source_generation)
        worker_key = (self._source_generation, source_id)
        self._pending_source_workers[worker_key] = worker
        worker.finished.connect(self._on_source_resolve_finished)
        worker.failed.connect(self._on_source_resolve_failed)
        get_background_task_manager().start_task(
            worker,
            name=f"Label source: {display_name}",
            finish_signals=(worker.finished, worker.failed),
            cancel=worker.request_cancel,
        )

    def _invalidate_pending_source_resolves(self) -> None:
        """Discard in-flight live resolves, e.g. on document change."""

        for worker in self._pending_source_workers.values():
            worker.request_cancel()
        self._pending_source_workers.clear()
        self._source_generation += 1
        self._pending_source_ids.clear()
        self._apply_source_after_resolve = None

    def _on_source_resolve_finished(self, source_id: str, generation: int, result: object) -> None:
        self._pending_source_workers.pop((int(generation), str(source_id)), None)
        if int(generation) != self._source_generation or self.document is None:
            return
        self._pending_source_ids.discard(source_id)
        self.source_results[source_id] = result
        self._source_errors.pop(source_id, None)
        self._refresh_comparison_views()
        self._refresh_confusion_matrix()
        if self._selected_source_id() == source_id:
            # Re-run the selection handler; the cached result now applies the
            # preview without blocking.
            self._on_source_selected(self.source_list.currentItem(), None)
            if (
                self._apply_source_after_resolve == source_id
                and self._preview_is_active()
            ):
                self._apply_source_after_resolve = None
                self._apply_selected_source_to_document()

    def _on_source_resolve_failed(self, source_id: str, generation: int, message: str) -> None:
        self._pending_source_workers.pop((int(generation), str(source_id)), None)
        if int(generation) != self._source_generation:
            return
        self._pending_source_ids.discard(source_id)
        if str(message) == "Source computation canceled.":
            return
        self._source_errors[source_id] = str(message)
        if self._apply_source_after_resolve == source_id:
            self._apply_source_after_resolve = None
        self.statusMessage.emit(f"Source could not be loaded: {message}")
        self._refresh_comparison_matrix_tab()
        self._refresh_confusion_matrix()
        self._update_source_details()

    def _selected_comparison_source_views(self) -> list:
        """Materialize the currently selected sources as ``ComparisonSourceView`` objects."""

        views = []
        for source_id in self._selected_comparison_source_ids():
            try:
                source_result = self._resolve_source_result(source_id)
            except Exception as exc:  # noqa: BLE001 - surface errors per-source in the details panel
                self._source_errors[source_id] = str(exc)
                continue
            if source_result is None:
                continue
            self._source_errors.pop(source_id, None)
            views.append(
                build_comparison_source_view(
                    self.document,
                    source_result,
                    self._comparison_track,
                )
            )
        return views

    def comparison_statistics_context(self) -> tuple[list, float, str]:
        """Return ``(sources, fs, track)`` for the side statistics panel."""

        sources = self._selected_comparison_source_views()
        fs = float(self.document.fs) if self.document is not None else 1.0
        return sources, fs, self._comparison_track

    def _refresh_comparison_views(self) -> None:
        """Push the current source views into the Gantt lanes and the Agreement timeline."""

        if self.document is None:
            return
        sources = self._selected_comparison_source_views()
        if hasattr(self, "label_tracks_view"):
            self.label_tracks_view.set_sources(sources, self._comparison_track)
            self.label_tracks_view.set_document(self.document)
            self.label_tracks_view.set_selection(self.current_selection)
            # Re-project the preview onto the (possibly changed) comparison track.
            self.label_tracks_view.set_preview_source(self._preview_lane_view())
        if hasattr(self, "agreement_timeline_view"):
            self.agreement_timeline_view.set_sources(sources, self._comparison_track)
            self.agreement_timeline_view.set_document(self.document)
            self.agreement_timeline_view.set_selection(self.current_selection)
        # Re-sync overview viewport so freshly added lanes line up immediately.
        self._sync_label_tracks_to_overview()
        self._refresh_comparison_matrix_tab()
        self._refresh_confusion_matrix()
        self._refresh_agreement_details()
        window = self.window()
        if hasattr(window, "refresh_comparison_statistics_for_page"):
            window.refresh_comparison_statistics_for_page(self)

    def _on_comparison_segment_selected(self, start_idx: int, end_idx: int) -> None:
        if self.document is None:
            return
        if self._apply_selection(
            int(start_idx),
            int(end_idx),
            selection_context="Comparison segment",
        ):
            fs = float(self.document.fs)
            self.statusMessage.emit(
                f"Comparison segment selected: {int(start_idx) / fs:.4f}s - {int(end_idx) / fs:.4f}s"
            )

    # Confusion matrix dropdowns

    def _refresh_matrix_source_combos(self, selected_source_ids: list[str] | None = None) -> None:
        """Populate the Reference/Candidate dropdowns from the active lane selection.

        Defaults:

        * **Reference** - always the Current Label State if it is one of the
          selected lanes, otherwise the first lane.
        * **Candidate** - the second lane (skipping the reference) when one
          exists; otherwise falls back to the same source as the reference.

        Users can still pick anything from the dropdown; these are just the
        starting positions when the page reloads or the lane set changes.
        """

        if not hasattr(self, "matrix_reference_combo"):
            return
        selected = list(selected_source_ids or self._selected_comparison_source_ids())
        if not selected:
            selected = self._default_comparison_source_ids()

        # Preferred reference: the current workspace label state if it's in
        # the lane set, otherwise the first lane in display order.
        if CURRENT_LABEL_SOURCE_ID in selected:
            preferred_reference = CURRENT_LABEL_SOURCE_ID
        elif selected:
            preferred_reference = selected[0]
        else:
            preferred_reference = None

        # Preferred candidate: the first lane that isn't the reference.
        preferred_candidate = next(
            (source_id for source_id in selected if source_id != preferred_reference),
            preferred_reference,
        )

        def _refresh_combo(combo: QtWidgets.QComboBox, preferred: str | None) -> None:
            current = combo.currentData()
            blocker = QtCore.QSignalBlocker(combo)
            combo.clear()
            for source_id in selected:
                descriptor = self._source_descriptors.get(source_id)
                if descriptor is None:
                    continue
                combo.addItem(descriptor.display_name, source_id)
            target = current if current in selected else preferred
            if target:
                combo.setCurrentIndex(max(0, combo.findData(target)))
            elif combo.count() > 0:
                combo.setCurrentIndex(0)
            del blocker

        _refresh_combo(self.matrix_reference_combo, preferred_reference)
        _refresh_combo(self.matrix_candidate_combo, preferred_candidate)
        self._refresh_confusion_matrix()

    def _source_view_for_matrix_combo(self, combo: QtWidgets.QComboBox):
        source_id = combo.currentData() if combo is not None else None
        if not source_id:
            return None
        try:
            source_result = self._resolve_source_result(str(source_id))
        except Exception as exc:  # noqa: BLE001
            self._source_errors[str(source_id)] = str(exc)
            return None
        if source_result is None:
            return None
        return build_comparison_source_view(self.document, source_result, self._comparison_track)

    def _refresh_confusion_matrix(self) -> None:
        if not hasattr(self, "confusion_matrix_table") or self.document is None:
            return
        reference = self._source_view_for_matrix_combo(self.matrix_reference_combo)
        candidate = self._source_view_for_matrix_combo(self.matrix_candidate_combo)
        if reference is None or candidate is None:
            self.confusion_matrix_table.clear()
            self.confusion_matrix_table.setRowCount(0)
            self.confusion_matrix_table.setColumnCount(0)
            selected_ids = {
                str(source_id)
                for source_id in (
                    self.matrix_reference_combo.currentData(),
                    self.matrix_candidate_combo.currentData(),
                )
                if source_id
            }
            errors = [
                self._source_errors[source_id]
                for source_id in selected_ids
                if source_id in self._source_errors
            ]
            if errors:
                self.matrix_summary_label.setText(f"Source unavailable: {errors[0]}")
            elif selected_ids & self._pending_source_ids:
                self.matrix_summary_label.setText(
                    "Waiting for the selected source to finish computing."
                )
            else:
                self.matrix_summary_label.setText(
                    "Select two available sources to build a confusion matrix."
                )
            return
        label_ids, matrix = build_confusion_matrix(reference, candidate)
        self.confusion_matrix_table.setRowCount(len(label_ids))
        self.confusion_matrix_table.setColumnCount(len(label_ids))
        headers = [label_name(label_id, self._comparison_track) for label_id in label_ids]
        self.confusion_matrix_table.setVerticalHeaderLabels(headers)
        self.confusion_matrix_table.setHorizontalHeaderLabels(headers)
        for row, _ref_label in enumerate(label_ids):
            for col, _cand_label in enumerate(label_ids):
                item = QtWidgets.QTableWidgetItem(str(int(matrix[row, col])))
                item.setTextAlignment(QtCore.Qt.AlignCenter)
                if row == col:
                    item.setBackground(QtGui.QColor("#dff0df"))
                self.confusion_matrix_table.setItem(row, col, item)
        total = int(matrix.sum())
        correct = int(np.trace(matrix))
        agreement = (correct / total * 100.0) if total else 0.0
        self.matrix_summary_label.setText(
            f"{reference.display_name} vs {candidate.display_name} | "
            f"agreement {agreement:.1f}% ({correct}/{total})"
        )
        self.confusion_matrix_table.resizeColumnsToContents()

    # Agreement details table

    def _refresh_agreement_details(self) -> None:
        if not hasattr(self, "agreement_details_table") or self.document is None:
            return
        sources = self._selected_comparison_source_views()
        stats = build_label_comparison_stats(
            sources,
            fs=float(self.document.fs),
            label_track=self._comparison_track,
        )
        pairwise = sorted(stats.pairwise_agreement, key=lambda pair: pair.agreement_pct)
        self.agreement_details_table.setRowCount(len(pairwise))
        for row, pair in enumerate(pairwise):
            kappa_text = "-" if pair.kappa is None else f"{pair.kappa:.3f}"
            values = [
                f"{pair.source_a} vs {pair.source_b}",
                f"{pair.agreement_pct:.1f}%",
                f"{pair.agreement_count}/{pair.sample_count}",
                kappa_text,
            ]
            for col, value in enumerate(values):
                item = QtWidgets.QTableWidgetItem(value)
                if col == 0:
                    item.setTextAlignment(
                        QtCore.Qt.AlignmentFlag.AlignLeft | QtCore.Qt.AlignmentFlag.AlignVCenter
                    )
                else:
                    item.setTextAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
                self.agreement_details_table.setItem(row, col, item)
        self.agreement_details_table.resizeColumnsToContents()

    # Document lifecycle

    def set_document(self, document, *, refresh_view: bool = True) -> None:
        """Wire a measurement document into the page (or clear everything when ``None``)."""

        self._invalidate_batch_range_cache()
        if document is None:
            self.document = None
            self._clear_preview_state()
            self.file_label.setText("No file loaded")
            self._detach_document_edit_history()
            self.current_selection = (0, 1)
            self.batch_selection_ranges = []
            self.free_selection_anchor_idx = None
            self.start_spin.setRange(0.0, 0.0)
            self.end_spin.setRange(0.0, 0.0)
            self.batch_spin.setMaximum(1)
            self._sync_boundary_mode_to_views()
            self.overview_view.set_document(None)
            self.label_tracks_view.set_document(None)
            if hasattr(self, "agreement_timeline_view"):
                self.agreement_timeline_view.set_document(None)
            self.source_list.clear()
            self._source_descriptors = {}
            self._source_order = []
            self.source_results = {}
            self._source_errors = {}
            self._sources_document_id = None
            self._invalidate_pending_source_resolves()
            self._clear_comparison_source_rows()
            self.status_label.clear()
            self.details_edit.clear()
            self._refresh_matrix_source_combos([])
            self._refresh_agreement_details()
            self._set_export_file_names(None)
            self._update_selection_input_controls()
            refresh_segment_statistics_dialog(self, None, (0, 0), label_track=self.active_label_track)
            return

        self.document = document
        self._bind_document_edit_history(document)
        self._sources_document_id = None
        self._selection_cache_state()
        selectable_batches = self._selectable_batch_ranges()
        self.batch_selection_ranges = []
        self.free_selection_anchor_idx = None
        self._clear_preview_state()
        self.file_label.setText(
            f"{document.file_name} | {document.metadata.get('machine')} | "
            f"{document.total_duration_s:.2f}s | {len(selectable_batches)} Batches"
        )
        self.start_spin.setRange(0.0, document.total_duration_s)
        self.end_spin.setRange(0.0, document.total_duration_s)
        self.batch_spin.setMaximum(max(1, len(selectable_batches)))
        self._apply_file_open_defaults()

        if self.batch_mode_checkbox.isChecked() and selectable_batches:
            self.current_selection = selectable_batches[0]
        else:
            self.current_selection = self._get_initial_free_selection()

        self._sync_selection_inputs()
        self._sync_axis_availability()
        self._update_selection_input_controls()
        self.overview_view.set_label_track(self.active_label_track)
        self._sync_boundary_mode_to_views()
        self.overview_view.set_document(document)
        self.label_tracks_view.set_document(document)
        if hasattr(self, "agreement_timeline_view"):
            self.agreement_timeline_view.set_document(document)
        self._sync_label_tracks_to_overview()
        if refresh_view:
            self._reload_sources()
        self._reset_overlay_legends()
        self._set_export_file_names(document)
        if refresh_view:
            self.refresh()
        refresh_segment_statistics_dialog(
            self,
            self.document,
            self.current_selection,
            label_track=self.active_label_track,
            include_confidence_boundaries=self._include_confidence_boundaries(),
        )

    def refresh(self, *, force_detail_refresh: bool = False) -> None:
        if self.document is None:
            return
        if self._sources_document_id != id(self.document):
            self._reload_sources()
        with self._timed_ui_operation("Refresh view"):
            self._sync_selection_inputs()
            self._refresh_overview()
            self._refresh_detail_plots(force=force_detail_refresh)
            self._update_status_text()

    # Preview state machine

    def _clear_preview_state(self) -> None:
        self.preview_source_id = None
        self.preview_source_name = None
        self.preview_source_result = None
        self.preview_labels = None
        self.preview_confidence = None
        self._preview_original_labels = None
        self._preview_original_confidence = None
        self.preview_undo_stack.clear()
        self.preview_redo_stack.clear()
        if hasattr(self, "overview_view"):
            self.overview_view.clear_label_preview()
        if hasattr(self, "label_tracks_view"):
            self.label_tracks_view.set_preview_source(None)
        if hasattr(self, "apply_source_button"):
            self.apply_source_button.setEnabled(False)
        if hasattr(self, "preview_state_label"):
            self.preview_state_label.setText("Preview: Current Label State")
        self._update_undo_buttons()

    def _preview_is_active(self) -> bool:
        return (
            self.preview_source_name is not None
            and self.preview_labels is not None
            and self.preview_confidence is not None
        )

    def _preview_is_modified(self) -> bool:
        if not self._preview_is_active():
            return False
        if self._preview_original_labels is None or self._preview_original_confidence is None:
            return False
        return not (
            np.array_equal(self.preview_labels, self._preview_original_labels)
            and np.array_equal(self.preview_confidence, self._preview_original_confidence)
        )

    def _update_preview_state_label(self) -> None:
        if not hasattr(self, "preview_state_label"):
            return
        if not self._preview_is_active():
            self.preview_state_label.setText("Preview: Current Label State")
            return
        suffix = " (modified)" if self._preview_is_modified() else ""
        self.preview_state_label.setText(f"Preview: {self.preview_source_name}{suffix}")

    def _refresh_preview_overlay(self) -> None:
        """Push the current preview into the dedicated lane on the Gantt view.

        We deliberately do NOT overlay the preview on the acceleration plot
        (it must stay label-free). Instead, a pinned ``Preview: <name>`` lane
        appears at the top of the source lanes whenever a non-current source
        is selected in the bottom source list - giving immediate visual
        feedback for what "Apply Current Labels" would write.
        """

        self._update_preview_state_label()
        if hasattr(self, "label_tracks_view"):
            preview_view = self._preview_lane_view()
            self.label_tracks_view.set_preview_source(preview_view)
        if hasattr(self, "apply_source_button"):
            can_apply = (
                self._preview_is_active()
                and self.preview_source_result is not None
                and bool(self.preview_source_result.descriptor.can_apply)
            )
            self.apply_source_button.setEnabled(can_apply)

    def _preview_lane_view(self):
        """Materialize the current preview source as a ``ComparisonSourceView``.

        Returns ``None`` when no preview is active or the document is not
        loaded yet.
        """

        if (
            not self._preview_is_active()
            or self.document is None
            or self.preview_source_result is None
        ):
            return None
        # Wrap the *interactively edited* preview arrays into a synthetic
        # source result so the comparison helper applies the same migration
        # / track-projection rules as for normal sources.
        from types import SimpleNamespace

        synthetic = SimpleNamespace(
            descriptor=self.preview_source_result.descriptor,
            labels=np.asarray(self.preview_labels, dtype=int),
            confidence=np.asarray(self.preview_confidence, dtype=float),
            meta=dict(getattr(self.preview_source_result, "meta", {}) or {}),
        )
        return build_comparison_source_view(self.document, synthetic, self._comparison_track)

    # Axis availability / zoom / confidence color

    def _sync_axis_availability(self) -> None:
        available = {
            "x": self.document.signal_x is not None,
            "y": self.document.signal_y is not None,
            "z": self.document.signal_z is not None,
        }
        for axis, checkbox in (
            ("x", self.show_x_checkbox),
            ("y", self.show_y_checkbox),
            ("z", self.show_z_checkbox),
        ):
            checkbox.setEnabled(available[axis])
            if not available[axis]:
                checkbox.setChecked(False)
                self.visible_axes[axis] = False

    def _set_zoom_mode(self, mode: str) -> None:
        self.zoom_mode = mode
        self.zoom_mode_button.setText("Zoom: Rect" if mode == "rect" else "Zoom: Pan")
        self.overview_view.set_zoom_mode(mode)

    def _confidence_color(self, index: int) -> str:
        return CONFIDENCE_COLORS[max(0, min(index, len(CONFIDENCE_COLORS) - 1))]

    def _update_confidence_visual(self) -> None:
        color = self._confidence_color(self.confidence_combo.currentIndex())
        combo_palette = self.confidence_combo.palette()
        combo_palette.setColor(QtGui.QPalette.ButtonText, QtGui.QColor(color))
        combo_palette.setColor(QtGui.QPalette.Text, QtGui.QColor(color))
        combo_palette.setColor(QtGui.QPalette.WindowText, QtGui.QColor(color))
        self.confidence_combo.setPalette(combo_palette)
        self.confidence_state_label.setText(self.confidence_combo.currentText())
        label_palette = self.confidence_state_label.palette()
        label_palette.setColor(QtGui.QPalette.WindowText, QtGui.QColor(color))
        self.confidence_state_label.setPalette(label_palette)
        self.confidence_state_label.setStyleSheet("font-weight: 600;")

    # Source list / details

    def _selected_source_id(self) -> str | None:
        current = self.source_list.currentItem()
        if current is None:
            return None
        return current.data(QtCore.Qt.UserRole)

    def _select_source_item_by_id(self, source_id: str) -> None:
        for row in range(self.source_list.count()):
            item = self.source_list.item(row)
            if item.data(QtCore.Qt.UserRole) == source_id:
                self.source_list.setCurrentItem(item)
                return

    def _descriptor_lines(self, descriptor, *, result_meta: dict | None = None) -> list[str]:
        effective_meta = dict(result_meta or {})
        effective_meta.update(
            dict(effective_meta.get("label_provenance") or {})
        )
        if descriptor.source_id == CURRENT_LABEL_SOURCE_ID:
            effective_meta.update(
                dict(effective_meta.get("current_label_origin") or {})
            )
        lines = [
            f"Source: {descriptor.display_name}",
            f"Storage: {STORAGE_DISPLAY_NAMES.get(descriptor.storage_kind, descriptor.storage_kind)}",
            (
                f"Role: {ROLE_DISPLAY_NAMES[descriptor.role]}"
                if descriptor.role is not None
                else "Role: Current Label State"
            ),
            f"Legacy: {'yes' if descriptor.is_legacy else 'no'}",
        ]
        if descriptor.method_family:
            lines.append(f"Method Family: {descriptor.method_family}")
        if descriptor.variant:
            lines.append(f"Variant: {descriptor.variant}")
        if descriptor.version:
            lines.append(f"Version: {descriptor.version}")
        if effective_meta.get("path"):
            lines.append(f"Path: {effective_meta['path']}")
        if effective_meta.get("model_path"):
            lines.append(f"Model: {effective_meta['model_path']}")
        elif effective_meta.get("model_id") or effective_meta.get(
            "auto_model_id"
        ):
            lines.append(
                "Model: "
                + str(
                    effective_meta.get("model_id")
                    or effective_meta.get("auto_model_id")
                )
            )
        if effective_meta.get("algorithm"):
            lines.append(f"Algorithm: {effective_meta['algorithm']}")
        if effective_meta.get("postprocessing"):
            lines.extend(
                [
                    "Post-processing parameters:",
                    "  "
                    + format_postprocessing_details(
                        effective_meta["postprocessing"],
                        separator="\n  ",
                    ),
                ]
            )
        if effective_meta.get("n_windows") is not None:
            lines.append(f"Analysis windows: {effective_meta['n_windows']}")
        if effective_meta.get("axes"):
            axes = ", ".join(str(axis).upper() for axis in effective_meta["axes"])
            lines.append(f"Axes: {axes}")
        return lines

    def _reload_sources(self) -> None:
        if self.document is None:
            return
        with self._timed_ui_operation("Reload sources"):
            current_source_id = self._selected_source_id()
            clear_label_source_cache(self.document)
            self.source_results = {}
            self._source_errors = {}
            self._invalidate_pending_source_resolves()
            descriptors = list_label_sources(self.document)
            self._source_descriptors = {descriptor.source_id: descriptor for descriptor in descriptors}
            self._source_order = [descriptor.source_id for descriptor in descriptors]

            blocker = QtCore.QSignalBlocker(self.source_list)
            self.source_list.clear()
            for descriptor in descriptors:
                item = QtWidgets.QListWidgetItem(format_label_source_list_text(descriptor))
                item.setData(QtCore.Qt.UserRole, descriptor.source_id)
                item.setToolTip(", ".join(format_label_source_badges(descriptor)))
                self.source_list.addItem(item)
            del blocker

            self.source_results[CURRENT_LABEL_SOURCE_ID] = resolve_label_source(
                self.document,
                CURRENT_LABEL_SOURCE_ID,
                force_refresh=True,
            )

            target_source_id = current_source_id if current_source_id in self._source_descriptors else None
            if target_source_id is None and self._source_order:
                target_source_id = self._source_order[0]
            if target_source_id is not None:
                self._select_source_item_by_id(target_source_id)
            else:
                self._clear_preview_state()
                self._update_source_details()

            # Rebuild the Gantt lane combos with the freshly loaded source list.
            # Use the default selection if no rows exist yet (first load), or
            # otherwise repopulate the existing rows preserving their pick.
            if not self._comparison_source_combos:
                self._rebuild_comparison_source_rows(self._default_comparison_source_ids())
            else:
                self._refresh_comparison_source_combo_options()
            self._refresh_comparison_views()
            self._sources_document_id = id(self.document)

    def reload_available_sources(self) -> None:
        self._reload_sources()
        self._update_source_details()

    def preview_source(
        self,
        source_id: str,
        *,
        apply_when_ready: bool = False,
        force_refresh: bool = False,
        compare_with_current: bool = False,
    ) -> None:
        """Select, refresh, and optionally compare/apply one async source."""

        if self.document is None:
            return
        if self._sources_document_id != id(self.document):
            self._reload_sources()
        source_id = str(source_id)
        if force_refresh:
            self._invalidate_pending_source_resolves()
            self.source_results.pop(source_id, None)
            self._source_errors.pop(source_id, None)
            cache = getattr(self.document, "label_source_cache", None)
            if isinstance(cache, dict):
                cache.pop(source_id, None)
            if self.preview_source_id == source_id:
                self._clear_preview_state()
        if compare_with_current:
            requested = [
                candidate
                for candidate in (CURRENT_LABEL_SOURCE_ID, source_id)
                if candidate in self._source_descriptors
            ]
            self._rebuild_comparison_source_rows(requested)
        self._apply_source_after_resolve = (
            source_id if apply_when_ready else None
        )
        self._select_source_item_by_id(source_id)
        if (
            self._selected_source_id() == source_id
            and not self._preview_is_active()
        ):
            self._on_source_selected(self.source_list.currentItem(), None)
        if (
            apply_when_ready
            and self._selected_source_id() == source_id
            and self._preview_is_active()
        ):
            self._apply_source_after_resolve = None
            self._apply_selected_source_to_document()

    def _refresh_detail_plots(self, *, force: bool = False) -> None:
        with self._timed_ui_operation("Refresh comparison view"):
            self._reload_current_snapshot()
            self._refresh_preview_overlay()
            self._update_source_details()
            self._refresh_comparison_views()

    def _reload_current_snapshot(self) -> None:
        if self.document is None or CURRENT_LABEL_SOURCE_ID not in self._source_descriptors:
            return
        self.source_results[CURRENT_LABEL_SOURCE_ID] = resolve_label_source(
            self.document,
            CURRENT_LABEL_SOURCE_ID,
            force_refresh=True,
        )
        if self._selected_source_id() == CURRENT_LABEL_SOURCE_ID:
            self._clear_preview_state()

    def _on_source_selected(self, current: QtWidgets.QListWidgetItem | None, _previous) -> None:
        if current is None or self.document is None:
            self._clear_preview_state()
            self._update_source_details()
            return
        source_id = current.data(QtCore.Qt.UserRole)
        if not source_id:
            self._clear_preview_state()
            self._update_source_details()
            return

        if source_id == CURRENT_LABEL_SOURCE_ID:
            self._clear_preview_state()
            self.statusMessage.emit("Current label state is active in the preview.")
            self._update_source_details()
            return

        if str(source_id).startswith("live:") and source_id not in self.source_results:
            # A pending or unavailable live source has no preview to apply.
            self._clear_preview_state()
            self._request_live_source_resolve(str(source_id))
            self._update_source_details()
            return

        try:
            source_result = self.source_results.get(source_id) or resolve_label_source(
                self.document, source_id
            )
        except Exception as exc:  # noqa: BLE001
            self._source_errors[source_id] = str(exc)
            self._clear_preview_state()
            self.statusMessage.emit(f"Source could not be loaded: {exc}")
            self._update_source_details()
            return

        self._source_errors.pop(source_id, None)
        self.source_results[source_id] = source_result
        self.preview_source_id = source_id
        self.preview_source_result = source_result
        self.preview_source_name = format_label_source_result_display_name(
            source_result
        )
        self.preview_labels = np.asarray(source_result.labels, dtype=int).copy()
        self.preview_confidence = np.asarray(source_result.confidence, dtype=float).copy()
        self._preview_original_labels = self.preview_labels.copy()
        self._preview_original_confidence = self.preview_confidence.copy()
        self.preview_undo_stack.clear()
        self.preview_redo_stack.clear()
        self._refresh_preview_overlay()
        self._sync_selection_visuals()
        self._update_undo_buttons()
        self.statusMessage.emit(f"Preview loaded: {self.preview_source_name}")
        self._update_source_details()

    def _update_source_details(self) -> None:
        source_id = self._selected_source_id()
        if source_id is None:
            self.details_edit.setPlainText("No comparison source selected.")
            return
        descriptor = self._source_descriptors.get(source_id)
        if descriptor is None:
            self.details_edit.setPlainText(f"No metadata for source {source_id}.")
            return

        if (
            self._preview_is_active()
            and source_id == self.preview_source_id
            and self.preview_source_result is not None
        ):
            labels = self.preview_labels
            result_meta = dict(self.preview_source_result.meta)
        else:
            source_result = self.source_results.get(source_id)
            labels = source_result.labels if source_result is not None else None
            result_meta = dict(source_result.meta) if source_result is not None else {}

        if labels is None:
            lines = self._descriptor_lines(descriptor)
            error_text = self._source_errors.get(source_id)
            if error_text:
                lines.extend(["", "Errors:", error_text])
            else:
                lines.extend(["", "Status:", "Source not loaded yet."])
            self.details_edit.setPlainText("\n".join(lines))
            return

        counts = Counter(int(value) for value in labels)
        lines = self._descriptor_lines(descriptor, result_meta=result_meta)
        lines.extend(["", f"Length: {len(labels)} Samples"])
        if self.document is not None and len(labels) == len(self.document.labels):
            agreement = int(np.sum(np.asarray(labels, dtype=int) == np.asarray(self.document.labels, dtype=int)))
            agreement_pct = (agreement / len(labels) * 100.0) if len(labels) else 0.0
            lines.append(
                f"Agreement with current label state: {agreement}/{len(labels)} ({agreement_pct:.1f}%)"
            )
        if (
            source_id == CURRENT_LABEL_SOURCE_ID
            and self.document is not None
            and self.document.current_label_origin
        ):
            origin = self.document.current_label_origin
            lines.extend(
                [
                    "",
                    "Current Origin:",
                    f"  Storage: {origin.get('storage_kind', '-')}",
                    f"  Source: {origin.get('display_name', origin.get('source_id', '-'))}",
                ]
            )
        lines.extend(["", "Label counts:"])
        for label_id, count in sorted(counts.items()):
            if is_unlabeled_label(label_id):
                label_text = UNLABELED_LABEL_NAME
            else:
                label_text = LABEL_COLOR_MAP.get(label_id, ("#bbbbbb", f"Label {label_id}"))[1]
            lines.append(f"  {label_id}: {label_text:<16} {count}")
        lines.extend(
            [
                "",
                "Note:",
                "Selection only creates a preview.",
                "Only the 'Apply Current Labels' button writes",
                "the source into the current label state.",
            ]
        )
        if (
            self._preview_is_active()
            and source_id == self.preview_source_id
            and self._preview_is_modified()
        ):
            lines.extend(
                [
                    "",
                    "Status:",
                    "The preview was modified interactively afterwards.",
                ]
            )
        self.details_edit.setPlainText("\n".join(lines))

    # Preview undo/redo

    def _push_preview_undo(self, start: int, end: int, old_labels, old_confidence) -> None:
        self.preview_undo_stack.append((start, end, old_labels.copy(), old_confidence.copy()))
        if len(self.preview_undo_stack) > 100:
            self.preview_undo_stack = self.preview_undo_stack[-100:]
        self.preview_redo_stack.clear()
        self._update_undo_buttons()

    def _update_undo_buttons(self) -> None:
        self.undo_button.setEnabled(self.can_undo())
        self.redo_button.setEnabled(self.can_redo())

    def can_undo(self) -> bool:
        if self._preview_is_active():
            return bool(self.preview_undo_stack)
        return super().can_undo()

    def can_redo(self) -> bool:
        if self._preview_is_active():
            return bool(self.preview_redo_stack)
        return super().can_redo()

    def undo(self) -> None:
        if self._preview_is_active():
            if not self.preview_undo_stack:
                return
            start, end, old_labels, old_conf = self.preview_undo_stack.pop()
            current_labels = self.preview_labels[start:end].copy()
            current_conf = self.preview_confidence[start:end].copy()
            self.preview_redo_stack.append((start, end, current_labels, current_conf))
            self.preview_labels[start:end] = old_labels
            self.preview_confidence[start:end] = old_conf
            self._refresh_preview_overlay()
            self._update_source_details()
            self._update_undo_buttons()
            self.statusMessage.emit("Undo executed for preview.")
            return
        super().undo()

    def redo(self) -> None:
        if self._preview_is_active():
            if not self.preview_redo_stack:
                return
            start, end, redo_labels, redo_conf = self.preview_redo_stack.pop()
            current_labels = self.preview_labels[start:end].copy()
            current_conf = self.preview_confidence[start:end].copy()
            self.preview_undo_stack.append((start, end, current_labels, current_conf))
            self.preview_labels[start:end] = redo_labels
            self.preview_confidence[start:end] = redo_conf
            self._refresh_preview_overlay()
            self._update_source_details()
            self._update_undo_buttons()
            self.statusMessage.emit("Redo executed for preview.")
            return
        super().redo()

    # Apply

    def _apply_label(self, label_id: int) -> None:
        if not self._preview_is_active():
            super()._apply_label(label_id)
            return
        if (
            self.preview_source_result is not None
            and not self.preview_source_result.descriptor.editable_preview
        ):
            self.statusMessage.emit("This source is not editable in the preview.")
            return
        ranges = self._current_label_application_ranges()
        start = min(range_start for range_start, _range_end in ranges)
        end = max(range_end for _range_start, range_end in ranges)
        old_labels = self.preview_labels[start:end].copy()
        old_confidence = self.preview_confidence[start:end].copy()
        self._push_preview_undo(start, end, old_labels, old_confidence)
        confidence = float(self.confidence_combo.currentData())
        for range_start, range_end in ranges:
            self.preview_labels[range_start:range_end] = int(label_id)
            self.preview_confidence[range_start:range_end] = confidence
        self._refresh_preview_overlay()
        self._update_source_details()
        target_text = "selected areas" if len(ranges) > 1 else "selection"
        self.statusMessage.emit(
            f"Preview label '{LABEL_COLOR_MAP[label_id][1]}' applied to {target_text}."
        )
        self._reset_confidence_to_certain_after_label_if_needed(confidence)

    def _apply_engagement_label(self, label_id: int) -> None:
        if self._preview_is_active():
            self.statusMessage.emit("Process labels are not edited in the source preview.")
            return
        super()._apply_engagement_label(label_id)

    def _apply_selected_source_to_document(self) -> None:
        if self.document is None or not self._preview_is_active() or self.preview_source_result is None:
            return
        if not bool(self.preview_source_result.descriptor.can_apply):
            self.statusMessage.emit("This source is preview-only and cannot be applied.")
            return

        labels_to_apply = self.preview_labels
        confidence_to_apply = self.preview_confidence
        applied_preview_modified = False
        applied_original_source = True

        if self._preview_is_modified():
            result = QtWidgets.QMessageBox.question(
                self,
                "Apply Modified Preview?",
                "The preview was modified interactively after loading.\n\n"
                "Yes: apply the modified preview\n"
                "No: apply the original source without these additional changes\n"
                "Cancel: apply nothing",
                QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No | QtWidgets.QMessageBox.Cancel,
                QtWidgets.QMessageBox.Yes,
            )
            if result == QtWidgets.QMessageBox.Cancel:
                return
            if result == QtWidgets.QMessageBox.No:
                labels_to_apply = self._preview_original_labels
                confidence_to_apply = self._preview_original_confidence
            else:
                applied_preview_modified = True
                applied_original_source = False

        full_start = 0
        full_end = len(self.document.labels)
        old_labels = self.document.labels.copy()
        old_confidence = self.document.confidence.copy()
        self.undo_stack.append((full_start, full_end, old_labels, old_confidence))
        if len(self.undo_stack) > 100:
            del self.undo_stack[:-100]
        self.redo_stack.clear()

        self.document.labels[:] = np.asarray(labels_to_apply, dtype=int)
        self.document.confidence[:] = np.asarray(confidence_to_apply, dtype=float)
        self._replace_tracks_from_legacy_labels()
        self.document.dirty = True
        record_label_source_application(
            self.document,
            self.preview_source_result,
            applied_preview_modified=applied_preview_modified,
            applied_original_source=applied_original_source,
        )
        self.source_results[CURRENT_LABEL_SOURCE_ID] = resolve_label_source(
            self.document,
            CURRENT_LABEL_SOURCE_ID,
            force_refresh=True,
        )
        source_name = self.preview_source_name
        self._clear_preview_state()
        self._select_source_item_by_id(CURRENT_LABEL_SOURCE_ID)
        self._update_undo_buttons()
        self.documentDirtyChanged.emit(True)
        self.labelsChanged.emit()
        self.statusMessage.emit(f"Labels applied from preview: {source_name}")

    # Statistics side panel
    # These overrides redirect the Dashboard parent's segment-statistics
    # hooks to the comparison-specific side panel (pressing ``I`` toggles
    # the panel, the Statistics button shows it).

    def _show_segment_statistics(self) -> None:
        window = self.window()
        if hasattr(window, "show_comparison_statistics_for_page"):
            window.show_comparison_statistics_for_page(self)
            return
        self._show_comparison_statistics_dialog()

    def _toggle_segment_statistics(self) -> None:
        window = self.window()
        if hasattr(window, "toggle_comparison_statistics_for_page"):
            window.toggle_comparison_statistics_for_page(self)
            return
        self._show_comparison_statistics_dialog()

    def _show_comparison_statistics_dialog(self) -> None:
        """Fallback when the comparison page is hosted outside the main window."""

        from labeling_tool.ui.widgets import ComparisonStatisticsView

        dialog = QtWidgets.QDialog(self)
        dialog.setWindowTitle("Comparison Statistics")
        dialog.resize(720, 520)
        layout = QtWidgets.QVBoxLayout(dialog)
        view = ComparisonStatisticsView(dialog)
        sources, fs, label_track = self.comparison_statistics_context()
        view.set_context(sources, fs=fs, label_track=label_track)
        layout.addWidget(view, stretch=1)
        button_box = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Close, parent=dialog)
        button_box.rejected.connect(dialog.reject)
        layout.addWidget(button_box)
        dialog.exec()
