# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Metric timeline page for time-contextual segment statistics.

This page is the time-domain counterpart to the segment statistics panel: it
shows how selected scalar metrics evolve over the complete measurement while
reusing the Dashboard's selection, zoom, track, and labeling controls.  The page
is intentionally metric-centric rather than model-centric.  ML confidence can
be added later as one more trace, but the page remains useful without any model
being configured.
"""

from __future__ import annotations

from dataclasses import dataclass

from PySide6 import QtCore, QtGui, QtWidgets

from labeling_tool.services.metric_timeline_service import (
    MetricTimelineResult,
    available_metric_definitions,
    build_metric_timeline,
    default_metric_names,
)
from labeling_tool.ui.background_tasks import (
    get_background_task_manager,
)
from labeling_tool.ui.constants import PAGE_TITLE_STYLE
from labeling_tool.ui.dialogs.segment_statistics_dialog import (
    refresh_segment_statistics_dialog,
)
from labeling_tool.ui.label_display import (
    label_arrays_for_document,
    label_track_display,
)
from labeling_tool.ui.pages.dashboard_page import DashboardPage
from labeling_tool.ui.widgets import (
    LabelTracksWidget,
    MaximizablePanel,
    MetricTimelineWidget,
    OverviewPlotWidget,
)


@dataclass(frozen=True)
class _MetricTimelineRequest:
    """Immutable payload passed from the Qt page to the worker thread."""

    cache_key: tuple
    signal_x: object
    signal_y: object
    signal_z: object
    fs: float
    rpm: float
    num_teeth: int
    axis: str
    metric_names: tuple[str, ...]
    encoder_angles: object
    encoder_source: str | None
    tooth_frequency_profile: dict | None


class _MetricTimelineWorker(QtCore.QObject):
    """Run metric timeline computation off the GUI thread."""

    finished = QtCore.Signal(object, object)
    failed = QtCore.Signal(object, str)
    progress = QtCore.Signal(str)

    def __init__(self, request: _MetricTimelineRequest, cancel_callback, parent=None):
        super().__init__(parent)
        self._request = request
        self._cancel_callback = cancel_callback

    @QtCore.Slot()
    def run(self) -> None:
        try:
            result = build_metric_timeline(
                signal_x=self._request.signal_x,
                signal_y=self._request.signal_y,
                signal_z=self._request.signal_z,
                fs=self._request.fs,
                rpm=self._request.rpm,
                num_teeth=self._request.num_teeth,
                axis=self._request.axis,
                metric_names=self._request.metric_names,
                encoder_angles=self._request.encoder_angles,
                encoder_source=self._request.encoder_source,
                tooth_frequency_profile=self._request.tooth_frequency_profile,
                progress_callback=self.progress.emit,
                cancel_callback=self._cancel_callback,
            )
        except InterruptedError:
            self.failed.emit(self._request.cache_key, "Metric timeline computation canceled.")
        except Exception as exc:  # pragma: no cover - exercised through GUI failure path.
            self.failed.emit(self._request.cache_key, str(exc))
        else:
            self.finished.emit(self._request.cache_key, result)


class MetricTimelinePage(DashboardPage):
    """Page that plots selected metrics over time."""

    def __init__(self, parent=None):
        self._metric_definitions = available_metric_definitions()
        self._metric_cache: dict[tuple, MetricTimelineResult] = {}
        self._metric_worker_running = False
        self._metric_cancel_requested = False
        self._metric_refresh_pending = False
        self._current_metric_cache_key: tuple | None = None
        self._metric_summary_text = "Select metrics and load a file to compute traces."
        self._metric_hover_text = ""
        self._metric_picker_visible = False
        self._metric_picker_last_width = 360
        self._metric_background_track = "none"
        super().__init__(parent)

    def _performance_page_label(self) -> str:
        return "Metric Timeline"

    def _selection_guard_plot_factor(self) -> int:
        # This page renders aggregate window traces rather than heavy detail
        # plots, so selections can be larger before the inherited guard warns.
        visible_axis_count = max(1, sum(1 for visible in self.visible_axes.values() if visible))
        return visible_axis_count + 1

    def _build_ui(self) -> None:
        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(8)

        title = QtWidgets.QLabel("Metric Timeline")
        title.setStyleSheet(PAGE_TITLE_STYLE)
        root.addWidget(title)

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
        self.segment_stats_button.setToolTip("Show metrics for the current segment.")
        self.segment_stats_button.clicked.connect(self._show_segment_statistics)
        header_row.addWidget(self.segment_stats_button)

        self.refresh_metrics_button = QtWidgets.QPushButton("Refresh Metrics")
        self.refresh_metrics_button.setToolTip("Recompute the selected metric traces for this file.")
        self.refresh_metrics_button.clicked.connect(lambda: self._refresh_detail_plots(force=True))
        header_row.addWidget(self.refresh_metrics_button)

        self.metric_picker_toggle_button = QtWidgets.QPushButton("Select Metric Tracks")
        self.metric_picker_toggle_button.setCheckable(True)
        self.metric_picker_toggle_button.setToolTip("Show or hide the metric track selection panel.")
        self.metric_picker_toggle_button.toggled.connect(self._set_metric_picker_visible)
        header_row.addWidget(self.metric_picker_toggle_button)

        header_row.addStretch(1)
        self.status_label = QtWidgets.QLabel("")
        header_row.addWidget(self.status_label)
        root.addLayout(header_row)

        self.overview_container = QtWidgets.QWidget()
        overview_container_layout = QtWidgets.QVBoxLayout(self.overview_container)
        overview_container_layout.setContentsMargins(0, 0, 0, 0)
        overview_container_layout.setSpacing(2)

        self.overview_view = OverviewPlotWidget()
        self.overview_view.set_legend_config_key("metric_timeline_overview_plot")
        self.overview_view.set_label_track(self.active_label_track)
        self.overview_view.set_label_overlay_visible(False)
        self.overview_view.set_boundary_mode(self.label_boundary_mode)
        self.overview_view.getAxis("left").setWidth(MetricTimelineWidget.LANE_LABEL_WIDTH)
        self.overview_view.selectionChanged.connect(self._on_overview_selection_changed)
        self.overview_view.viewportChanged.connect(self._on_overview_viewport_changed)
        self.overview_view.pointActivated.connect(self._on_overview_point_clicked)
        self.overview_view.modifiedPointActivated.connect(self._on_overview_modified_point_clicked)
        self.overview_view.pendingAnchorMoved.connect(self._on_free_selection_anchor_moved)
        self.overview_view.labelContextRequested.connect(self._show_overview_label_context_menu)
        self.overview_view.viewportGeometryChanged.connect(
            lambda _left, _right: self._sync_label_tracks_to_overview()
        )
        self.overview_view.cursorMoved.connect(self._sync_metric_cursor_from_overview)
        self.overview_view.cursorLeft.connect(self._clear_synced_time_cursors)
        overview_container_layout.addWidget(self.overview_view, stretch=1)

        self.label_tracks_view = LabelTracksWidget()
        self.label_tracks_view.set_boundary_mode(self.label_boundary_mode)
        self.label_tracks_view.segmentSelectionRequested.connect(self._on_label_track_segment_selected)
        self.label_tracks_view.segmentContextRequested.connect(self._show_label_track_context_menu)
        overview_container_layout.addWidget(self.label_tracks_view)

        self.overview_panel = MaximizablePanel(self.overview_container, title="Acceleration Context + Labels")
        self.overview_view.set_maximizable_panel(self.overview_panel)
        root.addWidget(self.overview_panel, stretch=2)

        selection_row = QtWidgets.QHBoxLayout()
        self._add_selection_toolbar_to_layout(selection_row)
        root.addLayout(selection_row)

        self.lower_splitter = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        self.lower_splitter.setChildrenCollapsible(False)
        self.metric_picker_panel = self._build_metric_picker()
        self.lower_splitter.addWidget(self.metric_picker_panel)

        timeline_container = QtWidgets.QWidget()
        timeline_layout = QtWidgets.QVBoxLayout(timeline_container)
        timeline_layout.setContentsMargins(0, 0, 0, 0)
        timeline_layout.setSpacing(4)
        self.metric_timeline_view = MetricTimelineWidget()
        self.metric_timeline_view.hoverStatusChanged.connect(self._on_metric_hover_status_changed)
        self.metric_timeline_view.cursorMoved.connect(self._sync_overview_cursor_from_metrics)
        self.metric_timeline_view.cursorLeft.connect(self._clear_synced_time_cursors)
        self.metric_timeline_view.setContextMenuPolicy(QtCore.Qt.CustomContextMenu)
        self.metric_timeline_view.customContextMenuRequested.connect(
            self._show_metric_timeline_context_menu
        )
        self.metric_timeline_scroll = QtWidgets.QScrollArea()
        self.metric_timeline_scroll.setWidgetResizable(True)
        self.metric_timeline_scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        self.metric_timeline_scroll.setWidget(self.metric_timeline_view)
        self.metric_timeline_scroll.verticalScrollBar().rangeChanged.connect(
            lambda _minimum, _maximum: self._sync_label_tracks_to_overview()
        )
        timeline_layout.addWidget(self.metric_timeline_scroll, stretch=1)
        self.metric_summary_label = QtWidgets.QLabel(self._metric_summary_text)
        self.metric_summary_label.setStyleSheet("color: #555555;")
        timeline_layout.addWidget(self.metric_summary_label)
        self.lower_splitter.addWidget(timeline_container)
        self.lower_splitter.setStretchFactor(0, 0)
        self.lower_splitter.setStretchFactor(1, 1)
        self.lower_splitter.setSizes([0, 1180])
        root.addWidget(self.lower_splitter, stretch=4)
        self._set_metric_picker_visible(False)

        self._metric_item_change_timer = QtCore.QTimer(self)
        self._metric_item_change_timer.setSingleShot(True)
        self._metric_item_change_timer.setInterval(450)
        self._metric_item_change_timer.timeout.connect(lambda: self._refresh_detail_plots(force=True))

        self._update_mode_button()
        self._update_confidence_visual()

    def _build_metric_picker(self) -> QtWidgets.QWidget:
        group = QtWidgets.QGroupBox("Metric Tracks")
        group.setMinimumWidth(320)
        layout = QtWidgets.QVBoxLayout(group)

        axis_row = QtWidgets.QHBoxLayout()
        axis_row.addWidget(QtWidgets.QLabel("Metric Axis"))
        self.metric_axis_combo = QtWidgets.QComboBox()
        for label, value in (
            ("X", "x"),
            ("Y", "y"),
            ("Z", "z"),
            ("X+Y", "xy"),
            ("X+Z", "xz"),
            ("Y+Z", "yz"),
            ("X+Y+Z", "xyz"),
        ):
            self.metric_axis_combo.addItem(label, value)
        self.metric_axis_combo.currentIndexChanged.connect(lambda _idx: self._refresh_detail_plots(force=True))
        axis_row.addWidget(self.metric_axis_combo, stretch=1)
        layout.addLayout(axis_row)

        button_row = QtWidgets.QHBoxLayout()
        default_button = QtWidgets.QPushButton("Default")
        default_button.clicked.connect(self._select_default_metrics)
        button_row.addWidget(default_button)
        none_button = QtWidgets.QPushButton("None")
        none_button.clicked.connect(lambda: self._set_metric_items_checked(set()))
        button_row.addWidget(none_button)
        all_button = QtWidgets.QPushButton("All")
        all_button.clicked.connect(lambda: self._set_metric_items_checked({definition.name for definition in self._metric_definitions}))
        button_row.addWidget(all_button)
        layout.addLayout(button_row)

        self.metric_list = QtWidgets.QListWidget()
        self.metric_list.setAlternatingRowColors(True)
        self.metric_list.itemChanged.connect(self._on_metric_item_changed)
        layout.addWidget(self.metric_list, stretch=1)
        self._populate_metric_list()
        return group

    def _set_metric_picker_visible(self, visible: bool) -> None:
        visible = bool(visible)
        self._metric_picker_visible = visible
        if not hasattr(self, "metric_picker_panel"):
            return

        if visible:
            current_sizes = self.lower_splitter.sizes() if hasattr(self, "lower_splitter") else []
            if current_sizes and current_sizes[0] > 0:
                self._metric_picker_last_width = max(300, int(current_sizes[0]))
            self.metric_picker_panel.show()
            total_width = max(1, self.lower_splitter.width())
            picker_width = min(max(300, self._metric_picker_last_width), max(300, total_width // 2))
            self.lower_splitter.setSizes([picker_width, max(1, total_width - picker_width)])
        else:
            current_sizes = self.lower_splitter.sizes() if hasattr(self, "lower_splitter") else []
            if current_sizes and current_sizes[0] > 0:
                self._metric_picker_last_width = max(300, int(current_sizes[0]))
            self.metric_picker_panel.hide()
            self.lower_splitter.setSizes([0, max(1, self.lower_splitter.width())])

        blocker = QtCore.QSignalBlocker(self.metric_picker_toggle_button)
        self.metric_picker_toggle_button.setChecked(visible)
        del blocker
        self.metric_picker_toggle_button.setText(
            "Hide Metric Track Selection" if visible else "Select Metric Tracks"
        )
        self.metric_picker_toggle_button.setToolTip(
            "Hide the metric track selection panel."
            if visible
            else "Show the metric track selection panel."
        )
        self._sync_label_tracks_to_overview()

    def _set_metric_summary_text(self, text: str) -> None:
        self._metric_summary_text = str(text or "")
        if not getattr(self, "_metric_hover_text", ""):
            self.metric_summary_label.setText(self._metric_summary_text)

    def _on_metric_hover_status_changed(self, text: str) -> None:
        self._metric_hover_text = str(text or "")
        self.metric_summary_label.setText(self._metric_hover_text or self._metric_summary_text)

    def _set_metric_background_track(self, track: str) -> None:
        normalized = str(track or "none").strip().lower()
        if normalized == "process":
            normalized = "engagement"
        if normalized not in {"none", "engagement", "stability"}:
            normalized = "none"
        self._metric_background_track = normalized
        self._sync_metric_label_background()
        if normalized == "none":
            self.statusMessage.emit("Metric timeline label background: off.")
            return
        display = label_track_display(normalized)
        self.statusMessage.emit(f"Metric timeline label background: {display.title}.")

    def _sync_metric_label_background(self) -> None:
        if not hasattr(self, "metric_timeline_view"):
            return
        if self.document is None or self._metric_background_track == "none":
            self.metric_timeline_view.set_label_background(None)
            return
        labels, confidence, display = label_arrays_for_document(
            self.document,
            self._metric_background_track,
        )
        self.metric_timeline_view.set_label_background(display.key, labels, confidence)

    def _show_metric_timeline_context_menu(self, pos: QtCore.QPoint) -> None:
        menu = QtWidgets.QMenu(self.metric_timeline_view)

        picker_action = menu.addAction("Select Metric Tracks")
        picker_action.setCheckable(True)
        picker_action.setChecked(self._metric_picker_visible)
        picker_action.triggered.connect(self._set_metric_picker_visible)

        menu.addSeparator()
        background_menu = menu.addMenu("Label Background")
        action_group = QtGui.QActionGroup(background_menu)
        action_group.setExclusive(True)
        options = (
            ("none", "Off"),
            ("engagement", "Process Labels"),
            ("stability", "Stability Labels"),
        )
        for value, label in options:
            action = background_menu.addAction(label)
            action.setCheckable(True)
            action.setChecked(value == self._metric_background_track)
            action_group.addAction(action)
            action.triggered.connect(
                lambda _checked=False, current=value: self._set_metric_background_track(current)
            )

        menu.exec(self.metric_timeline_view.mapToGlobal(pos))

    def _populate_metric_list(self) -> None:
        default_names = set(default_metric_names())
        blocker = QtCore.QSignalBlocker(self.metric_list)
        self.metric_list.clear()
        for definition in self._metric_definitions:
            item = QtWidgets.QListWidgetItem(f"{definition.label}  [{definition.category_label}]")
            item.setData(QtCore.Qt.UserRole, definition.name)
            item.setToolTip(definition.name)
            item.setFlags(item.flags() | QtCore.Qt.ItemIsUserCheckable)
            item.setCheckState(QtCore.Qt.Checked if definition.name in default_names else QtCore.Qt.Unchecked)
            self.metric_list.addItem(item)
        del blocker

    def _select_default_metrics(self) -> None:
        self._set_metric_items_checked(set(default_metric_names()))

    def _set_metric_items_checked(self, checked_names: set[str]) -> None:
        blocker = QtCore.QSignalBlocker(self.metric_list)
        for row in range(self.metric_list.count()):
            item = self.metric_list.item(row)
            name = str(item.data(QtCore.Qt.UserRole))
            item.setCheckState(QtCore.Qt.Checked if name in checked_names else QtCore.Qt.Unchecked)
        del blocker
        self._refresh_detail_plots(force=True)

    def _on_metric_item_changed(self, _item: QtWidgets.QListWidgetItem) -> None:
        if self.document is not None:
            self._metric_item_change_timer.start()

    def _selected_metric_names(self) -> tuple[str, ...]:
        names: list[str] = []
        for row in range(self.metric_list.count()):
            item = self.metric_list.item(row)
            if item.checkState() == QtCore.Qt.Checked:
                names.append(str(item.data(QtCore.Qt.UserRole)))
        return tuple(names)

    def _metric_axis(self) -> str:
        data = self.metric_axis_combo.currentData()
        return str(data or "x")

    def _metric_cache_key(self) -> tuple | None:
        if self.document is None:
            return None
        return (
            getattr(self.document, "file_path", ""),
            int(len(self.document.signal_x)),
            float(self.document.fs),
            float(self.document.rpm or 0.0),
            int(self.document.num_teeth),
            self._metric_axis(),
            self._selected_metric_names(),
        )

    def _sync_axis_availability(self) -> None:
        super()._sync_axis_availability()
        if self.document is None or not hasattr(self, "metric_axis_combo"):
            return
        available = {
            "x": self.document.signal_x is not None,
            "y": self.document.signal_y is not None,
            "z": self.document.signal_z is not None,
        }
        for index in range(self.metric_axis_combo.count()):
            value = str(self.metric_axis_combo.itemData(index) or "x")
            enabled = all(available.get(axis, False) for axis in value)
            self.metric_axis_combo.model().item(index).setEnabled(enabled)
        current_value = self._metric_axis()
        if not all(available.get(axis, False) for axis in current_value):
            self.metric_axis_combo.setCurrentIndex(0)

    def set_document(self, document, *, refresh_view: bool = True) -> None:
        """Wire a measurement document into the page without Dashboard detail plots."""

        self._cancel_metric_worker()
        self._invalidate_batch_range_cache()
        self._current_metric_cache_key = None
        self.metric_timeline_view.set_result(None)
        if document is None:
            self.document = None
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
            self.metric_timeline_view.set_document_context(duration_s=0.0, fs=1.0)
            self._sync_metric_label_background()
            self._clear_synced_time_cursors()
            self.status_label.clear()
            self._set_metric_summary_text("Select metrics and load a file to compute traces.")
            self._update_selection_input_controls()
            refresh_segment_statistics_dialog(self, None, (0, 0), label_track=self.active_label_track)
            return

        self.document = document
        self._bind_document_edit_history(document)
        self._ensure_annotation_metadata_arrays()
        self._selection_cache_state()
        selectable_batches = self._selectable_batch_ranges()
        self.batch_selection_ranges = []
        self.free_selection_anchor_idx = None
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
        self.metric_timeline_view.set_document_context(duration_s=document.total_duration_s, fs=document.fs)
        self._sync_metric_label_background()
        self._sync_label_tracks_to_overview()
        self._clear_synced_time_cursors()
        if refresh_view:
            self.refresh(force_detail_refresh=True)
        refresh_segment_statistics_dialog(self, self.document, self.current_selection, label_track=self.active_label_track)

    def refresh(self, *, force_detail_refresh: bool = False) -> None:
        if self.document is None:
            return
        with self._timed_ui_operation("Refresh metric timeline"):
            self._sync_selection_inputs()
            self._refresh_overview()
            self._refresh_detail_plots(force=force_detail_refresh)
            self._update_status_text()

    def preload_metric_timeline(self) -> None:
        """Start the metric worker without requiring the Metrics page to be visible."""

        if self.document is None or self._metric_worker_running:
            return
        self._refresh_detail_plots(force=False)

    def _refresh_detail_plots(self, *, force: bool = False) -> None:
        if self.document is None:
            return
        key = self._metric_cache_key()
        if key is None:
            return
        if not force and key in self._metric_cache:
            self._apply_metric_timeline_result(key, self._metric_cache[key])
            return
        if self._metric_worker_running:
            self._metric_refresh_pending = True
            self._cancel_metric_worker()
            return
        if not self._selected_metric_names():
            self.metric_timeline_view.set_result(None)
            self._set_metric_summary_text("No metric tracks selected.")
            return
        self._start_metric_worker(key)

    def _start_metric_worker(self, key: tuple) -> None:
        if self.document is None:
            return
        self._metric_cancel_requested = False
        self._metric_refresh_pending = False
        request = _MetricTimelineRequest(
            cache_key=key,
            signal_x=self.document.signal_x,
            signal_y=self.document.signal_y,
            signal_z=self.document.signal_z,
            fs=float(self.document.fs),
            rpm=float(self.document.rpm or 0.0),
            num_teeth=int(self.document.num_teeth),
            axis=self._metric_axis(),
            metric_names=self._selected_metric_names(),
            encoder_angles=self.document.batch_plan.get("wrapped_angles"),
            encoder_source=self.document.batch_plan.get("source"),
            tooth_frequency_profile=self.document.tooth_frequency_profile,
        )
        self.refresh_metrics_button.setEnabled(False)
        self._set_metric_summary_text("Computing metric timeline ...")
        worker = _MetricTimelineWorker(request, lambda: self._metric_cancel_requested)
        worker.progress.connect(self._set_metric_summary_text)
        worker.finished.connect(self._on_metric_worker_finished)
        worker.failed.connect(self._on_metric_worker_failed)
        self._metric_worker_running = True
        get_background_task_manager().start_task(
            worker,
            name="Metric timeline computation",
            finish_signals=(worker.finished, worker.failed),
            cancel=self._cancel_metric_worker,
        )

    def _cancel_metric_worker(self) -> None:
        self._metric_cancel_requested = True

    def _on_metric_worker_finished(self, key: object, result: object) -> None:
        self._on_metric_worker_done()
        if not isinstance(result, MetricTimelineResult):
            return
        self._metric_cache[tuple(key)] = result
        if tuple(key) == self._metric_cache_key():
            self._apply_metric_timeline_result(tuple(key), result)

    def _on_metric_worker_failed(self, _key: object, message: str) -> None:
        self._on_metric_worker_done()
        if not self._metric_refresh_pending:
            self._set_metric_summary_text(str(message))
            self.statusMessage.emit(str(message))

    def _on_metric_worker_done(self) -> None:
        self._metric_worker_running = False
        self.refresh_metrics_button.setEnabled(True)
        if self._metric_refresh_pending and self.document is not None:
            self._metric_refresh_pending = False
            QtCore.QTimer.singleShot(0, lambda: self._refresh_detail_plots(force=True))

    def _apply_metric_timeline_result(self, key: tuple, result: MetricTimelineResult) -> None:
        self._current_metric_cache_key = key
        self.metric_timeline_view.set_result(result)
        self._sync_label_tracks_to_overview()
        self._set_metric_summary_text(
            f"{len(result.tracks)} metric tracks | {len(result.windows)} windows | "
            f"window={result.window_size_samples} samples | step={result.step_samples} samples"
        )

    def _overview_plot_bounds_for_widget(self, target: QtWidgets.QWidget) -> tuple[int, int] | None:
        """Return the overview plot data viewport converted into target-local pixels."""

        bounds = self.overview_view.data_viewport_x_bounds()
        if bounds is None:
            return None
        left, right = bounds
        left_global = self.overview_view.mapToGlobal(QtCore.QPoint(int(left), 0))
        right_global = self.overview_view.mapToGlobal(QtCore.QPoint(int(right), 0))
        local_left = target.mapFromGlobal(left_global).x()
        local_right = target.mapFromGlobal(right_global).x()
        if local_right <= local_left:
            return None
        return int(local_left), int(local_right)

    def _metric_scrollbar_reserved_width(self) -> int:
        if not hasattr(self, "metric_timeline_scroll"):
            return 0
        scrollbar = self.metric_timeline_scroll.verticalScrollBar()
        if scrollbar is None or scrollbar.maximum() <= scrollbar.minimum():
            return 0
        return max(0, int(scrollbar.sizeHint().width()))

    def _sync_overview_metric_scrollbar_spacer(self) -> bool:
        if not hasattr(self, "overview_view"):
            return False
        return bool(
            self.overview_view.set_data_viewport_right_spacer(
                self._metric_scrollbar_reserved_width()
            )
        )

    def _sync_label_tracks_to_overview(self) -> None:
        if self._sync_overview_metric_scrollbar_spacer():
            QtCore.QTimer.singleShot(0, self._sync_label_tracks_to_overview)
            return
        super()._sync_label_tracks_to_overview()
        if not hasattr(self, "metric_timeline_view") or self.document is None:
            return
        x_min, x_max = self.overview_view.viewRange()[0]
        self.metric_timeline_view.set_view_range(float(x_min), float(x_max))
        self.metric_timeline_view.set_selection(self.current_selection)
        bounds = self._overview_plot_bounds_for_widget(self.metric_timeline_view)
        if bounds is not None:
            self.metric_timeline_view.set_plot_viewport_x_bounds(*bounds)
        if self._last_crosshair_time_s is None:
            self.metric_timeline_view.clear_synced_time_cursor()
        else:
            self.metric_timeline_view.set_synced_time_cursor(float(self._last_crosshair_time_s))

    def _sync_selection_visuals(self) -> None:
        super()._sync_selection_visuals()
        if hasattr(self, "metric_timeline_view"):
            self.metric_timeline_view.set_selection(self.current_selection)

    def _set_label_tracks_time_cursor(self, time_s: float) -> None:
        super()._set_label_tracks_time_cursor(time_s)
        if hasattr(self, "metric_timeline_view"):
            self.metric_timeline_view.set_synced_time_cursor(float(time_s))

    def _clear_label_tracks_hover_status(self) -> None:
        super()._clear_label_tracks_hover_status()
        if hasattr(self, "metric_timeline_view"):
            self.metric_timeline_view.clear_hover_status()

    def _clear_synced_time_cursors(self) -> None:
        super()._clear_synced_time_cursors()
        if hasattr(self, "metric_timeline_view"):
            self.metric_timeline_view.clear_synced_time_cursor()

    def _sync_metric_cursor_from_overview(self, x_value: float, _y_value: float) -> None:
        time_s = float(x_value)
        self._last_crosshair_time_s = time_s
        self._set_label_tracks_time_cursor(time_s)
        self._update_label_tracks_hover_from_time(time_s)

    def _sync_overview_cursor_from_metrics(self, x_value: float, _y_value: float) -> None:
        time_s = float(x_value)
        self._last_crosshair_time_s = time_s
        if self.crosshair_sync_enabled:
            self.overview_view.set_synced_time_cursor(time_s, label=f"t={time_s:.4f}s")
        self._set_label_tracks_time_cursor(time_s)
        self._update_label_tracks_hover_from_time(time_s)

    def _set_zoom_mode(self, mode: str) -> None:
        self.zoom_mode = mode
        self.zoom_mode_button.setText("Zoom: Rect" if mode == "rect" else "Zoom: Pan")
        self.overview_view.set_zoom_mode(mode)
