# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""PyQtGraph-backed stacked scalar metric timelines.

The widget receives a ``MetricTimelineResult`` from
``services.metric_timeline_service`` and renders all metric lanes in one shared
PyQtGraph ViewBox.  Sharing the same x-axis transform as the other PyQtGraph
plots avoids the pixel-drift that occurred when this view manually converted
time values into QWidget paint coordinates.
"""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from labeling_tool.services.metric_timeline_service import (
    MetricTimelineResult,
    MetricTimelineTrack,
)
from labeling_tool.ui.constants import (
    LABEL_COLOR_ALPHA,
    PLOT_BACKGROUND_COLOR,
    PLOT_GRID_ALPHA,
    SYNCED_TIME_CURSOR_COLOR,
    SYNCED_TIME_CURSOR_WIDTH,
)
from labeling_tool.ui.label_display import (
    is_empty_track_label,
    label_color,
    normalize_label_track,
)
from labeling_tool.ui.widgets.plot_utils import (
    build_label_segments,
    pyqtgraph_data_viewport_x_bounds,
    pyqtgraph_data_x_to_viewport_x,
)


class MetricTimelineWidget(pg.PlotWidget):
    """Draw robustly scaled metric traces as aligned horizontal lanes."""

    hoverStatusChanged = QtCore.Signal(str)
    cursorMoved = QtCore.Signal(float, float)
    cursorLeft = QtCore.Signal()

    DEFAULT_STATUS_TEXT = ""
    LANE_LABEL_WIDTH = 168
    LANE_HEIGHT = 48
    LANE_GAP = 8
    _LANE_HALF_HEIGHT = 0.36
    _LANE_STEP = 1.0

    def __init__(self, parent=None):
        super().__init__(parent=parent)
        self._result: MetricTimelineResult | None = None
        self._view_range = (0.0, 1.0)
        self._selection: tuple[int, int] | None = None
        self._fs = 1.0
        self._plot_x_bounds: tuple[int, int] | None = None
        self._synced_time_s: float | None = None
        self._status_text = self.DEFAULT_STATUS_TEXT
        self._label_background_track: str | None = None
        self._label_background_labels: np.ndarray | None = None
        self._label_background_confidence: np.ndarray | None = None
        self._track_centers: list[tuple[MetricTimelineTrack, float]] = []
        self._track_items: list[pg.GraphicsObject] = []
        self._label_background_items: list[pg.LinearRegionItem] = []
        self._selection_region: pg.LinearRegionItem | None = None
        self._synced_cursor_line: pg.InfiniteLine | None = None
        self._message_item: pg.TextItem | None = None
        self._right_axis_width = 0
        self._viewport_adjust_pending = False

        self.setBackground(PLOT_BACKGROUND_COLOR)
        self.setMinimumHeight(160)
        self.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.MinimumExpanding)
        self.setMouseTracking(True)
        self.viewport().setMouseTracking(True)
        self.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
        self.setMenuEnabled(False)
        self.plotItem.hideButtons()
        self.plotItem.vb.setMouseEnabled(x=False, y=False)
        self.showGrid(x=True, y=True, alpha=PLOT_GRID_ALPHA)

        left_axis = self.plotItem.getAxis("left")
        left_axis.setWidth(self.LANE_LABEL_WIDTH)
        left_axis.setStyle(tickLength=0)
        self.plotItem.showAxis("top", True)
        self.plotItem.showAxis("bottom", False)
        top_axis = self.plotItem.getAxis("top")
        top_axis.setLabel("time", units="s")

        self.plotItem.showAxis("right", True)
        right_axis = self.plotItem.getAxis("right")
        right_axis.setWidth(0)
        right_axis.setStyle(showValues=False, tickLength=0)
        right_axis.setPen(pg.mkPen(None))

        self._mouse_proxy = pg.SignalProxy(
            self.scene().sigMouseMoved,
            rateLimit=60,
            slot=self._on_mouse_moved,
        )
        self._rebuild_plot()

    def set_result(self, result: MetricTimelineResult | None) -> None:
        """Replace the displayed timeline result."""

        self._result = result
        self._set_status_text(self.DEFAULT_STATUS_TEXT)
        self._update_minimum_height()
        self._rebuild_plot()

    def set_document_context(self, *, duration_s: float, fs: float) -> None:
        """Set document timing used for selection and label-background rendering."""

        self._fs = float(fs or 1.0)
        self._view_range = (0.0, max(1e-9, float(duration_s or 0.0)))
        self.setXRange(self._view_range[0], self._view_range[1], padding=0.0)
        self._sync_selection_item()
        self._sync_label_background_items()

    def set_label_background(
        self,
        label_track: str | None,
        labels: np.ndarray | None = None,
        confidence: np.ndarray | None = None,
    ) -> None:
        """Set the optional label-color reference background for all metric lanes."""

        if label_track in (None, "", "none"):
            next_track = None
        else:
            next_track = normalize_label_track(label_track)
            if next_track == "legacy":
                next_track = None
        self._label_background_track = next_track
        self._label_background_labels = None if labels is None else np.asarray(labels, dtype=int)
        self._label_background_confidence = (
            None if confidence is None else np.asarray(confidence, dtype=float)
        )
        self._sync_label_background_items()

    def set_view_range(self, start_s: float, end_s: float) -> None:
        start = float(start_s)
        end = float(end_s)
        if not np.isfinite(start) or not np.isfinite(end):
            return
        if end <= start:
            end = start + 1e-9
        self._view_range = (start, end)
        self.setXRange(start, end, padding=0.0)
        self._sync_range_text_items()
        self._queue_viewport_axis_adjustment()

    def set_selection(self, selection: tuple[int, int] | None) -> None:
        self._selection = selection
        self._sync_selection_item()

    def set_plot_viewport_x_bounds(self, left: int, right: int) -> None:
        next_bounds = (int(left), int(right))
        if next_bounds != self._plot_x_bounds:
            self._plot_x_bounds = next_bounds
        self._queue_viewport_axis_adjustment()

    def set_synced_time_cursor(self, time_s: float) -> None:
        next_time = float(time_s)
        if self._synced_time_s == next_time:
            return
        self._synced_time_s = next_time
        self._sync_cursor_item()

    def clear_synced_time_cursor(self) -> None:
        if self._synced_time_s is None:
            return
        self._synced_time_s = None
        self._sync_cursor_item()

    def clear_hover_status(self) -> None:
        self._set_status_text(self.DEFAULT_STATUS_TEXT)

    def data_viewport_x_bounds(self) -> tuple[int, int] | None:
        return pyqtgraph_data_viewport_x_bounds(self)

    def data_x_to_viewport_x(self, time_s: float) -> int | None:
        return pyqtgraph_data_x_to_viewport_x(self, float(time_s))

    def leaveEvent(self, event) -> None:  # noqa: N802
        self._set_status_text(self.DEFAULT_STATUS_TEXT)
        self.cursorLeft.emit()
        super().leaveEvent(event)

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._queue_viewport_axis_adjustment()

    def _update_minimum_height(self) -> None:
        count = len(self._result.tracks) if self._result is not None else 1
        total = 36 + max(1, count) * (self.LANE_HEIGHT + self.LANE_GAP)
        self.setMinimumHeight(max(100, total))

    def _rebuild_plot(self) -> None:
        self.plotItem.clear()
        self._track_items = []
        self._track_centers = []
        self._label_background_items = []
        self._selection_region = None
        self._synced_cursor_line = None
        self._message_item = None

        tracks = list(self._result.tracks) if self._result is not None else []
        if not tracks:
            self._set_empty_plot_message(
                "No metric timeline has been computed yet."
                if self._result is None
                else "No metric tracks selected."
            )
            self.setXRange(self._view_range[0], self._view_range[1], padding=0.0)
            self.setYRange(-0.5, 0.5, padding=0.0)
            return

        ticks: list[tuple[float, str]] = []
        for index, track in enumerate(tracks):
            center_y = float(len(tracks) - 1 - index) * self._LANE_STEP
            self._track_centers.append((track, center_y))
            ticks.append((center_y, track.label))
        self._add_lane_guides(len(tracks))
        for track, center_y in self._track_centers:
            self._add_metric_trace(track, center_y)
            self._add_value_range_text(track, center_y)

        self.plotItem.getAxis("left").setTicks([ticks])
        y_min = -0.5 * self._LANE_STEP
        y_max = (len(tracks) - 0.5) * self._LANE_STEP
        self.setYRange(y_min, y_max, padding=0.0)
        self.setXRange(self._view_range[0], self._view_range[1], padding=0.0)
        self._sync_label_background_items()
        self._sync_selection_item()
        self._sync_cursor_item()
        self._queue_viewport_axis_adjustment()

    def _set_empty_plot_message(self, text: str) -> None:
        self.plotItem.getAxis("left").setTicks([[]])
        item = pg.TextItem(str(text), color="#555555", anchor=(0.0, 0.5))
        item.setZValue(100)
        item.setPos(self._view_range[0], 0.0)
        self.plotItem.addItem(item, ignoreBounds=True)
        self._message_item = item

    def _add_lane_guides(self, count: int) -> None:
        for lane_index in range(count):
            center_y = float(count - 1 - lane_index) * self._LANE_STEP
            self._add_lane_band(center_y, shaded=lane_index % 2 == 0)
            self._add_lane_center_line(center_y)
        for boundary_index in range(count + 1):
            y_value = float(boundary_index) * self._LANE_STEP - (0.5 * self._LANE_STEP)
            self._add_lane_boundary_line(y_value)

    def _add_lane_band(self, center_y: float, *, shaded: bool) -> None:
        if not shaded:
            return
        color = QtGui.QColor("#f3f3f3")
        color.setAlpha(65)
        region = pg.LinearRegionItem(
            values=(
                float(center_y) - (0.5 * self._LANE_STEP),
                float(center_y) + (0.5 * self._LANE_STEP),
            ),
            orientation="horizontal",
            brush=pg.mkBrush(color),
            pen=pg.mkPen(None),
            hoverPen=pg.mkPen(None),
            movable=False,
        )
        region.setZValue(-120)
        region.setAcceptedMouseButtons(QtCore.Qt.MouseButton.NoButton)
        self.plotItem.addItem(region, ignoreBounds=True)
        self._track_items.append(region)

    def _add_lane_center_line(self, center_y: float) -> None:
        line = pg.InfiniteLine(
            pos=float(center_y),
            angle=0,
            movable=False,
            pen=pg.mkPen(QtGui.QColor("#cfcfcf"), width=1.0, style=QtCore.Qt.PenStyle.DotLine),
        )
        line.setZValue(2)
        self.plotItem.addItem(line, ignoreBounds=True)
        self._track_items.append(line)

    def _add_lane_boundary_line(self, y_value: float) -> None:
        line = pg.InfiniteLine(
            pos=float(y_value),
            angle=0,
            movable=False,
            pen=pg.mkPen(QtGui.QColor("#b8b8b8"), width=1.2),
        )
        line.setZValue(4)
        self.plotItem.addItem(line, ignoreBounds=True)
        self._track_items.append(line)

    def _add_metric_trace(self, track: MetricTimelineTrack, center_y: float) -> None:
        times = np.asarray(track.times_s, dtype=float)
        values = np.asarray(track.values, dtype=float)
        n = min(times.size, values.size)
        if n <= 0:
            return
        times = times[:n]
        values = values[:n]
        finite = np.isfinite(times) & np.isfinite(values)
        if not np.any(finite):
            return
        y_values = np.full(n, np.nan, dtype=float)
        finite_values = values[finite]
        lo = float(track.robust_min)
        hi = float(track.robust_max)
        if not np.isfinite(lo) or not np.isfinite(hi) or abs(hi - lo) <= 1e-12:
            y_values[finite] = float(center_y)
        else:
            rel = np.clip((finite_values - lo) / (hi - lo), 0.0, 1.0)
            y_values[finite] = float(center_y) - self._LANE_HALF_HEIGHT + rel * (
                2.0 * self._LANE_HALF_HEIGHT
            )
        item = pg.PlotDataItem(
            times,
            y_values,
            pen=pg.mkPen(QtGui.QColor(_track_color(track.category)), width=2.3),
            connect="finite",
            antialias=True,
        )
        item.setZValue(20)
        self.plotItem.addItem(item)
        # Keep the complete trace for exact zooming and hover values, but only
        # send the visible pixel envelope to Qt's painter.  Large recordings
        # otherwise make every repaint process millions of off-screen points.
        # These options must be enabled after attaching the item to its
        # ViewBox; pyqtgraph needs that view to calculate pixel density.
        item.setClipToView(True)
        item.setDownsampling(auto=True, method="peak")
        self._track_items.append(item)

    def _add_value_range_text(self, track: MetricTimelineTrack, center_y: float) -> None:
        values = np.asarray(track.values, dtype=float)
        finite = values[np.isfinite(values)]
        if finite.size == 0:
            text = "No finite values"
        else:
            text = f"{float(np.nanmin(finite)):.4g} .. {float(np.nanmax(finite)):.4g}"
        item = pg.TextItem(text, color="#555555", anchor=(1.0, 0.0))
        item.setZValue(30)
        item._metric_lane_center = float(center_y)  # type: ignore[attr-defined]
        self.plotItem.addItem(item, ignoreBounds=True)
        self._track_items.append(item)
        self._sync_range_text_item(item)

    def _sync_range_text_items(self) -> None:
        for item in self._track_items:
            if isinstance(item, pg.TextItem) and hasattr(item, "_metric_lane_center"):
                self._sync_range_text_item(item)
        if self._message_item is not None:
            self._message_item.setPos(self._view_range[0], 0.0)

    def _sync_range_text_item(self, item: pg.TextItem) -> None:
        center_y = float(getattr(item, "_metric_lane_center", 0.0))
        item.setPos(float(self._view_range[1]), center_y + self._LANE_HALF_HEIGHT)

    def _sync_label_background_items(self) -> None:
        for item in list(self._label_background_items):
            self.plotItem.removeItem(item)
        self._label_background_items = []
        if (
            self._label_background_track is None
            or self._label_background_labels is None
            or self._label_background_confidence is None
            or self._fs <= 0
            or not self._track_centers
        ):
            return
        for start, end, label_id, _conf in build_label_segments(
            self._label_background_labels,
            self._label_background_confidence,
            include_confidence_boundaries=False,
        ):
            if is_empty_track_label(label_id, self._label_background_track):
                continue
            x0 = float(start) / self._fs
            x1 = float(end) / self._fs
            if x1 <= x0:
                continue
            color = QtGui.QColor(
                label_color(label_id, self._label_background_track, default="#d9d9d9")
            )
            color.setAlpha(LABEL_COLOR_ALPHA)
            region = pg.LinearRegionItem(
                values=(x0, x1),
                orientation="vertical",
                brush=pg.mkBrush(color),
                pen=pg.mkPen(None),
                hoverPen=pg.mkPen(None),
                movable=False,
            )
            region.setZValue(-100)
            self.plotItem.addItem(region)
            self._label_background_items.append(region)

    def _sync_selection_item(self) -> None:
        if self._selection_region is not None:
            self.plotItem.removeItem(self._selection_region)
            self._selection_region = None
        if self._selection is None or self._fs <= 0 or not self._track_centers:
            return
        start_idx, end_idx = self._selection
        x0 = float(start_idx) / self._fs
        x1 = float(end_idx) / self._fs
        if x1 < x0:
            x0, x1 = x1, x0
        brush = QtGui.QColor("#d64545")
        brush.setAlpha(22)
        region = pg.LinearRegionItem(
            values=(x0, x1),
            orientation="vertical",
            brush=pg.mkBrush(brush),
            pen=pg.mkPen(QtGui.QColor("#d64545"), width=2),
            hoverPen=pg.mkPen(QtGui.QColor("#d64545"), width=2),
            movable=False,
        )
        region.setZValue(50)
        self.plotItem.addItem(region)
        self._selection_region = region

    def _sync_cursor_item(self) -> None:
        if self._synced_cursor_line is None:
            pen = pg.mkPen(
                QtGui.QColor(SYNCED_TIME_CURSOR_COLOR),
                width=SYNCED_TIME_CURSOR_WIDTH,
                style=QtCore.Qt.PenStyle.DashLine,
            )
            self._synced_cursor_line = pg.InfiniteLine(
                angle=90,
                movable=False,
                pen=pen,
            )
            self._synced_cursor_line.setZValue(100)
            self.plotItem.addItem(self._synced_cursor_line, ignoreBounds=True)
        if self._synced_time_s is None:
            self._synced_cursor_line.hide()
            return
        self._synced_cursor_line.setPos(float(self._synced_time_s))
        self._synced_cursor_line.show()

    def _on_mouse_moved(self, event) -> None:
        if not event or self._result is None or not self._track_centers:
            self._set_status_text(self.DEFAULT_STATUS_TEXT)
            return
        pos = event[0]
        view_box = self.plotItem.vb
        if not view_box.sceneBoundingRect().contains(pos):
            self._set_status_text(self.DEFAULT_STATUS_TEXT)
            return
        mouse_point = view_box.mapSceneToView(pos)
        time_s = float(mouse_point.x())
        y_value = float(mouse_point.y())
        self.cursorMoved.emit(time_s, y_value)
        self.set_synced_time_cursor(time_s)
        for track, center_y in self._track_centers:
            if abs(y_value - center_y) <= self._LANE_HALF_HEIGHT + 0.12:
                self._set_status_text(self._format_nearest_value(track, time_s))
                return
        self._set_status_text(self.DEFAULT_STATUS_TEXT)

    def _format_nearest_value(self, track: MetricTimelineTrack, time_s: float) -> str:
        n = min(track.times_s.size, track.values.size)
        if n == 0:
            return f"{track.label}: no values"
        times = track.times_s[:n]
        insertion_idx = int(np.searchsorted(times, float(time_s), side="left"))
        if insertion_idx <= 0:
            idx = 0
        elif insertion_idx >= n:
            idx = n - 1
        else:
            left_idx = insertion_idx - 1
            left_distance = abs(float(time_s) - float(times[left_idx]))
            right_distance = abs(float(times[insertion_idx]) - float(time_s))
            idx = left_idx if left_distance <= right_distance else insertion_idx
        value = float(track.values[idx])
        return f"{track.label}: {value:.6g} at t={float(times[idx]):.4f}s"

    def _set_status_text(self, text: str) -> None:
        next_text = str(text or self.DEFAULT_STATUS_TEXT)
        if next_text == self._status_text:
            return
        self._status_text = next_text
        self.hoverStatusChanged.emit(next_text)

    def _queue_viewport_axis_adjustment(self) -> None:
        if (
            not hasattr(self, "_plot_x_bounds")
            or not hasattr(self, "_viewport_adjust_pending")
            or self._plot_x_bounds is None
            or self._viewport_adjust_pending
        ):
            return
        self._viewport_adjust_pending = True
        QtCore.QTimer.singleShot(0, self._adjust_plot_axes_to_requested_bounds)

    def _adjust_plot_axes_to_requested_bounds(self) -> None:
        self._viewport_adjust_pending = False
        if self._plot_x_bounds is None:
            return
        actual = self.data_viewport_x_bounds()
        if actual is None:
            return
        desired_left, desired_right = self._plot_x_bounds
        actual_left, actual_right = actual
        left_delta = int(desired_left) - int(actual_left)
        right_delta = int(actual_right) - int(desired_right)

        changed = False
        if abs(left_delta) >= 1:
            left_axis = self.plotItem.getAxis("left")
            current_width = int(round(left_axis.width()))
            next_width = max(24, current_width + left_delta)
            if next_width != current_width:
                left_axis.setWidth(next_width)
                changed = True
        if abs(right_delta) >= 1:
            right_axis = self.plotItem.getAxis("right")
            next_width = max(0, int(round(self._right_axis_width + right_delta)))
            if next_width != self._right_axis_width:
                self._right_axis_width = next_width
                right_axis.setWidth(self._right_axis_width)
                changed = True

        if changed:
            QtCore.QTimer.singleShot(0, self._verify_plot_axes_to_requested_bounds)

    def _verify_plot_axes_to_requested_bounds(self) -> None:
        if self._plot_x_bounds is None:
            return
        actual = self.data_viewport_x_bounds()
        if actual is None:
            return
        desired_left, desired_right = self._plot_x_bounds
        if abs(int(desired_left) - actual[0]) >= 1 or abs(int(desired_right) - actual[1]) >= 1:
            self._queue_viewport_axis_adjustment()


def _track_color(category: str) -> str:
    """Return a stable, subdued color for a metric category."""

    palette = {
        "base": "#333333",
        "research": "#1f77b4",
        "orbit": "#8a5fbf",
        "harmonic_distance": "#c27a00",
        "ics_encoder": "#2b8c8c",
        "ics_acceleration": "#6c6cbd",
        "process_state": "#2f6f73",
    }
    return palette.get(str(category or ""), "#555555")
