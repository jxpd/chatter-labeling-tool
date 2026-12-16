# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Compact timeline for RPM, engagement, and stability labels."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets
from pyqtgraph.functions import arrayToQPath

from labeling_tool.core.data_utils import (
    interpolate_tooth_frequency_profile,
    smooth_tooth_frequency_profile,
)
from labeling_tool.label_schema import (
    DEFAULT_HUMAN_CONFIDENCE_WEIGHTS,
    ENGAGEMENT_LABELS,
    ENGAGEMENT_MATERIAL_ENTRY,
    ENGAGEMENT_MATERIAL_ENTRY_EXIT,
    ENGAGEMENT_MATERIAL_EXIT,
    ENGAGEMENT_OUTSIDE_MATERIAL,
    ENGAGEMENT_SPINDLE_OFF,
    ENGAGEMENT_SPINDLE_STARTUP_POST,
    ENGAGEMENT_STEADY,
    ENGAGEMENT_TURNS,
    ENGAGEMENT_UNKNOWN,
    ENGAGEMENT_UNKNOWN_CUTTING,
    ENGAGEMENT_VARYING,
    STABILITY_CHATTER,
    STABILITY_LABELS,
    STABILITY_NA,
    STABILITY_STABLE,
    STABILITY_TRANSITION,
    is_stability_labelable_engagement,
    normalize_human_confidence_level,
    unreviewed_auto_label_mask,
)
from labeling_tool.ui.label_display import (
    label_boundary_confidence_kind,
    normalize_label_boundary_mode,
)
from labeling_tool.ui.constants import (
    LABEL_HATCH_SPACING_PX,
    STABILITY_NA_HATCH_BOUNDARY_COLOR,
    STABILITY_NA_HATCH_BOUNDARY_WIDTH_PX,
    STABILITY_NA_HATCH_COLOR,
    STABILITY_NA_HATCH_RISING,
    SYNCED_TIME_CURSOR_COLOR,
    SYNCED_TIME_CURSOR_WIDTH,
    TIMELINE_VIEWPORT_RIGHT_PAD,
    UNREVIEWED_AUTO_HATCH_BOUNDARY_COLOR,
    UNREVIEWED_AUTO_HATCH_BOUNDARY_WIDTH_PX,
    UNREVIEWED_AUTO_HATCH_COLOR,
    UNREVIEWED_AUTO_HATCH_RISING,
)
from labeling_tool.ui.widgets.plot_utils import (
    build_label_segments,
    diagonal_hatch_brush,
)


ENGAGEMENT_COLORS = {
    ENGAGEMENT_UNKNOWN: "#b8b8b8",
    ENGAGEMENT_OUTSIDE_MATERIAL: "#5aa9e6",
    ENGAGEMENT_SPINDLE_OFF: "#777777",
    ENGAGEMENT_SPINDLE_STARTUP_POST: "#9a8f7a",
    ENGAGEMENT_MATERIAL_ENTRY_EXIT: "#355cde",
    ENGAGEMENT_MATERIAL_ENTRY: "#466bd8",
    ENGAGEMENT_MATERIAL_EXIT: "#25459f",
    ENGAGEMENT_UNKNOWN_CUTTING: "#7a5fc7",
    ENGAGEMENT_STEADY: "#2f8f46",
    ENGAGEMENT_VARYING: "#d1a000",
    ENGAGEMENT_TURNS: "#c05a2b",
}

STABILITY_COLORS = {
    STABILITY_NA: "#e6e6e6",
    STABILITY_STABLE: "#2f8f46",
    STABILITY_TRANSITION: "#d1a000",
    STABILITY_CHATTER: "#d64545",
}
LABEL_TRACK_HATCH_LINE_WIDTH_PX = 1.0
RPM_OFF_THRESHOLD = 1.0
RPM_LINE_COLOR = "#246494"
RPM_ZERO_LINE_COLOR = "#b7b7b7"
RPM_ACTIVE_BAND_BOTTOM_FRACTION = 0.78
RPM_MIN_VISIBLE_SPAN = 5.0


@dataclass(frozen=True)
class _TrackSegmentCache:
    segments: tuple[tuple[int, int, int, float], ...]
    starts: np.ndarray
    ends: np.ndarray


class LabelTracksWidget(QtWidgets.QWidget):
    segmentInfoSelected = QtCore.Signal(str)
    segmentSelectionRequested = QtCore.Signal(str, int, int)
    segmentContextRequested = QtCore.Signal(str, int, QtCore.QPoint)
    DEFAULT_STATUS_TEXT = "Hover a track segment for details."

    def __init__(self, parent=None):
        super().__init__(parent)
        self.document = None
        self._view_range = (0.0, 1.0)
        self._selection = None
        self._pending_anchor_idx: int | None = None
        self._plot_x_bounds: tuple[int, int] | None = None
        self._synced_time_s: float | None = None
        self._synced_time_x_px: int | None = None
        self._rpm_rect: QtCore.QRect | None = None
        self._track_rects: dict[str, QtCore.QRect] = {}
        self._boundary_mode = "labels"
        self._unreviewed_auto_highlight_visible = True
        self._status_text = self.DEFAULT_STATUS_TEXT
        self._track_segment_cache: dict[tuple[str, str], _TrackSegmentCache] = {}
        self._unreviewed_auto_range_cache: dict[str, tuple[tuple[int, int], ...]] = {}
        self._stability_non_labelable_range_cache: tuple[tuple[int, int], ...] | None = None
        self._smoothed_rpm_profile_cache: tuple[int, dict | None] | None = None
        self._rpm_render_cache: tuple[tuple, np.ndarray, np.ndarray] | None = None
        self._hover_status_key: tuple | None = None
        self.setMinimumHeight(98)
        self.setMaximumHeight(116)
        self.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
        self.setMouseTracking(True)

    def invalidate_label_cache(self) -> None:
        self._track_segment_cache.clear()
        self._unreviewed_auto_range_cache.clear()
        self._stability_non_labelable_range_cache = None
        self._smoothed_rpm_profile_cache = None
        self._rpm_render_cache = None
        self._hover_status_key = None

    def set_document(self, document) -> None:
        self.document = document
        self.invalidate_label_cache()
        if document is None:
            self._view_range = (0.0, 1.0)
            self._selection = None
            self._pending_anchor_idx = None
            self._plot_x_bounds = None
            self._synced_time_s = None
            self._synced_time_x_px = None
            self._rpm_rect = None
            self._status_text = self.DEFAULT_STATUS_TEXT
        else:
            self._view_range = (0.0, max(1e-9, float(document.total_duration_s)))
            self._status_text = self.DEFAULT_STATUS_TEXT
        self.update()

    def set_view_range(self, start_s: float, end_s: float) -> None:
        start = float(start_s)
        end = float(end_s)
        if not np.isfinite(start) or not np.isfinite(end):
            return
        if end <= start:
            end = start + 1e-9
        if (start, end) == self._view_range:
            return
        self._view_range = (start, end)
        self._synced_time_x_px = None
        self._rpm_render_cache = None
        self.update()

    def set_selection(self, selection: tuple[int, int] | None) -> None:
        next_selection = None if selection is None else (int(selection[0]), int(selection[1]))
        if next_selection == self._selection:
            return
        self._selection = next_selection
        self.update()

    def set_pending_anchor(self, sample_idx: int | None) -> None:
        next_anchor = None if sample_idx is None else int(sample_idx)
        if next_anchor == self._pending_anchor_idx:
            return
        self._pending_anchor_idx = next_anchor
        self.update()

    def set_boundary_mode(self, mode: str) -> None:
        normalized = normalize_label_boundary_mode(mode)
        if normalized == self._boundary_mode:
            return
        self._boundary_mode = normalized
        self._track_segment_cache.clear()
        self.update()

    def set_unreviewed_auto_highlight_visible(self, visible: bool) -> None:
        next_visible = bool(visible)
        if next_visible == self._unreviewed_auto_highlight_visible:
            return
        self._unreviewed_auto_highlight_visible = next_visible
        self._unreviewed_auto_range_cache.clear()
        self.update()

    def unreviewed_auto_highlight_visible(self) -> bool:
        return bool(self._unreviewed_auto_highlight_visible)

    def set_plot_viewport_x_bounds(self, left: int, right: int) -> None:
        next_bounds = (int(left), int(right))
        if next_bounds == self._plot_x_bounds:
            return
        self._plot_x_bounds = next_bounds
        self._synced_time_x_px = None
        self._rpm_render_cache = None
        self.update()

    def data_viewport_x_bounds(self) -> tuple[int, int] | None:
        rpm_rect, _engagement_rect, _stability_rect, _status_rect = self._layout_rects()
        left = int(rpm_rect.left())
        right = int(rpm_rect.left() + rpm_rect.width())
        if right <= left:
            return None
        return left, right

    def data_x_to_viewport_x(self, time_s: float) -> int | None:
        rpm_rect, _engagement_rect, _stability_rect, _status_rect = self._layout_rects()
        return int(self._time_to_x(float(time_s), rpm_rect))

    def set_synced_time_cursor(self, time_s: float) -> None:
        next_time = float(time_s)
        rpm_rect, _engagement_rect, _stability_rect, _status_rect = self._layout_rects()
        next_x_px = self._time_to_x(next_time, rpm_rect)
        if self._synced_time_s is not None and self._synced_time_x_px == next_x_px:
            self._synced_time_s = next_time
            return
        self._synced_time_s = next_time
        self._synced_time_x_px = next_x_px
        self.update()

    def clear_synced_time_cursor(self) -> None:
        if self._synced_time_s is None:
            return
        self._synced_time_s = None
        self._synced_time_x_px = None
        self.update()

    def set_hover_sample(self, track_key: str, sample_idx: int) -> None:
        track = str(track_key or "stability").strip().lower()
        if track not in self._track_rects and track not in {"engagement", "stability"}:
            track = "stability"
        if self.document is None:
            self._set_status_text(self.DEFAULT_STATUS_TEXT)
            return
        message, status_key = self._format_segment_status_and_key(track, int(sample_idx))
        if status_key == self._hover_status_key:
            return
        self._hover_status_key = status_key
        self._set_status_text(message or self.DEFAULT_STATUS_TEXT)

    def clear_hover_status(self) -> None:
        self._hover_status_key = None
        self._set_status_text(self.DEFAULT_STATUS_TEXT)

    def paintEvent(self, event) -> None:  # noqa: N802
        _ = event
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, False)
        painter.fillRect(self.rect(), QtGui.QColor("#ffffff"))

        rpm_rect, engagement_rect, stability_rect, status_rect = self._layout_rects()
        self._rpm_rect = rpm_rect
        self._track_rects = {"engagement": engagement_rect, "stability": stability_rect}

        self._draw_track_label(painter, "RPM", rpm_rect)
        self._draw_track_label(painter, "Proc.", engagement_rect)
        self._draw_track_label(painter, "Stab.", stability_rect)
        self._draw_track_frame(painter, rpm_rect)
        self._draw_track_frame(painter, engagement_rect)
        self._draw_track_frame(painter, stability_rect)

        if self.document is not None:
            self._draw_rpm_track(painter, rpm_rect)
            self._draw_segments(
                painter,
                engagement_rect,
                "engagement",
                ENGAGEMENT_COLORS,
                ENGAGEMENT_LABELS,
            )
            self._draw_segments(
                painter,
                stability_rect,
                "stability",
                STABILITY_COLORS,
                STABILITY_LABELS,
            )
            self._draw_stability_non_labelable_hatch(painter, stability_rect)
            self._draw_unreviewed_auto_hatch(painter, "engagement", engagement_rect)
            self._draw_unreviewed_auto_hatch(painter, "stability", stability_rect)
            self._draw_selection(painter, rpm_rect, stability_rect)
            self._draw_pending_anchor(painter, rpm_rect, stability_rect)
            self._draw_synced_time_cursor(painter, rpm_rect, stability_rect)

        self._draw_status_text(painter, status_rect)
        painter.end()

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if self.document is None or event.button() not in (
            QtCore.Qt.MouseButton.LeftButton,
            QtCore.Qt.MouseButton.RightButton,
        ):
            super().mousePressEvent(event)
            return
        pos = event.position().toPoint() if hasattr(event, "position") else event.pos()
        track_key = None
        for key, rect in self._track_rects.items():
            if rect.contains(pos):
                track_key = key
                break
        if track_key is None:
            super().mousePressEvent(event)
            return
        sample_idx = self._sample_index_for_x(pos.x(), self._track_rects[track_key])
        if event.button() == QtCore.Qt.MouseButton.RightButton:
            global_pos = (
                event.globalPosition().toPoint()
                if hasattr(event, "globalPosition")
                else event.globalPos()
            )
            self.segmentContextRequested.emit(track_key, sample_idx, global_pos)
            event.accept()
            return
        message, status_key = self._format_segment_status_and_key(track_key, sample_idx)
        self._hover_status_key = status_key
        self._set_status_text(message or self.DEFAULT_STATUS_TEXT)
        segment = self._segment_at_sample(
            track_key,
            sample_idx,
            include_confidence_boundaries=label_boundary_confidence_kind(self._boundary_mode) is not None,
        )
        if segment is not None:
            start, end, _label_id, _conf = segment
            self.segmentSelectionRequested.emit(track_key, int(start), int(end))
        event.accept()

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if self.document is None:
            self._set_status_text(self.DEFAULT_STATUS_TEXT)
            super().mouseMoveEvent(event)
            return
        pos = event.position().toPoint() if hasattr(event, "position") else event.pos()
        if self._rpm_rect is not None and self._rpm_rect.contains(pos):
            sample_idx = self._sample_index_for_x(pos.x(), self._rpm_rect)
            message, status_key = self._format_rpm_status_and_key(sample_idx)
            if status_key == self._hover_status_key:
                event.accept()
                return
            self._hover_status_key = status_key
            self._set_status_text(message or self.DEFAULT_STATUS_TEXT)
            event.accept()
            return
        track_key = self._track_key_at(pos)
        if track_key is None:
            self._set_status_text(self.DEFAULT_STATUS_TEXT)
            super().mouseMoveEvent(event)
            return
        sample_idx = self._sample_index_for_x(pos.x(), self._track_rects[track_key])
        message, status_key = self._format_segment_status_and_key(track_key, sample_idx)
        if status_key == self._hover_status_key:
            event.accept()
            return
        self._hover_status_key = status_key
        self._set_status_text(message or self.DEFAULT_STATUS_TEXT)
        event.accept()

    def leaveEvent(self, event) -> None:  # noqa: N802
        self._set_status_text(self.DEFAULT_STATUS_TEXT)
        super().leaveEvent(event)

    def _track_key_at(self, pos: QtCore.QPoint) -> str | None:
        for key, rect in self._track_rects.items():
            if rect.contains(pos):
                return key
        return None

    def _set_status_text(self, text: str) -> None:
        next_text = str(text or self.DEFAULT_STATUS_TEXT)
        if next_text == self.DEFAULT_STATUS_TEXT:
            self._hover_status_key = None
        if next_text == self._status_text:
            return
        self._status_text = next_text
        self.update()

    def _layout_rects(self) -> tuple[QtCore.QRect, QtCore.QRect, QtCore.QRect, QtCore.QRect]:
        right_pad = TIMELINE_VIEWPORT_RIGHT_PAD
        track_gap = 6
        track_height = 18
        top = 6
        if self._plot_x_bounds is not None:
            left, right = self._plot_x_bounds
            left = max(0, min(int(left), self.width() - 1))
            right = max(left + 1, min(int(right), self.width()))
        else:
            left = 92
            right = self.width() - right_pad
        track_width = max(1, right - left)
        rpm_rect = QtCore.QRect(left, top, track_width, track_height)
        engagement_rect = QtCore.QRect(left, top + track_height + track_gap, track_width, track_height)
        stability_rect = QtCore.QRect(left, top + (track_height + track_gap) * 2, track_width, track_height)
        status_top = stability_rect.bottom() + 4
        status_rect = QtCore.QRect(4, status_top, max(1, self.width() - 8), max(14, self.height() - status_top - 2))
        return rpm_rect, engagement_rect, stability_rect, status_rect

    def _draw_track_label(self, painter: QtGui.QPainter, text: str, track_rect: QtCore.QRect) -> None:
        label_rect = QtCore.QRect(0, track_rect.top(), track_rect.left() - 8, track_rect.height())
        painter.setPen(QtGui.QColor("#333333"))
        painter.drawText(label_rect, QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignVCenter, text)

    def _draw_track_frame(self, painter: QtGui.QPainter, rect: QtCore.QRect) -> None:
        painter.fillRect(rect, QtGui.QColor("#f4f4f4"))
        painter.setPen(QtGui.QPen(QtGui.QColor("#c9c9c9"), 1))
        painter.drawRect(rect.adjusted(0, 0, -1, -1))

    def _draw_status_text(self, painter: QtGui.QPainter, rect: QtCore.QRect) -> None:
        painter.setPen(QtGui.QColor("#444444"))
        font = painter.font()
        font.setPointSize(max(8, font.pointSize() - 1))
        painter.setFont(font)
        painter.drawText(rect, QtCore.Qt.AlignmentFlag.AlignLeft | QtCore.Qt.AlignmentFlag.AlignVCenter, self._status_text)

    def _time_to_x(self, time_s: float, rect: QtCore.QRect) -> int:
        start_s, end_s = self._view_range
        span = max(1e-9, float(end_s) - float(start_s))
        rel = (float(time_s) - float(start_s)) / span
        return int(round(rect.left() + rel * rect.width()))

    def _smoothed_rpm_profile(self) -> dict | None:
        if self.document is None:
            return None
        prepared = getattr(self.document, "smoothed_tooth_frequency_profile", None)
        if prepared:
            return prepared
        profile = getattr(self.document, "tooth_frequency_profile", None)
        if not profile:
            return None
        cache_key = id(profile)
        cached = self._smoothed_rpm_profile_cache
        if cached is not None and cached[0] == cache_key:
            return cached[1]
        smoothed = smooth_tooth_frequency_profile(profile, smooth_revolutions=4)
        self._smoothed_rpm_profile_cache = (cache_key, smoothed)
        return smoothed

    def _rpm_values_for_samples(self, sample_positions: np.ndarray) -> np.ndarray | None:
        if self.document is None:
            return None
        profile = self._smoothed_rpm_profile()
        if not profile:
            return None
        fs = float(getattr(self.document, "fs", 0.0) or 0.0)
        nominal_rpm = float(getattr(self.document, "rpm", 0.0) or 0.0)
        values_hz = interpolate_tooth_frequency_profile(
            profile,
            "rotation_hz",
            np.asarray(sample_positions, dtype=float),
            fs=fs,
            fallback_hz=nominal_rpm / 60.0 if nominal_rpm > 0 else 0.0,
            out_of_profile_hz=0.0,
        )
        return np.asarray(values_hz, dtype=float) * 60.0

    def _visible_rpm_samples_and_values(
        self,
        rect: QtCore.QRect,
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """Return cached RPM data at visible, valid measurement positions."""
        if self.document is None:
            return None
        profile = self._smoothed_rpm_profile()
        if not profile:
            return None
        fs = float(getattr(self.document, "fs", 0.0) or 0.0)
        signal_x = getattr(self.document, "signal_x", None)
        if fs <= 0 or signal_x is None or rect.width() <= 0:
            return None
        n_samples = int(len(signal_x))
        if n_samples <= 0:
            return None

        start_s, end_s = self._view_range
        pixel_count = max(1, min(int(rect.width()), 1800))
        cache_key = (
            id(self.document),
            id(profile),
            float(start_s),
            float(end_s),
            pixel_count,
            fs,
            n_samples,
        )
        cached = self._rpm_render_cache
        if cached is not None and cached[0] == cache_key:
            return cached[1], cached[2]

        rel = (np.arange(pixel_count, dtype=float) + 0.5) / float(pixel_count)
        samples = (float(start_s) + rel * (float(end_s) - float(start_s))) * fs
        samples = samples[(samples >= 0.0) & (samples < float(n_samples))]
        if samples.size == 0:
            rpm_values = np.zeros(0, dtype=float)
        else:
            rpm_values = self._rpm_values_for_samples(samples)
            if rpm_values is None:
                return None
            rpm_values = np.asarray(rpm_values, dtype=float)
        self._rpm_render_cache = (cache_key, samples, rpm_values)
        return samples, rpm_values

    @staticmethod
    def _rpm_active_display_bounds(rpm_values: np.ndarray) -> tuple[float, float] | None:
        values = np.asarray(rpm_values, dtype=float).ravel()
        active = values[np.isfinite(values) & (values > RPM_OFF_THRESHOLD)]
        if active.size == 0:
            return None

        low = float(np.nanpercentile(active, 5.0))
        high = float(np.nanpercentile(active, 95.0))
        if not np.isfinite(low) or not np.isfinite(high):
            return None
        center = 0.5 * (low + high)
        min_span = max(RPM_MIN_VISIBLE_SPAN, abs(center) * 0.002)
        if high - low < min_span:
            low = center - 0.5 * min_span
            high = center + 0.5 * min_span
        low = max(0.0, low)
        if high <= low:
            high = low + min_span
        return float(low), float(high)

    def _rpm_line_coordinates(
        self,
        rect: QtCore.QRect,
        sample_positions: np.ndarray,
        rpm_values: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        samples = np.asarray(sample_positions, dtype=float).ravel()
        values = np.asarray(rpm_values, dtype=float).ravel()
        if samples.size == 0 or samples.size != values.size or rect.width() <= 0:
            return np.zeros(0, dtype=float), np.zeros(0, dtype=float)
        if self.document is None:
            return np.zeros(0, dtype=float), np.zeros(0, dtype=float)
        fs = float(getattr(self.document, "fs", 0.0) or 0.0)
        if fs <= 0:
            return np.zeros(0, dtype=float), np.zeros(0, dtype=float)

        finite = np.isfinite(samples) & np.isfinite(values)
        if not np.any(finite):
            return np.zeros(0, dtype=float), np.zeros(0, dtype=float)
        samples = samples[finite]
        values = values[finite]

        start_s, end_s = self._view_range
        span_s = max(1e-9, float(end_s) - float(start_s))
        x_values = np.rint(
            float(rect.left())
            + (((samples / fs) - float(start_s)) / span_s) * float(rect.width())
        )
        line_top = float(rect.top() + 2)
        line_bottom = float(rect.bottom() - 2)
        line_height = max(1.0, line_bottom - line_top)
        active_bottom = line_top + line_height * RPM_ACTIVE_BAND_BOTTOM_FRACTION
        active_height = max(1.0, active_bottom - line_top)
        active_bounds = self._rpm_active_display_bounds(values)
        y_values = np.full(values.shape, line_bottom, dtype=float)
        if active_bounds is not None:
            low, high = active_bounds
            active = values > RPM_OFF_THRESHOLD
            normalized = np.clip(
                (values[active] - low) / max(1e-9, high - low),
                0.0,
                1.0,
            )
            y_values[active] = active_bottom - normalized * active_height
        return (
            np.ascontiguousarray(x_values, dtype=float),
            np.ascontiguousarray(y_values, dtype=float),
        )

    def _rpm_line_points(
        self,
        rect: QtCore.QRect,
        sample_positions: np.ndarray,
        rpm_values: np.ndarray,
    ) -> list[QtCore.QPointF]:
        """Return materialized points for tests and non-rendering callers."""
        x_values, y_values = self._rpm_line_coordinates(rect, sample_positions, rpm_values)
        return [
            QtCore.QPointF(float(x_pos), float(y_pos))
            for x_pos, y_pos in zip(x_values, y_values)
        ]

    def _rpm_line_path(
        self,
        rect: QtCore.QRect,
        sample_positions: np.ndarray,
        rpm_values: np.ndarray,
    ) -> QtGui.QPainterPath:
        x_values, y_values = self._rpm_line_coordinates(rect, sample_positions, rpm_values)
        if x_values.size == 0:
            return QtGui.QPainterPath()
        return arrayToQPath(x_values, y_values, connect="all")

    def _draw_rpm_track(self, painter: QtGui.QPainter, rect: QtCore.QRect) -> None:
        if self.document is None:
            return
        profile = self._smoothed_rpm_profile()
        if not profile:
            self._draw_track_placeholder(painter, rect, "RPM profile unavailable")
            return
        fs = float(getattr(self.document, "fs", 0.0) or 0.0)
        signal_x = getattr(self.document, "signal_x", None)
        if fs <= 0 or signal_x is None or rect.width() <= 0:
            return
        n_samples = int(len(signal_x))
        if n_samples <= 0:
            return

        visible_rpm = self._visible_rpm_samples_and_values(rect)
        if visible_rpm is None:
            self._draw_track_placeholder(painter, rect, "RPM profile unavailable")
            return
        samples, rpm_values = visible_rpm
        if samples.size == 0 or rpm_values.size == 0:
            return
        path = self._rpm_line_path(rect, samples, rpm_values)

        painter.save()
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
        zero_y = rect.bottom() - 2
        painter.setPen(QtGui.QPen(QtGui.QColor(RPM_ZERO_LINE_COLOR), 1, QtCore.Qt.PenStyle.DotLine))
        painter.drawLine(rect.left() + 1, zero_y, rect.right() - 1, zero_y)

        if not path.isEmpty():
            painter.setPen(QtGui.QPen(QtGui.QColor(RPM_LINE_COLOR), 2.0))
            painter.drawPath(path)
        painter.restore()

        active = np.isfinite(rpm_values) & (rpm_values > RPM_OFF_THRESHOLD)
        if rect.width() >= 140 and np.any(active):
            painter.setPen(QtGui.QColor("#202020"))
            painter.drawText(
                rect.adjusted(4, 0, -4, 0),
                QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignVCenter,
                f"{float(np.nanmax(rpm_values[active])):.0f} rpm",
            )

    def _draw_track_placeholder(self, painter: QtGui.QPainter, rect: QtCore.QRect, text: str) -> None:
        painter.setPen(QtGui.QColor("#777777"))
        painter.drawText(
            rect.adjusted(4, 0, -4, 0),
            QtCore.Qt.AlignmentFlag.AlignLeft | QtCore.Qt.AlignmentFlag.AlignVCenter,
            str(text),
        )

    def _draw_segments(
        self,
        painter: QtGui.QPainter,
        rect: QtCore.QRect,
        track_key: str,
        colors: dict[int, str],
        names: dict[int, str],
    ) -> None:
        if self.document is None:
            return
        fs = float(self.document.fs)
        if fs <= 0:
            return
        start_s, end_s = self._view_range
        include_confidence_boundaries = label_boundary_confidence_kind(self._boundary_mode) is not None
        human_confidence_for_display = self._human_confidence_array_for_track(track_key)
        for start, end, label_id, conf in self._segments_for_track(
            track_key,
            include_confidence_boundaries=include_confidence_boundaries,
        ).segments:
            seg_start_s = float(start / fs)
            seg_end_s = float(end / fs)
            if seg_end_s < start_s or seg_start_s > end_s:
                continue
            x0 = self._time_to_x(max(seg_start_s, start_s), rect)
            x1 = self._time_to_x(min(seg_end_s, end_s), rect)
            if x1 <= x0:
                x1 = x0 + 1
            color = QtGui.QColor(colors.get(int(label_id), "#bbbbbb"))
            display_conf = float(conf)
            if human_confidence_for_display is not None and int(start) < len(human_confidence_for_display):
                display_conf = self._manual_confidence_weight(str(human_confidence_for_display[int(start)]))
            alpha = max(55, min(230, int(70 + 160 * max(0.0, min(1.0, display_conf)))))
            color.setAlpha(alpha)
            painter.fillRect(QtCore.QRect(x0, rect.top() + 1, x1 - x0, rect.height() - 2), color)
            if x1 - x0 > 64:
                painter.setPen(QtGui.QColor("#202020"))
                painter.drawText(
                    QtCore.QRect(x0 + 4, rect.top(), x1 - x0 - 8, rect.height()),
                    QtCore.Qt.AlignmentFlag.AlignLeft | QtCore.Qt.AlignmentFlag.AlignVCenter,
                    names.get(int(label_id), str(label_id)),
                )

    def _unreviewed_auto_ranges_for_track(self, track: str) -> list[tuple[int, int]]:
        if self.document is None or not self._unreviewed_auto_highlight_visible:
            return []
        normalized = str(track or "").strip().lower()
        if normalized == "process":
            normalized = "engagement"
        if normalized == "engagement":
            labels = getattr(self.document, "engagement_labels", None)
            source = getattr(self.document, "engagement_source", None)
            review_status = getattr(self.document, "engagement_review_status", None)
            invalid_label_ids = {ENGAGEMENT_UNKNOWN}
        elif normalized == "stability":
            labels = getattr(self.document, "stability_labels", None)
            source = getattr(self.document, "stability_source", None)
            review_status = getattr(self.document, "stability_review_status", None)
            invalid_label_ids = {STABILITY_NA}
        else:
            return []
        if labels is None or source is None or review_status is None:
            return []

        cache_key = normalized
        cached = self._unreviewed_auto_range_cache.get(cache_key)
        if cached is not None:
            return list(cached)

        mask = unreviewed_auto_label_mask(
            labels,
            source,
            review_status,
            invalid_label_ids=invalid_label_ids,
        )
        ranges = self._ranges_from_mask(mask)
        self._unreviewed_auto_range_cache[cache_key] = tuple(ranges)
        return list(ranges)

    def _draw_unreviewed_auto_hatch(
        self,
        painter: QtGui.QPainter,
        track: str,
        rect: QtCore.QRect,
    ) -> None:
        if self.document is None:
            return
        fs = float(self.document.fs)
        if fs <= 0:
            return
        ranges = self._unreviewed_auto_ranges_for_track(track)
        if not ranges:
            return

        start_s, end_s = self._view_range
        hatch_brush = diagonal_hatch_brush(
            QtGui.QColor(UNREVIEWED_AUTO_HATCH_COLOR),
            spacing_px=LABEL_HATCH_SPACING_PX,
            line_width_px=LABEL_TRACK_HATCH_LINE_WIDTH_PX,
            rising=UNREVIEWED_AUTO_HATCH_RISING,
        )
        boundary_pen = QtGui.QPen(
            QtGui.QColor(UNREVIEWED_AUTO_HATCH_BOUNDARY_COLOR),
            UNREVIEWED_AUTO_HATCH_BOUNDARY_WIDTH_PX,
            QtCore.Qt.PenStyle.DashLine,
        )
        for start, end in ranges:
            seg_start_s = float(start / fs)
            seg_end_s = float(end / fs)
            if seg_end_s < start_s or seg_start_s > end_s:
                continue
            x0 = self._time_to_x(max(seg_start_s, start_s), rect)
            x1 = self._time_to_x(min(seg_end_s, end_s), rect)
            if x1 <= x0:
                x1 = x0 + 1
            hatch_rect = QtCore.QRect(x0, rect.top() + 1, x1 - x0, rect.height() - 2)
            painter.fillRect(hatch_rect, hatch_brush)
            painter.setPen(boundary_pen)
            painter.drawLine(x0, rect.top(), x0, rect.bottom())
            painter.drawLine(x1, rect.top(), x1, rect.bottom())

    def _draw_stability_non_labelable_hatch(self, painter: QtGui.QPainter, rect: QtCore.QRect) -> None:
        if self.document is None or self.document.engagement_labels is None:
            return
        fs = float(self.document.fs)
        if fs <= 0:
            return
        start_s, end_s = self._view_range
        ranges = self._stability_non_labelable_ranges()
        if not ranges:
            return
        brush_color = QtGui.QColor(STABILITY_NA_HATCH_COLOR)
        hatch_brush = diagonal_hatch_brush(
            brush_color,
            spacing_px=LABEL_HATCH_SPACING_PX,
            line_width_px=LABEL_TRACK_HATCH_LINE_WIDTH_PX,
            rising=STABILITY_NA_HATCH_RISING,
        )
        boundary_pen = QtGui.QPen(
            QtGui.QColor(STABILITY_NA_HATCH_BOUNDARY_COLOR),
            STABILITY_NA_HATCH_BOUNDARY_WIDTH_PX,
        )
        for start, end in ranges:
            seg_start_s = float(start / fs)
            seg_end_s = float(end / fs)
            if seg_end_s < start_s or seg_start_s > end_s:
                continue
            x0 = self._time_to_x(max(seg_start_s, start_s), rect)
            x1 = self._time_to_x(min(seg_end_s, end_s), rect)
            if x1 <= x0:
                x1 = x0 + 1
            hatch_rect = QtCore.QRect(x0, rect.top() + 1, x1 - x0, rect.height() - 2)
            painter.fillRect(hatch_rect, hatch_brush)
            painter.setPen(boundary_pen)
            painter.drawLine(x0, rect.top(), x0, rect.bottom())
            painter.drawLine(x1, rect.top(), x1, rect.bottom())

    def _draw_selection(
        self,
        painter: QtGui.QPainter,
        engagement_rect: QtCore.QRect,
        stability_rect: QtCore.QRect,
    ) -> None:
        if self.document is None or self._selection is None:
            return
        start_idx, end_idx = self._selection
        fs = float(self.document.fs)
        if fs <= 0:
            return
        x0 = self._time_to_x(float(start_idx / fs), engagement_rect)
        x1 = self._time_to_x(float(end_idx / fs), engagement_rect)
        y0 = engagement_rect.top()
        y1 = stability_rect.bottom()
        selection_rect = QtCore.QRect(min(x0, x1), y0, max(1, abs(x1 - x0)), y1 - y0)
        painter.setPen(QtGui.QPen(QtGui.QColor("#d64545"), 2))
        painter.drawRect(selection_rect.adjusted(0, 0, -1, -1))

    def _draw_pending_anchor(
        self,
        painter: QtGui.QPainter,
        engagement_rect: QtCore.QRect,
        stability_rect: QtCore.QRect,
    ) -> None:
        if self.document is None or self._pending_anchor_idx is None:
            return
        fs = float(self.document.fs)
        if fs <= 0:
            return
        time_s = float(int(self._pending_anchor_idx) / fs)
        start_s, end_s = self._view_range
        if time_s < start_s or time_s > end_s:
            return
        x_pos = self._time_to_x(time_s, engagement_rect)
        if x_pos < engagement_rect.left() or x_pos > engagement_rect.left() + engagement_rect.width():
            return
        pen = QtGui.QPen(QtGui.QColor("#d64545"), 2, QtCore.Qt.PenStyle.DashLine)
        painter.setPen(pen)
        painter.drawLine(x_pos, engagement_rect.top(), x_pos, stability_rect.bottom())

    def _draw_synced_time_cursor(
        self,
        painter: QtGui.QPainter,
        engagement_rect: QtCore.QRect,
        stability_rect: QtCore.QRect,
    ) -> None:
        if self._synced_time_s is None:
            return
        start_s, end_s = self._view_range
        time_s = float(self._synced_time_s)
        if time_s < start_s or time_s > end_s:
            return
        x_pos = self._time_to_x(time_s, engagement_rect)
        if x_pos < engagement_rect.left() or x_pos > engagement_rect.left() + engagement_rect.width():
            return
        pen = QtGui.QPen(
            QtGui.QColor(SYNCED_TIME_CURSOR_COLOR),
            SYNCED_TIME_CURSOR_WIDTH,
            QtCore.Qt.PenStyle.DashLine,
        )
        painter.setPen(pen)
        painter.drawLine(x_pos, engagement_rect.top(), x_pos, stability_rect.bottom())

    def _sample_index_for_x(self, x_pos: int, rect: QtCore.QRect) -> int:
        if self.document is None or self.document.fs <= 0:
            return 0
        start_s, end_s = self._view_range
        rel = (float(x_pos) - float(rect.left())) / max(1.0, float(rect.width()))
        time_s = max(start_s, min(end_s, start_s + rel * (end_s - start_s)))
        n_samples = len(self.document.signal_x)
        return max(0, min(n_samples - 1, int(round(time_s * float(self.document.fs)))))

    def _human_confidence_array_for_track(self, track_key: str | None):
        if self.document is None:
            return None
        normalized = str(track_key or "stability").strip().lower()
        if normalized == "engagement":
            return getattr(self.document, "engagement_human_confidence", None)
        if normalized == "stability":
            return getattr(self.document, "stability_human_confidence", None)
        return None

    def _manual_confidence_weight(self, level: str | None) -> float:
        normalized = normalize_human_confidence_level(level)
        return float(DEFAULT_HUMAN_CONFIDENCE_WEIGHTS.get(normalized, 0.0))

    def _segments_for_track(
        self,
        track_key: str,
        *,
        include_confidence_boundaries: bool,
    ) -> _TrackSegmentCache:
        normalized = str(track_key or "stability").strip().lower()
        if normalized not in {"engagement", "stability"}:
            normalized = "stability"
        manual_confidence = None
        if include_confidence_boundaries:
            manual_confidence = self._human_confidence_array_for_track(normalized)
            if manual_confidence is not None:
                manual_confidence = np.asarray(manual_confidence, dtype=str)
        effective_include_confidence = bool(include_confidence_boundaries)
        cache_key = (
            normalized,
            "manual" if manual_confidence is not None else ("confidence" if effective_include_confidence else "labels"),
        )
        cached = self._track_segment_cache.get(cache_key)
        if cached is not None:
            return cached
        if self.document is None:
            empty = np.array([], dtype=int)
            result = _TrackSegmentCache(tuple(), empty, empty)
            self._track_segment_cache[cache_key] = result
            return result

        if normalized == "engagement":
            labels = getattr(self.document, "engagement_labels", None)
            confidence = getattr(self.document, "engagement_confidence", None)
        else:
            labels = getattr(self.document, "stability_labels", None)
            confidence = getattr(self.document, "stability_confidence", None)
        segments = tuple(
            build_label_segments(
                labels,
                confidence,
                include_confidence_boundaries=effective_include_confidence,
                boundary_values=manual_confidence,
            )
        )
        starts = np.fromiter((int(segment[0]) for segment in segments), dtype=int, count=len(segments))
        ends = np.fromiter((int(segment[1]) for segment in segments), dtype=int, count=len(segments))
        result = _TrackSegmentCache(segments, starts, ends)
        self._track_segment_cache[cache_key] = result
        return result

    def _segment_at_sample(
        self,
        track_key: str,
        sample_idx: int,
        *,
        include_confidence_boundaries: bool | None = None,
    ) -> tuple[int, int, int, float] | None:
        if include_confidence_boundaries is None:
            include_confidence_boundaries = label_boundary_confidence_kind(self._boundary_mode) is not None
        cache = self._segments_for_track(
            track_key,
            include_confidence_boundaries=include_confidence_boundaries,
        )
        if not cache.segments:
            return None
        idx = int(np.searchsorted(cache.ends, int(sample_idx), side="right"))
        if idx < 0 or idx >= len(cache.segments):
            return None
        start, end, label_id, conf = cache.segments[idx]
        if int(start) <= int(sample_idx) < int(end):
            return int(start), int(end), int(label_id), float(conf)
        return None

    @staticmethod
    def _ranges_from_mask(mask: np.ndarray | None) -> list[tuple[int, int]]:
        if mask is None:
            return []
        mask = np.asarray(mask, dtype=bool)
        if mask.size <= 0 or not np.any(mask):
            return []
        boundaries = np.flatnonzero(np.diff(mask.astype(np.int8)) != 0) + 1
        starts = np.concatenate(([0], boundaries))
        ends = np.concatenate((boundaries, [mask.size]))
        return [
            (int(start), int(end))
            for start, end in zip(starts, ends)
            if bool(mask[int(start)])
        ]

    def _stability_non_labelable_ranges(self) -> tuple[tuple[int, int], ...]:
        cached = self._stability_non_labelable_range_cache
        if cached is not None:
            return cached
        if self.document is None or getattr(self.document, "engagement_labels", None) is None:
            self._stability_non_labelable_range_cache = tuple()
            return tuple()
        ranges = [
            (int(start), int(end))
            for start, end, label_id, _conf in self._segments_for_track(
                "engagement",
                include_confidence_boundaries=False,
            ).segments
            if not is_stability_labelable_engagement(int(label_id))
        ]
        self._stability_non_labelable_range_cache = tuple(ranges)
        return self._stability_non_labelable_range_cache

    def _format_segment_status(self, track_key: str, sample_idx: int) -> str:
        message, _status_key = self._format_segment_status_and_key(track_key, sample_idx)
        return message

    def _format_rpm_status_and_key(self, sample_idx: int) -> tuple[str, tuple]:
        if self.document is None:
            return "", ("rpm", "none")
        fs = float(getattr(self.document, "fs", 0.0) or 0.0)
        if fs <= 0:
            return "", ("rpm", "invalid_fs")
        values = self._rpm_values_for_samples(np.asarray([int(sample_idx)], dtype=float))
        if values is None or values.size == 0 or not np.isfinite(values[0]):
            return "RPM: profile unavailable", ("rpm", "unavailable")
        rpm = max(0.0, float(values[0]))
        state = "spindle stopped" if rpm <= RPM_OFF_THRESHOLD else "spindle running"
        return (
            f"RPM: {rpm:.0f} rpm | {sample_idx / fs:.4f}s | {state}",
            ("rpm", int(sample_idx), round(rpm, 1), state),
        )

    def _format_segment_status_and_key(self, track_key: str, sample_idx: int) -> tuple[str, tuple]:
        if self.document is None:
            return "", ("none",)
        fs = float(self.document.fs)
        if fs <= 0:
            return "", ("invalid_fs",)
        if track_key == "engagement":
            segment = self._segment_at_sample(
                "engagement",
                sample_idx,
            )
            names = ENGAGEMENT_LABELS
            prefix = "Process"
            status_track = "engagement"
        else:
            engagement_segment = self._segment_at_sample(
                "engagement",
                sample_idx,
            )
            if engagement_segment is not None:
                e_start, e_end, engagement_label, _e_conf = engagement_segment
                if not is_stability_labelable_engagement(engagement_label):
                    engagement_name = ENGAGEMENT_LABELS.get(int(engagement_label), str(engagement_label))
                    return (
                        f"Stability: not labelable here | Process: {engagement_name}",
                        ("stability_non_labelable", int(e_start), int(e_end), int(engagement_label)),
                    )
            segment = self._segment_at_sample(
                "stability",
                sample_idx,
            )
            names = STABILITY_LABELS
            prefix = "Stability"
            status_track = "stability"
        if segment is None:
            return f"{prefix}: no segment", (status_track, None)
        start, end, label_id, conf = segment
        label_name = names.get(int(label_id), str(label_id))
        return (
            f"{prefix}: {label_name} | {start / fs:.4f}s - {end / fs:.4f}s | conf {conf:.2f}",
            (status_track, int(start), int(end), int(label_id), float(conf)),
        )
