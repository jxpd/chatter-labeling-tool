# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Overview plot with native PyQtGraph interaction."""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from labeling_tool.label_schema import (
    ENGAGEMENT_UNKNOWN,
    LABEL_SOURCE_HEURISTIC_AUTO,
    STABILITY_NA,
    stability_labelable_engagement_mask,
    unreviewed_auto_label_mask,
)
from labeling_tool.ui.constants import (
    AXIS_COLORS,
    LABEL_COLOR_ALPHA,
    LABEL_HATCH_LINE_WIDTH_PX,
    LABEL_HATCH_SPACING_PX,
    OVERVIEW_ANNOTATION_BOTTOM_MARGIN,
    OVERVIEW_ANNOTATION_TOP_MARGIN,
    OVERVIEW_AXIS_LINE_WIDTH,
    OVERVIEW_CONFIDENCE_BADGE_BORDER_RADIUS_PX,
    OVERVIEW_CONFIDENCE_BADGE_HORIZONTAL_PADDING,
    OVERVIEW_CONFIDENCE_BADGE_VERTICAL_PADDING,
    OVERVIEW_MIN_HEIGHT,
    OVERVIEW_SELECTION_BOUNDARY_WIDTH,
    OVERVIEW_SELECTION_BRUSH_ALPHA,
    OVERVIEW_SELECTION_COLOR,
    OVERVIEW_SELECTION_REGION_WIDTH,
    OVERVIEW_TRANSITION_BADGE_ANGLE_DEG,
    OVERVIEW_TRANSITION_BADGE_BACKGROUND_RGBA,
    OVERVIEW_TRANSITION_BADGE_BORDER_RGBA,
    OVERVIEW_TRANSITION_BADGE_FONT_SIZE,
    OVERVIEW_TRANSITION_BADGE_PADDING,
    OVERVIEW_TRANSITION_BADGE_RADIUS_PX,
    OVERVIEW_TRANSITION_BADGE_TEXT_COLOR,
    OVERVIEW_TRANSITION_BAND_BASE_HEIGHT,
    OVERVIEW_TRANSITION_BAND_EXTRA_PADDING,
    OVERVIEW_TRANSITION_LINE_COMBINED_RGBA,
    OVERVIEW_TRANSITION_LINE_COMBINED_WIDTH,
    OVERVIEW_TRANSITION_LINE_CONF_RGBA,
    OVERVIEW_TRANSITION_LINE_CONF_WIDTH,
    OVERVIEW_TRANSITION_LINE_LABEL_RGBA,
    OVERVIEW_TRANSITION_LINE_LABEL_WIDTH,
    STABILITY_NA_HATCH_BOUNDARY_COLOR,
    STABILITY_NA_HATCH_BOUNDARY_WIDTH_PX,
    STABILITY_NA_HATCH_COLOR,
    STABILITY_NA_HATCH_RISING,
    UNREVIEWED_AUTO_HATCH_BOUNDARY_COLOR,
    UNREVIEWED_AUTO_HATCH_BOUNDARY_WIDTH_PX,
    UNREVIEWED_AUTO_HATCH_COLOR,
    UNREVIEWED_AUTO_HATCH_RISING,
    confidence_color_for_human_level,
    confidence_color_for_value,
    format_human_confidence_level,
)
from labeling_tool.ui.label_display import (
    has_auto_model_confidence,
    is_empty_track_label,
    label_boundary_confidence_kind,
    label_arrays_for_document,
    label_color,
    label_name,
    label_source_array_for_document,
    normalize_label_boundary_mode,
    normalize_label_track,
)
from labeling_tool.ui.widgets.tracking_plot_widget import TrackingPlotWidget
from labeling_tool.ui.widgets.plot_utils import (
    build_label_segments,
    pyqtgraph_data_viewport_x_bounds,
    pyqtgraph_data_x_to_viewport_x,
    target_points_for_viewport,
)


class _ScreenHatchedLinearRegionItem(pg.LinearRegionItem):
    """Linear region with hatch spacing fixed in screen pixels."""

    def __init__(
        self,
        *args,
        hatch_color: QtGui.QColor,
        spacing_px: int,
        line_width_px: float,
        rising: bool,
        **kwargs,
    ) -> None:
        super().__init__(*args, brush=pg.mkBrush(None), **kwargs)
        self._hatch_color = QtGui.QColor(hatch_color)
        self._spacing_px = max(8, int(spacing_px))
        self._line_width_px = max(1.0, float(line_width_px))
        self._rising = bool(rising)

    def paint(self, painter, *args) -> None:
        _ = args
        device_rect = painter.worldTransform().mapRect(self.boundingRect()).normalized()
        if device_rect.isEmpty():
            return

        painter.save()
        painter.resetTransform()
        painter.setClipRect(
            device_rect,
            QtCore.Qt.ClipOperation.IntersectClip,
        )

        pen = QtGui.QPen(self._hatch_color)
        pen.setWidthF(self._line_width_px)
        pen.setCosmetic(True)
        pen.setCapStyle(QtCore.Qt.PenCapStyle.SquareCap)
        painter.setPen(pen)

        height = device_rect.height()
        start_x = int(np.floor((device_rect.left() - height) / self._spacing_px)) * self._spacing_px
        end_x = int(np.ceil((device_rect.right() + height) / self._spacing_px)) * self._spacing_px
        for x_pos in range(start_x, end_x + self._spacing_px, self._spacing_px):
            if self._rising:
                start = QtCore.QPointF(float(x_pos), device_rect.bottom())
                end = QtCore.QPointF(float(x_pos) + height, device_rect.top())
            else:
                start = QtCore.QPointF(float(x_pos), device_rect.top())
                end = QtCore.QPointF(float(x_pos) + height, device_rect.bottom())
            painter.drawLine(start, end)
        painter.restore()


class _OverviewViewBox(pg.ViewBox):
    def __init__(self):
        super().__init__(enableMenu=False)
        self.owner = None

    def mouseDragEvent(self, ev, axis=None):
        owner = self.owner
        if (
            owner is not None
            and owner.document is not None
            and not owner.batch_mode
            and owner.zoom_mode != "rect"
            and ev.button() == QtCore.Qt.LeftButton
        ):
            if owner.has_pending_anchor():
                start_s = owner.pending_anchor_time_s()
            else:
                start_point = self.mapSceneToView(ev.buttonDownScenePos())
                start_s = float(start_point.x())
            current_point = self.mapSceneToView(ev.scenePos())
            owner._update_drag_selection(float(start_s), float(current_point.x()))
            ev.accept()
            if ev.isFinish():
                owner._finish_drag_selection(float(start_s), float(current_point.x()))
            return
        super().mouseDragEvent(ev, axis=axis)


class _VerticalBadgeLabel(QtWidgets.QWidget):
    activated = QtCore.Signal()

    def __init__(
        self,
        text: str,
        parent: QtWidgets.QWidget | None = None,
        *,
        text_color: QtGui.QColor,
        background_color: QtGui.QColor,
        border_color: QtGui.QColor,
        angle_deg: float = -90.0,
    ) -> None:
        super().__init__(parent)
        self._text = text
        self._text_color = QtGui.QColor(text_color)
        self._background_color = QtGui.QColor(background_color)
        self._border_color = QtGui.QColor(border_color)
        self._angle_deg = float(angle_deg)
        font = self.font()
        font.setPointSize(OVERVIEW_TRANSITION_BADGE_FONT_SIZE)
        self.setFont(font)
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self._base_size = QtCore.QSizeF(0.0, 0.0)
        self._rotated_size = QtCore.QSize(0, 0)
        self._update_geometry()

    def _update_geometry(self) -> None:
        metrics = QtGui.QFontMetrics(self.font())
        pad_x, pad_y = OVERVIEW_TRANSITION_BADGE_PADDING
        text_width = max(1, metrics.horizontalAdvance(self._text))
        text_height = max(1, metrics.height())
        base_width = text_width + (2 * pad_x)
        base_height = text_height + (2 * pad_y)
        self._base_size = QtCore.QSizeF(float(base_width), float(base_height))

        transform = QtGui.QTransform()
        transform.rotate(self._angle_deg)
        rotated_rect = transform.mapRect(
            QtCore.QRectF(
                -self._base_size.width() / 2.0,
                -self._base_size.height() / 2.0,
                self._base_size.width(),
                self._base_size.height(),
            )
        )
        self._rotated_size = QtCore.QSize(
            int(np.ceil(rotated_rect.width())),
            int(np.ceil(rotated_rect.height())),
        )
        self.resize(self._rotated_size)
        self.updateGeometry()
        self.update()

    def sizeHint(self) -> QtCore.QSize:  # noqa: N802
        return QtCore.QSize(self._rotated_size)

    def minimumSizeHint(self) -> QtCore.QSize:  # noqa: N802
        return self.sizeHint()

    def paintEvent(self, event) -> None:  # noqa: N802
        _ = event
        if self._base_size.isEmpty():
            return

        pad_x, pad_y = OVERVIEW_TRANSITION_BADGE_PADDING
        text_width = max(1.0, self._base_size.width() - (2.0 * pad_x))
        text_height = max(1.0, self._base_size.height() - (2.0 * pad_y))

        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QtGui.QPainter.RenderHint.TextAntialiasing, True)
        painter.translate(self.width() / 2.0, self.height() / 2.0)
        painter.rotate(self._angle_deg)

        base_rect = QtCore.QRectF(
            -self._base_size.width() / 2.0,
            -self._base_size.height() / 2.0,
            self._base_size.width(),
            self._base_size.height(),
        )
        frame_rect = base_rect.adjusted(0.5, 0.5, -0.5, -0.5)

        path = QtGui.QPainterPath()
        path.addRoundedRect(frame_rect, OVERVIEW_TRANSITION_BADGE_RADIUS_PX, OVERVIEW_TRANSITION_BADGE_RADIUS_PX)
        painter.fillPath(path, QtGui.QBrush(self._background_color))

        pen = QtGui.QPen(self._border_color)
        pen.setWidthF(1.0)
        painter.setPen(pen)
        painter.drawPath(path)

        painter.setFont(self.font())
        painter.setPen(self._text_color)
        painter.drawText(
            QtCore.QRectF(
                base_rect.left() + pad_x,
                base_rect.top() + pad_y,
                text_width,
                text_height,
            ),
            QtCore.Qt.AlignCenter,
            self._text,
        )
        painter.end()

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == QtCore.Qt.LeftButton:
            self.activated.emit()
            event.accept()
            return
        super().mousePressEvent(event)


class OverviewPlotWidget(TrackingPlotWidget):
    pointActivated = QtCore.Signal(int)
    modifiedPointActivated = QtCore.Signal(int, object)
    labelContextRequested = QtCore.Signal(int, QtCore.QPoint)
    selectionChanged = QtCore.Signal(int, int)
    pendingAnchorMoved = QtCore.Signal(int)
    boundaryLabelActivated = QtCore.Signal(int)
    viewportChanged = QtCore.Signal(float, float)
    viewportGeometryChanged = QtCore.Signal(int, int)

    def __init__(self, parent=None):
        self._view_box = _OverviewViewBox()
        super().__init__(parent=parent, viewBox=self._view_box, mouse_rate_limit_hz=60)
        self.setObjectName("overview_plot")
        self.set_legend_config_key("overview_plot")
        self._view_box.owner = self
        self._annotation_top_band_height = 0
        self.document = None
        self._preview_labels: np.ndarray | None = None
        self._preview_confidence: np.ndarray | None = None
        self._label_track = "legacy"
        self._label_overlay_visible = True
        self.set_figure_data_provider(self._figure_data_payload)
        self._label_context_menu_enabled = True
        self._unreviewed_auto_highlight_visible = True
        self._boundary_mode = "labels"
        self.visible_axes = {"x": True, "y": False, "z": False}
        self.batch_mode = True
        self.zoom_mode = "pan"
        self._curve_items: dict[str, pg.PlotDataItem] = {}
        self._label_regions: list[pg.LinearRegionItem] = []
        self._unreviewed_auto_regions: list[pg.LinearRegionItem] = []
        self._stability_constraint_regions: list[pg.LinearRegionItem] = []
        self._transition_lines: list[pg.InfiniteLine] = []
        self._stability_constraint_lines: list[pg.InfiniteLine] = []
        self._extra_selection_regions: list[pg.LinearRegionItem] = []
        self._pending_anchor_idx: int | None = None
        self._pending_anchor_line: pg.InfiniteLine | None = None
        self._transition_text_items: list[tuple[QtWidgets.QLabel, float]] = []
        self._confidence_text_items: list[tuple[QtWidgets.QLabel, float, float]] = []
        self._label_overlay_data_cache: dict[tuple, object] = {}
        self._selection_boundary_lines = [
            pg.InfiniteLine(
                pos=0.0,
                angle=90,
                movable=False,
                pen=pg.mkPen(OVERVIEW_SELECTION_COLOR, width=OVERVIEW_SELECTION_BOUNDARY_WIDTH),
            ),
            pg.InfiniteLine(
                pos=0.0,
                angle=90,
                movable=False,
                pen=pg.mkPen(OVERVIEW_SELECTION_COLOR, width=OVERVIEW_SELECTION_BOUNDARY_WIDTH),
            ),
        ]
        self._syncing_region = False
        self._drag_selection_active = False
        self._data_viewport_right_spacer_width = 0

        self.setLabel("bottom", "Time", units="s")
        self.setLabel("left", "Acceleration", units="m/s²")
        self._sync_data_viewport_right_spacer()
        self.setMinimumHeight(OVERVIEW_MIN_HEIGHT)
        self.set_coordinate_formatter(lambda x, y: f"t={x:.4f}s, a={y:.3f}")
        self._set_annotation_top_band_height(self._annotation_top_band_height)

        selection_brush = QtGui.QColor(OVERVIEW_SELECTION_COLOR)
        selection_brush.setAlpha(OVERVIEW_SELECTION_BRUSH_ALPHA)
        self.selection_region = pg.LinearRegionItem(
            values=(0.0, 0.1),
            orientation="vertical",
            brush=pg.mkBrush(selection_brush),
            pen=pg.mkPen(OVERVIEW_SELECTION_COLOR, width=OVERVIEW_SELECTION_REGION_WIDTH),
            movable=False,
        )
        self.selection_region.setZValue(20)
        self.selection_region.sigRegionChangeFinished.connect(self._on_region_change_finished)
        self.addItem(self.selection_region)
        self.selection_region.hide()
        for line in self._selection_boundary_lines:
            line.setZValue(21)
            self.addItem(line)
            line.hide()

        self._pending_anchor_line = pg.InfiniteLine(
            pos=0.0,
            angle=90,
            movable=False,
            pen=pg.mkPen(
                OVERVIEW_SELECTION_COLOR,
                width=OVERVIEW_SELECTION_BOUNDARY_WIDTH,
                style=QtCore.Qt.DashLine,
            ),
        )
        self._pending_anchor_line.setZValue(22)
        self._pending_anchor_line.sigPositionChangeFinished.connect(self._on_pending_anchor_change_finished)
        self.addItem(self._pending_anchor_line)
        self._pending_anchor_line.hide()

        self.plotItem.vb.sigXRangeChanged.connect(self._on_x_range_changed)
        self.scene().sigMouseClicked.connect(self._on_mouse_clicked)

    def _figure_data_payload(self) -> dict:
        """Contribute the label bands to this plot's figure export.

        They are the interactive part of this plot -- what the labeling produced
        -- and they are scene items rather than data items, so the generic
        harvest cannot see them. One group per class, switchable in the figure
        the way the overlay is switchable here. Called only on export.
        """

        if not self._label_regions or self.document is None:
            return {}
        groups: dict[int, dict] = {}
        for region in self._label_regions:
            label_id = getattr(region, "_export_label_id", None)
            if label_id is None:
                continue
            track = getattr(region, "_export_label_track", self._label_track)
            try:
                start, end = (float(value) for value in region.getRegion())
            except Exception:
                continue
            group = groups.get(label_id)
            if group is None:
                group = {
                    "label": label_name(label_id, track),
                    "state_key": f"label_{track}_{label_id}",
                    "color": label_color(label_id, track, default="#bbbbbb"),
                    "visible": bool(self._label_overlay_visible),
                    "spans": [],
                }
                groups[label_id] = group
            group["spans"].append({"start": start, "end": end})

        if not groups:
            return {}
        return {
            "guides": {
                "axis": "x",
                "groups": [groups[key] for key in sorted(groups)],
            }
        }

    def invalidate_label_cache(self) -> None:
        self._label_overlay_data_cache.clear()

    def set_document(self, document) -> None:
        self.document = document
        self.invalidate_label_cache()
        self._clear_items(self._label_regions)
        self._clear_items(self._unreviewed_auto_regions)
        self._clear_items(self._stability_constraint_regions)
        self._clear_items(self._transition_lines)
        self._clear_items(self._stability_constraint_lines)
        self._clear_items(self._extra_selection_regions)
        self._clear_text_items(self._transition_text_items)
        self._clear_text_items(self._confidence_text_items)
        self._clear_curve_items()
        if document is None:
            self._preview_labels = None
            self._preview_confidence = None
            self.selection_region.hide()
            for line in self._selection_boundary_lines:
                line.hide()
            self.clear_pending_anchor()
            return

        self._create_curve_items()
        self.refresh_label_overlays()
        self.setXRange(0.0, document.total_duration_s, padding=0.0)
        self.enableAutoRange(axis="y", enable=True)
        self._update_visible_curve_data()

    def set_visible_axes(self, visible_axes: dict[str, bool]) -> None:
        self.visible_axes = dict(visible_axes)
        self._clear_curve_items()
        if self.document is not None:
            self._create_curve_items()
            self._update_visible_curve_data()

    def refresh_label_overlays(self) -> None:
        self._clear_items(self._label_regions)
        self._clear_items(self._unreviewed_auto_regions)
        self._clear_items(self._stability_constraint_regions)
        self._clear_items(self._transition_lines)
        self._clear_items(self._stability_constraint_lines)
        self._clear_text_items(self._transition_text_items)
        self._clear_text_items(self._confidence_text_items)
        self._set_annotation_top_band_height(OVERVIEW_TRANSITION_BAND_BASE_HEIGHT)
        if self.document is None:
            return
        if not self._label_overlay_visible:
            return

        overlay_track = self._label_track
        if self._preview_labels is not None and self._preview_confidence is not None:
            labels = self._preview_labels
            confidence = self._preview_confidence
            overlay_track = "legacy"
        else:
            labels, confidence, display = label_arrays_for_document(self.document, self._label_track)
            overlay_track = display.key
        if labels is None or confidence is None:
            return
        labels = np.asarray(labels, dtype=int)
        confidence = np.asarray(confidence, dtype=float)
        n = min(labels.size, confidence.size)
        labels = labels[:n]
        confidence = confidence[:n]
        include_confidence_boundaries = label_boundary_confidence_kind(self._boundary_mode) is not None
        manual_confidence = self._human_confidence_for_track(overlay_track)
        label_source = (
            label_source_array_for_document(self.document, overlay_track)
            if self._preview_labels is None
            else None
        )
        model_confidence_available = (
            self._preview_labels is None
            and has_auto_model_confidence(self.document)
        )
        if manual_confidence is not None:
            manual_confidence = np.asarray(manual_confidence, dtype=str)
            n = min(n, manual_confidence.size)
            labels = labels[:n]
            confidence = confidence[:n]
            manual_confidence = manual_confidence[:n]
        segments = self._cached_label_segments(
            overlay_track,
            labels,
            confidence,
            include_confidence_boundaries=include_confidence_boundaries,
            boundary_values=manual_confidence if include_confidence_boundaries and manual_confidence is not None else None,
        )
        if overlay_track == "stability" and self._preview_labels is None:
            self._draw_stability_labeling_constraints()
        self._draw_unreviewed_auto_regions(overlay_track)
        if len(segments) > 300:
            return

        for start, end, label_id, _conf in segments:
            if is_empty_track_label(label_id, overlay_track):
                continue
            color = label_color(label_id, overlay_track, default="#bbbbbb")
            qcolor = QtGui.QColor(color)
            qcolor.setAlpha(LABEL_COLOR_ALPHA)
            region = pg.LinearRegionItem(
                values=(start / self.document.fs, end / self.document.fs),
                orientation="vertical",
                movable=False,
                brush=pg.mkBrush(qcolor),
                pen=pg.mkPen(None),
            )
            region.setZValue(-20)
            # Which class this band belongs to, so a figure export can group the
            # bands the way the plot groups them rather than guessing by colour.
            region._export_label_id = int(label_id)
            region._export_label_track = overlay_track
            self.addItem(region)
            self._label_regions.append(region)

        for segment in segments[1:]:
            change_idx = int(segment[0])
            if change_idx <= 0 or change_idx >= n:
                continue
            time_s = float(change_idx / self.document.fs)
            label_changed = bool(labels[change_idx - 1] != labels[change_idx])
            if include_confidence_boundaries and manual_confidence is not None:
                conf_changed = bool(manual_confidence[change_idx - 1] != manual_confidence[change_idx])
            else:
                conf_changed = bool(confidence[change_idx - 1] != confidence[change_idx])
            if not include_confidence_boundaries and not label_changed:
                continue
            if label_changed and conf_changed:
                pen = pg.mkPen(*OVERVIEW_TRANSITION_LINE_COMBINED_RGBA, width=OVERVIEW_TRANSITION_LINE_COMBINED_WIDTH, style=QtCore.Qt.DotLine)
            elif label_changed:
                pen = pg.mkPen(*OVERVIEW_TRANSITION_LINE_LABEL_RGBA, width=OVERVIEW_TRANSITION_LINE_LABEL_WIDTH, style=QtCore.Qt.DotLine)
            else:
                pen = pg.mkPen(*OVERVIEW_TRANSITION_LINE_CONF_RGBA, width=OVERVIEW_TRANSITION_LINE_CONF_WIDTH, style=QtCore.Qt.DashLine)
            line = pg.InfiniteLine(
                pos=time_s,
                angle=90,
                pen=pen,
            )
            line.setZValue(-4)
            self.addItem(line)
            self._transition_lines.append(line)

            text = self._create_transition_label(f"{time_s:.4f}s")
            self._transition_text_items.append((text, time_s))

        for start, end, label_id, conf in segments:
            if is_empty_track_label(label_id, overlay_track):
                continue
            if (end - start) <= int(self.document.fs * 0.05):
                continue
            time_center = float((start + end) / 2 / self.document.fs)
            label_border_color = QtGui.QColor(label_color(label_id, overlay_track, default="#777777"))
            if manual_confidence is not None:
                human_level = str(manual_confidence[int(start)])
                badge_text = format_human_confidence_level(human_level)
                badge_color = QtGui.QColor(confidence_color_for_human_level(human_level))
                segment_source = (
                    label_source[int(start) : int(end)]
                    if label_source is not None
                    else np.asarray([], dtype=int)
                )
                if (
                    badge_text == "-"
                    and model_confidence_available
                    and segment_source.size == (int(end) - int(start))
                    and bool(np.all(segment_source == LABEL_SOURCE_HEURISTIC_AUTO))
                ):
                    # ML proposals have no human confidence before review.
                    # ``conf`` is the mean model score over this full section.
                    badge_text = f"{conf:.2f}"
                    badge_color = QtGui.QColor(confidence_color_for_value(conf))
            else:
                badge_text = f"{conf:.1f}"
                badge_color = QtGui.QColor(confidence_color_for_value(conf))
            badge_background = QtGui.QColor(badge_color).lighter(190)
            badge_text_color = QtGui.QColor(badge_color).darker(135)
            text = self._create_annotation_label(
                badge_text,
                (
                    f"color: rgb({badge_text_color.red()}, {badge_text_color.green()}, {badge_text_color.blue()}); "
                    f"background: rgba({badge_background.red()}, {badge_background.green()}, {badge_background.blue()}, 220); "
                    f"border: 2px solid rgb({label_border_color.red()}, {label_border_color.green()}, {label_border_color.blue()}); "
                    f"border-radius: {OVERVIEW_CONFIDENCE_BADGE_BORDER_RADIUS_PX}px; "
                    f"padding: {OVERVIEW_CONFIDENCE_BADGE_VERTICAL_PADDING}px {OVERVIEW_CONFIDENCE_BADGE_HORIZONTAL_PADDING}px; font-weight: 700;"
                ),
            )
            self._confidence_text_items.append((text, time_center, conf))

        if self._transition_text_items:
            required_band_height = max(text_item.height() for text_item, _ in self._transition_text_items) + OVERVIEW_TRANSITION_BAND_EXTRA_PADDING
            self._set_annotation_top_band_height(required_band_height)
        self._update_annotation_positions()

    def _draw_unreviewed_auto_regions(self, overlay_track: str) -> None:
        if (
            self.document is None
            or not self._unreviewed_auto_highlight_visible
            or self._preview_labels is not None
        ):
            return
        ranges = self._cached_unreviewed_auto_ranges(overlay_track)
        if not ranges:
            return

        highlight = QtGui.QColor(UNREVIEWED_AUTO_HATCH_COLOR)
        pen = pg.mkPen(
            QtGui.QColor(UNREVIEWED_AUTO_HATCH_BOUNDARY_COLOR),
            width=UNREVIEWED_AUTO_HATCH_BOUNDARY_WIDTH_PX,
            style=QtCore.Qt.DashLine,
        )
        for start, end in ranges:
            region = _ScreenHatchedLinearRegionItem(
                values=(
                    float(start / self.document.fs),
                    float(end / self.document.fs),
                ),
                orientation="vertical",
                movable=False,
                pen=pen,
                hatch_color=highlight,
                spacing_px=LABEL_HATCH_SPACING_PX,
                line_width_px=LABEL_HATCH_LINE_WIDTH_PX,
                rising=UNREVIEWED_AUTO_HATCH_RISING,
            )
            region.setZValue(-12)
            self.addItem(region)
            self._unreviewed_auto_regions.append(region)

    def _draw_stability_labeling_constraints(self) -> None:
        if self.document is None or self.document.engagement_labels is None:
            return
        fs = float(self.document.fs)
        if fs <= 0:
            return
        ranges = self._cached_stability_constraint_ranges()
        if not ranges:
            return
        hatch_color = QtGui.QColor(STABILITY_NA_HATCH_COLOR)
        for start, end in ranges:
            region = _ScreenHatchedLinearRegionItem(
                values=(float(start / fs), float(end / fs)),
                orientation="vertical",
                movable=False,
                pen=pg.mkPen(None),
                hatch_color=hatch_color,
                spacing_px=LABEL_HATCH_SPACING_PX,
                line_width_px=LABEL_HATCH_LINE_WIDTH_PX,
                rising=STABILITY_NA_HATCH_RISING,
            )
            region.setZValue(-17)
            self.addItem(region)
            self._stability_constraint_regions.append(region)

        boundary_pen = pg.mkPen(
            QtGui.QColor(STABILITY_NA_HATCH_BOUNDARY_COLOR),
            width=STABILITY_NA_HATCH_BOUNDARY_WIDTH_PX,
            style=QtCore.Qt.DashLine,
        )
        n_samples = len(self.document.engagement_labels)
        boundaries = sorted(
            {
                int(boundary)
                for start, end in ranges
                for boundary in (start, end)
                if 0 < int(boundary) < n_samples
            }
        )
        for boundary in boundaries:
            line = pg.InfiniteLine(pos=float(boundary / fs), angle=90, pen=boundary_pen)
            line.setZValue(-2)
            self.addItem(line)
            self._stability_constraint_lines.append(line)

    def _cached_label_segments(
        self,
        overlay_track: str,
        labels: np.ndarray,
        confidence: np.ndarray,
        *,
        include_confidence_boundaries: bool,
        boundary_values: np.ndarray | None = None,
    ) -> tuple[tuple[int, int, int, float], ...]:
        cache_key = (
            "segments",
            str(overlay_track),
            bool(include_confidence_boundaries),
            "manual" if boundary_values is not None else "auto",
            self._preview_labels is not None,
        )
        cached = self._label_overlay_data_cache.get(cache_key)
        if cached is not None:
            return cached
        segments = tuple(
            build_label_segments(
                labels,
                confidence,
                include_confidence_boundaries=include_confidence_boundaries,
                boundary_values=boundary_values,
            )
        )
        self._label_overlay_data_cache[cache_key] = segments
        return segments

    @staticmethod
    def _ranges_from_mask(mask: np.ndarray | None) -> tuple[tuple[int, int], ...]:
        if mask is None:
            return tuple()
        mask = np.asarray(mask, dtype=bool)
        if mask.size <= 0 or not np.any(mask):
            return tuple()
        boundaries = np.flatnonzero(np.diff(mask.astype(np.int8)) != 0) + 1
        starts = np.concatenate(([0], boundaries))
        ends = np.concatenate((boundaries, [mask.size]))
        return tuple(
            (int(start), int(end))
            for start, end in zip(starts, ends)
            if bool(mask[int(start)])
        )

    def _cached_unreviewed_auto_ranges(self, overlay_track: str) -> tuple[tuple[int, int], ...]:
        cache_key = ("unreviewed_auto", str(overlay_track))
        cached = self._label_overlay_data_cache.get(cache_key)
        if cached is not None:
            return cached
        if self.document is None:
            return tuple()
        if overlay_track == "engagement":
            labels = getattr(self.document, "engagement_labels", None)
            source = getattr(self.document, "engagement_source", None)
            review_status = getattr(self.document, "engagement_review_status", None)
            invalid_label_ids = {ENGAGEMENT_UNKNOWN}
        elif overlay_track == "stability":
            labels = getattr(self.document, "stability_labels", None)
            source = getattr(self.document, "stability_source", None)
            review_status = getattr(self.document, "stability_review_status", None)
            invalid_label_ids = {STABILITY_NA}
        else:
            return tuple()
        if labels is None or source is None or review_status is None:
            ranges = tuple()
        else:
            ranges = self._ranges_from_mask(
                unreviewed_auto_label_mask(
                    labels,
                    source,
                    review_status,
                    invalid_label_ids=invalid_label_ids,
                )
            )
        self._label_overlay_data_cache[cache_key] = ranges
        return ranges

    def _cached_stability_constraint_ranges(self) -> tuple[tuple[int, int], ...]:
        cache_key = ("stability_constraints",)
        cached = self._label_overlay_data_cache.get(cache_key)
        if cached is not None:
            return cached
        if self.document is None or self.document.engagement_labels is None:
            ranges = tuple()
        else:
            engagement = np.asarray(self.document.engagement_labels, dtype=int)
            if engagement.size == 0:
                ranges = tuple()
            else:
                ranges = self._ranges_from_mask(stability_labelable_engagement_mask(engagement) == 0)
        self._label_overlay_data_cache[cache_key] = ranges
        return ranges

    def set_label_track(self, label_track: str | None) -> None:
        normalized = normalize_label_track(label_track)
        if normalized == self._label_track:
            return
        self._label_track = normalized
        self.invalidate_label_cache()
        self.refresh_label_overlays()

    def set_label_overlay_visible(self, visible: bool) -> None:
        """Show or hide label backgrounds while keeping signal curves visible."""

        next_visible = bool(visible)
        if next_visible == self._label_overlay_visible:
            return
        self._label_overlay_visible = next_visible
        self.refresh_label_overlays()

    def set_label_context_menu_enabled(self, enabled: bool) -> None:
        self._label_context_menu_enabled = bool(enabled)

    def set_unreviewed_auto_highlight_visible(self, visible: bool) -> None:
        next_visible = bool(visible)
        if next_visible == self._unreviewed_auto_highlight_visible:
            return
        self._unreviewed_auto_highlight_visible = next_visible
        self.invalidate_label_cache()
        self.refresh_label_overlays()

    def unreviewed_auto_highlight_visible(self) -> bool:
        return bool(self._unreviewed_auto_highlight_visible)

    def _human_confidence_for_track(self, track: str) -> np.ndarray | None:
        if self.document is None or self._preview_labels is not None:
            return None
        if track == "engagement":
            return getattr(self.document, "engagement_human_confidence", None)
        if track == "stability":
            return getattr(self.document, "stability_human_confidence", None)
        return None

    def set_boundary_mode(self, mode: str) -> None:
        normalized = normalize_label_boundary_mode(mode)
        if normalized == self._boundary_mode:
            return
        self._boundary_mode = normalized
        self.invalidate_label_cache()
        self.refresh_label_overlays()

    def boundary_mode(self) -> str:
        return self._boundary_mode

    def set_selection(self, selection: tuple[int, int] | None, *, batch_mode: bool) -> None:
        self.batch_mode = bool(batch_mode)
        if self.document is None:
            return
        if selection is None:
            self.selection_region.hide()
            for line in self._selection_boundary_lines:
                line.hide()
            return
        start_idx, end_idx = selection
        start_s = float(start_idx / self.document.fs)
        end_s = float(end_idx / self.document.fs)
        self._syncing_region = True
        self.selection_region.setRegion((start_s, end_s))
        self.selection_region.setMovable(not self.batch_mode)
        self.selection_region.show()
        self._selection_boundary_lines[0].setPos(start_s)
        self._selection_boundary_lines[1].setPos(end_s)
        self._selection_boundary_lines[0].show()
        self._selection_boundary_lines[1].show()
        self._syncing_region = False

    def set_extra_selections(self, selections: list[tuple[int, int]] | tuple[tuple[int, int], ...]) -> None:
        self._clear_items(self._extra_selection_regions)
        if self.document is None:
            return
        selection_brush = QtGui.QColor(OVERVIEW_SELECTION_COLOR)
        selection_brush.setAlpha(max(20, int(OVERVIEW_SELECTION_BRUSH_ALPHA * 0.65)))
        for start_idx, end_idx in selections:
            start_idx = max(0, int(start_idx))
            end_idx = max(start_idx + 1, int(end_idx))
            start_s = float(start_idx / self.document.fs)
            end_s = float(end_idx / self.document.fs)
            region = pg.LinearRegionItem(
                values=(start_s, end_s),
                orientation="vertical",
                brush=pg.mkBrush(selection_brush),
                pen=pg.mkPen(OVERVIEW_SELECTION_COLOR, width=1, style=QtCore.Qt.DashLine),
                movable=False,
            )
            region.setZValue(19)
            self.addItem(region)
            self._extra_selection_regions.append(region)

    def set_pending_anchor(self, sample_idx: int | None) -> None:
        self._pending_anchor_idx = None if sample_idx is None else int(sample_idx)
        if self._pending_anchor_line is None:
            return
        if self.document is None or sample_idx is None:
            self._pending_anchor_line.hide()
            return
        n_samples = len(self.document.signal_x)
        clamped = max(0, min(n_samples - 1, int(sample_idx)))
        self._pending_anchor_idx = clamped
        self._pending_anchor_line.setPos(float(clamped / self.document.fs))
        self._pending_anchor_line.show()

    def clear_pending_anchor(self) -> None:
        self.set_pending_anchor(None)

    def has_pending_anchor(self) -> bool:
        return self.document is not None and self._pending_anchor_idx is not None

    def pending_anchor_time_s(self) -> float:
        if self.document is None or self._pending_anchor_idx is None:
            return 0.0
        return float(self._pending_anchor_idx / self.document.fs)

    def set_label_preview(
        self,
        labels: np.ndarray | None,
        confidence: np.ndarray | None,
    ) -> None:
        if labels is None or confidence is None:
            self.clear_label_preview()
            return
        self._preview_labels = np.asarray(labels, dtype=int)
        self._preview_confidence = np.asarray(confidence, dtype=float)
        self.invalidate_label_cache()
        self.refresh_label_overlays()

    def clear_label_preview(self) -> None:
        self._preview_labels = None
        self._preview_confidence = None
        self.invalidate_label_cache()
        self.refresh_label_overlays()

    def set_view_range(self, start_s: float, end_s: float) -> None:
        self.setXRange(float(start_s), float(end_s), padding=0.0)

    def set_data_viewport_right_spacer(self, width_px: int) -> bool:
        width = max(0, int(width_px))
        if width == self._data_viewport_right_spacer_width:
            return False
        self._data_viewport_right_spacer_width = width
        self._sync_data_viewport_right_spacer()
        QtCore.QTimer.singleShot(0, self._emit_viewport_geometry_changed)
        return True

    def _sync_data_viewport_right_spacer(self) -> None:
        self.plotItem.showAxis("right", self._data_viewport_right_spacer_width > 0)
        right_axis = self.plotItem.getAxis("right")
        right_axis.setWidth(int(self._data_viewport_right_spacer_width))
        right_axis.setStyle(showValues=False, tickLength=0)
        right_axis.setPen(pg.mkPen(None))

    def data_viewport_x_bounds(self) -> tuple[int, int] | None:
        return pyqtgraph_data_viewport_x_bounds(self)

    def data_x_to_viewport_x(self, time_s: float) -> int | None:
        return pyqtgraph_data_x_to_viewport_x(self, float(time_s))

    def reset_view(self, *, full_range: bool = True) -> None:
        if self.document is None:
            return
        if full_range:
            x0 = 0.0
            x1 = float(self.document.total_duration_s)
        else:
            x0, x1 = self.viewRange()[0]
        x0 = max(0.0, min(float(x0), float(self.document.total_duration_s)))
        x1 = max(x0 + (1.0 / self.document.fs), min(float(x1), float(self.document.total_duration_s)))
        idx_start = max(0, int(np.floor(x0 * self.document.fs)))
        idx_end = min(len(self.document.signal_x), int(np.ceil(x1 * self.document.fs)))
        visible_slices = []
        for axis in ("x", "y", "z"):
            if not self.visible_axes.get(axis, False):
                continue
            signal = self.document.get_axis_signal(axis)
            if signal is None:
                continue
            chunk = np.asarray(signal[idx_start:idx_end], dtype=float)
            if chunk.size:
                visible_slices.append(chunk)
        if not visible_slices:
            visible_slices.append(np.asarray(self.document.signal_x[idx_start:idx_end], dtype=float))
        y_min = min(float(np.min(chunk)) for chunk in visible_slices if chunk.size)
        y_max = max(float(np.max(chunk)) for chunk in visible_slices if chunk.size)
        if not np.isfinite(y_min) or not np.isfinite(y_max):
            return
        span = max(1e-9, y_max - y_min)
        pad = 0.18 * span
        self.setXRange(x0, x1, padding=0.0)
        self.setYRange(y_min - pad, y_max + pad, padding=0.0)
        self._update_annotation_positions()

    def sizeHint(self):  # noqa: N802
        return QtCore.QSize(720, 260)

    def set_zoom_mode(self, mode: str) -> None:
        self.zoom_mode = mode
        self.set_mouse_mode(mode)

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._update_annotation_positions()
        self._emit_viewport_geometry_changed()

    def _create_curve_items(self) -> None:
        for axis in ("x", "y", "z"):
            if not self.visible_axes.get(axis, False):
                continue
            signal = self.document.get_axis_signal(axis) if self.document is not None else None
            if signal is None:
                continue
            item = self.plotItem.plot(
                [],
                [],
                pen=pg.mkPen(AXIS_COLORS[axis], width=OVERVIEW_AXIS_LINE_WIDTH),
                name=f"Acc {axis.upper()}",
            )
            self._curve_items[axis] = item

    def _clear_curve_items(self) -> None:
        for item in self._curve_items.values():
            try:
                self.removeItem(item)
            except Exception:
                pass
        self._curve_items = {}

    def _clear_items(self, items: list) -> None:
        for item in items:
            try:
                self.removeItem(item)
            except Exception:
                pass
        items.clear()

    def _clear_text_items(self, items: list[tuple[QtWidgets.QLabel, float]] | list[tuple[QtWidgets.QLabel, float, float]]) -> None:
        for entry in items:
            item = entry[0]
            try:
                item.hide()
                item.deleteLater()
            except Exception:
                pass
        items.clear()

    def _create_annotation_label(self, text: str, style_sheet: str) -> QtWidgets.QLabel:
        label = QtWidgets.QLabel(text, self.viewport())
        label.setStyleSheet(style_sheet)
        label.setAttribute(QtCore.Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        font = label.font()
        font.setPointSize(OVERVIEW_TRANSITION_BADGE_FONT_SIZE)
        label.setFont(font)
        label.adjustSize()
        label.show()
        label.raise_()
        return label

    def _create_transition_label(self, text: str) -> QtWidgets.QLabel:
        label = _VerticalBadgeLabel(
            text,
            self.viewport(),
            text_color=QtGui.QColor(OVERVIEW_TRANSITION_BADGE_TEXT_COLOR),
            background_color=QtGui.QColor(*OVERVIEW_TRANSITION_BADGE_BACKGROUND_RGBA),
            border_color=QtGui.QColor(*OVERVIEW_TRANSITION_BADGE_BORDER_RGBA),
            angle_deg=OVERVIEW_TRANSITION_BADGE_ANGLE_DEG,
        )
        label.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
        label.activated.connect(
            lambda label_ref=label: self._emit_transition_label_activated(label_ref)
        )
        label.show()
        label.raise_()
        return label

    def _emit_transition_label_activated(self, label) -> None:
        if self.document is None:
            return
        for text_item, time_s in self._transition_text_items:
            if text_item is label:
                sample_idx = int(round(float(time_s) * float(self.document.fs)))
                sample_idx = max(0, min(len(self.document.signal_x) - 1, sample_idx))
                self.boundaryLabelActivated.emit(sample_idx)
                return

    def _set_annotation_top_band_height(self, height: int) -> None:
        target = max(0, int(height))
        if target == self._annotation_top_band_height:
            return
        self._annotation_top_band_height = target
        self.plotItem.layout.setRowFixedHeight(0, target)
        layout = getattr(self.plotItem, "layout", None)
        if layout is not None and hasattr(layout, "activate"):
            layout.activate()

    def refresh_annotation_layout(self) -> None:
        """Restore clickable boundary labels after a native window reparent."""

        layout = getattr(self.plotItem, "layout", None)
        if layout is not None:
            layout.setRowFixedHeight(0, self._annotation_top_band_height)
            if hasattr(layout, "activate"):
                layout.activate()
        viewport = self.viewport()
        for entry in (*self._transition_text_items, *self._confidence_text_items):
            label = entry[0]
            if label.parentWidget() is not viewport:
                label.setParent(viewport)
            label.show()
            label.raise_()
        self._update_annotation_positions()

    def _target_points(self) -> int:
        return target_points_for_viewport(
            self.viewport().width(),
            density_per_px=4.0,
            min_points=5000,
        )

    def _update_visible_curve_data(self) -> None:
        if self.document is None or not self._curve_items:
            return

        x_min, x_max = self.viewRange()[0]
        total_duration = self.document.total_duration_s
        x_min = max(0.0, min(float(x_min), total_duration))
        x_max = max(x_min, min(float(x_max), total_duration))
        idx_start = max(0, int(x_min * self.document.fs))
        idx_end = min(len(self.document.signal_x), int(np.ceil(x_max * self.document.fs)))
        if idx_end <= idx_start:
            idx_end = min(len(self.document.signal_x), idx_start + 1)

        target_points = self._target_points()
        n_visible = max(0, int(idx_end) - int(idx_start))

        for axis, item in self._curve_items.items():
            signal = self.document.get_axis_signal(axis)
            if signal is None:
                item.setData([], [])
                continue
            if n_visible > target_points:
                t_plot, y_plot = self._downsample_signal_window(
                    signal,
                    idx_start,
                    idx_end,
                    target_points,
                )
            else:
                t_slice = (idx_start + np.arange(n_visible, dtype=float)) / self.document.fs
                y_slice = np.asarray(signal[idx_start:idx_end], dtype=float)
                t_plot, y_plot = t_slice, y_slice
            item.setData(t_plot, y_plot)

    def _downsample_signal_window(
        self,
        signal: np.ndarray,
        idx_start: int,
        idx_end: int,
        target_points: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        n = max(0, int(idx_end) - int(idx_start))
        if n <= 0:
            empty = np.array([], dtype=float)
            return empty, empty
        n_bins = min(n, max(1, int(target_points) // 2))
        bin_edges = np.linspace(int(idx_start), int(idx_end), n_bins + 1, dtype=int)
        t_down = np.empty(n_bins * 2, dtype=float)
        y_down = np.empty(n_bins * 2, dtype=float)
        fs = float(self.document.fs)
        source = np.asarray(signal)
        for bin_idx in range(n_bins):
            start = int(bin_edges[bin_idx])
            end = max(start + 1, int(bin_edges[bin_idx + 1]))
            values = np.asarray(source[start:end], dtype=float)
            min_idx = int(np.argmin(values))
            max_idx = int(np.argmax(values))
            first, second = (min_idx, max_idx) if min_idx <= max_idx else (max_idx, min_idx)
            first_idx = start + first
            second_idx = start + second
            t_down[2 * bin_idx] = first_idx / fs
            y_down[2 * bin_idx] = values[first]
            t_down[2 * bin_idx + 1] = second_idx / fs
            y_down[2 * bin_idx + 1] = values[second]
        return t_down, y_down

    def _on_region_change_finished(self) -> None:
        if self._syncing_region or self.document is None or self.batch_mode:
            return
        start_s, end_s = self.selection_region.getRegion()
        start_idx, end_idx = self._region_times_to_sample_bounds(start_s, end_s)
        self.selectionChanged.emit(start_idx, end_idx)

    def _region_times_to_sample_bounds(
        self,
        start_s: float,
        end_s: float,
    ) -> tuple[int, int]:
        """Convert visual region edges to a covering half-open sample range."""

        if self.document is None:
            return 0, 1
        if start_s > end_s:
            start_s, end_s = end_s, start_s
        fs = float(self.document.fs)
        n_samples = len(self.document.signal_x)
        start_coord = float(start_s) * fs
        end_coord = float(end_s) * fs
        start_nearest = round(start_coord)
        end_nearest = round(end_coord)
        if np.isclose(start_coord, start_nearest, rtol=0.0, atol=1e-7):
            start_coord = float(start_nearest)
        if np.isclose(end_coord, end_nearest, rtol=0.0, atol=1e-7):
            end_coord = float(end_nearest)
        start_idx = max(0, min(n_samples - 1, int(np.floor(start_coord))))
        end_idx = max(start_idx + 1, min(n_samples, int(np.ceil(end_coord))))
        return start_idx, end_idx

    def _drag_times_to_sample_bounds(
        self,
        start_s: float,
        end_s: float,
    ) -> tuple[int, int]:
        """Convert two cursor sample positions to an inclusive drag range."""

        if self.document is None:
            return 0, 1
        if start_s > end_s:
            start_s, end_s = end_s, start_s
        fs = float(self.document.fs)
        n_samples = len(self.document.signal_x)
        start_idx = int(round(float(start_s) * fs))
        last_idx = int(round(float(end_s) * fs))
        start_idx = max(0, min(n_samples - 1, start_idx))
        last_idx = max(start_idx, min(n_samples - 1, last_idx))
        return start_idx, last_idx + 1

    def _on_pending_anchor_change_finished(self) -> None:
        if self.document is None or self._pending_anchor_line is None:
            return
        sample_idx = int(round(float(self._pending_anchor_line.value()) * float(self.document.fs)))
        sample_idx = max(0, min(len(self.document.signal_x) - 1, sample_idx))
        self._pending_anchor_idx = sample_idx
        self.pendingAnchorMoved.emit(sample_idx)

    def _on_mouse_clicked(self, event) -> None:
        if self.document is None or event.button() != QtCore.Qt.LeftButton:
            return
        if self._drag_selection_active:
            return
        if not self.plotItem.sceneBoundingRect().contains(event.scenePos()):
            return
        pos = self.plotItem.vb.mapSceneToView(event.scenePos())
        sample_idx = int(round(pos.x() * self.document.fs))
        sample_idx = max(0, min(len(self.document.signal_x) - 1, sample_idx))
        modifiers = QtWidgets.QApplication.keyboardModifiers()
        range_modifiers = (
            QtCore.Qt.ShiftModifier
            | QtCore.Qt.ControlModifier
            | QtCore.Qt.MetaModifier
        )
        if modifiers & range_modifiers:
            self.modifiedPointActivated.emit(sample_idx, modifiers)
            return
        self.pointActivated.emit(sample_idx)

    def _show_plot_context_menu(self, pos: QtCore.QPoint) -> None:
        if self._label_context_menu_enabled and self.document is not None:
            scene_pos = self.mapToScene(pos)
            if self.plotItem.sceneBoundingRect().contains(scene_pos):
                view_pos = self.plotItem.vb.mapSceneToView(scene_pos)
                sample_idx = int(round(float(view_pos.x()) * float(self.document.fs)))
                sample_idx = max(0, min(len(self.document.signal_x) - 1, sample_idx))
                self.labelContextRequested.emit(sample_idx, self.mapToGlobal(pos))
                return
        super()._show_plot_context_menu(pos)

    def _on_x_range_changed(self, _view_box, _range) -> None:
        if self.document is None:
            return
        self._update_visible_curve_data()
        self._update_annotation_positions()
        x_min, x_max = self.viewRange()[0]
        self.viewportChanged.emit(float(x_min), float(x_max))
        self._emit_viewport_geometry_changed()

    def _emit_viewport_geometry_changed(self) -> None:
        bounds = self.data_viewport_x_bounds()
        if bounds is None:
            return
        self.viewportGeometryChanged.emit(*bounds)

    def _update_annotation_positions(self) -> None:
        plot_item = getattr(self, "plotItem", None)
        if getattr(self, "document", None) is None or plot_item is None or getattr(plot_item, "vb", None) is None:
            return
        plot_rect = plot_item.vb.sceneBoundingRect()
        if plot_rect.isEmpty():
            return
        view_box = plot_item.vb
        plot_top_left = self.mapFromScene(plot_rect.topLeft())
        plot_bottom_right = self.mapFromScene(plot_rect.bottomRight())
        plot_left = int(plot_top_left.x())
        plot_top = int(plot_top_left.y())
        plot_right = int(plot_bottom_right.x())
        plot_bottom = int(plot_bottom_right.y())
        plot_width = max(1, plot_right - plot_left)

        top_margin = OVERVIEW_ANNOTATION_TOP_MARGIN
        bottom_margin = OVERVIEW_ANNOTATION_BOTTOM_MARGIN

        for text_item, time_s in self._transition_text_items:
            scene_point = view_box.mapViewToScene(QtCore.QPointF(time_s, 0.0))
            viewport_point = self.mapFromScene(scene_point)
            text_item.adjustSize()
            label_width = text_item.width()
            label_height = text_item.height()
            x_pos = int(round(viewport_point.x() - (label_width / 2.0)))
            x_pos = max(plot_left, min(x_pos, plot_left + plot_width - label_width))
            y_pos = max(0, plot_top - label_height - top_margin)
            text_item.move(x_pos, y_pos)
            text_item.raise_()

        viewport_height = self.viewport().height()
        for text_item, time_s, _conf in self._confidence_text_items:
            scene_point = view_box.mapViewToScene(QtCore.QPointF(time_s, 0.0))
            viewport_point = self.mapFromScene(scene_point)
            text_item.adjustSize()
            label_width = text_item.width()
            label_height = text_item.height()
            x_pos = int(round(viewport_point.x() - (label_width / 2.0)))
            x_pos = max(plot_left, min(x_pos, plot_left + plot_width - label_width))
            y_pos = min(max(0, plot_bottom + bottom_margin), max(0, viewport_height - label_height))
            text_item.move(x_pos, y_pos)
            text_item.raise_()

    def _update_drag_selection(self, start_s: float, end_s: float) -> None:
        if self.document is None:
            return
        if not self._drag_selection_active:
            self._set_tracking_visible(False)
        self._drag_selection_active = True
        if start_s > end_s:
            start_s, end_s = end_s, start_s
        start_s = max(0.0, min(start_s, self.document.total_duration_s))
        end_s = max(start_s, min(end_s, self.document.total_duration_s))
        self._syncing_region = True
        self.selection_region.setRegion((start_s, end_s))
        self.selection_region.show()
        self._selection_boundary_lines[0].setPos(start_s)
        self._selection_boundary_lines[1].setPos(end_s)
        self._selection_boundary_lines[0].show()
        self._selection_boundary_lines[1].show()
        self._syncing_region = False

    def _on_mouse_moved(self, event) -> None:
        if getattr(self, "_drag_selection_active", False):
            return
        super()._on_mouse_moved(event)

    def _finish_drag_selection(self, start_s: float, end_s: float) -> None:
        if self.document is None:
            return
        start_idx, end_idx = self._drag_times_to_sample_bounds(start_s, end_s)
        if end_idx - start_idx < 10:
            QtCore.QTimer.singleShot(0, self._clear_drag_flag)
            return
        self.selectionChanged.emit(start_idx, end_idx)
        QtCore.QTimer.singleShot(0, self._clear_drag_flag)

    def _clear_drag_flag(self) -> None:
        self._drag_selection_active = False
