# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Batched, reusable graphics for spindle/tooth harmonic guides.

The frequency-guide service deliberately returns compact plot-independent data.
This module turns that data into a small number of Qt scene items.  Center
lines and dynamic frequency bands are recorded into one ``QPicture`` per
legend group; time-varying tracks use one NaN-separated ``PlotCurveItem`` per
group.  Sparse text labels remain separate so their font stays a constant
screen size while zooming.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from labeling_tool.ui.widgets.plot_utils import (
    clip_xy_to_range,
    downsample_uniform,
)


MAX_HARMONIC_LABELS_PER_GROUP = 12
MAX_TRACK_GEOMETRY_POINTS = 400_000


@dataclass(frozen=True)
class HarmonicGuideLabel:
    """One sparse guide label in plot coordinates."""

    text: str
    x: float
    y: float
    anchor: tuple[float, float]


class BatchedAxisGuideItem(pg.GraphicsObject):
    """Pre-render many parallel harmonic lines and bands as one scene item."""

    def __init__(self) -> None:
        super().__init__()
        self._picture = QtGui.QPicture()
        self._bounds = QtCore.QRectF()
        self._centers = np.zeros(0, dtype=float)
        # Qt keeps a viewport-sized raster cache of the already recorded vector
        # picture.  Zoom transforms invalidate it automatically; ordinary
        # crosshair and overlay repaints can reuse it directly.
        self.setCacheMode(QtWidgets.QGraphicsItem.CacheMode.DeviceCoordinateCache)

    def set_guides(
        self,
        *,
        centers: np.ndarray,
        lows: np.ndarray,
        highs: np.ndarray,
        span: tuple[float, float],
        line_pen: QtGui.QPen,
        region_brush: QtGui.QBrush | None,
        orientation: str = "vertical",
    ) -> None:
        """Record guide geometry into a reusable vector picture."""

        centers_arr = np.asarray(centers, dtype=float).ravel()
        lows_arr = np.asarray(lows, dtype=float).ravel()
        highs_arr = np.asarray(highs, dtype=float).ravel()
        count = min(centers_arr.size, lows_arr.size, highs_arr.size)
        centers_arr = centers_arr[:count]
        lows_arr = lows_arr[:count]
        highs_arr = highs_arr[:count]
        finite = np.isfinite(centers_arr) & np.isfinite(lows_arr) & np.isfinite(highs_arr)
        centers_arr = centers_arr[finite]
        lows_arr = lows_arr[finite]
        highs_arr = highs_arr[finite]
        self._centers = centers_arr.copy()

        span_low, span_high = sorted((float(span[0]), float(span[1])))
        if not np.isfinite(span_low) or not np.isfinite(span_high) or span_high <= span_low:
            span_low, span_high = 0.0, 1.0

        self.prepareGeometryChange()
        picture = QtGui.QPicture()
        painter = QtGui.QPainter(picture)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, False)

        if region_brush is not None and centers_arr.size > 0:
            painter.setPen(QtCore.Qt.PenStyle.NoPen)
            painter.setBrush(region_brush)
            for low, high in zip(lows_arr, highs_arr, strict=True):
                low_value, high_value = sorted((float(low), float(high)))
                if high_value <= low_value:
                    continue
                if orientation == "horizontal":
                    painter.drawRect(
                        QtCore.QRectF(
                            span_low,
                            low_value,
                            span_high - span_low,
                            high_value - low_value,
                        )
                    )
                else:
                    painter.drawRect(
                        QtCore.QRectF(
                            low_value,
                            span_low,
                            high_value - low_value,
                            span_high - span_low,
                        )
                    )

        cosmetic_pen = QtGui.QPen(line_pen)
        cosmetic_pen.setCosmetic(True)
        painter.setPen(cosmetic_pen)
        painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
        if orientation == "horizontal":
            lines = [
                QtCore.QLineF(span_low, float(center), span_high, float(center))
                for center in centers_arr
            ]
        else:
            lines = [
                QtCore.QLineF(float(center), span_low, float(center), span_high)
                for center in centers_arr
            ]
        if lines:
            painter.drawLines(lines)
        painter.end()

        self._picture = picture
        if centers_arr.size == 0:
            self._bounds = QtCore.QRectF()
        elif orientation == "horizontal":
            low = float(np.min(np.minimum(lows_arr, centers_arr)))
            high = float(np.max(np.maximum(highs_arr, centers_arr)))
            if high <= low:
                padding = max(abs(low) * 1e-9, 1e-9)
                low -= padding
                high += padding
            self._bounds = QtCore.QRectF(span_low, low, span_high - span_low, high - low)
        else:
            low = float(np.min(np.minimum(lows_arr, centers_arr)))
            high = float(np.max(np.maximum(highs_arr, centers_arr)))
            if high <= low:
                padding = max(abs(low) * 1e-9, 1e-9)
                low -= padding
                high += padding
            self._bounds = QtCore.QRectF(low, span_low, high - low, span_high - span_low)
        self.update()

    def paint(self, painter, _option, _widget=None) -> None:
        painter.drawPicture(0.0, 0.0, self._picture)

    def boundingRect(self) -> QtCore.QRectF:  # noqa: N802
        return QtCore.QRectF(self._bounds)

    @property
    def center_values(self) -> np.ndarray:
        """Return a copy of the recorded centers for tests and diagnostics."""

        return self._centers.copy()


class HarmonicGuideLayer:
    """Own and reuse the geometry and sparse labels for one legend group."""

    def __init__(self, *, mode: str) -> None:
        if mode not in {"axis", "track"}:
            raise ValueError(f"Unsupported harmonic guide layer mode: {mode}")
        self.mode = mode
        self.geometry_item = (
            BatchedAxisGuideItem() if mode == "axis" else pg.PlotCurveItem()
        )
        self.geometry_item.setCacheMode(
            QtWidgets.QGraphicsItem.CacheMode.DeviceCoordinateCache
        )
        self.geometry_key: object | None = None
        self._labels: list[pg.TextItem] = []
        self._active_label_count = 0
        self._plot = None
        self._visible = False

    def attach(self, plot) -> None:
        """Attach cached items after a plot clear without recreating them."""

        if self._plot is not None and self._plot is not plot:
            self.detach()
        self._plot = plot
        plot_items = getattr(plot.plotItem, "items", [])
        if self.geometry_item not in plot_items:
            plot.addItem(self.geometry_item, ignoreBounds=True)
        for label in self._labels:
            if label not in getattr(plot.plotItem, "items", []):
                plot.addItem(label, ignoreBounds=True)
        self.set_visible(self._visible)

    def detach(self) -> None:
        if self._plot is None:
            return
        for item in self.items:
            try:
                self._plot.removeItem(item)
            except Exception:
                pass
        self._plot = None

    @property
    def items(self) -> list[object]:
        return [self.geometry_item, *self._labels]

    def set_z_values(self, draw_z: float, text_z: float) -> None:
        self.geometry_item.setZValue(float(draw_z))
        for label in self._labels:
            label.setZValue(float(text_z))

    def set_axis_geometry(
        self,
        *,
        centers: np.ndarray,
        lows: np.ndarray,
        highs: np.ndarray,
        span: tuple[float, float],
        line_pen: QtGui.QPen,
        region_brush: QtGui.QBrush | None,
        orientation: str = "vertical",
        geometry_key: object | None = None,
    ) -> None:
        if self.mode != "axis":
            raise TypeError("Axis geometry requires an axis harmonic layer")
        if geometry_key is not None and geometry_key == self.geometry_key:
            return
        self.geometry_item.set_guides(
            centers=centers,
            lows=lows,
            highs=highs,
            span=span,
            line_pen=line_pen,
            region_brush=region_brush,
            orientation=orientation,
        )
        self.geometry_key = geometry_key

    def set_track_geometry(
        self,
        *,
        x_values: np.ndarray,
        y_values: np.ndarray,
        pen: QtGui.QPen,
        geometry_key: object | None = None,
    ) -> None:
        if self.mode != "track":
            raise TypeError("Track geometry requires a track harmonic layer")
        if geometry_key is not None and geometry_key == self.geometry_key:
            return
        self.geometry_item.setPen(pen)
        self.geometry_item.setData(
            np.asarray(x_values, dtype=float),
            np.asarray(y_values, dtype=float),
            connect="finite",
        )
        self.geometry_key = geometry_key

    def set_labels(
        self,
        labels: Sequence[HarmonicGuideLabel],
        *,
        color: str,
        text_z: float,
    ) -> None:
        while len(self._labels) < len(labels):
            label = pg.TextItem(color=color)
            label.setZValue(float(text_z))
            self._labels.append(label)
            if self._plot is not None:
                self._plot.addItem(label, ignoreBounds=True)

        self._active_label_count = len(labels)
        for index, label_spec in enumerate(labels):
            label = self._labels[index]
            label.setText(str(label_spec.text), color=color)
            label.setAnchor(label_spec.anchor)
            label.setPos(float(label_spec.x), float(label_spec.y))
            label.setZValue(float(text_z))
        for label in self._labels[len(labels) :]:
            label.hide()
        self.set_visible(self._visible)

    def set_visible(self, visible: bool) -> None:
        self._visible = bool(visible)
        self.geometry_item.setVisible(self._visible)
        for index, label in enumerate(self._labels):
            label.setVisible(self._visible and index < self._active_label_count)


def harmonic_track_group_cache_key(
    group: dict,
    *,
    start_s: float,
    end_s: float,
    max_freq_hz: float,
    target_points: int,
    visible_frequency_range: tuple[float, float],
    label_side: str,
) -> tuple:
    """Return a cheap identity key for immutable document-backed track data."""

    batch = group.get("track_batch") or {}
    times = batch.get("times")
    base_freqs = batch.get("base_freqs")
    orders = np.asarray(batch.get("orders", np.zeros(0, dtype=int)), dtype=int)
    return (
        id(times),
        id(base_freqs),
        int(orders[0]) if orders.size else 0,
        int(orders[-1]) if orders.size else 0,
        int(orders.size),
        round(float(start_s), 9),
        round(float(end_s), 9),
        round(float(max_freq_hz), 6),
        int(target_points),
        tuple(round(float(value), 6) for value in visible_frequency_range),
        str(label_side),
    )


def _sparse_indices(count: int, *, limit: int = MAX_HARMONIC_LABELS_PER_GROUP) -> np.ndarray:
    if count <= 0 or limit <= 0:
        return np.zeros(0, dtype=int)
    if count <= limit:
        return np.arange(count, dtype=int)
    return np.unique(np.linspace(0, count - 1, num=limit, dtype=int))


def build_batched_track_geometry(
    group: dict,
    *,
    start_s: float,
    end_s: float,
    max_freq_hz: float,
    target_points: int,
    visible_frequency_range: tuple[float, float],
    label_side: str,
    max_labels: int = MAX_HARMONIC_LABELS_PER_GROUP,
) -> tuple[np.ndarray, np.ndarray, list[HarmonicGuideLabel]]:
    """Build every visible harmonic as one polyline plus sparse aligned labels.

    Temporal samples are reduced as harmonic count grows so scene complexity
    remains bounded without dropping any harmonic order that intersects the
    visible frequency range.
    """

    batch = group.get("track_batch")
    if not isinstance(batch, dict):
        return np.zeros(0, dtype=float), np.zeros(0, dtype=float), []
    orders = np.asarray(batch.get("orders", np.zeros(0, dtype=int)), dtype=int).ravel()
    base_freqs = np.asarray(batch.get("base_freqs", np.zeros(0, dtype=float)), dtype=float).ravel()
    if orders.size == 0 or base_freqs.size == 0:
        return np.zeros(0, dtype=float), np.zeros(0, dtype=float), []

    y_low, y_high = sorted((float(visible_frequency_range[0]), float(visible_frequency_range[1])))
    y_low = max(0.0, y_low)
    y_high = min(float(max_freq_hz), y_high)
    if y_high <= y_low:
        return np.zeros(0, dtype=float), np.zeros(0, dtype=float), []

    mode = str(batch.get("mode") or "dynamic")
    if mode == "nominal" or batch.get("times") is None:
        base_frequency = float(base_freqs[0])
        frequencies = orders.astype(float) * base_frequency
        visible = np.isfinite(frequencies) & (frequencies >= y_low) & (frequencies <= y_high)
        visible_orders = orders[visible]
        frequencies = visible_orders.astype(float) * base_frequency
        x_values = np.empty(visible_orders.size * 3, dtype=float)
        y_values = np.empty(visible_orders.size * 3, dtype=float)
        x_values[0::3] = float(start_s)
        x_values[1::3] = float(end_s)
        x_values[2::3] = np.nan
        y_values[0::3] = frequencies
        y_values[1::3] = frequencies
        y_values[2::3] = np.nan
        label_points = [
            (int(order), float(start_s if label_side == "left" else end_s), float(freq))
            for order, freq in zip(visible_orders, frequencies, strict=True)
        ]
    else:
        times = np.asarray(batch.get("times"), dtype=float).ravel()
        if times.size != base_freqs.size:
            return np.zeros(0, dtype=float), np.zeros(0, dtype=float), []
        clipped_times, clipped_base = clip_xy_to_range(
            times,
            base_freqs,
            x_min=float(start_s),
            x_max=float(end_s),
            pad_points=1,
        )
        if clipped_times.size == 0:
            return np.zeros(0, dtype=float), np.zeros(0, dtype=float), []
        valid_base = np.isfinite(clipped_times) & np.isfinite(clipped_base) & (clipped_base > 0.0)
        if not np.any(valid_base):
            return np.zeros(0, dtype=float), np.zeros(0, dtype=float), []
        base_min = float(np.min(clipped_base[valid_base]))
        base_max = float(np.max(clipped_base[valid_base]))
        visible = (
            (orders.astype(float) * base_max >= y_low)
            & (orders.astype(float) * base_min <= y_high)
        )
        visible_orders = orders[visible]
        if visible_orders.size == 0:
            return np.zeros(0, dtype=float), np.zeros(0, dtype=float), []

        per_track_target = min(
            max(2, int(target_points)),
            max(32, int(MAX_TRACK_GEOMETRY_POINTS / visible_orders.size)),
        )
        clipped_times, clipped_base = downsample_uniform(
            clipped_times,
            clipped_base,
            target_points=per_track_target,
        )
        valid_base = np.isfinite(clipped_times) & np.isfinite(clipped_base) & (clipped_base > 0.0)
        if not np.any(valid_base):
            return np.zeros(0, dtype=float), np.zeros(0, dtype=float), []

        frequency_matrix = visible_orders[:, None].astype(float) * clipped_base[None, :]
        valid_matrix = (
            valid_base[None, :]
            & np.isfinite(frequency_matrix)
            & (frequency_matrix >= y_low)
            & (frequency_matrix <= y_high)
        )
        frequency_matrix = np.where(valid_matrix, frequency_matrix, np.nan)
        row_width = clipped_times.size + 1
        x_matrix = np.empty((visible_orders.size, row_width), dtype=float)
        y_matrix = np.empty((visible_orders.size, row_width), dtype=float)
        x_matrix[:, :-1] = clipped_times[None, :]
        x_matrix[:, -1] = np.nan
        y_matrix[:, :-1] = frequency_matrix
        y_matrix[:, -1] = np.nan
        x_values = x_matrix.ravel()
        y_values = y_matrix.ravel()

        label_points = []
        visible_time = (
            (clipped_times >= float(start_s))
            & (clipped_times <= float(end_s))
        )
        for row_index, order in enumerate(visible_orders):
            valid_indices = np.flatnonzero(valid_matrix[row_index] & visible_time)
            if valid_indices.size == 0:
                valid_indices = np.flatnonzero(valid_matrix[row_index])
            if valid_indices.size == 0:
                continue
            point_index = int(valid_indices[0] if label_side == "left" else valid_indices[-1])
            label_points.append(
                (
                    int(order),
                    float(clipped_times[point_index]),
                    float(frequency_matrix[row_index, point_index]),
                )
            )

    anchor = (0.0, 0.5) if label_side == "left" else (1.0, 0.5)
    base_label = str(batch.get("base_label") or "")
    labels: list[HarmonicGuideLabel] = []
    for display_index in _sparse_indices(len(label_points), limit=max_labels):
        order, x_value, y_value = label_points[int(display_index)]
        text = base_label if order == 1 and base_label else f"{order}x"
        labels.append(
            HarmonicGuideLabel(
                text=text,
                x=x_value,
                y=float(y_value),
                anchor=anchor,
            )
        )
    return x_values, y_values, labels


def axis_guide_arrays(group: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    guides = list(group.get("guides", []))
    centers = np.asarray([guide.get("center", np.nan) for guide in guides], dtype=float)
    lows = np.asarray([guide.get("low", guide.get("center", np.nan)) for guide in guides], dtype=float)
    highs = np.asarray([guide.get("high", guide.get("center", np.nan)) for guide in guides], dtype=float)
    return centers, lows, highs


def build_sparse_axis_labels(
    group: dict,
    *,
    y_value: float,
    max_labels: int = MAX_HARMONIC_LABELS_PER_GROUP,
) -> list[HarmonicGuideLabel]:
    guides = list(group.get("guides", []))
    labels: list[HarmonicGuideLabel] = []
    for index in _sparse_indices(len(guides), limit=max_labels):
        guide = guides[int(index)]
        center = float(guide.get("center", np.nan))
        if not np.isfinite(center):
            continue
        labels.append(
            HarmonicGuideLabel(
                text=str(guide.get("label") or ""),
                x=center,
                y=float(y_value),
                anchor=(1.0, 1.0),
            )
        )
    return labels


def harmonic_layers_items(layers: Iterable[HarmonicGuideLayer]) -> list[object]:
    return [item for layer in layers for item in layer.items]


__all__ = [
    "BatchedAxisGuideItem",
    "HarmonicGuideLabel",
    "HarmonicGuideLayer",
    "MAX_HARMONIC_LABELS_PER_GROUP",
    "axis_guide_arrays",
    "build_batched_track_geometry",
    "build_sparse_axis_labels",
    "harmonic_layers_items",
    "harmonic_track_group_cache_key",
]
