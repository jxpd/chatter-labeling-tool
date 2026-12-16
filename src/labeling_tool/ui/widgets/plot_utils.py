# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Shared helpers for PyQtGraph plots."""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui

from labeling_tool.ui.constants import OVERVIEW_TARGET_POINTS


def diagonal_hatch_brush(
    color: str | QtGui.QColor,
    *,
    spacing_px: int = 24,
    line_width_px: float = 2.5,
    rising: bool = False,
) -> QtGui.QBrush:
    """Create a sparse, high-contrast diagonal texture brush."""

    tile_size = max(8, int(spacing_px))
    image = QtGui.QImage(
        tile_size,
        tile_size,
        QtGui.QImage.Format.Format_ARGB32_Premultiplied,
    )
    image.fill(QtCore.Qt.GlobalColor.transparent)

    painter = QtGui.QPainter(image)
    painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
    pen = QtGui.QPen(QtGui.QColor(color))
    pen.setWidthF(max(1.0, float(line_width_px)))
    pen.setCapStyle(QtCore.Qt.PenCapStyle.SquareCap)
    painter.setPen(pen)
    for offset in (-tile_size, 0, tile_size):
        if rising:
            painter.drawLine(
                QtCore.QPointF(float(offset), float(tile_size)),
                QtCore.QPointF(float(offset + tile_size), 0.0),
            )
        else:
            painter.drawLine(
                QtCore.QPointF(float(offset), 0.0),
                QtCore.QPointF(float(offset + tile_size), float(tile_size)),
            )
    painter.end()
    return QtGui.QBrush(image)


def pyqtgraph_data_viewport_x_bounds(plot_widget) -> tuple[int, int] | None:
    """Return the data ViewBox x bounds in the plot widget's local pixels."""

    view_box = getattr(getattr(plot_widget, "plotItem", None), "vb", None)
    if view_box is None:
        return None
    scene_rect = view_box.sceneBoundingRect()
    if scene_rect.isEmpty():
        return None
    left = int(round(plot_widget.mapFromScene(scene_rect.topLeft()).x()))
    right = int(round(plot_widget.mapFromScene(scene_rect.bottomRight()).x()))
    if right <= left:
        return None
    return left, right


def pyqtgraph_data_x_to_viewport_x(plot_widget, x_value: float) -> int | None:
    """Map a data x-value to the plot widget's local pixel coordinate."""

    view_box = getattr(getattr(plot_widget, "plotItem", None), "vb", None)
    if view_box is None:
        return None
    scene_pos = view_box.mapViewToScene(pg.Point(float(x_value), 0.0))
    return int(round(plot_widget.mapFromScene(scene_pos).x()))


def target_points_for_viewport(
    width_px: int,
    *,
    density_per_px: float = 4.0,
    min_points: int = OVERVIEW_TARGET_POINTS,
    max_points: int | None = None,
) -> int:
    width_px = max(1, int(width_px))
    target_points = max(int(min_points), int(np.ceil(width_px * float(density_per_px))))
    if max_points is not None:
        target_points = min(target_points, int(max_points))
    return max(1, int(target_points))


def downsample_minmax(
    t: np.ndarray,
    y: np.ndarray,
    target_points: int = OVERVIEW_TARGET_POINTS,
) -> tuple[np.ndarray, np.ndarray]:
    n = len(y)
    if n <= target_points:
        return t, y

    n_bins = max(1, int(target_points // 2))
    n_bins = min(n_bins, n)
    bin_edges = np.linspace(0, n, n_bins + 1, dtype=int)

    t_down = np.empty(n_bins * 2, dtype=float)
    y_down = np.empty(n_bins * 2, dtype=float)

    for idx in range(n_bins):
        start_idx = bin_edges[idx]
        end_idx = max(start_idx + 1, bin_edges[idx + 1])
        y_bin = y[start_idx:end_idx]
        t_bin = t[start_idx:end_idx]
        min_idx = int(np.argmin(y_bin))
        max_idx = int(np.argmax(y_bin))
        if min_idx <= max_idx:
            order = (min_idx, max_idx)
        else:
            order = (max_idx, min_idx)
        t_down[2 * idx] = t_bin[order[0]]
        y_down[2 * idx] = y_bin[order[0]]
        t_down[2 * idx + 1] = t_bin[order[1]]
        y_down[2 * idx + 1] = y_bin[order[1]]
    return t_down, y_down


def downsample_uniform(
    *arrays: np.ndarray,
    target_points: int,
) -> tuple[np.ndarray, ...]:
    if not arrays:
        return tuple()

    normalized = [np.asarray(arr) for arr in arrays]
    n = min(len(arr) for arr in normalized)
    if n <= 0:
        return tuple(arr[:0].copy() for arr in normalized)

    normalized = [arr[:n] for arr in normalized]
    target_points = max(1, int(target_points))
    if n <= target_points:
        return tuple(arr.copy() for arr in normalized)

    sample_idx = np.linspace(0, n - 1, num=target_points, dtype=int)
    sample_idx = np.unique(sample_idx)
    return tuple(arr[sample_idx] for arr in normalized)


def clip_xy_to_range(
    x: np.ndarray,
    y: np.ndarray,
    *,
    x_min: float | None = None,
    x_max: float | None = None,
    pad_points: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    x_arr = np.asarray(x)
    y_arr = np.asarray(y)
    n = min(len(x_arr), len(y_arr))
    if n <= 0:
        return x_arr[:0].copy(), y_arr[:0].copy()

    x_arr = x_arr[:n]
    y_arr = y_arr[:n]
    if x_min is None and x_max is None:
        return x_arr.copy(), y_arr.copy()

    mask = np.ones(n, dtype=bool)
    if x_min is not None:
        mask &= x_arr >= float(x_min)
    if x_max is not None:
        mask &= x_arr <= float(x_max)

    selected = np.flatnonzero(mask)
    if selected.size == 0:
        return x_arr[:0].copy(), y_arr[:0].copy()

    pad = max(0, int(pad_points))
    start_idx = max(0, int(selected[0]) - pad)
    end_idx = min(n, int(selected[-1]) + 1 + pad)
    return x_arr[start_idx:end_idx].copy(), y_arr[start_idx:end_idx].copy()


def build_label_segments(
    labels: np.ndarray | None,
    confidence: np.ndarray | None,
    *,
    include_confidence_boundaries: bool = True,
    boundary_values: np.ndarray | None = None,
) -> list[tuple[int, int, int, float]]:
    if labels is None or confidence is None or len(labels) == 0:
        return []
    labels = np.asarray(labels)
    confidence = np.asarray(confidence, dtype=float)
    n = min(labels.size, confidence.size)
    if include_confidence_boundaries and boundary_values is not None:
        boundary_values = np.asarray(boundary_values)
        n = min(n, boundary_values.size)
    if n <= 0:
        return []
    labels = labels[:n]
    confidence = confidence[:n]
    boundary_values = boundary_values[:n] if boundary_values is not None else None
    label_changes = labels[1:] != labels[:-1]
    if include_confidence_boundaries:
        confidence_boundaries = confidence if boundary_values is None else boundary_values
        conf_changes = confidence_boundaries[1:] != confidence_boundaries[:-1]
        change_mask = label_changes | conf_changes
    else:
        change_mask = label_changes
    boundaries = [0] + list(np.where(change_mask)[0] + 1) + [n]
    segments: list[tuple[int, int, int, float]] = []
    for idx in range(len(boundaries) - 1):
        start = int(boundaries[idx])
        end = int(boundaries[idx + 1])
        if include_confidence_boundaries and boundary_values is None:
            segment_confidence = float(confidence[start])
        else:
            segment_confidence = float(np.mean(confidence[start:end]))
        segments.append((start, end, int(labels[start]), segment_confidence))
    return segments
