# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Regression tests for order-spectrum plots on the Analysis page."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

PROJECT_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from PySide6 import QtWidgets
from pyqtgraph import TextItem

from labeling_tool.core.signal_processing import calculate_order_spectrum
from labeling_tool.ui.pages.analysis_page import (
    ANALYSIS_PLOT_DEFINITIONS_BY_KEY,
    AnalysisPage,
    AnalysisPlotContext,
)
from labeling_tool.ui.widgets.tracking_plot_widget import (
    TrackingPlotWidget,
)
from labeling_tool.ui.widgets.harmonic_guide_layer import (
    BatchedAxisGuideItem,
    MAX_HARMONIC_LABELS_PER_GROUP,
)


def _app() -> QtWidgets.QApplication:
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def test_calculate_order_spectrum_detects_revolution_synchronous_peak() -> None:
    points_per_revolution = 128
    revolution_count = 12
    revolutions = np.arange(
        revolution_count * points_per_revolution + 1,
        dtype=float,
    ) / float(points_per_revolution)
    signal = np.sin(2.0 * np.pi * 6.0 * revolutions)

    orders, amplitudes, metadata = calculate_order_spectrum(signal, revolutions)

    peak_order = float(orders[int(np.argmax(amplitudes))])
    assert abs(peak_order - 6.0) <= float(metadata["order_resolution"])
    assert metadata["points_per_revolution"] == points_per_revolution
    assert metadata["total_revolutions"] == revolution_count


def test_calculate_order_spectrum_ignores_non_increasing_revolution_samples() -> None:
    points_per_revolution = 96
    revolution_count = 10
    true_revolutions = np.arange(
        revolution_count * points_per_revolution + 1,
        dtype=float,
    ) / float(points_per_revolution)
    measured_revolutions = true_revolutions.copy()
    measured_revolutions[240] = measured_revolutions[239]
    measured_revolutions[241] = measured_revolutions[239] - 0.002
    signal = np.sin(2.0 * np.pi * 5.0 * true_revolutions)

    orders, amplitudes, metadata = calculate_order_spectrum(signal, measured_revolutions)

    peak_order = float(orders[int(np.argmax(amplitudes))])
    assert abs(peak_order - 5.0) <= float(metadata["order_resolution"])


def test_analysis_page_exposes_and_renders_order_spectrum_plot() -> None:
    _app()
    assert "order_x" in ANALYSIS_PLOT_DEFINITIONS_BY_KEY
    assert ANALYSIS_PLOT_DEFINITIONS_BY_KEY["order_x"].kind == "order"

    fs = 51200.0
    rpm = 6000.0
    rotation_hz = rpm / 60.0
    duration_s = 0.20
    samples = int(fs * duration_s) + 1
    time_s = np.arange(samples, dtype=float) / fs
    revolutions = time_s * rotation_hz
    signal = np.sin(2.0 * np.pi * 4.0 * revolutions)
    wrapped_angles = np.mod(revolutions * 360.0, 360.0)

    document = SimpleNamespace(
        signal_x=signal,
        signal_y=None,
        signal_z=None,
        fs=fs,
        rpm=rpm,
        num_teeth=4,
        batch_plan={
            "wrapped_angles": wrapped_angles,
            "full_bisection": np.zeros(samples, dtype=int),
            "source": "encoder",
        },
    )
    context = AnalysisPlotContext(
        start=0,
        end=samples,
        segments={"x": signal, "y": None, "z": None},
        t_ms=time_s * 1000.0,
        bisection=np.zeros(samples, dtype=int),
        rev_ranges=[],
    )

    page = AnalysisPage()
    page.document = document
    plot = TrackingPlotWidget()
    page._render_order_spectrum_plot(plot, "x", context)

    curves = plot.listDataItems()
    assert curves
    spectrum_curve = max(curves, key=lambda item: len(item.getData()[0]))
    order_axis, amplitudes = spectrum_curve.getData()
    peak_order = float(order_axis[int(np.argmax(amplitudes))])
    assert abs(peak_order - 4.0) <= 0.1

    labels = {entry.get("label") for entry in plot._legend_entries}
    assert {"Signal", "f_rot", "xf_rot", "fz", "xfz"}.issubset(labels)
    title = plot.plotItem.titleLabel.text
    assert "encoder" in title
    assert "pts/rev" in title
    assert "max" in title

    plot.close()
    page.close()


def test_order_spectrum_draws_tooth_orders_to_axis_limit() -> None:
    _app()
    page = AnalysisPage()
    page.document = SimpleNamespace(num_teeth=4)
    plot = TrackingPlotWidget()

    try:
        page._add_order_spectrum_guides(plot, max_order=80.0, y_peak=1.0)

        text_labels = {
            item.toPlainText()
            for item in plot.plotItem.items
            if isinstance(item, TextItem)
        }
        line_positions = {
            round(float(center), 6)
            for item in plot.plotItem.items
            if isinstance(item, BatchedAxisGuideItem)
            for center in item.center_values
        }

        assert "fz" in text_labels
        assert len(text_labels) <= 4 * MAX_HARMONIC_LABELS_PER_GROUP
        assert 80.0 in line_positions
        assert 84.0 not in line_positions
    finally:
        plot.close()
        page.close()
