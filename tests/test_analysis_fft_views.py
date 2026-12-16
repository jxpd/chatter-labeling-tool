# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Offscreen regression tests for FFT views and plot selection on the analysis page."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

PROJECT_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from PySide6 import QtCore, QtWidgets

from labeling_tool.label_schema import (
    ENGAGEMENT_STEADY,
    HUMAN_CONFIDENCE_UNSET,
    LABEL_REVIEW_UNREVIEWED,
    LABEL_SOURCE_UNKNOWN,
    STABILITY_STABLE,
)
from labeling_tool.ui.document_loader import MeasurementDocument
from labeling_tool.ui.pages import analysis_page as analysis_page_module
from labeling_tool.ui.pages.analysis_page import (
    ANALYSIS_PLOT_DEFINITIONS_BY_KEY,
    AnalysisPlotContext,
    AnalysisPage,
)
from labeling_tool.ui.widgets.tracking_plot_widget import (
    TrackingPlotWidget,
)


def _app() -> QtWidgets.QApplication:
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _wait_until(app: QtWidgets.QApplication, predicate, *, timeout_ms: int = 3000) -> bool:
    deadline = time.monotonic() + timeout_ms / 1000.0
    while time.monotonic() < deadline:
        app.processEvents(QtCore.QEventLoop.AllEvents, 50)
        if predicate():
            return True
        time.sleep(0.01)
    app.processEvents(QtCore.QEventLoop.AllEvents, 50)
    return bool(predicate())


def _synthetic_document(tmp_path: Path) -> MeasurementDocument:
    fs = 4096.0
    n_samples = 1024
    t = np.arange(n_samples, dtype=float) / fs
    signal_x = np.sin(2.0 * np.pi * 120.0 * t) + 0.15 * np.sin(2.0 * np.pi * 480.0 * t)

    confidence = np.ones(n_samples, dtype=float)
    source = np.full(n_samples, LABEL_SOURCE_UNKNOWN, dtype=np.int8)
    review = np.full(n_samples, LABEL_REVIEW_UNREVIEWED, dtype=np.int8)
    human_confidence = np.full(n_samples, HUMAN_CONFIDENCE_UNSET, dtype="<U8")
    center_times_s = np.linspace(0.0, float(t[-1]), 12)

    return MeasurementDocument(
        file_path=str(tmp_path / "synthetic.mat"),
        data_dir=str(tmp_path),
        signal_x=signal_x.astype(float),
        signal_y=None,
        signal_z=None,
        fs=fs,
        rpm=3000.0,
        num_teeth=4,
        metadata={"machine": "Unknown"},
        batch_plan={
            "batch_ranges": [(0, n_samples)],
            "full_bisection": np.zeros(n_samples, dtype=int),
            "source": "test",
        },
        tooth_frequency_profile={
            "center_times_s": center_times_s,
            "center_samples": np.asarray(center_times_s * fs, dtype=float),
            "rotation_hz": np.full(center_times_s.shape, 50.0, dtype=float),
            "tooth_hz": np.full(center_times_s.shape, 200.0, dtype=float),
        },
        labels=np.full(n_samples, STABILITY_STABLE, dtype=np.int16),
        confidence=confidence.copy(),
        engagement_labels=np.full(n_samples, ENGAGEMENT_STEADY, dtype=np.int16),
        engagement_confidence=confidence.copy(),
        engagement_source=source.copy(),
        engagement_review_status=review.copy(),
        engagement_human_confidence=human_confidence.copy(),
        stability_labels=np.full(n_samples, STABILITY_STABLE, dtype=np.int16),
        stability_confidence=confidence.copy(),
        stability_source=source.copy(),
        stability_review_status=review.copy(),
        stability_human_confidence=human_confidence.copy(),
    )


def test_analysis_fft_skips_frf_when_guides_disabled(monkeypatch, tmp_path: Path) -> None:
    _app()
    monkeypatch.setattr(analysis_page_module, "is_machine_frf_guides_enabled", lambda: False)
    monkeypatch.setattr(
        analysis_page_module,
        "get_frf_frequencies",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("FRF should not load")),
    )

    document = _synthetic_document(tmp_path)
    page = AnalysisPage()
    page.document = document
    signal = np.asarray(document.signal_x, dtype=float)
    context = AnalysisPlotContext(
        start=0,
        end=len(signal),
        segments={"x": signal},
        t_ms=np.arange(len(signal), dtype=float) / document.fs * 1000.0,
        bisection=np.zeros(len(signal), dtype=int),
        rev_ranges=[],
    )
    monkeypatch.setattr(page, "_build_reference_fft", lambda _axis, **_kwargs: None)

    plot = TrackingPlotWidget()
    page._render_fft_plot(plot, "x", context)

    labels = {entry.get("label") for entry in plot._legend_entries}
    assert "FRF (modes)" not in labels
    plot.close()
    page.close()


def test_analysis_fft_auto_acceleration_uses_raw_signal(monkeypatch, tmp_path: Path) -> None:
    _app()
    monkeypatch.setattr(analysis_page_module, "is_machine_frf_guides_enabled", lambda: False)
    monkeypatch.setattr(
        analysis_page_module,
        "apply_signal_processing_to_domain",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("Acceleration auto mode must not process the signal")
        ),
    )

    document = _synthetic_document(tmp_path)
    signal = np.asarray(document.signal_x, dtype=float)
    page = AnalysisPage()
    page.document = document
    page.fft_domain = "acceleration"
    page.analysis_fft_input_mode = "auto"
    context = AnalysisPlotContext(
        start=0,
        end=len(signal),
        segments={"x": signal, "y": None, "z": None},
        t_ms=np.arange(len(signal), dtype=float) / document.fs * 1000.0,
        bisection=np.zeros(len(signal), dtype=int),
        rev_ranges=[],
    )

    calls = []

    def fake_fft(values, fs, domain="acceleration"):
        calls.append((np.asarray(values, dtype=float).copy(), float(fs), str(domain)))
        return np.asarray([0.0, 120.0]), np.asarray([0.0, 1.0])

    monkeypatch.setattr(analysis_page_module, "calculate_fft", fake_fft)
    monkeypatch.setattr(page, "_build_reference_fft", lambda _axis, **_kwargs: None)

    plot = TrackingPlotWidget()
    page._render_fft_plot(plot, "x", context)

    assert len(calls) == 1
    np.testing.assert_array_equal(calls[0][0], signal)
    assert calls[0][2] == "acceleration"
    title = plot.plotItem.titleLabel.text
    assert "FFT X - Accel. (Raw" in title
    assert "res. 4 Hz" in title
    assert "dt" not in title

    plot.close()
    page.close()


def test_analysis_fft_auto_velocity_uses_processed_velocity_once(monkeypatch, tmp_path: Path) -> None:
    _app()
    monkeypatch.setattr(analysis_page_module, "is_machine_frf_guides_enabled", lambda: False)

    document = _synthetic_document(tmp_path)
    signal = np.asarray(document.signal_x, dtype=float)
    processed_velocity = signal * 0.25
    page = AnalysisPage()
    page.document = document
    page.fft_domain = "velocity"
    page.analysis_fft_input_mode = "auto"
    context = AnalysisPlotContext(
        start=0,
        end=len(signal),
        segments={"x": signal, "y": None, "z": None},
        t_ms=np.arange(len(signal), dtype=float) / document.fs * 1000.0,
        bisection=np.zeros(len(signal), dtype=int),
        rev_ranges=[],
    )

    processing_calls = []

    def fake_processing(values, fs, target_domain, spec=None):
        processing_calls.append((np.asarray(values, dtype=float).copy(), float(fs), str(target_domain)))
        return processed_velocity

    calls = []

    def fake_fft(values, fs, domain="acceleration"):
        calls.append((np.asarray(values, dtype=float).copy(), float(fs), str(domain)))
        return np.asarray([0.0, 120.0]), np.asarray([0.0, 1.0])

    monkeypatch.setattr(analysis_page_module, "apply_signal_processing_to_domain", fake_processing)
    monkeypatch.setattr(analysis_page_module, "calculate_fft", fake_fft)
    monkeypatch.setattr(page, "_build_reference_fft", lambda _axis, **_kwargs: None)

    plot = TrackingPlotWidget()
    page._render_fft_plot(plot, "x", context)

    assert len(processing_calls) == 1
    np.testing.assert_array_equal(processing_calls[0][0], signal)
    assert processing_calls[0][2] == "velocity"
    assert len(calls) == 1
    np.testing.assert_array_equal(calls[0][0], processed_velocity)
    assert calls[0][2] == "acceleration"
    title = plot.plotItem.titleLabel.text
    assert "FFT X - Vel. (Processed" in title
    assert "res. 4 Hz" in title
    assert "dt" not in title

    plot.close()
    page.close()


def test_analysis_fft_context_menu_exposes_domain_scale_and_input(monkeypatch) -> None:
    _app()

    page = AnalysisPage()
    page.set_default_plot_keys(("fft_x", "none", "none"))
    menu = QtWidgets.QMenu(page)
    page._add_analysis_fft_context_menu_actions(menu, page.plot_slots[0].combo)

    def submenu_actions(title: str):
        for action in menu.actions():
            if action.text() == title and action.menu() is not None:
                return action.menu().actions()
        raise AssertionError(f"Missing submenu: {title}")

    assert [action.text() for action in submenu_actions("FFT Domain")] == [
        "Accel.",
        "Vel.",
        "Disp.",
    ]
    assert [action.text() for action in submenu_actions("FFT Scale")] == ["Linear", "Log"]
    input_actions = submenu_actions("FFT Input")
    input_labels = [action.text() for action in input_actions]
    assert input_labels == [
        "Auto (Raw Acceleration)",
        "Raw Acceleration",
        "Standard Processing",
    ]

    page.close()


def test_analysis_page_ignores_retired_plot_preferences() -> None:
    app = _app()
    page = AnalysisPage()
    page.set_default_plot_keys(("sst_map_x", "msst_map_x", "wpt_map_x"))
    assert all(
        slot.combo.currentData() in ANALYSIS_PLOT_DEFINITIONS_BY_KEY
        for slot in page.plot_slots
    )
    assert not any(
        "_map_" in key for key in ANALYSIS_PLOT_DEFINITIONS_BY_KEY
    )
    page.close()


def test_analysis_page_shows_label_context_and_moves_plot_selectors_into_headers(
    tmp_path: Path,
) -> None:
    app = _app()
    page = AnalysisPage()
    page.set_default_plot_keys(("time_x", "fft_x", "overlay_x"))
    page.resize(1400, 900)
    page.show()
    app.processEvents()

    assert page.overview_panel.content_widget() is page.overview_container
    assert page.label_tracks_view.parentWidget() is page.overview_container
    assert all(slot.panel.header_control() is slot.combo for slot in page.plot_slots)
    assert page.inactive_plot_slots_widget.isHidden()

    first_slot = page.plot_slots[0]
    first_slot.combo.setCurrentIndex(first_slot.combo.findData("none"))
    app.processEvents()

    assert first_slot.panel.header_control() is None
    assert first_slot.combo.parentWidget() is page.inactive_plot_slots_widget
    assert page.inactive_plot_slots_widget.isVisible()

    first_slot.combo.setCurrentIndex(first_slot.combo.findData("time_x"))
    app.processEvents()
    assert first_slot.panel.header_control() is first_slot.combo
    assert page.inactive_plot_slots_widget.isHidden()

    document = _synthetic_document(tmp_path)
    page.set_document(document, refresh_view=False)
    app.processEvents()

    assert page.label_tracks_view.document is document
    assert page.overview_view._label_overlay_visible is True
    assert page.overview_view._label_regions

    page.close()
