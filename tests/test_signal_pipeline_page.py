# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Tests for the developer-only Signal Pipeline page."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

PROJECT_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from PySide6 import QtWidgets

from labeling_tool.ui.main_window import PyQtLabelingMainWindow
from labeling_tool.ui.pages.signal_pipeline_page import SignalPipelinePage


@dataclass
class _FakeDocument:
    signal_x: np.ndarray
    signal_y: np.ndarray
    signal_z: np.ndarray | None
    fs: float
    rpm: float
    total_duration_s: float
    batch_ranges: list[tuple[int, int]]
    batch_plan: dict
    engagement_labels: np.ndarray
    engagement_confidence: np.ndarray
    stability_labels: np.ndarray
    stability_confidence: np.ndarray

    def get_axis_signal(self, axis: str) -> np.ndarray | None:
        return {
            "x": self.signal_x,
            "y": self.signal_y,
            "z": self.signal_z,
        }.get(axis)


def _app() -> QtWidgets.QApplication:
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _fake_document(n: int = 2000, fs: float = 1000.0) -> _FakeDocument:
    time = np.arange(n, dtype=float) / fs
    full_bisection = np.zeros(n, dtype=int)
    full_bisection[::100] = 1
    return _FakeDocument(
        signal_x=np.sin(2.0 * np.pi * 50.0 * time),
        signal_y=np.cos(2.0 * np.pi * 50.0 * time),
        signal_z=None,
        fs=fs,
        rpm=600.0,
        total_duration_s=float(n / fs),
        batch_ranges=[(0, n // 2), (n // 2, n)],
        batch_plan={"full_bisection": full_bisection},
        engagement_labels=np.zeros(n, dtype=int),
        engagement_confidence=np.ones(n, dtype=float),
        stability_labels=np.zeros(n, dtype=int),
        stability_confidence=np.ones(n, dtype=float),
    )


def _tab_labels(window: PyQtLabelingMainWindow) -> list[str]:
    return [window.tabs.tabText(index) for index in range(window.tabs.count())]


def test_signal_pipeline_page_runs_with_fake_document() -> None:
    _app()
    page = SignalPipelinePage()
    document = _fake_document()

    page.set_document(document)
    page.set_selection((100, 900), emit_signal=False)

    assert page.get_selection() == (100, 900)
    assert len(page._slots) == 2
    assert page._slots[0]["overview_plot"]._label_context_menu_enabled is False
    page.close()


def test_signal_pipeline_hidden_document_update_defers_preview(monkeypatch) -> None:
    _app()
    page = SignalPipelinePage()
    refreshes = []
    monkeypatch.setattr(page, "_refresh_preview", lambda: refreshes.append(True))

    page.set_document(_fake_document(), refresh_view=False)

    assert refreshes == []
    page.set_selection((100, 900), emit_signal=False)
    assert refreshes == [True]
    page.close()


def test_signal_pipeline_filter_nodes_are_named_by_domain() -> None:
    _app()
    page = SignalPipelinePage()

    filter_titles = [
        page._node_title(index, "filter")
        for index, step in enumerate(page._spec)
        if str(step.get("op", "")).lower() == "filter"
    ]

    assert filter_titles == [
        "Acceleration filter",
        "Velocity filter",
        "Position filter",
    ]
    page.close()


def test_signal_pipeline_parameter_defaults_are_added_when_methods_change() -> None:
    _app()
    page = SignalPipelinePage()
    first_detrend = next(
        index for index, step in enumerate(page._spec)
        if str(step.get("op", "")).lower() == "detrend"
    )
    first_integrate = next(
        index for index, step in enumerate(page._spec)
        if str(step.get("op", "")).lower() == "integrate"
    )

    page._on_detrend_type_changed(first_detrend, "moving_average")
    assert page._spec[first_detrend]["params"]["type"] == "moving_average"
    assert page._spec[first_detrend]["params"]["window_s"] == 0.1

    page._on_integrate_method_changed(first_integrate, "frequency")
    assert page._spec[first_integrate]["params"]["method"] == "frequency"
    assert page._spec[first_integrate]["params"]["cutoff_hz"] == 0.0

    page._on_integrate_method_changed(first_integrate, "leaky")
    assert page._spec[first_integrate]["params"]["method"] == "leaky"
    assert page._spec[first_integrate]["params"]["tau_s"] == 1.0
    page.close()


def test_signal_pipeline_home_shortcut_action_resets_views() -> None:
    _app()
    page = SignalPipelinePage()
    messages: list[str] = []
    page.statusMessage.connect(messages.append)

    page._home_view()

    assert messages[-1] == "Signal Pipeline views reset."
    page.close()


def test_signal_pipeline_trace_stops_at_requested_domain() -> None:
    _app()
    page = SignalPipelinePage()
    page.set_document(_fake_document())
    page.set_selection((100, 900), emit_signal=False)
    page._spec = [
        {"op": "detrend", "params": {"type": "constant"}},
        {"op": "integrate", "params": {"method": "trapezoidal"}},
        {"op": "detrend", "params": {"type": "linear"}},
        {"op": "integrate", "params": {"method": "trapezoidal"}},
        {"op": "filter", "params": {"btype": "bandpass", "cutoff_hz": 500.0, "cutoff_hi_hz": 50.0}},
    ]

    velocity = page._axis_data("x", page.document.fs, "velocity", {})
    position = page._axis_data("x", page.document.fs, "position", {})

    assert velocity is not None
    assert velocity.error is None
    assert velocity.series is not None
    assert position is not None
    assert "band-pass" in str(position.error)
    page.close()


def test_signal_pipeline_orbit_requires_position_domain() -> None:
    _app()
    page = SignalPipelinePage()
    page.set_document(_fake_document())
    page.set_selection((100, 900), emit_signal=False)
    page._spec = [
        {"op": "detrend", "params": {"type": "constant"}},
        {"op": "integrate", "params": {"method": "trapezoidal"}},
    ]

    orbit_plot = page._slots[1]["orbit_plot"]
    page._render_orbit(orbit_plot)

    assert "needs two enabled integrations" in orbit_plot.plot_2d.plotItem.titleLabel.text
    page.close()


def test_signal_pipeline_tab_is_created_lazily(tmp_path: Path, monkeypatch) -> None:
    app = _app()
    monkeypatch.setenv("LABEL_TOOL_DEVELOPER_MODE", "0")
    data_dir = tmp_path / "measurement_data"
    machine_dir = data_dir / "Default" / "TestMachine"
    machine_dir.mkdir(parents=True)
    (machine_dir / "placeholder.mat").write_bytes(b"")

    window = PyQtLabelingMainWindow(str(data_dir))
    app.processEvents()

    assert window.signal_pipeline_page is None
    assert "Signal Pipeline" not in _tab_labels(window)

    monkeypatch.setenv("LABEL_TOOL_DEVELOPER_MODE", "1")
    window._sync_signal_pipeline_tab()
    app.processEvents()

    assert window.signal_pipeline_page is not None
    assert "Signal Pipeline" in _tab_labels(window)

    monkeypatch.setenv("LABEL_TOOL_DEVELOPER_MODE", "0")
    window._sync_signal_pipeline_tab()
    app.processEvents()

    assert window.signal_pipeline_page is None
    assert "Signal Pipeline" not in _tab_labels(window)
    window.close()
