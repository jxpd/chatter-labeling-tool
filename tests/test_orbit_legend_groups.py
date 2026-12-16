# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Orbit legend grouping tests."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

PROJECT_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from PySide6 import QtWidgets

from labeling_tool.ui.widgets.orbit_widget import (
    OrbitWidget,
    _average_orbit_trajectory,
    _orbit_revolution_ranges_for_render,
    _should_apply_periodic_regression,
)


class DummyItem:
    def __init__(self):
        self.visible = True

    def setVisible(self, visible: bool) -> None:  # noqa: N802
        self.visible = bool(visible)


def _state(index: int) -> dict[str, object]:
    return {
        "index": index,
        "item": DummyItem(),
        "color": f"#{index:06x}",
        "line_visibility": {"value": True},
        "start_marker": DummyItem(),
        "end_marker": DummyItem(),
        "selection_start": None,
        "selection_end": None,
    }


class _OrbitDocument:
    def __init__(self) -> None:
        self.fs = 4096.0
        self.rpm = 960.0
        self.signal_z = None
        t = np.arange(0, 1.0, 1.0 / self.fs)
        self.signal_x = 0.4 * np.sin(2.0 * np.pi * 180.0 * t)
        self.signal_y = 0.3 * np.cos(2.0 * np.pi * 180.0 * t)
        bisection = np.zeros(len(t), dtype=int)
        bisection[::256] = 1
        self.batch_plan = {"full_bisection": bisection}


def _app() -> QtWidgets.QApplication:
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def test_orbit_revolution_legend_toggles_interval_until_next_legend_entry() -> None:
    widget = OrbitWidget.__new__(OrbitWidget)
    states = [_state(index) for index in range(6)]
    legend_entries: list[dict] = []

    widget._append_revolution_group_legend_entries(
        legend_entries,
        label_set={0, 3},
        total_revs=6,
        rendered_states=states,
        start_state={"value": True},
        end_state={"value": True},
        selection_start_state={"value": True},
        selection_end_state={"value": True},
    )

    assert [entry["label"] for entry in legend_entries] == ["rev. 1", "rev. 4"]

    legend_entries[0]["callback"](False)

    assert [state["item"].visible for state in states] == [
        False,
        False,
        False,
        True,
        True,
        True,
    ]
    assert [state["line_visibility"]["value"] for state in states] == [
        False,
        False,
        False,
        True,
        True,
        True,
    ]


def test_orbit_render_prefers_document_batch_revolutions_for_terminal_boundary() -> None:
    local_bisection = np.zeros(1440, dtype=int)
    local_bisection[[0, 360, 720, 1080]] = 1
    resolved_batch_revolutions = [
        (0, 360),
        (360, 720),
        (720, 1080),
        (1080, 1440),
    ]

    ranges = _orbit_revolution_ranges_for_render(
        local_bisection,
        signal_length=len(local_bisection),
        min_segment_len=10,
        resolved_rev_ranges=resolved_batch_revolutions,
    )

    assert ranges == resolved_batch_revolutions


def test_periodic_regression_uses_encoder_bisection_without_nominal_rpm() -> None:
    bisection = np.zeros(1440, dtype=int)
    bisection[[0, 360, 720, 1080]] = 1

    assert _should_apply_periodic_regression(True, bisection) is True


def test_average_orbit_trajectory_supports_3d_components() -> None:
    result = _average_orbit_trajectory(
        [
            np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0]),
            np.array([2.0, 3.0, 4.0, 5.0, 6.0, 7.0]),
        ],
        [
            np.array([10.0, 11.0, 12.0, 13.0, 14.0, 15.0]),
            np.array([20.0, 21.0, 22.0, 23.0, 24.0, 25.0]),
        ],
        [
            np.array([100.0, 101.0, 102.0, 103.0, 104.0, 105.0]),
            np.array([200.0, 201.0, 202.0, 203.0, 204.0, 205.0]),
        ],
    )

    assert result is not None
    avg_x, avg_y, avg_z = result
    np.testing.assert_allclose(avg_x, np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]))
    np.testing.assert_allclose(avg_y, np.array([15.0, 16.0, 17.0, 18.0, 19.0, 20.0]))
    np.testing.assert_allclose(avg_z, np.array([150.0, 151.0, 152.0, 153.0, 154.0, 155.0]))


def test_orbit_preserve_view_ignores_loading_placeholder_range() -> None:
    app = _app()
    widget = OrbitWidget()
    widget.resize(640, 640)
    document = _OrbitDocument()
    selection = (0, len(document.signal_x))

    widget.update_plot(document, selection)
    widget.plot_2d.setXRange(-2.0e-7, 2.0e-7, padding=0.0)
    widget.plot_2d.setYRange(-2.0e-7, 2.0e-7, padding=0.0)
    app.processEvents()
    expected_range = widget.plot_2d.viewRange()

    widget.show_deferred_state("Orbit loading")
    np.testing.assert_allclose(widget.plot_2d.viewRange()[0], [0.0, 1.0])

    widget.update_plot(document, selection, preserve_view=True)
    app.processEvents()

    actual_range = widget.plot_2d.viewRange()
    np.testing.assert_allclose(actual_range[0], expected_range[0], rtol=0.0, atol=1.0e-10)
    np.testing.assert_allclose(actual_range[1], expected_range[1], rtol=0.0, atol=1.0e-10)
    widget.close()
