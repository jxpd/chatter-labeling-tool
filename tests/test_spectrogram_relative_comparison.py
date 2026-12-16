# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Relative spectrogram calculation and UI-state tests."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pyqtgraph as pg

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

PROJECT_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from PySide6 import QtCore, QtTest, QtWidgets

from labeling_tool.services.signal_processing_service import (
    build_relative_spectrogram_db,
    symmetric_relative_db_levels,
)
from labeling_tool.ui.widgets.spectrogram_widget import (
    SpectrogramWidget,
)


class _SpectrogramDocument:
    def __init__(self) -> None:
        self.fs = 1000.0
        self.signal_x = np.zeros(4000, dtype=float)
        self.total_duration_s = 4.0
        self.rpm = 3000.0
        self.num_teeth = 4
        self.tooth_frequency_profile = None

    def get_axis_signal(self, axis: str):
        return self.signal_x if str(axis).lower() == "x" else None


def _app() -> QtWidgets.QApplication:
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _widget_with_known_spectrogram() -> tuple[SpectrogramWidget, np.ndarray]:
    absolute_image = np.asarray(
        [
            [5.0, 10.0, 20.0, 30.0],
            [6.0, 12.0, 22.0, 33.0],
            [7.0, 20.0, 14.0, 40.0],
            [8.0, 8.0, 24.0, 50.0],
        ],
        dtype=float,
    )
    document = _SpectrogramDocument()
    widget = SpectrogramWidget()
    widget.set_document(document, refresh=False)
    widget.store_cached_spectrogram(
        "x",
        (
            np.asarray([0.0, 100.0, 200.0, 500.0]),
            np.asarray([0.0, 1.0, 2.0, 3.0]),
            absolute_image.T,
        ),
    )
    widget.refresh()
    return widget, absolute_image


def test_relative_spectrogram_subtracts_median_reference_per_frequency() -> None:
    absolute_image = np.asarray(
        [
            [5.0, 10.0, 20.0, 30.0],
            [6.0, 12.0, 22.0, 33.0],
            [7.0, 20.0, 14.0, 40.0],
            [8.0, 8.0, 24.0, 50.0],
        ]
    )

    result = build_relative_spectrogram_db(
        absolute_image,
        np.asarray([0.0, 1.0, 2.0, 3.0]),
        np.asarray([0.0, 100.0, 200.0, 300.0]),
        reference_time_range_s=(0.0, 1.0),
        compared_frequency_range_hz=(50.0, 250.0),
    )

    assert result is not None
    assert np.isnan(result.image_db[:, 0]).all()
    assert np.isnan(result.image_db[:, 3]).all()
    assert np.allclose(result.reference_spectrum_db[1:3], [11.0, 21.0])
    assert np.allclose(
        result.image_db[:, 1:3],
        [
            [-1.0, -1.0],
            [1.0, 1.0],
            [9.0, -7.0],
            [-3.0, 3.0],
        ],
    )


def test_relative_spectrogram_median_rejects_reference_outlier() -> None:
    result = build_relative_spectrogram_db(
        np.asarray([[0.0], [100.0], [0.0], [5.0]]),
        np.asarray([0.0, 1.0, 2.0, 3.0]),
        np.asarray([100.0]),
        reference_time_range_s=(0.0, 2.0),
    )

    assert result is not None
    assert np.isclose(result.reference_spectrum_db[0], 0.0)
    assert np.allclose(result.image_db[:, 0], [0.0, 100.0, 0.0, 5.0])


def test_relative_spectrogram_color_levels_are_robust_and_symmetric() -> None:
    levels = symmetric_relative_db_levels(
        np.asarray([np.nan, -2.0, 1.0, 100.0]),
        percentile=50.0,
    )

    assert levels == (-2.0, 2.0)


def test_spectrogram_widget_toggles_pre_rendered_relative_image() -> None:
    app = _app()
    widget, absolute_image = _widget_with_known_spectrogram()

    assert widget.set_relative_reference_time_range((0.0, 1.0)) is True
    app.processEvents()

    assert widget.relative_comparison_enabled() is True
    assert np.isfinite(widget._display_image).all()
    assert np.allclose(
        widget._display_image,
        [
            [-0.5, -1.0, -1.0, -1.5],
            [0.5, 1.0, 1.0, 1.5],
            [1.5, 9.0, -7.0, 8.5],
            [2.5, -3.0, 3.0, 18.5],
        ],
    )
    assert "Relative" in widget.plot.plotItem.titleLabel.text
    assert "Δlevel=" in widget._format_coordinate(2.0, 100.0)
    assert np.isclose(widget.color_bar.levels()[0], -widget.color_bar.levels()[1])

    pre_rendered_image = widget._display_image
    widget.set_relative_comparison_enabled(False)
    assert np.allclose(widget._display_image, absolute_image)
    assert "level=" in widget._format_coordinate(2.0, 100.0)
    assert "Δlevel=" not in widget._format_coordinate(2.0, 100.0)

    widget.set_relative_comparison_enabled(True)
    assert widget._display_image is pre_rendered_image
    widget.close()


def test_spectrogram_relative_context_menu_and_clear_reference() -> None:
    _app()
    widget, _absolute_image = _widget_with_known_spectrogram()
    menu = QtWidgets.QMenu()

    widget._add_relative_comparison_context_menu(menu)
    relative_menu = menu.actions()[0].menu()
    assert relative_menu is not None
    labels = [action.text() for action in relative_menu.actions() if action.text()]
    assert labels == [
        "Select Reference Time Range ...",
        "Show Relative ΔdB",
        "Clear Reference",
    ]

    widget.set_relative_reference_time_range((0.0, 1.0))
    widget.clear_relative_reference()

    assert widget.relative_reference_time_range_s() is None
    assert widget.relative_comparison_enabled() is False
    assert widget._relative_reference_item is None
    widget.close()


def test_spectrogram_reference_mode_accepts_a_mouse_drag() -> None:
    app = _app()
    widget, _absolute_image = _widget_with_known_spectrogram()
    widget.resize(900, 360)
    widget.show()
    for _ in range(4):
        app.processEvents()

    view_box = widget.plot.plotItem.vb
    start_position = widget.plot.mapFromScene(
        view_box.mapViewToScene(pg.Point(0.2, 50.0))
    )
    end_position = widget.plot.mapFromScene(
        view_box.mapViewToScene(pg.Point(1.0, 50.0))
    )
    widget.start_relative_reference_selection()

    QtTest.QTest.mousePress(
        widget.plot.viewport(),
        QtCore.Qt.LeftButton,
        QtCore.Qt.NoModifier,
        start_position,
    )
    QtTest.QTest.mouseMove(widget.plot.viewport(), end_position, delay=10)
    QtTest.QTest.mouseRelease(
        widget.plot.viewport(),
        QtCore.Qt.LeftButton,
        QtCore.Qt.NoModifier,
        end_position,
    )
    app.processEvents()

    time_range_s = widget.relative_reference_time_range_s()
    assert time_range_s is not None
    assert np.allclose(time_range_s, [0.2, 1.0], atol=0.02)
    assert widget.relative_comparison_enabled() is True
    assert widget._relative_selection_active is False
    widget.close()
