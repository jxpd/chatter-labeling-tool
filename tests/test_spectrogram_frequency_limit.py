# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Spectrogram frequency-limit UI behavior tests."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

PROJECT_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from PySide6 import QtCore, QtWidgets

from labeling_tool.ui.widgets.overview_plot import (
    OverviewPlotWidget,
)
from labeling_tool.ui.widgets.plot_utils import (
    pyqtgraph_data_x_to_viewport_x,
)
from labeling_tool.ui.widgets.spectrogram_widget import (
    SpectrogramWidget,
)


class _SpectrogramDocument:
    """Small document stand-in with the fields used by ``SpectrogramWidget``."""

    def __init__(self, *, fs: float, signal: np.ndarray):
        self.fs = float(fs)
        self.signal_x = np.asarray(signal, dtype=float)
        self.total_duration_s = float(self.signal_x.size) / self.fs
        self.rpm = 3000.0
        self.num_teeth = 4
        self.tooth_frequency_profile = None

    def get_axis_signal(self, axis: str):
        return self.signal_x if str(axis).lower() == "x" else None


def _app() -> QtWidgets.QApplication:
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _view_y_max(widget: SpectrogramWidget) -> float:
    return float(widget.plot.viewRange()[1][1])


def test_spectrogram_defaults_to_nyquist_frequency_limit() -> None:
    app = _app()
    fs = 51200.0
    t = np.arange(0, 0.12, 1.0 / fs)
    signal = np.sin(2.0 * np.pi * 1200.0 * t)

    widget = SpectrogramWidget()
    widget.resize(900, 360)
    widget.set_document(_SpectrogramDocument(fs=fs, signal=signal))
    app.processEvents()

    assert widget.frequency_limit_hz() is None
    assert widget._display_max_frequency_hz() == fs / 2.0
    assert np.isclose(_view_y_max(widget), fs / 2.0)
    title = widget.plot.plotItem.titleLabel.text
    assert "res. 25 Hz" in title
    assert "win 40 ms" in title
    assert "step 10 ms" in title

    widget.close()


def test_spectrogram_frequency_limit_presets_change_rendered_band() -> None:
    app = _app()
    fs = 51200.0
    t = np.arange(0, 0.12, 1.0 / fs)
    signal = np.sin(2.0 * np.pi * 1200.0 * t)

    widget = SpectrogramWidget()
    widget.resize(900, 360)
    widget.set_document(_SpectrogramDocument(fs=fs, signal=signal))

    widget._set_frequency_limit_hz(5000.0)
    app.processEvents()

    assert widget.frequency_limit_hz() == 5000.0
    assert widget._display_max_frequency_hz() == 5000.0
    assert np.isclose(_view_y_max(widget), 5000.0)

    widget._set_frequency_limit_hz(None)
    app.processEvents()

    assert widget.frequency_limit_hz() is None
    assert np.isclose(_view_y_max(widget), fs / 2.0)

    widget.close()


def test_spectrogram_selection_update_keeps_existing_image(monkeypatch) -> None:
    app = _app()
    fs = 51200.0
    t = np.arange(0, 0.12, 1.0 / fs)
    signal = np.sin(2.0 * np.pi * 1200.0 * t)

    widget = SpectrogramWidget()
    widget.resize(900, 360)
    widget.set_document(_SpectrogramDocument(fs=fs, signal=signal))
    app.processEvents()

    clear_calls = []
    original_clear = widget.plot.clear_plot

    def counted_clear_plot(*args, **kwargs):
        clear_calls.append(True)
        return original_clear(*args, **kwargs)

    monkeypatch.setattr(widget.plot, "clear_plot", counted_clear_plot)

    widget.set_selection((100, 900), focus_selection=True)
    app.processEvents()

    assert clear_calls == []
    assert widget._image_ready is True
    widget.close()


def test_spectrogram_viewport_can_align_to_overview_data_bounds() -> None:
    app = _app()
    fs = 51200.0
    t = np.arange(0, 0.12, 1.0 / fs)
    signal = np.sin(2.0 * np.pi * 1200.0 * t)
    document = _SpectrogramDocument(fs=fs, signal=signal)

    container = QtWidgets.QWidget()
    layout = QtWidgets.QVBoxLayout(container)
    layout.setContentsMargins(0, 0, 0, 0)
    overview = OverviewPlotWidget()
    overview.set_view_range(0.0, document.total_duration_s)
    spectrogram = SpectrogramWidget()
    spectrogram.set_document(document)
    spectrogram.set_time_view_range(0.0, document.total_duration_s)
    layout.addWidget(overview)
    layout.addWidget(spectrogram)
    container.resize(960, 560)
    container.show()
    for _ in range(6):
        app.processEvents()

    spectrogram_bounds = spectrogram.data_viewport_x_bounds()
    assert spectrogram_bounds is not None
    overview.set_data_viewport_right_spacer(
        max(0, int(spectrogram.plot.width()) - int(spectrogram_bounds[1]))
    )
    for _ in range(4):
        app.processEvents()

    overview_bounds = overview.data_viewport_x_bounds()
    assert overview_bounds is not None
    spectrogram.set_plot_viewport_x_bounds(*overview_bounds)
    for _ in range(8):
        app.processEvents()

    spectrogram_bounds = spectrogram.data_viewport_x_bounds()
    assert spectrogram_bounds is not None
    assert abs((spectrogram_bounds[1] - spectrogram_bounds[0]) - (overview_bounds[1] - overview_bounds[0])) <= 1
    for time_s in np.linspace(0.0, document.total_duration_s, 4):
        overview_x = overview.data_x_to_viewport_x(float(time_s))
        spectrogram_x = pyqtgraph_data_x_to_viewport_x(spectrogram.plot, float(time_s))
        assert overview_x is not None
        assert spectrogram_x is not None
        assert abs(spectrogram_x - overview_x) <= 1
    container.close()


def test_spectrogram_time_view_range_noops_when_already_current(monkeypatch) -> None:
    _app()
    fs = 51200.0
    t = np.arange(0, 0.12, 1.0 / fs)
    signal = np.sin(2.0 * np.pi * 1200.0 * t)
    widget = SpectrogramWidget()
    widget.set_document(_SpectrogramDocument(fs=fs, signal=signal))
    widget.set_time_view_range(0.0, 0.05)
    guide_draws: list[tuple[float, float]] = []
    overlay_syncs: list[bool] = []
    monkeypatch.setattr(
        widget,
        "_draw_frequency_guides",
        lambda start_s, end_s: guide_draws.append((float(start_s), float(end_s))),
    )
    monkeypatch.setattr(widget, "_sync_selection_overlay", lambda: overlay_syncs.append(True))

    widget.set_time_view_range(0.0, 0.05)

    assert guide_draws == []
    assert overlay_syncs == []
    widget.close()


def test_spectrogram_restores_last_real_view_after_deferred_placeholder() -> None:
    app = _app()
    fs = 51200.0
    t = np.arange(0, 0.12, 1.0 / fs)
    signal = np.sin(2.0 * np.pi * 1200.0 * t)
    widget = SpectrogramWidget()
    widget.set_document(_SpectrogramDocument(fs=fs, signal=signal))
    widget.plot.setXRange(0.02, 0.08, padding=0.0)
    widget.plot.setYRange(500.0, 5000.0, padding=0.0)
    app.processEvents()

    widget.show_deferred_state()
    widget.refresh(preserve_x_range=True, preserve_y_range=True)
    app.processEvents()

    x_range, y_range = widget.plot.viewRange()
    assert np.allclose(x_range, [0.02, 0.08])
    assert np.allclose(y_range, [500.0, 5000.0])
    widget.close()


def test_spectrogram_missing_preserved_view_falls_back_to_complete_recording() -> None:
    app = _app()
    fs = 51200.0
    t = np.arange(0, 0.12, 1.0 / fs)
    signal = np.sin(2.0 * np.pi * 1200.0 * t)
    document = _SpectrogramDocument(fs=fs, signal=signal)
    widget = SpectrogramWidget()
    widget.set_document(document)

    widget.show_deferred_state()
    widget._last_valid_view_range = None
    widget.refresh(preserve_x_range=True, preserve_y_range=True)
    app.processEvents()

    x_range, y_range = widget.plot.viewRange()
    assert np.allclose(x_range, [0.0, document.total_duration_s])
    assert np.allclose(y_range, [0.0, fs / 2.0])
    widget.close()


def test_spectrogram_ignores_stale_right_bound_instead_of_collapsing_plot() -> None:
    app = _app()
    fs = 51200.0
    t = np.arange(0, 0.12, 1.0 / fs)
    signal = np.sin(2.0 * np.pi * 1200.0 * t)
    widget = SpectrogramWidget()
    widget.resize(1200, 420)
    widget.set_document(_SpectrogramDocument(fs=fs, signal=signal))
    widget.show()
    for _ in range(6):
        app.processEvents()

    natural_bounds = widget.data_viewport_x_bounds()
    assert natural_bounds is not None
    natural_width = natural_bounds[1] - natural_bounds[0]
    stale_right = natural_bounds[0] + natural_width // 2

    widget.set_plot_viewport_x_bounds(natural_bounds[0], stale_right)
    for _ in range(8):
        app.processEvents()

    resulting_bounds = widget.data_viewport_x_bounds()
    assert resulting_bounds is not None
    assert resulting_bounds[1] - resulting_bounds[0] >= natural_width - 2
    assert widget._right_axis_width == 0
    assert int(round(widget.plot.getAxis("right").width())) == 0
    widget.close()


def test_spectrogram_keeps_overscrolled_time_range_without_stretching_image() -> None:
    app = _app()
    fs = 51200.0
    t = np.arange(0, 0.12, 1.0 / fs)
    signal = np.sin(2.0 * np.pi * 1200.0 * t)
    document = _SpectrogramDocument(fs=fs, signal=signal)
    widget = SpectrogramWidget()
    widget.resize(900, 360)
    widget.set_document(document)
    widget.show()
    app.processEvents()
    image_rect_before = QtCore.QRectF(widget.image_item.boundingRect())

    start_s = -0.5 * document.total_duration_s
    end_s = 1.5 * document.total_duration_s
    widget.set_time_view_range(start_s, end_s)
    app.processEvents()

    x_range = widget.plot.viewRange()[0]
    image_rect_after = widget.image_item.boundingRect()
    assert np.allclose(x_range, [start_s, end_s])
    assert image_rect_after == image_rect_before

    viewport_bounds = widget.data_viewport_x_bounds()
    data_left = pyqtgraph_data_x_to_viewport_x(widget.plot, 0.0)
    data_right = pyqtgraph_data_x_to_viewport_x(widget.plot, document.total_duration_s)
    assert viewport_bounds is not None
    assert data_left is not None
    assert data_right is not None
    viewport_width = viewport_bounds[1] - viewport_bounds[0]
    data_width = data_right - data_left
    assert abs(data_width - 0.5 * viewport_width) <= 2.0
    widget.close()


def test_spectrogram_frequency_limit_context_menu_exposes_presets() -> None:
    app = _app()
    _ = app
    fs = 51200.0
    t = np.arange(0, 0.12, 1.0 / fs)
    signal = np.sin(2.0 * np.pi * 1200.0 * t)

    widget = SpectrogramWidget()
    widget.set_document(_SpectrogramDocument(fs=fs, signal=signal))
    menu = QtWidgets.QMenu()
    widget._add_frequency_limit_context_menu(menu)

    frequency_menu = menu.actions()[0].menu()
    assert frequency_menu is not None
    labels = [action.text() for action in frequency_menu.actions() if action.text()]

    assert labels[0] == "Nyquist (25.6 kHz)"
    assert "2.5 kHz" in labels
    assert "5 kHz" in labels
    assert "25 kHz" in labels
    assert "Custom ..." in labels

    widget.close()


def test_spectrogram_fixed_db_color_scale_applies_shared_levels() -> None:
    app = _app()
    fs = 51200.0
    t = np.arange(0, 0.12, 1.0 / fs)
    signal = np.sin(2.0 * np.pi * 1200.0 * t)

    widget = SpectrogramWidget()
    widget.set_document(_SpectrogramDocument(fs=fs, signal=signal))
    widget.set_fixed_db_levels(-80.0, 0.0, persist=False)
    app.processEvents()

    assert widget.color_scale_mode() == "fixed_db"
    assert widget.fixed_db_levels() == (-80.0, 0.0)
    assert tuple(float(value) for value in widget.color_bar.levels()) == (-80.0, 0.0)

    widget.set_color_scale_mode("auto", persist=False)
    app.processEvents()

    assert widget.color_scale_mode() == "auto"
    assert tuple(float(value) for value in widget.color_bar.levels()) == widget._current_auto_levels
    widget.close()


def test_spectrogram_hover_formatter_reports_nearest_db_level() -> None:
    app = _app()
    fs = 51200.0
    t = np.arange(0, 0.12, 1.0 / fs)
    signal = np.sin(2.0 * np.pi * 1200.0 * t)

    widget = SpectrogramWidget()
    widget.set_document(_SpectrogramDocument(fs=fs, signal=signal))
    app.processEvents()

    time_s = float(widget._display_times_s[0])
    frequency_hz = float(widget._display_freqs_hz[0])
    expected = float(widget._display_image[0, 0])

    assert np.isclose(widget.spectrogram_level_at(time_s, frequency_hz), expected)
    formatted = widget._format_coordinate(time_s, frequency_hz)
    assert "level=" in formatted
    assert formatted.endswith("dB")
    widget.close()
