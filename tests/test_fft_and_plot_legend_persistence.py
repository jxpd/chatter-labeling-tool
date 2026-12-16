# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Tests for FFT zoom persistence and per-plot legend visibility settings."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

PROJECT_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from PySide6 import QtWidgets

from labeling_tool import runtime_config
from labeling_tool.ui.widgets import fft_widget as fft_widget_module
from labeling_tool.ui.widgets.fft_widget import FFTWidget
from labeling_tool.ui.widgets.orbit_widget import _Orbit3DLegendWidget
from labeling_tool.ui.widgets.tracking_plot_widget import TrackingPlotWidget


class _FFTDocument:
    def __init__(self, *, fs: float, signal: np.ndarray):
        self.fs = float(fs)
        self.signal_x = np.asarray(signal, dtype=float)
        self.signal_y = None
        self.signal_z = None
        self.rpm = 3000.0
        self.num_teeth = 4
        self.tooth_frequency_profile = None
        self.batch_plan = {}
        self.metadata = {"machine": "Unknown"}

    def get_axis_signal(self, axis: str):
        return self.signal_x if str(axis).lower() == "x" else None


def _app() -> QtWidgets.QApplication:
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _fft_document(*, phase: float = 0.0) -> _FFTDocument:
    fs = 4096.0
    t = np.arange(0, 0.5, 1.0 / fs)
    signal = np.sin(2.0 * np.pi * 120.0 * t + phase) + 0.25 * np.sin(2.0 * np.pi * 460.0 * t)
    return _FFTDocument(fs=fs, signal=signal)


def test_fft_can_preserve_frequency_range_between_updates() -> None:
    app = _app()
    widget = FFTWidget()
    widget.resize(900, 360)

    first_doc = _fft_document()
    widget.update_plot(
        first_doc,
        "x",
        (0, len(first_doc.signal_x)),
        fft_domain="acceleration",
        fft_scale="linear",
    )
    widget.setXRange(100.0, 500.0, padding=0.0)

    next_doc = _fft_document(phase=0.25)
    widget.update_plot(
        next_doc,
        "x",
        (0, len(next_doc.signal_x)),
        fft_domain="acceleration",
        fft_scale="linear",
        preserve_x_range=True,
    )
    app.processEvents()

    x_range = widget.viewRange()[0]
    assert np.allclose(x_range, [100.0, 500.0], atol=1.0)

    widget.update_plot(
        next_doc,
        "x",
        (0, len(next_doc.signal_x)),
        fft_domain="acceleration",
        fft_scale="linear",
        preserve_x_range=False,
    )
    reset_x_range = widget.viewRange()[0]
    assert reset_x_range[0] <= 1.0
    assert reset_x_range[1] > 1500.0

    widget.close()


def test_fft_preserves_overscrolled_frequency_range_between_updates() -> None:
    app = _app()
    widget = FFTWidget()
    widget.resize(900, 360)

    first_doc = _fft_document()
    widget.update_plot(
        first_doc,
        "x",
        (0, len(first_doc.signal_x)),
        fft_domain="acceleration",
        fft_scale="linear",
    )
    assert widget._default_x_range is not None
    assert widget._default_x_range[1] < 3_000.0
    widget.setXRange(2_500.0, 3_000.0, padding=0.0)
    app.processEvents()
    expected_x_range = widget.viewRange()[0]

    next_doc = _fft_document(phase=0.25)
    widget.update_plot(
        next_doc,
        "x",
        (0, len(next_doc.signal_x)),
        fft_domain="acceleration",
        fft_scale="linear",
        preserve_x_range=True,
    )
    app.processEvents()

    x_range = widget.viewRange()[0]
    assert np.allclose(x_range, expected_x_range, atol=1.0)

    widget.close()


def test_fft_default_range_reaches_near_default_nyquist() -> None:
    _app()
    fs = 5120.0
    t = np.arange(0, 0.25, 1.0 / fs)
    signal = np.sin(2.0 * np.pi * 120.0 * t)
    document = _FFTDocument(fs=fs, signal=signal)

    widget = FFTWidget()
    widget.update_plot(
        document,
        "x",
        (0, len(document.signal_x)),
        fft_domain="acceleration",
        fft_scale="linear",
    )

    assert widget._default_x_range is not None
    assert widget._default_x_range[1] == fs / 2.0
    widget.close()


def test_fft_defaults_to_nyquist_for_high_sample_rate_files(monkeypatch) -> None:
    _app()
    captured_max_freqs: list[float] = []
    monkeypatch.setattr(fft_widget_module, "is_machine_frf_guides_enabled", lambda: False)
    monkeypatch.setattr(
        fft_widget_module,
        "build_frequency_axis_guides",
        lambda *_args, **kwargs: captured_max_freqs.append(float(kwargs["max_freq"]))
        or {"groups": []},
    )
    fs = 51200.0
    t = np.arange(0, 0.12, 1.0 / fs)
    signal = np.sin(2.0 * np.pi * 1200.0 * t)
    document = _FFTDocument(fs=fs, signal=signal)

    widget = FFTWidget()
    widget.update_plot(
        document,
        "x",
        (0, len(document.signal_x)),
        fft_domain="acceleration",
        fft_scale="linear",
    )

    assert widget.frequency_limit_hz() is None
    assert widget._display_max_frequency_hz() == fs / 2.0
    assert widget._default_x_range == (0.0, fs / 2.0)
    assert captured_max_freqs[-1] == fs / 2.0
    widget.close()


def test_fft_frequency_limit_presets_change_default_range_and_guides(monkeypatch) -> None:
    _app()
    captured_max_freqs: list[float] = []
    monkeypatch.setattr(fft_widget_module, "is_machine_frf_guides_enabled", lambda: False)
    monkeypatch.setattr(
        fft_widget_module,
        "build_frequency_axis_guides",
        lambda *_args, **kwargs: captured_max_freqs.append(float(kwargs["max_freq"]))
        or {"groups": []},
    )
    fs = 51200.0
    t = np.arange(0, 0.12, 1.0 / fs)
    signal = np.sin(2.0 * np.pi * 1200.0 * t)
    document = _FFTDocument(fs=fs, signal=signal)

    widget = FFTWidget()
    widget.update_plot(
        document,
        "x",
        (0, len(document.signal_x)),
        fft_domain="acceleration",
        fft_scale="linear",
    )

    widget._set_frequency_limit_hz(5000.0)

    assert widget.frequency_limit_hz() == 5000.0
    assert widget._display_max_frequency_hz() == 5000.0
    assert widget._default_x_range == (0.0, 5000.0)
    assert captured_max_freqs[-1] == 5000.0

    widget._set_frequency_limit_hz(None)

    assert widget.frequency_limit_hz() is None
    assert widget._default_x_range == (0.0, fs / 2.0)
    assert captured_max_freqs[-1] == fs / 2.0
    widget.close()


def test_fft_frequency_limit_context_menu_exposes_presets() -> None:
    _app()
    fs = 51200.0
    t = np.arange(0, 0.12, 1.0 / fs)
    signal = np.sin(2.0 * np.pi * 1200.0 * t)
    document = _FFTDocument(fs=fs, signal=signal)

    widget = FFTWidget()
    widget.update_plot(
        document,
        "x",
        (0, len(document.signal_x)),
        fft_domain="acceleration",
        fft_scale="linear",
    )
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


def test_fft_widget_skips_frf_when_guides_disabled(monkeypatch) -> None:
    _app()
    monkeypatch.setattr(fft_widget_module, "is_machine_frf_guides_enabled", lambda: False)
    monkeypatch.setattr(
        fft_widget_module,
        "get_frf_frequencies",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("FRF should not load")),
    )

    widget = FFTWidget()
    document = _fft_document()
    widget.update_plot(
        document,
        "x",
        (0, len(document.signal_x)),
        fft_domain="acceleration",
        fft_scale="linear",
    )

    labels = {entry.get("label") for entry in widget._legend_entries}
    title = widget.plotItem.titleLabel.text
    assert "FRF" not in labels
    assert "res. 2 Hz" in title
    assert "dt" not in title
    widget.close()


def test_fft_widget_can_render_order_fft_with_compact_guides(monkeypatch) -> None:
    _app()
    fs = 5120.0
    rpm = 3000.0
    rotation_hz = rpm / 60.0
    t = np.arange(0, 0.5, 1.0 / fs)
    revolutions = t * rotation_hz
    signal = np.sin(2.0 * np.pi * 8.0 * revolutions)
    document = _FFTDocument(fs=fs, signal=signal)
    document.rpm = rpm
    document.num_teeth = 4
    document.batch_plan = {
        "wrapped_angles": np.mod(revolutions * 360.0, 360.0),
        "source": "encoder",
    }

    widget = FFTWidget()
    widget.update_plot(
        document,
        "x",
        (0, len(document.signal_x)),
        fft_domain="acceleration",
        fft_scale="linear",
        plot_mode="order",
    )

    title = widget.plotItem.titleLabel.text
    labels = {entry.get("label") for entry in widget._legend_entries}
    assert "Order FFT X" in title
    assert "encoder" in title
    assert {"Signal", "f_rot", "xf_rot", "fz", "xfz"}.issubset(labels)
    assert widget._default_x_range is not None
    assert widget._default_x_range[1] > 40.0

    menu = QtWidgets.QMenu()
    widget._add_frequency_limit_context_menu(menu)
    assert menu.actions() == []
    widget.close()


def test_fft_widget_restores_frequency_axis_after_order_mode_and_document_reload(
    monkeypatch,
) -> None:
    _app()
    monkeypatch.setattr(fft_widget_module, "is_machine_frf_guides_enabled", lambda: False)
    document = _fft_document()
    widget = FFTWidget()

    widget.update_plot(
        document,
        "x",
        (0, len(document.signal_x)),
        fft_domain="acceleration",
        fft_scale="linear",
        plot_mode="order",
    )
    order_axis = widget.plotItem.getAxis("bottom")
    assert order_axis.labelText == "Order"
    assert order_axis.labelUnits == ""

    reopened_document = _fft_document(phase=0.25)
    widget.update_plot(
        reopened_document,
        "x",
        (0, len(reopened_document.signal_x)),
        fft_domain="acceleration",
        fft_scale="linear",
        plot_mode="fft",
    )

    frequency_axis = widget.plotItem.getAxis("bottom")
    assert frequency_axis.labelText == "Frequency"
    assert frequency_axis.labelUnits == "Hz"
    assert widget._plot_mode == "fft"
    assert widget._coord_formatter(12.34, 0.5) == "f=12.3Hz, A=0.5"
    assert "FFT X" in widget.plotItem.titleLabel.text
    widget.close()


def test_plot_legend_visibility_is_persisted_per_plot(tmp_path: Path, monkeypatch) -> None:
    _app()
    monkeypatch.setattr(runtime_config, "RUNTIME_CONFIG_PATH", tmp_path / "runtime_settings.json")
    monkeypatch.setattr(runtime_config, "_RUNTIME_CONFIG", {})

    first = TrackingPlotWidget()
    first.setObjectName("test_legend_plot")
    first.set_legend_config_key("test_legend_plot")
    first.set_overlay_legend(
        [
            {
                "label": "Signal",
                "color": "#123456",
                "checked": True,
                "callback": lambda _visible: None,
            }
        ]
    )
    first.set_legend_enabled(False)

    persisted = json.loads((tmp_path / "runtime_settings.json").read_text(encoding="utf-8"))
    assert persisted["plot_legend_visibility"]["test_legend_plot"] is False

    second = TrackingPlotWidget()
    second.setObjectName("test_legend_plot")
    second.set_legend_config_key("test_legend_plot")
    second.set_overlay_legend(
        [
            {
                "label": "Signal",
                "color": "#123456",
                "checked": True,
                "callback": lambda _visible: None,
            }
        ]
    )

    assert second._legend_enabled is False
    assert second._legend_panel.isHidden()

    first.close()
    second.close()


def test_plot_legend_entry_selection_can_persist_and_reset(tmp_path: Path, monkeypatch) -> None:
    _app()
    monkeypatch.setattr(runtime_config, "RUNTIME_CONFIG_PATH", tmp_path / "runtime_settings.json")
    monkeypatch.setattr(runtime_config, "_RUNTIME_CONFIG", {})
    runtime_config.set_plot_legend_selection_persistence_enabled(True)

    first = TrackingPlotWidget()
    first.set_legend_config_key("test_legend_plot")
    first.set_overlay_legend(
        [
            {
                "label": "Signal",
                "state_key": "signal",
                "checked": True,
                "callback": lambda _visible: None,
            }
        ]
    )
    first_toggle = first._legend_entries_widget.findChild(QtWidgets.QCheckBox)
    assert first_toggle is not None
    first_toggle.setChecked(False)

    persisted = json.loads((tmp_path / "runtime_settings.json").read_text(encoding="utf-8"))
    assert persisted["plot_legend_selections"]["test_legend_plot"]["signal"] is False

    applied: list[bool] = []
    second = TrackingPlotWidget()
    second.set_legend_config_key("test_legend_plot")
    second.set_overlay_legend(
        [
            {
                "label": "Signal",
                "state_key": "signal",
                "checked": True,
                "callback": applied.append,
            }
        ]
    )

    assert applied[-1] is False
    assert second._legend_checked_state["signal"] is False

    runtime_config.reset_plot_legend_selections()
    second.restore_overlay_legend_defaults()

    assert applied[-1] is True
    assert second._legend_checked_state["signal"] is True
    first.close()
    second.close()


def test_plot_legend_entry_selection_is_session_only_when_persistence_is_disabled(
    tmp_path: Path,
    monkeypatch,
) -> None:
    _app()
    monkeypatch.setattr(runtime_config, "RUNTIME_CONFIG_PATH", tmp_path / "runtime_settings.json")
    monkeypatch.setattr(runtime_config, "_RUNTIME_CONFIG", {})

    first = TrackingPlotWidget()
    first.set_legend_config_key("test_legend_plot")
    first.set_overlay_legend(
        [{"label": "Signal", "checked": True, "callback": lambda _visible: None}]
    )
    first_toggle = first._legend_entries_widget.findChild(QtWidgets.QCheckBox)
    assert first_toggle is not None
    first_toggle.setChecked(False)

    applied: list[bool] = []
    second = TrackingPlotWidget()
    second.set_legend_config_key("test_legend_plot")
    second.set_overlay_legend(
        [{"label": "Signal", "checked": True, "callback": applied.append}]
    )

    assert applied[-1] is True
    assert runtime_config.get_plot_legend_selections("test_legend_plot") == {}
    first.close()
    second.close()


def test_orbit_3d_legend_uses_the_same_selection_persistence(tmp_path: Path, monkeypatch) -> None:
    _app()
    monkeypatch.setattr(runtime_config, "RUNTIME_CONFIG_PATH", tmp_path / "runtime_settings.json")
    monkeypatch.setattr(runtime_config, "_RUNTIME_CONFIG", {})
    runtime_config.set_plot_legend_selection_persistence_enabled(True)

    first = _Orbit3DLegendWidget()
    first.set_config_key("test_orbit.3d")
    first.set_entries(
        [{"label": "Raw", "checked": True, "callback": lambda _visible: None}]
    )
    first_toggle = first.findChild(QtWidgets.QCheckBox)
    assert first_toggle is not None
    first_toggle.setChecked(False)

    applied: list[bool] = []
    second = _Orbit3DLegendWidget()
    second.set_config_key("test_orbit.3d")
    second.set_entries(
        [{"label": "Raw", "checked": True, "callback": applied.append}]
    )

    assert applied[-1] is False
    first.close()
    second.close()
