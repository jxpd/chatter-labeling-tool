# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Figure-data export from plots.

What becomes of the exported file -- the report style, the plot types, the
rendering window -- is tested next to the renderer, in its own repository
(the external figure-rendering project).
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

PROJECT_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from PySide6 import QtWidgets  # noqa: E402

from labeling_tool import runtime_config  # noqa: E402
from labeling_tool.ui.widgets.tracking_plot_widget import TrackingPlotWidget  # noqa: E402


def _app() -> QtWidgets.QApplication:
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _plot_with_two_series() -> TrackingPlotWidget:
    _app()
    widget = TrackingPlotWidget()
    widget.plotItem.setLabel("bottom", "Time", units="s")
    widget.plotItem.setLabel("left", "Amplitude", units="m")
    x = np.linspace(0.0, 1.0, 16)
    widget.plot(x, np.sin(x), pen="#ff0000", name="X")
    widget.plot(x, np.cos(x), pen="#0000ff", name="Y")
    return widget


def test_figure_data_carries_series_and_axis_metadata() -> None:
    widget = _plot_with_two_series()

    data = widget.figure_data()

    assert data["x_axis"] == {"label": "Time", "unit": "s"}
    assert data["y_axis"] == {"label": "Amplitude", "unit": "m"}
    assert [series["name"] for series in data["series"]] == ["X", "Y"]
    assert data["series"][0]["color"] == "#ff0000"
    assert len(data["series"][0]["x"]) == 16
    assert data["series"][1]["y"][0] == pytest.approx(1.0)
    # The payload is what gets written, so it has to survive a JSON round trip.
    assert json.loads(json.dumps(data))["series"][0]["name"] == "X"


def test_figure_data_leaves_out_the_crosshair_overlays() -> None:
    """Crosshair, coordinate readout, and synced cursor are display aids.

    They are added to the same plot item as the data, so an export that simply
    walked every child would ship them as if they were measured series.
    """

    widget = _plot_with_two_series()
    widget.set_synced_time_cursor(0.5, label="t")

    names = [series["name"] for series in widget.figure_data()["series"]]

    assert names == ["X", "Y"]


def test_figure_data_reports_series_hidden_in_the_legend() -> None:
    widget = _plot_with_two_series()
    widget.set_overlay_legend(
        [
            {"label": "X", "color": "#ff0000", "checked": True},
            {"label": "Y", "color": "#0000ff", "checked": False},
        ]
    )

    visibility = {series["name"]: series["visible"] for series in widget.figure_data()["series"]}

    assert visibility == {"X": True, "Y": False}


def test_export_writes_json_into_the_configured_folder(tmp_path: Path) -> None:
    widget = _plot_with_two_series()
    widget.set_export_name_hint("orbit")
    runtime_config.set_plot_export_dir(tmp_path)
    runtime_config.set_plot_export_ask_for_location(False)

    widget._export_figure_data()

    written = list(tmp_path.glob("*.figure.json"))
    assert len(written) == 1
    payload = json.loads(written[0].read_text(encoding="utf-8"))
    assert payload["name"].startswith("orbit")
    assert len(payload["series"]) == 2


def test_the_export_menu_offers_figure_data() -> None:
    """The entry has to be reachable, not merely implemented."""

    widget = _plot_with_two_series()

    menu = widget._build_plot_context_menu()
    entries = []
    for action in menu.actions():
        submenu = action.menu()
        if submenu is not None:
            entries.extend(item.text() for item in submenu.actions())

    assert any("Figure Data" in text for text in entries)


def test_the_acceleration_plot_can_still_export_when_labeling_owns_right_click() -> None:
    """The overview plot hands its right-click to the labeling menu.

    ``OverviewPlotWidget._show_plot_context_menu`` returns early once a document
    is loaded, so the base class's Export submenu was unreachable there. The
    submenu is therefore built separately and can be attached to whichever menu
    that plot does show.
    """

    from labeling_tool.ui.widgets.overview_plot import OverviewPlotWidget

    _app()
    plot = OverviewPlotWidget()
    foreign_menu = QtWidgets.QMenu()

    export_menu = plot.add_export_menu(foreign_menu)
    entries = [action.text() for action in export_menu.actions()]

    assert any("Figure Data" in text for text in entries)
    assert any("PNG" in text for text in entries)
    assert export_menu in [action.menu() for action in foreign_menu.actions()]


def _spectrogram_with_image():
    """A spectrogram widget in the state ``refresh`` leaves behind."""

    from labeling_tool.ui.widgets.spectrogram_widget import SpectrogramWidget

    _app()
    widget = SpectrogramWidget()
    n_times, n_freqs = 64, 32
    times = np.linspace(0.0, 2.0, n_times)
    freqs = np.linspace(0.0, 10_000.0, n_freqs)
    image = np.random.default_rng(0).random((n_times, n_freqs)).astype(np.float32)
    widget._absolute_display_image = image
    widget._display_times_s = times
    widget._display_freqs_hz = freqs
    widget._current_auto_levels = (float(image.min()), float(image.max()))
    widget._image_ready = True
    widget._render_current_spectrogram_image()
    return widget


def test_the_spectrogram_provider_stays_off_the_render_path() -> None:
    """Rendering must not pay for the export hook.

    The spectrogram redraws on every view change, so a hook that ran there would
    cost on a path that has been deliberately kept lean.
    """

    widget = _spectrogram_with_image()
    calls = {"count": 0}
    original = widget._figure_data_payload

    def _counting():
        calls["count"] += 1
        return original()

    widget.plot.set_figure_data_provider(_counting)

    for _ in range(25):
        widget._render_current_spectrogram_image()
    assert calls["count"] == 0

    widget.plot.figure_data()
    assert calls["count"] == 1


def test_the_spectrogram_contributes_its_image_to_the_export() -> None:
    widget = _spectrogram_with_image()

    data = widget.plot.figure_data()

    assert data["image"]["shape"] == [64, 32]
    assert data["image"]["value_label"] == "dB"
    assert not data["image"]["relative"]
    # Stored as (time, frequency), so each axis matches the corresponding extent.
    assert data["arrays"]["image"].shape == (64, 32)
    assert data["arrays"]["times_s"].shape == (64,)
    assert data["arrays"]["frequencies_hz"].shape == (32,)


def test_an_unrendered_spectrogram_contributes_nothing() -> None:
    from labeling_tool.ui.widgets.spectrogram_widget import SpectrogramWidget

    _app()
    widget = SpectrogramWidget()

    assert widget._figure_data_payload() == {}
    assert widget.plot.figure_data()["series"] == []


def test_bulk_arrays_go_into_a_sidecar_next_to_the_json(tmp_path: Path) -> None:
    """As JSON the level array would be tens of megabytes of decimal text."""

    widget = _spectrogram_with_image()
    widget.plot.set_export_name_hint("spektrogramm")
    runtime_config.set_plot_export_dir(tmp_path)
    runtime_config.set_plot_export_ask_for_location(False)

    widget.plot._export_figure_data()

    written = list(tmp_path.glob("*.figure.json"))
    assert len(written) == 1
    payload = json.loads(written[0].read_text(encoding="utf-8"))
    assert payload["arrays"]["keys"] == ["frequencies_hz", "image", "times_s"]
    sidecar = tmp_path / payload["arrays"]["file"]
    assert sidecar.is_file()
    with np.load(sidecar) as bundle:
        assert bundle["image"].shape == (64, 32)


def _document_with_rotation_profile(*, fs: float = 25_600.0, seconds: float = 1.0):
    """The minimum a spectrogram export needs: a signal and a rotation profile."""

    from types import SimpleNamespace

    samples = int(fs * seconds)
    time = np.arange(samples, dtype=float) / fs
    signal = np.sin(2 * np.pi * 400.0 * time) + 0.1 * np.random.default_rng(1).normal(size=samples)
    revolutions = 25
    rotation_hz = np.full(revolutions, 25.0)
    profile = {
        "center_samples": np.linspace(0, samples - 1, revolutions).astype(int),
        "center_times_s": np.linspace(0.0, seconds, revolutions),
        "rotation_hz": rotation_hz,
        "tooth_hz": rotation_hz * 4.0,
    }
    return SimpleNamespace(
        fs=fs,
        rpm=1_500.0,
        num_teeth=4,
        signal_x=signal,
        total_duration_s=seconds,
        tooth_frequency_profile=profile,
        smoothed_tooth_frequency_profile=profile,
        get_axis_signal=lambda axis: signal,
    )


def test_the_export_samples_the_transform_more_finely_than_the_screen() -> None:
    """Printed at the width of a page, the display grid is visibly blocky.

    The window is unchanged, so this is the same analysis on a finer grid -- not
    a different one, which would make the figure a picture of something else.
    """

    widget = _spectrogram_with_image()
    widget.document = _document_with_rotation_profile()
    widget.axis = "x"

    payload = widget._figure_data_payload()

    assert payload["image"]["resolution"] == "fine"
    display_times = widget._display_times_s
    assert payload["arrays"]["times_s"].size > display_times.size
    # More frequency rows than the display grid, from the zero-padded transform.
    assert payload["arrays"]["image"].shape[1] > widget._display_image.shape[1]


def test_an_export_without_the_signal_falls_back_to_what_is_on_screen() -> None:
    """A figure from the display grid beats no figure at all."""

    widget = _spectrogram_with_image()

    payload = widget._figure_data_payload()

    assert payload["image"]["resolution"] == "display"
    assert payload["arrays"]["image"].shape == (64, 32)


def test_the_spectrogram_export_carries_the_tooth_and_spindle_guides() -> None:
    """The report figure has to be able to show the very lines the tool showed."""

    widget = _spectrogram_with_image()
    widget.document = _document_with_rotation_profile()

    guides = widget._figure_data_payload()["guides"]

    assert guides["axis"] == "y"
    labels = {group["label"] for group in guides["groups"]}
    assert {"f_rot", "fz"} <= labels
    tooth = next(group for group in guides["groups"] if group["label"] == "fz")
    assert tooth["orders"] == [1]
    # A tooth frequency that moves with the spindle stays a moving line.
    assert len(tooth["times_s"]) == len(tooth["base_frequencies_hz"]) > 1
    assert tooth["base_frequencies_hz"][0] == pytest.approx(100.0)
    # The harmonics are a group of their own, off by default as in the tool.
    multiples = next(group for group in guides["groups"] if group["label"] == "xfz")
    assert multiples["orders"][0] == 2
    assert multiples["visible"] is False
    assert tooth["visible"] is True


def test_the_export_reports_the_guide_state_the_user_set() -> None:
    widget = _spectrogram_with_image()
    widget.document = _document_with_rotation_profile()
    widget.plot._legend_checked_state["spectrogram_tooth_multiples"] = True
    widget.plot._legend_checked_state["spectrogram_tooth_base"] = False

    groups = {
        group["state_key"]: group for group in widget._figure_data_payload()["guides"]["groups"]
    }

    assert groups["spectrogram_tooth_multiples"]["visible"] is True
    assert groups["spectrogram_tooth_base"]["visible"] is False


def test_the_spectrum_export_carries_its_harmonic_guides() -> None:
    """The FFT's guides are scene items, so the generic harvest cannot see them."""

    from labeling_tool.ui.widgets.fft_widget import FFTWidget

    _app()
    widget = FFTWidget()
    widget._last_axis_guide_groups = [
        {
            "guides": [
                {"center": 100.0, "low": 95.0, "high": 105.0, "label": "1x"},
                {"center": 200.0, "low": 190.0, "high": 210.0, "label": "2x"},
            ],
            "legend_label": "fz",
            "legend_color": "#E8792B",
            "state_key": "fft_tooth_base",
            "info_text": "fz: 100.0 Hz",
        }
    ]
    widget._last_axis_guide_max_x = 2500.0

    guides = widget.figure_data()["guides"]

    assert guides["axis"] == "x"
    group = guides["groups"][0]
    assert group["label"] == "fz"
    assert [line["position"] for line in group["lines"]] == [100.0, 200.0]
    # A dynamic guide is a band: the frequency moved over the analysed cut.
    assert group["lines"][0]["low"] == pytest.approx(95.0)


def test_a_spectrum_without_guides_contributes_nothing() -> None:
    from labeling_tool.ui.widgets.fft_widget import FFTWidget

    _app()
    widget = FFTWidget()

    assert widget._figure_data_payload() == {}
    assert "guides" not in widget.figure_data()


def test_the_finer_export_grid_keeps_the_window_and_caps_its_size() -> None:
    """More sampling points, same window: the physical resolution of the
    analysis is unchanged, so the figure still shows what the tool showed."""

    from labeling_tool.services.signal_processing_service import compute_spectrogram

    fs = 25_600.0
    signal = np.sin(2 * np.pi * 400.0 * np.arange(int(fs * 2), dtype=float) / fs)

    screen_f, screen_t, _ = compute_spectrogram(signal, fs)
    fine_f, fine_t, _ = compute_spectrogram(
        signal, fs, overlap_fraction=0.9, nfft_factor=2, max_time_bins=4000
    )

    assert fine_t.size > screen_t.size
    assert fine_f.size > screen_f.size
    # Both cover the same band: only the sampling of it got denser.
    assert fine_f[-1] == pytest.approx(screen_f[-1])

    capped_f, capped_t, _ = compute_spectrogram(
        signal, fs, overlap_fraction=0.9, nfft_factor=2, max_time_bins=50
    )
    assert capped_t.size <= 51
    assert capped_f.size == fine_f.size


def test_the_overview_plot_exports_its_label_bands() -> None:
    """What the labeling produced is the interactive part of that plot, and it
    is drawn as scene items the generic harvest cannot see."""

    import pyqtgraph as pg

    from labeling_tool.ui.widgets.overview_plot import OverviewPlotWidget

    _app()
    plot = OverviewPlotWidget()
    plot.document = object()
    for start, end, label_id in ((0.0, 1.0, 2), (2.0, 2.5, 2), (3.0, 4.0, 1)):
        region = pg.LinearRegionItem(values=(start, end), orientation="vertical", movable=False)
        region._export_label_id = label_id
        region._export_label_track = "stability"
        plot._label_regions.append(region)

    guides = plot.figure_data()["guides"]

    assert guides["axis"] == "x"
    # One group per class, each with the sections that class covers.
    by_state = {group["state_key"]: group for group in guides["groups"]}
    assert len(by_state["label_stability_2"]["spans"]) == 2
    assert by_state["label_stability_2"]["spans"][0] == {"start": 0.0, "end": 1.0}
    assert len(by_state["label_stability_1"]["spans"]) == 1
    assert by_state["label_stability_1"]["visible"] is True


def test_a_plot_without_label_bands_contributes_nothing() -> None:
    from labeling_tool.ui.widgets.overview_plot import OverviewPlotWidget

    _app()
    plot = OverviewPlotWidget()

    assert plot._figure_data_payload() == {}
    assert "guides" not in plot.figure_data()


def test_a_scatter_series_reports_its_marker_colour_and_not_the_default_pen() -> None:
    """A scatter draws with a symbol brush and no pen at all.

    Reading the pen alone reported the same default grey for every class, and a
    figure built from that export lost the very distinction it exists to show.
    """

    import pyqtgraph as pg

    _app()
    widget = TrackingPlotWidget()
    widget.plot(
        [0.0, 1.0],
        [0.0, 1.0],
        pen=None,
        symbol="o",
        symbolSize=5,
        symbolBrush=pg.mkBrush("#CC071E88"),
        symbolPen=None,
        name="Chatter",
    )
    widget.plot([0.0, 1.0], [1.0, 0.0], pen="#00549F", name="Grenze")

    series = {entry["name"]: entry for entry in widget.figure_data()["series"]}

    assert series["Chatter"]["color"] == "#cc071e"
    assert series["Chatter"]["draw"] == "markers"
    assert series["Chatter"]["marker_size"] == pytest.approx(5.0)
    assert series["Chatter"]["opacity"] == pytest.approx(0x88 / 255, abs=1e-3)
    # A plain curve is still a curve, and keeps its pen colour.
    assert series["Grenze"]["color"] == "#00549f"
    assert series["Grenze"]["draw"] == "line"
    assert "marker_size" not in series["Grenze"]


def test_the_feature_scatter_names_its_classes() -> None:
    """Its legend is a panel of its own, so without a name on the points a
    figure export finds nameless clouds where the plot shows two classes."""

    from labeling_tool.ui.widgets.ml_evaluation_widget import MlFeatureScatterWidget

    _app()
    widget = MlFeatureScatterWidget()
    widget._scatter_feature_names = ("f1", "f2")
    widget._scatter_label_names = {0: "Chatter", 1: "Stable"}
    widget._scatter_values = np.array([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6], [0.7, 0.8]])
    widget._scatter_labels = np.array([0, 0, 1, 1])
    for combo, name in ((widget.scatter_x_combo, "f1"), (widget.scatter_y_combo, "f2")):
        combo.addItem(name, name)
        combo.setCurrentIndex(combo.count() - 1)
    widget._render_scatter()

    series = widget.scatter_plot.figure_data()["series"]

    assert sorted(entry["name"] for entry in series) == ["Chatter", "Stable"]
    assert {entry["draw"] for entry in series} == {"markers"}
    # Distinct class colours, not the default pen for both.
    assert len({entry["color"] for entry in series}) == 2


def test_an_orbit_marker_exports_its_own_colour_and_name() -> None:
    """A marker is a scatter item: its pen outlines the dot, its brush fills it.

    Reading the pen as a line colour turned every orbit marker black in the
    export, and without a name it arrived as a nameless one-point series.
    """

    from labeling_tool.ui.widgets.orbit_widget import OrbitWidget

    _app()
    orbit = OrbitWidget()
    start = orbit._create_start_direction_marker([0.0, 1.0], [0.0, 2.0], "#b22222")
    end = orbit._create_end_marker([0.0, 1.0], [0.0, 2.0], "#b22222")
    for marker in (start, end):
        orbit.plot_2d.addItem(marker)

    series = {entry["name"]: entry for entry in orbit.plot_2d.figure_data()["series"]}

    assert set(series) == {"Start", "End"}
    assert series["Start"]["color"] == "#b22222"
    assert series["Start"]["draw"] == "markers"
    assert series["End"]["draw"] == "markers"


def test_the_synchronised_cursor_stays_out_of_the_export() -> None:
    """It is a display aid the orbit adds to a plot that cannot know it."""

    from labeling_tool.ui.widgets.orbit_widget import OrbitWidget

    _app()
    orbit = OrbitWidget()
    orbit._set_sync_marker_data(
        times_s=np.array([0.0, 1.0]),
        x_values=np.array([0.0, 1.0]),
        y_values=np.array([0.0, 1.0]),
        z_values=None,
        scene=None,
    )
    orbit.plot_2d.plot([0.0, 1.0], [0.0, 1.0], name="rev. 1")

    names = [entry["name"] for entry in orbit.plot_2d.figure_data()["series"]]

    assert names == ["rev. 1"]
