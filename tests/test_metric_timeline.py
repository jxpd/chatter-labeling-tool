# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Metric timeline service and widget tests."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyqtgraph as pg

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

PROJECT_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from PySide6 import QtCore, QtTest, QtWidgets

from labeling_tool.core.data_utils import (
    build_tooth_frequency_profile_from_angles,
    smooth_tooth_frequency_profile,
)
from labeling_tool.ml.feature_catalog import PRELABEL_FEATURE_NAMES
from labeling_tool.services.metric_timeline_service import (
    PROCESS_STATE_CATEGORY_LABEL,
    MetricTimelineResult,
    MetricTimelineTrack,
    available_metric_definitions,
    build_metric_timeline,
    compute_timeline_window_params,
    default_metric_names,
)
from labeling_tool.ui.pages.metric_timeline_page import MetricTimelinePage
from labeling_tool.ui.widgets.label_comparison_widget import (
    AgreementTimelineWidget,
    ComparisonSourceView,
    LabelComparisonTimelineWidget,
)
from labeling_tool.ui.widgets.label_tracks_widget import LabelTracksWidget
from labeling_tool.ui.widgets.metric_timeline_widget import (
    MetricTimelineWidget,
)
from labeling_tool.ui.widgets.overview_plot import OverviewPlotWidget


def _app() -> QtWidgets.QApplication:
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def test_tooth_frequency_smoothing_matches_centered_finite_medians() -> None:
    values = np.array([1.0, np.nan, 9.0, 3.0, 7.0, np.inf, 5.0])
    profile = {
        "center_samples": np.arange(len(values), dtype=float),
        "rotation_hz": values,
        "tooth_hz": values * 4.0,
    }

    smoothed = smooth_tooth_frequency_profile(profile, smooth_revolutions=4)

    expected = []
    for idx in range(len(values)):
        window = values[max(0, idx - 2) : min(len(values), idx + 3)]
        finite = window[np.isfinite(window)]
        expected.append(float(np.median(finite)) if finite.size else np.nan)
    assert np.allclose(smoothed["rotation_hz"], expected, equal_nan=True)
    assert np.allclose(smoothed["tooth_hz"], np.asarray(expected) * 4.0, equal_nan=True)
    assert smooth_tooth_frequency_profile(smoothed, smooth_revolutions=4) is smoothed


def _synthetic_wrapped_encoder_angles(*, fs: float, rpm: float, duration_s: float) -> np.ndarray:
    """Return an ideal wrapped spindle-angle trace for deterministic RPM tests."""

    samples = np.arange(0, int(round(float(fs) * float(duration_s))), dtype=float)
    rotation_hz = float(rpm) / 60.0
    return np.mod(samples * rotation_hz * 360.0 / float(fs), 360.0)


def _alignment_metric_result(*, start_s: float, end_s: float, track_count: int = 8) -> MetricTimelineResult:
    times = np.linspace(float(start_s), float(end_s), 96)
    tracks: list[MetricTimelineTrack] = []
    for index in range(track_count):
        values = np.sin(times * (index + 1.5)) + 0.15 * np.cos((times * 3.0) + index)
        tracks.append(
            MetricTimelineTrack(
                name=f"metric_{index}",
                label=f"Metric {index + 1}",
                category="base",
                category_label="Base",
                times_s=times,
                values=values,
                finite_count=int(values.size),
                robust_min=float(np.nanpercentile(values, 5)),
                robust_max=float(np.nanpercentile(values, 95)),
            )
        )
    return MetricTimelineResult(
        tracks=tuple(tracks),
        windows=tuple((index, index + 1) for index in range(times.size)),
        window_centers_s=times,
        window_size_samples=128,
        step_samples=64,
        axis="x",
        source_metric_names=tuple(track.name for track in tracks),
    )


def _target_bounds_from_reference(reference, target) -> tuple[int, int]:
    bounds = reference.data_viewport_x_bounds()
    assert bounds is not None
    left, right = bounds
    left_global = reference.mapToGlobal(QtCore.QPoint(int(left), 0))
    right_global = reference.mapToGlobal(QtCore.QPoint(int(right), 0))
    local_left = target.mapFromGlobal(left_global).x()
    local_right = target.mapFromGlobal(right_global).x()
    assert local_right > local_left
    return int(local_left), int(local_right)


def _global_data_x(widget, time_s: float) -> int:
    local_x = widget.data_x_to_viewport_x(float(time_s))
    assert local_x is not None
    return widget.mapToGlobal(QtCore.QPoint(int(local_x), 0)).x()


def test_angle_based_frequency_profile_uses_subsample_wraps() -> None:
    fs = 5120.0
    rpm = 3000.0
    num_teeth = 4
    angles = _synthetic_wrapped_encoder_angles(fs=fs, rpm=rpm, duration_s=2.0)

    profile = build_tooth_frequency_profile_from_angles(angles, fs, num_teeth=num_teeth)

    assert profile["source"] == "angle_interpolated"
    assert profile["rotation_hz"].size > 20
    assert np.allclose(profile["rotation_hz"], rpm / 60.0, atol=1e-9)
    assert np.allclose(profile["tooth_hz"], rpm / 60.0 * num_teeth, atol=1e-9)
    assert float(np.std(profile["rotation_hz"])) < 1e-9


def test_process_state_metrics_are_available_defaults() -> None:
    definitions_in_order = available_metric_definitions()
    definitions = {
        definition.name: definition
        for definition in definitions_in_order
    }

    assert definitions_in_order[0].name == "process_spindle_rpm_smooth"
    definition = definitions["process_spindle_rpm_smooth"]
    assert definition.category == "process_state"
    assert definition.category_label == PROCESS_STATE_CATEGORY_LABEL
    assert definition.default_selected is True
    assert "process_spindle_rpm_smooth" in default_metric_names()


def test_metric_timeline_ignores_retired_feature_names() -> None:
    signal = np.sin(np.linspace(0.0, 16.0 * np.pi, 2_048))
    result = build_metric_timeline(
        signal_x=signal,
        fs=4096.0,
        rpm=3000.0,
        metric_names=["tooth_sync_rms", "ptp", "wpt_energy_entropy"],
    )

    assert result.source_metric_names == ("ptp",)
    assert [track.name for track in result.tracks] == ["ptp"]


def test_visible_metric_catalog_matches_prelabeling_and_spindle_trace() -> None:
    visible_names = {item.name for item in available_metric_definitions()}
    assert visible_names == {*PRELABEL_FEATURE_NAMES, "process_spindle_rpm_smooth"}


def test_default_metric_timeline_window_stays_revolution_based() -> None:
    win, step = compute_timeline_window_params(fs=5120.0, rpm=3000.0)

    assert win == 410
    assert step == 205


def test_metric_timeline_builds_process_state_tracks_from_encoder_profile() -> None:
    fs = 5120.0
    rpm = 3000.0
    num_teeth = 4
    t = np.arange(0, 2.0, 1.0 / fs)
    signal = np.sin(2.0 * np.pi * 120.0 * t)
    profile = build_tooth_frequency_profile_from_angles(
        _synthetic_wrapped_encoder_angles(fs=fs, rpm=rpm, duration_s=2.0),
        fs,
        num_teeth=num_teeth,
    )

    result = build_metric_timeline(
        signal_x=signal,
        fs=fs,
        rpm=rpm,
        metric_names=(
            "process_spindle_rpm_raw",
            "process_spindle_rpm_smooth",
            "process_fz_hz_smooth",
        ),
        tooth_frequency_profile=profile,
        num_teeth=num_teeth,
        min_window_samples=128,
        max_window_samples=512,
        step_ratio=0.5,
    )

    assert [track.name for track in result.tracks] == [
        "process_spindle_rpm_raw",
        "process_spindle_rpm_smooth",
        "process_fz_hz_smooth",
    ]
    assert all(track.category_label == PROCESS_STATE_CATEGORY_LABEL for track in result.tracks)
    assert np.allclose(result.tracks[0].values, rpm, atol=1e-6)
    assert np.allclose(result.tracks[1].values, rpm, atol=1e-6)
    assert np.allclose(result.tracks[2].values, rpm / 60.0 * num_teeth, atol=1e-6)


def test_metric_timeline_process_state_drops_to_zero_after_encoder_profile_ends() -> None:
    fs = 100.0
    rpm = 600.0
    num_teeth = 4
    t = np.arange(0, 2.0, 1.0 / fs)
    profile = {
        "rev_starts": np.array([0, 50], dtype=int),
        "rev_ends": np.array([50, 100], dtype=int),
        "center_samples": np.array([25.0, 75.0], dtype=float),
        "center_times_s": np.array([0.25, 0.75], dtype=float),
        "rotation_hz": np.array([10.0, 10.0], dtype=float),
        "tooth_hz": np.array([40.0, 40.0], dtype=float),
    }

    result = build_metric_timeline(
        signal_x=np.sin(2.0 * np.pi * 8.0 * t),
        fs=fs,
        rpm=rpm,
        metric_names=(
            "process_spindle_rpm_smooth",
            "process_spindle_rpm_raw",
        ),
        tooth_frequency_profile=profile,
        num_teeth=num_teeth,
        min_window_samples=20,
        max_window_samples=20,
        step_ratio=0.5,
    )

    running = result.window_centers_s < 0.9
    stopped = result.window_centers_s > 1.1
    assert np.any(running)
    assert np.any(stopped)
    assert np.allclose(result.tracks[0].values[running], rpm, atol=1e-6)
    assert np.allclose(result.tracks[1].values[running], rpm, atol=1e-6)
    assert np.allclose(result.tracks[0].values[stopped], 0.0, atol=1e-12)
    assert np.allclose(result.tracks[1].values[stopped], 0.0, atol=1e-12)


def test_metric_timeline_service_builds_windowed_metric_tracks() -> None:
    fs = 1000.0
    t = np.arange(0, 2.0, 1.0 / fs)
    signal = np.sin(2.0 * np.pi * 60.0 * t)

    result = build_metric_timeline(
        signal_x=signal,
        fs=fs,
        rpm=3000.0,
        metric_names=("rms", "ptp", "spec_entropy"),
        min_window_samples=128,
        max_window_samples=256,
        step_ratio=0.5,
    )

    assert result.axis == "x"
    assert result.window_size_samples == 128
    assert result.step_samples == 64
    assert len(result.windows) > 1
    assert [track.name for track in result.tracks] == ["rms", "ptp", "spec_entropy"]
    assert all(track.values.shape == result.window_centers_s.shape for track in result.tracks)
    assert np.all(np.isfinite(result.tracks[0].values))


def test_metric_timeline_widget_accepts_results_offscreen() -> None:
    app = _app()
    fs = 500.0
    t = np.arange(0, 1.0, 1.0 / fs)
    result = build_metric_timeline(
        signal_x=np.sin(2.0 * np.pi * 20.0 * t),
        fs=fs,
        rpm=3000.0,
        metric_names=("rms",),
        min_window_samples=64,
        max_window_samples=128,
        step_ratio=0.5,
    )

    widget = MetricTimelineWidget()
    widget.resize(900, 260)
    widget.set_document_context(duration_s=1.0, fs=fs)
    widget.set_result(result)
    widget.set_selection((10, 120))
    widget.show()
    app.processEvents()

    assert widget._result is result
    assert isinstance(widget, pg.PlotWidget)
    assert widget.minimumHeight() >= 100
    widget.close()


def test_metric_timeline_traces_clip_and_downsample_for_rendering() -> None:
    app = _app()
    result = _alignment_metric_result(start_s=0.0, end_s=20.0)
    widget = MetricTimelineWidget()
    widget.resize(900, 260)
    widget.set_document_context(duration_s=20.0, fs=500.0)
    widget.set_result(result)
    widget.show()
    app.processEvents()

    trace_items = [item for item in widget._track_items if isinstance(item, pg.PlotDataItem)]

    assert trace_items
    assert all(item.opts["clipToView"] is True for item in trace_items)
    assert all(item.opts["autoDownsample"] is True for item in trace_items)
    assert all(item.opts["downsampleMethod"] == "peak" for item in trace_items)
    widget.close()


def test_metric_timeline_hover_uses_exact_nearest_sample() -> None:
    _app()
    result = _alignment_metric_result(start_s=0.0, end_s=20.0)
    widget = MetricTimelineWidget()
    track = result.tracks[0]
    left_idx = max(0, track.times_s.size // 2 - 1)
    right_idx = left_idx + 1
    query = float(track.times_s[left_idx] * 0.25 + track.times_s[right_idx] * 0.75)

    text = widget._format_nearest_value(track, query)

    assert f"t={float(track.times_s[right_idx]):.4f}s" in text
    assert f"{float(track.values[right_idx]):.6g}" in text
    widget.close()


def test_metric_timeline_pyqtgraph_viewport_can_match_requested_bounds() -> None:
    app = _app()
    fs = 500.0
    t = np.arange(0, 1.0, 1.0 / fs)
    result = build_metric_timeline(
        signal_x=np.sin(2.0 * np.pi * 20.0 * t),
        fs=fs,
        rpm=3000.0,
        metric_names=("rms", "ptp"),
        min_window_samples=64,
        max_window_samples=128,
        step_ratio=0.5,
    )
    widget = MetricTimelineWidget()
    widget.resize(900, 320)
    widget.set_document_context(duration_s=1.0, fs=fs)
    widget.set_result(result)
    widget.show()
    app.processEvents()

    widget.set_plot_viewport_x_bounds(180, 850)
    for _ in range(4):
        app.processEvents()

    bounds = widget.data_viewport_x_bounds()

    assert bounds is not None
    assert abs(bounds[0] - 180) <= 2
    assert abs(bounds[1] - 850) <= 2
    widget.close()


def test_metric_timeline_and_label_tracks_share_global_time_pixels() -> None:
    app = _app()
    start_s = 7.5
    end_s = 10.2
    container = QtWidgets.QWidget()
    layout = QtWidgets.QVBoxLayout(container)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(6)

    overview = OverviewPlotWidget()
    overview.getAxis("left").setWidth(MetricTimelineWidget.LANE_LABEL_WIDTH)
    overview.set_view_range(start_s, end_s)
    label_tracks = LabelTracksWidget()
    label_tracks.set_view_range(start_s, end_s)
    comparison_tracks = LabelComparisonTimelineWidget()
    comparison_tracks.set_view_range(start_s, end_s)
    metric_timeline = MetricTimelineWidget()
    metric_timeline.set_document_context(duration_s=end_s, fs=1000.0)
    metric_timeline.set_result(_alignment_metric_result(start_s=start_s, end_s=end_s))
    metric_timeline.set_view_range(start_s, end_s)

    metric_scroll = QtWidgets.QScrollArea()
    metric_scroll.setWidgetResizable(True)
    metric_scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
    metric_scroll.setWidget(metric_timeline)
    metric_scroll.setFixedHeight(260)

    layout.addWidget(overview)
    layout.addWidget(label_tracks)
    layout.addWidget(comparison_tracks)
    layout.addWidget(metric_scroll)
    container.resize(960, 560)
    container.show()
    for _ in range(4):
        app.processEvents()

    scrollbar = metric_scroll.verticalScrollBar()
    overview.set_data_viewport_right_spacer(
        scrollbar.sizeHint().width() if scrollbar.maximum() > scrollbar.minimum() else 0
    )
    for _ in range(4):
        app.processEvents()

    label_tracks.set_plot_viewport_x_bounds(*_target_bounds_from_reference(overview, label_tracks))
    comparison_tracks.set_plot_viewport_x_bounds(
        *_target_bounds_from_reference(overview, comparison_tracks)
    )
    metric_timeline.set_plot_viewport_x_bounds(
        *_target_bounds_from_reference(overview, metric_timeline)
    )
    for _ in range(8):
        app.processEvents()

    overview_bounds = overview.data_viewport_x_bounds()
    label_bounds = label_tracks.data_viewport_x_bounds()
    comparison_bounds = comparison_tracks.data_viewport_x_bounds()
    metric_bounds = metric_timeline.data_viewport_x_bounds()

    assert overview_bounds is not None
    assert label_bounds is not None
    assert comparison_bounds is not None
    assert metric_bounds is not None
    assert abs((label_bounds[1] - label_bounds[0]) - (overview_bounds[1] - overview_bounds[0])) <= 1
    assert (
        abs((comparison_bounds[1] - comparison_bounds[0]) - (overview_bounds[1] - overview_bounds[0]))
        <= 1
    )
    assert abs((metric_bounds[1] - metric_bounds[0]) - (overview_bounds[1] - overview_bounds[0])) <= 1

    errors: list[tuple[float, int, int, int]] = []
    for time_s in np.linspace(start_s, end_s, 5):
        overview_x = _global_data_x(overview, float(time_s))
        label_x = _global_data_x(label_tracks, float(time_s))
        comparison_x = _global_data_x(comparison_tracks, float(time_s))
        metric_x = _global_data_x(metric_timeline, float(time_s))
        errors.append(
            (float(time_s), label_x - overview_x, comparison_x - overview_x, metric_x - overview_x)
        )

    assert max(abs(label_error) for _time_s, label_error, _comparison_error, _metric_error in errors) <= 1
    assert (
        max(abs(comparison_error) for _time_s, _label_error, comparison_error, _metric_error in errors)
        <= 1
    )
    assert max(abs(metric_error) for _time_s, _label_error, _comparison_error, metric_error in errors) <= 1
    container.close()


def test_comparison_timeline_click_selects_full_source_segment() -> None:
    app = _app()
    document = SimpleNamespace(
        signal_x=np.zeros(10),
        total_duration_s=1.0,
        fs=10.0,
    )
    source = ComparisonSourceView(
        source_id="saved:a",
        display_name="Saved A",
        role_text="manual",
        labels=np.array([0, 0, 0, 1, 1, 1, 1, 0, 0, 0]),
        confidence=np.ones(10),
    )

    widget = LabelComparisonTimelineWidget()
    widget.resize(640, 180)
    widget.set_document(document)
    widget.set_sources([source], "stability")
    selected_ranges: list[tuple[int, int]] = []
    widget.segmentRangeSelected.connect(lambda start, end: selected_ranges.append((start, end)))
    widget.show()
    for _ in range(4):
        app.processEvents()

    _preview_rect, lane_rects, _status_rect = widget._layout_lanes()
    assert lane_rects
    lane_rect = lane_rects[0]
    click_pos = QtCore.QPoint(widget._time_to_x(0.45, lane_rect), lane_rect.center().y())
    QtTest.QTest.mouseClick(
        widget,
        QtCore.Qt.MouseButton.LeftButton,
        QtCore.Qt.KeyboardModifier.NoModifier,
        click_pos,
    )
    app.processEvents()

    assert selected_ranges == [(3, 7)]
    widget.close()


def test_agreement_timeline_click_selects_full_agreement_interval() -> None:
    app = _app()
    document = SimpleNamespace(
        signal_x=np.zeros(6),
        total_duration_s=1.0,
        fs=6.0,
    )
    sources = [
        ComparisonSourceView(
            source_id="saved:a",
            display_name="Saved A",
            role_text="manual",
            labels=np.array([0, 0, 1, 1, 1, 0]),
            confidence=np.ones(6),
        ),
        ComparisonSourceView(
            source_id="saved:b",
            display_name="Saved B",
            role_text="manual",
            labels=np.array([0, 1, 1, 0, 0, 0]),
            confidence=np.ones(6),
        ),
    ]

    widget = AgreementTimelineWidget()
    widget.resize(640, 120)
    widget.set_document(document)
    widget.set_sources(sources, "stability")
    selected_ranges: list[tuple[int, int]] = []
    widget.segmentRangeSelected.connect(lambda start, end: selected_ranges.append((start, end)))
    widget.show()
    for _ in range(4):
        app.processEvents()

    _preview_rect, lane_rects, _status_rect = widget._layout_lanes()
    assert lane_rects
    lane_rect = lane_rects[0]
    click_pos = QtCore.QPoint(widget._time_to_x(3.5 / 6.0, lane_rect), lane_rect.center().y())
    QtTest.QTest.mouseClick(
        widget,
        QtCore.Qt.MouseButton.LeftButton,
        QtCore.Qt.KeyboardModifier.NoModifier,
        click_pos,
    )
    app.processEvents()

    assert selected_ranges == [(3, 5)]
    widget.close()


def test_overview_spacer_emits_geometry_after_layout_update() -> None:
    app = _app()
    container = QtWidgets.QWidget()
    layout = QtWidgets.QVBoxLayout(container)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(6)
    overview = OverviewPlotWidget()
    overview.getAxis("left").setWidth(MetricTimelineWidget.LANE_LABEL_WIDTH)
    overview.set_view_range(7.5, 10.2)
    label_tracks = LabelTracksWidget()
    label_tracks.set_view_range(7.5, 10.2)
    overview.viewportGeometryChanged.connect(label_tracks.set_plot_viewport_x_bounds)
    layout.addWidget(overview)
    layout.addWidget(label_tracks)
    container.resize(760, 300)
    container.show()
    for _ in range(4):
        app.processEvents()

    assert overview.set_data_viewport_right_spacer(18) is True
    for _ in range(4):
        app.processEvents()

    overview_bounds = overview.data_viewport_x_bounds()
    label_bounds = label_tracks.data_viewport_x_bounds()

    assert overview_bounds is not None
    assert label_bounds is not None
    assert label_bounds == overview_bounds
    container.close()


def test_metric_timeline_hover_emits_cursor_signal_from_viewbox() -> None:
    app = _app()
    fs = 500.0
    t = np.arange(0, 1.0, 1.0 / fs)
    result = build_metric_timeline(
        signal_x=np.sin(2.0 * np.pi * 20.0 * t),
        fs=fs,
        rpm=3000.0,
        metric_names=("rms",),
        min_window_samples=64,
        max_window_samples=128,
        step_ratio=0.5,
    )
    widget = MetricTimelineWidget()
    widget.resize(900, 260)
    widget.set_document_context(duration_s=1.0, fs=fs)
    widget.set_result(result)
    widget.show()
    app.processEvents()

    moved: list[tuple[float, float]] = []
    messages: list[str] = []
    widget.cursorMoved.connect(lambda x, y: moved.append((float(x), float(y))))
    widget.hoverStatusChanged.connect(messages.append)
    track, center_y = widget._track_centers[0]
    target_time = float(track.times_s[len(track.times_s) // 2])
    scene_pos = widget.plotItem.vb.mapViewToScene(pg.Point(target_time, center_y))

    widget._on_mouse_moved((scene_pos,))

    assert moved
    assert abs(moved[-1][0] - target_time) <= 1e-6
    assert messages and track.label in messages[-1]
    widget.close()


def test_metric_timeline_widget_emits_hover_status_for_external_summary() -> None:
    _app()
    widget = MetricTimelineWidget()
    messages: list[str] = []
    widget.hoverStatusChanged.connect(messages.append)

    widget._set_status_text("rms: 1.23 at t=0.5000s")
    widget.clear_hover_status()

    assert messages == ["rms: 1.23 at t=0.5000s", ""]
    widget.close()


def test_metric_timeline_widget_accepts_label_background_arrays() -> None:
    _app()
    widget = MetricTimelineWidget()
    labels = np.array([0, 0, 6, 6], dtype=int)
    confidence = np.ones(4, dtype=float)

    widget.set_label_background("engagement", labels, confidence)

    assert widget._label_background_track == "engagement"
    assert widget._label_background_labels is not None

    widget.set_label_background("none")

    assert widget._label_background_track is None
    widget.close()


def test_metric_timeline_page_metric_picker_starts_collapsed() -> None:
    _app()
    page = MetricTimelinePage()

    assert page.metric_picker_panel.isHidden()
    assert page.metric_picker_toggle_button.isChecked() is False

    page._set_metric_picker_visible(True)

    assert not page.metric_picker_panel.isHidden()
    assert page.metric_picker_toggle_button.isChecked() is True

    page._set_metric_picker_visible(False)

    assert page.metric_picker_panel.isHidden()
    assert page.metric_picker_toggle_button.isChecked() is False
    page.close()


def test_metric_timeline_preload_starts_only_when_idle(monkeypatch) -> None:
    _app()
    page = MetricTimelinePage()
    calls: list[bool] = []
    page.document = object()
    monkeypatch.setattr(
        page,
        "_refresh_detail_plots",
        lambda *, force=False: calls.append(bool(force)),
    )

    page._metric_worker_running = True
    page.preload_metric_timeline()
    assert calls == []

    page._metric_worker_running = False
    page.preload_metric_timeline()
    assert calls == [False]
    page.close()
