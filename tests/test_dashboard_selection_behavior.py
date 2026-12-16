# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Selection behavior regressions for the dashboard."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from types import MethodType, SimpleNamespace

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

PROJECT_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from PySide6 import QtCore, QtTest, QtWidgets

from labeling_tool import runtime_config
from labeling_tool.label_schema import (
    ENGAGEMENT_STEADY,
    HUMAN_CONFIDENCE_HIGH,
    HUMAN_CONFIDENCE_MEDIUM,
    HUMAN_CONFIDENCE_UNSET,
    LABEL_REVIEW_CONFIRMED,
    LABEL_REVIEW_MANUAL,
    LABEL_REVIEW_UNREVIEWED,
    LABEL_SOURCE_HEURISTIC_AUTO,
    LABEL_SOURCE_MANUAL_OVERRIDE,
    STABILITY_CHATTER,
    STABILITY_STABLE,
)
from labeling_tool.ui.dialogs.segment_statistics_dialog import (
    SEGMENT_STATISTICS_DEFER_SAMPLE_LIMIT,
    SegmentStatisticsView,
    _SegmentStatisticsRequest,
    _SegmentStatisticsWorker,
    should_defer_segment_statistics,
)
from labeling_tool.ui.dialogs import segment_statistics_dialog
from labeling_tool.ui.document_loader import MeasurementDocument
from labeling_tool.ui.pages.dashboard_page import (
    DETAIL_SPECTROGRAM_BACKGROUND_MIN_SAMPLES,
    ORBIT_AUTO_RENDER_MAX_SAMPLES,
    DashboardPage,
)
from labeling_tool.ui.performance import build_selection_load_estimate
from labeling_tool.ui.widgets.overview_plot import (
    OverviewPlotWidget,
)


class DummyDocument:
    def __init__(self) -> None:
        self.file_name = "dummy.mat"
        self.fs = 1.0
        self.signal_x = np.zeros(12, dtype=float)
        self.batch_ranges = [(0, 5), (5, 10)]
        self.labels = np.full(12, STABILITY_STABLE, dtype=int)
        self.confidence = np.ones(12, dtype=float)
        self.engagement_labels = np.full(12, ENGAGEMENT_STEADY, dtype=int)
        self.engagement_confidence = np.ones(12, dtype=float)
        self.engagement_source = np.full(
            12,
            LABEL_SOURCE_MANUAL_OVERRIDE,
            dtype=np.int8,
        )
        self.engagement_review_status = np.full(
            12,
            LABEL_REVIEW_MANUAL,
            dtype=np.int8,
        )
        self.engagement_human_confidence = np.full(12, HUMAN_CONFIDENCE_HIGH, dtype="<U8")
        self.stability_labels = np.array(
            [STABILITY_STABLE] * 11 + [STABILITY_CHATTER],
            dtype=int,
        )
        self.stability_confidence = np.array([0.5, 0.5] + [0.9] * 10, dtype=float)
        self.stability_source = np.full(
            12,
            LABEL_SOURCE_MANUAL_OVERRIDE,
            dtype=np.int8,
        )
        self.stability_review_status = np.full(
            12,
            LABEL_REVIEW_MANUAL,
            dtype=np.int8,
        )
        self.stability_human_confidence = np.full(12, HUMAN_CONFIDENCE_HIGH, dtype="<U8")
        self.auto_engagement_labels = self.engagement_labels.copy()
        self.auto_stability_labels = self.stability_labels.copy()
        self.dirty = False

    @property
    def total_duration_s(self) -> float:
        return len(self.signal_x) / self.fs

    def get_axis_signal(self, axis: str):
        return self.signal_x if axis == "x" else None

    def sync_legacy_labels_from_tracks(self) -> None:
        self.labels = self.stability_labels.copy()
        self.confidence = self.stability_confidence.copy()


def _app() -> QtWidgets.QApplication:
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _page(monkeypatch) -> tuple[DashboardPage, DummyDocument]:
    _app()
    page = DashboardPage()
    page.dashboard_plot_visibility = {"spectrogram": True, "fft": True, "orbit": True}
    page._apply_dashboard_plot_visibility(refresh=False)
    page.set_label_boundary_mode("labels")
    blocker = QtCore.QSignalBlocker(page.batch_mode_checkbox)
    page.batch_mode_checkbox.setChecked(True)
    del blocker
    document = DummyDocument()
    page.document = document
    page.selection_active = True

    def apply_selection(start, end, **_kwargs):
        page.current_selection = (int(start), int(end))
        page.selection_active = True
        return True

    monkeypatch.setattr(page, "_apply_selection", apply_selection)
    return page, document


def test_final_incomplete_batch_is_selectable(monkeypatch) -> None:
    page, _document = _page(monkeypatch)

    assert page._selectable_batch_ranges() == [(0, 5), (5, 10), (10, 12)]
    assert page._batch_index_for_sample(11) == 2
    assert page._select_single_batch(2)
    assert page.current_selection == (10, 12)


def test_batch_timestamp_label_starts_exactly_at_click_and_ends_at_batch_end(
    monkeypatch,
) -> None:
    page, _document = _page(monkeypatch)
    page.batch_spin.setMaximum(3)

    page._on_overview_boundary_label_clicked(7)
    page._update_batch_controls()

    assert page.current_selection == (7, 10)
    assert page._current_batch_index() == 1
    assert page.batch_spin.value() == 2


def test_incomplete_batch_selection_keeps_displayed_batch_anchored_at_start(
    monkeypatch,
) -> None:
    page, _document = _page(monkeypatch)
    page.batch_spin.setMaximum(3)

    page._on_overview_boundary_label_clicked(11)
    page._update_batch_controls()

    assert page.current_selection == (11, 12)
    assert page._current_batch_index() == 2
    assert page.batch_spin.value() == 3


def test_batch_ranges_are_cached_and_binary_search_handles_terminal_batch(monkeypatch) -> None:
    page, document = _page(monkeypatch)

    first = page._selectable_batch_ranges()
    second = page._selectable_batch_ranges()

    assert second is first
    assert page._batch_index_for_sample(0) == 0
    assert page._batch_index_for_sample(6) == 1
    assert page._batch_index_for_sample(11) == 2

    document.batch_ranges = [(0, 12)]
    assert page._selectable_batch_ranges() is first
    page._invalidate_batch_range_cache()
    assert page._selectable_batch_ranges() == [(0, 12)]


def test_annotation_metadata_arrays_are_not_reallocated_when_complete(monkeypatch) -> None:
    page, document = _page(monkeypatch)
    allocations = []
    original_full = np.full

    def tracked_full(*args, **kwargs):
        allocations.append((args, kwargs))
        return original_full(*args, **kwargs)

    monkeypatch.setattr(
        "labeling_tool.ui.pages.dashboard_page.np.full",
        tracked_full,
    )

    page._ensure_annotation_metadata_arrays()

    assert allocations == []


def test_label_edit_emits_change_signal_for_sibling_views(monkeypatch) -> None:
    page, document = _page(monkeypatch)
    page._bind_document_edit_history(document)
    page.current_selection = (0, 4)
    emitted: list[bool] = []
    page.labelsChanged.connect(lambda: emitted.append(True))
    monkeypatch.setattr(page, "_refresh_label_displays", lambda: None)
    monkeypatch.setattr(page, "_sync_selection_visuals", lambda: None)
    monkeypatch.setattr(page, "_update_status_text", lambda: None)

    page._apply_stability_label(STABILITY_CHATTER)

    assert emitted == [True]
    assert document.stability_labels[:4].tolist() == [STABILITY_CHATTER] * 4


def test_sibling_change_notification_rebuilds_background_and_track_caches() -> None:
    _app()
    document = DummyDocument()
    source_view = DashboardPage()
    dashboard_view = DashboardPage()
    source_view.document = document
    dashboard_view.document = document
    dashboard_view.overview_view.set_label_track("stability")
    dashboard_view.overview_view.set_document(document)
    dashboard_view.label_tracks_view.set_document(document)

    initial_overview_segments = next(
        value
        for key, value in dashboard_view.overview_view._label_overlay_data_cache.items()
        if key[0] == "segments"
    )
    initial_track_segments = dashboard_view.label_tracks_view._segments_for_track(
        "stability",
        include_confidence_boundaries=False,
    ).segments
    assert initial_overview_segments == initial_track_segments

    def refresh_sibling() -> None:
        dashboard_view.invalidate_label_render_caches()
        dashboard_view._refresh_label_displays()

    source_view.labelsChanged.connect(refresh_sibling)
    document.stability_labels[:5] = STABILITY_CHATTER
    document.stability_confidence[:5] = 1.0
    source_view.labelsChanged.emit()

    refreshed_overview_segments = next(
        value
        for key, value in dashboard_view.overview_view._label_overlay_data_cache.items()
        if key[0] == "segments"
    )
    refreshed_track_segments = dashboard_view.label_tracks_view._segments_for_track(
        "stability",
        include_confidence_boundaries=False,
    ).segments
    assert [(start, end, label) for start, end, label, _conf in refreshed_overview_segments] == [
        (0, 5, STABILITY_CHATTER),
        (5, 11, STABILITY_STABLE),
        (11, 12, STABILITY_CHATTER),
    ]
    assert refreshed_track_segments == refreshed_overview_segments
    source_view.close()
    dashboard_view.close()


def test_undo_history_is_shared_across_views_of_same_document(monkeypatch) -> None:
    _app()
    document = DummyDocument()
    analysis_view = DashboardPage()
    dashboard_view = DashboardPage()
    for page in (analysis_view, dashboard_view):
        page.document = document
        page._bind_document_edit_history(document)

    previous_state = analysis_view._label_state_snapshot(0, 5)
    analysis_view._push_undo_state(0, 5, previous_state)
    document.stability_labels[:5] = STABILITY_CHATTER
    document.sync_legacy_labels_from_tracks()
    emitted: list[bool] = []
    dashboard_view.labelsChanged.connect(lambda: emitted.append(True))
    monkeypatch.setattr(dashboard_view, "refresh", lambda **_kwargs: None)

    assert dashboard_view.can_undo()
    dashboard_view.undo()

    assert document.stability_labels[:5].tolist() == [STABILITY_STABLE] * 5
    assert analysis_view.can_redo()
    assert emitted == [True]
    analysis_view.close()
    dashboard_view.close()


def test_undo_history_limit_preserves_shared_list_identity(monkeypatch) -> None:
    page, document = _page(monkeypatch)
    sibling = DashboardPage()
    sibling.document = document
    page._bind_document_edit_history(document)
    sibling._bind_document_edit_history(document)
    shared_history = page.undo_stack
    old_labels = document.labels[:1].copy()
    old_confidence = document.confidence[:1].copy()

    for _index in range(101):
        page._push_undo(0, 1, old_labels, old_confidence)

    assert page.undo_stack is shared_history
    assert sibling.undo_stack is shared_history
    assert len(shared_history) == 100
    page.close()
    sibling.close()


def test_long_segment_statistics_are_deferred_before_quadratic_metrics() -> None:
    estimate = build_selection_load_estimate(
        SEGMENT_STATISTICS_DEFER_SAMPLE_LIMIT,
        fs=5120.0,
        plot_factor=1,
    )

    assert should_defer_segment_statistics(estimate, fs=5120.0)


def test_dashboard_does_not_refresh_hidden_segment_statistics() -> None:
    _app()
    window = QtWidgets.QMainWindow()
    page = DashboardPage(window)
    refreshed = []
    visible = False
    window._is_segment_statistics_visible = lambda: visible
    window._refresh_segment_statistics_view = lambda source: refreshed.append(source)

    page._refresh_segment_statistics_if_visible()
    assert refreshed == []

    visible = True
    page._refresh_segment_statistics_if_visible()
    assert refreshed == [page]
    page.close()
    window.close()


def test_overview_does_not_add_batch_boundary_graphics() -> None:
    _app()
    document = DummyDocument()
    widget = OverviewPlotWidget()
    widget.set_label_overlay_visible(False)
    widget.set_document(document)
    item_count_with_batches = len(widget.scene().items())

    document.batch_ranges = []
    widget.set_document(document)

    assert len(widget.scene().items()) == item_count_with_batches
    widget.close()


def test_overview_suppresses_crosshair_updates_during_selection_drag() -> None:
    _app()
    document = DummyDocument()
    widget = OverviewPlotWidget()
    widget.resize(800, 240)
    widget.set_label_overlay_visible(False)
    widget.set_document(document)
    widget.show()
    QtWidgets.QApplication.processEvents()
    moved = []
    widget.cursorMoved.connect(lambda x, y: moved.append((x, y)))
    first = widget.plotItem.vb.mapViewToScene(QtCore.QPointF(1.0, 0.0))
    second = widget.plotItem.vb.mapViewToScene(QtCore.QPointF(2.0, 0.0))

    widget._on_mouse_moved((first,))
    widget._on_mouse_moved((first,))
    assert len(moved) == 1

    widget._drag_selection_active = True
    widget._on_mouse_moved((second,))
    assert len(moved) == 1
    widget.close()


def test_legacy_compatibility_sync_can_update_only_changed_range() -> None:
    document = DummyDocument()
    document.labels[:] = -99
    document.confidence[:] = -1.0
    document.stability_labels[2:4] = STABILITY_CHATTER
    document.stability_confidence[2:4] = 0.75

    MeasurementDocument.sync_legacy_label_range_from_tracks(document, 2, 4)

    assert np.array_equal(
        document.labels,
        [
            -99,
            -99,
            STABILITY_CHATTER,
            STABILITY_CHATTER,
            -99,
            -99,
            -99,
            -99,
            -99,
            -99,
            -99,
            -99,
        ],
    )
    assert np.array_equal(document.confidence[:2], [-1.0, -1.0])
    assert np.allclose(document.confidence[2:4], 0.75)
    assert np.all(document.confidence[4:] == -1.0)


def test_unreviewed_auto_highlight_toggle_syncs_label_tracks(monkeypatch) -> None:
    page, _document = _page(monkeypatch)

    page._set_unreviewed_auto_highlight_visible(False)

    assert page.overview_view.unreviewed_auto_highlight_visible() is False
    assert page.label_tracks_view.unreviewed_auto_highlight_visible() is False
    page.close()


def test_large_orbit_selection_is_lazy_until_requested(monkeypatch) -> None:
    page, _document = _page(monkeypatch)
    rendered = []
    monkeypatch.setattr(
        page.orbit_view,
        "update_plot",
        lambda *args, **kwargs: rendered.append((args, kwargs)),
    )

    page.current_selection = (0, ORBIT_AUTO_RENDER_MAX_SAMPLES)
    page._refresh_orbit_lazy(force=False)
    QtWidgets.QApplication.processEvents()

    assert rendered == []
    assert page._orbit_loaded is False
    assert not page.orbit_view.plot_2d._center_action_button.isHidden()
    assert page.orbit_view.plot_2d._center_action_button.text() == "Load reduced Orbit"
    assert not page.orbit_view.plot_2d._secondary_center_action_button.isHidden()
    assert page.orbit_view.plot_2d._secondary_center_action_button.text() == "Load full Orbit"
    assert page.orbit_controls_widget.isHidden()
    page.close()


def test_load_deferred_detail_plots_resets_placeholder_views(monkeypatch) -> None:
    page, _document = _page(monkeypatch)
    calls = []
    monkeypatch.setattr(
        page,
        "_refresh_detail_plots",
        lambda **kwargs: calls.append(kwargs),
    )

    page.load_deferred_detail_plots()

    assert calls == [{"force": True, "reset_views": True}]
    page.close()


def test_large_uncached_spectrogram_refresh_is_prepared_in_background(monkeypatch) -> None:
    _app()
    page = DashboardPage()
    page.dashboard_plot_visibility = {"spectrogram": True, "fft": True, "orbit": True}
    page._apply_dashboard_plot_visibility(refresh=False)
    document = DummyDocument()
    document.signal_x = np.zeros(DETAIL_SPECTROGRAM_BACKGROUND_MIN_SAMPLES + 1, dtype=float)
    page.document = document
    page.current_selection = (0, 10)
    page.selection_active = True
    scheduled = []
    monkeypatch.setattr(page.spectrogram_view, "has_cached_spectrogram", lambda axis=None: False)
    monkeypatch.setattr(page, "_schedule_detail_plot_preparation", lambda **kwargs: scheduled.append(kwargs))

    page._refresh_detail_plots(force=False, reset_views=False)

    assert scheduled == [{"force": False, "reset_views": False}]
    page.close()


def test_dashboard_plot_visibility_hides_panels_and_skips_hidden_refresh(monkeypatch) -> None:
    page, _document = _page(monkeypatch)
    refresh_calls = []
    monkeypatch.setattr(page, "_refresh_detail_plots", lambda **kwargs: refresh_calls.append(kwargs))

    page.set_dashboard_plot_visibility({"spectrogram": True, "fft": False, "orbit": False})

    assert page.spectrogram_plot_panel.isHidden() is False
    assert page.fft_plot_panel.isHidden() is True
    assert page.orbit_plot_panel.isHidden() is True
    assert page.bottom_splitter.count() == 3
    assert refresh_calls == [{}]

    refresh_calls.clear()
    spectrogram_calls = []
    monkeypatch.setattr(page, "_should_defer_detail_plots", lambda: (False, None))
    monkeypatch.setattr(page.spectrogram_view, "set_axis", lambda *args, **kwargs: spectrogram_calls.append(("axis", args, kwargs)))
    monkeypatch.setattr(
        page.spectrogram_view,
        "set_selection",
        lambda *args, **kwargs: spectrogram_calls.append(("selection", args, kwargs)),
    )
    monkeypatch.setattr(
        page.fft_view,
        "update_plot",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("FFT should not refresh")),
    )
    monkeypatch.setattr(
        page,
        "_refresh_orbit_lazy",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("Orbit should not refresh")),
    )

    page._refresh_detail_plots_now(force=True, reset_views=False)

    assert [call[0] for call in spectrogram_calls] == ["axis", "selection"]
    page.close()


def test_retired_dashboard_plot_is_ignored_when_loading_old_settings() -> None:
    _app()
    runtime_config.set_runtime_value(
        runtime_config.DASHBOARD_PLOT_VISIBILITY_CONFIG_KEY,
        {"fft": False, "cut_dynamics": True},
    )

    page = DashboardPage()

    assert page._dashboard_visible_plot_keys() == ["spectrogram", "orbit"]
    assert page.fft_plot_panel.isHidden()
    assert page.bottom_splitter.count() == 3
    page.close()


def test_dashboard_axis_shortcut_selects_single_axis(monkeypatch) -> None:
    page, document = _page(monkeypatch)
    document.signal_y = np.ones_like(document.signal_x)
    document.signal_z = np.arange(len(document.signal_x), dtype=float)
    document.get_axis_signal = lambda axis: {
        "x": document.signal_x,
        "y": document.signal_y,
        "z": document.signal_z,
    }.get(axis)
    page.visible_axes = {"x": True, "y": True, "z": False}
    detail_refreshes = []
    overview_refreshes = []
    monkeypatch.setattr(page, "_refresh_detail_plots", lambda **kwargs: detail_refreshes.append(kwargs))
    monkeypatch.setattr(page, "_refresh_overview", lambda: overview_refreshes.append(True))

    page._show_only_dashboard_axis("y")

    assert page.dashboard_axis == "y"
    assert page.axis_combo.currentText() == "y"
    assert page.visible_axes == {"x": False, "y": True, "z": False}
    assert page.show_x_checkbox.isChecked() is False
    assert page.show_y_checkbox.isChecked() is True
    assert page.show_z_checkbox.isChecked() is False
    assert detail_refreshes == [{}]
    assert overview_refreshes == [True]
    page.close()


def test_spectrogram_only_dashboard_preserves_overscrolled_overview_range(monkeypatch) -> None:
    page, document = _page(monkeypatch)
    page.spectrogram_zoom_persist_mode = "off"
    page.dashboard_plot_visibility = {"spectrogram": True, "fft": False, "orbit": False}
    document.rpm = 3000.0
    document.num_teeth = 4
    document.tooth_frequency_profile = None
    page.spectrogram_view.set_document(document, refresh=False)
    start_s = -3.0
    end_s = document.total_duration_s + 3.0
    monkeypatch.setattr(page.overview_view, "viewRange", lambda: [[start_s, end_s], [0.0, 1.0]])
    monkeypatch.setattr(page.spectrogram_view, "data_viewport_x_bounds", lambda: None)
    monkeypatch.setattr(page.overview_view, "data_viewport_x_bounds", lambda: None)

    page._sync_spectrogram_view_to_overview()

    assert np.allclose(page.spectrogram_view.plot.viewRange()[0], [start_s, end_s])
    page.close()


def test_detached_fft_and_orbit_make_embedded_spectrogram_follow_overview(monkeypatch) -> None:
    app = _app()
    page, document = _page(monkeypatch)
    page.spectrogram_zoom_persist_mode = "off"
    page.spectrogram_view.set_document(document, refresh=False)
    start_s = -2.0
    end_s = document.total_duration_s + 2.0
    monkeypatch.setattr(page.overview_view, "viewRange", lambda: [[start_s, end_s], [0.0, 1.0]])
    monkeypatch.setattr(page.spectrogram_view, "data_viewport_x_bounds", lambda: None)
    monkeypatch.setattr(page.overview_view, "data_viewport_x_bounds", lambda: None)

    page.fft_plot_panel.detach_and_maximize()
    page.orbit_plot_panel.detach_and_maximize()
    app.processEvents()

    assert page._dashboard_visible_plot_keys() == ["spectrogram", "fft", "orbit"]
    assert page._dashboard_embedded_plot_keys() == ["spectrogram"]
    assert page._align_spectrogram_with_overview() is True
    assert np.allclose(page.spectrogram_view.plot.viewRange()[0], [start_s, end_s])

    page.orbit_plot_panel.restore()
    assert page._align_spectrogram_with_overview() is False
    page.close()


def test_disabled_spectrogram_overview_sync_skips_spectrogram_only_alignment(monkeypatch) -> None:
    page, _document = _page(monkeypatch)
    page.dashboard_plot_visibility = {"spectrogram": True, "fft": False, "orbit": False}
    page.overview_view.set_data_viewport_right_spacer(80)
    view_range_reads: list[bool] = []
    monkeypatch.setattr(
        page.overview_view,
        "viewRange",
        lambda: view_range_reads.append(True) or [[0.0, 12.0], [0.0, 1.0]],
    )

    page.set_spectrogram_overview_sync_enabled(False)
    page._sync_spectrogram_view_to_overview()

    assert page._align_spectrogram_with_overview() is False
    assert page.overview_view._data_viewport_right_spacer_width == 0
    assert view_range_reads == []
    page.close()


def test_full_zoom_persistence_takes_precedence_over_overview_alignment(monkeypatch) -> None:
    page, _document = _page(monkeypatch)
    page.dashboard_plot_visibility = {"spectrogram": True, "fft": False, "orbit": False}
    page.spectrogram_zoom_persist_mode = "full"
    sync_calls: list[tuple[float, float]] = []
    monkeypatch.setattr(
        page.spectrogram_view,
        "set_time_view_range",
        lambda start_s, end_s: sync_calls.append((float(start_s), float(end_s))),
    )

    page._on_overview_viewport_changed(2.0, 4.0)
    QtWidgets.QApplication.processEvents()

    assert page._align_spectrogram_with_overview() is False
    assert sync_calls == []
    page.close()


def test_full_zoom_persistence_survives_unrelated_detail_view_resets(monkeypatch) -> None:
    page, _document = _page(monkeypatch)
    page.dashboard_plot_visibility = {"spectrogram": True, "fft": False, "orbit": False}
    page.spectrogram_zoom_persist_mode = "full"
    page._spectrogram_full_reset_pending = False
    calls: list[tuple[str, dict]] = []
    monkeypatch.setattr(page, "_should_defer_detail_plots", lambda: (False, None))
    monkeypatch.setattr(
        page.spectrogram_view,
        "set_axis",
        lambda *_args, **kwargs: calls.append(("axis", kwargs)),
    )
    monkeypatch.setattr(
        page.spectrogram_view,
        "set_selection",
        lambda *_args, **kwargs: calls.append(("selection", kwargs)),
    )

    page._refresh_detail_plots_now(force=True, reset_views=True)

    assert calls == [
        ("axis", {"preserve_x_range": True, "preserve_y_range": True}),
        (
            "selection",
            {
                "focus_selection": False,
                "preserve_x_range": True,
                "preserve_y_range": True,
            },
        ),
    ]
    page.close()


def test_overview_spectrogram_sync_coalesces_rapid_viewport_changes(monkeypatch) -> None:
    app = _app()
    page, _document = _page(monkeypatch)
    page.spectrogram_zoom_persist_mode = "off"
    page.dashboard_plot_visibility = {"spectrogram": True, "fft": False, "orbit": False}
    sync_calls: list[tuple[float, float]] = []
    monkeypatch.setattr(
        page.spectrogram_view,
        "set_time_view_range",
        lambda start_s, end_s: sync_calls.append((float(start_s), float(end_s))),
    )
    monkeypatch.setattr(page.spectrogram_view, "data_viewport_x_bounds", lambda: None)
    monkeypatch.setattr(page.overview_view, "data_viewport_x_bounds", lambda: None)

    page._on_overview_viewport_changed(0.0, 6.0)
    page._on_overview_viewport_changed(1.0, 7.0)

    assert sync_calls == []
    for _ in range(3):
        app.processEvents()
    assert sync_calls == [(1.0, 7.0)]
    page.close()


def test_spectrogram_sync_is_safe_for_inherited_pages_without_dashboard_panels() -> None:
    page = SimpleNamespace(
        dashboard_plot_visibility={"spectrogram": True, "fft": True, "orbit": True},
    )
    page._dashboard_plot_visible = MethodType(DashboardPage._dashboard_plot_visible, page)
    page._dashboard_plot_panels = MethodType(DashboardPage._dashboard_plot_panels, page)
    page._dashboard_embedded_plot_keys = MethodType(DashboardPage._dashboard_embedded_plot_keys, page)
    page._align_spectrogram_with_overview = MethodType(DashboardPage._align_spectrogram_with_overview, page)

    DashboardPage._sync_spectrogram_view_to_overview(page)

    assert page._dashboard_plot_panels() == ()


def test_spectrogram_alignment_retries_transient_collapsed_geometry(monkeypatch) -> None:
    app = _app()
    page, document = _page(monkeypatch)
    page.spectrogram_zoom_persist_mode = "off"
    page.dashboard_plot_visibility = {"spectrogram": True, "fft": False, "orbit": False}
    document.rpm = 3000.0
    document.num_teeth = 4
    document.tooth_frequency_profile = None
    page.spectrogram_view.set_document(document, refresh=False)
    geometry_reads = iter(((50, 300), (50, 920)))
    reset_calls: list[bool] = []
    monkeypatch.setattr(page.overview_view, "viewRange", lambda: [[0.0, 12.0], [0.0, 1.0]])
    monkeypatch.setattr(page.spectrogram_view.plot, "width", lambda: 1000)
    monkeypatch.setattr(
        page.spectrogram_view,
        "data_viewport_x_bounds",
        lambda: next(geometry_reads, (50, 920)),
    )
    monkeypatch.setattr(page.overview_view, "data_viewport_x_bounds", lambda: None)
    monkeypatch.setattr(
        page.spectrogram_view,
        "reset_plot_viewport_alignment",
        lambda: reset_calls.append(True),
    )

    page._sync_spectrogram_view_to_overview()
    for _ in range(4):
        app.processEvents()

    assert reset_calls == [True]
    assert page.overview_view._data_viewport_right_spacer_width == 80
    assert page._spectrogram_alignment_retry_count == 0
    page.close()


def test_dashboard_plot_visibility_menu_is_available_from_toolbar_and_plots(monkeypatch) -> None:
    page, _document = _page(monkeypatch)

    assert page.selection_toolbar_widget.contextMenuPolicy() == QtCore.Qt.CustomContextMenu

    toolbar_menu = QtWidgets.QMenu()
    page._add_dashboard_plot_visibility_menu(toolbar_menu, nested=False)
    toolbar_labels = [action.text() for action in toolbar_menu.actions() if action.text()]
    assert toolbar_labels == [
        "Show Spectrogram",
        "Show FFT",
        "Show Orbit",
    ]

    plot_menu = QtWidgets.QMenu()
    page._add_fft_context_menu_actions(plot_menu)
    submenu_labels = [
        action.text()
        for action in plot_menu.actions()
        if action.menu() is not None
    ]
    assert "Dashboard Detail Plots" in submenu_labels
    assert "Plot Type" in submenu_labels

    plot_type_menu = next(
        action.menu()
        for action in plot_menu.actions()
        if action.text() == "Plot Type"
    )
    assert plot_type_menu is not None
    assert [action.text() for action in plot_type_menu.actions()] == [
        "Normal FFT",
        "Order FFT",
    ]

    page.fft_plot_mode = "order"
    page._sync_fft_plot_mode_controls()
    order_menu = QtWidgets.QMenu()
    page._add_fft_context_menu_actions(order_menu)
    domain_menu = next(
        action.menu()
        for action in order_menu.actions()
        if action.text() == "FFT Domain"
    )
    assert domain_menu is not None
    assert domain_menu.isEnabled() is False
    page.close()


def test_maximized_acceleration_view_includes_time_controls_and_label_tracks(monkeypatch) -> None:
    app = _app()
    page, document = _page(monkeypatch)
    page.overview_view.set_document(document)
    page.resize(1500, 900)
    page.show()
    app.processEvents()
    root_layout = page.layout()
    original_toolbar_index = root_layout.indexOf(page.selection_toolbar_widget)
    assert page.overview_view._transition_text_items

    page.overview_panel.detach_and_maximize()
    app.processEvents()

    dialog = page.overview_panel._detached_dialog
    assert dialog is not None
    assert dialog.windowTitle() == "Acceleration Labeling — Batch Mode"
    assert dialog._dashboard_page_shortcuts_installed is True
    assert page.overview_panel.detached_header_widget() is page.selection_toolbar_widget
    assert page.selection_toolbar_widget.parentWidget() is dialog
    assert dialog.layout().indexOf(page.selection_toolbar_widget) == 0
    assert dialog.layout().indexOf(page.overview_container) == 1
    assert page.start_label.isVisible()
    assert page.start_spin.isVisible()
    assert page.end_label.isVisible()
    assert page.end_spin.isVisible()
    assert page.label_tracks_view.parentWidget() is page.overview_container
    assert page.label_tracks_view.isVisible()
    transition_label = page.overview_view._transition_text_items[0][0]
    activated_boundaries: list[int] = []
    page.overview_view.boundaryLabelActivated.connect(activated_boundaries.append)
    assert transition_label.parentWidget() is page.overview_view.viewport()
    assert transition_label.isVisible()
    QtTest.QTest.mouseClick(transition_label, QtCore.Qt.LeftButton)
    assert activated_boundaries

    page.batch_mode_checkbox.setChecked(False)
    app.processEvents()
    assert dialog.windowTitle() == "Acceleration Labeling — Free Mode"

    page.overview_panel.restore()
    app.processEvents()

    assert page.selection_toolbar_widget.parentWidget() is page
    assert root_layout.indexOf(page.selection_toolbar_widget) == original_toolbar_index
    assert page.overview_panel.content_widget() is page.overview_container
    page.close()


def test_overview_label_context_menu_always_offers_maximize(monkeypatch) -> None:
    app = _app()
    page, _document = _page(monkeypatch)
    page.resize(1200, 800)
    page.show()
    app.processEvents()
    context = page._track_edit_context_for_overview_sample(0)
    menu = page._build_label_context_menu_for_context(context)
    assert menu is not None
    assert menu.actions()[0].text() == "Maximize in Window"
    menu.actions()[0].trigger()
    app.processEvents()
    assert page.overview_panel.is_detached()

    detached_menu = page._build_label_context_menu_for_context(context)
    assert detached_menu is not None
    assert detached_menu.actions()[0].text() == "Minimize"
    page.overview_panel.restore()
    page.close()


def test_stale_detail_worker_result_applies_latest_selection(monkeypatch) -> None:
    _app()
    page = DashboardPage()
    page.dashboard_plot_visibility = {"spectrogram": True, "fft": True, "orbit": True}
    page._apply_dashboard_plot_visibility(refresh=False)
    document = DummyDocument()
    document.signal_x = np.zeros(DETAIL_SPECTROGRAM_BACKGROUND_MIN_SAMPLES + 1, dtype=float)
    page.document = document
    worker_key = (id(document), "x")
    page._detail_worker_key = worker_key
    page._detail_worker_running = True
    page._detail_refresh_options = (2, worker_key, False, True)
    stored = []
    refreshed = []
    monkeypatch.setattr(
        page.spectrogram_view,
        "store_cached_spectrogram",
        lambda axis, spec: stored.append((axis, spec)),
    )
    monkeypatch.setattr(
        page,
        "_refresh_detail_plots_now",
        lambda **kwargs: refreshed.append(kwargs),
    )

    page._on_detail_prep_worker_finished(
        1,
        {
            "worker_key": worker_key,
            "axis": "x",
            "spectrogram": "prepared",
        },
    )

    assert stored == [("x", "prepared")]
    assert refreshed == [{"force": False, "reset_views": True}]
    assert page._detail_worker_running is False
    page.close()


def test_batch_shift_shortcuts_extend_to_label_and_file_boundaries(monkeypatch) -> None:
    page, _document = _page(monkeypatch)
    page.current_selection = (5, 10)

    page._handle_arrow_navigation("right", "alt", shrink=True)
    assert page.current_selection == (5, 11)

    page.current_selection = (5, 10)
    page._handle_arrow_navigation("right", "ctrl", shrink=True)
    assert page.current_selection == (5, 12)

    page.current_selection = (5, 10)
    page._handle_arrow_navigation("left", "ctrl", shrink=True)
    assert page.current_selection == (0, 10)


def test_batch_plain_shift_arrows_extend_and_shrink_neighbor_batches(monkeypatch) -> None:
    page, _document = _page(monkeypatch)
    page.current_selection = (5, 10)

    page._handle_arrow_navigation("right", shrink=True)
    assert page.current_selection == (5, 12)
    assert page.batch_selection_ranges == [(5, 12)]

    page._handle_arrow_navigation("left", shrink=True)
    assert page.current_selection == (5, 10)
    assert page.batch_selection_ranges == []

    page._handle_arrow_navigation("left", shrink=True)
    assert page.current_selection == (0, 10)
    assert page.batch_selection_ranges == [(0, 10)]

    page._handle_arrow_navigation("right", shrink=True)
    assert page.current_selection == (5, 10)
    assert page.batch_selection_ranges == []
    page.close()


def test_context_segment_respects_confidence_boundary_mode(monkeypatch) -> None:
    page, document = _page(monkeypatch)
    document.stability_labels[:] = STABILITY_STABLE
    document.stability_human_confidence[:4] = HUMAN_CONFIDENCE_HIGH
    document.stability_human_confidence[4:] = HUMAN_CONFIDENCE_MEDIUM

    page.label_boundary_mode = "labels"
    context = page._track_edit_context_for_sample(0, track="stability")
    assert context is not None
    assert (context["start"], context["end"]) == (0, 12)

    page.label_boundary_mode = "labels_confidence"
    context = page._track_edit_context_for_sample(0, track="stability")
    assert context is not None
    assert (context["start"], context["end"]) == (0, 4)

    page.label_boundary_mode = "labels_manual_confidence"
    context = page._track_edit_context_for_sample(0, track="stability")
    assert context is not None
    assert (context["start"], context["end"]) == (0, 4)


def test_boundary_shortcut_toggles_confidence_boundaries(monkeypatch) -> None:
    page, _document = _page(monkeypatch)

    page._set_label_boundary_mode("labels", emit_status=False, persist=False)
    page._toggle_label_boundary_mode()
    assert page.label_boundary_mode == "labels_confidence"

    page._toggle_label_boundary_mode()
    assert page.label_boundary_mode == "labels"
    page.close()


def test_full_zoom_persistence_shortcut_keeps_spectrogram_full_zoom(monkeypatch) -> None:
    page, _document = _page(monkeypatch)

    page.spectrogram_zoom_persist_mode = "off"
    page.fft_zoom_persist_mode = "off"
    page.orbit_zoom_persist_enabled = False
    page._toggle_full_zoom_persistency()

    assert page.spectrogram_zoom_persist_mode == "full"
    assert page.fft_zoom_persist_mode == "full"
    assert page.orbit_zoom_persist_enabled is True

    page._toggle_full_zoom_persistency()
    assert page.spectrogram_zoom_persist_mode == "full"
    assert page.fft_zoom_persist_mode == "off"
    assert page.orbit_zoom_persist_enabled is False
    page.close()


def test_interval_inputs_commit_typed_free_boundaries_with_dot_locale(monkeypatch) -> None:
    page, _document = _page(monkeypatch)
    blocker = QtCore.QSignalBlocker(page.batch_mode_checkbox)
    page.batch_mode_checkbox.setChecked(False)
    del blocker
    page._update_selection_input_controls()
    page.start_spin.setRange(0.0, 12.0)
    page.end_spin.setRange(0.0, 12.0)
    page.start_spin.lineEdit().setText("7.5000")
    page.end_spin.lineEdit().setText("2.2500")

    page._apply_selection_from_inputs()

    assert page.current_selection == (2, 8)
    assert page.start_spin.locale().decimalPoint() == "."
    assert page.end_spin.locale().decimalPoint() == "."
    page.close()


def test_free_start_input_moves_focused_boundary(monkeypatch) -> None:
    page, _document = _page(monkeypatch)
    blocker = QtCore.QSignalBlocker(page.batch_mode_checkbox)
    page.batch_mode_checkbox.setChecked(False)
    del blocker
    page._update_selection_input_controls()
    page.start_spin.setRange(0.0, 12.0)
    page.end_spin.setRange(0.0, 12.0)
    page.current_selection = (0, 1)
    page._sync_selection_inputs()
    page.start_spin.lineEdit().setFocus()
    page.start_spin.lineEdit().setText("1.0000")

    page._apply_selection_from_inputs()

    assert page.current_selection == (1, 2)
    page.close()


def test_free_start_after_end_expands_to_one_revolution(monkeypatch) -> None:
    page, document = _page(monkeypatch)
    document.batch_plan = {
        "full_bisection": np.array([1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0], dtype=int)
    }
    blocker = QtCore.QSignalBlocker(page.batch_mode_checkbox)
    page.batch_mode_checkbox.setChecked(False)
    del blocker
    page._update_selection_input_controls()
    page.start_spin.setRange(0.0, 12.0)
    page.end_spin.setRange(0.0, 12.0)
    page.current_selection = (0, 2)
    page._sync_selection_inputs()
    page.start_spin.lineEdit().setText("4.0000")

    page._apply_selection_from_inputs(source_spin=page.start_spin)

    assert page.current_selection == (4, 7)
    page.close()


def test_free_end_before_start_expands_to_one_revolution(monkeypatch) -> None:
    page, document = _page(monkeypatch)
    document.batch_plan = {
        "full_bisection": np.array([1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0], dtype=int)
    }
    blocker = QtCore.QSignalBlocker(page.batch_mode_checkbox)
    page.batch_mode_checkbox.setChecked(False)
    del blocker
    page._update_selection_input_controls()
    page.start_spin.setRange(0.0, 12.0)
    page.end_spin.setRange(0.0, 12.0)
    page.current_selection = (9, 11)
    page._sync_selection_inputs()
    page.end_spin.lineEdit().setText("8.0000")

    page._apply_selection_from_inputs(source_spin=page.end_spin)

    assert page.current_selection == (5, 8)
    page.close()


def test_free_start_input_enter_key_applies_boundary(monkeypatch) -> None:
    page, _document = _page(monkeypatch)
    blocker = QtCore.QSignalBlocker(page.batch_mode_checkbox)
    page.batch_mode_checkbox.setChecked(False)
    del blocker
    page._update_selection_input_controls()
    page.start_spin.setRange(0.0, 12.0)
    page.end_spin.setRange(0.0, 12.0)
    page.current_selection = (0, 1)
    page._sync_selection_inputs()

    line_edit = page.start_spin.lineEdit()
    line_edit.setFocus()
    line_edit.selectAll()
    QtTest.QTest.keyClicks(line_edit, "1.0000")
    QtTest.QTest.keyClick(line_edit, QtCore.Qt.Key_Return)
    QtWidgets.QApplication.processEvents()

    assert page.current_selection == (1, 2)
    page.close()


def test_free_end_input_enter_key_applies_boundary(monkeypatch) -> None:
    page, _document = _page(monkeypatch)
    blocker = QtCore.QSignalBlocker(page.batch_mode_checkbox)
    page.batch_mode_checkbox.setChecked(False)
    del blocker
    page._update_selection_input_controls()
    page.start_spin.setRange(0.0, 12.0)
    page.end_spin.setRange(0.0, 12.0)
    page.current_selection = (1, 2)
    page._sync_selection_inputs()

    line_edit = page.end_spin.lineEdit()
    line_edit.setFocus()
    line_edit.selectAll()
    QtTest.QTest.keyClicks(line_edit, "4.0000")
    QtTest.QTest.keyClick(line_edit, QtCore.Qt.Key_Return)
    QtWidgets.QApplication.processEvents()

    assert page.current_selection == (1, 4)
    page.close()


def test_batch_spin_does_not_apply_partial_typed_value(monkeypatch) -> None:
    page, _document = _page(monkeypatch)
    page.batch_spin.setMaximum(2)
    page.current_selection = (0, 1)
    page.batch_spin.setFocus()
    page.batch_spin.lineEdit().selectAll()

    QtTest.QTest.keyClicks(page.batch_spin.lineEdit(), "2")
    QtWidgets.QApplication.processEvents()
    assert page.current_selection == (0, 1)

    QtTest.QTest.keyClick(page.batch_spin.lineEdit(), QtCore.Qt.Key_Return)
    assert page.current_selection == (5, 10)
    page.close()


def test_label_boundary_mode_persists_and_loads_from_runtime_config(tmp_path, monkeypatch) -> None:
    _app()
    monkeypatch.delenv("LABEL_TOOL_LABEL_BOUNDARY_MODE", raising=False)
    monkeypatch.setattr(runtime_config, "RUNTIME_CONFIG_PATH", tmp_path / "runtime_settings.json")
    monkeypatch.setattr(runtime_config, "_RUNTIME_CONFIG", {})

    page = DashboardPage()
    page._set_label_boundary_mode("labels_manual_confidence", emit_status=False)

    assert runtime_config.get_label_boundary_mode() == "labels_confidence"

    next_page = DashboardPage()
    assert next_page.label_boundary_mode == "labels_confidence"

    page.close()
    next_page.close()


def test_confirm_auto_label_preserves_origin_and_sets_human_confidence(
    monkeypatch,
) -> None:
    page, document = _page(monkeypatch)
    document.stability_labels[:] = STABILITY_STABLE
    document.stability_confidence[:] = 0.8
    document.stability_source[:4] = LABEL_SOURCE_HEURISTIC_AUTO
    document.stability_review_status[:4] = LABEL_REVIEW_UNREVIEWED
    document.stability_human_confidence[:4] = HUMAN_CONFIDENCE_UNSET
    page.overview_view.document = document
    page.overview_view.set_label_track("stability")
    page.overview_view.refresh_label_overlays()
    monkeypatch.setattr(
        "labeling_tool.ui.pages.dashboard_page.refresh_segment_statistics_dialog",
        lambda *args, **kwargs: None,
    )

    assert len(page.overview_view._unreviewed_auto_regions) == 1

    page._confirm_context_auto_labels("stability", 0, 6, 0.5)

    assert document.stability_source[:4].tolist() == [
        LABEL_SOURCE_HEURISTIC_AUTO,
    ] * 4
    assert document.stability_review_status[:4].tolist() == [
        LABEL_REVIEW_CONFIRMED,
    ] * 4
    assert document.stability_human_confidence[:4].tolist() == [
        HUMAN_CONFIDENCE_MEDIUM,
    ] * 4
    assert document.stability_confidence[:4].tolist() == [0.5] * 4
    assert document.stability_review_status[4] == LABEL_REVIEW_MANUAL
    assert document.dirty is True
    assert len(page.overview_view._unreviewed_auto_regions) == 0


def test_confirm_auto_label_shortcut_uses_current_selection_and_confidence(monkeypatch) -> None:
    page, document = _page(monkeypatch)
    page.current_selection = (0, 6)
    page.active_label_track = "stability"
    page.confidence_combo.setCurrentIndex(1)
    document.stability_labels[:] = STABILITY_STABLE
    document.stability_confidence[:] = 0.8
    document.stability_source[:4] = LABEL_SOURCE_HEURISTIC_AUTO
    document.stability_review_status[:4] = LABEL_REVIEW_UNREVIEWED
    document.stability_human_confidence[:4] = HUMAN_CONFIDENCE_UNSET
    monkeypatch.setattr(
        "labeling_tool.ui.pages.dashboard_page.refresh_segment_statistics_dialog",
        lambda *args, **kwargs: None,
    )

    page._confirm_current_selection_auto_labels()

    assert document.stability_labels[:6].tolist() == [STABILITY_STABLE] * 6
    assert document.stability_source[:4].tolist() == [
        LABEL_SOURCE_HEURISTIC_AUTO,
    ] * 4
    assert document.stability_review_status[:4].tolist() == [
        LABEL_REVIEW_CONFIRMED,
    ] * 4
    assert document.stability_human_confidence[:4].tolist() == [
        HUMAN_CONFIDENCE_MEDIUM,
    ] * 4
    assert document.stability_confidence[:4].tolist() == [0.5] * 4
    assert page.confidence_combo.currentIndex() == 1
    assert document.dirty is True


def test_c_shortcut_confirms_auto_labels_instead_of_applying_chatter(monkeypatch) -> None:
    page, _document = _page(monkeypatch)
    calls = []
    monkeypatch.setattr(page, "_confirm_current_selection_auto_labels", lambda: calls.append("confirm"))
    monkeypatch.setattr(page, "_apply_label", lambda _label_id: calls.append("label"))

    c_bindings = [
        callback
        for sequence, callback in page._build_shortcut_bindings()
        if sequence == "C"
    ]

    assert len(c_bindings) == 1
    c_bindings[0]()
    assert calls == ["confirm"]


def test_uncertain_label_application_resets_confidence_combo_to_certain(monkeypatch) -> None:
    page, document = _page(monkeypatch)
    page.current_selection = (0, 2)
    page.confidence_combo.setCurrentIndex(1)
    monkeypatch.setattr(page.overview_view, "refresh_label_overlays", lambda: None)
    monkeypatch.setattr(page, "_sync_selection_visuals", lambda: None)
    monkeypatch.setattr(page, "_update_status_text", lambda: None)

    page._apply_stability_label(STABILITY_CHATTER)

    assert document.stability_confidence[:2].tolist() == [0.5, 0.5]
    assert document.stability_human_confidence[:2].tolist() == [
        HUMAN_CONFIDENCE_MEDIUM,
        HUMAN_CONFIDENCE_MEDIUM,
    ]
    assert page.confidence_combo.currentIndex() == 0
    assert page.confidence_combo.currentText() == "Certain (C)"


def test_free_boundary_deselects_current_interval(monkeypatch) -> None:
    page, _document = _page(monkeypatch)
    blocker = QtCore.QSignalBlocker(page.batch_mode_checkbox)
    page.batch_mode_checkbox.setChecked(False)
    del blocker
    monkeypatch.setattr(page, "_sync_selection_visuals", lambda: None)
    monkeypatch.setattr(page, "_show_interval_required_detail_plots", lambda: None)
    monkeypatch.setattr(page, "_update_status_text", lambda: None)

    page.current_selection = (2, 6)
    page.selection_active = True
    page._set_free_selection_anchor(8)

    assert page.selection_active is False
    assert page.free_selection_anchor_idx == 8
    assert page._current_label_application_ranges() == []


def test_overview_drag_includes_sample_at_right_cursor_endpoint() -> None:
    _app()
    overview = OverviewPlotWidget()
    document = DummyDocument()
    document.fs = 100.0
    document.signal_x = np.zeros(100, dtype=float)
    overview.document = document
    emitted: list[tuple[int, int]] = []
    overview.selectionChanged.connect(lambda start, end: emitted.append((start, end)))

    overview._finish_drag_selection(0.10, 0.20)

    assert emitted == [(10, 21)]
    overview.close()


def test_overview_region_edges_cover_partially_touched_end_sample() -> None:
    _app()
    overview = OverviewPlotWidget()
    document = DummyDocument()
    document.fs = 100.0
    document.signal_x = np.zeros(100, dtype=float)
    overview.document = document

    assert overview._region_times_to_sample_bounds(0.102, 0.202) == (10, 21)
    overview.close()


def test_segment_statistics_emits_multiple_selected_ranges() -> None:
    _app()
    view = SegmentStatisticsView()
    view._segments = [
        (0, 2, STABILITY_STABLE, 0.9),
        (2, 4, STABILITY_CHATTER, 0.9),
        (4, 6, STABILITY_STABLE, 0.9),
    ]
    view.segment_table.setRowCount(3)
    for row in range(3):
        view.segment_table.setItem(row, 0, QtWidgets.QTableWidgetItem(str(row + 1)))

    emitted = []
    view.segmentsSelected.connect(emitted.append)
    selection_model = view.segment_table.selectionModel()
    selection_model.select(
        view.segment_table.model().index(0, 0),
        QtCore.QItemSelectionModel.ClearAndSelect | QtCore.QItemSelectionModel.Rows,
    )
    selection_model.select(
        view.segment_table.model().index(2, 0),
        QtCore.QItemSelectionModel.Select | QtCore.QItemSelectionModel.Rows,
    )

    assert emitted[-1] == [(0, 2), (4, 6)]


def test_segment_statistics_handles_missing_sample_rate() -> None:
    _app()
    document = DummyDocument()
    document.fs = None
    view = SegmentStatisticsView()

    view.set_context(
        document,
        (0, 4),
        label_track="stability",
        include_confidence_boundaries=True,
        boundary_mode="labels_confidence",
    )

    assert "sample rate unavailable" in view.summary_label.text()
    assert "valid sample rate" in view.text.toPlainText()
    assert view.segment_table.rowCount() > 0
    assert view.segment_table.item(0, 3).text() == "-"
    view.close()


def test_segment_statistics_shows_average_model_confidence_for_auto_sections() -> None:
    _app()
    document = DummyDocument()
    document.signal_x = np.zeros(6, dtype=float)
    document.stability_labels = np.array(
        [STABILITY_STABLE] * 4 + [STABILITY_CHATTER] * 2,
        dtype=int,
    )
    document.stability_confidence = np.array(
        [0.60, 0.80, 0.90, 0.70, 0.40, 0.60],
        dtype=float,
    )
    document.stability_source = np.full(
        6,
        LABEL_SOURCE_HEURISTIC_AUTO,
        dtype=np.int8,
    )
    document.stability_review_status = np.full(
        6,
        LABEL_REVIEW_UNREVIEWED,
        dtype=np.int8,
    )
    document.stability_human_confidence = np.full(
        6,
        HUMAN_CONFIDENCE_UNSET,
        dtype="<U8",
    )
    document.auto_model_id = "ml-model-test"
    view = SegmentStatisticsView()

    view.set_context(
        document,
        (0, 4),
        label_track="stability",
        include_confidence_boundaries=True,
        boundary_mode="labels_confidence",
    )

    assert view.segment_table.horizontalHeaderItem(2).text() == "Confidence"
    assert view.segment_table.rowCount() == 2
    assert view.segment_table.item(0, 2).text() == "0.75"
    assert view.segment_table.item(1, 2).text() == "0.50"
    view.close()


def test_overview_shows_average_model_confidence_for_auto_sections() -> None:
    _app()
    document = DummyDocument()
    document.signal_x = np.zeros(6, dtype=float)
    document.stability_labels = np.array(
        [STABILITY_STABLE] * 4 + [STABILITY_CHATTER] * 2,
        dtype=int,
    )
    document.stability_confidence = np.array(
        [0.60, 0.80, 0.90, 0.70, 0.40, 0.60],
        dtype=float,
    )
    document.stability_source = np.full(
        6,
        LABEL_SOURCE_HEURISTIC_AUTO,
        dtype=np.int8,
    )
    document.stability_review_status = np.full(
        6,
        LABEL_REVIEW_UNREVIEWED,
        dtype=np.int8,
    )
    document.stability_human_confidence = np.full(
        6,
        HUMAN_CONFIDENCE_UNSET,
        dtype="<U8",
    )
    document.auto_model_id = "ml-model-test"
    overview = OverviewPlotWidget()
    overview.set_label_track("stability")
    overview.set_boundary_mode("labels_confidence")

    overview.set_document(document)

    assert [badge.text() for badge, _time, _conf in overview._confidence_text_items] == [
        "0.75",
        "0.50",
    ]
    overview.close()


def test_segment_statistics_worker_reuses_document_cache(monkeypatch) -> None:
    _app()
    document = DummyDocument()
    document.signal_y = np.ones_like(document.signal_x)
    document.signal_z = np.ones_like(document.signal_x) * 2.0
    document.rpm = 3000.0
    document.num_teeth = 4
    document.batch_plan = {"wrapped_angles": None, "source": "rpm_fallback"}
    document.tooth_frequency_profile = {}
    calls = {"stats": 0, "snapshot": 0}
    snapshot = object()

    def calculate(*_args, **_kwargs):
        calls["stats"] += 1
        return {"rms_x": 1.0}

    def extract(*_args, **_kwargs):
        calls["snapshot"] += 1
        return snapshot

    monkeypatch.setattr(segment_statistics_dialog, "calculate_segment_statistics", calculate)
    monkeypatch.setattr(segment_statistics_dialog, "extract_model_feature_snapshot", extract)
    monkeypatch.setattr(segment_statistics_dialog, "get_default_model_path", lambda: "missing.pkl")
    request = _SegmentStatisticsRequest(
        request_id=1,
        document=document,
        start=0,
        end=8,
        track_title="Stability",
        scroll_position=(0, 0),
    )
    emitted = []
    first = _SegmentStatisticsWorker(request)
    first.finished.connect(lambda *_args: emitted.append("first"))
    first.run()
    second = _SegmentStatisticsWorker(request)
    second.finished.connect(lambda *_args: emitted.append("second"))
    second.run()

    assert calls == {"stats": 1, "snapshot": 1}
    assert emitted == ["first", "second"]
