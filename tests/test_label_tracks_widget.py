# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Label track timeline tests."""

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

from PySide6 import QtCore, QtTest, QtWidgets

from labeling_tool.label_schema import (
    ENGAGEMENT_STEADY,
    ENGAGEMENT_UNKNOWN,
    ENGAGEMENT_UNKNOWN_CUTTING,
    ENGAGEMENT_VARYING,
    LABEL_REVIEW_CONFIRMED,
    LABEL_REVIEW_MANUAL,
    LABEL_REVIEW_UNREVIEWED,
    LABEL_SOURCE_HEURISTIC_AUTO,
    STABILITY_CHATTER,
    STABILITY_NA,
    STABILITY_STABLE,
    STABILITY_TRANSITION,
)
from labeling_tool.ui.widgets.label_tracks_widget import LabelTracksWidget


def _app() -> QtWidgets.QApplication:
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


class _CountingLabelTracksWidget(LabelTracksWidget):
    def __init__(self):
        self.update_count = 0
        super().__init__()

    def update(self, *args, **kwargs):  # noqa: ANN002, ANN003
        self.update_count += 1
        return super().update(*args, **kwargs)


def test_label_tracks_keep_plot_pan_range_outside_document_bounds() -> None:
    _app()
    widget = LabelTracksWidget()

    widget.set_view_range(-1.5, 2.5)

    assert widget._view_range == (-1.5, 2.5)
    widget.close()


def test_label_tracks_report_unreviewed_auto_ranges_for_both_tracks() -> None:
    _app()
    widget = LabelTracksWidget()
    n_samples = 10
    source = np.full(n_samples, LABEL_SOURCE_HEURISTIC_AUTO, dtype=np.int8)
    review = np.array(
        [
            LABEL_REVIEW_UNREVIEWED,
            LABEL_REVIEW_UNREVIEWED,
            LABEL_REVIEW_CONFIRMED,
            LABEL_REVIEW_UNREVIEWED,
            LABEL_REVIEW_UNREVIEWED,
            LABEL_REVIEW_UNREVIEWED,
            LABEL_REVIEW_UNREVIEWED,
            LABEL_REVIEW_UNREVIEWED,
            LABEL_REVIEW_MANUAL,
            LABEL_REVIEW_UNREVIEWED,
        ],
        dtype=np.int8,
    )
    document = SimpleNamespace(
        fs=1.0,
        total_duration_s=float(n_samples),
        signal_x=np.zeros(n_samples, dtype=float),
        engagement_labels=np.array(
            [
                ENGAGEMENT_UNKNOWN,
                ENGAGEMENT_STEADY,
                ENGAGEMENT_STEADY,
                ENGAGEMENT_STEADY,
                ENGAGEMENT_STEADY,
                ENGAGEMENT_UNKNOWN,
                ENGAGEMENT_VARYING,
                ENGAGEMENT_UNKNOWN_CUTTING,
                ENGAGEMENT_UNKNOWN_CUTTING,
                ENGAGEMENT_VARYING,
            ],
            dtype=int,
        ),
        engagement_confidence=np.ones(n_samples, dtype=float),
        engagement_source=source.copy(),
        engagement_review_status=review.copy(),
        stability_labels=np.array(
            [
                STABILITY_NA,
                STABILITY_STABLE,
                STABILITY_STABLE,
                STABILITY_STABLE,
                STABILITY_CHATTER,
                STABILITY_NA,
                STABILITY_TRANSITION,
                STABILITY_TRANSITION,
                STABILITY_TRANSITION,
                STABILITY_CHATTER,
            ],
            dtype=int,
        ),
        stability_confidence=np.ones(n_samples, dtype=float),
        stability_source=source.copy(),
        stability_review_status=review.copy(),
    )

    widget.set_document(document)

    assert widget._unreviewed_auto_ranges_for_track("engagement") == [
        (1, 2),
        (3, 5),
        (6, 8),
        (9, 10),
    ]
    assert widget._unreviewed_auto_ranges_for_track("stability") == [
        (1, 2),
        (3, 5),
        (6, 8),
        (9, 10),
    ]

    widget.set_unreviewed_auto_highlight_visible(False)
    assert widget.unreviewed_auto_highlight_visible() is False
    assert widget._unreviewed_auto_ranges_for_track("engagement") == []
    assert widget._unreviewed_auto_ranges_for_track("stability") == []
    widget.close()


def test_label_tracks_segment_and_hatch_caches_invalidate_after_label_change() -> None:
    _app()
    widget = LabelTracksWidget()
    n_samples = 8
    source = np.full(n_samples, LABEL_SOURCE_HEURISTIC_AUTO, dtype=np.int8)
    review = np.full(n_samples, LABEL_REVIEW_UNREVIEWED, dtype=np.int8)
    document = SimpleNamespace(
        fs=1.0,
        total_duration_s=float(n_samples),
        signal_x=np.zeros(n_samples, dtype=float),
        engagement_labels=np.array(
            [
                ENGAGEMENT_UNKNOWN,
                ENGAGEMENT_STEADY,
                ENGAGEMENT_STEADY,
                ENGAGEMENT_STEADY,
                ENGAGEMENT_STEADY,
                ENGAGEMENT_VARYING,
                ENGAGEMENT_VARYING,
                ENGAGEMENT_UNKNOWN,
            ],
            dtype=int,
        ),
        engagement_confidence=np.ones(n_samples, dtype=float),
        engagement_source=source.copy(),
        engagement_review_status=review.copy(),
        stability_labels=np.full(n_samples, STABILITY_STABLE, dtype=int),
        stability_confidence=np.ones(n_samples, dtype=float),
        stability_source=source.copy(),
        stability_review_status=review.copy(),
    )
    widget.set_document(document)

    assert widget._segment_at_sample("engagement", 2) == (1, 5, ENGAGEMENT_STEADY, 1.0)
    assert widget._unreviewed_auto_ranges_for_track("engagement") == [(1, 7)]

    document.engagement_labels[2:4] = ENGAGEMENT_VARYING
    document.engagement_review_status[2:4] = LABEL_REVIEW_CONFIRMED
    widget.invalidate_label_cache()

    assert widget._segment_at_sample("engagement", 2) == (2, 4, ENGAGEMENT_VARYING, 1.0)
    assert widget._unreviewed_auto_ranges_for_track("engagement") == [(1, 2), (4, 7)]
    widget.close()


def test_label_tracks_cursor_sync_repaints_only_when_pixel_changes() -> None:
    _app()
    widget = _CountingLabelTracksWidget()
    widget.resize(200, 90)
    widget.set_view_range(0.0, 100.0)
    widget.set_plot_viewport_x_bounds(20, 120)
    widget.update_count = 0

    widget.set_synced_time_cursor(10.0)
    widget.set_synced_time_cursor(10.1)
    assert widget.update_count == 1

    widget.set_synced_time_cursor(12.0)
    assert widget.update_count == 2
    widget.close()


def test_label_tracks_unchanged_view_state_does_not_request_repaint() -> None:
    _app()
    widget = _CountingLabelTracksWidget()
    widget.set_view_range(0.0, 100.0)
    widget.set_selection((10, 20))
    widget.set_pending_anchor(15)
    widget.update_count = 0

    widget.set_view_range(0.0, 100.0)
    widget.set_selection((10, 20))
    widget.set_pending_anchor(15)

    assert widget.update_count == 0
    widget.close()


def test_label_tracks_left_click_requests_clicked_segment_selection() -> None:
    app = _app()
    widget = LabelTracksWidget()
    n_samples = 8
    document = SimpleNamespace(
        fs=1.0,
        total_duration_s=float(n_samples),
        signal_x=np.zeros(n_samples, dtype=float),
        engagement_labels=np.array(
            [
                ENGAGEMENT_UNKNOWN,
                ENGAGEMENT_STEADY,
                ENGAGEMENT_STEADY,
                ENGAGEMENT_STEADY,
                ENGAGEMENT_VARYING,
                ENGAGEMENT_VARYING,
                ENGAGEMENT_VARYING,
                ENGAGEMENT_UNKNOWN,
            ],
            dtype=int,
        ),
        engagement_confidence=np.ones(n_samples, dtype=float),
        engagement_source=np.zeros(n_samples, dtype=np.int8),
        engagement_review_status=np.zeros(n_samples, dtype=np.int8),
        stability_labels=np.full(n_samples, STABILITY_STABLE, dtype=int),
        stability_confidence=np.ones(n_samples, dtype=float),
        stability_source=np.zeros(n_samples, dtype=np.int8),
        stability_review_status=np.zeros(n_samples, dtype=np.int8),
    )
    selected: list[tuple[str, int, int]] = []
    widget.segmentSelectionRequested.connect(
        lambda track, start, end: selected.append((track, int(start), int(end)))
    )
    widget.resize(200, 90)
    widget.set_document(document)
    widget.set_view_range(0.0, float(n_samples))
    widget.set_plot_viewport_x_bounds(20, 120)
    widget.show()
    app.processEvents()
    _rpm_rect, engagement_rect, _stability_rect, _status_rect = widget._layout_rects()

    QtTest.QTest.mouseClick(
        widget,
        QtCore.Qt.MouseButton.LeftButton,
        QtCore.Qt.KeyboardModifier.NoModifier,
        QtCore.QPoint(45, engagement_rect.center().y()),
    )

    assert selected == [("engagement", 1, 4)]
    widget.close()


def test_label_tracks_rpm_lane_is_informational_above_process_track() -> None:
    app = _app()
    widget = LabelTracksWidget()
    n_samples = 200
    document = SimpleNamespace(
        fs=100.0,
        rpm=600.0,
        total_duration_s=2.0,
        signal_x=np.zeros(n_samples, dtype=float),
        tooth_frequency_profile={
            "rev_starts": np.array([0, 50], dtype=int),
            "rev_ends": np.array([50, 100], dtype=int),
            "center_samples": np.array([25.0, 75.0], dtype=float),
            "center_times_s": np.array([0.25, 0.75], dtype=float),
            "rotation_hz": np.array([10.0, 10.0], dtype=float),
            "tooth_hz": np.array([40.0, 40.0], dtype=float),
        },
        engagement_labels=np.full(n_samples, ENGAGEMENT_STEADY, dtype=int),
        engagement_confidence=np.ones(n_samples, dtype=float),
        engagement_source=np.zeros(n_samples, dtype=np.int8),
        engagement_review_status=np.zeros(n_samples, dtype=np.int8),
        stability_labels=np.full(n_samples, STABILITY_STABLE, dtype=int),
        stability_confidence=np.ones(n_samples, dtype=float),
        stability_source=np.zeros(n_samples, dtype=np.int8),
        stability_review_status=np.zeros(n_samples, dtype=np.int8),
    )
    selected: list[tuple[str, int, int]] = []
    widget.segmentSelectionRequested.connect(
        lambda track, start, end: selected.append((track, int(start), int(end)))
    )
    widget.resize(240, 110)
    widget.set_document(document)
    widget.set_view_range(0.0, 2.0)
    widget.set_plot_viewport_x_bounds(30, 180)
    widget.show()
    app.processEvents()

    rpm_rect, engagement_rect, stability_rect, _status_rect = widget._layout_rects()
    assert rpm_rect.bottom() < engagement_rect.top()
    assert engagement_rect.bottom() < stability_rect.top()
    assert np.allclose(widget._rpm_values_for_samples(np.array([25.0, 150.0])), [600.0, 0.0])
    sample_positions = np.linspace(0.0, float(n_samples - 1), 4)
    points = widget._rpm_line_points(
        rpm_rect,
        sample_positions,
        np.array([600.0, 600.0, 300.0, 0.0]),
    )
    assert len(points) == 4
    assert abs(points[0].y() - points[1].y()) <= 1e-9
    assert points[2].y() > points[1].y()
    assert points[3].y() > points[2].y()
    assert abs(points[3].y() - float(rpm_rect.bottom() - 2)) <= 1e-9
    assert widget._rpm_line_path(
        rpm_rect,
        sample_positions,
        np.array([600.0, 600.0, 300.0, 0.0]),
    ).elementCount() == 4
    subtle_points = widget._rpm_line_points(
        rpm_rect,
        sample_positions,
        np.array([600.0, 595.0, 590.0, 0.0]),
    )
    assert subtle_points[0].y() < subtle_points[1].y() < subtle_points[2].y()
    assert subtle_points[3].y() > subtle_points[2].y()

    message, _status_key = widget._format_rpm_status_and_key(150)
    assert "0 rpm" in message
    assert "spindle stopped" in message

    QtTest.QTest.mouseClick(
        widget,
        QtCore.Qt.MouseButton.LeftButton,
        QtCore.Qt.KeyboardModifier.NoModifier,
        rpm_rect.center(),
    )

    assert selected == []
    widget.close()


def test_label_tracks_rpm_points_keep_absolute_time_when_view_extends_past_data() -> None:
    _app()
    widget = LabelTracksWidget()
    widget.document = SimpleNamespace(fs=100.0)
    widget.set_view_range(-1.0, 3.0)
    rpm_rect = QtCore.QRect(20, 0, 100, 18)
    sample_positions = np.array([0.0, 100.0, 199.0])

    points = widget._rpm_line_points(
        rpm_rect,
        sample_positions,
        np.array([600.0, 590.0, 580.0]),
    )

    expected_x = [
        widget._time_to_x(float(sample / widget.document.fs), rpm_rect)
        for sample in sample_positions
    ]
    assert [point.x() for point in points] == expected_x
    assert points[0].x() > rpm_rect.left()
    assert points[-1].x() < rpm_rect.right()
    widget.close()


def test_label_tracks_rpm_render_cache_keeps_overscrolled_data_at_absolute_time() -> None:
    _app()
    widget = LabelTracksWidget()
    n_samples = 200
    document = SimpleNamespace(
        fs=100.0,
        rpm=600.0,
        total_duration_s=2.0,
        signal_x=np.zeros(n_samples, dtype=float),
        tooth_frequency_profile={
            "rev_starts": np.array([0, 50, 100, 150], dtype=int),
            "rev_ends": np.array([50, 100, 150, 200], dtype=int),
            "center_samples": np.array([25.0, 75.0, 125.0, 175.0]),
            "rotation_hz": np.full(4, 10.0),
            "tooth_hz": np.full(4, 40.0),
        },
    )
    widget.set_document(document)
    widget.set_view_range(-1.0, 3.0)
    rect = QtCore.QRect(20, 0, 400, 18)

    first = widget._visible_rpm_samples_and_values(rect)
    second = widget._visible_rpm_samples_and_values(rect)

    assert first is not None
    assert second is not None
    samples, rpm_values = first
    assert np.all(samples >= 0.0)
    assert np.all(samples < n_samples)
    assert first[0] is second[0]
    assert first[1] is second[1]
    points = widget._rpm_line_points(rect, samples, rpm_values)
    measurement_left = widget._time_to_x(0.0, rect)
    measurement_right = widget._time_to_x(document.total_duration_s, rect)
    assert points[0].x() >= measurement_left
    assert points[-1].x() <= measurement_right
    assert measurement_left > rect.left()
    assert measurement_right < rect.right()
    widget.close()
