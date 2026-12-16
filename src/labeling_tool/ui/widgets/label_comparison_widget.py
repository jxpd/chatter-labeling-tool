# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Widgets and metric helpers for comparing multiple label sources.

The comparison page uses these classes for source-agnostic views. The editable
workspace state, saved user labels, and live algorithm results are normalized
into ``ComparisonSourceView``.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from labeling_tool.label_schema import (
    ENGAGEMENT_UNKNOWN,
    LABEL_SOURCE_IMPORTED,
    STABILITY_NA,
    migrate_legacy_labels_to_tracks,
)
from labeling_tool.label_state import UNLABELED_LABEL_ID
from labeling_tool.services.label_source_engine import (
    CURRENT_LABEL_SOURCE_ID,
    format_label_source_result_display_name,
)
from labeling_tool.ui.label_display import (
    is_empty_track_label,
    label_name,
    label_track_display,
    normalize_label_track,
)
from labeling_tool.ui.constants import (
    SYNCED_TIME_CURSOR_COLOR,
    SYNCED_TIME_CURSOR_WIDTH,
)
from labeling_tool.ui.widgets.plot_utils import build_label_segments


COMPARISON_TRACK_OPTIONS = ("stability", "engagement")
DISAGREEMENT_COLOR = "#d64545"
AGREEMENT_COLOR = "#2f8f46"
PARTIAL_AGREEMENT_COLOR = "#d1a000"


@dataclass(frozen=True)
class ComparisonSourceView:
    """Resolved labels for one source on one comparison track."""

    source_id: str
    display_name: str
    role_text: str
    labels: np.ndarray
    confidence: np.ndarray
    meta: dict = field(default_factory=dict)


@dataclass(frozen=True)
class SourceSummary:
    """Per-source statistics used by the side panel."""

    source_name: str
    sample_count: int
    segment_count: int
    duration_s: float
    label_counts: dict[int, int]
    label_duration_s: dict[int, float]
    label_share_pct: dict[int, float]
    avg_confidence: float | None


@dataclass(frozen=True)
class PairwiseAgreement:
    """Pairwise agreement statistics for two normalized source arrays."""

    source_a: str
    source_b: str
    sample_count: int
    agreement_count: int
    agreement_pct: float
    kappa: float | None


@dataclass(frozen=True)
class DisagreementInterval:
    """A contiguous interval where at least two compared sources disagree."""

    start_sample: int
    end_sample: int
    duration_s: float
    labels_by_source: dict[str, int]


@dataclass(frozen=True)
class LabelComparisonStats:
    """Complete statistics bundle for the current comparison selection."""

    source_summaries: list[SourceSummary]
    pairwise_agreement: list[PairwiseAgreement]
    disagreement_intervals: list[DisagreementInterval]


def normalize_comparison_track(track: str | None) -> str:
    """Return the supported comparison track key."""

    normalized = normalize_label_track(track)
    return normalized if normalized in COMPARISON_TRACK_OPTIONS else "stability"


def comparison_track_title(track: str | None) -> str:
    """Return the user-facing track name for the comparison controls."""

    return label_track_display(normalize_comparison_track(track)).title


def _resample_to_length(values, target_length: int, *, dtype, fill_value):
    """Resize source arrays defensively while preserving source semantics."""

    target_length = max(0, int(target_length))
    arr = np.asarray(values, dtype=dtype).ravel()
    if target_length <= 0:
        return np.asarray([], dtype=dtype)
    if arr.size == target_length:
        return arr.copy()
    if arr.size <= 0:
        return np.full(target_length, fill_value, dtype=dtype)
    if arr.size == 1:
        return np.full(target_length, arr[0], dtype=dtype)

    x_old = np.linspace(0.0, 1.0, arr.size)
    x_new = np.linspace(0.0, 1.0, target_length)
    resized = np.interp(x_new, x_old, arr.astype(float))
    if np.issubdtype(np.dtype(dtype), np.integer):
        resized = np.rint(resized)
    return np.asarray(resized, dtype=dtype)


def _empty_label_for_track(track: str) -> int:
    if track == "stability":
        return STABILITY_NA
    if track == "engagement":
        return ENGAGEMENT_UNKNOWN
    return UNLABELED_LABEL_ID


def _descriptor_role_text(descriptor) -> str:
    role = getattr(descriptor, "role", None)
    if role is None:
        return "Current State"
    return str(role).replace("_", " ").title()


def build_comparison_source_view(document, source_result, label_track: str) -> ComparisonSourceView:
    """Normalize a resolved label source into the selected comparison track.

    Saved and imported sources may still be stored as the historical flat label
    axis.  For Stability/Engagement comparison, those arrays are converted using
    the central schema migration helper so the UI uses the same semantics as
    import/export and saved-file loading.
    """

    track = normalize_comparison_track(label_track)
    descriptor = source_result.descriptor
    target_length = len(document.signal_x) if document is not None else len(source_result.labels)

    if descriptor.source_id == CURRENT_LABEL_SOURCE_ID and document is not None:
        if track == "stability" and hasattr(document, "stability_labels"):
            labels = np.asarray(document.stability_labels, dtype=int)
            confidence = np.asarray(document.stability_confidence, dtype=float)
        elif track == "engagement" and hasattr(document, "engagement_labels"):
            labels = np.asarray(document.engagement_labels, dtype=int)
            confidence = np.asarray(document.engagement_confidence, dtype=float)
        else:
            labels = np.asarray(source_result.labels, dtype=int)
            confidence = np.asarray(source_result.confidence, dtype=float)
    else:
        tracks = dict(getattr(source_result, "meta", {}) or {}).get("label_tracks")
        if tracks is None:
            tracks = migrate_legacy_labels_to_tracks(
                source_result.labels,
                source_result.confidence,
                source=LABEL_SOURCE_IMPORTED,
            )
        if track == "stability":
            labels = np.asarray(tracks.stability, dtype=int)
            confidence = np.asarray(tracks.stability_confidence, dtype=float)
        else:
            labels = np.asarray(tracks.engagement, dtype=int)
            confidence = np.asarray(tracks.engagement_confidence, dtype=float)

    empty_label = _empty_label_for_track(track)
    labels = _resample_to_length(labels, target_length, dtype=int, fill_value=empty_label)
    confidence = _resample_to_length(confidence, target_length, dtype=float, fill_value=0.0)
    return ComparisonSourceView(
        source_id=descriptor.source_id,
        display_name=format_label_source_result_display_name(source_result),
        role_text=_descriptor_role_text(descriptor),
        labels=labels,
        confidence=confidence,
        meta=dict(getattr(source_result, "meta", {}) or {}),
    )


def common_comparison_length(sources: list[ComparisonSourceView]) -> int:
    """Return the sample count shared by all selected sources."""

    if not sources:
        return 0
    return min(int(source.labels.size) for source in sources)


def _pairwise_kappa(reference: np.ndarray, candidate: np.ndarray) -> float | None:
    n = min(reference.size, candidate.size)
    if n <= 0:
        return None
    ref = np.asarray(reference[:n], dtype=int)
    cand = np.asarray(candidate[:n], dtype=int)
    labels = sorted(set(ref.tolist()) | set(cand.tolist()))
    if not labels:
        return None
    observed = float(np.mean(ref == cand))
    expected = 0.0
    for label_id in labels:
        expected += float(np.mean(ref == label_id) * np.mean(cand == label_id))
    if expected >= 1.0:
        return 1.0 if observed >= 1.0 else None
    return float((observed - expected) / (1.0 - expected))


def build_confusion_matrix(
    reference: ComparisonSourceView,
    candidate: ComparisonSourceView,
) -> tuple[list[int], np.ndarray]:
    """Build a label-id confusion matrix for reference rows and candidate columns."""

    n = min(reference.labels.size, candidate.labels.size)
    ref = np.asarray(reference.labels[:n], dtype=int)
    cand = np.asarray(candidate.labels[:n], dtype=int)
    label_ids = sorted(set(ref.tolist()) | set(cand.tolist()))
    index_by_label = {label_id: index for index, label_id in enumerate(label_ids)}
    matrix = np.zeros((len(label_ids), len(label_ids)), dtype=int)
    for ref_label, cand_label in zip(ref.tolist(), cand.tolist()):
        matrix[index_by_label[int(ref_label)], index_by_label[int(cand_label)]] += 1
    return label_ids, matrix


def build_label_comparison_stats(
    sources: list[ComparisonSourceView],
    *,
    fs: float,
    label_track: str,
) -> LabelComparisonStats:
    """Calculate source summaries, pairwise agreement, and disagreement intervals."""

    if not sources:
        return LabelComparisonStats([], [], [])
    track = normalize_comparison_track(label_track)
    fs_value = float(fs) if fs and fs > 0 else 1.0
    n = common_comparison_length(sources)
    source_summaries: list[SourceSummary] = []
    for source in sources:
        labels = np.asarray(source.labels[:n], dtype=int)
        confidence = np.asarray(source.confidence[:n], dtype=float)
        label_counts = {int(label_id): int(np.sum(labels == label_id)) for label_id in sorted(set(labels.tolist()))}
        label_duration_s = {
            label_id: float(count / fs_value)
            for label_id, count in label_counts.items()
        }
        duration_s = float(n / fs_value)
        label_share_pct = {
            label_id: (float(count / n) * 100.0 if n else 0.0)
            for label_id, count in label_counts.items()
        }
        source_summaries.append(
            SourceSummary(
                source_name=source.display_name,
                sample_count=n,
                segment_count=len(build_label_segments(labels, confidence, include_confidence_boundaries=False)),
                duration_s=duration_s,
                label_counts=label_counts,
                label_duration_s=label_duration_s,
                label_share_pct=label_share_pct,
                avg_confidence=float(np.mean(confidence)) if confidence.size else None,
            )
        )

    pairwise: list[PairwiseAgreement] = []
    for left_index, source_a in enumerate(sources):
        for source_b in sources[left_index + 1:]:
            labels_a = np.asarray(source_a.labels[:n], dtype=int)
            labels_b = np.asarray(source_b.labels[:n], dtype=int)
            agreement = int(np.sum(labels_a == labels_b)) if n else 0
            pairwise.append(
                PairwiseAgreement(
                    source_a=source_a.display_name,
                    source_b=source_b.display_name,
                    sample_count=n,
                    agreement_count=agreement,
                    agreement_pct=(agreement / n * 100.0) if n else 0.0,
                    kappa=_pairwise_kappa(labels_a, labels_b),
                )
            )

    disagreements: list[DisagreementInterval] = []
    if len(sources) >= 2 and n > 0:
        stacked = np.vstack([np.asarray(source.labels[:n], dtype=int) for source in sources])
        disagreement_mask = np.any(stacked != stacked[0, :], axis=0)
        changes = np.where(np.diff(disagreement_mask.astype(int)) != 0)[0] + 1
        boundaries = [0] + changes.tolist() + [n]
        for start, end in zip(boundaries[:-1], boundaries[1:]):
            if not bool(disagreement_mask[start]):
                continue
            labels_by_source = {
                source.display_name: int(source.labels[start])
                for source in sources
            }
            disagreements.append(
                DisagreementInterval(
                    start_sample=int(start),
                    end_sample=int(end),
                    duration_s=float((end - start) / fs_value),
                    labels_by_source=labels_by_source,
                )
            )

    return LabelComparisonStats(source_summaries, pairwise, disagreements)


class LabelComparisonTimelineWidget(QtWidgets.QWidget):
    """Aligned Gantt-style lanes for selected comparison sources.

    Visual conventions mirror :class:`LabelTracksWidget` from the dashboard:

    * Lane backgrounds use ``#f4f4f4``; the frame is ``#c9c9c9``.
    * Per-segment alpha scales with the source's confidence (same curve as
      the dashboard track widget) so weak labels look faded.
    * The active selection is a red 2-pixel border across all lanes, with no
      fill - identical to the dashboard's selection style.
    * The synced time cursor is a thin dashed line drawn under the user's
      crosshair.

    The widget supports a single optional "preview" lane drawn at the very
    top, separated from the regular lanes by a small gap. This is used by
    the comparison page to give visual feedback for the bottom source
    preview list.
    """

    DEFAULT_STATUS_TEXT = "Select sources above to compare labels on the shared time axis."
    segmentRangeSelected = QtCore.Signal(int, int)

    # Layout constants - kept in sync with the dashboard's LabelTracksWidget
    # so the two pages look visually consistent.
    LANE_LABEL_WIDTH = 168
    LANE_HEIGHT = 20
    LANE_GAP = 8
    PREVIEW_GAP = 14  # extra spacing between preview lane and source lanes

    def __init__(self, parent=None):
        super().__init__(parent)
        self.document = None
        self._sources: list[ComparisonSourceView] = []
        self._preview_source: ComparisonSourceView | None = None
        self._label_track = "stability"
        self._view_range = (0.0, 1.0)
        self._selection: tuple[int, int] | None = None
        self._plot_x_bounds: tuple[int, int] | None = None
        self._synced_time_s: float | None = None
        self._status_text = self.DEFAULT_STATUS_TEXT
        self.setMinimumHeight(180)
        self.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)
        self.setMouseTracking(True)

    def set_document(self, document) -> None:
        self.document = document
        if document is None:
            self._view_range = (0.0, 1.0)
            self._selection = None
            self._plot_x_bounds = None
            self._synced_time_s = None
        else:
            self._view_range = (0.0, max(1e-9, float(document.total_duration_s)))
        self.update()

    def set_sources(self, sources: list[ComparisonSourceView], label_track: str) -> None:
        self._sources = list(sources)
        self._label_track = normalize_comparison_track(label_track)
        self._update_minimum_height()
        self.update()

    def set_preview_source(self, preview: ComparisonSourceView | None) -> None:
        """Pin an optional preview lane to the top of the widget."""

        self._preview_source = preview
        self._update_minimum_height()
        self.update()

    def set_view_range(self, start_s: float, end_s: float) -> None:
        start = float(start_s)
        end = float(end_s)
        if not np.isfinite(start) or not np.isfinite(end):
            return
        if end <= start:
            end = start + 1e-9
        self._view_range = (start, end)
        self.update()

    def set_selection(self, selection: tuple[int, int] | None) -> None:
        self._selection = selection
        self.update()

    def set_pending_anchor(self, _sample_idx: int | None) -> None:
        # The comparison lanes are read-only, so free-mode anchors stay on the plot.
        self.update()

    def set_boundary_mode(self, _mode: str) -> None:
        self.update()

    def set_plot_viewport_x_bounds(self, left: int, right: int) -> None:
        next_bounds = (int(left), int(right))
        if next_bounds == self._plot_x_bounds:
            return
        self._plot_x_bounds = next_bounds
        self.update()

    def data_viewport_x_bounds(self) -> tuple[int, int] | None:
        preview_rect, lane_rects, _status_rect = self._layout_lanes()
        rect = preview_rect if preview_rect is not None else (lane_rects[0] if lane_rects else None)
        if rect is None:
            return None
        left = int(rect.left())
        right = int(rect.left() + rect.width())
        if right <= left:
            return None
        return left, right

    def data_x_to_viewport_x(self, time_s: float) -> int | None:
        preview_rect, lane_rects, _status_rect = self._layout_lanes()
        rect = preview_rect if preview_rect is not None else (lane_rects[0] if lane_rects else None)
        if rect is None:
            return None
        return int(self._time_to_x(float(time_s), rect))

    def set_synced_time_cursor(self, time_s: float) -> None:
        self._synced_time_s = float(time_s)
        self.update()

    def clear_synced_time_cursor(self) -> None:
        self._synced_time_s = None
        self.update()

    def clear_hover_status(self) -> None:
        self._status_text = self.DEFAULT_STATUS_TEXT
        self.update()

    def set_hover_sample(self, _track_key: str, sample_idx: int) -> None:
        if self.document is None:
            self.clear_hover_status()
            return
        time_s = float(sample_idx / self.document.fs) if self.document.fs > 0 else 0.0
        self._status_text = f"t={time_s:.4f}s"
        self.update()

    def _update_minimum_height(self) -> None:
        """Resize the widget so every lane has a guaranteed slot.

        The widget is allowed to grow vertically when many lanes are added,
        with the parent layout / scroll area deciding how much vertical
        space to expose to the user.
        """

        lane_count = max(1, len(self._sources))
        if len(self._sources) >= 2:
            lane_count += 1  # disagreement lane
        if self._preview_source is not None:
            lane_count += 1  # pinned preview lane
        total_height = 32 + lane_count * (self.LANE_HEIGHT + self.LANE_GAP)
        if self._preview_source is not None:
            total_height += self.PREVIEW_GAP
        self.setMinimumHeight(total_height)

    def paintEvent(self, event) -> None:  # noqa: N802
        _ = event
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, False)
        painter.fillRect(self.rect(), QtGui.QColor("#ffffff"))

        preview_rect, lane_rects, status_rect = self._layout_lanes()
        all_rects: list[QtCore.QRect] = []
        if preview_rect is not None:
            all_rects.append(preview_rect)
        all_rects.extend(lane_rects)
        self._draw_time_axis(painter, all_rects)
        if self.document is None:
            self._draw_status_text(painter, status_rect, "No measurement loaded.")
            painter.end()
            return

        # Preview lane (top, optional).
        if preview_rect is not None and self._preview_source is not None:
            self._draw_lane_label(
                painter,
                f"Preview: {self._preview_source.display_name}",
                preview_rect,
                bold=True,
            )
            self._draw_lane_frame(painter, preview_rect)
            self._draw_source_segments(painter, preview_rect, self._preview_source)

        # Regular source lanes.
        for source, rect in zip(self._sources, lane_rects):
            self._draw_lane_label(painter, source.display_name, rect)
            self._draw_lane_frame(painter, rect)
            self._draw_source_segments(painter, rect, source)

        # Trailing disagreement lane when 2+ sources are compared.
        if len(self._sources) >= 2 and len(lane_rects) > len(self._sources):
            disagreement_rect = lane_rects[-1]
            self._draw_lane_label(painter, "Disagreement", disagreement_rect)
            self._draw_lane_frame(painter, disagreement_rect)
            self._draw_disagreement_lane(painter, disagreement_rect)

        self._draw_selection(painter, all_rects)
        self._draw_synced_time_cursor(painter, all_rects)
        self._draw_status_text(painter, status_rect, self._status_text)
        painter.end()

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if self.document is None or event.button() != QtCore.Qt.MouseButton.LeftButton:
            super().mousePressEvent(event)
            return
        pos = event.position().toPoint() if hasattr(event, "position") else event.pos()
        lane_hit = self._lane_hit_at_position(pos)
        if lane_hit is None:
            super().mousePressEvent(event)
            return

        lane_kind, source, rect = lane_hit
        sample_idx = self._sample_index_for_x(pos.x(), rect)
        if lane_kind == "disagreement":
            interval = self._disagreement_interval_at_sample(sample_idx)
            if interval is None:
                super().mousePressEvent(event)
                return
            start, end, disagreeing = interval
            state = "Disagreement" if disagreeing else "Agreement"
            self._status_text = (
                f"{state} interval selected: "
                f"{start / float(self.document.fs):.4f}s - {end / float(self.document.fs):.4f}s"
            )
            self.segmentRangeSelected.emit(int(start), int(end))
            self.update()
            event.accept()
            return

        segment = self._source_segment_at_sample(source, sample_idx)
        if segment is None:
            super().mousePressEvent(event)
            return
        start, end, label_id, _conf = segment
        display = label_track_display(self._label_track)
        label_text = display.names.get(int(label_id), str(label_id))
        source_name = getattr(source, "display_name", "Source")
        self._status_text = (
            f"{source_name}: {label_text} selected | "
            f"{start / float(self.document.fs):.4f}s - {end / float(self.document.fs):.4f}s"
        )
        self.segmentRangeSelected.emit(int(start), int(end))
        self.update()
        event.accept()

    def _layout_lanes(self) -> tuple[QtCore.QRect | None, list[QtCore.QRect], QtCore.QRect]:
        """Compute lane rectangles.

        Returns ``(preview_rect, lane_rects, status_rect)`` where
        ``preview_rect`` is ``None`` when no preview source is pinned.

        The left edge of every lane is locked to the overview plot's data
        viewport (``_plot_x_bounds``) when one was provided, so the lanes
        line up pixel-perfectly with the acceleration trace above. The
        fallback (no bounds) uses :pyattr:`LANE_LABEL_WIDTH` as a sensible
        default gutter.
        """

        top = 8
        lane_height = self.LANE_HEIGHT
        lane_gap = self.LANE_GAP
        right_pad = 8
        if self._plot_x_bounds is not None and self._plot_x_bounds[1] <= self.width():
            left = max(0, int(self._plot_x_bounds[0]))
            right = max(left + 1, min(int(self._plot_x_bounds[1]), self.width()))
        else:
            left = self.LANE_LABEL_WIDTH
            right = self.width() - right_pad
        lane_width = max(1, right - left)

        preview_rect: QtCore.QRect | None = None
        cursor_y = top
        if self._preview_source is not None:
            preview_rect = QtCore.QRect(left, cursor_y, lane_width, lane_height)
            cursor_y = preview_rect.bottom() + self.PREVIEW_GAP

        lane_count = max(1, len(self._sources))
        if len(self._sources) >= 2:
            lane_count += 1
        lane_rects: list[QtCore.QRect] = []
        for index in range(lane_count):
            rect_top = cursor_y + index * (lane_height + lane_gap)
            lane_rects.append(QtCore.QRect(left, rect_top, lane_width, lane_height))

        bottom_anchor = lane_rects[-1].bottom() if lane_rects else cursor_y
        status_top = bottom_anchor + 6
        status_rect = QtCore.QRect(8, status_top, max(1, self.width() - 16), max(16, self.height() - status_top - 4))
        return preview_rect, lane_rects, status_rect

    def _time_to_x(self, time_s: float, rect: QtCore.QRect) -> int:
        start_s, end_s = self._view_range
        span = max(1e-9, float(end_s) - float(start_s))
        rel = (float(time_s) - float(start_s)) / span
        return int(round(rect.left() + rel * rect.width()))

    def _sample_index_for_x(self, x_pos: int, rect: QtCore.QRect) -> int:
        if self.document is None or self.document.fs <= 0:
            return 0
        start_s, end_s = self._view_range
        rel = (float(x_pos) - float(rect.left())) / max(1.0, float(rect.width()))
        time_s = max(float(start_s), min(float(end_s), float(start_s) + rel * (float(end_s) - float(start_s))))
        signal_x = getattr(self.document, "signal_x", None)
        n_samples = len(signal_x) if signal_x is not None else 0
        return max(0, min(max(0, n_samples - 1), int(round(time_s * float(self.document.fs)))))

    def _lane_hit_at_position(
        self,
        pos: QtCore.QPoint,
    ) -> tuple[str, ComparisonSourceView | None, QtCore.QRect] | None:
        preview_rect, lane_rects, _status_rect = self._layout_lanes()
        if preview_rect is not None and self._preview_source is not None and preview_rect.contains(pos):
            return "source", self._preview_source, preview_rect

        for index, source in enumerate(self._sources):
            if index >= len(lane_rects):
                break
            rect = lane_rects[index]
            if rect.contains(pos):
                return "source", source, rect

        if len(self._sources) >= 2 and len(lane_rects) > len(self._sources):
            disagreement_rect = lane_rects[-1]
            if disagreement_rect.contains(pos):
                return "disagreement", None, disagreement_rect
        return None

    @staticmethod
    def _source_segment_at_sample(
        source: ComparisonSourceView | None,
        sample_idx: int,
    ) -> tuple[int, int, int, float] | None:
        if source is None:
            return None
        labels = np.asarray(source.labels, dtype=int)
        confidence = np.asarray(source.confidence, dtype=float)
        if labels.size <= 0:
            return None
        sample = max(0, min(labels.size - 1, int(sample_idx)))
        for start, end, label_id, conf in build_label_segments(
            labels,
            confidence,
            include_confidence_boundaries=False,
        ):
            if int(start) <= sample < int(end):
                return int(start), int(end), int(label_id), float(conf)
        return None

    def _disagreement_interval_at_sample(self, sample_idx: int) -> tuple[int, int, bool] | None:
        if len(self._sources) < 2:
            return None
        n = common_comparison_length(self._sources)
        if n <= 0:
            return None
        sample = max(0, min(n - 1, int(sample_idx)))
        stacked = np.vstack([np.asarray(source.labels[:n], dtype=int) for source in self._sources])
        disagreement = np.any(stacked != stacked[0, :], axis=0)
        state = bool(disagreement[sample])
        start = sample
        while start > 0 and bool(disagreement[start - 1]) == state:
            start -= 1
        end = sample + 1
        while end < n and bool(disagreement[end]) == state:
            end += 1
        return int(start), int(end), state

    def _draw_lane_label(
        self,
        painter: QtGui.QPainter,
        text: str,
        lane_rect: QtCore.QRect,
        *,
        bold: bool = False,
    ) -> None:
        label_rect = QtCore.QRect(4, lane_rect.top(), lane_rect.left() - 12, lane_rect.height())
        font = painter.font()
        previous_bold = font.bold()
        if bold:
            font.setBold(True)
            painter.setFont(font)
        metrics = QtGui.QFontMetrics(painter.font())
        elided = metrics.elidedText(str(text), QtCore.Qt.TextElideMode.ElideRight, max(20, label_rect.width()))
        painter.setPen(QtGui.QColor("#333333"))
        painter.drawText(
            label_rect,
            QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignVCenter,
            elided,
        )
        if bold:
            font.setBold(previous_bold)
            painter.setFont(font)

    def _draw_lane_frame(self, painter: QtGui.QPainter, rect: QtCore.QRect) -> None:
        painter.fillRect(rect, QtGui.QColor("#f4f4f4"))
        painter.setPen(QtGui.QPen(QtGui.QColor("#c9c9c9"), 1))
        painter.drawRect(rect.adjusted(0, 0, -1, -1))

    def _draw_source_segments(
        self,
        painter: QtGui.QPainter,
        rect: QtCore.QRect,
        source: ComparisonSourceView,
    ) -> None:
        if self.document is None or self.document.fs <= 0:
            return
        display = label_track_display(self._label_track)
        start_s, end_s = self._view_range
        for start, end, label_id, seg_conf in build_label_segments(
            source.labels,
            source.confidence,
            include_confidence_boundaries=False,
        ):
            seg_start_s = float(start / self.document.fs)
            seg_end_s = float(end / self.document.fs)
            if seg_end_s < start_s or seg_start_s > end_s:
                continue
            x0 = self._time_to_x(max(seg_start_s, start_s), rect)
            x1 = self._time_to_x(min(seg_end_s, end_s), rect)
            if x1 <= x0:
                x1 = x0 + 1
            color = QtGui.QColor(display.colors.get(int(label_id), "#bbbbbb"))
            if is_empty_track_label(label_id, self._label_track):
                # Empty/NA segments stay faded so the eye is drawn to the real labels.
                color.setAlpha(95)
            else:
                # Same alpha curve as the dashboard's LabelTracksWidget so the
                # two pages render label confidence consistently.
                alpha = max(55, min(230, int(70 + 160 * max(0.0, min(1.0, float(seg_conf))))))
                color.setAlpha(alpha)
            painter.fillRect(QtCore.QRect(x0, rect.top() + 1, x1 - x0, rect.height() - 2), color)
            # Draw the label name inside the segment when there's enough room,
            # again mirroring the dashboard behaviour.
            if (x1 - x0) > 64 and not is_empty_track_label(label_id, self._label_track):
                painter.setPen(QtGui.QColor("#202020"))
                painter.drawText(
                    QtCore.QRect(x0 + 4, rect.top(), x1 - x0 - 8, rect.height()),
                    QtCore.Qt.AlignmentFlag.AlignLeft | QtCore.Qt.AlignmentFlag.AlignVCenter,
                    display.names.get(int(label_id), str(label_id)),
                )

    def _draw_disagreement_lane(self, painter: QtGui.QPainter, rect: QtCore.QRect) -> None:
        if self.document is None or self.document.fs <= 0:
            return
        n = common_comparison_length(self._sources)
        if n <= 0:
            return
        stacked = np.vstack([np.asarray(source.labels[:n], dtype=int) for source in self._sources])
        disagreement = np.any(stacked != stacked[0, :], axis=0)
        boundaries = [0] + (np.where(np.diff(disagreement.astype(int)) != 0)[0] + 1).tolist() + [n]
        start_s, end_s = self._view_range
        for start, end in zip(boundaries[:-1], boundaries[1:]):
            seg_start_s = float(start / self.document.fs)
            seg_end_s = float(end / self.document.fs)
            if seg_end_s < start_s or seg_start_s > end_s:
                continue
            x0 = self._time_to_x(max(seg_start_s, start_s), rect)
            x1 = self._time_to_x(min(seg_end_s, end_s), rect)
            if x1 <= x0:
                x1 = x0 + 1
            color = QtGui.QColor(DISAGREEMENT_COLOR if bool(disagreement[start]) else AGREEMENT_COLOR)
            color.setAlpha(210 if bool(disagreement[start]) else 80)
            painter.fillRect(QtCore.QRect(x0, rect.top() + 1, x1 - x0, rect.height() - 1), color)

    def _draw_selection(self, painter: QtGui.QPainter, lane_rects: list[QtCore.QRect]) -> None:
        """Draw the current selection as a red 2-pixel border, same as the dashboard."""

        if self.document is None or self._selection is None or not lane_rects or self.document.fs <= 0:
            return
        start_idx, end_idx = self._selection
        top = lane_rects[0].top()
        bottom = lane_rects[-1].bottom()
        x0 = self._time_to_x(float(start_idx / self.document.fs), lane_rects[0])
        x1 = self._time_to_x(float(end_idx / self.document.fs), lane_rects[0])
        rect = QtCore.QRect(min(x0, x1), top, max(1, abs(x1 - x0)), bottom - top)
        painter.setPen(QtGui.QPen(QtGui.QColor("#d64545"), 2))
        painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
        painter.drawRect(rect.adjusted(0, 0, -1, -1))

    def _draw_synced_time_cursor(self, painter: QtGui.QPainter, lane_rects: list[QtCore.QRect]) -> None:
        """Thin dashed cursor mirroring the dashboard's track-widget cursor."""

        if self._synced_time_s is None or not lane_rects:
            return
        top = lane_rects[0].top()
        bottom = lane_rects[-1].bottom()
        x = self._time_to_x(float(self._synced_time_s), lane_rects[0])
        if x < lane_rects[0].left() or x > lane_rects[0].right():
            return
        pen = QtGui.QPen(
            QtGui.QColor(SYNCED_TIME_CURSOR_COLOR),
            SYNCED_TIME_CURSOR_WIDTH,
            QtCore.Qt.PenStyle.DashLine,
        )
        painter.setPen(pen)
        painter.drawLine(x, top, x, bottom)

    def _draw_time_axis(self, painter: QtGui.QPainter, lane_rects: list[QtCore.QRect]) -> None:
        if not lane_rects:
            return
        rect = lane_rects[0]
        painter.setPen(QtGui.QColor("#808080"))
        painter.drawText(
            QtCore.QRect(rect.left(), 0, rect.width(), 8),
            QtCore.Qt.AlignmentFlag.AlignLeft,
            f"{self._view_range[0]:.3f}s",
        )
        painter.drawText(
            QtCore.QRect(rect.left(), 0, rect.width(), 8),
            QtCore.Qt.AlignmentFlag.AlignRight,
            f"{self._view_range[1]:.3f}s",
        )

    def _draw_status_text(self, painter: QtGui.QPainter, rect: QtCore.QRect, text: str) -> None:
        painter.setPen(QtGui.QColor("#444444"))
        font = painter.font()
        font.setPointSize(max(8, font.pointSize() - 1))
        painter.setFont(font)
        painter.drawText(rect, QtCore.Qt.AlignmentFlag.AlignLeft | QtCore.Qt.AlignmentFlag.AlignVCenter, text)


class AgreementTimelineWidget(LabelComparisonTimelineWidget):
    """Compact plot of full/partial disagreement across selected sources."""

    DEFAULT_STATUS_TEXT = (
        "Agreement is green when all selected sources match, orange when partially matching, "
        "and red when at least three sources disagree."
    )

    def paintEvent(self, event) -> None:  # noqa: N802
        _ = event
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, False)
        painter.fillRect(self.rect(), QtGui.QColor("#ffffff"))
        _preview_rect, lane_rects, status_rect = self._layout_lanes()
        rect = (
            lane_rects[0]
            if lane_rects
            else QtCore.QRect(self.LANE_LABEL_WIDTH, 8, max(1, self.width() - self.LANE_LABEL_WIDTH - 8), self.LANE_HEIGHT)
        )
        self._draw_lane_label(painter, "Agreement", rect)
        self._draw_lane_frame(painter, rect)
        self._draw_agreement_segments(painter, rect)
        self._draw_selection(painter, [rect])
        self._draw_synced_time_cursor(painter, [rect])
        self._draw_status_text(painter, status_rect, self._status_text)
        painter.end()

    def _update_minimum_height(self) -> None:
        self.setMinimumHeight(88)

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if self.document is None or event.button() != QtCore.Qt.MouseButton.LeftButton:
            QtWidgets.QWidget.mousePressEvent(self, event)
            return
        pos = event.position().toPoint() if hasattr(event, "position") else event.pos()
        _preview_rect, lane_rects, _status_rect = self._layout_lanes()
        rect = (
            lane_rects[0]
            if lane_rects
            else QtCore.QRect(
                self.LANE_LABEL_WIDTH,
                8,
                max(1, self.width() - self.LANE_LABEL_WIDTH - 8),
                self.LANE_HEIGHT,
            )
        )
        if not rect.contains(pos):
            QtWidgets.QWidget.mousePressEvent(self, event)
            return
        interval = self._disagreement_interval_at_sample(self._sample_index_for_x(pos.x(), rect))
        if interval is None:
            QtWidgets.QWidget.mousePressEvent(self, event)
            return
        start, end, disagreeing = interval
        state = "Disagreement" if disagreeing else "Agreement"
        self._status_text = (
            f"{state} interval selected: "
            f"{start / float(self.document.fs):.4f}s - {end / float(self.document.fs):.4f}s"
        )
        self.segmentRangeSelected.emit(int(start), int(end))
        self.update()
        event.accept()

    def _draw_agreement_segments(self, painter: QtGui.QPainter, rect: QtCore.QRect) -> None:
        if self.document is None or self.document.fs <= 0 or len(self._sources) < 2:
            return
        n = common_comparison_length(self._sources)
        if n <= 0:
            return
        stacked = np.vstack([np.asarray(source.labels[:n], dtype=int) for source in self._sources])
        unique_counts = np.array([len(set(stacked[:, idx].tolist())) for idx in range(n)], dtype=int)
        boundaries = [0] + (np.where(np.diff(unique_counts) != 0)[0] + 1).tolist() + [n]
        start_s, end_s = self._view_range
        for start, end in zip(boundaries[:-1], boundaries[1:]):
            seg_start_s = float(start / self.document.fs)
            seg_end_s = float(end / self.document.fs)
            if seg_end_s < start_s or seg_start_s > end_s:
                continue
            x0 = self._time_to_x(max(seg_start_s, start_s), rect)
            x1 = self._time_to_x(min(seg_end_s, end_s), rect)
            if x1 <= x0:
                x1 = x0 + 1
            if unique_counts[start] <= 1:
                color = QtGui.QColor(AGREEMENT_COLOR)
            elif unique_counts[start] == 2:
                color = QtGui.QColor(PARTIAL_AGREEMENT_COLOR)
            else:
                color = QtGui.QColor(DISAGREEMENT_COLOR)
            color.setAlpha(210)
            painter.fillRect(QtCore.QRect(x0, rect.top() + 1, x1 - x0, rect.height() - 1), color)


class ComparisonStatisticsView(QtWidgets.QWidget):
    """Right-side statistics panel for the currently selected comparison sources.

    Visual layout (top → bottom, separated by a vertical splitter):

    * **Per-Source Segments** - a dropdown selects which source's segments
      are shown in the table below. The table mirrors the dashboard's
      segment statistics view (``#, Label, Confidence, Start, End, Duration``).
    * **Disagreement Intervals** - a 3-column table (``Samples``,
      ``Duration``, ``Sources``) listing the intervals where at least two
      sources disagree.

    Clicking a row in either table emits :pysig:`segmentRangeSelected` with
    the underlying ``(start_sample, end_sample)`` so the Comparison page can
    apply it as the active selection on the Gantt view.

    The side-by-side comparison matrix that previously lived inside this
    view is now a top-level tab on the Comparison page (more horizontal
    space, no scrollbar dance).
    """

    # Emitted when the user clicks a row in either inner table. The signal
    # carries half-open ``(start_sample, end_sample)`` indices, ready to be
    # forwarded to :py:meth:`DashboardPage.set_selection`.
    segmentRangeSelected = QtCore.Signal(int, int)

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        self.summary_label = QtWidgets.QLabel("No comparison sources selected.")
        self.summary_label.setWordWrap(True)
        self.summary_label.setStyleSheet("font-weight: 600;")
        layout.addWidget(self.summary_label)

        self._splitter = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        self._splitter.setChildrenCollapsible(False)
        layout.addWidget(self._splitter, stretch=1)

        # ---- Top: per-source segment table with dropdown source picker
        per_source_box = QtWidgets.QGroupBox("Per-Source Segments")
        per_source_layout = QtWidgets.QVBoxLayout(per_source_box)
        per_source_layout.setContentsMargins(6, 6, 6, 6)
        per_source_layout.setSpacing(6)

        source_row = QtWidgets.QHBoxLayout()
        source_row.addWidget(QtWidgets.QLabel("Source:"))
        self._segments_source_combo = QtWidgets.QComboBox()
        self._segments_source_combo.setMinimumWidth(180)
        self._segments_source_combo.currentIndexChanged.connect(
            lambda _idx: self._refresh_segments_table()
        )
        source_row.addWidget(self._segments_source_combo, stretch=1)
        per_source_layout.addLayout(source_row)

        self._segments_table = QtWidgets.QTableWidget(0, 6)
        self._segments_table.setHorizontalHeaderLabels(
            ["#", "Label", "Confidence", "Start [s]", "End [s]", "Duration [s]"]
        )
        self._segments_table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self._segments_table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self._segments_table.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self._segments_table.verticalHeader().setVisible(False)
        self._segments_table.setAlternatingRowColors(True)
        self._segments_table.horizontalHeader().setStretchLastSection(True)
        self._segments_table.horizontalHeader().setSectionResizeMode(0, QtWidgets.QHeaderView.ResizeToContents)
        self._segments_table.horizontalHeader().setSectionResizeMode(1, QtWidgets.QHeaderView.Stretch)
        for column in (2, 3, 4, 5):
            self._segments_table.horizontalHeader().setSectionResizeMode(column, QtWidgets.QHeaderView.ResizeToContents)
        self._segments_table.cellClicked.connect(self._on_segments_row_clicked)
        per_source_layout.addWidget(self._segments_table, stretch=1)
        self._splitter.addWidget(per_source_box)

        # Bottom: disagreement intervals (always visible)
        disagreement_box = QtWidgets.QGroupBox("Disagreement Intervals")
        disagreement_layout = QtWidgets.QVBoxLayout(disagreement_box)
        disagreement_layout.setContentsMargins(6, 6, 6, 6)
        self._disagreement_table = QtWidgets.QTableWidget(0, 3)
        self._disagreement_table.setHorizontalHeaderLabels(["Samples", "Duration", "Sources"])
        self._disagreement_table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self._disagreement_table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self._disagreement_table.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self._disagreement_table.verticalHeader().setVisible(False)
        self._disagreement_table.horizontalHeader().setStretchLastSection(True)
        self._disagreement_table.horizontalHeader().setSectionResizeMode(0, QtWidgets.QHeaderView.ResizeToContents)
        self._disagreement_table.horizontalHeader().setSectionResizeMode(1, QtWidgets.QHeaderView.ResizeToContents)
        self._disagreement_table.cellClicked.connect(self._on_disagreement_row_clicked)
        disagreement_layout.addWidget(self._disagreement_table, stretch=1)
        self._splitter.addWidget(disagreement_box)
        self._disagreement_box = disagreement_box

        # Default split: segments roomy, disagreement compact.
        self._splitter.setStretchFactor(0, 3)
        self._splitter.setStretchFactor(1, 2)
        self._splitter.setSizes([360, 200])

        # Cached state used to render the segments table and to compute the
        # sample range when the user clicks a row.
        self._sources: list[ComparisonSourceView] = []
        self._label_track: str = "stability"
        self._fs: float = 1.0
        # Per-row sample ranges, parallel to the rows in each table.
        self._segments_ranges: list[tuple[int, int]] = []
        self._disagreement_ranges: list[tuple[int, int]] = []

    def set_context(
        self,
        sources: list[ComparisonSourceView],
        *,
        fs: float,
        label_track: str,
    ) -> None:
        track = normalize_comparison_track(label_track)
        self._sources = list(sources)
        self._label_track = track
        self._fs = float(fs) if fs and fs > 0 else 1.0
        self.summary_label.setText(
            f"{comparison_track_title(track)} comparison | {len(sources)} selected source"
            + ("s" if len(sources) != 1 else "")
        )
        self._refresh_source_combo()
        self._refresh_segments_table()
        stats = build_label_comparison_stats(sources, fs=self._fs, label_track=track)
        self._populate_disagreement_table(stats, track, self._fs)

    # Per-source segment table

    def _refresh_source_combo(self) -> None:
        """Re-populate the dropdown, preserving the previous selection by name."""

        previous = self._segments_source_combo.currentText()
        blocker = QtCore.QSignalBlocker(self._segments_source_combo)
        self._segments_source_combo.clear()
        for index, source in enumerate(self._sources):
            self._segments_source_combo.addItem(source.display_name, index)
        # Restore selection by display name when possible; otherwise pick the
        # first entry so the table always reflects something visible.
        target_index = self._segments_source_combo.findText(previous)
        if target_index < 0 and self._segments_source_combo.count() > 0:
            target_index = 0
        if target_index >= 0:
            self._segments_source_combo.setCurrentIndex(target_index)
        del blocker

    def _refresh_segments_table(self) -> None:
        """Re-render the segment table for the source currently in the dropdown."""

        self._segments_table.setRowCount(0)
        self._segments_ranges = []
        index = self._segments_source_combo.currentData()
        if index is None or not self._sources:
            return
        index = int(index)
        if index < 0 or index >= len(self._sources):
            return
        source = self._sources[index]
        segments = build_label_segments(
            source.labels,
            source.confidence,
            include_confidence_boundaries=False,
        )
        display = label_track_display(self._label_track)
        self._segments_table.setRowCount(len(segments))
        for row, (start, end, label_id, conf) in enumerate(segments):
            duration_s = (int(end) - int(start)) / self._fs if self._fs > 0 else 0.0
            values = [
                str(row + 1),
                display.names.get(int(label_id), f"Label {label_id}"),
                f"{float(conf):.2f}",
                f"{float(start) / self._fs:.4f}" if self._fs > 0 else "-",
                f"{float(end) / self._fs:.4f}" if self._fs > 0 else "-",
                f"{duration_s:.4f}",
            ]
            for column, value in enumerate(values):
                item = QtWidgets.QTableWidgetItem(value)
                if column == 1:
                    item.setForeground(
                        QtGui.QBrush(QtGui.QColor(display.colors.get(int(label_id), "#666666")))
                    )
                item.setTextAlignment(
                    QtCore.Qt.AlignmentFlag.AlignLeft | QtCore.Qt.AlignmentFlag.AlignVCenter
                    if column == 1
                    else QtCore.Qt.AlignmentFlag.AlignCenter
                )
                self._segments_table.setItem(row, column, item)
            self._segments_ranges.append((int(start), int(end)))

    def _on_segments_row_clicked(self, row: int, _column: int) -> None:
        if 0 <= row < len(self._segments_ranges):
            start, end = self._segments_ranges[row]
            self.segmentRangeSelected.emit(int(start), int(end))

    # Disagreement intervals

    def _populate_disagreement_table(
        self,
        stats: LabelComparisonStats,
        label_track: str,  # noqa: ARG002 - kept for API symmetry
        fs: float,  # noqa: ARG002 - already cached on ``self._fs``
    ) -> None:
        intervals = stats.disagreement_intervals
        # Cap the visible rows; pairwise comparison can produce a lot of
        # micro-intervals which would otherwise flood the panel.
        visible = intervals[:200]
        self._disagreement_table.setRowCount(len(visible))
        self._disagreement_ranges = []
        for row, interval in enumerate(visible):
            samples_text = f"{interval.start_sample}-{interval.end_sample}"
            duration_text = f"{interval.duration_s:.3f} s"
            # Only list the sources that actually disagree at this interval -
            # i.e. those whose label differs from the rest. When all sources
            # are involved, the original key list already conveys that.
            disagreeing = self._sources_in_disagreement(interval)
            sources_text = ", ".join(disagreeing) if disagreeing else ", ".join(
                interval.labels_by_source.keys()
            )
            for column, value in enumerate([samples_text, duration_text, sources_text]):
                item = QtWidgets.QTableWidgetItem(value)
                item.setTextAlignment(
                    QtCore.Qt.AlignmentFlag.AlignLeft | QtCore.Qt.AlignmentFlag.AlignVCenter
                )
                self._disagreement_table.setItem(row, column, item)
            self._disagreement_ranges.append((int(interval.start_sample), int(interval.end_sample)))
        if intervals:
            extra = f" ({len(intervals)})"
            if len(intervals) > 200:
                extra = f" ({len(intervals)}, showing 200)"
        else:
            extra = " (none)"
        self._disagreement_box.setTitle(f"Disagreement Intervals{extra}")
        self._disagreement_table.resizeColumnsToContents()

    @staticmethod
    def _sources_in_disagreement(interval: DisagreementInterval) -> list[str]:
        """Return the source names whose label differs from the majority.

        When every source carries the same label except one outlier, only
        that outlier is reported. When multiple labels appear, all
        non-majority sources are listed. If everything is unique, the full
        list is returned.
        """

        items = list(interval.labels_by_source.items())
        labels = [label for _name, label in items]
        if not labels:
            return []
        counter = Counter(labels)
        max_count = max(counter.values())
        majority_labels = {label for label, count in counter.items() if count == max_count}
        # If exactly one label is the majority, list everyone else.
        # If multiple labels tie, list every source that doesn't carry the
        # first-occurring majority label (still informative, never empty).
        if len(majority_labels) == 1:
            majority = next(iter(majority_labels))
            return [name for name, label in items if label != majority]
        majority = items[0][1]
        return [name for name, label in items if label != majority]

    def _on_disagreement_row_clicked(self, row: int, _column: int) -> None:
        if 0 <= row < len(self._disagreement_ranges):
            start, end = self._disagreement_ranges[row]
            self.segmentRangeSelected.emit(int(start), int(end))
