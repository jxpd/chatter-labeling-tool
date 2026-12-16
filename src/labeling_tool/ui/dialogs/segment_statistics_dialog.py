# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Dialog for segment statistics."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import os

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from labeling_tool.label_schema import (
    LABEL_SOURCE_HEURISTIC_AUTO,
)
from labeling_tool.ml.feature_catalog import get_feature_group_label
from labeling_tool.ml.feature_extraction import (
    ModelFeatureSnapshot,
    extract_model_feature_snapshot,
    get_default_model_path,
)
from labeling_tool.core.metric_engine import calculate_segment_statistics
from labeling_tool.ui.background_tasks import (
    get_background_task_manager,
)
from labeling_tool.ui.label_display import (
    has_auto_model_confidence,
    label_boundary_confidence_kind,
    label_arrays_for_document,
    label_color,
    label_name,
    label_source_array_for_document,
    label_track_display,
    normalize_label_track,
)
from labeling_tool.ui.constants import (
    confidence_color_for_human_level,
    confidence_color_for_value,
    format_human_confidence_level,
)
from labeling_tool.ui.performance import (
    build_selection_load_estimate,
    format_count,
    format_duration_s,
    should_defer_detail_refresh,
)
from labeling_tool.ui.widgets.plot_utils import build_label_segments
from labeling_tool.services.machine_identity import project_reference_from_metadata


_DIALOG_ATTR = "_segment_stats_dialog"
SEGMENT_STATISTICS_DEFER_SAMPLE_LIMIT = 8_192


@dataclass(frozen=True)
class _SegmentStatisticsRequest:
    request_id: int
    document: object
    start: int
    end: int
    track_title: str
    scroll_position: tuple[int, int]


class _SegmentStatisticsWorker(QtCore.QObject):
    """Compute segment diagnostics without blocking the GUI thread."""

    finished = QtCore.Signal(object, object, object)
    failed = QtCore.Signal(object, str)

    def __init__(self, request: _SegmentStatisticsRequest, parent=None):
        super().__init__(parent)
        self._request = request

    @staticmethod
    def _array_identity(value) -> tuple | None:
        if value is None:
            return None
        array = np.asarray(value)
        pointer = int(array.__array_interface__["data"][0]) if array.size else 0
        return pointer, tuple(array.shape), str(array.dtype)

    def _resolved_model_path(self) -> str:
        metadata = getattr(self._request.document, "metadata", None)
        metadata = metadata if isinstance(metadata, dict) else {}
        machine_name = str(
            metadata.get("machine")
            or metadata.get("machine_name")
            or ""
        )
        return (
            get_default_model_path(
                machine_name,
                **(
                    {"project_key": project_reference_from_metadata(metadata)}
                    if project_reference_from_metadata(metadata)
                    else {}
                ),
            )
            if machine_name
            else get_default_model_path()
        )

    def _cache_key(self) -> tuple:
        request = self._request
        document = request.document
        fs_value = _document_fs(document)
        if fs_value is None:
            raise ValueError("Segment statistics require a valid sample rate.")
        model_path = self._resolved_model_path()
        try:
            model_stat = os.stat(model_path)
            model_signature = (model_path, int(model_stat.st_size), int(model_stat.st_mtime_ns))
        except OSError:
            model_signature = (model_path, None, None)
        profile = document.tooth_frequency_profile
        return (
            int(request.start),
            int(request.end),
            float(fs_value),
            float(document.rpm or 0.0),
            int(document.num_teeth or 0),
            self._array_identity(document.signal_x),
            self._array_identity(document.signal_y),
            self._array_identity(document.signal_z),
            id(profile),
            model_signature,
        )

    @QtCore.Slot()
    def run(self) -> None:
        request = self._request
        document = request.document
        try:
            fs_value = _document_fs(document)
            if fs_value is None:
                raise ValueError("Segment statistics require a valid sample rate.")
            cache_key = self._cache_key()
            model_path = self._resolved_model_path()
            cache = getattr(document, "_segment_statistics_result_cache", None)
            if not isinstance(cache, OrderedDict):
                cache = OrderedDict()
                setattr(document, "_segment_statistics_result_cache", cache)
            cached = cache.get(cache_key)
            if cached is not None:
                cache.move_to_end(cache_key)
                self.finished.emit(request, cached[0], cached[1])
                return
            stats = calculate_segment_statistics(
                document.signal_x,
                document.signal_y,
                document.signal_z,
                fs_value,
                document.rpm,
                document.num_teeth,
                request.start,
                request.end,
                tooth_frequency_profile=document.tooth_frequency_profile,
            )
            model_snapshot = extract_model_feature_snapshot(
                document.signal_x,
                document.signal_y,
                document.signal_z,
                fs_value,
                document.rpm,
                document.num_teeth,
                request.start,
                request.end,
                model_path=model_path,
            )
        except Exception as exc:  # pragma: no cover - exercised through the GUI failure path.
            self.failed.emit(request, str(exc))
        else:
            cache[cache_key] = (stats, model_snapshot)
            cache.move_to_end(cache_key)
            while len(cache) > 16:
                cache.popitem(last=False)
            self.finished.emit(request, stats, model_snapshot)


def should_defer_segment_statistics(estimate, *, fs: float) -> bool:
    """Limit temporary allocations during interactive selection."""

    return bool(
        int(estimate.sample_count) >= SEGMENT_STATISTICS_DEFER_SAMPLE_LIMIT
        or should_defer_detail_refresh(estimate, fs=fs)
    )


def _document_fs(document) -> float | None:
    try:
        fs_value = float(getattr(document, "fs", 0.0))
    except (TypeError, ValueError):
        return None
    if not np.isfinite(fs_value) or fs_value <= 0.0:
        return None
    return fs_value


def _format_sample_time(sample_idx: int, fs_value: float | None) -> str:
    if fs_value is None:
        return "-"
    return f"{float(sample_idx) / float(fs_value):.4f}"


def _format_stats(stats: dict, model_snapshot: ModelFeatureSnapshot | None = None) -> str:
    lines = []

    def add_header(text: str) -> None:
        lines.append(" " + "-" * len(text))
        lines.append("|" + text + "|")
        lines.append(" " + "-" * len(text))

    def add_row(label: str, value) -> None:
        if value is None:
            lines.append(f"{label:<30} N/A")
        else:
            lines.append(f"{label:<30} {value}")

    def metric_value(metrics: dict | None, *keys: str, default=None):
        payload = metrics or {}
        for key in keys:
            if key in payload:
                return payload.get(key)
        return default

    add_header("General")
    add_row("Duration", f"{stats['duration_s']:.4f} s")
    add_row("Samples", stats["n_samples"])
    add_row("Sample Rate", f"{stats['fs']:.0f} Hz")
    add_row("Nominal RPM", f"{stats['rpm']:.0f}" if stats.get("rpm") is not None else None)

    rpm_mean = stats.get("rpm_mean")
    rpm_min = stats.get("rpm_min")
    rpm_max = stats.get("rpm_max")
    if rpm_mean is None:
        add_row("Avg. RPM Segment", None)
    else:
        rpm_text = f"{rpm_mean:.0f}"
        if rpm_min is not None and rpm_max is not None:
            rpm_text += f" [{rpm_min:.0f}, {rpm_max:.0f}]"
        add_row("Avg. RPM Segment", rpm_text)
    add_row("RPM-Source", stats.get("rpm_mean_source"))
    add_row("Teeth", stats["num_teeth"])
    lines.append("")

    add_header("Acceleration")
    for axis in ("x", "y", "z"):
        rms = stats.get(f"rms_{axis}")
        peak_to_peak = stats.get(f"ptp_{axis}")
        if rms is not None:
            add_row(f"{axis.upper()} RMS", f"{rms:.4g}")
            add_row(f"{axis.upper()} Peak-to-peak", f"{peak_to_peak:.4g}")

    if model_snapshot is not None:
        lines.append("")
        add_header("Prelabeling features")
        if model_snapshot.model_found:
            add_row("Model", os.path.basename(model_snapshot.model_path))
        add_row("Axis", model_snapshot.axis.upper())
        add_row("Feature count", len(model_snapshot.feature_names))
        add_row("Normalized", "yes" if model_snapshot.normalized_values is not None else "no")
        if model_snapshot.note:
            lines.append(model_snapshot.note)
        for group_key, entries in model_snapshot.grouped_entries().items():
            if not entries:
                continue
            lines.append("")
            lines.append(f"[{get_feature_group_label(group_key)}]")
            for name, raw_value, norm_value in entries:
                if norm_value is None:
                    lines.append(f"{name:<30} raw={raw_value:>10.5g}")
                else:
                    lines.append(f"{name:<30} raw={raw_value:>10.5g}  z={norm_value:>8.3f}")

    return "\n".join(lines)


class SegmentStatisticsDialog(QtWidgets.QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Segment Statistics")
        self.setModal(False)
        self.setAttribute(QtCore.Qt.WA_DeleteOnClose, True)
        self.setSizeGripEnabled(True)
        self.resize(760, 640)

        layout = QtWidgets.QVBoxLayout(self)
        self.view = SegmentStatisticsView(self)
        layout.addWidget(self.view)

        close_button = QtWidgets.QPushButton("Close")
        close_button.clicked.connect(self.close)
        layout.addWidget(close_button)

    def set_context(
        self,
        document,
        selection: tuple[int, int],
        label_track: str | None = "legacy",
        include_confidence_boundaries: bool = True,
        boundary_mode: str | None = None,
    ) -> None:
        self.view.set_context(
            document,
            selection,
            label_track=label_track,
            include_confidence_boundaries=include_confidence_boundaries,
            boundary_mode=boundary_mode,
        )


class SegmentStatisticsView(QtWidgets.QWidget):
    segmentSelected = QtCore.Signal(int, int)
    segmentsSelected = QtCore.Signal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._segments: list[tuple[int, int, int, float]] = []
        self._segment_table_syncing = False
        self._label_track = "legacy"
        self._include_confidence_boundaries = True
        self._statistics_request_id = 0
        self._statistics_worker_running = False
        self._pending_statistics_request: _SegmentStatisticsRequest | None = None
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        self.summary_label = QtWidgets.QLabel("")
        self.summary_label.setStyleSheet("font-weight: 600;")
        layout.addWidget(self.summary_label)

        self.content_splitter = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        self.content_splitter.setChildrenCollapsible(False)

        self.segment_table = QtWidgets.QTableWidget(0, 6, self)
        self.segment_table.setHorizontalHeaderLabels(
            ["#", "Label", "Conf.", "Start [s]", "End [s]", "Duration [s]"]
        )
        self.segment_table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.segment_table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.segment_table.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)
        self.segment_table.setAlternatingRowColors(True)
        self.segment_table.verticalHeader().setVisible(False)
        self.segment_table.horizontalHeader().setStretchLastSection(True)
        self.segment_table.horizontalHeader().setSectionResizeMode(0, QtWidgets.QHeaderView.ResizeToContents)
        self.segment_table.horizontalHeader().setSectionResizeMode(1, QtWidgets.QHeaderView.Stretch)
        for column in (2, 3, 4, 5):
            self.segment_table.horizontalHeader().setSectionResizeMode(
                column,
                QtWidgets.QHeaderView.ResizeToContents,
            )
        self.segment_table.itemSelectionChanged.connect(self._on_segment_table_selection_changed)
        self.content_splitter.addWidget(self.segment_table)

        self.text = QtWidgets.QPlainTextEdit()
        self.text.setReadOnly(True)
        self.text.setLineWrapMode(QtWidgets.QPlainTextEdit.NoWrap)
        self.text.setFont(QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.FixedFont))
        self.content_splitter.addWidget(self.text)
        self.content_splitter.setStretchFactor(0, 0)
        self.content_splitter.setStretchFactor(1, 1)
        self.content_splitter.setSizes([220, 420])
        layout.addWidget(self.content_splitter, stretch=1)

    def _invalidate_statistics_request(self) -> int:
        self._statistics_request_id += 1
        self._pending_statistics_request = None
        return self._statistics_request_id

    def _queue_statistics_request(self, request: _SegmentStatisticsRequest) -> None:
        # Keep at most one queued refresh while a calculation is running. This
        # prevents cursor drags from spawning a backlog of obsolete work.
        self._pending_statistics_request = request
        if not self._statistics_worker_running:
            self._start_pending_statistics_request()

    def _start_pending_statistics_request(self) -> None:
        request = self._pending_statistics_request
        if request is None or self._statistics_worker_running:
            return
        self._pending_statistics_request = None
        self._statistics_worker_running = True
        worker = _SegmentStatisticsWorker(request)
        worker.finished.connect(self._on_statistics_finished)
        worker.failed.connect(self._on_statistics_failed)
        get_background_task_manager().start_task(
            worker,
            name="segment statistics",
            finish_signals=(worker.finished, worker.failed),
        )

    @QtCore.Slot(object, object, object)
    def _on_statistics_finished(
        self,
        request: _SegmentStatisticsRequest,
        stats: dict,
        model_snapshot: ModelFeatureSnapshot,
    ) -> None:
        self._statistics_worker_running = False
        if request.request_id == self._statistics_request_id:
            document = request.document
            fs_value = _document_fs(document)
            start_s = _format_sample_time(request.start, fs_value)
            end_s = _format_sample_time(request.end, fs_value)
            self.summary_label.setText(
                f"{document.file_name} | {request.track_title} | "
                f"Selection {start_s}s - {end_s}s"
            )
            self.text.setPlainText(_format_stats(stats, model_snapshot=model_snapshot))
            QtCore.QTimer.singleShot(
                0,
                lambda position=request.scroll_position: self._restore_scroll_position(position),
            )
        QtCore.QTimer.singleShot(0, self._start_pending_statistics_request)

    @QtCore.Slot(object, str)
    def _on_statistics_failed(
        self,
        request: _SegmentStatisticsRequest,
        message: str,
    ) -> None:
        self._statistics_worker_running = False
        if request.request_id == self._statistics_request_id:
            self.summary_label.setText(
                f"{request.document.file_name} | {request.track_title} | statistics failed"
            )
            self.text.setPlainText(f"Segment statistics could not be computed:\n\n{message}")
        QtCore.QTimer.singleShot(0, self._start_pending_statistics_request)

    def _capture_scroll_position(self) -> tuple[int, int]:
        return (
            int(self.text.verticalScrollBar().value()),
            int(self.text.horizontalScrollBar().value()),
        )

    def _restore_scroll_position(self, position: tuple[int, int]) -> None:
        vertical_value, horizontal_value = position
        vertical_bar = self.text.verticalScrollBar()
        horizontal_bar = self.text.horizontalScrollBar()
        vertical_bar.setValue(max(vertical_bar.minimum(), min(int(vertical_value), vertical_bar.maximum())))
        horizontal_bar.setValue(max(horizontal_bar.minimum(), min(int(horizontal_value), horizontal_bar.maximum())))

    def _format_segment_label(self, label_id: int) -> str:
        return label_name(int(label_id), self._label_track)

    def _segment_label_color(self, label_id: int) -> str:
        return label_color(int(label_id), self._label_track)

    def _clear_segment_table(self) -> None:
        self._segments = []
        blocker = QtCore.QSignalBlocker(self.segment_table)
        self.segment_table.setRowCount(0)
        del blocker

    def _segment_row_for_selection(self, selection: tuple[int, int]) -> int | None:
        start, end = int(selection[0]), int(selection[1])
        if end <= start or not self._segments:
            return None
        for row, (seg_start, seg_end, _label_id, _conf) in enumerate(self._segments):
            if seg_start == start and seg_end == end:
                return row
        center_idx = start + max(0, (end - start - 1) // 2)
        for row, (seg_start, seg_end, _label_id, _conf) in enumerate(self._segments):
            if seg_start <= center_idx < seg_end:
                return row
        return None

    def _populate_segment_table(
        self,
        document,
        selection: tuple[int, int],
        label_track: str | None,
        *,
        include_confidence_boundaries: bool,
        boundary_mode: str | None,
    ) -> None:
        labels, confidence, display = label_arrays_for_document(document, label_track)
        self._label_track = display.key
        self._include_confidence_boundaries = bool(include_confidence_boundaries)
        boundary_kind = (
            label_boundary_confidence_kind(boundary_mode)
            if boundary_mode is not None
            else ("confidence" if self._include_confidence_boundaries else None)
        )
        manual_confidence = None
        if boundary_kind is not None:
            manual_confidence = _human_confidence_for_track(document, display.key)
            if manual_confidence is not None:
                manual_confidence = np.asarray(manual_confidence, dtype=str)
        label_source = label_source_array_for_document(document, display.key)
        model_confidence_available = has_auto_model_confidence(document)
        if labels is None or confidence is None:
            self._segments = []
            n = 0
        else:
            n = min(len(labels), len(confidence))
            if manual_confidence is not None:
                n = min(n, len(manual_confidence))
            effective_include_confidence = boundary_kind is not None
            self._segments = build_label_segments(
                labels[:n],
                confidence[:n],
                include_confidence_boundaries=effective_include_confidence,
                boundary_values=manual_confidence[:n] if manual_confidence is not None else None,
            )
        effective_include_confidence = boundary_kind is not None
        fs_value = _document_fs(document)
        blocker = QtCore.QSignalBlocker(self.segment_table)
        if manual_confidence is not None:
            has_auto_confidence = (
                model_confidence_available
                and label_source is not None
                and n > 0
                and bool(np.any(label_source[:n] == LABEL_SOURCE_HEURISTIC_AUTO))
            )
            confidence_header = "Confidence" if has_auto_confidence else "Manual Conf."
        else:
            confidence_header = "Conf." if effective_include_confidence else "Avg Conf."
        self.segment_table.setHorizontalHeaderLabels(
            ["#", display.label_column_title, confidence_header, "Start [s]", "End [s]", "Duration [s]"]
        )
        self.segment_table.setRowCount(len(self._segments))
        for row, (start, end, label_id, confidence) in enumerate(self._segments):
            duration_s = (int(end) - int(start)) / fs_value if fs_value is not None else None
            if manual_confidence is not None:
                human_level = str(manual_confidence[int(start)])
                confidence_text = format_human_confidence_level(human_level)
                confidence_color = confidence_color_for_human_level(human_level)
                segment_source = (
                    label_source[int(start) : int(end)]
                    if label_source is not None
                    else np.asarray([], dtype=int)
                )
                if (
                    confidence_text == "-"
                    and model_confidence_available
                    and segment_source.size == (int(end) - int(start))
                    and bool(np.all(segment_source == LABEL_SOURCE_HEURISTIC_AUTO))
                ):
                    # Unreviewed ML proposals deliberately have no human
                    # confidence. Their numeric track confidence is the model
                    # score, and ``build_label_segments`` has already averaged
                    # it over this complete label section.
                    confidence_text = f"{float(confidence):.2f}"
                    confidence_color = confidence_color_for_value(confidence)
            else:
                confidence_text = f"{float(confidence):.2f}"
                confidence_color = confidence_color_for_value(confidence)
            values = [
                str(row + 1),
                self._format_segment_label(label_id),
                confidence_text,
                _format_sample_time(int(start), fs_value),
                _format_sample_time(int(end), fs_value),
                f"{duration_s:.4f}" if duration_s is not None else "-",
            ]
            for column, value in enumerate(values):
                item = QtWidgets.QTableWidgetItem(value)
                if column == 0:
                    item.setData(QtCore.Qt.UserRole, (int(start), int(end)))
                if column == 1:
                    item.setForeground(QtGui.QBrush(QtGui.QColor(self._segment_label_color(label_id))))
                if column == 2:
                    qcolor = QtGui.QColor(confidence_color)
                    item.setForeground(QtGui.QBrush(qcolor.darker(125)))
                    item.setBackground(QtGui.QBrush(QtGui.QColor(qcolor).lighter(190)))
                self.segment_table.setItem(row, column, item)

        target_row = self._segment_row_for_selection(selection)
        if target_row is None:
            self.segment_table.clearSelection()
        else:
            self.segment_table.selectRow(target_row)
            self.segment_table.scrollToItem(
                self.segment_table.item(target_row, 0),
                QtWidgets.QAbstractItemView.PositionAtCenter,
            )
        del blocker

    def _on_segment_table_selection_changed(self) -> None:
        if self._segment_table_syncing:
            return
        rows = sorted({index.row() for index in self.segment_table.selectionModel().selectedRows()})
        ranges = [
            (int(self._segments[row][0]), int(self._segments[row][1]))
            for row in rows
            if 0 <= row < len(self._segments)
        ]
        if not ranges:
            return
        if len(ranges) == 1:
            self.segmentSelected.emit(*ranges[0])
        self.segmentsSelected.emit(ranges)

    def set_context(
        self,
        document,
        selection: tuple[int, int],
        label_track: str | None = "legacy",
        include_confidence_boundaries: bool = True,
        boundary_mode: str | None = None,
    ) -> None:
        scroll_position = self._capture_scroll_position()
        request_id = self._invalidate_statistics_request()
        self._label_track = normalize_label_track(label_track)
        self._include_confidence_boundaries = bool(include_confidence_boundaries)
        track_display = label_track_display(self._label_track)
        if document is None:
            self.summary_label.setText("No file loaded.")
            self.text.setPlainText("")
            self._clear_segment_table()
            return

        start, end = selection
        self._segment_table_syncing = True
        try:
            self._populate_segment_table(
                document,
                selection,
                self._label_track,
                include_confidence_boundaries=self._include_confidence_boundaries,
                boundary_mode=boundary_mode,
            )
        finally:
            self._segment_table_syncing = False
        track_display = label_track_display(self._label_track)

        if end <= start:
            self.summary_label.setText(f"{document.file_name} | {track_display.title} | empty selection")
            self.text.setPlainText("")
            return

        fs_value = _document_fs(document)
        if fs_value is None:
            self.summary_label.setText(
                f"{document.file_name} | {track_display.title} | sample rate unavailable"
            )
            self.text.setPlainText(
                "Segment statistics require a valid sample rate. "
                "The segment table remains available, but deeper statistics were not computed."
            )
            QtCore.QTimer.singleShot(0, lambda position=scroll_position: self._restore_scroll_position(position))
            return

        estimate = build_selection_load_estimate(
            max(0, int(end) - int(start)),
            fs=fs_value,
            plot_factor=1,
        )
        if should_defer_segment_statistics(estimate, fs=fs_value):
            start_s = _format_sample_time(start, fs_value)
            end_s = _format_sample_time(end, fs_value)
            self.summary_label.setText(
                f"{document.file_name} | {track_display.title} | "
                f"Selection {start_s}s - {end_s}s | statistics paused"
            )
            self.text.setPlainText(
                "Large selection detected.\n\n"
                f"Samples: {format_count(estimate.sample_count)}\n"
                f"Duration: {format_duration_s(estimate.duration_s)}\n\n"
                "The segment table remains available, but deeper segment statistics "
                "are not computed immediately for this selection."
            )
            QtCore.QTimer.singleShot(0, lambda position=scroll_position: self._restore_scroll_position(position))
            return

        start_s = _format_sample_time(start, fs_value)
        end_s = _format_sample_time(end, fs_value)
        self.summary_label.setText(
            f"{document.file_name} | {track_display.title} | "
            f"Selection {start_s}s - {end_s}s | computing statistics ..."
        )
        self.text.setPlainText("Computing segment statistics in the background ...")
        self._queue_statistics_request(
            _SegmentStatisticsRequest(
                request_id=request_id,
                document=document,
                start=int(start),
                end=int(end),
                track_title=track_display.title,
                scroll_position=scroll_position,
            )
        )


def _get_dialog(parent) -> SegmentStatisticsDialog | None:
    dialog = getattr(parent, _DIALOG_ATTR, None)
    if isinstance(dialog, SegmentStatisticsDialog):
        return dialog
    return None


def _resolve_include_confidence_boundaries(
    parent,
    include_confidence_boundaries: bool | None = None,
) -> bool:
    if include_confidence_boundaries is not None:
        return bool(include_confidence_boundaries)

    if parent is not None and hasattr(parent, "_include_confidence_boundaries"):
        try:
            return bool(parent._include_confidence_boundaries())
        except Exception:
            pass

    if parent is not None and hasattr(parent, "label_boundary_mode"):
        return label_boundary_confidence_kind(getattr(parent, "label_boundary_mode", "")) is not None

    window = parent.window() if parent is not None and hasattr(parent, "window") else None
    if window is not None and hasattr(window, "dashboard_page"):
        dashboard_page = getattr(window, "dashboard_page")
        if dashboard_page is not None and hasattr(dashboard_page, "_include_confidence_boundaries"):
            try:
                return bool(dashboard_page._include_confidence_boundaries())
            except Exception:
                pass

    return True


def _resolve_label_boundary_mode(parent) -> str | None:
    if parent is not None and hasattr(parent, "label_boundary_mode"):
        return str(getattr(parent, "label_boundary_mode", "") or "")

    window = parent.window() if parent is not None and hasattr(parent, "window") else None
    if window is not None and hasattr(window, "dashboard_page"):
        dashboard_page = getattr(window, "dashboard_page")
        if dashboard_page is not None and hasattr(dashboard_page, "label_boundary_mode"):
            return str(getattr(dashboard_page, "label_boundary_mode", "") or "")
    return None


def _human_confidence_for_track(document, label_track: str | None):
    track = normalize_label_track(label_track)
    if document is None:
        return None
    if track == "engagement":
        return getattr(document, "engagement_human_confidence", None)
    if track == "stability":
        return getattr(document, "stability_human_confidence", None)
    return None


def show_segment_statistics_dialog(
    parent,
    document,
    selection: tuple[int, int],
    label_track: str | None = "legacy",
    include_confidence_boundaries: bool | None = None,
) -> SegmentStatisticsDialog | None:
    if document is None:
        return None

    dialog = _get_dialog(parent)
    if dialog is None:
        dialog = SegmentStatisticsDialog(parent)
        setattr(parent, _DIALOG_ATTR, dialog)

        def _clear_dialog_reference(*_args) -> None:
            setattr(parent, _DIALOG_ATTR, None)

        dialog.destroyed.connect(_clear_dialog_reference)

    dialog.set_context(
        document,
        selection,
        label_track=label_track,
        include_confidence_boundaries=_resolve_include_confidence_boundaries(
            parent,
            include_confidence_boundaries,
        ),
        boundary_mode=_resolve_label_boundary_mode(parent),
    )
    dialog.show()
    dialog.raise_()
    dialog.activateWindow()
    return dialog


def refresh_segment_statistics_dialog(
    parent,
    document,
    selection: tuple[int, int],
    label_track: str | None = "legacy",
    include_confidence_boundaries: bool | None = None,
) -> None:
    dialog = _get_dialog(parent)
    if dialog is None or not dialog.isVisible():
        return
    dialog.set_context(
        document,
        selection,
        label_track=label_track,
        include_confidence_boundaries=_resolve_include_confidence_boundaries(
            parent,
            include_confidence_boundaries,
        ),
        boundary_mode=_resolve_label_boundary_mode(parent),
    )


def close_segment_statistics_dialog(parent) -> None:
    dialog = _get_dialog(parent)
    if dialog is not None:
        dialog.close()
