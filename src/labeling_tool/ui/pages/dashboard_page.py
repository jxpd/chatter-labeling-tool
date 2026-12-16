# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Dashboard page for the native Qt/PyQtGraph UI."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from labeling_tool.core.data_utils import (
    build_uniform_bisection,
    get_revolution_ranges_from_bisection,
)
from labeling_tool.label_schema import (
    ENGAGEMENT_LABELS,
    ENGAGEMENT_MATERIAL_ENTRY_EXIT,
    NON_SELECTABLE_ENGAGEMENT_LABELS,
    ENGAGEMENT_MATERIAL_ENTRY,
    ENGAGEMENT_MATERIAL_EXIT,
    ENGAGEMENT_OUTSIDE_MATERIAL,
    ENGAGEMENT_SPINDLE_OFF,
    ENGAGEMENT_STEADY,
    ENGAGEMENT_UNKNOWN,
    ENGAGEMENT_UNKNOWN_CUTTING,
    ENGAGEMENT_VARYING,
    HUMAN_CONFIDENCE_UNSET,
    LABEL_REVIEW_CONFIRMED,
    LABEL_REVIEW_CORRECTED,
    LABEL_REVIEW_MANUAL,
    LABEL_REVIEW_UNREVIEWED,
    LABEL_SOURCE_HEURISTIC_AUTO,
    LABEL_SOURCE_MANUAL_OVERRIDE,
    LABEL_SOURCE_UNKNOWN,
    STABILITY_CHATTER,
    STABILITY_LABELS,
    STABILITY_NA,
    STABILITY_STABLE,
    STABILITY_TRANSITION,
    human_confidence_level_from_weight,
    is_cutting_engagement,
    stability_labelable_engagement_mask,
)
from labeling_tool.runtime_config import (
    DASHBOARD_PLOT_KEYS,
    get_active_label_track_on_file_open,
    get_dashboard_plot_visibility,
    get_free_mode_snap_action,
    get_label_boundary_mode,
    get_selection_mode_on_file_open,
    is_auto_entry_exit_transition_enabled,
    is_dashboard_spectrogram_overview_sync_enabled,
    is_free_mode_click_boundary_enabled,
    is_spectrogram_selection_overlay_enabled,
    is_stability_air_cut_to_unknown_cutting_enabled,
    set_dashboard_plot_visibility,
    set_label_boundary_mode as persist_label_boundary_mode,
    set_spectrogram_selection_overlay_enabled,
)
from labeling_tool.ui.constants import (
    CONFIDENCE_COLORS,
    CONFIDENCE_COMBO_TOOLTIP,
    CONFIDENCE_LEVELS,
    LABEL_COLOR_MAP,
    confidence_level_tooltip,
    format_confidence_level_label,
    format_confidence_value,
)
from labeling_tool.ui.debug import qt_debug
from labeling_tool.ui.label_display import (
    label_boundary_confidence_kind,
    label_color,
    label_name,
    normalize_label_boundary_mode,
)
from labeling_tool.ui.dialogs.segment_statistics_dialog import (
    close_segment_statistics_dialog,
    refresh_segment_statistics_dialog,
    show_segment_statistics_dialog,
)
from labeling_tool.services.signal_processing_service import (
    compute_spectrogram,
)
from labeling_tool.ui.background_tasks import (
    get_background_task_manager,
)
from labeling_tool.ui.performance import (
    UiOperationTimer,
    build_selection_load_estimate,
    build_selection_warning_text,
    format_count,
    format_duration_s,
    should_defer_detail_refresh,
    selection_requires_confirmation,
)
from labeling_tool.ui.widgets import (
    FFTWidget,
    LabelTracksWidget,
    MaximizablePanel,
    OrbitWidget,
    OverviewPlotWidget,
    SpectrogramWidget,
)
from labeling_tool.ui.widgets.tracking_plot_widget import TrackingPlotWidget


# Orbit rendering still performs signal preparation and item creation on the UI
# thread. Keep automatic refresh below the measured interactive-latency range;
# Larger selections remain available through explicit reduced/full orbit load actions.
ORBIT_AUTO_RENDER_MAX_SAMPLES = 5_000
DETAIL_SPECTROGRAM_BACKGROUND_MIN_SAMPLES = 500_000


@dataclass(frozen=True)
class FFTReferenceSnapshot:
    signal_x: np.ndarray
    signal_y: np.ndarray | None
    signal_z: np.ndarray | None
    fs: float
    rpm: float
    num_teeth: int
    name: str
    duration_s: float
    bisection: np.ndarray

    def get_axis_signal(self, axis: str) -> np.ndarray | None:
        axis_key = (axis or "x").lower()
        if axis_key == "y":
            return self.signal_y
        if axis_key == "z":
            return self.signal_z
        return self.signal_x


@dataclass(frozen=True)
class _DetailPlotPrepRequest:
    request_id: int
    worker_key: tuple[int, str]
    axis: str
    signal: object
    fs: float


class _DetailPlotPrepWorker(QtCore.QObject):
    finished = QtCore.Signal(int, object)
    failed = QtCore.Signal(int, object, str)

    def __init__(self, request: _DetailPlotPrepRequest, cancel_callback, parent=None):
        super().__init__(parent)
        self._request = request
        self._cancel_callback = cancel_callback

    def _is_cancel_requested(self) -> bool:
        return bool(self._cancel_callback is not None and self._cancel_callback())

    @QtCore.Slot()
    def run(self) -> None:
        try:
            if self._is_cancel_requested():
                raise InterruptedError("Detail plot preparation canceled.")
            spec = None
            signal = self._request.signal
            if signal is not None and len(signal) > 50:
                spec = compute_spectrogram(signal, self._request.fs)
            if self._is_cancel_requested():
                raise InterruptedError("Detail plot preparation canceled.")
        except InterruptedError as exc:
            self.failed.emit(self._request.request_id, self._request.worker_key, str(exc))
        except Exception as exc:  # pragma: no cover - exercised through GUI failure path.
            self.failed.emit(self._request.request_id, self._request.worker_key, str(exc))
        else:
            self.finished.emit(
                self._request.request_id,
                {
                    "worker_key": self._request.worker_key,
                    "axis": self._request.axis,
                    "spectrogram": spec,
                },
            )


class DashboardPage(QtWidgets.QWidget):
    documentDirtyChanged = QtCore.Signal(bool)
    labelsChanged = QtCore.Signal()
    statusMessage = QtCore.Signal(str)
    saveRequested = QtCore.Signal()
    saveAndNextRequested = QtCore.Signal()
    selectionChanged = QtCore.Signal(int, int)
    fftReferenceChanged = QtCore.Signal()
    dashboardPlotVisibilityChanged = QtCore.Signal(dict)
    labelBoundaryModeChanged = QtCore.Signal(str)
    detailPlotsDeferredChanged = QtCore.Signal(bool, str)
    _global_fft_reference: FFTReferenceSnapshot | None = None

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFocusPolicy(QtCore.Qt.StrongFocus)
        self.document = None
        self.current_selection = (0, 1)
        self.selection_active = True
        self.dashboard_axis = "x"
        self.fft_plot_mode = "fft"
        self.fft_domain = "acceleration"
        self.fft_scale = "linear"
        self.fft_zoom_persist_mode = "off"
        self.visible_axes = {"x": True, "y": False, "z": False}
        self.dashboard_plot_visibility = get_dashboard_plot_visibility()
        self.orbit_quality_mode = "fast"
        self.orbit_correction_mode = "centerofmass"
        self.orbit_dimension_mode = "2d"
        self.orbit_zoom_persist_enabled = False
        self.orbit_time_sync_enabled = True
        self.zoom_mode = "pan"
        self.active_label_track = "stability"
        self.label_boundary_mode = normalize_label_boundary_mode(get_label_boundary_mode())
        self.spectrogram_zoom_persist_mode = "full"
        self.spectrogram_overview_sync_enabled = is_dashboard_spectrogram_overview_sync_enabled()
        self.crosshair_sync_enabled = True
        self.spectrogram_selection_overlay_enabled = is_spectrogram_selection_overlay_enabled()
        self.free_mode_click_boundary_enabled = is_free_mode_click_boundary_enabled()
        self.free_selection_anchor_idx: int | None = None
        self.batch_selection_ranges: list[tuple[int, int]] = []
        self._batch_shift_anchor_index: int | None = None
        self._batch_shift_focus_index: int | None = None
        self._batch_cache_document_id: int | None = None
        self._selectable_batch_ranges_cache: list[tuple[int, int]] = []
        self._selectable_batch_starts = np.zeros(0, dtype=np.int64)
        self._selectable_batch_ends = np.zeros(0, dtype=np.int64)
        self._selectable_batch_index: dict[tuple[int, int], int] = {}
        self._selectable_batch_boundaries = np.zeros(0, dtype=np.int64)
        self._last_crosshair_time_s: float | None = None
        self._spectrogram_full_reset_pending = True
        self._spectrogram_alignment_retry_pending = False
        self._spectrogram_alignment_retry_count = 0
        self._spectrogram_overview_sync_pending = False
        self._queued_spectrogram_overview_range: tuple[float, float] | None = None
        self._detail_plots_deferred = False
        self._deferred_detail_estimate = None
        self._detail_refresh_request_id = 0
        self._detail_worker_running = False
        self._detail_worker_key: tuple[int, str] | None = None
        self._detail_cancel_requested = False
        self._detail_refresh_options: tuple[int, tuple[int, str], bool, bool] | None = None
        self._orbit_request_id = 0
        self._orbit_rendering = False
        self._orbit_loaded = False
        self._orbit_manual_selection: tuple[int, int] | None = None
        self._orbit_manual_quality = "fast"
        self._orbit_rendered_selection: tuple[int, int] | None = None
        self._interval_input_commit_in_progress = False
        self.undo_stack: list[tuple[int, int, object, object]] = []
        self.redo_stack: list[tuple[int, int, object, object]] = []
        self._shortcuts: list[QtGui.QShortcut] = []

        self._build_ui()
        self._update_selection_input_controls()
        self._install_shortcuts()
        self.sync_fft_reference_state(refresh_plots=False)

    def _detach_document_edit_history(self) -> None:
        """Detach this view without erasing another view's undo history."""

        self.undo_stack = []
        self.redo_stack = []
        self._update_undo_buttons()

    def _bind_document_edit_history(self, document) -> None:
        """Use one undo/redo history for every view of the same document.

        Dashboard, Analysis, Metrics, Comparison, and their floating-window
        counterparts all mutate the same in-memory document.  Keeping history
        on a page made an edit undoable only from the page that created it.  The
        private document attributes intentionally remain runtime-only; they are
        never included in the annotation JSON written to disk.
        """

        undo_stack = getattr(document, "_label_edit_undo_stack", None)
        if not isinstance(undo_stack, list):
            undo_stack = []
            setattr(document, "_label_edit_undo_stack", undo_stack)
        redo_stack = getattr(document, "_label_edit_redo_stack", None)
        if not isinstance(redo_stack, list):
            redo_stack = []
            setattr(document, "_label_edit_redo_stack", redo_stack)
        self.undo_stack = undo_stack
        self.redo_stack = redo_stack
        self._update_undo_buttons()

    def _performance_page_label(self) -> str:
        return "Dashboard"

    def _timed_ui_operation(
        self,
        action_label: str,
        *,
        detail: str | None = None,
        report_to_status: bool = False,
    ) -> UiOperationTimer:
        page_label = self._performance_page_label()
        full_label = f"{page_label}: {action_label}" if page_label else action_label
        detail_text = detail or (self.document.file_name if self.document is not None else None)
        return UiOperationTimer(
            full_label,
            detail=detail_text,
            status_sink=self.statusMessage.emit,
            report_to_status=report_to_status,
        )

    def _selection_guard_plot_factor(self) -> int:
        visible_axis_count = max(1, sum(1 for visible in self.visible_axes.values() if visible))
        return visible_axis_count + 3

    def _label_tracks_widget(self):
        return getattr(self, "label_tracks_view", None)

    def invalidate_label_render_caches(self) -> None:
        if hasattr(self, "overview_view") and self.overview_view is not None:
            invalidate = getattr(self.overview_view, "invalidate_label_cache", None)
            if callable(invalidate):
                invalidate()
        label_tracks = self._label_tracks_widget()
        if label_tracks is not None:
            invalidate = getattr(label_tracks, "invalidate_label_cache", None)
            if callable(invalidate):
                invalidate()

    def _refresh_label_displays(self) -> None:
        """Repaint cheap label surfaces before heavier statistics/plot work."""

        if hasattr(self, "overview_view") and self.overview_view is not None:
            self.overview_view.refresh_label_overlays()
        label_tracks = self._label_tracks_widget()
        if label_tracks is not None:
            label_tracks.update()
        QtWidgets.QApplication.processEvents(QtCore.QEventLoop.ExcludeUserInputEvents)

    def _include_confidence_boundaries(self) -> bool:
        return label_boundary_confidence_kind(self.label_boundary_mode) is not None

    def _confidence_boundary_kind(self) -> str | None:
        return label_boundary_confidence_kind(self.label_boundary_mode)

    def _refresh_segment_statistics_if_visible(self) -> None:
        """Refresh expensive statistics only when the user can see them."""

        window = self.window()
        refresh_window = getattr(window, "_refresh_segment_statistics_view", None)
        if callable(refresh_window):
            is_visible = getattr(window, "_is_segment_statistics_visible", None)
            if callable(is_visible) and not bool(is_visible()):
                return
            refresh_window(self)
            return
        refresh_segment_statistics_dialog(
            self,
            self.document,
            self.current_selection,
            label_track=self.active_label_track,
            include_confidence_boundaries=self._include_confidence_boundaries(),
        )

    def _sync_boundary_mode_to_views(self) -> None:
        if hasattr(self, "overview_view") and self.overview_view is not None:
            self.overview_view.set_boundary_mode(self.label_boundary_mode)
        label_tracks = self._label_tracks_widget()
        if label_tracks is not None:
            label_tracks.set_boundary_mode(self.label_boundary_mode)

    def set_label_boundary_mode(
        self,
        mode: str,
        *,
        emit_status: bool = False,
        persist: bool = False,
    ) -> None:
        self._set_label_boundary_mode(
            mode,
            emit_status=emit_status,
            persist=persist,
            emit_signal=False,
        )

    def _set_label_boundary_mode(
        self,
        mode: str,
        *,
        emit_status: bool = True,
        persist: bool = True,
        emit_signal: bool = True,
    ) -> None:
        normalized = normalize_label_boundary_mode(mode)
        if normalized == self.label_boundary_mode:
            if persist:
                persist_label_boundary_mode(normalized)
            return
        self.label_boundary_mode = normalized
        if persist:
            persist_label_boundary_mode(normalized)
        self._sync_boundary_mode_to_views()
        if self.document is not None:
            self._update_status_text()
        if emit_status:
            message = (
                "Boundary mode: labels and confidence."
                if self._include_confidence_boundaries()
                else "Boundary mode: label changes only."
            )
            self.statusMessage.emit(message)
        if self.document is not None:
            self._refresh_segment_statistics_if_visible()
        if emit_signal:
            self.labelBoundaryModeChanged.emit(normalized)

    def _toggle_label_boundary_mode(self) -> None:
        next_mode = "labels" if self._include_confidence_boundaries() else "labels_confidence"
        self._set_label_boundary_mode(next_mode)

    def _set_unreviewed_auto_highlight_visible(self, visible: bool) -> None:
        next_visible = bool(visible)
        if hasattr(self, "overview_view") and self.overview_view is not None:
            self.overview_view.set_unreviewed_auto_highlight_visible(next_visible)
        label_tracks = self._label_tracks_widget()
        if label_tracks is not None and hasattr(label_tracks, "set_unreviewed_auto_highlight_visible"):
            label_tracks.set_unreviewed_auto_highlight_visible(next_visible)

    def _sync_label_tracks_to_overview(self) -> None:
        label_tracks = self._label_tracks_widget()
        if label_tracks is None:
            return
        if self.document is None:
            return
        label_tracks.set_selection(self.current_selection if self.selection_active else None)
        if hasattr(label_tracks, "set_pending_anchor"):
            label_tracks.set_pending_anchor(self.free_selection_anchor_idx)
        if hasattr(self, "overview_view") and self.overview_view is not None:
            x_min, x_max = self.overview_view.viewRange()[0]
            label_tracks.set_view_range(float(x_min), float(x_max))
            bounds = self.overview_view.data_viewport_x_bounds()
            if bounds is not None:
                label_tracks.set_plot_viewport_x_bounds(*bounds)
        if self._last_crosshair_time_s is None:
            label_tracks.clear_synced_time_cursor()
        else:
            label_tracks.set_synced_time_cursor(float(self._last_crosshair_time_s))

    def _sync_label_tracks_viewport_geometry(self, left: int, right: int) -> None:
        label_tracks = self._label_tracks_widget()
        if label_tracks is not None:
            label_tracks.set_plot_viewport_x_bounds(int(left), int(right))

    def _batch_ranges_for_visuals(self) -> list[tuple[int, int]]:
        if self.document is None:
            return []
        ranges = self._merge_selection_ranges(self.batch_selection_ranges)
        if len(ranges) <= 1:
            return []
        return ranges

    def _sync_selection_visuals(self) -> None:
        if self.document is None:
            return
        if hasattr(self, "overview_view") and self.overview_view is not None:
            self.overview_view.set_selection(
                self.current_selection if self.selection_active else None,
                batch_mode=self.batch_mode_checkbox.isChecked(),
            )
            if hasattr(self.overview_view, "set_extra_selections"):
                self.overview_view.set_extra_selections(self._batch_ranges_for_visuals())
            if hasattr(self.overview_view, "set_pending_anchor"):
                self.overview_view.set_pending_anchor(self.free_selection_anchor_idx)
        if hasattr(self, "spectrogram_view") and self.spectrogram_view is not None:
            self.spectrogram_view.set_selection_overlay_visible(
                self.spectrogram_selection_overlay_enabled
            )
            self.spectrogram_view.set_pending_anchor(self.free_selection_anchor_idx)
        self._sync_label_tracks_to_overview()

    def _clear_batch_selection_ranges(self) -> None:
        self.batch_selection_ranges = []
        self._clear_batch_shift_anchor()
        if hasattr(self, "overview_view") and self.overview_view is not None:
            self.overview_view.set_extra_selections([])

    def _clear_batch_shift_anchor(self) -> None:
        self._batch_shift_anchor_index = None
        self._batch_shift_focus_index = None

    def _clear_free_selection_anchor(self) -> None:
        if self.free_selection_anchor_idx is None:
            return
        self.free_selection_anchor_idx = None
        if hasattr(self, "overview_view") and self.overview_view is not None:
            self.overview_view.clear_pending_anchor()
        if hasattr(self, "spectrogram_view") and self.spectrogram_view is not None:
            self.spectrogram_view.set_pending_anchor(None)

    def _set_free_selection_anchor(
        self,
        sample_idx: int,
        *,
        deselect_selection: bool = True,
    ) -> None:
        if self.document is None:
            return
        n_samples = len(self.document.signal_x)
        self.free_selection_anchor_idx = max(0, min(n_samples - 1, int(sample_idx)))
        if deselect_selection:
            self.selection_active = False
        self._clear_batch_selection_ranges()
        self._sync_selection_visuals()
        self._show_interval_required_detail_plots()
        self._update_status_text()
        self.statusMessage.emit(
            f"Boundary set at {self.free_selection_anchor_idx / self.document.fs:.4f}s. "
            "Drag or Shift-click to create an interval."
        )

    def _deselect_free_selection(self) -> None:
        if self.document is None or self.batch_mode_checkbox.isChecked():
            return
        self.selection_active = False
        self._clear_batch_selection_ranges()
        self._clear_free_selection_anchor()
        self._sync_selection_visuals()
        self._show_interval_required_detail_plots()
        self._update_status_text()
        self.statusMessage.emit("Selected interval deselected.")

    def _on_free_selection_anchor_moved(self, sample_idx: int) -> None:
        if self.document is None:
            return
        n_samples = len(self.document.signal_x)
        self.free_selection_anchor_idx = max(0, min(n_samples - 1, int(sample_idx)))
        self._sync_selection_visuals()
        self._show_interval_required_detail_plots()
        self.statusMessage.emit(
            f"Boundary moved to {self.free_selection_anchor_idx / self.document.fs:.4f}s."
        )

    def _show_interval_required_detail_plots(self) -> None:
        if (
            hasattr(self, "spectrogram_view")
            and self.spectrogram_view is not None
            and self._dashboard_plot_visible("spectrogram")
        ):
            self.spectrogram_view.show_full_range()
        message = "Select interval to display data"
        if (
            hasattr(self, "fft_view")
            and self.fft_view is not None
            and self._dashboard_plot_visible("fft")
        ):
            self.fft_view.show_deferred_state(message)
        if (
            hasattr(self, "orbit_view")
            and self.orbit_view is not None
            and self._dashboard_plot_visible("orbit")
        ):
            self.orbit_view.show_deferred_state(message)
        self._mark_orbit_unloaded()

    def set_free_mode_click_boundary_enabled(self, enabled: bool) -> None:
        self.free_mode_click_boundary_enabled = bool(enabled)
        if not self.free_mode_click_boundary_enabled:
            self._clear_free_selection_anchor()
            self._sync_selection_visuals()

    def set_spectrogram_selection_overlay_enabled(self, enabled: bool) -> None:
        self.spectrogram_selection_overlay_enabled = bool(enabled)
        if hasattr(self, "spectrogram_view") and self.spectrogram_view is not None:
            self.spectrogram_view.set_selection_overlay_visible(enabled)

    def set_spectrogram_overview_sync_enabled(self, enabled: bool) -> None:
        self.spectrogram_overview_sync_enabled = bool(enabled)
        self._update_spectrogram_overview_alignment()

    def _set_label_tracks_time_cursor(self, time_s: float) -> None:
        label_tracks = self._label_tracks_widget()
        if label_tracks is not None:
            label_tracks.set_synced_time_cursor(float(time_s))

    def _update_label_tracks_hover_from_time(self, time_s: float) -> None:
        if self.document is None:
            return
        label_tracks = self._label_tracks_widget()
        if label_tracks is None:
            return
        sample_idx = int(round(float(time_s) * float(self.document.fs)))
        sample_idx = max(0, min(len(self.document.signal_x) - 1, sample_idx))
        label_tracks.set_hover_sample(self.active_label_track, sample_idx)

    def _clear_label_tracks_hover_status(self) -> None:
        label_tracks = self._label_tracks_widget()
        if label_tracks is not None:
            label_tracks.clear_hover_status()

    def _current_human_confidence_level(self) -> str:
        combo = getattr(self, "confidence_combo", None)
        value = combo.currentData() if combo is not None else None
        return human_confidence_level_from_weight(value)

    def _current_label_application_ranges(self) -> list[tuple[int, int]]:
        if not self.selection_active:
            return []
        if self.document is not None and self.batch_selection_ranges:
            return self._merge_selection_ranges(self.batch_selection_ranges)
        return [self.current_selection]

    @staticmethod
    def _stability_labelable_mask_for_engagement(engagement) -> np.ndarray:
        engagement_arr = np.asarray(engagement, dtype=int)
        labelable_mask = stability_labelable_engagement_mask(engagement_arr)
        if is_stability_air_cut_to_unknown_cutting_enabled():
            labelable_mask = labelable_mask | (engagement_arr == ENGAGEMENT_OUTSIDE_MATERIAL)
        return labelable_mask

    @staticmethod
    def _stability_labelable_requirement_text() -> str:
        if is_stability_air_cut_to_unknown_cutting_enabled():
            return "cutting, Unknown, or Air Cut process regions"
        return "cutting or Unknown process regions"

    def _selectable_batch_ranges(self) -> list[tuple[int, int]]:
        if self.document is None:
            return []
        document_id = id(self.document)
        if self._batch_cache_document_id == document_id:
            return self._selectable_batch_ranges_cache

        n_samples = len(self.document.signal_x)
        ranges: list[tuple[int, int]] = []
        for start, end in self.document.batch_ranges:
            start = max(0, min(int(start), max(0, n_samples - 1)))
            end = max(start + 1, min(int(end), n_samples))
            if end > start:
                ranges.append((start, end))
        if not ranges:
            if n_samples > 0:
                ranges = [(0, n_samples)]
        if ranges:
            last_end = max(end for _start, end in ranges)
            if last_end < n_samples:
                ranges.append((last_end, n_samples))
        self._batch_cache_document_id = document_id
        self._selectable_batch_ranges_cache = ranges
        self._selectable_batch_starts = np.fromiter(
            (start for start, _end in ranges),
            dtype=np.int64,
            count=len(ranges),
        )
        self._selectable_batch_ends = np.fromiter(
            (end for _start, end in ranges),
            dtype=np.int64,
            count=len(ranges),
        )
        self._selectable_batch_index = {
            current_range: idx for idx, current_range in enumerate(ranges)
        }
        if ranges:
            self._selectable_batch_boundaries = np.unique(
                np.concatenate(
                    (
                        np.array([0, n_samples], dtype=np.int64),
                        self._selectable_batch_starts,
                        self._selectable_batch_ends,
                    )
                )
            )
        else:
            self._selectable_batch_boundaries = np.zeros(0, dtype=np.int64)
        return self._selectable_batch_ranges_cache

    def _invalidate_batch_range_cache(self) -> None:
        self._batch_cache_document_id = None
        self._selectable_batch_ranges_cache = []
        self._selectable_batch_starts = np.zeros(0, dtype=np.int64)
        self._selectable_batch_ends = np.zeros(0, dtype=np.int64)
        self._selectable_batch_index = {}
        self._selectable_batch_boundaries = np.zeros(0, dtype=np.int64)

    def _ensure_annotation_metadata_arrays(self) -> None:
        if self.document is None:
            return
        n = len(self.document.signal_x)
        defaults = {
            "engagement_review_status": (LABEL_REVIEW_UNREVIEWED, np.int8),
            "engagement_human_confidence": (HUMAN_CONFIDENCE_UNSET, "<U8"),
            "stability_review_status": (LABEL_REVIEW_UNREVIEWED, np.int8),
            "stability_human_confidence": (HUMAN_CONFIDENCE_UNSET, "<U8"),
        }
        for name, (fill_value, dtype) in defaults.items():
            current = getattr(self.document, name, None)
            if current is None or len(current) != n:
                setattr(self.document, name, np.full(n, fill_value, dtype=dtype))

    def _review_status_for_label(self, track: str, label_id: int, start: int, end: int) -> np.ndarray:
        if self.document is None:
            return np.zeros(max(0, int(end) - int(start)), dtype=np.int8)
        auto_attr = "auto_stability_labels" if track == "stability" else "auto_engagement_labels"
        auto_labels = getattr(self.document, auto_attr, None)
        length = max(0, int(end) - int(start))
        if auto_labels is None or len(auto_labels) < int(end):
            return np.full(length, LABEL_REVIEW_MANUAL, dtype=np.int8)
        auto_slice = np.asarray(auto_labels[start:end], dtype=int)
        return np.where(
            auto_slice == int(label_id),
            LABEL_REVIEW_CONFIRMED,
            LABEL_REVIEW_CORRECTED,
        ).astype(np.int8)

    def _promote_unknown_engagement_for_stability(
        self,
        start: int,
        end: int,
        labelable_mask: np.ndarray,
        *,
        confidence: float,
        human_level: str,
    ) -> int:
        if self.document is None:
            return 0
        engagement_view = self.document.engagement_labels[start:end]
        promotable_mask = engagement_view == ENGAGEMENT_UNKNOWN
        if is_stability_air_cut_to_unknown_cutting_enabled():
            promotable_mask = promotable_mask | (engagement_view == ENGAGEMENT_OUTSIDE_MATERIAL)
        promotable_mask = promotable_mask & np.asarray(labelable_mask, dtype=bool)
        if not np.any(promotable_mask):
            return 0

        review_status = self._review_status_for_label(
            "engagement",
            ENGAGEMENT_UNKNOWN_CUTTING,
            start,
            end,
        )
        confidence_view = self.document.engagement_confidence[start:end]
        source_view = self.document.engagement_source[start:end]
        review_view = self.document.engagement_review_status[start:end]
        human_confidence_view = self.document.engagement_human_confidence[start:end]
        engagement_view[promotable_mask] = ENGAGEMENT_UNKNOWN_CUTTING
        confidence_view[promotable_mask] = float(confidence)
        source_view[promotable_mask] = LABEL_SOURCE_MANUAL_OVERRIDE
        review_view[promotable_mask] = review_status[promotable_mask]
        human_confidence_view[promotable_mask] = human_level
        return int(np.count_nonzero(promotable_mask))

    def _selection_confirmation_cache(self) -> set[tuple[int, int]]:
        if self.document is None:
            return set()
        cache = getattr(self.document, "_qt_confirmed_large_selections", None)
        if not isinstance(cache, set):
            cache = set()
            setattr(self.document, "_qt_confirmed_large_selections", cache)
        return cache

    def _detail_refresh_override_cache(self) -> set[tuple[int, int]]:
        if self.document is None:
            return set()
        cache = getattr(self.document, "_qt_detail_refresh_overrides", None)
        if not isinstance(cache, set):
            cache = set()
            setattr(self.document, "_qt_detail_refresh_overrides", cache)
        return cache

    def _build_selection_load_estimate(self, start_idx: int, end_idx: int):
        sample_count = max(0, int(end_idx) - int(start_idx))
        fs_value = float(getattr(self.document, "fs", 0.0) or 0.0)
        return build_selection_load_estimate(
            sample_count,
            fs=fs_value,
            plot_factor=self._selection_guard_plot_factor(),
        )

    def _should_defer_detail_plots(self, selection: tuple[int, int] | None = None):
        if self.document is None:
            return False, None
        current_selection = selection or self.current_selection
        estimate = self._build_selection_load_estimate(*current_selection)
        if tuple(map(int, current_selection)) in self._detail_refresh_override_cache():
            return False, estimate
        return should_defer_detail_refresh(estimate, fs=self.document.fs), estimate

    def _set_detail_plot_deferred_state(self, deferred: bool, *, estimate=None) -> None:
        self._detail_plots_deferred = bool(deferred)
        self._deferred_detail_estimate = estimate if deferred else None
        if not deferred or estimate is None:
            self.detailPlotsDeferredChanged.emit(False, "")
            return
        message = (
            "Detail plots paused: "
            f"{format_duration_s(estimate.duration_s)} | "
            f"{format_count(estimate.sample_count)} Samples"
        )
        self.detailPlotsDeferredChanged.emit(True, message)

    def _show_deferred_detail_plots(self) -> None:
        if self._dashboard_plot_visible("spectrogram"):
            self.spectrogram_view.show_deferred_state(
                action_text="Load Detail Plots",
                action_callback=self.load_deferred_detail_plots,
            )
        if self._dashboard_plot_visible("fft"):
            self.fft_view.show_deferred_state(
                action_text="Load Detail Plots",
                action_callback=self.load_deferred_detail_plots,
            )
        if self._dashboard_plot_visible("orbit"):
            self._show_orbit_lazy_placeholder("Detail plots paused")

    def load_deferred_detail_plots(self) -> None:
        if self.document is None:
            return
        self._detail_refresh_override_cache().add(tuple(map(int, self.current_selection)))
        self._refresh_detail_plots(force=True, reset_views=True)
        self.statusMessage.emit("Detail plots loaded manually for the large selection.")

    def _next_detail_refresh_request_id(self) -> int:
        self._detail_refresh_request_id += 1
        return int(self._detail_refresh_request_id)

    def _cancel_detail_prep_worker(self) -> None:
        self._detail_cancel_requested = True

    def _current_detail_worker_key(self) -> tuple[int, str] | None:
        if self.document is None:
            return None
        axis = str(self.dashboard_axis or "x").lower()
        return (id(self.document), axis)

    def _should_prepare_detail_plots_in_background(self, *, force: bool) -> bool:
        if self.document is None or self.free_selection_anchor_idx is not None:
            return False
        if not self._dashboard_plot_visible("spectrogram"):
            return False
        should_defer, _estimate = self._should_defer_detail_plots()
        if should_defer and not force:
            return False
        axis = str(self.dashboard_axis or "x").lower()
        signal = self.document.get_axis_signal(axis)
        if signal is None or len(signal) < DETAIL_SPECTROGRAM_BACKGROUND_MIN_SAMPLES:
            return False
        return not self.spectrogram_view.has_cached_spectrogram(axis)

    def _show_detail_refresh_pending_state(self) -> None:
        self._set_detail_plot_deferred_state(False)
        if self._dashboard_plot_visible("spectrogram"):
            self.spectrogram_view.show_deferred_state("Spectrogram loading")
        if self._dashboard_plot_visible("fft"):
            self.fft_view.show_deferred_state("FFT waiting")
        self._mark_orbit_unloaded()
        if self._dashboard_plot_visible("orbit"):
            self.orbit_view.show_deferred_state("Orbit waiting")

    def _schedule_detail_plot_preparation(self, *, force: bool, reset_views: bool) -> None:
        if self.document is None:
            return
        worker_key = self._current_detail_worker_key()
        if worker_key is None:
            return
        request_id = self._next_detail_refresh_request_id()
        self._detail_refresh_options = (request_id, worker_key, bool(force), bool(reset_views))
        self._show_detail_refresh_pending_state()
        self.statusMessage.emit("Preparing detail plots ...")
        if self._detail_worker_running:
            if self._detail_worker_key == worker_key:
                return
            self._cancel_detail_prep_worker()
        QtCore.QTimer.singleShot(
            40,
            lambda rid=request_id, key=worker_key: self._maybe_start_detail_prep_worker(rid, key),
        )

    def _maybe_start_detail_prep_worker(self, request_id: int, worker_key: tuple[int, str]) -> None:
        if self.document is None:
            return
        latest = self._detail_refresh_options
        if latest is None or int(latest[0]) != int(request_id) or latest[1] != worker_key:
            return
        if self._detail_worker_running:
            if self._detail_worker_key != worker_key:
                self._cancel_detail_prep_worker()
            return
        if not self._should_prepare_detail_plots_in_background(force=bool(latest[2])):
            self._refresh_detail_plots_now(force=bool(latest[2]), reset_views=bool(latest[3]))
            return
        axis = str(worker_key[1])
        signal = self.document.get_axis_signal(axis)
        if signal is None:
            self._refresh_detail_plots_now(force=bool(latest[2]), reset_views=bool(latest[3]))
            return
        self._detail_cancel_requested = False
        self._detail_worker_running = True
        self._detail_worker_key = worker_key
        request = _DetailPlotPrepRequest(
            request_id=int(request_id),
            worker_key=worker_key,
            axis=axis,
            signal=signal,
            fs=float(self.document.fs),
        )
        worker = _DetailPlotPrepWorker(request, lambda: self._detail_cancel_requested)
        worker.finished.connect(self._on_detail_prep_worker_finished)
        worker.failed.connect(self._on_detail_prep_worker_failed)
        get_background_task_manager().start_task(
            worker,
            name="Dashboard detail plot preparation",
            finish_signals=(worker.finished, worker.failed),
            cancel=self._cancel_detail_prep_worker,
        )

    def _on_detail_prep_worker_done(self, worker_key: tuple[int, str]) -> None:
        if self._detail_worker_key == worker_key:
            self._detail_worker_running = False
            self._detail_worker_key = None
        self._detail_cancel_requested = False

    def _on_detail_prep_worker_finished(self, request_id: int, payload: object) -> None:
        data = payload if isinstance(payload, dict) else {}
        worker_key = data.get("worker_key")
        if not isinstance(worker_key, tuple):
            return
        self._on_detail_prep_worker_done(worker_key)
        if self.document is not None and worker_key[0] == id(self.document):
            self.spectrogram_view.store_cached_spectrogram(
                str(data.get("axis") or worker_key[1]),
                data.get("spectrogram"),
            )
        latest = self._detail_refresh_options
        if latest is None:
            return
        if latest[1] != worker_key:
            QtCore.QTimer.singleShot(
                0,
                lambda force=bool(latest[2]), reset=bool(latest[3]): self._refresh_detail_plots(
                    force=force,
                    reset_views=reset,
                ),
            )
            return
        if int(latest[0]) != int(request_id) and self.document is not None:
            # Same spectrogram, newer selection: use the freshly populated cache.
            self._refresh_detail_plots_now(force=bool(latest[2]), reset_views=bool(latest[3]))
            return
        self._refresh_detail_plots_now(force=bool(latest[2]), reset_views=bool(latest[3]))

    def _on_detail_prep_worker_failed(self, _request_id: int, worker_key: object, message: str) -> None:
        if isinstance(worker_key, tuple):
            self._on_detail_prep_worker_done(worker_key)
        latest = self._detail_refresh_options
        if latest is not None and isinstance(worker_key, tuple) and latest[1] != worker_key:
            QtCore.QTimer.singleShot(
                0,
                lambda force=bool(latest[2]), reset=bool(latest[3]): self._refresh_detail_plots(
                    force=force,
                    reset_views=reset,
                ),
            )
            return
        if "canceled" not in str(message).lower():
            self.statusMessage.emit(f"Detail plot preparation failed: {message}")

    def _selection_sample_count(self, selection: tuple[int, int] | None = None) -> int:
        start_idx, end_idx = selection or self.current_selection
        return max(0, int(end_idx) - int(start_idx))

    def _next_orbit_request_id(self) -> int:
        self._orbit_request_id += 1
        return int(self._orbit_request_id)

    def _selection_key(self, selection: tuple[int, int] | None = None) -> tuple[int, int]:
        start_idx, end_idx = selection or self.current_selection
        return int(start_idx), int(end_idx)

    def _sync_orbit_lazy_controls(
        self,
        *,
        status: str = "",
        load_visible: bool = False,
        full_load_visible: bool = False,
        cancel_visible: bool = False,
    ) -> None:
        if not hasattr(self, "orbit_controls_widget"):
            return
        self.orbit_controls_widget.hide()

    def _show_orbit_lazy_placeholder(self, message: str | None = None) -> None:
        self._orbit_loaded = False
        self._orbit_rendered_selection = None
        self.orbit_view.clear_synced_time_marker()
        text = message or (
            f"Orbit paused: {format_count(self._selection_sample_count())} Samples "
            f"(auto <= {format_count(ORBIT_AUTO_RENDER_MAX_SAMPLES)})"
        )
        self.orbit_view.show_deferred_state(
            "Orbit paused",
            action_text="Load reduced Orbit" if self.document is not None and self.selection_active else None,
            action_callback=self._load_reduced_orbit_for_current_selection,
            secondary_action_text="Load full Orbit" if self.document is not None and self.selection_active else None,
            secondary_action_callback=self._load_full_orbit_for_current_selection,
        )
        self._sync_orbit_lazy_controls(
            status=text,
            load_visible=self.document is not None and self.selection_active,
            full_load_visible=self.document is not None and self.selection_active,
            cancel_visible=False,
        )

    def _load_orbit_for_current_selection(self, *, quality: str = "fast") -> None:
        if self.document is None:
            return
        if not self._dashboard_plot_visible("orbit"):
            return
        self._orbit_manual_selection = self._selection_key()
        self._orbit_manual_quality = "precise" if str(quality).lower() == "precise" else "fast"
        self._refresh_orbit_lazy(force=True)

    def _load_reduced_orbit_for_current_selection(self) -> None:
        self._load_orbit_for_current_selection(quality="fast")

    def _load_full_orbit_for_current_selection(self) -> None:
        if self.document is None:
            return
        answer = QtWidgets.QMessageBox.warning(
            self,
            "Load Full Orbit?",
            "Loading the full orbit for a large selection can cause noticeable lag. Continue?",
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.Cancel,
            QtWidgets.QMessageBox.Cancel,
        )
        if answer != QtWidgets.QMessageBox.Yes:
            self.statusMessage.emit("Full orbit loading canceled.")
            return
        self._load_orbit_for_current_selection(quality="precise")

    def _cancel_orbit_render(self) -> None:
        self._next_orbit_request_id()
        self._orbit_rendering = False
        self._orbit_loaded = False
        self._orbit_rendered_selection = None
        self._orbit_manual_selection = None
        if hasattr(self, "orbit_view") and self.orbit_view is not None:
            self.orbit_view.show_deferred_state(
                "Orbit canceled",
                action_text="Load reduced Orbit",
                action_callback=self._load_reduced_orbit_for_current_selection,
                secondary_action_text="Load full Orbit",
                secondary_action_callback=self._load_full_orbit_for_current_selection,
            )
        self._sync_orbit_lazy_controls(
            status="Orbit canceled.",
            load_visible=False,
            cancel_visible=False,
        )
        self.statusMessage.emit("Orbit loading canceled.")

    def _confirm_large_selection(
        self,
        start_idx: int,
        end_idx: int,
        *,
        context_label: str | None = None,
    ) -> bool:
        if self.document is None:
            return True
        estimate = self._build_selection_load_estimate(start_idx, end_idx)
        if not selection_requires_confirmation(estimate):
            return True
        if should_defer_detail_refresh(estimate, fs=self.document.fs):
            self._selection_confirmation_cache().add((int(start_idx), int(end_idx)))
            return True

        selection_key = (int(start_idx), int(end_idx))
        cache = self._selection_confirmation_cache()
        if selection_key in cache:
            return True

        page_label = self._performance_page_label()
        if context_label:
            full_context_label = f"{page_label} | {context_label}"
        else:
            full_context_label = page_label

        dialog = QtWidgets.QMessageBox(self)
        dialog.setIcon(QtWidgets.QMessageBox.Warning)
        dialog.setWindowTitle("Confirm Large Selection")
        dialog.setText("The selected range is large.")
        dialog.setInformativeText(
            build_selection_warning_text(
                context_label=full_context_label,
                estimate=estimate,
            )
        )
        continue_button = dialog.addButton("Continue", QtWidgets.QMessageBox.AcceptRole)
        cancel_button = dialog.addButton("Cancel", QtWidgets.QMessageBox.RejectRole)
        dialog.setDefaultButton(cancel_button)
        dialog.exec()
        if dialog.clickedButton() is continue_button:
            cache.add(selection_key)
            return True
        return False

    def _restore_current_selection_after_guard_cancel(self) -> None:
        if self.document is None:
            return
        self._sync_selection_inputs()
        self._sync_selection_visuals()
        self._update_status_text()

    def _add_axis_checkboxes_to_layout(self, layout: QtWidgets.QHBoxLayout) -> None:
        self.show_x_checkbox = QtWidgets.QCheckBox("X")
        self.show_y_checkbox = QtWidgets.QCheckBox("Y")
        self.show_z_checkbox = QtWidgets.QCheckBox("Z")
        self.show_x_checkbox.setChecked(True)
        for checkbox, axis in (
            (self.show_x_checkbox, "x"),
            (self.show_y_checkbox, "y"),
            (self.show_z_checkbox, "z"),
        ):
            checkbox.setToolTip(f"Show {axis.upper()} axis in the overview and detail plots.")
            checkbox.toggled.connect(lambda checked, key=axis: self._toggle_visible_axis(key, checked))
            layout.addWidget(checkbox)

    def _create_alternate_interval_display(self) -> QtWidgets.QWidget:
        widget = QtWidgets.QWidget()
        widget.setToolTip("Alternate interval that will be swapped in with the alternate button or the A key.")
        layout = QtWidgets.QVBoxLayout(widget)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.alternate_interval_start_label = QtWidgets.QLabel("Start -")
        self.alternate_interval_end_label = QtWidgets.QLabel("End -")
        for label in (self.alternate_interval_start_label, self.alternate_interval_end_label):
            label.setStyleSheet("font-size: 11px;")
            layout.addWidget(label)
        return widget

    @staticmethod
    def _configure_interval_spin_box(spin: QtWidgets.QDoubleSpinBox) -> None:
        spin.setDecimals(4)
        spin.setSingleStep(0.01)
        spin.setMaximumWidth(88)
        spin.setKeyboardTracking(False)
        spin.setLocale(QtCore.QLocale.c())

    def _install_interval_spin_handlers(self, spin: QtWidgets.QDoubleSpinBox) -> None:
        spin.installEventFilter(self)
        line_edit = spin.lineEdit()
        line_edit.installEventFilter(self)
        line_edit.returnPressed.connect(lambda spin=spin: self._commit_interval_input(source_spin=spin))

    def _add_batch_selection_controls_to_layout(self, layout: QtWidgets.QHBoxLayout) -> None:
        self.batch_selector_label = QtWidgets.QLabel("Batch")
        layout.addWidget(self.batch_selector_label, 0, QtCore.Qt.AlignVCenter)

        self.batch_spin = QtWidgets.QSpinBox()
        self.batch_spin.setMinimum(1)
        self.batch_spin.setKeyboardTracking(False)
        self.batch_spin.lineEdit().installEventFilter(self)
        self.batch_spin.valueChanged.connect(self._on_batch_spin_changed)
        layout.addWidget(self.batch_spin, 0, QtCore.Qt.AlignVCenter)

        self.alternate_batch_button = QtWidgets.QPushButton("↔")
        self.alternate_batch_button.setToolTip("Save or swap the alternate batch.")
        self.alternate_batch_button.clicked.connect(self._swap_with_cached_selection)
        layout.addWidget(self.alternate_batch_button, 0, QtCore.Qt.AlignVCenter)

        self.alternate_batch_label = QtWidgets.QLabel("Alt Batch")
        layout.addWidget(self.alternate_batch_label, 0, QtCore.Qt.AlignVCenter)

        self.alternate_batch_spin = QtWidgets.QSpinBox()
        self.alternate_batch_spin.setMinimum(0)
        self.alternate_batch_spin.setSpecialValueText("-")
        self.alternate_batch_spin.setKeyboardTracking(False)
        self.alternate_batch_spin.setToolTip("Batch that will be swapped in with the alternate button or the A key.")
        self.alternate_batch_spin.valueChanged.connect(self._on_alternate_batch_spin_changed)
        layout.addWidget(self.alternate_batch_spin, 0, QtCore.Qt.AlignVCenter)

        self.batch_interval_separator = self._create_separator()
        layout.addWidget(self.batch_interval_separator)

    def _batch_selection_controls(self) -> tuple[QtWidgets.QWidget, ...]:
        return tuple(
            control
            for control in (
                getattr(self, "batch_selector_label", None),
                getattr(self, "batch_spin", None),
                getattr(self, "alternate_batch_button", None),
                getattr(self, "alternate_batch_label", None),
                getattr(self, "alternate_batch_spin", None),
                getattr(self, "batch_interval_separator", None),
            )
            if control is not None
        )

    def _add_selection_toolbar_to_layout(self, layout: QtWidgets.QHBoxLayout) -> None:
        """Populate a horizontal layout with the standard selection toolbar.

        Used by every editing page (Dashboard, Analysis, Comparison) so the
        widgets, ordering, tooltips, and behaviour stay identical without
        copy-paste drift. After this helper returns, the layout contains:

            [stretch] [X][Y][Z] | [Batch Mode] [Prev/Next Batch] |
            [Batch N] [↔ Alt Batch N] || [Start spin][End spin]
            [↔ Alt Interval] | [Track combo] | [Confidence combo] [stretch]

        The matching :pyattr:`undo_button` / :pyattr:`redo_button` /
        :pyattr:`save_button` / :pyattr:`save_next_button` are also created
        as hidden helpers since several inherited methods reference them
        unconditionally - they are not added to ``layout`` here, so each
        subclass can place them where it wants (or leave them hidden).
        """

        layout.setSpacing(8)
        layout.setAlignment(QtCore.Qt.AlignVCenter)
        layout.addStretch(1)

        self._add_axis_checkboxes_to_layout(layout)

        self.batch_mode_checkbox = QtWidgets.QCheckBox("Batch Mode")
        self.batch_mode_checkbox.setChecked(True)
        self.batch_mode_checkbox.setToolTip(
            "Batch Mode selects complete four-revolution batches. Disable it for free time ranges."
        )
        self.batch_mode_checkbox.toggled.connect(self._on_batch_mode_toggled)

        self.prev_batch_button = QtWidgets.QPushButton("Prev Batch")
        self.prev_batch_button.setToolTip("Select the previous batch.")
        self.prev_batch_button.clicked.connect(lambda: self._shift_batch(-1))

        self.next_batch_button = QtWidgets.QPushButton("Next Batch")
        self.next_batch_button.setToolTip("Select the next batch.")
        self.next_batch_button.clicked.connect(lambda: self._shift_batch(1))

        layout.addWidget(self._create_separator())
        self._add_batch_selection_controls_to_layout(layout)

        self.start_label = QtWidgets.QLabel("Start")
        self.start_label.setToolTip("Interval start in seconds.")
        layout.addWidget(self.start_label)
        self.start_spin = QtWidgets.QDoubleSpinBox()
        self._configure_interval_spin_box(self.start_spin)
        self.start_spin.setToolTip("Interval start in seconds. Press Enter to apply.")
        layout.addWidget(self.start_spin)

        self.end_label = QtWidgets.QLabel("End")
        self.end_label.setToolTip("Interval end in seconds.")
        layout.addWidget(self.end_label)
        self.end_spin = QtWidgets.QDoubleSpinBox()
        self._configure_interval_spin_box(self.end_spin)
        self.end_spin.setToolTip("Interval end in seconds. Press Enter to apply.")
        layout.addWidget(self.end_spin)

        self._install_interval_spin_handlers(self.start_spin)
        self._install_interval_spin_handlers(self.end_spin)
        for interval_widget in (
            self.start_spin,
            self.end_spin,
            self.start_spin.lineEdit(),
            self.end_spin.lineEdit(),
        ):
            interval_widget.setContextMenuPolicy(QtCore.Qt.CustomContextMenu)
            interval_widget.customContextMenuRequested.connect(
                lambda pos, widget=interval_widget: self._show_dashboard_plot_visibility_menu(widget, pos)
            )

        self.alternate_interval_button = QtWidgets.QPushButton("↔")
        self.alternate_interval_button.setToolTip("Save or swap the alternate interval.")
        self.alternate_interval_button.clicked.connect(self._swap_with_cached_selection)
        layout.addWidget(self.alternate_interval_button)
        self.alternate_interval_label = QtWidgets.QLabel("Alt Interval:")
        layout.addWidget(self.alternate_interval_label)
        self.alternate_interval_widget = self._create_alternate_interval_display()
        layout.addWidget(self.alternate_interval_widget)

        layout.addWidget(self._create_separator())
        layout.addWidget(QtWidgets.QLabel("Track"))
        self.active_track_combo = QtWidgets.QComboBox()
        self.active_track_combo.addItem("Stability", "stability")
        self.active_track_combo.addItem("Process", "engagement")
        self.active_track_combo.setToolTip(
            "Active label track. Toggle with T."
        )
        self.active_track_combo.currentIndexChanged.connect(self._on_active_track_changed)
        layout.addWidget(self.active_track_combo)

        layout.addWidget(self._create_separator())
        layout.addWidget(QtWidgets.QLabel("Confidence"))
        self.confidence_combo = QtWidgets.QComboBox()
        self.confidence_combo.setToolTip(CONFIDENCE_COMBO_TOOLTIP)
        for index, (label, value) in enumerate(CONFIDENCE_LEVELS):
            self.confidence_combo.addItem(format_confidence_level_label(label), value)
            color = QtGui.QColor(self._confidence_color(index))
            self.confidence_combo.setItemData(
                index,
                color,
                QtCore.Qt.ForegroundRole,
            )
            self.confidence_combo.setItemData(
                index,
                confidence_level_tooltip(label, value),
                QtCore.Qt.ToolTipRole,
            )
        self.confidence_combo.currentIndexChanged.connect(self._update_confidence_visual)
        layout.addWidget(self.confidence_combo)
        self.confidence_state_label = QtWidgets.QLabel()
        self.confidence_state_label.hide()

        # Hidden action buttons used by inherited methods (Undo/Redo/Save shortcuts).
        # They are kept off the toolbar - the shortcuts and the main-window
        # actions drive these calls instead.
        self.undo_button = QtWidgets.QPushButton("Undo")
        self.undo_button.clicked.connect(self.undo)
        self.undo_button.hide()
        self.redo_button = QtWidgets.QPushButton("Redo")
        self.redo_button.clicked.connect(self.redo)
        self.redo_button.hide()
        self.save_button = QtWidgets.QPushButton("Save")
        self.save_button.clicked.connect(self.saveRequested.emit)
        self.save_button.hide()
        self.save_next_button = QtWidgets.QPushButton("Save + Next")
        self.save_next_button.clicked.connect(self.saveAndNextRequested.emit)
        self.save_next_button.hide()

        layout.addStretch(1)

    def _build_ui(self) -> None:
        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(8)

        header_row = QtWidgets.QHBoxLayout()
        self.file_label = QtWidgets.QLabel("No file loaded")
        self.file_label.setStyleSheet("font-weight: 600;")
        header_row.addWidget(self.file_label)

        self.mode_button = QtWidgets.QPushButton()
        self.mode_button.setToolTip("Switch between Batch Mode and Free Mode.")
        self.mode_button.clicked.connect(lambda: self.batch_mode_checkbox.toggle())
        header_row.addWidget(self.mode_button)

        self.zoom_mode_button = QtWidgets.QPushButton("Zoom: Pan")
        self.zoom_mode_button.setToolTip("Switch between pan and rectangle zoom. Shortcut: F.")
        self.zoom_mode_button.clicked.connect(self._toggle_zoom_mode)
        header_row.addWidget(self.zoom_mode_button)

        self.segment_stats_button = QtWidgets.QPushButton("Statistics")
        self.segment_stats_button.setToolTip("Show metrics for the current segment.")
        self.segment_stats_button.clicked.connect(self._show_segment_statistics)
        header_row.addWidget(self.segment_stats_button)

        header_row.addStretch(1)
        self.status_label = QtWidgets.QLabel("")
        header_row.addWidget(self.status_label)
        root.addLayout(header_row)

        self.overview_container = QtWidgets.QWidget()
        overview_container_layout = QtWidgets.QVBoxLayout(self.overview_container)
        overview_container_layout.setContentsMargins(0, 0, 0, 0)
        overview_container_layout.setSpacing(2)

        self.overview_view = OverviewPlotWidget()
        self.overview_view.set_legend_config_key("dashboard_overview_plot")
        self.overview_view.set_label_track(self.active_label_track)
        self.overview_view.set_boundary_mode(self.label_boundary_mode)
        self.overview_view.selectionChanged.connect(self._on_overview_selection_changed)
        self.overview_view.viewportChanged.connect(self._on_overview_viewport_changed)
        self.overview_view.pointActivated.connect(self._on_overview_point_clicked)
        self.overview_view.modifiedPointActivated.connect(self._on_overview_modified_point_clicked)
        self.overview_view.pendingAnchorMoved.connect(self._on_free_selection_anchor_moved)
        self.overview_view.boundaryLabelActivated.connect(self._on_overview_boundary_label_clicked)
        self.overview_view.labelContextRequested.connect(self._show_overview_label_context_menu)
        self.overview_view.viewportGeometryChanged.connect(self._sync_label_tracks_viewport_geometry)
        overview_container_layout.addWidget(self.overview_view, stretch=1)
        self.label_tracks_view = LabelTracksWidget()
        self.label_tracks_view.set_boundary_mode(self.label_boundary_mode)
        self.label_tracks_view.segmentSelectionRequested.connect(self._on_label_track_segment_selected)
        self.label_tracks_view.segmentContextRequested.connect(self._show_label_track_context_menu)
        overview_container_layout.addWidget(self.label_tracks_view)
        self.overview_panel = MaximizablePanel(
            self.overview_container,
            title="Acceleration Labeling",
        )
        self.overview_view.set_maximizable_panel(self.overview_panel)
        root.addWidget(self.overview_panel, stretch=2)

        self.selection_toolbar_widget = QtWidgets.QWidget(self)
        self.selection_toolbar_widget.setContextMenuPolicy(QtCore.Qt.CustomContextMenu)
        self.selection_toolbar_widget.customContextMenuRequested.connect(
            lambda pos: self._show_dashboard_plot_visibility_menu(self.selection_toolbar_widget, pos)
        )
        selection_row = QtWidgets.QHBoxLayout(self.selection_toolbar_widget)
        selection_row.setContentsMargins(0, 0, 0, 0)
        self._add_selection_toolbar_to_layout(selection_row)
        root.addWidget(self.selection_toolbar_widget)
        self.overview_panel.set_detached_header_widget(self.selection_toolbar_widget)
        self.overview_panel.detachedChanged.connect(self._on_overview_panel_detached_changed)

        self.bottom_splitter = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        self.spectrogram_panel = QtWidgets.QWidget()
        self.spectrogram_panel.setMinimumWidth(0)
        self.spectrogram_panel.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)
        spectrogram_layout = QtWidgets.QVBoxLayout(self.spectrogram_panel)
        spectrogram_layout.setContentsMargins(0, 0, 0, 0)
        spectrogram_layout.setSpacing(4)

        self.spectrogram_view = SpectrogramWidget()
        self.spectrogram_view.plot.set_legend_config_key("dashboard_spectrogram_plot")
        self.spectrogram_view.set_selection_overlay_visible(self.spectrogram_selection_overlay_enabled)
        spectrogram_layout.addWidget(self.spectrogram_view, stretch=1)

        self.spectrogram_controls_widget = QtWidgets.QWidget(self.spectrogram_panel)
        self.spectrogram_controls_widget.hide()
        spectrogram_controls = QtWidgets.QHBoxLayout(self.spectrogram_controls_widget)
        spectrogram_controls.setContentsMargins(0, 0, 0, 0)
        spectrogram_controls.setSpacing(18)
        spectrogram_controls.addStretch(1)
        self.spectrogram_freq_persist_checkbox = QtWidgets.QCheckBox("Keep F Range")
        self.spectrogram_freq_persist_checkbox.toggled.connect(self._toggle_spectrogram_frequency_persistency)
        spectrogram_controls.addWidget(self.spectrogram_freq_persist_checkbox)
        self.spectrogram_full_persist_checkbox = QtWidgets.QCheckBox("Keep Full Zoom")
        self.spectrogram_full_persist_checkbox.toggled.connect(self._toggle_spectrogram_full_persistency)
        spectrogram_controls.addWidget(self.spectrogram_full_persist_checkbox)
        self.crosshair_sync_checkbox = QtWidgets.QCheckBox("Cursor sync")
        self.crosshair_sync_checkbox.toggled.connect(self._toggle_crosshair_sync)
        spectrogram_controls.addWidget(self.crosshair_sync_checkbox)
        spectrogram_controls.addStretch(1)

        self.fft_view = FFTWidget()
        self.fft_view.set_legend_config_key("dashboard_fft_plot")
        self.orbit_panel = QtWidgets.QWidget()
        self.orbit_panel.setMinimumWidth(0)
        self.orbit_panel.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)
        orbit_panel_layout = QtWidgets.QVBoxLayout(self.orbit_panel)
        orbit_panel_layout.setContentsMargins(0, 0, 0, 0)
        orbit_panel_layout.setSpacing(4)

        self.orbit_view = OrbitWidget()
        self.orbit_view.set_legend_config_key("dashboard_orbit_plot")
        orbit_panel_layout.addWidget(self.orbit_view, stretch=1)

        self.orbit_controls_widget = QtWidgets.QWidget(self.orbit_panel)
        self.orbit_controls_widget.hide()
        orbit_controls_bottom = QtWidgets.QHBoxLayout(self.orbit_controls_widget)
        orbit_controls_bottom.setContentsMargins(0, 0, 0, 0)
        orbit_controls_bottom.setSpacing(18)
        orbit_controls_bottom.addStretch(1)
        self.orbit_lazy_status_label = QtWidgets.QLabel("")
        orbit_controls_bottom.addWidget(self.orbit_lazy_status_label)
        self.load_orbit_button = QtWidgets.QPushButton("Load reduced Orbit")
        self.load_orbit_button.clicked.connect(self._load_reduced_orbit_for_current_selection)
        orbit_controls_bottom.addWidget(self.load_orbit_button)
        self.load_full_orbit_button = QtWidgets.QPushButton("Load full Orbit")
        self.load_full_orbit_button.clicked.connect(self._load_full_orbit_for_current_selection)
        orbit_controls_bottom.addWidget(self.load_full_orbit_button)
        self.cancel_orbit_button = QtWidgets.QPushButton("Cancel")
        self.cancel_orbit_button.clicked.connect(self._cancel_orbit_render)
        orbit_controls_bottom.addWidget(self.cancel_orbit_button)
        self.orbit_zoom_persist_checkbox = QtWidgets.QCheckBox("Keep Orbit View")
        self.orbit_zoom_persist_checkbox.toggled.connect(self._toggle_orbit_zoom_persistency)
        orbit_controls_bottom.addWidget(self.orbit_zoom_persist_checkbox)
        self.orbit_time_sync_checkbox = QtWidgets.QCheckBox("Sync Orbit Time")
        self.orbit_time_sync_checkbox.setChecked(self.orbit_time_sync_enabled)
        self.orbit_time_sync_checkbox.toggled.connect(self._toggle_orbit_time_sync)
        orbit_controls_bottom.addWidget(self.orbit_time_sync_checkbox)
        orbit_controls_bottom.addStretch(1)

        self.spectrogram_plot_panel = MaximizablePanel(self.spectrogram_panel, title="Spectrogram")
        self.fft_plot_panel = MaximizablePanel(self.fft_view, title="FFT")
        self.orbit_plot_panel = MaximizablePanel(self.orbit_panel, title="Orbit")
        self.spectrogram_view.set_maximizable_panel(self.spectrogram_plot_panel)
        self.fft_view.set_maximizable_panel(self.fft_plot_panel)
        self.orbit_view.set_maximizable_panel(self.orbit_plot_panel)
        for _plot_key, panel, _weight in self._dashboard_plot_panels():
            panel.detachedChanged.connect(self._on_detail_plot_detached_changed)

        self.bottom_splitter.addWidget(self.spectrogram_plot_panel)
        self.bottom_splitter.addWidget(self.fft_plot_panel)
        self.bottom_splitter.addWidget(self.orbit_plot_panel)
        self.bottom_splitter.setChildrenCollapsible(False)
        self.bottom_splitter.setStretchFactor(0, 5)
        self.bottom_splitter.setStretchFactor(1, 3)
        self.bottom_splitter.setStretchFactor(2, 3)
        root.addWidget(self.bottom_splitter, stretch=3)
        self.spectrogram_view.plot.cursorMoved.connect(self._sync_overview_cursor_from_spectrogram)
        self.spectrogram_view.plot.cursorLeft.connect(self._clear_synced_time_cursors)
        self.overview_view.cursorMoved.connect(self._sync_spectrogram_cursor_from_overview)
        self.overview_view.cursorLeft.connect(self._clear_synced_time_cursors)

        self.plot_controls_widget = QtWidgets.QWidget(self)
        self.plot_controls_widget.hide()
        plot_controls = QtWidgets.QGridLayout(self.plot_controls_widget)
        plot_controls.setHorizontalSpacing(12)
        plot_controls.setColumnStretch(0, 5)
        plot_controls.setColumnStretch(1, 3)
        plot_controls.setColumnStretch(2, 3)

        detail_controls = QtWidgets.QHBoxLayout()
        detail_controls.addStretch(1)
        detail_controls.addWidget(QtWidgets.QLabel("Detail Axis"))
        self.axis_combo = QtWidgets.QComboBox()
        self.axis_combo.addItems(["x", "y", "z"])
        self.axis_combo.currentTextChanged.connect(self._on_axis_changed)
        detail_controls.addWidget(self.axis_combo)
        detail_controls.addStretch(1)
        plot_controls.addLayout(detail_controls, 0, 0)

        self.fft_controls_widget = QtWidgets.QWidget()
        fft_controls = QtWidgets.QHBoxLayout(self.fft_controls_widget)
        fft_controls.setContentsMargins(0, 0, 0, 0)
        fft_controls.addStretch(1)
        self.fft_controls_label = QtWidgets.QLabel("FFT")
        fft_controls.addWidget(self.fft_controls_label)
        self.fft_domain_combo = QtWidgets.QComboBox()
        self.fft_domain_combo.addItems(["acceleration", "velocity", "displacement"])
        self.fft_domain_combo.currentTextChanged.connect(self._on_fft_domain_changed)
        fft_controls.addWidget(self.fft_domain_combo)
        self.fft_scale_combo = QtWidgets.QComboBox()
        self.fft_scale_combo.addItems(["linear", "log"])
        self.fft_scale_combo.currentTextChanged.connect(self._on_fft_scale_changed)
        fft_controls.addWidget(self.fft_scale_combo)
        self.pin_reference_checkbox = self._create_fft_reference_checkbox()
        fft_controls.addWidget(self.pin_reference_checkbox)
        fft_controls.addStretch(1)
        plot_controls.addWidget(self.fft_controls_widget, 0, 1)

        orbit_controls = QtWidgets.QHBoxLayout()
        orbit_controls.addStretch(1)
        self.orbit_dimension_button = QtWidgets.QPushButton("View: 2D")
        self.orbit_dimension_button.setToolTip("Switch the displacement/orbit view between 2D and 3D.")
        self.orbit_dimension_button.clicked.connect(self._toggle_orbit_dimension_mode)
        orbit_controls.addWidget(self.orbit_dimension_button)
        self.orbit_correction_button = QtWidgets.QPushButton("Orbit Correction: COM")
        self.orbit_correction_button.setToolTip(
            "COM correction overlays revolutions by their center of mass. Standard keeps the raw alignment."
        )
        self.orbit_correction_button.clicked.connect(self._toggle_orbit_correction_mode)
        orbit_controls.addWidget(self.orbit_correction_button)
        orbit_controls.addStretch(1)
        plot_controls.addLayout(orbit_controls, 0, 2)

        # Undo/Redo/Save/Save+Next buttons are created (hidden) by
        # _add_selection_toolbar_to_layout earlier. The shortcuts and the
        # main-window actions are the user-facing entry points.

        self._apply_dashboard_plot_visibility(refresh=False)
        self._install_dashboard_plot_context_menus()
        self._sync_fft_plot_mode_controls()
        self._update_mode_button()
        self._update_confidence_visual()
        self._update_spectrogram_option_controls()

    def eventFilter(self, obj, event):  # noqa: N802
        interval_sources = [
            (spin, spin.lineEdit())
            for spin in (getattr(self, "start_spin", None), getattr(self, "end_spin", None))
            if spin is not None
        ]
        interval_widgets = {widget for spin, line_edit in interval_sources for widget in (spin, line_edit)}
        batch_spin = getattr(self, "batch_spin", None)
        batch_widgets = set()
        if batch_spin is not None:
            batch_widgets.update((batch_spin, batch_spin.lineEdit()))
        if event.type() == QtCore.QEvent.KeyPress and obj in interval_widgets.union(batch_widgets):
            key = event.key()
            mods = event.modifiers()
            if obj in batch_widgets and key in (QtCore.Qt.Key_Return, QtCore.Qt.Key_Enter):
                batch_spin.interpretText()
                self._on_batch_spin_changed(batch_spin.value())
                return True
            if obj in batch_widgets:
                return super().eventFilter(obj, event)
            if key in (QtCore.Qt.Key_Tab, QtCore.Qt.Key_Backtab, QtCore.Qt.Key_F2):
                self._cycle_interval_focus()
                return True
            if key in (QtCore.Qt.Key_Return, QtCore.Qt.Key_Enter):
                source_spin = next((spin for spin, line_edit in interval_sources if obj in (spin, line_edit)), None)
                self._commit_interval_input(source_spin=source_spin)
                return True
            if mods & (QtCore.Qt.ControlModifier | QtCore.Qt.MetaModifier):
                if key in (QtCore.Qt.Key_Backspace, QtCore.Qt.Key_Delete):
                    self._clear_active_input()
                    return True
        return super().eventFilter(obj, event)

    def _create_separator(self) -> QtWidgets.QFrame:
        line = QtWidgets.QFrame()
        line.setFrameShape(QtWidgets.QFrame.VLine)
        line.setFrameShadow(QtWidgets.QFrame.Sunken)
        return line

    def _create_fft_reference_checkbox(self) -> QtWidgets.QCheckBox:
        checkbox = QtWidgets.QCheckBox("Pin Reference")
        checkbox.toggled.connect(self._toggle_fft_reference)
        return checkbox

    def _install_dashboard_plot_context_menus(self) -> None:
        self.overview_view.add_context_menu_builder(self._add_overview_context_menu_actions)
        self.spectrogram_view.plot.add_context_menu_builder(self._add_spectrogram_context_menu_actions)
        self.fft_view.add_context_menu_builder(self._add_fft_context_menu_actions)
        self.orbit_view.add_context_menu_builder(self._add_orbit_context_menu_actions)

    def _axis_available(self, axis: str) -> bool:
        if self.document is None:
            return axis == "x"
        return self.document.get_axis_signal(axis) is not None

    def _add_signal_axis_menu(self, menu: QtWidgets.QMenu, *, title: str = "Signal Axis") -> None:
        axis_menu = menu.addMenu(title)
        for axis in ("x", "y", "z"):
            action = axis_menu.addAction(axis.upper())
            action.setCheckable(True)
            action.setChecked(self.dashboard_axis == axis)
            action.setEnabled(self._axis_available(axis))
            action.triggered.connect(
                lambda _checked=False, key=axis: self._set_dashboard_axis(key)
            )

    def _add_overview_axis_menu(self, menu: QtWidgets.QMenu) -> None:
        axis_menu = menu.addMenu("Overview Axes")
        for axis in ("x", "y", "z"):
            action = axis_menu.addAction(axis.upper())
            action.setCheckable(True)
            action.setChecked(bool(self.visible_axes.get(axis, False)))
            action.setEnabled(self._axis_available(axis))
            action.triggered.connect(
                lambda checked=False, key=axis: self._set_overview_axis_visible(key, checked)
            )

    def _add_label_boundary_mode_actions(self, menu: QtWidgets.QMenu) -> None:
        confidence_action = menu.addAction("Show Confidence Boundaries")
        confidence_action.setCheckable(True)
        confidence_action.setChecked(self._include_confidence_boundaries())
        confidence_action.triggered.connect(
            lambda checked=False: self._set_label_boundary_mode(
                "labels_confidence" if checked else "labels"
            )
        )

    def _add_overview_context_menu_actions(self, menu: QtWidgets.QMenu) -> None:
        self._add_overview_axis_menu(menu)
        menu.addSeparator()
        self._add_label_boundary_mode_actions(menu)
        self._add_dashboard_plot_visibility_menu(menu)

    def _add_spectrogram_context_menu_actions(self, menu: QtWidgets.QMenu) -> None:
        self._add_signal_axis_menu(menu)
        self._add_dashboard_plot_visibility_menu(menu)
        persist_menu = menu.addMenu("Spectrogram Zoom Persistence")
        persist_options = (
            ("Off", "off"),
            ("Keep Frequency Range", "y_only"),
            ("Keep Full Zoom", "full"),
        )
        for label, mode in persist_options:
            action = persist_menu.addAction(label)
            action.setCheckable(True)
            action.setChecked(self.spectrogram_zoom_persist_mode == mode)
            action.triggered.connect(
                lambda _checked=False, current=mode: self._set_spectrogram_zoom_persist_mode(current)
            )
        cursor_sync_action = menu.addAction("Cursor Sync")
        cursor_sync_action.setCheckable(True)
        cursor_sync_action.setChecked(bool(self.crosshair_sync_enabled))
        cursor_sync_action.triggered.connect(self._toggle_crosshair_sync)
        selection_overlay_action = menu.addAction("Show Selected Interval")
        selection_overlay_action.setCheckable(True)
        selection_overlay_action.setChecked(bool(self.spectrogram_selection_overlay_enabled))
        selection_overlay_action.triggered.connect(self._toggle_spectrogram_selection_overlay)

    def _add_fft_context_menu_actions(self, menu: QtWidgets.QMenu) -> None:
        self._add_signal_axis_menu(menu)
        self._add_dashboard_plot_visibility_menu(menu)
        plot_type_menu = QtWidgets.QMenu("Plot Type", menu)
        menu.addMenu(plot_type_menu)
        for label, mode in (("Normal FFT", "fft"), ("Order FFT", "order")):
            action = plot_type_menu.addAction(label)
            action.setCheckable(True)
            action.setChecked(self.fft_plot_mode == mode)
            action.triggered.connect(
                lambda _checked=False, value=mode: self._set_fft_plot_mode(value)
            )
        domain_menu = QtWidgets.QMenu("FFT Domain", menu)
        menu.addMenu(domain_menu)
        domain_menu.setEnabled(self.fft_plot_mode == "fft")
        for domain in ("acceleration", "velocity", "displacement"):
            action = domain_menu.addAction(domain.title())
            action.setCheckable(True)
            action.setChecked(self.fft_domain == domain)
            action.triggered.connect(
                lambda _checked=False, value=domain: self._set_fft_domain(value)
            )
        scale_menu = QtWidgets.QMenu("FFT Scale", menu)
        menu.addMenu(scale_menu)
        for scale in ("linear", "log"):
            action = scale_menu.addAction(scale.title())
            action.setCheckable(True)
            action.setChecked(self.fft_scale == scale)
            action.triggered.connect(
                lambda _checked=False, value=scale: self._set_fft_scale(value)
            )
        persist_menu = QtWidgets.QMenu("FFT Zoom Persistence", menu)
        menu.addMenu(persist_menu)
        persist_options = (
            ("Off", "off"),
            ("Keep Frequency Range", "x_only"),
            ("Keep Full Zoom", "full"),
        )
        for label, mode in persist_options:
            action = persist_menu.addAction(label)
            action.setCheckable(True)
            action.setChecked(self.fft_zoom_persist_mode == mode)
            action.triggered.connect(
                lambda _checked=False, current=mode: self._set_fft_zoom_persist_mode(current)
            )
        pin_action = menu.addAction("Pin Reference")
        pin_action.setCheckable(True)
        pin_action.setChecked(self.get_fft_reference_snapshot() is not None)
        pin_action.setEnabled(self.document is not None and self.fft_plot_mode == "fft")
        pin_action.triggered.connect(self._set_fft_reference_pinned)

    def _add_orbit_context_menu_actions(self, menu: QtWidgets.QMenu) -> None:
        self._add_signal_axis_menu(menu)
        self._add_dashboard_plot_visibility_menu(menu)
        dimension_menu = menu.addMenu("Orbit View")
        for label, mode in (("2D", "2d"), ("3D", "3d")):
            action = dimension_menu.addAction(label)
            action.setCheckable(True)
            action.setChecked(self.orbit_dimension_mode == mode)
            action.setEnabled(mode != "3d" or self.orbit_view.is_3d_available())
            action.triggered.connect(
                lambda _checked=False, value=mode: self._set_orbit_dimension_mode(value)
            )
        correction_menu = menu.addMenu("Orbit Correction")
        for label, mode in (("Center of Mass", "centerofmass"), ("Standard", "standard")):
            action = correction_menu.addAction(label)
            action.setCheckable(True)
            action.setChecked(self.orbit_correction_mode == mode)
            action.triggered.connect(
                lambda _checked=False, value=mode: self._set_orbit_correction_mode(value)
            )
        keep_view_action = menu.addAction("Keep Orbit View")
        keep_view_action.setCheckable(True)
        keep_view_action.setChecked(bool(self.orbit_zoom_persist_enabled))
        keep_view_action.triggered.connect(self._toggle_orbit_zoom_persistency)
        sync_action = menu.addAction("Sync Orbit Time")
        sync_action.setCheckable(True)
        sync_action.setChecked(bool(self.orbit_time_sync_enabled))
        sync_action.triggered.connect(self._toggle_orbit_time_sync)

    def _set_overview_axis_visible(self, axis: str, checked: bool) -> None:
        checkbox = {
            "x": self.show_x_checkbox,
            "y": self.show_y_checkbox,
            "z": self.show_z_checkbox,
        }.get(axis)
        if checkbox is not None and checkbox.isChecked() != bool(checked):
            checkbox.setChecked(bool(checked))
            return
        self._toggle_visible_axis(axis, bool(checked))

    def _set_dashboard_axis(self, axis: str) -> None:
        axis = str(axis or "x").lower()
        if axis not in {"x", "y", "z"}:
            axis = "x"
        if not self._axis_available(axis):
            self.statusMessage.emit(f"Axis {axis.upper()} is not available for this file.")
            return
        if self.dashboard_axis == axis:
            return
        self.dashboard_axis = axis
        combo = getattr(self, "axis_combo", None)
        if combo is not None and combo.currentText() != axis:
            blocker = QtCore.QSignalBlocker(combo)
            combo.setCurrentText(axis)
            del blocker
        if self.document is not None:
            self._refresh_detail_plots()

    def _show_only_dashboard_axis(self, axis: str) -> None:
        axis = str(axis or "x").lower()
        if axis not in {"x", "y", "z"}:
            axis = "x"
        if not self._axis_available(axis):
            self.statusMessage.emit(f"Axis {axis.upper()} is not available for this file.")
            return

        next_visible_axes = {key: key == axis for key in ("x", "y", "z")}
        overview_changed = next_visible_axes != self.visible_axes
        self.visible_axes = next_visible_axes

        for key, checkbox in (
            ("x", self.show_x_checkbox),
            ("y", self.show_y_checkbox),
            ("z", self.show_z_checkbox),
        ):
            blocker = QtCore.QSignalBlocker(checkbox)
            checkbox.setChecked(key == axis)
            del blocker

        self._set_dashboard_axis(axis)
        if overview_changed and self.document is not None:
            self._refresh_overview()
        self.statusMessage.emit(f"Dashboard axis: {axis.upper()} only.")

    def _sync_fft_plot_mode_controls(self) -> None:
        is_order = self.fft_plot_mode == "order"
        if hasattr(self, "fft_controls_label"):
            self.fft_controls_label.setText("Order FFT" if is_order else "FFT")
        if hasattr(self, "fft_plot_panel"):
            self.fft_plot_panel.set_panel_title("Order FFT" if is_order else "FFT")
        if hasattr(self, "fft_domain_combo"):
            self.fft_domain_combo.setEnabled(not is_order)
        if hasattr(self, "pin_reference_checkbox"):
            self.pin_reference_checkbox.setEnabled(self.document is not None and not is_order)
            if is_order:
                self.pin_reference_checkbox.setToolTip(
                    "Reference overlay is available for normal FFT."
                )
            else:
                self.pin_reference_checkbox.setToolTip(
                    self._format_fft_reference_tooltip(self.get_fft_reference_snapshot())
                )

    def _set_fft_plot_mode(self, mode: str) -> None:
        value = "order" if str(mode or "").strip().lower() == "order" else "fft"
        if self.fft_plot_mode == value:
            return
        self.fft_plot_mode = value
        self._sync_fft_plot_mode_controls()
        if self.document is not None:
            self._refresh_detail_plots(reset_views=True)
        label = "Order FFT" if value == "order" else "Normal FFT"
        self.statusMessage.emit(f"Dashboard FFT plot: {label}.")

    def _set_fft_domain(self, fft_domain: str) -> None:
        value = str(fft_domain or "acceleration").lower()
        if value not in {"acceleration", "velocity", "displacement"}:
            value = "acceleration"
        if self.fft_domain == value:
            return
        self.fft_domain = value
        combo = getattr(self, "fft_domain_combo", None)
        if combo is not None and combo.currentText() != value:
            blocker = QtCore.QSignalBlocker(combo)
            combo.setCurrentText(value)
            del blocker
        if self.document is not None:
            self._refresh_detail_plots()

    def _set_fft_scale(self, fft_scale: str) -> None:
        value = "log" if str(fft_scale or "").lower() == "log" else "linear"
        if self.fft_scale == value:
            return
        self.fft_scale = value
        combo = getattr(self, "fft_scale_combo", None)
        if combo is not None and combo.currentText() != value:
            blocker = QtCore.QSignalBlocker(combo)
            combo.setCurrentText(value)
            del blocker
        if self.document is not None:
            self._refresh_detail_plots()

    def _set_fft_reference_pinned(self, checked: bool) -> None:
        checkbox = getattr(self, "pin_reference_checkbox", None)
        if checkbox is not None and checkbox.isChecked() != bool(checked):
            checkbox.setChecked(bool(checked))
            return
        self._toggle_fft_reference(bool(checked))

    @classmethod
    def get_fft_reference_snapshot(cls) -> FFTReferenceSnapshot | None:
        return DashboardPage._global_fft_reference

    def _format_fft_reference_tooltip(self, snapshot: FFTReferenceSnapshot | None) -> str:
        if snapshot is None:
            return "Pin the current FFT selection as reference."
        return (
            f"Reference: {snapshot.name}\n"
            f"Duration: {snapshot.duration_s:.3f} s\n"
            f"RPM: {snapshot.rpm:.1f}"
        )

    def _extract_reference_bisection(self, start_idx: int, end_idx: int) -> np.ndarray:
        selection_length = max(0, int(end_idx) - int(start_idx))
        batch_plan = getattr(self.document, "batch_plan", {}) or {}
        full_bisection = None if self.document is None else batch_plan.get("full_bisection")
        if full_bisection is not None:
            bisection = np.asarray(full_bisection, dtype=int)[start_idx:end_idx]
            if len(bisection) == selection_length:
                return bisection.copy()
        if self.document is None:
            return np.zeros(selection_length, dtype=int)
        return np.asarray(
            build_uniform_bisection(
                selection_length,
                getattr(self.document, "fs", None),
                getattr(self.document, "rpm", None),
            ),
            dtype=int,
        )

    def _nominal_revolution_length_samples(self) -> int:
        if self.document is None:
            return 1
        rpm = float(getattr(self.document, "rpm", 0.0) or 0.0)
        fs = float(getattr(self.document, "fs", 0.0) or 0.0)
        if rpm > 0 and fs > 0:
            return max(1, int(round(fs * 60.0 / rpm)))
        if fs > 0:
            return max(1, int(round(fs * 0.2)))
        return 1

    def _batch_based_revolution_length_samples(self) -> int | None:
        if self.document is None:
            return None
        lengths = [
            int(end) - int(start)
            for start, end in (getattr(self.document, "batch_ranges", None) or [])
            if int(end) > int(start)
        ]
        if not lengths:
            return None
        return max(1, int(round(float(np.median(np.asarray(lengths, dtype=float))) / 4.0)))

    def _local_revolution_length_samples(self, sample_idx: int) -> int:
        if self.document is None:
            return 1
        n_samples = len(self.document.signal_x)
        if n_samples <= 0:
            return 1
        sample_idx = max(0, min(int(sample_idx), n_samples - 1))
        rev_ranges = self._get_document_revolution_ranges()
        if rev_ranges:
            for start_idx, end_idx in rev_ranges:
                if start_idx <= sample_idx < end_idx:
                    return max(1, int(end_idx) - int(start_idx))
            nearest_start, nearest_end = min(
                rev_ranges,
                key=lambda current_range: min(
                    abs(sample_idx - int(current_range[0])),
                    abs(sample_idx - int(current_range[1])),
                ),
            )
            return max(1, int(nearest_end) - int(nearest_start))
        batch_rev_len = self._batch_based_revolution_length_samples()
        if batch_rev_len is not None:
            return batch_rev_len
        return self._nominal_revolution_length_samples()

    def _get_document_bisection(self) -> np.ndarray:
        if self.document is None:
            return np.zeros(0, dtype=int)
        n_samples = len(self.document.signal_x)
        batch_plan = getattr(self.document, "batch_plan", {}) or {}
        full_bisection = batch_plan.get("full_bisection")
        if full_bisection is None:
            return np.asarray(
                build_uniform_bisection(
                    n_samples,
                    getattr(self.document, "fs", None),
                    getattr(self.document, "rpm", None),
                ),
                dtype=int,
            )
        bisection = np.asarray(full_bisection, dtype=int).ravel()
        if len(bisection) < n_samples:
            return np.asarray(
                build_uniform_bisection(
                    n_samples,
                    getattr(self.document, "fs", None),
                    getattr(self.document, "rpm", None),
                ),
                dtype=int,
            )
        return bisection[:n_samples]

    def _get_document_revolution_ranges(self) -> list[tuple[int, int]]:
        if self.document is None:
            return []
        bisection = self._get_document_bisection()
        rev_starts = np.where(bisection == 1)[0]
        if len(rev_starts) < 2:
            return []
        return [
            (int(start_idx), int(end_idx))
            for start_idx, end_idx in get_revolution_ranges_from_bisection(
                bisection,
                signal_length=len(self.document.signal_x),
                min_length=1,
                include_terminal=False,
            )
            if int(end_idx) > int(start_idx)
        ]

    def _get_one_revolution_selection_for_sample(self, sample_idx: int) -> tuple[int, int]:
        if self.document is None:
            return (0, 1)
        n_samples = len(self.document.signal_x)
        if n_samples <= 0:
            return (0, 1)
        sample_idx = max(0, min(int(sample_idx), n_samples - 1))
        for start_idx, end_idx in self._get_document_revolution_ranges():
            if start_idx <= sample_idx < end_idx:
                return self._clamp_selection(start_idx, end_idx)

        rev_len = min(n_samples, self._nominal_revolution_length_samples())
        start_idx = sample_idx - (rev_len // 2)
        start_idx = max(0, min(start_idx, n_samples - rev_len))
        return self._clamp_selection(start_idx, start_idx + rev_len)

    def _get_initial_free_selection(self) -> tuple[int, int]:
        if self.document is None:
            return (0, 1)
        rev_ranges = self._get_document_revolution_ranges()
        if rev_ranges:
            return self._clamp_selection(*rev_ranges[0])
        rev_len = min(len(self.document.signal_x), self._nominal_revolution_length_samples())
        return self._clamp_selection(0, rev_len)

    def _get_one_revolution_end_from_start(self, start_idx: int) -> int:
        if self.document is None:
            return max(1, int(start_idx) + 1)
        n_samples = len(self.document.signal_x)
        start_idx = max(0, min(int(start_idx), max(0, n_samples - 1)))
        for rev_start, rev_end in self._get_document_revolution_ranges():
            if rev_start == start_idx:
                return int(rev_end)
        return min(n_samples, start_idx + self._local_revolution_length_samples(start_idx))

    def _get_one_revolution_start_from_end(self, end_idx: int) -> int:
        if self.document is None:
            return max(0, int(end_idx) - 1)
        n_samples = len(self.document.signal_x)
        end_idx = max(1, min(int(end_idx), n_samples))
        for rev_start, rev_end in self._get_document_revolution_ranges():
            if rev_end == end_idx:
                return int(rev_start)
        return max(0, end_idx - self._local_revolution_length_samples(end_idx - 1))

    def _build_fft_reference_snapshot(self) -> FFTReferenceSnapshot | None:
        if self.document is None:
            return None
        start_idx, end_idx = self._clamp_selection(*self.current_selection)
        if end_idx <= start_idx:
            return None
        return FFTReferenceSnapshot(
            signal_x=np.asarray(self.document.signal_x[start_idx:end_idx], dtype=float).copy(),
            signal_y=(
                np.asarray(self.document.signal_y[start_idx:end_idx], dtype=float).copy()
                if self.document.signal_y is not None
                else None
            ),
            signal_z=(
                np.asarray(self.document.signal_z[start_idx:end_idx], dtype=float).copy()
                if self.document.signal_z is not None
                else None
            ),
            fs=float(self.document.fs),
            rpm=float(self.document.rpm or 0.0),
            num_teeth=int(self.document.num_teeth),
            name=self.document.file_name,
            duration_s=(end_idx - start_idx) / float(self.document.fs) if self.document.fs > 0 else 0.0,
            bisection=self._extract_reference_bisection(start_idx, end_idx),
        )

    def _toggle_fft_reference(self, checked: bool) -> None:
        if self.document is None:
            return
        if checked:
            snapshot = self._build_fft_reference_snapshot()
            if snapshot is None:
                self.statusMessage.emit("No valid FFT selection for the reference.")
                if hasattr(self, "pin_reference_checkbox"):
                    blocker = QtCore.QSignalBlocker(self.pin_reference_checkbox)
                    self.pin_reference_checkbox.setChecked(False)
                    del blocker
                return
            DashboardPage._global_fft_reference = snapshot
            self.statusMessage.emit(f"FFT reference pinned: {snapshot.name}")
        else:
            DashboardPage._global_fft_reference = None
            self.statusMessage.emit("FFT reference removed.")
        self.sync_fft_reference_state(refresh_plots=True)
        self.fftReferenceChanged.emit()

    def sync_fft_reference_state(self, *, refresh_plots: bool = False) -> None:
        if not hasattr(self, "pin_reference_checkbox"):
            if refresh_plots and self.document is not None:
                self._refresh_detail_plots()
            return
        snapshot = self.get_fft_reference_snapshot()
        blocker = QtCore.QSignalBlocker(self.pin_reference_checkbox)
        self.pin_reference_checkbox.setChecked(snapshot is not None)
        is_order = getattr(self, "fft_plot_mode", "fft") == "order"
        if is_order:
            self.pin_reference_checkbox.setToolTip(
                "Reference overlay is available for normal FFT."
            )
        else:
            self.pin_reference_checkbox.setToolTip(self._format_fft_reference_tooltip(snapshot))
        self.pin_reference_checkbox.setEnabled(self.document is not None and not is_order)
        del blocker
        self._sync_fft_plot_mode_controls()
        if refresh_plots and self.document is not None:
            self._refresh_detail_plots()

    def _reset_overlay_legends(self) -> None:
        for plot in self.findChildren(TrackingPlotWidget):
            plot.reset_overlay_legend_state()
        for orbit in self.findChildren(OrbitWidget):
            orbit.reset_3d_legend_state()

    def _set_export_file_names(self, document) -> None:
        file_name = None if document is None else document.file_name
        for plot in self.findChildren(TrackingPlotWidget):
            plot.set_export_file_name(file_name)

    def _selection_cache_state(self) -> dict[str, tuple[int, int] | None]:
        if self.document is None:
            return {"batch": None, "free": None}
        cache = getattr(self.document, "_alternate_selection_cache", None)
        if not isinstance(cache, dict):
            cache = {"batch": None, "free": None}
            setattr(self.document, "_alternate_selection_cache", cache)
        cache.setdefault("batch", None)
        cache.setdefault("free", None)
        return cache

    def _current_selection_mode_key(self) -> str:
        return "batch" if self.batch_mode_checkbox.isChecked() else "free"

    def _selection_for_mode(self, mode_key: str) -> tuple[int, int]:
        if self.document is None:
            return (0, 1)
        if mode_key == "batch":
            ranges = self._selectable_batch_ranges()
            batch_idx = self._current_batch_index()
            if batch_idx is not None and 0 <= batch_idx < len(ranges):
                start_idx, end_idx = ranges[batch_idx]
                return self._clamp_selection(start_idx, end_idx)
        return self._clamp_selection(*self.current_selection)

    def _resolve_cached_selection(
        self,
        selection: tuple[int, int] | None,
        *,
        mode_key: str,
    ) -> tuple[int, int] | None:
        if self.document is None or selection is None:
            return None
        start_idx, end_idx = self._clamp_selection(*selection)
        if mode_key == "batch":
            ranges = self._selectable_batch_ranges()
            center_idx = (start_idx + end_idx) // 2
            batch_idx = self._batch_index_for_sample(center_idx)
            if batch_idx is None or not (0 <= batch_idx < len(ranges)):
                return None
            start_idx, end_idx = ranges[batch_idx]
            return self._clamp_selection(start_idx, end_idx)
        return start_idx, end_idx

    def _cached_alternate_batch_index(self) -> int | None:
        if self.document is None:
            return None
        cache = self._selection_cache_state()
        cached_selection = self._resolve_cached_selection(cache.get("batch"), mode_key="batch")
        if cached_selection is None:
            return None
        center_idx = (cached_selection[0] + cached_selection[1]) // 2
        return self._batch_index_for_sample(center_idx)

    def _sync_alternate_interval_controls(self, *, free_mode: bool) -> None:
        widget = getattr(self, "alternate_interval_widget", None)
        label = getattr(self, "alternate_interval_label", None)
        button = getattr(self, "alternate_interval_button", None)
        start_label = getattr(self, "alternate_interval_start_label", None)
        end_label = getattr(self, "alternate_interval_end_label", None)
        for control in (widget, label, button):
            if control is not None:
                control.setVisible(free_mode)
        if start_label is None or end_label is None:
            return
        start_text = "Start -"
        end_text = "End -"
        if self.document is not None and self.document.fs > 0:
            cache = self._selection_cache_state()
            cached_selection = self._resolve_cached_selection(cache.get("free"), mode_key="free")
            if cached_selection is not None:
                start_s = cached_selection[0] / self.document.fs
                end_s = cached_selection[1] / self.document.fs
                start_text = f"Start {start_s:.4f}s"
                end_text = f"End {end_s:.4f}s"
        start_label.setText(start_text)
        end_label.setText(end_text)

    def _update_alternate_batch_controls(self) -> None:
        spin = getattr(self, "alternate_batch_spin", None)
        button = getattr(self, "alternate_batch_button", None)
        label = getattr(self, "alternate_batch_label", None)
        free_mode = not bool(self.batch_mode_checkbox.isChecked())
        for control in self._batch_selection_controls():
            control.setVisible(not free_mode)
        if label is not None:
            label.setText("Alt Batch")
        self._sync_alternate_interval_controls(free_mode=free_mode)
        if spin is None:
            return
        old = spin.blockSignals(True)
        if self.document is None:
            spin.setMaximum(0)
            spin.setValue(0)
            enabled = False
        else:
            spin.setMaximum(max(0, len(self._selectable_batch_ranges())))
            batch_idx = self._cached_alternate_batch_index()
            spin.setValue(0 if batch_idx is None else int(batch_idx) + 1)
            enabled = not free_mode
        spin.blockSignals(old)
        spin.setVisible(not free_mode)
        spin.setEnabled(enabled)
        if button is not None:
            button.setEnabled(self.document is not None)
            button.setToolTip("Save or swap the alternate batch.")
        interval_button = getattr(self, "alternate_interval_button", None)
        if interval_button is not None:
            interval_button.setEnabled(self.document is not None)
            tooltip = "Save the current interval as alternate interval. Press again or use A to switch."
            if self.document is not None:
                cache = self._selection_cache_state()
                cached_selection = self._resolve_cached_selection(cache.get("free"), mode_key="free")
                if cached_selection is not None and self.document.fs > 0:
                    start_s = cached_selection[0] / self.document.fs
                    end_s = cached_selection[1] / self.document.fs
                    tooltip = (
                        f"Switch to alternate interval {start_s:.4f}s - {end_s:.4f}s. "
                        "The current interval will be stored as the new alternate."
                    )
            interval_button.setToolTip(tooltip)

    def _on_alternate_batch_spin_changed(self, value: int) -> None:
        if self.document is None:
            return
        cache = self._selection_cache_state()
        if int(value) <= 0:
            cache["batch"] = None
            self.statusMessage.emit("Alternate batch cleared.")
            return
        ranges = self._selectable_batch_ranges()
        idx = max(0, min(int(value) - 1, len(ranges) - 1))
        cache["batch"] = self._clamp_selection(*ranges[idx])
        self.statusMessage.emit(f"Alternate batch set to {idx + 1}.")

    def _swap_with_cached_selection(self) -> None:
        if self.document is None:
            return

        mode_key = self._current_selection_mode_key()
        cache = self._selection_cache_state()
        current_selection = self._selection_for_mode(mode_key)
        cached_selection = self._resolve_cached_selection(cache.get(mode_key), mode_key=mode_key)

        if cached_selection is None:
            cache[mode_key] = current_selection
            label = "Alternate batch" if mode_key == "batch" else "Alternate interval"
            self.statusMessage.emit(f"{label} saved.")
            self._update_alternate_batch_controls()
            return

        cache[mode_key] = current_selection
        if not self._apply_selection(*cached_selection):
            return
        label = "Alternate batch" if mode_key == "batch" else "Alternate interval"
        self.statusMessage.emit(f"{label} switched in.")
        self._update_alternate_batch_controls()

    def _update_selection_input_controls(self) -> None:
        free_mode = not self.batch_mode_checkbox.isChecked()
        for widget in (
            getattr(self, "start_spin", None),
            getattr(self, "end_spin", None),
        ):
            if widget is not None:
                widget.setEnabled(free_mode)
        for widget in (
            getattr(self, "alternate_batch_spin", None),
        ):
            if widget is not None:
                widget.setEnabled(not free_mode and self.document is not None)
        button = getattr(self, "alternate_batch_button", None)
        if button is not None:
            button.setEnabled(self.document is not None)
        self._update_alternate_batch_controls()

    def _set_active_label_track(
        self,
        track: str,
        *,
        emit_status: bool = True,
        refresh_views: bool = True,
    ) -> None:
        value = "engagement" if str(track or "").lower() == "engagement" else "stability"
        self.active_label_track = value

        combo = getattr(self, "active_track_combo", None)
        if combo is not None:
            target_index = combo.findData(value)
            if target_index >= 0 and combo.currentIndex() != target_index:
                blocker = QtCore.QSignalBlocker(combo)
                combo.setCurrentIndex(target_index)
                del blocker

        if not refresh_views:
            return

        self.overview_view.set_label_track(self.active_label_track)
        self._sync_label_tracks_to_overview()
        self._update_status_text()
        if emit_status:
            self.statusMessage.emit(
                "Active track: Stability"
                if self.active_label_track == "stability"
                else "Active track: Process"
            )
        self._refresh_segment_statistics_if_visible()

    def _apply_file_open_defaults(self) -> None:
        selection_mode = get_selection_mode_on_file_open()
        if selection_mode != "keep":
            batch_blocker = QtCore.QSignalBlocker(self.batch_mode_checkbox)
            self.batch_mode_checkbox.setChecked(selection_mode == "batch")
            del batch_blocker
        self._update_mode_button()

        active_track = get_active_label_track_on_file_open()
        if active_track != "keep":
            self._set_active_label_track(active_track, emit_status=False, refresh_views=False)

    def set_document(self, document, *, refresh_view: bool = True) -> None:
        self._cancel_detail_prep_worker()
        self._invalidate_batch_range_cache()
        self._detail_refresh_options = None
        if document is None:
            self._next_detail_refresh_request_id()
            self._next_orbit_request_id()
            self._orbit_rendering = False
            self._orbit_loaded = False
            self._orbit_manual_selection = None
            self._orbit_rendered_selection = None
            self.document = None
            self.file_label.setText("No file loaded")
            self._detach_document_edit_history()
            self.current_selection = (0, 1)
            self.selection_active = False
            self._clear_batch_selection_ranges()
            self.free_selection_anchor_idx = None
            self.start_spin.setRange(0.0, 0.0)
            self.end_spin.setRange(0.0, 0.0)
            self.batch_spin.setMaximum(1)
            self._sync_boundary_mode_to_views()
            self.overview_view.set_document(None)
            label_tracks = self._label_tracks_widget()
            if label_tracks is not None:
                label_tracks.set_document(None)
            self.spectrogram_view.set_document(None, refresh=False)
            self._set_detail_plot_deferred_state(False)
            self._sync_orbit_lazy_controls(status="", load_visible=False, cancel_visible=False)
            self._clear_synced_time_cursors()
            self._reset_overlay_legends()
            self._set_export_file_names(None)
            self.status_label.clear()
            self._update_selection_input_controls()
            refresh_segment_statistics_dialog(self, None, (0, 0), label_track=self.active_label_track)
            return

        self.document = document
        # A page can receive a new document without being refreshed immediately
        # (for example, while its tab is hidden). Do not keep showing the save
        # state of the previously loaded document in that interval.
        self.status_label.clear()
        self._bind_document_edit_history(document)
        self._next_detail_refresh_request_id()
        self._next_orbit_request_id()
        self._orbit_rendering = False
        self._orbit_loaded = False
        self._orbit_manual_selection = None
        self._orbit_rendered_selection = None
        self._sync_orbit_lazy_controls(status="", load_visible=False, cancel_visible=False)
        self._ensure_annotation_metadata_arrays()
        self._selection_cache_state()
        selectable_batches = self._selectable_batch_ranges()
        self._clear_batch_selection_ranges()
        self.free_selection_anchor_idx = None
        self.selection_active = True
        self.file_label.setText(
            f"{document.file_name} | {document.metadata.get('machine')} | "
            f"{document.total_duration_s:.2f}s | {len(selectable_batches)} Batches"
        )
        self.start_spin.setRange(0.0, document.total_duration_s)
        self.end_spin.setRange(0.0, document.total_duration_s)
        self.batch_spin.setMaximum(max(1, len(selectable_batches)))
        self._spectrogram_full_reset_pending = True
        self._apply_file_open_defaults()

        if self.batch_mode_checkbox.isChecked() and selectable_batches:
            self.current_selection = selectable_batches[0]
        else:
            self.current_selection = self._get_initial_free_selection()

        self._sync_selection_inputs()
        self._sync_axis_availability()
        self._update_selection_input_controls()
        self.overview_view.set_label_track(self.active_label_track)
        self._sync_boundary_mode_to_views()
        self.overview_view.set_document(document)
        label_tracks = self._label_tracks_widget()
        if label_tracks is not None:
            label_tracks.set_document(document)
        self._sync_label_tracks_to_overview()
        self.spectrogram_view.set_document(document, refresh=False)
        self._set_detail_plot_deferred_state(False)
        self._clear_synced_time_cursors()
        self._reset_overlay_legends()
        self._set_export_file_names(document)
        self.sync_fft_reference_state(refresh_plots=False)
        if refresh_view:
            self.refresh(force_detail_refresh=True)
        refresh_segment_statistics_dialog(
            self,
            self.document,
            self.current_selection,
            label_track=self.active_label_track,
        )

    def get_selection(self) -> tuple[int, int]:
        return self.current_selection

    def get_active_label_track(self) -> str:
        return str(self.active_label_track or "stability")

    def set_selection_state(self, selection: tuple[int, int]) -> bool:
        if self.document is None:
            return False
        self.current_selection = self._clamp_selection(*selection)
        self.selection_active = True
        self._sync_selection_inputs()
        self._update_status_text()
        should_defer, estimate = self._should_defer_detail_plots()
        self._set_detail_plot_deferred_state(should_defer, estimate=estimate)
        return True

    def set_selection(
        self,
        selection: tuple[int, int],
        *,
        emit_signal: bool = False,
        guard_large_selection: bool = True,
    ) -> bool:
        start_idx, end_idx = selection
        return self._apply_selection(
            start_idx,
            end_idx,
            emit_signal=emit_signal,
            guard_large_selection=guard_large_selection,
            report_timing_status=False,
        )

    def refresh(self, *, force_detail_refresh: bool = False) -> None:
        if self.document is None:
            return
        with self._timed_ui_operation("Refresh view"):
            self._sync_selection_inputs()
            self._refresh_overview()
            self._refresh_detail_plots(force=force_detail_refresh)
            self._update_status_text()

    def _refresh_overview(self) -> None:
        with self._timed_ui_operation("Refresh overview"):
            self.overview_view.set_visible_axes(self.visible_axes)
            self.overview_view.refresh_label_overlays()
            self._sync_selection_visuals()

    def _refresh_detail_plots(self, *, force: bool = False, reset_views: bool = False) -> None:
        if self._should_prepare_detail_plots_in_background(force=force):
            self._schedule_detail_plot_preparation(force=force, reset_views=reset_views)
            return
        self._refresh_detail_plots_now(force=force, reset_views=reset_views)

    def _refresh_detail_plots_now(self, *, force: bool = False, reset_views: bool = False) -> None:
        if self.free_selection_anchor_idx is not None:
            self._set_detail_plot_deferred_state(False)
            self._show_interval_required_detail_plots()
            return
        should_defer, estimate = self._should_defer_detail_plots()
        if should_defer and not force:
            self._set_detail_plot_deferred_state(True, estimate=estimate)
            self._show_deferred_detail_plots()
            return
        self._set_detail_plot_deferred_state(False)
        visible_plots = set(self._dashboard_visible_plot_keys())
        if not visible_plots:
            self._mark_orbit_unloaded()
            return
        with self._timed_ui_operation("Refresh detail plots"):
            if "spectrogram" in visible_plots:
                align_with_overview = self._align_spectrogram_with_overview()
                preserve_spectrogram_x = (
                    self.spectrogram_zoom_persist_mode == "full"
                    and not self._spectrogram_full_reset_pending
                )
                preserve_spectrogram_y = (
                    self.spectrogram_zoom_persist_mode in {"y_only", "full"}
                    and not self._spectrogram_full_reset_pending
                    and (
                        not reset_views
                        or self.spectrogram_zoom_persist_mode == "full"
                    )
                )
                with self._timed_ui_operation("Refresh spectrogram"):
                    self.spectrogram_view.set_axis(
                        self.dashboard_axis,
                        preserve_x_range=preserve_spectrogram_x,
                        preserve_y_range=preserve_spectrogram_y,
                    )
                    self.spectrogram_view.set_selection(
                        self.current_selection,
                        focus_selection=(
                            self.spectrogram_zoom_persist_mode != "full"
                            and not align_with_overview
                            and (reset_views or not self._spectrogram_full_reset_pending)
                        ),
                        preserve_x_range=preserve_spectrogram_x,
                        preserve_y_range=preserve_spectrogram_y,
                    )
                    self._sync_spectrogram_view_to_overview()
                self._spectrogram_full_reset_pending = False
            if "fft" in visible_plots:
                refresh_label = "Refresh Order FFT" if self.fft_plot_mode == "order" else "Refresh FFT"
                with self._timed_ui_operation(refresh_label):
                    preserve_fft_x = self.fft_zoom_persist_mode in {"x_only", "full"} and not reset_views
                    preserve_fft_y = self.fft_zoom_persist_mode == "full" and not reset_views
                    self.fft_view.update_plot(
                        self.document,
                        self.dashboard_axis,
                        self.current_selection,
                        fft_domain=self.fft_domain,
                        fft_scale=self.fft_scale,
                        reference_snapshot=self.get_fft_reference_snapshot(),
                        plot_mode=self.fft_plot_mode,
                        preserve_x_range=preserve_fft_x,
                        preserve_y_range=preserve_fft_y,
                    )
            if "orbit" in visible_plots:
                with self._timed_ui_operation("Refresh orbit"):
                    self._refresh_orbit_lazy(force=False)
            else:
                self._mark_orbit_unloaded()

    def _refresh_orbit_lazy(self, *, force: bool = False) -> None:
        if self.document is None:
            return
        if not self._dashboard_plot_visible("orbit"):
            self._mark_orbit_unloaded()
            return
        selection = self._selection_key()
        sample_count = self._selection_sample_count(selection)
        auto_allowed = sample_count < ORBIT_AUTO_RENDER_MAX_SAMPLES
        manual_allowed = force or self._orbit_manual_selection == selection
        request_id = self._next_orbit_request_id()
        self._orbit_rendering = False

        self.orbit_view.set_dimension_mode(self.orbit_dimension_mode)
        self.orbit_view.set_correction_mode(self.orbit_correction_mode)
        quality_mode = self._orbit_manual_quality if manual_allowed else self.orbit_quality_mode
        self.orbit_view.set_quality_mode(quality_mode)

        if not auto_allowed and not manual_allowed:
            self._orbit_manual_selection = None
            self._show_orbit_lazy_placeholder()
            return

        self._orbit_rendering = True
        self._orbit_loaded = False
        self._orbit_rendered_selection = None
        self.orbit_view.show_deferred_state(
            "Orbit loading",
            action_text="Cancel",
            action_callback=self._cancel_orbit_render,
        )
        self._sync_orbit_lazy_controls(
            status=f"Preparing orbit for {format_count(sample_count)} samples ...",
            load_visible=False,
            cancel_visible=False,
        )
        QtCore.QTimer.singleShot(
            50,
            lambda rid=request_id, sel=selection: self._run_orbit_render(rid, sel),
        )

    def _run_orbit_render(self, request_id: int, selection: tuple[int, int]) -> None:
        if self.document is None or request_id != self._orbit_request_id:
            return
        failed_message = ""
        try:
            self.orbit_view.update_plot(
                self.document,
                selection,
                preserve_view=self.orbit_zoom_persist_enabled,
            )
        except Exception as exc:  # noqa: BLE001
            failed_message = f"Orbit failed: {exc}"
            self.orbit_view.show_deferred_state(
                "Orbit failed",
                action_text="Load reduced Orbit",
                action_callback=self._load_reduced_orbit_for_current_selection,
                secondary_action_text="Load full Orbit",
                secondary_action_callback=self._load_full_orbit_for_current_selection,
            )
        finally:
            if request_id != self._orbit_request_id:
                return
            self._orbit_rendering = False

        if request_id != self._orbit_request_id:
            return
        if failed_message:
            self._orbit_loaded = False
            self._orbit_rendered_selection = None
            self._sync_orbit_lazy_controls(
                status=failed_message,
                load_visible=True,
                full_load_visible=True,
                cancel_visible=False,
            )
            self.statusMessage.emit(failed_message)
            return
        self._orbit_loaded = bool(self.orbit_view.has_sync_marker_data())
        self._orbit_rendered_selection = selection if self._orbit_loaded else None
        self._sync_orbit_lazy_controls(status="", load_visible=False, cancel_visible=False)
        if self.orbit_time_sync_enabled and self._last_crosshair_time_s is not None:
            self._sync_orbit_marker_from_time(float(self._last_crosshair_time_s))

    def _dashboard_plot_visible(self, plot_key: str) -> bool:
        return bool(self.dashboard_plot_visibility.get(str(plot_key or "").lower(), False))

    def _dashboard_visible_plot_keys(self) -> list[str]:
        return [
            key
            for key in DASHBOARD_PLOT_KEYS
            if self._dashboard_plot_visible(key)
        ]

    def _dashboard_plot_panels(self) -> tuple[tuple[str, MaximizablePanel, int], ...]:
        panel_specs = (
            ("spectrogram", "spectrogram_plot_panel", 5),
            ("fft", "fft_plot_panel", 3),
            ("orbit", "orbit_plot_panel", 3),
        )
        return tuple(
            (key, panel, weight)
            for key, attribute_name, weight in panel_specs
            if (panel := getattr(self, attribute_name, None)) is not None
        )

    def _dashboard_embedded_plot_keys(self) -> list[str]:
        return [
            key
            for key, panel, _weight in self._dashboard_plot_panels()
            if self._dashboard_plot_visible(key) and not panel.is_detached()
        ]

    def _align_spectrogram_with_overview(self) -> bool:
        if not getattr(self, "spectrogram_overview_sync_enabled", True):
            return False
        if getattr(self, "spectrogram_zoom_persist_mode", "full") == "full":
            return False
        return self._dashboard_embedded_plot_keys() == ["spectrogram"]

    def _sync_spectrogram_view_to_overview(
        self,
        overview_range: tuple[float, float] | None = None,
    ) -> None:
        if not self._align_spectrogram_with_overview():
            return
        if self.document is None:
            return
        spectrogram_view = getattr(self, "spectrogram_view", None)
        if spectrogram_view is None:
            return
        if overview_range is None:
            try:
                x_min, x_max = self.overview_view.viewRange()[0]
            except Exception:
                return
        else:
            x_min, x_max = overview_range
        if float(x_max) <= float(x_min):
            return
        if hasattr(spectrogram_view, "set_time_view_range"):
            spectrogram_view.set_time_view_range(float(x_min), float(x_max))
        spectrogram_bounds = spectrogram_view.data_viewport_x_bounds()
        if spectrogram_bounds is not None:
            right_gap = max(0, int(spectrogram_view.plot.width()) - int(spectrogram_bounds[1]))
            max_reasonable_gap = max(160, int(spectrogram_view.plot.width()) // 4)
            if right_gap > max_reasonable_gap:
                # The splitter may have resized while the GraphicsScene still
                # reports its previous geometry.  Do not feed that stale bound
                # back into either plot; retry after the layout event settles.
                spectrogram_view.reset_plot_viewport_alignment()
                if (
                    not self._spectrogram_alignment_retry_pending
                    and self._spectrogram_alignment_retry_count < 3
                ):
                    self._spectrogram_alignment_retry_pending = True
                    self._spectrogram_alignment_retry_count += 1
                    QtCore.QTimer.singleShot(0, self._retry_spectrogram_view_alignment)
                return
            self._spectrogram_alignment_retry_count = 0
            self.overview_view.set_data_viewport_right_spacer(right_gap)
        bounds = self.overview_view.data_viewport_x_bounds()
        if bounds is not None and hasattr(spectrogram_view, "set_plot_viewport_x_bounds"):
            spectrogram_view.set_plot_viewport_x_bounds(*bounds)

    def _retry_spectrogram_view_alignment(self) -> None:
        self._spectrogram_alignment_retry_pending = False
        self._sync_spectrogram_view_to_overview()

    def _queue_spectrogram_view_sync_to_overview(self, start_s: float, end_s: float) -> None:
        if not self._align_spectrogram_with_overview() or self.document is None:
            self._queued_spectrogram_overview_range = None
            return
        self._queued_spectrogram_overview_range = (float(start_s), float(end_s))
        if self._spectrogram_overview_sync_pending:
            return
        self._spectrogram_overview_sync_pending = True
        QtCore.QTimer.singleShot(0, self._run_queued_spectrogram_view_sync)

    def _run_queued_spectrogram_view_sync(self) -> None:
        self._spectrogram_overview_sync_pending = False
        overview_range = self._queued_spectrogram_overview_range
        self._queued_spectrogram_overview_range = None
        self._sync_spectrogram_view_to_overview(overview_range=overview_range)

    def _mark_orbit_unloaded(self) -> None:
        self._next_orbit_request_id()
        self._orbit_rendering = False
        self._orbit_loaded = False
        self._orbit_manual_selection = None
        self._orbit_rendered_selection = None
        if hasattr(self, "orbit_controls_widget"):
            self._sync_orbit_lazy_controls(status="", load_visible=False, cancel_visible=False)

    def _apply_dashboard_panel_layout(self) -> None:
        sizes: list[int] = []
        any_visible = False
        for plot_key, panel, weight in self._dashboard_plot_panels():
            embedded = self._dashboard_plot_visible(plot_key) and not panel.is_detached()
            panel.setVisible(embedded)
            sizes.append(int(weight * 120) if embedded else 0)
            any_visible = any_visible or embedded
        self.bottom_splitter.setVisible(any_visible)
        if any_visible:
            self.bottom_splitter.setSizes(sizes)

    def _update_spectrogram_overview_alignment(self) -> None:
        if hasattr(self, "overview_view"):
            self.overview_view.set_data_viewport_right_spacer(0)
        if not self._align_spectrogram_with_overview():
            self._queued_spectrogram_overview_range = None
            return
        self._spectrogram_alignment_retry_count = 0
        self.spectrogram_view.reset_plot_viewport_alignment()
        self._sync_spectrogram_view_to_overview()
        QtCore.QTimer.singleShot(0, self._sync_spectrogram_view_to_overview)

    def _on_detail_plot_detached_changed(self, _detached: bool) -> None:
        self._apply_dashboard_panel_layout()
        self._update_spectrogram_overview_alignment()

    def _on_overview_panel_detached_changed(self, _detached: bool) -> None:
        self.overview_view.refresh_annotation_layout()
        QtCore.QTimer.singleShot(0, self.overview_view.refresh_annotation_layout)

    def _apply_dashboard_plot_visibility(self, *, refresh: bool = True) -> None:
        if not hasattr(self, "bottom_splitter"):
            return
        self._apply_dashboard_panel_layout()
        if not self._dashboard_plot_visible("orbit"):
            self._mark_orbit_unloaded()
        self._update_spectrogram_overview_alignment()
        if refresh and self.document is not None:
            self._refresh_detail_plots()

    def set_dashboard_plot_visibility(self, visibility: dict | None) -> None:
        current = dict(self.dashboard_plot_visibility)
        for key in DASHBOARD_PLOT_KEYS:
            if isinstance(visibility, dict) and key in visibility:
                current[key] = bool(visibility[key])
        normalized = set_dashboard_plot_visibility(current)
        if normalized == self.dashboard_plot_visibility:
            return
        self.dashboard_plot_visibility = normalized
        self.dashboardPlotVisibilityChanged.emit(dict(normalized))
        self._apply_dashboard_plot_visibility(refresh=True)
        visible_labels = [
            label
            for key, label in (
                ("spectrogram", "Spectrogram"),
                ("fft", "FFT"),
                ("orbit", "Orbit"),
            )
            if normalized.get(key, False)
        ]
        self.statusMessage.emit(
            "Dashboard detail plots: " + (", ".join(visible_labels) if visible_labels else "hidden")
        )

    def _show_dashboard_plot_visibility_menu(self, widget: QtWidgets.QWidget, pos: QtCore.QPoint) -> None:
        menu = QtWidgets.QMenu(self)
        self._add_dashboard_plot_visibility_menu(menu, nested=False)
        menu.exec(widget.mapToGlobal(pos))

    def _add_dashboard_plot_visibility_menu(self, menu: QtWidgets.QMenu, *, nested: bool = True) -> None:
        visibility_menu = menu.addMenu("Dashboard Detail Plots") if nested else menu
        for plot_key, label in (
            ("spectrogram", "Show Spectrogram"),
            ("fft", "Show FFT"),
            ("orbit", "Show Orbit"),
        ):
            action = visibility_menu.addAction(label)
            action.setCheckable(True)
            action.setChecked(self._dashboard_plot_visible(plot_key))
            action.toggled.connect(
                lambda checked, key=plot_key: self.set_dashboard_plot_visibility({key: bool(checked)})
            )

    def _update_mode_button(self) -> None:
        button = getattr(self, "mode_button", None)
        if button is None:
            return
        is_batch = bool(self.batch_mode_checkbox.isChecked())
        button.setText("Mode: Batch" if is_batch else "Mode: Free")
        overview_panel = getattr(self, "overview_panel", None)
        if (
            overview_panel is not None
            and overview_panel.detached_header_widget() is not None
        ):
            mode_name = "Batch Mode" if is_batch else "Free Mode"
            overview_panel.set_panel_title(f"Acceleration Labeling — {mode_name}")

    def _toggle_orbit_dimension_mode(self) -> None:
        requested_mode = "3d" if self.orbit_dimension_mode == "2d" else "2d"
        self._set_orbit_dimension_mode(requested_mode)

    def _set_orbit_dimension_mode(self, requested_mode: str) -> None:
        requested_mode = "3d" if str(requested_mode or "").lower() == "3d" else "2d"
        qt_debug(
            "orbit-ui",
            (
                f"dashboard toggle clicked(requested={requested_mode}, "
                f"current_before={self.orbit_dimension_mode}, "
                f"widget_gl_available={self.orbit_view.is_3d_available()})"
            ),
            throttle_key="dashboard-toggle",
            min_interval_s=0.0,
        )
        self.orbit_view.set_dimension_mode(requested_mode)
        self.orbit_dimension_mode = self.orbit_view.dimension_mode
        self.orbit_dimension_button.setText(
            "View: 3D" if self.orbit_dimension_mode == "3d" else "View: 2D"
        )
        qt_debug(
            "orbit-ui",
            (
                f"dashboard toggle applied(requested={requested_mode}, "
                f"effective={self.orbit_dimension_mode}, "
                f"button_text={self.orbit_dimension_button.text()})"
            ),
            throttle_key="dashboard-toggle-applied",
            min_interval_s=0.0,
        )
        if requested_mode == "3d" and self.orbit_dimension_mode != "3d":
            self.statusMessage.emit("3D orbit not available: OpenGL/PyOpenGL missing.")
        else:
            self.statusMessage.emit(f"Orbit view: {self.orbit_dimension_mode.upper()}")
        if self.document is not None:
            self._refresh_detail_plots()

    def _toggle_orbit_correction_mode(self) -> None:
        next_mode = "standard" if self.orbit_correction_mode == "centerofmass" else "centerofmass"
        self._set_orbit_correction_mode(next_mode)

    def _set_orbit_correction_mode(self, mode: str) -> None:
        self.orbit_correction_mode = "standard" if str(mode or "").lower() == "standard" else "centerofmass"
        self.orbit_correction_button.setText(
            "Orbit Correction: COM"
            if self.orbit_correction_mode == "centerofmass"
            else "Orbit Correction: Standard"
        )
        if self.document is not None:
            self._refresh_detail_plots()
            self._refresh_segment_statistics_if_visible()

    def _sync_axis_availability(self) -> None:
        available = {
            "x": self.document.signal_x is not None,
            "y": self.document.signal_y is not None,
            "z": self.document.signal_z is not None,
        }
        for axis, checkbox in (
            ("x", self.show_x_checkbox),
            ("y", self.show_y_checkbox),
            ("z", self.show_z_checkbox),
        ):
            checkbox.setEnabled(available[axis])
            if not available[axis]:
                checkbox.setChecked(False)
                self.visible_axes[axis] = False
        if not available.get(self.dashboard_axis, False):
            self.dashboard_axis = "x"
            self.axis_combo.setCurrentText("x")

    def _save_state_html(self) -> str:
        """Return the rich-text fragment for the document's current save state."""

        if self.document is not None and self.document.dirty:
            return (
                "<span style='color: #b00020; font-weight: 700;'>"
                "Existing unsaved changes</span>"
            )
        return "<span style='font-weight: 400;'>All changes saved</span>"

    def refresh_save_state_indicator(self) -> None:
        """Refresh only the save-state fragment of an initialized status label.

        Dirty-state notifications can originate from another synchronized edit
        page or from metadata editing on the Info page. Updating only this
        fragment keeps every visible status label correct without rebuilding
        plots or rescanning the complete label arrays.
        """

        if self.document is None:
            self.status_label.clear()
            return

        status_text = self.status_label.text()
        prefix, separator, _previous_save_state = status_text.rpartition(" | ")
        if not separator:
            # Hidden pages may be assigned a document lazily, before their first
            # complete refresh has initialized the other status components.
            return

        self.status_label.setTextFormat(QtCore.Qt.RichText)
        self.status_label.setText(f"{prefix} | {self._save_state_html()}")

    def _update_status_text(self) -> None:
        if self.document is None:
            self.status_label.clear()
            return
        start_s = self.current_selection[0] / self.document.fs
        end_s = self.current_selection[1] / self.document.fs
        mode_text = "Batch" if self.batch_mode_checkbox.isChecked() else "Free"
        track_text = "Stability" if self.active_label_track == "stability" else "Process"
        if self.free_selection_anchor_idx is not None:
            selection_text = f"Boundary {self.free_selection_anchor_idx / self.document.fs:.4f}s"
        elif not self.selection_active:
            selection_text = "No interval selected"
        elif self.batch_selection_ranges:
            selection_text = f"{len(self.batch_selection_ranges)} selected area(s)"
        else:
            selection_text = f"Selection {start_s:.4f}s - {end_s:.4f}s"
        open_review_samples = self._unreviewed_auto_count_for_range(
            self.active_label_track,
            0,
            len(self.document.signal_x),
        )
        review_state = (
            "<span style='color: #c45a00; font-weight: 700;'>"
            f"Review: {open_review_samples} auto samples open</span>"
            if open_review_samples > 0
            else "<span style='font-weight: 400;'>Review complete</span>"
        )
        self.status_label.setTextFormat(QtCore.Qt.RichText)
        self.status_label.setText(
            f"{mode_text} | {track_text} | {selection_text} | {review_state} | "
            f"{self._save_state_html()}"
        )
        self._update_batch_controls()

    def _on_active_track_changed(self, _index: int) -> None:
        combo = getattr(self, "active_track_combo", None)
        value = combo.currentData() if combo is not None else "stability"
        self._set_active_label_track(str(value or "stability"))

    def _cycle_active_label_track(self) -> None:
        combo = getattr(self, "active_track_combo", None)
        if combo is None or combo.count() <= 0:
            return
        combo.setCurrentIndex((combo.currentIndex() + 1) % combo.count())

    def _jump_to_next_review_item(self) -> None:
        segment = self._most_uncertain_unreviewed_auto_segment(self.active_label_track)
        if segment is None:
            self.statusMessage.emit("No unreviewed auto-labeled segment found for the active track.")
            return
        start, end, uncertainty = segment
        if self.batch_mode_checkbox.isChecked():
            old = self.batch_mode_checkbox.blockSignals(True)
            self.batch_mode_checkbox.setChecked(False)
            self.batch_mode_checkbox.blockSignals(old)
            self._update_selection_input_controls()
        self._apply_selection(
            start,
            end,
            guard_large_selection=False,
            selection_context="Review queue",
            force_detail_refresh=True,
        )
        self.statusMessage.emit(
            f"Review item selected: {start / self.document.fs:.4f}s - {end / self.document.fs:.4f}s "
            f"| uncertainty {uncertainty:.3f}"
        )

    def _most_uncertain_unreviewed_auto_segment(self, track: str) -> tuple[int, int, float] | None:
        if self.document is None:
            return None
        self._ensure_annotation_metadata_arrays()
        if track == "engagement":
            labels = np.asarray(self.document.engagement_labels, dtype=int)
            source = np.asarray(self.document.engagement_source, dtype=int)
            review = np.asarray(self.document.engagement_review_status, dtype=int)
            valid_label_mask = labels != ENGAGEMENT_UNKNOWN
        else:
            labels = np.asarray(self.document.stability_labels, dtype=int)
            source = np.asarray(self.document.stability_source, dtype=int)
            review = np.asarray(self.document.stability_review_status, dtype=int)
            valid_label_mask = labels != STABILITY_NA
        n = min(labels.size, source.size, review.size)
        if n <= 0:
            return None
        auto_mask = (
            (source[:n] == LABEL_SOURCE_HEURISTIC_AUTO)
            & (review[:n] == LABEL_REVIEW_UNREVIEWED)
            & valid_label_mask[:n]
        )
        if not np.any(auto_mask):
            return None

        proba = getattr(self.document, "auto_label_proba", None)
        if proba is not None and len(proba) >= n:
            confidence = np.max(np.asarray(proba[:n], dtype=float), axis=1)
        else:
            confidence = (
                np.asarray(self.document.engagement_confidence if track == "engagement" else self.document.stability_confidence, dtype=float)[:n]
            )
        uncertainty = 1.0 - np.clip(confidence, 0.0, 1.0)

        best_segment = None
        best_score = -1.0
        start = None
        for idx in range(n + 1):
            flag = bool(auto_mask[idx]) if idx < n else False
            label_changed = (
                start is not None
                and idx < n
                and int(labels[idx]) != int(labels[start])
            )
            if flag and start is None:
                start = idx
            elif (not flag or label_changed) and start is not None:
                end = idx
                score = float(np.mean(uncertainty[start:end])) if end > start else 0.0
                if score > best_score:
                    best_score = score
                    best_segment = (int(start), int(end), score)
                start = idx if flag and label_changed else None
        return best_segment

    def _sync_selection_inputs(self) -> None:
        if self.document is None:
            return
        start_s = self.current_selection[0] / self.document.fs
        end_s = self.current_selection[1] / self.document.fs
        for widget, value in ((self.start_spin, start_s), (self.end_spin, end_s)):
            old = widget.blockSignals(True)
            widget.setValue(value)
            widget.blockSignals(old)

    def _clamp_selection(self, start_idx: int, end_idx: int) -> tuple[int, int]:
        if self.document is None:
            return (0, 1)
        n = len(self.document.signal_x)
        start_idx = max(0, min(int(start_idx), n - 1))
        end_idx = max(start_idx + 1, min(int(end_idx), n))
        return start_idx, end_idx

    def _apply_selection(
        self,
        start_idx: int,
        end_idx: int,
        *,
        emit_signal: bool = True,
        guard_large_selection: bool = True,
        selection_context: str | None = None,
        report_timing_status: bool = True,
        force_detail_refresh: bool = False,
        preserve_batch_ranges: bool = False,
    ) -> bool:
        if self.document is None:
            return False
        next_selection = self._clamp_selection(start_idx, end_idx)
        if guard_large_selection and not self._confirm_large_selection(
            *next_selection,
            context_label=selection_context,
        ):
            self._restore_current_selection_after_guard_cancel()
            self.statusMessage.emit("Large selection discarded.")
            return False

        detail_text = f"{self.document.file_name} | {next_selection[1] - next_selection[0]} Samples"
        with self._timed_ui_operation(
            "Apply selection",
            detail=detail_text,
            report_to_status=report_timing_status,
        ):
            self.current_selection = next_selection
            self.selection_active = True
            if not preserve_batch_ranges:
                self._clear_batch_selection_ranges()
            self._clear_free_selection_anchor()
            self._sync_selection_inputs()
            self._sync_selection_visuals()
            self._refresh_detail_plots(force=force_detail_refresh)
            self._update_status_text()
            refresh_segment_statistics_dialog(
                self,
                self.document,
                self.current_selection,
                label_track=self.active_label_track,
            )
            if emit_signal:
                self.selectionChanged.emit(*self.current_selection)
        return True

    def _commit_interval_input(self, *, source_spin: QtWidgets.QDoubleSpinBox | None = None) -> None:
        if self._interval_input_commit_in_progress:
            return
        self._interval_input_commit_in_progress = True
        try:
            self._apply_selection_from_inputs(source_spin=source_spin)
        finally:
            self._interval_input_commit_in_progress = False

    def _apply_selection_from_inputs(self, *, source_spin: QtWidgets.QDoubleSpinBox | None = None) -> None:
        if self.document is None:
            return
        for spin in (self.start_spin, self.end_spin):
            spin.interpretText()
        focused = QtWidgets.QApplication.focusWidget()
        start_edit = self.start_spin.lineEdit()
        end_edit = self.end_spin.lineEdit()
        editing_start = source_spin is self.start_spin or focused in (self.start_spin, start_edit)
        editing_end = source_spin is self.end_spin or focused in (self.end_spin, end_edit)
        start_idx = int(round(self.start_spin.value() * self.document.fs))
        end_idx = int(round(self.end_spin.value() * self.document.fs))
        if self.batch_mode_checkbox.isChecked():
            if start_idx > end_idx:
                start_idx, end_idx = end_idx, start_idx
            center_idx = (start_idx + end_idx) // 2
            batch_idx = self._batch_index_for_sample(center_idx)
            if batch_idx is None:
                self.statusMessage.emit("No matching batch found for the selection.")
                return
            self._select_single_batch(batch_idx, selection_context="Batch selection")
            return
        n_samples = len(self.document.signal_x)
        if editing_start and start_idx >= end_idx:
            end_idx = self._get_one_revolution_end_from_start(start_idx)
        elif editing_end and end_idx <= start_idx:
            start_idx = self._get_one_revolution_start_from_end(end_idx)
        elif start_idx > end_idx:
            start_idx, end_idx = end_idx, start_idx
        if start_idx == end_idx:
            end_idx = min(n_samples, start_idx + 1)
            if start_idx == end_idx:
                start_idx = max(0, end_idx - 1)
        self._apply_selection(
            start_idx,
            end_idx,
            selection_context="Manual selection",
        )

    def _merge_selection_ranges(self, ranges) -> list[tuple[int, int]]:
        if self.document is None:
            return []
        normalized = []
        for start_idx, end_idx in ranges or []:
            start_idx, end_idx = self._clamp_selection(int(start_idx), int(end_idx))
            normalized.append((start_idx, end_idx))
        if not normalized:
            return []
        normalized.sort(key=lambda item: (item[0], item[1]))
        merged: list[tuple[int, int]] = []
        for start_idx, end_idx in normalized:
            if not merged or start_idx > merged[-1][1]:
                merged.append((start_idx, end_idx))
                continue
            merged[-1] = (merged[-1][0], max(merged[-1][1], end_idx))
        return merged

    def _batch_indices_for_ranges(self, ranges) -> set[int]:
        if self.document is None:
            return set()
        self._selectable_batch_ranges()
        selected: set[int] = set()
        for range_start, range_end in ranges or []:
            first = int(np.searchsorted(self._selectable_batch_ends, int(range_start), side="right"))
            stop = int(np.searchsorted(self._selectable_batch_starts, int(range_end), side="left"))
            selected.update(range(first, stop))
        return selected

    def _ranges_from_batch_indices(self, indices: set[int]) -> list[tuple[int, int]]:
        if self.document is None or not indices:
            return []
        ranges = []
        batch_ranges = self._selectable_batch_ranges()
        sorted_indices = sorted(idx for idx in indices if 0 <= idx < len(batch_ranges))
        if not sorted_indices:
            return []
        group_start = sorted_indices[0]
        group_end = sorted_indices[0]
        for idx in sorted_indices[1:]:
            if idx == group_end + 1:
                group_end = idx
                continue
            ranges.append((batch_ranges[group_start][0], batch_ranges[group_end][1]))
            group_start = idx
            group_end = idx
        ranges.append((batch_ranges[group_start][0], batch_ranges[group_end][1]))
        return ranges

    def _select_batch_ranges(
        self,
        ranges,
        *,
        primary_range: tuple[int, int] | None = None,
        selection_context: str = "Batch selection",
        status_text: str | None = None,
        preserve_batch_shift_anchor: bool = False,
    ) -> bool:
        merged = self._merge_selection_ranges(ranges)
        if not merged:
            return False
        if not preserve_batch_shift_anchor:
            self._clear_batch_shift_anchor()
        self.batch_selection_ranges = merged
        primary = primary_range if primary_range is not None else merged[0]
        primary = self._clamp_selection(*primary)
        if not self._apply_selection(
            *primary,
            selection_context=selection_context,
            preserve_batch_ranges=True,
        ):
            return False
        if status_text:
            self.statusMessage.emit(status_text)
        return True

    def set_selection_ranges(
        self,
        ranges,
        *,
        emit_signal: bool = True,
        guard_large_selection: bool = False,
    ) -> bool:
        merged = self._merge_selection_ranges(ranges)
        if not merged:
            return False
        self._clear_batch_shift_anchor()
        self.batch_selection_ranges = merged
        primary = merged[0]
        return self._apply_selection(
            *primary,
            emit_signal=emit_signal,
            guard_large_selection=guard_large_selection,
            selection_context="Segment selection",
            preserve_batch_ranges=True,
        )

    def _select_single_batch(self, batch_idx: int, *, selection_context: str = "Batch selection") -> bool:
        ranges = self._selectable_batch_ranges()
        if self.document is None or not (0 <= batch_idx < len(ranges)):
            return False
        self._clear_batch_selection_ranges()
        return self._apply_selection(
            *ranges[batch_idx],
            selection_context=selection_context,
        )

    def _select_batch_span_to(self, clicked_batch_idx: int) -> None:
        if self.document is None:
            return
        ranges = self._selectable_batch_ranges()
        current_idx = self._current_batch_index()
        if current_idx is None:
            current_idx = clicked_batch_idx
        left = max(0, min(current_idx, clicked_batch_idx))
        right = min(len(ranges) - 1, max(current_idx, clicked_batch_idx))
        selected_range = (ranges[left][0], ranges[right][1])
        self._select_batch_ranges(
            [selected_range],
            primary_range=selected_range,
            selection_context="Shift-click batch span",
            status_text=f"Selected batches {left + 1}-{right + 1}.",
        )

    def _toggle_discrete_batch(self, clicked_batch_idx: int) -> None:
        if self.document is None:
            return
        batch_ranges = self._selectable_batch_ranges()
        selected_indices = self._batch_indices_for_ranges(self.batch_selection_ranges)
        if not selected_indices:
            current_idx = self._current_batch_index()
            if current_idx is not None:
                selected_indices.add(current_idx)
        removed_clicked = False
        if clicked_batch_idx in selected_indices and len(selected_indices) > 1:
            selected_indices.remove(clicked_batch_idx)
            removed_clicked = True
        else:
            selected_indices.add(clicked_batch_idx)
        ranges = self._ranges_from_batch_indices(selected_indices)
        primary_range = ranges[0] if removed_clicked and ranges else batch_ranges[clicked_batch_idx]
        self._select_batch_ranges(
            ranges,
            primary_range=primary_range,
            selection_context="Cmd/Ctrl-click batch selection",
            status_text=f"{len(selected_indices)} batch areas selected.",
        )

    def _on_batch_mode_toggled(self, checked: bool) -> None:
        self.prev_batch_button.setEnabled(checked)
        self.next_batch_button.setEnabled(checked)
        self.batch_spin.setEnabled(checked)
        self._update_mode_button()
        self._update_selection_input_controls()
        self.statusMessage.emit("Batch mode enabled." if checked else "Free selection enabled.")
        if self.document is None:
            return
        if checked:
            self._clear_free_selection_anchor()
            center_idx = (self.current_selection[0] + self.current_selection[1]) // 2
            batch_idx = self._batch_index_for_sample(center_idx)
            if batch_idx is not None:
                self._select_single_batch(batch_idx, selection_context="Batch Mode")
                return
        else:
            self._clear_batch_selection_ranges()
            center_idx = (self.current_selection[0] + self.current_selection[1]) // 2
            if self.free_mode_click_boundary_enabled:
                self._set_free_selection_anchor(center_idx, deselect_selection=False)
            else:
                self._apply_selection(
                    *self._get_one_revolution_selection_for_sample(center_idx),
                    selection_context="Free Selection",
                )
            return
        self._sync_selection_visuals()
        self._update_status_text()

    def _shift_batch(self, offset: int) -> None:
        if self.document is None or not self.batch_mode_checkbox.isChecked():
            return
        current = self._current_batch_index()
        if current is None:
            current = 0
        new_index = max(0, min(current + offset, len(self._selectable_batch_ranges()) - 1))
        self._select_single_batch(new_index, selection_context="Batch change")

    def _extend_batch_selection_with_shift_arrow(self, direction: str) -> None:
        if self.document is None:
            return
        batch_ranges = self._selectable_batch_ranges()
        if not batch_ranges:
            return

        max_batch = len(batch_ranges) - 1
        current_idx = self._current_batch_index()
        if current_idx is None:
            current_idx = 0

        anchor_idx = self._batch_shift_anchor_index
        focus_idx = self._batch_shift_focus_index
        state_is_valid = (
            anchor_idx is not None
            and focus_idx is not None
            and 0 <= anchor_idx <= max_batch
            and 0 <= focus_idx <= max_batch
        )
        if state_is_valid:
            state_left = min(anchor_idx, focus_idx)
            state_right = max(anchor_idx, focus_idx)
            expected_selection = (batch_ranges[state_left][0], batch_ranges[state_right][1])
            state_is_valid = tuple(map(int, self.current_selection)) == expected_selection
        if not state_is_valid:
            anchor_idx = current_idx
            focus_idx = current_idx

        next_focus_idx = focus_idx - 1 if direction == "left" else focus_idx + 1
        if not (0 <= next_focus_idx <= max_batch):
            self.statusMessage.emit("No neighboring batch to select.")
            return

        left_idx = min(anchor_idx, next_focus_idx)
        right_idx = max(anchor_idx, next_focus_idx)
        selected_range = (batch_ranges[left_idx][0], batch_ranges[right_idx][1])
        previous_ranges = list(self.batch_selection_ranges)
        previous_anchor_idx = self._batch_shift_anchor_index
        previous_focus_idx = self._batch_shift_focus_index
        self.batch_selection_ranges = [] if left_idx == right_idx else [selected_range]
        if not self._apply_selection(
            *selected_range,
            selection_context="Shift-arrow batch selection",
            preserve_batch_ranges=True,
        ):
            self.batch_selection_ranges = previous_ranges
            self._batch_shift_anchor_index = previous_anchor_idx
            self._batch_shift_focus_index = previous_focus_idx
            self._sync_selection_visuals()
            return

        self._batch_shift_anchor_index = anchor_idx
        self._batch_shift_focus_index = next_focus_idx
        if left_idx == right_idx:
            self.statusMessage.emit(f"Selected batch {left_idx + 1}.")
        else:
            self.statusMessage.emit(f"Selected batches {left_idx + 1}-{right_idx + 1}.")

    def _current_batch_index(self):
        if self.document is None:
            return None
        current_start, current_end = self.current_selection
        self._selectable_batch_ranges()
        exact = self._selectable_batch_index.get((int(current_start), int(current_end)))
        if exact is not None:
            return int(exact)
        # A timestamp-label click can intentionally select only the remainder
        # of a batch.  The displayed batch is therefore anchored at the
        # interval start rather than inferred from its midpoint/completeness.
        return self._batch_index_for_sample(int(current_start))

    def _batch_index_for_sample(self, sample_idx: int):
        if self.document is None:
            return None
        ranges = self._selectable_batch_ranges()
        if not ranges:
            return None
        idx = int(np.searchsorted(self._selectable_batch_starts, int(sample_idx), side="right")) - 1
        return max(0, min(idx, len(ranges) - 1))

    def _get_batch_boundary_target(self, sample_idx: int, mode: str = "previous") -> int:
        n_samples = len(self.document.signal_x)
        self._selectable_batch_ranges()
        boundaries = self._selectable_batch_boundaries
        idx = int(max(0, min(n_samples, sample_idx)))
        if boundaries.size == 0:
            return idx
        if mode == "previous":
            target = int(np.searchsorted(boundaries, idx, side="left")) - 1
            return int(boundaries[max(0, target)])
        target = int(np.searchsorted(boundaries, idx, side="right"))
        return int(boundaries[min(target, boundaries.size - 1)])

    def _get_revolution_boundary_target(self, sample_idx: int, mode: str = "previous") -> int:
        n_samples = len(self.document.signal_x)
        boundaries = [0, n_samples]
        for start, end in self._get_document_revolution_ranges():
            boundaries.extend([int(start), int(end)])
        boundaries = sorted(set(max(0, min(n_samples, int(v))) for v in boundaries))
        idx = int(max(0, min(n_samples, sample_idx)))
        if mode == "previous":
            candidate = 0
            for boundary in boundaries:
                if boundary >= idx:
                    break
                candidate = boundary
            return candidate
        for boundary in boundaries:
            if boundary > idx:
                return boundary
        return n_samples

    def _boundary_arrays_for_track(
        self,
        track: str | None = None,
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        if self.document is None:
            return None, None
        requested_track = str(track or self.active_label_track or "stability").lower()
        if requested_track == "engagement":
            return self.document.engagement_labels, self.document.engagement_confidence
        if requested_track == "stability":
            return self.document.stability_labels, self.document.stability_confidence
        return self.document.labels, self.document.confidence

    def _human_confidence_array_for_track(self, track: str | None = None) -> np.ndarray | None:
        if self.document is None:
            return None
        requested_track = str(track or self.active_label_track or "stability").lower()
        if requested_track == "engagement":
            return getattr(self.document, "engagement_human_confidence", None)
        if requested_track == "stability":
            return getattr(self.document, "stability_human_confidence", None)
        return None

    def _get_transition_anchors(
        self,
        *,
        track: str | None = None,
        include_confidence: bool | None = None,
    ) -> np.ndarray:
        if self.document is None:
            return np.asarray([0], dtype=int)
        n_samples = len(self.document.signal_x)
        anchors = [0, n_samples]
        labels, confidence = self._boundary_arrays_for_track(track)
        requested_track = str(track or self.active_label_track or "stability").lower()
        if labels is not None and len(labels) > 0:
            label_array = np.asarray(labels, dtype=int)[:n_samples]
            if label_array.size > 1:
                anchors.extend(list(np.where(np.diff(label_array) != 0)[0] + 1))
                if requested_track == "stability" and getattr(self.document, "engagement_labels", None) is not None:
                    engagement_array = np.asarray(self.document.engagement_labels, dtype=int)[:n_samples]
                    if engagement_array.size == label_array.size and engagement_array.size > 1:
                        engagement_boundaries = np.where(np.diff(engagement_array) != 0)[0] + 1
                        for boundary in engagement_boundaries:
                            left_idx = max(0, int(boundary) - 1)
                            right_idx = min(label_array.size - 1, int(boundary))
                            if (
                                int(label_array[left_idx]) == STABILITY_NA
                                or int(label_array[right_idx]) == STABILITY_NA
                            ):
                                anchors.append(int(boundary))
        if include_confidence is None:
            include_confidence = self._include_confidence_boundaries()
        if include_confidence:
            human_confidence = self._human_confidence_array_for_track(requested_track)
            if human_confidence is not None and len(human_confidence) > 0:
                confidence_array = np.asarray(human_confidence, dtype=str)[:n_samples]
                if confidence_array.size > 1:
                    anchors.extend(list(np.where(confidence_array[1:] != confidence_array[:-1])[0] + 1))
            elif confidence is not None and len(confidence) > 0:
                confidence_array = np.asarray(confidence, dtype=float)[:n_samples]
                if confidence_array.size > 1:
                    anchors.extend(list(np.where(confidence_array[1:] != confidence_array[:-1])[0] + 1))
        return np.unique(
            np.asarray(
                [max(0, min(n_samples, int(anchor))) for anchor in anchors],
                dtype=int,
            )
        )

    def _get_snap_target(self, current_idx: int, mode: str = "nearest") -> int:
        anchors = self._get_transition_anchors()
        n_samples = len(self.document.signal_x)
        if mode == "nearest":
            idx = int(np.abs(anchors - current_idx).argmin())
            return int(anchors[idx])
        if mode == "previous":
            candidates = anchors[anchors < current_idx]
            return int(candidates[-1]) if len(candidates) > 0 else 0
        if mode == "next":
            candidates = anchors[anchors > current_idx]
            return int(candidates[0]) if len(candidates) > 0 else n_samples
        return int(current_idx)

    def _get_region_bounds(
        self,
        idx: int,
        *,
        include_confidence: bool | None = None,
    ) -> tuple[int, int]:
        anchors = self._get_transition_anchors(include_confidence=include_confidence)
        n_samples = len(self.document.signal_x)
        region_start = 0
        region_end = n_samples
        for i in range(len(anchors) - 1):
            if anchors[i] <= idx < anchors[i + 1]:
                region_start = int(anchors[i])
                region_end = int(anchors[i + 1])
                break
        return region_start, region_end

    def _same_region_snap_fallback(self, start: int, end: int) -> tuple[int, int] | None:
        if self.document is None:
            return None
        n_samples = len(self.document.signal_x)
        if n_samples <= 0:
            return None
        start_idx = max(0, min(n_samples - 1, int(start)))
        end_idx = max(0, min(n_samples - 1, int(end) - 1))
        start_region = self._get_region_bounds(start_idx)
        end_region = self._get_region_bounds(end_idx)
        if start_region != end_region:
            return None
        region_start, region_end = start_region
        if region_end <= region_start:
            return None
        midpoint = 0.5 * (region_start + region_end)
        if (start <= midpoint and end <= midpoint) or (start >= midpoint and end >= midpoint):
            return region_start, region_end
        return None

    def _get_best_region_for_batch(self, batch_start: int, batch_end: int) -> tuple[int, int]:
        anchors = self._get_transition_anchors()
        regions = []
        for i in range(len(anchors) - 1):
            start = int(anchors[i])
            end = int(anchors[i + 1])
            if end > start:
                regions.append((start, end))
        if not regions:
            return int(batch_start), int(batch_end)

        batch_mid = 0.5 * (batch_start + batch_end)
        overlapping = [(start, end) for start, end in regions if end > batch_start and start < batch_end]
        candidates = overlapping if overlapping else regions

        def score(region):
            start, end = region
            mid = 0.5 * (start + end)
            contains_mid = 0 if (start <= batch_mid < end) else 1
            dist_mid = abs(mid - batch_mid)
            overlap = max(0, min(end, batch_end) - max(start, batch_start))
            return (contains_mid, dist_mid, -overlap)

        best = min(candidates, key=score)
        return int(best[0]), int(best[1])

    def _on_batch_spin_changed(self, value: int) -> None:
        if self.document is None or not self.batch_mode_checkbox.isChecked():
            return
        ranges = self._selectable_batch_ranges()
        idx = max(0, min(int(value) - 1, len(ranges) - 1))
        if idx >= 0 and idx < len(ranges):
            self._select_single_batch(idx, selection_context="Batch selection")

    def _on_axis_changed(self, axis: str) -> None:
        self._set_dashboard_axis(axis)

    def _toggle_visible_axis(self, axis: str, checked: bool) -> None:
        if checked is False and not any(
            [
                self.show_x_checkbox.isChecked() if axis != "x" else False,
                self.show_y_checkbox.isChecked() if axis != "y" else False,
                self.show_z_checkbox.isChecked() if axis != "z" else False,
            ]
        ):
            checkbox = {"x": self.show_x_checkbox, "y": self.show_y_checkbox, "z": self.show_z_checkbox}[axis]
            old = checkbox.blockSignals(True)
            checkbox.setChecked(True)
            checkbox.blockSignals(old)
            return
        self.visible_axes[axis] = checked
        if self.document is not None:
            self._refresh_overview()

    def _on_overview_viewport_changed(self, start_s: float, end_s: float) -> None:
        self._sync_label_tracks_to_overview()
        self._queue_spectrogram_view_sync_to_overview(start_s, end_s)
        self.statusMessage.emit(f"Overview-Viewport: {start_s:.4f}s - {end_s:.4f}s")

    def _on_overview_selection_changed(self, start_idx: int, end_idx: int) -> None:
        if self.document is None or self.batch_mode_checkbox.isChecked():
            return
        self._apply_selection(
            start_idx,
            end_idx,
            selection_context="Overview selection",
        )

    def _on_overview_point_clicked(self, sample_idx: int) -> None:
        if self.document is None:
            return
        if self.batch_mode_checkbox.isChecked():
            batch_idx = self._batch_index_for_sample(sample_idx)
            if batch_idx is not None:
                self._select_single_batch(batch_idx, selection_context="Point selection")
            return
        if self.free_mode_click_boundary_enabled:
            self._set_free_selection_anchor(sample_idx)
            return
        self._apply_selection(
            *self._get_one_revolution_selection_for_sample(sample_idx),
            selection_context="Point selection",
        )

    def _on_overview_boundary_label_clicked(self, sample_idx: int) -> None:
        if self.document is None:
            return
        if self.batch_mode_checkbox.isChecked():
            ranges = self._selectable_batch_ranges()
            batch_idx = self._batch_index_for_sample(sample_idx)
            if batch_idx is None or not (0 <= batch_idx < len(ranges)):
                return
            batch_start, batch_end = ranges[batch_idx]
            exact_start = max(int(batch_start), min(int(sample_idx), int(batch_end) - 1))
            if self._apply_selection(
                exact_start,
                int(batch_end),
                selection_context="Batch timestamp boundary",
            ):
                self.statusMessage.emit(
                    f"Batch {batch_idx + 1}: interval starts at "
                    f"{exact_start / self.document.fs:.4f}s and ends at the batch boundary."
                )
            return
        self._set_free_selection_anchor(sample_idx)

    def _on_label_track_segment_selected(self, track: str, start_idx: int, end_idx: int) -> None:
        if self.document is None:
            return
        track_label = "Process" if str(track).strip().lower() == "engagement" else "Stability"
        if self._apply_selection(
            int(start_idx),
            int(end_idx),
            selection_context=f"{track_label} track segment",
        ):
            fs = float(self.document.fs)
            self.statusMessage.emit(
                f"{track_label} segment selected: {int(start_idx) / fs:.4f}s - {int(end_idx) / fs:.4f}s"
            )

    def _on_overview_modified_point_clicked(self, sample_idx: int, modifiers) -> None:
        if self.document is None:
            return
        if self.batch_mode_checkbox.isChecked():
            if modifiers & (QtCore.Qt.ControlModifier | QtCore.Qt.MetaModifier):
                batch_idx = self._batch_index_for_sample(sample_idx)
                if batch_idx is not None:
                    self._toggle_discrete_batch(batch_idx)
                return
            if modifiers & QtCore.Qt.ShiftModifier:
                batch_idx = self._batch_index_for_sample(sample_idx)
                if batch_idx is not None:
                    self._select_batch_span_to(batch_idx)
                return
            self._on_overview_point_clicked(sample_idx)
            return

        if self.free_selection_anchor_idx is not None and modifiers & (
            QtCore.Qt.ShiftModifier | QtCore.Qt.ControlModifier | QtCore.Qt.MetaModifier
        ):
            anchor = int(self.free_selection_anchor_idx)
            new_start, new_end = sorted((anchor, int(sample_idx)))
            new_end = min(len(self.document.signal_x), new_end + 1)
            if self._apply_selection(new_start, new_end, selection_context="Boundary interval"):
                self.statusMessage.emit("Interval created from boundary.")
            return

        if modifiers & (QtCore.Qt.ControlModifier | QtCore.Qt.MetaModifier):
            start, end = self._get_region_bounds(sample_idx)
            if self._apply_selection(start, end, selection_context="Label-boundary click"):
                self.statusMessage.emit("Selected label-boundary range from click.")
            return

        if modifiers & QtCore.Qt.ShiftModifier:
            current_start, current_end = self.current_selection
            if sample_idx < current_start:
                new_start, new_end = sample_idx, current_end
            elif sample_idx >= current_end:
                new_start, new_end = current_start, sample_idx + 1
            else:
                new_start, new_end = current_start, sample_idx + 1
            if self._apply_selection(new_start, new_end, selection_context="Shift-click range"):
                self.statusMessage.emit("Selection extended from click.")
            return

        self._on_overview_point_clicked(sample_idx)

    def _show_overview_label_context_menu(self, sample_idx: int, global_pos: QtCore.QPoint) -> None:
        context = self._track_edit_context_for_overview_sample(sample_idx)
        self._show_label_context_menu_for_context(context, global_pos, plot=self.overview_view)

    def _show_label_track_context_menu(self, track: str, sample_idx: int, global_pos: QtCore.QPoint) -> None:
        context = self._track_edit_context_for_sample(sample_idx, track=track)
        if context is not None and self.selection_active:
            selection_start, selection_end = self._clamp_selection(*self.current_selection)
            context = dict(context)
            context["cursor_in_selection"] = selection_start <= int(sample_idx) < selection_end
        self._show_label_context_menu_for_context(context, global_pos)

    def _show_label_context_menu_for_context(
        self,
        context: dict | None,
        global_pos: QtCore.QPoint,
        *,
        plot=None,
    ) -> None:
        """Show the label menu, keeping a plot's exports reachable.

        Right-clicking the acceleration overview opens this label menu instead
        of the plot's own context menu, which used to leave that plot with no
        way to export at all. Appending the export submenu here restores it
        without taking the right-click back from labeling.
        """

        menu = self._build_label_context_menu_for_context(context)
        if menu is not None:
            if plot is not None:
                menu.addSeparator()
                plot.add_export_menu(menu)
            menu.exec(global_pos)
            return
        if plot is not None:
            plot_menu = plot._build_plot_context_menu()
            plot_menu.exec(global_pos)

    def _build_label_context_menu_for_context(self, context: dict | None) -> QtWidgets.QMenu | None:
        if context is None:
            return None

        menu = QtWidgets.QMenu(self)
        self.overview_panel.add_toggle_action(menu)
        menu.addSeparator()
        label_prefix = "Label at cursor" if context.get("scope") == "selection" else "Label"
        label_info = menu.addAction(f"{label_prefix}: {context['label_name']}")
        label_info.setEnabled(False)
        confidence_text = format_confidence_value(
            context["confidence"],
            human_level=context.get("human_confidence"),
        )
        confidence_info = menu.addAction(f"Confidence: {confidence_text}")
        confidence_info.setEnabled(False)
        review_info = menu.addAction(
            f"Review: {self._review_status_display(context.get('source_id'), context.get('review_status'))}"
        )
        review_info.setEnabled(False)
        menu.addSeparator()

        range_label = "Selection" if context.get("scope") == "selection" else "Segment"
        range_text = (
            f"{range_label}: {context['start'] / context['fs']:.4f}s - "
            f"{context['end'] / context['fs']:.4f}s"
        )
        range_info = menu.addAction(range_text)
        range_info.setEnabled(False)
        menu.addSeparator()

        if (
            not self.batch_mode_checkbox.isChecked()
            and self.selection_active
            and (
                context.get("scope") == "selection"
                or bool(context.get("cursor_in_selection"))
            )
        ):
            deselect_action = menu.addAction("Deselect selected interval")
            deselect_action.triggered.connect(self._deselect_free_selection)
            menu.addSeparator()

        reset_view_action = menu.addAction("Reset Overview View")
        reset_view_action.triggered.connect(lambda: self.overview_view.reset_view(full_range=True))
        menu.addSeparator()

        self._add_overview_axis_menu(menu)
        menu.addSeparator()

        self._add_label_boundary_mode_actions(menu)
        review_highlight_action = menu.addAction("Highlight Unreviewed Auto Labels")
        review_highlight_action.setCheckable(True)
        review_highlight_action.setChecked(
            self.overview_view.unreviewed_auto_highlight_visible()
        )
        review_highlight_action.triggered.connect(
            self._set_unreviewed_auto_highlight_visible
        )
        menu.addSeparator()

        unreviewed_count = int(context.get("unreviewed_auto_count") or 0)
        if bool(context["labelable"]) and unreviewed_count > 0:
            confirm_menu = menu.addMenu(
                f"Confirm Auto Label ({unreviewed_count} samples)"
            )
            for index, (display_name, confidence) in enumerate(CONFIDENCE_LEVELS):
                action = confirm_menu.addAction(
                    self._confidence_swatch_icon(index),
                    format_confidence_level_label(display_name),
                )
                action.setToolTip(confidence_level_tooltip(display_name, confidence))
                action.triggered.connect(
                    lambda _checked=False,
                    track=context["track"],
                    next_confidence=float(confidence),
                    start=int(context["start"]),
                    end=int(context["end"]): self._confirm_context_auto_labels(
                        track,
                        start,
                        end,
                        next_confidence,
                    )
                )
            menu.addSeparator()

        label_menu = menu.addMenu("Set Label")
        label_menu.setEnabled(bool(context["labelable"]))
        for label_id, display_name in self._editable_labels_for_track(context["track"]):
            action = label_menu.addAction(
                self._label_swatch_icon(label_id, context["track"]),
                display_name,
            )
            action.setCheckable(True)
            action.setChecked(int(label_id) == int(context["label_id"]))
            action.triggered.connect(
                lambda _checked=False,
                track=context["track"],
                next_label=int(label_id),
                start=int(context["start"]),
                end=int(context["end"]): self._apply_context_label(track, next_label, start, end)
            )

        confidence_menu = menu.addMenu("Set Confidence")
        confidence_menu.setEnabled(bool(context["labelable"]))
        for index, (display_name, confidence) in enumerate(CONFIDENCE_LEVELS):
            action = confidence_menu.addAction(
                self._confidence_swatch_icon(index),
                format_confidence_level_label(display_name),
            )
            action.setToolTip(confidence_level_tooltip(display_name, confidence))
            action.setCheckable(True)
            current_confidence = context["confidence"]
            action.setChecked(
                current_confidence is not None
                and abs(float(current_confidence) - float(confidence)) < 1e-9
            )
            action.triggered.connect(
                lambda _checked=False,
                track=context["track"],
                next_confidence=float(confidence),
                start=int(context["start"]),
                end=int(context["end"]): self._apply_context_confidence(track, next_confidence, start, end)
            )

        if not context["labelable"] and context.get("reason"):
            menu.addSeparator()
            reason_action = menu.addAction(str(context["reason"]))
            reason_action.setEnabled(False)

        return menu

    def _track_edit_context_for_overview_sample(self, sample_idx: int) -> dict | None:
        context = self._track_edit_context_for_sample(sample_idx)
        if context is None or self.document is None:
            return context
        selection_start, selection_end = self._clamp_selection(*self.current_selection)
        sample = int(sample_idx)
        if not self.selection_active or not (selection_start <= sample < selection_end):
            return context
        if selection_end <= selection_start:
            return context

        context = dict(context)
        context["scope"] = "selection"
        context["start"] = int(selection_start)
        context["end"] = int(selection_end)
        context["unreviewed_auto_count"] = self._unreviewed_auto_count_for_range(
            context["track"],
            selection_start,
            selection_end,
        )
        if context["track"] == "stability":
            engagement_slice = self.document.engagement_labels[selection_start:selection_end]
            labelable_mask = self._stability_labelable_mask_for_engagement(engagement_slice)
            has_labelable = bool(np.any(labelable_mask))
            context["labelable"] = has_labelable
            if not has_labelable:
                context["reason"] = (
                    "Stability can only be edited when the selection includes "
                    f"{self._stability_labelable_requirement_text()}."
                )
        else:
            context["labelable"] = True
            context["reason"] = ""
        return context

    def _track_edit_context_for_sample(self, sample_idx: int, *, track: str | None = None) -> dict | None:
        if self.document is None:
            return None
        fs = float(getattr(self.document, "fs", 0.0) or 0.0)
        if fs <= 0:
            return None
        requested_track = str(track or self.active_label_track or "stability").lower()
        track = requested_track if requested_track in {"stability", "engagement"} else "stability"
        human_confidence = None
        if track == "engagement":
            labels = np.asarray(self.document.engagement_labels, dtype=int)
            confidence = np.asarray(self.document.engagement_confidence, dtype=float)
            source = np.asarray(self.document.engagement_source, dtype=int)
            review_status = np.asarray(self.document.engagement_review_status, dtype=int)
            if hasattr(self.document, "engagement_human_confidence"):
                human_confidence = np.asarray(self.document.engagement_human_confidence, dtype=str)
            engagement = None
        else:
            labels = np.asarray(self.document.stability_labels, dtype=int)
            confidence = np.asarray(self.document.stability_confidence, dtype=float)
            source = np.asarray(self.document.stability_source, dtype=int)
            review_status = np.asarray(self.document.stability_review_status, dtype=int)
            if hasattr(self.document, "stability_human_confidence"):
                human_confidence = np.asarray(self.document.stability_human_confidence, dtype=str)
            engagement = np.asarray(self.document.engagement_labels, dtype=int)
        n = min(labels.size, confidence.size, source.size, review_status.size)
        if human_confidence is not None:
            n = min(n, human_confidence.size)
        if engagement is not None:
            n = min(n, engagement.size)
        if n <= 0:
            return None

        sample = max(0, min(int(sample_idx), n - 1))
        label_id = int(labels[sample])
        conf_value = float(confidence[sample])
        source_id = int(source[sample])
        review_status_id = int(review_status[sample])
        human_conf_value = (
            str(human_confidence[sample]) if human_confidence is not None else HUMAN_CONFIDENCE_UNSET
        )
        labelable = True
        reason = ""

        cutting_mask = None
        if track == "stability":
            engagement = engagement[:n]
            cutting_mask = self._stability_labelable_mask_for_engagement(engagement)
            labelable = bool(cutting_mask[sample])
            if not labelable:
                engagement_label = int(engagement[sample]) if engagement.size else None
                engagement_name = ENGAGEMENT_LABELS.get(engagement_label, str(engagement_label))
                reason = (
                    "Stability can only be edited during "
                    f"{self._stability_labelable_requirement_text()}. "
                    f"Current process: {engagement_name}"
                )

        def same_segment(index: int) -> bool:
            if int(labels[index]) != label_id:
                return False
            if self._include_confidence_boundaries():
                if human_confidence is not None and str(human_confidence[index]) != human_conf_value:
                    return False
                if human_confidence is None and not np.isclose(float(confidence[index]), conf_value, rtol=0.0, atol=1e-9):
                    return False
            if cutting_mask is not None and bool(cutting_mask[index]) != labelable:
                return False
            return True

        start = sample
        while start > 0 and same_segment(start - 1):
            start -= 1
        end = sample + 1
        while end < n and same_segment(end):
            end += 1

        if track == "stability" and not labelable:
            display_label = "Not labelable"
            display_confidence = None
        else:
            display_label = label_name(label_id, track)
            display_confidence = conf_value
        display_human_confidence = human_conf_value if labelable else HUMAN_CONFIDENCE_UNSET
        return {
            "track": track,
            "start": int(start),
            "end": int(end),
            "fs": fs,
            "label_id": int(label_id),
            "label_name": display_label,
            "confidence": display_confidence,
            "human_confidence": display_human_confidence,
            "source_id": source_id,
            "review_status": review_status_id,
            "unreviewed_auto_count": self._unreviewed_auto_count_for_range(
                track,
                start,
                end,
            ),
            "labelable": bool(labelable),
            "reason": reason,
        }

    @staticmethod
    def _review_status_display(source_id, review_status_id) -> str:
        try:
            normalized_source = int(source_id)
        except (TypeError, ValueError):
            normalized_source = LABEL_SOURCE_UNKNOWN
        try:
            normalized_review = int(review_status_id)
        except (TypeError, ValueError):
            normalized_review = LABEL_REVIEW_UNREVIEWED
        if (
            normalized_source == LABEL_SOURCE_HEURISTIC_AUTO
            and normalized_review == LABEL_REVIEW_UNREVIEWED
        ):
            return "Unreviewed auto proposal"
        names = {
            LABEL_REVIEW_CONFIRMED: "Human confirmed",
            LABEL_REVIEW_CORRECTED: "Human corrected",
            LABEL_REVIEW_MANUAL: "Manual label",
            LABEL_REVIEW_UNREVIEWED: "Unreviewed",
        }
        return names.get(normalized_review, "Unknown")

    def _unreviewed_auto_count_for_range(
        self,
        track: str,
        start: int,
        end: int,
    ) -> int:
        if self.document is None:
            return 0
        start, end = self._clamp_selection(start, end)
        if track == "engagement":
            labels = np.asarray(self.document.engagement_labels[start:end], dtype=int)
            source = np.asarray(self.document.engagement_source[start:end], dtype=int)
            review = np.asarray(
                self.document.engagement_review_status[start:end],
                dtype=int,
            )
            valid = labels != ENGAGEMENT_UNKNOWN
        else:
            labels = np.asarray(self.document.stability_labels[start:end], dtype=int)
            source = np.asarray(self.document.stability_source[start:end], dtype=int)
            review = np.asarray(
                self.document.stability_review_status[start:end],
                dtype=int,
            )
            valid = labels != STABILITY_NA
        mask = (
            (source == LABEL_SOURCE_HEURISTIC_AUTO)
            & (review == LABEL_REVIEW_UNREVIEWED)
            & valid
        )
        return int(np.count_nonzero(mask))

    def _editable_labels_for_track(self, track: str) -> list[tuple[int, str]]:
        if track == "engagement":
            return [
                (int(label_id), str(name))
                for label_id, name in ENGAGEMENT_LABELS.items()
                if int(label_id) not in NON_SELECTABLE_ENGAGEMENT_LABELS
            ]
        return [
            (STABILITY_STABLE, STABILITY_LABELS[STABILITY_STABLE]),
            (STABILITY_TRANSITION, STABILITY_LABELS[STABILITY_TRANSITION]),
            (STABILITY_CHATTER, STABILITY_LABELS[STABILITY_CHATTER]),
        ]

    @staticmethod
    def _menu_swatch_icon(color: str) -> QtGui.QIcon:
        pixmap = QtGui.QPixmap(14, 14)
        pixmap.fill(QtCore.Qt.GlobalColor.transparent)
        painter = QtGui.QPainter(pixmap)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, False)
        painter.fillRect(2, 2, 10, 10, QtGui.QColor(color))
        painter.setPen(QtGui.QPen(QtGui.QColor("#555555"), 1))
        painter.drawRect(2, 2, 10, 10)
        painter.end()
        return QtGui.QIcon(pixmap)

    def _label_swatch_icon(self, label_id: int, track: str) -> QtGui.QIcon:
        return self._menu_swatch_icon(label_color(int(label_id), track, default="#999999"))

    def _confidence_swatch_icon(self, index: int) -> QtGui.QIcon:
        color = CONFIDENCE_COLORS[max(0, min(int(index), len(CONFIDENCE_COLORS) - 1))]
        return self._menu_swatch_icon(color)

    def _apply_context_label(self, track: str, label_id: int, start: int, end: int) -> None:
        if self.document is None:
            return
        self._ensure_annotation_metadata_arrays()
        start, end = self._clamp_selection(start, end)
        if track == "stability":
            engagement_slice = self.document.engagement_labels[start:end]
            labelable_mask = self._stability_labelable_mask_for_engagement(engagement_slice)
            if not np.any(labelable_mask):
                self.statusMessage.emit(
                    "Stability can only be set in "
                    f"{self._stability_labelable_requirement_text()}."
                )
                return
            old_state = self._label_state_snapshot(start, end)
            self._push_undo_state(start, end, old_state)
            confidence = float(self.confidence_combo.currentData())
            human_level = self._current_human_confidence_level()
            review_status = self._review_status_for_label("stability", label_id, start, end)
            promoted = self._promote_unknown_engagement_for_stability(
                start,
                end,
                labelable_mask,
                confidence=confidence,
                human_level=human_level,
            )
            self.document.stability_labels[start:end][labelable_mask] = int(label_id)
            self.document.stability_confidence[start:end][labelable_mask] = confidence
            self.document.stability_source[start:end][labelable_mask] = LABEL_SOURCE_MANUAL_OVERRIDE
            self.document.stability_review_status[start:end][labelable_mask] = review_status[labelable_mask]
            self.document.stability_human_confidence[start:end][labelable_mask] = human_level
            skipped = int(np.sum(~labelable_mask))
            suffix_parts = []
            if skipped:
                suffix_parts.append(f"{skipped} samples with explicit non-cutting process skipped")
            if promoted:
                suffix_parts.append(f"{promoted} process samples set to Unknown Cutting")
            suffix = f" ({'; '.join(suffix_parts)})" if suffix_parts else ""
            self._finish_context_label_edit(
                f"Stability '{STABILITY_LABELS.get(int(label_id), label_id)}' applied to segment.{suffix}",
                start,
                end,
            )
            self._reset_confidence_to_certain_after_label_if_needed(confidence)
            return

        old_state = self._label_state_snapshot(start, end)
        self._push_undo_state(start, end, old_state)
        confidence = float(self.confidence_combo.currentData())
        human_level = self._current_human_confidence_level()
        review_status = self._review_status_for_label("engagement", label_id, start, end)
        self.document.engagement_labels[start:end] = int(label_id)
        self.document.engagement_confidence[start:end] = confidence
        self.document.engagement_source[start:end] = LABEL_SOURCE_MANUAL_OVERRIDE
        self.document.engagement_review_status[start:end] = review_status
        self.document.engagement_human_confidence[start:end] = human_level
        if not is_cutting_engagement(label_id):
            self.document.stability_labels[start:end] = STABILITY_NA
            self.document.stability_confidence[start:end] = 0.0
            self.document.stability_source[start:end] = LABEL_SOURCE_UNKNOWN
            self.document.stability_review_status[start:end] = LABEL_REVIEW_UNREVIEWED
            self.document.stability_human_confidence[start:end] = HUMAN_CONFIDENCE_UNSET
        self._finish_context_label_edit(
            f"Process '{ENGAGEMENT_LABELS.get(int(label_id), label_id)}' applied to segment.",
            start,
            end,
        )
        self._reset_confidence_to_certain_after_label_if_needed(confidence)

    def _apply_context_confidence(self, track: str, confidence: float, start: int, end: int) -> None:
        if self.document is None:
            return
        self._ensure_annotation_metadata_arrays()
        start, end = self._clamp_selection(start, end)
        if track == "stability":
            engagement_slice = self.document.engagement_labels[start:end]
            labelable_mask = self._stability_labelable_mask_for_engagement(engagement_slice)
            if not np.any(labelable_mask):
                self.statusMessage.emit(
                    "Stability confidence can only be set in "
                    f"{self._stability_labelable_requirement_text()}."
                )
                return
            old_state = self._label_state_snapshot(start, end)
            self._push_undo_state(start, end, old_state)
            human_level = human_confidence_level_from_weight(confidence)
            label_slice = self.document.stability_labels[start:end]
            review_status = np.full(end - start, LABEL_REVIEW_MANUAL, dtype=np.int8)
            valid_label_mask = label_slice != STABILITY_NA
            if np.any(valid_label_mask):
                # Use each sample's existing label to distinguish confirmed
                # from corrected relative to the original auto proposal.
                for lbl in np.unique(label_slice[valid_label_mask]):
                    label_mask = label_slice == int(lbl)
                    review_status[label_mask] = self._review_status_for_label(
                        "stability",
                        int(lbl),
                        start,
                        end,
                    )[label_mask]
            self.document.stability_confidence[start:end][labelable_mask] = float(confidence)
            self.document.stability_source[start:end][labelable_mask] = LABEL_SOURCE_MANUAL_OVERRIDE
            self.document.stability_review_status[start:end][labelable_mask] = review_status[labelable_mask]
            self.document.stability_human_confidence[start:end][labelable_mask] = human_level
            self._finish_context_label_edit(
                f"Stability confidence set to {float(confidence):.1f}.",
                start,
                end,
            )
            return

        old_state = self._label_state_snapshot(start, end)
        self._push_undo_state(start, end, old_state)
        human_level = human_confidence_level_from_weight(confidence)
        label_slice = self.document.engagement_labels[start:end]
        review_status = np.full(end - start, LABEL_REVIEW_MANUAL, dtype=np.int8)
        for lbl in np.unique(label_slice):
            label_mask = label_slice == int(lbl)
            review_status[label_mask] = self._review_status_for_label(
                "engagement",
                int(lbl),
                start,
                end,
            )[label_mask]
        self.document.engagement_confidence[start:end] = float(confidence)
        self.document.engagement_source[start:end] = LABEL_SOURCE_MANUAL_OVERRIDE
        self.document.engagement_review_status[start:end] = review_status
        self.document.engagement_human_confidence[start:end] = human_level
        self._finish_context_label_edit(
            f"Process confidence set to {float(confidence):.1f}.",
            start,
            end,
        )

    def _confirm_context_auto_labels(
        self,
        track: str,
        start: int,
        end: int,
        confidence: float,
    ) -> None:
        if self.document is None:
            return
        self._ensure_annotation_metadata_arrays()
        start, end = self._clamp_selection(start, end)
        if track == "engagement":
            labels = self.document.engagement_labels[start:end]
            confidence_view = self.document.engagement_confidence[start:end]
            source = self.document.engagement_source[start:end]
            review = self.document.engagement_review_status[start:end]
            human_confidence = self.document.engagement_human_confidence[start:end]
            valid = labels != ENGAGEMENT_UNKNOWN
            track_name = "Process"
        else:
            labels = self.document.stability_labels[start:end]
            confidence_view = self.document.stability_confidence[start:end]
            source = self.document.stability_source[start:end]
            review = self.document.stability_review_status[start:end]
            human_confidence = self.document.stability_human_confidence[start:end]
            valid = labels != STABILITY_NA
            track_name = "Stability"
        mask = (
            (source == LABEL_SOURCE_HEURISTIC_AUTO)
            & (review == LABEL_REVIEW_UNREVIEWED)
            & valid
        )
        confirmed_count = int(np.count_nonzero(mask))
        if confirmed_count <= 0:
            self.statusMessage.emit("No unreviewed auto labels found in this range.")
            return

        old_state = self._label_state_snapshot(start, end)
        self._push_undo_state(start, end, old_state)
        human_level = human_confidence_level_from_weight(confidence)
        confidence_view[mask] = float(confidence)
        review[mask] = LABEL_REVIEW_CONFIRMED
        human_confidence[mask] = human_level
        confidence_name = next(
            (
                display_name
                for display_name, value in CONFIDENCE_LEVELS
                if np.isclose(float(value), float(confidence))
            ),
            f"{float(confidence):.1f}",
        )
        self._finish_context_label_edit(
            f"{track_name}: {confirmed_count} auto-labeled samples confirmed as "
            f"{format_confidence_level_label(confidence_name)}.",
            start,
            end,
        )

    def _confirm_current_selection_auto_labels(self) -> None:
        if self.document is None:
            return
        ranges = self._current_label_application_ranges()
        if not ranges:
            self.statusMessage.emit("No selected interval to confirm.")
            return
        track = "engagement" if self.active_label_track == "engagement" else "stability"
        try:
            confidence = float(self.confidence_combo.currentData())
        except (TypeError, ValueError):
            confidence = 1.0
        if len(ranges) == 1:
            start, end = ranges[0]
            self._confirm_context_auto_labels(track, int(start), int(end), confidence)
            return
        confirmed_before = sum(
            self._unreviewed_auto_count_for_range(track, int(start), int(end))
            for start, end in ranges
        )
        for start, end in ranges:
            self._confirm_context_auto_labels(track, int(start), int(end), confidence)
        if confirmed_before <= 0:
            self.statusMessage.emit("No unreviewed auto labels found in the selected areas.")

    def _finish_context_label_edit(self, message: str, start: int, end: int) -> None:
        self._sync_document_legacy_label_ranges(((start, end),))
        self.document.dirty = True
        self.documentDirtyChanged.emit(True)
        self.invalidate_label_render_caches()
        self._refresh_label_displays()
        self._sync_selection_visuals()
        refresh_segment_statistics_dialog(
            self,
            self.document,
            self.current_selection,
            label_track=self.active_label_track,
        )
        self._update_status_text()
        self.labelsChanged.emit()
        self.statusMessage.emit(message)

    def _on_fft_domain_changed(self, fft_domain: str) -> None:
        self._set_fft_domain(fft_domain)

    def _on_fft_scale_changed(self, fft_scale: str) -> None:
        self._set_fft_scale(fft_scale)

    def _push_undo(self, start: int, end: int, old_labels, old_confidence) -> None:
        self.undo_stack.append((start, end, old_labels.copy(), old_confidence.copy()))
        if len(self.undo_stack) > 100:
            del self.undo_stack[:-100]
        self.redo_stack.clear()
        self._update_undo_buttons()

    def _label_state_snapshot(self, start: int, end: int) -> dict[str, np.ndarray]:
        self._ensure_annotation_metadata_arrays()
        return {
            "labels": self.document.labels[start:end].copy(),
            "confidence": self.document.confidence[start:end].copy(),
            "engagement_labels": self.document.engagement_labels[start:end].copy(),
            "engagement_confidence": self.document.engagement_confidence[start:end].copy(),
            "engagement_source": self.document.engagement_source[start:end].copy(),
            "engagement_review_status": self.document.engagement_review_status[start:end].copy(),
            "engagement_human_confidence": self.document.engagement_human_confidence[start:end].copy(),
            "stability_labels": self.document.stability_labels[start:end].copy(),
            "stability_confidence": self.document.stability_confidence[start:end].copy(),
            "stability_source": self.document.stability_source[start:end].copy(),
            "stability_review_status": self.document.stability_review_status[start:end].copy(),
            "stability_human_confidence": self.document.stability_human_confidence[start:end].copy(),
        }

    def _restore_label_state(self, start: int, end: int, state: dict[str, np.ndarray]) -> None:
        self._ensure_annotation_metadata_arrays()
        self.document.labels[start:end] = state["labels"]
        self.document.confidence[start:end] = state["confidence"]
        self.document.engagement_labels[start:end] = state["engagement_labels"]
        self.document.engagement_confidence[start:end] = state["engagement_confidence"]
        self.document.engagement_source[start:end] = state["engagement_source"]
        if "engagement_review_status" in state:
            self.document.engagement_review_status[start:end] = state["engagement_review_status"]
        if "engagement_human_confidence" in state:
            self.document.engagement_human_confidence[start:end] = state["engagement_human_confidence"]
        self.document.stability_labels[start:end] = state["stability_labels"]
        self.document.stability_confidence[start:end] = state["stability_confidence"]
        self.document.stability_source[start:end] = state["stability_source"]
        if "stability_review_status" in state:
            self.document.stability_review_status[start:end] = state["stability_review_status"]
        if "stability_human_confidence" in state:
            self.document.stability_human_confidence[start:end] = state["stability_human_confidence"]

    def _push_undo_state(self, start: int, end: int, old_state: dict[str, np.ndarray]) -> None:
        self.undo_stack.append((start, end, old_state, None))
        if len(self.undo_stack) > 100:
            del self.undo_stack[:-100]
        self.redo_stack.clear()
        self._update_undo_buttons()

    def _sync_document_legacy_labels(self) -> None:
        self.document.sync_legacy_labels_from_tracks()

    def _sync_document_legacy_label_ranges(self, ranges) -> None:
        range_sync = getattr(self.document, "sync_legacy_label_range_from_tracks", None)
        if not callable(range_sync):
            self._sync_document_legacy_labels()
            return
        for start, end in ranges:
            range_sync(int(start), int(end))

    def _replace_tracks_from_legacy_labels(self) -> None:
        from labeling_tool.label_schema import migrate_legacy_labels_to_tracks

        tracks = migrate_legacy_labels_to_tracks(self.document.labels, self.document.confidence)
        self.document.engagement_labels = tracks.engagement
        self.document.engagement_confidence = tracks.engagement_confidence
        self.document.engagement_source = tracks.engagement_source
        self.document.engagement_review_status = tracks.engagement_review_status
        self.document.engagement_human_confidence = tracks.engagement_human_confidence
        self.document.stability_labels = tracks.stability
        self.document.stability_confidence = tracks.stability_confidence
        self.document.stability_source = tracks.stability_source
        self.document.stability_review_status = tracks.stability_review_status
        self.document.stability_human_confidence = tracks.stability_human_confidence

    def _update_undo_buttons(self) -> None:
        self.undo_button.setEnabled(bool(self.undo_stack))
        self.redo_button.setEnabled(bool(self.redo_stack))

    def can_undo(self) -> bool:
        return bool(self.document is not None and self.undo_stack)

    def can_redo(self) -> bool:
        return bool(self.document is not None and self.redo_stack)

    def _set_confidence_level(self, level: int) -> None:
        level = max(0, min(level, self.confidence_combo.count() - 1))
        self.confidence_combo.setCurrentIndex(level)

    def _reset_confidence_to_certain_after_label_if_needed(self, applied_confidence: float) -> None:
        combo = getattr(self, "confidence_combo", None)
        if combo is None or combo.count() <= 0 or combo.currentIndex() <= 0:
            return
        try:
            certain_confidence = float(combo.itemData(0))
            applied = float(applied_confidence)
        except (TypeError, ValueError):
            certain_confidence = None
            applied = None
        if certain_confidence is not None and applied is not None and abs(applied - certain_confidence) < 1e-9:
            return
        combo.setCurrentIndex(0)

    def _adjust_confidence(self, step: int) -> None:
        self._set_confidence_level(self.confidence_combo.currentIndex() + step)

    def undo(self) -> None:
        if self.document is None or not self.undo_stack:
            return
        start, end, old_labels, old_conf = self.undo_stack.pop()
        if isinstance(old_labels, dict):
            current_state = self._label_state_snapshot(start, end)
            self.redo_stack.append((start, end, current_state, None))
            self._restore_label_state(start, end, old_labels)
        else:
            current_labels = self.document.labels[start:end].copy()
            current_conf = self.document.confidence[start:end].copy()
            self.redo_stack.append((start, end, current_labels, current_conf))
            self.document.labels[start:end] = old_labels
            self.document.confidence[start:end] = old_conf
            self._replace_tracks_from_legacy_labels()
        self.document.dirty = True
        self.documentDirtyChanged.emit(True)
        self.invalidate_label_render_caches()
        self.refresh()
        self._update_undo_buttons()
        self.labelsChanged.emit()
        self.statusMessage.emit("Undo executed.")

    def redo(self) -> None:
        if self.document is None or not self.redo_stack:
            return
        start, end, redo_labels, redo_conf = self.redo_stack.pop()
        if isinstance(redo_labels, dict):
            current_state = self._label_state_snapshot(start, end)
            self.undo_stack.append((start, end, current_state, None))
            self._restore_label_state(start, end, redo_labels)
        else:
            current_labels = self.document.labels[start:end].copy()
            current_conf = self.document.confidence[start:end].copy()
            self.undo_stack.append((start, end, current_labels, current_conf))
            self.document.labels[start:end] = redo_labels
            self.document.confidence[start:end] = redo_conf
            self._replace_tracks_from_legacy_labels()
        self.document.dirty = True
        self.documentDirtyChanged.emit(True)
        self.invalidate_label_render_caches()
        self.refresh()
        self._update_undo_buttons()
        self.labelsChanged.emit()
        self.statusMessage.emit("Redo executed.")

    def _apply_label(self, label_id: int) -> None:
        self._apply_stability_label(label_id)

    def _apply_stability_label(self, label_id: int) -> None:
        if self.document is None:
            return
        self._ensure_annotation_metadata_arrays()
        ranges = self._current_label_application_ranges()
        if not ranges:
            return
        total_labelable = 0
        total_skipped = 0
        for range_start, range_end in ranges:
            engagement_slice = self.document.engagement_labels[range_start:range_end]
            labelable_mask = self._stability_labelable_mask_for_engagement(engagement_slice)
            total_labelable += int(np.sum(labelable_mask))
            total_skipped += int(np.sum(~labelable_mask))
        if total_labelable <= 0:
            self.statusMessage.emit(
                "Stability can only be set in "
                f"{self._stability_labelable_requirement_text()}."
            )
            return
        undo_start = min(start for start, _end in ranges)
        undo_end = max(end for _start, end in ranges)
        old_state = self._label_state_snapshot(undo_start, undo_end)
        self._push_undo_state(undo_start, undo_end, old_state)
        confidence = float(self.confidence_combo.currentData())
        human_level = self._current_human_confidence_level()
        total_promoted = 0
        for start, end in ranges:
            engagement_slice = self.document.engagement_labels[start:end]
            labelable_mask = self._stability_labelable_mask_for_engagement(engagement_slice)
            if not np.any(labelable_mask):
                continue
            review_status = self._review_status_for_label("stability", label_id, start, end)
            total_promoted += self._promote_unknown_engagement_for_stability(
                start,
                end,
                labelable_mask,
                confidence=confidence,
                human_level=human_level,
            )
            self.document.stability_labels[start:end][labelable_mask] = int(label_id)
            self.document.stability_confidence[start:end][labelable_mask] = confidence
            self.document.stability_source[start:end][labelable_mask] = LABEL_SOURCE_MANUAL_OVERRIDE
            self.document.stability_review_status[start:end][labelable_mask] = review_status[labelable_mask]
            self.document.stability_human_confidence[start:end][labelable_mask] = human_level
        self._sync_document_legacy_label_ranges(ranges)
        self.document.dirty = True
        self.documentDirtyChanged.emit(True)
        self.invalidate_label_render_caches()
        suffix_parts = []
        if total_skipped:
            suffix_parts.append(f"{total_skipped} samples with explicit non-cutting process skipped")
        if total_promoted:
            suffix_parts.append(f"{total_promoted} process samples set to Unknown Cutting")
        suffix = f" ({'; '.join(suffix_parts)})" if suffix_parts else ""
        target_text = "selected areas" if len(ranges) > 1 else "selection"
        self.statusMessage.emit(
            f"Stability '{STABILITY_LABELS.get(int(label_id), label_id)}' applied to {target_text}.{suffix}"
        )
        self._refresh_label_displays()
        self._sync_selection_visuals()
        self._update_status_text()
        self.labelsChanged.emit()
        self._reset_confidence_to_certain_after_label_if_needed(confidence)

    def _apply_engagement_label(self, label_id: int) -> None:
        if self.document is None:
            return
        self._ensure_annotation_metadata_arrays()
        ranges = self._current_label_application_ranges()
        if not ranges:
            return
        undo_start = min(start for start, _end in ranges)
        undo_end = max(end for _start, end in ranges)
        old_state = self._label_state_snapshot(undo_start, undo_end)
        self._push_undo_state(undo_start, undo_end, old_state)
        confidence = float(self.confidence_combo.currentData())
        human_level = self._current_human_confidence_level()
        transition_auto_filled = False
        for start, end in ranges:
            review_status = self._review_status_for_label("engagement", label_id, start, end)
            self.document.engagement_labels[start:end] = int(label_id)
            self.document.engagement_confidence[start:end] = confidence
            self.document.engagement_source[start:end] = LABEL_SOURCE_MANUAL_OVERRIDE
            self.document.engagement_review_status[start:end] = review_status
            self.document.engagement_human_confidence[start:end] = human_level
            if not is_cutting_engagement(label_id):
                self.document.stability_labels[start:end] = STABILITY_NA
                self.document.stability_confidence[start:end] = 0.0
                self.document.stability_source[start:end] = LABEL_SOURCE_UNKNOWN
                self.document.stability_review_status[start:end] = LABEL_REVIEW_UNREVIEWED
                self.document.stability_human_confidence[start:end] = HUMAN_CONFIDENCE_UNSET
            elif (
                is_auto_entry_exit_transition_enabled()
                and int(label_id)
                in {
                    ENGAGEMENT_MATERIAL_ENTRY,
                    ENGAGEMENT_MATERIAL_EXIT,
                }
            ):
                stability_review_status = self._review_status_for_label(
                    "stability",
                    STABILITY_TRANSITION,
                    start,
                    end,
                )
                self.document.stability_labels[start:end] = STABILITY_TRANSITION
                self.document.stability_confidence[start:end] = confidence
                self.document.stability_source[start:end] = LABEL_SOURCE_MANUAL_OVERRIDE
                self.document.stability_review_status[start:end] = stability_review_status
                self.document.stability_human_confidence[start:end] = human_level
                transition_auto_filled = True
        self._sync_document_legacy_label_ranges(ranges)
        self.document.dirty = True
        self.documentDirtyChanged.emit(True)
        self.invalidate_label_render_caches()
        suffix = " Stability Transition auto-filled." if transition_auto_filled else ""
        target_text = "selected areas" if len(ranges) > 1 else "selection"
        self.statusMessage.emit(
            f"Process '{ENGAGEMENT_LABELS.get(int(label_id), label_id)}' applied to {target_text}.{suffix}"
        )
        self._refresh_label_displays()
        self._sync_selection_visuals()
        self._update_status_text()
        self.labelsChanged.emit()
        self._reset_confidence_to_certain_after_label_if_needed(confidence)

    def _update_batch_controls(self) -> None:
        if self.document is None:
            return
        batch_idx = self._current_batch_index()
        if batch_idx is not None:
            old = self.batch_spin.blockSignals(True)
            self.batch_spin.setValue(batch_idx + 1)
            self.batch_spin.blockSignals(old)
        self._update_alternate_batch_controls()

    def _select_full_range(self) -> None:
        if self.document is None:
            return
        if not self._apply_selection(
            0,
            len(self.document.signal_x),
            selection_context="full range",
        ):
            return
        self.statusMessage.emit("Full range selected.")

    def _reset_selection(self) -> None:
        if self.document is None:
            return
        self._spectrogram_full_reset_pending = True
        selectable_batches = self._selectable_batch_ranges()
        if self.batch_mode_checkbox.isChecked() and selectable_batches:
            applied = self._apply_selection(
                *selectable_batches[0],
                selection_context="Reset selection",
            )
        else:
            applied = self._apply_selection(
                *self._get_initial_free_selection(),
                selection_context="Reset selection",
            )
        if not applied:
            return
        self._reset_plot_views(full_overview=True, reset_spectrogram_levels=True)
        self.statusMessage.emit("Selection reset.")

    def _focused_line_edit(self):
        widget = QtWidgets.QApplication.focusWidget()
        if isinstance(widget, QtWidgets.QLineEdit):
            return widget
        if isinstance(widget, QtWidgets.QAbstractSpinBox):
            return widget.lineEdit()
        return None

    def _clear_active_input(self) -> None:
        line_edit = self._focused_line_edit()
        if line_edit is not None:
            line_edit.clear()

    def _confidence_color(self, index: int) -> str:
        return CONFIDENCE_COLORS[max(0, min(index, len(CONFIDENCE_COLORS) - 1))]

    def _update_confidence_visual(self) -> None:
        color = self._confidence_color(self.confidence_combo.currentIndex())
        combo_palette = self.confidence_combo.palette()
        combo_palette.setColor(QtGui.QPalette.ButtonText, QtGui.QColor(color))
        combo_palette.setColor(QtGui.QPalette.Text, QtGui.QColor(color))
        combo_palette.setColor(QtGui.QPalette.WindowText, QtGui.QColor(color))
        self.confidence_combo.setPalette(combo_palette)
        self.confidence_state_label.setText(self.confidence_combo.currentText())
        label_palette = self.confidence_state_label.palette()
        label_palette.setColor(QtGui.QPalette.WindowText, QtGui.QColor(color))
        self.confidence_state_label.setPalette(label_palette)
        self.confidence_state_label.setStyleSheet("font-weight: 600;")

    def _cycle_interval_focus(self) -> None:
        if self.batch_mode_checkbox.isChecked():
            return
        current = QtWidgets.QApplication.focusWidget()
        start_edit = self.start_spin.lineEdit()
        end_edit = self.end_spin.lineEdit()
        if current in (start_edit, self.start_spin):
            end_edit.setFocus()
            end_edit.selectAll()
        elif current in (end_edit, self.end_spin):
            start_edit.setFocus()
            start_edit.selectAll()
        else:
            start_edit.setFocus()
            start_edit.selectAll()

    def _snap_selection(self) -> None:
        if self.document is None:
            return
        start, end = self.current_selection
        if self.batch_mode_checkbox.isChecked():
            if self.batch_selection_ranges:
                original_ranges = self._merge_selection_ranges(self.batch_selection_ranges)
                snapped_ranges = [
                    self._get_best_region_for_batch(range_start, range_end)
                    for range_start, range_end in original_ranges
                ]
                snapped_ranges = self._merge_selection_ranges(snapped_ranges)
                if not snapped_ranges:
                    self.statusMessage.emit("Snap canceled: no valid batch ranges selected.")
                    return
                self.batch_selection_ranges = snapped_ranges
                primary = snapped_ranges[0]
                if not self._apply_selection(
                    *primary,
                    selection_context="Snap",
                    preserve_batch_ranges=True,
                ):
                    return
                self.statusMessage.emit(
                    f"Snapped {len(original_ranges)} selected batch area(s) to nearest boundaries."
                )
                return
            new_start, new_end = self._get_best_region_for_batch(start, end)
        else:
            snap_action = get_free_mode_snap_action()
            if self.free_selection_anchor_idx is not None:
                old_anchor = int(self.free_selection_anchor_idx)
                if snap_action == "select_label_section":
                    new_start, new_end = self._get_region_bounds(old_anchor)
                    if not self._apply_selection(new_start, new_end, selection_context="Snap"):
                        return
                    self._clear_free_selection_anchor()
                    self.statusMessage.emit(
                        f"Selected label section: {new_start / self.document.fs:.4f}s - "
                        f"{new_end / self.document.fs:.4f}s"
                    )
                    return
                new_anchor = self._get_snap_target(old_anchor, mode="nearest")
                self._set_free_selection_anchor(
                    new_anchor,
                    deselect_selection=not self.selection_active,
                )
                self.statusMessage.emit(
                    f"Boundary snapped: {old_anchor / self.document.fs:.4f}s -> "
                    f"{new_anchor / self.document.fs:.4f}s"
                )
                return
            if snap_action == "select_label_section":
                center = (int(start) + int(end)) // 2
                new_start, new_end = self._get_region_bounds(center)
                if not self._apply_selection(new_start, new_end, selection_context="Snap"):
                    return
                self.statusMessage.emit(
                    f"Selected label section: {new_start / self.document.fs:.4f}s - "
                    f"{new_end / self.document.fs:.4f}s"
                )
                return
            new_start = self._get_snap_target(start, mode="nearest")
            new_end = self._get_snap_target(end, mode="nearest")
        if new_start == new_end:
            fallback = None if self.batch_mode_checkbox.isChecked() else self._same_region_snap_fallback(start, end)
            if fallback is None:
                self.statusMessage.emit("Snap canceled: start and end would be identical.")
                return
            new_start, new_end = fallback
        if new_start > new_end:
            new_start, new_end = new_end, new_start
        if not self._apply_selection(new_start, new_end, selection_context="Snap"):
            return
        self.statusMessage.emit(
            f"Snapped: {start / self.document.fs:.4f}s -> {new_start / self.document.fs:.4f}s, "
            f"{end / self.document.fs:.4f}s -> {new_end / self.document.fs:.4f}s"
        )

    def _handle_arrow_navigation(self, direction: str, modifier: str = "", *, shrink: bool = False) -> None:
        if self.document is None:
            return
        is_left = direction == "left"

        if self.batch_mode_checkbox.isChecked():
            batch_ranges = self._selectable_batch_ranges()
            if not batch_ranges:
                return
            start, end = self.current_selection
            batch_idx = self._batch_index_for_sample(start)
            max_batch = max(0, len(batch_ranges) - 1)
            if shrink and modifier == "":
                self._extend_batch_selection_with_shift_arrow(direction)
                return
            if shrink and modifier == "alt":
                if is_left:
                    new_start = self._get_snap_target(start, mode="previous")
                    new_end = end
                else:
                    new_start = start
                    new_end = self._get_snap_target(end, mode="next")
                if new_end > new_start:
                    self._apply_selection(
                        new_start,
                        new_end,
                        selection_context="Label-boundary extension",
                    )
                return
            if shrink and modifier == "ctrl":
                batch_start, batch_end = batch_ranges[batch_idx]
                new_start = 0 if is_left else batch_start
                new_end = batch_end if is_left else len(self.document.signal_x)
                self._apply_selection(
                    new_start,
                    new_end,
                    selection_context="File-boundary batch extension",
                )
                return
            if modifier == "ctrl":
                new_idx = 0 if is_left else max_batch
            elif modifier == "alt":
                region_start, region_end = self._get_region_bounds(start)
                target_sample = region_start if is_left else max(region_start, region_end - 1)
                new_idx = self._batch_index_for_sample(target_sample)
            else:
                new_idx = batch_idx - 1 if is_left else batch_idx + 1
            new_idx = max(0, min(new_idx, max_batch))
            self._apply_selection(*batch_ranges[new_idx])
            return

        start, end = self.current_selection
        new_start, new_end = start, end
        n_samples = len(self.document.signal_x)
        if self.free_selection_anchor_idx is not None:
            anchor = int(self.free_selection_anchor_idx)
            if modifier == "ctrl":
                target = 0 if is_left else n_samples
            elif modifier == "alt":
                target = self._get_snap_target(anchor, mode="previous" if is_left else "next")
            else:
                target = self._get_revolution_boundary_target(anchor, mode="previous" if is_left else "next")
            new_start, new_end = sorted((anchor, int(target)))
            if new_end <= new_start:
                return
            self._apply_selection(new_start, new_end, selection_context="Boundary shortcut")
            return
        if shrink:
            if modifier == "ctrl":
                candidate = (
                    self._get_one_revolution_end_from_start(start)
                    if is_left
                    else self._get_one_revolution_start_from_end(end)
                )
            elif modifier == "alt":
                candidate = (
                    self._get_snap_target(end, mode="previous")
                    if is_left
                    else self._get_snap_target(start, mode="next")
                )
            else:
                candidate = (
                    self._get_revolution_boundary_target(end, mode="previous")
                    if is_left
                    else self._get_revolution_boundary_target(start, mode="next")
                )
            if candidate <= start or candidate >= end:
                return
            if is_left:
                new_end = candidate
            else:
                new_start = candidate
        elif modifier == "ctrl":
            if is_left:
                new_start = 0
            else:
                new_end = n_samples
        elif modifier == "alt":
            if is_left:
                new_start = self._get_snap_target(start, mode="previous")
            else:
                new_end = self._get_snap_target(end, mode="next")
        else:
            if is_left:
                new_start = self._get_revolution_boundary_target(start, mode="previous")
            else:
                new_end = self._get_revolution_boundary_target(end, mode="next")

        if new_start >= new_end:
            return
        self._apply_selection(new_start, new_end)

    def _set_zoom_mode(self, mode: str) -> None:
        self.zoom_mode = mode
        self.zoom_mode_button.setText("Zoom: Rect" if mode == "rect" else "Zoom: Pan")
        self.overview_view.set_zoom_mode(mode)
        self.spectrogram_view.set_zoom_mode(mode)
        self.fft_view.set_zoom_mode(mode)
        self.orbit_view.set_zoom_mode(mode)

    def _toggle_zoom_mode(self) -> None:
        self._set_zoom_mode("rect" if self.zoom_mode == "pan" else "pan")
        self.statusMessage.emit("Zoom mode: rectangle" if self.zoom_mode == "rect" else "Zoom mode: pan")

    def _activate_zoom_mode(self) -> None:
        self._set_zoom_mode("rect")
        self.statusMessage.emit("Zoom mode: rectangle")

    def _activate_pan_mode(self) -> None:
        self._set_zoom_mode("pan")
        self.statusMessage.emit("Zoom mode: pan")

    def _home_view(self) -> None:
        if self.document is None:
            return
        self._reset_plot_views(full_overview=True)
        self.statusMessage.emit("View reset.")

    def _reset_plot_views(self, *, full_overview: bool, reset_spectrogram_levels: bool = False) -> None:
        if self.document is None:
            return
        if hasattr(self, "overview_view") and self.overview_view is not None:
            self.overview_view.reset_view(full_range=full_overview)
        if hasattr(self, "spectrogram_view") and self.spectrogram_view is not None:
            self.spectrogram_view.reset_view(reset_levels=reset_spectrogram_levels)
        if hasattr(self, "fft_view") and self.fft_view is not None and self.fft_view.isVisible():
            self.fft_view.reset_view()
        if hasattr(self, "orbit_view") and self.orbit_view is not None:
            self.orbit_view.reset_view()
        for plot in getattr(self, "time_views", {}).values():
            plot.reset_view()
        if hasattr(self, "overlay_view") and self.overlay_view is not None:
            self.overlay_view.reset_view()
        for plot in getattr(self, "fft_views", {}).values():
            plot.reset_view()

    def _zoom_to_selection(self) -> None:
        if self.document is None:
            return
        start, end = self.current_selection
        total_samples = len(self.document.signal_x)
        total_dur = total_samples / self.document.fs
        if self.batch_mode_checkbox.isChecked():
            batch_ranges = self._selectable_batch_ranges()
            if not batch_ranges:
                return
            batch_idx = self._current_batch_index() or 0
            left_idx = max(0, batch_idx - 10)
            right_idx = min(len(batch_ranges) - 1, batch_idx + 10)
            view_start = batch_ranges[left_idx][0] / self.document.fs
            view_end = batch_ranges[right_idx][1] / self.document.fs
        else:
            sel_len = (end - start) / self.document.fs
            half_len = sel_len / 2.0
            t_start = start / self.document.fs
            t_end = end / self.document.fs
            view_start = max(0.0, t_start - half_len)
            view_end = min(total_dur, t_end + half_len)
        self.overview_view.set_view_range(view_start, view_end)
        self.statusMessage.emit(f"Zoom to selection: {view_start:.4f}s - {view_end:.4f}s")

    def _toggle_zoom_persistency(self) -> None:
        next_mode = "off" if self.spectrogram_zoom_persist_mode == "y_only" else "y_only"
        self._set_spectrogram_zoom_persist_mode(next_mode)

    def _toggle_spectrogram_frequency_persistency(self, checked: bool) -> None:
        if checked:
            self._set_spectrogram_zoom_persist_mode("y_only")
            return
        if self.spectrogram_zoom_persist_mode == "y_only":
            self._set_spectrogram_zoom_persist_mode("off")
            return
        self._update_spectrogram_option_controls()

    def _toggle_spectrogram_full_persistency(self, checked: bool) -> None:
        if checked:
            self._set_spectrogram_zoom_persist_mode("full")
            return
        if self.spectrogram_zoom_persist_mode == "full":
            self._set_spectrogram_zoom_persist_mode("off")
            return
        self._update_spectrogram_option_controls()

    def _set_spectrogram_zoom_persist_mode(self, mode: str) -> None:
        mode = mode if mode in {"off", "y_only", "full"} else "off"
        if mode == self.spectrogram_zoom_persist_mode:
            self._update_spectrogram_option_controls()
            return
        self.spectrogram_zoom_persist_mode = mode
        self._update_spectrogram_option_controls()
        status_map = {
            "off": "OFF",
            "y_only": "Frequency range",
            "full": "Full zoom",
        }
        self.statusMessage.emit(f"Spectrogram-Zoom Persistence: {status_map[mode]}")

    def _set_fft_zoom_persist_mode(self, mode: str) -> None:
        mode = mode if mode in {"off", "x_only", "full"} else "off"
        if mode == self.fft_zoom_persist_mode:
            return
        self.fft_zoom_persist_mode = mode
        status_map = {
            "off": "OFF",
            "x_only": "Frequency range",
            "full": "Full zoom",
        }
        self.statusMessage.emit(f"FFT-Zoom Persistence: {status_map[mode]}")

    def _toggle_spectrogram_selection_overlay(self, checked: bool) -> None:
        enabled = set_spectrogram_selection_overlay_enabled(bool(checked))
        self.set_spectrogram_selection_overlay_enabled(enabled)
        self.statusMessage.emit(
            "Spectrogram selected interval: ON"
            if enabled
            else "Spectrogram selected interval: OFF"
        )

    def _update_spectrogram_option_controls(self) -> None:
        if hasattr(self, "spectrogram_freq_persist_checkbox"):
            blocker = QtCore.QSignalBlocker(self.spectrogram_freq_persist_checkbox)
            self.spectrogram_freq_persist_checkbox.setChecked(self.spectrogram_zoom_persist_mode == "y_only")
            del blocker
        if hasattr(self, "spectrogram_full_persist_checkbox"):
            blocker = QtCore.QSignalBlocker(self.spectrogram_full_persist_checkbox)
            self.spectrogram_full_persist_checkbox.setChecked(self.spectrogram_zoom_persist_mode == "full")
            del blocker
        if hasattr(self, "crosshair_sync_checkbox"):
            blocker = QtCore.QSignalBlocker(self.crosshair_sync_checkbox)
            self.crosshair_sync_checkbox.setChecked(self.crosshair_sync_enabled)
            del blocker
        if hasattr(self, "orbit_zoom_persist_checkbox"):
            blocker = QtCore.QSignalBlocker(self.orbit_zoom_persist_checkbox)
            self.orbit_zoom_persist_checkbox.setChecked(self.orbit_zoom_persist_enabled)
            del blocker
        if hasattr(self, "orbit_time_sync_checkbox"):
            blocker = QtCore.QSignalBlocker(self.orbit_time_sync_checkbox)
            self.orbit_time_sync_checkbox.setChecked(self.orbit_time_sync_enabled)
            del blocker

    def _toggle_crosshair_sync(self, checked: bool) -> None:
        self.crosshair_sync_enabled = bool(checked)
        if not self.crosshair_sync_enabled:
            if hasattr(self, "overview_view") and self.overview_view is not None:
                self.overview_view.clear_synced_time_cursor()
            if hasattr(self, "spectrogram_view") and self.spectrogram_view is not None:
                self.spectrogram_view.plot.clear_synced_time_cursor()
        self.statusMessage.emit(
            "Cursor synchronization: ON" if self.crosshair_sync_enabled else "Cursor synchronization: OFF"
        )

    def _sync_overview_cursor_from_spectrogram(self, x_value: float, _y_value: float) -> None:
        time_s = float(x_value)
        self._last_crosshair_time_s = time_s
        if self.crosshair_sync_enabled:
            self.overview_view.set_synced_time_cursor(time_s, label=f"t={time_s:.4f}s")
        self._set_label_tracks_time_cursor(time_s)
        self._update_label_tracks_hover_from_time(time_s)
        self._sync_orbit_marker_from_time(time_s)

    def _sync_spectrogram_cursor_from_overview(self, x_value: float, _y_value: float) -> None:
        time_s = float(x_value)
        self._last_crosshair_time_s = time_s
        if self.crosshair_sync_enabled:
            self.spectrogram_view.plot.set_synced_time_cursor(time_s, label=f"t={time_s:.4f}s")
        self._set_label_tracks_time_cursor(time_s)
        self._update_label_tracks_hover_from_time(time_s)
        self._sync_orbit_marker_from_time(time_s)

    def _clear_synced_time_cursors(self) -> None:
        self._last_crosshair_time_s = None
        if hasattr(self, "overview_view") and self.overview_view is not None:
            self.overview_view.clear_synced_time_cursor()
        if hasattr(self, "spectrogram_view") and self.spectrogram_view is not None:
            self.spectrogram_view.plot.clear_synced_time_cursor()
        label_tracks = self._label_tracks_widget()
        if label_tracks is not None:
            label_tracks.clear_synced_time_cursor()
        self._clear_label_tracks_hover_status()
        if hasattr(self, "orbit_view") and self.orbit_view is not None:
            self.orbit_view.clear_synced_time_marker()

    def _sync_orbit_marker_from_time(self, time_s: float) -> None:
        if not self.orbit_time_sync_enabled:
            return
        if not hasattr(self, "orbit_view") or self.orbit_view is None:
            return
        if not self._orbit_loaded or self._orbit_rendering:
            return
        if self._orbit_rendered_selection != self._selection_key():
            return
        if hasattr(self.orbit_view, "has_sync_marker_data") and not self.orbit_view.has_sync_marker_data():
            return
        if hasattr(self, "orbit_plot_panel") and not self.orbit_plot_panel.isVisible():
            return
        self.orbit_view.set_synced_time_marker(float(time_s), label=f"t={float(time_s):.4f}s")

    def _toggle_orbit_time_sync(self, checked: bool) -> None:
        self.orbit_time_sync_enabled = bool(checked)
        self._update_spectrogram_option_controls()
        if not self.orbit_time_sync_enabled:
            if hasattr(self, "orbit_view") and self.orbit_view is not None:
                self.orbit_view.clear_synced_time_marker()
        elif self._last_crosshair_time_s is not None:
            self._sync_orbit_marker_from_time(float(self._last_crosshair_time_s))
        self.statusMessage.emit(
            "Orbit time synchronization: ON"
            if self.orbit_time_sync_enabled
            else "Orbit time synchronization: OFF"
        )

    def _toggle_orbit_zoom_persistency(self, checked: bool) -> None:
        self.orbit_zoom_persist_enabled = bool(checked)
        self._update_spectrogram_option_controls()
        self.statusMessage.emit(
            "Orbit zoom persistence: ON" if self.orbit_zoom_persist_enabled else "Orbit zoom persistence: OFF"
        )

    def _activate_default_zoom_persistency(self) -> None:
        self._toggle_full_zoom_persistency()

    def _toggle_full_zoom_persistency(self) -> None:
        active = (
            self.spectrogram_zoom_persist_mode == "full"
            and self.fft_zoom_persist_mode == "full"
            and bool(self.orbit_zoom_persist_enabled)
        )
        if active:
            self.spectrogram_zoom_persist_mode = "full"
            self.fft_zoom_persist_mode = "off"
            self.orbit_zoom_persist_enabled = False
            self._update_spectrogram_option_controls()
            self.statusMessage.emit("Full zoom persistence: spectrogram kept, FFT and orbit off")
            return

        self.spectrogram_zoom_persist_mode = "full"
        self.fft_zoom_persist_mode = "full"
        self.orbit_zoom_persist_enabled = True
        self._update_spectrogram_option_controls()
        self.statusMessage.emit("Full zoom persistence: spectrogram, FFT, and orbit")

    def _toggle_segment_statistics(self) -> None:
        window = self.window()
        if hasattr(window, "toggle_segment_statistics_for_page"):
            window.toggle_segment_statistics_for_page(self)
            return
        dialog = getattr(self, "_segment_stats_dialog", None)
        if dialog is not None and dialog.isVisible():
            close_segment_statistics_dialog(self)
            return
        show_segment_statistics_dialog(
            self,
            self.document,
            self.current_selection,
            label_track=self.active_label_track,
        )

    def _show_segment_statistics(self) -> None:
        window = self.window()
        if hasattr(window, "show_segment_statistics_for_page"):
            window.show_segment_statistics_for_page(self)
            return
        show_segment_statistics_dialog(
            self,
            self.document,
            self.current_selection,
            label_track=self.active_label_track,
        )

    def _build_shortcut_bindings(self) -> list[tuple[str, object]]:
        bindings: list[tuple[str, object]] = [
            ("Left", lambda: self._handle_arrow_navigation("left")),
            ("Right", lambda: self._handle_arrow_navigation("right")),
            ("Shift+Left", lambda: self._handle_arrow_navigation("left", shrink=True)),
            ("Shift+Right", lambda: self._handle_arrow_navigation("right", shrink=True)),
            ("Alt+Left", lambda: self._handle_arrow_navigation("left", "alt")),
            ("Alt+Right", lambda: self._handle_arrow_navigation("right", "alt")),
            ("Shift+Alt+Left", lambda: self._handle_arrow_navigation("left", "alt", shrink=True)),
            ("Shift+Alt+Right", lambda: self._handle_arrow_navigation("right", "alt", shrink=True)),
            ("Ctrl+Left", lambda: self._handle_arrow_navigation("left", "ctrl")),
            ("Ctrl+Right", lambda: self._handle_arrow_navigation("right", "ctrl")),
            ("Shift+Ctrl+Left", lambda: self._handle_arrow_navigation("left", "ctrl", shrink=True)),
            ("Shift+Ctrl+Right", lambda: self._handle_arrow_navigation("right", "ctrl", shrink=True)),
            ("Meta+Left", lambda: self._handle_arrow_navigation("left", "ctrl")),
            ("Meta+Right", lambda: self._handle_arrow_navigation("right", "ctrl")),
            ("Shift+Meta+Left", lambda: self._handle_arrow_navigation("left", "ctrl", shrink=True)),
            ("Shift+Meta+Right", lambda: self._handle_arrow_navigation("right", "ctrl", shrink=True)),
            ("Up", lambda: self._adjust_confidence(-1)),
            ("Down", lambda: self._adjust_confidence(1)),
            ("Ctrl+A", self._select_full_range),
            ("Meta+A", self._select_full_range),
            ("Tab", self._cycle_interval_focus),
            ("Shift+Tab", self._cycle_interval_focus),
            ("F2", self._cycle_interval_focus),
            ("Escape", self._reset_selection),
            ("Ctrl+Backspace", self._clear_active_input),
            ("Meta+Backspace", self._clear_active_input),
            ("Ctrl+Delete", self._clear_active_input),
            ("Meta+Delete", self._clear_active_input),
            ("S", self._snap_selection),
            ("I", self._toggle_segment_statistics),
            ("F", self._activate_zoom_mode),
            ("P", self._activate_pan_mode),
            ("X", lambda: self._show_only_dashboard_axis("x")),
            ("Y", lambda: self._show_only_dashboard_axis("y")),
            ("Z", lambda: self._show_only_dashboard_axis("z")),
            ("U", self._toggle_full_zoom_persistency),
            (
                "Shift+U",
                lambda: self._set_spectrogram_zoom_persist_mode(
                    "off" if self.spectrogram_zoom_persist_mode == "full" else "full"
                ),
            ),
            ("H", self._home_view),
            ("L", self._zoom_to_selection),
            ("B", self._toggle_label_boundary_mode),
            ("M", lambda: self.batch_mode_checkbox.toggle()),
            ("N", self._jump_to_next_review_item),
            ("T", self._cycle_active_label_track),
            ("A", self._swap_with_cached_selection),
            ("C", self._confirm_current_selection_auto_labels),
        ]
        stability_key_map = {
            "1": STABILITY_STABLE,
            "2": STABILITY_TRANSITION,
            "3": STABILITY_CHATTER,
        }
        for key, label_id in stability_key_map.items():
            bindings.append((key, lambda current=label_id: self._apply_label(current)))
        engagement_key_map = {
            "Shift+1": ENGAGEMENT_OUTSIDE_MATERIAL,
            "Shift+2": ENGAGEMENT_MATERIAL_ENTRY,
            "Shift+3": ENGAGEMENT_MATERIAL_EXIT,
            "Shift+4": ENGAGEMENT_UNKNOWN_CUTTING,
            "Shift+5": ENGAGEMENT_STEADY,
            "Shift+6": ENGAGEMENT_VARYING,
            "Shift+7": ENGAGEMENT_SPINDLE_OFF,
        }
        for key, label_id in engagement_key_map.items():
            bindings.append((key, lambda current=label_id: self._apply_engagement_label(current)))
        return bindings

    def _install_shortcuts_on(
        self,
        target: QtWidgets.QWidget,
        *,
        context: QtCore.Qt.ShortcutContext,
    ) -> list[QtGui.QShortcut]:
        shortcuts: list[QtGui.QShortcut] = []
        for sequence, callback in self._build_shortcut_bindings():
            shortcut = QtGui.QShortcut(QtGui.QKeySequence(sequence), target)
            shortcut.setContext(context)
            shortcut.activated.connect(callback)
            shortcuts.append(shortcut)
        return shortcuts

    def attach_detached_shortcuts(self, target: QtWidgets.QWidget) -> None:
        if getattr(target, "_dashboard_page_shortcuts_installed", False):
            return
        setattr(
            target,
            "_dashboard_page_shortcuts",
            self._install_shortcuts_on(target, context=QtCore.Qt.WindowShortcut),
        )
        setattr(target, "_dashboard_page_shortcuts_installed", True)

    def _install_shortcuts(self) -> None:
        self._shortcuts = self._install_shortcuts_on(
            self,
            context=QtCore.Qt.WidgetWithChildrenShortcut,
        )
        self._update_undo_buttons()
