# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Spectrogram widget based on PyQtGraph."""

from __future__ import annotations

from collections import OrderedDict

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from labeling_tool.services.frequency_guide_service import build_spectrogram_guides
from labeling_tool.services.signal_processing_service import (
    RelativeSpectrogramResult,
    build_relative_spectrogram_db,
    build_spectrogram_cache_key,
    compute_spectrogram,
    get_cached_spectrogram,
    symmetric_relative_db_levels,
)
from labeling_tool.runtime_config import (
    get_spectrogram_color_scale_mode,
    get_spectrogram_fixed_db_levels,
    set_spectrogram_color_scale_mode,
    set_spectrogram_fixed_db_levels,
)
from labeling_tool.ui.constants import (
    OVERVIEW_SELECTION_BOUNDARY_WIDTH,
    OVERVIEW_SELECTION_BRUSH_ALPHA,
    OVERVIEW_SELECTION_COLOR,
    PLACEHOLDER_TEXT_COLOR,
    SPECTROGRAM_GUIDE_LINE_WIDTH,
)
from labeling_tool.ui.debug import qt_debug
from labeling_tool.ui.widgets.harmonic_guide_layer import (
    HarmonicGuideLayer,
    build_batched_track_geometry,
    harmonic_layers_items,
    harmonic_track_group_cache_key,
)
from labeling_tool.ui.plot_title_utils import (
    frequency_grid_details,
    join_title_details,
)
from labeling_tool.ui.widgets.plot_utils import (
    pyqtgraph_data_viewport_x_bounds,
    target_points_for_viewport,
)
from labeling_tool.ui.widgets.tracking_plot_widget import TrackingPlotWidget


# A figure export samples the same short time transform more finely than the
# screen does: printed at the width of a page, the display grid is blocky. The
# window is unchanged, so this is a finer sampling of the same analysis, not a
# different one. The caps keep a long measurement from producing a sidecar of
# hundreds of megabytes.
FIGURE_EXPORT_OVERLAP_FRACTION = 0.9
FIGURE_EXPORT_NFFT_FACTOR = 2
FIGURE_EXPORT_MAX_TIME_BINS = 4000
# One sample per revolution is plenty for a guide line a few centimetres long.
FIGURE_EXPORT_MAX_GUIDE_POINTS = 2000

SPECTROGRAM_FREQUENCY_LIMIT_PRESETS_HZ = (
    2500.0,
    5000.0,
    10000.0,
    15000.0,
    20000.0,
    25000.0,
)


class SpectrogramWidget(QtWidgets.QWidget):
    """Render one acceleration-axis spectrogram with user-selectable bandwidth.

    The default display ceiling is the Nyquist frequency of the loaded signal.
    Lower presets remain available from the plot context menu for focused
    low-frequency inspection.  The selected ceiling is used consistently for
    the rendered image, the Y axis, and harmonic guide lines.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.document = None
        self.axis = "x"
        self.selection = (0, 1)
        self._focus_selection = False
        self._user_level_override: tuple[float, float] | None = None
        self._current_auto_levels: tuple[float, float] | None = None
        self._color_scale_mode = get_spectrogram_color_scale_mode()
        self._fixed_db_levels = get_spectrogram_fixed_db_levels()
        self._suppress_level_tracking = False
        self._selection_overlay_visible = True
        self._pending_anchor_idx: int | None = None
        self._selection_region: pg.LinearRegionItem | None = None
        self._pending_anchor_line: pg.InfiniteLine | None = None
        self._frequency_limit_hz: float | None = None
        self._image_ready = False
        self._frequency_guide_items: list[object] = []
        self._frequency_guide_layers: dict[str, HarmonicGuideLayer] = {}
        self._last_valid_view_range: tuple[
            tuple[float, float],
            tuple[float, float],
        ] | None = None
        self._plot_x_bounds: tuple[int, int] | None = None
        self._absolute_display_image: np.ndarray | None = None
        self._display_image: np.ndarray | None = None
        self._display_times_s: np.ndarray | None = None
        self._display_freqs_hz: np.ndarray | None = None
        self._relative_reference_time_range_s: tuple[float, float] | None = None
        self._relative_reference_item: pg.LinearRegionItem | None = None
        self._relative_reference_spectrum_db: np.ndarray | None = None
        self._relative_mode_enabled = False
        self._relative_selection_active = False
        self._relative_drag_anchor_s: float | None = None
        self._relative_drag_current_s: float | None = None
        self._relative_auto_levels: tuple[float, float] | None = None
        self._relative_user_level_override: tuple[float, float] | None = None
        self._relative_render_cache_key: tuple[object, ...] | None = None
        self._relative_render_cache: RelativeSpectrogramResult | None = None
        self._spectrogram_title_details: list[str] = []
        self._right_axis_width = 0
        self._viewport_adjust_pending = False
        self.cache = OrderedDict()
        self.setMinimumWidth(0)
        self.setMinimumHeight(0)
        self.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        self.plot = TrackingPlotWidget(mouse_rate_limit_hz=60)
        self.plot.setObjectName("spectrogram_plot")
        self.plot.set_legend_config_key("spectrogram_plot")
        self.plot.setLabel("bottom", "Time", units="s")
        self.plot.setLabel("left", "Frequency", units="Hz")
        self.plot.getAxis("left").enableAutoSIPrefix(False)
        self.plot.getAxis("bottom").enableAutoSIPrefix(False)
        self.plot.plotItem.showAxis("right", True)
        right_axis = self.plot.plotItem.getAxis("right")
        right_axis.setWidth(0)
        right_axis.setStyle(showValues=False, tickLength=0)
        right_axis.setPen(pg.mkPen(None))
        self.plot.set_coordinate_formatter(self._format_coordinate)
        self.plot.set_reset_view_handler(lambda: self.reset_view())
        self.plot.add_context_menu_builder(self._add_frequency_limit_context_menu)
        self.plot.add_context_menu_builder(self._add_relative_comparison_context_menu)
        self.plot.add_context_menu_builder(self._add_color_scale_context_menu)
        self.plot.installEventFilter(self)
        self.plot.viewport().installEventFilter(self)
        self._frequency_guide_refresh_timer = QtCore.QTimer(self)
        self._frequency_guide_refresh_timer.setSingleShot(True)
        self._frequency_guide_refresh_timer.setInterval(60)
        self._frequency_guide_refresh_timer.timeout.connect(
            self._refresh_frequency_guides_for_current_view
        )
        self.plot.plotItem.vb.sigRangeChanged.connect(self._on_spectrogram_view_changed)
        layout.addWidget(self.plot)

        self._absolute_color_map = pg.colormap.get("viridis")
        self._relative_color_map = pg.ColorMap(
            [0.0, 0.5, 1.0],
            [
                (49, 54, 149, 255),
                (247, 247, 247, 255),
                (165, 0, 38, 255),
            ],
        )
        self.image_item = pg.ImageItem()
        self.plot.addItem(self.image_item)
        self.color_bar = pg.ColorBarItem(values=(0, 1), colorMap=self._absolute_color_map)
        self.color_bar.setImageItem(self.image_item, insert_in=self.plot.getPlotItem())
        self.color_bar.sigLevelsChangeFinished.connect(self._on_color_bar_levels_changed)
        self.plot.set_figure_data_provider(self._figure_data_payload)

    def _figure_data_payload(self) -> dict:
        """Contribute the rendered image to the plot's figure export.

        The spectrogram is an ``ImageItem``, not a set of curves, so the generic
        harvest in ``TrackingPlotWidget.figure_data`` finds nothing to export.
        This is called only when an export is triggered -- the render path never
        touches it -- which is what makes it affordable to compute the level
        array on a finer grid here than the screen needs.
        """

        if self._display_image is None or self._display_times_s is None:
            return {}

        relative = bool(
            self._relative_mode_enabled
            and self._relative_reference_time_range_s is not None
        )
        image, times, frequencies, resolution = self._figure_export_arrays(relative=relative)
        if image is None:
            return {}

        levels = self._selected_level_range() or self._current_auto_levels
        guides = self._figure_export_guides()
        payload = {
            "image": {
                # Stored as (time, frequency), matching the on-screen array.
                "shape": [int(image.shape[0]), int(image.shape[1])],
                "value_label": "ΔdB" if relative else "dB",
                "levels": [float(levels[0]), float(levels[1])] if levels else None,
                "relative": relative,
                "reference_time_range_s": (
                    list(self._relative_reference_time_range_s) if relative else None
                ),
                "resolution": resolution,
                # What the tool itself puts on screen, so a figure can be an
                # accurate picture of it rather than a similar one.
                "tool_colormap": "relative_blue_white_red" if relative else "viridis",
            },
            "arrays": {
                "image": np.asarray(image, dtype=np.float32),
                "times_s": np.asarray(times, dtype=float),
                "frequencies_hz": np.asarray(frequencies, dtype=float),
            },
        }
        if guides:
            payload["guides"] = guides
        return payload

    def _figure_export_arrays(self, *, relative: bool):
        """The level array for an export, on a finer grid where that is possible.

        Falls back to exactly what is on screen when the signal is not at hand
        or the finer transform fails: a figure from the display grid is better
        than no figure.
        """

        fine = self._recomputed_export_image(relative=relative)
        if fine is not None:
            return (*fine, "fine")
        return (
            self._display_image,
            self._display_times_s,
            self._display_freqs_hz,
            "display",
        )

    def _recomputed_export_image(self, *, relative: bool):
        if self.document is None:
            return None
        try:
            signal = self.document.get_axis_signal(self.axis)
        except Exception:
            return None
        if signal is None or len(signal) <= 50:
            return None
        try:
            f_spec, t_spec, sxx_db = compute_spectrogram(
                signal,
                self.document.fs,
                overlap_fraction=FIGURE_EXPORT_OVERLAP_FRACTION,
                nfft_factor=FIGURE_EXPORT_NFFT_FACTOR,
                max_time_bins=FIGURE_EXPORT_MAX_TIME_BINS,
            )
        except Exception:
            return None

        mask = f_spec <= self._display_max_frequency_hz()
        if not np.any(mask):
            return None
        # No padding up to the round display ceiling: that row of floor values
        # is there to fill the on-screen axis, and the renderer sets its own
        # limits anyway.
        image = np.ascontiguousarray(sxx_db[mask, :].T)
        times = np.asarray(t_spec, dtype=float)
        frequencies = np.asarray(f_spec[mask], dtype=float)
        if image.size == 0:
            return None

        if relative:
            result = build_relative_spectrogram_db(
                image,
                times,
                frequencies,
                reference_time_range_s=tuple(self._relative_reference_time_range_s),
            )
            if result is None:
                return None
            image = result.image_db
        return (image, times, frequencies)

    def _figure_export_guides(self) -> dict:
        """The tooth and spindle guide lines, with the visibility they have here.

        The report figure should be able to show exactly the lines the tool was
        showing -- and to leave them out again, which is why every group travels
        with its own switch rather than being baked into the image.
        """

        if self.document is None:
            return {}
        max_freq_hz = float(self._display_max_frequency_hz())
        try:
            guide_spec = build_spectrogram_guides(
                getattr(self.document, "smoothed_tooth_frequency_profile", None)
                or getattr(self.document, "tooth_frequency_profile", None),
                rpm=getattr(self.document, "rpm", None),
                num_teeth=getattr(self.document, "num_teeth", 0),
                max_freq=max_freq_hz,
            )
        except Exception:
            return {}

        groups = []
        for group in guide_spec.get("groups", []):
            batch = group.get("track_batch")
            if not isinstance(batch, dict):
                continue
            state_key = str(group.get("state_key") or group.get("legend_label") or "")
            orders = [int(value) for value in np.asarray(batch.get("orders", []), dtype=int)]
            if not orders:
                continue
            entry = {
                "label": str(group.get("legend_label") or ""),
                "state_key": state_key,
                "color": str(group.get("legend_color") or "#555555"),
                "visible": self.plot.legend_state_for(
                    state_key, default=bool(group.get("checked", True))
                ),
                "orders": orders,
            }
            base_freqs = np.asarray(batch.get("base_freqs", []), dtype=float)
            times = batch.get("times")
            if str(batch.get("mode")) == "dynamic" and times is not None:
                times = np.asarray(times, dtype=float)
                step = max(1, int(np.ceil(times.size / FIGURE_EXPORT_MAX_GUIDE_POINTS)))
                entry["times_s"] = [float(value) for value in times[::step]]
                entry["base_frequencies_hz"] = [float(value) for value in base_freqs[::step]]
            elif base_freqs.size:
                entry["base_frequency_hz"] = float(base_freqs[0])
            else:
                continue
            groups.append(entry)

        if not groups:
            return {}
        return {"axis": "y", "max_frequency_hz": max_freq_hz, "groups": groups}

    def set_document(self, document, *, refresh: bool = True) -> None:
        self._reset_frequency_guide_layers()
        self._reset_relative_comparison(clear_reference=True, render=False)
        self.document = document
        self._focus_selection = False
        self._user_level_override = None
        self._current_auto_levels = None
        self._last_valid_view_range = None
        self._absolute_display_image = None
        self._display_image = None
        self._display_times_s = None
        self._display_freqs_hz = None
        self._spectrogram_title_details = []
        self._frequency_limit_hz = None
        self._image_ready = False
        self._frequency_guide_items = []
        self.cache.clear()
        if refresh:
            self.refresh()

    def sizeHint(self):  # noqa: N802
        return QtCore.QSize(520, 300)

    def set_maximizable_panel(self, panel) -> None:
        self.plot.set_maximizable_panel(panel)

    def _cache_key_for_axis(self, axis: str | None = None):
        if self.document is None:
            return None
        axis_key = (axis or self.axis or "x").lower()
        signal = self.document.get_axis_signal(axis_key)
        if signal is None or len(signal) <= 50:
            return None
        return build_spectrogram_cache_key(axis_key, signal, self.document.fs)

    def has_cached_spectrogram(self, axis: str | None = None) -> bool:
        cache_key = self._cache_key_for_axis(axis)
        return bool(cache_key is not None and cache_key in self.cache)

    def store_cached_spectrogram(self, axis: str, spec) -> None:
        cache_key = self._cache_key_for_axis(axis)
        if cache_key is None or spec is None:
            return
        self.cache[cache_key] = spec
        self.cache.move_to_end(cache_key)
        while len(self.cache) > 3:
            self.cache.popitem(last=False)

    def set_axis(
        self,
        axis: str,
        *,
        preserve_x_range: bool = False,
        preserve_y_range: bool = False,
    ) -> None:
        if axis == self.axis:
            return
        self._reset_relative_comparison(clear_reference=True, render=False)
        self.axis = axis
        self._image_ready = False
        self.refresh(preserve_x_range=preserve_x_range, preserve_y_range=preserve_y_range)

    def set_selection(
        self,
        selection: tuple[int, int],
        *,
        focus_selection: bool = True,
        preserve_x_range: bool = False,
        preserve_y_range: bool = False,
    ) -> None:
        self.selection = selection
        self._focus_selection = bool(focus_selection)
        if self.document is not None and self._image_ready:
            previous_view = self._capture_view_range() if (preserve_x_range or preserve_y_range) else None
            self._apply_view_and_overlays(
                previous_view=previous_view,
                preserve_x_range=preserve_x_range,
                preserve_y_range=preserve_y_range,
            )
            return
        self.refresh(preserve_x_range=preserve_x_range, preserve_y_range=preserve_y_range)

    def set_selection_overlay_visible(self, visible: bool) -> None:
        self._selection_overlay_visible = bool(visible)
        self._sync_selection_overlay()

    def set_pending_anchor(self, sample_idx: int | None) -> None:
        self._pending_anchor_idx = None if sample_idx is None else int(sample_idx)
        self._sync_selection_overlay()

    def show_full_range(self) -> None:
        self._focus_selection = False
        self.refresh()

    def reset_view(self, *, reset_levels: bool = False) -> None:
        if self.document is None:
            return
        self._focus_selection = False
        display_max_hz = self._display_max_frequency_hz()
        self.plot.setXRange(0.0, float(self.document.total_duration_s), padding=0.0)
        self.plot.setYRange(0.0, display_max_hz, padding=0.0)
        self.plot.enableAutoRange(axis="x", enable=False)
        self.plot.enableAutoRange(axis="y", enable=False)
        if reset_levels:
            self._user_level_override = None
            if self._current_auto_levels is not None:
                self._apply_level_selection(self._current_auto_levels)

    def set_time_view_range(self, start_s: float, end_s: float) -> None:
        if self.document is None:
            return
        x0 = float(start_s)
        x1 = float(end_s)
        if not np.isfinite(x0) or not np.isfinite(x1):
            return
        if x1 <= x0:
            return
        self._focus_selection = False
        try:
            current_x0, current_x1 = self.plot.viewRange()[0]
        except Exception:
            current_x0, current_x1 = None, None
        if (
            current_x0 is not None
            and abs(float(current_x0) - x0) <= 1e-9
            and abs(float(current_x1) - x1) <= 1e-9
        ):
            self._queue_viewport_axis_adjustment()
            return
        self.plot.setXRange(x0, x1, padding=0.0)
        self.plot.enableAutoRange(axis="x", enable=False)
        self._draw_frequency_guides(x0, x1)
        self._sync_selection_overlay()
        self._queue_viewport_axis_adjustment()

    def set_plot_viewport_x_bounds(self, left: int, right: int) -> None:
        next_bounds = (int(left), int(right))
        if next_bounds == self._plot_x_bounds:
            return
        self._plot_x_bounds = next_bounds
        self._queue_viewport_axis_adjustment()

    def reset_plot_viewport_alignment(self) -> None:
        """Discard stale axis widths after a dashboard splitter layout change."""
        self._right_axis_width = 0
        right_axis = self.plot.plotItem.getAxis("right")
        if int(round(right_axis.width())) != 0:
            right_axis.setWidth(0)
        self._queue_viewport_axis_adjustment()

    def data_viewport_x_bounds(self) -> tuple[int, int] | None:
        return pyqtgraph_data_viewport_x_bounds(self.plot)

    def refresh(self, *, preserve_x_range: bool = False, preserve_y_range: bool = False) -> None:
        previous_view = self._capture_view_range() if (preserve_x_range or preserve_y_range) else None
        self._image_ready = False
        self.plot.clear_plot()
        self._frequency_guide_items = []
        self._absolute_display_image = None
        self._display_image = None
        self._display_times_s = None
        self._display_freqs_hz = None
        self._spectrogram_title_details = []
        self.plot.addItem(self.image_item)
        if self.document is None:
            self._clear_selection_overlay()
            self.plot.setTitle("Spectrogram")
            return

        signal = self.document.get_axis_signal(self.axis)
        if signal is None or len(signal) <= 50:
            self.plot.setTitle(f"Spectrogram {self.axis.upper()} not available")
            return

        spec = get_cached_spectrogram(self.cache, self.axis, signal, self.document.fs)
        if spec is None:
            self.plot.setTitle("No spectrogram data available")
            return

        f_spec, t_spec, sxx_db = spec
        self._spectrogram_title_details = frequency_grid_details(
            f_spec,
            t_spec,
            include_window=True,
        )
        display_max_hz = self._display_max_frequency_hz()
        mask = f_spec <= display_max_hz
        image = np.ascontiguousarray(sxx_db[mask, :].T)
        qt_debug(
            "spectrogram",
            (
                f"axis={self.axis}, fs={self.document.fs:.1f}, "
                f"f_limit={display_max_hz:.1f}, "
                f"f_max_raw={float(f_spec[-1]):.1f}, f_max_masked={float(f_spec[mask][-1]) if mask.any() else -1:.1f}, "
                f"selection=({self.selection[0]}, {self.selection[1]}), focus={self._focus_selection}"
            ),
            throttle_key=f"refresh-{self.axis}",
            min_interval_s=0.5,
        )
        if image.size == 0:
            self.plot.setTitle("No spectrogram data in the target range")
            return

        vmin = float(image.min())
        vmax = float(image.max())
        self._current_auto_levels = (vmin, vmax)
        y_masked = f_spec[mask]
        if len(y_masked) > 1 and y_masked[-1] < display_max_hz:
            dy = (y_masked[-1] - y_masked[0]) / max(len(y_masked) - 1, 1)
            dy = max(dy, 1e-9)
            pad_rows = int(max(0, round((display_max_hz - y_masked[-1]) / dy)))
            if pad_rows > 0:
                image = np.hstack([image, np.full((image.shape[0], pad_rows), vmin)])
                y_extension = y_masked[-1] + dy * np.arange(1, pad_rows + 1, dtype=float)
                y_masked = np.concatenate([y_masked, y_extension])
        self._absolute_display_image = np.ascontiguousarray(image)
        self._display_times_s = np.asarray(t_spec, dtype=float)
        self._display_freqs_hz = np.asarray(y_masked, dtype=float)
        self._relative_render_cache_key = None
        self._relative_render_cache = None
        self._image_ready = True
        self._render_current_spectrogram_image()

        if len(t_spec) > 1:
            dx = float((t_spec[-1] - t_spec[0]) / max(len(t_spec) - 1, 1))
        else:
            dx = max(float(self.document.total_duration_s), 1e-9)
        if len(y_masked) > 1:
            dy = float((y_masked[-1] - y_masked[0]) / max(len(y_masked) - 1, 1))
        else:
            dy = float(display_max_hz)
        self.image_item.resetTransform()
        self.image_item.setRect(
            QtCore.QRectF(
                float(t_spec[0]) if len(t_spec) > 0 else 0.0,
                float(y_masked[0]) if len(y_masked) > 0 else 0.0,
                max(dx * max(image.shape[0], 1), 1e-9),
                max(dy * max(image.shape[1], 1), 1e-9),
            )
        )

        self._apply_view_and_overlays(
            previous_view=previous_view,
            preserve_x_range=preserve_x_range,
            preserve_y_range=preserve_y_range,
        )

    def _apply_view_and_overlays(
        self,
        *,
        previous_view: tuple[tuple[float, float], tuple[float, float]] | None = None,
        preserve_x_range: bool = False,
        preserve_y_range: bool = False,
    ) -> None:
        if self.document is None:
            return
        display_max_hz = self._display_max_frequency_hz()
        start_s = self.selection[0] / self.document.fs
        end_s = self.selection[1] / self.document.fs
        if previous_view is not None:
            (x_prev0, x_prev1), (y_prev0, y_prev1) = previous_view
            total_duration = float(self.document.total_duration_s)
            if preserve_x_range:
                x0 = max(0.0, min(float(x_prev0), total_duration))
                x1 = min(float(x_prev1), total_duration)
                if x1 <= x0:
                    x0, x1 = 0.0, total_duration
            elif self._focus_selection:
                x0, x1 = start_s, end_s
            else:
                x0, x1 = 0.0, float(self.document.total_duration_s)

            if preserve_y_range:
                y0 = max(0.0, min(float(y_prev0), display_max_hz))
                y1 = min(float(y_prev1), display_max_hz)
                if y1 <= y0:
                    y0, y1 = 0.0, display_max_hz
            else:
                y0, y1 = 0.0, display_max_hz
        elif self._focus_selection:
            x0, x1 = start_s, end_s
            y0, y1 = 0.0, display_max_hz
        else:
            x0, x1 = 0.0, float(self.document.total_duration_s)
            y0, y1 = 0.0, display_max_hz
        self.plot.setXRange(x0, x1, padding=0.0)
        self.plot.setYRange(y0, y1, padding=0.0)
        self.plot.enableAutoRange(axis="x", enable=False)
        self.plot.enableAutoRange(axis="y", enable=False)
        self._draw_frequency_guides(x0, x1)
        self._sync_selection_overlay()
        self._sync_relative_reference_overlay()
        self._update_spectrogram_title()

    def show_deferred_state(
        self,
        title: str = "Spectrogram paused",
        *,
        action_text: str | None = None,
        action_callback=None,
    ) -> None:
        self._image_ready = False
        self.plot.clear_plot()
        self.plot.setLabel("bottom", "")
        self.plot.setLabel("left", "")
        self.plot.getAxis("left").enableAutoSIPrefix(False)
        self.plot.getAxis("bottom").enableAutoSIPrefix(False)
        self.plot.setTitle(title)
        self.plot.setXRange(0.0, 1.0, padding=0.0)
        self.plot.setYRange(0.0, 1.0, padding=0.0)
        self.plot.enableAutoRange(axis="x", enable=False)
        self.plot.enableAutoRange(axis="y", enable=False)
        placeholder = pg.TextItem(
            "Large Selection\nLoad details manually",
            color=PLACEHOLDER_TEXT_COLOR,
            anchor=(0.5, 0.5),
        )
        placeholder.setPos(0.5, 0.5)
        self.plot.addItem(placeholder)
        self._focus_selection = False
        self._frequency_guide_items = []
        self._cancel_relative_reference_selection()
        self._remove_relative_reference_overlay()
        self._clear_selection_overlay()
        if action_text and callable(action_callback):
            self.plot.set_center_action(action_text, action_callback)

    def set_zoom_mode(self, mode: str) -> None:
        self.plot.set_mouse_mode(mode)

    def eventFilter(self, watched, event):  # noqa: N802
        """Capture a temporary reference drag without changing normal plot behavior."""

        if self._relative_selection_active:
            if event.type() == QtCore.QEvent.KeyPress and event.key() == QtCore.Qt.Key_Escape:
                self._cancel_relative_reference_selection()
                event.accept()
                return True

            if watched is self.plot.viewport():
                event_type = event.type()
                if (
                    event_type == QtCore.QEvent.MouseButtonPress
                    and event.button() == QtCore.Qt.LeftButton
                ):
                    point = self._relative_event_data_position(event, require_inside=True)
                    if point is not None:
                        self._relative_drag_anchor_s = point
                        self._relative_drag_current_s = point
                        self._sync_relative_reference_overlay()
                        event.accept()
                        return True
                elif (
                    event_type == QtCore.QEvent.MouseMove
                    and self._relative_drag_anchor_s is not None
                ):
                    point = self._relative_event_data_position(event)
                    if point is not None:
                        self._relative_drag_current_s = point
                        self._sync_relative_reference_overlay()
                    event.accept()
                    return True
                elif (
                    event_type == QtCore.QEvent.MouseButtonRelease
                    and event.button() == QtCore.Qt.LeftButton
                    and self._relative_drag_anchor_s is not None
                ):
                    point = self._relative_event_data_position(event)
                    if point is not None:
                        self._relative_drag_current_s = point
                    self._finish_relative_reference_selection()
                    event.accept()
                    return True

        return super().eventFilter(watched, event)

    def relative_comparison_enabled(self) -> bool:
        """Return whether the image currently shows relative dB values."""

        return bool(
            self._relative_mode_enabled
            and self._relative_reference_time_range_s is not None
        )

    def relative_reference_time_range_s(self) -> tuple[float, float] | None:
        """Return the session-local reference time interval in seconds."""

        return self._relative_reference_time_range_s

    def start_relative_reference_selection(self) -> None:
        """Temporarily use a horizontal drag to select a reference interval."""

        if not self._image_ready or self._absolute_display_image is None:
            return
        self._relative_selection_active = True
        self._relative_drag_anchor_s = None
        self._relative_drag_current_s = None
        self.plot.viewport().setCursor(QtCore.Qt.CrossCursor)
        self.plot.setFocus(QtCore.Qt.OtherFocusReason)
        self._sync_relative_reference_overlay()
        self._update_spectrogram_title()

    def _cancel_relative_reference_selection(self) -> None:
        self._relative_selection_active = False
        self._relative_drag_anchor_s = None
        self._relative_drag_current_s = None
        if hasattr(self, "plot"):
            self.plot.viewport().unsetCursor()
            self._sync_relative_reference_overlay()
            self._update_spectrogram_title()

    def _relative_event_data_position(
        self,
        event,
        *,
        require_inside: bool = False,
    ) -> float | None:
        try:
            viewport_position = event.position().toPoint()
            scene_position = self.plot.mapToScene(viewport_position)
            view_box = self.plot.plotItem.vb
            hit_rect = view_box.sceneBoundingRect().adjusted(-1.0, -1.0, 1.0, 1.0)
            if require_inside and not hit_rect.contains(scene_position):
                return None
            point = view_box.mapSceneToView(scene_position)
        except Exception:
            return None

        duration_s = float(getattr(self.document, "total_duration_s", 0.0) or 0.0)
        time_s = min(duration_s, max(0.0, float(point.x())))
        return time_s

    @staticmethod
    def _normalized_relative_time_range(
        first_s: float,
        second_s: float,
    ) -> tuple[float, float] | None:
        values = np.asarray((first_s, second_s), dtype=float)
        if not np.isfinite(values).all():
            return None
        time_start, time_end = sorted((float(first_s), float(second_s)))
        if time_end <= time_start:
            return None
        return time_start, time_end

    def _finish_relative_reference_selection(self) -> None:
        anchor_s = self._relative_drag_anchor_s
        current_s = self._relative_drag_current_s
        selected_range = (
            self._normalized_relative_time_range(anchor_s, current_s)
            if anchor_s is not None and current_s is not None
            else None
        )
        self._relative_selection_active = False
        self._relative_drag_anchor_s = None
        self._relative_drag_current_s = None
        self.plot.viewport().unsetCursor()
        if selected_range is None or not self.set_relative_reference_time_range(
            selected_range
        ):
            self._sync_relative_reference_overlay()
            self._update_spectrogram_title()

    def set_relative_reference_time_range(
        self,
        time_range_s: tuple[float, float],
        *,
        enable: bool = True,
    ) -> bool:
        """Set a reference interval and pre-render its full-spectrum comparison."""

        if (
            self._absolute_display_image is None
            or self._display_times_s is None
            or self._display_freqs_hz is None
        ):
            return False
        normalized = self._normalized_relative_time_range(
            float(time_range_s[0]),
            float(time_range_s[1]),
        )
        if normalized is None:
            return False

        time_low = float(np.min(self._display_times_s))
        time_high = float(np.max(self._display_times_s))
        time_start, time_end = normalized
        clipped = (
            max(time_low, time_start),
            min(time_high, time_end),
        )
        if clipped[1] <= clipped[0]:
            return False

        self._relative_reference_time_range_s = clipped
        self._relative_mode_enabled = bool(enable)
        self._relative_user_level_override = None
        self._relative_render_cache_key = None
        self._relative_render_cache = None
        rendered = self._render_current_spectrogram_image()
        self._sync_relative_reference_overlay()
        self._update_spectrogram_title()
        return bool(rendered or not enable)

    def set_relative_comparison_enabled(self, enabled: bool) -> None:
        """Toggle between the cached absolute and pre-rendered relative images."""

        next_enabled = (
            bool(enabled) and self._relative_reference_time_range_s is not None
        )
        if next_enabled == self._relative_mode_enabled:
            return
        self._relative_mode_enabled = next_enabled
        self._render_current_spectrogram_image()
        self._sync_relative_reference_overlay()
        self._update_spectrogram_title()

    def clear_relative_reference(self) -> None:
        """Remove the session-local reference and restore the absolute view."""

        self._reset_relative_comparison(clear_reference=True, render=True)

    def _reset_relative_comparison(self, *, clear_reference: bool, render: bool) -> None:
        self._relative_selection_active = False
        self._relative_drag_anchor_s = None
        self._relative_drag_current_s = None
        self._relative_mode_enabled = False
        self._relative_reference_spectrum_db = None
        self._relative_auto_levels = None
        self._relative_user_level_override = None
        self._relative_render_cache_key = None
        self._relative_render_cache = None
        if clear_reference:
            self._relative_reference_time_range_s = None
        if hasattr(self, "plot"):
            self.plot.viewport().unsetCursor()
            if render:
                self._render_current_spectrogram_image()
            self._sync_relative_reference_overlay()
            self._update_spectrogram_title()

    def _render_current_spectrogram_image(self) -> bool:
        absolute_image = self._absolute_display_image
        times = self._display_times_s
        frequencies = self._display_freqs_hz
        if absolute_image is None or times is None or frequencies is None:
            return False

        rendered_relative = False
        if (
            self._relative_mode_enabled
            and self._relative_reference_time_range_s is not None
        ):
            time_start, time_end = self._relative_reference_time_range_s
            cache_key = (
                id(absolute_image),
                id(times),
                id(frequencies),
                self._relative_reference_time_range_s,
            )
            if cache_key != self._relative_render_cache_key:
                self._relative_render_cache = build_relative_spectrogram_db(
                    absolute_image,
                    times,
                    frequencies,
                    reference_time_range_s=(time_start, time_end),
                )
                self._relative_render_cache_key = cache_key
            result = self._relative_render_cache
            if result is not None:
                self._display_image = result.image_db
                self._relative_reference_spectrum_db = result.reference_spectrum_db
                self._relative_auto_levels = symmetric_relative_db_levels(result.image_db)
                color_map = self._relative_color_map
                levels = self._selected_level_range()
                rendered_relative = True
            else:
                self._relative_mode_enabled = False

        if not rendered_relative:
            self._display_image = absolute_image
            color_map = self._absolute_color_map
            levels = self._selected_level_range()

        self.color_bar.setColorMap(color_map)
        self.image_item.setLookupTable(color_map.getLookupTable())
        self.image_item.setImage(self._display_image, autoLevels=False)
        self._apply_level_selection(levels)
        try:
            self.color_bar.axis.setLabel(text="ΔdB" if rendered_relative else "dB")
        except Exception:
            pass
        return rendered_relative

    def _add_relative_comparison_context_menu(self, menu: QtWidgets.QMenu) -> None:
        comparison_menu = QtWidgets.QMenu("Relative Comparison", menu)
        menu.addMenu(comparison_menu)

        select_label = (
            "Reselect Reference Time Range ..."
            if self._relative_reference_time_range_s is not None
            else "Select Reference Time Range ..."
        )
        select_action = comparison_menu.addAction(select_label)
        select_action.setEnabled(bool(self._image_ready))
        select_action.triggered.connect(self.start_relative_reference_selection)

        if self._relative_selection_active:
            cancel_action = comparison_menu.addAction("Cancel Reference Selection")
            cancel_action.triggered.connect(self._cancel_relative_reference_selection)

        comparison_menu.addSeparator()
        relative_action = comparison_menu.addAction("Show Relative ΔdB")
        relative_action.setCheckable(True)
        relative_action.setChecked(self.relative_comparison_enabled())
        relative_action.setEnabled(self._relative_reference_time_range_s is not None)
        relative_action.toggled.connect(self.set_relative_comparison_enabled)

        clear_action = comparison_menu.addAction("Clear Reference")
        clear_action.setEnabled(self._relative_reference_time_range_s is not None)
        clear_action.triggered.connect(self.clear_relative_reference)

    def _remove_relative_reference_overlay(self) -> None:
        item = self._relative_reference_item
        self._relative_reference_item = None
        if item is None or not hasattr(self, "plot"):
            return
        try:
            self.plot.removeItem(item)
        except Exception:
            pass

    def _sync_relative_reference_overlay(self) -> None:
        selected_range = self._relative_reference_time_range_s
        if (
            self._relative_drag_anchor_s is not None
            and self._relative_drag_current_s is not None
        ):
            selected_range = self._normalized_relative_time_range(
                self._relative_drag_anchor_s,
                self._relative_drag_current_s,
            )
        if selected_range is None or not self._image_ready:
            self._remove_relative_reference_overlay()
            return

        time_start, time_end = selected_range
        existing_item = self._relative_reference_item
        if existing_item is not None and existing_item.scene() is self.plot.scene():
            existing_item.setRegion((time_start, time_end))
            return

        self._remove_relative_reference_overlay()
        pen = pg.mkPen("#f4a261", width=2.0, style=QtCore.Qt.DashLine)
        pen.setCosmetic(True)
        brush_color = QtGui.QColor("#f4a261")
        brush_color.setAlpha(38)
        item = pg.LinearRegionItem(
            values=(time_start, time_end),
            orientation="vertical",
            brush=pg.mkBrush(brush_color),
            pen=pen,
            movable=False,
        )
        item.setAcceptedMouseButtons(QtCore.Qt.NoButton)
        for boundary_line in item.lines:
            boundary_line.setAcceptedMouseButtons(QtCore.Qt.NoButton)
        item.setZValue(45)
        self._relative_reference_item = item
        self.plot.addItem(item, ignoreBounds=True)

    def _update_spectrogram_title(self) -> None:
        if self.document is None or not self._image_ready:
            return
        title_details = [
            f"0-{self._format_frequency_limit(self._display_max_frequency_hz())}",
            *self._spectrogram_title_details,
        ]
        if (
            self.relative_comparison_enabled()
            and self._relative_reference_time_range_s is not None
        ):
            time_start, time_end = self._relative_reference_time_range_s
            title_details.append(
                "Relative ΔdB; median ref "
                f"{time_start:.3f}-{time_end:.3f} s"
            )
        if self._relative_selection_active:
            title_details.append("Drag a reference time range; Esc cancels")
        self.plot.setTitle(
            f"Spectrogram {self.axis.upper()} ({join_title_details(*title_details)})"
        )

    def frequency_limit_hz(self) -> float | None:
        """Return the user-selected frequency ceiling, or ``None`` for Nyquist."""

        return self._frequency_limit_hz

    def _nyquist_hz(self) -> float:
        """Return the Nyquist frequency of the loaded document."""

        if self.document is None:
            return 0.0
        try:
            fs = float(getattr(self.document, "fs", 0.0) or 0.0)
        except Exception:
            return 0.0
        return max(0.0, fs * 0.5)

    def _display_max_frequency_hz(self) -> float:
        """Return the effective spectrogram display ceiling in Hz."""

        nyquist_hz = self._nyquist_hz()
        if nyquist_hz <= 0.0:
            return 1.0
        if self._frequency_limit_hz is None:
            return nyquist_hz
        return max(1.0, min(float(self._frequency_limit_hz), nyquist_hz))

    def _set_frequency_limit_hz(self, limit_hz: float | None) -> None:
        """Apply a new display frequency limit and redraw the plot."""

        if limit_hz is None:
            next_limit = None
        else:
            nyquist_hz = self._nyquist_hz()
            upper_bound = nyquist_hz if nyquist_hz > 0.0 else float(limit_hz)
            next_limit = max(1.0, min(float(limit_hz), upper_bound))
        if self._frequency_limit_hz == next_limit:
            return
        self._frequency_limit_hz = next_limit
        self._image_ready = False
        self.refresh(preserve_x_range=True, preserve_y_range=False)

    def _add_frequency_limit_context_menu(self, menu: QtWidgets.QMenu) -> None:
        """Add right-click controls for the rendered spectrogram bandwidth."""

        limit_menu = QtWidgets.QMenu("Frequency Limit", menu)
        menu.addMenu(limit_menu)
        nyquist_hz = self._nyquist_hz()
        effective_limit = self._display_max_frequency_hz()

        nyquist_action = limit_menu.addAction(
            f"Nyquist ({self._format_frequency_limit(nyquist_hz)})"
        )
        nyquist_action.setCheckable(True)
        nyquist_action.setChecked(self._frequency_limit_hz is None)
        nyquist_action.setEnabled(nyquist_hz > 0.0)
        nyquist_action.triggered.connect(lambda _checked=False: self._set_frequency_limit_hz(None))

        limit_menu.addSeparator()
        for preset_hz in SPECTROGRAM_FREQUENCY_LIMIT_PRESETS_HZ:
            action = limit_menu.addAction(self._format_frequency_limit(preset_hz))
            action.setCheckable(True)
            action.setChecked(
                self._frequency_limit_hz is not None
                and abs(float(effective_limit) - float(preset_hz)) <= 1e-6
            )
            action.setEnabled(nyquist_hz <= 0.0 or preset_hz <= nyquist_hz)
            action.triggered.connect(
                lambda _checked=False, value=float(preset_hz): self._set_frequency_limit_hz(value)
            )

        limit_menu.addSeparator()
        custom_action = limit_menu.addAction("Custom ...")
        custom_action.setEnabled(nyquist_hz > 0.0)
        custom_action.triggered.connect(self._prompt_custom_frequency_limit)

    def _prompt_custom_frequency_limit(self) -> None:
        """Ask the user for a custom upper frequency in Hz."""

        nyquist_hz = self._nyquist_hz()
        if nyquist_hz <= 0.0:
            return
        value, accepted = QtWidgets.QInputDialog.getDouble(
            self,
            "Spectrogram Frequency Limit",
            "Upper frequency limit (Hz):",
            float(self._display_max_frequency_hz()),
            1.0,
            float(nyquist_hz),
            1,
        )
        if accepted:
            self._set_frequency_limit_hz(float(value))

    def color_scale_mode(self) -> str:
        return str(self._color_scale_mode)

    def fixed_db_levels(self) -> tuple[float, float]:
        return tuple(self._fixed_db_levels)

    def _selected_level_range(self) -> tuple[float, float] | None:
        if self.relative_comparison_enabled():
            return self._relative_user_level_override or self._relative_auto_levels
        if self._user_level_override is not None:
            return self._user_level_override
        if self._color_scale_mode == "fixed_db":
            return self._fixed_db_levels
        return self._current_auto_levels

    def set_color_scale_mode(self, mode: str, *, persist: bool = True) -> None:
        normalized = str(mode or "auto").strip().lower().replace("-", "_")
        if normalized not in {"auto", "fixed_db"}:
            normalized = "auto"
        if normalized == self._color_scale_mode and self._user_level_override is None:
            return
        self._color_scale_mode = normalized
        self._user_level_override = None
        if persist:
            set_spectrogram_color_scale_mode(normalized)
        self._apply_level_selection(self._selected_level_range())

    def set_fixed_db_levels(self, low: float, high: float, *, persist: bool = True) -> None:
        low_value = float(low)
        high_value = float(high)
        if not np.isfinite(low_value) or not np.isfinite(high_value) or high_value <= low_value:
            return
        self._fixed_db_levels = (low_value, high_value)
        self._user_level_override = None
        self._color_scale_mode = "fixed_db"
        if persist:
            set_spectrogram_fixed_db_levels(low_value, high_value)
            set_spectrogram_color_scale_mode("fixed_db")
        self._apply_level_selection(self._selected_level_range())

    def _add_color_scale_context_menu(self, menu: QtWidgets.QMenu) -> None:
        scale_menu = QtWidgets.QMenu("Color Scale", menu)
        menu.addMenu(scale_menu)
        if self.relative_comparison_enabled():
            relative_auto_action = scale_menu.addAction("Relative Auto (symmetric around 0 dB)")
            relative_auto_action.setCheckable(True)
            relative_auto_action.setChecked(self._relative_user_level_override is None)
            relative_auto_action.triggered.connect(self._reset_manual_color_levels)
            if self._relative_auto_levels is not None:
                limit = max(abs(float(value)) for value in self._relative_auto_levels)
                limits_action = scale_menu.addAction(f"Current automatic range: ±{limit:.1f} dB")
                limits_action.setEnabled(False)
            if self._relative_user_level_override is not None:
                reset_action = scale_menu.addAction("Reset Manual Relative Levels")
                reset_action.triggered.connect(self._reset_manual_color_levels)
            return

        action_group = QtGui.QActionGroup(scale_menu)
        action_group.setExclusive(True)

        auto_action = scale_menu.addAction("Auto")
        auto_action.setCheckable(True)
        auto_action.setChecked(self._color_scale_mode == "auto" and self._user_level_override is None)
        action_group.addAction(auto_action)
        auto_action.triggered.connect(lambda _checked=False: self.set_color_scale_mode("auto"))

        fixed_action = scale_menu.addAction(
            f"Fixed dB ({self._fixed_db_levels[0]:.0f} to {self._fixed_db_levels[1]:.0f})"
        )
        fixed_action.setCheckable(True)
        fixed_action.setChecked(self._color_scale_mode == "fixed_db" and self._user_level_override is None)
        action_group.addAction(fixed_action)
        fixed_action.triggered.connect(lambda _checked=False: self.set_color_scale_mode("fixed_db"))

        scale_menu.addSeparator()
        custom_action = scale_menu.addAction("Custom Fixed dB ...")
        custom_action.triggered.connect(self._prompt_fixed_db_levels)

        if self._user_level_override is not None:
            reset_action = scale_menu.addAction("Reset Manual Color Levels")
            reset_action.triggered.connect(self._reset_manual_color_levels)

    def _prompt_fixed_db_levels(self) -> None:
        dialog = QtWidgets.QDialog(self)
        dialog.setWindowTitle("Spectrogram Fixed dB Scale")
        layout = QtWidgets.QVBoxLayout(dialog)
        form = QtWidgets.QFormLayout()
        number_locale = QtCore.QLocale.c()

        lower_spin = QtWidgets.QDoubleSpinBox(dialog)
        lower_spin.setLocale(number_locale)
        lower_spin.setDecimals(1)
        lower_spin.setRange(-300.0, 300.0)
        lower_spin.setSingleStep(1.0)
        lower_spin.setValue(float(self._fixed_db_levels[0]))
        form.addRow("Lower color limit (dB)", lower_spin)

        upper_spin = QtWidgets.QDoubleSpinBox(dialog)
        upper_spin.setLocale(number_locale)
        upper_spin.setDecimals(1)
        upper_spin.setRange(-300.0, 300.0)
        upper_spin.setSingleStep(1.0)
        upper_spin.setValue(float(self._fixed_db_levels[1]))
        form.addRow("Upper color limit (dB)", upper_spin)
        layout.addLayout(form)

        error_label = QtWidgets.QLabel("")
        error_label.setStyleSheet("color: #b00020;")
        error_label.setWordWrap(True)
        layout.addWidget(error_label)

        button_box = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel,
            parent=dialog,
        )
        layout.addWidget(button_box)

        def accept_if_valid() -> None:
            low = float(lower_spin.value())
            high = float(upper_spin.value())
            if high <= low:
                error_label.setText("The upper color limit must be higher than the lower color limit.")
                return
            self.set_fixed_db_levels(low, high)
            dialog.accept()

        button_box.accepted.connect(accept_if_valid)
        button_box.rejected.connect(dialog.reject)
        dialog.exec()

    def _reset_manual_color_levels(self) -> None:
        if self.relative_comparison_enabled():
            self._relative_user_level_override = None
        else:
            self._user_level_override = None
        self._apply_level_selection(self._selected_level_range())

    @staticmethod
    def _nearest_index(values: np.ndarray, value: float) -> int | None:
        arr = np.asarray(values, dtype=float).ravel()
        if arr.size == 0 or not np.isfinite(value):
            return None
        idx = int(np.searchsorted(arr, float(value)))
        if idx <= 0:
            candidate = 0
        elif idx >= arr.size:
            candidate = arr.size - 1
        else:
            left = idx - 1
            right = idx
            candidate = left if abs(value - arr[left]) <= abs(arr[right] - value) else right
        return int(candidate)

    def spectrogram_level_at(self, time_s: float, frequency_hz: float) -> float | None:
        image = self._display_image
        times = self._display_times_s
        freqs = self._display_freqs_hz
        if image is None or times is None or freqs is None:
            return None
        if image.size == 0 or times.size == 0 or freqs.size == 0:
            return None
        time_idx = self._nearest_index(times, float(time_s))
        freq_idx = self._nearest_index(freqs, float(frequency_hz))
        if time_idx is None or freq_idx is None:
            return None
        if not (0 <= time_idx < image.shape[0] and 0 <= freq_idx < image.shape[1]):
            return None
        value = float(image[time_idx, freq_idx])
        return value if np.isfinite(value) else None

    def _format_coordinate(self, time_s: float, frequency_hz: float) -> str:
        level = self.spectrogram_level_at(time_s, frequency_hz)
        if level is None:
            return f"t={time_s:.4f}s, f={frequency_hz:.1f}Hz"
        level_label = "Δlevel" if self.relative_comparison_enabled() else "level"
        return f"t={time_s:.4f}s, f={frequency_hz:.1f}Hz, {level_label}={level:.1f}dB"

    @staticmethod
    def _format_frequency_limit(freq_hz: float) -> str:
        value = float(freq_hz or 0.0)
        if value >= 1000.0:
            scaled = value / 1000.0
            if abs(scaled - round(scaled)) <= 1e-6:
                return f"{scaled:.0f} kHz"
            return f"{scaled:.1f} kHz"
        return f"{value:.0f} Hz"

    def _clear_selection_overlay(self) -> None:
        for item in (self._selection_region, self._pending_anchor_line):
            if item is None:
                continue
            try:
                self.plot.removeItem(item)
            except Exception:
                pass

    def _sync_selection_overlay(self) -> None:
        self._clear_selection_overlay()
        if not self._selection_overlay_visible or self.document is None:
            return
        if self._pending_anchor_idx is not None:
            n_samples = len(self.document.signal_x)
            sample_idx = max(0, min(n_samples - 1, int(self._pending_anchor_idx)))
            line = pg.InfiniteLine(
                pos=float(sample_idx / self.document.fs),
                angle=90,
                movable=False,
                pen=pg.mkPen(
                    OVERVIEW_SELECTION_COLOR,
                    width=OVERVIEW_SELECTION_BOUNDARY_WIDTH,
                    style=QtCore.Qt.DashLine,
                ),
            )
            line.setZValue(30)
            self._pending_anchor_line = line
            self.plot.addItem(line)
            return

        start_idx, end_idx = self.selection
        if end_idx <= start_idx:
            return
        selection_brush = QtGui.QColor(OVERVIEW_SELECTION_COLOR)
        selection_brush.setAlpha(OVERVIEW_SELECTION_BRUSH_ALPHA)
        region = pg.LinearRegionItem(
            values=(float(start_idx / self.document.fs), float(end_idx / self.document.fs)),
            orientation="vertical",
            brush=pg.mkBrush(selection_brush),
            pen=pg.mkPen(OVERVIEW_SELECTION_COLOR, width=1),
            movable=False,
        )
        region.setZValue(29)
        self._selection_region = region
        self.plot.addItem(region)

    def _on_spectrogram_view_changed(self, *_args) -> None:
        """Remember real data views and refresh guides after interactive zooming."""

        if not self._image_ready:
            return
        current_view = self._current_plot_view_range()
        if current_view is not None:
            self._last_valid_view_range = current_view
        if self.document is not None:
            # Restarting the timer coalesces wheel and drag events.  Harmonic
            # geometry is rebuilt once the interaction settles, not per pixel.
            self._frequency_guide_refresh_timer.start()

    def _refresh_frequency_guides_for_current_view(self) -> None:
        if self.document is None or not self._image_ready:
            return
        current_view = self._current_plot_view_range()
        if current_view is None:
            return
        (start_s, end_s), _frequency_range = current_view
        self._draw_frequency_guides(float(start_s), float(end_s))

    def _draw_frequency_guides(self, start_s: float, end_s: float) -> None:
        if self.document is None:
            self._clear_frequency_guides()
            return
        guide_spec = build_spectrogram_guides(
            getattr(self.document, "smoothed_tooth_frequency_profile", None)
            or getattr(self.document, "tooth_frequency_profile", None),
            rpm=getattr(self.document, "rpm", None),
            num_teeth=getattr(self.document, "num_teeth", 0),
            max_freq=self._display_max_frequency_hz(),
            visible_time_range=(start_s, end_s),
        )
        groups = guide_spec.get("groups", [])
        if not groups:
            for layer in self._frequency_guide_layers.values():
                layer.set_visible(False)
            self._frequency_guide_items = []
            self.plot.set_overlay_legend([])
            return
        track_target_points = target_points_for_viewport(
            self.plot.viewport().width(),
            density_per_px=1.5,
            min_points=240,
            max_points=1800,
        )
        try:
            visible_frequency_range = tuple(float(value) for value in self.plot.viewRange()[1])
        except Exception:
            visible_frequency_range = (0.0, float(self._display_max_frequency_hz()))
        active_keys: set[str] = set()
        active_layers: list[HarmonicGuideLayer] = []
        legend_entries: list[dict] = []
        for group in groups:
            if not group.get("track_batch"):
                continue
            state_key = str(group.get("state_key") or group.get("legend_label") or "harmonic")
            active_keys.add(state_key)
            layer = self._frequency_guide_layers.get(state_key)
            if layer is None:
                layer = HarmonicGuideLayer(mode="track")
                self._frequency_guide_layers[state_key] = layer
            active_layers.append(layer)

            draw_z = 42 if "tooth" in state_key else 40
            text_z = draw_z + 1
            label_side = "left" if "spindle" in state_key else "right"
            color = str(group.get("legend_color", "#555555"))
            geometry_key = harmonic_track_group_cache_key(
                group,
                start_s=float(start_s),
                end_s=float(end_s),
                max_freq_hz=float(self._display_max_frequency_hz()),
                target_points=track_target_points,
                visible_frequency_range=visible_frequency_range,
                label_side=label_side,
            )
            if layer.geometry_key != geometry_key:
                x_values, y_values, labels = build_batched_track_geometry(
                    group,
                    start_s=float(start_s),
                    end_s=float(end_s),
                    max_freq_hz=float(self._display_max_frequency_hz()),
                    target_points=track_target_points,
                    visible_frequency_range=visible_frequency_range,
                    label_side=label_side,
                )
                layer.set_track_geometry(
                    x_values=x_values,
                    y_values=y_values,
                    pen=pg.mkPen(
                        color,
                        width=SPECTROGRAM_GUIDE_LINE_WIDTH,
                        style=QtCore.Qt.DashLine,
                    ),
                    geometry_key=geometry_key,
                )
                layer.set_labels(labels, color=color, text_z=text_z)
            layer.set_z_values(draw_z, text_z)
            layer.attach(self.plot)
            legend_entries.append(
                {
                    "label": group.get("legend_label") or "Harm. fz(t)",
                    "color": color,
                    "checked": bool(group.get("checked", True)),
                    "state_key": state_key,
                    "callback": layer.set_visible,
                }
            )

        for state_key, layer in self._frequency_guide_layers.items():
            if state_key not in active_keys:
                layer.set_visible(False)
        self._frequency_guide_items = harmonic_layers_items(active_layers)

        existing_signature = tuple(
            (entry.get("_state_key"), entry.get("label"), entry.get("color"))
            for entry in self.plot._legend_entries
        )
        next_signature = tuple(
            (entry.get("state_key"), entry.get("label"), entry.get("color"))
            for entry in legend_entries
        )
        if existing_signature == next_signature:
            for existing, current in zip(self.plot._legend_entries, legend_entries, strict=True):
                existing["callback"] = current["callback"]
        else:
            self.plot.set_overlay_legend(legend_entries)

    def _clear_frequency_guides(self) -> None:
        for layer in self._frequency_guide_layers.values():
            layer.set_visible(False)
            layer.detach()
        self._frequency_guide_items = []

    def _reset_frequency_guide_layers(self) -> None:
        self._clear_frequency_guides()
        self._frequency_guide_layers.clear()

    def _queue_viewport_axis_adjustment(self) -> None:
        if self._plot_x_bounds is None or self._viewport_adjust_pending:
            return
        self._viewport_adjust_pending = True
        QtCore.QTimer.singleShot(0, self._adjust_plot_axes_to_requested_bounds)

    def _adjust_plot_axes_to_requested_bounds(self) -> None:
        self._viewport_adjust_pending = False
        if self._plot_x_bounds is None:
            return
        actual = self.data_viewport_x_bounds()
        if actual is None:
            return
        desired_left, _desired_right = self._plot_x_bounds
        actual_left, _actual_right = actual
        left_delta = int(desired_left) - int(actual_left)

        changed = False
        if abs(left_delta) >= 1:
            left_axis = self.plot.plotItem.getAxis("left")
            current_width = int(round(left_axis.width()))
            next_width = max(24, min(256, current_width + left_delta))
            if next_width != current_width:
                left_axis.setWidth(next_width)
                changed = True

        # The ColorBarItem owns the layout to the right of the data ViewBox.
        # Feeding a transient right bound from a splitter resize back into the
        # right axis can permanently collapse the plot and creates a zoom-time
        # oscillation.  Keep this otherwise hidden axis width at zero.
        right_axis = self.plot.plotItem.getAxis("right")
        if self._right_axis_width != 0 or int(round(right_axis.width())) != 0:
            self._right_axis_width = 0
            right_axis.setWidth(0)
            changed = True

        if changed:
            QtCore.QTimer.singleShot(0, self._verify_plot_axes_to_requested_bounds)

    def _verify_plot_axes_to_requested_bounds(self) -> None:
        if self._plot_x_bounds is None:
            return
        actual = self.data_viewport_x_bounds()
        if actual is None:
            return
        desired_left, _desired_right = self._plot_x_bounds
        if abs(int(desired_left) - actual[0]) >= 1:
            self._queue_viewport_axis_adjustment()

    def _current_plot_view_range(
        self,
    ) -> tuple[tuple[float, float], tuple[float, float]] | None:
        try:
            x_range, y_range = self.plot.viewRange()
        except Exception:
            return None
        if len(x_range) != 2 or len(y_range) != 2:
            return None
        captured = (
            (float(x_range[0]), float(x_range[1])),
            (float(y_range[0]), float(y_range[1])),
        )
        flat_values = np.asarray((*captured[0], *captured[1]), dtype=float)
        if (
            not np.isfinite(flat_values).all()
            or captured[0][1] <= captured[0][0]
            or captured[1][1] <= captured[1][0]
        ):
            return None
        return captured

    def _capture_view_range(self) -> tuple[tuple[float, float], tuple[float, float]] | None:
        if self._image_ready:
            current_view = self._current_plot_view_range()
            if current_view is not None:
                self._last_valid_view_range = current_view
                return current_view
        return self._last_valid_view_range

    def _apply_level_selection(self, levels: tuple[float, float] | None) -> None:
        if levels is None:
            return
        low, high = float(levels[0]), float(levels[1])
        if not np.isfinite(low) or not np.isfinite(high) or high <= low:
            return
        self._suppress_level_tracking = True
        try:
            self.image_item.setLevels((low, high))
            self.color_bar.setLevels((low, high))
        finally:
            self._suppress_level_tracking = False

    def _on_color_bar_levels_changed(self, *_args) -> None:
        if self._suppress_level_tracking:
            return
        try:
            levels = self.color_bar.levels()
        except Exception:
            return
        if not isinstance(levels, (tuple, list)) or len(levels) != 2:
            return
        low, high = float(levels[0]), float(levels[1])
        if not np.isfinite(low) or not np.isfinite(high) or high <= low:
            return
        if self.relative_comparison_enabled():
            self._relative_user_level_override = (low, high)
        else:
            self._user_level_override = (low, high)
