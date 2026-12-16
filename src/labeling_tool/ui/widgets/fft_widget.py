# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""FFT widget based on PyQtGraph."""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from labeling_tool.core.data_utils import get_frf_frequencies
from labeling_tool.runtime_config import (
    is_machine_frf_guides_enabled,
)
from labeling_tool.services.frequency_guide_service import build_frequency_axis_guides
from labeling_tool.services.signal_processing_service import (
    calculate_fft,
    calculate_order_spectrum,
)
from labeling_tool.ui.constants import (
    DEFAULT_FREQUENCY_XMAX_HZ,
    FFT_DOMAIN_LABELS,
    FFT_REFERENCE_SIGNAL_COLOR,
    FFT_REFERENCE_SIGNAL_LINE_WIDTH,
    FFT_SIGNAL_COLOR,
    FFT_WIDGET_SIGNAL_LINE_WIDTH,
    FRF_GUIDE_COLOR,
    FRF_GUIDE_LINE_WIDTH,
    GUIDE_INFO_TEXT_COLOR,
    GUIDE_INFO_TEXT_X,
    GUIDE_INFO_TEXT_Y_FACTOR,
    GUIDE_REGION_ALPHA,
    PLACEHOLDER_TEXT_COLOR,
)
from labeling_tool.ui.order_spectrum_guides import (
    build_order_axis_guides,
)
from labeling_tool.ui.plot_title_utils import (
    fft_title_details,
    format_compact_number,
    join_title_details,
)
from labeling_tool.ui.widgets.harmonic_guide_layer import (
    HarmonicGuideLabel,
    HarmonicGuideLayer,
    axis_guide_arrays,
    build_sparse_axis_labels,
)
from labeling_tool.ui.widgets.tracking_plot_widget import TrackingPlotWidget

FFT_FREQUENCY_LIMIT_PRESETS_HZ = (
    2500.0,
    5000.0,
    10000.0,
    15000.0,
    20000.0,
    25000.0,
)


def default_fft_xmax_hz(max_available_frequency_hz: float) -> float:
    """Return the default FFT x-limit.

    The default follows the available Nyquist frequency.  Lower, focused
    limits are selected explicitly from the FFT context menu.
    """

    try:
        max_frequency = float(max_available_frequency_hz)
    except (TypeError, ValueError):
        return float(DEFAULT_FREQUENCY_XMAX_HZ)
    if not np.isfinite(max_frequency) or max_frequency <= 0.0:
        return float(DEFAULT_FREQUENCY_XMAX_HZ)
    return max_frequency


class FFTWidget(TrackingPlotWidget):
    def __init__(self, parent=None):
        super().__init__(parent=parent)
        self.setObjectName("fft_plot")
        self.set_legend_config_key("fft_plot")
        self._default_x_range: tuple[float, float] | None = None
        self._default_y_range: tuple[float, float] | None = None
        self._frequency_limit_hz: float | None = None
        self._last_max_available_frequency_hz = 0.0
        self._last_update_request: dict | None = None
        self._plot_mode = "fft"
        self._frequency_guide_layers: dict[str, HarmonicGuideLayer] = {}
        # The guides are built inside the draw, from data that is gone by the
        # time an export runs; keeping the last spec costs one reference and
        # lets a figure show the same lines the plot is showing.
        self._last_axis_guide_groups: list[dict] = []
        self._last_axis_guide_max_x = 0.0
        self.set_figure_data_provider(self._figure_data_payload)
        self.setLabel("bottom", "Frequency", units="Hz")
        self.setLabel("left", "Amplitude")
        self.set_coordinate_formatter(lambda x, y: f"f={x:.1f}Hz, A={y:.4g}")
        self.add_context_menu_builder(self._add_frequency_limit_context_menu)

    def _figure_data_payload(self) -> dict:
        """Contribute the harmonic guide lines to this plot's figure export.

        The curves themselves are harvested by the base class; what it cannot
        see are the guides, which are scene items rather than data items. Called
        only when an export happens, never while drawing.
        """

        groups = []
        for group in self._last_axis_guide_groups:
            guides = list(group.get("guides") or [])
            if not guides:
                continue
            state_key = str(group.get("state_key") or group.get("legend_label") or "")
            lines = []
            for index, guide in enumerate(guides, start=1):
                center = float(guide.get("center", float("nan")))
                if not np.isfinite(center):
                    continue
                # In the same units as the exported x axis -- hertz in the FFT,
                # orders in order tracking -- so the renderer can scale guides
                # and curves by one and the same factor.
                entry = {"order": index, "position": center}
                low = guide.get("low")
                high = guide.get("high")
                if low is not None and high is not None and float(high) > float(low):
                    # A dynamic guide is a band: the frequency moves with the
                    # spindle over the analysed cut.
                    entry["low"] = float(low)
                    entry["high"] = float(high)
                lines.append(entry)
            if not lines:
                continue
            groups.append(
                {
                    "label": str(group.get("legend_label") or ""),
                    "state_key": state_key,
                    "color": str(group.get("legend_color") or "#555555"),
                    "visible": self.legend_state_for(
                        state_key, default=bool(group.get("checked", True))
                    ),
                    "info": str(group.get("info_text") or ""),
                    "lines": lines,
                }
            )
        if not groups:
            return {}
        return {
            "guides": {
                "axis": "x",
                "max_frequency_hz": float(self._last_axis_guide_max_x),
                "groups": groups,
            }
        }

    def set_zoom_mode(self, mode: str) -> None:
        self.set_mouse_mode(mode)

    def reset_view(self) -> None:
        if self._default_x_range is None:
            super().reset_view()
            return
        x0, x1 = self._default_x_range
        self.setXRange(float(x0), float(x1), padding=0.0)
        if self._default_y_range is not None:
            y0, y1 = self._default_y_range
            self.setYRange(float(y0), float(y1), padding=0.0)
        else:
            self.enableAutoRange(axis="y", enable=True)
            self.autoRange()
            self.setXRange(float(x0), float(x1), padding=0.0)

    def frequency_limit_hz(self) -> float | None:
        """Return the user-selected FFT frequency ceiling, or ``None`` for Nyquist."""

        return self._frequency_limit_hz

    def _display_max_frequency_hz(self) -> float:
        max_available = float(self._last_max_available_frequency_hz or 0.0)
        if max_available <= 0.0:
            return float(DEFAULT_FREQUENCY_XMAX_HZ)
        if self._frequency_limit_hz is None:
            return max_available
        return max(1.0, min(float(self._frequency_limit_hz), max_available))

    def _set_frequency_limit_hz(self, limit_hz: float | None) -> None:
        if limit_hz is None:
            next_limit = None
        else:
            max_available = float(self._last_max_available_frequency_hz or 0.0)
            upper_bound = max_available if max_available > 0.0 else float(limit_hz)
            next_limit = max(1.0, min(float(limit_hz), upper_bound))
        if self._frequency_limit_hz == next_limit:
            return
        self._frequency_limit_hz = next_limit
        self._refresh_last_plot_for_frequency_limit()

    def _refresh_last_plot_for_frequency_limit(self) -> None:
        request = self._last_update_request
        if not isinstance(request, dict):
            return
        self.update_plot(
            request["document"],
            request["axis"],
            request["selection"],
            fft_domain=request["fft_domain"],
            fft_scale=request["fft_scale"],
            reference_snapshot=request["reference_snapshot"],
            plot_mode=request.get("plot_mode", "fft"),
            preserve_x_range=False,
            preserve_y_range=False,
        )

    def _add_frequency_limit_context_menu(self, menu: QtWidgets.QMenu) -> None:
        if self._plot_mode != "fft":
            return
        limit_menu = QtWidgets.QMenu("Frequency Limit", menu)
        menu.addMenu(limit_menu)
        max_available = float(self._last_max_available_frequency_hz or 0.0)
        effective_limit = self._display_max_frequency_hz()

        nyquist_action = limit_menu.addAction(
            f"Nyquist ({self._format_frequency_limit(max_available)})"
        )
        nyquist_action.setCheckable(True)
        nyquist_action.setChecked(self._frequency_limit_hz is None)
        nyquist_action.setEnabled(max_available > 0.0)
        nyquist_action.triggered.connect(lambda _checked=False: self._set_frequency_limit_hz(None))

        limit_menu.addSeparator()
        for preset_hz in FFT_FREQUENCY_LIMIT_PRESETS_HZ:
            action = limit_menu.addAction(self._format_frequency_limit(preset_hz))
            action.setCheckable(True)
            action.setChecked(
                self._frequency_limit_hz is not None
                and abs(float(effective_limit) - float(preset_hz)) <= 1e-6
            )
            action.setEnabled(max_available <= 0.0 or preset_hz <= max_available)
            action.triggered.connect(
                lambda _checked=False, value=float(preset_hz): self._set_frequency_limit_hz(value)
            )

        limit_menu.addSeparator()
        custom_action = limit_menu.addAction("Custom ...")
        custom_action.setEnabled(max_available > 0.0)
        custom_action.triggered.connect(self._prompt_custom_frequency_limit)

    def _prompt_custom_frequency_limit(self) -> None:
        max_available = float(self._last_max_available_frequency_hz or 0.0)
        if max_available <= 0.0:
            return
        value, accepted = QtWidgets.QInputDialog.getDouble(
            self,
            "FFT Frequency Limit",
            "Upper frequency limit (Hz):",
            float(self._display_max_frequency_hz()),
            1.0,
            float(max_available),
            1,
        )
        if accepted:
            self._set_frequency_limit_hz(float(value))

    @staticmethod
    def _format_frequency_limit(freq_hz: float) -> str:
        try:
            value = float(freq_hz)
        except (TypeError, ValueError):
            return "-"
        if not np.isfinite(value) or value <= 0.0:
            return "-"
        if value >= 1000.0:
            khz = value / 1000.0
            return f"{khz:g} kHz"
        return f"{value:g} Hz"

    @staticmethod
    def _normalize_plot_mode(plot_mode: str | None) -> str:
        return "order" if str(plot_mode or "").strip().lower() == "order" else "fft"

    @staticmethod
    def _unwrap_angles_to_revolutions(wrapped_angles) -> np.ndarray | None:
        angles = np.asarray(wrapped_angles, dtype=float).ravel()
        if angles.size < 4 or not np.all(np.isfinite(angles)):
            return None
        revolutions = np.unwrap(np.deg2rad(angles)) / (2.0 * np.pi)
        if revolutions[-1] < revolutions[0]:
            revolutions = -revolutions
        revolutions = revolutions - revolutions[0]
        if float(revolutions[-1]) <= 0.0:
            return None
        return np.asarray(revolutions, dtype=float)

    @staticmethod
    def _revolution_positions_from_bisection(bisection: np.ndarray):
        markers = np.asarray(bisection, dtype=int).ravel()
        if markers.size < 4:
            return None
        starts = np.flatnonzero(markers == 1)
        starts = starts[(starts >= 0) & (starts < markers.size)]
        if starts.size < 2:
            return None

        first = int(starts[0])
        last = int(starts[-1])
        if last <= first:
            return None

        revolutions = np.empty(last - first + 1, dtype=float)
        for rev_index, (rev_start, rev_end) in enumerate(zip(starts[:-1], starts[1:])):
            span = int(rev_end - rev_start)
            if span <= 0:
                return None
            local_start = int(rev_start - first)
            local_end = int(rev_end - first)
            revolutions[local_start:local_end] = (
                float(rev_index) + np.arange(span, dtype=float) / float(span)
            )
        revolutions[-1] = float(starts.size - 1)
        return first, last + 1, revolutions

    def _build_order_input(
        self,
        document,
        segment: np.ndarray,
        selection: tuple[int, int],
    ) -> tuple[np.ndarray, np.ndarray, str] | None:
        start_idx, end_idx = (int(selection[0]), int(selection[1]))
        batch_plan = getattr(document, "batch_plan", {}) or {}

        wrapped_angles = batch_plan.get("wrapped_angles")
        if wrapped_angles is not None:
            angles = np.asarray(wrapped_angles, dtype=float).ravel()
            if angles.size >= end_idx:
                revolutions = self._unwrap_angles_to_revolutions(angles[start_idx:end_idx])
                if revolutions is not None and revolutions.size == segment.size:
                    source = str(batch_plan.get("source") or "").lower()
                    source_label = "encoder" if "encoder" in source else "angle"
                    return segment, revolutions, source_label

        full_bisection = batch_plan.get("full_bisection")
        if full_bisection is not None:
            bisection = np.asarray(full_bisection, dtype=int).ravel()
            if bisection.size >= end_idx:
                positions = self._revolution_positions_from_bisection(
                    bisection[start_idx:end_idx]
                )
                if positions is not None:
                    first, stop, revolutions = positions
                    sliced_signal = segment[first:stop]
                    if sliced_signal.size == revolutions.size:
                        return sliced_signal, revolutions, "bisection"

        rpm = float(getattr(document, "rpm", 0.0) or 0.0)
        fs = float(getattr(document, "fs", 0.0) or 0.0)
        if segment.size >= 4 and rpm > 0.0 and fs > 0.0:
            revolutions = np.arange(segment.size, dtype=float) * rpm / 60.0 / fs
            return segment, revolutions, "nominal RPM"
        return None

    @staticmethod
    def _format_order_title(axis: str, source_label: str, metadata: dict) -> str:
        details = [source_label]
        total_revolutions = float(metadata.get("total_revolutions", 0.0) or 0.0)
        order_resolution = float(metadata.get("order_resolution", 0.0) or 0.0)
        points_per_revolution = int(metadata.get("points_per_revolution", 0) or 0)
        if total_revolutions > 0.0:
            details.append(f"{total_revolutions:.1f} rev")
        if points_per_revolution > 0:
            details.append(f"{points_per_revolution} pts/rev")
        if order_resolution > 0.0:
            details.append(
                f"res. {format_compact_number(order_resolution, max_decimals=4)} order"
            )
        if points_per_revolution > 0:
            details.append(f"max {format_compact_number(points_per_revolution / 2.0)}x")
        return f"Order FFT {axis.upper()} ({join_title_details(*details)})"

    def _add_order_spectrum_guides(
        self,
        *,
        max_order: float,
        y_peak: float,
        num_teeth: int,
        fft_scale: str,
    ) -> list[dict]:
        legend_entries: list[dict] = []
        if fft_scale == "log":
            display_y_peak = float(np.log10(max(float(y_peak), 1e-12)))
            guide_span = (display_y_peak - 12.0, display_y_peak + 1.0)
        else:
            display_y_peak = float(y_peak)
            guide_span = (0.0, max(display_y_peak * 1.35, 1e-9))
        active_state_keys: set[str] = set()
        order_groups = list(build_order_axis_guides(num_teeth=num_teeth, max_order=max_order))
        self._last_axis_guide_groups = order_groups
        self._last_axis_guide_max_x = float(max_order)
        for group in order_groups:
            if not group.get("guides"):
                continue
            state_key = str(group.get("state_key") or group.get("legend_label") or "order")
            active_state_keys.add(state_key)
            layer = self._frequency_guide_layers.get(state_key)
            if layer is None:
                layer = HarmonicGuideLayer(mode="axis")
                self._frequency_guide_layers[state_key] = layer
            color = str(group.get("legend_color") or GUIDE_INFO_TEXT_COLOR)
            centers, lows, highs = axis_guide_arrays(group)
            layer.set_axis_geometry(
                centers=centers,
                lows=lows,
                highs=highs,
                span=guide_span,
                line_pen=pg.mkPen(color, style=QtCore.Qt.DashLine),
                region_brush=None,
                geometry_key=(
                    round(float(max_order), 6),
                    state_key,
                    str(fft_scale),
                    tuple(round(float(value), 9) for value in guide_span),
                ),
            )
            layer.set_labels(
                build_sparse_axis_labels(group, y_value=display_y_peak),
                color=color,
                text_z=41,
            )
            layer.set_z_values(40, 41)
            layer.set_visible(False)
            layer.attach(self)
            legend_entries.append(
                {
                    "label": group.get("legend_label") or "order",
                    "color": color,
                    "checked": bool(group.get("checked", True)),
                    "state_key": state_key,
                    "callback": layer.set_visible,
                }
            )
        for state_key, layer in self._frequency_guide_layers.items():
            if state_key.startswith("order_") and state_key not in active_state_keys:
                layer.set_visible(False)
        return legend_entries

    def _update_order_plot(
        self,
        document,
        axis: str,
        selection: tuple[int, int],
        *,
        fft_scale: str,
        preserve_x_range: bool,
        preserve_y_range: bool,
        previous_view: tuple[tuple[float, float], tuple[float, float]] | None,
    ) -> None:
        self.setLabel("bottom", "Order")
        self.setLabel("left", "Amplitude", units="m/s²")
        self.set_coordinate_formatter(
            lambda x, y, current=str(axis or "x").upper(): f"O={x:.4g}, A{current}={y:.4g}"
        )
        self._last_max_available_frequency_hz = 0.0

        if document is None:
            self.setTitle("Order FFT")
            return

        signal = document.get_axis_signal(axis)
        if signal is None:
            self.setTitle(f"Order FFT {axis.upper()} not available")
            return

        start_idx, end_idx = selection
        segment = np.asarray(signal[start_idx:end_idx], dtype=float)
        if segment.size < 16:
            self.setTitle("Order FFT: Selection too short")
            return

        order_input = self._build_order_input(document, segment, selection)
        if order_input is None:
            self.setTitle("Order FFT needs encoder angles, bisection, or RPM")
            return

        order_signal, revolutions, source_label = order_input
        orders, amplitudes, metadata = calculate_order_spectrum(order_signal, revolutions)
        if orders.size <= 1 or amplitudes.size <= 1:
            source_points_per_revolution = float(
                metadata.get("source_samples_per_revolution", 0.0) or 0.0
            )
            if source_points_per_revolution > 0.0:
                self.setTitle(
                    "Order FFT needs >= 8 samples/rev "
                    f"(current {source_points_per_revolution:.1f})"
                )
            else:
                self.setTitle("Order FFT: no data")
            return

        y_values = np.maximum(amplitudes, 1e-12) if fft_scale == "log" else amplitudes
        signal_curve = self.plot(
            orders,
            y_values,
            pen=pg.mkPen(FFT_SIGNAL_COLOR, width=FFT_WIDGET_SIGNAL_LINE_WIDTH),
            name="Signal",
        )
        legend_entries: list[dict] = [
            {
                "label": "Signal",
                "color": FFT_SIGNAL_COLOR,
                "checked": True,
                "callback": lambda visible, item=signal_curve: item.setVisible(bool(visible)),
            }
        ]

        max_order = float(orders[-1]) if orders.size > 0 else 0.0
        y_max = float(np.max(y_values)) if y_values.size > 0 else 0.0
        y_peak = max(y_max * 1.05, 1e-9)
        legend_entries.extend(
            self._add_order_spectrum_guides(
                max_order=max_order,
                y_peak=y_peak,
                num_teeth=int(getattr(document, "num_teeth", 0) or 0),
                fft_scale=fft_scale,
            )
        )

        self._default_x_range = (0.0, max(max_order, 1.0))
        self.setXRange(0.0, max(max_order, 1.0), padding=0.0)
        if fft_scale == "linear":
            self._default_y_range = (0.0, max(y_max * 1.25, 1e-9))
            self.setYRange(*self._default_y_range, padding=0.0)
        self.setTitle(self._format_order_title(str(axis or "x"), source_label, metadata))
        self._restore_preserved_view_range(
            previous_view,
            preserve_x_range=preserve_x_range,
            preserve_y_range=preserve_y_range,
        )
        self.set_overlay_legend(legend_entries)

    def update_plot(
        self,
        document,
        axis: str,
        selection: tuple[int, int],
        *,
        fft_domain: str,
        fft_scale: str,
        reference_snapshot=None,
        plot_mode: str = "fft",
        preserve_x_range: bool = False,
        preserve_y_range: bool = False,
    ) -> None:
        next_plot_mode = self._normalize_plot_mode(plot_mode)
        same_plot_mode = next_plot_mode == self._plot_mode
        previous_view = (
            self._capture_view_range()
            if same_plot_mode and (preserve_x_range or preserve_y_range)
            else None
        )
        self._plot_mode = next_plot_mode
        self._last_update_request = {
            "document": document,
            "axis": axis,
            "selection": tuple(selection),
            "fft_domain": fft_domain,
            "fft_scale": fft_scale,
            "reference_snapshot": reference_snapshot,
            "plot_mode": self._plot_mode,
        }
        self.clear_plot()
        self._default_x_range = None
        self._default_y_range = None
        self.setLogMode(y=(fft_scale == "log"))

        if self._plot_mode == "order":
            self._update_order_plot(
                document,
                axis,
                selection,
                fft_scale=fft_scale,
                preserve_x_range=preserve_x_range and previous_view is not None,
                preserve_y_range=preserve_y_range and previous_view is not None,
                previous_view=previous_view,
            )
            return

        # PlotItem.clear() removes curves but deliberately keeps axis state.
        # Restore the normal FFT axis and cursor formatter explicitly after an
        # order plot, including the early-return states below.
        self.setLabel("bottom", "Frequency", units="Hz")
        self.setLabel("left", "Amplitude")
        self.set_coordinate_formatter(lambda x, y: f"f={x:.1f}Hz, A={y:.4g}")
        self._last_max_available_frequency_hz = 0.0
        self._last_axis_guide_groups = []
        self._last_axis_guide_max_x = 0.0
        for state_key, layer in self._frequency_guide_layers.items():
            if state_key.startswith("order_"):
                layer.set_visible(False)

        if document is None:
            self.setTitle("FFT")
            return

        signal = document.get_axis_signal(axis)
        if signal is None:
            self.setTitle(f"FFT {axis.upper()} not available")
            return

        start_idx, end_idx = selection
        segment = np.asarray(signal[start_idx:end_idx], dtype=float)
        if len(segment) < 32:
            self.setTitle("FFT: Selection too short")
            return

        freqs, amp = calculate_fft(segment, document.fs, domain=fft_domain)
        if len(freqs) == 0:
            self.setTitle("FFT: no data")
            return

        domain_short, unit = FFT_DOMAIN_LABELS.get(fft_domain, FFT_DOMAIN_LABELS["acceleration"])
        y_values = np.maximum(amp, 1e-12) if fft_scale == "log" else amp
        legend_entries: list[dict] = []
        reference_freqs = None
        reference_values = None
        if reference_snapshot is not None:
            reference_signal = reference_snapshot.get_axis_signal(axis)
            if reference_signal is not None and len(reference_signal) >= 32:
                reference_freqs, reference_amp = calculate_fft(
                    np.asarray(reference_signal, dtype=float),
                    reference_snapshot.fs,
                    domain=fft_domain,
                )
                if len(reference_freqs) > 0:
                    reference_values = (
                        np.maximum(reference_amp, 1e-12)
                        if fft_scale == "log"
                        else reference_amp
                    )
                    reference_curve = self.plot(
                        reference_freqs,
                        reference_values,
                        pen=pg.mkPen(
                            FFT_REFERENCE_SIGNAL_COLOR,
                            width=FFT_REFERENCE_SIGNAL_LINE_WIDTH,
                        ),
                    )
                    legend_entries.append(
                        {
                            "label": "Reference",
                            "color": FFT_REFERENCE_SIGNAL_COLOR,
                            "checked": True,
                            "callback": lambda visible, item=reference_curve: item.setVisible(bool(visible)),
                        }
                    )
        signal_curve = self.plot(
            freqs,
            y_values,
            pen=pg.mkPen(FFT_SIGNAL_COLOR, width=FFT_WIDGET_SIGNAL_LINE_WIDTH),
            name="Signal",
        )
        legend_entries.append(
            {
                "label": "Signal",
                "color": FFT_SIGNAL_COLOR,
                "checked": True,
                "callback": lambda visible, item=signal_curve: item.setVisible(bool(visible)),
            }
        )

        max_freq = float(freqs[-1])
        if reference_freqs is not None and len(reference_freqs) > 0:
            max_freq = max(max_freq, float(reference_freqs[-1]))
        max_freq = max(max_freq, float(document.fs) / 2.0)
        self._last_max_available_frequency_hz = float(max_freq)
        x_max = self._display_max_frequency_hz()

        guide_spec = build_frequency_axis_guides(
            getattr(document, "smoothed_tooth_frequency_profile", None)
            or document.tooth_frequency_profile,
            rpm=document.rpm,
            num_teeth=document.num_teeth,
            start=selection[0],
            end=selection[1],
            total_samples=len(document.signal_x),
            max_freq=x_max,
        )
        guide_groups = guide_spec.get("groups", [])
        self._last_axis_guide_groups = list(guide_groups)
        self._last_axis_guide_max_x = float(x_max)
        info_row = 0
        visible_signal_values = y_values[freqs <= x_max] if len(freqs) > 0 else y_values
        if len(visible_signal_values) == 0:
            visible_signal_values = y_values
        y_peak = max(float(np.max(visible_signal_values)), 1.0) if len(visible_signal_values) > 0 else 1.0

        if fft_scale == "log":
            positive_values = y_values[np.isfinite(y_values) & (y_values > 0.0)]
            if reference_values is not None:
                positive_reference = reference_values[
                    np.isfinite(reference_values) & (reference_values > 0.0)
                ]
                if positive_reference.size:
                    positive_values = np.concatenate((positive_values, positive_reference))
            if positive_values.size:
                span_low = float(np.log10(np.min(positive_values)))
                span_high = float(np.log10(np.max(positive_values)))
            else:
                span_low, span_high = -12.0, 0.0
            span_padding = max(0.25, (span_high - span_low) * 0.2)
            guide_span = (span_low - span_padding, span_high + span_padding)
            display_y_peak = span_high
            display_text_step = max(0.15, (guide_span[1] - guide_span[0]) * 0.045)
        else:
            visible_reference_peak = 0.0
            if reference_values is not None and len(reference_values) > 0:
                if reference_freqs is not None:
                    visible_reference = reference_values[reference_freqs <= x_max]
                    if visible_reference.size:
                        visible_reference_peak = float(np.max(visible_reference))
                else:
                    visible_reference_peak = float(np.max(reference_values))
            display_y_peak = max(y_peak, visible_reference_peak, 1e-12)
            guide_span = (0.0, max(display_y_peak * 1.35, 1e-9))
            display_text_step = max(abs(display_y_peak) * 0.045, 1e-12)

        active_guide_keys: set[str] = set()
        for group in guide_groups:
            group_color = group.get("legend_color", GUIDE_INFO_TEXT_COLOR)
            if fft_scale == "log":
                info_y = guide_span[1] - display_text_step * float(info_row + 1)
            else:
                info_y = display_y_peak * max(GUIDE_INFO_TEXT_Y_FACTOR - 0.07 * info_row, 0.55)
            if group.get("info_text"):
                info_row += 1

            if group.get("guides"):
                state_key = str(group.get("state_key") or group.get("legend_label") or "harmonic")
                active_guide_keys.add(state_key)
                layer = self._frequency_guide_layers.get(state_key)
                if layer is None:
                    layer = HarmonicGuideLayer(mode="axis")
                    self._frequency_guide_layers[state_key] = layer
                draw_z = 42 if "tooth" in state_key else 40
                text_z = draw_z + 1
                if "spindle_multiples" in state_key:
                    base_text_y = display_y_peak + display_text_step
                elif "tooth_multiples" in state_key:
                    base_text_y = display_y_peak - display_text_step
                else:
                    base_text_y = display_y_peak
                centers, lows, highs = axis_guide_arrays(group)
                region_color = QtGui.QColor(pg.mkColor(group_color))
                region_color.setAlpha(GUIDE_REGION_ALPHA)
                geometry_key = (
                    id(
                        getattr(document, "smoothed_tooth_frequency_profile", None)
                        or document.tooth_frequency_profile
                    ),
                    int(selection[0]),
                    int(selection[1]),
                    round(float(x_max), 6),
                    state_key,
                    str(fft_scale),
                    tuple(round(float(value), 9) for value in guide_span),
                )
                layer.set_axis_geometry(
                    centers=centers,
                    lows=lows,
                    highs=highs,
                    span=guide_span,
                    line_pen=pg.mkPen(group_color, style=QtCore.Qt.DashLine),
                    region_brush=pg.mkBrush(region_color),
                    geometry_key=geometry_key,
                )
                labels = build_sparse_axis_labels(group, y_value=base_text_y)
                if group.get("info_text"):
                    labels.append(
                        HarmonicGuideLabel(
                            text=str(group["info_text"]),
                            x=float(GUIDE_INFO_TEXT_X),
                            y=float(info_y),
                            anchor=(0.0, 0.0),
                        )
                    )
                layer.set_labels(labels, color=str(group_color), text_z=text_z)
                layer.set_z_values(draw_z, text_z)
                layer.set_visible(False)
                layer.attach(self)
                legend_entries.append(
                    {
                        "label": group.get("legend_label") or "xfz(t)",
                        "color": group_color,
                        "checked": bool(group.get("checked", True)),
                        "state_key": state_key,
                        "callback": layer.set_visible,
                    }
                )

        for state_key, layer in self._frequency_guide_layers.items():
            if state_key not in active_guide_keys:
                layer.set_visible(False)

        if is_machine_frf_guides_enabled():
            try:
                frf_items: list[object] = []
                for eigenfreq in get_frf_frequencies(
                    document.metadata.get("machine"),
                    project_settings=document.metadata,
                ):
                    if eigenfreq <= x_max:
                        line = pg.InfiniteLine(
                            pos=float(eigenfreq),
                            angle=90,
                            pen=pg.mkPen(FRF_GUIDE_COLOR, width=FRF_GUIDE_LINE_WIDTH, style=QtCore.Qt.DashDotLine),
                        )
                        self.addItem(line)
                        frf_items.append(line)
                if frf_items:
                    legend_entries.append(
                        {
                            "label": "FRF",
                            "color": FRF_GUIDE_COLOR,
                            "checked": True,
                            "callback": lambda visible, items=tuple(frf_items): [
                                item.setVisible(bool(visible)) for item in items
                            ],
                        }
                    )
            except Exception:
                pass

        self._default_x_range = (0.0, float(x_max))
        self.setXRange(0, x_max, padding=0.0)
        if fft_scale == "linear" and len(y_values) > 0:
            max_amp = float(np.max(visible_signal_values))
            if reference_values is not None and len(reference_values) > 0:
                if reference_freqs is not None:
                    visible_reference_values = reference_values[reference_freqs <= x_max]
                    if len(visible_reference_values) == 0:
                        visible_reference_values = reference_values
                else:
                    visible_reference_values = reference_values
                max_amp = max(max_amp, float(np.max(visible_reference_values)))
            y_max = max(max_amp * 1.15, 1e-9)
            self._default_y_range = (0.0, float(y_max))
            self.setYRange(0, y_max, padding=0.0)
        title_details = fft_title_details(len(segment), document.fs)
        title_suffix = f" ({join_title_details(*title_details)})" if title_details else ""
        self.setTitle(f"FFT {axis.upper()} - {domain_short}{title_suffix}")
        self.setLabel("left", "Amplitude", units=unit)
        self._restore_preserved_view_range(
            previous_view,
            preserve_x_range=preserve_x_range,
            preserve_y_range=preserve_y_range,
        )
        self.set_overlay_legend(legend_entries)

    def _capture_view_range(self) -> tuple[tuple[float, float], tuple[float, float]] | None:
        try:
            x_range, y_range = self.viewRange()
        except Exception:
            return None
        if len(x_range) != 2 or len(y_range) != 2:
            return None
        return (
            (float(x_range[0]), float(x_range[1])),
            (float(y_range[0]), float(y_range[1])),
        )

    def _restore_preserved_view_range(
        self,
        previous_view: tuple[tuple[float, float], tuple[float, float]] | None,
        *,
        preserve_x_range: bool,
        preserve_y_range: bool,
    ) -> None:
        if previous_view is None:
            return
        (x_prev0, x_prev1), (y_prev0, y_prev1) = previous_view
        if preserve_x_range:
            x0 = float(x_prev0)
            x1 = float(x_prev1)
            if np.isfinite(x0) and np.isfinite(x1) and x1 > x0:
                self.setXRange(x0, x1, padding=0.0)
        if preserve_y_range:
            y0 = float(y_prev0)
            y1 = float(y_prev1)
            if np.isfinite(y0) and np.isfinite(y1) and y1 > y0:
                self.setYRange(y0, y1, padding=0.0)

    def show_deferred_state(
        self,
        title: str = "FFT paused",
        *,
        action_text: str | None = None,
        action_callback=None,
    ) -> None:
        self.clear_plot()
        self._default_x_range = None
        self._default_y_range = None
        self.setLogMode(y=False)
        self.setLabel("bottom", "")
        self.setLabel("left", "")
        self.setTitle(title)
        self.setXRange(0.0, 1.0, padding=0.0)
        self.setYRange(0.0, 1.0, padding=0.0)
        self.enableAutoRange(axis="x", enable=False)
        self.enableAutoRange(axis="y", enable=False)
        placeholder_text = (
            "Large Selection\nLoad details manually"
            if title == "FFT paused"
            else str(title)
        )
        placeholder = pg.TextItem(
            placeholder_text,
            color=PLACEHOLDER_TEXT_COLOR,
            anchor=(0.5, 0.5),
        )
        placeholder.setPos(0.5, 0.5)
        self.addItem(placeholder)
        if action_text and callable(action_callback):
            self.set_center_action(action_text, action_callback)
