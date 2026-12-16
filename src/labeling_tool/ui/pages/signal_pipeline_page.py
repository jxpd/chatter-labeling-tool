# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Signal Pipeline page: an interactive, view-only signal-processing explorer.

The page has an editable pipeline (each step of the standard acceleration->position
chain is a node: enable/disable, detrend type, integration method, filter) plus two
configurable preview slots. A slot can show:

- "Acceleration (raw)"        -> the interactive labeling plot (OverviewPlotWidget)
- "Acceleration (detrended)"  -> same interactive plot, but on the pre-integration
                                  (detrended) signal, via a transparent document proxy
- "Velocity" / "Position"     -> a processed trace for the current selection
- "Orbit (X-Y)"               -> the rich orbit (OrbitWidget) for the current selection

A single shared *selection* ties everything together: the acceleration views show the
whole signal with the selected interval highlighted, while
the velocity/position/orbit views are computed for that interval. Navigating batches
(buttons or the Left/Right arrow keys) moves the selection, so picking, say, the orbit
in one slot lets the user step through batches and see each section's result.

It is deliberately *view-only*: edits here change only this preview. Labels, metrics,
and ML features always run the frozen standard pipeline (``apply_signal_processing``
with no spec), so experimenting can never change model inputs. The page holds its own
editable spec; it never touches ``STANDARD_POSITION_PIPELINE_SPEC``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from labeling_tool.core.signal_processing import (
    DETREND_TYPE_OPTIONS,
    FILTER_TYPE_OPTIONS,
    INTEGRATION_METHOD_OPTIONS,
    apply_signal_processing_to_domain,
    describe_pipeline_step,
    orbit_correction_flags,
    position_pipeline_spec,
)
from labeling_tool.ui.constants import (
    INFO_HINT_TEXT_COLOR,
    PAGE_TITLE_STYLE_LARGE,
)
from labeling_tool.ui.widgets.orbit_widget import OrbitWidget
from labeling_tool.ui.widgets.overview_plot import OverviewPlotWidget
from labeling_tool.ui.widgets.plot_utils import downsample_uniform
from labeling_tool.ui.widgets.tracking_plot_widget import TrackingPlotWidget

# Limit the number of samples integrated for a whole-signal preview.
PREVIEW_MAX_INPUT_SAMPLES = 60_000
PREVIEW_PLOT_POINTS = 4_000

VELOCITY_PEN = pg.mkPen("#2ca02c", width=1)
POSITION_PEN = pg.mkPen("#d62728", width=1)


@dataclass
class _AxisData:
    """Processed-trace data for one channel and the current selection."""

    times: np.ndarray
    series: np.ndarray | None
    error: str | None


class _ProcessedSignalDocument:
    """Adapter that makes ``OverviewPlotWidget`` display a processed channel.

    Every pipeline op preserves the sample count, so a processed channel stays
    perfectly aligned with the real document's labels, batch ranges, sampling, and
    duration. This wrapper therefore reuses the real document for everything and only
    overrides the *plotted signal* (``get_axis_signal``), letting the interactive
    overview (selection and label overlays) work unchanged. Processed
    channels are computed lazily and cached.
    """

    def __init__(self, document, transform):
        # Set the wrapped document first so __getattr__ can never recurse.
        self._document = document
        self._transform = transform
        self._cache: dict[str, np.ndarray | None] = {}

    def __getattr__(self, name):
        return getattr(self._document, name)

    def get_axis_signal(self, axis):
        if axis not in self._cache:
            raw = self._document.get_axis_signal(axis)
            self._cache[axis] = None if raw is None else self._transform(np.asarray(raw, dtype=float))
        return self._cache[axis]


class SignalPipelinePage(QtWidgets.QWidget):
    """Editable pipeline diagram plus two selection-driven preview slots."""

    statusMessage = QtCore.Signal(str)
    # Propagate selection changes to the other measurement pages.
    selectionChanged = QtCore.Signal(int, int)

    # Label track shown on the interactive acceleration views (matches the labeling
    # pages' default).
    _LABEL_TRACK = "stability"

    # Display label -> axis key on the document. Rebuilt per document so only the
    # channels that actually exist are offered.
    _AXES = (("X", "x"), ("Y", "y"), ("Z", "z"))

    # Per-slot content choices. The acceleration views use the interactive overview;
    # velocity/position follow the selected channel; the orbit uses X-Y position.
    _CONTENT_OPTIONS = (
        ("acc_raw", "Acceleration (raw)"),
        ("acc_proc", "Acceleration (detrended, pre-integration)"),
        ("velocity", "Velocity"),
        ("position", "Position"),
        ("orbit", "Orbit (X–Y)"),
    )
    _DEFAULT_SLOT_CONTENT = ("acc_raw", "orbit")

    def __init__(self, parent=None):
        super().__init__(parent)
        self.document = None
        # Edit a copy so UI changes do not affect the default pipeline.
        self._spec = position_pipeline_spec()
        # Bumped on every spec edit so cached, spec-dependent views (the detrended
        # overview proxy) know when to recompute.
        self._spec_version = 0
        self._axis = "x"
        # Selection mode: batch (click/arrow pick a batch) or free (drag/arrow pick an
        # arbitrary interval), toggled with M -- same semantics as the dashboard.
        self._batch_mode = True
        # Shared selection (sample range) and current batch index; drive all slots.
        self._selection: tuple[int, int] | None = None
        self._batch_index = 0
        # Cached detrended-signal proxy for the current spec version.
        self._proc_doc: _ProcessedSignalDocument | None = None
        self._proc_doc_version = -1
        # Guards against value-change signals firing while we repopulate controls.
        self._populating = False
        self._slots: list[dict] = []
        self._build_ui()
        self.set_document(None)

    # UI
    def _build_ui(self) -> None:
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)

        title = QtWidgets.QLabel("Signal Pipeline")
        title.setStyleSheet(PAGE_TITLE_STYLE_LARGE)
        layout.addWidget(title)

        hint = QtWidgets.QLabel(
            "Experiment with the acceleration→position pipeline. The acceleration "
            "views are the interactive labeling plot with labels: click or "
            "use ←/→ to step batches, press M for free mode (drag to select), and the "
            "velocity/position/orbit views update for the selected interval. Press H "
            "to reset all views. Changes "
            "here only affect this preview — labels, metrics, and ML features always "
            "use the standard pipeline."
        )
        hint.setWordWrap(True)
        hint.setStyleSheet(f"color: {INFO_HINT_TEXT_COLOR};")
        layout.addWidget(hint)

        controls = QtWidgets.QHBoxLayout()
        controls.addWidget(QtWidgets.QLabel("Channel:"))
        self._axis_combo = QtWidgets.QComboBox()
        self._axis_combo.currentIndexChanged.connect(self._on_axis_changed)
        controls.addWidget(self._axis_combo)
        controls.addSpacing(16)
        self._mode_button = QtWidgets.QPushButton("Mode: Batch")
        self._mode_button.setToolTip("Switch between Batch and Free selection (M).")
        self._mode_button.clicked.connect(self._toggle_mode)
        controls.addWidget(self._mode_button)
        self._prev_batch_button = QtWidgets.QPushButton("← Batch")
        self._prev_batch_button.clicked.connect(lambda: self._shift_batch(-1))
        controls.addWidget(self._prev_batch_button)
        self._batch_label = QtWidgets.QLabel("No batches")
        controls.addWidget(self._batch_label)
        self._next_batch_button = QtWidgets.QPushButton("Batch →")
        self._next_batch_button.clicked.connect(lambda: self._shift_batch(1))
        controls.addWidget(self._next_batch_button)
        controls.addStretch(1)
        self._reset_button = QtWidgets.QPushButton("Reset to standard")
        self._reset_button.clicked.connect(self._reset_to_standard)
        controls.addWidget(self._reset_button)
        layout.addLayout(controls)

        # Scope the dashboard shortcuts to the active page.
        for key, direction in ((QtCore.Qt.Key_Left, "left"), (QtCore.Qt.Key_Right, "right")):
            shortcut = QtGui.QShortcut(QtGui.QKeySequence(key), self)
            shortcut.setContext(QtCore.Qt.WidgetWithChildrenShortcut)
            shortcut.activated.connect(lambda d=direction: self._navigate(d))
        mode_shortcut = QtGui.QShortcut(QtGui.QKeySequence(QtCore.Qt.Key_M), self)
        mode_shortcut.setContext(QtCore.Qt.WidgetWithChildrenShortcut)
        mode_shortcut.activated.connect(self._toggle_mode)
        for key in (QtCore.Qt.Key_H, QtCore.Qt.Key_Home):
            home_shortcut = QtGui.QShortcut(QtGui.QKeySequence(key), self)
            home_shortcut.setContext(QtCore.Qt.WidgetWithChildrenShortcut)
            home_shortcut.activated.connect(self._home_view)

        splitter = QtWidgets.QSplitter(QtCore.Qt.Horizontal)

        editor_scroll = QtWidgets.QScrollArea()
        editor_scroll.setWidgetResizable(True)
        editor_host = QtWidgets.QWidget()
        self._editor_layout = QtWidgets.QVBoxLayout(editor_host)
        self._editor_layout.setContentsMargins(0, 0, 0, 0)
        self._editor_layout.setSpacing(6)
        self._editor_layout.addStretch(1)
        editor_scroll.setWidget(editor_host)
        splitter.addWidget(editor_scroll)

        preview = QtWidgets.QWidget()
        preview_layout = QtWidgets.QVBoxLayout(preview)
        preview_layout.setContentsMargins(0, 0, 0, 0)
        for default_key in self._DEFAULT_SLOT_CONTENT:
            preview_layout.addWidget(self._make_preview_slot(default_key))
        splitter.addWidget(preview)

        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([360, 720])
        layout.addWidget(splitter, stretch=1)

        self._summary_label = QtWidgets.QLabel()
        self._summary_label.setWordWrap(True)
        self._summary_label.setStyleSheet(f"color: {INFO_HINT_TEXT_COLOR};")
        layout.addWidget(self._summary_label)

        self._rebuild_editor()

    def _make_preview_slot(self, default_key: str) -> QtWidgets.QWidget:
        """Build one preview slot: a content selector above a swappable plot stack."""
        slot_index = len(self._slots) + 1
        container = QtWidgets.QWidget()
        column = QtWidgets.QVBoxLayout(container)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(4)

        header = QtWidgets.QHBoxLayout()
        header.addWidget(QtWidgets.QLabel("Show:"))
        combo = QtWidgets.QComboBox()
        for key, label in self._CONTENT_OPTIONS:
            combo.addItem(label, key)
        # Select the default before connecting so we don't fire a spurious refresh.
        default_index = next(i for i, (key, _) in enumerate(self._CONTENT_OPTIONS) if key == default_key)
        combo.setCurrentIndex(default_index)
        combo.currentIndexChanged.connect(lambda _index: self._refresh_preview())
        header.addWidget(combo)
        header.addStretch(1)
        column.addLayout(header)

        # Stack: processed-trace plot, rich orbit, and the interactive overview (the
        # main labeling plot, reused for both raw and detrended acceleration). All are
        # project widgets, so theme and right-click menu match the rest of the tool.
        stack = QtWidgets.QStackedWidget()
        trace_plot = TrackingPlotWidget()
        orbit_plot = OrbitWidget()
        overview_plot = OverviewPlotWidget()
        trace_plot.setObjectName(f"signal_pipeline_trace_slot_{slot_index}")
        trace_plot.set_legend_config_key(f"signal_pipeline_trace_slot_{slot_index}")
        orbit_plot.plot_2d.setObjectName(f"signal_pipeline_orbit_slot_{slot_index}")
        orbit_plot.set_legend_config_key(f"signal_pipeline_orbit_slot_{slot_index}")
        overview_plot.setObjectName(f"signal_pipeline_overview_slot_{slot_index}")
        overview_plot.set_legend_config_key(f"signal_pipeline_overview_slot_{slot_index}")
        trace_plot.set_export_name_hint("Signal Pipeline Trace")
        orbit_plot.plot_2d.set_export_name_hint("Signal Pipeline Orbit")
        overview_plot.set_export_name_hint("Signal Pipeline Overview")
        overview_plot.set_label_context_menu_enabled(False)
        # Clicking selects the batch under the cursor; dragging selects an interval
        # (the same interactions as the main overview). Both update the shared
        # selection and broadcast it to the other pages.
        overview_plot.pointActivated.connect(self._on_overview_point_clicked)
        overview_plot.selectionChanged.connect(self._on_overview_drag_selection)
        stack.addWidget(trace_plot)
        stack.addWidget(orbit_plot)
        stack.addWidget(overview_plot)
        column.addWidget(stack)

        self._slots.append(
            {
                "combo": combo,
                "stack": stack,
                "trace_plot": trace_plot,
                "orbit_plot": orbit_plot,
                "overview_plot": overview_plot,
                # What the overview currently shows: ("raw", None) or ("proc", version).
                # Lets us skip the expensive set_document when nothing relevant changed.
                "overview_state": None,
            }
        )
        return container

    def _rebuild_editor(self) -> None:
        """Rebuild the step cards from the current spec (order = pipeline order)."""
        # Drop every existing card but keep the trailing stretch at the end.
        while self._editor_layout.count() > 1:
            item = self._editor_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()

        for index, step in enumerate(self._spec):
            card = self._make_step_card(index, step)
            self._editor_layout.insertWidget(self._editor_layout.count() - 1, card)

    # Friendly titles for the node enable checkboxes.
    _NODE_TITLES = {
        "detrend": "Detrend",
        "integrate": "Integrate",
        "filter": "Filter",
        "periodic_regression": "Periodic regression",
        "center_correction": "Center-point correction",
    }

    def _make_step_card(self, index: int, step: dict) -> QtWidgets.QWidget:
        """Build one editable node for a single pipeline step.

        The filter node spans two lines (band type on top, cutoffs/order below) so the
        card stays narrow; every other node is a single row.
        """
        self._populating = True
        op = str(step.get("op", "")).lower()
        params = step.get("params") or {}
        card = QtWidgets.QFrame()
        card.setFrameShape(QtWidgets.QFrame.StyledPanel)

        number = QtWidgets.QLabel(f"{index + 1}.")
        number.setFixedWidth(20)
        # The enable checkbox doubles as the node's title; apply_signal_processing
        # simply skips disabled steps.
        enabled_box = QtWidgets.QCheckBox(self._node_title(index, op))
        enabled_box.setChecked(bool(step.get("enabled", True)))
        enabled_box.toggled.connect(lambda checked, i=index: self._set_step_enabled(i, checked))

        if op == "filter":
            self._build_filter_card(card, index, params, number, enabled_box)
        else:
            row = QtWidgets.QHBoxLayout(card)
            row.setContentsMargins(8, 6, 8, 6)
            row.setSpacing(8)
            row.addWidget(number)
            row.addWidget(enabled_box)
            row.addStretch(1)
            if op == "detrend":
                detrend_type = str(params.get("type", "constant"))
                row.addWidget(self._make_choice_combo(
                    DETREND_TYPE_OPTIONS,
                    detrend_type,
                    lambda value, i=index: self._on_detrend_type_changed(i, value),
                ))
                self._add_detrend_param_widgets(row, index, params, detrend_type)
            elif op == "integrate":
                method = str(params.get("method", "trapezoidal"))
                row.addWidget(self._make_choice_combo(
                    INTEGRATION_METHOD_OPTIONS,
                    method,
                    lambda value, i=index: self._on_integrate_method_changed(i, value),
                ))
                self._add_integrate_param_widgets(row, index, params, method)
            # periodic_regression / center_correction are enable-only (no parameters).

        self._populating = False
        return card

    def _build_filter_card(self, card, index: int, params: dict, number, enabled_box) -> None:
        """Lay out a filter node on two lines: [#][enable][band type] / [cutoffs][order]."""
        btype = str(params.get("btype", "highpass")).lower()
        cutoff_spin = self._make_cutoff_spin(float(params.get("cutoff_hz", 0.0) or 0.0), index, "cutoff_hz")
        # The high edge is only meaningful for a band-pass; disable it otherwise.
        high_spin = self._make_cutoff_spin(float(params.get("cutoff_hi_hz", 0.0) or 0.0), index, "cutoff_hi_hz")
        high_spin.setEnabled(btype == "bandpass")
        btype_combo = QtWidgets.QComboBox()
        btype_combo.addItems(list(FILTER_TYPE_OPTIONS))
        if btype in FILTER_TYPE_OPTIONS:
            btype_combo.setCurrentText(btype)
        btype_combo.currentTextChanged.connect(
            lambda value, i=index, hs=high_spin: self._on_filter_btype_changed(i, value, hs)
        )

        outer = QtWidgets.QVBoxLayout(card)
        outer.setContentsMargins(8, 6, 8, 6)
        outer.setSpacing(4)
        line1 = QtWidgets.QHBoxLayout()
        line1.addWidget(number)
        line1.addWidget(enabled_box)
        line1.addWidget(btype_combo)
        line1.addStretch(1)
        line2 = QtWidgets.QHBoxLayout()
        line2.addWidget(QtWidgets.QLabel("cutoff"))
        line2.addWidget(cutoff_spin)
        line2.addWidget(QtWidgets.QLabel("–"))
        line2.addWidget(high_spin)
        line2.addWidget(QtWidgets.QLabel("order"))
        line2.addWidget(self._make_order_spin(int(params.get("order", 6)), index))
        line2.addStretch(1)
        outer.addLayout(line1)
        outer.addLayout(line2)

    def _node_title(self, index: int, op: str) -> str:
        if op == "filter":
            return f"{self._filter_domain_name(index)} filter"
        return self._NODE_TITLES.get(op, op.capitalize())

    def _filter_domain_name(self, index: int) -> str:
        preceding_integrations = sum(
            1
            for step in self._spec[:index]
            if isinstance(step, dict) and str(step.get("op", "")).lower() == "integrate"
        )
        if preceding_integrations <= 0:
            return "Acceleration"
        if preceding_integrations == 1:
            return "Velocity"
        return "Position"

    def _on_filter_btype_changed(self, index: int, value: str, high_spin: QtWidgets.QDoubleSpinBox) -> None:
        if self._populating:
            return
        if 0 <= index < len(self._spec):
            self._spec[index].setdefault("params", {})["btype"] = value
        high_spin.setEnabled(value == "bandpass")
        self._on_spec_changed()

    def _make_choice_combo(self, options, current: str, callback) -> QtWidgets.QComboBox:
        combo = QtWidgets.QComboBox()
        combo.addItems(list(options))
        if current in options:
            combo.setCurrentText(current)
        combo.currentTextChanged.connect(callback)
        return combo

    def _add_detrend_param_widgets(self, row: QtWidgets.QHBoxLayout, index: int, params: dict, detrend_type: str) -> None:
        if str(detrend_type).lower() != "moving_average":
            return
        row.addWidget(QtWidgets.QLabel("window"))
        row.addWidget(self._make_seconds_spin(
            float(params.get("window_s", 0.1) or 0.1),
            index,
            "window_s",
            minimum=0.001,
            maximum=60.0,
            step=0.05,
            decimals=3,
        ))

    def _add_integrate_param_widgets(self, row: QtWidgets.QHBoxLayout, index: int, params: dict, method: str) -> None:
        method = str(method).lower()
        if method == "frequency":
            row.addWidget(QtWidgets.QLabel("low cut"))
            row.addWidget(self._make_cutoff_spin(float(params.get("cutoff_hz", 0.0) or 0.0), index, "cutoff_hz"))
        elif method == "leaky":
            row.addWidget(QtWidgets.QLabel("tau"))
            row.addWidget(self._make_seconds_spin(
                float(params.get("tau_s", 1.0) or 1.0),
                index,
                "tau_s",
                minimum=0.001,
                maximum=60.0,
                step=0.1,
                decimals=3,
            ))

    def _make_cutoff_spin(self, value: float, index: int, param_key: str = "cutoff_hz") -> QtWidgets.QDoubleSpinBox:
        spin = QtWidgets.QDoubleSpinBox()
        spin.setRange(0.0, self._max_cutoff_hz())
        spin.setDecimals(1)
        spin.setSingleStep(10.0)
        spin.setSuffix(" Hz")
        spin.setValue(value)
        spin.valueChanged.connect(lambda v, i=index, key=param_key: self._set_step_param(i, key, float(v)))
        return spin

    def _make_seconds_spin(
        self,
        value: float,
        index: int,
        param_key: str,
        *,
        minimum: float,
        maximum: float,
        step: float,
        decimals: int,
    ) -> QtWidgets.QDoubleSpinBox:
        spin = QtWidgets.QDoubleSpinBox()
        spin.setRange(float(minimum), float(maximum))
        spin.setDecimals(int(decimals))
        spin.setSingleStep(float(step))
        spin.setSuffix(" s")
        spin.setValue(float(value))
        spin.valueChanged.connect(lambda v, i=index, key=param_key: self._set_step_param(i, key, float(v)))
        return spin

    def _make_order_spin(self, value: int, index: int) -> QtWidgets.QSpinBox:
        spin = QtWidgets.QSpinBox()
        spin.setRange(1, 10)
        spin.setValue(value)
        spin.valueChanged.connect(lambda v, i=index: self._set_step_param(i, "order", int(v)))
        return spin

    def _max_cutoff_hz(self) -> float:
        """Keep the cutoff strictly below Nyquist so the Butterworth design is valid."""
        if self.document is not None and float(self.document.fs) > 0:
            return max(1.0, float(self.document.fs) / 2.0 - 1.0)
        return 5000.0

    # editing
    def _on_spec_changed(self) -> None:
        """Invalidate spec-dependent caches and refresh after any pipeline edit."""
        self._spec_version += 1
        self._refresh_preview()

    def _on_detrend_type_changed(self, index: int, value: str) -> None:
        if self._populating or not (0 <= index < len(self._spec)):
            return
        params = self._spec[index].setdefault("params", {})
        params["type"] = value
        if str(value).lower() == "moving_average":
            params.setdefault("window_s", 0.1)
        self._rebuild_editor()
        self._on_spec_changed()

    def _on_integrate_method_changed(self, index: int, value: str) -> None:
        if self._populating or not (0 <= index < len(self._spec)):
            return
        params = self._spec[index].setdefault("params", {})
        params["method"] = value
        if str(value).lower() == "frequency":
            params.setdefault("cutoff_hz", 0.0)
        elif str(value).lower() == "leaky":
            params.setdefault("tau_s", 1.0)
        self._rebuild_editor()
        self._on_spec_changed()

    def _set_step_enabled(self, index: int, enabled: bool) -> None:
        if self._populating or not (0 <= index < len(self._spec)):
            return
        self._spec[index]["enabled"] = bool(enabled)
        self._on_spec_changed()

    def _set_step_param(self, index: int, key: str, value) -> None:
        if self._populating or not (0 <= index < len(self._spec)):
            return
        self._spec[index].setdefault("params", {})[key] = value
        self._on_spec_changed()

    def _on_axis_changed(self, _index: int) -> None:
        if self._populating:
            return
        axis = self._axis_combo.currentData()
        if axis:
            self._axis = str(axis)
            self._refresh_preview()

    def _reset_to_standard(self) -> None:
        self._spec = position_pipeline_spec()
        self._rebuild_editor()
        self._on_spec_changed()
        self.statusMessage.emit("Signal Pipeline reset to standard.")

    def _home_view(self) -> None:
        self._reset_views()
        self.statusMessage.emit("Signal Pipeline views reset.")

    def _reset_views(self) -> None:
        for slot in self._slots:
            trace_plot = slot.get("trace_plot")
            orbit_plot = slot.get("orbit_plot")
            overview_plot = slot.get("overview_plot")
            if hasattr(trace_plot, "reset_view"):
                trace_plot.reset_view()
            if hasattr(orbit_plot, "reset_view"):
                orbit_plot.reset_view()
            if hasattr(overview_plot, "reset_view"):
                overview_plot.reset_view(full_range=True)

    def _shift_batch(self, delta: int) -> None:
        """Move the shared selection to an adjacent batch (arrow keys / buttons)."""
        ranges = self.document.batch_ranges if self.document is not None else None
        if not ranges:
            return
        new_index = max(0, min(len(ranges) - 1, self._batch_index + int(delta)))
        if new_index == self._batch_index:
            return
        self._apply_local_selection((int(ranges[new_index][0]), int(ranges[new_index][1])), new_index)
        self.statusMessage.emit(f"Batch {new_index + 1}/{len(ranges)}")

    def _navigate(self, direction: str) -> None:
        """Arrow keys: step batches in batch mode, slide the interval in free mode."""
        if self.document is None or self._selection is None:
            return
        if self._batch_mode:
            self._shift_batch(-1 if direction == "left" else 1)
            return
        # Free mode: slide the current interval left/right by its own width.
        start, end = self._selection
        width = max(1, end - start)
        n = len(self.document.signal_x)
        new_start = start - width if direction == "left" else start + width
        new_start = max(0, min(new_start, max(0, n - width)))
        new_end = min(n, new_start + width)
        if (new_start, new_end) != self._selection:
            self._apply_local_selection((new_start, new_end), self._batch_index_for_sample(new_start) or 0)

    def _toggle_mode(self) -> None:
        self._set_batch_mode(not self._batch_mode)

    def _set_batch_mode(self, batch: bool) -> None:
        """Switch between batch and free selection (the dashboard's M toggle)."""
        self._batch_mode = bool(batch)
        self._mode_button.setText("Mode: Batch" if self._batch_mode else "Mode: Free")
        # Re-render so the overview region becomes movable (free) or locked (batch).
        self._refresh_preview()
        self.statusMessage.emit("Batch mode." if self._batch_mode else "Free selection mode.")

    def _batch_index_for_sample(self, sample_idx: int) -> int | None:
        """Return the index of the batch containing a sample (mirrors the main page)."""
        ranges = self.document.batch_ranges if self.document is not None else None
        if not ranges:
            return None
        for idx, (start, end) in enumerate(ranges):
            if start <= sample_idx < end:
                return idx
            if sample_idx < start:
                return max(0, idx - 1)
        return len(ranges) - 1

    def _apply_local_selection(self, selection: tuple[int, int], batch_index: int, *, emit: bool = True) -> None:
        """Update the shared selection from a user action and (optionally) broadcast it."""
        self._selection = (int(selection[0]), int(selection[1]))
        self._batch_index = int(batch_index)
        self._refresh_preview()
        if emit:
            self.selectionChanged.emit(self._selection[0], self._selection[1])

    def _on_overview_point_clicked(self, sample_idx: int) -> None:
        """Click on an acceleration view selects the batch under the cursor."""
        idx = self._batch_index_for_sample(int(sample_idx))
        if idx is None:
            return
        start, end = self.document.batch_ranges[idx]
        self._apply_local_selection((int(start), int(end)), idx)

    def _on_overview_drag_selection(self, start_idx: int, end_idx: int) -> None:
        """Drag on an acceleration view selects an arbitrary interval."""
        if self.document is None or end_idx <= start_idx:
            return
        self._apply_local_selection((int(start_idx), int(end_idx)), self._batch_index_for_sample(int(start_idx)) or 0)

    # global selection sync
    def get_selection(self) -> tuple[int, int]:
        return self._selection or (0, 0)

    def set_selection(self, selection, *, emit_signal: bool = False, guard_large_selection: bool = False) -> bool:
        """Apply a selection pushed in from another page (global sync). Redraws."""
        if self.document is None:
            return False
        n = len(self.document.signal_x)
        start = max(0, min(int(selection[0]), max(0, n - 1)))
        end = max(start + 1, min(int(selection[1]), n))
        self._apply_local_selection((start, end), self._batch_index_for_sample(start) or 0, emit=emit_signal)
        return True

    def set_selection_state(self, selection) -> bool:
        """Cheap selection update used while the page is hidden (stores, no redraw)."""
        if self.document is None:
            return False
        self._selection = (int(selection[0]), int(selection[1]))
        self._batch_index = self._batch_index_for_sample(self._selection[0]) or 0
        self._update_batch_controls()
        return True

    # document
    def set_document(self, document, *, refresh_view: bool = True) -> None:
        """Receive the active measurement and refresh the preview."""
        self.document = document
        # New document -> invalidate the processed proxy and force the overviews to
        # rebuild on their next render.
        self._proc_doc = None
        for slot in self._slots:
            slot["overview_state"] = None
        self._populate_axis_combo()
        # The Nyquist limit changed with the new sample rate; rebuild the cards so the
        # cutoff spin range is valid for this file.
        self._rebuild_editor()
        # Start on the first batch (or the whole signal if there are no batches).
        self._batch_index = 0
        if document is None:
            self._selection = None
        else:
            ranges = document.batch_ranges or []
            self._selection = (
                (int(ranges[0][0]), int(ranges[0][1])) if ranges else (0, len(document.signal_x))
            )
        if refresh_view:
            self._refresh_preview()

    def _populate_axis_combo(self) -> None:
        self._populating = True
        self._axis_combo.clear()
        available = []
        if self.document is not None:
            for label, key in self._AXES:
                if self._axis_signal(key) is not None:
                    self._axis_combo.addItem(label, key)
                    available.append(key)
        # Fall back to the first available channel if the current one is gone.
        if self._axis not in available:
            self._axis = available[0] if available else "x"
        if available:
            self._axis_combo.setCurrentIndex(available.index(self._axis))
        self._axis_combo.setEnabled(bool(available))
        self._populating = False

    def _axis_signal(self, axis: str) -> np.ndarray | None:
        if self.document is None:
            return None
        signal = getattr(self.document, f"signal_{axis}", None)
        if signal is None or len(signal) == 0:
            return None
        return np.asarray(signal, dtype=float).ravel()

    def _processed_document(self) -> _ProcessedSignalDocument | None:
        """Return a cached proxy whose channels are the detrended (pre-integration)
        signal for the current spec. Rebuilt only when the spec changes."""
        if self.document is None:
            return None
        if self._proc_doc is None or self._proc_doc_version != self._spec_version:
            spec = [dict(step) for step in self._spec]  # stable snapshot for this version
            fs = float(self.document.fs)

            def transform(signal: np.ndarray, _spec=spec, _fs=fs) -> np.ndarray:
                # The "acceleration" domain is the signal after the steps before the
                # first integration (the detrends). Fall back to the input if the spec
                # is momentarily invalid so the overview never crashes.
                try:
                    processed = apply_signal_processing_to_domain(signal, _fs, "acceleration", _spec)
                    return signal if processed is None else processed
                except ValueError:
                    return signal

            self._proc_doc = _ProcessedSignalDocument(self.document, transform)
            self._proc_doc_version = self._spec_version
        return self._proc_doc

    # preview
    def _update_summary(self) -> None:
        chain = "  →  ".join(describe_pipeline_step(step) for step in self._spec)
        self._summary_label.setText(f"Active pipeline:  {chain}")

    def _update_batch_controls(self) -> None:
        ranges = self.document.batch_ranges if self.document is not None else []
        count = len(ranges or [])
        self._batch_label.setText(f"Batch {self._batch_index + 1}/{count}" if count else "No batches")
        # Batch stepping only applies in batch mode (like the dashboard).
        can_step = self._batch_mode and count > 0
        self._prev_batch_button.setEnabled(can_step and self._batch_index > 0)
        self._next_batch_button.setEnabled(can_step and self._batch_index < count - 1)

    def _refresh_preview(self) -> None:
        """Recompute and redraw every preview slot for the current spec/selection."""
        self._update_summary()
        self._update_batch_controls()
        if self.document is None or self._selection is None:
            for slot in self._slots:
                slot["stack"].setCurrentWidget(slot["trace_plot"])
                self._show_slot_message(slot["trace_plot"], "Open a measurement to preview the pipeline.")
            return

        fs = float(self.document.fs)
        # Reuse processed traces across slots that display the same channel.
        cache: dict[tuple[str, str], _AxisData | None] = {}
        for slot in self._slots:
            self._render_slot(slot, fs, cache)

    def _render_slot(self, slot: dict, fs: float, cache: dict) -> None:
        key = slot["combo"].currentData()
        if key == "acc_raw":
            self._show_overview(slot, processed=False)
        elif key == "acc_proc":
            self._show_overview(slot, processed=True)
        elif key == "orbit":
            slot["stack"].setCurrentWidget(slot["orbit_plot"])
            self._render_orbit(slot["orbit_plot"])
        else:
            slot["stack"].setCurrentWidget(slot["trace_plot"])
            self._render_trace(slot["trace_plot"], key, fs, cache)

    def _show_overview(self, slot: dict, *, processed: bool) -> None:
        """Show the interactive labeling plot for raw or detrended acceleration.

        The heavy ``set_document`` (curves + label overlays) only runs
        when the displayed signal actually changed; moving the selection is cheap.
        """
        overview = slot["overview_plot"]
        target_state = ("proc", self._spec_version) if processed else ("raw", None)
        if slot["overview_state"] != target_state:
            overview.set_label_track(self._LABEL_TRACK)
            overview.set_document(self._processed_document() if processed else self.document)
            slot["overview_state"] = target_state
        # Only the current selection is highlighted. In free mode the region is
        # movable so the user can drag to select an interval.
        overview.set_selection(self._selection, batch_mode=self._batch_mode)
        slot["stack"].setCurrentWidget(overview)

    def _selection_segment(self, signal: np.ndarray) -> tuple[np.ndarray, int]:
        """Return the selected slice of a signal (capped) and its start index."""
        start, end = self._selection
        start = max(0, int(start))
        end = max(start + 1, min(int(end), signal.size))
        segment = signal[start:end]
        if segment.size > PREVIEW_MAX_INPUT_SAMPLES:
            segment = segment[:PREVIEW_MAX_INPUT_SAMPLES]
        return segment, start

    def _axis_data(self, axis: str, fs: float, target_domain: str, cache: dict) -> _AxisData | None:
        """Compute (and memoize) the processed stages for one channel's selection."""
        cache_key = (axis, target_domain)
        if cache_key in cache:
            return cache[cache_key]
        signal = self._axis_signal(axis)
        if signal is None:
            cache[cache_key] = None
            return None
        segment, start = self._selection_segment(signal)
        times = (np.arange(segment.size, dtype=float) + start) / fs if fs > 0 else np.arange(segment.size, dtype=float)
        try:
            series = apply_signal_processing_to_domain(segment, fs, target_domain, self._spec)
            error = None
        except ValueError as exc:
            series = None
            error = str(exc)
        data = _AxisData(times=times, series=series, error=error)
        cache[cache_key] = data
        return data

    def _render_trace(self, plot: TrackingPlotWidget, key: str, fs: float, cache: dict) -> None:
        """Draw a processed 1-D trace (velocity/position) for the selected interval."""
        plot.clear_plot()
        plot.setAspectLocked(False)
        data = self._axis_data(self._axis, fs, key, cache)
        if data is None:
            return self._set_slot_title(plot, "Channel unavailable.")
        if data.error:
            return self._set_slot_title(plot, f"Invalid pipeline: {data.error}")

        label, pen = self._trace_style_for_key(key)
        if data.series is None:
            return self._set_slot_title(plot, f"{label} unavailable (no integration produces this stage).")

        times_d, series_d = downsample_uniform(data.times, data.series, target_points=PREVIEW_PLOT_POINTS)
        plot.plot(times_d, series_d, pen=pen)
        plot.setLabel("bottom", "Time", units="s")
        plot.setLabel("left", label)
        self._set_slot_title(plot, f"{label} — {self._axis.upper()}")

    def _render_orbit(self, orbit_plot: OrbitWidget) -> None:
        """Render the rich X–Y orbit (revolutions, correction) for the selection.

        The orbit always uses X and Y position, so the channel selector does not apply.
        OrbitWidget computes its own positions; we hand it the edited spec so the orbit
        reflects the user's pipeline rather than the standard one.
        """
        orbit_selection = self._preview_selection()
        if not self._domain_available("position"):
            orbit_plot.set_processing_spec(None)
            orbit_plot.set_processing_domain(None)
            orbit_plot.set_dimension_mode("2d")
            orbit_plot.update_plot(None, (0, 0))
            orbit_plot.plot_2d.setTitle("Orbit unavailable: pipeline needs two enabled integrations.")
            return

        # The periodic-regression and center-point-correction pipeline nodes are
        # orbit-stage corrections; honour their enable state here.
        flags = orbit_correction_flags(self._spec)
        orbit_plot.set_periodic_regression_enabled(flags["periodic_regression"])
        orbit_plot.set_correction_mode("centerofmass" if flags["center_correction"] else "standard")
        orbit_plot.set_processing_spec(self._spec)
        orbit_plot.set_processing_domain("position")
        orbit_plot.set_dimension_mode("2d")
        orbit_plot.update_plot(self.document, orbit_selection)

    def _trace_style_for_key(self, key: str):
        """Map a processed-trace key to a display label and pen."""
        if key == "velocity":
            return "Velocity", VELOCITY_PEN
        if key == "position":
            return "Position", POSITION_PEN
        return key, POSITION_PEN

    def _enabled_integration_count(self) -> int:
        return sum(
            1
            for step in self._spec
            if isinstance(step, dict)
            and step.get("enabled", True)
            and str(step.get("op", "")).lower() == "integrate"
        )

    def _domain_available(self, domain: str) -> bool:
        required_integrations = {
            "acceleration": 0,
            "velocity": 1,
            "position": 2,
        }.get(str(domain or "").lower())
        if required_integrations is None:
            return False
        return self._enabled_integration_count() >= required_integrations

    def _preview_selection(self) -> tuple[int, int]:
        start, end = self._selection or (0, 0)
        start = max(0, int(start))
        end = max(start + 1, int(end))
        if end - start > PREVIEW_MAX_INPUT_SAMPLES:
            end = start + PREVIEW_MAX_INPUT_SAMPLES
        return start, end

    @staticmethod
    def _set_slot_title(plot: TrackingPlotWidget, text: str) -> None:
        plot.setTitle(text)

    def _show_slot_message(self, plot: TrackingPlotWidget, message: str) -> None:
        plot.clear_plot()
        plot.setAspectLocked(False)
        plot.setTitle(message)
