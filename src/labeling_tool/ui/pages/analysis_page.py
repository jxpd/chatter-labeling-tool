# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Analysis page for the native Qt/PyQtGraph UI."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from labeling_tool.core.data_utils import (
    build_uniform_bisection,
    get_frf_frequencies,
    get_revolution_ranges_from_bisection,
)
from labeling_tool.services.frequency_guide_service import (
    build_frequency_axis_guides,
)
from labeling_tool.services.signal_processing_service import (
    calculate_fft,
    calculate_order_spectrum,
    apply_signal_processing,
    apply_signal_processing_to_domain,
    calculate_real_cepstrum,
)
from labeling_tool.runtime_config import (
    get_analysis_default_plots,
    is_machine_frf_guides_enabled,
)
from labeling_tool.ui.constants import (
    ANALYSIS_FFT_SIGNAL_LINE_WIDTH,
    AXIS_COLORS,
    CONFIDENCE_COLORS,
    CONFIDENCE_COMBO_TOOLTIP,
    CONFIDENCE_LEVELS,
    DEFAULT_FREQUENCY_XMAX_HZ,
    DETAIL_SIGNAL_LINE_WIDTH,
    FFT_REFERENCE_SIGNAL_COLOR,
    FFT_REFERENCE_SIGNAL_LINE_WIDTH,
    FFT_DOMAIN_LABELS,
    FFT_SIGNAL_COLOR,
    FFT_SPINDLE_GUIDE_COLOR,
    FFT_TOOTH_GUIDE_COLOR,
    FRF_GUIDE_COLOR,
    FRF_GUIDE_LINE_WIDTH,
    GUIDE_INFO_TEXT_COLOR,
    GUIDE_INFO_TEXT_X,
    GUIDE_INFO_TEXT_Y_FACTOR,
    GUIDE_REGION_ALPHA,
    PAGE_TITLE_STYLE,
    PLACEHOLDER_TEXT_COLOR,
    PLOT_GRID_ALPHA,
    confidence_level_tooltip,
    format_confidence_level_label,
)
from labeling_tool.ui.dialogs.segment_statistics_dialog import (
    refresh_segment_statistics_dialog,
    show_segment_statistics_dialog,
)
from labeling_tool.ui.pages.dashboard_page import DashboardPage
from labeling_tool.ui.order_spectrum_guides import (
    build_order_axis_guides,
)
from labeling_tool.ui.plot_title_utils import (
    append_title_details,
    array_step,
    fft_title_details,
    format_compact_number,
    format_duration_s,
    format_frequency_hz,
    frequency_grid_details,
    join_title_details,
)
from labeling_tool.ui.widgets import (
    LabelTracksWidget,
    MaximizablePanel,
    OrbitWidget,
    OverviewPlotWidget,
    TrackingPlotWidget,
)
from labeling_tool.ui.widgets.fft_widget import default_fft_xmax_hz
from labeling_tool.ui.widgets.harmonic_guide_layer import (
    HarmonicGuideLabel,
    HarmonicGuideLayer,
    axis_guide_arrays,
    build_batched_track_geometry,
    build_sparse_axis_labels,
    harmonic_track_group_cache_key,
)
from labeling_tool.ui.widgets.plot_utils import (
    target_points_for_viewport,
)


@dataclass(frozen=True)
class AnalysisPlotDefinition:
    key: str
    label: str
    kind: str
    axis: str | None = None
    required_axes: tuple[str, ...] = ()
    orbit_correction_mode: str | None = None


class StackedFftPlotWidget(QtWidgets.QWidget):
    AXES = ("x", "y", "z")

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        self._plots: dict[str, TrackingPlotWidget] = {}
        for axis in self.AXES:
            plot = TrackingPlotWidget()
            plot.set_mouse_mode("pan")
            layout.addWidget(plot, stretch=1)
            self._plots[axis] = plot

    def axis_plot(self, axis: str) -> TrackingPlotWidget:
        return self._plots[str(axis).lower()]

    def plots(self) -> list[TrackingPlotWidget]:
        return [self._plots[axis] for axis in self.AXES]

    def set_maximizable_panel(self, panel) -> None:
        for plot in self._plots.values():
            plot.set_maximizable_panel(panel)

    def set_mouse_mode(self, mode: str) -> None:
        for plot in self._plots.values():
            plot.set_mouse_mode(mode)

    def reset_view(self) -> None:
        for plot in self._plots.values():
            plot.reset_view()

    def set_export_name_hint(self, name: str | None) -> None:
        base_name = str(name or "").strip()
        for axis, plot in self._plots.items():
            plot.set_export_name_hint(f"{base_name} {axis.upper()}".strip())


@dataclass
class AnalysisPlotSlot:
    combo: QtWidgets.QComboBox
    container: QtWidgets.QStackedWidget
    tracking_plot: TrackingPlotWidget
    orbit_plot: OrbitWidget
    stacked_fft_plot: StackedFftPlotWidget
    panel: MaximizablePanel


@dataclass
class AnalysisPlotContext:
    start: int
    end: int
    segments: dict[str, np.ndarray | None]
    t_ms: np.ndarray
    bisection: np.ndarray
    rev_ranges: list[tuple[int, int]]


ANALYSIS_PLOT_DEFINITIONS = (
    AnalysisPlotDefinition("none", "Empty", "none"),
    AnalysisPlotDefinition("time_x", "Accel. X", "time", "x", ("x",)),
    AnalysisPlotDefinition("time_y", "Accel. Y", "time", "y", ("y",)),
    AnalysisPlotDefinition("time_z", "Accel. Z", "time", "z", ("z",)),
    AnalysisPlotDefinition("overlay_x", "Overlay X", "overlay", "x", ("x",)),
    AnalysisPlotDefinition("overlay_y", "Overlay Y", "overlay", "y", ("y",)),
    AnalysisPlotDefinition("overlay_z", "Overlay Z", "overlay", "z", ("z",)),
    AnalysisPlotDefinition("fft_x", "FFT X", "fft", "x", ("x",)),
    AnalysisPlotDefinition("fft_y", "FFT Y", "fft", "y", ("y",)),
    AnalysisPlotDefinition("fft_z", "FFT Z", "fft", "z", ("z",)),
    AnalysisPlotDefinition("order_x", "Order X", "order", "x", ("x",)),
    AnalysisPlotDefinition("order_y", "Order Y", "order", "y", ("y",)),
    AnalysisPlotDefinition("order_z", "Order Z", "order", "z", ("z",)),
    AnalysisPlotDefinition(
        "fft_xyz_stacked",
        "FFT X/Y/Z Stacked",
        "fft_stack",
        required_axes=("x", "y", "z"),
    ),
    AnalysisPlotDefinition(
        "orbit_standard",
        "Orbit (Std)",
        "orbit",
        required_axes=("x", "y"),
        orbit_correction_mode="standard",
    ),
    AnalysisPlotDefinition(
        "orbit_com",
        "Orbit (COM)",
        "orbit",
        required_axes=("x", "y"),
        orbit_correction_mode="centerofmass",
    ),
)
ANALYSIS_PLOT_DEFINITIONS_BY_KEY = {
    definition.key: definition for definition in ANALYSIS_PLOT_DEFINITIONS
}
DEFAULT_ANALYSIS_SLOT_KEYS = ("overlay_x", "orbit_com", "fft_xyz_stacked")
ANALYSIS_FFT_INPUT_MODES = ("auto", "raw", "processed")
ANALYSIS_FFT_INPUT_MODE_LABELS = {
    "auto": "Auto",
    "raw": "Raw Acceleration",
    "processed": "Standard Processing",
}


class AnalysisPage(DashboardPage):
    def __init__(self, parent=None):
        self.analysis_fft_input_mode = "auto"
        self._analysis_harmonic_guide_layers: dict[
            tuple[int, str], HarmonicGuideLayer
        ] = {}
        super().__init__(parent)

    def _analysis_harmonic_layer(
        self,
        plot: TrackingPlotWidget,
        state_key: str,
        *,
        mode: str,
    ) -> HarmonicGuideLayer:
        """Return a reusable harmonic layer scoped to one Analysis plot."""

        cache_key = (id(plot), str(state_key))
        layer = self._analysis_harmonic_guide_layers.get(cache_key)
        if layer is None or layer.mode != mode:
            if layer is not None:
                layer.detach()
            layer = HarmonicGuideLayer(mode=mode)
            self._analysis_harmonic_guide_layers[cache_key] = layer
        return layer

    def _performance_page_label(self) -> str:
        return "Analysis"

    def _selection_guard_plot_factor(self) -> int:
        visible_axis_count = max(1, sum(1 for visible in self.visible_axes.values() if visible))
        active_slot_count = max(1, self._active_plot_weight())
        return visible_axis_count + active_slot_count

    def _active_plot_weight(self) -> int:
        total = 0
        for slot in getattr(self, "plot_slots", []):
            definition = self._slot_definition(slot)
            if definition.kind == "none":
                continue
            if definition.kind == "fft_stack":
                total += 3
            else:
                total += 1
        return total

    def _build_ui(self) -> None:
        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(8)

        header_row = QtWidgets.QHBoxLayout()
        title = QtWidgets.QLabel("Detail Analysis: Free Plot Slots")
        title.setStyleSheet(PAGE_TITLE_STYLE)
        header_row.addWidget(title)

        header_row.addSpacing(16)
        self.file_label = QtWidgets.QLabel("No file loaded")
        self.file_label.setStyleSheet("font-weight: 600;")
        header_row.addWidget(self.file_label)

        self.mode_button = QtWidgets.QPushButton()
        self.mode_button.setToolTip("Switch between Batch Mode and Free Mode.")
        self.mode_button.clicked.connect(lambda: self.batch_mode_checkbox.toggle())
        header_row.addWidget(self.mode_button)

        self.zoom_mode_button = QtWidgets.QPushButton("Zoom: Pan")
        self.zoom_mode_button.setToolTip("Switch between pan and rectangle zoom.")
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
        self.overview_view.set_label_track(self.active_label_track)
        self.overview_view.set_boundary_mode(self.label_boundary_mode)
        self.overview_view.selectionChanged.connect(self._on_overview_selection_changed)
        self.overview_view.viewportChanged.connect(self._on_overview_viewport_changed)
        self.overview_view.pointActivated.connect(self._on_overview_point_clicked)
        self.overview_view.modifiedPointActivated.connect(self._on_overview_modified_point_clicked)
        self.overview_view.pendingAnchorMoved.connect(self._on_free_selection_anchor_moved)
        self.overview_view.labelContextRequested.connect(self._show_overview_label_context_menu)
        self.overview_view.viewportGeometryChanged.connect(self._sync_label_tracks_viewport_geometry)
        self.overview_view.cursorMoved.connect(self._sync_analysis_cursor_from_overview)
        self.overview_view.cursorLeft.connect(self._clear_synced_time_cursors)
        overview_container_layout.addWidget(self.overview_view, stretch=1)

        self.label_tracks_view = LabelTracksWidget()
        self.label_tracks_view.set_boundary_mode(self.label_boundary_mode)
        self.label_tracks_view.segmentSelectionRequested.connect(self._on_label_track_segment_selected)
        self.label_tracks_view.segmentContextRequested.connect(self._show_label_track_context_menu)
        overview_container_layout.addWidget(self.label_tracks_view)

        self.overview_panel = MaximizablePanel(
            self.overview_container,
            title="Acceleration Context + Labels",
        )
        self.overview_view.set_maximizable_panel(self.overview_panel)
        root.addWidget(self.overview_panel, stretch=2)

        selection_row = QtWidgets.QHBoxLayout()
        selection_row.setSpacing(8)
        selection_row.setAlignment(QtCore.Qt.AlignVCenter)
        selection_row.addStretch(1)
        self._add_axis_checkboxes_to_layout(selection_row)
        self.batch_mode_checkbox = QtWidgets.QCheckBox("Batch Mode")
        self.batch_mode_checkbox.setChecked(True)
        self.batch_mode_checkbox.toggled.connect(self._on_batch_mode_toggled)
        self.batch_mode_checkbox.hide()

        self.prev_batch_button = QtWidgets.QPushButton("Previous Batch")
        self.prev_batch_button.clicked.connect(lambda: self._shift_batch(-1))
        self.prev_batch_button.hide()

        self.next_batch_button = QtWidgets.QPushButton("Next Batch")
        self.next_batch_button.clicked.connect(lambda: self._shift_batch(1))
        self.next_batch_button.hide()

        selection_row.addWidget(self._create_separator())
        self._add_batch_selection_controls_to_layout(selection_row)

        self.start_label = QtWidgets.QLabel("Start")
        self.start_label.setToolTip("Interval start in seconds.")
        selection_row.addWidget(self.start_label)
        self.start_spin = QtWidgets.QDoubleSpinBox()
        self._configure_interval_spin_box(self.start_spin)
        self.start_spin.setToolTip("Interval start in seconds. Press Enter to apply.")
        selection_row.addWidget(self.start_spin)

        self.end_label = QtWidgets.QLabel("End")
        self.end_label.setToolTip("Interval end in seconds.")
        selection_row.addWidget(self.end_label)
        self.end_spin = QtWidgets.QDoubleSpinBox()
        self._configure_interval_spin_box(self.end_spin)
        self.end_spin.setToolTip("Interval end in seconds. Press Enter to apply.")
        selection_row.addWidget(self.end_spin)

        self._install_interval_spin_handlers(self.start_spin)
        self._install_interval_spin_handlers(self.end_spin)

        self.alternate_interval_button = QtWidgets.QPushButton("↔")
        self.alternate_interval_button.setToolTip("Save or swap the alternate interval.")
        self.alternate_interval_button.clicked.connect(self._swap_with_cached_selection)
        selection_row.addWidget(self.alternate_interval_button)
        self.alternate_interval_label = QtWidgets.QLabel("Alt Interval:")
        selection_row.addWidget(self.alternate_interval_label)
        self.alternate_interval_widget = self._create_alternate_interval_display()
        selection_row.addWidget(self.alternate_interval_widget)

        selection_row.addWidget(self._create_separator())
        selection_row.addWidget(QtWidgets.QLabel("Track"))
        self.active_track_combo = QtWidgets.QComboBox()
        self.active_track_combo.addItem("Stability", "stability")
        self.active_track_combo.addItem("Process", "engagement")
        self.active_track_combo.setToolTip(
            "Choose which label track the overview and statistics use."
        )
        self.active_track_combo.currentIndexChanged.connect(self._on_active_track_changed)
        selection_row.addWidget(self.active_track_combo)
        selection_row.addWidget(self._create_separator())
        selection_row.addWidget(QtWidgets.QLabel("Confidence"))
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
        selection_row.addWidget(self.confidence_combo)
        self.confidence_state_label = QtWidgets.QLabel()
        self.confidence_state_label.hide()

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

        selection_row.addStretch(1)
        root.addLayout(selection_row)

        self.plot_slots: list[AnalysisPlotSlot] = []
        default_slot_keys = get_analysis_default_plots()
        for index, default_key in enumerate(default_slot_keys, start=1):
            combo = QtWidgets.QComboBox()
            combo.setMinimumContentsLength(14)
            combo.setToolTip(f"Select the plot shown in slot {index}.")
            combo.setAccessibleName(f"Analysis plot slot {index}")
            for definition in ANALYSIS_PLOT_DEFINITIONS:
                combo.addItem(definition.label, definition.key)
            default_index = combo.findData(default_key)
            if default_index >= 0:
                combo.setCurrentIndex(default_index)

            container, plot, orbit, stacked_fft = self._create_plot_slot_widgets()
            plot.setObjectName(f"analysis_plot_slot_{index}")
            plot.set_legend_config_key(f"analysis_plot_slot_{index}")
            plot.add_context_menu_builder(
                lambda menu, current_combo=combo: self._add_analysis_fft_context_menu_actions(
                    menu,
                    current_combo,
                )
            )
            orbit.plot_2d.setObjectName(f"analysis_orbit_slot_{index}")
            orbit.set_legend_config_key(f"analysis_orbit_slot_{index}")
            for axis in StackedFftPlotWidget.AXES:
                axis_plot = stacked_fft.axis_plot(axis)
                axis_plot.setObjectName(f"analysis_fft_stack_{axis}_slot_{index}")
                axis_plot.set_legend_config_key(
                    f"analysis_fft_stack_{axis}_slot_{index}"
                )
                axis_plot.add_context_menu_builder(
                    lambda menu, current_combo=combo: self._add_analysis_fft_context_menu_actions(
                        menu,
                        current_combo,
                    )
                )
            panel = MaximizablePanel(container, title=f"Plot {index}")
            panel.set_header_visible(True)
            panel.set_header_control(combo)
            plot.set_maximizable_panel(panel)
            orbit.set_maximizable_panel(panel)
            stacked_fft.set_maximizable_panel(panel)
            self.plot_slots.append(
                AnalysisPlotSlot(
                    combo=combo,
                    container=container,
                    tracking_plot=plot,
                    orbit_plot=orbit,
                    stacked_fft_plot=stacked_fft,
                    panel=panel,
                )
            )

            combo.currentIndexChanged.connect(
                lambda _value, slot_index=index - 1: self._on_plot_slot_changed(slot_index)
            )

        self.inactive_plot_slots_widget = QtWidgets.QWidget()
        self.inactive_plot_slots_layout = QtWidgets.QHBoxLayout(self.inactive_plot_slots_widget)
        self.inactive_plot_slots_layout.setContentsMargins(0, 0, 0, 0)
        self.inactive_plot_slots_layout.setSpacing(8)
        self.inactive_plot_slots_widget.hide()
        root.addWidget(self.inactive_plot_slots_widget)

        self.plot_area = QtWidgets.QWidget()
        self.plot_area.setMinimumWidth(0)
        self.plot_area.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)
        self.plot_area_layout = QtWidgets.QGridLayout(self.plot_area)
        self.plot_area_layout.setContentsMargins(0, 0, 0, 0)
        self.plot_area_layout.setHorizontalSpacing(8)
        self.plot_area_layout.setVerticalSpacing(8)

        self.no_plots_label = QtWidgets.QLabel("No plots selected.")
        self.no_plots_label.setAlignment(QtCore.Qt.AlignCenter)
        self.no_plots_label.setStyleSheet(f"color: {PLACEHOLDER_TEXT_COLOR};")

        root.addWidget(self.plot_area, stretch=4)

        self._update_plot_slot_titles()
        self._update_plot_slot_layout()
        self._update_confidence_visual()
        self._update_mode_button()

    def _create_plot_widget(self) -> TrackingPlotWidget:
        plot = TrackingPlotWidget()
        plot.set_mouse_mode("pan")
        return plot

    def _create_orbit_widget(self) -> OrbitWidget:
        orbit = OrbitWidget()
        orbit.set_dimension_mode("2d")
        orbit.set_quality_mode(self.orbit_quality_mode)
        orbit.set_zoom_mode(self.zoom_mode)
        return orbit

    def _create_plot_slot_widgets(
        self,
    ) -> tuple[
        QtWidgets.QStackedWidget,
        TrackingPlotWidget,
        OrbitWidget,
        StackedFftPlotWidget,
    ]:
        container = QtWidgets.QStackedWidget()
        container.setMinimumWidth(0)
        container.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)
        plot = self._create_plot_widget()
        orbit = self._create_orbit_widget()
        stacked_fft = StackedFftPlotWidget()
        container.addWidget(plot)
        container.addWidget(orbit)
        container.addWidget(stacked_fft)
        container.setCurrentWidget(plot)
        return container, plot, orbit, stacked_fft

    def _slot_definition(self, slot: AnalysisPlotSlot) -> AnalysisPlotDefinition:
        key = str(slot.combo.currentData() or "none")
        return ANALYSIS_PLOT_DEFINITIONS_BY_KEY.get(
            key,
            ANALYSIS_PLOT_DEFINITIONS_BY_KEY["none"],
        )

    def _activate_slot_widget(self, slot: AnalysisPlotSlot, definition: AnalysisPlotDefinition) -> None:
        if definition.kind == "orbit":
            target = slot.orbit_plot
        elif definition.kind == "fft_stack":
            target = slot.stacked_fft_plot
        else:
            target = slot.tracking_plot
        if slot.container.currentWidget() is not target:
            slot.container.setCurrentWidget(target)

    def _update_plot_slot_titles(self) -> None:
        for index, slot in enumerate(self.plot_slots, start=1):
            definition = self._slot_definition(slot)
            title = definition.label if definition.kind != "none" else f"Plot {index}"
            slot.panel.set_panel_title(title)
            slot.tracking_plot.set_export_name_hint(title)
            slot.orbit_plot.plot_2d.set_export_name_hint(title)
            slot.stacked_fft_plot.set_export_name_hint(title)

    def _update_plot_slot_layout(self) -> None:
        while self.plot_area_layout.count():
            item = self.plot_area_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.hide()

        active_slots = [slot for slot in self.plot_slots if self._slot_definition(slot).kind != "none"]
        inactive_slots = [slot for slot in self.plot_slots if self._slot_definition(slot).kind == "none"]

        while self.inactive_plot_slots_layout.count():
            item = self.inactive_plot_slots_layout.takeAt(0)
            widget = item.widget()
            if widget is None:
                continue
            if widget in [slot.combo for slot in self.plot_slots]:
                widget.setParent(None)
            else:
                widget.deleteLater()

        for slot in active_slots:
            slot.panel.set_header_control(slot.combo)
        if inactive_slots:
            label = QtWidgets.QLabel("Empty slots")
            label.setStyleSheet("color: #666666;")
            self.inactive_plot_slots_layout.addStretch(1)
            self.inactive_plot_slots_layout.addWidget(label)
            for slot in inactive_slots:
                slot.panel.release_header_control()
                self.inactive_plot_slots_layout.addWidget(slot.combo)
            self.inactive_plot_slots_layout.addStretch(1)
            self.inactive_plot_slots_widget.show()
        else:
            self.inactive_plot_slots_widget.hide()

        for column in range(3):
            self.plot_area_layout.setColumnStretch(column, 0)
        self.plot_area_layout.setRowStretch(0, 1)

        if not active_slots:
            self.no_plots_label.show()
            self.plot_area_layout.addWidget(self.no_plots_label, 0, 0, 1, 3)
            return

        self.no_plots_label.hide()
        for slot in active_slots:
            slot.panel.show()

        if len(active_slots) == 1:
            for column in range(3):
                self.plot_area_layout.setColumnStretch(column, 1)
            self.plot_area_layout.addWidget(active_slots[0].panel, 0, 0, 1, 3)
            return

        if len(active_slots) == 2:
            self.plot_area_layout.setColumnStretch(0, 1)
            self.plot_area_layout.setColumnStretch(1, 1)
            self.plot_area_layout.addWidget(active_slots[0].panel, 0, 0)
            self.plot_area_layout.addWidget(active_slots[1].panel, 0, 1)
            return

        for column in range(3):
            self.plot_area_layout.setColumnStretch(column, 1)
        for column, slot in enumerate(active_slots[:3]):
            self.plot_area_layout.addWidget(slot.panel, 0, column)

    def _on_plot_slot_changed(self, _slot_index: int) -> None:
        if 0 <= _slot_index < len(self.plot_slots):
            slot = self.plot_slots[_slot_index]
            self._activate_slot_widget(slot, self._slot_definition(slot))
        self._update_plot_slot_titles()
        self._update_plot_slot_layout()
        if self.document is not None:
            self._refresh_detail_plots()
        else:
            self._clear_all_slots()

    def _sync_analysis_cursor_from_overview(self, x_value: float, _y_value: float) -> None:
        time_s = float(x_value)
        self._last_crosshair_time_s = time_s
        self._set_label_tracks_time_cursor(time_s)
        self._update_label_tracks_hover_from_time(time_s)

    def set_default_plot_keys(self, keys) -> None:
        for slot, key in zip(self.plot_slots, keys or ()):
            index = slot.combo.findData(str(key or "none"))
            if index < 0:
                index = slot.combo.findData("none")
            if index >= 0 and slot.combo.currentIndex() != index:
                blocker = QtCore.QSignalBlocker(slot.combo)
                slot.combo.setCurrentIndex(index)
                del blocker
                self._activate_slot_widget(slot, self._slot_definition(slot))
        self._update_plot_slot_titles()
        self._update_plot_slot_layout()
        if self.document is not None:
            self._refresh_detail_plots()
        else:
            self._clear_all_slots()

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

    def set_document(self, document, *, refresh_view: bool = True) -> None:
        self._invalidate_batch_range_cache()

        if document is None:
            self.document = None
            self.file_label.setText("No file loaded")
            self._detach_document_edit_history()
            self.current_selection = (0, 1)
            self.batch_selection_ranges = []
            self.free_selection_anchor_idx = None
            self.start_spin.setRange(0.0, 0.0)
            self.end_spin.setRange(0.0, 0.0)
            self.batch_spin.setMaximum(1)
            self._sync_boundary_mode_to_views()
            self.overview_view.set_document(None)
            self.label_tracks_view.set_document(None)
            self._clear_synced_time_cursors()
            self._reset_overlay_legends()
            self._set_export_file_names(None)
            self._sync_plot_slot_availability()
            self._clear_all_slots()
            self.status_label.clear()
            self._update_selection_input_controls()
            refresh_segment_statistics_dialog(self, None, (0, 0), label_track=self.active_label_track)
            return

        self.document = document
        self._bind_document_edit_history(document)
        self._selection_cache_state()
        selectable_batches = self._selectable_batch_ranges()
        self.batch_selection_ranges = []
        self.free_selection_anchor_idx = None
        self.file_label.setText(
            f"{document.file_name} | {document.metadata.get('machine')} | "
            f"{document.total_duration_s:.2f}s | {len(selectable_batches)} Batches"
        )
        self.start_spin.setRange(0.0, document.total_duration_s)
        self.end_spin.setRange(0.0, document.total_duration_s)
        self.batch_spin.setMaximum(max(1, len(selectable_batches)))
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
        self.label_tracks_view.set_document(document)
        self._sync_label_tracks_to_overview()
        self._clear_synced_time_cursors()
        self._reset_overlay_legends()
        self._set_export_file_names(document)
        self.sync_fft_reference_state(refresh_plots=False)
        if refresh_view:
            self.refresh()
        refresh_segment_statistics_dialog(
            self,
            self.document,
            self.current_selection,
            label_track=self.active_label_track,
            include_confidence_boundaries=self._include_confidence_boundaries(),
        )

    def refresh(self, *, force_detail_refresh: bool = False) -> None:
        if self.document is None:
            return
        with self._timed_ui_operation("Refresh view"):
            self._sync_selection_inputs()
            self._refresh_overview()
            self._refresh_detail_plots(force=force_detail_refresh)
            self._update_status_text()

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
        self._sync_plot_slot_availability(available)

    def _sync_plot_slot_availability(self, available_axes: dict[str, bool] | None = None) -> None:
        if available_axes is None:
            available_axes = {
                "x": self.document is None or self.document.signal_x is not None,
                "y": self.document is None or self.document.signal_y is not None,
                "z": self.document is None or self.document.signal_z is not None,
            }

        changed = False
        for slot in self.plot_slots:
            combo = slot.combo
            current_key = str(combo.currentData() or "none")
            for index in range(combo.count()):
                key = str(combo.itemData(index) or "none")
                definition = ANALYSIS_PLOT_DEFINITIONS_BY_KEY.get(key)
                required_axes = () if definition is None else tuple(definition.required_axes)
                enabled = bool(
                    definition is None
                    or not required_axes
                    or all(available_axes.get(required_axis, False) for required_axis in required_axes)
                )
                item = combo.model().item(index)
                if item is not None:
                    item.setEnabled(enabled)

            current_definition = ANALYSIS_PLOT_DEFINITIONS_BY_KEY.get(current_key)
            current_enabled = bool(
                current_definition is None
                or not current_definition.required_axes
                or all(available_axes.get(required_axis, False) for required_axis in current_definition.required_axes)
            )
            if current_enabled:
                continue

            fallback_key = "none"
            fallback_index = combo.findData(fallback_key)
            if fallback_index < 0:
                continue
            blocker = QtCore.QSignalBlocker(combo)
            combo.setCurrentIndex(fallback_index)
            del blocker
            changed = True

        self._update_plot_slot_titles()
        self._update_plot_slot_layout()
        if changed and self.document is not None:
            self._refresh_detail_plots()

    def _set_zoom_mode(self, mode: str) -> None:
        self.zoom_mode = mode
        self.zoom_mode_button.setText("Zoom: Rect" if mode == "rect" else "Zoom: Pan")
        self.overview_view.set_zoom_mode(mode)
        for slot in self.plot_slots:
            slot.tracking_plot.set_mouse_mode(mode)
            slot.orbit_plot.set_zoom_mode(mode)
            slot.stacked_fft_plot.set_mouse_mode(mode)

    def _reset_plot_views(self, *, full_overview: bool, reset_spectrogram_levels: bool = False) -> None:
        """Reset the overview plus every Analysis plot slot ("H" home view)."""

        if self.document is None:
            return
        super()._reset_plot_views(
            full_overview=full_overview,
            reset_spectrogram_levels=reset_spectrogram_levels,
        )
        for slot in self.plot_slots:
            slot.tracking_plot.reset_view()
            slot.orbit_plot.reset_view()
            slot.stacked_fft_plot.reset_view()

    def _show_interval_required_detail_plots(self) -> None:
        message = "Select interval to display data"
        for index, slot in enumerate(self.plot_slots, start=1):
            definition = self._slot_definition(slot)
            self._activate_slot_widget(slot, definition)
            if definition.kind == "orbit":
                slot.orbit_plot.show_deferred_state(message)
                continue
            if definition.kind == "fft_stack":
                for axis in StackedFftPlotWidget.AXES:
                    plot = slot.stacked_fft_plot.axis_plot(axis)
                    self._clear_plot(plot, title=f"FFT {axis.upper()}", xlabel="", ylabel="")
                    self._show_placeholder(plot, message)
                continue
            title = definition.label if definition.kind != "none" else f"Plot {index}"
            self._clear_plot(slot.tracking_plot, title=title, xlabel="", ylabel="")
            if definition.kind != "none":
                self._show_placeholder(slot.tracking_plot, message)

    def _refresh_detail_plots(self, *, force: bool = False) -> None:
        if self.document is None:
            return
        if self.free_selection_anchor_idx is not None:
            self._show_interval_required_detail_plots()
            return
        with self._timed_ui_operation("Refresh detail plots"):
            with self._timed_ui_operation("Compute plot context"):
                context = self._build_plot_context()

            for slot_index, slot in enumerate(self.plot_slots, start=1):
                definition = self._slot_definition(slot)
                self._activate_slot_widget(slot, definition)
                if definition.kind == "none":
                    continue
                slot_label = definition.label if definition.label else f"Plot {slot_index}"
                with self._timed_ui_operation(f"Render plot: {slot_label}"):
                    if definition.kind == "time":
                        self._render_time_plot(slot.tracking_plot, definition.axis, context)
                        continue
                    if definition.kind == "overlay":
                        self._render_overlay_plot(slot.tracking_plot, definition.axis, context)
                        continue
                    if definition.kind == "fft":
                        self._render_fft_plot(
                            slot.tracking_plot,
                            definition.axis,
                            context,
                        )
                        continue
                    if definition.kind == "order":
                        self._render_order_spectrum_plot(
                            slot.tracking_plot,
                            definition.axis,
                            context,
                        )
                        continue
                    if definition.kind == "fft_stack":
                        self._render_stacked_fft_plot(slot.stacked_fft_plot, context)
                        continue
                    if definition.kind == "orbit":
                        self._render_orbit_plot(slot.orbit_plot, definition, context)

    def _build_plot_context(self) -> AnalysisPlotContext:
        start, end = self.current_selection
        segments = {
            "x": np.asarray(self.document.signal_x[start:end], dtype=float),
            "y": (
                np.asarray(self.document.signal_y[start:end], dtype=float)
                if self.document.signal_y is not None
                else None
            ),
            "z": (
                np.asarray(self.document.signal_z[start:end], dtype=float)
                if self.document.signal_z is not None
                else None
            ),
        }
        t_ms = np.arange(len(segments["x"]), dtype=float) / self.document.fs * 1000.0

        active_definitions = [
            self._slot_definition(slot)
            for slot in self.plot_slots
            if self._slot_definition(slot).kind != "none"
        ]
        needs_revolution_data = any(
            definition.kind in {"overlay", "order"}
            for definition in active_definitions
        )
        needs_overlay_ranges = any(definition.kind == "overlay" for definition in active_definitions)

        if needs_revolution_data:
            bisection = self._get_selection_bisection(start, end)
        else:
            bisection = np.zeros(max(0, end - start), dtype=int)

        rev_ranges = []
        if needs_overlay_ranges:
            rev_ranges = self._get_selection_revolution_ranges(
                start,
                end,
                min_length=5,
                include_terminal=False,
            )

        return AnalysisPlotContext(
            start=start,
            end=end,
            segments=segments,
            t_ms=t_ms,
            bisection=bisection,
            rev_ranges=rev_ranges,
        )

    def _clear_plot(
        self,
        plot: pg.PlotWidget,
        *,
        title: str,
        xlabel: str,
        ylabel: str,
        xunit: str = "",
        yunit: str = "",
    ) -> None:
        if hasattr(plot, "clear_plot"):
            plot.clear_plot()
        else:
            plot.clear()
        if hasattr(plot, "set_overlay_legend"):
            plot.set_overlay_legend([])
        plot.showGrid(x=True, y=True, alpha=PLOT_GRID_ALPHA)
        plot.setTitle(title)
        plot.setLabel("bottom", xlabel, units=xunit or None)
        plot.setLabel("left", ylabel, units=yunit or None)
        if hasattr(plot, "reset_view"):
            plot.reset_view()

    def _show_placeholder(self, plot: pg.PlotWidget, text: str = "-") -> None:
        plot.addItem(pg.TextItem(text, color=PLACEHOLDER_TEXT_COLOR, anchor=(0.5, 0.5)))

    def _clear_all_slots(self) -> None:
        for index, slot in enumerate(self.plot_slots, start=1):
            definition = self._slot_definition(slot)
            title = definition.label if definition.kind != "none" else f"Plot {index}"
            self._activate_slot_widget(slot, definition)
            if definition.kind == "orbit":
                self._clear_orbit_plot(slot.orbit_plot, definition)
                continue
            if definition.kind == "fft_stack":
                self._clear_stacked_fft_plot(slot.stacked_fft_plot)
                continue
            self._clear_plot(
                slot.tracking_plot,
                title=title,
                xlabel="",
                ylabel="",
            )
            if definition.kind != "none":
                self._show_placeholder(slot.tracking_plot)

    def _axis_color(self, axis: str | None) -> str:
        return AXIS_COLORS.get(str(axis or "x").lower(), "#222222")

    def _render_time_plot(self, plot: TrackingPlotWidget, axis: str | None, context: AnalysisPlotContext) -> None:
        axis_key = str(axis or "x").lower()
        plot.set_coordinate_formatter(lambda x, y, current=axis_key: f"t={x:.2f}ms, {current}={y:.3f}")
        self._clear_plot(
            plot,
            title=f"Accel. {axis_key.upper()}",
            xlabel="Time",
            ylabel=f"Accel. {axis_key.upper()}",
            xunit="ms",
            yunit="m/s²",
        )
        signal = context.segments.get(axis_key)
        if signal is None or len(signal) == 0:
            self._show_placeholder(plot)
            return
        plot.plot(
            context.t_ms,
            signal,
            pen=pg.mkPen(self._axis_color(axis_key), width=DETAIL_SIGNAL_LINE_WIDTH),
        )
        plot.reset_view()

    def _render_overlay_plot(self, plot: TrackingPlotWidget, axis: str | None, context: AnalysisPlotContext) -> None:
        axis_key = str(axis or "x").lower()
        plot.set_coordinate_formatter(lambda x, y, current=axis_key: f"t={x:.2f}ms, {current}={y:.3f}")
        self._clear_plot(
            plot,
            title=f"Overlay {axis_key.upper()}",
            xlabel="Time per revolution",
            ylabel=f"Accel. {axis_key.upper()}",
            xunit="ms",
            yunit="m/s²",
        )

        overlay_signal = context.segments.get(axis_key)
        if overlay_signal is None or len(overlay_signal) == 0:
            self._show_placeholder(plot, "No data")
            return

        rev_ranges = context.rev_ranges
        if not rev_ranges:
            plot.plot(
                context.t_ms,
                overlay_signal,
                pen=pg.mkPen(self._axis_color(axis_key), width=DETAIL_SIGNAL_LINE_WIDTH),
            )
            plot.reset_view()
            return

        display_revs = min(len(rev_ranges), 20)
        display_indices = np.linspace(0, len(rev_ranges) - 1, display_revs, dtype=int)
        display_indices = sorted(set(int(idx) for idx in display_indices))
        label_indices = set(
            np.linspace(0, len(display_indices) - 1, min(len(display_indices), 4), dtype=int)
        )

        legend_entries: list[dict] = []
        for plot_idx, rev_idx in enumerate(display_indices):
            rev_start, rev_end = rev_ranges[rev_idx]
            rev_data = overlay_signal[rev_start:rev_end]
            if len(rev_data) == 0:
                continue
            t_rev_ms = np.arange(len(rev_data), dtype=float) / self.document.fs * 1000.0
            color = pg.intColor(plot_idx, hues=max(len(display_indices), 1))
            name = f"rev. {rev_idx + 1}" if plot_idx in label_indices else None
            curve = plot.plot(
                t_rev_ms,
                rev_data,
                pen=pg.mkPen(color, width=DETAIL_SIGNAL_LINE_WIDTH),
                name=name,
            )
            if name is not None:
                legend_entries.append(
                    {
                        "label": name,
                        "color": pg.mkColor(color).name(),
                        "checked": True,
                        "callback": lambda visible, item=curve: item.setVisible(bool(visible)),
                    }
                )

        plot.setTitle(
            append_title_details(
                f"Overlay {axis_key.upper()}",
                f"{len(rev_ranges)} real rev.",
                f"shown {len(display_indices)}",
            )
        )
        plot.set_overlay_legend(legend_entries)
        plot.reset_view()

    def _clear_orbit_plot(self, orbit_plot: OrbitWidget, definition: AnalysisPlotDefinition) -> None:
        orbit_plot.set_dimension_mode("2d")
        orbit_plot.set_quality_mode(self.orbit_quality_mode)
        orbit_plot.set_zoom_mode(self.zoom_mode)
        if definition.orbit_correction_mode is not None:
            orbit_plot.set_correction_mode(definition.orbit_correction_mode)
        orbit_plot.update_plot(None, (0, 1))
        orbit_plot.plot_2d.setTitle(definition.label)

    def _render_orbit_plot(
        self,
        orbit_plot: OrbitWidget,
        definition: AnalysisPlotDefinition,
        context: AnalysisPlotContext,
    ) -> None:
        orbit_plot.set_dimension_mode("2d")
        orbit_plot.set_quality_mode(self.orbit_quality_mode)
        orbit_plot.set_zoom_mode(self.zoom_mode)
        orbit_plot.set_correction_mode(definition.orbit_correction_mode or "standard")
        orbit_plot.update_plot(self.document, (context.start, context.end))

    def _format_fft_title(
        self,
        axis_key: str,
        domain_label: str,
        title_prefix: str,
        details: list[str],
    ) -> str:
        suffix_details = [title_prefix, *details]
        return (
            f"FFT {axis_key.upper()} - {domain_label} "
            f"({join_title_details(*suffix_details)})"
        )

    def _clear_stacked_fft_plot(self, stacked_plot: StackedFftPlotWidget) -> None:
        for axis in StackedFftPlotWidget.AXES:
            plot = stacked_plot.axis_plot(axis)
            self._clear_plot(
                plot,
                title=f"FFT {axis.upper()}",
                xlabel="",
                ylabel="",
            )
            self._show_placeholder(plot)

    def _analysis_fft_slot_kind(self, combo: QtWidgets.QComboBox | None) -> str:
        if combo is None:
            return ""
        key = str(combo.currentData() or "none")
        definition = ANALYSIS_PLOT_DEFINITIONS_BY_KEY.get(key)
        return "" if definition is None else str(definition.kind)

    def _normalized_fft_domain(self) -> str:
        domain = str(getattr(self, "fft_domain", "acceleration") or "acceleration").lower()
        if domain not in FFT_DOMAIN_LABELS:
            return "acceleration"
        return domain

    def _normalized_fft_scale(self) -> str:
        return "log" if str(getattr(self, "fft_scale", "linear") or "").lower() == "log" else "linear"

    def _set_analysis_fft_input_mode(self, mode: str) -> None:
        value = str(mode or "auto").lower()
        if value not in ANALYSIS_FFT_INPUT_MODES:
            value = "auto"
        if self.analysis_fft_input_mode == value:
            return
        self.analysis_fft_input_mode = value
        if self.document is not None:
            self._refresh_detail_plots()

    def _analysis_fft_effective_input_mode(self, domain: str | None = None) -> str:
        selected = str(getattr(self, "analysis_fft_input_mode", "auto") or "auto").lower()
        if selected not in ANALYSIS_FFT_INPUT_MODES:
            selected = "auto"
        if selected != "auto":
            return selected
        domain_key = str(domain or self._normalized_fft_domain()).lower()
        return "processed" if domain_key in {"velocity", "displacement"} else "raw"

    def _analysis_fft_pipeline_domain(self, fft_domain: str) -> str:
        if fft_domain == "displacement":
            return "position"
        if fft_domain == "velocity":
            return "velocity"
        return "acceleration"

    def _add_analysis_fft_context_menu_actions(
        self,
        menu: QtWidgets.QMenu,
        combo: QtWidgets.QComboBox | None = None,
    ) -> None:
        if self._analysis_fft_slot_kind(combo) not in {"fft", "fft_stack"}:
            return

        domain_menu = QtWidgets.QMenu("FFT Domain", menu)
        menu.addMenu(domain_menu)
        current_domain = self._normalized_fft_domain()
        for domain, (label, _unit) in FFT_DOMAIN_LABELS.items():
            action = domain_menu.addAction(label)
            action.setCheckable(True)
            action.setChecked(current_domain == domain)
            action.triggered.connect(
                lambda _checked=False, value=domain: self._set_fft_domain(value)
            )

        scale_menu = QtWidgets.QMenu("FFT Scale", menu)
        menu.addMenu(scale_menu)
        current_scale = self._normalized_fft_scale()
        for scale in ("linear", "log"):
            action = scale_menu.addAction(scale.title())
            action.setCheckable(True)
            action.setChecked(current_scale == scale)
            action.triggered.connect(
                lambda _checked=False, value=scale: self._set_fft_scale(value)
            )

        input_menu = QtWidgets.QMenu("FFT Input", menu)
        menu.addMenu(input_menu)
        selected_mode = str(getattr(self, "analysis_fft_input_mode", "auto") or "auto").lower()
        if selected_mode not in ANALYSIS_FFT_INPUT_MODES:
            selected_mode = "auto"
        for mode in ANALYSIS_FFT_INPUT_MODES:
            label = ANALYSIS_FFT_INPUT_MODE_LABELS[mode]
            if mode == "auto":
                effective = ANALYSIS_FFT_INPUT_MODE_LABELS[
                    self._analysis_fft_effective_input_mode(current_domain)
                ]
                label = f"{label} ({effective})"
            action = input_menu.addAction(label)
            action.setCheckable(True)
            action.setChecked(selected_mode == mode)
            action.triggered.connect(
                lambda _checked=False, value=mode: self._set_analysis_fft_input_mode(value)
            )

    def _render_stacked_fft_plot(
        self,
        stacked_plot: StackedFftPlotWidget,
        context: AnalysisPlotContext,
    ) -> None:
        for axis in StackedFftPlotWidget.AXES:
            self._render_fft_plot(stacked_plot.axis_plot(axis), axis, context)

    def _estimate_bisection(self, length: int) -> np.ndarray:
        return build_uniform_bisection(length, self.document.fs, self.document.rpm)

    def _get_selection_bisection(self, start: int, end: int) -> np.ndarray:
        full_bisection = self.document.batch_plan.get("full_bisection")
        if full_bisection is not None:
            bisection = np.asarray(full_bisection, dtype=int)[start:end]
            if len(bisection) == (end - start):
                return bisection
        return self._estimate_bisection(end - start)

    def _get_selection_revolution_ranges(
        self,
        start: int,
        end: int,
        *,
        min_length: int = 5,
        include_terminal: bool = False,
    ) -> list[tuple[int, int]]:
        bisection = self._get_selection_bisection(start, end)
        return get_revolution_ranges_from_bisection(
            bisection,
            signal_length=end - start,
            min_length=min_length,
            include_terminal=include_terminal,
        )

    def _build_cepstrum_input(
        self,
        signal: np.ndarray | None,
        fs: float,
    ) -> tuple[np.ndarray, str] | None:
        """Prepare a displacement-domain signal for cepstrum analysis."""

        if signal is None or len(signal) <= 50:
            return None
        processed = apply_signal_processing(signal, fs)
        if processed is None or len(processed) <= 50:
            return None
        return np.asarray(processed, dtype=float), "Processed"

    def _build_reference_analysis_input(
        self,
        axis: str | None,
    ) -> tuple[np.ndarray, float] | None:
        snapshot = self.get_fft_reference_snapshot()
        if snapshot is None:
            return None

        axis_key = str(axis or "x").lower()
        prepared = self._build_cepstrum_input(
            snapshot.get_axis_signal(axis_key),
            snapshot.fs,
        )
        if prepared is None:
            return None
        analysis_signal, _title_prefix = prepared
        return analysis_signal, float(snapshot.fs)

    def _build_reference_fft(
        self,
        axis: str | None,
        *,
        input_mode: str | None = None,
        fft_domain: str | None = None,
    ) -> tuple[np.ndarray, np.ndarray] | None:
        snapshot = self.get_fft_reference_snapshot()
        if snapshot is None:
            return None

        domain = str(fft_domain or self._normalized_fft_domain()).lower()
        if domain not in FFT_DOMAIN_LABELS:
            domain = "acceleration"
        mode = str(input_mode or self._analysis_fft_effective_input_mode(domain)).lower()

        axis_key = str(axis or "x").lower()
        reference_signal = snapshot.get_axis_signal(axis_key)
        if reference_signal is None or len(reference_signal) < 32:
            return None

        if mode == "processed":
            target_domain = self._analysis_fft_pipeline_domain(domain)
            analysis_signal = apply_signal_processing_to_domain(
                reference_signal,
                snapshot.fs,
                target_domain,
            )
            if analysis_signal is None or len(analysis_signal) < 32:
                return None
            return calculate_fft(analysis_signal, snapshot.fs)

        return calculate_fft(reference_signal, snapshot.fs, domain=domain)

    def _build_reference_cepstrum(self, axis: str | None) -> tuple[np.ndarray, np.ndarray] | None:
        reference_input = self._build_reference_analysis_input(axis)
        if reference_input is None:
            return None
        analysis_signal, fs = reference_input
        return calculate_real_cepstrum(analysis_signal, fs)

    def _unwrap_angles_to_revolutions(self, wrapped_angles) -> np.ndarray | None:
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

    def _revolution_positions_from_bisection(
        self,
        bisection: np.ndarray,
    ) -> tuple[int, int, np.ndarray] | None:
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

    def _revolution_positions_from_rpm(self, length: int) -> np.ndarray | None:
        rpm = float(getattr(self.document, "rpm", 0.0) or 0.0)
        fs = float(getattr(self.document, "fs", 0.0) or 0.0)
        if length < 4 or rpm <= 0.0 or fs <= 0.0:
            return None
        return np.arange(int(length), dtype=float) * rpm / 60.0 / fs

    def _order_angle_source_label(self, source: object) -> str:
        source_text = str(source or "").lower()
        if "encoder" in source_text:
            return "encoder"
        if "rpm" in source_text or "reconstructed" in source_text:
            return "RPM angle"
        return "angle"

    def _build_order_spectrum_input(
        self,
        axis_key: str,
        context: AnalysisPlotContext,
    ) -> tuple[np.ndarray, np.ndarray, str] | None:
        signal = context.segments.get(axis_key)
        if signal is None or len(signal) < 4:
            return None
        signal = np.asarray(signal, dtype=float)
        batch_plan = getattr(self.document, "batch_plan", {}) or {}

        wrapped_angles = batch_plan.get("wrapped_angles")
        if wrapped_angles is not None:
            angles = np.asarray(wrapped_angles, dtype=float).ravel()
            if angles.size >= context.end:
                local_angles = angles[context.start : context.end]
                revolutions = self._unwrap_angles_to_revolutions(local_angles)
                if revolutions is not None and revolutions.size == signal.size:
                    return signal, revolutions, self._order_angle_source_label(
                        batch_plan.get("source")
                    )

        if batch_plan.get("full_bisection") is not None:
            bisection_positions = self._revolution_positions_from_bisection(context.bisection)
            if bisection_positions is not None:
                first, stop, revolutions = bisection_positions
                sliced_signal = signal[first:stop]
                if sliced_signal.size == revolutions.size:
                    return sliced_signal, revolutions, "bisection"

        revolutions = self._revolution_positions_from_rpm(len(signal))
        if revolutions is not None:
            return signal, revolutions, "nominal RPM"
        return None

    def _format_order_spectrum_title(
        self,
        axis_key: str,
        source_label: str,
        metadata: dict,
    ) -> str:
        details = [source_label]
        total_revolutions = float(metadata.get("total_revolutions", 0.0) or 0.0)
        order_resolution = float(metadata.get("order_resolution", 0.0) or 0.0)
        points_per_revolution = int(metadata.get("points_per_revolution", 0) or 0)
        if total_revolutions > 0.0:
            details.append(f"{total_revolutions:.1f} rev")
        if points_per_revolution > 0:
            details.append(f"{points_per_revolution} pts/rev")
        if order_resolution > 0.0:
            details.append(f"res. {format_compact_number(order_resolution, max_decimals=4)} order")
        if points_per_revolution > 0:
            details.append(f"max {format_compact_number(points_per_revolution / 2.0)}x")
        return f"Order {axis_key.upper()} ({', '.join(details)})"

    def _add_order_spectrum_guides(
        self,
        plot: TrackingPlotWidget,
        *,
        max_order: float,
        y_peak: float,
    ) -> list[dict]:
        legend_entries: list[dict] = []
        guide_span = (0.0, max(float(y_peak) * 1.35, 1e-9))
        active_state_keys: set[str] = set()
        for group in build_order_axis_guides(
            num_teeth=int(getattr(self.document, "num_teeth", 0) or 0),
            max_order=max_order,
        ):
            if not group.get("guides"):
                continue
            legend_state_key = str(group.get("state_key") or group.get("legend_label") or "order")
            layer_state_key = f"analysis_{legend_state_key}"
            active_state_keys.add(layer_state_key)
            layer = self._analysis_harmonic_layer(plot, layer_state_key, mode="axis")
            color = str(group.get("legend_color") or FFT_SPINDLE_GUIDE_COLOR)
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
                    layer_state_key,
                    tuple(round(float(value), 9) for value in guide_span),
                ),
            )
            layer.set_labels(
                build_sparse_axis_labels(group, y_value=float(y_peak)),
                color=color,
                text_z=-4,
            )
            layer.set_z_values(-5, -4)
            layer.set_visible(False)
            layer.attach(plot)
            legend_entries.append(
                {
                    "label": group.get("legend_label") or "order",
                    "color": color,
                    "checked": bool(group.get("checked", True)),
                    "state_key": legend_state_key,
                    "callback": layer.set_visible,
                }
            )
        for (plot_id, state_key), layer in self._analysis_harmonic_guide_layers.items():
            if plot_id == id(plot) and state_key.startswith("analysis_order_"):
                if state_key not in active_state_keys:
                    layer.set_visible(False)
        return legend_entries

    def _render_order_spectrum_plot(
        self,
        plot: TrackingPlotWidget,
        axis: str | None,
        context: AnalysisPlotContext,
    ) -> None:
        axis_key = str(axis or "x").lower()
        plot.set_coordinate_formatter(
            lambda x, y, current=axis_key: f"O={x:.4g}, A{current}={y:.4g}"
        )
        self._clear_plot(
            plot,
            title=f"Order {axis_key.upper()}",
            xlabel="Order",
            ylabel=f"Accel. {axis_key.upper()} amplitude",
            yunit="m/s²",
        )

        order_input = self._build_order_spectrum_input(axis_key, context)
        if order_input is None:
            self._show_placeholder(
                plot,
                "Order spectrum needs encoder angles, bisection, or RPM",
            )
            return

        signal, revolutions, source_label = order_input
        orders, amplitudes, metadata = calculate_order_spectrum(signal, revolutions)
        if orders.size <= 1 or amplitudes.size <= 1:
            source_points_per_revolution = float(
                metadata.get("source_samples_per_revolution", 0.0) or 0.0
            )
            message = "Select at least one revolution with enough samples"
            if source_points_per_revolution > 0.0:
                message = (
                    "Order spectrum needs >= 8 samples/rev "
                    f"(current {source_points_per_revolution:.1f})"
                )
            self._show_placeholder(plot, message)
            return

        legend_entries: list[dict] = []
        signal_curve = plot.plot(
            orders,
            amplitudes,
            pen=pg.mkPen(FFT_SIGNAL_COLOR, width=ANALYSIS_FFT_SIGNAL_LINE_WIDTH),
        )
        legend_entries.append(
            {
                "label": "Signal",
                "color": FFT_SIGNAL_COLOR,
                "checked": True,
                "callback": lambda visible, item=signal_curve: item.setVisible(bool(visible)),
            }
        )

        max_order = float(orders[-1]) if orders.size > 0 else 0.0
        y_max = float(np.max(amplitudes)) if amplitudes.size > 0 else 0.0
        y_peak = max(y_max * 1.05, 1e-9)
        legend_entries.extend(
            self._add_order_spectrum_guides(
                plot,
                max_order=max_order,
                y_peak=y_peak,
            )
        )

        plot.setTitle(self._format_order_spectrum_title(axis_key, source_label, metadata))
        plot.setXRange(0.0, max(max_order, 1.0), padding=0.0)
        plot.setYRange(0.0, max(y_max * 1.25, 1e-9), padding=0.0)
        plot.set_overlay_legend(legend_entries)

    def _build_analysis_fft_input(
        self,
        axis_key: str,
        context: AnalysisPlotContext,
    ) -> tuple[np.ndarray, str, str, str] | None:
        domain = self._normalized_fft_domain()
        input_mode = self._analysis_fft_effective_input_mode(domain)

        signal = context.segments.get(axis_key)
        if signal is None or len(signal) < 32:
            return None
        signal = np.asarray(signal, dtype=float)

        if input_mode == "processed":
            target_domain = self._analysis_fft_pipeline_domain(domain)
            processed = apply_signal_processing_to_domain(
                signal,
                self.document.fs,
                target_domain,
            )
            if processed is None or len(processed) < 32:
                return None
            return np.asarray(processed, dtype=float), "Processed", domain, "acceleration"

        return signal, "Raw", domain, domain

    def _render_fft_plot(
        self,
        plot: TrackingPlotWidget,
        axis: str | None,
        context: AnalysisPlotContext,
    ) -> float | None:
        axis_key = str(axis or "x").lower()
        fft_scale = self._normalized_fft_scale()
        selected_domain = self._normalized_fft_domain()

        fft_input = self._build_analysis_fft_input(axis_key, context)
        if fft_input is None:
            display_domain = selected_domain
            domain_short, unit = FFT_DOMAIN_LABELS.get(
                display_domain,
                FFT_DOMAIN_LABELS["acceleration"],
            )
            plot.set_coordinate_formatter(
                lambda x, y, current=axis_key: f"f={x:.1f}Hz, A{current}={y:.4g}"
            )
            self._clear_plot(
                plot,
                title=f"FFT {axis_key.upper()} - {domain_short}",
                xlabel="Frequency",
                ylabel="Amplitude",
                xunit="Hz",
                yunit=unit,
            )
            self._show_placeholder(plot)
            return None
        analysis_signal, title_prefix, display_domain, calculation_domain = fft_input
        input_mode = self._analysis_fft_effective_input_mode(selected_domain)

        domain_short, unit = FFT_DOMAIN_LABELS.get(
            display_domain,
            FFT_DOMAIN_LABELS["acceleration"],
        )
        plot.set_coordinate_formatter(
            lambda x, y, current=axis_key, label=domain_short: (
                f"f={x:.1f}Hz, {label}{current.upper()}={y:.4g}"
            )
        )
        self._clear_plot(
            plot,
            title=f"FFT {axis_key.upper()} - {domain_short}",
            xlabel="Frequency",
            ylabel="Amplitude",
            xunit="Hz",
            yunit=unit,
        )
        plot.setLogMode(y=(fft_scale == "log"))
        if analysis_signal is None or title_prefix is None:
            self._show_placeholder(plot)
            return None

        f_axis, amp = calculate_fft(
            analysis_signal,
            self.document.fs,
            domain=calculation_domain,
        )
        if len(f_axis) == 0:
            self._show_placeholder(plot)
            return None
        y_values = np.maximum(amp, 1e-12) if fft_scale == "log" else amp

        legend_entries: list[dict] = []
        reference_curve = None
        reference_fft = self._build_reference_fft(
            axis_key,
            input_mode=input_mode,
            fft_domain=display_domain,
        )
        reference_values = None
        if reference_fft is not None:
            f_ref, amp_ref = reference_fft
            if len(f_ref) > 0:
                reference_values = np.maximum(amp_ref, 1e-12) if fft_scale == "log" else amp_ref
                reference_curve = plot.plot(
                    f_ref,
                    reference_values,
                    pen=pg.mkPen(
                        FFT_REFERENCE_SIGNAL_COLOR,
                        width=FFT_REFERENCE_SIGNAL_LINE_WIDTH,
                    ),
                )

        signal_curve = plot.plot(
            f_axis,
            y_values,
            pen=pg.mkPen(FFT_SIGNAL_COLOR, width=ANALYSIS_FFT_SIGNAL_LINE_WIDTH),
        )
        legend_entries.append(
            {
                "label": "Signal",
                "color": FFT_SIGNAL_COLOR,
                "checked": True,
                "callback": lambda visible, item=signal_curve: item.setVisible(bool(visible)),
            }
        )
        if reference_curve is not None:
            legend_entries.append(
                {
                    "label": "Reference",
                    "color": FFT_REFERENCE_SIGNAL_COLOR,
                    "checked": True,
                    "callback": lambda visible, item=reference_curve: item.setVisible(bool(visible)),
                }
            )


        max_avail_f = float(f_axis[-1]) if len(f_axis) > 0 else self.document.fs / 2.0
        if reference_fft is not None and len(reference_fft[0]) > 0:
            max_avail_f = max(max_avail_f, float(reference_fft[0][-1]))
        max_avail_f = max(max_avail_f, float(self.document.fs) / 2.0)
        fft_xlim = default_fft_xmax_hz(max_avail_f)

        guide_spec = build_frequency_axis_guides(
            getattr(self.document, "smoothed_tooth_frequency_profile", None)
            or self.document.tooth_frequency_profile,
            rpm=self.document.rpm,
            num_teeth=self.document.num_teeth,
            start=context.start,
            end=context.end,
            total_samples=len(self.document.signal_x),
            max_freq=fft_xlim,
        )
        guide_groups = guide_spec.get("groups", [])
        info_row = 0
        visible_signal_values = y_values[f_axis <= fft_xlim] if len(f_axis) > 0 else y_values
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
                if reference_fft is not None:
                    visible_reference = reference_values[reference_fft[0] <= fft_xlim]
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
                info_y = display_y_peak * max(
                    GUIDE_INFO_TEXT_Y_FACTOR - 0.07 * info_row,
                    0.55,
                )
            if group.get("info_text"):
                info_row += 1

            if group.get("guides"):
                group_state_key = str(group.get("state_key") or "")
                state_key = f"analysis_{group_state_key or group.get('legend_label')}"
                active_guide_keys.add(state_key)
                layer = self._analysis_harmonic_layer(plot, state_key, mode="axis")
                draw_z = 42 if "tooth" in group_state_key else 40
                text_z = draw_z + 1
                if "spindle_multiples" in group_state_key:
                    base_text_y = display_y_peak + display_text_step
                elif "tooth_multiples" in group_state_key:
                    base_text_y = display_y_peak - display_text_step
                else:
                    base_text_y = display_y_peak
                centers, lows, highs = axis_guide_arrays(group)
                region_color = QtGui.QColor(pg.mkColor(group_color))
                region_color.setAlpha(GUIDE_REGION_ALPHA)
                profile = (
                    getattr(self.document, "smoothed_tooth_frequency_profile", None)
                    or self.document.tooth_frequency_profile
                )
                geometry_key = (
                    id(profile),
                    int(context.start),
                    int(context.end),
                    round(float(fft_xlim), 6),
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
                layer.attach(plot)
                legend_entries.append(
                    {
                        "label": group.get("legend_label") or "Harm. fz(t)",
                        "color": group_color,
                        "checked": bool(group.get("checked", True)),
                        "state_key": group_state_key,
                        "callback": layer.set_visible,
                    }
                )

        for (plot_id, state_key), layer in self._analysis_harmonic_guide_layers.items():
            if plot_id == id(plot) and state_key.startswith("analysis_fft_"):
                if state_key not in active_guide_keys:
                    layer.set_visible(False)

        if is_machine_frf_guides_enabled():
            frf_items: list[object] = []
            try:
                eigenfreqs = get_frf_frequencies(
                    self.document.metadata.get("machine"),
                    project_settings=self.document.metadata,
                )
            except Exception:
                eigenfreqs = []
            for eigenfreq in eigenfreqs:
                if float(eigenfreq) > fft_xlim:
                    continue
                line = pg.InfiniteLine(
                    pos=float(eigenfreq),
                    angle=90,
                    pen=pg.mkPen(FRF_GUIDE_COLOR, width=FRF_GUIDE_LINE_WIDTH, style=QtCore.Qt.DashDotLine),
                )
                plot.addItem(line)
                frf_items.append(line)
            if frf_items:
                legend_entries.append(
                    {
                        "label": "FRF (modes)",
                        "color": FRF_GUIDE_COLOR,
                        "checked": True,
                        "callback": lambda visible, items=tuple(frf_items): [
                            item.setVisible(bool(visible)) for item in items
                        ],
                    }
                )

        plot.setTitle(
            self._format_fft_title(
                axis_key,
                domain_short,
                title_prefix,
                fft_title_details(len(analysis_signal), self.document.fs),
            )
        )
        plot.setXRange(0.0, fft_xlim, padding=0.0)
        if fft_scale == "linear" and len(y_values) > 0:
            y_max = float(np.max(visible_signal_values))
            if reference_values is not None and len(reference_values) > 0:
                f_ref = reference_fft[0] if reference_fft is not None else None
                if f_ref is not None:
                    visible_reference_values = reference_values[f_ref <= fft_xlim]
                    if len(visible_reference_values) == 0:
                        visible_reference_values = reference_values
                else:
                    visible_reference_values = reference_values
                y_max = max(y_max, float(np.max(visible_reference_values)))
            plot.setYRange(0.0, max(y_max * 1.25, 1e-9), padding=0.0)
        plot.set_overlay_legend(legend_entries)
        return None

    def _default_cepstrum_xlim_ms(self, max_available_ms: float) -> float:
        if max_available_ms <= 0:
            return 1.0
        rotation_period_ms = 0.0
        rpm = float(self.document.rpm or 0.0)
        if rpm > 0:
            rotation_period_ms = 60000.0 / rpm
        target_ms = max(60.0, rotation_period_ms * 2.0 if rotation_period_ms > 0 else 0.0)
        target_ms = min(target_ms, 250.0)
        return max(1.0, min(float(max_available_ms), target_ms))

    def _render_cepstrum_plot(
        self,
        plot: TrackingPlotWidget,
        axis: str | None,
        context: AnalysisPlotContext,
    ) -> None:
        axis_key = str(axis or "x").lower()
        plot.set_coordinate_formatter(lambda x, y, current=axis_key: f"q={x:.2f}ms, C{current}={y:.4g}")
        self._clear_plot(
            plot,
            title=f"Cepstrum {axis_key.upper()}",
            xlabel="Quefrency",
            ylabel="Amplitude",
            xunit="ms",
        )

        prepared = self._build_cepstrum_input(
            context.segments.get(axis_key),
            self.document.fs,
        )
        if prepared is None:
            self._show_placeholder(plot)
            return
        analysis_signal, title_prefix = prepared

        quefrency_s, cepstrum = calculate_real_cepstrum(analysis_signal, self.document.fs)
        if len(quefrency_s) == 0 or len(cepstrum) == 0:
            self._show_placeholder(plot)
            return

        quefrency_ms = quefrency_s * 1000.0
        reference_curve = None
        legend_entries: list[dict] = []
        reference_cepstrum = self._build_reference_cepstrum(axis_key)
        if reference_cepstrum is not None:
            q_ref_s, c_ref = reference_cepstrum
            if len(q_ref_s) > 0:
                reference_curve = plot.plot(
                    q_ref_s * 1000.0,
                    c_ref,
                    pen=pg.mkPen(
                        FFT_REFERENCE_SIGNAL_COLOR,
                        width=FFT_REFERENCE_SIGNAL_LINE_WIDTH,
                    ),
                )

        signal_curve = plot.plot(
            quefrency_ms,
            cepstrum,
            pen=pg.mkPen(FFT_SIGNAL_COLOR, width=ANALYSIS_FFT_SIGNAL_LINE_WIDTH),
        )
        legend_entries.append(
            {
                "label": "Signal",
                "color": FFT_SIGNAL_COLOR,
                "checked": True,
                "callback": lambda visible, item=signal_curve: item.setVisible(bool(visible)),
            }
        )
        if reference_curve is not None:
            legend_entries.append(
                {
                    "label": "Reference",
                    "color": FFT_REFERENCE_SIGNAL_COLOR,
                    "checked": True,
                    "callback": lambda visible, item=reference_curve: item.setVisible(bool(visible)),
                }
            )

        x_limit_ms = self._default_cepstrum_xlim_ms(float(quefrency_ms[-1]))
        guide_items: list[object] = []
        rpm = float(self.document.rpm or 0.0)
        guide_specs = [
            ("1 / f_sp", rpm / 60.0 if rpm > 0 else 0.0, FFT_SPINDLE_GUIDE_COLOR),
            (
                "1 / f_z",
                (rpm / 60.0) * self.document.num_teeth
                if rpm > 0 and self.document.num_teeth > 0
                else 0.0,
                FFT_TOOTH_GUIDE_COLOR,
            ),
        ]
        for label, freq_hz, color in guide_specs:
            if freq_hz <= 0:
                continue
            quefrency_marker_ms = 1000.0 / float(freq_hz)
            if quefrency_marker_ms > x_limit_ms:
                continue
            line = pg.InfiniteLine(
                pos=quefrency_marker_ms,
                angle=90,
                pen=pg.mkPen(color, style=QtCore.Qt.DashLine),
            )
            plot.addItem(line)
            guide_items.append(line)
            legend_entries.append(
                {
                    "label": label,
                    "color": color,
                    "checked": True,
                    "callback": lambda visible, item=line: item.setVisible(bool(visible)),
                }
            )

        quefrency_step_s = array_step(quefrency_s)
        cepstrum_details = [title_prefix]
        if quefrency_step_s > 0.0:
            cepstrum_details.append(f"qres. {format_duration_s(quefrency_step_s)}")
        plot.setTitle(
            f"Cepstrum {axis_key.upper()} ({join_title_details(*cepstrum_details)})"
        )
        plot.setXRange(0.0, x_limit_ms, padding=0.0)

        y_min = float(np.min(cepstrum))
        y_max = float(np.max(cepstrum))
        if reference_cepstrum is not None and len(reference_cepstrum[1]) > 0:
            y_min = min(y_min, float(np.min(reference_cepstrum[1])))
            y_max = max(y_max, float(np.max(reference_cepstrum[1])))
        if np.isclose(y_min, y_max):
            padding = max(abs(y_max) * 0.25, 1e-6)
        else:
            padding = (y_max - y_min) * 0.15
        plot.setYRange(y_min - padding, y_max + padding, padding=0.0)
        plot.set_overlay_legend(legend_entries)

    def _show_segment_statistics(self) -> None:
        window = self.window()
        if hasattr(window, "show_segment_statistics_for_page"):
            window.show_segment_statistics_for_page(self)
            return
        show_segment_statistics_dialog(self, self.document, self.current_selection)
