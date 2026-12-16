# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Settings page for the native Qt UI."""

from __future__ import annotations

from pathlib import Path

from PySide6 import QtCore, QtGui, QtWidgets

from labeling_tool.app_logging import get_latest_log_path
from labeling_tool.extensions.api import (
    BooleanExtensionSetting,
    ExtensionDefinition,
)
from labeling_tool.extensions.registry import (
    iter_boolean_extension_settings,
)
from labeling_tool.ml.model_registry import (
    describe_model_path,
    get_ml_model_path,
    get_models_dir,
    list_available_model_candidates,
)
from labeling_tool.runtime_config import (
    RUNTIME_CONFIG_PATH,
    get_analysis_default_plots,
    get_active_label_track_on_file_open,
    get_label_workspace_dir,
    get_plot_export_ask_for_location,
    get_plot_export_dir,
    get_default_labeler_id,
    get_default_log_dir,
    get_dashboard_plot_visibility,
    get_extension_setting,
    is_dashboard_spectrogram_overview_sync_enabled,
    get_machine_default_sample_rate_hz,
    get_machine_default_sensor_factor,
    get_free_mode_snap_action,
    get_selection_mode_on_file_open,
    is_auto_entry_exit_transition_enabled,
    is_auto_fill_unknown_engagement_on_save_enabled,
    is_developer_mode,
    is_free_mode_click_boundary_enabled,
    is_machine_frf_guides_enabled,
    is_metric_timeline_background_load_enabled,
    is_plot_legend_selection_persistence_enabled,
    is_show_valid_files_only_enabled,
    is_spectrogram_selection_overlay_enabled,
    is_stability_air_cut_to_unknown_cutting_enabled,
    reset_plot_legend_selections,
    set_active_label_track_on_file_open,
    set_analysis_default_plots,
    set_auto_entry_exit_transition_enabled,
    set_auto_fill_unknown_engagement_on_save_enabled,
    set_dashboard_plot_visibility,
    set_dashboard_spectrogram_overview_sync_enabled,
    set_label_workspace_dir,
    set_plot_export_ask_for_location,
    set_plot_export_dir,
    set_default_labeler_id,
    set_default_log_dir,
    set_developer_mode,
    set_extension_setting,
    set_free_mode_click_boundary_enabled,
    set_free_mode_snap_action,
    set_machine_default_sample_rate_hz,
    set_machine_default_sensor_factor,
    set_machine_frf_guides_enabled,
    set_metric_timeline_background_load_enabled,
    set_plot_legend_selection_persistence_enabled,
    set_selection_mode_on_file_open,
    set_show_valid_files_only_enabled,
    set_spectrogram_selection_overlay_enabled,
    set_stability_air_cut_to_unknown_cutting_enabled,
)
from labeling_tool.sample_weight_policy import (
    WeightPolicy,
    get_runtime_weight_policy,
    set_runtime_weight_policy,
)
from labeling_tool.ui.constants import (
    PAGE_TITLE_STYLE_LARGE,
    SECONDARY_TEXT_COLOR,
)


class SettingsPage(QtWidgets.QWidget):
    _CUSTOM_MODEL_PATH_SENTINEL = "__custom_ml_model_path__"

    statusMessage = QtCore.Signal(str)
    workingDirectoryChangeRequested = QtCore.Signal(str)
    labelExportDirChanged = QtCore.Signal(str)
    logDirChanged = QtCore.Signal(str)
    developerModeChanged = QtCore.Signal(bool)
    labelerIdChanged = QtCore.Signal(str)
    weightPolicyChanged = QtCore.Signal(dict)
    dashboardPlotVisibilityChanged = QtCore.Signal(dict)
    spectrogramOverviewSyncChanged = QtCore.Signal(bool)
    plotLegendSelectionPersistenceChanged = QtCore.Signal(bool)
    plotLegendSelectionsReset = QtCore.Signal()
    freeModeClickBoundaryChanged = QtCore.Signal(bool)
    spectrogramSelectionOverlayChanged = QtCore.Signal(bool)
    showValidFilesOnlyChanged = QtCore.Signal(bool)
    analysisDefaultPlotsChanged = QtCore.Signal(tuple)
    metricTimelineBackgroundLoadChanged = QtCore.Signal(bool)
    mlModelPathChangeRequested = QtCore.Signal(str)
    extensionSettingChanged = QtCore.Signal(str, str, object)
    machineFrfGuidesVisibilityChanged = QtCore.Signal(bool)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._data_dir = ""
        self._ml_model_path = get_ml_model_path()
        self._extension_setting_checkboxes: dict[
            tuple[str, str], QtWidgets.QCheckBox
        ] = {}
        self._build_ui()
        self.refresh_values()

    def _build_ui(self) -> None:
        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(10)

        title = QtWidgets.QLabel("Settings")
        title.setStyleSheet(PAGE_TITLE_STYLE_LARGE)
        root.addWidget(title)

        self.settings_tabs = QtWidgets.QTabWidget()
        self.settings_tabs.setDocumentMode(True)

        def create_tab_page() -> tuple[QtWidgets.QWidget, QtWidgets.QVBoxLayout]:
            page = QtWidgets.QWidget()
            layout = QtWidgets.QVBoxLayout(page)
            layout.setContentsMargins(8, 8, 8, 8)
            layout.setSpacing(10)
            return page, layout

        paths_box = QtWidgets.QGroupBox("Storage Paths")
        paths_layout = QtWidgets.QGridLayout(paths_box)
        paths_layout.setColumnStretch(1, 1)

        self.data_dir_edit = self._create_path_edit()
        self._add_path_row(
            paths_layout,
            0,
            "Measurement Data Root",
            self.data_dir_edit,
            choose_callback=self._choose_data_dir,
            open_callback=lambda: self._open_folder(self.data_dir_edit.text()),
        )

        self.label_export_dir_edit = self._create_path_edit()
        self._add_path_row(
            paths_layout,
            1,
            "Label Workspace",
            self.label_export_dir_edit,
            choose_callback=self._choose_label_export_dir,
            open_callback=lambda: self._open_folder(self.label_export_dir_edit.text()),
        )

        self.log_dir_edit = self._create_path_edit()
        self._add_path_row(
            paths_layout,
            2,
            "Log Folder",
            self.log_dir_edit,
            choose_callback=self._choose_log_dir,
            open_callback=lambda: self._open_folder(self.log_dir_edit.text()),
        )

        self.plot_export_dir_edit = self._create_path_edit()
        self._add_path_row(
            paths_layout,
            3,
            "Plot Export Folder",
            self.plot_export_dir_edit,
            choose_callback=self._choose_plot_export_dir,
            open_callback=lambda: self._open_folder(self.plot_export_dir_edit.text()),
        )

        self.plot_export_ask_checkbox = QtWidgets.QCheckBox(
            "Ask for the destination on every plot export"
        )
        self.plot_export_ask_checkbox.setToolTip(
            "On: a save dialog opens for each export, starting in the folder "
            "above. Off: the file is written into that folder directly and its "
            "path is reported in the status bar."
        )
        self.plot_export_ask_checkbox.toggled.connect(
            self._on_plot_export_ask_toggled
        )
        paths_layout.addWidget(self.plot_export_ask_checkbox, 4, 1, 1, 2)

        paths_layout.addWidget(QtWidgets.QLabel("Current Log"), 5, 0)
        self.current_log_edit = self._create_path_edit(read_only=True)
        paths_layout.addWidget(self.current_log_edit, 5, 1)
        open_current_log_button = QtWidgets.QPushButton("Open")
        open_current_log_button.clicked.connect(self._open_current_log)
        paths_layout.addWidget(open_current_log_button, 5, 2)

        paths_layout.addWidget(QtWidgets.QLabel("Runtime Settings"), 6, 0)
        self.runtime_config_edit = self._create_path_edit(read_only=True)
        paths_layout.addWidget(self.runtime_config_edit, 6, 1)
        open_runtime_button = QtWidgets.QPushButton("Open Folder")
        open_runtime_button.clicked.connect(lambda: self._open_folder(str(RUNTIME_CONFIG_PATH.parent)))
        paths_layout.addWidget(open_runtime_button, 6, 2)
        paths_note = QtWidgets.QLabel(
            "Changing the log folder affects new log files after the next restart. "
            "The current log remains at the path shown above."
        )
        paths_note.setWordWrap(True)
        paths_note.setStyleSheet(f"color: {SECONDARY_TEXT_COLOR};")

        paths_tab, paths_tab_layout = create_tab_page()
        paths_tab_layout.addWidget(paths_box)
        paths_tab_layout.addWidget(paths_note)
        paths_tab_layout.addStretch(1)
        self.settings_tabs.addTab(paths_tab, "Paths")

        identity_box = QtWidgets.QGroupBox("Labeling")
        identity_layout = QtWidgets.QGridLayout(identity_box)
        identity_layout.setColumnStretch(1, 1)
        identity_layout.addWidget(QtWidgets.QLabel("Labeler ID"), 0, 0)
        self.labeler_id_edit = QtWidgets.QLineEdit()
        identity_layout.addWidget(self.labeler_id_edit, 0, 1)
        save_labeler_button = QtWidgets.QPushButton("Save")
        save_labeler_button.clicked.connect(self._save_labeler_id)
        identity_layout.addWidget(save_labeler_button, 0, 2)

        identity_layout.addWidget(QtWidgets.QLabel("Selection Mode on File Open"), 1, 0)
        self.selection_mode_on_file_open_combo = QtWidgets.QComboBox()
        self.selection_mode_on_file_open_combo.addItem("Batch Mode", "batch")
        self.selection_mode_on_file_open_combo.addItem("Free Mode", "free")
        self.selection_mode_on_file_open_combo.addItem("Keep Current Selection Mode", "keep")
        self.selection_mode_on_file_open_combo.setToolTip(
            "Choose how Batch Mode / Free Mode is initialized whenever a file is opened."
        )
        self.selection_mode_on_file_open_combo.currentIndexChanged.connect(
            self._save_selection_mode_on_file_open
        )
        identity_layout.addWidget(self.selection_mode_on_file_open_combo, 1, 1, 1, 2)

        identity_layout.addWidget(QtWidgets.QLabel("Active Label Track on File Open"), 2, 0)
        self.active_label_track_on_file_open_combo = QtWidgets.QComboBox()
        self.active_label_track_on_file_open_combo.addItem("Stability", "stability")
        self.active_label_track_on_file_open_combo.addItem("Process", "engagement")
        self.active_label_track_on_file_open_combo.addItem("Keep Current Label Track", "keep")
        self.active_label_track_on_file_open_combo.setToolTip(
            "Choose whether Stability or Process is active whenever a file is opened."
        )
        self.active_label_track_on_file_open_combo.currentIndexChanged.connect(
            self._save_active_label_track_on_file_open
        )
        identity_layout.addWidget(self.active_label_track_on_file_open_combo, 2, 1, 1, 2)

        self.show_valid_files_only_checkbox = QtWidgets.QCheckBox(
            "Only show files that are not too short"
        )
        self.show_valid_files_only_checkbox.setToolTip(
            "When enabled, the Files page hides measurements whose last scan status is too short. "
            "Run Scan Files after changing the measurement data root."
        )
        self.show_valid_files_only_checkbox.toggled.connect(
            self._toggle_show_valid_files_only
        )
        identity_layout.addWidget(self.show_valid_files_only_checkbox, 3, 0, 1, 3)

        self.auto_entry_exit_transition_checkbox = QtWidgets.QCheckBox(
            "Auto-fill Stability Transition for Material Entry or Exit"
        )
        self.auto_entry_exit_transition_checkbox.setToolTip(
            "When enabled, applying Material Entry or Material Exit "
            "also writes Stability Transition for the same selected range."
        )
        self.auto_entry_exit_transition_checkbox.toggled.connect(
            self._toggle_auto_entry_exit_transition
        )
        identity_layout.addWidget(self.auto_entry_exit_transition_checkbox, 4, 0, 1, 3)

        auto_transition_hint = QtWidgets.QLabel(
            "This is a saved profile setting. It speeds up the common workflow, but the "
            "inserted transition labels remain normal editable labels."
        )
        auto_transition_hint.setWordWrap(True)
        auto_transition_hint.setStyleSheet(f"color: {SECONDARY_TEXT_COLOR};")
        identity_layout.addWidget(auto_transition_hint, 5, 0, 1, 3)

        self.stability_air_cut_to_unknown_cutting_checkbox = QtWidgets.QCheckBox(
            "Stability label on Air Cut converts process to Unknown Cutting"
        )
        self.stability_air_cut_to_unknown_cutting_checkbox.setToolTip(
            "When enabled, applying a Stability label over Air Cut samples changes "
            "those process samples to Unknown Cutting so the Stability label can be written."
        )
        self.stability_air_cut_to_unknown_cutting_checkbox.toggled.connect(
            self._toggle_stability_air_cut_to_unknown_cutting
        )
        identity_layout.addWidget(
            self.stability_air_cut_to_unknown_cutting_checkbox,
            6,
            0,
            1,
            3,
        )

        self.auto_fill_unknown_engagement_on_save_checkbox = QtWidgets.QCheckBox(
            "Fill remaining unknown process state on save"
        )
        self.auto_fill_unknown_engagement_on_save_checkbox.setToolTip(
            "When enabled, saving can fill remaining Unknown process samples without "
            "a stability label as Air Cut. A confirmation dialog is shown before labels are changed."
        )
        self.auto_fill_unknown_engagement_on_save_checkbox.toggled.connect(
            self._toggle_auto_fill_unknown_engagement_on_save
        )
        identity_layout.addWidget(
            self.auto_fill_unknown_engagement_on_save_checkbox,
            7,
            0,
            1,
            3,
        )
        self.free_mode_click_boundary_checkbox = QtWidgets.QCheckBox(
            "Free Mode click sets a boundary first"
        )
        self.free_mode_click_boundary_checkbox.setToolTip(
            "When enabled, a Free Mode click places one boundary. Create the interval with modifiers or by dragging."
        )
        self.free_mode_click_boundary_checkbox.toggled.connect(
            self._toggle_free_mode_click_boundary
        )
        identity_layout.addWidget(self.free_mode_click_boundary_checkbox, 8, 0, 1, 3)

        identity_layout.addWidget(QtWidgets.QLabel("Free Mode Snap Action"), 9, 0)
        self.free_mode_snap_action_combo = QtWidgets.QComboBox()
        self.free_mode_snap_action_combo.addItem("Nearest Label Boundary", "nearest_boundary")
        self.free_mode_snap_action_combo.addItem("Select Current Label Section", "select_label_section")
        self.free_mode_snap_action_combo.setToolTip(
            "Choose what the S shortcut does in Free Mode, especially when only the vertical boundary selector is active."
        )
        self.free_mode_snap_action_combo.currentIndexChanged.connect(
            self._save_free_mode_snap_action
        )
        identity_layout.addWidget(self.free_mode_snap_action_combo, 9, 1, 1, 2)

        self.spectrogram_selection_overlay_checkbox = QtWidgets.QCheckBox(
            "Show selected interval in spectrogram"
        )
        self.spectrogram_selection_overlay_checkbox.setToolTip(
            "Draw the active interval or pending boundary in the spectrogram. The plot context menu can change this too."
        )
        self.spectrogram_selection_overlay_checkbox.toggled.connect(
            self._toggle_spectrogram_selection_overlay
        )
        identity_layout.addWidget(self.spectrogram_selection_overlay_checkbox, 10, 0, 1, 3)

        metadata_defaults_box = QtWidgets.QGroupBox("Measurement Metadata Defaults")
        metadata_defaults_layout = QtWidgets.QGridLayout(metadata_defaults_box)
        metadata_defaults_layout.setColumnStretch(1, 1)
        self.default_sample_rate_spin = QtWidgets.QDoubleSpinBox()
        self.default_sample_rate_spin.setDecimals(1)
        self.default_sample_rate_spin.setRange(0.0, 1_000_000_000.0)
        self.default_sample_rate_spin.setSpecialValueText("Ask when unavailable")
        self.default_sample_rate_spin.setSingleStep(100.0)
        self.default_sample_rate_spin.setSuffix(" Hz")
        metadata_defaults_layout.addWidget(QtWidgets.QLabel("Sample Rate"), 0, 0)
        metadata_defaults_layout.addWidget(self.default_sample_rate_spin, 0, 1)
        self.default_sensor_factor_spin = QtWidgets.QDoubleSpinBox()
        self.default_sensor_factor_spin.setDecimals(6)
        self.default_sensor_factor_spin.setRange(0.000001, 1_000_000_000.0)
        self.default_sensor_factor_spin.setSingleStep(0.1)
        metadata_defaults_layout.addWidget(QtWidgets.QLabel("Encoder Factor"), 1, 0)
        metadata_defaults_layout.addWidget(self.default_sensor_factor_spin, 1, 1)
        save_metadata_defaults_button = QtWidgets.QPushButton("Save Defaults")
        save_metadata_defaults_button.clicked.connect(self._save_machine_metadata_defaults)
        metadata_defaults_layout.addWidget(save_metadata_defaults_button, 0, 2, 2, 1)
        metadata_defaults_hint = QtWidgets.QLabel(
            "These values prefill the metadata review dialog when a measurement has no specific value. "
            "Nominal RPM is not defaulted."
        )
        metadata_defaults_hint.setWordWrap(True)
        metadata_defaults_hint.setStyleSheet(f"color: {SECONDARY_TEXT_COLOR};")
        metadata_defaults_layout.addWidget(metadata_defaults_hint, 2, 0, 1, 3)

        dashboard_box = QtWidgets.QGroupBox("Dashboard Detail Plots")
        dashboard_layout = QtWidgets.QGridLayout(dashboard_box)
        dashboard_layout.setColumnStretch(1, 1)
        self.dashboard_plot_visibility_checkboxes: dict[str, QtWidgets.QCheckBox] = {}
        dashboard_plot_options = (
            ("spectrogram", "Show spectrogram"),
            ("fft", "Show FFT"),
            ("orbit", "Show orbit"),
        )
        for row, (plot_key, label) in enumerate(dashboard_plot_options):
            checkbox = QtWidgets.QCheckBox(label)
            checkbox.setToolTip(
                "Show this dashboard detail plot. Hidden plots are not refreshed for the current selection."
            )
            checkbox.toggled.connect(
                lambda checked, key=plot_key: self._toggle_dashboard_plot_visibility(key, checked)
            )
            self.dashboard_plot_visibility_checkboxes[plot_key] = checkbox
            dashboard_layout.addWidget(checkbox, row, 0, 1, 2)
        self.spectrogram_overview_sync_checkbox = QtWidgets.QCheckBox(
            "Sync spectrogram with acceleration overview"
        )
        self.spectrogram_overview_sync_checkbox.setToolTip(
            "When enabled, the dashboard spectrogram follows the acceleration overview viewport "
            "whenever FFT and Orbit are hidden or opened outside the embedded dashboard area."
        )
        self.spectrogram_overview_sync_checkbox.toggled.connect(
            self._toggle_spectrogram_overview_sync
        )
        dashboard_layout.addWidget(
            self.spectrogram_overview_sync_checkbox,
            len(dashboard_plot_options),
            0,
            1,
            2,
        )

        legend_box = QtWidgets.QGroupBox("Plot Legends")
        legend_layout = QtWidgets.QGridLayout(legend_box)
        legend_layout.setColumnStretch(0, 1)
        self.remember_plot_legend_selections_checkbox = QtWidgets.QCheckBox(
            "Remember selected legend entries between sessions"
        )
        self.remember_plot_legend_selections_checkbox.setToolTip(
            "Store the checked entries separately for each plot."
        )
        self.remember_plot_legend_selections_checkbox.toggled.connect(
            self._toggle_plot_legend_selection_persistence
        )
        legend_layout.addWidget(self.remember_plot_legend_selections_checkbox, 0, 0)
        self.reset_plot_legend_selections_button = QtWidgets.QPushButton(
            "Reset legend selections"
        )
        self.reset_plot_legend_selections_button.setToolTip(
            "Clear all remembered legend entries and restore their plot defaults."
        )
        self.reset_plot_legend_selections_button.clicked.connect(
            self._reset_plot_legend_selections
        )
        legend_layout.addWidget(self.reset_plot_legend_selections_button, 0, 1)

        labeling_tab, labeling_tab_layout = create_tab_page()
        labeling_tab_layout.addWidget(identity_box)
        labeling_tab_layout.addWidget(metadata_defaults_box)
        labeling_tab_layout.addWidget(dashboard_box)
        labeling_tab_layout.addWidget(legend_box)
        labeling_tab_layout.addStretch(1)
        self.settings_tabs.addTab(labeling_tab, "Labeling")

        analysis_box = QtWidgets.QGroupBox("Analysis Startup Plots")
        analysis_layout = QtWidgets.QGridLayout(analysis_box)
        analysis_layout.setColumnStretch(1, 1)
        from labeling_tool.ui.pages.analysis_page import ANALYSIS_PLOT_DEFINITIONS

        self.analysis_default_plot_combos: list[QtWidgets.QComboBox] = []
        for row in range(3):
            analysis_layout.addWidget(QtWidgets.QLabel(f"Slot {row + 1}"), row, 0)
            combo = QtWidgets.QComboBox()
            for definition in ANALYSIS_PLOT_DEFINITIONS:
                combo.addItem(definition.label, definition.key)
            analysis_layout.addWidget(combo, row, 1)
            self.analysis_default_plot_combos.append(combo)
        save_analysis_plots_button = QtWidgets.QPushButton("Save Analysis Plots")
        save_analysis_plots_button.clicked.connect(self._save_analysis_default_plots)
        analysis_layout.addWidget(save_analysis_plots_button, 3, 1, alignment=QtCore.Qt.AlignRight)
        analysis_hint = QtWidgets.QLabel(
            "These saved profile defaults are used when the Analysis page is created at startup."
        )
        analysis_hint.setWordWrap(True)
        analysis_hint.setStyleSheet(f"color: {SECONDARY_TEXT_COLOR};")
        analysis_layout.addWidget(analysis_hint, 4, 0, 1, 2)

        metric_timeline_box = QtWidgets.QGroupBox("Metric Timeline")
        metric_timeline_layout = QtWidgets.QVBoxLayout(metric_timeline_box)
        self.metric_timeline_background_load_checkbox = QtWidgets.QCheckBox(
            "Load metric timeline in background on file open"
        )
        self.metric_timeline_background_load_checkbox.setToolTip(
            "When enabled, the Metrics page starts computing its selected tracks "
            "as soon as a measurement is loaded, even if the Metrics tab is not opened."
        )
        self.metric_timeline_background_load_checkbox.toggled.connect(
            self._toggle_metric_timeline_background_load
        )
        metric_timeline_layout.addWidget(self.metric_timeline_background_load_checkbox)
        metric_timeline_hint = QtWidgets.QLabel(
            "This makes switching to the Metrics tab faster, but file loading can start "
            "additional CPU work in the background."
        )
        metric_timeline_hint.setWordWrap(True)
        metric_timeline_hint.setStyleSheet(f"color: {SECONDARY_TEXT_COLOR};")
        metric_timeline_layout.addWidget(metric_timeline_hint)

        plot_guides_box = QtWidgets.QGroupBox("Plot Guides")
        plot_guides_layout = QtWidgets.QVBoxLayout(plot_guides_box)
        self.machine_frf_guides_checkbox = QtWidgets.QCheckBox(
            "Load and show machine FRF guide lines"
        )
        self.machine_frf_guides_checkbox.setToolTip(
            "When disabled, machine FRF frequencies are not loaded and FRF guide lines are hidden in Dashboard and Analysis plots."
        )
        self.machine_frf_guides_checkbox.toggled.connect(
            self._toggle_machine_frf_guides
        )
        plot_guides_layout.addWidget(self.machine_frf_guides_checkbox)
        plot_guides_hint = QtWidgets.QLabel(
            "Disable this when FRF overlays are not needed or when machine-specific FRF files should not be read."
        )
        plot_guides_hint.setWordWrap(True)
        plot_guides_hint.setStyleSheet(f"color: {SECONDARY_TEXT_COLOR};")
        plot_guides_layout.addWidget(plot_guides_hint)

        analysis_tab, analysis_tab_layout = create_tab_page()
        analysis_tab_layout.addWidget(analysis_box)
        analysis_tab_layout.addWidget(metric_timeline_box)
        analysis_tab_layout.addWidget(plot_guides_box)
        analysis_tab_layout.addStretch(1)
        self.settings_tabs.addTab(analysis_tab, "Analysis")

        policy_box = QtWidgets.QGroupBox("Training Weight Policy")
        policy_layout = QtWidgets.QGridLayout(policy_box)
        policy_layout.setColumnStretch(1, 1)

        self.weight_high_spin = self._create_weight_spin()
        self.weight_medium_spin = self._create_weight_spin()
        self.weight_low_spin = self._create_weight_spin()
        self.auto_cap_spin = self._create_weight_spin(maximum=1.0)
        self.auto_mass_ratio_spin = self._create_weight_spin(maximum=10.0)
        self.segment_mass_cap_spin = self._create_weight_spin(maximum=1_000_000.0)
        self.segment_mass_cap_spin.setSpecialValueText("Off")
        self.include_auto_checkbox = QtWidgets.QCheckBox("Use unreviewed auto labels for training")
        self.include_imported_checkbox = QtWidgets.QCheckBox("Treat imported legacy labels as human-reviewed")

        rows = [
            ("Certain weight", self.weight_high_spin),
            ("Uncertain weight", self.weight_medium_spin),
            ("Very uncertain weight", self.weight_low_spin),
            ("Auto-only per-sample cap", self.auto_cap_spin),
            ("Auto mass / human mass cap", self.auto_mass_ratio_spin),
            ("Max segment weight mass", self.segment_mass_cap_spin),
        ]
        for row, (label, widget) in enumerate(rows):
            policy_layout.addWidget(QtWidgets.QLabel(label), row, 0)
            policy_layout.addWidget(widget, row, 1)
        base_row = len(rows)
        policy_layout.addWidget(self.include_auto_checkbox, base_row, 0, 1, 2)
        policy_layout.addWidget(self.include_imported_checkbox, base_row + 1, 0, 1, 2)
        save_policy_button = QtWidgets.QPushButton("Save Weight Policy")
        save_policy_button.clicked.connect(self._save_weight_policy)
        policy_layout.addWidget(save_policy_button, base_row + 2, 1, alignment=QtCore.Qt.AlignRight)

        policy_hint = QtWidgets.QLabel(
            "These numbers are training-policy parameters. Saved labels keep the semantic confidence level."
        )
        policy_hint.setWordWrap(True)
        policy_hint.setStyleSheet(f"color: {SECONDARY_TEXT_COLOR};")
        policy_layout.addWidget(policy_hint, base_row + 3, 0, 1, 2)

        ml_model_box = QtWidgets.QGroupBox("ML Prelabeling Model")
        ml_model_layout = QtWidgets.QGridLayout(ml_model_box)
        ml_model_layout.setColumnStretch(1, 1)
        ml_model_layout.addWidget(QtWidgets.QLabel("Active Model"), 0, 0)
        self.ml_model_combo = QtWidgets.QComboBox()
        self.ml_model_combo.setMinimumContentsLength(36)
        self.ml_model_combo.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.ml_model_combo.currentIndexChanged.connect(self._on_ml_model_changed)
        ml_model_layout.addWidget(self.ml_model_combo, 0, 1)
        ml_model_hint = QtWidgets.QLabel(
            "This global model is used when Auto Prelabeling is set to ML. "
            "Changing it reloads the current live ML proposal when possible."
        )
        ml_model_hint.setWordWrap(True)
        ml_model_hint.setStyleSheet(f"color: {SECONDARY_TEXT_COLOR};")
        ml_model_layout.addWidget(ml_model_hint, 1, 0, 1, 2)
        training_tab, training_tab_layout = create_tab_page()
        training_tab_layout.addWidget(ml_model_box)
        training_tab_layout.addWidget(policy_box)
        training_tab_layout.addStretch(1)
        self.settings_tabs.addTab(training_tab, "Training")

        mode_box = QtWidgets.QGroupBox("Mode")
        mode_layout = QtWidgets.QVBoxLayout(mode_box)
        self.developer_mode_checkbox = QtWidgets.QCheckBox("Developer Mode")
        self.developer_mode_checkbox.toggled.connect(self._toggle_developer_mode)
        mode_layout.addWidget(self.developer_mode_checkbox)
        mode_hint = QtWidgets.QLabel(
            "Developer mode shows advanced diagnostics and permits unapproved "
            "local ML models. Enable it only for development and model testing."
        )
        mode_hint.setWordWrap(True)
        mode_hint.setStyleSheet(f"color: {SECONDARY_TEXT_COLOR};")
        mode_layout.addWidget(mode_hint)
        mode_tab, mode_tab_layout = create_tab_page()
        mode_tab_layout.addWidget(mode_box)
        mode_tab_layout.addStretch(1)
        self.settings_tabs.addTab(mode_tab, "Mode")

        extension_settings = iter_boolean_extension_settings()
        if extension_settings:
            extensions_tab, extensions_layout = create_tab_page()
            extensions_by_id: dict[
                str,
                list[tuple[ExtensionDefinition, BooleanExtensionSetting]],
            ] = {}
            for extension, setting in extension_settings:
                extensions_by_id.setdefault(extension.extension_id, []).append(
                    (extension, setting)
                )
            for extension_id in sorted(
                extensions_by_id,
                key=lambda value: extensions_by_id[value][0][0].display_name.casefold(),
            ):
                entries = extensions_by_id[extension_id]
                extension = entries[0][0]
                group = QtWidgets.QGroupBox(
                    f"{extension.display_name} ({extension.version})"
                )
                group_layout = QtWidgets.QVBoxLayout(group)
                for _extension, setting in entries:
                    checkbox = QtWidgets.QCheckBox(setting.label)
                    if setting.description:
                        checkbox.setToolTip(setting.description)
                    checkbox.toggled.connect(
                        lambda checked, current_extension=extension_id,
                        current_setting=setting: self._toggle_extension_setting(
                            current_extension,
                            current_setting.key,
                            bool(checked),
                        )
                    )
                    group_layout.addWidget(checkbox)
                    self._extension_setting_checkboxes[
                        (extension_id, setting.key)
                    ] = checkbox
                    if setting.description:
                        hint = QtWidgets.QLabel(setting.description)
                        hint.setWordWrap(True)
                        hint.setStyleSheet(f"color: {SECONDARY_TEXT_COLOR};")
                        group_layout.addWidget(hint)
                extensions_layout.addWidget(group)
            extensions_layout.addStretch(1)
            self.settings_tabs.addTab(extensions_tab, "Extensions")

        root.addWidget(self.settings_tabs, stretch=1)

    @staticmethod
    def _create_path_edit(*, read_only: bool = True) -> QtWidgets.QLineEdit:
        edit = QtWidgets.QLineEdit()
        edit.setReadOnly(read_only)
        edit.setMinimumWidth(420)
        return edit

    def _add_path_row(
        self,
        layout: QtWidgets.QGridLayout,
        row: int,
        label: str,
        edit: QtWidgets.QLineEdit,
        *,
        choose_callback,
        open_callback,
    ) -> None:
        layout.addWidget(QtWidgets.QLabel(label), row, 0)
        layout.addWidget(edit, row, 1)
        choose_button = QtWidgets.QPushButton("Choose ...")
        choose_button.clicked.connect(choose_callback)
        layout.addWidget(choose_button, row, 2)
        open_button = QtWidgets.QPushButton("Open")
        open_button.clicked.connect(open_callback)
        layout.addWidget(open_button, row, 3)

    @staticmethod
    def _create_weight_spin(*, maximum: float = 1.0) -> QtWidgets.QDoubleSpinBox:
        spin = QtWidgets.QDoubleSpinBox()
        spin.setDecimals(3)
        spin.setRange(0.0, float(maximum))
        spin.setSingleStep(0.05)
        spin.setMaximumWidth(120)
        return spin

    def set_context(self, *, data_dir: str, label_export_dir: str | None = None) -> None:
        self._data_dir = str(data_dir or "")
        self.data_dir_edit.setText(self._data_dir)
        if label_export_dir is not None:
            self.label_export_dir_edit.setText(str(label_export_dir))
        self.refresh_values(update_data_dir=False)

    def refresh_values(self, *, update_data_dir: bool = True) -> None:
        if update_data_dir and self._data_dir:
            self.data_dir_edit.setText(self._data_dir)
        self.label_export_dir_edit.setText(get_label_workspace_dir())
        self.plot_export_dir_edit.setText(get_plot_export_dir())
        plot_export_blocker = QtCore.QSignalBlocker(self.plot_export_ask_checkbox)
        self.plot_export_ask_checkbox.setChecked(get_plot_export_ask_for_location())
        del plot_export_blocker
        self.log_dir_edit.setText(get_default_log_dir())
        latest_log = get_latest_log_path()
        self.current_log_edit.setText(str(latest_log) if latest_log is not None else "")
        self.runtime_config_edit.setText(str(RUNTIME_CONFIG_PATH))
        self.labeler_id_edit.setText(get_default_labeler_id() or "")
        self._refresh_weight_policy_values()
        selection_mode_blocker = QtCore.QSignalBlocker(
            self.selection_mode_on_file_open_combo
        )
        selection_mode_index = self.selection_mode_on_file_open_combo.findData(
            get_selection_mode_on_file_open()
        )
        self.selection_mode_on_file_open_combo.setCurrentIndex(
            selection_mode_index if selection_mode_index >= 0 else 0
        )
        del selection_mode_blocker
        label_track_blocker = QtCore.QSignalBlocker(
            self.active_label_track_on_file_open_combo
        )
        label_track_index = self.active_label_track_on_file_open_combo.findData(
            get_active_label_track_on_file_open()
        )
        self.active_label_track_on_file_open_combo.setCurrentIndex(
            label_track_index if label_track_index >= 0 else 0
        )
        del label_track_blocker
        sample_rate_blocker = QtCore.QSignalBlocker(self.default_sample_rate_spin)
        self.default_sample_rate_spin.setValue(get_machine_default_sample_rate_hz() or 0.0)
        del sample_rate_blocker
        sensor_factor_blocker = QtCore.QSignalBlocker(self.default_sensor_factor_spin)
        self.default_sensor_factor_spin.setValue(get_machine_default_sensor_factor())
        del sensor_factor_blocker
        auto_transition_blocker = QtCore.QSignalBlocker(
            self.auto_entry_exit_transition_checkbox
        )
        self.auto_entry_exit_transition_checkbox.setChecked(
            is_auto_entry_exit_transition_enabled()
        )
        del auto_transition_blocker
        air_cut_blocker = QtCore.QSignalBlocker(
            self.stability_air_cut_to_unknown_cutting_checkbox
        )
        self.stability_air_cut_to_unknown_cutting_checkbox.setChecked(
            is_stability_air_cut_to_unknown_cutting_enabled()
        )
        del air_cut_blocker
        auto_fill_blocker = QtCore.QSignalBlocker(
            self.auto_fill_unknown_engagement_on_save_checkbox
        )
        self.auto_fill_unknown_engagement_on_save_checkbox.setChecked(
            is_auto_fill_unknown_engagement_on_save_enabled()
        )
        del auto_fill_blocker
        show_valid_blocker = QtCore.QSignalBlocker(
            self.show_valid_files_only_checkbox
        )
        self.show_valid_files_only_checkbox.setChecked(
            is_show_valid_files_only_enabled()
        )
        del show_valid_blocker
        free_boundary_blocker = QtCore.QSignalBlocker(
            self.free_mode_click_boundary_checkbox
        )
        self.free_mode_click_boundary_checkbox.setChecked(
            is_free_mode_click_boundary_enabled()
        )
        del free_boundary_blocker
        snap_action_blocker = QtCore.QSignalBlocker(
            self.free_mode_snap_action_combo
        )
        snap_action_index = self.free_mode_snap_action_combo.findData(
            get_free_mode_snap_action()
        )
        self.free_mode_snap_action_combo.setCurrentIndex(
            snap_action_index if snap_action_index >= 0 else 0
        )
        del snap_action_blocker
        spectrogram_overlay_blocker = QtCore.QSignalBlocker(
            self.spectrogram_selection_overlay_checkbox
        )
        self.spectrogram_selection_overlay_checkbox.setChecked(
            is_spectrogram_selection_overlay_enabled()
        )
        del spectrogram_overlay_blocker
        extension_settings = {
            (extension.extension_id, setting.key): setting
            for extension, setting in iter_boolean_extension_settings()
        }
        for identity, checkbox in self._extension_setting_checkboxes.items():
            setting = extension_settings.get(identity)
            if setting is None:
                continue
            blocker = QtCore.QSignalBlocker(checkbox)
            checkbox.setChecked(
                bool(
                    get_extension_setting(
                        identity[0],
                        identity[1],
                        default=setting.default,
                    )
                )
            )
            del blocker
        dashboard_visibility = get_dashboard_plot_visibility()
        for plot_key, checkbox in self.dashboard_plot_visibility_checkboxes.items():
            blocker = QtCore.QSignalBlocker(checkbox)
            checkbox.setChecked(bool(dashboard_visibility.get(plot_key, False)))
            del blocker
        spectrogram_sync_blocker = QtCore.QSignalBlocker(
            self.spectrogram_overview_sync_checkbox
        )
        self.spectrogram_overview_sync_checkbox.setChecked(
            is_dashboard_spectrogram_overview_sync_enabled()
        )
        del spectrogram_sync_blocker
        legend_persistence_blocker = QtCore.QSignalBlocker(
            self.remember_plot_legend_selections_checkbox
        )
        self.remember_plot_legend_selections_checkbox.setChecked(
            is_plot_legend_selection_persistence_enabled()
        )
        del legend_persistence_blocker
        analysis_defaults = get_analysis_default_plots()
        for combo, key in zip(self.analysis_default_plot_combos, analysis_defaults):
            blocker = QtCore.QSignalBlocker(combo)
            index = combo.findData(key)
            combo.setCurrentIndex(index if index >= 0 else combo.findData("none"))
            del blocker
        metric_background_blocker = QtCore.QSignalBlocker(
            self.metric_timeline_background_load_checkbox
        )
        self.metric_timeline_background_load_checkbox.setChecked(
            is_metric_timeline_background_load_enabled()
        )
        del metric_background_blocker
        frf_guides_blocker = QtCore.QSignalBlocker(
            self.machine_frf_guides_checkbox
        )
        self.machine_frf_guides_checkbox.setChecked(
            is_machine_frf_guides_enabled()
        )
        del frf_guides_blocker
        self.set_ml_model_path(get_ml_model_path())
        blocker = QtCore.QSignalBlocker(self.developer_mode_checkbox)
        self.developer_mode_checkbox.setChecked(is_developer_mode())
        del blocker

    def _refresh_weight_policy_values(self) -> None:
        policy = get_runtime_weight_policy()
        blockers = [
            QtCore.QSignalBlocker(widget)
            for widget in (
                self.weight_high_spin,
                self.weight_medium_spin,
                self.weight_low_spin,
                self.auto_cap_spin,
                self.auto_mass_ratio_spin,
                self.segment_mass_cap_spin,
                self.include_auto_checkbox,
                self.include_imported_checkbox,
            )
        ]
        self.weight_high_spin.setValue(float(policy.human_weights.get("high", 0.9)))
        self.weight_medium_spin.setValue(float(policy.human_weights.get("medium", 0.5)))
        self.weight_low_spin.setValue(float(policy.human_weights.get("low", 0.1)))
        self.auto_cap_spin.setValue(float(policy.auto_cap))
        self.auto_mass_ratio_spin.setValue(float(policy.max_auto_mass_ratio))
        self.segment_mass_cap_spin.setValue(float(policy.max_segment_mass or 0.0))
        self.include_auto_checkbox.setChecked(bool(policy.include_auto_only))
        self.include_imported_checkbox.setChecked(bool(policy.include_imported_as_human))
        del blockers

    def _choose_folder(self, *, title: str, start_dir: str) -> str | None:
        folder = QtWidgets.QFileDialog.getExistingDirectory(
            self,
            title,
            str(Path(start_dir or Path.home()).expanduser().resolve(strict=False)),
        )
        return folder or None

    def _choose_data_dir(self) -> None:
        folder = self._choose_folder(
            title="Choose Measurement Data Root",
            start_dir=self.data_dir_edit.text() or str(Path.home()),
        )
        if not folder:
            return
        self.data_dir_edit.setText(folder)
        self.workingDirectoryChangeRequested.emit(folder)

    def _choose_label_export_dir(self) -> None:
        folder = self._choose_folder(
            title="Choose Label Workspace",
            start_dir=self.label_export_dir_edit.text() or get_label_workspace_dir(),
        )
        if not folder:
            return
        path = set_label_workspace_dir(folder)
        self.label_export_dir_edit.setText(path)
        self.labelExportDirChanged.emit(path)
        self.statusMessage.emit(f"Label workspace set: {path}")

    def _choose_plot_export_dir(self) -> None:
        folder = self._choose_folder(
            title="Choose Plot Export Folder",
            start_dir=self.plot_export_dir_edit.text() or get_plot_export_dir(),
        )
        if not folder:
            return
        path = set_plot_export_dir(folder)
        self.plot_export_dir_edit.setText(path)
        self.statusMessage.emit(f"Plot export folder set: {path}")

    def _on_plot_export_ask_toggled(self, checked: bool) -> None:
        set_plot_export_ask_for_location(checked)
        self.statusMessage.emit(
            "Plot exports ask for their destination."
            if checked
            else f"Plot exports are written to {get_plot_export_dir()}."
        )

    def _choose_log_dir(self) -> None:
        folder = self._choose_folder(
            title="Choose Log Folder",
            start_dir=self.log_dir_edit.text() or get_default_log_dir(),
        )
        if not folder:
            return
        path = set_default_log_dir(folder)
        self.log_dir_edit.setText(path)
        self.logDirChanged.emit(path)
        self.statusMessage.emit(f"Log folder set for next restart: {path}")

    def _save_labeler_id(self) -> None:
        try:
            labeler_id = set_default_labeler_id(self.labeler_id_edit.text())
        except ValueError:
            QtWidgets.QMessageBox.warning(
                self,
                "Invalid Labeler ID",
                "Please enter a non-empty labeler ID.",
            )
            return
        self.labeler_id_edit.setText(labeler_id)
        self.labelerIdChanged.emit(labeler_id)
        self.statusMessage.emit(f"Labeler ID set: {labeler_id}")

    def _save_machine_metadata_defaults(self) -> None:
        sample_rate = set_machine_default_sample_rate_hz(self.default_sample_rate_spin.value())
        sensor_factor = set_machine_default_sensor_factor(self.default_sensor_factor_spin.value())
        self.default_sample_rate_spin.setValue(sample_rate or 0.0)
        self.default_sensor_factor_spin.setValue(sensor_factor)
        sample_rate_text = f"{sample_rate:g} Hz" if sample_rate is not None else "ask when unavailable"
        self.statusMessage.emit(
            f"Sample rate {sample_rate_text}. Encoder factor {sensor_factor:g}."
        )

    def _toggle_developer_mode(self, checked: bool) -> None:
        if checked:
            answer = QtWidgets.QMessageBox.warning(
                self,
                "Enable Developer Mode?",
                "Developer Mode enables advanced and potentially unsafe functionality:\n\n"
                "- Diagnostics and runtime details\n"
                "- Raw Label JSON inspection\n"
                "- Signal Pipeline analysis tools\n"
                "- ML model training, analysis, and approval tools\n"
                "- Loading unapproved ML pickle files\n"
                "- Bypassing ML runtime-version compatibility checks with warnings\n\n"
                "Pickle files can execute code when loaded. Only select model files "
                "from a source you trust.\n\n"
                "Developer Mode does not automatically enable ML prelabeling or "
                "overwrite saved labels.\n\n"
                "Enable Developer Mode?",
                QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.Cancel,
                QtWidgets.QMessageBox.Cancel,
            )
            if answer != QtWidgets.QMessageBox.Yes:
                blocker = QtCore.QSignalBlocker(self.developer_mode_checkbox)
                self.developer_mode_checkbox.setChecked(False)
                del blocker
                self.statusMessage.emit("Developer mode activation canceled.")
                return
        enabled = set_developer_mode(bool(checked))
        self.developerModeChanged.emit(enabled)
        self.statusMessage.emit("Developer mode enabled." if enabled else "Developer mode disabled.")

    def _save_selection_mode_on_file_open(self, _index: int) -> None:
        mode = set_selection_mode_on_file_open(
            self.selection_mode_on_file_open_combo.currentData()
        )
        display = {
            "batch": "Batch Mode",
            "free": "Free Mode",
            "keep": "Keep Current Selection Mode",
        }.get(mode, "Batch Mode")
        self.statusMessage.emit(f"Selection mode on file open: {display}.")

    def _save_active_label_track_on_file_open(self, _index: int) -> None:
        track = set_active_label_track_on_file_open(
            self.active_label_track_on_file_open_combo.currentData()
        )
        display = {
            "stability": "Stability",
            "engagement": "Process",
            "keep": "Keep Current Label Track",
        }.get(track, "Stability")
        self.statusMessage.emit(f"Active label track on file open: {display}.")

    def _toggle_auto_entry_exit_transition(self, checked: bool) -> None:
        enabled = set_auto_entry_exit_transition_enabled(bool(checked))
        self.statusMessage.emit(
            "Entry/Exit transition auto-fill enabled."
            if enabled
            else "Entry/Exit transition auto-fill disabled."
        )

    def _toggle_stability_air_cut_to_unknown_cutting(self, checked: bool) -> None:
        enabled = set_stability_air_cut_to_unknown_cutting_enabled(bool(checked))
        self.statusMessage.emit(
            "Stability labels may convert Air Cut to Unknown Cutting."
            if enabled
            else "Stability labels skip Air Cut process regions."
        )

    def _toggle_auto_fill_unknown_engagement_on_save(self, checked: bool) -> None:
        enabled = set_auto_fill_unknown_engagement_on_save_enabled(bool(checked))
        self.statusMessage.emit(
            "Remaining unknown process save-fill enabled."
            if enabled
            else "Remaining unknown process save-fill disabled."
        )

    def _toggle_show_valid_files_only(self, checked: bool) -> None:
        enabled = set_show_valid_files_only_enabled(bool(checked))
        self.showValidFilesOnlyChanged.emit(enabled)
        self.statusMessage.emit(
            "Too-short files hidden from the Files page."
            if enabled
            else "Too-short files visible on the Files page."
        )

    def _toggle_free_mode_click_boundary(self, checked: bool) -> None:
        enabled = set_free_mode_click_boundary_enabled(bool(checked))
        self.freeModeClickBoundaryChanged.emit(enabled)
        self.statusMessage.emit(
            "Free Mode boundary-first click enabled."
            if enabled
            else "Free Mode one-revolution click enabled."
        )

    def _save_free_mode_snap_action(self, _index: int) -> None:
        action = set_free_mode_snap_action(self.free_mode_snap_action_combo.currentData())
        display = {
            "nearest_boundary": "Nearest Label Boundary",
            "select_label_section": "Select Current Label Section",
        }.get(action, "Nearest Label Boundary")
        self.statusMessage.emit(f"Free Mode snap action: {display}.")

    def _toggle_spectrogram_selection_overlay(self, checked: bool) -> None:
        enabled = set_spectrogram_selection_overlay_enabled(bool(checked))
        self.spectrogramSelectionOverlayChanged.emit(enabled)
        self.statusMessage.emit(
            "Spectrogram selection overlay enabled."
            if enabled
            else "Spectrogram selection overlay disabled."
        )

    def _toggle_extension_setting(
        self,
        extension_id: str,
        setting_key: str,
        checked: bool,
    ) -> None:
        value = bool(
            set_extension_setting(extension_id, setting_key, bool(checked))
        )
        self.extensionSettingChanged.emit(extension_id, setting_key, value)
        self.statusMessage.emit(
            f"Extension setting saved: {extension_id}.{setting_key}={value}."
        )

    def _toggle_dashboard_plot_visibility(self, plot_key: str, checked: bool) -> None:
        visibility = {
            key: checkbox.isChecked()
            for key, checkbox in self.dashboard_plot_visibility_checkboxes.items()
        }
        visibility[str(plot_key or "").lower()] = bool(checked)
        normalized = set_dashboard_plot_visibility(visibility)
        self.dashboardPlotVisibilityChanged.emit(normalized)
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

    def _toggle_spectrogram_overview_sync(self, checked: bool) -> None:
        enabled = set_dashboard_spectrogram_overview_sync_enabled(bool(checked))
        self.spectrogramOverviewSyncChanged.emit(enabled)
        self.statusMessage.emit(
            "Spectrogram overview sync enabled."
            if enabled
            else "Spectrogram overview sync disabled."
        )

    def _toggle_plot_legend_selection_persistence(self, checked: bool) -> None:
        enabled = set_plot_legend_selection_persistence_enabled(bool(checked))
        self.plotLegendSelectionPersistenceChanged.emit(enabled)
        self.statusMessage.emit(
            "Plot legend selections will be remembered between sessions."
            if enabled
            else "Plot legend selections will only be kept for the current session."
        )

    def _reset_plot_legend_selections(self) -> None:
        reset_plot_legend_selections()
        self.plotLegendSelectionsReset.emit()
        self.statusMessage.emit("Plot legend selections reset to defaults.")

    def set_dashboard_plot_visibility_values(self, visibility: dict) -> None:
        if not isinstance(visibility, dict):
            return
        for plot_key, checkbox in self.dashboard_plot_visibility_checkboxes.items():
            blocker = QtCore.QSignalBlocker(checkbox)
            checkbox.setChecked(bool(visibility.get(plot_key, False)))
            del blocker

    def _toggle_machine_frf_guides(self, checked: bool) -> None:
        enabled = set_machine_frf_guides_enabled(bool(checked))
        self.machineFrfGuidesVisibilityChanged.emit(enabled)
        self.statusMessage.emit(
            "Machine FRF guide lines enabled."
            if enabled
            else "Machine FRF guide lines disabled."
        )

    def _save_analysis_default_plots(self) -> None:
        keys = [
            str(combo.currentData() or "none")
            for combo in self.analysis_default_plot_combos
        ]
        normalized = set_analysis_default_plots(keys)
        self.analysisDefaultPlotsChanged.emit(normalized)
        self.statusMessage.emit("Analysis startup plots saved.")

    def _toggle_metric_timeline_background_load(self, checked: bool) -> None:
        enabled = set_metric_timeline_background_load_enabled(bool(checked))
        self.metricTimelineBackgroundLoadChanged.emit(enabled)
        self.statusMessage.emit(
            "Metric timeline background loading enabled."
            if enabled
            else "Metric timeline background loading disabled."
        )

    def _format_model_candidate_text(self, model_path: str, *, custom: bool = False) -> str:
        candidate = describe_model_path(model_path)
        prefix = "Custom: " if custom else ""
        return f"{prefix}{candidate.name} (created: {candidate.created_text})"

    def _refresh_ml_model_combo(self) -> None:
        model_path = Path(self._ml_model_path or get_ml_model_path()).expanduser().resolve(strict=False)
        normalized_path = str(model_path)
        candidates = list_available_model_candidates()

        blocker = QtCore.QSignalBlocker(self.ml_model_combo)
        self.ml_model_combo.clear()
        selected_index = -1

        for index, candidate in enumerate(candidates):
            candidate_path = str(Path(candidate.path).expanduser().resolve(strict=False))
            self.ml_model_combo.addItem(
                f"{candidate.name} (created: {candidate.created_text})",
                candidate_path,
            )
            self.ml_model_combo.setItemData(index, candidate_path, QtCore.Qt.ToolTipRole)
            if candidate_path == normalized_path:
                selected_index = index

        if selected_index < 0 and model_path.is_file():
            selected_index = self.ml_model_combo.count()
            self.ml_model_combo.addItem(
                self._format_model_candidate_text(normalized_path, custom=True),
                normalized_path,
            )
            self.ml_model_combo.setItemData(selected_index, normalized_path, QtCore.Qt.ToolTipRole)
        elif selected_index < 0:
            self.ml_model_combo.insertItem(0, "No model selected")
            self.ml_model_combo.model().item(0).setEnabled(False)
            selected_index = 0

        custom_option_index = self.ml_model_combo.count()
        self.ml_model_combo.addItem("Choose path manually", self._CUSTOM_MODEL_PATH_SENTINEL)
        self.ml_model_combo.setItemData(
            custom_option_index,
            "Choose a compatible ML model (.pkl).",
            QtCore.Qt.ToolTipRole,
        )

        self.ml_model_combo.setCurrentIndex(selected_index)
        del blocker
        self._update_ml_model_tooltip()

    def _update_ml_model_tooltip(self) -> None:
        model_path = self.ml_model_combo.currentData()
        tooltip = f"Active ML model:\n{model_path}" if model_path else "Choose an active ML model."
        self.ml_model_combo.setToolTip(tooltip)

    def set_ml_model_path(self, model_path: str) -> None:
        self._ml_model_path = str(Path(model_path or get_ml_model_path()).expanduser().resolve(strict=False))
        self._refresh_ml_model_combo()

    def _on_ml_model_changed(self, _index: int) -> None:
        selection = self.ml_model_combo.currentData()
        if selection is None:
            return

        if selection == self._CUSTOM_MODEL_PATH_SENTINEL:
            start_dir = str(Path(self._ml_model_path).parent) if self._ml_model_path else get_models_dir()
            selected_path, _filter = QtWidgets.QFileDialog.getOpenFileName(
                self,
                "Choose ML Model",
                start_dir,
                "Pickle models (*.pkl);;All Files (*)",
            )
            if not selected_path:
                self.set_ml_model_path(self._ml_model_path or get_ml_model_path())
                return
            normalized_path = str(Path(selected_path).expanduser().resolve(strict=False))
        else:
            normalized_path = str(Path(str(selection)).expanduser().resolve(strict=False))

        if normalized_path == self._ml_model_path:
            self._refresh_ml_model_combo()
            return

        self._ml_model_path = normalized_path
        self._refresh_ml_model_combo()
        self.mlModelPathChangeRequested.emit(normalized_path)

    def _save_weight_policy(self) -> None:
        max_segment_mass = float(self.segment_mass_cap_spin.value())
        policy = set_runtime_weight_policy(
            WeightPolicy(
                human_weights={
                    "high": float(self.weight_high_spin.value()),
                    "medium": float(self.weight_medium_spin.value()),
                    "low": float(self.weight_low_spin.value()),
                },
                auto_cap=float(self.auto_cap_spin.value()),
                max_auto_mass_ratio=float(self.auto_mass_ratio_spin.value()),
                include_auto_only=bool(self.include_auto_checkbox.isChecked()),
                include_imported_as_human=bool(self.include_imported_checkbox.isChecked()),
                max_segment_mass=max_segment_mass if max_segment_mass > 0 else None,
            )
        )
        self._refresh_weight_policy_values()
        self.weightPolicyChanged.emit(policy.to_dict())
        self.statusMessage.emit("Training weight policy saved.")

    def _open_current_log(self) -> None:
        latest_log = get_latest_log_path()
        if latest_log is None or not Path(latest_log).exists():
            QtWidgets.QMessageBox.information(
                self,
                "Log File Not Found",
                "The current log file does not exist yet.",
            )
            return
        QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(latest_log)))

    def _open_folder(self, path_text: str) -> None:
        path = Path(str(path_text or "")).expanduser()
        if path.suffix and not path.is_dir():
            path = path.parent
        try:
            path.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            QtWidgets.QMessageBox.warning(
                self,
                "Folder Not Available",
                f"The folder could not be created:\n{path}\n\n{exc}",
            )
            return
        QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(path.resolve(strict=False))))
