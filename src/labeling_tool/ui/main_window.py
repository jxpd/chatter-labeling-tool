# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Main window for the native Qt/PyQtGraph UI."""

from __future__ import annotations

import logging
import os
from pathlib import Path

from PySide6 import QtCore, QtGui, QtWidgets

from labeling_tool.core.data_utils import parse_metadata_from_filename
from labeling_tool.io.csv_import import (
    CsvImportError,
    has_usable_saved_csv_import_profile,
    save_csv_import_profile_for_machine,
)
from labeling_tool.io.label_io import get_label_export_dir
from labeling_tool.ml.model_registry import (
    get_ml_model_path,
    get_ml_model_paths_by_machine,
    resolve_model_path_for_machine,
    set_ml_model_path,
    set_ml_model_path_for_machine,
)
from labeling_tool.runtime_config import (
    ensure_dataset_manifest,
    get_active_project_key,
    get_default_labeler_id,
    get_dataset_root_validation_error,
    get_label_workspace_dir,
    is_auto_fill_unknown_engagement_on_save_enabled,
    is_developer_mode,
    is_metric_timeline_background_load_enabled,
    set_active_project_key,
    set_default_labeler_id,
    set_default_label_export_dir,
    set_label_workspace_dir,
    set_runtime_value,
)
from labeling_tool.services.file_scan_service import (
    build_scan_entry,
    get_scan_cache_entry,
    is_scan_entry_too_short,
    load_scan_cache,
    save_scan_cache,
    set_scan_cache_entry,
)
from labeling_tool.services.labeling_logic import (
    DETECTION_MODE_ML,
    get_detection_mode,
    get_detection_mode_display_name,
    get_detection_mode_live_source_id,
    set_detection_mode,
)
from labeling_tool.services.machine_identity import (
    machine_scope_lookup_keys,
    machine_slug,
    normalize_machine_scope,
    project_reference_from_metadata,
    project_machine_scope,
)
from labeling_tool.services.ml_workbench_service import (
    describe_machine_scope_mismatch,
    ensure_model_activatable,
)
from labeling_tool.services.project_label_workspace import (
    ProjectLabelWorkspaceError,
    ensure_project_label_directory,
    migrate_flat_project_annotations,
)
from labeling_tool.services.project_machine_config import (
    ensure_project_machine_config,
)
from labeling_tool.services.project_service import (
    ProjectInfo,
    ProjectOperationResult,
    archive_project,
    create_project_directory,
    filter_files_for_project,
    project_display_name,
    scan_projects,
)
from labeling_tool.ui.document_loader import (
    MeasurementMetadataConfirmationRequired,
    allows_incomplete_label_save,
    apply_unknown_engagement_save_fill,
    discover_measurement_files,
    preflight_measurement_load_warning,
    save_measurement_document,
    summarize_unreviewed_auto_labels,
    summarize_unknown_engagement_save_fill,
)
from labeling_tool.ui.label_display import label_boundary_confidence_kind
from labeling_tool.ui.background_tasks import (
    get_background_task_manager,
)
from labeling_tool.ui.dialogs.background_shutdown_dialog import (
    wait_for_background_tasks_on_exit,
)
from labeling_tool.ui.dialogs.baseline_calibration_dialog import (
    run_baseline_calibration_dialog,
)
from labeling_tool.ui.dialogs.project_rename_dialog import (
    ProjectRenameCanceled,
    run_project_rename_dialog,
)
from labeling_tool.io.label_errors import (
    LabelLoadError,
    LabelLoadStatus,
)
from labeling_tool.io.label_recovery import (
    LabelRecoveryAction,
    quarantine_label_file,
    restore_label_backup,
)
from labeling_tool.ui.dialogs.label_recovery_dialog import (
    run_label_recovery_dialog,
)
from labeling_tool.ui.dialogs.csv_import_mapping_dialog import (
    run_csv_import_mapping_dialog,
)
from labeling_tool.ui.dialogs.measurement_load_dialog import (
    MeasurementLoadCanceled,
    run_measurement_load_dialog,
)
from labeling_tool.ui.dialogs.measurement_metadata_dialog import (
    request_temporary_measurement_metadata,
)
from labeling_tool.ui.dialogs.segment_statistics_dialog import (
    SegmentStatisticsView,
    close_segment_statistics_dialog,
    refresh_segment_statistics_dialog,
    show_segment_statistics_dialog,
)
from labeling_tool.ui.pages.analysis_page import AnalysisPage
from labeling_tool.ui.pages.comparison_page import ComparisonPage
from labeling_tool.ui.pages.dashboard_page import DashboardPage
from labeling_tool.ui.pages.files_page import (
    FILE_SET_ALL,
    FILE_SET_REFERENCES,
    FILE_SET_SIMILAR,
    FILE_SET_SIMILAR_LABELED,
    FilesPage,
    FilesStatisticsView,
)
from labeling_tool.ui.pages.help_page import HelpPage
from labeling_tool.ui.pages.info_page import InfoPage
from labeling_tool.ui.pages.media_page import MediaPage
from labeling_tool.ui.pages.metric_timeline_page import MetricTimelinePage
from labeling_tool.ui.pages.projects_page import ProjectsPage
from labeling_tool.ui.pages.diagnostics_page import DiagnosticsPage
from labeling_tool.ui.pages.label_json_page import LabelJsonPage
from labeling_tool.ui.pages.ml_page import MlPage
from labeling_tool.ui.pages.settings_page import SettingsPage
from labeling_tool.ui.performance import (
    UiOperationTimer,
    format_elapsed_ms,
)
from labeling_tool.ui.styles import warning_label_stylesheet
from labeling_tool.ui.widgets import (
    ComparisonStatisticsView,
    OrbitWidget,
    TrackingPlotWidget,
)

logger = logging.getLogger(__name__)

APPLICATION_TITLE = "Labeling Tool"


def _format_main_window_title(
    *,
    project_name: str,
    file_count: int,
    file_index: int | None = None,
    file_name: str | None = None,
    dirty: bool = False,
) -> str:
    project_context = str(project_name or "No Project")
    if file_name is not None and file_index is not None:
        file_context = f"{int(file_index) + 1}/{int(file_count)}"
        dirty_marker = "*" if dirty else ""
        return f"{APPLICATION_TITLE} — {project_context} · {file_context} — {file_name}{dirty_marker}"
    if file_count:
        return f"{APPLICATION_TITLE} — {project_context} · {int(file_count)} files"
    return f"{APPLICATION_TITLE} — {project_context}"


class _ShrinkableSplitterPane(QtWidgets.QWidget):
    def minimumSizeHint(self):  # noqa: N802
        return QtCore.QSize(0, 0)


class _FloatingEditPageWindow(QtWidgets.QMainWindow):
    """Top-level holder for a second instance of an edit page.

    Qt widgets cannot be displayed in two places at once, so the main tab page
    is never re-parented into a separate window.  Instead, this window owns a
    fresh page instance that is wired to the same document object and the same
    selection synchronization bus as the tab pages.  Closing the window hides it
    instead of deleting it; this preserves page-local caches such as computed
    metric timelines and avoids destroying worker-thread parents while a
    background refresh is winding down.
    """

    closed = QtCore.Signal(str)

    def __init__(self, key: str, title: str, page: QtWidgets.QWidget, parent=None):
        super().__init__(parent, QtCore.Qt.Window)
        self.key = str(key)
        self.page = page
        self._edit_shortcuts: list[QtGui.QShortcut] = []
        self.setWindowTitle(title)
        self.setCentralWidget(page)
        self.resize(1500, 950)
        self.setAttribute(QtCore.Qt.WA_DeleteOnClose, False)
        self._install_edit_shortcuts()

    def _install_edit_shortcuts(self) -> None:
        """Keep document-wide undo/redo available in the floating window."""

        bindings = (
            (("Ctrl+Z", "Meta+Z"), self.page.undo),
            (("Ctrl+Shift+Z", "Meta+Shift+Z", "Ctrl+Y", "Meta+Y"), self.page.redo),
        )
        for sequences, callback in bindings:
            for sequence in sequences:
                shortcut = QtGui.QShortcut(QtGui.QKeySequence(sequence), self)
                shortcut.setContext(QtCore.Qt.WindowShortcut)
                shortcut.activated.connect(callback)
                self._edit_shortcuts.append(shortcut)

    def closeEvent(self, event) -> None:  # noqa: N802
        self.hide()
        self.closed.emit(self.key)
        event.ignore()


class PyQtLabelingMainWindow(QtWidgets.QMainWindow):
    def __init__(self, data_dir: str, parent=None):
        super().__init__(parent)
        self.data_dir = data_dir
        ensure_dataset_manifest(self.data_dir)
        self.all_file_list = discover_measurement_files(data_dir)
        self.projects: list[ProjectInfo] = scan_projects(
            self.data_dir,
            file_paths=self.all_file_list,
        )
        self.active_project_key = self._validated_active_project_key(get_active_project_key())
        self.file_list = self._files_for_active_project()
        self.file_index = 0
        self.document = None
        self._selection_syncing = False
        self._window_shortcuts: list[QtGui.QShortcut] = []
        self._floating_edit_windows: dict[str, _FloatingEditPageWindow] = {}
        self._temporary_measurement_metadata: dict[str, dict[str, float | int]] = {}
        self.signal_pipeline_page: QtWidgets.QWidget | None = None
        self._tab_change_guard = False
        self._last_current_tab_widget: QtWidgets.QWidget | None = None

        self._metadata_cache = {}
        self._machine_cache = {}
        self._label_stats_cache = {}
        self.label_workspace_dir = set_label_workspace_dir(
            get_label_workspace_dir()
        )
        self.export_dir = get_label_export_dir()
        self._apply_active_project_label_context()
        self.cache_file = os.path.join(self.export_dir, "scan_cache.json")
        self.file_status_cache = load_scan_cache(self.cache_file)
        logger.info(
            "Main window initializing data_dir=%s export_dir=%s files=%s cache_file=%s",
            self.data_dir,
            self.export_dir,
            len(self.file_list),
            self.cache_file,
        )

        self._build_ui()
        self._install_window_shortcuts()
        self._connect_signals()
        self._initialize_startup_state()

        if not self.all_file_list:
            QtWidgets.QMessageBox.warning(
                self,
                "No Files",
                f"No supported measurement files were found in the measurement data root:\n{data_dir}",
            )

    def _validated_active_project_key(self, project_key: str | None) -> str | None:
        """Return the project key only when it exists in the current data root."""

        if not project_key:
            return None
        available_keys = {project.key for project in self.projects}
        return str(project_key) if str(project_key) in available_keys else None

    def _files_for_active_project(self) -> list[str]:
        """Return the measurement file list scoped to the active project."""

        return filter_files_for_project(
            self.all_file_list,
            data_dir=self.data_dir,
            project_key=self.active_project_key,
        )

    def _active_project_display_name(self) -> str:
        return project_display_name(self.projects, self.active_project_key) or "No Project"

    def _project_info_by_key(self, project_key: str | None) -> ProjectInfo | None:
        for project in self.projects:
            if project.key == str(project_key or ""):
                return project
        return None

    def _project_label_directory(
        self,
        project: ProjectInfo,
        *,
        legacy_project_keys: tuple[str, ...] = (),
    ) -> str:
        """Create and return one project's UUID-addressed annotation directory."""

        config = ensure_project_machine_config(project.path)
        project_id = str(config["project_id"])
        conflicting_projects = [
            candidate.display_name
            for candidate in self.projects
            if candidate.key != project.key
            and candidate.project_id == project_id
        ]
        if conflicting_projects:
            names = ", ".join(sorted(conflicting_projects, key=str.casefold))
            raise ProjectLabelWorkspaceError(
                "Two measurement projects use the same project ID. "
                f"'{project.display_name}' conflicts with: {names}. "
                "Assign a new project ID to the copied project before opening it."
            )
        migration = migrate_flat_project_annotations(
            self.label_workspace_dir,
            project_id=project_id,
            project_name=project.display_name,
            project_key=project.key,
            legacy_project_keys=legacy_project_keys,
        )
        location = ensure_project_label_directory(
            self.label_workspace_dir,
            project_id=project_id,
            project_name=project.display_name,
            project_key=project.key,
        )
        if migration.annotation_count:
            logger.info(
                "Migrated legacy annotations project=%s project_id=%s count=%d backup=%s",
                project.key,
                project_id,
                migration.annotation_count,
                migration.backup_dir,
            )
        return str(location.annotations_dir)

    def _apply_active_project_label_context(
        self,
        *,
        legacy_project_keys: tuple[str, ...] = (),
    ) -> None:
        """Resolve the active project's annotation directory from its UUID."""

        project = self._project_info_by_key(self.active_project_key)
        if project is None:
            return
        annotation_dir = self._project_label_directory(
            project,
            legacy_project_keys=legacy_project_keys,
        )
        previous_export_value = str(getattr(self, "export_dir", "") or "")
        previous_export_dir = (
            os.path.abspath(previous_export_value) if previous_export_value else ""
        )
        next_export_dir = set_default_label_export_dir(annotation_dir)
        self.export_dir = next_export_dir
        if previous_export_dir != os.path.abspath(next_export_dir):
            if hasattr(self, "_label_stats_cache"):
                self._label_stats_cache.clear()
            if hasattr(self, "cache_file"):
                self.cache_file = os.path.join(self.export_dir, "scan_cache.json")
                self.file_status_cache = load_scan_cache(self.cache_file)

    def _show_start_projects(self) -> None:
        """Show the project overview inside the Start tab."""

        if not hasattr(self, "start_stack"):
            return
        self.start_stack.setCurrentWidget(self.projects_page)
        self.tabs.setCurrentWidget(self.start_page)
        self._update_start_navigation()

    def _show_start_files(self) -> None:
        """Show the active project's files inside the Start tab."""

        if not hasattr(self, "start_stack"):
            return
        if self.active_project_key is None:
            self._show_start_projects()
            return
        self.start_stack.setCurrentWidget(self.files_page)
        self.tabs.setCurrentWidget(self.start_page)
        self._update_start_navigation()

    def _update_start_navigation(self) -> None:
        """Refresh breadcrumb and back navigation for the Start tab."""

        if not hasattr(self, "start_stack"):
            return
        showing_files = self.start_stack.currentWidget() is self.files_page
        self.start_navigation_bar.setVisible(showing_files)
        if not showing_files:
            return
        project_name = self._active_project_display_name()
        self.start_breadcrumb_label.setText(f"Start / {project_name} / Files")
        self.start_breadcrumb_label.setToolTip(f"Active project: {project_name}")

    def _build_ui(self) -> None:
        self.setWindowTitle(APPLICATION_TITLE)
        self.resize(1800, 1100)

        self.projects_page = ProjectsPage()
        self.dashboard_page = DashboardPage()
        self.metric_timeline_page = MetricTimelinePage()
        self.analysis_page = AnalysisPage()
        self.comparison_page = ComparisonPage()
        self.files_page = FilesPage()
        self.media_page = MediaPage()
        self.info_page = InfoPage()
        self.settings_page = SettingsPage()
        self.help_page = HelpPage()
        self.diagnostics_page = DiagnosticsPage()
        self.label_json_page = LabelJsonPage()
        self.ml_page = MlPage()

        self.start_page = QtWidgets.QWidget()
        self.start_page.setObjectName("start_page")
        start_layout = QtWidgets.QVBoxLayout(self.start_page)
        start_layout.setContentsMargins(0, 0, 0, 0)
        start_layout.setSpacing(0)

        self.start_navigation_bar = QtWidgets.QFrame()
        self.start_navigation_bar.setObjectName("start_navigation_bar")
        self.start_navigation_bar.setFrameShape(QtWidgets.QFrame.NoFrame)
        start_navigation_layout = QtWidgets.QHBoxLayout(self.start_navigation_bar)
        start_navigation_layout.setContentsMargins(8, 6, 8, 6)
        start_navigation_layout.setSpacing(8)

        self.start_back_button = QtWidgets.QToolButton()
        self.start_back_button.setText("Projects")
        self.start_back_button.setIcon(self.style().standardIcon(QtWidgets.QStyle.SP_ArrowBack))
        self.start_back_button.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon)
        self.start_back_button.setToolTip("Back to project selection")
        self.start_back_button.clicked.connect(self._show_start_projects)
        start_navigation_layout.addWidget(self.start_back_button)

        self.start_breadcrumb_label = QtWidgets.QLabel()
        self.start_breadcrumb_label.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        self.start_breadcrumb_label.setStyleSheet("font-weight: 600;")
        start_navigation_layout.addWidget(self.start_breadcrumb_label)
        start_navigation_layout.addStretch(1)

        self.start_stack = QtWidgets.QStackedWidget()
        self.start_stack.addWidget(self.projects_page)
        self.start_stack.addWidget(self.files_page)
        self.start_stack.currentChanged.connect(self._on_start_stack_changed)
        start_layout.addWidget(self.start_navigation_bar)
        start_layout.addWidget(self.start_stack, stretch=1)
        self.start_navigation_bar.hide()

        self.tabs = QtWidgets.QTabWidget()
        self.tabs.setDocumentMode(True)
        self.tabs.setUsesScrollButtons(True)
        self.tabs.tabBar().setExpanding(False)
        self.tabs.setStyleSheet("QTabWidget::tab-bar { alignment: center; }")
        self.tabs.setMinimumWidth(0)
        self.tabs.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Expanding)
        self.tabs.addTab(self.start_page, "Start")
        self.tabs.addTab(self.dashboard_page, "Dashboard")
        self.tabs.addTab(self.metric_timeline_page, "Metrics")
        self.tabs.addTab(self.analysis_page, "Analysis")
        self.tabs.addTab(self.comparison_page, "Comparison")
        self.tabs.addTab(self.media_page, "Media")
        # The Signal Pipeline tab is developer-only; _sync_signal_pipeline_tab
        # inserts it (before Info) when developer mode is enabled.
        self.tabs.addTab(self.info_page, "Info")
        self.tabs.addTab(self.settings_page, "Settings")
        self.tabs.addTab(self.help_page, "Help")
        self._developer_tab_label = "Diagnostics"
        self._label_json_tab_label = "Label JSON"
        self._ml_tab_label = "ML"
        self._sync_developer_tab()
        self._sync_signal_pipeline_tab()
        self.tabs.tabBar().setContextMenuPolicy(QtCore.Qt.CustomContextMenu)
        self.tabs.tabBar().customContextMenuRequested.connect(self._show_tab_context_menu)
        self._last_current_tab_widget = self.tabs.currentWidget()

        self.tabs_container = _ShrinkableSplitterPane()
        self.tabs_container.setMinimumWidth(0)
        self.tabs_container.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Expanding)
        tabs_container_layout = QtWidgets.QVBoxLayout(self.tabs_container)
        tabs_container_layout.setContentsMargins(0, 0, 0, 0)
        tabs_container_layout.setSpacing(0)
        tabs_container_layout.addWidget(self.tabs)

        self.segment_stats_side_width = 420
        self.central_splitter = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        self.central_splitter.setChildrenCollapsible(False)
        self.central_splitter.setHandleWidth(10)
        self.central_splitter.addWidget(self.tabs_container)

        self.segment_stats_side_panel = QtWidgets.QFrame()
        self.segment_stats_side_panel.setObjectName("segment_stats_side_panel")
        self.segment_stats_side_panel.setFrameShape(QtWidgets.QFrame.StyledPanel)
        self.segment_stats_side_panel.setMinimumWidth(320)
        self.segment_stats_side_panel.setSizePolicy(
            QtWidgets.QSizePolicy.Preferred,
            QtWidgets.QSizePolicy.Expanding,
        )
        segment_stats_layout = QtWidgets.QVBoxLayout(self.segment_stats_side_panel)
        segment_stats_layout.setContentsMargins(8, 8, 8, 8)
        segment_stats_layout.setSpacing(6)

        segment_stats_header = QtWidgets.QHBoxLayout()
        self.segment_stats_title_label = QtWidgets.QLabel("Segment Statistics")
        self.segment_stats_title_label.setStyleSheet("font-weight: 600;")
        segment_stats_header.addWidget(self.segment_stats_title_label)
        segment_stats_header.addStretch(1)

        self.segment_stats_close_button = QtWidgets.QToolButton()
        self.segment_stats_close_button.setText("x")
        self.segment_stats_close_button.setAutoRaise(True)
        self.segment_stats_close_button.setToolTip("Hide statistics side panel")
        self.segment_stats_close_button.clicked.connect(self.hide_segment_statistics)
        segment_stats_header.addWidget(self.segment_stats_close_button)
        segment_stats_layout.addLayout(segment_stats_header)

        self.segment_stats_stack = QtWidgets.QStackedWidget(self.segment_stats_side_panel)
        self.segment_stats_view = SegmentStatisticsView(self.segment_stats_stack)
        self.segment_stats_view.setMinimumWidth(320)
        self.segment_stats_view.setSizePolicy(
            QtWidgets.QSizePolicy.Preferred,
            QtWidgets.QSizePolicy.Expanding,
        )
        self.segment_stats_view.segmentsSelected.connect(self._on_segment_sidebar_segments_selected)
        self.comparison_stats_view = ComparisonStatisticsView(self.segment_stats_stack)
        # Clicking a row in either inner table (per-source segments or
        # disagreement intervals) selects that sample range on the active
        # comparison page - same routing as the dashboard's segment table.
        self.comparison_stats_view.segmentRangeSelected.connect(
            self._on_segment_sidebar_segment_selected
        )
        self.files_stats_view = FilesStatisticsView(self.segment_stats_stack)
        self.segment_stats_stack.addWidget(self.segment_stats_view)
        self.segment_stats_stack.addWidget(self.comparison_stats_view)
        self.segment_stats_stack.addWidget(self.files_stats_view)
        segment_stats_layout.addWidget(self.segment_stats_stack, stretch=1)

        self.central_splitter.addWidget(self.segment_stats_side_panel)
        self.central_splitter.setStretchFactor(0, 1)
        self.central_splitter.setStretchFactor(1, 0)
        self.setCentralWidget(self.central_splitter)
        self.segment_stats_side_panel.hide()
        self.central_splitter.setSizes([1, 0])
        self.central_splitter.splitterMoved.connect(self._on_central_splitter_moved)

        toolbar = self.addToolBar("Main")
        toolbar.setMovable(False)

        self.action_prev = QtGui.QAction("Previous File", self)
        self.action_prev.triggered.connect(lambda: self._load_visible_relative_file(-1))
        toolbar.addAction(self.action_prev)

        self.action_next = QtGui.QAction("Next File", self)
        self.action_next.triggered.connect(lambda: self._load_visible_relative_file(1))
        toolbar.addAction(self.action_next)

        toolbar.addSeparator()

        self.file_set_button = QtWidgets.QToolButton()
        self.file_set_button.setText("File Set: All")
        self.file_set_button.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon)
        self.file_set_button.setPopupMode(
            QtWidgets.QToolButton.ToolButtonPopupMode.InstantPopup
        )
        self.file_set_button.setToolTip(
            "Choose which Files-page subset Previous File, Next File, and Save + Next traverse."
        )
        self.file_set_menu = QtWidgets.QMenu(self.file_set_button)
        self.file_set_action_group = QtGui.QActionGroup(self.file_set_menu)
        self.file_set_action_group.setExclusive(True)
        self.file_set_actions: dict[str, QtGui.QAction] = {}
        for mode, text in (
            (FILE_SET_ALL, "All Files Shown on Files Page"),
            (FILE_SET_SIMILAR, "Similar to…"),
            (FILE_SET_SIMILAR_LABELED, "Similar (labeled) to…"),
            (FILE_SET_REFERENCES, "Reference Files"),
        ):
            action = self.file_set_menu.addAction(text)
            action.setCheckable(True)
            action.triggered.connect(
                lambda _checked=False, selected_mode=mode: self._set_toolbar_file_set_mode(
                    selected_mode
                )
            )
            self.file_set_action_group.addAction(action)
            self.file_set_actions[mode] = action
        self.file_set_button.setMenu(self.file_set_menu)
        toolbar.addWidget(self.file_set_button)

        toolbar.addSeparator()
        self.labeler_id_button = QtWidgets.QPushButton()
        self.labeler_id_button.clicked.connect(self._change_labeler_id)
        toolbar.addWidget(self.labeler_id_button)
        self._update_labeler_id_button()

        self.detail_plots_leading_separator = toolbar.addSeparator()
        self.detail_plots_state_label = QtWidgets.QLabel("Detail plots paused")
        self.detail_plots_state_label.setStyleSheet(
            warning_label_stylesheet(highlight=True, bold=True, padding_px=4)
        )
        self.detail_plots_state_label.setToolTip(
            "Detail plots were not refreshed automatically for the current large selection."
        )
        self.detail_plots_state_action = toolbar.addWidget(self.detail_plots_state_label)

        self.load_detail_plots_button = QtWidgets.QPushButton("Load Detail Plots")
        self.load_detail_plots_button.setToolTip(
            "Manually refresh paused detail plots for the current selection."
        )
        self.load_detail_plots_button.clicked.connect(
            self.dashboard_page.load_deferred_detail_plots
        )
        self.detail_plots_button_action = toolbar.addWidget(self.load_detail_plots_button)
        self.detail_plots_trailing_separator = toolbar.addSeparator()
        self._set_detail_plot_toolbar_visible(False)

        spacer = QtWidgets.QWidget()
        spacer.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Preferred)
        toolbar.addWidget(spacer)

        self.action_redo = QtGui.QAction("Redo", self)
        self.action_redo.triggered.connect(self._trigger_redo)
        toolbar.addAction(self.action_redo)

        self.action_undo = QtGui.QAction("Undo", self)
        self.action_undo.triggered.connect(self._trigger_undo)
        toolbar.addAction(self.action_undo)

        self.action_save = QtGui.QAction("Save", self)
        self.action_save.triggered.connect(self._save_current_document)
        toolbar.addAction(self.action_save)

        self.action_save_next = QtGui.QAction("Save + Next", self)
        self.action_save_next.triggered.connect(self._save_and_advance)
        toolbar.addAction(self.action_save_next)

        self.selection_interval_status_label = QtWidgets.QLabel("")
        self.selection_interval_status_label.setObjectName("selection_interval_status_label")
        self.selection_interval_status_label.setAlignment(
            QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter
        )
        self.selection_interval_status_label.setMinimumWidth(140)
        self.selection_interval_status_label.setToolTip(
            "Duration of the currently selected interval."
        )
        self.statusBar().addPermanentWidget(self.selection_interval_status_label)
        self.statusBar().showMessage("Ready.")
        self._update_toolbar_state()

    def _initialize_startup_state(self) -> None:
        self.projects_page.set_context(
            projects=self.projects,
            active_project_key=self.active_project_key,
            data_dir=self.data_dir,
        )
        self.files_page.set_context(
            file_list=self.file_list,
            current_index=self.file_index,
            metadata_cache=self._metadata_cache,
            machine_cache=self._machine_cache,
            label_stats_cache=self._label_stats_cache,
            file_status_cache=self.file_status_cache,
            export_dir=self.export_dir,
            data_dir=self.data_dir,
        )
        self.settings_page.set_context(
            data_dir=self.data_dir,
            label_export_dir=self.label_workspace_dir,
        )
        self._refresh_developer_pages()
        self._sync_project_tab_state()
        if self.active_project_key:
            self._show_start_files()
        else:
            self._show_start_projects()
        if self.file_list:
            self.statusBar().showMessage(
                f"Project selected: {self._active_project_display_name()}. "
                "Choose a file."
            )
        elif self.active_project_key:
            self.statusBar().showMessage(
                f"Project selected: {self._active_project_display_name()} (no files)."
            )
        elif self.projects:
            self.statusBar().showMessage("Select a project to start labeling.")
        else:
            self.statusBar().showMessage("No projects found.")
        self._update_window_title()
        self._update_toolbar_state()

    def _project_scoped_pages(self) -> tuple[QtWidgets.QWidget, ...]:
        """Return tabs that require an active project context."""

        pages = [
            self.dashboard_page,
            self.metric_timeline_page,
            self.analysis_page,
            self.comparison_page,
            self.files_page,
            self.media_page,
            self.info_page,
        ]
        if self.signal_pipeline_page is not None:
            pages.append(self.signal_pipeline_page)
        return tuple(pages)

    def _sync_project_tab_state(self) -> None:
        """Enable measurement tabs only after a project has been selected."""

        enabled = self.active_project_key is not None
        for page in self._project_scoped_pages():
            index = self.tabs.indexOf(page)
            if index >= 0:
                self.tabs.setTabEnabled(index, enabled)
        if not enabled and self.start_stack.currentWidget() is self.files_page:
            self._show_start_projects()
        elif not enabled and self.tabs.currentWidget() in self._project_scoped_pages():
            self._show_start_projects()
        else:
            self._update_start_navigation()

    def _refresh_diagnostics_page(self) -> None:
        if not hasattr(self, "diagnostics_page"):
            return
        project = self._project_info_by_key(self.active_project_key)
        self.diagnostics_page.set_context(
            data_dir=self.data_dir,
            label_workspace_dir=self.label_workspace_dir,
            project=project,
            export_dir=self.export_dir if project else None,
            file_list=self.file_list,
            current_index=self.file_index,
            document=self.document,
            cache_file=self.cache_file if project else None,
            file_status_cache=self.file_status_cache,
        )

    def _refresh_label_json_page(self) -> None:
        if not hasattr(self, "label_json_page"):
            return
        self.label_json_page.set_context(
            document=self.document,
            data_dir=self.data_dir,
            export_dir=self.export_dir,
        )

    def _refresh_developer_pages(self) -> None:
        if self.tabs.currentWidget() is self.diagnostics_page:
            self._refresh_diagnostics_page()
        self._refresh_label_json_page()
        self.ml_page.set_context(
            document=self.document,
            data_dir=self.data_dir,
            labels_dir=self.export_dir,
        )

    def _developer_tab_index(self) -> int:
        return self.tabs.indexOf(self.diagnostics_page)

    def _label_json_tab_index(self) -> int:
        return self.tabs.indexOf(self.label_json_page)

    def _ml_tab_index(self) -> int:
        return self.tabs.indexOf(self.ml_page)

    def _sync_developer_tab(self) -> None:
        if is_developer_mode():
            diagnostics_index = self._developer_tab_index()
            if diagnostics_index < 0:
                self.tabs.addTab(self.diagnostics_page, self._developer_tab_label)
                diagnostics_index = self._developer_tab_index()

            ordered_pages = (
                (self.label_json_page, self._label_json_tab_label),
                (self.ml_page, self._ml_tab_label),
            )
            for offset, (page, label) in enumerate(ordered_pages, start=1):
                target_index = diagnostics_index + offset
                current_index = self.tabs.indexOf(page)
                if current_index == target_index:
                    continue
                if current_index >= 0:
                    self.tabs.removeTab(current_index)
                self.tabs.insertTab(target_index, page, label)
            self._refresh_developer_pages()
            return

        developer_pages = (
            self.diagnostics_page,
            self.label_json_page,
            self.ml_page,
        )
        if self.tabs.currentWidget() in developer_pages:
            self.tabs.setCurrentWidget(self.settings_page)
        for page in developer_pages:
            index = self.tabs.indexOf(page)
            if index >= 0:
                self.tabs.removeTab(index)

    def _sync_signal_pipeline_tab(self) -> None:
        """Show the developer-only Signal Pipeline tab (before Info) when enabled."""
        if is_developer_mode():
            page = self._ensure_signal_pipeline_page()
            index = self.tabs.indexOf(page)
            if index < 0:
                insert_at = self.tabs.indexOf(self.info_page)
                if insert_at < 0:
                    insert_at = self.tabs.count()
                self.tabs.insertTab(insert_at, page, "Signal Pipeline")
            self._sync_project_tab_state()
            return

        page = self.signal_pipeline_page
        if page is None:
            return
        index = self.tabs.indexOf(page)
        if index >= 0:
            if self.tabs.currentWidget() is page:
                fallback = self.analysis_page if self.active_project_key else self.settings_page
                self.tabs.setCurrentWidget(fallback)
            self.tabs.removeTab(index)
        page.set_document(None)
        page.deleteLater()
        self.signal_pipeline_page = None
        self._sync_project_tab_state()

    def _ensure_signal_pipeline_page(self) -> QtWidgets.QWidget:
        """Create the developer-only Signal Pipeline page on first use."""

        if self.signal_pipeline_page is None:
            from labeling_tool.ui.pages.signal_pipeline_page import (
                SignalPipelinePage,
            )

            page = SignalPipelinePage()
            page.statusMessage.connect(self.statusBar().showMessage)
            page.selectionChanged.connect(
                lambda start, end: self._sync_selection("signal_pipeline", (start, end))
            )
            if self.document is not None:
                page.set_document(self.document)
            self.signal_pipeline_page = page
        return self.signal_pipeline_page

    def _change_auto_label_mode(self, mode: str) -> None:
        previous_mode = get_detection_mode()
        next_mode = set_detection_mode(mode)
        self.files_page.set_auto_label_mode(next_mode)

        if next_mode == previous_mode:
            self.statusBar().showMessage(
                f"Auto prelabeling unchanged: {get_detection_mode_display_name(next_mode)}"
            )
            return

        previous_live_source_id = get_detection_mode_live_source_id(previous_mode)
        reloaded_current_proposal = False

        if self.document is not None:
            current_origin = dict(getattr(self.document, "current_label_origin", {}) or {})
            is_live_proposal_origin = (
                str(current_origin.get("storage_kind", "") or "") == "live"
                and str(current_origin.get("role", "") or "") == "proposal"
                and str(current_origin.get("source_id", "") or "") == str(previous_live_source_id or "")
            )
            is_manual_empty_origin = (
                str(current_origin.get("storage_kind", "") or "") == "workspace"
                and str(current_origin.get("source_id", "") or "") == "workspace:manual_empty"
            )
            should_reload_current_proposal = (
                not self.document.dirty
                and not bool(current_origin.get("loaded_from_saved_labels"))
                and (is_live_proposal_origin or is_manual_empty_origin)
            )

            if should_reload_current_proposal:
                file_path = self.document.file_path
                preserve_selection = self.dashboard_page.get_selection()
                try:
                    document = self._load_document_with_feedback(
                        file_path,
                        action_label="Updating live proposal",
                    )
                except MeasurementLoadCanceled:
                    self.statusBar().showMessage("Auto prelabeling update canceled.")
                    return
                except Exception as exc:
                    QtWidgets.QMessageBox.warning(
                        self,
                        "Auto prelabeling could not be updated",
                        f"{os.path.basename(file_path)}\n\n{exc}",
                    )
                else:
                    self._apply_document(document, preserve_selection=preserve_selection)
                    if (document.load_warning or {}).get("kind") == "ml_model_unavailable":
                        self._show_document_load_warning(document)
                        return
                    reloaded_current_proposal = True
            else:
                self.comparison_page.reload_available_sources()
                self._refresh_label_views()
        else:
            self.files_page.refresh()

        message = f"Auto Prelabeling: {get_detection_mode_display_name(next_mode)}"
        if reloaded_current_proposal:
            message += " | current live proposal reloaded"
        elif self.document is not None:
            message += " | comparison sources updated"
        self.statusBar().showMessage(message)

    def _project_storage_scope(self, normalized_scope: str) -> str:
        """Promote a current-machine scope to its project-specific settings key."""

        if normalized_scope in {"global", "multiple"} or "/" in normalized_scope:
            return normalized_scope
        if self.document is None:
            return normalized_scope
        metadata = getattr(self.document, "metadata", None)
        metadata = metadata if isinstance(metadata, dict) else {}
        machine_name = metadata.get("machine") or metadata.get("machine_name")
        if machine_slug(machine_name) != normalized_scope:
            return normalized_scope
        return (
            project_machine_scope(
                project_reference_from_metadata(metadata),
                machine_name,
            )
            or normalized_scope
        )

    def _confirm_cross_machine_activation(
        self,
        model_path: str,
        machine_scope: str,
    ) -> bool:
        """Ask before a model becomes active on a machine it was not trained on.

        Testing whether a model transfers to another machine is a deliberate
        experiment, so this is a question rather than a refusal. It stays a
        question because the assignment silently changes which prelabels the
        annotator sees, and an unnoticed mismatch would feed those proposals
        into the stored labels.
        """

        try:
            mismatch = describe_machine_scope_mismatch(
                model_path,
                machine_scope,
            )
        except Exception:
            return True
        if mismatch is None:
            return True
        answer = QtWidgets.QMessageBox.warning(
            self,
            "Model Trained For Another Machine",
            f"{mismatch}\n\n"
            "Prelabel proposals for this machine will come from a model that "
            "was not trained on it. Activate it anyway?",
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
            QtWidgets.QMessageBox.No,
        )
        return answer == QtWidgets.QMessageBox.Yes

    def _change_ml_model_path(
        self,
        model_path: str,
        machine_scope: str = "global",
    ) -> None:
        normalized_scope = normalize_machine_scope(machine_scope)
        storage_scope = self._project_storage_scope(normalized_scope)
        candidate_path = os.path.abspath(
            os.path.expanduser(str(model_path))
        )
        try:
            ensure_model_activatable(
                candidate_path,
                machine_scope=normalized_scope,
                allow_scope_mismatch=True,
            )
        except Exception as exc:
            if normalized_scope == "global":
                self.settings_page.set_ml_model_path(get_ml_model_path())
            QtWidgets.QMessageBox.warning(
                self,
                "ML Model Cannot Be Activated",
                str(exc),
            )
            self.statusBar().showMessage(
                f"ML model activation rejected [{normalized_scope}]."
            )
            return
        if not self._confirm_cross_machine_activation(
            candidate_path,
            normalized_scope,
        ):
            self.statusBar().showMessage(
                f"ML model activation canceled [{normalized_scope}]."
            )
            return
        if normalized_scope == "global":
            previous_path = os.path.abspath(get_ml_model_path())
            next_path = os.path.abspath(set_ml_model_path(candidate_path))
            self.settings_page.set_ml_model_path(next_path)
        else:
            previous_value = get_ml_model_paths_by_machine().get(
                storage_scope
            )
            previous_path = (
                os.path.abspath(previous_value)
                if previous_value
                else ""
            )
            next_path = os.path.abspath(
                str(
                    set_ml_model_path_for_machine(
                        storage_scope,
                        candidate_path,
                    )
                )
            )
        self.ml_page.refresh_models(select_path=next_path)

        if next_path == previous_path:
            self.statusBar().showMessage(
                "ML model unchanged "
                f"[{storage_scope}]: {os.path.basename(next_path)}"
            )
            return

        refresh_result = self._refresh_after_ml_model_configuration_change(
            changed_scope=storage_scope,
        )
        if refresh_result is None:
            return
        message = (
            f"ML Model [{storage_scope}]: "
            f"{os.path.basename(next_path)}"
        )
        if refresh_result:
            message += f" | {refresh_result}"
        self.statusBar().showMessage(message)

    def _clear_ml_machine_model_path(self, machine_scope: str) -> None:
        """Remove one machine assignment while preserving the model artifact."""

        normalized_scope = normalize_machine_scope(machine_scope)
        storage_scope = self._project_storage_scope(normalized_scope)
        if normalized_scope == "global":
            self.statusBar().showMessage(
                "A machine scope is required to use the global fallback."
            )
            return
        previous_path = get_ml_model_paths_by_machine().get(storage_scope)
        if not previous_path:
            self.statusBar().showMessage(
                f"No machine ML assignment exists for {storage_scope}."
            )
            return

        set_ml_model_path_for_machine(storage_scope, None)
        self.ml_page.refresh_models(select_path=previous_path)
        refresh_result = self._refresh_after_ml_model_configuration_change(
            changed_scope=storage_scope,
        )
        if refresh_result is None:
            return
        message = (
            f"Machine ML assignment removed [{storage_scope}]; "
            "the global fallback now applies"
        )
        if refresh_result:
            message += f" | {refresh_result}"
        self.statusBar().showMessage(message)

    def _refresh_after_ml_model_configuration_change(
        self,
        *,
        changed_scope: str,
    ) -> str | None:
        """Refresh only views whose effective ML model may have changed.

        ``None`` means that reloading the current live proposal was cancelled.
        An empty string means no loaded document was affected.
        """

        reloaded_current_proposal = False
        current_document_affected = False
        if self.document is not None:
            document_metadata = getattr(self.document, "metadata", None)
            metadata = (
                document_metadata
                if isinstance(document_metadata, dict)
                else {}
            )
            current_machine = metadata.get("machine") or metadata.get("machine_name")
            current_machine_scopes = machine_scope_lookup_keys(
                project_reference_from_metadata(metadata),
                current_machine,
            )
            current_document_affected = (
                changed_scope == "global"
                or changed_scope in current_machine_scopes
            )
        if self.document is not None and current_document_affected:
            current_origin = dict(getattr(self.document, "current_label_origin", {}) or {})
            ml_live_source_id = get_detection_mode_live_source_id(DETECTION_MODE_ML)
            is_live_ml_origin = (
                str(current_origin.get("storage_kind", "") or "") == "live"
                and str(current_origin.get("role", "") or "") == "proposal"
                and str(current_origin.get("source_id", "") or "") == str(ml_live_source_id or "")
            )
            is_manual_empty_origin = (
                str(current_origin.get("storage_kind", "") or "") == "workspace"
                and str(current_origin.get("source_id", "") or "") == "workspace:manual_empty"
            )
            should_reload_current_proposal = (
                get_detection_mode() == DETECTION_MODE_ML
                and not self.document.dirty
                and not bool(current_origin.get("loaded_from_saved_labels"))
                and (is_live_ml_origin or is_manual_empty_origin)
            )

            has_ml_provenance = bool(
                getattr(self.document, "auto_model_id", None)
                or str(current_origin.get("auto_model_id") or "")
                or is_live_ml_origin
            )
            if should_reload_current_proposal or has_ml_provenance:
                action = self._prompt_current_ml_proposal_refresh(
                    "The effective ML model for this measurement changed. "
                    "Re-run the displayed proposal now, compare the new "
                    "proposal first, or keep the current labels?"
                )
                reloaded_current_proposal = action == "rerun"
            else:
                self.comparison_page.reload_available_sources()
                self._refresh_label_views()
        elif self.document is None:
            self.files_page.refresh()

        self.ml_page.set_context(
            document=self.document,
            data_dir=self.data_dir,
            labels_dir=self.export_dir,
        )
        if reloaded_current_proposal:
            return "current live proposal reloaded"
        if self.document is not None and current_document_affected:
            return "comparison sources updated"
        return ""

    def _compare_current_ml_proposal(self) -> None:
        """Open a fresh live-ML preview without changing editable labels."""

        if self.document is None:
            return
        source_id = get_detection_mode_live_source_id(DETECTION_MODE_ML)
        if not source_id:
            return
        self.tabs.setCurrentWidget(self.comparison_page)
        self.comparison_page.preview_source(
            source_id,
            apply_when_ready=False,
            force_refresh=True,
            compare_with_current=True,
        )
        self.statusBar().showMessage(
            "Computing the active model as a comparison preview ..."
        )

    def _prompt_current_ml_proposal_refresh(self, reason: str) -> str:
        """Offer Re-run / Compare / Keep after an ML configuration change."""

        if self.document is None:
            return "none"
        box = QtWidgets.QMessageBox(self)
        box.setIcon(QtWidgets.QMessageBox.Warning)
        box.setWindowTitle("ML Proposal Configuration Changed")
        dirty_warning = (
            "\n\nThe measurement has unsaved edits. Re-running replaces the "
            "editable proposal, but the Comparison view remains non-destructive."
            if bool(self.document.dirty)
            else ""
        )
        box.setText(str(reason) + dirty_warning)
        rerun_button = box.addButton(
            "Re-run ML Proposal",
            QtWidgets.QMessageBox.ButtonRole.AcceptRole,
        )
        compare_button = box.addButton(
            "Compare ML Proposal",
            QtWidgets.QMessageBox.ButtonRole.ActionRole,
        )
        keep_button = box.addButton(
            "Keep Current Labels",
            QtWidgets.QMessageBox.ButtonRole.RejectRole,
        )
        box.setDefaultButton(compare_button)
        box.exec()
        clicked = box.clickedButton()
        if clicked is compare_button:
            self._compare_current_ml_proposal()
            return "compare"
        if clicked is rerun_button:
            source_id = get_detection_mode_live_source_id(DETECTION_MODE_ML)
            if source_id:
                self.tabs.setCurrentWidget(self.comparison_page)
                self.comparison_page.preview_source(
                    source_id,
                    apply_when_ready=True,
                    force_refresh=True,
                )
                self.statusBar().showMessage(
                    "Re-running the active ML proposal in the background ..."
                )
                return "rerun"
        if clicked is keep_button:
            self.comparison_page.reload_available_sources()
            self._refresh_label_views()
        return "keep"

    def _on_ml_postprocessing_changed(self, model_path: str) -> None:
        """Prompt only when the changed sidecar affects the open measurement."""

        if self.document is None:
            return
        metadata = getattr(self.document, "metadata", None)
        metadata = metadata if isinstance(metadata, dict) else {}
        machine_name = str(
            metadata.get("machine")
            or metadata.get("machine_name")
            or ""
        )
        resolved = resolve_model_path_for_machine(
            machine_name,
            **(
                {"project_key": project_reference_from_metadata(metadata)}
                if project_reference_from_metadata(metadata)
                else {}
            ),
        )
        if (
            not resolved.path
            or os.path.abspath(str(resolved.path))
            != os.path.abspath(str(model_path))
        ):
            return
        self._prompt_current_ml_proposal_refresh(
            "Sequence post-processing for the active model changed. "
            "Recalculate the currently displayed labels?"
        )

    def _change_label_export_dir(self, path: str) -> None:
        normalized = os.path.abspath(os.path.expanduser(str(path or "").strip()))
        if not normalized:
            return
        os.makedirs(normalized, exist_ok=True)
        normalized = set_label_workspace_dir(normalized)
        if normalized == os.path.abspath(self.label_workspace_dir):
            self.settings_page.set_context(
                data_dir=self.data_dir,
                label_export_dir=self.label_workspace_dir,
            )
            self.statusBar().showMessage("Label workspace unchanged.")
            return

        self.label_workspace_dir = normalized
        self._apply_active_project_label_context()
        if self.document is not None:
            self.document.label_export_dir = self.export_dir
            self.comparison_page.reload_available_sources()
        self.files_page.set_context(
            file_list=self.file_list,
            current_index=self.file_index,
            metadata_cache=self._metadata_cache,
            machine_cache=self._machine_cache,
            label_stats_cache=self._label_stats_cache,
            file_status_cache=self.file_status_cache,
            export_dir=self.export_dir,
            data_dir=self.data_dir,
        )
        self.settings_page.set_context(
            data_dir=self.data_dir,
            label_export_dir=self.label_workspace_dir,
        )
        self._refresh_developer_pages()
        self.statusBar().showMessage(
            f"Label workspace changed: {self.label_workspace_dir}"
        )

    def _on_developer_mode_changed(self, enabled: bool) -> None:
        if not enabled and self.ml_page.has_running_operation():
            self.ml_page.cancel_running_operation()
        self.info_page.set_developer_mode_visibility(enabled)
        self._sync_developer_tab()
        self._sync_signal_pipeline_tab()
        self.statusBar().showMessage("Developer mode enabled." if enabled else "Developer mode disabled.")

    def _on_plot_legend_selection_persistence_changed(self, enabled: bool) -> None:
        if not enabled:
            return
        for plot in self.findChildren(TrackingPlotWidget):
            plot.persist_overlay_legend_state()
        for orbit in self.findChildren(OrbitWidget):
            orbit.persist_3d_legend_state()

    def _reset_plot_legend_selections(self) -> None:
        for plot in self.findChildren(TrackingPlotWidget):
            plot.restore_overlay_legend_defaults()
        for orbit in self.findChildren(OrbitWidget):
            orbit.restore_3d_legend_defaults()

    def _on_settings_labeler_id_changed(self, labeler_id: str) -> None:
        self._update_labeler_id_button()
        self.files_page.refresh()
        self._refresh_label_json_page()
        self.statusBar().showMessage(
            f"Labeler ID set: {labeler_id}. Reload the current file to load that label set."
        )

    def _update_labeler_id_button(self) -> None:
        labeler_id = get_default_labeler_id()
        if labeler_id:
            self.labeler_id_button.setText(f"Labeler-ID: {labeler_id}")
            self.labeler_id_button.setToolTip(
                "Change personal saved label set. "
                "New saves are stored under this labeler ID."
            )
            return
        self.labeler_id_button.setText("Set Labeler ID")
        self.labeler_id_button.setToolTip("Set the personal saved label set.")

    def _set_detail_plot_toolbar_visible(self, visible: bool) -> None:
        visible = bool(visible)
        for action in (
            self.detail_plots_leading_separator,
            self.detail_plots_state_action,
            self.detail_plots_button_action,
            self.detail_plots_trailing_separator,
        ):
            action.setVisible(visible)
        self.detail_plots_state_label.setVisible(visible)
        self.load_detail_plots_button.setVisible(visible)

    def _on_detail_plots_deferred_changed(self, deferred: bool, message: str) -> None:
        self.detail_plots_state_label.setText(message or "Detail plots paused")
        self.load_detail_plots_button.setEnabled(bool(deferred and self.document is not None))
        self._set_detail_plot_toolbar_visible(False)

    def _change_labeler_id(self) -> None:
        if not self._maybe_save_changes():
            return

        current_labeler_id = get_default_labeler_id() or ""
        while True:
            value, accepted = QtWidgets.QInputDialog.getText(
                self,
                "Labeler-ID",
                (
                    "Set personal labeler ID.\n\n"
                    "It controls which saved label set is loaded and saved."
                ),
                text=current_labeler_id,
            )
            if not accepted:
                return
            try:
                next_labeler_id = set_default_labeler_id(value)
            except ValueError:
                QtWidgets.QMessageBox.warning(
                    self,
                    "Invalid Labeler ID",
                    "Please enter a non-empty labeler ID.",
                )
                continue
            break

        if next_labeler_id == current_labeler_id:
            self.statusBar().showMessage(f"Labeler ID unchanged: {next_labeler_id}")
            return

        self._update_labeler_id_button()
        self.settings_page.refresh_values(update_data_dir=False)
        self.files_page.refresh()

        if self.document is None:
            self.statusBar().showMessage(f"Labeler ID set: {next_labeler_id}")
            return

        file_path = self.document.file_path
        preserve_selection = self.dashboard_page.get_selection()
        try:
            document = self._load_document_with_feedback(
                file_path,
                action_label="Reloading label set",
            )
        except MeasurementLoadCanceled:
            self.statusBar().showMessage("Label set reload canceled.")
            return
        except Exception as exc:
            QtWidgets.QMessageBox.critical(
                self,
                "Labeler ID set, File Could Not Be Reloaded",
                f"{os.path.basename(file_path)}\n\n{exc}",
            )
            return

        self._apply_document(document, preserve_selection=preserve_selection)
        self.statusBar().showMessage(
            f"Labeler ID set: {next_labeler_id} | current label set reloaded"
        )

    def _install_window_shortcuts(self) -> None:
        def add_shortcut(sequence: str, callback) -> None:
            shortcut = QtGui.QShortcut(QtGui.QKeySequence(sequence), self)
            shortcut.setContext(QtCore.Qt.WindowShortcut)
            shortcut.activated.connect(callback)
            self._window_shortcuts.append(shortcut)

        for sequence in ("Ctrl+Z", "Meta+Z"):
            add_shortcut(sequence, self._trigger_undo)
        for sequence in ("Ctrl+Shift+Z", "Meta+Shift+Z", "Ctrl+Y", "Meta+Y"):
            add_shortcut(sequence, self._trigger_redo)
        for sequence in ("Ctrl+S", "Meta+S"):
            add_shortcut(sequence, self._save_current_document)

    def _primary_edit_page_sources(self) -> dict[str, QtWidgets.QWidget]:
        """Return the edit-capable tab pages keyed by their stable source id."""

        return {
            "dashboard": self.dashboard_page,
            "metrics": self.metric_timeline_page,
            "analysis": self.analysis_page,
            "comparison": self.comparison_page,
        }

    def _floating_edit_page_sources(self) -> dict[str, QtWidgets.QWidget]:
        """Return visible floating edit pages for cross-window synchronization."""

        return {
            self._floating_source_name(key): window.page
            for key, window in self._floating_edit_windows.items()
            if window.isVisible()
        }

    def _edit_page_sources(self) -> dict[str, QtWidgets.QWidget]:
        """Return visible edit pages keyed by their selection-sync source id."""

        return {
            **self._primary_edit_page_sources(),
            **self._floating_edit_page_sources(),
        }

    def _edit_pages(self) -> tuple[QtWidgets.QWidget, ...]:
        """Return visible pages that share document, selection, undo, and save wiring."""

        return tuple(self._edit_page_sources().values())

    @staticmethod
    def _floating_source_name(key: str) -> str:
        """Build a unique selection-sync id for a floating page kind."""

        return f"floating_{key}"

    def _floating_edit_page_specs(self) -> dict[str, tuple[str, type[QtWidgets.QWidget]]]:
        """Return the page types that can safely run as synchronized duplicates."""

        return {
            "dashboard": ("Dashboard", DashboardPage),
            "metrics": ("Metrics", MetricTimelinePage),
            "analysis": ("Analysis", AnalysisPage),
            "comparison": ("Comparison", ComparisonPage),
        }

    def _floating_page_key_for_widget(self, widget: QtWidgets.QWidget | None) -> str | None:
        """Resolve a main-tab widget to the floating page kind it can spawn."""

        for key, page in self._primary_edit_page_sources().items():
            if widget is page:
                return key
        return None

    def _all_floating_edit_pages(self) -> tuple[QtWidgets.QWidget, ...]:
        """Return all created floating pages, including currently hidden ones."""

        return tuple(window.page for window in self._floating_edit_windows.values())

    def _is_visible_floating_page(self, page: QtWidgets.QWidget) -> bool:
        """Return whether a page belongs to a currently visible floating window."""

        return any(
            window.page is page and window.isVisible()
            for window in self._floating_edit_windows.values()
        )

    def _connect_floating_page_signals(self, key: str, page: QtWidgets.QWidget) -> None:
        """Wire a floating page into the same application actions as tab pages."""

        source_name = self._floating_source_name(key)
        page.documentDirtyChanged.connect(self._on_document_dirty_changed)
        page.statusMessage.connect(self.statusBar().showMessage)
        page.statusMessage.connect(lambda _message: self._update_selection_interval_status())
        page.saveRequested.connect(self._save_current_document)
        page.saveAndNextRequested.connect(self._save_and_advance)
        page.selectionChanged.connect(
            lambda start, end, source=source_name: self._sync_selection(source, (start, end))
        )
        if hasattr(page, "fftReferenceChanged"):
            page.fftReferenceChanged.connect(self._sync_fft_reference_views)
        if isinstance(page, DashboardPage):
            page.dashboardPlotVisibilityChanged.connect(
                self._on_dashboard_page_plot_visibility_changed
            )
            page.labelBoundaryModeChanged.connect(self._on_label_boundary_mode_changed)
        if hasattr(page, "labelsChanged"):
            page.labelsChanged.connect(self._refresh_label_views)

    def _open_floating_edit_page(self, key: str) -> _FloatingEditPageWindow | None:
        """Show a synchronized duplicate of an edit page in its own window."""

        specs = self._floating_edit_page_specs()
        if key not in specs:
            return None

        window = self._floating_edit_windows.get(key)
        already_visible = bool(window is not None and window.isVisible())
        if window is None:
            title, page_type = specs[key]
            page = page_type()
            window = _FloatingEditPageWindow(
                key,
                f"{title} - Labeling Tool",
                page,
                parent=self,
            )
            window.closed.connect(
                lambda closed_key: self.statusBar().showMessage(
                    f"{specs.get(closed_key, (closed_key,))[0]} window hidden."
                )
            )
            self._connect_floating_page_signals(key, page)
            self._floating_edit_windows[key] = window

        if self.document is not None:
            page_document = getattr(window.page, "document", None)
            if page_document is not self.document:
                window.page.set_document(self.document, refresh_view=True)
            elif not already_visible:
                # Labels may have changed while this window was hidden; its
                # plots are not refreshed while hidden, so rebuild them now
                # (the same contract as the tab-switch refresh).
                window.page.refresh()
            window.page.set_selection(
                self.dashboard_page.get_selection(),
                emit_signal=False,
                guard_large_selection=False,
            )
        elif not already_visible:
            window.page.set_document(None)

        window.show()
        window.raise_()
        window.activateWindow()
        self.statusBar().showMessage(f"{specs[key][0]} opened in a separate window.")
        return window

    def _connect_signals(self) -> None:
        for source_name, page in self._edit_page_sources().items():
            page.documentDirtyChanged.connect(self._on_document_dirty_changed)
            page.statusMessage.connect(self.statusBar().showMessage)
            page.statusMessage.connect(lambda _message: self._update_selection_interval_status())
            page.saveRequested.connect(self._save_current_document)
            page.saveAndNextRequested.connect(self._save_and_advance)
            page.selectionChanged.connect(
                lambda start, end, key=source_name: self._sync_selection(key, (start, end))
            )
            if isinstance(page, DashboardPage):
                page.labelBoundaryModeChanged.connect(self._on_label_boundary_mode_changed)
            if hasattr(page, "labelsChanged"):
                page.labelsChanged.connect(self._refresh_label_views)
        self.info_page.statusMessage.connect(self.statusBar().showMessage)
        self.info_page.documentDirtyChanged.connect(self._on_document_dirty_changed)
        self.info_page.pendingChangesChanged.connect(lambda _pending: self._update_toolbar_state())
        self.info_page.jsonMetadataFieldsChanged.connect(
            self._clear_temporary_measurement_metadata_fields
        )
        self.settings_page.statusMessage.connect(self.statusBar().showMessage)
        self.dashboard_page.detailPlotsDeferredChanged.connect(
            self._on_detail_plots_deferred_changed
        )
        self.info_page.documentReloadRequested.connect(self._reload_current_document)
        self.dashboard_page.fftReferenceChanged.connect(self._sync_fft_reference_views)
        self.analysis_page.fftReferenceChanged.connect(self._sync_fft_reference_views)
        self.dashboard_page.dashboardPlotVisibilityChanged.connect(
            self._on_dashboard_page_plot_visibility_changed
        )
        self.files_page.fileActivated.connect(self._on_file_activated)
        self.files_page.autoLabelModeChangeRequested.connect(self._change_auto_label_mode)
        self.files_page.visibleFileSetChanged.connect(self._on_visible_file_set_changed)
        self.files_page.statusMessage.connect(self.statusBar().showMessage)
        self.projects_page.projectActivated.connect(self._activate_project)
        self.projects_page.projectCreateRequested.connect(self._create_project)
        self.projects_page.projectRenameRequested.connect(self._rename_project)
        self.projects_page.projectArchiveRequested.connect(self._archive_project)
        self.projects_page.workingDirectoryChangeRequested.connect(self._change_working_directory)
        self.projects_page.refreshRequested.connect(self._refresh_project_context)
        self.settings_page.workingDirectoryChangeRequested.connect(self._change_working_directory)
        self.settings_page.mlModelPathChangeRequested.connect(self._change_ml_model_path)
        self.ml_page.activeModelChangeRequested.connect(self._change_ml_model_path)
        self.ml_page.machineModelFallbackRequested.connect(
            self._clear_ml_machine_model_path
        )
        self.ml_page.recalculateCurrentProposalRequested.connect(
            lambda: self._prompt_current_ml_proposal_refresh(
                "Re-run the current measurement with the active model and "
                "sequence post-processing settings?"
            )
        )
        self.ml_page.compareCurrentProposalRequested.connect(
            self._compare_current_ml_proposal
        )
        self.ml_page.postprocessingChanged.connect(
            self._on_ml_postprocessing_changed
        )
        self.comparison_page.labelsChanged.connect(
            lambda: self.ml_page.set_context(
                document=self.document,
                data_dir=self.data_dir,
                labels_dir=self.export_dir,
            )
        )
        self.ml_page.statusMessage.connect(self.statusBar().showMessage)
        self.settings_page.labelExportDirChanged.connect(self._change_label_export_dir)
        self.settings_page.developerModeChanged.connect(self._on_developer_mode_changed)
        self.settings_page.labelerIdChanged.connect(self._on_settings_labeler_id_changed)
        self.settings_page.dashboardPlotVisibilityChanged.connect(
            self._on_dashboard_plot_visibility_changed
        )
        self.settings_page.plotLegendSelectionPersistenceChanged.connect(
            self._on_plot_legend_selection_persistence_changed
        )
        self.settings_page.plotLegendSelectionsReset.connect(
            self._reset_plot_legend_selections
        )
        self.settings_page.freeModeClickBoundaryChanged.connect(
            self._set_free_mode_click_boundary_on_pages
        )
        self.settings_page.spectrogramSelectionOverlayChanged.connect(
            self.dashboard_page.set_spectrogram_selection_overlay_enabled
        )
        self.settings_page.spectrogramOverviewSyncChanged.connect(
            self._set_spectrogram_overview_sync_on_dashboards
        )
        self.settings_page.showValidFilesOnlyChanged.connect(
            self.files_page.set_show_valid_files_only
        )
        self.settings_page.analysisDefaultPlotsChanged.connect(
            self.analysis_page.set_default_plot_keys
        )
        self.settings_page.metricTimelineBackgroundLoadChanged.connect(
            self._on_metric_timeline_background_load_changed
        )
        self.settings_page.extensionSettingChanged.connect(
            self._on_extension_setting_changed
        )
        self.settings_page.machineFrfGuidesVisibilityChanged.connect(
            self._on_machine_frf_guides_visibility_changed
        )
        self.settings_page.weightPolicyChanged.connect(
            lambda _policy: self.statusBar().showMessage("Training weight policy saved.")
        )
        self.files_page.scanRequested.connect(self._scan_all_files)
        self.files_page.precomputeMlRequested.connect(self._precompute_ml_labels)
        self.tabs.currentChanged.connect(self._on_tab_changed)

    def _set_free_mode_click_boundary_on_pages(self, enabled: bool) -> None:
        for page in self._edit_pages():
            if hasattr(page, "set_free_mode_click_boundary_enabled"):
                page.set_free_mode_click_boundary_enabled(bool(enabled))

    def _set_spectrogram_overview_sync_on_dashboards(self, enabled: bool) -> None:
        for page in (self.dashboard_page, *self._all_floating_edit_pages()):
            if isinstance(page, DashboardPage):
                page.set_spectrogram_overview_sync_enabled(bool(enabled))

    def _on_dashboard_plot_visibility_changed(self, visibility: dict) -> None:
        for page in (self.dashboard_page, *self._all_floating_edit_pages()):
            if isinstance(page, DashboardPage):
                page.set_dashboard_plot_visibility(visibility)

    def _on_dashboard_page_plot_visibility_changed(self, visibility: dict) -> None:
        if hasattr(self.settings_page, "set_dashboard_plot_visibility_values"):
            self.settings_page.set_dashboard_plot_visibility_values(visibility)
        sender = self.sender()
        for page in (self.dashboard_page, *self._all_floating_edit_pages()):
            if page is sender:
                continue
            if isinstance(page, DashboardPage):
                page.set_dashboard_plot_visibility(visibility)

    def _on_label_boundary_mode_changed(self, mode: str) -> None:
        sender = self.sender()
        seen: set[int] = set()
        for page in (*self._edit_pages(), *self._all_floating_edit_pages()):
            if page is sender or id(page) in seen:
                continue
            seen.add(id(page))
            if isinstance(page, DashboardPage):
                page.set_label_boundary_mode(mode, emit_status=False, persist=False)

    def _on_extension_setting_changed(
        self,
        _extension_id: str,
        _setting_key: str,
        _value: object,
    ) -> None:
        """Refresh views whose optional providers may have changed."""

        if self.document is not None:
            for page in (self.comparison_page, *self._all_floating_edit_pages()):
                if isinstance(page, ComparisonPage):
                    page.reload_available_sources()
            self._refresh_frequency_reference_views()

    def _on_machine_frf_guides_visibility_changed(self, _enabled: bool) -> None:
        self._refresh_frequency_reference_views()

    def _refresh_frequency_reference_views(self) -> None:
        if self.document is None:
            return
        current = self.tabs.currentWidget()
        pages = (self.dashboard_page, self.analysis_page, *self._all_floating_edit_pages())
        refreshed: set[int] = set()
        for page in pages:
            if id(page) in refreshed:
                continue
            if not isinstance(page, (DashboardPage, AnalysisPage)):
                continue
            if page is current or self._is_visible_floating_page(page):
                page.refresh()
                refreshed.add(id(page))

    def _on_metric_timeline_background_load_changed(self, enabled: bool) -> None:
        """Start a metric preload immediately when the global setting is enabled."""

        if enabled:
            self._preload_metric_timeline_in_background()

    def _on_file_activated(self, index: int) -> None:
        if self._load_file_at(index):
            self.tabs.setCurrentWidget(self.dashboard_page)
            return
        self.files_page.set_current_index(self.file_index)

    def _refresh_project_context(
        self,
        *,
        legacy_project_keys: tuple[str, ...] = (),
    ) -> None:
        """Refresh project discovery and keep the active project when possible."""

        previous_project_key = self.active_project_key
        self.all_file_list = discover_measurement_files(self.data_dir)
        self.projects = scan_projects(
            self.data_dir,
            file_paths=self.all_file_list,
        )
        self.active_project_key = self._validated_active_project_key(self.active_project_key)
        if self.active_project_key is None:
            set_active_project_key(None)
        else:
            self._apply_active_project_label_context(
                legacy_project_keys=legacy_project_keys,
            )
        self.file_list = self._files_for_active_project()
        self.file_index = max(0, min(self.file_index, max(0, len(self.file_list) - 1)))
        if previous_project_key and self.active_project_key is None:
            self._reset_document_context()
        self.projects_page.set_context(
            projects=self.projects,
            active_project_key=self.active_project_key,
            data_dir=self.data_dir,
        )
        self.files_page.set_context(
            file_list=self.file_list,
            current_index=self.file_index,
            metadata_cache=self._metadata_cache,
            machine_cache=self._machine_cache,
            label_stats_cache=self._label_stats_cache,
            file_status_cache=self.file_status_cache,
            export_dir=self.export_dir,
            data_dir=self.data_dir,
        )
        self._sync_project_tab_state()
        self._refresh_developer_pages()
        self._update_window_title()
        self._update_toolbar_state()

    def _apply_completed_project_rename(
        self,
        original_project: ProjectInfo,
        operation: ProjectOperationResult,
        *,
        was_active: bool,
    ) -> None:
        """Update the in-memory project index without rescanning every file."""

        old_root = Path(operation.old_path)
        new_root = Path(operation.new_path)

        def relocated_path(file_path: str) -> str:
            path = Path(file_path)
            try:
                relative = path.relative_to(old_root)
            except ValueError:
                return str(path)
            return str(new_root / relative)

        path_changes = {
            os.path.abspath(path): os.path.abspath(relocated_path(path))
            for path in self.all_file_list
            if os.path.abspath(relocated_path(path)) != os.path.abspath(path)
        }
        self.all_file_list = [relocated_path(path) for path in self.all_file_list]
        self.all_file_list.sort(
            key=lambda path: (os.path.basename(path).lower(), path.lower())
        )
        self.file_list = [relocated_path(path) for path in self.file_list]

        # Rebuild metadata containing the old project key. Rekey still-valid
        # machine and scan results under the new path.
        for old_path, new_path in path_changes.items():
            self._metadata_cache.pop(old_path, None)
            if old_path in self._machine_cache:
                self._machine_cache[new_path] = self._machine_cache.pop(old_path)
            if old_path in self.file_status_cache:
                self.file_status_cache[new_path] = self.file_status_cache.pop(old_path)

        renamed_project = ProjectInfo(
            key=str(operation.project_key or ""),
            display_name=operation.project_name,
            path=operation.new_path,
            file_count=original_project.file_count,
            machine_count=original_project.machine_count,
            project_id=operation.project_id,
        )
        self.projects = sorted(
            [
                renamed_project if item.key == original_project.key else item
                for item in self.projects
            ],
            key=lambda item: item.display_name.lower(),
        )
        if was_active:
            self.active_project_key = set_active_project_key(operation.project_key)

        self.projects_page.set_context(
            projects=self.projects,
            active_project_key=self.active_project_key,
            data_dir=self.data_dir,
        )
        self.files_page.set_context(
            file_list=self.file_list,
            current_index=self.file_index,
            metadata_cache=self._metadata_cache,
            machine_cache=self._machine_cache,
            label_stats_cache=self._label_stats_cache,
            file_status_cache=self.file_status_cache,
            export_dir=self.export_dir,
            data_dir=self.data_dir,
        )
        if path_changes:
            save_scan_cache(self.cache_file, self.file_status_cache)
        self._sync_project_tab_state()
        self._refresh_developer_pages()
        self._update_window_title()
        self._update_toolbar_state()

    def _activate_project(self, project_key: str) -> None:
        """Set the active project and show the file list for that project."""

        project_key = self._validated_active_project_key(project_key)
        if not project_key:
            self.statusBar().showMessage("Project is no longer available.")
            self._refresh_project_context()
            return
        if project_key == self.active_project_key:
            self._show_start_files()
            return
        if not self._maybe_save_changes():
            self.projects_page.set_context(
                projects=self.projects,
                active_project_key=self.active_project_key,
                data_dir=self.data_dir,
            )
            return

        previous_project_key = self.active_project_key
        self.active_project_key = set_active_project_key(project_key)
        try:
            self._apply_active_project_label_context()
        except Exception as exc:
            self.active_project_key = set_active_project_key(previous_project_key)
            QtWidgets.QMessageBox.warning(
                self,
                "Project Labels Could Not Be Opened",
                str(exc),
            )
            self.projects_page.set_context(
                projects=self.projects,
                active_project_key=self.active_project_key,
                data_dir=self.data_dir,
            )
            return
        self.file_list = self._files_for_active_project()
        self.file_index = 0
        self._reset_document_context()
        self.projects_page.set_context(
            projects=self.projects,
            active_project_key=self.active_project_key,
            data_dir=self.data_dir,
        )
        self.files_page.set_context(
            file_list=self.file_list,
            current_index=self.file_index,
            metadata_cache=self._metadata_cache,
            machine_cache=self._machine_cache,
            label_stats_cache=self._label_stats_cache,
            file_status_cache=self.file_status_cache,
            export_dir=self.export_dir,
            data_dir=self.data_dir,
        )
        self._sync_project_tab_state()
        self._refresh_developer_pages()
        self._update_window_title()
        self._update_toolbar_state()
        self._show_start_files()
        self.statusBar().showMessage(
            f"Project selected: {self._active_project_display_name()} ({len(self.file_list)} files)."
        )

    def _create_project(self, project_name: str) -> None:
        """Create an empty project folder and select it."""

        try:
            project = create_project_directory(self.data_dir, project_name)
        except Exception as exc:
            QtWidgets.QMessageBox.warning(
                self,
                "Project Could Not Be Created",
                str(exc),
            )
            return
        ensure_dataset_manifest(self.data_dir)
        self._refresh_project_context()
        self._activate_project(project.key)

    def _rename_project(self, project_key: str, new_project_name: str) -> None:
        """Rename a project and keep it selected when it was active."""

        project = self._project_info_by_key(project_key)
        if project is None:
            self.statusBar().showMessage("Project is no longer available.")
            self._refresh_project_context()
            return
        was_active = project.key == self.active_project_key
        if not self._maybe_save_changes():
            self.projects_page.set_context(
                projects=self.projects,
                active_project_key=self.active_project_key,
                data_dir=self.data_dir,
            )
            return

        if was_active:
            self._reset_document_context()
        try:
            project_label_dir = self._project_label_directory(project)
            result = run_project_rename_dialog(
                self,
                data_dir=self.data_dir,
                label_dir=project_label_dir,
                project_key=project.key,
                project_path=project.path,
                old_project_name=project.display_name,
                new_project_name=new_project_name,
            )
        except ProjectRenameCanceled:
            if was_active and self.active_project_key is not None:
                self._show_start_files()
            else:
                self.projects_page.set_context(
                    projects=self.projects,
                    active_project_key=self.active_project_key,
                    data_dir=self.data_dir,
                )
            self.statusBar().showMessage(
                "Project rename canceled; the previous project state was restored."
            )
            return
        except Exception as exc:
            QtWidgets.QMessageBox.warning(
                self,
                "Project Could Not Be Renamed",
                str(exc),
            )
            self._refresh_project_context()
            return

        self._apply_completed_project_rename(
            project,
            result,
            was_active=was_active,
        )
        if was_active and self.active_project_key is not None:
            self._show_start_files()
        self.statusBar().showMessage(
            f"Project renamed to {result.project_name}: "
            f"{result.measurement_count} measurements, "
            f"{result.label_count} annotation files updated."
        )

    def _archive_project(self, project_key: str) -> None:
        """Archive a project after confirmation."""

        project = self._project_info_by_key(project_key)
        if project is None:
            self.statusBar().showMessage("Project is no longer available.")
            self._refresh_project_context()
            return
        result = QtWidgets.QMessageBox.question(
            self,
            "Archive Project",
            (
                f"Archive project '{project.display_name}'?\n\n"
                f"This moves {project.file_count} measurements out of the active data root "
                "and moves matching label files into a label archive folder."
            ),
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
            QtWidgets.QMessageBox.No,
        )
        if result != QtWidgets.QMessageBox.Yes:
            return
        was_active = project.key == self.active_project_key
        if not self._maybe_save_changes():
            return
        if was_active:
            self._reset_document_context()
        try:
            project_label_dir = self._project_label_directory(project)
            operation = archive_project(
                data_dir=self.data_dir,
                label_dir=project_label_dir,
                project_key=project.key,
            )
        except Exception as exc:
            QtWidgets.QMessageBox.warning(
                self,
                "Project Could Not Be Archived",
                str(exc),
            )
            self._refresh_project_context()
            return

        if was_active:
            self.active_project_key = set_active_project_key(None)
        self._refresh_project_context()
        self._show_start_projects()
        self.statusBar().showMessage(
            f"Project archived: {operation.project_name}. "
            f"{operation.measurement_count} measurements moved, {operation.label_count} labels archived."
        )

    def _load_visible_relative_file(self, offset: int) -> None:
        target_index = self.files_page.adjacent_visible_file_index(self.file_index, offset)
        if target_index is None:
            self.statusBar().showMessage("No visible file to load.")
            return
        self._load_file_at(target_index)

    def _set_toolbar_file_set_mode(self, mode: str) -> None:
        state = self.files_page.file_set_state()
        anchor_index = None
        if self.document is not None:
            metadata_key = os.path.abspath(self.document.file_path)
            self._metadata_cache[metadata_key] = dict(self.document.metadata)
            self._machine_cache[metadata_key] = str(
                self.document.metadata.get("machine") or "Unknown"
            )
        if (
            mode in {FILE_SET_SIMILAR, FILE_SET_SIMILAR_LABELED}
            and not state.get("anchor_path")
            and self.document is not None
        ):
            anchor_index = int(self.file_index)
        self.files_page.set_file_set_mode(mode, anchor_index=anchor_index)
        self._update_file_set_controls()
        self._update_toolbar_state()

    def _update_file_set_controls(self) -> None:
        if not hasattr(self, "file_set_button"):
            return
        state = self.files_page.file_set_state()
        mode = str(state.get("mode") or FILE_SET_ALL)
        anchor_name = str(state.get("anchor_name") or "").strip()
        if not anchor_name and self.document is not None:
            anchor_name = str(self.document.file_name)
        visible_count = int(state.get("visible_count") or 0)

        self.file_set_actions[FILE_SET_ALL].setText("All Files Shown on Files Page")
        self.file_set_actions[FILE_SET_SIMILAR].setText(
            f"Similar to {anchor_name}" if anchor_name else "Similar to…"
        )
        self.file_set_actions[FILE_SET_SIMILAR_LABELED].setText(
            f"Similar (labeled) to {anchor_name}"
            if anchor_name
            else "Similar (labeled) to…"
        )
        similarity_available = bool(anchor_name)
        self.file_set_actions[FILE_SET_SIMILAR].setEnabled(similarity_available)
        self.file_set_actions[FILE_SET_SIMILAR_LABELED].setEnabled(similarity_available)
        self.file_set_actions[FILE_SET_REFERENCES].setEnabled(bool(self.file_list))

        active_action = self.file_set_actions.get(mode, self.file_set_actions[FILE_SET_ALL])
        active_action.setChecked(True)
        labels = {
            FILE_SET_ALL: "All",
            FILE_SET_SIMILAR: "Similar",
            FILE_SET_SIMILAR_LABELED: "Similar (labeled)",
            FILE_SET_REFERENCES: "References",
        }
        self.file_set_button.setText(
            f"File Set: {labels.get(mode, 'All')} ({visible_count})"
        )
        self.file_set_button.setEnabled(bool(self.file_list))

    def _on_visible_file_set_changed(self) -> None:
        self._update_file_set_controls()
        self._update_toolbar_state()

    def _get_initial_file_index(self) -> int:
        if not self.file_list:
            return 0

        for index, file_path in enumerate(self.file_list):
            entry = get_scan_cache_entry(self.file_status_cache, file_path)
            if isinstance(entry, dict) and entry.get("status") == "valid":
                return index
        return 0

    def _load_document_with_feedback(self, file_path: str, *, action_label: str):
        logger.info("%s file=%s", action_label, file_path)
        self.statusBar().showMessage(f"{action_label}: {os.path.basename(file_path)} ...")
        # Document-bound workers may still be resolving live label sources for
        # the previous file. Ask them to stop before the loader starts another
        # ML inference in its own QThread.
        get_background_task_manager().request_cancel_all()
        allow_length_mismatch = False
        preferred_annotation_path = None
        metadata_key = os.path.abspath(file_path)
        metadata_overrides = dict(self._temporary_measurement_metadata.get(metadata_key, {}))
        with UiOperationTimer("Reading measurement file", detail=os.path.basename(file_path)):
            while True:
                try:
                    return run_measurement_load_dialog(
                        self,
                        file_path,
                        data_dir=self.data_dir,
                        output_dir=self.export_dir,
                        action_label=action_label,
                        allow_length_mismatch=allow_length_mismatch,
                        metadata_overrides=dict(metadata_overrides),
                        preferred_annotation_path=preferred_annotation_path,
                    )
                except MeasurementMetadataConfirmationRequired as exc:
                    values = request_temporary_measurement_metadata(self, exc)
                    if values is None:
                        raise MeasurementLoadCanceled(
                            "Load canceled because required measurement metadata is missing."
                        ) from exc
                    metadata_overrides.update(values)
                    self._temporary_measurement_metadata[metadata_key] = dict(metadata_overrides)
                except LabelLoadError as exc:
                    if exc.result.status is LabelLoadStatus.AMBIGUOUS:
                        preferred_annotation_path = self._choose_annotation_source(
                            exc.result
                        )
                        if preferred_annotation_path is None:
                            raise MeasurementLoadCanceled(
                                "Load canceled while choosing an annotation source."
                            ) from exc
                        continue
                    allow_length_mismatch = self._handle_label_recovery(
                        file_path, exc
                    ) or allow_length_mismatch

    def _choose_annotation_source(self, result) -> str | None:
        dialog = QtWidgets.QDialog(self)
        dialog.setWindowTitle("Choose Annotation Source")
        layout = QtWidgets.QVBoxLayout(dialog)
        message = QtWidgets.QLabel(
            "Different label content exists for the same source bytes and "
            "labeler. Choose the annotation to load. No file will be changed."
        )
        message.setWordWrap(True)
        layout.addWidget(message)
        candidates = list(result.candidates or ())
        table = QtWidgets.QTableWidget(len(candidates), 6, dialog)
        table.setHorizontalHeaderLabels(
            ["JSON file", "Origin", "Labeler", "Updated", "Comment", "Fingerprint"]
        )
        for row, candidate in enumerate(candidates):
            values = (
                candidate.get("filename"),
                candidate.get("origin"),
                candidate.get("labeler_id"),
                candidate.get("updated_at_utc"),
                candidate.get("comment"),
                candidate.get("fingerprint"),
            )
            for column, value in enumerate(values):
                table.setItem(row, column, QtWidgets.QTableWidgetItem(str(value or "")))
        table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        table.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        if candidates:
            table.selectRow(0)
        table.resizeColumnsToContents()
        layout.addWidget(table)
        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel,
            parent=dialog,
        )
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        if dialog.exec() != QtWidgets.QDialog.Accepted:
            return None
        row = table.currentRow()
        if row < 0 or row >= len(candidates):
            return None
        return str(candidates[row].get("path") or "") or None

    @QtCore.Slot(object)
    def _clear_temporary_measurement_metadata_fields(self, fields: object) -> None:
        """Stop persisted JSON fields from being masked by session overrides."""

        if self.document is None:
            return
        metadata_key = os.path.abspath(self.document.file_path)
        overrides = self._temporary_measurement_metadata.get(metadata_key)
        if not overrides:
            return
        field_names = fields if isinstance(fields, (tuple, list, set)) else (fields,)
        for field in field_names:
            overrides.pop(str(field), None)
        if overrides:
            self._temporary_measurement_metadata[metadata_key] = overrides
        else:
            self._temporary_measurement_metadata.pop(metadata_key, None)

    def _handle_label_recovery(self, file_path: str, error: LabelLoadError) -> bool:
        """Run the recovery dialog for an unusable label file.

        Returns whether the retry should tolerate a length mismatch. Raises
        ``MeasurementLoadCanceled`` when the user cancels; otherwise the
        caller retries the load after the chosen recovery action.
        """

        result = error.result
        action = run_label_recovery_dialog(self, result, file_path)
        logger.info(
            "Label recovery decision file=%s status=%s action=%s label_file=%s",
            file_path,
            result.status.value,
            action.value,
            result.path,
        )
        if action is LabelRecoveryAction.CANCEL:
            raise MeasurementLoadCanceled(
                "Load canceled in label recovery."
            ) from error
        try:
            if action is LabelRecoveryAction.RESTORE_BACKUP:
                restored = restore_label_backup(result)
                self.statusBar().showMessage(
                    f"Restored label backup: {os.path.basename(restored)}"
                )
            elif action is LabelRecoveryAction.QUARANTINE:
                quarantined = quarantine_label_file(result.path)
                self.statusBar().showMessage(
                    f"Quarantined label file: {os.path.basename(quarantined)}"
                )
        except OSError as exc:
            logger.exception(
                "Label recovery action failed file=%s action=%s", file_path, action.value
            )
            QtWidgets.QMessageBox.warning(
                self,
                "Recovery Failed",
                f"The recovery action could not be completed:\n\n{exc}",
            )
        return action is LabelRecoveryAction.LOAD_ANYWAY

    def _preflight_load_warning(self, file_path: str) -> dict[str, str] | None:
        if get_detection_mode() != DETECTION_MODE_ML:
            return None
        scan_entry = get_scan_cache_entry(self.file_status_cache, file_path)
        if isinstance(scan_entry, dict) and str(scan_entry.get("status") or "") not in {"", "valid"}:
            return None

        self.statusBar().showMessage(
            f"Checking air-cut baseline: {os.path.basename(file_path)} ..."
        )

        with UiOperationTimer("File preflight", detail=os.path.basename(file_path)):
            return preflight_measurement_load_warning(
                file_path,
                data_dir=self.data_dir,
                output_dir=self.export_dir,
            )

    @staticmethod
    def _load_warning_key(file_path: str, warning: dict) -> tuple[str, str, str]:
        return (
            os.path.abspath(file_path),
            str(warning.get("kind") or ""),
            str(warning.get("machine") or ""),
        )

    def _block_unopenable_scanned_file(self, file_path: str) -> bool:
        scan_entry = get_scan_cache_entry(self.file_status_cache, file_path)
        if not isinstance(scan_entry, dict):
            return False

        status = str(scan_entry.get("status") or "").strip().lower()
        if is_scan_entry_too_short(scan_entry):
            batches = scan_entry.get("batches")
            duration = scan_entry.get("duration")
            detail_parts = []
            if batches is not None:
                detail_parts.append(f"Batches: {batches}")
            if duration is not None:
                try:
                    detail_parts.append(f"Duration: {float(duration):.3f}s")
                except (TypeError, ValueError):
                    pass
            details = f"\n\n{', '.join(detail_parts)}" if detail_parts else ""
            QtWidgets.QMessageBox.warning(
                self,
                "File Is Too Short",
                f"{os.path.basename(file_path)} was marked as too short by the scan "
                "and cannot be opened for labeling."
                f"{details}\n\n"
                "The air-cut baseline check is not started for such files. "
                "Please rescan if the scan status is stale.",
            )
            self.statusBar().showMessage(f"Not opened: {os.path.basename(file_path)} is too short.")
            return True
        if status == "valid":
            return False
        if status == "error":
            error = str(scan_entry.get("error") or "Unknown scan error")
            QtWidgets.QMessageBox.warning(
                self,
                "File Has Scan Error",
                f"{os.path.basename(file_path)} was marked as failed by the scan "
                f"and will not be opened.\n\n{error}\n\n"
                "Please rescan or check the measurement file.",
            )
            self.statusBar().showMessage(
                f"Not opened: {os.path.basename(file_path)} has a scan error."
            )
            return True
        return False

    def _ensure_csv_import_profile(self, file_path: str) -> bool:
        if not str(file_path or "").lower().endswith(".csv"):
            return True
        try:
            meta = parse_metadata_from_filename(file_path, data_dir=self.data_dir)
            machine_name = str(meta.get("machine") or "Unknown")
        except Exception:  # noqa: BLE001
            logger.debug("Could not parse CSV metadata before import mapping.", exc_info=True)
            machine_name = "Unknown"

        project_reference = (
            project_reference_from_metadata(meta)
            if isinstance(meta, dict)
            else ""
        )
        if has_usable_saved_csv_import_profile(
            file_path,
            machine_name,
            project_key=project_reference,
        ):
            return True

        try:
            profile = run_csv_import_mapping_dialog(self, file_path, machine_name)
        except CsvImportError as exc:
            QtWidgets.QMessageBox.warning(
                self,
                "CSV Import Not Available",
                f"The CSV file could not be inspected:\n\n{exc}",
            )
            self.statusBar().showMessage(f"CSV import unavailable: {os.path.basename(file_path)}")
            return False
        if profile is None:
            self.statusBar().showMessage(f"CSV import canceled: {os.path.basename(file_path)}")
            return False
        save_csv_import_profile_for_machine(
            machine_name,
            profile,
            project_key=project_reference,
        )
        self.statusBar().showMessage(f"CSV import mapping saved for {machine_name}.")
        return True

    def _load_file_at(self, index: int, *, allow_cancel: bool = True) -> bool:
        if not self.file_list:
            return False
        index = max(0, min(index, len(self.file_list) - 1))
        if index == self.file_index and self.document is not None:
            self.tabs.setCurrentWidget(self.dashboard_page)
            return True

        file_path = self.file_list[index]
        if self._block_unopenable_scanned_file(file_path):
            logger.info("Blocked file from scan cache file=%s", file_path)
            return False

        if allow_cancel and not self._maybe_save_changes():
            logger.info("File load canceled by unsaved-change prompt file=%s", file_path)
            return False

        if not self._ensure_csv_import_profile(file_path):
            logger.info("CSV import mapping canceled file=%s", file_path)
            return False

        prehandled_warning_key = None
        try:
            with UiOperationTimer("Load file", detail=os.path.basename(file_path)) as timer:
                preflight_warning = self._preflight_load_warning(file_path)
                if preflight_warning:
                    prehandled_warning_key = self._load_warning_key(file_path, preflight_warning)
                    self._handle_baseline_missing_warning(
                        None,
                        preflight_warning,
                        reload_on_success=False,
                    )
                document = self._load_document_with_feedback(
                    file_path,
                    action_label="Loading file",
                )
                self.file_index = index
                self._apply_document(document)
        except MeasurementLoadCanceled:
            logger.info("File load canceled file=%s", file_path)
            self.statusBar().showMessage(f"Load canceled: {os.path.basename(file_path)}")
            return False
        except Exception as exc:
            logger.exception("Failed to load file=%s", file_path)
            QtWidgets.QMessageBox.critical(
                self,
                "File Could Not Be Loaded",
                f"{os.path.basename(file_path)}\n\n{exc}",
            )
            return False

        logger.info(
            "Loaded file=%s elapsed_ms=%.1f labels_source=%s",
            file_path,
            timer.elapsed_ms,
            getattr(document, "current_label_origin", {}).get("display_name")
            if getattr(document, "current_label_origin", None)
            else None,
        )
        self.statusBar().showMessage(
            f"Loaded: {document.file_name} ({format_elapsed_ms(timer.elapsed_ms)})"
        )
        self._show_document_load_warning(
            document,
            suppressed_warning_key=prehandled_warning_key,
        )
        return True

    def _show_document_load_warning(
        self,
        document,
        *,
        suppressed_warning_key: tuple[str, str, str] | None = None,
    ) -> None:
        warning = getattr(document, "load_warning", None)
        if not warning:
            return
        if (
            suppressed_warning_key is not None
            and self._load_warning_key(document.file_path, warning)
            == suppressed_warning_key
        ):
            return
        kind = warning.get("kind")
        if kind == "baseline_missing":
            self._handle_baseline_missing_warning(document, warning)
            return

        title = str(warning.get("title") or "Note")
        message = str(warning.get("message") or "")
        if kind == "ml_model_unavailable":
            self.statusBar().showMessage(message)
            return
        if kind == "prelabel_failed":
            message = (
                f"{message}\n\n"
                "The file was opened without auto prelabeling. "
                "Please label manually."
            )
        QtWidgets.QMessageBox.warning(self, title, message)

    def _handle_baseline_missing_warning(
        self,
        document,
        warning: dict,
        *,
        reload_on_success: bool = True,
    ) -> bool:
        machine_name = str(warning.get("machine") or "").strip()
        base_message = str(warning.get("message") or "")

        if not machine_name:
            QtWidgets.QMessageBox.warning(
                self,
                "Air-Cut Baseline Missing",
                f"{base_message}\n\n"
                "Machine could not be determined - calibration is not possible.",
            )
            return False

        question = (
            f"No air-cut baseline exists yet for machine '{machine_name}'.\n\n"
            "Calculate the baseline now from already labeled files?"
        )
        answer = QtWidgets.QMessageBox.question(
            self,
            "Air-Cut Baseline Missing",
            question,
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
            QtWidgets.QMessageBox.Yes,
        )
        if answer != QtWidgets.QMessageBox.Yes:
            QtWidgets.QMessageBox.information(
                self,
                "Opened Without Auto Prelabeling",
                "The file was opened without auto prelabeling. "
                "Please label manually or calibrate later.",
            )
            return False

        baseline = run_baseline_calibration_dialog(
            self,
            machine_name=machine_name,
            labels_dir=self.export_dir,
            data_dir=self.data_dir,
            **(
                {"project_key": warning.get("project_id") or warning.get("project_key")}
                if warning.get("project_id") or warning.get("project_key")
                else {}
            ),
        )
        if not baseline:
            return False

        # Baseline successful - reload the current file so ML prelabeling can run.
        if reload_on_success and document is not None:
            self._reload_current_document()
        return True

    def _apply_document(
        self,
        document,
        *,
        preserve_selection: tuple[int, int] | None = None,
        preserve_label_state: tuple | None = None,
    ) -> None:
        with UiOperationTimer("Apply document to pages", detail=document.file_name):
            if preserve_label_state is not None:
                labels, confidence, dirty, *track_state = preserve_label_state
                if len(labels) == len(document.labels) and len(confidence) == len(document.confidence):
                    document.labels = labels.copy()
                    document.confidence = confidence.copy()
                    if len(track_state) in (6, 10):
                        engagement_labels = track_state[0]
                        engagement_confidence = track_state[1]
                        engagement_source = track_state[2]
                        if len(track_state) == 10:
                            (
                                engagement_review_status,
                                engagement_human_confidence,
                                stability_labels,
                                stability_confidence,
                                stability_source,
                                stability_review_status,
                                stability_human_confidence,
                            ) = track_state[3:]
                        else:
                            (
                                stability_labels,
                                stability_confidence,
                                stability_source,
                            ) = track_state[3:]
                            engagement_review_status = None
                            engagement_human_confidence = None
                            stability_review_status = None
                            stability_human_confidence = None
                        if len(engagement_labels) == len(document.engagement_labels):
                            document.engagement_labels = engagement_labels.copy()
                            document.engagement_confidence = engagement_confidence.copy()
                            document.engagement_source = engagement_source.copy()
                            document.stability_labels = stability_labels.copy()
                            document.stability_confidence = stability_confidence.copy()
                            document.stability_source = stability_source.copy()
                            if engagement_review_status is not None:
                                document.engagement_review_status = engagement_review_status.copy()
                                document.engagement_human_confidence = engagement_human_confidence.copy()
                                document.stability_review_status = stability_review_status.copy()
                                document.stability_human_confidence = stability_human_confidence.copy()
                    else:
                        from labeling_tool.label_schema import (
                            migrate_legacy_labels_to_tracks,
                        )

                        tracks = migrate_legacy_labels_to_tracks(document.labels, document.confidence)
                        document.engagement_labels = tracks.engagement
                        document.engagement_confidence = tracks.engagement_confidence
                        document.engagement_source = tracks.engagement_source
                        document.stability_labels = tracks.stability
                        document.stability_confidence = tracks.stability_confidence
                        document.stability_source = tracks.stability_source
                    document.dirty = bool(dirty)

            self.document = document
            active_page = self._current_edit_page() or self.dashboard_page
            for page in self._edit_pages():
                page.set_document(
                    document,
                    refresh_view=active_page is page or self._is_visible_floating_page(page),
                )
            self.media_page.set_file_path(document.file_path)
            self.info_page.set_document(document)
            if self.signal_pipeline_page is not None:
                self.signal_pipeline_page.set_document(
                    document,
                    refresh_view=self.tabs.currentWidget() is self.signal_pipeline_page,
                )
            # The project and filters are unchanged while opening a file. Move
            # only the current-row marker; rebuilding all file rows performs
            # avoidable annotation I/O and can dominate the load time.
            self.files_page.set_current_index(self.file_index)
            self._refresh_developer_pages()
            if preserve_selection is not None:
                start, end = preserve_selection
                n_samples = len(document.signal_x)
                start = int(max(0, min(start, max(0, n_samples - 1))))
                end = int(max(start + 1, min(end, n_samples)))
                selection = (start, end)
                for page in self._edit_pages():
                    if active_page is page or self._is_visible_floating_page(page):
                        page.set_selection(
                            selection,
                            emit_signal=False,
                            guard_large_selection=False,
                        )
                    else:
                        page.set_selection_state(selection)
            self._sync_selection("dashboard", self.dashboard_page.get_selection())
            self._update_selection_interval_status()
            if self._is_segment_statistics_visible():
                self._refresh_segment_statistics_view()
            self._preload_metric_timeline_in_background()
            self._update_window_title()
            self._update_toolbar_state()

    def _preload_metric_timeline_in_background(self) -> None:
        """Precompute the primary Metrics tab without switching to it."""

        if self.document is None or not is_metric_timeline_background_load_enabled():
            return
        if self.tabs.currentWidget() is self.metric_timeline_page:
            return
        self.metric_timeline_page.preload_metric_timeline()

    def _reload_current_document(self) -> None:
        if self.document is None:
            return

        current_tab = self.tabs.currentWidget()
        file_path = self.document.file_path
        preserve_selection = self.dashboard_page.get_selection()
        preserve_label_state = (
            self.document.labels.copy(),
            self.document.confidence.copy(),
            self.document.dirty,
            self.document.engagement_labels.copy(),
            self.document.engagement_confidence.copy(),
            self.document.engagement_source.copy(),
            self.document.engagement_review_status.copy(),
            self.document.engagement_human_confidence.copy(),
            self.document.stability_labels.copy(),
            self.document.stability_confidence.copy(),
            self.document.stability_source.copy(),
            self.document.stability_review_status.copy(),
            self.document.stability_human_confidence.copy(),
        )

        try:
            with UiOperationTimer("Reload file", detail=os.path.basename(file_path)) as timer:
                document = self._load_document_with_feedback(file_path, action_label="Reloading file")
                self._apply_document(
                    document,
                    preserve_selection=preserve_selection,
                    preserve_label_state=preserve_label_state,
                )
        except MeasurementLoadCanceled:
            self.statusBar().showMessage(f"Reload canceled: {os.path.basename(file_path)}")
            return
        except Exception as exc:
            QtWidgets.QMessageBox.critical(
                self,
                "File Could Not Be Reloaded",
                f"{os.path.basename(file_path)}\n\n{exc}",
            )
            return

        self.tabs.setCurrentWidget(current_tab)
        self.statusBar().showMessage(
            f"Metadata reloaded: {document.file_name} ({format_elapsed_ms(timer.elapsed_ms)})"
        )

    def _info_page_has_pending_changes(self) -> bool:
        return bool(
            self.document is not None
            and hasattr(self, "info_page")
            and self.info_page.has_pending_changes()
        )

    def _resolve_info_page_pending_changes(self, *, context: str) -> bool:
        if not self._info_page_has_pending_changes():
            return True

        labels = self.info_page.pending_change_labels()
        label_text = "\n".join(f"- {label}" for label in labels) if labels else "- Info page fields"
        context_text = (
            "Apply them before saving, discard them and save without them, or cancel the save."
            if str(context) == "save"
            else "Apply them before leaving, discard them, or cancel and stay on the Info page."
        )

        dialog = QtWidgets.QMessageBox(self)
        dialog.setIcon(QtWidgets.QMessageBox.Warning)
        dialog.setWindowTitle("Pending Info Changes")
        dialog.setText(f"The Info page has pending changes for {self.document.file_name}.")
        dialog.setInformativeText(f"{label_text}\n\n{context_text}")
        apply_button = dialog.addButton("Apply Changes", QtWidgets.QMessageBox.AcceptRole)
        discard_button = dialog.addButton("Discard", QtWidgets.QMessageBox.DestructiveRole)
        cancel_button = dialog.addButton("Cancel", QtWidgets.QMessageBox.RejectRole)
        dialog.setDefaultButton(apply_button)
        dialog.exec()

        clicked = dialog.clickedButton()
        if clicked is cancel_button:
            self.statusBar().showMessage("Canceled: pending Info changes were kept.")
            return False
        if clicked is discard_button:
            self.info_page.discard_pending_changes()
            self._update_toolbar_state()
            return True

        if self.info_page.apply_pending_changes():
            self._update_toolbar_state()
            return True
        self.statusBar().showMessage("Canceled: pending Info changes were not applied.")
        return False

    def _maybe_save_changes(self) -> bool:
        if not self._resolve_info_page_pending_changes(context="leave"):
            return False
        if self.document is None or not self.document.dirty:
            return True
        result = QtWidgets.QMessageBox.question(
            self,
            "Unsaved Changes",
            f"There are unsaved changes for {self.document.file_name}.\nSave?",
            QtWidgets.QMessageBox.Save | QtWidgets.QMessageBox.Discard | QtWidgets.QMessageBox.Cancel,
            QtWidgets.QMessageBox.Save,
        )
        if result == QtWidgets.QMessageBox.Cancel:
            return False
        if result == QtWidgets.QMessageBox.Save:
            return self._save_current_document()
        return True

    def _maybe_apply_unknown_engagement_save_fill(self) -> bool:
        if self.document is None:
            return True
        if allows_incomplete_label_save(self.document):
            return True
        if not is_auto_fill_unknown_engagement_on_save_enabled():
            return True

        summary = summarize_unknown_engagement_save_fill(self.document)
        if int(summary.get("total_samples", 0)) <= 0:
            return True

        result = QtWidgets.QMessageBox.question(
            self,
            "Fill Remaining Unknown Process State",
            (
                f"{self.document.file_name}\n\n"
                "Some process samples are still Unknown and have no stability label. "
                "Apply the saved setting now?\n\n"
                f"- {summary['air_cut_intervals']} intervals "
                f"({summary['air_cut_samples']} samples) -> Air Cut"
            ),
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
            QtWidgets.QMessageBox.Yes,
        )
        if result != QtWidgets.QMessageBox.Yes:
            self.statusBar().showMessage("Save canceled: remaining Unknown process state was not changed.")
            return False

        apply_unknown_engagement_save_fill(self.document)
        self._refresh_label_views()
        self.statusBar().showMessage("Remaining Unknown process state filled before saving.")
        return True

    def _maybe_warn_unreviewed_auto_labels(self) -> bool:
        if self.document is None:
            return True
        if allows_incomplete_label_save(self.document):
            return True
        summary = summarize_unreviewed_auto_labels(self.document)
        if int(summary.get("total_samples", 0)) <= 0:
            return True

        dialog = QtWidgets.QMessageBox(self)
        dialog.setIcon(QtWidgets.QMessageBox.Warning)
        dialog.setWindowTitle("Unreviewed Auto Labels")
        dialog.setText(
            f"{self.document.file_name} still contains automatic label proposals "
            "that have not been reviewed by a human."
        )
        dialog.setInformativeText(
            "Saving does not confirm these labels. They remain marked as "
            "heuristic_auto / unreviewed and the label set remains a draft.\n\n"
            f"Process: {summary['process_intervals']} intervals "
            f"({summary['process_samples']} samples)\n"
            f"Stability: {summary['stability_intervals']} intervals "
            f"({summary['stability_samples']} samples)"
        )
        save_button = dialog.addButton(
            "Save as Draft",
            QtWidgets.QMessageBox.AcceptRole,
        )
        review_button = dialog.addButton(
            "Review First",
            QtWidgets.QMessageBox.RejectRole,
        )
        dialog.setDefaultButton(review_button)
        dialog.exec()
        if dialog.clickedButton() is save_button:
            return True

        track = (
            "stability"
            if int(summary["stability_samples"]) > 0
            else "engagement"
        )
        self.tabs.setCurrentWidget(self.dashboard_page)
        self.dashboard_page._set_active_label_track(track)
        self.dashboard_page._jump_to_next_review_item()
        self.statusBar().showMessage(
            "Save canceled. Review the highlighted automatic label proposals first."
        )
        return False

    def _save_current_document(self) -> bool:
        if self.document is None:
            return True
        if not self._resolve_info_page_pending_changes(context="save"):
            return False
        if not self._maybe_apply_unknown_engagement_save_fill():
            return False
        if not self._maybe_warn_unreviewed_auto_labels():
            return False
        try:
            with UiOperationTimer("Save label set", detail=self.document.file_name) as timer:
                save_measurement_document(
                    self.document,
                    data_dir=self.data_dir,
                    output_dir=self.export_dir,
                )
        except ValueError as exc:
            QtWidgets.QMessageBox.warning(
                self,
                "Save Not Possible",
                f"{self.document.file_name}\n\n{exc}",
            )
            self.statusBar().showMessage(
                f"Save blocked: {self.document.file_name} is not fully labeled."
            )
            return False
        except Exception as exc:
            QtWidgets.QMessageBox.critical(
                self,
                "Save Failed",
                f"{self.document.file_name}\n\n{exc}",
            )
            return False
        self._on_document_dirty_changed(False)
        self.statusBar().showMessage(
            f"Saved: {self.document.file_name} ({format_elapsed_ms(timer.elapsed_ms)})"
        )
        self.files_page.refresh_saved_annotation_metadata()
        return True

    def _save_and_advance(self) -> bool:
        if not self._save_current_document():
            return False
        target_index = self.files_page.adjacent_visible_file_index(self.file_index, 1)
        if target_index is None or int(target_index) == int(self.file_index):
            self.statusBar().showMessage("Saved. No next visible file to load.")
            self._update_toolbar_state()
            return True
        if self._load_file_at(target_index, allow_cancel=False):
            self.tabs.setCurrentWidget(self.dashboard_page)
        return True

    def _confirm_long_operation(self, title: str, count: int, action: str) -> bool:
        """Warn before a blocking batch so it is not triggered by accident."""
        if count <= 0:
            return False
        answer = QtWidgets.QMessageBox.question(
            self,
            title,
            f"{action} {count} file(s)?\n\nThis can take a while, and the "
            "application stays busy until it finishes. You can cancel from the "
            "progress dialog.",
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.Cancel,
            QtWidgets.QMessageBox.Cancel,
        )
        return answer == QtWidgets.QMessageBox.Yes

    def _scan_all_files(self) -> None:
        if self.active_project_key is None:
            self.statusBar().showMessage("Select a project before scanning files.")
            self._show_start_projects()
            return
        if not self.file_list:
            return
        if not self._confirm_long_operation(
            "Scan Files", len(self.file_list), "Scan"
        ):
            return
        progress_width = 720
        label_max_width = 560
        progress = QtWidgets.QProgressDialog(
            "Scanning Files ...",
            "Cancel",
            0,
            len(self.file_list),
            self,
        )
        progress.setWindowTitle("File Scan")
        progress.setWindowModality(QtCore.Qt.WindowModal)
        progress.setMinimumWidth(progress_width)
        progress.setMaximumWidth(progress_width)
        progress.show()

        progress_label = progress.findChild(QtWidgets.QLabel)
        if progress_label is not None:
            progress_label.setWordWrap(False)
            progress_label.setMinimumWidth(label_max_width)
            progress_label.setMaximumWidth(label_max_width)

        def format_progress_label(idx: int, total: int, file_path: str) -> str:
            prefix = f"Scanning {idx}/{total}: "
            metrics = QtGui.QFontMetrics(progress.font())
            available = max(80, label_max_width - metrics.horizontalAdvance(prefix))
            file_name = os.path.basename(file_path)
            file_name = metrics.elidedText(file_name, QtCore.Qt.ElideMiddle, available)
            return prefix + file_name

        scan_canceled = False
        with UiOperationTimer("File Scan", detail=f"{len(self.file_list)} Files") as timer:
            for idx, file_path in enumerate(self.file_list, start=1):
                if progress.wasCanceled():
                    scan_canceled = True
                    break
                try:
                    entry = build_scan_entry(
                        file_path,
                        metadata_cache=self._metadata_cache,
                        machine_cache=self._machine_cache,
                        label_stats_cache=self._label_stats_cache,
                        output_dir=self.export_dir,
                        data_dir=self.data_dir,
                    )
                except Exception as exc:
                    entry = {"status": "error", "error": str(exc)}
                set_scan_cache_entry(self.file_status_cache, file_path, entry)
                progress.setValue(idx)
                progress.setLabelText(format_progress_label(idx, len(self.file_list), file_path))
                QtWidgets.QApplication.processEvents()

            save_scan_cache(self.cache_file, self.file_status_cache)
            self.files_page.refresh()
            self._refresh_developer_pages()

        if scan_canceled:
            self.statusBar().showMessage(
                f"File scan canceled ({format_elapsed_ms(timer.elapsed_ms)})."
            )
            return
        self.statusBar().showMessage(
            f"File scan completed ({format_elapsed_ms(timer.elapsed_ms)})."
        )

    def _precompute_ml_labels(self) -> None:
        """Run ML inference for every file once to warm the feature cache.

        Opening a file and re-decoding after a post-processing change then reuse
        the cached features instead of re-extracting them. Nothing is written to
        the saved labels or the model bundle -- only the feature cache is filled.
        """
        if self.active_project_key is None:
            self.statusBar().showMessage(
                "Select a project before precomputing ML labels."
            )
            self._show_start_projects()
            return
        files = self.files_page.visible_file_paths()
        if not files:
            self.statusBar().showMessage("No files are shown to precompute.")
            return
        if not self._confirm_long_operation(
            "Precompute ML labels", len(files), "Precompute ML labels for the shown"
        ):
            return
        from labeling_tool.ui.document_loader import (
            load_measurement_document,
        )
        from labeling_tool.services.label_source_engine import (
            build_live_source_id,
            resolve_label_source,
        )

        ml_source_id = build_live_source_id("ml_default")
        progress = QtWidgets.QProgressDialog(
            "Precomputing ML labels ...",
            "Cancel",
            0,
            len(files),
            self,
        )
        progress.setWindowTitle("Precompute ML labels")
        progress.setWindowModality(QtCore.Qt.WindowModal)
        progress.setMinimumWidth(720)
        progress.show()

        def _load_and_resolve(fp: str, overrides: dict) -> None:
            document = load_measurement_document(
                fp,
                data_dir=self.data_dir,
                output_dir=self.export_dir,
                metadata_overrides=overrides or None,
            )
            resolve_label_source(document, ml_source_id)

        def _attempt(fp: str, overrides: dict, store_key: str | None) -> bool:
            try:
                _load_and_resolve(fp, overrides)
            except Exception as exc:  # noqa: BLE001 - one bad file must not stop the batch
                logger.warning("ML precompute skipped %s: %s", fp, exc)
                return False
            if store_key is not None and overrides:
                self._temporary_measurement_metadata[store_key] = dict(overrides)
            return True

        done = 0
        skipped = 0
        skipped_metadata = 0
        canceled = False
        # Defaults entered once when a file's metadata cannot be resolved by
        # encoder / machine default / file name, then reused for the rest of the
        # batch so the user is not asked again for every file.
        metadata_defaults: dict = {}
        metadata_prompted = False
        metadata_declined = False
        with UiOperationTimer(
            "ML precompute", detail=f"{len(files)} Files"
        ) as timer:
            for idx, file_path in enumerate(files, start=1):
                if progress.wasCanceled():
                    canceled = True
                    break
                progress.setLabelText(
                    f"Precomputing {idx}/{len(files)}: "
                    f"{os.path.basename(file_path)}"
                )
                metadata_key = os.path.abspath(file_path)
                per_file = dict(
                    self._temporary_measurement_metadata.get(metadata_key, {})
                )
                try:
                    _load_and_resolve(file_path, per_file)
                    done += 1
                except MeasurementMetadataConfirmationRequired as exc:
                    if not exc.missing_fields:
                        # Values were resolved (e.g. from the file name); only a
                        # confirmation is required. Accept them automatically in a
                        # batch instead of asking for every file.
                        auto = {
                            field: value
                            for field, value in exc.suggested_values.items()
                            if value is not None
                        }
                        if _attempt(file_path, {**auto, **per_file}, None):
                            done += 1
                        else:
                            skipped += 1
                    else:
                        # Metadata truly missing. Prompt once for default values,
                        # then reuse them for every remaining under-specified file.
                        if not metadata_prompted and not metadata_declined:
                            values = request_temporary_measurement_metadata(self, exc)
                            metadata_prompted = True
                            if values is None:
                                metadata_declined = True
                            else:
                                metadata_defaults = dict(values)
                        if metadata_declined:
                            skipped += 1
                            skipped_metadata += 1
                        elif _attempt(
                            file_path, {**metadata_defaults, **per_file}, metadata_key
                        ):
                            done += 1
                        else:
                            skipped += 1
                            skipped_metadata += 1
                except Exception as exc:  # noqa: BLE001 - one bad file must not stop the batch
                    logger.warning("ML precompute skipped %s: %s", file_path, exc)
                    skipped += 1
                progress.setValue(idx)
                QtWidgets.QApplication.processEvents()

        if canceled:
            self.statusBar().showMessage(
                f"ML precompute canceled after {done} file(s) "
                f"({format_elapsed_ms(timer.elapsed_ms)})."
            )
            return
        metadata_note = (
            f", {skipped_metadata} for missing metadata" if skipped_metadata else ""
        )
        self.statusBar().showMessage(
            f"ML labels precomputed: {done} file(s) cached, {skipped} skipped"
            f"{metadata_note} ({format_elapsed_ms(timer.elapsed_ms)})."
        )

    def _reset_document_context(self) -> None:
        self.document = None
        for page in self._edit_pages():
            page.set_document(None)
        for page in self._all_floating_edit_pages():
            if page not in self._edit_pages():
                page.set_document(None)
        self.media_page.set_file_path(None)
        self.info_page.set_document(None)
        if self.signal_pipeline_page is not None:
            self.signal_pipeline_page.set_document(None)
        self._refresh_developer_pages()
        self._refresh_segment_statistics_view()
        self._update_selection_interval_status()

    def _change_working_directory(self, selected_dir: str) -> None:
        normalized_dir = os.path.abspath(os.path.expanduser(str(selected_dir or "").strip()))
        if not normalized_dir:
            return
        if normalized_dir == os.path.abspath(self.data_dir):
            self.settings_page.set_context(
                data_dir=self.data_dir,
                label_export_dir=self.label_workspace_dir,
            )
            self.statusBar().showMessage("Measurement data root unchanged.")
            return
        if not os.path.isdir(normalized_dir):
            QtWidgets.QMessageBox.warning(
                self,
                "Invalid Measurement Data Root",
                f"The selected folder does not exist:\n{normalized_dir}",
            )
            return
        root_error = get_dataset_root_validation_error(normalized_dir, allow_create=True)
        if root_error:
            QtWidgets.QMessageBox.warning(
                self,
                "Invalid Measurement Data Root",
                root_error,
            )
            return
        if not self._maybe_save_changes():
            self.files_page.set_context(
                file_list=self.file_list,
                current_index=self.file_index,
                metadata_cache=self._metadata_cache,
                machine_cache=self._machine_cache,
                label_stats_cache=self._label_stats_cache,
                file_status_cache=self.file_status_cache,
                export_dir=self.export_dir,
                data_dir=self.data_dir,
            )
            self.settings_page.set_context(
                data_dir=self.data_dir,
                label_export_dir=self.label_workspace_dir,
            )
            return

        old_data_dir = self.data_dir
        self.data_dir = normalized_dir
        ensure_dataset_manifest(self.data_dir)
        self.all_file_list = discover_measurement_files(self.data_dir)
        self.projects = scan_projects(
            self.data_dir,
            file_paths=self.all_file_list,
        )
        self.active_project_key = None
        set_active_project_key(None)
        self.file_list = []
        self.file_index = 0
        try:
            self._reset_document_context()
            self._initialize_startup_state()
        except Exception:
            self.data_dir = old_data_dir
            self.all_file_list = discover_measurement_files(self.data_dir)
            self.projects = scan_projects(
                self.data_dir,
                file_paths=self.all_file_list,
            )
            self.active_project_key = self._validated_active_project_key(get_active_project_key())
            self.file_list = self._files_for_active_project()
            self.file_index = 0
            self._initialize_startup_state()
            raise

        set_runtime_value("data_dir", self.data_dir)
        self.settings_page.set_context(
            data_dir=self.data_dir,
            label_export_dir=self.label_workspace_dir,
        )
        self._refresh_developer_pages()

        if self.all_file_list:
            self.statusBar().showMessage(
                f"Measurement data root changed: {self.data_dir} ({len(self.projects)} projects)"
            )
            return

        QtWidgets.QMessageBox.information(
            self,
            "No Files Found",
            f"No supported measurement files were found in the selected measurement data root:\n{self.data_dir}",
        )
        self.statusBar().showMessage(f"Measurement data root changed: {self.data_dir} (no files)")

    def _on_document_dirty_changed(self, dirty: bool) -> None:
        if self.document is not None:
            self.document.dirty = dirty
        for page in self._edit_pages():
            refresh_save_state = getattr(page, "refresh_save_state_indicator", None)
            if callable(refresh_save_state):
                refresh_save_state()
        self._update_window_title()
        self._update_toolbar_state()
        # Editing pages already refresh the affected label range and overlays.
        # A dirty-state notification must not trigger another complete dashboard
        # refresh (FFT, spectrogram, orbit, and label overlays) synchronously.
        if self._is_segment_statistics_visible():
            self._refresh_segment_statistics_view()

    def _selection_status_page(self) -> QtWidgets.QWidget:
        current = self.tabs.currentWidget() if hasattr(self, "tabs") else None
        if current in self._edit_pages():
            return current
        return self.dashboard_page

    def _update_selection_interval_status(
        self,
        selection: tuple[int, int] | None = None,
    ) -> None:
        label = getattr(self, "selection_interval_status_label", None)
        if label is None:
            return
        if self.document is None:
            label.clear()
            label.setToolTip("No measurement loaded.")
            return

        page = self._selection_status_page()
        if not bool(getattr(page, "selection_active", True)):
            label.setText("Interval: -")
            label.setToolTip("No active selected interval.")
            return

        if selection is None:
            selection = tuple(getattr(page, "current_selection", self.dashboard_page.get_selection()))
        start_idx, end_idx = selection
        sample_count = max(0, int(end_idx) - int(start_idx))
        fs = float(getattr(self.document, "fs", 0.0) or 0.0)
        if sample_count <= 0 or fs <= 0.0:
            label.setText("Interval: -")
            label.setToolTip("Selected interval duration is unavailable.")
            return

        duration_s = sample_count / fs
        label.setText(f"Interval: {duration_s:.4f} s")
        label.setToolTip(
            f"Selected interval duration: {duration_s:.6f} s ({sample_count} samples)."
        )

    def _sync_selection(self, source: str, selection: tuple[int, int]) -> None:
        if self._selection_syncing:
            return
        active_page = self._current_edit_page() or self.dashboard_page
        self._selection_syncing = True
        try:
            for source_name, page in self._edit_page_sources().items():
                if source == source_name:
                    continue
                if active_page is page or self._is_visible_floating_page(page):
                    page.set_selection(
                        selection,
                        emit_signal=False,
                        guard_large_selection=False,
                    )
                else:
                    page.set_selection_state(selection)
            self._sync_signal_pipeline_selection(source, selection)
        finally:
            self._selection_syncing = False
        self._update_selection_interval_status(selection)
        if self._is_segment_statistics_visible():
            source_page = self._edit_page_sources().get(source)
            self._refresh_segment_statistics_view(source_page)

    def _sync_signal_pipeline_selection(self, source: str, selection: tuple[int, int]) -> None:
        """Keep the developer-only Signal Pipeline page on the global selection.

        It is not a full edit page, so it is synced alongside them: redraw it when it
        is the visible tab, otherwise just store the selection cheaply.
        """
        if source == "signal_pipeline" or not is_developer_mode():
            return
        page = self.signal_pipeline_page
        if page is None:
            return
        if self.tabs.currentWidget() is page:
            page.set_selection(selection, emit_signal=False, guard_large_selection=False)
        else:
            page.set_selection_state(selection)

    def _refresh_label_views(self) -> None:
        if self.document is None:
            return
        # Every edit page renders the same in-memory label arrays, but each
        # caches its own label segments for painting.  Drop those caches on
        # all pages — including hidden ones — otherwise a later tab switch
        # repaints pre-edit labels.  Invalidation only clears small dicts;
        # the expensive redraw stays limited to the visible pages below and
        # happens for hidden pages on their tab-switch refresh.
        for page in (
            *self._primary_edit_page_sources().values(),
            *self._all_floating_edit_pages(),
        ):
            invalidate = getattr(page, "invalidate_label_render_caches", None)
            if callable(invalidate):
                invalidate()
        refreshed: set[int] = set()
        current_page = self._current_edit_page() or self.dashboard_page
        current_page.refresh()
        update_history_buttons = getattr(current_page, "_update_undo_buttons", None)
        if callable(update_history_buttons):
            update_history_buttons()
        refreshed.add(id(current_page))
        for page in self._floating_edit_page_sources().values():
            if id(page) in refreshed:
                continue
            page.refresh()
            update_history_buttons = getattr(page, "_update_undo_buttons", None)
            if callable(update_history_buttons):
                update_history_buttons()
            refreshed.add(id(page))
        # Hidden tab pages share the same document history as visible views.
        # Their plots stay lazy, but their local Undo/Redo buttons must already
        # be correct when the user switches to them.
        for page in self._edit_pages():
            if id(page) in refreshed:
                continue
            update_history_buttons = getattr(page, "_update_undo_buttons", None)
            if callable(update_history_buttons):
                update_history_buttons()
        self._update_toolbar_state()

    def _sync_fft_reference_views(self) -> None:
        self.dashboard_page.sync_fft_reference_state(refresh_plots=True)
        self.analysis_page.sync_fft_reference_state(refresh_plots=True)
        for page in self._floating_edit_page_sources().values():
            if hasattr(page, "sync_fft_reference_state"):
                page.sync_fft_reference_state(refresh_plots=True)

    def _on_tab_changed(self, _index: int) -> None:
        if self._tab_change_guard:
            self._last_current_tab_widget = self.tabs.currentWidget()
            return
        previous = self._last_current_tab_widget
        current = self.tabs.currentWidget()
        if (
            previous is self.info_page
            and current is not self.info_page
            and self._info_page_has_pending_changes()
        ):
            if not self._resolve_info_page_pending_changes(context="leave"):
                self._tab_change_guard = True
                try:
                    self.tabs.setCurrentWidget(self.info_page)
                finally:
                    self._tab_change_guard = False
                self._last_current_tab_widget = self.info_page
                self._update_toolbar_state()
                return
            current = self.tabs.currentWidget()
        self._last_current_tab_widget = current
        if self._is_segment_statistics_visible():
            self.hide_segment_statistics()
        if current in self._edit_pages() and self.document is not None:
            if current is self.dashboard_page:
                current.refresh()
            else:
                current.set_selection(
                    self.dashboard_page.get_selection(),
                    emit_signal=False,
                    guard_large_selection=False,
                )
                current.refresh()
        elif (
            self.signal_pipeline_page is not None
            and current is self.signal_pipeline_page
            and self.document is not None
        ):
            # Linked selection: show whatever the labeling pages currently have.
            self.signal_pipeline_page.set_selection(
                self.dashboard_page.get_selection(),
                emit_signal=False,
                guard_large_selection=False,
            )
        elif current is self.media_page:
            self.media_page.refresh()
        elif current is self.diagnostics_page:
            self._refresh_diagnostics_page()
        elif current is self.label_json_page:
            self._refresh_label_json_page()
        self._update_toolbar_state()
        self._update_selection_interval_status()

    def _on_start_stack_changed(self, _index: int) -> None:
        if self._is_segment_statistics_visible():
            self.hide_segment_statistics()

    def _update_window_title(self) -> None:
        project_name = self._active_project_display_name() if self.active_project_key else "No Project"
        self.setWindowTitle(
            _format_main_window_title(
                project_name=project_name,
                file_count=len(self.file_list),
                file_index=self.file_index if self.document is not None else None,
                file_name=self.document.file_name if self.document is not None else None,
                dirty=bool(self.document.dirty) if self.document is not None else False,
            )
        )

    def _current_edit_page(self):
        current = self.tabs.currentWidget()
        if current in self._edit_pages():
            return current
        return None

    def _trigger_undo(self) -> None:
        page = self._current_edit_page()
        if page is not None:
            page.undo()
            self._update_toolbar_state()

    def _trigger_redo(self) -> None:
        page = self._current_edit_page()
        if page is not None:
            page.redo()
            self._update_toolbar_state()

    def _update_toolbar_state(self) -> None:
        page = self._current_edit_page()
        has_document = self.document is not None
        is_dirty = bool(has_document and self.document.dirty)
        info_pending = bool(has_document and self._info_page_has_pending_changes())
        previous_visible_index = (
            self.files_page.adjacent_visible_file_index(self.file_index, -1)
            if has_document
            else None
        )
        next_visible_index = (
            self.files_page.adjacent_visible_file_index(self.file_index, 1)
            if has_document
            else None
        )
        self.action_prev.setEnabled(
            bool(
                has_document
                and previous_visible_index is not None
                and int(previous_visible_index) != int(self.file_index)
            )
        )
        self.action_next.setEnabled(
            bool(
                has_document
                and next_visible_index is not None
                and int(next_visible_index) != int(self.file_index)
            )
        )
        self.file_set_button.setEnabled(bool(self.file_list))
        self.action_undo.setEnabled(bool(page is not None and page.can_undo()))
        self.action_redo.setEnabled(bool(page is not None and page.can_redo()))
        self.action_save.setEnabled(bool(is_dirty or info_pending))
        self.action_save_next.setEnabled(
            bool(
                has_document
                and next_visible_index is not None
                and int(next_visible_index) != int(self.file_index)
            )
        )

    def closeEvent(self, event) -> None:  # noqa: N802
        if not self._maybe_save_changes():
            event.ignore()
            return
        if self.ml_page.has_running_operation():
            answer = QtWidgets.QMessageBox.question(
                self,
                "Cancel ML Operation and Exit?",
                "An ML training or analysis process is still running. "
                "Exiting will cancel it; complete atomic artifacts are retained.\n\n"
                "Cancel the ML operation and exit?",
                QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.Cancel,
                QtWidgets.QMessageBox.Cancel,
            )
            if answer != QtWidgets.QMessageBox.Yes:
                event.ignore()
                return
            self.ml_page.shutdown_runner()
        # Background threads must finish before Qt tears down the process;
        # destroying a running QThread is a crash. The window hides
        # immediately, a small dialog waits for the remaining computations.
        manager = get_background_task_manager()
        if manager.has_running_tasks():
            self.hide()
            wait_for_background_tasks_on_exit(manager)
        event.accept()

    def _is_segment_statistics_side_visible(self) -> bool:
        return bool(
            hasattr(self, "segment_stats_side_panel")
            and self.segment_stats_side_panel is not None
            and self.segment_stats_side_panel.isVisible()
        )

    def _get_segment_statistics_dialog(self):
        dialog = getattr(self, "_segment_stats_dialog", None)
        if isinstance(dialog, QtWidgets.QDialog):
            return dialog
        return None

    def _is_segment_statistics_dialog_visible(self) -> bool:
        dialog = self._get_segment_statistics_dialog()
        return bool(dialog is not None and dialog.isVisible())

    def _is_segment_statistics_visible(self) -> bool:
        return self._is_segment_statistics_side_visible() or self._is_segment_statistics_dialog_visible()

    def _close_page_segment_statistics_dialogs(self) -> None:
        for current_page in self._edit_pages():
            close_segment_statistics_dialog(current_page)

    def _set_segment_statistics_side_visible(self, visible: bool) -> None:
        if visible:
            self.segment_stats_side_panel.show()
            QtCore.QTimer.singleShot(0, self._restore_segment_statistics_side_width)
            return

        if self._is_segment_statistics_side_visible():
            sizes = self.central_splitter.sizes()
            if len(sizes) >= 2 and sizes[1] > 0:
                self.segment_stats_side_width = max(
                    self.segment_stats_side_panel.minimumWidth(),
                    int(sizes[1]),
                )
        self.segment_stats_side_panel.hide()
        self.central_splitter.setSizes([max(1, self.width()), 0])

    def _restore_segment_statistics_side_width(self) -> None:
        if not self._is_segment_statistics_side_visible():
            return
        total_width = sum(self.central_splitter.sizes())
        if total_width <= 0:
            total_width = max(self.central_splitter.width(), self.width())
        min_width = self.segment_stats_side_panel.minimumWidth()
        preferred_width = max(min_width, int(self.segment_stats_side_width))
        max_reasonable_width = max(min_width, total_width - 480)
        right_width = min(preferred_width, max_reasonable_width)
        if right_width < min_width:
            right_width = min_width
        left_width = max(1, total_width - right_width)
        self.central_splitter.setSizes([left_width, right_width])

    def _on_central_splitter_moved(self, _pos: int, _index: int) -> None:
        if not self._is_segment_statistics_side_visible():
            return
        sizes = self.central_splitter.sizes()
        if len(sizes) >= 2 and sizes[1] > 0:
            self.segment_stats_side_width = max(
                self.segment_stats_side_panel.minimumWidth(),
                int(sizes[1]),
            )

    def hide_segment_statistics(self) -> None:
        self._set_segment_statistics_side_visible(False)
        close_segment_statistics_dialog(self)
        self._close_page_segment_statistics_dialogs()

    def toggle_segment_statistics_for_page(self, page=None) -> None:
        if self._is_segment_statistics_visible():
            self.hide_segment_statistics()
            return
        self.show_segment_statistics_for_page(page, floating=False)

    def toggle_comparison_statistics_for_page(self, page=None) -> None:
        current_widget = (
            self.segment_stats_stack.currentWidget()
            if hasattr(self, "segment_stats_stack")
            else None
        )
        if self._is_segment_statistics_side_visible() and current_widget is self.comparison_stats_view:
            self.hide_segment_statistics()
            return
        self.show_comparison_statistics_for_page(page)

    def toggle_files_statistics_for_page(self, page=None) -> None:
        current_widget = (
            self.segment_stats_stack.currentWidget()
            if hasattr(self, "segment_stats_stack")
            else None
        )
        if self._is_segment_statistics_side_visible() and current_widget is self.files_stats_view:
            self.hide_segment_statistics()
            return
        self.show_files_statistics_for_page(page)

    def show_files_statistics_for_page(self, page=None) -> None:
        close_segment_statistics_dialog(self)
        self._close_page_segment_statistics_dialogs()
        self.segment_stats_stack.setCurrentWidget(self.files_stats_view)
        self.segment_stats_title_label.setText("File Statistics")
        self._set_segment_statistics_side_visible(True)
        self.refresh_files_statistics_for_page(page)

    def refresh_files_statistics_for_page(self, page=None) -> None:
        if not hasattr(self, "files_stats_view"):
            return
        target_page = page if hasattr(page, "files_statistics_markdown") else self.files_page
        if not hasattr(target_page, "files_statistics_markdown"):
            self.files_stats_view.set_markdown("No file statistics available.")
            return
        self.files_stats_view.set_markdown(target_page.files_statistics_markdown())
        self.segment_stats_title_label.setText("File Statistics")

    def show_comparison_statistics_for_page(self, page=None) -> None:
        close_segment_statistics_dialog(self)
        self._close_page_segment_statistics_dialogs()
        self.segment_stats_stack.setCurrentWidget(self.comparison_stats_view)
        self.segment_stats_title_label.setText("Comparison Statistics")
        self._set_segment_statistics_side_visible(True)
        self.refresh_comparison_statistics_for_page(page)

    def refresh_comparison_statistics_for_page(self, page=None) -> None:
        if not hasattr(self, "comparison_stats_view"):
            return
        target_page = page if hasattr(page, "comparison_statistics_context") else self.comparison_page
        if not hasattr(target_page, "comparison_statistics_context"):
            self.comparison_stats_view.set_context([], fs=1.0, label_track="stability")
            return
        sources, fs, label_track = target_page.comparison_statistics_context()
        self.comparison_stats_view.set_context(sources, fs=fs, label_track=label_track)
        self.segment_stats_title_label.setText("Comparison Statistics")

    def show_segment_statistics_for_page(self, page=None, *, floating: bool | None = None) -> None:
        if floating is None:
            floating = self._is_segment_statistics_dialog_visible()

        self._refresh_segment_statistics_view(page)
        self._close_page_segment_statistics_dialogs()

        if floating:
            self._set_segment_statistics_side_visible(False)
            target_page, selection, page_name = self._resolve_segment_statistics_target(page)
            dialog = show_segment_statistics_dialog(
                self,
                self.document,
                selection,
                label_track=self._resolve_segment_statistics_label_track(target_page),
                include_confidence_boundaries=self._resolve_segment_statistics_include_confidence_boundaries(
                    target_page
                ),
            )
            if dialog is not None:
                track_title = self._segment_statistics_track_title(target_page)
                dialog.setWindowTitle(f"Segment Statistics - {page_name} - {track_title}")
                dialog.raise_()
                dialog.activateWindow()
            return

        close_segment_statistics_dialog(self)
        self._set_segment_statistics_side_visible(True)
        self._refresh_segment_statistics_view(page)

    def _resolve_segment_statistics_target(self, page=None):
        target_page = page if page in self._edit_pages() else self._current_edit_page()
        if target_page is None:
            target_page = self.dashboard_page
        selection = (
            target_page.get_selection()
            if hasattr(target_page, "get_selection")
            else self.dashboard_page.get_selection()
        )
        page_name = {
            self.dashboard_page: "Dashboard",
            self.metric_timeline_page: "Metric Timeline",
            self.analysis_page: "Analysis",
            self.comparison_page: "Comparison",
        }.get(target_page, "Dashboard")
        return target_page, selection, page_name

    def _resolve_segment_statistics_label_track(self, page=None) -> str:
        target_page, _selection, _page_name = self._resolve_segment_statistics_target(page)
        if target_page is not None and hasattr(target_page, "get_active_label_track"):
            return str(target_page.get_active_label_track())
        if target_page is not None and hasattr(target_page, "active_label_track"):
            return str(getattr(target_page, "active_label_track"))
        return "legacy"

    def _segment_statistics_track_title(self, page=None) -> str:
        track = self._resolve_segment_statistics_label_track(page)
        if track == "stability":
            return "Stability"
        if track == "engagement":
            return "Process"
        return "Labels"

    def _resolve_segment_statistics_include_confidence_boundaries(self, page=None) -> bool:
        target_page, _selection, _page_name = self._resolve_segment_statistics_target(page)
        if target_page is not None and hasattr(target_page, "_include_confidence_boundaries"):
            try:
                return bool(target_page._include_confidence_boundaries())
            except Exception:
                pass
        if target_page is not None and hasattr(target_page, "label_boundary_mode"):
            return label_boundary_confidence_kind(getattr(target_page, "label_boundary_mode", "")) is not None
        if hasattr(self.dashboard_page, "_include_confidence_boundaries"):
            try:
                return bool(self.dashboard_page._include_confidence_boundaries())
            except Exception:
                pass
        return True

    def _refresh_segment_statistics_view(self, page=None) -> None:
        # The Comparison page has its own dedicated stats view in the same
        # stacked panel. This refresh hook is fired on every selection change
        # (via _sync_selection), so blindly setting the stack back to the
        # dashboard SegmentStatisticsView would yank the user out of the
        # Comparison Statistics any time they click a row inside it. Route
        # to the comparison view whenever the target page is the comparison
        # page and a document is loaded.
        comparison_target = (
            page is self.comparison_page
            or (page is None and self._current_edit_page() is self.comparison_page)
        )
        if (
            comparison_target
            and self.document is not None
            and hasattr(self, "comparison_stats_view")
            and hasattr(self.comparison_page, "comparison_statistics_context")
        ):
            if hasattr(self, "segment_stats_stack"):
                self.segment_stats_stack.setCurrentWidget(self.comparison_stats_view)
            self.segment_stats_title_label.setText("Comparison Statistics")
            self.refresh_comparison_statistics_for_page(self.comparison_page)
            return

        if hasattr(self, "segment_stats_stack"):
            self.segment_stats_stack.setCurrentWidget(self.segment_stats_view)
        if self.document is None:
            self.segment_stats_view.set_context(
                None,
                (0, 0),
                label_track="legacy",
            )
            self.segment_stats_title_label.setText("Segment Statistics")
            refresh_segment_statistics_dialog(
                self,
                None,
                (0, 0),
                label_track="legacy",
            )
            dialog = self._get_segment_statistics_dialog()
            if dialog is not None:
                dialog.setWindowTitle("Segment Statistics")
            return
        target_page, selection, page_name = self._resolve_segment_statistics_target(page)
        label_track = self._resolve_segment_statistics_label_track(target_page)
        include_confidence_boundaries = self._resolve_segment_statistics_include_confidence_boundaries(target_page)
        track_title = self._segment_statistics_track_title(target_page)
        self.segment_stats_view.set_context(
            self.document,
            selection,
            label_track=label_track,
            include_confidence_boundaries=include_confidence_boundaries,
        )
        title = f"Segment Statistics - {page_name} - {track_title}"
        self.segment_stats_title_label.setText(title)
        refresh_segment_statistics_dialog(
            self,
            self.document,
            selection,
            label_track=label_track,
            include_confidence_boundaries=include_confidence_boundaries,
        )
        dialog = self._get_segment_statistics_dialog()
        if dialog is not None:
            dialog.setWindowTitle(title)

    def _on_segment_sidebar_segment_selected(self, start: int, end: int) -> None:
        target_page = self._current_edit_page() or self.dashboard_page
        if target_page is None or not hasattr(target_page, "set_selection"):
            return
        target_page.set_selection(
            (int(start), int(end)),
            emit_signal=True,
            guard_large_selection=False,
        )
        if hasattr(target_page, "setFocus"):
            target_page.setFocus(QtCore.Qt.OtherFocusReason)

    def _on_segment_sidebar_segments_selected(self, ranges) -> None:
        normalized = [
            (int(start), int(end))
            for start, end in ranges or []
            if int(end) > int(start)
        ]
        if not normalized:
            return
        target_page = self._current_edit_page() or self.dashboard_page
        if target_page is None:
            return
        if hasattr(target_page, "set_selection_ranges"):
            target_page.set_selection_ranges(
                normalized,
                emit_signal=True,
                guard_large_selection=False,
            )
        elif hasattr(target_page, "set_selection"):
            target_page.set_selection(
                (min(start for start, _end in normalized), max(end for _start, end in normalized)),
                emit_signal=True,
                guard_large_selection=False,
            )
        if hasattr(target_page, "setFocus"):
            target_page.setFocus(QtCore.Qt.OtherFocusReason)

    def _show_tab_context_menu(self, pos) -> None:
        tab_bar = self.tabs.tabBar()
        tab_index = tab_bar.tabAt(pos)
        if tab_index < 0:
            tab_index = self.tabs.currentIndex()
        target_page = self.tabs.widget(tab_index) if tab_index >= 0 else None
        target_label = self.tabs.tabText(tab_index) if tab_index >= 0 else "Page"
        floating_key = self._floating_page_key_for_widget(target_page)

        menu = QtWidgets.QMenu(tab_bar)

        open_window_action = menu.addAction(f"Open {target_label} in New Window")
        open_window_action.setEnabled(floating_key is not None)
        if floating_key is not None:
            existing_window = self._floating_edit_windows.get(floating_key)
            if existing_window is not None and existing_window.isVisible():
                open_window_action.setText(f"Show {target_label} Window")
        else:
            open_window_action.setToolTip(
                "Only Dashboard, Metrics, Analysis, and Comparison can be opened "
                "as synchronized secondary windows."
            )

        menu.addSeparator()

        statistics_target = (
            target_page
            if target_page in tuple(self._primary_edit_page_sources().values())
            else self._current_edit_page()
        )

        show_right_action = menu.addAction("Show Segment Statistics on the Right")
        show_right_action.setCheckable(True)
        show_right_action.setChecked(self._is_segment_statistics_side_visible())
        show_right_action.setEnabled(statistics_target is not None)

        show_window_action = menu.addAction("Show Segment Statistics in a Window")
        show_window_action.setCheckable(True)
        show_window_action.setChecked(self._is_segment_statistics_dialog_visible())
        show_window_action.setEnabled(statistics_target is not None)

        hide_action = menu.addAction("Hide Segment Statistics")
        hide_action.setCheckable(True)
        hide_action.setChecked(not self._is_segment_statistics_visible())

        selected = menu.exec(tab_bar.mapToGlobal(pos))
        if selected is open_window_action and floating_key is not None:
            self._open_floating_edit_page(floating_key)
        elif selected is show_right_action:
            self.show_segment_statistics_for_page(statistics_target, floating=False)
        elif selected is show_window_action:
            self.show_segment_statistics_for_page(statistics_target, floating=True)
        elif selected is hide_action:
            self.hide_segment_statistics()
