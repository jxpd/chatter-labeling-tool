# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Developer-only ML model, training, and analysis page."""

from __future__ import annotations

from dataclasses import dataclass, replace
import json
import os
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from labeling_tool.ml.feature_catalog import (
    PRELABEL_FEATURE_NAMES,
    get_feature_category,
    get_feature_display_name,
    get_feature_group_label,
)
from labeling_tool.atomic_io import atomic_write_bytes
from labeling_tool.runtime_config import (
    get_runtime_value,
    set_runtime_value,
)
from labeling_tool.services.ml_workbench_service import (
    DEFAULT_ML_MAX_WINDOW_SAMPLES,
    DEFAULT_ML_MIN_WINDOW_SAMPLES,
    DEFAULT_ML_STEP_RATIO,
    DEFAULT_ML_WINDOW_REVS,
    DEFAULT_PREDICTION_SPACING_MS,
    DEFAULT_PROBABILITY_SMOOTHING_WINDOWS,
    FILE_ELIGIBILITY_ALL,
    FILE_ELIGIBILITY_RELEVANT_AND_USABLE,
    ModelDetails,
    ModelSummary,
    PREDICTION_SPACING_MODE_FIXED_MS,
    PREDICTION_SPACING_MODE_OVERLAP,
    TARGET_MODE_HIERARCHICAL_2PLUS3,
    TARGET_MODE_LEGACY_MULTICLASS,
    TARGET_MODE_STABILITY_ONLY,
    TARGET_MODE_TRACK_AWARE_MULTICLASS,
    TrainingDataAudit,
    TrainingLabelerOption,
    TrainingMachineOption,
    TrainingRequest,
    WorkbenchValidationError,
    approve_model,
    audit_training_data,
    build_permutation_importance_request,
    build_training_request,
    describe_temporal_resolution,
    describe_window_geometry,
    discover_training_labelers,
    discover_training_machines,
    ensure_model_activatable,
    list_models,
    load_feature_scatter_data,
    load_fixed_test_split,
    normalize_temporal_postprocessing_settings,
    normalize_windowing_settings,
    persist_training_sample_rate_resolutions,
    read_model_details,
    revoke_model,
    validate_training_request,
)
from labeling_tool.ml.run_time_estimation import (
    estimate_total_seconds,
    format_duration,
)
from labeling_tool.ml.model_registry import (
    resolve_model_path_for_machine,
)
from labeling_tool.services.machine_identity import (
    machine_slug,
    normalize_machine_scope,
    project_reference_from_metadata,
    project_machine_scope,
)
from labeling_tool.ui.background_tasks import (
    get_background_task_manager,
)
from labeling_tool.ui.dialogs.training_sample_rate_dialog import (
    TrainingSampleRateDialog,
)
from labeling_tool.ui.constants import (
    LABEL_COLOR_MAP,
    PAGE_TITLE_STYLE_LARGE,
    SECONDARY_TEXT_COLOR,
    WARNING_TEXT_COLOR,
)
from labeling_tool.ui.ml_runner_process import (
    MlRunnerProcess,
)
from labeling_tool.ui.widgets.ml_evaluation_widget import (
    MlEvaluationWidget,
    MlFeatureScatterWidget,
)
from labeling_tool.ui.widgets.tracking_plot_widget import (
    TrackingPlotWidget,
)
from labeling_tool.ml.postprocessing_override import (
    format_postprocessing_details,
    load_postproc_override,
    save_postproc_override,
)
from labeling_tool.ml.training_queue import (
    QUEUE_FINISHED_STATUSES,
    QUEUE_RETRYABLE_STATUSES,
    QUEUE_STATUS_CANCELLED,
    QUEUE_STATUS_COMPLETED,
    QUEUE_STATUS_FAILED,
    QUEUE_STATUS_INTERRUPTED,
    QUEUE_STATUS_QUEUED,
    QUEUE_STATUS_RUNNING,
    TrainingQueueError,
    TrainingQueueItem,
    TrainingQueueStore,
)


ML_PAGE_LABELS_DIR_KEY = "ml_page_labels_dir"
ML_PAGE_DATA_DIR_KEY = "ml_page_data_dir"
ML_PAGE_TARGET_MODE_KEY = "ml_page_target_mode"
ML_PAGE_FIXED_TEST_SPLIT_KEY = "ml_page_fixed_test_split"
ML_PAGE_QUICK_DEFAULTS_KEY = "ml_page_quick_defaults"
ML_PAGE_MACHINE_SCOPE_KEY = "ml_page_machine_scope"
ML_PAGE_MACHINE_SCOPES_KEY = "ml_page_machine_scopes"
ML_PAGE_FILE_ELIGIBILITY_KEY = "ml_page_file_eligibility"
ML_PAGE_LABELER_SCOPE_KEY = "ml_page_labeler_scope"
ML_PAGE_LABELER_IDS_KEY = "ml_page_labeler_ids"
ML_PAGE_ALGORITHM_KEY = "ml_page_algorithm"
ML_PAGE_WINDOW_REVS_KEY = "ml_page_window_revs"
ML_PAGE_MIN_WINDOW_SAMPLES_KEY = "ml_page_min_window_samples"
ML_PAGE_MAX_WINDOW_SAMPLES_KEY = "ml_page_max_window_samples"
ML_PAGE_WINDOW_OVERLAP_PERCENT_KEY = "ml_page_window_overlap_percent"
ML_PAGE_PREDICTION_SPACING_MODE_KEY = "ml_page_prediction_spacing_mode"
ML_PAGE_PREDICTION_SPACING_MS_KEY = "ml_page_prediction_spacing_ms"
ML_PAGE_SEQUENCE_DECODING_MODE_KEY = "ml_page_sequence_decoding_mode"
ML_PAGE_PROBABILITY_SMOOTHING_WINDOWS_KEY = (
    "ml_page_probability_smoothing_windows"
)
ML_PAGE_MINIMUM_DECODED_RUN_MS_KEY = "ml_page_minimum_decoded_run_ms"
ML_PAGE_MINORITY_LABELS_KEY = "ml_page_minority_labels"
ML_PAGE_MINORITY_BOOST_KEY = "ml_page_minority_boost"
DEFAULT_MINORITY_BOOST = 2.0
# Classes offered for extra training weight. These are the stability-stage
# classes the hierarchical model's minority boost applies to; the ids match the
# canonical flat label ids (0 Chatter, 1 Stable, 2 Stability Transition).
MINORITY_CLASS_CHOICES = ((0, "Chatter"), (1, "Stable"), (2, "Stability Transition"))
ML_PAGE_TRANSITION_TARGET_KEY = "ml_page_transition_target"
# How the human "Stability Transition" label counts during training.
TRANSITION_TARGET_CHOICES = (
    ("Own class (Transition)", "transition"),
    ("Count as Stable", "stable"),
    ("Count as Chatter (unstable)", "unstable"),
    ("Discard", "discard"),
)
ML_PAGE_ENTRY_EXIT_STABILITY_KEY = "ml_page_entry_exit_stability"
# How tool entry/exit windows feed the stability target. In the flat
# architecture comparison, discarding removes the complete boundary window
# because that model cannot retain engagement without also assigning one
# mutually exclusive output class.
ENTRY_EXIT_STABILITY_CHOICES = (
    ("Use their stability label", "include"),
    ("Discard stability", "discard"),
)
MODEL_PATH_ROLE = QtCore.Qt.UserRole
TREE_LAZY_VALUE_ROLE = QtCore.Qt.UserRole + 1
TREE_LAZY_LOADED_ROLE = QtCore.Qt.UserRole + 2
CURRENT_PROPOSAL_MAX_PLOT_POINTS = 5_000


@dataclass(frozen=True)
class _CurrentProposalPlotData:
    """Small, GUI-ready representation of sample-wise probabilities."""

    times_s: np.ndarray
    class_series: tuple[tuple[int, np.ndarray], ...]
    stride: int
    duration_s: float


def _prepare_current_proposal_plot_data(
    *,
    probabilities: object,
    classes: object,
    sample_count: int,
    sample_rate_hz: float,
    duration_s: float,
) -> _CurrentProposalPlotData:
    """Validate and decimate probability arrays outside the GUI thread."""

    values = np.asarray(probabilities, dtype=float)
    class_ids = np.asarray(classes, dtype=int).ravel()
    if (
        values.ndim != 2
        or values.shape[0] != int(sample_count)
        or values.shape[1] != class_ids.size
    ):
        raise ValueError(
            "Stored probabilities do not match this measurement or class schema."
        )
    if not np.isfinite(sample_rate_hz) or float(sample_rate_hz) <= 0.0:
        raise ValueError(
            "Stored probabilities cannot be plotted without a valid sample rate."
        )

    point_count = int(values.shape[0])
    stride = max(
        1,
        int(np.ceil(point_count / CURRENT_PROPOSAL_MAX_PLOT_POINTS)),
    )
    indices = np.arange(0, point_count, stride, dtype=int)
    times_s = indices.astype(float) / float(sample_rate_hz)
    class_series = tuple(
        (
            int(label_id),
            np.asarray(values[indices, column], dtype=float),
        )
        for column, label_id in enumerate(class_ids.tolist())
    )
    return _CurrentProposalPlotData(
        times_s=times_s,
        class_series=class_series,
        stride=stride,
        duration_s=float(duration_s),
    )


def format_runtime_performance(value: object) -> str:
    """Format one hardware-specific inference measurement for the ML page."""

    runtime = value if isinstance(value, Mapping) else {}
    if not runtime or not bool(runtime.get("available")):
        return "not recorded"
    try:
        elapsed = float(runtime.get("wall_clock_seconds"))
        duration = float(runtime.get("signal_duration_seconds"))
        factor = float(runtime.get("realtime_factor"))
    except (TypeError, ValueError):
        return "invalid runtime record"
    status = str(runtime.get("status") or "unavailable")
    status_text = {
        "faster_than_realtime": "faster than real time on this run",
        "borderline": "borderline for real time on this run",
        "slower_than_realtime": "slower than real time on this run",
    }.get(status, "real-time status unavailable")
    cache_text = (
        "feature cache hit"
        if bool(runtime.get("feature_cache_hit"))
        else "features calculated"
    )
    return (
        f"{elapsed:.3f} s for {duration:.3f} s of signal "
        f"(real-time factor {factor:.2f}; {status_text}; {cache_text})"
    )


class _ModelListWorker(QtCore.QObject):
    """Load model summaries without deserializing estimators on the GUI thread."""

    finished = QtCore.Signal(int, object, object)
    failed = QtCore.Signal(int, str)

    def __init__(
        self,
        generation: int,
        preserved_path: str | None,
    ) -> None:
        super().__init__()
        self._generation = int(generation)
        self._preserved_path = preserved_path

    @QtCore.Slot()
    def run(self) -> None:
        try:
            models = list_models()
        except Exception as exc:  # noqa: BLE001 - surfaced inline in the page.
            self.failed.emit(self._generation, str(exc))
            return
        self.finished.emit(
            self._generation,
            models,
            self._preserved_path,
        )


class _ModelDetailsWorker(QtCore.QObject):
    """Read one selected bundle's details outside the GUI thread."""

    finished = QtCore.Signal(int, str, object)
    failed = QtCore.Signal(int, str, str)

    def __init__(self, generation: int, model_path: str) -> None:
        super().__init__()
        self._generation = int(generation)
        self._model_path = str(model_path)

    @QtCore.Slot()
    def run(self) -> None:
        try:
            details = read_model_details(self._model_path)
            scatter = (
                load_feature_scatter_data(self._model_path)
                if details.analysis_feature_sources
                else None
            )
        except Exception as exc:  # noqa: BLE001 - surfaced inline in the page.
            self.failed.emit(
                self._generation,
                self._model_path,
                str(exc),
            )
            return
        self.finished.emit(
            self._generation,
            self._model_path,
            (details, scatter) if scatter is not None else details,
        )


class _TrainingAuditWorker(QtCore.QObject):
    """Estimate machine-scoped data coverage without blocking the UI."""

    finished = QtCore.Signal(int, object, object)
    failed = QtCore.Signal(int, str)

    def __init__(
        self,
        generation: int,
        signature: object,
        request: TrainingRequest,
    ) -> None:
        super().__init__()
        self._generation = int(generation)
        self._signature = signature
        self._request = request

    @QtCore.Slot()
    def run(self) -> None:
        try:
            audit = audit_training_data(self._request)
        except Exception as exc:  # noqa: BLE001 - surfaced inline in the page.
            self.failed.emit(self._generation, str(exc))
            return
        self.finished.emit(self._generation, self._signature, audit)


class _TrainingMachineDiscoveryWorker(QtCore.QObject):
    """Discover annotation machines and labelers off the GUI thread."""

    finished = QtCore.Signal(int, str, object)
    failed = QtCore.Signal(int, str, str)

    def __init__(self, generation: int, labels_dir: str) -> None:
        super().__init__()
        self._generation = int(generation)
        self._labels_dir = str(labels_dir)

    @QtCore.Slot()
    def run(self) -> None:
        try:
            machines = discover_training_machines(self._labels_dir)
            labelers = discover_training_labelers(self._labels_dir)
        except Exception as exc:  # noqa: BLE001 - surfaced inline in the page.
            self.failed.emit(
                self._generation,
                self._labels_dir,
                str(exc),
            )
            return
        self.finished.emit(
            self._generation,
            self._labels_dir,
            {
                "machines": machines,
                "labelers": labelers,
            },
        )


class _ModelResolutionWorker(QtCore.QObject):
    """Resolve the current measurement's effective model off the GUI thread."""

    finished = QtCore.Signal(int, str, object)
    failed = QtCore.Signal(int, str)

    def __init__(
        self,
        generation: int,
        machine_name: str,
        project_key: str | None = None,
    ) -> None:
        super().__init__()
        self._generation = int(generation)
        self._machine_name = str(machine_name)
        self._project_key = str(project_key or "") or None

    @QtCore.Slot()
    def run(self) -> None:
        try:
            resolved = resolve_model_path_for_machine(
                self._machine_name,
                **(
                    {"project_key": self._project_key}
                    if self._project_key
                    else {}
                ),
            )
        except Exception as exc:  # noqa: BLE001 - surfaced inline in the page.
            self.failed.emit(self._generation, str(exc))
            return
        self.finished.emit(
            self._generation,
            self._machine_name,
            resolved,
        )


class _CurrentProposalPlotWorker(QtCore.QObject):
    """Prepare a bounded probability plot payload outside the GUI thread."""

    finished = QtCore.Signal(int, object)
    failed = QtCore.Signal(int, str)

    def __init__(
        self,
        generation: int,
        *,
        probabilities: object,
        classes: object,
        sample_count: int,
        sample_rate_hz: float,
        duration_s: float,
    ) -> None:
        super().__init__()
        self._generation = int(generation)
        self._probabilities = probabilities
        self._classes = classes
        self._sample_count = int(sample_count)
        self._sample_rate_hz = float(sample_rate_hz)
        self._duration_s = float(duration_s)

    @QtCore.Slot()
    def run(self) -> None:
        try:
            plot_data = _prepare_current_proposal_plot_data(
                probabilities=self._probabilities,
                classes=self._classes,
                sample_count=self._sample_count,
                sample_rate_hz=self._sample_rate_hz,
                duration_s=self._duration_s,
            )
        except Exception as exc:  # noqa: BLE001 - surfaced inline in the page.
            self.failed.emit(self._generation, str(exc))
            return
        self.finished.emit(self._generation, plot_data)


class MlPage(QtWidgets.QWidget):
    """Thin Qt client for the UI-independent ML Workbench service."""

    statusMessage = QtCore.Signal(str)
    activeModelChangeRequested = QtCore.Signal(str, str)
    machineModelFallbackRequested = QtCore.Signal(str)
    recalculateCurrentProposalRequested = QtCore.Signal()
    compareCurrentProposalRequested = QtCore.Signal()
    postprocessingChanged = QtCore.Signal(str)

    _MODEL_COLUMNS = (
        "Name",
        "Created",
        "Target",
        "Machine",
        "Schema",
        "Features",
        "Status",
    )

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.document: Any | None = None
        self._data_dir = ""
        self._labels_dir = ""
        self._models: list[ModelSummary] = []
        self._selected_model_path: str | None = None
        self._selected_model_approval_gate: Mapping[str, Any] = {}
        self._resolved_model_path: str | None = None
        self._last_analysis_path: str | None = None
        self._analysis_results_by_model: dict[str, Mapping[str, Any]] = {}
        self._feature_display_axis = "x"
        self._baseline_comparisons_by_path: dict[str, Mapping[str, Any]] = {}
        self._active_operation: str | None = None
        self._refresh_pending = True
        self._model_refresh_generation = 0
        self._detail_generation = 0
        self._model_list_workers: dict[int, _ModelListWorker] = {}
        self._model_detail_workers: dict[int, _ModelDetailsWorker] = {}
        self._training_audit_generation = 0
        self._training_audit_workers: dict[int, _TrainingAuditWorker] = {}
        self._machine_discovery_generation = 0
        self._machine_discovery_workers: dict[
            int,
            _TrainingMachineDiscoveryWorker,
        ] = {}
        self._preferred_machine_scopes: set[str] = set()
        self._preferred_labeler_ids: set[str] = set()
        self._auto_generated_output_path: str | None = None
        self._last_training_audit_signature: object | None = None
        self._last_training_audit: TrainingDataAudit | None = None
        self._queue_store = TrainingQueueStore()
        self._queue_load_error: str | None = None
        try:
            self._queue_store.load()
        except (OSError, TrainingQueueError) as exc:
            # Keep the unreadable file untouched. Queue actions remain disabled
            # until the user repairs or removes it, while one-off training still
            # works normally.
            self._queue_load_error = str(exc)
        self._queue_active = False
        self._queue_current_item_id: str | None = None
        self._queue_current_error: str | None = None
        self._queue_current_result: Mapping[str, Any] | None = None
        self._queue_shutdown_in_progress = False
        self._resolution_generation = 0
        self._resolution_workers: dict[int, _ModelResolutionWorker] = {}
        self._pending_resolution_machine: str | None = ""
        self._proposal_plot_generation = 0
        self._proposal_plot_workers: dict[
            int,
            _CurrentProposalPlotWorker,
        ] = {}
        self._proposal_plot_pending = True
        self._machine_discovery_pending = True
        self._runner = MlRunnerProcess(self)
        # Widget construction emits value-change signals. Persist only after
        # saved values have been restored, otherwise defaults would overwrite
        # the previous session before it can be read.
        self._form_state_ready = False
        self._machine_discovery_timer = QtCore.QTimer(self)
        self._machine_discovery_timer.setSingleShot(True)
        self._machine_discovery_timer.setInterval(350)
        self._machine_discovery_timer.timeout.connect(
            self._run_scheduled_training_machine_discovery
        )
        self._build_ui()
        self._connect_runner()
        self._restore_form_state()
        self._form_state_ready = True
        self._save_form_state()

    def _build_ui(self) -> None:
        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(10)

        title_row = QtWidgets.QHBoxLayout()
        title = QtWidgets.QLabel("ML Workbench")
        title.setStyleSheet(PAGE_TITLE_STYLE_LARGE)
        title_row.addWidget(title)
        title_row.addStretch(1)
        self.refresh_button = QtWidgets.QPushButton("Refresh Models")
        self.refresh_button.clicked.connect(
            lambda: self.refresh_models(force=True)
        )
        title_row.addWidget(self.refresh_button)
        root.addLayout(title_row)

        hint = QtWidgets.QLabel(
            "Developer workflow for inspecting, training, evaluating, approving, "
            "and activating ML models. Training never approves or activates a model."
        )
        hint.setWordWrap(True)
        hint.setStyleSheet(f"color: {SECONDARY_TEXT_COLOR};")
        root.addWidget(hint)

        splitter = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        splitter.setChildrenCollapsible(False)
        splitter.addWidget(self._build_model_panel())
        splitter.addWidget(self._build_detail_panel())
        splitter.setStretchFactor(0, 2)
        splitter.setStretchFactor(1, 3)
        splitter.setSizes([620, 900])
        root.addWidget(splitter, stretch=1)

        self.page_status_label = QtWidgets.QLabel()
        self.page_status_label.setWordWrap(True)
        self.page_status_label.setTextInteractionFlags(
            QtCore.Qt.TextSelectableByMouse
        )
        root.addWidget(self.page_status_label)

    def _build_model_panel(self) -> QtWidgets.QWidget:
        panel = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        self.model_resolution_label = QtWidgets.QLabel(
            "No measurement is loaded; the global model is the fallback."
        )
        self.model_resolution_label.setWordWrap(True)
        self.model_resolution_label.setTextInteractionFlags(
            QtCore.Qt.TextSelectableByMouse
        )
        layout.addWidget(self.model_resolution_label)

        filter_row = QtWidgets.QHBoxLayout()
        filter_row.addWidget(QtWidgets.QLabel("Machine filter"))
        self.model_machine_filter = QtWidgets.QComboBox()
        self.model_machine_filter.addItem("All models", "all")
        self.model_machine_filter.currentIndexChanged.connect(
            self._apply_model_filter
        )
        filter_row.addWidget(self.model_machine_filter, stretch=1)
        layout.addLayout(filter_row)

        self.model_table = QtWidgets.QTableWidget(0, len(self._MODEL_COLUMNS))
        self.model_table.setHorizontalHeaderLabels(self._MODEL_COLUMNS)
        self.model_table.setSelectionBehavior(
            QtWidgets.QAbstractItemView.SelectRows
        )
        self.model_table.setSelectionMode(
            QtWidgets.QAbstractItemView.SingleSelection
        )
        self.model_table.setEditTriggers(
            QtWidgets.QAbstractItemView.NoEditTriggers
        )
        self.model_table.setAlternatingRowColors(True)
        self.model_table.setSortingEnabled(True)
        self.model_table.setContextMenuPolicy(QtCore.Qt.CustomContextMenu)
        self.model_table.customContextMenuRequested.connect(
            self._show_model_context_menu
        )
        header = self.model_table.horizontalHeader()
        for column in range(len(self._MODEL_COLUMNS)):
            header.setSectionResizeMode(column, QtWidgets.QHeaderView.Interactive)
        header.setStretchLastSection(False)
        for column, width in enumerate(
            (220, 145, 185, 120, 75, 80, 115)
        ):
            self.model_table.setColumnWidth(column, width)
        self.model_table.itemSelectionChanged.connect(
            self._on_model_selection_changed
        )
        layout.addWidget(self.model_table, stretch=1)

        actions = QtWidgets.QGridLayout()
        self.activate_button = QtWidgets.QPushButton("Set Scope")
        self.activate_button.setToolTip(
            "Activate the selected model for a scope (global, or a specific "
            "machine). A machine-specific model can be active for its machine "
            "and, separately, as the global fallback, so this stays available "
            "until every applicable scope is set."
        )
        self.fallback_button = QtWidgets.QPushButton("Use Global Fallback")
        self.approve_button = QtWidgets.QPushButton("Approve")
        self.revoke_button = QtWidgets.QPushButton("Revoke Approval")
        self.finder_button = QtWidgets.QPushButton("Show in Finder")
        self.activate_button.clicked.connect(self._activate_selected_model)
        self.fallback_button.clicked.connect(
            self._clear_selected_machine_assignment
        )
        self.approve_button.clicked.connect(self._approve_selected_model)
        self.revoke_button.clicked.connect(self._revoke_selected_model)
        self.finder_button.clicked.connect(self._show_selected_model_in_finder)
        actions.addWidget(self.activate_button, 0, 0)
        actions.addWidget(self.fallback_button, 0, 1)
        actions.addWidget(self.approve_button, 1, 0)
        actions.addWidget(self.revoke_button, 1, 1)
        actions.addWidget(self.finder_button, 2, 0, 1, 2)
        layout.addLayout(actions)
        self._update_model_action_state(None)
        return panel

    def _build_detail_panel(self) -> QtWidgets.QWidget:
        self.detail_tabs = QtWidgets.QTabWidget()
        self.detail_tabs.setDocumentMode(True)
        self.detail_tabs.addTab(self._build_overview_tab(), "Overview")
        evaluation_page = QtWidgets.QWidget()
        evaluation_layout = QtWidgets.QVBoxLayout(evaluation_page)
        evaluation_layout.setContentsMargins(0, 0, 0, 0)
        self.evaluation_tabs = QtWidgets.QTabWidget()
        self.evaluation_widget = MlEvaluationWidget()
        self.evaluation_tabs.addTab(
            self.evaluation_widget,
            "Quality",
        )
        self.feature_scatter_widget = MlFeatureScatterWidget()
        self.evaluation_tabs.addTab(
            self.feature_scatter_widget,
            "Feature Scatter",
        )
        self.evaluation_tabs.addTab(
            self._build_analysis_tab(),
            "Permutation Analysis",
        )
        self.evaluation_tabs.addTab(
            self._build_probability_tab(),
            "Probabilities over time",
        )
        evaluation_layout.addWidget(self.evaluation_tabs)
        self.detail_tabs.addTab(evaluation_page, "Evaluation")
        self.detail_tabs.addTab(self._build_training_tab(), "Training")
        return self.detail_tabs

    def _build_probability_tab(self) -> QtWidgets.QWidget:
        page = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(page)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)

        self.current_proposal_label = QtWidgets.QLabel(
            "Open a measurement to inspect its current label provenance."
        )
        self.current_proposal_label.setWordWrap(True)
        self.current_proposal_label.setTextInteractionFlags(
            QtCore.Qt.TextSelectableByMouse
        )
        layout.addWidget(self.current_proposal_label)

        self.proposal_mismatch_label = QtWidgets.QLabel()
        self.proposal_mismatch_label.setWordWrap(True)
        self.proposal_mismatch_label.setStyleSheet(
            f"color: {WARNING_TEXT_COLOR}; font-weight: 600;"
        )
        layout.addWidget(self.proposal_mismatch_label)

        action_row = QtWidgets.QHBoxLayout()
        self.recalculate_proposal_button = QtWidgets.QPushButton(
            "Re-run ML Proposal"
        )
        self.compare_proposal_button = QtWidgets.QPushButton(
            "Compare ML Proposal"
        )
        self.recalculate_proposal_button.clicked.connect(
            self.recalculateCurrentProposalRequested.emit
        )
        self.compare_proposal_button.clicked.connect(
            self.compareCurrentProposalRequested.emit
        )
        action_row.addWidget(self.recalculate_proposal_button)
        action_row.addWidget(self.compare_proposal_button)
        action_row.addStretch(1)
        layout.addLayout(action_row)

        self.probability_status_label = QtWidgets.QLabel(
            "No sample-wise class probabilities are available."
        )
        self.probability_status_label.setWordWrap(True)
        self.probability_status_label.setStyleSheet(
            f"color: {SECONDARY_TEXT_COLOR};"
        )
        layout.addWidget(self.probability_status_label)
        self.probability_plot = TrackingPlotWidget()
        self.probability_plot.setObjectName("mlProbabilityOverTimePlot")
        self.probability_plot.set_export_name_hint(
            "ML Probabilities over Time"
        )
        self.probability_plot.set_legend_config_key(
            "ml_probabilities_over_time",
            default=True,
        )
        self.probability_plot.set_reset_view_handler(
            self._reset_probability_plot_view
        )
        self.probability_plot.setLabel("bottom", "Time", units="s")
        self.probability_plot.setLabel("left", "Probability")
        self.probability_plot.set_coordinate_formatter(
            lambda x, y: f"t={x:.5f} s, p={y:.4f}"
        )
        self._reset_probability_plot_view()
        layout.addWidget(self.probability_plot, stretch=1)
        return page

    def _reset_probability_plot_view(self) -> None:
        """Show the complete open measurement and the probability domain."""

        duration_s = float(
            getattr(self.document, "total_duration_s", 0.0) or 0.0
        )
        self.probability_plot.setXRange(
            0.0,
            max(duration_s, 1e-6),
            padding=0.0,
        )
        self.probability_plot.setYRange(0.0, 1.0, padding=0.02)

    def _build_overview_tab(self) -> QtWidgets.QWidget:
        page = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(page)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)

        self.model_path_label = QtWidgets.QLabel("Select a model.")
        self.model_path_label.setWordWrap(True)
        self.model_path_label.setTextInteractionFlags(
            QtCore.Qt.TextSelectableByMouse
        )
        layout.addWidget(self.model_path_label)

        overview_hint = QtWidgets.QLabel(
            "The most useful facts are shown first. Expand Technical details "
            "for complete configuration, split manifests, file lists, and raw "
            "evaluation records."
        )
        overview_hint.setWordWrap(True)
        overview_hint.setStyleSheet(f"color: {SECONDARY_TEXT_COLOR};")
        layout.addWidget(overview_hint)

        layout.addWidget(self._build_postproc_override_panel())

        self.overview_tree = QtWidgets.QTreeWidget()
        self.overview_tree.setHeaderLabels(["Field", "Value"])
        self.overview_tree.setAlternatingRowColors(True)
        overview_header = self.overview_tree.header()
        overview_header.setSectionResizeMode(
            0,
            QtWidgets.QHeaderView.Interactive,
        )
        overview_header.setSectionResizeMode(
            1,
            QtWidgets.QHeaderView.Interactive,
        )
        self.overview_tree.setColumnWidth(0, 260)
        self.overview_tree.setColumnWidth(1, 440)
        self.overview_tree.itemExpanded.connect(
            self._materialize_overview_item
        )
        layout.addWidget(self.overview_tree, stretch=1)
        return page

    def _build_postproc_override_panel(self) -> QtWidgets.QWidget:
        """Editable sequence post-processing override for the selected model.

        Stored in a sidecar next to the bundle; the pickle and its approval hash
        are never touched.
        """
        group = QtWidgets.QGroupBox("Temporal post-processing (this model)")
        grid = QtWidgets.QGridLayout(group)
        hint = QtWidgets.QLabel(
            "Adjust or disable temporal decoding for this model without "
            "retraining. Turning decoding off (or smoothing to 1) restores short "
            "runs that Viterbi/averaging would smooth away. Boundary refinement "
            "is independent: it snaps coarse Air Cut/Cutting transitions to "
            "sustained rises or falls in the measurement signal. Applied at "
            "inference; the model file and its approval are unchanged."
        )
        hint.setWordWrap(True)
        hint.setStyleSheet(f"color: {SECONDARY_TEXT_COLOR};")
        grid.addWidget(hint, 0, 0, 1, 4)

        grid.addWidget(QtWidgets.QLabel("Decoding"), 1, 0)
        self.postproc_decode_combo = QtWidgets.QComboBox()
        self.postproc_decode_combo.addItem("Viterbi", "viterbi")
        self.postproc_decode_combo.addItem("Smoothed probabilities", "smooth")
        self.postproc_decode_combo.addItem("Off (raw window predictions)", "off")
        grid.addWidget(self.postproc_decode_combo, 1, 1)

        grid.addWidget(QtWidgets.QLabel("Probability smoothing"), 1, 2)
        self.postproc_smooth_spin = QtWidgets.QSpinBox()
        self.postproc_smooth_spin.setRange(1, 21)
        self.postproc_smooth_spin.setSuffix(" win")
        grid.addWidget(self.postproc_smooth_spin, 1, 3)

        grid.addWidget(QtWidgets.QLabel("Minimum decoded run"), 2, 0)
        self.postproc_minrun_spin = QtWidgets.QSpinBox()
        self.postproc_minrun_spin.setRange(1, 50)
        self.postproc_minrun_spin.setSuffix(" hops")
        self.postproc_minrun_spin.setToolTip(
            "Remove decoded label runs shorter than this number of prediction "
            "hops. This is not the feature-window duration. A value of 1 "
            "disables minimum-run cleanup."
        )
        grid.addWidget(self.postproc_minrun_spin, 2, 1)

        self.postproc_boundary_refinement_check = QtWidgets.QCheckBox(
            "Refine Air Cut/Cutting boundaries"
        )
        self.postproc_boundary_refinement_check.setToolTip(
            "After window predictions are painted to samples, search the raw "
            "signal near every Air Cut/Cutting transition for a sustained "
            "engagement rise or fall. This can correct the half-window boundary "
            "bias and remains available when sequence decoding is off."
        )
        grid.addWidget(
            self.postproc_boundary_refinement_check,
            2,
            2,
            1,
            2,
        )

        self.postproc_apply_button = QtWidgets.QPushButton("Apply to this model")
        self.postproc_apply_button.clicked.connect(self._apply_postproc_override)
        self.postproc_reset_button = QtWidgets.QPushButton("Reset to trained")
        self.postproc_reset_button.clicked.connect(self._reset_postproc_override)
        grid.addWidget(self.postproc_apply_button, 3, 2)
        grid.addWidget(self.postproc_reset_button, 3, 3)

        self.postproc_status_label = QtWidgets.QLabel("Select a model.")
        self.postproc_status_label.setStyleSheet(f"color: {SECONDARY_TEXT_COLOR};")
        grid.addWidget(self.postproc_status_label, 4, 0, 1, 4)

        self.postproc_decode_combo.currentIndexChanged.connect(
            self._update_postproc_override_control_states
        )

        self._postproc_panel = group
        self._postproc_trained_config: dict = {}
        self._postproc_model_path: str | None = None
        group.setEnabled(False)
        return group

    def _set_postproc_widgets(self, effective: dict) -> None:
        mode = str(effective.get("seq_decode_mode", "viterbi") or "viterbi")
        if not bool(effective.get("seq_decode_enabled", True)):
            mode = "off"
        self.postproc_decode_combo.setCurrentIndex(
            max(self.postproc_decode_combo.findData(mode), 0)
        )
        self.postproc_smooth_spin.setValue(
            int(effective.get("seq_proba_smooth_windows", 3) or 3)
        )
        self.postproc_minrun_spin.setValue(
            int(effective.get("seq_min_run_windows", 2) or 2)
        )
        self.postproc_boundary_refinement_check.setChecked(
            bool(effective.get("seq_boundary_snap", False))
        )
        self._update_postproc_override_control_states()

    def _update_postproc_override_control_states(self, *_args) -> None:
        """Disable sequence-only controls when raw decoding is selected."""

        sequence_enabled = (
            str(self.postproc_decode_combo.currentData() or "off") != "off"
        )
        self.postproc_smooth_spin.setEnabled(sequence_enabled)
        self.postproc_minrun_spin.setEnabled(sequence_enabled)
        # Sample-level boundary refinement is deliberately independent of
        # sequence decoding and therefore stays enabled in raw mode.
        self.postproc_boundary_refinement_check.setEnabled(True)

    def _populate_postproc_override(self, details: ModelDetails) -> None:
        config = dict(getattr(details, "config", {}) or {})
        self._postproc_trained_config = config
        self._postproc_model_path = details.summary.path
        override = load_postproc_override(details.summary.path) or {}
        self._set_postproc_widgets({**config, **override})
        self._postproc_panel.setEnabled(True)
        self.postproc_status_label.setText(
            "Override active - differs from the trained settings."
            if override
            else "Using the model's trained settings."
        )

    def _current_postproc_override(self) -> dict:
        mode = str(self.postproc_decode_combo.currentData() or "viterbi")
        return {
            "seq_decode_enabled": mode != "off",
            "seq_decode_mode": mode,
            "seq_proba_smooth_windows": int(self.postproc_smooth_spin.value()),
            "seq_min_run_windows": int(self.postproc_minrun_spin.value()),
            "seq_boundary_snap": bool(
                self.postproc_boundary_refinement_check.isChecked()
            ),
        }

    def _apply_postproc_override(self) -> None:
        if not self._postproc_model_path:
            return
        save_postproc_override(
            self._postproc_model_path,
            self._current_postproc_override(),
        )
        self.postproc_status_label.setText(
            "Override saved. New inference for this model uses these settings."
        )
        self.postprocessingChanged.emit(self._postproc_model_path)

    def _reset_postproc_override(self) -> None:
        if not self._postproc_model_path:
            return
        save_postproc_override(self._postproc_model_path, {})
        self._set_postproc_widgets(self._postproc_trained_config)
        self.postproc_status_label.setText(
            "Reset - using the model's trained settings again."
        )
        self.postprocessingChanged.emit(self._postproc_model_path)

    def _build_training_tab(self) -> QtWidgets.QWidget:
        page = QtWidgets.QWidget()
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        content = QtWidgets.QWidget()
        form = QtWidgets.QGridLayout(content)
        form.setColumnStretch(1, 1)
        row = 0

        self.training_labels_edit = self._path_edit()
        self.training_data_edit = self._path_edit()
        self.training_output_edit = self._path_edit()
        row = self._add_path_row(
            form,
            row,
            "Labels directory",
            self.training_labels_edit,
            self._choose_training_labels_dir,
        )
        row = self._add_path_row(
            form,
            row,
            "Measurement data",
            self.training_data_edit,
            self._choose_training_data_dir,
        )
        row = self._add_path_row(
            form,
            row,
            "Model output",
            self.training_output_edit,
            self._choose_training_output,
        )
        self.training_labels_edit.textChanged.connect(
            self._on_training_labels_changed
        )
        self.training_data_edit.textChanged.connect(
            self._on_training_form_changed
        )
        self.training_output_edit.textEdited.connect(
            self._on_training_output_edited
        )

        form.addWidget(QtWidgets.QLabel("File eligibility"), row, 0)
        self.file_eligibility_combo = QtWidgets.QComboBox()
        self.file_eligibility_combo.addItem(
            "Relevant and usable (recommended)",
            FILE_ELIGIBILITY_RELEVANT_AND_USABLE,
        )
        self.file_eligibility_combo.addItem(
            "Relevant, including unusable",
            "relevant",
        )
        self.file_eligibility_combo.addItem(
            "Usable, including irrelevant",
            "usable",
        )
        self.file_eligibility_combo.addItem(
            "All saved annotations",
            FILE_ELIGIBILITY_ALL,
        )
        self.file_eligibility_combo.setToolTip(
            "Eligibility is evaluated from each selected labeler's own "
            "relevant/irrelevant and usable/unusable file tags."
        )
        self.file_eligibility_combo.currentIndexChanged.connect(
            self._on_training_form_changed
        )
        form.addWidget(self.file_eligibility_combo, row, 1, 1, 2)
        row += 1

        form.addWidget(QtWidgets.QLabel("Labeler scope"), row, 0)
        self.labeler_scope_combo = QtWidgets.QComboBox()
        self.labeler_scope_combo.addItem(
            "All saved labelers",
            "all",
        )
        self.labeler_scope_combo.addItem(
            "Selected labelers",
            "selected",
        )
        self.labeler_scope_combo.currentIndexChanged.connect(
            self._on_labeler_scope_mode_changed
        )
        form.addWidget(self.labeler_scope_combo, row, 1, 1, 2)
        row += 1

        form.addWidget(QtWidgets.QLabel("Training labels"), row, 0)
        labeler_selection_panel = QtWidgets.QWidget()
        labeler_selection_layout = QtWidgets.QVBoxLayout(
            labeler_selection_panel
        )
        labeler_selection_layout.setContentsMargins(0, 0, 0, 0)
        self.labeler_selection_list = QtWidgets.QListWidget()
        self.labeler_selection_list.setMaximumHeight(110)
        self.labeler_selection_list.itemChanged.connect(
            self._on_training_labeler_item_changed
        )
        labeler_selection_layout.addWidget(self.labeler_selection_list)
        self.labeler_selection_status_label = QtWidgets.QLabel(
            "Choose a labels directory to discover labelers."
        )
        self.labeler_selection_status_label.setWordWrap(True)
        self.labeler_selection_status_label.setStyleSheet(
            f"color: {SECONDARY_TEXT_COLOR};"
        )
        labeler_selection_layout.addWidget(
            self.labeler_selection_status_label
        )
        form.addWidget(labeler_selection_panel, row, 1, 1, 2)
        row += 1

        self.training_selection_info_label = QtWidgets.QLabel()
        self.training_selection_info_label.setWordWrap(True)
        self.training_selection_info_label.setStyleSheet(
            f"color: {SECONDARY_TEXT_COLOR};"
        )
        form.addWidget(
            self.training_selection_info_label,
            row,
            0,
            1,
            3,
        )
        row += 1

        form.addWidget(QtWidgets.QLabel("Model scope"), row, 0)
        self.machine_scope_combo = QtWidgets.QComboBox()
        self.machine_scope_combo.addItem(
            "All discovered machines",
            "global",
        )
        self.machine_scope_combo.addItem(
            "Selected machines",
            "selected",
        )
        self.machine_scope_combo.setToolTip(
            "Train on every eligible annotation or on the checked machines "
            "discovered from the labels directory."
        )
        self.machine_scope_combo.currentIndexChanged.connect(
            self._on_machine_scope_mode_changed
        )
        form.addWidget(self.machine_scope_combo, row, 1, 1, 2)
        row += 1

        form.addWidget(QtWidgets.QLabel("Training machines"), row, 0)
        machine_selection_panel = QtWidgets.QWidget()
        machine_selection_layout = QtWidgets.QVBoxLayout(
            machine_selection_panel
        )
        machine_selection_layout.setContentsMargins(0, 0, 0, 0)
        self.machine_selection_list = QtWidgets.QListWidget()
        self.machine_selection_list.setMaximumHeight(130)
        self.machine_selection_list.itemChanged.connect(
            self._on_training_machine_item_changed
        )
        machine_selection_layout.addWidget(self.machine_selection_list)
        machine_actions = QtWidgets.QHBoxLayout()
        self.refresh_training_machines_button = QtWidgets.QPushButton(
            "Refresh from Labels"
        )
        self.refresh_training_machines_button.clicked.connect(
            self._refresh_training_machines
        )
        self.machine_selection_status_label = QtWidgets.QLabel(
            "Choose a labels directory to discover machines."
        )
        self.machine_selection_status_label.setWordWrap(True)
        self.machine_selection_status_label.setStyleSheet(
            f"color: {SECONDARY_TEXT_COLOR};"
        )
        machine_actions.addWidget(self.refresh_training_machines_button)
        machine_actions.addWidget(
            self.machine_selection_status_label,
            stretch=1,
        )
        machine_selection_layout.addLayout(machine_actions)
        form.addWidget(machine_selection_panel, row, 1, 1, 2)
        row += 1

        self.machine_scope_info_label = QtWidgets.QLabel()
        self.machine_scope_info_label.setWordWrap(True)
        self.machine_scope_info_label.setStyleSheet(
            f"color: {SECONDARY_TEXT_COLOR};"
        )
        form.addWidget(self.machine_scope_info_label, row, 0, 1, 3)
        row += 1

        form.addWidget(QtWidgets.QLabel("Algorithm"), row, 0)
        self.algorithm_combo = QtWidgets.QComboBox()
        self.algorithm_combo.addItem("Random Forest", "rf_only")
        self.algorithm_combo.addItem("Support Vector Machine (SVM)", "svm")
        self.algorithm_combo.currentIndexChanged.connect(
            self._on_algorithm_changed
        )
        form.addWidget(self.algorithm_combo, row, 1, 1, 2)
        row += 1

        self.algorithm_info_label = QtWidgets.QLabel()
        self.algorithm_info_label.setWordWrap(True)
        self.algorithm_info_label.setStyleSheet(
            f"color: {SECONDARY_TEXT_COLOR};"
        )
        form.addWidget(self.algorithm_info_label, row, 0, 1, 3)
        row += 1

        form.addWidget(QtWidgets.QLabel("Training target"), row, 0)
        self.target_combo = QtWidgets.QComboBox()
        self.target_combo.addItem(
            "Hierarchical 2+3",
            TARGET_MODE_HIERARCHICAL_2PLUS3,
        )
        self.target_combo.addItem(
            "Flat multiclass (architecture comparison)",
            TARGET_MODE_LEGACY_MULTICLASS,
        )
        self.target_combo.addItem(
            "Track-aware multiclass",
            TARGET_MODE_TRACK_AWARE_MULTICLASS,
        )
        self.target_combo.addItem(
            "Stability only",
            TARGET_MODE_STABILITY_ONLY,
        )
        self.target_combo.currentIndexChanged.connect(
            self._on_training_form_changed
        )
        form.addWidget(self.target_combo, row, 1, 1, 2)
        row += 1

        feature_box = QtWidgets.QGroupBox("Prelabeling features (11)")
        feature_layout = QtWidgets.QVBoxLayout(feature_box)
        self.feature_tree = QtWidgets.QTreeWidget()
        self.feature_tree.setHeaderLabels(["Feature"])
        self.feature_tree.setAlternatingRowColors(True)
        self.feature_tree.setMaximumHeight(320)
        categories: dict[str, QtWidgets.QTreeWidgetItem] = {}
        for name in PRELABEL_FEATURE_NAMES:
            category = get_feature_category(name)
            if category not in categories:
                categories[category] = QtWidgets.QTreeWidgetItem(
                    self.feature_tree,
                    [get_feature_group_label(name)],
                )
            item = QtWidgets.QTreeWidgetItem(
                categories[category],
                [get_feature_display_name(name)],
            )
            item.setFlags(item.flags() & ~QtCore.Qt.ItemIsUserCheckable)
            item.setData(0, QtCore.Qt.UserRole, name)
        self.feature_tree.expandAll()
        feature_layout.addWidget(self.feature_tree)
        form.addWidget(feature_box, row, 0, 1, 3)
        row += 1

        self.quick_defaults_checkbox = QtWidgets.QCheckBox(
            "Use quick defaults (held-out RPM/depth regimes and standard parameters)"
        )
        self.quick_defaults_checkbox.setChecked(True)
        self.quick_defaults_checkbox.toggled.connect(
            self._on_quick_defaults_toggled
        )
        form.addWidget(self.quick_defaults_checkbox, row, 0, 1, 3)
        row += 1

        self.windowing_parameters_group = self._build_windowing_widget()
        form.addWidget(
            self.windowing_parameters_group,
            row,
            0,
            1,
            3,
        )
        row += 1

        self.class_balancing_group = self._build_class_balancing_widget()
        form.addWidget(self.class_balancing_group, row, 0, 1, 3)
        row += 1

        self.algorithm_parameters_group = QtWidgets.QGroupBox(
            "Algorithm parameters"
        )
        algorithm_parameters_layout = QtWidgets.QVBoxLayout(
            self.algorithm_parameters_group
        )
        self.algorithm_parameter_stack = QtWidgets.QStackedWidget()
        self.algorithm_parameter_stack.addWidget(
            self._build_rf_parameter_widget()
        )
        self.algorithm_parameter_stack.addWidget(
            self._build_svm_parameter_widget()
        )
        algorithm_parameters_layout.addWidget(
            self.algorithm_parameter_stack
        )
        calibration_row = QtWidgets.QHBoxLayout()
        self.calibration_method_combo = QtWidgets.QComboBox()
        self.calibration_method_combo.addItem("Sigmoid", "sigmoid")
        self.calibration_method_combo.addItem("Isotonic", "isotonic")
        self.calibration_method_combo.addItem("Off", "off")
        self.calibration_min_samples_spin = QtWidgets.QSpinBox()
        self.calibration_min_samples_spin.setRange(2, 1_000_000)
        self.calibration_min_samples_spin.setValue(30)
        calibration_row.addWidget(QtWidgets.QLabel("Probability calibration"))
        calibration_row.addWidget(self.calibration_method_combo)
        calibration_row.addSpacing(12)
        calibration_row.addWidget(QtWidgets.QLabel("Minimum samples"))
        calibration_row.addWidget(self.calibration_min_samples_spin)
        calibration_row.addStretch(1)
        algorithm_parameters_layout.addLayout(calibration_row)
        self.calibration_method_combo.currentIndexChanged.connect(
            self._on_training_form_changed
        )
        self.calibration_min_samples_spin.valueChanged.connect(
            self._on_training_form_changed
        )
        form.addWidget(self.algorithm_parameters_group, row, 0, 1, 3)
        row += 1

        split_box = QtWidgets.QGroupBox("Shared test split")
        split_layout = QtWidgets.QGridLayout(split_box)
        split_layout.addWidget(QtWidgets.QLabel("Split file"), 0, 0)
        self.fixed_test_split_edit = QtWidgets.QLineEdit()
        self.fixed_test_split_edit.setPlaceholderText(
            "Optional - JSON with the measurements every compared run holds out"
        )
        self.fixed_test_split_edit.setToolTip(
            "Pins the test split to a fixed list of measurements instead of "
            "drawing it at random. Runs on different label sets are only "
            "comparable when they are scored on the same signals. Build the "
            "file with tools/maintenance/build_shared_test_split.py."
        )
        self.fixed_test_split_edit.textChanged.connect(
            self._on_fixed_test_split_changed
        )
        split_layout.addWidget(self.fixed_test_split_edit, 0, 1)
        self.fixed_test_split_button = QtWidgets.QPushButton("Browse...")
        self.fixed_test_split_button.clicked.connect(
            self._on_browse_fixed_test_split
        )
        split_layout.addWidget(self.fixed_test_split_button, 0, 2)
        self.fixed_test_split_status_label = QtWidgets.QLabel()
        self.fixed_test_split_status_label.setWordWrap(True)
        split_layout.addWidget(self.fixed_test_split_status_label, 1, 0, 1, 3)
        split_layout.setColumnStretch(1, 1)
        form.addWidget(split_box, row, 0, 1, 3)
        row += 1

        advanced_row = QtWidgets.QHBoxLayout()
        self.val_ratio_spin = QtWidgets.QDoubleSpinBox()
        self.val_ratio_spin.setRange(0.05, 0.4)
        self.val_ratio_spin.setDecimals(2)
        self.val_ratio_spin.setSingleStep(0.05)
        self.val_ratio_spin.setValue(0.2)
        self.seed_spin = QtWidgets.QSpinBox()
        self.seed_spin.setRange(0, 2_147_483_647)
        self.seed_spin.setValue(7)
        self.limit_files_spin = QtWidgets.QSpinBox()
        self.limit_files_spin.setRange(0, 100_000)
        self.limit_files_spin.setSpecialValueText("All")
        self.limit_files_spin.setToolTip(
            "Maximum number of selected label sets. One aggregate annotation "
            "JSON can contribute one independent training case per labeler."
        )
        self.val_ratio_spin.valueChanged.connect(
            self._on_training_form_changed
        )
        self.seed_spin.valueChanged.connect(
            self._on_training_form_changed
        )
        self.limit_files_spin.valueChanged.connect(
            self._on_training_form_changed
        )
        advanced_row.addWidget(QtWidgets.QLabel("Test share"))
        advanced_row.addWidget(self.val_ratio_spin)
        advanced_row.addSpacing(12)
        advanced_row.addWidget(QtWidgets.QLabel("Seed"))
        advanced_row.addWidget(self.seed_spin)
        advanced_row.addSpacing(12)
        advanced_row.addWidget(QtWidgets.QLabel("Max label sets"))
        advanced_row.addWidget(self.limit_files_spin)
        advanced_row.addStretch(1)
        form.addLayout(advanced_row, row, 0, 1, 3)
        row += 1

        self.training_analysis_checkbox = QtWidgets.QCheckBox(
            "Run standard permutation-importance analysis after training"
        )
        self.training_analysis_checkbox.setChecked(True)
        form.addWidget(self.training_analysis_checkbox, row, 0, 1, 3)
        row += 1

        self.training_start_button = QtWidgets.QPushButton("Start Training")
        self.training_audit_button = QtWidgets.QPushButton(
            "Audit Training Data"
        )
        self.training_cancel_button = QtWidgets.QPushButton("Cancel")
        self.training_cancel_button.setEnabled(False)
        self.training_start_button.clicked.connect(self._start_training)
        self.training_audit_button.clicked.connect(
            self._audit_training_form
        )
        self.training_cancel_button.clicked.connect(self._runner.cancel)
        button_row = QtWidgets.QHBoxLayout()
        button_row.addWidget(self.training_audit_button)
        button_row.addWidget(self.training_start_button)
        button_row.addWidget(self.training_cancel_button)
        button_row.addStretch(1)
        form.addLayout(button_row, row, 0, 1, 3)
        row += 1

        self.training_progress = QtWidgets.QProgressBar()
        self.training_progress.setRange(0, 100)
        self.training_progress.setValue(0)
        self.training_progress.setTextVisible(True)
        form.addWidget(self.training_progress, row, 0, 1, 3)
        row += 1
        self.training_status_label = QtWidgets.QLabel("Ready.")
        self.training_status_label.setWordWrap(True)
        self.training_status_label.setTextInteractionFlags(
            QtCore.Qt.TextSelectableByMouse
        )
        form.addWidget(self.training_status_label, row, 0, 1, 3)
        row += 1
        self.training_audit_label = QtWidgets.QLabel(
            "Machine-scoped runs require a data audit before training."
        )
        self.training_audit_label.setWordWrap(True)
        self.training_audit_label.setTextInteractionFlags(
            QtCore.Qt.TextSelectableByMouse
        )
        self.training_audit_label.setStyleSheet(
            f"color: {SECONDARY_TEXT_COLOR};"
        )
        form.addWidget(self.training_audit_label, row, 0, 1, 3)
        row += 1

        self.training_queue_group = self._build_training_queue_widget()
        form.addWidget(self.training_queue_group, row, 0, 1, 3)
        row += 1
        form.setRowStretch(row, 1)

        scroll.setWidget(content)
        root = QtWidgets.QVBoxLayout(page)
        root.setContentsMargins(0, 0, 0, 0)
        root.addWidget(scroll)
        self._on_algorithm_changed()
        self._on_labeler_scope_mode_changed()
        self._on_machine_scope_mode_changed()
        self._on_quick_defaults_toggled(True)
        return page

    def _build_training_queue_widget(self) -> QtWidgets.QWidget:
        """Build controls for audited request snapshots and serial execution."""

        group = QtWidgets.QGroupBox("Training queue")
        layout = QtWidgets.QVBoxLayout(group)
        hint = QtWidgets.QLabel(
            "Audit one configuration, add its frozen parameter snapshot, then "
            "change the form and repeat. Start Queue trains all queued models "
            "sequentially; the application must remain open. A failed item is "
            "recorded and the next queued item still starts."
        )
        hint.setWordWrap(True)
        hint.setStyleSheet(f"color: {SECONDARY_TEXT_COLOR};")
        layout.addWidget(hint)

        self.training_queue_table = QtWidgets.QTableWidget(0, 5)
        self.training_queue_table.setHorizontalHeaderLabels(
            ["#", "Configuration", "Output", "Features", "Status"]
        )
        self.training_queue_table.setSelectionBehavior(
            QtWidgets.QAbstractItemView.SelectRows
        )
        self.training_queue_table.setSelectionMode(
            QtWidgets.QAbstractItemView.SingleSelection
        )
        self.training_queue_table.setEditTriggers(
            QtWidgets.QAbstractItemView.NoEditTriggers
        )
        self.training_queue_table.setMaximumHeight(230)
        queue_header = self.training_queue_table.horizontalHeader()
        queue_header.setSectionResizeMode(
            0,
            QtWidgets.QHeaderView.ResizeToContents,
        )
        queue_header.setSectionResizeMode(1, QtWidgets.QHeaderView.Stretch)
        queue_header.setSectionResizeMode(
            2,
            QtWidgets.QHeaderView.ResizeToContents,
        )
        queue_header.setSectionResizeMode(
            3,
            QtWidgets.QHeaderView.ResizeToContents,
        )
        queue_header.setSectionResizeMode(
            4,
            QtWidgets.QHeaderView.ResizeToContents,
        )
        self.training_queue_table.itemSelectionChanged.connect(
            self._update_training_queue_controls
        )
        layout.addWidget(self.training_queue_table)

        button_grid = QtWidgets.QGridLayout()
        self.training_queue_add_button = QtWidgets.QPushButton(
            "Add Audited Configuration"
        )
        self.training_queue_start_button = QtWidgets.QPushButton("Start Queue")
        self.training_queue_stop_button = QtWidgets.QPushButton(
            "Stop After Current"
        )
        self.training_queue_retry_button = QtWidgets.QPushButton(
            "Retry Selected"
        )
        self.training_queue_remove_button = QtWidgets.QPushButton(
            "Remove Selected"
        )
        self.training_queue_clear_button = QtWidgets.QPushButton(
            "Clear Finished"
        )
        self.training_queue_add_button.clicked.connect(
            self._add_audited_configuration_to_queue
        )
        self.training_queue_start_button.clicked.connect(
            self._start_training_queue
        )
        self.training_queue_stop_button.clicked.connect(
            self._stop_training_queue_after_current
        )
        self.training_queue_retry_button.clicked.connect(
            self._retry_selected_training_queue_item
        )
        self.training_queue_remove_button.clicked.connect(
            self._remove_selected_training_queue_item
        )
        self.training_queue_clear_button.clicked.connect(
            self._clear_finished_training_queue_items
        )
        button_grid.addWidget(self.training_queue_add_button, 0, 0)
        button_grid.addWidget(self.training_queue_start_button, 0, 1)
        button_grid.addWidget(self.training_queue_stop_button, 0, 2)
        button_grid.addWidget(self.training_queue_retry_button, 1, 0)
        button_grid.addWidget(self.training_queue_remove_button, 1, 1)
        button_grid.addWidget(self.training_queue_clear_button, 1, 2)
        for column in range(3):
            button_grid.setColumnStretch(column, 1)
        layout.addLayout(button_grid)

        self.training_queue_status_label = QtWidgets.QLabel()
        self.training_queue_status_label.setWordWrap(True)
        self.training_queue_status_label.setTextInteractionFlags(
            QtCore.Qt.TextSelectableByMouse
        )
        layout.addWidget(self.training_queue_status_label)
        self._refresh_training_queue_table()
        return group

    def _build_class_balancing_widget(self) -> QtWidgets.QWidget:
        """Build algorithm-independent minority-class weighting controls."""

        group = QtWidgets.QGroupBox("Class balancing (shared by RF and SVM)")
        layout = QtWidgets.QGridLayout(group)
        hint = QtWidgets.QLabel(
            "Give the checked classes extra training weight, on top of the "
            "automatic inverse-frequency balancing. Higher weight raises that "
            "class's recall but can cause over-prediction. For the hierarchical "
            "target this applies to the stability stage (Chatter/Stable/"
            "Transition)."
        )
        hint.setWordWrap(True)
        hint.setStyleSheet(f"color: {SECONDARY_TEXT_COLOR};")
        layout.addWidget(hint, 0, 0, 1, 4)
        self.minority_class_checkboxes: dict[int, QtWidgets.QCheckBox] = {}
        for column, (label_id, name) in enumerate(MINORITY_CLASS_CHOICES):
            checkbox = QtWidgets.QCheckBox(name)
            checkbox.toggled.connect(self._on_training_form_changed)
            layout.addWidget(checkbox, 1, column)
            self.minority_class_checkboxes[label_id] = checkbox
        layout.addWidget(QtWidgets.QLabel("Weight factor"), 2, 0)
        self.minority_boost_spin = QtWidgets.QDoubleSpinBox()
        self.minority_boost_spin.setRange(1.0, 5.0)
        self.minority_boost_spin.setSingleStep(0.5)
        self.minority_boost_spin.setDecimals(1)
        self.minority_boost_spin.setValue(DEFAULT_MINORITY_BOOST)
        self.minority_boost_spin.setToolTip(
            "Multiplier for the checked classes' training weight. 1.0 = no "
            "extra boost. Lower this if a class (e.g. Transition) is being "
            "over-predicted."
        )
        self.minority_boost_spin.valueChanged.connect(
            self._on_training_form_changed
        )
        layout.addWidget(self.minority_boost_spin, 2, 1)

        layout.addWidget(QtWidgets.QLabel("Transition counts as"), 3, 0)
        self.transition_target_combo = QtWidgets.QComboBox()
        for label, value in TRANSITION_TARGET_CHOICES:
            self.transition_target_combo.addItem(label, value)
        self.transition_target_combo.setToolTip(
            "How windows the labeler marked as Stability Transition are used. "
            "Merge them into Stable/Chatter or discard them if Transition is an "
            "over-labelled catch-all. For the hierarchical target, discarded "
            "transition windows still train the Air-Cut/Cutting stage."
        )
        self.transition_target_combo.currentIndexChanged.connect(
            self._on_training_form_changed
        )
        layout.addWidget(self.transition_target_combo, 3, 1, 1, 2)

        layout.addWidget(QtWidgets.QLabel("Entry/exit stability"), 4, 0)
        self.entry_exit_stability_combo = QtWidgets.QComboBox()
        for label, value in ENTRY_EXIT_STABILITY_CHOICES:
            self.entry_exit_stability_combo.addItem(label, value)
        self.entry_exit_stability_combo.setToolTip(
            "Tool entry/exit windows carry their own stability label. Include "
            "them in the stability stage, or discard them (they still train the "
            "Air-Cut/Cutting stage of a hierarchical target). For the flat "
            "architecture comparison, discard removes the complete boundary "
            "window because a flat model cannot retain engagement information "
            "without assigning a stability/output class."
        )
        self.entry_exit_stability_combo.currentIndexChanged.connect(
            self._on_training_form_changed
        )
        layout.addWidget(self.entry_exit_stability_combo, 4, 1, 1, 2)
        layout.setColumnStretch(3, 1)
        return group

    def _build_windowing_widget(self) -> QtWidgets.QWidget:
        """Build algorithm-independent feature-window controls."""

        group = QtWidgets.QGroupBox(
            "Windowing and temporal decoding (shared by RF and SVM)"
        )
        layout = QtWidgets.QGridLayout(group)

        self.window_revs_spin = QtWidgets.QDoubleSpinBox()
        self.window_revs_spin.setRange(0.25, 64.0)
        self.window_revs_spin.setDecimals(2)
        self.window_revs_spin.setSingleStep(0.25)
        self.window_revs_spin.setValue(DEFAULT_ML_WINDOW_REVS)
        self.window_revs_spin.setSuffix(" rev")
        self.window_revs_spin.setToolTip(
            "Requested physical window length in spindle revolutions. "
            "The sample limits may clamp the effective length."
        )

        self.min_window_samples_spin = QtWidgets.QSpinBox()
        self.min_window_samples_spin.setRange(64, 1_048_576)
        self.min_window_samples_spin.setValue(
            DEFAULT_ML_MIN_WINDOW_SAMPLES
        )
        self.min_window_samples_spin.setGroupSeparatorShown(True)
        self.min_window_samples_spin.setSuffix(" samples")
        self.min_window_samples_spin.setToolTip(
            "Lower bound applied after converting revolutions to samples."
        )

        self.max_window_samples_spin = QtWidgets.QSpinBox()
        self.max_window_samples_spin.setRange(64, 1_048_576)
        self.max_window_samples_spin.setValue(
            DEFAULT_ML_MAX_WINDOW_SAMPLES
        )
        self.max_window_samples_spin.setGroupSeparatorShown(True)
        self.max_window_samples_spin.setSuffix(" samples")
        self.max_window_samples_spin.setToolTip(
            "Upper bound applied after converting revolutions to samples."
        )

        self.window_overlap_spin = QtWidgets.QDoubleSpinBox()
        self.window_overlap_spin.setRange(0.0, 90.0)
        self.window_overlap_spin.setDecimals(1)
        self.window_overlap_spin.setSingleStep(5.0)
        self.window_overlap_spin.setValue(
            (1.0 - DEFAULT_ML_STEP_RATIO) * 100.0
        )
        self.window_overlap_spin.setSuffix(" %")
        self.window_overlap_spin.setToolTip(
            "Percentage shared by consecutive windows. More overlap creates "
            "more, more strongly correlated training rows."
        )

        self.prediction_spacing_mode_combo = QtWidgets.QComboBox()
        self.prediction_spacing_mode_combo.addItem(
            "Overlap percentage",
            PREDICTION_SPACING_MODE_OVERLAP,
        )
        self.prediction_spacing_mode_combo.addItem(
            "Fixed time spacing",
            PREDICTION_SPACING_MODE_FIXED_MS,
        )
        self.prediction_spacing_mode_combo.setToolTip(
            "Choose whether the prediction hop follows the effective window "
            "length or remains fixed in milliseconds across machines."
        )

        self.prediction_spacing_ms_spin = QtWidgets.QDoubleSpinBox()
        self.prediction_spacing_ms_spin.setRange(0.1, 60_000.0)
        self.prediction_spacing_ms_spin.setDecimals(1)
        self.prediction_spacing_ms_spin.setSingleStep(0.5)
        self.prediction_spacing_ms_spin.setValue(
            DEFAULT_PREDICTION_SPACING_MS
        )
        self.prediction_spacing_ms_spin.setSuffix(" ms")
        self.prediction_spacing_ms_spin.setToolTip(
            "Requested centre-to-centre spacing between predictions. Sample "
            "rounding may change the effective value slightly. If the requested "
            "hop exceeds the feature window, it is clamped to one window."
        )

        self.sequence_decoding_combo = QtWidgets.QComboBox()
        self.sequence_decoding_combo.addItem(
            "Viterbi sequence decoding",
            "viterbi",
        )
        self.sequence_decoding_combo.addItem(
            "Smoothed probabilities only",
            "smooth",
        )
        self.sequence_decoding_combo.addItem(
            "Off — raw window predictions",
            "off",
        )
        self.sequence_decoding_combo.setToolTip(
            "Viterbi uses class-transition probabilities to choose a coherent "
            "sequence. Smoothed mode uses the locally averaged probabilities. "
            "Off bypasses probability smoothing, sequence rules, and minimum-"
            "run cleanup."
        )

        self.probability_smoothing_combo = QtWidgets.QComboBox()
        for smoothing_windows in (1, 3, 5, 7, 9, 11):
            label = (
                "1 window (no averaging)"
                if smoothing_windows == 1
                else f"{smoothing_windows} windows"
            )
            self.probability_smoothing_combo.addItem(
                label,
                smoothing_windows,
            )
        self.probability_smoothing_combo.setCurrentIndex(
            self.probability_smoothing_combo.findData(
                DEFAULT_PROBABILITY_SMOOTHING_WINDOWS
            )
        )
        self.probability_smoothing_combo.setToolTip(
            "Centered equal-weight moving average of class probabilities. "
            "This averages probability vectors, never numeric class IDs."
        )

        self.minimum_decoded_run_ms_spin = QtWidgets.QDoubleSpinBox()
        self.minimum_decoded_run_ms_spin.setRange(0.0, 60_000.0)
        self.minimum_decoded_run_ms_spin.setDecimals(1)
        self.minimum_decoded_run_ms_spin.setSingleStep(5.0)
        self.minimum_decoded_run_ms_spin.setSpecialValueText(
            "Automatic (2 hops)"
        )
        self.minimum_decoded_run_ms_spin.setSuffix(" ms")
        self.minimum_decoded_run_ms_spin.setToolTip(
            "Shortest non-protected decoded class run. Automatic preserves the "
            "established two-hop cleanup. A physical duration is rounded up to "
            "a whole number of effective prediction hops."
        )

        layout.addWidget(QtWidgets.QLabel("Length"), 0, 0)
        layout.addWidget(self.window_revs_spin, 0, 1)
        layout.addWidget(QtWidgets.QLabel("Overlap"), 0, 2)
        layout.addWidget(self.window_overlap_spin, 0, 3)
        layout.addWidget(QtWidgets.QLabel("Minimum"), 1, 0)
        layout.addWidget(self.min_window_samples_spin, 1, 1)
        layout.addWidget(QtWidgets.QLabel("Maximum"), 1, 2)
        layout.addWidget(self.max_window_samples_spin, 1, 3)
        layout.addWidget(QtWidgets.QLabel("Hop definition"), 2, 0)
        layout.addWidget(self.prediction_spacing_mode_combo, 2, 1)
        layout.addWidget(QtWidgets.QLabel("Prediction spacing"), 2, 2)
        layout.addWidget(self.prediction_spacing_ms_spin, 2, 3)
        layout.addWidget(QtWidgets.QLabel("Sequence decoding"), 3, 0)
        layout.addWidget(self.sequence_decoding_combo, 3, 1)
        layout.addWidget(QtWidgets.QLabel("Probability smoothing"), 3, 2)
        layout.addWidget(self.probability_smoothing_combo, 3, 3)
        layout.addWidget(QtWidgets.QLabel("Minimum decoded run"), 4, 0)
        layout.addWidget(self.minimum_decoded_run_ms_spin, 4, 1)

        self.windowing_reset_button = QtWidgets.QPushButton(
            "Reset Window Defaults"
        )
        self.windowing_reset_button.clicked.connect(
            self._reset_windowing_defaults
        )
        layout.addWidget(self.windowing_reset_button, 4, 2, 1, 2)

        self.windowing_example_label = QtWidgets.QLabel()
        self.windowing_example_label.setWordWrap(True)
        self.windowing_example_label.setTextInteractionFlags(
            QtCore.Qt.TextSelectableByMouse
        )
        self.windowing_example_label.setStyleSheet(
            f"color: {SECONDARY_TEXT_COLOR};"
        )
        layout.addWidget(self.windowing_example_label, 5, 0, 1, 4)

        self.window_revs_spin.valueChanged.connect(
            self._on_windowing_changed
        )
        self.window_overlap_spin.valueChanged.connect(
            self._on_windowing_changed
        )
        self.prediction_spacing_mode_combo.currentIndexChanged.connect(
            self._on_prediction_spacing_mode_changed
        )
        self.prediction_spacing_ms_spin.valueChanged.connect(
            self._on_windowing_changed
        )
        self.sequence_decoding_combo.currentIndexChanged.connect(
            self._on_sequence_decoding_mode_changed
        )
        self.probability_smoothing_combo.currentIndexChanged.connect(
            self._on_windowing_changed
        )
        self.minimum_decoded_run_ms_spin.valueChanged.connect(
            self._on_windowing_changed
        )
        self.min_window_samples_spin.valueChanged.connect(
            self._on_min_window_samples_changed
        )
        self.max_window_samples_spin.valueChanged.connect(
            self._on_max_window_samples_changed
        )
        self._synchronize_window_sample_bounds()
        self._update_prediction_spacing_controls()
        self._update_sequence_decoding_controls()
        self._update_windowing_example()
        return group

    def _build_rf_parameter_widget(self) -> QtWidgets.QWidget:
        """Build extensible Random-Forest controls for the training request."""

        widget = QtWidgets.QWidget()
        layout = QtWidgets.QGridLayout(widget)
        layout.setContentsMargins(0, 0, 0, 0)
        self.rf_trees_spin = QtWidgets.QSpinBox()
        self.rf_trees_spin.setRange(10, 5000)
        self.rf_trees_spin.setValue(400)
        self.rf_max_depth_spin = QtWidgets.QSpinBox()
        self.rf_max_depth_spin.setRange(0, 256)
        self.rf_max_depth_spin.setSpecialValueText("Unlimited")
        self.rf_min_split_spin = QtWidgets.QSpinBox()
        self.rf_min_split_spin.setRange(2, 1000)
        self.rf_min_split_spin.setValue(2)
        self.rf_min_leaf_spin = QtWidgets.QSpinBox()
        self.rf_min_leaf_spin.setRange(1, 1000)
        self.rf_min_leaf_spin.setValue(2)
        self.rf_max_features_combo = QtWidgets.QComboBox()
        self.rf_max_features_combo.addItem("Square root", "sqrt")
        self.rf_max_features_combo.addItem("Log2", "log2")
        self.rf_max_features_combo.addItem("All features", None)
        self.rf_max_features_combo.addItem("60 percent", 0.6)
        self.rf_max_features_combo.addItem("80 percent", 0.8)
        self.rf_class_weight_combo = QtWidgets.QComboBox()
        self.rf_class_weight_combo.addItem(
            "Balanced per tree",
            "balanced_subsample",
        )
        self.rf_class_weight_combo.addItem("Balanced", "balanced")
        self.rf_class_weight_combo.addItem("None", None)
        self.rf_bootstrap_checkbox = QtWidgets.QCheckBox("Bootstrap samples")
        self.rf_bootstrap_checkbox.setChecked(True)
        self.rf_search_checkbox = QtWidgets.QCheckBox(
            "Run compact hyperparameter search"
        )
        self.rf_search_checkbox.setChecked(True)

        controls = (
            ("Trees", self.rf_trees_spin),
            ("Maximum depth", self.rf_max_depth_spin),
            ("Minimum samples to split", self.rf_min_split_spin),
            ("Minimum samples per leaf", self.rf_min_leaf_spin),
            ("Features considered per split", self.rf_max_features_combo),
            ("Class weighting", self.rf_class_weight_combo),
        )
        for index, (label, control) in enumerate(controls):
            row = index // 2
            column = (index % 2) * 2
            layout.addWidget(QtWidgets.QLabel(label), row, column)
            layout.addWidget(control, row, column + 1)
        layout.addWidget(self.rf_bootstrap_checkbox, 3, 0, 1, 2)
        layout.addWidget(self.rf_search_checkbox, 3, 2, 1, 2)
        layout.setColumnStretch(1, 1)
        layout.setColumnStretch(3, 1)

        for control in (
            self.rf_trees_spin,
            self.rf_max_depth_spin,
            self.rf_min_split_spin,
            self.rf_min_leaf_spin,
        ):
            control.valueChanged.connect(self._on_training_form_changed)
        for control in (
            self.rf_max_features_combo,
            self.rf_class_weight_combo,
        ):
            control.currentIndexChanged.connect(
                self._on_training_form_changed
            )
        self.rf_bootstrap_checkbox.toggled.connect(
            self._on_training_form_changed
        )
        self.rf_search_checkbox.toggled.connect(
            self._on_training_form_changed
        )
        return widget

    def _build_svm_parameter_widget(self) -> QtWidgets.QWidget:
        """Build the initial SVM controls without coupling UI to sklearn."""

        widget = QtWidgets.QWidget()
        layout = QtWidgets.QGridLayout(widget)
        layout.setContentsMargins(0, 0, 0, 0)
        self.svm_kernel_combo = QtWidgets.QComboBox()
        self.svm_kernel_combo.addItem("Radial basis function (RBF)", "rbf")
        self.svm_kernel_combo.addItem("Linear", "linear")
        self.svm_kernel_combo.addItem("Polynomial", "poly")
        self.svm_kernel_combo.addItem("Sigmoid", "sigmoid")
        self.svm_c_spin = QtWidgets.QDoubleSpinBox()
        self.svm_c_spin.setRange(0.000001, 1_000_000.0)
        self.svm_c_spin.setDecimals(6)
        self.svm_c_spin.setValue(1.0)
        self.svm_gamma_combo = QtWidgets.QComboBox()
        self.svm_gamma_combo.setEditable(True)
        self.svm_gamma_combo.addItem("scale")
        self.svm_gamma_combo.addItem("auto")
        self.svm_degree_spin = QtWidgets.QSpinBox()
        self.svm_degree_spin.setRange(1, 10)
        self.svm_degree_spin.setValue(3)
        self.svm_class_weight_combo = QtWidgets.QComboBox()
        self.svm_class_weight_combo.addItem("Balanced", "balanced")
        self.svm_class_weight_combo.addItem("None", None)
        self.svm_search_checkbox = QtWidgets.QCheckBox(
            "Run compact hyperparameter search"
        )
        self.svm_search_checkbox.setChecked(True)

        controls = (
            ("Kernel", self.svm_kernel_combo),
            ("C (regularization)", self.svm_c_spin),
            ("Gamma", self.svm_gamma_combo),
            ("Polynomial degree", self.svm_degree_spin),
            ("Class weighting", self.svm_class_weight_combo),
        )
        for index, (label, control) in enumerate(controls):
            row = index // 2
            column = (index % 2) * 2
            layout.addWidget(QtWidgets.QLabel(label), row, column)
            layout.addWidget(control, row, column + 1)
        layout.addWidget(self.svm_search_checkbox, 3, 0, 1, 4)
        layout.setColumnStretch(1, 1)
        layout.setColumnStretch(3, 1)

        self.svm_kernel_combo.currentIndexChanged.connect(
            self._on_training_form_changed
        )
        self.svm_c_spin.valueChanged.connect(
            self._on_training_form_changed
        )
        self.svm_gamma_combo.currentTextChanged.connect(
            self._on_training_form_changed
        )
        self.svm_degree_spin.valueChanged.connect(
            self._on_training_form_changed
        )
        self.svm_class_weight_combo.currentIndexChanged.connect(
            self._on_training_form_changed
        )
        self.svm_search_checkbox.toggled.connect(
            self._on_training_form_changed
        )
        return widget

    def _build_analysis_tab(self) -> QtWidgets.QWidget:
        page = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(page)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)

        form = QtWidgets.QGridLayout()
        form.setColumnStretch(1, 1)
        form.addWidget(QtWidgets.QLabel("Selected model"), 0, 0)
        self.analysis_model_label = QtWidgets.QLabel("-")
        self.analysis_model_label.setWordWrap(True)
        self.analysis_model_label.setTextInteractionFlags(
            QtCore.Qt.TextSelectableByMouse
        )
        form.addWidget(self.analysis_model_label, 0, 1, 1, 3)

        form.addWidget(QtWidgets.QLabel("Hierarchical stage"), 1, 0)
        self.analysis_component_combo = QtWidgets.QComboBox()
        self.analysis_component_combo.addItem("Stability", "stability")
        self.analysis_component_combo.addItem("Engagement", "engagement")
        self.analysis_component_combo.setEnabled(False)
        form.addWidget(self.analysis_component_combo, 1, 1)

        form.addWidget(QtWidgets.QLabel("Permutation repeats"), 1, 2)
        self.analysis_repeats_spin = QtWidgets.QSpinBox()
        self.analysis_repeats_spin.setRange(1, 100)
        self.analysis_repeats_spin.setValue(10)
        form.addWidget(self.analysis_repeats_spin, 1, 3)

        form.addWidget(QtWidgets.QLabel("Max evaluation windows"), 2, 0)
        self.analysis_max_windows_spin = QtWidgets.QSpinBox()
        self.analysis_max_windows_spin.setRange(0, 10_000_000)
        self.analysis_max_windows_spin.setSpecialValueText("All")
        form.addWidget(self.analysis_max_windows_spin, 2, 1)

        form.addWidget(QtWidgets.QLabel("Evaluation set"), 2, 2)
        self.analysis_evaluation_combo = QtWidgets.QComboBox()
        self.analysis_evaluation_combo.addItem(
            "Stored independent test split",
            "test",
        )
        self.analysis_evaluation_combo.addItem(
            "Reconstructed validation split",
            "validation",
        )
        self.analysis_evaluation_combo.addItem(
            "Full dataset (optimistic)",
            "full",
        )
        form.addWidget(self.analysis_evaluation_combo, 2, 3)
        layout.addLayout(form)

        button_row = QtWidgets.QHBoxLayout()
        self.analysis_start_button = QtWidgets.QPushButton(
            "Calculate Permutation Importance"
        )
        self.analysis_cancel_button = QtWidgets.QPushButton("Cancel")
        self.analysis_export_button = QtWidgets.QPushButton("Export CSV ...")
        self.analysis_cancel_button.setEnabled(False)
        self.analysis_export_button.setEnabled(False)
        self.analysis_start_button.clicked.connect(self._start_analysis)
        self.analysis_cancel_button.clicked.connect(self._runner.cancel)
        self.analysis_export_button.clicked.connect(self._export_analysis_csv)
        button_row.addWidget(self.analysis_start_button)
        button_row.addWidget(self.analysis_cancel_button)
        button_row.addWidget(self.analysis_export_button)
        button_row.addStretch(1)
        layout.addLayout(button_row)

        self.analysis_status_label = QtWidgets.QLabel("Select a model to analyze.")
        self.analysis_status_label.setWordWrap(True)
        self.analysis_status_label.setTextInteractionFlags(
            QtCore.Qt.TextSelectableByMouse
        )
        layout.addWidget(self.analysis_status_label)

        self.analysis_table = QtWidgets.QTableWidget(0, 4)
        self.analysis_table.setHorizontalHeaderLabels(
            ["Rank", "Feature", "Importance Mean", "Importance Std"]
        )
        self.analysis_table.setEditTriggers(
            QtWidgets.QAbstractItemView.NoEditTriggers
        )
        self.analysis_table.setAlternatingRowColors(True)
        self.analysis_table.setSortingEnabled(True)
        analysis_header = self.analysis_table.horizontalHeader()
        for column in range(4):
            analysis_header.setSectionResizeMode(
                column,
                QtWidgets.QHeaderView.Interactive,
            )
        analysis_header.setStretchLastSection(False)
        for column, width in enumerate((65, 330, 150, 150)):
            self.analysis_table.setColumnWidth(column, width)
        self.analysis_table.sortItems(
            2,
            QtCore.Qt.DescendingOrder,
        )
        layout.addWidget(self.analysis_table, stretch=1)
        return page

    @staticmethod
    def _path_edit() -> QtWidgets.QLineEdit:
        edit = QtWidgets.QLineEdit()
        edit.setClearButtonEnabled(True)
        return edit

    @staticmethod
    def _add_path_row(
        layout: QtWidgets.QGridLayout,
        row: int,
        label: str,
        edit: QtWidgets.QLineEdit,
        callback,
    ) -> int:
        layout.addWidget(QtWidgets.QLabel(label), row, 0)
        layout.addWidget(edit, row, 1)
        button = QtWidgets.QPushButton("Choose ...")
        button.clicked.connect(callback)
        layout.addWidget(button, row, 2)
        return row + 1

    def _connect_runner(self) -> None:
        self._runner.progress.connect(self._on_runner_progress)
        self._runner.result.connect(self._on_runner_result)
        self._runner.error.connect(self._on_runner_error)
        self._runner.cancelled.connect(self._on_runner_cancelled)
        self._runner.finished.connect(self._on_runner_finished)
        self._runner.stalled.connect(self._on_runner_stalled)

    def set_context(
        self,
        *,
        document: Any | None,
        data_dir: str,
        labels_dir: str,
    ) -> None:
        """Update run defaults and defer expensive work until the page is visible."""

        document_changed = self.document is not document
        self.document = document
        self._update_current_document_prediction_summary()
        self._invalidate_current_document_prediction_plot()
        self._update_windowing_example()
        self._data_dir = str(data_dir or "")
        self._labels_dir = str(labels_dir or "")
        if not self.training_data_edit.text().strip() and self._data_dir:
            self.training_data_edit.setText(self._data_dir)
        if not self.training_labels_edit.text().strip() and self._labels_dir:
            self.training_labels_edit.setText(self._labels_dir)
        machine_name = self._current_machine_name()
        metadata = getattr(self.document, "metadata", None)
        metadata = metadata if isinstance(metadata, dict) else {}
        scope = project_machine_scope(
            project_reference_from_metadata(metadata),
            machine_name,
        )
        if scope and document_changed:
            self._preferred_machine_scopes = {scope}
            self.machine_scope_combo.setCurrentIndex(
                self.machine_scope_combo.findData("selected")
            )
            self._apply_preferred_machine_checks()
        self._pending_resolution_machine = machine_name
        if self.isVisible():
            self._refresh_current_model_resolution(machine_name)
            self._pending_resolution_machine = None
        else:
            display_machine = machine_name or "unknown machine"
            self.model_resolution_label.setText(
                f"Model resolution for {display_machine} will be shown "
                "when the ML page is opened."
            )

    def _current_machine_name(self) -> str:
        metadata = getattr(self.document, "metadata", None)
        metadata = metadata if isinstance(metadata, dict) else {}
        return str(
            metadata.get("machine")
            or metadata.get("machine_name")
            or ""
        ).strip()

    def _update_current_document_prediction_summary(self) -> None:
        """Refresh the cheap provenance and model-mismatch summary."""

        if not hasattr(self, "probability_plot"):
            return
        document = self.document
        has_document = document is not None
        self.recalculate_proposal_button.setEnabled(has_document)
        self.compare_proposal_button.setEnabled(has_document)
        if document is None:
            self.current_proposal_label.setText(
                "Open a measurement to inspect its current label provenance."
            )
            self.proposal_mismatch_label.clear()
            return

        origin = dict(
            getattr(document, "current_label_origin", {}) or {}
        )
        source_name = str(
            origin.get("display_name")
            or origin.get("source_id")
            or "Current label state"
        )
        proposal_model_id = str(
            origin.get("auto_model_id")
            or getattr(document, "auto_model_id", "")
            or ""
        )
        model_id_lower = proposal_model_id.lower()
        inferred_algorithm = (
            "Support Vector Machine (SVM)"
            if "-svm-" in model_id_lower
            else "Random Forest"
            if "-rf_only-" in model_id_lower
            else "trained ML model"
            if proposal_model_id
            else "human/manual"
        )
        algorithm = str(
            origin.get("algorithm")
            or origin.get("auto_label_mode")
            or origin.get("method_family")
            or inferred_algorithm
        )
        active_name = (
            os.path.basename(self._resolved_model_path)
            if self._resolved_model_path
            else "none"
        )
        saved_text = (
            "saved labels"
            if bool(origin.get("loaded_from_saved_labels"))
            else "current live/workspace labels"
        )
        self.current_proposal_label.setText(
            f"Displayed source: {source_name} ({saved_text})\n"
            f"Algorithm: {algorithm}\n"
            f"Proposal model: {proposal_model_id or '-'}\n"
            "Post-processing: "
            + format_postprocessing_details(origin.get("postprocessing"))
            + "\n"
            "Measured inference: "
            + format_runtime_performance(
                origin.get("runtime_performance")
            )
            + "\n"
            f"Active model for this measurement: {active_name}"
        )

        mismatch = bool(
            proposal_model_id
            and self._resolved_model_path
            and os.path.basename(self._resolved_model_path)
            not in proposal_model_id
        )
        self.proposal_mismatch_label.setText(
            "Warning: the displayed labels originate from a different model "
            "than the active model. Re-run to replace the editable proposal, "
            "or compare first without changing labels."
            if mismatch
            else ""
        )

    def _invalidate_current_document_prediction_plot(self) -> None:
        """Mark the plot stale and only start its work while this page is open."""

        self._proposal_plot_generation += 1
        self._proposal_plot_pending = True
        document = self.document
        probabilities = getattr(document, "auto_label_proba", None)
        classes = getattr(document, "auto_label_proba_classes", None)
        if document is None:
            self.probability_status_label.setText(
                "No sample-wise class probabilities are available."
            )
        elif probabilities is None or classes is None:
            self.probability_status_label.setText(
                "No sample-wise probabilities are stored for the displayed "
                "labels. Re-run the ML proposal to generate them."
            )
        elif not self.isVisible():
            self.probability_status_label.setText(
                "The probability plot will be prepared when the ML page is opened."
            )
        if self.isVisible():
            self._start_current_document_prediction_plot()

    def _start_current_document_prediction_plot(self) -> None:
        """Start asynchronous validation and downsampling for the current plot."""

        generation = self._proposal_plot_generation
        if generation in self._proposal_plot_workers:
            return
        self._proposal_plot_pending = False
        self.probability_plot.clear_plot()
        document = self.document
        if document is None:
            self.probability_status_label.setText(
                "No sample-wise class probabilities are available."
            )
            self._reset_probability_plot_view()
            return

        probabilities = getattr(document, "auto_label_proba", None)
        classes = getattr(document, "auto_label_proba_classes", None)
        if probabilities is None or classes is None:
            self.probability_status_label.setText(
                "No sample-wise probabilities are stored for the displayed "
                "labels. Re-run the ML proposal to generate them."
            )
            self._reset_probability_plot_view()
            return
        self.probability_status_label.setText(
            "Preparing the probability plot in the background ..."
        )
        worker = _CurrentProposalPlotWorker(
            generation,
            probabilities=probabilities,
            classes=classes,
            sample_count=len(document.signal_x),
            sample_rate_hz=float(document.fs),
            duration_s=float(document.total_duration_s),
        )
        self._proposal_plot_workers[generation] = worker
        worker.finished.connect(self._on_current_proposal_plot_finished)
        worker.failed.connect(self._on_current_proposal_plot_failed)
        get_background_task_manager().start_task(
            worker,
            name="ML current-proposal probability plot",
            finish_signals=(worker.finished, worker.failed),
        )

    @QtCore.Slot(int, object)
    def _on_current_proposal_plot_finished(
        self,
        generation: int,
        plot_data_value: object,
    ) -> None:
        self._proposal_plot_workers.pop(int(generation), None)
        if int(generation) != self._proposal_plot_generation:
            return
        if not isinstance(plot_data_value, _CurrentProposalPlotData):
            self._show_current_proposal_plot_error(
                "Probability plot preparation returned an unexpected result."
            )
            return
        if not self.isVisible():
            self._proposal_plot_pending = True
            return
        self._apply_current_proposal_plot_data(plot_data_value)

    @QtCore.Slot(int, str)
    def _on_current_proposal_plot_failed(
        self,
        generation: int,
        message: str,
    ) -> None:
        self._proposal_plot_workers.pop(int(generation), None)
        if int(generation) != self._proposal_plot_generation:
            return
        if not self.isVisible():
            self._proposal_plot_pending = True
            return
        self._show_current_proposal_plot_error(message)

    def _show_current_proposal_plot_error(self, message: str) -> None:
        self.probability_plot.clear_plot()
        self.probability_status_label.setText(str(message))
        self._reset_probability_plot_view()

    def _apply_current_proposal_plot_data(
        self,
        plot_data: _CurrentProposalPlotData,
    ) -> None:
        """Perform only the bounded final Qt draw on the GUI thread."""

        self.probability_plot.clear_plot()
        legend_entries: list[dict[str, Any]] = []
        for label_id, probabilities in plot_data.class_series:
            color, label_name = LABEL_COLOR_MAP.get(
                int(label_id),
                ("#555555", f"Class {label_id}"),
            )
            item = self.probability_plot.plot(
                plot_data.times_s,
                probabilities,
                pen=pg.mkPen(color=color, width=1.5),
            )
            legend_entries.append(
                {
                    "label": label_name,
                    "color": color,
                    "state_key": f"class:{int(label_id)}",
                    "callback": item.setVisible,
                }
            )
        self.probability_plot.set_overlay_legend(legend_entries)
        self._reset_probability_plot_view()
        self.probability_status_label.setText(
            f"{len(plot_data.class_series)} class probabilities over "
            f"{plot_data.duration_s:.3f} s"
            + (
                f" (displayed every {plot_data.stride} samples)"
                if plot_data.stride > 1
                else ""
            )
            + "."
        )

    def _training_machine_scope(self) -> str:
        scopes = self._training_machine_scopes()
        if not scopes:
            return "global"
        if len(scopes) == 1:
            return scopes[0]
        return "multiple"

    def _training_machine_scopes(self) -> tuple[str, ...]:
        if self.machine_scope_combo.currentData() != "selected":
            return ()
        scopes = {
            str(item.data(QtCore.Qt.UserRole))
            for item_index in range(self.machine_selection_list.count())
            if (
                (item := self.machine_selection_list.item(item_index))
                is not None
                and item.checkState() == QtCore.Qt.Checked
                and item.data(QtCore.Qt.UserRole)
            )
        }
        return tuple(sorted(scopes))

    def _training_labeler_ids(self) -> tuple[str, ...]:
        """Return checked labelers; an empty tuple means all labelers."""

        if self.labeler_scope_combo.currentData() != "selected":
            return ()
        labeler_ids = {
            str(item.data(QtCore.Qt.UserRole))
            for item_index in range(self.labeler_selection_list.count())
            if (
                (item := self.labeler_selection_list.item(item_index))
                is not None
                and item.checkState() == QtCore.Qt.Checked
                and item.data(QtCore.Qt.UserRole)
            )
        }
        return tuple(sorted(labeler_ids))

    def _refresh_current_model_resolution(self, machine_name: str) -> None:
        self._resolution_generation += 1
        generation = self._resolution_generation
        display_machine = machine_name or "unknown machine"
        self.model_resolution_label.setText(
            f"Resolving the effective model for {display_machine} ..."
        )
        metadata = getattr(self.document, "metadata", None)
        metadata = metadata if isinstance(metadata, dict) else {}
        worker = _ModelResolutionWorker(
            generation,
            machine_name,
            project_reference_from_metadata(metadata),
        )
        self._resolution_workers[generation] = worker
        worker.finished.connect(self._on_model_resolution_finished)
        worker.failed.connect(self._on_model_resolution_failed)
        get_background_task_manager().start_task(
            worker,
            name=f"ML model resolution: {display_machine}",
            finish_signals=(worker.finished, worker.failed),
        )

    @QtCore.Slot(int, str, object)
    def _on_model_resolution_finished(
        self,
        generation: int,
        machine_name: str,
        resolved: object,
    ) -> None:
        self._resolution_workers.pop(int(generation), None)
        if int(generation) != self._resolution_generation:
            return
        path = getattr(resolved, "path", None)
        self._resolved_model_path = str(path) if path else None
        scope = str(getattr(resolved, "scope", "none"))
        reason = str(getattr(resolved, "reason", ""))
        display_machine = machine_name or "unknown machine"
        model_name = os.path.basename(str(path)) if path else "none"
        self.model_resolution_label.setText(
            f"For {display_machine}: {model_name} [{scope}]\n{reason}"
        )
        self._update_current_document_prediction_summary()

    @QtCore.Slot(int, str)
    def _on_model_resolution_failed(
        self,
        generation: int,
        message: str,
    ) -> None:
        self._resolution_workers.pop(int(generation), None)
        if int(generation) != self._resolution_generation:
            return
        self.model_resolution_label.setText(
            f"Model resolution failed: {message}"
        )
        self._resolved_model_path = None
        self._update_current_document_prediction_summary()

    def has_running_operation(self) -> bool:
        return self._runner.is_running

    def shutdown_runner(self) -> bool:
        if self._active_operation != "train_queue":
            return self._runner.shutdown()
        self._queue_active = False
        self._queue_shutdown_in_progress = True
        try:
            stopped = self._runner.shutdown()
            item_id = self._queue_current_item_id
            if item_id:
                try:
                    if (
                        self._queue_store.get(item_id).status
                        == QUEUE_STATUS_RUNNING
                    ):
                        self._queue_store.mark_interrupted(
                            item_id,
                            "The application closed while this queue item was running.",
                        )
                except (OSError, TrainingQueueError):
                    pass
            return stopped
        finally:
            self._queue_shutdown_in_progress = False

    def cancel_running_operation(self) -> None:
        self._runner.cancel()

    def showEvent(self, event: QtGui.QShowEvent) -> None:  # noqa: N802
        super().showEvent(event)
        if self._proposal_plot_pending:
            self._start_current_document_prediction_plot()
        if self._machine_discovery_pending:
            self._machine_discovery_timer.start()
        if self._pending_resolution_machine is not None:
            machine_name = self._pending_resolution_machine
            self._pending_resolution_machine = None
            self._refresh_current_model_resolution(machine_name)
        if self._refresh_pending:
            self.refresh_models(force=True)

    def hideEvent(self, event: QtGui.QHideEvent) -> None:  # noqa: N802
        if self._machine_discovery_timer.isActive():
            self._machine_discovery_timer.stop()
            self._machine_discovery_pending = True
        super().hideEvent(event)

    def refresh_models(
        self,
        *,
        force: bool = False,
        select_path: str | None = None,
    ) -> None:
        """Refresh candidates asynchronously while preserving the selected row."""

        if not force and not self.isVisible():
            self._refresh_pending = True
            return
        self._refresh_pending = False
        preserved_path = (
            str(select_path)
            if select_path
            else self._selected_model_path
        )
        self._model_refresh_generation += 1
        generation = self._model_refresh_generation
        worker = _ModelListWorker(generation, preserved_path)
        self._model_list_workers[generation] = worker
        worker.finished.connect(self._on_model_list_loaded)
        worker.failed.connect(self._on_model_list_failed)
        self.refresh_button.setEnabled(False)
        self._set_page_status("Loading model candidates ...")
        get_background_task_manager().start_task(
            worker,
            name="ML model discovery",
            finish_signals=(worker.finished, worker.failed),
        )

    @QtCore.Slot(int, object, object)
    def _on_model_list_loaded(
        self,
        generation: int,
        models_value: object,
        preserved_path_value: object,
    ) -> None:
        """Apply the newest model scan and discard stale scan completions."""

        self._model_list_workers.pop(int(generation), None)
        if int(generation) != self._model_refresh_generation:
            return
        self.refresh_button.setEnabled(not self._runner.is_running)
        models = list(models_value) if isinstance(models_value, list) else []
        preserved_path = (
            str(preserved_path_value)
            if preserved_path_value
            else None
        )
        self._models = models
        previous_filter = self.model_machine_filter.currentData()
        scopes = sorted(
            {
                scope
                for model in models
                for scope in self._summary_machine_scopes(model)
            }
        )
        self.model_machine_filter.blockSignals(True)
        self.model_machine_filter.clear()
        self.model_machine_filter.addItem("All models", "all")
        self.model_machine_filter.addItem("Global", "global")
        for scope in scopes:
            self.model_machine_filter.addItem(f"Machine: {scope}", scope)
        filter_index = self.model_machine_filter.findData(previous_filter)
        self.model_machine_filter.setCurrentIndex(max(0, filter_index))
        self.model_machine_filter.blockSignals(False)
        self._populate_model_table(preserved_path)
        self._set_page_status(f"{len(models)} model candidates loaded.")

    def _apply_model_filter(self, *_args) -> None:
        self._populate_model_table(self._selected_model_path)

    def _populate_model_table(
        self,
        preserved_path: str | None,
    ) -> None:
        selected_scope = str(
            self.model_machine_filter.currentData() or "all"
        )
        models = [
            model
            for model in self._models
            if selected_scope == "all"
            or (
                selected_scope == "global"
                and not self._summary_machine_scopes(model)
            )
            or selected_scope in self._summary_machine_scopes(model)
        ]
        sorting = self.model_table.isSortingEnabled()
        self.model_table.setSortingEnabled(False)
        self.model_table.setRowCount(len(models))
        selected_row = -1
        for row, model in enumerate(models):
            values = (
                model.name,
                model.created_text,
                model.target_mode,
                (
                    ", ".join(self._summary_machine_scopes(model))
                    or "global"
                ),
                (
                    "-"
                    if model.feature_schema_version is None
                    else f"v{model.feature_schema_version}"
                ),
                str(model.feature_count),
                model.status,
            )
            for column, value in enumerate(values):
                item = QtWidgets.QTableWidgetItem(str(value))
                item.setData(MODEL_PATH_ROLE, model.path)
                item.setToolTip(
                    model.compatibility_error
                    or model.compatibility_warning
                    or model.load_error
                    or (
                        "Active scopes: "
                        + ", ".join(model.active_scopes)
                        if model.active_scopes
                        else ""
                    )
                    or model.path
                )
                if column in (4, 5):
                    item.setTextAlignment(
                        QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter
                    )
                self.model_table.setItem(row, column, item)
            if model.status == "Incompatible":
                color = QtGui.QColor(WARNING_TEXT_COLOR)
                for column in range(len(values)):
                    self.model_table.item(row, column).setForeground(color)
            if preserved_path and os.path.abspath(model.path) == os.path.abspath(
                preserved_path
            ):
                selected_row = row
        self.model_table.setSortingEnabled(sorting)

        if selected_row >= 0:
            for row in range(self.model_table.rowCount()):
                item = self.model_table.item(row, 0)
                if (
                    item is not None
                    and os.path.abspath(str(item.data(MODEL_PATH_ROLE)))
                    == os.path.abspath(str(preserved_path))
                ):
                    self.model_table.selectRow(row)
                    break
        elif models:
            self.model_table.selectRow(0)
        else:
            self._selected_model_path = None
            self.overview_tree.clear()
            self.evaluation_widget.clear()
            self.feature_scatter_widget.clear()
            self._postproc_panel.setEnabled(False)
            self._postproc_model_path = None
            self.postproc_status_label.setText("Select a model.")
            self.model_path_label.setText(
                "No model candidates match this machine filter."
            )
            self.analysis_model_label.setText("-")
            self._update_model_action_state(None)

    @QtCore.Slot(int, str)
    def _on_model_list_failed(self, generation: int, message: str) -> None:
        self._model_list_workers.pop(int(generation), None)
        if int(generation) != self._model_refresh_generation:
            return
        self.refresh_button.setEnabled(not self._runner.is_running)
        self._set_page_error(f"Model list could not be loaded: {message}")

    def _selected_summary(self) -> ModelSummary | None:
        selected = self.model_table.selectedItems()
        if not selected:
            return None
        path = selected[0].data(MODEL_PATH_ROLE)
        if not path:
            return None
        normalized = os.path.abspath(str(path))
        return next(
            (
                model
                for model in self._models
                if os.path.abspath(model.path) == normalized
            ),
            None,
        )

    @staticmethod
    def _summary_machine_scopes(
        summary: ModelSummary,
    ) -> tuple[str, ...]:
        if summary.machine_scopes:
            return summary.machine_scopes
        if summary.machine_scope not in {"", "global", "multiple"}:
            return (summary.machine_scope,)
        return ()

    def _on_model_selection_changed(self) -> None:
        # Every selection transition invalidates older detail reads. Their
        # workers may finish normally, but stale results are never rendered.
        self._detail_generation += 1
        generation = self._detail_generation
        summary = self._selected_summary()
        self._selected_model_approval_gate = {}
        self._update_model_action_state(summary)
        if summary is None:
            return
        self._selected_model_path = summary.path
        self.analysis_model_label.setText(summary.path)
        self.analysis_component_combo.setEnabled(
            summary.target_mode == TARGET_MODE_HIERARCHICAL_2PLUS3
        )
        self.analysis_start_button.setEnabled(
            summary.compatible and not self._runner.is_running
        )
        self.overview_tree.clear()
        self.evaluation_widget.clear()
        self.feature_scatter_widget.clear()
        self.model_path_label.setText(f"{summary.path}\nLoading details ...")
        worker = _ModelDetailsWorker(generation, summary.path)
        self._model_detail_workers[generation] = worker
        worker.finished.connect(self._on_model_details_loaded)
        worker.failed.connect(self._on_model_details_failed)
        get_background_task_manager().start_task(
            worker,
            name=f"ML model details: {summary.name}",
            finish_signals=(worker.finished, worker.failed),
        )

    @QtCore.Slot(int, str, object)
    def _on_model_details_loaded(
        self,
        generation: int,
        model_path: str,
        details_value: object,
    ) -> None:
        """Render details only when they still belong to the selected model."""

        self._model_detail_workers.pop(int(generation), None)
        if (
            int(generation) != self._detail_generation
            or self._selected_model_path is None
            or os.path.abspath(model_path)
            != os.path.abspath(self._selected_model_path)
        ):
            return
        scatter_payload = None
        if (
            isinstance(details_value, tuple)
            and len(details_value) == 2
            and isinstance(details_value[0], ModelDetails)
        ):
            details_value, scatter_payload = details_value
        if not isinstance(details_value, ModelDetails):
            self._set_page_error(
                f"Model details returned an unexpected value for {model_path}."
            )
            return
        if details_value.baseline_comparison:
            self._baseline_comparisons_by_path[
                os.path.abspath(details_value.summary.path)
            ] = details_value.baseline_comparison
        self._render_model_details(details_value)
        if isinstance(scatter_payload, Mapping):
            self.feature_scatter_widget.set_feature_scatter_data(
                scatter_payload
            )

    @QtCore.Slot(int, str, str)
    def _on_model_details_failed(
        self,
        generation: int,
        model_path: str,
        message: str,
    ) -> None:
        self._model_detail_workers.pop(int(generation), None)
        if (
            int(generation) != self._detail_generation
            or self._selected_model_path is None
            or os.path.abspath(model_path)
            != os.path.abspath(self._selected_model_path)
        ):
            return
        self.overview_tree.clear()
        self.evaluation_widget.clear()
        self.feature_scatter_widget.clear()
        self.model_path_label.setText(model_path)
        self._set_page_error(f"Model details could not be loaded: {message}")

    def _update_model_action_state(
        self,
        summary: ModelSummary | None,
    ) -> None:
        has_model = summary is not None
        running = self._runner.is_running
        activation_scopes = {"global"}
        if has_model:
            activation_scopes.update(
                f"machine:{scope}"
                for scope in self._summary_machine_scopes(summary)
            )
        has_inactive_scope = bool(
            activation_scopes - set(summary.active_scopes)
        ) if has_model else False
        self.activate_button.setEnabled(
            bool(
                has_model
                and summary.trusted
                and summary.compatible
                and has_inactive_scope
                and not running
            )
        )
        self.fallback_button.setEnabled(
            bool(
                has_model
                and any(
                    scope.startswith("machine:")
                    for scope in summary.active_scopes
                )
                and not running
            )
        )
        self.approve_button.setEnabled(
            bool(
                has_model
                and not summary.trusted
                and summary.compatible
                and (
                    not self._selected_model_approval_gate
                    or bool(
                        self._selected_model_approval_gate.get("passed")
                    )
                )
                and not running
            )
        )
        self.revoke_button.setEnabled(
            bool(
                has_model
                and summary.trusted
                and not summary.active
                and not running
            )
        )
        self.finder_button.setEnabled(has_model)

    def _render_model_details(self, details: ModelDetails) -> None:
        self._feature_display_axis = str(
            details.config.get("axis") or "x"
        ).strip().lower()
        self.model_path_label.setText(details.summary.path)
        self.overview_tree.clear()
        self._populate_postproc_override(details)
        primary_metrics = self._primary_evaluation_metrics(details)
        overview = {
            "Model summary": {
                "Status": details.summary.status,
                "Algorithm": self._model_type_label(details.model_type),
                "Target": details.summary.target_mode,
                "Machine scopes": (
                    list(
                        self._summary_machine_scopes(details.summary)
                    )
                    or ["global"]
                ),
                "Compatibility warning": (
                    details.summary.compatibility_warning
                ),
                "Created": details.summary.created_text,
                "Approved": details.summary.trusted,
                "Active scopes": list(details.summary.active_scopes),
                "Compatible": details.summary.compatible,
                "Feature schema": details.summary.feature_schema_version,
                "Feature count": details.summary.feature_count,
            },
            "Class mappings": dict(details.class_mappings),
            "Primary evaluation": primary_metrics,
            "Approval evidence gate": dict(details.approval_gate),
            "Training-time inference estimate": dict(
                details.inference_benchmark
            ),
            "Data summary": self._dataset_summary(details.dataset),
            "Split summary": self._split_summary(details.split_manifest),
            "Technical details": {
                "Feature names": list(details.feature_names),
                "Configuration": dict(details.config),
                "Runtime versions": dict(details.runtime_versions),
                "Complete dataset manifest": dict(details.dataset),
                "Complete split manifests": dict(details.split_manifest),
                "Stored validation metrics": dict(
                    details.validation_metrics
                ),
                "Complete test evaluation": dict(
                    details.test_evaluation
                ),
                "Classifier selection and calibration": dict(
                    details.classifier_training
                ),
                "Training runtime": dict(details.training_run),
                "Training data audit": dict(details.dataset_audit),
                "Champion/Challenger": dict(
                    details.baseline_comparison
                ),
                "Run record": details.run_record_path,
            },
        }
        for key, value in overview.items():
            self._add_tree_value(self.overview_tree.invisibleRootItem(), key, value)
        self.overview_tree.expandToDepth(0)
        if details.approval_gate and not details.summary.trusted:
            self._selected_model_approval_gate = dict(
                details.approval_gate
            )
            gate_passed = bool(details.approval_gate.get("passed"))
            self.approve_button.setEnabled(
                gate_passed and not self._runner.is_running
            )
            self.approve_button.setToolTip(
                "All approval evidence gates passed."
                if gate_passed
                else "Approval blocked: "
                + ", ".join(
                    str(value)
                    for value in details.approval_gate.get("failures") or ()
                )
            )
        self.evaluation_widget.set_model_details(details)
        self.feature_scatter_widget.set_model_details(details)
        cached_analysis = self._analysis_results_by_model.get(
            os.path.abspath(details.summary.path)
        )
        if cached_analysis:
            self.evaluation_widget.set_permutation_result(cached_analysis)
            self.feature_scatter_widget.set_permutation_result(cached_analysis)

    @staticmethod
    def _model_type_label(model_type: str) -> str:
        normalized = str(model_type or "").strip().lower()
        if normalized in {"rf_only", "rf", "random_forest"}:
            return "Random Forest"
        if normalized in {"svm", "svc"}:
            return "Support Vector Machine (SVM)"
        return str(model_type or "-")

    @staticmethod
    def _primary_evaluation_metrics(
        details: ModelDetails,
    ) -> Mapping[str, Any]:
        test = details.test_evaluation
        sample_pipeline = test.get("sample_pipeline_evaluation")
        sample_pipeline = (
            sample_pipeline
            if isinstance(sample_pipeline, Mapping)
            else {}
        )
        candidates = (
            (
                "Painted-sample independent test",
                sample_pipeline.get("strict_metrics")
                if sample_pipeline.get("available")
                else None,
            ),
            (
                "Human-verified decoded independent test",
                test.get("human_verified_decoded_window_metrics"),
            ),
            (
                "Decoded independent test",
                test.get("decoded_window_metrics"),
            ),
            (
                "Raw independent test",
                test.get("raw_window_metrics"),
            ),
            ("Stored validation summary", details.validation_metrics),
        )
        for label, metrics in candidates:
            if not isinstance(metrics, Mapping):
                continue
            if not any(
                key in metrics
                for key in (
                    "accuracy",
                    "balanced_accuracy",
                    "macro_f1",
                )
            ):
                continue
            scored_windows = metrics.get(
                "scored_windows",
                metrics.get(
                    "n_eval_windows",
                    metrics.get("windows"),
                ),
            )
            if scored_windows is None:
                supports = [
                    row.get("support")
                    for row in metrics.get("per_class") or ()
                    if isinstance(row, Mapping)
                ]
                try:
                    scored_windows = sum(
                        int(value)
                        for value in supports
                    )
                except (TypeError, ValueError):
                    scored_windows = None
            return {
                "Source": label,
                "Accuracy": metrics.get("accuracy"),
                "Balanced accuracy": metrics.get(
                    "balanced_accuracy"
                ),
                "Macro F1": metrics.get("macro_f1"),
                "Weighted F1": metrics.get("weighted_f1"),
                "Evaluation scope": metrics.get("evaluation_scope"),
                "Scored windows": scored_windows,
                "Total windows": metrics.get(
                    "total_windows",
                    scored_windows,
                ),
                "Excluded windows": metrics.get("excluded_windows", 0),
                "Excluded truth classes": metrics.get(
                    "excluded_truth_classes",
                    {},
                ),
            }
        return {"Status": "No evaluation metrics stored"}

    @staticmethod
    def _dataset_summary(dataset: Mapping[str, Any]) -> Mapping[str, Any]:
        return {
            "Dataset hash": dataset.get("dataset_hash_sha256"),
            "Annotation inputs seen": dataset.get("label_files_seen"),
            "Selected label sets": dataset.get(
                "selected_label_sets",
                dataset.get("selection_eligible_files"),
            ),
            "Matched label sets": dataset.get("matched_files"),
            "Unique measurements": dataset.get("unique_measurements"),
            "Skipped label sets": dataset.get("skipped_files"),
            "Machines": list(dataset.get("machines") or ()),
            "Projects": list(dataset.get("projects") or ()),
        }

    @staticmethod
    def _split_summary(
        split_manifest: Mapping[str, Any],
    ) -> Mapping[str, Any]:
        summary: dict[str, Any] = {}
        for split_name, split_value in split_manifest.items():
            if not isinstance(split_value, Mapping):
                summary[str(split_name)] = split_value
                continue
            if split_name == "fixed_test_split":
                # Not a partition but the provenance of the pinned test split.
                # Summarising it like one would show four empty fields.
                summary[str(split_name)] = {
                    "Pinned measurements": len(
                        split_value.get("matched_measurements") or []
                    ),
                    "Listed for other machines": len(
                        split_value.get("measurements_outside_machine_scope")
                        or []
                    ),
                    "Added by condition family": len(
                        split_value.get(
                            "measurements_added_by_condition_family"
                        )
                        or []
                    ),
                    "Split groups": len(
                        split_value.get("pinned_split_groups") or []
                    ),
                }
                continue
            files = split_value.get("files")
            summary[str(split_name)] = {
                "Windows": split_value.get(
                    "windows",
                    split_value.get("n_windows"),
                ),
                "Files": (
                    len(files)
                    if isinstance(files, (list, tuple))
                    else split_value.get("file_count", files)
                ),
                "Class counts": split_value.get("class_counts"),
                "Machines": split_value.get("machines"),
                "Projects": split_value.get("projects"),
            }
        return summary

    def _add_tree_value(
        self,
        parent: QtWidgets.QTreeWidgetItem,
        key: str,
        value: Any,
    ) -> None:
        if isinstance(value, Mapping):
            item = QtWidgets.QTreeWidgetItem(
                [str(key), f"{len(value)} fields"]
            )
            parent.addChild(item)
            item.setData(0, TREE_LAZY_VALUE_ROLE, dict(value))
            item.setData(0, TREE_LAZY_LOADED_ROLE, False)
            item.addChild(QtWidgets.QTreeWidgetItem(["Loading ...", ""]))
            return
        if isinstance(value, (list, tuple)):
            item = QtWidgets.QTreeWidgetItem(
                [str(key), f"{len(value)} items"]
            )
            parent.addChild(item)
            item.setData(0, TREE_LAZY_VALUE_ROLE, list(value))
            item.setData(0, TREE_LAZY_LOADED_ROLE, False)
            item.addChild(QtWidgets.QTreeWidgetItem(["Loading ...", ""]))
            return
        display = self._format_tree_scalar(value)
        item = QtWidgets.QTreeWidgetItem([str(key), display])
        item.setToolTip(1, display)
        parent.addChild(item)

    @staticmethod
    def _format_tree_scalar(value: Any) -> str:
        if isinstance(value, bool):
            return "Yes" if value else "No"
        if isinstance(value, float):
            return f"{value:.6g}"
        if value in (None, ""):
            return "-"
        return str(value)

    @QtCore.Slot(QtWidgets.QTreeWidgetItem)
    def _materialize_overview_item(
        self,
        item: QtWidgets.QTreeWidgetItem,
    ) -> None:
        """Create children only when a structured Overview row is expanded."""

        if bool(item.data(0, TREE_LAZY_LOADED_ROLE)):
            return
        value = item.data(0, TREE_LAZY_VALUE_ROLE)
        if not isinstance(value, (Mapping, list, tuple)):
            return
        item.takeChildren()
        item.setData(0, TREE_LAZY_LOADED_ROLE, True)
        if isinstance(value, Mapping):
            entries = value.items()
        else:
            entries = (
                (f"[{index}]", child_value)
                for index, child_value in enumerate(value)
            )
        for child_key, child_value in entries:
            self._add_tree_value(
                item,
                str(child_key),
                child_value,
            )

    def _activate_selected_model(self) -> None:
        summary = self._selected_summary()
        if summary is None:
            return
        options = ["Global model"]
        scopes = ["global"]
        default_index = 0
        for machine_scope in self._summary_machine_scopes(summary):
            options.append(f"Machine: {machine_scope}")
            scopes.append(machine_scope)
        if len(scopes) > 1:
            default_index = 1
        selection, accepted = QtWidgets.QInputDialog.getItem(
            self,
            "Set Model Scope",
            "Activation scope",
            options,
            default_index,
            False,
        )
        if not accepted:
            return
        selected_index = options.index(selection)
        activation_scope = scopes[selected_index]
        try:
            ensure_model_activatable(
                summary.path,
                machine_scope=activation_scope,
                allow_scope_mismatch=True,
            )
        except Exception as exc:
            self._set_page_error(f"Model cannot be activated: {exc}")
            return
        self.activeModelChangeRequested.emit(
            summary.path,
            activation_scope,
        )
        self.refresh_models(force=True, select_path=summary.path)

    def _clear_selected_machine_assignment(self) -> None:
        """Remove a machine assignment so normal global fallback applies."""

        summary = self._selected_summary()
        if summary is None:
            return
        machine_scopes = tuple(
            scope.removeprefix("machine:")
            for scope in summary.active_scopes
            if scope.startswith("machine:")
        )
        if not machine_scopes:
            return

        selected_scope = machine_scopes[0]
        if len(machine_scopes) > 1:
            selection, accepted = QtWidgets.QInputDialog.getItem(
                self,
                "Use Global ML Fallback",
                "Machine assignment to remove",
                list(machine_scopes),
                0,
                False,
            )
            if not accepted:
                return
            selected_scope = str(selection)

        answer = QtWidgets.QMessageBox.question(
            self,
            "Use Global ML Fallback?",
            "Remove the machine-specific assignment for "
            f"'{selected_scope}'?\n\n"
            "Future inference for this machine will use the trusted global "
            "model when one is available. The model file and its approval "
            "are not deleted.",
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.Cancel,
            QtWidgets.QMessageBox.Cancel,
        )
        if answer != QtWidgets.QMessageBox.Yes:
            return
        self.machineModelFallbackRequested.emit(selected_scope)
        self.refresh_models(force=True, select_path=summary.path)

    def _approve_selected_model(self) -> None:
        summary = self._selected_summary()
        if summary is None:
            return
        comparison = self._baseline_comparisons_by_path.get(
            os.path.abspath(summary.path)
        )
        recommendation = ""
        if self._summary_machine_scopes(summary):
            if (
                isinstance(comparison, Mapping)
                and comparison.get("status") == "complete"
            ):
                recommendation_state = (
                    "recommended"
                    if bool(comparison.get("recommended_for_approval"))
                    else "not recommended"
                )
                recommendation = (
                    "\n\nChampion/Challenger result: approval is "
                    f"{recommendation_state}. "
                    + str(comparison.get("recommendation_reason") or "")
                )
            elif isinstance(comparison, Mapping) and comparison:
                recommendation = (
                    "\n\nNo comparable Champion/Challenger result is "
                    "available: "
                    + str(comparison.get("reason") or "unknown reason")
                )
            else:
                recommendation = (
                    "\n\nNo persisted Champion/Challenger result is "
                    "available for this machine model."
                )
        answer = QtWidgets.QMessageBox.question(
            self,
            "Approve ML Model?",
            "Approval records the model's SHA-256 hash only after the "
            "end-to-end quality gates pass (painted samples, boundaries, "
            "spurious segments, calibration, and held-out operating "
            "conditions). It does not activate the model.\n\n"
            f"Approve {summary.name}?{recommendation}",
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.Cancel,
            QtWidgets.QMessageBox.Cancel,
        )
        if answer != QtWidgets.QMessageBox.Yes:
            return
        try:
            approve_model(summary.path)
        except Exception as exc:
            self._set_page_error(f"Model approval failed: {exc}")
            return
        self.refresh_models(force=True, select_path=summary.path)
        self._set_page_status(f"Model approved: {summary.name}")

    def _revoke_selected_model(self) -> None:
        summary = self._selected_summary()
        if summary is None:
            return
        answer = QtWidgets.QMessageBox.question(
            self,
            "Revoke Model Approval?",
            f"Remove approval for {summary.name}?",
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.Cancel,
            QtWidgets.QMessageBox.Cancel,
        )
        if answer != QtWidgets.QMessageBox.Yes:
            return
        try:
            revoke_model(summary.path)
        except Exception as exc:
            self._set_page_error(f"Approval could not be revoked: {exc}")
            return
        self.refresh_models(force=True, select_path=summary.path)
        self._set_page_status(f"Model approval revoked: {summary.name}")

    def _show_selected_model_in_finder(self) -> None:
        summary = self._selected_summary()
        if summary is None:
            return
        QtGui.QDesktopServices.openUrl(
            QtCore.QUrl.fromLocalFile(os.path.dirname(summary.path))
        )

    def _show_model_context_menu(self, position: QtCore.QPoint) -> None:
        item = self.model_table.itemAt(position)
        if item is None:
            return
        self.model_table.selectRow(item.row())
        menu = QtWidgets.QMenu(self.model_table)
        activate_action = menu.addAction("Set Scope")
        fallback_action = menu.addAction("Use Global Fallback")
        approve_action = menu.addAction("Approve")
        revoke_action = menu.addAction("Revoke Approval")
        menu.addSeparator()
        finder_action = menu.addAction("Show in Finder")
        activate_action.setEnabled(self.activate_button.isEnabled())
        fallback_action.setEnabled(self.fallback_button.isEnabled())
        approve_action.setEnabled(self.approve_button.isEnabled())
        revoke_action.setEnabled(self.revoke_button.isEnabled())
        selected_action = menu.exec(
            self.model_table.viewport().mapToGlobal(position)
        )
        if selected_action is activate_action:
            self._activate_selected_model()
        elif selected_action is fallback_action:
            self._clear_selected_machine_assignment()
        elif selected_action is approve_action:
            self._approve_selected_model()
        elif selected_action is revoke_action:
            self._revoke_selected_model()
        elif selected_action is finder_action:
            self._show_selected_model_in_finder()

    def _choose_training_labels_dir(self) -> None:
        self._choose_directory(
            self.training_labels_edit,
            "Choose Labels Directory",
        )

    def _choose_training_data_dir(self) -> None:
        self._choose_directory(
            self.training_data_edit,
            "Choose Measurement Data Directory",
        )

    def _choose_directory(
        self,
        edit: QtWidgets.QLineEdit,
        title: str,
    ) -> None:
        start = edit.text().strip() or str(Path.home())
        selected = QtWidgets.QFileDialog.getExistingDirectory(
            self,
            title,
            start,
        )
        if selected:
            edit.setText(selected)
            self._save_form_state()

    def _choose_training_output(self) -> None:
        selected, _filter = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Choose Model Output",
            self.training_output_edit.text().strip(),
            "Pickle model (*.pkl)",
        )
        if selected:
            if not selected.lower().endswith(".pkl"):
                selected += ".pkl"
            self._auto_generated_output_path = None
            self.training_output_edit.setText(selected)

    def _on_browse_fixed_test_split(self) -> None:
        selected, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Select shared test split",
            (
                self.fixed_test_split_edit.text().strip()
                or self.training_labels_edit.text().strip()
            ),
            "JSON files (*.json)",
        )
        if selected:
            self.fixed_test_split_edit.setText(selected)

    def _on_fixed_test_split_changed(self, *_args) -> None:
        path = self.fixed_test_split_edit.text().strip()
        if not path:
            self.fixed_test_split_status_label.setStyleSheet(
                f"color: {SECONDARY_TEXT_COLOR};"
            )
            self.fixed_test_split_status_label.setText(
                "No shared test split. Every run holds out its own random "
                "files, so metrics from different label sets are not directly "
                "comparable."
            )
        else:
            try:
                measurements = load_fixed_test_split(path) or []
            except WorkbenchValidationError as exc:
                self.fixed_test_split_status_label.setStyleSheet(
                    f"color: {WARNING_TEXT_COLOR};"
                )
                self.fixed_test_split_status_label.setText(str(exc))
            else:
                machines = sorted(
                    {key.split("/", 1)[0] for key in measurements if "/" in key}
                )
                self.fixed_test_split_status_label.setStyleSheet(
                    f"color: {SECONDARY_TEXT_COLOR};"
                )
                self.fixed_test_split_status_label.setText(
                    f"{len(measurements)} pinned measurements"
                    + (f" ({', '.join(machines)})" if machines else "")
                    + ". Training fails if the selected label sets do not "
                    "cover all of them."
                )
        self._on_training_form_changed()

    def _on_training_labels_changed(self, *_args) -> None:
        self._schedule_training_machine_discovery()
        self._on_training_form_changed()

    def _schedule_training_machine_discovery(self) -> None:
        """Debounce discovery, but never scan while the ML page is hidden."""

        self._machine_discovery_pending = True
        if self.isVisible():
            self._machine_discovery_timer.start()

    def _run_scheduled_training_machine_discovery(self) -> None:
        """Run a pending automatic scan only for a currently visible page."""

        if not self.isVisible():
            self._machine_discovery_pending = True
            return
        self._machine_discovery_pending = False
        self._refresh_training_machines()

    def _on_training_output_edited(self, *_args) -> None:
        self._auto_generated_output_path = None
        self._on_training_form_changed()

    def _on_labeler_scope_mode_changed(self, *_args) -> None:
        selected_mode = (
            self.labeler_scope_combo.currentData() == "selected"
        )
        self.labeler_selection_list.setEnabled(selected_mode)
        if selected_mode and self.labeler_selection_list.count() == 0:
            self._schedule_training_machine_discovery()
        self._on_training_form_changed()

    def _on_training_labeler_item_changed(
        self,
        _item: QtWidgets.QListWidgetItem,
    ) -> None:
        self._preferred_labeler_ids = set(
            self._training_labeler_ids()
        )
        self._on_training_form_changed()

    def _on_machine_scope_mode_changed(self, *_args) -> None:
        selected_mode = (
            self.machine_scope_combo.currentData() == "selected"
        )
        self.machine_selection_list.setEnabled(selected_mode)
        if selected_mode and self.machine_selection_list.count() == 0:
            self._schedule_training_machine_discovery()
        self._on_training_form_changed()

    def _on_training_machine_item_changed(
        self,
        _item: QtWidgets.QListWidgetItem,
    ) -> None:
        self._preferred_machine_scopes = set(
            self._training_machine_scopes()
        )
        self._on_training_form_changed()

    def _apply_preferred_machine_checks(self) -> None:
        self.machine_selection_list.blockSignals(True)
        try:
            for index in range(self.machine_selection_list.count()):
                item = self.machine_selection_list.item(index)
                slug = str(item.data(QtCore.Qt.UserRole) or "")
                item.setCheckState(
                    QtCore.Qt.Checked
                    if slug in self._preferred_machine_scopes
                    else QtCore.Qt.Unchecked
                )
        finally:
            self.machine_selection_list.blockSignals(False)
        self._update_machine_scope_info()

    def _refresh_training_machines(self) -> None:
        self._machine_discovery_timer.stop()
        self._machine_discovery_pending = False
        labels_dir = self.training_labels_edit.text().strip()
        if not labels_dir or not os.path.isdir(labels_dir):
            self.machine_selection_list.clear()
            self.labeler_selection_list.clear()
            self.machine_selection_status_label.setText(
                "Choose an existing labels directory to discover machines."
            )
            self.labeler_selection_status_label.setText(
                "Choose an existing labels directory to discover labelers."
            )
            return
        self._machine_discovery_generation += 1
        generation = self._machine_discovery_generation
        worker = _TrainingMachineDiscoveryWorker(
            generation,
            labels_dir,
        )
        self._machine_discovery_workers[generation] = worker
        worker.finished.connect(
            self._on_training_machines_discovered
        )
        worker.failed.connect(
            self._on_training_machine_discovery_failed
        )
        self.refresh_training_machines_button.setEnabled(False)
        self.machine_selection_status_label.setText(
            "Reading machine metadata from saved annotations ..."
        )
        self.labeler_selection_status_label.setText(
            "Reading labeler IDs from saved annotations ..."
        )
        get_background_task_manager().start_task(
            worker,
            name="ML training machine discovery",
            finish_signals=(worker.finished, worker.failed),
        )

    @QtCore.Slot(int, str, object)
    def _on_training_machines_discovered(
        self,
        generation: int,
        labels_dir: str,
        options_value: object,
    ) -> None:
        self._machine_discovery_workers.pop(int(generation), None)
        if (
            int(generation) != self._machine_discovery_generation
            or labels_dir
            != self.training_labels_edit.text().strip()
        ):
            return
        self.refresh_training_machines_button.setEnabled(True)
        currently_checked = set(self._training_machine_scopes())
        if currently_checked:
            self._preferred_machine_scopes = currently_checked
        discovery = (
            options_value
            if isinstance(options_value, Mapping)
            else {"machines": options_value, "labelers": []}
        )
        options = [
            option
            for option in (
                discovery.get("machines")
                if isinstance(discovery.get("machines"), list)
                else []
            )
            if isinstance(option, TrainingMachineOption)
        ]
        currently_checked_labelers = set(self._training_labeler_ids())
        if currently_checked_labelers:
            self._preferred_labeler_ids = currently_checked_labelers
        labeler_options = [
            option
            for option in (
                discovery.get("labelers")
                if isinstance(discovery.get("labelers"), list)
                else []
            )
            if isinstance(option, TrainingLabelerOption)
        ]
        self.machine_selection_list.blockSignals(True)
        try:
            self.machine_selection_list.clear()
            for option in options:
                project_suffix = (
                    f" [{option.project_key}]"
                    if option.project_key
                    else ""
                )
                item = QtWidgets.QListWidgetItem(
                    f"{option.display_name}{project_suffix} "
                    f"({option.label_file_count} label files)"
                )
                item.setData(QtCore.Qt.UserRole, option.slug)
                item.setFlags(
                    item.flags()
                    | QtCore.Qt.ItemIsUserCheckable
                    | QtCore.Qt.ItemIsEnabled
                )
                item.setCheckState(
                    QtCore.Qt.Checked
                    if option.slug in self._preferred_machine_scopes
                    else QtCore.Qt.Unchecked
                )
                self.machine_selection_list.addItem(item)
        finally:
            self.machine_selection_list.blockSignals(False)
        self.labeler_selection_list.blockSignals(True)
        try:
            self.labeler_selection_list.clear()
            for option in labeler_options:
                item = QtWidgets.QListWidgetItem(
                    f"{option.labeler_id} "
                    f"({option.label_file_count} label sets)"
                )
                item.setData(
                    QtCore.Qt.UserRole,
                    option.labeler_id,
                )
                item.setFlags(
                    item.flags()
                    | QtCore.Qt.ItemIsUserCheckable
                    | QtCore.Qt.ItemIsEnabled
                )
                item.setCheckState(
                    QtCore.Qt.Checked
                    if option.labeler_id in self._preferred_labeler_ids
                    else QtCore.Qt.Unchecked
                )
                self.labeler_selection_list.addItem(item)
        finally:
            self.labeler_selection_list.blockSignals(False)
        if options:
            self.machine_selection_status_label.setText(
                f"{len(options)} machines discovered from saved annotations."
            )
        else:
            self.machine_selection_status_label.setText(
                "No known machine names were found in saved annotations."
            )
        if labeler_options:
            self.labeler_selection_status_label.setText(
                f"{len(labeler_options)} labelers discovered from saved "
                "annotations."
            )
        else:
            self.labeler_selection_status_label.setText(
                "No labeler IDs were found in saved annotations."
            )
        self._on_labeler_scope_mode_changed()
        self._on_machine_scope_mode_changed()

    @QtCore.Slot(int, str, str)
    def _on_training_machine_discovery_failed(
        self,
        generation: int,
        labels_dir: str,
        message: str,
    ) -> None:
        self._machine_discovery_workers.pop(int(generation), None)
        if int(generation) != self._machine_discovery_generation:
            return
        self.refresh_training_machines_button.setEnabled(True)
        self.machine_selection_status_label.setText(
            f"Machine discovery failed for {labels_dir}: {message}"
        )
        self.labeler_selection_status_label.setText(
            f"Labeler discovery failed for {labels_dir}: {message}"
        )

    def _on_training_form_changed(self, *_args) -> None:
        self._last_training_audit_signature = None
        self._last_training_audit = None
        self._update_machine_scope_info()
        self._update_training_selection_info()
        if hasattr(self, "training_audit_label"):
            self.training_audit_label.setStyleSheet(
                f"color: {SECONDARY_TEXT_COLOR};"
            )
            self.training_audit_label.setText(
                "Training inputs changed; run the data audit again."
            )
        if hasattr(self, "training_queue_add_button"):
            self._update_training_queue_controls()
        self._save_form_state()

    def _update_training_selection_info(self) -> None:
        """Explain exactly how tag and labeler choices affect training."""

        if not hasattr(self, "training_selection_info_label"):
            return
        policy_labels = {
            FILE_ELIGIBILITY_RELEVANT_AND_USABLE: (
                "only annotations tagged both relevant and usable"
            ),
            "relevant": (
                "annotations tagged relevant, even when tagged unusable"
            ),
            "usable": (
                "annotations tagged usable, even when tagged irrelevant"
            ),
            FILE_ELIGIBILITY_ALL: (
                "all saved annotations, regardless of file tags"
            ),
        }
        policy = str(
            self.file_eligibility_combo.currentData()
            or FILE_ELIGIBILITY_RELEVANT_AND_USABLE
        )
        labeler_ids = self._training_labeler_ids()
        if self.labeler_scope_combo.currentData() != "selected":
            labeler_text = "all saved labelers"
        elif labeler_ids:
            labeler_text = "selected labelers: " + ", ".join(labeler_ids)
        else:
            labeler_text = "no labelers (choose at least one)"
        self.training_selection_info_label.setText(
            "Training uses "
            f"{policy_labels.get(policy, policy)} from {labeler_text}. "
            "File tags belong to each labeler, so they are evaluated after "
            "the labeler filter. If several labelers annotated the same "
            "measurement, their annotations enter separately; they are not "
            "merged or treated as consensus. The audit reports duplicates "
            "and keeps every copy in the same held-out partition."
        )

    def _on_algorithm_changed(self, *_args) -> None:
        """Switch parameter panels while keeping one shared training form."""

        if not hasattr(self, "algorithm_parameter_stack"):
            return
        model_type = str(self.algorithm_combo.currentData() or "rf_only")
        is_svm = model_type == "svm"
        self.algorithm_parameter_stack.setCurrentIndex(1 if is_svm else 0)
        if is_svm:
            self.algorithm_info_label.setText(
                "SVM can model nonlinear class boundaries with the RBF kernel. "
                "It is normalized and calibrated on an isolated split, but can "
                "train substantially slower than Random Forest on large window "
                "datasets. Permutation importance is used because SVM has no "
                "Random-Forest impurity importance."
            )
        else:
            self.algorithm_info_label.setText(
                "Random Forest is the established default: robust on mixed "
                "features, parallel during training, and able to expose built-in "
                "impurity importance in addition to permutation importance."
            )
        self._on_training_form_changed()

    def _update_machine_scope_info(self) -> None:
        if not hasattr(self, "machine_scope_info_label"):
            return
        scopes = self._training_machine_scopes()
        selected_mode = (
            self.machine_scope_combo.currentData() == "selected"
        )
        if not selected_mode:
            text = (
                "Global scope uses every eligible saved annotation in the "
                "selected labels directory, across all machines. The file "
                "limit is applied after eligibility checks."
            )
        elif not scopes:
            text = (
                "Selected-machine scope is active, but no machine is checked. "
                "Refresh the list and choose at least one machine."
            )
        else:
            scope_text = ", ".join(scopes)
            text = (
                f"Selected scope uses only saved annotations from: {scope_text}. "
                "Other machines are excluded before the file limit and "
                "file-based split. A multi-machine model can later be assigned "
                "individually to any machine included in its bundle. When "
                "available, the global model is evaluated on the same held-out "
                "source files for a fair Champion/Challenger comparison."
            )
        self.machine_scope_info_label.setText(text)

    def _algorithm_params_from_form(self) -> dict[str, Any]:
        """Serialize only stable, UI-independent algorithm settings."""

        params: dict[str, Any] = {
            "calibration_method": self.calibration_method_combo.currentData(),
            "calibration_min_samples": (
                self.calibration_min_samples_spin.value()
            ),
        }
        if self.algorithm_combo.currentData() == "svm":
            params.update(
                {
                    "svm_kernel": self.svm_kernel_combo.currentData(),
                    "svm_c": self.svm_c_spin.value(),
                    "svm_gamma": self.svm_gamma_combo.currentText().strip(),
                    "svm_degree": self.svm_degree_spin.value(),
                    "svm_class_weight": (
                        self.svm_class_weight_combo.currentData()
                    ),
                    "svm_hyperparam_search": (
                        self.svm_search_checkbox.isChecked()
                    ),
                }
            )
        else:
            params.update(
                {
                    "rf_n_estimators": self.rf_trees_spin.value(),
                    "rf_max_depth": self.rf_max_depth_spin.value(),
                    "rf_min_samples_split": self.rf_min_split_spin.value(),
                    "rf_min_samples_leaf": self.rf_min_leaf_spin.value(),
                    "rf_max_features": (
                        self.rf_max_features_combo.currentData()
                    ),
                    "rf_bootstrap": self.rf_bootstrap_checkbox.isChecked(),
                    "rf_class_weight": (
                        self.rf_class_weight_combo.currentData()
                    ),
                    "rf_hyperparam_search": (
                        self.rf_search_checkbox.isChecked()
                    ),
                }
            )
        return params

    def _reset_algorithm_defaults(self) -> None:
        """Restore the curated defaults used by quick mode."""

        self.rf_trees_spin.setValue(400)
        self.rf_max_depth_spin.setValue(0)
        self.rf_min_split_spin.setValue(2)
        self.rf_min_leaf_spin.setValue(2)
        self.rf_max_features_combo.setCurrentIndex(
            max(0, self.rf_max_features_combo.findData("sqrt"))
        )
        self.rf_class_weight_combo.setCurrentIndex(
            max(
                0,
                self.rf_class_weight_combo.findData(
                    "balanced_subsample"
                ),
            )
        )
        self.rf_bootstrap_checkbox.setChecked(True)
        self.rf_search_checkbox.setChecked(True)
        self.svm_kernel_combo.setCurrentIndex(
            max(0, self.svm_kernel_combo.findData("rbf"))
        )
        self.svm_c_spin.setValue(1.0)
        self.svm_gamma_combo.setCurrentText("scale")
        self.svm_degree_spin.setValue(3)
        self.svm_class_weight_combo.setCurrentIndex(
            max(0, self.svm_class_weight_combo.findData("balanced"))
        )
        self.svm_search_checkbox.setChecked(True)
        self.calibration_method_combo.setCurrentIndex(
            max(0, self.calibration_method_combo.findData("sigmoid"))
        )
        self.calibration_min_samples_spin.setValue(30)

    def _windowing_values_from_form(self) -> dict[str, Any]:
        """Return window and temporal controls in the service API format."""

        return {
            "window_revs": self.window_revs_spin.value(),
            "min_window_samples": self.min_window_samples_spin.value(),
            "max_window_samples": self.max_window_samples_spin.value(),
            "window_overlap_percent": self.window_overlap_spin.value(),
            "prediction_spacing_mode": (
                self.prediction_spacing_mode_combo.currentData()
            ),
            "prediction_spacing_ms": (
                self.prediction_spacing_ms_spin.value()
            ),
            "sequence_decoding_mode": (
                self.sequence_decoding_combo.currentData()
            ),
            "probability_smoothing_windows": (
                self.probability_smoothing_combo.currentData()
            ),
            "minimum_decoded_run_ms": (
                self.minimum_decoded_run_ms_spin.value() or None
            ),
        }

    def _set_windowing_values(
        self,
        *,
        window_revs: float,
        min_window_samples: int,
        max_window_samples: int,
        overlap_percent: float,
        prediction_spacing_mode: str = PREDICTION_SPACING_MODE_OVERLAP,
        prediction_spacing_ms: float = DEFAULT_PREDICTION_SPACING_MS,
        sequence_decoding_mode: str = "viterbi",
        probability_smoothing_windows: int = (
            DEFAULT_PROBABILITY_SMOOTHING_WINDOWS
        ),
        minimum_decoded_run_ms: float | None = None,
    ) -> None:
        """Set a complete valid window configuration without signal churn."""

        controls = (
            self.window_revs_spin,
            self.min_window_samples_spin,
            self.max_window_samples_spin,
            self.window_overlap_spin,
            self.prediction_spacing_mode_combo,
            self.prediction_spacing_ms_spin,
            self.sequence_decoding_combo,
            self.probability_smoothing_combo,
            self.minimum_decoded_run_ms_spin,
        )
        blockers = [QtCore.QSignalBlocker(control) for control in controls]
        self.min_window_samples_spin.setRange(64, 1_048_576)
        self.max_window_samples_spin.setRange(64, 1_048_576)
        self.window_revs_spin.setValue(float(window_revs))
        self.min_window_samples_spin.setValue(int(min_window_samples))
        self.max_window_samples_spin.setValue(int(max_window_samples))
        self.window_overlap_spin.setValue(float(overlap_percent))
        spacing_index = self.prediction_spacing_mode_combo.findData(
            prediction_spacing_mode
        )
        self.prediction_spacing_mode_combo.setCurrentIndex(
            max(0, spacing_index)
        )
        self.prediction_spacing_ms_spin.setValue(
            float(prediction_spacing_ms)
        )
        decoding_index = self.sequence_decoding_combo.findData(
            sequence_decoding_mode
        )
        self.sequence_decoding_combo.setCurrentIndex(
            max(0, decoding_index)
        )
        smoothing_index = self.probability_smoothing_combo.findData(
            int(probability_smoothing_windows)
        )
        self.probability_smoothing_combo.setCurrentIndex(
            max(0, smoothing_index)
        )
        self.minimum_decoded_run_ms_spin.setValue(
            float(minimum_decoded_run_ms or 0.0)
        )
        self._synchronize_window_sample_bounds()
        del blockers
        self._update_prediction_spacing_controls()
        self._update_sequence_decoding_controls()
        self._update_windowing_example()

    def _synchronize_window_sample_bounds(self) -> None:
        """Keep the two sample bounds mutually valid while editing."""

        self.max_window_samples_spin.setMinimum(
            self.min_window_samples_spin.value()
        )
        self.min_window_samples_spin.setMaximum(
            self.max_window_samples_spin.value()
        )

    def _on_min_window_samples_changed(self, _value: int) -> None:
        self._synchronize_window_sample_bounds()
        self._on_windowing_changed()

    def _on_max_window_samples_changed(self, _value: int) -> None:
        self._synchronize_window_sample_bounds()
        self._on_windowing_changed()

    def _update_prediction_spacing_controls(self) -> None:
        """Enable only the hop control selected by the user."""

        fixed_spacing = (
            self.prediction_spacing_mode_combo.currentData()
            == PREDICTION_SPACING_MODE_FIXED_MS
        )
        self.window_overlap_spin.setEnabled(not fixed_spacing)
        self.prediction_spacing_ms_spin.setEnabled(fixed_spacing)

    def _on_prediction_spacing_mode_changed(self, *_args) -> None:
        self._update_prediction_spacing_controls()
        self._on_windowing_changed()

    def _update_sequence_decoding_controls(self) -> None:
        """Disable settings that are bypassed in raw-prediction mode."""

        enabled = self.sequence_decoding_combo.currentData() != "off"
        self.probability_smoothing_combo.setEnabled(enabled)
        self.minimum_decoded_run_ms_spin.setEnabled(enabled)

    def _on_sequence_decoding_mode_changed(self, *_args) -> None:
        self._update_sequence_decoding_controls()
        self._on_windowing_changed()

    def _on_windowing_changed(self, *_args) -> None:
        self._update_windowing_example()
        self._on_training_form_changed()

    def _reset_windowing_defaults(self, *_args) -> None:
        """Restore the established four-revolution window profile."""

        self._set_windowing_values(
            window_revs=DEFAULT_ML_WINDOW_REVS,
            min_window_samples=DEFAULT_ML_MIN_WINDOW_SAMPLES,
            max_window_samples=DEFAULT_ML_MAX_WINDOW_SAMPLES,
            overlap_percent=(
                1.0 - DEFAULT_ML_STEP_RATIO
            ) * 100.0,
            prediction_spacing_mode=PREDICTION_SPACING_MODE_OVERLAP,
            prediction_spacing_ms=DEFAULT_PREDICTION_SPACING_MS,
            sequence_decoding_mode="viterbi",
            probability_smoothing_windows=(
                DEFAULT_PROBABILITY_SMOOTHING_WINDOWS
            ),
            minimum_decoded_run_ms=None,
        )
        self._on_training_form_changed()

    def _update_windowing_example(self) -> None:
        """Render an exact preview for the currently open measurement."""

        if not hasattr(self, "windowing_example_label"):
            return
        if self.document is None:
            self.windowing_example_label.setText(
                "Open a measurement for an exact sample/RPM preview. The "
                "training audit reports the effective range across selected "
                "files."
            )
            return
        values = self._windowing_values_from_form()
        try:
            geometry = describe_window_geometry(
                sample_rate_hz=getattr(self.document, "fs", None),
                rpm=getattr(self.document, "rpm", None),
                window_revs=values["window_revs"],
                min_window_samples=values["min_window_samples"],
                max_window_samples=values["max_window_samples"],
                overlap_percent=values[
                    "window_overlap_percent"
                ],
                prediction_spacing_mode=values[
                    "prediction_spacing_mode"
                ],
                prediction_spacing_ms=values[
                    "prediction_spacing_ms"
                ],
            )
            temporal = describe_temporal_resolution(
                geometry,
                sequence_decoding_mode=values[
                    "sequence_decoding_mode"
                ],
                probability_smoothing_windows=values[
                    "probability_smoothing_windows"
                ],
                minimum_decoded_run_ms=values[
                    "minimum_decoded_run_ms"
                ],
            )
        except WorkbenchValidationError as exc:
            self.windowing_example_label.setText(
                f"Window preview unavailable: {exc}"
            )
            return
        clamp_text = (
            f", clamped to the {geometry.clamp}"
            if geometry.clamp
            else ""
        )
        if geometry.rpm is None:
            context_text = (
                f"{geometry.sample_rate_hz:g} Hz, RPM unavailable; "
                "using the 200 ms fallback"
            )
            revolutions_text = ""
        else:
            context_text = (
                f"{geometry.sample_rate_hz:g} Hz / "
                f"{geometry.rpm:g} rpm"
            )
            revolutions_text = (
                f", {float(geometry.effective_revolutions):.2f} effective rev"
            )
        step_clamp_text = (
            "; requested spacing exceeded the window and was clamped"
            if geometry.step_clamped_to_window
            else ""
        )
        if temporal.sequence_decoding_mode == "off":
            decoding_text = (
                "temporal decoding off; evidence support "
                f"{temporal.evidence_support_duration_ms:.2f} ms; "
                "shortest grid-aligned run "
                f"{temporal.minimum_decoded_run_duration_ms:.2f} ms"
            )
        else:
            decoding_label = (
                "Viterbi"
                if temporal.sequence_decoding_mode == "viterbi"
                else "smoothed argmax"
            )
            decoding_text = (
                f"{decoding_label}; "
                f"{temporal.probability_smoothing_windows}-window smoothing; "
                "evidence support "
                f"{temporal.evidence_support_duration_ms:.2f} ms; "
                "nominal minimum decoded run "
                f"{temporal.minimum_decoded_run_duration_ms:.2f} ms "
                f"({temporal.minimum_run_windows} hops)"
            )
        self.windowing_example_label.setText(
            f"Current measurement ({context_text}): "
            f"{geometry.window_samples:,} samples / "
            f"{geometry.window_duration_ms:.2f} ms"
            f"{revolutions_text}{clamp_text}; step "
            f"{geometry.step_samples:,} samples / "
            f"{geometry.step_duration_ms:.2f} ms "
            f"({geometry.effective_overlap_percent:.1f}% effective overlap)"
            f"{step_clamp_text}. Temporal behaviour: {decoding_text}."
        )

    def _on_quick_defaults_toggled(self, enabled: bool) -> None:
        for widget in (
            self.val_ratio_spin,
            self.seed_spin,
            self.limit_files_spin,
            self.windowing_parameters_group,
            self.algorithm_parameters_group,
        ):
            widget.setEnabled(not enabled)
        if enabled:
            self.val_ratio_spin.setValue(0.2)
            self.seed_spin.setValue(7)
            self.limit_files_spin.setValue(0)
            self._reset_windowing_defaults()
            self._reset_algorithm_defaults()
        self._on_training_form_changed()
        self._save_form_state()

    def _restore_form_state(self) -> None:
        labels_dir = str(
            get_runtime_value(ML_PAGE_LABELS_DIR_KEY, default="") or ""
        )
        data_dir = str(
            get_runtime_value(ML_PAGE_DATA_DIR_KEY, default="") or ""
        )
        target_mode = str(
            get_runtime_value(
                ML_PAGE_TARGET_MODE_KEY,
                default=TARGET_MODE_HIERARCHICAL_2PLUS3,
            )
        )
        quick_defaults = bool(
            get_runtime_value(ML_PAGE_QUICK_DEFAULTS_KEY, default=True)
        )
        try:
            windowing = normalize_windowing_settings(
                window_revs=get_runtime_value(
                    ML_PAGE_WINDOW_REVS_KEY,
                    default=DEFAULT_ML_WINDOW_REVS,
                ),
                min_window_samples=get_runtime_value(
                    ML_PAGE_MIN_WINDOW_SAMPLES_KEY,
                    default=DEFAULT_ML_MIN_WINDOW_SAMPLES,
                ),
                max_window_samples=get_runtime_value(
                    ML_PAGE_MAX_WINDOW_SAMPLES_KEY,
                    default=DEFAULT_ML_MAX_WINDOW_SAMPLES,
                ),
                overlap_percent=get_runtime_value(
                    ML_PAGE_WINDOW_OVERLAP_PERCENT_KEY,
                    default=(
                        1.0 - DEFAULT_ML_STEP_RATIO
                    ) * 100.0,
                ),
                prediction_spacing_mode=get_runtime_value(
                    ML_PAGE_PREDICTION_SPACING_MODE_KEY,
                    default=PREDICTION_SPACING_MODE_OVERLAP,
                ),
                prediction_spacing_ms=get_runtime_value(
                    ML_PAGE_PREDICTION_SPACING_MS_KEY,
                    default=DEFAULT_PREDICTION_SPACING_MS,
                ),
            )
        except WorkbenchValidationError:
            windowing = normalize_windowing_settings()
        try:
            temporal = normalize_temporal_postprocessing_settings(
                sequence_decoding_mode=get_runtime_value(
                    ML_PAGE_SEQUENCE_DECODING_MODE_KEY,
                    default="viterbi",
                ),
                probability_smoothing_windows=get_runtime_value(
                    ML_PAGE_PROBABILITY_SMOOTHING_WINDOWS_KEY,
                    default=DEFAULT_PROBABILITY_SMOOTHING_WINDOWS,
                ),
                minimum_decoded_run_ms=get_runtime_value(
                    ML_PAGE_MINIMUM_DECODED_RUN_MS_KEY,
                    default=None,
                ),
            )
        except WorkbenchValidationError:
            temporal = normalize_temporal_postprocessing_settings()
        machine_scope = str(
            get_runtime_value(
                ML_PAGE_MACHINE_SCOPE_KEY,
                default="global",
            )
            or "global"
        )
        saved_machine_scopes = get_runtime_value(
            ML_PAGE_MACHINE_SCOPES_KEY,
            default=[],
        )
        if not isinstance(saved_machine_scopes, list):
            saved_machine_scopes = []
        restored_machine_scopes = {
            normalize_machine_scope(value)
            for value in saved_machine_scopes
            if normalize_machine_scope(value) != "global"
        }
        if (
            not restored_machine_scopes
            and machine_scope not in {"", "global", "multiple"}
        ):
            restored_machine_scopes.add(
                normalize_machine_scope(machine_scope)
            )
        self._preferred_machine_scopes = {
            scope for scope in restored_machine_scopes if scope
        }
        file_eligibility = str(
            get_runtime_value(
                ML_PAGE_FILE_ELIGIBILITY_KEY,
                default=FILE_ELIGIBILITY_RELEVANT_AND_USABLE,
            )
            or FILE_ELIGIBILITY_RELEVANT_AND_USABLE
        )
        labeler_scope = str(
            get_runtime_value(
                ML_PAGE_LABELER_SCOPE_KEY,
                default="all",
            )
            or "all"
        )
        saved_labeler_ids = get_runtime_value(
            ML_PAGE_LABELER_IDS_KEY,
            default=[],
        )
        if not isinstance(saved_labeler_ids, list):
            saved_labeler_ids = []
        self._preferred_labeler_ids = {
            str(value).strip()
            for value in saved_labeler_ids
            if str(value).strip()
        }
        algorithm = str(
            get_runtime_value(
                ML_PAGE_ALGORITHM_KEY,
                default="rf_only",
            )
            or "rf_only"
        )
        self.training_labels_edit.setText(labels_dir)
        self.training_data_edit.setText(data_dir)
        self.machine_scope_combo.setCurrentIndex(
            self.machine_scope_combo.findData(
                "selected"
                if self._preferred_machine_scopes
                else "global"
            )
        )
        file_eligibility_index = self.file_eligibility_combo.findData(
            file_eligibility
        )
        self.file_eligibility_combo.setCurrentIndex(
            max(file_eligibility_index, 0)
        )
        labeler_scope_index = self.labeler_scope_combo.findData(
            "selected" if labeler_scope == "selected" else "all"
        )
        self.labeler_scope_combo.setCurrentIndex(
            max(labeler_scope_index, 0)
        )
        target_index = self.target_combo.findData(target_mode)
        self.target_combo.setCurrentIndex(max(target_index, 0))
        algorithm_index = self.algorithm_combo.findData(algorithm)
        self.algorithm_combo.setCurrentIndex(max(algorithm_index, 0))
        self._set_windowing_values(
            window_revs=windowing.window_revs,
            min_window_samples=windowing.min_window_samples,
            max_window_samples=windowing.max_window_samples,
            overlap_percent=windowing.overlap_percent,
            prediction_spacing_mode=windowing.prediction_spacing_mode,
            prediction_spacing_ms=windowing.prediction_spacing_ms,
            sequence_decoding_mode=temporal.sequence_decoding_mode,
            probability_smoothing_windows=(
                temporal.probability_smoothing_windows
            ),
            minimum_decoded_run_ms=temporal.minimum_decoded_run_ms,
        )
        saved_minority_labels = get_runtime_value(
            ML_PAGE_MINORITY_LABELS_KEY,
            default=None,
        )
        if isinstance(saved_minority_labels, list):
            minority_ids = {
                int(value)
                for value in saved_minority_labels
                if str(value).strip().lstrip("-").isdigit()
            }
        else:
            minority_ids = {2}  # default: boost Stability Transition
        for label_id, checkbox in self.minority_class_checkboxes.items():
            checkbox.setChecked(label_id in minority_ids)
        self.minority_boost_spin.setValue(
            float(
                get_runtime_value(
                    ML_PAGE_MINORITY_BOOST_KEY,
                    default=DEFAULT_MINORITY_BOOST,
                )
                or DEFAULT_MINORITY_BOOST
            )
        )
        transition_target = str(
            get_runtime_value(ML_PAGE_TRANSITION_TARGET_KEY, default="transition")
            or "transition"
        )
        self.transition_target_combo.setCurrentIndex(
            max(self.transition_target_combo.findData(transition_target), 0)
        )
        entry_exit_stability = str(
            get_runtime_value(ML_PAGE_ENTRY_EXIT_STABILITY_KEY, default="include")
            or "include"
        )
        self.entry_exit_stability_combo.setCurrentIndex(
            max(self.entry_exit_stability_combo.findData(entry_exit_stability), 0)
        )
        self.fixed_test_split_edit.setText(
            str(get_runtime_value(ML_PAGE_FIXED_TEST_SPLIT_KEY, default="") or "")
        )
        self._on_fixed_test_split_changed()
        self.quick_defaults_checkbox.setChecked(quick_defaults)
        self._on_quick_defaults_toggled(quick_defaults)
        self._schedule_training_machine_discovery()
        self._update_machine_scope_info()
        self._update_training_selection_info()

    def _save_form_state(self) -> None:
        if (
            not self._form_state_ready
            or not hasattr(self, "training_labels_edit")
        ):
            return
        set_runtime_value(
            ML_PAGE_LABELS_DIR_KEY,
            self.training_labels_edit.text().strip() or None,
        )
        set_runtime_value(
            ML_PAGE_DATA_DIR_KEY,
            self.training_data_edit.text().strip() or None,
        )
        set_runtime_value(
            ML_PAGE_TARGET_MODE_KEY,
            self.target_combo.currentData(),
        )
        set_runtime_value(
            ML_PAGE_FIXED_TEST_SPLIT_KEY,
            self.fixed_test_split_edit.text().strip() or None,
        )
        set_runtime_value(
            ML_PAGE_QUICK_DEFAULTS_KEY,
            self.quick_defaults_checkbox.isChecked(),
        )
        set_runtime_value(
            ML_PAGE_MACHINE_SCOPE_KEY,
            self._training_machine_scope(),
        )
        set_runtime_value(
            ML_PAGE_MACHINE_SCOPES_KEY,
            list(self._training_machine_scopes()) or None,
        )
        set_runtime_value(
            ML_PAGE_FILE_ELIGIBILITY_KEY,
            self.file_eligibility_combo.currentData(),
        )
        set_runtime_value(
            ML_PAGE_LABELER_SCOPE_KEY,
            self.labeler_scope_combo.currentData(),
        )
        set_runtime_value(
            ML_PAGE_LABELER_IDS_KEY,
            list(
                self._training_labeler_ids()
                if self.labeler_scope_combo.currentData() == "selected"
                else tuple(sorted(self._preferred_labeler_ids))
            )
            or None,
        )
        set_runtime_value(
            ML_PAGE_ALGORITHM_KEY,
            self.algorithm_combo.currentData(),
        )
        set_runtime_value(
            ML_PAGE_WINDOW_REVS_KEY,
            self.window_revs_spin.value(),
        )
        set_runtime_value(
            ML_PAGE_MIN_WINDOW_SAMPLES_KEY,
            self.min_window_samples_spin.value(),
        )
        set_runtime_value(
            ML_PAGE_MAX_WINDOW_SAMPLES_KEY,
            self.max_window_samples_spin.value(),
        )
        set_runtime_value(
            ML_PAGE_WINDOW_OVERLAP_PERCENT_KEY,
            self.window_overlap_spin.value(),
        )
        set_runtime_value(
            ML_PAGE_PREDICTION_SPACING_MODE_KEY,
            self.prediction_spacing_mode_combo.currentData(),
        )
        set_runtime_value(
            ML_PAGE_PREDICTION_SPACING_MS_KEY,
            self.prediction_spacing_ms_spin.value(),
        )
        set_runtime_value(
            ML_PAGE_SEQUENCE_DECODING_MODE_KEY,
            self.sequence_decoding_combo.currentData(),
        )
        set_runtime_value(
            ML_PAGE_PROBABILITY_SMOOTHING_WINDOWS_KEY,
            self.probability_smoothing_combo.currentData(),
        )
        set_runtime_value(
            ML_PAGE_MINIMUM_DECODED_RUN_MS_KEY,
            self.minimum_decoded_run_ms_spin.value() or None,
        )
        set_runtime_value(
            ML_PAGE_MINORITY_LABELS_KEY,
            [
                label_id
                for label_id, checkbox in self.minority_class_checkboxes.items()
                if checkbox.isChecked()
            ],
        )
        set_runtime_value(
            ML_PAGE_MINORITY_BOOST_KEY,
            self.minority_boost_spin.value(),
        )
        set_runtime_value(
            ML_PAGE_TRANSITION_TARGET_KEY,
            self.transition_target_combo.currentData(),
        )
        set_runtime_value(
            ML_PAGE_ENTRY_EXIT_STABILITY_KEY,
            self.entry_exit_stability_combo.currentData(),
        )

    def _confirm_dirty_document(self) -> bool:
        if self.document is None or not bool(
            getattr(self.document, "dirty", False)
        ):
            return True
        answer = QtWidgets.QMessageBox.warning(
            self,
            "Unsaved Label Changes",
            "The current measurement contains unsaved label changes. The ML "
            "run reads saved annotation files and will not include those changes.\n\n"
            "Start anyway?",
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.Cancel,
            QtWidgets.QMessageBox.Cancel,
        )
        return answer == QtWidgets.QMessageBox.Yes

    def _training_request_from_form(self) -> TrainingRequest:
        machine_scopes = self._training_machine_scopes()
        if (
            self.machine_scope_combo.currentData() == "selected"
            and not machine_scopes
        ):
            raise WorkbenchValidationError(
                "Select at least one training machine or use all machines."
            )
        labeler_ids = self._training_labeler_ids()
        if (
            self.labeler_scope_combo.currentData() == "selected"
            and not labeler_ids
        ):
            raise WorkbenchValidationError(
                "Select at least one training labeler or use all labelers."
            )
        output_text = self.training_output_edit.text().strip()
        model_path = (
            None
            if output_text
            and self._auto_generated_output_path
            and os.path.abspath(output_text)
            == os.path.abspath(self._auto_generated_output_path)
            else output_text or None
        )
        windowing = self._windowing_values_from_form()
        return build_training_request(
            labels_dir=self.training_labels_edit.text().strip(),
            data_dir=self.training_data_edit.text().strip(),
            model_path=model_path,
            target_mode=str(self.target_combo.currentData() or ""),
            model_type=str(
                self.algorithm_combo.currentData() or "rf_only"
            ),
            algorithm_params=self._algorithm_params_from_form(),
            quick_defaults=self.quick_defaults_checkbox.isChecked(),
            run_analysis_after_training=self.training_analysis_checkbox.isChecked(),
            val_ratio=self.val_ratio_spin.value(),
            seed=self.seed_spin.value(),
            limit_files=self.limit_files_spin.value(),
            window_revs=float(windowing["window_revs"]),
            min_window_samples=int(
                windowing["min_window_samples"]
            ),
            max_window_samples=int(
                windowing["max_window_samples"]
            ),
            window_overlap_percent=float(
                windowing["window_overlap_percent"]
            ),
            prediction_spacing_mode=str(
                windowing["prediction_spacing_mode"]
            ),
            prediction_spacing_ms=float(
                windowing["prediction_spacing_ms"]
            ),
            sequence_decoding_mode=str(
                windowing["sequence_decoding_mode"]
            ),
            probability_smoothing_windows=int(
                windowing["probability_smoothing_windows"]
            ),
            minimum_decoded_run_ms=windowing[
                "minimum_decoded_run_ms"
            ],
            machine_scope=self._training_machine_scope(),
            machine_scopes=machine_scopes,
            file_eligibility=str(
                self.file_eligibility_combo.currentData()
                or FILE_ELIGIBILITY_RELEVANT_AND_USABLE
            ),
            labeler_ids=labeler_ids,
            minority_labels=",".join(
                str(label_id)
                for label_id, checkbox in self.minority_class_checkboxes.items()
                if checkbox.isChecked()
            ),
            minority_boost=float(self.minority_boost_spin.value()),
            transition_target=str(
                self.transition_target_combo.currentData() or "transition"
            ),
            entry_exit_stability=str(
                self.entry_exit_stability_combo.currentData() or "include"
            ),
            fixed_test_split_path=self.fixed_test_split_edit.text().strip(),
        )

    @staticmethod
    def _training_audit_signature(request: TrainingRequest) -> str:
        payload = request.to_payload()
        # Output naming does not change the dataset coverage.
        payload.pop("model_path", None)
        return json.dumps(payload, sort_keys=True, separators=(",", ":"))

    @staticmethod
    def _compact_training_audit_summary(
        audit: TrainingDataAudit,
    ) -> dict[str, Any]:
        """Keep the evidence needed to identify an audited queued snapshot."""

        return {
            "machine_scope": audit.machine_scope,
            "machine_scopes": list(audit.machine_scopes),
            "selected_label_sets": (
                audit.selected_label_sets or audit.matched_label_files
            ),
            "unique_measurements": (
                audit.unique_measurements or audit.matched_label_files
            ),
            "estimated_windows": audit.estimated_windows,
            "class_window_counts": dict(audit.class_window_counts),
            "file_eligibility": audit.file_eligibility,
            "selected_labeler_ids": list(audit.selected_labeler_ids),
            "warnings": list(audit.warnings),
            "unresolved_sample_rate_group_count": len(
                audit.unresolved_sample_rate_groups
            ),
        }

    def _prepare_current_audited_request(
        self,
    ) -> tuple[TrainingRequest, int] | None:
        """Return the current audited request, resolving sample rates once."""

        try:
            request = self._training_request_from_form()
        except (WorkbenchValidationError, OSError, ValueError) as exc:
            self._set_training_error(str(exc))
            return None
        self._auto_generated_output_path = request.model_path
        self.training_output_edit.setText(request.model_path)
        signature = self._training_audit_signature(request)
        if signature != self._last_training_audit_signature:
            self._audit_training_form()
            self.training_status_label.setText(
                "This configuration requires a current data audit. Review the "
                "audit, then start it or add it to the queue."
            )
            return None
        audit = self._last_training_audit
        if audit is None:
            self._audit_training_form()
            self.training_status_label.setText(
                "This configuration requires a completed data audit."
            )
            return None

        persisted_sample_rate_defaults = 0
        if audit.unresolved_sample_rate_groups:
            dialog = TrainingSampleRateDialog(
                audit.unresolved_sample_rate_groups,
                self,
            )
            if dialog.exec() != QtWidgets.QDialog.Accepted:
                self.training_status_label.setText(
                    "The configuration was not prepared because unresolved "
                    "sample rates were not confirmed."
                )
                return None
            try:
                sample_rate_resolutions = dialog.confirmed_resolutions()
                persistence_results = persist_training_sample_rate_resolutions(
                    sample_rate_resolutions
                )
            except (OSError, ValueError, WorkbenchValidationError) as exc:
                self._set_training_error(
                    f"Sample-rate confirmation could not be applied: {exc}"
                )
                return None
            persisted_sample_rate_defaults = len(persistence_results)
            request = replace(
                request,
                sample_rate_resolutions=sample_rate_resolutions,
            )
        return request, persisted_sample_rate_defaults

    def _selected_training_queue_item(self) -> TrainingQueueItem | None:
        rows = self.training_queue_table.selectionModel().selectedRows()
        if not rows:
            return None
        item_id = str(
            self.training_queue_table.item(rows[0].row(), 0).data(
                QtCore.Qt.UserRole
            )
            or ""
        )
        try:
            return self._queue_store.get(item_id)
        except TrainingQueueError:
            return None

    def _refresh_training_queue_table(
        self,
        *,
        select_item_id: str | None = None,
    ) -> None:
        """Render persisted queue state without mutating request snapshots."""

        previous = select_item_id
        if previous is None and hasattr(self, "training_queue_table"):
            selected = self._selected_training_queue_item()
            previous = selected.item_id if selected is not None else None
        items = self._queue_store.items
        self.training_queue_table.setRowCount(len(items))
        selected_row = -1
        for row, queue_item in enumerate(items):
            config = queue_item.request_payload.get("config")
            feature_names = (
                list(config.get("selected_feature_names") or ())
                if isinstance(config, Mapping)
                else []
            )
            status_text = queue_item.status.replace("_", " ").title()
            if queue_item.attempts:
                status_text += f" (attempt {queue_item.attempts})"
            values = (
                str(row + 1),
                queue_item.display_name,
                Path(queue_item.model_path).name,
                str(len(feature_names)),
                status_text,
            )
            detail_parts = [
                f"Output: {queue_item.model_path}",
                f"Added: {queue_item.created_at_utc}",
                f"Audit signature: {queue_item.audit_signature}",
            ]
            if queue_item.error_message:
                detail_parts.append(f"Error: {queue_item.error_message}")
            tooltip = "\n".join(detail_parts)
            for column, value in enumerate(values):
                table_item = QtWidgets.QTableWidgetItem(value)
                table_item.setData(QtCore.Qt.UserRole, queue_item.item_id)
                table_item.setToolTip(tooltip)
                self.training_queue_table.setItem(row, column, table_item)
            if queue_item.item_id == previous:
                selected_row = row
        if selected_row >= 0:
            self.training_queue_table.selectRow(selected_row)

        if self._queue_load_error:
            self.training_queue_status_label.setStyleSheet(
                f"color: {WARNING_TEXT_COLOR};"
            )
            self.training_queue_status_label.setText(
                self._queue_load_error
                + " The existing file was left untouched; queue actions are "
                "disabled."
            )
        else:
            counts = {
                status: sum(item.status == status for item in items)
                for status in (
                    QUEUE_STATUS_QUEUED,
                    QUEUE_STATUS_RUNNING,
                    QUEUE_STATUS_COMPLETED,
                    QUEUE_STATUS_FAILED,
                    QUEUE_STATUS_CANCELLED,
                    QUEUE_STATUS_INTERRUPTED,
                )
            }
            self.training_queue_status_label.setStyleSheet(
                f"color: {SECONDARY_TEXT_COLOR};"
            )
            self.training_queue_status_label.setText(
                f"Persistent queue: {counts[QUEUE_STATUS_QUEUED]} queued, "
                f"{counts[QUEUE_STATUS_RUNNING]} running, "
                f"{counts[QUEUE_STATUS_COMPLETED]} completed, "
                f"{counts[QUEUE_STATUS_FAILED]} failed, "
                f"{counts[QUEUE_STATUS_CANCELLED]} cancelled, "
                f"{counts[QUEUE_STATUS_INTERRUPTED]} interrupted. "
                f"File: {self._queue_store.path}"
            )
        self._update_training_queue_controls()

    def _update_training_queue_controls(self) -> None:
        if not hasattr(self, "training_queue_add_button"):
            return
        storage_ready = self._queue_load_error is None
        runner_running = self._runner.is_running
        selected = self._selected_training_queue_item()
        audit_current = bool(
            self._last_training_audit is not None
            and self._last_training_audit_signature is not None
        )
        self.training_queue_add_button.setEnabled(
            storage_ready and audit_current
        )
        self.training_queue_start_button.setEnabled(
            bool(
                storage_ready
                and not runner_running
                and not self._queue_active
                and self._queue_store.next_queued() is not None
            )
        )
        self.training_queue_stop_button.setEnabled(self._queue_active)
        self.training_queue_retry_button.setEnabled(
            bool(
                storage_ready
                and selected is not None
                and selected.status in QUEUE_RETRYABLE_STATUSES
            )
        )
        self.training_queue_remove_button.setEnabled(
            bool(
                storage_ready
                and selected is not None
                and selected.status != QUEUE_STATUS_RUNNING
            )
        )
        self.training_queue_clear_button.setEnabled(
            bool(
                storage_ready
                and any(
                    item.status in QUEUE_FINISHED_STATUSES
                    for item in self._queue_store.items
                )
            )
        )

    def _add_audited_configuration_to_queue(self) -> None:
        if self._queue_load_error or not self._confirm_dirty_document():
            return
        prepared = self._prepare_current_audited_request()
        if prepared is None:
            return
        request, persisted_defaults = prepared
        audit = self._last_training_audit
        audit_signature = str(self._last_training_audit_signature or "")
        if audit is None or not audit_signature:
            self._set_training_error("A completed audit is required before queueing.")
            return
        feature_names = tuple(
            str(value)
            for value in request.config.get("selected_feature_names") or ()
        )
        scope = (
            ", ".join(request.machine_scopes)
            if request.machine_scopes
            else "all machines"
        )
        display_name = (
            f"{request.model_type.upper()} | {scope} | "
            f"{len(feature_names)} features"
        )
        try:
            queue_item = self._queue_store.add(
                display_name=display_name,
                request_payload=request.to_payload(),
                audit_signature=audit_signature,
                audit_summary=self._compact_training_audit_summary(audit),
            )
        except (OSError, TrainingQueueError) as exc:
            self._set_training_error(f"Configuration could not be queued: {exc}")
            return
        self._refresh_training_queue_table(select_item_id=queue_item.item_id)
        suffix = (
            f" Saved {persisted_defaults} sample-rate machine default(s)."
            if persisted_defaults
            else ""
        )
        self.training_status_label.setStyleSheet("")
        self.training_status_label.setText(
            f"Audited configuration added to the training queue.{suffix}"
        )

    def _start_training_queue(self) -> None:
        if self._queue_load_error or self._runner.is_running:
            return
        if self._queue_store.next_queued() is None:
            self.training_queue_status_label.setText(
                "No queued training configuration is available."
            )
            return
        if not self._confirm_dirty_document():
            return
        self._queue_active = True
        self._update_training_queue_controls()
        self._start_next_queued_training()

    def _start_next_queued_training(self) -> None:
        if not self._queue_active or self._runner.is_running:
            return
        queue_item = self._queue_store.next_queued()
        if queue_item is None:
            self._queue_active = False
            self._queue_current_item_id = None
            self._refresh_training_queue_table()
            self.training_status_label.setStyleSheet("")
            self.training_status_label.setText(
                "Training queue finished. Review failed or interrupted items "
                "before clearing the queue."
            )
            return

        self._queue_current_item_id = queue_item.item_id
        self._queue_current_error = None
        self._queue_current_result = None
        try:
            self._queue_store.mark_running(queue_item.item_id)
        except (OSError, TrainingQueueError) as exc:
            self._queue_active = False
            self._queue_current_item_id = None
            self._set_training_error(
                f"Queue state could not be saved before training: {exc}"
            )
            self._refresh_training_queue_table()
            return
        try:
            request = validate_training_request(
                TrainingRequest.from_payload(queue_item.request_payload)
            )
        except (
            OSError,
            TypeError,
            ValueError,
            TrainingQueueError,
            WorkbenchValidationError,
        ) as exc:
            try:
                self._queue_store.mark_failed(queue_item.item_id, str(exc))
            except (OSError, TrainingQueueError) as persist_exc:
                self._queue_active = False
                self._set_training_error(
                    "Invalid queue request could not be recorded as failed: "
                    f"{persist_exc}"
                )
            self._queue_current_item_id = None
            self._refresh_training_queue_table()
            if self._queue_active:
                QtCore.QTimer.singleShot(0, self._start_next_queued_training)
            return

        self._active_operation = "train_queue"
        self._set_running_state(True)
        self.training_status_label.setStyleSheet("")
        self.training_status_label.setText(
            f"Queue training {queue_item.display_name} ..."
        )
        self._refresh_training_queue_table(select_item_id=queue_item.item_id)
        try:
            self._runner.start(request.to_payload())
        except Exception as exc:  # noqa: BLE001 - surfaced in queue state.
            self._queue_current_error = str(exc)
            try:
                self._queue_store.mark_failed(queue_item.item_id, str(exc))
            except (OSError, TrainingQueueError) as persist_exc:
                self._queue_active = False
                self._set_training_error(
                    f"Runner start failed and queue state could not be saved: {persist_exc}"
                )
            self._queue_current_item_id = None
            self._active_operation = None
            self._set_running_state(False)
            self._refresh_training_queue_table()
            QtCore.QTimer.singleShot(0, self._start_next_queued_training)

    def _stop_training_queue_after_current(self) -> None:
        self._queue_active = False
        self._update_training_queue_controls()
        self.training_queue_status_label.setText(
            "Queue paused. The current training continues; remaining queued "
            "items stay persisted for the next Start Queue action."
        )

    def _retry_selected_training_queue_item(self) -> None:
        selected = self._selected_training_queue_item()
        if selected is None:
            return
        try:
            self._queue_store.requeue(selected.item_id)
        except (OSError, TrainingQueueError) as exc:
            self._set_training_error(f"Queue item could not be retried: {exc}")
            return
        self._refresh_training_queue_table(select_item_id=selected.item_id)

    def _remove_selected_training_queue_item(self) -> None:
        selected = self._selected_training_queue_item()
        if selected is None:
            return
        try:
            self._queue_store.remove(selected.item_id)
        except (OSError, TrainingQueueError) as exc:
            self._set_training_error(f"Queue item could not be removed: {exc}")
            return
        self._refresh_training_queue_table()

    def _clear_finished_training_queue_items(self) -> None:
        try:
            removed = self._queue_store.clear_finished()
        except (OSError, TrainingQueueError) as exc:
            self._set_training_error(f"Finished queue items could not be cleared: {exc}")
            return
        self._refresh_training_queue_table()
        self.training_status_label.setText(
            f"Removed {removed} finished queue item(s)."
        )

    def _audit_training_form(self) -> None:
        try:
            request = self._training_request_from_form()
        except (WorkbenchValidationError, OSError, ValueError) as exc:
            self._set_training_error(str(exc))
            return
        self._auto_generated_output_path = request.model_path
        self.training_output_edit.setText(request.model_path)
        self._save_form_state()
        signature = self._training_audit_signature(request)
        self._last_training_audit_signature = None
        self._last_training_audit = None
        self._training_audit_generation += 1
        generation = self._training_audit_generation
        worker = _TrainingAuditWorker(generation, signature, request)
        self._training_audit_workers[generation] = worker
        worker.finished.connect(self._on_training_audit_finished)
        worker.failed.connect(self._on_training_audit_failed)
        self.training_audit_button.setEnabled(False)
        self.training_start_button.setEnabled(False)
        self._update_training_queue_controls()
        self.training_audit_label.setStyleSheet("")
        scope_text = (
            ", ".join(request.machine_scopes)
            if request.machine_scopes
            else "all machines"
        )
        self.training_audit_label.setText(
            f"Auditing training coverage for {scope_text} ..."
        )
        get_background_task_manager().start_task(
            worker,
            name=f"ML training audit: {request.machine_scope}",
            finish_signals=(worker.finished, worker.failed),
        )

    @QtCore.Slot(int, object, object)
    def _on_training_audit_finished(
        self,
        generation: int,
        signature_value: object,
        audit_value: object,
    ) -> None:
        self._training_audit_workers.pop(int(generation), None)
        if int(generation) != self._training_audit_generation:
            return
        self.training_audit_button.setEnabled(not self._runner.is_running)
        self.training_start_button.setEnabled(not self._runner.is_running)
        if not isinstance(audit_value, TrainingDataAudit):
            self._set_training_error(
                "Training audit returned an unexpected result."
            )
            return
        self._last_training_audit_signature = str(signature_value)
        self._last_training_audit = audit_value
        counts = ", ".join(
            f"{label}={count}"
            for label, count in audit_value.class_window_counts.items()
        ) or "none"
        selected_label_sets = (
            audit_value.selected_label_sets
            or audit_value.matched_label_files
        )
        unique_measurements = (
            audit_value.unique_measurements
            or audit_value.matched_label_files
        )
        lines = [
            "Audit ["
            + (
                ", ".join(audit_value.machine_scopes)
                if audit_value.machine_scopes
                else "all machines"
            )
            + "]: "
            f"{selected_label_sets} selected label sets from "
            f"{audit_value.scanned_label_files} annotation JSON files, "
            f"representing {unique_measurements} source measurements; "
            f"about {audit_value.estimated_windows} windows."
            + (
                # Learned from earlier runs on this machine, padded so the
                # announced time is the pessimistic one.
                " Expect roughly "
                + format_duration(
                    estimate_total_seconds(
                        (audit_value.machine_scopes or ("",))[0],
                        audit_value.estimated_windows,
                    )
                )
                + " of training."
                if audit_value.estimated_windows
                else ""
            ),
            (
                "Selection: "
                f"file eligibility={audit_value.file_eligibility}; "
                "requested labelers="
                + (
                    ", ".join(audit_value.selected_labeler_ids)
                    if audit_value.selected_labeler_ids
                    else "all"
                )
                + "; labelers used="
                + (
                    ", ".join(audit_value.labeler_ids_used)
                    if audit_value.labeler_ids_used
                    else "none/legacy"
                )
                + "."
            ),
            (
                "Excluded before window estimation: "
                f"{audit_value.excluded_by_file_eligibility} by file "
                "eligibility, "
                f"{audit_value.excluded_by_labeler} by labeler; "
                f"{audit_value.duplicate_measurements} source "
                "measurements have multiple selected annotations."
            ),
            f"Estimated class windows: {counts}",
        ]
        geometry = audit_value.window_geometry
        if geometry is not None:
            hop_request = (
                f"target {geometry.requested_prediction_spacing_ms:g} ms"
                if (
                    geometry.prediction_spacing_mode
                    == PREDICTION_SPACING_MODE_FIXED_MS
                    and geometry.requested_prediction_spacing_ms is not None
                )
                else f"{geometry.requested_overlap_percent:g}% overlap"
            )
            lines.extend(
                [
                    (
                        "Window geometry "
                        f"({geometry.files_evaluated} files; "
                        f"target {geometry.requested_revolutions:g} rev; "
                        f"{hop_request}):"
                    ),
                    (
                        "Samples min / median / max: "
                        f"{geometry.window_samples_min:,} / "
                        f"{geometry.window_samples_median:,.1f} / "
                        f"{geometry.window_samples_max:,}"
                    ),
                    (
                        "Window duration min / median / max: "
                        f"{geometry.window_duration_ms_min:.2f} / "
                        f"{geometry.window_duration_ms_median:.2f} / "
                        f"{geometry.window_duration_ms_max:.2f} ms"
                    ),
                    (
                        "Step duration min / median / max: "
                        f"{geometry.step_duration_ms_min:.2f} / "
                        f"{geometry.step_duration_ms_median:.2f} / "
                        f"{geometry.step_duration_ms_max:.2f} ms"
                    ),
                    (
                        "Effective revolutions min / median / max: "
                        f"{geometry.effective_revolutions_min:.2f} / "
                        f"{geometry.effective_revolutions_median:.2f} / "
                        f"{geometry.effective_revolutions_max:.2f}; "
                        "clamped files: "
                        f"{geometry.minimum_clamped_files} minimum, "
                        f"{geometry.maximum_clamped_files} maximum"
                    ),
                    (
                        "Temporal decoding: "
                        f"{geometry.sequence_decoding_mode}; "
                        f"{geometry.probability_smoothing_windows}-window "
                        "probability smoothing"
                    ),
                    (
                        "Evidence support min / median / max: "
                        f"{geometry.evidence_support_ms_min:.2f} / "
                        f"{geometry.evidence_support_ms_median:.2f} / "
                        f"{geometry.evidence_support_ms_max:.2f} ms"
                    ),
                    (
                        "Nominal minimum decoded run min / median / max: "
                        f"{geometry.minimum_decoded_run_ms_min:.2f} / "
                        f"{geometry.minimum_decoded_run_ms_median:.2f} / "
                        f"{geometry.minimum_decoded_run_ms_max:.2f} ms"
                    ),
                ]
            )
            if geometry.step_clamped_files:
                lines.append(
                    "Fixed prediction spacing was clamped to one full window "
                    f"for {geometry.step_clamped_files} files."
                )
        if audit_value.unresolved_sample_rate_groups:
            lines.append("Required sample-rate confirmation:")
            for group in audit_value.unresolved_sample_rate_groups:
                rate = group.suggested_sample_rate_hz
                proposal = f"{rate:g} Hz proposed for" if rate is not None else "Enter a sample rate for"
                lines.append(
                    f"- {group.machine_name}: {proposal} "
                    f"{group.selected_label_sets} selected label set(s) from "
                    f"{group.unique_measurements} measurement(s)."
                )
        if audit_value.warnings:
            lines.append("Warnings:")
            lines.extend(f"- {warning}" for warning in audit_value.warnings)
            if audit_value.unresolved_sample_rate_groups:
                lines.append(
                    "Coverage warnings are non-blocking preflight estimates, "
                    "but unresolved sample rates require explicit confirmation. "
                    "After training, the completed model bundle's Complete "
                    "dataset manifest is authoritative."
                )
            else:
                lines.append(
                    "These are non-blocking preflight estimates. Training remains "
                    "available in Developer mode; after training, the completed "
                    "model bundle's Complete dataset manifest is authoritative."
                )
            self.training_audit_label.setStyleSheet(
                f"color: {WARNING_TEXT_COLOR};"
            )
        else:
            lines.append("No coverage warnings.")
            self.training_audit_label.setStyleSheet(
                f"color: {SECONDARY_TEXT_COLOR};"
            )
        self.training_audit_label.setText("\n".join(lines))
        self._update_training_queue_controls()

    @QtCore.Slot(int, str)
    def _on_training_audit_failed(
        self,
        generation: int,
        message: str,
    ) -> None:
        self._training_audit_workers.pop(int(generation), None)
        if int(generation) != self._training_audit_generation:
            return
        self.training_audit_button.setEnabled(not self._runner.is_running)
        self.training_start_button.setEnabled(not self._runner.is_running)
        self._set_training_error(f"Training audit failed: {message}")
        self._update_training_queue_controls()

    def _start_training(self) -> None:
        if not self._confirm_dirty_document():
            return
        prepared = self._prepare_current_audited_request()
        if prepared is None:
            return
        request, persisted_sample_rate_defaults = prepared
        self._save_form_state()
        self._active_operation = "train"
        self._set_running_state(True)
        self.training_status_label.setStyleSheet("")
        status_text = "Starting ML runner ..."
        if persisted_sample_rate_defaults:
            status_text += (
                f" Saved {persisted_sample_rate_defaults} sample-rate "
                "machine default(s)."
            )
        self.training_status_label.setText(status_text)
        try:
            self._runner.start(request.to_payload())
        except Exception as exc:
            self._set_running_state(False)
            self._set_training_error(str(exc))

    def _start_analysis(self) -> None:
        summary = self._selected_summary()
        if summary is None:
            self._set_analysis_error("Select a model first.")
            return
        component = (
            str(self.analysis_component_combo.currentData())
            if summary.target_mode == TARGET_MODE_HIERARCHICAL_2PLUS3
            else None
        )
        try:
            request = build_permutation_importance_request(
                model_path=summary.path,
                labels_dir=self.training_labels_edit.text().strip(),
                data_dir=self.training_data_edit.text().strip(),
                n_repeats=self.analysis_repeats_spin.value(),
                max_eval_windows=self.analysis_max_windows_spin.value(),
                evaluation_mode=str(
                    self.analysis_evaluation_combo.currentData()
                ),
                hierarchical_component=component,
            )
        except (WorkbenchValidationError, OSError, ValueError) as exc:
            self._set_analysis_error(str(exc))
            return
        self._active_operation = "permutation_importance"
        self._set_running_state(True)
        self.analysis_status_label.setStyleSheet("")
        self.analysis_status_label.setText("Starting ML runner ...")
        try:
            self._runner.start(request.to_payload())
        except Exception as exc:
            self._set_running_state(False)
            self._set_analysis_error(str(exc))

    def _set_running_state(self, running: bool) -> None:
        self.training_start_button.setEnabled(not running)
        current_audit_running = (
            self._training_audit_generation
            in self._training_audit_workers
        )
        self.training_audit_button.setEnabled(
            not running and not current_audit_running
        )
        self.analysis_start_button.setEnabled(
            bool(
                not running
                and self._selected_summary() is not None
                and self._selected_summary().compatible
            )
        )
        self.training_cancel_button.setEnabled(
            running and self._active_operation in {"train", "train_queue"}
        )
        self.analysis_cancel_button.setEnabled(
            running and self._active_operation == "permutation_importance"
        )
        current_scan_running = (
            self._model_refresh_generation in self._model_list_workers
        )
        self.refresh_button.setEnabled(
            not running and not current_scan_running
        )
        self._update_model_action_state(self._selected_summary())
        if running:
            self.training_progress.setRange(0, 0)
        else:
            self.training_progress.setRange(0, 100)
        self._update_training_queue_controls()

    def _on_runner_progress(
        self,
        stage: str,
        message: str,
        fraction: object,
    ) -> None:
        display = f"{stage}: {message}" if stage else message
        if fraction is None:
            self.training_progress.setRange(0, 0)
        else:
            try:
                numeric = max(0.0, min(1.0, float(fraction)))
            except (TypeError, ValueError):
                numeric = 0.0
            self.training_progress.setRange(0, 100)
            self.training_progress.setValue(round(numeric * 100))
        if self._active_operation in {"train", "train_queue"}:
            self.training_status_label.setText(display)
        else:
            self.analysis_status_label.setText(display)
        self.statusMessage.emit(display)

    def _on_runner_result(self, event: dict[str, Any]) -> None:
        if self._active_operation in {"train", "train_queue"}:
            model_path = str(event.get("model_path") or "")
            metrics = dict(event.get("validation_metrics") or {})
            summary = self._format_metric_summary(metrics)
            analysis_count = len(event.get("analysis_results") or [])
            text = f"Training completed: {model_path}"
            if summary:
                text += f"\n{summary}"
            if analysis_count:
                text += f"\n{analysis_count} permutation-importance result(s) written."
            baseline_comparison = dict(
                event.get("baseline_comparison") or {}
            )
            if model_path and baseline_comparison:
                self._baseline_comparisons_by_path[
                    os.path.abspath(model_path)
                ] = baseline_comparison
            if baseline_comparison.get("status") == "complete":
                candidate_scores = dict(
                    (
                        baseline_comparison.get("candidate")
                        or {}
                    ).get("scores")
                    or {}
                )
                global_scores = dict(
                    (
                        baseline_comparison.get("global_baseline")
                        or {}
                    ).get("scores")
                    or {}
                )
                deltas = dict(
                    baseline_comparison.get("score_deltas") or {}
                )
                recommendation = (
                    "recommended"
                    if baseline_comparison.get(
                        "recommended_for_approval"
                    )
                    else "not recommended"
                )
                text += (
                    "\nChampion/Challenger "
                    f"[{baseline_comparison.get('held_out_split', '-')}]"
                    f": candidate balanced accuracy "
                    f"{float(candidate_scores.get('balanced_accuracy', 0.0)):.3f}"
                    f" vs global "
                    f"{float(global_scores.get('balanced_accuracy', 0.0)):.3f}"
                    f" (delta "
                    f"{float(deltas.get('balanced_accuracy', 0.0)):+.3f}); "
                    f"approval {recommendation}."
                )
            elif baseline_comparison:
                text += (
                    "\nChampion/Challenger comparison unavailable: "
                    + str(
                        baseline_comparison.get("reason")
                        or "unknown reason"
                    )
                )
            dataset_audit = dict(event.get("dataset_audit") or {})
            if dataset_audit:
                selected_label_sets = int(
                    dataset_audit.get("selected_label_sets")
                    or dataset_audit.get("matched_label_files")
                    or 0
                )
                unique_measurements = int(
                    dataset_audit.get("unique_measurements")
                    or dataset_audit.get("matched_label_files")
                    or 0
                )
                final_audit_text = (
                    "Final runner audit: "
                    f"{selected_label_sets} selected label sets representing "
                    f"{unique_measurements} source measurements, "
                    f"about {dataset_audit.get('estimated_windows', 0)} "
                    "pre-feature windows. The model bundle contains the "
                    "authoritative post-filter counts."
                )
                if self._active_operation == "train_queue":
                    text += "\n" + final_audit_text
                else:
                    self.training_audit_label.setText(final_audit_text)
            warning = str(event.get("warning") or "")
            if warning:
                text += f"\nWarning: {warning}"
            self.training_status_label.setStyleSheet("")
            self.training_status_label.setText(text)
            self.refresh_models(force=True, select_path=model_path)
            analysis_results = event.get("analysis_results") or []
            if analysis_results:
                self._render_analysis_result(dict(analysis_results[-1]))
            if self._active_operation == "train_queue":
                self._queue_current_result = {
                    "model_path": model_path,
                    "validation_metrics": metrics,
                    "analysis_result_count": analysis_count,
                    "warning": warning or None,
                }
        else:
            self._render_analysis_result(event)
        self._set_page_status("ML runner finished successfully.")

    @staticmethod
    def _format_metric_summary(metrics: Mapping[str, Any]) -> str:
        parts: list[str] = []
        for key, label in (
            ("accuracy", "Accuracy"),
            ("balanced_accuracy", "Balanced accuracy"),
            ("macro_f1", "Macro F1"),
        ):
            value = metrics.get(key)
            if value is None:
                continue
            try:
                parts.append(f"{label}: {float(value):.3f}")
            except (TypeError, ValueError):
                continue
        return " | ".join(parts)

    def _render_analysis_result(self, result: Mapping[str, Any]) -> None:
        rows = list(result.get("rows") or [])
        result_model_path = str(result.get("model_path") or "").strip()
        if result_model_path:
            self._analysis_results_by_model[
                os.path.abspath(result_model_path)
            ] = dict(result)
        self.evaluation_widget.set_permutation_result(result)
        self.feature_scatter_widget.set_permutation_result(result)
        self._last_analysis_path = str(result.get("output_path") or "") or None
        baselines = dict(result.get("baseline_scores") or {})
        baseline_text = ", ".join(
            f"{key}={float(value):.4f}"
            for key, value in baselines.items()
        )
        component = result.get("analysis_component")
        status_parts = ["Permutation importance completed."]
        if component:
            status_parts.append(f"Stage: {component}")
        if baseline_text:
            status_parts.append(f"Baselines: {baseline_text}")
        if self._last_analysis_path:
            status_parts.append(self._last_analysis_path)
        self.analysis_status_label.setStyleSheet("")
        self.analysis_status_label.setText("\n".join(status_parts))

        sorting = self.analysis_table.isSortingEnabled()
        self.analysis_table.setSortingEnabled(False)
        self.analysis_table.setRowCount(len(rows))
        for row_index, row in enumerate(rows):
            stored_feature_name = str(row.get("feature", ""))
            values = (
                row_index + 1,
                get_feature_display_name(
                    stored_feature_name,
                    primary_axis=self._feature_display_axis,
                ),
                float(row.get("importance_mean", 0.0)),
                float(row.get("importance_std", 0.0)),
            )
            for column, value in enumerate(values):
                item = QtWidgets.QTableWidgetItem()
                if column in (0,):
                    item.setData(QtCore.Qt.DisplayRole, int(value))
                elif column in (2, 3):
                    item.setData(QtCore.Qt.DisplayRole, float(value))
                else:
                    item.setText(str(value))
                    if column == 1 and str(value) != stored_feature_name:
                        item.setToolTip(
                            f"Stored feature name: {stored_feature_name}"
                        )
                self.analysis_table.setItem(row_index, column, item)
        self.analysis_table.setSortingEnabled(sorting)
        if sorting:
            self.analysis_table.sortItems(
                2,
                QtCore.Qt.DescendingOrder,
            )
        self.analysis_export_button.setEnabled(
            bool(
                self._last_analysis_path
                and os.path.isfile(self._last_analysis_path)
            )
        )

    def _on_runner_error(self, message: str, traceback_text: str) -> None:
        detail = str(message)
        if traceback_text:
            detail += f"\n\n{traceback_text}"
        if self._active_operation in {"train", "train_queue"}:
            self._set_training_error(detail)
            if self._active_operation == "train_queue":
                self._queue_current_error = detail
        else:
            self._set_analysis_error(detail)
        self._set_page_error(message)

    def _on_runner_cancelled(self) -> None:
        text = "ML operation cancelled. Complete atomic artifacts, if any, were retained."
        if self._active_operation in {"train", "train_queue"}:
            self.training_status_label.setStyleSheet("")
            self.training_status_label.setText(text)
            if self._active_operation == "train_queue":
                self._queue_active = False
                self._queue_current_error = "Cancelled by user."
        else:
            self.analysis_status_label.setStyleSheet("")
            self.analysis_status_label.setText(text)
        self._set_page_status(text)

    def _on_runner_finished(self, success: bool) -> None:
        operation = self._active_operation
        if operation == "train_queue":
            item_id = self._queue_current_item_id
            if item_id:
                try:
                    queue_item = self._queue_store.get(item_id)
                    if queue_item.status == QUEUE_STATUS_RUNNING:
                        if success and self._queue_current_result is not None:
                            self._queue_store.mark_completed(
                                item_id,
                                result_summary=self._queue_current_result,
                            )
                        elif self._queue_shutdown_in_progress:
                            self._queue_store.mark_interrupted(
                                item_id,
                                "The application closed while this queue item was running.",
                            )
                        elif self._queue_current_error == "Cancelled by user.":
                            self._queue_store.mark_cancelled(item_id)
                        else:
                            self._queue_store.mark_failed(
                                item_id,
                                self._queue_current_error or "Training failed.",
                            )
                except (OSError, TrainingQueueError) as exc:
                    self._queue_active = False
                    self._set_page_error(
                        f"Training finished, but queue state could not be saved: {exc}"
                    )
            self._queue_current_item_id = None
            self._queue_current_error = None
            self._queue_current_result = None
            self._set_running_state(False)
            self._active_operation = None
            self._refresh_training_queue_table()
            self.refresh_models(select_path=self._selected_model_path)
            if self._queue_active:
                QtCore.QTimer.singleShot(0, self._start_next_queued_training)
            return
        self._set_running_state(False)
        self._active_operation = None
        self.refresh_models(select_path=self._selected_model_path)

    def _on_runner_stalled(self, message: str) -> None:
        self._set_page_error(message)
        if self._active_operation in {"train", "train_queue"}:
            self.training_status_label.setText(message)
        else:
            self.analysis_status_label.setText(message)

    def _export_analysis_csv(self) -> None:
        source_path = self._last_analysis_path
        if not source_path or not os.path.isfile(source_path):
            self._set_analysis_error("No analysis CSV is available to export.")
            return
        destination, _filter = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Export Permutation Importance",
            os.path.basename(source_path),
            "CSV files (*.csv)",
        )
        if not destination:
            return
        if not destination.lower().endswith(".csv"):
            destination += ".csv"
        try:
            with open(source_path, "rb") as handle:
                atomic_write_bytes(destination, handle.read())
        except OSError as exc:
            self._set_analysis_error(f"CSV export failed: {exc}")
            return
        self._set_page_status(f"Permutation importance exported: {destination}")

    def _set_page_status(self, message: str) -> None:
        self.page_status_label.setStyleSheet(
            f"color: {SECONDARY_TEXT_COLOR};"
        )
        self.page_status_label.setText(str(message))
        self.statusMessage.emit(str(message))

    def _set_page_error(self, message: str) -> None:
        self.page_status_label.setStyleSheet(
            f"color: {WARNING_TEXT_COLOR};"
        )
        self.page_status_label.setText(str(message))
        self.statusMessage.emit(str(message))

    def _set_training_error(self, message: str) -> None:
        self.training_status_label.setStyleSheet(
            f"color: {WARNING_TEXT_COLOR};"
        )
        self.training_status_label.setText(str(message))

    def _set_analysis_error(self, message: str) -> None:
        self.analysis_status_label.setStyleSheet(
            f"color: {WARNING_TEXT_COLOR};"
        )
        self.analysis_status_label.setText(str(message))


__all__ = ["MlPage"]
