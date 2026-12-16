# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Reader-focused evaluation view for ML Workbench model bundles."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from labeling_tool.ml.feature_catalog import get_feature_display_name
from labeling_tool.services.ml_workbench_service import (
    ModelDetails,
)
from labeling_tool.ui.constants import (
    LABEL_COLOR_MAP,
    SECONDARY_TEXT_COLOR,
)
from labeling_tool.ui.widgets.tracking_plot_widget import (
    TrackingPlotWidget,
)


@dataclass(frozen=True)
class _MetricView:
    """One comparable metric set and the stage at which it was calculated."""

    title: str
    explanation: str
    metrics: Mapping[str, Any]


@dataclass(frozen=True)
class _ImportanceView:
    """One feature-importance result shown in the Evaluation tab."""

    title: str
    explanation: str
    rows: tuple[Mapping[str, Any], ...]


class MlEvaluationWidget(QtWidgets.QWidget):
    """Present model quality without exposing the raw bundle structure first."""

    _METRIC_COLUMNS = (
        "Accuracy",
        "Balanced Accuracy",
        "Macro F1",
        "Weighted F1",
        "Scored / Total",
        "Excluded",
    )
    _PER_CLASS_COLUMNS = (
        "Class",
        "Precision",
        "Recall",
        "F1",
        "Support",
    )
    _IMPORTANCE_COLUMNS = (
        "Rank",
        "Feature",
        "Importance Mean",
        "Importance Std",
    )

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self._details: ModelDetails | None = None
        self._model_path: str | None = None
        self._metric_views: list[_MetricView] = []
        self._importance_views: list[_ImportanceView] = []
        self._permutation_view: _ImportanceView | None = None
        self._primary_axis = "x"
        self._build_ui()
        self.clear()

    def _build_ui(self) -> None:
        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(8)

        intro = QtWidgets.QLabel(
            "Evaluation keeps independent quality evidence separate from model "
            "metadata. Rows are ordered actual class → predicted class."
        )
        intro.setWordWrap(True)
        intro.setStyleSheet(f"color: {SECONDARY_TEXT_COLOR};")
        root.addWidget(intro)

        metric_row = QtWidgets.QHBoxLayout()
        metric_label = QtWidgets.QLabel("Evaluation view")
        metric_label.setToolTip(
            "Choose whether the table shows the combined final result, the "
            "raw model output, the process stage, or the stability stage."
        )
        metric_row.addWidget(metric_label)
        self.metric_combo = QtWidgets.QComboBox()
        self.metric_combo.setToolTip(metric_label.toolTip())
        self.metric_combo.currentIndexChanged.connect(
            self._render_selected_metric
        )
        metric_row.addWidget(self.metric_combo, stretch=1)
        root.addLayout(metric_row)

        self.metric_explanation_label = QtWidgets.QLabel()
        self.metric_explanation_label.setWordWrap(True)
        self.metric_explanation_label.setTextInteractionFlags(
            QtCore.Qt.TextSelectableByMouse
        )
        self.metric_explanation_label.setStyleSheet(
            f"color: {SECONDARY_TEXT_COLOR};"
        )
        root.addWidget(self.metric_explanation_label)

        self.metric_table = QtWidgets.QTableWidget(
            1,
            len(self._METRIC_COLUMNS),
        )
        self.metric_table.setHorizontalHeaderLabels(self._METRIC_COLUMNS)
        self.metric_table.verticalHeader().setVisible(False)
        self.metric_table.setEditTriggers(
            QtWidgets.QAbstractItemView.NoEditTriggers
        )
        self.metric_table.setSelectionMode(
            QtWidgets.QAbstractItemView.NoSelection
        )
        self.metric_table.setMaximumHeight(86)
        metric_header = self.metric_table.horizontalHeader()
        for column in range(len(self._METRIC_COLUMNS)):
            metric_header.setSectionResizeMode(
                column,
                QtWidgets.QHeaderView.Stretch,
            )
        root.addWidget(self.metric_table)

        metric_splitter = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        metric_splitter.setChildrenCollapsible(False)
        metric_splitter.addWidget(self._build_confusion_group())
        metric_splitter.addWidget(self._build_per_class_group())
        metric_splitter.setStretchFactor(0, 1)
        metric_splitter.setStretchFactor(1, 1)

        importance_group = QtWidgets.QGroupBox("Feature importance")
        importance_layout = QtWidgets.QVBoxLayout(importance_group)
        importance_row = QtWidgets.QHBoxLayout()
        importance_row.addWidget(QtWidgets.QLabel("Importance view"))
        self.importance_combo = QtWidgets.QComboBox()
        self.importance_combo.currentIndexChanged.connect(
            self._render_selected_importance
        )
        importance_row.addWidget(self.importance_combo, stretch=1)
        importance_layout.addLayout(importance_row)
        self.importance_explanation_label = QtWidgets.QLabel()
        self.importance_explanation_label.setWordWrap(True)
        self.importance_explanation_label.setStyleSheet(
            f"color: {SECONDARY_TEXT_COLOR};"
        )
        importance_layout.addWidget(self.importance_explanation_label)
        self.importance_table = QtWidgets.QTableWidget(
            0,
            len(self._IMPORTANCE_COLUMNS),
        )
        self.importance_table.setHorizontalHeaderLabels(
            self._IMPORTANCE_COLUMNS
        )
        self.importance_table.setEditTriggers(
            QtWidgets.QAbstractItemView.NoEditTriggers
        )
        self.importance_table.setAlternatingRowColors(True)
        self.importance_table.setSortingEnabled(True)
        importance_header = self.importance_table.horizontalHeader()
        for column in range(len(self._IMPORTANCE_COLUMNS)):
            importance_header.setSectionResizeMode(
                column,
                QtWidgets.QHeaderView.Interactive,
            )
        for column, width in enumerate((65, 330, 150, 150)):
            self.importance_table.setColumnWidth(column, width)
        self.importance_table.sortItems(
            2,
            QtCore.Qt.DescendingOrder,
        )
        importance_layout.addWidget(self.importance_table, stretch=1)

        # Stack the confusion/per-class block above feature importance in a
        # vertical splitter so the confusion matrix and per-class quality panels
        # can be dragged taller (expanded downward), trading height with the
        # feature-importance panel below them.
        vertical_splitter = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        vertical_splitter.setChildrenCollapsible(False)
        vertical_splitter.addWidget(metric_splitter)
        vertical_splitter.addWidget(importance_group)
        vertical_splitter.setStretchFactor(0, 2)
        vertical_splitter.setStretchFactor(1, 2)
        root.addWidget(vertical_splitter, stretch=1)

    def _build_confusion_group(self) -> QtWidgets.QGroupBox:
        group = QtWidgets.QGroupBox("Confusion matrix")
        layout = QtWidgets.QVBoxLayout(group)
        hint = QtWidgets.QLabel(
            "Rows are actual classes; columns are predictions. Darker cells "
            "contain a larger share of that actual class."
        )
        hint.setWordWrap(True)
        hint.setStyleSheet(f"color: {SECONDARY_TEXT_COLOR};")
        layout.addWidget(hint)
        self.confusion_table = QtWidgets.QTableWidget()
        self.confusion_table.setEditTriggers(
            QtWidgets.QAbstractItemView.NoEditTriggers
        )
        self.confusion_table.setSelectionMode(
            QtWidgets.QAbstractItemView.NoSelection
        )
        layout.addWidget(self.confusion_table, stretch=1)
        return group

    def _build_per_class_group(self) -> QtWidgets.QGroupBox:
        group = QtWidgets.QGroupBox("Per-class quality")
        layout = QtWidgets.QVBoxLayout(group)
        hint = QtWidgets.QLabel(
            "Recall answers “how much of this actual class was found?”; "
            "precision answers “how often was this prediction correct?”"
        )
        hint.setWordWrap(True)
        hint.setStyleSheet(f"color: {SECONDARY_TEXT_COLOR};")
        layout.addWidget(hint)
        self.per_class_table = QtWidgets.QTableWidget(
            0,
            len(self._PER_CLASS_COLUMNS),
        )
        self.per_class_table.setHorizontalHeaderLabels(
            self._PER_CLASS_COLUMNS
        )
        self.per_class_table.setEditTriggers(
            QtWidgets.QAbstractItemView.NoEditTriggers
        )
        self.per_class_table.setAlternatingRowColors(True)
        per_class_header = self.per_class_table.horizontalHeader()
        for column in range(len(self._PER_CLASS_COLUMNS)):
            per_class_header.setSectionResizeMode(
                column,
                QtWidgets.QHeaderView.Interactive,
            )
        for column, width in enumerate((180, 90, 90, 90, 80)):
            self.per_class_table.setColumnWidth(column, width)
        layout.addWidget(self.per_class_table, stretch=1)
        return group

    def clear(self) -> None:
        """Reset all reader-facing state when no model is selected."""

        self._details = None
        self._model_path = None
        self._metric_views = []
        self._importance_views = []
        self._permutation_view = None
        self._primary_axis = "x"
        self.metric_combo.clear()
        self.importance_combo.clear()
        self.metric_explanation_label.setText("Select a model to evaluate.")
        self.importance_explanation_label.setText(
            "Select a model to inspect feature importance."
        )
        self.metric_table.clearContents()
        self.confusion_table.clear()
        self.confusion_table.setRowCount(0)
        self.confusion_table.setColumnCount(0)
        self.per_class_table.setRowCount(0)
        self.importance_table.setRowCount(0)

    def set_model_details(self, details: ModelDetails) -> None:
        """Populate evaluation views for a newly selected model."""

        same_model = self._model_path == details.summary.path
        preserved_permutation = (
            self._permutation_view if same_model else None
        )
        self._details = details
        self._model_path = details.summary.path
        self._primary_axis = str(
            details.config.get("axis") or "x"
        ).strip().lower()
        self._permutation_view = preserved_permutation
        self._metric_views = self._collect_metric_views(details)
        self.metric_combo.blockSignals(True)
        self.metric_combo.clear()
        for view in self._metric_views:
            self.metric_combo.addItem(view.title)
        self.metric_combo.blockSignals(False)
        if self._metric_views:
            self.metric_combo.setCurrentIndex(0)
            self._render_selected_metric()
        else:
            self.metric_explanation_label.setText(
                "This model bundle contains no stored evaluation metrics."
            )
            self.metric_table.clearContents()
            self.confusion_table.setRowCount(0)
            self.confusion_table.setColumnCount(0)
            self.per_class_table.setRowCount(0)
        self._refresh_importance_views(
            select_last=bool(details.permutation_importances)
        )

    def set_permutation_result(self, result: Mapping[str, Any]) -> None:
        """Add the most recently calculated model-agnostic importance view."""

        rows = tuple(
            row
            for row in result.get("rows") or ()
            if isinstance(row, Mapping)
        )
        if not rows:
            return
        component = str(result.get("analysis_component") or "").strip()
        scorings = [
            str(value)
            for value in result.get("scorings") or ()
        ]
        scoring = scorings[0] if scorings else "selected score"
        title = "Permutation importance"
        if component:
            title += f" · {component.title()} stage"
        self._permutation_view = _ImportanceView(
            title=title,
            explanation=(
                f"Model-agnostic permutation importance using {scoring}. "
                "A larger score drop means the trained model relied more on "
                "that feature. Correlated features can divide importance."
            ),
            rows=rows,
        )
        self._refresh_importance_views(select_last=True)

    @staticmethod
    def _is_metric_mapping(value: Any) -> bool:
        return isinstance(value, Mapping) and any(
            key in value
            for key in (
                "accuracy",
                "balanced_accuracy",
                "macro_f1",
                "confusion_matrix",
            )
        )

    def _collect_metric_views(
        self,
        details: ModelDetails,
    ) -> list[_MetricView]:
        test = details.test_evaluation
        views: list[_MetricView] = []

        def add(
            title: str,
            explanation: str,
            value: Any,
        ) -> None:
            if self._is_metric_mapping(value):
                views.append(
                    _MetricView(
                        title=title,
                        explanation=explanation,
                        metrics=value,
                    )
                )

        sample_pipeline = test.get("sample_pipeline_evaluation")
        sample_metrics = (
            sample_pipeline.get("strict_metrics")
            if isinstance(sample_pipeline, Mapping)
            and sample_pipeline.get("available")
            else None
        )
        final_metrics = next(
            (
                value
                for value in (
                    sample_metrics,
                    test.get("human_verified_decoded_window_metrics"),
                    test.get("decoded_window_metrics"),
                )
                if self._is_metric_mapping(value)
            ),
            None,
        )
        add(
            "Final result · combined labels",
            "Main held-out result after temporal post-processing. This is the "
            "combined quality value to report for the demonstrator.",
            final_metrics,
        )
        add(
            "Before post-processing · combined labels",
            "Direct model output on the same held-out files. Compare it with "
            "the final result only when discussing temporal post-processing.",
            test.get("raw_window_metrics"),
        )

        architecture_comparison = (
            test.get("human_verified_architecture_comparison_metrics")
            or test.get("architecture_comparison_metrics")
        )
        common_combined_metrics = (
            architecture_comparison.get("combined_operational")
            if isinstance(architecture_comparison, Mapping)
            else None
        )
        final_label_ids = (
            tuple(final_metrics.get("label_ids") or ())
            if isinstance(final_metrics, Mapping)
            else ()
        )
        common_label_ids = (
            tuple(common_combined_metrics.get("label_ids") or ())
            if isinstance(common_combined_metrics, Mapping)
            else ()
        )
        if common_label_ids and common_label_ids != final_label_ids:
            add(
                "Architecture comparison · common labels",
                "Flat and hierarchical models projected onto the same "
                "operational classes. Use this view when comparing the two "
                "architectures.",
                common_combined_metrics,
            )

        operational = test.get("operational_track_metrics")
        components = test.get("hierarchical_components")
        engagement_component = (
            components.get("engagement")
            if isinstance(components, Mapping)
            else None
        )
        stability_component = (
            components.get("stability")
            if isinstance(components, Mapping)
            else None
        )
        engagement_metrics = (
            architecture_comparison.get("engagement")
            if isinstance(architecture_comparison, Mapping)
            else None
        )
        if not self._is_metric_mapping(engagement_metrics):
            engagement_metrics = (
                operational.get("engagement")
                if isinstance(operational, Mapping)
                else None
            )
        if not self._is_metric_mapping(engagement_metrics) and isinstance(
            engagement_component,
            Mapping,
        ):
            engagement_metrics = engagement_component.get(
                "decoded_window_metrics"
            )
        stability_metrics = (
            architecture_comparison.get("stability_on_cutting")
            if isinstance(architecture_comparison, Mapping)
            else None
        )
        if not self._is_metric_mapping(stability_metrics):
            stability_metrics = (
                operational.get("stability_on_cutting")
                if isinstance(operational, Mapping)
                else None
            )
        if not self._is_metric_mapping(stability_metrics) and isinstance(
            stability_component,
            Mapping,
        ):
            stability_metrics = stability_component.get(
                "decoded_window_metrics"
            )
        add(
            "Process track · air cut / cutting",
            "Held-out quality of the first classifier: it decides whether the "
            "tool is cutting material.",
            engagement_metrics,
        )
        add(
            "Stability track · during cutting",
            "Held-out quality of the second classifier: it distinguishes the "
            "configured stability classes only while cutting.",
            stability_metrics,
        )

        if not views:
            add(
                "Stored validation summary",
                "Compatibility view for an older bundle without detailed "
                "independent-test evidence.",
                details.validation_metrics,
            )
        return views

    def _refresh_importance_views(self, *, select_last: bool = False) -> None:
        details = self._details
        views: list[_ImportanceView] = []
        if details is not None:
            for stage, rows_value in details.feature_importances.items():
                rows = tuple(
                    row
                    for row in rows_value or ()
                    if isinstance(row, Mapping)
                )
                if not rows:
                    continue
                views.append(
                    _ImportanceView(
                        title=f"Random Forest built-in · {stage}",
                        explanation=(
                            "Mean decrease in impurity (MDI) stored in the "
                            "Random Forest. It is fast, but can favor continuous "
                            "or high-cardinality features; use permutation "
                            "importance for a model-agnostic check."
                        ),
                        rows=rows,
                    )
                )
        if self._permutation_view is not None:
            views.append(self._permutation_view)
        if details is not None:
            for component, rows_value in details.permutation_importances.items():
                rows = tuple(
                    row
                    for row in rows_value or ()
                    if isinstance(row, Mapping)
                )
                if not rows:
                    continue
                title = f"Persisted permutation · {str(component).title()}"
                if any(view.title == title for view in views):
                    continue
                views.append(
                    _ImportanceView(
                        title=title,
                        explanation=(
                            "Automatically calculated after training and loaded "
                            "from the model run record."
                        ),
                        rows=rows,
                    )
                )
        self._importance_views = views
        self.importance_combo.blockSignals(True)
        self.importance_combo.clear()
        for view in views:
            self.importance_combo.addItem(view.title)
        self.importance_combo.blockSignals(False)
        if views:
            self.importance_combo.setCurrentIndex(
                len(views) - 1 if select_last else 0
            )
            self._render_selected_importance()
            return
        self.importance_table.setRowCount(0)
        if details is not None and details.model_type.lower() in {"svm", "svc"}:
            self.importance_explanation_label.setText(
                "SVM has no Random-Forest-style impurity importance. Run "
                "permutation importance in the Permutation Analysis subtab; its result will "
                "appear here."
            )
        else:
            self.importance_explanation_label.setText(
                "No built-in feature importance is stored. Run permutation "
                "importance in the Permutation Analysis subtab."
            )

    def _render_selected_metric(self, *_args) -> None:
        index = self.metric_combo.currentIndex()
        if index < 0 or index >= len(self._metric_views):
            return
        view = self._metric_views[index]
        self.metric_explanation_label.setText(view.explanation)
        metrics = view.metrics
        scored_windows = metrics.get(
            "scored_windows",
            metrics.get("n_eval_windows", metrics.get("windows")),
        )
        if scored_windows is None:
            supports = [
                row.get("support")
                for row in metrics.get("per_class") or ()
                if isinstance(row, Mapping)
            ]
            try:
                scored_windows = sum(int(value) for value in supports)
            except (TypeError, ValueError):
                scored_windows = None
        total_windows = metrics.get("total_windows", scored_windows)
        excluded_windows = metrics.get("excluded_windows")
        if excluded_windows is None and None not in (
            total_windows,
            scored_windows,
        ):
            excluded_windows = int(total_windows) - int(scored_windows)
        values = (
            metrics.get("accuracy"),
            metrics.get("balanced_accuracy"),
            metrics.get("macro_f1"),
            metrics.get("weighted_f1"),
            (
                f"{int(scored_windows):,} / {int(total_windows):,}"
                if scored_windows is not None and total_windows is not None
                else None
            ),
            excluded_windows,
        )
        self.metric_table.clearContents()
        for column, value in enumerate(values):
            item = QtWidgets.QTableWidgetItem()
            if column < 4 and value is not None:
                try:
                    item.setText(f"{float(value):.3f}")
                except (TypeError, ValueError):
                    item.setText("-")
            elif column == 4 and value is not None:
                item.setText(str(value))
            elif column == 5 and value is not None:
                try:
                    item.setData(QtCore.Qt.DisplayRole, int(value))
                except (TypeError, ValueError):
                    item.setText("-")
            else:
                item.setText("-")
            item.setTextAlignment(QtCore.Qt.AlignCenter)
            self.metric_table.setItem(0, column, item)
        self._render_confusion_matrix(view)
        self._render_per_class(view)

    def _class_name(
        self,
        label_id: Any,
        view: _MetricView,
        row: Mapping[str, Any] | None = None,
    ) -> str:
        if row is not None and row.get("label_name") not in (None, ""):
            return str(row["label_name"])
        details = self._details
        if details is None:
            return str(label_id)
        title = view.title.lower()
        preferred_sections: list[str] = []
        if "engagement" in title:
            preferred_sections.append("Engagement stage")
        if "stability" in title:
            preferred_sections.append("Stability stage")
        preferred_sections.append("Output classes")
        preferred_sections.extend(
            str(section)
            for section in details.class_mappings
            if str(section) not in preferred_sections
        )
        for section in preferred_sections:
            mapping = details.class_mappings.get(section)
            if not isinstance(mapping, Mapping):
                continue
            name = mapping.get(str(label_id), mapping.get(label_id))
            if name not in (None, ""):
                return str(name)
        return str(label_id)

    def _render_confusion_matrix(self, view: _MetricView) -> None:
        metrics = view.metrics
        matrix = metrics.get("confusion_matrix")
        label_ids = list(metrics.get("label_ids") or ())
        if not isinstance(matrix, Sequence) or isinstance(matrix, (str, bytes)):
            matrix = []
        matrix_rows = [
            list(row)
            for row in matrix
            if isinstance(row, Sequence)
            and not isinstance(row, (str, bytes))
        ]
        size = len(matrix_rows)
        if not label_ids and size:
            label_ids = list(range(size))
        size = min(size, len(label_ids))
        self.confusion_table.clear()
        self.confusion_table.setRowCount(size)
        self.confusion_table.setColumnCount(size)
        headers = [
            f"{label_id} · {self._class_name(label_id, view)}"
            for label_id in label_ids[:size]
        ]
        self.confusion_table.setVerticalHeaderLabels(headers)
        self.confusion_table.setHorizontalHeaderLabels(headers)
        for row_index in range(size):
            row_values = matrix_rows[row_index][:size]
            row_total = sum(
                int(value)
                for value in row_values
                if isinstance(value, (int, float))
            )
            for column_index in range(size):
                value = (
                    int(row_values[column_index])
                    if column_index < len(row_values)
                    else 0
                )
                share = value / row_total if row_total else 0.0
                item = QtWidgets.QTableWidgetItem(str(value))
                item.setTextAlignment(QtCore.Qt.AlignCenter)
                if row_index == column_index:
                    color = QtGui.QColor("#b9ddb9")
                    color.setAlpha(80 + int(share * 175))
                else:
                    color = QtGui.QColor("#e6a6a6")
                    color.setAlpha(30 + int(share * 180))
                item.setBackground(color)
                item.setToolTip(
                    f"{share:.1%} of actual "
                    f"{self._class_name(label_ids[row_index], view)}"
                )
                self.confusion_table.setItem(
                    row_index,
                    column_index,
                    item,
                )
        confusion_header = self.confusion_table.horizontalHeader()
        for column in range(size):
            confusion_header.setSectionResizeMode(
                column,
                QtWidgets.QHeaderView.ResizeToContents,
            )

    def _render_per_class(self, view: _MetricView) -> None:
        rows = [
            row
            for row in view.metrics.get("per_class") or ()
            if isinstance(row, Mapping)
        ]
        self.per_class_table.setRowCount(len(rows))
        for row_index, row in enumerate(rows):
            label_id = row.get("label_id", row_index)
            values = (
                f"{label_id} · {self._class_name(label_id, view, row)}",
                row.get("precision"),
                row.get("recall"),
                row.get("f1"),
                row.get("support"),
            )
            for column, value in enumerate(values):
                item = QtWidgets.QTableWidgetItem()
                if column in {1, 2, 3}:
                    try:
                        item.setText(f"{float(value):.3f}")
                    except (TypeError, ValueError):
                        item.setText("-")
                elif column == 4:
                    try:
                        item.setData(QtCore.Qt.DisplayRole, int(value))
                    except (TypeError, ValueError):
                        item.setText("-")
                else:
                    item.setText(str(value))
                self.per_class_table.setItem(row_index, column, item)

    def _render_selected_importance(self, *_args) -> None:
        index = self.importance_combo.currentIndex()
        if index < 0 or index >= len(self._importance_views):
            return
        view = self._importance_views[index]
        self.importance_explanation_label.setText(view.explanation)
        sorting = self.importance_table.isSortingEnabled()
        self.importance_table.setSortingEnabled(False)
        self.importance_table.setRowCount(len(view.rows))
        for row_index, row in enumerate(view.rows):
            stored_feature_name = str(row.get("feature", ""))
            values = (
                row.get("rank", row_index + 1),
                get_feature_display_name(
                    stored_feature_name,
                    primary_axis=self._primary_axis,
                ),
                row.get("importance_mean"),
                row.get("importance_std"),
            )
            for column, value in enumerate(values):
                item = QtWidgets.QTableWidgetItem()
                if column == 0:
                    item.setData(QtCore.Qt.DisplayRole, int(value))
                elif column in {2, 3} and value is not None:
                    try:
                        item.setData(QtCore.Qt.DisplayRole, float(value))
                    except (TypeError, ValueError):
                        item.setText("-")
                elif column in {2, 3}:
                    item.setText("-")
                else:
                    item.setText(str(value))
                    if column == 1 and str(value) != stored_feature_name:
                        item.setToolTip(
                            f"Stored feature name: {stored_feature_name}"
                        )
                self.importance_table.setItem(row_index, column, item)
        self.importance_table.setSortingEnabled(sorting)
        if sorting:
            self.importance_table.sortItems(
                2,
                QtCore.Qt.DescendingOrder,
            )


class MlFeatureScatterWidget(QtWidgets.QWidget):
    """Explore persisted evaluation features in a dedicated, standard plot."""

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self._scatter_values: np.ndarray | None = None
        self._scatter_labels: np.ndarray | None = None
        self._scatter_feature_names: tuple[str, ...] = ()
        self._scatter_label_names: dict[int, str] = {}
        self._importance_by_feature: dict[str, float] = {}
        self._primary_axis = "x"
        self._build_ui()
        self.clear()

    def _build_ui(self) -> None:
        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(8)

        intro = QtWidgets.QLabel(
            "Compare two model-input features window by window. The provenance "
            "panel states exactly which dataset and labels supply the points."
        )
        intro.setWordWrap(True)
        intro.setStyleSheet(f"color: {SECONDARY_TEXT_COLOR};")
        root.addWidget(intro)

        provenance_group = QtWidgets.QGroupBox("What this scatter shows")
        provenance_layout = QtWidgets.QFormLayout(provenance_group)
        provenance_layout.setFieldGrowthPolicy(
            QtWidgets.QFormLayout.AllNonFixedFieldsGrow
        )

        def provenance_value(text: str) -> QtWidgets.QLabel:
            label = QtWidgets.QLabel(text)
            label.setWordWrap(True)
            label.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
            return label

        provenance_layout.addRow(
            "Each point",
            provenance_value(
                "One overlapping time window extracted from a source "
                "measurement using this model's window geometry."
            ),
        )
        self.scatter_feature_origin_value = provenance_value(
            "Engineered input-feature values recalculated from the raw "
            "measurement signals with this model's exact feature and window "
            "configuration. Values are shown before model normalization and "
            "are not ML output probabilities."
        )
        provenance_layout.addRow(
            "X / Y values",
            self.scatter_feature_origin_value,
        )
        self.scatter_color_origin_value = provenance_value(
            "The saved annotation/reference label assigned to that window. "
            "It may be manual/imported or an automatic proposal according to "
            "its saved provenance; it is not the selected model's prediction."
        )
        provenance_layout.addRow(
            "Point color",
            self.scatter_color_origin_value,
        )
        self.scatter_scope_value = provenance_value(
            "Select a model to identify the analysis scope."
        )
        provenance_layout.addRow("Dataset scope", self.scatter_scope_value)
        self.scatter_label_origin_value = provenance_value(
            "Label provenance is not available."
        )
        provenance_layout.addRow(
            "Manual vs. auto",
            self.scatter_label_origin_value,
        )
        self.scatter_files_value = provenance_value(
            "Source files are not available."
        )
        provenance_layout.addRow("Source files", self.scatter_files_value)
        self.scatter_files_edit = QtWidgets.QPlainTextEdit()
        self.scatter_files_edit.setReadOnly(True)
        self.scatter_files_edit.setMaximumHeight(92)
        self.scatter_files_edit.setPlaceholderText(
            "The source-measurement files represented by the points appear here."
        )
        provenance_layout.addRow("File list", self.scatter_files_edit)
        root.addWidget(provenance_group)

        controls = QtWidgets.QHBoxLayout()
        controls.addWidget(QtWidgets.QLabel("Feature 1"))
        self.scatter_x_combo = QtWidgets.QComboBox()
        controls.addWidget(self.scatter_x_combo, stretch=1)
        controls.addWidget(QtWidgets.QLabel("Feature 2"))
        self.scatter_y_combo = QtWidgets.QComboBox()
        controls.addWidget(self.scatter_y_combo, stretch=1)
        root.addLayout(controls)

        self.scatter_status_label = QtWidgets.QLabel(
            "A persisted permutation-analysis dataset is required."
        )
        self.scatter_status_label.setWordWrap(True)
        self.scatter_status_label.setStyleSheet(
            f"color: {SECONDARY_TEXT_COLOR};"
        )
        root.addWidget(self.scatter_status_label)

        self.scatter_plot = TrackingPlotWidget()
        self.scatter_plot.setObjectName("mlFeatureScatterPlot")
        self.scatter_plot.set_export_name_hint("ML Feature Scatter")
        self.scatter_plot.set_legend_config_key(
            "ml_feature_scatter",
            default=True,
        )
        self.scatter_plot.set_reset_view_handler(self._reset_plot_view)
        self.scatter_plot.setMinimumHeight(300)
        root.addWidget(self.scatter_plot, stretch=1)

        self.scatter_x_combo.currentIndexChanged.connect(
            self._render_scatter
        )
        self.scatter_y_combo.currentIndexChanged.connect(
            self._render_scatter
        )

    def clear(self) -> None:
        """Clear model-specific data while retaining standard plot controls."""

        self._scatter_values = None
        self._scatter_labels = None
        self._scatter_feature_names = ()
        self._scatter_label_names = {}
        self._importance_by_feature = {}
        self._primary_axis = "x"
        self.scatter_x_combo.clear()
        self.scatter_y_combo.clear()
        self.scatter_plot.clear_plot()
        self.scatter_plot.setLabel("bottom", "Feature 1")
        self.scatter_plot.setLabel("left", "Feature 2")
        self.scatter_status_label.setText(
            "A persisted permutation-analysis dataset is required."
        )
        self.scatter_scope_value.setText(
            "Select a model to identify the analysis scope."
        )
        self.scatter_label_origin_value.setText(
            "Label provenance is not available."
        )
        self.scatter_files_value.setText(
            "Source files are not available."
        )
        self.scatter_files_edit.clear()

    def set_model_details(self, details: ModelDetails) -> None:
        """Choose a deterministic stored importance ranking for the menus."""

        self._primary_axis = str(
            details.config.get("axis") or "x"
        ).strip().lower()
        rows: list[Mapping[str, Any]] = []
        for component_rows in details.permutation_importances.values():
            rows.extend(
                row
                for row in component_rows or ()
                if isinstance(row, Mapping)
            )
        if not rows:
            for stage_rows in details.feature_importances.values():
                rows.extend(
                    row
                    for row in stage_rows or ()
                    if isinstance(row, Mapping)
                )
        self.set_importance_rows(rows)

    def set_importance_rows(self, rows: Sequence[Mapping[str, Any]]) -> None:
        """Update feature ordering from descending mean importance."""

        importance: dict[str, float] = {}
        for row in rows:
            feature = str(row.get("feature") or "").strip()
            if not feature:
                continue
            try:
                value = float(row.get("importance_mean"))
            except (TypeError, ValueError):
                value = float("-inf")
            importance[feature] = max(
                value,
                importance.get(feature, float("-inf")),
            )
        self._importance_by_feature = importance
        self._populate_scatter_feature_combos()

    def set_permutation_result(self, result: Mapping[str, Any]) -> None:
        """Prefer the latest permutation ranking when one is calculated."""

        rows = [
            row
            for row in result.get("rows") or ()
            if isinstance(row, Mapping)
        ]
        if rows:
            self.set_importance_rows(rows)

    def set_feature_scatter_data(self, payload: Mapping[str, Any]) -> None:
        """Render a bounded sample from the persisted evaluation feature set."""

        if not bool(payload.get("available")):
            self._scatter_values = None
            self._scatter_labels = None
            self._scatter_feature_names = ()
            self.scatter_x_combo.clear()
            self.scatter_y_combo.clear()
            self.scatter_plot.clear_plot()
            self.scatter_status_label.setText(
                "Feature scatter unavailable: "
                + str(payload.get("reason") or "no persisted analysis data")
            )
            self.scatter_scope_value.setText(
                "No persisted analysis dataset is available for this model."
            )
            self.scatter_label_origin_value.setText(
                "Cannot determine label origin without an analysis artifact."
            )
            self.scatter_files_value.setText("No source files available.")
            self.scatter_files_edit.clear()
            return
        values = np.asarray(payload.get("values"), dtype=float)
        labels = np.asarray(payload.get("labels"), dtype=int)
        names = tuple(str(value) for value in payload.get("feature_names") or ())
        if (
            values.ndim != 2
            or labels.ndim != 1
            or values.shape[0] != labels.size
            or values.shape[1] != len(names)
        ):
            self.set_feature_scatter_data(
                {
                    "available": False,
                    "reason": "invalid scatter data shape",
                }
            )
            return
        self._scatter_values = values
        self._scatter_labels = labels
        self._scatter_feature_names = names
        self._scatter_label_names = {
            int(key): str(value)
            for key, value in dict(payload.get("label_names") or {}).items()
        }
        self.scatter_status_label.setText(
            f"{labels.size:,} displayed window points · "
            f"{payload.get('component') or 'classifier'} stage. "
            "Right-click the plot to reset the view, control the legend, or export."
        )
        self._render_provenance(payload)
        self._populate_scatter_feature_combos()

    def _render_provenance(self, payload: Mapping[str, Any]) -> None:
        """Explain dataset scope, label origin, and represented files."""

        points = int(
            payload.get("points")
            or (
                self._scatter_labels.size
                if self._scatter_labels is not None
                else 0
            )
        )
        total_windows = int(
            payload.get("total_evaluation_windows") or points
        )
        total_files = int(payload.get("total_evaluation_files") or 0)
        scope = str(payload.get("dataset_scope") or "")
        evaluation_mode = str(payload.get("evaluation_mode") or "")
        split_mode = str(payload.get("split_mode") or "not recorded")
        if scope == "permutation_importance_evaluation_subset":
            mode_text = {
                "test": "stored independent test subset",
                "validation": "reconstructed validation subset",
                "full": "full analysis dataset",
            }.get(evaluation_mode, "recorded evaluation subset")
            self.scatter_scope_value.setText(
                f"Persisted {mode_text} used for permutation importance: "
                f"{total_windows:,} windows across {total_files:,} source "
                f"files (split mode: {split_mode}). The plot shows a "
                f"deterministic, class-stratified sample of {points:,} points."
            )
        else:
            self.scatter_scope_value.setText(
                f"Legacy reconstructed analysis cache: {total_windows:,} "
                f"windows. It is not recorded whether this older artifact is "
                "the held-out validation split; retrain or rerun permutation "
                "analysis to create explicit split provenance."
            )

        origin = payload.get("label_origin")
        if isinstance(origin, Mapping):
            total = int(origin.get("windows") or total_windows)
            human = int(origin.get("human_verified_windows") or 0)
            manual = int(origin.get("manual_or_imported_windows") or 0)
            reviewed_auto = int(origin.get("reviewed_auto_windows") or 0)
            other_human = int(
                origin.get("other_human_verified_windows") or 0
            )
            unreviewed_auto = int(
                origin.get("unreviewed_auto_windows") or 0
            )
            unknown = int(origin.get("unknown_windows") or 0)
            displayed_origin = payload.get("displayed_label_origin")
            displayed_suffix = ""
            if isinstance(displayed_origin, Mapping) and points < total:
                displayed_human = int(
                    displayed_origin.get("human_verified_windows") or 0
                )
                displayed_auto = int(
                    displayed_origin.get("unreviewed_auto_windows") or 0
                )
                displayed_unknown = int(
                    displayed_origin.get("unknown_windows") or 0
                )
                displayed_suffix = (
                    f" In the {points:,} displayed points: "
                    f"{displayed_human:,} human-verified, "
                    f"{displayed_auto:,} unreviewed automatic, and "
                    f"{displayed_unknown:,} unknown."
                )
            other_human_text = (
                f"; {other_human:,} verified with an unspecified source"
                if other_human
                else ""
            )
            self.scatter_label_origin_value.setText(
                f"Colors use saved annotation labels. Of {total:,} evaluation "
                f"windows: {human:,} are human-verified "
                f"({manual:,} manual/imported; {reviewed_auto:,} reviewed "
                f"automatic{other_human_text}), "
                f"{unreviewed_auto:,} are unreviewed automatic, "
                f"and {unknown:,} have unknown provenance."
                + displayed_suffix
            )
        else:
            self.scatter_label_origin_value.setText(
                "Colors use saved annotation labels, not ML predictions. This "
                "older artifact did not retain per-window manual/automatic "
                "provenance."
            )

        displayed_files = {
            str(value)
            for value in payload.get("displayed_files") or ()
        }
        all_files = [
            str(value)
            for value in payload.get("all_evaluation_files") or ()
        ]
        self.scatter_files_value.setText(
            f"{len(displayed_files):,} files contribute displayed points; "
            f"{len(all_files):,} files belong to the complete evaluation scope."
        )
        self.scatter_files_edit.setPlainText(
            "\n".join(
                f"{'Shown' if path in displayed_files else 'Evaluation'} · {path}"
                for path in all_files
            )
        )

    def _ordered_feature_names(self) -> list[str]:
        return sorted(
            self._scatter_feature_names,
            key=lambda name: (
                -self._importance_by_feature.get(name, float("-inf")),
                name.casefold(),
            ),
        )

    def _populate_scatter_feature_combos(self) -> None:
        if not self._scatter_feature_names:
            return
        ordered_names = self._ordered_feature_names()
        previous_x = self.scatter_x_combo.currentData()
        previous_y = self.scatter_y_combo.currentData()
        for combo in (self.scatter_x_combo, self.scatter_y_combo):
            blocker = QtCore.QSignalBlocker(combo)
            combo.clear()
            for name in ordered_names:
                combo.addItem(
                    get_feature_display_name(
                        name,
                        primary_axis=self._primary_axis,
                    ),
                    name,
                )
            del blocker
        x_index = self.scatter_x_combo.findData(previous_x)
        y_index = self.scatter_y_combo.findData(previous_y)
        self.scatter_x_combo.setCurrentIndex(max(0, x_index))
        self.scatter_y_combo.setCurrentIndex(
            max(
                0,
                y_index
                if y_index >= 0
                else min(1, len(ordered_names) - 1),
            )
        )
        self._render_scatter()

    @staticmethod
    def _finite_range(values: np.ndarray) -> tuple[float, float]:
        finite = np.asarray(values, dtype=float)
        finite = finite[np.isfinite(finite)]
        if finite.size == 0:
            return (-1.0, 1.0)
        lower = float(np.min(finite))
        upper = float(np.max(finite))
        if lower == upper:
            margin = max(0.5, abs(lower) * 0.05)
        else:
            margin = (upper - lower) * 0.05
        return lower - margin, upper + margin

    def _reset_plot_view(self) -> None:
        values = self._scatter_values
        if values is None or values.size == 0:
            self.scatter_plot.setXRange(-1.0, 1.0, padding=0.0)
            self.scatter_plot.setYRange(-1.0, 1.0, padding=0.0)
            return
        x_name = str(self.scatter_x_combo.currentData() or "")
        y_name = str(self.scatter_y_combo.currentData() or "")
        if (
            x_name not in self._scatter_feature_names
            or y_name not in self._scatter_feature_names
        ):
            return
        x_index = self._scatter_feature_names.index(x_name)
        y_index = self._scatter_feature_names.index(y_name)
        x_min, x_max = self._finite_range(values[:, x_index])
        y_min, y_max = self._finite_range(values[:, y_index])
        self.scatter_plot.setXRange(x_min, x_max, padding=0.0)
        self.scatter_plot.setYRange(y_min, y_max, padding=0.0)

    def _render_scatter(self, *_args) -> None:
        values = self._scatter_values
        labels = self._scatter_labels
        if values is None or labels is None or values.size == 0:
            return
        x_name = str(self.scatter_x_combo.currentData() or "")
        y_name = str(self.scatter_y_combo.currentData() or "")
        if (
            x_name not in self._scatter_feature_names
            or y_name not in self._scatter_feature_names
        ):
            return
        x_index = self._scatter_feature_names.index(x_name)
        y_index = self._scatter_feature_names.index(y_name)
        x_display = get_feature_display_name(
            x_name,
            primary_axis=self._primary_axis,
        )
        y_display = get_feature_display_name(
            y_name,
            primary_axis=self._primary_axis,
        )
        self.scatter_plot.clear_plot()
        legend_entries: list[dict[str, Any]] = []
        for label_id in sorted(set(labels.tolist())):
            mask = labels == int(label_id)
            color, fallback_name = LABEL_COLOR_MAP.get(
                int(label_id),
                ("#555555", f"Class {label_id}"),
            )
            label_name = self._scatter_label_names.get(
                int(label_id),
                fallback_name,
            )
            item = self.scatter_plot.plot(
                values[mask, x_index],
                values[mask, y_index],
                pen=None,
                symbol="o",
                symbolSize=5,
                symbolBrush=pg.mkBrush(color + "88"),
                symbolPen=None,
                # The class travels with the points: the legend of this widget
                # is a panel of its own, so a figure export would otherwise find
                # two nameless clouds where the plot shows two classes.
                name=label_name,
            )
            legend_entries.append(
                {
                    "label": label_name,
                    "color": color,
                    "swatch_text": "●",
                    "state_key": f"class:{int(label_id)}",
                    "callback": item.setVisible,
                }
            )
        self.scatter_plot.set_overlay_legend(legend_entries)
        self.scatter_plot.setLabel("bottom", x_display)
        self.scatter_plot.setLabel("left", y_display)
        self.scatter_plot.set_coordinate_formatter(
            lambda x, y: f"{x_display}={x:.5g}, {y_display}={y:.5g}"
        )
        self._reset_plot_view()


__all__ = ["MlEvaluationWidget", "MlFeatureScatterWidget"]
