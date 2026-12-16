# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Offscreen tests for the Developer-only ML page."""

from __future__ import annotations

import json
import os
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

PROJECT_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from PySide6 import QtCore, QtGui, QtTest, QtWidgets

from labeling_tool.services.ml_workbench_service import (
    ModelDetails,
    ModelSummary,
    TrainingDataAudit,
    TrainingWindowGeometryAudit,
    UnresolvedSampleRateGroup,
    build_training_sample_rate_resolution,
)
from labeling_tool.ml.feature_catalog import PRELABEL_FEATURE_NAMES
from labeling_tool.ui.pages import ml_page
from labeling_tool.ui.pages.ml_page import MlPage


def _app() -> QtWidgets.QApplication:
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _wait_until(predicate, *, timeout_ms: int = 3_000) -> None:
    """Process queued worker signals until ``predicate`` succeeds."""

    elapsed = 0
    while not predicate() and elapsed < timeout_ms:
        _app().processEvents()
        QtTest.QTest.qWait(10)
        elapsed += 10
    assert predicate()


def _select_training_machine(page: MlPage, slug: str) -> None:
    page.machine_scope_combo.setCurrentIndex(
        page.machine_scope_combo.findData("selected")
    )
    item = QtWidgets.QListWidgetItem(slug)
    item.setData(QtCore.Qt.UserRole, slug)
    item.setFlags(item.flags() | QtCore.Qt.ItemIsUserCheckable)
    item.setCheckState(QtCore.Qt.Checked)
    page.machine_selection_list.addItem(item)


def _select_training_labeler(page: MlPage, labeler_id: str) -> None:
    page.labeler_scope_combo.setCurrentIndex(
        page.labeler_scope_combo.findData("selected")
    )
    for index in range(page.labeler_selection_list.count()):
        item = page.labeler_selection_list.item(index)
        item.setCheckState(
            QtCore.Qt.Checked
            if item.data(QtCore.Qt.UserRole) == labeler_id
            else QtCore.Qt.Unchecked
        )


def test_training_sample_rate_dialog_requires_review_and_returns_provenance() -> None:
    _app()
    group = UnresolvedSampleRateGroup(
        machine_slug="example_mill_one",
        machine_name="Example Mill One",
        selected_label_sets=5,
        unique_measurements=4,
        label_files=("one.json", "two.json"),
        suggested_sample_rate_hz=5_120.0,
        suggestion_source="measurement_metadata_default",
    )
    dialog = ml_page.TrainingSampleRateDialog((group,))

    assert not dialog.confirm_button.isEnabled()
    with pytest.raises(ValueError, match="not been explicitly confirmed"):
        dialog.confirmed_resolutions()

    sample_rate_spin = dialog.findChild(
        QtWidgets.QDoubleSpinBox,
        "sampleRateSpin_example_mill_one",
    )
    persistence_combo = dialog.findChild(
        QtWidgets.QComboBox,
        "sampleRatePersistence_example_mill_one",
    )
    assert sample_rate_spin is not None
    assert persistence_combo is not None
    sample_rate_spin.setValue(5_000.0)
    persistence_combo.setCurrentIndex(
        persistence_combo.findData("machine_default")
    )
    dialog.confirmation_checkbox.setChecked(True)

    resolutions = dialog.confirmed_resolutions()

    assert dialog.confirm_button.isEnabled()
    assert resolutions[0].sample_rate_hz == 5_000.0
    assert resolutions[0].persistence == "machine_default"
    assert resolutions[0].source == "training_confirmed_machine_default"
    assert resolutions[0].suggested_sample_rate_hz == 5_120.0
    dialog.close()


def test_training_ui_shows_the_fixed_feature_schema() -> None:
    _app()
    page = MlPage()
    iterator = QtWidgets.QTreeWidgetItemIterator(page.feature_tree)
    items = {}
    while iterator.value() is not None:
        item = iterator.value()
        name = item.data(0, QtCore.Qt.UserRole)
        if name is not None:
            items[name] = item
        iterator += 1
    assert set(items) == set(PRELABEL_FEATURE_NAMES)
    assert items["rms"].text(0) == "acc_x_rms"
    assert all(not item.flags() & QtCore.Qt.ItemIsUserCheckable for item in items.values())
    page.close()


def _summary(
    path: Path,
    *,
    trusted: bool,
    active: bool,
    compatible: bool = True,
    machine_scope: str = "global",
    active_scopes: tuple[str, ...] = (),
) -> ModelSummary:
    status = (
        "Incompatible"
        if not compatible
        else "Active"
        if active
        else "Approved"
        if trusted
        else "Not approved"
    )
    return ModelSummary(
        name=path.name,
        path=str(path),
        created_text="2026-07-23 12:00:00",
        created_ts=1.0,
        target_mode="stability_only",
        feature_count=1,
        feature_schema_version=9,
        trusted=trusted,
        active=active,
        compatible=compatible,
        status=status,
        machine_scope=machine_scope,
        active_scopes=active_scopes,
    )


def _details(
    summary: ModelSummary,
    *,
    model_type: str = "rf_only",
) -> ModelDetails:
    metrics = {
        "accuracy": 0.8,
        "balanced_accuracy": 0.75,
        "macro_f1": 0.74,
        "weighted_f1": 0.79,
        "label_ids": [0, 1, 2],
        "confusion_matrix": [
            [8, 1, 1],
            [1, 7, 2],
            [0, 1, 9],
        ],
        "per_class": [
            {
                "label_id": 0,
                "label_name": "Chatter",
                "precision": 0.8,
                "recall": 0.8,
                "f1": 0.8,
                "support": 10,
            },
            {
                "label_id": 1,
                "label_name": "Stable",
                "precision": 0.78,
                "recall": 0.7,
                "f1": 0.74,
                "support": 10,
            },
            {
                "label_id": 2,
                "label_name": "Stability Transition",
                "precision": 0.75,
                "recall": 0.9,
                "f1": 0.82,
                "support": 10,
            },
        ],
    }
    return ModelDetails(
        summary=summary,
        model_type=model_type,
        trained_label_ids=(0, 1, 2),
        feature_names=("rms",),
        runtime_versions={"python": "3.13"},
        validation_metrics=metrics,
        test_evaluation={
            "decoded_window_metrics": metrics,
            "raw_window_metrics": metrics,
            "per_file": [
                {"source_file": f"file-{index}.mat"}
                for index in range(40)
            ],
        },
        dataset={
            "matched_files": 4,
            "machines": ["Machine A"],
            "records": [{"source_file": "file.mat"}],
        },
        split_manifest={
            "test": {
                "windows": 30,
                "files": ["file.mat"],
                "class_counts": {"0": 10, "1": 10, "2": 10},
            }
        },
        config={},
        rf_training={},
        class_mappings={
            "Output classes": {
                "0": "Chatter",
                "1": "Stable",
                "2": "Stability Transition",
            }
        },
        feature_importances={
            "Classifier": (
                {
                    "rank": 1,
                    "feature": "rms",
                    "importance_mean": 1.0,
                    "importance_std": None,
                },
            )
        },
    )


def test_model_list_renders_status_and_activation_state(
    tmp_path: Path,
    monkeypatch,
) -> None:
    _app()
    approved = _summary(
        tmp_path / "approved.pkl",
        trusted=True,
        active=False,
    )
    monkeypatch.setattr(ml_page, "list_models", lambda: [approved])
    monkeypatch.setattr(
        ml_page,
        "read_model_details",
        lambda _path: _details(approved),
    )
    page = MlPage()

    page.refresh_models(force=True)
    _wait_until(lambda: page.overview_tree.topLevelItemCount() > 0)

    assert page.model_table.rowCount() == 1
    assert page.model_table.item(0, 3).text() == "global"
    assert page.model_table.item(0, 4).text() == "v9"
    assert page.model_table.item(0, 6).text() == "Approved"
    assert page.activate_button.isEnabled()
    assert not page.approve_button.isEnabled()
    assert "Primary evaluation" in [
        page.overview_tree.topLevelItem(index).text(0)
        for index in range(page.overview_tree.topLevelItemCount())
    ]
    assert page.detail_tabs.tabText(1) == "Evaluation"
    assert page.detail_tabs.tabText(2) == "Training"
    assert page.evaluation_tabs.count() == 4
    assert [
        page.evaluation_tabs.tabText(index)
        for index in range(page.evaluation_tabs.count())
    ] == [
        "Quality",
        "Feature Scatter",
        "Permutation Analysis",
        "Probabilities over time",
    ]
    page.close()


def test_overview_boundary_refinement_override_is_independent_of_decoding(
    tmp_path: Path,
) -> None:
    _app()
    summary = _summary(
        tmp_path / "model.pkl",
        trusted=True,
        active=False,
    )
    details = replace(
        _details(summary),
        config={
            "seq_decode_enabled": True,
            "seq_decode_mode": "viterbi",
            "seq_proba_smooth_windows": 3,
            "seq_min_run_windows": 2,
            "seq_boundary_snap": False,
        },
    )
    page = MlPage()
    page._populate_postproc_override(details)

    assert not page.postproc_boundary_refinement_check.isChecked()
    page.postproc_boundary_refinement_check.setChecked(True)
    page.postproc_decode_combo.setCurrentIndex(
        page.postproc_decode_combo.findData("off")
    )

    override = page._current_postproc_override()
    assert override["seq_decode_enabled"] is False
    assert override["seq_boundary_snap"] is True
    assert not page.postproc_smooth_spin.isEnabled()
    assert not page.postproc_minrun_spin.isEnabled()
    assert page.postproc_boundary_refinement_check.isEnabled()

    page._apply_postproc_override()
    sidecar = json.loads(
        Path(str(summary.path) + ".postproc.json").read_text(
            encoding="utf-8"
        )
    )
    assert sidecar["override"]["seq_boundary_snap"] is True
    page.close()


def test_overview_expands_long_structures_and_evaluation_uses_class_names(
    tmp_path: Path,
    monkeypatch,
) -> None:
    _app()
    approved = _summary(
        tmp_path / "approved.pkl",
        trusted=True,
        active=False,
    )
    monkeypatch.setattr(ml_page, "list_models", lambda: [approved])
    monkeypatch.setattr(
        ml_page,
        "read_model_details",
        lambda _path: _details(approved),
    )
    page = MlPage()
    page.refresh_models(force=True)
    _wait_until(lambda: page.overview_tree.topLevelItemCount() > 0)

    technical = next(
        page.overview_tree.topLevelItem(index)
        for index in range(page.overview_tree.topLevelItemCount())
        if page.overview_tree.topLevelItem(index).text(0)
        == "Technical details"
    )
    page._materialize_overview_item(technical)
    test_evaluation = next(
        technical.child(index)
        for index in range(technical.childCount())
        if technical.child(index).text(0) == "Complete test evaluation"
    )
    page._materialize_overview_item(test_evaluation)
    per_file = next(
        test_evaluation.child(index)
        for index in range(test_evaluation.childCount())
        if test_evaluation.child(index).text(0) == "per_file"
    )

    assert per_file.text(1) == "40 items"
    page._materialize_overview_item(per_file)
    assert per_file.childCount() == 40
    assert per_file.child(0).text(0) == "[0]"
    assert page.evaluation_widget.confusion_table.rowCount() == 3
    assert (
        page.evaluation_widget.confusion_table.verticalHeaderItem(0).text()
        == "0 · Chatter"
    )
    assert page.evaluation_widget.importance_table.rowCount() == 1
    assert (
        page.evaluation_widget.importance_table.item(0, 1).text()
        == "acc_x_rms"
    )
    page.close()


def test_metric_view_dropdown_keeps_only_four_distinct_reader_views(
    tmp_path: Path,
) -> None:
    _app()
    page = MlPage()
    summary = _summary(
        tmp_path / "model.pkl",
        trusted=False,
        active=False,
    )
    details = _details(summary)
    metrics = details.test_evaluation["decoded_window_metrics"]
    test_evaluation = {
        **details.test_evaluation,
        "sample_pipeline_evaluation": {
            "available": True,
            "strict_metrics": metrics,
        },
        "human_verified_decoded_window_metrics": metrics,
        "operational_track_metrics": {
            "engagement": metrics,
            "stability_on_cutting": metrics,
        },
        "hierarchical_components": {
            "engagement": {
                "decoded_window_metrics": metrics,
                "raw_window_metrics": metrics,
            },
            "stability": {
                "decoded_window_metrics": metrics,
                "raw_window_metrics": metrics,
            },
        },
        "per_operating_condition": [
            {
                "operating_condition_group": f"condition-{index}",
                "metrics": metrics,
            }
            for index in range(20)
        ],
    }

    page.evaluation_widget.set_model_details(
        replace(details, test_evaluation=test_evaluation)
    )

    assert page.evaluation_widget.metric_combo.count() == 4
    assert [
        page.evaluation_widget.metric_combo.itemText(index)
        for index in range(page.evaluation_widget.metric_combo.count())
    ] == [
        "Final result · combined labels",
        "Before post-processing · combined labels",
        "Process track · air cut / cutting",
        "Stability track · during cutting",
    ]
    page.close()


def test_flat_model_exposes_architecture_neutral_comparison_views(
    tmp_path: Path,
) -> None:
    _app()
    page = MlPage()
    summary = replace(
        _summary(
            tmp_path / "flat-model.pkl",
            trusted=False,
            active=False,
        ),
        target_mode="legacy_multiclass",
    )
    details = _details(summary)
    native_metrics = details.test_evaluation["decoded_window_metrics"]
    common_metrics = {
        **native_metrics,
        "label_ids": [0, 1, 2, 3],
        "macro_f1": 0.71,
    }
    engagement_metrics = {
        **native_metrics,
        "label_ids": [0, 1],
        "macro_f1": 0.99,
    }
    stability_metrics = {
        **native_metrics,
        "macro_f1": 0.82,
    }
    test_evaluation = {
        **details.test_evaluation,
        "architecture_comparison_metrics": {
            "combined_operational": common_metrics,
            "engagement": engagement_metrics,
            "stability_on_cutting": stability_metrics,
        },
    }

    page.evaluation_widget.set_model_details(
        replace(details, test_evaluation=test_evaluation)
    )

    labels = [
        page.evaluation_widget.metric_combo.itemText(index)
        for index in range(page.evaluation_widget.metric_combo.count())
    ]
    assert labels == [
        "Final result · combined labels",
        "Before post-processing · combined labels",
        "Architecture comparison · common labels",
        "Process track · air cut / cutting",
        "Stability track · during cutting",
    ]
    assert page.evaluation_widget._metric_views[2].metrics["macro_f1"] == 0.71
    assert page.evaluation_widget._metric_views[3].metrics["macro_f1"] == 0.99
    assert page.evaluation_widget._metric_views[4].metrics["macro_f1"] == 0.82
    page.close()


def test_persisted_importance_orders_interactive_feature_scatter(
    tmp_path: Path,
) -> None:
    _app()
    page = MlPage()
    summary = _summary(
        tmp_path / "model.pkl",
        trusted=False,
        active=False,
    )
    details = replace(
        _details(summary),
        feature_names=("rms", "crest"),
        permutation_importances={
            "stability": (
                {
                    "feature": "crest",
                    "importance_mean": 0.5,
                    "importance_std": 0.1,
                },
                {
                    "feature": "rms",
                    "importance_mean": 0.2,
                    "importance_std": 0.05,
                },
            )
        },
    )

    page.feature_scatter_widget.set_model_details(details)
    page.feature_scatter_widget.set_feature_scatter_data(
        {
            "available": True,
            "component": "stability",
            "feature_names": ("rms", "crest"),
            "values": np.asarray([[1.0, 2.0], [2.0, 1.0]]),
            "labels": np.asarray([0, 1]),
            "label_names": {0: "Chatter", 1: "Stable"},
            "dataset_scope": "permutation_importance_evaluation_subset",
            "evaluation_mode": "validation",
            "split_mode": "operating_condition",
            "total_evaluation_windows": 20,
            "total_evaluation_files": 2,
            "displayed_files": (
                "Project/Example Station/a.mat",
                "Project/Example Station/b.mat",
            ),
            "all_evaluation_files": (
                "Project/Example Station/a.mat",
                "Project/Example Station/b.mat",
            ),
            "label_origin": {
                "windows": 20,
                "human_verified_windows": 18,
                "manual_or_imported_windows": 16,
                "reviewed_auto_windows": 2,
                "unreviewed_auto_windows": 2,
                "unknown_windows": 0,
            },
            "displayed_label_origin": {
                "windows": 2,
                "human_verified_windows": 1,
                "manual_or_imported_windows": 1,
                "reviewed_auto_windows": 0,
                "unreviewed_auto_windows": 1,
                "unknown_windows": 0,
            },
        }
    )

    assert page.feature_scatter_widget.scatter_x_combo.itemData(0) == "crest"
    assert page.feature_scatter_widget.scatter_y_combo.count() == 2
    assert (
        page.feature_scatter_widget.scatter_plot.backgroundBrush().color()
        == QtGui.QColor("white")
    )
    x_range, y_range = (
        page.feature_scatter_widget.scatter_plot.viewRange()
    )
    assert x_range[0] < 1.0
    assert x_range[1] > 2.0
    assert y_range[0] < 1.0
    assert y_range[1] > 2.0
    assert "saved annotation labels" in (
        page.feature_scatter_widget.scatter_label_origin_value.text()
    )
    assert "not the selected model's prediction" in (
        page.feature_scatter_widget.scatter_color_origin_value.text()
    )
    assert "In the 2 displayed points" in (
        page.feature_scatter_widget.scatter_label_origin_value.text()
    )
    assert "validation subset" in (
        page.feature_scatter_widget.scatter_scope_value.text()
    )
    assert "operating_condition" in (
        page.feature_scatter_widget.scatter_scope_value.text()
    )
    assert "Project/Example Station/a.mat" in (
        page.feature_scatter_widget.scatter_files_edit.toPlainText()
    )
    page.close()


def test_feature_importance_tables_sort_highest_mean_first(
    tmp_path: Path,
) -> None:
    _app()
    page = MlPage()
    summary = _summary(
        tmp_path / "model.pkl",
        trusted=False,
        active=False,
    )
    details = replace(
        _details(summary),
        feature_importances={
            "Classifier": (
                {
                    "rank": 2,
                    "feature": "low_importance",
                    "importance_mean": 0.1,
                    "importance_std": None,
                },
                {
                    "rank": 1,
                    "feature": "high_importance",
                    "importance_mean": 0.8,
                    "importance_std": None,
                },
            )
        },
    )

    page.evaluation_widget.set_model_details(details)
    assert (
        page.evaluation_widget.importance_table.item(0, 1).text()
        == "high_importance"
    )
    assert (
        page.evaluation_widget.importance_table.horizontalHeader()
        .sortIndicatorOrder()
        == QtCore.Qt.DescendingOrder
    )

    page._render_analysis_result(
        {
            "model_path": str(tmp_path / "model.pkl"),
            "rows": (
                {
                    "feature": "low_permutation",
                    "importance_mean": 0.05,
                    "importance_std": 0.01,
                },
                {
                    "feature": "high_permutation",
                    "importance_mean": 0.6,
                    "importance_std": 0.02,
                },
            ),
        }
    )

    assert page.analysis_table.item(0, 1).text() == "high_permutation"
    assert (
        page.analysis_table.horizontalHeader().sortIndicatorOrder()
        == QtCore.Qt.DescendingOrder
    )
    page.close()


def test_open_measurement_probability_plot_and_model_mismatch(
    tmp_path: Path,
    monkeypatch,
) -> None:
    _app()
    page = MlPage()
    page._resolved_model_path = str(tmp_path / "new-model.pkl")
    signal = np.zeros(100, dtype=float)
    page.set_context(
        document=SimpleNamespace(
            signal_x=signal,
            fs=100.0,
            rpm=3_500.0,
            metadata={"machine": "Example Mill One"},
            dirty=False,
            total_duration_s=1.0,
            auto_label_proba=np.tile([[0.2, 0.8]], (100, 1)),
            auto_label_proba_classes=np.asarray([0, 1]),
            auto_model_id="old-model.pkl:hash",
            current_label_origin={
                "display_name": "Saved Labels",
                "loaded_from_saved_labels": True,
                "auto_model_id": "old-model.pkl:hash",
                "algorithm": "rf_only",
                "postprocessing": {
                    "source": "model_sidecar_override",
                    "seq_decode_enabled": True,
                    "seq_decode_mode": "viterbi",
                    "seq_proba_smooth_windows": 3,
                    "seq_min_run_windows": 2,
                    "seq_use_strict_rules": True,
                    "seq_boundary_snap": False,
                    "paint_alignment": "center",
                },
                "runtime_performance": {
                    "available": True,
                    "wall_clock_seconds": 0.5,
                    "signal_duration_seconds": 1.0,
                    "realtime_factor": 2.0,
                    "status": "faster_than_realtime",
                    "feature_cache_hit": False,
                },
            },
        ),
        data_dir=str(tmp_path),
        labels_dir=str(tmp_path),
    )

    assert "different model" in page.proposal_mismatch_label.text()
    assert "rf_only" in page.current_proposal_label.text()
    assert "seq_decode_mode=viterbi" in page.current_proposal_label.text()
    assert "real-time factor 2.00" in page.current_proposal_label.text()
    assert "features calculated" in page.current_proposal_label.text()
    assert "when the ML page is opened" in (
        page.probability_status_label.text()
    )
    assert page._proposal_plot_workers == {}
    assert len(page.probability_plot._legend_entries) == 0

    # Opening the page starts preparation in a worker. Keep unrelated lazy
    # model/discovery refreshes out of this focused plot test.
    monkeypatch.setattr(
        page,
        "_refresh_current_model_resolution",
        lambda _machine_name: None,
    )
    monkeypatch.setattr(page, "refresh_models", lambda **_kwargs: None)
    monkeypatch.setattr(page, "_refresh_training_machines", lambda: None)
    page.show()
    _wait_until(lambda: len(page.probability_plot._legend_entries) == 2)

    assert len(page.probability_plot._legend_entries) == 2
    assert (
        page.probability_plot.backgroundBrush().color()
        == QtGui.QColor("white")
    )
    x_range, y_range = page.probability_plot.viewRange()
    assert x_range == pytest.approx([0.0, 1.0])
    assert y_range[0] <= 0.0
    assert y_range[1] >= 1.0
    page.close()


def test_probability_plot_preparation_caps_gui_payload() -> None:
    sample_count = 20_003
    plot_data = ml_page._prepare_current_proposal_plot_data(
        probabilities=np.tile([[0.2, 0.8]], (sample_count, 1)),
        classes=np.asarray([0, 1]),
        sample_count=sample_count,
        sample_rate_hz=1_000.0,
        duration_s=sample_count / 1_000.0,
    )

    assert plot_data.stride == 5
    assert plot_data.times_s.size <= ml_page.CURRENT_PROPOSAL_MAX_PLOT_POINTS
    assert all(
        values.size <= ml_page.CURRENT_PROPOSAL_MAX_PLOT_POINTS
        for _label_id, values in plot_data.class_series
    )


def test_hidden_ml_page_defers_automatic_machine_discovery(
    tmp_path: Path,
) -> None:
    _app()
    labels_dir = tmp_path / "labels"
    labels_dir.mkdir()
    page = MlPage()
    page._machine_discovery_timer.stop()
    page._machine_discovery_pending = False

    page.training_labels_edit.setText(str(labels_dir))

    assert page._machine_discovery_pending is True
    assert page._machine_discovery_timer.isActive() is False
    assert page._machine_discovery_workers == {}
    page.close()


def test_unapproved_model_can_be_approved_but_not_activated(
    tmp_path: Path,
    monkeypatch,
) -> None:
    _app()
    candidate = _summary(
        tmp_path / "candidate.pkl",
        trusted=False,
        active=False,
    )
    monkeypatch.setattr(ml_page, "list_models", lambda: [candidate])
    monkeypatch.setattr(
        ml_page,
        "read_model_details",
        lambda _path: _details(candidate),
    )
    page = MlPage()

    page.refresh_models(force=True)
    _wait_until(lambda: page.overview_tree.topLevelItemCount() > 0)

    assert page.approve_button.isEnabled()
    assert not page.activate_button.isEnabled()
    page.close()


def test_running_state_disables_starts_and_enables_relevant_cancel(
    tmp_path: Path,
    monkeypatch,
) -> None:
    _app()
    approved = _summary(
        tmp_path / "approved.pkl",
        trusted=True,
        active=False,
    )
    monkeypatch.setattr(ml_page, "list_models", lambda: [approved])
    monkeypatch.setattr(
        ml_page,
        "read_model_details",
        lambda _path: _details(approved),
    )
    page = MlPage()
    page.refresh_models(force=True)
    _wait_until(lambda: page.overview_tree.topLevelItemCount() > 0)
    page._active_operation = "train"

    page._set_running_state(True)

    assert not page.training_start_button.isEnabled()
    assert not page.analysis_start_button.isEnabled()
    assert page.training_cancel_button.isEnabled()
    assert not page.analysis_cancel_button.isEnabled()
    page.close()


def test_expected_validation_errors_are_shown_inline(
    monkeypatch,
) -> None:
    _app()
    page = MlPage()
    monkeypatch.setattr(
        ml_page,
        "build_training_request",
        lambda **_kwargs: (_ for _ in ()).throw(
            ml_page.WorkbenchValidationError("Labels directory does not exist")
        ),
    )

    page._start_training()

    assert "does not exist" in page.training_status_label.text()
    assert page.training_status_label.styleSheet()
    page.close()


def test_machine_filter_and_machine_activation_scope(
    tmp_path: Path,
    monkeypatch,
) -> None:
    _app()
    global_model = _summary(
        tmp_path / "global.pkl",
        trusted=True,
        active=False,
    )
    machine_model = _summary(
        tmp_path / "machine_a__candidate.pkl",
        trusted=True,
        active=False,
        machine_scope="machine_a",
    )
    summaries = {
        global_model.path: global_model,
        machine_model.path: machine_model,
    }
    monkeypatch.setattr(
        ml_page,
        "list_models",
        lambda: [global_model, machine_model],
    )
    monkeypatch.setattr(
        ml_page,
        "read_model_details",
        lambda path: _details(summaries[path]),
    )
    monkeypatch.setattr(
        ml_page,
        "ensure_model_activatable",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        QtWidgets.QInputDialog,
        "getItem",
        lambda *_args, **_kwargs: ("Machine: machine_a", True),
    )
    page = MlPage()
    emitted: list[tuple[str, str]] = []
    page.activeModelChangeRequested.connect(
        lambda path, scope: emitted.append((path, scope))
    )
    page.refresh_models(force=True)
    _wait_until(lambda: page.model_table.rowCount() == 2)

    machine_filter_index = page.model_machine_filter.findData("machine_a")
    page.model_machine_filter.setCurrentIndex(machine_filter_index)
    _wait_until(lambda: page.model_table.rowCount() == 1)
    page.model_table.selectRow(0)
    page._activate_selected_model()

    assert page.model_table.item(0, 3).text() == "machine_a"
    assert emitted == [(machine_model.path, "machine_a")]
    page.close()


def test_machine_training_audit_is_displayed_before_start(
    tmp_path: Path,
    monkeypatch,
) -> None:
    _app()
    labels_dir = tmp_path / "labels"
    data_dir = tmp_path / "data"
    labels_dir.mkdir()
    data_dir.mkdir()
    monkeypatch.setattr(
        ml_page,
        "audit_training_data",
        lambda request: TrainingDataAudit(
            machine_scope=request.machine_scope,
            machine_scopes=request.machine_scopes,
            scanned_label_files=5,
            matched_label_files=3,
            selected_label_sets=3,
            unique_measurements=3,
            estimated_windows=120,
            class_window_counts={"0": 60, "1": 60},
            class_file_counts={"0": 2, "1": 2},
            warnings=("Only three files are available.",),
            window_geometry=TrainingWindowGeometryAudit(
                files_evaluated=3,
                requested_revolutions=4.0,
                requested_overlap_percent=50.0,
                window_samples_min=512,
                window_samples_median=1280.0,
                window_samples_max=2048,
                window_duration_ms_min=40.0,
                window_duration_ms_median=70.0,
                window_duration_ms_max=100.0,
                step_duration_ms_min=20.0,
                step_duration_ms_median=35.0,
                step_duration_ms_max=50.0,
                effective_revolutions_min=4.0,
                effective_revolutions_median=7.0,
                effective_revolutions_max=10.0,
                minimum_clamped_files=1,
                maximum_clamped_files=0,
            ),
        ),
    )
    page = MlPage()
    page.training_labels_edit.setText(str(labels_dir))
    page.training_data_edit.setText(str(data_dir))
    _select_training_machine(page, "machine_a")

    page._audit_training_form()
    _wait_until(lambda: page._last_training_audit is not None)

    assert "about 120 windows" in page.training_audit_label.text()
    assert "3 selected label sets" in page.training_audit_label.text()
    assert "representing 3 source measurements" in page.training_audit_label.text()
    assert "Window geometry" in page.training_audit_label.text()
    assert "1,280.0" in page.training_audit_label.text()
    assert "Warnings:" in page.training_audit_label.text()
    assert "non-blocking preflight estimates" in page.training_audit_label.text()
    assert (
        "Complete dataset manifest is authoritative"
        in page.training_audit_label.text()
    )
    assert page._last_training_audit_signature
    page.close()


def test_audited_configuration_is_frozen_when_added_to_queue(
    tmp_path: Path,
    monkeypatch,
) -> None:
    _app()
    labels_dir = tmp_path / "labels"
    data_dir = tmp_path / "data"
    labels_dir.mkdir()
    data_dir.mkdir()
    page = MlPage()
    page.training_labels_edit.setText(str(labels_dir))
    page.training_data_edit.setText(str(data_dir))
    page.training_output_edit.setText(str(tmp_path / "queued.pkl"))
    request = page._training_request_from_form()
    page._last_training_audit_signature = page._training_audit_signature(
        request
    )
    page._last_training_audit = TrainingDataAudit(
        machine_scope=request.machine_scope,
        machine_scopes=request.machine_scopes,
        scanned_label_files=3,
        matched_label_files=3,
        selected_label_sets=3,
        unique_measurements=3,
        estimated_windows=120,
        class_window_counts={"0": 60, "1": 60},
        class_file_counts={"0": 2, "1": 2},
        warnings=(),
    )
    monkeypatch.setattr(page, "_confirm_dirty_document", lambda: True)

    page._add_audited_configuration_to_queue()

    queued = page._queue_store.items[0]
    assert queued.status == "queued"
    assert queued.request_payload["config"]["selected_feature_names"] == list(PRELABEL_FEATURE_NAMES)
    assert queued.audit_summary["estimated_windows"] == 120
    assert page.training_queue_table.rowCount() == 1

    page.seed_spin.setValue(request.seed + 1)

    assert queued.request_payload["config"]["selected_feature_names"] == list(PRELABEL_FEATURE_NAMES)
    assert not page.training_queue_add_button.isEnabled()
    page.close()


def test_training_queue_continues_after_one_item_fails(
    tmp_path: Path,
    monkeypatch,
) -> None:
    _app()
    labels_dir = tmp_path / "labels"
    data_dir = tmp_path / "data"
    labels_dir.mkdir()
    data_dir.mkdir()
    page = MlPage()
    page.training_labels_edit.setText(str(labels_dir))
    page.training_data_edit.setText(str(data_dir))
    page.training_output_edit.setText(str(tmp_path / "first.pkl"))
    first_request = page._training_request_from_form()
    second_request = replace(
        first_request,
        model_path=str(tmp_path / "second.pkl"),
        model_type="svm",
    )
    first = page._queue_store.add(
        display_name="First RF",
        request_payload=first_request.to_payload(),
        audit_signature="first-audit",
        audit_summary={"estimated_windows": 100},
    )
    second = page._queue_store.add(
        display_name="Second SVM",
        request_payload=second_request.to_payload(),
        audit_signature="second-audit",
        audit_summary={"estimated_windows": 100},
    )
    page._refresh_training_queue_table()
    captured: list[dict[str, object]] = []
    monkeypatch.setattr(page._runner, "start", lambda payload: captured.append(dict(payload)))
    monkeypatch.setattr(page, "refresh_models", lambda *args, **kwargs: None)
    monkeypatch.setattr(page, "_confirm_dirty_document", lambda: True)

    page._start_training_queue()

    assert len(captured) == 1
    assert page._queue_store.get(first.item_id).status == "running"

    page._on_runner_error("Synthetic first-run failure", "")
    page._on_runner_finished(False)
    _app().processEvents()

    assert page._queue_store.get(first.item_id).status == "failed"
    assert len(captured) == 2
    assert page._queue_store.get(second.item_id).status == "running"

    page._on_runner_result(
        {
            "model_path": second.model_path,
            "validation_metrics": {"macro_f1": 0.9},
            "analysis_results": [],
        }
    )
    page._on_runner_finished(True)
    _app().processEvents()

    assert page._queue_store.get(second.item_id).status == "completed"
    assert page._queue_active is False
    page.close()


def test_cancelling_a_queue_run_leaves_later_items_queued(
    tmp_path: Path,
    monkeypatch,
) -> None:
    _app()
    labels_dir = tmp_path / "labels"
    data_dir = tmp_path / "data"
    labels_dir.mkdir()
    data_dir.mkdir()
    page = MlPage()
    page.training_labels_edit.setText(str(labels_dir))
    page.training_data_edit.setText(str(data_dir))
    page.training_output_edit.setText(str(tmp_path / "first.pkl"))
    first_request = page._training_request_from_form()
    second_request = replace(
        first_request,
        model_path=str(tmp_path / "second.pkl"),
        model_type="svm",
    )
    first = page._queue_store.add(
        display_name="First RF",
        request_payload=first_request.to_payload(),
        audit_signature="first-audit",
        audit_summary={"estimated_windows": 100},
    )
    second = page._queue_store.add(
        display_name="Second SVM",
        request_payload=second_request.to_payload(),
        audit_signature="second-audit",
        audit_summary={"estimated_windows": 100},
    )
    captured: list[dict[str, object]] = []
    monkeypatch.setattr(
        page._runner,
        "start",
        lambda payload: captured.append(dict(payload)),
    )
    monkeypatch.setattr(page, "refresh_models", lambda *args, **kwargs: None)
    monkeypatch.setattr(page, "_confirm_dirty_document", lambda: True)

    page._start_training_queue()
    page._on_runner_cancelled()
    page._on_runner_finished(False)
    _app().processEvents()

    assert len(captured) == 1
    assert page._queue_store.get(first.item_id).status == "cancelled"
    assert page._queue_store.get(second.item_id).status == "queued"
    assert page._queue_active is False
    page.close()


def test_start_training_requires_and_threads_sample_rate_confirmation(
    tmp_path: Path,
    monkeypatch,
) -> None:
    _app()
    labels_dir = tmp_path / "labels"
    data_dir = tmp_path / "data"
    labels_dir.mkdir()
    data_dir.mkdir()
    monkeypatch.setattr(
        ml_page,
        "set_runtime_value",
        lambda *_args, **_kwargs: None,
    )
    page = MlPage()
    page.training_labels_edit.setText(str(labels_dir))
    page.training_data_edit.setText(str(data_dir))
    page.training_output_edit.setText(str(tmp_path / "model.pkl"))
    request = page._training_request_from_form()
    group = UnresolvedSampleRateGroup(
        machine_slug="example_mill_one",
        machine_name="Example Mill One",
        selected_label_sets=3,
        unique_measurements=2,
        label_files=("one.json", "two.json"),
        suggested_sample_rate_hz=5_120.0,
        suggestion_source="measurement_metadata_default",
    )
    resolution = build_training_sample_rate_resolution(
        group,
        sample_rate_hz=5_120.0,
        persistence="run_only",
        confirmed_at_utc="2026-08-16T12:00:00+00:00",
    )
    page._last_training_audit_signature = (
        page._training_audit_signature(request)
    )
    page._last_training_audit = TrainingDataAudit(
        machine_scope=request.machine_scope,
        machine_scopes=request.machine_scopes,
        scanned_label_files=2,
        matched_label_files=3,
        estimated_windows=0,
        class_window_counts={},
        class_file_counts={},
        warnings=("Sample rates require confirmation.",),
        unresolved_sample_rate_groups=(group,),
    )

    class _AcceptedDialog:
        def __init__(self, groups, parent=None) -> None:
            assert groups == (group,)
            assert parent is page

        def exec(self) -> int:
            return QtWidgets.QDialog.Accepted

        def confirmed_resolutions(self):
            return (resolution,)

    captured_payloads: list[dict[str, object]] = []
    monkeypatch.setattr(
        ml_page,
        "TrainingSampleRateDialog",
        _AcceptedDialog,
    )
    monkeypatch.setattr(
        ml_page,
        "persist_training_sample_rate_resolutions",
        lambda values: () if values == (resolution,) else AssertionError(),
    )
    monkeypatch.setattr(
        page._runner,
        "start",
        lambda payload: captured_payloads.append(payload),
    )

    page._start_training()

    assert len(captured_payloads) == 1
    assert captured_payloads[0]["sample_rate_resolutions"][0][
        "source"
    ] == "training_confirmed_run_default"
    assert captured_payloads[0]["sample_rate_resolutions"][0][
        "confirmed"
    ] is True
    page.close()


def test_global_training_requires_current_audit_before_runner_start(
    tmp_path: Path,
    monkeypatch,
) -> None:
    _app()
    labels_dir = tmp_path / "labels"
    data_dir = tmp_path / "data"
    labels_dir.mkdir()
    data_dir.mkdir()
    page = MlPage()
    page.training_labels_edit.setText(str(labels_dir))
    page.training_data_edit.setText(str(data_dir))
    page.training_output_edit.setText(str(tmp_path / "model.pkl"))
    audit_calls: list[bool] = []
    monkeypatch.setattr(
        page,
        "_audit_training_form",
        lambda: audit_calls.append(True),
    )
    monkeypatch.setattr(
        page._runner,
        "start",
        lambda _payload: pytest.fail(
            "The runner must wait for the global data audit."
        ),
    )

    page._start_training()

    assert audit_calls == [True]
    assert "requires a current data audit" in (
        page.training_status_label.text()
    )
    page.close()


def test_training_form_builds_svm_request_and_explains_machine_filter(
    tmp_path: Path,
) -> None:
    _app()
    labels_dir = tmp_path / "labels"
    data_dir = tmp_path / "data"
    labels_dir.mkdir()
    data_dir.mkdir()
    page = MlPage()
    page.set_context(
        document=SimpleNamespace(
            fs=51_200.0,
            rpm=6_000.0,
            metadata={},
            dirty=False,
        ),
        data_dir=str(data_dir),
        labels_dir=str(labels_dir),
    )
    page.training_labels_edit.setText(str(labels_dir))
    page.training_data_edit.setText(str(data_dir))
    page.training_output_edit.setText(str(tmp_path / "svm.pkl"))
    _select_training_machine(page, "machine_a")
    page.algorithm_combo.setCurrentIndex(
        page.algorithm_combo.findData("svm")
    )
    page.quick_defaults_checkbox.setChecked(False)
    page.svm_kernel_combo.setCurrentIndex(
        page.svm_kernel_combo.findData("linear")
    )
    page.svm_c_spin.setValue(2.5)
    page.window_revs_spin.setValue(2.0)
    page.min_window_samples_spin.setValue(256)
    page.max_window_samples_spin.setValue(2048)
    page.window_overlap_spin.setValue(75.0)

    request = page._training_request_from_form()

    assert request.model_type == "svm"
    assert request.machine_scope == "machine_a"
    assert request.config["svm_kernel"] == "linear"
    assert request.config["svm_c"] == 2.5
    assert request.config["window_revs"] == 2.0
    assert request.config["min_window_samples"] == 256
    assert request.config["max_window_samples"] == 2048
    assert request.config["step_ratio"] == 0.25
    assert "1,024 samples / 20.00 ms" in (
        page.windowing_example_label.text()
    )
    assert "only saved annotations" in page.machine_scope_info_label.text()
    assert "Other machines are excluded" in page.machine_scope_info_label.text()
    page._reset_windowing_defaults()
    assert page.window_revs_spin.value() == 4.0
    assert page.min_window_samples_spin.value() == 512
    assert page.max_window_samples_spin.value() == 4096
    assert page.window_overlap_spin.value() == 50.0
    page.close()


def test_temporal_controls_build_fixed_spacing_request(
    tmp_path: Path,
) -> None:
    _app()
    labels_dir = tmp_path / "labels"
    data_dir = tmp_path / "data"
    labels_dir.mkdir()
    data_dir.mkdir()
    page = MlPage()
    page.set_context(
        document=SimpleNamespace(
            fs=51_200.0,
            rpm=6_000.0,
            metadata={},
            dirty=False,
        ),
        data_dir=str(data_dir),
        labels_dir=str(labels_dir),
    )
    page.training_labels_edit.setText(str(labels_dir))
    page.training_data_edit.setText(str(data_dir))
    page.training_output_edit.setText(str(tmp_path / "fixed-hop.pkl"))
    page.quick_defaults_checkbox.setChecked(False)

    page.prediction_spacing_mode_combo.setCurrentIndex(
        page.prediction_spacing_mode_combo.findData("fixed_ms")
    )
    page.prediction_spacing_ms_spin.setValue(5.0)
    page.sequence_decoding_combo.setCurrentIndex(
        page.sequence_decoding_combo.findData("smooth")
    )
    page.probability_smoothing_combo.setCurrentIndex(
        page.probability_smoothing_combo.findData(5)
    )
    page.minimum_decoded_run_ms_spin.setValue(12.0)

    request = page._training_request_from_form()

    assert request.config["target_step_duration_ms"] == 5.0
    assert request.config["seq_decode_mode"] == "smooth"
    assert request.config["seq_proba_smooth_windows"] == 5
    assert request.config["seq_min_run_duration_ms"] == 12.0
    assert not page.window_overlap_spin.isEnabled()
    assert page.prediction_spacing_ms_spin.isEnabled()
    assert "step 256 samples / 5.00 ms" in (
        page.windowing_example_label.text()
    )
    assert "evidence support 60.00 ms" in (
        page.windowing_example_label.text()
    )
    assert "nominal minimum decoded run 15.00 ms (3 hops)" in (
        page.windowing_example_label.text()
    )

    page.sequence_decoding_combo.setCurrentIndex(
        page.sequence_decoding_combo.findData("off")
    )
    request = page._training_request_from_form()
    assert request.config["seq_decode_enabled"] is False
    assert not page.probability_smoothing_combo.isEnabled()
    assert not page.minimum_decoded_run_ms_spin.isEnabled()
    page.close()


def test_windowing_controls_restore_and_persist(
    monkeypatch,
) -> None:
    _app()
    values: dict[str, object] = {
        ml_page.ML_PAGE_QUICK_DEFAULTS_KEY: False,
        ml_page.ML_PAGE_WINDOW_REVS_KEY: 2.5,
        ml_page.ML_PAGE_MIN_WINDOW_SAMPLES_KEY: 256,
        ml_page.ML_PAGE_MAX_WINDOW_SAMPLES_KEY: 2048,
        ml_page.ML_PAGE_WINDOW_OVERLAP_PERCENT_KEY: 75.0,
        ml_page.ML_PAGE_PREDICTION_SPACING_MODE_KEY: "fixed_ms",
        ml_page.ML_PAGE_PREDICTION_SPACING_MS_KEY: 5.0,
        ml_page.ML_PAGE_SEQUENCE_DECODING_MODE_KEY: "smooth",
        ml_page.ML_PAGE_PROBABILITY_SMOOTHING_WINDOWS_KEY: 5,
        ml_page.ML_PAGE_MINIMUM_DECODED_RUN_MS_KEY: 15.0,
    }
    monkeypatch.setattr(
        ml_page,
        "get_runtime_value",
        lambda key, *, default=None: values.get(key, default),
    )
    monkeypatch.setattr(
        ml_page,
        "set_runtime_value",
        lambda key, value: values.__setitem__(key, value),
    )

    page = MlPage()

    assert page.quick_defaults_checkbox.isChecked() is False
    assert page.windowing_parameters_group.isEnabled()
    assert page.window_revs_spin.value() == 2.5
    assert page.min_window_samples_spin.value() == 256
    assert page.max_window_samples_spin.value() == 2048
    assert page.window_overlap_spin.value() == 75.0
    assert page.prediction_spacing_mode_combo.currentData() == "fixed_ms"
    assert page.prediction_spacing_ms_spin.value() == 5.0
    assert page.sequence_decoding_combo.currentData() == "smooth"
    assert page.probability_smoothing_combo.currentData() == 5
    assert page.minimum_decoded_run_ms_spin.value() == 15.0

    page.window_revs_spin.setValue(3.5)
    page.prediction_spacing_ms_spin.setValue(7.5)

    assert values[ml_page.ML_PAGE_WINDOW_REVS_KEY] == 3.5
    assert values[ml_page.ML_PAGE_PREDICTION_SPACING_MS_KEY] == 7.5
    page.close()


def test_training_machines_are_discovered_without_an_open_measurement(
    tmp_path: Path,
) -> None:
    _app()
    labels_dir = tmp_path / "labels"
    data_dir = tmp_path / "data"
    labels_dir.mkdir()
    data_dir.mkdir()
    for index, machine in enumerate(("Machine A", "Machine B"), start=1):
        (labels_dir / f"{index}.json").write_text(
            json.dumps(
                {"measurement": {"machine_name": machine}}
            ),
            encoding="utf-8",
        )

    page = MlPage()
    page.set_context(
        document=None,
        data_dir=str(data_dir),
        labels_dir=str(labels_dir),
    )
    page.training_labels_edit.setText(str(labels_dir))
    page.training_data_edit.setText(str(data_dir))
    page._refresh_training_machines()
    _wait_until(lambda: page.machine_selection_list.count() == 2)

    page.machine_scope_combo.setCurrentIndex(
        page.machine_scope_combo.findData("selected")
    )
    for index in range(page.machine_selection_list.count()):
        page.machine_selection_list.item(index).setCheckState(
            QtCore.Qt.Checked
        )
    page.training_output_edit.clear()
    page._auto_generated_output_path = None
    request = page._training_request_from_form()

    assert request.machine_scope == "multiple"
    assert request.machine_scopes == ("machine_a", "machine_b")
    assert "machines-machine_a+machine_b" in Path(request.model_path).name
    assert "saved annotations" in (
        page.machine_selection_status_label.text()
        + page.machine_scope_info_label.text()
    )
    page.close()


def test_training_form_selects_file_eligibility_and_labelers(
    tmp_path: Path,
) -> None:
    _app()
    labels_dir = tmp_path / "labels"
    data_dir = tmp_path / "data"
    labels_dir.mkdir()
    data_dir.mkdir()
    (labels_dir / "aggregate.json").write_text(
        json.dumps(
            {
                "measurement": {"machine_name": "Machine A"},
                "label_sets": [
                    {
                        "labeler_id": labeler_id,
                        "file_tags": ["relevant", "usable"],
                    }
                    for labeler_id in ("labeler-a", "labeler-b")
                ],
            }
        ),
        encoding="utf-8",
    )

    page = MlPage()
    page.training_labels_edit.setText(str(labels_dir))
    page.training_data_edit.setText(str(data_dir))
    page._refresh_training_machines()
    _wait_until(lambda: page.labeler_selection_list.count() == 2)
    page.file_eligibility_combo.setCurrentIndex(
        page.file_eligibility_combo.findData("relevant_and_usable")
    )
    _select_training_labeler(page, "labeler-a")
    page.training_output_edit.clear()
    page._auto_generated_output_path = None

    request = page._training_request_from_form()

    assert request.file_eligibility == "relevant_and_usable"
    assert request.labeler_ids == ("labeler-a",)
    assert "label sets" in page.labeler_selection_list.item(0).text()
    assert "not merged or treated as consensus" in (
        page.training_selection_info_label.text()
    )
    page.close()


def test_machine_assignment_can_be_removed_for_global_fallback(
    tmp_path: Path,
    monkeypatch,
) -> None:
    _app()
    machine_model = _summary(
        tmp_path / "machine_a__candidate.pkl",
        trusted=True,
        active=True,
        machine_scope="machine_a",
        active_scopes=("machine:machine_a",),
    )
    monkeypatch.setattr(ml_page, "list_models", lambda: [machine_model])
    monkeypatch.setattr(
        ml_page,
        "read_model_details",
        lambda _path: _details(machine_model),
    )
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "question",
        lambda *_args, **_kwargs: QtWidgets.QMessageBox.Yes,
    )
    page = MlPage()
    emitted: list[str] = []
    page.machineModelFallbackRequested.connect(emitted.append)
    page.refresh_models(force=True)
    _wait_until(lambda: page.model_table.rowCount() == 1)
    page.model_table.selectRow(0)

    assert page.fallback_button.isEnabled()
    page._clear_selected_machine_assignment()

    assert emitted == ["machine_a"]
    page.close()
