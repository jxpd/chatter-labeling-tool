# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Focused Champion/Challenger tests for machine-scoped ML models."""

from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from labeling_tool.ml.feature_catalog import PRELABEL_FEATURE_NAMES
from labeling_tool.ml import (  # noqa: E402
    labeling_ml,
    workbench_analysis,
)
from labeling_tool.services import (  # noqa: E402
    labeling_logic,
    label_source_engine,
)
from labeling_tool.services.ml_workbench_service import (  # noqa: E402
    PermutationImportanceRequest,
)


def test_feature_scatter_artifact_preserves_exact_evaluation_provenance(
    tmp_path: Path,
) -> None:
    row_count = 6_003
    labels = np.arange(row_count, dtype=int) % 3
    values = np.column_stack(
        (
            np.arange(row_count, dtype=float),
            labels.astype(float),
        )
    )
    groups = np.asarray(
        [
            str(tmp_path / "Project" / "Example Station" / f"file_{index % 4}.mat")
            for index in range(row_count)
        ]
    )
    label_sources = np.where(labels == 0, 2, 1).astype(np.int16)
    review_statuses = np.where(labels == 2, 0, 3).astype(np.int8)
    artifact_path = tmp_path / "feature_scatter.npz"

    metadata = workbench_analysis.save_feature_scatter_artifact(
        str(artifact_path),
        X=values,
        y=labels,
        groups=groups,
        label_sources=label_sources,
        review_statuses=review_statuses,
        data_dir=str(tmp_path),
        metadata={
            "evaluation_mode": "validation",
            "split_mode": "operating_condition",
        },
        seed=19,
    )

    assert metadata["total_evaluation_windows"] == row_count
    assert metadata["stored_scatter_points"] == 5_000
    assert metadata["total_evaluation_files"] == 4
    assert metadata["all_evaluation_label_origin"]["windows"] == row_count
    with np.load(artifact_path, allow_pickle=False) as artifact:
        stored_values = np.asarray(artifact["X"])
        stored_labels = np.asarray(artifact["y"])
        stored_metadata = json.loads(
            str(artifact["metadata_json"].tolist())
        )
        assert stored_values.shape == (5_000, 2)
        assert set(stored_labels.tolist()) == {0, 1, 2}
        assert np.array_equal(
            stored_values[:, 1].astype(int),
            stored_labels,
        )
        assert all(
            not Path(path).is_absolute()
            for path in artifact["groups"].tolist()
        )
        assert (
            stored_metadata["scope"]
            == "permutation_importance_evaluation_subset"
        )


def test_stability_permutation_importance_uses_trained_classes_on_stored_test_split(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Discarded transition-like windows must not depress stability scores."""

    class BinaryStabilityModel:
        classes_ = np.asarray([0, 1], dtype=int)

        def predict(self, values):
            return np.asarray(values[:, 0], dtype=int)

    model = BinaryStabilityModel()
    bundle = {
        "prediction_scope": "hierarchical_2plus3",
        "config": {
            "target_mode": "hierarchical_2plus3",
            "transition_target": "discard",
        },
        "feature_names": list(PRELABEL_FEATURE_NAMES),
        "trained_label_ids": [0, 1, 2, 4, 6],
        "stability_model": model,
        "split_manifest": {
            "test": {
                "files": [
                    {"source_file": "Project/test.mat"},
                ]
            }
        },
        "validation_split": {"seed": 42, "val_ratio": 0.2},
    }
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    train_file = data_dir / "Project" / "train.mat"
    test_file = data_dir / "Project" / "test.mat"
    X = np.zeros((7, len(PRELABEL_FEATURE_NAMES)))
    X[:, 0] = [0.0, 1.0, 2.0, 4.0, 6.0, 0.0, 1.0]
    y = np.asarray([0, 1, 2, 4, 6, 0, 1], dtype=int)
    groups = np.asarray(
        [
            str(train_file),
            str(train_file),
            str(test_file),
            str(test_file),
            str(test_file),
            str(test_file),
            str(test_file),
        ]
    )
    captured: dict[str, np.ndarray] = {}

    monkeypatch.setattr(workbench_analysis, "_load_bundle", lambda _path: bundle)
    monkeypatch.setattr(
        workbench_analysis,
        "get_or_build_analysis_dataset",
        lambda **_kwargs: (
            X,
            y,
            groups,
            np.zeros(y.size, dtype=np.int16),
            np.zeros(y.size, dtype=np.int8),
            {"windows": int(y.size)},
            {},
        ),
    )
    monkeypatch.setattr(
        workbench_analysis,
        "_normalize_for_bundle",
        lambda _bundle, values: values,
    )

    def importance(_model, values, labels, **_kwargs):
        captured["X"] = np.asarray(values)
        captured["y"] = np.asarray(labels)
        return SimpleNamespace(
            importances_mean=np.full(len(PRELABEL_FEATURE_NAMES), 0.25),
            importances_std=np.full(len(PRELABEL_FEATURE_NAMES), 0.01),
        )

    monkeypatch.setattr(workbench_analysis, "_compute_importance", importance)

    request = PermutationImportanceRequest(
        model_path=str(tmp_path / "model.pkl"),
        labels_dir=str(tmp_path),
        data_dir=str(data_dir),
        output_path=str(tmp_path / "importance.csv"),
        scorings=("f1_macro",),
        n_repeats=2,
        evaluation_mode="test",
        hierarchical_component="stability",
    )

    result = workbench_analysis.calculate_permutation_importance(request)

    # Raw Transition (2) plus Entry/Exit (4/6 -> Transition) are outside the
    # binary model's trained classes and therefore excluded before evaluation.
    assert captured["y"].tolist() == [0, 1]
    assert captured["X"][:, 0].tolist() == [0.0, 1.0]
    assert result.baseline_scores["f1_macro"] == pytest.approx(1.0)
    assert result.dataset_summary["evaluation_windows"] == 2
    assert result.dataset_summary["evaluation_files"] == 1


def test_fixed_file_evaluation_applies_common_discard_policy(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """A discard challenger must not be scored on classes it cannot predict."""

    class ColumnModel:
        def __init__(self, column: int) -> None:
            self._column = int(column)

        def predict(self, values):
            return np.asarray(values[:, self._column], dtype=int)

    bundle = {
        "prediction_scope": "hierarchical_2plus3",
        # Deliberately differs from the common challenger policy below.
        "config": {
            "target_mode": "hierarchical_2plus3",
            "transition_target": "transition",
            "entry_exit_stability": "include",
            "normalize": False,
        },
        "feature_names": list(PRELABEL_FEATURE_NAMES),
        "normalize": False,
        "trained_label_ids": [0, 1, 2, 3, 4, 6],
        "engagement_model": ColumnModel(0),
        "stability_model": ColumnModel(1),
    }
    source_path = tmp_path / "Project" / "test.mat"
    X = np.zeros((6, len(PRELABEL_FEATURE_NAMES)))
    X[:, :2] = [
        [1.0, 0.0], [1.0, 1.0], [1.0, 1.0],
        [0.0, 1.0], [1.0, 1.0], [1.0, 1.0],
    ]
    y = np.asarray([0, 1, 2, 3, 4, 6], dtype=int)
    groups = np.asarray([str(source_path)] * len(y))
    monkeypatch.setattr(
        workbench_analysis,
        "_load_bundle",
        lambda _path: bundle,
    )
    monkeypatch.setattr(
        workbench_analysis,
        "get_or_build_analysis_dataset",
        lambda **_kwargs: (
            X,
            y,
            groups,
            np.zeros(y.size, dtype=np.int16),
            np.zeros(y.size, dtype=np.int8),
            {"windows": int(y.size)},
            {},
        ),
    )

    result = workbench_analysis.evaluate_model_on_source_files(
        model_path=str(tmp_path / "model.pkl"),
        labels_dir=str(tmp_path),
        data_dir=str(tmp_path),
        source_files=("Project/test.mat",),
        evaluation_policy={
            "target_mode": "hierarchical_2plus3",
            "transition_target": "discard",
            "entry_exit_stability": "discard",
        },
    )

    assert result["evaluation_label_ids"] == [0, 1, 3]
    assert result["total_windows"] == 6
    assert result["windows"] == 3
    assert result["excluded_windows"] == 3
    assert result["excluded_truth_classes"] == {"2": 1, "4": 1, "6": 1}
    assert result["class_counts"] == {"0": 1, "1": 1, "3": 1}
    assert result["scores"] == {
        "balanced_accuracy": pytest.approx(1.0),
        "f1_macro": pytest.approx(1.0),
        "accuracy": pytest.approx(1.0),
    }


def test_common_scope_does_not_add_an_out_of_scope_prediction_as_a_class() -> None:
    truth = np.asarray([0, 1, 3], dtype=int)
    prediction = np.asarray([0, 2, 3], dtype=int)

    assert workbench_analysis._primary_score(
        "balanced_accuracy",
        truth,
        prediction,
        label_ids=(0, 1, 3),
    ) == pytest.approx(2.0 / 3.0)
    assert workbench_analysis._primary_score(
        "f1_macro",
        truth,
        prediction,
        label_ids=(0, 1, 3),
    ) == pytest.approx(2.0 / 3.0)


def test_champion_challenger_uses_candidate_held_out_files(
    tmp_path: Path,
    monkeypatch,
) -> None:
    candidate_path = tmp_path / "machine_a__candidate.pkl"
    global_path = tmp_path / "global.pkl"
    candidate_bundle = {
        "prediction_scope": "stability_only",
        "config": {
            "target_mode": "stability_only",
            "transition_target": "discard",
            "entry_exit_stability": "discard",
        },
        "split_manifest": {
            "test": {
                "files": [
                    {
                        "source_file": "Project/Machine A/test.mat",
                        "label_file": "test.json",
                    }
                ]
            }
        },
        "sample_rate_resolutions": [
            {
                "machine_slug": "machine_a",
                "machine_name": "Machine A",
                "sample_rate_hz": 5_120.0,
                "source": "training_confirmed_run_default",
                "confirmed": True,
            }
        ],
    }
    global_bundle = {
        "prediction_scope": "stability_only",
        "config": {"target_mode": "stability_only"},
    }
    candidate_path.write_bytes(pickle.dumps(candidate_bundle))
    global_path.write_bytes(pickle.dumps(global_bundle))
    monkeypatch.setattr(
        labeling_ml,
        "load_model",
        lambda _path: global_bundle,
    )

    evaluated: list[
        tuple[
            str,
            tuple[str, ...],
            bool,
            dict[str, str],
            tuple[dict[str, object], ...],
        ]
    ] = []

    def evaluate(**kwargs):
        model_path = str(kwargs["model_path"])
        source_files = tuple(kwargs["source_files"])
        trusted = bool(kwargs.get("require_trusted_model", False))
        policy = dict(kwargs.get("evaluation_policy") or {})
        sample_rates = tuple(kwargs.get("sample_rate_resolutions") or ())
        evaluated.append(
            (model_path, source_files, trusted, policy, sample_rates)
        )
        candidate = model_path == str(candidate_path)
        return {
            "scores": {
                "balanced_accuracy": 0.80 if candidate else 0.72,
                "f1_macro": 0.78 if candidate else 0.75,
                "accuracy": 0.82 if candidate else 0.76,
            }
        }

    monkeypatch.setattr(
        workbench_analysis,
        "evaluate_model_on_source_files",
        evaluate,
    )

    comparison = workbench_analysis.compare_candidate_to_global_baseline(
        candidate_model_path=str(candidate_path),
        global_model_path=str(global_path),
        labels_dir=str(tmp_path),
        data_dir=str(tmp_path),
    )

    expected_sources = ("Project/Machine A/test.mat",)
    expected_policy = {
        "target_mode": "stability_only",
        "transition_target": "discard",
        "entry_exit_stability": "discard",
    }
    expected_sample_rates = tuple(
        candidate_bundle["sample_rate_resolutions"]
    )
    assert evaluated == [
        (
            str(candidate_path),
            expected_sources,
            False,
            expected_policy,
            expected_sample_rates,
        ),
        (
            str(global_path),
            expected_sources,
            True,
            expected_policy,
            expected_sample_rates,
        ),
    ]
    assert comparison["status"] == "complete"
    assert comparison["held_out_split"] == "test"
    assert comparison["evaluation_policy"] == expected_policy
    assert comparison["recommended_for_approval"] is True
    assert comparison["score_deltas"]["balanced_accuracy"] == pytest.approx(
        0.08
    )


def test_champion_challenger_refuses_incomparable_target_modes(
    tmp_path: Path,
    monkeypatch,
) -> None:
    candidate_path = tmp_path / "candidate.pkl"
    global_path = tmp_path / "global.pkl"
    candidate_path.write_bytes(
        pickle.dumps(
            {
                "prediction_scope": "stability_only",
                "split_manifest": {},
            }
        )
    )
    global_path.write_bytes(b"placeholder")
    monkeypatch.setattr(
        labeling_ml,
        "load_model",
        lambda _path: {"prediction_scope": "hierarchical_2plus3"},
    )

    comparison = workbench_analysis.compare_candidate_to_global_baseline(
        candidate_model_path=str(candidate_path),
        global_model_path=str(global_path),
        labels_dir=str(tmp_path),
        data_dir=str(tmp_path),
    )

    assert comparison["status"] == "unavailable"
    assert "different target modes" in comparison["reason"]


def test_ml_proposal_uses_machine_resolved_model(monkeypatch) -> None:
    selected: dict[str, object] = {}
    monkeypatch.setattr(
        labeling_logic,
        "resolve_model_path_for_machine",
        lambda machine: (
            selected.update({"machine": machine})
            or SimpleNamespace(
                path="/models/machine_a.pkl",
                scope="machine",
                reason="machine model selected",
            )
        ),
    )

    def predict(_signal, _fs, _rpm, **kwargs):
        selected["model_path"] = kwargs["model_path"]
        return {
            "labels": np.array([0, 1, 1], dtype=int),
            "prediction_scope": "stability_only",
            "runtime_performance": {
                "available": True,
                "realtime_factor": 2.0,
            },
        }

    monkeypatch.setattr(labeling_ml, "predict_labels_ml", predict)
    monkeypatch.setattr(
        labeling_logic,
        "apply_spindle_off_override",
        lambda labels, *_args, **_kwargs: labels,
    )

    result = labeling_logic.generate_proposal_result(
        np.arange(3, dtype=float),
        fs=1_000.0,
        rpm=6_000.0,
        num_teeth=4,
        machine_name="Machine A",
        mode=labeling_logic.DETECTION_MODE_ML,
    )

    assert selected == {
        "machine": "Machine A",
        "model_path": "/models/machine_a.pkl",
    }
    assert result.prediction_scope == "stability_only:machine"
    assert result.metadata["runtime_performance"] == {
        "available": True,
        "realtime_factor": 2.0,
    }


@pytest.mark.parametrize("stored_mode", [None, "ENTROPY", "live:entropy_rms_v1"])
def test_missing_or_retired_prelabel_mode_defaults_to_off(monkeypatch, stored_mode) -> None:
    monkeypatch.delenv("LABEL_TOOL_DETECTION_MODE", raising=False)
    monkeypatch.setattr(labeling_logic, "get_runtime_value", lambda _key: stored_mode)

    assert labeling_logic.get_detection_mode() == labeling_logic.DETECTION_MODE_OFF
    assert labeling_logic.list_detection_mode_options() == [("OFF", "Off"), ("ML", "ML")]


def test_ml_proposal_requires_a_usable_model(monkeypatch) -> None:
    monkeypatch.setattr(
        labeling_logic,
        "resolve_model_path_for_machine",
        lambda _machine: SimpleNamespace(
            path=None,
            scope="none",
            reason="no usable model",
        ),
    )
    with pytest.raises(labeling_logic.MLModelUnavailableError, match="No usable ML model"):
        labeling_logic.generate_proposal_result(
            np.arange(3, dtype=float),
            fs=1_000.0,
            rpm=6_000.0,
            num_teeth=4,
            machine_name="Machine A",
            mode=labeling_logic.DETECTION_MODE_ML,
        )


def test_live_ml_source_requires_a_usable_model(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(
        label_source_engine,
        "resolve_model_path_for_machine",
        lambda _machine: SimpleNamespace(
            path=None,
            scope="none",
            reason="no usable model",
        ),
    )
    document = SimpleNamespace(
        file_path=str(tmp_path / "measurement.mat"),
        metadata={"machine": "Machine A"},
        label_source_cache={},
    )
    source_id = labeling_logic.get_detection_mode_live_source_id(labeling_logic.DETECTION_MODE_ML)
    source_ids = {source.source_id for source in label_source_engine.list_label_sources(document)}

    assert source_id in source_ids
    assert "live:entropy_rms_v1" not in source_ids
    with pytest.raises(KeyError):
        label_source_engine.resolve_label_source(document, "live:entropy_rms_v1")
    with pytest.raises(labeling_logic.MLModelUnavailableError, match="No usable ML model"):
        label_source_engine.resolve_label_source(document, source_id)
    assert document.label_source_cache == {}
