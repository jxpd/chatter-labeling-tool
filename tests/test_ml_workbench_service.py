# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Tests for the UI-independent ML Workbench service."""

from __future__ import annotations

import json
import pickle
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from labeling_tool.io.annotation_json import (  # noqa: E402
    export_label_tracks_to_annotation_json,
)
from labeling_tool.label_schema import (  # noqa: E402
    ENGAGEMENT_OUTSIDE_MATERIAL,
    ENGAGEMENT_STEADY,
    STABILITY_NA,
    STABILITY_STABLE,
)
from labeling_tool.ml.feature_catalog import PRELABEL_FEATURE_NAMES
from labeling_tool.ml.model_gate import (  # noqa: E402
    ModelTrustError,
    add_model_to_manifest,
    collect_runtime_versions,
)
from labeling_tool.services import (  # noqa: E402
    ml_workbench_service,
)
from labeling_tool.services.ml_workbench_service import (  # noqa: E402
    WorkbenchValidationError,
    activate_model,
    approve_model,
    audit_training_data,
    build_permutation_importance_request,
    build_training_sample_rate_resolution,
    build_training_request,
    describe_temporal_resolution,
    ensure_model_activatable,
    describe_window_geometry,
    discover_training_labelers,
    discover_training_machines,
    evaluate_model_approval_gates,
    list_models,
    load_feature_scatter_data,
    persist_training_sample_rate_resolutions,
    read_model_details,
    run_training,
    TrainingRequest,
    UnresolvedSampleRateGroup,
    write_run_record,
)


class _Classifier:
    classes_ = np.array([0, 1, 2], dtype=int)
    feature_importances_ = np.zeros(len(PRELABEL_FEATURE_NAMES), dtype=float)
    feature_importances_[0] = 1.0

    def predict(self, X):
        return np.zeros(len(X), dtype=int)


def _write_bundle(path: Path, **updates) -> str:
    bundle = {
        "model": _Classifier(),
        "model_type": "rf_only",
        "prediction_scope": "stability_only",
        "created_at": "2026-07-23T12:00:00",
        "feature_names": list(PRELABEL_FEATURE_NAMES),
        "feature_schema_version": 9,
        "runtime_versions": collect_runtime_versions(),
        "trained_label_ids": [0, 1, 2],
        "label_names": {
            0: "Chatter",
            1: "Stable",
            2: "Stability Transition",
        },
        "validation_metrics": {"balanced_accuracy": 0.75},
        "classifier_training": {"strategy": "configured"},
        "config": {
            "target_mode": "stability_only",
            "selected_feature_names": list(PRELABEL_FEATURE_NAMES),
        },
    }
    bundle.update(updates)
    path.write_bytes(pickle.dumps(bundle))
    return str(path)


def test_build_training_request_threads_minority_settings(tmp_path: Path) -> None:
    """The GUI's minority-class selection reaches the bundle config."""
    labels_dir = tmp_path / "labels"
    data_dir = tmp_path / "data"
    labels_dir.mkdir()
    data_dir.mkdir()

    request = build_training_request(
        labels_dir=str(labels_dir),
        data_dir=str(data_dir),
        model_path=str(tmp_path / "model.pkl"),
        target_mode="hierarchical_2plus3",
        minority_labels="0,2",
        minority_boost=1.5,
    )

    assert request.config["minority_labels"] == "0,2"
    assert request.config["minority_boost"] == 1.5


def test_build_training_request_threads_transition_policy(tmp_path: Path) -> None:
    """The GUI transition/entry-exit choices reach the bundle config."""
    labels_dir = tmp_path / "labels"
    data_dir = tmp_path / "data"
    labels_dir.mkdir()
    data_dir.mkdir()

    request = build_training_request(
        labels_dir=str(labels_dir),
        data_dir=str(data_dir),
        model_path=str(tmp_path / "model.pkl"),
        target_mode="hierarchical_2plus3",
        transition_target="stable",
        entry_exit_stability="discard",
    )

    assert request.config["transition_target"] == "stable"
    assert request.config["entry_exit_stability"] == "discard"

    # Defaults reproduce the previous behaviour for callers that omit them.
    default_request = build_training_request(
        labels_dir=str(labels_dir),
        data_dir=str(data_dir),
        model_path=str(tmp_path / "model2.pkl"),
        target_mode="hierarchical_2plus3",
    )
    assert default_request.config["transition_target"] == "transition"
    assert default_request.config["entry_exit_stability"] == "include"


def test_build_training_request_minority_defaults_unchanged(tmp_path: Path) -> None:
    """Callers that do not pass minority settings keep the previous behaviour."""
    labels_dir = tmp_path / "labels"
    data_dir = tmp_path / "data"
    labels_dir.mkdir()
    data_dir.mkdir()

    request = build_training_request(
        labels_dir=str(labels_dir),
        data_dir=str(data_dir),
        model_path=str(tmp_path / "model.pkl"),
        target_mode="hierarchical_2plus3",
    )

    assert request.config["minority_labels"] == "2"
    assert request.config["minority_boost"] == 3.0


def test_training_request_round_trip_uses_the_fixed_schema(tmp_path: Path) -> None:
    request = build_training_request(
        labels_dir=str(tmp_path),
        data_dir=str(tmp_path),
        model_path=str(tmp_path / "model.pkl"),
        target_mode="hierarchical_2plus3",
    )

    restored = TrainingRequest.from_payload(request.to_payload())
    assert restored.config["selected_feature_names"] == list(PRELABEL_FEATURE_NAMES)
    assert restored.config["axis"] == "x"
    assert ml_workbench_service.validate_training_request(restored) == restored


def test_shared_test_split_file_reaches_the_training_config(
    tmp_path: Path,
) -> None:
    labels_dir = tmp_path / "labels"
    data_dir = tmp_path / "data"
    labels_dir.mkdir()
    data_dir.mkdir()
    split_path = tmp_path / "shared_split.json"
    split_path.write_text(
        json.dumps(
            {
                "version": 1,
                "measurements": [
                    "Default/Example Mill One/N_2900_AP_1.9.mat",
                    "Example Mill One/n_3000_ap_2.0.mat",
                    "Example Mill One/n_3000_ap_2.0.mat",
                ],
            }
        ),
        encoding="utf-8",
    )

    request = build_training_request(
        labels_dir=str(labels_dir),
        data_dir=str(data_dir),
        model_path=str(tmp_path / "model.pkl"),
        target_mode="stability_only",
        fixed_test_split_path=str(split_path),
    )

    # Keys are reduced to the portable machine/measurement identity and
    # deduplicated, so the same file cannot be pinned twice.
    assert request.config["fixed_test_sources"] == [
        "example mill one/n_2900_ap_1.9.mat",
        "example mill one/n_3000_ap_2.0.mat",
    ]


def test_pinned_split_audit_is_surfaced_from_older_bundles(
    tmp_path: Path,
) -> None:
    # Runs written before the audit moved into the manifest stored it beside
    # the manifest. Those bundles must keep their provenance, otherwise a
    # comparison against a newer run cannot be verified.
    audit = {"matched_measurements": ["example mill one/a.mat"]}
    legacy_path = _write_bundle(tmp_path / "legacy.pkl")
    with open(legacy_path, "rb") as handle:
        bundle = pickle.load(handle)
    bundle["split_manifest"] = {"test": {"windows": 10, "file_count": 1}}
    bundle["fixed_test_split"] = audit
    with open(legacy_path, "wb") as handle:
        pickle.dump(bundle, handle)

    manifest = ml_workbench_service.read_bundle_split_manifest(legacy_path)

    assert manifest["fixed_test_split"] == audit
    assert manifest["test"]["file_count"] == 1


def test_unusable_shared_test_split_file_is_rejected(tmp_path: Path) -> None:
    labels_dir = tmp_path / "labels"
    data_dir = tmp_path / "data"
    labels_dir.mkdir()
    data_dir.mkdir()
    split_path = tmp_path / "shared_split.json"
    split_path.write_text(json.dumps({"version": 1}), encoding="utf-8")

    with pytest.raises(WorkbenchValidationError, match="measurements"):
        build_training_request(
            labels_dir=str(labels_dir),
            data_dir=str(data_dir),
            model_path=str(tmp_path / "model.pkl"),
            target_mode="stability_only",
            fixed_test_split_path=str(split_path),
        )

    with pytest.raises(WorkbenchValidationError, match="not found"):
        build_training_request(
            labels_dir=str(labels_dir),
            data_dir=str(data_dir),
            model_path=str(tmp_path / "model.pkl"),
            target_mode="stability_only",
            fixed_test_split_path=str(tmp_path / "missing.json"),
        )


def test_model_list_reports_active_approved_and_unapproved_states(
    tmp_path: Path,
    monkeypatch,
) -> None:
    approved_path = _write_bundle(tmp_path / "approved.pkl")
    candidate_path = _write_bundle(
        tmp_path / "candidate.pkl",
        created_at="2026-07-23T12:01:00",
    )
    add_model_to_manifest(approved_path, str(tmp_path))
    monkeypatch.setattr(ml_workbench_service, "is_developer_mode", lambda: True)
    monkeypatch.setattr(
        ml_workbench_service,
        "get_ml_model_path",
        lambda: approved_path,
    )

    summaries = {
        summary.path: summary
        for summary in list_models(str(tmp_path))
    }

    assert summaries[approved_path].status == "Active"
    assert summaries[approved_path].trusted is True
    assert summaries[candidate_path].status == "Not approved"
    assert summaries[candidate_path].compatible is True


def test_incompatible_model_is_visible_but_not_approvable(
    tmp_path: Path,
    monkeypatch,
) -> None:
    model_path = _write_bundle(
        tmp_path / "incompatible.pkl",
        runtime_versions={**collect_runtime_versions(), "scikit_learn": "0.1.0"},
    )
    monkeypatch.setattr(ml_workbench_service, "is_developer_mode", lambda: True)
    monkeypatch.setattr(
        ml_workbench_service,
        "get_ml_model_path",
        lambda: str(tmp_path / "other.pkl"),
    )

    summary = list_models(str(tmp_path))[0]

    assert summary.status == "Incompatible"
    assert summary.compatible is False
    with pytest.raises(Exception, match="not compatible"):
        approve_model(
            model_path,
            models_dir=str(tmp_path),
            report_writer=lambda *_args, **_kwargs: ("", ""),
        )


def test_python_version_difference_is_visible_but_model_remains_usable(
    tmp_path: Path,
    monkeypatch,
) -> None:
    model_path = _write_bundle(
        tmp_path / "older-python.pkl",
        runtime_versions={
            **collect_runtime_versions(),
            "python": "3.9.18",
        },
    )
    monkeypatch.setattr(ml_workbench_service, "is_developer_mode", lambda: True)
    monkeypatch.setattr(
        ml_workbench_service,
        "get_ml_model_path",
        lambda: str(tmp_path / "other.pkl"),
    )

    summary = list_models(str(tmp_path))[0]

    assert summary.path == model_path
    assert summary.compatible is True
    assert summary.status == "Not approved"
    assert "does not block loading" in str(summary.compatibility_warning)


def test_model_details_return_metrics_and_features(
    tmp_path: Path,
    monkeypatch,
) -> None:
    model_path = _write_bundle(tmp_path / "model.pkl")
    monkeypatch.setattr(ml_workbench_service, "is_developer_mode", lambda: True)
    monkeypatch.setattr(
        ml_workbench_service,
        "get_ml_model_path",
        lambda: str(tmp_path / "other.pkl"),
    )

    details = read_model_details(model_path)

    assert details.feature_names == PRELABEL_FEATURE_NAMES
    assert details.validation_metrics["balanced_accuracy"] == 0.75
    assert details.trained_label_ids == (0, 1, 2)
    assert details.class_mappings["Output classes"]["2"] == (
        "Stability Transition"
    )
    assert details.classifier_training["strategy"] == "configured"
    assert details.feature_importances["Classifier"][0]["feature"] == "rms"


def test_model_details_restore_persisted_machine_comparison(
    tmp_path: Path,
    monkeypatch,
) -> None:
    model_path = _write_bundle(
        tmp_path / "machine_a__model.pkl",
        machine_scope="machine_a",
    )
    run_path = Path(model_path + ".run.json")
    run_path.write_text(
        json.dumps(
            {
                "result": {
                    "dataset_audit": {"matched_label_files": 8},
                    "baseline_comparison": {
                        "status": "complete",
                        "recommended_for_approval": True,
                    },
                }
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(ml_workbench_service, "is_developer_mode", lambda: True)
    monkeypatch.setattr(
        ml_workbench_service,
        "get_ml_model_path",
        lambda: str(tmp_path / "global.pkl"),
    )

    details = read_model_details(model_path)

    assert details.dataset_audit["matched_label_files"] == 8
    assert details.baseline_comparison["recommended_for_approval"] is True
    assert details.run_record_path == str(run_path)


def test_model_details_reject_legacy_policy_sensitive_comparison(
    tmp_path: Path,
    monkeypatch,
) -> None:
    model_path = _write_bundle(
        tmp_path / "machine_a__discard-model.pkl",
        prediction_scope="hierarchical_2plus3",
        machine_scope="machine_a",
        config={
            "target_mode": "hierarchical_2plus3",
            "selected_feature_names": list(PRELABEL_FEATURE_NAMES),
            "transition_target": "discard",
            "entry_exit_stability": "discard",
        },
    )
    run_path = Path(model_path + ".run.json")
    run_path.write_text(
        json.dumps(
            {
                "request": {
                    "config": {
                        "target_mode": "hierarchical_2plus3",
                    }
                },
                "result": {
                    "baseline_comparison": {
                        "status": "complete",
                        "recommended_for_approval": False,
                        "recommendation_reason": "Obsolete recommendation.",
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(ml_workbench_service, "is_developer_mode", lambda: True)
    monkeypatch.setattr(
        ml_workbench_service,
        "get_ml_model_path",
        lambda: str(tmp_path / "global.pkl"),
    )

    details = read_model_details(model_path)

    assert details.baseline_comparison["status"] == "stale"
    assert details.baseline_comparison["recommended_for_approval"] is None
    assert "recommendation_reason" not in details.baseline_comparison
    assert "predates shared target-policy scoring" in str(
        details.baseline_comparison["reason"]
    )


def test_model_details_keep_policy_aware_discard_comparison(
    tmp_path: Path,
    monkeypatch,
) -> None:
    evaluation_policy = {
        "target_mode": "hierarchical_2plus3",
        "transition_target": "discard",
        "entry_exit_stability": "discard",
    }
    model_path = _write_bundle(
        tmp_path / "machine_a__policy-aware-model.pkl",
        prediction_scope="hierarchical_2plus3",
        machine_scope="machine_a",
        config={
            **evaluation_policy,
            "selected_feature_names": list(PRELABEL_FEATURE_NAMES),
        },
    )
    run_path = Path(model_path + ".run.json")
    run_path.write_text(
        json.dumps(
            {
                "request": {"config": evaluation_policy},
                "result": {
                    "baseline_comparison": {
                        "status": "complete",
                        "recommended_for_approval": True,
                        "evaluation_policy": evaluation_policy,
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(ml_workbench_service, "is_developer_mode", lambda: True)
    monkeypatch.setattr(
        ml_workbench_service,
        "get_ml_model_path",
        lambda: str(tmp_path / "global.pkl"),
    )

    details = read_model_details(model_path)

    assert details.baseline_comparison["status"] == "complete"
    assert details.baseline_comparison["recommended_for_approval"] is True
    assert details.baseline_comparison["evaluation_policy"] == evaluation_policy


def test_model_details_restore_permutation_importance_and_scatter_data(
    tmp_path: Path,
    monkeypatch,
) -> None:
    model_path = _write_bundle(tmp_path / "model.pkl")
    matrix = np.zeros((4, len(PRELABEL_FEATURE_NAMES)))
    matrix[:, 0] = [1.0, 2.0, 3.0, 4.0]
    cache_path = tmp_path / "analysis.npz"
    np.savez_compressed(
        cache_path,
        X=matrix,
        y=np.asarray([0, 1, 2, 1]),
        groups=np.asarray(["a", "b", "c", "d"]),
    )
    scatter_path = tmp_path / "analysis.feature_scatter.npz"
    np.savez_compressed(
        scatter_path,
        X=matrix,
        y=np.asarray([0, 1, 2, 1]),
        groups=np.asarray(
            [
                "Project/Example Station/a.mat",
                "Project/Example Station/b.mat",
                "Project/Example Station/c.mat",
                "Project/Example Station/d.mat",
            ]
        ),
        label_sources=np.asarray([2, 2, 1, 1]),
        review_statuses=np.asarray([3, 3, 1, 0]),
        metadata_json=json.dumps(
            {
                "scope": "permutation_importance_evaluation_subset",
                "evaluation_mode": "validation",
                "split_mode": "operating_condition",
                "total_evaluation_windows": 4,
                "total_evaluation_files": 4,
                "all_evaluation_files": [
                    "Project/Example Station/a.mat",
                    "Project/Example Station/b.mat",
                    "Project/Example Station/c.mat",
                    "Project/Example Station/d.mat",
                ],
                "all_evaluation_label_origin": {
                    "windows": 4,
                    "human_verified_windows": 3,
                    "manual_or_imported_windows": 2,
                    "reviewed_auto_windows": 1,
                    "unreviewed_auto_windows": 1,
                    "unknown_windows": 0,
                },
            }
        ),
    )
    Path(model_path + ".run.json").write_text(
        json.dumps(
            {
                "result": {
                    "analysis_results": [
                        {
                            "analysis_component": "stability",
                            "rows": [
                                {
                                    "feature": "rms",
                                    "importance_mean": 0.4,
                                    "importance_std": 0.1,
                                }
                            ],
                            "dataset_summary": {
                                "cache_path": str(cache_path),
                                "feature_scatter_path": str(scatter_path),
                            },
                        }
                    ]
                }
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(ml_workbench_service, "is_developer_mode", lambda: True)
    monkeypatch.setattr(
        ml_workbench_service,
        "get_ml_model_path",
        lambda: str(tmp_path / "other.pkl"),
    )

    details = read_model_details(model_path)
    scatter = load_feature_scatter_data(
        model_path,
        component="stability",
    )

    assert details.permutation_importances["stability"][0]["feature"] == "rms"
    assert scatter["available"] is True
    assert scatter["feature_names"] == PRELABEL_FEATURE_NAMES
    assert scatter["points"] == 4
    assert (
        scatter["dataset_scope"]
        == "permutation_importance_evaluation_subset"
    )
    assert scatter["evaluation_mode"] == "validation"
    assert scatter["split_mode"] == "operating_condition"
    assert scatter["total_evaluation_files"] == 4
    assert scatter["label_origin"]["human_verified_windows"] == 3
    assert scatter["displayed_files"][0] == "Project/Example Station/a.mat"


def test_model_details_discovers_standalone_permutation_sidecar(
    tmp_path: Path,
    monkeypatch,
) -> None:
    model_path = _write_bundle(tmp_path / "model.pkl")
    csv_path = Path(
        model_path
        + ".permutation_importance.balanced_accuracy-f1_macro.csv"
    )
    csv_path.write_text(
        "feature,importance_mean,importance_std\nrms,0.4,0.1\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(ml_workbench_service, "is_developer_mode", lambda: True)
    monkeypatch.setattr(
        ml_workbench_service,
        "get_ml_model_path",
        lambda: str(tmp_path / "other.pkl"),
    )

    details = read_model_details(model_path)

    assert details.permutation_importances["classifier"][0] == {
        "feature": "rms",
        "importance_mean": 0.4,
        "importance_std": 0.1,
        "rank": 1,
    }


def test_approval_gate_requires_end_to_end_evidence() -> None:
    gate = evaluate_model_approval_gates(_approval_evidence())

    assert gate["passed"] is True


def _approval_evidence() -> dict:
    return {
        "config": {"split_mode": "operating_condition"},
        "test_evaluation": {
            "independent_test": True,
            "probability_calibration": {
                "available": True,
                "expected_calibration_error": 0.05,
                "n_samples": 100,
                "label_ids": [0, 1, 3],
            },
            "decoded_window_metrics": {
                "scored_windows": 100,
                "label_ids": [0, 1, 3],
            },
            "sample_pipeline_evaluation": {
                "available": True,
                "strict_metrics": {
                    "scored_windows": 100,
                    "balanced_accuracy": 0.85,
                },
                "segment_and_boundary_metrics": {
                    "boundaries": {"match_recall": 0.8},
                    "segments": {
                        "spurious_segments_per_true_segment": 0.2
                    },
                },
            },
        },
    }


def test_approval_gate_rejects_mismatched_calibration_scope() -> None:
    evidence = _approval_evidence()
    evidence["test_evaluation"]["probability_calibration"][
        "n_samples"
    ] = 101

    gate = evaluate_model_approval_gates(evidence)

    assert gate["passed"] is False
    assert gate["checks"]["probability_calibration"] is True
    assert gate["checks"]["probability_calibration_scope"] is False
    assert "probability_calibration_scope" in gate["failures"]


def test_approve_model_enforces_end_to_end_gate(
    tmp_path: Path,
) -> None:
    blocked_path = _write_bundle(tmp_path / "blocked.pkl")
    with pytest.raises(
        WorkbenchValidationError,
        match="painted_sample_metrics",
    ):
        approve_model(
            blocked_path,
            models_dir=str(tmp_path),
            report_writer=lambda *_args, **_kwargs: ("", ""),
        )

    approved_path = _write_bundle(
        tmp_path / "approved-by-evidence.pkl",
        **_approval_evidence(),
    )
    manifest_path = approve_model(
        approved_path,
        models_dir=str(tmp_path),
        report_writer=lambda *_args, **_kwargs: ("", ""),
    )

    assert Path(manifest_path).is_file()


def test_bundle_metadata_is_cached_by_path_mtime_and_size(
    tmp_path: Path,
    monkeypatch,
) -> None:
    model_path = _write_bundle(tmp_path / "cached.pkl")
    monkeypatch.setattr(ml_workbench_service, "is_developer_mode", lambda: True)
    monkeypatch.setattr(
        ml_workbench_service,
        "get_ml_model_path",
        lambda: str(tmp_path / "other.pkl"),
    )
    original_pickle_load = pickle.load
    load_count = 0

    def counting_pickle_load(handle):
        nonlocal load_count
        load_count += 1
        return original_pickle_load(handle)

    monkeypatch.setattr(ml_workbench_service.pickle, "load", counting_pickle_load)

    list_models(str(tmp_path))
    read_model_details(model_path)
    read_model_details(model_path)

    assert load_count == 1


def test_training_request_uses_curated_file_split_and_selected_groups(
    tmp_path: Path,
) -> None:
    labels_dir = tmp_path / "labels"
    data_dir = tmp_path / "data"
    labels_dir.mkdir()
    data_dir.mkdir()

    request = build_training_request(
        labels_dir=str(labels_dir),
        data_dir=str(data_dir),
        model_path=str(tmp_path / "model.pkl"),
        target_mode="hierarchical_2plus3",
    )

    assert request.operation == "train"
    assert request.config["split_mode"] == "operating_condition"
    assert request.config["selected_feature_names"]
    assert request.config["seq_decode_mode"] == "viterbi"
    assert request.config["window_revs"] == 4.0
    assert request.config["min_window_samples"] == 512
    assert request.config["max_window_samples"] == 4096
    assert request.config["step_ratio"] == 0.5
    assert request.file_eligibility == "all"
    assert request.labeler_ids == ()


def test_training_request_normalizes_gui_selection_policy(
    tmp_path: Path,
) -> None:
    labels_dir = tmp_path / "labels"
    data_dir = tmp_path / "data"
    labels_dir.mkdir()
    data_dir.mkdir()

    request = build_training_request(
        labels_dir=str(labels_dir),
        data_dir=str(data_dir),
        model_path=str(tmp_path / "model.pkl"),
        target_mode="stability_only",
        file_eligibility="relevant_and_usable",
        labeler_ids=("Labeler-b", "labeler-a", "labeler-b"),
    )

    assert request.file_eligibility == "relevant_and_usable"
    assert request.labeler_ids == ("labeler-a", "labeler-b")
    assert request.to_payload()["labeler_ids"] == ("labeler-a", "labeler-b")


def test_training_request_applies_and_validates_windowing_controls(
    tmp_path: Path,
) -> None:
    labels_dir = tmp_path / "labels"
    data_dir = tmp_path / "data"
    labels_dir.mkdir()
    data_dir.mkdir()

    request = build_training_request(
        labels_dir=str(labels_dir),
        data_dir=str(data_dir),
        model_path=str(tmp_path / "model.pkl"),
        target_mode="stability_only",
        window_revs=2.5,
        min_window_samples=256,
        max_window_samples=2048,
        window_overlap_percent=75.0,
    )

    assert request.config["window_revs"] == 2.5
    assert request.config["min_window_samples"] == 256
    assert request.config["max_window_samples"] == 2048
    assert request.config["step_ratio"] == 0.25

    with pytest.raises(
        WorkbenchValidationError,
        match="Maximum window size",
    ):
        build_training_request(
            labels_dir=str(labels_dir),
            data_dir=str(data_dir),
            model_path=str(tmp_path / "invalid.pkl"),
            target_mode="stability_only",
            min_window_samples=4096,
            max_window_samples=512,
        )


def test_training_request_supports_fixed_hop_and_temporal_controls(
    tmp_path: Path,
) -> None:
    labels_dir = tmp_path / "labels"
    data_dir = tmp_path / "data"
    labels_dir.mkdir()
    data_dir.mkdir()

    request = build_training_request(
        labels_dir=str(labels_dir),
        data_dir=str(data_dir),
        model_path=str(tmp_path / "model.pkl"),
        target_mode="hierarchical_2plus3",
        prediction_spacing_mode="fixed_ms",
        prediction_spacing_ms=5.0,
        sequence_decoding_mode="smooth",
        probability_smoothing_windows=3,
        minimum_decoded_run_ms=12.0,
    )

    assert request.config["target_step_duration_ms"] == 5.0
    assert request.config["seq_decode_enabled"] is True
    assert request.config["seq_decode_mode"] == "smooth"
    assert request.config["seq_proba_smooth_windows"] == 3
    assert request.config["seq_min_run_duration_ms"] == 12.0

    geometry = describe_window_geometry(
        sample_rate_hz=51_200.0,
        rpm=6_000.0,
        prediction_spacing_mode="fixed_ms",
        prediction_spacing_ms=5.0,
    )
    temporal = describe_temporal_resolution(
        geometry,
        sequence_decoding_mode="smooth",
        probability_smoothing_windows=3,
        minimum_decoded_run_ms=12.0,
    )

    assert geometry.window_samples == 2048
    assert geometry.step_samples == 256
    assert geometry.step_duration_ms == pytest.approx(5.0)
    assert geometry.effective_overlap_percent == pytest.approx(87.5)
    assert temporal.evidence_support_duration_ms == pytest.approx(50.0)
    assert temporal.minimum_run_windows == 3
    assert temporal.minimum_decoded_run_duration_ms == pytest.approx(15.0)


def test_training_request_rejects_invalid_temporal_controls(
    tmp_path: Path,
) -> None:
    labels_dir = tmp_path / "labels"
    data_dir = tmp_path / "data"
    labels_dir.mkdir()
    data_dir.mkdir()

    with pytest.raises(
        WorkbenchValidationError,
        match="odd value",
    ):
        build_training_request(
            labels_dir=str(labels_dir),
            data_dir=str(data_dir),
            model_path=str(tmp_path / "model.pkl"),
            target_mode="stability_only",
            probability_smoothing_windows=2,
        )


def test_training_request_applies_rf_and_svm_algorithm_controls(
    tmp_path: Path,
) -> None:
    labels_dir = tmp_path / "labels"
    data_dir = tmp_path / "data"
    labels_dir.mkdir()
    data_dir.mkdir()

    rf_request = build_training_request(
        labels_dir=str(labels_dir),
        data_dir=str(data_dir),
        model_path=str(tmp_path / "rf.pkl"),
        target_mode="stability_only",
        model_type="rf_only",
        algorithm_params={
            "rf_n_estimators": 250,
            "rf_max_depth": 18,
            "rf_min_samples_split": 4,
            "rf_min_samples_leaf": 3,
            "rf_max_features": 0.8,
            "rf_bootstrap": False,
            "rf_class_weight": "balanced",
            "rf_hyperparam_search": False,
        },
    )
    svm_request = build_training_request(
        labels_dir=str(labels_dir),
        data_dir=str(data_dir),
        model_path=str(tmp_path / "svm.pkl"),
        target_mode="hierarchical_2plus3",
        model_type="svm",
        algorithm_params={
            "svm_kernel": "linear",
            "svm_c": 2.5,
            "svm_gamma": "auto",
            "svm_degree": 4,
            "svm_class_weight": None,
            "svm_hyperparam_search": False,
            "calibration_method": "sigmoid",
            "calibration_min_samples": 20,
        },
    )

    assert rf_request.config["rf_n_estimators"] == 250
    assert rf_request.config["rf_max_depth"] == 18
    assert rf_request.config["rf_bootstrap"] is False
    assert rf_request.config["rf_hyperparam_search"] is False
    assert svm_request.model_type == "svm"
    assert svm_request.config["svm_kernel"] == "linear"
    assert svm_request.config["svm_c"] == 2.5
    assert svm_request.config["svm_hyperparam_search"] is False
    assert svm_request.config["rf_calibration_min_samples"] == 20


def test_training_request_rejects_invalid_algorithm_parameters(
    tmp_path: Path,
) -> None:
    labels_dir = tmp_path / "labels"
    data_dir = tmp_path / "data"
    labels_dir.mkdir()
    data_dir.mkdir()

    with pytest.raises(WorkbenchValidationError, match="SVM C"):
        build_training_request(
            labels_dir=str(labels_dir),
            data_dir=str(data_dir),
            model_path=str(tmp_path / "svm.pkl"),
            target_mode="stability_only",
            model_type="svm",
            algorithm_params={"svm_c": 0},
        )


@pytest.mark.parametrize("outdated_names", [[], ["rms", "zcr"], list(reversed(PRELABEL_FEATURE_NAMES))])
def test_training_request_rejects_old_feature_configurations(tmp_path: Path, outdated_names) -> None:
    request = build_training_request(
        labels_dir=str(tmp_path),
        data_dir=str(tmp_path),
        model_path=str(tmp_path / "model.pkl"),
        target_mode="stability_only",
    )
    request = replace(request, config={**request.config, "selected_feature_names": outdated_names})

    with pytest.raises(WorkbenchValidationError, match="unsupported feature set"):
        ml_workbench_service.validate_training_request(request)


def test_machine_discovery_and_multi_machine_default_filename(
    tmp_path: Path,
) -> None:
    labels_dir = tmp_path / "labels"
    data_dir = tmp_path / "data"
    labels_dir.mkdir()
    data_dir.mkdir()
    for index, machine in enumerate(
        ("Machine B", "Machine A", "Machine A"),
        start=1,
    ):
        (labels_dir / f"{index}.json").write_text(
            json.dumps(
                {"measurement": {"machine_name": machine}}
            ),
            encoding="utf-8",
        )

    machines = discover_training_machines(str(labels_dir))
    request = build_training_request(
        labels_dir=str(labels_dir),
        data_dir=str(data_dir),
        model_path=None,
        target_mode="hierarchical_2plus3",
        model_type="svm",
        machine_scopes=("Machine B", "Machine A"),
    )

    assert [
        (option.slug, option.display_name, option.label_file_count)
        for option in machines
    ] == [
        ("machine_a", "Machine A", 2),
        ("machine_b", "Machine B", 1),
    ]
    assert request.machine_scope == "multiple"
    assert request.machine_scopes == ("machine_a", "machine_b")
    assert Path(request.model_path).name.startswith(
        "ml_model-svm-hierarchical_2plus3-"
        "machines-machine_a+machine_b-"
    )


def test_machine_discovery_separates_equal_aliases_by_project(
    tmp_path: Path,
) -> None:
    labels_dir = tmp_path / "labels"
    data_dir = tmp_path / "data"
    labels_dir.mkdir()
    data_dir.mkdir()
    for index, project in enumerate(("Project A", "Project B"), start=1):
        (labels_dir / f"{index}.json").write_text(
            json.dumps(
                {
                    "project_key": project.lower().replace(" ", "-"),
                    "measurement": {
                        "machine_name": "Machine A",
                        "relative_source_path": (
                            f"{project}/Machine A/{index}.mat"
                        ),
                    },
                }
            ),
            encoding="utf-8",
        )

    machines = discover_training_machines(str(labels_dir))

    assert [option.slug for option in machines] == [
        "project-a/machine_a",
        "project-b/machine_a",
    ]
    assert [option.project_key for option in machines] == [
        "project-a",
        "project-b",
    ]
    request = build_training_request(
        labels_dir=str(labels_dir),
        data_dir=str(data_dir),
        model_path=None,
        target_mode="stability_only",
        machine_scope="project-a/machine_a",
    )
    assert "machine-project-a__machine_a-" in Path(request.model_path).name


def test_labeler_discovery_counts_each_annotation_file_once(
    tmp_path: Path,
) -> None:
    labels_dir = tmp_path / "labels"
    labels_dir.mkdir()
    (labels_dir / "one.json").write_text(
        json.dumps(
            {
                "label_sets": [
                    {"labeler_id": "Labeler-a"},
                    {"labeler_id": "Labeler-b"},
                ]
            }
        ),
        encoding="utf-8",
    )
    (labels_dir / "two.json").write_text(
        json.dumps(
            {
                "label_sets": [
                    {"labeler_id": "labeler-a"},
                    {"labeler_id": "labeler-a"},
                ]
            }
        ),
        encoding="utf-8",
    )

    labelers = discover_training_labelers(str(labels_dir))

    assert [
        (option.labeler_id, option.label_file_count)
        for option in labelers
    ] == [("labeler-a", 2), ("labeler-b", 1)]


def test_training_execution_delegates_and_never_approves_or_activates(
    tmp_path: Path,
) -> None:
    labels_dir = tmp_path / "labels"
    data_dir = tmp_path / "data"
    labels_dir.mkdir()
    data_dir.mkdir()
    model_path = tmp_path / "model.pkl"
    request = build_training_request(
        labels_dir=str(labels_dir),
        data_dir=str(data_dir),
        model_path=str(model_path),
        target_mode="stability_only",
        run_analysis_after_training=False,
    )
    calls: dict[str, object] = {}

    def trainer(**kwargs):
        calls["trainer"] = kwargs
        model_path.write_bytes(b"complete-model")
        return {"validation_metrics": {"macro_f1": 0.8}}

    result = run_training(
        request,
        trainer=trainer,
        report_writer=lambda path: (path + ".metrics.json", path + ".md"),
    )

    assert result.validation_metrics["macro_f1"] == 0.8
    assert calls["trainer"]["cfg"].split_mode == "operating_condition"
    assert not (tmp_path / "model_manifest.json").exists()
    persisted = pickle.loads(model_path.read_bytes())
    assert persisted["machine_scope"] == "global"
    assert persisted["machine_scopes"] == []


def test_run_training_threads_and_persists_sample_rate_provenance(
    tmp_path: Path,
) -> None:
    labels_dir = tmp_path / "labels"
    data_dir = tmp_path / "data"
    labels_dir.mkdir()
    data_dir.mkdir()
    model_path = tmp_path / "model.pkl"
    group = UnresolvedSampleRateGroup(
        machine_slug="example_mill_one",
        machine_name="Example Mill One",
        selected_label_sets=1,
        unique_measurements=1,
        label_files=("label.json",),
        suggested_sample_rate_hz=5_120.0,
        suggestion_source="measurement_metadata_default",
    )
    resolution = build_training_sample_rate_resolution(
        group,
        sample_rate_hz=5_120.0,
        persistence="run_only",
        confirmed_at_utc="2026-08-16T12:00:00+00:00",
    )
    request = build_training_request(
        labels_dir=str(labels_dir),
        data_dir=str(data_dir),
        model_path=str(model_path),
        target_mode="stability_only",
        sample_rate_resolutions=(resolution,),
        run_analysis_after_training=False,
    )
    trainer_arguments: dict[str, object] = {}

    def trainer(**kwargs):
        trainer_arguments.update(kwargs)
        return {
            "validation_metrics": {"macro_f1": 0.8},
            "dataset": {"records": []},
        }

    run_training(
        request,
        trainer=trainer,
        report_writer=lambda path: (path + ".metrics.json", path + ".md"),
    )

    expected = [
        {
            "machine_slug": "example_mill_one",
            "machine_name": "Example Mill One",
            "sample_rate_hz": 5_120.0,
            "source": "training_confirmed_run_default",
            "persistence": "run_only",
            "confirmed": True,
            "confirmed_at_utc": "2026-08-16T12:00:00+00:00",
            "suggestion_source": "measurement_metadata_default",
            "suggested_sample_rate_hz": 5_120.0,
        }
    ]
    assert trainer_arguments["sample_rate_resolutions"] == expected
    persisted = pickle.loads(model_path.read_bytes())
    assert persisted["sample_rate_resolutions"] == expected
    assert persisted["dataset"]["sample_rate_resolutions"] == expected


def test_machine_training_audit_filters_annotations_by_scope(
    tmp_path: Path,
    monkeypatch,
) -> None:
    labels_dir = tmp_path / "labels"
    data_dir = tmp_path / "data"
    labels_dir.mkdir()
    data_dir.mkdir()
    for machine in ("Machine A", "Machine B"):
        (labels_dir / f"{machine}.json").write_text(
            json.dumps(
                {
                    "measurement": {
                        "machine_name": machine,
                        "sample_count": 1_000,
                        "sample_rate_hz": {"nominal": 1_000},
                        "spindle_rpm": {"nominal": 6_000},
                    }
                }
            ),
            encoding="utf-8",
        )
    monkeypatch.setattr(
        ml_workbench_service,
        "load_flat_labels_from_annotation_json",
        lambda *_args: (
            np.ones(1_000, dtype=int),
            np.ones(1_000, dtype=float),
        ),
    )
    monkeypatch.setattr(
        ml_workbench_service,
        "compute_window_params",
        lambda *_args: (100, 50),
    )
    request = build_training_request(
        labels_dir=str(labels_dir),
        data_dir=str(data_dir),
        model_path=str(tmp_path / "machine_a__model.pkl"),
        target_mode="stability_only",
        machine_scope="Machine A",
        run_analysis_after_training=False,
    )

    audit = audit_training_data(request)

    assert request.machine_scope == "machine_a"
    assert request.machine_scopes == ("machine_a",)
    assert audit.scanned_label_files == 2
    assert audit.matched_label_files == 1
    assert audit.class_window_counts == {"1": 18}
    assert audit.warnings


def test_training_audit_explains_incomplete_metadata_and_recovery(
    tmp_path: Path,
) -> None:
    labels_dir = tmp_path / "labels"
    data_dir = tmp_path / "data"
    labels_dir.mkdir()
    data_dir.mkdir()
    (labels_dir / "missing-count-and-rate.json").write_text(
        json.dumps(
            {
                "measurement": {
                    "machine_name": "Machine A",
                    "spindle_rpm": {"nominal": 6_000},
                }
            }
        ),
        encoding="utf-8",
    )
    (labels_dir / "missing-rate-and-rpm.json").write_text(
        json.dumps(
            {
                "measurement": {
                    "machine_name": "Machine A",
                    "sample_count": 1_000,
                }
            }
        ),
        encoding="utf-8",
    )
    (labels_dir / "unreadable.json").write_text(
        "{not valid JSON",
        encoding="utf-8",
    )
    request = build_training_request(
        labels_dir=str(labels_dir),
        data_dir=str(data_dir),
        model_path=str(tmp_path / "machine_a__model.pkl"),
        target_mode="stability_only",
        machine_scope="Machine A",
        run_analysis_after_training=False,
    )

    audit = audit_training_data(request)
    warning_text = "\n".join(audit.warnings)

    assert audit.scanned_label_files == 3
    assert audit.matched_label_files == 2
    assert "2 matching annotation files were omitted" in warning_text
    assert (
        "1 missing sample count, 2 missing sample rate, 1 missing RPM"
        in warning_text
    )
    assert (
        "missing-count-and-rate.json (sample count, sample rate)"
        in warning_text
    )
    assert (
        "missing-rate-and-rpm.json (sample rate, RPM)"
        in warning_text
    )
    assert "does not automatically exclude them from training" in warning_text
    assert "resolves RPM from the encoder signal when present" in warning_text
    assert "nothing is guessed" in warning_text
    assert "Complete dataset manifest > skipped_records" in warning_text
    assert "unreadable.json (annotation JSON could not be read:" in warning_text
    assert "Stable (class 1)" in warning_text
    assert "Class 1 has" not in warning_text


def test_training_audit_groups_and_applies_confirmed_machine_sample_rates(
    tmp_path: Path,
    monkeypatch,
) -> None:
    labels_dir = tmp_path / "labels"
    data_dir = tmp_path / "data"
    labels_dir.mkdir()
    data_dir.mkdir()
    for index in range(2):
        (labels_dir / f"machine-a-{index}.json").write_text(
            json.dumps(
                {
                    "measurement": {
                        "machine_name": "Machine A",
                        "relative_source_path": (
                            f"project/Machine A/file-{index}.mat"
                        ),
                        "source_checksum_sha256": f"checksum-{index}",
                        "sample_count": 1_000,
                        "spindle_rpm": {"nominal": 6_000},
                    }
                }
            ),
            encoding="utf-8",
        )
    (labels_dir / "machine-a-resolved.json").write_text(
        json.dumps(
            {
                "measurement": {
                    "machine_name": "Machine A",
                    "relative_source_path": (
                        "project/Machine A/resolved.mat"
                    ),
                    "source_checksum_sha256": "checksum-resolved",
                    "sample_count": 1_000,
                    "sample_rate_hz": {"nominal": 5_120.0},
                    "spindle_rpm": {"nominal": 6_000},
                }
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        ml_workbench_service,
        "get_machine_default_sample_rate_hz",
        lambda: 4_800.0,
    )
    monkeypatch.setattr(
        ml_workbench_service,
        "get_sample_rate",
        lambda _machine, _filename, default_rate=None,
        default_source="Default", return_source=False, **_kwargs: (
            (default_rate, default_source)
            if return_source and default_rate is not None
            else (None, None)
            if return_source
            else default_rate
        ),
    )
    monkeypatch.setattr(
        ml_workbench_service,
        "load_flat_labels_from_annotation_json",
        lambda *_args, **_kwargs: (
            np.ones(1_000, dtype=int),
            np.ones(1_000, dtype=float),
        ),
    )
    request = build_training_request(
        labels_dir=str(labels_dir),
        data_dir=str(data_dir),
        model_path=str(tmp_path / "model.pkl"),
        target_mode="stability_only",
        run_analysis_after_training=False,
    )

    unresolved_audit = audit_training_data(request)

    assert len(unresolved_audit.unresolved_sample_rate_groups) == 1
    group = unresolved_audit.unresolved_sample_rate_groups[0]
    assert group.machine_slug == "project/machine_a"
    assert group.machine_name == "Machine A"
    assert group.selected_label_sets == 2
    assert group.unique_measurements == 2
    assert group.suggested_sample_rate_hz == 5_120.0
    assert group.suggestion_source == "selected_machine_consensus"
    assert "Training is blocked" in "\n".join(unresolved_audit.warnings)

    resolution = build_training_sample_rate_resolution(
        group,
        sample_rate_hz=5_000.0,
        persistence="run_only",
        confirmed_at_utc="2026-08-16T12:00:00+00:00",
    )
    resolved_request = replace(
        request,
        sample_rate_resolutions=(resolution,),
    )
    resolved_audit = audit_training_data(resolved_request)

    assert resolved_audit.unresolved_sample_rate_groups == ()
    assert resolved_audit.estimated_windows > 0
    round_trip = TrainingRequest.from_payload(resolved_request.to_payload())
    assert round_trip.sample_rate_resolutions == (resolution,)


def test_permanent_training_sample_rate_confirmation_writes_machine_default(
    monkeypatch,
) -> None:
    group = UnresolvedSampleRateGroup(
        machine_slug="public-benchmark/machine_a",
        machine_name="Machine A",
        selected_label_sets=4,
        unique_measurements=3,
        label_files=("one.json", "two.json"),
        suggested_sample_rate_hz=5_120.0,
        suggestion_source="measurement_metadata_default",
    )
    resolution = build_training_sample_rate_resolution(
        group,
        sample_rate_hz=5_120.0,
        persistence="machine_default",
        confirmed_at_utc="2026-08-16T12:00:00+00:00",
    )
    writes: list[tuple[str, str, float, dict[str, object]]] = []
    monkeypatch.setattr(
        ml_workbench_service,
        "set_machine_default_value",
        lambda machine, field, value, **kwargs: (
            writes.append((machine, field, value, kwargs))
            or {"machine_key": machine, "value": value}
        ),
    )

    results = persist_training_sample_rate_resolutions((resolution,))

    assert writes == [
        (
            "Machine A",
            "sample_rate",
            5_120.0,
            {"project_key": "public-benchmark"},
        )
    ]
    assert results == ({"machine_key": "Machine A", "value": 5_120.0},)


def test_training_audit_resolves_missing_rpm_via_machine_default(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """A file lacking nominal RPM is no longer flagged when the machine has a
    per-machine default. The fast audit resolves this cheaply (no file load)."""
    labels_dir = tmp_path / "labels"
    data_dir = tmp_path / "data"
    labels_dir.mkdir()
    data_dir.mkdir()
    (labels_dir / "no-rpm.json").write_text(
        json.dumps(
            {
                "measurement": {
                    "machine_name": "Machine A",
                    "sample_count": 1_000,
                    "sample_rate_hz": {"nominal": 1_000},
                }
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        ml_workbench_service,
        "get_spindle_speed",
        lambda machine, filename, *a, **k: 6_000.0 if machine == "Machine A" else None,
    )
    monkeypatch.setattr(
        ml_workbench_service,
        "load_flat_labels_from_annotation_json",
        lambda *a, **k: (np.ones(1_000, dtype=int), np.ones(1_000, dtype=float)),
    )
    monkeypatch.setattr(
        ml_workbench_service,
        "compute_window_params",
        lambda *a, **k: (100, 50),
    )
    request = build_training_request(
        labels_dir=str(labels_dir),
        data_dir=str(data_dir),
        model_path=str(tmp_path / "model.pkl"),
        target_mode="stability_only",
        machine_scope="Machine A",
        run_analysis_after_training=False,
    )

    audit = audit_training_data(request)
    warning_text = "\n".join(audit.warnings)

    assert audit.matched_label_files == 1
    # RPM resolved from the machine default, so it is not reported as missing ...
    assert "missing RPM" not in warning_text
    # ... and windows are estimated instead of the file being omitted.
    assert audit.class_window_counts


def test_training_audit_applies_tag_and_labeler_filters_and_reports_duplicates(
    tmp_path: Path,
    monkeypatch,
) -> None:
    labels_dir = tmp_path / "labels"
    data_dir = tmp_path / "data"
    labels_dir.mkdir()
    data_dir.mkdir()

    def write_annotation(
        name: str,
        *,
        labeler_id: str,
        file_tags: list[str],
        checksum: str,
    ) -> None:
        (labels_dir / f"{name}.json").write_text(
            json.dumps(
                {
                    "measurement": {
                        "machine_name": "Machine A",
                        "sample_count": 1_000,
                        "sample_rate_hz": {"nominal": 1_000},
                        "spindle_rpm": {"nominal": 6_000},
                        "source_checksum_sha256": checksum,
                    },
                    "label_sets": [
                        {
                            "labeler_id": labeler_id,
                            "file_tags": file_tags,
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )

    write_annotation(
        "user-two-shared",
        labeler_id="user-two",
        file_tags=["relevant", "usable"],
        checksum="shared",
    )
    write_annotation(
        "labeler-b-shared",
        labeler_id="labeler-b",
        file_tags=["relevant", "usable"],
        checksum="shared",
    )
    write_annotation(
        "user-two-unusable",
        labeler_id="user-two",
        file_tags=["relevant", "unusable"],
        checksum="unusable",
    )
    write_annotation(
        "other",
        labeler_id="other",
        file_tags=["relevant", "usable"],
        checksum="other",
    )
    monkeypatch.setattr(
        ml_workbench_service,
        "load_flat_labels_from_annotation_json",
        lambda *_args, **_kwargs: (
            np.ones(1_000, dtype=int),
            np.ones(1_000, dtype=float),
        ),
    )
    request = build_training_request(
        labels_dir=str(labels_dir),
        data_dir=str(data_dir),
        model_path=str(tmp_path / "model.pkl"),
        target_mode="stability_only",
        file_eligibility="relevant_and_usable",
        labeler_ids=("user-two", "labeler-b"),
    )

    audit = audit_training_data(request)

    assert audit.scanned_label_files == 4
    assert audit.matched_label_files == 2
    assert audit.excluded_by_file_eligibility == 1
    assert audit.excluded_by_labeler == 1
    assert audit.selected_labeler_ids == ("labeler-b", "user-two")
    assert audit.labeler_ids_used == ("labeler-b", "user-two")
    assert audit.duplicate_measurements == 1
    assert audit.selected_label_sets == 2
    assert audit.unique_measurements == 1
    assert audit.class_file_counts == {"1": 1}
    assert audit.window_geometry is not None
    assert audit.window_geometry.files_evaluated == 1
    assert "Only 1 independent source measurement" in "\n".join(
        audit.warnings
    )
    assert "does not reconcile labeler disagreements" in "\n".join(
        audit.warnings
    )


def test_training_audit_reconstructs_flat_labels_for_selected_labeler(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Regression: the fast audit must reconstruct flat labels under a labeler filter.

    For the non-track-aware target modes the audit calls
    ``load_flat_labels_from_annotation_json(..., labeler_id=...)``. When the
    loader did not accept ``labeler_id`` every selected file failed with
    ``TypeError: ... unexpected keyword argument 'labeler_id'`` and was reported
    as "labels could not be reconstructed", leaving zero estimated windows.

    The other audit tests replace the loader with a stub that swallows
    ``**kwargs``, so they cannot catch a signature regression. This one runs the
    real loader end to end with a selected labeler.
    """
    data_root = tmp_path / "measurement_data"
    measurement_path = data_root / "Project A" / "Machine A" / "measurement.mat"
    measurement_path.parent.mkdir(parents=True)
    measurement_path.write_bytes(b"real measurement bytes")
    labels_dir = tmp_path / "labels"

    n_samples = 1_000
    engagement = np.full(n_samples, ENGAGEMENT_STEADY, dtype=int)
    engagement[:100] = ENGAGEMENT_OUTSIDE_MATERIAL
    stability = np.full(n_samples, STABILITY_STABLE, dtype=int)
    stability[:100] = STABILITY_NA
    confidence = np.ones(n_samples, dtype=float)
    export_label_tracks_to_annotation_json(
        str(measurement_path),
        "Machine A",
        6_000.0,
        engagement=engagement,
        engagement_confidence=confidence,
        stability=stability,
        stability_confidence=confidence,
        fs=1_000.0,
        output_dir=str(labels_dir),
        labeler_id="user-two",
        data_dir=str(data_root),
        file_tags=["relevant", "usable"],
    )

    monkeypatch.setattr(
        ml_workbench_service,
        "compute_window_params",
        lambda *_args: (100, 50),
    )
    request = build_training_request(
        labels_dir=str(labels_dir),
        data_dir=str(data_root),
        model_path=str(tmp_path / "model.pkl"),
        target_mode="stability_only",
        labeler_ids=("user-two",),
        run_analysis_after_training=False,
    )

    audit = audit_training_data(request)
    warning_text = "\n".join(audit.warnings)

    assert audit.matched_label_files == 1
    assert audit.labeler_ids_used == ("user-two",)
    # The real loader accepts labeler_id, so the file is reconstructed ...
    assert "could not be reconstructed" not in warning_text
    assert "labeler_id" not in warning_text
    # ... and its stable region yields training windows instead of being skipped.
    assert audit.class_window_counts


def test_training_audit_reports_effective_window_geometry(
    tmp_path: Path,
    monkeypatch,
) -> None:
    labels_dir = tmp_path / "labels"
    data_dir = tmp_path / "data"
    labels_dir.mkdir()
    data_dir.mkdir()
    measurements = (
        ("low-rate", 5_120, 6_000),
        ("high-rate", 51_200, 60_000),
    )
    for name, sample_rate, sample_count in measurements:
        (labels_dir / f"{name}.json").write_text(
            json.dumps(
                {
                    "measurement": {
                        "machine_name": "Machine A",
                        "sample_count": sample_count,
                        "sample_rate_hz": {"nominal": sample_rate},
                        "spindle_rpm": {"nominal": 6_000},
                    }
                }
            ),
            encoding="utf-8",
        )

    monkeypatch.setattr(
        ml_workbench_service,
        "load_flat_labels_from_annotation_json",
        lambda _path, sample_count, _fs: (
            np.ones(sample_count, dtype=int),
            np.ones(sample_count, dtype=float),
        ),
    )
    request = build_training_request(
        labels_dir=str(labels_dir),
        data_dir=str(data_dir),
        model_path=str(tmp_path / "model.pkl"),
        target_mode="stability_only",
    )

    audit = audit_training_data(request)
    geometry = audit.window_geometry

    assert geometry is not None
    assert geometry.files_evaluated == 2
    assert geometry.window_samples_min == 512
    assert geometry.window_samples_median == 1280.0
    assert geometry.window_samples_max == 2048
    assert geometry.window_duration_ms_min == pytest.approx(40.0)
    assert geometry.window_duration_ms_median == pytest.approx(70.0)
    assert geometry.window_duration_ms_max == pytest.approx(100.0)
    assert geometry.step_duration_ms_median == pytest.approx(35.0)
    assert geometry.effective_revolutions_median == pytest.approx(7.0)
    assert geometry.minimum_clamped_files == 1
    assert geometry.maximum_clamped_files == 0
    assert geometry.prediction_spacing_mode == "overlap"
    assert geometry.sequence_decoding_mode == "viterbi"
    assert geometry.probability_smoothing_windows == 3
    assert geometry.minimum_decoded_run_ms_median == pytest.approx(70.0)
    assert geometry.evidence_support_ms_median == pytest.approx(140.0)


def test_machine_activation_requires_matching_bundle_scope(
    tmp_path: Path,
    monkeypatch,
) -> None:
    model_path = _write_bundle(
        tmp_path / "machine_a__model.pkl",
        machine_scope="machine_a",
    )
    add_model_to_manifest(model_path, str(tmp_path))
    monkeypatch.setattr(
        ml_workbench_service,
        "is_model_trusted",
        lambda _path: True,
    )
    selected: dict[str, str] = {}
    monkeypatch.setattr(
        ml_workbench_service,
        "set_ml_model_path_for_machine",
        lambda scope, path: selected.update(
            {"scope": scope, "path": path}
        )
        or path,
    )

    activate_model(model_path, machine_scope="machine_a")

    assert selected["scope"] == "machine_a"
    with pytest.raises(WorkbenchValidationError, match="not 'machine_b'"):
        activate_model(model_path, machine_scope="machine_b")


def test_scope_mismatch_is_reported_but_can_be_waived(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """A cross-machine assignment is describable and may be confirmed."""

    model_path = _write_bundle(
        tmp_path / "machine_a.pkl",
        machine_scope="machine_a",
    )
    add_model_to_manifest(model_path, str(tmp_path))
    monkeypatch.setattr(
        ml_workbench_service,
        "is_model_trusted",
        lambda _path: True,
    )

    mismatch = ml_workbench_service.describe_machine_scope_mismatch(
        model_path,
        "machine_b",
    )
    assert mismatch is not None and "machine_b" in mismatch
    assert (
        ml_workbench_service.describe_machine_scope_mismatch(
            model_path,
            "machine_a",
        )
        is None
    )

    with pytest.raises(WorkbenchValidationError):
        ensure_model_activatable(model_path, machine_scope="machine_b")
    ensure_model_activatable(
        model_path,
        machine_scope="machine_b",
        allow_scope_mismatch=True,
    )


def test_unapproved_model_is_refused_even_when_scope_is_waived(
    tmp_path: Path,
    monkeypatch,
) -> None:
    model_path = _write_bundle(
        tmp_path / "machine_a.pkl",
        machine_scope="machine_a",
    )
    monkeypatch.setattr(
        ml_workbench_service,
        "is_model_trusted",
        lambda _path: False,
    )

    with pytest.raises(ModelTrustError):
        ensure_model_activatable(
            model_path,
            machine_scope="machine_b",
            allow_scope_mismatch=True,
        )


def test_multi_machine_activation_accepts_each_included_scope(
    tmp_path: Path,
    monkeypatch,
) -> None:
    model_path = _write_bundle(
        tmp_path / "machine_group.pkl",
        machine_scope="multiple",
        machine_scopes=["machine_a", "machine_b"],
    )
    add_model_to_manifest(model_path, str(tmp_path))
    monkeypatch.setattr(
        ml_workbench_service,
        "is_model_trusted",
        lambda _path: True,
    )
    selected: dict[str, str] = {}
    monkeypatch.setattr(
        ml_workbench_service,
        "set_ml_model_path_for_machine",
        lambda scope, path: selected.update(
            {"scope": scope, "path": path}
        )
        or path,
    )

    activate_model(model_path, machine_scope="machine_b")

    assert selected == {"scope": "machine_b", "path": model_path}
    with pytest.raises(WorkbenchValidationError, match="not 'machine_c'"):
        activate_model(model_path, machine_scope="machine_c")


def test_analysis_request_rejects_non_csv_output(tmp_path: Path) -> None:
    labels_dir = tmp_path / "labels"
    data_dir = tmp_path / "data"
    labels_dir.mkdir()
    data_dir.mkdir()
    model_path = _write_bundle(tmp_path / "model.pkl")

    with pytest.raises(WorkbenchValidationError, match="CSV"):
        build_permutation_importance_request(
            model_path=model_path,
            labels_dir=str(labels_dir),
            data_dir=str(data_dir),
            output_path=str(tmp_path / "importance.txt"),
        )


def test_new_analysis_request_defaults_to_stored_test_split(
    tmp_path: Path,
) -> None:
    labels_dir = tmp_path / "labels"
    data_dir = tmp_path / "data"
    labels_dir.mkdir()
    data_dir.mkdir()
    model_path = _write_bundle(tmp_path / "model.pkl")

    request = build_permutation_importance_request(
        model_path=model_path,
        labels_dir=str(labels_dir),
        data_dir=str(data_dir),
    )

    assert request.evaluation_mode == "test"


def test_run_record_contains_request_snapshot_versions_and_split(
    tmp_path: Path,
) -> None:
    model_path = tmp_path / "model.pkl"
    run_path = write_run_record(
        model_path=str(model_path),
        request_payload={"operation": "train", "seed": 7},
        label_snapshot=[
            {
                "path": "/labels/a.json",
                "mtime_ns": 123,
                "size": 456,
            }
        ],
        result_payload={"model_path": str(model_path)},
        split_manifest={"test": {"file_count": 1}},
    )

    payload = json.loads(Path(run_path).read_text(encoding="utf-8"))
    assert payload["app_version"]
    assert payload["runtime_versions"]["python"]
    assert payload["request"]["seed"] == 7
    assert payload["label_snapshot"][0]["mtime_ns"] == 123
    assert payload["split_manifest"]["test"]["file_count"] == 1
