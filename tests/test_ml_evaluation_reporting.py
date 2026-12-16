# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Tests for reproducible ML evaluation outputs."""

from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from labeling_tool.ml.labeling_ml import (
    MLConfig,
    TARGET_MODE_STABILITY_ONLY,
    _build_training_inference_benchmark,
    _compute_metrics,
    _evaluate_sample_pipeline_on_test_files,
    _extract_feature_importances,
    _is_training_label_json_filename,
    _probability_calibration_metrics,
    _resolve_training_sample_rate,
    _segment_and_boundary_metrics,
    _summarize_inference_runtime,
    _split_train_selection_calibration_test_indices,
    _track_aware_operational_metrics,
    _training_sample_rate_resolution_map,
)
from labeling_tool.ml import labeling_ml
from labeling_tool.ml.model_reporting import (
    _feature_cleanup_candidates,
    write_model_evaluation_reports,
)


class _ImportanceEstimator:
    def __init__(self, values: list[float]) -> None:
        self.feature_importances_ = np.asarray(values, dtype=float)


class _CalibratedEstimator:
    def __init__(self, estimator: object) -> None:
        self.estimator = estimator


class _CalibrationWrapper:
    def __init__(self, estimators: list[object]) -> None:
        self.calibrated_classifiers_ = [
            _CalibratedEstimator(estimator)
            for estimator in estimators
        ]


def test_feature_importance_unwraps_and_averages_calibrated_estimators() -> None:
    wrapper = _CalibrationWrapper(
        [
            _ImportanceEstimator([0.8, 0.2]),
            _ImportanceEstimator([0.4, 0.6]),
        ]
    )

    values = _extract_feature_importances(wrapper, 2)

    assert values is not None
    assert values.tolist() == pytest.approx([0.6, 0.4])


def test_four_way_file_split_is_complete_and_disjoint() -> None:
    groups = np.repeat([f"file_{index}" for index in range(12)], 20)
    labels = np.tile(np.array([0, 1, 2, 3, 4, 6, 3, 1, 0, 3]), 24)

    splits = _split_train_selection_calibration_test_indices(
        labels,
        groups,
        test_ratio=0.2,
        selection_ratio=0.15,
        calibration_ratio=0.1,
        seed=7,
        mode="file",
    )

    combined = np.concatenate(list(splits.values()))
    assert sorted(combined.tolist()) == list(range(len(labels)))
    for first_name, first_indices in splits.items():
        for second_name, second_indices in splits.items():
            if first_name >= second_name:
                continue
            assert not set(first_indices.tolist()).intersection(second_indices.tolist())
            assert not set(groups[first_indices]).intersection(set(groups[second_indices]))


def test_pinned_test_split_holds_out_exactly_the_pinned_groups() -> None:
    groups = np.repeat([f"file_{index}" for index in range(12)], 20)
    labels = np.tile(np.array([0, 1, 2, 3, 4, 6, 3, 1, 0, 3]), 24)
    pinned = ["file_2", "file_7"]

    splits = _split_train_selection_calibration_test_indices(
        labels,
        groups,
        test_ratio=0.2,
        selection_ratio=0.15,
        calibration_ratio=0.1,
        seed=7,
        mode="file",
        pinned_test_groups=pinned,
    )

    assert set(groups[splits["test"]].tolist()) == set(pinned)
    combined = np.concatenate(list(splits.values()))
    assert sorted(combined.tolist()) == list(range(len(labels)))
    for first_name, first_indices in splits.items():
        for second_name, second_indices in splits.items():
            if first_name >= second_name:
                continue
            assert not set(groups[first_indices]).intersection(
                set(groups[second_indices])
            )


def test_pinned_test_split_is_independent_of_the_remaining_pool() -> None:
    # This is the property that makes two label sets comparable: the test files
    # stay the same even though the rest of the data differs.
    pinned = ["file_1", "file_4"]
    labels = np.tile(np.array([0, 1, 2, 3, 4, 6, 3, 1, 0, 3]), 24)

    def test_files(pool_size: int, seed: int) -> set:
        groups = np.repeat(
            [f"file_{index}" for index in range(pool_size)],
            240 // pool_size,
        )
        splits = _split_train_selection_calibration_test_indices(
            labels[: groups.size],
            groups,
            test_ratio=0.2,
            selection_ratio=0.15,
            calibration_ratio=0.1,
            seed=seed,
            mode="file",
            pinned_test_groups=pinned,
        )
        return set(groups[splits["test"]].tolist())

    assert test_files(12, seed=7) == set(pinned)
    assert test_files(8, seed=23) == set(pinned)


def test_pinned_measurements_are_resolved_to_split_groups() -> None:
    sources = np.array(
        [
            "/data/Default/Example Mill One/n_2900_ap_1.9.mat",
            "/data/Default/Example Mill One/n_3000_ap_2.0.mat",
        ]
    )
    condition_groups = np.array(
        ["example-mill-one|2900rpm|ap-1.900mm", "example-mill-one|3000rpm|ap-2.000mm"]
    )

    pinned, audit = labeling_ml._resolve_pinned_test_groups(
        ["Example Mill One/n_2900_ap_1.9.mat"],
        sources=sources,
        split_groups=condition_groups,
        use_condition_groups=True,
    )

    assert pinned == ["example-mill-one|2900rpm|ap-1.900mm"]
    assert audit["matched_measurements"] == [
        "example mill one/n_2900_ap_1.9.mat"
    ]
    assert audit["measurements_added_by_condition_family"] == []


def test_pinned_measurements_missing_from_the_run_are_rejected() -> None:
    sources = np.array(["/data/Default/Example Mill One/n_2900_ap_1.9.mat"])

    with pytest.raises(RuntimeError, match="does not"):
        labeling_ml._resolve_pinned_test_groups(
            ["Example Mill One/not_labeled_here.mat"],
            sources=sources,
            split_groups=sources,
            use_condition_groups=False,
        )


def test_pinned_measurements_of_other_machines_are_ignored() -> None:
    # A split file covers every compared machine, a training run only one of
    # them. Entries for the other machines must not fail the run.
    sources = np.array(["/data/Default/Example Mill One/n_2900_ap_1.9.mat"])

    pinned, audit = labeling_ml._resolve_pinned_test_groups(
        [
            "Example Mill One/n_2900_ap_1.9.mat",
            "Example Mill Five/some_other_measurement.mat",
        ],
        sources=sources,
        split_groups=sources,
        use_condition_groups=False,
    )

    assert pinned == ["/data/Default/Example Mill One/n_2900_ap_1.9.mat"]
    assert audit["measurements_outside_machine_scope"] == [
        "example mill five/some_other_measurement.mat"
    ]


def test_test_split_keys_ignore_the_data_directory_and_case() -> None:
    assert labeling_ml.normalize_test_split_key(
        "/Volumes/Data/Default/Example Mill One/n_2900_ap_1.9.mat"
    ) == labeling_ml.normalize_test_split_key(
        r"D:\TestData\measurement_data\Default\example mill one\N_2900_AP_1.9.mat"
    )


def test_training_label_filter_excludes_scan_cache() -> None:
    assert _is_training_label_json_filename("label_machine__file.json")
    assert not _is_training_label_json_filename("scan_cache.json")
    assert not _is_training_label_json_filename("notes.txt")


def test_training_sample_rate_uses_confirmed_value_only_when_metadata_is_missing(
    monkeypatch,
) -> None:
    confirmed = _training_sample_rate_resolution_map(
        (
            {
                "machine_slug": "example_mill_one",
                "machine_name": "Example Mill One",
                "sample_rate_hz": 5_120.0,
                "source": "training_confirmed_run_default",
                "confirmed": True,
            },
        )
    )
    calls: list[tuple[float | None, str]] = []

    def fake_get_sample_rate(
        _machine,
        _filename,
        default_rate=None,
        default_source="Default",
        return_source=False,
        **_kwargs,
    ):
        calls.append((default_rate, default_source))
        result = (default_rate, default_source)
        return result if return_source else default_rate

    monkeypatch.setattr(
        labeling_ml,
        "get_sample_rate",
        fake_get_sample_rate,
    )

    confirmed_rate = _resolve_training_sample_rate(
        annotation={"measurement": {}},
        machine_name="Example Mill One",
        source_filename="measurement.mat",
        confirmed_resolutions=confirmed,
    )
    annotation_rate = _resolve_training_sample_rate(
        annotation={
            "measurement": {
                "sample_rate_hz": {"nominal": 51_200.0},
            }
        },
        machine_name="Example Mill One",
        source_filename="measurement.mat",
        confirmed_resolutions=confirmed,
    )

    assert confirmed_rate == (
        5_120.0,
        "training_confirmed_run_default",
    )
    assert annotation_rate == (51_200.0, "annotation_metadata")
    assert calls == [
        (5_120.0, "training_confirmed_run_default"),
        (51_200.0, "annotation_metadata"),
    ]


def test_track_metrics_reflect_written_two_track_semantics() -> None:
    truth = np.array([2, 1, 0, 3, 4, 6], dtype=int)
    prediction = np.array([4, 1, 0, 3, 4, 6], dtype=int)

    metrics = _track_aware_operational_metrics(truth, prediction)

    assert metrics["stability_track"]["accuracy"] == 1.0
    assert metrics["process_track"]["accuracy"] < 1.0


def test_probability_metrics_are_near_perfect_for_confident_correct_predictions() -> None:
    metrics = _probability_calibration_metrics(
        np.array([0, 1], dtype=int),
        np.array([[0.99, 0.01], [0.01, 0.99]], dtype=float),
        np.array([0, 1], dtype=int),
    )

    assert metrics["available"] is True
    assert metrics["accuracy"] == 1.0
    assert metrics["brier_multiclass"] < 0.001
    assert metrics["log_loss"] < 0.02


def test_probability_metrics_use_the_same_configured_class_scope() -> None:
    metrics = _probability_calibration_metrics(
        np.array([0, 2, 1, 3], dtype=int),
        np.array(
            [
                [0.4, 0.1, 0.5, 0.0],
                [0.1, 0.1, 0.8, 0.0],
                [0.1, 0.3, 0.6, 0.0],
                [0.0, 0.1, 0.4, 0.5],
            ],
            dtype=float,
        ),
        np.array([0, 1, 2, 3], dtype=int),
        label_ids=[0, 1, 3],
    )

    assert metrics["available"] is True
    assert metrics["total_samples"] == 4
    assert metrics["n_samples"] == 3
    assert metrics["excluded_samples"] == 1
    assert metrics["excluded_truth_classes"] == {2: 1}
    assert metrics["label_ids"] == [0, 1, 3]
    assert metrics["probability_columns_renormalized"] is True
    assert metrics["accuracy"] == 1.0


def test_out_of_scope_predictions_remain_errors_for_in_scope_truth() -> None:
    metrics = _compute_metrics(
        np.array([0, 1, 2], dtype=int),
        np.array([2, 1, 0], dtype=int),
        label_ids=[0, 1],
    )

    assert metrics["total_windows"] == 3
    assert metrics["scored_windows"] == 2
    assert metrics["excluded_windows"] == 1
    assert metrics["accuracy"] == 0.5
    assert metrics["per_class"][0]["support"] == 1
    assert metrics["per_class"][0]["recall"] == 0.0
    assert metrics["excluded_prediction_classes"] == {2: 1}


def test_runtime_summaries_report_hardware_specific_realtime_factor() -> None:
    runtime = _summarize_inference_runtime(
        signal_samples=50_000,
        fs=5_000.0,
        windows=100,
        feature_count=13,
        total_seconds=2.0,
        model_load_seconds=0.1,
        feature_preparation_seconds=1.5,
        classifier_and_postprocessing_seconds=0.4,
        feature_cache_hit=False,
    )

    assert runtime["signal_duration_seconds"] == 10.0
    assert runtime["realtime_factor"] == 5.0
    assert runtime["status"] == "faster_than_realtime"
    assert runtime["faster_than_realtime_on_this_run"] is True
    assert runtime["milliseconds_per_window"] == 20.0


def test_training_runtime_estimate_combines_extraction_and_classifier_cost() -> None:
    benchmark = _build_training_inference_benchmark(
        feature_extraction_seconds=1.0,
        feature_extraction_windows=100,
        represented_signal_seconds=20.0,
        classifier_benchmark={
            "available": True,
            "median_windows_per_second": 500.0,
        },
    )

    assert benchmark["available"] is True
    assert benchmark["feature_extraction_milliseconds_per_window"] == 10.0
    assert benchmark["classifier_milliseconds_per_window"] == 2.0
    assert benchmark["estimated_milliseconds_per_window"] == 12.0
    assert benchmark["required_windows_per_second"] == 5.0
    assert benchmark["estimated_realtime_factor"] == pytest.approx(
        16.6666666667
    )


def test_segment_and_boundary_metrics_report_exact_alignment() -> None:
    labels = np.array([3, 3, 4, 4, 1, 1, 6, 6, 3], dtype=int)

    metrics = _segment_and_boundary_metrics(
        labels,
        labels.copy(),
        np.zeros(len(labels), dtype=int),
        np.arange(len(labels), dtype=float) * 0.1,
        label_ids=[1, 3, 4, 6],
    )

    assert metrics["segments"]["mean_iou"] == 1.0
    assert metrics["segments"]["spurious_segments"] == 0
    assert metrics["boundaries"]["match_recall"] == 1.0
    assert metrics["boundaries"]["mae_ms"] == 0.0


def test_sample_pipeline_evaluates_each_labeler_sequence_independently(
    monkeypatch,
) -> None:
    loaded_labelers: list[str | None] = []

    monkeypatch.setattr(
        labeling_ml,
        "parse_metadata_from_filename",
        lambda _path, **_kwargs: {"machine": "Test Machine"},
    )
    monkeypatch.setattr(labeling_ml, "load_data_safe", lambda *_args, **_kwargs: {})
    monkeypatch.setattr(
        labeling_ml,
        "_select_axis_signal",
        lambda _data, _axis: np.arange(10, dtype=float),
    )
    monkeypatch.setattr(
        labeling_ml,
        "get_sample_rate",
        lambda *_args, **_kwargs: (10.0, "test"),
    )
    monkeypatch.setattr(
        labeling_ml,
        "has_usable_encoder_signal",
        lambda *_args, **_kwargs: False,
    )
    monkeypatch.setattr(
        labeling_ml,
        "resolve_inference_rpm",
        lambda **_kwargs: (1000.0, "test"),
    )
    monkeypatch.setattr(
        labeling_ml,
        "_paint_labels_from_windows",
        lambda predictions, _windows, length, **_kwargs: np.repeat(
            predictions,
            5,
        )[:length],
    )

    def _labels_for_labeler(
        _path: str,
        _length: int,
        _fs: float,
        *,
        labeler_id: str | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        loaded_labelers.append(labeler_id)
        labels = (
            np.array([0] * 5 + [1] * 5, dtype=int)
            if labeler_id == "labeler-a"
            else np.array([1] * 5 + [0] * 5, dtype=int)
        )
        return labels, np.ones(10, dtype=float)

    monkeypatch.setattr(
        labeling_ml,
        "load_flat_labels_from_annotation_json",
        _labels_for_labeler,
    )

    result = _evaluate_sample_pipeline_on_test_files(
        decoded_window_predictions=np.array([0, 1, 1, 0], dtype=int),
        test_indices=np.arange(4, dtype=int),
        annotation_groups=np.array([0, 0, 1, 1], dtype=int),
        window_starts=np.array([0, 5, 0, 5], dtype=int),
        window_ends=np.array([5, 10, 5, 10], dtype=int),
        annotation_group_to_source_path={0: "/data/shared.mat", 1: "/data/shared.mat"},
        annotation_group_to_label_path={0: "/labels/shared.json", 1: "/labels/shared.json"},
        annotation_group_to_labeler_id={0: "labeler-a", 1: "labeler-b"},
        data_dir="/data",
        cfg=MLConfig(
            target_mode=TARGET_MODE_STABILITY_ONLY,
            seq_boundary_snap=False,
        ),
        label_ids=[0, 1],
    )

    assert loaded_labelers == ["labeler-a", "labeler-b"]
    assert result["available"] is True
    assert result["files_evaluated"] == 1
    assert result["label_sets_evaluated"] == 2
    assert result["strict_metrics"]["accuracy"] == 1.0


def test_model_report_writes_json_and_markdown(tmp_path: Path) -> None:
    model_path = tmp_path / "model.pkl"
    bundle = {
        "created_at": "2026-06-10 12:00:00",
        "model_type": "rf_only",
        "prediction_scope": "track_aware_multiclass",
        "trained_label_ids": [0, 1, 2, 3, 4, 6],
        "feature_names": ["rms"],
        "feature_schema_version": 1,
        "feature_schema_hash": "abc",
        "runtime_versions": {"python": "3"},
        "inference_benchmark": {
            "available": True,
            "status": "faster_than_realtime",
            "estimated_realtime_factor": 4.0,
            "feature_extraction_milliseconds_per_window": 2.0,
            "classifier_milliseconds_per_window": 0.5,
        },
        "config": {},
        "dataset": {
            "dataset_hash_sha256": "dataset",
            "matched_files": 1,
            "skipped_files": 0,
            "machines": ["Machine A"],
            "projects": ["Project A"],
        },
        "split_manifest": {},
        "class_distribution": {},
        "test_evaluation": {
            "independent_test": True,
            "decoded_window_metrics": {
                "accuracy": 1.0,
                "balanced_accuracy": 1.0,
                "macro_f1": 1.0,
                "weighted_f1": 1.0,
                "per_class": [],
            },
            "architecture_comparison_metrics": {
                "comparison_scope": (
                    "architecture_neutral_operational_targets"
                ),
                "transition_policy": "transition",
                "entry_exit_stability": "include",
                "combined_operational": {
                    "accuracy": 0.9,
                    "balanced_accuracy": 0.8,
                    "macro_f1": 0.7,
                    "weighted_f1": 0.85,
                    "scored_windows": 100,
                },
                "engagement": {
                    "accuracy": 0.99,
                    "balanced_accuracy": 0.98,
                    "macro_f1": 0.97,
                    "weighted_f1": 0.99,
                    "scored_windows": 100,
                },
                "stability_on_cutting": {
                    "accuracy": 0.8,
                    "balanced_accuracy": 0.75,
                    "macro_f1": 0.7,
                    "weighted_f1": 0.78,
                    "scored_windows": 80,
                },
            },
        },
    }
    model_path.write_bytes(pickle.dumps(bundle))

    json_path, markdown_path = write_model_evaluation_reports(str(model_path))

    payload = json.loads(Path(json_path).read_text(encoding="utf-8"))
    assert payload["dataset"]["dataset_hash_sha256"] == "dataset"
    assert payload["report_schema_version"] == 2
    assert "primary_metrics" in payload["performance"]
    assert payload["performance"]["inference_benchmark"][
        "estimated_realtime_factor"
    ] == 4.0
    assert "strict_six_class" not in payload["performance"]
    assert payload["performance"]["architecture_comparison"][
        "combined_operational"
    ]["macro_f1"] == 0.7
    assert Path(markdown_path).is_file()
    markdown = Path(markdown_path).read_text(encoding="utf-8")
    assert "Independent Test" in markdown
    assert "Training-Time Inference Estimate" in markdown
    assert "Architecture Comparison (Common Scope)" in markdown
    assert "Binary engagement" in markdown


def test_model_report_warns_about_mismatched_calibration_scope(
    tmp_path: Path,
) -> None:
    model_path = tmp_path / "model.pkl"
    model_path.write_bytes(
        pickle.dumps(
            {
                "model_type": "rf_only",
                "prediction_scope": "hierarchical_2plus3",
                "feature_names": ["rms"],
                "dataset": {},
                "test_evaluation": {
                    "independent_test": True,
                    "decoded_window_metrics": {
                        "accuracy": 0.9,
                        "balanced_accuracy": 0.9,
                        "macro_f1": 0.9,
                        "weighted_f1": 0.9,
                        "scored_windows": 10,
                        "label_ids": [0, 1, 3],
                        "per_class": [],
                    },
                    "probability_calibration": {
                        "available": True,
                        "n_samples": 12,
                        "label_ids": [0, 1, 2, 3],
                        "expected_calibration_error": 0.02,
                    },
                },
            }
        )
    )

    json_path, _ = write_model_evaluation_reports(str(model_path))

    payload = json.loads(Path(json_path).read_text(encoding="utf-8"))
    assert any(
        "different sample or class scopes" in warning
        for warning in payload["warnings"]
    )


def test_stability_only_report_warns_that_gate_is_not_evaluated(
    tmp_path: Path,
) -> None:
    model_path = tmp_path / "model.pkl"
    model_path.write_bytes(
        pickle.dumps(
            {
                "model_type": "rf_only",
                "prediction_scope": "stability_only",
                "feature_names": ["rms"],
                "dataset": {},
                "test_evaluation": {
                    "independent_test": True,
                    "decoded_window_metrics": {
                        "accuracy": 1.0,
                        "balanced_accuracy": 1.0,
                        "macro_f1": 1.0,
                        "weighted_f1": 1.0,
                        "per_class": [],
                    },
                },
            }
        )
    )

    json_path, markdown_path = write_model_evaluation_reports(str(model_path))

    payload = json.loads(Path(json_path).read_text(encoding="utf-8"))
    assert any(
        "Air Cut / engagement detection" in warning
        for warning in payload["warnings"]
    )
    assert "Air Cut / engagement detection" in Path(markdown_path).read_text(
        encoding="utf-8"
    )


def test_hierarchical_report_contains_both_component_sections(
    tmp_path: Path,
) -> None:
    model_path = tmp_path / "model.pkl"
    component_metrics = {
        "accuracy": 1.0,
        "balanced_accuracy": 1.0,
        "macro_f1": 1.0,
        "weighted_f1": 1.0,
        "per_class": [],
    }
    model_path.write_bytes(
        pickle.dumps(
            {
                "model_type": "rf_only",
                "prediction_scope": "hierarchical_2plus3",
                "feature_names": ["rms"],
                "dataset": {},
                "test_evaluation": {
                    "independent_test": True,
                    "decoded_window_metrics": component_metrics,
                    "hierarchical_components": {
                        "engagement": {
                            "decoded_window_metrics": component_metrics,
                        },
                        "stability": {
                            "decoded_window_metrics": component_metrics,
                        },
                    },
                },
            }
        )
    )

    _, markdown_path = write_model_evaluation_reports(str(model_path))

    markdown = Path(markdown_path).read_text(encoding="utf-8")
    assert "Engagement Model: Air Cut Vs Cutting" in markdown
    assert "Stability Model On Cutting" in markdown


def test_model_report_discovers_analysis_outputs_and_marks_legacy_evaluation(
    tmp_path: Path,
) -> None:
    model_path = tmp_path / "model.pkl"
    model_path.write_bytes(
        pickle.dumps(
            {
                "model_type": "rf_only",
                "prediction_scope": "track_aware_multiclass",
                "feature_names": ["rms"],
                "validation_metrics": {
                    "accuracy": 0.5,
                    "balanced_accuracy": 0.5,
                    "macro_f1": 0.5,
                    "weighted_f1": 0.5,
                    "per_class": [],
                },
            }
        )
    )
    permutation_path = Path(
        str(model_path) + ".permutation_importance.balanced_accuracy-f1_macro.csv"
    )
    permutation_path.write_text(
        "feature,importance_mean_f1_macro\nrms,0.25\n",
        encoding="utf-8",
    )

    json_path, markdown_path = write_model_evaluation_reports(str(model_path))

    payload = json.loads(Path(json_path).read_text(encoding="utf-8"))
    assert payload["artifacts"]["permutation_importance"] == str(
        permutation_path.resolve()
    )
    assert payload["feature_analysis"]["top_permutation_features"][0]["feature"] == "rms"
    markdown = Path(markdown_path).read_text(encoding="utf-8")
    assert "Stored Evaluation (Not Independent)" in markdown


def test_feature_cleanup_candidates_use_correlation_and_importance(
    tmp_path: Path,
) -> None:
    permutation_path = tmp_path / "permutation.csv"
    permutation_path.write_text(
        "feature,importance_mean_balanced_accuracy,importance_mean_f1_macro\n"
        "keep,0.10,0.08\n"
        "drop,0.00,-0.01\n"
        "unused,-0.02,-0.03\n",
        encoding="utf-8",
    )
    correlation_path = tmp_path / "correlations.csv"
    correlation_path.write_text(
        "feature_a,feature_b,abs_rho_spearman\n"
        "keep,drop,0.999\n",
        encoding="utf-8",
    )

    candidates = _feature_cleanup_candidates(
        str(permutation_path),
        str(correlation_path),
    )

    assert candidates["near_redundant_pairs"][0]["drop_candidate"] == "drop"
    assert candidates["near_redundant_pairs"][0]["keep_candidate"] == "keep"
    assert {
        row["feature"]
        for row in candidates["non_positive_individual_importance"]
    } == {"drop", "unused"}
