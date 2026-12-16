# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Create machine-readable and human-readable evaluation reports for ML bundles."""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import glob
import json
import os
import pickle
from typing import Any

from labeling_tool.atomic_io import atomic_write_bytes
from labeling_tool.ml.model_gate import (
    compute_model_sha256,
    load_model_manifest,
)
from labeling_tool.ml.model_registry import (
    get_active_scopes_for_path,
    get_ml_model_path,
)
from labeling_tool.services.machine_identity import (
    bundle_machine_scopes,
)


REPORT_SCHEMA_VERSION = 2


def _metric(value: Any) -> str:
    try:
        return f"{float(value):.3f}"
    except (TypeError, ValueError):
        return "-"


def _load_csv_rows(path: str | None, limit: int = 20) -> list[dict[str, Any]]:
    if not path or not os.path.isfile(path):
        return []
    with open(path, "r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))[: max(0, int(limit))]


def _discover_artifact(model_path: str, pattern: str) -> str | None:
    matches = [
        path
        for path in glob.glob(model_path + pattern)
        if os.path.isfile(path)
    ]
    if not matches:
        return None
    return max(matches, key=os.path.getmtime)


def _float_value(row: dict[str, Any], key: str) -> float:
    try:
        return float(row.get(key) or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _feature_cleanup_candidates(
    permutation_path: str | None,
    correlation_path: str | None,
) -> dict[str, list[dict[str, Any]]]:
    importance_rows = _load_csv_rows(permutation_path, limit=10000)
    importance_by_feature = {
        str(row.get("feature") or ""): max(
            _float_value(row, "importance_mean_balanced_accuracy"),
            _float_value(row, "importance_mean_f1_macro"),
        )
        for row in importance_rows
        if str(row.get("feature") or "")
    }
    non_positive = [
        {
            "feature": str(row.get("feature") or ""),
            "balanced_accuracy_importance": _float_value(
                row,
                "importance_mean_balanced_accuracy",
            ),
            "f1_macro_importance": _float_value(
                row,
                "importance_mean_f1_macro",
            ),
        }
        for row in importance_rows
        if _float_value(row, "importance_mean_balanced_accuracy") <= 0.0
        and _float_value(row, "importance_mean_f1_macro") <= 0.0
    ]
    non_positive.sort(
        key=lambda row: min(
            float(row["balanced_accuracy_importance"]),
            float(row["f1_macro_importance"]),
        )
    )

    redundant: list[dict[str, Any]] = []
    seen_drop_candidates: set[str] = set()
    for row in _load_csv_rows(correlation_path, limit=100000):
        abs_rho = _float_value(row, "abs_rho_spearman")
        if abs_rho < 0.995:
            continue
        feature_a = str(row.get("feature_a") or "")
        feature_b = str(row.get("feature_b") or "")
        if not feature_a or not feature_b:
            continue
        importance_a = importance_by_feature.get(feature_a, 0.0)
        importance_b = importance_by_feature.get(feature_b, 0.0)
        if importance_a > importance_b:
            keep, drop = feature_a, feature_b
            keep_importance, drop_importance = importance_a, importance_b
        else:
            keep, drop = feature_b, feature_a
            keep_importance, drop_importance = importance_b, importance_a
        if drop in seen_drop_candidates:
            continue
        seen_drop_candidates.add(drop)
        redundant.append(
            {
                "drop_candidate": drop,
                "keep_candidate": keep,
                "abs_spearman_rho": abs_rho,
                "drop_importance": drop_importance,
                "keep_importance": keep_importance,
            }
        )
    redundant.sort(
        key=lambda row: (
            -float(row["abs_spearman_rho"]),
            float(row["drop_importance"]),
        )
    )
    return {
        "near_redundant_pairs": redundant,
        "non_positive_individual_importance": non_positive,
    }


def _per_class_warnings(metrics: dict[str, Any], *, prefix: str) -> list[str]:
    warnings: list[str] = []
    for row in metrics.get("per_class") or []:
        label = str(row.get("label_name") or row.get("label_id") or "?")
        support = int(row.get("support") or 0)
        f1 = float(row.get("f1") or 0.0)
        if 0 < support < 30:
            warnings.append(
                f"{prefix}: Klasse '{label}' hat nur {support} Testfenster."
            )
        if support > 0 and f1 < 0.5:
            warnings.append(
                f"{prefix}: Klasse '{label}' hat einen niedrigen F1 von {f1:.3f}."
            )
    return warnings


def _build_payload(
    model_path: str,
    *,
    permutation_path: str | None,
    grouped_path: str | None,
    correlation_path: str | None,
    correlation_report_path: str | None,
) -> dict[str, Any]:
    with open(model_path, "rb") as handle:
        bundle = pickle.load(handle)
    if not isinstance(bundle, dict):
        raise TypeError(f"Unexpected model bundle type: {type(bundle)!r}")

    model_hash = compute_model_sha256(model_path)
    manifest = load_model_manifest()
    approved_hash = manifest.get(os.path.basename(model_path))
    active_model = os.path.abspath(get_ml_model_path())
    active_scopes = get_active_scopes_for_path(model_path)
    dataset = bundle.get("dataset") or {}
    test_evaluation = bundle.get("test_evaluation") or {}
    strict_metrics = (
        test_evaluation.get("human_verified_decoded_window_metrics")
        or test_evaluation.get("decoded_window_metrics")
        or bundle.get("validation_metrics")
        or {}
    )
    operational = (
        test_evaluation.get("human_verified_operational_track_metrics")
        or test_evaluation.get("operational_track_metrics")
        or {}
    )
    hierarchical_components = (
        test_evaluation.get("hierarchical_components") or {}
    )
    architecture_comparison = (
        test_evaluation.get(
            "human_verified_architecture_comparison_metrics"
        )
        or test_evaluation.get("architecture_comparison_metrics")
        or {}
    )

    prediction_scope = str(bundle.get("prediction_scope") or "")
    warnings: list[str] = []
    strict_prefix = (
        "4-class hierarchical end-to-end test"
        if prediction_scope == "hierarchical_2plus3"
        else "model test"
    )
    warnings.extend(
        _per_class_warnings(strict_metrics, prefix=strict_prefix)
    )
    if not hierarchical_components:
        for track_name, metrics in operational.items():
            warnings.extend(_per_class_warnings(metrics, prefix=track_name))
    for component_name, component in hierarchical_components.items():
        component_metrics = (
            component.get("decoded_window_metrics") or {}
        )
        warnings.extend(
            _per_class_warnings(
                component_metrics,
                prefix=f"hierarchical {component_name}",
            )
        )
    if str(bundle.get("prediction_scope") or "") == "stability_only":
        warnings.append(
            "The test metrics evaluate only Chatter, Stable, and Stability Transition; "
            "the upstream gate's Air Cut / engagement detection is not included."
        )
    machines = [value for value in dataset.get("machines") or [] if value]
    projects = [value for value in dataset.get("projects") or [] if value]
    if not machines:
        warnings.append(
            "Machine metadata is missing from the model bundle; transferability across machines cannot be evaluated."
        )
    elif len(machines) == 1:
        warnings.append(
            "The dataset covers only one machine; transferability across machines was not tested."
        )
    if not projects:
        warnings.append(
            "Project metadata is missing from the model bundle; cross-project generalization cannot be evaluated."
        )
    elif len(projects) == 1:
        warnings.append(
            "The dataset covers only one project; cross-project generalization was not tested."
        )
    if not bool(test_evaluation.get("independent_test")):
        warnings.append("No independent test split is documented.")
    if approved_hash != model_hash:
        warnings.append(
            "The current model hash is not approved in the model manifest."
        )
    if not active_scopes:
        warnings.append("The model is not selected as the active runtime model.")
    calibration = test_evaluation.get("probability_calibration") or {}
    if calibration.get("available"):
        ece = float(calibration.get("expected_calibration_error") or 0.0)
        if ece > 0.10:
            warnings.append(
                f"The probabilities are weakly calibrated (ECE={ece:.3f})."
            )
        try:
            calibration_labels = [
                int(value) for value in calibration.get("label_ids") or ()
            ]
            decoded_labels = [
                int(value) for value in strict_metrics.get("label_ids") or ()
            ]
            calibration_sample_count = int(
                calibration.get("n_samples") or -1
            )
            decoded_sample_count = int(
                strict_metrics.get("scored_windows") or -2
            )
        except (TypeError, ValueError):
            calibration_labels = []
            decoded_labels = []
            calibration_sample_count = -1
            decoded_sample_count = -2
        if (
            calibration_sample_count != decoded_sample_count
            or calibration_labels != decoded_labels
        ):
            warnings.append(
                "Probability calibration and decoded headline metrics use "
                "different sample or class scopes; calibration values must "
                "not be compared with the headline metrics."
            )
    raw_metrics = test_evaluation.get("raw_window_metrics") or {}
    decoded_metrics = test_evaluation.get("decoded_window_metrics") or {}
    if raw_metrics and decoded_metrics:
        raw_macro_f1 = float(raw_metrics.get("macro_f1") or 0.0)
        decoded_macro_f1 = float(decoded_metrics.get("macro_f1") or 0.0)
        if decoded_macro_f1 + 0.02 < raw_macro_f1:
            warnings.append(
                "Sequence decoding reduces macro F1 compared with the raw model "
                f"({raw_macro_f1:.3f} -> {decoded_macro_f1:.3f})."
            )
    class_distribution = bundle.get("class_distribution") or {}
    all_class_ids = {
        int(class_id)
        for class_id, count in (class_distribution.get("all") or {}).items()
        if int(count) > 0
    }
    for split_name in ("train", "selection", "calibration", "test"):
        split_class_ids = {
            int(class_id)
            for class_id, count in (
                class_distribution.get(split_name) or {}
            ).items()
            if int(count) > 0
        }
        missing_class_ids = sorted(all_class_ids - split_class_ids)
        if missing_class_ids:
            warnings.append(
                f"Split '{split_name}' does not contain all dataset classes: "
                + ", ".join(str(class_id) for class_id in missing_class_ids)
                + "."
            )

    artifacts = {
        "model": os.path.abspath(model_path),
        "metrics_json": os.path.abspath(model_path + ".metrics.json"),
        "model_report": os.path.abspath(model_path + ".model_report.md"),
        "permutation_importance": (
            os.path.abspath(permutation_path) if permutation_path else None
        ),
        "grouped_permutation_importance": (
            os.path.abspath(grouped_path) if grouped_path else None
        ),
        "feature_correlations": (
            os.path.abspath(correlation_path) if correlation_path else None
        ),
        "correlation_report": (
            os.path.abspath(correlation_report_path)
            if correlation_report_path
            else None
        ),
        "engagement_permutation_importance": _discover_artifact(
            model_path,
            ".engagement.permutation_importance.*.csv",
        ),
        "stability_permutation_importance": _discover_artifact(
            model_path,
            ".stability.permutation_importance.*.csv",
        ),
        "engagement_grouped_permutation_importance": _discover_artifact(
            model_path,
            ".engagement.grouped_permutation_importance.*.csv",
        ),
        "stability_grouped_permutation_importance": _discover_artifact(
            model_path,
            ".stability.grouped_permutation_importance.*.csv",
        ),
        "engagement_feature_correlations": _discover_artifact(
            model_path,
            ".engagement.feature_correlations.*.csv",
        ),
        "stability_feature_correlations": _discover_artifact(
            model_path,
            ".stability.feature_correlations.*.csv",
        ),
    }
    engagement_permutation_path = artifacts[
        "engagement_permutation_importance"
    ]
    stability_permutation_path = artifacts[
        "stability_permutation_importance"
    ]
    engagement_correlation_path = artifacts[
        "engagement_feature_correlations"
    ]
    stability_correlation_path = artifacts[
        "stability_feature_correlations"
    ]
    return {
        "report_schema_version": REPORT_SCHEMA_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": {
            "path": os.path.abspath(model_path),
            "name": os.path.basename(model_path),
            "sha256": model_hash,
            "size_bytes": int(os.path.getsize(model_path)),
            "approved": approved_hash == model_hash,
            "active": bool(active_scopes),
            "active_scopes": list(active_scopes),
            "active_model_path": active_model,
            "created_at": bundle.get("created_at"),
            "model_type": bundle.get("model_type"),
            "prediction_scope": bundle.get("prediction_scope"),
            "machine_scope": bundle.get("machine_scope") or "global",
            "machine_scopes": list(bundle_machine_scopes(bundle)),
            "trained_label_ids": bundle.get("trained_label_ids"),
            "feature_count": len(bundle.get("feature_names") or []),
            "feature_names": list(bundle.get("feature_names") or []),
            "feature_schema_version": bundle.get("feature_schema_version"),
            "feature_schema_hash": bundle.get("feature_schema_hash"),
            "runtime_versions": bundle.get("runtime_versions"),
        },
        "configuration": bundle.get("config") or {},
        "dataset": dataset,
        "splits": bundle.get("split_manifest") or {},
        "class_distribution": class_distribution,
        "training": {
            "classifier_training": (
                bundle.get("classifier_training")
                or bundle.get("rf_training")
            ),
            # Retained in the report schema for older report consumers.
            "rf_training": bundle.get("rf_training"),
            "annotation_weighting": bundle.get("annotation_weighting"),
            "target_filter": bundle.get("target_filter"),
            "engaged_only_training": bundle.get("engaged_only_training"),
            "run": bundle.get("training_run"),
        },
        "performance": {
            "primary_metrics": strict_metrics,
            "evaluation_scope": (
                strict_metrics.get("evaluation_scope")
                or test_evaluation.get("evaluation_scope")
                or prediction_scope
            ),
            "total_test_windows": test_evaluation.get(
                "total_test_windows",
                strict_metrics.get("total_windows"),
            ),
            "scored_windows": strict_metrics.get(
                "scored_windows",
                strict_metrics.get("n_eval_windows"),
            ),
            "excluded_truth_classes": strict_metrics.get(
                "excluded_truth_classes",
                {},
            ),
            "test_evaluation": test_evaluation,
            "operational_tracks": operational,
            "hierarchical_components": hierarchical_components,
            "architecture_comparison": architecture_comparison,
            "inference_benchmark": bundle.get("inference_benchmark") or {},
        },
        "feature_analysis": {
            "top_permutation_features": _load_csv_rows(permutation_path),
            "top_grouped_features": _load_csv_rows(grouped_path),
            "cleanup_candidates": _feature_cleanup_candidates(
                permutation_path,
                correlation_path,
            ),
            "hierarchical_components": {
                "engagement": {
                    "top_permutation_features": _load_csv_rows(
                        engagement_permutation_path
                    ),
                    "cleanup_candidates": _feature_cleanup_candidates(
                        engagement_permutation_path,
                        engagement_correlation_path,
                    ),
                },
                "stability": {
                    "top_permutation_features": _load_csv_rows(
                        stability_permutation_path
                    ),
                    "cleanup_candidates": _feature_cleanup_candidates(
                        stability_permutation_path,
                        stability_correlation_path,
                    ),
                },
            },
        },
        "artifacts": artifacts,
        "warnings": warnings,
    }


def _metrics_table(metrics: dict[str, Any]) -> list[str]:
    rows = [
        "| Klasse | Support | Precision | Recall | F1 |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in metrics.get("per_class") or []:
        rows.append(
            "| "
            + " | ".join(
                [
                    str(row.get("label_name") or row.get("label_id") or "?"),
                    str(int(row.get("support") or 0)),
                    _metric(row.get("precision")),
                    _metric(row.get("recall")),
                    _metric(row.get("f1")),
                ]
            )
            + " |"
        )
    return rows


def _render_markdown(payload: dict[str, Any]) -> str:
    model = payload["model"]
    dataset = payload["dataset"]
    performance = payload["performance"]
    strict = performance.get("primary_metrics") or {}
    test_evaluation = performance.get("test_evaluation") or {}
    evaluation_title = (
        "Independent Test"
        if bool(test_evaluation.get("independent_test"))
        else "Stored Evaluation (Not Independent)"
    )
    lines = [
        "# Model Evaluation Report",
        "",
        f"- Model: `{model['name']}`",
        f"- Created: {model.get('created_at') or '-'}",
        f"- SHA256: `{model['sha256']}`",
        f"- Size: {int(model.get('size_bytes') or 0):,} bytes",
        f"- Target: `{model.get('prediction_scope') or '-'}`",
        f"- Machine scope: `{model.get('machine_scope') or 'global'}`",
        "- Selected machines: "
        + (
            ", ".join(
                str(value)
                for value in model.get("machine_scopes") or []
            )
            or "all"
        ),
        f"- Feature set: `{(payload.get('configuration') or {}).get('feature_set') or '-'}`",
        f"- Features: {model.get('feature_count')}",
        f"- Approved: {'yes' if model.get('approved') else 'no'}",
        f"- Active runtime model: {'yes' if model.get('active') else 'no'}",
        "- Active scopes: "
        + (
            ", ".join(str(value) for value in model.get("active_scopes") or [])
            or "-"
        ),
        "",
        "## Dataset",
        "",
        f"- Dataset hash: `{dataset.get('dataset_hash_sha256') or '-'}`",
        "- Selected label sets: "
        f"{dataset.get('selected_label_sets', dataset.get('selection_eligible_files', 0))}",
        f"- Matched label sets: {dataset.get('matched_files', 0)}",
        f"- Unique measurements: {dataset.get('unique_measurements', 0)}",
        f"- Skipped label sets: {dataset.get('skipped_files', 0)}",
        f"- Machines: {', '.join(dataset.get('machines') or []) or '-'}",
        f"- Projects: {', '.join(dataset.get('projects') or []) or '-'}",
    ]
    training_run = (payload.get("training") or {}).get("run") or {}
    if training_run:
        lines.extend(
            [
                f"- Training duration: {_metric(training_run.get('duration_seconds'))} s",
                f"- Windows: {int(training_run.get('windows') or 0)}",
            ]
        )
    inference_benchmark = performance.get("inference_benchmark") or {}
    if inference_benchmark:
        lines.extend(
            [
                "",
                "## Training-Time Inference Estimate",
                "",
                f"- Available: {'yes' if inference_benchmark.get('available') else 'no'}",
                f"- Status: `{inference_benchmark.get('status') or inference_benchmark.get('reason') or '-'}`",
                "- Estimated real-time factor: "
                + _metric(
                    inference_benchmark.get(
                        "estimated_realtime_factor"
                    )
                ),
                "- Feature extraction: "
                + _metric(
                    inference_benchmark.get(
                        "feature_extraction_milliseconds_per_window"
                    )
                )
                + " ms/window",
                "- Classifier: "
                + _metric(
                    inference_benchmark.get(
                        "classifier_milliseconds_per_window"
                    )
                )
                + " ms/window",
                "- Scope: hardware-specific estimate; actual prelabeling "
                "runtime is the stronger end-to-end measurement.",
            ]
        )
    feature_names = list(model.get("feature_names") or [])
    if feature_names and len(feature_names) <= 30:
        lines.extend(
            [
                "",
                "## Training Features",
                "",
                *[f"- `{name}`" for name in feature_names],
            ]
        )
    lines.extend(
        [
            "",
        f"## {evaluation_title}",
        "",
        f"- Accuracy: {_metric(strict.get('accuracy'))}",
        f"- Balanced accuracy: {_metric(strict.get('balanced_accuracy'))}",
        f"- Macro F1: {_metric(strict.get('macro_f1'))}",
        f"- Weighted F1: {_metric(strict.get('weighted_f1'))}",
        f"- Evaluation scope: `{performance.get('evaluation_scope') or '-'}`",
        f"- Total test windows: {performance.get('total_test_windows') or strict.get('total_windows') or '-'}",
        f"- Scored windows: {performance.get('scored_windows') or strict.get('n_eval_windows') or '-'}",
        f"- Excluded windows: {strict.get('excluded_windows', 0)}",
        "- Excluded truth classes: `"
        + json.dumps(
            performance.get("excluded_truth_classes") or {},
            sort_keys=True,
        )
        + "`",
        f"- Pipeline stage: `{test_evaluation.get('pipeline_stage') or '-'}`",
            "",
            *_metrics_table(strict),
            "",
        ]
    )
    evaluation_stages = [
        ("Raw windows", test_evaluation.get("raw_window_metrics") or {}),
        ("Decoded windows", test_evaluation.get("decoded_window_metrics") or {}),
        (
            "Human-verified decoded windows",
            test_evaluation.get("human_verified_decoded_window_metrics") or {},
        ),
    ]
    sample_pipeline = test_evaluation.get("sample_pipeline_evaluation") or {}
    if sample_pipeline.get("available"):
        evaluation_stages.append(
            ("Painted sample grid", sample_pipeline.get("strict_metrics") or {})
        )
    evaluation_stages = [
        (name, metrics)
        for name, metrics in evaluation_stages
        if metrics
    ]
    if evaluation_stages:
        lines.extend(
            [
                "## Evaluation Stages",
                "",
                "| Stage | Accuracy | Balanced Accuracy | Macro F1 | Weighted F1 |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for name, metrics in evaluation_stages:
            lines.append(
                f"| {name} | {_metric(metrics.get('accuracy'))} | "
                f"{_metric(metrics.get('balanced_accuracy'))} | "
                f"{_metric(metrics.get('macro_f1'))} | "
                f"{_metric(metrics.get('weighted_f1'))} |"
            )
        lines.append("")

    architecture_comparison = (
        performance.get("architecture_comparison") or {}
    )
    architecture_rows = [
        (
            "Combined operational classes",
            architecture_comparison.get("combined_operational") or {},
        ),
        (
            "Binary engagement",
            architecture_comparison.get("engagement") or {},
        ),
        (
            "Stability during cutting",
            architecture_comparison.get("stability_on_cutting") or {},
        ),
    ]
    architecture_rows = [
        (name, metrics)
        for name, metrics in architecture_rows
        if metrics
    ]
    if architecture_rows:
        lines.extend(
            [
                "## Architecture Comparison (Common Scope)",
                "",
                "These views project flat and hierarchical predictions onto "
                "the same target definitions. Compare architectures here, "
                "not through their differently scoped native multiclass "
                "scores.",
                "The ground truth for every architecture is the same flat "
                "compatibility view of the two human label tracks.",
                "",
                "| Common target scope | Scored windows | Accuracy | "
                "Balanced Accuracy | Macro F1 | Weighted F1 |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for name, metrics in architecture_rows:
            lines.append(
                f"| {name} | {metrics.get('scored_windows', '-')} | "
                f"{_metric(metrics.get('accuracy'))} | "
                f"{_metric(metrics.get('balanced_accuracy'))} | "
                f"{_metric(metrics.get('macro_f1'))} | "
                f"{_metric(metrics.get('weighted_f1'))} |"
            )
        lines.extend(
            [
                "",
                "- Transition policy: `"
                + str(architecture_comparison.get("transition_policy") or "-")
                + "`",
                "- Reference target: `"
                + str(
                    architecture_comparison.get("reference_target") or "-"
                )
                + "`",
                "- Entry/Exit stability policy: `"
                + str(
                    architecture_comparison.get("entry_exit_stability")
                    or "-"
                )
                + "`",
                "",
            ]
        )

    hierarchical_components = (
        performance.get("hierarchical_components") or {}
    )
    for component_name, component in hierarchical_components.items():
        component_metrics = (
            component.get("decoded_window_metrics") or {}
        )
        title = (
            "Engagement Model: Air Cut Vs Cutting"
            if component_name == "engagement"
            else "Stability Model On Cutting"
        )
        component_calibration = (
            component.get("probability_calibration") or {}
        )
        lines.extend(
            [
                f"## {title}",
                "",
                f"- Accuracy: {_metric(component_metrics.get('accuracy'))}",
                f"- Balanced accuracy: {_metric(component_metrics.get('balanced_accuracy'))}",
                f"- Macro F1: {_metric(component_metrics.get('macro_f1'))}",
                f"- Probability ECE: {_metric(component_calibration.get('expected_calibration_error'))}",
                "",
                *_metrics_table(component_metrics),
                "",
            ]
        )

    operational = performance.get("operational_tracks") or {}
    for track_name, metrics in (
        operational.items() if not hierarchical_components else []
    ):
        title = track_name.replace("_", " ").title()
        lines.extend(
            [
                f"## {title}",
                "",
                f"- Balanced accuracy: {_metric(metrics.get('balanced_accuracy'))}",
                f"- Macro F1: {_metric(metrics.get('macro_f1'))}",
                "",
                *_metrics_table(metrics),
                "",
            ]
        )

    for grouping_key, title, name_key in (
        ("per_machine", "Machine Test Summary", "machine"),
        ("per_project", "Project Test Summary", "project"),
    ):
        rows = test_evaluation.get(grouping_key) or []
        if not rows:
            continue
        lines.extend(
            [
                f"## {title}",
                "",
                "| Name | Files | Windows | Balanced Accuracy | Macro F1 |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for row in rows:
            metrics = row.get("metrics") or {}
            lines.append(
                f"| {row.get(name_key) or '-'} | {int(row.get('files') or 0)} | "
                f"{int(row.get('windows') or 0)} | "
                f"{_metric(metrics.get('balanced_accuracy'))} | "
                f"{_metric(metrics.get('macro_f1'))} |"
            )
        lines.append("")

    calibration = test_evaluation.get("probability_calibration") or {}
    temporal_metrics = (
        sample_pipeline.get("segment_and_boundary_metrics")
        if sample_pipeline.get("available")
        else test_evaluation.get("segment_and_boundary_metrics")
    ) or {}
    boundaries = temporal_metrics.get("boundaries") or {}
    segments = temporal_metrics.get("segments") or {}
    lines.extend(
        [
            "## Calibration And Temporal Quality",
            "",
            f"- Probability ECE: {_metric(calibration.get('expected_calibration_error'))}",
            f"- Multiclass Brier score: {_metric(calibration.get('brier_multiclass'))}",
            f"- Log loss: {_metric(calibration.get('log_loss'))}",
            f"- Calibration samples: {calibration.get('n_samples', '-')}",
            "- Calibration class scope: `"
            + json.dumps(calibration.get("label_ids") or [])
            + "`",
            f"- Mean segment IoU: {_metric(segments.get('mean_iou'))}",
            f"- Boundary match recall: {_metric(boundaries.get('match_recall'))}",
            f"- Boundary MAE: {_metric(boundaries.get('mae_ms'))} ms",
            f"- Boundary p90 absolute error: {_metric(boundaries.get('p90_absolute_error_ms'))} ms",
            f"- Sample-pipeline files evaluated: {sample_pipeline.get('files_evaluated', 0)}",
            "",
            "## Split Files",
            "",
        ]
    )
    for split_name, split in payload.get("splits", {}).items():
        lines.append(
            f"### {split_name.title()} ({split.get('file_count', 0)} files, "
            f"{split.get('windows', 0)} windows)"
        )
        lines.append("")
        for item in split.get("files") or []:
            lines.append(f"- `{item.get('source_file')}`")
        lines.append("")

    lines.extend(["## Feature Analysis", ""])
    for row in payload["feature_analysis"].get("top_permutation_features") or []:
        feature = row.get("feature")
        importance = row.get("importance_mean_f1_macro")
        lines.append(f"- `{feature}`: F1 macro decrease {_metric(importance)}")
    component_feature_analysis = (
        payload["feature_analysis"].get("hierarchical_components") or {}
    )
    for component_name, component in component_feature_analysis.items():
        rows = component.get("top_permutation_features") or []
        if not rows:
            continue
        title = (
            "Engagement Feature Importance"
            if component_name == "engagement"
            else "Stability Feature Importance"
        )
        lines.extend(["", f"### {title}", ""])
        for row in rows[:20]:
            lines.append(
                f"- `{row.get('feature')}`: F1 macro decrease "
                f"{_metric(row.get('importance_mean_f1_macro'))}"
            )
        component_cleanup = component.get("cleanup_candidates") or {}
        redundant_rows = (
            component_cleanup.get("near_redundant_pairs") or []
        )
        non_positive_rows = (
            component_cleanup.get(
                "non_positive_individual_importance"
            )
            or []
        )
        if redundant_rows:
            lines.extend(["", "#### Near-redundant candidates", ""])
            for row in redundant_rows[:10]:
                lines.append(
                    f"- Drop candidate `{row.get('drop_candidate')}`, keep "
                    f"`{row.get('keep_candidate')}` "
                    f"(abs rho={_metric(row.get('abs_spearman_rho'))})."
                )
        if non_positive_rows:
            lines.extend(
                ["", "#### Non-positive importance candidates", ""]
            )
            for row in non_positive_rows[:15]:
                lines.append(
                    f"- `{row.get('feature')}`: balanced accuracy "
                    f"{_metric(row.get('balanced_accuracy_importance'))}, "
                    f"macro F1 "
                    f"{_metric(row.get('f1_macro_importance'))}"
                )
    cleanup = payload["feature_analysis"].get("cleanup_candidates") or {}
    redundant = cleanup.get("near_redundant_pairs") or []
    non_positive = cleanup.get("non_positive_individual_importance") or []
    if redundant or non_positive:
        lines.extend(
            [
                "",
                "## Feature Cleanup Candidates",
                "",
                "These entries are review candidates, not automatic removals.",
                "",
            ]
        )
    if redundant:
        lines.append("### Near-redundant pairs (|Spearman rho| >= 0.995)")
        lines.append("")
        for row in redundant[:15]:
            lines.append(
                f"- Consider dropping `{row.get('drop_candidate')}` and keeping "
                f"`{row.get('keep_candidate')}` "
                f"(abs rho={_metric(row.get('abs_spearman_rho'))})."
            )
        lines.append("")
    if non_positive:
        lines.append("### Non-positive individual permutation importance")
        lines.append("")
        for row in non_positive[:20]:
            lines.append(
                f"- `{row.get('feature')}`: balanced accuracy "
                f"{_metric(row.get('balanced_accuracy_importance'))}, "
                f"macro F1 {_metric(row.get('f1_macro_importance'))}"
            )
    lines.extend(["", "## Important Warnings", ""])
    warnings = payload.get("warnings") or []
    if warnings:
        lines.extend(f"- {warning}" for warning in warnings)
    else:
        lines.append("- No automatic warning was generated.")

    per_file = test_evaluation.get("per_file") or []
    if per_file:
        lines.extend(["", "## Test Label Sets", ""])
        sorted_files = sorted(
            per_file,
            key=lambda item: float(
                (item.get("metrics") or {}).get("macro_f1") or 0.0
            ),
        )
        lines.extend(
            [
                "| File | Labeler | Machine | Project | Windows | Balanced Accuracy | Macro F1 |",
                "|---|---|---|---|---:|---:|---:|",
            ]
        )
        for item in sorted_files:
            metrics = item.get("metrics") or {}
            lines.append(
                f"| `{item.get('source_file')}` | "
                f"{item.get('labeler_id') or '-'} | "
                f"{item.get('machine') or '-'} | {item.get('project') or '-'} | "
                f"{item.get('windows', 0)} | "
                f"{_metric(metrics.get('balanced_accuracy'))} | "
                f"{_metric(metrics.get('macro_f1'))} |"
            )
    lines.append("")
    return "\n".join(lines)


def write_model_evaluation_reports(
    model_path: str,
    *,
    permutation_path: str | None = None,
    grouped_path: str | None = None,
    correlation_path: str | None = None,
    correlation_report_path: str | None = None,
) -> tuple[str, str]:
    permutation_path = permutation_path or _discover_artifact(
        model_path,
        ".permutation_importance.*.csv",
    )
    grouped_path = grouped_path or _discover_artifact(
        model_path,
        ".grouped_permutation_importance.*.csv",
    )
    correlation_path = correlation_path or _discover_artifact(
        model_path,
        ".feature_correlations.*.csv",
    )
    correlation_report_path = correlation_report_path or _discover_artifact(
        model_path,
        ".correlation_groups.*.md",
    )
    payload = _build_payload(
        model_path,
        permutation_path=permutation_path,
        grouped_path=grouped_path,
        correlation_path=correlation_path,
        correlation_report_path=correlation_report_path,
    )
    json_path = model_path + ".metrics.json"
    markdown_path = model_path + ".model_report.md"
    atomic_write_bytes(
        json_path,
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False).encode(
            "utf-8"
        ),
    )
    atomic_write_bytes(markdown_path, _render_markdown(payload).encode("utf-8"))
    return json_path, markdown_path
