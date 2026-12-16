#!/usr/bin/env python3
# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""
Interactive ML workbench for the labeling tool.

This script provides a terminal menu to:
- Train an ML model (directly via labeling_ml.train_from_aas)
- Analyze feature importance via permutation importance on a held-out split
- Approve evaluated model files for normal application use
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import pickle
import subprocess
import sys
import time
import traceback
import warnings
from collections import Counter
from datetime import datetime
from typing import Any, Optional

import numpy as np

if __package__ in (None, ""):
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    PACKAGE_DIR = os.path.dirname(SCRIPT_DIR)
    SOURCE_ROOT = os.path.dirname(PACKAGE_DIR)
    if SOURCE_ROOT not in sys.path:
        sys.path.insert(0, SOURCE_ROOT)

from labeling_tool.core.data_utils import (
    get_sample_rate,
    load_data_safe,
    parse_metadata_from_filename,
)
from labeling_tool.core.axis_selection import normalize_axis_selection
from labeling_tool.ml.feature_catalog import PRELABEL_FEATURE_NAMES, get_feature_category, get_feature_group_label
from labeling_tool.ml.workbench_analysis import cfg_from_bundle_for_analysis
from labeling_tool.io.annotation_json import (
    load_flat_labels_from_annotation_json,
    load_label_tracks_from_annotation_json,
)
from labeling_tool.ml.labeling_ml import (
    FEATURE_SCHEMA_VERSION,
    MLConfig,
    TARGET_MODE_LEGACY_MULTICLASS,
    TARGET_MODE_HIERARCHICAL_2PLUS3,
    TARGET_MODE_STABILITY_ONLY,
    TARGET_MODE_TRACK_AWARE_MULTICLASS,
    _build_data_index,
    _extract_metadata_from_annotation,
    _find_source_file,
    _filter_engaged_only_indices,
    _is_training_label_json_filename,
    _majority_label,
    _normalize,
    _select_axis_signal,
    _select_xyz_signals,
    _split_train_val_indices,
    _target_mode_keep_indices,
    build_hierarchical_engagement_targets,
    build_legacy_multiclass_training_targets,
    build_track_aware_training_targets,
    default_labels_dir,
    extract_feature_matrix,
    hierarchical_evaluation_truth,
    normalize_target_mode,
    train_from_aas,
)
from labeling_tool.ml.engagement_gate import SPINDLE_OFF_LABEL_ID
from labeling_tool.ml.model_reporting import (
    write_model_evaluation_reports,
)
from labeling_tool.ml.model_gate import (
    compute_model_sha256,
    load_model_manifest,
)
from labeling_tool.services.machine_identity import project_reference_from_metadata
from labeling_tool.runtime_config import REPO_ROOT, get_default_data_dir
from labeling_tool.services.ml_workbench_service import (
    approve_model as approve_model_service,
    build_permutation_importance_request,
    list_models as list_models_service,
    read_model_details as read_model_details_service,
    run_permutation_importance as run_permutation_importance_service,
    run_training as run_training_service,
    training_request_from_config,
)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATA_DIR = get_default_data_dir()
DEFAULT_PRODUCTION_MODEL_PATH = os.path.join(
    SCRIPT_DIR,
    "models",
    "ml_model-hierarchical-2plus3.pkl",
)
DEFAULT_MODEL_PATH = DEFAULT_PRODUCTION_MODEL_PATH
MODELS_DIR = os.path.join(SCRIPT_DIR, "models")
ANALYSIS_CACHE_DIR = os.path.join(SCRIPT_DIR, "models", ".analysis_cache")
ANALYSIS_CACHE_VERSION = 2
LABEL_REPORT_PATH = REPO_ROOT / "tools" / "reports" / "label_report.py"
IMPORTANT_FEATURE_PRESET_LABEL = "Wichtigste Features + robuste Orbit-Kennwerte"
IMPORTANT_FEATURE_PRESET_ID = "important_plus_robust_orbit"
IMPORTANT_FEATURE_PRESET_TOP_N = 12
IMPORTANT_FEATURE_EXTRA_NAME = "orbit_convex_hull_ratio_mean"
IMPORTANT_FEATURE_EXTRA_SECOND_NAME = "orbit_tortuosity_std"
IMPORTANT_FEATURE_EXTRA_THIRD_NAME = "orbit_bi_std_ratio"
IMPORTANT_FEATURE_EXTRA_FOURTH_NAME = "orbit_gi_raw_to_smooth_std_ratio"
AXIS_SELECTION_VALUES = ["x", "y", "z", "xy", "xz", "yz", "xyz"]
AXIS_SELECTION_LABELS = [
    "x",
    "y",
    "z",
    "x + y (RMS-combined)",
    "x + z (RMS-combined)",
    "y + z (RMS-combined)",
    "x + y + z (RMS-combined)",
]

_FEATURE_DESCRIPTIONS = {
    "rms": "Root mean square of the primary acceleration axis.",
    "acc_y_rms": "Root mean square of the Y acceleration axis.",
    "acc_z_rms": "Root mean square of the Z acceleration axis.",
    "ptp": "Difference between maximum and minimum acceleration.",
    "spec_entropy": "Distribution of vibration power over frequencies.",
    "entropy_permutation": "Diversity of local patterns in the sample order.",
    "axis_corr_xy": "Linear correlation between the X and Y acceleration signals.",
    "axis_corr_xz": "Linear correlation between the X and Z acceleration signals.",
    "axis_corr_yz": "Linear correlation between the Y and Z acceleration signals.",
    "order_tpf_energy_ratio": "Fraction of spectral energy near the tooth-pass order.",
    "order_tpf_harm_energy_ratio": "Fraction of spectral energy near tooth-pass orders one through four.",
}

_FEATURE_FAMILY_MEANINGS = {
    "amplitude": "measures the vibration level or range",
    "entropy": "describes the distribution or irregularity of the vibration signal",
    "correlation": "measures the relationship between two sensor axes",
    "order": "describes energy tied to the tooth-pass frequency",
}


def _input(prompt: str, default: Optional[str] = None) -> str:
    if default:
        prompt = f"{prompt} [{default}]: "
    else:
        prompt = f"{prompt}: "
    val = input(prompt).strip()
    return val or (default or "")


def _input_int(prompt: str, default: int, min_value: Optional[int] = None) -> int:
    while True:
        raw = _input(prompt, str(default))
        try:
            val = int(raw)
        except ValueError:
            print("Please enter an integer.")
            continue
        if min_value is not None and val < min_value:
            print(f"Value must be >= {min_value}.")
            continue
        return val


def _input_float(
    prompt: str,
    default: float,
    min_value: Optional[float] = None,
    max_value: Optional[float] = None,
) -> float:
    while True:
        raw = _input(prompt, str(default))
        try:
            val = float(raw)
        except ValueError:
            print("Please enter a number.")
            continue
        if min_value is not None and val < min_value:
            print(f"Value must be >= {min_value}.")
            continue
        if max_value is not None and val > max_value:
            print(f"Value must be <= {max_value}.")
            continue
        return val


def _choose(title: str, options: list[str], default_idx: int = 0) -> int:
    print(f"\n{title}")
    for i, opt in enumerate(options, start=1):
        suffix = " (default)" if i - 1 == default_idx else ""
        print(f"  {i}. {opt}{suffix}")
    while True:
        raw = input("Selection: ").strip()
        if not raw:
            return default_idx
        if raw.isdigit():
            idx = int(raw) - 1
            if 0 <= idx < len(options):
                return idx
        print("Invalid input.")


def _default_training_model_path(target_mode: str) -> str:
    if target_mode == TARGET_MODE_STABILITY_ONLY:
        base_name = "ml_model-stability-3class"
    elif target_mode == TARGET_MODE_HIERARCHICAL_2PLUS3:
        base_name = "ml_model-hierarchical-2plus3"
    elif target_mode == TARGET_MODE_TRACK_AWARE_MULTICLASS:
        base_name = "ml_model-track-aware-6class"
    else:
        base_name = "ml_model-legacy"
    return os.path.join(MODELS_DIR, f"{base_name}.pkl")


def _format_datetime_from_timestamp(timestamp: Any) -> str:
    try:
        return datetime.fromtimestamp(float(timestamp)).strftime("%Y-%m-%d %H:%M:%S")
    except (TypeError, ValueError, OSError, OverflowError):
        return "-"


def _parse_model_created_at(value: Any) -> Optional[float]:
    if value in (None, ""):
        return None
    text = str(value).strip()
    if not text:
        return None
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S"):
        try:
            return datetime.strptime(text, fmt).timestamp()
        except ValueError:
            continue
    return None


def _read_model_created_at_quiet(model_path: str) -> tuple[Optional[float], Optional[str]]:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with open(model_path, "rb") as f:
                bundle = pickle.load(f)
    except Exception:
        return None, None
    if not isinstance(bundle, dict):
        return None, None
    created_at = bundle.get("created_at")
    created_ts = _parse_model_created_at(created_at)
    if created_ts is None:
        return None, None
    return created_ts, str(created_at)


def _list_available_model_candidates(models_dir: str = MODELS_DIR) -> list[dict[str, Any]]:
    return [
        {
            "name": model.name,
            "path": model.path,
            "created_ts": model.created_ts,
            "created_text": model.created_text,
        }
        for model in list_models_service(models_dir)
    ]


def _choose_model_path(
    title: str = "Select ML Model",
    custom_prompt: str = "ML model path",
    default_path: str = DEFAULT_MODEL_PATH,
) -> str:
    candidates = _list_available_model_candidates()
    if not candidates:
        print(f"[INFO] No .pkl models found in {MODELS_DIR}.")
        return _input(custom_prompt, default_path)

    options = [
        f"{candidate['name']} (created: {candidate['created_text']})"
        for candidate in candidates
    ]
    options.append("Enter path manually")

    choice = _choose(title, options, default_idx=0)
    if choice == len(candidates):
        return _input(custom_prompt, default_path)
    return str(candidates[choice]["path"])


def _yes_no(prompt: str, default_yes: bool = True) -> bool:
    dflt = "y" if default_yes else "n"
    while True:
        raw = _input(f"{prompt} (y/n)", dflt).lower()
        if raw in ("j", "ja", "y", "yes"):
            return True
        if raw in ("n", "nein", "no"):
            return False
        print("Please enter 'y' or 'n'.")


def _feature_metadata(name: str) -> dict[str, str]:
    category = get_feature_category(name)
    return {
        "name": name,
        "category": category,
        "family": category,
        "family_label": get_feature_group_label(name),
        "family_meaning": _FEATURE_FAMILY_MEANINGS.get(category, ""),
        "description": _FEATURE_DESCRIPTIONS.get(name, ""),
    }


def _load_model_bundle(model_path: str) -> Optional[dict[str, Any]]:
    try:
        with open(model_path, "rb") as f:
            bundle = pickle.load(f)
    except Exception as exc:
        print(f"[ERROR] Model bundle could not be loaded: {exc}")
        traceback.print_exc()
        return None
    if not isinstance(bundle, dict):
        print("[ERROR] Unexpected model format: bundle is not a dictionary.")
        return None
    if "model" not in bundle:
        print("[ERROR] Invalid model bundle: 'model' is missing.")
        return None
    return bundle


def _format_metric(value: Any, digits: int = 4) -> str:
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return "-"


def _run_show_model_metrics() -> None:
    model_path = _choose_model_path(
        title="ML Model for Metric Display",
        custom_prompt="ML model path",
        default_path=DEFAULT_MODEL_PATH,
    )
    if not os.path.exists(model_path):
        print(f"[ERROR] Model not found: {model_path}")
        return

    try:
        details = read_model_details_service(
            model_path,
            allow_untrusted=True,
        )
    except Exception as exc:
        print(f"[ERROR] Model bundle could not be loaded: {exc}")
        return
    bundle = {
        "model_type": details.model_type,
        "prediction_scope": details.summary.target_mode,
        "trained_label_ids": list(details.trained_label_ids),
        "created_at": details.summary.created_text,
        "feature_names": list(details.feature_names),
        "feature_schema_version": details.summary.feature_schema_version,
        "runtime_versions": dict(details.runtime_versions),
        "validation_metrics": dict(details.validation_metrics),
        "test_evaluation": dict(details.test_evaluation),
        "dataset": dict(details.dataset),
        "split_manifest": dict(details.split_manifest),
        "validation_split": dict(details.validation_split),
        "config": dict(details.config),
        "rf_training": dict(details.rf_training),
        "classifier_training": dict(details.classifier_training),
    }

    feature_names = [
        str(name).strip() for name in (bundle.get("feature_names") or []) if str(name).strip()
    ]
    print("\n[INFO] Model bundle:")
    print(f"       Path: {model_path}")
    print(f"       Type: {bundle.get('model_type') or '-'}")
    print(
        "       Target mode: "
        f"{bundle.get('prediction_scope') or (bundle.get('config') or {}).get('target_mode') or TARGET_MODE_LEGACY_MULTICLASS}"
    )
    print(f"       Trained classes: {bundle.get('trained_label_ids') or '-'}")
    print(f"       Created: {bundle.get('created_at') or '-'}")
    print(
        "       Feature schema: "
        f"v{bundle.get('feature_schema_version', FEATURE_SCHEMA_VERSION)} "
        f"({bundle.get('feature_schema_hash') or '-'})"
    )
    print(f"       Feature count: {len(feature_names)}")

    split_meta = bundle.get("validation_split") or {}
    if isinstance(split_meta, dict) and split_meta:
        limit_files = split_meta.get("limit_files")
        limit_files_text = "all" if limit_files in (None, 0, "0") else str(limit_files)
        print("[INFO] Validation-Split:")
        print(
            "       "
            f"mode={split_meta.get('mode') or '-'}, "
            f"val_ratio={_format_metric(split_meta.get('val_ratio'), digits=3)}, "
            f"seed={split_meta.get('seed') if split_meta.get('seed') is not None else '-'}, "
            f"limit_files={limit_files_text}"
        )

    dataset_meta = bundle.get("dataset") or {}
    if dataset_meta:
        print("[INFO] Dataset:")
        print(
            "       "
            f"hash={dataset_meta.get('dataset_hash_sha256') or '-'}, "
            f"matched={dataset_meta.get('matched_files', 0)}, "
            f"skipped={dataset_meta.get('skipped_files', 0)}, "
            f"machines={dataset_meta.get('machines') or []}, "
            f"projects={dataset_meta.get('projects') or []}"
        )
    split_manifest = bundle.get("split_manifest") or {}
    if split_manifest:
        print("[INFO] Saved splits:")
        for split_name in ("train", "selection", "calibration", "test"):
            entry = split_manifest.get(split_name) or {}
            print(
                "       "
                f"{split_name:<11} files={entry.get('file_count', 0)} "
                f"windows={entry.get('windows', 0)} "
                f"classes={entry.get('class_counts') or {}}"
            )

    metrics = bundle.get("validation_metrics") or {}
    if not isinstance(metrics, dict) or not metrics:
        print("[INFO] No validation_metrics stored in the model bundle.")
    else:
        print("[INFO] Validation metrics:")
        print(
            "       "
            f"accuracy={_format_metric(metrics.get('accuracy'))}, "
            f"balanced_accuracy={_format_metric(metrics.get('balanced_accuracy'))}, "
            f"macro_f1={_format_metric(metrics.get('macro_f1'))}, "
            f"weighted_f1={_format_metric(metrics.get('weighted_f1'))}"
        )

        per_class = metrics.get("per_class") or []
        if isinstance(per_class, list) and per_class:
            print("[INFO] Per-Class:")
            for row in per_class:
                if not isinstance(row, dict):
                    continue
                label_name = str(row.get("label_name") or row.get("label_id") or "?")
                label_id = row.get("label_id")
                support = row.get("support")
                print(
                    "       "
                    f"{label_name:<16} "
                    f"id={label_id if label_id is not None else '-'} "
                    f"prec={_format_metric(row.get('precision'))} "
                    f"rec={_format_metric(row.get('recall'))} "
                    f"f1={_format_metric(row.get('f1'))} "
                    f"n={support if support is not None else '-'}"
                )

    test_evaluation = bundle.get("test_evaluation") or {}
    operational = (
        test_evaluation.get("human_verified_operational_track_metrics")
        or test_evaluation.get("operational_track_metrics")
        or {}
    )
    for track_name, track_metrics in operational.items():
        print(f"[INFO] Operational {track_name}:")
        print(
            "       "
            f"accuracy={_format_metric(track_metrics.get('accuracy'))}, "
            f"balanced_accuracy={_format_metric(track_metrics.get('balanced_accuracy'))}, "
            f"macro_f1={_format_metric(track_metrics.get('macro_f1'))}"
        )
    calibration = test_evaluation.get("probability_calibration") or {}
    if calibration.get("available"):
        print("[INFO] Probability calibration on test:")
        print(
            "       "
            f"ECE={_format_metric(calibration.get('expected_calibration_error'))}, "
            f"Brier={_format_metric(calibration.get('brier_multiclass'))}, "
            f"log_loss={_format_metric(calibration.get('log_loss'))}"
        )
    sample_pipeline = test_evaluation.get("sample_pipeline_evaluation") or {}
    if sample_pipeline.get("available"):
        temporal = sample_pipeline.get("segment_and_boundary_metrics") or {}
        segments = temporal.get("segments") or {}
        boundaries = temporal.get("boundaries") or {}
        print("[INFO] Sample-pipeline temporal metrics:")
        print(
            "       "
            f"segment_iou={_format_metric(segments.get('mean_iou'))}, "
            f"boundary_recall={_format_metric(boundaries.get('match_recall'))}, "
            f"boundary_mae_ms={_format_metric(boundaries.get('mae_ms'))}, "
            f"boundary_p90_ms={_format_metric(boundaries.get('p90_absolute_error_ms'))}"
        )
    for report_path in (
        model_path + ".model_report.md",
        model_path + ".metrics.json",
    ):
        if os.path.isfile(report_path):
            print(f"[INFO] Report: {report_path}")

    classifier_training = (
        bundle.get("classifier_training")
        or bundle.get("rf_training")
        or {}
    )
    if isinstance(classifier_training, dict) and classifier_training:
        print("[INFO] Classifier training:")
        print(
            "       Strategy: "
            f"{classifier_training.get('strategy') or '-'}"
        )
        print(
            "       Best score: "
            f"{_format_metric(classifier_training.get('best_score'))}"
        )
        best_params = classifier_training.get("best_params")
        if best_params:
            print(
                "       Best params: "
                f"{json.dumps(best_params, ensure_ascii=False, sort_keys=True)}"
            )


def _trained_label_ids_from_bundle(bundle: dict[str, Any]) -> list[int]:
    candidates = bundle.get("trained_label_ids")
    if candidates is None or len(candidates) == 0:
        model = bundle.get("model")
        candidates = getattr(model, "classes_", None)
    if candidates is None or len(candidates) == 0:
        candidates = (bundle.get("validation_metrics") or {}).get("label_ids")

    label_ids: list[int] = []
    for value in [] if candidates is None else candidates:
        try:
            label_id = int(value)
        except (TypeError, ValueError):
            continue
        if label_id not in label_ids:
            label_ids.append(label_id)
    return sorted(label_ids)


def _analysis_cache_metadata_payload(
    labels_dir: str,
    data_dir: str,
    cfg: MLConfig,
    feature_names: list[str],
    trained_label_ids: list[int],
    limit_files: Optional[int],
) -> dict[str, Any]:
    label_files = [
        os.path.join(labels_dir, name)
        for name in os.listdir(labels_dir)
        if _is_training_label_json_filename(name)
    ]
    label_files.sort()
    if limit_files:
        label_files = label_files[: int(limit_files)]

    label_manifest: list[dict[str, Any]] = []
    for path in label_files:
        try:
            stat = os.stat(path)
        except OSError:
            continue
        label_manifest.append(
            {
                "name": os.path.basename(path),
                "size": int(stat.st_size),
                "mtime_ns": int(stat.st_mtime_ns),
            }
        )

    return {
        "cache_version": ANALYSIS_CACHE_VERSION,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "labels_dir": os.path.realpath(labels_dir),
        "data_dir": os.path.realpath(data_dir),
        "cfg": cfg.to_dict(),
        "feature_names": [str(name) for name in feature_names],
        "trained_label_ids": [int(label_id) for label_id in trained_label_ids],
        "limit_files": int(limit_files) if limit_files is not None else None,
        "label_manifest": label_manifest,
    }


def _analysis_cache_path(
    labels_dir: str,
    data_dir: str,
    cfg: MLConfig,
    feature_names: list[str],
    trained_label_ids: list[int],
    limit_files: Optional[int],
) -> tuple[str, dict[str, Any]]:
    payload = _analysis_cache_metadata_payload(
        labels_dir,
        data_dir,
        cfg,
        feature_names,
        trained_label_ids,
        limit_files,
    )
    payload_json = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    cache_key = hashlib.sha1(payload_json.encode("utf-8", errors="ignore")).hexdigest()
    return os.path.join(ANALYSIS_CACHE_DIR, f"analysis_dataset_{cache_key}.npz"), payload


def _format_duration_seconds(seconds: float) -> str:
    try:
        total_seconds = max(0, int(round(float(seconds))))
    except (TypeError, ValueError):
        return "-"
    minutes, secs = divmod(total_seconds, 60)
    hours, minutes = divmod(minutes, 60)
    if hours > 0:
        return f"{hours:d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def _load_analysis_dataset_cache(
    cache_path: str,
) -> Optional[tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]]:
    if not os.path.exists(cache_path):
        return None
    try:
        with np.load(cache_path, allow_pickle=False) as cache_data:
            X = np.asarray(cache_data["X"], dtype=float)
            y = np.asarray(cache_data["y"], dtype=int)
            groups = np.asarray(cache_data["groups"])
            summary_raw = cache_data["summary_json"].tolist()
    except Exception:
        return None

    try:
        summary = json.loads(str(summary_raw))
    except Exception:
        return None
    if not isinstance(summary, dict):
        return None
    return X, y, groups, {str(k): v for k, v in summary.items()}


def _save_analysis_dataset_cache(
    cache_path: str,
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    summary: dict[str, Any],
    metadata: dict[str, Any],
) -> None:
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    np.savez_compressed(
        cache_path,
        X=np.asarray(X, dtype=float),
        y=np.asarray(y, dtype=int),
        groups=np.asarray(groups),
        summary_json=json.dumps(summary, sort_keys=True),
        metadata_json=json.dumps(metadata, sort_keys=True),
    )


def _get_or_build_analysis_dataset(
    labels_dir: str,
    data_dir: str,
    cfg: MLConfig,
    feature_names: list[str],
    trained_label_ids: list[int],
    limit_files: Optional[int] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any], dict[str, Any]]:
    cache_path, cache_metadata = _analysis_cache_path(
        labels_dir=labels_dir,
        data_dir=data_dir,
        cfg=cfg,
        feature_names=feature_names,
        trained_label_ids=trained_label_ids,
        limit_files=limit_files,
    )
    cached = _load_analysis_dataset_cache(cache_path)
    if cached is not None:
        X, y, groups, summary = cached
        return X, y, groups, summary, {"cache_hit": True, "cache_path": cache_path}

    X, y, groups, summary = _rebuild_feature_dataset_for_model(
        labels_dir=labels_dir,
        data_dir=data_dir,
        cfg=cfg,
        feature_names=feature_names,
        trained_label_ids=trained_label_ids,
        limit_files=limit_files,
    )
    _save_analysis_dataset_cache(
        cache_path=cache_path,
        X=X,
        y=y,
        groups=groups,
        summary=summary,
        metadata=cache_metadata,
    )
    return X, y, groups, summary, {"cache_hit": False, "cache_path": cache_path}


def _apply_analysis_training_filters(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    *,
    cfg: MLConfig,
    trained_label_ids: list[int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Apply the stored model's training filters to a rebuilt dataset."""
    X_filtered = np.asarray(X, dtype=float)
    y_filtered = np.asarray(y, dtype=int)
    groups_filtered = np.asarray(groups)
    summary: dict[str, Any] = {
        "raw_windows": int(y_filtered.size),
        "target_dropped_windows": 0,
        "spindle_off_dropped_windows": 0,
        "unsupported_label_dropped_windows": 0,
        "engaged_only_dropped_windows": 0,
        "engaged_only_applied": False,
    }

    def _keep(indices: np.ndarray) -> None:
        nonlocal X_filtered, y_filtered, groups_filtered
        X_filtered = X_filtered[indices]
        y_filtered = y_filtered[indices]
        groups_filtered = groups_filtered[indices]

    keep_idx = _target_mode_keep_indices(y_filtered, cfg.target_mode)
    summary["target_dropped_windows"] = int(y_filtered.size - keep_idx.size)
    _keep(keep_idx)

    if bool(getattr(cfg, "drop_spindle_off_class", False)):
        keep_idx = np.flatnonzero(y_filtered != int(SPINDLE_OFF_LABEL_ID))
        summary["spindle_off_dropped_windows"] = int(y_filtered.size - keep_idx.size)
        _keep(keep_idx)

    if trained_label_ids:
        keep_idx = np.flatnonzero(np.isin(y_filtered, trained_label_ids))
        summary["unsupported_label_dropped_windows"] = int(y_filtered.size - keep_idx.size)
        _keep(keep_idx)

    if bool(getattr(cfg, "train_engaged_only", False)):
        keep_idx = _filter_engaged_only_indices(y_filtered, groups_filtered)
        dropped = int(y_filtered.size - keep_idx.size)
        if keep_idx.size >= 10:
            summary["engaged_only_dropped_windows"] = dropped
            summary["engaged_only_applied"] = True
            _keep(keep_idx)

    return X_filtered, y_filtered, groups_filtered, summary


def _rebuild_feature_dataset_for_model(
    labels_dir: str,
    data_dir: str,
    cfg: MLConfig,
    feature_names: list[str],
    trained_label_ids: list[int],
    limit_files: Optional[int] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """
    Rebuild the windowed feature matrix for a stored hand-crafted model.

    Permutation importance only makes sense if the rebuilt dataset uses the
    same feature schema that the model was trained on.
    """

    label_files = [
        os.path.join(labels_dir, name)
        for name in os.listdir(labels_dir)
        if _is_training_label_json_filename(name)
    ]
    label_files.sort()
    if limit_files:
        label_files = label_files[: int(limit_files)]

    data_index = _build_data_index(data_dir)
    X_parts: list[np.ndarray] = []
    y_parts: list[np.ndarray] = []
    group_parts: list[str] = []
    skipped_files = 0
    matched_files = 0
    total_files = len(label_files)
    rebuild_started_at = time.perf_counter()

    def _print_progress(
        file_idx: int,
        label_path: str,
        *,
        status: str,
        detail: str,
        file_started_at: float,
    ) -> None:
        file_elapsed = time.perf_counter() - file_started_at
        elapsed_total = time.perf_counter() - rebuild_started_at
        remaining_files = max(0, total_files - file_idx)
        eta_seconds = (elapsed_total / file_idx) * remaining_files if file_idx > 0 else 0.0
        prefix = f"[INFO] Analysis rebuild [{file_idx}/{total_files}] {os.path.basename(label_path)}: "
        if status == "ok":
            print(
                prefix
                + f"{detail} in {file_elapsed:.1f}s "
                + f"(total: {matched_files} files, ETA ~{_format_duration_seconds(eta_seconds)})."
            )
            return
        print(
            prefix
            + f"skipped ({detail}) after {file_elapsed:.1f}s "
            + f"(ETA ~{_format_duration_seconds(eta_seconds)})."
        )

    for file_idx, label_path in enumerate(label_files, start=1):
        file_started_at = time.perf_counter()
        try:
            with open(label_path, "r") as f:
                label_doc = json.load(f)
        except Exception:
            skipped_files += 1
            _print_progress(
                file_idx,
                label_path,
                status="skip",
                detail="label JSON unreadable",
                file_started_at=file_started_at,
            )
            continue

        machine, rpm, source_file = _extract_metadata_from_annotation(label_doc)
        source_path = _find_source_file(label_path, data_index, source_file)
        if not source_path or not os.path.exists(source_path):
            skipped_files += 1
            _print_progress(
                file_idx,
                label_path,
                status="skip",
                detail="source file missing",
                file_started_at=file_started_at,
            )
            continue

        meta = parse_metadata_from_filename(source_path, data_dir=data_dir)
        project_reference = project_reference_from_metadata(meta)
        if not machine:
            machine = meta.get("machine", "")
        if rpm is None or rpm <= 0:
            rpm = meta.get("rpm")
        num_teeth_value = meta.get("num_teeth")
        if rpm is None or float(rpm) <= 0 or num_teeth_value is None:
            skipped_files += 1
            _print_progress(
                file_idx,
                label_path,
                status="skip",
                detail="measurement metadata missing",
                file_started_at=file_started_at,
            )
            continue
        num_teeth = int(num_teeth_value)

        data_mat = load_data_safe(
            source_path,
            machine_name=machine,
            project_key=project_reference,
            project_settings=meta.get("project_machine_settings"),
        )
        if data_mat is None:
            skipped_files += 1
            _print_progress(
                file_idx,
                label_path,
                status="skip",
                detail="MAT file unreadable",
                file_started_at=file_started_at,
            )
            continue

        signal = _select_axis_signal(data_mat, cfg.axis)
        axis_signal_x, axis_signal_y, axis_signal_z = _select_xyz_signals(data_mat)
        if signal is None or len(signal) < 10:
            skipped_files += 1
            _print_progress(
                file_idx,
                label_path,
                status="skip",
                detail="signal too short",
                file_started_at=file_started_at,
            )
            continue

        fs, _ = get_sample_rate(
            machine,
            os.path.basename(source_path),
            return_source=True,
            project_key=project_reference,
            project_settings=meta.get("project_machine_settings"),
        )
        if fs is None or fs <= 0:
            skipped_files += 1
            _print_progress(
                file_idx,
                label_path,
                status="skip",
                detail="sample rate missing",
                file_started_at=file_started_at,
            )
            continue
        if cfg.target_mode in {
            TARGET_MODE_LEGACY_MULTICLASS,
            TARGET_MODE_TRACK_AWARE_MULTICLASS,
            TARGET_MODE_HIERARCHICAL_2PLUS3,
        }:
            try:
                tracks = load_label_tracks_from_annotation_json(
                    label_path,
                    len(signal),
                    fs,
                )
            except Exception:
                tracks = None
            if tracks is None:
                labels, confidence = None, None
            elif cfg.target_mode == TARGET_MODE_LEGACY_MULTICLASS:
                labels, confidence = (
                    build_legacy_multiclass_training_targets(tracks)
                )
            else:
                labels, confidence = build_track_aware_training_targets(tracks)
        else:
            labels, confidence = load_flat_labels_from_annotation_json(
                label_path,
                len(signal),
                fs,
            )
        if labels is None:
            skipped_files += 1
            _print_progress(
                file_idx,
                label_path,
                status="skip",
                detail="labels unreadable",
                file_started_at=file_started_at,
            )
            continue
        if confidence is None or len(confidence) != len(labels):
            confidence = np.ones_like(labels, dtype=float)

        n = len(signal)
        if axis_signal_x is not None:
            n = min(n, len(axis_signal_x))
        if axis_signal_y is not None:
            n = min(n, len(axis_signal_y))
        if axis_signal_z is not None:
            n = min(n, len(axis_signal_z))
        n = min(n, len(labels), len(confidence))
        if n < 2:
            skipped_files += 1
            _print_progress(
                file_idx,
                label_path,
                status="skip",
                detail="too few samples",
                file_started_at=file_started_at,
            )
            continue

        signal = signal[:n]
        labels = labels[:n]
        confidence = confidence[:n]
        if axis_signal_x is not None:
            axis_signal_x = axis_signal_x[:n]
        if axis_signal_y is not None:
            axis_signal_y = axis_signal_y[:n]
        if axis_signal_z is not None:
            axis_signal_z = axis_signal_z[:n]

        # Reuse the productive feature path so this analysis matches the real
        # model input as closely as possible.
        X_file, windows = extract_feature_matrix(
            signal=signal,
            fs=fs,
            rpm=float(rpm),
            cfg=cfg,
            axis_signal_x=axis_signal_x,
            axis_signal_y=axis_signal_y,
            axis_signal_z=axis_signal_z,
            num_teeth=num_teeth,
        )
        if X_file.size == 0 or not windows:
            skipped_files += 1
            _print_progress(
                file_idx,
                label_path,
                status="skip",
                detail="no features extracted",
                file_started_at=file_started_at,
            )
            continue

        y_file = np.asarray(
            [
                _majority_label(labels[start:end], confidence[start:end])
                for start, end in windows
            ],
            dtype=int,
        )

        X_parts.append(X_file)
        y_parts.append(y_file)
        group_parts.extend([source_path] * len(y_file))
        matched_files += 1
        _print_progress(
            file_idx,
            label_path,
            status="ok",
            detail=f"{len(y_file)} windows",
            file_started_at=file_started_at,
        )

    if not X_parts:
        raise RuntimeError("No features reconstructed. Check labels and data paths.")

    X = np.vstack(X_parts)
    y = np.concatenate(y_parts)
    groups = np.asarray(group_parts)
    X, y, groups, filter_summary = _apply_analysis_training_filters(
        X,
        y,
        groups,
        cfg=cfg,
        trained_label_ids=trained_label_ids,
    )
    if y.size == 0:
        raise RuntimeError(
            "No analysis windows remain after applying the training filters stored in the model."
        )
    summary = {
        "label_files": len(label_files),
        "matched_files": matched_files,
        "skipped_files": skipped_files,
        "windows": int(X.shape[0]),
        "target_mode": cfg.target_mode,
        "trained_label_ids": [int(label_id) for label_id in trained_label_ids],
        **filter_summary,
    }
    return X, y, groups, summary


def _primary_score_from_name(scoring: str, y_true: np.ndarray, y_pred: np.ndarray) -> float:
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

    scoring = str(scoring or "").strip().lower()
    if scoring == "accuracy":
        return float(accuracy_score(y_true, y_pred))
    if scoring == "f1_macro":
        return float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    return float(balanced_accuracy_score(y_true, y_pred))


def _compute_permutation_importance_safe(
    model: Any,
    X_eval: np.ndarray,
    y_eval: np.ndarray,
    scoring: str,
    n_repeats: int,
    random_state: int,
) -> Any:
    from sklearn.inspection import permutation_importance
    from joblib import parallel_backend

    try:
        # Process workers can emit ResourceTracker shutdown errors with
        # Python 3.13 on macOS. Threads preserve parallelism without creating
        # child processes that need separate cleanup.
        with parallel_backend("threading"):
            return permutation_importance(
                model,
                X_eval,
                y_eval,
                scoring=scoring,
                n_repeats=n_repeats,
                random_state=random_state,
                n_jobs=-1,
            )
    except PermissionError:
        print(
            "[WARN] Parallel permutation importance is not allowed in this environment; "
            "falling back to serial execution (n_jobs=1)."
        )
        return permutation_importance(
            model,
            X_eval,
            y_eval,
            scoring=scoring,
            n_repeats=n_repeats,
            random_state=random_state,
            n_jobs=1,
        )


def _csv_key_from_scoring(scoring: str) -> str:
    return (
        str(scoring or "")
        .strip()
        .lower()
        .replace("-", "_")
        .replace(" ", "_")
        .replace("/", "_")
    )


def _save_permutation_importance_csv(
    out_path: str,
    ordered_features: list[str],
    rows_by_scoring: dict[str, list[dict[str, Any]]],
    scorings: list[str],
    n_repeats: int,
    eval_windows: int,
    baseline_scores: dict[str, float],
) -> None:
    lookups: dict[str, dict[str, dict[str, Any]]] = {}
    ranks: dict[str, dict[str, int]] = {}
    for scoring in scorings:
        rows = rows_by_scoring.get(scoring) or []
        lookups[scoring] = {str(row["feature"]): row for row in rows}
        ranks[scoring] = {str(row["feature"]): idx + 1 for idx, row in enumerate(rows)}

    with open(out_path, "w", newline="") as f:
        writer = csv.writer(f)
        header = ["feature"]
        for scoring in scorings:
            key = _csv_key_from_scoring(scoring)
            header.extend(
                [
                    f"rank_{key}",
                    f"importance_mean_{key}",
                    f"importance_std_{key}",
                    f"baseline_{key}",
                ]
            )
        header.extend(["n_repeats", "eval_windows"])
        writer.writerow(header)

        for feature in ordered_features:
            row_out: list[Any] = [feature]
            for scoring in scorings:
                info = lookups.get(scoring, {}).get(feature)
                if info is None:
                    row_out.extend(["", "", "", f"{baseline_scores.get(scoring, 0.0):.12f}"])
                    continue
                row_out.extend(
                    [
                        ranks[scoring].get(feature, ""),
                        f"{float(info['importance_mean']):.12f}",
                        f"{float(info['importance_std']):.12f}",
                        f"{baseline_scores.get(scoring, 0.0):.12f}",
                    ]
                )
            row_out.extend([int(n_repeats), int(eval_windows)])
            writer.writerow(row_out)


def _save_grouped_permutation_importance_csv(
    out_path: str,
    ordered_groups: list[dict[str, Any]],
    rows_by_scoring: dict[str, list[dict[str, Any]]],
    scorings: list[str],
    n_repeats: int,
    eval_windows: int,
    baseline_scores: dict[str, float],
) -> None:
    lookups: dict[str, dict[str, dict[str, Any]]] = {}
    ranks: dict[str, dict[str, int]] = {}
    for scoring in scorings:
        rows = rows_by_scoring.get(scoring) or []
        lookups[scoring] = {str(row["group_id"]): row for row in rows}
        ranks[scoring] = {str(row["group_id"]): idx + 1 for idx, row in enumerate(rows)}

    with open(out_path, "w", newline="") as f:
        writer = csv.writer(f)
        header = [
            "group_id",
            "group_label",
            "group_meaning",
            "group_size",
            "semantic_families",
            "features",
            "mean_abs_rho",
            "max_abs_rho",
        ]
        for scoring in scorings:
            key = _csv_key_from_scoring(scoring)
            header.extend(
                [
                    f"rank_{key}",
                    f"importance_mean_{key}",
                    f"importance_std_{key}",
                    f"baseline_{key}",
                ]
            )
        header.extend(["n_repeats", "eval_windows"])
        writer.writerow(header)

        lookup_by_id = {str(group["group_id"]): group for group in ordered_groups}
        for group in ordered_groups:
            group_id = str(group["group_id"])
            row_out: list[Any] = [
                group_id,
                group.get("group_label", ""),
                group.get("group_meaning", ""),
                int(group.get("size", 0)),
                "; ".join(group.get("semantic_families", [])),
                "; ".join(group.get("feature_names", [])),
                f"{float(group.get('mean_abs_rho', 0.0)):.12f}",
                f"{float(group.get('max_abs_rho', 0.0)):.12f}",
            ]
            lookup_group = lookup_by_id.get(group_id, group)
            for scoring in scorings:
                info = lookups.get(scoring, {}).get(group_id)
                if info is None:
                    row_out.extend(["", "", "", f"{baseline_scores.get(scoring, 0.0):.12f}"])
                    continue
                row_out.extend(
                    [
                        ranks[scoring].get(group_id, ""),
                        f"{float(info['importance_mean']):.12f}",
                        f"{float(info['importance_std']):.12f}",
                        f"{baseline_scores.get(scoring, 0.0):.12f}",
                    ]
                )
            row_out.extend([int(n_repeats), int(eval_windows)])
            writer.writerow(row_out)


def _save_correlation_pairs_csv(out_path: str, pairs: list[dict[str, Any]]) -> None:
    with open(out_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "feature_a",
                "feature_b",
                "rho_spearman",
                "abs_rho_spearman",
                "family_a",
                "family_b",
            ]
        )
        for row in pairs:
            meta_a = _feature_metadata(str(row["feature_a"]))
            meta_b = _feature_metadata(str(row["feature_b"]))
            writer.writerow(
                [
                    row["feature_a"],
                    row["feature_b"],
                    f"{float(row['rho']):.12f}",
                    f"{float(abs(row['rho'])):.12f}",
                    meta_a["family_label"],
                    meta_b["family_label"],
                ]
            )


def _normalize_matrix_for_bundle(bundle: dict[str, Any], X_matrix: np.ndarray) -> np.ndarray:
    X_out = np.asarray(X_matrix, dtype=float)
    if not bundle.get("normalize", True):
        return X_out
    mean = np.asarray(bundle.get("mean"), dtype=float)
    std = np.asarray(bundle.get("std"), dtype=float)
    if mean.ndim != 1 or std.ndim != 1 or len(mean) != X_out.shape[1] or len(std) != X_out.shape[1]:
        raise RuntimeError("Normalization parameters do not match the reconstructed feature matrix.")
    return _normalize(X_out, mean, std)


def _prepare_analysis_dataset(limit_context: str) -> Optional[dict[str, Any]]:
    model_path = _choose_model_path(
        title="ML Model for Analysis",
        custom_prompt="ML model path",
        default_path=DEFAULT_MODEL_PATH,
    )
    if not os.path.exists(model_path):
        print(f"[ERROR] Model not found: {model_path}")
        return None

    bundle = _load_model_bundle(model_path)
    if bundle is None:
        return None

    try:
        cfg, feature_names = cfg_from_bundle_for_analysis(bundle)
        trained_label_ids = _trained_label_ids_from_bundle(bundle)
    except Exception as exc:
        print(f"[ERROR] Model cannot be used for this analysis: {exc}")
        return None
    if not trained_label_ids:
        print("[ERROR] No trained classes could be determined from the model.")
        return None

    labels_dir = _input("Labels folder", default_labels_dir() or "")
    data_dir = _input(
        "Measurement data root (contains project folders)",
        DEFAULT_DATA_DIR if os.path.isdir(DEFAULT_DATA_DIR) else "",
    )
    if not _validate_existing_dir(labels_dir, "Labels folder"):
        return None
    if not _validate_existing_dir(data_dir, "Data folder"):
        return None

    split_meta = bundle.get("validation_split") or {}
    eval_mode_idx = _choose(
        "Evaluation Set",
        [
            "Reconstruct validation split (recommended)",
            "Evaluate the full dataset (optimistic)",
        ],
        default_idx=0,
    )

    val_ratio_default = float(split_meta.get("val_ratio", 0.2) or 0.2)
    seed_default = int(split_meta.get("seed", 7) or 7)
    limit_default = int(split_meta.get("limit_files", 0) or 0)

    val_ratio = 0.0
    seed = seed_default
    if eval_mode_idx == 0:
        val_ratio = _input_float("Validation share", val_ratio_default, min_value=0.05, max_value=0.5)
        seed = _input_int("Random seed for the split", seed_default, min_value=0)

    _print_limit_files_help(limit_context)
    limit_files = _input_int("Max loaded label files (0 = all)", limit_default, min_value=0)

    print("\n[INFO] Reconstructing the feature dataset for the model ...")
    print(
        "[INFO] Model classes: "
        + ", ".join(str(label_id) for label_id in trained_label_ids)
        + f" | target mode: {cfg.target_mode}"
    )
    try:
        X, y, groups, summary, cache_info = _get_or_build_analysis_dataset(
            labels_dir=labels_dir,
            data_dir=data_dir,
            cfg=cfg,
            feature_names=feature_names,
            trained_label_ids=trained_label_ids,
            limit_files=(None if limit_files == 0 else limit_files),
        )
    except Exception as exc:
        print(f"[ERROR] Feature dataset could not be reconstructed: {exc}")
        traceback.print_exc()
        return None
    if cache_info.get("cache_hit"):
        print(f"[INFO] Using analysis cache: {cache_info['cache_path']}")
    else:
        print(f"[INFO] Analysis cache updated: {cache_info['cache_path']}")
    raw_windows = int(summary.get("raw_windows", summary.get("windows", 0)) or 0)
    filtered_windows = int(summary.get("windows", 0) or 0)
    if raw_windows != filtered_windows:
        print(
            "[INFO] Training filters from model configuration: "
            f"{raw_windows} -> {filtered_windows} windows "
            f"(target mode: -{int(summary.get('target_dropped_windows', 0) or 0)}, "
            f"Spindle-Off: -{int(summary.get('spindle_off_dropped_windows', 0) or 0)}, "
            f"untrained classes: -{int(summary.get('unsupported_label_dropped_windows', 0) or 0)}, "
            f"Engagement: -{int(summary.get('engaged_only_dropped_windows', 0) or 0)})."
        )

    analysis_component = None
    if cfg.target_mode == TARGET_MODE_HIERARCHICAL_2PLUS3:
        component_idx = _choose(
            "Hierarchical Model Stage for Analysis",
            [
                "Engagement: Air Cut vs Cutting",
                "Stability: Chatter vs Stable vs Transition",
            ],
            default_idx=0,
        )
        bundle = dict(bundle)
        if component_idx == 0:
            analysis_component = "engagement"
            bundle["model"] = bundle.get("engagement_model")
            targets = build_hierarchical_engagement_targets(y)
            keep = np.flatnonzero(targets >= 0)
            X = X[keep]
            y = targets[keep]
            groups = groups[keep]
        else:
            analysis_component = "stability"
            bundle["model"] = (
                bundle.get("stability_model") or bundle.get("model")
            )
            stability_model = bundle.get("model")
            stability_classes = np.asarray(
                getattr(stability_model, "classes_", ()),
                dtype=int,
            )
            if stability_classes.size == 0:
                raise RuntimeError(
                    "The stability classifier does not expose its trained classes."
                )
            stability_truth = hierarchical_evaluation_truth(y, cfg)
            keep = np.flatnonzero(
                np.isin(stability_truth, stability_classes)
            )
            X = X[keep]
            y = stability_truth[keep]
            groups = groups[keep]
        if bundle.get("model") is None:
            raise RuntimeError(
                f"Model stage missing from bundle: {analysis_component}"
            )
        summary = dict(summary)
        summary["windows"] = int(len(y))
        summary["analysis_component"] = analysis_component

    if eval_mode_idx == 0:
        train_idx, val_idx = _split_train_val_indices(
            y,
            groups=groups,
            val_ratio=val_ratio,
            seed=seed,
            mode=cfg.split_mode,
        )
        if len(val_idx) == 0:
            print("[ERROR] Validation split is empty. Increase val_ratio.")
            return None
        eval_idx = val_idx
        print(
            "[INFO] Using reconstructed validation: "
            f"{len(val_idx)} windows (train: {len(train_idx)})."
        )
    else:
        train_idx = np.arange(len(y), dtype=int)
        eval_idx = np.arange(len(y), dtype=int)
        print(f"[INFO] Using the full reconstructed dataset: {len(eval_idx)} windows.")

    return {
        "model_path": model_path,
        "bundle": bundle,
        "cfg": cfg,
        "feature_names": feature_names,
        "X": X,
        "y": y,
        "groups": groups,
        "summary": summary,
        "train_idx": np.asarray(train_idx, dtype=int),
        "eval_idx": np.asarray(eval_idx, dtype=int),
        "seed_default": seed_default,
        "seed_effective": seed if eval_mode_idx == 0 else seed_default,
        "eval_mode_idx": eval_mode_idx,
        "analysis_component": analysis_component,
    }


def _prepare_standard_analysis_dataset(
    *,
    model_path: str,
    labels_dir: str,
    data_dir: str,
) -> dict[str, Any]:
    bundle = _load_model_bundle(model_path)
    if bundle is None:
        raise RuntimeError(f"Model could not be loaded: {model_path}")
    cfg, feature_names = cfg_from_bundle_for_analysis(bundle)
    trained_label_ids = _trained_label_ids_from_bundle(bundle)
    if not trained_label_ids:
        raise RuntimeError("No trained classes are stored in the model.")

    split_meta = bundle.get("validation_split") or {}
    val_ratio = float(split_meta.get("val_ratio", 0.2) or 0.0)
    seed = int(split_meta.get("seed", 7) or 7)
    limit_raw = split_meta.get("limit_files")
    limit_files = int(limit_raw) if limit_raw not in (None, 0, "0") else None

    print("[WORKFLOW 1/3] Reconstructing the model-matched feature dataset ...")
    X, y, groups, summary, cache_info = _get_or_build_analysis_dataset(
        labels_dir=labels_dir,
        data_dir=data_dir,
        cfg=cfg,
        feature_names=feature_names,
        trained_label_ids=trained_label_ids,
        limit_files=limit_files,
    )
    cache_kind = "used" if cache_info.get("cache_hit") else "created"
    print(f"[WORKFLOW] Analysis cache {cache_kind}: {cache_info.get('cache_path')}")

    train_idx = np.arange(len(y), dtype=int)
    eval_idx = np.arange(len(y), dtype=int)
    eval_mode = "full"
    split_manifest = bundle.get("split_manifest") or {}
    if isinstance(split_manifest, dict) and split_manifest.get("test"):
        relative_groups = np.asarray(
            [
                os.path.relpath(str(group), data_dir).replace("\\", "/")
                for group in groups.tolist()
            ]
        )

        def _manifest_sources(*names: str) -> set[str]:
            sources: set[str] = set()
            for name in names:
                entry = split_manifest.get(name) or {}
                for item in entry.get("files") or []:
                    source_file = str(item.get("source_file") or "").strip()
                    if source_file:
                        sources.add(source_file)
            return sources

        test_sources = _manifest_sources("test")
        development_sources = _manifest_sources("train", "selection")
        manifest_eval_idx = np.flatnonzero(np.isin(relative_groups, list(test_sources)))
        manifest_train_idx = np.flatnonzero(
            np.isin(relative_groups, list(development_sources))
        )
        if manifest_eval_idx.size and manifest_train_idx.size:
            eval_idx = manifest_eval_idx
            train_idx = manifest_train_idx
            eval_mode = "stored independent test"
    elif 0.0 < val_ratio < 1.0:
        candidate_train, candidate_val = _split_train_val_indices(
            y,
            groups=groups,
            val_ratio=val_ratio,
            seed=seed,
            mode=cfg.split_mode,
        )
        if len(candidate_val) > 0:
            train_idx = np.asarray(candidate_train, dtype=int)
            eval_idx = np.asarray(candidate_val, dtype=int)
            eval_mode = "validation"

    print(
        f"[WORKFLOW] Analysis set: {len(eval_idx)} windows ({eval_mode}), "
        f"correlations: {len(train_idx)} training windows."
    )
    return {
        "model_path": model_path,
        "bundle": bundle,
        "cfg": cfg,
        "feature_names": feature_names,
        "X": X,
        "y": y,
        "groups": groups,
        "summary": summary,
        "train_idx": train_idx,
        "eval_idx": eval_idx,
        "seed_effective": seed,
    }


def _run_hierarchical_standard_analysis(
    *,
    analysis: dict[str, Any],
    model_path: str,
    n_repeats: int,
    correlation_threshold: float,
) -> None:
    bundle = analysis["bundle"]
    feature_names = list(analysis["feature_names"])
    X = np.asarray(analysis["X"], dtype=float)
    y = np.asarray(analysis["y"], dtype=int)
    train_idx = np.asarray(analysis["train_idx"], dtype=int)
    eval_idx = np.asarray(analysis["eval_idx"], dtype=int)
    random_state = int(analysis["seed_effective"])
    X_normalized = _normalize_matrix_for_bundle(bundle, X)
    scorings = ["balanced_accuracy", "f1_macro"]
    scoring_label = "balanced_accuracy-f1_macro"

    cfg = MLConfig.from_dict(bundle.get("config") or {})
    engagement_targets = build_hierarchical_engagement_targets(y)
    stability_model = bundle.get("stability_model") or bundle.get("model")
    stability_classes = np.asarray(
        getattr(stability_model, "classes_", ()),
        dtype=int,
    )
    if stability_classes.size == 0:
        raise RuntimeError(
            "The stability classifier does not expose its trained classes."
        )
    stability_targets = hierarchical_evaluation_truth(y, cfg)
    component_specs = [
        (
            "engagement",
            bundle.get("engagement_model"),
            engagement_targets >= 0,
            engagement_targets,
        ),
        (
            "stability",
            stability_model,
            np.isin(stability_targets, stability_classes),
            stability_targets,
        ),
    ]
    for component_name, model, eligible, component_targets in component_specs:
        if model is None:
            raise RuntimeError(
                f"Hierarchical component model missing: {component_name}"
            )
        component_train_idx = train_idx[eligible[train_idx]]
        component_eval_idx = eval_idx[eligible[eval_idx]]
        if component_train_idx.size == 0 or component_eval_idx.size == 0:
            raise RuntimeError(
                f"No analysis windows remain for {component_name}."
            )
        X_train = X[component_train_idx]
        X_eval = X_normalized[component_eval_idx]
        y_eval = component_targets[component_eval_idx]
        y_pred = np.asarray(model.predict(X_eval), dtype=int)

        print(
            f"[WORKFLOW] Hierarchical component '{component_name}': "
            f"{len(component_train_idx)} train, "
            f"{len(component_eval_idx)} test windows."
        )
        baseline_scores: dict[str, float] = {}
        rows_by_scoring: dict[str, list[dict[str, Any]]] = {}
        for scoring in scorings:
            result = _compute_permutation_importance_safe(
                model,
                X_eval,
                y_eval,
                scoring,
                int(n_repeats),
                random_state,
            )
            baseline_scores[scoring] = _primary_score_from_name(
                scoring,
                y_eval,
                y_pred,
            )
            order = np.argsort(result.importances_mean)[::-1]
            rows_by_scoring[scoring] = [
                {
                    "feature": feature_names[int(index)],
                    "importance_mean": float(
                        result.importances_mean[int(index)]
                    ),
                    "importance_std": float(
                        result.importances_std[int(index)]
                    ),
                }
                for index in order
            ]

        permutation_path = (
            f"{model_path}.{component_name}.permutation_importance."
            f"{scoring_label}.csv"
        )
        _save_permutation_importance_csv(
            out_path=permutation_path,
            ordered_features=[
                str(row["feature"])
                for row in rows_by_scoring[scorings[0]]
            ],
            rows_by_scoring=rows_by_scoring,
            scorings=scorings,
            n_repeats=int(n_repeats),
            eval_windows=len(y_eval),
            baseline_scores=baseline_scores,
        )

        corr_matrix = _compute_spearman_correlation_matrix(X_train)
        correlation_groups, pairs = _build_correlation_clusters(
            corr_matrix,
            feature_names,
            float(correlation_threshold),
        )
        grouped_baselines, grouped_rows = (
            _compute_grouped_permutation_importance(
                model=model,
                X_eval=X_eval,
                y_eval=y_eval,
                groups=correlation_groups,
                scorings=scorings,
                n_repeats=int(n_repeats),
                random_state=random_state,
                progress_callback=lambda message, name=component_name: print(
                    f"[WORKFLOW] {name}: {message}",
                    flush=True,
                ),
            )
        )
        primary_rows = grouped_rows[scorings[0]]
        order_lookup = {
            str(row["group_id"]): index
            for index, row in enumerate(primary_rows)
        }
        ordered_groups = sorted(
            correlation_groups,
            key=lambda group: order_lookup.get(
                str(group["group_id"]),
                len(correlation_groups),
            ),
        )
        pairs_path = (
            f"{model_path}.{component_name}."
            "feature_correlations.spearman.csv"
        )
        grouped_path = (
            f"{model_path}.{component_name}."
            f"grouped_permutation_importance.{scoring_label}.csv"
        )
        correlation_report_path = (
            f"{model_path}.{component_name}."
            "correlation_groups.spearman.md"
        )
        _save_correlation_pairs_csv(pairs_path, pairs)
        _save_grouped_permutation_importance_csv(
            out_path=grouped_path,
            ordered_groups=ordered_groups,
            rows_by_scoring=grouped_rows,
            scorings=scorings,
            n_repeats=int(n_repeats),
            eval_windows=len(y_eval),
            baseline_scores=grouped_baselines,
        )
        _save_correlation_group_report(
            correlation_report_path,
            groups=ordered_groups,
            pairs=pairs,
            corr_matrix=corr_matrix,
            feature_names=feature_names,
            threshold=float(correlation_threshold),
            train_windows=len(component_train_idx),
            eval_windows=len(component_eval_idx),
            grouped_rows_by_scoring=grouped_rows,
            scorings=scorings,
        )
        print(f"[WORKFLOW] Saved: {permutation_path}")
        print(f"[WORKFLOW] Saved: {pairs_path}")
        print(f"[WORKFLOW] Saved: {grouped_path}")
        print(f"[WORKFLOW] Saved: {correlation_report_path}")

    metrics_path, model_report_path = write_model_evaluation_reports(
        model_path
    )
    print(f"[WORKFLOW] Saved: {metrics_path}")
    print(f"[WORKFLOW] Saved: {model_report_path}")
    print("[DONE] Hierarchical training-and-analysis workflow completed.")


def _run_standard_analysis_for_model(
    *,
    model_path: str,
    labels_dir: str,
    data_dir: str,
    n_repeats: int = 10,
    correlation_threshold: float = 0.9,
) -> None:
    """Run the standard feature analyses without further interactive prompts."""

    analysis = _prepare_standard_analysis_dataset(
        model_path=model_path,
        labels_dir=labels_dir,
        data_dir=data_dir,
    )
    if (
        normalize_target_mode(
            (analysis["bundle"].get("prediction_scope") or "")
        )
        == TARGET_MODE_HIERARCHICAL_2PLUS3
    ):
        _run_hierarchical_standard_analysis(
            analysis=analysis,
            model_path=model_path,
            n_repeats=int(n_repeats),
            correlation_threshold=float(correlation_threshold),
        )
        return
    bundle = analysis["bundle"]
    model = bundle.get("model")
    feature_names = list(analysis["feature_names"])
    X = np.asarray(analysis["X"], dtype=float)
    y = np.asarray(analysis["y"], dtype=int)
    train_idx = np.asarray(analysis["train_idx"], dtype=int)
    eval_idx = np.asarray(analysis["eval_idx"], dtype=int)
    random_state = int(analysis["seed_effective"])
    scorings = ["balanced_accuracy", "f1_macro"]
    scoring_label = "balanced_accuracy-f1_macro"

    X_eval = _normalize_matrix_for_bundle(bundle, X[eval_idx])
    y_eval = y[eval_idx]
    y_pred = model.predict(X_eval)

    print("[WORKFLOW 2/3] Berechne Permutation Importance ...")
    baseline_scores: dict[str, float] = {}
    rows_by_scoring: dict[str, list[dict[str, Any]]] = {}
    for scoring in scorings:
        print(f"[WORKFLOW] Permutation Importance: {scoring}")
        result = _compute_permutation_importance_safe(
            model,
            X_eval,
            y_eval,
            scoring,
            int(n_repeats),
            random_state,
        )
        baseline_scores[scoring] = _primary_score_from_name(scoring, y_eval, y_pred)
        order = np.argsort(result.importances_mean)[::-1]
        rows_by_scoring[scoring] = [
            {
                "feature": feature_names[int(index)],
                "importance_mean": float(result.importances_mean[int(index)]),
                "importance_std": float(result.importances_std[int(index)]),
            }
            for index in order
        ]

    permutation_path = (
        f"{model_path}.permutation_importance.{scoring_label}.csv"
    )
    _save_permutation_importance_csv(
        out_path=permutation_path,
        ordered_features=[
            str(row["feature"]) for row in rows_by_scoring[scorings[0]]
        ],
        rows_by_scoring=rows_by_scoring,
        scorings=scorings,
        n_repeats=int(n_repeats),
        eval_windows=len(y_eval),
        baseline_scores=baseline_scores,
    )
    print(f"[WORKFLOW] Saved: {permutation_path}")

    print("[WORKFLOW 3/3] Computing Spearman groups and grouped PI ...")
    corr_matrix = _compute_spearman_correlation_matrix(X[train_idx])
    correlation_groups, pairs = _build_correlation_clusters(
        corr_matrix,
        feature_names,
        float(correlation_threshold),
    )
    grouped_baselines, grouped_rows = _compute_grouped_permutation_importance(
        model=model,
        X_eval=X_eval,
        y_eval=y_eval,
        groups=correlation_groups,
        scorings=scorings,
        n_repeats=int(n_repeats),
        random_state=random_state,
        progress_callback=lambda message: print(
            f"[WORKFLOW] {message}",
            flush=True,
        ),
    )
    primary_rows = grouped_rows[scorings[0]]
    order_lookup = {
        str(row["group_id"]): index for index, row in enumerate(primary_rows)
    }
    ordered_groups = sorted(
        correlation_groups,
        key=lambda group: order_lookup.get(
            str(group["group_id"]),
            len(correlation_groups),
        ),
    )

    pairs_path = f"{model_path}.feature_correlations.spearman.csv"
    grouped_path = (
        f"{model_path}.grouped_permutation_importance.{scoring_label}.csv"
    )
    report_path = f"{model_path}.correlation_groups.spearman.md"
    _save_correlation_pairs_csv(pairs_path, pairs)
    _save_grouped_permutation_importance_csv(
        out_path=grouped_path,
        ordered_groups=ordered_groups,
        rows_by_scoring=grouped_rows,
        scorings=scorings,
        n_repeats=int(n_repeats),
        eval_windows=len(y_eval),
        baseline_scores=grouped_baselines,
    )
    _save_correlation_group_report(
        report_path,
        groups=ordered_groups,
        pairs=pairs,
        corr_matrix=corr_matrix,
        feature_names=feature_names,
        threshold=float(correlation_threshold),
        train_windows=len(train_idx),
        eval_windows=len(y_eval),
        grouped_rows_by_scoring=grouped_rows,
        scorings=scorings,
    )
    print(f"[WORKFLOW] Saved: {pairs_path}")
    print(f"[WORKFLOW] Saved: {grouped_path}")
    print(f"[WORKFLOW] Saved: {report_path}")
    metrics_path, model_report_path = write_model_evaluation_reports(
        model_path,
        permutation_path=permutation_path,
        grouped_path=grouped_path,
        correlation_path=pairs_path,
        correlation_report_path=report_path,
    )
    print(f"[WORKFLOW] Saved: {metrics_path}")
    print(f"[WORKFLOW] Saved: {model_report_path}")
    print("[DONE] Training and analysis workflow completed.")


def _compute_spearman_correlation_matrix(X_matrix: np.ndarray) -> np.ndarray:
    from scipy.stats import rankdata

    X = np.asarray(X_matrix, dtype=float)
    if X.ndim != 2 or X.shape[1] == 0:
        return np.zeros((0, 0), dtype=float)

    ranked = np.zeros_like(X, dtype=float)
    for idx in range(X.shape[1]):
        col = np.asarray(X[:, idx], dtype=float)
        finite_mask = np.isfinite(col)
        if not np.any(finite_mask):
            continue
        finite_values = col[finite_mask]
        if np.ptp(finite_values) <= 1e-12:
            ranked[finite_mask, idx] = 0.0
            continue
        ranked[finite_mask, idx] = rankdata(finite_values, method="average")

    corr = np.corrcoef(ranked, rowvar=False)
    corr = np.asarray(corr, dtype=float)
    if corr.ndim == 0:
        corr = np.array([[1.0]], dtype=float)
    corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
    np.fill_diagonal(corr, 1.0)
    return corr


def _group_label_from_features(feature_names: list[str]) -> tuple[str, str, list[str]]:
    metas = [_feature_metadata(name) for name in feature_names]
    family_labels = [meta["family_label"] for meta in metas]
    families_unique = list(dict.fromkeys(family_labels))
    family_counts = Counter(family_labels)
    dominant = family_counts.most_common(2)
    if len(feature_names) == 1:
        label = f"Singleton: {feature_names[0]}"
    elif len(dominant) == 1:
        label = dominant[0][0]
    else:
        label = f"{dominant[0][0]} + {dominant[1][0]}"

    unique_meanings = list(dict.fromkeys(meta["family_meaning"] for meta in metas))
    if len(unique_meanings) == 1:
        meaning = unique_meanings[0]
    else:
        meaning = (
            "Mixed group of several closely related signal aspects; "
            "the features react very similarly in the dataset and therefore share information."
        )
    return label, meaning, families_unique


def _build_correlation_clusters(
    corr_matrix: np.ndarray,
    feature_names: list[str],
    threshold: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    n_features = len(feature_names)
    adjacency: list[set[int]] = [set() for _ in range(n_features)]
    pairs: list[dict[str, Any]] = []
    for i in range(n_features):
        for j in range(i + 1, n_features):
            rho = float(corr_matrix[i, j])
            pairs.append(
                {
                    "feature_a": feature_names[i],
                    "feature_b": feature_names[j],
                    "i": i,
                    "j": j,
                    "rho": rho,
                }
            )
            if abs(rho) >= threshold:
                adjacency[i].add(j)
                adjacency[j].add(i)

    pairs.sort(key=lambda row: (-abs(float(row["rho"])), str(row["feature_a"]), str(row["feature_b"])))

    visited: set[int] = set()
    components: list[list[int]] = []
    for start in range(n_features):
        if start in visited:
            continue
        stack = [start]
        component: list[int] = []
        while stack:
            idx = stack.pop()
            if idx in visited:
                continue
            visited.add(idx)
            component.append(idx)
            for nxt in adjacency[idx]:
                if nxt not in visited:
                    stack.append(nxt)
        components.append(component)

    def _component_sort_key(component: list[int]) -> tuple[int, float, str]:
        if len(component) < 2:
            return (1, 0.0, feature_names[component[0]])
        vals = [
            abs(float(corr_matrix[i, j]))
            for pos, i in enumerate(component)
            for j in component[pos + 1 :]
        ]
        return (0, -len(component), -float(np.mean(vals) if vals else 0.0), feature_names[min(component)])

    components.sort(key=_component_sort_key)

    groups: list[dict[str, Any]] = []
    for group_idx, component in enumerate(components, start=1):
        component = sorted(component, key=lambda idx: feature_names[idx])
        within_pairs = [
            {
                "i": i,
                "j": j,
                "rho": float(corr_matrix[i, j]),
            }
            for pos, i in enumerate(component)
            for j in component[pos + 1 :]
        ]
        within_abs = [abs(row["rho"]) for row in within_pairs]
        feature_list = [feature_names[idx] for idx in component]
        group_label, group_meaning, families_unique = _group_label_from_features(feature_list)
        groups.append(
            {
                "group_id": f"G{group_idx:02d}",
                "feature_indices": component,
                "feature_names": feature_list,
                "size": len(component),
                "group_label": group_label,
                "group_meaning": group_meaning,
                "semantic_families": families_unique,
                "mean_abs_rho": float(np.mean(within_abs)) if within_abs else 0.0,
                "max_abs_rho": float(np.max(within_abs)) if within_abs else 0.0,
            }
        )
    return groups, pairs


def _feature_group_links(
    feature_index: int,
    group_indices: list[int],
    corr_matrix: np.ndarray,
    feature_names: list[str],
    threshold: float,
) -> str:
    links: list[tuple[float, float, str]] = []
    for other in group_indices:
        if other == feature_index:
            continue
        rho = float(corr_matrix[feature_index, other])
        links.append((abs(rho), rho, feature_names[other]))
    if not links:
        return f"No partner above threshold |rho| >= {threshold:.2f}; therefore this is a singleton."
    links.sort(key=lambda row: (-row[0], row[2]))
    top_links = links[:3]
    detail = ", ".join(f"{name} (rho={rho:.3f})" for _, rho, name in top_links)
    return f"Most strongly coupled with these features: {detail}."


def _save_correlation_group_report(
    out_path: str,
    *,
    groups: list[dict[str, Any]],
    pairs: list[dict[str, Any]],
    corr_matrix: np.ndarray,
    feature_names: list[str],
    threshold: float,
    train_windows: int,
    eval_windows: int,
    grouped_rows_by_scoring: dict[str, list[dict[str, Any]]],
    scorings: list[str],
) -> None:
    grouped_lookup = {
        scoring: {str(row["group_id"]): row for row in (grouped_rows_by_scoring.get(scoring) or [])}
        for scoring in scorings
    }
    with open(out_path, "w") as f:
        f.write("# Correlation Clusters and Grouped Permutation Importance\n\n")
        f.write(f"- Training windows for correlation: {int(train_windows)}\n")
        f.write(f"- Evaluation windows for grouped PI: {int(eval_windows)}\n")
        f.write(f"- Spearman threshold for grouping: |rho| >= {float(threshold):.2f}\n")
        f.write(
            "- Grouping logic: features are grouped as connected components in a correlation network.\n"
        )
        f.write(
            "  This means not every pair within a group must directly exceed the threshold; "
            "a feature can also belong to the same group through strong intermediate links.\n\n"
        )

        top_pairs = [row for row in pairs if abs(float(row["rho"])) >= threshold][:20]
        if top_pairs:
            f.write("## Strongest Correlation Pairs\n\n")
            for row in top_pairs:
                f.write(
                    f"- `{row['feature_a']}` <-> `{row['feature_b']}`: rho={float(row['rho']):.3f}\n"
                )
            f.write("\n")

        f.write("## Gruppen\n\n")
        for group in groups:
            feature_list = group["feature_names"]
            size = int(group["size"])
            f.write(
                f"### {group['group_id']} - {group['group_label']} ({size} Feature{'s' if size != 1 else ''})\n\n"
            )
            f.write(f"- Was die Gruppe aussagt: {group['group_meaning']}\n")
            f.write(f"- Semantische Familien: {', '.join(group['semantic_families'])}\n")
            f.write(f"- Mittlere absolute Korrelation in der Gruppe: {float(group['mean_abs_rho']):.3f}\n")
            f.write(f"- Maximale absolute Korrelation in der Gruppe: {float(group['max_abs_rho']):.3f}\n")
            for scoring in scorings:
                row = grouped_lookup.get(scoring, {}).get(str(group["group_id"]))
                if row is None:
                    continue
                f.write(
                    f"- Grouped PI {scoring}: mean={float(row['importance_mean']):.6f}, "
                    f"std={float(row['importance_std']):.6f}\n"
                )
            f.write("\n")
            for feature_name, feature_index in zip(feature_list, group["feature_indices"]):
                meta = _feature_metadata(feature_name)
                f.write(f"- `{feature_name}`\n")
                f.write(f"  Familie: {meta['family_label']}\n")
                f.write(f"  Aussage: {meta['description']}\n")
                f.write(
                    f"  Warum in dieser Gruppe: "
                    f"{_feature_group_links(feature_index, group['feature_indices'], corr_matrix, feature_names, threshold)}\n"
                )
            f.write("\n")


def _compute_grouped_permutation_importance(
    model: Any,
    X_eval: np.ndarray,
    y_eval: np.ndarray,
    groups: list[dict[str, Any]],
    scorings: list[str],
    n_repeats: int,
    random_state: int,
    progress_callback=None,
) -> tuple[dict[str, float], dict[str, list[dict[str, Any]]]]:
    baseline_pred = np.asarray(model.predict(X_eval), dtype=int)
    baseline_scores = {
        scoring: _primary_score_from_name(scoring, y_eval, baseline_pred)
        for scoring in scorings
    }
    rng = np.random.RandomState(int(random_state))
    rows_by_scoring: dict[str, list[dict[str, Any]]] = {scoring: [] for scoring in scorings}

    for group_index, group in enumerate(groups, start=1):
        if progress_callback is not None:
            progress_callback(
                f"Grouped PI [{group_index}/{len(groups)}] "
                f"{group['group_id']} ({group['group_label']})"
            )
        cols = np.asarray(group["feature_indices"], dtype=int)
        deltas: dict[str, list[float]] = {scoring: [] for scoring in scorings}
        for _ in range(n_repeats):
            permutation = rng.permutation(len(X_eval))
            X_perm = np.array(X_eval, copy=True)
            X_perm[:, cols] = X_eval[permutation][:, cols]
            pred_perm = np.asarray(model.predict(X_perm), dtype=int)
            for scoring in scorings:
                score_perm = _primary_score_from_name(scoring, y_eval, pred_perm)
                deltas[scoring].append(float(baseline_scores[scoring] - score_perm))

        for scoring in scorings:
            rows_by_scoring[scoring].append(
                {
                    "group_id": group["group_id"],
                    "group_label": group["group_label"],
                    "group_meaning": group["group_meaning"],
                    "importance_mean": float(np.mean(deltas[scoring])) if deltas[scoring] else 0.0,
                    "importance_std": float(np.std(deltas[scoring])) if deltas[scoring] else 0.0,
                }
            )

    for scoring in scorings:
        rows_by_scoring[scoring].sort(
            key=lambda row: (
                -float(row["importance_mean"]),
                str(row["group_label"]),
                str(row["group_id"]),
            )
        )
    return baseline_scores, rows_by_scoring


def _print_limit_files_help(context: str) -> None:
    print(
        "[INFO] limit_files: maximum number of loaded label JSON files. "
        "0 means all labeled files are used."
    )
    print(
        "[INFO] Purpose: useful for quick tests, debugging, and short comparison runs. "
        f"Context: {context}."
    )
    print(
        "[INFO] Note: the first N files after sorting are used, "
        "not a random sample."
    )


def _print_permutation_scoring_help() -> None:
    print(
        "[INFO] Scoring determines which model score is measured when a feature is shuffled."
    )
    print(
        "[INFO] Recommendation: review balanced_accuracy and f1_macro together. "
        "This shows both per-class detection quality and the influence of false positives."
    )
    print(
        "[INFO] balanced_accuracy is often more robust for a first pass. "
        "f1_macro is stricter because it requires both precision and recall; accuracy is often too optimistic here."
    )


def _run(cmd: list[str], env: Optional[dict] = None) -> int:
    print("\n> " + " ".join(cmd))
    try:
        return subprocess.call(cmd, env=env, cwd=REPO_ROOT)
    except KeyboardInterrupt:
        return 130


def _validate_existing_dir(path: str, label: str) -> bool:
    if not path or not os.path.isdir(path):
        print(f"[ERROR] {label} does not exist: {path}")
        return False
    return True


def _train_model(
    *,
    run_standard_analysis: bool = False,
    quick_defaults: bool = False,
) -> None:
    labels_dir = _input("Labels folder", default_labels_dir() or "")
    data_dir = _input(
        "Measurement data root (contains project folders)",
        DEFAULT_DATA_DIR if os.path.isdir(DEFAULT_DATA_DIR) else "",
    )

    if not _validate_existing_dir(labels_dir, "Labels folder"):
        return
    if not _validate_existing_dir(data_dir, "Data folder"):
        return

    model_type = "rf_only"
    target_mode = TARGET_MODE_TRACK_AWARE_MULTICLASS
    axis = "x"
    window_revs = 4.0
    min_win = 512
    max_win = 4096
    step_ratio = 0.5
    val_ratio = 0.2
    seed = 7
    limit_files = 0
    split_mode = "file"
    use_rebalance = True
    minority_labels = "2,4,6"
    minority_boost = 3.0
    drop_spindle_off = True
    rf_search = True

    if quick_defaults:
        target_mode_idx = _choose(
            "Classification Target",
            [
                "Hierarchical 2+3: Air Cut/Cutting + Chatter/Stable/Transition",
                "6 Classes: Air Cut / Entry / Stable / Chatter / Transition / Exit",
                "3 Classes: Chatter / Stable / Transition",
            ],
            default_idx=0,
        )
        target_mode = [
            TARGET_MODE_HIERARCHICAL_2PLUS3,
            TARGET_MODE_TRACK_AWARE_MULTICLASS,
            TARGET_MODE_STABILITY_ONLY,
        ][target_mode_idx]
        minority_labels = (
            "2"
            if target_mode
            in {
                TARGET_MODE_STABILITY_ONLY,
                TARGET_MODE_HIERARCHICAL_2PLUS3,
            }
            else "2,4,6"
        )
    else:
        model_options = [
            "rf_only (Random Forest only) [default]",
            "rf (Random Forest, Alias)",
            "centroid (without sklearn)",
            "logreg (scikit-learn)",
            "svm (scikit-learn)",
        ]
        model_idx = _choose("Model Type", model_options, default_idx=0)
        model_type = ["rf_only", "rf", "centroid", "logreg", "svm"][
            model_idx
        ]
        target_mode_idx = _choose(
            "Classification Target",
            [
                "Hierarchical 2+3: Air Cut/Cutting + Chatter/Stable/Transition",
                "Track-aware multiclass: Air Cut / Entry / Stable / Chatter / Transition / Exit",
                "Stability only: Chatter / Stable / Transition",
                "Legacy multiclass: plus Air Cut / combined Entry-Exit",
            ],
            default_idx=0,
        )
        target_mode = [
            TARGET_MODE_HIERARCHICAL_2PLUS3,
            TARGET_MODE_TRACK_AWARE_MULTICLASS,
            TARGET_MODE_STABILITY_ONLY,
            TARGET_MODE_LEGACY_MULTICLASS,
        ][target_mode_idx]

    if target_mode == TARGET_MODE_HIERARCHICAL_2PLUS3:
        model_type = "rf_only"
        print(
            "[INFO] Two Random Forests use the same feature vector: "
            "Air Cut/Cutting first, then Chatter/Stable/Transition. "
            "The rule-based engagement gate is not applied."
        )
    elif target_mode == TARGET_MODE_STABILITY_ONLY:
        print(
            "[INFO] The Random Forest learns only classes 0/1/2. "
            "Air Cut is still supplied by the engagement gate, and Spindle-Off "
            "is set by the deterministic override."
        )
    elif target_mode == TARGET_MODE_TRACK_AWARE_MULTICLASS:
        print(
            "[INFO] The model learns Air Cut, Entry, Exit, and the three "
            "stability classes directly from the separate tracks. "
            "Stable/Chatter/Transition are written to the process track as "
            "'Unknown Cutting'; Entry/Exit initially receive "
            "Stability Transition. The engagement gate does not override this model."
        )

    if not quick_defaults:
        axis_idx = _choose(
            "Signal Axis / Axis Set",
            AXIS_SELECTION_LABELS,
            default_idx=0,
        )
        axis = normalize_axis_selection(AXIS_SELECTION_VALUES[axis_idx])
        window_revs = _input_float("Window in revolutions", 4.0, min_value=0.25)
        min_win = _input_int("Min-Window (Samples)", 512, min_value=64)
        max_win = _input_int("Max-Window (Samples)", 4096, min_value=min_win)
        step_ratio = _input_float(
            "Step-Ratio (0.1-0.9)",
            0.5,
            min_value=0.1,
            max_value=0.9,
        )
        val_ratio = _input_float(
            "Independent test share (0-0.4)",
            0.2,
            min_value=0.05,
            max_value=0.4,
        )
        seed = _input_int("Random Seed", 7, min_value=0)
        _print_limit_files_help("Training")
        limit_files = _input_int(
            "Max loaded label files (0 = all)",
            0,
            min_value=0,
        )
        split_idx = _choose(
            "Split Mode",
            [
                "file (recommended, leakage-safe)",
                "window (quick test only)",
            ],
            default_idx=0,
        )
        split_mode = "file" if split_idx == 0 else "window"
        use_rebalance = _yes_no(
            "Use class rebalancing for RF?",
            default_yes=True,
        )
        minority_labels = _input(
            "Focus minority labels (CSV)",
            (
                "2"
                if target_mode
                in {
                    TARGET_MODE_STABILITY_ONLY,
                    TARGET_MODE_HIERARCHICAL_2PLUS3,
                }
                else "2,4,6"
                if target_mode == TARGET_MODE_TRACK_AWARE_MULTICLASS
                else "2,4"
            ),
        )
        minority_boost = _input_float(
            "Minority boost",
            3.0,
            min_value=1.0,
        )
        if target_mode == TARGET_MODE_LEGACY_MULTICLASS:
            drop_spindle_off = _yes_no(
                "Remove Spindle-Off from training?",
                default_yes=True,
            )
        rf_search = _yes_no(
            "Enable RF hyperparameter search?",
            default_yes=True,
        )
    else:
        print(
            "[INFO] Quick workflow: RF, file-based "
            "train/selection/calibration/test split and automatic "
            "standard analysis. Target and metric set were selected above."
        )

    model_out = _input(
        "Model output",
        (
            _default_training_model_path(target_mode)
            if quick_defaults
            else DEFAULT_MODEL_PATH
        ),
    )
    os.makedirs(os.path.dirname(os.path.abspath(model_out)), exist_ok=True)

    cfg = MLConfig(
        axis=axis,
        target_mode=target_mode,
        window_revs=window_revs,
        min_window_samples=min_win,
        max_window_samples=max_win,
        step_ratio=step_ratio,
        normalize=True,
        split_mode=split_mode,
        use_class_rebalancing=use_rebalance,
        minority_labels=minority_labels,
        minority_boost=minority_boost,
        rf_hyperparam_search=rf_search,
        seq_decode_enabled=(
            target_mode
            in {
                TARGET_MODE_STABILITY_ONLY,
                TARGET_MODE_HIERARCHICAL_2PLUS3,
            }
        ),
        seq_decode_mode=(
            "viterbi"
            if target_mode
            in {
                TARGET_MODE_STABILITY_ONLY,
                TARGET_MODE_HIERARCHICAL_2PLUS3,
            }
            else "off"
        ),
        seq_use_strict_rules=(
            target_mode
            in {
                TARGET_MODE_STABILITY_ONLY,
                TARGET_MODE_HIERARCHICAL_2PLUS3,
            }
        ),
        seq_boundary_snap=(target_mode == TARGET_MODE_STABILITY_ONLY),
        drop_spindle_off_class=drop_spindle_off,
        train_engaged_only=(target_mode == TARGET_MODE_STABILITY_ONLY),
        apply_engagement_gate=(target_mode == TARGET_MODE_STABILITY_ONLY),
    )

    print(f"[INFO] Training uses {len(PRELABEL_FEATURE_NAMES)} prelabeling features.")
    print("\n[INFO] Starte Training ...")
    try:
        request = training_request_from_config(
            labels_dir=labels_dir,
            data_dir=data_dir,
            model_path=model_out,
            model_type=model_type,
            cfg=cfg,
            val_ratio=val_ratio,
            seed=seed,
            limit_files=(None if limit_files == 0 else limit_files),
            run_analysis_after_training=False,
        )
        result = run_training_service(
            request,
            progress_callback=lambda stage, message, _fraction: print(
                f"[{stage.upper()}] {message}",
                flush=True,
            ),
            # Dependency injection preserves the expert Workbench's test seam
            # while all orchestration lives in the shared service.
            trainer=train_from_aas,
            report_writer=write_model_evaluation_reports,
        )
    except Exception as exc:
        print(f"[ERROR] Training failed: {exc}")
        traceback.print_exc()
        return

    metrics = dict(result.validation_metrics)
    if metrics:
        print(
            "[DONE] Validation: "
            f"acc={metrics.get('accuracy', 0.0):.3f}, "
            f"bal_acc={metrics.get('balanced_accuracy', 0.0):.3f}, "
            f"macro_f1={metrics.get('macro_f1', 0.0):.3f}"
        )
    print(f"[DONE] Model saved: {model_out}")
    if result.metrics_path:
        print(f"[DONE] Metrics JSON saved: {result.metrics_path}")
    if result.report_path:
        print(f"[DONE] Model report saved: {result.report_path}")
    if result.warning:
        print(f"[WARN] {result.warning}")
    if run_standard_analysis:
        print("\n[WORKFLOW] Starting standard analysis for the trained model ...")
        try:
            _run_standard_analysis_for_model(
                model_path=model_out,
                labels_dir=labels_dir,
                data_dir=data_dir,
            )
        except Exception as exc:
            print(f"[ERROR] Standard analysis failed: {exc}")
            traceback.print_exc()


def _run_permutation_importance() -> None:
    analysis = _prepare_analysis_dataset("Permutation Importance")
    if analysis is None:
        return
    model_path = str(analysis["model_path"])
    analysis_component = analysis.get("analysis_component")
    bundle = analysis["bundle"]
    feature_names = list(analysis["feature_names"])
    _print_permutation_scoring_help()
    scoring_idx = _choose(
        "Scoring for Permutation Importance",
        [
            "balanced_accuracy + f1_macro (recommended for comparison)",
            "balanced_accuracy (first orientation, recall-heavy)",
            "f1_macro (strenger, precision + recall)",
            "accuracy (simple, but often too optimistic)",
        ],
        default_idx=0,
    )
    scoring_options = [
        ["balanced_accuracy", "f1_macro"],
        ["balanced_accuracy"],
        ["f1_macro"],
        ["accuracy"],
    ]
    scorings = scoring_options[scoring_idx]
    scoring_label = "-".join(_csv_key_from_scoring(name) for name in scorings)
    n_repeats = _input_int("Number of permutation repeats", 10, min_value=1)
    max_eval_windows = _input_int("Max evaluation windows (0 = all)", 0, min_value=0)
    top_k = _input_int("How many features to display directly?", 25, min_value=1)
    out_path = _input(
        "CSV output",
        (
            f"{model_path}.{analysis_component}.permutation_importance."
            f"{scoring_label}.csv"
            if analysis_component
            else f"{model_path}.permutation_importance.{scoring_label}.csv"
        ),
    )
    X = np.asarray(analysis["X"], dtype=float)
    y = np.asarray(analysis["y"], dtype=int)
    summary = dict(analysis["summary"])
    eval_idx = np.asarray(analysis["eval_idx"], dtype=int)
    random_state = int(analysis["seed_effective"])
    if max_eval_windows > 0 and len(eval_idx) > max_eval_windows:
        rng = np.random.RandomState(random_state)
        eval_idx = np.sort(rng.choice(eval_idx, size=max_eval_windows, replace=False))
        print(f"[INFO] Evaluation windows randomly reduced to {len(eval_idx)}.")

    X_eval = np.asarray(X[eval_idx], dtype=float)
    y_eval = np.asarray(y[eval_idx], dtype=int)

    try:
        X_eval = _normalize_matrix_for_bundle(bundle, X_eval)
    except Exception as exc:
        print(f"[ERROR] {exc}")
        return

    try:
        from sklearn.inspection import permutation_importance
    except Exception as exc:
        print(f"[ERROR] scikit-learn permutation importance is not available: {exc}")
        return

    print("\n[INFO] Starting permutation importance ...")
    model = bundle.get("model")
    y_pred = model.predict(X_eval)
    baseline_scores: dict[str, float] = {}
    rows_by_scoring: dict[str, list[dict[str, Any]]] = {}
    for scoring in scorings:
        print(f"[INFO] Calculating score: {scoring}")
        try:
            result = _compute_permutation_importance_safe(
                model,
                X_eval,
                y_eval,
                scoring,
                n_repeats,
                random_state,
            )
        except Exception as exc:
            print(f"[ERROR] Permutation importance failed for {scoring}: {exc}")
            traceback.print_exc()
            return

        baseline_scores[scoring] = _primary_score_from_name(scoring, y_eval, y_pred)
        order = np.argsort(result.importances_mean)[::-1]
        rows: list[dict[str, Any]] = []
        for idx in order:
            rows.append(
                {
                    "feature": feature_names[int(idx)],
                    "importance_mean": float(result.importances_mean[int(idx)]),
                    "importance_std": float(result.importances_std[int(idx)]),
                }
            )
        rows_by_scoring[scoring] = rows

    ordered_features = [str(row["feature"]) for row in rows_by_scoring[scorings[0]]]

    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    _save_permutation_importance_csv(
        out_path=out_path,
        ordered_features=ordered_features,
        rows_by_scoring=rows_by_scoring,
        scorings=scorings,
        n_repeats=n_repeats,
        eval_windows=len(y_eval),
        baseline_scores=baseline_scores,
    )

    print("[DONE] Permutation importance saved:")
    print(f"       {out_path}")
    print(
        "[INFO] Dataset: "
        f"{summary['matched_files']} matching files, "
        f"{summary['skipped_files']} skipped, "
        f"{summary['windows']} windows reconstructed."
    )
    print("[INFO] Baseline scores on the evaluation set:")
    for scoring in scorings:
        print(f"       {scoring}={baseline_scores.get(scoring, 0.0):.4f}")
    print("[INFO] Interpretation: the larger the score drop during shuffling, the more important the feature.")
    for scoring in scorings:
        print(f"[INFO] Top-{top_k} features by {scoring}:")
        for row in rows_by_scoring[scoring][:top_k]:
            print(
                f"   {row['feature']:<36} "
                f"mean={row['importance_mean']:.6f} "
                f"std={row['importance_std']:.6f}"
            )
    print("[INFO] Negative values mean shuffling did not make the model worse, or even made it slightly better.")


def _approve_model_for_use() -> None:
    model_path = _choose_model_path(
        title="Approve Model for Normal Tool Use",
        custom_prompt="ML model path",
        default_path=DEFAULT_PRODUCTION_MODEL_PATH,
    )
    if not os.path.isfile(model_path):
        print(f"[ERROR] Model not found: {model_path}")
        return

    model_name = os.path.basename(model_path)
    model_hash = compute_model_sha256(model_path)
    if model_hash in set(load_model_manifest().values()):
        print(f"[INFO] Model is already approved: {model_name}")
        return

    metrics_path = model_path + ".metrics.json"
    if os.path.isfile(metrics_path):
        try:
            with open(metrics_path, "r", encoding="utf-8") as handle:
                report = json.load(handle)
            strict = (
                ((report.get("performance") or {}).get("strict_six_class"))
                or {}
            )
            print(
                "[INFO] Report: "
                f"balanced_accuracy={float(strict.get('balanced_accuracy') or 0.0):.3f}, "
                f"macro_f1={float(strict.get('macro_f1') or 0.0):.3f}"
            )
            for warning in (report.get("warnings") or [])[:8]:
                print(f"   [WARN] {warning}")
        except (OSError, ValueError, TypeError):
            print("[WARN] The existing metrics report could not be read.")
    else:
        print("[WARN] No metrics report was found for this model.")

    print(f"[INFO] Model: {model_path}")
    print(f"[INFO] SHA256: {model_hash}")
    print(
        "[INFO] Approval confirms only origin and file integrity, "
        "not model quality."
    )
    if not _yes_no("Approve this model?", default_yes=False):
        print("[INFO] Model approval canceled.")
        return

    try:
        manifest_path = approve_model_service(
            model_path,
            report_writer=write_model_evaluation_reports,
        )
    except Exception as exc:
        print(f"[ERROR] Model approval failed: {exc}")
        return
    print(f"[DONE] Model approved: {model_name}")
    print(f"[DONE] Manifest updated: {manifest_path}")
    print(
        "[INFO] The model can now be selected with Developer Mode disabled under "
        "Settings > Training > Active Model."
    )


def _run_correlation_and_grouped_permutation_importance() -> None:
    analysis = _prepare_analysis_dataset("Correlation analysis + grouped PI")
    if analysis is None:
        return

    model_path = str(analysis["model_path"])
    analysis_component = analysis.get("analysis_component")
    bundle = analysis["bundle"]
    feature_names = list(analysis["feature_names"])
    X = np.asarray(analysis["X"], dtype=float)
    y = np.asarray(analysis["y"], dtype=int)
    train_idx = np.asarray(analysis["train_idx"], dtype=int)
    eval_idx = np.asarray(analysis["eval_idx"], dtype=int)
    summary = dict(analysis["summary"])
    random_state = int(analysis["seed_effective"])

    corr_threshold = _input_float(
        "Correlation threshold |rho| for groups",
        0.9,
        min_value=0.5,
        max_value=0.999,
    )
    _print_permutation_scoring_help()
    scoring_idx = _choose(
        "Scoring for grouped permutation importance",
        [
            "balanced_accuracy + f1_macro (recommended for comparison)",
            "balanced_accuracy (first orientation, recall-heavy)",
            "f1_macro (strenger, precision + recall)",
            "accuracy (simple, but often too optimistic)",
        ],
        default_idx=0,
    )
    scoring_options = [
        ["balanced_accuracy", "f1_macro"],
        ["balanced_accuracy"],
        ["f1_macro"],
        ["accuracy"],
    ]
    scorings = scoring_options[scoring_idx]
    scoring_label = "-".join(_csv_key_from_scoring(name) for name in scorings)
    n_repeats = _input_int("Number of permutation repeats", 10, min_value=1)
    max_eval_windows = _input_int("Max evaluation windows (0 = all)", 0, min_value=0)
    top_k_groups = _input_int("How many groups to display directly?", 15, min_value=1)
    pairs_out_path = _input(
        "CSV output for correlation pairs",
        (
            f"{model_path}.{analysis_component}."
            "feature_correlations.spearman.csv"
            if analysis_component
            else f"{model_path}.feature_correlations.spearman.csv"
        ),
    )
    grouped_out_path = _input(
        "CSV output for grouped PI",
        (
            f"{model_path}.{analysis_component}."
            f"grouped_permutation_importance.{scoring_label}.csv"
            if analysis_component
            else f"{model_path}.grouped_permutation_importance."
            f"{scoring_label}.csv"
        ),
    )
    report_out_path = _input(
        "Markdown report output",
        (
            f"{model_path}.{analysis_component}."
            "correlation_groups.spearman.md"
            if analysis_component
            else f"{model_path}.correlation_groups.spearman.md"
        ),
    )

    X_train = np.asarray(X[train_idx], dtype=float)
    print("\n[INFO] Calculating Spearman correlation matrix on the training split ...")
    corr_matrix = _compute_spearman_correlation_matrix(X_train)
    groups, pairs = _build_correlation_clusters(corr_matrix, feature_names, corr_threshold)

    if max_eval_windows > 0 and len(eval_idx) > max_eval_windows:
        rng = np.random.RandomState(random_state)
        eval_idx = np.sort(rng.choice(eval_idx, size=max_eval_windows, replace=False))
        print(f"[INFO] Evaluation windows randomly reduced to {len(eval_idx)}.")

    X_eval = np.asarray(X[eval_idx], dtype=float)
    y_eval = np.asarray(y[eval_idx], dtype=int)
    try:
        X_eval = _normalize_matrix_for_bundle(bundle, X_eval)
    except Exception as exc:
        print(f"[ERROR] {exc}")
        return

    model = bundle.get("model")
    print("\n[INFO] Starting grouped permutation importance ...")
    baseline_scores, grouped_rows_by_scoring = _compute_grouped_permutation_importance(
        model=model,
        X_eval=X_eval,
        y_eval=y_eval,
        groups=groups,
        scorings=scorings,
        n_repeats=n_repeats,
        random_state=random_state,
        progress_callback=lambda message: print(f"[INFO] {message}", flush=True),
    )

    ordered_groups = [group for group in groups]
    primary_rows = grouped_rows_by_scoring[scorings[0]]
    order_lookup = {str(row["group_id"]): idx for idx, row in enumerate(primary_rows)}
    ordered_groups.sort(key=lambda group: order_lookup.get(str(group["group_id"]), len(ordered_groups)))

    for path in (pairs_out_path, grouped_out_path, report_out_path):
        out_dir = os.path.dirname(path)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)

    _save_correlation_pairs_csv(pairs_out_path, pairs)
    _save_grouped_permutation_importance_csv(
        out_path=grouped_out_path,
        ordered_groups=ordered_groups,
        rows_by_scoring=grouped_rows_by_scoring,
        scorings=scorings,
        n_repeats=n_repeats,
        eval_windows=len(y_eval),
        baseline_scores=baseline_scores,
    )
    _save_correlation_group_report(
        report_out_path,
        groups=ordered_groups,
        pairs=pairs,
        corr_matrix=corr_matrix,
        feature_names=feature_names,
        threshold=corr_threshold,
        train_windows=len(train_idx),
        eval_windows=len(y_eval),
        grouped_rows_by_scoring=grouped_rows_by_scoring,
        scorings=scorings,
    )

    multi_feature_groups = [group for group in ordered_groups if int(group["size"]) > 1]
    print("[DONE] Correlation analysis saved:")
    print(f"       Pairs:  {pairs_out_path}")
    print(f"       Report: {report_out_path}")
    print("[DONE] Grouped permutation importance saved:")
    print(f"       {grouped_out_path}")
    print(
        "[INFO] Dataset: "
        f"{summary['matched_files']} matching files, "
        f"{summary['skipped_files']} skipped, "
        f"{summary['windows']} windows reconstructed."
    )
    print(
        "[INFO] Correlation groups: "
        f"{len(ordered_groups)} groups total, "
        f"{len(multi_feature_groups)} with more than one feature."
    )
    print("[INFO] Baseline scores on the evaluation set:")
    for scoring in scorings:
        print(f"       {scoring}={baseline_scores.get(scoring, 0.0):.4f}")
    print("[INFO] Top correlated groups by grouped PI:")
    for scoring in scorings:
        print(f"[INFO] Top-{top_k_groups} groups by {scoring}:")
        for row in grouped_rows_by_scoring[scoring][:top_k_groups]:
            group = next((g for g in ordered_groups if g["group_id"] == row["group_id"]), None)
            if group is None:
                continue
            feature_preview = ", ".join(group["feature_names"][:4])
            if len(group["feature_names"]) > 4:
                feature_preview += ", ..."
            print(
                f"   {row['group_id']:<4} {group['group_label']:<30} "
                f"size={group['size']:<2} mean={row['importance_mean']:.6f} std={row['importance_std']:.6f}"
            )
            print(f"      {feature_preview}")


def _run_label_report() -> None:
    if not os.path.exists(LABEL_REPORT_PATH):
        print("[INFO] label_report.py is not present in this workspace.")
        return
    labels_dir = _input("Labels folder", default_labels_dir() or "")
    out_dir = _input("Report output folder", "reports")
    cmd = [sys.executable, str(LABEL_REPORT_PATH), "--labels-dir", labels_dir, "--out-dir", out_dir]
    _run(cmd)


def _run_calibrate_machine_baseline() -> None:
    from labeling_tool.ml.engagement_gate import (
        calibrate_machine_baseline,
        load_baseline_store,
        machine_slug,
    )

    store = load_baseline_store()
    existing = sorted(store.keys())
    if existing:
        print("[INFO] Existing baselines: " + ", ".join(existing))
    else:
        print("[INFO] No baselines saved yet.")

    machine = _input("Machine name", "").strip()
    if not machine:
        print("[WARN] No machine specified; canceled.")
        return
    project_key = _input(
        "Project key (optional; keeps equal machine aliases separate)",
        "",
    ).strip()

    labels_dir = _input("Labels folder", default_labels_dir() or "")
    data_dir = _input(
        "Measurement data root (contains project folders)",
        DEFAULT_DATA_DIR if os.path.isdir(DEFAULT_DATA_DIR) else "",
    )

    if not os.path.isdir(labels_dir):
        print(f"[ERROR] Labels folder not found: {labels_dir}")
        return
    if not os.path.isdir(data_dir):
        print(f"[ERROR] Data folder not found: {data_dir}")
        return

    print(f"[INFO] Calibrating baseline for machine '{machine}' (slug='{machine_slug(machine)}') ...")
    try:
        baseline = calibrate_machine_baseline(
            machine,
            labels_dir=labels_dir,
            data_dir=data_dir,
            **({"project_key": project_key} if project_key else {}),
            progress_cb=lambda msg: print(f"   {msg}"),
        )
    except Exception as exc:
        print(f"[ERROR] Calibration failed: {exc}")
        return

    print("[OK] Baseline saved:")
    print(f"   Total windows:    {baseline.get('n_windows')}")
    print(f"   Files used:       {baseline.get('n_files_used')}")
    print(f"   RMS median:       {baseline.get('rms_median'):.6g}")
    print(f"   RMS MAD-sigma:    {baseline.get('rms_mad_sigma'):.6g}")
    print(f"   TPF ratio median: {baseline.get('tpf_ratio_median'):.6g}")
    print(f"   TPF MAD-sigma:    {baseline.get('tpf_ratio_mad_sigma'):.6g}")


def _run_calibrate_machine_boundary() -> None:
    from labeling_tool.ml.boundary_calibration import (
        calibrate_machine_boundary,
        load_boundary_calibration_store,
    )
    from labeling_tool.ml.engagement_gate import machine_slug

    store = load_boundary_calibration_store()
    existing = sorted(store.keys())
    if existing:
        print("[INFO] Existing boundary calibrations: " + ", ".join(existing))
    else:
        print("[INFO] No boundary calibrations saved yet.")

    machine = _input("Machine name", "").strip()
    if not machine:
        print("[WARN] No machine specified; canceled.")
        return
    project_key = _input(
        "Project key (optional; keeps equal machine aliases separate)",
        "",
    ).strip()

    labels_dir = _input("Labels folder", default_labels_dir() or "")
    data_dir = _input(
        "Measurement data root (contains project folders)",
        DEFAULT_DATA_DIR if os.path.isdir(DEFAULT_DATA_DIR) else "",
    )
    axis = _input("Axis for calibration (x/y/z)", "x").strip().lower() or "x"
    if axis not in {"x", "y", "z"}:
        print(f"[WARN] Invalid axis '{axis}'; using x.")
        axis = "x"

    if not os.path.isdir(labels_dir):
        print(f"[ERROR] Labels folder not found: {labels_dir}")
        return
    if not os.path.isdir(data_dir):
        print(f"[ERROR] Data folder not found: {data_dir}")
        return

    print(
        f"[INFO] Calibrating Air Cut boundaries for machine '{machine}' "
        f"(slug='{machine_slug(machine)}', axis={axis}) ..."
    )
    try:
        calibration = calibrate_machine_boundary(
            machine,
            labels_dir=labels_dir,
            data_dir=data_dir,
            **({"project_key": project_key} if project_key else {}),
            axis=axis,
            progress_cb=lambda msg: print(f"   {msg}"),
        )
    except Exception as exc:
        print(f"[ERROR] Boundary calibration failed: {exc}")
        return

    def _fmt(value: object) -> str:
        try:
            return f"{float(value):.6g}"
        except (TypeError, ValueError):
            return "n/a"

    print("[OK] Boundary calibration saved:")
    print(f"   Total boundaries:        {calibration.get('n_boundaries')}")
    print(f"   Files used:              {calibration.get('n_files_used')}")
    print(f"   Files seen:              {calibration.get('n_files_seen')}")
    print(f"   Threshold Sigma median:  {_fmt(calibration.get('threshold_sigma_median'))}")
    print(f"   Threshold share median:  {_fmt(calibration.get('threshold_fraction_median'))}")
    print(f"   Post-Separation p10:     {_fmt(calibration.get('post_separation_sigma_p10'))}")


def _run_permutation_importance_via_service() -> None:
    """Collect expert terminal inputs, then delegate analysis to the service."""

    model_path = _choose_model_path(
        title="ML Model for Analysis",
        custom_prompt="ML model path",
        default_path=DEFAULT_MODEL_PATH,
    )
    if not os.path.isfile(model_path):
        print(f"[ERROR] Model not found: {model_path}")
        return
    bundle = _load_model_bundle(model_path)
    if bundle is None:
        return

    labels_dir = _input("Labels folder", default_labels_dir() or "")
    data_dir = _input(
        "Measurement data root (contains project folders)",
        DEFAULT_DATA_DIR if os.path.isdir(DEFAULT_DATA_DIR) else "",
    )
    if not _validate_existing_dir(labels_dir, "Labels folder"):
        return
    if not _validate_existing_dir(data_dir, "Data folder"):
        return

    split_meta = dict(bundle.get("validation_split") or {})
    evaluation_idx = _choose(
        "Evaluation Set",
        [
            "Stored independent test split (recommended)",
            "Reconstruct validation split",
            "Evaluate the full dataset (optimistic)",
        ],
        default_idx=0,
    )
    target_mode = normalize_target_mode(
        bundle.get("prediction_scope")
        or (bundle.get("config") or {}).get("target_mode")
    )
    component = None
    if target_mode == TARGET_MODE_HIERARCHICAL_2PLUS3:
        component_idx = _choose(
            "Hierarchical Model Stage for Analysis",
            [
                "Engagement: Air Cut vs Cutting",
                "Stability: Chatter vs Stable vs Transition",
            ],
            default_idx=0,
        )
        component = "engagement" if component_idx == 0 else "stability"

    _print_permutation_scoring_help()
    scoring_idx = _choose(
        "Scoring for Permutation Importance",
        [
            "balanced_accuracy + f1_macro (recommended for comparison)",
            "balanced_accuracy",
            "f1_macro",
            "accuracy",
        ],
        default_idx=0,
    )
    scoring_options = (
        ("balanced_accuracy", "f1_macro"),
        ("balanced_accuracy",),
        ("f1_macro",),
        ("accuracy",),
    )
    scorings = scoring_options[scoring_idx]
    n_repeats = _input_int("Number of permutation repeats", 10, min_value=1)
    max_eval_windows = _input_int(
        "Max evaluation windows (0 = all)",
        0,
        min_value=0,
    )
    top_k = _input_int(
        "How many features to display directly?",
        25,
        min_value=1,
    )
    limit_files = _input_int(
        "Max loaded label files (0 = all)",
        int(split_meta.get("limit_files", 0) or 0),
        min_value=0,
    )
    component_suffix = f".{component}" if component else ""
    scoring_suffix = "-".join(scorings)
    output_path = _input(
        "CSV output",
        (
            f"{model_path}{component_suffix}."
            f"permutation_importance.{scoring_suffix}.csv"
        ),
    )

    try:
        request = build_permutation_importance_request(
            model_path=model_path,
            labels_dir=labels_dir,
            data_dir=data_dir,
            output_path=output_path,
            scorings=scorings,
            n_repeats=n_repeats,
            max_eval_windows=max_eval_windows,
            evaluation_mode=("test", "validation", "full")[evaluation_idx],
            val_ratio=float(split_meta.get("val_ratio", 0.2) or 0.2),
            seed=int(split_meta.get("seed", 7) or 7),
            limit_files=(None if limit_files == 0 else limit_files),
            hierarchical_component=component,
        )
        result = run_permutation_importance_service(
            request,
            progress_callback=lambda stage, message, _fraction: print(
                f"[{stage.upper()}] {message}",
                flush=True,
            ),
        )
    except Exception as exc:
        print(f"[ERROR] Permutation importance failed: {exc}")
        traceback.print_exc()
        return

    print(f"[DONE] Permutation importance saved: {result.output_path}")
    print("[INFO] Baseline scores:")
    for scoring, score in result.baseline_scores.items():
        print(f"       {scoring}={float(score):.4f}")
    print(f"[INFO] Top-{top_k} features by {result.scorings[0]}:")
    for row in result.rows[:top_k]:
        print(
            f"   {str(row.get('feature', '')):<36} "
            f"mean={float(row.get('importance_mean', 0.0)):.6f} "
            f"std={float(row.get('importance_std', 0.0)):.6f}"
        )


def main() -> int:
    options = [
        "Train ML Model + Standard Analysis (choose target and metrics)",
        "Train ML Model",
        "Show Model Metrics",
        "Approve Model for Normal Tool Use",
        "Calculate Permutation Importance",
        "Calculate Correlation Clusters + Grouped PI",
        "Create Label Report",
        "Calibrate Air Cut Baseline (machine-wide)",
        "Calibrate Air Cut Boundaries (machine-wide)",
        "Exit",
    ]
    while True:
        try:
            choice = _choose("ML Workbench", options, default_idx=0)
        except (KeyboardInterrupt, EOFError):
            print("\n[INFO] ML Workbench beendet.")
            return 0
        if choice == 0:
            _train_model(run_standard_analysis=True, quick_defaults=True)
        elif choice == 1:
            _train_model()
        elif choice == 2:
            _run_show_model_metrics()
        elif choice == 3:
            _approve_model_for_use()
        elif choice == 4:
            _run_permutation_importance_via_service()
        elif choice == 5:
            _run_correlation_and_grouped_permutation_importance()
        elif choice == 6:
            _run_label_report()
        elif choice == 7:
            _run_calibrate_machine_baseline()
        elif choice == 8:
            _run_calibrate_machine_boundary()
        else:
            return 0


if __name__ == "__main__":
    raise SystemExit(main())
