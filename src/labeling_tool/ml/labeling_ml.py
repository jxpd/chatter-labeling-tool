#!/usr/bin/env python3
# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""
ML labeling module for pre-labeling.

This module is intentionally lightweight and modular. It provides:
- feature extraction for vibration signals
- training from AAS label exports
- model persistence (pickle)
- prediction to full-length label arrays

It supports a built-in centroid classifier (no extra dependencies) and
optionally scikit-learn models if installed.
"""

from __future__ import annotations

import json
import hashlib
import logging
import math
import os
import pickle
import sys
import time
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from labeling_tool.core.analysis_cache import (
    make_feature_cache_context,
    store_feature_matrix,
)
from labeling_tool.core.parallel_runtime import parallel_map_ordered

from labeling_tool.core.axis_selection import (
    compose_axis_selection_signal,
    normalize_axis_selection,
)
from labeling_tool.core.data_utils import (
    build_angle_batch_plan,
    get_sample_rate,
    extract_signal_axes,
    has_usable_encoder_signal,
    load_data_safe,
    parse_metadata_from_filename,
)
from labeling_tool.io.csv_import import is_likely_measurement_csv_path
from labeling_tool.runtime_config import is_project_machine_measurement_path
from labeling_tool.ml.feature_catalog import PRELABEL_FEATURE_NAMES
from labeling_tool.ml.feature_extraction import extract_features
from labeling_tool.ml.measurement_resolution import (
    encoder_rpm_from_batch_plan,
    resolve_inference_rpm,
    resolve_rpm_and_teeth,
)
from labeling_tool.ml.run_time_estimation import (
    PHASE_EXTRACTION,
    PHASE_MODELLING,
    estimate_remaining_seconds,
    estimate_total_seconds,
    format_duration,
    record_phase_duration,
)
from labeling_tool.ml.postprocessing_override import (
    apply_postproc_override_for_model,
    load_postproc_override,
)
from labeling_tool.ml.prediction_cache import (
    content_hash,
    load_feature_cache,
    save_feature_cache,
)
from labeling_tool.ml.model_gate import (
    check_bundle_compatibility,
    collect_runtime_versions,
    verify_model_trusted,
)
from labeling_tool.ml.training_selection import (
    FILE_ELIGIBILITY_ALL,
    SelectedTrainingLabelSet,
    normalize_file_eligibility,
    normalize_training_labeler_ids,
    select_training_label_sets,
)
from labeling_tool.io.annotation_json import (
    compute_file_sha256,
    load_flat_labels_from_annotation_json,
    load_label_tracks_from_annotation_json,
    load_label_training_metadata_from_annotation_json,
)
from labeling_tool.io.data_exchange_json import (
    DataExchangeValidationError,
    read_data_exchange_json,
)
from labeling_tool.label_schema import (
    ENGAGEMENT_MATERIAL_ENTRY,
    ENGAGEMENT_MATERIAL_EXIT,
    ENGAGEMENT_OUTSIDE_MATERIAL,
    ENGAGEMENT_SPINDLE_OFF,
    ENGAGEMENT_SPINDLE_STARTUP_POST,
    STABILITY_CHATTER,
    STABILITY_STABLE,
    STABILITY_TRANSITION,
    compose_legacy_labels_from_tracks,
    resolve_material_entry_exit_labels,
)
from labeling_tool.runtime_config import get_default_label_export_dir
from labeling_tool.sample_weight_policy import (
    compute_sample_weights,
    get_runtime_weight_policy,
)
from labeling_tool.services.machine_identity import (
    annotation_project_id,
    annotation_project_key,
    machine_slug,
    normalize_machine_scope,
    project_machine_scope,
)
from labeling_tool.ml.engagement_gate import (
    AIR_CUT_LABEL_ID as _GATE_AIR_CUT_LABEL_ID,
    SPINDLE_OFF_LABEL_ID as _GATE_SPINDLE_OFF_LABEL_ID,
    BaselineMissingError,
    apply_engagement_gate,
    load_machine_baseline,
)
from labeling_tool.ml.boundary_calibration import (
    load_machine_boundary_calibration,
)

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[str], None]
CancelCallback = Callable[[], bool]


def _emit_progress(progress_callback: ProgressCallback | None, message: str) -> None:
    if progress_callback is None:
        return
    progress_callback(str(message))


def _raise_if_cancelled(cancel_callback: CancelCallback | None) -> None:
    if cancel_callback is not None and bool(cancel_callback()):
        raise InterruptedError("ML prelabeling canceled by user.")


LABEL_NAMES = {
    0: "Chatter",
    1: "Stable",
    2: "Stability Transition",
    3: "Air Cut",
    4: "Entry",
    5: "Spindle Off",
    6: "Exit",
}
ALL_LABEL_IDS = tuple(sorted(LABEL_NAMES.keys()))
ENTRY_LABEL = 4
ENTRY_EXIT_LABEL = ENTRY_LABEL
EXIT_LABEL = 6
AIR_CUT_LABEL = 3
TARGET_MODE_LEGACY_MULTICLASS = "legacy_multiclass"
TARGET_MODE_STABILITY_ONLY = "stability_only"
TARGET_MODE_TRACK_AWARE_MULTICLASS = "track_aware_multiclass"
TARGET_MODE_HIERARCHICAL_2PLUS3 = "hierarchical_2plus3"
STABILITY_ONLY_LABEL_IDS = frozenset({0, 1, 2})


def _label_names_for_target_mode(target_mode: object) -> Dict[int, str]:
    """Return class names that match the selected target definition."""

    names = dict(LABEL_NAMES)
    if str(target_mode or "").strip().lower() == TARGET_MODE_LEGACY_MULTICLASS:
        # The historical flat comparison target merges both process
        # boundaries into class 4. Calling this class only "Entry" would make
        # the stored reports disagree with the actual training target.
        names[ENTRY_EXIT_LABEL] = "Entry / Exit"
    return names
TRACK_AWARE_LABEL_IDS = frozenset({0, 1, 2, AIR_CUT_LABEL, ENTRY_LABEL, EXIT_LABEL})
HIERARCHICAL_SOURCE_LABEL_IDS = TRACK_AWARE_LABEL_IDS
ENGAGEMENT_AIR_CUT = 0
ENGAGEMENT_CUTTING = 1


def normalize_target_mode(value: object) -> str:
    text = str(value or "").strip().lower()
    if text in {
        TARGET_MODE_STABILITY_ONLY,
        "stability",
        "three_class",
        "3_class",
    }:
        return TARGET_MODE_STABILITY_ONLY
    if text in {
        TARGET_MODE_HIERARCHICAL_2PLUS3,
        "hierarchical",
        "hierarchical_2_3",
        "hierarchical_2plus3",
        "2plus3",
        "2+3",
        "four_class",
        "4_class",
    }:
        return TARGET_MODE_HIERARCHICAL_2PLUS3
    if text in {
        TARGET_MODE_TRACK_AWARE_MULTICLASS,
        "track_aware",
        "six_class",
        "6_class",
        "multiclass",
    }:
        return TARGET_MODE_TRACK_AWARE_MULTICLASS
    return TARGET_MODE_LEGACY_MULTICLASS


DEFAULT_ML_WINDOW_REVS = 4.0
DEFAULT_ML_MIN_WINDOW_SAMPLES = 512
DEFAULT_ML_MAX_WINDOW_SAMPLES = 4096
DEFAULT_ML_STEP_RATIO = 0.5
WINDOWING_CONTRACT_VERSION = 1


@dataclass
class MLConfig:
    axis: str = "x"
    target_mode: str = TARGET_MODE_LEGACY_MULTICLASS
    window_revs: float = DEFAULT_ML_WINDOW_REVS
    min_window_samples: int = DEFAULT_ML_MIN_WINDOW_SAMPLES
    max_window_samples: int = DEFAULT_ML_MAX_WINDOW_SAMPLES
    step_ratio: float = DEFAULT_ML_STEP_RATIO
    # When set, use a fixed physical hop on every measurement instead of a
    # fraction of the effective feature-window length.  ``step_ratio`` remains
    # in the bundle for backward compatibility and as the fallback for older
    # callers that do not request a fixed prediction spacing.
    target_step_duration_ms: Optional[float] = None
    normalize: bool = True
    feature_set: str = "multiaxis_11"
    selected_feature_names: list[str] = field(
        default_factory=lambda: list(PRELABEL_FEATURE_NAMES)
    )
    split_mode: str = "file"  # file | operating_condition | window
    # Pins the test split to a fixed list of measurements instead of drawing it
    # at random. Two runs on different label sets only become comparable when
    # they are scored on the same signals; without a pin every run holds out its
    # own files, so a metric difference can be a difference in test data rather
    # than in the labels. Entries are ``<machine>/<measurement>.mat`` keys, see
    # ``normalize_test_split_key``.
    fixed_test_sources: Optional[List[str]] = None
    selection_ratio: float = 0.15
    calibration_ratio: float = 0.10
    use_class_rebalancing: bool = True
    use_annotation_weight_policy: bool = True
    rf_calibration_method: str = "sigmoid"  # off | sigmoid | isotonic
    rf_calibration_min_samples: int = 30
    minority_labels: str = "2,5"
    minority_boost: float = 2.0
    rf_hyperparam_search: bool = True
    # Random-Forest controls. The compact search includes this user-selected
    # configuration as its first candidate, so explicit choices are never
    # silently discarded when search is enabled.
    rf_n_estimators: int = 400
    rf_max_depth: Optional[int] = None
    rf_min_samples_split: int = 2
    rf_min_samples_leaf: int = 2
    rf_max_features: object = "sqrt"
    rf_bootstrap: bool = True
    rf_class_weight: Optional[str] = "balanced_subsample"
    # Initial SVM controls. Probability calibration remains isolated on the
    # calibration split instead of enabling SVC's internal cross-validation.
    svm_hyperparam_search: bool = True
    svm_kernel: str = "rbf"
    svm_c: float = 1.0
    svm_gamma: object = "scale"
    svm_degree: int = 3
    svm_class_weight: Optional[str] = "balanced"
    seq_decode_enabled: bool = True
    seq_decode_mode: str = "viterbi"  # viterbi | smooth | off
    seq_proba_smooth_windows: int = 3
    seq_min_run_windows: int = 2
    # Optional physical minimum duration for decoded label runs.  The value is
    # converted to a per-measurement window count using the *effective* hop.
    # ``None`` preserves the established ``seq_min_run_windows`` behaviour.
    seq_min_run_duration_ms: Optional[float] = None
    seq_stay_bias: float = 1.0
    seq_use_strict_rules: bool = True
    seq_entry_exit_context_radius: int = 2
    seq_boundary_snap: bool = True
    # Rule-based engagement-gate controls for stability-only bundles. The
    # hierarchical 2+3 target trains its own binary engagement classifier and
    # therefore does not use these thresholds. When ``train_engaged_only`` is
    # True, air-cut (3) and spindle-off (5) windows are filtered from the
    # training set (except at run boundaries); the RF then focuses on the
    # engaged-region classification problem only. At inference time, the gate
    # runs before Viterbi and forces non-engaged windows to label 3; it requires
    # a calibrated baseline for the current machine (see ml/engagement_gate.py).
    train_engaged_only: bool = True
    apply_engagement_gate: bool = True
    engagement_k_mad: float = 3.0
    engagement_tpf_rms_guard_k_mad: float = 1.0
    engagement_adaptive_rms_enabled: bool = True
    hierarchical_cutting_boost: float = 2.0
    hierarchical_cutting_threshold: float = 0.45
    # Drop spindle-off (label 5) entirely from training (not just interior).
    # The spindle-off override and engagement gate handle it deterministically
    # at inference, so keeping it as a training target only dilutes RF mass.
    drop_spindle_off_class: bool = True
    # How the human "Stability Transition" label (class 2) is counted in
    # training and evaluation: "transition" (own class), "stable" (-> 1),
    # "unstable" (-> 0), or "discard". For hierarchical models a discarded
    # transition window is kept for the engagement stage and only dropped from
    # the stability stage; flat targets drop the window entirely.
    transition_target: str = "transition"
    # Whether windows inside a tool entry/exit process segment feed the
    # stability stage ("include", using their real stability label) or are
    # excluded from it ("discard"). Hierarchical targets retain these windows
    # for the engagement stage. The flat architecture-comparison target cannot
    # represent process and stability independently, so ``discard`` removes the
    # boundary windows from that target altogether.
    entry_exit_stability: str = "include"

    def to_dict(self) -> Dict:
        return asdict(self)

    @staticmethod
    def from_dict(data: Dict) -> "MLConfig":
        cfg = MLConfig()
        for k, v in (data or {}).items():
            if hasattr(cfg, k):
                setattr(cfg, k, v)
        cfg.axis = normalize_axis_selection(cfg.axis)
        cfg.target_mode = normalize_target_mode(cfg.target_mode)
        return cfg


def _windowing_contract(cfg: MLConfig) -> Dict[str, object]:
    """Serializable temporal geometry shared by training and inference."""

    return {
        "version": WINDOWING_CONTRACT_VERSION,
        "rpm_priority": "encoder_then_nominal",
        "window_revs": float(cfg.window_revs),
        "min_window_samples": int(cfg.min_window_samples),
        "max_window_samples": int(cfg.max_window_samples),
        "step_ratio": float(cfg.step_ratio),
        "target_step_duration_ms": (
            None
            if cfg.target_step_duration_ms is None
            else float(cfg.target_step_duration_ms)
        ),
        "window_iteration": "range(0,n-win,step)",
        "paint_alignment": "center",
    }


def _validate_windowing_contract(
    cfg: MLConfig,
    stored_contract: object,
) -> Dict[str, object]:
    """Reject silent training/inference temporal-geometry drift."""

    runtime_contract = _windowing_contract(cfg)
    if not isinstance(stored_contract, dict):
        return runtime_contract
    mismatches = {
        key: {
            "trained": stored_contract.get(key),
            "inference": runtime_contract.get(key),
        }
        for key in (
            "window_revs",
            "min_window_samples",
            "max_window_samples",
            "step_ratio",
            "target_step_duration_ms",
            "window_iteration",
            "paint_alignment",
        )
        if stored_contract.get(key) != runtime_contract.get(key)
    }
    if mismatches:
        raise RuntimeError(
            "Training/inference window semantics differ: "
            + json.dumps(mismatches, sort_keys=True)
        )
    return dict(stored_contract)

FEATURE_SCHEMA_VERSION = 11


def _is_training_label_json_filename(filename: object) -> bool:
    name = os.path.basename(str(filename or "")).strip().lower()
    return name.endswith(".json") and name not in {"scan_cache.json"}


class CentroidClassifier:
    def __init__(self):
        self.centroids: Dict[int, np.ndarray] = {}
        self.classes_: List[int] = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self.classes_ = sorted(set(int(v) for v in y.tolist()))
        for c in self.classes_:
            self.centroids[c] = np.mean(X[y == c], axis=0)

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self.classes_:
            return np.zeros(len(X), dtype=int)
        centroids = np.stack([self.centroids[c] for c in self.classes_], axis=0)
        # Euclidean distance
        dists = np.linalg.norm(X[:, None, :] - centroids[None, :, :], axis=2)
        idx = np.argmin(dists, axis=1)
        return np.array([self.classes_[i] for i in idx], dtype=int)


def _build_rf_model(
    n_estimators: int = 400,
    max_depth: Optional[int] = None,
    min_samples_split: int = 2,
    min_samples_leaf: int = 2,
    max_features="sqrt",
    bootstrap: bool = True,
    class_weight: Optional[str] = "balanced_subsample",
    random_state: int = 42,
):
    from sklearn.ensemble import RandomForestClassifier

    return RandomForestClassifier(
        n_estimators=int(n_estimators),
        max_depth=max_depth,
        min_samples_split=int(min_samples_split),
        min_samples_leaf=int(min_samples_leaf),
        max_features=max_features,
        bootstrap=bool(bootstrap),
        class_weight=class_weight,
        random_state=int(random_state),
        n_jobs=-1,
    )


def _normalize_svm_gamma(value: object) -> str | float:
    """Return an SVC-compatible gamma value from persisted/UI input."""

    text = str(value or "scale").strip().lower()
    if text in {"scale", "auto"}:
        return text
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return "scale"
    return numeric if numeric > 0 else "scale"


def _build_svm_model(
    *,
    kernel: str = "rbf",
    c_value: float = 1.0,
    gamma: object = "scale",
    degree: int = 3,
    class_weight: Optional[str] = "balanced",
    random_state: int = 42,
):
    """Build an SVC that is calibrated later on an isolated split."""

    from sklearn.svm import SVC

    normalized_kernel = str(kernel or "rbf").strip().lower()
    if normalized_kernel not in {"rbf", "linear", "poly", "sigmoid"}:
        normalized_kernel = "rbf"
    return SVC(
        kernel=normalized_kernel,
        C=max(1e-6, float(c_value)),
        gamma=_normalize_svm_gamma(gamma),
        degree=max(1, int(degree)),
        class_weight=class_weight,
        probability=False,
        decision_function_shape="ovr",
        cache_size=1024,
        random_state=int(random_state),
    )


def _try_build_sklearn_model(model_type: str, cfg: Optional[MLConfig] = None):
    model_type = (model_type or "").lower()
    cfg = cfg or MLConfig()
    try:
        if model_type in ("rf_only", "rf", "random_forest"):
            return _build_rf_model(
                n_estimators=cfg.rf_n_estimators,
                max_depth=cfg.rf_max_depth,
                min_samples_split=cfg.rf_min_samples_split,
                min_samples_leaf=cfg.rf_min_samples_leaf,
                max_features=cfg.rf_max_features,
                bootstrap=cfg.rf_bootstrap,
                class_weight=cfg.rf_class_weight,
            )
        if model_type in ("logreg", "logistic"):
            from sklearn.linear_model import LogisticRegression
            return LogisticRegression(max_iter=200, n_jobs=-1, multi_class="auto")
        if model_type in ("svm", "svc"):
            return _build_svm_model(
                kernel=cfg.svm_kernel,
                c_value=cfg.svm_c,
                gamma=cfg.svm_gamma,
                degree=cfg.svm_degree,
                class_weight=cfg.svm_class_weight,
            )
    except Exception:
        return None
    return None


def _feature_schema_hash(feature_names: List[str]) -> str:
    payload = "\n".join(str(v) for v in feature_names).encode("utf-8", errors="ignore")
    return hashlib.sha1(payload).hexdigest()[:16]


def _parse_label_list(raw: str) -> List[int]:
    labels: List[int] = []
    for part in str(raw or "").split(","):
        part = part.strip()
        if not part:
            continue
        try:
            labels.append(int(part))
        except ValueError:
            continue
    return labels


def _compute_training_sample_weights(
    y: np.ndarray,
    cfg: MLConfig,
) -> Optional[np.ndarray]:
    if not bool(cfg.use_class_rebalancing):
        return None
    if y is None or len(y) == 0:
        return None

    y = np.asarray(y, dtype=int)
    unique, counts = np.unique(y, return_counts=True)
    if len(unique) <= 1:
        return None

    total = float(np.sum(counts))
    # Moderately smooth inverse-frequency weighting (sqrt) to avoid over-amplifying noise labels.
    base_weights: Dict[int, float] = {
        int(lbl): float(math.sqrt(total / max(1.0, float(cnt))))
        for lbl, cnt in zip(unique.tolist(), counts.tolist())
    }
    focus_labels = set(_parse_label_list(cfg.minority_labels))
    boost = float(max(1.0, cfg.minority_boost))
    for lbl in focus_labels:
        if lbl in base_weights:
            base_weights[lbl] *= boost

    weights = np.array([base_weights.get(int(lbl), 1.0) for lbl in y.tolist()], dtype=float)
    mean_w = float(np.mean(weights))
    if mean_w > 1e-12:
        weights /= mean_w
    return weights


def _rf_candidate_params(cfg: MLConfig) -> List[Dict]:
    """Return the explicit RF configuration plus a compact curated search."""

    configured = {
        "n_estimators": max(10, int(cfg.rf_n_estimators)),
        "max_depth": (
            None
            if cfg.rf_max_depth in (None, 0)
            else max(1, int(cfg.rf_max_depth))
        ),
        "min_samples_split": max(2, int(cfg.rf_min_samples_split)),
        "min_samples_leaf": max(1, int(cfg.rf_min_samples_leaf)),
        "max_features": cfg.rf_max_features,
        "bootstrap": bool(cfg.rf_bootstrap),
        "class_weight": cfg.rf_class_weight,
    }
    curated = [
        {"n_estimators": 400, "max_depth": None, "min_samples_leaf": 2, "max_features": "sqrt"},
        {"n_estimators": 600, "max_depth": None, "min_samples_leaf": 2, "max_features": "sqrt"},
        {"n_estimators": 800, "max_depth": None, "min_samples_leaf": 1, "max_features": "sqrt"},
        {"n_estimators": 600, "max_depth": 32, "min_samples_leaf": 2, "max_features": "sqrt"},
        {"n_estimators": 500, "max_depth": 24, "min_samples_leaf": 3, "max_features": 0.8},
        {"n_estimators": 400, "max_depth": None, "min_samples_leaf": 4, "max_features": 0.6},
    ]
    candidates: List[Dict] = []
    for candidate in [configured, *curated]:
        complete = {
            "n_estimators": int(candidate["n_estimators"]),
            "max_depth": candidate.get("max_depth"),
            "min_samples_split": int(
                candidate.get("min_samples_split", configured["min_samples_split"])
            ),
            "min_samples_leaf": int(candidate["min_samples_leaf"]),
            "max_features": candidate["max_features"],
            "bootstrap": bool(candidate.get("bootstrap", configured["bootstrap"])),
            "class_weight": candidate.get(
                "class_weight",
                configured["class_weight"],
            ),
        }
        if complete not in candidates:
            candidates.append(complete)
    return candidates


def _train_rf_with_selection(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_selection: Optional[np.ndarray],
    y_selection: Optional[np.ndarray],
    X_calibration: Optional[np.ndarray],
    y_calibration: Optional[np.ndarray],
    cfg: MLConfig,
    seed: int,
    annotation_weights: Optional[np.ndarray] = None,
    annotation_weights_selection: Optional[np.ndarray] = None,
    progress_callback: ProgressCallback | None = None,
) -> Tuple[object, Dict]:
    sample_weights = _combine_sample_weights(
        _compute_training_sample_weights(y_train, cfg),
        annotation_weights,
    )
    all_candidates = _rf_candidate_params(cfg)
    candidates = (
        all_candidates
        if bool(cfg.rf_hyperparam_search)
        else all_candidates[:1]
    )

    best_model = None
    best_meta: Dict = {
        "strategy": "rf_hyperparam_search" if bool(cfg.rf_hyperparam_search) else "rf_default",
        "used_sample_weights": sample_weights is not None,
        "candidates": [],
    }
    best_score = -np.inf

    has_val = (
        X_selection is not None
        and y_selection is not None
        and len(y_selection) > 0
    )
    if not has_val:
        candidates = candidates[:1]
    label_ids_val = (
        sorted(
            set(
                int(v)
                for v in np.concatenate([y_train, y_selection]).tolist()
            )
        )
        if has_val
        else []
    )

    for idx, params in enumerate(candidates):
        try:
            _emit_progress(
                progress_callback,
                f"Random Forest candidate {idx + 1}/{len(candidates)}: {params}",
            )
            model = _build_rf_model(
                n_estimators=params["n_estimators"],
                max_depth=params["max_depth"],
                min_samples_split=params["min_samples_split"],
                min_samples_leaf=params["min_samples_leaf"],
                max_features=params["max_features"],
                bootstrap=params["bootstrap"],
                class_weight=params["class_weight"],
                random_state=42 + int(seed) + idx,
            )
            if sample_weights is None:
                model.fit(X_train, y_train)
            else:
                model.fit(X_train, y_train, sample_weight=sample_weights)

            score = 0.0
            metrics = None
            if has_val:
                preds = model.predict(X_selection)
                metrics = _compute_metrics(
                    y_selection,
                    preds,
                    label_ids=label_ids_val,
                )
                score = float(metrics["macro_f1"]) + 0.2 * float(metrics["balanced_accuracy"])
            else:
                # No validation set: keep deterministic first candidate preference.
                score = -float(idx)

            best_meta["candidates"].append(
                {
                    "params": dict(params),
                    "score": float(score),
                    "macro_f1": float(metrics["macro_f1"]) if metrics else None,
                    "balanced_accuracy": float(metrics["balanced_accuracy"]) if metrics else None,
                }
            )
            if score > best_score:
                best_score = score
                best_model = model
                best_meta["best_params"] = dict(params)
                best_meta["best_score"] = float(score)
            _emit_progress(
                progress_callback,
                f"Random Forest candidate {idx + 1}/{len(candidates)} finished "
                f"(score={score:.4f}).",
            )
        except Exception:
            continue

    if best_model is None:
        # Fallback if search failed unexpectedly.
        fallback_params = all_candidates[0]
        best_model = _build_rf_model(
            **fallback_params,
            random_state=42 + int(seed),
        )
        if sample_weights is None:
            best_model.fit(X_train, y_train)
        else:
            best_model.fit(X_train, y_train, sample_weight=sample_weights)
        best_meta["best_params"] = {
            **fallback_params,
            "fallback": True,
        }
        best_meta["best_score"] = None

    best_params = best_meta.get("best_params")
    if has_val and isinstance(best_params, dict) and not best_params.get("fallback"):
        _emit_progress(
            progress_callback,
            "Refitting selected Random Forest on train + selection data ...",
        )
        best_model = _build_rf_model(
            n_estimators=best_params["n_estimators"],
            max_depth=best_params["max_depth"],
            min_samples_split=best_params["min_samples_split"],
            min_samples_leaf=best_params["min_samples_leaf"],
            max_features=best_params["max_features"],
            bootstrap=best_params["bootstrap"],
            class_weight=best_params["class_weight"],
            random_state=42 + int(seed),
        )
        X_refit = np.vstack([X_train, X_selection])
        y_refit = np.concatenate([y_train, y_selection])
        weights_refit = _combine_sample_weights(
            _compute_training_sample_weights(y_refit, cfg),
            (
                np.concatenate(
                    [
                        np.asarray(annotation_weights, dtype=float),
                        np.asarray(annotation_weights_selection, dtype=float),
                    ]
                )
                if annotation_weights is not None
                and annotation_weights_selection is not None
                else None
            ),
        )
        if weights_refit is None:
            best_model.fit(X_refit, y_refit)
        else:
            best_model.fit(X_refit, y_refit, sample_weight=weights_refit)
        best_meta["refit_windows"] = int(len(y_refit))

    _emit_progress(progress_callback, "Calibrating Random Forest probabilities ...")
    calibrated_model, calibration_meta = _maybe_calibrate_classifier(
        best_model,
        X_calibration,
        y_calibration,
        cfg=cfg,
    )
    if calibration_meta is not None:
        best_meta["calibration"] = calibration_meta
        best_model = calibrated_model

    return best_model, best_meta


def _svm_candidate_params(cfg: MLConfig) -> List[Dict]:
    """Return the explicit SVM configuration plus a compact curated search."""

    configured = {
        "kernel": str(cfg.svm_kernel or "rbf").strip().lower(),
        "c_value": max(1e-6, float(cfg.svm_c)),
        "gamma": _normalize_svm_gamma(cfg.svm_gamma),
        "degree": max(1, int(cfg.svm_degree)),
        "class_weight": cfg.svm_class_weight,
    }
    curated = [
        {
            "kernel": "rbf",
            "c_value": 0.5,
            "gamma": "scale",
            "degree": 3,
            "class_weight": configured["class_weight"],
        },
        {
            "kernel": "rbf",
            "c_value": 2.0,
            "gamma": "scale",
            "degree": 3,
            "class_weight": configured["class_weight"],
        },
        {
            "kernel": "linear",
            "c_value": 1.0,
            "gamma": "scale",
            "degree": 3,
            "class_weight": configured["class_weight"],
        },
        {
            "kernel": "rbf",
            "c_value": 4.0,
            "gamma": 0.01,
            "degree": 3,
            "class_weight": configured["class_weight"],
        },
    ]
    candidates: List[Dict] = []
    for candidate in [configured, *curated]:
        if candidate not in candidates:
            candidates.append(candidate)
    return candidates


def _train_svm_with_selection(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_selection: Optional[np.ndarray],
    y_selection: Optional[np.ndarray],
    X_calibration: Optional[np.ndarray],
    y_calibration: Optional[np.ndarray],
    cfg: MLConfig,
    seed: int,
    annotation_weights: Optional[np.ndarray] = None,
    annotation_weights_selection: Optional[np.ndarray] = None,
    progress_callback: ProgressCallback | None = None,
) -> Tuple[object, Dict]:
    """Select, refit, and independently calibrate an SVM classifier."""

    sample_weights = _combine_sample_weights(
        _compute_training_sample_weights(y_train, cfg),
        annotation_weights,
    )
    all_candidates = _svm_candidate_params(cfg)
    candidates = (
        all_candidates
        if bool(cfg.svm_hyperparam_search)
        else all_candidates[:1]
    )
    has_selection = (
        X_selection is not None
        and y_selection is not None
        and len(y_selection) > 0
    )
    if not has_selection:
        candidates = candidates[:1]

    label_ids = (
        sorted(
            set(
                int(value)
                for value in np.concatenate([y_train, y_selection]).tolist()
            )
        )
        if has_selection
        else []
    )
    best_model = None
    best_score = -np.inf
    best_meta: Dict = {
        "strategy": (
            "svm_hyperparam_search"
            if bool(cfg.svm_hyperparam_search)
            else "svm_configured"
        ),
        "used_sample_weights": sample_weights is not None,
        "candidates": [],
    }

    for index, params in enumerate(candidates):
        try:
            _emit_progress(
                progress_callback,
                f"SVM candidate {index + 1}/{len(candidates)}: {params}",
            )
            model = _build_svm_model(
                **params,
                random_state=42 + int(seed) + index,
            )
            if sample_weights is None:
                model.fit(X_train, y_train)
            else:
                model.fit(X_train, y_train, sample_weight=sample_weights)

            metrics = None
            if has_selection:
                predictions = model.predict(X_selection)
                metrics = _compute_metrics(
                    y_selection,
                    predictions,
                    label_ids=label_ids,
                )
                score = (
                    float(metrics["macro_f1"])
                    + 0.2 * float(metrics["balanced_accuracy"])
                )
            else:
                score = -float(index)
            best_meta["candidates"].append(
                {
                    "params": dict(params),
                    "score": float(score),
                    "macro_f1": (
                        float(metrics["macro_f1"])
                        if metrics is not None
                        else None
                    ),
                    "balanced_accuracy": (
                        float(metrics["balanced_accuracy"])
                        if metrics is not None
                        else None
                    ),
                }
            )
            if score > best_score:
                best_score = score
                best_model = model
                best_meta["best_params"] = dict(params)
                best_meta["best_score"] = float(score)
            _emit_progress(
                progress_callback,
                f"SVM candidate {index + 1}/{len(candidates)} finished "
                f"(score={score:.4f}).",
            )
        except Exception as exc:
            best_meta["candidates"].append(
                {
                    "params": dict(params),
                    "error": str(exc),
                }
            )

    if best_model is None:
        raise RuntimeError(
            "SVM training failed for every candidate. Check that the training "
            "split contains at least two classes and that its feature values "
            "are finite."
        )

    best_params = best_meta.get("best_params")
    if has_selection and isinstance(best_params, dict):
        _emit_progress(
            progress_callback,
            "Refitting selected SVM on train + selection data ...",
        )
        best_model = _build_svm_model(
            **best_params,
            random_state=42 + int(seed),
        )
        X_refit = np.vstack([X_train, X_selection])
        y_refit = np.concatenate([y_train, y_selection])
        weights_refit = _combine_sample_weights(
            _compute_training_sample_weights(y_refit, cfg),
            (
                np.concatenate(
                    [
                        np.asarray(annotation_weights, dtype=float),
                        np.asarray(annotation_weights_selection, dtype=float),
                    ]
                )
                if annotation_weights is not None
                and annotation_weights_selection is not None
                else None
            ),
        )
        if weights_refit is None:
            best_model.fit(X_refit, y_refit)
        else:
            best_model.fit(X_refit, y_refit, sample_weight=weights_refit)
        best_meta["refit_windows"] = int(len(y_refit))

    _emit_progress(progress_callback, "Calibrating SVM probabilities ...")
    calibrated_model, calibration_meta = _maybe_calibrate_classifier(
        best_model,
        X_calibration,
        y_calibration,
        cfg=cfg,
    )
    if calibration_meta is not None:
        best_meta["calibration"] = calibration_meta
        best_model = calibrated_model
    return best_model, best_meta


def _train_classifier_with_selection(
    model_type: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_selection: Optional[np.ndarray],
    y_selection: Optional[np.ndarray],
    X_calibration: Optional[np.ndarray],
    y_calibration: Optional[np.ndarray],
    cfg: MLConfig,
    seed: int,
    annotation_weights: Optional[np.ndarray] = None,
    annotation_weights_selection: Optional[np.ndarray] = None,
    progress_callback: ProgressCallback | None = None,
) -> Tuple[object, Dict]:
    """Train a supported workbench classifier through one shared lifecycle."""

    normalized = str(model_type or "").strip().lower()
    trainer = (
        _train_rf_with_selection
        if normalized in {"rf_only", "rf", "random_forest"}
        else _train_svm_with_selection
        if normalized in {"svm", "svc"}
        else None
    )
    if trainer is None:
        raise RuntimeError(
            f"Model type {model_type!r} does not support selection/calibration."
        )
    return trainer(
        X_train,
        y_train,
        X_selection,
        y_selection,
        X_calibration,
        y_calibration,
        cfg=cfg,
        seed=seed,
        annotation_weights=annotation_weights,
        annotation_weights_selection=annotation_weights_selection,
        progress_callback=progress_callback,
    )


def _maybe_calibrate_classifier(model, X_cal, y_cal, *, cfg: MLConfig):
    method = str(getattr(cfg, "rf_calibration_method", "sigmoid") or "off").strip().lower()
    if method in {"", "none", "off", "disabled"}:
        return model, None
    if method not in {"sigmoid", "isotonic"}:
        method = "sigmoid"
    if X_cal is None or y_cal is None or len(y_cal) == 0:
        return model, {"enabled": False, "reason": "no_calibration_split", "requested_method": method}

    y_cal = np.asarray(y_cal, dtype=int)
    min_samples = int(max(2, getattr(cfg, "rf_calibration_min_samples", 30)))
    if y_cal.size < min_samples:
        return model, {
            "enabled": False,
            "reason": "too_few_calibration_samples",
            "requested_method": method,
            "n_samples": int(y_cal.size),
            "min_samples": min_samples,
        }
    unique, counts = np.unique(y_cal, return_counts=True)
    if unique.size < 2 or np.any(counts < 2):
        return model, {
            "enabled": False,
            "reason": "class_missing_or_too_rare_in_calibration_split",
            "requested_method": method,
            "class_counts": {str(k): int(v) for k, v in zip(unique.tolist(), counts.tolist())},
        }
    if method == "isotonic" and y_cal.size < 1000:
        method = "sigmoid"
        fallback_reason = "isotonic_requires_larger_calibration_set"
    else:
        fallback_reason = None

    try:
        from sklearn.calibration import CalibratedClassifierCV

        try:
            from sklearn.frozen import FrozenEstimator

            calibrator = CalibratedClassifierCV(FrozenEstimator(model), method=method)
        except Exception:
            calibrator = CalibratedClassifierCV(model, method=method, cv="prefit")
        calibrator.fit(X_cal, y_cal)
    except Exception as exc:
        return model, {
            "enabled": False,
            "reason": "calibration_failed",
            "requested_method": method,
            "error": str(exc),
        }

    return calibrator, {
        "enabled": True,
        "method": method,
        "requested_method": str(getattr(cfg, "rf_calibration_method", "sigmoid") or "sigmoid"),
        "fallback_reason": fallback_reason,
        "n_samples": int(y_cal.size),
        "class_counts": {str(k): int(v) for k, v in zip(unique.tolist(), counts.tolist())},
    }


def _combine_sample_weights(*weights) -> Optional[np.ndarray]:
    valid = []
    for weight in weights:
        if weight is None:
            continue
        arr = np.asarray(weight, dtype=float).ravel()
        if arr.size == 0:
            continue
        valid.append(arr)
    if not valid:
        return None
    n = min(arr.size for arr in valid)
    out = np.ones(n, dtype=float)
    for arr in valid:
        out *= np.clip(arr[:n], 0.0, None)
    mean = float(np.mean(out))
    if mean > 1e-12:
        out /= mean
    return out


def _human_verified_mask(label_source: np.ndarray, review_status: np.ndarray) -> np.ndarray:
    source = np.asarray(label_source, dtype=int)
    status = np.asarray(review_status, dtype=int)
    n = min(source.size, status.size)
    if n <= 0:
        return np.zeros(0, dtype=bool)
    source = source[:n]
    status = status[:n]
    return (
        np.isin(status, [1, 2, 3])
        | (source == 2)
        | (source == 3)
    )


def compute_window_params(fs: float, rpm: float, cfg: MLConfig) -> Tuple[int, int]:
    if rpm and rpm > 0:
        window_duration = (60.0 / rpm) * cfg.window_revs
        win = int(window_duration * fs)
    else:
        win = int(fs * 0.2)
    win = max(cfg.min_window_samples, min(cfg.max_window_samples, win))
    if win % 2 != 0:
        win += 1
    target_step_duration_ms = getattr(cfg, "target_step_duration_ms", None)
    try:
        target_step_duration_ms = (
            float(target_step_duration_ms)
            if target_step_duration_ms is not None
            else None
        )
    except (TypeError, ValueError):
        target_step_duration_ms = None
    if (
        target_step_duration_ms is not None
        and math.isfinite(target_step_duration_ms)
        and target_step_duration_ms > 0.0
        and fs > 0
    ):
        requested_step = max(
            1,
            int(round(float(fs) * target_step_duration_ms / 1000.0)),
        )
        # A hop longer than the window would leave uncovered samples between
        # predictions.  Clamp it to one full window and report the effective
        # value in the GUI preview/audit.
        step = min(win, requested_step)
    else:
        step = max(1, int(win * cfg.step_ratio))
    return win, step


def extract_feature_matrix(
    signal: np.ndarray,
    fs: float,
    rpm: float,
    cfg: MLConfig,
    axis_signal_x: Optional[np.ndarray] = None,
    axis_signal_y: Optional[np.ndarray] = None,
    axis_signal_z: Optional[np.ndarray] = None,
    num_teeth: int = 4,
    encoder_angles: Optional[np.ndarray] = None,
    encoder_source: Optional[str] = None,
    tooth_frequency_profile: Optional[Dict] = None,
    progress_callback: ProgressCallback | None = None,
    cancel_callback: CancelCallback | None = None,
    max_workers: int | None = None,
) -> Tuple[np.ndarray, List[Tuple[int, int]]]:
    win, step = compute_window_params(fs, rpm, cfg)
    if axis_signal_x is None and cfg.axis == "x":
        axis_signal_x = signal
    n = len(signal)

    feature_names = PRELABEL_FEATURE_NAMES

    X = []
    windows = []
    starts = list(range(0, n - win, step))
    last_reported_percent = -1

    def _extract_window(i: int):
        _raise_if_cancelled(cancel_callback)
        seg = signal[i : i + win]
        seg_x = axis_signal_x[i : i + win] if axis_signal_x is not None else None
        seg_y = axis_signal_y[i : i + win] if axis_signal_y is not None else None
        seg_z = axis_signal_z[i : i + win] if axis_signal_z is not None else None
        feats = extract_features(
            seg,
            fs,
            rpm,
            axis_segment_x=seg_x,
            axis_segment_y=seg_y,
            axis_segment_z=seg_z,
            num_teeth=num_teeth,
        )
        return feats, (i, i + win)

    def _report_progress(completed: int, total: int) -> None:
        nonlocal last_reported_percent
        if total > 0:
            percent = int(round((completed / total) * 100.0))
            should_report = (
                completed == 1
                or completed == total
                or percent >= last_reported_percent + 5
            )
            if should_report:
                last_reported_percent = percent
                _emit_progress(
                    progress_callback,
                    (
                        "Extracting ML features: "
                        f"{percent:d}% ({completed}/{total} windows)"
                    ),
                )

    extracted = parallel_map_ordered(
        _extract_window,
        starts,
        max_workers=max_workers,
        cancel_callback=cancel_callback,
        progress_callback=_report_progress,
        thread_name_prefix="ml-features",
    )
    for feats, window in extracted:
        if np.any(~np.isfinite(feats)):
            continue
        X.append(feats)
        windows.append(window)
    _raise_if_cancelled(cancel_callback)
    if not X:
        return np.zeros(
            (
                0,
                len(feature_names),
            ),
            dtype=float,
        ), []
    matrix = np.vstack(X)
    cache_context = make_feature_cache_context(
        signal=signal,
        signal_x=axis_signal_x,
        signal_y=axis_signal_y,
        signal_z=axis_signal_z,
        fs=fs,
        rpm=rpm,
        num_teeth=num_teeth,
        axis=cfg.axis,
        encoder_angles=encoder_angles,
        encoder_source=encoder_source,
        tooth_frequency_profile=tooth_frequency_profile,
        window_size=win,
        step_size=step,
    )
    store_feature_matrix(cache_context, feature_names, windows, matrix)
    return matrix, windows


def _majority_label(labels: np.ndarray, confidence: Optional[np.ndarray]) -> int:
    if labels is None or len(labels) == 0:
        return 3
    if confidence is None or len(confidence) != len(labels):
        confidence = np.ones_like(labels, dtype=float)
    scores: Dict[int, float] = {}
    for lbl, conf in zip(labels, confidence):
        lbl_i = int(lbl)
        scores[lbl_i] = scores.get(lbl_i, 0.0) + float(conf)
    return max(scores.items(), key=lambda x: x[1])[0]


def _window_training_metadata(metadata: dict, start: int, end: int) -> dict:
    source = np.asarray(metadata.get("label_source", []))[start:end]
    status = np.asarray(metadata.get("review_status", []))[start:end]
    human_conf = np.asarray(metadata.get("human_confidence", []))[start:end]
    auto_conf = np.asarray(metadata.get("auto_confidence", []), dtype=float)[start:end]
    if source.size == 0:
        return {
            "label_source": 3,
            "review_status": 3,
            "human_confidence": "high",
            "auto_confidence": 0.0,
        }

    def _mode(values, default):
        if values.size == 0:
            return default
        unique, counts = np.unique(values, return_counts=True)
        return unique[int(np.argmax(counts))]

    return {
        "label_source": int(_mode(source, 3)),
        "review_status": int(_mode(status, 0)),
        "human_confidence": str(_mode(human_conf.astype(str), "high")),
        "auto_confidence": float(np.mean(auto_conf)) if auto_conf.size else 0.0,
    }


def _normalize(X: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    std_safe = np.where(std < 1e-12, 1.0, std)
    return (X - mean) / std_safe


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return bool(default)
    return str(raw).strip().lower() in ("1", "true", "yes", "y", "on")


def _engagement_gate_enabled(cfg: MLConfig) -> bool:
    return (
        bool(getattr(cfg, "apply_engagement_gate", True))
        and normalize_target_mode(getattr(cfg, "target_mode", None))
        == TARGET_MODE_STABILITY_ONLY
        and not _env_bool("LABEL_TOOL_ML_ENGAGEMENT_GATE_DISABLE", False)
    )


def _missing_engagement_baseline_message(machine_name: Optional[str]) -> str:
    return (
        "No air-cut baseline found for this machine "
        f"(machine='{machine_name or 'unknown'}'). "
        "Please manually label at least one file for this machine with an air-cut segment "
        "and then run the ML Workbench action "
        "'Calibrate air-cut baseline (machine-wide)'."
    )


def _load_required_engagement_baseline(
    machine_name: Optional[str],
    cfg: MLConfig,
    *,
    project_key: Optional[str] = None,
) -> Optional[dict]:
    if not _engagement_gate_enabled(cfg):
        return None
    baseline = (
        load_machine_baseline(
            machine_name,
            **({"project_key": project_key} if project_key else {}),
        )
        if machine_name
        else None
    )
    if baseline is None:
        raise BaselineMissingError(_missing_engagement_baseline_message(machine_name))
    return baseline


def get_missing_engagement_baseline_message(
    machine_name: Optional[str],
    model_path: Optional[str] = None,
    *,
    project_key: Optional[str] = None,
) -> Optional[str]:
    """
    Return the baseline-missing warning without extracting ML features.

    This is used by the Qt file-load preflight so large files can fail fast
    before expensive data loading or feature extraction starts.
    """
    if model_path is None:
        from labeling_tool.ml.model_registry import (
            resolve_model_path_for_machine,
        )

        model_path = resolve_model_path_for_machine(
            machine_name,
            **({"project_key": project_key} if project_key else {}),
        ).path

    if not model_path or not os.path.exists(model_path):
        return None

    try:
        bundle = load_model(model_path)
        cfg = MLConfig.from_dict(bundle.get("config", {}))
        cfg = apply_postproc_override_for_model(cfg, model_path)
        cfg.axis = normalize_axis_selection(cfg.axis)

    except Exception:
        return None

    if not _engagement_gate_enabled(cfg):
        return None
    baseline = (
        load_machine_baseline(
            machine_name,
            **({"project_key": project_key} if project_key else {}),
        )
        if machine_name
        else None
    )
    if baseline is not None:
        return None
    return _missing_engagement_baseline_message(machine_name)


def _env_int(name: str, default: int, min_value: Optional[int] = None) -> int:
    raw = os.getenv(name)
    try:
        val = int(raw) if raw is not None else int(default)
    except Exception:
        val = int(default)
    if min_value is not None:
        val = max(int(min_value), int(val))
    return int(val)


def _env_float(
    name: str,
    default: float,
    min_value: Optional[float] = None,
    max_value: Optional[float] = None,
) -> float:
    raw = os.getenv(name)
    try:
        val = float(raw) if raw is not None else float(default)
    except Exception:
        val = float(default)
    if min_value is not None:
        val = max(float(min_value), float(val))
    if max_value is not None:
        val = min(float(max_value), float(val))
    return float(val)


def _minimum_run_windows_for_step(
    cfg: MLConfig,
    step_duration_ms: Optional[float],
) -> int:
    """Resolve the configured minimum label duration on one prediction grid.

    New bundles may express the minimum in milliseconds so it remains
    physically meaningful when sample rate, RPM, or feature-window clamping
    changes.  Older bundles retain their window-count setting.
    """

    fallback = max(1, int(cfg.seq_min_run_windows))
    duration_ms = getattr(cfg, "seq_min_run_duration_ms", None)
    try:
        duration_ms = float(duration_ms) if duration_ms is not None else None
        effective_step_ms = (
            float(step_duration_ms)
            if step_duration_ms is not None
            else None
        )
    except (TypeError, ValueError):
        return fallback
    if (
        duration_ms is None
        or effective_step_ms is None
        or not math.isfinite(duration_ms)
        or not math.isfinite(effective_step_ms)
        or duration_ms <= 0.0
        or effective_step_ms <= 0.0
    ):
        return fallback
    # Subtract a tiny tolerance so an exact multiple such as 10 / 5 does not
    # become three windows because of floating-point representation noise.
    return max(
        1,
        int(math.ceil((duration_ms / effective_step_ms) - 1e-12)),
    )


def _prediction_step_duration_ms(
    center_times_s: np.ndarray,
) -> Optional[float]:
    """Estimate the effective prediction hop from ordered window centres."""

    values = np.asarray(center_times_s, dtype=float)
    values = values[np.isfinite(values)]
    if values.size < 2:
        return None
    differences = np.diff(values)
    differences = differences[differences > 0.0]
    if differences.size == 0:
        return None
    return float(np.median(differences) * 1000.0)


def _resolve_sequence_settings(
    cfg: MLConfig,
    *,
    step_duration_ms: Optional[float] = None,
) -> Dict:
    target_mode = normalize_target_mode(getattr(cfg, "target_mode", None))
    supports_default_postprocessing = target_mode in {
        TARGET_MODE_STABILITY_ONLY,
        TARGET_MODE_TRACK_AWARE_MULTICLASS,
    }
    default_enabled = (
        bool(cfg.seq_decode_enabled) if supports_default_postprocessing else False
    )
    default_mode = (
        str(cfg.seq_decode_mode or "viterbi")
        if supports_default_postprocessing
        else "off"
    )
    mode = str(os.getenv("LABEL_TOOL_ML_SEQ_MODE", default_mode)).strip().lower()
    enabled = _env_bool("LABEL_TOOL_ML_SEQ_DECODE", default_enabled)
    if mode in ("off", "none", "0", "false"):
        enabled = False
        mode = "off"
    elif mode not in ("viterbi", "smooth"):
        mode = "viterbi"

    return {
        "enabled": bool(enabled),
        "mode": mode,
        "proba_smooth_windows": _env_int(
            "LABEL_TOOL_ML_PROBA_SMOOTH",
            int(cfg.seq_proba_smooth_windows),
            min_value=1,
        ),
        "min_run_windows": _env_int(
            "LABEL_TOOL_ML_MIN_RUN",
            _minimum_run_windows_for_step(cfg, step_duration_ms),
            min_value=1,
        ),
        "stay_bias": _env_float(
            "LABEL_TOOL_ML_STAY_BIAS",
            float(cfg.seq_stay_bias),
            min_value=0.2,
            max_value=5.0,
        ),
        "strict_rules": _env_bool(
            "LABEL_TOOL_ML_STRICT_RULES",
            bool(cfg.seq_use_strict_rules) if supports_default_postprocessing else False,
        ),
        "prior_blend": _env_float("LABEL_TOOL_ML_TRANSITION_PRIOR_BLEND", 0.5, min_value=0.0, max_value=1.0),
        "entry_exit_context_radius": _env_int(
            "LABEL_TOOL_ML_ENTRY_CONTEXT_RADIUS",
            int(cfg.seq_entry_exit_context_radius),
            min_value=1,
        ),
        "boundary_snap": _env_bool(
            "LABEL_TOOL_ML_BOUNDARY_SNAP",
            bool(cfg.seq_boundary_snap) if supports_default_postprocessing else False,
        ),
    }


def _resolve_inference_mode() -> str:
    raw = str(os.getenv("LABEL_TOOL_ML_INFERENCE_MODE", "")).strip().lower()
    if raw in ("rf_raw", "raw", "rf", "baseline"):
        return "rf_raw"
    if raw in ("rf_seq", "seq", "post"):
        return "rf_seq"
    if raw in ("rf_seq_snap", "seq_snap", "full", "post_snap"):
        return "rf_seq_snap"
    return ""


def _moving_average_probabilities(probs: np.ndarray, window_size: int) -> np.ndarray:
    p = np.asarray(probs, dtype=float)
    if p.ndim != 2 or p.shape[0] == 0:
        return p
    w = max(1, int(window_size))
    if w <= 1 or p.shape[0] <= 2:
        return p.copy()
    if w % 2 == 0:
        w += 1
    pad = w // 2
    kernel = np.ones(w, dtype=float) / float(w)
    padded = np.pad(p, ((pad, pad), (0, 0)), mode="edge")
    out = np.empty_like(p)
    for c in range(p.shape[1]):
        out[:, c] = np.convolve(padded[:, c], kernel, mode="valid")
    row_sum = np.sum(out, axis=1, keepdims=True)
    out = out / np.where(row_sum <= 1e-12, 1.0, row_sum)
    return out


def _predict_with_probabilities(model, X: np.ndarray, default_label: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if X is None or X.shape[0] == 0:
        return np.zeros(0, dtype=int), np.zeros((0, 0), dtype=float), np.zeros(0, dtype=int)

    probs = None
    classes = None
    if hasattr(model, "predict_proba"):
        try:
            probs = np.asarray(model.predict_proba(X), dtype=float)
        except Exception:
            probs = None
    if probs is not None and probs.ndim == 2 and probs.shape[0] == X.shape[0] and probs.shape[1] > 0:
        classes_raw = getattr(model, "classes_", None)
        if classes_raw is not None and len(classes_raw) == probs.shape[1]:
            classes = np.asarray(classes_raw, dtype=int)
        else:
            classes = np.arange(probs.shape[1], dtype=int)
        probs = np.clip(probs, 1e-12, None)
        probs /= np.sum(probs, axis=1, keepdims=True) + 1e-12
        preds = classes[np.argmax(probs, axis=1)]
        return preds.astype(int), probs, classes

    try:
        preds = np.asarray(model.predict(X), dtype=int)
    except Exception:
        preds = np.zeros(X.shape[0], dtype=int) + int(default_label)

    if preds.ndim != 1:
        preds = preds.reshape(-1)
    unique_labels = sorted(set(int(v) for v in preds.tolist()))
    if not unique_labels:
        unique_labels = [int(default_label)]
    classes = np.array(unique_labels, dtype=int)
    class_to_idx = {int(lbl): idx for idx, lbl in enumerate(classes.tolist())}

    # Fallback pseudo-probabilities from hard labels (still enables sequence smoothing/rules).
    probs = np.full((len(preds), len(classes)), 1e-6, dtype=float)
    for i, lbl in enumerate(preds.tolist()):
        probs[i, class_to_idx.get(int(lbl), 0)] = 1.0
    probs /= np.sum(probs, axis=1, keepdims=True) + 1e-12
    return preds.astype(int), probs, classes


def _should_force_serial_inference() -> bool:
    return _env_bool(
        "LABEL_TOOL_ML_FORCE_SERIAL_INFERENCE",
        bool(getattr(sys, "frozen", False)),
    )


def _force_serial_inference_if_needed(model) -> None:
    if model is None or not _should_force_serial_inference():
        return
    changed = False
    try:
        get_params = getattr(model, "get_params", None)
        params = get_params() if callable(get_params) else {}
        if hasattr(model, "set_params") and "n_jobs" in params:
            model.set_params(n_jobs=1)
            changed = True
        elif hasattr(model, "n_jobs"):
            setattr(model, "n_jobs", 1)
            changed = True
    except Exception:
        logger.exception("Failed to force serial ML inference")
        return
    if changed:
        logger.info("Forced serial ML inference for %s to avoid packaged worker subprocesses", type(model).__name__)


def _normalize_rows(mat: np.ndarray, min_mass: float = 1e-9) -> np.ndarray:
    m = np.asarray(mat, dtype=float).copy()
    if m.ndim != 2:
        return m
    m = np.clip(m, min_mass, None)
    row_sum = np.sum(m, axis=1, keepdims=True)
    m /= np.where(row_sum <= min_mass, 1.0, row_sum)
    return m


def _default_transition_prior(
    strict_rules: bool,
    *,
    separate_entry_exit: bool = False,
) -> np.ndarray:
    eps = 1e-6
    A = np.full((len(ALL_LABEL_IDS), len(ALL_LABEL_IDS)), eps, dtype=float)

    chatter, stable, transition, air_cut, entry, irrelevant, exit_label = 0, 1, 2, 3, 4, 5, 6
    cutting_states = [chatter, stable, transition]

    if not separate_entry_exit:
        A[chatter, chatter] = 0.84
        A[chatter, transition] = 0.08
        A[chatter, stable] = 0.04
        A[chatter, entry] = 0.04
        A[stable, stable] = 0.84
        A[stable, transition] = 0.08
        A[stable, chatter] = 0.03
        A[stable, entry] = 0.05
        A[transition, transition] = 0.56
        A[transition, stable] = 0.21
        A[transition, chatter] = 0.12
        A[transition, entry] = 0.11
        A[air_cut, air_cut] = 0.90
        A[air_cut, entry] = 0.09
        A[air_cut, irrelevant] = 0.01
        A[entry, air_cut] = 0.45
        A[entry, transition] = 0.28
        A[entry, stable] = 0.17
        A[entry, chatter] = 0.08
        A[entry, entry] = 0.02
        A[irrelevant, irrelevant] = 0.93
        A[irrelevant, air_cut] = 0.04
        A[irrelevant, entry] = 0.02
        A[irrelevant, stable] = 0.01
        A[exit_label, exit_label] = 1.0
        if strict_rules:
            for src in cutting_states:
                A[src, air_cut] = 0.02
                A[air_cut, src] = 0.02
        return _normalize_rows(A, min_mass=eps)

    # Cutting dynamics: strong persistence, transitions mainly via transition state.
    A[chatter, chatter] = 0.84
    A[chatter, transition] = 0.08
    A[chatter, stable] = 0.04
    A[chatter, exit_label] = 0.04

    A[stable, stable] = 0.84
    A[stable, transition] = 0.08
    A[stable, chatter] = 0.03
    A[stable, exit_label] = 0.05

    A[transition, transition] = 0.56
    A[transition, stable] = 0.21
    A[transition, chatter] = 0.12
    A[transition, exit_label] = 0.11

    # Air cut mostly persists; process changes expected through Entry/Exit.
    A[air_cut, air_cut] = 0.90
    A[air_cut, entry] = 0.09
    A[air_cut, irrelevant] = 0.01

    # Entry/Exit as short boundary between cutting and air-cut.
    A[entry, transition] = 0.40
    A[entry, stable] = 0.30
    A[entry, chatter] = 0.12
    A[entry, entry] = 0.12
    A[entry, air_cut] = 0.06

    A[exit_label, air_cut] = 0.58
    A[exit_label, exit_label] = 0.18
    A[exit_label, transition] = 0.12
    A[exit_label, stable] = 0.08
    A[exit_label, chatter] = 0.04

    A[irrelevant, irrelevant] = 0.93
    A[irrelevant, air_cut] = 0.04
    A[irrelevant, entry] = 0.02
    A[irrelevant, stable] = 0.01

    if strict_rules:
        # Strong physical preference: cutting <-> aircut transitions should pass Entry/Exit.
        # Keep a small non-zero mass for robustness when Entry/Exit evidence is weak.
        for src in cutting_states:
            A[src, air_cut] = 0.02
            A[air_cut, src] = 0.02

    return _normalize_rows(A, min_mass=eps)


def _build_transition_matrix(
    bundle: Dict,
    class_labels: np.ndarray,
    strict_rules: bool,
    stay_bias: float,
    prior_blend: float,
) -> np.ndarray:
    class_labels = np.asarray(class_labels, dtype=int)
    n_classes = len(class_labels)
    if n_classes == 0:
        return np.zeros((0, 0), dtype=float)

    separate_entry_exit = (
        normalize_target_mode(bundle.get("prediction_scope"))
        == TARGET_MODE_TRACK_AWARE_MULTICLASS
    )
    prior_full = _default_transition_prior(
        strict_rules=strict_rules,
        separate_entry_exit=separate_entry_exit,
    )
    empirical_full = None
    raw_empirical = bundle.get("transition_matrix_empirical")
    if raw_empirical is not None:
        try:
            empirical = np.asarray(raw_empirical, dtype=float)
            if empirical.shape == prior_full.shape and np.all(np.isfinite(empirical)):
                empirical_full = _normalize_rows(empirical, min_mass=1e-9)
        except Exception:
            empirical_full = None

    if empirical_full is None:
        full = prior_full
    else:
        alpha = float(np.clip(prior_blend, 0.0, 1.0))
        full = alpha * prior_full + (1.0 - alpha) * empirical_full
        full = _normalize_rows(full, min_mass=1e-9)

    if stay_bias > 1.0:
        for lbl in ALL_LABEL_IDS:
            full[int(lbl), int(lbl)] *= float(stay_bias)
        full = _normalize_rows(full, min_mass=1e-9)

    out = np.full((n_classes, n_classes), 1e-9, dtype=float)
    for i, src in enumerate(class_labels.tolist()):
        for j, dst in enumerate(class_labels.tolist()):
            if int(src) in LABEL_NAMES and int(dst) in LABEL_NAMES:
                out[i, j] = full[int(src), int(dst)]
            elif int(src) == int(dst):
                out[i, j] = 1.0
            else:
                out[i, j] = 1e-6

    return _normalize_rows(out, min_mass=1e-9)


def _build_start_probabilities(bundle: Dict, class_labels: np.ndarray) -> np.ndarray:
    class_labels = np.asarray(class_labels, dtype=int)
    if len(class_labels) == 0:
        return np.zeros(0, dtype=float)

    out = np.ones(len(class_labels), dtype=float)
    raw_start = bundle.get("start_probability_empirical")
    if raw_start is not None:
        try:
            arr = np.asarray(raw_start, dtype=float)
            if arr.shape[0] == len(ALL_LABEL_IDS) and np.all(np.isfinite(arr)):
                for i, lbl in enumerate(class_labels.tolist()):
                    if int(lbl) in LABEL_NAMES:
                        out[i] = float(arr[int(lbl)])
        except Exception:
            pass

    # Entry/Exit should not be the dominant initial state by default.
    for i, lbl in enumerate(class_labels.tolist()):
        if int(lbl) in {ENTRY_LABEL, EXIT_LABEL}:
            out[i] *= 0.3
        elif int(lbl) == AIR_CUT_LABEL:
            out[i] *= 1.2

    out = np.clip(out, 1e-9, None)
    out /= np.sum(out) + 1e-12
    return out


def _viterbi_decode(
    probs: np.ndarray,
    class_labels: np.ndarray,
    transition_matrix: np.ndarray,
    start_probs: np.ndarray,
) -> np.ndarray:
    p = np.asarray(probs, dtype=float)
    class_labels = np.asarray(class_labels, dtype=int)
    if p.ndim != 2 or p.shape[0] == 0 or p.shape[1] == 0:
        return np.zeros(0, dtype=int)

    n_steps, n_states = p.shape
    log_emit = np.log(np.clip(p, 1e-12, 1.0))
    log_trans = np.log(np.clip(np.asarray(transition_matrix, dtype=float), 1e-12, 1.0))
    log_start = np.log(np.clip(np.asarray(start_probs, dtype=float), 1e-12, 1.0))

    dp = np.empty((n_steps, n_states), dtype=float)
    back = np.zeros((n_steps, n_states), dtype=np.int32)
    dp[0, :] = log_start + log_emit[0, :]

    state_idx = np.arange(n_states, dtype=np.int32)
    for t in range(1, n_steps):
        scores = dp[t - 1, :][:, None] + log_trans
        best_prev = np.argmax(scores, axis=0)
        dp[t, :] = scores[best_prev, state_idx] + log_emit[t, :]
        back[t, :] = best_prev

    path = np.zeros(n_steps, dtype=np.int32)
    path[-1] = int(np.argmax(dp[-1, :]))
    for t in range(n_steps - 2, -1, -1):
        path[t] = back[t + 1, path[t + 1]]
    return class_labels[path].astype(int)


def _apply_min_run_smoothing(
    labels: np.ndarray,
    min_run_windows: int,
    protected_labels: Optional[set] = None,
    probs: Optional[np.ndarray] = None,
    class_labels: Optional[np.ndarray] = None,
) -> np.ndarray:
    arr = np.asarray(labels, dtype=int).copy()
    if len(arr) < 3 or min_run_windows <= 1:
        return arr

    protected = protected_labels or set()
    class_to_idx = {}
    if probs is not None and class_labels is not None:
        class_to_idx = {int(lbl): idx for idx, lbl in enumerate(np.asarray(class_labels, dtype=int).tolist())}

    for _ in range(3):
        changed = False
        i = 0
        n = len(arr)
        while i < n:
            j = i + 1
            while j < n and arr[j] == arr[i]:
                j += 1

            run_lbl = int(arr[i])
            run_len = j - i
            if run_len < int(min_run_windows) and run_lbl not in protected:
                left_lbl = int(arr[i - 1]) if i > 0 else None
                right_lbl = int(arr[j]) if j < n else None
                replacement = None

                if left_lbl is not None and right_lbl is not None and left_lbl == right_lbl:
                    replacement = left_lbl
                elif left_lbl is None and right_lbl is not None:
                    replacement = right_lbl
                elif right_lbl is None and left_lbl is not None:
                    replacement = left_lbl
                elif left_lbl is not None and right_lbl is not None:
                    replacement = left_lbl
                    if class_to_idx:
                        li = class_to_idx.get(int(left_lbl))
                        ri = class_to_idx.get(int(right_lbl))
                        l_score = float(np.mean(probs[i:j, li])) if li is not None else -1.0
                        r_score = float(np.mean(probs[i:j, ri])) if ri is not None else -1.0
                        if r_score > l_score:
                            replacement = right_lbl

                if replacement is not None and int(replacement) != run_lbl:
                    arr[i:j] = int(replacement)
                    changed = True
            i = j

        if not changed:
            break
    return arr


def _enforce_entry_exit_context(
    labels: np.ndarray,
    probs: np.ndarray,
    class_labels: np.ndarray,
    context_radius: int = 1,
    separate_entry_exit: bool = False,
) -> np.ndarray:
    arr = np.asarray(labels, dtype=int).copy()
    if len(arr) < 2:
        return arr
    boundary_labels = {ENTRY_LABEL, EXIT_LABEL}
    if not boundary_labels.intersection(set(arr.tolist())):
        return arr

    class_to_idx = {int(lbl): idx for idx, lbl in enumerate(np.asarray(class_labels, dtype=int).tolist())}
    air_idx = class_to_idx.get(AIR_CUT_LABEL)

    radius = max(1, int(context_radius))

    for i in range(len(arr)):
        current_label = int(arr[i])
        if current_label not in boundary_labels:
            continue
        lo = max(0, i - radius)
        hi = min(len(arr), i + radius + 1)
        left_lbl = int(arr[i - 1]) if i > 0 else None
        right_lbl = int(arr[i + 1]) if i < len(arr) - 1 else None
        around = arr[lo:hi]
        left_is_air = bool(np.any(around[: max(0, i - lo)] == AIR_CUT_LABEL))
        right_is_air = bool(np.any(around[min(len(around), i - lo + 1) :] == AIR_CUT_LABEL))
        if separate_entry_exit:
            context_valid = left_is_air if current_label == ENTRY_LABEL else right_is_air
        else:
            context_valid = left_is_air or right_is_air
        if context_valid:
            continue

        candidates: List[int] = []
        if left_lbl is not None and left_lbl not in boundary_labels:
            candidates.append(int(left_lbl))
        if right_lbl is not None and right_lbl not in boundary_labels and right_lbl not in candidates:
            candidates.append(int(right_lbl))
        for fallback in (2, 1, 0, AIR_CUT_LABEL):
            if fallback in class_to_idx and fallback not in candidates:
                candidates.append(int(fallback))
        if not candidates:
            continue

        best_lbl = candidates[0]
        best_score = -1.0
        for cand in candidates:
            idx = class_to_idx.get(int(cand))
            score = float(probs[i, idx]) if idx is not None else 0.0
            if score > best_score:
                best_score = score
                best_lbl = int(cand)
        arr[i] = int(best_lbl)

    # If a likely exit is detected, encourage immediate air-cut afterwards.
    if air_idx is not None:
        for i in range(1, len(arr) - 1):
            expected_exit_label = EXIT_LABEL if separate_entry_exit else ENTRY_EXIT_LABEL
            if int(arr[i]) != expected_exit_label:
                continue
            prev_lbl = int(arr[i - 1])
            next_lbl = int(arr[i + 1])
            if prev_lbl in (0, 1, 2) and next_lbl not in (AIR_CUT_LABEL, ENTRY_LABEL, EXIT_LABEL):
                next_idx = class_to_idx.get(next_lbl)
                p_air = float(probs[i + 1, air_idx])
                p_next = float(probs[i + 1, next_idx]) if next_idx is not None else 0.0
                if p_air + 0.08 >= p_next:
                    arr[i + 1] = AIR_CUT_LABEL

    return arr


def _decode_prediction_sequence(
    raw_preds: np.ndarray,
    probs: np.ndarray,
    class_labels: np.ndarray,
    bundle: Dict,
    cfg: MLConfig,
    force_enabled: Optional[bool] = None,
    step_duration_ms: Optional[float] = None,
) -> np.ndarray:
    preds = np.asarray(raw_preds, dtype=int).copy()
    if len(preds) == 0:
        return preds

    settings = _resolve_sequence_settings(
        cfg,
        step_duration_ms=step_duration_ms,
    )
    if force_enabled is not None:
        settings["enabled"] = bool(force_enabled)
    if not bool(settings["enabled"]):
        return preds

    p = _moving_average_probabilities(np.asarray(probs, dtype=float), settings["proba_smooth_windows"])
    class_labels = np.asarray(class_labels, dtype=int)

    if len(preds) > 1 and p.ndim == 2 and p.shape[1] > 0:
        if settings["mode"] == "viterbi":
            A = _build_transition_matrix(
                bundle=bundle,
                class_labels=class_labels,
                strict_rules=bool(settings["strict_rules"]),
                stay_bias=float(settings["stay_bias"]),
                prior_blend=float(settings["prior_blend"]),
            )
            pi = _build_start_probabilities(bundle=bundle, class_labels=class_labels)
            preds = _viterbi_decode(p, class_labels, A, pi)
        else:
            preds = class_labels[np.argmax(p, axis=1)].astype(int)

    if bool(settings["strict_rules"]):
        separate_entry_exit = (
            normalize_target_mode(bundle.get("prediction_scope"))
            == TARGET_MODE_TRACK_AWARE_MULTICLASS
        )
        preds = _enforce_entry_exit_context(
            preds,
            p,
            class_labels,
            context_radius=int(settings["entry_exit_context_radius"]),
            separate_entry_exit=separate_entry_exit,
        )
    else:
        separate_entry_exit = (
            normalize_target_mode(bundle.get("prediction_scope"))
            == TARGET_MODE_TRACK_AWARE_MULTICLASS
        )

    preds = _apply_min_run_smoothing(
        preds,
        min_run_windows=int(settings["min_run_windows"]),
        protected_labels=(
            {ENTRY_LABEL, EXIT_LABEL}
            if separate_entry_exit
            else {ENTRY_EXIT_LABEL}
        ),
        probs=p,
        class_labels=class_labels,
    )
    return preds


def _estimate_empirical_sequence_stats(y: np.ndarray, groups: np.ndarray) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    if y is None or len(y) == 0:
        return None, None

    n_labels = len(ALL_LABEL_IDS)
    trans_counts = np.ones((n_labels, n_labels), dtype=float) * 1e-3
    start_counts = np.ones(n_labels, dtype=float) * 1e-3

    yy = np.asarray(y, dtype=int)
    if groups is None or len(groups) != len(yy):
        first = int(yy[0])
        if 0 <= first < n_labels:
            start_counts[first] += 1.0
        for a, b in zip(yy[:-1].tolist(), yy[1:].tolist()):
            ia, ib = int(a), int(b)
            if 0 <= ia < n_labels and 0 <= ib < n_labels:
                trans_counts[ia, ib] += 1.0
    else:
        gg = np.asarray(groups)
        last_group = None
        last_label = None
        for lbl, group in zip(yy.tolist(), gg.tolist()):
            cur_label = int(lbl)
            if not (0 <= cur_label < n_labels):
                last_group = group
                last_label = None
                continue
            if last_group is None or group != last_group:
                start_counts[cur_label] += 1.0
            elif last_label is not None:
                trans_counts[last_label, cur_label] += 1.0
            last_group = group
            last_label = cur_label

    trans = _normalize_rows(trans_counts, min_mass=1e-9)
    start = np.clip(start_counts, 1e-9, None)
    start /= np.sum(start) + 1e-12
    return trans, start


def _build_data_index(data_dir: str) -> Dict[str, str]:
    index: Dict[str, str] = {}
    for root, _, files in os.walk(data_dir):
        for f in files:
            suffix = os.path.splitext(f)[1].lower()
            is_mat = suffix == ".mat"
            full_path = os.path.join(root, f)
            if not is_project_machine_measurement_path(full_path, data_dir=data_dir):
                continue
            is_measurement_csv = suffix == ".csv" and is_likely_measurement_csv_path(full_path)
            if not (is_mat or is_measurement_csv):
                continue
            relative_path = os.path.relpath(full_path, data_dir).replace("\\", "/")
            index.setdefault(relative_path, full_path)
            checksum = compute_file_sha256(full_path)
            if checksum is not None:
                checksum_key = f"sha256:{checksum}"
                if checksum_key in index and index[checksum_key] != full_path:
                    # Multiple local copies of identical bytes require an
                    # interactive choice; batch training must not pick one.
                    index[checksum_key] = ""
                else:
                    index[checksum_key] = full_path
    return index


def _extract_metadata_from_annotation(data: dict) -> Tuple[str, Optional[float], str]:
    measurement = data.get("measurement") if isinstance(data, dict) else {}
    if not isinstance(measurement, dict):
        return "", None, ""
    machine = str(measurement.get("machine_name") or "")
    spindle_rpm = measurement.get("spindle_rpm")
    if isinstance(spindle_rpm, dict):
        spindle_rpm = spindle_rpm.get("nominal")
    try:
        rpm = float(spindle_rpm)
    except (TypeError, ValueError):
        rpm = None
    source_file = str(measurement.get("relative_source_path") or "").replace("\\", "/")
    if not source_file:
        checksum = str(measurement.get("source_checksum_sha256") or "")
        measurement_ref = data.get("measurement_ref")
        measurement_ref = measurement_ref if isinstance(measurement_ref, dict) else {}
        checksum = checksum or str(measurement_ref.get("source_checksum_sha256") or "")
        if len(checksum) == 64:
            source_file = f"sha256:{checksum}"
    return machine, rpm, source_file


def _find_source_file(label_path: str, data_index: Dict[str, str], source_file: str) -> Optional[str]:
    del label_path
    return data_index.get(str(source_file or "").replace("\\", "/"))


def _select_axis_signal(data: np.ndarray, axis: str) -> Optional[np.ndarray]:
    x, y, z = _select_xyz_signals(data)
    return compose_axis_selection_signal(axis, signal_x=x, signal_y=y, signal_z=z)


def _select_xyz_signals(
    data: np.ndarray,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
    if data is None:
        return None, None, None
    return extract_signal_axes(data)


def _split_train_val_indices(
    y: np.ndarray,
    groups: np.ndarray,
    val_ratio: float,
    seed: int,
    mode: str = "file",
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Split indices for train/validation.
    Grouped modes avoid window leakage by separating whole files or complete
    operating-condition families.
    """
    n = len(y)
    if n == 0:
        return np.array([], dtype=int), np.array([], dtype=int)

    if val_ratio <= 0.0 or val_ratio >= 1.0:
        return np.arange(n, dtype=int), np.array([], dtype=int)

    rng = np.random.RandomState(seed)

    if mode in {"file", "operating_condition"} and groups is not None and len(groups) == n:
        unique_groups = np.array(sorted(set(groups.tolist())))
        if len(unique_groups) >= 2:
            rng.shuffle(unique_groups)
            target_val = max(1, int(round(n * val_ratio)))

            val_groups = []
            val_count = 0
            for g in unique_groups:
                g_count = int(np.sum(groups == g))
                val_groups.append(g)
                val_count += g_count
                if val_count >= target_val:
                    break

            val_mask = np.isin(groups, val_groups)
            train_mask = ~val_mask
            if np.any(train_mask) and np.any(val_mask):
                train_idx = np.where(train_mask)[0]
                val_idx = np.where(val_mask)[0]
                return train_idx, val_idx

    idx = np.arange(n)
    rng.shuffle(idx)
    split = int(n * (1.0 - val_ratio))
    return idx[:split], idx[split:]


def normalize_test_split_key(source_path: object) -> str:
    """Return the portable ``<machine>/<measurement>.mat`` identity of a file.

    A run refers to a measurement by its absolute path, which differs between
    workstations and between copies of the dataset. The last two path components
    are the part every copy shares, so a pinned test split written on one
    machine stays valid on another. Matching is case-insensitive because the
    dataset is kept on case-preserving but case-insensitive volumes.
    """

    normalized = str(source_path or "").replace("\\", "/").strip().rstrip("/")
    parts = [part for part in normalized.split("/") if part]
    if not parts:
        return ""
    return "/".join(parts[-2:]).casefold()


def _resolve_pinned_test_groups(
    fixed_test_sources: Optional[Sequence[str]],
    *,
    sources: np.ndarray,
    split_groups: np.ndarray,
    use_condition_groups: bool,
) -> Tuple[Optional[list], Optional[Dict]]:
    """Translate pinned measurement keys into the split's group values.

    Returns ``(None, None)`` when no split is pinned. Missing measurements are a
    hard error: a shared test split that silently shrinks to whatever the
    current label set happens to contain would defeat its only purpose.
    """

    requested = [
        key
        for key in (
            normalize_test_split_key(value)
            for value in (fixed_test_sources or [])
        )
        if key
    ]
    if not requested:
        return None, None

    requested = list(dict.fromkeys(requested))
    source_values = np.asarray(sources)
    available: Dict[str, set] = {}
    for index, source_path in enumerate(source_values.tolist()):
        available.setdefault(normalize_test_split_key(source_path), set()).add(
            index
        )

    # A split may cover other machines. Require every in-scope measurement
    # to preserve the requested shared test set.
    machines_in_run = {
        key.split("/", 1)[0] for key in available if "/" in key
    }
    out_of_scope = [
        key
        for key in requested
        if "/" in key and key.split("/", 1)[0] not in machines_in_run
    ]
    in_scope = [key for key in requested if key not in set(out_of_scope)]
    if not in_scope:
        raise RuntimeError(
            "The pinned test split covers no machine this run trains on."
        )

    matched_indices: set[int] = set()
    missing: list[str] = []
    for key in in_scope:
        indices = available.get(key)
        if indices:
            matched_indices |= indices
        else:
            missing.append(key)
    if missing:
        raise RuntimeError(
            "The pinned test split lists measurements this run does not "
            "contain: "
            + ", ".join(missing[:10])
            + (f" (and {len(missing) - 10} more)" if len(missing) > 10 else "")
            + ". Rebuild the split file from the measurements that all "
            "compared runs actually train on."
        )

    split_values = np.asarray(split_groups)
    pinned = sorted({split_values[index] for index in matched_indices})
    audit: Dict[str, object] = {
        "requested_measurements": requested,
        "measurements_outside_machine_scope": sorted(out_of_scope),
        "matched_measurements": sorted(
            {
                normalize_test_split_key(source_values[index])
                for index in matched_indices
            }
        ),
        "split_group_mode": (
            "operating_condition" if use_condition_groups else "file"
        ),
        "pinned_split_groups": [str(value) for value in pinned],
    }

    if use_condition_groups:
        # Pin the complete operating-condition group and report the measurements
        # that enter the test split with the requested file.
        expanded = np.flatnonzero(np.isin(split_values, np.asarray(pinned, dtype=object)))
        added = sorted(
            {
                normalize_test_split_key(source_values[index])
                for index in expanded.tolist()
            }
            - set(audit["matched_measurements"])
        )
        audit["measurements_added_by_condition_family"] = added
        if added:
            print(
                f"[ML] Pinned test split: {len(added)} additional measurements "
                "join the test set because they share an operating-condition "
                "family with a pinned measurement."
            )

    print(
        f"[ML] Pinned test split active: {len(audit['matched_measurements'])} "
        f"measurements, {len(pinned)} split groups."
        + (
            f" {len(out_of_scope)} listed measurements belong to other "
            "machines and are ignored."
            if out_of_scope
            else ""
        )
    )
    return pinned, audit


def _split_with_pinned_test_groups(
    labels: np.ndarray,
    group_values: np.ndarray,
    pinned_groups: Sequence,
    *,
    selection_ratio: float,
    calibration_ratio: float,
    seed: int,
) -> Dict[str, np.ndarray]:
    """Hold out exactly the pinned groups, then split the remainder as usual."""

    pinned = np.asarray(sorted(set(pinned_groups)), dtype=object)
    test_mask = np.isin(group_values, pinned)
    test_idx = np.flatnonzero(test_mask)
    if test_idx.size == 0:
        raise RuntimeError(
            "The pinned test split matches no window in this run."
        )
    remaining_mask = ~test_mask
    if not np.any(remaining_mask):
        raise RuntimeError(
            "The pinned test split covers every window; nothing is left to "
            "train on."
        )

    remaining_groups = np.asarray(
        sorted(set(group_values[remaining_mask].tolist())),
        dtype=object,
    )
    n_remaining = int(np.count_nonzero(remaining_mask))
    chosen_groups: Dict[str, np.ndarray] = {}
    ratios = (
        ("selection", float(np.clip(selection_ratio, 0.0, 0.30))),
        ("calibration", float(np.clip(calibration_ratio, 0.0, 0.25))),
    )
    for offset, (name, ratio) in enumerate(ratios):
        target = int(round(n_remaining * ratio))
        # Both auxiliary splits are optional. Giving them away when only a
        # handful of groups remain would leave the training split too small.
        if target <= 0 or remaining_groups.size < 4:
            chosen_groups[name] = np.asarray([], dtype=object)
            continue
        chosen = _select_balanced_group_subset(
            labels,
            group_values,
            remaining_groups,
            target,
            seed=int(seed) + 101 * (offset + 1),
        )
        chosen_groups[name] = chosen
        if chosen.size:
            remaining_groups = remaining_groups[
                ~np.isin(remaining_groups, chosen)
            ]

    result = {
        name: np.flatnonzero(np.isin(group_values, chosen_groups[name]))
        for name in ("selection", "calibration")
    }
    result["test"] = test_idx
    result["train"] = np.flatnonzero(np.isin(group_values, remaining_groups))
    if result["train"].size == 0:
        raise RuntimeError(
            "The pinned test split leaves no training windows. Reduce the "
            "pinned measurements or the selection/calibration shares."
        )
    return result


def _select_balanced_group_subset(
    y: np.ndarray,
    groups: np.ndarray,
    candidate_groups: np.ndarray,
    target_windows: int,
    *,
    seed: int,
    trials: int = 2000,
) -> np.ndarray:
    """Choose whole files with approximately representative class shares."""

    candidates = np.asarray(candidate_groups, dtype=object)
    if candidates.size <= 1 or target_windows <= 0:
        return np.asarray([], dtype=object)

    labels = np.asarray(y, dtype=int)
    group_values = np.asarray(groups)
    label_ids = sorted(set(int(value) for value in labels.tolist()))
    label_to_index = {label_id: idx for idx, label_id in enumerate(label_ids)}
    global_counts = np.zeros(len(label_ids), dtype=float)
    group_counts: Dict[object, np.ndarray] = {}
    group_sizes: Dict[object, int] = {}
    for group in candidates.tolist():
        group_labels = labels[group_values == group]
        counts = np.zeros(len(label_ids), dtype=float)
        unique, values = np.unique(group_labels, return_counts=True)
        for label_id, count in zip(unique.tolist(), values.tolist()):
            counts[label_to_index[int(label_id)]] = float(count)
        group_counts[group] = counts
        group_sizes[group] = int(group_labels.size)
        global_counts += counts

    global_share = global_counts / max(1.0, float(np.sum(global_counts)))
    rng = np.random.RandomState(int(seed))
    best_groups: list[object] = []
    best_score = float("inf")
    max_selected = max(1, int(candidates.size) - 1)

    for _ in range(max(100, int(trials))):
        order = candidates.copy()
        rng.shuffle(order)
        selected: list[object] = []
        selected_count = 0
        selected_class_counts = np.zeros(len(label_ids), dtype=float)
        for group in order.tolist():
            if len(selected) >= max_selected:
                break
            selected.append(group)
            selected_count += group_sizes[group]
            selected_class_counts += group_counts[group]
            if selected_count >= int(target_windows):
                break
        if not selected:
            continue
        selected_share = selected_class_counts / max(1.0, float(selected_count))
        size_error = abs(float(selected_count - target_windows)) / max(
            1.0,
            float(target_windows),
        )
        distribution_error = float(np.mean(np.abs(selected_share - global_share)))
        missing_classes = int(
            np.sum((global_counts > 0.0) & (selected_class_counts <= 0.0))
        )
        score = size_error + 2.0 * distribution_error + 0.35 * missing_classes
        if score < best_score:
            best_score = score
            best_groups = list(selected)

    return np.asarray(best_groups, dtype=object)


def _split_train_selection_calibration_test_indices(
    y: np.ndarray,
    groups: np.ndarray,
    *,
    test_ratio: float,
    selection_ratio: float,
    calibration_ratio: float,
    seed: int,
    mode: str = "file",
    pinned_test_groups: Optional[Sequence] = None,
) -> Dict[str, np.ndarray]:
    """Create independent train, model-selection, calibration, and test splits."""

    labels = np.asarray(y, dtype=int)
    group_values = np.asarray(groups)
    n = int(labels.size)
    empty = np.asarray([], dtype=int)
    if n <= 0:
        return {
            "train": empty,
            "selection": empty,
            "calibration": empty,
            "test": empty,
        }

    if pinned_test_groups:
        return _split_with_pinned_test_groups(
            labels,
            group_values,
            pinned_test_groups,
            selection_ratio=selection_ratio,
            calibration_ratio=calibration_ratio,
            seed=seed,
        )

    ratios = {
        "test": float(np.clip(test_ratio, 0.0, 0.45)),
        "selection": float(np.clip(selection_ratio, 0.0, 0.30)),
        "calibration": float(np.clip(calibration_ratio, 0.0, 0.25)),
    }
    if sum(ratios.values()) >= 0.8:
        scale = 0.75 / max(sum(ratios.values()), 1e-12)
        ratios = {key: value * scale for key, value in ratios.items()}

    rng = np.random.RandomState(int(seed))
    if mode not in {"file", "operating_condition"} or group_values.size != n:
        indices = np.arange(n, dtype=int)
        rng.shuffle(indices)
        cursor = 0
        result: Dict[str, np.ndarray] = {}
        for name in ("test", "selection", "calibration"):
            count = int(round(n * ratios[name]))
            result[name] = np.sort(indices[cursor : cursor + count])
            cursor += count
        result["train"] = np.sort(indices[cursor:])
        return result

    remaining_groups = np.asarray(sorted(set(group_values.tolist())), dtype=object)
    if remaining_groups.size < 8:
        train_idx, test_idx = _split_train_val_indices(
            labels,
            group_values,
            val_ratio=ratios["test"],
            seed=seed,
            mode=mode,
        )
        return {
            "train": train_idx,
            "selection": empty,
            "calibration": empty,
            "test": test_idx,
        }

    selected_groups: Dict[str, np.ndarray] = {}
    for offset, name in enumerate(("test", "selection", "calibration")):
        target = max(1, int(round(n * ratios[name])))
        chosen = _select_balanced_group_subset(
            labels,
            group_values,
            remaining_groups,
            target,
            seed=int(seed) + 101 * (offset + 1),
        )
        selected_groups[name] = chosen
        if chosen.size:
            remaining_groups = remaining_groups[
                ~np.isin(remaining_groups, chosen)
            ]

    result = {
        name: np.flatnonzero(np.isin(group_values, selected_groups[name]))
        for name in ("test", "selection", "calibration")
    }
    result["train"] = np.flatnonzero(np.isin(group_values, remaining_groups))

    if result["train"].size == 0 or result["test"].size == 0:
        train_idx, test_idx = _split_train_val_indices(
            labels,
            group_values,
            val_ratio=ratios["test"],
            seed=seed,
            mode=mode,
        )
        return {
            "train": train_idx,
            "selection": empty,
            "calibration": empty,
            "test": test_idx,
        }
    return result


def _compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    label_ids: List[int],
    *,
    label_names: Optional[Dict[int, str]] = None,
    evaluation_scope: Optional[str] = None,
) -> Dict:
    y_true_arr = np.asarray(y_true, dtype=int).ravel()
    y_pred_arr = np.asarray(y_pred, dtype=int).ravel()
    total_windows = int(min(y_true_arr.size, y_pred_arr.size))
    y_true_arr = y_true_arr[:total_windows]
    y_pred_arr = y_pred_arr[:total_windows]
    cm = np.zeros((len(label_ids), len(label_ids)), dtype=int)
    index = {lbl: i for i, lbl in enumerate(label_ids)}

    for t, p in zip(y_true_arr.tolist(), y_pred_arr.tolist()):
        if t in index and p in index:
            cm[index[t], index[p]] += 1

    per_class = []
    recalls = []
    f1s = []
    supports = []
    truth_in_scope = np.isin(y_true_arr, label_ids)
    for i, lbl in enumerate(label_ids):
        tp = cm[i, i]
        # Count predictions outside the evaluation classes as errors if the
        # reference class is in scope. The square confusion matrix omits them.
        fp = int(
            np.count_nonzero(
                truth_in_scope
                & (y_pred_arr == int(lbl))
                & (y_true_arr != int(lbl))
            )
        )
        support = int(np.count_nonzero(y_true_arr == int(lbl)))
        fn = int(support - tp)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        per_class.append(
            {
                "label_id": int(lbl),
                "label_name": (label_names or LABEL_NAMES).get(
                    int(lbl),
                    str(lbl),
                ),
                "precision": float(precision),
                "recall": float(recall),
                "f1": float(f1),
                "support": support,
            }
        )
        if support > 0:
            recalls.append(recall)
            f1s.append(f1)
            supports.append(support)

    # The evaluation scope is defined by ground truth. An out-of-scope truth
    # class is excluded by policy; an out-of-scope prediction for an in-scope
    # truth remains an error and must never disappear from the denominator.
    scored_windows = int(np.count_nonzero(truth_in_scope))
    excluded_truth = _class_distribution(y_true_arr[~truth_in_scope])
    excluded_predictions = _class_distribution(
        y_pred_arr[truth_in_scope & ~np.isin(y_pred_arr, label_ids)]
    )
    accuracy = (
        float(
            np.mean(
                y_true_arr[truth_in_scope] == y_pred_arr[truth_in_scope]
            )
        )
        if np.any(truth_in_scope)
        else 0.0
    )
    balanced_accuracy = float(np.mean(recalls)) if recalls else 0.0
    macro_f1 = float(np.mean(f1s)) if f1s else 0.0
    weighted_f1 = 0.0
    if supports:
        weighted_f1 = float(np.sum(np.array(f1s) * np.array(supports)) / np.sum(supports))

    normalized_label_ids = [int(value) for value in label_ids]
    if evaluation_scope is None:
        if normalized_label_ids == [0, 1, 2]:
            evaluation_scope = "stability_three_class"
        elif normalized_label_ids == [0, 1, 2, 3]:
            evaluation_scope = "operational_four_class_with_air_cut"
        else:
            evaluation_scope = "configured_class_scope"

    return {
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "label_ids": normalized_label_ids,
        "confusion_matrix": cm.tolist(),
        "per_class": per_class,
        "evaluation_scope": str(evaluation_scope),
        "total_windows": total_windows,
        "scored_windows": scored_windows,
        # Compatibility alias now intentionally means scored, not merely
        # selected, windows.  Older reports used this key inconsistently.
        "n_eval_windows": scored_windows,
        "excluded_windows": int(total_windows - scored_windows),
        "excluded_truth_classes": excluded_truth,
        "excluded_prediction_classes": excluded_predictions,
    }


def _class_distribution(values: np.ndarray) -> Dict[int, int]:
    labels = np.asarray(values, dtype=int)
    if labels.size == 0:
        return {}
    unique, counts = np.unique(labels, return_counts=True)
    return {
        int(label_id): int(count)
        for label_id, count in zip(unique.tolist(), counts.tolist())
    }


def _track_aware_operational_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> Dict[str, Dict]:
    true_labels = np.asarray(y_true, dtype=int)
    pred_labels = np.asarray(y_pred, dtype=int)
    n = min(true_labels.size, pred_labels.size)
    true_labels = true_labels[:n]
    pred_labels = pred_labels[:n]

    process_names = {
        0: "Air Cut",
        1: "Entry",
        2: "Unknown Cutting",
        3: "Exit",
    }

    def _process_map(values: np.ndarray) -> np.ndarray:
        mapped = np.full(values.size, -1, dtype=int)
        mapped[values == AIR_CUT_LABEL] = 0
        mapped[values == ENTRY_LABEL] = 1
        mapped[np.isin(values, [0, 1, 2])] = 2
        mapped[values == EXIT_LABEL] = 3
        return mapped

    true_process = _process_map(true_labels)
    pred_process = _process_map(pred_labels)
    process_mask = (true_process >= 0) & (pred_process >= 0)
    process_metrics = _compute_metrics(
        true_process[process_mask],
        pred_process[process_mask],
        label_ids=[0, 1, 2, 3],
        label_names=process_names,
    )

    true_stability = true_labels.copy()
    pred_stability = pred_labels.copy()
    true_stability[np.isin(true_stability, [ENTRY_LABEL, EXIT_LABEL])] = 2
    pred_stability[np.isin(pred_stability, [ENTRY_LABEL, EXIT_LABEL])] = 2
    pred_stability[pred_stability == AIR_CUT_LABEL] = 3
    stability_mask = np.isin(true_stability, [0, 1, 2])
    stability_metrics = _compute_metrics(
        true_stability[stability_mask],
        pred_stability[stability_mask],
        label_ids=[0, 1, 2, 3],
        label_names={
            0: "Chatter",
            1: "Stable",
            2: "Transition",
            3: "Missing/Air Cut",
        },
    )
    stability_metrics["n_excluded_non_cutting"] = int(
        n - np.count_nonzero(stability_mask)
    )
    return {
        "process_track": process_metrics,
        "stability_track": stability_metrics,
    }


def _probability_calibration_metrics(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    class_labels: np.ndarray,
    *,
    n_bins: int = 10,
    label_ids: Optional[List[int]] = None,
) -> Dict:
    y = np.asarray(y_true, dtype=int)
    probs = np.asarray(probabilities, dtype=float)
    classes = np.asarray(class_labels, dtype=int)
    total_samples = int(y.size)
    if probs.ndim != 2 or probs.shape[0] != y.size or probs.shape[1] != classes.size:
        return {
            "available": False,
            "reason": "shape_mismatch",
            "total_samples": total_samples,
            "n_samples": 0,
        }

    class_to_index = {int(label_id): idx for idx, label_id in enumerate(classes.tolist())}
    evaluation_label_ids = list(
        dict.fromkeys(
            int(value)
            for value in (
                classes.tolist() if label_ids is None else label_ids
            )
        )
    )
    missing_probability_classes = [
        label_id
        for label_id in evaluation_label_ids
        if label_id not in class_to_index
    ]
    if missing_probability_classes:
        return {
            "available": False,
            "reason": "missing_probability_classes",
            "total_samples": total_samples,
            "n_samples": 0,
            "label_ids": evaluation_label_ids,
            "missing_probability_classes": missing_probability_classes,
        }

    selected_columns = [
        class_to_index[label_id] for label_id in evaluation_label_ids
    ]
    probs = probs[:, selected_columns]
    probs = np.where(np.isfinite(probs), np.maximum(probs, 0.0), 0.0)
    row_sums = np.sum(probs, axis=1, keepdims=True)
    zero_mass_rows = np.ravel(row_sums <= 1e-12)
    if probs.shape[1] > 0 and np.any(zero_mass_rows):
        probs[zero_mass_rows, :] = 1.0 / float(probs.shape[1])
        row_sums = np.sum(probs, axis=1, keepdims=True)
    probs = probs / np.where(row_sums <= 1e-12, 1.0, row_sums)
    classes = np.asarray(evaluation_label_ids, dtype=int)
    class_to_index = {
        int(label_id): idx for idx, label_id in enumerate(classes.tolist())
    }
    valid_mask = np.isin(y, classes)
    excluded_truth = _class_distribution(y[~valid_mask])
    if not np.any(valid_mask):
        return {
            "available": False,
            "reason": "no_supported_labels",
            "total_samples": total_samples,
            "n_samples": 0,
            "excluded_samples": total_samples,
            "excluded_truth_classes": excluded_truth,
            "label_ids": evaluation_label_ids,
        }
    y = y[valid_mask]
    probs = probs[valid_mask]
    true_indices = np.asarray([class_to_index[int(value)] for value in y], dtype=int)
    one_hot = np.zeros_like(probs)
    one_hot[np.arange(len(y)), true_indices] = 1.0
    brier = float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))
    log_loss = float(
        -np.mean(np.log(np.clip(probs[np.arange(len(y)), true_indices], 1e-12, 1.0)))
    )
    confidence = np.max(probs, axis=1)
    predictions = classes[np.argmax(probs, axis=1)]
    correctness = (predictions == y).astype(float)
    edges = np.linspace(0.0, 1.0, max(2, int(n_bins)) + 1)
    bins = []
    ece = 0.0
    for idx in range(len(edges) - 1):
        lower = float(edges[idx])
        upper = float(edges[idx + 1])
        mask = (
            (confidence >= lower)
            & (
                confidence <= upper
                if idx == len(edges) - 2
                else confidence < upper
            )
        )
        count = int(np.count_nonzero(mask))
        if count <= 0:
            continue
        mean_confidence = float(np.mean(confidence[mask]))
        accuracy = float(np.mean(correctness[mask]))
        ece += (count / len(y)) * abs(mean_confidence - accuracy)
        bins.append(
            {
                "lower": lower,
                "upper": upper,
                "count": count,
                "mean_confidence": mean_confidence,
                "accuracy": accuracy,
            }
        )
    return {
        "available": True,
        "total_samples": total_samples,
        "n_samples": int(len(y)),
        "excluded_samples": int(total_samples - len(y)),
        "excluded_truth_classes": excluded_truth,
        "label_ids": evaluation_label_ids,
        "probability_columns_renormalized": bool(
            len(evaluation_label_ids) != len(class_labels)
        ),
        "zero_probability_mass_rows": int(
            np.count_nonzero(zero_mass_rows & valid_mask)
        ),
        "brier_multiclass": brier,
        "log_loss": log_loss,
        "expected_calibration_error": float(ece),
        "mean_confidence": float(np.mean(confidence)),
        "accuracy": float(np.mean(correctness)),
        "bins": bins,
    }


def _realtime_status(realtime_factor: Optional[float]) -> str:
    """Classify a measured or estimated real-time factor conservatively."""

    if realtime_factor is None or not np.isfinite(realtime_factor):
        return "unavailable"
    if realtime_factor >= 1.0:
        return "faster_than_realtime"
    if realtime_factor >= 0.8:
        return "borderline"
    return "slower_than_realtime"


def _summarize_inference_runtime(
    *,
    signal_samples: int,
    fs: float,
    windows: int,
    feature_count: int,
    total_seconds: float,
    model_load_seconds: float,
    feature_preparation_seconds: float,
    classifier_and_postprocessing_seconds: float,
    feature_cache_hit: bool,
) -> Dict:
    """Build a hardware-specific end-to-end runtime record for one run.

    The resulting real-time factor is signal duration divided by wall-clock
    duration. A value above one means this particular run completed faster
    than the duration of the measured signal; it is not a hardware-independent
    guarantee for every file or deployment target.
    """

    duration_seconds = (
        float(signal_samples) / float(fs)
        if fs and fs > 0 and signal_samples >= 0
        else None
    )
    elapsed = max(0.0, float(total_seconds))
    realtime_factor = (
        float(duration_seconds) / elapsed
        if duration_seconds is not None and elapsed > 0.0
        else None
    )
    window_count = max(0, int(windows))
    return {
        "available": realtime_factor is not None,
        "measurement_scope": "end_to_end_ml_prelabeling",
        "signal_duration_seconds": duration_seconds,
        "wall_clock_seconds": elapsed,
        "realtime_factor": realtime_factor,
        "status": _realtime_status(realtime_factor),
        "faster_than_realtime_on_this_run": bool(
            realtime_factor is not None and realtime_factor >= 1.0
        ),
        "windows": window_count,
        "feature_count": max(0, int(feature_count)),
        "windows_per_second": (
            float(window_count) / elapsed
            if window_count > 0 and elapsed > 0.0
            else None
        ),
        "milliseconds_per_window": (
            1000.0 * elapsed / float(window_count)
            if window_count > 0 and elapsed > 0.0
            else None
        ),
        "feature_cache_hit": bool(feature_cache_hit),
        "stage_seconds": {
            "model_load": max(0.0, float(model_load_seconds)),
            "feature_preparation": max(
                0.0,
                float(feature_preparation_seconds),
            ),
            "setup_classifier_and_postprocessing": max(
                0.0,
                float(classifier_and_postprocessing_seconds),
            ),
        },
        "interpretation": (
            "Measured wall-clock time for this file and hardware. Disk loading "
            "of the measurement and the later spindle-off override are not "
            "included. Re-run on the deployment hardware for a deployment "
            "claim."
        ),
    }


def _benchmark_classifier_inference(
    models: Sequence[object],
    X: Optional[np.ndarray],
    *,
    repeats: int = 3,
    max_windows: int = 10_000,
) -> Dict:
    """Measure classifier throughput on a deterministic feature-matrix prefix."""

    estimators = [model for model in models if model is not None]
    matrix = None if X is None else np.asarray(X, dtype=float)
    if not estimators or matrix is None or matrix.ndim != 2 or len(matrix) == 0:
        return {"available": False, "reason": "no_benchmark_data"}

    sample = matrix[: max(1, int(max_windows))]
    repeat_count = max(1, int(repeats))
    try:
        for estimator in estimators:
            _force_serial_inference_if_needed(estimator)
            _predict_with_probabilities(
                estimator,
                sample[: min(64, len(sample))],
                default_label=0,
            )
        durations = []
        for _ in range(repeat_count):
            started_at = time.perf_counter()
            for estimator in estimators:
                _predict_with_probabilities(
                    estimator,
                    sample,
                    default_label=0,
                )
            durations.append(time.perf_counter() - started_at)
    except Exception as exc:
        logger.warning(
            "Classifier inference benchmark failed: %s",
            exc,
            exc_info=True,
        )
        return {
            "available": False,
            "reason": f"benchmark_failed: {exc}",
        }

    median_seconds = float(np.median(durations))
    p90_seconds = float(np.percentile(durations, 90))
    windows = int(len(sample))
    return {
        "available": median_seconds > 0.0,
        "measurement_scope": "classifier_predict_and_predict_proba",
        "model_stages": int(len(estimators)),
        "sample_windows": windows,
        "feature_count": int(sample.shape[1]),
        "repeats": repeat_count,
        "median_seconds": median_seconds,
        "p90_seconds": p90_seconds,
        "median_milliseconds_per_window": (
            1000.0 * median_seconds / float(windows)
        ),
        "median_windows_per_second": (
            float(windows) / median_seconds
            if median_seconds > 0.0
            else None
        ),
    }


def _build_training_inference_benchmark(
    *,
    feature_extraction_seconds: float,
    feature_extraction_windows: int,
    represented_signal_seconds: float,
    classifier_benchmark: Mapping[str, object],
) -> Dict:
    """Combine measured training extraction and classifier throughput.

    This estimate deliberately excludes model loading, measurement I/O,
    sequence decoding, sample painting, and boundary refinement. Actual
    prelabeling therefore records a separate end-to-end runtime measurement.
    """

    window_count = max(0, int(feature_extraction_windows))
    extraction_seconds = max(0.0, float(feature_extraction_seconds))
    signal_seconds = max(0.0, float(represented_signal_seconds))
    classifier_windows_per_second = classifier_benchmark.get(
        "median_windows_per_second"
    )
    try:
        classifier_rate = float(classifier_windows_per_second)
    except (TypeError, ValueError):
        classifier_rate = 0.0
    extraction_ms_per_window = (
        1000.0 * extraction_seconds / float(window_count)
        if window_count > 0
        else None
    )
    classifier_ms_per_window = (
        1000.0 / classifier_rate if classifier_rate > 0.0 else None
    )
    estimated_ms_per_window = (
        extraction_ms_per_window + classifier_ms_per_window
        if extraction_ms_per_window is not None
        and classifier_ms_per_window is not None
        else None
    )
    required_rate = (
        float(window_count) / signal_seconds
        if window_count > 0 and signal_seconds > 0.0
        else None
    )
    estimated_rate = (
        1000.0 / estimated_ms_per_window
        if estimated_ms_per_window is not None
        and estimated_ms_per_window > 0.0
        else None
    )
    realtime_factor = (
        estimated_rate / required_rate
        if estimated_rate is not None
        and required_rate is not None
        and required_rate > 0.0
        else None
    )
    return {
        "available": realtime_factor is not None,
        "measurement_scope": "feature_extraction_plus_classifier_estimate",
        "feature_extraction_windows": window_count,
        "represented_signal_seconds": signal_seconds,
        "feature_extraction_seconds": extraction_seconds,
        "feature_extraction_milliseconds_per_window": (
            extraction_ms_per_window
        ),
        "classifier": dict(classifier_benchmark),
        "classifier_milliseconds_per_window": classifier_ms_per_window,
        "estimated_milliseconds_per_window": estimated_ms_per_window,
        "required_windows_per_second": required_rate,
        "estimated_windows_per_second": estimated_rate,
        "estimated_realtime_factor": realtime_factor,
        "status": _realtime_status(realtime_factor),
        "estimated_faster_than_realtime": bool(
            realtime_factor is not None and realtime_factor >= 1.0
        ),
        "not_included": [
            "measurement_io",
            "model_loading",
            "sequence_decoding",
            "sample_painting",
            "boundary_refinement",
            "ui_updates",
        ],
        "interpretation": (
            "Hardware-specific estimate measured during training. Use the "
            "end-to-end runtime recorded by an actual prelabeling run for the "
            "stronger real-time assessment."
        ),
    }


def _contiguous_runs(values: np.ndarray) -> List[Tuple[int, int, int]]:
    labels = np.asarray(values, dtype=int)
    if labels.size == 0:
        return []
    runs: List[Tuple[int, int, int]] = []
    start = 0
    for index in range(1, labels.size + 1):
        if index < labels.size and int(labels[index]) == int(labels[start]):
            continue
        runs.append((start, index, int(labels[start])))
        start = index
    return runs


def _sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _dataset_manifest_hash(records: List[Dict]) -> str:
    canonical = json.dumps(
        records,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _operating_condition_group(
    *,
    machine: str,
    nominal_rpm: Optional[float],
    effective_rpm: Optional[float],
    axial_depth_mm: Optional[float],
) -> str:
    """Return a stable machine/RPM/depth family used for leakage-safe splits."""

    rpm_value = nominal_rpm
    if rpm_value is None or not np.isfinite(float(rpm_value)) or float(rpm_value) <= 0:
        rpm_value = effective_rpm
    rpm_token = (
        f"{int(round(float(rpm_value) / 10.0) * 10)}rpm"
        if rpm_value is not None and float(rpm_value) > 0
        else "rpm-unknown"
    )
    depth_token = (
        f"ap-{float(axial_depth_mm):.3f}mm"
        if axial_depth_mm is not None
        and np.isfinite(float(axial_depth_mm))
        and float(axial_depth_mm) >= 0
        else "ap-unknown"
    )
    machine_token = str(machine or "unknown").strip().lower().replace(" ", "-")
    return f"{machine_token}|{rpm_token}|{depth_token}"


def _split_manifest_entry(
    indices: np.ndarray,
    *,
    y: np.ndarray,
    groups: np.ndarray,
    labels_dir: str,
    data_dir: str,
    source_to_label_path: Dict[str, str],
    condition_groups: Optional[np.ndarray] = None,
) -> Dict:
    idx = np.asarray(indices, dtype=int)
    split_groups = sorted(set(np.asarray(groups)[idx].tolist())) if idx.size else []
    files = []
    for source_path in split_groups:
        label_path = source_to_label_path.get(str(source_path))
        files.append(
            {
                "source_file": os.path.relpath(str(source_path), data_dir).replace(
                    "\\",
                    "/",
                ),
                "label_file": (
                    os.path.relpath(label_path, labels_dir).replace("\\", "/")
                    if label_path
                    else None
                ),
            }
        )
    condition_values = (
        sorted(set(np.asarray(condition_groups)[idx].tolist()))
        if condition_groups is not None and idx.size
        else []
    )
    return {
        "windows": int(idx.size),
        "files": files,
        "file_count": int(len(files)),
        "class_counts": _class_distribution(np.asarray(y)[idx]),
        "operating_condition_groups": condition_values,
        "operating_condition_group_count": int(len(condition_values)),
    }


def _segment_and_boundary_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    groups: np.ndarray,
    center_times_s: np.ndarray,
    *,
    label_ids: List[int],
    boundary_match_tolerance_s: float = 0.5,
) -> Dict:
    true_labels = np.asarray(y_true, dtype=int)
    pred_labels = np.asarray(y_pred, dtype=int)
    group_values = np.asarray(groups)
    times = np.asarray(center_times_s, dtype=float)
    segment_rows: Dict[int, Dict[str, object]] = {
        int(label_id): {
            "true_segments": 0,
            "predicted_segments": 0,
            "matched_ious": [],
        }
        for label_id in label_ids
    }
    boundary_errors: List[float] = []
    true_boundaries = 0
    predicted_boundaries = 0
    matched_boundaries = 0

    for group in sorted(set(group_values.tolist())):
        indices = np.flatnonzero(group_values == group)
        if indices.size == 0:
            continue
        truth = true_labels[indices]
        predicted = pred_labels[indices]
        group_times = times[indices]
        true_runs = _contiguous_runs(truth)
        pred_runs = _contiguous_runs(predicted)

        for label_id in label_ids:
            true_segments = [
                run for run in true_runs if int(run[2]) == int(label_id)
            ]
            pred_segments = [
                run for run in pred_runs if int(run[2]) == int(label_id)
            ]
            row = segment_rows[int(label_id)]
            row["true_segments"] = int(row["true_segments"]) + len(true_segments)
            row["predicted_segments"] = int(row["predicted_segments"]) + len(pred_segments)
            used_predictions: set[int] = set()
            for true_start, true_end, _ in true_segments:
                best_iou = 0.0
                best_index = None
                for pred_index, (pred_start, pred_end, _) in enumerate(pred_segments):
                    if pred_index in used_predictions:
                        continue
                    intersection = max(
                        0,
                        min(true_end, pred_end) - max(true_start, pred_start),
                    )
                    union = max(true_end, pred_end) - min(true_start, pred_start)
                    iou = float(intersection / union) if union > 0 else 0.0
                    if iou > best_iou:
                        best_iou = iou
                        best_index = pred_index
                if best_index is not None:
                    used_predictions.add(best_index)
                row["matched_ious"].append(float(best_iou))

        true_events = [
            (float((group_times[index - 1] + group_times[index]) / 2.0), int(truth[index]))
            for index in range(1, len(truth))
            if int(truth[index]) != int(truth[index - 1])
        ]
        pred_events = [
            (
                float((group_times[index - 1] + group_times[index]) / 2.0),
                int(predicted[index]),
            )
            for index in range(1, len(predicted))
            if int(predicted[index]) != int(predicted[index - 1])
        ]
        true_boundaries += len(true_events)
        predicted_boundaries += len(pred_events)
        used_predictions: set[int] = set()
        for true_time, target_label in true_events:
            candidates = [
                (abs(pred_time - true_time), pred_index, pred_time)
                for pred_index, (pred_time, pred_label) in enumerate(pred_events)
                if pred_index not in used_predictions
                and int(pred_label) == int(target_label)
                and abs(pred_time - true_time) <= float(boundary_match_tolerance_s)
            ]
            if not candidates:
                continue
            _, pred_index, pred_time = min(candidates)
            used_predictions.add(pred_index)
            matched_boundaries += 1
            boundary_errors.append(float(pred_time - true_time))

    per_class: Dict[int, Dict] = {}
    all_ious: List[float] = []
    for label_id, row in segment_rows.items():
        ious = [float(value) for value in row.pop("matched_ious")]
        all_ious.extend(ious)
        per_class[int(label_id)] = {
            **row,
            "spurious_segments": max(
                0,
                int(row["predicted_segments"])
                - int(np.count_nonzero(np.asarray(ious) > 0.0)),
            ),
            "mean_iou": float(np.mean(ious)) if ious else None,
            "median_iou": float(np.median(ious)) if ious else None,
            "recall_iou_0_5": (
                float(np.mean(np.asarray(ious) >= 0.5)) if ious else None
            ),
        }
    absolute_errors_ms = np.abs(np.asarray(boundary_errors, dtype=float)) * 1000.0
    total_true_segments = int(
        sum(int(row["true_segments"]) for row in per_class.values())
    )
    total_predicted_segments = int(
        sum(int(row["predicted_segments"]) for row in per_class.values())
    )
    spurious_segments = int(
        sum(int(row["spurious_segments"]) for row in per_class.values())
    )
    return {
        "segments": {
            "mean_iou": float(np.mean(all_ious)) if all_ious else None,
            "median_iou": float(np.median(all_ious)) if all_ious else None,
            "true_segments": total_true_segments,
            "predicted_segments": total_predicted_segments,
            "spurious_segments": spurious_segments,
            "spurious_segments_per_true_segment": (
                float(spurious_segments / total_true_segments)
                if total_true_segments > 0
                else None
            ),
            "per_class": per_class,
        },
        "boundaries": {
            "match_tolerance_ms": float(boundary_match_tolerance_s * 1000.0),
            "true_boundaries": int(true_boundaries),
            "predicted_boundaries": int(predicted_boundaries),
            "matched_boundaries": int(matched_boundaries),
            "match_recall": (
                float(matched_boundaries / true_boundaries)
                if true_boundaries > 0
                else None
            ),
            "mae_ms": (
                float(np.mean(absolute_errors_ms))
                if absolute_errors_ms.size
                else None
            ),
            "median_absolute_error_ms": (
                float(np.median(absolute_errors_ms))
                if absolute_errors_ms.size
                else None
            ),
            "p90_absolute_error_ms": (
                float(np.percentile(absolute_errors_ms, 90))
                if absolute_errors_ms.size
                else None
            ),
            "mean_signed_error_ms": (
                float(np.mean(boundary_errors) * 1000.0)
                if boundary_errors
                else None
            ),
        },
    }


def _evaluate_sample_pipeline_on_test_files(
    *,
    decoded_window_predictions: np.ndarray,
    test_indices: np.ndarray,
    annotation_groups: np.ndarray,
    window_starts: np.ndarray,
    window_ends: np.ndarray,
    annotation_group_to_source_path: Dict[int, str],
    annotation_group_to_label_path: Dict[int, str],
    annotation_group_to_labeler_id: Dict[int, Optional[str]],
    data_dir: str,
    cfg: MLConfig,
    label_ids: List[int],
    annotation_group_to_dataset_record: Mapping[
        int,
        Mapping[str, Any],
    ] | None = None,
) -> Dict:
    """Evaluate painting and boundary snapping for each selected label set.

    A measurement may contribute several label sets.  They share the same
    signal and split group, but each labeler remains an independent temporal
    sequence and therefore needs its own reference labels here.
    """

    test_idx = np.asarray(test_indices, dtype=int)
    test_annotation_groups = np.asarray(annotation_groups)[test_idx]
    truth_parts: List[np.ndarray] = []
    prediction_parts: List[np.ndarray] = []
    group_parts: List[np.ndarray] = []
    time_parts: List[np.ndarray] = []
    used_files: List[str] = []
    used_label_sets: List[Dict[str, Optional[str]]] = []
    skipped_files: List[Dict[str, str]] = []

    for group_number, annotation_group in enumerate(
        sorted(set(test_annotation_groups.tolist()))
    ):
        local_indices = np.flatnonzero(
            test_annotation_groups == annotation_group
        )
        global_indices = test_idx[local_indices]
        source_path = annotation_group_to_source_path.get(int(annotation_group))
        label_path = annotation_group_to_label_path.get(int(annotation_group))
        labeler_id = annotation_group_to_labeler_id.get(int(annotation_group))
        if not source_path:
            skipped_files.append(
                {
                    "annotation_group": str(annotation_group),
                    "reason": "source_path_missing",
                }
            )
            continue
        if not label_path:
            skipped_files.append(
                {"source_file": str(source_path), "reason": "label_path_missing"}
            )
            continue
        meta = parse_metadata_from_filename(
            str(source_path),
            data_dir=data_dir,
        )
        dataset_record = (
            annotation_group_to_dataset_record or {}
        ).get(int(annotation_group), {})
        machine = str(
            dataset_record.get("machine")
            or meta.get("machine")
            or ""
        )
        project_key = str(
            dataset_record.get("project_key")
            or meta.get("project_key")
            or ""
        )
        project_id = str(
            dataset_record.get("project_id")
            or meta.get("project_id")
            or ""
        )
        project_reference = project_id or project_key
        project_settings = meta.get("project_machine_settings")
        data_mat = load_data_safe(
            str(source_path),
            machine_name=machine,
            **(
                {"project_key": project_reference}
                if project_reference
                else {}
            ),
            project_settings=project_settings,
        )
        signal = _select_axis_signal(data_mat, cfg.axis)
        if signal is None or len(signal) < 2:
            skipped_files.append(
                {"source_file": str(source_path), "reason": "signal_unreadable"}
            )
            continue
        try:
            fs = float(dataset_record.get("sample_rate_hz"))
        except (TypeError, ValueError):
            fs = 0.0
        if not np.isfinite(fs) or fs <= 0.0:
            fs, _ = get_sample_rate(
                machine,
                os.path.basename(str(source_path)),
                return_source=True,
                **(
                    {"project_key": project_reference}
                    if project_reference
                    else {}
                ),
                **(
                    {"project_settings": project_settings}
                    if project_settings
                    else {}
                ),
            )
        if fs is None or fs <= 0:
            skipped_files.append(
                {"source_file": str(source_path), "reason": "sample_rate_metadata_missing"}
            )
            continue
        encoder_plan = None
        if has_usable_encoder_signal(
            data_mat,
            machine,
            project_settings=project_settings,
        ):
            try:
                encoder_plan = build_angle_batch_plan(
                    data_mat,
                    machine,
                    os.path.basename(str(source_path)),
                    float(fs),
                    rpm=None,
                    sensor_factor=meta.get("sensor_factor"),
                    number_of_revolutions_per_batch=4,
                    project_settings=project_settings,
                )
            except Exception:
                encoder_plan = None
        rpm, _rpm_source = resolve_inference_rpm(
            nominal_rpm=meta.get("rpm"),
            fs=fs,
            encoder_angles=(
                encoder_plan.get("wrapped_angles")
                if isinstance(encoder_plan, dict)
                else None
            ),
            encoder_source=(
                encoder_plan.get("source")
                if isinstance(encoder_plan, dict)
                else None
            ),
        )
        if rpm is None:
            skipped_files.append(
                {
                    "source_file": str(source_path),
                    "reason": "rpm_encoder_and_metadata_missing",
                }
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
                    **({"labeler_id": labeler_id} if labeler_id else {}),
                )
            except Exception as exc:
                skipped_files.append(
                    {
                        "source_file": str(source_path),
                        "reason": f"labels_unreadable: {exc}",
                    }
                )
                continue
            if cfg.target_mode == TARGET_MODE_LEGACY_MULTICLASS:
                truth, _ = build_legacy_multiclass_training_targets(
                    tracks
                )
            else:
                truth, _ = build_track_aware_training_targets(tracks)
        else:
            truth, _ = load_flat_labels_from_annotation_json(
                label_path,
                len(signal),
                fs,
                **({"labeler_id": labeler_id} if labeler_id else {}),
            )
        if truth is None:
            skipped_files.append(
                {"source_file": str(source_path), "reason": "labels_unreadable"}
            )
            continue

        windows = [
            (int(window_starts[index]), int(window_ends[index]))
            for index in global_indices.tolist()
        ]
        predictions = _paint_labels_from_windows(
            decoded_window_predictions[local_indices],
            windows,
            len(signal),
            default_label=int(decoded_window_predictions[local_indices][0]),
            align_mode="center",
        )
        if bool(getattr(cfg, "seq_boundary_snap", True)):
            step_samples = (
                int(np.median(np.diff(window_starts[global_indices])))
                if global_indices.size > 1
                else max(1, int(window_ends[global_indices[0]] - window_starts[global_indices[0]]))
            )
            predictions = _refine_entry_exit_boundaries(
                labels=predictions,
                signal=np.asarray(signal, dtype=float),
                fs=float(fs),
                rpm=float(rpm),
                step_samples=step_samples,
                boundary_calibration=load_machine_boundary_calibration(
                    machine,
                    **({"project_key": project_key} if project_key else {}),
                ),
                separate_entry_exit=(
                    cfg.target_mode == TARGET_MODE_TRACK_AWARE_MULTICLASS
                ),
            )

        n = min(len(truth), len(predictions), len(signal))
        truth = np.asarray(truth[:n], dtype=int)
        predictions = np.asarray(predictions[:n], dtype=int)
        valid = np.isin(truth, label_ids)
        if not np.any(valid):
            continue
        truth_parts.append(truth[valid])
        prediction_parts.append(predictions[valid])
        group_parts.append(
            np.full(np.count_nonzero(valid), group_number, dtype=int)
        )
        time_parts.append(np.arange(n, dtype=float)[valid] / float(fs))
        used_files.append(str(source_path))
        used_label_sets.append(
            {
                "source_file": str(source_path),
                "label_file": str(label_path),
                "labeler_id": labeler_id,
            }
        )

    if not truth_parts:
        return {
            "available": False,
            "reason": "no_test_files_evaluated",
            "skipped_files": skipped_files,
        }

    truth_all = np.concatenate(truth_parts)
    predictions_all = np.concatenate(prediction_parts)
    groups_all = np.concatenate(group_parts)
    times_all = np.concatenate(time_parts)
    metrics = _compute_metrics(
        truth_all,
        predictions_all,
        label_ids=label_ids,
        label_names=_label_names_for_target_mode(cfg.target_mode),
    )
    operational = (
        _track_aware_operational_metrics(truth_all, predictions_all)
        if cfg.target_mode == TARGET_MODE_TRACK_AWARE_MULTICLASS
        else None
    )
    return {
        "available": True,
        "pipeline_stage": "sample_grid_after_viterbi_painting_and_boundary_snap",
        "files_evaluated": int(len(set(used_files))),
        "label_sets_evaluated": int(len(used_label_sets)),
        "used_files": sorted(set(used_files)),
        "used_label_sets": used_label_sets,
        "skipped_files": skipped_files,
        "samples": int(truth_all.size),
        "strict_metrics": metrics,
        "operational_track_metrics": operational,
        "segment_and_boundary_metrics": _segment_and_boundary_metrics(
            truth_all,
            predictions_all,
            groups_all,
            times_all,
            label_ids=label_ids,
        ),
    }


def _print_metrics(metrics: Dict) -> None:
    print(
        "[ML] Validation metrics: "
        f"acc={metrics['accuracy']:.3f} | "
        f"bal_acc={metrics['balanced_accuracy']:.3f} | "
        f"macro_f1={metrics['macro_f1']:.3f} | "
        f"weighted_f1={metrics['weighted_f1']:.3f}"
    )
    print("[ML] Per-class:")
    for row in metrics["per_class"]:
        print(
            "   "
            f"{row['label_id']} {row['label_name']:<14} "
            f"prec={row['precision']:.3f} rec={row['recall']:.3f} "
            f"f1={row['f1']:.3f} n={row['support']}"
        )
    print("[ML] Confusion matrix (rows=true, cols=pred):")
    for row in metrics["confusion_matrix"]:
        print("   " + " ".join(f"{int(v):5d}" for v in row))


def _save_feature_importance(
    model,
    feature_names: List[str],
    out_path: str,
    top_k: int = 25,
) -> Optional[List[Dict]]:
    importances = _extract_feature_importances(model, len(feature_names))
    if importances is None:
        return None

    if importances.ndim != 1 or len(importances) != len(feature_names):
        return None

    order = np.argsort(importances)[::-1]
    rows = []
    for idx in order:
        rows.append(
            {
                "feature": feature_names[int(idx)],
                "importance": float(importances[int(idx)]),
            }
        )

    csv_path = out_path + ".feature_importance.csv"
    with open(csv_path, "w") as f:
        f.write("feature,importance\n")
        for row in rows:
            f.write(f"{row['feature']},{row['importance']:.12f}\n")

    print(f"[ML] Feature importance saved: {csv_path}")
    print(f"[ML] Top-{top_k} Features:")
    for row in rows[:top_k]:
        print(f"   {row['feature']:<30} {row['importance']:.6f}")
    return rows


def _extract_feature_importances(
    model: object,
    expected_feature_count: int,
) -> Optional[np.ndarray]:
    """Return impurity importances from an estimator or a fitted wrapper.

    Probability calibration wraps the fitted Random Forest in one or more
    estimator objects.  The calibrated predictor therefore does not expose
    ``feature_importances_`` directly even though its underlying forests do.
    This helper unwraps the common scikit-learn containers and averages the
    importances when calibration produced multiple fitted estimators.
    """

    visited: set[int] = set()

    def _extract(candidate: object) -> Optional[np.ndarray]:
        if candidate is None or id(candidate) in visited:
            return None
        visited.add(id(candidate))

        values = getattr(candidate, "feature_importances_", None)
        if values is not None:
            try:
                result = np.asarray(values, dtype=float)
            except (TypeError, ValueError):
                result = np.asarray([], dtype=float)
            if (
                result.ndim == 1
                and len(result) == expected_feature_count
                and np.all(np.isfinite(result))
            ):
                return result

        calibrated = getattr(candidate, "calibrated_classifiers_", None)
        if calibrated:
            calibrated_values = []
            for fitted_calibrator in calibrated:
                nested = getattr(fitted_calibrator, "estimator", None)
                nested_values = _extract(nested)
                if nested_values is not None:
                    calibrated_values.append(nested_values)
            if calibrated_values:
                return np.mean(np.vstack(calibrated_values), axis=0)

        named_steps = getattr(candidate, "named_steps", None)
        if isinstance(named_steps, Mapping):
            for nested in reversed(list(named_steps.values())):
                nested_values = _extract(nested)
                if nested_values is not None:
                    return nested_values

        for attribute in (
            "estimator",
            "base_estimator",
            "classifier",
        ):
            nested = getattr(candidate, attribute, None)
            if nested is None or nested is candidate:
                continue
            nested_values = _extract(nested)
            if nested_values is not None:
                return nested_values
        return None

    return _extract(model)


_NON_ENGAGED_TRAINING_LABELS = frozenset({_GATE_AIR_CUT_LABEL_ID, _GATE_SPINDLE_OFF_LABEL_ID})


def _target_mode_keep_indices(y: np.ndarray, target_mode: object) -> np.ndarray:
    labels = np.asarray(y, dtype=int)
    normalized = normalize_target_mode(target_mode)
    if normalized == TARGET_MODE_STABILITY_ONLY:
        return np.flatnonzero(np.isin(labels, list(STABILITY_ONLY_LABEL_IDS)))
    if normalized == TARGET_MODE_TRACK_AWARE_MULTICLASS:
        return np.flatnonzero(np.isin(labels, list(TRACK_AWARE_LABEL_IDS)))
    if normalized == TARGET_MODE_HIERARCHICAL_2PLUS3:
        return np.flatnonzero(
            np.isin(labels, list(HIERARCHICAL_SOURCE_LABEL_IDS))
        )
    return np.arange(labels.size, dtype=int)


def build_hierarchical_engagement_targets(labels: np.ndarray) -> np.ndarray:
    """Map source labels to 0=Air Cut and 1=Cutting."""

    source = np.asarray(labels, dtype=int)
    targets = np.full(source.size, -1, dtype=int)
    targets[source == AIR_CUT_LABEL] = ENGAGEMENT_AIR_CUT
    targets[
        np.isin(
            source,
            [
                STABILITY_CHATTER,
                STABILITY_STABLE,
                STABILITY_TRANSITION,
                ENTRY_LABEL,
                EXIT_LABEL,
            ],
        )
    ] = ENGAGEMENT_CUTTING
    return targets


def compose_hierarchical_predictions(
    engagement_predictions: np.ndarray,
    stability_predictions: np.ndarray,
) -> np.ndarray:
    """Combine binary engagement and three-class stability predictions."""

    engagement = np.asarray(engagement_predictions, dtype=int)
    stability = np.asarray(stability_predictions, dtype=int)
    n = min(engagement.size, stability.size)
    out = np.full(n, AIR_CUT_LABEL, dtype=int)
    cutting = engagement[:n] == ENGAGEMENT_CUTTING
    out[cutting] = stability[:n][cutting]
    return out


def compose_hierarchical_probabilities(
    engagement_probabilities: np.ndarray,
    engagement_classes: np.ndarray,
    stability_probabilities: np.ndarray,
    stability_classes: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return joint probabilities for Chatter/Stable/Transition/Air Cut."""

    engagement_probs = np.asarray(engagement_probabilities, dtype=float)
    engagement_labels = np.asarray(engagement_classes, dtype=int)
    stability_probs = np.asarray(stability_probabilities, dtype=float)
    stability_labels = np.asarray(stability_classes, dtype=int)
    n = min(
        engagement_probs.shape[0] if engagement_probs.ndim == 2 else 0,
        stability_probs.shape[0] if stability_probs.ndim == 2 else 0,
    )
    classes = np.asarray([0, 1, 2, AIR_CUT_LABEL], dtype=int)
    combined = np.zeros((n, classes.size), dtype=float)
    if n == 0:
        return combined, classes

    air_matches = np.flatnonzero(
        engagement_labels == ENGAGEMENT_AIR_CUT
    )
    cutting_matches = np.flatnonzero(
        engagement_labels == ENGAGEMENT_CUTTING
    )
    p_air = (
        engagement_probs[:n, int(air_matches[0])]
        if air_matches.size
        else np.zeros(n, dtype=float)
    )
    p_cutting = (
        engagement_probs[:n, int(cutting_matches[0])]
        if cutting_matches.size
        else 1.0 - p_air
    )
    combined[:, 3] = p_air
    for output_index, label_id in enumerate((0, 1, 2)):
        matches = np.flatnonzero(stability_labels == label_id)
        if matches.size:
            combined[:, output_index] = (
                p_cutting
                * stability_probs[:n, int(matches[0])]
            )
    row_sum = np.sum(combined, axis=1, keepdims=True)
    combined /= np.where(row_sum <= 1e-12, 1.0, row_sum)
    return combined, classes


def _normalize_transition_target(cfg) -> str:
    value = str(
        getattr(cfg, "transition_target", "transition") or "transition"
    ).strip().lower()
    return value if value in {"transition", "stable", "unstable", "discard"} else "transition"


def _stability_class_ids_for_policy(cfg) -> frozenset:
    """Stability-stage class ids after the transition policy.

    Transition (2) leaves the stability stage whenever it is discarded or
    remapped to another class (the remap already rewrote the labels, so 2 is no
    longer present in that case either).
    """
    if _normalize_transition_target(cfg) == "transition":
        return STABILITY_ONLY_LABEL_IDS
    return frozenset({STABILITY_CHATTER, STABILITY_STABLE})


def _policy_stability_label_ids(cfg) -> list:
    return sorted(int(value) for value in _stability_class_ids_for_policy(cfg))


def apply_transition_policy_to_labels(labels: np.ndarray, cfg) -> np.ndarray:
    """Rewrite Transition labels for evaluation to match the training policy.

    Only the remap options change values; "transition"/"discard" are handled via
    the evaluated label-id set, so discarded transition windows fall outside it.
    """
    mode = _normalize_transition_target(cfg)
    if mode not in {"stable", "unstable"}:
        return np.asarray(labels, dtype=int)
    remap_to = STABILITY_STABLE if mode == "stable" else STABILITY_CHATTER
    out = np.asarray(labels, dtype=int).copy()
    out[out == STABILITY_TRANSITION] = int(remap_to)
    return out


def _normalize_entry_exit_stability(cfg) -> str:
    value = str(
        getattr(cfg, "entry_exit_stability", "include") or "include"
    ).strip().lower()
    return value if value in {"include", "discard"} else "include"


def _flat_entry_exit_policy_keep_indices(
    labels: np.ndarray,
    cfg,
) -> np.ndarray:
    """Return flat-comparison rows allowed by the Entry/Exit policy.

    A hierarchical model can keep an Entry/Exit window for its binary
    engagement stage while omitting its uncertain stability label from the
    stability stage. A flat classifier has only one mutually exclusive target
    per window. For the matching ``discard`` policy it must therefore omit the
    complete boundary window instead of learning the merged Entry/Exit class.

    The decision uses the process-derived target ids (4 and 6), not the
    accompanying stability label. It consequently also excludes a boundary
    that happened to be labelled Stable or Chatter on the stability track.
    """

    values = np.asarray(labels, dtype=int)
    if (
        normalize_target_mode(getattr(cfg, "target_mode", None))
        != TARGET_MODE_LEGACY_MULTICLASS
        or _normalize_entry_exit_stability(cfg) != "discard"
    ):
        return np.arange(values.size, dtype=int)
    return np.flatnonzero(~np.isin(values, [ENTRY_LABEL, EXIT_LABEL]))


def _discard_entry_exit_from_stability(
    labels: np.ndarray,
    label_path: str,
    n_samples: int,
    fs: float,
    labeler_kwargs: dict,
) -> np.ndarray:
    """Relabel entry/exit samples to their process class (Entry/Exit).

    Those windows then leave the stability stage (flat 4/6 is outside the
    stability class set) while remaining available for the engagement stage.
    Only used for the non-default ``entry_exit_stability='discard'`` path.
    """
    try:
        tracks = load_label_tracks_from_annotation_json(
            label_path, n_samples, fs, **labeler_kwargs
        )
    except Exception:
        return labels
    engagement = np.asarray(tracks.engagement, dtype=int)
    out = np.asarray(labels, dtype=int).copy()
    m = min(len(out), len(engagement))
    eng = engagement[:m]
    out[:m][eng == ENGAGEMENT_MATERIAL_ENTRY] = ENTRY_LABEL
    out[:m][eng == ENGAGEMENT_MATERIAL_EXIT] = EXIT_LABEL
    return out


def hierarchical_evaluation_truth(labels: np.ndarray, cfg=None) -> np.ndarray:
    """Map Entry/Exit source windows to Transition for four-class evaluation.

    When ``cfg`` is provided the transition policy is applied on top so the
    evaluation truth matches the trained label scheme. If entry/exit is
    discarded from the stability stage, those windows keep their process class
    (Entry/Exit), which falls outside the evaluated stability ids.
    """

    truth = np.asarray(labels, dtype=int).copy()
    if cfg is None or _normalize_entry_exit_stability(cfg) != "discard":
        truth[np.isin(truth, [ENTRY_LABEL, EXIT_LABEL])] = STABILITY_TRANSITION
    if cfg is not None:
        truth = apply_transition_policy_to_labels(truth, cfg)
    return truth


def _architecture_comparison_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    cfg: MLConfig,
) -> Dict[str, object]:
    """Evaluate flat and hierarchical predictions on identical target scopes.

    A flat classifier can predict Entry/Exit directly, whereas the hierarchical
    pipeline emits only Air Cut and the configured stability classes. Comparing
    each model's native multiclass Macro F1 would therefore reward or penalize
    different tasks. This projection reports three architecture-neutral views:
    the common operational classes, binary engagement, and stability during
    true cutting windows.
    """

    true_labels = np.asarray(y_true, dtype=int).ravel()
    pred_labels = np.asarray(y_pred, dtype=int).ravel()
    n = min(true_labels.size, pred_labels.size)
    true_labels = true_labels[:n]
    pred_labels = pred_labels[:n]

    common_truth = hierarchical_evaluation_truth(true_labels, cfg)
    common_predictions = hierarchical_evaluation_truth(pred_labels, cfg)
    stability_label_ids = _policy_stability_label_ids(cfg)
    combined_label_ids = stability_label_ids + [AIR_CUT_LABEL]

    engagement_truth = build_hierarchical_engagement_targets(true_labels)
    engagement_predictions = build_hierarchical_engagement_targets(
        pred_labels
    )
    stability_truth_mask = np.isin(
        common_truth,
        stability_label_ids,
    )

    return {
        "comparison_scope": "architecture_neutral_operational_targets",
        "reference_target": "flat_compatibility_labels",
        "transition_policy": _normalize_transition_target(cfg),
        "entry_exit_stability": _normalize_entry_exit_stability(cfg),
        "combined_operational": _compute_metrics(
            common_truth,
            common_predictions,
            label_ids=combined_label_ids,
            evaluation_scope="architecture_neutral_operational_targets",
        ),
        "engagement": _compute_metrics(
            engagement_truth,
            engagement_predictions,
            label_ids=[ENGAGEMENT_AIR_CUT, ENGAGEMENT_CUTTING],
            label_names={
                ENGAGEMENT_AIR_CUT: "Air Cut",
                ENGAGEMENT_CUTTING: "Cutting",
            },
            evaluation_scope="architecture_neutral_binary_engagement",
        ),
        "stability_on_cutting": _compute_metrics(
            common_truth[stability_truth_mask],
            common_predictions[stability_truth_mask],
            label_ids=stability_label_ids,
            evaluation_scope="architecture_neutral_stability_on_cutting",
        ),
    }


def decode_hierarchical_predictions(
    *,
    engagement_predictions: np.ndarray,
    engagement_probabilities: np.ndarray,
    engagement_classes: np.ndarray,
    stability_predictions: np.ndarray,
    stability_probabilities: np.ndarray,
    stability_classes: np.ndarray,
    bundle: Dict,
    cfg: MLConfig,
    step_duration_ms: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Decode both hierarchy stages and return combined predictions/probabilities."""

    decode_mode = str(cfg.seq_decode_mode or "viterbi").strip().lower()
    decode_enabled = bool(cfg.seq_decode_enabled) and decode_mode not in {
        "off",
        "none",
        "0",
        "false",
    }
    smoothing_windows = (
        max(1, int(cfg.seq_proba_smooth_windows))
        if decode_enabled
        else 1
    )
    engagement_probs = _moving_average_probabilities(
        engagement_probabilities,
        smoothing_windows,
    )
    engagement_labels = np.asarray(engagement_classes, dtype=int)
    if decode_enabled:
        cutting_matches = np.flatnonzero(
            engagement_labels == ENGAGEMENT_CUTTING
        )
        if cutting_matches.size:
            cutting_probability = engagement_probs[
                :,
                int(cutting_matches[0]),
            ]
            engagement_decoded = np.where(
                cutting_probability
                >= float(
                    np.clip(
                        cfg.hierarchical_cutting_threshold,
                        0.05,
                        0.95,
                    )
                ),
                ENGAGEMENT_CUTTING,
                ENGAGEMENT_AIR_CUT,
            ).astype(int)
        else:
            engagement_decoded = np.asarray(
                engagement_predictions,
                dtype=int,
            ).copy()
        engagement_decoded = _apply_min_run_smoothing(
            engagement_decoded,
            min_run_windows=_minimum_run_windows_for_step(
                cfg,
                step_duration_ms,
            ),
            protected_labels=set(),
            probs=engagement_probs,
            class_labels=engagement_labels,
        )
    else:
        engagement_decoded = np.asarray(
            engagement_predictions,
            dtype=int,
        ).copy()

    stability_cfg = MLConfig.from_dict(cfg.to_dict())
    stability_cfg.target_mode = TARGET_MODE_STABILITY_ONLY
    stability_cfg.seq_decode_enabled = decode_enabled
    stability_cfg.seq_decode_mode = decode_mode if decode_enabled else "off"
    stability_decoded = _decode_prediction_sequence(
        raw_preds=stability_predictions,
        probs=stability_probabilities,
        class_labels=stability_classes,
        bundle=bundle,
        cfg=stability_cfg,
        force_enabled=decode_enabled,
        step_duration_ms=step_duration_ms,
    )
    combined_predictions = compose_hierarchical_predictions(
        engagement_decoded,
        stability_decoded,
    )
    combined_probabilities, combined_classes = (
        compose_hierarchical_probabilities(
            engagement_probs,
            engagement_labels,
            _moving_average_probabilities(
                stability_probabilities,
                smoothing_windows,
            ),
            stability_classes,
        )
    )
    return (
        combined_predictions,
        combined_probabilities,
        combined_classes,
        engagement_decoded,
    )


def build_track_aware_training_targets(tracks) -> Tuple[np.ndarray, np.ndarray]:
    """Build the six mutually exclusive ML targets from two-track annotations."""

    engagement = np.asarray(tracks.engagement, dtype=int).copy()
    stability = np.asarray(tracks.stability, dtype=int)
    engagement_confidence = np.asarray(tracks.engagement_confidence, dtype=float)
    stability_confidence = np.asarray(tracks.stability_confidence, dtype=float)
    n = min(
        engagement.size,
        stability.size,
        engagement_confidence.size,
        stability_confidence.size,
    )
    engagement = engagement[:n]
    stability = stability[:n]
    engagement_confidence = engagement_confidence[:n]
    stability_confidence = stability_confidence[:n]
    resolve_material_entry_exit_labels(engagement)

    labels = np.full(n, -1, dtype=int)
    confidence = np.zeros(n, dtype=float)

    stability_mask = np.isin(
        stability,
        [STABILITY_CHATTER, STABILITY_STABLE, STABILITY_TRANSITION],
    )
    labels[stability_mask] = stability[stability_mask]
    confidence[stability_mask] = stability_confidence[stability_mask]

    process_targets = (
        (ENGAGEMENT_OUTSIDE_MATERIAL, AIR_CUT_LABEL),
        (ENGAGEMENT_MATERIAL_ENTRY, ENTRY_LABEL),
        (ENGAGEMENT_MATERIAL_EXIT, EXIT_LABEL),
        (ENGAGEMENT_SPINDLE_OFF, _GATE_SPINDLE_OFF_LABEL_ID),
        (ENGAGEMENT_SPINDLE_STARTUP_POST, _GATE_SPINDLE_OFF_LABEL_ID),
    )
    for engagement_label, target_label in process_targets:
        mask = engagement == int(engagement_label)
        labels[mask] = int(target_label)
        confidence[mask] = engagement_confidence[mask]

    return labels, confidence


def build_legacy_multiclass_training_targets(
    tracks,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build the historical five-class target with one boundary class.

    The current annotation format stores engagement and stability separately.
    Entry/Exit windows may therefore also carry ``Stability Transition``. A
    generic flat compatibility view gives that stability label precedence and
    silently removes the intended fifth class. For this explicit comparison
    target, process boundaries take precedence and Entry plus Exit are merged
    into label 4.
    """

    labels, confidence = build_track_aware_training_targets(tracks)
    labels = np.asarray(labels, dtype=int).copy()
    labels[labels == EXIT_LABEL] = ENTRY_EXIT_LABEL
    return labels, confidence


def _apply_prediction_scope_gate(
    preds: np.ndarray,
    engaged_mask: Optional[np.ndarray],
    prediction_scope: object,
) -> np.ndarray:
    out = np.asarray(preds, dtype=int).copy()
    if normalize_target_mode(prediction_scope) != TARGET_MODE_STABILITY_ONLY:
        return out
    if engaged_mask is None:
        return out
    mask = np.asarray(engaged_mask, dtype=bool)
    if mask.size != out.size:
        return out
    out[~mask] = AIR_CUT_LABEL
    return out


def _apply_prediction_scope_probabilities(
    probs: np.ndarray,
    class_labels: np.ndarray,
    engaged_mask: Optional[np.ndarray],
    prediction_scope: object,
) -> Tuple[np.ndarray, np.ndarray]:
    probabilities = np.asarray(probs, dtype=float).copy()
    classes = np.asarray(class_labels, dtype=int).copy()
    if normalize_target_mode(prediction_scope) != TARGET_MODE_STABILITY_ONLY:
        return probabilities, classes
    if engaged_mask is None or probabilities.ndim != 2:
        return probabilities, classes
    mask = np.asarray(engaged_mask, dtype=bool)
    if mask.size != probabilities.shape[0]:
        return probabilities, classes

    air_matches = np.flatnonzero(classes == AIR_CUT_LABEL)
    if air_matches.size:
        air_idx = int(air_matches[0])
    else:
        air_idx = probabilities.shape[1]
        probabilities = np.column_stack(
            [probabilities, np.zeros(probabilities.shape[0], dtype=float)]
        )
        classes = np.append(classes, AIR_CUT_LABEL)

    off = ~mask
    if np.any(off):
        probabilities[off, :] = 1e-6
        probabilities[off, air_idx] = 1.0 - 1e-6
    probabilities[mask, air_idx] = 0.0
    row_sum = np.sum(probabilities, axis=1, keepdims=True)
    probabilities = probabilities / np.where(row_sum <= 1e-12, 1.0, row_sum)
    return probabilities, classes


def _filter_engaged_only_indices(
    y: np.ndarray,
    groups: np.ndarray,
) -> np.ndarray:
    """Keep all windows EXCEPT interior air-cut / spindle-off ones.

    A window labelled 3 (Air-Cut) or 5 (Spindle Off) is retained as a boundary
    example when at least one neighbour within the same annotation sequence
    carries a different label. This preserves the entry/exit transition shape
    for the RF while removing the bulk of trivially-classifiable non-engaged
    windows.
    """
    yy = np.asarray(y, dtype=int)
    if yy.size == 0:
        return np.zeros(0, dtype=int)

    if groups is None or len(groups) != yy.size:
        gg = np.zeros(yy.size, dtype=object)
    else:
        gg = np.asarray(groups)

    keep = np.ones(yy.size, dtype=bool)
    for i in range(yy.size):
        lbl = int(yy[i])
        if lbl not in _NON_ENGAGED_TRAINING_LABELS:
            continue
        group_self = gg[i]
        left_same_group = (i > 0) and (gg[i - 1] == group_self)
        right_same_group = (i < yy.size - 1) and (gg[i + 1] == group_self)
        left_lbl = int(yy[i - 1]) if left_same_group else lbl
        right_lbl = int(yy[i + 1]) if right_same_group else lbl
        at_boundary = (left_lbl != lbl) or (right_lbl != lbl)
        keep[i] = bool(at_boundary)
    return np.nonzero(keep)[0]


@dataclass(frozen=True)
class _TrainingAnnotationInput:
    """One selected label set plus its shared measurement document."""

    label_path: str
    payload: Dict[str, Any]
    selection: SelectedTrainingLabelSet


def _select_training_annotation_inputs(
    label_files: Sequence[str],
    *,
    labels_dir: str,
    file_eligibility: str,
    labeler_ids: Sequence[str] | None,
    limit_label_sets: int | None,
) -> tuple[
    list[_TrainingAnnotationInput],
    list[Dict[str, Any]],
    list[Dict[str, Any]],
]:
    """Expand aggregate JSON files into independent ML annotation inputs.

    A physical annotation JSON can contain multiple ``label_sets[]`` entries.
    Each eligible label set becomes its own training case while retaining the
    same measurement payload and source path. Consequently, downstream split
    grouping keeps all labelers of one measurement in the same partition.
    """

    selected_inputs: list[_TrainingAnnotationInput] = []
    skipped_records: list[Dict[str, Any]] = []
    excluded_records: list[Dict[str, Any]] = []
    normalized_limit = (
        int(limit_label_sets)
        if limit_label_sets is not None and int(limit_label_sets) > 0
        else None
    )
    for label_path in label_files:
        relative_label_path = os.path.relpath(
            label_path,
            labels_dir,
        ).replace("\\", "/")
        try:
            try:
                payload = read_data_exchange_json(
                    label_path
                ).as_annotation_data()
            except DataExchangeValidationError:
                # Incomplete legacy drafts remain visible in diagnostics.
                with open(label_path, "r", encoding="utf-8") as handle:
                    payload = json.load(handle)
        except Exception as exc:
            skipped_records.append(
                {
                    "label_file": relative_label_path,
                    "reason": f"label_json_unreadable: {exc}",
                }
            )
            continue
        if not isinstance(payload, dict):
            skipped_records.append(
                {
                    "label_file": relative_label_path,
                    "reason": "label_json_not_an_object",
                }
            )
            continue

        selections, exclusion_reason = select_training_label_sets(
            payload,
            file_eligibility=file_eligibility,
            labeler_ids=labeler_ids,
        )
        if not selections:
            excluded_records.append(
                {
                    "label_file": relative_label_path,
                    "reason": str(exclusion_reason or "not_selected"),
                }
            )
            continue
        for selection in selections:
            if (
                normalized_limit is not None
                and len(selected_inputs) >= normalized_limit
            ):
                break
            selected_inputs.append(
                _TrainingAnnotationInput(
                    label_path=label_path,
                    payload=payload,
                    selection=selection,
                )
            )
        if (
            normalized_limit is not None
            and len(selected_inputs) >= normalized_limit
        ):
            break
    return selected_inputs, skipped_records, excluded_records


def _training_sample_rate_resolution_map(
    values: Sequence[Mapping[str, Any]] | None,
) -> Dict[str, Dict[str, Any]]:
    """Validate and key user-confirmed sample rates for source loading."""

    result: Dict[str, Dict[str, Any]] = {}
    for raw in values or ():
        if not isinstance(raw, Mapping):
            raise ValueError("Training sample-rate resolutions must be mappings.")
        if not bool(raw.get("confirmed", False)):
            raise ValueError(
                "Training sample-rate resolutions require explicit confirmation."
            )
        machine_name = str(raw.get("machine_name") or "")
        resolution_slug = str(raw.get("machine_slug") or "")
        normalized_scope = normalize_machine_scope(resolution_slug)
        if (
            normalized_scope == "global"
            or machine_slug(machine_name)
            != normalized_scope.rsplit("/", 1)[-1]
        ):
            raise ValueError(
                "Training sample-rate machine metadata is inconsistent."
            )
        lookup_key = normalized_scope or "__unknown_machine__"
        if lookup_key in result:
            raise ValueError(
                "Only one training sample rate may be supplied per machine."
            )
        try:
            sample_rate = float(raw.get("sample_rate_hz"))
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "Training sample rates must be numeric."
            ) from exc
        if not np.isfinite(sample_rate) or sample_rate <= 0.0:
            raise ValueError(
                "Training sample rates must be finite and greater than zero."
            )
        result[lookup_key] = {
            **dict(raw),
            "sample_rate_hz": sample_rate,
        }
    return result


def _resolve_training_sample_rate(
    *,
    annotation: Mapping[str, Any],
    machine_name: str,
    source_filename: str,
    confirmed_resolutions: Mapping[str, Mapping[str, Any]],
    project_key: str = "",
    project_settings: Mapping[str, Any] | None = None,
) -> Tuple[Optional[float], Optional[str]]:
    """Resolve file config, annotation metadata, confirmation, then defaults."""

    measurement = annotation.get("measurement")
    measurement = measurement if isinstance(measurement, Mapping) else {}
    annotation_value = measurement.get("sample_rate_hz")
    if isinstance(annotation_value, Mapping):
        annotation_value = annotation_value.get("nominal")
    try:
        annotation_rate = float(annotation_value)
    except (TypeError, ValueError):
        annotation_rate = 0.0
    if not np.isfinite(annotation_rate) or annotation_rate <= 0.0:
        annotation_rate = 0.0

    default_rate: Optional[float] = annotation_rate or None
    default_source = "annotation_metadata"
    project_scope = project_machine_scope(project_key, machine_name)
    resolution = next(
        (
            confirmed_resolutions[key]
            for key in (
                project_scope,
                machine_slug(machine_name),
                "__unknown_machine__",
            )
            if key and key in confirmed_resolutions
        ),
        None,
    )
    if default_rate is None and resolution is not None:
        default_rate = float(resolution["sample_rate_hz"])
        default_source = str(
            resolution.get("source") or "training_confirmed_run_default"
        )
    value, source = get_sample_rate(
        machine_name,
        source_filename,
        default_rate=default_rate,
        default_source=default_source,
        return_source=True,
        **({"project_key": project_key} if project_key else {}),
        **(
            {"project_settings": project_settings}
            if project_settings
            else {}
        ),
    )
    try:
        sample_rate = float(value)
    except (TypeError, ValueError):
        return None, None
    if not np.isfinite(sample_rate) or sample_rate <= 0.0:
        return None, None
    return sample_rate, str(source) if source else None


def _publish_analysis_dataset_cache(
    *,
    labels_dir: str,
    data_dir: str,
    cfg: MLConfig,
    feature_names: Sequence[str],
    trained_label_ids: Sequence[int],
    limit_files: Optional[int],
    sample_rate_resolutions: Sequence[Mapping[str, Any]] | None,
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    label_sources: np.ndarray,
    review_statuses: np.ndarray,
) -> None:
    """Hand the freshly extracted windows to the analysis dataset cache.

    The analysis that normally follows a run rebuilds exactly these windows from
    exactly these label files -- the run snapshot holds one projected label set
    per file, so reading it without a labeler filter reproduces the training
    selection. Extracting them a second time therefore costs as much as the
    training extraction and produces the same arrays, which is the single
    largest avoidable cost of a run.

    """

    try:
        # Imported lazily: workbench_analysis builds on this module.
        from labeling_tool.ml.workbench_analysis import (
            analysis_dataset_cache_location,
            save_analysis_dataset_cache,
        )

        cache_path, metadata = analysis_dataset_cache_location(
            labels_dir=labels_dir,
            data_dir=data_dir,
            cfg=cfg,
            feature_names=list(feature_names),
            trained_label_ids=[int(value) for value in trained_label_ids],
            limit_files=limit_files,
            sample_rate_resolutions=sample_rate_resolutions,
        )
        if os.path.exists(cache_path):
            return
        save_analysis_dataset_cache(
            cache_path,
            np.asarray(X),
            np.asarray(y),
            np.asarray(groups),
            np.asarray(label_sources),
            np.asarray(review_statuses),
            {
                "label_files": int(len(set(np.asarray(groups).tolist()))),
                "matched_files": int(len(set(np.asarray(groups).tolist()))),
                "skipped_files": 0,
                "windows": int(np.asarray(X).shape[0]),
                "target_mode": str(cfg.target_mode),
                "trained_label_ids": [int(v) for v in trained_label_ids],
                "duration_seconds": 0.0,
                "source": "training_run",
            },
            metadata,
        )
        print(f"[ML] Analysis feature cache written: {cache_path}")
    except Exception as exc:
        # A missing cache only costs time, so a failure here must never fail a
        # run that has already produced a saved model.
        print(f"[ML] Analysis feature cache not written: {exc}")


def train_from_aas(
    labels_dir: str,
    data_dir: str,
    out_path: str,
    model_type: str = "rf_only",
    cfg: Optional[MLConfig] = None,
    val_ratio: float = 0.2,
    seed: int = 7,
    limit_files: Optional[int] = None,
    file_eligibility: str = FILE_ELIGIBILITY_ALL,
    labeler_ids: Sequence[str] | None = None,
    sample_rate_resolutions: Sequence[Mapping[str, Any]] | None = None,
    progress_callback: ProgressCallback | None = None,
) -> Dict:
    cfg = cfg or MLConfig()
    cfg.axis = normalize_axis_selection(cfg.axis)
    cfg.target_mode = normalize_target_mode(cfg.target_mode)
    if tuple(cfg.selected_feature_names or ()) != PRELABEL_FEATURE_NAMES:
        raise ValueError("Training requires the ordered 11-feature prelabeling schema.")
    normalized_file_eligibility = normalize_file_eligibility(
        file_eligibility
    )
    normalized_labeler_ids = normalize_training_labeler_ids(labeler_ids)
    confirmed_sample_rates = _training_sample_rate_resolution_map(
        sample_rate_resolutions
    )
    is_hierarchical = (
        cfg.target_mode == TARGET_MODE_HIERARCHICAL_2PLUS3
    )
    if is_hierarchical and model_type.lower() not in {
        "rf_only",
        "rf",
        "random_forest",
        "svm",
        "svc",
    }:
        raise RuntimeError(
            "Hierarchical 2+3 requires Random Forest or SVM training."
        )

    label_files = [
        os.path.join(labels_dir, f)
        for f in os.listdir(labels_dir)
        if _is_training_label_json_filename(f)
    ]
    label_files.sort()

    data_index = _build_data_index(data_dir)

    X_list: List[np.ndarray] = []
    y_list: List[int] = []
    # Architecture comparisons need one target definition that does not
    # change with the selected model architecture.  The flat compatibility
    # view gives stability labels precedence over process-boundary labels and
    # is therefore also the source view used by the hierarchical pipeline.
    # Keep it next to the architecture-specific training target so both the
    # data split and the final comparison use identical reference labels.
    architecture_reference_y_list: List[int] = []
    # ``group_list`` is the physical measurement identity used for the
    # leakage-safe split. ``annotation_group_list`` distinguishes selected
    # label sets on that measurement for all temporal operations.
    group_list: List[str] = []
    annotation_group_list: List[int] = []
    label_source_list: List[int] = []
    review_status_list: List[int] = []
    human_confidence_list: List[str] = []
    auto_confidence_list: List[float] = []
    window_center_time_list: List[float] = []
    window_start_list: List[int] = []
    window_end_list: List[int] = []
    source_to_label_path: Dict[str, str] = {}
    source_to_condition_group: Dict[str, str] = {}
    annotation_group_to_source_path: Dict[int, str] = {}
    annotation_group_to_label_path: Dict[int, str] = {}
    annotation_group_to_labeler_id: Dict[int, Optional[str]] = {}
    annotation_group_to_dataset_record: Dict[int, Dict] = {}
    dataset_records: List[Dict] = []
    skipped_records: List[Dict] = []
    selection_excluded_records: List[Dict] = []
    skipped = 0

    training_started_at = time.perf_counter()
    feature_extraction_seconds = 0.0
    feature_extraction_windows = 0
    represented_signal_seconds = 0.0
    total_label_files = len(label_files)
    _emit_progress(
        progress_callback,
        f"Training data: scanning {total_label_files} annotation JSON files ...",
    )
    (
        selected_inputs,
        input_skipped_records,
        input_excluded_records,
    ) = _select_training_annotation_inputs(
        label_files,
        labels_dir=labels_dir,
        file_eligibility=normalized_file_eligibility,
        labeler_ids=normalized_labeler_ids,
        limit_label_sets=limit_files,
    )
    skipped_records.extend(input_skipped_records)
    selection_excluded_records.extend(input_excluded_records)
    skipped += len(input_skipped_records)

    eligible_label_files = len(selected_inputs)
    total_training_annotations = len(selected_inputs)
    _emit_progress(
        progress_callback,
        "Training data: selected "
        f"{total_training_annotations} label sets from "
        f"{total_label_files} annotation JSON files.",
    )

    for file_index, training_input in enumerate(
        selected_inputs,
        start=1,
    ):
        annotation_group = int(file_index - 1)
        label_path = training_input.label_path
        data = training_input.payload
        selection = training_input.selection
        file_started_at = time.perf_counter()
        annotation_display = os.path.basename(label_path)
        if selection.labeler_id:
            annotation_display += f" [{selection.labeler_id}]"
        _emit_progress(
            progress_callback,
            f"Training data [{file_index}/{total_training_annotations}] "
            f"loading {annotation_display} ...",
        )
        labeler_kwargs = (
            {"labeler_id": selection.labeler_id}
            if selection.labeler_id
            else {}
        )

        machine, annotation_rpm, source_file = _extract_metadata_from_annotation(data)
        source_path = _find_source_file(label_path, data_index, source_file)
        if not source_path or not os.path.exists(source_path):
            skipped += 1
            skipped_records.append(
                {
                    "label_file": os.path.relpath(label_path, labels_dir).replace(
                        "\\",
                        "/",
                    ),
                    "reason": "source_file_missing",
                }
            )
            continue

        annotation_group_to_source_path[annotation_group] = source_path
        annotation_group_to_label_path[annotation_group] = label_path
        annotation_group_to_labeler_id[annotation_group] = (
            selection.labeler_id or None
        )

        meta = parse_metadata_from_filename(source_path, data_dir=data_dir)
        if not machine:
            machine = meta.get("machine", "")
        project_key = str(
            meta.get("project_key")
            or annotation_project_key(data)
            or ""
        )
        project_id = str(
            meta.get("project_id")
            or annotation_project_id(data)
            or ""
        )
        project_reference = project_id or project_key
        project_settings = meta.get("project_machine_settings")

        data_mat = load_data_safe(
            source_path,
            machine_name=machine,
            **(
                {"project_key": project_reference}
                if project_reference
                else {}
            ),
            project_settings=project_settings,
        )
        if data_mat is None:
            skipped += 1
            skipped_records.append(
                {
                    "label_file": os.path.relpath(label_path, labels_dir).replace(
                        "\\",
                        "/",
                    ),
                    "reason": "source_file_unreadable",
                }
            )
            continue

        signal = _select_axis_signal(data_mat, cfg.axis)
        axis_signal_x, axis_signal_y, axis_signal_z = _select_xyz_signals(data_mat)
        if signal is None or len(signal) < 10:
            skipped += 1
            skipped_records.append(
                {
                    "label_file": os.path.relpath(label_path, labels_dir).replace(
                        "\\",
                        "/",
                    ),
                    "reason": "signal_missing_or_too_short",
                }
            )
            continue

        fs, sample_rate_source = _resolve_training_sample_rate(
            annotation=data,
            machine_name=machine,
            source_filename=os.path.basename(source_path),
            confirmed_resolutions=confirmed_sample_rates,
            project_key=project_reference,
            project_settings=(
                project_settings
                if isinstance(project_settings, Mapping)
                else None
            ),
        )
        if fs is None or fs <= 0:
            skipped += 1
            skipped_records.append(
                {
                    "label_file": os.path.relpath(label_path, labels_dir).replace("\\", "/"),
                    "reason": "sample_rate_metadata_missing",
                }
            )
            continue
        if cfg.target_mode in {
            TARGET_MODE_LEGACY_MULTICLASS,
            TARGET_MODE_TRACK_AWARE_MULTICLASS,
        }:
            try:
                tracks = load_label_tracks_from_annotation_json(
                    label_path,
                    len(signal),
                    fs,
                    **labeler_kwargs,
                )
            except Exception as exc:
                skipped += 1
                skipped_records.append(
                    {
                        "label_file": os.path.relpath(label_path, labels_dir).replace(
                            "\\",
                            "/",
                        ),
                        "reason": f"track_labels_unreadable: {exc}",
                    }
                )
                continue
            if cfg.target_mode == TARGET_MODE_TRACK_AWARE_MULTICLASS:
                labels, confidence = build_track_aware_training_targets(
                    tracks
                )
            else:
                labels, confidence = (
                    build_legacy_multiclass_training_targets(tracks)
                )
            architecture_labels, architecture_confidence = (
                compose_legacy_labels_from_tracks(tracks)
            )
        else:
            labels, confidence = load_flat_labels_from_annotation_json(
                label_path,
                len(signal),
                fs,
                **labeler_kwargs,
            )
            architecture_labels = labels
            architecture_confidence = confidence
        if labels is None:
            skipped += 1
            skipped_records.append(
                {
                    "label_file": os.path.relpath(label_path, labels_dir).replace(
                        "\\",
                        "/",
                    ),
                    "reason": "labels_unreadable",
                }
            )
            continue
        # Entry/exit stability policy: when discarding, relabel entry/exit
        # windows to their process class so they leave the stability stage but
        # remain for engagement. Only the non-default "discard" path runs, so
        # default training is byte-for-byte unchanged. Track-aware keeps
        # Entry/Exit as their own output classes and is not affected.
        if (
            _normalize_entry_exit_stability(cfg) == "discard"
            and cfg.target_mode
            in {TARGET_MODE_HIERARCHICAL_2PLUS3, TARGET_MODE_STABILITY_ONLY}
        ):
            labels = _discard_entry_exit_from_stability(
                labels, label_path, len(signal), fs, labeler_kwargs
            )
            architecture_labels = labels
            architecture_confidence = confidence
        training_metadata = load_label_training_metadata_from_annotation_json(
            label_path,
            len(signal),
            fs,
            **labeler_kwargs,
        )

        source_basename = os.path.basename(source_path)
        # Build the encoder angle plan once and reuse it for both the RPM
        # estimate and the encoder feature context, instead of rebuilding it.
        encoder_plan = None
        encoder_rpm = None
        if has_usable_encoder_signal(
            data_mat,
            machine,
            project_settings=project_settings,
        ):
            try:
                encoder_plan = build_angle_batch_plan(
                    data_mat,
                    machine,
                    source_basename,
                    fs,
                    rpm=None,
                    number_of_revolutions_per_batch=4,
                    project_settings=project_settings,
                )
            except Exception:
                encoder_plan = None
            encoder_rpm = encoder_rpm_from_batch_plan(encoder_plan, fs)

        resolution = resolve_rpm_and_teeth(
            machine=machine,
            filename=source_basename,
            encoder_rpm=encoder_rpm,
            nominal_rpm=annotation_rpm,
            filename_rpm=meta.get("rpm"),
            filename_num_teeth=meta.get("num_teeth"),
            project_key=project_reference,
            project_settings=project_settings,
        )
        if not resolution.is_complete:
            skipped += 1
            skipped_records.append(
                {
                    "label_file": os.path.relpath(label_path, labels_dir).replace(
                        "\\",
                        "/",
                    ),
                    "reason": "required_measurement_metadata_missing",
                    "missing_fields": list(resolution.missing_fields()),
                    "rpm_source": resolution.rpm_source,
                    "num_teeth_source": resolution.num_teeth_source,
                }
            )
            continue
        rpm = resolution.rpm
        num_teeth = resolution.num_teeth

        win, step = compute_window_params(fs, rpm, cfg)
        n = len(signal)
        if axis_signal_x is not None:
            n = min(n, len(axis_signal_x))
        if axis_signal_y is not None:
            n = min(n, len(axis_signal_y))
        if axis_signal_z is not None:
            n = min(n, len(axis_signal_z))
        n = min(
            n,
            len(labels),
            len(confidence),
            len(architecture_labels),
            len(architecture_confidence),
        )

        signal = signal[:n]
        labels = labels[:n]
        confidence = confidence[:n]
        architecture_labels = architecture_labels[:n]
        architecture_confidence = architecture_confidence[:n]
        if axis_signal_x is not None:
            axis_signal_x = axis_signal_x[:n]
        if axis_signal_y is not None:
            axis_signal_y = axis_signal_y[:n]
        if axis_signal_z is not None:
            axis_signal_z = axis_signal_z[:n]

        windows_before_file = len(y_list)
        for i in range(0, n - win, step):
            seg = signal[i : i + win]
            seg_x = axis_signal_x[i : i + win] if axis_signal_x is not None else None
            seg_y = axis_signal_y[i : i + win] if axis_signal_y is not None else None
            seg_z = axis_signal_z[i : i + win] if axis_signal_z is not None else None
            feature_started_at = time.perf_counter()
            feats = extract_features(
                seg,
                fs,
                rpm,
                axis_segment_x=seg_x,
                axis_segment_y=seg_y,
                axis_segment_z=seg_z,
                num_teeth=num_teeth,
            )
            feature_extraction_seconds += (
                time.perf_counter() - feature_started_at
            )
            feature_extraction_windows += 1
            represented_signal_seconds += (
                float(step) / float(fs) if fs and fs > 0 else 0.0
            )
            if np.any(~np.isfinite(feats)):
                continue
            lbl = _majority_label(labels[i : i + win], confidence[i : i + win])
            architecture_reference_lbl = _majority_label(
                architecture_labels[i : i + win],
                architecture_confidence[i : i + win],
            )
            window_meta = _window_training_metadata(training_metadata, i, i + win)
            X_list.append(feats)
            y_list.append(int(lbl))
            architecture_reference_y_list.append(
                int(architecture_reference_lbl)
            )
            group_list.append(source_path)
            annotation_group_list.append(annotation_group)
            label_source_list.append(int(window_meta["label_source"]))
            review_status_list.append(int(window_meta["review_status"]))
            human_confidence_list.append(str(window_meta["human_confidence"]))
            auto_confidence_list.append(float(window_meta["auto_confidence"]))
            window_center_time_list.append(float((i + 0.5 * win) / fs))
            window_start_list.append(int(i))
            window_end_list.append(int(i + win))

        source_to_label_path[source_path] = label_path
        measurement = data.get("measurement") if isinstance(data, dict) else {}
        measurement = measurement if isinstance(measurement, dict) else {}
        source_relative = os.path.relpath(source_path, data_dir).replace("\\", "/")
        project_name = source_relative.split("/", 1)[0] if "/" in source_relative else ""
        nominal_condition_rpm = (
            annotation_rpm
            if annotation_rpm is not None
            else meta.get("rpm")
        )
        condition_group = _operating_condition_group(
            machine=str(machine or ""),
            nominal_rpm=nominal_condition_rpm,
            effective_rpm=rpm,
            axial_depth_mm=meta.get("ap"),
        )
        source_to_condition_group[str(source_path)] = condition_group
        dataset_record = {
            "label_file": os.path.relpath(label_path, labels_dir).replace(
                "\\",
                "/",
            ),
            "label_sha256": _sha256_file(label_path),
            "labeler_id": selection.labeler_id or None,
            "file_tags": list(selection.file_tags),
            "source_file": source_relative,
            "source_checksum_sha256": measurement.get(
                "source_checksum_sha256"
            ),
            "machine": str(machine or ""),
            "project": project_name,
            "project_key": project_key or None,
            "project_id": project_id or None,
            "project_machine_key": (
                project_machine_scope(project_reference, machine) or None
            ),
            "sample_rate_hz": float(fs),
            "sample_rate_source": sample_rate_source,
            "rpm": float(rpm),
            "rpm_source": resolution.rpm_source,
            "axial_depth_mm": meta.get("ap"),
            "operating_condition_group": condition_group,
            "num_teeth": int(num_teeth),
            "num_teeth_source": resolution.num_teeth_source,
            "windows": int(len(y_list) - windows_before_file),
        }
        dataset_records.append(dataset_record)
        annotation_group_to_dataset_record[annotation_group] = dataset_record

        # Window counts account for different file lengths when estimating runtime.
        elapsed = time.perf_counter() - training_started_at
        expected_windows = max(
            len(y_list),
            int(round(len(y_list) / file_index * total_training_annotations)),
        )
        remaining = estimate_remaining_seconds(
            machine,
            windows_done=len(y_list),
            expected_windows=expected_windows,
            extraction_seconds_so_far=elapsed,
            project_key=project_key or None,
        )
        _emit_progress(
            progress_callback,
            f"Training data [{file_index}/{total_training_annotations}] "
            f"{annotation_display} finished in "
            f"{time.perf_counter() - file_started_at:.1f}s; "
            f"{len(y_list)} windows total; "
            f"about {format_duration(remaining)} remaining.",
        )

    extraction_seconds = time.perf_counter() - training_started_at
    modelling_started_at = time.perf_counter()

    if not X_list:
        raise RuntimeError("No training data found (labels/data may not match).")
    _emit_progress(
        progress_callback,
        f"{len(y_list)} windows extracted in {format_duration(extraction_seconds)}; "
        "fitting and evaluating the classifiers now "
        f"(about {format_duration(estimate_remaining_seconds(machine, windows_done=len(y_list), expected_windows=len(y_list), extraction_seconds_so_far=extraction_seconds, extraction_finished=True, project_key=project_key or None))} remaining).",
    )

    # Build feature matrix
    X = np.vstack(X_list)
    y = np.array(y_list, dtype=int)
    feature_names = list(PRELABEL_FEATURE_NAMES)
    architecture_reference_y = np.asarray(
        architecture_reference_y_list[: X.shape[0]],
        dtype=int,
    )
    groups = np.array(group_list[: X.shape[0]])
    annotation_groups = np.asarray(
        annotation_group_list[: X.shape[0]],
        dtype=int,
    )
    condition_groups = np.asarray(
        [
            source_to_condition_group.get(
                str(source_path),
                f"unresolved|{source_path}",
            )
            for source_path in groups.tolist()
        ],
        dtype=str,
    )
    label_sources = np.asarray(label_source_list[: X.shape[0]], dtype=np.int16)
    review_status = np.asarray(review_status_list[: X.shape[0]], dtype=np.int8)
    human_confidence = np.asarray(human_confidence_list[: X.shape[0]], dtype="<U8")
    auto_confidence = np.asarray(auto_confidence_list[: X.shape[0]], dtype=float)
    window_center_times = np.asarray(
        window_center_time_list[: X.shape[0]],
        dtype=float,
    )
    window_starts = np.asarray(window_start_list[: X.shape[0]], dtype=int)
    window_ends = np.asarray(window_end_list[: X.shape[0]], dtype=int)

    target_filter_stats: Optional[Dict] = None
    if cfg.target_mode in {
        TARGET_MODE_STABILITY_ONLY,
        TARGET_MODE_TRACK_AWARE_MULTICLASS,
        TARGET_MODE_HIERARCHICAL_2PLUS3,
    }:
        keep_idx = _target_mode_keep_indices(y, cfg.target_mode)
        n_before = int(y.size)
        dropped_by_class: Dict[int, int] = {}
        dropped_mask = np.ones(n_before, dtype=bool)
        dropped_mask[keep_idx] = False
        if np.any(dropped_mask):
            unique, counts = np.unique(y[dropped_mask], return_counts=True)
            dropped_by_class = {
                int(label_id): int(count)
                for label_id, count in zip(unique.tolist(), counts.tolist())
            }
        X = X[keep_idx]
        y = y[keep_idx]
        architecture_reference_y = architecture_reference_y[keep_idx]
        groups = groups[keep_idx]
        annotation_groups = annotation_groups[keep_idx]
        condition_groups = condition_groups[keep_idx]
        label_sources = label_sources[keep_idx]
        review_status = review_status[keep_idx]
        human_confidence = human_confidence[keep_idx]
        auto_confidence = auto_confidence[keep_idx]
        window_center_times = window_center_times[keep_idx]
        window_starts = window_starts[keep_idx]
        window_ends = window_ends[keep_idx]
        target_filter_stats = {
            "target_mode": cfg.target_mode,
            "n_before": n_before,
            "n_after": int(y.size),
            "n_dropped": int(n_before - y.size),
            "dropped_by_class": dropped_by_class,
        }
        print(
            f"[ML] {cfg.target_mode} target filter: "
            f"{n_before} -> {int(y.size)} windows."
        )
        if y.size < 10 or np.unique(y).size < 2:
            raise RuntimeError(
                f"Too little {cfg.target_mode} training data remains. "
                "At least 10 windows from two target classes are required."
            )

    # Drop spindle-off (class 5) entirely from training, if requested.
    # Done before empirical-stats / engaged-only filter / split so that all
    # downstream steps see a schema without class 5.
    drop_spindle_off_stats: Optional[Dict] = None
    if bool(getattr(cfg, "drop_spindle_off_class", False)):
        keep_mask = y != _GATE_SPINDLE_OFF_LABEL_ID
        n_dropped = int(np.sum(~keep_mask))
        if n_dropped > 0:
            X = X[keep_mask]
            y = y[keep_mask]
            architecture_reference_y = architecture_reference_y[keep_mask]
            groups = groups[keep_mask]
            annotation_groups = annotation_groups[keep_mask]
            condition_groups = condition_groups[keep_mask]
            label_sources = label_sources[keep_mask]
            review_status = review_status[keep_mask]
            human_confidence = human_confidence[keep_mask]
            auto_confidence = auto_confidence[keep_mask]
            window_center_times = window_center_times[keep_mask]
            window_starts = window_starts[keep_mask]
            window_ends = window_ends[keep_mask]
            drop_spindle_off_stats = {
                "label_id": int(_GATE_SPINDLE_OFF_LABEL_ID),
                "n_dropped": n_dropped,
                "n_remaining": int(y.size),
            }
            print(
                "[ML] drop_spindle_off_class: "
                f"{n_dropped} spindle-off windows removed "
                f"(remaining: {int(y.size)})."
            )

    # Flat comparison: omit Entry/Exit when their stability is discarded.
    # The process-aware target builder has already given every boundary
    # window class 4 (or 6), irrespective of an overlapping Stable/Chatter
    # label. This makes the exclusion deterministic across labelers.
    flat_boundary_keep_idx = _flat_entry_exit_policy_keep_indices(y, cfg)
    if flat_boundary_keep_idx.size != y.size:
        n_before = int(y.size)
        X = X[flat_boundary_keep_idx]
        y = y[flat_boundary_keep_idx]
        architecture_reference_y = architecture_reference_y[
            flat_boundary_keep_idx
        ]
        groups = groups[flat_boundary_keep_idx]
        annotation_groups = annotation_groups[flat_boundary_keep_idx]
        condition_groups = condition_groups[flat_boundary_keep_idx]
        label_sources = label_sources[flat_boundary_keep_idx]
        review_status = review_status[flat_boundary_keep_idx]
        human_confidence = human_confidence[flat_boundary_keep_idx]
        auto_confidence = auto_confidence[flat_boundary_keep_idx]
        window_center_times = window_center_times[flat_boundary_keep_idx]
        window_starts = window_starts[flat_boundary_keep_idx]
        window_ends = window_ends[flat_boundary_keep_idx]
        print(
            "[ML] entry_exit_stability=discard for flat comparison: "
            f"{n_before - int(y.size)} Entry/Exit windows removed "
            f"(remaining: {int(y.size)})."
        )

    # Engagement-only filter (drops interior air-cut/spindle-off windows)
    engaged_only_stats: Optional[Dict] = None
    if bool(getattr(cfg, "train_engaged_only", False)):
        keep_idx = _filter_engaged_only_indices(y, annotation_groups)
        n_before = int(y.size)
        n_dropped = int(n_before - keep_idx.size)
        if keep_idx.size < 10:
            print(
                "[ML] train_engaged_only disabled: only "
                f"{keep_idx.size} windows remaining (too few for training)."
            )
        else:
            # Per-class drop counts for transparency.
            dropped_mask = np.ones(n_before, dtype=bool)
            dropped_mask[keep_idx] = False
            dropped_by_class: Dict[int, int] = {}
            if np.any(dropped_mask):
                unique, counts = np.unique(y[dropped_mask], return_counts=True)
                dropped_by_class = {int(k): int(v) for k, v in zip(unique.tolist(), counts.tolist())}
            X = X[keep_idx]
            y = y[keep_idx]
            architecture_reference_y = architecture_reference_y[keep_idx]
            groups = groups[keep_idx]
            annotation_groups = annotation_groups[keep_idx]
            condition_groups = condition_groups[keep_idx]
            label_sources = label_sources[keep_idx]
            review_status = review_status[keep_idx]
            human_confidence = human_confidence[keep_idx]
            auto_confidence = auto_confidence[keep_idx]
            window_center_times = window_center_times[keep_idx]
            window_starts = window_starts[keep_idx]
            window_ends = window_ends[keep_idx]
            engaged_only_stats = {
                "n_before": n_before,
                "n_after": int(y.size),
                "n_dropped": n_dropped,
                "dropped_by_class": dropped_by_class,
            }
            print(
                "[ML] train_engaged_only: "
                f"{n_before} -> {int(y.size)} windows "
                f"(removed: air-cut/spindle-off interior, {n_dropped} windows)."
            )

    # Transition-class policy: how the human "Stability Transition" label is
    # counted. Remap (stable/unstable) rewrites the label for every mode.
    # "discard" drops the windows for the flat stability targets; the
    # hierarchical model instead keeps them for its engagement stage and
    # excludes transition from the stability mask (see stability stage below).
    transition_target_mode = _normalize_transition_target(cfg)
    transition_policy_stats: Optional[Dict] = None
    if transition_target_mode in {"stable", "unstable"}:
        remap_to = (
            STABILITY_STABLE
            if transition_target_mode == "stable"
            else STABILITY_CHATTER
        )
        n_remapped = int(np.count_nonzero(y == STABILITY_TRANSITION))
        if n_remapped:
            y = np.where(y == STABILITY_TRANSITION, int(remap_to), y)
            transition_policy_stats = {
                "mode": transition_target_mode,
                "n_remapped": n_remapped,
                "remapped_to": int(remap_to),
            }
            print(
                f"[ML] transition_target={transition_target_mode}: "
                f"{n_remapped} transition windows relabelled to {int(remap_to)}."
            )
    elif (
        transition_target_mode == "discard"
        and cfg.target_mode != TARGET_MODE_HIERARCHICAL_2PLUS3
    ):
        keep_mask = y != STABILITY_TRANSITION
        n_dropped = int(np.count_nonzero(~keep_mask))
        if n_dropped:
            X = X[keep_mask]
            y = y[keep_mask]
            architecture_reference_y = architecture_reference_y[keep_mask]
            groups = groups[keep_mask]
            annotation_groups = annotation_groups[keep_mask]
            condition_groups = condition_groups[keep_mask]
            label_sources = label_sources[keep_mask]
            review_status = review_status[keep_mask]
            human_confidence = human_confidence[keep_mask]
            auto_confidence = auto_confidence[keep_mask]
            window_center_times = window_center_times[keep_mask]
            window_starts = window_starts[keep_mask]
            window_ends = window_ends[keep_mask]
            transition_policy_stats = {
                "mode": "discard",
                "n_dropped": n_dropped,
                "n_remaining": int(y.size),
            }
            print(
                f"[ML] transition_target=discard: {n_dropped} transition "
                f"windows removed (remaining: {int(y.size)})."
            )

    # Independent train/model-selection/calibration/test split
    use_condition_groups = str(cfg.split_mode) == "operating_condition"
    split_groups = condition_groups if use_condition_groups else groups
    pinned_test_groups, fixed_test_split_audit = _resolve_pinned_test_groups(
        getattr(cfg, "fixed_test_sources", None),
        sources=groups,
        split_groups=split_groups,
        use_condition_groups=use_condition_groups,
    )
    split_reference_y = apply_transition_policy_to_labels(
        architecture_reference_y,
        cfg,
    )
    split_indices = _split_train_selection_calibration_test_indices(
        split_reference_y,
        groups=split_groups,
        test_ratio=val_ratio,
        selection_ratio=float(getattr(cfg, "selection_ratio", 0.15)),
        calibration_ratio=float(getattr(cfg, "calibration_ratio", 0.10)),
        seed=seed,
        mode=cfg.split_mode,
        pinned_test_groups=pinned_test_groups,
    )
    if use_condition_groups:
        split_condition_sets = {
            name: set(condition_groups[indices].tolist())
            for name, indices in split_indices.items()
        }
        split_names = tuple(split_condition_sets)
        overlaps = {
            f"{left}:{right}": sorted(
                split_condition_sets[left] & split_condition_sets[right]
            )
            for left_index, left in enumerate(split_names)
            for right in split_names[left_index + 1 :]
            if split_condition_sets[left] & split_condition_sets[right]
        }
        if overlaps:
            raise RuntimeError(
                "Operating-condition split leakage detected: "
                + json.dumps(overlaps, sort_keys=True)
            )
    train_idx = split_indices["train"]
    selection_idx = split_indices["selection"]
    calibration_idx = split_indices["calibration"]
    test_idx = split_indices["test"]
    if train_idx.size == 0:
        raise RuntimeError("Training split is empty.")

    development_idx = np.concatenate([train_idx, selection_idx])
    seq_transition_empirical, seq_start_empirical = _estimate_empirical_sequence_stats(
        y[development_idx],
        annotation_groups[development_idx],
    )
    X_train, y_train = X[train_idx], y[train_idx]
    X_selection = X[selection_idx] if selection_idx.size else None
    y_selection = y[selection_idx] if selection_idx.size else None
    X_calibration = X[calibration_idx] if calibration_idx.size else None
    y_calibration = y[calibration_idx] if calibration_idx.size else None
    X_test = X[test_idx] if test_idx.size else None
    y_test = y[test_idx] if test_idx.size else None
    architecture_reference_y_test = (
        architecture_reference_y[test_idx] if test_idx.size else None
    )

    calibration_eval_mask = None
    if calibration_idx.size:
        calibration_eval_mask = _human_verified_mask(
            label_sources[calibration_idx],
            review_status[calibration_idx],
        )
        if not np.any(calibration_eval_mask):
            calibration_eval_mask = None

    annotation_weights_train = None
    annotation_weights_selection = None
    annotation_weight_meta = None
    if bool(getattr(cfg, "use_annotation_weight_policy", True)):
        policy = get_runtime_weight_policy()
        annotation_weights_train = compute_sample_weights(
            label_source=label_sources[train_idx],
            review_status=review_status[train_idx],
            human_confidence=human_confidence[train_idx],
            auto_confidence=auto_confidence[train_idx],
            policy=policy,
        )
        if selection_idx.size:
            annotation_weights_selection = compute_sample_weights(
                label_source=label_sources[selection_idx],
                review_status=review_status[selection_idx],
                human_confidence=human_confidence[selection_idx],
                auto_confidence=auto_confidence[selection_idx],
                policy=policy,
            )
        combined_annotation_weights = (
            np.concatenate(
                [
                    annotation_weights_train,
                    annotation_weights_selection,
                ]
            )
            if annotation_weights_selection is not None
            else annotation_weights_train
        )
        annotation_weight_meta = {
            "policy": policy.to_dict(),
            "sum": float(np.sum(combined_annotation_weights)),
            "mean": (
                float(np.mean(combined_annotation_weights))
                if combined_annotation_weights.size
                else 0.0
            ),
            "nonzero": int(np.sum(combined_annotation_weights > 0.0)),
        }

    mean = np.mean(X_train, axis=0)
    std = np.std(X_train, axis=0)
    if cfg.normalize:
        X_train = _normalize(X_train, mean, std)
        if X_selection is not None:
            X_selection = _normalize(X_selection, mean, std)
        if X_calibration is not None:
            X_calibration = _normalize(X_calibration, mean, std)
        if X_test is not None:
            X_test = _normalize(X_test, mean, std)

    # Build & train model
    model = None
    engagement_model = None
    stability_model = None
    model_type_norm = (model_type or "").lower()
    classifier_train_meta: Optional[Dict] = None
    if is_hierarchical:
        engagement_cfg = MLConfig.from_dict(cfg.to_dict())
        engagement_cfg.minority_labels = str(ENGAGEMENT_CUTTING)
        engagement_cfg.minority_boost = float(
            max(1.0, cfg.hierarchical_cutting_boost)
        )
        engagement_cfg.target_mode = TARGET_MODE_HIERARCHICAL_2PLUS3
        engagement_y_train = build_hierarchical_engagement_targets(y_train)
        engagement_y_selection = (
            build_hierarchical_engagement_targets(y_selection)
            if y_selection is not None
            else None
        )
        engagement_y_calibration = (
            build_hierarchical_engagement_targets(y_calibration)
            if y_calibration is not None
            else None
        )
        _emit_progress(
            progress_callback,
            "Training hierarchical engagement model (Air Cut vs Cutting) ...",
        )
        engagement_model, engagement_train_meta = _train_classifier_with_selection(
            model_type,
            X_train,
            engagement_y_train,
            X_selection,
            engagement_y_selection,
            (
                X_calibration[calibration_eval_mask]
                if X_calibration is not None
                and calibration_eval_mask is not None
                else X_calibration
            ),
            (
                engagement_y_calibration[calibration_eval_mask]
                if engagement_y_calibration is not None
                and calibration_eval_mask is not None
                else engagement_y_calibration
            ),
            cfg=engagement_cfg,
            seed=seed,
            annotation_weights=annotation_weights_train,
            annotation_weights_selection=annotation_weights_selection,
            progress_callback=progress_callback,
        )

        stability_cfg = MLConfig.from_dict(cfg.to_dict())
        stability_cfg.target_mode = TARGET_MODE_STABILITY_ONLY
        # Honour the user's minority-class selection (inherited via cfg) instead
        # of always boosting Transition. Restrict it to the classes this stage
        # actually sees (Chatter/Stable/Transition); other ids are ignored by
        # the sample weighting anyway. minority_boost is inherited from cfg.
        stability_class_ids = list(_stability_class_ids_for_policy(cfg))
        stability_cfg.minority_labels = ",".join(
            str(lbl)
            for lbl in _parse_label_list(cfg.minority_labels)
            if lbl in stability_class_ids
        )
        train_stability_mask = np.isin(
            y_train,
            stability_class_ids,
        )
        selection_stability_mask = (
            np.isin(y_selection, stability_class_ids)
            if y_selection is not None
            else None
        )
        calibration_stability_mask = (
            np.isin(y_calibration, stability_class_ids)
            if y_calibration is not None
            else None
        )
        if np.unique(y_train[train_stability_mask]).size < 2:
            raise RuntimeError(
                "Hierarchical stability training requires at least two "
                "of Chatter, Stable, and Transition in the training split."
            )
        stability_calibration_mask = calibration_stability_mask
        if (
            stability_calibration_mask is not None
            and calibration_eval_mask is not None
        ):
            stability_calibration_mask = (
                stability_calibration_mask & calibration_eval_mask
            )
        _emit_progress(
            progress_callback,
            "Training hierarchical stability model "
            "(Chatter vs Stable vs Transition) ...",
        )
        stability_model, stability_train_meta = _train_classifier_with_selection(
            model_type,
            X_train[train_stability_mask],
            y_train[train_stability_mask],
            (
                X_selection[selection_stability_mask]
                if X_selection is not None
                and selection_stability_mask is not None
                and np.any(selection_stability_mask)
                else None
            ),
            (
                y_selection[selection_stability_mask]
                if y_selection is not None
                and selection_stability_mask is not None
                and np.any(selection_stability_mask)
                else None
            ),
            (
                X_calibration[stability_calibration_mask]
                if X_calibration is not None
                and stability_calibration_mask is not None
                and np.any(stability_calibration_mask)
                else None
            ),
            (
                y_calibration[stability_calibration_mask]
                if y_calibration is not None
                and stability_calibration_mask is not None
                and np.any(stability_calibration_mask)
                else None
            ),
            cfg=stability_cfg,
            seed=seed + 1000,
            annotation_weights=(
                annotation_weights_train[train_stability_mask]
                if annotation_weights_train is not None
                else None
            ),
            annotation_weights_selection=(
                annotation_weights_selection[selection_stability_mask]
                if annotation_weights_selection is not None
                and selection_stability_mask is not None
                else None
            ),
            progress_callback=progress_callback,
        )
        model = stability_model
        classifier_train_meta = {
            "strategy": "hierarchical_2plus3",
            "algorithm": model_type_norm,
            "engagement": engagement_train_meta,
            "stability": stability_train_meta,
        }
    elif model_type_norm == "centroid":
        model = CentroidClassifier()
    elif model_type_norm in ("rf_only", "rf", "random_forest"):
        _emit_progress(progress_callback, "Training Random Forest candidates ...")
        model, classifier_train_meta = _train_classifier_with_selection(
            model_type,
            X_train,
            y_train,
            X_selection,
            y_selection,
            (
                X_calibration[calibration_eval_mask]
                if X_calibration is not None and calibration_eval_mask is not None
                else X_calibration
            ),
            (
                y_calibration[calibration_eval_mask]
                if y_calibration is not None and calibration_eval_mask is not None
                else y_calibration
            ),
            cfg=cfg,
            seed=seed,
            annotation_weights=annotation_weights_train,
            annotation_weights_selection=annotation_weights_selection,
            progress_callback=progress_callback,
        )
    elif model_type_norm in ("svm", "svc"):
        _emit_progress(progress_callback, "Training SVM candidates ...")
        model, classifier_train_meta = _train_classifier_with_selection(
            model_type,
            X_train,
            y_train,
            X_selection,
            y_selection,
            (
                X_calibration[calibration_eval_mask]
                if X_calibration is not None and calibration_eval_mask is not None
                else X_calibration
            ),
            (
                y_calibration[calibration_eval_mask]
                if y_calibration is not None and calibration_eval_mask is not None
                else y_calibration
            ),
            cfg=cfg,
            seed=seed,
            annotation_weights=annotation_weights_train,
            annotation_weights_selection=annotation_weights_selection,
            progress_callback=progress_callback,
        )
    else:
        model = _try_build_sklearn_model(model_type, cfg)
        if model is None:
            raise RuntimeError(f"Unknown or unavailable model type: {model_type}")

    if (
        not is_hierarchical
        and model_type_norm
        not in ("rf_only", "rf", "random_forest", "svm", "svc")
    ):
        X_development = (
            np.vstack([X_train, X_selection])
            if X_selection is not None
            else X_train
        )
        y_development = (
            np.concatenate([y_train, y_selection])
            if y_selection is not None
            else y_train
        )
        model.fit(X_development, y_development)

    y_development = y[development_idx]
    default_label = (
        AIR_CUT_LABEL
        if is_hierarchical
        else int(np.bincount(y_development).argmax())
    )

    # Bundle
    feature_schema_hash = _feature_schema_hash(feature_names)
    bundle = {
        "version": 5 if is_hierarchical else 3,
        "model_type": model_type,
        "model": model,
        "feature_names": feature_names,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "feature_schema_hash": feature_schema_hash,
        "config": cfg.to_dict(),
        "windowing_contract": _windowing_contract(cfg),
        "normalize": bool(cfg.normalize),
        "mean": mean,
        "std": std,
        "default_label": default_label,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "label_names": {
            int(label_id): _label_names_for_target_mode(cfg.target_mode)[
                int(label_id)
            ]
            for label_id in sorted(set(int(value) for value in y_development.tolist()))
        },
        "prediction_scope": cfg.target_mode,
        "trained_label_ids": sorted(
            set(int(value) for value in y_development.tolist())
        ),
        "validation_split": {
            "val_ratio": float(val_ratio),
            "test_ratio": float(val_ratio),
            "selection_ratio": float(getattr(cfg, "selection_ratio", 0.15)),
            "calibration_ratio": float(getattr(cfg, "calibration_ratio", 0.10)),
            "seed": int(seed),
            "mode": str(cfg.split_mode),
            "stratification_target": "flat_compatibility_labels",
            "limit_files": int(limit_files) if limit_files is not None else None,
        },
        "dataset": {
            "dataset_hash_sha256": _dataset_manifest_hash(dataset_records),
            "label_files_seen": int(len(label_files)),
            "selection_eligible_files": int(eligible_label_files),
            "selected_label_sets": int(eligible_label_files),
            "selection_excluded_files": int(
                len(selection_excluded_records)
            ),
            "matched_files": int(len(dataset_records)),
            "unique_measurements": int(
                len(
                    {
                        str(record.get("source_file") or "")
                        for record in dataset_records
                        if str(record.get("source_file") or "")
                    }
                )
            ),
            "skipped_files": int(len(skipped_records)),
            "selection_policy": {
                "file_eligibility": normalized_file_eligibility,
                "labeler_ids": list(normalized_labeler_ids),
                "labeler_scope": (
                    "selected" if normalized_labeler_ids else "all"
                ),
            },
            "sample_rate_resolutions": [
                dict(value)
                for _key, value in sorted(
                    confirmed_sample_rates.items()
                )
            ],
            "machines": sorted(
                set(str(record.get("machine") or "") for record in dataset_records)
            ),
            "projects": sorted(
                set(str(record.get("project") or "") for record in dataset_records)
            ),
            "records": dataset_records,
            "selection_excluded_records": selection_excluded_records,
            "skipped_records": skipped_records,
        },
        "split_manifest": {
            # Present only when the run pinned its test split. It belongs inside
            # the manifest because that is what the artifact writers publish to
            # run.json; two label sets are only comparable when both runs report
            # the same entry here.
            **(
                {"fixed_test_split": fixed_test_split_audit}
                if fixed_test_split_audit
                else {}
            ),
            **{
                name: _split_manifest_entry(
                    indices,
                    y=y,
                    groups=groups,
                    labels_dir=labels_dir,
                    data_dir=data_dir,
                    source_to_label_path=source_to_label_path,
                    condition_groups=condition_groups,
                )
                for name, indices in split_indices.items()
            },
        },
        "class_distribution": {
            "all": _class_distribution(y),
            **{
                name: _class_distribution(y[indices])
                for name, indices in split_indices.items()
            },
        },
    }
    if is_hierarchical:
        bundle["engagement_model"] = engagement_model
        bundle["stability_model"] = stability_model
        bundle["hierarchical_components"] = {
            "engagement": {
                "label_names": {
                    ENGAGEMENT_AIR_CUT: "Air Cut",
                    ENGAGEMENT_CUTTING: "Cutting",
                },
                "trained_label_ids": [
                    ENGAGEMENT_AIR_CUT,
                    ENGAGEMENT_CUTTING,
                ],
                "cutting_source_label_ids": sorted(
                    int(value)
                    for value in HIERARCHICAL_SOURCE_LABEL_IDS
                    if int(value) != AIR_CUT_LABEL
                ),
            },
            "stability": {
                "label_names": {
                    0: LABEL_NAMES[0],
                    1: LABEL_NAMES[1],
                    2: LABEL_NAMES[2],
                },
                "trained_label_ids": [0, 1, 2],
            },
        }
    if seq_transition_empirical is not None:
        bundle["transition_matrix_empirical"] = seq_transition_empirical.tolist()
        bundle["transition_label_ids"] = list(ALL_LABEL_IDS)
    if seq_start_empirical is not None:
        bundle["start_probability_empirical"] = seq_start_empirical.tolist()
    if classifier_train_meta is not None:
        bundle["classifier_training"] = classifier_train_meta
        if model_type_norm in {"rf_only", "rf", "random_forest"}:
            # Preserve the existing key for older consumers.
            bundle["rf_training"] = classifier_train_meta
        best_params = classifier_train_meta.get("best_params")
        if best_params:
            print(f"[ML] Classifier best params: {best_params}")
    if annotation_weight_meta is not None:
        bundle["annotation_weighting"] = annotation_weight_meta
    if engaged_only_stats is not None:
        bundle["engaged_only_training"] = engaged_only_stats
    if target_filter_stats is not None:
        bundle["target_filter"] = target_filter_stats

    # Independent test evaluation
    metrics = None
    if (
        is_hierarchical
        and X_test is not None
        and y_test is not None
        and len(y_test) > 0
    ):
        _emit_progress(
            progress_callback,
            "Evaluating hierarchical independent test split ...",
        )
        engagement_raw, engagement_probs, engagement_classes = (
            _predict_with_probabilities(
                engagement_model,
                X_test,
                default_label=ENGAGEMENT_AIR_CUT,
            )
        )
        stability_raw, stability_probs, stability_classes = (
            _predict_with_probabilities(
                stability_model,
                X_test,
                default_label=STABILITY_TRANSITION,
            )
        )
        engagement_decoded = np.zeros_like(engagement_raw)
        stability_decoded = np.zeros_like(stability_raw)
        combined_decoded = np.zeros_like(stability_raw)
        combined_probs = np.zeros((len(y_test), 4), dtype=float)
        combined_classes = np.asarray(
            [0, 1, 2, AIR_CUT_LABEL],
            dtype=int,
        )
        test_measurement_groups = groups[test_idx]
        test_annotation_groups = annotation_groups[test_idx]
        test_condition_groups = condition_groups[test_idx]
        for annotation_group in sorted(set(test_annotation_groups.tolist())):
            local_indices = np.flatnonzero(
                test_annotation_groups == annotation_group
            )
            local_step_duration_ms = _prediction_step_duration_ms(
                window_center_times[test_idx][local_indices]
            )
            (
                local_combined,
                local_combined_probs,
                _local_combined_classes,
                local_engagement,
            ) = decode_hierarchical_predictions(
                engagement_predictions=engagement_raw[local_indices],
                engagement_probabilities=engagement_probs[local_indices],
                engagement_classes=engagement_classes,
                stability_predictions=stability_raw[local_indices],
                stability_probabilities=stability_probs[local_indices],
                stability_classes=stability_classes,
                bundle=bundle,
                cfg=cfg,
                step_duration_ms=local_step_duration_ms,
            )
            local_stability_cfg = MLConfig.from_dict(cfg.to_dict())
            local_stability_cfg.target_mode = TARGET_MODE_STABILITY_ONLY
            local_stability = _decode_prediction_sequence(
                raw_preds=stability_raw[local_indices],
                probs=stability_probs[local_indices],
                class_labels=stability_classes,
                bundle=bundle,
                cfg=local_stability_cfg,
                step_duration_ms=local_step_duration_ms,
            )
            engagement_decoded[local_indices] = local_engagement
            stability_decoded[local_indices] = local_stability
            combined_decoded[local_indices] = local_combined
            combined_probs[local_indices] = local_combined_probs

        engagement_truth = build_hierarchical_engagement_targets(y_test)
        combined_truth = hierarchical_evaluation_truth(y_test, cfg)
        combined_raw = compose_hierarchical_predictions(
            engagement_raw,
            stability_raw,
        )
        stability_eval_label_ids = _policy_stability_label_ids(cfg)
        combined_eval_label_ids = stability_eval_label_ids + [AIR_CUT_LABEL]
        stability_truth_mask = np.isin(
            y_test,
            stability_eval_label_ids,
        )
        engagement_raw_metrics = _compute_metrics(
            engagement_truth,
            engagement_raw,
            label_ids=[ENGAGEMENT_AIR_CUT, ENGAGEMENT_CUTTING],
            label_names={
                ENGAGEMENT_AIR_CUT: "Air Cut",
                ENGAGEMENT_CUTTING: "Cutting",
            },
        )
        engagement_metrics = _compute_metrics(
            engagement_truth,
            engagement_decoded,
            label_ids=[ENGAGEMENT_AIR_CUT, ENGAGEMENT_CUTTING],
            label_names={
                ENGAGEMENT_AIR_CUT: "Air Cut",
                ENGAGEMENT_CUTTING: "Cutting",
            },
        )
        stability_raw_metrics = _compute_metrics(
            y_test[stability_truth_mask],
            stability_raw[stability_truth_mask],
            label_ids=stability_eval_label_ids,
        )
        stability_metrics = _compute_metrics(
            y_test[stability_truth_mask],
            stability_decoded[stability_truth_mask],
            label_ids=stability_eval_label_ids,
        )
        combined_raw_metrics = _compute_metrics(
            combined_truth,
            combined_raw,
            label_ids=combined_eval_label_ids,
        )
        combined_metrics = _compute_metrics(
            combined_truth,
            combined_decoded,
            label_ids=combined_eval_label_ids,
        )
        test_verified_mask = _human_verified_mask(
            label_sources[test_idx],
            review_status[test_idx],
        )
        verified_metrics = None
        verified_architecture_comparison_metrics = None
        if np.any(test_verified_mask):
            verified_metrics = _compute_metrics(
                combined_truth[test_verified_mask],
                combined_decoded[test_verified_mask],
                label_ids=combined_eval_label_ids,
            )
            verified_metrics["human_verified_only"] = True
            verified_architecture_comparison_metrics = (
                _architecture_comparison_metrics(
                    architecture_reference_y_test[test_verified_mask],
                    combined_decoded[test_verified_mask],
                    cfg,
                )
            )
        architecture_comparison_metrics = _architecture_comparison_metrics(
            architecture_reference_y_test,
            combined_decoded,
            cfg,
        )
        metrics = verified_metrics or combined_metrics
        metrics["human_verified_only"] = bool(verified_metrics is not None)

        file_metrics = []
        for annotation_group in sorted(set(test_annotation_groups.tolist())):
            local_indices = np.flatnonzero(
                test_annotation_groups == annotation_group
            )
            source_path = annotation_group_to_source_path[int(annotation_group)]
            source_relative = os.path.relpath(
                source_path,
                data_dir,
            ).replace("\\", "/")
            dataset_record = annotation_group_to_dataset_record.get(
                int(annotation_group),
                {},
            )
            file_metrics.append(
                {
                    "source_file": source_relative,
                    "label_file": str(dataset_record.get("label_file") or ""),
                    "labeler_id": dataset_record.get("labeler_id"),
                    "machine": str(dataset_record.get("machine") or ""),
                    "project": str(dataset_record.get("project") or ""),
                    "windows": int(local_indices.size),
                    "class_counts": _class_distribution(
                        combined_truth[local_indices]
                    ),
                    "metrics": _compute_metrics(
                        combined_truth[local_indices],
                        combined_decoded[local_indices],
                        label_ids=combined_eval_label_ids,
                    ),
                    "engagement_metrics": _compute_metrics(
                        engagement_truth[local_indices],
                        engagement_decoded[local_indices],
                        label_ids=[
                            ENGAGEMENT_AIR_CUT,
                            ENGAGEMENT_CUTTING,
                        ],
                        label_names={
                            ENGAGEMENT_AIR_CUT: "Air Cut",
                            ENGAGEMENT_CUTTING: "Cutting",
                        },
                    ),
                }
            )
        condition_metrics = []
        for condition_group in sorted(
            {
                str(record.get("operating_condition_group") or "")
                for record in dataset_records
                if str(record.get("operating_condition_group") or "")
            }
        ):
            condition_mask = test_condition_groups == condition_group
            if not np.any(condition_mask):
                continue
            condition_metrics.append(
                {
                    "operating_condition_group": condition_group,
                    "files": int(
                        len(
                            set(
                                test_measurement_groups[
                                    condition_mask
                                ].tolist()
                            )
                        )
                    ),
                    "label_sets": int(
                        len(
                            set(
                                test_annotation_groups[
                                    condition_mask
                                ].tolist()
                            )
                        )
                    ),
                    "windows": int(np.count_nonzero(condition_mask)),
                    "metrics": _compute_metrics(
                        combined_truth[condition_mask],
                        combined_decoded[condition_mask],
                        label_ids=combined_eval_label_ids,
                    ),
                }
            )

        _emit_progress(
            progress_callback,
            "Evaluating hierarchical painted sample labels and boundaries ...",
        )
        sample_pipeline_evaluation = _evaluate_sample_pipeline_on_test_files(
            decoded_window_predictions=combined_decoded,
            test_indices=test_idx,
            annotation_groups=annotation_groups,
            window_starts=window_starts,
            window_ends=window_ends,
            annotation_group_to_source_path=annotation_group_to_source_path,
            annotation_group_to_label_path=annotation_group_to_label_path,
            annotation_group_to_labeler_id=annotation_group_to_labeler_id,
            data_dir=data_dir,
            cfg=cfg,
            label_ids=combined_eval_label_ids,
            annotation_group_to_dataset_record=(
                annotation_group_to_dataset_record
            ),
        )
        bundle["test_evaluation"] = {
            "independent_test": True,
            "total_test_windows": int(len(y_test)),
            "scored_windows": int(combined_metrics["scored_windows"]),
            "evaluation_scope": (
                "operational_four_class_with_air_cut; "
                "stability_three_class reported separately"
            ),
            "pipeline_stage": "hierarchical_end_to_end_sample_pipeline",
            "raw_window_metrics": combined_raw_metrics,
            "decoded_window_metrics": combined_metrics,
            "human_verified_decoded_window_metrics": verified_metrics,
            "architecture_comparison_metrics": (
                architecture_comparison_metrics
            ),
            "human_verified_architecture_comparison_metrics": (
                verified_architecture_comparison_metrics
            ),
            "operational_track_metrics": {
                "engagement": engagement_metrics,
                "stability_on_cutting": stability_metrics,
            },
            "human_verified_operational_track_metrics": None,
            "probability_calibration": _probability_calibration_metrics(
                combined_truth,
                combined_probs,
                combined_classes,
                label_ids=combined_eval_label_ids,
            ),
            "segment_and_boundary_metrics": _segment_and_boundary_metrics(
                combined_truth,
                combined_decoded,
                test_annotation_groups,
                window_center_times[test_idx],
                label_ids=combined_eval_label_ids,
            ),
            "sample_pipeline_evaluation": sample_pipeline_evaluation,
            "per_file": file_metrics,
            "per_machine": [],
            "per_project": [],
            "per_operating_condition": condition_metrics,
            "hierarchical_components": {
                "engagement": {
                    "raw_window_metrics": engagement_raw_metrics,
                    "decoded_window_metrics": engagement_metrics,
                    "probability_calibration": (
                        _probability_calibration_metrics(
                            engagement_truth,
                            engagement_probs,
                            engagement_classes,
                            label_ids=[
                                ENGAGEMENT_AIR_CUT,
                                ENGAGEMENT_CUTTING,
                            ],
                        )
                    ),
                },
                "stability": {
                    "raw_window_metrics": stability_raw_metrics,
                    "decoded_window_metrics": stability_metrics,
                    "probability_calibration": (
                        _probability_calibration_metrics(
                            y_test[stability_truth_mask],
                            stability_probs[stability_truth_mask],
                            stability_classes,
                            label_ids=stability_eval_label_ids,
                        )
                    ),
                },
            },
        }
        _print_metrics(metrics)
        bundle["validation_metrics"] = metrics
        bundle["test_metrics"] = metrics

    if (
        not is_hierarchical
        and X_test is not None
        and y_test is not None
        and len(y_test) > 0
    ):
        _emit_progress(progress_callback, "Evaluating independent test split ...")
        raw_preds, test_probs, test_classes = _predict_with_probabilities(
            model,
            X_test,
            default_label=default_label,
        )
        decoded_preds = np.asarray(raw_preds, dtype=int).copy()
        test_measurement_groups = groups[test_idx]
        test_annotation_groups = annotation_groups[test_idx]
        for annotation_group in sorted(set(test_annotation_groups.tolist())):
            local_indices = np.flatnonzero(
                test_annotation_groups == annotation_group
            )
            decoded_preds[local_indices] = _decode_prediction_sequence(
                raw_preds=raw_preds[local_indices],
                probs=test_probs[local_indices],
                class_labels=test_classes,
                bundle=bundle,
                cfg=cfg,
                step_duration_ms=_prediction_step_duration_ms(
                    window_center_times[test_idx][local_indices]
                ),
            )

        label_ids = sorted(
            set(
                int(value)
                for value in np.concatenate(
                    [y_development, y_test, decoded_preds]
                ).tolist()
            )
        )
        raw_metrics = _compute_metrics(
            y_test,
            raw_preds,
            label_ids=label_ids,
            label_names=bundle["label_names"],
        )
        decoded_metrics = _compute_metrics(
            y_test,
            decoded_preds,
            label_ids=label_ids,
            label_names=bundle["label_names"],
        )
        test_verified_mask = _human_verified_mask(
            label_sources[test_idx],
            review_status[test_idx],
        )
        verified_metrics = None
        verified_architecture_comparison_metrics = None
        if np.any(test_verified_mask):
            verified_metrics = _compute_metrics(
                y_test[test_verified_mask],
                decoded_preds[test_verified_mask],
                label_ids=label_ids,
                label_names=bundle["label_names"],
            )
            verified_metrics["human_verified_only"] = True
            verified_architecture_comparison_metrics = (
                _architecture_comparison_metrics(
                    architecture_reference_y_test[test_verified_mask],
                    decoded_preds[test_verified_mask],
                    cfg,
                )
            )
        architecture_comparison_metrics = _architecture_comparison_metrics(
            architecture_reference_y_test,
            decoded_preds,
            cfg,
        )
        metrics = verified_metrics or decoded_metrics
        metrics["human_verified_only"] = bool(verified_metrics is not None)

        operational = None
        operational_verified = None
        if cfg.target_mode == TARGET_MODE_TRACK_AWARE_MULTICLASS:
            operational = _track_aware_operational_metrics(
                y_test,
                decoded_preds,
            )
            if np.any(test_verified_mask):
                operational_verified = _track_aware_operational_metrics(
                    y_test[test_verified_mask],
                    decoded_preds[test_verified_mask],
                )

        segment_boundary_metrics = _segment_and_boundary_metrics(
            y_test,
            decoded_preds,
            test_annotation_groups,
            window_center_times[test_idx],
            label_ids=label_ids,
        )
        _emit_progress(
            progress_callback,
            "Evaluating painted sample labels and boundary snapping ...",
        )
        sample_pipeline_evaluation = _evaluate_sample_pipeline_on_test_files(
            decoded_window_predictions=decoded_preds,
            test_indices=test_idx,
            annotation_groups=annotation_groups,
            window_starts=window_starts,
            window_ends=window_ends,
            annotation_group_to_source_path=annotation_group_to_source_path,
            annotation_group_to_label_path=annotation_group_to_label_path,
            annotation_group_to_labeler_id=annotation_group_to_labeler_id,
            data_dir=data_dir,
            cfg=cfg,
            label_ids=label_ids,
            annotation_group_to_dataset_record=(
                annotation_group_to_dataset_record
            ),
        )
        file_metrics = []
        for annotation_group in sorted(set(test_annotation_groups.tolist())):
            local_indices = np.flatnonzero(
                test_annotation_groups == annotation_group
            )
            group_metrics = _compute_metrics(
                y_test[local_indices],
                decoded_preds[local_indices],
                label_ids=label_ids,
                label_names=bundle["label_names"],
            )
            source_path = annotation_group_to_source_path[int(annotation_group)]
            source_relative = os.path.relpath(source_path, data_dir).replace(
                "\\",
                "/",
            )
            dataset_record = annotation_group_to_dataset_record.get(
                int(annotation_group),
                {},
            )
            file_metrics.append(
                {
                    "source_file": source_relative,
                    "label_file": str(dataset_record.get("label_file") or ""),
                    "labeler_id": dataset_record.get("labeler_id"),
                    "machine": str(dataset_record.get("machine") or ""),
                    "project": str(dataset_record.get("project") or ""),
                    "windows": int(local_indices.size),
                    "class_counts": _class_distribution(y_test[local_indices]),
                    "metrics": group_metrics,
                }
            )

        grouped_test_metrics = {}
        for grouping_key in (
            "machine",
            "project",
            "operating_condition_group",
        ):
            grouping_rows = []
            grouping_values = sorted(
                {
                    str(record.get(grouping_key) or "")
                    for record in dataset_records
                    if str(record.get(grouping_key) or "")
                }
            )
            for grouping_value in grouping_values:
                grouping_mask = np.asarray(
                    [
                        str(
                            annotation_group_to_dataset_record.get(
                                int(annotation_group),
                                {},
                            ).get(grouping_key)
                            or ""
                        )
                        == grouping_value
                        for annotation_group in test_annotation_groups.tolist()
                    ],
                    dtype=bool,
                )
                if not np.any(grouping_mask):
                    continue
                grouping_rows.append(
                    {
                        grouping_key: grouping_value,
                        "files": int(
                            len(
                                set(
                                    test_measurement_groups[
                                        grouping_mask
                                    ].tolist()
                                )
                            )
                        ),
                        "label_sets": int(
                            len(
                                set(
                                    test_annotation_groups[
                                        grouping_mask
                                    ].tolist()
                                )
                            )
                        ),
                        "windows": int(np.count_nonzero(grouping_mask)),
                        "metrics": _compute_metrics(
                            y_test[grouping_mask],
                            decoded_preds[grouping_mask],
                            label_ids=label_ids,
                            label_names=bundle["label_names"],
                        ),
                        "operational_track_metrics": (
                            _track_aware_operational_metrics(
                                y_test[grouping_mask],
                                decoded_preds[grouping_mask],
                            )
                            if cfg.target_mode
                            == TARGET_MODE_TRACK_AWARE_MULTICLASS
                            else None
                        ),
                    }
                )
            grouped_test_metrics[grouping_key] = grouping_rows

        bundle["test_evaluation"] = {
            "independent_test": True,
            "total_test_windows": int(len(y_test)),
            "scored_windows": int(decoded_metrics["scored_windows"]),
            "evaluation_scope": str(decoded_metrics["evaluation_scope"]),
            "pipeline_stage": (
                "window_sequence_after_viterbi_before_sample_boundary_snap"
            ),
            "raw_window_metrics": raw_metrics,
            "decoded_window_metrics": decoded_metrics,
            "human_verified_decoded_window_metrics": verified_metrics,
            "architecture_comparison_metrics": (
                architecture_comparison_metrics
            ),
            "human_verified_architecture_comparison_metrics": (
                verified_architecture_comparison_metrics
            ),
            "operational_track_metrics": operational,
            "human_verified_operational_track_metrics": operational_verified,
            "probability_calibration": _probability_calibration_metrics(
                y_test,
                test_probs,
                test_classes,
                label_ids=label_ids,
            ),
            "segment_and_boundary_metrics": segment_boundary_metrics,
            "sample_pipeline_evaluation": sample_pipeline_evaluation,
            "per_file": file_metrics,
            "per_machine": grouped_test_metrics["machine"],
            "per_project": grouped_test_metrics["project"],
            "per_operating_condition": grouped_test_metrics[
                "operating_condition_group"
            ],
        }
        _print_metrics(metrics)
        bundle["validation_metrics"] = metrics
        bundle["test_metrics"] = metrics

    # Feature importance (for RF-based models)
    if is_hierarchical:
        engagement_importances = _save_feature_importance(
            engagement_model,
            feature_names,
            out_path + ".engagement",
        )
        stability_importances = _save_feature_importance(
            stability_model,
            feature_names,
            out_path + ".stability",
        )
        bundle["component_feature_importance"] = {
            "engagement": (
                engagement_importances[:100]
                if engagement_importances is not None
                else None
            ),
            "stability": (
                stability_importances[:100]
                if stability_importances is not None
                else None
            ),
        }
        if stability_importances is not None:
            bundle["feature_importance"] = stability_importances[:100]
    else:
        importances = _save_feature_importance(
            model,
            feature_names,
            out_path,
        )
        if importances is not None:
            bundle["feature_importance"] = importances[:100]

    benchmark_matrix = (
        X_test
        if X_test is not None and len(X_test) > 0
        else X_selection
        if X_selection is not None and len(X_selection) > 0
        else X_train
    )
    classifier_benchmark = _benchmark_classifier_inference(
        (
            [engagement_model, stability_model]
            if is_hierarchical
            else [model]
        ),
        benchmark_matrix,
    )
    bundle["inference_benchmark"] = (
        _build_training_inference_benchmark(
            feature_extraction_seconds=feature_extraction_seconds,
            feature_extraction_windows=feature_extraction_windows,
            represented_signal_seconds=represented_signal_seconds,
            classifier_benchmark=classifier_benchmark,
        )
    )

    bundle["runtime_versions"] = collect_runtime_versions()
    bundle["training_run"] = {
        "duration_seconds": float(time.perf_counter() - training_started_at),
        "input_label_files": int(total_label_files),
        "selected_label_sets": int(total_training_annotations),
        "matched_files": int(len(dataset_records)),
        "skipped_files": int(len(skipped_records)),
        "windows": int(len(y)),
        "feature_extraction_seconds": float(
            feature_extraction_seconds
        ),
        "feature_extraction_windows": int(feature_extraction_windows),
    }

    # Record what this run actually needed so the next one can announce a time
    # from its first second instead of only once extraction is under way.
    record_phase_duration(
        machine,
        PHASE_EXTRACTION,
        seconds=extraction_seconds,
        windows=int(X.shape[0]),
        project_key=project_key or None,
    )
    record_phase_duration(
        machine,
        PHASE_MODELLING,
        seconds=time.perf_counter() - modelling_started_at,
        windows=int(X.shape[0]),
        project_key=project_key or None,
    )

    from labeling_tool.atomic_io import atomic_write_bytes

    atomic_write_bytes(out_path, pickle.dumps(bundle))
    _emit_progress(progress_callback, f"Model saved: {out_path}")
    _publish_analysis_dataset_cache(
        labels_dir=labels_dir,
        data_dir=data_dir,
        cfg=cfg,
        feature_names=feature_names,
        trained_label_ids=bundle["trained_label_ids"],
        limit_files=limit_files,
        sample_rate_resolutions=sample_rate_resolutions,
        X=X,
        y=y,
        groups=groups,
        label_sources=label_sources,
        review_statuses=review_status,
    )

    print(f"[ML] Model saved: {out_path}")
    print(f"[ML] Feature schema: v{FEATURE_SCHEMA_VERSION} ({feature_schema_hash})")
    print(
        f"[ML] Training windows: {len(train_idx)} | "
        f"Selection windows: {len(selection_idx)} | "
        f"Calibration windows: {len(calibration_idx)} | "
        f"Test windows: {len(test_idx)} | "
        f"Skipped files: {skipped}"
    )
    if cfg.split_mode == "operating_condition":
        print(
            "[ML] Split mode: operating condition "
            "(leakage-safe family grouping)"
        )
    elif cfg.split_mode == "file":
        print("[ML] Split mode: file (low leakage, file-based)")
    else:
        print("[ML] Split mode: window (fast, but higher leakage risk)")
    return bundle


@lru_cache(maxsize=8)
def _load_model_cached(model_path: str, mtime_ns: int, size: int) -> Dict:
    with open(model_path, "rb") as f:
        return pickle.load(f)


def load_model(model_path: str) -> Dict:
    """Load a model bundle behind the trust and version gate.

    Raises ``ModelTrustError`` for files missing from the approved-model
    manifest and ``ModelCompatibilityError`` for bundles trained with
    incompatible library versions (developer mode downgrades both to logged
    warnings).
    """

    # Check file trust before loading and runtime compatibility after loading.
    verify_model_trusted(model_path)
    stat_result = os.stat(model_path)
    bundle = _load_model_cached(
        os.path.abspath(model_path),
        int(getattr(stat_result, "st_mtime_ns", int(stat_result.st_mtime * 1_000_000_000))),
        int(stat_result.st_size),
    )
    if not isinstance(bundle, dict):
        raise TypeError(f"Unexpected model bundle type: {type(bundle)!r}")
    check_bundle_compatibility(bundle, model_path)
    return bundle


def _moving_average_1d(x: np.ndarray, window_size: int) -> np.ndarray:
    a = np.asarray(x, dtype=float)
    if len(a) == 0:
        return a
    w = max(1, int(window_size))
    if w <= 1:
        return a.copy()
    if w % 2 == 0:
        w += 1
    pad = w // 2
    kernel = np.ones(w, dtype=float) / float(w)
    padded = np.pad(a, (pad, pad), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def _find_first_run(mask: np.ndarray, run_len: int) -> Optional[int]:
    m = np.asarray(mask, dtype=bool)
    if len(m) == 0:
        return None
    target = max(1, int(run_len))
    count = 0
    for i, v in enumerate(m.tolist()):
        if v:
            count += 1
            if count >= target:
                return int(i - target + 1)
        else:
            count = 0
    return None


def _robust_sigma_1d(values: np.ndarray) -> float:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return 0.0
    med = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med)))
    return float(mad * 1.4826)


def _first_sustained_rise(
    env: np.ndarray,
    *,
    threshold: float,
    run_len: int,
    trend_window: int,
) -> Optional[int]:
    values = np.asarray(env, dtype=float)
    if values.size == 0:
        return None
    start = _find_first_run(values >= float(threshold), run_len=run_len)
    if start is None:
        return None

    # Require the short-term level after the candidate to exceed the level
    # before it. This rejects isolated air-cut spikes while still snapping to
    # the first sustained growth above the previous peak envelope.
    w = max(1, int(trend_window))
    for idx in range(int(start), len(values)):
        if idx + max(1, int(run_len)) > len(values):
            break
        if not np.all(values[idx : idx + max(1, int(run_len))] >= float(threshold)):
            continue
        left = values[max(0, idx - w) : idx]
        right = values[idx : min(len(values), idx + w)]
        if len(left) == 0 or len(right) == 0:
            return int(idx)
        left_level = float(np.median(left))
        right_level = float(np.median(right))
        if right_level >= left_level:
            return int(idx)
    return int(start)


def _first_sustained_fall(
    env: np.ndarray,
    *,
    threshold: float,
    run_len: int,
    trend_window: int,
) -> Optional[int]:
    """Return the first sustained envelope fall below ``threshold``."""

    values = np.asarray(env, dtype=float)
    if values.size == 0:
        return None
    start = _find_first_run(
        values <= float(threshold),
        run_len=run_len,
    )
    if start is None:
        return None

    window = max(1, int(trend_window))
    required = max(1, int(run_len))
    for idx in range(int(start), len(values)):
        if idx + required > len(values):
            break
        if not np.all(values[idx : idx + required] <= float(threshold)):
            continue
        left = values[max(0, idx - window) : idx]
        right = values[idx : min(len(values), idx + window)]
        if len(left) == 0 or len(right) == 0:
            return int(idx)
        if float(np.median(right)) <= float(np.median(left)):
            return int(idx)
    return int(start)


def _dominant_label(values: np.ndarray) -> Optional[int]:
    if values is None or len(values) == 0:
        return None
    vals, counts = np.unique(np.asarray(values, dtype=int), return_counts=True)
    if len(vals) == 0:
        return None
    return int(vals[int(np.argmax(counts))])


def _snap_air_cut_entry_boundaries(
    labels: np.ndarray,
    env: np.ndarray,
    *,
    fs: float,
    step_samples: int,
    run_len: int,
    boundary_calibration: Optional[dict] = None,
) -> np.ndarray:
    out = np.asarray(labels, dtype=int).copy()
    values = np.asarray(env, dtype=float)
    n = min(len(out), len(values))
    if n < 16:
        return out
    out = out[:n]
    values = values[:n]

    cutting_labels = {0, 1, 2, ENTRY_EXIT_LABEL}
    transitions: List[Tuple[int, int]] = []
    for idx in range(1, n):
        if int(out[idx - 1]) == AIR_CUT_LABEL and int(out[idx]) in cutting_labels:
            transitions.append((idx, int(out[idx])))
    if not transitions:
        return out

    calibration = boundary_calibration if isinstance(boundary_calibration, dict) else {}

    def _cal_float(key: str, default: float, *, lo: float, hi: float) -> float:
        try:
            value = float(calibration.get(key, default))
        except (TypeError, ValueError):
            value = float(default)
        return float(np.clip(value, lo, hi))

    search_s = _cal_float("search_s", 0.10, lo=0.02, hi=0.50)
    reference_s = _cal_float("reference_s", 0.10, lo=0.02, hi=0.50)
    confirm_s = _cal_float("confirm_s", 0.04, lo=0.01, hi=0.30)
    threshold_sigma_cal = _cal_float("threshold_sigma_median", 0.25, lo=0.0, hi=8.0)
    threshold_fraction_cal = _cal_float("threshold_fraction_median", 0.0, lo=0.0, hi=1.0)
    peak_margin_fraction_cal = _cal_float("peak_margin_fraction_median", 0.02, lo=0.0, hi=0.30)
    min_post_sep_sigma = _cal_float("post_separation_sigma_p10", 1.0, lo=0.25, hi=8.0)

    margin = max(int(step_samples) * 2, int(fs * search_s) if fs > 0 else 64)
    ref_margin = max(margin, int(fs * reference_s) if fs > 0 else margin)
    confirm_len = max(int(run_len) * 4, int(fs * confirm_s) if fs > 0 else 8)
    trend_window = max(int(run_len) * 3, int(fs * 0.004) if fs > 0 else 4)

    for boundary_idx, right_label in transitions:
        search_lo = max(0, int(boundary_idx) - int(margin))
        search_hi = min(n, int(boundary_idx) + int(margin))

        # Use a reference window that ends before the snap search starts. If
        # the coarse ML boundary is late, the samples immediately before it may
        # already contain engagement; using them as air-cut reference would
        # raise the threshold and keep the Air-Cut label too far into the cut.
        ref_hi = max(0, search_lo)
        ref_lo = max(0, int(ref_hi) - int(ref_margin))
        if ref_hi <= ref_lo:
            ref_lo = max(0, int(boundary_idx) - int(ref_margin))
            ref_hi = max(ref_lo, int(boundary_idx) - max(1, int(run_len)))
        air_ref = values[ref_lo:ref_hi]
        air_ref = air_ref[np.isfinite(air_ref)]
        if air_ref.size < max(4, int(run_len)):
            continue

        air_peak = float(np.percentile(air_ref, 95))
        air_med = float(np.median(air_ref))
        air_sigma = _robust_sigma_1d(air_ref)
        peak_margin = max(
            threshold_sigma_cal * air_sigma,
            peak_margin_fraction_cal * max(abs(air_peak), abs(air_med), 1e-12),
            0.02 * max(abs(air_peak), abs(air_med), 1e-12),
        )
        post_reference = values[int(boundary_idx) : min(n, int(boundary_idx) + int(confirm_len))]
        post_reference = post_reference[np.isfinite(post_reference)]
        calibrated_fraction_threshold = None
        if post_reference.size >= max(4, int(run_len)):
            post_level = float(np.median(post_reference))
            post_span = max(post_level - air_peak, 0.0)
            if post_span > 1e-12 and threshold_fraction_cal > 0.0:
                calibrated_fraction_threshold = air_peak + threshold_fraction_cal * post_span
        # Use the previous peak envelope as main reference. The sigma/margin is
        # deliberately small because the confirmation run handles isolated peaks.
        threshold_parts = [
            air_peak + peak_margin,
            air_med + min(1.5, max(0.5, min_post_sep_sigma)) * air_sigma,
        ]
        if calibrated_fraction_threshold is not None:
            threshold_parts.append(float(calibrated_fraction_threshold))
        threshold = max(threshold_parts)
        if not np.isfinite(threshold):
            continue

        search_env = values[search_lo:search_hi]
        if search_env.size < max(4, int(run_len)):
            continue

        snapped = None
        offset = 0
        while offset < len(search_env):
            rel = _first_sustained_rise(
                search_env[offset:],
                threshold=threshold,
                run_len=run_len,
                trend_window=trend_window,
            )
            if rel is None:
                break
            candidate = int(search_lo + offset + rel)
            confirm = values[candidate : min(n, candidate + int(confirm_len))]
            confirm = confirm[np.isfinite(confirm)]
            if confirm.size >= max(4, int(run_len)):
                confirm_med = float(np.median(confirm))
                confirm_p75 = float(np.percentile(confirm, 75))
                elevated = (
                    confirm_med >= threshold
                    or confirm_p75 >= max(threshold, air_peak + peak_margin)
                )
                separated = confirm_med >= air_med + max(1.0 * air_sigma, peak_margin)
                if calibration:
                    separated = confirm_med >= air_med + max(min_post_sep_sigma * air_sigma, peak_margin)
                if elevated and separated:
                    snapped = candidate
                    break
            offset = int(candidate - search_lo + max(1, int(run_len)))

        if snapped is None:
            continue
        snapped = max(0, min(n - 1, snapped))
        if abs(snapped - int(boundary_idx)) > int(margin):
            continue
        if snapped < boundary_idx:
            out[snapped:boundary_idx] = int(right_label)
        elif snapped > boundary_idx:
            out[boundary_idx:snapped] = AIR_CUT_LABEL

    return out


def _snap_cutting_exit_boundaries(
    labels: np.ndarray,
    env: np.ndarray,
    *,
    fs: float,
    step_samples: int,
    run_len: int,
    boundary_calibration: Optional[dict] = None,
) -> np.ndarray:
    """Snap direct Cutting -> Air Cut transitions to a sustained envelope fall.

    Window classifiers commonly retain cutting while their evidence window
    still overlaps the material. This refiner searches around the coarse
    sample boundary and contracts or extends the cutting run to the first
    sustained drop supported by separated cutting and air reference regions.
    """

    out = np.asarray(labels, dtype=int).copy()
    values = np.asarray(env, dtype=float)
    n = min(len(out), len(values))
    if n < 16:
        return out
    out = out[:n]
    values = values[:n]

    cutting_labels = {0, 1, 2}
    transitions: List[Tuple[int, int]] = []
    for idx in range(1, n):
        left_label = int(out[idx - 1])
        if left_label in cutting_labels and int(out[idx]) == AIR_CUT_LABEL:
            transitions.append((idx, left_label))
    if not transitions:
        return out

    calibration = (
        boundary_calibration
        if isinstance(boundary_calibration, dict)
        else {}
    )

    def _cal_float(
        key: str,
        default: float,
        *,
        lo: float,
        hi: float,
    ) -> float:
        try:
            value = float(calibration.get(key, default))
        except (TypeError, ValueError):
            value = float(default)
        return float(np.clip(value, lo, hi))

    search_s = _cal_float(
        "exit_search_s",
        0.10,
        lo=0.02,
        hi=0.50,
    )
    reference_s = _cal_float(
        "exit_reference_s",
        0.10,
        lo=0.02,
        hi=0.50,
    )
    confirm_s = _cal_float(
        "exit_confirm_s",
        0.04,
        lo=0.01,
        hi=0.30,
    )
    threshold_fraction = _cal_float(
        "exit_threshold_fraction",
        0.20,
        lo=0.05,
        hi=0.95,
    )
    min_separation_sigma = _cal_float(
        "exit_separation_sigma",
        1.0,
        lo=0.25,
        hi=8.0,
    )

    margin = max(
        int(step_samples) * 2,
        int(fs * search_s) if fs > 0 else 64,
    )
    reference_len = max(
        margin,
        int(fs * reference_s) if fs > 0 else margin,
    )
    confirm_len = max(
        int(run_len) * 4,
        int(fs * confirm_s) if fs > 0 else 8,
    )
    trend_window = max(
        int(run_len) * 3,
        int(fs * 0.004) if fs > 0 else 4,
    )

    for boundary_idx, left_label in transitions:
        search_lo = max(0, int(boundary_idx) - int(margin))
        search_hi = min(n, int(boundary_idx) + int(margin))

        cut_ref = values[
            max(0, search_lo - reference_len) : search_lo
        ]
        air_ref = values[
            search_hi : min(n, search_hi + reference_len)
        ]
        cut_ref = cut_ref[np.isfinite(cut_ref)]
        air_ref = air_ref[np.isfinite(air_ref)]
        if (
            cut_ref.size < max(4, int(run_len))
            or air_ref.size < max(4, int(run_len))
        ):
            continue

        cut_level = float(np.median(cut_ref))
        air_level = float(np.median(air_ref))
        cut_sigma = _robust_sigma_1d(cut_ref)
        air_sigma = _robust_sigma_1d(air_ref)
        separation = cut_level - air_level
        minimum_separation = max(
            min_separation_sigma * max(cut_sigma, air_sigma),
            0.05 * max(abs(cut_level), abs(air_level), 1e-12),
            1e-12,
        )
        if separation <= minimum_separation:
            continue

        threshold = cut_level - threshold_fraction * separation
        search_env = values[search_lo:search_hi]
        if search_env.size < max(4, int(run_len)):
            continue
        relative = _first_sustained_fall(
            search_env,
            threshold=threshold,
            run_len=run_len,
            trend_window=trend_window,
        )
        if relative is None:
            continue
        snapped = int(search_lo + relative)
        confirmation = values[
            snapped : min(n, snapped + confirm_len)
        ]
        confirmation = confirmation[np.isfinite(confirmation)]
        if confirmation.size < max(4, int(run_len)):
            continue
        confirmation_level = float(np.median(confirmation))
        if confirmation_level > cut_level - 0.25 * separation:
            continue

        snapped = max(0, min(n - 1, snapped))
        if abs(snapped - int(boundary_idx)) > int(margin):
            continue
        if snapped < boundary_idx:
            out[snapped:boundary_idx] = AIR_CUT_LABEL
        elif snapped > boundary_idx:
            out[boundary_idx:snapped] = int(left_label)

    return out


def _refine_entry_exit_boundaries(
    labels: np.ndarray,
    signal: np.ndarray,
    fs: float,
    rpm: float,
    step_samples: int,
    boundary_calibration: Optional[dict] = None,
    separate_entry_exit: bool = False,
) -> np.ndarray:
    arr = np.asarray(labels, dtype=int).copy()
    sig = np.asarray(signal, dtype=float)
    n = min(len(arr), len(sig))
    if n < 16:
        return arr
    arr = arr[:n]
    sig = sig[:n]

    # Envelope proxy for visible amplitude evolution (what users inspect in UI).
    centered = np.abs(sig - np.median(sig))
    if rpm and rpm > 0 and fs > 0:
        samples_per_rev = max(8, int(fs * 60.0 / rpm))
        env_win = max(9, samples_per_rev // 12)
    else:
        env_win = max(9, int(fs * 0.01)) if fs > 0 else 9
    env = _moving_average_1d(centered, env_win)

    margin = max(int(step_samples), int(fs * 0.03) if fs > 0 else 32)
    run_len = max(1, int(fs * 0.002) if fs > 0 else 2)
    cutting_labels = {0, 1, 2}
    arr = _snap_air_cut_entry_boundaries(
        arr,
        env,
        fs=fs,
        step_samples=step_samples,
        run_len=run_len,
        boundary_calibration=boundary_calibration,
    )
    arr = _snap_cutting_exit_boundaries(
        arr,
        env,
        fs=fs,
        step_samples=step_samples,
        run_len=run_len,
        boundary_calibration=boundary_calibration,
    )

    # Collect initial Entry/Exit runs to avoid mutation-order effects.
    segments: List[Tuple[int, int, int]] = []
    i = 0
    while i < n:
        boundary_label = int(arr[i])
        valid_boundary_labels = (
            {ENTRY_LABEL, EXIT_LABEL}
            if separate_entry_exit
            else {ENTRY_EXIT_LABEL}
        )
        if boundary_label not in valid_boundary_labels:
            i += 1
            continue
        s = i
        while i < n and int(arr[i]) == boundary_label:
            i += 1
        segments.append((s, i, boundary_label))

    if not segments:
        return arr

    out = arr.copy()
    for s, e, boundary_label in segments:
        left_slice = out[max(0, s - margin) : s]
        right_slice = out[e : min(n, e + margin)]
        left_lbl = _dominant_label(left_slice)
        right_lbl = _dominant_label(right_slice)

        is_entry = (
            (not separate_entry_exit or boundary_label == ENTRY_LABEL)
            and left_lbl == AIR_CUT_LABEL
            and right_lbl in cutting_labels
        )
        is_exit = (
            (not separate_entry_exit or boundary_label == EXIT_LABEL)
            and left_lbl in cutting_labels
            and right_lbl == AIR_CUT_LABEL
        )
        if not (is_entry or is_exit):
            continue

        left_env = env[max(0, s - margin) : s]
        right_env = env[e : min(n, e + margin)]
        if len(left_env) == 0 or len(right_env) == 0:
            continue

        if is_entry:
            low_ref = float(np.median(left_env))
            high_ref = float(np.median(right_env))
            delta = high_ref - low_ref
            if delta <= max(1e-9, 0.05 * max(low_ref, 1e-9)):
                continue
            thr_start = low_ref + 0.20 * delta
            thr_end = low_ref + 0.70 * delta
            cmp_start = lambda x: x >= thr_start
            cmp_end = lambda x: x >= thr_end
        else:
            high_ref = float(np.median(left_env))
            low_ref = float(np.median(right_env))
            delta = high_ref - low_ref
            if delta <= max(1e-9, 0.05 * max(low_ref, 1e-9)):
                continue
            thr_start = high_ref - 0.20 * delta
            thr_end = high_ref - 0.70 * delta
            cmp_start = lambda x: x <= thr_start
            cmp_end = lambda x: x <= thr_end

        search_lo = max(0, s - margin)
        search_hi = min(n, e + margin)
        seg_env = env[search_lo:search_hi]
        if len(seg_env) == 0:
            continue

        start_rel = _find_first_run(cmp_start(seg_env), run_len=run_len)
        if start_rel is None:
            continue
        new_s = int(search_lo + start_rel)

        tail = seg_env[max(0, new_s - search_lo) :]
        end_rel_from_start = _find_first_run(cmp_end(tail), run_len=run_len)
        if end_rel_from_start is None:
            new_e = min(n, max(new_s + 1, e))
        else:
            new_e = int(new_s + end_rel_from_start)
            new_e = max(new_s + 1, min(n, new_e))

        if is_entry and new_s < s:
            # Air-Cut entry starts are handled by _snap_air_cut_entry_boundaries
            # with a stricter pre-air reference and post-level confirmation.
            # The generic 20%-transition threshold is useful for shaping the
            # Entry/Exit band, but must not pull the cut start back into an
            # unchanged air-cut RMS plateau.
            new_s = s
            new_e = max(new_s + 1, new_e)

        # Reassign only where the refined transition moved.
        if new_s > s and left_lbl is not None:
            out[s:new_s] = int(left_lbl)
        elif new_s < s:
            out[new_s:s] = boundary_label

        if new_e < e and right_lbl is not None:
            out[new_e:e] = int(right_lbl)
        elif new_e > e:
            out[e:new_e] = boundary_label

        out[new_s:new_e] = boundary_label

    return out


def _paint_labels_from_windows(
    preds: np.ndarray,
    windows: List[Tuple[int, int]],
    n_samples: int,
    default_label: int,
    align_mode: str = "center",
) -> np.ndarray:
    labels = np.zeros(max(0, int(n_samples)), dtype=int) + int(default_label)
    if n_samples <= 0:
        return labels
    if preds is None or windows is None:
        return labels

    m = min(len(preds), len(windows))
    if m <= 0:
        return labels

    p = np.asarray(preds[:m], dtype=int)
    w = windows[:m]
    mode = str(align_mode or "center").strip().lower()

    if mode in ("start", "left", "legacy"):
        last_pred = int(p[-1])
        last_end = 0
        for pred, (start, end) in zip(p.tolist(), w):
            s = max(0, int(start))
            e = min(int(n_samples), max(s + 1, int(end)))
            labels[s:e] = int(pred)
            last_pred = int(pred)
            last_end = e
        if last_end < int(n_samples):
            labels[last_end:] = int(last_pred)
        return labels

    centers = np.zeros(m, dtype=int)
    for i, (start, end) in enumerate(w):
        s = max(0, int(start))
        e = max(s + 1, int(end))
        centers[i] = int((s + e) // 2)
    centers = np.clip(centers, 0, int(n_samples) - 1)

    bounds = np.zeros(m + 1, dtype=int)
    bounds[0] = 0
    bounds[-1] = int(n_samples)
    for i in range(1, m):
        b = int((int(centers[i - 1]) + int(centers[i])) // 2)
        b = max(int(bounds[i - 1]), min(int(n_samples), b))
        bounds[i] = b
    for i in range(m):
        s = int(bounds[i])
        e = int(bounds[i + 1])
        if e > s:
            labels[s:e] = int(p[i])

    return labels


def _paint_probabilities_from_windows(
    probs: np.ndarray,
    windows: List[Tuple[int, int]],
    n_samples: int,
    *,
    align_mode: str,
) -> np.ndarray | None:
    p = np.asarray(probs, dtype=float)
    if p.ndim != 2 or p.shape[0] == 0 or p.shape[0] != len(windows):
        return None
    out = np.zeros((int(n_samples), p.shape[1]), dtype=float)
    counts = np.zeros(int(n_samples), dtype=float)
    mode = str(align_mode or "center").strip().lower()
    if mode in ("start", "left", "legacy"):
        for index, (start, end) in enumerate(windows):
            s = max(0, int(start))
            e = min(int(n_samples), max(s + 1, int(end)))
            if e <= s:
                continue
            out[s:e, :] += p[index]
            counts[s:e] += 1.0
    else:
        m = len(windows)
        centers = np.zeros(m, dtype=int)
        for index, (start, end) in enumerate(windows):
            s = max(0, int(start))
            e = max(s + 1, int(end))
            centers[index] = int((s + e) // 2)
        centers = np.clip(centers, 0, int(n_samples) - 1)
        bounds = np.zeros(m + 1, dtype=int)
        bounds[0] = 0
        bounds[-1] = int(n_samples)
        for index in range(1, m):
            boundary = int((int(centers[index - 1]) + int(centers[index])) // 2)
            bounds[index] = max(int(bounds[index - 1]), min(int(n_samples), boundary))
        for index in range(m):
            s = int(bounds[index])
            e = int(bounds[index + 1])
            if e <= s:
                continue
            out[s:e, :] += p[index]
            counts[s:e] += 1.0
    valid = counts > 0
    out[valid, :] /= counts[valid, None]
    if np.any(~valid):
        fallback = np.mean(p, axis=0)
        out[~valid, :] = fallback
    row_sum = np.sum(out, axis=1, keepdims=True)
    out = out / np.where(row_sum <= 1e-12, 1.0, row_sum)
    return out


def _effective_postprocessing_details(
    cfg: MLConfig,
    *,
    source: str,
    step_duration_ms: float | None,
    paint_alignment: str,
    force_decode_enabled: bool | None = None,
    force_boundary_snap: bool | None = None,
) -> Dict[str, Any]:
    """Capture the exact temporal settings used for one inference result."""

    target_mode = normalize_target_mode(getattr(cfg, "target_mode", None))
    if target_mode == TARGET_MODE_HIERARCHICAL_2PLUS3:
        decode_mode = str(cfg.seq_decode_mode or "viterbi").strip().lower()
        decode_enabled = bool(cfg.seq_decode_enabled) and decode_mode not in {
            "off",
            "none",
            "0",
            "false",
        }
        settings = {
            "enabled": decode_enabled,
            "mode": decode_mode if decode_enabled else "off",
            "proba_smooth_windows": (
                max(1, int(cfg.seq_proba_smooth_windows))
                if decode_enabled
                else 1
            ),
            "min_run_windows": (
                _minimum_run_windows_for_step(
                    cfg,
                    step_duration_ms,
                )
                if decode_enabled
                else 1
            ),
            "stay_bias": float(cfg.seq_stay_bias),
            "strict_rules": (
                bool(cfg.seq_use_strict_rules)
                if decode_enabled
                else False
            ),
            "prior_blend": 0.5,
            "entry_exit_context_radius": int(
                cfg.seq_entry_exit_context_radius
            ),
            "boundary_snap": bool(cfg.seq_boundary_snap),
        }
    else:
        settings = _resolve_sequence_settings(
            cfg,
            step_duration_ms=step_duration_ms,
        )
    if force_decode_enabled is not None:
        settings["enabled"] = bool(force_decode_enabled)
        if not bool(force_decode_enabled):
            settings["mode"] = "off"
    if force_boundary_snap is not None:
        settings["boundary_snap"] = bool(force_boundary_snap)
    return {
        "source": str(source),
        "seq_decode_enabled": bool(settings["enabled"]),
        "seq_decode_mode": str(settings["mode"]),
        "seq_proba_smooth_windows": int(
            settings["proba_smooth_windows"]
        ),
        "seq_min_run_windows": int(settings["min_run_windows"]),
        "seq_min_run_duration_ms": (
            float(cfg.seq_min_run_duration_ms)
            if cfg.seq_min_run_duration_ms is not None
            else None
        ),
        "seq_stay_bias": float(settings["stay_bias"]),
        "seq_use_strict_rules": bool(settings["strict_rules"]),
        "seq_transition_prior_blend": float(settings["prior_blend"]),
        "seq_entry_exit_context_radius": int(
            settings["entry_exit_context_radius"]
        ),
        "seq_boundary_snap": bool(settings["boundary_snap"]),
        "hierarchical_cutting_threshold": (
            float(cfg.hierarchical_cutting_threshold)
            if target_mode == TARGET_MODE_HIERARCHICAL_2PLUS3
            else None
        ),
        "paint_alignment": str(paint_alignment),
        "step_duration_ms": (
            float(step_duration_ms)
            if step_duration_ms is not None
            else None
        ),
    }


def predict_labels_ml(
    signal: np.ndarray,
    fs: float,
    rpm: float,
    model_path: str,
    cfg_override: Optional[MLConfig] = None,
    signal_y: Optional[np.ndarray] = None,
    signal_z: Optional[np.ndarray] = None,
    num_teeth: int = 4,
    machine_name: Optional[str] = None,
    project_key: Optional[str] = None,
    encoder_angles: Optional[np.ndarray] = None,
    encoder_source: Optional[str] = None,
    tooth_frequency_profile: Optional[Dict] = None,
    return_details: bool = False,
    progress_callback: ProgressCallback | None = None,
    cancel_callback: CancelCallback | None = None,
) -> np.ndarray | Dict:
    inference_started_at = time.perf_counter()
    _emit_progress(progress_callback, "Loading ML model ...")
    _raise_if_cancelled(cancel_callback)
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"ML model not found: {model_path}")

    model_load_started_at = time.perf_counter()
    bundle = load_model(model_path)
    model_load_seconds = time.perf_counter() - model_load_started_at
    _raise_if_cancelled(cancel_callback)
    _emit_progress(progress_callback, "Preparing ML feature schema ...")
    model_type = bundle.get("model_type", "centroid")
    cfg = MLConfig.from_dict(bundle.get("config", {}))
    stored_postproc_override = load_postproc_override(model_path)
    cfg = apply_postproc_override_for_model(cfg, model_path)
    postprocessing_source = (
        "model_sidecar_override"
        if stored_postproc_override
        else "trained_model_config"
    )
    cfg.axis = normalize_axis_selection(cfg.axis)

    if cfg_override:
        cfg = cfg_override
        postprocessing_source = "runtime_cfg_override"
        cfg.axis = normalize_axis_selection(cfg.axis)
        cfg.target_mode = normalize_target_mode(cfg.target_mode)

    windowing_contract = _validate_windowing_contract(
        cfg,
        bundle.get("windowing_contract"),
    )
    prediction_scope = normalize_target_mode(
        bundle.get("prediction_scope") or cfg.target_mode
    )
    _emit_progress(progress_callback, "Loading engagement baseline ...")
    _raise_if_cancelled(cancel_callback)
    engagement_baseline = _load_required_engagement_baseline(
        machine_name,
        cfg,
        project_key=project_key,
    )
    boundary_calibration = None
    if not _env_bool("LABEL_TOOL_ML_BOUNDARY_CALIBRATION_DISABLE", False):
        boundary_calibration = load_machine_boundary_calibration(
            machine_name,
            **({"project_key": project_key} if project_key else {}),
        )

    main_signal = compose_axis_selection_signal(
        cfg.axis,
        signal_x=signal,
        signal_y=signal_y,
        signal_z=signal_z,
    )
    if main_signal is None:
        main_signal = signal

    effective_rpm, rpm_source = resolve_inference_rpm(
        nominal_rpm=rpm,
        fs=fs,
        encoder_angles=encoder_angles,
        encoder_source=encoder_source,
        tooth_frequency_profile=tooth_frequency_profile,
    )
    win, step = compute_window_params(fs, effective_rpm, cfg)
    step_duration_ms = (
        (float(step) / float(fs)) * 1000.0
        if fs and fs > 0
        else None
    )
    default_paint_alignment = str(
        windowing_contract.get("paint_alignment") or "center"
    )
    n = len(main_signal)
    labels = np.zeros(n, dtype=int) + int(bundle.get("default_label", 3))
    feature_preparation_seconds = 0.0
    feature_cache_hit = False

    def _runtime_performance(
        *,
        window_count: int,
        feature_count: int,
    ) -> Dict:
        total_seconds = time.perf_counter() - inference_started_at
        classifier_and_postprocessing_seconds = max(
            0.0,
            total_seconds
            - model_load_seconds
            - feature_preparation_seconds,
        )
        return _summarize_inference_runtime(
            signal_samples=n,
            fs=fs,
            windows=window_count,
            feature_count=feature_count,
            total_seconds=total_seconds,
            model_load_seconds=model_load_seconds,
            feature_preparation_seconds=feature_preparation_seconds,
            classifier_and_postprocessing_seconds=(
                classifier_and_postprocessing_seconds
            ),
            feature_cache_hit=feature_cache_hit,
        )

    # Feature-matrix cache: the extracted features do not depend on the decode
    # settings, so caching them speeds up re-opening a file and re-decoding
    # after a post-processing change. Disabled for experimental cfg overrides.
    _use_feature_cache = cfg_override is None
    _signal_hash = content_hash(signal, signal_y, signal_z, encoder_angles)
    _feature_cache_params = {
        "win": int(win),
        "step": int(step),
        "num_teeth": int(num_teeth),
        "fs": round(float(fs), 6) if fs else None,
        "rpm": (
            round(float(effective_rpm), 6)
            if effective_rpm
            else None
        ),
        "rpm_source": rpm_source,
        "feature_schema": int(FEATURE_SCHEMA_VERSION),
        "target_mode": str(cfg.target_mode),
    }

    feature_preparation_started_at = time.perf_counter()

    cached_features = (
        load_feature_cache(model_path, _signal_hash, _feature_cache_params)
        if _use_feature_cache
        else None
    )
    if cached_features is not None:
        _emit_progress(progress_callback, "Reusing cached ML features ...")
        X, windows = cached_features
        feature_cache_hit = True
    else:
        _emit_progress(progress_callback, "Extracting ML features ...")
        X, windows = extract_feature_matrix(
            main_signal,
            fs,
            effective_rpm,
            cfg,
            axis_signal_x=signal,
            axis_signal_y=signal_y,
            axis_signal_z=signal_z,
            num_teeth=num_teeth,
            encoder_angles=encoder_angles,
            encoder_source=encoder_source,
            tooth_frequency_profile=tooth_frequency_profile,
            progress_callback=progress_callback,
            cancel_callback=cancel_callback,
        )
        _raise_if_cancelled(cancel_callback)
        if _use_feature_cache and X.shape[0] > 0:
            save_feature_cache(
                model_path,
                _signal_hash,
                _feature_cache_params,
                X,
                windows,
            )
    if X.shape[0] == 0:
        feature_preparation_seconds = (
            time.perf_counter() - feature_preparation_started_at
        )
        if return_details:
            return {
                "labels": labels,
                "proba": None,
                "proba_classes": None,
                "model_id": _model_identifier(model_path, bundle),
                "model_type": model_type,
                "prediction_scope": prediction_scope,
                "effective_rpm": effective_rpm,
                "rpm_source": rpm_source,
                "window_samples": int(win),
                "step_samples": int(step),
                "runtime_performance": _runtime_performance(
                    window_count=0,
                    feature_count=int(X.shape[1]),
                ),
                "postprocessing": _effective_postprocessing_details(
                    cfg,
                    source=postprocessing_source,
                    step_duration_ms=step_duration_ms,
                    paint_alignment=default_paint_alignment,
                ),
            }
        return labels

    feature_preparation_seconds = (
        time.perf_counter() - feature_preparation_started_at
    )

    expected_features = None
    mean_vec = bundle.get("mean")
    if mean_vec is not None:
        expected_features = int(np.asarray(mean_vec).shape[0])
    else:
        model_tmp = bundle.get("model")
        if hasattr(model_tmp, "n_features_in_"):
            expected_features = int(getattr(model_tmp, "n_features_in_"))
    if expected_features is not None and expected_features != X.shape[1]:
        raise RuntimeError(
            "Feature schema does not match the model "
            f"(model={expected_features}, current={X.shape[1]}). Please retrain the model."
        )

    if bundle.get("normalize", True):
        _emit_progress(progress_callback, "Normalizing ML features ...")
        _raise_if_cancelled(cancel_callback)
        mean = bundle.get("mean")
        std = bundle.get("std")
        if mean is not None and std is not None:
            X = _normalize(X, np.asarray(mean), np.asarray(std))

    if prediction_scope == TARGET_MODE_HIERARCHICAL_2PLUS3:
        engagement_model = bundle.get("engagement_model")
        stability_model = bundle.get("stability_model") or bundle.get("model")
        if engagement_model is None or stability_model is None:
            raise RuntimeError(
                "Hierarchical model bundle is missing engagement_model or "
                "stability_model."
            )
        _force_serial_inference_if_needed(engagement_model)
        _force_serial_inference_if_needed(stability_model)
        _emit_progress(
            progress_callback,
            "Running hierarchical engagement classifier ...",
        )
        (
            engagement_raw,
            engagement_probs,
            engagement_classes,
        ) = _predict_with_probabilities(
            engagement_model,
            X,
            default_label=ENGAGEMENT_AIR_CUT,
        )
        _raise_if_cancelled(cancel_callback)
        _emit_progress(
            progress_callback,
            "Running hierarchical stability classifier ...",
        )
        (
            stability_raw,
            stability_probs,
            stability_classes,
        ) = _predict_with_probabilities(
            stability_model,
            X,
            default_label=STABILITY_TRANSITION,
        )
        _raise_if_cancelled(cancel_callback)
        (
            preds,
            probs,
            class_labels,
            _engagement_decoded,
        ) = decode_hierarchical_predictions(
            engagement_predictions=engagement_raw,
            engagement_probabilities=engagement_probs,
            engagement_classes=engagement_classes,
            stability_predictions=stability_raw,
            stability_probabilities=stability_probs,
            stability_classes=stability_classes,
            bundle=bundle,
            cfg=cfg,
            step_duration_ms=(
                (float(step) / float(fs)) * 1000.0
                if fs and fs > 0
                else None
            ),
        )
        align_mode = str(
            windowing_contract.get("paint_alignment") or "center"
        )
        _emit_progress(
            progress_callback,
            "Painting hierarchical sample-wise labels ...",
        )
        labels_sample = _paint_labels_from_windows(
            preds=preds,
            windows=windows,
            n_samples=n,
            default_label=AIR_CUT_LABEL,
            align_mode=align_mode,
        )
        proba_sample = _paint_probabilities_from_windows(
            probs,
            windows,
            n,
            align_mode=align_mode,
        )
        do_boundary_snap = bool(cfg.seq_boundary_snap)
        if do_boundary_snap:
            _emit_progress(
                progress_callback,
                "Refining Air Cut/Cutting boundaries ...",
            )
            _raise_if_cancelled(cancel_callback)
            labels_sample = _refine_entry_exit_boundaries(
                labels=labels_sample,
                signal=main_signal,
                fs=fs,
                rpm=effective_rpm,
                step_samples=step,
                boundary_calibration=boundary_calibration,
                separate_entry_exit=False,
            )
        _raise_if_cancelled(cancel_callback)
        _emit_progress(progress_callback, "ML prelabeling finished.")
        if return_details:
            return {
                "labels": labels_sample,
                "proba": proba_sample,
                "proba_classes": class_labels,
                "model_id": _model_identifier(model_path, bundle),
                "model_type": model_type,
                "prediction_scope": prediction_scope,
                "effective_rpm": effective_rpm,
                "rpm_source": rpm_source,
                "window_samples": int(win),
                "step_samples": int(step),
                "runtime_performance": _runtime_performance(
                    window_count=int(len(windows)),
                    feature_count=int(X.shape[1]),
                ),
                "postprocessing": _effective_postprocessing_details(
                    cfg,
                    source=postprocessing_source,
                    step_duration_ms=step_duration_ms,
                    paint_alignment=align_mode,
                    force_boundary_snap=do_boundary_snap,
                ),
            }
        return labels_sample

    model = bundle.get("model")
    _force_serial_inference_if_needed(model)
    default_label = int(bundle.get("default_label", AIR_CUT_LABEL))
    _emit_progress(progress_callback, "Running ML classifier ...")
    _raise_if_cancelled(cancel_callback)
    raw_preds, probs, class_labels = _predict_with_probabilities(model, X, default_label=default_label)
    _raise_if_cancelled(cancel_callback)

    # Engagement gate: override non-engaged windows to Air-Cut before Viterbi.
    # The gate is deterministic and machine-calibrated; if no baseline exists
    # for the current machine, abort loudly rather than silently skip.
    engaged_mask: Optional[np.ndarray] = None
    if engagement_baseline is not None and len(raw_preds) > 0:
        _emit_progress(progress_callback, "Applying engagement gate ...")
        _raise_if_cancelled(cancel_callback)
        k_mad = float(getattr(cfg, "engagement_k_mad", 3.0))
        tpf_rms_guard_k_mad = float(
            getattr(cfg, "engagement_tpf_rms_guard_k_mad", 1.0)
        )
        adaptive_rms_enabled = bool(
            getattr(cfg, "engagement_adaptive_rms_enabled", True)
        )
        raw_preds, engaged_mask = apply_engagement_gate(
            raw_preds=raw_preds,
            windows=windows,
            signal=main_signal,
            fs=fs,
            rpm=effective_rpm,
            n_teeth=int(num_teeth),
            baseline=engagement_baseline,
            k_mad=k_mad,
            tpf_rms_guard_k_mad=tpf_rms_guard_k_mad,
            adaptive_rms_enabled=adaptive_rms_enabled,
        )
        # Pass the engagement override to Viterbi through the air-cut probabilities.
        off = ~engaged_mask
        if np.any(off) and probs.ndim == 2 and probs.shape[1] > 0:
            air_idx_arr = np.where(class_labels == int(AIR_CUT_LABEL))[0]
            if air_idx_arr.size:
                air_idx = int(air_idx_arr[0])
                probs[off, :] = 1e-6
                probs[off, air_idx] = 1.0 - 1e-6
                row_sum = np.sum(probs, axis=1, keepdims=True)
                probs = probs / np.where(row_sum <= 1e-12, 1.0, row_sum)
        n_overridden = int(np.sum(off))
        if n_overridden:
            print(
                f"   [GATE] Engagement override: {n_overridden}/{len(raw_preds)} windows "
                "marked as Air Cut "
                f"(machine='{machine_name}', k_mad={k_mad:.2f}, "
                f"tpf_rms_guard_k_mad={tpf_rms_guard_k_mad:.2f}, "
                f"adaptive_rms={adaptive_rms_enabled})."
            )
    # New bundles evaluate and infer with the same stored temporal semantics.
    # The historical environment override remains available only to legacy
    # bundles that predate an explicit contract.
    inference_mode = (
        "auto"
        if isinstance(bundle.get("windowing_contract"), dict)
        else _resolve_inference_mode()
    )
    force_seq_enabled = None
    force_snap_enabled = None
    force_align_mode = None
    if inference_mode == "rf_raw":
        force_seq_enabled = False
        force_snap_enabled = False
        force_align_mode = "start"
    elif inference_mode == "rf_seq":
        force_seq_enabled = True
        force_snap_enabled = False
        force_align_mode = "center"
    elif inference_mode == "rf_seq_snap":
        force_seq_enabled = True
        force_snap_enabled = True
        force_align_mode = "center"

    _emit_progress(progress_callback, "Decoding ML label sequence ...")
    _raise_if_cancelled(cancel_callback)
    preds = _decode_prediction_sequence(
        raw_preds=raw_preds,
        probs=probs,
        class_labels=class_labels,
        bundle=bundle,
        cfg=cfg,
        force_enabled=force_seq_enabled,
        step_duration_ms=(
            (float(step) / float(fs)) * 1000.0
            if fs and fs > 0
            else None
        ),
    )
    preds = _apply_prediction_scope_gate(
        preds,
        engaged_mask,
        prediction_scope,
    )
    probs, class_labels = _apply_prediction_scope_probabilities(
        probs,
        class_labels,
        engaged_mask,
        prediction_scope,
    )
    align_mode = force_align_mode or str(
        windowing_contract.get("paint_alignment") or "center"
    )
    _emit_progress(progress_callback, "Painting sample-wise labels ...")
    _raise_if_cancelled(cancel_callback)
    labels_sample = _paint_labels_from_windows(
        preds=preds,
        windows=windows,
        n_samples=n,
        default_label=int(bundle.get("default_label", AIR_CUT_LABEL)),
        align_mode=align_mode,
    )
    proba_sample = _paint_probabilities_from_windows(
        probs,
        windows,
        n,
        align_mode=align_mode,
    )
    if force_snap_enabled is None:
        do_boundary_snap = bool(_resolve_sequence_settings(cfg)["boundary_snap"])
    else:
        do_boundary_snap = bool(force_snap_enabled)
    if do_boundary_snap:
        _emit_progress(progress_callback, "Refining entry/exit boundaries ...")
        _raise_if_cancelled(cancel_callback)
        labels_sample = _refine_entry_exit_boundaries(
            labels=labels_sample,
            signal=main_signal,
            fs=fs,
            rpm=effective_rpm,
            step_samples=step,
            boundary_calibration=boundary_calibration,
            separate_entry_exit=(
                prediction_scope == TARGET_MODE_TRACK_AWARE_MULTICLASS
            ),
        )
    _raise_if_cancelled(cancel_callback)
    _emit_progress(progress_callback, "ML prelabeling finished.")
    if return_details:
        return {
            "labels": labels_sample,
            "proba": proba_sample,
            "proba_classes": class_labels,
            "model_id": _model_identifier(model_path, bundle),
            "model_type": model_type,
            "prediction_scope": prediction_scope,
            "effective_rpm": effective_rpm,
            "rpm_source": rpm_source,
            "window_samples": int(win),
            "step_samples": int(step),
            "runtime_performance": _runtime_performance(
                window_count=int(len(windows)),
                feature_count=int(X.shape[1]),
            ),
            "postprocessing": _effective_postprocessing_details(
                cfg,
                source=postprocessing_source,
                step_duration_ms=step_duration_ms,
                paint_alignment=align_mode,
                force_decode_enabled=force_seq_enabled,
                force_boundary_snap=do_boundary_snap,
            ),
        }
    return labels_sample


def _model_identifier(model_path: str, bundle: Dict) -> str:
    schema_hash = str(bundle.get("feature_schema_hash") or "")
    created = str(bundle.get("created_at") or "")
    base = os.path.basename(str(model_path or "ml_model"))
    suffix = f":{schema_hash}" if schema_hash else ""
    created_part = f":{created}" if created else ""
    return f"{base}{suffix}{created_part}"


def default_labels_dir() -> Optional[str]:
    candidates = [
        get_default_label_export_dir(),
        os.path.join(os.getcwd(), "exported_labels"),
    ]
    for c in candidates:
        if os.path.isdir(c):
            return c
    return None
