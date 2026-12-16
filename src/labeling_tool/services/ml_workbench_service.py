# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""UI-independent orchestration for the ML Workbench.

The terminal Workbench and the Qt ML page are clients of this module.  It
contains no Qt imports and never prompts for input, which keeps model
inspection, request validation, training, analysis, and approval testable
without a running GUI.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from functools import lru_cache
import csv
import glob
import json
import logging
import math
import os
import pickle
from pathlib import Path
import statistics
from typing import Any, Callable, Mapping, Sequence
import warnings

from labeling_tool import __version__
from labeling_tool.atomic_io import (
    atomic_write_bytes,
    atomic_write_json,
)
from labeling_tool.ml.feature_catalog import PRELABEL_FEATURE_NAMES
from labeling_tool.ml.labeling_ml import (
    DEFAULT_ML_MAX_WINDOW_SAMPLES,
    DEFAULT_ML_MIN_WINDOW_SAMPLES,
    DEFAULT_ML_STEP_RATIO,
    DEFAULT_ML_WINDOW_REVS,
    HIERARCHICAL_SOURCE_LABEL_IDS,
    LABEL_NAMES,
    MLConfig,
    STABILITY_ONLY_LABEL_IDS,
    TRACK_AWARE_LABEL_IDS,
    TARGET_MODE_HIERARCHICAL_2PLUS3,
    TARGET_MODE_LEGACY_MULTICLASS,
    TARGET_MODE_STABILITY_ONLY,
    TARGET_MODE_TRACK_AWARE_MULTICLASS,
    _majority_label,
    build_legacy_multiclass_training_targets,
    build_track_aware_training_targets,
    compute_window_params,
    normalize_target_mode,
    normalize_test_split_key,
    train_from_aas,
)
from labeling_tool.ml.model_gate import (
    ModelCompatibilityError,
    ModelTrustError,
    add_model_to_manifest,
    check_bundle_compatibility,
    collect_runtime_versions,
    compute_model_sha256,
    get_bundle_compatibility_problems,
    get_bundle_compatibility_warnings,
    is_model_trusted,
    remove_model_from_manifest,
)
from labeling_tool.ml.model_registry import (
    get_ml_model_path,
    get_ml_model_paths_by_machine,
    get_models_dir,
    set_ml_model_path,
    set_ml_model_path_for_machine,
)
from labeling_tool.ml.model_reporting import (
    write_model_evaluation_reports,
)
from labeling_tool.ml.training_selection import (
    FILE_ELIGIBILITY_ALL,
    FILE_ELIGIBILITY_POLICIES,
    FILE_ELIGIBILITY_RELEVANT_AND_USABLE,
    normalize_file_eligibility,
    normalize_training_labeler_ids,
    select_training_label_sets,
)
from labeling_tool.core.data_utils import (
    get_sample_rate,
    get_spindle_speed,
    set_machine_default_value,
)
from labeling_tool.runtime_config import (
    get_machine_default_sample_rate_hz,
    is_developer_mode,
)
from labeling_tool.services.machine_identity import (
    annotation_machine_scope,
    annotation_machine_name,
    annotation_matches_machine_scopes,
    annotation_project_id,
    annotation_project_key,
    annotation_project_name,
    bundle_machine_scopes,
    machine_scope_key,
    machine_slug,
    normalize_machine_scope,
    normalize_machine_scopes,
    project_key_from_machine_scope,
    project_machine_scope,
)
from labeling_tool.services.project_machine_config import (
    machine_settings_for_project_folder,
)
from labeling_tool.io.annotation_json import (
    load_flat_labels_from_annotation_json,
    load_label_tracks_from_annotation_json,
)
from labeling_tool.io.data_exchange_json import (
    DataExchangeValidationError,
    read_data_exchange_json,
)


REQUEST_SCHEMA_VERSION = 1
RUN_RECORD_SCHEMA_VERSION = 1
SUPPORTED_TARGET_MODES = (
    TARGET_MODE_HIERARCHICAL_2PLUS3,
    TARGET_MODE_TRACK_AWARE_MULTICLASS,
    TARGET_MODE_STABILITY_ONLY,
    TARGET_MODE_LEGACY_MULTICLASS,
)
DEFAULT_SCORINGS = ("balanced_accuracy", "f1_macro")
PREDICTION_SPACING_MODE_OVERLAP = "overlap"
PREDICTION_SPACING_MODE_FIXED_MS = "fixed_ms"
DEFAULT_PREDICTION_SPACING_MS = 5.0
DEFAULT_PROBABILITY_SMOOTHING_WINDOWS = 3
DEFAULT_MINIMUM_RUN_WINDOWS = 2
SEQUENCE_DECODING_MODES = ("viterbi", "smooth", "off")
MIN_MACHINE_FILES = 4
MIN_MACHINE_FILES_PER_CLASS = 2
MIN_MACHINE_WINDOWS_PER_CLASS = 20
SAMPLE_RATE_PERSISTENCE_RUN = "run_only"
SAMPLE_RATE_PERSISTENCE_MACHINE_DEFAULT = "machine_default"
SAMPLE_RATE_SOURCE_CONFIRMED_RUN = "training_confirmed_run_default"
SAMPLE_RATE_SOURCE_CONFIRMED_MACHINE_DEFAULT = (
    "training_confirmed_machine_default"
)
SAMPLE_RATE_SUGGESTION_SOURCE_METADATA_DEFAULT = (
    "measurement_metadata_default"
)
logger = logging.getLogger(__name__)


class WorkbenchValidationError(ValueError):
    """Raised when a Workbench request is incomplete or unsafe to run."""


def _read_training_annotation(path: str) -> dict[str, Any]:
    """Return the common native-shaped view of any supported annotation."""

    try:
        return read_data_exchange_json(path).as_annotation_data()
    except DataExchangeValidationError:
        # The audit historically accepts metadata-only draft JSONs so users
        # can see which required fields are still missing. Keep that diagnostic
        # path while routing every complete annotation through the adapter.
        with open(path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        if not isinstance(payload, dict):
            raise DataExchangeValidationError(
                f"{path}: top-level annotation JSON is not an object"
            )
        return payload


@dataclass(frozen=True)
class WindowingSettings:
    """Validated feature-window controls shared by every GUI algorithm."""

    window_revs: float = DEFAULT_ML_WINDOW_REVS
    min_window_samples: int = DEFAULT_ML_MIN_WINDOW_SAMPLES
    max_window_samples: int = DEFAULT_ML_MAX_WINDOW_SAMPLES
    overlap_percent: float = (1.0 - DEFAULT_ML_STEP_RATIO) * 100.0
    prediction_spacing_mode: str = PREDICTION_SPACING_MODE_OVERLAP
    prediction_spacing_ms: float = DEFAULT_PREDICTION_SPACING_MS

    @property
    def step_ratio(self) -> float:
        """Return the hop/window ratio expected by :class:`MLConfig`."""

        return 1.0 - (self.overlap_percent / 100.0)

    @property
    def target_step_duration_ms(self) -> float | None:
        """Return the fixed hop requested by the user, when active."""

        if self.prediction_spacing_mode == PREDICTION_SPACING_MODE_FIXED_MS:
            return self.prediction_spacing_ms
        return None


@dataclass(frozen=True)
class TemporalPostprocessingSettings:
    """Validated temporal-decoding controls shared by RF and SVM."""

    sequence_decoding_mode: str = "viterbi"
    probability_smoothing_windows: int = (
        DEFAULT_PROBABILITY_SMOOTHING_WINDOWS
    )
    minimum_decoded_run_ms: float | None = None

    @property
    def enabled(self) -> bool:
        """Whether smoothing, decoding rules, and run cleanup are active."""

        return self.sequence_decoding_mode != "off"


@dataclass(frozen=True)
class WindowGeometry:
    """Effective geometry for one sample-rate/RPM combination."""

    sample_rate_hz: float
    rpm: float | None
    requested_window_samples: float
    window_samples: int
    step_samples: int
    window_duration_ms: float
    step_duration_ms: float
    effective_revolutions: float | None
    effective_overlap_percent: float
    clamp: str | None
    requested_step_duration_ms: float | None = None
    step_clamped_to_window: bool = False


@dataclass(frozen=True)
class TemporalResolution:
    """Effective temporal behaviour for one measurement geometry."""

    sequence_decoding_mode: str
    probability_smoothing_windows: int
    minimum_run_windows: int
    minimum_decoded_run_duration_ms: float
    evidence_support_duration_ms: float


@dataclass(frozen=True)
class TrainingWindowGeometryAudit:
    """Aggregate effective window geometry across audited label files."""

    files_evaluated: int
    requested_revolutions: float
    requested_overlap_percent: float
    window_samples_min: int
    window_samples_median: float
    window_samples_max: int
    window_duration_ms_min: float
    window_duration_ms_median: float
    window_duration_ms_max: float
    step_duration_ms_min: float
    step_duration_ms_median: float
    step_duration_ms_max: float
    effective_revolutions_min: float
    effective_revolutions_median: float
    effective_revolutions_max: float
    minimum_clamped_files: int
    maximum_clamped_files: int
    prediction_spacing_mode: str = PREDICTION_SPACING_MODE_OVERLAP
    requested_prediction_spacing_ms: float | None = None
    step_clamped_files: int = 0
    sequence_decoding_mode: str = "viterbi"
    probability_smoothing_windows: int = (
        DEFAULT_PROBABILITY_SMOOTHING_WINDOWS
    )
    minimum_decoded_run_ms_requested: float | None = None
    minimum_decoded_run_ms_min: float = 0.0
    minimum_decoded_run_ms_median: float = 0.0
    minimum_decoded_run_ms_max: float = 0.0
    evidence_support_ms_min: float = 0.0
    evidence_support_ms_median: float = 0.0
    evidence_support_ms_max: float = 0.0


def normalize_windowing_settings(
    *,
    window_revs: Any = DEFAULT_ML_WINDOW_REVS,
    min_window_samples: Any = DEFAULT_ML_MIN_WINDOW_SAMPLES,
    max_window_samples: Any = DEFAULT_ML_MAX_WINDOW_SAMPLES,
    overlap_percent: Any = (1.0 - DEFAULT_ML_STEP_RATIO) * 100.0,
    prediction_spacing_mode: Any = PREDICTION_SPACING_MODE_OVERLAP,
    prediction_spacing_ms: Any = DEFAULT_PREDICTION_SPACING_MS,
) -> WindowingSettings:
    """Validate user-facing window controls and return canonical values."""

    try:
        revolutions = float(window_revs)
        minimum_numeric = float(min_window_samples)
        maximum_numeric = float(max_window_samples)
        overlap = float(overlap_percent)
        fixed_spacing_ms = float(prediction_spacing_ms)
    except (TypeError, ValueError) as exc:
        raise WorkbenchValidationError(
            "Windowing values must be numeric."
        ) from exc
    if not all(
        math.isfinite(value)
        for value in (
            revolutions,
            minimum_numeric,
            maximum_numeric,
            overlap,
            fixed_spacing_ms,
        )
    ):
        raise WorkbenchValidationError(
            "Windowing values must be finite."
        )
    if not minimum_numeric.is_integer() or not maximum_numeric.is_integer():
        raise WorkbenchValidationError(
            "Minimum and maximum window sizes must be whole sample counts."
        )
    minimum = int(minimum_numeric)
    maximum = int(maximum_numeric)
    if not 0.25 <= revolutions <= 64.0:
        raise WorkbenchValidationError(
            "Window length must be between 0.25 and 64 revolutions."
        )
    if not 64 <= minimum <= 1_048_576:
        raise WorkbenchValidationError(
            "Minimum window size must be between 64 and 1,048,576 samples."
        )
    if not 64 <= maximum <= 1_048_576:
        raise WorkbenchValidationError(
            "Maximum window size must be between 64 and 1,048,576 samples."
        )
    if maximum < minimum:
        raise WorkbenchValidationError(
            "Maximum window size must be at least the minimum window size."
        )
    if not 0.0 <= overlap <= 90.0:
        raise WorkbenchValidationError(
            "Window overlap must be between 0 and 90 percent."
        )
    spacing_mode = str(prediction_spacing_mode or "").strip().lower()
    if spacing_mode in {"fixed", "time", "milliseconds", "ms"}:
        spacing_mode = PREDICTION_SPACING_MODE_FIXED_MS
    if spacing_mode not in {
        PREDICTION_SPACING_MODE_OVERLAP,
        PREDICTION_SPACING_MODE_FIXED_MS,
    }:
        raise WorkbenchValidationError(
            "Prediction spacing mode must be overlap or fixed milliseconds."
        )
    if not 0.1 <= fixed_spacing_ms <= 60_000.0:
        raise WorkbenchValidationError(
            "Fixed prediction spacing must be between 0.1 and 60,000 ms."
        )
    return WindowingSettings(
        window_revs=revolutions,
        min_window_samples=minimum,
        max_window_samples=maximum,
        overlap_percent=overlap,
        prediction_spacing_mode=spacing_mode,
        prediction_spacing_ms=fixed_spacing_ms,
    )


def normalize_temporal_postprocessing_settings(
    *,
    sequence_decoding_mode: Any = "viterbi",
    probability_smoothing_windows: Any = (
        DEFAULT_PROBABILITY_SMOOTHING_WINDOWS
    ),
    minimum_decoded_run_ms: Any = None,
) -> TemporalPostprocessingSettings:
    """Validate reader-facing temporal post-processing controls."""

    mode = str(sequence_decoding_mode or "off").strip().lower()
    if mode not in SEQUENCE_DECODING_MODES:
        raise WorkbenchValidationError(
            "Sequence decoding mode must be Viterbi, smoothed argmax, or off."
        )
    try:
        smoothing_numeric = float(probability_smoothing_windows)
    except (TypeError, ValueError) as exc:
        raise WorkbenchValidationError(
            "Probability smoothing must be an odd window count."
        ) from exc
    if not math.isfinite(smoothing_numeric) or not smoothing_numeric.is_integer():
        raise WorkbenchValidationError(
            "Probability smoothing must be an odd whole window count."
        )
    smoothing_windows = int(smoothing_numeric)
    if (
        smoothing_windows < 1
        or smoothing_windows > 99
        or smoothing_windows % 2 == 0
    ):
        raise WorkbenchValidationError(
            "Probability smoothing must be an odd value from 1 to 99."
        )
    empty_minimum = (
        minimum_decoded_run_ms is None
        or (
            isinstance(minimum_decoded_run_ms, str)
            and not minimum_decoded_run_ms.strip()
        )
    )
    if empty_minimum:
        minimum_duration = None
    else:
        try:
            minimum_duration = float(minimum_decoded_run_ms)
        except (TypeError, ValueError) as exc:
            raise WorkbenchValidationError(
                "Minimum decoded run must be a duration in milliseconds."
            ) from exc
        if minimum_duration == 0.0:
            minimum_duration = None
        elif (
            not math.isfinite(minimum_duration)
            or not 0.1 <= minimum_duration <= 60_000.0
        ):
            raise WorkbenchValidationError(
                "Minimum decoded run must be between 0.1 and 60,000 ms."
            )
    return TemporalPostprocessingSettings(
        sequence_decoding_mode=mode,
        probability_smoothing_windows=smoothing_windows,
        minimum_decoded_run_ms=minimum_duration,
    )


def describe_window_geometry(
    *,
    sample_rate_hz: Any,
    rpm: Any,
    window_revs: Any = DEFAULT_ML_WINDOW_REVS,
    min_window_samples: Any = DEFAULT_ML_MIN_WINDOW_SAMPLES,
    max_window_samples: Any = DEFAULT_ML_MAX_WINDOW_SAMPLES,
    overlap_percent: Any = (1.0 - DEFAULT_ML_STEP_RATIO) * 100.0,
    prediction_spacing_mode: Any = PREDICTION_SPACING_MODE_OVERLAP,
    prediction_spacing_ms: Any = DEFAULT_PREDICTION_SPACING_MS,
) -> WindowGeometry:
    """Calculate the exact window/hop used for one measurement context."""

    settings = normalize_windowing_settings(
        window_revs=window_revs,
        min_window_samples=min_window_samples,
        max_window_samples=max_window_samples,
        overlap_percent=overlap_percent,
        prediction_spacing_mode=prediction_spacing_mode,
        prediction_spacing_ms=prediction_spacing_ms,
    )
    try:
        sample_rate = float(sample_rate_hz)
    except (TypeError, ValueError) as exc:
        raise WorkbenchValidationError(
            "Sample rate must be a positive number."
        ) from exc
    if not math.isfinite(sample_rate) or sample_rate <= 0:
        raise WorkbenchValidationError(
            "Sample rate must be a positive number."
        )
    try:
        rpm_value = float(rpm)
    except (TypeError, ValueError):
        rpm_value = 0.0
    if not math.isfinite(rpm_value) or rpm_value <= 0:
        rpm_value = 0.0

    requested_samples = (
        (60.0 / rpm_value) * settings.window_revs * sample_rate
        if rpm_value > 0
        else sample_rate * 0.2
    )
    cfg = MLConfig(
        window_revs=settings.window_revs,
        min_window_samples=settings.min_window_samples,
        max_window_samples=settings.max_window_samples,
        step_ratio=settings.step_ratio,
        target_step_duration_ms=settings.target_step_duration_ms,
    )
    window_samples, step_samples = compute_window_params(
        sample_rate,
        rpm_value,
        cfg,
    )
    discrete_requested = int(requested_samples)
    if discrete_requested < settings.min_window_samples:
        clamp = "minimum"
    elif discrete_requested > settings.max_window_samples:
        clamp = "maximum"
    else:
        clamp = None
    effective_revolutions = (
        (window_samples / sample_rate) * (rpm_value / 60.0)
        if rpm_value > 0
        else None
    )
    return WindowGeometry(
        sample_rate_hz=sample_rate,
        rpm=rpm_value or None,
        requested_window_samples=requested_samples,
        window_samples=int(window_samples),
        step_samples=int(step_samples),
        window_duration_ms=(window_samples / sample_rate) * 1000.0,
        step_duration_ms=(step_samples / sample_rate) * 1000.0,
        effective_revolutions=effective_revolutions,
        effective_overlap_percent=(
            100.0 * (1.0 - (step_samples / window_samples))
        ),
        clamp=clamp,
        requested_step_duration_ms=settings.target_step_duration_ms,
        step_clamped_to_window=(
            settings.target_step_duration_ms is not None
            and (
                sample_rate
                * settings.target_step_duration_ms
                / 1000.0
            )
            > window_samples
        ),
    )


def describe_temporal_resolution(
    geometry: WindowGeometry,
    *,
    sequence_decoding_mode: Any = "viterbi",
    probability_smoothing_windows: Any = (
        DEFAULT_PROBABILITY_SMOOTHING_WINDOWS
    ),
    minimum_decoded_run_ms: Any = None,
    fallback_minimum_run_windows: int = DEFAULT_MINIMUM_RUN_WINDOWS,
) -> TemporalResolution:
    """Calculate the effective temporal context on one prediction grid."""

    settings = normalize_temporal_postprocessing_settings(
        sequence_decoding_mode=sequence_decoding_mode,
        probability_smoothing_windows=probability_smoothing_windows,
        minimum_decoded_run_ms=minimum_decoded_run_ms,
    )
    step_duration_ms = float(geometry.step_duration_ms)
    if settings.enabled:
        smoothing_windows = settings.probability_smoothing_windows
        if settings.minimum_decoded_run_ms is None:
            minimum_run_windows = max(
                1,
                int(fallback_minimum_run_windows),
            )
        else:
            minimum_run_windows = max(
                1,
                int(
                    math.ceil(
                        (
                            settings.minimum_decoded_run_ms
                            / step_duration_ms
                        )
                        - 1e-12
                    )
                ),
            )
    else:
        # With sequence processing disabled, each raw classifier result may
        # occupy one prediction interval.
        smoothing_windows = 1
        minimum_run_windows = 1
    return TemporalResolution(
        sequence_decoding_mode=settings.sequence_decoding_mode,
        probability_smoothing_windows=smoothing_windows,
        minimum_run_windows=minimum_run_windows,
        minimum_decoded_run_duration_ms=(
            minimum_run_windows * step_duration_ms
        ),
        evidence_support_duration_ms=(
            float(geometry.window_duration_ms)
            + (smoothing_windows - 1) * step_duration_ms
        ),
    )


@dataclass(frozen=True)
class ModelSummary:
    """Reader-facing state for one model candidate."""

    name: str
    path: str
    created_text: str
    created_ts: float
    target_mode: str
    feature_count: int
    feature_schema_version: int | None
    trusted: bool
    active: bool
    compatible: bool
    status: str
    compatibility_error: str | None = None
    compatibility_warning: str | None = None
    load_error: str | None = None
    machine_scope: str = "global"
    machine_scopes: tuple[str, ...] = ()
    active_scopes: tuple[str, ...] = ()


@dataclass(frozen=True)
class ModelDetails:
    """Metadata and evaluation content displayed by the ML page."""

    summary: ModelSummary
    model_type: str
    trained_label_ids: tuple[int, ...]
    feature_names: tuple[str, ...]
    runtime_versions: Mapping[str, Any]
    validation_metrics: Mapping[str, Any]
    test_evaluation: Mapping[str, Any]
    dataset: Mapping[str, Any]
    split_manifest: Mapping[str, Any]
    config: Mapping[str, Any]
    rf_training: Mapping[str, Any]
    classifier_training: Mapping[str, Any] = field(default_factory=dict)
    class_mappings: Mapping[str, Any] = field(default_factory=dict)
    feature_importances: Mapping[str, Any] = field(default_factory=dict)
    permutation_importances: Mapping[str, Any] = field(default_factory=dict)
    analysis_feature_sources: Mapping[str, Any] = field(default_factory=dict)
    validation_split: Mapping[str, Any] = field(default_factory=dict)
    dataset_audit: Mapping[str, Any] = field(default_factory=dict)
    baseline_comparison: Mapping[str, Any] = field(default_factory=dict)
    run_record_path: str | None = None
    approval_gate: Mapping[str, Any] = field(default_factory=dict)
    training_run: Mapping[str, Any] = field(default_factory=dict)
    inference_benchmark: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class UnresolvedSampleRateGroup:
    """Selected training inputs that need one machine-level sample rate."""

    machine_slug: str
    machine_name: str
    selected_label_sets: int
    unique_measurements: int
    label_files: tuple[str, ...]
    suggested_sample_rate_hz: float | None
    suggestion_source: str


@dataclass(frozen=True)
class TrainingSampleRateResolution:
    """Explicit user confirmation of a sample rate for one machine."""

    machine_slug: str
    machine_name: str
    sample_rate_hz: float
    source: str
    persistence: str
    confirmed: bool
    confirmed_at_utc: str
    suggestion_source: str | None = None
    suggested_sample_rate_hz: float | None = None

    @classmethod
    def from_payload(
        cls,
        payload: Mapping[str, Any],
    ) -> "TrainingSampleRateResolution":
        return cls(
            machine_slug=str(payload.get("machine_slug") or ""),
            machine_name=str(payload.get("machine_name") or ""),
            sample_rate_hz=float(payload.get("sample_rate_hz") or 0.0),
            source=str(payload.get("source") or ""),
            persistence=str(payload.get("persistence") or ""),
            confirmed=bool(payload.get("confirmed", False)),
            confirmed_at_utc=str(payload.get("confirmed_at_utc") or ""),
            suggestion_source=(
                str(payload.get("suggestion_source"))
                if payload.get("suggestion_source") not in (None, "")
                else None
            ),
            suggested_sample_rate_hz=(
                float(payload.get("suggested_sample_rate_hz"))
                if payload.get("suggested_sample_rate_hz") not in (None, "")
                else None
            ),
        )


@dataclass(frozen=True)
class TrainingRequest:
    """Complete, JSON-serializable input for a training run."""

    labels_dir: str
    data_dir: str
    model_path: str
    model_type: str
    target_mode: str
    quick_defaults: bool
    config: Mapping[str, Any]
    val_ratio: float
    seed: int
    limit_files: int | None
    run_analysis_after_training: bool = True
    machine_scope: str = "global"
    machine_scopes: tuple[str, ...] = ()
    file_eligibility: str = FILE_ELIGIBILITY_ALL
    labeler_ids: tuple[str, ...] = ()
    sample_rate_resolutions: tuple[TrainingSampleRateResolution, ...] = ()
    global_baseline_path: str | None = None
    schema_version: int = REQUEST_SCHEMA_VERSION
    operation: str = "train"

    def to_payload(self) -> dict[str, Any]:
        return _json_safe_dataclass(self)

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "TrainingRequest":
        data = _request_body(payload, expected_operation="train")
        return cls(
            labels_dir=str(data.get("labels_dir") or ""),
            data_dir=str(data.get("data_dir") or ""),
            model_path=str(data.get("model_path") or ""),
            model_type=str(data.get("model_type") or "rf_only"),
            target_mode=normalize_target_mode(data.get("target_mode")),
            quick_defaults=bool(data.get("quick_defaults", True)),
            config=dict(data.get("config") or {}),
            val_ratio=float(data.get("val_ratio", 0.2)),
            seed=int(data.get("seed", 7)),
            limit_files=_optional_positive_int(data.get("limit_files")),
            run_analysis_after_training=bool(data.get("run_analysis_after_training", True)),
            machine_scope=machine_scope_key(
                normalize_machine_scopes(
                    data.get("machine_scopes"),
                    legacy_scope=data.get("machine_scope"),
                )
            ),
            machine_scopes=normalize_machine_scopes(
                data.get("machine_scopes"),
                legacy_scope=data.get("machine_scope"),
            ),
            # Requests created before this option existed trained on every
            # annotation. Preserve that meaning when the field is absent.
            file_eligibility=normalize_file_eligibility(
                data.get("file_eligibility"),
                default=FILE_ELIGIBILITY_ALL,
            ),
            labeler_ids=normalize_training_labeler_ids(
                data.get("labeler_ids")
            ),
            sample_rate_resolutions=tuple(
                TrainingSampleRateResolution.from_payload(item)
                for item in data.get("sample_rate_resolutions") or ()
                if isinstance(item, Mapping)
            ),
            global_baseline_path=(
                str(data.get("global_baseline_path"))
                if data.get("global_baseline_path")
                else None
            ),
            schema_version=int(data.get("schema_version", REQUEST_SCHEMA_VERSION)),
        )


@dataclass(frozen=True)
class PermutationImportanceRequest:
    """Complete input for reconstructing data and calculating importance."""

    model_path: str
    labels_dir: str
    data_dir: str
    output_path: str
    scorings: tuple[str, ...] = DEFAULT_SCORINGS
    n_repeats: int = 10
    max_eval_windows: int = 0
    evaluation_mode: str = "test"
    val_ratio: float | None = None
    seed: int | None = None
    limit_files: int | None = None
    hierarchical_component: str | None = None
    machine_scope: str = "global"
    machine_scopes: tuple[str, ...] = ()
    schema_version: int = REQUEST_SCHEMA_VERSION
    operation: str = "permutation_importance"

    def to_payload(self) -> dict[str, Any]:
        return _json_safe_dataclass(self)

    @classmethod
    def from_payload(
        cls,
        payload: Mapping[str, Any],
    ) -> "PermutationImportanceRequest":
        data = _request_body(payload, expected_operation="permutation_importance")
        val_ratio_raw = data.get("val_ratio")
        seed_raw = data.get("seed")
        component_raw = data.get("hierarchical_component")
        return cls(
            model_path=str(data.get("model_path") or ""),
            labels_dir=str(data.get("labels_dir") or ""),
            data_dir=str(data.get("data_dir") or ""),
            output_path=str(data.get("output_path") or ""),
            scorings=tuple(str(value) for value in data.get("scorings") or DEFAULT_SCORINGS),
            n_repeats=int(data.get("n_repeats", 10)),
            max_eval_windows=int(data.get("max_eval_windows", 0)),
            # Preserve the former validation semantics for old serialized
            # requests that predate an explicit evaluation mode. Newly built
            # requests default to the stored independent test split.
            evaluation_mode=str(data.get("evaluation_mode") or "validation"),
            val_ratio=None if val_ratio_raw is None else float(val_ratio_raw),
            seed=None if seed_raw is None else int(seed_raw),
            limit_files=_optional_positive_int(data.get("limit_files")),
            hierarchical_component=(
                None if component_raw in (None, "", "auto") else str(component_raw)
            ),
            machine_scope=machine_scope_key(
                normalize_machine_scopes(
                    data.get("machine_scopes"),
                    legacy_scope=data.get("machine_scope"),
                )
            ),
            machine_scopes=normalize_machine_scopes(
                data.get("machine_scopes"),
                legacy_scope=data.get("machine_scope"),
            ),
            schema_version=int(data.get("schema_version", REQUEST_SCHEMA_VERSION)),
        )


@dataclass(frozen=True)
class TrainingResult:
    model_path: str
    metrics_path: str | None
    report_path: str | None
    validation_metrics: Mapping[str, Any]
    warning: str | None = None
    dataset_audit: Mapping[str, Any] = field(default_factory=dict)
    baseline_comparison: Mapping[str, Any] = field(default_factory=dict)

    def to_payload(self) -> dict[str, Any]:
        return _json_safe_dataclass(self)


@dataclass(frozen=True)
class TrainingDataAudit:
    """Fast preflight estimate for a global or machine-scoped training run."""

    machine_scope: str
    machine_scopes: tuple[str, ...]
    scanned_label_files: int
    matched_label_files: int
    estimated_windows: int
    class_window_counts: Mapping[str, int]
    class_file_counts: Mapping[str, int]
    warnings: tuple[str, ...]
    window_geometry: TrainingWindowGeometryAudit | None = None
    file_eligibility: str = FILE_ELIGIBILITY_ALL
    selected_labeler_ids: tuple[str, ...] = ()
    labeler_ids_used: tuple[str, ...] = ()
    excluded_by_file_eligibility: int = 0
    excluded_by_labeler: int = 0
    duplicate_measurements: int = 0
    selected_label_sets: int = 0
    unique_measurements: int = 0
    unresolved_sample_rate_groups: tuple[
        UnresolvedSampleRateGroup,
        ...,
    ] = ()

    def to_payload(self) -> dict[str, Any]:
        return _json_safe_dataclass(self)


@dataclass(frozen=True)
class TrainingMachineOption:
    """One machine discovered from saved annotation metadata."""

    slug: str
    display_name: str
    label_file_count: int
    project_key: str = ""


@dataclass(frozen=True)
class TrainingLabelerOption:
    """One labeler discovered from saved annotation label sets."""

    labeler_id: str
    label_file_count: int


@dataclass(frozen=True)
class PermutationImportanceResult:
    model_path: str
    output_path: str
    analysis_component: str | None
    scorings: tuple[str, ...]
    baseline_scores: Mapping[str, float]
    rows: tuple[Mapping[str, Any], ...]
    dataset_summary: Mapping[str, Any]

    def to_payload(self) -> dict[str, Any]:
        return _json_safe_dataclass(self)


ProgressCallback = Callable[[str, str, float | None], None]


def _json_safe_dataclass(value: Any) -> dict[str, Any]:
    payload = asdict(value)
    return {str(key): item for key, item in payload.items()}


def _request_body(
    payload: Mapping[str, Any],
    *,
    expected_operation: str,
) -> Mapping[str, Any]:
    operation = str(payload.get("operation") or "")
    if operation != expected_operation:
        raise WorkbenchValidationError(
            f"Expected operation '{expected_operation}', got '{operation or '-'}'."
        )
    schema_version = int(payload.get("schema_version", REQUEST_SCHEMA_VERSION))
    if schema_version != REQUEST_SCHEMA_VERSION:
        raise WorkbenchValidationError(
            f"Unsupported ML request schema version: {schema_version}."
        )
    return payload


def _optional_positive_int(value: Any) -> int | None:
    if value in (None, "", 0, "0"):
        return None
    parsed = int(value)
    return parsed if parsed > 0 else None


def build_training_sample_rate_resolution(
    group: UnresolvedSampleRateGroup,
    *,
    sample_rate_hz: Any,
    persistence: str,
    confirmed_at_utc: str | None = None,
) -> TrainingSampleRateResolution:
    """Build a normalized, auditable confirmation returned by the GUI."""

    persistence_value = str(persistence or "").strip().lower()
    if persistence_value not in {
        SAMPLE_RATE_PERSISTENCE_RUN,
        SAMPLE_RATE_PERSISTENCE_MACHINE_DEFAULT,
    }:
        raise WorkbenchValidationError(
            f"Unsupported sample-rate persistence: {persistence!r}."
        )
    if (
        persistence_value == SAMPLE_RATE_PERSISTENCE_MACHINE_DEFAULT
        and not group.machine_slug
    ):
        raise WorkbenchValidationError(
            "A sample rate cannot be saved as a machine default until the "
            "machine identity is known."
        )
    try:
        rate = float(sample_rate_hz)
    except (TypeError, ValueError) as exc:
        raise WorkbenchValidationError(
            "Confirmed sample rates must be numeric."
        ) from exc
    if not math.isfinite(rate) or rate <= 0.0:
        raise WorkbenchValidationError(
            "Confirmed sample rates must be finite and greater than zero."
        )
    source = (
        SAMPLE_RATE_SOURCE_CONFIRMED_MACHINE_DEFAULT
        if persistence_value == SAMPLE_RATE_PERSISTENCE_MACHINE_DEFAULT
        else SAMPLE_RATE_SOURCE_CONFIRMED_RUN
    )
    return TrainingSampleRateResolution(
        machine_slug=str(group.machine_slug),
        machine_name=str(group.machine_name),
        sample_rate_hz=rate,
        source=source,
        persistence=persistence_value,
        confirmed=True,
        confirmed_at_utc=(
            str(confirmed_at_utc)
            if confirmed_at_utc
            else datetime.now(timezone.utc).isoformat()
        ),
        suggestion_source=str(group.suggestion_source),
        suggested_sample_rate_hz=group.suggested_sample_rate_hz,
    )


def _validated_sample_rate_resolutions(
    values: Sequence[TrainingSampleRateResolution],
) -> tuple[TrainingSampleRateResolution, ...]:
    """Validate confirmations without altering their recorded provenance."""

    normalized: list[TrainingSampleRateResolution] = []
    seen_keys: set[str] = set()
    for value in values:
        if not isinstance(value, TrainingSampleRateResolution):
            raise WorkbenchValidationError(
                "Sample-rate resolutions must use the training request schema."
            )
        normalized_scope = normalize_machine_scope(value.machine_slug)
        expected_slug = machine_slug(value.machine_name)
        scope_machine_slug = normalized_scope.rsplit("/", 1)[-1]
        if (
            normalized_scope == "global"
            or expected_slug != scope_machine_slug
        ):
            raise WorkbenchValidationError(
                "Sample-rate resolution machine metadata is inconsistent for "
                f"{value.machine_name or 'Unknown machine'}."
            )
        lookup_key = normalized_scope or "__unknown_machine__"
        if lookup_key in seen_keys:
            raise WorkbenchValidationError(
                "Only one confirmed sample rate is allowed per machine."
            )
        seen_keys.add(lookup_key)
        confirmation_text = str(value.confirmed_at_utc).strip()
        if not value.confirmed or not confirmation_text:
            raise WorkbenchValidationError(
                "Every proposed sample rate must be explicitly confirmed "
                "before training."
            )
        try:
            confirmation_time = datetime.fromisoformat(
                confirmation_text.replace("Z", "+00:00")
            )
        except ValueError as exc:
            raise WorkbenchValidationError(
                "Sample-rate confirmation times must use ISO 8601."
            ) from exc
        if confirmation_time.tzinfo is None:
            raise WorkbenchValidationError(
                "Sample-rate confirmation times must include a timezone."
            )
        try:
            sample_rate = float(value.sample_rate_hz)
        except (TypeError, ValueError) as exc:
            raise WorkbenchValidationError(
                "Confirmed sample rates must be numeric."
            ) from exc
        if not math.isfinite(sample_rate) or sample_rate <= 0.0:
            raise WorkbenchValidationError(
                "Confirmed sample rates must be finite and greater than zero."
            )
        expected_source = (
            SAMPLE_RATE_SOURCE_CONFIRMED_MACHINE_DEFAULT
            if value.persistence == SAMPLE_RATE_PERSISTENCE_MACHINE_DEFAULT
            else SAMPLE_RATE_SOURCE_CONFIRMED_RUN
            if value.persistence == SAMPLE_RATE_PERSISTENCE_RUN
            else None
        )
        if expected_source is None or value.source != expected_source:
            raise WorkbenchValidationError(
                "Sample-rate persistence and provenance do not match."
            )
        if (
            value.persistence == SAMPLE_RATE_PERSISTENCE_MACHINE_DEFAULT
            and not value.machine_slug
        ):
            raise WorkbenchValidationError(
                "Unknown machines cannot receive a permanent machine default."
            )
        normalized.append(value)
    return tuple(sorted(normalized, key=lambda item: item.machine_slug))


def persist_training_sample_rate_resolutions(
    values: Sequence[TrainingSampleRateResolution],
) -> tuple[Mapping[str, Any], ...]:
    """Save requested per-machine defaults and return their write records."""

    resolutions = _validated_sample_rate_resolutions(values)
    results: list[Mapping[str, Any]] = []
    for resolution in resolutions:
        if (
            resolution.persistence
            != SAMPLE_RATE_PERSISTENCE_MACHINE_DEFAULT
        ):
            continue
        results.append(
            set_machine_default_value(
                resolution.machine_name,
                "sample_rate",
                float(resolution.sample_rate_hz),
                **(
                    {
                        "project_key": project_key_from_machine_scope(
                            resolution.machine_slug
                        )
                    }
                    if project_key_from_machine_scope(
                        resolution.machine_slug
                    )
                    else {}
                ),
            )
        )
    return tuple(results)


def _normalized_path(path: str | os.PathLike[str]) -> str:
    return str(Path(path).expanduser().resolve(strict=False))


def _require_existing_directory(path: str, label: str) -> str:
    normalized = _normalized_path(path)
    if not os.path.isdir(normalized):
        raise WorkbenchValidationError(f"{label} does not exist: {normalized}")
    return normalized


def _require_model_path(path: str) -> str:
    normalized = _normalized_path(path)
    if not normalized.lower().endswith(".pkl"):
        raise WorkbenchValidationError("The model output must use the .pkl extension.")
    parent = os.path.dirname(normalized)
    if not os.path.isdir(parent):
        raise WorkbenchValidationError(f"Model output directory does not exist: {parent}")
    return normalized


def _read_bundle(
    model_path: str,
    *,
    allow_untrusted: bool,
) -> dict[str, Any]:
    normalized = _normalized_path(model_path)
    if not os.path.isfile(normalized):
        raise FileNotFoundError(f"Model not found: {normalized}")
    if not allow_untrusted and not is_model_trusted(normalized):
        if not is_developer_mode():
            raise ModelTrustError(
                f"Model file is not approved for inspection: {normalized}"
            )
    stat_result = os.stat(normalized)
    return _unpickle_bundle_cached(
        normalized,
        int(stat_result.st_mtime_ns),
        int(stat_result.st_size),
    )


@lru_cache(maxsize=32)
def _unpickle_bundle_cached(
    model_path: str,
    _mtime_ns: int,
    _size: int,
) -> dict[str, Any]:
    """Load immutable bundle metadata once per path and file signature.

    Trust is deliberately checked by :func:`_read_bundle` on every call,
    before this cache is consulted. Approval or revocation therefore takes
    effect immediately while repeated list/detail refreshes avoid repeatedly
    deserializing large scikit-learn estimators.
    """

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with open(model_path, "rb") as handle:
            bundle = pickle.load(handle)
    if not isinstance(bundle, dict):
        raise TypeError(f"Unexpected model bundle type: {type(bundle)!r}")
    if (
        "model" not in bundle
        and bundle.get("engagement_model") is None
        and bundle.get("stability_model") is None
    ):
        raise TypeError("Invalid model bundle: no classifier is stored.")
    return bundle


def _parse_created_timestamp(value: Any, fallback: float) -> tuple[float, str]:
    text = str(value or "").strip()
    if text:
        normalized = text.replace("Z", "+00:00")
        try:
            parsed = datetime.fromisoformat(normalized)
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=timezone.utc)
            return float(parsed.timestamp()), text
        except ValueError:
            pass
    if fallback <= 0:
        return 0.0, "-"
    return float(fallback), datetime.fromtimestamp(fallback).strftime("%Y-%m-%d %H:%M:%S")


def _summary_from_path(
    model_path: str,
    *,
    active_path: str,
    models_dir: str | None = None,
) -> tuple[ModelSummary, dict[str, Any] | None]:
    normalized = _normalized_path(model_path)
    try:
        stat_result = os.stat(normalized)
        fallback_ts = float(stat_result.st_mtime)
    except OSError:
        fallback_ts = 0.0

    trusted = is_model_trusted(normalized, models_dir)
    load_error: str | None = None
    compatibility_error: str | None = None
    bundle: dict[str, Any] | None = None
    may_inspect = trusted or is_developer_mode()
    if may_inspect:
        try:
            bundle = _read_bundle(normalized, allow_untrusted=True)
        except Exception as exc:
            load_error = str(exc)
    else:
        load_error = "Model is not approved for inspection."

    created_ts, created_text = _parse_created_timestamp(
        (bundle or {}).get("created_at"),
        fallback_ts,
    )
    compatibility_problems = (
        get_bundle_compatibility_problems(bundle) if bundle is not None else []
    )
    compatibility_warnings = (
        get_bundle_compatibility_warnings(bundle) if bundle is not None else []
    )
    if compatibility_problems:
        compatibility_error = "\n".join(compatibility_problems)
    compatible = bundle is not None and not compatibility_problems
    active_scopes: list[str] = []
    if normalized == active_path:
        active_scopes.append("global")
    active_scopes.extend(
        f"machine:{slug}"
        for slug, configured_path in get_ml_model_paths_by_machine().items()
        if normalized == _normalized_path(configured_path)
    )
    active = bool(active_scopes)
    if not compatible:
        status = "Incompatible"
    elif active:
        status = "Active"
    elif trusted:
        status = "Approved"
    else:
        status = "Not approved"

    feature_names = list((bundle or {}).get("feature_names") or [])
    selected_machine_scopes = bundle_machine_scopes(bundle)
    summary = ModelSummary(
        name=os.path.basename(normalized) or normalized,
        path=normalized,
        created_text=created_text,
        created_ts=created_ts,
        target_mode=str(
            (bundle or {}).get("prediction_scope")
            or ((bundle or {}).get("config") or {}).get("target_mode")
            or "-"
        ),
        feature_count=len(feature_names),
        feature_schema_version=(
            int((bundle or {}).get("feature_schema_version"))
            if (bundle or {}).get("feature_schema_version") is not None
            else None
        ),
        trusted=trusted,
        active=active,
        compatible=compatible,
        status=status,
        compatibility_error=compatibility_error,
        compatibility_warning=(
            "\n".join(compatibility_warnings)
            if compatibility_warnings
            else None
        ),
        load_error=load_error,
        machine_scope=machine_scope_key(selected_machine_scopes),
        machine_scopes=selected_machine_scopes,
        active_scopes=tuple(active_scopes),
    )
    return summary, bundle


def list_models(models_dir: str | None = None) -> list[ModelSummary]:
    """Return every visible model with trust, compatibility, and active state."""

    directory = _normalized_path(models_dir or get_models_dir())
    if not os.path.isdir(directory):
        return []
    active_path = _normalized_path(get_ml_model_path())
    summaries: list[ModelSummary] = []
    for name in os.listdir(directory):
        if not name.lower().endswith(".pkl"):
            continue
        path = os.path.join(directory, name)
        if not os.path.isfile(path):
            continue
        summary, _bundle = _summary_from_path(
            path,
            active_path=active_path,
            models_dir=directory,
        )
        if is_developer_mode() or summary.trusted or summary.active:
            summaries.append(summary)
    summaries.sort(
        key=lambda item: (item.created_ts, item.name.lower()),
        reverse=True,
    )
    return summaries


def _baseline_comparison_for_display(
    *,
    run_result: Mapping[str, Any],
    run_request: Mapping[str, Any],
    bundle: Mapping[str, Any],
) -> dict[str, Any]:
    """Reject persisted comparisons that predate target-policy scoring."""

    comparison = dict(run_result.get("baseline_comparison") or {})
    if (
        comparison.get("status") != "complete"
        or isinstance(comparison.get("evaluation_policy"), Mapping)
    ):
        return comparison
    request_config = run_request.get("config")
    bundle_config = bundle.get("config")
    config = {
        **(
            dict(bundle_config)
            if isinstance(bundle_config, Mapping)
            else {}
        ),
        **(
            dict(request_config)
            if isinstance(request_config, Mapping)
            else {}
        ),
    }
    target_mode = normalize_target_mode(
        config.get("target_mode")
        or bundle.get("prediction_scope")
    )
    transition_target = str(
        config.get("transition_target") or "transition"
    ).strip().lower()
    entry_exit_stability = str(
        config.get("entry_exit_stability") or "include"
    ).strip().lower()
    policy_sensitive = (
        transition_target != "transition"
        or (
            target_mode
            in {
                TARGET_MODE_HIERARCHICAL_2PLUS3,
                TARGET_MODE_STABILITY_ONLY,
            }
            and entry_exit_stability != "include"
        )
    )
    if not policy_sensitive:
        return comparison
    # Do not show the obsolete negative/positive recommendation text beside
    # the stale status. The original value remains intact in the run record.
    comparison.pop("recommendation_reason", None)
    return {
        **comparison,
        "status": "stale",
        "recommended_for_approval": None,
        "reason": (
            "This persisted comparison predates shared target-policy scoring "
            "and cannot be used for approval. Recompute it so Transition and "
            "Entry/Exit are evaluated under the challenger's configured scope."
        ),
    }


def read_model_details(
    model_path: str,
    *,
    allow_untrusted: bool = False,
) -> ModelDetails:
    """Load model metadata for the details pane.

    Unapproved pickle files are inspectable only in developer mode. Approval
    itself remains an explicit, separate operation.
    """

    normalized = _normalized_path(model_path)
    summary, bundle = _summary_from_path(
        normalized,
        active_path=_normalized_path(get_ml_model_path()),
    )
    if bundle is None and allow_untrusted:
        bundle = _read_bundle(normalized, allow_untrusted=True)
        compatibility_problems = get_bundle_compatibility_problems(bundle)
        compatible = not compatibility_problems
        status = (
            "Incompatible"
            if not compatible
            else "Active"
            if summary.active
            else "Approved"
            if summary.trusted
            else "Not approved"
        )
        summary = ModelSummary(
            **{
                **asdict(summary),
                "compatible": compatible,
                "status": status,
                "compatibility_error": (
                    "\n".join(compatibility_problems)
                    if compatibility_problems
                    else None
                ),
                "load_error": None,
            }
        )
    if bundle is None:
        if summary.load_error:
            raise ModelTrustError(summary.load_error)
        raise TypeError(f"Model could not be inspected: {normalized}")

    trained_label_ids: list[int] = []
    for value in bundle.get("trained_label_ids") or []:
        try:
            trained_label_ids.append(int(value))
        except (TypeError, ValueError):
            continue
    run_record_path = normalized + ".run.json"
    run_result: Mapping[str, Any] = {}
    run_request: Mapping[str, Any] = {}
    if os.path.isfile(run_record_path):
        try:
            with open(run_record_path, "r", encoding="utf-8") as handle:
                run_record = json.load(handle)
        except (OSError, ValueError):
            logger.warning(
                "ML run record could not be read: %s",
                run_record_path,
                exc_info=True,
            )
        else:
            if isinstance(run_record, Mapping):
                request_value = run_record.get("request")
                if isinstance(request_value, Mapping):
                    run_request = request_value
                result_value = run_record.get("result")
                if isinstance(result_value, Mapping):
                    run_result = result_value
    class_mappings = _class_mappings_from_bundle(
        bundle,
        trained_label_ids,
    )
    feature_importances = _feature_importances_from_bundle(bundle)
    permutation_importances: dict[str, Any] = {}
    analysis_feature_sources: dict[str, Any] = {}
    for result in run_result.get("analysis_results") or ():
        if not isinstance(result, Mapping):
            continue
        component = str(result.get("analysis_component") or "classifier")
        rows = [
            dict(row)
            for row in result.get("rows") or ()
            if isinstance(row, Mapping)
        ]
        if rows:
            permutation_importances[component] = rows
        dataset_summary = result.get("dataset_summary")
        dataset_summary = (
            dataset_summary
            if isinstance(dataset_summary, Mapping)
            else {}
        )
        cache_path = str(dataset_summary.get("cache_path") or "")
        scatter_path = str(
            dataset_summary.get("feature_scatter_path") or ""
        )
        if (
            scatter_path
            and os.path.isfile(scatter_path)
        ) or (cache_path and os.path.isfile(cache_path)):
            analysis_feature_sources[component] = {
                "cache_path": cache_path,
                "feature_scatter_path": scatter_path,
                "analysis_component": component,
            }
    for csv_path in sorted(
        glob.glob(normalized + "*.permutation_importance.*.csv")
    ):
        if ".grouped_permutation_importance." in csv_path:
            continue
        component = (
            "engagement"
            if ".engagement.permutation_importance." in csv_path
            else "stability"
            if ".stability.permutation_importance." in csv_path
            else "classifier"
        )
        if component not in permutation_importances:
            try:
                with open(
                    csv_path,
                    "r",
                    encoding="utf-8",
                    newline="",
                ) as handle:
                    rows = []
                    for rank, row in enumerate(
                        csv.DictReader(handle),
                        start=1,
                    ):
                        parsed = dict(row)
                        parsed["rank"] = rank
                        for key in (
                            "importance_mean",
                            "importance_std",
                        ):
                            try:
                                parsed[key] = float(parsed[key])
                            except (KeyError, TypeError, ValueError):
                                parsed[key] = None
                        rows.append(parsed)
            except OSError:
                rows = []
            if rows:
                permutation_importances[component] = rows
        analysis_run_path = csv_path + ".run.json"
        if (
            component in analysis_feature_sources
            or not os.path.isfile(analysis_run_path)
        ):
            continue
        try:
            with open(
                analysis_run_path,
                "r",
                encoding="utf-8",
            ) as handle:
                analysis_record = json.load(handle)
        except (OSError, ValueError):
            continue
        analysis_result = (
            analysis_record.get("result")
            if isinstance(analysis_record, Mapping)
            else None
        )
        dataset_summary = (
            analysis_result.get("dataset_summary")
            if isinstance(analysis_result, Mapping)
            else None
        )
        cache_path = (
            str(dataset_summary.get("cache_path") or "")
            if isinstance(dataset_summary, Mapping)
            else ""
        )
        scatter_path = (
            str(dataset_summary.get("feature_scatter_path") or "")
            if isinstance(dataset_summary, Mapping)
            else ""
        )
        if (
            scatter_path
            and os.path.isfile(scatter_path)
        ) or (cache_path and os.path.isfile(cache_path)):
            analysis_feature_sources[component] = {
                "cache_path": cache_path,
                "feature_scatter_path": scatter_path,
                "analysis_component": component,
            }
    return ModelDetails(
        summary=summary,
        model_type=str(bundle.get("model_type") or "-"),
        trained_label_ids=tuple(trained_label_ids),
        feature_names=tuple(str(value) for value in bundle.get("feature_names") or ()),
        runtime_versions=dict(bundle.get("runtime_versions") or {}),
        validation_metrics=dict(bundle.get("validation_metrics") or {}),
        test_evaluation=dict(bundle.get("test_evaluation") or {}),
        dataset=dict(bundle.get("dataset") or {}),
        split_manifest=dict(bundle.get("split_manifest") or {}),
        config=dict(bundle.get("config") or {}),
        rf_training=dict(bundle.get("rf_training") or {}),
        classifier_training=dict(
            bundle.get("classifier_training")
            or bundle.get("rf_training")
            or {}
        ),
        class_mappings=class_mappings,
        feature_importances=feature_importances,
        permutation_importances=permutation_importances,
        analysis_feature_sources=analysis_feature_sources,
        validation_split=dict(bundle.get("validation_split") or {}),
        dataset_audit=dict(run_result.get("dataset_audit") or {}),
        baseline_comparison=_baseline_comparison_for_display(
            run_result=run_result,
            run_request=run_request,
            bundle=bundle,
        ),
        run_record_path=(
            run_record_path
            if run_result
            else None
        ),
        approval_gate=evaluate_model_approval_gates(bundle),
        training_run=dict(bundle.get("training_run") or {}),
        inference_benchmark=dict(
            bundle.get("inference_benchmark") or {}
        ),
    )


def _class_mappings_from_bundle(
    bundle: Mapping[str, Any],
    trained_label_ids: Sequence[int],
) -> dict[str, dict[str, str]]:
    """Return reader-facing class names without changing stored class IDs."""

    stored = bundle.get("label_names")
    stored = stored if isinstance(stored, Mapping) else {}
    target_mode = normalize_target_mode(
        bundle.get("prediction_scope")
        or (bundle.get("config") or {}).get("target_mode")
    )

    def names_for(label_ids: Sequence[int]) -> dict[str, str]:
        names: dict[str, str] = {}
        for label_id in label_ids:
            stored_name = stored.get(label_id, stored.get(str(label_id)))
            names[str(label_id)] = str(
                LABEL_NAMES.get(int(label_id))
                or stored_name
                or f"Class {label_id}"
            )
        return names

    if target_mode == TARGET_MODE_HIERARCHICAL_2PLUS3:
        result: dict[str, dict[str, str]] = {
            "Final output classes": names_for((0, 1, 2, 3)),
            "Training source classes": names_for(trained_label_ids),
        }
    else:
        result = {"Output classes": names_for(trained_label_ids)}

    components = bundle.get("hierarchical_components")
    if not isinstance(components, Mapping):
        return result
    for component_name, component in components.items():
        if not isinstance(component, Mapping):
            continue
        names = component.get("label_names")
        if not isinstance(names, Mapping):
            continue
        normalized_names: dict[str, str] = {}
        for label_id, label_name in names.items():
            if str(component_name).lower() == "stability":
                try:
                    canonical_name = LABEL_NAMES.get(int(label_id))
                except (TypeError, ValueError):
                    canonical_name = None
            else:
                canonical_name = None
            normalized_names[str(label_id)] = str(
                canonical_name or label_name
            )
        result[f"{str(component_name).title()} stage"] = normalized_names
    return result


def _feature_importances_from_estimator(
    estimator: Any,
    feature_names: Sequence[str],
) -> list[dict[str, Any]]:
    """Extract impurity importance from a possibly calibrated estimator."""

    pending = [estimator]
    visited: set[int] = set()
    while pending:
        current = pending.pop(0)
        if current is None or id(current) in visited:
            continue
        visited.add(id(current))
        values = getattr(current, "feature_importances_", None)
        if values is not None:
            try:
                numeric_values = [float(value) for value in values]
            except (TypeError, ValueError):
                numeric_values = []
            if len(numeric_values) == len(feature_names):
                rows = [
                    {
                        "feature": str(feature),
                        "importance_mean": float(importance),
                        "importance_std": None,
                    }
                    for feature, importance in zip(
                        feature_names,
                        numeric_values,
                    )
                ]
                rows.sort(
                    key=lambda row: float(row["importance_mean"]),
                    reverse=True,
                )
                for rank, row in enumerate(rows, start=1):
                    row["rank"] = rank
                return rows

        for attribute in (
            "estimator",
            "base_estimator",
            "classifier",
        ):
            nested = getattr(current, attribute, None)
            if nested is not None and nested is not current:
                pending.append(nested)
        calibrated = getattr(current, "calibrated_classifiers_", None)
        if calibrated:
            pending.extend(list(calibrated))
        named_steps = getattr(current, "named_steps", None)
        if isinstance(named_steps, Mapping):
            pending.extend(reversed(list(named_steps.values())))
    return []


def _feature_importances_from_bundle(
    bundle: Mapping[str, Any],
) -> dict[str, list[dict[str, Any]]]:
    """Collect built-in Random-Forest importances for available stages."""

    feature_names = [
        str(value)
        for value in bundle.get("feature_names") or ()
    ]
    if not feature_names:
        return {}
    engagement_model = bundle.get("engagement_model")
    stability_model = bundle.get("stability_model")
    if engagement_model is not None or stability_model is not None:
        # Hierarchical bundles keep the stability estimator under both
        # ``model`` and ``stability_model`` for inference compatibility.
        # Showing both would duplicate the same importance ranking.
        estimators = {
            "Engagement stage": engagement_model,
            "Stability stage": stability_model,
        }
    else:
        estimators = {"Classifier": bundle.get("model")}
    result: dict[str, list[dict[str, Any]]] = {}
    for label, estimator in estimators.items():
        rows = _feature_importances_from_estimator(
            estimator,
            feature_names,
        )
        if rows:
            result[label] = rows
    return result


def evaluate_model_approval_gates(
    bundle: Mapping[str, Any],
) -> dict[str, Any]:
    """Evaluate the minimum end-to-end evidence required for approval."""

    test = bundle.get("test_evaluation")
    test = test if isinstance(test, Mapping) else {}
    sample = test.get("sample_pipeline_evaluation")
    sample = sample if isinstance(sample, Mapping) else {}
    sample_metrics = sample.get("strict_metrics")
    sample_metrics = (
        sample_metrics if isinstance(sample_metrics, Mapping) else {}
    )
    sample_segments = sample.get("segment_and_boundary_metrics")
    sample_segments = (
        sample_segments if isinstance(sample_segments, Mapping) else {}
    )
    boundaries = sample_segments.get("boundaries")
    boundaries = boundaries if isinstance(boundaries, Mapping) else {}
    segments = sample_segments.get("segments")
    segments = segments if isinstance(segments, Mapping) else {}
    calibration = test.get("probability_calibration")
    calibration = (
        calibration if isinstance(calibration, Mapping) else {}
    )
    decoded_metrics = test.get("decoded_window_metrics")
    decoded_metrics = (
        decoded_metrics if isinstance(decoded_metrics, Mapping) else {}
    )
    try:
        decoded_label_ids = [
            int(value) for value in decoded_metrics.get("label_ids") or ()
        ]
        calibration_label_ids = [
            int(value) for value in calibration.get("label_ids") or ()
        ]
        calibration_sample_count = int(
            calibration.get("n_samples") or -1
        )
        decoded_sample_count = int(
            decoded_metrics.get("scored_windows") or -2
        )
    except (TypeError, ValueError):
        decoded_label_ids = []
        calibration_label_ids = []
        calibration_sample_count = -1
        decoded_sample_count = -2
    calibration_scope_matches = bool(calibration.get("available")) and (
        calibration_sample_count == decoded_sample_count
        and calibration_label_ids == decoded_label_ids
        and bool(decoded_label_ids)
    )
    config = bundle.get("config")
    config = config if isinstance(config, Mapping) else {}

    checks = {
        "independent_test": bool(test.get("independent_test")),
        "painted_sample_metrics": bool(sample.get("available"))
        and int(sample_metrics.get("scored_windows") or sample.get("samples") or 0)
        > 0,
        "painted_sample_balanced_accuracy": (
            float(sample_metrics.get("balanced_accuracy", -1.0)) >= 0.70
        ),
        "boundary_recall": (
            boundaries.get("match_recall") is not None
            and float(boundaries["match_recall"]) >= 0.70
        ),
        "spurious_segments": (
            segments.get("spurious_segments_per_true_segment") is not None
            and float(segments["spurious_segments_per_true_segment"]) <= 0.50
        ),
        "probability_calibration": bool(calibration.get("available"))
        and float(calibration.get("expected_calibration_error", 1.0)) <= 0.15,
        "probability_calibration_scope": calibration_scope_matches,
        "held_out_operating_conditions": (
            str(config.get("split_mode") or "") == "operating_condition"
        ),
    }
    failures = [name for name, passed in checks.items() if not passed]
    return {
        "passed": not failures,
        "checks": checks,
        "failures": failures,
        "thresholds": {
            "painted_sample_balanced_accuracy_min": 0.70,
            "boundary_recall_min": 0.70,
            "spurious_segments_per_true_segment_max": 0.50,
            "expected_calibration_error_max": 0.15,
            "split_mode_required": "operating_condition",
        },
    }


def load_feature_scatter_data(
    model_path: str,
    *,
    component: str | None = None,
    max_points: int = 5_000,
) -> dict[str, Any]:
    """Load a bounded, persisted evaluation-feature sample for the GUI."""

    import numpy as np

    details = read_model_details(model_path, allow_untrusted=True)
    sources = dict(details.analysis_feature_sources)
    selected_component = str(component or "").strip().lower()
    if not selected_component:
        selected_component = (
            "stability"
            if "stability" in sources
            else next(iter(sources), "")
        )
    source = sources.get(selected_component)
    if not isinstance(source, Mapping):
        return {
            "available": False,
            "reason": "no_persisted_analysis_dataset",
        }
    scatter_path = str(source.get("feature_scatter_path") or "")
    cache_path = str(source.get("cache_path") or "")
    source_path = scatter_path if os.path.isfile(scatter_path) else cache_path
    try:
        with np.load(source_path, allow_pickle=False) as cache:
            values = np.asarray(cache["X"], dtype=float)
            labels = np.asarray(cache["y"], dtype=int)
            groups = np.asarray(
                cache["groups"]
                if "groups" in cache.files
                else np.full(labels.size, "", dtype="<U1")
            )
            label_sources = np.asarray(
                cache["label_sources"]
                if "label_sources" in cache.files
                else np.zeros(labels.size, dtype=np.int16),
                dtype=np.int16,
            )
            review_statuses = np.asarray(
                cache["review_statuses"]
                if "review_statuses" in cache.files
                else np.zeros(labels.size, dtype=np.int8),
                dtype=np.int8,
            )
            metadata = (
                json.loads(str(cache["metadata_json"].tolist()))
                if "metadata_json" in cache.files
                else {}
            )
            cache_summary = (
                json.loads(str(cache["summary_json"].tolist()))
                if "summary_json" in cache.files
                else {}
            )
    except Exception as exc:
        return {
            "available": False,
            "reason": f"analysis_dataset_unreadable: {exc}",
        }
    metadata = metadata if isinstance(metadata, Mapping) else {}
    cache_summary = (
        cache_summary if isinstance(cache_summary, Mapping) else {}
    )
    persisted_feature_names = metadata.get("feature_names")
    feature_names = (
        tuple(str(value) for value in persisted_feature_names)
        if isinstance(persisted_feature_names, Sequence)
        and not isinstance(persisted_feature_names, (str, bytes))
        else tuple(details.feature_names)
    )
    if values.ndim != 2 or values.shape[1] != len(feature_names):
        return {
            "available": False,
            "reason": "analysis_feature_schema_mismatch",
        }

    is_evaluation_artifact = (
        str(metadata.get("scope") or "")
        == "permutation_importance_evaluation_subset"
    )
    if selected_component == "engagement" and not is_evaluation_artifact:
        labels = np.where(labels == 3, 0, 1)
        label_names = {0: "Air Cut", 1: "Cutting"}
    elif selected_component == "engagement":
        label_names = {0: "Air Cut", 1: "Cutting"}
    elif selected_component == "stability":
        keep = np.isin(labels, [0, 1, 2])
        values = values[keep]
        labels = labels[keep]
        groups = groups[keep]
        label_sources = label_sources[keep]
        review_statuses = review_statuses[keep]
        label_names = {0: "Chatter", 1: "Stable", 2: "Transition"}
    else:
        label_names = {
            int(label_id): str(LABEL_NAMES.get(int(label_id), label_id))
            for label_id in np.unique(labels).tolist()
        }

    point_limit = max(100, int(max_points))
    if len(labels) > point_limit:
        # Deterministic stratified sampling keeps rare classes visible and
        # makes repeated model selection render the same point cloud.
        sampled_parts = []
        unique_labels = np.unique(labels)
        per_class = point_limit // max(1, len(unique_labels))
        remainder = max(0, point_limit - per_class * len(unique_labels))
        rng = np.random.RandomState(17)
        for class_index, label_id in enumerate(unique_labels.tolist()):
            candidates = np.flatnonzero(labels == int(label_id))
            requested = per_class + (
                1 if class_index < remainder else 0
            )
            take = min(requested, candidates.size)
            if take == 0:
                continue
            sampled_parts.append(
                np.sort(rng.choice(candidates, size=take, replace=False))
            )
        sample_indices = np.sort(np.concatenate(sampled_parts))
        if sample_indices.size < point_limit:
            remaining = np.setdiff1d(
                np.arange(labels.size, dtype=int),
                sample_indices,
                assume_unique=True,
            )
            extra_count = min(
                point_limit - sample_indices.size,
                remaining.size,
            )
            if extra_count:
                sample_indices = np.sort(
                    np.concatenate(
                        (
                            sample_indices,
                            rng.choice(
                                remaining,
                                size=extra_count,
                                replace=False,
                            ),
                        )
                    )
                )
        values = values[sample_indices]
        labels = labels[sample_indices]
        groups = groups[sample_indices]
        label_sources = label_sources[sample_indices]
        review_statuses = review_statuses[sample_indices]

    data_root = str(metadata.get("data_dir") or "")

    def display_path(value: Any) -> str:
        path = str(value or "").strip()
        if path and data_root and os.path.isabs(path):
            try:
                return os.path.relpath(path, data_root).replace("\\", "/")
            except ValueError:
                return path
        return path

    displayed_files = sorted(
        {
            displayed_path
            for value in groups.tolist()
            if (displayed_path := display_path(value))
        }
    )
    all_evaluation_files = [
        str(value)
        for value in metadata.get("all_evaluation_files") or ()
    ]

    return {
        "available": True,
        "component": selected_component,
        "feature_names": feature_names,
        "values": values,
        "labels": labels,
        "label_names": label_names,
        "source_path": source_path,
        "points": int(labels.size),
        "dataset_scope": (
            "permutation_importance_evaluation_subset"
            if is_evaluation_artifact
            else "legacy_full_analysis_dataset"
        ),
        "evaluation_mode": metadata.get("evaluation_mode"),
        "split_mode": metadata.get("split_mode"),
        "total_evaluation_windows": metadata.get(
            "total_evaluation_windows",
            cache_summary.get("windows"),
        ),
        "total_evaluation_files": metadata.get(
            "total_evaluation_files",
            len(all_evaluation_files) or len(displayed_files),
        ),
        "displayed_files": displayed_files,
        "all_evaluation_files": all_evaluation_files or displayed_files,
        "label_origin": metadata.get("all_evaluation_label_origin"),
        "displayed_label_origin": metadata.get(
            "displayed_label_origin"
        ),
        "label_provenance_available": bool(
            metadata.get("all_evaluation_label_origin")
        ),
        "feature_origin": "raw_measurement_windows_model_aligned",
        "color_origin": "saved_annotation_reference_labels",
    }


def approve_model(
    model_path: str,
    *,
    models_dir: str | None = None,
    report_writer: Callable[..., tuple[str, str]] = write_model_evaluation_reports,
) -> str:
    """Approve a compatible model and refresh its evaluation report."""

    normalized = _normalized_path(model_path)
    bundle = _read_bundle(normalized, allow_untrusted=True)
    check_bundle_compatibility(
        bundle,
        normalized,
        allow_developer_override=False,
    )
    approval_gate = evaluate_model_approval_gates(bundle)
    if not bool(approval_gate["passed"]):
        raise WorkbenchValidationError(
            "Model approval evidence is incomplete or below threshold: "
            + ", ".join(str(value) for value in approval_gate["failures"])
        )
    manifest_path = add_model_to_manifest(normalized, models_dir)
    try:
        report_writer(normalized)
    except Exception:
        # Approval itself is complete once the hash is atomically recorded.
        # Reporting is helpful but must not make the caller believe an
        # already-approved model is still unapproved.
        logger.exception(
            "Model was approved, but its evaluation report could not be refreshed: %s",
            normalized,
        )
    return manifest_path


def revoke_model(model_path: str, *, models_dir: str | None = None) -> str:
    """Remove a model hash from the approval manifest.

    The active model cannot be revoked because that would silently change the
    runtime's trust state.
    """

    normalized = _normalized_path(model_path)
    active_paths = [
        _normalized_path(get_ml_model_path()),
        *(
            _normalized_path(path)
            for path in get_ml_model_paths_by_machine().values()
        ),
    ]
    revokes_active_hash = normalized in active_paths
    target_hash: str | None = None
    if not revokes_active_hash:
        try:
            target_hash = compute_model_sha256(normalized)
            revokes_active_hash = any(
                os.path.isfile(active_path)
                and target_hash == compute_model_sha256(active_path)
                for active_path in active_paths
            )
        except OSError:
            revokes_active_hash = False
    if revokes_active_hash:
        raise WorkbenchValidationError(
            "The active model cannot be revoked. Activate another approved model first."
        )
    return remove_model_from_manifest(normalized, models_dir)


def describe_machine_scope_mismatch(
    model_path: str,
    machine_scope: str,
) -> str | None:
    """Describe an assignment outside the machine scope the model was trained for.

    Assigning a model to a machine it was not trained on is a deliberate
    experiment, for example when checking whether a model transfers to another
    machine. The caller therefore decides how to act on this: the interactive
    activation asks for confirmation instead of refusing the assignment.
    Returns ``None`` when the scope covers the machine.
    """

    normalized_scope = normalize_machine_scope(machine_scope)
    if normalized_scope == "global":
        return None
    bundle = _read_bundle(_normalized_path(model_path), allow_untrusted=False)
    stored_scopes = bundle_machine_scopes(bundle)
    if normalized_scope in stored_scopes:
        return None
    return (
        "The model bundle is scoped to "
        f"{', '.join(stored_scopes) or 'global'}, not "
        f"'{normalized_scope}'."
    )


def ensure_model_activatable(
    model_path: str,
    *,
    machine_scope: str = "global",
    allow_scope_mismatch: bool = False,
) -> None:
    """Require approval and runtime compatibility before a model goes active.

    The machine scope is enforced unless ``allow_scope_mismatch`` is set, which
    the interactive activation uses so that a deliberate cross-machine
    assignment can be confirmed rather than refused. Approval and version
    compatibility are never waived: an unapproved bundle is unpickled code, and
    an incompatible one cannot be scored meaningfully.
    """

    normalized = _normalized_path(model_path)
    if not is_model_trusted(normalized):
        raise ModelTrustError(
            "The model is not approved. Approve it before making it active."
        )
    bundle = _read_bundle(normalized, allow_untrusted=False)
    check_bundle_compatibility(
        bundle,
        normalized,
        allow_developer_override=False,
    )
    if allow_scope_mismatch:
        return
    mismatch = describe_machine_scope_mismatch(normalized, machine_scope)
    if mismatch is not None:
        raise WorkbenchValidationError(mismatch)


def activate_model(
    model_path: str,
    *,
    machine_scope: str = "global",
    allow_scope_mismatch: bool = False,
) -> str:
    """Validate and persist the active global or machine-specific model."""

    normalized = _normalized_path(model_path)
    normalized_scope = normalize_machine_scope(machine_scope)
    ensure_model_activatable(
        normalized,
        machine_scope=normalized_scope,
        allow_scope_mismatch=allow_scope_mismatch,
    )
    if normalized_scope == "global":
        return set_ml_model_path(normalized)
    return str(
        set_ml_model_path_for_machine(normalized_scope, normalized)
    )


def _normalize_workbench_model_type(value: Any) -> str:
    normalized = str(value or "rf_only").strip().lower()
    aliases = {
        "rf": "rf_only",
        "random_forest": "rf_only",
        "random forest": "rf_only",
        "svc": "svm",
        "support vector machine": "svm",
    }
    normalized = aliases.get(normalized, normalized)
    if normalized not in {"rf_only", "svm"}:
        raise WorkbenchValidationError(
            f"Unsupported ML Workbench algorithm: {value!r}."
        )
    return normalized


def _normalize_max_features(value: Any) -> str | float | None:
    if value is None:
        return None
    text = str(value).strip().lower()
    if text in {"", "none", "all"}:
        return None
    if text in {"sqrt", "log2"}:
        return text
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise WorkbenchValidationError(
            "Random Forest max features must be sqrt, log2, all, or a "
            "fraction between 0 and 1."
        ) from exc
    if not 0 < numeric <= 1:
        raise WorkbenchValidationError(
            "Random Forest max-features fraction must be between 0 and 1."
        )
    return numeric


def _apply_algorithm_parameters(
    cfg: MLConfig,
    model_type: str,
    parameters: Mapping[str, Any] | None,
) -> None:
    """Validate and apply GUI algorithm controls to an ML configuration."""

    values = dict(parameters or {})
    if model_type == "rf_only":
        cfg.rf_n_estimators = int(
            values.get("rf_n_estimators", cfg.rf_n_estimators)
        )
        cfg.rf_max_depth = values.get("rf_max_depth", cfg.rf_max_depth)
        if cfg.rf_max_depth in ("", 0, "0", None):
            cfg.rf_max_depth = None
        else:
            cfg.rf_max_depth = int(cfg.rf_max_depth)
        cfg.rf_min_samples_split = int(
            values.get(
                "rf_min_samples_split",
                cfg.rf_min_samples_split,
            )
        )
        cfg.rf_min_samples_leaf = int(
            values.get(
                "rf_min_samples_leaf",
                cfg.rf_min_samples_leaf,
            )
        )
        cfg.rf_max_features = _normalize_max_features(
            values.get("rf_max_features", cfg.rf_max_features)
        )
        cfg.rf_bootstrap = bool(
            values.get("rf_bootstrap", cfg.rf_bootstrap)
        )
        class_weight = values.get(
            "rf_class_weight",
            cfg.rf_class_weight,
        )
        cfg.rf_class_weight = (
            None
            if str(class_weight or "").strip().lower() in {"", "none"}
            else str(class_weight)
        )
        cfg.rf_hyperparam_search = bool(
            values.get(
                "rf_hyperparam_search",
                cfg.rf_hyperparam_search,
            )
        )
        if not 10 <= cfg.rf_n_estimators <= 5000:
            raise WorkbenchValidationError(
                "Random Forest trees must be between 10 and 5000."
            )
        if cfg.rf_max_depth is not None and not 1 <= cfg.rf_max_depth <= 256:
            raise WorkbenchValidationError(
                "Random Forest max depth must be unlimited or between 1 and 256."
            )
        if not 2 <= cfg.rf_min_samples_split <= 1000:
            raise WorkbenchValidationError(
                "Random Forest min samples split must be between 2 and 1000."
            )
        if not 1 <= cfg.rf_min_samples_leaf <= 1000:
            raise WorkbenchValidationError(
                "Random Forest min samples leaf must be between 1 and 1000."
            )
        if cfg.rf_class_weight not in {
            None,
            "balanced",
            "balanced_subsample",
        }:
            raise WorkbenchValidationError(
                "Unsupported Random Forest class-weight policy."
            )
    else:
        cfg.svm_kernel = str(
            values.get("svm_kernel", cfg.svm_kernel)
        ).strip().lower()
        cfg.svm_c = float(values.get("svm_c", cfg.svm_c))
        gamma = values.get("svm_gamma", cfg.svm_gamma)
        gamma_text = str(gamma).strip().lower()
        if gamma_text in {"scale", "auto"}:
            cfg.svm_gamma = gamma_text
        else:
            try:
                cfg.svm_gamma = float(gamma)
            except (TypeError, ValueError) as exc:
                raise WorkbenchValidationError(
                    "SVM gamma must be scale, auto, or a positive number."
                ) from exc
        cfg.svm_degree = int(values.get("svm_degree", cfg.svm_degree))
        class_weight = values.get(
            "svm_class_weight",
            cfg.svm_class_weight,
        )
        cfg.svm_class_weight = (
            None
            if str(class_weight or "").strip().lower() in {"", "none"}
            else str(class_weight)
        )
        cfg.svm_hyperparam_search = bool(
            values.get(
                "svm_hyperparam_search",
                cfg.svm_hyperparam_search,
            )
        )
        if cfg.svm_kernel not in {"rbf", "linear", "poly", "sigmoid"}:
            raise WorkbenchValidationError("Unsupported SVM kernel.")
        if not 1e-6 <= cfg.svm_c <= 1e6:
            raise WorkbenchValidationError(
                "SVM C must be between 0.000001 and 1000000."
            )
        if isinstance(cfg.svm_gamma, float) and cfg.svm_gamma <= 0:
            raise WorkbenchValidationError(
                "Numeric SVM gamma must be positive."
            )
        if not 1 <= cfg.svm_degree <= 10:
            raise WorkbenchValidationError(
                "SVM polynomial degree must be between 1 and 10."
            )
        if cfg.svm_class_weight not in {None, "balanced"}:
            raise WorkbenchValidationError(
                "Unsupported SVM class-weight policy."
            )

    cfg.rf_calibration_method = str(
        values.get(
            "calibration_method",
            cfg.rf_calibration_method,
        )
    ).strip().lower()
    cfg.rf_calibration_min_samples = int(
        values.get(
            "calibration_min_samples",
            cfg.rf_calibration_min_samples,
        )
    )
    if cfg.rf_calibration_method not in {"off", "sigmoid", "isotonic"}:
        raise WorkbenchValidationError(
            "Probability calibration must be off, sigmoid, or isotonic."
        )
    if not 2 <= cfg.rf_calibration_min_samples <= 1_000_000:
        raise WorkbenchValidationError(
            "Minimum calibration samples must be at least 2."
        )


def _default_model_output(
    target_mode: str,
    machine_scopes: Sequence[str],
    model_type: str,
) -> str:
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    normalized_scopes = normalize_machine_scopes(machine_scopes)
    filename_scopes = tuple(
        scope.replace("/", "__") for scope in normalized_scopes
    )
    if not normalized_scopes:
        scope_text = "global"
    elif len(normalized_scopes) == 1:
        scope_text = f"machine-{filename_scopes[0]}"
    else:
        scope_text = "machines-" + "+".join(filename_scopes)
    return os.path.join(
        get_models_dir(),
        "ml_model-"
        f"{model_type}-{target_mode}-{scope_text}-{timestamp}.pkl",
    )


FIXED_TEST_SPLIT_VERSION = 1


def load_fixed_test_split(path: str | None) -> list[str] | None:
    """Read the pinned test measurements from a shared split file.

    The file is what makes runs on different label sets comparable, so every
    problem with it is reported instead of quietly falling back to a random
    split. Accepted are the documented object form and a bare JSON list of
    ``<machine>/<measurement>.mat`` keys.
    """

    normalized = str(path or "").strip()
    if not normalized:
        return None
    normalized = _normalized_path(normalized)
    if not os.path.isfile(normalized):
        raise WorkbenchValidationError(
            f"Fixed test split file not found: {normalized}"
        )
    try:
        with open(normalized, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, ValueError) as exc:
        raise WorkbenchValidationError(
            f"Fixed test split file is not readable JSON: {exc}"
        ) from exc

    if isinstance(payload, dict):
        entries = payload.get("measurements")
    elif isinstance(payload, list):
        entries = payload
    else:
        entries = None
    if not isinstance(entries, list):
        raise WorkbenchValidationError(
            "Fixed test split file must contain a 'measurements' list of "
            "'<machine>/<measurement>.mat' entries."
        )

    measurements = [
        key
        for key in (
            normalize_test_split_key(entry)
            for entry in entries
            if isinstance(entry, str)
        )
        if key
    ]
    measurements = list(dict.fromkeys(measurements))
    if not measurements:
        raise WorkbenchValidationError(
            "Fixed test split file lists no usable measurements."
        )
    return measurements


def build_training_request(
    *,
    labels_dir: str,
    data_dir: str,
    model_path: str | None,
    target_mode: str,
    model_type: str = "rf_only",
    algorithm_params: Mapping[str, Any] | None = None,
    quick_defaults: bool = True,
    run_analysis_after_training: bool = True,
    val_ratio: float = 0.2,
    seed: int = 7,
    limit_files: int | None = None,
    window_revs: float = DEFAULT_ML_WINDOW_REVS,
    min_window_samples: int = DEFAULT_ML_MIN_WINDOW_SAMPLES,
    max_window_samples: int = DEFAULT_ML_MAX_WINDOW_SAMPLES,
    window_overlap_percent: float = (
        1.0 - DEFAULT_ML_STEP_RATIO
    ) * 100.0,
    prediction_spacing_mode: str = PREDICTION_SPACING_MODE_OVERLAP,
    prediction_spacing_ms: float = DEFAULT_PREDICTION_SPACING_MS,
    sequence_decoding_mode: str = "viterbi",
    probability_smoothing_windows: int = (
        DEFAULT_PROBABILITY_SMOOTHING_WINDOWS
    ),
    minimum_decoded_run_ms: float | None = None,
    machine_scope: str = "global",
    machine_scopes: Sequence[str] | None = None,
    file_eligibility: str = FILE_ELIGIBILITY_ALL,
    labeler_ids: Sequence[str] | None = None,
    sample_rate_resolutions: Sequence[
        TrainingSampleRateResolution
    ] | None = None,
    minority_labels: str | None = None,
    minority_boost: float | None = None,
    transition_target: str | None = None,
    entry_exit_stability: str | None = None,
    global_baseline_path: str | None = None,
    fixed_test_split_path: str | None = None,
) -> TrainingRequest:
    """Validate GUI inputs and build a curated classifier request."""

    normalized_labels = _require_existing_directory(labels_dir, "Labels directory")
    normalized_data = _require_existing_directory(data_dir, "Measurement data directory")
    normalized_target = normalize_target_mode(target_mode)
    normalized_machine_scopes = normalize_machine_scopes(
        machine_scopes,
        legacy_scope=machine_scope,
    )
    normalized_scope = machine_scope_key(normalized_machine_scopes)
    try:
        normalized_file_eligibility = normalize_file_eligibility(
            file_eligibility
        )
    except ValueError as exc:
        raise WorkbenchValidationError(str(exc)) from exc
    normalized_labeler_ids = normalize_training_labeler_ids(labeler_ids)
    normalized_sample_rate_resolutions = _validated_sample_rate_resolutions(
        tuple(sample_rate_resolutions or ())
    )
    normalized_model_type = _normalize_workbench_model_type(model_type)
    if normalized_target not in SUPPORTED_TARGET_MODES:
        raise WorkbenchValidationError(f"Unsupported target mode: {target_mode}")

    normalized_output = _require_model_path(
        model_path
        or _default_model_output(
            normalized_target,
            normalized_machine_scopes,
            normalized_model_type,
        )
    )
    val_ratio_value = float(val_ratio)
    if not 0.05 <= val_ratio_value <= 0.4:
        raise WorkbenchValidationError("Validation share must be between 0.05 and 0.4.")
    seed_value = int(seed)
    if seed_value < 0:
        raise WorkbenchValidationError("Random seed must be non-negative.")
    windowing = normalize_windowing_settings(
        window_revs=window_revs,
        min_window_samples=min_window_samples,
        max_window_samples=max_window_samples,
        overlap_percent=window_overlap_percent,
        prediction_spacing_mode=prediction_spacing_mode,
        prediction_spacing_ms=prediction_spacing_ms,
    )
    temporal = normalize_temporal_postprocessing_settings(
        sequence_decoding_mode=sequence_decoding_mode,
        probability_smoothing_windows=probability_smoothing_windows,
        minimum_decoded_run_ms=minimum_decoded_run_ms,
    )
    baseline_path = global_baseline_path
    if normalized_machine_scopes and not baseline_path:
        baseline_path = get_ml_model_path()
    normalized_baseline = (
        _normalized_path(baseline_path)
        if baseline_path and os.path.isfile(_normalized_path(baseline_path))
        else None
    )

    resolved_minority_labels = (
        minority_labels
        if minority_labels is not None
        else (
            "2"
            if normalized_target in {
                TARGET_MODE_STABILITY_ONLY,
                TARGET_MODE_HIERARCHICAL_2PLUS3,
            }
            else "2,4,6"
        )
    )
    resolved_minority_boost = (
        float(minority_boost) if minority_boost is not None else 3.0
    )
    fixed_test_sources = load_fixed_test_split(fixed_test_split_path)
    cfg = MLConfig(
        axis="x",
        target_mode=normalized_target,
        window_revs=windowing.window_revs,
        min_window_samples=windowing.min_window_samples,
        max_window_samples=windowing.max_window_samples,
        step_ratio=windowing.step_ratio,
        target_step_duration_ms=windowing.target_step_duration_ms,
        normalize=True,
        split_mode="operating_condition",
        fixed_test_sources=fixed_test_sources,
        use_class_rebalancing=True,
        minority_labels=resolved_minority_labels,
        minority_boost=resolved_minority_boost,
        transition_target=str(transition_target or "transition"),
        entry_exit_stability=str(entry_exit_stability or "include"),
        rf_hyperparam_search=True,
        seq_decode_enabled=temporal.enabled,
        seq_decode_mode=temporal.sequence_decoding_mode,
        seq_proba_smooth_windows=(
            temporal.probability_smoothing_windows
        ),
        seq_min_run_windows=DEFAULT_MINIMUM_RUN_WINDOWS,
        seq_min_run_duration_ms=temporal.minimum_decoded_run_ms,
        seq_use_strict_rules=temporal.enabled,
        seq_boundary_snap=normalized_target == TARGET_MODE_STABILITY_ONLY,
        drop_spindle_off_class=True,
        train_engaged_only=normalized_target == TARGET_MODE_STABILITY_ONLY,
        apply_engagement_gate=normalized_target == TARGET_MODE_STABILITY_ONLY,
    )
    _apply_algorithm_parameters(
        cfg,
        normalized_model_type,
        algorithm_params,
    )
    return TrainingRequest(
        labels_dir=normalized_labels,
        data_dir=normalized_data,
        model_path=normalized_output,
        model_type=normalized_model_type,
        target_mode=normalized_target,
        quick_defaults=bool(quick_defaults),
        config=cfg.to_dict(),
        val_ratio=val_ratio_value,
        seed=seed_value,
        limit_files=_optional_positive_int(limit_files),
        run_analysis_after_training=bool(run_analysis_after_training),
        machine_scope=normalized_scope,
        machine_scopes=normalized_machine_scopes,
        file_eligibility=normalized_file_eligibility,
        labeler_ids=normalized_labeler_ids,
        sample_rate_resolutions=normalized_sample_rate_resolutions,
        global_baseline_path=normalized_baseline,
    )


def training_request_from_config(
    *,
    labels_dir: str,
    data_dir: str,
    model_path: str,
    model_type: str,
    cfg: MLConfig,
    val_ratio: float,
    seed: int,
    limit_files: int | None,
    run_analysis_after_training: bool,
    machine_scope: str = "global",
) -> TrainingRequest:
    """Adapt the expert terminal form to the shared training contract."""

    normalized_labels = _require_existing_directory(labels_dir, "Labels directory")
    normalized_data = _require_existing_directory(data_dir, "Measurement data directory")
    normalized_output = _require_model_path(model_path)
    return TrainingRequest(
        labels_dir=normalized_labels,
        data_dir=normalized_data,
        model_path=normalized_output,
        model_type=str(model_type),
        target_mode=normalize_target_mode(cfg.target_mode),
        quick_defaults=False,
        config=cfg.to_dict(),
        val_ratio=float(val_ratio),
        seed=int(seed),
        limit_files=_optional_positive_int(limit_files),
        run_analysis_after_training=bool(run_analysis_after_training),
        machine_scope=machine_scope_key(
            normalize_machine_scopes(
                None,
                legacy_scope=machine_scope,
            )
        ),
        machine_scopes=normalize_machine_scopes(
            None,
            legacy_scope=machine_scope,
        ),
        # Preserve the historical terminal Workbench behaviour unless an
        # expert-facing selector is added there in a future schema revision.
        file_eligibility=FILE_ELIGIBILITY_ALL,
        labeler_ids=(),
        global_baseline_path=(
            _normalized_path(get_ml_model_path())
            if normalize_machine_scope(machine_scope) != "global"
            else None
        ),
    )


def validate_training_request(request: TrainingRequest) -> TrainingRequest:
    """Validate a deserialized request without changing its expert settings."""

    if request.schema_version != REQUEST_SCHEMA_VERSION:
        raise WorkbenchValidationError(
            f"Unsupported ML request schema version: {request.schema_version}."
        )
    _require_existing_directory(request.labels_dir, "Labels directory")
    _require_existing_directory(request.data_dir, "Measurement data directory")
    _require_model_path(request.model_path)
    normalized_target = normalize_target_mode(request.target_mode)
    if normalized_target not in SUPPORTED_TARGET_MODES:
        raise WorkbenchValidationError(f"Unsupported target mode: {request.target_mode}")
    normalized_model_type = str(request.model_type or "").strip().lower()
    if normalized_model_type not in {
        "rf_only",
        "rf",
        "random_forest",
        "svm",
        "svc",
        "centroid",
        "logreg",
        "logistic",
    }:
        raise WorkbenchValidationError(
            f"Unsupported training algorithm: {request.model_type!r}."
        )
    if (
        normalized_target == TARGET_MODE_HIERARCHICAL_2PLUS3
        and normalized_model_type
        not in {"rf_only", "rf", "random_forest", "svm", "svc"}
    ):
        raise WorkbenchValidationError(
            "Hierarchical 2+3 requires Random Forest or SVM."
        )
    if not 0.05 <= float(request.val_ratio) <= 0.4:
        raise WorkbenchValidationError("Validation share must be between 0.05 and 0.4.")
    if int(request.seed) < 0:
        raise WorkbenchValidationError("Random seed must be non-negative.")
    normalized_machine_scopes = normalize_machine_scopes(
        request.machine_scopes,
        legacy_scope=request.machine_scope,
    )
    if machine_scope_key(normalized_machine_scopes) != request.machine_scope:
        raise WorkbenchValidationError(
            "Machine scope metadata does not match the selected machine list."
        )
    try:
        normalized_file_eligibility = normalize_file_eligibility(
            request.file_eligibility
        )
    except ValueError as exc:
        raise WorkbenchValidationError(str(exc)) from exc
    if normalized_file_eligibility != request.file_eligibility:
        raise WorkbenchValidationError(
            "File-eligibility metadata is not normalized."
        )
    normalized_labeler_ids = normalize_training_labeler_ids(
        request.labeler_ids
    )
    if normalized_labeler_ids != tuple(request.labeler_ids):
        raise WorkbenchValidationError(
            "Selected labeler IDs are not normalized and sorted."
        )
    normalized_sample_rate_resolutions = _validated_sample_rate_resolutions(
        request.sample_rate_resolutions
    )
    if normalized_sample_rate_resolutions != tuple(
        request.sample_rate_resolutions
    ):
        raise WorkbenchValidationError(
            "Confirmed sample-rate resolutions are not normalized and sorted."
        )
    cfg = MLConfig.from_dict(dict(request.config))
    try:
        overlap_percent = (1.0 - float(cfg.step_ratio)) * 100.0
    except (TypeError, ValueError) as exc:
        raise WorkbenchValidationError(
            "Window step ratio must be numeric."
        ) from exc
    normalize_windowing_settings(
        window_revs=cfg.window_revs,
        min_window_samples=cfg.min_window_samples,
        max_window_samples=cfg.max_window_samples,
        overlap_percent=overlap_percent,
        prediction_spacing_mode=(
            PREDICTION_SPACING_MODE_FIXED_MS
            if cfg.target_step_duration_ms is not None
            else PREDICTION_SPACING_MODE_OVERLAP
        ),
        prediction_spacing_ms=(
            cfg.target_step_duration_ms
            if cfg.target_step_duration_ms is not None
            else DEFAULT_PREDICTION_SPACING_MS
        ),
    )
    normalize_temporal_postprocessing_settings(
        sequence_decoding_mode=(
            cfg.seq_decode_mode if cfg.seq_decode_enabled else "off"
        ),
        probability_smoothing_windows=cfg.seq_proba_smooth_windows,
        minimum_decoded_run_ms=cfg.seq_min_run_duration_ms,
    )
    if normalized_model_type in {"rf_only", "rf", "random_forest"}:
        _apply_algorithm_parameters(cfg, "rf_only", None)
    elif normalized_model_type in {"svm", "svc"}:
        _apply_algorithm_parameters(cfg, "svm", None)
    if tuple(request.config.get("selected_feature_names") or ()) != PRELABEL_FEATURE_NAMES:
        raise WorkbenchValidationError(
            "This training configuration uses an unsupported feature set. "
            "Create a new request for the ordered 11-feature prelabeling schema."
        )
    return request


def _measurement_numeric(
    measurement: Mapping[str, Any],
    key: str,
) -> float | None:
    value = measurement.get(key)
    if isinstance(value, Mapping):
        value = value.get("nominal")
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    return numeric if numeric > 0 else None


def _sample_rate_resolution_map(
    values: Sequence[TrainingSampleRateResolution],
) -> dict[str, TrainingSampleRateResolution]:
    """Return confirmed rates keyed like the machine-level training lookup."""

    return {
        normalize_machine_scope(resolution.machine_slug)
        or "__unknown_machine__": resolution
        for resolution in values
    }


def _audit_sample_rate(
    *,
    measurement: Mapping[str, Any],
    machine_name: str,
    source_filename: str,
    project_key: str = "",
    project_settings: Mapping[str, Any] | None = None,
    confirmed_resolutions: Mapping[str, TrainingSampleRateResolution],
) -> tuple[float | None, str | None]:
    """Resolve the same cheap sample-rate sources used by the trainer."""

    annotation_rate = _measurement_numeric(measurement, "sample_rate_hz")
    default_rate = annotation_rate
    default_source = "annotation_metadata"
    annotation_scope = project_machine_scope(project_key, machine_name)
    resolution = next(
        (
            confirmed_resolutions[key]
            for key in (
                annotation_scope,
                machine_slug(machine_name),
                "__unknown_machine__",
            )
            if key and key in confirmed_resolutions
        ),
        None,
    )
    if default_rate is None and resolution is not None:
        default_rate = float(resolution.sample_rate_hz)
        default_source = str(resolution.source)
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
        numeric = float(value)
    except (TypeError, ValueError):
        return None, None
    if not math.isfinite(numeric) or numeric <= 0.0:
        return None, None
    return numeric, str(source) if source else None


def _annotation_project_settings(
    payload: Mapping[str, Any],
    *,
    data_dir: str,
    machine_name: str,
) -> Mapping[str, Any]:
    """Load portable project settings referenced by one annotation."""

    project_name = annotation_project_name(payload)
    if not project_name or not machine_name:
        return {}
    return machine_settings_for_project_folder(
        data_dir=data_dir,
        project_name=project_name,
        machine_name=machine_name,
    )


def _audit_label_id(label_id: int, target_mode: str) -> int:
    if (
        target_mode == TARGET_MODE_HIERARCHICAL_2PLUS3
        and label_id not in {0, 1, 2, 3}
    ):
        # Entry/exit are evaluated operationally as transition.
        return 2
    return int(label_id)


def _format_audit_exception(exc: Exception, *, limit: int = 120) -> str:
    """Return a compact, single-line exception description for the GUI."""

    detail = " ".join(str(exc).split())
    description = (
        f"{type(exc).__name__}: {detail}"
        if detail
        else type(exc).__name__
    )
    if len(description) <= limit:
        return description
    return description[: max(1, limit - 3)].rstrip() + "..."


def _format_audit_issue_examples(
    issues: Sequence[tuple[str, Sequence[str]]],
    *,
    limit: int = 5,
) -> str:
    """Format a bounded list of affected annotation files and reasons."""

    visible = issues[:limit]
    examples = [
        f"{filename} ({', '.join(details)})"
        for filename, details in visible
    ]
    remaining = len(issues) - len(visible)
    if remaining > 0:
        examples.append(f"plus {remaining} more")
    return "; ".join(examples)


def discover_training_machines(
    labels_dir: str,
) -> list[TrainingMachineOption]:
    """Discover selectable machines from saved annotation metadata."""

    directory = _require_existing_directory(
        labels_dir,
        "Labels directory",
    )
    counts: dict[str, int] = {}
    display_counts: dict[str, dict[str, int]] = {}
    project_keys: dict[str, str] = {}
    for name in sorted(os.listdir(directory)):
        if (
            not name.lower().endswith(".json")
            or name.lower() == "scan_cache.json"
        ):
            continue
        path = os.path.join(directory, name)
        try:
            payload = _read_training_annotation(path)
        except (DataExchangeValidationError, OSError, ValueError):
            continue
        if not isinstance(payload, Mapping):
            continue
        display_name = annotation_machine_name(payload)
        scope = annotation_machine_scope(payload) or machine_slug(display_name)
        if not scope:
            continue
        counts[scope] = counts.get(scope, 0) + 1
        names = display_counts.setdefault(scope, {})
        display = str(display_name).strip() or scope
        names[display] = names.get(display, 0) + 1
        project_keys[scope] = annotation_project_key(payload)

    options: list[TrainingMachineOption] = []
    for scope, count in counts.items():
        display_name = sorted(
            display_counts.get(scope, {scope: 1}).items(),
            key=lambda item: (-item[1], item[0].casefold()),
        )[0][0]
        options.append(
            TrainingMachineOption(
                slug=scope,
                display_name=display_name,
                label_file_count=int(count),
                project_key=project_keys.get(scope, ""),
            )
        )
    options.sort(
        key=lambda option: (
            option.display_name.casefold(),
            option.slug,
        )
    )
    return options


def discover_training_labelers(
    labels_dir: str,
) -> list[TrainingLabelerOption]:
    """Discover selectable labelers from saved annotation label sets."""

    directory = _require_existing_directory(
        labels_dir,
        "Labels directory",
    )
    counts: dict[str, int] = {}
    for name in sorted(os.listdir(directory)):
        if (
            not name.lower().endswith(".json")
            or name.lower() == "scan_cache.json"
        ):
            continue
        path = os.path.join(directory, name)
        try:
            payload = _read_training_annotation(path)
        except (DataExchangeValidationError, OSError, ValueError):
            continue
        if not isinstance(payload, Mapping):
            continue
        seen_in_file: set[str] = set()
        raw_label_sets = payload.get("label_sets")
        if not isinstance(raw_label_sets, list):
            continue
        for label_set in raw_label_sets:
            if not isinstance(label_set, Mapping):
                continue
            labeler_ids = normalize_training_labeler_ids(
                (label_set.get("labeler_id"),)
            )
            if not labeler_ids:
                continue
            labeler_id = labeler_ids[0]
            if labeler_id in seen_in_file:
                continue
            seen_in_file.add(labeler_id)
            counts[labeler_id] = counts.get(labeler_id, 0) + 1
    return [
        TrainingLabelerOption(
            labeler_id=labeler_id,
            label_file_count=int(count),
        )
        for labeler_id, count in sorted(
            counts.items(),
            key=lambda item: item[0].casefold(),
        )
    ]


def _summarize_window_geometries(
    geometries: Sequence[WindowGeometry],
    cfg: MLConfig,
) -> TrainingWindowGeometryAudit | None:
    """Aggregate file-level geometry without hiding cross-machine variation."""

    if not geometries:
        return None
    window_samples = [int(item.window_samples) for item in geometries]
    window_durations = [
        float(item.window_duration_ms) for item in geometries
    ]
    step_durations = [
        float(item.step_duration_ms) for item in geometries
    ]
    sequence_decoding_mode = (
        str(cfg.seq_decode_mode or "viterbi")
        if cfg.seq_decode_enabled
        else "off"
    )
    temporal_resolutions = [
        describe_temporal_resolution(
            item,
            sequence_decoding_mode=sequence_decoding_mode,
            probability_smoothing_windows=cfg.seq_proba_smooth_windows,
            minimum_decoded_run_ms=cfg.seq_min_run_duration_ms,
            fallback_minimum_run_windows=cfg.seq_min_run_windows,
        )
        for item in geometries
    ]
    minimum_run_durations = [
        float(item.minimum_decoded_run_duration_ms)
        for item in temporal_resolutions
    ]
    evidence_support_durations = [
        float(item.evidence_support_duration_ms)
        for item in temporal_resolutions
    ]
    effective_revolutions = [
        float(item.effective_revolutions)
        for item in geometries
        if item.effective_revolutions is not None
    ]
    # Training currently requires a usable RPM, but keep this helper robust for
    # future time-based training by falling back to the requested value.
    if not effective_revolutions:
        effective_revolutions = [float(cfg.window_revs)]
    return TrainingWindowGeometryAudit(
        files_evaluated=len(geometries),
        requested_revolutions=float(cfg.window_revs),
        requested_overlap_percent=(
            100.0 * (1.0 - float(cfg.step_ratio))
        ),
        window_samples_min=min(window_samples),
        window_samples_median=float(statistics.median(window_samples)),
        window_samples_max=max(window_samples),
        window_duration_ms_min=min(window_durations),
        window_duration_ms_median=float(
            statistics.median(window_durations)
        ),
        window_duration_ms_max=max(window_durations),
        step_duration_ms_min=min(step_durations),
        step_duration_ms_median=float(
            statistics.median(step_durations)
        ),
        step_duration_ms_max=max(step_durations),
        effective_revolutions_min=min(effective_revolutions),
        effective_revolutions_median=float(
            statistics.median(effective_revolutions)
        ),
        effective_revolutions_max=max(effective_revolutions),
        minimum_clamped_files=sum(
            item.clamp == "minimum" for item in geometries
        ),
        maximum_clamped_files=sum(
            item.clamp == "maximum" for item in geometries
        ),
        prediction_spacing_mode=(
            PREDICTION_SPACING_MODE_FIXED_MS
            if cfg.target_step_duration_ms is not None
            else PREDICTION_SPACING_MODE_OVERLAP
        ),
        requested_prediction_spacing_ms=cfg.target_step_duration_ms,
        step_clamped_files=sum(
            item.step_clamped_to_window for item in geometries
        ),
        sequence_decoding_mode=sequence_decoding_mode,
        probability_smoothing_windows=(
            temporal_resolutions[0].probability_smoothing_windows
        ),
        minimum_decoded_run_ms_requested=cfg.seq_min_run_duration_ms,
        minimum_decoded_run_ms_min=min(minimum_run_durations),
        minimum_decoded_run_ms_median=float(
            statistics.median(minimum_run_durations)
        ),
        minimum_decoded_run_ms_max=max(minimum_run_durations),
        evidence_support_ms_min=min(evidence_support_durations),
        evidence_support_ms_median=float(
            statistics.median(evidence_support_durations)
        ),
        evidence_support_ms_max=max(evidence_support_durations),
    )


def audit_training_data(request: TrainingRequest) -> TrainingDataAudit:
    """Estimate file/window/class coverage before launching the runner.

    The audit reads annotation metadata and label tracks only; it does not load
    measurement arrays or calculate features. Counts are therefore explicitly
    estimates. The final bundle remains the authoritative record of windows
    that survived source loading, feature extraction, and training filters.
    """

    import numpy as np

    validate_training_request(request)
    confirmed_sample_rates = _sample_rate_resolution_map(
        request.sample_rate_resolutions
    )
    cfg = MLConfig.from_dict(dict(request.config))
    target_mode = normalize_target_mode(request.target_mode)
    expected_scopes = normalize_machine_scopes(
        request.machine_scopes,
        legacy_scope=request.machine_scope,
    )
    expected_scope_set = set(expected_scopes)
    paths = [
        os.path.join(request.labels_dir, name)
        for name in sorted(os.listdir(request.labels_dir))
        if name.lower().endswith(".json")
        and name.lower() != "scan_cache.json"
    ]
    scanned = len(paths)
    matched = 0
    estimated_windows = 0
    class_window_counts: dict[int, int] = {}
    class_measurement_keys: dict[int, set[str]] = {}
    metadata_issues: list[tuple[str, tuple[str, ...]]] = []
    unreadable_issues: list[tuple[str, tuple[str, ...]]] = []
    window_geometry_by_measurement: dict[str, WindowGeometry] = {}
    excluded_by_file_eligibility = 0
    excluded_by_labeler = 0
    labeler_ids_used: set[str] = set()
    measurement_annotation_counts: dict[str, int] = {}
    unresolved_sample_rate_data: dict[str, dict[str, Any]] = {}
    resolved_sample_rates_by_machine: dict[str, set[float]] = {}
    selected_inputs: list[
        tuple[str, Mapping[str, Any], Any]
    ] = []

    for label_path in paths:
        label_filename = os.path.basename(label_path)
        try:
            payload = _read_training_annotation(label_path)
        except (DataExchangeValidationError, OSError, ValueError) as exc:
            unreadable_issues.append(
                (
                    label_filename,
                    (
                        "annotation JSON could not be read: "
                        f"{_format_audit_exception(exc)}",
                    ),
                )
            )
            continue
        if not isinstance(payload, dict):
            unreadable_issues.append(
                (
                    label_filename,
                    ("top-level annotation JSON is not an object",),
                )
            )
            continue
        if expected_scope_set and not annotation_matches_machine_scopes(
            payload,
            expected_scopes,
        ):
            continue
        selections, exclusion_reason = select_training_label_sets(
            payload,
            file_eligibility=request.file_eligibility,
            labeler_ids=request.labeler_ids,
        )
        if not selections:
            if exclusion_reason == "labeler_not_selected":
                excluded_by_labeler += 1
            elif exclusion_reason in {
                "file_not_eligible",
                "no_label_sets",
                "no_valid_label_sets",
            }:
                excluded_by_file_eligibility += 1
            continue
        for selection in selections:
            if (
                request.limit_files is not None
                and len(selected_inputs) >= request.limit_files
            ):
                break
            selected_inputs.append((label_path, payload, selection))
        if (
            request.limit_files is not None
            and len(selected_inputs) >= request.limit_files
        ):
            break

    for label_path, payload, selection in selected_inputs:
        label_filename = os.path.basename(label_path)
        matched += 1
        if selection.labeler_id:
            labeler_ids_used.add(selection.labeler_id)
        measurement = payload.get("measurement")
        measurement = (
            measurement if isinstance(measurement, Mapping) else {}
        )
        measurement_key = str(
            measurement.get("source_checksum_sha256")
            or measurement.get("relative_source_path")
            or measurement.get("measurement_key")
            or label_path
        )
        measurement_annotation_counts[measurement_key] = (
            measurement_annotation_counts.get(measurement_key, 0) + 1
        )

        sample_count_value = _measurement_numeric(
            measurement,
            "sample_count",
        )
        audit_machine = annotation_machine_name(payload)
        audit_project_key = annotation_project_key(payload)
        audit_project_reference = (
            annotation_project_id(payload) or audit_project_key
        )
        audit_project_settings = _annotation_project_settings(
            payload,
            data_dir=request.data_dir,
            machine_name=audit_machine,
        )
        audit_source_name = (
            os.path.basename(
                str(measurement.get("relative_source_path") or "")
            )
            or label_filename
        )
        fs, _sample_rate_source = _audit_sample_rate(
            measurement=measurement,
            machine_name=audit_machine,
            source_filename=audit_source_name,
            project_key=audit_project_reference,
            project_settings=audit_project_settings,
            confirmed_resolutions=confirmed_sample_rates,
        )
        machine_key = (
            annotation_machine_scope(payload)
            or machine_slug(audit_machine)
            or "__unknown_machine__"
        )
        if fs is None:
            group_data = unresolved_sample_rate_data.setdefault(
                machine_key,
                {
                    "machine_slug": machine_slug(audit_machine),
                    "machine_scope": machine_key,
                    "machine_name": audit_machine or "Unknown machine",
                    "selected_label_sets": 0,
                    "measurement_keys": set(),
                    "label_files": set(),
                },
            )
            group_data["selected_label_sets"] += 1
            group_data["measurement_keys"].add(measurement_key)
            group_data["label_files"].add(label_filename)
        else:
            resolved_sample_rates_by_machine.setdefault(
                machine_key,
                set(),
            ).add(float(fs))
        rpm = _measurement_numeric(measurement, "spindle_rpm")
        if rpm is None:
            # Cheap fallback the fast audit can do without loading the source:
            # explicit RPM override or a per-machine default. The encoder-derived
            # RPM that training also uses needs the signal and is not checked here.
            if audit_machine:
                fallback_rpm = get_spindle_speed(
                    audit_machine,
                    audit_source_name,
                    **(
                        {"project_key": audit_project_reference}
                        if audit_project_reference
                        else {}
                    ),
                    **(
                        {"project_settings": audit_project_settings}
                        if audit_project_settings
                        else {}
                    ),
                )
                if fallback_rpm is not None and float(fallback_rpm) > 0:
                    rpm = float(fallback_rpm)
        missing_fields = tuple(
            field_name
            for field_name, value in (
                ("sample count", sample_count_value),
                ("sample rate", fs),
                ("RPM", rpm),
            )
            if value is None
        )
        if missing_fields:
            metadata_issues.append((label_filename, missing_fields))
            continue
        sample_count = int(sample_count_value)
        try:
            labeler_kwargs = (
                {"labeler_id": selection.labeler_id}
                if selection.labeler_id
                else {}
            )
            if target_mode in {
                TARGET_MODE_LEGACY_MULTICLASS,
                TARGET_MODE_TRACK_AWARE_MULTICLASS,
                TARGET_MODE_HIERARCHICAL_2PLUS3,
            }:
                tracks = load_label_tracks_from_annotation_json(
                    label_path,
                    sample_count,
                    fs,
                    **labeler_kwargs,
                )
                if tracks is None:
                    unreadable_issues.append(
                        (
                            label_filename,
                            ("track-aware labels could not be reconstructed",),
                        )
                    )
                    continue
                if target_mode == TARGET_MODE_LEGACY_MULTICLASS:
                    labels, confidence = (
                        build_legacy_multiclass_training_targets(tracks)
                    )
                else:
                    labels, confidence = build_track_aware_training_targets(
                        tracks
                    )
            else:
                labels, confidence = load_flat_labels_from_annotation_json(
                    label_path,
                    sample_count,
                    fs,
                    **labeler_kwargs,
                )
        except Exception as exc:
            unreadable_issues.append(
                (
                    label_filename,
                    (
                        "labels could not be reconstructed: "
                        f"{_format_audit_exception(exc)}",
                    ),
                )
            )
            continue
        if labels is None:
            unreadable_issues.append(
                (
                    label_filename,
                    ("labels could not be reconstructed",),
                )
            )
            continue
        labels = np.asarray(labels, dtype=int)
        confidence = (
            np.asarray(confidence, dtype=float)
            if confidence is not None
            else np.ones(labels.size, dtype=float)
        )
        n = min(sample_count, labels.size, confidence.size)
        geometry = describe_window_geometry(
            sample_rate_hz=fs,
            rpm=rpm,
            window_revs=cfg.window_revs,
            min_window_samples=cfg.min_window_samples,
            max_window_samples=cfg.max_window_samples,
            overlap_percent=100.0 * (1.0 - float(cfg.step_ratio)),
            prediction_spacing_mode=(
                PREDICTION_SPACING_MODE_FIXED_MS
                if cfg.target_step_duration_ms is not None
                else PREDICTION_SPACING_MODE_OVERLAP
            ),
            prediction_spacing_ms=(
                cfg.target_step_duration_ms
                if cfg.target_step_duration_ms is not None
                else DEFAULT_PREDICTION_SPACING_MS
            ),
        )
        window_geometry_by_measurement.setdefault(
            measurement_key,
            geometry,
        )
        win = geometry.window_samples
        step = geometry.step_samples
        file_classes: set[int] = set()
        for start in range(0, max(0, n - win), step):
            label_id = int(
                _majority_label(
                    labels[start : start + win],
                    confidence[start : start + win],
                )
            )
            if (
                target_mode == TARGET_MODE_LEGACY_MULTICLASS
                and str(cfg.entry_exit_stability).strip().lower() == "discard"
                and label_id in {4, 6}
            ):
                continue
            transition_policy = str(cfg.transition_target).strip().lower()
            if label_id == 2:
                if transition_policy == "discard":
                    # Hierarchical targets still use these rows in their
                    # engagement stage. Other targets remove them entirely.
                    if target_mode != TARGET_MODE_HIERARCHICAL_2PLUS3:
                        continue
                elif transition_policy == "stable":
                    label_id = 1
                elif transition_policy == "unstable":
                    label_id = 0
            if (
                target_mode == TARGET_MODE_STABILITY_ONLY
                and label_id not in STABILITY_ONLY_LABEL_IDS
            ):
                continue
            if (
                target_mode == TARGET_MODE_TRACK_AWARE_MULTICLASS
                and label_id not in TRACK_AWARE_LABEL_IDS
            ):
                continue
            if (
                target_mode == TARGET_MODE_HIERARCHICAL_2PLUS3
                and label_id not in HIERARCHICAL_SOURCE_LABEL_IDS
            ):
                continue
            audit_id = _audit_label_id(label_id, target_mode)
            class_window_counts[audit_id] = (
                class_window_counts.get(audit_id, 0) + 1
            )
            file_classes.add(audit_id)
            estimated_windows += 1
        for label_id in file_classes:
            class_measurement_keys.setdefault(label_id, set()).add(
                measurement_key
            )

    class_file_counts = {
        int(label_id): len(measurement_keys)
        for label_id, measurement_keys in class_measurement_keys.items()
    }

    transition_policy = str(cfg.transition_target).strip().lower()
    stability_expected_labels = (
        [0, 1]
        if transition_policy in {"stable", "unstable", "discard"}
        else sorted(STABILITY_ONLY_LABEL_IDS)
    )
    if target_mode == TARGET_MODE_STABILITY_ONLY:
        expected_labels = stability_expected_labels
    elif target_mode == TARGET_MODE_HIERARCHICAL_2PLUS3:
        # The fast audit has one source-label count rather than separate
        # engagement/stability-stage counts. Keep all operational source
        # classes visible here; the trained bundle records the authoritative
        # stage-specific discard counts.
        expected_labels = [0, 1, 2, 3]
    elif target_mode == TARGET_MODE_TRACK_AWARE_MULTICLASS:
        expected_labels = sorted(TRACK_AWARE_LABEL_IDS)
    else:
        expected_labels = sorted(class_window_counts)

    duplicate_measurements = sum(
        count > 1 for count in measurement_annotation_counts.values()
    )
    unique_measurements = len(measurement_annotation_counts)
    suggested_sample_rate = get_machine_default_sample_rate_hz()
    unresolved_groups: list[UnresolvedSampleRateGroup] = []
    for group_key, group_data in sorted(
        unresolved_sample_rate_data.items(),
        key=lambda item: str(item[1]["machine_name"]).casefold(),
    ):
        observed_rates = resolved_sample_rates_by_machine.get(
            group_key,
            set(),
        )
        if len(observed_rates) == 1:
            proposal = next(iter(observed_rates))
            proposal_source = "selected_machine_consensus"
        else:
            proposal = suggested_sample_rate
            proposal_source = (
                SAMPLE_RATE_SUGGESTION_SOURCE_METADATA_DEFAULT
                if proposal is not None else "manual_entry"
            )
        unresolved_groups.append(
            UnresolvedSampleRateGroup(
                machine_slug=str(group_data["machine_scope"]),
                machine_name=str(group_data["machine_name"]),
                selected_label_sets=int(group_data["selected_label_sets"]),
                unique_measurements=len(group_data["measurement_keys"]),
                label_files=tuple(sorted(group_data["label_files"])),
                suggested_sample_rate_hz=proposal,
                suggestion_source=proposal_source,
            )
        )
    unresolved_sample_rate_groups = tuple(unresolved_groups)
    warnings_list: list[str] = []
    if unique_measurements < MIN_MACHINE_FILES:
        warnings_list.append(
            f"Only {unique_measurements} independent source measurement"
            f"{'' if unique_measurements == 1 else 's'} represented by "
            f"{matched} selected label set{'' if matched == 1 else 's'} "
            "match the machine, file-eligibility, and labeler filters. "
            "Training keeps every source measurement in exactly one of the "
            "train, model-selection, calibration, or test partitions to avoid "
            "data leakage. At least "
            f"{MIN_MACHINE_FILES} usable source files are recommended so these "
            "partitions can contain independent measurements."
        )

    if metadata_issues:
        missing_field_counts = {
            field_name: sum(
                field_name in missing_fields
                for _filename, missing_fields in metadata_issues
            )
            for field_name in ("sample count", "sample rate", "RPM")
        }
        missing_summary = ", ".join(
            f"{count} missing {field_name}"
            for field_name, count in missing_field_counts.items()
            if count
        )
        warnings_list.append(
            f"{len(metadata_issues)} matching annotation file"
            f"{'' if len(metadata_issues) == 1 else 's'} "
            f"{'was' if len(metadata_issues) == 1 else 'were'} omitted from "
            "this fast audit's window, class, and temporal "
            f"estimates because annotation metadata is incomplete "
            f"({missing_summary}). Affected files: "
            f"{_format_audit_issue_examples(metadata_issues)}. "
            "This does not automatically exclude them from training: training "
            "derives sample count from the source signal and resolves sample "
            "rate from file configuration, annotation metadata, an explicitly "
            "confirmed training value, or an existing per-machine default. It "
            "resolves RPM from the encoder signal when present, then nominal "
            "metadata, then a per-machine default; tooth count comes from the "
            "cutter database or a per-machine default. This fast audit cannot "
            "read the encoder, so files resolvable only that way still appear "
            "here. A file is skipped only if a value stays unresolved after all "
            "sources; nothing is guessed. The authoritative reasons are stored "
            "in Model details > "
            "Overview > Technical details > Complete dataset manifest > "
            "skipped_records."
        )

    if unresolved_sample_rate_groups:
        affected_label_sets = sum(
            group.selected_label_sets
            for group in unresolved_sample_rate_groups
        )
        affected_measurements = sum(
            group.unique_measurements
            for group in unresolved_sample_rate_groups
        )
        warnings_list.append(
            f"{affected_label_sets} selected label set"
            f"{'' if affected_label_sets == 1 else 's'} across "
            f"{affected_measurements} source measurement"
            f"{'' if affected_measurements == 1 else 's'} still require a "
            "sample rate. Training is blocked until every listed machine "
            "value has been reviewed and explicitly confirmed. The proposed "
            "values are editable and may be used for this run only or saved "
            "as per-machine defaults."
        )

    if unreadable_issues:
        warnings_list.append(
            f"{len(unreadable_issues)} scanned annotation file"
            f"{'' if len(unreadable_issues) == 1 else 's'} could not be fully "
            "included in this audit. Affected files: "
            f"{_format_audit_issue_examples(unreadable_issues)}. "
            "Training retries label reconstruction with the loaded source "
            "signal where possible; remaining failures are skipped and "
            "recorded in Model details > Overview > Technical details > "
            "Complete dataset manifest > skipped_records."
        )

    for label_id in expected_labels:
        windows = class_window_counts.get(int(label_id), 0)
        files = class_file_counts.get(int(label_id), 0)
        if (
            windows >= MIN_MACHINE_WINDOWS_PER_CLASS
            and files >= MIN_MACHINE_FILES_PER_CLASS
        ):
            continue
        class_name = LABEL_NAMES.get(int(label_id), "Unknown")
        warnings_list.append(
            f"{class_name} (class {label_id}): this audit estimates "
            f"{windows} window{'' if windows == 1 else 's'} across "
            f"{files} source file{'' if files == 1 else 's'}. The recommended "
            f"minimum is {MIN_MACHINE_WINDOWS_PER_CLASS} windows across "
            f"{MIN_MACHINE_FILES_PER_CLASS} independent source files for "
            "meaningful file-held-out evaluation."
        )

    if duplicate_measurements:
        warnings_list.append(
            f"{duplicate_measurements} source measurement"
            f"{'' if duplicate_measurements == 1 else 's'} "
            f"{'has' if duplicate_measurements == 1 else 'have'} more than "
            "one selected labeler annotation. Each annotation enters as a "
            "separate training example while all copies stay in the same "
            "file-held-out partition. This avoids split leakage, but it gives "
            "those measurements more weight and does not reconcile labeler "
            "disagreements."
        )

    return TrainingDataAudit(
        machine_scope=machine_scope_key(expected_scopes),
        machine_scopes=expected_scopes,
        scanned_label_files=scanned,
        matched_label_files=matched,
        estimated_windows=estimated_windows,
        class_window_counts={
            str(key): int(value)
            for key, value in sorted(class_window_counts.items())
        },
        class_file_counts={
            str(key): int(value)
            for key, value in sorted(class_file_counts.items())
        },
        warnings=tuple(warnings_list),
        window_geometry=_summarize_window_geometries(
            list(window_geometry_by_measurement.values()),
            cfg,
        ),
        file_eligibility=request.file_eligibility,
        selected_labeler_ids=tuple(request.labeler_ids),
        labeler_ids_used=tuple(sorted(labeler_ids_used)),
        excluded_by_file_eligibility=excluded_by_file_eligibility,
        excluded_by_labeler=excluded_by_labeler,
        duplicate_measurements=duplicate_measurements,
        selected_label_sets=matched,
        unique_measurements=unique_measurements,
        unresolved_sample_rate_groups=unresolved_sample_rate_groups,
    )


def _validate_machine_scope_contents(request: TrainingRequest) -> None:
    """Prevent direct service callers from silently training mixed machines."""

    expected_scopes = normalize_machine_scopes(
        request.machine_scopes,
        legacy_scope=request.machine_scope,
    )
    if not expected_scopes:
        return
    mismatches: list[str] = []
    matching = 0
    for name in sorted(os.listdir(request.labels_dir)):
        if not name.lower().endswith(".json") or name.lower() == "scan_cache.json":
            continue
        path = os.path.join(request.labels_dir, name)
        try:
            payload = _read_training_annotation(path)
        except (DataExchangeValidationError, OSError, ValueError):
            continue
        if not isinstance(payload, dict):
            continue
        if annotation_matches_machine_scopes(payload, expected_scopes):
            matching += 1
        else:
            mismatches.append(name)
    if mismatches:
        raise WorkbenchValidationError(
            "Machine-scoped training input contains annotations outside "
            f"{', '.join(expected_scopes)}. Use the ML runner snapshot filter. "
            f"First mismatch: {mismatches[0]}"
        )
    if matching == 0:
        raise WorkbenchValidationError(
            "No annotations match the selected machines: "
            + ", ".join(expected_scopes)
            + "."
        )


def run_training(
    request: TrainingRequest,
    *,
    progress_callback: ProgressCallback | None = None,
    trainer: Callable[..., Mapping[str, Any]] = train_from_aas,
    report_writer: Callable[..., tuple[str, str]] = write_model_evaluation_reports,
) -> TrainingResult:
    """Execute one validated training request without approving or activating it."""

    validate_training_request(request)
    _validate_machine_scope_contents(request)
    cfg = MLConfig.from_dict(dict(request.config))

    def emit(stage: str, message: str, fraction: float | None = None) -> None:
        if progress_callback is not None:
            progress_callback(stage, str(message), fraction)

    emit("training", "Starting model training ...", 0.0)
    sample_rate_resolution_payload = [
        asdict(resolution)
        for resolution in request.sample_rate_resolutions
    ]
    bundle = trainer(
        labels_dir=request.labels_dir,
        data_dir=request.data_dir,
        out_path=request.model_path,
        model_type=request.model_type,
        cfg=cfg,
        val_ratio=float(request.val_ratio),
        seed=int(request.seed),
        limit_files=request.limit_files,
        file_eligibility=request.file_eligibility,
        labeler_ids=request.labeler_ids,
        sample_rate_resolutions=sample_rate_resolution_payload,
        progress_callback=lambda message: emit("training", str(message), None),
    )
    if not isinstance(bundle, Mapping):
        raise TypeError("Training did not return a model bundle.")
    persisted_bundle = dict(bundle)
    selected_machine_scopes = normalize_machine_scopes(
        request.machine_scopes,
        legacy_scope=request.machine_scope,
    )
    persisted_bundle["machine_scope"] = machine_scope_key(
        selected_machine_scopes
    )
    persisted_bundle["machine_scopes"] = list(
        selected_machine_scopes
    )
    persisted_bundle["training_selection"] = {
        "file_eligibility": request.file_eligibility,
        "labeler_ids": list(request.labeler_ids),
        "labeler_scope": (
            "selected" if request.labeler_ids else "all"
        ),
    }
    persisted_bundle["sample_rate_resolutions"] = (
        sample_rate_resolution_payload
    )
    dataset_manifest = persisted_bundle.get("dataset")
    if isinstance(dataset_manifest, Mapping):
        dataset_manifest = dict(dataset_manifest)
        dataset_manifest["sample_rate_resolutions"] = (
            sample_rate_resolution_payload
        )
        persisted_bundle["dataset"] = dataset_manifest
    atomic_write_bytes(
        request.model_path,
        pickle.dumps(persisted_bundle),
    )
    bundle = persisted_bundle

    metrics_path: str | None = None
    report_path: str | None = None
    warning: str | None = None
    emit("reporting", "Writing evaluation reports ...", None)
    try:
        metrics_path, report_path = report_writer(request.model_path)
    except Exception as exc:
        warning = f"Model training succeeded, but report generation failed: {exc}"
    emit("training", "Training finished.", 1.0)
    return TrainingResult(
        model_path=_normalized_path(request.model_path),
        metrics_path=metrics_path,
        report_path=report_path,
        validation_metrics=dict(bundle.get("validation_metrics") or {}),
        warning=warning,
    )


def build_permutation_importance_request(
    *,
    model_path: str,
    labels_dir: str,
    data_dir: str,
    output_path: str | None = None,
    scorings: Sequence[str] = DEFAULT_SCORINGS,
    n_repeats: int = 10,
    max_eval_windows: int = 0,
    evaluation_mode: str = "test",
    val_ratio: float | None = None,
    seed: int | None = None,
    limit_files: int | None = None,
    hierarchical_component: str | None = None,
) -> PermutationImportanceRequest:
    normalized_model = _normalized_path(model_path)
    if not os.path.isfile(normalized_model):
        raise WorkbenchValidationError(f"Model does not exist: {normalized_model}")
    normalized_labels = _require_existing_directory(labels_dir, "Labels directory")
    normalized_data = _require_existing_directory(data_dir, "Measurement data directory")
    normalized_scorings = tuple(
        scoring
        for scoring in (str(value).strip().lower() for value in scorings)
        if scoring in {"balanced_accuracy", "f1_macro", "accuracy"}
    )
    if not normalized_scorings:
        raise WorkbenchValidationError("Select at least one supported scoring metric.")
    repeats = int(n_repeats)
    if repeats < 1:
        raise WorkbenchValidationError("Permutation repeats must be at least 1.")
    max_windows = int(max_eval_windows)
    if max_windows < 0:
        raise WorkbenchValidationError("Maximum evaluation windows cannot be negative.")
    mode = str(evaluation_mode or "test").strip().lower()
    if mode not in {"test", "validation", "full"}:
        raise WorkbenchValidationError(
            "Evaluation mode must be 'test', 'validation', or 'full'."
        )
    component = None if hierarchical_component in (None, "", "auto") else str(hierarchical_component)
    if component not in {None, "engagement", "stability"}:
        raise WorkbenchValidationError(
            "Hierarchical component must be engagement, stability, or auto."
        )
    suffix = "-".join(normalized_scorings)
    component_suffix = f".{component}" if component else ""
    normalized_output = _normalized_path(
        output_path
        or f"{normalized_model}{component_suffix}.permutation_importance.{suffix}.csv"
    )
    if not normalized_output.lower().endswith(".csv"):
        raise WorkbenchValidationError("Permutation-importance output must be a CSV file.")
    parent = os.path.dirname(normalized_output)
    if not os.path.isdir(parent):
        raise WorkbenchValidationError(f"Analysis output directory does not exist: {parent}")
    bundle = _read_bundle(normalized_model, allow_untrusted=True)
    selected_machine_scopes = bundle_machine_scopes(bundle)
    return PermutationImportanceRequest(
        model_path=normalized_model,
        labels_dir=normalized_labels,
        data_dir=normalized_data,
        output_path=normalized_output,
        scorings=normalized_scorings,
        n_repeats=repeats,
        max_eval_windows=max_windows,
        evaluation_mode=mode,
        val_ratio=None if val_ratio is None else float(val_ratio),
        seed=None if seed is None else int(seed),
        limit_files=_optional_positive_int(limit_files),
        hierarchical_component=component,
        machine_scope=machine_scope_key(selected_machine_scopes),
        machine_scopes=selected_machine_scopes,
    )


def validate_permutation_importance_request(
    request: PermutationImportanceRequest,
) -> PermutationImportanceRequest:
    return build_permutation_importance_request(
        model_path=request.model_path,
        labels_dir=request.labels_dir,
        data_dir=request.data_dir,
        output_path=request.output_path,
        scorings=request.scorings,
        n_repeats=request.n_repeats,
        max_eval_windows=request.max_eval_windows,
        evaluation_mode=request.evaluation_mode,
        val_ratio=request.val_ratio,
        seed=request.seed,
        limit_files=request.limit_files,
        hierarchical_component=request.hierarchical_component,
    )


def run_permutation_importance(
    request: PermutationImportanceRequest,
    *,
    progress_callback: ProgressCallback | None = None,
) -> PermutationImportanceResult:
    """Execute model-aligned permutation importance via the shared analysis engine."""

    validated = validate_permutation_importance_request(request)
    from labeling_tool.ml.workbench_analysis import (
        calculate_permutation_importance,
    )

    return calculate_permutation_importance(
        validated,
        progress_callback=progress_callback,
    )


def snapshot_label_files(
    labels_dir: str,
    *,
    limit_files: int | None = None,
) -> list[dict[str, Any]]:
    """Capture the label-file set used to make a run reproducible."""

    directory = _require_existing_directory(labels_dir, "Labels directory")
    paths = [
        os.path.join(directory, name)
        for name in sorted(os.listdir(directory))
        if name.lower().endswith(".json") and name.lower() != "scan_cache.json"
    ]
    if limit_files:
        paths = paths[: int(limit_files)]
    manifest: list[dict[str, Any]] = []
    for path in paths:
        stat_result = os.stat(path)
        manifest.append(
            {
                "path": _normalized_path(path),
                "name": os.path.basename(path),
                "mtime_ns": int(stat_result.st_mtime_ns),
                "size": int(stat_result.st_size),
            }
        )
    return manifest


def write_run_record(
    *,
    model_path: str,
    request_payload: Mapping[str, Any],
    label_snapshot: Sequence[Mapping[str, Any]],
    result_payload: Mapping[str, Any],
    split_manifest: Mapping[str, Any] | None = None,
) -> str:
    """Write the atomic ``<bundle>.run.json`` provenance sidecar."""

    run_path = _normalized_path(model_path) + ".run.json"
    payload = {
        "run_record_schema_version": RUN_RECORD_SCHEMA_VERSION,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "app_version": __version__,
        "runtime_versions": collect_runtime_versions(),
        "request": dict(request_payload),
        "label_snapshot": [dict(item) for item in label_snapshot],
        "split_manifest": dict(split_manifest or {}),
        "result": dict(result_payload),
    }
    atomic_write_json(run_path, payload, sort_keys=True)
    return run_path


def read_bundle_split_manifest(model_path: str) -> dict[str, Any]:
    """Return stored split provenance without changing trust or active state."""

    bundle = _read_bundle(model_path, allow_untrusted=True)
    manifest = dict(bundle.get("split_manifest") or {})
    # Bundles written before the pinned-split audit moved into the manifest keep
    # it beside it. Surfacing it from both places keeps those runs comparable
    # with new ones instead of silently dropping their provenance.
    legacy_pinned_audit = bundle.get("fixed_test_split")
    if legacy_pinned_audit and "fixed_test_split" not in manifest:
        manifest["fixed_test_split"] = legacy_pinned_audit
    return manifest


__all__ = [
    "DEFAULT_ML_MAX_WINDOW_SAMPLES",
    "DEFAULT_ML_MIN_WINDOW_SAMPLES",
    "DEFAULT_ML_STEP_RATIO",
    "DEFAULT_ML_WINDOW_REVS",
    "DEFAULT_PREDICTION_SPACING_MS",
    "DEFAULT_PROBABILITY_SMOOTHING_WINDOWS",
    "DEFAULT_SCORINGS",
    "FILE_ELIGIBILITY_ALL",
    "FILE_ELIGIBILITY_POLICIES",
    "FILE_ELIGIBILITY_RELEVANT_AND_USABLE",
    "ModelDetails",
    "ModelSummary",
    "PermutationImportanceRequest",
    "PermutationImportanceResult",
    "PREDICTION_SPACING_MODE_FIXED_MS",
    "PREDICTION_SPACING_MODE_OVERLAP",
    "ProgressCallback",
    "SAMPLE_RATE_PERSISTENCE_MACHINE_DEFAULT",
    "SAMPLE_RATE_PERSISTENCE_RUN",
    "SAMPLE_RATE_SOURCE_CONFIRMED_MACHINE_DEFAULT",
    "SAMPLE_RATE_SOURCE_CONFIRMED_RUN",
    "TARGET_MODE_HIERARCHICAL_2PLUS3",
    "TARGET_MODE_LEGACY_MULTICLASS",
    "TARGET_MODE_STABILITY_ONLY",
    "TARGET_MODE_TRACK_AWARE_MULTICLASS",
    "TrainingDataAudit",
    "TrainingLabelerOption",
    "TrainingMachineOption",
    "TrainingRequest",
    "TrainingResult",
    "TrainingSampleRateResolution",
    "TrainingWindowGeometryAudit",
    "TemporalPostprocessingSettings",
    "TemporalResolution",
    "WindowGeometry",
    "WindowingSettings",
    "WorkbenchValidationError",
    "UnresolvedSampleRateGroup",
    "activate_model",
    "approve_model",
    "audit_training_data",
    "build_permutation_importance_request",
    "build_training_sample_rate_resolution",
    "build_training_request",
    "describe_temporal_resolution",
    "describe_window_geometry",
    "discover_training_machines",
    "discover_training_labelers",
    "describe_machine_scope_mismatch",
    "ensure_model_activatable",
    "evaluate_model_approval_gates",
    "list_models",
    "load_feature_scatter_data",
    "normalize_windowing_settings",
    "normalize_temporal_postprocessing_settings",
    "persist_training_sample_rate_resolutions",
    "read_bundle_split_manifest",
    "read_model_details",
    "revoke_model",
    "run_permutation_importance",
    "run_training",
    "snapshot_label_files",
    "training_request_from_config",
    "validate_permutation_importance_request",
    "validate_training_request",
    "write_run_record",
]
