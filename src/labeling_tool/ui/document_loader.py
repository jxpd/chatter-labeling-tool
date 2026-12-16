# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Load and save measurement documents for the Qt UI."""

from __future__ import annotations

from dataclasses import dataclass, field
from glob import glob
import logging
import os
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from labeling_tool.label_state import (
    UNLABELED_LABEL_ID,
    UNLABELED_LABEL_NAME,
)
from labeling_tool.core.data_utils import (
    build_angle_batch_plan,
    build_tooth_frequency_profile_from_angles,
    build_tooth_frequency_profile_from_bisection,
    extract_signal_axes,
    get_number_of_teeth,
    get_sample_rate,
    get_sensor_factor,
    get_spindle_speed,
    has_usable_encoder_signal,
    load_data_safe,
    parse_metadata_from_filename,
    smooth_tooth_frequency_profile,
)
from labeling_tool.io.label_io import (
    find_database_snapshot_for_measurement,
    iter_label_json_paths,
    load_label_tracks_for_measurement,
    save_label_tracks_for_measurement,
)
from labeling_tool.io.annotation_json import (
    file_tags_allow_incomplete_labels,
    load_classification_sets_from_annotation_json,
    load_file_tags_from_annotation_json,
    load_label_comment_from_annotation_json,
    load_label_training_metadata_from_annotation_json,
)
from labeling_tool.io.label_errors import LabelLoadError
from labeling_tool.io.csv_import import is_likely_measurement_csv_path
from labeling_tool.label_schema import (
    DEFAULT_HUMAN_CONFIDENCE_WEIGHTS,
    ENGAGEMENT_LABELS,
    ENGAGEMENT_OUTSIDE_MATERIAL,
    ENGAGEMENT_UNKNOWN,
    HUMAN_CONFIDENCE_HIGH,
    LABEL_SOURCE_HEURISTIC_AUTO,
    LABEL_SOURCE_MANUAL_OVERRIDE,
    LABEL_REVIEW_MANUAL,
    LABEL_REVIEW_UNREVIEWED,
    STABILITY_LABELS,
    STABILITY_NA,
    STABILITY_REQUIRED_ENGAGEMENT_LABELS,
    compose_legacy_labels_from_tracks,
    empty_label_tracks,
    enforce_track_constraints,
    migrate_legacy_labels_to_tracks,
    migrate_track_aware_ml_labels_to_tracks,
    unreviewed_auto_label_mask,
)
from labeling_tool.ml.labeling_ml import (
    TARGET_MODE_TRACK_AWARE_MULTICLASS,
)
from labeling_tool.runtime_config import (
    get_default_labeler_id,
    get_machine_metadata_defaults,
    is_project_machine_measurement_path,
    get_min_valid_batches,
)
from labeling_tool.services.labeling_logic import (
    DETECTION_MODE_ML,
    DETECTION_MODE_OFF,
    MLModelUnavailableError,
    generate_proposal_result,
    get_detection_mode,
    get_detection_mode_display_name,
    get_detection_mode_live_source_id,
)
from labeling_tool.services.machine_identity import project_reference_from_metadata


MIN_VALID_BATCHES = get_min_valid_batches()
logger = logging.getLogger(__name__)

REQUIRED_METADATA_FIELDS = {
    "rpm": "Spindle speed (RPM)",
    "sample_rate": "Sample rate (Hz)",
    "num_teeth": "Number of teeth",
    "sensor_factor": "Encoder factor",
}

_METADATA_SOURCE_FIELDS = {
    "rpm": "rpm_source",
    "sample_rate": "sample_rate_source",
    "num_teeth": "teeth_source",
    "sensor_factor": "sensor_factor_source",
}

_CONFIRMATION_SOURCE_NAMES = {"filename", "title", "machine default"}


class MeasurementMetadataConfirmationRequired(ValueError):
    """Raised when the UI must collect or confirm measurement metadata."""

    def __init__(
        self,
        file_path: str,
        fields: list[str] | tuple[str, ...],
        *,
        missing_fields: list[str] | tuple[str, ...] = (),
        suggested_values: dict[str, Any] | None = None,
        field_sources: dict[str, Any] | None = None,
        optional_fields: list[str] | tuple[str, ...] = (),
    ):
        self.file_path = os.path.abspath(file_path)
        self.fields = tuple(str(field) for field in fields)
        self.missing_fields = tuple(str(field) for field in missing_fields)
        self.suggested_values = {
            str(field): value
            for field, value in dict(suggested_values or {}).items()
            if str(field) in self.fields
        }
        self.field_sources = {
            str(field): source
            for field, source in dict(field_sources or {}).items()
            if str(field) in self.fields
        }
        self.optional_fields = tuple(str(field) for field in optional_fields)
        field_names = ", ".join(
            REQUIRED_METADATA_FIELDS.get(field, field) for field in self.fields
        )
        if self.missing_fields:
            missing_names = ", ".join(
                REQUIRED_METADATA_FIELDS.get(field, field) for field in self.missing_fields
            )
            super().__init__(f"Measurement metadata needs input: {missing_names}")
        else:
            super().__init__(f"Measurement metadata needs confirmation: {field_names}")


class MissingMeasurementMetadataError(MeasurementMetadataConfirmationRequired):
    """Raised when loading requires measurement values that cannot be resolved."""

    def __init__(
        self,
        file_path: str,
        missing_fields: list[str] | tuple[str, ...],
        *,
        fields: list[str] | tuple[str, ...] | None = None,
        suggested_values: dict[str, Any] | None = None,
        field_sources: dict[str, Any] | None = None,
        optional_fields: list[str] | tuple[str, ...] = (),
    ):
        super().__init__(
            file_path,
            fields or missing_fields,
            missing_fields=missing_fields,
            suggested_values=suggested_values,
            field_sources=field_sources,
            optional_fields=optional_fields,
        )


def _positive_float_or_none(value: Any) -> float | None:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(parsed) or parsed <= 0:
        return None
    return parsed


def _apply_temporary_metadata_overrides(meta: dict, overrides: dict[str, Any] | None) -> None:
    for field, value in dict(overrides or {}).items():
        if field not in REQUIRED_METADATA_FIELDS:
            continue
        source_field = _METADATA_SOURCE_FIELDS[field]
        if value is None or (isinstance(value, str) and not value.strip()):
            meta[field] = None
            meta[source_field] = "Temporary input"
            continue
        parsed = _positive_float_or_none(value)
        if parsed is None:
            meta[field] = None
            meta[source_field] = "Temporary input"
            continue
        meta[field] = int(parsed) if field == "num_teeth" else float(parsed)
        meta[source_field] = "Temporary input"


def _source_requires_user_confirmation(source: Any) -> bool:
    normalized = str(source or "").strip().lower()
    return normalized in _CONFIRMATION_SOURCE_NAMES

ProgressCallback = Callable[[str], None]
CancelCallback = Callable[[], bool]


def _emit_progress(progress_callback: ProgressCallback | None, message: str) -> None:
    if progress_callback is None:
        return
    progress_callback(str(message))


def _raise_if_cancelled(cancel_callback: CancelCallback | None) -> None:
    if cancel_callback is not None and bool(cancel_callback()):
        raise InterruptedError("Measurement load canceled by user.")


@dataclass
class MeasurementDocument:
    """Runtime state for one loaded measurement in the PyQt application.

    The object is intentionally UI-facing: pages mutate it directly, then save
    through `save_measurement_document`. The two-track arrays are the source of
    truth; `labels` and `confidence` are the flat legacy compatibility view.
    """

    file_path: str
    data_dir: str | None
    signal_x: np.ndarray
    signal_y: Optional[np.ndarray]
    signal_z: Optional[np.ndarray]
    fs: float
    rpm: float | None
    num_teeth: int
    metadata: dict
    batch_plan: dict
    tooth_frequency_profile: dict
    labels: np.ndarray
    confidence: np.ndarray
    engagement_labels: np.ndarray
    engagement_confidence: np.ndarray
    engagement_source: np.ndarray
    engagement_review_status: np.ndarray
    engagement_human_confidence: np.ndarray
    stability_labels: np.ndarray
    stability_confidence: np.ndarray
    stability_source: np.ndarray
    stability_review_status: np.ndarray
    stability_human_confidence: np.ndarray
    smoothed_tooth_frequency_profile: dict | None = None
    label_comment: str = ""
    file_tags: list[str] = field(default_factory=list)
    auto_label_proba: np.ndarray | None = None
    auto_label_proba_classes: np.ndarray | None = None
    auto_model_id: str | None = None
    auto_engagement_labels: np.ndarray | None = None
    auto_stability_labels: np.ndarray | None = None
    classification_sets: list[dict] | None = None
    label_json_path: Optional[str] = None
    label_export_dir: str | None = None
    dirty: bool = False
    label_source_cache: dict[str, Any] = field(default_factory=dict)
    label_source_history: list[dict[str, Any]] = field(default_factory=list)
    current_label_origin: dict[str, Any] = field(default_factory=dict)
    load_warning: Optional[dict[str, str]] = None

    @property
    def file_name(self) -> str:
        """Return the source file name without its directory."""

        return os.path.basename(self.file_path)

    @property
    def total_duration_s(self) -> float:
        """Return the signal duration in seconds."""

        return float(len(self.signal_x) / self.fs) if self.fs > 0 else 0.0

    @property
    def batch_ranges(self) -> list[tuple[int, int]]:
        """Return batch index ranges from the current batch plan."""

        return list(self.batch_plan.get("batch_ranges", []))

    def get_axis_signal(self, axis: str) -> Optional[np.ndarray]:
        """Return the X, Y, or Z signal array for a plot axis."""

        axis = (axis or "x").lower()
        if axis == "y":
            return self.signal_y
        if axis == "z":
            return self.signal_z
        return self.signal_x

    def sync_legacy_labels_from_tracks(self) -> None:
        """Refresh the flat legacy label arrays from the two-track labels."""

        tracks = self.build_label_tracks()
        labels, confidence = compose_legacy_labels_from_tracks(tracks)
        self.labels = labels
        self.confidence = confidence

    def sync_legacy_label_range_from_tracks(self, start_idx: int, end_idx: int) -> None:
        """Refresh only one half-open range of the flat compatibility arrays."""

        n_samples = len(self.signal_x)
        if len(self.labels) != n_samples or len(self.confidence) != n_samples:
            self.sync_legacy_labels_from_tracks()
            return
        start = max(0, min(int(start_idx), n_samples))
        end = max(start, min(int(end_idx), n_samples))
        if end <= start:
            return
        from labeling_tool.label_schema import tracks_from_arrays

        tracks = tracks_from_arrays(
            engagement=self.engagement_labels[start:end],
            engagement_confidence=self.engagement_confidence[start:end],
            engagement_source=self.engagement_source[start:end],
            engagement_review_status=self.engagement_review_status[start:end],
            engagement_human_confidence=self.engagement_human_confidence[start:end],
            stability=self.stability_labels[start:end],
            stability_confidence=self.stability_confidence[start:end],
            stability_source=self.stability_source[start:end],
            stability_review_status=self.stability_review_status[start:end],
            stability_human_confidence=self.stability_human_confidence[start:end],
            n_samples=end - start,
        )
        labels, confidence = compose_legacy_labels_from_tracks(tracks)
        self.labels[start:end] = labels
        self.confidence[start:end] = confidence

    def build_label_tracks(self):
        """Return a constrained `LabelTracks` view of the document arrays."""

        from labeling_tool.label_schema import tracks_from_arrays

        return tracks_from_arrays(
            engagement=self.engagement_labels,
            engagement_confidence=self.engagement_confidence,
            engagement_source=self.engagement_source,
            engagement_review_status=self.engagement_review_status,
            engagement_human_confidence=self.engagement_human_confidence,
            stability=self.stability_labels,
            stability_confidence=self.stability_confidence,
            stability_source=self.stability_source,
            stability_review_status=self.stability_review_status,
            stability_human_confidence=self.stability_human_confidence,
            n_samples=len(self.signal_x),
        )


def discover_measurement_files(data_dir: str) -> list[str]:
    """Find supported measurement files below a dataset root."""

    root = Path(data_dir).expanduser().resolve(strict=False)
    files = [
        path
        for path in glob(os.path.join(str(root), "**", "*.mat"), recursive=True)
        if is_project_machine_measurement_path(path, data_dir=str(root))
    ]
    files.extend(
        str(path)
        for path in root.rglob("*.csv")
        if path.is_file() and is_likely_measurement_csv_path(path)
        and is_project_machine_measurement_path(path, data_dir=str(root))
    )
    files.sort(key=lambda path: (os.path.basename(path).lower(), path.lower()))
    deduped = []
    seen = set()
    for path in files:
        lower = path.lower()
        if lower in seen:
            continue
        seen.add(lower)
        deduped.append(path)
    return deduped


def _extract_signals(data) -> tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    return extract_signal_axes(data)


def _saved_label_display_name(json_path: str | None) -> str:
    stem = os.path.splitext(os.path.basename(str(json_path or "")))[0]
    if "__" not in stem:
        return "Saved Labels"
    labeler_id = stem.rsplit("__", 1)[-1].strip().lower()
    current_labeler_id = str(get_default_labeler_id() or "").strip().lower()
    if current_labeler_id and labeler_id == current_labeler_id:
        return "My Saved Labels"
    return f"Saved Labels ({labeler_id})"


def preflight_measurement_load_warning(
    file_path: str,
    *,
    data_dir: str | None = None,
    output_dir: str | None = None,
) -> Optional[dict[str, str]]:
    """
    Detect load warnings that do not require reading the measurement payload.

    Currently this catches the ML Air-Cut-baseline dependency before a large
    measurement is loaded and before expensive feature extraction can start.
    """
    if get_detection_mode() != DETECTION_MODE_ML:
        return None

    meta = (
        parse_metadata_from_filename(file_path, data_dir=data_dir)
        if data_dir is not None
        else parse_metadata_from_filename(file_path)
    )
    machine_name = str(meta.get("machine", "") or "")
    project_reference = project_reference_from_metadata(meta)
    labeler_id = get_default_labeler_id()
    label_candidates = (
        iter_label_json_paths(
            file_path,
            machine_name,
            output_dir=output_dir,
            labeler_id=labeler_id,
            data_dir=data_dir,
        )
        if labeler_id
        else []
    )
    if any(os.path.exists(candidate) for candidate in label_candidates):
        return None

    try:
        from labeling_tool.ml.labeling_ml import (
            get_missing_engagement_baseline_message,
        )

        message = get_missing_engagement_baseline_message(
            machine_name,
            **(
                {"project_key": project_reference}
                if project_reference
                else {}
            ),
        )
    except Exception:
        # Optional preflight only: a failing baseline lookup must not block
        # the load, but it should be visible in the log.
        logger.exception("Baseline preflight check failed file=%s", file_path)
        return None

    if not message:
        return None
    return {
        "kind": "baseline_missing",
        "title": "Air-Cut Baseline Missing",
        "message": message,
        "machine": machine_name,
        "project_key": str(meta.get("project_key") or ""),
        "project_id": str(meta.get("project_id") or ""),
    }


def _count_true_runs(mask: np.ndarray) -> int:
    mask = np.asarray(mask, dtype=bool).ravel()
    if mask.size == 0:
        return 0
    starts = mask & np.concatenate(([True], ~mask[:-1]))
    return int(np.count_nonzero(starts))


def summarize_unknown_engagement_save_fill(document: MeasurementDocument) -> dict[str, int]:
    """Count unknown engagement samples without stability labels to resolve before saving."""

    engagement = np.asarray(document.engagement_labels, dtype=int)
    stability = np.asarray(document.stability_labels, dtype=int)
    n = min(int(engagement.size), int(stability.size))
    if n <= 0:
        return {
            "total_samples": 0,
            "air_cut_samples": 0,
            "air_cut_intervals": 0,
        }

    air_cut_mask = (engagement[:n] == ENGAGEMENT_UNKNOWN) & (stability[:n] == STABILITY_NA)
    return {
        "total_samples": int(np.count_nonzero(air_cut_mask)),
        "air_cut_samples": int(np.count_nonzero(air_cut_mask)),
        "air_cut_intervals": _count_true_runs(air_cut_mask),
    }


def summarize_unreviewed_auto_labels(document: MeasurementDocument) -> dict[str, int]:
    """Count automatic label proposals that have not been human-reviewed."""

    process_mask = unreviewed_auto_label_mask(
        document.engagement_labels,
        document.engagement_source,
        document.engagement_review_status,
        invalid_label_ids={ENGAGEMENT_UNKNOWN},
    )
    stability_mask = unreviewed_auto_label_mask(
        document.stability_labels,
        document.stability_source,
        document.stability_review_status,
        invalid_label_ids={STABILITY_NA},
    )
    process_samples = int(np.count_nonzero(process_mask))
    stability_samples = int(np.count_nonzero(stability_mask))
    return {
        "total_samples": process_samples + stability_samples,
        "process_samples": process_samples,
        "process_intervals": _count_true_runs(process_mask),
        "stability_samples": stability_samples,
        "stability_intervals": _count_true_runs(stability_mask),
    }


def apply_unknown_engagement_save_fill(document: MeasurementDocument) -> dict[str, int]:
    """Resolve unknown engagement samples without stability labels as Air Cut."""

    summary = summarize_unknown_engagement_save_fill(document)
    if summary["total_samples"] <= 0:
        return summary

    engagement = np.asarray(document.engagement_labels, dtype=int)
    stability = np.asarray(document.stability_labels, dtype=int)
    n = min(int(engagement.size), int(stability.size))
    air_cut_mask = (engagement[:n] == ENGAGEMENT_UNKNOWN) & (stability[:n] == STABILITY_NA)
    confidence = float(DEFAULT_HUMAN_CONFIDENCE_WEIGHTS[HUMAN_CONFIDENCE_HIGH])

    engagement_view = document.engagement_labels[:n]
    engagement_confidence_view = document.engagement_confidence[:n]
    engagement_source_view = document.engagement_source[:n]
    engagement_review_view = document.engagement_review_status[:n]
    engagement_human_confidence_view = document.engagement_human_confidence[:n]

    engagement_view[air_cut_mask] = ENGAGEMENT_OUTSIDE_MATERIAL
    engagement_confidence_view[air_cut_mask] = confidence
    engagement_source_view[air_cut_mask] = LABEL_SOURCE_MANUAL_OVERRIDE
    engagement_review_view[air_cut_mask] = LABEL_REVIEW_MANUAL
    engagement_human_confidence_view[air_cut_mask] = HUMAN_CONFIDENCE_HIGH
    document.sync_legacy_labels_from_tracks()
    document.dirty = True
    return summary


def load_measurement_document(
    file_path: str,
    *,
    data_dir: str | None = None,
    output_dir: str | None = None,
    progress_callback: ProgressCallback | None = None,
    cancel_callback: CancelCallback | None = None,
    allow_length_mismatch: bool = False,
    metadata_overrides: dict[str, Any] | None = None,
    preferred_annotation_path: str | None = None,
) -> MeasurementDocument:
    """Load signals, metadata, batch plan, labels, and optional prelabels.

    The function may run expensive I/O and ML work. Progress and cancellation
    callbacks are kept generic so the Qt worker dialog can stay thin.
    ``allow_length_mismatch`` is set by the recovery flow after the user
    explicitly chose to load a length-mismatched label file.
    """

    logger.info(
        "Loading measurement document file=%s data_dir=%s output_dir=%s",
        file_path,
        data_dir,
        output_dir,
    )
    _emit_progress(progress_callback, "Reading metadata ...")
    _raise_if_cancelled(cancel_callback)
    meta = (
        parse_metadata_from_filename(file_path, data_dir=data_dir)
        if data_dir is not None
        else parse_metadata_from_filename(file_path)
    )
    database_snapshot = find_database_snapshot_for_measurement(
        file_path,
        output_dir,
        labeler_id=get_default_labeler_id(),
    )
    database_metadata: dict[str, Any] = {}
    if database_snapshot is not None:
        database_path, database_document = database_snapshot
        database_metadata = dict(database_document.metadata)
        meta.update(database_metadata)
        meta["database_snapshot_path"] = database_path
        meta["annotation_origin"] = "database_snapshot"
    override_fields = set(dict(metadata_overrides or {}).keys())
    _apply_temporary_metadata_overrides(meta, metadata_overrides)
    project_reference = project_reference_from_metadata(meta)
    filename = os.path.basename(file_path)
    _emit_progress(progress_callback, "Reading measurement data ...")
    _raise_if_cancelled(cancel_callback)
    data = load_data_safe(
        file_path,
        machine_name=meta["machine"],
        project_key=project_reference,
        project_settings=meta.get("project_machine_settings"),
    )
    if data is None:
        logger.error("Measurement load returned no data file=%s", file_path)
        raise RuntimeError(f"Failed to load file: {file_path}")

    _emit_progress(progress_callback, "Preparing signal axes ...")
    _raise_if_cancelled(cancel_callback)
    signal_x, signal_y, signal_z = _extract_signals(data)
    fs_default = meta.get("sample_rate")
    if "sample_rate" in override_fields or "sample_rate" in database_metadata:
        fs, fs_source = meta.get("sample_rate"), meta.get("sample_rate_source")
    else:
        fs, fs_source = get_sample_rate(
            meta["machine"],
            filename,
            default_rate=fs_default,
            default_source=meta.get("sample_rate_source", "Default"),
            return_source=True,
            project_key=project_reference,
            project_settings=meta.get("project_machine_settings"),
        )
    if "rpm" in override_fields or "rpm" in database_metadata:
        rpm, rpm_source = meta.get("rpm"), meta.get("rpm_source")
    else:
        rpm, rpm_source = get_spindle_speed(
            meta["machine"],
            filename,
            default_rpm=meta.get("rpm"),
            default_source=meta.get("rpm_source", "Default"),
            return_source=True,
            project_key=project_reference,
            project_settings=meta.get("project_machine_settings"),
        )
    if "num_teeth" in override_fields or "num_teeth" in database_metadata:
        num_teeth, teeth_source = meta.get("num_teeth"), meta.get("teeth_source")
    else:
        num_teeth, teeth_source = get_number_of_teeth(
            meta["machine"],
            filename,
            default_teeth=meta.get("num_teeth"),
            return_source=True,
            project_key=project_reference,
            project_settings=meta.get("project_machine_settings"),
        )
    if teeth_source == "Default":
        teeth_source = meta.get("teeth_source") or teeth_source
    sensor_factor = _positive_float_or_none(meta.get("sensor_factor"))
    sensor_factor_source = meta.get("sensor_factor_source") if sensor_factor is not None else None
    if "sensor_factor" in override_fields:
        sensor_factor = meta.get("sensor_factor")
        sensor_factor_source = meta.get("sensor_factor_source")
    elif sensor_factor is None:
        sensor_factor, sensor_factor_source = get_sensor_factor(
            meta["machine"],
            filename,
            return_source=True,
            project_key=project_reference,
            project_settings=meta.get("project_machine_settings"),
        )

    machine_defaults = get_machine_metadata_defaults()
    if "sample_rate" not in override_fields and _positive_float_or_none(fs) is None:
        fs = machine_defaults.get("sample_rate")
        fs_source = "Machine default" if fs is not None else None
    if "sensor_factor" not in override_fields and _positive_float_or_none(sensor_factor) is None:
        sensor_factor = machine_defaults.get("sensor_factor")
        sensor_factor_source = "Machine default"

    resolved_values = {
        "rpm": _positive_float_or_none(rpm),
        "sample_rate": _positive_float_or_none(fs),
        "num_teeth": _positive_float_or_none(num_teeth),
        "sensor_factor": _positive_float_or_none(sensor_factor),
    }
    resolved_sources = {
        "rpm": rpm_source,
        "sample_rate": fs_source,
        "num_teeth": teeth_source,
        "sensor_factor": sensor_factor_source,
    }
    encoder_signal_available = has_usable_encoder_signal(
        data,
        meta["machine"],
        project_settings=meta.get("project_machine_settings"),
    )
    required_fields = ["sample_rate", "num_teeth"]
    if encoder_signal_available:
        required_fields.append("sensor_factor")
    else:
        required_fields.append("rpm")
    missing_fields = [field for field in required_fields if resolved_values[field] is None]
    fields_to_confirm = [
        field
        for field in [*required_fields, "rpm"]
        if field not in override_fields
        and field in REQUIRED_METADATA_FIELDS
        and resolved_values.get(field) is not None
        and _source_requires_user_confirmation(resolved_sources.get(field))
    ]
    fields_to_confirm = list(dict.fromkeys(fields_to_confirm))
    optional_fields = ["rpm"] if encoder_signal_available else []
    if missing_fields:
        raise MissingMeasurementMetadataError(
            file_path,
            missing_fields,
            fields=list(dict.fromkeys([*missing_fields, *fields_to_confirm])),
            suggested_values=resolved_values,
            field_sources=resolved_sources,
            optional_fields=optional_fields,
        )

    if fields_to_confirm:
        raise MeasurementMetadataConfirmationRequired(
            file_path,
            fields_to_confirm,
            suggested_values=resolved_values,
            field_sources=resolved_sources,
            optional_fields=optional_fields,
        )

    rpm = float(resolved_values["rpm"]) if resolved_values["rpm"] is not None else None
    fs = float(resolved_values["sample_rate"])
    num_teeth = int(resolved_values["num_teeth"])
    sensor_factor = (
        float(resolved_values["sensor_factor"])
        if resolved_values["sensor_factor"] is not None
        else None
    )
    meta["rpm"] = float(rpm) if rpm is not None else None
    meta["rpm_source"] = rpm_source
    meta["fs_source"] = fs_source
    meta["num_teeth"] = int(num_teeth)
    meta["teeth_source"] = teeth_source
    meta["sensor_factor"] = float(sensor_factor) if sensor_factor is not None else None
    meta["sensor_factor_source"] = sensor_factor_source

    _emit_progress(progress_callback, "Building batch plan ...")
    _raise_if_cancelled(cancel_callback)
    batch_plan = build_angle_batch_plan(
        data,
        meta["machine"],
        filename,
        fs,
        rpm=rpm,
        sensor_factor=sensor_factor,
        number_of_revolutions_per_batch=4,
        project_settings=meta.get("project_machine_settings"),
    )
    meta["batch_source"] = batch_plan.get("source", "unknown")
    meta["batch_count"] = len(batch_plan.get("batch_ranges", []))
    if meta["batch_count"] < MIN_VALID_BATCHES:
        raise RuntimeError(
            "No valid batches found "
            f"({meta['batch_source']}, {meta['batch_count']} < {MIN_VALID_BATCHES}) "
            f"for {file_path}"
        )

    _emit_progress(progress_callback, "Building tooth-frequency profile ...")
    _raise_if_cancelled(cancel_callback)
    terminal_encoder_stall_start = batch_plan.get("terminal_encoder_stall_start")
    tooth_frequency_profile = build_tooth_frequency_profile_from_angles(
        batch_plan.get("wrapped_angles"),
        fs,
        num_teeth=int(meta["num_teeth"]),
        min_revolution_samples=2,
        terminal_stall_start_sample=terminal_encoder_stall_start,
    )
    if len(tooth_frequency_profile.get("rotation_hz", [])) == 0:
        profile_end_idx = len(signal_x)
        if terminal_encoder_stall_start is not None:
            profile_end_idx = min(
                profile_end_idx,
                max(0, int(terminal_encoder_stall_start) + 1),
            )
        tooth_frequency_profile = build_tooth_frequency_profile_from_bisection(
            batch_plan.get("full_bisection"),
            fs,
            num_teeth=int(meta["num_teeth"]),
            start_idx=0,
            end_idx=profile_end_idx,
            min_revolution_samples=2,
        )
        if terminal_encoder_stall_start is not None:
            tooth_frequency_profile["support_end_sample_exclusive"] = int(
                terminal_encoder_stall_start
            )
    smoothed_tooth_frequency_profile = smooth_tooth_frequency_profile(
        tooth_frequency_profile,
        smooth_revolutions=4,
    )

    _emit_progress(progress_callback, "Checking saved labels ...")
    _raise_if_cancelled(cancel_callback)
    labeler_id = get_default_labeler_id()
    if labeler_id:
        label_load = load_label_tracks_for_measurement(
            file_path,
            meta["machine"],
            len(signal_x),
            fs,
            output_dir=output_dir,
            labeler_id=labeler_id,
            data_dir=data_dir,
            allow_length_mismatch=allow_length_mismatch,
            preferred_annotation_path=preferred_annotation_path,
        )
        if label_load.blocks_loading:
            # Never open with empty or auto-generated labels while an
            # unusable saved label file exists: the next save would
            # overwrite a possibly recoverable file.
            logger.error(
                "Saved labels unusable file=%s status=%s label_file=%s error=%s",
                file_path,
                label_load.status.value,
                label_load.path,
                label_load.error,
            )
            raise LabelLoadError(
                label_load,
                "The saved label file for this measurement cannot be used "
                f"({label_load.status.value}):\n{label_load.path}\n\n"
                f"{label_load.error or ''}\n\n"
                "The file was left untouched. Restore it from a backup, "
                "repair it, or move it out of the label folder before "
                "opening this measurement.",
            )
        tracks = label_load.tracks
        json_path = (
            label_load.path
            if label_load.status.value == "loaded"
            else label_load.target_path
        )
    else:
        tracks, json_path = None, ""
    auto_label_proba = None
    auto_label_proba_classes = None
    auto_model_id = None
    auto_engagement_labels = None
    auto_stability_labels = None
    classification_sets = None
    saved_label_provenance: dict[str, Any] = {}
    label_comment = ""
    file_tags: list[str] = []
    if tracks is not None:
        labels, confidence = compose_legacy_labels_from_tracks(tracks)
        if json_path and os.path.exists(json_path):
            saved_metadata = load_label_training_metadata_from_annotation_json(
                json_path,
                len(signal_x),
                fs,
                labeler_id=labeler_id,
            )
            auto_model_id = saved_metadata.get("auto_model_id") or None
            saved_label_provenance = dict(
                saved_metadata.get("label_provenance") or {}
            )
            classification_sets = load_classification_sets_from_annotation_json(
                json_path
            )
            label_comment = load_label_comment_from_annotation_json(
                json_path,
                labeler_id=labeler_id,
            )
            file_tags = load_file_tags_from_annotation_json(
                json_path,
                labeler_id=labeler_id,
            )
    else:
        labels = None
        confidence = None
    current_label_origin = {
        **saved_label_provenance,
        "source_id": "workspace:saved_labels",
        "display_name": _saved_label_display_name(json_path),
        "storage_state": "saved",
        "origin_kind": "human",
        "storage_kind": "workspace",
        "label_json_path": json_path,
        "loaded_from_saved_labels": bool(labels is not None),
        "auto_model_id": auto_model_id,
    }
    load_warning: Optional[dict[str, str]] = None
    if labels is None:
        detection_mode = get_detection_mode()
        logger.info(
            "No saved labels found file=%s detection_mode=%s target_json=%s",
            file_path,
            detection_mode,
            json_path,
        )
        if detection_mode == DETECTION_MODE_OFF:
            tracks = empty_label_tracks(len(signal_x))
            labels, confidence = compose_legacy_labels_from_tracks(tracks)
            logger.info("Auto prelabeling disabled file=%s", file_path)
            current_label_origin.update(
                {
                    "storage_state": "current",
                    "origin_kind": "human",
                    "storage_kind": "workspace",
                    "role": None,
                    "source_id": "workspace:manual_empty",
                    "display_name": "Without Auto Prelabeling",
                    "auto_label_mode": detection_mode,
                    "loaded_from_saved_labels": False,
                }
            )
        else:
            from labeling_tool.ml.engagement_gate import (
                BaselineMissingError,
            )

            try:
                _emit_progress(progress_callback, "Running ML prelabeling ...")
                _raise_if_cancelled(cancel_callback)
                proposal = generate_proposal_result(
                    signal_x,
                    fs,
                    meta["rpm"],
                    meta["num_teeth"],
                    meta["machine"],
                    signal_y=signal_y,
                    signal_z=signal_z,
                    encoder_angles=batch_plan.get("wrapped_angles"),
                    encoder_source=batch_plan.get("source"),
                    tooth_frequency_profile=tooth_frequency_profile,
                    mode=detection_mode,
                    project_key=project_reference,
                    progress_callback=progress_callback,
                    cancel_callback=cancel_callback,
                )
                _raise_if_cancelled(cancel_callback)
                labels = np.asarray(proposal.labels, dtype=int)
                auto_label_proba = proposal.proba
                auto_label_proba_classes = proposal.proba_classes
                auto_model_id = proposal.model_id
                if auto_label_proba is not None and len(auto_label_proba) == len(labels):
                    confidence = np.max(np.asarray(auto_label_proba, dtype=float), axis=1)
                else:
                    confidence = np.ones_like(labels, dtype=float)
                if proposal.prediction_scope == TARGET_MODE_TRACK_AWARE_MULTICLASS:
                    tracks = migrate_track_aware_ml_labels_to_tracks(
                        labels,
                        confidence,
                        source=LABEL_SOURCE_HEURISTIC_AUTO,
                    )
                    labels, confidence = compose_legacy_labels_from_tracks(tracks)
                else:
                    tracks = migrate_legacy_labels_to_tracks(
                        labels,
                        confidence,
                        source=LABEL_SOURCE_HEURISTIC_AUTO,
                    )
                auto_engagement_labels = np.asarray(tracks.engagement, dtype=int).copy()
                auto_stability_labels = np.asarray(tracks.stability, dtype=int).copy()
                current_label_origin.update(
                    {
                        "storage_state": "current",
                        "origin_kind": "algorithm",
                        "storage_kind": "live",
                        "role": "proposal",
                        "source_id": get_detection_mode_live_source_id(detection_mode),
                        "display_name": get_detection_mode_display_name(detection_mode),
                        "auto_label_mode": detection_mode,
                        "auto_model_id": auto_model_id,
                        "loaded_from_saved_labels": False,
                        **dict(proposal.metadata or {}),
                    }
                )
                logger.info(
                    "Auto prelabeling completed file=%s mode=%s samples=%d",
                    file_path,
                    detection_mode,
                    int(len(labels)),
                )
            except InterruptedError:
                raise
            except Exception as exc:
                if isinstance(exc, BaselineMissingError):
                    kind = "baseline_missing"
                    title = "Air-Cut Baseline Missing"
                    display_name = "Without Auto Prelabeling (Baseline Missing)"
                    logger.warning(
                        "Auto prelabeling skipped because baseline is missing file=%s machine=%s error=%s",
                        file_path,
                        meta.get("machine"),
                        exc,
                    )
                elif isinstance(exc, MLModelUnavailableError):
                    kind = "ml_model_unavailable"
                    title = "ML Model Unavailable"
                    display_name = "Without Auto Prelabeling (ML Model Unavailable)"
                    logger.info("Auto prelabeling skipped file=%s: %s", file_path, exc)
                else:
                    kind = "prelabel_failed"
                    title = "Auto Prelabeling Failed"
                    display_name = "Without Auto Prelabeling (Error)"
                    logger.exception("Auto prelabeling failed file=%s", file_path)

                tracks = empty_label_tracks(len(signal_x))
                labels, confidence = compose_legacy_labels_from_tracks(tracks)
                current_label_origin.update(
                    {
                        "storage_state": "current",
                        "origin_kind": "human",
                        "storage_kind": "workspace",
                        "role": None,
                        "source_id": "workspace:manual_empty",
                        "display_name": display_name,
                        "auto_label_mode": detection_mode,
                        "loaded_from_saved_labels": False,
                    }
                )
                load_warning = {
                    "kind": kind,
                    "title": title,
                    "message": str(exc),
                    "machine": str(meta.get("machine", "") or ""),
                }
    else:
        logger.info(
            "Loaded saved labels file=%s json=%s samples=%d",
            file_path,
            json_path,
            int(len(labels)),
        )

    if tracks is None:
        tracks = migrate_legacy_labels_to_tracks(labels, confidence)
        labels, confidence = compose_legacy_labels_from_tracks(tracks)

    _emit_progress(progress_callback, "Preparing document for UI ...")
    _raise_if_cancelled(cancel_callback)
    return MeasurementDocument(
        file_path=file_path,
        data_dir=data_dir,
        signal_x=signal_x,
        signal_y=signal_y,
        signal_z=signal_z,
        fs=float(fs),
        rpm=float(meta["rpm"]) if meta.get("rpm") is not None else None,
        num_teeth=int(meta["num_teeth"]),
        metadata=meta,
        batch_plan=batch_plan,
        tooth_frequency_profile=tooth_frequency_profile,
        smoothed_tooth_frequency_profile=smoothed_tooth_frequency_profile,
        labels=np.asarray(labels, dtype=int),
        confidence=np.asarray(confidence, dtype=float),
        engagement_labels=np.asarray(tracks.engagement, dtype=int),
        engagement_confidence=np.asarray(tracks.engagement_confidence, dtype=float),
        engagement_source=np.asarray(tracks.engagement_source, dtype=np.int8),
        engagement_review_status=np.asarray(
            tracks.engagement_review_status
            if tracks.engagement_review_status is not None
            else np.full(len(signal_x), LABEL_REVIEW_UNREVIEWED, dtype=np.int8),
            dtype=np.int8,
        ),
        engagement_human_confidence=np.asarray(
            tracks.engagement_human_confidence
            if tracks.engagement_human_confidence is not None
            else np.full(len(signal_x), "", dtype="<U8"),
            dtype="<U8",
        ),
        stability_labels=np.asarray(tracks.stability, dtype=int),
        stability_confidence=np.asarray(tracks.stability_confidence, dtype=float),
        stability_source=np.asarray(tracks.stability_source, dtype=np.int8),
        stability_review_status=np.asarray(
            tracks.stability_review_status
            if tracks.stability_review_status is not None
            else np.full(len(signal_x), LABEL_REVIEW_UNREVIEWED, dtype=np.int8),
            dtype=np.int8,
        ),
        stability_human_confidence=np.asarray(
            tracks.stability_human_confidence
            if tracks.stability_human_confidence is not None
            else np.full(len(signal_x), "", dtype="<U8"),
            dtype="<U8",
        ),
        label_comment=label_comment,
        file_tags=list(file_tags),
        auto_label_proba=auto_label_proba,
        auto_label_proba_classes=auto_label_proba_classes,
        auto_model_id=auto_model_id,
        auto_engagement_labels=auto_engagement_labels,
        auto_stability_labels=auto_stability_labels,
        classification_sets=classification_sets,
        label_json_path=json_path,
        label_export_dir=output_dir,
        current_label_origin=current_label_origin,
        load_warning=load_warning,
    )


def allows_incomplete_label_save(document: MeasurementDocument) -> bool:
    """Return whether the document carries a file-level screening decision."""

    return file_tags_allow_incomplete_labels(getattr(document, "file_tags", ()))


def validate_measurement_document_for_save(document: MeasurementDocument) -> None:
    """Enforce two-track consistency and conditional completeness before export."""

    tracks = document.build_label_tracks()
    enforce_track_constraints(tracks)
    document.engagement_labels[:] = tracks.engagement
    document.engagement_confidence[:] = tracks.engagement_confidence
    document.engagement_source[:] = tracks.engagement_source
    document.engagement_review_status[:] = tracks.engagement_review_status
    document.engagement_human_confidence[:] = tracks.engagement_human_confidence
    document.stability_labels[:] = tracks.stability
    document.stability_confidence[:] = tracks.stability_confidence
    document.stability_source[:] = tracks.stability_source
    document.stability_review_status[:] = tracks.stability_review_status
    document.stability_human_confidence[:] = tracks.stability_human_confidence
    document.sync_legacy_labels_from_tracks()

    if allows_incomplete_label_save(document):
        return

    engagement = np.asarray(document.engagement_labels, dtype=int)
    unknown_engagement_indices = np.flatnonzero(engagement == ENGAGEMENT_UNKNOWN)
    if unknown_engagement_indices.size > 0:
        first_index = int(unknown_engagement_indices[0])
        first_time_s = float(first_index / document.fs) if document.fs > 0 else 0.0
        raise ValueError(
            "The process track is not fully labeled yet.\n"
            f"{int(unknown_engagement_indices.size)} data points still have process state 'Unknown'.\n"
            f"First unlabeled data point: sample {first_index} (t={first_time_s:.4f}s).\n"
            "Please label the machine/process context continuously first."
        )

    stability = np.asarray(document.stability_labels, dtype=int)
    required_mask = np.isin(engagement, list(STABILITY_REQUIRED_ENGAGEMENT_LABELS))
    missing_stability_indices = np.flatnonzero(required_mask & (stability == STABILITY_NA))
    if missing_stability_indices.size > 0:
        first_index = int(missing_stability_indices[0])
        first_time_s = float(first_index / document.fs) if document.fs > 0 else 0.0
        engagement_label = ENGAGEMENT_LABELS.get(int(engagement[first_index]), "Unknown")
        raise ValueError(
            "The stability track is not fully labeled yet in a cutting region.\n"
            f"{int(missing_stability_indices.size)} data points still have no stability label.\n"
            f"First missing point: sample {first_index} (t={first_time_s:.4f}s, "
            f"Process={engagement_label}).\n"
            "Please label active cutting regions as Stable, Stability Transition, or Chatter."
        )

    labels = np.asarray(document.labels, dtype=int)
    unlabeled_indices = np.flatnonzero(labels == UNLABELED_LABEL_ID)
    if unlabeled_indices.size > 0:
        first_index = int(unlabeled_indices[0])
        first_time_s = float(first_index / document.fs) if document.fs > 0 else 0.0
        label_hint = STABILITY_LABELS.get(int(stability[first_index]), UNLABELED_LABEL_NAME)
        raise ValueError(
            "The legacy compatibility view still contains unlabeled data points.\n"
            f"{int(unlabeled_indices.size)} data points still have label '{UNLABELED_LABEL_NAME}'.\n"
            f"First unlabeled data point: sample {first_index} "
            f"(t={first_time_s:.4f}s, Stability={label_hint})."
        )


def save_measurement_document(
    document: MeasurementDocument,
    *,
    data_dir: str | None = None,
    output_dir: str | None = None,
) -> None:
    """Validate and persist the current document labels."""

    validate_measurement_document_for_save(document)
    if allows_incomplete_label_save(document):
        document.metadata["label_status"] = "screened_out"
    else:
        review_summary = summarize_unreviewed_auto_labels(document)
        document.metadata["label_status"] = (
            "draft" if review_summary["total_samples"] > 0 else "reviewed"
        )
    saved_path = save_label_tracks_for_measurement(
        document.file_path,
        document.metadata["machine"],
        document.rpm,
        engagement=document.engagement_labels,
        engagement_confidence=document.engagement_confidence,
        engagement_source=document.engagement_source,
        engagement_review_status=document.engagement_review_status,
        engagement_human_confidence=document.engagement_human_confidence,
        stability=document.stability_labels,
        stability_confidence=document.stability_confidence,
        stability_source=document.stability_source,
        stability_review_status=document.stability_review_status,
        stability_human_confidence=document.stability_human_confidence,
        fs=document.fs,
        output_dir=output_dir or document.label_export_dir,
        data_dir=data_dir or document.data_dir,
        metadata=document.metadata,
        auto_proba=document.auto_label_proba,
        auto_proba_classes=document.auto_label_proba_classes,
        auto_model_id=document.auto_model_id,
        auto_engagement=document.auto_engagement_labels,
        auto_stability=document.auto_stability_labels,
        classification_sets=getattr(document, "classification_sets", None),
        label_provenance={
            key: value
            for key, value in dict(
                getattr(document, "current_label_origin", {}) or {}
            ).items()
            if key
            in {
                "source_id",
                "display_name",
                "origin_kind",
                "auto_label_mode",
                "algorithm",
                "method_family",
                "model_id",
                "auto_model_id",
                "model_path",
                "model_scope",
                "effective_rpm",
                "rpm_source",
                "window_samples",
                "step_samples",
                "postprocessing",
                "runtime_performance",
            }
        },
        label_comment=document.label_comment,
        file_tags=getattr(document, "file_tags", []),
    )
    document.label_json_path = saved_path
    document.label_export_dir = output_dir or document.label_export_dir
    document.data_dir = data_dir or document.data_dir
    if isinstance(document.current_label_origin, dict):
        document.current_label_origin["source_id"] = "workspace:saved_labels"
        document.current_label_origin["display_name"] = _saved_label_display_name(saved_path)
        document.current_label_origin["storage_state"] = "saved"
        document.current_label_origin["origin_kind"] = "human"
        document.current_label_origin["storage_kind"] = "workspace"
        document.current_label_origin["role"] = None
        document.current_label_origin["label_json_path"] = saved_path
        document.current_label_origin["loaded_from_saved_labels"] = True
    document.dirty = False
