# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Non-interactive dataset reconstruction and feature-importance analysis.

This module contains the computational part that used to be coupled to
terminal prompts in :mod:`ml_workbench`.  It deliberately has no Qt or input
dependencies so both the terminal and the out-of-process GUI runner can use
the same model-aligned implementation.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import pickle
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Mapping, Sequence

import numpy as np

from labeling_tool.atomic_io import (
    atomic_write_bytes,
    atomic_write_text,
)
from labeling_tool.core.data_utils import (
    build_angle_batch_plan,
    has_usable_encoder_signal,
    load_data_safe,
    parse_metadata_from_filename,
)
from labeling_tool.io.annotation_json import (
    load_flat_labels_from_annotation_json,
    load_label_training_metadata_from_annotation_json,
    load_label_tracks_from_annotation_json,
)
from labeling_tool.label_schema import (
    LABEL_REVIEW_CONFIRMED,
    LABEL_REVIEW_CORRECTED,
    LABEL_REVIEW_MANUAL,
    LABEL_REVIEW_STATUS_NAMES,
    LABEL_REVIEW_UNREVIEWED,
    LABEL_SOURCE_HEURISTIC_AUTO,
    LABEL_SOURCE_IMPORTED,
    LABEL_SOURCE_MANUAL_OVERRIDE,
    LABEL_SOURCE_NAMES,
)
from labeling_tool.ml.engagement_gate import (
    SPINDLE_OFF_LABEL_ID,
)
from labeling_tool.services.machine_identity import project_reference_from_metadata
from labeling_tool.ml.feature_catalog import PRELABEL_FEATURE_NAMES
from labeling_tool.ml.labeling_ml import (
    AIR_CUT_LABEL,
    FEATURE_SCHEMA_VERSION,
    MLConfig,
    STABILITY_ONLY_LABEL_IDS,
    TARGET_MODE_HIERARCHICAL_2PLUS3,
    TARGET_MODE_LEGACY_MULTICLASS,
    TARGET_MODE_STABILITY_ONLY,
    TARGET_MODE_TRACK_AWARE_MULTICLASS,
    TRACK_AWARE_LABEL_IDS,
    _build_data_index,
    _extract_metadata_from_annotation,
    _filter_engaged_only_indices,
    _find_source_file,
    _is_training_label_json_filename,
    _majority_label,
    _normalize,
    _resolve_training_sample_rate,
    _select_axis_signal,
    _select_xyz_signals,
    _split_train_val_indices,
    _target_mode_keep_indices,
    _training_sample_rate_resolution_map,
    apply_transition_policy_to_labels,
    build_hierarchical_engagement_targets,
    build_legacy_multiclass_training_targets,
    build_track_aware_training_targets,
    compose_hierarchical_predictions,
    extract_feature_matrix,
    hierarchical_evaluation_truth,
    normalize_target_mode,
)
from labeling_tool.ml.measurement_resolution import (
    encoder_rpm_from_batch_plan,
    resolve_rpm_and_teeth,
)

if TYPE_CHECKING:
    from labeling_tool.services.ml_workbench_service import (
        PermutationImportanceRequest,
        PermutationImportanceResult,
        ProgressCallback,
    )


ANALYSIS_CACHE_VERSION = 6
ANALYSIS_CACHE_DIR = Path(__file__).resolve().parent / "models" / ".analysis_cache"
FEATURE_SCATTER_ARTIFACT_MAX_POINTS = 5_000


def _emit(
    callback: "ProgressCallback | None",
    stage: str,
    message: str,
    fraction: float | None = None,
) -> None:
    if callback is not None:
        callback(stage, str(message), fraction)


def cfg_from_bundle_for_analysis(
    bundle: Mapping[str, Any],
) -> tuple[MLConfig, list[str]]:
    """Reconstruct the prelabeling configuration for model evaluation."""

    config_data = dict(bundle.get("config") or {})
    cfg = MLConfig.from_dict(config_data)
    # Historic bundles predate these defaults. Treat absence as the historic
    # false value instead of inheriting newer training behavior.
    if "train_engaged_only" not in config_data:
        cfg.train_engaged_only = False
    if "drop_spindle_off_class" not in config_data:
        cfg.drop_spindle_off_class = False
    cfg.target_mode = normalize_target_mode(
        bundle.get("prediction_scope") or cfg.target_mode
    )
    if tuple(bundle.get("feature_names") or ()) != PRELABEL_FEATURE_NAMES:
        raise ValueError("Model evaluation requires the ordered 11-feature prelabeling schema.")
    return cfg, list(PRELABEL_FEATURE_NAMES)


def trained_label_ids_from_bundle(bundle: Mapping[str, Any]) -> list[int]:
    candidates = bundle.get("trained_label_ids")
    if candidates is None or len(candidates) == 0:
        candidates = getattr(bundle.get("model"), "classes_", None)
    if candidates is None or len(candidates) == 0:
        candidates = (bundle.get("validation_metrics") or {}).get("label_ids")

    result: list[int] = []
    for value in () if candidates is None else candidates:
        try:
            label_id = int(value)
        except (TypeError, ValueError):
            continue
        if label_id not in result:
            result.append(label_id)
    return sorted(result)


def sample_rate_resolutions_from_bundle(
    bundle: Mapping[str, Any],
) -> tuple[Mapping[str, Any], ...]:
    """Return confirmed training fallbacks stored with the model dataset."""

    values = bundle.get("sample_rate_resolutions")
    if not isinstance(values, (list, tuple)):
        dataset = bundle.get("dataset")
        dataset = dataset if isinstance(dataset, Mapping) else {}
        values = dataset.get("sample_rate_resolutions")
    if not isinstance(values, (list, tuple)):
        return ()
    return tuple(dict(value) for value in values if isinstance(value, Mapping))


def _analysis_cache_metadata(
    labels_dir: str,
    data_dir: str,
    cfg: MLConfig,
    feature_names: Sequence[str],
    trained_label_ids: Sequence[int],
    limit_files: int | None,
    sample_rate_resolutions: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    label_paths = _label_paths(labels_dir, limit_files)
    manifest: list[dict[str, Any]] = []
    for path in label_paths:
        try:
            stat_result = os.stat(path)
            hasher = hashlib.sha256()
            with open(path, "rb") as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    hasher.update(chunk)
        except OSError:
            continue
        manifest.append(
            {
                "name": os.path.basename(path),
                "size": int(stat_result.st_size),
                "sha256": hasher.hexdigest(),
            }
        )
    return {
        "cache_version": ANALYSIS_CACHE_VERSION,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "data_dir": os.path.realpath(data_dir),
        "cfg": cfg.to_dict(),
        "feature_names": list(feature_names),
        "trained_label_ids": [int(value) for value in trained_label_ids],
        "limit_files": limit_files,
        "sample_rate_resolutions": [
            dict(value) for value in sample_rate_resolutions or ()
        ],
        "label_manifest": manifest,
    }


def _analysis_cache_path(metadata: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        metadata,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    cache_key = hashlib.sha256(encoded).hexdigest()
    return str(ANALYSIS_CACHE_DIR / f"analysis_dataset_{cache_key}.npz")


def load_analysis_dataset_cache(
    cache_path: str,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    dict[str, Any],
] | None:
    if not os.path.isfile(cache_path):
        return None
    try:
        with np.load(cache_path, allow_pickle=False) as cache_data:
            X = np.asarray(cache_data["X"], dtype=float)
            y = np.asarray(cache_data["y"], dtype=int)
            groups = np.asarray(cache_data["groups"])
            label_sources = np.asarray(
                cache_data["label_sources"]
                if "label_sources" in cache_data.files
                else np.zeros(y.size, dtype=np.int16),
                dtype=np.int16,
            )
            review_statuses = np.asarray(
                cache_data["review_statuses"]
                if "review_statuses" in cache_data.files
                else np.zeros(y.size, dtype=np.int8),
                dtype=np.int8,
            )
            summary = json.loads(str(cache_data["summary_json"].tolist()))
    except Exception:
        return None
    if not isinstance(summary, dict):
        return None
    return (
        X,
        y,
        groups,
        label_sources,
        review_statuses,
        {str(key): value for key, value in summary.items()},
    )


def save_analysis_dataset_cache(
    cache_path: str,
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    label_sources: np.ndarray,
    review_statuses: np.ndarray,
    summary: Mapping[str, Any],
    metadata: Mapping[str, Any],
) -> None:
    """Atomically persist a compressed cache entry."""

    buffer = io.BytesIO()
    np.savez_compressed(
        buffer,
        X=np.asarray(X, dtype=float),
        y=np.asarray(y, dtype=int),
        groups=np.asarray(groups),
        label_sources=np.asarray(label_sources, dtype=np.int16),
        review_statuses=np.asarray(review_statuses, dtype=np.int8),
        summary_json=json.dumps(dict(summary), sort_keys=True),
        metadata_json=json.dumps(dict(metadata), sort_keys=True),
    )
    atomic_write_bytes(cache_path, buffer.getvalue())


def _named_value_counts(
    values: np.ndarray,
    names: Mapping[int, str],
) -> dict[str, int]:
    unique, counts = np.unique(np.asarray(values, dtype=int), return_counts=True)
    return {
        str(names.get(int(value), f"unknown_{int(value)}")): int(count)
        for value, count in zip(unique.tolist(), counts.tolist())
    }


def _label_origin_summary(
    label_sources: np.ndarray,
    review_statuses: np.ndarray,
) -> dict[str, Any]:
    sources = np.asarray(label_sources, dtype=int)
    statuses = np.asarray(review_statuses, dtype=int)
    n = min(sources.size, statuses.size)
    sources = sources[:n]
    statuses = statuses[:n]
    manual_or_imported = np.isin(
        sources,
        [LABEL_SOURCE_MANUAL_OVERRIDE, LABEL_SOURCE_IMPORTED],
    )
    verified_status = np.isin(
        statuses,
        [
            LABEL_REVIEW_CONFIRMED,
            LABEL_REVIEW_CORRECTED,
            LABEL_REVIEW_MANUAL,
        ],
    )
    reviewed_auto = (
        (sources == LABEL_SOURCE_HEURISTIC_AUTO)
        & verified_status
    )
    unreviewed_auto = (
        (sources == LABEL_SOURCE_HEURISTIC_AUTO)
        & (statuses == LABEL_REVIEW_UNREVIEWED)
    )
    other_human_verified = (
        verified_status & ~manual_or_imported & ~reviewed_auto
    )
    human_verified = manual_or_imported | reviewed_auto | other_human_verified
    classified = (
        manual_or_imported
        | reviewed_auto
        | unreviewed_auto
        | other_human_verified
    )
    return {
        "windows": int(n),
        "human_verified_windows": int(np.sum(human_verified)),
        "manual_or_imported_windows": int(np.sum(manual_or_imported)),
        "reviewed_auto_windows": int(np.sum(reviewed_auto)),
        "other_human_verified_windows": int(
            np.sum(other_human_verified)
        ),
        "unreviewed_auto_windows": int(np.sum(unreviewed_auto)),
        "unknown_windows": int(n - np.sum(classified)),
        "label_source_counts": _named_value_counts(
            sources,
            LABEL_SOURCE_NAMES,
        ),
        "review_status_counts": _named_value_counts(
            statuses,
            LABEL_REVIEW_STATUS_NAMES,
        ),
    }


def _stratified_sample_indices(
    labels: np.ndarray,
    *,
    max_points: int,
    seed: int,
) -> np.ndarray:
    y = np.asarray(labels, dtype=int)
    point_limit = max(1, int(max_points))
    if y.size <= point_limit:
        return np.arange(y.size, dtype=int)
    random = np.random.RandomState(int(seed))
    unique_labels = np.unique(y)
    per_class = point_limit // max(1, unique_labels.size)
    remainder = max(0, point_limit - per_class * unique_labels.size)
    sampled_parts: list[np.ndarray] = []
    for class_index, label_id in enumerate(unique_labels.tolist()):
        candidates = np.flatnonzero(y == int(label_id))
        requested = per_class + (1 if class_index < remainder else 0)
        take = min(requested, candidates.size)
        if take == 0:
            continue
        sampled_parts.append(
            np.sort(
                random.choice(candidates, size=take, replace=False)
            )
        )
    sampled = np.sort(np.concatenate(sampled_parts))
    if sampled.size < point_limit:
        remaining = np.setdiff1d(
            np.arange(y.size, dtype=int),
            sampled,
            assume_unique=True,
        )
        extra_count = min(point_limit - sampled.size, remaining.size)
        if extra_count:
            sampled = np.sort(
                np.concatenate(
                    (
                        sampled,
                        random.choice(
                            remaining,
                            size=extra_count,
                            replace=False,
                        ),
                    )
                )
            )
    return sampled


def save_feature_scatter_artifact(
    artifact_path: str,
    *,
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    label_sources: np.ndarray,
    review_statuses: np.ndarray,
    data_dir: str,
    metadata: Mapping[str, Any],
    seed: int,
) -> dict[str, Any]:
    """Persist the exact evaluation subset used by permutation importance."""

    values = np.asarray(X, dtype=float)
    labels = np.asarray(y, dtype=int)
    source_groups = np.asarray(groups)
    sources = np.asarray(label_sources, dtype=np.int16)
    statuses = np.asarray(review_statuses, dtype=np.int8)
    n = min(
        values.shape[0],
        labels.size,
        source_groups.size,
        sources.size,
        statuses.size,
    )
    values = values[:n]
    labels = labels[:n]
    source_groups = source_groups[:n]
    sources = sources[:n]
    statuses = statuses[:n]
    sample_indices = _stratified_sample_indices(
        labels,
        max_points=FEATURE_SCATTER_ARTIFACT_MAX_POINTS,
        seed=seed,
    )
    relative_groups = np.asarray(
        [
            os.path.relpath(str(path), data_dir).replace("\\", "/")
            for path in source_groups.tolist()
        ]
    )
    all_files = sorted(set(relative_groups.tolist()))
    displayed_files = sorted(
        set(relative_groups[sample_indices].tolist())
    )
    artifact_metadata = {
        **dict(metadata),
        "schema_version": 1,
        "scope": "permutation_importance_evaluation_subset",
        "total_evaluation_windows": int(n),
        "stored_scatter_points": int(sample_indices.size),
        "total_evaluation_files": int(len(all_files)),
        "displayed_files": displayed_files,
        "all_evaluation_files": all_files,
        "all_evaluation_label_origin": _label_origin_summary(
            sources,
            statuses,
        ),
        "displayed_label_origin": _label_origin_summary(
            sources[sample_indices],
            statuses[sample_indices],
        ),
    }
    buffer = io.BytesIO()
    np.savez_compressed(
        buffer,
        X=values[sample_indices],
        y=labels[sample_indices],
        groups=relative_groups[sample_indices],
        label_sources=sources[sample_indices],
        review_statuses=statuses[sample_indices],
        metadata_json=json.dumps(artifact_metadata, sort_keys=True),
    )
    atomic_write_bytes(artifact_path, buffer.getvalue())
    return artifact_metadata


def apply_analysis_training_filters(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    *,
    cfg: MLConfig,
    trained_label_ids: Sequence[int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Apply the stored target and engagement filters to rebuilt windows."""

    keep_indices, summary = _analysis_training_keep_indices(
        y,
        groups,
        cfg=cfg,
        trained_label_ids=trained_label_ids,
    )
    return (
        np.asarray(X, dtype=float)[keep_indices],
        np.asarray(y, dtype=int)[keep_indices],
        np.asarray(groups)[keep_indices],
        summary,
    )


def _analysis_training_keep_indices(
    y: np.ndarray,
    groups: np.ndarray,
    *,
    cfg: MLConfig,
    trained_label_ids: Sequence[int],
) -> tuple[np.ndarray, dict[str, Any]]:
    """Return original indices surviving the model's analysis filters."""

    y_filtered = np.asarray(y, dtype=int)
    groups_filtered = np.asarray(groups)
    original_indices = np.arange(y_filtered.size, dtype=int)
    summary: dict[str, Any] = {
        "raw_windows": int(y_filtered.size),
        "target_dropped_windows": 0,
        "spindle_off_dropped_windows": 0,
        "unsupported_label_dropped_windows": 0,
        "engaged_only_dropped_windows": 0,
        "engaged_only_applied": False,
    }

    def keep(indices: np.ndarray) -> None:
        nonlocal y_filtered, groups_filtered, original_indices
        y_filtered = y_filtered[indices]
        groups_filtered = groups_filtered[indices]
        original_indices = original_indices[indices]

    keep_indices = _target_mode_keep_indices(y_filtered, cfg.target_mode)
    summary["target_dropped_windows"] = int(y_filtered.size - keep_indices.size)
    keep(keep_indices)

    if bool(getattr(cfg, "drop_spindle_off_class", False)):
        keep_indices = np.flatnonzero(y_filtered != int(SPINDLE_OFF_LABEL_ID))
        summary["spindle_off_dropped_windows"] = int(
            y_filtered.size - keep_indices.size
        )
        keep(keep_indices)

    if trained_label_ids:
        keep_indices = np.flatnonzero(np.isin(y_filtered, trained_label_ids))
        summary["unsupported_label_dropped_windows"] = int(
            y_filtered.size - keep_indices.size
        )
        keep(keep_indices)

    if bool(getattr(cfg, "train_engaged_only", False)):
        keep_indices = _filter_engaged_only_indices(y_filtered, groups_filtered)
        dropped = int(y_filtered.size - keep_indices.size)
        if keep_indices.size >= 10:
            summary["engaged_only_dropped_windows"] = dropped
            summary["engaged_only_applied"] = True
            keep(keep_indices)

    return original_indices, summary


def _label_paths(labels_dir: str, limit_files: int | None) -> list[str]:
    paths = [
        os.path.join(labels_dir, name)
        for name in sorted(os.listdir(labels_dir))
        if _is_training_label_json_filename(name)
    ]
    if limit_files:
        paths = paths[: int(limit_files)]
    return paths


def analysis_dataset_cache_location(
    *,
    labels_dir: str,
    data_dir: str,
    cfg: MLConfig,
    feature_names: Sequence[str],
    trained_label_ids: Sequence[int],
    limit_files: int | None,
    sample_rate_resolutions: Sequence[Mapping[str, Any]] | None = None,
) -> tuple[str, dict[str, Any]]:
    """Return the cache path and metadata a rebuild with these inputs would use.

    Exposed so a training run can deposit the windows it just extracted under
    the exact address the following analysis looks up, instead of extracting
    the same signals a second time.
    """

    metadata = _analysis_cache_metadata(
        labels_dir,
        data_dir,
        cfg,
        feature_names,
        trained_label_ids,
        limit_files,
        sample_rate_resolutions,
    )
    return _analysis_cache_path(metadata), metadata


def rebuild_feature_dataset(
    *,
    labels_dir: str,
    data_dir: str,
    cfg: MLConfig,
    feature_names: Sequence[str],
    trained_label_ids: Sequence[int],
    limit_files: int | None,
    progress_callback: "ProgressCallback | None",
    sample_rate_resolutions: Sequence[Mapping[str, Any]] | None = None,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    dict[str, Any],
]:
    """Rebuild model-aligned windows from labels and source measurements."""

    label_paths = _label_paths(labels_dir, limit_files)
    data_index = _build_data_index(data_dir)
    X_parts: list[np.ndarray] = []
    y_parts: list[np.ndarray] = []
    group_parts: list[str] = []
    label_source_parts: list[np.ndarray] = []
    review_status_parts: list[np.ndarray] = []
    skipped_files = 0
    matched_files = 0
    total_files = len(label_paths)
    started_at = time.perf_counter()
    confirmed_sample_rates = _training_sample_rate_resolution_map(
        sample_rate_resolutions
    )

    for file_index, label_path in enumerate(label_paths, start=1):
        fraction = file_index / max(total_files, 1)
        _emit(
            progress_callback,
            "analysis_dataset",
            f"Rebuilding features [{file_index}/{total_files}] "
            f"{os.path.basename(label_path)} ...",
            fraction,
        )
        try:
            with open(label_path, "r", encoding="utf-8") as handle:
                label_document = json.load(handle)
        except Exception:
            skipped_files += 1
            continue

        machine, annotation_rpm, source_file = _extract_metadata_from_annotation(
            label_document
        )
        source_path = _find_source_file(label_path, data_index, source_file)
        if not source_path or not os.path.isfile(source_path):
            skipped_files += 1
            continue

        metadata = parse_metadata_from_filename(
            source_path,
            data_dir=data_dir,
        )
        machine = machine or metadata.get("machine", "")
        project_reference = project_reference_from_metadata(metadata)
        project_settings = metadata.get("project_machine_settings")

        data_matrix = load_data_safe(
            source_path,
            machine_name=machine,
            **({"project_key": project_reference} if project_reference else {}),
            project_settings=project_settings,
        )
        if data_matrix is None:
            skipped_files += 1
            continue
        signal = _select_axis_signal(data_matrix, cfg.axis)
        signal_x, signal_y, signal_z = _select_xyz_signals(data_matrix)
        if signal is None or len(signal) < 10:
            skipped_files += 1
            continue

        fs, _source = _resolve_training_sample_rate(
            annotation=label_document,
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
            skipped_files += 1
            continue
        source_basename = os.path.basename(source_path)
        encoder_plan = None
        encoder_rpm = None
        if has_usable_encoder_signal(
            data_matrix,
            machine,
            project_settings=project_settings,
        ):
            try:
                encoder_plan = build_angle_batch_plan(
                    data_matrix,
                    machine,
                    source_basename,
                    fs,
                    rpm=None,
                    sensor_factor=metadata.get("sensor_factor"),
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
            filename_rpm=metadata.get("rpm"),
            filename_num_teeth=metadata.get("num_teeth"),
            project_key=project_reference,
            project_settings=project_settings,
        )
        if not resolution.is_complete:
            skipped_files += 1
            continue
        rpm = float(resolution.rpm)
        num_teeth = int(resolution.num_teeth)

        tracks = None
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
                labels, confidence = build_track_aware_training_targets(
                    tracks
                )
        else:
            labels, confidence = load_flat_labels_from_annotation_json(
                label_path,
                len(signal),
                fs,
            )
        training_metadata = load_label_training_metadata_from_annotation_json(
            label_path,
            len(signal),
            fs,
        )
        if labels is None:
            skipped_files += 1
            continue
        if confidence is None or len(confidence) != len(labels):
            confidence = np.ones_like(labels, dtype=float)

        lengths = [len(signal), len(labels), len(confidence)]
        lengths.extend(
            len(axis_signal)
            for axis_signal in (signal_x, signal_y, signal_z)
            if axis_signal is not None
        )
        sample_count = min(lengths)
        if sample_count < 2:
            skipped_files += 1
            continue
        signal = signal[:sample_count]
        labels = labels[:sample_count]
        confidence = confidence[:sample_count]
        signal_x = signal_x[:sample_count] if signal_x is not None else None
        signal_y = signal_y[:sample_count] if signal_y is not None else None
        signal_z = signal_z[:sample_count] if signal_z is not None else None
        metadata_label_source = np.asarray(
            training_metadata.get("label_source", []),
            dtype=np.int16,
        )[:sample_count]
        metadata_review_status = np.asarray(
            training_metadata.get("review_status", []),
            dtype=np.int8,
        )[:sample_count]

        X_file, windows = extract_feature_matrix(
            signal=signal,
            fs=fs,
            rpm=float(rpm),
            cfg=cfg,
            axis_signal_x=signal_x,
            axis_signal_y=signal_y,
            axis_signal_z=signal_z,
            num_teeth=num_teeth,
        )
        if X_file.size == 0 or not windows:
            skipped_files += 1
            continue
        y_file = np.asarray(
            [
                _majority_label(
                    labels[start:end],
                    confidence[start:end],
                )
                for start, end in windows
            ],
            dtype=int,
        )
        window_label_sources: list[int] = []
        window_review_statuses: list[int] = []
        for label_id, (start, end) in zip(y_file.tolist(), windows):
            if tracks is not None and int(label_id) in {0, 1, 2}:
                source_values = np.asarray(
                    tracks.stability_source[start:end],
                    dtype=int,
                )
                review_values = np.asarray(
                    tracks.stability_review_status[start:end],
                    dtype=int,
                )
            elif tracks is not None:
                source_values = np.asarray(
                    tracks.engagement_source[start:end],
                    dtype=int,
                )
                review_values = np.asarray(
                    tracks.engagement_review_status[start:end],
                    dtype=int,
                )
            else:
                source_values = metadata_label_source[start:end]
                review_values = metadata_review_status[start:end]
            unit_weight = np.ones(max(len(source_values), 1), dtype=float)
            window_label_sources.append(
                int(_majority_label(source_values, unit_weight))
                if source_values.size
                else 0
            )
            window_review_statuses.append(
                int(_majority_label(review_values, unit_weight))
                if review_values.size
                else 0
            )
        X_parts.append(X_file)
        y_parts.append(y_file)
        label_source_parts.append(
            np.asarray(window_label_sources, dtype=np.int16)
        )
        review_status_parts.append(
            np.asarray(window_review_statuses, dtype=np.int8)
        )
        group_parts.extend([source_path] * len(y_file))
        matched_files += 1

    if not X_parts:
        raise RuntimeError(
            "No features were reconstructed. Check the label and measurement paths."
        )

    X = np.vstack(X_parts)
    y = np.concatenate(y_parts)
    groups = np.asarray(group_parts)
    label_sources = np.concatenate(label_source_parts)
    review_statuses = np.concatenate(review_status_parts)
    keep_indices, filter_summary = _analysis_training_keep_indices(
        y,
        groups,
        cfg=cfg,
        trained_label_ids=trained_label_ids,
    )
    X = X[keep_indices]
    y = y[keep_indices]
    groups = groups[keep_indices]
    label_sources = label_sources[keep_indices]
    review_statuses = review_statuses[keep_indices]
    if y.size == 0:
        raise RuntimeError(
            "No analysis windows remain after applying the model's training filters."
        )
    summary = {
        "label_files": len(label_paths),
        "matched_files": matched_files,
        "skipped_files": skipped_files,
        "windows": int(X.shape[0]),
        "target_mode": cfg.target_mode,
        "trained_label_ids": [int(value) for value in trained_label_ids],
        "duration_seconds": float(time.perf_counter() - started_at),
        **filter_summary,
    }
    return X, y, groups, label_sources, review_statuses, summary


def get_or_build_analysis_dataset(
    *,
    labels_dir: str,
    data_dir: str,
    cfg: MLConfig,
    feature_names: Sequence[str],
    trained_label_ids: Sequence[int],
    limit_files: int | None,
    progress_callback: "ProgressCallback | None",
    sample_rate_resolutions: Sequence[Mapping[str, Any]] | None = None,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    dict[str, Any],
    dict[str, Any],
]:
    metadata = _analysis_cache_metadata(
        labels_dir,
        data_dir,
        cfg,
        feature_names,
        trained_label_ids,
        limit_files,
        sample_rate_resolutions,
    )
    cache_path = _analysis_cache_path(metadata)
    cached = load_analysis_dataset_cache(cache_path)
    if cached is not None:
        X, y, groups, label_sources, review_statuses, summary = cached
        _emit(
            progress_callback,
            "analysis_dataset",
            "Using the cached model-aligned feature dataset.",
            1.0,
        )
        return X, y, groups, label_sources, review_statuses, summary, {
            "cache_hit": True,
            "cache_path": cache_path,
        }

    (
        X,
        y,
        groups,
        label_sources,
        review_statuses,
        summary,
    ) = rebuild_feature_dataset(
        labels_dir=labels_dir,
        data_dir=data_dir,
        cfg=cfg,
        feature_names=feature_names,
        trained_label_ids=trained_label_ids,
        limit_files=limit_files,
        progress_callback=progress_callback,
        sample_rate_resolutions=sample_rate_resolutions,
    )
    save_analysis_dataset_cache(
        cache_path,
        X,
        y,
        groups,
        label_sources,
        review_statuses,
        summary,
        metadata,
    )
    return X, y, groups, label_sources, review_statuses, summary, {
        "cache_hit": False,
        "cache_path": cache_path,
    }


def _load_bundle(model_path: str) -> dict[str, Any]:
    with open(model_path, "rb") as handle:
        bundle = pickle.load(handle)
    if not isinstance(bundle, dict):
        raise TypeError(f"Unexpected model bundle type: {type(bundle)!r}")
    return bundle


def _normalize_for_bundle(
    bundle: Mapping[str, Any],
    X_matrix: np.ndarray,
) -> np.ndarray:
    X = np.asarray(X_matrix, dtype=float)
    if not bundle.get("normalize", True):
        return X
    mean = np.asarray(bundle.get("mean"), dtype=float)
    std = np.asarray(bundle.get("std"), dtype=float)
    if (
        mean.ndim != 1
        or std.ndim != 1
        or len(mean) != X.shape[1]
        or len(std) != X.shape[1]
    ):
        raise RuntimeError(
            "Normalization parameters do not match the reconstructed features."
        )
    return _normalize(X, mean, std)


def _primary_score(
    scoring: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    label_ids: Sequence[int] | None = None,
) -> float:
    from sklearn.metrics import (
        accuracy_score,
        balanced_accuracy_score,
        f1_score,
        recall_score,
    )

    if scoring == "accuracy":
        return float(accuracy_score(y_true, y_pred))
    if scoring == "f1_macro":
        return float(
            f1_score(
                y_true,
                y_pred,
                labels=(
                    [int(value) for value in label_ids]
                    if label_ids is not None
                    else None
                ),
                average="macro",
                zero_division=0,
            )
        )
    if label_ids is not None:
        # Unlike ``balanced_accuracy_score``, this explicit form does not add
        # an out-of-scope class merely because one compared model predicts it.
        # Such a prediction still lowers recall for the true in-scope class.
        return float(
            recall_score(
                y_true,
                y_pred,
                labels=[int(value) for value in label_ids],
                average="macro",
                zero_division=0,
            )
        )
    return float(balanced_accuracy_score(y_true, y_pred))


def _normalized_evaluation_policy(
    *,
    target_mode: object,
    transition_target: object = "transition",
    entry_exit_stability: object = "include",
) -> dict[str, str]:
    """Return the small target-policy contract shared by compared models."""

    transition = str(transition_target or "transition").strip().lower()
    if transition not in {"transition", "stable", "unstable", "discard"}:
        transition = "transition"
    entry_exit = str(entry_exit_stability or "include").strip().lower()
    if entry_exit not in {"include", "discard"}:
        entry_exit = "include"
    return {
        "target_mode": normalize_target_mode(target_mode),
        "transition_target": transition,
        "entry_exit_stability": entry_exit,
    }


def _comparison_evaluation_policy(
    bundle: Mapping[str, Any],
    *,
    target_mode: str,
) -> dict[str, str]:
    """Use the challenger's target policy as the common score contract."""

    config = dict(bundle.get("config") or {})
    return _normalized_evaluation_policy(
        target_mode=target_mode,
        transition_target=config.get("transition_target", "transition"),
        entry_exit_stability=config.get(
            "entry_exit_stability",
            "include",
        ),
    )


def _evaluation_truth_and_label_ids(
    labels: np.ndarray,
    cfg: MLConfig,
) -> tuple[np.ndarray, tuple[int, ...]]:
    """Apply one model-independent target policy to reconstructed truth."""

    target_mode = normalize_target_mode(cfg.target_mode)
    transition_is_class = (
        str(cfg.transition_target or "transition").strip().lower()
        == "transition"
    )
    stability_ids = tuple(
        sorted(
            int(value)
            for value in STABILITY_ONLY_LABEL_IDS
            if transition_is_class or int(value) != 2
        )
    )
    if target_mode == TARGET_MODE_HIERARCHICAL_2PLUS3:
        truth = hierarchical_evaluation_truth(labels, cfg)
        return truth, stability_ids + (int(AIR_CUT_LABEL),)
    if target_mode == TARGET_MODE_STABILITY_ONLY:
        truth = apply_transition_policy_to_labels(labels, cfg)
        return truth, stability_ids
    if target_mode == TARGET_MODE_TRACK_AWARE_MULTICLASS:
        truth = apply_transition_policy_to_labels(labels, cfg)
        label_ids = tuple(
            int(value)
            for value in sorted(TRACK_AWARE_LABEL_IDS)
            if transition_is_class or int(value) != 2
        )
        return truth, label_ids
    return np.asarray(labels, dtype=int), tuple(
        sorted(int(value) for value in np.unique(labels).tolist())
    )


def evaluate_model_on_source_files(
    *,
    model_path: str,
    labels_dir: str,
    data_dir: str,
    source_files: Sequence[str],
    evaluation_policy: Mapping[str, Any] | None = None,
    progress_callback: "ProgressCallback | None" = None,
    require_trusted_model: bool = False,
    sample_rate_resolutions: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Evaluate one model on all reconstructed windows from fixed source files.

    Candidate and baseline models may use different feature schemas or window
    lengths. Holding out identical source files prevents leakage while still
    allowing each model to receive its own model-aligned feature vector.
    """

    if require_trusted_model:
        from labeling_tool.ml.labeling_ml import load_model

        bundle = load_model(model_path)
    else:
        bundle = _load_bundle(model_path)
    cfg, feature_names = cfg_from_bundle_for_analysis(bundle)
    requested_policy = dict(evaluation_policy or {})
    common_policy = _normalized_evaluation_policy(
        target_mode=requested_policy.get("target_mode", cfg.target_mode),
        transition_target=requested_policy.get(
            "transition_target",
            cfg.transition_target,
        ),
        entry_exit_stability=requested_policy.get(
            "entry_exit_stability",
            cfg.entry_exit_stability,
        ),
    )
    if common_policy["target_mode"] != normalize_target_mode(cfg.target_mode):
        raise RuntimeError(
            "The requested evaluation policy does not match the model's "
            f"target mode ({common_policy['target_mode']} vs "
            f"{normalize_target_mode(cfg.target_mode)})."
        )
    evaluation_cfg = MLConfig.from_dict(common_policy)
    trained_label_ids = trained_label_ids_from_bundle(bundle)
    (
        X,
        y,
        groups,
        _label_sources,
        _review_statuses,
        summary,
        cache_info,
    ) = get_or_build_analysis_dataset(
        labels_dir=labels_dir,
        data_dir=data_dir,
        cfg=cfg,
        feature_names=feature_names,
        trained_label_ids=trained_label_ids,
        limit_files=None,
        progress_callback=progress_callback,
        sample_rate_resolutions=(
            sample_rate_resolutions
            if sample_rate_resolutions is not None
            else sample_rate_resolutions_from_bundle(bundle)
        ),
    )
    allowed_paths = {
        os.path.realpath(
            source_file
            if os.path.isabs(source_file)
            else os.path.join(data_dir, source_file)
        )
        for source_file in source_files
    }
    keep = np.asarray(
        [
            os.path.realpath(str(group)) in allowed_paths
            for group in groups.tolist()
        ],
        dtype=bool,
    )
    if not np.any(keep):
        raise RuntimeError(
            "No reconstructed windows matched the held-out source files."
        )
    X_eval = _normalize_for_bundle(bundle, X[keep])
    y_eval = np.asarray(y[keep], dtype=int)
    groups_eval = np.asarray(groups[keep])

    if cfg.target_mode == TARGET_MODE_HIERARCHICAL_2PLUS3:
        engagement_model = bundle.get("engagement_model")
        stability_model = bundle.get("stability_model") or bundle.get("model")
        if engagement_model is None or stability_model is None:
            raise RuntimeError(
                "The hierarchical bundle is missing one of its classifiers."
            )
        y_prediction = compose_hierarchical_predictions(
            engagement_model.predict(X_eval),
            stability_model.predict(X_eval),
        )
    else:
        model = bundle.get("model")
        if model is None:
            raise RuntimeError("The model bundle contains no classifier.")
        y_prediction = np.asarray(model.predict(X_eval), dtype=int)

    evaluation_truth, evaluation_label_ids = (
        _evaluation_truth_and_label_ids(y_eval, evaluation_cfg)
    )
    total_windows = int(evaluation_truth.size)
    evaluation_mask = np.isin(
        evaluation_truth,
        np.asarray(evaluation_label_ids, dtype=int),
    )
    excluded_values, excluded_counts = np.unique(
        evaluation_truth[~evaluation_mask],
        return_counts=True,
    )
    y_eval = np.asarray(evaluation_truth[evaluation_mask], dtype=int)
    y_prediction = np.asarray(y_prediction, dtype=int)[evaluation_mask]
    groups_eval = np.asarray(groups_eval)[evaluation_mask]
    if y_eval.size == 0:
        raise RuntimeError(
            "No held-out windows remain in the requested evaluation scope."
        )
    scores = {
        scoring: _primary_score(
            scoring,
            y_eval,
            y_prediction,
            label_ids=evaluation_label_ids,
        )
        for scoring in ("balanced_accuracy", "f1_macro", "accuracy")
    }
    unique, counts = np.unique(y_eval, return_counts=True)
    return {
        "model_path": os.path.abspath(model_path),
        "target_mode": cfg.target_mode,
        "evaluation_policy": common_policy,
        "evaluation_label_ids": [
            int(value) for value in evaluation_label_ids
        ],
        "total_windows": total_windows,
        "windows": int(y_eval.size),
        "excluded_windows": int(total_windows - y_eval.size),
        "excluded_truth_classes": {
            str(int(label_id)): int(count)
            for label_id, count in zip(
                excluded_values.tolist(),
                excluded_counts.tolist(),
            )
        },
        "files": int(len(set(groups_eval.tolist()))),
        "source_files": sorted(str(value) for value in source_files),
        "class_counts": {
            str(int(label_id)): int(count)
            for label_id, count in zip(unique.tolist(), counts.tolist())
        },
        "scores": scores,
        "dataset_summary": {
            **dict(summary),
            **dict(cache_info),
        },
    }


def compare_candidate_to_global_baseline(
    *,
    candidate_model_path: str,
    global_model_path: str | None,
    labels_dir: str,
    data_dir: str,
    progress_callback: "ProgressCallback | None" = None,
) -> dict[str, Any]:
    """Compare a machine challenger and global champion on held-out files."""

    if not global_model_path or not os.path.isfile(global_model_path):
        return {
            "status": "unavailable",
            "reason": "No global baseline model is available.",
        }
    candidate_bundle = _load_bundle(candidate_model_path)
    from labeling_tool.ml.labeling_ml import load_model

    global_bundle = load_model(global_model_path)
    candidate_mode = normalize_target_mode(
        candidate_bundle.get("prediction_scope")
        or (candidate_bundle.get("config") or {}).get("target_mode")
    )
    global_mode = normalize_target_mode(
        global_bundle.get("prediction_scope")
        or (global_bundle.get("config") or {}).get("target_mode")
    )
    if candidate_mode != global_mode:
        return {
            "status": "unavailable",
            "reason": (
                "Candidate and global baseline use different target modes "
                f"({candidate_mode} vs {global_mode})."
            ),
        }
    evaluation_policy = _comparison_evaluation_policy(
        candidate_bundle,
        target_mode=candidate_mode,
    )
    comparison_sample_rates = sample_rate_resolutions_from_bundle(
        candidate_bundle
    )

    split_manifest = dict(candidate_bundle.get("split_manifest") or {})
    held_out_split = ""
    source_files: list[str] = []
    for split_name in ("test", "selection", "calibration"):
        split = split_manifest.get(split_name)
        if not isinstance(split, Mapping):
            continue
        files = split.get("files")
        if not isinstance(files, Sequence):
            continue
        source_files = [
            str(row.get("source_file"))
            for row in files
            if isinstance(row, Mapping) and row.get("source_file")
        ]
        if source_files:
            held_out_split = split_name
            break
    if not source_files:
        return {
            "status": "unavailable",
            "reason": "The candidate bundle contains no held-out source files.",
        }

    _emit(
        progress_callback,
        "baseline",
        "Evaluating the machine challenger on held-out files ...",
        0.0,
    )
    candidate = evaluate_model_on_source_files(
        model_path=candidate_model_path,
        labels_dir=labels_dir,
        data_dir=data_dir,
        source_files=source_files,
        evaluation_policy=evaluation_policy,
        progress_callback=progress_callback,
        sample_rate_resolutions=comparison_sample_rates,
    )
    _emit(
        progress_callback,
        "baseline",
        "Evaluating the global champion on the same held-out files ...",
        0.5,
    )
    baseline = evaluate_model_on_source_files(
        model_path=global_model_path,
        labels_dir=labels_dir,
        data_dir=data_dir,
        source_files=source_files,
        evaluation_policy=evaluation_policy,
        progress_callback=progress_callback,
        require_trusted_model=True,
        sample_rate_resolutions=comparison_sample_rates,
    )
    deltas = {
        scoring: float(candidate["scores"][scoring])
        - float(baseline["scores"][scoring])
        for scoring in ("balanced_accuracy", "f1_macro", "accuracy")
    }
    recommended = (
        deltas["balanced_accuracy"] > 0.0
        and deltas["f1_macro"] >= 0.0
    )
    _emit(
        progress_callback,
        "baseline",
        "Champion/Challenger comparison finished.",
        1.0,
    )
    return {
        "status": "complete",
        "held_out_split": held_out_split,
        "source_files": source_files,
        "evaluation_policy": evaluation_policy,
        "candidate": candidate,
        "global_baseline": baseline,
        "score_deltas": deltas,
        "recommended_for_approval": recommended,
        "recommendation_reason": (
            "Candidate improves balanced accuracy without reducing macro-F1."
            if recommended
            else "Candidate did not beat the global baseline under the conservative rule."
        ),
    }


def _compute_importance(
    model: Any,
    X_eval: np.ndarray,
    y_eval: np.ndarray,
    *,
    scoring: str,
    n_repeats: int,
    seed: int,
) -> Any:
    from joblib import parallel_backend
    from sklearn.inspection import permutation_importance

    try:
        with parallel_backend("threading"):
            return permutation_importance(
                model,
                X_eval,
                y_eval,
                scoring=scoring,
                n_repeats=n_repeats,
                random_state=seed,
                n_jobs=-1,
            )
    except PermissionError:
        return permutation_importance(
            model,
            X_eval,
            y_eval,
            scoring=scoring,
            n_repeats=n_repeats,
            random_state=seed,
            n_jobs=1,
        )


def _csv_key(scoring: str) -> str:
    return (
        str(scoring)
        .strip()
        .lower()
        .replace("-", "_")
        .replace(" ", "_")
        .replace("/", "_")
    )


def _write_importance_csv(
    output_path: str,
    *,
    ordered_features: Sequence[str],
    rows_by_scoring: Mapping[str, Sequence[Mapping[str, Any]]],
    scorings: Sequence[str],
    n_repeats: int,
    eval_windows: int,
    baseline_scores: Mapping[str, float],
) -> None:
    lookups = {
        scoring: {
            str(row["feature"]): row
            for row in rows_by_scoring.get(scoring, ())
        }
        for scoring in scorings
    }
    ranks = {
        scoring: {
            str(row["feature"]): index + 1
            for index, row in enumerate(rows_by_scoring.get(scoring, ()))
        }
        for scoring in scorings
    }
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer)
    header = ["feature"]
    for scoring in scorings:
        key = _csv_key(scoring)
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
        output_row: list[Any] = [feature]
        for scoring in scorings:
            row = lookups[scoring].get(feature)
            if row is None:
                output_row.extend(
                    ["", "", "", f"{baseline_scores.get(scoring, 0.0):.12f}"]
                )
                continue
            output_row.extend(
                [
                    ranks[scoring][feature],
                    f"{float(row['importance_mean']):.12f}",
                    f"{float(row['importance_std']):.12f}",
                    f"{baseline_scores.get(scoring, 0.0):.12f}",
                ]
            )
        output_row.extend([int(n_repeats), int(eval_windows)])
        writer.writerow(output_row)
    atomic_write_text(output_path, buffer.getvalue())


def calculate_permutation_importance(
    request: "PermutationImportanceRequest",
    *,
    progress_callback: "ProgressCallback | None" = None,
) -> "PermutationImportanceResult":
    """Calculate and atomically export model-aligned permutation importance."""

    from labeling_tool.services.ml_workbench_service import (
        PermutationImportanceResult,
    )

    bundle = _load_bundle(request.model_path)
    cfg, feature_names = cfg_from_bundle_for_analysis(bundle)
    trained_label_ids = trained_label_ids_from_bundle(bundle)
    if not trained_label_ids:
        raise RuntimeError("No trained class IDs could be determined.")

    (
        X,
        y,
        groups,
        label_sources,
        review_statuses,
        summary,
        cache_info,
    ) = get_or_build_analysis_dataset(
        labels_dir=request.labels_dir,
        data_dir=request.data_dir,
        cfg=cfg,
        feature_names=feature_names,
        trained_label_ids=trained_label_ids,
        limit_files=request.limit_files,
        progress_callback=progress_callback,
        sample_rate_resolutions=sample_rate_resolutions_from_bundle(bundle),
    )
    summary = dict(summary)
    summary.update(cache_info)

    analysis_component = request.hierarchical_component
    analysis_bundle = dict(bundle)
    if cfg.target_mode == TARGET_MODE_HIERARCHICAL_2PLUS3:
        analysis_component = analysis_component or "stability"
        if analysis_component == "engagement":
            analysis_bundle["model"] = bundle.get("engagement_model")
            targets = build_hierarchical_engagement_targets(y)
            keep = np.flatnonzero(targets >= 0)
            X = X[keep]
            y = targets[keep]
            groups = groups[keep]
            label_sources = label_sources[keep]
            review_statuses = review_statuses[keep]
        elif analysis_component == "stability":
            analysis_bundle["model"] = (
                bundle.get("stability_model") or bundle.get("model")
            )
            stability_model = analysis_bundle.get("model")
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
            label_sources = label_sources[keep]
            review_statuses = review_statuses[keep]
        else:
            raise RuntimeError(
                "Hierarchical analysis requires engagement or stability."
            )
        if analysis_bundle.get("model") is None:
            raise RuntimeError(
                f"The '{analysis_component}' classifier is missing from the bundle."
            )
        summary["analysis_component"] = analysis_component
        summary["windows"] = int(len(y))

    split_meta = dict(bundle.get("validation_split") or {})
    seed = (
        int(request.seed)
        if request.seed is not None
        else int(split_meta.get("seed", 7) or 7)
    )
    val_ratio = (
        float(request.val_ratio)
        if request.val_ratio is not None
        else float(split_meta.get("val_ratio", 0.2) or 0.2)
    )
    if request.evaluation_mode == "test":
        split_manifest = bundle.get("split_manifest") or {}
        test_manifest = (
            split_manifest.get("test")
            if isinstance(split_manifest, Mapping)
            else None
        )
        test_sources = {
            str(item.get("source_file") or "").strip().replace("\\", "/")
            for item in (
                test_manifest.get("files")
                if isinstance(test_manifest, Mapping)
                else ()
            )
            if isinstance(item, Mapping)
            and str(item.get("source_file") or "").strip()
        }
        if not test_sources:
            raise RuntimeError(
                "The selected model does not contain a stored independent test split."
            )
        relative_groups = np.asarray(
            [
                os.path.relpath(str(group), request.data_dir).replace("\\", "/")
                for group in groups.tolist()
            ]
        )
        eval_indices = np.flatnonzero(
            np.isin(relative_groups, sorted(test_sources))
        )
        if len(eval_indices) == 0:
            raise RuntimeError(
                "No reconstructed windows match the model's stored test files."
            )
    elif request.evaluation_mode == "validation":
        _train_indices, eval_indices = _split_train_val_indices(
            y,
            groups=groups,
            val_ratio=val_ratio,
            seed=seed,
            mode=cfg.split_mode,
        )
        if len(eval_indices) == 0:
            raise RuntimeError(
                "The reconstructed validation split is empty."
            )
    else:
        eval_indices = np.arange(len(y), dtype=int)

    if (
        request.max_eval_windows > 0
        and len(eval_indices) > request.max_eval_windows
    ):
        random = np.random.RandomState(seed)
        eval_indices = np.sort(
            random.choice(
                eval_indices,
                size=request.max_eval_windows,
                replace=False,
            )
        )
    X_eval_raw = np.asarray(X[eval_indices], dtype=float)
    y_eval = np.asarray(y[eval_indices], dtype=int)
    groups_eval = np.asarray(groups[eval_indices])
    label_sources_eval = np.asarray(
        label_sources[eval_indices],
        dtype=np.int16,
    )
    review_statuses_eval = np.asarray(
        review_statuses[eval_indices],
        dtype=np.int8,
    )
    feature_scatter_path = request.output_path + ".feature_scatter.npz"
    scatter_metadata = save_feature_scatter_artifact(
        feature_scatter_path,
        X=X_eval_raw,
        y=y_eval,
        groups=groups_eval,
        label_sources=label_sources_eval,
        review_statuses=review_statuses_eval,
        data_dir=request.data_dir,
        metadata={
            "evaluation_mode": request.evaluation_mode,
            "split_mode": str(cfg.split_mode),
            "analysis_component": analysis_component or "classifier",
            "feature_names": list(feature_names),
            "label_files_scanned": int(summary.get("label_files", 0)),
            "matched_measurement_files": int(
                summary.get("matched_files", 0)
            ),
            "skipped_label_files": int(summary.get("skipped_files", 0)),
        },
        seed=seed,
    )
    summary.update(
        {
            "feature_scatter_path": feature_scatter_path,
            "evaluation_mode": request.evaluation_mode,
            "evaluation_windows": int(y_eval.size),
            "evaluation_files": int(len(set(groups_eval.tolist()))),
            "evaluation_label_origin": scatter_metadata[
                "all_evaluation_label_origin"
            ],
        }
    )
    X_eval = _normalize_for_bundle(
        analysis_bundle,
        X_eval_raw,
    )
    model = analysis_bundle.get("model")
    if model is None:
        raise RuntimeError("The selected model classifier is missing.")
    y_prediction = model.predict(X_eval)

    baseline_scores: dict[str, float] = {}
    rows_by_scoring: dict[str, list[dict[str, Any]]] = {}
    for scoring_index, scoring in enumerate(request.scorings, start=1):
        _emit(
            progress_callback,
            "permutation_importance",
            f"Calculating permutation importance for {scoring} "
            f"[{scoring_index}/{len(request.scorings)}] ...",
            (scoring_index - 1) / max(len(request.scorings), 1),
        )
        importance = _compute_importance(
            model,
            X_eval,
            y_eval,
            scoring=scoring,
            n_repeats=request.n_repeats,
            seed=seed,
        )
        baseline_scores[scoring] = _primary_score(
            scoring,
            y_eval,
            y_prediction,
        )
        order = np.argsort(importance.importances_mean)[::-1]
        rows_by_scoring[scoring] = [
            {
                "feature": feature_names[int(feature_index)],
                "importance_mean": float(
                    importance.importances_mean[int(feature_index)]
                ),
                "importance_std": float(
                    importance.importances_std[int(feature_index)]
                ),
            }
            for feature_index in order
        ]

    primary_rows = rows_by_scoring[request.scorings[0]]
    ordered_features = [str(row["feature"]) for row in primary_rows]
    _write_importance_csv(
        request.output_path,
        ordered_features=ordered_features,
        rows_by_scoring=rows_by_scoring,
        scorings=request.scorings,
        n_repeats=request.n_repeats,
        eval_windows=len(y_eval),
        baseline_scores=baseline_scores,
    )
    _emit(
        progress_callback,
        "permutation_importance",
        "Permutation importance finished.",
        1.0,
    )
    return PermutationImportanceResult(
        model_path=request.model_path,
        output_path=request.output_path,
        analysis_component=analysis_component,
        scorings=tuple(request.scorings),
        baseline_scores=baseline_scores,
        rows=tuple(primary_rows),
        dataset_summary=summary,
    )


__all__ = [
    "apply_analysis_training_filters",
    "calculate_permutation_importance",
    "compare_candidate_to_global_baseline",
    "cfg_from_bundle_for_analysis",
    "evaluate_model_on_source_files",
    "get_or_build_analysis_dataset",
    "analysis_dataset_cache_location",
    "load_analysis_dataset_cache",
    "rebuild_feature_dataset",
    "save_analysis_dataset_cache",
    "trained_label_ids_from_bundle",
]
