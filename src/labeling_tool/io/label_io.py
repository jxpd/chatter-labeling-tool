# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Resolve, load, save, and summarize label files for measurements."""

import glob
import logging
import os
from dataclasses import dataclass
from typing import Iterable

from labeling_tool.atomic_io import backup_path_for
from labeling_tool.label_schema import (
    DEFAULT_LABEL_METRIC_STAT_KEYS,
    label_metric_key,
    parse_label_metric_key,
)
from labeling_tool.io.annotation_json import (
    annotation_sample_count,
    annotation_source_matches_file,
    build_annotation_json_filename,
    compute_annotation_label_stats,
    compute_file_sha256,
    export_label_tracks_to_annotation_json,
    load_label_tracks_from_annotation_data,
    read_annotation_json_data,
)
from labeling_tool.io.data_exchange_json import (
    DataExchangeValidationError,
    NormalizedDataExchange,
    label_set_fingerprint,
    read_data_exchange_json,
    read_exchange_source_reference,
)
from labeling_tool.io.label_errors import (
    AnnotationParseError,
    LabelLoadResult,
    LabelLoadStatus,
    UnsupportedAnnotationSchemaError,
)
from labeling_tool.runtime_config import (
    build_measurement_identity,
    get_default_label_export_dir,
    get_default_labeler_id,
    normalize_labeler_id,
)


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _ResolvedAnnotation:
    source_path: str
    target_path: str
    mismatched_paths: tuple[str, ...] = ()
    ambiguous_candidates: tuple[dict, ...] = ()
    document: NormalizedDataExchange | None = None


def get_label_export_dir(output_dir: str | None = None) -> str:
    """Return the explicit or configured directory for label exports."""

    return output_dir or get_default_label_export_dir()


def _resolve_labeler_id(labeler_id: str | None) -> str:
    normalized = normalize_labeler_id(labeler_id) or get_default_labeler_id()
    if normalized is None:
        raise ValueError("A labeler_id is required for label file resolution.")
    return normalized


def _build_label_path_for_labeler(
    file_path: str,
    machine_name: str,
    labeler_id: str,
    output_dir: str | None = None,
    *,
    data_dir: str | None = None,
    source_sha256: str | None = None,
) -> str:
    """Build the canonical aggregate path; labeler_id remains API context.

    Callers that already hold the checksum from a file scan can pass it to
    avoid reading a potentially large measurement file again. Invalid cached
    values deliberately fall back to hashing the source file.
    """

    export_dir = get_label_export_dir(output_dir)
    try:
        annotation_filename = build_annotation_json_filename(source_sha256 or "")
    except ValueError:
        resolved_sha256 = compute_file_sha256(file_path)
        if resolved_sha256 is None:
            raise ValueError(
                f"Could not compute SHA-256 for source measurement: {file_path}"
            )
        annotation_filename = build_annotation_json_filename(resolved_sha256)
    return os.path.join(export_dir, annotation_filename)


def build_label_json_path(
    file_path: str,
    machine_name: str,
    output_dir: str | None = None,
    *,
    labeler_id: str | None = None,
    data_dir: str | None = None,
    source_sha256: str | None = None,
) -> str:
    """Build the canonical one-file-per-measurement annotation JSON path."""

    return _build_label_path_for_labeler(
        file_path,
        machine_name,
        _resolve_labeler_id(labeler_id),
        output_dir=output_dir,
        data_dir=data_dir,
        source_sha256=source_sha256,
    )


def iter_label_json_paths(
    file_path: str,
    machine_name: str,
    output_dir: str | None = None,
    *,
    labeler_id: str | None = None,
    data_dir: str | None = None,
    source_sha256: str | None = None,
) -> list[str]:
    """Return the single canonical aggregate path for the current format."""

    return [
        _build_label_path_for_labeler(
            file_path,
            machine_name,
            _resolve_labeler_id(labeler_id),
            output_dir=output_dir,
            data_dir=data_dir,
            source_sha256=source_sha256,
        )
    ]


def _hash_matching_annotation_paths(
    file_path: str,
    output_dir: str | None,
    *,
    labeler_ids: Iterable[str] | None = None,
    excluded_paths: Iterable[str] = (),
) -> list[str]:
    export_dir = get_label_export_dir(output_dir)
    if not os.path.isdir(export_dir):
        return []
    source_sha256 = compute_file_sha256(file_path)
    if source_sha256 is None:
        return []

    excluded = {os.path.abspath(path) for path in excluded_paths}
    requested_labelers = list(labeler_ids or [])
    matches_by_labeler: dict[str, list[str]] = {
        labeler_id: [] for labeler_id in requested_labelers
    }
    other_matches: list[str] = []
    for json_path in sorted(glob.glob(os.path.join(export_dir, "*.json"))):
        if os.path.abspath(json_path) in excluded:
            continue
        reference = read_exchange_source_reference(json_path)
        if reference is None or reference.get("source_checksum_sha256") != source_sha256:
            continue
        reference_labelers = set(reference.get("labeler_ids") or ())
        for labeler_id in requested_labelers:
            if labeler_id in reference_labelers:
                matches_by_labeler[labeler_id].append(json_path)
        if not requested_labelers:
            other_matches.append(json_path)

    ordered_matches = []
    for labeler_id in requested_labelers:
        ordered_matches.extend(matches_by_labeler[labeler_id])
    ordered_matches.extend(other_matches)
    return list(dict.fromkeys(ordered_matches))


def find_label_json_paths_for_measurement(
    file_path: str,
    machine_name: str,
    output_dir: str | None = None,
    *,
    data_dir: str | None = None,
) -> list[str]:
    """Find all path- or SHA-256-matched label JSON files for a measurement."""

    export_dir = get_label_export_dir(output_dir)
    measurement = build_measurement_identity(file_path, machine_name, data_dir=data_dir)
    source_sha256 = compute_file_sha256(file_path)
    canonical_path = (
        os.path.join(export_dir, build_annotation_json_filename(source_sha256))
        if source_sha256 is not None
        else None
    )
    path_candidates = (
        [canonical_path]
        if canonical_path is not None and os.path.isfile(canonical_path)
        else []
    )
    path_candidates.extend(
        sorted(
            glob.glob(
                os.path.join(export_dir, f"label_{measurement['measurement_key']}__*.json")
            )
        )
    )
    path_candidates = list(dict.fromkeys(path_candidates))
    path_matches = []
    for json_path in path_candidates:
        reference = read_exchange_source_reference(json_path)
        if (
            reference is not None
            and reference.get("source_checksum_sha256") == source_sha256
        ):
            path_matches.append(json_path)
    hash_matches = _hash_matching_annotation_paths(
        file_path,
        output_dir,
        excluded_paths=path_candidates,
    )
    return path_matches + hash_matches


def find_database_snapshot_for_measurement(
    file_path: str,
    output_dir: str | None = None,
    *,
    labeler_id: str | None = None,
) -> tuple[str, NormalizedDataExchange] | None:
    """Return a hash-matched immutable DB snapshot for metadata enrichment."""

    candidates: list[tuple[int, str, NormalizedDataExchange]] = []
    normalized_labeler = normalize_labeler_id(labeler_id)
    for path in _hash_matching_annotation_paths(file_path, output_dir):
        try:
            document = read_data_exchange_json(path)
        except DataExchangeValidationError:
            continue
        if document.origin != "database_snapshot":
            continue
        priority = 0 if normalized_labeler in document.label_sets else 1
        candidates.append((priority, path, document))
    if not candidates:
        return None
    _priority, path, document = min(
        candidates,
        key=lambda item: (item[0], item[1].lower()),
    )
    return path, document


def _candidate_details(
    path: str,
    document: NormalizedDataExchange,
    labeler_id: str,
) -> dict:
    label_set = document.label_set_for(labeler_id)
    return {
        "path": path,
        "filename": os.path.basename(path),
        "origin": document.origin,
        "format": document.source_format,
        "labeler_id": labeler_id,
        "updated_at_utc": (
            label_set.get("updated_at_utc") if label_set is not None else None
        ),
        "comment": label_set.get("comment", "") if label_set is not None else "",
        "fingerprint": (
            label_set_fingerprint(label_set) if label_set is not None else None
        ),
    }


def _resolve_annotation_candidate(
    file_path: str,
    machine_name: str,
    output_dir: str | None = None,
    *,
    labeler_id: str | None = None,
    data_dir: str | None = None,
    preferred_annotation_path: str | None = None,
) -> _ResolvedAnnotation:
    """Resolve one source without silently choosing conflicting label sets."""

    resolved_labeler = _resolve_labeler_id(labeler_id)
    canonical_path = _build_label_path_for_labeler(
        file_path,
        machine_name,
        resolved_labeler,
        output_dir=output_dir,
        data_dir=data_dir,
    )
    source_sha256 = compute_file_sha256(file_path)
    mismatched_paths: list[str] = []

    measurement_key = build_measurement_identity(
        file_path,
        machine_name,
        data_dir=data_dir,
    )["measurement_key"]
    export_dir = get_label_export_dir(output_dir)
    for candidate_path in sorted(glob.glob(os.path.join(export_dir, "*.json"))):
        reference = read_exchange_source_reference(candidate_path)
        if reference is None:
            continue
        if (
            reference.get("measurement_key") == measurement_key
            and reference.get("source_checksum_sha256") != source_sha256
        ):
            mismatched_paths.append(candidate_path)

    if os.path.exists(canonical_path):
        reference = read_exchange_source_reference(canonical_path)
        if reference is None or reference.get("source_checksum_sha256") != source_sha256:
            mismatched_paths.append(canonical_path)

    exact_paths = _hash_matching_annotation_paths(
        file_path,
        output_dir,
        excluded_paths=(),
    )
    if os.path.exists(canonical_path) and canonical_path not in exact_paths:
        reference = read_exchange_source_reference(canonical_path)
        if reference is not None and reference.get("source_checksum_sha256") == source_sha256:
            exact_paths.insert(0, canonical_path)

    candidates: list[tuple[str, NormalizedDataExchange]] = []
    metadata_sources: list[tuple[str, NormalizedDataExchange]] = []
    for path in exact_paths:
        try:
            document = read_data_exchange_json(path)
        except DataExchangeValidationError:
            if os.path.abspath(path) == os.path.abspath(canonical_path):
                mismatched_paths.append(path)
            continue
        if document.label_set_for(resolved_labeler) is not None:
            candidates.append((path, document))
        elif document.origin == "database_snapshot":
            metadata_sources.append((path, document))

    if preferred_annotation_path:
        preferred = os.path.abspath(preferred_annotation_path)
        for path, document in candidates:
            if os.path.abspath(path) == preferred:
                target = canonical_path if document.origin == "database_snapshot" else path
                return _ResolvedAnnotation(
                    source_path=path,
                    target_path=target,
                    mismatched_paths=tuple(dict.fromkeys(mismatched_paths)),
                    document=document,
                )
        raise DataExchangeValidationError(
            "The selected annotation is not a matching source for this measurement and labeler."
        )

    fingerprint_groups: dict[str, list[tuple[str, NormalizedDataExchange]]] = {}
    for path, document in candidates:
        label_set = document.label_set_for(resolved_labeler)
        fingerprint_groups.setdefault(label_set_fingerprint(label_set), []).append((path, document))
    if len(fingerprint_groups) > 1:
        details = tuple(
            _candidate_details(path, document, resolved_labeler)
            for path, document in sorted(candidates, key=lambda item: item[0].lower())
        )
        return _ResolvedAnnotation(
            source_path=details[0]["path"],
            target_path=canonical_path,
            mismatched_paths=tuple(dict.fromkeys(mismatched_paths)),
            ambiguous_candidates=details,
        )

    if candidates:
        def rank(item: tuple[str, NormalizedDataExchange]) -> tuple[int, str]:
            path, document = item
            if document.origin == "native" and os.path.abspath(path) == os.path.abspath(canonical_path):
                priority = 0
            elif document.origin == "native":
                priority = 1
            else:
                priority = 2
            return priority, path.lower()

        path, document = min(candidates, key=rank)
        target = canonical_path if document.origin == "database_snapshot" else path
        return _ResolvedAnnotation(
            source_path=path,
            target_path=target,
            mismatched_paths=tuple(dict.fromkeys(mismatched_paths)),
            document=document,
        )

    if metadata_sources:
        path, document = min(metadata_sources, key=lambda item: item[0].lower())
        return _ResolvedAnnotation(
            source_path=path,
            target_path=canonical_path,
            mismatched_paths=tuple(dict.fromkeys(mismatched_paths)),
            document=document,
        )

    if mismatched_paths:
        digest_suffix = source_sha256[:12] if source_sha256 else "unknown"
        target = f"{canonical_path}.source-mismatch-{digest_suffix}"
    else:
        target = canonical_path
    return _ResolvedAnnotation(
        source_path=(mismatched_paths[0] if mismatched_paths else canonical_path),
        target_path=target,
        mismatched_paths=tuple(dict.fromkeys(mismatched_paths)),
    )


def _resolve_label_json_path_details(
    file_path: str,
    machine_name: str,
    output_dir: str | None = None,
    *,
    labeler_id: str | None = None,
    data_dir: str | None = None,
) -> tuple[str, list[str]]:
    """Resolve the label path and report existing-but-mismatched candidates.

    Returns ``(resolved_path, mismatched_paths)``. ``mismatched_paths`` lists
    existing candidate files whose source reference is unreadable or does not
    match the measurement bytes; in that case ``resolved_path`` is a diverted
    save target so the mismatched file cannot be overwritten.
    """

    resolved = _resolve_annotation_candidate(
        file_path,
        machine_name,
        output_dir=output_dir,
        labeler_id=labeler_id,
        data_dir=data_dir,
    )
    resolved_path = (
        resolved.source_path
        if resolved.document is not None and not resolved.ambiguous_candidates
        else resolved.target_path
    )
    return resolved_path, list(resolved.mismatched_paths)


def resolve_label_json_path(
    file_path: str,
    machine_name: str,
    output_dir: str | None = None,
    *,
    labeler_id: str | None = None,
    data_dir: str | None = None,
) -> str:
    """Return the current-format label path matched by path or source SHA-256."""

    resolved_path, _mismatched_paths = _resolve_label_json_path_details(
        file_path,
        machine_name,
        output_dir=output_dir,
        labeler_id=labeler_id,
        data_dir=data_dir,
    )
    return resolved_path


def _existing_backup_path(path: str) -> str | None:
    backup = backup_path_for(path)
    return backup if os.path.exists(backup) else None


def load_label_tracks_for_measurement(
    file_path: str,
    machine_name: str,
    n_samples: int,
    fs: float,
    output_dir: str | None = None,
    *,
    labeler_id: str | None = None,
    data_dir: str | None = None,
    allow_length_mismatch: bool = False,
    preferred_annotation_path: str | None = None,
) -> LabelLoadResult:
    """Resolve and load saved two-track labels for a measurement.

    Every outcome is explicit in ``LabelLoadResult.status``: unreadable,
    unsupported, source-mismatched, or length-inconsistent files are never
    reported as missing labels, so callers cannot silently replace them.

    ``allow_length_mismatch`` loads a file whose stored sample count differs
    from the measurement anyway (segments clamp to the loaded length); it is
    reserved for an explicit user decision in the recovery flow.
    """

    expected_samples = int(n_samples)
    resolved = _resolve_annotation_candidate(
        file_path,
        machine_name,
        output_dir=output_dir,
        labeler_id=labeler_id,
        data_dir=data_dir,
        preferred_annotation_path=preferred_annotation_path,
    )
    json_path = resolved.source_path
    target_path = resolved.target_path
    mismatched_paths = list(resolved.mismatched_paths)

    if resolved.ambiguous_candidates:
        return LabelLoadResult(
            status=LabelLoadStatus.AMBIGUOUS,
            tracks=None,
            path=json_path,
            target_path=target_path,
            error=(
                "Multiple annotations contain different label content for "
                "the same source bytes and labeler. Choose a source explicitly."
            ),
            expected_n_samples=expected_samples,
            candidates=resolved.ambiguous_candidates,
        )

    if resolved.document is None:
        if mismatched_paths:
            mismatched_path = mismatched_paths[0]
            try:
                read_annotation_json_data(mismatched_path)
            except UnsupportedAnnotationSchemaError as exc:
                status, error = LabelLoadStatus.UNSUPPORTED_SCHEMA, str(exc)
            except AnnotationParseError as exc:
                status, error = LabelLoadStatus.CORRUPT, str(exc)
            else:
                status = LabelLoadStatus.SOURCE_MISMATCH
                error = (
                    "Saved labels exist but belong to a different version of "
                    f"the measurement file: {mismatched_path}"
                )
            return LabelLoadResult(
                status=status,
                tracks=None,
                path=mismatched_path,
                target_path=target_path,
                backup_path=_existing_backup_path(mismatched_path),
                error=error,
                expected_n_samples=expected_samples,
            )
        return LabelLoadResult(
            status=LabelLoadStatus.MISSING,
            tracks=None,
            path=target_path,
            target_path=target_path,
            expected_n_samples=expected_samples,
        )

    backup_path = _existing_backup_path(json_path)
    data = resolved.document.as_annotation_data()

    stored_samples = annotation_sample_count(data)
    if stored_samples is not None and expected_samples > 0 and stored_samples != expected_samples:
        if not allow_length_mismatch:
            return LabelLoadResult(
                status=LabelLoadStatus.LENGTH_MISMATCH,
                tracks=None,
                path=json_path,
                target_path=target_path,
                backup_path=backup_path,
                error=(
                    f"Annotation stores {stored_samples} samples, but the loaded "
                    f"measurement has {expected_samples} samples."
                ),
                expected_n_samples=expected_samples,
            )
        logger.warning(
            "Loading length-mismatched annotation after explicit user consent "
            "path=%s stored=%d loaded=%d",
            json_path,
            stored_samples,
            expected_samples,
        )

    tracks = load_label_tracks_from_annotation_data(
        data,
        n_samples,
        fs,
        labeler_id=_resolve_labeler_id(labeler_id),
    )
    return LabelLoadResult(
        status=LabelLoadStatus.LOADED,
        tracks=tracks,
        path=json_path,
        target_path=target_path,
        backup_path=backup_path,
        expected_n_samples=expected_samples,
    )


def save_label_tracks_for_measurement(
    file_path: str,
    machine_name: str,
    rpm: float,
    *,
    engagement,
    engagement_confidence,
    engagement_source=None,
    engagement_review_status=None,
    engagement_human_confidence=None,
    stability,
    stability_confidence,
    stability_source=None,
    stability_review_status=None,
    stability_human_confidence=None,
    fs: float,
    output_dir: str | None = None,
    labeler_id: str | None = None,
    data_dir: str | None = None,
    auto_proba=None,
    auto_proba_classes=None,
    auto_model_id: str | None = None,
    metadata: dict | None = None,
    auto_engagement=None,
    auto_stability=None,
    classification_sets=None,
    label_provenance: dict | None = None,
    label_comment: str | None = None,
    file_tags=None,
    allow_overwrite_invalid: bool = False,
) -> str:
    """Save two-track labels and their metadata through the annotation JSON path."""

    return export_label_tracks_to_annotation_json(
        file_path,
        machine_name,
        rpm,
        engagement=engagement,
        engagement_confidence=engagement_confidence,
        engagement_source=engagement_source,
        engagement_review_status=engagement_review_status,
        engagement_human_confidence=engagement_human_confidence,
        stability=stability,
        stability_confidence=stability_confidence,
        stability_source=stability_source,
        stability_review_status=stability_review_status,
        stability_human_confidence=stability_human_confidence,
        fs=fs,
        output_dir=output_dir,
        labeler_id=_resolve_labeler_id(labeler_id),
        data_dir=data_dir,
        metadata=metadata,
        auto_proba=auto_proba,
        auto_proba_classes=auto_proba_classes,
        auto_model_id=auto_model_id,
        auto_engagement=auto_engagement,
        auto_stability=auto_stability,
        classification_sets=classification_sets,
        label_provenance=label_provenance,
        label_comment=label_comment,
        file_tags=file_tags,
        allow_overwrite_invalid=allow_overwrite_invalid,
    )


def _metric_keys_from_label_ids(label_ids) -> list[tuple[str, str, int]]:
    raw_ids = list(label_ids) if label_ids is not None else list(DEFAULT_LABEL_METRIC_STAT_KEYS)
    specs: list[tuple[str, str, int]] = []
    seen_keys: set[str] = set()
    for raw_id in raw_ids:
        parsed = parse_label_metric_key(raw_id)
        if parsed is None:
            continue
        track_name, label_id = parsed
        key = label_metric_key(track_name, label_id)
        if key in seen_keys:
            continue
        seen_keys.add(key)
        specs.append((key, track_name, int(label_id)))
    return specs


def compute_saved_label_stats(
    json_path: str,
    label_ids: Iterable | None = None,
    *,
    labeler_id: str | None = None,
) -> dict:
    """Summarize a current-format annotation JSON file."""

    metric_specs = _metric_keys_from_label_ids(label_ids)
    metric_keys = [key for key, _track_name, _label_id in metric_specs]
    if os.path.exists(json_path):
        return compute_annotation_label_stats(
            json_path,
            label_ids=metric_keys,
            labeler_id=normalize_labeler_id(labeler_id) or get_default_labeler_id(),
        )
    return {
        "exists": False,
        "segments": 0,
        "total_duration_s": 0.0,
        "avg_confidence": None,
        "track_segment_count": {"process": 0, "stability": 0},
        "track_total_duration_s": {"process": 0.0, "stability": 0.0},
        "label_duration_s": {key: 0.0 for key in metric_keys},
        "label_share_pct": {key: 0.0 for key in metric_keys},
        "label_avg_confidence": {key: None for key in metric_keys},
    }
