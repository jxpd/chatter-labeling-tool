# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""DB-friendly annotation JSON import/export for process/stability labels."""

from __future__ import annotations

import copy
from datetime import datetime, timedelta, timezone
import hashlib
import json
import logging
import math
import os
import re
from pathlib import Path
from typing import Any

import numpy as np

from labeling_tool.atomic_io import atomic_write_json
from labeling_tool.io.label_errors import (
    AnnotationFileError,
    AnnotationOverwriteError,
    AnnotationParseError,
    UnsupportedAnnotationSchemaError,
)
from labeling_tool.label_schema import (
    DEFAULT_LABEL_METRIC_STAT_KEYS,
    DEFAULT_HUMAN_CONFIDENCE_WEIGHTS,
    ENGAGEMENT_MATERIAL_ENTRY,
    ENGAGEMENT_MATERIAL_ENTRY_EXIT,
    ENGAGEMENT_MATERIAL_EXIT,
    ENGAGEMENT_OUTSIDE_MATERIAL,
    ENGAGEMENT_SPINDLE_OFF,
    ENGAGEMENT_SPINDLE_STARTUP_POST,
    ENGAGEMENT_UNKNOWN,
    HUMAN_CONFIDENCE_UNSET,
    LABEL_METRIC_TRACK_LEGACY,
    LABEL_REVIEW_STATUS_IDS,
    LABEL_REVIEW_STATUS_NAMES,
    LABEL_REVIEW_UNREVIEWED,
    LABEL_SOURCE_HEURISTIC_AUTO,
    LABEL_SOURCE_IMPORTED,
    LABEL_SOURCE_MANUAL_OVERRIDE,
    LABEL_SOURCE_NAMES,
    LABEL_SOURCE_UNKNOWN,
    STABILITY_NA,
    compose_legacy_labels_from_tracks,
    default_review_status_for_source,
    enforce_track_constraints,
    empty_label_tracks,
    human_confidence_level_from_weight,
    label_metric_key,
    LEGACY_METRIC_ID_BY_TRACK_LABEL,
    normalize_human_confidence_level,
    parse_label_metric_key,
    resolve_material_entry_exit_labels,
    tracks_from_arrays,
)
from labeling_tool.label_state import UNLABELED_LABEL_ID
from labeling_tool.runtime_config import (
    build_measurement_identity,
    get_default_label_export_dir,
    get_default_labeler_id,
    normalize_labeler_id,
)

logger = logging.getLogger(__name__)


ANNOTATION_SCHEMA_VERSION = "2026-07-12"
SUPPORTED_ANNOTATION_SCHEMA_VERSIONS = frozenset({
    ANNOTATION_SCHEMA_VERSION,
    "2026-06-09",
})
ANNOTATION_LABEL_MODEL = "process_stability"
ANNOTATION_JSON_FILENAME_PREFIX = "measurement_annotation_"
MANUAL_FILE_TAGS = ("relevant", "irrelevant", "usable", "unusable", "reference")
INCOMPLETE_LABEL_SAVE_FILE_TAGS = frozenset({"irrelevant", "unusable"})
_MANUAL_FILE_TAG_ALIASES = {
    "useable": "usable",
    "not_relevant": "irrelevant",
    "not_usable": "unusable",
}
_EXCLUSIVE_FILE_TAGS = {
    "relevant": "irrelevant",
    "irrelevant": "relevant",
    "usable": "unusable",
    "unusable": "usable",
}

PROCESS_LABEL_CODES = {
    -1: "unknown",
    0: "outside_material",
    1: "spindle_off",
    2: "spindle_startup_post",
    4: "material_entry",
    5: "material_exit",
    6: "unknown_cutting",
    7: "steady_engagement",
    8: "varying_engagement",
    9: "cutting_during_turns",
}
PROCESS_CODE_TO_ID = {value: key for key, value in PROCESS_LABEL_CODES.items()}

STABILITY_LABEL_CODES = {
    -1: "not_applicable",
    0: "chatter",
    1: "stable",
    2: "stability_transition",
}
STABILITY_CODE_TO_ID = {value: key for key, value in STABILITY_LABEL_CODES.items()}


def build_annotation_json_filename(source_checksum_sha256: str) -> str:
    """Return the canonical one-file-per-measurement annotation filename."""

    checksum = _normalize_sha256(source_checksum_sha256)
    if checksum is None:
        raise ValueError("A valid source-file SHA-256 is required for annotation storage.")
    return f"{ANNOTATION_JSON_FILENAME_PREFIX}{checksum}.json"


SOURCE_IDS_BY_NAME = {
    "unknown": LABEL_SOURCE_UNKNOWN,
    "heuristic_auto": LABEL_SOURCE_HEURISTIC_AUTO,
    "manual_override": LABEL_SOURCE_MANUAL_OVERRIDE,
    "manual": LABEL_SOURCE_MANUAL_OVERRIDE,
    "human": LABEL_SOURCE_MANUAL_OVERRIDE,
    "imported": LABEL_SOURCE_IMPORTED,
    "algorithm": LABEL_SOURCE_HEURISTIC_AUTO,
    "model": LABEL_SOURCE_HEURISTIC_AUTO,
}

_FILE_SHA256_CACHE: dict[str, tuple[int, int, int, int, str]] = {}
_FILE_SHA256_CACHE_MAX_ENTRIES = 256


def normalize_file_tags(tags: Any) -> list[str]:
    """Normalize manual per-labeler file tags while enforcing exclusive pairs."""

    if tags is None:
        return []
    if isinstance(tags, str):
        raw_values = re.split(r"[,;\s]+", tags)
    elif isinstance(tags, (list, tuple, set)):
        raw_values = list(tags)
    else:
        raw_values = [tags]

    normalized: list[str] = []
    allowed = set(MANUAL_FILE_TAGS)
    for raw in raw_values:
        text = str(raw or "").strip().lower().replace("-", "_")
        text = re.sub(r"[^a-z0-9_]+", "_", text).strip("_")
        text = _MANUAL_FILE_TAG_ALIASES.get(text, text)
        if text not in allowed:
            continue
        opposite = _EXCLUSIVE_FILE_TAGS.get(text)
        if opposite in normalized:
            normalized = [tag for tag in normalized if tag != opposite]
        if text not in normalized:
            normalized.append(text)
    return normalized


def file_tags_allow_incomplete_labels(tags: Any) -> bool:
    """Return whether file disposition tags permit sparse segment coverage.

    ``irrelevant`` describes an out-of-scope measurement and ``unusable``
    describes a measurement that cannot support trustworthy analysis. In both
    cases, preserving the screening decision is more important than forcing a
    complete process/stability annotation.
    """

    return bool(INCOMPLETE_LABEL_SAVE_FILE_TAGS.intersection(normalize_file_tags(tags)))


def is_annotation_json_family_data(data: Any) -> bool:
    """Return whether a payload belongs to any annotation-JSON development version."""

    return (
        isinstance(data, dict)
        and "measurement" in data
        and ("label_sets" in data or "classification_sets" in data)
    )


def is_annotation_json_data(data: Any) -> bool:
    """Return whether a payload matches a supported annotation format."""

    if not is_annotation_json_family_data(data):
        return False
    if data.get("schema_version") not in SUPPORTED_ANNOTATION_SCHEMA_VERSIONS:
        return False
    if data.get("label_model") != ANNOTATION_LABEL_MODEL:
        return False
    if not str(data.get("project_key") or "").strip():
        return False

    measurement = data.get("measurement")
    if not isinstance(measurement, dict):
        return False
    if not str(measurement.get("measurement_key") or "").strip():
        return False
    if not str(measurement.get("relative_source_path") or "").strip():
        return False
    if _normalize_sha256(measurement.get("source_checksum_sha256")) is None:
        return False
    if measurement.get("source_checksum_scope") != "source_file_bytes":
        return False

    label_sets = data.get("label_sets")
    if not isinstance(label_sets, list) or not label_sets:
        return False
    for label_set in label_sets:
        if not isinstance(label_set, dict):
            return False
        if not normalize_labeler_id(label_set.get("labeler_id")):
            return False
        if "comment" in label_set and not isinstance(label_set.get("comment"), str):
            return False
        if "label_set_key" in label_set or "engagement_segments" in label_set:
            return False
        if not isinstance(label_set.get("process_segments"), list):
            return False
        if not isinstance(label_set.get("stability_segments"), list):
            return False
    return True


def is_annotation_json_file(json_path: str) -> bool:
    """Return whether a file appears to be an annotation JSON file."""

    try:
        with open(json_path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError):
        return False
    return is_annotation_json_data(data)


def read_annotation_json_data(json_path: str) -> dict:
    """Read and validate an annotation JSON file, never masking failures.

    Raises:
        AnnotationParseError: the file is unreadable, not valid JSON, or
            structurally not a valid annotation document.
        UnsupportedAnnotationSchemaError: the file is an annotation document,
            but its schema version or label model is not supported.
    """

    try:
        with open(json_path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
    except OSError as exc:
        raise AnnotationParseError(json_path, f"Annotation file is unreadable: {exc}") from exc
    except ValueError as exc:
        raise AnnotationParseError(json_path, f"Annotation file is not valid JSON: {exc}") from exc
    if not is_annotation_json_family_data(data):
        raise AnnotationParseError(json_path, "File is not an annotation JSON document.")
    found_version = data.get("schema_version")
    if found_version not in SUPPORTED_ANNOTATION_SCHEMA_VERSIONS or data.get("label_model") != ANNOTATION_LABEL_MODEL:
        raise UnsupportedAnnotationSchemaError(
            json_path,
            f"Annotation schema {found_version!r} (label model "
            f"{data.get('label_model')!r}) is not supported by this build; "
            f"expected one of {sorted(SUPPORTED_ANNOTATION_SCHEMA_VERSIONS)!r}.",
            found_version=found_version,
        )
    if not is_annotation_json_data(data):
        raise AnnotationParseError(json_path, "Annotation document is structurally invalid.")
    return data


def read_annotation_exchange_data(json_path: str) -> dict:
    """Read a native annotation or immutable database snapshot.

    Native files continue to use the authoritative validation above. External
    database formats are normalized only in memory and are never written back.
    """

    try:
        with open(json_path, "r", encoding="utf-8") as handle:
            raw = json.load(handle)
    except OSError as exc:
        raise AnnotationParseError(
            json_path, f"Annotation file is unreadable: {exc}"
        ) from exc
    except ValueError as exc:
        raise AnnotationParseError(
            json_path, f"Annotation file is not valid JSON: {exc}"
        ) from exc
    if is_annotation_json_family_data(raw):
        return read_annotation_json_data(json_path)

    from labeling_tool.io.data_exchange_json import (
        DataExchangeValidationError,
        read_data_exchange_json,
    )

    try:
        return read_data_exchange_json(json_path).as_annotation_data()
    except DataExchangeValidationError as exc:
        raise AnnotationParseError(json_path, str(exc)) from exc


def annotation_sample_count(data: Any) -> int | None:
    """Return the stored measurement sample count, when present and plausible."""

    measurement = data.get("measurement") if isinstance(data, dict) else None
    if not isinstance(measurement, dict):
        return None
    try:
        count = int(measurement.get("sample_count"))
    except (TypeError, ValueError):
        return None
    return count if count > 0 else None


def _utc_datetime_text(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")


def _utc_now_text() -> str:
    return _utc_datetime_text(datetime.now(timezone.utc))


def _utc_text_from_timestamp(timestamp_s: float) -> str | None:
    try:
        timestamp = float(timestamp_s)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(timestamp):
        return None
    return _utc_datetime_text(datetime.fromtimestamp(timestamp, timezone.utc))


def _synthetic_time_origin_utc(filepath: str) -> str | None:
    try:
        stat_result = Path(str(filepath)).expanduser().stat()
    except OSError:
        return None
    timestamp = getattr(stat_result, "st_birthtime", None)
    if timestamp is None:
        timestamp = stat_result.st_mtime
    return _utc_text_from_timestamp(timestamp)


def _parse_utc_datetime(value: Any) -> datetime | None:
    text = str(value or "").strip()
    if not text:
        return None
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _normalize_utc_datetime_text(value: Any) -> str | None:
    parsed = _parse_utc_datetime(value)
    return _utc_datetime_text(parsed) if parsed is not None else None


def _utc_time_text(origin_utc: Any, offset_s: float) -> str | None:
    origin = _parse_utc_datetime(origin_utc)
    if origin is None:
        return None
    return _utc_datetime_text(origin + timedelta(seconds=float(offset_s)))


def _slugify_key(text: Any, *, fallback: str = "item") -> str:
    normalized = str(text or "").strip().lower()
    normalized = re.sub(r"[^a-z0-9]+", "-", normalized).strip("-")
    return normalized or fallback


def _run_key_time(text: str) -> str:
    return re.sub(r"[^0-9TZ]", "", str(text or "")) or "run"


def _finite_float_or_none(value: Any) -> float | None:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    return numeric if math.isfinite(numeric) else None


def _normalize_sha256(value: Any) -> str | None:
    text = str(value or "").strip().lower()
    if len(text) != 64 or any(character not in "0123456789abcdef" for character in text):
        return None
    return text


def compute_file_sha256(path: str | os.PathLike, *, chunk_size: int = 8 * 1024 * 1024) -> str | None:
    """Return the SHA-256 checksum of the exact source file bytes."""

    try:
        normalized_path = str(Path(path).expanduser().resolve(strict=False))
        stat_before = os.stat(normalized_path)
        cache_key = (
            int(stat_before.st_size),
            int(stat_before.st_mtime_ns),
            int(stat_before.st_ctime_ns),
            int(stat_before.st_ino),
        )
        cached = _FILE_SHA256_CACHE.get(normalized_path)
        if cached is not None and cached[:4] == cache_key:
            return cached[4]
        read_size = max(1, int(chunk_size))
        hasher = hashlib.sha256()
        with open(normalized_path, "rb") as handle:
            for chunk in iter(lambda: handle.read(read_size), b""):
                hasher.update(chunk)
        stat_after = os.stat(normalized_path)
        if (
            int(stat_after.st_size),
            int(stat_after.st_mtime_ns),
            int(stat_after.st_ctime_ns),
            int(stat_after.st_ino),
        ) != cache_key:
            return None
        digest = hasher.hexdigest()
        if len(_FILE_SHA256_CACHE) >= _FILE_SHA256_CACHE_MAX_ENTRIES:
            _FILE_SHA256_CACHE.pop(next(iter(_FILE_SHA256_CACHE)))
        _FILE_SHA256_CACHE[normalized_path] = (*cache_key, digest)
        return digest
    except (OSError, ValueError):
        return None


def read_annotation_source_reference(json_path: str | os.PathLike) -> dict[str, Any] | None:
    """Read the source identity fields needed for hash-based label matching."""

    try:
        with open(json_path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError, TypeError):
        return None
    if not is_annotation_json_data(data):
        return None

    measurement = data.get("measurement")
    if not isinstance(measurement, dict):
        return None
    scope = str(measurement.get("source_checksum_scope") or "").strip().lower()
    checksum = _normalize_sha256(measurement.get("source_checksum_sha256"))
    if scope != "source_file_bytes":
        checksum = None

    labeler_ids = []
    for label_set in data.get("label_sets") or []:
        if not isinstance(label_set, dict):
            continue
        labeler_id = str(label_set.get("labeler_id") or "").strip()
        if labeler_id:
            labeler_ids.append(labeler_id)

    try:
        source_size_bytes = int(measurement.get("source_size_bytes"))
    except (TypeError, ValueError):
        source_size_bytes = None
    return {
        "source_checksum_sha256": checksum,
        "source_size_bytes": source_size_bytes,
        "measurement_key": str(measurement.get("measurement_key") or ""),
        "labeler_ids": tuple(labeler_ids),
    }


def annotation_source_matches_file(
    json_path: str | os.PathLike,
    source_path: str | os.PathLike,
    *,
    source_sha256: str | None = None,
) -> bool | None:
    """Compare an annotation source checksum with a local file.

    ``None`` means that the annotation has no usable checksum or the local file
    could not be hashed, preserving compatibility with older exports.
    """

    reference = read_annotation_source_reference(json_path)
    if reference is None:
        return None
    expected = reference.get("source_checksum_sha256")
    if not expected:
        return None
    try:
        expected_size = reference.get("source_size_bytes")
        if expected_size is not None and int(os.stat(source_path).st_size) != int(expected_size):
            return False
    except OSError:
        return None
    actual = _normalize_sha256(source_sha256) or compute_file_sha256(source_path)
    if actual is None:
        return None
    return actual == expected


def _file_size_bytes(path: str | os.PathLike) -> int | None:
    try:
        return int(Path(path).expanduser().stat().st_size)
    except OSError:
        return None


def _source_text(value: Any) -> str:
    text = str(value or "").strip()
    if not text:
        return "unknown"
    lowered = text.lower().replace(" ", "_").replace("-", "_")
    aliases = {
        "database": "config_json",
        "paper_metadata": "paper_metadata",
        "paper_timestamps": "paper_timestamps",
        "filename": "filename",
        "machine_default": "machine_default",
        "default": "default",
    }
    return aliases.get(lowered, lowered)


def _label_source_text(source_id: int | None) -> str:
    try:
        source = int(source_id)
    except (TypeError, ValueError):
        source = LABEL_SOURCE_UNKNOWN
    return LABEL_SOURCE_NAMES.get(source, "unknown")


def _source_id_from_text(value: Any, default: int = LABEL_SOURCE_MANUAL_OVERRIDE) -> int:
    text = str(value or "").strip().lower().replace("-", "_")
    return int(SOURCE_IDS_BY_NAME.get(text, default))


def _review_status_text(review_status_id: int | None) -> str:
    try:
        status_id = int(review_status_id)
    except (TypeError, ValueError):
        status_id = LABEL_REVIEW_UNREVIEWED
    return LABEL_REVIEW_STATUS_NAMES.get(status_id, "unreviewed")


def _review_status_id_from_text(value: Any, source_id: int, has_label: bool) -> int:
    text = str(value or "").strip().lower()
    if text in LABEL_REVIEW_STATUS_IDS:
        return int(LABEL_REVIEW_STATUS_IDS[text])
    return default_review_status_for_source(source_id, has_label=has_label)


def _labeler_confidence_from_values(human_level: Any, confidence: Any) -> str | None:
    normalized = normalize_human_confidence_level(human_level)
    if normalized:
        return normalized
    level = human_confidence_level_from_weight(confidence)
    return level or None


def _segment_labeler_confidence(
    source_id: int,
    review_status_id: int,
    human_level: Any,
    confidence: Any,
) -> str | None:
    if (
        int(source_id) == LABEL_SOURCE_HEURISTIC_AUTO
        and int(review_status_id) == LABEL_REVIEW_UNREVIEWED
    ):
        return None
    return _labeler_confidence_from_values(human_level, confidence)


def _confidence_weight(segment: dict, default: float = 0.0) -> float:
    source_id = _source_id_from_text(
        segment.get("source"),
        default=LABEL_SOURCE_UNKNOWN,
    )
    review_id = _review_status_id_from_text(
        segment.get("review_status"),
        source_id,
        has_label=True,
    )
    if (
        source_id == LABEL_SOURCE_HEURISTIC_AUTO
        and review_id == LABEL_REVIEW_UNREVIEWED
    ):
        return 0.0
    level = normalize_human_confidence_level(segment.get("labeler_confidence"))
    if level in DEFAULT_HUMAN_CONFIDENCE_WEIGHTS:
        return float(DEFAULT_HUMAN_CONFIDENCE_WEIGHTS[level])
    numeric = _finite_float_or_none(segment.get("confidence"))
    if numeric is not None:
        return numeric
    return float(default)


def _time_s(sample_index: int, fs: float) -> float:
    return float(sample_index / fs) if fs > 0 else 0.0


def _set_if_changed(payload: dict, key: str, value: Any) -> bool:
    if payload.get(key) == value:
        return False
    payload[key] = value
    return True


def _normalize_existing_utc_field(payload: dict, key: str) -> bool:
    if not isinstance(payload, dict) or key not in payload:
        return False
    normalized = _normalize_utc_datetime_text(payload.get(key))
    if normalized is None:
        return False
    return _set_if_changed(payload, key, normalized)


def _sample_or_none(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _normalize_segment_time_fields(segment: dict, fs: float | None, time_origin_utc: Any) -> bool:
    changed = False
    start_sample = _sample_or_none(segment.get("start_sample"))
    end_sample = _sample_or_none(segment.get("end_sample"))
    start_time_s = _finite_float_or_none(segment.get("start_time_s"))
    end_time_s = _finite_float_or_none(segment.get("end_time_s"))

    if fs is not None and fs > 0:
        if start_sample is not None:
            start_time_s = _time_s(start_sample, fs)
            changed |= _set_if_changed(segment, "start_time_s", start_time_s)
        if end_sample is not None:
            end_time_s = _time_s(end_sample, fs)
            changed |= _set_if_changed(segment, "end_time_s", end_time_s)

    if time_origin_utc:
        if start_time_s is not None:
            start_utc = _utc_time_text(time_origin_utc, start_time_s)
            if start_utc is not None:
                changed |= _set_if_changed(segment, "start_time_utc", start_utc)
        if end_time_s is not None:
            end_utc = _utc_time_text(time_origin_utc, end_time_s)
            if end_utc is not None:
                changed |= _set_if_changed(segment, "end_time_utc", end_utc)
    else:
        changed |= _normalize_existing_utc_field(segment, "start_time_utc")
        changed |= _normalize_existing_utc_field(segment, "end_time_utc")
    return changed


def normalize_annotation_utc_timestamps(data: dict) -> bool:
    """Normalize annotation JSON UTC fields to microsecond precision in-place."""

    if not is_annotation_json_family_data(data):
        return False
    changed = False
    changed |= _normalize_existing_utc_field(data, "exported_at_utc")

    measurement = data.get("measurement")
    if not isinstance(measurement, dict):
        return changed
    changed |= _normalize_existing_utc_field(measurement, "conducted_at_utc")
    changed |= _normalize_existing_utc_field(measurement, "time_origin_utc")
    time_origin_utc = measurement.get("time_origin_utc")
    if _parse_utc_datetime(time_origin_utc) is None:
        time_origin_utc = None

    sample_rate = measurement.get("sample_rate_hz")
    if isinstance(sample_rate, dict):
        fs = _finite_float_or_none(sample_rate.get("nominal"))
    else:
        fs = _finite_float_or_none(sample_rate)

    for collection_key in ("label_sets", "classification_sets"):
        collection = data.get(collection_key) or []
        if not isinstance(collection, list):
            continue
        for item in collection:
            if not isinstance(item, dict):
                continue
            changed |= _normalize_existing_utc_field(item, "created_at_utc")
            changed |= _normalize_existing_utc_field(item, "updated_at_utc")
            for segment_key in ("process_segments", "stability_segments", "engagement_segments"):
                segments = item.get(segment_key) or []
                if not isinstance(segments, list):
                    continue
                for segment in segments:
                    if isinstance(segment, dict):
                        changed |= _normalize_segment_time_fields(segment, fs, time_origin_utc)
    return changed


def _segment_start_end(segment: dict, n_samples: int, fs: float) -> tuple[int, int]:
    start_sample = segment.get("start_sample")
    end_sample = segment.get("end_sample")
    if start_sample is not None and end_sample is not None:
        try:
            start = int(start_sample)
            end = int(end_sample)
        except (TypeError, ValueError):
            start = end = 0
    else:
        try:
            start = int(float(segment.get("start_time_s", 0.0) or 0.0) * fs)
            end = int(float(segment.get("end_time_s", 0.0) or 0.0) * fs)
        except (TypeError, ValueError):
            start = end = 0
    start = max(0, min(int(n_samples), start))
    end = max(0, min(int(n_samples), end))
    return start, end


def _label_id_from_segment(segment: dict, code_to_id: dict[str, int]) -> int:
    code = str(segment.get("label_code") or "").strip().lower()
    if code in code_to_id:
        return int(code_to_id[code])
    try:
        return int(segment.get("label_id"))
    except (TypeError, ValueError):
        return UNLABELED_LABEL_ID


def _parameter_payload(
    nominal: Any,
    source: Any,
    *,
    min_value: Any = None,
    max_value: Any = None,
    varying: Any = None,
    include_when_missing: bool = False,
) -> dict | None:
    numeric = _finite_float_or_none(nominal)
    if numeric is None:
        if include_when_missing:
            return {
                "nominal": None,
                "min": None,
                "max": None,
                "varying": False,
                "source": _source_text(source),
            }
        return None
    min_numeric = _finite_float_or_none(min_value)
    max_numeric = _finite_float_or_none(max_value)
    if min_numeric is None:
        min_numeric = numeric
    if max_numeric is None:
        max_numeric = numeric
    if varying is None:
        varying_bool = not math.isclose(float(min_numeric), float(max_numeric))
    else:
        varying_bool = bool(varying)
    return {
        "nominal": float(numeric),
        "min": float(min_numeric),
        "max": float(max_numeric),
        "varying": varying_bool,
        "source": _source_text(source),
    }


def _has_declared_parameter(meta: dict, value_key: str, source_key: str, *extra_keys: str) -> bool:
    if meta.get(source_key):
        return True
    for key in extra_keys:
        if meta.get(key) not in (None, ""):
            return True
    value = _finite_float_or_none(meta.get(value_key))
    return value is not None and not math.isclose(value, 0.0)


def _segment_time_payload(start: int, end: int, fs: float, time_origin_utc: Any = None) -> dict:
    start_time_s = _time_s(start, fs)
    end_time_s = _time_s(end, fs)
    return {
        "start_sample": int(start),
        "end_sample": int(end),
        "start_time_s": start_time_s,
        "end_time_s": end_time_s,
        "start_time_utc": _utc_time_text(time_origin_utc, start_time_s),
        "end_time_utc": _utc_time_text(time_origin_utc, end_time_s),
    }


def _measurement_payload(
    filepath: str,
    machine: str,
    rpm: float,
    fs: float,
    n_samples: int,
    *,
    data_dir: str | None,
    metadata: dict | None,
) -> tuple[dict, str | None]:
    identity = build_measurement_identity(filepath, machine, data_dir=data_dir)
    rel_path = identity["relative_path"]
    meta = metadata if isinstance(metadata, dict) else {}
    duration = float(n_samples / fs) if fs > 0 else 0.0

    ap_source = meta.get("ap_source")
    cut_depth = (
        _parameter_payload(
            meta.get("ap"),
            ap_source,
            min_value=meta.get("ap_min"),
            max_value=meta.get("ap_max"),
            varying=meta.get("ap_varying"),
        )
        if _has_declared_parameter(meta, "ap", "ap_source", "ap_min", "ap_max", "ap_varying")
        else None
    )
    feed_rate = (
        _parameter_payload(
            meta.get("feed_rate_mm_min"),
            meta.get("feed_rate_source"),
            min_value=meta.get("feed_rate_min_mm_min"),
            max_value=meta.get("feed_rate_max_mm_min"),
            varying=meta.get("feed_rate_varying"),
        )
        if _has_declared_parameter(
            meta,
            "feed_rate_mm_min",
            "feed_rate_source",
            "feed_rate_min_mm_min",
            "feed_rate_max_mm_min",
            "feed_rate_varying",
        )
        else None
    )
    spindle_rpm = _parameter_payload(
        rpm,
        meta.get("rpm_source"),
        min_value=meta.get("rpm_min"),
        max_value=meta.get("rpm_max"),
        varying=meta.get("rpm_varying"),
        include_when_missing=True,
    )
    declared_time_origin_utc = _normalize_utc_datetime_text(meta.get("time_origin_utc"))
    time_origin_utc = declared_time_origin_utc or _synthetic_time_origin_utc(filepath)
    time_origin_is_synthetic = bool(
        time_origin_utc and (
            not declared_time_origin_utc
            or meta.get("time_origin_utc_is_synthetic", False)
        )
    )
    source_checksum_sha256 = compute_file_sha256(filepath)
    source_checksum_value = source_checksum_sha256 or _normalize_sha256(
        meta.get("source_checksum_sha256")
    )

    payload = {
        "measurement_key": identity["measurement_key"],
        "name": str(meta.get("name") or Path(rel_path).stem),
        "original_filename": str(meta.get("original_filename") or Path(filepath).name),
        "relative_source_path": rel_path,
        "source_checksum_sha256": source_checksum_value,
        "source_checksum_scope": "source_file_bytes" if source_checksum_value else None,
        "source_size_bytes": _file_size_bytes(filepath),
        "sample_rate_hz": {
            "nominal": float(fs),
            "source": _source_text(meta.get("fs_source") or meta.get("sample_rate_source")),
        },
        "sample_count": int(n_samples),
        "duration_s": duration,
        "conducted_at_utc": _normalize_utc_datetime_text(meta.get("conducted_at_utc")),
        "time_origin_utc": time_origin_utc,
        "time_origin_utc_is_synthetic": time_origin_is_synthetic,
        "machine_name": machine,
        "machine_axis_count": meta.get("machine_axis_count"),
        "machine_manufacturer": meta.get("machine_manufacturer"),
        "machine_workingspace_size_m2": meta.get("machine_workingspace_size_m2"),
        "machine_kinematik_type": meta.get("machine_kinematik_type"),
        "machine_power_kw": meta.get("machine_power_kw"),
        "tool_name": meta.get("tool_name"),
        "tool_cutter_count": meta.get("tool_cutter_count") or meta.get("num_teeth"),
        "tool_length": meta.get("tool_length"),
        "tool_diameter": meta.get("tool_diameter"),
        "owner_username": meta.get("owner_username"),
        "cut_type": meta.get("cut_type"),
        "material": meta.get("material"),
        "cut_depth_mm": cut_depth,
        "feed_rate_mm_min": feed_rate,
        "spindle_rpm": spindle_rpm,
        "nc_code": meta.get("nc_code"),
        "data_layout": (
            copy.deepcopy(meta.get("data_layout"))
            if isinstance(meta.get("data_layout"), dict)
            else {"columns": copy.deepcopy(meta.get("data_layout_columns"))}
            if isinstance(meta.get("data_layout_columns"), list)
            else None
        ),
    }
    return payload, identity.get("project_key")


def _existing_label_set_created_at(json_path: str, labeler_id: str) -> str | None:
    if not os.path.exists(json_path):
        return None
    try:
        with open(json_path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError):
        return None
    if not is_annotation_json_data(data):
        return None
    for label_set in data.get("label_sets") or []:
        stored_labeler = normalize_labeler_id(label_set.get("labeler_id"))
        if stored_labeler == normalize_labeler_id(labeler_id):
            created = label_set.get("created_at_utc")
            return str(created) if created else None
    return None


def _segments_from_arrays(
    labels,
    confidence,
    fs: float,
    label_codes: dict[int, str],
    *,
    source=None,
    review_status=None,
    human_confidence=None,
    skip_label_ids=None,
    time_origin_utc=None,
):
    labels_arr = np.asarray(labels).ravel()
    if not np.issubdtype(labels_arr.dtype, np.integer):
        labels_arr = np.asarray(labels, dtype=int).ravel()
    confidence_arr = np.asarray(confidence).ravel()
    if not np.issubdtype(confidence_arr.dtype, np.floating):
        confidence_arr = np.asarray(confidence, dtype=float).ravel()
    n = min(labels_arr.size, confidence_arr.size)
    if n <= 0:
        return []
    labels_arr = labels_arr[:n]
    if label_codes is PROCESS_LABEL_CODES and np.any(
        labels_arr == ENGAGEMENT_MATERIAL_ENTRY_EXIT
    ):
        labels_arr = labels_arr.copy()
        resolve_material_entry_exit_labels(labels_arr)
    confidence_arr = confidence_arr[:n]
    source_arr = np.asarray(source).ravel()[:n] if source is not None else None
    if source_arr is not None and not np.issubdtype(source_arr.dtype, np.integer):
        source_arr = np.asarray(source, dtype=int).ravel()[:n]
    if source_arr is None:
        source_arr = np.full(n, LABEL_SOURCE_MANUAL_OVERRIDE, dtype=np.int8)
    if source_arr.size != n:
        source_arr = np.full(n, LABEL_SOURCE_MANUAL_OVERRIDE, dtype=np.int8)
    review_arr = np.asarray(review_status).ravel()[:n] if review_status is not None else None
    if review_arr is not None and not np.issubdtype(review_arr.dtype, np.integer):
        review_arr = np.asarray(review_status, dtype=int).ravel()[:n]
    if review_arr is None:
        review_arr = np.full(n, LABEL_REVIEW_UNREVIEWED, dtype=np.int8)
    if review_arr.size != n:
        review_arr = np.full(n, LABEL_REVIEW_UNREVIEWED, dtype=np.int8)
    human_arr = (
        np.asarray(human_confidence, dtype=str).ravel()[:n]
        if human_confidence is not None
        else np.full(n, HUMAN_CONFIDENCE_UNSET, dtype="<U8")
    )
    if human_arr.size != n:
        human_arr = np.full(n, HUMAN_CONFIDENCE_UNSET, dtype="<U8")
    skip_ids = {int(item) for item in (skip_label_ids or ())}

    change = labels_arr[1:] != labels_arr[:-1]
    np.logical_or(change, source_arr[1:] != source_arr[:-1], out=change)
    np.logical_or(change, review_arr[1:] != review_arr[:-1], out=change)
    np.logical_or(change, human_arr[1:] != human_arr[:-1], out=change)
    np.logical_or(change, confidence_arr[1:] != confidence_arr[:-1], out=change)
    boundaries = np.flatnonzero(change).astype(np.int64, copy=False) + 1
    starts = np.concatenate((np.asarray([0], dtype=np.int64), boundaries))
    ends = np.concatenate((boundaries, np.asarray([n], dtype=np.int64)))

    segments = []
    for start_value, end_value in zip(starts, ends):
        start = int(start_value)
        end = int(end_value)
        label_id = int(labels_arr[start])
        if label_id not in skip_ids:
            source_id = int(source_arr[start])
            review_id = int(review_arr[start])
            human_level = str(human_arr[start])
            conf = float(confidence_arr[start])
            segment = {
                **_segment_time_payload(start, end, fs, time_origin_utc),
                "label_code": label_codes.get(label_id, str(label_id)),
                "source": _label_source_text(source_id),
                "review_status": _review_status_text(review_id),
            }
            labeler_confidence = _segment_labeler_confidence(
                source_id,
                review_id,
                human_level,
                conf,
            )
            if labeler_confidence is not None:
                segment["labeler_confidence"] = labeler_confidence
            segments.append(segment)
    return segments


def _auto_confidence_for_range(auto_proba_arr, start: int, end: int) -> float | None:
    if auto_proba_arr is None or end <= start:
        return None
    arr = np.asarray(auto_proba_arr, dtype=float)
    if arr.ndim != 2 or arr.shape[0] < end or arr.shape[1] <= 0:
        return None
    chunk = arr[start:end]
    if chunk.size == 0:
        return None
    return float(np.mean(np.max(chunk, axis=1)))


def _classification_segments_from_arrays(
    labels,
    fs: float,
    label_codes: dict[int, str],
    *,
    auto_proba=None,
    skip_label_ids=None,
    time_origin_utc=None,
):
    labels_arr = np.asarray(labels).ravel()
    if not np.issubdtype(labels_arr.dtype, np.integer):
        labels_arr = np.asarray(labels, dtype=int).ravel()
    if label_codes is PROCESS_LABEL_CODES and np.any(
        labels_arr == ENGAGEMENT_MATERIAL_ENTRY_EXIT
    ):
        labels_arr = labels_arr.copy()
        resolve_material_entry_exit_labels(labels_arr)
    n = labels_arr.size
    if n <= 0:
        return []
    skip_ids = {int(item) for item in (skip_label_ids or ())}
    change = labels_arr[1:] != labels_arr[:-1]
    boundaries = np.flatnonzero(change).astype(np.int64, copy=False) + 1
    starts = np.concatenate((np.asarray([0], dtype=np.int64), boundaries))
    ends = np.concatenate((boundaries, np.asarray([n], dtype=np.int64)))
    segments = []
    for start_value, end_value in zip(starts, ends):
        start = int(start_value)
        end = int(end_value)
        label_id = int(labels_arr[start])
        if label_id not in skip_ids:
            segment = {
                **_segment_time_payload(start, end, fs, time_origin_utc),
                "label_code": label_codes.get(label_id, str(label_id)),
                "classification_confidence": _auto_confidence_for_range(auto_proba, start, end),
            }
            segments.append(segment)
    return segments


def export_label_tracks_to_annotation_json(
    filepath,
    machine,
    rpm,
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
    fs,
    output_dir=None,
    labeler_id=None,
    data_dir=None,
    metadata=None,
    auto_proba=None,
    auto_proba_classes=None,
    auto_model_id=None,
    auto_engagement=None,
    auto_stability=None,
    classification_sets=None,
    label_provenance: dict[str, Any] | None = None,
    label_comment: str | None = None,
    file_tags=None,
    allow_overwrite_invalid: bool = False,
) -> str:
    """Export two-track labels as flat process/stability annotation JSON.

    The file is written atomically and the previous version is kept as
    ``<path>.bak``. An existing target that is not a valid annotation for the
    same measurement bytes is never overwritten unless
    ``allow_overwrite_invalid=True`` (used by explicit quarantine/recovery
    flows); this raises :class:`AnnotationOverwriteError` instead.
    """

    export_dir = output_dir or get_default_label_export_dir()
    labeler = normalize_labeler_id(labeler_id) or get_default_labeler_id()
    if labeler is None:
        raise ValueError("A labeler_id is required for annotation export.")

    if not os.path.exists(export_dir):
        os.makedirs(export_dir, exist_ok=True)

    n_samples = max(len(np.asarray(engagement).ravel()), len(np.asarray(stability).ravel()))
    normalized_file_tags = normalize_file_tags(file_tags)
    allow_sparse_segments = file_tags_allow_incomplete_labels(normalized_file_tags)
    tracks = tracks_from_arrays(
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
        n_samples=n_samples,
    )

    measurement_payload, inferred_project_key = _measurement_payload(
        filepath,
        machine,
        rpm,
        float(fs),
        n_samples,
        data_dir=data_dir,
        metadata=metadata,
    )
    meta = metadata if isinstance(metadata, dict) else {}
    project_key = meta.get("project_key") or inferred_project_key
    if not str(project_key or "").strip():
        raise ValueError(
            "Annotation export requires project layout '<data-root>/<project>/<machine>/<measurement>'."
        )
    if not measurement_payload.get("source_checksum_sha256"):
        raise ValueError(f"Could not compute SHA-256 for source measurement: {filepath}")
    full_output_path = os.path.join(
        export_dir,
        build_annotation_json_filename(measurement_payload["source_checksum_sha256"]),
    )
    if not allow_overwrite_invalid:
        expected_checksum = measurement_payload.get("source_checksum_sha256")
        expected_measurement_key = measurement_payload.get("measurement_key")
        for candidate_path in sorted(Path(export_dir).glob("*.json")):
            reference = read_annotation_source_reference(candidate_path)
            if reference is None:
                continue
            if (
                reference.get("measurement_key") == expected_measurement_key
                and reference.get("source_checksum_sha256") != expected_checksum
            ):
                raise AnnotationOverwriteError(
                    str(candidate_path),
                    "Refusing to save labels while another annotation with the same "
                    "measurement path identity refers to different source bytes. "
                    "Quarantine or migrate it first.",
                )
    existing_payload: dict[str, Any] | None = None
    if os.path.exists(full_output_path):
        existing_reference = read_annotation_source_reference(full_output_path)
        expected_checksum = measurement_payload.get("source_checksum_sha256")
        existing_checksum = (existing_reference or {}).get("source_checksum_sha256")
        if not allow_overwrite_invalid and existing_reference is None:
            raise AnnotationOverwriteError(
                full_output_path,
                "Refusing to overwrite an existing file that is not a valid "
                "annotation JSON. Restore or quarantine it first.",
            )
        if (
            not allow_overwrite_invalid
            and existing_checksum
            and expected_checksum
            and existing_checksum != expected_checksum
        ):
            raise AnnotationOverwriteError(
                full_output_path,
                "Refusing to overwrite labels that belong to a different "
                "version of the measurement file. Quarantine or migrate them first.",
            )
        if existing_reference is not None:
            try:
                existing_payload = read_annotation_json_data(full_output_path)
            except (AnnotationParseError, UnsupportedAnnotationSchemaError):
                if not allow_overwrite_invalid:
                    raise
    project_id = str(
        meta.get("project_id")
        or (existing_payload or {}).get("project_id")
        or ""
    ).strip()
    if project_id:
        measurement_payload["project_id"] = project_id
    exported_at = _utc_now_text()
    existing_created_at = _existing_label_set_created_at(full_output_path, labeler)
    created_at = _normalize_utc_datetime_text(existing_created_at) or exported_at
    time_origin_utc = measurement_payload.get("time_origin_utc")

    label_set_payload = {
        "labeler_id": str(labeler),
        "created_at_utc": created_at,
        "updated_at_utc": exported_at,
        "status": str(meta.get("label_status") or "draft"),
        "comment": str(label_comment or ""),
        "file_tags": normalized_file_tags,
        "process_segments": _segments_from_arrays(
            tracks.engagement,
            tracks.engagement_confidence,
            float(fs),
            PROCESS_LABEL_CODES,
            source=tracks.engagement_source,
            review_status=tracks.engagement_review_status,
            human_confidence=tracks.engagement_human_confidence,
            skip_label_ids={ENGAGEMENT_UNKNOWN} if allow_sparse_segments else None,
            time_origin_utc=time_origin_utc,
        ),
        "stability_segments": _segments_from_arrays(
            tracks.stability,
            tracks.stability_confidence,
            float(fs),
            STABILITY_LABEL_CODES,
            source=tracks.stability_source,
            review_status=tracks.stability_review_status,
            human_confidence=tracks.stability_human_confidence,
            skip_label_ids={STABILITY_NA},
            time_origin_utc=time_origin_utc,
        ),
    }
    if isinstance(label_provenance, dict) and label_provenance:
        label_set_payload["label_provenance"] = copy.deepcopy(label_provenance)

    label_sets_by_labeler: dict[str, dict[str, Any]] = {}
    for existing_label_set in (existing_payload or {}).get("label_sets") or []:
        if not isinstance(existing_label_set, dict):
            continue
        existing_labeler = normalize_labeler_id(existing_label_set.get("labeler_id"))
        if existing_labeler is None or existing_labeler == labeler:
            continue
        if existing_labeler in label_sets_by_labeler:
            raise AnnotationOverwriteError(
                full_output_path,
                "The aggregate annotation contains duplicate label sets for "
                f"{existing_labeler!r}; migrate or quarantine it before saving.",
            )
        preserved = copy.deepcopy(existing_label_set)
        preserved["labeler_id"] = existing_labeler
        label_sets_by_labeler[existing_labeler] = preserved
    label_sets_by_labeler[labeler] = label_set_payload

    payload = {
        "schema_version": ANNOTATION_SCHEMA_VERSION,
        "exported_at_utc": exported_at,
        "label_model": ANNOTATION_LABEL_MODEL,
        "project_key": str(project_key),
        "measurement": measurement_payload,
        "label_sets": [
            label_sets_by_labeler[item] for item in sorted(label_sets_by_labeler, key=str.casefold)
        ],
    }
    if project_id:
        payload["project_id"] = project_id

    preserved_classification_sets = (
        copy.deepcopy([item for item in classification_sets if isinstance(item, dict)])
        if isinstance(classification_sets, list)
        else []
    )
    if preserved_classification_sets:
        payload["classification_sets"] = preserved_classification_sets
    else:
        classification_set = _classification_set_payload(
            auto_model_id=auto_model_id,
            auto_engagement=auto_engagement,
            auto_stability=auto_stability,
            auto_proba=auto_proba,
            fs=float(fs),
            exported_at=exported_at,
            time_origin_utc=time_origin_utc,
        )
        if classification_set is not None:
            payload["classification_sets"] = [classification_set]
        elif existing_payload and existing_payload.get("classification_sets"):
            payload["classification_sets"] = copy.deepcopy(existing_payload["classification_sets"])

    atomic_write_json(full_output_path, payload, backup=True)
    return full_output_path


def _classification_set_payload(
    *,
    auto_model_id,
    auto_engagement,
    auto_stability,
    auto_proba,
    fs: float,
    exported_at: str,
    time_origin_utc=None,
) -> dict | None:
    if auto_engagement is None and auto_stability is None:
        return None
    model_key = str(auto_model_id or "auto_prelabel")
    payload = {
        "classification_set_key": f"{_slugify_key(model_key)}__{_run_key_time(exported_at)}",
        "model_key": model_key,
        "created_at_utc": exported_at,
        "status": "prediction",
    }
    if auto_engagement is not None:
        payload["process_segments"] = _classification_segments_from_arrays(
            auto_engagement,
            fs,
            PROCESS_LABEL_CODES,
            auto_proba=auto_proba,
            time_origin_utc=time_origin_utc,
        )
    if auto_stability is not None:
        payload["stability_segments"] = _classification_segments_from_arrays(
            auto_stability,
            fs,
            STABILITY_LABEL_CODES,
            auto_proba=auto_proba,
            skip_label_ids={STABILITY_NA},
            time_origin_utc=time_origin_utc,
        )
    return payload


def _select_label_set(data: dict, labeler_id: str | None) -> dict | None:
    label_sets = data.get("label_sets") or []
    if not isinstance(label_sets, list) or not label_sets:
        return None
    if labeler_id:
        requested_labeler = normalize_labeler_id(labeler_id)
        for label_set in label_sets:
            if not isinstance(label_set, dict):
                continue
            stored_labeler = normalize_labeler_id(
                label_set.get("labeler_id")
            )
            if stored_labeler == requested_labeler:
                return label_set
        return None
    return label_sets[0] if len(label_sets) == 1 and isinstance(label_sets[0], dict) else None


def _fill_track_from_annotation_segments(
    segments,
    labels,
    confidence,
    source,
    review_status,
    human_confidence,
    fs: float,
    code_to_id: dict[str, int],
    default_label_id: int,
):
    if not isinstance(segments, list):
        return
    for segment in segments:
        if not isinstance(segment, dict):
            continue
        start, end = _segment_start_end(segment, len(labels), fs)
        if end <= start:
            continue
        label_id = _label_id_from_segment(segment, code_to_id)
        if label_id == UNLABELED_LABEL_ID:
            label_id = int(default_label_id)
        source_id = _source_id_from_text(segment.get("source"), default=LABEL_SOURCE_MANUAL_OVERRIDE)
        review_id = _review_status_id_from_text(
            segment.get("review_status"),
            source_id,
            has_label=label_id != UNLABELED_LABEL_ID,
        )
        level = normalize_human_confidence_level(segment.get("labeler_confidence"))
        if (
            source_id == LABEL_SOURCE_HEURISTIC_AUTO
            and review_id == LABEL_REVIEW_UNREVIEWED
        ):
            level = HUMAN_CONFIDENCE_UNSET
        conf = _confidence_weight(segment, default=0.0)
        labels[start:end] = int(label_id)
        confidence[start:end] = float(conf)
        source[start:end] = int(source_id)
        if review_status is not None:
            review_status[start:end] = int(review_id)
        if human_confidence is not None:
            human_confidence[start:end] = level


def _fill_auto_confidence_from_classification_segments(
    segments,
    labels,
    confidence,
    source,
    review_status,
    fs: float,
    code_to_id: dict[str, int],
) -> None:
    if not isinstance(segments, list):
        return
    n = min(
        len(labels),
        len(confidence),
        len(source),
        len(review_status),
    )
    for segment in segments:
        if not isinstance(segment, dict):
            continue
        start, end = _segment_start_end(segment, n, fs)
        classification_confidence = _finite_float_or_none(
            segment.get("classification_confidence")
        )
        if end <= start or classification_confidence is None:
            continue
        predicted_label_id = _label_id_from_segment(segment, code_to_id)
        current_labels = np.asarray(labels[start:end], dtype=int)
        current_source = np.asarray(source[start:end], dtype=int)
        current_review = np.asarray(review_status[start:end], dtype=int)
        unchanged_auto = (
            (current_labels == int(predicted_label_id))
            & (current_source == LABEL_SOURCE_HEURISTIC_AUTO)
            & (current_review == LABEL_REVIEW_UNREVIEWED)
        )
        confidence[start:end][unchanged_auto] = float(
            np.clip(classification_confidence, 0.0, 1.0)
        )


def load_label_tracks_from_annotation_data(
    data: dict,
    n_samples,
    fs,
    *,
    labeler_id: str | None = None,
):
    """Convert validated annotation data into internal engagement/stability tracks."""

    label_set = _select_label_set(data, labeler_id)
    if label_set is None:
        return empty_label_tracks(n_samples)

    tracks = empty_label_tracks(n_samples)
    _fill_track_from_annotation_segments(
        label_set.get("process_segments"),
        tracks.engagement,
        tracks.engagement_confidence,
        tracks.engagement_source,
        tracks.engagement_review_status,
        tracks.engagement_human_confidence,
        float(fs),
        PROCESS_CODE_TO_ID,
        default_label_id=-1,
    )
    _fill_track_from_annotation_segments(
        label_set.get("stability_segments"),
        tracks.stability,
        tracks.stability_confidence,
        tracks.stability_source,
        tracks.stability_review_status,
        tracks.stability_human_confidence,
        float(fs),
        STABILITY_CODE_TO_ID,
        default_label_id=STABILITY_NA,
    )
    classification_sets = data.get("classification_sets") or []
    if classification_sets and isinstance(classification_sets[0], dict):
        classification_set = classification_sets[0]
        _fill_auto_confidence_from_classification_segments(
            classification_set.get("process_segments"),
            tracks.engagement,
            tracks.engagement_confidence,
            tracks.engagement_source,
            tracks.engagement_review_status,
            float(fs),
            PROCESS_CODE_TO_ID,
        )
        _fill_auto_confidence_from_classification_segments(
            classification_set.get("stability_segments"),
            tracks.stability,
            tracks.stability_confidence,
            tracks.stability_source,
            tracks.stability_review_status,
            float(fs),
            STABILITY_CODE_TO_ID,
        )
    enforce_track_constraints(tracks)
    return tracks


def load_label_tracks_from_annotation_json(
    json_path,
    n_samples,
    fs,
    *,
    labeler_id: str | None = None,
):
    """Load process/stability annotation JSON into internal two-track arrays.

    Raises :class:`AnnotationParseError` or
    :class:`UnsupportedAnnotationSchemaError` for unusable files instead of
    silently returning ``None``.
    """

    data = read_annotation_exchange_data(json_path)
    return load_label_tracks_from_annotation_data(data, n_samples, fs, labeler_id=labeler_id)


def load_label_comment_from_annotation_json(
    json_path,
    *,
    labeler_id: str | None = None,
) -> str:
    """Load the comment attached to a human label set."""

    try:
        data = read_annotation_exchange_data(json_path)
    except AnnotationFileError:
        return ""
    label_set = _select_label_set(data, labeler_id)
    if label_set is None:
        return ""
    return str(label_set.get("comment") or "")


def load_file_tags_from_annotation_json(
    json_path,
    *,
    labeler_id: str | None = None,
) -> list[str]:
    """Load manual file tags attached to a human label set."""

    try:
        data = read_annotation_exchange_data(json_path)
    except AnnotationFileError:
        return []
    label_set = _select_label_set(data, labeler_id)
    if label_set is None:
        return []
    return normalize_file_tags(label_set.get("file_tags"))


def update_file_tags_in_annotation_json(
    json_path,
    tags,
    *,
    labeler_id: str | None = None,
) -> list[str]:
    """Update manual file tags for one existing annotation label set."""

    try:
        with open(json_path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError) as exc:
        raise ValueError(f"Could not read annotation JSON: {json_path}") from exc
    if not is_annotation_json_data(data):
        raise AnnotationOverwriteError(
            json_path,
            "Database snapshots and other exchange documents are read-only.",
        )
    label_set = _select_label_set(data, labeler_id)
    if label_set is None:
        raise ValueError("No matching label set found in annotation JSON.")
    normalized = normalize_file_tags(tags)
    label_set["file_tags"] = normalized
    label_set["updated_at_utc"] = _utc_now_text()
    atomic_write_json(json_path, data, backup=True)
    return normalized


def load_classification_sets_from_annotation_json(json_path) -> list[dict]:
    """Load stored model proposals without treating them as human labels."""

    try:
        data = read_annotation_exchange_data(json_path)
    except AnnotationFileError:
        return []
    classification_sets = data.get("classification_sets")
    if not isinstance(classification_sets, list):
        return []
    return copy.deepcopy(
        [item for item in classification_sets if isinstance(item, dict)]
    )


def load_flat_labels_from_annotation_json(
    json_path,
    n_samples,
    fs,
    *,
    labeler_id: str | None = None,
):
    """Load the current annotation format into the internal flat label view.

    Batch consumers (training, calibration, reports) use this to iterate over
    many files; an unusable file is logged and reported as ``(None, None)``
    so callers can skip it explicitly instead of aborting the whole run.
    """

    try:
        tracks = load_label_tracks_from_annotation_json(
            json_path, n_samples, fs, labeler_id=labeler_id
        )
    except AnnotationFileError as exc:
        logger.warning("Skipping unusable annotation file: %s", exc)
        return None, None
    return compose_legacy_labels_from_tracks(tracks)


def _iter_annotation_segments_for_stats(
    data: dict,
    labeler_id: str | None = None,
):
    if labeler_id is None:
        # Preserve the historical statistics behaviour for callers that do
        # not request a labeler explicitly.
        label_sets = data.get("label_sets") or []
        label_set = (
            label_sets[0]
            if label_sets and isinstance(label_sets[0], dict)
            else None
        )
    else:
        label_set = _select_label_set(data, labeler_id)
    if label_set is None:
        return
    for track_name, key in (("process", "process_segments"), ("stability", "stability_segments")):
        for segment in label_set.get(key) or []:
            yield track_name, segment


def _metric_specs_from_label_ids(label_ids) -> list[tuple[str, str, int]]:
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


def compute_annotation_label_stats(
    json_path: str,
    label_ids=None,
    *,
    labeler_id: str | None = None,
) -> dict:
    """Summarize saved annotation JSON using legacy and track-aware metric keys."""

    metric_specs = _metric_specs_from_label_ids(label_ids)
    metric_keys = [key for key, _track_name, _label_id in metric_specs]
    stats = {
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
    try:
        data = read_annotation_exchange_data(json_path)
    except AnnotationFileError as exc:
        stats["parse_error"] = str(exc)
        return stats
    stats["exists"] = True
    label_duration = {key: 0.0 for key in metric_keys}
    label_conf_weighted = {key: 0.0 for key in metric_keys}
    metrics_by_track_label: dict[tuple[str, int], list[str]] = {}
    metrics_by_legacy_id: dict[int, list[str]] = {}
    for key, track_name, label_id in metric_specs:
        if track_name == LABEL_METRIC_TRACK_LEGACY:
            metrics_by_legacy_id.setdefault(int(label_id), []).append(key)
        else:
            metrics_by_track_label.setdefault((track_name, int(label_id)), []).append(key)
    requested_tracks = {track_name for _key, track_name, _label_id in metric_specs if track_name != LABEL_METRIC_TRACK_LEGACY}

    track_duration = {"process": 0.0, "stability": 0.0}
    total_duration = 0.0
    conf_weighted = 0.0
    segment_count = 0

    for track_name, segment in _iter_annotation_segments_for_stats(
        data,
        labeler_id=labeler_id,
    ) or []:
        code_to_id = PROCESS_CODE_TO_ID if track_name == "process" else STABILITY_CODE_TO_ID
        label_id = _label_id_from_segment(segment, code_to_id)
        start_time = _finite_float_or_none(segment.get("start_time_s"))
        end_time = _finite_float_or_none(segment.get("end_time_s"))
        if start_time is None or end_time is None:
            continue
        duration = max(0.0, float(end_time - start_time))
        if duration <= 0:
            continue
        conf = _confidence_weight(segment, default=1.0)
        track_metric_keys = metrics_by_track_label.get((track_name, int(label_id)), [])
        legacy_id = LEGACY_METRIC_ID_BY_TRACK_LABEL.get((track_name, int(label_id)))
        legacy_metric_keys = metrics_by_legacy_id.get(int(legacy_id), []) if legacy_id is not None else []
        include_for_track_denominator = track_name in requested_tracks
        if not include_for_track_denominator and not track_metric_keys and not legacy_metric_keys:
            continue
        if include_for_track_denominator:
            track_duration[track_name] = track_duration.get(track_name, 0.0) + duration
            stats["track_segment_count"][track_name] = int(stats["track_segment_count"].get(track_name, 0)) + 1
        total_duration += duration
        conf_weighted += conf * duration
        segment_count += 1
        for metric_key in track_metric_keys:
            label_duration[metric_key] += duration
            label_conf_weighted[metric_key] += conf * duration
        for metric_key in legacy_metric_keys:
            label_duration[metric_key] += duration
            label_conf_weighted[metric_key] += conf * duration

    stats["segments"] = int(segment_count)
    stats["total_duration_s"] = float(total_duration)
    stats["track_total_duration_s"] = {
        track_name: float(duration)
        for track_name, duration in track_duration.items()
    }
    stats["label_duration_s"] = {
        key: float(duration)
        for key, duration in label_duration.items()
    }
    if total_duration > 0:
        stats["avg_confidence"] = float(conf_weighted / total_duration)
        share_pct = {}
        for key, track_name, _label_id in metric_specs:
            denominator = total_duration if track_name == LABEL_METRIC_TRACK_LEGACY else track_duration.get(track_name, 0.0)
            share_pct[key] = float((label_duration[key] / denominator) * 100.0) if denominator > 0 else 0.0
        stats["label_share_pct"] = share_pct
    stats["label_avg_confidence"] = {
        key: (
            float(label_conf_weighted[key] / label_duration[key])
            if label_duration[key] > 0
            else None
        )
        for key in metric_keys
    }
    return stats


def load_label_training_metadata_from_annotation_json(
    json_path,
    n_samples,
    fs,
    labeler_id: str | None = None,
) -> dict:
    """Load training metadata from annotation JSON label sets."""

    n = max(0, int(n_samples))
    metadata = {
        "label_source": np.full(n, LABEL_SOURCE_IMPORTED, dtype=np.int16),
        "review_status": np.full(
            n,
            default_review_status_for_source(LABEL_SOURCE_IMPORTED),
            dtype=np.int8,
        ),
        "human_confidence": np.full(n, "high", dtype="<U8"),
        "auto_confidence": np.zeros(n, dtype=float),
        "auto_model_id": None,
        "label_provenance": {},
    }
    try:
        data = read_annotation_exchange_data(json_path)
    except AnnotationFileError:
        return metadata
    label_set = _select_label_set(data, labeler_id)
    if label_set is None:
        return metadata
    if isinstance(label_set.get("label_provenance"), dict):
        metadata["label_provenance"] = copy.deepcopy(
            label_set["label_provenance"]
        )

    for _track_name, segment in (
        _iter_annotation_segments_for_stats(data, labeler_id) or []
    ):
        start, end = _segment_start_end(segment, n, float(fs))
        if end <= start:
            continue
        source_id = _source_id_from_text(segment.get("source"), default=LABEL_SOURCE_IMPORTED)
        review_id = _review_status_id_from_text(segment.get("review_status"), source_id, has_label=True)
        if (
            source_id == LABEL_SOURCE_HEURISTIC_AUTO
            and review_id == LABEL_REVIEW_UNREVIEWED
        ):
            level = HUMAN_CONFIDENCE_UNSET
        else:
            level = (
                normalize_human_confidence_level(
                    segment.get("labeler_confidence")
                )
                or "high"
            )
        metadata["label_source"][start:end] = int(source_id)
        metadata["review_status"][start:end] = int(review_id)
        metadata["human_confidence"][start:end] = level

    classification_sets = data.get("classification_sets") or []
    if classification_sets and isinstance(classification_sets[0], dict):
        classification_set = classification_sets[0]
        metadata["auto_model_id"] = classification_set.get("model_key") or None
        for segment_key in ("process_segments", "stability_segments"):
            for segment in classification_set.get(segment_key) or []:
                if not isinstance(segment, dict):
                    continue
                start, end = _segment_start_end(segment, n, float(fs))
                confidence = _finite_float_or_none(
                    segment.get("classification_confidence")
                )
                if end <= start or confidence is None:
                    continue
                metadata["auto_confidence"][start:end] = float(
                    np.clip(confidence, 0.0, 1.0)
                )
    return metadata
