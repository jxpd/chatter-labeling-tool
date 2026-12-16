# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Contracts and normalization for portable database/tool JSON exchange.

Native annotations remain the editable workspace format. Database annotation
and label-task files are immutable snapshots; label bundles transfer exactly
one person's labels without measurement metadata or classifications.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
from typing import Any, Iterable, Mapping

from labeling_tool.atomic_io import atomic_write_json
from labeling_tool.runtime_config import normalize_labeler_id


DATABASE_ANNOTATION_FORMAT = "measurement_annotations"
DATABASE_LABEL_TASK_FORMAT = "label_task"
LABEL_BUNDLE_FORMAT = "label_bundle"
DATABASE_SCHEMA_VERSION = 1
SOURCE_CHECKSUM_SCOPE = "source_file_bytes"
NATIVE_SCHEMA_VERSIONS = frozenset({"2026-07-12", "2026-06-09"})
NATIVE_LABEL_MODEL = "process_stability"

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_MANUAL_FILE_TAGS = frozenset(
    {"relevant", "irrelevant", "usable", "unusable", "reference"}
)
_LABEL_SOURCES = frozenset(
    {"unknown", "heuristic_auto", "manual_override", "imported"}
)
_REVIEW_STATUSES = frozenset(
    {"unreviewed", "confirmed", "corrected", "manual"}
)
_LABELER_CONFIDENCES = frozenset({"low", "medium", "high"})
_PROCESS_LABEL_CODES = frozenset(
    {
        "unknown",
        "outside_material",
        "spindle_off",
        "spindle_startup_post",
        "material_entry",
        "material_exit",
        "unknown_cutting",
        "steady_engagement",
        "varying_engagement",
        "cutting_during_turns",
    }
)
_STABILITY_LABEL_CODES = frozenset(
    {"not_applicable", "chatter", "stable", "stability_transition"}
)
_BUNDLE_TOP_LEVEL_KEYS = frozenset(
    {
        "format",
        "schema_version",
        "exported_at_utc",
        "labeler_id",
        "source_checksum_scope",
        "measurements",
    }
)
_BUNDLE_MEASUREMENT_KEYS = frozenset({"filename", "label_set"})
_LABEL_SET_KEYS = frozenset(
    {
        "created_at_utc",
        "updated_at_utc",
        "status",
        "comment",
        "file_tags",
        "label_provenance",
        "process_segments",
        "stability_segments",
    }
)
_SEGMENT_KEYS = frozenset(
    {
        "start_sample",
        "end_sample",
        "start_time_s",
        "end_time_s",
        "label_code",
        "source",
        "review_status",
        "labeler_confidence",
    }
)
_DATABASE_MEASUREMENT_FIELDS = (
    "name",
    "original_filename",
    "machine_name",
    "machine_axis_count",
    "machine_manufacturer",
    "machine_workingspace_size_m2",
    "machine_kinematik_type",
    "machine_power_kw",
    "tool_name",
    "tool_cutter_count",
    "tool_length",
    "tool_diameter",
    "owner_username",
    "cut_type",
    "cut_depth",
    "feed_rate",
    "spindle_rpm",
    "material",
    "nc_code",
    "sample_rate_hz",
    "sample_count",
    "data_layout",
    "conducted_at_utc",
    "created_at_utc",
    "source_size_bytes",
    "file_format",
    "media_type",
)


class DataExchangeValidationError(ValueError):
    """Raised when an exchange document violates its declared contract."""


@dataclass(frozen=True)
class NormalizedDataExchange:
    """Format-neutral view used by label, metadata, comparison, and ML code."""

    source_format: str
    origin: str
    schema_version: int | str
    project_id: str | None
    project_key: str | None
    source_checksum_sha256: str
    source_checksum_scope: str
    filename: str
    measurement_name: str
    sample_count: int | None
    sample_rate_hz: float | None
    measurement: dict[str, Any]
    metadata: dict[str, Any]
    label_sets: dict[str, dict[str, Any]]
    classification_sets: list[dict[str, Any]]
    exported_at_utc: str | None

    @property
    def labeler_ids(self) -> tuple[str, ...]:
        return tuple(self.label_sets)

    def label_set_for(self, labeler_id: str | None) -> dict[str, Any] | None:
        normalized = normalize_labeler_id(labeler_id)
        if normalized is None:
            return None
        value = self.label_sets.get(normalized)
        return copy.deepcopy(value) if value is not None else None

    def as_annotation_data(self) -> dict[str, Any]:
        """Return a native-shaped in-memory document without inventing paths."""

        payload = {
            "schema_version": self.schema_version,
            "exported_at_utc": self.exported_at_utc,
            "label_model": NATIVE_LABEL_MODEL,
            "measurement": copy.deepcopy(self.measurement),
            "label_sets": [
                {"labeler_id": labeler_id, **copy.deepcopy(label_set)}
                for labeler_id, label_set in self.label_sets.items()
            ],
            "classification_sets": copy.deepcopy(self.classification_sets),
        }
        if self.project_id:
            payload["project_id"] = self.project_id
        if self.project_key:
            payload["project_key"] = self.project_key
        return payload


def _fail(path: str, message: str) -> DataExchangeValidationError:
    return DataExchangeValidationError(f"{path}: {message}")


def _object(value: Any, path: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise _fail(path, "must be an object")
    return value


def _array(value: Any, path: str) -> list[Any]:
    if not isinstance(value, list):
        raise _fail(path, "must be an array")
    return value


def _text(value: Any, path: str, *, optional: bool = False) -> str | None:
    if value is None and optional:
        return None
    if not isinstance(value, str) or not value.strip():
        raise _fail(path, "must be a non-empty string")
    return value.strip()


def _number(
    value: Any,
    path: str,
    *,
    optional: bool = False,
    positive: bool = False,
    nonnegative: bool = False,
) -> float | None:
    if value is None and optional:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise _fail(path, "must be a number")
    result = float(value)
    if not math.isfinite(result):
        raise _fail(path, "must be finite")
    if positive and result <= 0:
        raise _fail(path, "must be greater than zero")
    if nonnegative and result < 0:
        raise _fail(path, "must not be negative")
    return result


def _integer(
    value: Any,
    path: str,
    *,
    optional: bool = False,
    positive: bool = False,
    nonnegative: bool = False,
) -> int | None:
    if value is None and optional:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise _fail(path, "must be an integer")
    if positive and value <= 0:
        raise _fail(path, "must be greater than zero")
    if nonnegative and value < 0:
        raise _fail(path, "must not be negative")
    return int(value)


def normalize_sha256(value: Any, *, path: str = "source_checksum_sha256") -> str:
    if not isinstance(value, str) or _SHA256_RE.fullmatch(value) is None:
        raise _fail(path, "must contain 64 lowercase hexadecimal characters")
    return value


def _parse_utc(value: Any, path: str) -> datetime:
    text = _text(value, path)
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError as exc:
        raise _fail(path, "must be an ISO-8601 timestamp") from exc
    if parsed.tzinfo is None:
        raise _fail(path, "must include a timezone")
    return parsed.astimezone(timezone.utc)


def _utc_text(value: Any, path: str) -> str:
    parsed = _parse_utc(value, path)
    return parsed.isoformat().replace("+00:00", "Z")


def _optional_utc_text(value: Any, path: str) -> str | None:
    return None if value is None else _utc_text(value, path)


def _parameter_nominal(value: Any) -> float | None:
    if isinstance(value, dict):
        value = value.get("nominal")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    result = float(value)
    return result if math.isfinite(result) else None


def _sample_rate(value: Any) -> float | None:
    return _parameter_nominal(value)


def _normalize_segment(
    value: Any,
    path: str,
    *,
    forbid_extra: bool,
) -> dict[str, Any]:
    segment = _object(value, path)
    if forbid_extra:
        extras = set(segment).difference(_SEGMENT_KEYS)
        if extras:
            raise _fail(path, f"contains unsupported fields: {sorted(extras)}")
    start = _integer(segment.get("start_sample"), f"{path}.start_sample", nonnegative=True)
    end = _integer(segment.get("end_sample"), f"{path}.end_sample", positive=True)
    if end <= start:
        raise _fail(path, "end_sample must be greater than start_sample")
    label_code = _text(segment.get("label_code"), f"{path}.label_code").lower()
    result: dict[str, Any] = {
        "start_sample": start,
        "end_sample": end,
        "label_code": label_code,
    }
    has_start_time = segment.get("start_time_s") is not None
    has_end_time = segment.get("end_time_s") is not None
    if has_start_time != has_end_time:
        raise _fail(path, "start_time_s and end_time_s must be provided together")
    if has_start_time:
        start_time = _number(
            segment.get("start_time_s"),
            f"{path}.start_time_s",
            nonnegative=True,
        )
        end_time = _number(
            segment.get("end_time_s"),
            f"{path}.end_time_s",
            positive=True,
        )
        if end_time <= start_time:
            raise _fail(path, "end_time_s must be greater than start_time_s")
        result["start_time_s"] = start_time
        result["end_time_s"] = end_time
    for key, allowed in (
        ("source", _LABEL_SOURCES),
        ("review_status", _REVIEW_STATUSES),
        ("labeler_confidence", _LABELER_CONFIDENCES),
    ):
        raw = segment.get(key)
        if raw is None:
            result[key] = None
            continue
        normalized = _text(raw, f"{path}.{key}")
        if not forbid_extra:
            normalized = normalized.lower()
        if normalized not in allowed:
            raise _fail(f"{path}.{key}", f"must be one of {sorted(allowed)}")
        result[key] = normalized
    return result


def _normalize_label_set(
    value: Any,
    path: str,
    *,
    forbid_extra: bool,
) -> dict[str, Any]:
    label_set = _object(value, path)
    if forbid_extra:
        extras = set(label_set).difference(_LABEL_SET_KEYS)
        if extras:
            raise _fail(path, f"contains unsupported fields: {sorted(extras)}")
    created = _utc_text(label_set.get("created_at_utc"), f"{path}.created_at_utc")
    updated = _utc_text(label_set.get("updated_at_utc"), f"{path}.updated_at_utc")
    if _parse_utc(updated, f"{path}.updated_at_utc") < _parse_utc(
        created, f"{path}.created_at_utc"
    ):
        raise _fail(path, "updated_at_utc must not be before created_at_utc")
    status = label_set.get("status", "draft")
    status = _text(status, f"{path}.status")
    if len(status) > 30:
        raise _fail(f"{path}.status", "must not exceed 30 characters")
    comment = label_set.get("comment", "")
    if not isinstance(comment, str):
        raise _fail(f"{path}.comment", "must be a string")
    tags = _array(label_set.get("file_tags", []), f"{path}.file_tags")
    normalized_tags: list[str] = []
    for index, raw_tag in enumerate(tags):
        tag = _text(raw_tag, f"{path}.file_tags[{index}]")
        if not forbid_extra:
            tag = tag.lower()
        if tag not in _MANUAL_FILE_TAGS:
            raise _fail(
                f"{path}.file_tags[{index}]",
                f"must be one of {sorted(_MANUAL_FILE_TAGS)}",
            )
        if tag not in normalized_tags:
            normalized_tags.append(tag)
    if {"relevant", "irrelevant"}.issubset(normalized_tags):
        raise _fail(f"{path}.file_tags", "cannot contain relevant and irrelevant")
    if {"usable", "unusable"}.issubset(normalized_tags):
        raise _fail(f"{path}.file_tags", "cannot contain usable and unusable")
    provenance = label_set.get("label_provenance")
    if provenance is not None and not isinstance(provenance, dict):
        raise _fail(f"{path}.label_provenance", "must be an object or null")

    result: dict[str, Any] = {
        "created_at_utc": created,
        "updated_at_utc": updated,
        "status": status,
        "comment": comment,
        "file_tags": normalized_tags,
        "label_provenance": copy.deepcopy(provenance),
    }
    for track in ("process_segments", "stability_segments"):
        raw_segments = _array(label_set.get(track, []), f"{path}.{track}")
        segments = [
            _normalize_segment(
                raw_segment,
                f"{path}.{track}[{index}]",
                forbid_extra=forbid_extra,
            )
            for index, raw_segment in enumerate(raw_segments)
        ]
        ordered = sorted(segments, key=lambda item: (item["start_sample"], item["end_sample"]))
        if forbid_extra:
            allowed_codes = (
                _PROCESS_LABEL_CODES
                if track == "process_segments"
                else _STABILITY_LABEL_CODES
            )
            unknown_codes = sorted(
                {segment["label_code"] for segment in segments}.difference(allowed_codes)
            )
            if unknown_codes:
                raise _fail(
                    f"{path}.{track}",
                    f"contains unsupported label codes: {unknown_codes}",
                )
        for previous, current in zip(ordered, ordered[1:]):
            if current["start_sample"] < previous["end_sample"]:
                raise _fail(f"{path}.{track}", "segments must not overlap")
        result[track] = segments
    return result


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def label_set_fingerprint(label_set: Mapping[str, Any]) -> str:
    """Return the backend-compatible semantic fingerprint for a label set."""

    payload = _normalize_label_set(
        dict(label_set),
        "label_set",
        forbid_extra=False,
    )
    payload["file_tags"] = sorted(payload["file_tags"])
    for key in ("process_segments", "stability_segments"):
        for segment in payload[key]:
            segment.pop("start_time_s", None)
            segment.pop("end_time_s", None)
        payload[key] = sorted(
            payload[key],
            key=lambda segment: (
                segment["start_sample"],
                segment["end_sample"],
                segment["label_code"],
                _canonical_json(segment),
            ),
        )
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


def detect_data_exchange_format(data: Any) -> str | None:
    """Identify native annotations and the three supported exchange formats."""

    if not isinstance(data, dict):
        return None
    declared = data.get("format")
    if declared in {
        DATABASE_ANNOTATION_FORMAT,
        DATABASE_LABEL_TASK_FORMAT,
        LABEL_BUNDLE_FORMAT,
    }:
        return str(declared)
    if (
        data.get("schema_version") in NATIVE_SCHEMA_VERSIONS
        and data.get("label_model") == NATIVE_LABEL_MODEL
        and isinstance(data.get("measurement"), dict)
        and isinstance(data.get("label_sets"), list)
    ):
        return "native"
    return None


def _validate_database_measurement(value: Any) -> dict[str, Any]:
    measurement = _object(value, "measurement")
    result = {
        key: copy.deepcopy(measurement.get(key))
        for key in _DATABASE_MEASUREMENT_FIELDS
        if key in measurement
    }
    for key in (
        "name",
        "original_filename",
        "machine_name",
        "machine_manufacturer",
        "machine_kinematik_type",
        "tool_name",
        "owner_username",
        "cut_type",
        "material",
        "nc_code",
        "file_format",
        "media_type",
    ):
        if result.get(key) is not None and not isinstance(result[key], str):
            raise _fail(f"measurement.{key}", "must be a string or null")
    for key in ("machine_axis_count", "tool_cutter_count", "sample_count", "source_size_bytes"):
        if result.get(key) is not None:
            result[key] = _integer(result[key], f"measurement.{key}", positive=True)
    for key in (
        "machine_workingspace_size_m2",
        "machine_power_kw",
        "tool_length",
        "tool_diameter",
    ):
        if result.get(key) is not None:
            result[key] = _number(result[key], f"measurement.{key}", nonnegative=True)
    result["sample_rate_hz"] = _number(
        measurement.get("sample_rate_hz"),
        "measurement.sample_rate_hz",
        positive=True,
    )
    for key in ("cut_depth", "feed_rate", "spindle_rpm", "data_layout"):
        if result.get(key) is not None and not isinstance(result[key], dict):
            raise _fail(f"measurement.{key}", "must be an object or null")
    layout = result.get("data_layout")
    if layout is not None:
        columns = _array(layout.get("columns"), "measurement.data_layout.columns")
        if any(not isinstance(column, str) or not column for column in columns):
            raise _fail("measurement.data_layout.columns", "must contain strings")
    for key in ("conducted_at_utc", "created_at_utc"):
        if result.get(key) is not None:
            result[key] = _optional_utc_text(result[key], f"measurement.{key}")
    return result


def _normalize_classification_sets(value: Any) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for set_index, raw_set in enumerate(_array(value, "classification_sets")):
        path = f"classification_sets[{set_index}]"
        item = _object(raw_set, path)
        normalized: dict[str, Any] = {}
        for key in ("classification_set_key", "model_key", "status"):
            normalized[key] = _text(item.get(key), f"{path}.{key}")
        normalized["created_at_utc"] = _optional_utc_text(
            item.get("created_at_utc"), f"{path}.created_at_utc"
        )
        for track in ("process_segments", "stability_segments"):
            segments: list[dict[str, Any]] = []
            for segment_index, raw_segment in enumerate(
                _array(item.get(track, []), f"{path}.{track}")
            ):
                segment_path = f"{path}.{track}[{segment_index}]"
                segment = _object(raw_segment, segment_path)
                start = _integer(
                    segment.get("start_sample"),
                    f"{segment_path}.start_sample",
                    nonnegative=True,
                )
                end = _integer(
                    segment.get("end_sample"),
                    f"{segment_path}.end_sample",
                    positive=True,
                )
                if end <= start:
                    raise _fail(segment_path, "end_sample must be greater than start_sample")
                confidence = _number(
                    segment.get("classification_confidence"),
                    f"{segment_path}.classification_confidence",
                    nonnegative=True,
                )
                if confidence > 1:
                    raise _fail(
                        f"{segment_path}.classification_confidence",
                        "must not exceed one",
                    )
                segments.append(
                    {
                        "start_sample": start,
                        "end_sample": end,
                        "label_code": _text(
                            segment.get("label_code"),
                            f"{segment_path}.label_code",
                        ).lower(),
                        "source": segment.get("source"),
                        "classification_confidence": confidence,
                    }
                )
            normalized[track] = segments
        result.append(normalized)
    return result


def _tool_metadata(measurement: Mapping[str, Any]) -> dict[str, Any]:
    sample_rate = _sample_rate(measurement.get("sample_rate_hz"))
    sample_rate_payload = measurement.get("sample_rate_hz")
    sample_rate_source = (
        sample_rate_payload.get("source")
        if isinstance(sample_rate_payload, dict)
        else "Database snapshot"
    )
    spindle_rpm = measurement.get("spindle_rpm")
    rpm = _parameter_nominal(spindle_rpm)
    rpm_source = (
        spindle_rpm.get("source")
        if isinstance(spindle_rpm, dict)
        else "Database snapshot"
    )
    cut_depth = measurement.get("cut_depth")
    if cut_depth is None:
        cut_depth = measurement.get("cut_depth_mm")
    feed_rate = measurement.get("feed_rate")
    if feed_rate is None:
        feed_rate = measurement.get("feed_rate_mm_min")
    metadata = {
        "name": measurement.get("name"),
        "original_filename": measurement.get("original_filename"),
        "machine": measurement.get("machine_name"),
        "machine_name": measurement.get("machine_name"),
        "machine_axis_count": measurement.get("machine_axis_count"),
        "machine_manufacturer": measurement.get("machine_manufacturer"),
        "machine_workingspace_size_m2": measurement.get("machine_workingspace_size_m2"),
        "machine_kinematik_type": measurement.get("machine_kinematik_type"),
        "machine_power_kw": measurement.get("machine_power_kw"),
        "tool_name": measurement.get("tool_name"),
        "tool_cutter_count": measurement.get("tool_cutter_count"),
        "tool_length": measurement.get("tool_length"),
        "tool_diameter": measurement.get("tool_diameter"),
        "owner_username": measurement.get("owner_username"),
        "conducted_at_utc": measurement.get("conducted_at_utc"),
        "sample_count": measurement.get("sample_count"),
        "source_size_bytes": measurement.get("source_size_bytes"),
        "file_format": measurement.get("file_format"),
        "media_type": measurement.get("media_type"),
        "sample_rate": sample_rate,
        "sample_rate_source": sample_rate_source if sample_rate is not None else None,
        "rpm": rpm,
        "rpm_source": rpm_source if rpm is not None else None,
        "num_teeth": measurement.get("tool_cutter_count"),
        "teeth_source": (
            "Database snapshot" if measurement.get("tool_cutter_count") is not None else None
        ),
        "ap": _parameter_nominal(cut_depth),
        "feed_rate_mm_min": _parameter_nominal(feed_rate),
        "cut_type": measurement.get("cut_type"),
        "material": measurement.get("material"),
        "nc_code": measurement.get("nc_code"),
        "data_layout_columns": copy.deepcopy(
            (measurement.get("data_layout") or {}).get("columns")
            if isinstance(measurement.get("data_layout"), dict)
            else None
        ),
        "data_layout": copy.deepcopy(measurement.get("data_layout")),
    }
    for source, prefix in ((cut_depth, "ap"), (feed_rate, "feed_rate")):
        if not isinstance(source, dict):
            continue
        mapping = {
            "min": f"{prefix}_min" + ("_mm_min" if prefix == "feed_rate" else ""),
            "max": f"{prefix}_max" + ("_mm_min" if prefix == "feed_rate" else ""),
            "varying": f"{prefix}_varying",
            "source": f"{prefix}_source",
        }
        for source_key, target_key in mapping.items():
            if source_key in source:
                metadata[target_key] = copy.deepcopy(source[source_key])
    if isinstance(spindle_rpm, dict):
        for source_key, target_key in (
            ("min", "rpm_min"),
            ("max", "rpm_max"),
            ("varying", "rpm_varying"),
            ("source", "rpm_source"),
        ):
            if source_key in spindle_rpm:
                metadata[target_key] = copy.deepcopy(spindle_rpm[source_key])
    return {key: value for key, value in metadata.items() if value is not None}


def _normalize_database_snapshot(data: dict[str, Any]) -> NormalizedDataExchange:
    source_format = str(data.get("format"))
    if data.get("schema_version") != DATABASE_SCHEMA_VERSION:
        raise _fail("schema_version", "only version 1 is supported")
    reference = _object(data.get("measurement_ref"), "measurement_ref")
    checksum = normalize_sha256(
        reference.get("source_checksum_sha256"),
        path="measurement_ref.source_checksum_sha256",
    )
    if reference.get("source_checksum_scope") != SOURCE_CHECKSUM_SCOPE:
        raise _fail(
            "measurement_ref.source_checksum_scope",
            f"must equal {SOURCE_CHECKSUM_SCOPE!r}",
        )
    measurement = _validate_database_measurement(data.get("measurement"))
    filename = str(
        measurement.get("original_filename") or measurement.get("name") or ""
    ).strip()
    if not filename:
        raise _fail("measurement.original_filename", "a filename or measurement name is required")

    label_sets: dict[str, dict[str, Any]] = {}
    for index, raw_label_set in enumerate(_array(data.get("label_sets", []), "label_sets")):
        item = _object(raw_label_set, f"label_sets[{index}]")
        labeler = normalize_labeler_id(item.get("labeler_id"))
        if labeler is None:
            raise _fail(f"label_sets[{index}].labeler_id", "must not be empty")
        normalized = _normalize_label_set(
            item,
            f"label_sets[{index}]",
            forbid_extra=False,
        )
        previous = label_sets.get(labeler)
        if previous is not None and label_set_fingerprint(previous) != label_set_fingerprint(normalized):
            raise _fail("label_sets", f"contains conflicting sets for labeler {labeler!r}")
        label_sets[labeler] = normalized

    classification_sets = (
        _normalize_classification_sets(data.get("classification_sets", []))
        if source_format == DATABASE_ANNOTATION_FORMAT
        else []
    )
    normalized_measurement = {
        **copy.deepcopy(measurement),
        "source_checksum_sha256": checksum,
        "source_checksum_scope": SOURCE_CHECKSUM_SCOPE,
    }
    return NormalizedDataExchange(
        source_format=source_format,
        origin="database_snapshot",
        schema_version=DATABASE_SCHEMA_VERSION,
        project_id=None,
        project_key=None,
        source_checksum_sha256=checksum,
        source_checksum_scope=SOURCE_CHECKSUM_SCOPE,
        filename=Path(filename).name,
        measurement_name=str(measurement.get("name") or Path(filename).stem),
        sample_count=measurement.get("sample_count"),
        sample_rate_hz=float(measurement["sample_rate_hz"]),
        measurement=normalized_measurement,
        metadata=_tool_metadata(measurement),
        label_sets=label_sets,
        classification_sets=classification_sets,
        exported_at_utc=_optional_utc_text(data.get("exported_at_utc"), "exported_at_utc"),
    )


def _normalize_native(data: dict[str, Any]) -> NormalizedDataExchange:
    # Keep native schema validation authoritative and local to annotation_json.
    from labeling_tool.io.annotation_json import is_annotation_json_data

    if not is_annotation_json_data(data):
        raise _fail("document", "is not a supported native annotation")
    raw_measurement = _object(data.get("measurement"), "measurement")
    checksum = normalize_sha256(raw_measurement.get("source_checksum_sha256"))
    if raw_measurement.get("source_checksum_scope") != SOURCE_CHECKSUM_SCOPE:
        raise _fail("measurement.source_checksum_scope", "has an unsupported checksum scope")
    measurement = {
        key: copy.deepcopy(value)
        for key, value in raw_measurement.items()
        if key not in {
            "measurement_uuid",
            "measurement_id",
            "machine_id",
            "tool_id",
            "owner_id",
            "storage_key",
            "content_sha256",
        }
    }
    label_sets: dict[str, dict[str, Any]] = {}
    for index, raw_label_set in enumerate(data.get("label_sets") or []):
        labeler = normalize_labeler_id(raw_label_set.get("labeler_id"))
        if labeler is None:
            raise _fail(f"label_sets[{index}].labeler_id", "must not be empty")
        # Early native annotations allowed the timestamps to be omitted.  Keep
        # those files readable while giving fingerprinting a stable canonical
        # representation; database snapshots and bundles remain strict.
        native_label_set = copy.deepcopy(raw_label_set)
        created = native_label_set.get("created_at_utc") or "1970-01-01T00:00:00Z"
        native_label_set.setdefault("created_at_utc", created)
        native_label_set.setdefault("updated_at_utc", created)
        label_sets[labeler] = _normalize_label_set(
            native_label_set,
            f"label_sets[{index}]",
            forbid_extra=False,
        )
    filename = Path(str(measurement.get("relative_source_path") or measurement.get("name"))).name
    sample_count = measurement.get("sample_count")
    if sample_count is not None:
        sample_count = _integer(sample_count, "measurement.sample_count", positive=True)
    rate = _sample_rate(measurement.get("sample_rate_hz"))
    metadata = _tool_metadata(measurement)
    return NormalizedDataExchange(
        source_format="native",
        origin="native",
        schema_version=str(data["schema_version"]),
        project_id=str(data.get("project_id") or "").strip() or None,
        project_key=str(data.get("project_key") or "").strip() or None,
        source_checksum_sha256=checksum,
        source_checksum_scope=SOURCE_CHECKSUM_SCOPE,
        filename=filename,
        measurement_name=str(measurement.get("name") or Path(filename).stem),
        sample_count=sample_count,
        sample_rate_hz=rate,
        measurement=measurement,
        metadata=metadata,
        label_sets=label_sets,
        classification_sets=copy.deepcopy(data.get("classification_sets") or []),
        exported_at_utc=_optional_utc_text(data.get("exported_at_utc"), "exported_at_utc"),
    )


def normalize_data_exchange_data(data: Any) -> NormalizedDataExchange:
    """Validate and normalize a native annotation or database snapshot."""

    payload = _object(data, "document")
    source_format = detect_data_exchange_format(payload)
    if source_format == "native":
        return _normalize_native(payload)
    if source_format in {DATABASE_ANNOTATION_FORMAT, DATABASE_LABEL_TASK_FORMAT}:
        return _normalize_database_snapshot(payload)
    if source_format == LABEL_BUNDLE_FORMAT:
        raise _fail("format", "label bundles are not single-measurement snapshots")
    raise _fail(
        "format",
        "is unsupported; expected native annotation, "
        f"{DATABASE_ANNOTATION_FORMAT}, or {DATABASE_LABEL_TASK_FORMAT}",
    )


def read_data_exchange_json(path: str | os.PathLike) -> NormalizedDataExchange:
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
    except OSError as exc:
        raise DataExchangeValidationError(f"{path}: file is unreadable: {exc}") from exc
    except ValueError as exc:
        raise DataExchangeValidationError(f"{path}: file is not valid JSON: {exc}") from exc
    return normalize_data_exchange_data(data)


def read_exchange_source_reference(path: str | os.PathLike) -> dict[str, Any] | None:
    try:
        document = read_data_exchange_json(path)
    except (DataExchangeValidationError, OSError, ValueError):
        return None
    return {
        "source_checksum_sha256": document.source_checksum_sha256,
        "source_checksum_scope": document.source_checksum_scope,
        "source_size_bytes": document.measurement.get("source_size_bytes"),
        "measurement_key": str(document.measurement.get("measurement_key") or ""),
        "labeler_ids": document.labeler_ids,
        "origin": document.origin,
        "format": document.source_format,
        "has_labels": bool(document.label_sets),
    }


def validate_label_bundle(data: Any) -> dict[str, Any]:
    """Validate a version-1 bundle and return its canonical normalized data."""

    payload = _object(data, "bundle")
    extras = set(payload).difference(_BUNDLE_TOP_LEVEL_KEYS)
    if extras:
        raise _fail("bundle", f"contains unsupported fields: {sorted(extras)}")
    if payload.get("format") != LABEL_BUNDLE_FORMAT:
        raise _fail("format", f"must equal {LABEL_BUNDLE_FORMAT!r}")
    if payload.get("schema_version") != DATABASE_SCHEMA_VERSION:
        raise _fail("schema_version", "only version 1 is supported")
    exported_at = _utc_text(payload.get("exported_at_utc"), "exported_at_utc")
    labeler = normalize_labeler_id(payload.get("labeler_id"))
    if labeler is None:
        raise _fail("labeler_id", "must not be empty")
    if len(labeler) > 50:
        raise _fail("labeler_id", "must not exceed 50 characters")
    if payload.get("source_checksum_scope") != SOURCE_CHECKSUM_SCOPE:
        raise _fail("source_checksum_scope", f"must equal {SOURCE_CHECKSUM_SCOPE!r}")
    measurements = _object(payload.get("measurements"), "measurements")
    if not measurements:
        raise _fail("measurements", "must not be empty")
    normalized_measurements: dict[str, dict[str, Any]] = {}
    for checksum, raw_entry in measurements.items():
        normalized_checksum = normalize_sha256(checksum, path=f"measurements.{checksum}")
        path = f"measurements.{checksum}"
        entry = _object(raw_entry, path)
        extras = set(entry).difference(_BUNDLE_MEASUREMENT_KEYS)
        if extras:
            raise _fail(path, f"contains unsupported fields: {sorted(extras)}")
        filename = _text(entry.get("filename"), f"{path}.filename")
        if "/" in filename or "\\" in filename:
            raise _fail(f"{path}.filename", "must not contain a path")
        if len(filename) > 255:
            raise _fail(f"{path}.filename", "must not exceed 255 characters")
        normalized_measurements[normalized_checksum] = {
            "filename": filename,
            "label_set": _normalize_label_set(
                entry.get("label_set"),
                f"{path}.label_set",
                forbid_extra=True,
            ),
        }
    return {
        "format": LABEL_BUNDLE_FORMAT,
        "schema_version": DATABASE_SCHEMA_VERSION,
        "exported_at_utc": exported_at,
        "labeler_id": labeler,
        "source_checksum_scope": SOURCE_CHECKSUM_SCOPE,
        "measurements": normalized_measurements,
    }


def read_label_bundle(path: str | os.PathLike) -> dict[str, Any]:
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
    except OSError as exc:
        raise DataExchangeValidationError(f"{path}: file is unreadable: {exc}") from exc
    except ValueError as exc:
        raise DataExchangeValidationError(f"{path}: file is not valid JSON: {exc}") from exc
    return validate_label_bundle(data)


def _bundle_label_set(label_set: Mapping[str, Any]) -> dict[str, Any]:
    projected = {
        key: copy.deepcopy(label_set.get(key))
        for key in _LABEL_SET_KEYS
        if key in label_set
    }
    for track in ("process_segments", "stability_segments"):
        projected[track] = [
            {
                key: copy.deepcopy(segment.get(key))
                for key in _SEGMENT_KEYS
                if key in segment
            }
            for segment in label_set.get(track, [])
            if isinstance(segment, dict)
        ]
    return _normalize_label_set(projected, "label_set", forbid_extra=True)


def build_label_bundle(
    labeler_id: str,
    measurements: Mapping[str, Mapping[str, Any]] | Iterable[tuple[str, str, Mapping[str, Any]]],
    *,
    exported_at_utc: str | None = None,
) -> dict[str, Any]:
    """Build a portable bundle from the selected label sets."""

    labeler = normalize_labeler_id(labeler_id)
    if labeler is None:
        raise _fail("labeler_id", "must not be empty")
    if len(labeler) > 50:
        raise _fail("labeler_id", "must not exceed 50 characters")
    if exported_at_utc is None:
        exported_at_utc = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    entries: dict[str, dict[str, Any]] = {}
    if isinstance(measurements, Mapping):
        iterable = (
            (checksum, str(value.get("filename") or ""), value.get("label_set"))
            for checksum, value in measurements.items()
        )
    else:
        iterable = measurements
    for checksum, filename, label_set in iterable:
        normalized_checksum = normalize_sha256(checksum)
        if normalized_checksum in entries:
            raise _fail("measurements", f"contains duplicate checksum {normalized_checksum}")
        entries[normalized_checksum] = {
            "filename": Path(_text(filename, "filename")).name,
            "label_set": _bundle_label_set(_object(label_set, "label_set")),
        }
    return validate_label_bundle(
        {
            "format": LABEL_BUNDLE_FORMAT,
            "schema_version": DATABASE_SCHEMA_VERSION,
            "exported_at_utc": exported_at_utc,
            "labeler_id": labeler,
            "source_checksum_scope": SOURCE_CHECKSUM_SCOPE,
            "measurements": entries,
        }
    )


def default_label_bundle_filename(labeler_id: str, *, now: datetime | None = None) -> str:
    labeler = normalize_labeler_id(labeler_id)
    if labeler is None:
        raise _fail("labeler_id", "must not be empty")
    timestamp = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    return f"{LABEL_BUNDLE_FORMAT}__{labeler}__{timestamp:%Y%m%dT%H%M%SZ}.json"


def write_label_bundle(
    path: str | os.PathLike,
    bundle: Mapping[str, Any],
    *,
    overwrite: bool = False,
) -> str:
    target = os.path.abspath(os.fspath(path))
    if os.path.exists(target) and not overwrite:
        raise FileExistsError(target)
    normalized = validate_label_bundle(dict(bundle))
    atomic_write_json(target, normalized, backup=bool(overwrite))
    return target


__all__ = [
    "DATABASE_ANNOTATION_FORMAT",
    "DATABASE_LABEL_TASK_FORMAT",
    "DATABASE_SCHEMA_VERSION",
    "DataExchangeValidationError",
    "LABEL_BUNDLE_FORMAT",
    "NormalizedDataExchange",
    "SOURCE_CHECKSUM_SCOPE",
    "build_label_bundle",
    "default_label_bundle_filename",
    "detect_data_exchange_format",
    "label_set_fingerprint",
    "normalize_data_exchange_data",
    "normalize_sha256",
    "read_data_exchange_json",
    "read_exchange_source_reference",
    "read_label_bundle",
    "validate_label_bundle",
    "write_label_bundle",
]
