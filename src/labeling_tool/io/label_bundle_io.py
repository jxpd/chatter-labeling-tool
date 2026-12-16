# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Transactional label-bundle export and import for local tool projects."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from datetime import datetime, timezone
import glob
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Iterable, Mapping

from labeling_tool.atomic_io import (
    atomic_write_bytes,
    backup_path_for,
)
from labeling_tool.core.data_utils import parse_metadata_from_filename
from labeling_tool.io.annotation_json import is_annotation_json_data
from labeling_tool.io.data_exchange_json import (
    DataExchangeValidationError,
    NormalizedDataExchange,
    build_label_bundle,
    label_set_fingerprint,
    read_data_exchange_json,
    read_exchange_source_reference,
    validate_label_bundle,
)
from labeling_tool.io.label_io import (
    build_label_json_path,
    find_label_json_paths_for_measurement,
    get_label_export_dir,
)
from labeling_tool.io.annotation_json import compute_file_sha256
from labeling_tool.runtime_config import (
    build_measurement_identity,
    normalize_labeler_id,
)


@dataclass(frozen=True)
class BundleExportRow:
    file_path: str
    filename: str
    source_checksum_sha256: str | None
    label_status: str
    process_segment_count: int
    stability_segment_count: int
    export_status: str
    label_source_path: str | None = None
    fingerprint: str | None = None

    @property
    def exportable(self) -> bool:
        return self.export_status == "ready"


@dataclass(frozen=True)
class BundleExportPreflight:
    labeler_id: str
    rows: tuple[BundleExportRow, ...]
    duplicate_hashes: dict[str, tuple[str, ...]]
    _label_sets: dict[str, dict[str, Any]] = field(repr=False)

    @property
    def exportable_count(self) -> int:
        return sum(row.exportable for row in self.rows)

    @property
    def skipped_count(self) -> int:
        return len(self.rows) - self.exportable_count


@dataclass(frozen=True)
class BundleImportAction:
    checksum: str
    bundle_filename: str
    action: str
    target_file_path: str | None = None
    target_annotation_path: str | None = None
    message: str = ""


@dataclass
class BundleImportPlan:
    labeler_id: str
    actions: list[BundleImportAction] = field(default_factory=list)
    payloads: dict[str, dict[str, Any]] = field(default_factory=dict, repr=False)
    valid: bool = True

    @property
    def summary(self) -> dict[str, int]:
        keys = ("inserted", "replaced", "discarded", "noop", "missing", "error")
        summary = {key: 0 for key in keys}
        mapping = {
            "insert": "inserted",
            "replace": "replaced",
            "discard": "discarded",
            "conflict": "error",
            "duplicate_target": "error",
        }
        for action in self.actions:
            key = mapping.get(action.action, action.action)
            if key in summary:
                summary[key] += 1
        return summary


def _machine_name(file_path: str) -> str:
    parsed = parse_metadata_from_filename(file_path)
    return str(parsed.get("machine") or Path(file_path).parent.name or "Unknown")


def _matching_documents(
    file_path: str,
    machine_name: str,
    *,
    output_dir: str | None,
    data_dir: str | None,
) -> list[tuple[str, NormalizedDataExchange]]:
    result: list[tuple[str, NormalizedDataExchange]] = []
    for path in find_label_json_paths_for_measurement(
        file_path,
        machine_name,
        output_dir=output_dir,
        data_dir=data_dir,
    ):
        try:
            document = read_data_exchange_json(path)
        except DataExchangeValidationError:
            continue
        result.append((path, document))
    return result


def preflight_label_bundle_export(
    file_paths: Iterable[str],
    *,
    labeler_id: str,
    output_dir: str | None = None,
    data_dir: str | None = None,
) -> BundleExportPreflight:
    """Hash selected files and classify their active-person label sets."""

    normalized_labeler = normalize_labeler_id(labeler_id)
    if normalized_labeler is None:
        raise DataExchangeValidationError("labeler_id must not be empty")
    rows: list[BundleExportRow] = []
    label_sets: dict[str, dict[str, Any]] = {}
    paths_by_hash: dict[str, list[str]] = {}
    for raw_path in file_paths:
        file_path = os.path.abspath(os.fspath(raw_path))
        checksum = compute_file_sha256(file_path)
        if checksum is None:
            rows.append(
                BundleExportRow(
                    file_path=file_path,
                    filename=os.path.basename(file_path),
                    source_checksum_sha256=None,
                    label_status="unavailable",
                    process_segment_count=0,
                    stability_segment_count=0,
                    export_status="hash_error",
                )
            )
            continue
        paths_by_hash.setdefault(checksum, []).append(file_path)
        candidates: list[tuple[str, NormalizedDataExchange, dict[str, Any], str]] = []
        for source_path, document in _matching_documents(
            file_path,
            _machine_name(file_path),
            output_dir=output_dir,
            data_dir=data_dir,
        ):
            label_set = document.label_set_for(normalized_labeler)
            if label_set is None:
                continue
            candidates.append(
                (
                    source_path,
                    document,
                    label_set,
                    label_set_fingerprint(label_set),
                )
            )
        fingerprints = {candidate[3] for candidate in candidates}
        if len(fingerprints) > 1:
            rows.append(
                BundleExportRow(
                    file_path=file_path,
                    filename=os.path.basename(file_path),
                    source_checksum_sha256=checksum,
                    label_status="conflict",
                    process_segment_count=0,
                    stability_segment_count=0,
                    export_status="annotation_conflict",
                )
            )
            continue
        if not candidates:
            rows.append(
                BundleExportRow(
                    file_path=file_path,
                    filename=os.path.basename(file_path),
                    source_checksum_sha256=checksum,
                    label_status="missing",
                    process_segment_count=0,
                    stability_segment_count=0,
                    export_status="no_label_set",
                )
            )
            continue
        candidates.sort(
            key=lambda item: (
                0 if item[1].origin == "native" else 1,
                item[0].lower(),
            )
        )
        source_path, _document, label_set, fingerprint = candidates[0]
        label_sets[file_path] = label_set
        rows.append(
            BundleExportRow(
                file_path=file_path,
                filename=os.path.basename(file_path),
                source_checksum_sha256=checksum,
                label_status=str(label_set.get("status") or "draft"),
                process_segment_count=len(label_set.get("process_segments") or []),
                stability_segment_count=len(label_set.get("stability_segments") or []),
                export_status="ready",
                label_source_path=source_path,
                fingerprint=fingerprint,
            )
        )
    duplicate_hashes = {
        checksum: tuple(paths)
        for checksum, paths in paths_by_hash.items()
        if len(paths) > 1
    }
    return BundleExportPreflight(
        labeler_id=normalized_labeler,
        rows=tuple(rows),
        duplicate_hashes=duplicate_hashes,
        _label_sets=label_sets,
    )


def build_bundle_from_preflight(
    preflight: BundleExportPreflight,
    *,
    selected_file_by_hash: Mapping[str, str] | None = None,
    confirm_skip_unexportable: bool = False,
    exported_at_utc: str | None = None,
) -> dict[str, Any]:
    """Create one bundle after explicit skip and duplicate-source decisions."""

    unexportable = [row for row in preflight.rows if not row.exportable]
    if unexportable and not confirm_skip_unexportable:
        raise DataExchangeValidationError(
            "Some selected files have no exportable label set; explicit skip confirmation is required."
        )
    choices = {
        checksum: os.path.abspath(path)
        for checksum, path in dict(selected_file_by_hash or {}).items()
    }
    for checksum, paths in preflight.duplicate_hashes.items():
        selected = choices.get(checksum)
        if selected not in {os.path.abspath(path) for path in paths}:
            raise DataExchangeValidationError(
                f"Exactly one selected file is required for duplicate SHA-256 {checksum}."
            )
    entries: list[tuple[str, str, Mapping[str, Any]]] = []
    seen_hashes: set[str] = set()
    for row in preflight.rows:
        if not row.exportable or row.source_checksum_sha256 is None:
            continue
        checksum = row.source_checksum_sha256
        if checksum in preflight.duplicate_hashes:
            if os.path.abspath(row.file_path) != choices[checksum]:
                continue
        if checksum in seen_hashes:
            continue
        seen_hashes.add(checksum)
        entries.append(
            (
                checksum,
                row.filename,
                preflight._label_sets[row.file_path],
            )
        )
    if not entries:
        raise DataExchangeValidationError("No exportable measurements remain.")
    return build_label_bundle(
        preflight.labeler_id,
        entries,
        exported_at_utc=exported_at_utc,
    )


def _scan_project_hashes(file_paths: Iterable[str]) -> dict[str, list[str]]:
    result: dict[str, list[str]] = {}
    for raw_path in file_paths:
        path = os.path.abspath(os.fspath(raw_path))
        checksum = compute_file_sha256(path)
        if checksum is not None:
            result.setdefault(checksum, []).append(path)
    return result


def _annotation_index(output_dir: str | None) -> dict[str, list[tuple[str, NormalizedDataExchange]]]:
    root = get_label_export_dir(output_dir)
    result: dict[str, list[tuple[str, NormalizedDataExchange]]] = {}
    if not os.path.isdir(root):
        return result
    for path in sorted(glob.glob(os.path.join(root, "*.json"))):
        reference = read_exchange_source_reference(path)
        checksum = (reference or {}).get("source_checksum_sha256")
        if not checksum:
            continue
        try:
            document = read_data_exchange_json(path)
        except DataExchangeValidationError:
            continue
        result.setdefault(checksum, []).append((path, document))
    return result


def _native_payload_for_import(
    *,
    file_path: str,
    data_dir: str | None,
    machine_name: str,
    checksum: str,
    labeler_id: str,
    label_set: Mapping[str, Any],
    existing_documents: list[tuple[str, NormalizedDataExchange]],
) -> dict[str, Any]:
    identity = build_measurement_identity(file_path, machine_name, data_dir=data_dir)
    normalized_labeler = normalize_labeler_id(labeler_id)
    if normalized_labeler is None:
        raise DataExchangeValidationError("Imported labeler_id must not be empty.")
    base: NormalizedDataExchange | None = None
    native_bases = [item for item in existing_documents if item[1].origin == "native"]
    database_bases = [
        item for item in existing_documents if item[1].origin == "database_snapshot"
    ]
    if native_bases:
        base = sorted(native_bases, key=lambda item: item[0].lower())[0][1]
    elif database_bases:
        base = sorted(database_bases, key=lambda item: item[0].lower())[0][1]
    measurement = copy.deepcopy(base.measurement if base is not None else {})
    measurement.update(
        {
            "measurement_key": identity["measurement_key"],
            "name": str(measurement.get("name") or Path(file_path).stem),
            "relative_source_path": identity["relative_path"],
            "source_checksum_sha256": checksum,
            "source_checksum_scope": "source_file_bytes",
            "source_size_bytes": os.path.getsize(file_path),
            "machine_name": str(measurement.get("machine_name") or machine_name),
        }
    )
    for forbidden in (
        "measurement_uuid",
        "measurement_id",
        "machine_id",
        "tool_id",
        "owner_id",
        "storage_key",
        "content_sha256",
    ):
        measurement.pop(forbidden, None)

    label_sets_by_labeler: dict[str, tuple[str, dict[str, Any]]] = {}
    for _path, document in sorted(native_bases, key=lambda item: item[0].lower()):
        for existing_labeler, existing_label_set in document.label_sets.items():
            normalized_existing = normalize_labeler_id(existing_labeler)
            if normalized_existing is None or normalized_existing == normalized_labeler:
                continue
            fingerprint = label_set_fingerprint(existing_label_set)
            previous = label_sets_by_labeler.get(normalized_existing)
            if previous is not None and previous[0] != fingerprint:
                raise DataExchangeValidationError(
                    "Local native annotations contain divergent label sets for "
                    f"{normalized_existing!r}; consolidate them before importing a bundle."
                )
            label_sets_by_labeler.setdefault(
                normalized_existing,
                (fingerprint, copy.deepcopy(existing_label_set)),
            )
    incoming_label_set = copy.deepcopy(dict(label_set))
    label_sets_by_labeler[normalized_labeler] = (
        label_set_fingerprint(incoming_label_set),
        incoming_label_set,
    )
    payload = {
        "schema_version": "2026-07-12",
        "exported_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "label_model": "process_stability",
        "project_key": identity["project_key"],
        "measurement": measurement,
        "label_sets": [
            {
                "labeler_id": stored_labeler,
                **copy.deepcopy(label_sets_by_labeler[stored_labeler][1]),
            }
            for stored_labeler in sorted(label_sets_by_labeler, key=str.casefold)
        ],
    }
    if base is not None and base.classification_sets:
        payload["classification_sets"] = copy.deepcopy(base.classification_sets)
    if not is_annotation_json_data(payload):
        raise DataExchangeValidationError(
            f"Could not materialize a valid native annotation for {file_path}."
        )
    return payload


def _measurement_contract_error(
    label_set: Mapping[str, Any],
    documents: list[tuple[str, NormalizedDataExchange]],
) -> str | None:
    sample_count = next(
        (
            document.sample_count
            for _path, document in documents
            if document.sample_count is not None
        ),
        None,
    )
    sample_rate = next(
        (
            document.sample_rate_hz
            for _path, document in documents
            if document.sample_rate_hz is not None
        ),
        None,
    )
    for track in ("process_segments", "stability_segments"):
        for index, segment in enumerate(label_set.get(track, ())):
            if sample_count is not None and int(segment["end_sample"]) > int(sample_count):
                return (
                    f"{track}[{index}] ends at sample {segment['end_sample']}, "
                    f"beyond the measurement length {sample_count}."
                )
            if sample_rate is None or segment.get("start_time_s") is None:
                continue
            tolerance = max(1e-9, 0.51 / float(sample_rate))
            expected_start = int(segment["start_sample"]) / float(sample_rate)
            expected_end = int(segment["end_sample"]) / float(sample_rate)
            if (
                abs(float(segment["start_time_s"]) - expected_start) > tolerance
                or abs(float(segment["end_time_s"]) - expected_end) > tolerance
            ):
                return (
                    f"{track}[{index}] time values do not match its sample "
                    f"boundaries at {sample_rate:g} Hz."
                )
    return None


def plan_label_bundle_import(
    bundle: Mapping[str, Any],
    project_file_paths: Iterable[str],
    *,
    output_dir: str | None = None,
    data_dir: str | None = None,
    target_file_by_hash: Mapping[str, str] | None = None,
    conflict_resolutions: Mapping[str, str] | None = None,
) -> BundleImportPlan:
    """Validate every entry and plan insert/noop/replace/discard atomically."""

    normalized_bundle = validate_label_bundle(dict(bundle))
    labeler_id = normalized_bundle["labeler_id"]
    plan = BundleImportPlan(labeler_id=labeler_id)
    project_hashes = _scan_project_hashes(project_file_paths)
    annotation_index = _annotation_index(output_dir)
    choices = {
        checksum: os.path.abspath(path)
        for checksum, path in dict(target_file_by_hash or {}).items()
    }
    resolutions = dict(conflict_resolutions or {})

    for checksum, entry in normalized_bundle["measurements"].items():
        local_paths = project_hashes.get(checksum, [])
        if not local_paths:
            plan.actions.append(
                BundleImportAction(
                    checksum=checksum,
                    bundle_filename=entry["filename"],
                    action="missing",
                    message="No source file with this SHA-256 exists in the active project.",
                )
            )
            continue
        if len(local_paths) > 1:
            selected = choices.get(checksum)
            normalized_paths = {os.path.abspath(path) for path in local_paths}
            if selected not in normalized_paths:
                plan.valid = False
                plan.actions.append(
                    BundleImportAction(
                        checksum=checksum,
                        bundle_filename=entry["filename"],
                        action="duplicate_target",
                        message="Choose exactly one local target for these duplicate source bytes.",
                    )
                )
                continue
            target_file = selected
        else:
            target_file = local_paths[0]

        label_set = entry["label_set"]
        incoming_fingerprint = label_set_fingerprint(label_set)
        documents = annotation_index.get(checksum, [])
        contract_error = _measurement_contract_error(label_set, documents)
        if contract_error is not None:
            plan.valid = False
            plan.actions.append(
                BundleImportAction(
                    checksum=checksum,
                    bundle_filename=entry["filename"],
                    action="error",
                    target_file_path=target_file,
                    message=contract_error,
                )
            )
            continue
        existing_sets = [
            document.label_set_for(labeler_id)
            for _path, document in documents
            if document.label_set_for(labeler_id) is not None
        ]
        existing_fingerprints = {
            label_set_fingerprint(existing) for existing in existing_sets
        }
        if incoming_fingerprint in existing_fingerprints:
            action = "noop"
        elif existing_fingerprints:
            resolution = resolutions.get(checksum)
            if resolution == "replace":
                action = "replace"
            elif resolution == "discard":
                action = "discard"
            else:
                action = "conflict"
                plan.valid = False
        else:
            action = "insert"

        machine_name = _machine_name(target_file)
        target_annotation = build_label_json_path(
            target_file,
            machine_name,
            output_dir=output_dir,
            labeler_id=labeler_id,
            data_dir=data_dir,
        )
        message = ""
        if action == "conflict":
            message = "A different label set exists for this person; choose replace or discard."
        plan.actions.append(
            BundleImportAction(
                checksum=checksum,
                bundle_filename=entry["filename"],
                action=action,
                target_file_path=target_file,
                target_annotation_path=target_annotation,
                message=message,
            )
        )
        if action in {"insert", "replace"}:
            plan.payloads[target_annotation] = _native_payload_for_import(
                file_path=target_file,
                data_dir=data_dir,
                machine_name=machine_name,
                checksum=checksum,
                labeler_id=labeler_id,
                label_set=label_set,
                existing_documents=documents,
            )
    return plan


def _stage_payloads(payloads: Mapping[str, Mapping[str, Any]]) -> dict[str, str]:
    staged: dict[str, str] = {}
    try:
        for target, payload in payloads.items():
            directory = os.path.dirname(os.path.abspath(target))
            os.makedirs(directory, exist_ok=True)
            encoded = (json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
            descriptor, temp_path = tempfile.mkstemp(
                prefix=f"{os.path.basename(target)}.",
                suffix=".bundle-import.tmp",
                dir=directory,
            )
            with os.fdopen(descriptor, "wb") as handle:
                handle.write(encoded)
                handle.flush()
                os.fsync(handle.fileno())
            staged[target] = temp_path
        return staged
    except BaseException:
        for temp_path in staged.values():
            try:
                os.unlink(temp_path)
            except OSError:
                pass
        raise


def commit_label_bundle_import(plan: BundleImportPlan) -> dict[str, int]:
    """Stage all writes, atomically replace targets, and roll back on failure."""

    if not plan.valid:
        raise DataExchangeValidationError("An invalid bundle import plan cannot be committed.")
    staged = _stage_payloads(plan.payloads)
    previous: dict[str, bytes | None] = {}
    replaced: list[str] = []
    try:
        for target, temp_path in staged.items():
            old_bytes: bytes | None = None
            if os.path.exists(target):
                with open(target, "rb") as handle:
                    old_bytes = handle.read()
                try:
                    existing = read_data_exchange_json(target)
                except DataExchangeValidationError as exc:
                    raise DataExchangeValidationError(
                        f"Refusing to replace an invalid target annotation: {target}"
                    ) from exc
                if existing.origin != "native":
                    raise DataExchangeValidationError(
                        f"Refusing to overwrite immutable database snapshot: {target}"
                    )
                atomic_write_bytes(backup_path_for(target), old_bytes)
            previous[target] = old_bytes
            os.replace(temp_path, target)
            replaced.append(target)
        return plan.summary
    except BaseException:
        for target in reversed(replaced):
            old_bytes = previous[target]
            if old_bytes is None:
                try:
                    os.unlink(target)
                except OSError:
                    pass
            else:
                atomic_write_bytes(target, old_bytes)
        raise
    finally:
        for temp_path in staged.values():
            if os.path.exists(temp_path):
                try:
                    os.unlink(temp_path)
                except OSError:
                    pass


__all__ = [
    "BundleExportPreflight",
    "BundleExportRow",
    "BundleImportAction",
    "BundleImportPlan",
    "build_bundle_from_preflight",
    "commit_label_bundle_import",
    "plan_label_bundle_import",
    "preflight_label_bundle_export",
]
