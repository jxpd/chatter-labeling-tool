# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Central management of available label sources for UI and persistence."""

from __future__ import annotations

from dataclasses import dataclass, field
import glob
import os
from typing import Any, Literal, cast

import numpy as np

from labeling_tool.core.data_utils import (
    get_sample_rate,
    parse_metadata_from_filename,
)
from labeling_tool.io.label_io import (
    compute_saved_label_stats,
    find_label_json_paths_for_measurement,
    get_label_export_dir,
    iter_label_json_paths,
    load_label_tracks_for_measurement,
)
from labeling_tool.io.annotation_json import (
    compute_file_sha256,
    load_label_training_metadata_from_annotation_json,
    load_label_tracks_from_annotation_json,
)
from labeling_tool.io.data_exchange_json import (
    read_exchange_source_reference,
)
from labeling_tool.io.label_errors import AnnotationFileError
from labeling_tool.extensions.api import LiveLabelSourceResolver
from labeling_tool.extensions.registry import (
    iter_live_label_source_providers,
)
from labeling_tool.label_schema import (
    CUTTING_ENGAGEMENT_LABELS,
    DEFAULT_LABEL_METRIC_STAT_KEYS,
    STABILITY_CHATTER,
    STABILITY_STABLE,
    STABILITY_TRANSITION,
    compose_legacy_labels_from_tracks,
)
from labeling_tool.ml.model_registry import (
    resolve_model_path_for_machine,
)
from labeling_tool.ml.postprocessing_override import (
    short_postprocessing_name,
)
from labeling_tool.runtime_config import (
    build_measurement_identity,
    get_default_labeler_id,
    normalize_labeler_id,
)

# Compatibility name for callers that patched the former native-only reader.
read_annotation_source_reference = read_exchange_source_reference
from labeling_tool.services.labeling_logic import (
    MLModelUnavailableError,
    apply_spindle_off_override,
    get_detection_mode_live_source_id,
)
from labeling_tool.services.file_scan_service import get_scan_source_sha256
from labeling_tool.services.machine_identity import project_reference_from_metadata
LabelSourceRole = Literal[
    "reference_manual",
    "reference_composite",
    "single_method",
    "proposal",
]
LabelStorageKind = Literal["workspace", "saved", "imported", "live"]

CURRENT_LABEL_SOURCE_ID = "workspace:current"
SAVED_LABEL_SOURCE_ID = "saved:annotation_json"

LABEL_AGREEMENT_TRACK_PROCESS = "process"
LABEL_AGREEMENT_TRACK_STABILITY = "stability"
LABEL_AGREEMENT_TRACK_BOTH = "both"
LABEL_AGREEMENT_TRACKS = (
    LABEL_AGREEMENT_TRACK_PROCESS,
    LABEL_AGREEMENT_TRACK_STABILITY,
    LABEL_AGREEMENT_TRACK_BOTH,
)

LABEL_AGREEMENT_STABILITY_SCOPE_ENGAGED_BOTH = "engaged_both"
LABEL_AGREEMENT_STABILITY_SCOPE_ALL = "all_samples"
LABEL_AGREEMENT_STABILITY_SCOPES = (
    LABEL_AGREEMENT_STABILITY_SCOPE_ENGAGED_BOTH,
    LABEL_AGREEMENT_STABILITY_SCOPE_ALL,
)

LABEL_AGREEMENT_TRANSITION_AS_IS = "as_is"
LABEL_AGREEMENT_TRANSITION_STABLE = "stable"
LABEL_AGREEMENT_TRANSITION_CHATTER = "chatter"
LABEL_AGREEMENT_TRANSITION_EXCLUDE = "exclude"
LABEL_AGREEMENT_TRANSITION_MODES = (
    LABEL_AGREEMENT_TRANSITION_AS_IS,
    LABEL_AGREEMENT_TRANSITION_STABLE,
    LABEL_AGREEMENT_TRANSITION_CHATTER,
    LABEL_AGREEMENT_TRANSITION_EXCLUDE,
)


@dataclass(frozen=True)
class LabelSourceDescriptor:
    """Metadata needed to list, sort, preview, and apply a label source."""

    source_id: str
    display_name: str
    role: LabelSourceRole | None
    storage_kind: LabelStorageKind
    is_legacy: bool = False
    method_family: str | None = None
    variant: str | None = None
    version: str | None = None
    can_apply: bool = True
    editable_preview: bool = True
    sort_group: int = 100
    is_auto_default: bool = False


@dataclass
class LabelSourceResult:
    """Resolved labels and confidence values for one label source."""

    descriptor: LabelSourceDescriptor
    labels: np.ndarray
    confidence: np.ndarray
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class _LiveSourceSpec:
    key: str
    display_name: str
    method_family: str
    variant: str | None = None
    sort_group: int = 100
    can_apply: bool = True
    editable_preview: bool = True
    version: str | None = None
    role: LabelSourceRole = "proposal"
    resolver: LiveLabelSourceResolver | None = None


ROLE_DISPLAY_NAMES: dict[LabelSourceRole, str] = {
    "reference_manual": "Reference (manual)",
    "reference_composite": "Reference (composite)",
    "single_method": "Single method",
    "proposal": "Proposal",
}

STORAGE_DISPLAY_NAMES: dict[LabelStorageKind, str] = {
    "workspace": "Current State",
    "saved": "Saved Label Set",
    "imported": "Imported",
    "live": "Computed Live",
}

_LIVE_SOURCE_SPECS: tuple[_LiveSourceSpec, ...] = (
    _LiveSourceSpec(
        key="ml_default",
        display_name="ML",
        method_family="ml",
        sort_group=30,
    ),
)

_DEFAULT_LABEL_IDS = (0, 1, 2, 3, 4, 5)
_DEFAULT_SAVED_LABEL_STATS_KEYS = DEFAULT_LABEL_METRIC_STAT_KEYS


def _clone_result(result: LabelSourceResult) -> LabelSourceResult:
    return LabelSourceResult(
        descriptor=result.descriptor,
        labels=np.asarray(result.labels, dtype=int).copy(),
        confidence=np.asarray(result.confidence, dtype=float).copy(),
        meta=dict(result.meta),
    )


def _descriptor_from_live_spec(spec: _LiveSourceSpec) -> LabelSourceDescriptor:
    version = spec.version
    if version is None and spec.key == "ml_default":
        version = "machine-aware"
    source_id = f"live:{spec.key}"
    is_auto_default = source_id == get_detection_mode_live_source_id()
    sort_group = 29 if is_auto_default else spec.sort_group
    return LabelSourceDescriptor(
        source_id=source_id,
        display_name=spec.display_name,
        role=spec.role,
        storage_kind="live",
        is_legacy=False,
        method_family=spec.method_family,
        variant=spec.variant,
        version=version,
        can_apply=bool(spec.can_apply),
        editable_preview=bool(spec.editable_preview),
        sort_group=sort_group,
        is_auto_default=is_auto_default,
    )


def _descriptor_from_saved_label_set(labeler_id: str) -> LabelSourceDescriptor:
    """Build a descriptor for one saved labeler on the current file."""

    labeler = str(labeler_id or "").strip()
    if not labeler:
        raise ValueError("Saved label sources require a labeler_id.")
    display = f"Saved Labels ({labeler})"
    return LabelSourceDescriptor(
        source_id=f"saved:{labeler}",
        display_name=display,
        role="reference_manual",
        storage_kind="saved",
        is_legacy=False,
        method_family="saved_labeler",
        variant=labeler,
        can_apply=True,
        editable_preview=True,
        sort_group=12,
    )


def build_current_label_source_descriptor() -> LabelSourceDescriptor:
    """Return the descriptor for the document's current editable labels."""

    return LabelSourceDescriptor(
        source_id=CURRENT_LABEL_SOURCE_ID,
        display_name="Current Label State",
        role=None,
        storage_kind="workspace",
        is_legacy=False,
        method_family="workspace_current",
        can_apply=False,
        editable_preview=False,
        sort_group=0,
    )


def _saved_labeler_id_from_source_id(source_id: str | None) -> str | None:
    source_text = str(source_id or "").strip()
    if source_text == SAVED_LABEL_SOURCE_ID:
        return get_default_labeler_id()
    if not source_text.startswith("saved:"):
        return None
    return normalize_labeler_id(source_text.split(":", 1)[1])


def list_label_presence_sources(
    saved_labeler_ids=(),
) -> list[tuple[str, str]]:
    """Return saved label sources available to lightweight file lists.

    The generic saved source remains an alias for the configured default
    labeler. Explicit ``saved:<labeler_id>`` entries make other human label
    sets selectable without changing that application-wide default.
    """

    default_labeler = get_default_labeler_id()
    default_display = (
        f"Saved Labels (Default: {default_labeler})"
        if default_labeler
        else "Saved Labels (Default)"
    )
    sources: list[tuple[str, str]] = [(SAVED_LABEL_SOURCE_ID, default_display)]
    normalized_labelers = {
        normalized
        for labeler_id in saved_labeler_ids or ()
        for normalized in [normalize_labeler_id(labeler_id)]
        if normalized and normalized != default_labeler
    }
    sources.extend(
        (f"saved:{labeler_id}", f"Saved Labels ({labeler_id})")
        for labeler_id in sorted(normalized_labelers, key=str.casefold)
    )
    return sources


def get_label_presence_source_display_name(source_id: str) -> str:
    if source_id == SAVED_LABEL_SOURCE_ID:
        labeler_id = get_default_labeler_id()
        return (
            f"Saved Labels (Default: {labeler_id})"
            if labeler_id
            else "Saved Labels (Default)"
        )
    if str(source_id or "").startswith("saved:"):
        labeler_id = _saved_labeler_id_from_source_id(source_id)
        return f"Saved Labels ({labeler_id})" if labeler_id else str(source_id)
    return source_id


def list_saved_labeler_ids_for_files(
    file_contexts,
    *,
    output_dir: str | None = None,
    data_dir: str | None = None,
) -> list[str]:
    """Discover labeler IDs with saved JSONs for a Files-page measurement set.

    Discovery matches stored measurement keys and canonical filenames. For
    measurements that were copied or moved within the data set, it also matches
    the stable machine/name portion of the key together with the exact source
    file size. This fallback is only used to expose a possible labeler in the
    menu; resolving the selected labels still performs the authoritative source
    checksum check.

    Exact hash matching also discovers manually copied database snapshots. A
    third context value may provide a scan-cached source checksum so discovery
    never has to re-read a large measurement merely to populate a menu.
    """

    measurement_keys: set[str] = set()
    logical_identity_sizes: dict[str, set[int]] = {}
    source_checksums: set[str] = set()
    for context in file_contexts or ():
        try:
            file_path, machine_name, *optional_values = context
        except (TypeError, ValueError):
            continue
        try:
            identity = build_measurement_identity(
                str(file_path),
                str(machine_name or "Unknown"),
                data_dir=data_dir,
            )
        except (OSError, TypeError, ValueError):
            continue
        measurement_key = str(identity.get("measurement_key") or "").strip()
        if measurement_key:
            measurement_keys.add(measurement_key)
            logical_identity = measurement_key.rsplit("__", 1)[0]
            if logical_identity and logical_identity != measurement_key:
                try:
                    source_size = int(os.path.getsize(str(file_path)))
                except (OSError, TypeError, ValueError):
                    source_size = None
                if source_size is not None and source_size >= 0:
                    logical_identity_sizes.setdefault(
                        logical_identity,
                        set(),
                    ).add(source_size)
        cached_checksum = optional_values[0] if optional_values else None
        checksum = str(cached_checksum or "").strip().lower()
        if len(checksum) != 64 or any(
            character not in "0123456789abcdef" for character in checksum
        ):
            checksum = str(compute_file_sha256(str(file_path)) or "")
        if checksum:
            source_checksums.add(checksum)
    if not measurement_keys and not source_checksums:
        return []

    export_dir = get_label_export_dir(output_dir)
    if not os.path.isdir(export_dir):
        return []
    labeler_ids: set[str] = set()
    for json_path in glob.glob(os.path.join(export_dir, "*.json")):
        basename = os.path.basename(json_path)
        path_matches = any(
            basename.startswith(f"label_{measurement_key}__")
            for measurement_key in measurement_keys
        )
        reference = read_annotation_source_reference(json_path)
        reference_matches = bool(
            reference
            and str(reference.get("measurement_key") or "") in measurement_keys
        )
        checksum_matches = bool(
            reference
            and str(reference.get("source_checksum_sha256") or "")
            in source_checksums
        )
        relocated_source_matches = False
        if reference:
            reference_key = str(reference.get("measurement_key") or "").strip()
            logical_identity = reference_key.rsplit("__", 1)[0]
            try:
                reference_size = int(reference.get("source_size_bytes"))
            except (TypeError, ValueError):
                reference_size = None
            relocated_source_matches = bool(
                logical_identity
                and logical_identity != reference_key
                and reference_size is not None
                and reference_size
                in logical_identity_sizes.get(logical_identity, set())
            )
        if (
            not path_matches
            and not reference_matches
            and not relocated_source_matches
            and not checksum_matches
        ):
            continue
        reference_labelers = tuple(reference.get("labeler_ids") or ()) if reference else ()
        candidates = reference_labelers or (_saved_labeler_id_from_path(json_path),)
        for candidate in candidates:
            normalized = normalize_labeler_id(candidate)
            if normalized:
                labeler_ids.add(normalized)
    return sorted(labeler_ids, key=str.casefold)


def build_default_live_source_id() -> str | None:
    return get_detection_mode_live_source_id()


def build_live_source_id(key: str) -> str:
    return f"live:{key}"


def clear_label_source_cache(document) -> None:
    """Drop cached source resolutions for a measurement document."""

    document.label_source_cache = {}


def format_label_source_badges(descriptor: LabelSourceDescriptor) -> list[str]:
    """Build compact badges used in label-source list UI."""

    badges: list[str] = []
    if descriptor.role is None:
        badges.append("Current State")
    else:
        badges.append(ROLE_DISPLAY_NAMES[descriptor.role])
    if descriptor.is_auto_default:
        badges.append("Auto")
    if descriptor.is_legacy:
        badges.append("legacy")
    return badges


def format_label_source_list_text(descriptor: LabelSourceDescriptor) -> str:
    badges = format_label_source_badges(descriptor)
    if not badges:
        return descriptor.display_name
    return f"{descriptor.display_name} [{', '.join(badges)}]"


def format_label_source_result_display_name(
    result: LabelSourceResult,
) -> str:
    """Return an expressive lane name using resolved model provenance."""

    descriptor = result.descriptor
    meta = dict(result.meta or {})
    if descriptor.source_id == CURRENT_LABEL_SOURCE_ID:
        origin = dict(meta.get("current_label_origin") or {})
        model_value = str(
            origin.get("model_path")
            or origin.get("model_id")
            or origin.get("auto_model_id")
            or ""
        )
        source_name = str(
            origin.get("display_name")
            or origin.get("source_id")
            or "workspace"
        )
        parts = ["Current labels"]
        if model_value:
            parts.append(os.path.basename(model_value).split(":", 1)[0])
        elif source_name and source_name != descriptor.display_name:
            parts.append(source_name)
        postprocessing = origin.get("postprocessing")
    elif getattr(descriptor, "method_family", None) == "ml":
        model_value = str(
            meta.get("model_name")
            or meta.get("model_path")
            or meta.get("model_id")
            or "unresolved model"
        )
        parts = ["ML proposal", os.path.basename(model_value).split(":", 1)[0]]
        postprocessing = meta.get("postprocessing")
    else:
        return descriptor.display_name
    if postprocessing:
        parts.append(short_postprocessing_name(postprocessing))
    return " · ".join(part for part in parts if part)


def _source_sort_key(descriptor: LabelSourceDescriptor) -> tuple[int, str]:
    return (int(descriptor.sort_group), descriptor.display_name.lower())


def _saved_labeler_id_from_path(path: str) -> str | None:
    stem = os.path.splitext(os.path.basename(str(path or "")))[0]
    if "__" not in stem:
        return None
    return stem.rsplit("__", 1)[-1] or None


def _discover_saved_label_json_paths(document) -> list[str]:
    """Find path- or content-matched label sets for the loaded measurement."""

    file_path = getattr(document, "file_path", "")
    metadata = getattr(document, "metadata", {}) or {}
    machine_name = str(
        metadata.get("machine")
        or parse_metadata_from_filename(
            file_path,
            data_dir=getattr(document, "data_dir", None),
        ).get("machine")
        or "Unknown"
    )
    return find_label_json_paths_for_measurement(
        file_path,
        machine_name,
        output_dir=getattr(document, "label_export_dir", None),
        data_dir=getattr(document, "data_dir", None),
    )


def _live_spec_by_key(key: str) -> _LiveSourceSpec | None:
    for spec in _enabled_live_source_specs():
        if spec.key == key:
            return spec
    return None


def _enabled_live_source_specs() -> tuple[_LiveSourceSpec, ...]:
    """Return built-in and currently enabled extension label sources."""

    extension_specs = tuple(
        _LiveSourceSpec(
            key=provider.key,
            display_name=provider.display_name,
            method_family=provider.method_family,
            variant=provider.variant,
            version=provider.version,
            role=cast(LabelSourceRole, provider.role),
            sort_group=provider.sort_group,
            can_apply=provider.can_apply,
            editable_preview=provider.editable_preview,
            resolver=provider.resolver,
        )
        for provider in iter_live_label_source_providers(enabled_only=True)
    )
    return (*_LIVE_SOURCE_SPECS, *extension_specs)


def _empty_label_source_stats() -> dict[str, Any]:
    return {
        "exists": False,
        "segments": 0,
        "total_duration_s": 0.0,
        "avg_confidence": None,
        "label_share_pct": {str(label_id): 0.0 for label_id in _DEFAULT_LABEL_IDS},
        "label_avg_confidence": {str(label_id): None for label_id in _DEFAULT_LABEL_IDS},
        "confidence_is_synthetic": False,
    }


def _get_measurement_signal_context(
    file_path: str,
    machine_name: str,
    *,
    scan_entry: dict | None = None,
    data_dir: str | None = None,
) -> tuple[int | None, float | None]:
    target_length = None
    fs_value = None
    if isinstance(scan_entry, dict):
        try:
            cached_len = int(scan_entry.get("len", 0) or 0)
        except (TypeError, ValueError):
            cached_len = 0
        try:
            cached_fs = float(scan_entry.get("fs", 0.0) or 0.0)
        except (TypeError, ValueError):
            cached_fs = 0.0
        if cached_len > 0:
            target_length = cached_len
        if cached_fs > 0:
            fs_value = cached_fs

    if target_length is None or fs_value is None:
        meta = parse_metadata_from_filename(file_path, data_dir=data_dir)
        machine = str(machine_name or meta.get("machine", "Unknown"))
        project_reference = project_reference_from_metadata(meta)
        filename = os.path.basename(file_path)
        if fs_value is None:
            fs_candidate = get_sample_rate(
                machine,
                filename,
                default_rate=meta.get("sample_rate"),
                default_source=meta.get("sample_rate_source", "Default"),
                project_key=project_reference,
                project_settings=meta.get("project_machine_settings"),
            )
            try:
                fs_candidate = float(fs_candidate)
            except (TypeError, ValueError):
                fs_candidate = None
            if fs_candidate is not None and fs_candidate > 0:
                fs_value = fs_candidate

    return target_length, fs_value


def _get_cached_source_stats(
    label_stats_cache: dict | None,
    cache_key: Any,
    signature: Any,
    compute_fn,
):
    if label_stats_cache is None:
        return compute_fn()
    cached = label_stats_cache.get(cache_key)
    if cached is not None:
        cached_signature, cached_stats = cached
        if cached_signature == signature:
            return cached_stats
    stats = compute_fn()
    label_stats_cache[cache_key] = (signature, stats)
    return stats


def get_file_label_source_stats(
    file_path: str,
    machine_name: str,
    source_id: str,
    *,
    output_dir: str | None = None,
    data_dir: str | None = None,
    label_stats_cache: dict | None = None,
    scan_entry: dict | None = None,
    source_sha256: str | None = None,
) -> dict[str, Any]:
    """Return lightweight source statistics for the Files page.

    This path avoids loading full measurement payloads whenever cached scan
    metadata is sufficient.
    """

    labeler_id = _saved_labeler_id_from_source_id(source_id)
    if not labeler_id:
        return _empty_label_source_stats()
    source_sha256 = get_scan_source_sha256(scan_entry) or get_scan_source_sha256(
        {"source_sha256": source_sha256}
    )
    candidates = [
        path
        for path in iter_label_json_paths(
            file_path,
            machine_name,
            output_dir=output_dir,
            labeler_id=labeler_id,
            data_dir=data_dir,
            source_sha256=source_sha256,
        )
        if path
    ]
    json_path = next((path for path in candidates if os.path.exists(path)), candidates[0] if candidates else "")
    try:
        mtime = os.path.getmtime(json_path)
    except OSError:
        mtime = None
    stats = _get_cached_source_stats(
        label_stats_cache,
        (
            "saved-label-stats",
            json_path,
            labeler_id,
            _DEFAULT_SAVED_LABEL_STATS_KEYS,
        ),
        mtime,
        lambda: compute_saved_label_stats(
            json_path,
            label_ids=_DEFAULT_SAVED_LABEL_STATS_KEYS,
            labeler_id=labeler_id,
        ),
    )
    if isinstance(stats, dict):
        stats.setdefault("confidence_is_synthetic", False)
    return stats


def normalize_label_agreement_track(value: str | None) -> str:
    """Normalize the Files-page agreement track selection."""

    normalized = str(value or "").strip().lower()
    aliases = {"engagement": LABEL_AGREEMENT_TRACK_PROCESS}
    normalized = aliases.get(normalized, normalized)
    return normalized if normalized in LABEL_AGREEMENT_TRACKS else LABEL_AGREEMENT_TRACK_BOTH


def normalize_label_agreement_stability_scope(value: str | None) -> str:
    """Normalize which samples participate in stability agreement."""

    normalized = str(value or "").strip().lower()
    return (
        normalized
        if normalized in LABEL_AGREEMENT_STABILITY_SCOPES
        else LABEL_AGREEMENT_STABILITY_SCOPE_ENGAGED_BOTH
    )


def normalize_label_agreement_transition_mode(value: str | None) -> str:
    """Normalize how stability-transition samples participate in agreement."""

    normalized = str(value or "").strip().lower()
    return (
        normalized
        if normalized in LABEL_AGREEMENT_TRANSITION_MODES
        else LABEL_AGREEMENT_TRANSITION_AS_IS
    )


def compute_label_track_agreement(
    tracks_a,
    tracks_b,
    *,
    track: str = LABEL_AGREEMENT_TRACK_BOTH,
    stability_scope: str = LABEL_AGREEMENT_STABILITY_SCOPE_ENGAGED_BOTH,
    transition_mode: str = LABEL_AGREEMENT_TRANSITION_AS_IS,
) -> dict[str, Any]:
    """Compare two normalized two-track label sources sample by sample.

    ``both`` is a joint metric: process labels must agree everywhere, while
    stability labels are additionally required to agree wherever the selected
    stability scope applies. Excluding transitions removes only the stability
    component at those samples; a process mismatch at the same position still
    remains a disagreement.
    """

    selected_track = normalize_label_agreement_track(track)
    selected_scope = normalize_label_agreement_stability_scope(stability_scope)
    selected_transition = normalize_label_agreement_transition_mode(transition_mode)

    process_a = np.asarray(tracks_a.engagement, dtype=int).ravel()
    process_b = np.asarray(tracks_b.engagement, dtype=int).ravel()
    stability_a = np.asarray(tracks_a.stability, dtype=int).ravel()
    stability_b = np.asarray(tracks_b.stability, dtype=int).ravel()
    n = int(min(process_a.size, process_b.size, stability_a.size, stability_b.size))
    if n <= 0:
        return {
            "exists": False,
            "agreement_pct": None,
            "error": "No comparable label samples.",
            "track": selected_track,
            "stability_scope": selected_scope,
            "transition_mode": selected_transition,
        }

    process_a = process_a[:n]
    process_b = process_b[:n]
    stability_a = stability_a[:n].copy()
    stability_b = stability_b[:n].copy()
    process_equal = process_a == process_b

    if selected_scope == LABEL_AGREEMENT_STABILITY_SCOPE_ENGAGED_BOTH:
        cutting_labels = list(CUTTING_ENGAGEMENT_LABELS)
        stability_mask = np.isin(process_a, cutting_labels) & np.isin(process_b, cutting_labels)
    else:
        stability_mask = np.ones(n, dtype=bool)

    transition_mask = (
        (stability_a == STABILITY_TRANSITION)
        | (stability_b == STABILITY_TRANSITION)
    )
    excluded_transition_count = 0
    if selected_transition == LABEL_AGREEMENT_TRANSITION_EXCLUDE:
        excluded_transition_count = int(np.sum(stability_mask & transition_mask))
        stability_mask &= ~transition_mask
    elif selected_transition == LABEL_AGREEMENT_TRANSITION_STABLE:
        stability_a[stability_a == STABILITY_TRANSITION] = STABILITY_STABLE
        stability_b[stability_b == STABILITY_TRANSITION] = STABILITY_STABLE
    elif selected_transition == LABEL_AGREEMENT_TRANSITION_CHATTER:
        stability_a[stability_a == STABILITY_TRANSITION] = STABILITY_CHATTER
        stability_b[stability_b == STABILITY_TRANSITION] = STABILITY_CHATTER

    stability_equal = stability_a == stability_b
    process_agreement_count = int(np.sum(process_equal))
    stability_sample_count = int(np.sum(stability_mask))
    stability_agreement_count = int(np.sum(stability_equal & stability_mask))

    if selected_track == LABEL_AGREEMENT_TRACK_PROCESS:
        agreement_count = process_agreement_count
        sample_count = n
    elif selected_track == LABEL_AGREEMENT_TRACK_STABILITY:
        agreement_count = stability_agreement_count
        sample_count = stability_sample_count
    else:
        joint_equal = process_equal.copy()
        joint_equal[stability_mask] &= stability_equal[stability_mask]
        agreement_count = int(np.sum(joint_equal))
        sample_count = n

    agreement_pct = (
        float(agreement_count / sample_count * 100.0)
        if sample_count > 0
        else None
    )
    result = {
        "exists": True,
        "agreement_pct": agreement_pct,
        "agreement_count": agreement_count,
        "sample_count": sample_count,
        "track": selected_track,
        "stability_scope": selected_scope,
        "transition_mode": selected_transition,
        "process_agreement_count": process_agreement_count,
        "process_sample_count": n,
        "stability_agreement_count": stability_agreement_count,
        "stability_sample_count": stability_sample_count,
        "excluded_transition_count": excluded_transition_count,
    }
    if sample_count <= 0:
        result["error"] = "No stability samples match the selected scope."
    return result


def _load_file_label_source_tracks(
    file_path: str,
    machine_name: str,
    source_id: str,
    *,
    output_dir: str | None = None,
    data_dir: str | None = None,
    scan_entry: dict | None = None,
) -> dict[str, Any]:
    target_length, fs_value = _get_measurement_signal_context(
        file_path,
        machine_name,
        scan_entry=scan_entry,
        data_dir=data_dir,
    )
    if not target_length or int(target_length) <= 0:
        return {"exists": False, "error": "No scanned sample count available."}
    if not fs_value or float(fs_value) <= 0:
        return {"exists": False, "error": "No scanned sample rate available."}

    source_sha256 = get_scan_source_sha256(scan_entry)
    path = find_label_source_path_for_file(
        file_path,
        machine_name,
        source_id,
        output_dir=output_dir,
        data_dir=data_dir,
        source_sha256=source_sha256,
        allow_checksum_fallback=False,
    )
    if not path:
        return {"exists": False, "error": "Label source is not available for this file."}

    labeler_id = _saved_labeler_id_from_source_id(source_id)
    if not labeler_id:
        return {"exists": False, "path": path, "error": "Saved labeler ID is not available."}
    try:
        tracks = load_label_tracks_from_annotation_json(
            path,
            int(target_length),
            float(fs_value),
            labeler_id=labeler_id,
        )
    except AnnotationFileError as exc:
        return {"exists": True, "path": path, "error": str(exc)}
    return {"exists": True, "path": path, "tracks": tracks}


def get_file_label_source_agreement(
    file_path: str,
    machine_name: str,
    source_a_id: str,
    source_b_id: str,
    *,
    output_dir: str | None = None,
    data_dir: str | None = None,
    scan_entry: dict | None = None,
    track: str = LABEL_AGREEMENT_TRACK_BOTH,
    stability_scope: str = LABEL_AGREEMENT_STABILITY_SCOPE_ENGAGED_BOTH,
    transition_mode: str = LABEL_AGREEMENT_TRANSITION_AS_IS,
) -> dict[str, Any]:
    """Return track-aware pairwise agreement for two file-list label sources."""

    saved_a_labeler = _saved_labeler_id_from_source_id(source_a_id)
    saved_b_labeler = _saved_labeler_id_from_source_id(source_b_id)
    same_saved_labeler = bool(
        saved_a_labeler
        and saved_b_labeler
        and saved_a_labeler == saved_b_labeler
    )
    if not source_a_id or not source_b_id or source_a_id == source_b_id or same_saved_labeler:
        return {"exists": False, "agreement_pct": None, "error": "Choose two different label sources."}

    left = _load_file_label_source_tracks(
        file_path,
        machine_name,
        source_a_id,
        output_dir=output_dir,
        data_dir=data_dir,
        scan_entry=scan_entry,
    )
    right = _load_file_label_source_tracks(
        file_path,
        machine_name,
        source_b_id,
        output_dir=output_dir,
        data_dir=data_dir,
        scan_entry=scan_entry,
    )
    if not left.get("exists") or not right.get("exists"):
        return {
            "exists": False,
            "agreement_pct": None,
            "error": left.get("error") if not left.get("exists") else right.get("error"),
        }

    if left.get("tracks") is None or right.get("tracks") is None:
        return {
            "exists": False,
            "agreement_pct": None,
            "error": left.get("error") or right.get("error") or "Label tracks could not be loaded.",
        }

    result = compute_label_track_agreement(
        left["tracks"],
        right["tracks"],
        track=track,
        stability_scope=stability_scope,
        transition_mode=transition_mode,
    )
    return {
        **result,
        "source_a_path": left.get("path"),
        "source_b_path": right.get("path"),
    }


def list_label_sources(document) -> list[LabelSourceDescriptor]:
    """List all previewable label sources for the current document."""

    descriptors: list[LabelSourceDescriptor] = [build_current_label_source_descriptor()]

    saved_by_id: dict[str, LabelSourceDescriptor] = {}
    for json_path in _discover_saved_label_json_paths(document):
        reference = read_annotation_source_reference(json_path)
        labeler_ids = tuple((reference or {}).get("labeler_ids") or ())
        if not labeler_ids:
            labeler_ids = (_saved_labeler_id_from_path(json_path),)
        for labeler_id in labeler_ids:
            normalized = normalize_labeler_id(labeler_id)
            if not normalized:
                continue
            descriptor = _descriptor_from_saved_label_set(normalized)
            saved_by_id.setdefault(descriptor.source_id, descriptor)
    descriptors.extend(sorted(saved_by_id.values(), key=_source_sort_key))

    descriptors.extend(
        sorted(
            (_descriptor_from_live_spec(spec) for spec in _enabled_live_source_specs()),
            key=_source_sort_key,
        )
    )
    return sorted(descriptors, key=_source_sort_key)


def resolve_label_source(
    document,
    source_id: str,
    *,
    force_refresh: bool = False,
    cancel_callback=None,
) -> LabelSourceResult:
    """Resolve a source into arrays, using the document cache when possible."""

    if source_id == CURRENT_LABEL_SOURCE_ID:
        meta = {
            "n_samples": int(len(document.labels)),
            "label_json_path": document.label_json_path,
        }
        if getattr(document, "current_label_origin", None):
            meta["current_label_origin"] = dict(document.current_label_origin)
        return LabelSourceResult(
            descriptor=build_current_label_source_descriptor(),
            labels=np.asarray(document.labels, dtype=int).copy(),
            confidence=np.asarray(document.confidence, dtype=float).copy(),
            meta=meta,
        )

    cache = getattr(document, "label_source_cache", None)
    if cache is None:
        document.label_source_cache = {}
        cache = document.label_source_cache
    if not force_refresh and source_id in cache:
        return _clone_result(cache[source_id])

    if source_id.startswith("saved:"):
        result = _resolve_saved_label_source(document, source_id)
    elif source_id.startswith("live:"):
        result = _resolve_live_label_source(
            document,
            source_id,
            cancel_callback=cancel_callback,
        )
    else:
        raise KeyError(f"Unknown label source: {source_id}")

    cache[source_id] = result
    return _clone_result(result)


def _resolve_saved_label_source(document, source_id: str) -> LabelSourceResult:
    labeler_id = source_id.split(":", 1)[1]
    metadata = getattr(document, "metadata", {}) or {}
    machine_name = str(
        metadata.get("machine")
        or parse_metadata_from_filename(
            document.file_path,
            data_dir=getattr(document, "data_dir", None),
        ).get("machine")
        or "Unknown"
    )
    label_load = load_label_tracks_for_measurement(
        document.file_path,
        machine_name,
        len(document.signal_x),
        document.fs,
        output_dir=getattr(document, "label_export_dir", None),
        labeler_id=labeler_id,
        data_dir=getattr(document, "data_dir", None),
    )
    if label_load.blocks_loading:
        raise ValueError(
            label_load.error
            or f"Saved labels are unusable ({label_load.status.value}): {label_load.path}"
        )
    tracks, json_path = label_load.tracks, label_load.path
    if tracks is None:
        raise FileNotFoundError(f"No saved labels found for labeler: {labeler_id}")
    labels, confidence = compose_legacy_labels_from_tracks(tracks)
    training_metadata = (
        load_label_training_metadata_from_annotation_json(
            json_path,
            len(labels),
            document.fs,
            labeler_id=labeler_id,
        )
        if json_path
        else {}
    )
    return LabelSourceResult(
        descriptor=_descriptor_from_saved_label_set(labeler_id),
        labels=np.asarray(labels, dtype=int),
        confidence=np.asarray(confidence, dtype=float),
        meta={
            "path": json_path,
            "n_samples": int(len(labels)),
            "labeler_id": labeler_id,
            "label_tracks": tracks,
            "label_provenance": dict(
                training_metadata.get("label_provenance") or {}
            ),
        },
    )


def has_label_source_for_file(
    file_path: str,
    machine_name: str,
    source_id: str,
    *,
    output_dir: str | None = None,
    data_dir: str | None = None,
) -> bool:
    """Return whether a saved label source exists for a file."""

    return find_label_source_path_for_file(
        file_path,
        machine_name,
        source_id,
        output_dir=output_dir,
        data_dir=data_dir,
    ) is not None


def find_label_source_path_for_file(
    file_path: str,
    machine_name: str,
    source_id: str,
    *,
    output_dir: str | None = None,
    data_dir: str | None = None,
    source_sha256: str | None = None,
    allow_checksum_fallback: bool = True,
) -> str | None:
    """Return the existing file backing a saved label source.

    A known source checksum resolves the canonical aggregate directly. Files
    without cached scan metadata may retain the slower directory-wide checksum
    fallback for compatibility with legacy or manually relocated annotations.
    """

    labeler_id = _saved_labeler_id_from_source_id(source_id)
    if not labeler_id:
        return None
    candidates = [
        path
        for path in (
            iter_label_json_paths(
                file_path,
                machine_name,
                output_dir=output_dir,
                labeler_id=labeler_id,
                data_dir=data_dir,
                source_sha256=source_sha256,
            )
        )
        if path
    ]
    canonical_match = None
    for path in candidates:
        if not os.path.isfile(path):
            continue
        reference = read_annotation_source_reference(path)
        if reference is None:
            # Keep corrupt or legacy canonical files discoverable so the
            # loader can surface their precise error instead of hiding it.
            canonical_match = os.path.abspath(path)
            break
        reference_labelers = {
            normalize_labeler_id(candidate)
            for candidate in reference.get("labeler_ids") or ()
        }
        if labeler_id in reference_labelers:
            canonical_match = os.path.abspath(path)
            break
    if canonical_match is not None:
        return canonical_match

    if not allow_checksum_fallback:
        return None

    # Legacy or manually relocated annotation files may not use the current
    # checksum-based canonical filename. Retain an explicit slow fallback
    # for callers without an indexed source checksum.
    for candidate in find_label_json_paths_for_measurement(
        file_path,
        machine_name,
        output_dir=output_dir,
        data_dir=data_dir,
    ):
        reference = read_annotation_source_reference(candidate)
        reference_labelers = (
            tuple(reference.get("labeler_ids") or ())
            if reference
            else ()
        )
        candidate_labelers = {
            normalized
            for candidate_labeler in (
                reference_labelers
                or (_saved_labeler_id_from_path(candidate),)
            )
            for normalized in [normalize_labeler_id(candidate_labeler)]
            if normalized
        }
        if labeler_id in candidate_labelers:
            return os.path.abspath(candidate)
    return None


def _resolve_live_label_source(
    document,
    source_id: str,
    *,
    cancel_callback=None,
) -> LabelSourceResult:
    spec_key = source_id.split(":", 1)[1]
    spec = _live_spec_by_key(spec_key)
    if spec is None:
        raise KeyError(f"Unknown live source: {source_id}")

    confidence: np.ndarray | None = None
    if spec.key == "ml_default":
        document_metadata = getattr(document, "metadata", None)
        document_metadata = (
            document_metadata if isinstance(document_metadata, dict) else {}
        )
        project_reference = project_reference_from_metadata(document_metadata)
        machine_name = str(
            document_metadata.get("machine")
            or document_metadata.get("machine_name")
            or parse_metadata_from_filename(
                document.file_path,
                data_dir=getattr(document, "data_dir", None),
            ).get("machine")
            or ""
        )
        resolved_model = resolve_model_path_for_machine(
            machine_name,
            **(
                {"project_key": project_reference}
                if project_reference
                else {}
            ),
        )
        model_path = resolved_model.path
        if not model_path:
            raise MLModelUnavailableError(resolved_model.reason)

        from labeling_tool.ml.labeling_ml import predict_labels_ml

        batch_plan = getattr(document, "batch_plan", None) or {}
        prediction = predict_labels_ml(
            document.signal_x,
            document.fs,
            document.rpm,
            model_path=model_path,
            signal_y=document.signal_y,
            signal_z=document.signal_z,
            num_teeth=document.num_teeth,
            machine_name=machine_name,
            **({"project_key": project_reference} if project_reference else {}),
            encoder_angles=batch_plan.get("wrapped_angles"),
            encoder_source=batch_plan.get("source"),
            tooth_frequency_profile=getattr(document, "tooth_frequency_profile", None),
            return_details=True,
            cancel_callback=cancel_callback,
        )
        labels = np.asarray(prediction["labels"], dtype=int)
        probabilities = prediction.get("proba")
        probability_classes = prediction.get("proba_classes")
        if probabilities is not None:
            probability_values = np.asarray(probabilities, dtype=float)
            if (
                probability_values.ndim == 2
                and probability_values.shape[0] == len(labels)
            ):
                confidence = np.max(probability_values, axis=1)
        labels = apply_spindle_off_override(
            labels,
            document.fs,
            encoder_angles=batch_plan.get("wrapped_angles"),
            encoder_source=batch_plan.get("source"),
        )
        meta = {
            "model_path": model_path,
            "model_name": os.path.basename(model_path),
            "model_scope": resolved_model.scope,
            "model_resolution_reason": resolved_model.reason,
            "n_samples": int(len(labels)),
            "algorithm": prediction.get("model_type") or "trained_ml_model",
            "model_id": prediction.get("model_id"),
            "effective_rpm": prediction.get("effective_rpm"),
            "rpm_source": prediction.get("rpm_source"),
            "window_samples": prediction.get("window_samples"),
            "step_samples": prediction.get("step_samples"),
            "postprocessing": prediction.get("postprocessing"),
            "runtime_performance": prediction.get(
                "runtime_performance"
            ),
            "proba": probabilities,
            "proba_classes": probability_classes,
        }
    elif spec.resolver is not None:
        output = spec.resolver(
            document,
            cancel_callback=cancel_callback,
        )
        labels = np.asarray(output.labels, dtype=int)
        confidence = (
            None
            if output.confidence is None
            else np.asarray(output.confidence, dtype=float)
        )
        meta = dict(output.meta or {})
    else:
        raise KeyError(f"Unknown live source: {source_id}")

    if confidence is None:
        confidence = np.ones(len(labels), dtype=float)
    return LabelSourceResult(
        descriptor=_descriptor_from_live_spec(spec),
        labels=np.asarray(labels, dtype=int),
        confidence=np.asarray(confidence, dtype=float),
        meta=meta,
    )


def record_label_source_application(
    document,
    source_result: LabelSourceResult,
    *,
    applied_preview_modified: bool,
    applied_original_source: bool,
) -> None:
    """Store source provenance after a preview is applied to the document."""

    entry = {
        "source_id": source_result.descriptor.source_id,
        "display_name": source_result.descriptor.display_name,
        "role": source_result.descriptor.role,
        "storage_kind": source_result.descriptor.storage_kind,
        "is_legacy": bool(source_result.descriptor.is_legacy),
        "method_family": source_result.descriptor.method_family,
        "variant": source_result.descriptor.variant,
        "version": source_result.descriptor.version,
        "applied_preview_modified": bool(applied_preview_modified),
        "applied_original_source": bool(applied_original_source),
        "n_samples": int(len(source_result.labels)),
        **{
            key: value
            for key, value in dict(source_result.meta or {}).items()
            if key
            in {
                "algorithm",
                "model_id",
                "model_path",
                "model_scope",
                "effective_rpm",
                "rpm_source",
                "window_samples",
                "step_samples",
                "postprocessing",
            }
        },
    }
    document.current_label_origin = dict(entry)
    probabilities = (source_result.meta or {}).get("proba")
    probability_classes = (source_result.meta or {}).get("proba_classes")
    document.auto_label_proba = (
        np.asarray(probabilities, dtype=float)
        if probabilities is not None
        else None
    )
    document.auto_label_proba_classes = (
        np.asarray(probability_classes, dtype=int)
        if probability_classes is not None
        else None
    )
    document.auto_model_id = str(entry.get("model_id") or "") or None
    history = list(getattr(document, "label_source_history", []))
    history.append(entry)
    document.label_source_history = history[-100:]
