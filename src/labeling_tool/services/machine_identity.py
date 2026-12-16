# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Shared normalization for machine names used as persistent configuration keys.

Machine-facing UI keeps the original display name. Persistent maps and bundle
metadata use :func:`machine_slug`, which is deliberately compatible with the
slug format historically used by the engagement-gate baseline files.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import PurePosixPath
import re
from typing import Any, Mapping

from labeling_tool.runtime_config import (
    get_default_data_dir,
    get_measurement_relpath,
    normalize_project_key,
)


UNKNOWN_MACHINE_NAMES = frozenset(
    {
        "",
        "-",
        "unknown",
        "unknown machine",
        "none",
        "n/a",
        "na",
        "not set",
        "unbekannt",
    }
)
MULTI_MACHINE_SCOPE = "multiple"
PROJECT_MACHINE_SEPARATOR = "/"


@dataclass(frozen=True)
class ProjectMachineIdentity:
    """Canonical machine identity derived from the dataset folder layout.

    A machine is intentionally identified by the project and machine folders,
    never by tokens inside the measurement filename.  ``scope_key`` is the
    stable key used for project-specific settings and persisted ML state.
    """

    project_key: str
    project_name: str
    machine_name: str
    machine_slug: str
    scope_key: str
    relative_path: str


def normalize_machine_text(value: Any) -> str:
    """Return a case- and whitespace-insensitive machine comparison value."""

    return str(value or "").strip().casefold()


def is_known_machine(value: Any) -> bool:
    """Whether ``value`` contains a usable machine identity."""

    return normalize_machine_text(value) not in UNKNOWN_MACHINE_NAMES


def machine_slug(value: Any) -> str:
    """Return the stable ASCII configuration key for a known machine.

    Empty and conventional unknown values intentionally return ``""``. This
    makes the global-model fallback explicit instead of creating accidental
    per-machine entries such as ``"unknown"``.
    """

    if not is_known_machine(value):
        return ""
    slug = re.sub(
        r"[^a-z0-9]+",
        "_",
        str(value).strip().lower(),
    ).strip("_")
    return slug


def project_machine_scope(project_key: Any, machine_name: Any) -> str:
    """Return the canonical ``project/machine`` settings key.

    The project component prevents generic public aliases such as ``Machine A``
    from colliding across independent projects.  A missing project retains the
    historical machine-only key so legacy and non-project inputs stay readable.
    """

    project = normalize_project_key(project_key) or ""
    machine = machine_slug(machine_name)
    if not machine:
        return ""
    if not project:
        return machine
    return f"{project}{PROJECT_MACHINE_SEPARATOR}{machine}"


def machine_scope_lookup_keys(project_key: Any, machine_name: Any) -> tuple[str, ...]:
    """Return the canonical key followed by its legacy read fallback."""

    primary = project_machine_scope(project_key, machine_name)
    legacy = machine_slug(machine_name)
    return tuple(dict.fromkeys(key for key in (primary, legacy) if key))


def project_machine_identity_from_relpath(
    rel_path: Any,
) -> ProjectMachineIdentity | None:
    """Resolve one exact ``<project>/<machine>/<file>`` relative path."""

    try:
        parts = PurePosixPath(str(rel_path or "").replace("\\", "/")).parts
    except (TypeError, ValueError):
        return None
    if len(parts) != 3 or any(
        not str(part).strip() or str(part).startswith(".") for part in parts
    ):
        return None
    project_name = str(parts[0]).strip()
    machine_name = str(parts[1]).strip()
    project_key = normalize_project_key(project_name) or ""
    normalized_machine = machine_slug(machine_name)
    scope_key = project_machine_scope(project_key, machine_name)
    if not project_key or not normalized_machine or not scope_key:
        return None
    return ProjectMachineIdentity(
        project_key=project_key,
        project_name=project_name,
        machine_name=machine_name,
        machine_slug=normalized_machine,
        scope_key=scope_key,
        relative_path=PurePosixPath(*parts).as_posix(),
    )


def project_machine_identity_from_path(
    file_path: Any,
    *,
    data_dir: Any = None,
) -> ProjectMachineIdentity | None:
    """Resolve machine identity from the canonical dataset folder hierarchy."""

    root = data_dir
    if root in (None, ""):
        try:
            root = get_default_data_dir()
        except Exception:
            root = None
    if root in (None, ""):
        return None
    try:
        relative = get_measurement_relpath(str(file_path), data_dir=str(root))
    except (OSError, TypeError, ValueError):
        return None
    return project_machine_identity_from_relpath(relative)


def normalize_machine_scope(value: Any) -> str:
    """Normalize bundle/request scope to ``global`` or a machine slug."""

    text = normalize_machine_text(value)
    if text in {"", "global", "all", "*"}:
        return "global"
    if PROJECT_MACHINE_SEPARATOR in text:
        project, machine = text.split(PROJECT_MACHINE_SEPARATOR, 1)
        scoped = project_machine_scope(project, machine)
        return scoped or "global"
    return machine_slug(value) or "global"


def normalize_machine_scopes(
    values: Any,
    *,
    legacy_scope: Any = None,
) -> tuple[str, ...]:
    """Return a sorted, duplicate-free set of selected machine slugs.

    An empty tuple means global/all-machine scope. ``legacy_scope`` keeps
    older requests and bundles with one ``machine_scope`` field readable.
    """

    if isinstance(values, (list, tuple, set, frozenset)):
        candidates = values
    elif values in (None, ""):
        candidates = ()
    else:
        candidates = (values,)
    normalized = {
        scope
        for value in candidates
        if (scope := normalize_machine_scope(value))
        and scope not in {"global", MULTI_MACHINE_SCOPE}
    }
    if normalized:
        return tuple(sorted(normalized))

    legacy = normalize_machine_scope(legacy_scope)
    if legacy in {"global", MULTI_MACHINE_SCOPE}:
        return ()
    return (legacy,)


def machine_scope_key(machine_scopes: Any) -> str:
    """Return the backward-compatible single scope marker for a selection."""

    normalized = normalize_machine_scopes(machine_scopes)
    if not normalized:
        return "global"
    if len(normalized) == 1:
        return normalized[0]
    return MULTI_MACHINE_SCOPE


def bundle_machine_scopes(bundle: Mapping[str, Any] | None) -> tuple[str, ...]:
    """Read explicit multi-machine scope with a legacy single-scope fallback."""

    document = bundle if isinstance(bundle, Mapping) else {}
    return normalize_machine_scopes(
        document.get("machine_scopes"),
        legacy_scope=document.get("machine_scope"),
    )


def annotation_machine_name(payload: Mapping[str, Any] | None) -> str:
    """Extract a machine name from an annotation document.

    Current annotations store ``measurement.machine_name``. The relative
    source path fallback keeps older project/machine/file annotations usable
    without interpreting arbitrary parent directories outside that schema.
    """

    document = payload if isinstance(payload, Mapping) else {}
    measurement = document.get("measurement")
    measurement = measurement if isinstance(measurement, Mapping) else {}
    explicit = str(measurement.get("machine_name") or "").strip()
    if explicit:
        return explicit
    relative_source = str(
        measurement.get("relative_source_path") or ""
    ).replace("\\", "/")
    parts = [part for part in relative_source.split("/") if part]
    if len(parts) < 3:
        return ""
    candidate_index = -2
    if parts[candidate_index].casefold() == "raw_data" and len(parts) >= 4:
        candidate_index = -3
    return str(parts[candidate_index])


def annotation_project_key(payload: Mapping[str, Any] | None) -> str:
    """Extract the normalized project key from an annotation document."""

    document = payload if isinstance(payload, Mapping) else {}
    explicit = normalize_project_key(document.get("project_key")) or ""
    if explicit:
        return explicit
    measurement = document.get("measurement")
    measurement = measurement if isinstance(measurement, Mapping) else {}
    relative_source = str(measurement.get("relative_source_path") or "")
    identity = project_machine_identity_from_relpath(relative_source)
    return identity.project_key if identity is not None else ""


def annotation_project_id(payload: Mapping[str, Any] | None) -> str:
    """Extract the opaque project identifier from an annotation when present."""

    document = payload if isinstance(payload, Mapping) else {}
    explicit = str(document.get("project_id") or "").strip()
    if explicit:
        return explicit
    measurement = document.get("measurement")
    measurement = measurement if isinstance(measurement, Mapping) else {}
    return str(measurement.get("project_id") or "").strip()


def project_reference_from_metadata(payload: Mapping[str, Any] | None) -> str:
    """Return stable project ID with the legacy project key as fallback."""

    document = payload if isinstance(payload, Mapping) else {}
    return str(
        document.get("project_id")
        or document.get("project_key")
        or ""
    ).strip()


def annotation_project_name(payload: Mapping[str, Any] | None) -> str:
    """Extract the exact project folder name from annotation metadata."""

    document = payload if isinstance(payload, Mapping) else {}
    measurement = document.get("measurement")
    measurement = measurement if isinstance(measurement, Mapping) else {}
    identity = project_machine_identity_from_relpath(
        measurement.get("relative_source_path")
    )
    if identity is not None:
        return identity.project_name
    return str(document.get("project_name") or "").strip()


def annotation_machine_scope(payload: Mapping[str, Any] | None) -> str:
    """Return the canonical project-specific scope stored by an annotation."""

    return project_machine_scope(
        annotation_project_id(payload) or annotation_project_key(payload),
        annotation_machine_name(payload),
    )


def annotation_machine_scope_candidates(
    payload: Mapping[str, Any] | None,
) -> tuple[str, ...]:
    """Return the project scope followed by its legacy machine-only fallback.

    New selections and settings use the project-specific key.  The legacy key
    remains a read-only compatibility candidate so saved requests created
    before project-scoped identities were introduced still resolve.
    """

    machine_name = annotation_machine_name(payload)
    candidates = [
        *machine_scope_lookup_keys(annotation_project_id(payload), machine_name),
        *machine_scope_lookup_keys(annotation_project_key(payload), machine_name),
    ]
    return tuple(dict.fromkeys(candidate for candidate in candidates if candidate))


def annotation_matches_machine_scopes(
    payload: Mapping[str, Any] | None,
    machine_scopes: Any,
) -> bool:
    """Whether an annotation belongs to one of the selected machine scopes."""

    expected = set(normalize_machine_scopes(machine_scopes))
    if not expected:
        return True
    return bool(
        expected.intersection(annotation_machine_scope_candidates(payload))
    )


def project_key_from_machine_scope(value: Any) -> str:
    """Extract the project component from a canonical machine scope."""

    normalized = normalize_machine_scope(value)
    if normalized in {"global", MULTI_MACHINE_SCOPE}:
        return ""
    project, separator, _machine = normalized.partition(
        PROJECT_MACHINE_SEPARATOR
    )
    return project if separator else ""


__all__ = [
    "UNKNOWN_MACHINE_NAMES",
    "MULTI_MACHINE_SCOPE",
    "PROJECT_MACHINE_SEPARATOR",
    "ProjectMachineIdentity",
    "annotation_machine_scope_candidates",
    "annotation_matches_machine_scopes",
    "annotation_machine_scope",
    "annotation_machine_name",
    "annotation_project_id",
    "annotation_project_key",
    "annotation_project_name",
    "bundle_machine_scopes",
    "is_known_machine",
    "machine_scope_lookup_keys",
    "machine_scope_key",
    "machine_slug",
    "normalize_machine_scope",
    "normalize_machine_scopes",
    "normalize_machine_text",
    "project_machine_identity_from_path",
    "project_machine_identity_from_relpath",
    "project_key_from_machine_scope",
    "project_reference_from_metadata",
    "project_machine_scope",
]
