# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Project-local machine configuration keyed by canonical folder names.

The dataset layout makes ``<project>/<machine>/<measurement>`` authoritative.
This module stores the non-sensitive technical defaults needed to interpret a
machine folder directly inside its project.  Public exports can therefore use
anonymous names without retaining a private manufacturer-name lookup.
"""

from __future__ import annotations

from copy import deepcopy
import json
import math
from pathlib import Path
from typing import Any, Mapping
from uuid import UUID, uuid4

from labeling_tool.atomic_io import atomic_write_json
from labeling_tool.io.mat_import import normalize_mat_columns
from labeling_tool.runtime_config import normalize_project_key
from labeling_tool.services.machine_identity import machine_slug


PROJECT_MACHINE_CONFIG_FILENAME = ".label_tool_project.json"
PROJECT_MACHINE_CONFIG_SCHEMA_VERSION = 2
LEGACY_PROJECT_MACHINE_CONFIG_SCHEMA_VERSION = 1
MACHINE_DEFAULT_FIELDS = frozenset(
    {
        "sample_rate",
        "sensor_factor",
        "num_teeth",
        "rpm",
    }
)
MACHINE_OVERRIDE_FIELDS = MACHINE_DEFAULT_FIELDS
MACHINE_CAPABILITY_FIELDS = frozenset({"uses_encoder_column"})


class ProjectMachineConfigError(ValueError):
    """Raised when a project-local machine configuration is invalid."""


def normalize_project_id(value: Any) -> str:
    """Return one canonical UUID project identifier or raise an error."""

    try:
        return str(UUID(str(value or "").strip()))
    except (TypeError, ValueError, AttributeError) as exc:
        raise ProjectMachineConfigError(
            "project_id must be a valid UUID."
        ) from exc


def new_project_id() -> str:
    """Generate one opaque project identifier that is independent of its name."""

    return str(uuid4())


def _positive_number(value: Any, *, integer: bool, field: str) -> int | float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ProjectMachineConfigError(f"{field} must be numeric.") from exc
    if not math.isfinite(number) or number <= 0:
        raise ProjectMachineConfigError(f"{field} must be finite and greater than zero.")
    if integer:
        rounded = int(round(number))
        if not math.isclose(number, rounded):
            raise ProjectMachineConfigError(f"{field} must be a whole number.")
        return rounded
    return number


def normalize_machine_settings(
    raw: Any,
    *,
    field: str = "machine settings",
) -> dict[str, Any]:
    """Validate and normalize one public-safe machine settings object."""

    if raw in (None, {}):
        return {}
    if not isinstance(raw, Mapping):
        raise ProjectMachineConfigError(f"{field} must be a JSON object.")
    unknown = sorted(
        set(raw).difference(
            {
                "defaults",
                "frf_frequencies_hz",
                "measurement_overrides",
                "mat_columns",
                *MACHINE_CAPABILITY_FIELDS,
            }
        )
    )
    if unknown:
        raise ProjectMachineConfigError(
            f"{field} contains unsupported fields: {unknown!r}."
        )

    defaults_raw = raw.get("defaults") or {}
    if not isinstance(defaults_raw, Mapping):
        raise ProjectMachineConfigError(f"{field}.defaults must be a JSON object.")
    unsupported_defaults = sorted(set(defaults_raw).difference(MACHINE_DEFAULT_FIELDS))
    if unsupported_defaults:
        raise ProjectMachineConfigError(
            f"{field}.defaults contains unsupported fields: {unsupported_defaults!r}."
        )
    defaults: dict[str, Any] = {}
    for name, value in defaults_raw.items():
        defaults[name] = _positive_number(
            value,
            integer=name == "num_teeth",
            field=f"{field}.defaults.{name}",
        )

    raw_frequencies = raw.get("frf_frequencies_hz") or []
    if not isinstance(raw_frequencies, (list, tuple)):
        raise ProjectMachineConfigError(f"{field}.frf_frequencies_hz must be a list.")
    frequencies = sorted(
        {
            float(_positive_number(value, integer=False, field=f"{field}.frf_frequencies_hz"))
            for value in raw_frequencies
        }
    )

    raw_overrides = raw.get("measurement_overrides") or {}
    if not isinstance(raw_overrides, Mapping):
        raise ProjectMachineConfigError(
            f"{field}.measurement_overrides must be a JSON object."
        )
    measurement_overrides: dict[str, dict[str, int | float]] = {}
    for raw_filename, raw_values in raw_overrides.items():
        filename = str(raw_filename or "").strip()
        if (
            not filename
            or filename in {".", ".."}
            or "/" in filename
            or "\\" in filename
            or "\x00" in filename
        ):
            raise ProjectMachineConfigError(
                f"{field}.measurement_overrides contains an unsafe filename: "
                f"{filename!r}."
            )
        if not isinstance(raw_values, Mapping) or not raw_values:
            raise ProjectMachineConfigError(
                f"{field}.measurement_overrides[{filename!r}] must be a "
                "non-empty JSON object."
            )
        unsupported = sorted(set(raw_values).difference(MACHINE_OVERRIDE_FIELDS))
        if unsupported:
            raise ProjectMachineConfigError(
                f"{field}.measurement_overrides[{filename!r}] contains "
                f"unsupported fields: {unsupported!r}."
            )
        measurement_overrides[filename] = {
            name: _positive_number(
                value,
                integer=name == "num_teeth",
                field=(
                    f"{field}.measurement_overrides[{filename!r}].{name}"
                ),
            )
            for name, value in raw_values.items()
        }

    result: dict[str, Any] = {}
    for capability in sorted(MACHINE_CAPABILITY_FIELDS):
        if capability not in raw:
            continue
        value = raw[capability]
        if not isinstance(value, bool):
            raise ProjectMachineConfigError(
                f"{field}.{capability} must be true or false."
            )
        result[capability] = value
    if "mat_columns" in raw:
        try:
            result["mat_columns"] = normalize_mat_columns(raw["mat_columns"])
        except ValueError as exc:
            raise ProjectMachineConfigError(f"{field}.mat_columns: {exc}") from exc
    if defaults:
        result["defaults"] = defaults
    if frequencies:
        result["frf_frequencies_hz"] = frequencies
    if measurement_overrides:
        result["measurement_overrides"] = {
            name: measurement_overrides[name]
            for name in sorted(measurement_overrides, key=str.casefold)
        }
    return result


def build_project_machine_config(
    *,
    project_name: str,
    machine_settings: Mapping[str, Any],
    project_id: str | None = None,
) -> dict[str, Any]:
    """Build a validated project configuration from exact folder names."""

    display_name = str(project_name or "").strip()
    project_key = normalize_project_key(display_name) or ""
    if not display_name or not project_key:
        raise ProjectMachineConfigError("project_name must be a valid folder name.")
    if not isinstance(machine_settings, Mapping):
        raise ProjectMachineConfigError("machine_settings must be a JSON object.")
    stable_project_id = normalize_project_id(project_id or new_project_id())

    normalized_machines: dict[str, dict[str, Any]] = {}
    seen_slugs: dict[str, str] = {}
    for raw_name, raw_settings in machine_settings.items():
        machine_name = str(raw_name or "").strip()
        if (
            not machine_name
            or machine_name in {".", ".."}
            or "/" in machine_name
            or "\\" in machine_name
            or "\x00" in machine_name
        ):
            raise ProjectMachineConfigError(
                f"Machine folder name must be one safe path component, got {machine_name!r}."
            )
        slug = machine_slug(machine_name)
        if not slug:
            raise ProjectMachineConfigError(
                f"Machine folder {machine_name!r} is not identifiable."
            )
        previous = seen_slugs.get(slug)
        if previous is not None:
            raise ProjectMachineConfigError(
                f"Machine folders {previous!r} and {machine_name!r} normalize to the same key."
            )
        seen_slugs[slug] = machine_name
        normalized_machines[machine_name] = normalize_machine_settings(
            raw_settings,
            field=f"machines[{machine_name!r}]",
        )

    return {
        "schema_version": PROJECT_MACHINE_CONFIG_SCHEMA_VERSION,
        "project_id": stable_project_id,
        "project_key": project_key,
        "project_name": display_name,
        "machines": {
            name: normalized_machines[name]
            for name in sorted(normalized_machines, key=str.casefold)
        },
    }


def validate_project_machine_config(
    raw: Any,
    *,
    expected_project_name: str | None = None,
) -> dict[str, Any]:
    """Return one canonical configuration or raise a descriptive error."""

    if not isinstance(raw, Mapping):
        raise ProjectMachineConfigError("Project machine configuration must be a JSON object.")
    try:
        schema_version = int(raw.get("schema_version") or 0)
    except (TypeError, ValueError) as exc:
        raise ProjectMachineConfigError(
            "Project machine configuration schema_version must be an integer."
        ) from exc
    if schema_version not in {
        LEGACY_PROJECT_MACHINE_CONFIG_SCHEMA_VERSION,
        PROJECT_MACHINE_CONFIG_SCHEMA_VERSION,
    }:
        raise ProjectMachineConfigError(
            f"Unsupported project machine configuration schema: {raw.get('schema_version')!r}."
        )
    project_name = str(raw.get("project_name") or expected_project_name or "").strip()
    if expected_project_name is not None and project_name != str(expected_project_name).strip():
        raise ProjectMachineConfigError(
            f"Configuration project_name={project_name!r} does not match folder "
            f"{str(expected_project_name).strip()!r}."
        )
    canonical = build_project_machine_config(
        project_name=project_name,
        machine_settings=raw.get("machines") or {},
        project_id=(
            raw.get("project_id")
            if schema_version == PROJECT_MACHINE_CONFIG_SCHEMA_VERSION
            else "00000000-0000-0000-0000-000000000000"
        ),
    )
    stored_key = normalize_project_key(raw.get("project_key")) or ""
    if stored_key and stored_key != canonical["project_key"]:
        raise ProjectMachineConfigError(
            f"Configuration project_key={stored_key!r} does not match "
            f"{canonical['project_key']!r}."
        )
    if schema_version == LEGACY_PROJECT_MACHINE_CONFIG_SCHEMA_VERSION:
        canonical["schema_version"] = LEGACY_PROJECT_MACHINE_CONFIG_SCHEMA_VERSION
        canonical.pop("project_id", None)
    return canonical


def project_machine_config_path(project_dir: str | Path) -> Path:
    """Return the hidden configuration path for one project directory."""

    return Path(project_dir).expanduser().resolve(strict=False) / PROJECT_MACHINE_CONFIG_FILENAME


def load_project_machine_config(project_dir: str | Path) -> dict[str, Any] | None:
    """Load and validate a project-local configuration when it exists."""

    project_path = Path(project_dir).expanduser().resolve(strict=False)
    config_path = project_machine_config_path(project_path)
    if not config_path.is_file():
        return None
    try:
        raw = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ProjectMachineConfigError(
            f"Project machine configuration is unreadable: {exc}"
        ) from exc
    return validate_project_machine_config(raw, expected_project_name=project_path.name)


def write_project_machine_config(
    project_dir: str | Path,
    payload: Mapping[str, Any],
    *,
    overwrite: bool = False,
) -> Path:
    """Atomically write one validated project configuration."""

    project_path = Path(project_dir).expanduser().resolve(strict=False)
    if not project_path.is_dir():
        raise ProjectMachineConfigError(f"Project directory does not exist: {project_path}")
    config_path = project_machine_config_path(project_path)
    if config_path.exists() and not overwrite:
        raise ProjectMachineConfigError(
            f"Project machine configuration already exists: {config_path}"
        )
    canonical = validate_project_machine_config(payload, expected_project_name=project_path.name)
    if canonical.get("schema_version") != PROJECT_MACHINE_CONFIG_SCHEMA_VERSION:
        raise ProjectMachineConfigError(
            "Legacy project configuration must be upgraded before it is written."
        )
    atomic_write_json(config_path, canonical, sort_keys=False)
    return config_path


def ensure_project_machine_config(
    project_dir: str | Path,
    *,
    machine_names: list[str] | tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Create or upgrade the project configuration and return schema version 2.

    The generated ``project_id`` is written exactly once. Subsequent calls keep
    it unchanged, so renaming or moving the project cannot change its identity.
    """

    project_path = Path(project_dir).expanduser().resolve(strict=False)
    if not project_path.is_dir():
        raise ProjectMachineConfigError(
            f"Project directory does not exist: {project_path}"
        )
    config_path = project_machine_config_path(project_path)
    if config_path.is_file():
        payload = load_project_machine_config(project_path)
        if payload is None:
            raise ProjectMachineConfigError(
                f"Project machine configuration is missing: {config_path}"
            )
        if payload.get("schema_version") == PROJECT_MACHINE_CONFIG_SCHEMA_VERSION:
            return payload
        upgraded = build_project_machine_config(
            project_name=project_path.name,
            project_id=new_project_id(),
            machine_settings=payload.get("machines") or {},
        )
        atomic_write_json(config_path, upgraded, sort_keys=False, backup=True)
        return upgraded

    discovered_names = machine_names
    if discovered_names is None:
        discovered_names = [
            child.name
            for child in sorted(project_path.iterdir(), key=lambda item: item.name.casefold())
            if child.is_dir() and not child.name.startswith(".")
        ]
    created = build_project_machine_config(
        project_name=project_path.name,
        project_id=new_project_id(),
        machine_settings={str(name): {} for name in discovered_names},
    )
    atomic_write_json(config_path, created, sort_keys=False)
    return created


def rewrite_project_machine_config_identity(
    project_dir: str | Path,
    *,
    project_name: str,
) -> dict[str, Any]:
    """Update mutable project naming fields while preserving ``project_id``."""

    project_path = Path(project_dir).expanduser().resolve(strict=False)
    config_path = project_machine_config_path(project_path)
    if not config_path.is_file():
        raise ProjectMachineConfigError(
            f"Project machine configuration is missing: {config_path}"
        )
    try:
        raw = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ProjectMachineConfigError(
            f"Project machine configuration is unreadable: {exc}"
        ) from exc
    canonical = validate_project_machine_config(raw)
    if canonical.get("schema_version") != PROJECT_MACHINE_CONFIG_SCHEMA_VERSION:
        raise ProjectMachineConfigError(
            "Project machine configuration must be upgraded before renaming."
        )
    renamed = build_project_machine_config(
        project_name=project_name,
        project_id=str(canonical["project_id"]),
        machine_settings=canonical.get("machines") or {},
    )
    atomic_write_json(config_path, renamed, sort_keys=False, backup=True)
    return renamed


def machine_settings_for_project_folder(
    *,
    data_dir: str | Path,
    project_name: str,
    machine_name: str,
) -> dict[str, Any]:
    """Return a defensive copy of one folder-addressed machine settings entry."""

    project_dir = Path(data_dir).expanduser().resolve(strict=False) / str(project_name)
    payload = load_project_machine_config(project_dir)
    if payload is None:
        return {}
    settings = (payload.get("machines") or {}).get(str(machine_name))
    return deepcopy(settings) if isinstance(settings, Mapping) else {}


__all__ = [
    "MACHINE_DEFAULT_FIELDS",
    "MACHINE_CAPABILITY_FIELDS",
    "MACHINE_OVERRIDE_FIELDS",
    "PROJECT_MACHINE_CONFIG_FILENAME",
    "PROJECT_MACHINE_CONFIG_SCHEMA_VERSION",
    "LEGACY_PROJECT_MACHINE_CONFIG_SCHEMA_VERSION",
    "ProjectMachineConfigError",
    "build_project_machine_config",
    "ensure_project_machine_config",
    "load_project_machine_config",
    "machine_settings_for_project_folder",
    "new_project_id",
    "normalize_project_id",
    "normalize_machine_settings",
    "project_machine_config_path",
    "rewrite_project_machine_config_identity",
    "validate_project_machine_config",
    "write_project_machine_config",
]
