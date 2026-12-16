# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Discover optional extensions without importing private code from the core.

Installed packages can expose an ``ExtensionDefinition`` through the
``labeling_tool.extensions`` entry-point group. During local development,
modules listed in ``LABEL_TOOL_EXTENSION_MODULES`` are loaded as well. A module
may export either ``get_extension()`` or an ``EXTENSION`` value.
"""

from __future__ import annotations

from importlib import import_module
from importlib import metadata
import logging
import os
import re
from typing import Any, Iterable

from labeling_tool.extensions.api import (
    BooleanExtensionSetting,
    ExtensionDefinition,
    LiveLabelSourceProvider,
)


ENTRY_POINT_GROUP = "labeling_tool.extensions"
EXTENSION_MODULES_ENV = "LABEL_TOOL_EXTENSION_MODULES"
_IDENTIFIER_RE = re.compile(r"^[a-z0-9][a-z0-9_.-]*$")
_LIVE_LABEL_SOURCE_ROLES = frozenset(
    {"reference_manual", "reference_composite", "single_method", "proposal"}
)
logger = logging.getLogger(__name__)

_EXTENSIONS: dict[str, ExtensionDefinition] = {}
_DISCOVERY_COMPLETE = False


def _validated_identifier(value: Any, *, label: str) -> str:
    normalized = str(value or "").strip()
    if normalized != normalized.lower() or not _IDENTIFIER_RE.fullmatch(normalized):
        raise ValueError(
            f"{label} must contain only lowercase letters, digits, dots, "
            "underscores, or hyphens: {value!r}"
        )
    return normalized


def _validate_extension(extension: ExtensionDefinition) -> ExtensionDefinition:
    if not isinstance(extension, ExtensionDefinition):
        raise TypeError("Extension factories must return ExtensionDefinition.")
    extension_id = _validated_identifier(
        extension.extension_id,
        label="extension_id",
    )
    if not str(extension.display_name or "").strip():
        raise ValueError("Extension display_name must not be empty.")
    if not str(extension.version or "").strip():
        raise ValueError("Extension version must not be empty.")

    source_keys: set[str] = set()
    for provider in extension.live_label_sources:
        if not isinstance(provider, LiveLabelSourceProvider):
            raise TypeError("live_label_sources must contain LiveLabelSourceProvider values.")
        key = _validated_identifier(provider.key, label="label source key")
        if not str(provider.display_name or "").strip():
            raise ValueError(f"Label source {key!r} must have a display name.")
        if not str(provider.method_family or "").strip():
            raise ValueError(f"Label source {key!r} must have a method family.")
        if str(provider.role) not in _LIVE_LABEL_SOURCE_ROLES:
            raise ValueError(
                f"Label source {key!r} has unsupported role: {provider.role!r}"
            )
        if not callable(provider.resolver):
            raise TypeError(f"Label source {key!r} resolver must be callable.")
        if key in source_keys:
            raise ValueError(f"Duplicate label source key in {extension_id!r}: {key}")
        source_keys.add(key)

    setting_keys: set[str] = set()
    for setting in extension.boolean_settings:
        if not isinstance(setting, BooleanExtensionSetting):
            raise TypeError("boolean_settings must contain BooleanExtensionSetting values.")
        key = _validated_identifier(setting.key, label="setting key")
        if not str(setting.label or "").strip():
            raise ValueError(f"Setting {key!r} must have a label.")
        if key in setting_keys:
            raise ValueError(f"Duplicate setting key in {extension_id!r}: {key}")
        setting_keys.add(key)
    return extension


def register_extension(extension: ExtensionDefinition) -> None:
    """Register one extension, refusing ambiguous identifiers and providers."""

    validated = _validate_extension(extension)
    extension_id = str(validated.extension_id).strip().lower()
    existing = _EXTENSIONS.get(extension_id)
    if existing is not None and existing != validated:
        raise ValueError(f"Extension id is already registered: {extension_id}")

    existing_provider_keys = {
        provider.key
        for registered_id, registered in _EXTENSIONS.items()
        if registered_id != extension_id
        for provider in registered.live_label_sources
    }
    conflicts = sorted(
        provider.key
        for provider in validated.live_label_sources
        if provider.key in existing_provider_keys
    )
    if conflicts:
        raise ValueError(
            "Live label source keys must be globally unique; conflicts: "
            + ", ".join(conflicts)
        )
    _EXTENSIONS[extension_id] = validated


def _definition_from_loaded(value: Any) -> ExtensionDefinition:
    candidate = value
    if hasattr(candidate, "get_extension"):
        candidate = candidate.get_extension()
    elif hasattr(candidate, "EXTENSION"):
        candidate = candidate.EXTENSION
    elif callable(candidate) and not isinstance(candidate, ExtensionDefinition):
        candidate = candidate()
    if not isinstance(candidate, ExtensionDefinition):
        raise TypeError("Extension entry point did not expose an ExtensionDefinition.")
    return candidate


def _configured_module_names() -> tuple[str, ...]:
    raw = str(os.getenv(EXTENSION_MODULES_ENV, "") or "")
    normalized = raw.replace(os.pathsep, ",")
    return tuple(
        dict.fromkeys(
            value.strip()
            for value in normalized.split(",")
            if value.strip()
        )
    )


def _entry_points() -> Iterable[Any]:
    discovered = metadata.entry_points()
    if hasattr(discovered, "select"):
        return discovered.select(group=ENTRY_POINT_GROUP)
    return discovered.get(ENTRY_POINT_GROUP, ())


def discover_extensions(*, force: bool = False) -> tuple[ExtensionDefinition, ...]:
    """Load configured extensions once; broken optional modules stay isolated."""

    global _DISCOVERY_COMPLETE
    if _DISCOVERY_COMPLETE and not force:
        return tuple(_EXTENSIONS[key] for key in sorted(_EXTENSIONS))
    if force:
        _EXTENSIONS.clear()

    candidates: list[tuple[str, Any]] = []
    for module_name in _configured_module_names():
        candidates.append((f"module {module_name}", lambda name=module_name: import_module(name)))
    try:
        for entry_point in _entry_points():
            candidates.append((f"entry point {entry_point.name}", entry_point.load))
    except Exception as exc:  # pragma: no cover - platform metadata failure
        logger.warning("Could not enumerate optional extensions: %s", exc)

    for origin, loader in candidates:
        try:
            register_extension(_definition_from_loaded(loader()))
        except Exception as exc:
            logger.warning("Ignoring invalid optional extension from %s: %s", origin, exc)
    _DISCOVERY_COMPLETE = True
    return tuple(_EXTENSIONS[key] for key in sorted(_EXTENSIONS))


def iter_extensions() -> tuple[ExtensionDefinition, ...]:
    return discover_extensions()


def get_extension(extension_id: str) -> ExtensionDefinition | None:
    discover_extensions()
    return _EXTENSIONS.get(str(extension_id or "").strip().lower())


def iter_live_label_source_providers(
    *,
    enabled_only: bool = True,
) -> tuple[LiveLabelSourceProvider, ...]:
    providers: list[LiveLabelSourceProvider] = []
    for extension in discover_extensions():
        for provider in extension.live_label_sources:
            try:
                if enabled_only and not provider.enabled():
                    continue
            except Exception as exc:
                logger.warning(
                    "Ignoring label source %s from extension %s: %s",
                    provider.key,
                    extension.extension_id,
                    exc,
                )
                continue
            providers.append(provider)
    return tuple(sorted(providers, key=lambda item: (item.sort_group, item.display_name.casefold())))


def iter_boolean_extension_settings(
) -> tuple[tuple[ExtensionDefinition, BooleanExtensionSetting], ...]:
    values = [
        (extension, setting)
        for extension in discover_extensions()
        for setting in extension.boolean_settings
    ]
    return tuple(
        sorted(
            values,
            key=lambda item: (
                item[0].display_name.casefold(),
                item[1].label.casefold(),
            ),
        )
    )


def _reset_extension_registry_for_tests() -> None:
    """Reset process-global discovery; intentionally private to production code."""

    global _DISCOVERY_COMPLETE
    _EXTENSIONS.clear()
    _DISCOVERY_COMPLETE = False


__all__ = [
    "ENTRY_POINT_GROUP",
    "EXTENSION_MODULES_ENV",
    "discover_extensions",
    "get_extension",
    "iter_boolean_extension_settings",
    "iter_extensions",
    "iter_live_label_source_providers",
    "register_extension",
]
