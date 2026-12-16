# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Stable, algorithm-neutral contracts for optional labeling-tool extensions.

The public application deliberately owns only these small data contracts. An
extension may live in another repository and may contain proprietary methods,
names, dependencies, and settings. Removing that extension must leave the
public application importable, testable, and fully usable.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Mapping


LiveLabelSourceResolver = Callable[..., "LiveLabelSourceOutput"]
EnabledPredicate = Callable[[], bool]


@dataclass(frozen=True)
class LiveLabelSourceOutput:
    """Algorithm-neutral result returned by an extension label source."""

    labels: Any
    confidence: Any | None = None
    meta: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class LiveLabelSourceProvider:
    """Descriptor and resolver for one optional, computed label source."""

    key: str
    display_name: str
    method_family: str
    resolver: LiveLabelSourceResolver
    variant: str | None = None
    version: str | None = None
    role: str = "proposal"
    sort_group: int = 100
    can_apply: bool = True
    editable_preview: bool = True
    is_enabled: EnabledPredicate | None = None

    def enabled(self) -> bool:
        """Return whether this provider should currently be visible."""

        return True if self.is_enabled is None else bool(self.is_enabled())


@dataclass(frozen=True)
class BooleanExtensionSetting:
    """One boolean setting rendered generically by the public Settings page."""

    key: str
    label: str
    description: str = ""
    default: bool = False


@dataclass(frozen=True)
class ExtensionDefinition:
    """Complete contribution of one independently distributed extension."""

    extension_id: str
    display_name: str
    version: str
    live_label_sources: tuple[LiveLabelSourceProvider, ...] = ()
    boolean_settings: tuple[BooleanExtensionSetting, ...] = ()
