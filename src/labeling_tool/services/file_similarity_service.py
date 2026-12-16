# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Transparent file-level compatibility checks for reference browsing.

The labeling data contains only a small set of consistently available cutting
parameters.  This module therefore deliberately implements a compatibility
filter instead of an opaque numerical similarity score:

* the machine must match;
* RPM, tooth count, and axial depth exclude a candidate only when both files
  provide usable, contradictory values;
* missing optional values weaken the evidence but do not invent a mismatch.

The returned evidence is suitable for user-facing explanations and can later
be extended without coupling the matching rules to the Qt files page.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

from labeling_tool.services.machine_identity import (
    UNKNOWN_MACHINE_NAMES,
    normalize_machine_text,
)


RPM_RELATIVE_TOLERANCE = 0.05
AXIAL_DEPTH_RELATIVE_TOLERANCE = 0.10
AXIAL_DEPTH_ABSOLUTE_TOLERANCE_MM = 0.10

_NON_DISCRIMINATING_RPM_SOURCES = {
    "default",
    "machine default",
    "machine_default",
}


@dataclass(frozen=True)
class FileConditionSignature:
    """Available file-level conditions and their provenance.

    Provenance means the origin of a value, for example an encoder estimate,
    a filename, or a machine default.  A machine-default RPM is retained for
    display but is not used to claim that two files have matching conditions.
    """

    file_path: str
    machine: str
    machine_source: str | None
    rpm: float | None
    rpm_source: str | None
    num_teeth: int | None
    num_teeth_source: str | None
    axial_depth_mm: float | None
    axial_depth_source: str | None

    @property
    def has_known_machine(self) -> bool:
        return normalize_machine_text(self.machine) not in UNKNOWN_MACHINE_NAMES


@dataclass(frozen=True)
class FileCompatibilityResult:
    """Explain whether a candidate is compatible with one anchor file."""

    compatible: bool
    grade: str
    matched_fields: tuple[str, ...]
    missing_fields: tuple[str, ...]
    conflicting_fields: tuple[str, ...]


def _finite_float(value: Any) -> float | None:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    return numeric if math.isfinite(numeric) else None


def _positive_float(value: Any) -> float | None:
    numeric = _finite_float(value)
    return numeric if numeric is not None and numeric > 0 else None


def _positive_int(value: Any) -> int | None:
    numeric = _positive_float(value)
    if numeric is None or not float(numeric).is_integer():
        return None
    return int(numeric)


def _normalized_text(value: Any) -> str:
    return str(value or "").strip().casefold()


def _first_positive(*values: Any) -> float | None:
    for value in values:
        numeric = _positive_float(value)
        if numeric is not None:
            return numeric
    return None


def _usable_nominal_rpm(metadata: dict, scan_entry: dict) -> tuple[float | None, str | None]:
    if bool(scan_entry.get("rpm_encoder_ok")):
        encoder_rpm = _positive_float(scan_entry.get("rpm_encoder_mean"))
        if encoder_rpm is not None:
            return encoder_rpm, "Encoder estimate"

    source = str(metadata.get("rpm_source") or "").strip() or None
    if _normalized_text(source) in _NON_DISCRIMINATING_RPM_SOURCES:
        return None, source
    rpm = _first_positive(metadata.get("rpm"), scan_entry.get("rpm"))
    return rpm, source or ("Resolved metadata" if rpm is not None else None)


def build_file_condition_signature(
    file_path: str,
    *,
    machine_name: str | None,
    metadata: dict | None,
    scan_entry: dict | None,
) -> FileConditionSignature:
    """Build the conservative condition signature used by the Files page."""

    meta = dict(metadata or {})
    entry = dict(scan_entry or {})
    rpm, rpm_source = _usable_nominal_rpm(meta, entry)
    num_teeth = _positive_int(meta.get("num_teeth"))
    if num_teeth is None:
        num_teeth = _positive_int(entry.get("num_teeth"))

    return FileConditionSignature(
        file_path=str(file_path),
        machine=str(machine_name or meta.get("machine") or "Unknown"),
        machine_source=str(meta.get("machine_source") or "").strip() or None,
        rpm=rpm,
        rpm_source=rpm_source,
        num_teeth=num_teeth,
        num_teeth_source=str(meta.get("teeth_source") or "").strip() or None,
        axial_depth_mm=_positive_float(meta.get("ap")),
        axial_depth_source=str(meta.get("ap_source") or "").strip() or None,
    )


def _relative_values_match(first: float, second: float, tolerance: float) -> bool:
    scale = max(abs(float(first)), abs(float(second)))
    if scale <= 0:
        return math.isclose(float(first), float(second))
    return abs(float(first) - float(second)) <= float(tolerance) * scale


def compare_file_conditions(
    anchor: FileConditionSignature,
    candidate: FileConditionSignature,
) -> FileCompatibilityResult:
    """Return a non-contradiction compatibility decision with evidence."""

    matched: list[str] = []
    missing: list[str] = []
    conflicts: list[str] = []

    anchor_machine = _normalized_text(anchor.machine)
    candidate_machine = _normalized_text(candidate.machine)
    if (
        anchor_machine in UNKNOWN_MACHINE_NAMES
        or candidate_machine in UNKNOWN_MACHINE_NAMES
        or anchor_machine != candidate_machine
    ):
        conflicts.append("machine")
    else:
        matched.append("machine")

    if anchor.rpm is None or candidate.rpm is None:
        missing.append("rpm")
    elif _relative_values_match(anchor.rpm, candidate.rpm, RPM_RELATIVE_TOLERANCE):
        matched.append("rpm")
    else:
        conflicts.append("rpm")

    if anchor.num_teeth is None or candidate.num_teeth is None:
        missing.append("num_teeth")
    elif int(anchor.num_teeth) == int(candidate.num_teeth):
        matched.append("num_teeth")
    else:
        conflicts.append("num_teeth")

    if anchor.axial_depth_mm is None or candidate.axial_depth_mm is None:
        missing.append("axial_depth")
    else:
        tolerance = max(
            AXIAL_DEPTH_ABSOLUTE_TOLERANCE_MM,
            AXIAL_DEPTH_RELATIVE_TOLERANCE
            * max(abs(anchor.axial_depth_mm), abs(candidate.axial_depth_mm)),
        )
        if abs(anchor.axial_depth_mm - candidate.axial_depth_mm) <= tolerance:
            matched.append("axial_depth")
        else:
            conflicts.append("axial_depth")

    compatible = not conflicts
    discriminating_matches = len([field for field in matched if field != "machine"])
    if not compatible:
        grade = "excluded"
    elif discriminating_matches >= 2:
        grade = "verified"
    elif discriminating_matches == 1:
        grade = "partial"
    else:
        grade = "machine_only"

    return FileCompatibilityResult(
        compatible=compatible,
        grade=grade,
        matched_fields=tuple(matched),
        missing_fields=tuple(missing),
        conflicting_fields=tuple(conflicts),
    )


__all__ = [
    "AXIAL_DEPTH_ABSOLUTE_TOLERANCE_MM",
    "AXIAL_DEPTH_RELATIVE_TOLERANCE",
    "FileCompatibilityResult",
    "FileConditionSignature",
    "RPM_RELATIVE_TOLERANCE",
    "build_file_condition_signature",
    "compare_file_conditions",
]
