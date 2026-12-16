# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Learned run-time estimates for training runs.

A run spends its time in two very different phases: reading the measurements and
extracting windows, then fitting and evaluating the classifiers. Only the first
one reports progress per file, so once it finishes the user is left without any
indication for what is now the larger half of the run.

Rather than guessing from hardware, every finished run records how long it
actually needed per window on this machine. The next run multiplies those rates
by the windows it expects and can state a remaining time from the first second.
The estimate improves with every run and follows the machine it runs on.

Estimates are deliberately conservative: a run that finishes earlier than
announced is a pleasant surprise, one that overruns its own estimate is not.
"""

from __future__ import annotations

import os
from typing import Any, Mapping, Optional

from labeling_tool.atomic_io import atomic_write_json
from labeling_tool.core.data_utils import load_config_json, save_config_json
from labeling_tool.services.machine_identity import (
    machine_scope_lookup_keys,
    machine_slug,
    normalize_machine_scope,
    project_machine_scope,
)

CALIBRATION_FILENAME = "run_time_calibration.json"
CALIBRATION_SCHEMA_VERSION = 1

# Phases a run is split into for estimation purposes.
PHASE_EXTRACTION = "extraction"
PHASE_MODELLING = "modelling"
PHASES = (PHASE_EXTRACTION, PHASE_MODELLING)

# Announced times are padded by this much. Measured rates scatter with machine
# load, file sizes, and the hyperparameter candidates that happen to win, so the
# honest headline is the pessimistic one.
CONSERVATIVE_MARGIN = 1.25

# How strongly a new measurement moves the stored rate. A low weight keeps a
# single slow run (background load, cold cache) from distorting the estimate,
# while still tracking a real change such as faster feature extraction.
_LEARNING_RATE = 0.35

# Fallback rates in seconds per window, measured on an M1 Pro with the
# thirteen-feature schema. They only apply until a machine has recorded a run of
# its own, and are rounded up rather than down.
_DEFAULT_RATES = {
    PHASE_EXTRACTION: 0.0016,
    PHASE_MODELLING: 0.0015,
}


def _store() -> dict[str, Any]:
    data = load_config_json(CALIBRATION_FILENAME)
    return data if isinstance(data, dict) else {}


def _scope_lookup_keys(
    machine_name: Optional[str],
    project_key: Optional[str],
) -> tuple[str, ...]:
    """Resolve either a display name plus project or an already scoped key."""

    if not project_key and "/" in str(machine_name or ""):
        scoped = normalize_machine_scope(machine_name)
        legacy = machine_slug(scoped.rsplit("/", 1)[-1])
        return tuple(
            dict.fromkeys(
                key
                for key in (scoped, legacy)
                if key and key != "global"
            )
        )
    return machine_scope_lookup_keys(project_key, machine_name)


def _storage_scope(
    machine_name: Optional[str],
    project_key: Optional[str],
) -> str:
    if not project_key and "/" in str(machine_name or ""):
        scoped = normalize_machine_scope(machine_name)
        if scoped != "global":
            return scoped
    return project_machine_scope(project_key, machine_name)


def load_machine_rates(
    machine_name: Optional[str],
    *,
    project_key: Optional[str] = None,
) -> dict[str, float]:
    """Return the seconds-per-window rates recorded for this machine."""

    lookup_keys = _scope_lookup_keys(machine_name, project_key)
    if not lookup_keys:
        lookup_keys = ("__unknown_machine__",)
    store = _store()
    entry = next(
        (
            store[key]
            for key in lookup_keys
            if isinstance(store.get(key), Mapping)
        ),
        None,
    )
    rates = dict(_DEFAULT_RATES)
    if isinstance(entry, Mapping):
        for phase in PHASES:
            value = entry.get(f"seconds_per_window_{phase}")
            try:
                numeric = float(value)
            except (TypeError, ValueError):
                continue
            if numeric > 0.0:
                rates[phase] = numeric
    return rates


def record_phase_duration(
    machine_name: Optional[str],
    phase: str,
    *,
    seconds: float,
    windows: int,
    project_key: Optional[str] = None,
) -> None:
    """Blend one measured phase into the stored rate for this machine."""

    if phase not in PHASES or windows <= 0 or seconds <= 0.0:
        return
    scope = _storage_scope(machine_name, project_key) or "__unknown_machine__"
    measured = float(seconds) / float(windows)
    store = _store()
    entry = (
        dict(store.get(scope) or {})
        if isinstance(store.get(scope), Mapping)
        else {}
    )
    key = f"seconds_per_window_{phase}"
    previous = entry.get(key)
    try:
        previous_value = float(previous)
    except (TypeError, ValueError):
        previous_value = 0.0
    entry[key] = (
        measured
        if previous_value <= 0.0
        else (1.0 - _LEARNING_RATE) * previous_value + _LEARNING_RATE * measured
    )
    entry["runs_recorded"] = int(entry.get("runs_recorded") or 0) + 1
    entry["schema_version"] = CALIBRATION_SCHEMA_VERSION
    store[scope] = entry
    try:
        save_config_json(CALIBRATION_FILENAME, store)
    except OSError:
        # An unwritable calibration only costs a better estimate next time.
        pass


def estimate_total_seconds(
    machine_name: Optional[str],
    expected_windows: int,
    *,
    project_key: Optional[str] = None,
) -> float:
    """Conservative estimate for a complete run over ``expected_windows``."""

    if expected_windows <= 0:
        return 0.0
    rates = load_machine_rates(machine_name, project_key=project_key)
    total = sum(rates[phase] for phase in PHASES) * float(expected_windows)
    return total * CONSERVATIVE_MARGIN


def estimate_remaining_seconds(
    machine_name: Optional[str],
    *,
    windows_done: int,
    expected_windows: int,
    extraction_seconds_so_far: float,
    extraction_finished: bool = False,
    project_key: Optional[str] = None,
) -> Optional[float]:
    """Conservative remaining time for the whole run, not just the current phase.

    While windows are still being extracted the measured rate of this very run
    takes over from the stored one, which makes the estimate self-correcting on
    an unusually loaded or unusually fast machine.
    """

    if expected_windows <= 0:
        return None
    rates = load_machine_rates(machine_name, project_key=project_key)
    extraction_rate = rates[PHASE_EXTRACTION]
    if windows_done > 0 and extraction_seconds_so_far > 0.0:
        extraction_rate = extraction_seconds_so_far / float(windows_done)

    remaining_windows = max(0, int(expected_windows) - int(windows_done))
    remaining = 0.0
    if not extraction_finished:
        remaining += extraction_rate * remaining_windows
    remaining += rates[PHASE_MODELLING] * float(expected_windows)
    return remaining * CONSERVATIVE_MARGIN


def format_duration(seconds: Optional[float]) -> str:
    """Render a duration the way a waiting user reads it, rounded upwards."""

    if seconds is None or seconds < 0.0:
        return "unknown"
    total = int(seconds)
    if total < 60:
        return f"{max(1, total)}s"
    minutes = (total + 59) // 60
    if minutes < 60:
        return f"{minutes} min"
    hours, minutes = divmod(minutes, 60)
    return f"{hours} h {minutes:02d} min"


__all__ = [
    "CALIBRATION_FILENAME",
    "CONSERVATIVE_MARGIN",
    "PHASE_EXTRACTION",
    "PHASE_MODELLING",
    "estimate_remaining_seconds",
    "estimate_total_seconds",
    "format_duration",
    "load_machine_rates",
    "record_phase_duration",
]
