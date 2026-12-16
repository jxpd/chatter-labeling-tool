# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Resolve spindle RPM and tooth count for ML training measurements.

The ML training and audit paths need a spindle RPM (to size the feature window
in :func:`compute_window_params`) and a tooth count (for tooth-synchronous
features). Historically these were read only from the filename, so a file whose
name lacked them was skipped even when better sources existed.

This module resolves both values from, in order of precedence:

RPM
    1. encoder-derived speed (measured, handles varying speed)
    2. explicit per-file override (``RPM_OVERRIDES`` via ``get_spindle_speed``)
    3. nominal metadata (annotation ``spindle_rpm`` / filename)
    4. per-machine default (``machine_defaults.json``)

Tooth count (the encoder cannot supply it -- it is a tool property)
    1. cutter database / per-machine default (``get_number_of_teeth``)
    2. filename fallback

Nothing is guessed: if a value cannot be resolved it stays ``None`` and the
caller skips the file. The chosen source is reported so it can be recorded in
the dataset manifest.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import numpy as np

from labeling_tool.core.data_utils import (
    build_angle_batch_plan,
    get_number_of_teeth,
    get_spindle_speed,
)

# Encoder samples slower than this are treated as non-rotating (stall, air, or
# spin-up/-down) and excluded from the representative-speed estimate.
_MIN_PLAUSIBLE_RPM = 10.0
# Require at least this many rotating samples before trusting the encoder.
_MIN_ENCODER_SPEED_SAMPLES = 64

# ``get_spindle_speed`` / ``get_number_of_teeth`` return human-readable source
# labels; map them to compact manifest tokens.
_SOURCE_TOKENS = {
    "JSON": "override",
    "Machine default": "machine_default",
    "Default": "filename",
    "encoder": "encoder",
    "nominal": "nominal",
}


@dataclass(frozen=True)
class MeasurementResolution:
    """Resolved measurement metadata and the source each value came from."""

    rpm: Optional[float]
    num_teeth: Optional[int]
    rpm_source: Optional[str]
    num_teeth_source: Optional[str]

    @property
    def is_complete(self) -> bool:
        return (
            self.rpm is not None
            and self.rpm > 0
            and self.num_teeth is not None
            and int(self.num_teeth) > 0
        )

    def missing_fields(self) -> tuple[str, ...]:
        missing = []
        if self.rpm is None or self.rpm <= 0:
            missing.append("RPM")
        if self.num_teeth is None or int(self.num_teeth) <= 0:
            missing.append("tooth count")
        return tuple(missing)


def _normalize_source(source: Any) -> Optional[str]:
    if source is None:
        return None
    return _SOURCE_TOKENS.get(str(source), str(source))


def _first_positive(*values: Any) -> Optional[float]:
    for value in values:
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if number > 0:
            return number
    return None


def _unwrap_angles_deg(angles_deg) -> np.ndarray:
    """Unwrap wrapped spindle angles that are stored in degrees."""
    arr = np.asarray(angles_deg, dtype=float).ravel()
    if arr.size == 0:
        return arr.copy()
    return np.rad2deg(np.unwrap(np.deg2rad(arr)))


def estimate_instantaneous_speed_rpm_from_angles(angles_deg, fs: float) -> np.ndarray:
    """Estimate instantaneous spindle speed from wrapped encoder angles.

    The derivative is intentionally computed on the unwrapped angle trace.
    This avoids artificial speed spikes at each 360 degree wrap.
    """
    arr = np.asarray(angles_deg, dtype=float).ravel()
    if arr.size < 2 or fs is None or fs <= 0:
        return np.zeros(0, dtype=float)

    unwrapped_deg = _unwrap_angles_deg(arr)
    angular_speed_deg_s = np.gradient(unwrapped_deg, 1.0 / float(fs))
    return angular_speed_deg_s / 6.0


def encoder_rpm_from_batch_plan(batch_plan: Any, fs: Optional[float]) -> Optional[float]:
    """Representative spindle RPM from an already-built angle batch plan.

    Returns ``None`` unless the plan came from a real encoder signal, so the
    caller never gets an rpm that was itself reconstructed from a nominal rpm (a
    circular estimate). Accepting a pre-built plan lets a caller that already
    built one (e.g. for encoder features) avoid a second encoder pass.
    """
    if batch_plan is None or fs is None or float(fs) <= 0:
        return None
    if not str(batch_plan.get("source") or "").startswith("encoder"):
        return None
    angles = batch_plan.get("wrapped_angles")
    if angles is None:
        return None

    speed = estimate_instantaneous_speed_rpm_from_angles(angles, float(fs))
    speed = np.asarray(speed, dtype=float)
    speed = speed[np.isfinite(speed)]
    # Use the magnitude so a reversed encoder sign does not cancel the median.
    speed = np.abs(speed)
    speed = speed[speed >= _MIN_PLAUSIBLE_RPM]
    if speed.size < _MIN_ENCODER_SPEED_SAMPLES:
        return None
    rpm = float(np.median(speed))
    if not np.isfinite(rpm) or rpm <= 0:
        return None
    return rpm


def resolve_inference_rpm(
    *,
    nominal_rpm: Optional[float],
    fs: Optional[float],
    encoder_angles: Any = None,
    encoder_source: Optional[str] = None,
    tooth_frequency_profile: Any = None,
) -> tuple[Optional[float], Optional[str]]:
    """Resolve inference RPM, preferring measured encoder speed.

    Keeping this decision in one place ensures that prediction window sizing,
    feature extraction, gating, boundary refinement, and feature-cache keys all
    use the same authoritative speed.  A tooth-frequency profile is a secondary
    measured source for older documents that did not retain the angle track.
    """

    encoder_rpm = encoder_rpm_from_batch_plan(
        {
            "source": encoder_source,
            "wrapped_angles": encoder_angles,
        },
        fs,
    )
    if encoder_rpm is not None:
        return float(encoder_rpm), "encoder"

    profile = (
        tooth_frequency_profile
        if isinstance(tooth_frequency_profile, dict)
        else {}
    )
    profile_source = str(profile.get("source") or "").strip().lower()
    rotation_hz = profile.get("rotation_hz")
    if profile_source.startswith("encoder") and rotation_hz is not None:
        values = np.asarray(rotation_hz, dtype=float).ravel()
        values = values[np.isfinite(values)]
        values = np.abs(values)
        values = values[values * 60.0 >= _MIN_PLAUSIBLE_RPM]
        if values.size >= _MIN_ENCODER_SPEED_SAMPLES:
            profile_rpm = float(np.median(values) * 60.0)
            if np.isfinite(profile_rpm) and profile_rpm > 0:
                return profile_rpm, "encoder_profile"

    nominal = _first_positive(nominal_rpm)
    if nominal is not None:
        return float(nominal), "nominal"
    return None, None


def estimate_encoder_rpm(
    data_mat: Any,
    machine: str,
    filename: str,
    fs: Optional[float],
) -> Optional[float]:
    """Build the encoder angle plan and derive a representative RPM, or ``None``.

    Convenience wrapper around :func:`encoder_rpm_from_batch_plan` for callers
    without a pre-built plan. ``rpm=None`` is passed on purpose so the angles
    come only from a real encoder signal.
    """
    if fs is None or float(fs) <= 0:
        return None
    try:
        batch_plan = build_angle_batch_plan(
            data_mat, machine, filename, float(fs), rpm=None
        )
    except Exception:
        return None
    return encoder_rpm_from_batch_plan(batch_plan, fs)


def resolve_rpm_and_teeth(
    *,
    machine: str,
    filename: str,
    encoder_rpm: Optional[float] = None,
    nominal_rpm: Optional[float] = None,
    filename_rpm: Optional[float] = None,
    filename_num_teeth: Optional[int] = None,
    project_key: str | None = None,
    project_settings: dict | None = None,
) -> MeasurementResolution:
    """Resolve RPM and tooth count with encoder and machine-default fallbacks.

    ``encoder_rpm`` is the speed already measured from the encoder (``None`` when
    no encoder is present) -- the caller builds the encoder plan once and passes
    the result here. ``nominal_rpm`` is the annotation's nominal spindle speed;
    ``filename_rpm``/``filename_num_teeth`` come from the measurement metadata.
    """

    nominal = _first_positive(nominal_rpm, filename_rpm)
    has_encoder_rpm = encoder_rpm is not None and float(encoder_rpm) > 0

    if has_encoder_rpm:
        # A real, sufficiently populated encoder trace is the authoritative
        # measurement. Overrides and nominal metadata remain fallbacks for
        # measurements without usable encoder speed.
        rpm, rpm_source = float(encoder_rpm), "encoder"
    else:
        # Without encoder evidence, preserve the established explicit
        # override > nominal > machine-default cascade.
        rpm, rpm_source = get_spindle_speed(
            machine,
            filename,
            default_rpm=nominal,
            default_source="nominal",
            return_source=True,
            project_key=project_key,
            project_settings=project_settings,
        )

    num_teeth, teeth_source = get_number_of_teeth(
        machine,
        filename,
        default_teeth=filename_num_teeth,
        return_source=True,
        project_key=project_key,
        project_settings=project_settings,
    )

    rpm_value = float(rpm) if rpm is not None and float(rpm) > 0 else None
    teeth_value = (
        int(num_teeth) if num_teeth is not None and int(num_teeth) > 0 else None
    )
    return MeasurementResolution(
        rpm=rpm_value,
        num_teeth=teeth_value,
        rpm_source=_normalize_source(rpm_source) if rpm_value is not None else None,
        num_teeth_source=(
            _normalize_source(teeth_source) if teeth_value is not None else None
        ),
    )
