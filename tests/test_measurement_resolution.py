# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Tests for RPM/tooth-count resolution used by ML training and the audit.

Covers the precedence encoder > override > nominal > machine default for RPM,
the machine-default/filename cascade for tooth count, and the encoder-speed
estimate. The tooth-count test uses an explicit project setting.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from labeling_tool.ml import measurement_resolution
from labeling_tool.ml.measurement_resolution import (
    encoder_rpm_from_batch_plan,
    estimate_encoder_rpm,
    resolve_inference_rpm,
    resolve_rpm_and_teeth,
)

_UNKNOWN_MACHINE = "No Such Machine 9000"


def _angle_ramp(rpm: float, fs: float, n: int) -> np.ndarray:
    """Wrapped encoder angle for a constant ``rpm``: 6*rpm degrees per second."""
    t = np.arange(n) / fs
    return np.mod(6.0 * rpm * t, 360.0)


def test_encoder_rpm_beats_nominal_metadata() -> None:
    result = resolve_rpm_and_teeth(
        machine=_UNKNOWN_MACHINE,
        filename="run.mat",
        encoder_rpm=2800.0,
        nominal_rpm=3_000.0,
        filename_num_teeth=4,
    )

    assert result.rpm == 2800.0
    assert result.rpm_source == "encoder"
    assert result.num_teeth == 4
    assert result.is_complete


def test_encoder_rpm_bypasses_configured_rpm_override(monkeypatch) -> None:
    monkeypatch.setattr(
        measurement_resolution,
        "get_spindle_speed",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("override lookup must not replace encoder RPM")
        ),
    )

    result = resolve_rpm_and_teeth(
        machine=_UNKNOWN_MACHINE,
        filename="run.mat",
        encoder_rpm=2_800.0,
        nominal_rpm=3_500.0,
        filename_num_teeth=4,
    )

    assert result.rpm == 2_800.0
    assert result.rpm_source == "encoder"


def test_inference_encoder_rpm_beats_nominal_metadata() -> None:
    fs = 25_000.0
    encoder_angles = _angle_ramp(2_800.0, fs, 5_000)

    rpm, source = resolve_inference_rpm(
        nominal_rpm=3_500.0,
        fs=fs,
        encoder_angles=encoder_angles,
        encoder_source="encoder",
    )

    assert rpm is not None
    assert abs(rpm - 2_800.0) < 1.0
    assert source == "encoder"


def test_inference_nominal_rpm_is_fallback_without_real_encoder() -> None:
    rpm, source = resolve_inference_rpm(
        nominal_rpm=3_500.0,
        fs=25_000.0,
        encoder_angles=_angle_ramp(2_800.0, 25_000.0, 5_000),
        encoder_source="reconstructed_rpm",
    )

    assert rpm == 3_500.0
    assert source == "nominal"


def test_falls_back_to_nominal_without_encoder() -> None:
    result = resolve_rpm_and_teeth(
        machine=_UNKNOWN_MACHINE,
        filename="run.mat",
        encoder_rpm=None,
        nominal_rpm=3_000.0,
        filename_num_teeth=4,
    )

    assert result.rpm == 3_000.0
    assert result.rpm_source == "nominal"


def test_tooth_count_comes_from_user_machine_default() -> None:
    result = resolve_rpm_and_teeth(
        machine="Example Mill One",
        filename="label_example-mill-one__10.mat",
        encoder_rpm=None,
        nominal_rpm=2_800.0,
        filename_num_teeth=None,
        project_settings={"defaults": {"num_teeth": 3}},
    )

    assert result.num_teeth == 3
    assert result.num_teeth_source == "machine_default"
    assert result.is_complete


def test_tooth_count_filename_fallback() -> None:
    result = resolve_rpm_and_teeth(
        machine=_UNKNOWN_MACHINE,
        filename="run.mat",
        encoder_rpm=None,
        nominal_rpm=2_800.0,
        filename_num_teeth=5,
    )

    assert result.num_teeth == 5
    assert result.num_teeth_source == "filename"


def test_incomplete_when_nothing_resolves() -> None:
    result = resolve_rpm_and_teeth(
        machine=_UNKNOWN_MACHINE,
        filename="run.mat",
        encoder_rpm=None,
        nominal_rpm=None,
        filename_rpm=None,
        filename_num_teeth=None,
    )

    assert result.rpm is None
    assert result.num_teeth is None
    assert not result.is_complete
    assert result.missing_fields() == ("RPM", "tooth count")


def test_encoder_rpm_from_batch_plan_angle_ramp() -> None:
    fs = 25_000.0
    rpm = 2_800.0
    plan = {"source": "encoder", "wrapped_angles": _angle_ramp(rpm, fs, 5_000)}

    estimated = encoder_rpm_from_batch_plan(plan, fs)

    assert estimated is not None
    assert abs(estimated - rpm) < 1.0


def test_encoder_rpm_from_batch_plan_none_without_encoder_source() -> None:
    # A plan reconstructed from a nominal rpm must not feed the estimate back in.
    plan = {
        "source": "reconstructed_rpm",
        "wrapped_angles": _angle_ramp(2_800.0, 25_000.0, 5_000),
    }
    assert encoder_rpm_from_batch_plan(plan, 25_000.0) is None
    assert encoder_rpm_from_batch_plan(None, 25_000.0) is None


def test_estimate_encoder_rpm_builds_and_delegates(monkeypatch) -> None:
    fs = 25_000.0
    rpm = 2_800.0
    monkeypatch.setattr(
        measurement_resolution,
        "build_angle_batch_plan",
        lambda *a, **k: {"source": "encoder", "wrapped_angles": _angle_ramp(rpm, fs, 5_000)},
    )

    estimated = estimate_encoder_rpm(np.zeros((5_000, 2)), _UNKNOWN_MACHINE, "run.mat", fs)

    assert estimated is not None
    assert abs(estimated - rpm) < 1.0
