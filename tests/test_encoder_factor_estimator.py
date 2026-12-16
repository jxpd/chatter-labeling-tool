# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Vibration-backed encoder-factor estimator tests."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from labeling_tool.services.encoder_factor_estimator import (
    estimate_encoder_factor_from_vibration,
)


def _synthetic_harmonic_measurement(*, variable_speed: bool):
    fs = 4096.0
    duration_s = 12.0
    num_teeth = 4
    expected_factor = 0.9965
    time_s = np.arange(int(fs * duration_s), dtype=float) / fs
    if variable_speed:
        true_rpm = 1100.0 + 160.0 * time_s / duration_s
    else:
        true_rpm = np.full(time_s.shape, 1200.0, dtype=float)
    tooth_hz = true_rpm * float(num_teeth) / 60.0
    tooth_phase = 2.0 * np.pi * np.cumsum(tooth_hz) / fs

    rng = np.random.default_rng(20260718)
    signals = []
    for axis_index in range(3):
        signal = np.zeros(time_s.shape, dtype=float)
        for harmonic in range(1, 19):
            amplitude = (1.0 + 0.15 * np.sin(harmonic + axis_index)) / harmonic**0.35
            signal += amplitude * np.sin(
                float(harmonic) * tooth_phase + rng.uniform(0.0, 2.0 * np.pi)
            )
        # Strong non-commensurate components exercise rejection of structural
        # modes/chatter tones that happen to dominate individual spectra.
        signal += 2.5 * np.sin(2.0 * np.pi * 733.37 * time_s)
        signal += 1.8 * np.sin(2.0 * np.pi * 1281.4 * time_s)
        signal += rng.normal(0.0, 0.35, time_s.size)
        signals.append(signal)

    profile_times_s = np.linspace(0.0, duration_s, 300)
    if variable_speed:
        profile_true_rpm = 1100.0 + 160.0 * profile_times_s / duration_s
    else:
        profile_true_rpm = np.full(profile_times_s.shape, 1200.0, dtype=float)
    profile = {
        "center_times_s": profile_times_s,
        # The encoder currently reads too high because its applied factor is 1.
        "rotation_hz": profile_true_rpm / expected_factor / 60.0,
    }
    return fs, num_teeth, expected_factor, signals, profile


@pytest.mark.parametrize("variable_speed", [False, True])
def test_spectral_estimator_recovers_common_encoder_scale(variable_speed: bool) -> None:
    fs, num_teeth, expected_factor, signals, profile = _synthetic_harmonic_measurement(
        variable_speed=variable_speed
    )

    result = estimate_encoder_factor_from_vibration(
        signal_x=signals[0],
        signal_y=signals[1],
        signal_z=signals[2],
        fs=fs,
        num_teeth=num_teeth,
        current_sensor_factor=1.0,
        tooth_frequency_profile=profile,
        max_frequency_hz=1800.0,
    )

    assert result.available is True
    assert result.proposed_factor == pytest.approx(expected_factor, abs=3.0e-5)
    assert result.scale_ratio == pytest.approx(expected_factor, abs=3.0e-5)
    assert result.confidence in {"medium", "high"}
    assert result.harmonic_count >= 12
    assert result.axis_count == 3
    assert result.matched_peak_count > 20
    assert result.residual_rms_hz is not None
    assert result.ci95_half_width is not None


def test_spectral_estimator_rejects_signal_without_prominent_harmonics() -> None:
    signal = np.zeros(8192, dtype=float)
    profile = {
        "center_times_s": np.array([0.0, 2.0]),
        "rotation_hz": np.array([20.0, 20.0]),
    }

    result = estimate_encoder_factor_from_vibration(
        signal_x=signal,
        fs=4096.0,
        num_teeth=4,
        current_sensor_factor=1.0,
        tooth_frequency_profile=profile,
    )

    assert result.available is False
    assert result.proposed_factor is None
    assert "peak" in str(result.reason)


def test_spectral_estimator_does_not_require_nominal_rpm() -> None:
    fs, num_teeth, expected_factor, signals, profile = _synthetic_harmonic_measurement(
        variable_speed=False
    )

    result = estimate_encoder_factor_from_vibration(
        signal_x=signals[0],
        fs=fs,
        num_teeth=num_teeth,
        current_sensor_factor=0.5,
        tooth_frequency_profile=profile,
        encoder_rpm=None,
        max_frequency_hz=1800.0,
    )

    assert result.available is True
    assert result.scale_ratio == pytest.approx(expected_factor, abs=4.0e-5)
    assert result.proposed_factor == pytest.approx(0.5 * expected_factor, abs=2.0e-5)
