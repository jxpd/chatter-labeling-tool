# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Regression tests for the real-input FFT optimization."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.fft import fft, fftfreq


PROJECT_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from labeling_tool.core.signal_processing import calculate_fft


def _legacy_fft(signal: np.ndarray, fs: float):
    count = len(signal)
    amplitudes = 2.0 / count * np.abs(fft(signal))
    return fftfreq(count, 1.0 / fs)[: count // 2], amplitudes[: count // 2]


def test_real_fft_matches_legacy_positive_spectrum_for_even_and_odd_lengths() -> None:
    rng = np.random.default_rng(42)
    for count in (255, 256, 1023, 1024):
        signal = rng.standard_normal(count)
        expected_frequencies, expected_amplitudes = _legacy_fft(signal, 4096.0)
        frequencies, amplitudes = calculate_fft(signal, 4096.0)

        assert np.array_equal(frequencies, expected_frequencies)
        assert np.allclose(amplitudes, expected_amplitudes, rtol=1e-12, atol=1e-12)
