# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Basic segment statistics and helpers used by orbit plots."""

from __future__ import annotations

import numpy as np

from labeling_tool.services.frequency_guide_service import summarize_rotation_profile_for_range


def _center_orbit_components(signal_x, signal_y, signal_z=None):
    x_arr = np.asarray(signal_x, dtype=float).ravel()
    y_arr = np.asarray(signal_y, dtype=float).ravel()
    z_arr = None if signal_z is None else np.asarray(signal_z, dtype=float).ravel()

    center_x = float(np.mean(x_arr)) if x_arr.size else 0.0
    center_y = float(np.mean(y_arr)) if y_arr.size else 0.0
    center_z = float(np.mean(z_arr)) if z_arr is not None and z_arr.size else 0.0

    centered_x = x_arr - center_x
    centered_y = y_arr - center_y
    centered_z = None if z_arr is None else (z_arr - center_z)
    return centered_x, centered_y, centered_z, (center_x, center_y, center_z)


def _fourier_smooth_trajectory(avg_x, avg_y, max_harmonics=5):
    """Create a smooth orbit reference from the average trajectory."""
    n = len(avg_x)
    fft_x = np.fft.fft(avg_x)
    fft_y = np.fft.fft(avg_y)

    mask = np.zeros(n, dtype=complex)
    keep = min(max_harmonics + 1, n // 2)
    mask[:keep] = 1.0
    mask[-keep + 1 :] = 1.0

    smooth_x = np.real(np.fft.ifft(fft_x * mask))
    smooth_y = np.real(np.fft.ifft(fft_y * mask))
    return smooth_x, smooth_y


def calculate_segment_statistics(
    signal_x,
    signal_y,
    signal_z,
    fs,
    rpm,
    num_teeth,
    start,
    end,
    *,
    tooth_frequency_profile=None,
):
    """Summarize the selected samples and the measured or nominal speed."""
    n_samples = len(signal_x[start:end])
    rotation = summarize_rotation_profile_for_range(
        tooth_frequency_profile, start=start, end=end, total_samples=len(signal_x)
    )
    stats = {
        "n_samples": n_samples,
        "duration_s": n_samples / fs,
        "fs": fs,
        "rpm": rpm,
        "rpm_mean": rotation["rpm_mean"] if rotation is not None else rpm,
        "rpm_min": rotation["rpm_min"] if rotation is not None else None,
        "rpm_max": rotation["rpm_max"] if rotation is not None else None,
        "rpm_mean_source": "Encoder profile" if rotation is not None else "Metadata",
        "num_teeth": num_teeth,
    }
    for axis, signal in zip(("x", "y", "z"), (signal_x, signal_y, signal_z)):
        if signal is None:
            continue
        segment = np.asarray(signal[start:end], dtype=float)
        if segment.size:
            stats[f"rms_{axis}"] = float(np.sqrt(np.mean(segment**2)))
            stats[f"ptp_{axis}"] = float(np.ptp(segment))
    return stats
