# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Compact plot-title metadata formatting helpers."""

from __future__ import annotations

import math

import numpy as np


def format_compact_number(value: float, *, max_decimals: int = 3) -> str:
    """Format a finite numeric value for short plot titles."""

    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return "-"
    if not math.isfinite(numeric):
        return "-"
    if abs(numeric) >= 1000.0:
        return f"{numeric:.4g}"
    if abs(numeric) >= 100.0:
        return f"{numeric:.1f}".rstrip("0").rstrip(".")
    if abs(numeric) >= 10.0:
        return f"{numeric:.2f}".rstrip("0").rstrip(".")
    return f"{numeric:.{max_decimals}f}".rstrip("0").rstrip(".")


def format_frequency_hz(value_hz: float) -> str:
    """Return a compact frequency string, using kHz for large values."""

    try:
        frequency = float(value_hz)
    except (TypeError, ValueError):
        return "-"
    if not math.isfinite(frequency):
        return "-"
    if abs(frequency) >= 10000.0:
        return f"{format_compact_number(frequency / 1000.0)} kHz"
    return f"{format_compact_number(frequency)} Hz"


def format_duration_s(value_s: float) -> str:
    """Return a compact duration string suited for title metadata."""

    try:
        duration = float(value_s)
    except (TypeError, ValueError):
        return "-"
    if not math.isfinite(duration):
        return "-"
    absolute = abs(duration)
    if absolute < 1e-6 and absolute > 0.0:
        return f"{format_compact_number(duration * 1e9)} ns"
    if absolute < 1e-3:
        return f"{format_compact_number(duration * 1e6)} us"
    if absolute < 1.0:
        return f"{format_compact_number(duration * 1000.0)} ms"
    return f"{format_compact_number(duration)} s"


def format_count(count: int | float) -> str:
    """Format a sample/bin count without locale-dependent separators."""

    try:
        return str(int(count))
    except (TypeError, ValueError):
        return "0"


def join_title_details(*details: object) -> str:
    """Join non-empty title details with a compact separator."""

    return ", ".join(str(detail) for detail in details if str(detail or "").strip())


def append_title_details(base_title: str, *details: object) -> str:
    """Append ``(detail, detail)`` to a plot title when details are available."""

    joined = join_title_details(*details)
    if not joined:
        return str(base_title)
    return f"{base_title} ({joined})"


def sample_window_details(sample_count: int, fs: float) -> list[str]:
    """Return compact sample-count metadata for a sampled window."""

    try:
        count = int(sample_count)
    except (TypeError, ValueError):
        return []
    if count <= 0:
        return []
    return [f"N {format_count(count)}"]


def fft_title_details(sample_count: int, fs: float) -> list[str]:
    """Return FFT metadata for short plot titles."""

    details: list[str] = []
    try:
        count = int(sample_count)
        sample_rate = float(fs)
    except (TypeError, ValueError):
        return details
    if count > 0 and sample_rate > 0.0 and math.isfinite(sample_rate):
        details.append(f"res. {format_frequency_hz(sample_rate / float(count))}")
    return details


def array_step(values: np.ndarray | list[float] | tuple[float, ...]) -> float:
    """Return the median positive spacing of a numeric vector, or 0."""

    arr = np.asarray(values, dtype=float).ravel()
    if arr.size < 2:
        return 0.0
    diffs = np.diff(arr)
    diffs = diffs[np.isfinite(diffs) & (diffs > 0.0)]
    if diffs.size == 0:
        return 0.0
    return float(np.median(diffs))


def frequency_grid_details(
    freqs_hz: np.ndarray | list[float] | tuple[float, ...],
    times_s: np.ndarray | list[float] | tuple[float, ...] | None = None,
    *,
    include_window: bool = False,
) -> list[str]:
    """Return compact frequency/time grid metadata for heatmaps."""

    details: list[str] = []
    freq_step = array_step(freqs_hz)
    if freq_step > 0.0:
        details.append(f"res. {format_frequency_hz(freq_step)}")
        if include_window:
            details.append(f"win {format_duration_s(1.0 / freq_step)}")
    if times_s is not None:
        time_step = array_step(times_s)
        if time_step > 0.0:
            details.append(f"step {format_duration_s(time_step)}")
    return details
