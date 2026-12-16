# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Signal correlation, entropy, and tooth-pass power used by prelabeling."""

from __future__ import annotations

from collections.abc import Collection

import numpy as np
from scipy.signal import periodogram

from labeling_tool.core.metrics.entropy_metrics import permutation_entropy
from labeling_tool.core.metrics.spectral_metrics import calculate_normalized_distribution_entropy

_TOOTH_POWER_NAMES = {"order_tpf_energy_ratio", "order_tpf_harm_energy_ratio"}


def _axis_correlation(first, second) -> float:
    if first is None or second is None:
        return 0.0
    first = np.asarray(first, dtype=float).ravel()
    second = np.asarray(second, dtype=float).ravel()
    sample_count = min(len(first), len(second))
    if sample_count < 8:
        return 0.0
    first, second = first[:sample_count], second[:sample_count]
    if np.std(first) < 1e-12 or np.std(second) < 1e-12:
        return 0.0
    return float(np.corrcoef(first, second)[0, 1])


def calculate_prelabeling_metrics(
    signal,
    fs: float,
    rpm: float | None,
    *,
    axis_segment_x=None,
    axis_segment_y=None,
    axis_segment_z=None,
    num_teeth: int = 4,
    requested_names: Collection[str],
) -> dict[str, float]:
    """Compute only the requested correlation, entropy, and power values."""
    x = np.asarray(signal, dtype=float).ravel()
    if len(x) < 8:
        return {}

    values: dict[str, float] = {}
    for name, first, second in (
        ("axis_corr_xy", axis_segment_x, axis_segment_y),
        ("axis_corr_xz", axis_segment_x, axis_segment_z),
        ("axis_corr_yz", axis_segment_y, axis_segment_z),
    ):
        if name in requested_names:
            values[name] = _axis_correlation(first, second)

    if "entropy_permutation" in requested_names:
        values["entropy_permutation"] = permutation_entropy(x)

    orders_requested = _TOOTH_POWER_NAMES.intersection(requested_names)
    need_orders = bool(orders_requested and len(x) >= 32 and rpm and rpm / 60.0 > 1e-12)
    need_entropy = "spec_entropy" in requested_names
    if not fs or fs <= 0 or not (need_orders or need_entropy):
        return values

    frequencies, power = periodogram(x - np.mean(x), float(fs))
    total_power = float(np.sum(power))
    if need_entropy and total_power > 1e-12:
        values["spec_entropy"] = calculate_normalized_distribution_entropy(power / total_power)

    denominator = total_power + 1e-12
    if need_orders and denominator > 1e-12:
        orders = frequencies / (float(rpm) / 60.0)
        tooth_order = float(max(1, int(num_teeth or 1)))

        def power_at_order(center: float) -> float:
            in_band = (orders >= center - 0.2) & (orders <= center + 0.2)
            return float(np.sum(power[in_band]))

        first_band = power_at_order(tooth_order)
        if "order_tpf_energy_ratio" in orders_requested:
            values["order_tpf_energy_ratio"] = first_band / denominator
        if "order_tpf_harm_energy_ratio" in orders_requested:
            harmonic_power = first_band
            for harmonic in range(2, 5):
                harmonic_power += power_at_order(tooth_order * harmonic)
            values["order_tpf_harm_energy_ratio"] = harmonic_power / denominator
    return values
