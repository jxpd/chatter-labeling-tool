# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Ordered feature schema shared by training, inference, and diagnostics."""

from __future__ import annotations

_FEATURE_CATEGORIES = {
    "rms": "amplitude",
    "spec_entropy": "entropy",
    "entropy_permutation": "entropy",
    "order_tpf_harm_energy_ratio": "order",
    "axis_corr_xy": "correlation",
    "axis_corr_xz": "correlation",
    "axis_corr_yz": "correlation",
    "acc_y_rms": "amplitude",
    "acc_z_rms": "amplitude",
    "order_tpf_energy_ratio": "order",
    "ptp": "amplitude",
}
PRELABEL_FEATURE_NAMES = tuple(_FEATURE_CATEGORIES)

FEATURE_GROUP_LABELS = {
    "amplitude": "Amplitude",
    "entropy": "Entropy",
    "correlation": "Axis correlation",
    "order": "Tooth-pass order",
}

_PRIMARY_AXIS_DISPLAY_SUFFIXES = {
    "rms": "rms",
    "ptp": "peak_to_peak",
    "spec_entropy": "spectral_entropy",
    "entropy_permutation": "permutation_entropy",
    "order_tpf_energy_ratio": "order_tpf_energy_ratio",
    "order_tpf_harm_energy_ratio": "order_tpf_harmonic_energy_ratio",
}

_CORRELATION_DISPLAY_NAMES = {
    "axis_corr_xy": "acc_xy_correlation",
    "axis_corr_xz": "acc_xz_correlation",
    "axis_corr_yz": "acc_yz_correlation",
}


def get_feature_display_name(name: str, *, primary_axis: str = "x") -> str:
    """Make the source axis explicit in presentation without renaming columns."""
    if name in _CORRELATION_DISPLAY_NAMES:
        return _CORRELATION_DISPLAY_NAMES[name]
    suffix = _PRIMARY_AXIS_DISPLAY_SUFFIXES.get(name)
    if suffix is None:
        return name
    axis = str(primary_axis or "").strip().lower()
    if axis in {"xy", "xz", "yz", "xyz"}:
        axis = f"{axis}_combined"
    elif axis not in {"x", "y", "z"}:
        axis = "selected"
    return f"acc_{axis}_{suffix}"


def get_feature_category(name: str) -> str:
    return _FEATURE_CATEGORIES.get(name, "other")


def get_feature_group_label(name: str) -> str:
    category = name if name in FEATURE_GROUP_LABELS else get_feature_category(name)
    return FEATURE_GROUP_LABELS.get(category, "Other")
