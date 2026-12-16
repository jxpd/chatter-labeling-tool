# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Helpers for single-axis and multi-axis selection."""

from __future__ import annotations

from typing import Optional

import numpy as np


VALID_AXIS_SELECTIONS = ("x", "y", "z", "xy", "xz", "yz", "xyz")


def normalize_axis_selection(axis: str | None, *, default: str = "x") -> str:
    text = str(axis or "").strip().lower()
    if not text:
        return str(default or "x").lower()
    cleaned = "".join(ch for ch in text if ch in {"x", "y", "z"})
    if not cleaned:
        return str(default or "x").lower()
    ordered = "".join(axis_name for axis_name in "xyz" if axis_name in cleaned)
    return ordered or str(default or "x").lower()


def axis_selection_axes(axis: str | None) -> tuple[str, ...]:
    normalized = normalize_axis_selection(axis)
    return tuple(axis_name for axis_name in normalized if axis_name in {"x", "y", "z"})


def compose_axis_selection_signal(
    axis: str | None,
    *,
    signal_x: Optional[np.ndarray],
    signal_y: Optional[np.ndarray],
    signal_z: Optional[np.ndarray],
) -> Optional[np.ndarray]:
    normalized = normalize_axis_selection(axis)
    axis_map = {
        "x": signal_x,
        "y": signal_y,
        "z": signal_z,
    }
    selected_arrays: list[np.ndarray] = []
    for axis_name in axis_selection_axes(normalized):
        current = axis_map.get(axis_name)
        if current is None:
            return None
        arr = np.asarray(current, dtype=float).reshape(-1)
        if arr.size == 0:
            return None
        selected_arrays.append(arr)

    if not selected_arrays:
        return None
    if len(selected_arrays) == 1:
        return selected_arrays[0].copy()

    min_len = min(len(arr) for arr in selected_arrays)
    if min_len <= 0:
        return None
    stacked = np.stack([arr[:min_len] for arr in selected_arrays], axis=0)
    return np.sqrt(np.mean(np.square(stacked), axis=0))
