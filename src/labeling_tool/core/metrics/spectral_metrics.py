# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Spectral entropy."""

from __future__ import annotations

import math

import numpy as np


def calculate_normalized_distribution_entropy(values) -> float:
    """Return normalized Shannon entropy for a non-negative distribution."""
    arr = np.asarray(values, dtype=float).ravel()
    if arr.size <= 1:
        return 0.0
    arr = arr[np.isfinite(arr)]
    if arr.size <= 1:
        return 0.0
    arr = np.clip(arr, 0.0, None)
    total = float(np.sum(arr))
    if total <= 0.0:
        return 0.0
    probs = arr / total
    entropy = -float(np.sum(probs * np.log2(probs + 1e-12)))
    return entropy / math.log2(len(probs))
