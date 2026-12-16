# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Reproducible rounding for extracted feature values.

The FFT backend selects its SIMD path from the memory alignment of the buffers
it happens to receive, and that alignment follows allocator state. Two runs of
an identical extraction can therefore differ by one unit in the last place --
measured across separate processes even without threads. Feature values carry
far fewer meaningful digits than a float64 holds, so snapping them to a fixed
relative grid four orders of magnitude above that noise makes a run
reproducible without touching any digit that means anything.
"""

from __future__ import annotations

import numpy as np

FEATURE_VALUE_SIGNIFICANT_DIGITS = 12


def quantize_feature_values(values: np.ndarray) -> np.ndarray:
    """Round features to their reproducible significant digits."""

    array = np.asarray(values, dtype=float)
    result = np.array(array, copy=True)
    finite = np.isfinite(array) & (array != 0.0)
    if not np.any(finite):
        return result
    exponent = np.floor(np.log10(np.abs(array[finite])))
    factor = np.power(10.0, FEATURE_VALUE_SIGNIFICANT_DIGITS - 1 - exponent)
    result[finite] = np.round(array[finite] * factor) / factor
    return result
