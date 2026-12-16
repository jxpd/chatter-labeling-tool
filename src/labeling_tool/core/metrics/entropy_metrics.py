# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Permutation entropy for acceleration windows."""

from __future__ import annotations

import math

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def _safe_float(value, default: float = 0.0) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return float(default)
    return out if np.isfinite(out) else float(default)


def permutation_entropy(signal: np.ndarray, order: int = 3, delay: int = 1, max_len: int = 2048) -> float:
    x = np.asarray(signal, dtype=float)
    if len(x) > max_len:
        x = x[:max_len]
    n = len(x) - (order - 1) * delay
    if n <= 8:
        return 0.0

    # One stable argsort over all embedding vectors at once instead of one per
    # position. A 512-sample window holds about 510 of them, and sorting each
    # separately spent most of the extraction time in Python call overhead.
    embedded = sliding_window_view(x, (order - 1) * delay + 1)[:n, ::delay]
    ranks = np.argsort(embedded, axis=1, kind="stable")
    # Positional encoding of the rank tuple. Distinct orderings map to distinct
    # codes, which replaces the tuple key of the original dictionary.
    codes = ranks @ (order ** np.arange(order))
    # ``np.unique`` returns codes in sorted order, but the original counted into
    # a dictionary and summed in insertion order. Floating-point addition is not
    # associative, so restoring first-appearance order keeps the result
    # bit-identical to the previous implementation.
    _codes, first_seen, counts_per_code = np.unique(
        codes,
        return_index=True,
        return_counts=True,
    )
    p = counts_per_code[np.argsort(first_seen)].astype(float)
    p /= np.sum(p) + 1e-12
    pe = -np.sum(p * np.log2(p + 1e-12))
    return _safe_float(pe / math.log2(math.factorial(order)), default=0.0)
