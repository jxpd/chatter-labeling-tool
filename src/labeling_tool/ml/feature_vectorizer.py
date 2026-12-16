# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Convert named feature dictionaries into ordered model vectors."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Dict

import numpy as np


def safe_float(value, default: float = 0.0) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return float(default)
    return out if np.isfinite(out) else float(default)


def vectorize_feature_dict(feature_values: Dict[str, float], feature_names: Sequence[str]) -> np.ndarray:
    values: list[float] = []
    for name in feature_names:
        values.append(safe_float(feature_values.get(str(name), 0.0), default=0.0))
    return np.asarray(values, dtype=float)

