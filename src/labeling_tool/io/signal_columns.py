# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Internal measurement columns shared by the file readers."""

from __future__ import annotations

import numpy as np


def assemble_signal_columns(
    x: np.ndarray,
    *,
    y: np.ndarray | None = None,
    z: np.ndarray | None = None,
    encoder: np.ndarray | None = None,
) -> np.ndarray:
    """Store the encoder first, followed by signals in X, Y, Z order."""
    columns = [encoder if encoder is not None else np.zeros_like(x, dtype=float), x]
    if y is not None or z is not None:
        columns.append(y if y is not None else np.full_like(x, np.nan, dtype=float))
    if z is not None:
        columns.append(z)
    return np.column_stack(columns).astype(float, copy=False)
