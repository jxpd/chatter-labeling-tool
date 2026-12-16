# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Read MATLAB measurement matrices and their named metadata."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from scipy.io import loadmat

from labeling_tool.io.signal_columns import assemble_signal_columns

_CHANNEL_NAMES = {
    "x": ("acc_x", "acceleration_x", "signal_x", "x"),
    "y": ("acc_y", "acceleration_y", "signal_y", "y"),
    "z": ("acc_z", "acceleration_z", "signal_z", "z"),
    "encoder": ("encoder_deg", "spindle_angle_deg", "encoder", "spindle_angle"),
}
_MATRIX_NAMES = ("data", "loaded_data", "acceleration", "vibration", "arr", "signal")
_METADATA_NAMES = {
    "sample_rate": ("sample_rate", "sample_rate_hz", "sampling_rate_hz", "fs"),
    "rpm": ("rpm", "spindle_rpm"),
    "num_teeth": ("num_teeth", "teeth"),
    "sensor_factor": ("sensor_factor", "encoder_scale"),
}


def normalize_mat_columns(raw: object) -> dict[str, int]:
    """Validate one-based column positions for a measurement matrix."""
    if not isinstance(raw, Mapping) or "x" not in raw or set(raw) - set(_CHANNEL_NAMES):
        raise ValueError("MAT columns must map x and optional y, z, encoder to column numbers.")
    columns = dict(raw)
    if any(type(value) is not int or value < 1 for value in columns.values()):
        raise ValueError("MAT column numbers must be positive whole numbers.")
    if len(set(columns.values())) != len(columns):
        raise ValueError("Assign each MAT column to only one channel.")
    return columns


def _matrix(raw) -> np.ndarray | None:
    if isinstance(raw, Mapping):
        for name in dict.fromkeys((*_MATRIX_NAMES, *raw)):
            result = _matrix(raw.get(name))
            if result is not None:
                return result
        return None
    if raw is None or np.iscomplexobj(raw):
        return None
    try:
        values = np.asarray(raw, dtype=float).squeeze()
    except (TypeError, ValueError):
        return None
    if values.ndim == 1 and values.size >= 2:
        return values[:, None]
    if values.ndim == 2 and values.shape[0] >= 2 and values.shape[1] >= 1:
        return values
    return None


def _named_channels(payload: Mapping) -> dict[str, np.ndarray]:
    channels = {}
    for axis, names in _CHANNEL_NAMES.items():
        for name in names:
            vector = _matrix(payload.get(name))
            if vector is not None and vector.shape[1] == 1:
                channels[axis] = vector[:, 0]
                break
    return channels


def _matrix_channels(
    matrix: np.ndarray,
    columns: Mapping[str, int] | None,
    uses_encoder: bool | None,
) -> dict[str, np.ndarray]:
    count = matrix.shape[1]
    if columns is None:
        if count > 4:
            raise ValueError("Set MAT column positions for measurements with more than four columns.")
        # One to three columns are acceleration channels. The four-column
        # convention is encoder, X, Y, Z. A user profile can describe either
        # a different order or a shorter matrix with an encoder.
        if count == 4 or (uses_encoder is True and count >= 2):
            columns = dict(zip(("encoder", "x", "y", "z"), range(1, count + 1)))
        else:
            columns = dict(zip(("x", "y", "z"), range(1, count + 1)))
    if max(columns.values()) > count:
        raise ValueError(f"A configured MAT column is missing from the {count}-column matrix.")
    return {axis: matrix[:, position - 1] for axis, position in columns.items()}


def load_mat_measurement(
    path: str,
    *,
    columns: Mapping[str, int] | None = None,
    uses_encoder: bool | None = None,
) -> np.ndarray:
    """Read a measurement into the app's common encoder/X/Y/Z layout."""
    payload = {
        name.lower(): value
        for name, value in loadmat(path, simplify_cells=True).items()
        if not name.startswith("__")
    }
    selected_columns = columns if columns is not None else payload.get("mat_columns")
    columns = normalize_mat_columns(selected_columns) if selected_columns is not None else None

    channels = {}
    if columns is None:
        channels = _named_channels(payload)
        if "x" not in channels and isinstance(payload.get("data"), Mapping):
            channels = _named_channels(payload["data"])
    if "x" not in channels:
        matrix = _matrix(payload)
        if matrix is None:
            raise ValueError("No numeric measurement was found in the MAT file.")
        channels = _matrix_channels(matrix, columns, uses_encoder)

    if uses_encoder is False:
        channels.pop("encoder", None)
    if len({len(signal) for signal in channels.values()}) != 1:
        raise ValueError("The mapped MAT channels have different sample counts.")
    return assemble_signal_columns(**channels)


def read_mat_metadata(path: str) -> dict[str, float | int]:
    """Read scalar metadata without decoding the measurement matrix."""
    variables = {name for aliases in _METADATA_NAMES.values() for name in aliases}
    payload = loadmat(path, simplify_cells=True, variable_names=[*sorted(variables), "metadata"])
    metadata = payload.get("metadata")
    scalars = dict(metadata) if isinstance(metadata, Mapping) else {}
    scalars.update(payload)
    result = {}
    for field, aliases in _METADATA_NAMES.items():
        for alias in aliases:
            value = scalars.get(alias)
            if np.ndim(value) != 0:
                continue
            try:
                number = float(value)
            except (TypeError, ValueError):
                continue
            if not np.isfinite(number) or number <= 0:
                continue
            if field == "num_teeth":
                if not number.is_integer():
                    continue
                result[field] = int(number)
            else:
                result[field] = number
            break
    return result
