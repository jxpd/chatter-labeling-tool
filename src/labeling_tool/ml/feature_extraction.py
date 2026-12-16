# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Compute the supported prelabeling features from shared signal metrics."""

from __future__ import annotations

import os
import pickle
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from labeling_tool.core.axis_selection import compose_axis_selection_signal
from labeling_tool.core.feature_quantization import quantize_feature_values
from labeling_tool.core.metrics.prelabeling_metrics import calculate_prelabeling_metrics
from labeling_tool.ml.feature_catalog import PRELABEL_FEATURE_NAMES, get_feature_category
from labeling_tool.ml.feature_vectorizer import safe_float, vectorize_feature_dict
from labeling_tool.ml.model_gate import ModelGateError
from labeling_tool.ml.model_registry import get_ml_model_path, resolve_model_path_for_machine


@dataclass(frozen=True)
class ModelFeatureSnapshot:
    model_path: str
    model_found: bool
    model_type: str
    axis: str
    normalize: bool
    feature_names: list[str]
    raw_values: np.ndarray
    normalized_values: np.ndarray | None
    note: str | None = None

    def grouped_entries(self) -> dict[str, list[tuple[str, float, float | None]]]:
        groups: dict[str, list[tuple[str, float, float | None]]] = {}
        for index, name in enumerate(self.feature_names):
            normalized = (
                float(self.normalized_values[index])
                if self.normalized_values is not None
                else None
            )
            groups.setdefault(get_feature_category(name), []).append(
                (name, float(self.raw_values[index]), normalized)
            )
        return groups


def _axis_rms(signal: np.ndarray | None) -> float:
    if signal is None:
        return 0.0
    values = np.asarray(signal, dtype=float).ravel()
    if not values.size:
        return 0.0
    return safe_float(np.sqrt(np.mean(values**2)))


def extract_feature_dict(
    segment: np.ndarray,
    fs: float,
    rpm: float,
    *,
    axis_segment_x: np.ndarray | None = None,
    axis_segment_y: np.ndarray | None = None,
    axis_segment_z: np.ndarray | None = None,
    num_teeth: int = 4,
    target_feature_names: Sequence[str] = PRELABEL_FEATURE_NAMES,
) -> dict[str, float]:
    """Calculate supported features, optionally restricted to requested traces."""
    unsupported = set(target_feature_names).difference(PRELABEL_FEATURE_NAMES)
    if unsupported:
        raise ValueError("Unsupported features: " + ", ".join(sorted(unsupported)))
    if segment is None or len(segment) < 8:
        return dict.fromkeys(target_feature_names, 0.0)

    values = {
        "rms": _axis_rms(segment),
        "ptp": safe_float(np.ptp(np.asarray(segment, dtype=float))),
        "acc_y_rms": _axis_rms(axis_segment_y),
        "acc_z_rms": _axis_rms(axis_segment_z),
    }
    requested_metrics = set(target_feature_names).difference(values)
    if requested_metrics:
        values.update(
            calculate_prelabeling_metrics(
                segment,
                fs,
                rpm,
                axis_segment_x=axis_segment_x,
                axis_segment_y=axis_segment_y,
                axis_segment_z=axis_segment_z,
                num_teeth=num_teeth,
                requested_names=requested_metrics,
            )
        )
    return {name: safe_float(values.get(name)) for name in target_feature_names}


def extract_features(
    segment: np.ndarray,
    fs: float,
    rpm: float,
    *,
    axis_segment_x: np.ndarray | None = None,
    axis_segment_y: np.ndarray | None = None,
    axis_segment_z: np.ndarray | None = None,
    num_teeth: int = 4,
) -> np.ndarray:
    """Return model inputs in the same order for every training and prediction."""
    values = extract_feature_dict(
        segment,
        fs,
        rpm,
        axis_segment_x=axis_segment_x,
        axis_segment_y=axis_segment_y,
        axis_segment_z=axis_segment_z,
        num_teeth=num_teeth,
    )
    return quantize_feature_values(
        vectorize_feature_dict(values, PRELABEL_FEATURE_NAMES)
    )


def get_default_model_path(
    machine_name: str | None = None,
    *,
    project_key: str | None = None,
) -> str:
    if machine_name:
        resolved = resolve_model_path_for_machine(machine_name, project_key=project_key)
        if resolved.path:
            return resolved.path
    return get_ml_model_path()


def extract_model_feature_snapshot(
    signal_x: np.ndarray,
    signal_y: np.ndarray | None,
    signal_z: np.ndarray | None,
    fs: float,
    rpm: float,
    num_teeth: int,
    start: int,
    end: int,
    model_path: str | None = None,
) -> ModelFeatureSnapshot:
    # Import lazily because the prediction module imports the extractor.
    from labeling_tool.ml.labeling_ml import load_model

    resolved_path = model_path or get_default_model_path()
    bundle = None
    note = None
    if os.path.isfile(resolved_path):
        try:
            bundle = load_model(resolved_path)
        except (OSError, ModelGateError, ValueError, TypeError, pickle.UnpicklingError, EOFError):
            note = "The configured model could not be loaded. Showing the prelabeling features."
    else:
        note = "No prelabeling model found. Showing the prelabeling features."

    axis = str((bundle or {}).get("config", {}).get("axis") or "x")
    seg_x = np.asarray(signal_x[start:end], dtype=float)
    seg_y = np.asarray(signal_y[start:end], dtype=float) if signal_y is not None else None
    seg_z = np.asarray(signal_z[start:end], dtype=float) if signal_z is not None else None
    segment = compose_axis_selection_signal(axis, signal_x=seg_x, signal_y=seg_y, signal_z=seg_z)
    if segment is None:
        segment = seg_x

    raw_values = extract_features(
        segment,
        fs,
        rpm,
        axis_segment_x=seg_x,
        axis_segment_y=seg_y,
        axis_segment_z=seg_z,
        num_teeth=num_teeth,
    )
    normalized_values = None
    normalize = bundle is not None and bool(bundle.get("normalize", True))
    if normalize:
        mean = np.asarray(bundle.get("mean"), dtype=float)
        std = np.asarray(bundle.get("std"), dtype=float)
        if mean.shape == std.shape == raw_values.shape:
            normalized_values = (raw_values - mean) / np.where(std < 1e-12, 1.0, std)
    return ModelFeatureSnapshot(
        model_path=resolved_path,
        model_found=bundle is not None,
        model_type=str((bundle or {}).get("model_type", "unknown")),
        axis=axis,
        normalize=normalize,
        feature_names=list(PRELABEL_FEATURE_NAMES),
        raw_values=raw_values,
        normalized_values=normalized_values,
        note=note,
    )
