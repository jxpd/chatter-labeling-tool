# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Shared metric-block integration tests."""

from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from labeling_tool.ml.feature_catalog import PRELABEL_FEATURE_NAMES
from labeling_tool.ml import model_gate
from labeling_tool.ml.feature_extraction import (
    extract_feature_dict,
    extract_model_feature_snapshot,
)
from labeling_tool.core.metrics.prelabeling_metrics import calculate_prelabeling_metrics


def _synthetic_context():
    fs = 10_000.0
    rpm = 3_000.0
    num_teeth = 4
    n_samples = 5_000
    start = 512
    end = 4_608
    t = np.arange(n_samples, dtype=float) / fs
    rotation_hz = rpm / 60.0
    signal_x = (
        np.sin(2.0 * np.pi * rotation_hz * t)
        + 0.8 * np.sin(2.0 * np.pi * rotation_hz * num_teeth * t)
    )
    signal_y = 0.5 * signal_x
    signal_z = 0.25 * signal_x
    angles = np.mod(
        360.0 * rotation_hz * t + 4.0 * np.sin(2.0 * np.pi * 7.0 * t),
        360.0,
    )
    return fs, rpm, num_teeth, start, end, signal_x, signal_y, signal_z, angles


def test_prelabeling_features_match_the_shared_signal_calculations() -> None:
    fs, rpm, teeth, start, end, signal_x, signal_y, signal_z, _angles = _synthetic_context()
    x, y, z = (signal[start:end] for signal in (signal_x, signal_y, signal_z))
    features = extract_feature_dict(
        x, fs, rpm, axis_segment_x=x, axis_segment_y=y, axis_segment_z=z, num_teeth=teeth
    )
    research = calculate_prelabeling_metrics(
        x, fs, rpm, axis_segment_x=x, axis_segment_y=y, axis_segment_z=z, num_teeth=teeth,
        requested_names=set(PRELABEL_FEATURE_NAMES) - {"rms", "ptp", "acc_y_rms", "acc_z_rms"},
    )

    assert tuple(features) == PRELABEL_FEATURE_NAMES
    assert features["rms"] == pytest.approx(np.sqrt(np.mean(x**2)))
    assert features["ptp"] == pytest.approx(np.ptp(x))
    assert features["acc_y_rms"] == pytest.approx(np.sqrt(np.mean(y**2)))
    assert features["acc_z_rms"] == pytest.approx(np.sqrt(np.mean(z**2)))
    for name, value in research.items():
        assert features[name] == pytest.approx(value)


def test_model_snapshot_uses_the_supported_model_schema(tmp_path: Path, monkeypatch) -> None:
    fs, rpm, teeth, start, end, x, y, z, _angles = _synthetic_context()
    model_path = tmp_path / "prelabeling.pkl"
    model_path.write_bytes(
        pickle.dumps(
            {
                "model_type": "rf",
                "feature_names": list(PRELABEL_FEATURE_NAMES),
                "runtime_versions": model_gate.collect_runtime_versions(),
                "config": {"axis": "x"},
                "normalize": False,
            }
        )
    )
    monkeypatch.setattr(model_gate, "_default_models_dir", lambda: str(tmp_path))
    model_gate.add_model_to_manifest(str(model_path))

    snapshot = extract_model_feature_snapshot(
        x, y, z, fs, rpm, teeth, start, end, model_path=str(model_path)
    )

    assert snapshot.model_found
    assert tuple(snapshot.feature_names) == PRELABEL_FEATURE_NAMES
    assert snapshot.raw_values.shape == (len(PRELABEL_FEATURE_NAMES),)
    assert snapshot.raw_values[snapshot.feature_names.index("ptp")] == pytest.approx(
        np.ptp(x[start:end])
    )


def test_available_axis_pair_is_not_lost_when_third_axis_is_missing() -> None:
    signal_x = np.linspace(-1.0, 1.0, 128)
    signal_y = signal_x * 0.5

    values = calculate_prelabeling_metrics(
        signal_x,
        fs=5_120.0,
        rpm=3_000.0,
        axis_segment_x=signal_x,
        axis_segment_y=signal_y,
        axis_segment_z=None,
        requested_names={"axis_corr_xy", "axis_corr_xz"},
    )

    assert values["axis_corr_xy"] == pytest.approx(1.0)
    assert values["axis_corr_xz"] == 0.0
