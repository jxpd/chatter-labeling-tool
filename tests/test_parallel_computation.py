# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Serial/parallel equivalence tests for ML features and metric calculations."""

from __future__ import annotations

import sys
import threading
from pathlib import Path

import numpy as np
import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from labeling_tool.core.metric_engine import calculate_segment_statistics
from labeling_tool.core.analysis_cache import clear_feature_matrix_cache
from labeling_tool.core.parallel_runtime import parallel_map_ordered
from labeling_tool.ml.labeling_ml import MLConfig, extract_feature_matrix
from labeling_tool.services.metric_timeline_service import build_metric_timeline
from labeling_tool.services import metric_timeline_service


def _signals(n_samples: int = 1536, fs: float = 4096.0, rpm: float = 3000.0):
    t = np.arange(n_samples, dtype=float) / fs
    x = np.sin(2.0 * np.pi * 120.0 * t) + 0.2 * np.sin(2.0 * np.pi * 470.0 * t)
    y = 0.8 * np.sin(2.0 * np.pi * 120.0 * t + 0.3) + 0.15 * np.sin(2.0 * np.pi * 510.0 * t)
    z = 0.6 * np.sin(2.0 * np.pi * 120.0 * t + 0.6) + 0.1 * np.sin(2.0 * np.pi * 690.0 * t)
    angles = np.mod(np.arange(n_samples, dtype=float) * rpm / 60.0 * 360.0 / fs, 360.0)
    return x, y, z, angles


def test_parallel_map_preserves_order_and_uses_multiple_threads() -> None:
    barrier = threading.Barrier(2)
    thread_ids: set[int] = set()
    lock = threading.Lock()

    def work(value: int) -> int:
        with lock:
            thread_ids.add(threading.get_ident())
        if value < 2:
            barrier.wait(timeout=2.0)
        return value * value

    assert parallel_map_ordered(work, range(6), max_workers=2) == [0, 1, 4, 9, 16, 25]
    assert len(thread_ids) >= 2


def test_ml_feature_matrix_parallel_matches_serial() -> None:
    fs = 4096.0
    rpm = 3000.0
    x, y, z, angles = _signals()
    cfg = MLConfig(
        window_revs=2.0,
        min_window_samples=256,
        max_window_samples=256,
        step_ratio=0.5,
    )
    kwargs = dict(
        signal=x,
        fs=fs,
        rpm=rpm,
        cfg=cfg,
        axis_signal_x=x,
        axis_signal_y=y,
        axis_signal_z=z,
        num_teeth=4,
        encoder_angles=angles,
        encoder_source="synthetic",
    )

    serial_matrix, serial_windows = extract_feature_matrix(**kwargs, max_workers=1)
    parallel_matrix, parallel_windows = extract_feature_matrix(**kwargs, max_workers=3)

    assert parallel_windows == serial_windows
    assert np.allclose(parallel_matrix, serial_matrix, equal_nan=True, rtol=1e-10, atol=1e-12)


def test_ml_feature_matrix_parallel_honors_cancellation() -> None:
    x, y, z, angles = _signals()
    cfg = MLConfig(min_window_samples=256, max_window_samples=256)

    with pytest.raises(InterruptedError):
        extract_feature_matrix(
            x,
            4096.0,
            3000.0,
            cfg,
            axis_signal_x=x,
            axis_signal_y=y,
            axis_signal_z=z,
            encoder_angles=angles,
            cancel_callback=lambda: True,
            max_workers=3,
        )


def test_metric_timeline_parallel_matches_serial() -> None:
    fs = 4096.0
    rpm = 3000.0
    x, y, z, angles = _signals()
    kwargs = dict(
        signal_x=x,
        signal_y=y,
        signal_z=z,
        fs=fs,
        rpm=rpm,
        num_teeth=4,
        axis="x",
        metric_names=("rms", "ptp", "zcr", "spec_entropy", "order_tpf_energy_ratio"),
        encoder_angles=angles,
        encoder_source="synthetic",
        min_window_samples=256,
        max_window_samples=256,
        step_ratio=0.5,
    )

    clear_feature_matrix_cache()
    serial = build_metric_timeline(**kwargs, max_workers=1)
    clear_feature_matrix_cache()
    parallel = build_metric_timeline(**kwargs, max_workers=3)

    assert parallel.windows == serial.windows
    assert np.allclose(parallel.window_centers_s, serial.window_centers_s)
    assert [track.name for track in parallel.tracks] == [track.name for track in serial.tracks]
    for parallel_track, serial_track in zip(parallel.tracks, serial.tracks):
        assert np.allclose(parallel_track.values, serial_track.values, equal_nan=True, rtol=1e-10, atol=1e-12)


def test_metric_timeline_reuses_ml_feature_windows(monkeypatch) -> None:
    fs = 4096.0
    rpm = 3000.0
    x, y, z, angles = _signals()
    cfg = MLConfig(
        window_revs=2.0,
        min_window_samples=256,
        max_window_samples=256,
        step_ratio=0.5,
    )
    clear_feature_matrix_cache()
    _matrix, ml_windows = extract_feature_matrix(
        x,
        fs,
        rpm,
        cfg,
        axis_signal_x=x,
        axis_signal_y=y,
        axis_signal_z=z,
        num_teeth=4,
        encoder_angles=angles,
        encoder_source="synthetic",
        max_workers=1,
    )
    original = metric_timeline_service.extract_feature_dict
    calls = 0

    def counted(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(metric_timeline_service, "extract_feature_dict", counted)
    result = build_metric_timeline(
        signal_x=x,
        signal_y=y,
        signal_z=z,
        fs=fs,
        rpm=rpm,
        num_teeth=4,
        axis="x",
        metric_names=("rms", "ptp", "spec_entropy"),
        encoder_angles=angles,
        encoder_source="synthetic",
        window_revs=2.0,
        min_window_samples=256,
        max_window_samples=256,
        step_ratio=0.5,
        max_workers=1,
    )

    assert result.windows[: len(ml_windows)] == tuple(ml_windows)
    assert len(result.windows) == len(ml_windows) + 1
    assert calls == 1


def test_feature_window_cache_invalidates_for_different_rpm(monkeypatch) -> None:
    fs = 4096.0
    x, y, z, angles = _signals()
    cfg = MLConfig(min_window_samples=256, max_window_samples=256)
    clear_feature_matrix_cache()
    extract_feature_matrix(
        x,
        fs,
        3000.0,
        cfg,
        axis_signal_x=x,
        axis_signal_y=y,
        axis_signal_z=z,
        encoder_angles=angles,
        max_workers=1,
    )
    original = metric_timeline_service.extract_feature_dict
    calls = 0

    def counted(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(metric_timeline_service, "extract_feature_dict", counted)
    result = build_metric_timeline(
        signal_x=x,
        signal_y=y,
        signal_z=z,
        fs=fs,
        rpm=3100.0,
        metric_names=("rms",),
        min_window_samples=256,
        max_window_samples=256,
        max_workers=1,
    )

    assert calls == len(result.windows)


def test_segment_statistics_reports_measured_acceleration_axes() -> None:
    fs = 4096.0
    x, _y, z, _angles = _signals(n_samples=1024, fs=fs)
    stats = calculate_segment_statistics(x, None, z, fs, 3000.0, 4, 128, 640)

    assert stats["n_samples"] == 512
    assert stats["duration_s"] == 512 / fs
    assert stats["rms_x"] == pytest.approx(np.sqrt(np.mean(x[128:640] ** 2)))
    assert stats["ptp_z"] == pytest.approx(np.ptp(z[128:640]))
    assert "rms_y" not in stats
