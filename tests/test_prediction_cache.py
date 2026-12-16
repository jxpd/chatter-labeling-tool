# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Tests for the ML feature-matrix cache used to speed up repeat inference."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from labeling_tool.ml import prediction_cache as pc


def _redirect_cache(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(pc, "_cache_dir", lambda: str(tmp_path / "cache"))
    pc._model_hash_cache.clear()


def test_content_hash_is_deterministic_and_order_sensitive() -> None:
    a = np.arange(1000, dtype=float)
    b = a * 2.0
    assert pc.content_hash(a, None) == pc.content_hash(a, None)
    assert pc.content_hash(a, b) != pc.content_hash(b, a)
    assert pc.content_hash(None, None) is None


def test_feature_cache_round_trip_returns_identical_matrix(tmp_path: Path, monkeypatch) -> None:
    _redirect_cache(monkeypatch, tmp_path)
    model = tmp_path / "model.pkl"
    model.write_bytes(b"model-bytes")
    features = np.random.default_rng(0).random((150, 57))
    windows = [(i * 10, i * 10 + 40) for i in range(150)]
    params = {"win": 40, "step": 10, "num_teeth": 3, "fs": 25000.0}
    signal_hash = pc.content_hash(np.arange(2000, dtype=float))

    assert pc.load_feature_cache(str(model), signal_hash, params) is None  # miss

    pc.save_feature_cache(str(model), signal_hash, params, features, windows)
    loaded = pc.load_feature_cache(str(model), signal_hash, params)
    assert loaded is not None
    cached_features, cached_windows = loaded
    assert np.array_equal(cached_features, features)  # identical -> identical predictions
    assert cached_windows == windows


def test_cache_invalidates_on_param_or_signal_change(tmp_path: Path, monkeypatch) -> None:
    _redirect_cache(monkeypatch, tmp_path)
    model = tmp_path / "model.pkl"
    model.write_bytes(b"model-bytes")
    features = np.zeros((10, 4))
    windows = [(0, 4)] * 10
    params = {"win": 40, "step": 10}
    signal_hash = "abc123"
    pc.save_feature_cache(str(model), signal_hash, params, features, windows)

    assert pc.load_feature_cache(str(model), signal_hash, {"win": 99}) is None  # params changed
    assert pc.load_feature_cache(str(model), "different", params) is None  # signal changed
    assert pc.load_feature_cache(str(model), None, params) is None  # no hash -> no cache


def test_retrained_model_misses_cache(tmp_path: Path, monkeypatch) -> None:
    _redirect_cache(monkeypatch, tmp_path)
    model = tmp_path / "model.pkl"
    model.write_bytes(b"model-v1")
    params = {"win": 40}
    signal_hash = "sig"
    pc.save_feature_cache(str(model), signal_hash, params, np.zeros((5, 2)), [(0, 2)] * 5)
    assert pc.load_feature_cache(str(model), signal_hash, params) is not None

    # Retrain -> model bytes change -> different model hash -> cache miss.
    model.write_bytes(b"model-v2-retrained")
    pc._model_hash_cache.clear()
    assert pc.load_feature_cache(str(model), signal_hash, params) is None
