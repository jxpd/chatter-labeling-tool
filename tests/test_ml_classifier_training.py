# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Focused tests for Workbench classifier selection and calibration."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from labeling_tool.ml.labeling_ml import (  # noqa: E402
    MLConfig,
    _rf_candidate_params,
    _svm_candidate_params,
    _train_classifier_with_selection,
)


def _three_class_data() -> tuple[np.ndarray, np.ndarray]:
    random = np.random.RandomState(17)
    X = random.normal(size=(240, 8))
    scores = np.column_stack(
        (
            X[:, 0] + 0.4 * X[:, 3],
            X[:, 1] - 0.3 * X[:, 4],
            X[:, 2] + 0.2 * X[:, 5],
        )
    )
    return X, np.argmax(scores, axis=1).astype(int)


def test_explicit_rf_and_svm_parameters_are_first_candidates() -> None:
    cfg = MLConfig(
        rf_n_estimators=123,
        rf_max_depth=17,
        rf_min_samples_split=5,
        rf_min_samples_leaf=4,
        rf_max_features=0.8,
        rf_bootstrap=False,
        rf_class_weight="balanced",
        svm_kernel="linear",
        svm_c=2.5,
        svm_gamma="auto",
        svm_degree=4,
        svm_class_weight=None,
    )

    rf_candidate = _rf_candidate_params(cfg)[0]
    svm_candidate = _svm_candidate_params(cfg)[0]

    assert rf_candidate == {
        "n_estimators": 123,
        "max_depth": 17,
        "min_samples_split": 5,
        "min_samples_leaf": 4,
        "max_features": 0.8,
        "bootstrap": False,
        "class_weight": "balanced",
    }
    assert svm_candidate == {
        "kernel": "linear",
        "c_value": 2.5,
        "gamma": "auto",
        "degree": 4,
        "class_weight": None,
    }


def test_svm_uses_selection_refit_and_isolated_probability_calibration() -> None:
    X, y = _three_class_data()
    cfg = MLConfig(
        svm_hyperparam_search=False,
        svm_kernel="rbf",
        svm_c=1.0,
        rf_calibration_method="sigmoid",
        rf_calibration_min_samples=20,
    )

    model, metadata = _train_classifier_with_selection(
        "svm",
        X[:140],
        y[:140],
        X[140:175],
        y[140:175],
        X[175:215],
        y[175:215],
        cfg,
        seed=9,
    )

    probabilities = model.predict_proba(X[215:])
    assert probabilities.shape == (25, 3)
    assert np.allclose(probabilities.sum(axis=1), 1.0)
    assert metadata["strategy"] == "svm_configured"
    assert metadata["refit_windows"] == 175
    assert metadata["calibration"]["enabled"] is True
    assert metadata["calibration"]["n_samples"] == 40


def test_rf_uses_configured_candidate_when_search_is_disabled() -> None:
    X, y = _three_class_data()
    cfg = MLConfig(
        rf_hyperparam_search=False,
        rf_n_estimators=25,
        rf_max_depth=8,
        rf_min_samples_split=3,
        rf_min_samples_leaf=2,
        rf_calibration_method="off",
    )

    model, metadata = _train_classifier_with_selection(
        "rf_only",
        X[:140],
        y[:140],
        X[140:175],
        y[140:175],
        None,
        None,
        cfg,
        seed=5,
    )

    assert model.n_estimators == 25
    assert model.max_depth == 8
    assert model.min_samples_split == 3
    assert metadata["best_params"]["n_estimators"] == 25
    assert metadata["strategy"] == "rf_default"
