# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Regression tests for the ML analysis dataset cache."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from labeling_tool.ml.ml_workbench import (
    _apply_analysis_training_filters,
    _load_analysis_dataset_cache,
    _save_analysis_dataset_cache,
    _trained_label_ids_from_bundle,
)
from labeling_tool.ml.feature_catalog import PRELABEL_FEATURE_NAMES
from labeling_tool.ml.workbench_analysis import cfg_from_bundle_for_analysis
from labeling_tool.ml.labeling_ml import (
    MLConfig,
    TARGET_MODE_LEGACY_MULTICLASS,
)


def test_analysis_cache_accepts_string_summary_metadata(tmp_path: Path) -> None:
    cache_path = tmp_path / "analysis_dataset.npz"
    summary = {
        "matched_files": 2,
        "windows": 5,
        "target_mode": "stability_only",
    }

    _save_analysis_dataset_cache(
        str(cache_path),
        X=np.array([[1.0], [2.0]], dtype=float),
        y=np.array([1, 2], dtype=int),
        groups=np.array(["first.mat", "second.mat"]),
        summary=summary,
        metadata={"cache_version": 1},
    )

    cached = _load_analysis_dataset_cache(str(cache_path))

    assert cached is not None
    _, _, _, loaded_summary = cached
    assert loaded_summary == summary


def test_trained_label_ids_fall_back_to_classifier_classes() -> None:
    class Classifier:
        classes_ = np.array([0, 1, 2, 4], dtype=int)

    assert _trained_label_ids_from_bundle({"model": Classifier()}) == [0, 1, 2, 4]


def test_historic_bundle_does_not_inherit_new_training_filter_defaults() -> None:
    cfg, _ = cfg_from_bundle_for_analysis(
        {
            "config": {"axis": "x"},
            "feature_names": list(PRELABEL_FEATURE_NAMES),
        }
    )

    assert cfg.train_engaged_only is False
    assert cfg.drop_spindle_off_class is False


def test_analysis_rebuild_applies_legacy_training_filters() -> None:
    labels = np.array(
        [
            1, 3, 3, 3, 2, 5,
            0, 4, 0, 4, 0, 4,
        ],
        dtype=int,
    )
    groups = np.array(
        [
            "first.mat", "first.mat", "first.mat", "first.mat", "first.mat", "first.mat",
            "second.mat", "second.mat", "second.mat", "second.mat", "second.mat", "second.mat",
        ]
    )
    X = np.arange(labels.size, dtype=float)[:, None]
    cfg = MLConfig(
        target_mode=TARGET_MODE_LEGACY_MULTICLASS,
        drop_spindle_off_class=True,
        train_engaged_only=True,
    )

    X_filtered, y_filtered, groups_filtered, summary = _apply_analysis_training_filters(
        X,
        labels,
        groups,
        cfg=cfg,
        trained_label_ids=[0, 1, 2, 3, 4],
    )

    assert y_filtered.tolist() == [1, 3, 3, 2, 0, 4, 0, 4, 0, 4]
    assert X_filtered[:, 0].tolist() == [0.0, 1.0, 3.0, 4.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0]
    assert groups_filtered.tolist() == [
        "first.mat",
        "first.mat",
        "first.mat",
        "first.mat",
        "second.mat",
        "second.mat",
        "second.mat",
        "second.mat",
        "second.mat",
        "second.mat",
    ]
    assert summary["spindle_off_dropped_windows"] == 1
    assert summary["engaged_only_dropped_windows"] == 1
    assert summary["engaged_only_applied"] is True


def test_analysis_rebuild_filters_labels_not_trained_by_model() -> None:
    labels = np.array([0, 1, 2, 3, 4, 5], dtype=int)
    X = np.arange(labels.size, dtype=float)[:, None]
    groups = np.array(["source.mat"] * labels.size)
    cfg = MLConfig(
        target_mode=TARGET_MODE_LEGACY_MULTICLASS,
        drop_spindle_off_class=False,
        train_engaged_only=False,
    )

    _, y_filtered, _, summary = _apply_analysis_training_filters(
        X,
        labels,
        groups,
        cfg=cfg,
        trained_label_ids=[0, 1, 2],
    )

    assert y_filtered.tolist() == [0, 1, 2]
    assert summary["unsupported_label_dropped_windows"] == 3
