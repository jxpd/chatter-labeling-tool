# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Tests for the audited compact ML metric selection."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from labeling_tool.ml.feature_catalog import PRELABEL_FEATURE_NAMES
from labeling_tool.ml.labeling_ml import TARGET_MODE_STABILITY_ONLY
from labeling_tool.ml.ml_workbench import _train_model


def test_quick_workflow_passes_selected_target_and_metrics_to_training(
    tmp_path: Path,
    monkeypatch,
) -> None:
    labels_dir = tmp_path / "labels"
    data_dir = tmp_path / "data"
    labels_dir.mkdir()
    data_dir.mkdir()
    model_path = tmp_path / "three-class.pkl"
    captured: dict[str, object] = {}

    def fake_input(prompt: str, default: str = "") -> str:
        if prompt == "Labels folder":
            return str(labels_dir)
        if prompt.startswith("Measurement data root"):
            return str(data_dir)
        if prompt == "Model output":
            return str(model_path)
        return default

    monkeypatch.setattr(
        "labeling_tool.ml.ml_workbench._input",
        fake_input,
    )
    monkeypatch.setattr(
        "labeling_tool.ml.ml_workbench._choose",
        lambda title, *args, **kwargs: (
            2 if title == "Classification Target" else 1
        ),
    )
    def fake_train_from_aas(*args, **kwargs):
        captured["cfg"] = kwargs["cfg"]
        captured["out_path"] = kwargs["out_path"]
        return {}

    monkeypatch.setattr(
        "labeling_tool.ml.ml_workbench.train_from_aas",
        fake_train_from_aas,
    )
    monkeypatch.setattr(
        "labeling_tool.ml.ml_workbench.write_model_evaluation_reports",
        lambda *args, **kwargs: ("metrics.json", "report.md"),
    )

    _train_model(run_standard_analysis=False, quick_defaults=True)

    cfg = captured["cfg"]
    assert cfg.target_mode == TARGET_MODE_STABILITY_ONLY
    assert cfg.selected_feature_names == list(PRELABEL_FEATURE_NAMES)
    assert captured["out_path"] == str(model_path)
