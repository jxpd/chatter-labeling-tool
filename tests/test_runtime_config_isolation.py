# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Tests for the global user-configuration isolation fixture."""

from __future__ import annotations

import json
import os
from pathlib import Path

from labeling_tool import runtime_config


def test_runtime_settings_are_written_only_to_isolated_path() -> None:
    isolated_path = runtime_config.RUNTIME_CONFIG_PATH

    runtime_config.set_dashboard_plot_visibility(
        {"spectrogram": True, "fft": False, "orbit": False, "cut_dynamics": True}
    )

    assert isolated_path == Path(os.environ["LABEL_TOOL_RUNTIME_CONFIG"])
    assert isolated_path.exists()
    payload = json.loads(isolated_path.read_text(encoding="utf-8"))
    assert payload["dashboard_plot_visibility"] == {
        "spectrogram": True,
        "fft": False,
        "orbit": False,
    }


def test_standard_dashboard_detail_plots_are_enabled_by_default(monkeypatch) -> None:
    monkeypatch.setattr(runtime_config, "_RUNTIME_CONFIG", {})

    assert runtime_config.get_dashboard_plot_visibility() == {
        "spectrogram": True,
        "fft": True,
        "orbit": True,
    }


def test_dashboard_spectrogram_overview_sync_defaults_enabled_and_persists(monkeypatch) -> None:
    isolated_path = runtime_config.RUNTIME_CONFIG_PATH
    monkeypatch.setattr(runtime_config, "_RUNTIME_CONFIG", {})

    assert runtime_config.is_dashboard_spectrogram_overview_sync_enabled() is True

    assert runtime_config.set_dashboard_spectrogram_overview_sync_enabled(False) is False
    payload = json.loads(isolated_path.read_text(encoding="utf-8"))
    assert payload["dashboard_spectrogram_overview_sync"] is False


def test_label_workspace_initially_reuses_legacy_label_directory(
    tmp_path: Path,
    monkeypatch,
) -> None:
    legacy_dir = tmp_path / "legacy-labels"
    monkeypatch.setattr(
        runtime_config,
        "_RUNTIME_CONFIG",
        {"label_export_dir": str(legacy_dir)},
    )

    assert runtime_config.get_label_workspace_dir() == str(legacy_dir.resolve())


def test_label_workspace_is_persisted_separately_from_active_annotation_dir(
    tmp_path: Path,
    monkeypatch,
) -> None:
    workspace = tmp_path / "label-workspace"
    active_annotations = tmp_path / "label-workspace" / "projects" / "id" / "annotations"
    monkeypatch.setattr(runtime_config, "_RUNTIME_CONFIG", {})

    runtime_config.set_label_workspace_dir(workspace)
    runtime_config.set_default_label_export_dir(active_annotations)

    assert runtime_config.get_label_workspace_dir() == str(workspace.resolve())
    assert runtime_config.get_default_label_export_dir() == str(active_annotations.resolve())
