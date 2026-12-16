# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Tests for Settings page choices and configuration changes."""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

PROJECT_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from PySide6 import QtWidgets

from labeling_tool.ml.model_registry import ModelCandidate
from labeling_tool.ui.pages import settings_page
from labeling_tool.ui.pages.settings_page import SettingsPage


def _app() -> QtWidgets.QApplication:
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def test_model_selection_placeholder_and_manual_cancel(tmp_path: Path, monkeypatch) -> None:
    _app()
    missing_path = tmp_path / "missing.pkl"
    available_path = tmp_path / "available.pkl"
    available_path.touch()
    monkeypatch.setattr(settings_page, "get_ml_model_path", lambda: str(missing_path))
    monkeypatch.setattr(
        settings_page,
        "list_available_model_candidates",
        lambda: [ModelCandidate(available_path.name, str(available_path), 0.0, "-")],
    )
    monkeypatch.setattr(QtWidgets.QFileDialog, "getOpenFileName", lambda *_args: ("", ""))

    page = SettingsPage()
    combo = page.ml_model_combo
    selected: list[str] = []
    page.mlModelPathChangeRequested.connect(selected.append)
    assert combo.currentText() == "No model selected"
    assert combo.currentData() is None
    assert str(missing_path) not in combo.toolTip()

    combo.setCurrentIndex(combo.findText("Choose path manually"))
    assert combo.currentText() == "No model selected"
    assert selected == []

    combo.setCurrentIndex(combo.findData(str(available_path)))
    assert combo.currentData() == str(available_path)
    assert selected == [str(available_path)]
    page.close()


def test_developer_mode_activation_can_be_canceled(monkeypatch) -> None:
    _app()
    persisted: list[bool] = []
    monkeypatch.setattr(settings_page, "is_developer_mode", lambda: False)
    monkeypatch.setattr(
        settings_page,
        "set_developer_mode",
        lambda enabled: persisted.append(bool(enabled)) or bool(enabled),
    )
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "warning",
        lambda *args, **kwargs: QtWidgets.QMessageBox.Cancel,
    )

    page = SettingsPage()
    page.developer_mode_checkbox.setChecked(True)

    assert page.developer_mode_checkbox.isChecked() is False
    assert persisted == []
    page.close()


def test_developer_mode_activation_can_be_confirmed(monkeypatch) -> None:
    _app()
    persisted: list[bool] = []
    monkeypatch.setattr(settings_page, "is_developer_mode", lambda: False)
    monkeypatch.setattr(
        settings_page,
        "set_developer_mode",
        lambda enabled: persisted.append(bool(enabled)) or bool(enabled),
    )
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "warning",
        lambda *args, **kwargs: QtWidgets.QMessageBox.Yes,
    )

    page = SettingsPage()
    emitted: list[bool] = []
    page.developerModeChanged.connect(emitted.append)
    page.developer_mode_checkbox.setChecked(True)

    assert page.developer_mode_checkbox.isChecked() is True
    assert persisted == [True]
    assert emitted == [True]
    page.close()


def test_metric_timeline_background_load_checkbox_persists_and_emits(monkeypatch) -> None:
    _app()
    persisted: list[bool] = []
    monkeypatch.setattr(
        settings_page,
        "is_metric_timeline_background_load_enabled",
        lambda: False,
    )
    monkeypatch.setattr(
        settings_page,
        "set_metric_timeline_background_load_enabled",
        lambda enabled: persisted.append(bool(enabled)) or bool(enabled),
    )

    page = SettingsPage()
    emitted: list[bool] = []
    page.metricTimelineBackgroundLoadChanged.connect(emitted.append)
    page.metric_timeline_background_load_checkbox.setChecked(True)

    assert page.metric_timeline_background_load_checkbox.isChecked() is True
    assert persisted == [True]
    assert emitted == [True]
    page.close()


def test_dashboard_plot_visibility_checkboxes_persist_and_emit(monkeypatch) -> None:
    _app()
    persisted: list[dict] = []
    monkeypatch.setattr(
        settings_page,
        "get_dashboard_plot_visibility",
        lambda: {
            "spectrogram": True,
            "fft": True,
            "orbit": True,
        },
    )
    monkeypatch.setattr(
        settings_page,
        "set_dashboard_plot_visibility",
        lambda visibility: persisted.append(dict(visibility)) or dict(visibility),
    )

    page = SettingsPage()
    emitted: list[dict] = []
    page.dashboardPlotVisibilityChanged.connect(emitted.append)
    page.dashboard_plot_visibility_checkboxes["fft"].setChecked(False)

    assert persisted[-1]["fft"] is False
    assert set(persisted[-1]) == {"spectrogram", "fft", "orbit"}
    assert emitted[-1]["fft"] is False
    page.close()


def test_spectrogram_overview_sync_checkbox_persists_and_emits(monkeypatch) -> None:
    _app()
    persisted: list[bool] = []
    monkeypatch.setattr(
        settings_page,
        "is_dashboard_spectrogram_overview_sync_enabled",
        lambda: True,
    )
    monkeypatch.setattr(
        settings_page,
        "set_dashboard_spectrogram_overview_sync_enabled",
        lambda enabled: persisted.append(bool(enabled)) or bool(enabled),
    )

    page = SettingsPage()
    emitted: list[bool] = []
    page.spectrogramOverviewSyncChanged.connect(emitted.append)
    page.spectrogram_overview_sync_checkbox.setChecked(False)

    assert page.spectrogram_overview_sync_checkbox.isChecked() is False
    assert persisted == [False]
    assert emitted == [False]
    page.close()


def test_plot_legend_persistence_setting_and_reset_emit(monkeypatch) -> None:
    _app()
    persisted: list[bool] = []
    resets: list[bool] = []
    monkeypatch.setattr(
        settings_page,
        "is_plot_legend_selection_persistence_enabled",
        lambda: False,
    )
    monkeypatch.setattr(
        settings_page,
        "set_plot_legend_selection_persistence_enabled",
        lambda enabled: persisted.append(bool(enabled)) or bool(enabled),
    )
    monkeypatch.setattr(
        settings_page,
        "reset_plot_legend_selections",
        lambda: resets.append(True),
    )

    page = SettingsPage()
    persistence_emitted: list[bool] = []
    reset_emitted: list[bool] = []
    page.plotLegendSelectionPersistenceChanged.connect(persistence_emitted.append)
    page.plotLegendSelectionsReset.connect(lambda: reset_emitted.append(True))

    page.remember_plot_legend_selections_checkbox.setChecked(True)
    page.reset_plot_legend_selections_button.click()

    assert persisted == [True]
    assert persistence_emitted == [True]
    assert resets == [True]
    assert reset_emitted == [True]
    page.close()


def test_machine_frf_guides_checkbox_persists_and_emits(monkeypatch) -> None:
    _app()
    persisted: list[bool] = []
    monkeypatch.setattr(settings_page, "is_machine_frf_guides_enabled", lambda: True)
    monkeypatch.setattr(
        settings_page,
        "set_machine_frf_guides_enabled",
        lambda enabled: persisted.append(bool(enabled)) or bool(enabled),
    )

    page = SettingsPage()
    emitted: list[bool] = []
    page.machineFrfGuidesVisibilityChanged.connect(emitted.append)
    page.machine_frf_guides_checkbox.setChecked(False)

    assert persisted == [False]
    assert emitted == [False]
    page.close()


def test_stability_air_cut_conversion_checkbox_persists(monkeypatch) -> None:
    _app()
    persisted: list[bool] = []
    monkeypatch.setattr(
        settings_page,
        "is_stability_air_cut_to_unknown_cutting_enabled",
        lambda: False,
    )
    monkeypatch.setattr(
        settings_page,
        "set_stability_air_cut_to_unknown_cutting_enabled",
        lambda enabled: persisted.append(bool(enabled)) or bool(enabled),
    )

    page = SettingsPage()
    page.stability_air_cut_to_unknown_cutting_checkbox.setChecked(True)

    assert page.stability_air_cut_to_unknown_cutting_checkbox.isChecked() is True
    assert persisted == [True]
    page.close()
