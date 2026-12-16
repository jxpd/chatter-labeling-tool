# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Start tab navigation tests."""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

PROJECT_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from PySide6 import QtWidgets

from labeling_tool import runtime_config
from labeling_tool.services.project_label_workspace import (
    PROJECT_LABEL_MANIFEST_FILENAME,
    load_project_label_manifest,
)
from labeling_tool.services.project_machine_config import load_project_machine_config
from labeling_tool.ui import main_window as main_window_module
from labeling_tool.ui.main_window import PyQtLabelingMainWindow
from labeling_tool.ui.pages.files_page import (
    FILE_SET_ALL,
    FILE_SET_REFERENCES,
    FILE_SET_SIMILAR,
    FILE_SET_SIMILAR_LABELED,
)


def _app() -> QtWidgets.QApplication:
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def test_start_tab_contains_project_and_file_navigation(tmp_path: Path, monkeypatch) -> None:
    _app()
    monkeypatch.delenv("LABEL_TOOL_ACTIVE_PROJECT", raising=False)
    monkeypatch.setenv("LABEL_TOOL_EXPORT_DIR", str(tmp_path / "labels"))
    monkeypatch.setattr(runtime_config, "RUNTIME_CONFIG_PATH", tmp_path / "runtime_settings.json")
    monkeypatch.setattr(runtime_config, "_RUNTIME_CONFIG", {})

    measurement_file = tmp_path / "measurement_data" / "Project A" / "Machine A" / "a.mat"
    measurement_file.parent.mkdir(parents=True)
    measurement_file.touch()

    window = PyQtLabelingMainWindow(str(tmp_path / "measurement_data"))

    assert window.tabs.tabText(0) == "Start"
    assert window.tabs.indexOf(window.projects_page) == -1
    assert window.tabs.indexOf(window.files_page) == -1
    assert window.tabs.currentWidget() is window.start_page
    assert window.start_stack.currentWidget() is window.projects_page
    assert window.start_navigation_bar.isHidden()

    window._activate_project("project-a")

    assert window.tabs.currentWidget() is window.start_page
    assert window.start_stack.currentWidget() is window.files_page
    assert not window.start_navigation_bar.isHidden()
    assert window.start_breadcrumb_label.text() == "Start / Project A / Files"

    window.start_back_button.click()

    assert window.start_stack.currentWidget() is window.projects_page
    assert window.start_navigation_bar.isHidden()
    window.close()


def test_main_toolbar_file_set_menu_uses_fixed_comparison_filename(
    tmp_path: Path,
    monkeypatch,
) -> None:
    _app()
    monkeypatch.delenv("LABEL_TOOL_ACTIVE_PROJECT", raising=False)
    monkeypatch.setenv("LABEL_TOOL_EXPORT_DIR", str(tmp_path / "labels"))
    monkeypatch.setattr(runtime_config, "RUNTIME_CONFIG_PATH", tmp_path / "runtime_settings.json")
    monkeypatch.setattr(runtime_config, "_RUNTIME_CONFIG", {})

    measurement_file = tmp_path / "measurement_data" / "Project A" / "Machine A" / "measurement_042.mat"
    measurement_file.parent.mkdir(parents=True)
    measurement_file.touch()

    window = PyQtLabelingMainWindow(str(tmp_path / "measurement_data"))
    window._activate_project("project-a")

    assert window.file_set_actions[FILE_SET_ALL].text() == "All Files Shown on Files Page"
    assert window.file_set_actions[FILE_SET_SIMILAR].isEnabled() is False
    assert window.file_set_actions[FILE_SET_SIMILAR_LABELED].isEnabled() is False
    assert window.file_set_actions[FILE_SET_REFERENCES].text() == "Reference Files"

    assert window.files_page.set_file_set_mode(FILE_SET_SIMILAR, anchor_index=0)

    assert window.file_set_actions[FILE_SET_SIMILAR].text() == "Similar to measurement_042.mat"
    assert (
        window.file_set_actions[FILE_SET_SIMILAR_LABELED].text()
        == "Similar (labeled) to measurement_042.mat"
    )
    assert window.file_set_actions[FILE_SET_SIMILAR].isChecked()
    assert window.file_set_button.text() == "File Set: Similar (1)"
    window.close()


def test_project_rename_keeps_uuid_bound_label_directory(
    tmp_path: Path,
    monkeypatch,
) -> None:
    _app()
    label_workspace = tmp_path / "labels"
    monkeypatch.delenv("LABEL_TOOL_ACTIVE_PROJECT", raising=False)
    monkeypatch.setenv("LABEL_TOOL_EXPORT_DIR", str(label_workspace))
    monkeypatch.setattr(runtime_config, "RUNTIME_CONFIG_PATH", tmp_path / "runtime_settings.json")
    monkeypatch.setattr(runtime_config, "_RUNTIME_CONFIG", {})

    measurement_file = (
        tmp_path
        / "measurement_data"
        / "Public Benchmark"
        / "Machine A"
        / "measurement.mat"
    )
    measurement_file.parent.mkdir(parents=True)
    measurement_file.touch()

    window = PyQtLabelingMainWindow(str(tmp_path / "measurement_data"))
    window._activate_project("public-benchmark")
    original_label_dir = Path(window.export_dir)
    original_config = load_project_machine_config(
        tmp_path / "measurement_data" / "Public Benchmark"
    )
    assert original_config is not None

    def unexpected_full_rescan(*_args, **_kwargs):
        raise AssertionError("A completed project rename must not rescan the dataset")

    monkeypatch.setattr(
        main_window_module,
        "discover_measurement_files",
        unexpected_full_rescan,
    )
    monkeypatch.setattr(main_window_module, "scan_projects", unexpected_full_rescan)

    window._rename_project("public-benchmark", "Public")

    renamed_config = load_project_machine_config(
        tmp_path / "measurement_data" / "Public"
    )
    assert renamed_config is not None
    assert window.active_project_key == "public"
    assert Path(window.export_dir) == original_label_dir
    assert renamed_config["project_id"] == original_config["project_id"]
    assert renamed_config["project_name"] == "Public"
    assert original_label_dir == (
        label_workspace
        / "projects"
        / original_config["project_id"]
        / "annotations"
    )
    assert window.all_file_list == [
        str(tmp_path / "measurement_data" / "Public" / "Machine A" / "measurement.mat")
    ]
    assert window.file_list == window.all_file_list
    manifest = load_project_label_manifest(
        original_label_dir.parent / PROJECT_LABEL_MANIFEST_FILENAME
    )
    assert manifest["project_name"] == "Public"
    assert manifest["project_key"] == "public"
    window.close()
