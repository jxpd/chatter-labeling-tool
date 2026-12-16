# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Project rename progress dialog tests."""

from __future__ import annotations

from pathlib import Path
import time
from types import SimpleNamespace

import pytest
from PySide6 import QtCore, QtWidgets

from labeling_tool.services.project_service import ProjectOperationCanceled
from labeling_tool.ui.dialogs import project_rename_dialog as dialog_module


@pytest.fixture(scope="module")
def qt_app():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    yield app


def _dialog_arguments(tmp_path: Path) -> dict[str, str]:
    return {
        "data_dir": str(tmp_path / "measurements"),
        "label_dir": str(tmp_path / "labels"),
        "project_key": "public-benchmark",
        "project_path": str(tmp_path / "measurements" / "Public Benchmark"),
        "old_project_name": "Public Benchmark",
        "new_project_name": "Public",
    }


def test_project_rename_dialog_returns_worker_result(
    qt_app,
    tmp_path: Path,
    monkeypatch,
) -> None:
    expected = SimpleNamespace(project_name="Public")
    captured: dict[str, object] = {}

    def fake_rename_project(**kwargs):
        captured.update(kwargs)
        kwargs["progress_callback"]("Updating saved annotations ...", 1, 1)
        return expected

    monkeypatch.setattr(dialog_module, "rename_project", fake_rename_project)
    result = dialog_module.run_project_rename_dialog(
        None,
        **_dialog_arguments(tmp_path),
    )

    assert result is expected
    assert captured["project_path"] == str(
        tmp_path / "measurements" / "Public Benchmark"
    )
    assert callable(captured["progress_callback"])
    assert callable(captured["cancel_callback"])


def test_project_rename_dialog_cancel_button_reaches_worker(
    qt_app,
    tmp_path: Path,
    monkeypatch,
) -> None:
    def fake_rename_project(**kwargs):
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            if kwargs["cancel_callback"]():
                raise ProjectOperationCanceled("Project operation canceled by user.")
            kwargs["progress_callback"]("Updating saved annotations ...", 1, 10)
            time.sleep(0.01)
        raise RuntimeError("Cancel request did not reach the worker.")

    def click_cancel_button() -> None:
        dialogs = [
            widget
            for widget in QtWidgets.QApplication.topLevelWidgets()
            if isinstance(widget, dialog_module._ProjectRenameProgressDialog)
        ]
        assert dialogs
        dialogs[0].cancel_button.click()

    monkeypatch.setattr(dialog_module, "rename_project", fake_rename_project)
    QtCore.QTimer.singleShot(50, click_cancel_button)

    with pytest.raises(dialog_module.ProjectRenameCanceled):
        dialog_module.run_project_rename_dialog(
            None,
            **_dialog_arguments(tmp_path),
        )
