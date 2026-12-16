# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""File-open mode default tests."""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

PROJECT_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from PySide6 import QtWidgets

from labeling_tool.ui.pages.dashboard_page import DashboardPage


def _app() -> QtWidgets.QApplication:
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def test_file_open_defaults_apply_configured_mode_and_track(monkeypatch) -> None:
    _app()
    monkeypatch.setenv("LABEL_TOOL_SELECTION_MODE_ON_FILE_OPEN", "free")
    monkeypatch.setenv("LABEL_TOOL_ACTIVE_LABEL_TRACK_ON_FILE_OPEN", "engagement")
    page = DashboardPage()

    page.batch_mode_checkbox.setChecked(True)
    page._set_active_label_track("stability", emit_status=False, refresh_views=False)

    page._apply_file_open_defaults()

    assert page.batch_mode_checkbox.isChecked() is False
    assert page.active_label_track == "engagement"
    page.close()


def test_file_open_defaults_can_keep_current_mode_and_track(monkeypatch) -> None:
    _app()
    monkeypatch.setenv("LABEL_TOOL_SELECTION_MODE_ON_FILE_OPEN", "keep")
    monkeypatch.setenv("LABEL_TOOL_ACTIVE_LABEL_TRACK_ON_FILE_OPEN", "keep")
    page = DashboardPage()

    page.batch_mode_checkbox.setChecked(False)
    page._set_active_label_track("engagement", emit_status=False, refresh_views=False)

    page._apply_file_open_defaults()

    assert page.batch_mode_checkbox.isChecked() is False
    assert page.active_label_track == "engagement"
    page.close()
