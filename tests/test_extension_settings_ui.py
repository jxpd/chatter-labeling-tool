# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Offscreen UI tests for settings contributed by optional extensions."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest


os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

PROJECT_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from PySide6 import QtWidgets

from labeling_tool.extensions.api import (
    BooleanExtensionSetting,
    ExtensionDefinition,
)
from labeling_tool.extensions import registry
from labeling_tool.runtime_config import get_extension_setting
from labeling_tool.ui.pages.settings_page import SettingsPage


def _app() -> QtWidgets.QApplication:
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture(autouse=True)
def _isolated_registry(monkeypatch):
    registry._reset_extension_registry_for_tests()
    monkeypatch.delenv(registry.EXTENSION_MODULES_ENV, raising=False)
    monkeypatch.setattr(registry, "_entry_points", lambda: ())
    yield
    registry._reset_extension_registry_for_tests()


def test_settings_page_renders_and_persists_extension_boolean_setting() -> None:
    _app()
    registry.register_extension(
        ExtensionDefinition(
            extension_id="example-settings",
            display_name="Example Settings",
            version="1.0.0",
            boolean_settings=(
                BooleanExtensionSetting(
                    key="show_source",
                    label="Show example source",
                    description="Expose the example validation source.",
                    default=False,
                ),
            ),
        )
    )

    page = SettingsPage()
    tab_labels = [
        page.settings_tabs.tabText(index)
        for index in range(page.settings_tabs.count())
    ]
    checkboxes = {
        checkbox.text(): checkbox
        for checkbox in page.findChildren(QtWidgets.QCheckBox)
    }
    emitted: list[tuple[str, str, object]] = []
    page.extensionSettingChanged.connect(
        lambda extension_id, setting_key, value: emitted.append(
            (extension_id, setting_key, value)
        )
    )

    assert "Extensions" in tab_labels
    checkbox = checkboxes["Show example source"]
    assert checkbox.isChecked() is False

    checkbox.click()

    assert get_extension_setting(
        "example-settings",
        "show_source",
        default=False,
    ) is True
    assert emitted == [("example-settings", "show_source", True)]
    page.close()
