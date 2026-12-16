# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""UI layout regression tests for the labeling selection toolbar."""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

PROJECT_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from PySide6 import QtWidgets

from labeling_tool.ui.pages.analysis_page import AnalysisPage
from labeling_tool.ui.pages.comparison_page import ComparisonPage
from labeling_tool.ui.pages.dashboard_page import DashboardPage
from labeling_tool.ui.pages.metric_timeline_page import MetricTimelinePage


def _app() -> QtWidgets.QApplication:
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _visible_toolbar_control_heights(page: DashboardPage) -> list[int]:
    names = (
        "show_x_checkbox",
        "show_y_checkbox",
        "show_z_checkbox",
        "batch_spin",
        "alternate_batch_button",
        "alternate_batch_spin",
        "batch_interval_separator",
        "start_spin",
        "end_spin",
        "alternate_interval_button",
        "alternate_interval_widget",
        "active_track_combo",
        "confidence_combo",
    )
    return [
        getattr(page, name).geometry().height()
        for name in names
        if hasattr(page, name) and getattr(page, name).isVisible()
    ]


def _global_top(page: DashboardPage, name: str) -> int:
    widget = getattr(page, name)
    return widget.mapTo(page, widget.rect().topLeft()).y()


def test_selection_toolbar_keeps_equal_height_between_batch_and_free_modes() -> None:
    app = _app()
    for page_type in (DashboardPage, MetricTimelinePage, AnalysisPage, ComparisonPage):
        page = page_type()
        page.resize(1600, 1000)
        page.show()
        app.processEvents()

        assert not hasattr(page, "batch_selection_widget")
        assert not hasattr(page, "swap_selection_button")
        assert all(control.isVisible() for control in page._batch_selection_controls())
        assert page.batch_interval_separator.isVisible()
        assert page.alternate_interval_widget.isHidden()

        batch_control_tops = [
            _global_top(page, name)
            for name in (
                "batch_spin",
                "alternate_batch_button",
                "alternate_batch_spin",
                "start_spin",
                "end_spin",
            )
        ]
        assert max(batch_control_tops) - min(batch_control_tops) <= 1
        batch_toolbar_height = max(_visible_toolbar_control_heights(page))

        page.batch_mode_checkbox.setChecked(False)
        app.processEvents()

        assert all(not control.isVisible() for control in page._batch_selection_controls())
        assert page.batch_interval_separator.isHidden()
        assert page.alternate_interval_widget.isVisible()
        free_toolbar_height = max(_visible_toolbar_control_heights(page))

        assert batch_toolbar_height == free_toolbar_height
        page.close()
