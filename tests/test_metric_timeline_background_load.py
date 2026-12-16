# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Background metric timeline preload settings."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

PROJECT_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from labeling_tool.ui import main_window
from labeling_tool.ui.main_window import PyQtLabelingMainWindow


class _FakeTabs:
    def __init__(self, current_widget) -> None:
        self._current_widget = current_widget

    def currentWidget(self):
        return self._current_widget


class _FakeMetricTimelinePage:
    def __init__(self) -> None:
        self.preload_calls = 0

    def preload_metric_timeline(self) -> None:
        self.preload_calls += 1


def test_metric_timeline_background_preload_respects_setting(monkeypatch) -> None:
    metric_page = _FakeMetricTimelinePage()
    window = SimpleNamespace(
        document=object(),
        metric_timeline_page=metric_page,
        tabs=_FakeTabs(current_widget=object()),
    )

    monkeypatch.setattr(
        main_window,
        "is_metric_timeline_background_load_enabled",
        lambda: False,
    )
    PyQtLabelingMainWindow._preload_metric_timeline_in_background(window)
    assert metric_page.preload_calls == 0

    monkeypatch.setattr(
        main_window,
        "is_metric_timeline_background_load_enabled",
        lambda: True,
    )
    PyQtLabelingMainWindow._preload_metric_timeline_in_background(window)
    assert metric_page.preload_calls == 1


def test_metric_timeline_background_preload_skips_visible_metrics_tab(monkeypatch) -> None:
    metric_page = _FakeMetricTimelinePage()
    window = SimpleNamespace(
        document=object(),
        metric_timeline_page=metric_page,
        tabs=_FakeTabs(current_widget=metric_page),
    )
    monkeypatch.setattr(
        main_window,
        "is_metric_timeline_background_load_enabled",
        lambda: True,
    )

    PyQtLabelingMainWindow._preload_metric_timeline_in_background(window)

    assert metric_page.preload_calls == 0
