# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Regression tests for the "H" home-view shortcut on the Analysis page."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

PROJECT_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from PySide6 import QtWidgets

from labeling_tool.ui.pages.analysis_page import AnalysisPage


_SLOT_PLOT_ATTRS = ("tracking_plot", "orbit_plot", "stacked_fft_plot")


def _app() -> QtWidgets.QApplication:
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def test_home_shortcut_is_bound_on_analysis_page() -> None:
    _app()
    page = AnalysisPage()
    try:
        bindings = dict(page._build_shortcut_bindings())
        assert "H" in bindings
        assert bindings["H"].__func__ is type(page)._home_view
    finally:
        page.close()


def test_home_view_resets_every_analysis_plot_slot() -> None:
    _app()
    page = AnalysisPage()
    try:
        # Only the identity check matters for the home-view guard; the slot
        # widgets are stubbed so the test pins the dispatch, not Qt geometry.
        page.document = SimpleNamespace()
        calls: set[tuple[int, str]] = set()
        for index, slot in enumerate(page.plot_slots):
            for attr in _SLOT_PLOT_ATTRS:
                widget = getattr(slot, attr)
                widget.reset_view = (
                    lambda index=index, attr=attr: calls.add((index, attr))
                )

        page._home_view()

        assert page.plot_slots
        expected = {
            (index, attr)
            for index in range(len(page.plot_slots))
            for attr in _SLOT_PLOT_ATTRS
        }
        assert calls == expected
    finally:
        page.close()


def test_home_view_without_document_resets_nothing() -> None:
    _app()
    page = AnalysisPage()
    try:
        page.document = None
        calls: list[str] = []
        for slot in page.plot_slots:
            for attr in _SLOT_PLOT_ATTRS:
                getattr(slot, attr).reset_view = lambda attr=attr: calls.append(attr)

        page._home_view()

        assert calls == []
    finally:
        page.close()


def test_stacked_fft_widgets_delegate_reset_view() -> None:
    _app()
    page = AnalysisPage()
    try:
        slot = page.plot_slots[0]

        stacked_calls: list[int] = []
        for plot in slot.stacked_fft_plot.plots():
            plot.reset_view = lambda plot_id=id(plot): stacked_calls.append(plot_id)
        slot.stacked_fft_plot.reset_view()
        assert len(stacked_calls) == len(slot.stacked_fft_plot.plots())

    finally:
        page.close()
