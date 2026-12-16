# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Regression tests for synchronized secondary edit-page windows."""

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

from labeling_tool.ui import main_window
from labeling_tool.ui.main_window import (
    PyQtLabelingMainWindow,
    _format_main_window_title,
)
from labeling_tool.ui.pages.dashboard_page import DashboardPage


def _app() -> QtWidgets.QApplication:
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def test_dirty_notification_does_not_force_plot_or_developer_refresh() -> None:
    calls = []
    page = SimpleNamespace(
        refresh_save_state_indicator=lambda: calls.append("indicator"),
    )
    window = SimpleNamespace(
        document=SimpleNamespace(dirty=False),
        _edit_pages=lambda: (page,),
        _update_window_title=lambda: calls.append("title"),
        _update_toolbar_state=lambda: calls.append("toolbar"),
        _is_segment_statistics_visible=lambda: False,
        _refresh_label_views=lambda: calls.append("plots"),
        _refresh_developer_pages=lambda: calls.append("developer"),
    )

    PyQtLabelingMainWindow._on_document_dirty_changed(window, True)

    assert window.document.dirty is True
    assert calls == ["indicator", "title", "toolbar"]


def test_dirty_notification_updates_existing_unsaved_changes_label() -> None:
    _app()
    page = DashboardPage()
    document = SimpleNamespace(dirty=False)
    page.document = document
    page.status_label.setText(
        "Free | Stability | No interval selected | "
        "<span style='font-weight: 400;'>Review complete</span> | "
        "<span style='font-weight: 400;'>All changes saved</span>"
    )
    window = SimpleNamespace(
        document=document,
        _edit_pages=lambda: (page,),
        _update_window_title=lambda: None,
        _update_toolbar_state=lambda: None,
        _is_segment_statistics_visible=lambda: False,
    )

    PyQtLabelingMainWindow._on_document_dirty_changed(window, True)

    assert "Existing unsaved changes" in page.status_label.text()
    assert "All changes saved" not in page.status_label.text()

    PyQtLabelingMainWindow._on_document_dirty_changed(window, False)

    assert "All changes saved" in page.status_label.text()
    assert "Existing unsaved changes" not in page.status_label.text()
    page.close()


def test_main_window_title_omits_ui_framework_details() -> None:
    assert _format_main_window_title(project_name="Example Mill Five", file_count=12) == (
        "Labeling Tool — Example Mill Five · 12 files"
    )
    assert _format_main_window_title(
        project_name="Example Mill Five",
        file_count=12,
        file_index=2,
        file_name="measurement.mat",
        dirty=True,
    ) == "Labeling Tool — Example Mill Five · 3/12 — measurement.mat*"


def test_floating_edit_page_label_signal_is_wired_to_shared_view_refresh() -> None:
    _app()
    page = DashboardPage()
    refreshes: list[bool] = []
    status_bar = SimpleNamespace(showMessage=lambda _message: None)
    host = SimpleNamespace(
        _floating_source_name=lambda key: f"floating_{key}",
        _on_document_dirty_changed=lambda _dirty: None,
        statusBar=lambda: status_bar,
        _update_selection_interval_status=lambda: None,
        _save_current_document=lambda: None,
        _save_and_advance=lambda: None,
        _sync_selection=lambda _source, _selection: None,
        _sync_fft_reference_views=lambda: None,
        _on_dashboard_page_plot_visibility_changed=lambda _visibility: None,
        _on_label_boundary_mode_changed=lambda _mode: None,
        _refresh_label_views=lambda: refreshes.append(True),
    )

    PyQtLabelingMainWindow._connect_floating_page_signals(host, "analysis", page)
    page.labelsChanged.emit()

    assert refreshes == [True]
    page.close()


def test_shared_label_refresh_invalidates_all_views_but_refreshes_only_visible() -> None:
    class _FakePage:
        def __init__(self) -> None:
            self.invalidations = 0
            self.refreshes = 0
            self.history_updates = 0

        def invalidate_label_render_caches(self) -> None:
            self.invalidations += 1

        def refresh(self) -> None:
            self.refreshes += 1

        def _update_undo_buttons(self) -> None:
            self.history_updates += 1

    dashboard = _FakePage()
    hidden_analysis = _FakePage()
    floating_analysis = _FakePage()
    hidden_floating_metrics = _FakePage()
    toolbar_updates: list[bool] = []
    host = SimpleNamespace(
        document=object(),
        dashboard_page=dashboard,
        _current_edit_page=lambda: dashboard,
        _primary_edit_page_sources=lambda: {
            "dashboard": dashboard,
            "analysis": hidden_analysis,
        },
        _all_floating_edit_pages=lambda: (floating_analysis, hidden_floating_metrics),
        _floating_edit_page_sources=lambda: {"floating_analysis": floating_analysis},
        _edit_pages=lambda: (dashboard, hidden_analysis, floating_analysis),
        _update_toolbar_state=lambda: toolbar_updates.append(True),
    )

    PyQtLabelingMainWindow._refresh_label_views(host)

    assert (dashboard.invalidations, dashboard.refreshes) == (1, 1)
    assert (floating_analysis.invalidations, floating_analysis.refreshes) == (1, 1)
    # Hidden pages skip the expensive refresh but must drop their cached
    # label renders, otherwise a later tab switch repaints pre-edit labels.
    assert (hidden_analysis.invalidations, hidden_analysis.refreshes) == (1, 0)
    assert (hidden_floating_metrics.invalidations, hidden_floating_metrics.refreshes) == (1, 0)
    assert dashboard.history_updates == 1
    assert floating_analysis.history_updates == 1
    assert hidden_analysis.history_updates == 1
    assert toolbar_updates == [True]


def test_reopening_hidden_floating_page_refreshes_stale_label_plots() -> None:
    document = object()

    class _FakeFloatingPage:
        def __init__(self, *, visible: bool) -> None:
            self.document = document
            self.refreshes = 0
            self.visible = visible

        def refresh(self) -> None:
            self.refreshes += 1

        def set_selection(self, _selection, *, emit_signal, guard_large_selection) -> None:
            pass

    class _FakeWindow:
        def __init__(self, page) -> None:
            self.page = page
            self.shown = 0

        def isVisible(self) -> bool:  # noqa: N802
            return self.page.visible

        def show(self) -> None:
            self.shown += 1

        def raise_(self) -> None:
            pass

        def activateWindow(self) -> None:  # noqa: N802
            pass

    hidden_page = _FakeFloatingPage(visible=False)
    visible_page = _FakeFloatingPage(visible=True)
    hidden_window = _FakeWindow(hidden_page)
    visible_window = _FakeWindow(visible_page)
    status_bar = SimpleNamespace(showMessage=lambda _message: None)
    host = SimpleNamespace(
        document=document,
        dashboard_page=SimpleNamespace(get_selection=lambda: (5, 9)),
        statusBar=lambda: status_bar,
        _floating_edit_windows={"analysis": hidden_window, "metrics": visible_window},
        _floating_edit_page_specs=lambda: {
            "analysis": ("Analysis", object),
            "metrics": ("Metrics", object),
        },
    )

    # Labels can change while a floating window is hidden; reopening it must
    # rebuild its plots even though the document instance is unchanged.
    assert PyQtLabelingMainWindow._open_floating_edit_page(host, "analysis") is hidden_window
    assert hidden_page.refreshes == 1
    assert hidden_window.shown == 1

    # An already-visible window is kept in sync by _refresh_label_views, so
    # re-raising it must not trigger a redundant full refresh.
    assert PyQtLabelingMainWindow._open_floating_edit_page(host, "metrics") is visible_window
    assert visible_page.refreshes == 0
    assert visible_window.shown == 1


def test_pending_info_changes_prompt_applies_default_action(monkeypatch) -> None:
    class _FakeStatusBar:
        def __init__(self) -> None:
            self.messages: list[str] = []

        def showMessage(self, message: str) -> None:  # noqa: N802
            self.messages.append(str(message))

    class _FakeInfoPage:
        def __init__(self) -> None:
            self.applied = False
            self.discarded = False

        def has_pending_changes(self) -> bool:
            return not self.applied and not self.discarded

        def pending_change_labels(self) -> list[str]:
            return ["Label Comment"]

        def apply_pending_changes(self) -> bool:
            self.applied = True
            return True

        def discard_pending_changes(self) -> bool:
            self.discarded = True
            return True

    class _FakeMessageBox:
        Warning = 1
        AcceptRole = 2
        DestructiveRole = 3
        RejectRole = 4

        def __init__(self, _parent=None) -> None:
            self._buttons: dict[str, object] = {}
            self._clicked = None
            self._default = None

        def setIcon(self, _icon) -> None:  # noqa: N802
            pass

        def setWindowTitle(self, _title: str) -> None:  # noqa: N802
            pass

        def setText(self, _text: str) -> None:  # noqa: N802
            pass

        def setInformativeText(self, _text: str) -> None:  # noqa: N802
            pass

        def addButton(self, text: str, _role):  # noqa: N802
            button = object()
            self._buttons[str(text)] = button
            return button

        def setDefaultButton(self, button) -> None:  # noqa: N802
            self._default = button

        def exec(self) -> None:
            self._clicked = self._default

        def clickedButton(self):  # noqa: N802
            return self._clicked

    status_bar = _FakeStatusBar()
    info_page = _FakeInfoPage()
    window = SimpleNamespace(
        document=SimpleNamespace(file_name="measurement.mat"),
        info_page=info_page,
        statusBar=lambda: status_bar,
        _info_page_has_pending_changes=lambda: True,
        _update_toolbar_state=lambda: None,
    )
    monkeypatch.setattr(main_window.QtWidgets, "QMessageBox", _FakeMessageBox)

    result = PyQtLabelingMainWindow._resolve_info_page_pending_changes(window, context="save")

    assert result is True
    assert info_page.applied is True
    assert info_page.discarded is False


def test_metrics_page_can_open_as_synchronized_floating_window(tmp_path: Path) -> None:
    app = _app()
    data_dir = tmp_path / "measurement_data"
    machine_dir = data_dir / "Default" / "TestMachine"
    machine_dir.mkdir(parents=True)
    (machine_dir / "placeholder.mat").write_bytes(b"")

    window = PyQtLabelingMainWindow(str(data_dir))
    window.show()
    app.processEvents()

    floating_window = window._open_floating_edit_page("metrics")
    app.processEvents()

    assert floating_window is not None
    assert floating_window.isVisible()
    assert window._edit_page_sources()["floating_metrics"] is floating_window.page

    floating_window.close()
    app.processEvents()

    assert not floating_window.isVisible()
    assert "floating_metrics" not in window._edit_page_sources()

    window.close()
