# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Lifecycle tests for the application-wide background task manager."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from PySide6 import QtCore, QtWidgets

from labeling_tool.ui.background_tasks import (
    BackgroundTaskManager,
)


@pytest.fixture(scope="module")
def qt_app():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    yield app


def _spin_until(app, condition, timeout_s: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        app.processEvents()
        if condition():
            return True
        time.sleep(0.01)
    return False


class _QuickWorker(QtCore.QObject):
    finished = QtCore.Signal(object)
    failed = QtCore.Signal(str)

    @QtCore.Slot()
    def run(self) -> None:
        self.finished.emit("done")


class _CancellableWorker(QtCore.QObject):
    finished = QtCore.Signal(object)
    failed = QtCore.Signal(str)

    def __init__(self) -> None:
        super().__init__()
        self._cancel_requested = False

    def request_cancel(self) -> None:
        self._cancel_requested = True

    @QtCore.Slot()
    def run(self) -> None:
        deadline = time.monotonic() + 10.0
        while not self._cancel_requested and time.monotonic() < deadline:
            time.sleep(0.01)
        if self._cancel_requested:
            self.failed.emit("canceled")
        else:
            self.finished.emit("timeout")


def test_manager_runs_and_sweeps_finished_tasks(qt_app) -> None:
    manager = BackgroundTaskManager()
    results: list[object] = []
    worker = _QuickWorker()
    worker.finished.connect(results.append)

    manager.start_task(
        worker,
        name="quick task",
        finish_signals=(worker.finished, worker.failed),
    )

    assert _spin_until(qt_app, lambda: results == ["done"])
    assert _spin_until(qt_app, lambda: not manager.has_running_tasks())
    # After the sweep the record is gone and no names remain.
    assert _spin_until(qt_app, lambda: manager.running_task_names() == [])


def test_cancel_all_stops_cooperative_workers(qt_app) -> None:
    manager = BackgroundTaskManager()
    failures: list[str] = []
    worker = _CancellableWorker()
    worker.failed.connect(failures.append)

    manager.start_task(
        worker,
        name="cancellable task",
        finish_signals=(worker.finished, worker.failed),
        cancel=worker.request_cancel,
    )
    assert _spin_until(qt_app, lambda: manager.has_running_tasks())

    manager.request_cancel_all()

    assert _spin_until(qt_app, lambda: failures == ["canceled"])
    assert manager.wait_for_all(timeout_ms=3000)
    assert not manager.has_running_tasks()


def test_wait_for_all_without_tasks_returns_immediately(qt_app) -> None:
    manager = BackgroundTaskManager()
    started = time.monotonic()
    assert manager.wait_for_all(timeout_ms=2000)
    assert time.monotonic() - started < 1.0
    assert manager.running_task_names() == []
