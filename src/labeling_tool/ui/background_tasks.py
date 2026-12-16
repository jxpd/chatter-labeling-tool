# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Application-wide ownership of background QThread/worker pairs.

PySide pitfall this module exists to prevent: a ``QThread`` or worker object
that loses its last strong Python reference while the thread is running gets
garbage-collected on the C++ side and crashes the process; likewise,
destroying a running ``QThread`` (e.g. because its parent page is destroyed
on application exit) is a crash. The manager therefore owns thread and worker
references until the thread has finished, keeps threads unparented, and
offers cooperative cancellation plus a bounded wait for application
shutdown. It never calls ``QThread.terminate()``.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Callable, Iterable

from PySide6 import QtCore

logger = logging.getLogger(__name__)


@dataclass
class _TaskRecord:
    task_id: int
    name: str
    thread: QtCore.QThread
    worker: QtCore.QObject
    cancel: Callable[[], None] | None


class BackgroundTaskManager(QtCore.QObject):
    """Owns running background tasks and joins them at application exit."""

    task_finished = QtCore.Signal(int)

    def __init__(self) -> None:
        super().__init__()
        self._records: dict[int, _TaskRecord] = {}
        self._next_id = 1

    def start_task(
        self,
        worker: QtCore.QObject,
        *,
        name: str,
        finish_signals: Iterable[QtCore.SignalInstance],
        cancel: Callable[[], None] | None = None,
        start_slot: str = "run",
    ) -> int:
        """Move ``worker`` to a managed thread and start it.

        ``finish_signals`` are the worker signals that mark completion
        (success or failure); each is connected to the thread's ``quit``.
        Connect result slots on the worker before calling this. ``cancel``
        is the cooperative cancellation request used at shutdown.
        """

        thread = QtCore.QThread()
        worker.moveToThread(thread)
        thread.started.connect(getattr(worker, start_slot))
        for signal in finish_signals:
            # Direct connection: ``QThread.quit`` is documented thread-safe,
            # and a queued connection would deadlock when the GUI thread is
            # blocking in ``wait_for_all`` and cannot deliver the quit.
            signal.connect(thread.quit, QtCore.Qt.DirectConnection)

        task_id = self._next_id
        self._next_id += 1
        self._records[task_id] = _TaskRecord(task_id, str(name), thread, worker, cancel)
        # Bound-method connection: delivered queued on the manager's (GUI)
        # thread, so record cleanup never runs on the worker thread.
        thread.finished.connect(self._sweep_finished)
        logger.debug("Background task started id=%d name=%s", task_id, name)
        thread.start()
        return task_id

    @QtCore.Slot()
    def _sweep_finished(self) -> None:
        for task_id in [tid for tid, record in self._records.items() if record.thread.isFinished()]:
            record = self._records.pop(task_id)
            record.worker.deleteLater()
            record.thread.deleteLater()
            logger.debug("Background task finished id=%d name=%s", task_id, record.name)
            self.task_finished.emit(task_id)

    def running_task_names(self) -> list[str]:
        return [
            record.name for record in self._records.values() if record.thread.isRunning()
        ]

    def has_running_tasks(self) -> bool:
        return any(record.thread.isRunning() for record in self._records.values())

    def is_task_running(self, task_id: int) -> bool:
        record = self._records.get(task_id)
        return bool(record is not None and record.thread.isRunning())

    def request_cancel_all(self) -> None:
        """Ask every running task to stop cooperatively."""

        for record in list(self._records.values()):
            if record.cancel is None:
                continue
            try:
                record.cancel()
            except Exception:
                logger.exception(
                    "Cancel request failed task=%s name=%s", record.task_id, record.name
                )

    def wait_for_all(self, timeout_ms: int) -> bool:
        """Wait up to ``timeout_ms`` for all tasks; return whether all finished.

        This blocks the calling thread; use only for short grace periods.
        The shutdown dialog covers longer waits without blocking the GUI.
        """

        deadline = time.monotonic() + max(0, int(timeout_ms)) / 1000.0
        for record in list(self._records.values()):
            remaining_ms = max(0, int((deadline - time.monotonic()) * 1000))
            record.thread.wait(remaining_ms)
        return not self.has_running_tasks()


_MANAGER: BackgroundTaskManager | None = None


def get_background_task_manager() -> BackgroundTaskManager:
    """Return the process-wide task manager, creating it on first use."""

    global _MANAGER
    if _MANAGER is None:
        _MANAGER = BackgroundTaskManager()
    return _MANAGER
