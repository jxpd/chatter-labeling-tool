# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Small wait dialog shown when background tasks outlive the main window.

The main window hides immediately on close; this dialog keeps the process
alive until the remaining background computations have finished on their
own. Native computations such as ML inference cannot be interrupted
mid-call, and ``QThread.terminate()`` is not an option, so waiting is the
only safe exit path.
"""

from __future__ import annotations

from PySide6 import QtCore, QtWidgets

from labeling_tool.ui.background_tasks import (
    BackgroundTaskManager,
)


class _BackgroundShutdownDialog(QtWidgets.QDialog):
    def __init__(self, manager: BackgroundTaskManager) -> None:
        super().__init__(None)
        self._manager = manager
        self.setWindowTitle("Finishing Background Tasks")
        self.setModal(True)
        self.setMinimumWidth(420)

        layout = QtWidgets.QVBoxLayout(self)
        self._label = QtWidgets.QLabel()
        self._label.setWordWrap(True)
        layout.addWidget(self._label)
        bar = QtWidgets.QProgressBar()
        bar.setRange(0, 0)
        layout.addWidget(bar)

        self._timer = QtCore.QTimer(self)
        self._timer.setInterval(200)
        self._timer.timeout.connect(self._poll)
        self._timer.start()
        self._poll()

    def _poll(self) -> None:
        names = self._manager.running_task_names()
        if not names:
            self._timer.stop()
            self.accept()
            return
        shown = ", ".join(names[:3]) + (" ..." if len(names) > 3 else "")
        self._label.setText(
            "Waiting for background computations to finish so the "
            f"application can exit safely:\n{shown}"
        )

    def closeEvent(self, event) -> None:  # noqa: N802 - keep waiting; closing
        # the dialog must not abandon running threads.
        if self._manager.has_running_tasks():
            event.ignore()
        else:
            event.accept()


def wait_for_background_tasks_on_exit(
    manager: BackgroundTaskManager,
    *,
    grace_ms: int = 200,
) -> None:
    """Block application exit until all background tasks have finished.

    Cancellation is requested first; tasks that finish within the short
    grace period never show a dialog.
    """

    manager.request_cancel_all()
    if manager.wait_for_all(grace_ms):
        return
    dialog = _BackgroundShutdownDialog(manager)
    dialog.exec()
