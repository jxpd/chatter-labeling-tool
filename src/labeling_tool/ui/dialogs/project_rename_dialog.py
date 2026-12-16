# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Responsive project-rename dialog with progress and cooperative cancellation."""

from __future__ import annotations

from threading import Event
from typing import Any

from PySide6 import QtCore, QtWidgets

from labeling_tool.services.project_service import (
    ProjectOperationCanceled,
    rename_project,
)


class ProjectRenameCanceled(RuntimeError):
    """Raised after the user canceled a rename and rollback completed."""


class _ProjectRenameProgressDialog(QtWidgets.QDialog):
    """Keep the GUI responsive while preventing unsafe project interaction."""

    canceled = QtCore.Signal()

    def __init__(self, *, old_name: str, new_name: str, parent=None) -> None:
        super().__init__(parent)
        self._cancel_emitted = False
        self._finished = False
        self.setWindowTitle("Rename Project")
        self.setWindowModality(QtCore.Qt.WindowModal)
        self.setMinimumWidth(580)

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(10)

        self.title_label = QtWidgets.QLabel(f"Renaming '{old_name}' to '{new_name}'")
        self.title_label.setStyleSheet("font-weight: 600;")
        layout.addWidget(self.title_label)

        self.status_label = QtWidgets.QLabel("Preparing project rename ...")
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)

        self.progress_bar = QtWidgets.QProgressBar()
        self.progress_bar.setRange(0, 0)
        layout.addWidget(self.progress_bar)

        detail_label = QtWidgets.QLabel(
            "The project is temporarily unavailable while files and saved "
            "annotations are updated. Canceling restores the previous state."
        )
        detail_label.setWordWrap(True)
        detail_label.setStyleSheet("color: #666;")
        layout.addWidget(detail_label)

        button_row = QtWidgets.QHBoxLayout()
        button_row.addStretch(1)
        self.cancel_button = QtWidgets.QPushButton("Cancel")
        self.cancel_button.clicked.connect(self._request_cancel)
        button_row.addWidget(self.cancel_button)
        layout.addLayout(button_row)

    @QtCore.Slot(str, int, int)
    def set_progress(self, message: str, completed: int, total: int) -> None:
        completed_value = max(0, int(completed))
        total_value = max(0, int(total))
        if total_value > 0:
            self.progress_bar.setRange(0, total_value)
            self.progress_bar.setValue(min(completed_value, total_value))
            self.status_label.setText(
                f"{str(message)}\n{min(completed_value, total_value)} of {total_value}"
            )
        else:
            self.progress_bar.setRange(0, 0)
            self.status_label.setText(str(message))

    def finish(self) -> None:
        self._finished = True
        self.accept()

    def reject(self) -> None:  # noqa: N802
        if self._finished:
            super().reject()
            return
        self._request_cancel()

    def _request_cancel(self) -> None:
        if self._cancel_emitted:
            return
        self._cancel_emitted = True
        self.cancel_button.setEnabled(False)
        self.status_label.setText(
            "Cancel requested. Waiting for the current file operation and restoring "
            "the previous project state ..."
        )
        self.canceled.emit()


class _ProjectRenameWorker(QtCore.QObject):
    progressed = QtCore.Signal(str, int, int)
    finished = QtCore.Signal(object)
    failed = QtCore.Signal(object)
    canceled = QtCore.Signal(str)

    def __init__(
        self,
        *,
        data_dir: str,
        label_dir: str,
        project_key: str,
        project_path: str,
        new_project_name: str,
    ) -> None:
        super().__init__()
        self._data_dir = str(data_dir)
        self._label_dir = str(label_dir)
        self._project_key = str(project_key)
        self._project_path = str(project_path)
        self._new_project_name = str(new_project_name)
        self._cancel_event = Event()

    def request_cancel(self) -> None:
        """Thread-safe cancellation request checked between filesystem steps."""

        self._cancel_event.set()

    @QtCore.Slot()
    def run(self) -> None:
        try:
            result = rename_project(
                data_dir=self._data_dir,
                label_dir=self._label_dir,
                project_key=self._project_key,
                project_path=self._project_path,
                new_project_name=self._new_project_name,
                progress_callback=self.progressed.emit,
                cancel_callback=self._cancel_event.is_set,
            )
            self.finished.emit(result)
        except ProjectOperationCanceled as exc:
            self.canceled.emit(str(exc))
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(exc)


class _ProjectRenameBridge(QtCore.QObject):
    """Receive worker outcomes on the GUI thread and stop its event loop."""

    def __init__(
        self,
        *,
        thread: QtCore.QThread,
        result: dict[str, Any],
        parent: QtCore.QObject,
    ) -> None:
        super().__init__(parent)
        self._thread = thread
        self._result = result

    @QtCore.Slot(object)
    def on_finished(self, operation: object) -> None:
        self._result["operation"] = operation
        self._thread.quit()

    @QtCore.Slot(object)
    def on_failed(self, error: object) -> None:
        self._result["error"] = error
        self._thread.quit()

    @QtCore.Slot(str)
    def on_canceled(self, message: str) -> None:
        self._result["canceled"] = str(message) or "Project rename canceled by user."
        self._thread.quit()


def run_project_rename_dialog(
    parent: QtWidgets.QWidget,
    *,
    data_dir: str,
    label_dir: str,
    project_key: str,
    project_path: str,
    old_project_name: str,
    new_project_name: str,
):
    """Run a transactional project rename without blocking the GUI event loop."""

    progress = _ProjectRenameProgressDialog(
        old_name=old_project_name,
        new_name=new_project_name,
        parent=parent,
    )
    thread = QtCore.QThread(parent)
    worker = _ProjectRenameWorker(
        data_dir=data_dir,
        label_dir=label_dir,
        project_key=project_key,
        project_path=project_path,
        new_project_name=new_project_name,
    )
    worker.moveToThread(thread)

    result: dict[str, Any] = {"operation": None, "error": None, "canceled": None}
    bridge = _ProjectRenameBridge(thread=thread, result=result, parent=progress)

    thread.started.connect(worker.run)
    worker.progressed.connect(progress.set_progress, QtCore.Qt.QueuedConnection)
    worker.finished.connect(bridge.on_finished, QtCore.Qt.QueuedConnection)
    worker.failed.connect(bridge.on_failed, QtCore.Qt.QueuedConnection)
    worker.canceled.connect(bridge.on_canceled, QtCore.Qt.QueuedConnection)

    def on_cancel() -> None:
        # Do not queue this call onto the worker thread: its event loop is busy
        # inside ``run``. Setting the threading event directly is safe.
        worker.request_cancel()

    progress.canceled.connect(on_cancel)
    thread.finished.connect(progress.finish, QtCore.Qt.QueuedConnection)

    thread.start()
    progress.exec()
    thread.wait()
    worker.deleteLater()
    thread.deleteLater()

    if result["canceled"]:
        raise ProjectRenameCanceled(str(result["canceled"]))
    error = result["error"]
    if error is not None:
        if isinstance(error, BaseException):
            raise error
        raise RuntimeError(str(error))
    operation = result["operation"]
    if operation is None:
        raise RuntimeError("Project rename did not return an operation result.")
    return operation


__all__ = [
    "ProjectRenameCanceled",
    "run_project_rename_dialog",
]
