# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Modal worker dialog for loading measurements without blocking Qt."""

from __future__ import annotations

import os
from typing import Any

from PySide6 import QtCore, QtWidgets


class MeasurementLoadCanceled(RuntimeError):
    """Raised when the user cancels a measurement load."""


class _MeasurementLoadProgressDialog(QtWidgets.QDialog):
    canceled = QtCore.Signal()

    def __init__(self, *, action_label: str, file_name: str, parent=None) -> None:
        super().__init__(parent)
        self._cancel_emitted = False
        self._finished = False
        self.setWindowTitle(action_label)
        self.setWindowModality(QtCore.Qt.WindowModal)
        self.setMinimumWidth(560)

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(10)

        self.label = QtWidgets.QLabel(f"{action_label}: {file_name}")
        self.label.setWordWrap(True)
        layout.addWidget(self.label)

        self.progress_bar = QtWidgets.QProgressBar()
        self.progress_bar.setRange(0, 0)
        layout.addWidget(self.progress_bar)

        button_row = QtWidgets.QHBoxLayout()
        button_row.addStretch(1)
        self.cancel_button = QtWidgets.QPushButton("Cancel")
        self.cancel_button.clicked.connect(self._request_cancel)
        button_row.addWidget(self.cancel_button)
        layout.addLayout(button_row)

    def setLabelText(self, text: str) -> None:  # noqa: N802
        self.label.setText(str(text))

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
        self.canceled.emit()


class _MeasurementLoadWorker(QtCore.QObject):
    progressed = QtCore.Signal(str)
    finished = QtCore.Signal(object)
    failed = QtCore.Signal(object)
    canceled = QtCore.Signal(str)

    def __init__(
        self,
        file_path: str,
        *,
        data_dir: str | None,
        output_dir: str | None,
        allow_length_mismatch: bool = False,
        metadata_overrides: dict[str, Any] | None = None,
        preferred_annotation_path: str | None = None,
    ) -> None:
        super().__init__()
        self._file_path = file_path
        self._data_dir = data_dir
        self._output_dir = output_dir
        self._allow_length_mismatch = bool(allow_length_mismatch)
        self._metadata_overrides = dict(metadata_overrides or {})
        self._preferred_annotation_path = preferred_annotation_path
        self._cancel_requested = False

    def request_cancel(self) -> None:
        self._cancel_requested = True

    def is_cancel_requested(self) -> bool:
        return bool(self._cancel_requested)

    @QtCore.Slot()
    def run(self) -> None:
        try:
            from labeling_tool.ui.document_loader import (
                load_measurement_document,
            )

            document = load_measurement_document(
                self._file_path,
                data_dir=self._data_dir,
                output_dir=self._output_dir,
                progress_callback=self.progressed.emit,
                cancel_callback=self.is_cancel_requested,
                allow_length_mismatch=self._allow_length_mismatch,
                metadata_overrides=self._metadata_overrides,
                preferred_annotation_path=self._preferred_annotation_path,
            )
            if self.is_cancel_requested():
                raise InterruptedError("Measurement load canceled by user.")
            self.finished.emit(document)
        except InterruptedError as exc:
            self.canceled.emit(str(exc))
        except Exception as exc:  # noqa: BLE001
            # Emit the exception object so typed errors (e.g. LabelLoadError)
            # survive the thread boundary for the recovery flow.
            self.failed.emit(exc)


class _MeasurementLoadBridge(QtCore.QObject):
    """Main-thread receiver for worker signals."""

    def __init__(
        self,
        *,
        progress: _MeasurementLoadProgressDialog,
        thread: QtCore.QThread,
        result: dict[str, Any],
        action_label: str,
        file_name: str,
    ) -> None:
        super().__init__(progress)
        self._progress = progress
        self._thread = thread
        self._result = result
        self._action_label = action_label
        self._file_name = file_name

    @QtCore.Slot(str)
    def on_progress(self, message: str) -> None:
        self._progress.setLabelText(
            f"{self._action_label}: {self._file_name}\n{str(message)}"
        )

    @QtCore.Slot(object)
    def on_finished(self, document: object) -> None:
        self._result["document"] = document
        self._thread.quit()

    @QtCore.Slot(object)
    def on_failed(self, error: object) -> None:
        self._result["error"] = error
        self._thread.quit()

    @QtCore.Slot(str)
    def on_canceled(self, message: str) -> None:
        self._result["canceled"] = str(message) or "Measurement load canceled by user."
        self._thread.quit()


def run_measurement_load_dialog(
    parent: QtWidgets.QWidget,
    file_path: str,
    *,
    data_dir: str | None,
    output_dir: str | None,
    action_label: str = "Loading file",
    allow_length_mismatch: bool = False,
    metadata_overrides: dict[str, Any] | None = None,
    preferred_annotation_path: str | None = None,
):
    """Load a measurement in a QThread and return the resulting document."""
    file_name = os.path.basename(file_path)
    progress = _MeasurementLoadProgressDialog(
        action_label=action_label,
        file_name=file_name,
        parent=parent,
    )

    thread = QtCore.QThread(parent)
    worker = _MeasurementLoadWorker(
        file_path,
        data_dir=data_dir,
        output_dir=output_dir,
        allow_length_mismatch=allow_length_mismatch,
        metadata_overrides=metadata_overrides,
        preferred_annotation_path=preferred_annotation_path,
    )
    worker.moveToThread(thread)

    result: dict[str, Any] = {"document": None, "error": None, "canceled": None}
    bridge = _MeasurementLoadBridge(
        progress=progress,
        thread=thread,
        result=result,
        action_label=action_label,
        file_name=file_name,
    )

    def on_cancel() -> None:
        worker.request_cancel()
        progress.setLabelText(f"Cancel requested: {file_name}\nWaiting for current step ...")

    thread.started.connect(worker.run)
    worker.progressed.connect(bridge.on_progress, QtCore.Qt.QueuedConnection)
    worker.finished.connect(bridge.on_finished, QtCore.Qt.QueuedConnection)
    worker.failed.connect(bridge.on_failed, QtCore.Qt.QueuedConnection)
    worker.canceled.connect(bridge.on_canceled, QtCore.Qt.QueuedConnection)
    progress.canceled.connect(on_cancel)
    thread.finished.connect(progress.finish, QtCore.Qt.QueuedConnection)

    thread.start()
    progress.exec()
    thread.wait()
    worker.deleteLater()
    thread.deleteLater()

    if result["canceled"]:
        raise MeasurementLoadCanceled(str(result["canceled"]))
    error = result["error"]
    if error is not None:
        if isinstance(error, BaseException):
            raise error
        raise RuntimeError(str(error))
    document = result["document"]
    if document is None:
        raise RuntimeError("Measurement load did not return a document.")
    return document
