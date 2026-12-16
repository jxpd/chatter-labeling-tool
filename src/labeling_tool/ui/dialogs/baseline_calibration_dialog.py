# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""GUI dialog for calibrating the air-cut baseline of a machine.

Runs in a QThread so the UI does not block during calculation.
"""

from __future__ import annotations

import math
from typing import Optional

from PySide6 import QtCore, QtWidgets


class _CalibrationWorker(QtCore.QObject):
    progressed = QtCore.Signal(str)
    finished = QtCore.Signal(dict)
    failed = QtCore.Signal(str)

    def __init__(
        self,
        machine_name: str,
        labels_dir: str,
        data_dir: str,
        project_key: str | None = None,
    ) -> None:
        super().__init__()
        self._machine_name = machine_name
        self._labels_dir = labels_dir
        self._data_dir = data_dir
        self._project_key = str(project_key or "")
        self._cancel_requested = False

    def request_cancel(self) -> None:
        self._cancel_requested = True

    @QtCore.Slot()
    def run(self) -> None:
        try:
            from labeling_tool.ml.engagement_gate import (
                calibrate_machine_baseline,
            )

            def _progress_cb(msg: str) -> None:
                # Check cancellation cooperatively between label files.
                if self._cancel_requested:
                    raise InterruptedError("Calibration canceled by user.")
                self.progressed.emit(str(msg))

            baseline = calibrate_machine_baseline(
                self._machine_name,
                labels_dir=self._labels_dir,
                data_dir=self._data_dir,
                **(
                    {"project_key": self._project_key}
                    if self._project_key
                    else {}
                ),
                progress_cb=_progress_cb,
            )
            self.finished.emit(dict(baseline))
        except InterruptedError as exc:
            self.failed.emit(str(exc))
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(str(exc))


class _CalibrationDialogBridge(QtCore.QObject):
    """Main-thread receiver for worker signals.

    PySide can otherwise invoke plain Python callbacks in the worker thread.
    On macOS that crashes as soon as a callback touches QWidget/AppKit state.
    """

    def __init__(
        self,
        *,
        progress: QtWidgets.QProgressDialog,
        thread: QtCore.QThread,
        machine_name: str,
        result: dict[str, object],
    ) -> None:
        super().__init__(progress)
        self._progress = progress
        self._thread = thread
        self._machine_name = machine_name
        self._result = result

    @QtCore.Slot(str)
    def on_progress(self, msg: str) -> None:
        self._progress.setLabelText(f"Calibrating '{self._machine_name}' ...\n{msg}")

    @QtCore.Slot(dict)
    def on_finished(self, baseline: dict) -> None:
        self._result["baseline"] = dict(baseline)
        self._thread.quit()

    @QtCore.Slot(str)
    def on_failed(self, msg: str) -> None:
        self._result["error"] = str(msg)
        self._thread.quit()


def run_baseline_calibration_dialog(
    parent: QtWidgets.QWidget,
    *,
    machine_name: str,
    labels_dir: str,
    data_dir: str,
    project_key: str | None = None,
) -> Optional[dict]:
    """Show a modal progress dialog and run ``calibrate_machine_baseline``
    in a worker thread. Returns the baseline dict on success, otherwise None.
    """
    progress = QtWidgets.QProgressDialog(
        f"Calibrating Air-Cut-Baseline for '{machine_name}' ...",
        "Cancel",
        0,
        0,
        parent,
    )
    progress.setWindowTitle("Baseline Calibration")
    progress.setWindowModality(QtCore.Qt.WindowModal)
    progress.setMinimumDuration(0)
    progress.setAutoReset(False)
    progress.setAutoClose(False)
    progress.setValue(0)

    thread = QtCore.QThread(parent)
    worker = _CalibrationWorker(
        machine_name,
        labels_dir,
        data_dir,
        project_key=project_key,
    )
    worker.moveToThread(thread)

    result: dict[str, object] = {"baseline": None, "error": None}
    bridge = _CalibrationDialogBridge(
        progress=progress,
        thread=thread,
        machine_name=machine_name,
        result=result,
    )

    def on_cancel() -> None:
        worker.request_cancel()
        progress.setLabelText("Cancel requested ...")

    thread.started.connect(worker.run)
    worker.progressed.connect(bridge.on_progress, QtCore.Qt.QueuedConnection)
    worker.finished.connect(bridge.on_finished, QtCore.Qt.QueuedConnection)
    worker.failed.connect(bridge.on_failed, QtCore.Qt.QueuedConnection)
    progress.canceled.connect(on_cancel)
    thread.finished.connect(progress.close, QtCore.Qt.QueuedConnection)

    thread.start()
    # Blocks until progress.close() is invoked (which happens on thread.finished).
    progress.exec()
    thread.wait()
    worker.deleteLater()
    thread.deleteLater()

    if result["error"]:
        QtWidgets.QMessageBox.critical(
            parent,
            "Baseline Calibration Failed",
            str(result["error"]),
        )
        return None

    baseline = result["baseline"]
    if not isinstance(baseline, dict):
        return None

    def format_value(value: object) -> str:
        if value is None:
            return "-"
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            return "-"
        if not math.isfinite(numeric):
            return "-"
        return f"{numeric:.6g}"

    summary = (
        f"Baseline for '{machine_name}' saved.\n\n"
        f"Total windows:  {baseline.get('n_windows')}\n"
        f"Files benutzt: {baseline.get('n_files_used')}\n"
        f"RMS median:       {format_value(baseline.get('rms_median'))}\n"
        f"RMS MAD-sigma:    {format_value(baseline.get('rms_mad_sigma'))}\n"
        f"TPF ratio median: {format_value(baseline.get('tpf_ratio_median'))}\n"
        f"TPF MAD-sigma:    {format_value(baseline.get('tpf_ratio_mad_sigma'))}"
    )
    QtWidgets.QMessageBox.information(
        parent,
        "Baseline Calibration erfolgreich",
        summary,
    )
    return baseline
