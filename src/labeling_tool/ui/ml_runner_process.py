# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Qt process controller for the JSONL ML runner protocol."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Mapping

from PySide6 import QtCore

from labeling_tool.atomic_io import atomic_write_json


class MlRunnerProcess(QtCore.QObject):
    """Own one ML subprocess and translate JSONL events into Qt signals."""

    progress = QtCore.Signal(str, str, object)
    result = QtCore.Signal(dict)
    error = QtCore.Signal(str, str)
    cancelled = QtCore.Signal()
    finished = QtCore.Signal(bool)
    stalled = QtCore.Signal(str)
    logMessage = QtCore.Signal(str)

    _KILL_TIMEOUT_MS = 5_000
    _HEARTBEAT_WARNING_SECONDS = 5 * 60

    def __init__(self, parent: QtCore.QObject | None = None) -> None:
        super().__init__(parent)
        self._process = QtCore.QProcess(self)
        self._process.setProcessChannelMode(QtCore.QProcess.SeparateChannels)
        self._process.readyReadStandardOutput.connect(self._read_stdout)
        self._process.readyReadStandardError.connect(self._read_stderr)
        self._process.finished.connect(self._on_finished)
        self._process.errorOccurred.connect(self._on_process_error)

        self._stdout_buffer = ""
        self._stderr_tail = ""
        self._request_path: str | None = None
        self._cancel_requested = False
        self._received_result = False
        self._received_error = False
        self._received_cancelled = False
        self._last_progress_monotonic = time.monotonic()
        self._stalled_warning_emitted = False
        self._run_generation = 0

        self._heartbeat_timer = QtCore.QTimer(self)
        self._heartbeat_timer.setInterval(30_000)
        self._heartbeat_timer.timeout.connect(self._check_heartbeat)

    @property
    def is_running(self) -> bool:
        return self._process.state() != QtCore.QProcess.NotRunning

    def start(self, payload: Mapping[str, Any]) -> None:
        """Start the runner with an atomically written temporary request."""

        if self.is_running:
            raise RuntimeError("An ML runner process is already active.")
        handle = tempfile.NamedTemporaryFile(
            prefix="label-tool-ml-request-",
            suffix=".json",
            delete=False,
        )
        request_path = handle.name
        handle.close()
        atomic_write_json(request_path, dict(payload), sort_keys=True)

        self._request_path = request_path
        self._stdout_buffer = ""
        self._stderr_tail = ""
        self._cancel_requested = False
        self._received_result = False
        self._received_error = False
        self._received_cancelled = False
        self._last_progress_monotonic = time.monotonic()
        self._stalled_warning_emitted = False
        self._run_generation += 1

        project_root = Path(__file__).resolve().parents[3]
        source_root = project_root / "src"
        self._process.setWorkingDirectory(str(project_root))
        environment = QtCore.QProcessEnvironment.systemEnvironment()
        python_path_parts = [str(source_root)]
        existing_python_path = environment.value("PYTHONPATH")
        if existing_python_path:
            python_path_parts.append(existing_python_path)
        environment.insert("PYTHONPATH", os.pathsep.join(python_path_parts))
        self._process.setProcessEnvironment(environment)
        self._heartbeat_timer.start()
        arguments = (
            ["--ml-runner", request_path]
            if bool(getattr(sys, "frozen", False))
            else [
                "-m",
                "labeling_tool.ml.training_runner",
                request_path,
            ]
        )
        self._process.start(sys.executable, arguments)

    def cancel(self) -> None:
        """Request graceful termination, then kill after a bounded timeout."""

        if not self.is_running:
            return
        self._cancel_requested = True
        generation = self._run_generation
        self._process.terminate()
        QtCore.QTimer.singleShot(
            self._KILL_TIMEOUT_MS,
            lambda: self._kill_if_same_run(generation),
        )

    def shutdown(self, timeout_ms: int = 6_000) -> bool:
        """Cancel a running child and wait briefly during application exit."""

        if not self.is_running:
            return True
        self.cancel()
        if self._process.waitForFinished(max(0, int(timeout_ms))):
            return True
        self._process.kill()
        return self._process.waitForFinished(1_000)

    def _kill_if_same_run(self, generation: int) -> None:
        if generation == self._run_generation and self.is_running:
            self._process.kill()

    def _read_stdout(self) -> None:
        raw = bytes(self._process.readAllStandardOutput()).decode(
            "utf-8",
            errors="replace",
        )
        self.consume_stdout_text(raw)

    def consume_stdout_text(self, text: str, *, final: bool = False) -> None:
        """Consume protocol text; exposed for deterministic parser tests."""

        self._stdout_buffer += str(text)
        lines = self._stdout_buffer.splitlines(keepends=True)
        self._stdout_buffer = ""
        for line in lines:
            if line.endswith(("\n", "\r")):
                self._handle_protocol_line(line.strip())
            else:
                self._stdout_buffer = line
        if final and self._stdout_buffer.strip():
            self._handle_protocol_line(self._stdout_buffer.strip())
            self._stdout_buffer = ""

    def _handle_protocol_line(self, line: str) -> None:
        if not line:
            return
        try:
            event = json.loads(line)
        except ValueError:
            self.logMessage.emit(line)
            return
        if not isinstance(event, dict):
            self.logMessage.emit(line)
            return
        event_type = str(event.get("type") or "")
        if event_type == "progress":
            self._last_progress_monotonic = time.monotonic()
            self._stalled_warning_emitted = False
            self.progress.emit(
                str(event.get("stage") or "running"),
                str(event.get("message") or ""),
                event.get("fraction"),
            )
        elif event_type == "result":
            self._received_result = True
            self.result.emit(dict(event))
        elif event_type == "error":
            self._received_error = True
            self.error.emit(
                str(event.get("message") or "ML runner failed."),
                str(event.get("traceback") or ""),
            )
        elif event_type == "cancelled":
            self._cancel_requested = True
            self._received_cancelled = True
            self.cancelled.emit()
        else:
            self.logMessage.emit(line)

    def _read_stderr(self) -> None:
        text = bytes(self._process.readAllStandardError()).decode(
            "utf-8",
            errors="replace",
        )
        if not text:
            return
        self._stderr_tail = (self._stderr_tail + text)[-16_000:]
        self.logMessage.emit(text.rstrip())

    def _on_process_error(self, process_error: QtCore.QProcess.ProcessError) -> None:
        if self._cancel_requested:
            return
        if process_error == QtCore.QProcess.FailedToStart:
            self._received_error = True
            self.error.emit(
                "The ML runner process could not be started.",
                self._process.errorString(),
            )

    def _on_finished(
        self,
        exit_code: int,
        _exit_status: QtCore.QProcess.ExitStatus,
    ) -> None:
        self._read_stdout()
        self.consume_stdout_text("", final=True)
        self._read_stderr()
        self._heartbeat_timer.stop()

        cancelled = self._cancel_requested or int(exit_code) == 2
        if (
            cancelled
            and not self._received_result
            and not self._received_cancelled
        ):
            self.cancelled.emit()
        elif (
            int(exit_code) != 0
            and not self._received_error
            and not self._received_result
        ):
            self._received_error = True
            self.error.emit(
                f"ML runner exited with code {int(exit_code)}.",
                self._stderr_tail,
            )

        success = bool(self._received_result and int(exit_code) == 0)
        self._cleanup_request_file()
        self.finished.emit(success)

    def _check_heartbeat(self) -> None:
        if not self.is_running or self._stalled_warning_emitted:
            return
        elapsed = time.monotonic() - self._last_progress_monotonic
        if elapsed <= self._HEARTBEAT_WARNING_SECONDS:
            return
        self._stalled_warning_emitted = True
        self.stalled.emit(
            "The ML process has emitted no heartbeat for more than five minutes. "
            "It may be stuck; you can cancel it safely."
        )

    def _cleanup_request_file(self) -> None:
        path = self._request_path
        self._request_path = None
        if not path:
            return
        try:
            os.unlink(path)
        except OSError:
            pass


__all__ = ["MlRunnerProcess"]
