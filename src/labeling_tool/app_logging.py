# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Application logging for packaged and source runs."""

from __future__ import annotations

import logging
import os
import platform
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import TextIO

from labeling_tool.runtime_config import (
    get_default_log_dir,
    is_packaged_runtime,
)


_CONFIGURED = False
_LOG_PATH: Path | None = None
_SESSION_LOG_PATH: Path | None = None
_ORIGINAL_STDOUT: TextIO | None = None
_ORIGINAL_STDERR: TextIO | None = None


class _StreamToLogger:
    def __init__(self, logger_name: str, level: int, original: TextIO | None) -> None:
        self._logger = logging.getLogger(logger_name)
        self._level = int(level)
        self._original = original
        self._buffer = ""

    def write(self, text: str) -> int:
        if self._original is not None:
            try:
                self._original.write(text)
            except Exception:
                pass
        self._buffer += str(text)
        while "\n" in self._buffer:
            line, self._buffer = self._buffer.split("\n", 1)
            line = line.rstrip()
            if line:
                self._logger.log(self._level, line)
        return len(text)

    def flush(self) -> None:
        if self._original is not None:
            try:
                self._original.flush()
            except Exception:
                pass
        if self._buffer.strip():
            self._logger.log(self._level, self._buffer.strip())
        self._buffer = ""


def _cleanup_old_session_logs(log_dir: Path, keep: int = 20) -> None:
    try:
        session_logs = sorted(
            log_dir.glob("session-*.log"),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )
    except OSError:
        return
    for path in session_logs[int(keep) :]:
        try:
            path.unlink()
        except OSError:
            pass


def get_latest_log_path() -> Path | None:
    return _LOG_PATH


def get_session_log_path() -> Path | None:
    return _SESSION_LOG_PATH


def setup_app_logging(*, capture_stdio: bool | None = None) -> Path:
    """Configure per-session file logging and return the latest-log path."""
    global _CONFIGURED, _LOG_PATH, _SESSION_LOG_PATH, _ORIGINAL_STDOUT, _ORIGINAL_STDERR

    if _CONFIGURED and _LOG_PATH is not None:
        return _LOG_PATH

    log_dir = Path(get_default_log_dir()).expanduser().resolve(strict=False)
    log_dir.mkdir(parents=True, exist_ok=True)
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    _SESSION_LOG_PATH = log_dir / f"session-{timestamp}-{os.getpid()}.log"
    _LOG_PATH = log_dir / "latest.log"

    formatter = logging.Formatter(
        fmt="%(asctime)s.%(msecs)03d %(levelname)-8s [%(process)d:%(threadName)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)

    for path in (_SESSION_LOG_PATH, _LOG_PATH):
        handler = logging.FileHandler(path, mode="w", encoding="utf-8")
        handler.setLevel(logging.INFO)
        handler.setFormatter(formatter)
        root_logger.addHandler(handler)

    logging.captureWarnings(True)

    def _excepthook(exc_type, exc, tb) -> None:
        logging.getLogger("app.unhandled").critical(
            "Unhandled exception",
            exc_info=(exc_type, exc, tb),
        )
        if hasattr(sys, "__excepthook__"):
            sys.__excepthook__(exc_type, exc, tb)

    sys.excepthook = _excepthook

    def _threading_excepthook(args) -> None:
        logging.getLogger("app.thread").critical(
            "Unhandled thread exception",
            exc_info=(args.exc_type, args.exc_value, args.exc_traceback),
        )

    if hasattr(threading, "excepthook"):
        threading.excepthook = _threading_excepthook

    if capture_stdio is None:
        raw = os.getenv("LABEL_TOOL_LOG_CAPTURE_STDIO")
        if raw in (None, ""):
            capture_stdio = is_packaged_runtime()
        else:
            capture_stdio = raw.strip().lower() in {"1", "true", "yes", "on"}

    if capture_stdio:
        _ORIGINAL_STDOUT = sys.stdout
        _ORIGINAL_STDERR = sys.stderr
        sys.stdout = _StreamToLogger("stdout", logging.INFO, _ORIGINAL_STDOUT)  # type: ignore[assignment]
        sys.stderr = _StreamToLogger("stderr", logging.ERROR, _ORIGINAL_STDERR)  # type: ignore[assignment]

    _cleanup_old_session_logs(log_dir)

    logging.getLogger(__name__).info(
        "Logging initialized latest=%s session=%s packaged=%s python=%s platform=%s argv=%s",
        _LOG_PATH,
        _SESSION_LOG_PATH,
        is_packaged_runtime(),
        sys.version.replace("\n", " "),
        platform.platform(),
        sys.argv,
    )
    _CONFIGURED = True
    return _LOG_PATH


def install_qt_message_logging() -> None:
    try:
        from PySide6 import QtCore
    except Exception:
        return

    qt_logger = logging.getLogger("qt")

    def _qt_message_handler(mode, context, message) -> None:
        level = logging.INFO
        if mode == QtCore.QtMsgType.QtDebugMsg:
            level = logging.DEBUG
        elif mode == QtCore.QtMsgType.QtWarningMsg:
            level = logging.WARNING
        elif mode in (QtCore.QtMsgType.QtCriticalMsg, QtCore.QtMsgType.QtFatalMsg):
            level = logging.ERROR

        location = ""
        try:
            if context.file:
                location = f" ({context.file}:{context.line})"
        except Exception:
            location = ""
        qt_logger.log(level, "%s%s", str(message), location)
        if mode == QtCore.QtMsgType.QtFatalMsg:
            qt_logger.error("Qt fatal message stack:\n%s", "".join(traceback.format_stack()))

    try:
        QtCore.qInstallMessageHandler(_qt_message_handler)
    except Exception:
        logging.getLogger(__name__).exception("Failed to install Qt message handler")
