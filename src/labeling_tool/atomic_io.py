# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Atomic file writes with optional backup of the previous file version.

All writers follow the same crash-safe sequence: the payload is serialized
first, written to a temporary file in the target directory, flushed and
fsynced, and then moved over the target with ``os.replace``. A crash at any
point leaves either the complete old file or the complete new file on disk,
never a partial write.
"""

from __future__ import annotations

import json
import os
import tempfile
from typing import Any

BACKUP_SUFFIX = ".bak"


def backup_path_for(path: str | os.PathLike) -> str:
    """Return the backup path used by the atomic writers for ``path``."""

    return f"{os.fspath(path)}{BACKUP_SUFFIX}"


def _fsync_directory(directory: str) -> None:
    # Directory fsync is a POSIX-only durability improvement; Windows has no
    # equivalent and the rename itself is already atomic there.
    if os.name != "posix":
        return
    try:
        dir_fd = os.open(directory, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(dir_fd)
    except OSError:
        pass
    finally:
        os.close(dir_fd)


def _replace_with_temp_file(target_path: str, data: bytes) -> None:
    directory = os.path.dirname(target_path) or "."
    fd, temp_path = tempfile.mkstemp(
        prefix=f"{os.path.basename(target_path)}.",
        suffix=".tmp",
        dir=directory,
    )
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, target_path)
    except BaseException:
        try:
            os.unlink(temp_path)
        except OSError:
            pass
        raise
    _fsync_directory(directory)


def atomic_write_bytes(
    path: str | os.PathLike,
    data: bytes,
    *,
    backup: bool = False,
) -> str | None:
    """Atomically write ``data`` to ``path``.

    With ``backup=True`` the previous file content is preserved as
    ``<path>.bak`` (itself written atomically) before the target is replaced,
    so the last good version stays recoverable. Returns the backup path when
    a backup was written, otherwise ``None``.
    """

    target_path = os.path.abspath(os.fspath(path))
    os.makedirs(os.path.dirname(target_path), exist_ok=True)

    written_backup: str | None = None
    if backup and os.path.exists(target_path):
        with open(target_path, "rb") as handle:
            previous = handle.read()
        written_backup = backup_path_for(target_path)
        _replace_with_temp_file(written_backup, previous)

    _replace_with_temp_file(target_path, data)
    return written_backup


def atomic_write_text(
    path: str | os.PathLike,
    text: str,
    *,
    encoding: str = "utf-8",
    backup: bool = False,
) -> str | None:
    """Atomically write ``text`` to ``path``. See :func:`atomic_write_bytes`."""

    return atomic_write_bytes(path, str(text).encode(encoding), backup=backup)


def atomic_write_json(
    path: str | os.PathLike,
    payload: Any,
    *,
    indent: int = 2,
    ensure_ascii: bool = False,
    sort_keys: bool = False,
    trailing_newline: bool = True,
    backup: bool = False,
) -> str | None:
    """Atomically serialize ``payload`` as JSON and write it to ``path``.

    Serialization happens before any file is touched, so a non-serializable
    payload cannot truncate or corrupt the existing file.
    """

    text = json.dumps(payload, indent=indent, ensure_ascii=ensure_ascii, sort_keys=sort_keys)
    if trailing_newline:
        text += "\n"
    return atomic_write_text(path, text, backup=backup)
