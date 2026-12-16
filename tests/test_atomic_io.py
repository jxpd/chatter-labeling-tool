# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Crash-safety tests for the atomic write helpers."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from labeling_tool import atomic_io
from labeling_tool.atomic_io import (
    atomic_write_bytes,
    atomic_write_json,
    atomic_write_text,
    backup_path_for,
)


def _leftover_temp_files(directory: Path) -> list[str]:
    return [name for name in os.listdir(directory) if name.endswith(".tmp")]


def test_atomic_write_json_creates_file_without_temp_leftovers(tmp_path: Path) -> None:
    target = tmp_path / "nested" / "settings.json"

    backup = atomic_write_json(target, {"value": 1}, sort_keys=True)

    assert backup is None
    assert json.loads(target.read_text(encoding="utf-8")) == {"value": 1}
    assert target.read_text(encoding="utf-8").endswith("\n")
    assert _leftover_temp_files(target.parent) == []


def test_atomic_write_backup_preserves_previous_content(tmp_path: Path) -> None:
    target = tmp_path / "labels.json"
    atomic_write_json(target, {"version": 1})

    backup = atomic_write_json(target, {"version": 2}, backup=True)

    assert backup == backup_path_for(target)
    assert json.loads(target.read_text(encoding="utf-8")) == {"version": 2}
    assert json.loads(Path(backup).read_text(encoding="utf-8")) == {"version": 1}


def test_atomic_write_without_backup_keeps_existing_backup_untouched(tmp_path: Path) -> None:
    target = tmp_path / "labels.json"
    atomic_write_json(target, {"version": 1})
    atomic_write_json(target, {"version": 2}, backup=True)

    atomic_write_json(target, {"version": 3})

    assert json.loads(target.read_text(encoding="utf-8")) == {"version": 3}
    assert json.loads(Path(backup_path_for(target)).read_text(encoding="utf-8")) == {"version": 1}


def test_failed_replace_leaves_target_intact(tmp_path: Path, monkeypatch) -> None:
    target = tmp_path / "labels.json"
    atomic_write_text(target, "old content")

    def _failing_replace(src: str, dst: str) -> None:
        raise OSError("simulated crash during replace")

    monkeypatch.setattr(atomic_io.os, "replace", _failing_replace)
    with pytest.raises(OSError, match="simulated crash"):
        atomic_write_text(target, "new content")
    monkeypatch.undo()

    assert target.read_text(encoding="utf-8") == "old content"
    assert _leftover_temp_files(tmp_path) == []


def test_serialization_error_does_not_touch_target(tmp_path: Path) -> None:
    target = tmp_path / "labels.json"
    atomic_write_json(target, {"version": 1})

    with pytest.raises(TypeError):
        atomic_write_json(target, {"bad": object()}, backup=True)

    assert json.loads(target.read_text(encoding="utf-8")) == {"version": 1}
    assert not os.path.exists(backup_path_for(target))
    assert _leftover_temp_files(tmp_path) == []


def test_atomic_write_bytes_roundtrip(tmp_path: Path) -> None:
    target = tmp_path / "blob.bin"
    payload = bytes(range(256))

    atomic_write_bytes(target, payload)

    assert target.read_bytes() == payload
