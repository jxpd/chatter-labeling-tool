# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Tests for non-silent handling of unreadable user config overrides."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from labeling_tool.core import data_utils


def _route_overrides_to(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(
        data_utils,
        "get_user_config_override_path",
        lambda filename: str(tmp_path / filename),
    )
    monkeypatch.setattr(data_utils, "_USER_CONFIG_LOAD_WARNINGS", [])


def test_valid_override_takes_precedence(tmp_path: Path, monkeypatch) -> None:
    _route_overrides_to(tmp_path, monkeypatch)
    (tmp_path / "sensor_factor.json").write_text('{"Machine A": 2.5}', encoding="utf-8")

    loaded = data_utils.load_config_json("sensor_factor.json")

    assert loaded == {"Machine A": 2.5}
    assert data_utils.get_user_config_load_warnings() == []


def test_corrupt_override_falls_back_with_visible_warning(tmp_path: Path, monkeypatch) -> None:
    _route_overrides_to(tmp_path, monkeypatch)
    override_path = tmp_path / "sensor_factor.json"
    override_path.write_text('{"Machine A": 2.5', encoding="utf-8")

    loaded = data_utils.load_config_json("sensor_factor.json")

    assert loaded == {}
    warnings = data_utils.get_user_config_load_warnings()
    assert len(warnings) == 1
    assert str(override_path) in warnings[0]
    # Repeated loads do not duplicate the warning.
    data_utils.load_config_json("sensor_factor.json")
    assert len(data_utils.get_user_config_load_warnings()) == 1


def test_missing_override_is_empty_without_warning(tmp_path: Path, monkeypatch) -> None:
    _route_overrides_to(tmp_path, monkeypatch)

    loaded = data_utils.load_config_json("sensor_factor.json")

    assert loaded == {}
    assert data_utils.get_user_config_load_warnings() == []
