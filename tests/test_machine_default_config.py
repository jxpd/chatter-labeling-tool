# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Tests for persistent user-specific machine metadata defaults."""

from __future__ import annotations

import json

import pytest

from labeling_tool.core import data_utils


def test_set_machine_default_value_updates_memory_and_atomic_override(
    tmp_path,
    monkeypatch,
) -> None:
    config_path = tmp_path / "machine_defaults.json"
    monkeypatch.setattr(
        data_utils,
        "MACHINE_DEFAULTS",
        {"Example Mill One": {"num_teeth": 3}},
    )
    monkeypatch.setattr(
        data_utils,
        "get_user_config_override_path",
        lambda _filename: str(config_path),
    )

    result = data_utils.set_machine_default_value(
        "Example Mill One",
        "sample_rate",
        5_120.0,
    )

    assert data_utils.get_machine_default_value(
        "Example Mill One",
        "sample_rate",
    ) == 5_120.0
    assert json.loads(config_path.read_text(encoding="utf-8")) == {
        "Example Mill One": {
            "num_teeth": 3,
            "sample_rate": 5_120.0,
        }
    }
    assert result["config_path"] == str(config_path)
    assert result["machine_key"] == "Example Mill One"
    assert result["overwrote"] is False


def test_set_machine_default_value_rolls_back_memory_after_write_failure(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        data_utils,
        "MACHINE_DEFAULTS",
        {"Example Mill One": {"num_teeth": 3}},
    )
    monkeypatch.setattr(
        data_utils,
        "save_config_json",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            OSError("disk unavailable")
        ),
    )

    with pytest.raises(OSError, match="disk unavailable"):
        data_utils.set_machine_default_value(
            "Example Mill One",
            "sample_rate",
            5_120.0,
        )

    assert data_utils.MACHINE_DEFAULTS == {
        "Example Mill One": {"num_teeth": 3}
    }
