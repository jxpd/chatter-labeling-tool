# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Tests for folder-authoritative, project-specific machine settings."""

from __future__ import annotations

import json
from pathlib import Path
from uuid import UUID

import numpy as np

from labeling_tool.core import data_utils
from labeling_tool.services.machine_identity import (
    normalize_machine_scopes,
    project_machine_identity_from_path,
    project_machine_identity_from_relpath,
)
from labeling_tool.services.project_machine_config import (
    PROJECT_MACHINE_CONFIG_FILENAME,
    build_project_machine_config,
    ensure_project_machine_config,
    load_project_machine_config,
    rewrite_project_machine_config_identity,
    write_project_machine_config,
)


def _measurement_path(tmp_path: Path, machine_name: str, filename: str) -> tuple[Path, Path]:
    data_dir = tmp_path / "measurement_data"
    path = data_dir / "Public Benchmark" / machine_name / filename
    path.parent.mkdir(parents=True)
    path.write_bytes(b"measurement")
    return data_dir, path


def test_project_machine_identity_requires_exact_three_part_layout(tmp_path: Path) -> None:
    data_dir, path = _measurement_path(tmp_path, "Machine B", "run_other-station.mat")

    identity = project_machine_identity_from_path(path, data_dir=data_dir)

    assert identity is not None
    assert identity.project_key == "public-benchmark"
    assert identity.machine_name == "Machine B"
    assert identity.scope_key == "public-benchmark/machine_b"
    assert project_machine_identity_from_relpath("Project/Machine/file.mat") is not None
    assert project_machine_identity_from_relpath("Machine/file.mat") is None
    assert project_machine_identity_from_relpath("Project/Machine/nested/file.mat") is None


def test_filename_tokens_cannot_override_project_machine_folder(tmp_path: Path) -> None:
    data_dir, path = _measurement_path(tmp_path, "Machine B", "trial_other-station.mat")

    metadata = data_utils.parse_metadata_from_filename(path, data_dir=data_dir)

    assert metadata["machine"] == "Machine B"
    assert metadata["machine_source"] == "Project machine folder"
    assert metadata["project_key"] == "public-benchmark"
    assert metadata["project_machine_key"] == "public-benchmark/machine_b"


def test_project_machine_config_supplies_public_defaults_and_frf(tmp_path: Path) -> None:
    data_dir, path = _measurement_path(tmp_path, "Machine A", "run_01.mat")
    project_dir = data_dir / "Public Benchmark"
    payload = build_project_machine_config(
        project_name="Public Benchmark",
        machine_settings={
            "Machine A": {
                "uses_encoder_column": False,
                "defaults": {
                    "sample_rate": 5120,
                    "sensor_factor": 1,
                    "num_teeth": 3,
                },
                "frf_frequencies_hz": [610, 245, 610],
            }
        },
    )
    write_project_machine_config(project_dir, payload)

    metadata = data_utils.parse_metadata_from_filename(path, data_dir=data_dir)

    assert load_project_machine_config(project_dir) == payload
    assert metadata["sample_rate"] == 5120.0
    assert metadata["sensor_factor"] == 1.0
    assert metadata["num_teeth"] == 3
    assert metadata["frf_frequencies_hz"] == [245.0, 610.0]
    assert metadata["sample_rate_source"] == "Project machine configuration"
    assert not data_utils.has_usable_encoder_signal(
        np.column_stack((np.arange(64), np.arange(64))),
        "Machine A",
        project_settings=metadata["project_machine_settings"],
    )


def test_new_machine_default_write_uses_project_scope(tmp_path: Path, monkeypatch) -> None:
    config_path = tmp_path / "machine_defaults.json"
    monkeypatch.setattr(data_utils, "MACHINE_DEFAULTS", {})
    monkeypatch.setattr(
        data_utils,
        "get_user_config_override_path",
        lambda _filename: str(config_path),
    )

    result = data_utils.set_machine_default_value(
        "Machine A",
        "sample_rate",
        5120.0,
        project_key="Public Benchmark",
    )

    assert result["machine_key"] == "public-benchmark/machine_a"
    assert json.loads(config_path.read_text(encoding="utf-8")) == {
        "public-benchmark/machine_a": {"sample_rate": 5120.0}
    }


def test_project_machine_scopes_are_not_flattened() -> None:
    assert normalize_machine_scopes(
        ["public-benchmark/machine-a", "private-project/machine-a"]
    ) == (
        "private-project/machine_a",
        "public-benchmark/machine_a",
    )


def test_legacy_project_config_is_upgraded_once_with_stable_id(tmp_path: Path) -> None:
    project_dir = tmp_path / "measurement_data" / "Public Benchmark"
    project_dir.mkdir(parents=True)
    config_path = project_dir / PROJECT_MACHINE_CONFIG_FILENAME
    legacy = {
        "schema_version": 1,
        "project_key": "public-benchmark",
        "project_name": "Public Benchmark",
        "machines": {
            "Machine A": {
                "defaults": {"sample_rate": 5120.0, "num_teeth": 3},
            }
        },
    }
    config_path.write_text(json.dumps(legacy), encoding="utf-8")

    upgraded = ensure_project_machine_config(project_dir)
    repeated = ensure_project_machine_config(project_dir)

    assert upgraded["schema_version"] == 2
    assert repeated == upgraded
    assert str(UUID(upgraded["project_id"])) == upgraded["project_id"]
    assert upgraded["machines"] == legacy["machines"]
    assert json.loads(config_path.with_suffix(".json.bak").read_text(encoding="utf-8")) == legacy


def test_project_rename_preserves_stable_id_in_machine_config(tmp_path: Path) -> None:
    project_dir = tmp_path / "measurement_data" / "Public Benchmark"
    project_dir.mkdir(parents=True)
    original = ensure_project_machine_config(project_dir, machine_names=["Machine A"])
    renamed_dir = project_dir.with_name("Public")
    project_dir.rename(renamed_dir)

    renamed = rewrite_project_machine_config_identity(
        renamed_dir,
        project_name="Public",
    )

    assert renamed["project_id"] == original["project_id"]
    assert renamed["project_name"] == "Public"
    assert renamed["project_key"] == "public"
    assert load_project_machine_config(renamed_dir) == renamed


def test_empty_project_config_can_be_created_and_reloaded(tmp_path: Path) -> None:
    project_dir = tmp_path / "measurement_data" / "Empty Project"
    project_dir.mkdir(parents=True)

    created = ensure_project_machine_config(project_dir, machine_names=[])

    assert created["machines"] == {}
    assert load_project_machine_config(project_dir) == created
