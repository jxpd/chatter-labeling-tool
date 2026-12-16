# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Tests for production-model selection and archived-model fallback."""

from __future__ import annotations

import pickle
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from labeling_tool.ml import model_registry
from labeling_tool.ml.feature_catalog import PRELABEL_FEATURE_NAMES
from labeling_tool.ml.model_gate import (
    collect_runtime_versions,
)


def test_default_model_is_hierarchical_2plus3() -> None:
    assert (
        model_registry.DEFAULT_MODEL_FILENAME
        == "ml_model-hierarchical-2plus3.pkl"
    )


def test_unapproved_saved_model_falls_back_to_production_default(
    tmp_path: Path,
    monkeypatch,
) -> None:
    archived_model = tmp_path / "archived.pkl"
    archived_model.write_bytes(b"archived")
    production_model = tmp_path / model_registry.DEFAULT_MODEL_FILENAME
    production_model.write_bytes(b"production")

    monkeypatch.setattr(
        model_registry,
        "get_runtime_value",
        lambda *args, **kwargs: str(archived_model),
    )
    monkeypatch.setattr(
        model_registry,
        "_default_model_path",
        lambda: str(production_model),
    )
    monkeypatch.setattr(model_registry, "is_developer_mode", lambda: False)
    monkeypatch.setattr(
        model_registry,
        "is_model_trusted",
        lambda path: Path(path) == production_model,
    )

    assert model_registry.get_ml_model_path() == str(production_model)


def test_developer_mode_keeps_archived_model_selection(
    tmp_path: Path,
    monkeypatch,
) -> None:
    archived_model = tmp_path / "archived.pkl"
    archived_model.write_bytes(b"archived")
    production_model = tmp_path / model_registry.DEFAULT_MODEL_FILENAME
    production_model.write_bytes(b"production")

    monkeypatch.setattr(
        model_registry,
        "get_runtime_value",
        lambda *args, **kwargs: str(archived_model),
    )
    monkeypatch.setattr(
        model_registry,
        "_default_model_path",
        lambda: str(production_model),
    )
    monkeypatch.setattr(model_registry, "is_developer_mode", lambda: True)

    assert model_registry.get_ml_model_path() == str(archived_model)


def test_machine_model_resolution_precedes_global_model(
    tmp_path: Path,
    monkeypatch,
) -> None:
    machine_model = tmp_path / "machine.pkl"
    global_model = tmp_path / "global.pkl"
    machine_model.write_bytes(b"machine")
    global_model.write_bytes(b"global")
    monkeypatch.setattr(
        model_registry,
        "get_ml_model_paths_by_machine",
        lambda: {"machine_a": str(machine_model)},
    )
    monkeypatch.setattr(
        model_registry,
        "_strict_machine_model_problem",
        lambda *_args: None,
    )
    monkeypatch.setattr(
        model_registry,
        "get_ml_model_path",
        lambda: str(global_model),
    )

    resolved = model_registry.resolve_model_path_for_machine("Machine A")

    assert resolved.path == str(machine_model)
    assert resolved.scope == "machine"
    assert resolved.machine_slug == "machine_a"


def test_invalid_machine_model_falls_back_to_global(
    tmp_path: Path,
    monkeypatch,
) -> None:
    machine_model = tmp_path / "machine.pkl"
    global_model = tmp_path / "global.pkl"
    machine_model.write_bytes(b"machine")
    global_model.write_bytes(b"global")
    monkeypatch.setattr(
        model_registry,
        "get_ml_model_paths_by_machine",
        lambda: {"machine_a": str(machine_model)},
    )
    monkeypatch.setattr(
        model_registry,
        "_strict_machine_model_problem",
        lambda *_args: "the configured machine model is not approved",
    )
    monkeypatch.setattr(
        model_registry,
        "get_ml_model_path",
        lambda: str(global_model),
    )
    monkeypatch.setattr(
        model_registry,
        "_global_model_problem",
        lambda *_args: None,
    )

    resolved = model_registry.resolve_model_path_for_machine("Machine A")

    assert resolved.path == str(global_model)
    assert resolved.scope == "global"
    assert "not approved" in resolved.reason


def test_unknown_machine_never_creates_machine_specific_resolution(
    tmp_path: Path,
    monkeypatch,
) -> None:
    global_model = tmp_path / "global.pkl"
    global_model.write_bytes(b"global")
    monkeypatch.setattr(
        model_registry,
        "get_ml_model_paths_by_machine",
        lambda: {"unknown": str(tmp_path / "wrong.pkl")},
    )
    monkeypatch.setattr(
        model_registry,
        "get_ml_model_path",
        lambda: str(global_model),
    )
    monkeypatch.setattr(
        model_registry,
        "_global_model_problem",
        lambda *_args: None,
    )

    resolved = model_registry.resolve_model_path_for_machine("Unknown")

    assert resolved.path == str(global_model)
    assert resolved.scope == "global"
    assert resolved.machine_slug is None


def test_machine_path_configuration_is_additive(monkeypatch) -> None:
    values: dict[str, object] = {
        model_registry.ML_MODEL_PATHS_BY_MACHINE_CONFIG_KEY: {
            "machine_a": "/models/a.pkl"
        }
    }
    monkeypatch.setattr(
        model_registry,
        "get_runtime_value",
        lambda key, **_kwargs: values.get(key),
    )
    monkeypatch.setattr(
        model_registry,
        "set_runtime_value",
        lambda key, value: values.__setitem__(key, value),
    )

    model_registry.set_ml_model_path_for_machine(
        "Machine B",
        "/models/b.pkl",
    )

    assert values[model_registry.ML_MODEL_PATHS_BY_MACHINE_CONFIG_KEY] == {
        "machine_a": "/models/a.pkl",
        "machine_b": "/models/b.pkl",
    }

    model_registry.set_ml_model_path_for_machine("Machine A", None)

    assert values[model_registry.ML_MODEL_PATHS_BY_MACHINE_CONFIG_KEY] == {
        "machine_b": "/models/b.pkl",
    }


def test_project_machine_model_configuration_isolated_with_legacy_read_fallback(
    tmp_path: Path,
    monkeypatch,
) -> None:
    project_model = tmp_path / "public.pkl"
    legacy_model = tmp_path / "legacy.pkl"
    project_model.write_bytes(b"project")
    legacy_model.write_bytes(b"legacy")
    values: dict[str, object] = {
        model_registry.ML_MODEL_PATHS_BY_MACHINE_CONFIG_KEY: {
            "machine_a": str(legacy_model),
        }
    }
    monkeypatch.setattr(
        model_registry,
        "get_runtime_value",
        lambda key, **_kwargs: values.get(key),
    )
    monkeypatch.setattr(
        model_registry,
        "set_runtime_value",
        lambda key, value: values.__setitem__(key, value),
    )
    monkeypatch.setattr(
        model_registry,
        "_strict_machine_model_problem",
        lambda *_args: None,
    )

    legacy_resolution = model_registry.resolve_model_path_for_machine(
        "Machine A",
        project_key="Public Benchmark",
    )
    assert legacy_resolution.path == str(legacy_model)

    model_registry.set_ml_model_path_for_machine(
        "Machine A",
        str(project_model),
        project_key="Public Benchmark",
    )
    assert values[model_registry.ML_MODEL_PATHS_BY_MACHINE_CONFIG_KEY] == {
        "machine_a": str(legacy_model),
        "public-benchmark/machine_a": str(project_model),
    }

    project_resolution = model_registry.resolve_model_path_for_machine(
        "Machine A",
        project_key="Public Benchmark",
    )
    assert project_resolution.path == str(project_model)
    assert project_resolution.machine_slug == "public-benchmark/machine_a"


def test_machine_resolution_honours_a_deliberate_cross_machine_assignment(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """A confirmed assignment must take effect instead of silently falling back."""

    model_path = tmp_path / "machine.pkl"
    model_path.write_bytes(
        pickle.dumps(
            {
                "machine_scope": "machine_b",
                "feature_names": list(PRELABEL_FEATURE_NAMES),
                "runtime_versions": collect_runtime_versions(),
            }
        )
    )
    monkeypatch.setattr(model_registry, "is_model_trusted", lambda _path: True)
    monkeypatch.setattr(model_registry, "is_developer_mode", lambda: True)

    assert model_registry._strict_machine_model_problem(str(model_path)) is None


def test_machine_resolution_still_refuses_an_unapproved_model(
    tmp_path: Path,
    monkeypatch,
) -> None:
    model_path = tmp_path / "machine.pkl"
    model_path.write_bytes(
        pickle.dumps(
            {
                "machine_scope": "machine_a",
                "feature_names": list(PRELABEL_FEATURE_NAMES),
                "runtime_versions": collect_runtime_versions(),
            }
        )
    )
    monkeypatch.setattr(model_registry, "is_model_trusted", lambda _path: False)

    problem = model_registry._strict_machine_model_problem(str(model_path))

    assert problem is not None
    assert "not approved" in problem


def test_multi_machine_bundle_can_be_assigned_to_each_included_machine(
    tmp_path: Path,
    monkeypatch,
) -> None:
    model_path = tmp_path / "machines.pkl"
    model_path.write_bytes(
        pickle.dumps(
            {
                "machine_scope": "multiple",
                "machine_scopes": ["machine_a", "machine_b"],
                "feature_names": list(PRELABEL_FEATURE_NAMES),
                "runtime_versions": collect_runtime_versions(),
            }
        )
    )
    monkeypatch.setattr(model_registry, "is_model_trusted", lambda _path: True)

    assert model_registry._strict_machine_model_problem(str(model_path)) is None
