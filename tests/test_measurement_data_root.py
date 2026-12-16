# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Check first-run discovery and compatibility of measurement data roots."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from labeling_tool import app, runtime_config


@pytest.fixture
def measurement_roots(tmp_path, monkeypatch):
    """Use a simulated system Documents location and a separate old root."""

    documents = tmp_path / "My Documents"
    documents.mkdir()
    app_data = tmp_path / "AppData" / runtime_config.APP_NAME

    documents_location = object()

    def writable_location(location):
        assert location is documents_location
        return str(documents)

    paths = SimpleNamespace(
        StandardLocation=SimpleNamespace(DocumentsLocation=documents_location),
        writableLocation=writable_location,
    )
    monkeypatch.setattr(runtime_config, "_standard_paths", lambda: paths)
    monkeypatch.setattr(runtime_config, "get_user_data_root", lambda: app_data)
    monkeypatch.delenv("LABEL_TOOL_DATA_DIR", raising=False)
    return documents, app_data / runtime_config.DATASET_DIRNAME


def test_first_start_suggests_a_folder_under_documents(measurement_roots, monkeypatch) -> None:
    documents, _ = measurement_roots
    recommended = documents / runtime_config.APP_NAME / runtime_config.DATASET_DIRNAME
    assert runtime_config.get_default_data_dir() == str(recommended.resolve())

    def cancel_startup_dialog(**options):
        assert options["start_dir"] == str(documents.resolve())
        assert options["recommended_dir"] == str(recommended.resolve())
        assert options["recommended_exists"] is False
        assert str(recommended.resolve()) in options["text"]
        return None

    monkeypatch.setattr(app, "_startup_data_dir_decision_dialog", cancel_startup_dialog)

    assert app._prompt_for_startup_data_dir() is None
    assert not recommended.exists()


def test_startup_recognizes_measurements_in_previous_default(measurement_roots, monkeypatch) -> None:
    _, old_root = measurement_roots
    path = old_root / "Project A" / "Machine A" / "measurement.mat"
    path.parent.mkdir(parents=True)
    path.touch()

    def unexpected_dialog(**options):
        pytest.fail("An existing measurement root should open without a setup dialog.")

    monkeypatch.setattr(app, "_startup_data_dir_decision_dialog", unexpected_dialog)

    assert runtime_config.get_default_data_dir() == str(old_root.resolve())
    assert app._prompt_for_startup_data_dir() == str(old_root.resolve())
    assert runtime_config.get_configured_data_dir() == str(old_root.resolve())


def test_configured_data_root_takes_precedence(measurement_roots, tmp_path) -> None:
    documents, old_root = measurement_roots
    new_root = documents / runtime_config.APP_NAME / runtime_config.DATASET_DIRNAME
    configured = tmp_path / "project-drive"
    for root in (old_root, new_root, configured):
        root.mkdir(parents=True)
        runtime_config.ensure_dataset_manifest(str(root))
    runtime_config.set_runtime_value("data_dir", str(configured))

    assert runtime_config.get_default_data_dir() == str(configured.resolve())
    assert app._prompt_for_startup_data_dir() == str(configured.resolve())


def test_missing_system_documents_location_falls_back_to_home(tmp_path, monkeypatch) -> None:
    def unavailable_standard_paths():
        raise ImportError("Qt is unavailable")

    monkeypatch.setattr(runtime_config, "_standard_paths", unavailable_standard_paths)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)

    assert runtime_config.get_recommended_data_dir() == str(
        (tmp_path / "Documents" / runtime_config.APP_NAME / runtime_config.DATASET_DIRNAME).resolve()
    )
