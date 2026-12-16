# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""File import through the document loader with real synthetic measurements."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.io import savemat

from labeling_tool.core.data_utils import extract_signal_axes, load_data_safe
from labeling_tool.label_state import UNLABELED_LABEL_ID
from labeling_tool.ml.model_registry import ResolvedModel
from labeling_tool.services import labeling_logic
from labeling_tool.services.project_machine_config import (
    build_project_machine_config,
    write_project_machine_config,
)
from labeling_tool.ui.document_loader import load_measurement_document


def _signals():
    time = np.arange(2048) / 1024.0
    x = np.sin(2.0 * np.pi * 30.0 * time)
    y = np.sin(2.0 * np.pi * 41.0 * time)
    z = np.sin(2.0 * np.pi * 57.0 * time)
    return time, x, y, z


def _measurement(tmp_path, suffix=".mat"):
    data_dir = tmp_path / "measurements"
    path = data_dir / "Test Project" / "Station One" / f"signal{suffix}"
    path.parent.mkdir(parents=True)
    return data_dir, path


def test_mat_xyz_columns_are_loaded_without_treating_x_as_encoder(tmp_path) -> None:
    data_dir, path = _measurement(tmp_path)
    _time, x, y, z = _signals()
    savemat(path, {
        "data": np.column_stack((x, y, z)),
        "sample_rate_hz": 1024.0,
        "rpm": 2400.0,
        "num_teeth": 3,
    })

    document = load_measurement_document(str(path), data_dir=str(data_dir), output_dir=str(tmp_path / "labels"))

    assert document.metadata["machine"] == "Station One"
    assert document.metadata["fs_source"] == "MAT metadata"
    assert document.rpm == 2400
    assert document.num_teeth == 3
    assert document.batch_plan["source"].startswith("reconstructed_rpm")
    np.testing.assert_array_equal(document.signal_x, x)
    np.testing.assert_array_equal(document.signal_y, y)
    np.testing.assert_array_equal(document.signal_z, z)


def test_missing_ml_model_opens_measurement_without_labels(tmp_path, monkeypatch) -> None:
    data_dir, path = _measurement(tmp_path)
    _time, x, y, z = _signals()
    savemat(path, {
        "data": np.column_stack((x, y, z)),
        "sample_rate_hz": 1024.0,
        "rpm": 2400.0,
        "num_teeth": 3,
    })
    monkeypatch.setenv("LABEL_TOOL_DETECTION_MODE", "ML")
    monkeypatch.setattr(
        labeling_logic,
        "resolve_model_path_for_machine",
        lambda _machine, **_kwargs: ResolvedModel(None, "none", None, "No compatible model found."),
    )

    document = load_measurement_document(str(path), data_dir=str(data_dir), output_dir=str(tmp_path / "labels"))

    assert np.all(document.labels == UNLABELED_LABEL_ID)
    assert document.current_label_origin["source_id"] == "workspace:manual_empty"
    assert document.auto_label_proba is None
    assert document.load_warning["kind"] == "ml_model_unavailable"
    assert "Active Model" in document.load_warning["message"]


def test_project_mat_mapping_overrides_a_matrix_layout(tmp_path) -> None:
    data_dir, path = _measurement(tmp_path)
    time, x, y, z = _signals()
    angles = np.mod(time * 40 * 360.0, 360.0)
    savemat(path, {"data": np.column_stack((z, angles, y, x, time))})
    project_dir = path.parent.parent
    profile = build_project_machine_config(
        project_name=project_dir.name,
        machine_settings={
            "Station One": {
                "defaults": {"sample_rate": 1024, "num_teeth": 3, "sensor_factor": 1},
                "mat_columns": {"x": 4, "y": 3, "z": 1, "encoder": 2},
            },
        },
    )
    write_project_machine_config(project_dir, profile)

    document = load_measurement_document(str(path), data_dir=str(data_dir), output_dir=str(tmp_path / "labels"))

    assert document.batch_plan["source"] == "encoder"
    np.testing.assert_array_equal(document.signal_x, x)
    np.testing.assert_array_equal(document.signal_y, y)
    np.testing.assert_array_equal(document.signal_z, z)


def test_named_mat_columns_preserve_a_missing_intermediate_axis(tmp_path) -> None:
    _data_dir, path = _measurement(tmp_path)
    _time, x, _y, z = _signals()
    savemat(path, {"acc_x": x, "acc_z": z})

    x_actual, y_actual, z_actual = extract_signal_axes(load_data_safe(str(path)))

    np.testing.assert_array_equal(x_actual, x)
    assert y_actual is None
    np.testing.assert_array_equal(z_actual, z)


def test_csv_reads_generic_time_and_channels_with_project_defaults(tmp_path) -> None:
    data_dir, path = _measurement(tmp_path, ".csv")
    time, x, _y, z = _signals()
    np.savetxt(path, np.column_stack((time, x, z)), delimiter=",", header="time_s,acc_x,acc_z", comments="")
    project_dir = path.parent.parent
    profile = build_project_machine_config(
        project_name=project_dir.name,
        machine_settings={"Station One": {"defaults": {"rpm": 2400, "num_teeth": 3}}},
    )
    write_project_machine_config(project_dir, profile)

    document = load_measurement_document(str(path), data_dir=str(data_dir), output_dir=str(tmp_path / "labels"))

    assert document.fs == pytest.approx(1024.0)
    assert document.num_teeth == 3
    assert document.signal_y is None
    np.testing.assert_allclose(document.signal_x, x, atol=1e-12)
    np.testing.assert_allclose(document.signal_z, z, atol=1e-12)
