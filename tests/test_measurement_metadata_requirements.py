# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Regression tests for explicit, one-load-only measurement metadata."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

PROJECT_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from PySide6 import QtWidgets

from labeling_tool.core import data_utils
from labeling_tool.ui.document_loader import (
    MissingMeasurementMetadataError,
    MeasurementMetadataConfirmationRequired,
    _apply_temporary_metadata_overrides,
)
from labeling_tool.ui import document_loader
from labeling_tool.ui.dialogs.measurement_metadata_dialog import (
    MeasurementMetadataDialog,
)
from labeling_tool.ui.dialogs import measurement_metadata_dialog as metadata_dialog_module
from labeling_tool.ui.main_window import PyQtLabelingMainWindow


@pytest.fixture(scope="module")
def qt_app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _stub_machine_defaults(monkeypatch, sample_rate: float = 5120.0, sensor_factor: float = 1.0) -> None:
    monkeypatch.setattr(
        document_loader,
        "get_machine_metadata_defaults",
        lambda: {"sample_rate": sample_rate, "sensor_factor": sensor_factor, "rpm": None},
    )


def test_metadata_resolvers_return_none_without_real_sources(monkeypatch) -> None:
    monkeypatch.setattr(data_utils, "SAMPLE_RATES", {})
    monkeypatch.setattr(data_utils, "RPM_OVERRIDES", {})
    monkeypatch.setattr(data_utils, "NUMBER_OF_CUTTERS", {})
    monkeypatch.setattr(data_utils, "SENSOR_FACTORS", {})
    monkeypatch.setattr(
        data_utils,
        "MACHINE_DEFAULTS",
        {"default": {"rpm": 3000, "sample_rate": 5120, "num_teeth": 4, "sensor_factor": 1}},
    )

    assert data_utils.get_sample_rate("Unknown", "x.mat") is None
    assert data_utils.get_spindle_speed("Unknown", "x.mat") is None
    assert data_utils.get_number_of_teeth("Unknown", "x.mat") is None
    assert data_utils.get_sensor_factor("Unknown", "x.mat") is None


def test_temporary_overrides_are_marked_but_not_persisted() -> None:
    metadata = {"machine": "Unknown"}

    _apply_temporary_metadata_overrides(
        metadata,
        {"rpm": 2400, "sample_rate": 12800, "num_teeth": 3, "sensor_factor": 2.5},
    )

    assert metadata["rpm"] == 2400.0
    assert metadata["sample_rate"] == 12800.0
    assert metadata["num_teeth"] == 3
    assert metadata["sensor_factor"] == 2.5
    assert metadata["rpm_source"] == "Temporary input"
    assert metadata["sample_rate_source"] == "Temporary input"
    assert metadata["teeth_source"] == "Temporary input"
    assert metadata["sensor_factor_source"] == "Temporary input"


def test_temporary_override_can_clear_optional_nominal_rpm() -> None:
    metadata = {"machine": "Unknown", "rpm": 3000.0, "rpm_source": "Filename"}

    _apply_temporary_metadata_overrides(metadata, {"rpm": None})

    assert metadata["rpm"] is None
    assert metadata["rpm_source"] == "Temporary input"


def test_delete_config_entry_removes_exact_match_and_persists_override(monkeypatch) -> None:
    store = {
        "Machine A/": {
            "keep": 1.0,
            "example": 0.998,
        }
    }
    saved: list[tuple[str, dict]] = []
    monkeypatch.setattr(data_utils, "SENSOR_FACTORS", store)
    monkeypatch.setattr(
        data_utils,
        "save_config_json",
        lambda filename, payload: saved.append((filename, payload.copy())),
    )

    result = data_utils.delete_config_entry_value(
        "sensor_factor.json",
        "Machine A",
        "example.mat",
    )

    assert result["deleted"] is True
    assert result["machine_key"] == "Machine A/"
    assert result["entry_key"] == "example"
    assert result["previous_value"] == 0.998
    assert store == {"Machine A/": {"keep": 1.0}}
    assert saved == [("sensor_factor.json", {"Machine A/": {"keep": 1.0}})]


def test_document_load_does_not_require_nominal_rpm_when_encoder_is_available(monkeypatch) -> None:
    _stub_machine_defaults(monkeypatch)
    monkeypatch.setattr(
        document_loader,
        "parse_metadata_from_filename",
        lambda _path: {"machine": "Unknown", "rpm": None, "num_teeth": None},
    )
    monkeypatch.setattr(
        document_loader,
        "load_data_safe",
        lambda *_args, **_kwargs: np.column_stack(
            [np.arange(100, dtype=float), np.zeros((100, 3), dtype=float)]
        ),
    )
    monkeypatch.setattr(document_loader, "get_sample_rate", lambda *_args, **_kwargs: (None, None))
    monkeypatch.setattr(document_loader, "get_spindle_speed", lambda *_args, **_kwargs: (None, None))
    monkeypatch.setattr(document_loader, "get_number_of_teeth", lambda *_args, **_kwargs: (None, None))
    monkeypatch.setattr(document_loader, "get_sensor_factor", lambda *_args, **_kwargs: (None, None))

    with pytest.raises(MissingMeasurementMetadataError) as exc_info:
        document_loader.load_measurement_document("/tmp/missing.mat")

    assert exc_info.value.missing_fields == ("num_teeth",)
    assert exc_info.value.fields == ("num_teeth", "sample_rate", "sensor_factor")
    assert exc_info.value.suggested_values["sample_rate"] == 5120.0
    assert exc_info.value.suggested_values["sensor_factor"] == 1.0


def test_document_load_requires_nominal_rpm_without_encoder(monkeypatch) -> None:
    _stub_machine_defaults(monkeypatch)
    monkeypatch.setattr(
        document_loader,
        "parse_metadata_from_filename",
        lambda _path: {"machine": "Unknown", "rpm": None, "num_teeth": None},
    )
    monkeypatch.setattr(
        document_loader,
        "load_data_safe",
        lambda *_args, **_kwargs: np.zeros((100, 4), dtype=float),
    )
    monkeypatch.setattr(document_loader, "get_sample_rate", lambda *_args, **_kwargs: (None, None))
    monkeypatch.setattr(document_loader, "get_spindle_speed", lambda *_args, **_kwargs: (None, None))
    monkeypatch.setattr(document_loader, "get_number_of_teeth", lambda *_args, **_kwargs: (None, None))
    monkeypatch.setattr(document_loader, "get_sensor_factor", lambda *_args, **_kwargs: (None, None))

    with pytest.raises(MissingMeasurementMetadataError) as exc_info:
        document_loader.load_measurement_document("/tmp/missing.mat")

    assert exc_info.value.missing_fields == (
        "num_teeth",
        "rpm",
    )
    assert exc_info.value.fields == ("num_teeth", "rpm", "sample_rate")
    assert exc_info.value.suggested_values["sample_rate"] == 5120.0


def test_document_load_requests_confirmation_for_filename_rpm(monkeypatch) -> None:
    monkeypatch.setattr(
        document_loader,
        "parse_metadata_from_filename",
        lambda _path: {"machine": "Unknown", "rpm": 3000.0, "rpm_source": "Filename"},
    )
    monkeypatch.setattr(
        document_loader,
        "load_data_safe",
        lambda *_args, **_kwargs: np.zeros((100, 4), dtype=float),
    )
    monkeypatch.setattr(document_loader, "get_sample_rate", lambda *_args, **_kwargs: (5120.0, "JSON"))
    monkeypatch.setattr(document_loader, "get_spindle_speed", lambda *_args, **_kwargs: (3000.0, "Filename"))
    monkeypatch.setattr(document_loader, "get_number_of_teeth", lambda *_args, **_kwargs: (4, "JSON"))
    monkeypatch.setattr(document_loader, "get_sensor_factor", lambda *_args, **_kwargs: (None, None))

    with pytest.raises(MeasurementMetadataConfirmationRequired) as exc_info:
        document_loader.load_measurement_document("/tmp/S3000.mat")

    assert exc_info.value.fields == ("rpm",)
    assert exc_info.value.missing_fields == ()
    assert exc_info.value.suggested_values["rpm"] == 3000.0
    assert exc_info.value.field_sources["rpm"] == "Filename"


def test_machine_default_sample_rate_and_filename_rpm_request_confirmation(monkeypatch) -> None:
    _stub_machine_defaults(monkeypatch)
    monkeypatch.setattr(
        document_loader,
        "parse_metadata_from_filename",
        lambda _path: {"machine": "Unknown", "rpm": 3000.0, "rpm_source": "Filename"},
    )
    monkeypatch.setattr(
        document_loader,
        "load_data_safe",
        lambda *_args, **_kwargs: np.zeros((100, 4), dtype=float),
    )
    monkeypatch.setattr(document_loader, "get_sample_rate", lambda *_args, **_kwargs: (None, None))
    monkeypatch.setattr(document_loader, "get_spindle_speed", lambda *_args, **_kwargs: (3000.0, "Filename"))
    monkeypatch.setattr(document_loader, "get_number_of_teeth", lambda *_args, **_kwargs: (4, "JSON"))
    monkeypatch.setattr(document_loader, "get_sensor_factor", lambda *_args, **_kwargs: (None, None))

    with pytest.raises(MeasurementMetadataConfirmationRequired) as exc_info:
        document_loader.load_measurement_document("/tmp/S3000.mat")

    assert exc_info.value.fields == ("sample_rate", "rpm")
    assert exc_info.value.missing_fields == ()
    assert exc_info.value.suggested_values["sample_rate"] == 5120.0
    assert exc_info.value.suggested_values["rpm"] == 3000.0


def test_encoder_load_allows_null_nominal_rpm(monkeypatch) -> None:
    n_samples = 240
    encoder = np.linspace(0.0, 720.0, n_samples)
    data = np.column_stack(
        [
            encoder,
            np.zeros(n_samples, dtype=float),
            np.zeros(n_samples, dtype=float),
            np.zeros(n_samples, dtype=float),
        ]
    )
    bisection = np.zeros(n_samples, dtype=int)
    bisection[::60] = 1
    profile = {
        "center_samples": np.array([30.0, 90.0, 150.0]),
        "rotation_hz": np.array([10.0, 10.0, 10.0]),
        "tooth_hz": np.array([40.0, 40.0, 40.0]),
        "wrap_samples": np.array([0, 60, 120]),
        "source": "encoder",
    }

    monkeypatch.setattr(
        document_loader,
        "parse_metadata_from_filename",
        lambda _path: {"machine": "Unknown", "rpm": None, "num_teeth": None},
    )
    monkeypatch.setattr(document_loader, "load_data_safe", lambda *_args, **_kwargs: data)
    monkeypatch.setattr(document_loader, "get_sample_rate", lambda *_args, **_kwargs: (1200.0, "JSON"))
    monkeypatch.setattr(document_loader, "get_spindle_speed", lambda *_args, **_kwargs: (None, None))
    monkeypatch.setattr(document_loader, "get_number_of_teeth", lambda *_args, **_kwargs: (4, "JSON"))
    monkeypatch.setattr(document_loader, "get_sensor_factor", lambda *_args, **_kwargs: (1.0, "JSON"))
    monkeypatch.setattr(
        document_loader,
        "build_angle_batch_plan",
        lambda *_args, **_kwargs: {
            "batch_ranges": [(0, 120), (120, 240)],
            "wrapped_angles": np.mod(encoder, 360.0),
            "full_bisection": bisection,
            "source": "encoder",
            "sensor_factor": 1.0,
            "data_cut_length": 0,
        },
    )
    monkeypatch.setattr(document_loader, "build_tooth_frequency_profile_from_angles", lambda *_args, **_kwargs: profile)
    monkeypatch.setattr(document_loader, "smooth_tooth_frequency_profile", lambda input_profile, **_kwargs: input_profile)
    monkeypatch.setattr(document_loader, "get_default_labeler_id", lambda: None)
    monkeypatch.setattr(document_loader, "get_detection_mode", lambda: document_loader.DETECTION_MODE_OFF)

    document = document_loader.load_measurement_document("/tmp/encoder.mat")

    assert document.rpm is None
    assert document.metadata["rpm"] is None
    assert document.batch_plan["source"] == "encoder"


def test_dialog_offers_only_temporary_use_and_cancel(qt_app) -> None:
    error = MissingMeasurementMetadataError("/tmp/example.mat", ["rpm", "num_teeth"])
    dialog = MeasurementMetadataDialog(error)

    button_texts = {button.text() for button in dialog.findChildren(QtWidgets.QPushButton)}

    assert button_texts == {
        "Apply",
        "Cancel Loading",
    }
    assert not dialog._use_button.isEnabled()
    dialog._editors["rpm"].setText("2400")
    dialog._editors["num_teeth"].setText("4")
    assert dialog._use_button.isEnabled()
    dialog.close()


def test_dialog_prefills_inferred_optional_rpm_and_allows_null(qt_app) -> None:
    error = MeasurementMetadataConfirmationRequired(
        "/tmp/S3000.mat",
        ["rpm"],
        suggested_values={"rpm": 3000.0},
        field_sources={"rpm": "Filename"},
        optional_fields=["rpm"],
    )
    dialog = MeasurementMetadataDialog(error)

    assert dialog._editors["rpm"].text() == "3000"
    assert dialog._use_button.isEnabled()
    dialog._editors["rpm"].clear()
    assert dialog._use_button.isEnabled()
    dialog._accept_values()

    assert dialog.values == {"rpm": None}
    dialog.close()


def test_dialog_can_save_entered_metadata_to_json(qt_app, monkeypatch) -> None:
    saved: list[tuple[str, str, str, object]] = []
    monkeypatch.setattr(
        metadata_dialog_module,
        "parse_metadata_from_filename",
        lambda _path: {"machine": "Machine A"},
    )
    monkeypatch.setattr(
        metadata_dialog_module,
        "set_config_entry_value",
        lambda config, machine, filename, value: saved.append((config, machine, filename, value)) or {
            "config_filename": config,
            "machine_key": machine,
            "entry_key": filename,
        },
    )
    error = MissingMeasurementMetadataError("/tmp/Machine A/example.mat", ["rpm"])
    dialog = MeasurementMetadataDialog(error)

    dialog._editors["rpm"].setText("2400")
    dialog._source_combos["rpm"].setCurrentIndex(dialog._source_combos["rpm"].findData("json"))
    dialog._accept_values()

    assert dialog.values == {}
    assert saved == [("rpm_override.json", "Machine A", "example.mat", 2400.0)]
    dialog.close()


def test_main_load_retries_with_session_only_values(monkeypatch, tmp_path: Path) -> None:
    file_path = str(tmp_path / "example.mat")
    expected_document = object()
    missing = MissingMeasurementMetadataError(file_path, ["rpm"])
    load_calls: list[dict] = []

    def fake_load_dialog(*_args, **kwargs):
        load_calls.append(dict(kwargs))
        if len(load_calls) == 1:
            raise missing
        return expected_document

    monkeypatch.setattr(
        "labeling_tool.ui.main_window.run_measurement_load_dialog",
        fake_load_dialog,
    )
    monkeypatch.setattr(
        "labeling_tool.ui.main_window.request_temporary_measurement_metadata",
        lambda *_args: {"rpm": 2400.0},
    )
    monkeypatch.setattr(
        "labeling_tool.ui.main_window.get_background_task_manager",
        lambda: SimpleNamespace(request_cancel_all=lambda: None),
    )
    window = SimpleNamespace(
        data_dir=str(tmp_path),
        export_dir=str(tmp_path / "labels"),
        _temporary_measurement_metadata={},
        statusBar=lambda: SimpleNamespace(showMessage=lambda *_args: None),
    )

    document = PyQtLabelingMainWindow._load_document_with_feedback(
        window,
        file_path,
        action_label="Loading file",
    )

    assert document is expected_document
    assert load_calls[0]["metadata_overrides"] == {}
    assert load_calls[1]["metadata_overrides"] == {"rpm": 2400.0}
    assert window._temporary_measurement_metadata[os.path.abspath(file_path)] == {"rpm": 2400.0}


def test_json_metadata_change_clears_only_matching_session_overrides(tmp_path: Path) -> None:
    file_path = str(tmp_path / "example.mat")
    metadata_key = os.path.abspath(file_path)
    window = SimpleNamespace(
        document=SimpleNamespace(file_path=file_path),
        _temporary_measurement_metadata={
            metadata_key: {
                "rpm": 2400.0,
                "sample_rate": 5120.0,
                "sensor_factor": 1.0,
            }
        },
    )

    PyQtLabelingMainWindow._clear_temporary_measurement_metadata_fields(
        window,
        ("sensor_factor", "sample_rate"),
    )

    assert window._temporary_measurement_metadata == {
        metadata_key: {"rpm": 2400.0}
    }

    PyQtLabelingMainWindow._clear_temporary_measurement_metadata_fields(
        window,
        ("rpm",),
    )

    assert window._temporary_measurement_metadata == {}
