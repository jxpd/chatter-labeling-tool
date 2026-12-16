# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Tests for generic CSV measurement import profiles."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from labeling_tool.core.data_utils import (
    extract_signal_axes,
    load_data_safe,
    parse_metadata_from_filename,
)
from labeling_tool.io import csv_import
from labeling_tool.io.csv_import import (
    has_usable_saved_csv_import_profile,
    infer_csv_import_profile,
    load_csv_measurement,
    save_csv_import_profile_for_machine,
)
from labeling_tool.services.project_service import scan_projects
from labeling_tool.ui.document_loader import discover_measurement_files


def _write_iss_csv(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(
            [
                "time_us;xa;ya;za",
                "1000000;0.1;1.1;2.1",
                "1001000;0.2;1.2;2.2",
                "1002000;0.3;1.3;2.3",
            ]
        )
        + "\n",
        encoding="utf-8",
    )


def test_generic_semicolon_csv_import_infers_time_and_axes(tmp_path: Path) -> None:
    csv_path = tmp_path / "measurement_data" / "Project A" / "ISS Machine" / "iss_base.csv"
    _write_iss_csv(csv_path)

    profile = infer_csv_import_profile(csv_path, machine_name="ISS Machine")
    loaded = load_csv_measurement(csv_path, machine_name="ISS Machine", profile=profile)

    assert profile["delimiter"] == ";"
    assert profile["time_column"] == "time_us"
    assert profile["time_unit"] == "us"
    assert profile["x_column"] == "xa"
    assert profile["y_column"] == "ya"
    assert profile["z_column"] == "za"
    assert loaded.sample_rate_hz == 1000.0
    assert loaded.data.shape == (3, 4)
    assert np.allclose(loaded.data[:, 0], 0.0)
    assert np.allclose(loaded.data[:, 1], [0.1, 0.2, 0.3])

    data = load_data_safe(str(csv_path), machine_name="ISS Machine")
    signal_x, signal_y, signal_z = extract_signal_axes(data)
    assert np.allclose(signal_x, [0.1, 0.2, 0.3])
    assert np.allclose(signal_y, [1.1, 1.2, 1.3])
    assert np.allclose(signal_z, [2.1, 2.2, 2.3])


def test_csv_dataframe_uses_c_parser_by_default(tmp_path: Path, monkeypatch) -> None:
    csv_path = tmp_path / "measurement.csv"
    _write_iss_csv(csv_path)
    profile = infer_csv_import_profile(csv_path, machine_name="ISS Machine")
    original = csv_import.pd.read_csv
    engines = []

    def recording_read_csv(*args, **kwargs):
        engines.append(kwargs.get("engine"))
        return original(*args, **kwargs)

    monkeypatch.setattr(csv_import.pd, "read_csv", recording_read_csv)

    csv_import._read_dataframe(csv_path, profile)

    assert engines == ["c"]


def test_csv_dataframe_falls_back_to_python_parser(tmp_path: Path, monkeypatch) -> None:
    csv_path = tmp_path / "measurement.csv"
    _write_iss_csv(csv_path)
    profile = infer_csv_import_profile(csv_path, machine_name="ISS Machine")
    original = csv_import.pd.read_csv
    engines = []

    def fallback_read_csv(*args, **kwargs):
        engine = kwargs.get("engine")
        engines.append(engine)
        if engine == "c":
            raise csv_import.pd.errors.ParserError("C parser rejected legacy dialect")
        return original(*args, **kwargs)

    monkeypatch.setattr(csv_import.pd, "read_csv", fallback_read_csv)

    frame = csv_import._read_dataframe(csv_path, profile)

    assert engines == ["c", "python"]
    assert frame.shape == (3, 4)


def test_csv_metadata_uses_timestamp_sample_rate(tmp_path: Path) -> None:
    csv_path = tmp_path / "measurement_data" / "Project A" / "ISS Machine" / "iss_base.csv"
    _write_iss_csv(csv_path)

    metadata = parse_metadata_from_filename(str(csv_path), data_dir=tmp_path / "measurement_data")

    assert metadata["machine"] == "ISS Machine"
    assert metadata["machine_source"] == "Project machine folder"
    assert metadata["sample_rate"] == 1000.0
    assert metadata["sample_rate_source"] == "CSV timestamp (us)"
    assert metadata["dataset_origin"] == "csv_import"


def test_csv_import_profile_is_saved_per_machine(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(
        csv_import,
        "get_user_config_override_path",
        lambda filename: str(tmp_path / filename),
    )
    csv_path = tmp_path / "measurement_data" / "Project A" / "ISS Machine" / "iss_base.csv"
    _write_iss_csv(csv_path)
    profile = infer_csv_import_profile(csv_path, machine_name="ISS Machine")

    save_csv_import_profile_for_machine("ISS Machine", profile)

    assert has_usable_saved_csv_import_profile(csv_path, "ISS Machine") is True
    assert has_usable_saved_csv_import_profile(csv_path, "Other Machine") is False


def test_discovery_includes_measurement_csv_but_skips_label_csv(tmp_path: Path) -> None:
    data_root = tmp_path / "measurement_data"
    measurement_csv = data_root / "Project A" / "ISS Machine" / "iss_base.csv"
    direct_csv = data_root / "Project A" / "direct.csv"
    nested_csv = data_root / "Project A" / "ISS Machine" / "Nested" / "iss_base.csv"
    label_csv = data_root / "Project A" / "ISS Machine" / "label_reference_iss_base.csv"
    metadata_csv = data_root / "Project A" / "ISS Machine" / "metadata.csv"
    _write_iss_csv(measurement_csv)
    _write_iss_csv(direct_csv)
    _write_iss_csv(nested_csv)
    _write_iss_csv(label_csv)
    _write_iss_csv(metadata_csv)

    discovered = discover_measurement_files(str(data_root))
    projects = scan_projects(str(data_root))

    assert str(measurement_csv) in discovered
    assert str(direct_csv) not in discovered
    assert str(nested_csv) not in discovered
    assert str(label_csv) not in discovered
    assert str(metadata_csv) not in discovered
    by_key = {project.key: project for project in projects}
    assert by_key["project-a"].file_count == 1
