# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Project-aware ML data-index tests."""

from __future__ import annotations

import os
import hashlib
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from labeling_tool.ml.labeling_ml import (
    _build_data_index,
    _extract_metadata_from_annotation,
    _find_source_file,
)


def test_ml_data_index_preserves_project_relative_paths(tmp_path: Path) -> None:
    data_root = tmp_path / "measurement_data"
    first = data_root / "Project A" / "Machine A" / "same.mat"
    second = data_root / "Project B" / "Machine A" / "same.mat"
    first.parent.mkdir(parents=True)
    second.parent.mkdir(parents=True)
    first.touch()
    second.touch()

    index = _build_data_index(str(data_root))

    assert index["Project A/Machine A/same.mat"] == str(first)
    assert index["Project B/Machine A/same.mat"] == str(second)
    assert _find_source_file("", index, "Project B/Machine A/same.mat") == str(second)


def test_ml_data_index_supports_generic_measurement_csv_files(tmp_path: Path) -> None:
    data_root = tmp_path / "measurement_data"
    raw_csv = data_root / "Paper Project" / "raw_data" / "measurement.csv"
    generic_csv = data_root / "Default" / "Machine A" / "derived.csv"
    label_csv = data_root / "Default" / "Machine A" / "label_reference_derived.csv"
    raw_csv.parent.mkdir(parents=True)
    generic_csv.parent.mkdir(parents=True)
    raw_csv.touch()
    generic_csv.touch()
    label_csv.touch()

    index = _build_data_index(str(data_root))

    assert "Paper Project/raw_data/measurement.csv" not in index
    assert index["Default/Machine A/derived.csv"] == str(generic_csv)
    assert "Default/Machine A/label_reference_derived.csv" not in index


def test_ml_database_snapshot_source_resolution_uses_only_exact_hash(tmp_path: Path) -> None:
    data_root = tmp_path / "measurement_data"
    first = data_root / "Project A" / "Machine A" / "renamed.mat"
    first.parent.mkdir(parents=True)
    first.write_bytes(b"portable source bytes")
    checksum = hashlib.sha256(first.read_bytes()).hexdigest()

    index = _build_data_index(str(data_root))
    _machine, _rpm, source_key = _extract_metadata_from_annotation(
        {
            "measurement": {"machine_name": "Machine A"},
            "measurement_ref": {"source_checksum_sha256": checksum},
        }
    )
    assert source_key == f"sha256:{checksum}"
    assert _find_source_file("downloaded.json", index, source_key) == str(first)

    duplicate = data_root / "Project B" / "Machine A" / "another-name.mat"
    duplicate.parent.mkdir(parents=True)
    duplicate.write_bytes(first.read_bytes())
    duplicate_index = _build_data_index(str(data_root))
    assert duplicate_index[source_key] == ""
    assert _find_source_file("downloaded.json", duplicate_index, source_key) == ""
