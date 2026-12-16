# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Project grouping and management tests."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from labeling_tool.io.annotation_json import (
    build_annotation_json_filename,
)
from labeling_tool.runtime_config import (
    build_measurement_identity,
    get_dataset_root_validation_error,
)
from labeling_tool.services.project_service import (
    ProjectOperationCanceled,
    archive_project,
    filter_files_for_project,
    rename_project,
    scan_projects,
)
from labeling_tool.services.project_label_workspace import (
    PROJECT_LABEL_MANIFEST_FILENAME,
    ensure_project_label_directory,
    load_project_label_manifest,
)
from labeling_tool.services.project_machine_config import (
    ensure_project_machine_config,
    load_project_machine_config,
)
from labeling_tool.services import project_service


def test_project_service_only_groups_project_layout(tmp_path: Path) -> None:
    data_dir = tmp_path / "measurement_data"
    flat_file = data_dir / "Example Mill One" / "flat.mat"
    project_file = data_dir / "Default" / "Example Mill One" / "project.mat"
    nested_project_file = data_dir / "Default" / "Example Mill One" / "Nested" / "project.mat"
    empty_project = data_dir / "Empty Project"
    flat_file.parent.mkdir(parents=True)
    project_file.parent.mkdir(parents=True)
    nested_project_file.parent.mkdir(parents=True)
    empty_project.mkdir(parents=True)
    flat_file.touch()
    project_file.touch()
    nested_project_file.touch()

    projects = scan_projects(str(data_dir))
    by_key = {project.key: project for project in projects}

    assert by_key["default"].file_count == 1
    assert by_key["empty-project"].file_count == 0
    assert "unassigned" not in by_key

    filtered = filter_files_for_project(
        [str(flat_file), str(project_file), str(nested_project_file)],
        data_dir=str(data_dir),
        project_key="default",
    )

    assert filtered == [str(project_file)]


def test_project_scan_reuses_supplied_file_inventory_without_metadata_parsing(
    tmp_path: Path,
    monkeypatch,
) -> None:
    data_dir = tmp_path / "measurement_data"
    first_file = data_dir / "Public" / "Machine A" / "first.mat"
    second_file = data_dir / "Public" / "Machine B" / "second.mat"
    first_file.parent.mkdir(parents=True)
    second_file.parent.mkdir(parents=True)
    first_file.touch()
    second_file.touch()

    def unexpected_discovery(*_args, **_kwargs):
        raise AssertionError("Supplied file inventory must prevent rediscovery")

    def unexpected_metadata_parse(*_args, **_kwargs):
        raise AssertionError("Folder-based project grouping must not parse metadata")

    monkeypatch.setattr(
        project_service,
        "_iter_supported_measurement_files",
        unexpected_discovery,
    )
    monkeypatch.setattr(
        project_service,
        "_machine_name_for_file",
        unexpected_metadata_parse,
    )

    projects = scan_projects(
        str(data_dir),
        file_paths=[str(first_file), str(second_file)],
    )

    assert len(projects) == 1
    assert projects[0].display_name == "Public"
    assert projects[0].file_count == 2
    assert projects[0].machine_count == 2
    assert filter_files_for_project(
        [str(first_file), str(second_file)],
        data_dir=str(data_dir),
        project_key="public",
    ) == [str(first_file), str(second_file)]


def test_project_service_ignores_direct_project_files_even_for_marked_roots(tmp_path: Path) -> None:
    data_dir = tmp_path / "measurement_data"
    direct_csv = data_dir / "Project A" / "measurement.csv"
    direct_csv.parent.mkdir(parents=True)
    direct_csv.write_text("time_us;xa\n0;1\n1000;2\n", encoding="utf-8")

    assert scan_projects(str(data_dir)) == []

    marker = data_dir / ".label_tool_dataset.json"
    marker.write_text(
        json.dumps({"layout": "project_machine", "version": 1}),
        encoding="utf-8",
    )

    assert scan_projects(str(data_dir)) == []
    assert filter_files_for_project(
        [str(direct_csv)],
        data_dir=str(data_dir),
        project_key="project-a",
    ) == []


def test_dataset_root_validation_accepts_only_current_project_layout(tmp_path: Path) -> None:
    flat_root = tmp_path / "flat"
    flat_file = flat_root / "Machine A" / "measurement.mat"
    flat_file.parent.mkdir(parents=True)
    flat_file.touch()
    assert get_dataset_root_validation_error(str(flat_root)) is not None

    project_root = tmp_path / "project"
    project_file = project_root / "Project A" / "Machine A" / "measurement.mat"
    project_file.parent.mkdir(parents=True)
    project_file.touch()
    assert get_dataset_root_validation_error(str(project_root)) is None

    marker_root = tmp_path / "marked"
    marker_root.mkdir()
    marker_path = marker_root / ".label_tool_dataset.json"
    marker_path.write_text(
        json.dumps({"layout": "project_machine", "version": 0}),
        encoding="utf-8",
    )
    error = get_dataset_root_validation_error(str(marker_root))
    assert error is not None
    assert "unsupported dataset version" in error


def _write_annotation_label(label_dir: Path, measurement_path: Path, machine_name: str, data_dir: Path) -> Path:
    identity = build_measurement_identity(str(measurement_path), machine_name, data_dir=str(data_dir))
    source_checksum = hashlib.sha256(measurement_path.read_bytes()).hexdigest()
    label_path = label_dir / build_annotation_json_filename(source_checksum)
    label_path.write_text(
        json.dumps(
            {
                "schema_version": "2026-07-12",
                "label_model": "process_stability",
                "project_key": identity["project_key"],
                "measurement": {
                    "measurement_key": identity["measurement_key"],
                    "relative_source_path": identity["relative_path"],
                    "source_checksum_sha256": source_checksum,
                    "source_checksum_scope": "source_file_bytes",
                    "source_size_bytes": measurement_path.stat().st_size,
                },
                "label_sets": [
                    {
                        "labeler_id": "user-two",
                        "process_segments": [],
                        "stability_segments": [],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    return label_path


def test_rename_project_rewrites_annotation_label_identity(tmp_path: Path) -> None:
    data_dir = tmp_path / "measurement_data"
    label_dir = tmp_path / "labels"
    measurement_path = data_dir / "Default" / "Example Mill One" / "10.mat"
    measurement_path.parent.mkdir(parents=True)
    label_dir.mkdir()
    measurement_path.touch()
    old_label_path = _write_annotation_label(label_dir, measurement_path, "Example Mill One", data_dir)

    result = rename_project(
        data_dir=str(data_dir),
        label_dir=str(label_dir),
        project_key="default",
        new_project_name="Benchmark 2026",
    )

    new_measurement_path = data_dir / "Benchmark 2026" / "Example Mill One" / "10.mat"
    new_identity = build_measurement_identity(str(new_measurement_path), "Example Mill One", data_dir=str(data_dir))
    new_label_path = old_label_path

    assert result.project_key == "benchmark-2026"
    assert result.project_id is not None
    assert result.measurement_count == 1
    assert result.label_count == 1
    assert not (data_dir / "Default").exists()
    assert new_measurement_path.exists()
    assert new_label_path.exists()

    payload = json.loads(new_label_path.read_text(encoding="utf-8"))
    assert payload["project_key"] == "benchmark-2026"
    assert payload["project_id"] == result.project_id
    assert payload["measurement"]["measurement_key"] == new_identity["measurement_key"]
    assert payload["measurement"]["relative_source_path"] == "Benchmark 2026/Example Mill One/10.mat"
    machine_config = load_project_machine_config(data_dir / "Benchmark 2026")
    assert machine_config is not None
    assert machine_config["project_id"] == result.project_id
    assert machine_config["project_name"] == "Benchmark 2026"
    assert machine_config["project_key"] == "benchmark-2026"


def test_rename_project_updates_workspace_manifest_and_reports_progress(
    tmp_path: Path,
    monkeypatch,
) -> None:
    data_dir = tmp_path / "measurement_data"
    old_project_dir = data_dir / "Public Benchmark"
    measurement_path = old_project_dir / "Machine A" / "run.mat"
    measurement_path.parent.mkdir(parents=True)
    measurement_path.write_bytes(b"measurement")
    config = ensure_project_machine_config(old_project_dir)
    location = ensure_project_label_directory(
        tmp_path / "label_workspace",
        project_id=config["project_id"],
        project_name="Public Benchmark",
        project_key="public-benchmark",
    )
    _write_annotation_label(location.annotations_dir, measurement_path, "Machine A", data_dir)
    progress: list[tuple[str, int, int]] = []

    def unexpected_metadata_parse(*_args, **_kwargs):
        raise AssertionError("UI rename path should not rescan measurement metadata")

    monkeypatch.setattr(project_service, "_machine_name_for_file", unexpected_metadata_parse)
    result = rename_project(
        data_dir=str(data_dir),
        label_dir=str(location.annotations_dir),
        project_key="public-benchmark",
        project_path=str(old_project_dir),
        new_project_name="Public",
        progress_callback=lambda message, completed, total: progress.append(
            (message, completed, total)
        ),
    )

    manifest = load_project_label_manifest(
        location.project_dir / PROJECT_LABEL_MANIFEST_FILENAME
    )
    messages = {message for message, _completed, _total in progress}
    assert result.project_id == config["project_id"]
    assert manifest["project_id"] == config["project_id"]
    assert manifest["project_name"] == "Public"
    assert manifest["project_key"] == "public"
    assert "Preparing measurement references ..." in messages
    assert "Matching saved annotations ..." in messages
    assert "Creating recovery copies ..." in messages
    assert "Updating saved annotations ..." in messages
    assert progress[-1] == ("Project rename completed.", 1, 1)


def test_rename_project_cancellation_rolls_back_files_config_and_manifest(
    tmp_path: Path,
) -> None:
    data_dir = tmp_path / "measurement_data"
    old_project_dir = data_dir / "Public Benchmark"
    first_measurement = old_project_dir / "Machine A" / "first.mat"
    second_measurement = old_project_dir / "Machine A" / "second.mat"
    first_measurement.parent.mkdir(parents=True)
    first_measurement.write_bytes(b"first measurement")
    second_measurement.write_bytes(b"second measurement")
    config = ensure_project_machine_config(old_project_dir)
    location = ensure_project_label_directory(
        tmp_path / "label_workspace",
        project_id=config["project_id"],
        project_name="Public Benchmark",
        project_key="public-benchmark",
    )
    first_label = _write_annotation_label(
        location.annotations_dir,
        first_measurement,
        "Machine A",
        data_dir,
    )
    second_label = _write_annotation_label(
        location.annotations_dir,
        second_measurement,
        "Machine A",
        data_dir,
    )
    original_labels = {
        first_label: first_label.read_bytes(),
        second_label: second_label.read_bytes(),
    }
    cancel_requested = False
    progress_messages: list[str] = []

    def record_progress(message: str, completed: int, _total: int) -> None:
        nonlocal cancel_requested
        progress_messages.append(message)
        if message == "Updating saved annotations ..." and completed == 1:
            cancel_requested = True

    with pytest.raises(ProjectOperationCanceled):
        rename_project(
            data_dir=str(data_dir),
            label_dir=str(location.annotations_dir),
            project_key="public-benchmark",
            project_path=str(old_project_dir),
            new_project_name="Public",
            progress_callback=record_progress,
            cancel_callback=lambda: cancel_requested,
        )

    restored_config = load_project_machine_config(old_project_dir)
    manifest = load_project_label_manifest(
        location.project_dir / PROJECT_LABEL_MANIFEST_FILENAME
    )
    assert old_project_dir.is_dir()
    assert not (data_dir / "Public").exists()
    assert restored_config is not None
    assert restored_config["project_name"] == "Public Benchmark"
    assert restored_config["project_key"] == "public-benchmark"
    assert manifest["project_name"] == "Public Benchmark"
    assert manifest["project_key"] == "public-benchmark"
    assert {path: path.read_bytes() for path in original_labels} == original_labels
    assert "Restoring saved annotations ..." in progress_messages
    assert "Restoring project folder ..." in progress_messages


def test_archive_project_moves_project_and_matching_labels(tmp_path: Path) -> None:
    data_dir = tmp_path / "measurement_data"
    label_dir = tmp_path / "labels"
    measurement_path = data_dir / "Default" / "Example Mill One" / "10.mat"
    measurement_path.parent.mkdir(parents=True)
    label_dir.mkdir()
    measurement_path.touch()
    label_path = _write_annotation_label(label_dir, measurement_path, "Example Mill One", data_dir)

    result = archive_project(
        data_dir=str(data_dir),
        label_dir=str(label_dir),
        project_key="default",
    )

    assert result.measurement_count == 1
    assert result.label_count == 1
    assert not (data_dir / "Default").exists()
    assert Path(result.new_path).exists()
    assert not label_path.exists()
    assert result.backup_dir is not None
    assert (Path(result.backup_dir) / label_path.name).exists()
    assert "default" not in {project.key for project in scan_projects(str(data_dir))}


def test_rename_project_rolls_back_directory_config_and_labels_on_failure(
    tmp_path: Path,
    monkeypatch,
) -> None:
    data_dir = tmp_path / "measurement_data"
    label_dir = tmp_path / "labels"
    measurement_path = data_dir / "Public Benchmark" / "Machine A" / "run.mat"
    measurement_path.parent.mkdir(parents=True)
    measurement_path.write_bytes(b"measurement")
    label_dir.mkdir()
    label_path = _write_annotation_label(
        label_dir,
        measurement_path,
        "Machine A",
        data_dir,
    )
    original_label = label_path.read_bytes()
    original_rewrite = project_service._rewrite_relocated_label

    def _rewrite_then_fail(relocation) -> None:
        original_rewrite(relocation)
        raise RuntimeError("simulated rewrite failure")

    monkeypatch.setattr(
        project_service,
        "_rewrite_relocated_label",
        _rewrite_then_fail,
    )

    with pytest.raises(RuntimeError, match="simulated rewrite failure"):
        rename_project(
            data_dir=str(data_dir),
            label_dir=str(label_dir),
            project_key="public-benchmark",
            new_project_name="Public",
        )

    assert (data_dir / "Public Benchmark" / "Machine A" / "run.mat").exists()
    assert not (data_dir / "Public").exists()
    assert label_path.read_bytes() == original_label
    restored_config = load_project_machine_config(data_dir / "Public Benchmark")
    assert restored_config is not None
    assert restored_config["project_name"] == "Public Benchmark"
    assert restored_config["project_key"] == "public-benchmark"
