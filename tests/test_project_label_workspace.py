# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Tests for UUID-addressed, project-bound annotation storage."""

from __future__ import annotations

import json
from pathlib import Path
from uuid import uuid4

import pytest

from labeling_tool.services.project_label_workspace import (
    MIGRATION_BACKUPS_DIRNAME,
    PROJECT_LABEL_MANIFEST_FILENAME,
    ProjectLabelWorkspaceError,
    ensure_project_label_directory,
    import_project_annotations,
    load_project_label_manifest,
    migrate_flat_project_annotations,
)


def _annotation(*, project_key: str, marker: str = "original") -> dict:
    return {
        "schema_version": "2026-07-12",
        "label_model": "process_stability",
        "project_key": project_key,
        "measurement": {
            "measurement_key": f"machine-a__{marker}",
            "relative_source_path": f"Public Benchmark/Machine A/{marker}.mat",
            "source_checksum_sha256": "a" * 64,
            "source_checksum_scope": "source_file_bytes",
        },
        "label_sets": [
            {
                "labeler_id": "labeler-1",
                "process_segments": [],
                "stability_segments": [],
            }
        ],
    }


def test_projects_with_same_names_use_separate_uuid_directories(tmp_path: Path) -> None:
    first_id = str(uuid4())
    second_id = str(uuid4())

    first = ensure_project_label_directory(
        tmp_path,
        project_id=first_id,
        project_name="Public",
        project_key="public",
    )
    second = ensure_project_label_directory(
        tmp_path,
        project_id=second_id,
        project_name="Public",
        project_key="public",
    )

    assert first.annotations_dir != second.annotations_dir
    assert first.annotations_dir == tmp_path / "projects" / first_id / "annotations"
    assert second.annotations_dir == tmp_path / "projects" / second_id / "annotations"


def test_manifest_name_changes_but_project_identity_stays_stable(tmp_path: Path) -> None:
    project_id = str(uuid4())
    original = ensure_project_label_directory(
        tmp_path,
        project_id=project_id,
        project_name="Public Benchmark",
        project_key="public-benchmark",
    )

    renamed = ensure_project_label_directory(
        tmp_path,
        project_id=project_id,
        project_name="Public",
        project_key="public",
    )
    manifest = load_project_label_manifest(
        renamed.project_dir / PROJECT_LABEL_MANIFEST_FILENAME
    )

    assert renamed.project_dir == original.project_dir
    assert manifest["project_id"] == project_id
    assert manifest["project_name"] == "Public"
    assert manifest["project_key"] == "public"


def test_flat_annotations_are_backed_up_and_migrated_for_one_project(
    tmp_path: Path,
) -> None:
    project_id = str(uuid4())
    matching_path = tmp_path / "measurement_annotation_matching.json"
    unrelated_path = tmp_path / "measurement_annotation_unrelated.json"
    invalid_path = tmp_path / "measurement_annotation_invalid.json"
    matching_payload = _annotation(project_key="public-benchmark")
    unrelated_payload = _annotation(project_key="other-project", marker="other")
    matching_path.write_text(json.dumps(matching_payload), encoding="utf-8")
    unrelated_path.write_text(json.dumps(unrelated_payload), encoding="utf-8")
    invalid_path.write_text("not json", encoding="utf-8")

    result = migrate_flat_project_annotations(
        tmp_path,
        project_id=project_id,
        project_name="Public",
        project_key="public",
        legacy_project_keys=("public-benchmark",),
    )

    destination = result.annotations_dir / matching_path.name
    migrated = json.loads(destination.read_text(encoding="utf-8"))
    assert result.annotation_count == 1
    assert result.backup_dir is not None
    assert result.backup_dir.parent == tmp_path / MIGRATION_BACKUPS_DIRNAME
    assert (result.backup_dir / matching_path.name).read_text(encoding="utf-8") == json.dumps(
        matching_payload
    )
    assert not matching_path.exists()
    assert unrelated_path.exists()
    assert invalid_path.exists()
    assert migrated["project_id"] == project_id
    assert migrated["project_key"] == "public"
    assert migrated["measurement"]["project_id"] == project_id
    assert migrated["label_sets"] == matching_payload["label_sets"]


def test_flat_migration_rejects_conflict_before_removing_source(tmp_path: Path) -> None:
    project_id = str(uuid4())
    source = tmp_path / "measurement_annotation_conflict.json"
    source.write_text(
        json.dumps(_annotation(project_key="public-benchmark")),
        encoding="utf-8",
    )
    location = ensure_project_label_directory(
        tmp_path,
        project_id=project_id,
        project_name="Public Benchmark",
        project_key="public-benchmark",
    )
    conflicting = _annotation(project_key="public-benchmark", marker="different")
    (location.annotations_dir / source.name).write_text(
        json.dumps(conflicting),
        encoding="utf-8",
    )

    with pytest.raises(ProjectLabelWorkspaceError, match="Conflicting destination"):
        migrate_flat_project_annotations(
            tmp_path,
            project_id=project_id,
            project_name="Public Benchmark",
            project_key="public-benchmark",
        )

    assert source.exists()
    assert json.loads(
        (location.annotations_dir / source.name).read_text(encoding="utf-8")
    ) == conflicting


def test_project_import_copies_annotations_and_keeps_source_unchanged(
    tmp_path: Path,
) -> None:
    project_id = str(uuid4())
    source_dir = tmp_path / "historical-labels"
    workspace = tmp_path / "shared-workspace"
    source_dir.mkdir()
    source_path = source_dir / "measurement_annotation_source.json"
    source_payload = _annotation(project_key="default")
    source_bytes = json.dumps(source_payload).encode("utf-8")
    source_path.write_bytes(source_bytes)

    first = import_project_annotations(
        source_dir,
        workspace,
        project_id=project_id,
        project_name="Default",
        project_key="default",
    )
    second = import_project_annotations(
        source_dir,
        workspace,
        project_id=project_id,
        project_name="Default",
        project_key="default",
    )

    imported = json.loads(
        (first.annotations_dir / source_path.name).read_text(encoding="utf-8")
    )
    assert first.copied_count == 1
    assert first.existing_count == 0
    assert first.manifest_path is not None and first.manifest_path.is_file()
    assert second.copied_count == 0
    assert second.existing_count == 1
    assert source_path.read_bytes() == source_bytes
    assert imported["project_id"] == project_id
    assert imported["measurement"]["project_id"] == project_id
