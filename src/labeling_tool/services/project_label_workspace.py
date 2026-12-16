# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Project-bound local label storage with stable project identifiers.

The user chooses one label workspace. Each logical measurement project gets an
independent annotation directory addressed by its immutable UUID. Project
display names and folder-derived keys remain descriptive metadata only.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

from labeling_tool.atomic_io import atomic_write_bytes, atomic_write_json
from labeling_tool.io.annotation_json import is_annotation_json_data
from labeling_tool.runtime_config import normalize_project_key
from labeling_tool.services.project_machine_config import normalize_project_id


LABEL_WORKSPACE_SCHEMA_VERSION = 1
LABEL_WORKSPACE_PROJECTS_DIRNAME = "projects"
PROJECT_ANNOTATIONS_DIRNAME = "annotations"
PROJECT_LABEL_MANIFEST_FILENAME = ".label_tool_labels.json"
MIGRATION_BACKUPS_DIRNAME = "migration_backups"
PROJECT_IMPORTS_DIRNAME = "imports"


class ProjectLabelWorkspaceError(RuntimeError):
    """Raised when project label storage cannot be resolved safely."""


@dataclass(frozen=True)
class ProjectLabelLocation:
    """Resolved directories and manifest for one logical project."""

    workspace_dir: Path
    project_dir: Path
    annotations_dir: Path
    manifest_path: Path
    project_id: str


@dataclass(frozen=True)
class FlatLabelMigrationResult:
    """Outcome of migrating legacy top-level annotations into one project."""

    annotation_count: int
    backup_dir: Path | None
    annotations_dir: Path


@dataclass(frozen=True)
class ProjectLabelImportResult:
    """Outcome of safely copying annotations from another label directory."""

    copied_count: int
    existing_count: int
    matching_count: int
    manifest_path: Path | None
    annotations_dir: Path


def _utc_now_text() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace(
        "+00:00", "Z"
    )


def project_label_location(
    workspace_dir: str | Path,
    project_id: str,
) -> ProjectLabelLocation:
    """Return the canonical label location without touching the filesystem."""

    workspace = Path(workspace_dir).expanduser().resolve(strict=False)
    stable_id = normalize_project_id(project_id)
    project_dir = workspace / LABEL_WORKSPACE_PROJECTS_DIRNAME / stable_id
    return ProjectLabelLocation(
        workspace_dir=workspace,
        project_dir=project_dir,
        annotations_dir=project_dir / PROJECT_ANNOTATIONS_DIRNAME,
        manifest_path=project_dir / PROJECT_LABEL_MANIFEST_FILENAME,
        project_id=stable_id,
    )


def _canonical_manifest(
    *,
    project_id: str,
    project_name: str,
    project_key: str,
    created_at_utc: str | None = None,
) -> dict[str, Any]:
    stable_id = normalize_project_id(project_id)
    display_name = str(project_name or "").strip()
    normalized_key = normalize_project_key(project_key) or ""
    if not display_name or not normalized_key:
        raise ProjectLabelWorkspaceError(
            "Project name and project key are required for label storage."
        )
    return {
        "schema_version": LABEL_WORKSPACE_SCHEMA_VERSION,
        "project_id": stable_id,
        "project_name": display_name,
        "project_key": normalized_key,
        "created_at_utc": str(created_at_utc or _utc_now_text()),
        "updated_at_utc": _utc_now_text(),
        "annotations_directory": PROJECT_ANNOTATIONS_DIRNAME,
    }


def load_project_label_manifest(path: str | Path) -> dict[str, Any]:
    """Load and validate one project-label manifest."""

    manifest_path = Path(path).expanduser().resolve(strict=False)
    try:
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ProjectLabelWorkspaceError(
            f"Project label manifest is unreadable: {manifest_path}: {exc}"
        ) from exc
    if not isinstance(raw, Mapping):
        raise ProjectLabelWorkspaceError(
            f"Project label manifest must be a JSON object: {manifest_path}"
        )
    if int(raw.get("schema_version") or 0) != LABEL_WORKSPACE_SCHEMA_VERSION:
        raise ProjectLabelWorkspaceError(
            f"Unsupported project label manifest schema: {raw.get('schema_version')!r}."
        )
    canonical = _canonical_manifest(
        project_id=str(raw.get("project_id") or ""),
        project_name=str(raw.get("project_name") or ""),
        project_key=str(raw.get("project_key") or ""),
        created_at_utc=str(raw.get("created_at_utc") or ""),
    )
    canonical["updated_at_utc"] = str(raw.get("updated_at_utc") or "")
    if raw.get("annotations_directory") != PROJECT_ANNOTATIONS_DIRNAME:
        raise ProjectLabelWorkspaceError(
            "Project label manifest contains an unsupported annotations directory."
        )
    return canonical


def ensure_project_label_directory(
    workspace_dir: str | Path,
    *,
    project_id: str,
    project_name: str,
    project_key: str,
) -> ProjectLabelLocation:
    """Create or validate the isolated annotation directory for a project."""

    location = project_label_location(workspace_dir, project_id)
    location.annotations_dir.mkdir(parents=True, exist_ok=True)
    if location.manifest_path.is_file():
        current = load_project_label_manifest(location.manifest_path)
        if current["project_id"] != location.project_id:
            raise ProjectLabelWorkspaceError(
                "Project label directory belongs to a different project ID."
            )
        desired_name = str(project_name or "").strip()
        desired_key = normalize_project_key(project_key) or ""
        if (
            current.get("project_name") != desired_name
            or current.get("project_key") != desired_key
        ):
            updated = _canonical_manifest(
                project_id=location.project_id,
                project_name=desired_name,
                project_key=desired_key,
                created_at_utc=str(current.get("created_at_utc") or ""),
            )
            atomic_write_json(location.manifest_path, updated, backup=True)
        return location

    manifest = _canonical_manifest(
        project_id=location.project_id,
        project_name=project_name,
        project_key=project_key,
    )
    atomic_write_json(location.manifest_path, manifest)
    return location


def update_project_label_manifest_identity(
    annotations_dir: str | Path,
    *,
    project_id: str,
    project_name: str,
    project_key: str,
) -> Path | None:
    """Update descriptive project fields in an existing label manifest.

    Annotation directories are addressed by the immutable project UUID.  The
    project name and key stored next to them are descriptive metadata and must
    follow a user-initiated project rename.  Legacy flat label directories do
    not have this manifest; those are accepted and return ``None``.
    """

    annotation_path = Path(annotations_dir).expanduser().resolve(strict=False)
    manifest_path = annotation_path.parent / PROJECT_LABEL_MANIFEST_FILENAME
    if not manifest_path.is_file():
        return None

    current = load_project_label_manifest(manifest_path)
    stable_id = normalize_project_id(project_id)
    if current["project_id"] != stable_id:
        raise ProjectLabelWorkspaceError(
            "Project label manifest belongs to a different project ID."
        )
    updated = _canonical_manifest(
        project_id=stable_id,
        project_name=project_name,
        project_key=project_key,
        created_at_utc=str(current.get("created_at_utc") or ""),
    )
    atomic_write_json(manifest_path, updated)
    return manifest_path


def _annotation_matches_project(
    payload: Mapping[str, Any],
    *,
    project_id: str,
    project_keys: set[str],
) -> bool:
    stored_id = str(payload.get("project_id") or "").strip()
    if stored_id:
        try:
            return normalize_project_id(stored_id) == project_id
        except Exception:
            return False
    stored_key = normalize_project_key(payload.get("project_key")) or ""
    return bool(stored_key and stored_key in project_keys)


def _json_content_hash(payload: Mapping[str, Any]) -> str:
    serialized = json.dumps(
        payload,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest()


def _with_project_identity(
    payload: Mapping[str, Any],
    *,
    project_id: str,
    project_key: str,
) -> dict[str, Any]:
    """Return a copy carrying the current stable and descriptive identities."""

    updated = dict(payload)
    updated["project_id"] = project_id
    updated["project_key"] = normalize_project_key(project_key)
    measurement = updated.get("measurement")
    if isinstance(measurement, Mapping):
        updated_measurement = dict(measurement)
        updated_measurement["project_id"] = project_id
        updated["measurement"] = updated_measurement
    return updated


def migrate_flat_project_annotations(
    workspace_dir: str | Path,
    *,
    project_id: str,
    project_name: str,
    project_key: str,
    legacy_project_keys: tuple[str, ...] = (),
) -> FlatLabelMigrationResult:
    """Move matching legacy top-level annotations into project storage.

    Every source is copied to a timestamped backup before it is removed. The
    destination is written atomically and conflicts are rejected during the
    preflight phase, so unrelated project labels are never moved implicitly.
    """

    location = ensure_project_label_directory(
        workspace_dir,
        project_id=project_id,
        project_name=project_name,
        project_key=project_key,
    )
    project_keys = {
        key
        for value in (project_key, *legacy_project_keys)
        if (key := normalize_project_key(value))
    }
    candidates: list[tuple[Path, dict[str, Any], Path]] = []
    for source_path in sorted(
        location.workspace_dir.glob("measurement_annotation_*.json"),
        key=lambda path: path.name.casefold(),
    ):
        try:
            payload = json.loads(source_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not is_annotation_json_data(payload):
            continue
        if not _annotation_matches_project(
            payload,
            project_id=location.project_id,
            project_keys=project_keys,
        ):
            continue
        updated = _with_project_identity(
            payload,
            project_id=location.project_id,
            project_key=project_key,
        )
        destination = location.annotations_dir / source_path.name
        if destination.exists():
            try:
                existing = json.loads(destination.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                raise ProjectLabelWorkspaceError(
                    f"Existing destination annotation is unreadable: {destination}"
                ) from exc
            if _json_content_hash(existing) != _json_content_hash(updated):
                raise ProjectLabelWorkspaceError(
                    f"Conflicting destination annotation already exists: {destination}"
                )
        candidates.append((source_path, updated, destination))

    if not candidates:
        return FlatLabelMigrationResult(
            annotation_count=0,
            backup_dir=None,
            annotations_dir=location.annotations_dir,
        )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_dir = (
        location.workspace_dir
        / MIGRATION_BACKUPS_DIRNAME
        / f"flat_labels_{normalize_project_key(project_key)}_{timestamp}"
    )
    backup_dir.mkdir(parents=True, exist_ok=False)
    written_destinations: list[Path] = []
    try:
        for source_path, updated, destination in candidates:
            backup_path = backup_dir / source_path.name
            atomic_write_bytes(backup_path, source_path.read_bytes())
            if not destination.exists():
                atomic_write_json(destination, updated)
                written_destinations.append(destination)
        for source_path, _updated, _destination in candidates:
            source_path.unlink()
        atomic_write_json(
            backup_dir / "migration_manifest.json",
            {
                "schema_version": 1,
                "migrated_at_utc": _utc_now_text(),
                "project_id": location.project_id,
                "project_name": str(project_name),
                "project_key": normalize_project_key(project_key),
                "annotation_count": len(candidates),
                "destination": str(location.annotations_dir),
                "annotations": [
                    {
                        "filename": source.name,
                        "source_sha256": hashlib.sha256(
                            (backup_dir / source.name).read_bytes()
                        ).hexdigest(),
                    }
                    for source, _updated, _destination in candidates
                ],
            },
        )
    except BaseException:
        for source_path, _updated, _destination in candidates:
            backup_path = backup_dir / source_path.name
            if not source_path.exists() and backup_path.exists():
                atomic_write_bytes(source_path, backup_path.read_bytes())
        for destination in written_destinations:
            destination.unlink(missing_ok=True)
        raise

    return FlatLabelMigrationResult(
        annotation_count=len(candidates),
        backup_dir=backup_dir,
        annotations_dir=location.annotations_dir,
    )


def import_project_annotations(
    source_dir: str | Path,
    workspace_dir: str | Path,
    *,
    project_id: str,
    project_name: str,
    project_key: str,
    legacy_project_keys: tuple[str, ...] = (),
) -> ProjectLabelImportResult:
    """Copy one project's annotations into a shared workspace safely.

    The source remains untouched, so this operation is suitable for combining
    several historical label directories. All conflicts are detected before
    the first destination file is written; an interrupted import can be run
    again because existing identical files are accepted.
    """

    source_root = Path(source_dir).expanduser().resolve(strict=False)
    if not source_root.is_dir():
        raise ProjectLabelWorkspaceError(
            f"Source annotation directory does not exist: {source_root}"
        )
    location = ensure_project_label_directory(
        workspace_dir,
        project_id=project_id,
        project_name=project_name,
        project_key=project_key,
    )
    project_keys = {
        key
        for value in (project_key, *legacy_project_keys)
        if (key := normalize_project_key(value))
    }
    candidates: list[tuple[Path, dict[str, Any], Path, bool]] = []
    for source_path in sorted(
        source_root.glob("measurement_annotation_*.json"),
        key=lambda path: path.name.casefold(),
    ):
        try:
            payload = json.loads(source_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not is_annotation_json_data(payload):
            continue
        if not _annotation_matches_project(
            payload,
            project_id=location.project_id,
            project_keys=project_keys,
        ):
            continue
        updated = _with_project_identity(
            payload,
            project_id=location.project_id,
            project_key=project_key,
        )
        destination = location.annotations_dir / source_path.name
        already_present = False
        if destination.exists():
            try:
                existing = json.loads(destination.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                raise ProjectLabelWorkspaceError(
                    f"Existing destination annotation is unreadable: {destination}"
                ) from exc
            if _json_content_hash(existing) != _json_content_hash(updated):
                raise ProjectLabelWorkspaceError(
                    f"Conflicting destination annotation already exists: {destination}"
                )
            already_present = True
        candidates.append((source_path, updated, destination, already_present))

    new_candidates = [candidate for candidate in candidates if not candidate[3]]
    if not candidates:
        return ProjectLabelImportResult(
            copied_count=0,
            existing_count=0,
            matching_count=0,
            manifest_path=None,
            annotations_dir=location.annotations_dir,
        )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    imports_dir = location.project_dir / PROJECT_IMPORTS_DIRNAME
    manifest_path = imports_dir / f"import_{timestamp}.json"
    written: list[Path] = []
    try:
        for _source, updated, destination, already_present in candidates:
            if already_present:
                continue
            atomic_write_json(destination, updated)
            written.append(destination)
        atomic_write_json(
            manifest_path,
            {
                "schema_version": 1,
                "imported_at_utc": _utc_now_text(),
                "project_id": location.project_id,
                "project_name": str(project_name),
                "project_key": normalize_project_key(project_key),
                "source_directory": str(source_root),
                "matching_annotation_count": len(candidates),
                "copied_annotation_count": len(new_candidates),
                "existing_annotation_count": len(candidates) - len(new_candidates),
                "annotations": [
                    {
                        "filename": source.name,
                        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                    }
                    for source, _updated, _destination, _existing in candidates
                ],
            },
        )
    except BaseException:
        for destination in written:
            destination.unlink(missing_ok=True)
        raise

    return ProjectLabelImportResult(
        copied_count=len(new_candidates),
        existing_count=len(candidates) - len(new_candidates),
        matching_count=len(candidates),
        manifest_path=manifest_path,
        annotations_dir=location.annotations_dir,
    )


__all__ = [
    "FlatLabelMigrationResult",
    "LABEL_WORKSPACE_PROJECTS_DIRNAME",
    "LABEL_WORKSPACE_SCHEMA_VERSION",
    "MIGRATION_BACKUPS_DIRNAME",
    "PROJECT_IMPORTS_DIRNAME",
    "PROJECT_ANNOTATIONS_DIRNAME",
    "PROJECT_LABEL_MANIFEST_FILENAME",
    "ProjectLabelLocation",
    "ProjectLabelImportResult",
    "ProjectLabelWorkspaceError",
    "ensure_project_label_directory",
    "import_project_annotations",
    "load_project_label_manifest",
    "migrate_flat_project_annotations",
    "project_label_location",
    "update_project_label_manifest_identity",
]
