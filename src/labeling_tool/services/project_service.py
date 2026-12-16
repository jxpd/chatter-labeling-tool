# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Project discovery and filtering for measurement datasets."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
from typing import Callable

from labeling_tool.atomic_io import atomic_write_bytes, atomic_write_json
from labeling_tool.core.data_utils import parse_metadata_from_filename
from labeling_tool.io.csv_import import is_likely_measurement_csv_path
from labeling_tool.io.annotation_json import is_annotation_json_data
from labeling_tool.runtime_config import (
    build_measurement_identity,
    is_project_machine_measurement_path,
    normalize_project_key,
)
from labeling_tool.services.project_machine_config import (
    PROJECT_MACHINE_CONFIG_FILENAME,
    ProjectMachineConfigError,
    ensure_project_machine_config,
    load_project_machine_config,
    rewrite_project_machine_config_identity,
)
from labeling_tool.services.project_label_workspace import (
    PROJECT_LABEL_MANIFEST_FILENAME,
    update_project_label_manifest_identity,
)


ProjectProgressCallback = Callable[[str, int, int], None]
ProjectCancelCallback = Callable[[], bool]
PROJECT_PROGRESS_UPDATE_INTERVAL = 20


class ProjectOperationCanceled(InterruptedError):
    """Raised after a project operation was canceled and rolled back safely."""


def _report_progress(
    callback: ProjectProgressCallback | None,
    message: str,
    completed: int = 0,
    total: int = 0,
) -> None:
    if callback is not None:
        callback(str(message), max(0, int(completed)), max(0, int(total)))


def _report_iteration_progress(
    callback: ProjectProgressCallback | None,
    message: str,
    completed: int,
    total: int,
) -> None:
    """Throttle GUI updates without reducing cancellation responsiveness."""

    if (
        completed <= 1
        or completed >= total
        or completed % PROJECT_PROGRESS_UPDATE_INTERVAL == 0
    ):
        _report_progress(callback, message, completed, total)


def _raise_if_canceled(
    callback: ProjectCancelCallback | None,
    message: str = "Project operation canceled by user.",
) -> None:
    if callback is not None and callback():
        raise ProjectOperationCanceled(message)


@dataclass(frozen=True)
class ProjectInfo:
    """Small value object used by project UI and maintenance tools."""

    key: str
    display_name: str
    path: str
    file_count: int
    machine_count: int
    project_id: str | None = None


@dataclass(frozen=True)
class ProjectOperationResult:
    """Outcome of a project filesystem operation."""

    project_key: str | None
    project_name: str
    old_path: str
    new_path: str
    measurement_count: int
    label_count: int
    backup_dir: str | None = None
    project_id: str | None = None


@dataclass(frozen=True)
class _MeasurementRelocation:
    old_path: Path
    new_path: Path
    machine_name: str
    old_measurement_key: str
    new_measurement_key: str
    new_relative_path: str
    new_project_key: str
    new_project_id: str


@dataclass(frozen=True)
class _LabelRelocation:
    source_path: Path
    target_path: Path
    measurement: _MeasurementRelocation


def project_key_from_name(name: str) -> str:
    """Return a stable project key for a user-facing project folder name."""

    key = normalize_project_key(name)
    if not key:
        raise ValueError("Project name must not be empty.")
    return key


def _is_measurement_path_for_scan_root(path: Path, root: Path, *, root_is_project: bool) -> bool:
    try:
        relative_parts = path.resolve(strict=False).relative_to(root).parts
    except (OSError, ValueError):
        return False
    if any(str(part).startswith(".") for part in relative_parts):
        return False
    if root_is_project:
        if len(relative_parts) != 2:
            return False
        machine_folder = str(relative_parts[0] or "").strip().lower()
        return bool(machine_folder) and machine_folder != "raw_data"
    return is_project_machine_measurement_path(path, data_dir=str(root))


def _iter_supported_measurement_files(data_dir: str, *, root_is_project: bool = False) -> list[str]:
    root = Path(str(data_dir)).expanduser().resolve(strict=False)
    if not root.is_dir():
        return []
    files = [
        path
        for path in root.rglob("*.mat")
        if path.is_file() and _is_measurement_path_for_scan_root(path, root, root_is_project=root_is_project)
    ]
    files.extend(
        path
        for path in root.rglob("*.csv")
        if path.is_file() and is_likely_measurement_csv_path(path)
        and _is_measurement_path_for_scan_root(path, root, root_is_project=root_is_project)
    )
    deduped: list[str] = []
    seen: set[str] = set()
    for path in sorted(files, key=lambda item: (item.name.lower(), str(item).lower())):
        try:
            relative_parts = path.resolve(strict=False).relative_to(root).parts
        except (OSError, ValueError):
            relative_parts = path.parts
        if any(str(part).startswith(".") for part in relative_parts):
            continue
        key = str(path.resolve(strict=False)).lower()
        if key in seen:
            continue
        seen.add(key)
        deduped.append(str(path.resolve(strict=False)))
    return deduped


def _has_direct_measurements(directory: Path) -> bool:
    """Return whether a top-level folder looks like a legacy machine folder."""

    if any(path.is_file() for path in directory.glob("*.mat")):
        return True
    return any(
        path.is_file() and is_likely_measurement_csv_path(path)
        for path in directory.glob("*.csv")
    )


def _machine_name_for_file(file_path: str, *, data_dir: str) -> str:
    metadata = parse_metadata_from_filename(file_path, data_dir=data_dir)
    return str(metadata.get("machine") or "Unknown")


def _project_folder_parts(
    file_path: str,
    *,
    data_dir: str | Path,
) -> tuple[str, str] | None:
    """Return project and machine folders for the enforced dataset layout."""

    root = Path(str(data_dir)).expanduser().resolve(strict=False)
    path = Path(str(file_path)).expanduser().resolve(strict=False)
    try:
        parts = path.relative_to(root).parts
    except ValueError:
        return None
    if len(parts) != 3 or any(str(part).startswith(".") for part in parts):
        return None
    project_folder = str(parts[0] or "").strip()
    machine_folder = str(parts[1] or "").strip()
    if not project_folder or not machine_folder or machine_folder.lower() == "raw_data":
        return None
    return project_folder, machine_folder


def _configured_project_id(project_path: str | Path) -> str | None:
    """Read a stable ID without creating or upgrading project files."""

    try:
        payload = load_project_machine_config(project_path)
    except ProjectMachineConfigError:
        return None
    if not isinstance(payload, dict):
        return None
    value = str(payload.get("project_id") or "").strip()
    return value or None


def project_key_for_measurement(file_path: str, *, data_dir: str) -> str:
    """Infer the project key for one measurement path."""

    folder_parts = _project_folder_parts(file_path, data_dir=data_dir)
    return normalize_project_key(folder_parts[0]) if folder_parts else ""


def scan_projects(
    data_dir: str,
    *,
    file_paths: list[str] | None = None,
) -> list[ProjectInfo]:
    """Group measurement files by their project and machine folders.

    ``file_paths`` lets callers reuse an inventory they have already built,
    avoiding a second recursive filesystem traversal during a project refresh.
    """

    root = Path(str(data_dir)).expanduser().resolve(strict=False)
    grouped: dict[str, dict] = {}
    measurement_files = (
        list(file_paths)
        if file_paths is not None
        else _iter_supported_measurement_files(str(root))
    )
    for file_path in measurement_files:
        folder_parts = _project_folder_parts(file_path, data_dir=root)
        if folder_parts is None:
            continue
        display_name, machine_name = folder_parts
        project_key = normalize_project_key(display_name)
        if not project_key:
            continue
        entry = grouped.setdefault(
            project_key,
            {
                "display_name": display_name,
                "path": str((root / display_name).resolve(strict=False)),
                "file_count": 0,
                "machines": set(),
            },
        )
        entry["file_count"] += 1
        entry["machines"].add(machine_name)

    for child in sorted(root.iterdir() if root.is_dir() else [], key=lambda item: item.name.lower()):
        if not child.is_dir() or child.name.startswith("."):
            continue
        if _has_direct_measurements(child):
            continue
        project_key = normalize_project_key(child.name)
        if not project_key or project_key in grouped:
            continue
        grouped[project_key] = {
            "display_name": child.name,
            "path": str(child.resolve(strict=False)),
            "file_count": 0,
            "machines": set(),
        }

    projects = [
        ProjectInfo(
            key=key,
            display_name=str(values["display_name"]),
            path=str(values["path"]),
            file_count=int(values["file_count"]),
            machine_count=len(values["machines"]),
            project_id=_configured_project_id(str(values["path"])),
        )
        for key, values in grouped.items()
    ]
    return sorted(projects, key=lambda item: item.display_name.lower())


def filter_files_for_project(file_paths: list[str], *, data_dir: str, project_key: str | None) -> list[str]:
    """Return only files belonging to the selected project key."""

    normalized_key = normalize_project_key(project_key)
    if not normalized_key:
        return []
    return [
        file_path
        for file_path in file_paths
        if project_key_for_measurement(file_path, data_dir=data_dir) == normalized_key
    ]


def create_project_directory(data_dir: str, project_name: str) -> ProjectInfo:
    """Create a project folder and return an empty project descriptor."""

    project_key = project_key_from_name(project_name)
    display_name = str(project_name or "").strip()
    root = Path(str(data_dir)).expanduser().resolve(strict=False)
    project_path = (root / display_name).resolve(strict=False)
    if project_path.exists() and not project_path.is_dir():
        raise ValueError(f"Project path exists and is not a directory:\n{project_path}")
    project_path.mkdir(parents=True, exist_ok=True)
    config = ensure_project_machine_config(project_path, machine_names=[])
    return ProjectInfo(
        key=project_key,
        display_name=display_name,
        path=str(project_path),
        file_count=0,
        machine_count=0,
        project_id=str(config["project_id"]),
    )


def project_display_name(projects: list[ProjectInfo], project_key: str | None) -> str:
    normalized_key = normalize_project_key(project_key)
    for project in projects:
        if project.key == normalized_key:
            return project.display_name
    return normalized_key or ""


def _project_by_key(data_dir: str, project_key: str) -> ProjectInfo:
    normalized_key = normalize_project_key(project_key)
    for project in scan_projects(data_dir):
        if project.key == normalized_key:
            return project
    raise ValueError(f"Project not found: {project_key}")


def _project_for_rename(
    data_dir: str,
    project_key: str,
    project_path: str | None,
) -> ProjectInfo:
    """Resolve a project, using the UI's already validated path when available."""

    if not project_path:
        return _project_by_key(data_dir, project_key)

    root = Path(str(data_dir)).expanduser().resolve(strict=False)
    path = Path(str(project_path)).expanduser().resolve(strict=False)
    normalized_key = normalize_project_key(project_key)
    if path.parent != root or not path.is_dir():
        raise ValueError(f"Project folder is no longer available: {path}")
    if normalize_project_key(path.name) != normalized_key:
        raise ValueError(
            "Selected project path no longer matches the requested project key."
        )
    return ProjectInfo(
        key=normalized_key or "",
        display_name=path.name,
        path=str(path),
        file_count=0,
        machine_count=0,
        project_id=_configured_project_id(path),
    )


def _measurement_relocations(
    *,
    data_dir: Path,
    old_project_path: Path,
    new_project_path: Path,
    new_project_key: str,
    new_project_id: str,
    progress_callback: ProjectProgressCallback | None = None,
    cancel_callback: ProjectCancelCallback | None = None,
) -> list[_MeasurementRelocation]:
    measurement_files = _iter_supported_measurement_files(
        str(old_project_path),
        root_is_project=True,
    )
    total = len(measurement_files)
    _report_progress(progress_callback, "Preparing measurement references ...", 0, total)
    relocations: list[_MeasurementRelocation] = []
    for index, old_file_text in enumerate(measurement_files, start=1):
        _raise_if_canceled(cancel_callback)
        old_file = Path(old_file_text).resolve(strict=False)
        relative_inside_project = old_file.relative_to(old_project_path)
        new_file = (new_project_path / relative_inside_project).resolve(strict=False)
        # The validated project layout is <project>/<machine>/<measurement>.
        # Reading the machine directly from the folder avoids reparsing all
        # measurement metadata during a purely structural rename.
        machine_name = str(relative_inside_project.parts[0])
        old_identity = build_measurement_identity(str(old_file), machine_name, data_dir=str(data_dir))
        new_identity = build_measurement_identity(str(new_file), machine_name, data_dir=str(data_dir))
        relocations.append(
            _MeasurementRelocation(
                old_path=old_file,
                new_path=new_file,
                machine_name=machine_name,
                old_measurement_key=old_identity["measurement_key"],
                new_measurement_key=new_identity["measurement_key"],
                new_relative_path=new_identity["relative_path"],
                new_project_key=new_project_key,
                new_project_id=new_project_id,
            )
        )
        _report_iteration_progress(
            progress_callback,
            "Preparing measurement references ...",
            index,
            total,
        )
    _raise_if_canceled(cancel_callback)
    return relocations


def _read_json(path: Path) -> dict | None:
    try:
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _label_set_suffix(label_path: Path, measurement_key: str) -> str | None:
    prefix = f"label_{measurement_key}__"
    name = label_path.name
    if not name.startswith(prefix) or not name.endswith(".json"):
        return None
    return name[len(prefix) : -len(".json")]


def _label_relocations_for_measurements(
    label_dir: Path,
    relocations: list[_MeasurementRelocation],
    *,
    progress_callback: ProjectProgressCallback | None = None,
    cancel_callback: ProjectCancelCallback | None = None,
) -> list[_LabelRelocation]:
    by_key = {relocation.old_measurement_key: relocation for relocation in relocations}
    label_relocations: list[_LabelRelocation] = []
    label_paths = sorted(label_dir.glob("*.json"), key=lambda path: path.name.lower())
    total = len(label_paths)
    _report_progress(progress_callback, "Matching saved annotations ...", 0, total)
    for index, label_path in enumerate(label_paths, start=1):
        _raise_if_canceled(cancel_callback)
        data = _read_json(label_path)
        if not is_annotation_json_data(data):
            _report_iteration_progress(
                progress_callback,
                "Matching saved annotations ...",
                index,
                total,
            )
            continue
        measurement_payload = data.get("measurement") if isinstance(data, dict) else {}
        old_key = str(measurement_payload.get("measurement_key") or "")
        relocation = by_key.get(old_key)
        suffix = _label_set_suffix(label_path, old_key) if relocation is not None else None
        if relocation is not None and suffix is not None:
            target_path = label_dir / f"label_{relocation.new_measurement_key}__{suffix}.json"
        else:
            target_path = label_path if relocation is not None else None
        if relocation is None or suffix is None:
            for candidate_key, candidate_relocation in by_key.items():
                suffix = _label_set_suffix(label_path, candidate_key)
                if suffix is not None:
                    relocation = candidate_relocation
                    target_path = (
                        label_dir
                        / f"label_{candidate_relocation.new_measurement_key}__{suffix}.json"
                    )
                    break
        if relocation is None or target_path is None:
            _report_iteration_progress(
                progress_callback,
                "Matching saved annotations ...",
                index,
                total,
            )
            continue
        label_relocations.append(
            _LabelRelocation(
                source_path=label_path,
                target_path=target_path,
                measurement=relocation,
            )
        )
        _report_iteration_progress(
            progress_callback,
            "Matching saved annotations ...",
            index,
            total,
        )
    _raise_if_canceled(cancel_callback)
    return label_relocations


def _backup_file(path: Path, backup_dir: Path) -> Path:
    backup_dir.mkdir(parents=True, exist_ok=True)
    target = backup_dir / path.name
    suffix = 1
    while target.exists():
        target = backup_dir / f"{path.stem}.{suffix}{path.suffix}"
        suffix += 1
    try:
        # A hard link is effectively instantaneous and remains an independent
        # recovery copy because annotation updates replace files atomically.
        # Fall back to a physical copy across filesystems or where links are
        # not supported.
        os.link(path, target)
    except OSError:
        shutil.copy2(path, target)
    return target


def _assert_no_label_target_conflicts(label_relocations: list[_LabelRelocation]) -> None:
    conflicts = [
        relocation.target_path
        for relocation in label_relocations
        if relocation.target_path.exists()
        and relocation.target_path.resolve(strict=False) != relocation.source_path.resolve(strict=False)
    ]
    if conflicts:
        conflict_text = "\n".join(str(path) for path in conflicts[:20])
        raise ValueError(f"Target label files already exist:\n{conflict_text}")


def _prepare_label_backups(
    label_relocations: list[_LabelRelocation],
    backup_dir: Path,
    *,
    progress_callback: ProjectProgressCallback | None = None,
    cancel_callback: ProjectCancelCallback | None = None,
) -> dict[Path, Path]:
    """Copy every source label before the rename transaction changes state."""

    backups: dict[Path, Path] = {}
    total = len({item.source_path.resolve(strict=False) for item in label_relocations})
    _report_progress(progress_callback, "Creating recovery copies ...", 0, total)
    try:
        for relocation in label_relocations:
            _raise_if_canceled(cancel_callback)
            source_path = relocation.source_path.resolve(strict=False)
            if source_path in backups:
                continue
            backups[source_path] = _backup_file(source_path, backup_dir)
            _report_iteration_progress(
                progress_callback,
                "Creating recovery copies ...",
                len(backups),
                total,
            )
        _raise_if_canceled(cancel_callback)
    except BaseException:
        # No source file has changed at this point, so an incomplete recovery
        # directory can be removed without affecting user data.
        shutil.rmtree(backup_dir, ignore_errors=True)
        raise
    return backups


def _restore_relocated_labels(
    label_relocations: list[_LabelRelocation],
    backups: dict[Path, Path],
    *,
    progress_callback: ProjectProgressCallback | None = None,
) -> None:
    """Restore all labels after a failed rename attempt."""

    total = len(label_relocations)
    _report_progress(progress_callback, "Restoring saved annotations ...", 0, total)
    for index, relocation in enumerate(reversed(label_relocations), start=1):
        source_path = relocation.source_path.resolve(strict=False)
        target_path = relocation.target_path.resolve(strict=False)
        if target_path != source_path:
            target_path.unlink(missing_ok=True)
        backup_path = backups.get(source_path)
        if backup_path is not None and backup_path.is_file():
            atomic_write_bytes(source_path, backup_path.read_bytes())
        _report_iteration_progress(
            progress_callback,
            "Restoring saved annotations ...",
            index,
            total,
        )


def _rewrite_relocated_label(relocation: _LabelRelocation) -> None:
    data = _read_json(relocation.source_path)
    if not is_annotation_json_data(data):
        raise ValueError(
            f"Annotation changed or became unreadable during project rename: "
            f"{relocation.source_path}"
        )

    measurement_payload = dict(data.get("measurement") or {})
    measurement_payload["measurement_key"] = relocation.measurement.new_measurement_key
    measurement_payload["relative_source_path"] = relocation.measurement.new_relative_path
    data["measurement"] = measurement_payload
    data["project_key"] = relocation.measurement.new_project_key
    data["project_id"] = relocation.measurement.new_project_id

    atomic_write_json(relocation.target_path, data)
    if relocation.target_path != relocation.source_path and relocation.source_path.exists():
        relocation.source_path.unlink()


def rename_project(
    *,
    data_dir: str,
    label_dir: str,
    project_key: str,
    new_project_name: str,
    project_path: str | None = None,
    progress_callback: ProjectProgressCallback | None = None,
    cancel_callback: ProjectCancelCallback | None = None,
) -> ProjectOperationResult:
    """Rename a project and update labels with progress and safe cancellation.

    Cancellation is cooperative.  Before the first mutation it stops
    immediately; afterwards the original project folder, configuration,
    annotation files, and label-workspace manifest are restored before the
    cancellation is reported to the caller.
    """

    _report_progress(progress_callback, "Validating project ...")
    _raise_if_canceled(cancel_callback)
    root = Path(str(data_dir)).expanduser().resolve(strict=False)
    project = _project_for_rename(data_dir, project_key, project_path)
    project_config = ensure_project_machine_config(project.path)
    stable_project_id = str(project_config["project_id"])
    new_name = str(new_project_name or "").strip()
    new_key = project_key_from_name(new_name)
    if new_key == project.key:
        raise ValueError("The new project name resolves to the current project key.")

    old_path = Path(project.path).expanduser().resolve(strict=False)
    new_path = (root / new_name).resolve(strict=False)
    if new_path.exists():
        raise ValueError(f"Target project folder already exists:\n{new_path}")
    key_conflicts = [
        child
        for child in root.iterdir()
        if child.is_dir()
        and not child.name.startswith(".")
        and child.resolve(strict=False) != old_path
        and normalize_project_key(child.name) == new_key
    ]
    if key_conflicts:
        raise ValueError(
            "Another project already resolves to the requested project key: "
            f"{new_key}"
        )
    _raise_if_canceled(cancel_callback)

    label_root = Path(str(label_dir)).expanduser().resolve(strict=False)
    backup_dir = label_root / (
        f"project_rename_backup_{project.key}_"
        f"{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
    )
    measurement_relocations = _measurement_relocations(
        data_dir=root,
        old_project_path=old_path,
        new_project_path=new_path,
        new_project_key=new_key,
        new_project_id=stable_project_id,
        progress_callback=progress_callback,
        cancel_callback=cancel_callback,
    )
    label_relocations = _label_relocations_for_measurements(
        label_root,
        measurement_relocations,
        progress_callback=progress_callback,
        cancel_callback=cancel_callback,
    )
    _assert_no_label_target_conflicts(label_relocations)
    original_config_path = old_path / PROJECT_MACHINE_CONFIG_FILENAME
    original_config_bytes = original_config_path.read_bytes()
    manifest_path = label_root.parent / PROJECT_LABEL_MANIFEST_FILENAME
    original_manifest_bytes = manifest_path.read_bytes() if manifest_path.is_file() else None
    label_backups = (
        _prepare_label_backups(
            label_relocations,
            backup_dir,
            progress_callback=progress_callback,
            cancel_callback=cancel_callback,
        )
        if label_relocations
        else {}
    )
    _raise_if_canceled(cancel_callback)
    project_moved = False
    rewritten_labels: list[_LabelRelocation] = []
    try:
        _report_progress(progress_callback, "Renaming project folder ...", 0, 1)
        shutil.move(str(old_path), str(new_path))
        project_moved = True
        _report_progress(progress_callback, "Renaming project folder ...", 1, 1)
        _raise_if_canceled(cancel_callback)

        _report_progress(progress_callback, "Updating project configuration ...", 0, 1)
        rewrite_project_machine_config_identity(
            new_path,
            project_name=new_name,
        )
        _report_progress(progress_callback, "Updating project configuration ...", 1, 1)
        _raise_if_canceled(cancel_callback)

        total_labels = len(label_relocations)
        _report_progress(progress_callback, "Updating saved annotations ...", 0, total_labels)
        for index, relocation in enumerate(label_relocations, start=1):
            _raise_if_canceled(cancel_callback)
            # Include the current file in rollback even if its rewrite raises
            # after the atomic replacement has already happened.
            rewritten_labels.append(relocation)
            _rewrite_relocated_label(relocation)
            _report_iteration_progress(
                progress_callback,
                "Updating saved annotations ...",
                index,
                total_labels,
            )
        _raise_if_canceled(cancel_callback)

        _report_progress(progress_callback, "Updating label workspace ...", 0, 1)
        update_project_label_manifest_identity(
            label_root,
            project_id=stable_project_id,
            project_name=new_name,
            project_key=new_key,
        )
        _report_progress(progress_callback, "Updating label workspace ...", 1, 1)
        _raise_if_canceled(cancel_callback)
    except BaseException as exc:
        _report_progress(
            progress_callback,
            "Rename interrupted. Restoring the previous project state ...",
        )
        rollback_errors: list[str] = []
        try:
            if original_manifest_bytes is not None:
                atomic_write_bytes(manifest_path, original_manifest_bytes)
        except BaseException as rollback_exc:
            rollback_errors.append(f"label workspace manifest: {rollback_exc}")
        try:
            _restore_relocated_labels(
                rewritten_labels,
                label_backups,
                progress_callback=progress_callback,
            )
        except BaseException as rollback_exc:
            rollback_errors.append(f"labels: {rollback_exc}")
        try:
            _report_progress(progress_callback, "Restoring project folder ...", 0, 1)
            if project_moved and not old_path.exists() and new_path.exists():
                shutil.move(str(new_path), str(old_path))
            if old_path.is_dir():
                atomic_write_bytes(
                    old_path / PROJECT_MACHINE_CONFIG_FILENAME,
                    original_config_bytes,
                )
            _report_progress(progress_callback, "Restoring project folder ...", 1, 1)
        except BaseException as rollback_exc:
            rollback_errors.append(f"project directory/configuration: {rollback_exc}")
        if rollback_errors:
            details = "; ".join(rollback_errors)
            raise RuntimeError(
                f"Project rename failed and rollback was incomplete ({details}). "
                f"Recovery copies are stored in {backup_dir}."
            ) from exc
        raise

    _report_progress(progress_callback, "Project rename completed.", 1, 1)
    return ProjectOperationResult(
        project_key=new_key,
        project_name=new_name,
        old_path=str(old_path),
        new_path=str(new_path),
        measurement_count=len(measurement_relocations),
        label_count=len(label_relocations),
        backup_dir=str(backup_dir) if label_relocations else None,
        project_id=stable_project_id,
    )


def archive_project(
    *,
    data_dir: str,
    label_dir: str,
    project_key: str,
) -> ProjectOperationResult:
    """Move a project and its active label files into archive folders."""

    project = _project_by_key(data_dir, project_key)
    project_config = ensure_project_machine_config(project.path)
    stable_project_id = str(project_config["project_id"])
    root = Path(str(data_dir)).expanduser().resolve(strict=False)
    label_root = Path(str(label_dir)).expanduser().resolve(strict=False)
    old_path = Path(project.path).expanduser().resolve(strict=False)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    archive_root = root / ".archived_projects"
    archived_project_path = archive_root / f"{project.display_name}__{timestamp}"
    archived_label_dir = label_root / f"project_archive_{project.key}_{timestamp}"

    measurement_relocations = _measurement_relocations(
        data_dir=root,
        old_project_path=old_path,
        new_project_path=archived_project_path,
        new_project_key=project.key,
        new_project_id=stable_project_id,
    )
    measurement_keys = {relocation.old_measurement_key for relocation in measurement_relocations}
    label_paths = []
    for path in sorted(label_root.glob("*.json"), key=lambda item: item.name.lower()):
        data = _read_json(path)
        if not is_annotation_json_data(data):
            continue
        measurement = data.get("measurement") if isinstance(data, dict) else {}
        measurement_key = str(measurement.get("measurement_key") or "")
        if measurement_key in measurement_keys or any(
            _label_set_suffix(path, key) is not None for key in measurement_keys
        ):
            label_paths.append(path)

    archive_root.mkdir(parents=True, exist_ok=True)
    archived_label_dir.mkdir(parents=True, exist_ok=True)
    shutil.move(str(old_path), str(archived_project_path))
    for label_path in label_paths:
        shutil.move(str(label_path), str(archived_label_dir / label_path.name))

    return ProjectOperationResult(
        project_key=None,
        project_name=project.display_name,
        old_path=str(old_path),
        new_path=str(archived_project_path),
        measurement_count=len(measurement_relocations),
        label_count=len(label_paths),
        backup_dir=str(archived_label_dir),
        project_id=stable_project_id,
    )
