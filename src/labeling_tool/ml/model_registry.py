# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Utilities for configured ML model paths and local model discovery."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache
import os
import pickle
import warnings
from typing import Any, Optional

from labeling_tool.ml.model_gate import (
    check_bundle_compatibility,
    is_model_trusted,
)
from labeling_tool.runtime_config import (
    get_runtime_value,
    is_developer_mode,
    set_runtime_value,
)
from labeling_tool.services.machine_identity import (
    machine_scope_lookup_keys,
    normalize_machine_scope,
    project_machine_scope,
)


ML_MODEL_PATH_CONFIG_KEY = "ml_model_path"
ML_MODEL_PATH_ENV = "LABEL_TOOL_ML_MODEL_PATH"
ML_MODEL_PATHS_BY_MACHINE_CONFIG_KEY = "ml_model_paths_by_machine"
DEFAULT_MODEL_FILENAME = "ml_model-hierarchical-2plus3.pkl"


@dataclass(frozen=True)
class ModelCandidate:
    name: str
    path: str
    created_ts: float
    created_text: str


@dataclass(frozen=True)
class ResolvedModel:
    """Explain which configured model applies to one measurement machine."""

    path: str | None
    scope: str
    machine_slug: str | None
    reason: str


def get_models_dir() -> str:
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")


def _default_model_path() -> str:
    return os.path.join(get_models_dir(), DEFAULT_MODEL_FILENAME)


def get_ml_model_path() -> str:
    raw = get_runtime_value(
        ML_MODEL_PATH_CONFIG_KEY,
        env=ML_MODEL_PATH_ENV,
        default=_default_model_path(),
    )
    configured_path = os.path.abspath(os.path.expanduser(str(raw)))
    default_path = os.path.abspath(_default_model_path())
    if configured_path == default_path:
        return configured_path
    if os.path.isfile(configured_path) and (
        is_developer_mode() or is_model_trusted(configured_path)
    ):
        return configured_path
    if os.path.isfile(default_path) and (
        is_developer_mode() or is_model_trusted(default_path)
    ):
        return default_path
    return configured_path


def set_ml_model_path(path: str | None) -> str:
    if path in (None, ""):
        set_runtime_value(ML_MODEL_PATH_CONFIG_KEY, None)
        return get_ml_model_path()
    normalized = os.path.abspath(os.path.expanduser(str(path)))
    set_runtime_value(ML_MODEL_PATH_CONFIG_KEY, normalized)
    return normalized


def get_ml_model_paths_by_machine() -> dict[str, str]:
    """Return normalized machine-to-model configuration.

    Invalid entries are ignored rather than migrated implicitly. The setter is
    the sole writer and always persists canonical absolute paths.
    """

    raw = get_runtime_value(
        ML_MODEL_PATHS_BY_MACHINE_CONFIG_KEY,
        default={},
    )
    if not isinstance(raw, dict):
        return {}
    result: dict[str, str] = {}
    for machine, path in raw.items():
        scope = normalize_machine_scope(machine)
        if scope in {"", "global", "multiple"} or path in (None, ""):
            continue
        result[scope] = os.path.abspath(os.path.expanduser(str(path)))
    return result


def set_ml_model_path_for_machine(
    machine: str,
    path: str | None,
    *,
    project_key: str | None = None,
) -> str | None:
    """Set or remove one machine-specific active model path."""

    scope = (
        project_machine_scope(project_key, machine)
        if project_key
        else normalize_machine_scope(machine)
    )
    if scope in {"", "global", "multiple"}:
        raise ValueError("A known machine name is required.")
    configured = get_ml_model_paths_by_machine()
    if path in (None, ""):
        configured.pop(scope, None)
        set_runtime_value(
            ML_MODEL_PATHS_BY_MACHINE_CONFIG_KEY,
            configured or None,
        )
        return None
    normalized = os.path.abspath(os.path.expanduser(str(path)))
    configured[scope] = normalized
    set_runtime_value(
        ML_MODEL_PATHS_BY_MACHINE_CONFIG_KEY,
        dict(sorted(configured.items())),
    )
    return normalized


@lru_cache(maxsize=16)
def _load_resolution_bundle(
    model_path: str,
    _mtime_ns: int,
    _size: int,
) -> dict[str, Any]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with open(model_path, "rb") as handle:
            bundle = pickle.load(handle)
    if not isinstance(bundle, dict):
        raise TypeError(f"Unexpected model bundle type: {type(bundle)!r}")
    return bundle


def _read_resolution_bundle(model_path: str) -> dict[str, Any]:
    stat_result = os.stat(model_path)
    return _load_resolution_bundle(
        model_path,
        int(stat_result.st_mtime_ns),
        int(stat_result.st_size),
    )


def _strict_machine_model_problem(model_path: str) -> str | None:
    if not os.path.isfile(model_path):
        return "the configured machine model file is missing"
    if not is_model_trusted(model_path):
        return "the configured machine model is not approved"
    try:
        bundle = _read_resolution_bundle(model_path)
        check_bundle_compatibility(
            bundle,
            model_path,
            allow_developer_override=False,
        )
    except Exception as exc:
        return f"the configured machine model is incompatible: {exc}"
    # A machine assignment is an explicit user decision that the activation
    # dialog already confirms, including the cross-machine case used to check
    # whether a model transfers. Silently falling back to the global model here
    # would turn that decision into a no-op, so only approval and runtime
    # compatibility remain enforced.
    return None


def _global_model_problem(model_path: str) -> str | None:
    if not model_path or not os.path.isfile(model_path):
        return "no global model file is available"
    if not is_model_trusted(model_path) and not is_developer_mode():
        return "the global model is not approved"
    try:
        bundle = _read_resolution_bundle(model_path)
        check_bundle_compatibility(bundle, model_path)
    except Exception as exc:
        return f"the global model is incompatible: {exc}"
    return None


def resolve_model_path_for_machine(
    machine: str | None,
    *,
    project_key: str | None = None,
) -> ResolvedModel:
    """Resolve an approved machine model, then the configured global fallback.

    Machine-specific entries are always held to the strict production trust
    and compatibility gate—even in Developer mode. The global fallback keeps
    the pre-P5 Developer-mode behavior for backward compatibility.
    """

    lookup_scopes = machine_scope_lookup_keys(project_key, machine)
    scope = lookup_scopes[0] if lookup_scopes else ""
    fallback_reason = ""
    if scope:
        configured_paths = get_ml_model_paths_by_machine()
        configured_path = next(
            (
                configured_paths[candidate]
                for candidate in lookup_scopes
                if candidate in configured_paths
            ),
            None,
        )
        if configured_path:
            problem = _strict_machine_model_problem(configured_path)
            if problem is None:
                return ResolvedModel(
                    path=configured_path,
                    scope="machine",
                    machine_slug=scope,
                    reason="Approved compatible machine model selected.",
                )
            fallback_reason = f"{problem}; using the global fallback"
        else:
            fallback_reason = (
                "no machine-specific model is configured; using the global fallback"
            )
    else:
        fallback_reason = "machine is unknown; using the global fallback"

    global_path = get_ml_model_path()
    global_problem = _global_model_problem(global_path)
    if global_problem is None:
        return ResolvedModel(
            path=os.path.abspath(global_path),
            scope="global",
            machine_slug=scope or None,
            reason=fallback_reason.capitalize() + ".",
        )
    return ResolvedModel(
        path=None,
        scope="none",
        machine_slug=scope or None,
        reason=f"{fallback_reason.capitalize()}, but {global_problem}.",
    )


def get_active_scopes_for_path(model_path: str) -> tuple[str, ...]:
    """Return every configured activation scope referencing ``model_path``."""

    normalized = os.path.abspath(os.path.expanduser(str(model_path)))
    scopes: list[str] = []
    if os.path.abspath(get_ml_model_path()) == normalized:
        scopes.append("global")
    scopes.extend(
        f"machine:{slug}"
        for slug, path in get_ml_model_paths_by_machine().items()
        if os.path.abspath(path) == normalized
    )
    return tuple(scopes)


def _format_datetime_from_timestamp(timestamp: float) -> str:
    try:
        return datetime.fromtimestamp(float(timestamp)).strftime("%Y-%m-%d %H:%M:%S")
    except (TypeError, ValueError, OSError, OverflowError):
        return "-"


def _parse_model_created_at(value: object) -> Optional[float]:
    if value in (None, ""):
        return None
    text = str(value).strip()
    if not text:
        return None
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S"):
        try:
            return datetime.strptime(text, fmt).timestamp()
        except ValueError:
            continue
    return None


def _read_model_created_at_quiet(model_path: str) -> tuple[Optional[float], Optional[str]]:
    # Unpickling executes arbitrary code, so only manifest-approved files
    # (or developer mode) may be opened just to read their creation date;
    # everything else falls back to the file modification time.
    if not is_model_trusted(model_path) and not is_developer_mode():
        return None, None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with open(model_path, "rb") as handle:
                bundle = pickle.load(handle)
    except Exception:
        return None, None

    if not isinstance(bundle, dict):
        return None, None

    created_at = bundle.get("created_at")
    created_ts = _parse_model_created_at(created_at)
    if created_ts is None:
        return None, None
    return created_ts, str(created_at)


def describe_model_path(model_path: str) -> ModelCandidate:
    normalized_path = os.path.abspath(os.path.expanduser(str(model_path)))
    name = os.path.basename(normalized_path) or normalized_path
    try:
        stat_result = os.stat(normalized_path)
        fallback_ts = float(stat_result.st_mtime)
    except OSError:
        fallback_ts = 0.0
    created_ts, created_text = _read_model_created_at_quiet(normalized_path)
    if created_ts is None:
        created_ts = fallback_ts
        created_text = _format_datetime_from_timestamp(created_ts) if created_ts > 0 else "-"
    return ModelCandidate(
        name=name,
        path=normalized_path,
        created_ts=float(created_ts),
        created_text=str(created_text),
    )


def list_available_model_candidates(models_dir: str | None = None) -> list[ModelCandidate]:
    """List selectable models; outside developer mode only approved ones."""

    target_dir = models_dir or get_models_dir()
    if not os.path.isdir(target_dir):
        return []

    developer_mode = is_developer_mode()
    candidates: list[ModelCandidate] = []
    for name in os.listdir(target_dir):
        if not name.lower().endswith(".pkl"):
            continue
        path = os.path.join(target_dir, name)
        if not os.path.isfile(path):
            continue
        if not developer_mode and not is_model_trusted(path, models_dir):
            continue
        candidates.append(describe_model_path(path))

    candidates.sort(key=lambda item: (item.created_ts, item.name.lower()), reverse=True)
    return candidates


__all__ = [
    "DEFAULT_MODEL_FILENAME",
    "ML_MODEL_PATH_CONFIG_KEY",
    "ML_MODEL_PATH_ENV",
    "ML_MODEL_PATHS_BY_MACHINE_CONFIG_KEY",
    "ModelCandidate",
    "ResolvedModel",
    "describe_model_path",
    "get_active_scopes_for_path",
    "get_ml_model_path",
    "get_ml_model_paths_by_machine",
    "get_models_dir",
    "list_available_model_candidates",
    "resolve_model_path_for_machine",
    "set_ml_model_path",
    "set_ml_model_path_for_machine",
]
