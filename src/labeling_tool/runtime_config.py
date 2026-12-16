# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Runtime configuration and stable identities for the labeling tool."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sys
from pathlib import Path
from pathlib import PurePosixPath
from typing import Any

from labeling_tool.atomic_io import atomic_write_json


PACKAGE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_DIR.parent.parent
APP_NAME = "LabelingTool"
LINUX_APP_NAME = "labeling-tool"
LABELER_ID_CONFIG_KEY = "labeler_id"
LABELER_ID_ENV = "LABEL_TOOL_LABELER_ID"
DEVELOPER_MODE_CONFIG_KEY = "developer_mode"
DEVELOPER_MODE_ENV = "LABEL_TOOL_DEVELOPER_MODE"
AUTO_ENTRY_EXIT_TRANSITION_CONFIG_KEY = "auto_entry_exit_transition"
AUTO_ENTRY_EXIT_TRANSITION_ENV = "LABEL_TOOL_AUTO_ENTRY_EXIT_TRANSITION"
STABILITY_AIR_CUT_TO_UNKNOWN_CUTTING_CONFIG_KEY = "stability_air_cut_to_unknown_cutting"
STABILITY_AIR_CUT_TO_UNKNOWN_CUTTING_ENV = "LABEL_TOOL_STABILITY_AIR_CUT_TO_UNKNOWN_CUTTING"
DASHBOARD_PLOT_VISIBILITY_CONFIG_KEY = "dashboard_plot_visibility"
DASHBOARD_PLOT_VISIBILITY_ENV = "LABEL_TOOL_DASHBOARD_PLOT_VISIBILITY"
DASHBOARD_SPECTROGRAM_OVERVIEW_SYNC_CONFIG_KEY = "dashboard_spectrogram_overview_sync"
DASHBOARD_SPECTROGRAM_OVERVIEW_SYNC_ENV = "LABEL_TOOL_DASHBOARD_SPECTROGRAM_OVERVIEW_SYNC"
LABEL_BOUNDARY_MODE_CONFIG_KEY = "label_boundary_mode"
LABEL_BOUNDARY_MODE_ENV = "LABEL_TOOL_LABEL_BOUNDARY_MODE"
FREE_MODE_CLICK_BOUNDARY_CONFIG_KEY = "free_mode_click_boundary"
FREE_MODE_CLICK_BOUNDARY_ENV = "LABEL_TOOL_FREE_MODE_CLICK_BOUNDARY"
FREE_MODE_SNAP_ACTION_CONFIG_KEY = "free_mode_snap_action"
FREE_MODE_SNAP_ACTION_ENV = "LABEL_TOOL_FREE_MODE_SNAP_ACTION"
SPECTROGRAM_SELECTION_OVERLAY_CONFIG_KEY = "spectrogram_selection_overlay"
SPECTROGRAM_SELECTION_OVERLAY_ENV = "LABEL_TOOL_SPECTROGRAM_SELECTION_OVERLAY"
SPECTROGRAM_COLOR_SCALE_MODE_CONFIG_KEY = "spectrogram_color_scale_mode"
SPECTROGRAM_COLOR_SCALE_MODE_ENV = "LABEL_TOOL_SPECTROGRAM_COLOR_SCALE_MODE"
SPECTROGRAM_FIXED_DB_LOW_CONFIG_KEY = "spectrogram_fixed_db_low"
SPECTROGRAM_FIXED_DB_LOW_ENV = "LABEL_TOOL_SPECTROGRAM_FIXED_DB_LOW"
SPECTROGRAM_FIXED_DB_HIGH_CONFIG_KEY = "spectrogram_fixed_db_high"
SPECTROGRAM_FIXED_DB_HIGH_ENV = "LABEL_TOOL_SPECTROGRAM_FIXED_DB_HIGH"
PLOT_LEGEND_VISIBILITY_CONFIG_KEY = "plot_legend_visibility"
REMEMBER_PLOT_LEGEND_SELECTIONS_CONFIG_KEY = "remember_plot_legend_selections"
REMEMBER_PLOT_LEGEND_SELECTIONS_ENV = "LABEL_TOOL_REMEMBER_PLOT_LEGEND_SELECTIONS"
PLOT_LEGEND_SELECTIONS_CONFIG_KEY = "plot_legend_selections"
ANALYSIS_DEFAULT_PLOTS_CONFIG_KEY = "analysis_default_plots"
ANALYSIS_DEFAULT_PLOTS_ENV = "LABEL_TOOL_ANALYSIS_DEFAULT_PLOTS"
SHOW_VALID_FILES_ONLY_CONFIG_KEY = "show_valid_files_only"
SHOW_VALID_FILES_ONLY_ENV = "LABEL_TOOL_SHOW_VALID_FILES_ONLY"
AUTO_FILL_UNKNOWN_ENGAGEMENT_ON_SAVE_CONFIG_KEY = "auto_fill_unknown_engagement_on_save"
AUTO_FILL_UNKNOWN_ENGAGEMENT_ON_SAVE_ENV = "LABEL_TOOL_AUTO_FILL_UNKNOWN_ENGAGEMENT_ON_SAVE"
SELECTION_MODE_ON_FILE_OPEN_CONFIG_KEY = "selection_mode_on_file_open"
SELECTION_MODE_ON_FILE_OPEN_ENV = "LABEL_TOOL_SELECTION_MODE_ON_FILE_OPEN"
ACTIVE_LABEL_TRACK_ON_FILE_OPEN_CONFIG_KEY = "active_label_track_on_file_open"
ACTIVE_LABEL_TRACK_ON_FILE_OPEN_ENV = "LABEL_TOOL_ACTIVE_LABEL_TRACK_ON_FILE_OPEN"
EXTENSION_SETTINGS_CONFIG_KEY = "extension_settings"
MACHINE_FRF_GUIDES_ENABLED_CONFIG_KEY = "machine_frf_guides_enabled"
MACHINE_FRF_GUIDES_ENABLED_ENV = "LABEL_TOOL_MACHINE_FRF_GUIDES_ENABLED"
METRIC_TIMELINE_BACKGROUND_LOAD_CONFIG_KEY = "metric_timeline_background_load"
METRIC_TIMELINE_BACKGROUND_LOAD_ENV = "LABEL_TOOL_METRIC_TIMELINE_BACKGROUND_LOAD"
ACTIVE_PROJECT_CONFIG_KEY = "active_project_key"
ACTIVE_PROJECT_ENV = "LABEL_TOOL_ACTIVE_PROJECT"
MACHINE_DEFAULT_SAMPLE_RATE_CONFIG_KEY = "machine_default_sample_rate_hz"
MACHINE_DEFAULT_SAMPLE_RATE_ENV = "LABEL_TOOL_MACHINE_DEFAULT_SAMPLE_RATE_HZ"
MACHINE_DEFAULT_SENSOR_FACTOR_CONFIG_KEY = "machine_default_sensor_factor"
MACHINE_DEFAULT_SENSOR_FACTOR_ENV = "LABEL_TOOL_MACHINE_DEFAULT_SENSOR_FACTOR"
DEFAULT_ANALYSIS_DEFAULT_PLOTS = ("overlay_x", "orbit_com", "fft_xyz_stacked")
DASHBOARD_PLOT_KEYS = ("spectrogram", "fft", "orbit")
SPECTROGRAM_COLOR_SCALE_MODES = ("auto", "fixed_db")
DEFAULT_SPECTROGRAM_FIXED_DB_LEVELS = (-100.0, 0.0)
DEFAULT_MACHINE_SENSOR_FACTOR = 1.0
DATASET_DIRNAME = "measurement_data"
DATASET_MARKER_FILENAME = ".label_tool_dataset.json"
DATASET_LAYOUT = "project_machine"
DATASET_VERSION = 1
LEGACY_LABEL_CSV_PREFIXES = (
    "label_",
    "hand_made",
    "matlab_app",
    "fft_minus",
    "acc_threshold",
    "labeled",
)
IGNORED_MEASUREMENT_CSV_NAMES = {
    "metadata.csv",
}
RESERVED_MACHINE_FOLDER_NAMES = {
    "raw_data",
}


def _is_packaged_runtime() -> bool:
    return bool(getattr(sys, "frozen", False))


def is_packaged_runtime() -> bool:
    return _is_packaged_runtime()


def _windows_roaming_appdata_dir() -> Path:
    raw = os.getenv("APPDATA")
    if raw:
        return Path(raw).expanduser()
    return Path.home() / "AppData" / "Roaming"


def _windows_local_appdata_dir() -> Path:
    raw = os.getenv("LOCALAPPDATA")
    if raw:
        return Path(raw).expanduser()
    return Path.home() / "AppData" / "Local"


def _macos_app_support_dir() -> Path:
    return Path.home() / "Library" / "Application Support"


def _xdg_config_dir() -> Path:
    raw = os.getenv("XDG_CONFIG_HOME")
    if raw:
        return Path(raw).expanduser()
    return Path.home() / ".config"


def _xdg_data_dir() -> Path:
    raw = os.getenv("XDG_DATA_HOME")
    if raw:
        return Path(raw).expanduser()
    return Path.home() / ".local" / "share"


def _xdg_state_dir() -> Path:
    raw = os.getenv("XDG_STATE_HOME")
    if raw:
        return Path(raw).expanduser()
    return Path.home() / ".local" / "state"


def get_user_config_root() -> Path:
    """Return the per-user directory for settings that should survive updates."""

    if sys.platform == "darwin":
        return _macos_app_support_dir() / APP_NAME
    if os.name == "nt":
        return _windows_roaming_appdata_dir() / APP_NAME
    return _xdg_config_dir() / LINUX_APP_NAME


def get_user_data_root() -> Path:
    """Return the per-user directory for generated application data."""

    if sys.platform == "darwin":
        return _macos_app_support_dir() / APP_NAME
    if os.name == "nt":
        return _windows_local_appdata_dir() / APP_NAME
    return _xdg_data_dir() / LINUX_APP_NAME


def get_user_log_root() -> Path:
    """Return the per-user directory for application logs."""

    if sys.platform == "darwin":
        return Path.home() / "Library" / "Logs" / APP_NAME
    if os.name == "nt":
        return get_user_data_root() / "logs"
    return _xdg_state_dir() / LINUX_APP_NAME / "logs"


def get_default_log_dir() -> str:
    explicit = get_runtime_value("log_dir", env="LABEL_TOOL_LOG_DIR")
    if explicit:
        return str(Path(str(explicit)).expanduser().resolve(strict=False))
    return str(get_user_log_root().resolve(strict=False))


def set_default_log_dir(value: str | os.PathLike | None) -> str:
    if value in (None, ""):
        set_runtime_value("log_dir", None)
        return get_default_log_dir()
    normalized = str(Path(str(value)).expanduser().resolve(strict=False))
    set_runtime_value("log_dir", normalized)
    return normalized


def get_user_config_override_dir() -> Path:
    return get_user_config_root() / "config"


def get_user_config_override_path(filename: str) -> str:
    return str((get_user_config_override_dir() / filename).resolve(strict=False))


def _build_runtime_config_path() -> Path:
    explicit = os.getenv("LABEL_TOOL_RUNTIME_CONFIG")
    if explicit:
        return Path(str(explicit)).expanduser()
    return (get_user_config_root() / "runtime_settings.json").resolve(strict=False)


RUNTIME_CONFIG_PATH = _build_runtime_config_path()


_RUNTIME_CONFIG_LOAD_WARNINGS: list[str] = []


def get_runtime_config_load_warnings() -> list[str]:
    """Return warnings about an unreadable runtime settings file (this session)."""

    return list(_RUNTIME_CONFIG_LOAD_WARNINGS)


def _load_runtime_config() -> dict[str, Any]:
    if not RUNTIME_CONFIG_PATH.exists():
        return {}
    try:
        with RUNTIME_CONFIG_PATH.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError) as exc:
        # Never reset user settings silently: surface the problem at startup
        # (the UI shows these warnings) and continue with defaults.
        _RUNTIME_CONFIG_LOAD_WARNINGS.append(
            f"Runtime settings file is unreadable; using defaults for this "
            f"session. Saving a setting will overwrite it.\n"
            f"File: {RUNTIME_CONFIG_PATH}\nError: {exc}"
        )
        return {}
    return data if isinstance(data, dict) else {}


_RUNTIME_CONFIG = _load_runtime_config()


def _coerce_int(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return int(default)


def _coerce_float(value: Any, default: float) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return float(default)
    if not math.isfinite(parsed):
        return float(default)
    return float(parsed)


def _normalize_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value or "").strip().lower()
    return text in {"1", "true", "yes", "on", "ja"}


def get_runtime_value(
    key: str,
    *,
    env: str | None = None,
    default: Any = None,
) -> Any:
    """Read a runtime setting, with environment variables taking precedence."""

    if env:
        env_value = os.getenv(env)
        if env_value not in (None, ""):
            return env_value
    value = _RUNTIME_CONFIG.get(key)
    if value not in (None, ""):
        return value
    return default


def set_runtime_value(key: str, value: Any) -> None:
    """Persist a runtime setting in the user config JSON file."""

    if not str(key or "").strip():
        raise ValueError("Runtime config key must not be empty.")

    if value in (None, ""):
        _RUNTIME_CONFIG.pop(key, None)
    else:
        _RUNTIME_CONFIG[key] = value

    atomic_write_json(RUNTIME_CONFIG_PATH, _RUNTIME_CONFIG, sort_keys=True)


def normalize_project_key(value: Any) -> str | None:
    """Normalize a project folder or display name into a stable project key."""

    normalized = _slugify(str(value or "").strip(), fallback="")
    return normalized or None


def get_active_project_key() -> str | None:
    """Return the project key selected in the current user profile."""

    raw = get_runtime_value(ACTIVE_PROJECT_CONFIG_KEY, env=ACTIVE_PROJECT_ENV, default=None)
    return normalize_project_key(raw)


def set_active_project_key(value: Any) -> str | None:
    """Persist the active project key and return the normalized value."""

    normalized = normalize_project_key(value)
    set_runtime_value(ACTIVE_PROJECT_CONFIG_KEY, normalized)
    return normalized


def get_machine_default_sample_rate_hz() -> float | None:
    """Return the user's sampling-rate default if one was configured."""
    value = _coerce_float(
        get_runtime_value(
            MACHINE_DEFAULT_SAMPLE_RATE_CONFIG_KEY,
            env=MACHINE_DEFAULT_SAMPLE_RATE_ENV,
        ),
        0.0,
    )
    return value if value > 0 else None


def set_machine_default_sample_rate_hz(value: Any) -> float | None:
    rate = _coerce_float(value, 0.0)
    normalized = rate if rate > 0 else None
    set_runtime_value(MACHINE_DEFAULT_SAMPLE_RATE_CONFIG_KEY, normalized)
    return normalized


def get_machine_default_sensor_factor() -> float:
    return _coerce_float(
        get_runtime_value(
            MACHINE_DEFAULT_SENSOR_FACTOR_CONFIG_KEY,
            env=MACHINE_DEFAULT_SENSOR_FACTOR_ENV,
            default=DEFAULT_MACHINE_SENSOR_FACTOR,
        ),
        DEFAULT_MACHINE_SENSOR_FACTOR,
    )


def set_machine_default_sensor_factor(value: Any) -> float:
    normalized = max(1e-9, _coerce_float(value, DEFAULT_MACHINE_SENSOR_FACTOR))
    set_runtime_value(MACHINE_DEFAULT_SENSOR_FACTOR_CONFIG_KEY, float(normalized))
    return float(normalized)


def get_machine_metadata_defaults() -> dict[str, float | None]:
    return {
        "sample_rate": get_machine_default_sample_rate_hz(),
        "sensor_factor": get_machine_default_sensor_factor(),
        "rpm": None,
    }


def normalize_labeler_id(value: Any) -> str | None:
    """Normalize a free-text labeler ID into a stable label-set fragment."""

    normalized = _slugify(str(value or "").strip(), fallback="")
    return normalized or None


def get_default_labeler_id() -> str | None:
    """Return the active labeler ID used for default label-set keys."""

    raw = get_runtime_value(LABELER_ID_CONFIG_KEY, env=LABELER_ID_ENV, default=None)
    return normalize_labeler_id(raw)


def set_default_labeler_id(value: Any) -> str:
    """Persist the default labeler ID and return its normalized value."""

    normalized = normalize_labeler_id(value)
    if normalized is None:
        raise ValueError("Labeler ID must not be empty.")
    set_runtime_value(LABELER_ID_CONFIG_KEY, normalized)
    return normalized


def is_developer_mode() -> bool:
    return _normalize_bool(
        get_runtime_value(
            DEVELOPER_MODE_CONFIG_KEY,
            env=DEVELOPER_MODE_ENV,
            default=False,
        )
    )


def set_developer_mode(enabled: Any) -> bool:
    normalized = bool(_normalize_bool(enabled))
    set_runtime_value(DEVELOPER_MODE_CONFIG_KEY, normalized)
    return normalized


def is_auto_entry_exit_transition_enabled() -> bool:
    """Return whether entry/exit engagement should imply stability transition."""

    return _normalize_bool(
        get_runtime_value(
            AUTO_ENTRY_EXIT_TRANSITION_CONFIG_KEY,
            env=AUTO_ENTRY_EXIT_TRANSITION_ENV,
            default=False,
        )
    )


def set_auto_entry_exit_transition_enabled(enabled: Any) -> bool:
    normalized = bool(_normalize_bool(enabled))
    set_runtime_value(AUTO_ENTRY_EXIT_TRANSITION_CONFIG_KEY, normalized)
    return normalized


def is_stability_air_cut_to_unknown_cutting_enabled() -> bool:
    """Return whether stability labels may convert Air Cut to Unknown Cutting."""

    return _normalize_bool(
        get_runtime_value(
            STABILITY_AIR_CUT_TO_UNKNOWN_CUTTING_CONFIG_KEY,
            env=STABILITY_AIR_CUT_TO_UNKNOWN_CUTTING_ENV,
            default=False,
        )
    )


def set_stability_air_cut_to_unknown_cutting_enabled(enabled: Any) -> bool:
    normalized = bool(_normalize_bool(enabled))
    set_runtime_value(STABILITY_AIR_CUT_TO_UNKNOWN_CUTTING_CONFIG_KEY, normalized)
    return normalized


def normalize_dashboard_plot_visibility(value: Any) -> dict[str, bool]:
    defaults = dict.fromkeys(DASHBOARD_PLOT_KEYS, True)
    if isinstance(value, str):
        text = value.strip()
        if text:
            try:
                value = json.loads(text)
            except ValueError:
                enabled = {part.strip().lower() for part in text.split(",") if part.strip()}
                return {key: key in enabled for key in DASHBOARD_PLOT_KEYS}
        else:
            value = {}
    if isinstance(value, dict):
        normalized = dict(defaults)
        for key in DASHBOARD_PLOT_KEYS:
            if key in value:
                normalized[key] = bool(_normalize_bool(value[key]))
        return normalized
    if isinstance(value, (list, tuple, set)):
        enabled = {str(item).strip().lower() for item in value}
        return {key: key in enabled for key in DASHBOARD_PLOT_KEYS}
    return defaults


def get_dashboard_plot_visibility() -> dict[str, bool]:
    raw_value = get_runtime_value(
        DASHBOARD_PLOT_VISIBILITY_CONFIG_KEY,
        env=DASHBOARD_PLOT_VISIBILITY_ENV,
        default=None,
    )
    return normalize_dashboard_plot_visibility(raw_value)


def set_dashboard_plot_visibility(visibility: Any) -> dict[str, bool]:
    normalized = normalize_dashboard_plot_visibility(visibility)
    set_runtime_value(DASHBOARD_PLOT_VISIBILITY_CONFIG_KEY, normalized)
    return normalized


def is_dashboard_plot_visible(plot_key: Any) -> bool:
    key = str(plot_key or "").strip().lower()
    return bool(get_dashboard_plot_visibility().get(key, False))


def is_dashboard_spectrogram_overview_sync_enabled() -> bool:
    """Return whether single-detail spectrograms follow the acceleration overview viewport."""

    return _normalize_bool(
        get_runtime_value(
            DASHBOARD_SPECTROGRAM_OVERVIEW_SYNC_CONFIG_KEY,
            env=DASHBOARD_SPECTROGRAM_OVERVIEW_SYNC_ENV,
            default=True,
        )
    )


def set_dashboard_spectrogram_overview_sync_enabled(enabled: Any) -> bool:
    normalized = bool(_normalize_bool(enabled))
    set_runtime_value(DASHBOARD_SPECTROGRAM_OVERVIEW_SYNC_CONFIG_KEY, normalized)
    return normalized


def normalize_label_boundary_mode(value: Any) -> str:
    text = str(value or "").strip().lower()
    if text in {"labels_confidence", "labels_auto_confidence", "auto_confidence", "auto"}:
        return "labels_confidence"
    if text in {"labels_manual_confidence", "manual_confidence", "manual"}:
        return "labels_manual_confidence"
    return "labels"


def get_label_boundary_mode() -> str:
    return normalize_label_boundary_mode(
        get_runtime_value(
            LABEL_BOUNDARY_MODE_CONFIG_KEY,
            env=LABEL_BOUNDARY_MODE_ENV,
            default="labels",
        )
    )


def set_label_boundary_mode(mode: Any) -> str:
    normalized = normalize_label_boundary_mode(mode)
    set_runtime_value(LABEL_BOUNDARY_MODE_CONFIG_KEY, normalized)
    return normalized


def is_free_mode_click_boundary_enabled() -> bool:
    """Return whether free-mode clicks create a boundary before an interval."""

    return _normalize_bool(
        get_runtime_value(
            FREE_MODE_CLICK_BOUNDARY_CONFIG_KEY,
            env=FREE_MODE_CLICK_BOUNDARY_ENV,
            default=True,
        )
    )


def set_free_mode_click_boundary_enabled(enabled: Any) -> bool:
    normalized = bool(_normalize_bool(enabled))
    set_runtime_value(FREE_MODE_CLICK_BOUNDARY_CONFIG_KEY, normalized)
    return normalized


def normalize_free_mode_snap_action(value: Any) -> str:
    normalized = str(value or "").strip().lower().replace("-", "_").replace(" ", "_")
    if normalized in {"select_label_section", "label_section", "section"}:
        return "select_label_section"
    return "nearest_boundary"


def get_free_mode_snap_action() -> str:
    return normalize_free_mode_snap_action(
        get_runtime_value(
            FREE_MODE_SNAP_ACTION_CONFIG_KEY,
            env=FREE_MODE_SNAP_ACTION_ENV,
            default="nearest_boundary",
        )
    )


def set_free_mode_snap_action(value: Any) -> str:
    normalized = normalize_free_mode_snap_action(value)
    set_runtime_value(FREE_MODE_SNAP_ACTION_CONFIG_KEY, normalized)
    return normalized


def is_spectrogram_selection_overlay_enabled() -> bool:
    """Return whether the current selection is drawn in spectrogram plots."""

    return _normalize_bool(
        get_runtime_value(
            SPECTROGRAM_SELECTION_OVERLAY_CONFIG_KEY,
            env=SPECTROGRAM_SELECTION_OVERLAY_ENV,
            default=True,
        )
    )


def set_spectrogram_selection_overlay_enabled(enabled: Any) -> bool:
    normalized = bool(_normalize_bool(enabled))
    set_runtime_value(SPECTROGRAM_SELECTION_OVERLAY_CONFIG_KEY, normalized)
    return normalized


def normalize_spectrogram_color_scale_mode(value: Any) -> str:
    text = str(value or "").strip().lower().replace("-", "_")
    if text in {"fixed", "fixed_db", "fixeddb", "db"}:
        return "fixed_db"
    return "auto"


def get_spectrogram_color_scale_mode() -> str:
    return normalize_spectrogram_color_scale_mode(
        get_runtime_value(
            SPECTROGRAM_COLOR_SCALE_MODE_CONFIG_KEY,
            env=SPECTROGRAM_COLOR_SCALE_MODE_ENV,
            default="auto",
        )
    )


def set_spectrogram_color_scale_mode(mode: Any) -> str:
    normalized = normalize_spectrogram_color_scale_mode(mode)
    set_runtime_value(SPECTROGRAM_COLOR_SCALE_MODE_CONFIG_KEY, normalized)
    return normalized


def get_spectrogram_fixed_db_levels() -> tuple[float, float]:
    default_low, default_high = DEFAULT_SPECTROGRAM_FIXED_DB_LEVELS
    low = _coerce_float(
        get_runtime_value(
            SPECTROGRAM_FIXED_DB_LOW_CONFIG_KEY,
            env=SPECTROGRAM_FIXED_DB_LOW_ENV,
            default=default_low,
        ),
        default_low,
    )
    high = _coerce_float(
        get_runtime_value(
            SPECTROGRAM_FIXED_DB_HIGH_CONFIG_KEY,
            env=SPECTROGRAM_FIXED_DB_HIGH_ENV,
            default=default_high,
        ),
        default_high,
    )
    if high <= low:
        return float(default_low), float(default_high)
    return float(low), float(high)


def set_spectrogram_fixed_db_levels(low: Any, high: Any) -> tuple[float, float]:
    default_low, default_high = DEFAULT_SPECTROGRAM_FIXED_DB_LEVELS
    low_value = _coerce_float(low, default_low)
    high_value = _coerce_float(high, default_high)
    if high_value <= low_value:
        low_value, high_value = default_low, default_high
    set_runtime_value(SPECTROGRAM_FIXED_DB_LOW_CONFIG_KEY, float(low_value))
    set_runtime_value(SPECTROGRAM_FIXED_DB_HIGH_CONFIG_KEY, float(high_value))
    return float(low_value), float(high_value)


def normalize_plot_legend_visibility(value: Any) -> dict[str, bool]:
    """Normalize the persisted per-plot overlay legend visibility map."""

    if isinstance(value, dict):
        return {
            str(key): bool(_normalize_bool(raw_value))
            for key, raw_value in value.items()
            if str(key or "").strip()
        }
    return {}


def get_plot_legend_visibility(plot_key: Any, *, default: bool = True) -> bool:
    """Return whether a plot's overlay legend should be visible by default."""

    key = str(plot_key or "").strip()
    if not key:
        return bool(default)
    visibility = normalize_plot_legend_visibility(
        get_runtime_value(PLOT_LEGEND_VISIBILITY_CONFIG_KEY, default={})
    )
    return bool(visibility.get(key, bool(default)))


def set_plot_legend_visibility(plot_key: Any, enabled: Any) -> bool:
    """Persist whether a plot's overlay legend is shown."""

    key = str(plot_key or "").strip()
    if not key:
        return bool(_normalize_bool(enabled))
    visibility = normalize_plot_legend_visibility(
        get_runtime_value(PLOT_LEGEND_VISIBILITY_CONFIG_KEY, default={})
    )
    normalized = bool(_normalize_bool(enabled))
    visibility[key] = normalized
    set_runtime_value(PLOT_LEGEND_VISIBILITY_CONFIG_KEY, visibility)
    return normalized


def is_plot_legend_selection_persistence_enabled() -> bool:
    """Return whether per-plot legend entry selections survive restarts."""

    return _normalize_bool(
        get_runtime_value(
            REMEMBER_PLOT_LEGEND_SELECTIONS_CONFIG_KEY,
            env=REMEMBER_PLOT_LEGEND_SELECTIONS_ENV,
            default=False,
        )
    )


def set_plot_legend_selection_persistence_enabled(enabled: Any) -> bool:
    normalized = bool(_normalize_bool(enabled))
    set_runtime_value(REMEMBER_PLOT_LEGEND_SELECTIONS_CONFIG_KEY, normalized)
    return normalized


def normalize_plot_legend_selections(value: Any) -> dict[str, dict[str, bool]]:
    """Normalize saved checkbox states grouped by stable plot and entry keys."""

    if not isinstance(value, dict):
        return {}
    normalized: dict[str, dict[str, bool]] = {}
    for raw_plot_key, raw_selections in value.items():
        plot_key = str(raw_plot_key or "").strip()
        if not plot_key or not isinstance(raw_selections, dict):
            continue
        selections = {
            str(raw_state_key).strip(): bool(_normalize_bool(raw_enabled))
            for raw_state_key, raw_enabled in raw_selections.items()
            if str(raw_state_key or "").strip()
        }
        if selections:
            normalized[plot_key] = selections
    return normalized


def get_plot_legend_selections(plot_key: Any) -> dict[str, bool]:
    key = str(plot_key or "").strip()
    if not key:
        return {}
    all_selections = normalize_plot_legend_selections(
        get_runtime_value(PLOT_LEGEND_SELECTIONS_CONFIG_KEY, default={})
    )
    return dict(all_selections.get(key, {}))


def set_plot_legend_selections(plot_key: Any, selections: Any) -> dict[str, bool]:
    """Merge and persist checkbox states for one plot in a single write."""

    key = str(plot_key or "").strip()
    if not key or not isinstance(selections, dict):
        return {}
    normalized_updates = {
        str(raw_state_key).strip(): bool(_normalize_bool(raw_enabled))
        for raw_state_key, raw_enabled in selections.items()
        if str(raw_state_key or "").strip()
    }
    all_selections = normalize_plot_legend_selections(
        get_runtime_value(PLOT_LEGEND_SELECTIONS_CONFIG_KEY, default={})
    )
    current = dict(all_selections.get(key, {}))
    current.update(normalized_updates)
    if current != all_selections.get(key, {}):
        all_selections[key] = current
        set_runtime_value(PLOT_LEGEND_SELECTIONS_CONFIG_KEY, all_selections)
    return current


def set_plot_legend_selection(plot_key: Any, state_key: Any, enabled: Any) -> bool:
    key = str(state_key or "").strip()
    normalized = bool(_normalize_bool(enabled))
    if key:
        set_plot_legend_selections(plot_key, {key: normalized})
    return normalized


def reset_plot_legend_selections() -> None:
    """Remove all saved legend checkbox states while keeping the preference."""

    set_runtime_value(PLOT_LEGEND_SELECTIONS_CONFIG_KEY, None)


def is_show_valid_files_only_enabled() -> bool:
    """Return whether the Files page should hide files marked too short."""

    return _normalize_bool(
        get_runtime_value(
            SHOW_VALID_FILES_ONLY_CONFIG_KEY,
            env=SHOW_VALID_FILES_ONLY_ENV,
            default=False,
        )
    )


def set_show_valid_files_only_enabled(enabled: Any) -> bool:
    normalized = bool(_normalize_bool(enabled))
    set_runtime_value(SHOW_VALID_FILES_ONLY_CONFIG_KEY, normalized)
    return normalized


def is_auto_fill_unknown_engagement_on_save_enabled() -> bool:
    """Return whether unknown engagement samples should be resolved before saving."""

    return _normalize_bool(
        get_runtime_value(
            AUTO_FILL_UNKNOWN_ENGAGEMENT_ON_SAVE_CONFIG_KEY,
            env=AUTO_FILL_UNKNOWN_ENGAGEMENT_ON_SAVE_ENV,
            default=False,
        )
    )


def set_auto_fill_unknown_engagement_on_save_enabled(enabled: Any) -> bool:
    normalized = bool(_normalize_bool(enabled))
    set_runtime_value(AUTO_FILL_UNKNOWN_ENGAGEMENT_ON_SAVE_CONFIG_KEY, normalized)
    return normalized


def normalize_selection_mode_on_file_open(value: Any) -> str:
    normalized = str(value or "").strip().lower()
    if normalized in {"batch", "free", "keep"}:
        return normalized
    return "batch"


def get_selection_mode_on_file_open() -> str:
    return normalize_selection_mode_on_file_open(
        get_runtime_value(
            SELECTION_MODE_ON_FILE_OPEN_CONFIG_KEY,
            env=SELECTION_MODE_ON_FILE_OPEN_ENV,
            default="batch",
        )
    )


def set_selection_mode_on_file_open(mode: Any) -> str:
    normalized = normalize_selection_mode_on_file_open(mode)
    set_runtime_value(SELECTION_MODE_ON_FILE_OPEN_CONFIG_KEY, normalized)
    return normalized


def normalize_active_label_track_on_file_open(value: Any) -> str:
    normalized = str(value or "").strip().lower()
    if normalized in {"stability", "engagement", "keep"}:
        return normalized
    return "stability"


def get_active_label_track_on_file_open() -> str:
    return normalize_active_label_track_on_file_open(
        get_runtime_value(
            ACTIVE_LABEL_TRACK_ON_FILE_OPEN_CONFIG_KEY,
            env=ACTIVE_LABEL_TRACK_ON_FILE_OPEN_ENV,
            default="stability",
        )
    )


def set_active_label_track_on_file_open(track: Any) -> str:
    normalized = normalize_active_label_track_on_file_open(track)
    set_runtime_value(ACTIVE_LABEL_TRACK_ON_FILE_OPEN_CONFIG_KEY, normalized)
    return normalized


def get_extension_setting(
    extension_id: str,
    setting_key: str,
    *,
    default: Any = None,
) -> Any:
    """Return one namespaced optional-extension setting.

    Extension identifiers and their values are intentionally opaque to the
    public application. Removing an extension therefore removes its behavior
    without leaving an import or a hard-coded configuration branch behind.
    """

    settings = get_runtime_value(EXTENSION_SETTINGS_CONFIG_KEY, default={})
    if not isinstance(settings, dict):
        return default
    extension_values = settings.get(str(extension_id or "").strip().lower())
    if not isinstance(extension_values, dict):
        return default
    return extension_values.get(str(setting_key or "").strip().lower(), default)


def set_extension_setting(
    extension_id: str,
    setting_key: str,
    value: Any,
) -> Any:
    """Persist one setting below an extension-owned namespace."""

    normalized_extension = str(extension_id or "").strip().lower()
    normalized_key = str(setting_key or "").strip().lower()
    if not normalized_extension or not normalized_key:
        raise ValueError("Extension id and setting key must not be empty.")
    current = get_runtime_value(EXTENSION_SETTINGS_CONFIG_KEY, default={})
    settings = dict(current) if isinstance(current, dict) else {}
    extension_values = settings.get(normalized_extension)
    extension_values = (
        dict(extension_values) if isinstance(extension_values, dict) else {}
    )
    extension_values[normalized_key] = value
    settings[normalized_extension] = extension_values
    set_runtime_value(EXTENSION_SETTINGS_CONFIG_KEY, settings)
    return value


def is_machine_frf_guides_enabled() -> bool:
    """Return whether machine FRF guides should be loaded and drawn in plots."""

    return _normalize_bool(
        get_runtime_value(
            MACHINE_FRF_GUIDES_ENABLED_CONFIG_KEY,
            env=MACHINE_FRF_GUIDES_ENABLED_ENV,
            default=True,
        )
    )


def set_machine_frf_guides_enabled(enabled: Any) -> bool:
    """Persist whether machine FRF guides may be loaded for plot overlays."""

    normalized = bool(_normalize_bool(enabled))
    set_runtime_value(MACHINE_FRF_GUIDES_ENABLED_CONFIG_KEY, normalized)
    return normalized


def is_metric_timeline_background_load_enabled() -> bool:
    """Return whether metric traces should compute as soon as a file is loaded."""

    return _normalize_bool(
        get_runtime_value(
            METRIC_TIMELINE_BACKGROUND_LOAD_CONFIG_KEY,
            env=METRIC_TIMELINE_BACKGROUND_LOAD_ENV,
            default=False,
        )
    )


def set_metric_timeline_background_load_enabled(enabled: Any) -> bool:
    """Persist whether metric timeline traces preload in the background."""

    normalized = bool(_normalize_bool(enabled))
    set_runtime_value(METRIC_TIMELINE_BACKGROUND_LOAD_CONFIG_KEY, normalized)
    return normalized


def normalize_analysis_default_plots(value: Any) -> tuple[str, str, str]:
    """Normalize the three startup plot keys used by the Analysis page."""

    if value in (None, ""):
        parts = list(DEFAULT_ANALYSIS_DEFAULT_PLOTS)
    elif isinstance(value, str):
        parts = [part.strip() for part in value.split(",")]
    elif isinstance(value, (list, tuple)):
        parts = [str(part or "").strip() for part in value]
    else:
        parts = list(DEFAULT_ANALYSIS_DEFAULT_PLOTS)
    parts = [part for part in parts if part]
    while len(parts) < 3:
        parts.append("none")
    return tuple(parts[:3])


def get_analysis_default_plots() -> tuple[str, str, str]:
    return normalize_analysis_default_plots(
        get_runtime_value(
            ANALYSIS_DEFAULT_PLOTS_CONFIG_KEY,
            env=ANALYSIS_DEFAULT_PLOTS_ENV,
            default=list(DEFAULT_ANALYSIS_DEFAULT_PLOTS),
        )
    )


def set_analysis_default_plots(keys: Any) -> tuple[str, str, str]:
    normalized = normalize_analysis_default_plots(keys)
    set_runtime_value(ANALYSIS_DEFAULT_PLOTS_CONFIG_KEY, list(normalized))
    return normalized


def get_min_valid_batches() -> int:
    value = get_runtime_value(
        "min_valid_batches",
        env="LABEL_TOOL_MIN_VALID_BATCHES",
        default=2,
    )
    return max(1, _coerce_int(value, 2))


def get_dataset_dirname() -> str:
    return DATASET_DIRNAME


def get_recommended_data_dir() -> str:
    """Suggest a user-visible root for measurement projects."""

    try:
        standard_paths = _standard_paths()
        documents = standard_paths.writableLocation(
            standard_paths.StandardLocation.DocumentsLocation
        )
    except (ImportError, OSError):
        documents = ""
    documents_dir = Path(documents) if documents else Path.home() / "Documents"
    return str((documents_dir / APP_NAME / DATASET_DIRNAME).resolve(strict=False))


def _iter_supported_measurement_paths(root_dir: Path):
    for path in root_dir.rglob("*.mat"):
        if is_project_machine_measurement_path(path, data_dir=str(root_dir)):
            yield path
    for path in root_dir.rglob("*.csv"):
        name = path.name.lower()
        if name in IGNORED_MEASUREMENT_CSV_NAMES:
            continue
        if any(name.startswith(prefix) for prefix in LEGACY_LABEL_CSV_PREFIXES):
            continue
        if not is_project_machine_measurement_path(path, data_dir=str(root_dir)):
            continue
        yield path


def has_plausible_dataset_structure(data_dir: str) -> bool:
    root_dir = Path(str(data_dir)).expanduser().resolve(strict=False)
    if not root_dir.is_dir():
        return False
    for path in _iter_supported_measurement_paths(root_dir):
        if not path.is_file():
            continue
        try:
            relative_parts = path.resolve(strict=False).relative_to(root_dir).parts
        except (OSError, ValueError):
            continue
        if len(relative_parts) >= 3:
            return True
    return False


def get_dataset_root_validation_error(data_dir: str, *, allow_create: bool = False) -> str | None:
    """Return a user-facing validation error for a measurement data root."""

    root_dir = Path(str(data_dir)).expanduser().resolve(strict=False)
    if not root_dir.is_dir():
        return f"The selected measurement data root does not exist:\n{root_dir}"

    manifest = load_dataset_manifest(str(root_dir))
    if isinstance(manifest, dict):
        layout = str(manifest.get("layout") or "").strip()
        if layout != DATASET_LAYOUT:
            return (
                "The existing marker file describes an unsupported dataset layout.\n\n"
                f"Expected: {DATASET_LAYOUT}\n"
                f"Found: {layout}\n"
                f"Folder: {root_dir}"
            )
        try:
            version = int(manifest.get("version"))
        except (TypeError, ValueError):
            version = None
        if version != DATASET_VERSION:
            return (
                "The existing marker file describes an unsupported dataset version.\n\n"
                f"Expected: {DATASET_VERSION}\n"
                f"Found: {manifest.get('version')}\n"
                f"Folder: {root_dir}"
            )
        return None

    if has_plausible_dataset_structure(str(root_dir)):
        return None

    if allow_create and not any(root_dir.iterdir()):
        return None

    return (
        "The selected folder is not a valid measurement data root.\n\n"
        "Expected either a marker file '.label_tool_dataset.json' "
        "or a project structure like '<root>/<project>/<machine>/<file>'.\n\n"
        f"Selected: {root_dir}"
    )


def get_configured_data_dir() -> str | None:
    explicit = get_runtime_value("data_dir", env="LABEL_TOOL_DATA_DIR", default=None)
    if explicit in (None, ""):
        return None
    return str(Path(str(explicit)).expanduser().resolve(strict=False))


def get_dataset_marker_path(data_dir: str) -> Path:
    return (Path(str(data_dir)).expanduser() / DATASET_MARKER_FILENAME).resolve(strict=False)


def load_dataset_manifest(data_dir: str) -> dict[str, Any] | None:
    marker_path = get_dataset_marker_path(data_dir)
    if not marker_path.exists():
        return None
    try:
        with marker_path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError):
        # An unreadable marker is reported by the dataset validation flow,
        # which treats ``None`` as "marker missing or invalid".
        return None
    return data if isinstance(data, dict) else None


def ensure_dataset_manifest(data_dir: str) -> str | None:
    """Create the dataset marker file for an existing root if it is missing."""

    dataset_root = Path(str(data_dir)).expanduser().resolve(strict=False)
    if not dataset_root.is_dir():
        return None
    marker_path = get_dataset_marker_path(str(dataset_root))
    if marker_path.exists():
        return str(marker_path)

    manifest = {
        "dataset_id": f"{_slugify(dataset_root.name, fallback=DATASET_DIRNAME)}_v{DATASET_VERSION}",
        "layout": DATASET_LAYOUT,
        "version": int(DATASET_VERSION),
    }
    try:
        atomic_write_json(marker_path, manifest, sort_keys=True)
    except OSError:
        return None
    return str(marker_path)


def _candidate_data_dirs() -> list[Path]:
    candidates = []

    configured = get_configured_data_dir()
    if configured:
        candidates.append(Path(configured))

    candidates.append(Path(get_recommended_data_dir()))
    # Keep discovering datasets created under the previous default.
    candidates.append(get_user_data_root() / DATASET_DIRNAME)

    deduped = []
    seen = set()
    for path in candidates:
        resolved = path.resolve(strict=False)
        key = str(resolved)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(resolved)
    return deduped


def find_existing_data_dir() -> str | None:
    """Find a valid measurement root among the user's known locations."""

    for candidate in _candidate_data_dirs():
        try:
            error = get_dataset_root_validation_error(str(candidate))
        except OSError:
            # A system folder or an external drive may be inaccessible.
            continue
        if error is None:
            return str(candidate)
    return None


def get_default_data_dir() -> str:
    return find_existing_data_dir() or get_recommended_data_dir()


def get_default_frf_json_path() -> str:
    explicit = get_runtime_value("frf_json_path", env="LABEL_TOOL_FRF_JSON_PATH")
    if explicit:
        return str(Path(str(explicit)).expanduser())

    return str((get_user_config_override_dir() / "chatter_frequencies.json").resolve(strict=False))


def get_default_label_export_dir() -> str:
    """Return the active project's resolved annotation directory.

    ``label_export_dir`` remains as a compatibility setting for non-project
    call sites. The main window updates it whenever the active project changes.
    User-facing configuration should use :func:`get_label_workspace_dir`.
    """

    explicit = get_runtime_value("label_export_dir", env="LABEL_TOOL_EXPORT_DIR")
    if explicit:
        return str(Path(str(explicit)).expanduser())
    return str((get_user_data_root() / "exported_labels").resolve(strict=False))


def set_default_label_export_dir(value: str | os.PathLike | None) -> str:
    """Persist the active project's resolved annotation directory."""

    if value in (None, ""):
        set_runtime_value("label_export_dir", None)
        return get_default_label_export_dir()
    normalized = str(Path(str(value)).expanduser().resolve(strict=False))
    set_runtime_value("label_export_dir", normalized)
    return normalized


def get_label_workspace_dir() -> str:
    """Return the user-selected root containing all project label folders.

    Existing installations initially use their former flat label directory as
    the workspace root. This makes the migration local, explicit, and fully
    recoverable without guessing a new storage location.
    """

    explicit = get_runtime_value("label_workspace_dir", default=None)
    if explicit:
        return str(Path(str(explicit)).expanduser().resolve(strict=False))
    legacy = get_runtime_value(
        "label_export_dir",
        env="LABEL_TOOL_EXPORT_DIR",
        default=None,
    )
    if legacy:
        return str(Path(str(legacy)).expanduser().resolve(strict=False))
    return str((get_user_data_root() / "label_workspace").resolve(strict=False))


def set_label_workspace_dir(value: str | os.PathLike | None) -> str:
    """Persist the root under which project-specific label folders live."""

    if value in (None, ""):
        set_runtime_value("label_workspace_dir", None)
        return get_label_workspace_dir()
    normalized = str(Path(str(value)).expanduser().resolve(strict=False))
    set_runtime_value("label_workspace_dir", normalized)
    return normalized


def _standard_paths():
    from PySide6.QtCore import QStandardPaths

    return QStandardPaths


def get_plot_export_dir() -> str:
    """Directory a plot export is written to, or offered in the save dialog.

    Plot images are handed on rather than kept, so the download folder is the
    place a user looks for them first. It stays configurable because a project
    folder is the better target once the figures belong to a document.
    """

    explicit = get_runtime_value("plot_export_dir", env="LABEL_TOOL_PLOT_EXPORT_DIR")
    if explicit:
        return str(Path(str(explicit)).expanduser())
    try:
        standard_paths = _standard_paths()
        downloads = standard_paths.writableLocation(
            standard_paths.StandardLocation.DownloadLocation
        )
    except Exception:
        downloads = ""
    if downloads:
        return str(Path(downloads))
    return str(Path.home() / "Downloads")


def set_plot_export_dir(value: str | os.PathLike | None) -> str:
    if value in (None, ""):
        set_runtime_value("plot_export_dir", None)
        return get_plot_export_dir()
    normalized = str(Path(str(value)).expanduser().resolve(strict=False))
    set_runtime_value("plot_export_dir", normalized)
    return normalized


def get_plot_export_ask_for_location() -> bool:
    """Whether every plot export asks for its destination.

    Enabled by default: silently dropping a file somewhere is harder to notice
    than one dialog, and the destination often differs per figure. Turning it
    off writes straight into the configured directory.
    """

    value = get_runtime_value("plot_export_ask_for_location", default=True)
    if isinstance(value, str):
        return value.strip().lower() not in ("0", "false", "no", "off")
    return bool(value)


def set_plot_export_ask_for_location(value: bool) -> None:
    set_runtime_value("plot_export_ask_for_location", bool(value))


def _slugify(text: str, *, fallback: str = "item") -> str:
    text = str(text or "").strip().lower()
    text = re.sub(r"[^a-z0-9]+", "-", text)
    text = text.strip("-")
    return text or fallback


def _normalize_measurement_path(file_path: str) -> Path:
    return Path(file_path).expanduser().resolve(strict=False)


def get_measurement_relpath(file_path: str, *, data_dir: str | None = None) -> str:
    """Return a stable relative measurement path when the data root is known."""

    source_path = _normalize_measurement_path(file_path)
    root_candidate = Path(data_dir or get_default_data_dir()).expanduser().resolve(strict=False)
    try:
        rel = source_path.relative_to(root_candidate)
        return rel.as_posix()
    except ValueError:
        return source_path.as_posix()


def is_project_machine_measurement_relpath(rel_path: str) -> bool:
    """Return whether a relative source path follows '<project>/<machine>/<file>'."""

    try:
        parts = PurePosixPath(str(rel_path or "")).parts
    except (TypeError, ValueError):
        return False
    if len(parts) != 3:
        return False
    if any(str(part).startswith(".") for part in parts):
        return False
    machine_folder = str(parts[1] or "").strip().lower()
    return bool(machine_folder) and machine_folder not in RESERVED_MACHINE_FOLDER_NAMES


def is_project_machine_measurement_path(file_path: str | os.PathLike, *, data_dir: str | os.PathLike) -> bool:
    """Return whether a source path belongs to a project/machine measurement layout."""

    rel_path = get_measurement_relpath(str(file_path), data_dir=str(data_dir))
    return is_project_machine_measurement_relpath(rel_path)


def infer_project_key_from_relpath(rel_path: str, machine_name: str | None = None) -> str | None:
    """Infer a project key from '<project>/<machine>/<measurement>' layouts."""

    try:
        parts = PurePosixPath(str(rel_path or "")).parts
    except (TypeError, ValueError):
        return None
    if len(parts) < 3:
        return None

    first_slug = _slugify(parts[0], fallback="")
    if not first_slug:
        return None

    machine_slug = _slugify(machine_name or "", fallback="")
    second_slug = _slugify(parts[1], fallback="")
    if machine_slug and first_slug == machine_slug:
        return None
    if machine_slug and second_slug == machine_slug:
        return first_slug
    if not machine_slug:
        return first_slug
    return first_slug


def build_measurement_identity(
    file_path: str,
    machine_name: str,
    *,
    data_dir: str | None = None,
) -> dict[str, str]:
    """Build stable identity fields used in label file names and metadata."""

    source_path = _normalize_measurement_path(file_path)
    rel_path = get_measurement_relpath(str(source_path), data_dir=data_dir)
    normalized_rel = rel_path.lower().replace("\\", "/")
    machine_slug = _slugify(machine_name, fallback="unbekannt")
    stem_slug = _slugify(Path(normalized_rel).stem, fallback="measurement")
    digest = hashlib.sha1(
        f"{machine_slug}|{normalized_rel}".encode("utf-8", errors="ignore")
    ).hexdigest()[:12]
    measurement_key = f"{machine_slug}__{stem_slug}__{digest}"
    project_key = infer_project_key_from_relpath(rel_path, machine_name=machine_name)
    return {
        "measurement_key": measurement_key,
        "machine_slug": machine_slug,
        "project_key": project_key,
        "relative_path": rel_path,
        "source_path": str(source_path),
        "source_file_name": source_path.name,
    }
