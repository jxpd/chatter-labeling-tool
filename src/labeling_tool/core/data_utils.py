# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

import os
import json
import logging
import numpy as np
import re
from pathlib import Path

from labeling_tool.atomic_io import atomic_write_json
from labeling_tool.runtime_config import (
    get_default_frf_json_path,
    get_user_config_override_path,
)
from labeling_tool.services.machine_identity import (
    machine_scope_lookup_keys,
    project_machine_identity_from_path,
    project_machine_scope,
)
from labeling_tool.services.project_machine_config import (
    load_project_machine_config,
)
from labeling_tool.io.mat_import import load_mat_measurement, read_mat_metadata
from labeling_tool.io.csv_import import (
    CsvImportError,
    estimate_csv_sample_rate,
    is_likely_measurement_csv_path,
    load_csv_measurement,
)

logger = logging.getLogger(__name__)

FRF_FREQUENCIES_JSON_PATH = get_default_frf_json_path()
_FRF_DATA_CACHE = {}
_CSV_IMPORT_METADATA_CACHE = {}


_USER_CONFIG_LOAD_WARNINGS: list[str] = []


def get_user_config_load_warnings() -> list[str]:
    """Return warnings about unreadable user config overrides in this session."""

    return list(_USER_CONFIG_LOAD_WARNINGS)


def _record_user_config_warning(message: str) -> None:
    logger.warning(message)
    if message not in _USER_CONFIG_LOAD_WARNINGS:
        _USER_CONFIG_LOAD_WARNINGS.append(message)


def load_config_json(filename):
    """Read local user settings, logging malformed overrides."""
    path = get_user_config_override_path(filename)
    if not os.path.isfile(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        if not isinstance(data, dict):
            raise ValueError("Expected a JSON object.")
        return data
    except (OSError, ValueError) as exc:
        _record_user_config_warning(
            f"User config override is unreadable and was ignored for this session.\n"
            f"File: {path}\nError: {exc}"
        )
        return {}


SENSOR_FACTORS = load_config_json("sensor_factor.json")
SAMPLE_RATES = load_config_json("sample_rate.json")
NUMBER_OF_CUTTERS = load_config_json("number_of_cutters.json")
RPM_OVERRIDES = load_config_json("rpm_override.json")
MACHINE_DEFAULTS = load_config_json("machine_defaults.json")


def save_config_json(filename, payload):
    """Write a JSON configuration atomically to the user-specific override folder."""
    path = get_user_config_override_path(filename)
    atomic_write_json(path, payload, indent=4, ensure_ascii=True, trailing_newline=False)


def _resolve_config_path_for_read(config_filename):
    return get_user_config_override_path(config_filename)


def _get_config_store(config_filename):
    if config_filename == 'sample_rate.json':
        return SAMPLE_RATES
    if config_filename == 'number_of_cutters.json':
        return NUMBER_OF_CUTTERS
    if config_filename == 'sensor_factor.json':
        return SENSOR_FACTORS
    if config_filename == 'rpm_override.json':
        return RPM_OVERRIDES
    if config_filename == 'machine_defaults.json':
        return MACHINE_DEFAULTS
    raise ValueError(f"Unknown config file: {config_filename}")


def _normalize_lookup_key(value):
    base = os.path.splitext(os.path.basename(str(value or "")))[0].lower()
    return ''.join(ch for ch in base if ch.isalnum())


def _strip_split_suffix(name):
    return re.sub(r'_cut_\d+$', '', str(name or ''), flags=re.IGNORECASE)


def _filename_lookup_candidates(filename):
    filename = str(filename or '')
    filename_no_ext = os.path.splitext(filename)[0]
    candidates = []
    for candidate in (
        filename,
        filename_no_ext,
        _strip_split_suffix(filename_no_ext),
    ):
        candidate = str(candidate or '')
        if candidate and candidate not in candidates:
            candidates.append(candidate)
    return candidates


def _resolve_machine_key(json_data, machine_name, *, project_key=None):
    if not isinstance(json_data, dict) or not machine_name:
        return None

    for scoped_key in machine_scope_lookup_keys(project_key, machine_name):
        if scoped_key in json_data:
            return scoped_key

    machine_key = None
    machine_variants = [machine_name, machine_name + '/', machine_name.rstrip('/')]
    for variant in machine_variants:
        if variant in json_data:
            machine_key = variant
            break
    if not machine_key:
        machine_norm = _normalize_machine_name(machine_name)
        for key in json_data.keys():
            key_norm = _normalize_machine_name(key)
            if not key_norm:
                continue
            if machine_norm == key_norm:
                machine_key = key
                break
    return machine_key


def _resolve_json_db_match(
    json_data,
    machine_name,
    filename,
    *,
    project_key=None,
):
    machine_key = _resolve_machine_key(
        json_data,
        machine_name,
        project_key=project_key,
    )
    if not machine_key:
        return None, None, None, False

    machine_data = json_data.get(machine_key)
    if not isinstance(machine_data, dict):
        return machine_key, None, None, False

    candidates = _filename_lookup_candidates(filename)
    for candidate in candidates:
        if candidate in machine_data:
            return machine_key, candidate, machine_data[candidate], True

    normalized_candidates = [_normalize_lookup_key(candidate) for candidate in candidates]
    for candidate_norm in normalized_candidates:
        if not candidate_norm:
            continue
        for key, value in machine_data.items():
            if _normalize_lookup_key(key) == candidate_norm:
                return machine_key, key, value, True

    best_key = None
    best_value = None
    best_score = -1
    for key, value in machine_data.items():
        key_norm = _normalize_lookup_key(key)
        if not key_norm:
            continue
        for candidate_norm in normalized_candidates:
            if not candidate_norm:
                continue
            if candidate_norm.startswith(key_norm) or key_norm.startswith(candidate_norm):
                score = min(len(candidate_norm), len(key_norm))
                if score >= 6 and score > best_score:
                    best_key = key
                    best_value = value
                    best_score = score
    if best_key is not None:
        return machine_key, best_key, best_value, True

    return machine_key, None, None, False


def get_config_entry_match(
    config_filename,
    machine_name,
    filename,
    *,
    project_key=None,
):
    config_data = _get_config_store(config_filename)
    machine_key, entry_key, value, found = _resolve_json_db_match(
        config_data,
        machine_name,
        filename,
        project_key=project_key,
    )
    return {
        "config_filename": config_filename,
        "config_path": _resolve_config_path_for_read(config_filename),
        "machine_key": machine_key,
        "entry_key": entry_key,
        "value": value,
        "found": bool(found),
    }


def set_config_entry_value(
    config_filename,
    machine_name,
    filename,
    value,
    *,
    project_key=None,
):
    config_data = _get_config_store(config_filename)
    machine_key, entry_key, previous_value, found = _resolve_json_db_match(
        config_data,
        machine_name,
        filename,
        project_key=project_key,
    )
    if machine_key is None:
        machine_key = project_machine_scope(project_key, machine_name)
    if not machine_key:
        machine_base = (machine_name or "Unknown").rstrip('/')
        machine_key = machine_base + '/'
    if machine_key not in config_data or not isinstance(config_data.get(machine_key), dict):
        config_data[machine_key] = {}

    target_key = entry_key or os.path.splitext(os.path.basename(str(filename or '')))[0]
    config_data[machine_key][target_key] = value
    save_config_json(config_filename, config_data)
    return {
        "config_filename": config_filename,
        "config_path": get_user_config_override_path(config_filename),
        "machine_key": machine_key,
        "entry_key": target_key,
        "previous_value": previous_value,
        "overwrote": bool(found),
    }


def delete_config_entry_value(
    config_filename,
    machine_name,
    filename,
    *,
    project_key=None,
):
    """Delete the matching measurement entry and persist the user config.

    User configuration files are complete overrides rather than sparse patches.
    Consequently this also supports removing an entry inherited from the bundled
    configuration: the resulting user override is written without that entry.
    The exact resolved key is returned so callers can present and audit the
    destructive operation accurately.
    """

    config_data = _get_config_store(config_filename)
    machine_key, entry_key, previous_value, found = _resolve_json_db_match(
        config_data,
        machine_name,
        filename,
        project_key=project_key,
    )
    if not found or machine_key is None or entry_key is None:
        return {
            "config_filename": config_filename,
            "config_path": _resolve_config_path_for_read(config_filename),
            "machine_key": machine_key,
            "entry_key": entry_key,
            "previous_value": previous_value,
            "deleted": False,
        }

    machine_data = config_data.get(machine_key)
    if not isinstance(machine_data, dict) or entry_key not in machine_data:
        return {
            "config_filename": config_filename,
            "config_path": _resolve_config_path_for_read(config_filename),
            "machine_key": machine_key,
            "entry_key": entry_key,
            "previous_value": previous_value,
            "deleted": False,
        }

    del machine_data[entry_key]
    if not machine_data:
        del config_data[machine_key]
    save_config_json(config_filename, config_data)
    return {
        "config_filename": config_filename,
        "config_path": get_user_config_override_path(config_filename),
        "machine_key": machine_key,
        "entry_key": entry_key,
        "previous_value": previous_value,
        "deleted": True,
    }


def _resolve_machine_default_key(machine_name, *, project_key=None):
    defaults = MACHINE_DEFAULTS if isinstance(MACHINE_DEFAULTS, dict) else {}
    if not defaults or not machine_name:
        return None
    for scoped_key in machine_scope_lookup_keys(project_key, machine_name):
        if scoped_key in defaults:
            return scoped_key
    if machine_name in defaults:
        return machine_name
    machine_norm = _normalize_machine_name(machine_name)
    for key in defaults.keys():
        if key == "default":
            continue
        key_norm = _normalize_machine_name(key)
        if not key_norm:
            continue
        if machine_norm == key_norm:
            return key
    return None


def get_machine_defaults(
    machine_name,
    *,
    project_key=None,
    project_settings=None,
):
    """Return defaults using project-aware precedence and legacy fallback.

    Precedence is: user machine entry, portable project-local
    settings, then an explicit project/machine user entry. This keeps existing
    installations readable while ensuring new project-specific overrides do
    not collide across projects.
    """

    defaults = {}
    if isinstance(MACHINE_DEFAULTS, dict):
        legacy_key = _resolve_machine_default_key(machine_name)
        if legacy_key and isinstance(MACHINE_DEFAULTS.get(legacy_key), dict):
            defaults.update(MACHINE_DEFAULTS[legacy_key])
    if isinstance(project_settings, dict):
        portable_defaults = project_settings.get("defaults")
        if isinstance(portable_defaults, dict):
            defaults.update(portable_defaults)
    scoped_key = project_machine_scope(project_key, machine_name)
    if (
        project_key
        and isinstance(MACHINE_DEFAULTS, dict)
        and isinstance(MACHINE_DEFAULTS.get(scoped_key), dict)
    ):
        defaults.update(MACHINE_DEFAULTS[scoped_key])
    return defaults


def get_machine_default_value(
    machine_name,
    field,
    fallback=None,
    *,
    project_key=None,
    project_settings=None,
):
    defaults = get_machine_defaults(
        machine_name,
        project_key=project_key,
        project_settings=project_settings,
    )
    return defaults.get(field, fallback)


def set_machine_default_value(
    machine_name,
    field,
    value,
    *,
    project_key=None,
):
    """Persist one value in the user-specific per-machine default store.

    ``machine_defaults.json`` is loaded as a complete user override. Updating
    the in-memory mapping before the atomic write makes the new value available
    immediately in the running application as well as in future sessions.
    """

    normalized_machine = str(machine_name or "").strip()
    normalized_field = str(field or "").strip()
    if not normalized_machine:
        raise ValueError("A machine name is required for a machine default.")
    if not normalized_field:
        raise ValueError("A field name is required for a machine default.")

    machine_key = project_machine_scope(project_key, normalized_machine)
    if not project_key:
        machine_key = _resolve_machine_default_key(normalized_machine)
    if machine_key is None:
        machine_key = normalized_machine
    current = MACHINE_DEFAULTS.get(machine_key)
    created_machine_entry = not isinstance(current, dict)
    if not isinstance(current, dict):
        current = {}
        MACHINE_DEFAULTS[machine_key] = current

    overwrote = normalized_field in current
    previous_value = current.get(normalized_field)
    current[normalized_field] = value
    try:
        save_config_json("machine_defaults.json", MACHINE_DEFAULTS)
    except Exception:
        if overwrote:
            current[normalized_field] = previous_value
        else:
            current.pop(normalized_field, None)
        if created_machine_entry and not current:
            MACHINE_DEFAULTS.pop(machine_key, None)
        raise
    return {
        "config_filename": "machine_defaults.json",
        "config_path": get_user_config_override_path("machine_defaults.json"),
        "machine_key": machine_key,
        "field": normalized_field,
        "previous_value": previous_value,
        "value": value,
        "overwrote": overwrote,
    }


def _resolve_frf_json_path(frf_json_path):
    if isinstance(frf_json_path, (list, tuple)):
        candidates = list(frf_json_path)
    elif frf_json_path:
        candidates = [frf_json_path]
    else:
        candidates = [FRF_FREQUENCIES_JSON_PATH]
    for cand in candidates:
        if cand and os.path.exists(cand):
            return cand
    return candidates[0] if candidates else None

def _load_frf_data(json_path):
    if not json_path:
        return {}, "no_path"
    if json_path in _FRF_DATA_CACHE:
        return _FRF_DATA_CACHE[json_path], None
    if not os.path.exists(json_path):
        _FRF_DATA_CACHE[json_path] = {}
        return {}, f"File not found: {json_path}"
    try:
        with open(json_path, 'r') as f:
            data = json.load(f)
        _FRF_DATA_CACHE[json_path] = data
        return data, None
    except (OSError, ValueError) as exc:
        logger.warning("Unreadable chatter-frequency JSON %s: %s", json_path, exc)
        _FRF_DATA_CACHE[json_path] = {}
        return {}, str(exc)

def _normalize_machine_name(name):
    return ''.join(ch for ch in (name or '').lower() if ch.isalnum())

def _select_frf_frequencies(frf_data, machine_name):
    if isinstance(frf_data, list):
        return frf_data, "<list>"
    if not isinstance(frf_data, dict):
        return [], None
    if machine_name in frf_data:
        return frf_data[machine_name], machine_name

    machine_norm = _normalize_machine_name(machine_name)
    if not machine_norm:
        return [], None

    best_key = None
    best_len = -1
    for key in frf_data:
        key_norm = _normalize_machine_name(key)
        if not key_norm:
            continue
        if machine_norm in key_norm or key_norm in machine_norm:
            if len(key_norm) > best_len:
                best_key = key
                best_len = len(key_norm)

    if best_key:
        return frf_data.get(best_key, []), best_key
    return [], None

def _coerce_frequency_list(values):
    if not values:
        return []
    freqs = []
    for value in values:
        try:
            freqs.append(float(value))
        except (TypeError, ValueError):
            continue
    return freqs

def get_frf_frequencies(
    machine_name,
    frf_json_path=None,
    return_source=False,
    *,
    project_settings=None,
):
    project_frequencies = None
    if isinstance(project_settings, dict):
        project_frequencies = project_settings.get("frf_frequencies_hz")
    if project_frequencies:
        freqs = _coerce_frequency_list(project_frequencies)
        if return_source:
            return freqs, {
                "json_path": None,
                "source_key": "Project machine configuration",
                "error": None,
            }
        return freqs
    json_path = _resolve_frf_json_path(frf_json_path)
    frf_data, error = _load_frf_data(json_path)
    freqs, source_key = _select_frf_frequencies(frf_data, machine_name)
    freqs = _coerce_frequency_list(freqs)
    if return_source:
        return freqs, {"json_path": json_path, "source_key": source_key, "error": error}
    return freqs

def _find_in_json_db(
    json_data,
    machine_name,
    filename,
    *,
    project_key=None,
):
    """
    Helper: searches for a value in a JSON database with machine and file keys.
    Returns (value, found).
    """
    _machine_key, _entry_key, value, found = _resolve_json_db_match(
        json_data,
        machine_name,
        filename,
        project_key=project_key,
    )
    return value, found


def get_sample_rate(
    machine_name,
    filename,
    default_rate=None,
    default_source="Default",
    return_source=False,
    *,
    project_key=None,
    project_settings=None,
):
    """
    Return the sampling rate for a file.
    If return_source=True, also return the source.
    """
    value, found = _find_in_json_db(
        SAMPLE_RATES,
        machine_name,
        filename,
        project_key=project_key,
    )

    if found and value is not None:
        if return_source:
            return int(value), "JSON"
        return int(value)

    if default_rate is not None:
        try:
            rate = float(default_rate)
        except (TypeError, ValueError):
            rate = 0.0
        if rate > 0:
            if return_source:
                return float(rate), str(default_source or "Default")
            return float(rate)

    machine_default_rate = get_machine_default_value(
        machine_name,
        "sample_rate",
        None,
        project_key=project_key,
        project_settings=project_settings,
    )
    if machine_default_rate is not None and float(machine_default_rate) > 0:
        if return_source:
            return float(machine_default_rate), "Machine default"
        return float(machine_default_rate)

    if return_source:
        return None, None
    return None


def get_spindle_speed(
    machine_name,
    filename,
    default_rpm=None,
    default_source="Default",
    return_source=False,
    *,
    project_key=None,
    project_settings=None,
):
    """
    Return the spindle speed for a file.
    Priority: file-specific override -> detected default -> machine default.
    """
    value, found = _find_in_json_db(
        RPM_OVERRIDES,
        machine_name,
        filename,
        project_key=project_key,
    )
    if found and value is not None:
        rpm = float(value)
        if return_source:
            return rpm, "JSON"
        return rpm

    if default_rpm is not None:
        try:
            rpm = float(default_rpm)
        except (TypeError, ValueError):
            rpm = 0.0
        if rpm > 0:
            if return_source:
                return rpm, str(default_source or "Default")
            return rpm

    machine_default_rpm = get_machine_default_value(
        machine_name,
        "rpm",
        None,
        project_key=project_key,
        project_settings=project_settings,
    )
    if machine_default_rpm is not None and float(machine_default_rpm) > 0:
        if return_source:
            return float(machine_default_rpm), "Machine default"
        return float(machine_default_rpm)

    if return_source:
        return None, None
    return None


def get_number_of_teeth(
    machine_name,
    filename,
    default_teeth=None,
    return_source=False,
    *,
    project_key=None,
    project_settings=None,
):
    """
    Return the number of teeth for a file.
    Checks the database first (number_of_cutters.json), then the default.
    If return_source=True, also return the source.
    """
    value, found = _find_in_json_db(
        NUMBER_OF_CUTTERS,
        machine_name,
        filename,
        project_key=project_key,
    )

    if found and value is not None:
        if return_source:
            return int(value), "JSON"
        return int(value)

    if default_teeth is not None:
        if return_source:
            return int(default_teeth), "Default"
        return int(default_teeth)

    machine_default_teeth = get_machine_default_value(
        machine_name,
        "num_teeth",
        None,
        project_key=project_key,
        project_settings=project_settings,
    )
    if machine_default_teeth is not None:
        if return_source:
            return int(machine_default_teeth), "Machine default"
        return int(machine_default_teeth)

    if return_source:
        return None, None
    return None


def get_sensor_factor(
    machine_name,
    filename,
    return_source=False,
    *,
    project_key=None,
    project_settings=None,
):
    """
    Return the scaling factor for the encoder.

    Important: this factor does not scale acceleration channels, only the
    encoder signal for angle/batch logic.
    """
    value, found = _find_in_json_db(
        SENSOR_FACTORS,
        machine_name,
        filename,
        project_key=project_key,
    )

    if found and value is not None:
        if return_source:
            return float(value), "JSON"
        return float(value)

    machine_default_sensor_factor = get_machine_default_value(
        machine_name,
        "sensor_factor",
        None,
        project_key=project_key,
        project_settings=project_settings,
    )
    if machine_default_sensor_factor is not None and float(machine_default_sensor_factor) > 0:
        if return_source:
            return float(machine_default_sensor_factor), "Machine default"
        return float(machine_default_sensor_factor)

    if return_source:
        return None, None
    return None


def has_usable_encoder_signal(data, machine_name, *, project_settings=None):
    """Return whether the measurement contains a non-constant encoder channel."""

    arr = np.asarray(data)
    if arr.ndim == 2 and arr.shape[0] == 1 and arr.shape[1] >= 100:
        arr = arr.T
    if (
        arr.ndim != 2
        or arr.shape[1] < 2
        or (isinstance(project_settings, dict) and project_settings.get("uses_encoder_column") is False)
    ):
        return False
    try:
        encoder_col = np.asarray(arr[:, 0], dtype=float)
    except (TypeError, ValueError):
        return False
    return bool(len(encoder_col) >= 2 and np.nanstd(encoder_col) > 1e-9)


def calculate_angle_increment_from_rpm(rpm, fs):
    if rpm is None or fs is None or rpm <= 0 or fs <= 0:
        return 0.0
    spindle_speed_in_seconds = float(rpm) / 60.0
    revolution_increment = spindle_speed_in_seconds / float(fs)
    return 360.0 * revolution_increment


_ANGLE_VECTOR_BLOCK_SIZE = 1_000_000


def _angle_wrap_indices_and_directions(
    angles: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return wrapped-angle crossings and their local rotation directions.

    A forward crossing changes from a high wrapped angle to a low one and is
    assigned ``+1``.  A reverse crossing changes from a low wrapped angle to a
    high one and is assigned ``-1``.  The 180-degree threshold distinguishes a
    genuine modulo crossing from a small speed reversal or encoder noise.  It
    assumes the spindle cannot rotate by half a revolution between two samples,
    which is already required for unambiguous encoder reconstruction.

    The returned indices identify the sample immediately before each crossing.
    Processing is block-based to avoid full-recording temporary arrays.
    """

    values = np.asarray(angles, dtype=float).ravel()
    pair_count = max(0, int(values.size) - 1)
    if pair_count <= 0:
        return (
            np.zeros(0, dtype=np.int64),
            np.zeros(0, dtype=np.int8),
        )

    index_chunks: list[np.ndarray] = []
    direction_chunks: list[np.ndarray] = []
    for start in range(0, pair_count, _ANGLE_VECTOR_BLOCK_SIZE):
        stop = min(pair_count, start + _ANGLE_VECTOR_BLOCK_SIZE)
        raw_delta = values[start + 1 : stop + 1] - values[start:stop]
        forward = raw_delta < -180.0
        reverse = raw_delta > 180.0
        crossing = forward | reverse
        local = np.flatnonzero(crossing)
        if not local.size:
            continue
        index_chunks.append(local.astype(np.int64, copy=False) + int(start))
        directions = np.where(forward[local], 1, -1).astype(np.int8, copy=False)
        direction_chunks.append(directions)

    if not index_chunks:
        return (
            np.zeros(0, dtype=np.int64),
            np.zeros(0, dtype=np.int8),
        )
    if len(index_chunks) == 1:
        return (
            np.ascontiguousarray(index_chunks[0], dtype=np.int64),
            np.ascontiguousarray(direction_chunks[0], dtype=np.int8),
        )
    return (
        np.ascontiguousarray(np.concatenate(index_chunks), dtype=np.int64),
        np.ascontiguousarray(np.concatenate(direction_chunks), dtype=np.int8),
    )


def _angle_wrap_indices(angles: np.ndarray) -> np.ndarray:
    """Return indices immediately before forward or reverse angle crossings."""

    indices, _directions = _angle_wrap_indices_and_directions(angles)
    return indices


def _angle_direction_change_samples(
    angles: np.ndarray,
    wrap_indices: np.ndarray,
    wrap_directions: np.ndarray,
) -> np.ndarray:
    """Locate supported direction changes between opposite modulo crossings.

    A direction change is accepted only when consecutive revolution crossings
    have opposite directions.  Within that interval, the boundary is placed at
    the first sample of the final sustained movement in the new direction.  This
    avoids treating an isolated noisy step as a reversal while retaining the
    sub-revolution stop-and-turn section as a separate batch.
    """

    values = np.asarray(angles, dtype=float).ravel()
    indices = np.asarray(wrap_indices, dtype=np.int64).ravel()
    directions = np.asarray(wrap_directions, dtype=np.int8).ravel()
    if indices.size < 2 or directions.size != indices.size:
        return np.zeros(0, dtype=np.int64)

    transitions = np.flatnonzero(directions[1:] != directions[:-1]) + 1
    change_samples: list[int] = []
    for transition in transitions:
        previous_crossing = int(indices[transition - 1])
        next_crossing = int(indices[transition])
        if next_crossing < previous_crossing:
            continue

        raw_delta = (
            values[previous_crossing + 1 : next_crossing + 2]
            - values[previous_crossing : next_crossing + 1]
        )
        circular_delta = np.mod(raw_delta + 180.0, 360.0) - 180.0
        finite_motion = np.isfinite(circular_delta) & (np.abs(circular_delta) > 1e-12)
        local_motion = np.flatnonzero(finite_motion)
        if local_motion.size == 0:
            continue

        local_directions = np.sign(circular_delta[local_motion]).astype(
            np.int8,
            copy=False,
        )
        new_direction = int(directions[transition])
        old_positions = np.flatnonzero(local_directions != new_direction)
        first_new_position = 0
        if old_positions.size:
            first_new_position = int(old_positions[-1] + 1)
        if first_new_position >= local_motion.size:
            continue
        if int(local_directions[first_new_position]) != new_direction:
            continue

        delta_index = previous_crossing + int(local_motion[first_new_position])
        change_samples.append(delta_index + 1)

    if not change_samples:
        return np.zeros(0, dtype=np.int64)
    return np.unique(np.asarray(change_samples, dtype=np.int64))


def calculate_angle_bisection_points(angles):
    angles = np.asarray(angles, dtype=float).ravel()
    bisection = np.zeros(len(angles), dtype=int)
    if len(angles) < 2:
        return bisection

    wrap_indices = _angle_wrap_indices(angles)
    revolution_starts = wrap_indices + 1
    revolution_starts = revolution_starts[revolution_starts < len(angles)]
    bisection[revolution_starts] = 1
    return bisection


def build_uniform_bisection(length, fs, rpm):
    bisection = np.zeros(int(max(0, length)), dtype=int)
    if len(bisection) == 0:
        return bisection

    if rpm is not None and rpm > 0 and fs is not None and fs > 0:
        samples_per_rev = int(float(fs) * 60.0 / float(rpm))
        if samples_per_rev > 5:
            for i in range(0, len(bisection), samples_per_rev):
                bisection[i] = 1
            return bisection

    bisection[0] = 1
    return bisection


def get_revolution_ranges_from_bisection(
    bisection,
    signal_length=None,
    min_length=2,
    include_terminal=False,
):
    """
    Derive revolution intervals from a bisection array.

    Args:
        bisection: 1D array with 1 at revolution starts.
        signal_length: Optional effective signal length; defaults to the length of
            `bisection`.
        min_length: Minimum segment length in samples.
        include_terminal: If True, the final open segment up to the signal end is
            returned as well. For frequency profiles this should remain False so
            that only complete revolutions are used.
    """
    bis = np.asarray(bisection, dtype=int).ravel()
    n_samples = len(bis) if signal_length is None else int(max(0, signal_length))
    n_samples = min(n_samples, len(bis))
    if n_samples <= 0:
        return []

    starts = np.where(bis[:n_samples] == 1)[0]
    if len(starts) == 0:
        return []

    ranges = []
    stop = len(starts) if include_terminal else max(0, len(starts) - 1)
    for i in range(stop):
        start = int(starts[i])
        if i + 1 < len(starts):
            end = int(starts[i + 1])
        elif include_terminal:
            end = int(n_samples)
        else:
            continue
        if end - start >= int(max(1, min_length)):
            ranges.append((start, end))
    return ranges


def build_tooth_frequency_profile_from_bisection(
    bisection,
    fs,
    num_teeth=1,
    start_idx=0,
    end_idx=None,
    min_revolution_samples=2,
):
    """
    Build a local frequency profile from complete revolutions.

    The profile is intentionally revolution-based and therefore robust against
    the encoder-based 360 degree wrap. The resulting timestamps are centered in
    each complete revolution.
    """
    empty = {
        "rev_starts": np.zeros(0, dtype=int),
        "rev_ends": np.zeros(0, dtype=int),
        "rev_lengths": np.zeros(0, dtype=int),
        "center_samples": np.zeros(0, dtype=float),
        "center_times_s": np.zeros(0, dtype=float),
        "rotation_hz": np.zeros(0, dtype=float),
        "tooth_hz": np.zeros(0, dtype=float),
    }

    if bisection is None or fs is None or fs <= 0 or num_teeth is None or num_teeth <= 0:
        return empty

    bis = np.asarray(bisection, dtype=int).ravel()
    start = int(max(0, start_idx))
    stop = len(bis) if end_idx is None else int(max(start, end_idx))
    stop = min(stop, len(bis))
    if stop - start <= 1:
        return empty

    local_ranges = get_revolution_ranges_from_bisection(
        bis[start:stop],
        signal_length=stop - start,
        min_length=max(2, int(min_revolution_samples)),
        include_terminal=False,
    )
    if not local_ranges:
        return empty

    rev_starts = np.array([start + s for s, _ in local_ranges], dtype=int)
    rev_ends = np.array([start + e for _, e in local_ranges], dtype=int)
    rev_lengths = rev_ends - rev_starts
    valid = rev_lengths > 0
    if not np.any(valid):
        return empty

    rev_starts = rev_starts[valid]
    rev_ends = rev_ends[valid]
    rev_lengths = rev_lengths[valid]
    center_samples = (rev_starts + rev_ends) / 2.0
    rotation_hz = float(fs) / rev_lengths.astype(float)
    tooth_hz = rotation_hz * float(num_teeth)

    return {
        "rev_starts": rev_starts,
        "rev_ends": rev_ends,
        "rev_lengths": rev_lengths,
        "center_samples": center_samples,
        "center_times_s": center_samples / float(fs),
        "rotation_hz": rotation_hz,
        "tooth_hz": tooth_hz,
    }


def build_tooth_frequency_profile_from_angles(
    wrapped_angles,
    fs,
    num_teeth=1,
    min_revolution_samples=2,
    terminal_stall_start_sample=None,
):
    """
    Build a spindle/tooth-frequency profile from wrapped encoder angles.

    This is more precise than deriving the profile from integer bisection
    samples.  A wrap from ~360 degrees back to ~0 degrees happens between two
    samples; linearly interpolating that crossing gives fractional wrap sample
    positions and removes the artificial 102/103-sample alternation that appears
    at, for example, 5120 Hz and 3000 rpm.

    The returned structure mirrors ``build_tooth_frequency_profile_from_bisection``
    so callers can use either source transparently.  ``rev_starts`` and
    ``rev_ends`` remain integer approximations for summary masks; the frequency
    calculation itself uses ``wrap_samples`` and ``rev_lengths`` as floats.
    """
    empty = {
        "rev_starts": np.zeros(0, dtype=int),
        "rev_ends": np.zeros(0, dtype=int),
        "rev_lengths": np.zeros(0, dtype=float),
        "wrap_samples": np.zeros(0, dtype=float),
        "wrap_directions": np.zeros(0, dtype=np.int8),
        "direction_change_samples": np.zeros(0, dtype=np.int64),
        "center_samples": np.zeros(0, dtype=float),
        "center_times_s": np.zeros(0, dtype=float),
        "rotation_hz": np.zeros(0, dtype=float),
        "tooth_hz": np.zeros(0, dtype=float),
        "rotation_direction": np.zeros(0, dtype=np.int8),
        "source": "angle_interpolated",
        "support_end_sample_exclusive": None,
    }

    if wrapped_angles is None or fs is None or fs <= 0 or num_teeth is None or num_teeth <= 0:
        return empty

    angles = np.asarray(wrapped_angles, dtype=float).ravel()
    support_end_sample_exclusive = None
    if terminal_stall_start_sample is not None:
        try:
            stall_start = int(terminal_stall_start_sample)
        except (TypeError, ValueError, OverflowError):
            stall_start = -1
        if 0 <= stall_start < angles.size:
            # Include the destination sample of the final encoder increment so
            # a wrap completed by that increment remains measurable.  Samples
            # at and after ``stall_start`` are nevertheless outside the RPM
            # profile's interpolation support.
            angles = angles[: stall_start + 1]
            support_end_sample_exclusive = int(stall_start)
            empty["support_end_sample_exclusive"] = support_end_sample_exclusive
    if angles.size < 3:
        return empty

    finite = np.isfinite(angles)
    if not np.all(finite):
        return empty

    wrap_indices, wrap_directions = _angle_wrap_indices_and_directions(angles)
    if wrap_indices.size == 0:
        return empty
    current = angles[wrap_indices]
    following = angles[wrap_indices + 1]
    direction_change_samples = _angle_direction_change_samples(
        angles,
        wrap_indices,
        wrap_directions,
    )
    forward = wrap_directions > 0
    span = np.where(
        forward,
        following + 360.0 - current,
        current + 360.0 - following,
    )
    wraps = wrap_indices.astype(float)
    regular = span > 1e-12
    fractions = np.ones(span.shape, dtype=float)
    crossing_distance = np.where(forward, 360.0 - current, current)
    fractions[regular] = np.clip(
        crossing_distance[regular] / span[regular], 0.0, 1.0
    )
    wraps += fractions
    if wraps.size < 2:
        return empty

    rev_lengths = np.diff(wraps)
    # Two successive crossings enclose one complete revolution only when they
    # have the same direction.  Dropping the interval across a reversal avoids
    # converting the stop-and-turn time into a fictitious very slow revolution.
    same_direction = wrap_directions[:-1] == wrap_directions[1:]
    valid = (
        rev_lengths >= float(max(1, min_revolution_samples))
    ) & same_direction
    if not np.any(valid):
        return empty

    starts_float = wraps[:-1][valid]
    ends_float = wraps[1:][valid]
    rev_lengths = rev_lengths[valid]
    rotation_direction = wrap_directions[1:][valid]
    center_samples = (starts_float + ends_float) / 2.0
    rotation_hz = float(fs) / rev_lengths.astype(float)
    tooth_hz = rotation_hz * float(num_teeth)

    return {
        "rev_starts": np.floor(starts_float).astype(int),
        "rev_ends": np.ceil(ends_float).astype(int),
        "rev_lengths": np.ascontiguousarray(rev_lengths, dtype=float),
        "wrap_samples": np.ascontiguousarray(wraps, dtype=float),
        "wrap_directions": np.ascontiguousarray(wrap_directions, dtype=np.int8),
        "direction_change_samples": np.ascontiguousarray(
            direction_change_samples,
            dtype=np.int64,
        ),
        "center_samples": np.ascontiguousarray(center_samples, dtype=float),
        "center_times_s": np.ascontiguousarray(center_samples / float(fs), dtype=float),
        "rotation_hz": np.ascontiguousarray(rotation_hz, dtype=float),
        "tooth_hz": np.ascontiguousarray(tooth_hz, dtype=float),
        "rotation_direction": np.ascontiguousarray(
            rotation_direction,
            dtype=np.int8,
        ),
        "source": "angle_interpolated",
        "support_end_sample_exclusive": support_end_sample_exclusive,
    }


def _resolve_revolution_smoothing_window(smooth_revolutions=4) -> int:
    """
    Resolve a centered smoothing window from a revolution-count request.

    A centered filter needs an odd number of samples to keep the estimate aligned
    with the current revolution.  A requested four-revolution context therefore
    becomes a five-point centered window, which spans roughly two neighbouring
    revolution estimates on each side and keeps the center time unchanged.
    """
    try:
        window = int(round(float(smooth_revolutions)))
    except (TypeError, ValueError):
        window = 1
    window = max(1, window)
    if window > 1 and window % 2 == 0:
        window += 1
    return window


def _centered_rolling_median(values, window_count: int) -> np.ndarray:
    """Apply a centered rolling median to a 1-D numeric array."""
    arr = np.asarray(values, dtype=float).ravel()
    if arr.size == 0 or window_count <= 1:
        return arr.copy()
    half = int(window_count) // 2
    finite_arr = np.where(np.isfinite(arr), arr, np.nan)
    padded = np.pad(
        finite_arr,
        (half, half),
        mode="constant",
        constant_values=np.nan,
    )
    windows = np.lib.stride_tricks.sliding_window_view(padded, int(window_count))
    # ``nanmedian`` exactly preserves the previous edge and non-finite-value
    # behavior, but performs the complete profile in vectorized NumPy code.
    # The old Python loop dominated every FFT/spectrogram refresh for long,
    # high-RPM measurements.
    with np.errstate(invalid="ignore"):
        return np.nanmedian(windows, axis=1)


def smooth_tooth_frequency_profile(profile, smooth_revolutions=4):
    """
    Return a copy of a tooth-frequency profile with smoothed frequency values.

    The smoothing domain is revolution count rather than seconds, so the method
    transfers across machines with very different sampling rates and spindle
    speeds.  It should be used for visual guide lines and process-state
    timelines, while the raw profile remains available for diagnostics.
    """
    if not profile:
        return profile

    window_count = _resolve_revolution_smoothing_window(smooth_revolutions)
    if int(profile.get("smoothing_window_revolutions", 0) or 0) == int(window_count):
        return profile
    result = {}
    for key, value in profile.items():
        if isinstance(value, np.ndarray):
            result[key] = value.copy()
        else:
            result[key] = value

    center_samples = np.asarray(profile.get("center_samples", np.zeros(0, dtype=float)))
    expected_len = int(center_samples.size)
    if expected_len == 0 or window_count <= 1:
        result["smoothing_window_revolutions"] = int(window_count)
        result["smoothing_requested_revolutions"] = float(smooth_revolutions)
        return result

    rotation_direction = np.asarray(
        profile.get("rotation_direction", np.zeros(0, dtype=np.int8)),
        dtype=np.int8,
    ).ravel()
    direction_boundaries = np.zeros(0, dtype=int)
    if rotation_direction.size == expected_len:
        direction_boundaries = np.flatnonzero(
            rotation_direction[1:] != rotation_direction[:-1]
        ) + 1
    segment_boundaries = np.concatenate(
        (
            np.asarray([0], dtype=int),
            direction_boundaries,
            np.asarray([expected_len], dtype=int),
        )
    )

    for key in ("rotation_hz", "tooth_hz"):
        values = np.asarray(profile.get(key, np.zeros(0, dtype=float)), dtype=float)
        if values.ndim == 1 and values.size == expected_len:
            smoothed = np.empty(values.shape, dtype=float)
            for start, end in zip(segment_boundaries[:-1], segment_boundaries[1:]):
                smoothed[start:end] = _centered_rolling_median(
                    values[start:end],
                    window_count,
                )
            result[key] = smoothed

    result["smoothing_window_revolutions"] = int(window_count)
    result["smoothing_requested_revolutions"] = float(smooth_revolutions)
    return result


def _profile_center_samples(profile, *, fs=None) -> np.ndarray:
    center_samples = np.asarray(profile.get("center_samples", np.zeros(0, dtype=float)), dtype=float).ravel()
    if center_samples.size > 0:
        return center_samples
    if fs is None or fs <= 0:
        return np.zeros(0, dtype=float)
    center_times = np.asarray(profile.get("center_times_s", np.zeros(0, dtype=float)), dtype=float).ravel()
    return center_times * float(fs)


def _profile_support_end_sample_exclusive(profile) -> float | None:
    value = profile.get("support_end_sample_exclusive")
    if value is None:
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return parsed if np.isfinite(parsed) and parsed >= 0.0 else None


def _profile_support_samples(profile, value_count: int, centers: np.ndarray) -> tuple[float, float]:
    explicit_end = _profile_support_end_sample_exclusive(profile)

    def _end_or_explicit(natural_end: float) -> float:
        return float(explicit_end) if explicit_end is not None else float(natural_end)

    rev_starts = np.asarray(profile.get("rev_starts", np.zeros(0, dtype=float)), dtype=float).ravel()
    rev_ends = np.asarray(profile.get("rev_ends", np.zeros(0, dtype=float)), dtype=float).ravel()
    if rev_starts.size == value_count and rev_ends.size == value_count and value_count > 0:
        finite = np.isfinite(rev_starts) & np.isfinite(rev_ends)
        if np.any(finite):
            return float(np.min(rev_starts[finite])), _end_or_explicit(np.max(rev_ends[finite]))

    wrap_samples = np.asarray(profile.get("wrap_samples", np.zeros(0, dtype=float)), dtype=float).ravel()
    if wrap_samples.size >= 2:
        finite_wraps = wrap_samples[np.isfinite(wrap_samples)]
        if finite_wraps.size >= 2:
            return float(np.min(finite_wraps)), _end_or_explicit(np.max(finite_wraps))

    finite_centers = np.asarray(centers, dtype=float)
    finite_centers = finite_centers[np.isfinite(finite_centers)]
    if finite_centers.size:
        return float(finite_centers[0]), _end_or_explicit(finite_centers[-1])
    return 0.0, -1.0


def interpolate_tooth_frequency_profile(
    profile,
    key,
    sample_positions,
    *,
    fs=None,
    fallback_hz=0.0,
    out_of_profile_hz=0.0,
):
    """
    Interpolate a tooth-frequency profile at sample positions.

    Missing profiles fall back to metadata.  Existing encoder profiles are only
    valid over the revolution support they actually cover; values before the
    first detected revolution and after the last detected revolution are filled
    with ``out_of_profile_hz`` instead of holding the nearest edge value.
    """

    positions = np.asarray(sample_positions, dtype=float).ravel()
    if positions.size == 0:
        return np.zeros(0, dtype=float)

    fallback_value = float(fallback_hz) if fallback_hz is not None else 0.0
    if not profile:
        return np.full(positions.shape, fallback_value, dtype=float)

    centers = _profile_center_samples(profile, fs=fs)
    values = np.asarray(profile.get(key, np.zeros(0, dtype=float)), dtype=float).ravel()
    if centers.size == 0 or values.size != centers.size:
        return np.full(positions.shape, fallback_value, dtype=float)

    finite = np.isfinite(centers) & np.isfinite(values)
    if not np.any(finite):
        return np.full(positions.shape, fallback_value, dtype=float)

    centers = centers[finite]
    values = values[finite]
    order = np.argsort(centers)
    centers = centers[order]
    values = values[order]

    unique_centers, unique_indices = np.unique(centers, return_index=True)
    centers = unique_centers
    values = values[unique_indices]

    support_start, support_end = _profile_support_samples(profile, int(values.size), centers)
    explicit_support_end = _profile_support_end_sample_exclusive(profile)
    if explicit_support_end is None:
        in_support = (positions >= float(support_start)) & (positions <= float(support_end))
    else:
        in_support = (positions >= float(support_start)) & (positions < float(support_end))
    result = np.full(positions.shape, float(out_of_profile_hz), dtype=float)
    if not np.any(in_support):
        return result

    # A physical reversal passes through zero speed.  The angle profile records
    # only complete revolutions on either side, so add the locally detected
    # stop-and-turn sample as a zero anchor instead of interpolating directly
    # between two non-zero revolution estimates.
    if key in {"rotation_hz", "tooth_hz"}:
        direction_changes = np.asarray(
            profile.get("direction_change_samples", np.zeros(0, dtype=float)),
            dtype=float,
        ).ravel()
        direction_changes = direction_changes[np.isfinite(direction_changes)]
        direction_changes = direction_changes[
            (direction_changes >= float(support_start))
            & (direction_changes <= float(support_end))
        ]
        for direction_change in direction_changes:
            matching_center = centers == float(direction_change)
            if np.any(matching_center):
                values[matching_center] = 0.0
            else:
                centers = np.append(centers, float(direction_change))
                values = np.append(values, 0.0)

    # A trailing stall gives the profile a physically known zero-speed anchor.
    # Interpolating toward it avoids holding the final complete-revolution RPM
    # constant throughout an incomplete coast-down revolution.
    if explicit_support_end is not None and float(explicit_support_end) > float(centers[-1]):
        centers = np.append(centers, float(explicit_support_end))
        values = np.append(values, 0.0)

    if centers.size > 1:
        order = np.argsort(centers)
        centers = centers[order]
        values = values[order]

    if centers.size == 1:
        result[in_support] = float(values[0])
    else:
        result[in_support] = np.interp(
            positions[in_support],
            centers,
            values,
            left=float(values[0]),
            right=float(values[-1]),
        )
    return result.astype(float, copy=False)


def build_rpm_batch_ranges(length, fs, rpm, number_of_revolutions_per_batch=4):
    n_samples = int(max(0, length))
    if n_samples == 0:
        return []

    if rpm is not None and rpm > 0 and fs is not None and fs > 0:
        samples_per_batch = int(float(fs) * 60.0 / float(rpm) * number_of_revolutions_per_batch)
    elif fs is not None and fs > 0:
        samples_per_batch = int(float(fs) * 0.2)
    else:
        samples_per_batch = n_samples

    samples_per_batch = max(1, samples_per_batch)
    ranges = []
    for start in range(0, n_samples, samples_per_batch):
        end = min(start + samples_per_batch, n_samples)
        if end > start:
            ranges.append((int(start), int(end)))
    return ranges


def _build_batch_ranges_from_angles(
    angles,
    number_of_revolutions_per_batch=4,
    terminal_stall_start_sample=None,
):
    """
    Build encoder-aligned batch ranges on revolution-start boundaries.

    A modulo crossing in either direction marks the following sample as the
    start of a revolution.  Four-revolution grouping restarts at a direction
    change, so one batch never combines forward and reverse motion.  Crossings
    in a detected terminal stall are ignored; this prevents a later acquisition
    reset from creating a false rotating batch.
    """
    wrapped_angles = np.asarray(angles, dtype=float).ravel()
    if len(wrapped_angles) < 2:
        return [], 0

    wrap_indices, wrap_directions = _angle_wrap_indices_and_directions(
        wrapped_angles
    )
    if wrap_indices.size == 0:
        return [], 0
    revolution_starts = wrap_indices + 1
    valid_starts = revolution_starts < len(wrapped_angles)
    if terminal_stall_start_sample is not None:
        try:
            stall_start = int(terminal_stall_start_sample)
        except (TypeError, ValueError, OverflowError):
            stall_start = -1
        if stall_start >= 0:
            valid_starts &= revolution_starts < stall_start
    revolution_starts = revolution_starts[valid_starts]
    wrap_directions = wrap_directions[valid_starts]
    if revolution_starts.size == 0:
        return [], 0
    first_revolution_start = int(revolution_starts[0])

    try:
        revolutions = int(number_of_revolutions_per_batch)
        is_integral = float(number_of_revolutions_per_batch) == float(revolutions)
    except (TypeError, ValueError, OverflowError):
        revolutions = 0
        is_integral = False

    # Invalid/non-integral batch sizes cannot describe a revolution batch.
    # Keep them safe and deterministic by returning one remainder range.
    split_points: list[np.ndarray] = []
    if is_integral and revolutions > 0:
        direction_change_samples = _angle_direction_change_samples(
            wrapped_angles,
            wrap_indices[valid_starts],
            wrap_directions,
        )
        if direction_change_samples.size:
            split_points.append(direction_change_samples)
        run_starts = np.concatenate(
            (
                np.asarray([0], dtype=np.int64),
                np.flatnonzero(wrap_directions[1:] != wrap_directions[:-1]) + 1,
            )
        )
        run_ends = np.concatenate(
            (run_starts[1:], np.asarray([revolution_starts.size], dtype=np.int64))
        )
        for run_number, (start, end) in enumerate(zip(run_starts, run_ends)):
            directional_starts = revolution_starts[int(start) : int(end)]
            if run_number > 0 and directional_starts.size:
                # Close the incomplete batch from the previous direction and
                # start a fresh four-revolution group at this crossing.
                split_points.append(directional_starts[:1])
            directional_splits = directional_starts[
                revolutions::revolutions
            ]
            if directional_splits.size:
                split_points.append(directional_splits)
    if split_points:
        split_points_array = np.concatenate(split_points).astype(
            np.int64,
            copy=False,
        )
    else:
        split_points_array = np.zeros(0, dtype=np.int64)
    boundaries = np.concatenate(
        (
            np.asarray([first_revolution_start], dtype=np.int64),
            split_points_array,
            np.asarray([len(wrapped_angles)], dtype=np.int64),
        )
    )
    boundaries = np.unique(boundaries)
    batch_ranges = [
        (int(start), int(end))
        for start, end in zip(boundaries[:-1], boundaries[1:])
        if end > start
    ]
    return batch_ranges, first_revolution_start


_MIN_TERMINAL_ENCODER_STALL_SECONDS = 0.25


def _find_terminal_encoder_stall_start(
    encoder_signal,
    fs,
    *,
    min_stall_seconds: float = _MIN_TERMINAL_ENCODER_STALL_SECONDS,
):
    """Return the first sample of a trailing stationary encoder section.

    The raw encoder is used instead of wrapped angles so a later acquisition
    reset to zero is not mistaken for renewed spindle rotation.  Any meaningful
    change, positive or negative, counts as motion.  Consequently, an intentional
    spindle reversal remains part of the rotating section instead of being
    mistaken for a stall.

    A short minimum duration avoids creating a nearly empty terminal batch when
    a recording happens to end between two encoder increments.
    """

    values = np.asarray(encoder_signal, dtype=float).ravel()
    if values.size < 2:
        return None

    differences = np.diff(values)
    finite = np.isfinite(differences)
    if not np.any(finite):
        return None

    finite_differences = differences[finite]
    finite_values = values[np.isfinite(values)]
    value_scale = float(np.max(np.abs(finite_values))) if finite_values.size else 1.0
    numerical_tolerance = np.finfo(float).eps * max(1.0, value_scale) * 32.0
    changed = finite_differences[np.abs(finite_differences) > numerical_tolerance]
    if changed.size == 0:
        return None

    typical_step = float(np.median(np.abs(changed)))
    step_tolerance = max(
        numerical_tolerance,
        typical_step * 1e-6,
    )
    movement_indices = np.flatnonzero(
        finite & (np.abs(differences) > step_tolerance)
    )
    if movement_indices.size == 0:
        return None

    if fs is not None and float(fs) > 0:
        min_stall_samples = max(2, int(round(float(fs) * float(min_stall_seconds))))
    else:
        min_stall_samples = 2

    # Some acquisition files append a single discontinuity to zero (or another
    # padding level) well after physical motion has stopped.  Ignore that final
    # jump when it is followed by a sufficiently long constant tail.  A real
    # reversal consists of repeated changes and therefore does not match this
    # isolated-reset pattern.
    last_movement = int(movement_indices[-1])
    reset_destination = last_movement + 1
    reset_tail_is_long = values.size - reset_destination >= min_stall_samples
    later_differences = differences[reset_destination:]
    later_finite = finite[reset_destination:]
    reset_tail_is_stationary = not np.any(
        later_finite & (np.abs(later_differences) > step_tolerance)
    )
    destination_value = values[reset_destination]
    destination_near_zero = bool(
        np.isfinite(destination_value)
        and abs(float(destination_value))
        <= max(numerical_tolerance, typical_step * 1e-2)
    )
    reset_is_large = bool(
        abs(float(differences[last_movement]))
        >= max(numerical_tolerance * 100.0, typical_step * 50.0)
    )
    if (
        movement_indices.size >= 2
        and reset_tail_is_long
        and reset_tail_is_stationary
        and (destination_near_zero or reset_is_large)
    ):
        movement_indices = movement_indices[:-1]

    if movement_indices.size == 0:
        return None

    # A difference at index i advances the encoder into sample i + 1.  That
    # destination sample is the first one after which no further physical motion
    # occurs.  A discarded padding reset does not move this boundary.
    stall_start = int(movement_indices[-1] + 1)
    if values.size - stall_start < min_stall_samples:
        return None
    return stall_start


def _split_batch_ranges_at_sample(batch_ranges, split_sample):
    """Split the batch containing ``split_sample`` while preserving continuity."""

    if split_sample is None:
        return list(batch_ranges)
    split = int(split_sample)
    result = []
    for start, end in batch_ranges:
        start = int(start)
        end = int(end)
        if start < split < end:
            result.extend(((start, split), (split, end)))
        else:
            result.append((start, end))
    return result


def build_angle_batch_plan(
    data,
    machine_name,
    filename,
    fs,
    rpm=None,
    sensor_factor=None,
    number_of_revolutions_per_batch=4,
    project_settings=None,
):
    """Build encoder-based batch ranges for the labeling stack."""
    arr = np.asarray(data)
    if arr.ndim == 2 and arr.shape[0] == 1 and arr.shape[1] >= 100:
        arr = arr.T

    if arr.ndim == 0:
        n_samples = 0
    elif arr.ndim == 1:
        n_samples = int(arr.shape[0])
    else:
        n_samples = int(arr.shape[0])

    if sensor_factor is None:
        sensor_factor = get_sensor_factor(machine_name, filename)
    wrapped_angles = None
    encoder_col = None
    angle_source = "rpm_fallback"

    if (
        has_usable_encoder_signal(
            arr,
            machine_name,
            project_settings=project_settings,
        )
        and sensor_factor is not None
        and float(sensor_factor) > 0
    ):
        encoder_col = arr[:, 0].astype(float)
        if len(encoder_col) >= 2 and np.std(encoder_col) > 1e-9:
            wrapped_angles = np.mod(encoder_col * float(sensor_factor), 360.0)
            angle_source = "encoder"

    if wrapped_angles is None and rpm is not None and rpm > 0 and fs is not None and fs > 0 and n_samples > 0:
        angle_increment = calculate_angle_increment_from_rpm(rpm, fs)
        wrapped_angles = np.mod(angle_increment * np.arange(n_samples, dtype=float), 360.0)
        angle_source = "reconstructed_rpm"

    terminal_encoder_stall_start = None
    if encoder_col is not None:
        terminal_encoder_stall_start = _find_terminal_encoder_stall_start(
            encoder_col,
            fs,
        )

    batch_ranges = []
    data_cut_length = 0
    if wrapped_angles is not None:
        batch_ranges, data_cut_length = _build_batch_ranges_from_angles(
            wrapped_angles,
            number_of_revolutions_per_batch=number_of_revolutions_per_batch,
            terminal_stall_start_sample=terminal_encoder_stall_start,
        )
        bisection = calculate_angle_bisection_points(wrapped_angles)
        if terminal_encoder_stall_start is not None:
            bisection[int(terminal_encoder_stall_start) :] = 0
    else:
        bisection = build_uniform_bisection(n_samples, fs, rpm)

    if not batch_ranges:
        batch_ranges = build_rpm_batch_ranges(
            n_samples,
            fs,
            rpm,
            number_of_revolutions_per_batch=number_of_revolutions_per_batch,
        )
        if angle_source == "encoder":
            angle_source = "encoder_rpm_batch_fallback"
        elif angle_source == "reconstructed_rpm":
            angle_source = "reconstructed_rpm_batch_fallback"

    if terminal_encoder_stall_start is not None and batch_ranges:
        batch_ranges = _split_batch_ranges_at_sample(
            batch_ranges,
            terminal_encoder_stall_start,
        )

    return {
        "batch_ranges": batch_ranges,
        "wrapped_angles": wrapped_angles,
        "full_bisection": bisection,
        "sensor_factor": sensor_factor,
        "source": angle_source,
        "data_cut_length": int(data_cut_length),
        "terminal_encoder_stall_start": terminal_encoder_stall_start,
    }


def extract_signal_axes(data):
    """Return the X, Y, and Z arrays from the common measurement layout."""
    values = np.asarray(data, dtype=float)
    if values.ndim == 1 or (values.ndim == 2 and 1 in values.shape):
        return values.ravel(), None, None

    def optional_axis(column):
        if values.shape[1] <= column:
            return None
        axis = values[:, column]
        return axis if not np.isnan(axis).all() else None

    return values[:, 1], optional_axis(2), optional_axis(3)


def load_data_safe(file_path, machine_name=None, *, project_key=None, project_settings=None):
    if not os.path.isfile(file_path):
        return None
    try:
        if str(file_path).lower().endswith(".csv"):
            result = load_csv_measurement(
                file_path,
                machine_name=machine_name,
                project_key=project_key,
            )
            _CSV_IMPORT_METADATA_CACHE[(os.path.abspath(file_path), machine_name, project_key)] = {
                "sample_rate": result.sample_rate_hz,
                "sample_rate_source": result.sample_rate_source,
                "csv_import_profile": result.profile,
                "dataset_origin": "csv_import",
            }
            return result.data
        settings = project_settings or {}
        return load_mat_measurement(
            file_path,
            columns=settings.get("mat_columns"),
            uses_encoder=settings.get("uses_encoder_column"),
        )
    except Exception as exc:
        logger.exception("Failed to load measurement %s: %s", file_path, exc)
        return None


def _csv_metadata_defaults(file_path, machine_name, *, project_key=None):
    if not is_likely_measurement_csv_path(file_path):
        return {}
    cached = _CSV_IMPORT_METADATA_CACHE.get((os.path.abspath(file_path), machine_name, project_key))
    if isinstance(cached, dict):
        return dict(cached)
    try:
        sample_rate, sample_rate_source, profile = estimate_csv_sample_rate(
            file_path,
            machine_name=machine_name,
            project_key=project_key,
        )
    except Exception:
        logger.debug("Could not infer CSV sampling metadata for %s", file_path, exc_info=True)
        return {}
    result = {
        "sample_rate": sample_rate,
        "sample_rate_source": sample_rate_source,
        "csv_import_profile": profile,
        "dataset_origin": "csv_import",
    }
    _CSV_IMPORT_METADATA_CACHE[(os.path.abspath(file_path), machine_name, project_key)] = result
    return dict(result)

def _project_config(file_path, identity):
    if identity is None:
        return None
    try:
        project_dir = Path(file_path).expanduser().resolve(strict=False).parent.parent
    except (OSError, ValueError):
        return None
    return load_project_machine_config(project_dir)


def _project_machine_settings(config, identity):
    if identity is None or not isinstance(config, dict):
        return {}
    settings = (config.get("machines") or {}).get(identity.machine_name)
    return dict(settings) if isinstance(settings, dict) else {}


def _apply_project_identity_metadata(
    meta,
    identity,
    project_settings,
    *,
    project_config=None,
):
    if identity is None:
        return meta
    meta.update(
        {
            "project_key": identity.project_key,
            "project_name": identity.project_name,
            "project_id": (
                str(project_config.get("project_id") or "") or None
                if isinstance(project_config, dict)
                else None
            ),
            "project_machine_key": project_machine_scope(
                (
                    project_config.get("project_id")
                    if isinstance(project_config, dict)
                    else None
                )
                or identity.project_key,
                identity.machine_name,
            ),
            "machine": identity.machine_name,
            "machine_source": "Project machine folder",
            "project_machine_settings": dict(project_settings),
        }
    )
    frequencies = project_settings.get("frf_frequencies_hz")
    if frequencies:
        meta["frf_frequencies_hz"] = list(frequencies)
    return meta


def _project_measurement_settings(project_settings, filename):
    overrides = (
        project_settings.get("measurement_overrides")
        if isinstance(project_settings, dict)
        else None
    )
    if not isinstance(overrides, dict):
        return {}
    candidates = (
        os.path.basename(str(filename or "")),
        os.path.splitext(os.path.basename(str(filename or "")))[0],
    )
    for candidate in candidates:
        values = overrides.get(candidate)
        if isinstance(values, dict):
            return dict(values)
    return {}


def parse_metadata_from_filename(file_path, *, data_dir=None):
    identity = project_machine_identity_from_path(file_path, data_dir=data_dir)
    project_config = _project_config(file_path, identity)
    project_settings = _project_machine_settings(project_config, identity)
    filename = os.path.basename(file_path)
    machine = identity.machine_name if identity is not None else "Unknown"
    machine_source = "Project machine folder" if identity is not None else None

    project_key = (
        str(project_config.get("project_id") or "") or identity.project_key
        if identity is not None and isinstance(project_config, dict)
        else identity.project_key
        if identity is not None
        else None
    )
    machine_defaults = get_machine_defaults(
        machine,
        project_key=project_key,
        project_settings=project_settings,
    )
    measurement_settings = _project_measurement_settings(
        project_settings,
        filename,
    )
    machine_defaults.update(measurement_settings)
    machine_rpm = machine_defaults.get("rpm")
    machine_num_teeth = machine_defaults.get("num_teeth")
    machine_sample_rate = machine_defaults.get("sample_rate")
    machine_sensor_factor = machine_defaults.get("sensor_factor")
    portable_defaults = project_settings.get("defaults") or {}
    portable_fields = set(portable_defaults).union(measurement_settings)
    meta = {
        "rpm": float(machine_rpm) if machine_rpm is not None else None,
        "rpm_source": "Machine default" if machine_rpm is not None else None,
        "ap": None,
        "ap_source": None,
        "machine": machine,
        "num_teeth": int(machine_num_teeth) if machine_num_teeth is not None else None,
        "filename": filename,
    }
    if machine_sample_rate is not None:
        meta["sample_rate"] = float(machine_sample_rate)
        meta["sample_rate_source"] = (
            "Project machine configuration"
            if "sample_rate" in portable_fields
            else "Machine default"
        )
    if machine_sensor_factor is not None:
        meta["sensor_factor"] = float(machine_sensor_factor)
        meta["sensor_factor_source"] = (
            "Project machine configuration"
            if "sensor_factor" in portable_fields
            else "Machine default"
        )
    if machine_num_teeth is not None:
        meta["teeth_source"] = (
            "Project machine configuration"
            if "num_teeth" in portable_fields
            else "Machine default"
        )
    if machine_rpm is not None:
        meta["rpm_source"] = (
            "Project machine configuration"
            if "rpm" in portable_fields
            else "Machine default"
        )
    if machine_source:
        meta["machine_source"] = machine_source
    _apply_project_identity_metadata(
        meta,
        identity,
        project_settings,
        project_config=project_config,
    )

    if str(file_path).lower().endswith(".mat") and os.path.isfile(file_path):
        try:
            fields = read_mat_metadata(file_path)
        except Exception:
            # The actual loader will report malformed or unsupported files.
            logger.debug("MAT metadata unavailable for %s", file_path, exc_info=True)
        else:
            for field, value in fields.items():
                if field not in measurement_settings:
                    source_field = "teeth_source" if field == "num_teeth" else f"{field}_source"
                    meta[field] = value
                    meta[source_field] = "MAT metadata"
    if str(file_path).lower().endswith(".csv"):
        csv_defaults = _csv_metadata_defaults(
            file_path,
            machine,
            project_key=project_key,
        )
        if csv_defaults.get("sample_rate") and "sample_rate" not in measurement_settings:
            meta["sample_rate"] = float(csv_defaults["sample_rate"])
            meta["sample_rate_source"] = csv_defaults.get("sample_rate_source") or "CSV import"
        if csv_defaults.get("dataset_origin"):
            meta["dataset_origin"] = csv_defaults.get("dataset_origin")
        if csv_defaults.get("csv_import_profile"):
            meta["csv_import_profile"] = csv_defaults.get("csv_import_profile")

    if "rpm" not in measurement_settings and meta["rpm_source"] != "MAT metadata":
        rpm_match = re.search(
            r"(?:^|[_ -])(?:n_|rpm[_ -]?)(\d{2,6})(?=[_ .-]|$)|"
            r"(?:^|[_ -])(\d{2,6})\s*rpm(?=[_ .-]|$)",
            filename,
            re.IGNORECASE,
        )
        if rpm_match:
            meta["rpm"] = int(rpm_match.group(1) or rpm_match.group(2))
            meta["rpm_source"] = "Filename"

    ap_match = re.search(r"(?:^|[_ -])ap[:_]?(\d+[.,]?\d*)", filename, re.IGNORECASE)
    if ap_match:
        meta["ap"] = float(ap_match.group(1).replace(",", "."))
        meta["ap_source"] = "Filename"
    return meta

