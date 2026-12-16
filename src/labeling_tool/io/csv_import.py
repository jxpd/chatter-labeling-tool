# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Generic CSV measurement import profiles."""

from __future__ import annotations

from dataclasses import dataclass
import csv
import json
import math
import os
from pathlib import Path
import re
from typing import Any

import numpy as np
import pandas as pd

from labeling_tool.io.signal_columns import assemble_signal_columns
from labeling_tool.atomic_io import atomic_write_json
from labeling_tool.runtime_config import get_user_config_override_path
from labeling_tool.services.machine_identity import (
    machine_scope_lookup_keys,
    project_machine_scope,
)


CSV_IMPORT_PROFILES_FILENAME = "csv_import_profiles.json"
NO_COLUMN = ""
SUPPORTED_TIME_UNITS = ("s", "ms", "us", "ns", "index")
DEFAULT_DELIMITERS = (",", ";", "\t")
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


class CsvImportError(RuntimeError):
    """Raised when a CSV file cannot be interpreted as a measurement."""


@dataclass(frozen=True)
class CsvPreview:
    file_path: str
    delimiter: str
    has_header: bool
    columns: tuple[str, ...]
    rows: tuple[tuple[str, ...], ...]


@dataclass(frozen=True)
class CsvMeasurementLoad:
    data: np.ndarray
    sample_rate_hz: float | None
    sample_rate_source: str | None
    profile: dict[str, Any]


def is_likely_measurement_csv_path(path: str | os.PathLike) -> bool:
    """Return whether a CSV filename should be treated as a measurement candidate."""

    candidate = Path(path)
    if candidate.suffix.lower() != ".csv":
        return False
    name = candidate.name.lower()
    if name.startswith("."):
        return False
    if name in IGNORED_MEASUREMENT_CSV_NAMES:
        return False
    return not any(name.startswith(prefix) for prefix in LEGACY_LABEL_CSV_PREFIXES)


def _normalize_machine_key(value: object) -> str:
    text = str(value or "").strip().lower()
    return "".join(ch for ch in text if ch.isalnum())


def _normalize_column_name(value: object) -> str:
    text = str(value or "").strip().lower()
    text = text.replace("µ", "u")
    return re.sub(r"[^a-z0-9]+", "", text)


def _profile_path() -> str:
    return get_user_config_override_path(CSV_IMPORT_PROFILES_FILENAME)


def load_csv_import_profiles() -> dict[str, Any]:
    path = _profile_path()
    if not os.path.exists(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError, TypeError):
        return {}
    return data if isinstance(data, dict) else {}


def save_csv_import_profiles(payload: dict[str, Any]) -> None:
    atomic_write_json(_profile_path(), payload, indent=2, ensure_ascii=True, trailing_newline=True)


def _normalize_optional_column(value: object) -> str:
    if value in (None, NO_COLUMN):
        return NO_COLUMN
    return str(value).strip()


def normalize_csv_import_profile(profile: dict[str, Any] | None) -> dict[str, Any]:
    raw = dict(profile or {})
    delimiter = str(raw.get("delimiter") or ",")
    if delimiter == "\\t":
        delimiter = "\t"
    if delimiter not in DEFAULT_DELIMITERS:
        delimiter = delimiter[:1] or ","
    time_unit = str(raw.get("time_unit") or "s").strip().lower()
    if time_unit not in SUPPORTED_TIME_UNITS:
        time_unit = "s"
    sample_rate = raw.get("sample_rate_hz")
    try:
        sample_rate_hz = float(sample_rate) if sample_rate not in (None, "") else None
    except (TypeError, ValueError):
        sample_rate_hz = None
    if sample_rate_hz is not None and (not math.isfinite(sample_rate_hz) or sample_rate_hz <= 0):
        sample_rate_hz = None
    try:
        header_row = max(0, int(raw.get("header_row", 0) or 0))
    except (TypeError, ValueError):
        header_row = 0
    return {
        "version": 1,
        "delimiter": delimiter,
        "decimal": "," if str(raw.get("decimal") or ".").strip() == "," else ".",
        "header_row": header_row,
        "has_header": bool(raw.get("has_header", True)),
        "time_column": _normalize_optional_column(raw.get("time_column")),
        "time_unit": time_unit,
        "sample_rate_hz": sample_rate_hz,
        "x_column": _normalize_optional_column(raw.get("x_column")),
        "y_column": _normalize_optional_column(raw.get("y_column")),
        "z_column": _normalize_optional_column(raw.get("z_column")),
        "encoder_column": _normalize_optional_column(raw.get("encoder_column")),
        "encoder_unit": str(raw.get("encoder_unit") or "deg").strip().lower(),
    }


def save_csv_import_profile_for_machine(
    machine_name: str,
    profile: dict[str, Any],
    *,
    project_key: str | None = None,
) -> dict[str, Any]:
    profiles = load_csv_import_profiles()
    normalized = normalize_csv_import_profile(profile)
    machine_key = project_machine_scope(project_key, machine_name)
    if not machine_key:
        machine_key = str(machine_name or "Unknown").strip() or "Unknown"
    profiles[machine_key] = normalized
    save_csv_import_profiles(profiles)
    return normalized


def get_csv_import_profile_for_machine(
    machine_name: str | None,
    *,
    project_key: str | None = None,
) -> dict[str, Any] | None:
    profiles = load_csv_import_profiles()
    if not isinstance(profiles, dict):
        return None
    for lookup_key in machine_scope_lookup_keys(project_key, machine_name):
        value = profiles.get(lookup_key)
        if isinstance(value, dict):
            return normalize_csv_import_profile(value)
    if machine_name and machine_name in profiles and isinstance(profiles[machine_name], dict):
        return normalize_csv_import_profile(profiles[machine_name])
    needle = _normalize_machine_key(machine_name)
    if not needle:
        return None
    for key, value in profiles.items():
        if _normalize_machine_key(key) == needle and isinstance(value, dict):
            return normalize_csv_import_profile(value)
    return None


def _read_sample_text(file_path: str | os.PathLike, max_bytes: int = 16384) -> str:
    with open(file_path, "rb") as handle:
        data = handle.read(max_bytes)
    return data.decode("utf-8-sig", errors="replace")


def _detect_delimiter(text: str) -> str:
    sample = "\n".join(line for line in text.splitlines()[:20] if line.strip())
    if sample:
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=",;\t")
            if dialect.delimiter in DEFAULT_DELIMITERS:
                return dialect.delimiter
        except csv.Error:
            pass
    first = next((line for line in text.splitlines() if line.strip()), "")
    counts = {delimiter: first.count(delimiter) for delimiter in DEFAULT_DELIMITERS}
    return max(counts, key=counts.get) if any(counts.values()) else ","


def _looks_numeric(value: str) -> bool:
    text = str(value or "").strip().replace(",", ".")
    if not text:
        return False
    try:
        float(text)
        return True
    except ValueError:
        return False


def inspect_csv_file(file_path: str | os.PathLike) -> CsvPreview:
    text = _read_sample_text(file_path)
    delimiter = _detect_delimiter(text)
    rows: list[tuple[str, ...]] = []
    reader = csv.reader(text.splitlines(), delimiter=delimiter)
    for row in reader:
        if not row or not any(str(cell).strip() for cell in row):
            continue
        rows.append(tuple(str(cell).strip() for cell in row))
        if len(rows) >= 6:
            break
    if not rows:
        raise CsvImportError(f"CSV file has no readable rows: {file_path}")
    first = rows[0]
    has_header = not all(_looks_numeric(cell) for cell in first)
    if has_header:
        columns = first
        data_rows = tuple(rows[1:])
    else:
        columns = tuple(f"column_{idx + 1}" for idx in range(len(first)))
        data_rows = tuple(rows)
    return CsvPreview(
        file_path=str(file_path),
        delimiter=delimiter,
        has_header=has_header,
        columns=tuple(columns),
        rows=data_rows,
    )


def _candidate_score(normalized: str, axis: str) -> int:
    exact = {
        axis,
        f"{axis}a",
        f"a{axis}",
        f"acc{axis}",
        f"accel{axis}",
        f"acceleration{axis}",
        f"{axis}acc",
        f"{axis}axis",
        f"signal{axis}",
        f"vibration{axis}",
    }
    if normalized in exact:
        return 100
    if normalized.endswith(axis) and any(token in normalized for token in ("acc", "signal", "vib", "axis")):
        return 80
    if normalized.startswith(axis) and len(normalized) <= 4:
        return 60
    return 0


def _pick_axis(columns: tuple[str, ...], axis: str) -> str:
    scored = [
        (_candidate_score(_normalize_column_name(column), axis), column)
        for column in columns
    ]
    scored = [item for item in scored if item[0] > 0]
    if not scored:
        return NO_COLUMN
    scored.sort(key=lambda item: item[0], reverse=True)
    return str(scored[0][1])


def _pick_time_column(columns: tuple[str, ...]) -> tuple[str, str]:
    for column in columns:
        normalized = _normalize_column_name(column)
        if normalized in {"timeus", "timestampus", "tus"} or normalized.endswith("timeus"):
            return str(column), "us"
        if normalized in {"timems", "timestampms", "tms"} or normalized.endswith("timems"):
            return str(column), "ms"
        if normalized in {"timens", "timestampns", "tns"} or normalized.endswith("timens"):
            return str(column), "ns"
    for column in columns:
        normalized = _normalize_column_name(column)
        if normalized in {"time", "timestamp", "t", "times", "seconds", "sec"}:
            return str(column), "s"
        if normalized in {"index", "idx", "sample", "samplenumber"}:
            return str(column), "index"
    return NO_COLUMN, "s"


def _pick_encoder_column(columns: tuple[str, ...], used: set[str]) -> str:
    for column in columns:
        if str(column) in used:
            continue
        normalized = _normalize_column_name(column)
        if normalized in {"encoder", "encoderangle", "angle", "spindleangle", "caxis", "rotaryangle"}:
            return str(column)
    return NO_COLUMN


def infer_csv_import_profile(file_path: str | os.PathLike, machine_name: str | None = None) -> dict[str, Any]:
    preview = inspect_csv_file(file_path)
    columns = preview.columns
    time_column, time_unit = _pick_time_column(columns)
    x_column = _pick_axis(columns, "x")
    y_column = _pick_axis(columns, "y")
    z_column = _pick_axis(columns, "z")

    used = {value for value in (time_column, x_column, y_column, z_column) if value}
    encoder_column = _pick_encoder_column(columns, used)
    if x_column == NO_COLUMN:
        available = [column for column in columns if column not in {time_column, encoder_column}]
        x_column, y_column, z_column = (available + [NO_COLUMN] * 3)[:3]
    return normalize_csv_import_profile(
        {
            "delimiter": preview.delimiter,
            "decimal": "," if preview.delimiter != "," and _sample_uses_decimal_comma(preview.rows) else ".",
            "header_row": 0,
            "has_header": preview.has_header,
            "time_column": time_column,
            "time_unit": time_unit,
            "x_column": x_column,
            "y_column": y_column,
            "z_column": z_column,
            "encoder_column": encoder_column,
        }
    )


def _sample_uses_decimal_comma(rows: tuple[tuple[str, ...], ...]) -> bool:
    comma_decimal = 0
    dot_decimal = 0
    for row in rows[:5]:
        for value in row[:8]:
            text = str(value).strip()
            if re.fullmatch(r"[-+]?\d+,\d+(?:[eE][-+]?\d+)?", text):
                comma_decimal += 1
            if re.fullmatch(r"[-+]?\d+\.\d+(?:[eE][-+]?\d+)?", text):
                dot_decimal += 1
    return comma_decimal > dot_decimal


def _columns_match(profile: dict[str, Any], preview: CsvPreview) -> bool:
    available = {str(column) for column in preview.columns}
    for key in ("x_column", "y_column", "z_column", "time_column", "encoder_column"):
        value = str(profile.get(key) or "")
        if value and value not in available:
            return False
    return bool(profile.get("x_column"))


def resolve_csv_import_profile(
    file_path: str | os.PathLike,
    machine_name: str | None = None,
    *,
    prefer_saved: bool = True,
    project_key: str | None = None,
) -> dict[str, Any]:
    preview = inspect_csv_file(file_path)
    if prefer_saved:
        saved = get_csv_import_profile_for_machine(
            machine_name,
            project_key=project_key,
        )
        if saved is not None and _columns_match(saved, preview):
            return saved
    return infer_csv_import_profile(file_path, machine_name=machine_name)


def has_usable_saved_csv_import_profile(
    file_path: str | os.PathLike,
    machine_name: str | None = None,
    *,
    project_key: str | None = None,
) -> bool:
    try:
        preview = inspect_csv_file(file_path)
    except CsvImportError:
        return False
    saved = get_csv_import_profile_for_machine(
        machine_name,
        project_key=project_key,
    )
    return saved is not None and _columns_match(saved, preview)


def _read_dataframe(
    file_path: str | os.PathLike,
    profile: dict[str, Any],
    *,
    nrows: int | None = None,
) -> pd.DataFrame:
    header = int(profile.get("header_row", 0)) if profile.get("has_header", True) else None
    read_kwargs = {
        "sep": str(profile.get("delimiter") or ","),
        "decimal": str(profile.get("decimal") or "."),
        "header": header,
        "nrows": nrows,
    }
    try:
        # All delimiters accepted by normalized import profiles are single
        # characters supported by pandas' substantially faster C parser.
        df = pd.read_csv(file_path, engine="c", **read_kwargs)
    except (pd.errors.ParserError, UnicodeDecodeError, ValueError):
        # Retain compatibility with irregular legacy files that only the more
        # permissive Python parser accepts.
        df = pd.read_csv(file_path, engine="python", **read_kwargs)
    if header is None:
        df.columns = [f"column_{idx + 1}" for idx in range(len(df.columns))]
    else:
        df.columns = [str(column).strip() for column in df.columns]
    return df


def _resolve_column(df: pd.DataFrame, column: object) -> str | None:
    if column in (None, NO_COLUMN):
        return None
    text = str(column).strip()
    if text in df.columns:
        return text
    normalized = _normalize_column_name(text)
    for candidate in df.columns:
        if _normalize_column_name(candidate) == normalized:
            return str(candidate)
    try:
        index = int(text)
    except (TypeError, ValueError):
        return None
    if 0 <= index < len(df.columns):
        return str(df.columns[index])
    if 1 <= index <= len(df.columns):
        return str(df.columns[index - 1])
    return None


def _numeric_series(df: pd.DataFrame, column: str | None) -> np.ndarray | None:
    if column is None:
        return None
    values = pd.to_numeric(df[column], errors="coerce").to_numpy(dtype=float)
    return values.reshape(-1)


def _sample_rate_from_time(values: np.ndarray | None, unit: str) -> tuple[float | None, str | None]:
    if values is None:
        return None, None
    unit = str(unit or "s").lower()
    if unit == "index":
        return None, None
    scale = {"s": 1.0, "ms": 1e-3, "us": 1e-6, "ns": 1e-9}.get(unit, 1.0)
    finite = values[np.isfinite(values)]
    if finite.size < 3:
        return None, None
    diffs = np.diff(finite)
    diffs = diffs[np.isfinite(diffs) & (diffs > 0)]
    if diffs.size == 0:
        return None, None
    median_dt = float(np.median(diffs)) * scale
    if median_dt <= 0 or not math.isfinite(median_dt):
        return None, None
    return float(1.0 / median_dt), f"CSV timestamp ({unit})"


def estimate_csv_sample_rate(
    file_path: str | os.PathLike,
    machine_name: str | None = None,
    profile: dict[str, Any] | None = None,
    *,
    max_rows: int = 5000,
    project_key: str | None = None,
) -> tuple[float | None, str | None, dict[str, Any]]:
    resolved = normalize_csv_import_profile(
        profile
        or resolve_csv_import_profile(
            file_path,
            machine_name=machine_name,
            project_key=project_key,
        )
    )
    if resolved.get("sample_rate_hz"):
        return float(resolved["sample_rate_hz"]), "CSV import profile", resolved
    df = _read_dataframe(file_path, resolved, nrows=max_rows)
    time_col = _resolve_column(df, resolved.get("time_column"))
    values = _numeric_series(df, time_col)
    sample_rate, source = _sample_rate_from_time(values, str(resolved.get("time_unit") or "s"))
    return sample_rate, source, resolved


def load_csv_measurement(
    file_path: str | os.PathLike,
    machine_name: str | None = None,
    profile: dict[str, Any] | None = None,
    *,
    project_key: str | None = None,
) -> CsvMeasurementLoad:
    resolved = normalize_csv_import_profile(
        profile
        or resolve_csv_import_profile(
            file_path,
            machine_name=machine_name,
            project_key=project_key,
        )
    )
    if not resolved.get("x_column"):
        raise CsvImportError(f"CSV import profile has no X signal column: {file_path}")
    df = _read_dataframe(file_path, resolved)
    x_col = _resolve_column(df, resolved.get("x_column"))
    if x_col is None:
        raise CsvImportError(f"CSV X column not found: {resolved.get('x_column')}")
    y_col = _resolve_column(df, resolved.get("y_column"))
    z_col = _resolve_column(df, resolved.get("z_column"))
    time_col = _resolve_column(df, resolved.get("time_column"))
    encoder_col = _resolve_column(df, resolved.get("encoder_column"))

    x = _numeric_series(df, x_col)
    y = _numeric_series(df, y_col)
    z = _numeric_series(df, z_col)
    time_values = _numeric_series(df, time_col)
    encoder = _numeric_series(df, encoder_col)
    if x is None:
        raise CsvImportError(f"CSV X column is not numeric: {x_col}")

    columns = [x]
    optional = [arr for arr in (y, z) if arr is not None]
    n = min([len(arr) for arr in columns + optional] or [0])
    if n <= 0:
        raise CsvImportError(f"CSV file has no numeric signal samples: {file_path}")

    required = np.isfinite(x[:n])
    if y is not None:
        required &= np.isfinite(y[:n])
    if z is not None:
        required &= np.isfinite(z[:n])
    if encoder is not None:
        required &= np.isfinite(encoder[:n])
    if time_values is not None:
        required &= np.isfinite(time_values[:n])

    if not np.any(required):
        raise CsvImportError(f"CSV file has no finite mapped samples: {file_path}")

    x = x[:n][required]
    y = y[:n][required] if y is not None else None
    z = z[:n][required] if z is not None else None
    encoder = encoder[:n][required] if encoder is not None else None
    time_values = time_values[:n][required] if time_values is not None else None

    sample_rate = resolved.get("sample_rate_hz")
    sample_rate_source = "CSV import profile" if sample_rate else None
    if sample_rate is None:
        sample_rate, sample_rate_source = _sample_rate_from_time(
            time_values,
            str(resolved.get("time_unit") or "s"),
        )

    data = assemble_signal_columns(x, y=y, z=z, encoder=encoder)
    return CsvMeasurementLoad(
        data=data,
        sample_rate_hz=float(sample_rate) if sample_rate else None,
        sample_rate_source=sample_rate_source,
        profile=resolved,
    )
