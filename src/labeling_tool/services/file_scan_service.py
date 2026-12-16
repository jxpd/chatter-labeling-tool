# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

import json
import inspect
import os
import tempfile
from typing import Iterable

import numpy as np

from labeling_tool.core.data_utils import (
    build_angle_batch_plan,
    get_number_of_teeth,
    get_sample_rate,
    get_sensor_factor,
    get_spindle_speed,
    has_usable_encoder_signal,
    extract_signal_axes,
    load_data_safe,
    parse_metadata_from_filename,
)
from labeling_tool.io.annotation_json import (
    compute_file_sha256,
)
from labeling_tool.io.label_io import (
    compute_saved_label_stats,
    resolve_label_json_path,
)
from labeling_tool.runtime_config import (
    get_machine_metadata_defaults,
    get_min_valid_batches,
)
from labeling_tool.services.machine_identity import project_reference_from_metadata


RPM_SCAN_WINDOW_SEC = 0.2
RPM_SCAN_ACTIVITY_FRACTION = 0.2
RPM_SIGNIFICANT_CHANGE_PCT = 2.0
RPM_VARIABLE_RATIO_THRESHOLD = 1.05
RPM_NOMINAL_MISMATCH_SIGNIFICANT_PCT = 10.0
RPM_SCAN_EPS = 1e-12
RPM_CHANGE_HIGHLIGHT_COLOR = "#f8d7ff"
RPM_NOMINAL_MISMATCH_HIGHLIGHT_COLOR = "#ffe3bf"
SCAN_PROGRESS_UI_UPDATE_EVERY = 20
MIN_VALID_BATCHES = get_min_valid_batches()
SAMPLING_OBSERVABILITY_KEYS = (
    "samples_per_revolution",
    "samples_per_tooth",
    "nyquist_hz",
)


def load_scan_cache(cache_file: str) -> dict:
    if not os.path.exists(cache_file):
        return {}
    try:
        with open(cache_file, "r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError, TypeError):
        return {}
    return data if isinstance(data, dict) else {}


def save_scan_cache(cache_file: str, file_status_cache: dict) -> None:
    cache_dir = os.path.dirname(cache_file)
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            "w",
            dir=cache_dir or None,
            prefix=".scan_cache.",
            suffix=".tmp",
            delete=False,
            encoding="utf-8",
        ) as handle:
            json.dump(file_status_cache, handle, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
            tmp_path = handle.name
        os.replace(tmp_path, cache_file)
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


def scan_cache_key(file_path: str) -> str:
    return os.path.abspath(file_path)


def get_scan_cache_entry(file_status_cache: dict, file_path: str):
    key_abs = scan_cache_key(file_path)
    entry = file_status_cache.get(key_abs)
    if entry is not None:
        return entry
    return file_status_cache.get(os.path.basename(file_path))


def get_scan_source_sha256(entry: dict | None) -> str | None:
    """Return a normalized source checksum from one scan-cache entry."""

    value = entry.get("source_sha256") if isinstance(entry, dict) else None
    checksum = str(value or "").strip().lower()
    if len(checksum) != 64 or any(character not in "0123456789abcdef" for character in checksum):
        return None
    return checksum


def set_scan_cache_entry(file_status_cache: dict, file_path: str, entry: dict) -> None:
    file_status_cache[scan_cache_key(file_path)] = entry


def duplicate_hashes(file_status_cache: dict) -> set:
    """Return the content hashes shared by more than one scanned file."""
    counts: dict[str, int] = {}
    for entry in (file_status_cache or {}).values():
        digest = entry.get("source_sha256") if isinstance(entry, dict) else None
        if digest:
            counts[str(digest)] = counts.get(str(digest), 0) + 1
    return {digest for digest, count in counts.items() if count > 1}


def find_duplicate_groups(file_status_cache: dict) -> dict:
    """Map each shared content hash to the file paths that share it (>1 file)."""
    groups: dict[str, list[str]] = {}
    for key, entry in (file_status_cache or {}).items():
        digest = entry.get("source_sha256") if isinstance(entry, dict) else None
        if digest:
            groups.setdefault(str(digest), []).append(str(key))
    return {digest: paths for digest, paths in groups.items() if len(paths) > 1}


def get_cached_metadata(
    metadata_cache: dict,
    file_path: str,
    *,
    data_dir: str | None = None,
) -> dict:
    key = scan_cache_key(file_path)
    meta = metadata_cache.get(key)
    if meta is None:
        try:
            supports_data_dir = "data_dir" in inspect.signature(
                parse_metadata_from_filename
            ).parameters
        except (TypeError, ValueError):
            supports_data_dir = True
        if data_dir is not None and supports_data_dir:
            meta = parse_metadata_from_filename(file_path, data_dir=data_dir)
        else:
            meta = parse_metadata_from_filename(file_path)
        metadata_cache[key] = meta
    return meta


def get_cached_machine(
    metadata_cache: dict,
    machine_cache: dict,
    file_path: str,
    *,
    data_dir: str | None = None,
) -> str:
    key = scan_cache_key(file_path)
    machine = machine_cache.get(key)
    if machine is None:
        machine = get_cached_metadata(
            metadata_cache,
            file_path,
            data_dir=data_dir,
        ).get("machine", "Unknown")
        machine_cache[key] = machine
    return machine


def get_cached_label_stats(label_stats_cache: dict, json_path: str, label_ids: Iterable[int]) -> dict:
    if not json_path:
        json_path = ""
    cache_key = (json_path, tuple(str(label_id) for label_id in label_ids))
    try:
        mtime = os.path.getmtime(json_path)
    except OSError:
        mtime = None
    cached = label_stats_cache.get(cache_key)
    if cached is not None:
        cached_mtime, cached_stats = cached
        if cached_mtime == mtime:
            return cached_stats
    stats = compute_saved_label_stats(json_path, label_ids=label_ids)
    label_stats_cache[cache_key] = (mtime, stats)
    return stats


def is_scan_entry_too_short(entry: dict | None) -> bool:
    return (
        isinstance(entry, dict)
        and (
            bool(entry.get("too_short"))
            or str(entry.get("status") or "").strip().lower() == "short"
        )
    )


def _positive_float_or_none(value) -> float | None:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if value > 0 else None


def _positive_int_or_none(value) -> int | None:
    try:
        value = int(round(float(value)))
    except (TypeError, ValueError):
        return None
    return value if value > 0 else None


def calculate_sampling_observability(
    fs: float | None,
    rpm: float | None,
    num_teeth: int | None,
) -> dict[str, float | None]:
    """Calculate sampling-density metrics for spindle-synchronous interpretation.

    The returned values describe how much discrete information is available per
    physical machine event. They are intentionally simple and unit-transparent:

    * ``samples_per_revolution`` tells how many signal samples cover one spindle
      revolution. Orbit plots, bisection indicators, and revolution-normalized
      features become jagged or unstable when this value is low.
    * ``samples_per_tooth`` divides the same density by the cutter tooth count.
      It is useful for judging tooth-passing effects and tooth-synchronous
      harmonics across machines with different tools.
    * ``nyquist_hz`` is the highest representable frequency before aliasing for
      the sampled signal. It does not guarantee useful spectral resolution, but
      it is the hard upper bound for interpretable frequency content.
    """

    fs_value = _positive_float_or_none(fs)
    rpm_value = _positive_float_or_none(rpm)
    teeth_value = _positive_int_or_none(num_teeth)

    nyquist_hz = float(fs_value / 2.0) if fs_value is not None else None
    samples_per_revolution = None
    samples_per_tooth = None
    if fs_value is not None and rpm_value is not None:
        samples_per_revolution = float(fs_value * 60.0 / rpm_value)
        if teeth_value is not None:
            samples_per_tooth = float(samples_per_revolution / teeth_value)

    return {
        "samples_per_revolution": samples_per_revolution,
        "samples_per_tooth": samples_per_tooth,
        "nyquist_hz": nyquist_hz,
    }


def _sampling_rpm_from_entry(entry: dict) -> float | None:
    """Prefer encoder-derived RPM for sampling-density metrics when available."""

    if entry.get("rpm_encoder_ok"):
        rpm_encoder_mean = _positive_float_or_none(entry.get("rpm_encoder_mean"))
        if rpm_encoder_mean is not None:
            return rpm_encoder_mean
    return _positive_float_or_none(entry.get("rpm"))


def get_sampling_observability_for_scan_entry(
    file_path: str,
    machine_name: str | None,
    entry: dict | None,
) -> dict[str, float | None]:
    """Return sampling observability metrics for a scan-cache entry.

    New scan entries store the metrics directly. Older cache entries are
    reconstructed from their stored sampling rate, RPM, and the configured tooth
    count so that the Files page remains useful without forcing a rescan.
    Encoder-derived RPM is used when present because it reflects the actual
    measurement better than the nominal filename/config value.
    """

    if not isinstance(entry, dict):
        return {key: None for key in SAMPLING_OBSERVABILITY_KEYS}

    cached = {key: _positive_float_or_none(entry.get(key)) for key in SAMPLING_OBSERVABILITY_KEYS}
    if all(value is not None for value in cached.values()):
        return cached

    filename = os.path.basename(file_path)
    resolved_machine = str(machine_name or entry.get("machine") or "")
    num_teeth = _positive_int_or_none(entry.get("num_teeth"))
    if num_teeth is None:
        try:
            num_teeth = _positive_int_or_none(
                get_number_of_teeth(resolved_machine, filename, default_teeth=None)
            )
        except (TypeError, ValueError):
            num_teeth = None

    return calculate_sampling_observability(
        fs=entry.get("fs"),
        rpm=_sampling_rpm_from_entry(entry),
        num_teeth=num_teeth,
    )


def _format_sampling_count(value: float | None) -> str:
    value = _positive_float_or_none(value)
    return "-" if value is None else f"{value:.2f}"


def _format_sampling_frequency(value_hz: float | None) -> str:
    value_hz = _positive_float_or_none(value_hz)
    if value_hz is None:
        return "-"
    if value_hz >= 1000.0:
        return f"{value_hz / 1000.0:.2f} kHz"
    return f"{value_hz:.1f} Hz"


def estimate_rpm_change_percent(encoder_col, fs: float) -> dict:
    result = {
        "ok": False,
        "delta_pct": None,
        "trend_end_start": None,
        "ratio_95_5": None,
        "active_windows": 0,
        "significant": False,
        "error": None,
    }
    try:
        enc = np.asarray(encoder_col, dtype=float).ravel()
        if enc.size < 100:
            result["error"] = "Signal too short"
            return result
        if np.std(enc) < 1e-9:
            result["error"] = "Encoder nearly constant"
            return result

        diff_abs = np.abs(np.diff(enc))
        if diff_abs.size < 20:
            result["error"] = "Diff too short"
            return result

        win = max(20, int(round(float(fs) * RPM_SCAN_WINDOW_SEC)))
        n_windows = diff_abs.size // win
        if n_windows < 4:
            result["error"] = "Too few windows"
            return result

        meds = np.array(
            [np.median(diff_abs[i * win : (i + 1) * win]) for i in range(n_windows)],
            dtype=float,
        )
        p95_all = float(np.percentile(meds, 95))
        threshold = max(RPM_SCAN_EPS, RPM_SCAN_ACTIVITY_FRACTION * p95_all)
        active_idx = np.where(meds > threshold)[0]
        if active_idx.size < 4:
            result["error"] = "Too few active windows"
            return result

        active = meds[active_idx]
        edge_count = max(1, active_idx.size // 6)
        start_med = float(np.median(meds[active_idx[:edge_count]]))
        end_med = float(np.median(meds[active_idx[-edge_count:]]))
        trend = float((end_med + RPM_SCAN_EPS) / (start_med + RPM_SCAN_EPS))
        delta_pct = float((trend - 1.0) * 100.0)
        p05_active = float(np.percentile(active, 5))
        p95_active = float(np.percentile(active, 95))
        ratio_95_5 = float((p95_active + RPM_SCAN_EPS) / (p05_active + RPM_SCAN_EPS))

        result.update(
            {
                "ok": True,
                "delta_pct": delta_pct,
                "trend_end_start": trend,
                "ratio_95_5": ratio_95_5,
                "active_windows": int(active_idx.size),
                "significant": bool(abs(delta_pct) >= RPM_SIGNIFICANT_CHANGE_PCT),
            }
        )
    except Exception as exc:
        result["error"] = str(exc)
    return result


def estimate_encoder_rpm_from_bisection(full_bisection, fs: float) -> dict:
    result = {
        "ok": False,
        "rpm_mean": None,
        "rpm_median": None,
        "rpm_min": None,
        "rpm_max": None,
        "num_revs": 0,
        "error": None,
    }
    try:
        bis = np.asarray(full_bisection, dtype=int).ravel()
        if bis.size < 3 or fs is None or fs <= 0:
            result["error"] = "No usable bisection"
            return result
        starts = np.where(bis == 1)[0]
        if starts.size < 2:
            result["error"] = "Too few revolutions"
            return result
        rev_lengths = np.diff(starts).astype(float)
        rev_lengths = rev_lengths[rev_lengths > 0]
        if rev_lengths.size == 0:
            result["error"] = "No positive revolution lengths"
            return result
        rpm_values = (float(fs) / rev_lengths) * 60.0
        result.update(
            {
                "ok": True,
                "rpm_mean": float(np.mean(rpm_values)),
                "rpm_median": float(np.median(rpm_values)),
                "rpm_min": float(np.min(rpm_values)),
                "rpm_max": float(np.max(rpm_values)),
                "num_revs": int(rpm_values.size),
            }
        )
    except Exception as exc:
        result["error"] = str(exc)
    return result


def get_rpm_trend_symbol(entry) -> str:
    if not isinstance(entry, dict) or not entry.get("rpm_scan_ok"):
        return "?"

    ratio = entry.get("rpm_ratio_95_5")
    if ratio is not None and float(ratio) >= RPM_VARIABLE_RATIO_THRESHOLD:
        return "~"

    delta = entry.get("rpm_delta_pct_est")
    if delta is None:
        return "?"

    delta = float(delta)
    if delta >= RPM_SIGNIFICANT_CHANGE_PCT:
        return "/"
    if delta <= -RPM_SIGNIFICANT_CHANGE_PCT:
        return "\\"
    return "–"


def is_file_labeled(
    file_path: str,
    machine_name: str,
    output_dir: str | None = None,
    *,
    data_dir: str | None = None,
) -> bool:
    full_path = resolve_label_json_path(
        file_path,
        machine_name,
        output_dir=output_dir,
        data_dir=data_dir,
    )
    return os.path.exists(full_path)


def _extract_encoder_and_signal(data):
    arr = np.asarray(data)
    signal_x, _signal_y, _signal_z = extract_signal_axes(arr)
    has_encoder_slot = arr.ndim == 2 and arr.shape[0] > 1 and arr.shape[1] >= 2
    encoder = arr[:, 0].astype(float) if has_encoder_slot else np.zeros_like(signal_x)
    return encoder, signal_x


def build_scan_entry(
    filepath: str,
    metadata_cache: dict,
    machine_cache: dict,
    label_stats_cache: dict,
    output_dir: str | None = None,
    data_dir: str | None = None,
    label_ids: Iterable[int] | None = None,
) -> dict:
    filename = os.path.basename(filepath)
    meta = get_cached_metadata(metadata_cache, filepath, data_dir=data_dir)
    machine = meta.get("machine", "Unknown")
    project_reference = project_reference_from_metadata(meta)

    entry = {
        "status": "error",
        "len": 0,
        "fs": None,
        "rpm": None,
        "num_teeth": None,
        "sensor_factor": None,
        "samples_per_revolution": None,
        "samples_per_tooth": None,
        "nyquist_hz": None,
        "batches": 0,
        "duration": 0.0,
        "too_short": False,
        "metadata_missing": False,
        "missing_metadata": [],
        "machine": machine,
        "rpm_scan_ok": False,
        "rpm_delta_pct_est": None,
        "rpm_trend_end_start": None,
        "rpm_ratio_95_5": None,
        "rpm_active_windows": 0,
        "rpm_change_significant": False,
        "rpm_encoder_ok": False,
        "rpm_encoder_mean": None,
        "rpm_encoder_median": None,
        "rpm_encoder_min": None,
        "rpm_encoder_max": None,
        "rpm_nominal_delta_pct": None,
        "rpm_nominal_mismatch_significant": False,
        "label_stats": None,
        "source_sha256": None,
    }
    # Content hash: identical bytes -> same hash. Used to flag duplicate
    # measurement files and to match a file to a saved annotation (whose
    # source_checksum_sha256 is over the same bytes) even when renamed/copied.
    entry["source_sha256"] = compute_file_sha256(filepath)

    data = load_data_safe(
        filepath,
        machine_name=machine,
        project_key=project_reference,
        project_settings=meta.get("project_machine_settings"),
    )
    if data is None:
        entry["error"] = "Load error"
        return entry

    encoder_col, sig = _extract_encoder_and_signal(data)
    current_len = int(len(sig))

    fs = get_sample_rate(
        machine,
        filename,
        default_rate=meta.get("sample_rate"),
        default_source=meta.get("sample_rate_source", "Default"),
        project_key=project_reference,
        project_settings=meta.get("project_machine_settings"),
    )
    try:
        fs = float(fs) if fs is not None else None
    except (TypeError, ValueError):
        fs = None
    if fs is not None and fs <= 0:
        fs = None

    rpm = get_spindle_speed(
        machine,
        filename,
        default_rpm=meta.get("rpm"),
        default_source=meta.get("rpm_source", "Default"),
        project_key=project_reference,
        project_settings=meta.get("project_machine_settings"),
    )
    try:
        rpm = float(rpm)
    except (TypeError, ValueError):
        rpm = None
    if rpm is not None and rpm <= 0:
        rpm = None

    try:
        num_teeth = int(
            get_number_of_teeth(
                machine,
                filename,
                default_teeth=meta.get("num_teeth"),
                project_key=project_reference,
                project_settings=meta.get("project_machine_settings"),
            )
        )
    except (TypeError, ValueError):
        num_teeth = None

    sensor_factor = _positive_float_or_none(meta.get("sensor_factor"))
    if sensor_factor is None:
        sensor_factor = get_sensor_factor(
            machine,
            filename,
            project_key=project_reference,
            project_settings=meta.get("project_machine_settings"),
        )
    encoder_signal_available = has_usable_encoder_signal(
        data,
        machine,
        project_settings=meta.get("project_machine_settings"),
    )
    machine_defaults = get_machine_metadata_defaults()
    if fs is None:
        fs = _positive_float_or_none(machine_defaults.get("sample_rate"))
    sensor_factor = _positive_float_or_none(sensor_factor)
    if sensor_factor is None:
        sensor_factor = _positive_float_or_none(machine_defaults.get("sensor_factor"))
    duration = (current_len / fs) if fs is not None and fs > 0 else 0.0
    entry.update(
        {
            "len": current_len,
            "fs": fs,
            "rpm": rpm,
            "num_teeth": num_teeth,
            "sensor_factor": sensor_factor,
            "duration": float(duration),
        }
    )

    metadata_values = [
        ("sample rate", fs),
        ("number of teeth", num_teeth),
    ]
    if encoder_signal_available:
        metadata_values.append(("encoder factor", sensor_factor))
    else:
        metadata_values.append(("RPM", rpm))
    missing_fields = [
        label
        for label, value in metadata_values
        if value is None
    ]
    if fs is None:
        entry.update(
            {
                "status": "metadata_missing",
                "metadata_missing": True,
                "missing_metadata": missing_fields,
                "error": "Missing metadata: " + ", ".join(missing_fields),
            }
        )
        return entry
    if missing_fields:
        entry.update(
            {
                "metadata_missing": True,
                "missing_metadata": missing_fields,
                "metadata_warning": "Missing metadata: " + ", ".join(missing_fields),
            }
        )

    batch_plan = build_angle_batch_plan(
        data,
        machine,
        filename,
        fs,
        rpm=rpm,
        sensor_factor=sensor_factor,
        number_of_revolutions_per_batch=4,
        project_settings=meta.get("project_machine_settings"),
    )
    n_batches = len(batch_plan.get("batch_ranges", []))
    too_short = n_batches < MIN_VALID_BATCHES

    entry.update(
        {
            "status": "short" if too_short else "valid",
            "len": current_len,
            "fs": fs,
            "rpm": rpm,
            "num_teeth": num_teeth,
            "sensor_factor": sensor_factor,
            "batches": int(n_batches),
            "duration": float(duration),
            "too_short": bool(too_short),
            "batch_source": batch_plan.get("source", "unknown"),
        }
    )

    encoder_available = encoder_signal_available
    encoder_rpm = (
        estimate_encoder_rpm_from_bisection(batch_plan.get("full_bisection"), fs)
        if encoder_available
        else {"ok": False, "error": "No encoder available"}
    )
    entry.update(
        {
            "rpm_encoder_ok": bool(encoder_rpm.get("ok")),
            "rpm_encoder_mean": encoder_rpm.get("rpm_mean"),
            "rpm_encoder_median": encoder_rpm.get("rpm_median"),
            "rpm_encoder_min": encoder_rpm.get("rpm_min"),
            "rpm_encoder_max": encoder_rpm.get("rpm_max"),
        }
    )
    if encoder_rpm.get("error"):
        entry["rpm_encoder_error"] = encoder_rpm.get("error")
    if encoder_rpm.get("ok") and rpm is not None and rpm > 0:
        nominal_delta_pct = float(((float(encoder_rpm["rpm_mean"]) / float(rpm)) - 1.0) * 100.0)
        entry["rpm_nominal_delta_pct"] = nominal_delta_pct
        entry["rpm_nominal_mismatch_significant"] = bool(
            abs(nominal_delta_pct) >= RPM_NOMINAL_MISMATCH_SIGNIFICANT_PCT
        )

    entry.update(
        calculate_sampling_observability(
            fs=fs,
            rpm=_sampling_rpm_from_entry(entry),
            num_teeth=num_teeth,
        )
    )

    rpm_scan = (
        estimate_rpm_change_percent(encoder_col, fs)
        if encoder_available
        else {"ok": False, "error": "No encoder available"}
    )
    entry.update(
        {
            "rpm_scan_ok": bool(rpm_scan.get("ok")),
            "rpm_delta_pct_est": rpm_scan.get("delta_pct"),
            "rpm_trend_end_start": rpm_scan.get("trend_end_start"),
            "rpm_ratio_95_5": rpm_scan.get("ratio_95_5"),
            "rpm_active_windows": int(rpm_scan.get("active_windows", 0)),
            "rpm_change_significant": bool(rpm_scan.get("significant")),
        }
    )
    if rpm_scan.get("error"):
        entry["rpm_scan_error"] = rpm_scan.get("error")

    label_json_path = resolve_label_json_path(
        filepath,
        machine,
        output_dir=output_dir,
        data_dir=data_dir,
    )
    entry["label_stats"] = get_cached_label_stats(
        label_stats_cache,
        label_json_path,
        label_ids=label_ids or [0, 1, 2, 3, 4, 5],
    )
    return entry


def summarize_scan_entries(file_paths: list[str], file_status_cache: dict) -> dict:
    summary = {
        "scanned_count": 0,
        "valid_count": 0,
        "short_count": 0,
        "error_count": 0,
        "rpm_significant_count": 0,
        "rpm_nominal_mismatch_count": 0,
    }
    for file_path in file_paths:
        entry = get_scan_cache_entry(file_status_cache, file_path)
        if not isinstance(entry, dict):
            continue
        summary["scanned_count"] += 1
        status = entry.get("status")
        if is_scan_entry_too_short(entry):
            summary["short_count"] += 1
        elif status == "valid":
            summary["valid_count"] += 1
        elif status == "error":
            summary["error_count"] += 1
        if entry.get("rpm_change_significant"):
            summary["rpm_significant_count"] += 1
        if entry.get("rpm_nominal_mismatch_significant"):
            summary["rpm_nominal_mismatch_count"] += 1
    return summary


def summarize_visible_label_stats(
    visible_entries: list[tuple[int, str, str, dict | None]],
    label_stats_cache: dict,
    label_ids: Iterable[int],
    *,
    output_dir: str | None = None,
    data_dir: str | None = None,
) -> dict:
    label_ids = [int(label_id) for label_id in label_ids]
    label_duration_s = {int(label_id): 0.0 for label_id in label_ids}
    label_conf_weighted_duration = {int(label_id): 0.0 for label_id in label_ids}
    summary = {
        "visible_count": 0,
        "scanned_visible_count": 0,
        "unscanned_visible_count": 0,
        "all_segment_count": 0,
        "all_duration_s": 0.0,
        "labeled_count": 0,
        "labeled_unscanned_count": 0,
        "segment_count": 0,
        "total_duration_s": 0.0,
        "avg_confidence": None,
        "label_share_pct": {str(label_id): 0.0 for label_id in label_ids},
        "label_avg_confidence": {str(label_id): None for label_id in label_ids},
    }
    conf_weighted_duration = 0.0

    def _has_label_avg_confidence(payload: dict | None) -> bool:
        if not isinstance(payload, dict):
            return False
        per_label = payload.get("label_avg_confidence")
        if not isinstance(per_label, dict):
            return False
        return all(str(label_id) in per_label for label_id in label_ids)

    for _original_index, file_path, machine_name, entry in visible_entries:
        summary["visible_count"] += 1
        current_machine = str(machine_name or "")
        if not current_machine and isinstance(entry, dict):
            current_machine = str(entry.get("machine", "") or "")
        if isinstance(entry, dict):
            summary["scanned_visible_count"] += 1
            summary["all_segment_count"] += int(entry.get("batches", 0) or 0)
            summary["all_duration_s"] += float(entry.get("duration", 0.0) or 0.0)
        else:
            summary["unscanned_visible_count"] += 1

        label_stats = entry.get("label_stats") if isinstance(entry, dict) else None
        if (
            not isinstance(label_stats, dict)
            or not label_stats.get("exists")
            or not _has_label_avg_confidence(label_stats)
        ):
            label_json_path = resolve_label_json_path(
                file_path,
                current_machine,
                output_dir=output_dir,
                data_dir=data_dir,
            )
            label_stats = get_cached_label_stats(
                label_stats_cache,
                label_json_path,
                label_ids=label_ids,
            )
            if isinstance(entry, dict):
                entry["label_stats"] = label_stats

        if not isinstance(label_stats, dict) or not label_stats.get("exists"):
            continue

        summary["labeled_count"] += 1
        if not isinstance(entry, dict):
            summary["labeled_unscanned_count"] += 1
        summary["segment_count"] += int(label_stats.get("segments", 0) or 0)
        duration_s = float(label_stats.get("total_duration_s", 0.0) or 0.0)
        summary["total_duration_s"] += duration_s

        avg_conf = label_stats.get("avg_confidence")
        if avg_conf is not None and duration_s > 0:
            conf_weighted_duration += float(avg_conf) * duration_s

        share_pct = label_stats.get("label_share_pct", {})
        label_avg_conf = label_stats.get("label_avg_confidence", {})
        for label_id in label_ids:
            label_duration = duration_s * float(share_pct.get(str(label_id), 0.0) or 0.0) / 100.0
            label_duration_s[label_id] += label_duration
            avg_label_conf = label_avg_conf.get(str(label_id))
            if avg_label_conf is not None and label_duration > 0:
                label_conf_weighted_duration[label_id] += float(avg_label_conf) * label_duration

    total_duration_s = float(summary["total_duration_s"])
    if total_duration_s > 0:
        summary["avg_confidence"] = float(conf_weighted_duration / total_duration_s)
        summary["label_share_pct"] = {
            str(label_id): float(label_duration_s[label_id] / total_duration_s * 100.0)
            for label_id in label_ids
        }
    summary["label_avg_confidence"] = {
        str(label_id): (
            float(label_conf_weighted_duration[label_id] / label_duration_s[label_id])
            if label_duration_s[label_id] > 0
            else None
        )
        for label_id in label_ids
    }
    return summary


def build_file_scan_popup_lines(
    file_path: str,
    entry: dict,
    label_stats_cache: dict,
    label_map: dict[int, tuple[str, str]],
    output_dir: str | None = None,
    data_dir: str | None = None,
) -> list[str]:
    def _format_optional(value, fmt: str, fallback: str = "-") -> str:
        if value is None:
            return fallback
        try:
            return format(float(value), fmt)
        except (TypeError, ValueError):
            return fallback

    file_name = os.path.basename(file_path)
    machine_name = entry.get("machine", "-")
    status = entry.get("status", "unknown")
    n_len = entry.get("len", 0)
    fs = entry.get("fs", 0)
    rpm = entry.get("rpm", 0)
    batches = entry.get("batches", 0)
    duration = entry.get("duration", 0.0)
    duration_text = _format_optional(duration, ".3f")

    lines = [
        f"File: {file_name}",
        f"Status: {status} | Machine: {machine_name}",
        f"Length: {n_len} | Duration: {duration_text if duration_text == '-' else duration_text + 's'} | fs: {_format_optional(fs, '.1f')}Hz",
        f"RPM: {_format_optional(rpm, '.1f')} | Batches: {batches}",
        "",
        "Sampling Observability:",
    ]
    missing_metadata = entry.get("missing_metadata")
    if entry.get("metadata_missing") and missing_metadata:
        lines.insert(
            4,
            "Metadata warning: missing " + ", ".join(str(value) for value in missing_metadata),
        )
    sampling_metrics = get_sampling_observability_for_scan_entry(file_path, machine_name, entry)
    lines.extend(
        [
            f"Samples/Revolution: {_format_sampling_count(sampling_metrics.get('samples_per_revolution'))}",
            f"Samples/Tooth: {_format_sampling_count(sampling_metrics.get('samples_per_tooth'))}",
            f"Nyquist: {_format_sampling_frequency(sampling_metrics.get('nyquist_hz'))}",
        ]
    )
    lines.extend([
        "",
        "Nominal RPM vs. Encoder:",
    ])

    if entry.get("rpm_encoder_ok"):
        rpm_encoder_mean = float(entry.get("rpm_encoder_mean"))
        rpm_encoder_min = entry.get("rpm_encoder_min")
        rpm_encoder_max = entry.get("rpm_encoder_max")
        delta_nom = entry.get("rpm_nominal_delta_pct")
        mismatch = "yes" if entry.get("rpm_nominal_mismatch_significant") else "no"
        lines.append(
            "Encoder-RPM: "
            f"{rpm_encoder_mean:.1f}"
            + (
                f" [{float(rpm_encoder_min):.1f}, {float(rpm_encoder_max):.1f}]"
                if rpm_encoder_min is not None and rpm_encoder_max is not None
                else ""
            )
        )
        if delta_nom is not None:
            lines.append(
                f"Deviation from nominal: {float(delta_nom):+.3f}% | "
                f"significant (|Δ|>= {RPM_NOMINAL_MISMATCH_SIGNIFICANT_PCT:.1f}%): {mismatch}"
            )
    else:
        err = entry.get("rpm_encoder_error", "not available")
        lines.append(f"No encoder-based RPM available: {err}")

    lines.extend([
        "",
        "RPM-Check:",
    ])

    if entry.get("rpm_scan_ok"):
        delta = entry.get("rpm_delta_pct_est")
        trend = entry.get("rpm_trend_end_start")
        ratio = entry.get("rpm_ratio_95_5")
        active_w = entry.get("rpm_active_windows", 0)
        signif = "yes" if entry.get("rpm_change_significant") else "no"
        delta_text = _format_optional(delta, "+.3f")
        if delta_text != "-":
            delta_text = f"{delta_text}%"
        lines.append(
            f"ΔRPM: {delta_text} | "
            f"Trend: {_format_optional(trend, '.5f')}"
        )
        lines.append(
            f"Ratio95/5: {_format_optional(ratio, '.5f')} | active windows: {active_w}"
        )
        lines.append(f"Significant (|Δ|>= {RPM_SIGNIFICANT_CHANGE_PCT:.1f}%): {signif}")
    else:
        err = entry.get("rpm_scan_error", "not available")
        lines.append(f"No robust estimate: {err}")

    lines.extend(["", "Label Statistics:"])
    label_stats = entry.get("label_stats")
    if not isinstance(label_stats, dict) or not label_stats.get("exists"):
        label_json_path = resolve_label_json_path(
            file_path,
            machine_name,
            output_dir=output_dir,
            data_dir=data_dir,
        )
        label_stats = get_cached_label_stats(
            label_stats_cache,
            label_json_path,
            label_ids=label_map.keys(),
        )

    if isinstance(label_stats, dict) and label_stats.get("exists"):
        lines.append(f"Segments: {label_stats.get('segments', 0)}")
        duration_text = _format_optional(label_stats.get("total_duration_s"), ".3f")
        lines.append(
            "Total segment duration: "
            + (f"{duration_text}s" if duration_text != "-" else "-")
        )
        avg_conf = label_stats.get("avg_confidence")
        if avg_conf is not None:
            lines.append(f"Avg. confidence (weighted): {_format_optional(avg_conf, '.4f')}")
        else:
            lines.append("Avg. confidence (weighted): -")

        share = label_stats.get("label_share_pct", {})
        if not isinstance(share, dict):
            share = {}
        label_order = [1, 0, 2, 3, 4, 5]
        lines.append("Shares [%]:")
        for lbl in label_order:
            if lbl not in label_map:
                continue
            label_name = label_map[lbl][1]
            pct = _format_optional(share.get(str(lbl), 0.0), "5.1f", fallback="  0.0")
            lines.append(f"  {label_name:<14}: {pct}")
    else:
        lines.append("No saved label JSON found.")

    return lines
