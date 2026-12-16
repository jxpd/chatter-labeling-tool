# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Machine-specific calibration for Air-Cut entry boundary snapping.

The engagement baseline answers "what does air-cut look like for this
machine?". Boundary calibration answers a separate question: where do manually
curated labels place the Air-Cut -> cutting boundary relative to the local
envelope rise?
"""

from __future__ import annotations

import os
import time
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from labeling_tool.core.data_utils import (
    extract_signal_axes,
    get_sample_rate,
    load_config_json,
    load_data_safe,
    parse_metadata_from_filename,
    save_config_json,
)
from labeling_tool.io.annotation_json import (
    load_flat_labels_from_annotation_json,
)
from labeling_tool.ml.engagement_gate import (
    AIR_CUT_LABEL_ID,
    SPINDLE_OFF_LABEL_ID,
    _build_data_index,
    _extract_source_filename_from_annotation,
    _safe_list_dir,
)
from labeling_tool.services.machine_identity import (
    machine_scope_lookup_keys,
    machine_slug,
    project_reference_from_metadata,
    project_machine_scope,
)


BOUNDARY_CONFIG_FILENAME = "machine_boundary_calibration.json"
BOUNDARY_SCHEMA_VERSION = 1
MIN_ENTRY_BOUNDARIES = 3
ENTRY_CUTTING_LABELS = frozenset({0, 1, 2, 4})
DEFAULT_SEARCH_S = 0.10
DEFAULT_REFERENCE_S = 0.10
DEFAULT_REFERENCE_GUARD_S = 0.02
DEFAULT_CONFIRM_S = 0.04
DEFAULT_RUN_S = 0.002


def _moving_average_1d(x: np.ndarray, window_size: int) -> np.ndarray:
    arr = np.asarray(x, dtype=float)
    if arr.size == 0:
        return arr
    w = max(1, int(window_size))
    if w <= 1:
        return arr.copy()
    if w % 2 == 0:
        w += 1
    pad = w // 2
    kernel = np.ones(w, dtype=float) / float(w)
    padded = np.pad(arr, (pad, pad), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def _robust_sigma(values: np.ndarray) -> float:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return 0.0
    med = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med)))
    return float(mad * 1.4826)


def _safe_percentile(values: np.ndarray, q: float) -> Optional[float]:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return None
    return float(np.percentile(arr, float(q)))


def load_boundary_calibration_store() -> Dict[str, dict]:
    raw = load_config_json(BOUNDARY_CONFIG_FILENAME) or {}
    if not isinstance(raw, dict):
        return {}
    machines = raw.get("machines")
    if not isinstance(machines, dict):
        return {}
    return machines


def _save_boundary_calibration_store(machines: Dict[str, dict]) -> None:
    payload = {
        "version": BOUNDARY_SCHEMA_VERSION,
        "machines": machines,
    }
    save_config_json(BOUNDARY_CONFIG_FILENAME, payload)


def load_machine_boundary_calibration(
    machine_name: Optional[str],
    *,
    project_key: Optional[str] = None,
) -> Optional[dict]:
    lookup_keys = machine_scope_lookup_keys(project_key, machine_name)
    if not lookup_keys:
        return None
    store = load_boundary_calibration_store()
    for lookup_key in lookup_keys:
        entry = store.get(lookup_key)
        if not isinstance(entry, dict):
            continue
        if int(entry.get("schema_version", 0) or 0) == BOUNDARY_SCHEMA_VERSION:
            return entry
    return None


def save_machine_boundary_calibration(
    machine_name: str,
    calibration: dict,
    *,
    project_key: Optional[str] = None,
) -> None:
    scope = project_machine_scope(project_key, machine_name)
    if not scope:
        raise ValueError(
            "machine_name must be set before saving a boundary calibration."
        )
    store = load_boundary_calibration_store()
    store[scope] = dict(calibration)
    _save_boundary_calibration_store(store)


def remove_machine_boundary_calibration(
    machine_name: str,
    *,
    project_key: Optional[str] = None,
) -> bool:
    scope = project_machine_scope(project_key, machine_name)
    if not scope:
        return False
    store = load_boundary_calibration_store()
    if scope not in store:
        return False
    del store[scope]
    _save_boundary_calibration_store(store)
    return True


def _extract_axis_signal(data_mat, axis: str) -> Optional[np.ndarray]:
    if data_mat is None:
        return None
    signals = extract_signal_axes(data_mat)
    return signals[{"x": 0, "y": 1, "z": 2}.get((axis or "x").lower(), 0)]


def _envelope(signal: np.ndarray, fs: float, rpm: float) -> np.ndarray:
    sig = np.asarray(signal, dtype=float)
    centered = np.abs(sig - np.median(sig))
    if rpm and rpm > 0 and fs > 0:
        samples_per_rev = max(8, int(float(fs) * 60.0 / float(rpm)))
        env_win = max(9, samples_per_rev // 12)
    else:
        env_win = max(9, int(float(fs) * 0.01)) if fs > 0 else 9
    return _moving_average_1d(centered, env_win)


def _iter_entry_boundaries(labels: np.ndarray) -> List[int]:
    arr = np.asarray(labels, dtype=int).ravel()
    if arr.size < 2:
        return []
    out: List[int] = []
    for idx in range(1, arr.size):
        prev_label = int(arr[idx - 1])
        curr_label = int(arr[idx])
        if prev_label != AIR_CUT_LABEL_ID:
            continue
        if curr_label == AIR_CUT_LABEL_ID or curr_label == SPINDLE_OFF_LABEL_ID:
            continue
        if curr_label in ENTRY_CUTTING_LABELS:
            out.append(int(idx))
    return out


def _entry_boundary_stats(
    env: np.ndarray,
    boundary_idx: int,
    *,
    fs: float,
    reference_s: float,
    reference_guard_s: float,
    confirm_s: float,
    run_s: float,
) -> Optional[dict]:
    values = np.asarray(env, dtype=float)
    n = len(values)
    idx = int(boundary_idx)
    if n < 16 or idx <= 0 or idx >= n - 1 or fs <= 0:
        return None

    ref_len = max(4, int(float(reference_s) * float(fs)))
    ref_guard = max(1, int(float(reference_guard_s) * float(fs)))
    confirm_len = max(4, int(float(confirm_s) * float(fs)))
    run_len = max(1, int(float(run_s) * float(fs)))

    ref_hi = max(0, idx - ref_guard)
    ref_lo = max(0, ref_hi - ref_len)
    confirm_lo = min(n, idx + run_len)
    confirm_hi = min(n, confirm_lo + confirm_len)
    boundary_hi = min(n, idx + run_len)

    air_ref = values[ref_lo:ref_hi]
    post_ref = values[confirm_lo:confirm_hi]
    boundary_ref = values[idx:boundary_hi]
    air_ref = air_ref[np.isfinite(air_ref)]
    post_ref = post_ref[np.isfinite(post_ref)]
    boundary_ref = boundary_ref[np.isfinite(boundary_ref)]
    if air_ref.size < max(4, run_len) or post_ref.size < max(4, run_len) or boundary_ref.size == 0:
        return None

    air_med = float(np.median(air_ref))
    air_p95_raw = _safe_percentile(air_ref, 95)
    post_med = float(np.median(post_ref))
    post_p75_raw = _safe_percentile(post_ref, 75)
    if air_p95_raw is None or post_p75_raw is None:
        return None
    air_p95 = float(air_p95_raw)
    post_p75 = float(post_p75_raw)
    air_sigma = max(_robust_sigma(air_ref), 1e-12)
    boundary_level = float(np.median(boundary_ref))

    post_span = max(post_med - air_p95, post_p75 - air_p95, 1e-12)
    threshold_fraction = float(np.clip((boundary_level - air_p95) / post_span, 0.0, 1.0))
    threshold_sigma = float(np.clip((boundary_level - air_p95) / air_sigma, 0.0, 8.0))
    post_separation_sigma = float(max(post_med - air_med, post_p75 - air_med, 0.0) / air_sigma)
    peak_margin_fraction = float(
        np.clip((boundary_level - air_p95) / max(abs(air_p95), abs(air_med), 1e-12), 0.0, 1.0)
    )

    # Require at least some post-boundary separation. Otherwise a manually
    # labelled transition does not contain enough signal contrast to calibrate
    # a robust entry detector.
    if post_separation_sigma < 0.25 and post_p75 <= air_p95:
        return None

    return {
        "boundary_idx": int(idx),
        "air_median": air_med,
        "air_p95": air_p95,
        "air_sigma": float(air_sigma),
        "boundary_level": boundary_level,
        "post_median": post_med,
        "post_p75": post_p75,
        "threshold_fraction": threshold_fraction,
        "threshold_sigma": threshold_sigma,
        "post_separation_sigma": post_separation_sigma,
        "peak_margin_fraction": peak_margin_fraction,
    }


def _median_or_none(values: List[float]) -> Optional[float]:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return None
    return float(np.median(arr))


def _percentile_or_none(values: List[float], q: float) -> Optional[float]:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return None
    return float(np.percentile(arr, float(q)))


def calibrate_machine_boundary(
    machine_name: str,
    labels_dir: str,
    data_dir: str,
    *,
    project_key: Optional[str] = None,
    axis: str = "x",
    reference_s: float = DEFAULT_REFERENCE_S,
    reference_guard_s: float = DEFAULT_REFERENCE_GUARD_S,
    confirm_s: float = DEFAULT_CONFIRM_S,
    run_s: float = DEFAULT_RUN_S,
    min_boundaries: int = MIN_ENTRY_BOUNDARIES,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> dict:
    """Calibrate Air-Cut entry snapping from manually corrected labels."""
    if progress_cb is None:
        progress_cb = lambda _msg: None

    slug = machine_slug(machine_name)
    if not slug:
        raise ValueError("machine_name must not be empty.")
    if not labels_dir or not os.path.isdir(labels_dir):
        raise RuntimeError(f"Labels folder not found: {labels_dir}")
    if not data_dir or not os.path.isdir(data_dir):
        raise RuntimeError(f"Data folder not found: {data_dir}")

    label_files = [
        os.path.join(labels_dir, name)
        for name in _safe_list_dir(labels_dir)
        if name.lower().endswith(".json")
    ]
    label_files.sort()
    if not label_files:
        raise RuntimeError(f"No label JSON files found in {labels_dir}.")

    data_index = _build_data_index(data_dir)
    stats: List[dict] = []
    n_files_seen = 0
    n_files_used = 0

    for label_path in label_files:
        source_name = _extract_source_filename_from_annotation(label_path)
        if not source_name:
            continue
        source_path = data_index.get(source_name)
        if not source_path or not os.path.exists(source_path):
            continue

        meta = parse_metadata_from_filename(source_path, data_dir=data_dir)
        file_machine = meta.get("machine", "")
        file_project_reference = project_reference_from_metadata(meta)
        if project_key:
            file_scope = project_machine_scope(
                file_project_reference,
                file_machine,
            )
            target_scope = project_machine_scope(project_key, machine_name)
            if file_scope != target_scope:
                continue
        elif machine_slug(file_machine) != slug:
            continue
        n_files_seen += 1

        data_mat = load_data_safe(
            source_path,
            machine_name=file_machine,
            project_key=file_project_reference,
            project_settings=meta.get("project_machine_settings"),
        )
        signal = _extract_axis_signal(data_mat, axis)
        if signal is None or signal.size < 32:
            continue

        fs, _ = get_sample_rate(
            file_machine,
            os.path.basename(source_path),
            return_source=True,
            project_key=file_project_reference,
            project_settings=meta.get("project_machine_settings"),
        )
        rpm = float(meta.get("rpm", 0.0) or 0.0)
        labels, _confidence = load_flat_labels_from_annotation_json(
            label_path,
            len(signal),
            fs,
        )
        if labels is None:
            continue

        env = _envelope(signal, fs, rpm)
        file_stats = []
        for boundary_idx in _iter_entry_boundaries(labels):
            item = _entry_boundary_stats(
                env,
                boundary_idx,
                fs=fs,
                reference_s=reference_s,
                reference_guard_s=reference_guard_s,
                confirm_s=confirm_s,
                run_s=run_s,
            )
            if item is not None:
                file_stats.append(item)

        if not file_stats:
            continue
        stats.extend(file_stats)
        n_files_used += 1
        progress_cb(
            f"[BOUNDARY] {os.path.basename(source_path)}: {len(file_stats)} entry boundaries used."
        )

    if len(stats) < int(min_boundaries):
        raise RuntimeError(
            f"Too few air-cut-to-cutting boundaries found for machine '{machine_name}' "
            f"({len(stats)} < {int(min_boundaries)}). Please manually correct and save at least "
            f"{int(min_boundaries)} files/boundaries for this machine."
        )

    threshold_sigma_values = [float(item["threshold_sigma"]) for item in stats]
    threshold_fraction_values = [float(item["threshold_fraction"]) for item in stats]
    post_separation_values = [float(item["post_separation_sigma"]) for item in stats]
    peak_margin_values = [float(item["peak_margin_fraction"]) for item in stats]

    calibration = {
        "schema_version": BOUNDARY_SCHEMA_VERSION,
        "machine_name": str(machine_name),
        "machine_slug": slug,
        "project_key": str(project_key or "") or None,
        "project_machine_key": project_machine_scope(project_key, machine_name),
        "axis": str(axis),
        "search_s": float(DEFAULT_SEARCH_S),
        "reference_s": float(reference_s),
        "reference_guard_s": float(reference_guard_s),
        "confirm_s": float(confirm_s),
        "run_s": float(run_s),
        "threshold_sigma_median": _median_or_none(threshold_sigma_values),
        "threshold_fraction_median": _median_or_none(threshold_fraction_values),
        "post_separation_sigma_p10": _percentile_or_none(post_separation_values, 10),
        "peak_margin_fraction_median": _median_or_none(peak_margin_values),
        "n_boundaries": int(len(stats)),
        "n_files_used": int(n_files_used),
        "n_files_seen": int(n_files_seen),
        "calibrated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    save_machine_boundary_calibration(
        machine_name,
        calibration,
        project_key=project_key,
    )
    return calibration
