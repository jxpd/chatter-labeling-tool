# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""
Engagement gate for chatter-detection inference.

Computes a deterministic per-window "cut engaged?" decision based on two
physical indicators (broadband RMS and tooth-passing-frequency energy ratio).
It combines a machine-calibrated air-cut baseline with a guarded file-local
RMS split for acquisition series that use a different sensor gain. Windows
that the gate judges not engaged are overridden to the Air-Cut label before
Viterbi smoothing, so the RF model only decides among the engaged-region
classes.

Baselines are persisted per machine to ``machine_baselines.json`` in the
user config override directory (same store as other machine-scoped configs
like ``sample_rate.json``). A baseline captures robust statistics (median +
MAD) of RMS and TPF energy ratio observed in air-cut windows across all
labeled files for that machine.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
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
from labeling_tool.services.machine_identity import (
    machine_scope_lookup_keys,
    machine_slug,
    project_reference_from_metadata,
    project_machine_scope,
)
from labeling_tool.io.annotation_json import (
    compute_file_sha256,
    load_flat_labels_from_annotation_json,
)
from labeling_tool.io.data_exchange_json import (
    DataExchangeValidationError,
    read_data_exchange_json,
)


BASELINE_CONFIG_FILENAME = "machine_baselines.json"
BASELINE_SCHEMA_VERSION = 1
AIR_CUT_LABEL_ID = 3
SPINDLE_OFF_LABEL_ID = 5
DEFAULT_K_MAD = 3.0
DEFAULT_TPF_RMS_GUARD_K_MAD = 1.0
ADAPTIVE_RMS_MIN_WINDOWS = 20
ADAPTIVE_RMS_MIN_GROUP_FRACTION = 0.10
ADAPTIVE_RMS_MIN_GAP_RATIO = 1.8
ADAPTIVE_RMS_MIN_HIGH_TPF_RATE = 0.70
ADAPTIVE_RMS_MIN_TPF_RATE_MARGIN = 0.20
MAD_TO_SIGMA = 1.4826
MIN_BASELINE_WINDOWS = 20  # refuse to calibrate with too few samples
TPF_HARMONICS = 3
TPF_BAND_HALFWIDTH_HZ = 15.0


class BaselineMissingError(RuntimeError):
    """Raised when inference requests a gate but no baseline exists for the machine."""


@dataclass
class EngagementGateConfig:
    enabled: bool = True
    k_mad: float = DEFAULT_K_MAD
    tpf_rms_guard_k_mad: float = DEFAULT_TPF_RMS_GUARD_K_MAD
    adaptive_rms_enabled: bool = True
    tpf_harmonics: int = TPF_HARMONICS
    tpf_band_halfwidth_hz: float = TPF_BAND_HALFWIDTH_HZ


# Feature computation (stand-alone, intentionally does NOT reuse extract_features
# to keep the gate fast and independent of feature-engine evolution).


def _window_rms(segment: np.ndarray) -> float:
    if segment is None or len(segment) == 0:
        return 0.0
    s = np.asarray(segment, dtype=float)
    s = s - np.mean(s)
    return float(np.sqrt(np.mean(s * s)))


def _window_tpf_ratio(
    segment: np.ndarray,
    fs: float,
    rpm: float,
    n_teeth: int,
    *,
    n_harmonics: int = TPF_HARMONICS,
    band_halfwidth_hz: float = TPF_BAND_HALFWIDTH_HZ,
) -> Optional[float]:
    """Energy in narrow bands around tooth-passing frequency + harmonics, normalised by total band energy.

    Returns ``None`` when rpm/fs/n_teeth are insufficient to define a TPF.
    """
    if segment is None or len(segment) < 16:
        return None
    if fs is None or fs <= 0 or rpm is None or rpm <= 0 or n_teeth is None or n_teeth <= 0:
        return None

    s = np.asarray(segment, dtype=float)
    s = s - np.mean(s)
    n = s.size
    if n < 16:
        return None

    win = np.hanning(n)
    spec = np.fft.rfft(s * win)
    power = (spec.real ** 2) + (spec.imag ** 2)
    freqs = np.fft.rfftfreq(n, d=1.0 / float(fs))

    total = float(np.sum(power))
    if total <= 1e-18:
        return 0.0

    f_tpf = float(rpm) / 60.0 * float(n_teeth)
    nyquist = float(fs) * 0.5

    tpf_energy = 0.0
    for k in range(1, max(1, int(n_harmonics)) + 1):
        fc = f_tpf * k
        if fc <= 0.0 or fc >= nyquist:
            break
        lo = max(0.0, fc - band_halfwidth_hz)
        hi = min(nyquist, fc + band_halfwidth_hz)
        mask = (freqs >= lo) & (freqs <= hi)
        if np.any(mask):
            tpf_energy += float(np.sum(power[mask]))

    return float(tpf_energy / total)


def compute_window_engagement_features(
    signal: np.ndarray,
    windows: List[Tuple[int, int]],
    fs: float,
    rpm: float,
    n_teeth: int,
    *,
    n_harmonics: int = TPF_HARMONICS,
    band_halfwidth_hz: float = TPF_BAND_HALFWIDTH_HZ,
) -> Tuple[np.ndarray, np.ndarray]:
    """Per-window (rms, tpf_ratio) arrays. ``tpf_ratio`` may contain NaN when rpm is unknown."""
    n_windows = len(windows)
    rms = np.zeros(n_windows, dtype=float)
    tpf = np.full(n_windows, np.nan, dtype=float)
    if n_windows == 0 or signal is None:
        return rms, tpf

    sig = np.asarray(signal, dtype=float)
    for i, (a, b) in enumerate(windows):
        a_i = max(0, int(a))
        b_i = min(len(sig), int(b))
        if b_i <= a_i:
            continue
        seg = sig[a_i:b_i]
        rms[i] = _window_rms(seg)
        ratio = _window_tpf_ratio(
            seg,
            fs=fs,
            rpm=rpm,
            n_teeth=n_teeth,
            n_harmonics=n_harmonics,
            band_halfwidth_hz=band_halfwidth_hz,
        )
        if ratio is not None:
            tpf[i] = float(ratio)
    return rms, tpf


# Baseline persistence


def _robust_median(values: np.ndarray) -> float:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return 0.0
    return float(np.median(arr))


def _robust_mad(values: np.ndarray, median: Optional[float] = None) -> float:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return 0.0
    med = float(np.median(arr)) if median is None else float(median)
    mad = float(np.median(np.abs(arr - med)))
    return mad * MAD_TO_SIGMA


def load_baseline_store() -> Dict[str, dict]:
    """Returns the full baselines JSON (empty dict if none exists)."""
    raw = load_config_json(BASELINE_CONFIG_FILENAME) or {}
    if not isinstance(raw, dict):
        return {}
    machines = raw.get("machines")
    if not isinstance(machines, dict):
        return {}
    return machines


def _save_baseline_store(machines: Dict[str, dict]) -> None:
    payload = {
        "version": BASELINE_SCHEMA_VERSION,
        "machines": machines,
    }
    save_config_json(BASELINE_CONFIG_FILENAME, payload)


def load_machine_baseline(
    machine_name: Optional[str],
    *,
    project_key: Optional[str] = None,
) -> Optional[dict]:
    lookup_keys = machine_scope_lookup_keys(project_key, machine_name)
    if not lookup_keys:
        return None
    store = load_baseline_store()
    for lookup_key in lookup_keys:
        entry = store.get(lookup_key)
        if isinstance(entry, dict):
            return entry
    return None


def save_machine_baseline(
    machine_name: str,
    baseline: dict,
    *,
    project_key: Optional[str] = None,
) -> None:
    scope = project_machine_scope(project_key, machine_name)
    if not scope:
        raise ValueError("machine_name must be set before saving a baseline.")
    store = load_baseline_store()
    store[scope] = dict(baseline)
    _save_baseline_store(store)


def remove_machine_baseline(
    machine_name: str,
    *,
    project_key: Optional[str] = None,
) -> bool:
    scope = project_machine_scope(project_key, machine_name)
    if not scope:
        return False
    store = load_baseline_store()
    if scope not in store:
        return False
    del store[scope]
    _save_baseline_store(store)
    return True


# Gate application


def build_engagement_mask(
    rms: np.ndarray,
    tpf_ratio: np.ndarray,
    baseline: dict,
    *,
    k_mad: float = DEFAULT_K_MAD,
    tpf_rms_guard_k_mad: float = DEFAULT_TPF_RMS_GUARD_K_MAD,
    adaptive_rms_enabled: bool = True,
) -> np.ndarray:
    """Boolean per-window mask: ``True`` where window is considered engaged.

    A window is engaged when the RMS is well above the air-cut baseline:
        rms > rms_median + k * rms_mad_sigma

    The TPF ratio is accepted as secondary evidence only when RMS is also
    moderately above the air-cut baseline:
        tpf_ratio > tpf_median + k * tpf_mad_sigma
      AND
        rms > rms_median + tpf_rms_guard_k_mad * rms_mad_sigma

    TPF indicator is skipped whenever either the window value or the baseline
    value is NaN/None (e.g. rpm missing or calibration had no usable TPF data).
    The RMS guard prevents near-silent windows from being marked engaged merely
    because a narrow spectral band accounts for a large share of tiny total
    spectral energy.
    """
    rms = np.asarray(rms, dtype=float)
    tpf = np.asarray(tpf_ratio, dtype=float)
    n = rms.size
    if n == 0:
        return np.zeros(0, dtype=bool)

    rms_median = float(baseline.get("rms_median", 0.0))
    rms_sigma = float(baseline.get("rms_mad_sigma", 0.0))
    rms_threshold = rms_median + float(k_mad) * rms_sigma
    engaged_by_rms = rms > rms_threshold

    tpf_enabled = False
    tpf_threshold = np.inf
    tpf_median_raw = baseline.get("tpf_ratio_median")
    tpf_sigma_raw = baseline.get("tpf_ratio_mad_sigma")
    try:
        tpf_median = float(tpf_median_raw) if tpf_median_raw is not None else np.nan
        tpf_sigma = float(tpf_sigma_raw) if tpf_sigma_raw is not None else np.nan
        if np.isfinite(tpf_median) and np.isfinite(tpf_sigma):
            tpf_threshold = tpf_median + float(k_mad) * tpf_sigma
            tpf_enabled = True
    except (TypeError, ValueError):
        tpf_enabled = False

    engaged_by_tpf = np.zeros(n, dtype=bool)
    if tpf_enabled:
        finite = np.isfinite(tpf)
        tpf_rms_threshold = (
            rms_median + float(tpf_rms_guard_k_mad) * rms_sigma
        )
        engaged_by_tpf[finite] = (
            (tpf[finite] > tpf_threshold)
            & (rms[finite] > tpf_rms_threshold)
        )

    adaptive_rms_threshold = None
    if adaptive_rms_enabled:
        adaptive_rms_threshold = infer_adaptive_rms_threshold(
            rms,
            tpf,
            tpf_threshold=tpf_threshold if tpf_enabled else None,
        )
    engaged_by_adaptive_rms = np.zeros(n, dtype=bool)
    if adaptive_rms_threshold is not None:
        engaged_by_adaptive_rms = rms > adaptive_rms_threshold

    return np.asarray(
        engaged_by_rms | engaged_by_tpf | engaged_by_adaptive_rms,
        dtype=bool,
    )


def infer_adaptive_rms_threshold(
    rms: np.ndarray,
    tpf_ratio: np.ndarray,
    *,
    tpf_threshold: Optional[float],
) -> Optional[float]:
    """Infer a file-local air-cut/cutting threshold from a strong RMS split.

    Different acquisition series for the same machine can use substantially
    different sensor gains. A machine-wide absolute RMS threshold therefore
    cannot cover every file. This fallback finds the largest gap in sorted
    log-RMS values, while requiring meaningful groups on both sides. The split
    is accepted only when the high-RMS group also has clearly stronger TPF
    evidence, which prevents ordinary amplitude variation inside a cutting
    region from being mistaken for air cut.
    """
    values = np.asarray(rms, dtype=float)
    tpf = np.asarray(tpf_ratio, dtype=float)
    n = values.size
    if (
        n < ADAPTIVE_RMS_MIN_WINDOWS
        or tpf.size != n
        or tpf_threshold is None
        or not np.isfinite(float(tpf_threshold))
    ):
        return None

    finite_rms = np.isfinite(values) & (values > 0.0)
    if not np.all(finite_rms):
        return None

    log_values = np.log(values)
    sorted_logs = np.sort(log_values)
    min_group_size = max(
        3,
        int(np.ceil(n * ADAPTIVE_RMS_MIN_GROUP_FRACTION)),
    )
    candidate_indices = np.arange(min_group_size - 1, n - min_group_size)
    if candidate_indices.size == 0:
        return None

    gaps = np.diff(sorted_logs)
    split_index = int(
        candidate_indices[np.argmax(gaps[candidate_indices])]
    )
    gap_ratio = float(np.exp(gaps[split_index]))
    if gap_ratio < ADAPTIVE_RMS_MIN_GAP_RATIO:
        return None

    threshold = float(
        np.exp(
            (sorted_logs[split_index] + sorted_logs[split_index + 1])
            * 0.5
        )
    )
    low_group = values <= threshold
    high_group = ~low_group
    finite_tpf = np.isfinite(tpf)
    low_tpf = low_group & finite_tpf
    high_tpf = high_group & finite_tpf
    if not np.any(low_tpf) or not np.any(high_tpf):
        return None

    low_tpf_rate = float(np.mean(tpf[low_tpf] > float(tpf_threshold)))
    high_tpf_rate = float(np.mean(tpf[high_tpf] > float(tpf_threshold)))
    if (
        high_tpf_rate < ADAPTIVE_RMS_MIN_HIGH_TPF_RATE
        or high_tpf_rate - low_tpf_rate
        < ADAPTIVE_RMS_MIN_TPF_RATE_MARGIN
    ):
        return None

    return threshold


def apply_engagement_gate(
    raw_preds: np.ndarray,
    windows: List[Tuple[int, int]],
    signal: np.ndarray,
    fs: float,
    rpm: float,
    n_teeth: int,
    baseline: dict,
    *,
    k_mad: float = DEFAULT_K_MAD,
    tpf_rms_guard_k_mad: float = DEFAULT_TPF_RMS_GUARD_K_MAD,
    adaptive_rms_enabled: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Returns (gated_preds, engaged_mask).

    Gated predictions force label ``AIR_CUT_LABEL_ID`` wherever the engagement
    mask is False. Callers remain responsible for subsequent post-processing
    (Viterbi etc.) and for applying spindle-off overrides downstream.
    """
    preds = np.asarray(raw_preds, dtype=int).copy()
    if preds.size == 0 or not windows:
        return preds, np.zeros(preds.size, dtype=bool)

    rms, tpf = compute_window_engagement_features(
        signal=signal,
        windows=windows[: preds.size],
        fs=fs,
        rpm=rpm,
        n_teeth=n_teeth,
        n_harmonics=int(baseline.get("tpf_harmonics", TPF_HARMONICS)),
        band_halfwidth_hz=float(baseline.get("tpf_band_halfwidth_hz", TPF_BAND_HALFWIDTH_HZ)),
    )
    mask = build_engagement_mask(
        rms,
        tpf,
        baseline,
        k_mad=k_mad,
        tpf_rms_guard_k_mad=tpf_rms_guard_k_mad,
        adaptive_rms_enabled=adaptive_rms_enabled,
    )
    if mask.size != preds.size:
        # Defensive: mismatched lengths fall back to no override to avoid corrupting output.
        return preds, np.ones(preds.size, dtype=bool)

    preds[~mask] = int(AIR_CUT_LABEL_ID)
    return preds, mask


# Calibration (machine-wide)


def _iter_air_cut_windows(
    labels: np.ndarray,
    win: int,
    step: int,
) -> List[Tuple[int, int]]:
    """Return window (start, end) indices whose samples are predominantly Air-Cut."""
    if labels is None or win <= 0:
        return []
    n = len(labels)
    out: List[Tuple[int, int]] = []
    for i in range(0, n - win, max(1, int(step))):
        seg = labels[i : i + win]
        # "Predominantly air-cut" = at least 80% of samples. Conservative to
        # avoid pulling in entry/exit edge windows which would contaminate the baseline.
        if seg.size > 0:
            share = float(np.sum(seg == AIR_CUT_LABEL_ID)) / float(seg.size)
            if share >= 0.8:
                out.append((i, i + win))
    return out


def _compute_window_params(fs: float, rpm: float, window_revs: float = 4.0) -> Tuple[int, int]:
    """Mirror of ``labeling_ml.compute_window_params`` using defaults suitable for calibration.

    Kept local to avoid a circular import with ``labeling_ml``.
    """
    if rpm and rpm > 0:
        win = int((60.0 / float(rpm)) * float(window_revs) * float(fs))
    else:
        win = int(float(fs) * 0.2)
    win = max(512, min(4096, int(win)))
    if win % 2:
        win += 1
    step = max(1, int(win * 0.5))
    return win, step


def _safe_list_dir(path: Optional[str]) -> List[str]:
    if not path or not os.path.isdir(path):
        return []
    try:
        return os.listdir(path)
    except OSError:
        return []


def _build_data_index(data_dir: Optional[str]) -> Dict[str, str]:
    """Filename -> full path index for quick lookup of source data files."""
    index: Dict[str, str] = {}
    if not data_dir or not os.path.isdir(data_dir):
        return index
    for root, _dirs, files in os.walk(data_dir):
        for name in files:
            lower = name.lower()
            if lower.endswith(".mat") or lower.endswith(".csv"):
                full_path = os.path.join(root, name)
                relative_path = os.path.relpath(full_path, data_dir).replace("\\", "/")
                index.setdefault(relative_path, full_path)
                checksum = compute_file_sha256(full_path)
                if checksum is not None:
                    checksum_key = f"sha256:{checksum}"
                    if checksum_key in index and index[checksum_key] != full_path:
                        index[checksum_key] = ""
                    else:
                        index[checksum_key] = full_path
    return index


def _extract_source_filename_from_annotation(label_path: str) -> Optional[str]:
    try:
        document = read_data_exchange_json(label_path)
    except (DataExchangeValidationError, OSError, ValueError):
        return None
    relative_path = str(document.measurement.get("relative_source_path") or "")
    if relative_path:
        return relative_path.replace("\\", "/")
    return f"sha256:{document.source_checksum_sha256}"


def calibrate_machine_baseline(
    machine_name: str,
    labels_dir: str,
    data_dir: str,
    *,
    project_key: Optional[str] = None,
    axis: str = "x",
    k_mad: float = DEFAULT_K_MAD,
    window_revs: float = 4.0,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> dict:
    """Scan all label JSONs in ``labels_dir`` for files belonging to ``machine_name`` and
    aggregate RMS + TPF energy ratio over their air-cut windows. Returns the baseline dict
    (and persists it). Raises ``RuntimeError`` when too few air-cut windows were found.
    """
    if progress_cb is None:
        progress_cb = lambda _msg: None

    slug = machine_slug(machine_name)
    if not slug:
        raise ValueError("machine_name must not be empty.")

    label_files = [
        os.path.join(labels_dir, name)
        for name in _safe_list_dir(labels_dir)
        if name.lower().endswith(".json")
    ]
    label_files.sort()
    if not label_files:
        raise RuntimeError(f"No label JSON files found in {labels_dir}.")

    data_index = _build_data_index(data_dir)

    rms_samples: List[float] = []
    tpf_samples: List[float] = []
    n_files_used = 0
    n_files_seen = 0
    n_windows = 0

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
        if data_mat is None:
            continue

        signals = extract_signal_axes(data_mat)
        signal = signals[{"x": 0, "y": 1, "z": 2}.get((axis or "x").lower(), 0)]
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
        n_teeth_value = meta.get("num_teeth")
        if fs is None or fs <= 0 or rpm <= 0 or n_teeth_value is None:
            continue
        n_teeth = int(n_teeth_value)

        labels, _confidence = load_flat_labels_from_annotation_json(
            label_path,
            len(signal),
            fs,
        )
        if labels is None:
            continue

        win, step = _compute_window_params(fs, rpm, window_revs=window_revs)
        air_windows = _iter_air_cut_windows(labels, win, step)
        if not air_windows:
            continue

        rms_vec, tpf_vec = compute_window_engagement_features(
            signal=signal,
            windows=air_windows,
            fs=fs,
            rpm=rpm,
            n_teeth=n_teeth,
        )
        if rms_vec.size == 0:
            continue

        rms_samples.extend(float(v) for v in rms_vec.tolist())
        for value in tpf_vec.tolist():
            if value is not None and np.isfinite(value):
                tpf_samples.append(float(value))
        n_files_used += 1
        n_windows += rms_vec.size
        progress_cb(
            f"   [CAL] {os.path.basename(source_path)}: {rms_vec.size} air-cut windows (rpm={rpm:.0f})."
        )

    if n_windows < MIN_BASELINE_WINDOWS:
        raise RuntimeError(
            f"Too few air-cut windows found for machine '{machine_name}' "
            f"({n_windows} < {MIN_BASELINE_WINDOWS}). Please manually label "
            f"an air-cut segment in at least one file for this machine."
        )

    rms_arr = np.asarray(rms_samples, dtype=float)
    rms_med = _robust_median(rms_arr)
    rms_sigma = _robust_mad(rms_arr, median=rms_med)

    tpf_med: Optional[float] = None
    tpf_sigma: Optional[float] = None
    if tpf_samples:
        tpf_arr = np.asarray(tpf_samples, dtype=float)
        tpf_med = _robust_median(tpf_arr)
        tpf_sigma = _robust_mad(tpf_arr, median=tpf_med)

    baseline = {
        "schema_version": BASELINE_SCHEMA_VERSION,
        "machine_name": str(machine_name),
        "machine_slug": slug,
        "project_key": str(project_key or "") or None,
        "project_machine_key": project_machine_scope(project_key, machine_name),
        "rms_median": float(rms_med),
        "rms_mad_sigma": float(rms_sigma),
        "tpf_ratio_median": (None if tpf_med is None else float(tpf_med)),
        "tpf_ratio_mad_sigma": (None if tpf_sigma is None else float(tpf_sigma)),
        "tpf_harmonics": int(TPF_HARMONICS),
        "tpf_band_halfwidth_hz": float(TPF_BAND_HALFWIDTH_HZ),
        "n_windows": int(n_windows),
        "n_files_used": int(n_files_used),
        "n_files_seen": int(n_files_seen),
        "axis": str(axis),
        "k_mad_default": float(k_mad),
        "window_revs": float(window_revs),
        "calibrated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    save_machine_baseline(
        machine_name,
        baseline,
        project_key=project_key,
    )
    return baseline
