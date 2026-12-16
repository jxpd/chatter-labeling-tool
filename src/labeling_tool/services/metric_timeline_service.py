# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Build time-aligned metric traces for the interactive labeling UI.

The segment statistics dialog answers a local question: "what is the value of
this metric for the currently selected interval?".  The metric timeline answers
the complementary question: "how does this metric evolve over the full
measurement?".  This module keeps that computation outside the Qt widgets so it
can be tested, cached, reused by reports, and eventually shared with notebooks
without pulling in any GUI dependencies.

Signal traces share the supported prelabeling calculations. Process traces
use spindle and tooth-frequency metadata directly.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable, Sequence

import numpy as np

from labeling_tool.core.analysis_cache import (
    lookup_feature_windows,
    make_feature_cache_context,
    store_feature_matrix,
)
from labeling_tool.core.parallel_runtime import parallel_map_ordered

from labeling_tool.core.axis_selection import (
    compose_axis_selection_signal,
    normalize_axis_selection,
)
from labeling_tool.core.data_utils import (
    interpolate_tooth_frequency_profile,
    smooth_tooth_frequency_profile,
)
from labeling_tool.ml.feature_catalog import (
    PRELABEL_FEATURE_NAMES,
    get_feature_category,
    get_feature_group_label,
)
from labeling_tool.ml.feature_extraction import extract_feature_dict
from labeling_tool.ml.feature_vectorizer import safe_float


ProgressCallback = Callable[[str], None]
CancelCallback = Callable[[], bool]

PROCESS_STATE_CATEGORY = "process_state"
PROCESS_STATE_CATEGORY_LABEL = "Process/Machine State"
PROCESS_STATE_METRIC_LABELS: dict[str, str] = {
    "process_spindle_rpm_smooth": "Spindle RPM (smoothed)",
    "process_spindle_rpm_raw": "Spindle RPM (raw)",
    "process_frot_hz_smooth": "f_rot (smoothed)",
    "process_frot_hz_raw": "f_rot (raw)",
    "process_fz_hz_smooth": "fz (smoothed)",
    "process_fz_hz_raw": "fz (raw)",
}
PROCESS_STATE_METRIC_NAMES: tuple[str, ...] = tuple(PROCESS_STATE_METRIC_LABELS.keys())

VISIBLE_METRIC_TIMELINE_NAMES = ("process_spindle_rpm_smooth", *PRELABEL_FEATURE_NAMES)

DEFAULT_METRIC_TIMELINE_NAMES: tuple[str, ...] = (
    "process_spindle_rpm_smooth",
    "rms",
    "ptp",
    "spec_entropy",
    "entropy_permutation",
    "order_tpf_harm_energy_ratio",
)
DEFAULT_TIMELINE_WINDOW_REVS = 4.0
DEFAULT_MIN_TIMELINE_WINDOW_SAMPLES = 128
DEFAULT_MAX_TIMELINE_WINDOW_SAMPLES = 4096


@dataclass(frozen=True)
class MetricTimelineMetricDefinition:
    """Metadata used by the UI to list selectable metric traces."""

    name: str
    label: str
    category: str
    category_label: str
    default_selected: bool = False


@dataclass(frozen=True)
class MetricTimelineTrack:
    """One scalar metric sampled at sliding-window centers."""

    name: str
    label: str
    category: str
    category_label: str
    times_s: np.ndarray
    values: np.ndarray
    finite_count: int
    robust_min: float
    robust_max: float


@dataclass(frozen=True)
class MetricTimelineResult:
    """Complete timeline result for a document and metric selection."""

    tracks: tuple[MetricTimelineTrack, ...]
    windows: tuple[tuple[int, int], ...]
    window_centers_s: np.ndarray
    window_size_samples: int
    step_samples: int
    axis: str
    source_metric_names: tuple[str, ...]


def available_metric_definitions() -> list[MetricTimelineMetricDefinition]:
    """Return the supported metric names shown in the picker."""

    default_names = set(DEFAULT_METRIC_TIMELINE_NAMES)
    return [
        MetricTimelineMetricDefinition(
            name=name,
            label=format_metric_label(name),
            category=_metric_category(name),
            category_label=_metric_group_label(name),
            default_selected=name in default_names,
        )
        for name in VISIBLE_METRIC_TIMELINE_NAMES
    ]


def default_metric_names() -> list[str]:
    """Return the curated default metric set in catalog order."""

    known = {definition.name for definition in available_metric_definitions()}
    return [name for name in DEFAULT_METRIC_TIMELINE_NAMES if name in known]


def format_metric_label(name: str) -> str:
    """Return a compact human-readable metric label for menus and lane titles."""

    text = str(name or "").strip()
    if not text:
        return "Metric"
    if text in PROCESS_STATE_METRIC_LABELS:
        return PROCESS_STATE_METRIC_LABELS[text]
    replacements = {
        "rms": "RMS",
        "ptp": "Peak-to-peak",
        "rpm": "RPM",
        "tpf": "TPF",
        "hz": "Hz",
        "frot": "f_rot",
        "fz": "fz",
    }
    parts = text.split("_")
    formatted: list[str] = []
    for part in parts:
        formatted.append(replacements.get(part.lower(), part.capitalize()))
    return " ".join(formatted)


def _is_process_state_metric(name: str) -> bool:
    return str(name or "") in PROCESS_STATE_METRIC_LABELS


def _metric_category(name: str) -> str:
    return PROCESS_STATE_CATEGORY if _is_process_state_metric(name) else get_feature_category(name)


def _metric_group_label(name: str) -> str:
    return PROCESS_STATE_CATEGORY_LABEL if _is_process_state_metric(name) else get_feature_group_label(name)


def compute_timeline_window_params(
    fs: float,
    rpm: float,
    *,
    window_revs: float = DEFAULT_TIMELINE_WINDOW_REVS,
    min_window_samples: int = DEFAULT_MIN_TIMELINE_WINDOW_SAMPLES,
    max_window_samples: int = DEFAULT_MAX_TIMELINE_WINDOW_SAMPLES,
    step_ratio: float = 0.5,
) -> tuple[int, int]:
    """Return the sliding-window size and step used for metric timelines.

    The timeline treats revolution count as the scientific window definition.
    Fixed sample limits are only guard rails: they prevent pathological windows
    when metadata is missing or when a recording is too short for a stable
    estimate, but they should not dominate normal encoder-backed recordings.
    """

    fs_value = float(fs or 0.0)
    rpm_value = float(rpm or 0.0)
    if fs_value <= 0:
        return max(8, int(min_window_samples)), max(1, int(min_window_samples * step_ratio))
    if rpm_value > 0:
        win = int(round((60.0 / rpm_value) * float(window_revs or DEFAULT_TIMELINE_WINDOW_REVS) * fs_value))
    else:
        win = int(0.2 * fs_value)
    win = max(int(min_window_samples), min(int(max_window_samples), win))
    if win % 2:
        win += 1
    step = max(1, int(win * max(0.05, min(0.95, float(step_ratio or 0.5)))))
    return max(8, win), step


def build_metric_timeline(
    *,
    signal_x: np.ndarray,
    fs: float,
    rpm: float,
    metric_names: Sequence[str] | None = None,
    signal_y: np.ndarray | None = None,
    signal_z: np.ndarray | None = None,
    axis: str = "x",
    num_teeth: int = 4,
    encoder_angles: np.ndarray | None = None,
    encoder_source: str | None = None,
    tooth_frequency_profile: dict | None = None,
    window_revs: float = DEFAULT_TIMELINE_WINDOW_REVS,
    min_window_samples: int = DEFAULT_MIN_TIMELINE_WINDOW_SAMPLES,
    max_window_samples: int = DEFAULT_MAX_TIMELINE_WINDOW_SAMPLES,
    step_ratio: float = 0.5,
    progress_callback: ProgressCallback | None = None,
    cancel_callback: CancelCallback | None = None,
    max_workers: int | None = None,
) -> MetricTimelineResult:
    """Compute selected scalar metrics over a complete signal.

    Parameters are intentionally close to the existing ML feature extraction
    helpers.  A caller can pass arbitrary metric names from the feature catalog;
    the function infers which optional metric groups are required and computes
    only those blocks.
    """

    source_signal_x = signal_x
    source_signal_y = signal_y
    source_signal_z = signal_z
    supported_names = set(PRELABEL_FEATURE_NAMES).union(PROCESS_STATE_METRIC_NAMES)
    selected_names = [
        name
        for name in dict.fromkeys(metric_names or default_metric_names())
        if name in supported_names
    ]
    if not selected_names:
        selected_names = default_metric_names()
    selected_feature_names = [name for name in selected_names if not _is_process_state_metric(name)]
    selected_process_names = [name for name in selected_names if _is_process_state_metric(name)]
    axis_key = normalize_axis_selection(axis, default="x")
    x = np.asarray(signal_x, dtype=float).reshape(-1)
    y = np.asarray(signal_y, dtype=float).reshape(-1) if signal_y is not None else None
    z = np.asarray(signal_z, dtype=float).reshape(-1) if signal_z is not None else None
    main_signal = compose_axis_selection_signal(axis_key, signal_x=x, signal_y=y, signal_z=z)
    if main_signal is None:
        main_signal = x

    n_samples = int(main_signal.size)
    if n_samples <= 0:
        return _empty_result(selected_names, axis_key)

    win, step = compute_timeline_window_params(
        fs,
        rpm,
        window_revs=window_revs,
        min_window_samples=min_window_samples,
        max_window_samples=max_window_samples,
        step_ratio=step_ratio,
    )
    starts = _window_starts(n_samples, win, step)
    expected_windows = tuple((int(start), int(min(n_samples, start + win))) for start in starts)
    feature_cache_context = make_feature_cache_context(
        signal=main_signal,
        signal_x=source_signal_x,
        signal_y=source_signal_y,
        signal_z=source_signal_z,
        fs=fs,
        rpm=rpm,
        num_teeth=num_teeth,
        axis=axis_key,
        encoder_angles=encoder_angles,
        encoder_source=encoder_source,
        tooth_frequency_profile=tooth_frequency_profile,
        window_size=win,
        step_size=step,
    )
    cached_feature_rows = lookup_feature_windows(
        feature_cache_context,
        selected_feature_names,
        expected_windows,
    )
    values_by_name: dict[str, list[float]] = {name: [] for name in selected_names}
    windows: list[tuple[int, int]] = []
    centers: list[float] = []
    last_percent = -1
    smoothed_frequency_profile = smooth_tooth_frequency_profile(
        tooth_frequency_profile,
        smooth_revolutions=4,
    )

    def _compute_window(start: int):
        if cancel_callback is not None and bool(cancel_callback()):
            raise InterruptedError("Metric timeline computation canceled.")
        end = min(n_samples, start + win)
        if end - start < 8:
            return None

        seg = main_signal[start:end]
        seg_x = _slice_optional(x, start, end)
        seg_y = _slice_optional(y, start, end)
        seg_z = _slice_optional(z, start, end)
        center_s = (float(start) + float(end)) * 0.5 / float(fs) if fs > 0 else float(start)
        feature_values = {}
        if selected_feature_names:
            cached_row = cached_feature_rows.get((int(start), int(end)))
            if cached_row is not None:
                feature_values = {
                    name: float(cached_row[index])
                    for index, name in enumerate(selected_feature_names)
                }
            else:
                feature_values = extract_feature_dict(
                    seg,
                    fs,
                    rpm,
                    axis_segment_x=seg_x,
                    axis_segment_y=seg_y,
                    axis_segment_z=seg_z,
                    num_teeth=int(num_teeth),
                    target_feature_names=selected_feature_names,
                )
        process_values = {}
        if selected_process_names:
            process_values = _process_state_values_at_time(
                center_s,
                raw_profile=tooth_frequency_profile,
                smoothed_profile=smoothed_frequency_profile,
                fs=fs,
                rpm=rpm,
                num_teeth=num_teeth,
            )
        return int(start), int(end), center_s, feature_values, process_values

    def _report_progress(completed: int, total_count: int) -> None:
        nonlocal last_percent
        if progress_callback is not None and total_count > 0:
            percent = int(round(completed / total_count * 100.0))
            if completed == 1 or completed == total_count or percent >= last_percent + 10:
                last_percent = percent
                progress_callback(
                    f"Computing metric timeline: {percent:d}% ({completed}/{total_count} windows)"
                )

    computed = parallel_map_ordered(
        _compute_window,
        starts,
        max_workers=max_workers,
        cancel_callback=cancel_callback,
        progress_callback=_report_progress,
        thread_name_prefix="metric-timeline",
    )
    feature_rows: list[list[float]] = []
    for result in computed:
        if result is None:
            continue
        start, end, center_s, feature_values, process_values = result
        for name in selected_names:
            source_values = process_values if _is_process_state_metric(name) else feature_values
            values_by_name[name].append(safe_float(source_values.get(name)))
        windows.append((int(start), int(end)))
        centers.append(center_s)
        if selected_feature_names:
            feature_rows.append(
                [safe_float(feature_values.get(name, 0.0), default=0.0) for name in selected_feature_names]
            )

    if selected_feature_names and feature_rows:
        store_feature_matrix(
            feature_cache_context,
            selected_feature_names,
            windows,
            np.asarray(feature_rows, dtype=float),
        )

    center_arr = np.asarray(centers, dtype=float)
    tracks = tuple(
        _build_track(name, np.asarray(values_by_name[name], dtype=float), center_arr)
        for name in selected_names
    )
    return MetricTimelineResult(
        tracks=tracks,
        windows=tuple(windows),
        window_centers_s=center_arr,
        window_size_samples=int(win),
        step_samples=int(step),
        axis=axis_key,
        source_metric_names=tuple(selected_names),
    )


def _interpolate_profile_value(
    profile: dict | None,
    key: str,
    sample_position: float,
    *,
    fs: float,
    fallback: float,
) -> float:
    """Interpolate a revolution-synchronous profile at one timeline center."""

    values = interpolate_tooth_frequency_profile(
        profile,
        key,
        np.asarray([float(sample_position)], dtype=float),
        fs=float(fs or 0.0),
        fallback_hz=float(fallback),
        out_of_profile_hz=0.0,
    )
    return float(values[0]) if values.size else float(fallback)


def _process_state_values_at_time(
    time_s: float,
    *,
    raw_profile: dict | None,
    smoothed_profile: dict | None,
    fs: float,
    rpm: float,
    num_teeth: int,
) -> dict[str, float]:
    """Return non-ML machine/process state metrics at one timeline center."""

    rpm_value = float(rpm or 0.0)
    tooth_count = int(num_teeth or 0)
    fallback_frot_hz = rpm_value / 60.0 if rpm_value > 0 else 0.0
    fallback_fz_hz = fallback_frot_hz * float(tooth_count) if tooth_count > 0 else 0.0
    sample_position = float(time_s) * float(fs or 0.0)

    raw_frot = _interpolate_profile_value(
        raw_profile,
        "rotation_hz",
        sample_position,
        fs=fs,
        fallback=fallback_frot_hz,
    )
    smooth_frot = _interpolate_profile_value(
        smoothed_profile,
        "rotation_hz",
        sample_position,
        fs=fs,
        fallback=raw_frot if raw_frot > 0 else fallback_frot_hz,
    )
    raw_fz = _interpolate_profile_value(
        raw_profile,
        "tooth_hz",
        sample_position,
        fs=fs,
        fallback=fallback_fz_hz,
    )
    smooth_fz = _interpolate_profile_value(
        smoothed_profile,
        "tooth_hz",
        sample_position,
        fs=fs,
        fallback=raw_fz if raw_fz > 0 else fallback_fz_hz,
    )

    return {
        "process_spindle_rpm_raw": raw_frot * 60.0,
        "process_spindle_rpm_smooth": smooth_frot * 60.0,
        "process_frot_hz_raw": raw_frot,
        "process_frot_hz_smooth": smooth_frot,
        "process_fz_hz_raw": raw_fz,
        "process_fz_hz_smooth": smooth_fz,
    }


def _empty_result(metric_names: Sequence[str], axis: str) -> MetricTimelineResult:
    tracks = tuple(
        _build_track(str(name), np.zeros(0, dtype=float), np.zeros(0, dtype=float))
        for name in metric_names
    )
    return MetricTimelineResult(
        tracks=tracks,
        windows=(),
        window_centers_s=np.zeros(0, dtype=float),
        window_size_samples=0,
        step_samples=0,
        axis=axis,
        source_metric_names=tuple(str(name) for name in metric_names),
    )


def _window_starts(n_samples: int, win: int, step: int) -> list[int]:
    """Return start indices, always including a tail window for full coverage."""

    if n_samples <= 0:
        return []
    if n_samples <= win:
        return [0]
    starts = list(range(0, max(1, n_samples - win + 1), max(1, step)))
    tail = max(0, n_samples - win)
    if not starts or starts[-1] != tail:
        starts.append(tail)
    return starts


def _slice_optional(values: np.ndarray | None, start: int, end: int) -> np.ndarray | None:
    if values is None:
        return None
    return np.asarray(values[start:end], dtype=float)


def _build_track(name: str, values: np.ndarray, times_s: np.ndarray) -> MetricTimelineTrack:
    finite_values = values[np.isfinite(values)]
    if finite_values.size:
        robust_min = float(np.percentile(finite_values, 5.0))
        robust_max = float(np.percentile(finite_values, 95.0))
        if abs(robust_max - robust_min) <= 1e-12:
            robust_min = float(np.min(finite_values))
            robust_max = float(np.max(finite_values))
    else:
        robust_min = 0.0
        robust_max = 0.0
    return MetricTimelineTrack(
        name=str(name),
        label=format_metric_label(name),
        category=_metric_category(name),
        category_label=_metric_group_label(name),
        times_s=np.asarray(times_s, dtype=float),
        values=np.asarray(values, dtype=float),
        finite_count=int(finite_values.size),
        robust_min=float(robust_min),
        robust_max=float(robust_max),
    )


def selected_metric_names_from_flags(
    definitions: Iterable[MetricTimelineMetricDefinition],
    checked_names: Iterable[str],
) -> list[str]:
    """Return checked metric names in canonical catalog order."""

    checked = set(str(name) for name in checked_names)
    return [definition.name for definition in definitions if definition.name in checked]
