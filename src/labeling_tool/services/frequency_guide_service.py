# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Shared helpers for tooth-frequency guide lines in both UIs."""

from __future__ import annotations

import numpy as np

from labeling_tool.core.data_utils import smooth_tooth_frequency_profile
from labeling_tool.ui.constants import (
    FFT_SPINDLE_GUIDE_COLOR,
    FFT_TOOTH_GUIDE_COLOR,
    SPECTROGRAM_SPINDLE_GUIDE_COLOR,
    SPECTROGRAM_TOOTH_GUIDE_COLOR,
)


def get_nominal_tooth_frequency_hz(rpm: float, num_teeth: int) -> float:
    if rpm is None or rpm <= 0 or num_teeth is None or num_teeth <= 0:
        return 0.0
    return float(rpm) * float(num_teeth) / 60.0


def get_tooth_frequency_profile_for_range(
    profile: dict | None,
    *,
    start: int | None = None,
    end: int | None = None,
    total_samples: int | None = None,
) -> dict | None:
    if not profile:
        return None

    center_samples = np.asarray(profile.get("center_samples", np.zeros(0, dtype=float)))
    if center_samples.size == 0:
        return None

    start_idx = 0 if start is None else int(max(0, start))
    stop_default = int(total_samples) if total_samples is not None else int(center_samples[-1]) + 1
    end_idx = stop_default if end is None else int(max(start_idx, end))
    mask = (center_samples >= start_idx) & (center_samples < end_idx)
    if not np.any(mask):
        return None

    subset = {}
    for key, value in profile.items():
        arr = np.asarray(value)
        if arr.ndim == 1 and len(arr) == len(center_samples):
            subset[key] = arr[mask].copy()
        else:
            subset[key] = value
    return subset


def summarize_rotation_profile_for_range(
    profile: dict | None,
    *,
    start: int | None = None,
    end: int | None = None,
    total_samples: int | None = None,
) -> dict | None:
    if not profile:
        return None

    rev_starts = np.asarray(profile.get("rev_starts", np.zeros(0, dtype=int)), dtype=int)
    rev_ends = np.asarray(profile.get("rev_ends", np.zeros(0, dtype=int)), dtype=int)
    rotation_hz = np.asarray(profile.get("rotation_hz", np.zeros(0, dtype=float)), dtype=float)
    if rev_starts.size == 0 or rev_starts.size != rev_ends.size or rev_starts.size != rotation_hz.size:
        return None

    start_idx = 0 if start is None else int(max(0, start))
    stop_default = int(total_samples) if total_samples is not None else int(np.max(rev_ends))
    end_idx = stop_default if end is None else int(max(start_idx, end))
    mask = (rev_ends > start_idx) & (rev_starts < end_idx)
    if not np.any(mask):
        return None

    values = rotation_hz[mask]
    if values.size == 0:
        return None

    rpm_values = values * 60.0
    return {
        "count": int(values.size),
        "rotation_hz_mean": float(np.mean(values)),
        "rotation_hz_median": float(np.median(values)),
        "rotation_hz_min": float(np.min(values)),
        "rotation_hz_max": float(np.max(values)),
        "rpm_mean": float(np.mean(rpm_values)),
        "rpm_median": float(np.median(rpm_values)),
        "rpm_min": float(np.min(rpm_values)),
        "rpm_max": float(np.max(rpm_values)),
        "rpm_p05": float(np.percentile(rpm_values, 5.0)),
        "rpm_p95": float(np.percentile(rpm_values, 95.0)),
    }


def _build_dynamic_axis_group(
    base_values: np.ndarray,
    *,
    max_freq: float,
    line_color: str,
    legend_label: str,
    info_label: str,
    label_suffix: str,
    state_key: str,
) -> dict | None:
    values = np.asarray(base_values, dtype=float)
    finite_values = values[np.isfinite(values) & (values > 0.0)]
    if finite_values.size == 0:
        return None

    # All statistics scale linearly with the harmonic order.  Computing the
    # multiplied profile and then min/max/median for every order made guide
    # preparation O(profile_points * harmonics), despite the plot only needing
    # three scalars per harmonic.
    base_low = float(np.min(finite_values))
    base_high = float(np.max(finite_values))
    base_center = float(np.median(finite_values))
    max_harmonic = int(np.floor(float(max_freq) / base_low))
    guides: list[dict] = []
    for harmonic_idx in range(1, max_harmonic + 1):
        guides.append(
            {
                "mode": "dynamic",
                #"label": f"{harmonic_idx}x {label_suffix}",
                "label": f"{harmonic_idx}x",
                "color": line_color,
                "low": base_low * float(harmonic_idx),
                "high": min(base_high * float(harmonic_idx), float(max_freq)),
                "center": base_center * float(harmonic_idx),
            }
        )

    if not guides:
        return None

    return {
        "guides": guides,
        "legend_label": legend_label,
        "legend_color": line_color,
        "info_text": (
            f"{info_label}: {base_center:.1f} Hz "
            f"[{base_low:.1f}, {base_high:.1f}]"
        ),
        "state_key": state_key,
    }


def _build_nominal_axis_group(
    base_frequency_hz: float,
    *,
    max_freq: float,
    line_color: str,
    legend_label: str,
    info_label: str,
    label_suffix: str,
    state_key: str,
) -> dict | None:
    base_frequency_hz = float(base_frequency_hz)
    if base_frequency_hz <= 0:
        return None

    guides: list[dict] = []
    harmonic_idx = 1
    while True:
        harmonic = base_frequency_hz * float(harmonic_idx)
        if harmonic > max_freq:
            break
        guides.append(
            {
                "mode": "nominal",
                #"label": f"{harmonic_idx}x {label_suffix}",
                "label": f"{harmonic_idx}x",
                "color": line_color,
                "center": float(harmonic),
            }
        )
        harmonic_idx += 1

    if not guides:
        return None

    return {
        "guides": guides,
        "legend_label": legend_label,
        "legend_color": line_color,
        "info_text": f"{info_label}: {base_frequency_hz:.1f} Hz",
        "state_key": state_key,
    }


def _build_dynamic_track_group(
    base_values: np.ndarray,
    times_s: np.ndarray,
    *,
    max_freq: float,
    line_color: str,
    legend_label: str,
    label_suffix: str,
    state_key: str,
    visible_time_range: tuple[float, float] | None = None,
) -> dict | None:
    values = np.asarray(base_values, dtype=float)
    times = np.asarray(times_s, dtype=float)
    if values.size == 0 or values.size != times.size:
        return None

    valid_values = values[np.isfinite(values) & (values > 0.0)]
    if valid_values.size == 0:
        return None
    max_harmonic = int(np.floor(float(max_freq) / float(np.min(valid_values))))
    if max_harmonic < 1:
        return None

    return {
        # Keep one compact base profile and defer multiplication, time-range
        # clipping, and display downsampling to the renderer.  The previous
        # representation copied two full arrays for every harmonic and could
        # retain hundreds of MiB through legend callbacks.
        "track_batch": {
            "mode": "dynamic",
            "times": times,
            "base_freqs": values,
            "orders": np.arange(1, max_harmonic + 1, dtype=int),
            "label_suffix": label_suffix,
            "visible_time_range": visible_time_range,
        },
        "legend_label": legend_label,
        "legend_color": line_color,
        "state_key": state_key,
    }


def _build_nominal_track_group(
    base_frequency_hz: float,
    *,
    max_freq: float,
    line_color: str,
    legend_label: str,
    label_suffix: str,
    state_key: str,
) -> dict | None:
    base_frequency_hz = float(base_frequency_hz)
    if base_frequency_hz <= 0:
        return None

    max_harmonic = int(np.floor(float(max_freq) / base_frequency_hz))
    if max_harmonic < 1:
        return None

    return {
        "track_batch": {
            "mode": "nominal",
            "times": None,
            "base_freqs": np.asarray([base_frequency_hz], dtype=float),
            "orders": np.arange(1, max_harmonic + 1, dtype=int),
            "label_suffix": label_suffix,
        },
        "legend_label": legend_label,
        "legend_color": line_color,
        "state_key": state_key,
    }


def _split_axis_group(
    group: dict | None,
    *,
    base_label: str,
    multiples_label: str,
    base_state_key: str,
    multiples_state_key: str,
    base_info_text: str | None = None,
) -> list[dict]:
    if not group:
        return []

    guides = list(group.get("guides", []))
    if not guides:
        return []

    groups: list[dict] = []
    base_guide = dict(guides[0])
    base_guide["label"] = base_label
    groups.append(
        {
            "guides": [base_guide],
            "legend_label": base_label,
            "legend_color": group.get("legend_color"),
            "info_text": base_info_text or group.get("info_text"),
            "state_key": base_state_key,
            "checked": True,
        }
    )

    if len(guides) > 1:
        groups.append(
            {
                "guides": [dict(guide) for guide in guides[1:]],
                "legend_label": multiples_label,
                "legend_color": group.get("legend_color"),
                "info_text": None,
                "state_key": multiples_state_key,
                "checked": multiples_label == "xfz", # Default to showing multiples for tooth frequency, but not spindle frequency.
            }
        )
    return groups


def _split_track_group(
    group: dict | None,
    *,
    base_label: str,
    multiples_label: str,
    base_state_key: str,
    multiples_state_key: str,
    multiples_checked: bool = False,
) -> list[dict]:
    if not group:
        return []

    track_batch = group.get("track_batch")
    if not isinstance(track_batch, dict):
        return []
    orders = np.asarray(track_batch.get("orders", np.zeros(0, dtype=int)), dtype=int)
    if orders.size == 0:
        return []

    groups: list[dict] = []
    base_batch = dict(track_batch)
    base_batch["orders"] = orders[:1]
    base_batch["base_label"] = base_label
    groups.append(
        {
            "track_batch": base_batch,
            "legend_label": base_label,
            "legend_color": group.get("legend_color"),
            "state_key": base_state_key,
            "checked": True,
        }
    )

    if orders.size > 1:
        multiples_batch = dict(track_batch)
        multiples_batch["orders"] = orders[1:]
        multiples_batch["base_label"] = None
        groups.append(
            {
                "track_batch": multiples_batch,
                "legend_label": multiples_label,
                "legend_color": group.get("legend_color"),
                "state_key": multiples_state_key,
                "checked": bool(multiples_checked),
            }
        )
    return groups


def build_frequency_axis_guides(
    profile: dict | None,
    *,
    rpm: float,
    num_teeth: int,
    start: int | None = None,
    end: int | None = None,
    total_samples: int | None = None,
    max_freq: float = 2500.0,
) -> dict:
    spindle_groups: list[dict] = []
    tooth_groups: list[dict] = []
    profile = smooth_tooth_frequency_profile(profile, smooth_revolutions=4)

    subset = get_tooth_frequency_profile_for_range(
        profile,
        start=start,
        end=end,
        total_samples=total_samples,
    )
    tooth_hz = np.asarray((subset or {}).get("tooth_hz", np.zeros(0, dtype=float)), dtype=float)
    rotation_hz = np.asarray((subset or {}).get("rotation_hz", np.zeros(0, dtype=float)), dtype=float)

    if tooth_hz.size > 0:
        tooth_group = _build_dynamic_axis_group(
            tooth_hz,
            max_freq=max_freq,
            line_color=FFT_TOOTH_GUIDE_COLOR,
            legend_label="fz",
            info_label="fz(t)",
            label_suffix="fz",
            state_key="fft_tooth_all",
        )
        tooth_groups.extend(
            _split_axis_group(
                tooth_group,
                base_label="fz",
                multiples_label="xfz",
                base_state_key="fft_tooth_base",
                multiples_state_key="fft_tooth_multiples",
                base_info_text=tooth_group.get("info_text") if tooth_group is not None else None,
            )
        )
    if rotation_hz.size > 0:
        spindle_group = _build_dynamic_axis_group(
            rotation_hz,
            max_freq=max_freq,
            line_color=FFT_SPINDLE_GUIDE_COLOR,
            legend_label="f_rot",
            info_label="f_rot(t)",
            label_suffix="f_rot",
            state_key="fft_spindle_all",
        )
        spindle_groups.extend(
            _split_axis_group(
                spindle_group,
                base_label="f_rot",
                multiples_label="xf_rot",
                base_state_key="fft_spindle_base",
                multiples_state_key="fft_spindle_multiples",
                base_info_text=spindle_group.get("info_text") if spindle_group is not None else None,
            )
        )
    if spindle_groups or tooth_groups:
        return {"groups": [*spindle_groups, *tooth_groups]}

    nominal_fz = get_nominal_tooth_frequency_hz(rpm, num_teeth)
    if nominal_fz > 0:
        tooth_group = _build_nominal_axis_group(
            nominal_fz,
            max_freq=max_freq,
            line_color=FFT_TOOTH_GUIDE_COLOR,
            legend_label="fz",
            info_label="fz nominal",
            label_suffix="fz",
            state_key="fft_tooth_all",
        )
        tooth_groups.extend(
            _split_axis_group(
                tooth_group,
                base_label="fz",
                multiples_label="xfz",
                base_state_key="fft_tooth_base",
                multiples_state_key="fft_tooth_multiples",
                base_info_text=tooth_group.get("info_text") if tooth_group is not None else None,
            )
        )

    nominal_rotation_hz = float(rpm) / 60.0 if rpm is not None and rpm > 0 else 0.0
    if nominal_rotation_hz > 0:
        spindle_group = _build_nominal_axis_group(
            nominal_rotation_hz,
            max_freq=max_freq,
            line_color=FFT_SPINDLE_GUIDE_COLOR,
            legend_label="f_rot",
            info_label="f_rot nominal",
            label_suffix="f_rot",
            state_key="fft_spindle_all",
        )
        spindle_groups.extend(
            _split_axis_group(
                spindle_group,
                base_label="f_rot",
                multiples_label="xf_rot",
                base_state_key="fft_spindle_base",
                multiples_state_key="fft_spindle_multiples",
                base_info_text=spindle_group.get("info_text") if spindle_group is not None else None,
            )
        )
    return {"groups": [*spindle_groups, *tooth_groups]}


def build_spectrogram_guides(
    profile: dict | None,
    *,
    rpm: float,
    num_teeth: int,
    max_freq: float = 2500.0,
    visible_time_range: tuple[float, float] | None = None,
) -> dict:
    spindle_groups: list[dict] = []
    tooth_groups: list[dict] = []
    profile = smooth_tooth_frequency_profile(profile, smooth_revolutions=4)

    tooth_hz = np.asarray((profile or {}).get("tooth_hz", np.zeros(0, dtype=float)), dtype=float)
    rotation_hz = np.asarray((profile or {}).get("rotation_hz", np.zeros(0, dtype=float)), dtype=float)
    times_s = np.asarray((profile or {}).get("center_times_s", np.zeros(0, dtype=float)), dtype=float)
    if tooth_hz.size > 0 and tooth_hz.size == times_s.size:
        tooth_group = _build_dynamic_track_group(
            tooth_hz,
            times_s,
            max_freq=max_freq,
            line_color=SPECTROGRAM_TOOTH_GUIDE_COLOR,
            legend_label="fz",
            label_suffix="fz",
            state_key="spectrogram_tooth_all",
            visible_time_range=visible_time_range,
        )
        tooth_groups.extend(
            _split_track_group(
                tooth_group,
                base_label="fz",
                multiples_label="xfz",
                base_state_key="spectrogram_tooth_base",
                multiples_state_key="spectrogram_tooth_multiples",
            )
        )
    if rotation_hz.size > 0 and rotation_hz.size == times_s.size:
        spindle_group = _build_dynamic_track_group(
            rotation_hz,
            times_s,
            max_freq=max_freq,
            line_color=SPECTROGRAM_SPINDLE_GUIDE_COLOR,
            legend_label="f_rot",
            label_suffix="f_rot",
            state_key="spectrogram_spindle_all",
            visible_time_range=visible_time_range,
        )
        spindle_groups.extend(
            _split_track_group(
                spindle_group,
                base_label="f_rot",
                multiples_label="xf_rot",
                base_state_key="spectrogram_spindle_base",
                multiples_state_key="spectrogram_spindle_multiples",
            )
        )
    if spindle_groups or tooth_groups:
        return {"groups": [*spindle_groups, *tooth_groups]}

    nominal_fz = get_nominal_tooth_frequency_hz(rpm, num_teeth)
    if nominal_fz > 0:
        tooth_group = _build_nominal_track_group(
            nominal_fz,
            max_freq=max_freq,
            line_color=SPECTROGRAM_TOOTH_GUIDE_COLOR,
            legend_label="fz",
            label_suffix="fz",
            state_key="spectrogram_tooth_all",
        )
        tooth_groups.extend(
            _split_track_group(
                tooth_group,
                base_label="fz",
                multiples_label="xfz",
                base_state_key="spectrogram_tooth_base",
                multiples_state_key="spectrogram_tooth_multiples",
            )
        )

    nominal_rotation_hz = float(rpm) / 60.0 if rpm is not None and rpm > 0 else 0.0
    if nominal_rotation_hz > 0:
        spindle_group = _build_nominal_track_group(
            nominal_rotation_hz,
            max_freq=max_freq,
            line_color=SPECTROGRAM_SPINDLE_GUIDE_COLOR,
            legend_label="f_rot",
            label_suffix="f_rot",
            state_key="spectrogram_spindle_all",
        )
        spindle_groups.extend(
            _split_track_group(
                spindle_group,
                base_label="f_rot",
                multiples_label="xf_rot",
                base_state_key="spectrogram_spindle_base",
                multiples_state_key="spectrogram_spindle_multiples",
            )
        )
    return {"groups": [*spindle_groups, *tooth_groups]}
