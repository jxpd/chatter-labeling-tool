# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Estimate an encoder angle scale from forced vibration harmonics.

The encoder factor is a multiplicative conversion from the raw encoder column
to spindle angle.  A factor error therefore moves every rotational harmonic by
the same *relative* amount.  This module estimates that common amount from the
acceleration spectra while using the encoder speed and cutter tooth count only
to identify the expected harmonic family.

The estimator deliberately works on several short-time spectra instead of the
globally strongest FFT bins.  A valid proposal must recur across time and be
supported by several tooth harmonics; isolated structural modes, chatter tones,
and modulation sidebands consequently have little influence on the result.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil, floor, log2, sqrt
from typing import Callable

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks, get_window, resample_poly


CancelCallback = Callable[[], bool] | None

DEFAULT_MAX_FREQUENCY_HZ = 2500.0
DEFAULT_SCALE_SEARCH_HALF_RANGE = 0.02
DEFAULT_SCALE_GRID_STEP = 2.0e-5
DEFAULT_MAX_TIME_FRAMES = 96
DEFAULT_TARGET_REVOLUTIONS_PER_FRAME = 32.0
DEFAULT_MIN_WINDOW_SAMPLES = 1024
DEFAULT_MAX_WINDOW_SAMPLES = 8192
DEFAULT_MIN_PEAK_PROMINENCE_DB = 4.0
DEFAULT_MAX_PEAKS_PER_GUIDE = 3
DEFAULT_MIN_SUPPORTED_HARMONICS = 4


@dataclass(frozen=True)
class SpectralHarmonicEvidence:
    """One axis/harmonic family's consolidated evidence for the scale fit."""

    axis: str
    tooth_harmonic: int
    scale_ratio: float
    expected_frequency_hz: float
    observed_frequency_hz: float
    prominence_db: float
    persistence: float
    dispersion_ratio: float
    matched_frames: int
    eligible_frames: int


@dataclass(frozen=True)
class SpectralEncoderFactorEstimate:
    """Result returned to the Info page, including unavailable diagnostics."""

    available: bool
    reason: str | None
    current_factor: float | None
    proposed_factor: float | None
    scale_ratio: float | None
    encoder_rpm_mean: float | None
    vibration_rpm_mean: float | None
    confidence: str
    confidence_score: float
    ci95_half_width: float | None
    residual_rms_hz: float | None
    harmonic_count: int
    axis_count: int
    matched_peak_count: int
    time_frame_count: int
    frequency_resolution_hz: float | None
    evidence: tuple[SpectralHarmonicEvidence, ...] = ()
    method: str = "spectrogram harmonic-comb fit"


@dataclass(frozen=True)
class _PeakCandidate:
    frame_index: int
    scale_ratio: float
    expected_frequency_hz: float
    observed_frequency_hz: float
    prominence_db: float


def _unavailable(
    reason: str,
    *,
    current_factor: float | None = None,
    encoder_rpm_mean: float | None = None,
) -> SpectralEncoderFactorEstimate:
    return SpectralEncoderFactorEstimate(
        available=False,
        reason=str(reason),
        current_factor=current_factor,
        proposed_factor=None,
        scale_ratio=None,
        encoder_rpm_mean=encoder_rpm_mean,
        vibration_rpm_mean=None,
        confidence="unavailable",
        confidence_score=0.0,
        ci95_half_width=None,
        residual_rms_hz=None,
        harmonic_count=0,
        axis_count=0,
        matched_peak_count=0,
        time_frame_count=0,
        frequency_resolution_hz=None,
    )


def _raise_if_cancelled(cancel_callback: CancelCallback) -> None:
    if cancel_callback is not None and bool(cancel_callback()):
        raise InterruptedError("Spectral encoder-factor estimation canceled.")


def _finite_centered_signal(signal) -> np.ndarray:
    values = np.asarray(signal, dtype=float).ravel()
    if values.size == 0:
        return values
    finite = np.isfinite(values)
    if not np.any(finite):
        return np.zeros_like(values)
    if not np.all(finite):
        replacement = float(np.median(values[finite]))
        values = np.where(finite, values, replacement)
    return np.ascontiguousarray(values - float(np.mean(values)), dtype=float)


def _profile_arrays(profile: dict | None, fs: float) -> tuple[np.ndarray, np.ndarray]:
    if not profile:
        return np.zeros(0, dtype=float), np.zeros(0, dtype=float)
    rotation_hz = np.asarray(profile.get("rotation_hz", np.zeros(0)), dtype=float).ravel()
    times_s = np.asarray(profile.get("center_times_s", np.zeros(0)), dtype=float).ravel()
    if times_s.size != rotation_hz.size:
        centers = np.asarray(profile.get("center_samples", np.zeros(0)), dtype=float).ravel()
        times_s = centers / float(fs) if centers.size == rotation_hz.size else np.zeros(0)
    if times_s.size != rotation_hz.size:
        return np.zeros(0, dtype=float), np.zeros(0, dtype=float)
    valid = np.isfinite(times_s) & np.isfinite(rotation_hz) & (rotation_hz > 0.0)
    if not np.any(valid):
        return np.zeros(0, dtype=float), np.zeros(0, dtype=float)
    times_s = times_s[valid]
    rotation_hz = rotation_hz[valid]
    order = np.argsort(times_s)
    return np.ascontiguousarray(times_s[order]), np.ascontiguousarray(rotation_hz[order])


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    values = np.asarray(values, dtype=float).ravel()
    weights = np.asarray(weights, dtype=float).ravel()
    valid = np.isfinite(values) & np.isfinite(weights) & (weights > 0.0)
    if not np.any(valid):
        return float(np.median(values[np.isfinite(values)])) if np.any(np.isfinite(values)) else 0.0
    values = values[valid]
    weights = weights[valid]
    order = np.argsort(values)
    values = values[order]
    weights = weights[order]
    cutoff = 0.5 * float(np.sum(weights))
    return float(values[min(int(np.searchsorted(np.cumsum(weights), cutoff)), values.size - 1)])


def _power_of_two_window(target: float, signal_length: int) -> int:
    upper = min(DEFAULT_MAX_WINDOW_SAMPLES, int(signal_length))
    if upper < DEFAULT_MIN_WINDOW_SAMPLES:
        return upper
    exponent = int(round(log2(max(float(DEFAULT_MIN_WINDOW_SAMPLES), float(target)))))
    value = 1 << max(0, exponent)
    return int(np.clip(value, DEFAULT_MIN_WINDOW_SAMPLES, upper))


def _quadratic_peak_frequency(db_spectrum: np.ndarray, peak_index: int, df_hz: float) -> float:
    index = int(peak_index)
    if index <= 0 or index >= len(db_spectrum) - 1:
        return float(index) * float(df_hz)
    left = float(db_spectrum[index - 1])
    center = float(db_spectrum[index])
    right = float(db_spectrum[index + 1])
    denominator = left - 2.0 * center + right
    if not np.isfinite(denominator) or abs(denominator) <= 1e-15:
        offset = 0.0
    else:
        offset = float(np.clip(0.5 * (left - right) / denominator, -0.5, 0.5))
    return (float(index) + offset) * float(df_hz)


def _axis_candidates(
    signal,
    *,
    axis: str,
    fs: float,
    profile_times_s: np.ndarray,
    profile_rotation_hz: np.ndarray,
    fallback_rotation_hz: float,
    num_teeth: int,
    max_frequency_hz: float,
    scale_half_range: float,
    cancel_callback: CancelCallback,
) -> tuple[dict[tuple[str, int], list[_PeakCandidate]], dict[tuple[str, int], int], float, int]:
    x = _finite_centered_signal(signal)
    if x.size < DEFAULT_MIN_WINDOW_SAMPLES or float(np.std(x)) <= 1e-12:
        return {}, {}, 0.0, 0

    target_fs = float(fs)
    # Integer polyphase decimation includes an anti-alias filter and avoids doing
    # expensive high-rate FFT work above the calibration band.
    decimation = max(1, int(floor(float(fs) / max(2.5 * max_frequency_hz, 1.0))))
    if decimation > 1:
        _raise_if_cancelled(cancel_callback)
        x = resample_poly(x, 1, decimation)
        target_fs = float(fs) / float(decimation)

    target_window = DEFAULT_TARGET_REVOLUTIONS_PER_FRAME * target_fs / fallback_rotation_hz
    window_length = _power_of_two_window(target_window, x.size)
    if window_length < DEFAULT_MIN_WINDOW_SAMPLES:
        return {}, {}, 0.0, 0
    nfft = int(4 * window_length)
    df_hz = target_fs / float(nfft)
    window = get_window("hann", window_length, fftbins=True).astype(float)
    window_power = max(float(np.sum(window**2)), 1e-18)

    if x.size <= window_length:
        starts = np.array([0], dtype=int)
    else:
        natural_hop = max(1, window_length // 4)
        natural_count = 1 + (x.size - window_length) // natural_hop
        if natural_count <= DEFAULT_MAX_TIME_FRAMES:
            starts = np.arange(0, x.size - window_length + 1, natural_hop, dtype=int)
        else:
            starts = np.unique(
                np.linspace(0, x.size - window_length, DEFAULT_MAX_TIME_FRAMES).round().astype(int)
            )

    frequencies_hz = np.fft.rfftfreq(nfft, d=1.0 / target_fs)
    max_row = int(np.searchsorted(frequencies_hz, max_frequency_hz, side="right"))
    max_row = min(max_row, frequencies_hz.size)
    if max_row < 3:
        return {}, {}, df_hz, int(starts.size)

    groups: dict[tuple[str, int], list[_PeakCandidate]] = {}
    eligible_counts: dict[tuple[str, int], int] = {}
    peak_distance_bins = max(1, int(round(max(1.0, 0.15 * fallback_rotation_hz) / df_hz)))

    for frame_index, start in enumerate(starts):
        _raise_if_cancelled(cancel_callback)
        segment = x[int(start) : int(start) + window_length]
        segment = segment - float(np.mean(segment))
        spectrum = np.fft.rfft(segment * window, n=nfft)
        power = (np.abs(spectrum) ** 2) / window_power
        power = np.asarray(power[:max_row], dtype=float)
        positive = power[power > 0.0]
        floor_power = max(float(np.percentile(positive, 1.0)) * 1e-6, 1e-30) if positive.size else 1e-30
        db_spectrum = 10.0 * np.log10(power + floor_power)
        peaks, properties = find_peaks(
            db_spectrum,
            prominence=DEFAULT_MIN_PEAK_PROMINENCE_DB,
            distance=peak_distance_bins,
        )
        if peaks.size == 0:
            continue
        prominences = np.asarray(properties.get("prominences", np.zeros(peaks.size)), dtype=float)
        refined_hz = np.array(
            [_quadratic_peak_frequency(db_spectrum, int(index), df_hz) for index in peaks],
            dtype=float,
        )

        center_time_s = (float(start) + 0.5 * float(window_length - 1)) / target_fs
        if profile_times_s.size:
            rotation_hz = float(
                np.interp(
                    center_time_s,
                    profile_times_s,
                    profile_rotation_hz,
                    left=float(profile_rotation_hz[0]),
                    right=float(profile_rotation_hz[-1]),
                )
            )
        else:
            rotation_hz = float(fallback_rotation_hz)
        tooth_hz = rotation_hz * float(num_teeth)
        if tooth_hz <= 0.0:
            continue
        max_harmonic = int(floor(max_frequency_hz / tooth_hz))
        for harmonic in range(1, max_harmonic + 1):
            expected_hz = float(harmonic) * tooth_hz
            # The half-tooth-spacing bound prevents a high-order corridor from
            # accidentally including the neighboring harmonic.
            half_width_hz = min(
                expected_hz * float(scale_half_range),
                0.45 * tooth_hz,
            )
            key = (str(axis), int(harmonic))
            eligible_counts[key] = eligible_counts.get(key, 0) + 1
            lo = int(np.searchsorted(refined_hz, expected_hz - half_width_hz, side="left"))
            hi = int(np.searchsorted(refined_hz, expected_hz + half_width_hz, side="right"))
            if hi <= lo:
                continue
            candidate_indices = np.arange(lo, hi, dtype=int)
            if candidate_indices.size > DEFAULT_MAX_PEAKS_PER_GUIDE:
                strongest = np.argsort(prominences[candidate_indices])[-DEFAULT_MAX_PEAKS_PER_GUIDE:]
                candidate_indices = candidate_indices[strongest]
            target = groups.setdefault(key, [])
            for candidate_index in candidate_indices:
                observed_hz = float(refined_hz[candidate_index])
                target.append(
                    _PeakCandidate(
                        frame_index=int(frame_index),
                        scale_ratio=observed_hz / expected_hz,
                        expected_frequency_hz=expected_hz,
                        observed_frequency_hz=observed_hz,
                        prominence_db=float(prominences[candidate_index]),
                    )
                )
    return groups, eligible_counts, float(df_hz), int(starts.size)


def _consolidate_evidence(
    candidate_groups: dict[tuple[str, int], list[_PeakCandidate]],
    eligible_counts: dict[tuple[str, int], int],
    *,
    scale_half_range: float,
    grid_step: float,
    frequency_resolution_hz: float,
) -> tuple[float | None, list[SpectralHarmonicEvidence]]:
    grid_min = 1.0 - float(scale_half_range)
    grid_max = 1.0 + float(scale_half_range)
    bin_edges = np.arange(grid_min - 0.5 * grid_step, grid_max + grid_step, grid_step)
    if bin_edges.size < 3:
        return None, []
    grid = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    combined_density = np.zeros(grid.size, dtype=float)

    usable_groups: dict[tuple[str, int], list[_PeakCandidate]] = {}
    for key, candidates in candidate_groups.items():
        if not candidates:
            continue
        ratios = np.asarray([candidate.scale_ratio for candidate in candidates], dtype=float)
        prominences = np.asarray([candidate.prominence_db for candidate in candidates], dtype=float)
        valid = (
            np.isfinite(ratios)
            & np.isfinite(prominences)
            & (ratios >= grid_min)
            & (ratios <= grid_max)
        )
        if not np.any(valid):
            continue
        selected = [candidate for candidate, keep in zip(candidates, valid) if keep]
        ratios = ratios[valid]
        weights = np.clip(prominences[valid] - DEFAULT_MIN_PEAK_PROMINENCE_DB + 1.0, 1.0, 30.0)
        histogram, _ = np.histogram(ratios, bins=bin_edges, weights=weights)
        total = float(np.sum(histogram))
        if total <= 0.0:
            continue
        # Every axis/harmonic family contributes one unit of mass.  A single
        # resonance repeated in many frames therefore cannot outvote broad
        # agreement across distinct harmonic orders.
        combined_density += gaussian_filter1d(histogram / total, sigma=5.0, mode="constant")
        usable_groups[key] = selected

    if not usable_groups or not np.any(combined_density > 0.0):
        return None, []
    initial_scale = float(grid[int(np.argmax(combined_density))])

    evidence: list[SpectralHarmonicEvidence] = []
    for key, candidates in usable_groups.items():
        axis, harmonic = key
        expected_values = np.asarray(
            [candidate.expected_frequency_hz for candidate in candidates],
            dtype=float,
        )
        representative_expected = float(np.median(expected_values))
        tolerance = max(
            8.0 * float(grid_step),
            1.5 * float(frequency_resolution_hz) / max(representative_expected, 1e-9),
        )

        # Keep at most one peak per time frame: whichever agrees best with the
        # common scale.  This prevents a noisy frame with several local peaks
        # from receiving extra weight.
        by_frame: dict[int, _PeakCandidate] = {}
        for candidate in candidates:
            if abs(candidate.scale_ratio - initial_scale) > tolerance:
                continue
            previous = by_frame.get(candidate.frame_index)
            if previous is None or abs(candidate.scale_ratio - initial_scale) < abs(
                previous.scale_ratio - initial_scale
            ):
                by_frame[candidate.frame_index] = candidate
        matches = list(by_frame.values())
        eligible = int(eligible_counts.get(key, 0))
        if not matches or eligible <= 0:
            continue
        persistence = len(matches) / float(eligible)
        if persistence < 0.12:
            continue
        ratios = np.asarray([candidate.scale_ratio for candidate in matches], dtype=float)
        weights = np.asarray(
            [
                max(1.0, candidate.prominence_db - DEFAULT_MIN_PEAK_PROMINENCE_DB + 1.0)
                for candidate in matches
            ],
            dtype=float,
        )
        group_ratio = _weighted_median(ratios, weights)
        dispersion = 1.4826 * _weighted_median(np.abs(ratios - group_ratio), weights)
        expected_hz = _weighted_median(
            np.asarray([candidate.expected_frequency_hz for candidate in matches]),
            weights,
        )
        evidence.append(
            SpectralHarmonicEvidence(
                axis=str(axis),
                tooth_harmonic=int(harmonic),
                scale_ratio=float(group_ratio),
                expected_frequency_hz=float(expected_hz),
                observed_frequency_hz=float(group_ratio * expected_hz),
                prominence_db=float(_weighted_median(
                    np.asarray([candidate.prominence_db for candidate in matches]), weights
                )),
                persistence=float(persistence),
                dispersion_ratio=float(dispersion),
                matched_frames=int(len(matches)),
                eligible_frames=eligible,
            )
        )
    return initial_scale, evidence


def estimate_encoder_factor_from_vibration(
    *,
    signal_x,
    signal_y=None,
    signal_z=None,
    fs: float,
    num_teeth: int,
    current_sensor_factor: float,
    tooth_frequency_profile: dict | None = None,
    encoder_rpm: float | None = None,
    max_frequency_hz: float = DEFAULT_MAX_FREQUENCY_HZ,
    scale_search_half_range: float = DEFAULT_SCALE_SEARCH_HALF_RANGE,
    cancel_callback: CancelCallback = None,
) -> SpectralEncoderFactorEstimate:
    """Propose an encoder factor from persistent tooth-harmonic vibration peaks.

    ``scale_ratio`` corrects the already-applied encoder factor, so the final
    proposal is ``current_sensor_factor * scale_ratio``.  The nominal/commanded
    RPM is intentionally not used in the fit.
    """

    try:
        fs_value = float(fs)
        factor_value = float(current_sensor_factor)
        teeth = int(num_teeth)
    except (TypeError, ValueError):
        return _unavailable("invalid calibration metadata")
    if fs_value <= 0.0 or factor_value <= 0.0 or teeth <= 0:
        return _unavailable("invalid calibration metadata", current_factor=factor_value)

    profile_times_s, profile_rotation_hz = _profile_arrays(tooth_frequency_profile, fs_value)
    if profile_rotation_hz.size:
        fallback_rotation_hz = float(np.mean(profile_rotation_hz))
        encoder_rpm_mean = float(fallback_rotation_hz * 60.0)
        relative_profile_span = (
            float(np.percentile(profile_rotation_hz, 95.0) - np.percentile(profile_rotation_hz, 5.0))
            / max(float(np.median(profile_rotation_hz)), 1e-12)
        )
        if relative_profile_span <= 0.002:
            # At essentially constant speed, fractional-wrap estimates still
            # contain small revolution-to-revolution quantization jitter.  A
            # short-time FFT averages that jitter, so pairing each frame with a
            # single noisy revolution would bias the scale.  The global encoder
            # mean is the physically matching reference in this regime.
            profile_times_s = np.zeros(0, dtype=float)
            profile_rotation_hz = np.zeros(0, dtype=float)
    elif encoder_rpm is not None and float(encoder_rpm) > 0.0:
        fallback_rotation_hz = float(encoder_rpm) / 60.0
        encoder_rpm_mean = float(encoder_rpm)
    else:
        return _unavailable("no usable encoder-speed profile", current_factor=factor_value)

    nyquist_hz = 0.5 * fs_value
    band_max_hz = min(float(max_frequency_hz), 0.96 * nyquist_hz)
    tooth_hz = fallback_rotation_hz * float(teeth)
    if band_max_hz < 4.0 * tooth_hz:
        return _unavailable(
            "fewer than four tooth harmonics are observable below Nyquist",
            current_factor=factor_value,
            encoder_rpm_mean=encoder_rpm_mean,
        )

    axes = (("x", signal_x), ("y", signal_y), ("z", signal_z))
    all_groups: dict[tuple[str, int], list[_PeakCandidate]] = {}
    all_eligible: dict[tuple[str, int], int] = {}
    resolutions: list[float] = []
    frame_counts: list[int] = []
    for axis, signal in axes:
        if signal is None:
            continue
        _raise_if_cancelled(cancel_callback)
        groups, eligible, resolution_hz, frame_count = _axis_candidates(
            signal,
            axis=axis,
            fs=fs_value,
            profile_times_s=profile_times_s,
            profile_rotation_hz=profile_rotation_hz,
            fallback_rotation_hz=fallback_rotation_hz,
            num_teeth=teeth,
            max_frequency_hz=band_max_hz,
            scale_half_range=float(scale_search_half_range),
            cancel_callback=cancel_callback,
        )
        all_groups.update(groups)
        all_eligible.update(eligible)
        if resolution_hz > 0.0:
            resolutions.append(float(resolution_hz))
        if frame_count > 0:
            frame_counts.append(int(frame_count))

    if not all_groups or not resolutions:
        return _unavailable(
            "no sufficiently prominent vibration peaks were found",
            current_factor=factor_value,
            encoder_rpm_mean=encoder_rpm_mean,
        )

    frequency_resolution_hz = float(max(resolutions))
    initial_scale, evidence = _consolidate_evidence(
        all_groups,
        all_eligible,
        scale_half_range=float(scale_search_half_range),
        grid_step=DEFAULT_SCALE_GRID_STEP,
        frequency_resolution_hz=frequency_resolution_hz,
    )
    if initial_scale is None or not evidence:
        return _unavailable(
            "no persistent common harmonic spacing was found",
            current_factor=factor_value,
            encoder_rpm_mean=encoder_rpm_mean,
        )

    ratios = np.asarray([item.scale_ratio for item in evidence], dtype=float)
    expected_hz = np.asarray([item.expected_frequency_hz for item in evidence], dtype=float)
    base_weights = np.asarray(
        [
            max(item.persistence, 0.05)
            * np.sqrt(max(item.prominence_db, 1.0))
            / max(item.dispersion_ratio, 2.0e-5)
            for item in evidence
        ],
        dtype=float,
    )
    robust_center = _weighted_median(ratios, base_weights)
    robust_mad = 1.4826 * _weighted_median(np.abs(ratios - robust_center), base_weights)
    inlier_tolerance = max(4.0 * robust_mad, 3.0e-4)
    inliers = np.abs(ratios - robust_center) <= inlier_tolerance
    evidence = [item for item, keep in zip(evidence, inliers) if keep]
    if not evidence:
        return _unavailable(
            "harmonic candidates did not agree on one scale factor",
            current_factor=factor_value,
            encoder_rpm_mean=encoder_rpm_mean,
        )

    unique_harmonics = {item.tooth_harmonic for item in evidence}
    unique_axes = {item.axis for item in evidence}
    if len(unique_harmonics) < DEFAULT_MIN_SUPPORTED_HARMONICS:
        return _unavailable(
            f"only {len(unique_harmonics)} distinct tooth harmonics supported the fit",
            current_factor=factor_value,
            encoder_rpm_mean=encoder_rpm_mean,
        )

    ratios = np.asarray([item.scale_ratio for item in evidence], dtype=float)
    expected_hz = np.asarray([item.expected_frequency_hz for item in evidence], dtype=float)
    weights = np.asarray(
        [
            max(item.persistence, 0.05)
            * np.sqrt(max(item.prominence_db, 1.0))
            / max(item.dispersion_ratio, 2.0e-5)
            for item in evidence
        ],
        dtype=float,
    )
    # Weighted zero-intercept fit of observed versus expected frequency.
    numerator = float(np.sum(weights * expected_hz * (ratios * expected_hz)))
    denominator = float(np.sum(weights * expected_hz**2))
    scale_ratio = numerator / denominator if denominator > 0.0 else float(robust_center)
    residual_hz = (ratios - scale_ratio) * expected_hz
    residual_rms_hz = sqrt(float(np.sum(weights * residual_hz**2) / np.sum(weights)))

    ratio_residual = ratios - scale_ratio
    ratio_sigma = 1.4826 * _weighted_median(np.abs(ratio_residual), weights)
    resolution_floor = frequency_resolution_hz / (
        sqrt(12.0) * max(sqrt(float(np.sum(expected_hz**2))), 1e-12)
    )
    standard_error = max(
        ratio_sigma / sqrt(max(1, len(evidence))),
        resolution_floor,
        0.5 * DEFAULT_SCALE_GRID_STEP,
    )
    ci95_half_width = 1.96 * standard_error * factor_value

    median_persistence = float(np.median([item.persistence for item in evidence]))
    median_prominence = float(np.median([item.prominence_db for item in evidence]))
    relative_residual = sqrt(float(np.average(ratio_residual**2, weights=weights)))
    harmonic_score = float(np.clip((len(unique_harmonics) - 3) / 9.0, 0.0, 1.0))
    axis_score = {1: 0.55, 2: 0.82}.get(len(unique_axes), 1.0)
    persistence_score = float(np.clip(median_persistence / 0.65, 0.0, 1.0))
    prominence_score = float(np.clip((median_prominence - 3.0) / 9.0, 0.0, 1.0))
    residual_score = float(np.exp(-relative_residual / 5.0e-4))
    confidence_score = float(
        np.clip(
            0.28 * harmonic_score
            + 0.18 * axis_score
            + 0.20 * persistence_score
            + 0.14 * prominence_score
            + 0.20 * residual_score,
            0.0,
            1.0,
        )
    )
    if confidence_score >= 0.75:
        confidence = "high"
    elif confidence_score >= 0.50:
        confidence = "medium"
    else:
        confidence = "low"

    proposed_factor = factor_value * scale_ratio
    matched_peak_count = int(sum(item.matched_frames for item in evidence))
    return SpectralEncoderFactorEstimate(
        available=True,
        reason=None,
        current_factor=factor_value,
        proposed_factor=float(proposed_factor),
        scale_ratio=float(scale_ratio),
        encoder_rpm_mean=float(encoder_rpm_mean),
        vibration_rpm_mean=float(encoder_rpm_mean * scale_ratio),
        confidence=confidence,
        confidence_score=confidence_score,
        ci95_half_width=float(ci95_half_width),
        residual_rms_hz=float(residual_rms_hz),
        harmonic_count=int(len(unique_harmonics)),
        axis_count=int(len(unique_axes)),
        matched_peak_count=matched_peak_count,
        time_frame_count=int(max(frame_counts) if frame_counts else 0),
        frequency_resolution_hz=frequency_resolution_hz,
        evidence=tuple(evidence),
    )


__all__ = [
    "SpectralEncoderFactorEstimate",
    "SpectralHarmonicEvidence",
    "estimate_encoder_factor_from_vibration",
]
