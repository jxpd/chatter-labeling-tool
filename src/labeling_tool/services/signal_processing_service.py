# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

from collections import OrderedDict
from dataclasses import dataclass

import numpy as np
from scipy.signal import spectrogram

from labeling_tool.core.signal_processing import (
    calculate_fft,
    calculate_order_spectrum,
    calculate_real_cepstrum,
    apply_signal_processing,
    apply_signal_processing_to_domain,
    periodic_regression,
    prepare_legacy_orbit_signal,
)


@dataclass(frozen=True)
class RelativeSpectrogramResult:
    """Pre-rendered relative spectrogram and the bins used to create it.

    Spectrogram images in the UI are arranged as ``time x frequency``.  Values
    outside the requested frequency band are represented by ``NaN`` so the
    image renderer can leave them transparent instead of mixing absolute and
    relative dB values under one color scale.
    """

    image_db: np.ndarray
    reference_spectrum_db: np.ndarray
    reference_time_mask: np.ndarray
    compared_frequency_mask: np.ndarray


def _values_in_range(values, bounds: tuple[float, float]) -> np.ndarray:
    """Return an inclusive range mask, retaining very narrow valid selections."""

    coordinates = np.asarray(values, dtype=float).ravel()
    mask = np.zeros(coordinates.shape, dtype=bool)
    finite_mask = np.isfinite(coordinates)
    if not finite_mask.any():
        return mask

    low, high = sorted((float(bounds[0]), float(bounds[1])))
    finite_values = coordinates[finite_mask]
    data_low = float(np.min(finite_values))
    data_high = float(np.max(finite_values))
    if not np.isfinite(low) or not np.isfinite(high) or high < data_low or low > data_high:
        return mask

    low = max(low, data_low)
    high = min(high, data_high)
    mask = finite_mask & (coordinates >= low) & (coordinates <= high)
    if mask.any():
        return mask

    # A rectangle can legitimately be narrower than one spectrogram bin.  In
    # that case, use the closest bin instead of silently rejecting the drag.
    midpoint = 0.5 * (low + high)
    finite_indices = np.flatnonzero(finite_mask)
    nearest = finite_indices[int(np.argmin(np.abs(coordinates[finite_indices] - midpoint)))]
    mask[int(nearest)] = True
    return mask


def build_relative_spectrogram_db(
    image_db,
    times_s,
    frequencies_hz,
    *,
    reference_time_range_s: tuple[float, float],
    compared_frequency_range_hz: tuple[float, float] | None = None,
) -> RelativeSpectrogramResult | None:
    """Subtract a median reference spectrum from a cached dB spectrogram.

    Subtracting dB values is equivalent to displaying the logarithmic power
    ratio against the selected reference.  The operation is vectorized and
    deliberately works on the cached display matrix; it never recomputes the
    underlying short-time Fourier transform.
    """

    values_db = np.asarray(image_db, dtype=float)
    times = np.asarray(times_s, dtype=float).ravel()
    frequencies = np.asarray(frequencies_hz, dtype=float).ravel()
    if values_db.ndim != 2 or values_db.shape != (times.size, frequencies.size):
        return None
    if values_db.size == 0:
        return None

    time_mask = _values_in_range(times, reference_time_range_s)
    if compared_frequency_range_hz is None:
        frequency_mask = np.isfinite(frequencies)
    else:
        frequency_mask = _values_in_range(frequencies, compared_frequency_range_hz)
    if not time_mask.any() or not frequency_mask.any():
        return None

    selected_frequency_indices = np.flatnonzero(frequency_mask)
    reference_values = values_db[np.ix_(time_mask, frequency_mask)]
    reference_spectrum = np.nanmedian(reference_values, axis=0)
    valid_reference = np.isfinite(reference_spectrum)
    if not valid_reference.any():
        return None

    valid_frequency_indices = selected_frequency_indices[valid_reference]
    relative_image = np.full(values_db.shape, np.nan, dtype=np.float32)
    relative_image[:, valid_frequency_indices] = (
        values_db[:, valid_frequency_indices] - reference_spectrum[valid_reference]
    ).astype(np.float32, copy=False)

    full_reference_spectrum = np.full(frequencies.shape, np.nan, dtype=np.float32)
    full_reference_spectrum[valid_frequency_indices] = reference_spectrum[valid_reference]
    return RelativeSpectrogramResult(
        image_db=np.ascontiguousarray(relative_image),
        reference_spectrum_db=full_reference_spectrum,
        reference_time_mask=time_mask,
        compared_frequency_mask=frequency_mask,
    )


def symmetric_relative_db_levels(
    image_db,
    *,
    percentile: float = 98.0,
    minimum_limit_db: float = 1.0,
) -> tuple[float, float]:
    """Return robust symmetric color limits centered on zero dB difference."""

    values = np.asarray(image_db, dtype=float)
    finite_values = np.abs(values[np.isfinite(values)])
    minimum = max(float(minimum_limit_db), 1e-9)
    if finite_values.size == 0:
        limit = minimum
    else:
        bounded_percentile = min(100.0, max(0.0, float(percentile)))
        limit = max(minimum, float(np.percentile(finite_values, bounded_percentile)))
        if not np.isfinite(limit):
            limit = minimum
    return -limit, limit


def _spectrogram_window(fs: float) -> tuple[int, int]:
    if fs >= 20000:
        nperseg = 2048
    elif fs >= 5000:
        nperseg = 1024
    else:
        nperseg = 512
    noverlap = int(nperseg * 0.75)
    return int(nperseg), int(noverlap)


def build_spectrogram_cache_key(
    axis_key: str,
    sig_full,
    fs: float,
):
    nperseg, noverlap = _spectrogram_window(float(fs))
    return (
        axis_key,
        id(sig_full),
        int(len(sig_full)),
        float(fs),
        int(nperseg),
        int(noverlap),
    )


def compute_spectrogram(
    sig_full,
    fs: float,
    *,
    overlap_fraction: float | None = None,
    nfft_factor: int = 1,
    max_time_bins: int | None = None,
):
    """The spectrogram behind the display and, with the last three arguments,
    behind a figure export.

    On screen the grid is chosen for redraw speed: a hop of a quarter window and
    no zero padding are more than a monitor resolves. Printed at the width of a
    page the same array is visibly blocky, so an export samples the *same* short
    time transform more finely -- ``overlap_fraction`` in time, ``nfft_factor``
    in frequency. The window stays as it is, so the physical resolution of the
    analysis is unchanged and the figure still shows what the tool showed.
    ``max_time_bins`` keeps that from turning a long measurement into a sidecar
    of hundreds of megabytes.
    """

    fs = float(fs)
    nperseg, noverlap = _spectrogram_window(fs)
    if overlap_fraction is not None:
        noverlap = int(round(float(nperseg) * float(overlap_fraction)))
        noverlap = min(max(noverlap, 0), int(nperseg) - 1)
    if max_time_bins:
        hop = max(int(nperseg) - int(noverlap), 1)
        required_hop = int(np.ceil(len(sig_full) / float(max(int(max_time_bins), 1))))
        if required_hop > hop:
            noverlap = max(int(nperseg) - required_hop, 0)
    nfft = int(nperseg) * max(1, int(nfft_factor))
    f_spec, t_spec, sxx = spectrogram(
        sig_full,
        fs,
        nperseg=nperseg,
        noverlap=noverlap,
        nfft=nfft,
    )
    sxx_db = 10 * np.log10(sxx + 1e-10)
    return f_spec, t_spec, sxx_db


def get_cached_spectrogram(
    cache: OrderedDict,
    axis_key: str,
    sig_full,
    fs: float,
    cache_max_entries: int = 3,
):
    if sig_full is None or len(sig_full) <= 50:
        return None

    cache_key = build_spectrogram_cache_key(
        axis_key,
        sig_full,
        fs,
    )
    cached = cache.get(cache_key)
    if cached is not None:
        cache.move_to_end(cache_key)
        return cached

    cache[cache_key] = compute_spectrogram(
        sig_full,
        fs,
    )
    while len(cache) > cache_max_entries:
        cache.popitem(last=False)
    return cache[cache_key]
