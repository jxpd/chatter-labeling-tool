# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Bounded in-memory caches shared by ML and metric calculations."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import threading
from typing import Iterable
import weakref

import numpy as np


FEATURE_CACHE_MAX_BYTES = 256 * 1024 * 1024
FEATURE_CACHE_MAX_ENTRIES = 8


def _root_array(value) -> np.ndarray | None:
    if value is None:
        return None
    array = np.asarray(value)
    while isinstance(array.base, np.ndarray):
        array = array.base
    return array


def _array_signature(value) -> tuple | None:
    if value is None:
        return None
    array = np.asarray(value)
    pointer = int(array.__array_interface__["data"][0]) if array.size else 0
    return (
        pointer,
        tuple(int(item) for item in array.shape),
        tuple(int(item) for item in array.strides),
        str(array.dtype),
    )


def _profile_signature(profile: dict | None) -> tuple:
    if not isinstance(profile, dict):
        return (None,)
    return (
        id(profile),
        str(profile.get("source") or ""),
        int(profile.get("smoothing_window_revolutions", 0) or 0),
        _array_signature(profile.get("center_samples")),
        _array_signature(profile.get("rotation_hz")),
        _array_signature(profile.get("tooth_hz")),
        _array_signature(profile.get("wrap_samples")),
    )


@dataclass(frozen=True)
class FeatureCacheContext:
    key: tuple
    roots: tuple[weakref.ReferenceType[np.ndarray], ...]

    def is_alive(self) -> bool:
        return all(reference() is not None for reference in self.roots)


def make_feature_cache_context(
    *,
    signal,
    signal_x,
    signal_y,
    signal_z,
    fs: float,
    rpm: float,
    num_teeth: int,
    axis: str,
    encoder_angles=None,
    encoder_source: str | None = None,
    tooth_frequency_profile: dict | None = None,
    window_size: int,
    step_size: int,
) -> FeatureCacheContext:
    # ``signal`` is a deterministic composition of the selected axis arrays,
    # but that composition is often a fresh copy in ML and metric callers.
    # The source-axis signatures plus ``axis`` therefore form the stable,
    # cross-page identity; retaining the temporary composition would make the
    # cache entry die as soon as the ML load worker returns.
    values = (signal_x, signal_y, signal_z, encoder_angles)
    roots: list[weakref.ReferenceType[np.ndarray]] = []
    seen: set[int] = set()
    for value in values:
        root = _root_array(value)
        if root is None or id(root) in seen:
            continue
        seen.add(id(root))
        roots.append(weakref.ref(root))
    profile = tooth_frequency_profile if isinstance(tooth_frequency_profile, dict) else None
    if profile is not None:
        for name in ("center_samples", "rotation_hz", "tooth_hz", "wrap_samples"):
            root = _root_array(profile.get(name))
            if root is None or id(root) in seen:
                continue
            seen.add(id(root))
            roots.append(weakref.ref(root))
    key = (
        _array_signature(signal_x),
        _array_signature(signal_y),
        _array_signature(signal_z),
        float(fs),
        float(rpm or 0.0),
        int(num_teeth or 0),
        str(axis or "x").lower(),
        _array_signature(encoder_angles),
        str(encoder_source or ""),
        _profile_signature(profile),
        int(window_size),
        int(step_size),
    )
    return FeatureCacheContext(key=key, roots=tuple(roots))


@dataclass
class _FeatureMatrixEntry:
    context: FeatureCacheContext
    feature_names: tuple[str, ...]
    windows: tuple[tuple[int, int], ...]
    matrix: np.ndarray

    @property
    def size_bytes(self) -> int:
        return int(self.matrix.nbytes)


_FEATURE_MATRIX_CACHE: OrderedDict[tuple, _FeatureMatrixEntry] = OrderedDict()
_FEATURE_MATRIX_CACHE_BYTES = 0
_FEATURE_MATRIX_CACHE_LOCK = threading.RLock()


def _remove_dead_entries() -> None:
    global _FEATURE_MATRIX_CACHE_BYTES
    dead = [key for key, entry in _FEATURE_MATRIX_CACHE.items() if not entry.context.is_alive()]
    for key in dead:
        entry = _FEATURE_MATRIX_CACHE.pop(key)
        _FEATURE_MATRIX_CACHE_BYTES -= entry.size_bytes


def store_feature_matrix(
    context: FeatureCacheContext,
    feature_names: Iterable[str],
    windows: Iterable[tuple[int, int]],
    matrix,
) -> None:
    """Store raw feature rows while bounding total cache memory."""

    global _FEATURE_MATRIX_CACHE_BYTES
    names = tuple(str(name) for name in feature_names)
    window_tuple = tuple((int(start), int(end)) for start, end in windows)
    values = np.asarray(matrix, dtype=float)
    if (
        not context.is_alive()
        or values.ndim != 2
        or values.shape != (len(window_tuple), len(names))
        or values.nbytes > FEATURE_CACHE_MAX_BYTES
    ):
        return
    cached_values = np.ascontiguousarray(values).copy()
    cached_values.setflags(write=False)
    cache_key = (context.key, names, window_tuple)
    entry = _FeatureMatrixEntry(context, names, window_tuple, cached_values)
    with _FEATURE_MATRIX_CACHE_LOCK:
        _remove_dead_entries()
        previous = _FEATURE_MATRIX_CACHE.pop(cache_key, None)
        if previous is not None:
            _FEATURE_MATRIX_CACHE_BYTES -= previous.size_bytes
        _FEATURE_MATRIX_CACHE[cache_key] = entry
        _FEATURE_MATRIX_CACHE_BYTES += entry.size_bytes
        while (
            len(_FEATURE_MATRIX_CACHE) > FEATURE_CACHE_MAX_ENTRIES
            or _FEATURE_MATRIX_CACHE_BYTES > FEATURE_CACHE_MAX_BYTES
        ):
            _key, removed = _FEATURE_MATRIX_CACHE.popitem(last=False)
            _FEATURE_MATRIX_CACHE_BYTES -= removed.size_bytes


def lookup_feature_windows(
    context: FeatureCacheContext,
    feature_names: Iterable[str],
    windows: Iterable[tuple[int, int]],
) -> dict[tuple[int, int], np.ndarray]:
    """Return cached requested features by exact window, preserving name order."""

    requested_names = tuple(str(name) for name in feature_names)
    requested_windows = {(int(start), int(end)) for start, end in windows}
    if not requested_names or not requested_windows:
        return {}
    result: dict[tuple[int, int], np.ndarray] = {}
    with _FEATURE_MATRIX_CACHE_LOCK:
        _remove_dead_entries()
        for cache_key, entry in reversed(list(_FEATURE_MATRIX_CACHE.items())):
            if entry.context.key != context.key or not entry.context.is_alive():
                continue
            index_by_name = {name: index for index, name in enumerate(entry.feature_names)}
            if any(name not in index_by_name for name in requested_names):
                continue
            columns = [index_by_name[name] for name in requested_names]
            for row, window in enumerate(entry.windows):
                if window in requested_windows and window not in result:
                    result[window] = entry.matrix[row, columns]
            _FEATURE_MATRIX_CACHE.move_to_end(cache_key)
            if len(result) == len(requested_windows):
                break
    return result


def clear_feature_matrix_cache() -> None:
    global _FEATURE_MATRIX_CACHE_BYTES
    with _FEATURE_MATRIX_CACHE_LOCK:
        _FEATURE_MATRIX_CACHE.clear()
        _FEATURE_MATRIX_CACHE_BYTES = 0
