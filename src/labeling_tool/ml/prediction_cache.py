# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""On-disk cache of ML feature matrices for fast repeat inference.

The slow part of ``predict_labels_ml`` is feature extraction, not prediction or
decoding. Caching the extracted feature matrix ``X`` (which does not depend on
the sequence-decoding settings) makes two things fast:

* re-opening the same measurement with the same model, and
* re-decoding after changing the post-processing override (the cached ``X`` is
  reused, only predict + decode re-run).

The cache is keyed by the model's content hash and the measurement signal's
content hash, so it is invalidated automatically when either the model is
retrained or the source file changes. It stores no human labels and never
touches the model bundle or the annotation JSONs.
"""

from __future__ import annotations

import hashlib
import json
import os
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from labeling_tool.io.label_io import get_label_export_dir
from labeling_tool.ml.model_gate import compute_model_sha256

_CACHE_SUBDIR = "ml_prediction_cache"
_model_hash_cache: dict[tuple, str] = {}


def _model_hash(model_path: str) -> Optional[str]:
    """SHA-256 of the model file, cached by (path, mtime, size) within a session."""
    try:
        stat = os.stat(model_path)
    except OSError:
        return None
    key = (os.path.abspath(model_path), stat.st_mtime_ns, stat.st_size)
    digest = _model_hash_cache.get(key)
    if digest is None:
        try:
            digest = compute_model_sha256(model_path)
        except Exception:
            return None
        _model_hash_cache[key] = digest
    return digest


def content_hash(*arrays: Any) -> Optional[str]:
    """Content hash of the provided signal arrays (order-sensitive)."""
    hasher = hashlib.sha256()
    seen = False
    for array in arrays:
        if array is None:
            continue
        arr = np.ascontiguousarray(np.asarray(array))
        hasher.update(str(arr.dtype).encode("utf-8"))
        hasher.update(str(arr.shape).encode("utf-8"))
        hasher.update(arr.tobytes())
        seen = True
    return hasher.hexdigest() if seen else None


def _cache_dir() -> str:
    return os.path.join(get_label_export_dir(), _CACHE_SUBDIR)


def _cache_path(model_hash: str, signal_hash: str) -> str:
    return os.path.join(_cache_dir(), f"{model_hash[:16]}_{signal_hash[:16]}.npz")


def load_feature_cache(
    model_path: str,
    signal_hash: Optional[str],
    params: Mapping[str, Any],
) -> Optional[tuple[np.ndarray, list]]:
    """Return ``(X, windows)`` if a valid cache entry exists, else ``None``."""
    model_hash = _model_hash(model_path)
    if not model_hash or not signal_hash:
        return None
    path = _cache_path(model_hash, signal_hash)
    if not os.path.exists(path):
        return None
    try:
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data["meta"]))
            if meta.get("params") != dict(params):
                return None
            features = np.asarray(data["X"])
            window_pairs = np.asarray(data["windows"], dtype=int)
    except Exception:
        return None
    windows = [(int(a), int(b)) for a, b in window_pairs.tolist()]
    return features, windows


def save_feature_cache(
    model_path: str,
    signal_hash: Optional[str],
    params: Mapping[str, Any],
    features: np.ndarray,
    windows: Sequence[tuple],
) -> None:
    """Persist ``(X, windows)`` for a (model, signal, params) combination."""
    model_hash = _model_hash(model_path)
    if not model_hash or not signal_hash:
        return
    try:
        os.makedirs(_cache_dir(), exist_ok=True)
        path = _cache_path(model_hash, signal_hash)
        meta = json.dumps(
            {
                "params": dict(params),
                "model_sha256": model_hash,
                "signal_sha256": signal_hash,
            },
            sort_keys=True,
        )
        window_pairs = np.asarray(
            [(int(a), int(b)) for a, b in windows], dtype=int
        ).reshape(-1, 2)
        tmp_path = f"{path}.{os.getpid()}.tmp"
        np.savez_compressed(
            tmp_path,
            X=np.ascontiguousarray(features),
            windows=window_pairs,
            meta=np.asarray(meta),
        )
        # np.savez appends .npz to the given name; rename that to the final path.
        os.replace(f"{tmp_path}.npz" if os.path.exists(f"{tmp_path}.npz") else tmp_path, path)
    except Exception:
        return


__all__ = [
    "content_hash",
    "load_feature_cache",
    "save_feature_cache",
]
