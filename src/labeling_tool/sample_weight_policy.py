# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Configurable sample-weight policy for human and automatic labels."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from labeling_tool.label_schema import (
    DEFAULT_HUMAN_CONFIDENCE_WEIGHTS,
    HUMAN_CONFIDENCE_HIGH,
    HUMAN_CONFIDENCE_LEVELS,
    LABEL_REVIEW_CONFIRMED,
    LABEL_REVIEW_CORRECTED,
    LABEL_REVIEW_MANUAL,
    LABEL_REVIEW_STATUS_NAMES,
    LABEL_SOURCE_HEURISTIC_AUTO,
    LABEL_SOURCE_IMPORTED,
    LABEL_SOURCE_MANUAL_OVERRIDE,
    label_source_family,
    normalize_human_confidence_level,
)
from labeling_tool.runtime_config import get_runtime_value, set_runtime_value


WEIGHT_POLICY_CONFIG_KEY = "sample_weight_policy"


@dataclass
class WeightPolicy:
    """Versioned mapping from annotation metadata to training sample weights."""

    name: str = "human_auto_mass_cap_v1"
    human_weights: dict[str, float] = field(
        default_factory=lambda: dict(DEFAULT_HUMAN_CONFIDENCE_WEIGHTS)
    )
    auto_cap: float = 0.5
    max_auto_mass_ratio: float = 0.5
    include_auto_only: bool = True
    include_imported_as_human: bool = True
    default_human_level: str = HUMAN_CONFIDENCE_HIGH
    unknown_weight: float = 0.0
    max_segment_mass: float | None = None

    def normalized(self) -> "WeightPolicy":
        human_weights = {}
        for level in HUMAN_CONFIDENCE_LEVELS:
            try:
                human_weights[level] = float(self.human_weights.get(level, DEFAULT_HUMAN_CONFIDENCE_WEIGHTS[level]))
            except Exception:
                human_weights[level] = float(DEFAULT_HUMAN_CONFIDENCE_WEIGHTS[level])
        default_level = normalize_human_confidence_level(self.default_human_level) or HUMAN_CONFIDENCE_HIGH
        max_segment_mass = self.max_segment_mass
        if max_segment_mass in ("", None):
            max_segment_mass = None
        else:
            try:
                max_segment_mass = max(0.0, float(max_segment_mass))
            except Exception:
                max_segment_mass = None
        return WeightPolicy(
            name=str(self.name or "human_auto_mass_cap_v1"),
            human_weights=human_weights,
            auto_cap=max(0.0, float(self.auto_cap)),
            max_auto_mass_ratio=max(0.0, float(self.max_auto_mass_ratio)),
            include_auto_only=bool(self.include_auto_only),
            include_imported_as_human=bool(self.include_imported_as_human),
            default_human_level=default_level,
            unknown_weight=max(0.0, float(self.unknown_weight)),
            max_segment_mass=max_segment_mass,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self.normalized())

    @staticmethod
    def from_dict(data: dict[str, Any] | None) -> "WeightPolicy":
        if not isinstance(data, dict):
            return WeightPolicy()
        base = WeightPolicy()
        payload = {**base.to_dict(), **data}
        human_weights = dict(DEFAULT_HUMAN_CONFIDENCE_WEIGHTS)
        if isinstance(payload.get("human_weights"), dict):
            human_weights.update(payload["human_weights"])
        return WeightPolicy(
            name=payload.get("name", base.name),
            human_weights=human_weights,
            auto_cap=payload.get("auto_cap", base.auto_cap),
            max_auto_mass_ratio=payload.get("max_auto_mass_ratio", base.max_auto_mass_ratio),
            include_auto_only=payload.get("include_auto_only", base.include_auto_only),
            include_imported_as_human=payload.get("include_imported_as_human", base.include_imported_as_human),
            default_human_level=payload.get("default_human_level", base.default_human_level),
            unknown_weight=payload.get("unknown_weight", base.unknown_weight),
            max_segment_mass=payload.get("max_segment_mass", base.max_segment_mass),
        ).normalized()


def get_runtime_weight_policy() -> WeightPolicy:
    return WeightPolicy.from_dict(get_runtime_value(WEIGHT_POLICY_CONFIG_KEY, default={}))


def set_runtime_weight_policy(policy: WeightPolicy | dict[str, Any]) -> WeightPolicy:
    normalized = (
        policy.normalized()
        if isinstance(policy, WeightPolicy)
        else WeightPolicy.from_dict(policy)
    )
    set_runtime_value(WEIGHT_POLICY_CONFIG_KEY, normalized.to_dict())
    return normalized


def auto_confidence_from_proba(auto_proba) -> np.ndarray | None:
    if auto_proba is None:
        return None
    arr = np.asarray(auto_proba, dtype=float)
    if arr.ndim == 1:
        return np.clip(arr, 0.0, 1.0)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        return None
    return np.clip(np.max(arr, axis=1), 0.0, 1.0)


def compute_sample_weights(
    *,
    label_source=None,
    review_status=None,
    human_confidence=None,
    auto_proba=None,
    auto_confidence=None,
    policy: WeightPolicy | None = None,
    segments: list[tuple[int, int]] | None = None,
) -> np.ndarray:
    """Compute stable, global sample weights from annotation provenance.

    The auto mass scaling is intentionally computed once over the provided
    training split. Mini-batch pipelines should consume the resulting fixed
    weights rather than recalculating the auto scale per batch.
    """

    policy = (policy or get_runtime_weight_policy()).normalized()
    n = _infer_length(label_source, review_status, human_confidence, auto_proba, auto_confidence)
    if n <= 0:
        return np.zeros(0, dtype=float)

    source = _normalize_source_array(label_source, n)
    status = _normalize_status_array(review_status, n)
    confidence_level = _normalize_human_confidence_array(human_confidence, n, policy.default_human_level)

    weights = np.full(n, float(policy.unknown_weight), dtype=float)
    human_mask = np.isin(status, [LABEL_REVIEW_CONFIRMED, LABEL_REVIEW_CORRECTED, LABEL_REVIEW_MANUAL])
    human_mask |= source == LABEL_SOURCE_MANUAL_OVERRIDE
    if policy.include_imported_as_human:
        human_mask |= source == LABEL_SOURCE_IMPORTED

    for level, weight in policy.human_weights.items():
        weights[human_mask & (confidence_level == level)] = float(weight)
    fallback_level = normalize_human_confidence_level(policy.default_human_level) or HUMAN_CONFIDENCE_HIGH
    weights[human_mask & ~np.isin(confidence_level, list(HUMAN_CONFIDENCE_LEVELS))] = float(
        policy.human_weights.get(fallback_level, 0.9)
    )

    auto_mask = (source == LABEL_SOURCE_HEURISTIC_AUTO) & ~human_mask
    if policy.include_auto_only and np.any(auto_mask):
        auto_conf = auto_confidence_from_proba(auto_proba)
        if auto_conf is None:
            auto_conf = None if auto_confidence is None else np.asarray(auto_confidence, dtype=float).ravel()
        if auto_conf is None or auto_conf.size != n:
            auto_conf = np.ones(n, dtype=float)
        auto_raw = np.minimum(np.clip(auto_conf, 0.0, 1.0), float(policy.auto_cap))
        human_mass = float(np.sum(weights[human_mask]))
        auto_mass = float(np.sum(auto_raw[auto_mask]))
        if auto_mass > 1e-12 and human_mass > 1e-12:
            auto_scale = min(1.0, float(policy.max_auto_mass_ratio) * human_mass / auto_mass)
        elif auto_mass > 1e-12 and human_mass <= 1e-12:
            auto_scale = 1.0 if float(policy.max_auto_mass_ratio) > 0 else 0.0
        else:
            auto_scale = 0.0
        weights[auto_mask] = auto_scale * auto_raw[auto_mask]

    if policy.max_segment_mass is not None and segments:
        weights = apply_segment_mass_cap(weights, segments, float(policy.max_segment_mass))
    return weights


def apply_segment_mass_cap(
    weights,
    segments: list[tuple[int, int]],
    max_segment_mass: float,
) -> np.ndarray:
    out = np.asarray(weights, dtype=float).copy()
    cap = max(0.0, float(max_segment_mass))
    if cap <= 0.0:
        return out
    for start, end in segments:
        s = max(0, int(start))
        e = min(out.size, int(end))
        if e <= s:
            continue
        mass = float(np.sum(out[s:e]))
        if mass > cap and mass > 1e-12:
            out[s:e] *= cap / mass
    return out


def _infer_length(*arrays) -> int:
    for value in arrays:
        if value is None:
            continue
        arr = np.asarray(value)
        if arr.ndim > 0 and arr.shape[0] > 0:
            return int(arr.shape[0])
    return 0


def _normalize_source_array(value, n: int) -> np.ndarray:
    if value is None:
        return np.full(n, LABEL_SOURCE_IMPORTED, dtype=np.int16)
    arr = np.asarray(value)
    if arr.size != n:
        return np.full(n, LABEL_SOURCE_IMPORTED, dtype=np.int16)
    if np.issubdtype(arr.dtype, np.number):
        return arr.astype(np.int16, copy=False)
    mapped = np.full(n, LABEL_SOURCE_IMPORTED, dtype=np.int16)
    for index, item in enumerate(arr.astype(str).tolist()):
        family = label_source_family(item)
        if family == "auto":
            mapped[index] = LABEL_SOURCE_HEURISTIC_AUTO
        elif family == "human":
            mapped[index] = LABEL_SOURCE_MANUAL_OVERRIDE
        elif family == "unknown":
            mapped[index] = 0
        else:
            mapped[index] = LABEL_SOURCE_IMPORTED
    return mapped


def _normalize_status_array(value, n: int) -> np.ndarray:
    if value is None:
        return np.zeros(n, dtype=np.int8)
    arr = np.asarray(value)
    if arr.size != n:
        return np.zeros(n, dtype=np.int8)
    if np.issubdtype(arr.dtype, np.number):
        return arr.astype(np.int8, copy=False)
    mapped = np.zeros(n, dtype=np.int8)
    status_ids = {name: status_id for status_id, name in LABEL_REVIEW_STATUS_NAMES.items()}
    for index, item in enumerate(arr.astype(str).tolist()):
        mapped[index] = int(status_ids.get(str(item).strip().lower(), 0))
    return mapped


def _normalize_human_confidence_array(value, n: int, default_level: str) -> np.ndarray:
    default = normalize_human_confidence_level(default_level) or HUMAN_CONFIDENCE_HIGH
    if value is None:
        return np.full(n, default, dtype="<U8")
    arr = np.asarray(value)
    if arr.size != n:
        return np.full(n, default, dtype="<U8")
    out = np.full(n, default, dtype="<U8")
    for index, item in enumerate(arr.astype(str).tolist()):
        level = normalize_human_confidence_level(item)
        if level:
            out[index] = level
    return out
