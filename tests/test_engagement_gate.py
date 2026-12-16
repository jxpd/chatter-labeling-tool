# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Tests for the machine-calibrated engagement gate."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from labeling_tool.ml.engagement_gate import (
    apply_engagement_gate,
    build_engagement_mask,
    infer_adaptive_rms_threshold,
)


BASELINE = {
    "rms_median": 10.0,
    "rms_mad_sigma": 2.0,
    "tpf_ratio_median": 0.01,
    "tpf_ratio_mad_sigma": 0.005,
}


def test_tpf_ratio_alone_does_not_mark_low_energy_window_engaged() -> None:
    mask = build_engagement_mask(
        rms=np.array([10.5]),
        tpf_ratio=np.array([0.10]),
        baseline=BASELINE,
        k_mad=3.0,
        tpf_rms_guard_k_mad=1.0,
    )

    assert mask.tolist() == [False]


def test_tpf_ratio_can_mark_moderately_elevated_rms_engaged() -> None:
    mask = build_engagement_mask(
        rms=np.array([12.5]),
        tpf_ratio=np.array([0.10]),
        baseline=BASELINE,
        k_mad=3.0,
        tpf_rms_guard_k_mad=1.0,
    )

    assert mask.tolist() == [True]


def test_high_rms_marks_window_engaged_without_tpf_evidence() -> None:
    mask = build_engagement_mask(
        rms=np.array([17.0]),
        tpf_ratio=np.array([0.0]),
        baseline=BASELINE,
        k_mad=3.0,
        tpf_rms_guard_k_mad=1.0,
    )

    assert mask.tolist() == [True]


def test_adaptive_rms_threshold_handles_lower_gain_measurement() -> None:
    rms = np.concatenate(
        [
            np.linspace(1.8, 2.2, 20),
            np.linspace(11.0, 14.0, 20),
        ]
    )
    tpf = np.concatenate(
        [
            np.zeros(20),
            np.full(20, 0.10),
        ]
    )

    threshold = infer_adaptive_rms_threshold(
        rms,
        tpf,
        tpf_threshold=0.025,
    )
    mask = build_engagement_mask(
        rms=rms,
        tpf_ratio=tpf,
        baseline=BASELINE,
        k_mad=3.0,
        tpf_rms_guard_k_mad=1.0,
    )

    assert threshold is not None
    assert 2.2 < threshold < 11.0
    assert mask.tolist() == [False] * 20 + [True] * 20


def test_adaptive_rms_threshold_rejects_split_without_tpf_contrast() -> None:
    rms = np.concatenate(
        [
            np.linspace(1.8, 2.2, 20),
            np.linspace(11.0, 14.0, 20),
        ]
    )
    tpf = np.full(40, 0.10)

    threshold = infer_adaptive_rms_threshold(
        rms,
        tpf,
        tpf_threshold=0.025,
    )

    assert threshold is None


def test_adaptive_rms_gate_can_be_disabled() -> None:
    rms = np.concatenate(
        [
            np.linspace(1.8, 2.2, 20),
            np.linspace(11.0, 14.0, 20),
        ]
    )
    tpf = np.concatenate(
        [
            np.zeros(20),
            np.full(20, 0.10),
        ]
    )

    mask = build_engagement_mask(
        rms=rms,
        tpf_ratio=tpf,
        baseline=BASELINE,
        k_mad=3.0,
        tpf_rms_guard_k_mad=100.0,
        adaptive_rms_enabled=False,
    )

    assert mask.tolist() == [False] * 40


def test_apply_gate_forces_low_energy_tpf_false_positive_to_air_cut(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        "labeling_tool.ml.engagement_gate."
        "compute_window_engagement_features",
        lambda *args, **kwargs: (
            np.array([10.5, 17.0]),
            np.array([0.10, 0.0]),
        ),
    )

    gated, engaged = apply_engagement_gate(
        raw_preds=np.array([0, 1]),
        windows=[(0, 8), (8, 16)],
        signal=np.zeros(16),
        fs=100.0,
        rpm=3000.0,
        n_teeth=3,
        baseline=BASELINE,
        k_mad=3.0,
        tpf_rms_guard_k_mad=1.0,
    )

    assert engaged.tolist() == [False, True]
    assert gated.tolist() == [3, 1]
