# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Save-time engagement fill tests."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from labeling_tool.label_schema import (
    ENGAGEMENT_OUTSIDE_MATERIAL,
    ENGAGEMENT_STEADY,
    ENGAGEMENT_UNKNOWN,
    HUMAN_CONFIDENCE_HIGH,
    LABEL_REVIEW_MANUAL,
    LABEL_REVIEW_UNREVIEWED,
    LABEL_SOURCE_HEURISTIC_AUTO,
    LABEL_SOURCE_MANUAL_OVERRIDE,
    STABILITY_NA,
    STABILITY_STABLE,
    STABILITY_TRANSITION,
)
from labeling_tool.ui.document_loader import (
    apply_unknown_engagement_save_fill,
    summarize_unreviewed_auto_labels,
    summarize_unknown_engagement_save_fill,
)


class DummyDocument:
    def __init__(self):
        self.engagement_labels = np.array(
            [
                ENGAGEMENT_UNKNOWN,
                ENGAGEMENT_UNKNOWN,
                ENGAGEMENT_UNKNOWN,
                ENGAGEMENT_OUTSIDE_MATERIAL,
            ],
            dtype=int,
        )
        self.engagement_confidence = np.zeros(4, dtype=float)
        self.engagement_source = np.zeros(4, dtype=np.int8)
        self.engagement_review_status = np.zeros(4, dtype=np.int8)
        self.engagement_human_confidence = np.full(4, "", dtype="<U8")
        self.stability_labels = np.array(
            [STABILITY_NA, STABILITY_STABLE, STABILITY_TRANSITION, STABILITY_NA],
            dtype=int,
        )
        self.dirty = False
        self.synced = False

    def sync_legacy_labels_from_tracks(self) -> None:
        self.synced = True


def test_unknown_engagement_save_fill_only_marks_remaining_unknown_without_stability_as_air_cut() -> None:
    document = DummyDocument()

    summary = summarize_unknown_engagement_save_fill(document)

    assert summary == {
        "total_samples": 1,
        "air_cut_samples": 1,
        "air_cut_intervals": 1,
    }

    applied = apply_unknown_engagement_save_fill(document)

    assert applied == summary
    assert document.engagement_labels.tolist() == [
        ENGAGEMENT_OUTSIDE_MATERIAL,
        ENGAGEMENT_UNKNOWN,
        ENGAGEMENT_UNKNOWN,
        ENGAGEMENT_OUTSIDE_MATERIAL,
    ]
    assert document.engagement_source[:3].tolist() == [LABEL_SOURCE_MANUAL_OVERRIDE, 0, 0]
    assert document.engagement_review_status[:3].tolist() == [LABEL_REVIEW_MANUAL, 0, 0]
    assert document.engagement_human_confidence[:3].tolist() == [HUMAN_CONFIDENCE_HIGH, "", ""]
    assert document.synced is True
    assert document.dirty is True


def test_unreviewed_auto_summary_counts_process_and_stability_independently() -> None:
    document = DummyDocument()
    document.engagement_labels = np.array(
        [ENGAGEMENT_OUTSIDE_MATERIAL, ENGAGEMENT_STEADY, ENGAGEMENT_STEADY, ENGAGEMENT_STEADY],
        dtype=int,
    )
    document.engagement_source = np.array(
        [
            LABEL_SOURCE_HEURISTIC_AUTO,
            LABEL_SOURCE_HEURISTIC_AUTO,
            LABEL_SOURCE_MANUAL_OVERRIDE,
            LABEL_SOURCE_HEURISTIC_AUTO,
        ],
        dtype=np.int8,
    )
    document.engagement_review_status = np.array(
        [
            LABEL_REVIEW_UNREVIEWED,
            LABEL_REVIEW_UNREVIEWED,
            LABEL_REVIEW_MANUAL,
            LABEL_REVIEW_UNREVIEWED,
        ],
        dtype=np.int8,
    )
    document.stability_labels = np.array(
        [STABILITY_NA, STABILITY_STABLE, STABILITY_STABLE, STABILITY_TRANSITION],
        dtype=int,
    )
    document.stability_source = np.array(
        [
            LABEL_SOURCE_HEURISTIC_AUTO,
            LABEL_SOURCE_HEURISTIC_AUTO,
            LABEL_SOURCE_HEURISTIC_AUTO,
            LABEL_SOURCE_MANUAL_OVERRIDE,
        ],
        dtype=np.int8,
    )
    document.stability_review_status = np.array(
        [
            LABEL_REVIEW_UNREVIEWED,
            LABEL_REVIEW_UNREVIEWED,
            LABEL_REVIEW_UNREVIEWED,
            LABEL_REVIEW_MANUAL,
        ],
        dtype=np.int8,
    )

    assert summarize_unreviewed_auto_labels(document) == {
        "total_samples": 5,
        "process_samples": 3,
        "process_intervals": 2,
        "stability_samples": 2,
        "stability_intervals": 1,
    }
