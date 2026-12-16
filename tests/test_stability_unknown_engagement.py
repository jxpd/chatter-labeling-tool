# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Stability labeling tests for Unknown engagement."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

PROJECT_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from PySide6 import QtWidgets

from labeling_tool.label_schema import (
    ENGAGEMENT_OUTSIDE_MATERIAL,
    ENGAGEMENT_UNKNOWN,
    ENGAGEMENT_UNKNOWN_CUTTING,
    HUMAN_CONFIDENCE_HIGH,
    HUMAN_CONFIDENCE_UNSET,
    LABEL_REVIEW_MANUAL,
    LABEL_REVIEW_UNREVIEWED,
    LABEL_SOURCE_MANUAL_OVERRIDE,
    LABEL_SOURCE_UNKNOWN,
    STABILITY_NA,
    STABILITY_STABLE,
)
from labeling_tool.label_state import UNLABELED_LABEL_ID
from labeling_tool.ui.pages import dashboard_page
from labeling_tool.ui.pages.dashboard_page import DashboardPage


class DummyDocument:
    def __init__(self):
        self.fs = 1.0
        self.signal_x = np.zeros(4, dtype=float)
        self.labels = np.full(4, UNLABELED_LABEL_ID, dtype=int)
        self.confidence = np.zeros(4, dtype=float)
        self.engagement_labels = np.array(
            [ENGAGEMENT_UNKNOWN, ENGAGEMENT_OUTSIDE_MATERIAL, ENGAGEMENT_UNKNOWN_CUTTING, ENGAGEMENT_UNKNOWN],
            dtype=int,
        )
        self.engagement_confidence = np.zeros(4, dtype=float)
        self.engagement_source = np.full(4, LABEL_SOURCE_UNKNOWN, dtype=np.int8)
        self.engagement_review_status = np.full(4, LABEL_REVIEW_UNREVIEWED, dtype=np.int8)
        self.engagement_human_confidence = np.full(4, HUMAN_CONFIDENCE_UNSET, dtype="<U8")
        self.stability_labels = np.full(4, STABILITY_NA, dtype=int)
        self.stability_confidence = np.zeros(4, dtype=float)
        self.stability_source = np.full(4, LABEL_SOURCE_UNKNOWN, dtype=np.int8)
        self.stability_review_status = np.full(4, LABEL_REVIEW_UNREVIEWED, dtype=np.int8)
        self.stability_human_confidence = np.full(4, HUMAN_CONFIDENCE_UNSET, dtype="<U8")
        self.batch_ranges = []
        self.dirty = False
        self.synced = False

    def sync_legacy_labels_from_tracks(self) -> None:
        self.synced = True


def _app() -> QtWidgets.QApplication:
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def test_stability_label_promotes_unknown_engagement_and_skips_explicit_non_cutting(monkeypatch) -> None:
    _app()
    monkeypatch.setattr(
        dashboard_page,
        "is_stability_air_cut_to_unknown_cutting_enabled",
        lambda: False,
    )
    page = DashboardPage()
    document = DummyDocument()
    page.document = document
    page.current_selection = (0, 3)
    page.batch_mode_checkbox.setChecked(False)

    unknown_context = page._track_edit_context_for_sample(0, track="stability")
    air_cut_context = page._track_edit_context_for_sample(1, track="stability")

    assert unknown_context is not None
    assert unknown_context["labelable"] is True
    assert air_cut_context is not None
    assert air_cut_context["labelable"] is False

    page._apply_stability_label(STABILITY_STABLE)

    assert document.engagement_labels[:3].tolist() == [
        ENGAGEMENT_UNKNOWN_CUTTING,
        ENGAGEMENT_OUTSIDE_MATERIAL,
        ENGAGEMENT_UNKNOWN_CUTTING,
    ]
    assert document.stability_labels[:3].tolist() == [STABILITY_STABLE, STABILITY_NA, STABILITY_STABLE]
    assert document.engagement_source[:3].tolist() == [
        LABEL_SOURCE_MANUAL_OVERRIDE,
        LABEL_SOURCE_UNKNOWN,
        LABEL_SOURCE_UNKNOWN,
    ]
    assert document.engagement_review_status[:3].tolist() == [
        LABEL_REVIEW_MANUAL,
        LABEL_REVIEW_UNREVIEWED,
        LABEL_REVIEW_UNREVIEWED,
    ]
    assert document.engagement_human_confidence[:3].tolist() == [
        HUMAN_CONFIDENCE_HIGH,
        HUMAN_CONFIDENCE_UNSET,
        HUMAN_CONFIDENCE_UNSET,
    ]
    assert document.stability_source[:3].tolist() == [
        LABEL_SOURCE_MANUAL_OVERRIDE,
        LABEL_SOURCE_UNKNOWN,
        LABEL_SOURCE_MANUAL_OVERRIDE,
    ]
    assert document.synced is True
    assert document.dirty is True
    page.close()


def test_stability_label_can_convert_air_cut_to_unknown_cutting_when_enabled(monkeypatch) -> None:
    _app()
    monkeypatch.setattr(
        dashboard_page,
        "is_stability_air_cut_to_unknown_cutting_enabled",
        lambda: True,
    )
    page = DashboardPage()
    document = DummyDocument()
    page.document = document
    page.current_selection = (0, 3)
    page.batch_mode_checkbox.setChecked(False)

    air_cut_context = page._track_edit_context_for_sample(1, track="stability")

    assert air_cut_context is not None
    assert air_cut_context["labelable"] is True

    page._apply_stability_label(STABILITY_STABLE)

    assert document.engagement_labels[:3].tolist() == [
        ENGAGEMENT_UNKNOWN_CUTTING,
        ENGAGEMENT_UNKNOWN_CUTTING,
        ENGAGEMENT_UNKNOWN_CUTTING,
    ]
    assert document.stability_labels[:3].tolist() == [
        STABILITY_STABLE,
        STABILITY_STABLE,
        STABILITY_STABLE,
    ]
    assert document.engagement_source[:3].tolist() == [
        LABEL_SOURCE_MANUAL_OVERRIDE,
        LABEL_SOURCE_MANUAL_OVERRIDE,
        LABEL_SOURCE_UNKNOWN,
    ]
    assert document.engagement_review_status[:3].tolist() == [
        LABEL_REVIEW_MANUAL,
        LABEL_REVIEW_MANUAL,
        LABEL_REVIEW_UNREVIEWED,
    ]
    assert document.engagement_human_confidence[:3].tolist() == [
        HUMAN_CONFIDENCE_HIGH,
        HUMAN_CONFIDENCE_HIGH,
        HUMAN_CONFIDENCE_UNSET,
    ]
    assert document.synced is True
    assert document.dirty is True
    page.close()
