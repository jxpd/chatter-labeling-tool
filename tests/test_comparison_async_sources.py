# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Regression tests for pending and failed asynchronous comparison sources."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

PROJECT_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from PySide6 import QtCore, QtWidgets

from labeling_tool.services.label_source_engine import (
    CURRENT_LABEL_SOURCE_ID,
    LabelSourceDescriptor,
    LabelSourceResult,
)
from labeling_tool.ui.pages.comparison_page import (
    ComparisonPage,
)


LIVE_SOURCE_ID = "live:ml_default"


def _app() -> QtWidgets.QApplication:
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _document():
    labels = np.array([1, 1, 0, 0], dtype=int)
    confidence = np.ones(len(labels), dtype=float)
    return SimpleNamespace(
        signal_x=np.zeros(len(labels), dtype=float),
        labels=labels,
        confidence=confidence,
        stability_labels=labels,
        stability_confidence=confidence,
        engagement_labels=np.zeros(len(labels), dtype=int),
        engagement_confidence=confidence,
        label_json_path=None,
        label_source_cache={},
    )


def _live_descriptor() -> LabelSourceDescriptor:
    return LabelSourceDescriptor(
        source_id=LIVE_SOURCE_ID,
        display_name="ML",
        role="proposal",
        storage_kind="live",
        method_family="ml",
    )


def test_pending_live_source_is_not_materialized_for_confusion_matrix() -> None:
    _app()
    page = ComparisonPage()
    page.document = _document()
    page._source_descriptors = {LIVE_SOURCE_ID: _live_descriptor()}
    page.matrix_candidate_combo.addItem("ML", LIVE_SOURCE_ID)
    requested: list[str] = []
    page._request_live_source_resolve = requested.append

    result = page._source_view_for_matrix_combo(page.matrix_candidate_combo)

    assert result is None
    assert requested == [LIVE_SOURCE_ID]
    page.close()


def test_failed_live_source_is_not_restarted_by_refresh() -> None:
    _app()
    page = ComparisonPage()
    page.document = _document()
    page._source_errors[LIVE_SOURCE_ID] = "model unavailable"
    requested: list[str] = []
    page._request_live_source_resolve = requested.append

    result = page._resolve_source_result(LIVE_SOURCE_ID)

    assert result is None
    assert requested == []
    page.close()


def test_confusion_matrix_reports_pending_live_source_without_exception() -> None:
    _app()
    page = ComparisonPage()
    page.document = _document()
    page._source_descriptors = {
        CURRENT_LABEL_SOURCE_ID: LabelSourceDescriptor(
            source_id=CURRENT_LABEL_SOURCE_ID,
            display_name="Current Label State",
            role=None,
            storage_kind="workspace",
        ),
        LIVE_SOURCE_ID: _live_descriptor(),
    }
    page.matrix_reference_combo.addItem("Current Label State", CURRENT_LABEL_SOURCE_ID)
    page.matrix_candidate_combo.addItem("ML", LIVE_SOURCE_ID)
    page._pending_source_ids.add(LIVE_SOURCE_ID)

    page._refresh_confusion_matrix()

    assert page.confusion_matrix_table.rowCount() == 0
    assert "Waiting" in page.matrix_summary_label.text()
    page.close()


def test_canceled_live_source_is_not_stored_as_failure() -> None:
    _app()
    page = ComparisonPage()
    page.document = _document()
    page._pending_source_ids.add(LIVE_SOURCE_ID)

    page._on_source_resolve_failed(
        LIVE_SOURCE_ID,
        page._source_generation,
        "Source computation canceled.",
    )

    assert LIVE_SOURCE_ID not in page._pending_source_ids
    assert LIVE_SOURCE_ID not in page._source_errors
    page.close()


def test_compare_force_refresh_discards_stale_live_proposal() -> None:
    _app()
    page = ComparisonPage()
    document = _document()
    page.document = document
    page._sources_document_id = id(document)
    current_descriptor = LabelSourceDescriptor(
        source_id=CURRENT_LABEL_SOURCE_ID,
        display_name="Current Label State",
        role=None,
        storage_kind="workspace",
    )
    live_descriptor = _live_descriptor()
    page._source_descriptors = {
        CURRENT_LABEL_SOURCE_ID: current_descriptor,
        LIVE_SOURCE_ID: live_descriptor,
    }
    page._source_order = [CURRENT_LABEL_SOURCE_ID, LIVE_SOURCE_ID]
    for descriptor in (current_descriptor, live_descriptor):
        item = QtWidgets.QListWidgetItem(descriptor.display_name)
        item.setData(QtCore.Qt.UserRole, descriptor.source_id)
        page.source_list.addItem(item)
    stale = LabelSourceResult(
        descriptor=live_descriptor,
        labels=np.ones(4, dtype=int),
        confidence=np.ones(4, dtype=float),
        meta={"postprocessing": {"seq_decode_mode": "old"}},
    )
    page.source_results[LIVE_SOURCE_ID] = stale
    document.label_source_cache[LIVE_SOURCE_ID] = stale
    requested: list[str] = []
    rebuilt: list[list[str]] = []
    def _record_request(source_id: str) -> None:
        if source_id not in page._pending_source_ids:
            requested.append(source_id)
            page._pending_source_ids.add(source_id)

    page._request_live_source_resolve = _record_request
    page._rebuild_comparison_source_rows = (
        lambda source_ids=None: rebuilt.append(list(source_ids or []))
    )

    page.preview_source(
        LIVE_SOURCE_ID,
        force_refresh=True,
        compare_with_current=True,
    )

    assert LIVE_SOURCE_ID not in page.source_results
    assert LIVE_SOURCE_ID not in document.label_source_cache
    assert requested == [LIVE_SOURCE_ID]
    assert rebuilt == [[CURRENT_LABEL_SOURCE_ID, LIVE_SOURCE_ID]]
    page.close()


def test_pending_ml_rerun_does_not_apply_the_previous_preview() -> None:
    _app()
    page = ComparisonPage()
    document = _document()
    page.document = document
    page._sources_document_id = id(document)
    descriptor = _live_descriptor()
    page._source_descriptors = {LIVE_SOURCE_ID: descriptor}
    item = QtWidgets.QListWidgetItem(descriptor.display_name)
    item.setData(QtCore.Qt.UserRole, descriptor.source_id)
    page.source_list.addItem(item)
    page.preview_source_id = "saved:another-labeler"
    page.preview_source_name = "Saved Labels (another-labeler)"
    page.preview_labels = document.labels.copy()
    page.preview_confidence = document.confidence.copy()
    applied: list[str | None] = []
    page._request_live_source_resolve = page._pending_source_ids.add
    page._apply_selected_source_to_document = lambda: applied.append(page.preview_source_id)

    page.preview_source(LIVE_SOURCE_ID, apply_when_ready=True)

    assert applied == []
    assert page.preview_source_id is None
    assert page._apply_source_after_resolve == LIVE_SOURCE_ID
    page.close()


def test_comparison_details_show_exact_postprocessing_parameters() -> None:
    _app()
    page = ComparisonPage()

    lines = page._descriptor_lines(
        _live_descriptor(),
        result_meta={
            "model_path": "/models/example-rf.pkl",
            "postprocessing": {
                "source": "model_sidecar_override",
                "seq_decode_enabled": True,
                "seq_decode_mode": "viterbi",
                "seq_proba_smooth_windows": 4,
                "seq_min_run_windows": 3,
                "seq_use_strict_rules": True,
                "seq_boundary_snap": False,
                "paint_alignment": "center",
            },
        },
    )

    text = "\n".join(lines)
    assert "Post-processing parameters:" in text
    assert "seq_proba_smooth_windows=4" in text
    assert "seq_boundary_snap=false" in text
    page.close()


def test_preview_only_source_cannot_mutate_document() -> None:
    _app()
    page = ComparisonPage()
    document = _document()
    original_labels = document.labels.copy()
    original_confidence = document.confidence.copy()
    descriptor = LabelSourceDescriptor(
        source_id="live:preview-only",
        display_name="Preview only",
        role="validation",
        storage_kind="live",
        method_family="external",
        can_apply=False,
    )
    page.document = document
    page.preview_source_name = descriptor.display_name
    page.preview_labels = np.zeros_like(document.labels)
    page.preview_confidence = np.zeros_like(document.confidence)
    page.preview_source_result = LabelSourceResult(
        descriptor=descriptor,
        labels=page.preview_labels,
        confidence=page.preview_confidence,
        meta={},
    )
    messages: list[str] = []
    page.statusMessage.connect(messages.append)

    page._apply_selected_source_to_document()

    assert np.array_equal(document.labels, original_labels)
    assert np.array_equal(document.confidence, original_confidence)
    assert messages == ["This source is preview-only and cannot be applied."]
    page.close()
