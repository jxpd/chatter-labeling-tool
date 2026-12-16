# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Tests for the shared ML annotation-selection policy."""

from __future__ import annotations

import json
from pathlib import Path

from labeling_tool.ml.labeling_ml import (
    _select_training_annotation_inputs,
)
from labeling_tool.ml.training_selection import (
    FILE_ELIGIBILITY_ALL,
    FILE_ELIGIBILITY_RELEVANT_AND_USABLE,
    file_tags_match_eligibility,
    normalize_training_labeler_ids,
    select_training_label_sets,
)


def _payload(*label_sets: dict) -> dict:
    return {"label_sets": list(label_sets)}


def test_file_eligibility_policies_are_explicit_and_per_labeler() -> None:
    assert file_tags_match_eligibility(
        ["relevant", "usable"],
        FILE_ELIGIBILITY_RELEVANT_AND_USABLE,
    )
    assert not file_tags_match_eligibility(
        ["relevant", "unusable"],
        FILE_ELIGIBILITY_RELEVANT_AND_USABLE,
    )
    assert file_tags_match_eligibility(["unusable"], FILE_ELIGIBILITY_ALL)


def test_labeler_filter_runs_before_that_labelers_file_tags() -> None:
    payload = _payload(
        {
            "labeler_id": "Labeler-a",
            "file_tags": ["relevant", "usable"],
        },
        {
            "labeler_id": "Labeler-b",
            "file_tags": ["irrelevant", "usable"],
        },
    )

    matches, reason = select_training_label_sets(
        payload,
        file_eligibility=FILE_ELIGIBILITY_RELEVANT_AND_USABLE,
        labeler_ids=("labeler-a", "labeler-b"),
    )

    assert reason is None
    assert [match.labeler_id for match in matches] == ["labeler-a"]
    assert matches[0].file_tags == ("relevant", "usable")


def test_labeler_ids_are_normalized_deduplicated_and_sorted() -> None:
    assert normalize_training_labeler_ids(
        ("Labeler-b", "labeler-a", "labeler-b", "")
    ) == ("labeler-a", "labeler-b")


def test_legacy_annotation_is_only_eligible_for_unfiltered_all_policy() -> None:
    matches, reason = select_training_label_sets(
        {"measurement": {}},
        file_eligibility=FILE_ELIGIBILITY_ALL,
    )
    assert reason is None
    assert len(matches) == 1
    assert matches[0].labeler_id == ""

    matches, reason = select_training_label_sets(
        {"measurement": {}},
        file_eligibility=FILE_ELIGIBILITY_RELEVANT_AND_USABLE,
    )
    assert matches == ()
    assert reason == "no_label_sets"


def test_training_input_scan_expands_aggregate_json_per_labeler(
    tmp_path: Path,
) -> None:
    labels_dir = tmp_path / "labels"
    labels_dir.mkdir()
    aggregate_path = labels_dir / "measurement_annotation_shared.json"
    aggregate_path.write_text(
        json.dumps(
            {
                "measurement": {
                    "relative_source_path": "Default/Machine/shared.mat",
                },
                "label_sets": [
                    {
                        "labeler_id": "Labeler-a",
                        "file_tags": ["relevant", "usable"],
                    },
                    {
                        "labeler_id": "Labeler-b",
                        "file_tags": ["relevant", "usable"],
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    selected, skipped, excluded = _select_training_annotation_inputs(
        [str(aggregate_path)],
        labels_dir=str(labels_dir),
        file_eligibility=FILE_ELIGIBILITY_RELEVANT_AND_USABLE,
        labeler_ids=(),
        limit_label_sets=None,
    )

    assert [item.selection.labeler_id for item in selected] == [
        "labeler-a",
        "labeler-b",
    ]
    assert [item.label_path for item in selected] == [
        str(aggregate_path),
        str(aggregate_path),
    ]
    assert skipped == []
    assert excluded == []

    labeler_b_only, _, _ = _select_training_annotation_inputs(
        [str(aggregate_path)],
        labels_dir=str(labels_dir),
        file_eligibility=FILE_ELIGIBILITY_RELEVANT_AND_USABLE,
        labeler_ids=("labeler-b",),
        limit_label_sets=1,
    )
    assert [item.selection.labeler_id for item in labeler_b_only] == ["labeler-b"]
