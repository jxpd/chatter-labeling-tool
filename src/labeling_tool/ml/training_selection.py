# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Shared annotation-selection rules for ML training.

The GUI, preflight audit, immutable runner snapshot, and training engine all
use this module. Keeping the policy in one place prevents the displayed audit
from disagreeing with the files that actually enter feature extraction.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from labeling_tool.io.annotation_json import (
    normalize_file_tags,
)
from labeling_tool.runtime_config import (
    normalize_labeler_id,
)


FILE_ELIGIBILITY_RELEVANT_AND_USABLE = "relevant_and_usable"
FILE_ELIGIBILITY_RELEVANT = "relevant"
FILE_ELIGIBILITY_USABLE = "usable"
FILE_ELIGIBILITY_ALL = "all"
FILE_ELIGIBILITY_POLICIES = (
    FILE_ELIGIBILITY_RELEVANT_AND_USABLE,
    FILE_ELIGIBILITY_RELEVANT,
    FILE_ELIGIBILITY_USABLE,
    FILE_ELIGIBILITY_ALL,
)


@dataclass(frozen=True)
class SelectedTrainingLabelSet:
    """One labeler's annotation selected from an annotation document."""

    labeler_id: str
    file_tags: tuple[str, ...]
    label_set: Mapping[str, Any]


def normalize_file_eligibility(
    value: Any,
    *,
    default: str = FILE_ELIGIBILITY_ALL,
) -> str:
    """Return a supported file-eligibility policy.

    ``ValueError`` is intentional here: UI-independent callers can translate
    it to their own validation error without this low-level module importing a
    service or GUI package.
    """

    normalized = str(value or default).strip().lower()
    if normalized not in FILE_ELIGIBILITY_POLICIES:
        raise ValueError(
            "Unsupported file-eligibility policy: "
            f"{value!r}. Expected one of "
            + ", ".join(FILE_ELIGIBILITY_POLICIES)
            + "."
        )
    return normalized


def normalize_training_labeler_ids(
    values: Sequence[Any] | None,
) -> tuple[str, ...]:
    """Normalize and deduplicate selected labeler IDs.

    An empty tuple deliberately means "all labelers". This compact
    representation is stable in serialized training requests and remains
    backward compatible with requests created before labeler filtering existed.
    """

    normalized = {
        labeler_id
        for value in values or ()
        if (labeler_id := normalize_labeler_id(value))
    }
    return tuple(sorted(normalized))


def file_tags_match_eligibility(
    tags: Sequence[Any] | Any,
    policy: str,
) -> bool:
    """Return whether normalized per-labeler tags satisfy ``policy``."""

    normalized_policy = normalize_file_eligibility(policy)
    normalized_tags = set(normalize_file_tags(tags))
    if normalized_policy == FILE_ELIGIBILITY_ALL:
        return True
    if normalized_policy == FILE_ELIGIBILITY_RELEVANT:
        return "relevant" in normalized_tags and "irrelevant" not in normalized_tags
    if normalized_policy == FILE_ELIGIBILITY_USABLE:
        return "usable" in normalized_tags and "unusable" not in normalized_tags
    return (
        "relevant" in normalized_tags
        and "irrelevant" not in normalized_tags
        and "usable" in normalized_tags
        and "unusable" not in normalized_tags
    )


def select_training_label_sets(
    payload: Mapping[str, Any],
    *,
    file_eligibility: str = FILE_ELIGIBILITY_ALL,
    labeler_ids: Sequence[Any] | None = None,
) -> tuple[tuple[SelectedTrainingLabelSet, ...], str | None]:
    """Select eligible label sets and return a stable exclusion reason.

    Each label set carries its own file tags, so eligibility must be evaluated
    *after* labeler selection. This matters when two labelers annotated the
    same measurement but assigned different relevance/usability tags.
    """

    policy = normalize_file_eligibility(file_eligibility)
    selected_labelers = set(normalize_training_labeler_ids(labeler_ids))
    raw_label_sets = payload.get("label_sets")
    if not isinstance(raw_label_sets, list) or not raw_label_sets:
        if (
            policy == FILE_ELIGIBILITY_ALL
            and not selected_labelers
        ):
            # Legacy annotation readers may still reconstruct labels from
            # pre-label-set documents. They cannot satisfy a tag or explicit
            # labeler filter, but "all" retains the historical behaviour.
            return (
                SelectedTrainingLabelSet(
                    labeler_id="",
                    file_tags=(),
                    label_set={},
                ),
            ), None
        return (), "no_label_sets"

    valid_label_sets: list[tuple[str, Mapping[str, Any]]] = []
    for raw_label_set in raw_label_sets:
        if not isinstance(raw_label_set, Mapping):
            continue
        labeler_id = normalize_labeler_id(raw_label_set.get("labeler_id"))
        if labeler_id is None:
            continue
        valid_label_sets.append((labeler_id, raw_label_set))
    if not valid_label_sets:
        return (), "no_valid_label_sets"

    matching_labelers = [
        (labeler_id, label_set)
        for labeler_id, label_set in valid_label_sets
        if not selected_labelers or labeler_id in selected_labelers
    ]
    if not matching_labelers:
        return (), "labeler_not_selected"

    matches = tuple(
        SelectedTrainingLabelSet(
            labeler_id=labeler_id,
            file_tags=tuple(normalize_file_tags(label_set.get("file_tags"))),
            label_set=label_set,
        )
        for labeler_id, label_set in matching_labelers
        if file_tags_match_eligibility(
            label_set.get("file_tags"),
            policy,
        )
    )
    if not matches:
        return (), "file_not_eligible"
    return matches, None


__all__ = [
    "FILE_ELIGIBILITY_ALL",
    "FILE_ELIGIBILITY_POLICIES",
    "FILE_ELIGIBILITY_RELEVANT",
    "FILE_ELIGIBILITY_RELEVANT_AND_USABLE",
    "FILE_ELIGIBILITY_USABLE",
    "SelectedTrainingLabelSet",
    "file_tags_match_eligibility",
    "normalize_file_eligibility",
    "normalize_training_labeler_ids",
    "select_training_label_sets",
]
