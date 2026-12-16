# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Display helpers for legacy, stability, and engagement label tracks."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from labeling_tool.label_schema import (
    ENGAGEMENT_LABELS,
    ENGAGEMENT_MATERIAL_ENTRY,
    ENGAGEMENT_MATERIAL_ENTRY_EXIT,
    ENGAGEMENT_MATERIAL_EXIT,
    ENGAGEMENT_OUTSIDE_MATERIAL,
    ENGAGEMENT_SPINDLE_OFF,
    ENGAGEMENT_SPINDLE_STARTUP_POST,
    ENGAGEMENT_STEADY,
    ENGAGEMENT_TURNS,
    ENGAGEMENT_UNKNOWN,
    ENGAGEMENT_UNKNOWN_CUTTING,
    ENGAGEMENT_VARYING,
    STABILITY_CHATTER,
    STABILITY_LABELS,
    STABILITY_NA,
    STABILITY_STABLE,
    STABILITY_TRANSITION,
)
from labeling_tool.label_state import UNLABELED_LABEL_ID, UNLABELED_LABEL_NAME
from labeling_tool.ui.constants import LABEL_COLOR_MAP


LEGACY_LABEL_COLORS = {
    int(label_id): color
    for label_id, (color, _name) in LABEL_COLOR_MAP.items()
}
LEGACY_LABEL_NAMES = {
    int(label_id): name
    for label_id, (_color, name) in LABEL_COLOR_MAP.items()
}
LEGACY_LABEL_NAMES[UNLABELED_LABEL_ID] = UNLABELED_LABEL_NAME

STABILITY_LABEL_COLORS = {
    STABILITY_NA: "#e6e6e6",
    STABILITY_STABLE: "#2f8f46",
    STABILITY_TRANSITION: "#d1a000",
    STABILITY_CHATTER: "#d64545",
}

ENGAGEMENT_LABEL_COLORS = {
    ENGAGEMENT_UNKNOWN: "#b8b8b8",
    ENGAGEMENT_OUTSIDE_MATERIAL: "#5aa9e6",
    ENGAGEMENT_SPINDLE_OFF: "#777777",
    ENGAGEMENT_SPINDLE_STARTUP_POST: "#9a8f7a",
    ENGAGEMENT_MATERIAL_ENTRY_EXIT: "#355cde",
    ENGAGEMENT_MATERIAL_ENTRY: "#466bd8",
    ENGAGEMENT_MATERIAL_EXIT: "#25459f",
    ENGAGEMENT_UNKNOWN_CUTTING: "#7a5fc7",
    ENGAGEMENT_STEADY: "#2f8f46",
    ENGAGEMENT_VARYING: "#d1a000",
    ENGAGEMENT_TURNS: "#c05a2b",
}


@dataclass(frozen=True)
class LabelTrackDisplay:
    key: str
    title: str
    label_column_title: str
    colors: dict[int, str]
    names: dict[int, str]
    empty_label_ids: frozenset[int]


TRACK_DISPLAYS = {
    "legacy": LabelTrackDisplay(
        key="legacy",
        title="Labels",
        label_column_title="Label",
        colors=LEGACY_LABEL_COLORS,
        names=LEGACY_LABEL_NAMES,
        empty_label_ids=frozenset({UNLABELED_LABEL_ID}),
    ),
    "stability": LabelTrackDisplay(
        key="stability",
        title="Stability",
        label_column_title="Stability",
        colors=STABILITY_LABEL_COLORS,
        names=STABILITY_LABELS,
        empty_label_ids=frozenset({STABILITY_NA}),
    ),
    "engagement": LabelTrackDisplay(
        key="engagement",
        title="Process",
        label_column_title="Process",
        colors=ENGAGEMENT_LABEL_COLORS,
        names=ENGAGEMENT_LABELS,
        empty_label_ids=frozenset({ENGAGEMENT_UNKNOWN}),
    ),
}


def normalize_label_track(label_track: str | None) -> str:
    track = str(label_track or "legacy").strip().lower()
    return track if track in TRACK_DISPLAYS else "legacy"


def normalize_label_boundary_mode(mode: str | None) -> str:
    text = str(mode or "").strip().lower()
    if text in {
        "labels_confidence",
        "labels_auto_confidence",
        "labels_manual_confidence",
        "auto_confidence",
        "manual_confidence",
        "confidence",
        "auto",
        "manual",
    }:
        return "labels_confidence"
    return "labels"


def label_boundary_confidence_kind(mode: str | None) -> str | None:
    normalized = normalize_label_boundary_mode(mode)
    if normalized == "labels_confidence":
        return "confidence"
    return None


def label_track_display(label_track: str | None) -> LabelTrackDisplay:
    return TRACK_DISPLAYS[normalize_label_track(label_track)]


def label_arrays_for_document(document, label_track: str | None):
    track = normalize_label_track(label_track)
    if document is None:
        return None, None, TRACK_DISPLAYS[track]
    if track == "stability" and hasattr(document, "stability_labels"):
        return (
            np.asarray(document.stability_labels, dtype=int),
            np.asarray(document.stability_confidence, dtype=float),
            TRACK_DISPLAYS[track],
        )
    if track == "engagement" and hasattr(document, "engagement_labels"):
        return (
            np.asarray(document.engagement_labels, dtype=int),
            np.asarray(document.engagement_confidence, dtype=float),
            TRACK_DISPLAYS[track],
        )
    return (
        np.asarray(document.labels, dtype=int),
        np.asarray(document.confidence, dtype=float),
        TRACK_DISPLAYS["legacy"],
    )


def label_source_array_for_document(document, label_track: str | None) -> np.ndarray | None:
    """Return per-sample label provenance for a process or stability track."""

    track = normalize_label_track(label_track)
    if document is None:
        return None
    if track == "engagement":
        source = getattr(document, "engagement_source", None)
    elif track == "stability":
        source = getattr(document, "stability_source", None)
    else:
        return None
    return None if source is None else np.asarray(source, dtype=int)


def has_auto_model_confidence(document) -> bool:
    """Return whether automatic labels have genuine ML confidence metadata."""

    if document is None:
        return False
    if str(getattr(document, "auto_model_id", "") or "").strip():
        return True
    auto_proba = getattr(document, "auto_label_proba", None)
    if auto_proba is None:
        return False
    return bool(np.asarray(auto_proba).size)


def label_color(label_id: int, label_track: str | None, default: str = "#666666") -> str:
    display = label_track_display(label_track)
    return display.colors.get(int(label_id), default)


def label_name(label_id: int, label_track: str | None) -> str:
    display = label_track_display(label_track)
    return display.names.get(int(label_id), f"Label {label_id}")


def is_empty_track_label(label_id: int, label_track: str | None) -> bool:
    display = label_track_display(label_track)
    return int(label_id) in display.empty_label_ids
