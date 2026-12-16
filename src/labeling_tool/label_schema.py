# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Label schema for the two-track annotation model.

The legacy tool used one flat label axis for both process context and chatter
state.  The current schema keeps these concerns separate while still offering a
legacy composite view for existing UI, reports, and ML code.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from labeling_tool.label_state import UNLABELED_LABEL_ID


SCHEMA_VERSION_TWO_TRACK = 2


STABILITY_NA = -1
STABILITY_CHATTER = 0
STABILITY_STABLE = 1
STABILITY_TRANSITION = 2

STABILITY_LABELS = {
    STABILITY_NA: "NA",
    STABILITY_CHATTER: "Chatter",
    STABILITY_STABLE: "Stable",
    STABILITY_TRANSITION: "Stability Transition",
}


ENGAGEMENT_UNKNOWN = -1
ENGAGEMENT_OUTSIDE_MATERIAL = 0
ENGAGEMENT_SPINDLE_OFF = 1
ENGAGEMENT_SPINDLE_STARTUP_POST = 2
ENGAGEMENT_MATERIAL_ENTRY_EXIT = 3
ENGAGEMENT_MATERIAL_ENTRY = 4
ENGAGEMENT_MATERIAL_EXIT = 5
ENGAGEMENT_UNKNOWN_CUTTING = 6
ENGAGEMENT_STEADY = 7
ENGAGEMENT_VARYING = 8
ENGAGEMENT_TURNS = 9

ENGAGEMENT_LABELS = {
    ENGAGEMENT_UNKNOWN: "Unknown",
    ENGAGEMENT_OUTSIDE_MATERIAL: "Outside Material",
    ENGAGEMENT_SPINDLE_OFF: "Spindle Off",
    ENGAGEMENT_SPINDLE_STARTUP_POST: "Spindle Startup/Post",
    ENGAGEMENT_MATERIAL_ENTRY_EXIT: "Material Entry/Exit",
    ENGAGEMENT_MATERIAL_ENTRY: "Material Entry",
    ENGAGEMENT_MATERIAL_EXIT: "Material Exit",
    ENGAGEMENT_UNKNOWN_CUTTING: "Unknown Cutting",
    ENGAGEMENT_STEADY: "Steady Engagement",
    ENGAGEMENT_VARYING: "Varying Engagement",
    ENGAGEMENT_TURNS: "Cutting During Turns",
}

# Preserve these process states on import. New labels use separate entry and
# exit states and cover turns under varying engagement. Startup and rundown
# are ambiguous in acceleration and encoder signals.
NON_SELECTABLE_ENGAGEMENT_LABELS = {
    ENGAGEMENT_MATERIAL_ENTRY_EXIT,
    ENGAGEMENT_SPINDLE_STARTUP_POST,
    ENGAGEMENT_TURNS,
}

CUTTING_ENGAGEMENT_LABELS = {
    ENGAGEMENT_MATERIAL_ENTRY_EXIT,
    ENGAGEMENT_MATERIAL_ENTRY,
    ENGAGEMENT_MATERIAL_EXIT,
    ENGAGEMENT_UNKNOWN_CUTTING,
    ENGAGEMENT_STEADY,
    ENGAGEMENT_VARYING,
    ENGAGEMENT_TURNS,
}

ENTRY_EXIT_BOUNDARY_ENGAGEMENT_LABELS = {
    ENGAGEMENT_OUTSIDE_MATERIAL,
    ENGAGEMENT_SPINDLE_OFF,
    ENGAGEMENT_SPINDLE_STARTUP_POST,
}

STABILITY_REQUIRED_ENGAGEMENT_LABELS = {
    ENGAGEMENT_UNKNOWN_CUTTING,
    ENGAGEMENT_STEADY,
    ENGAGEMENT_VARYING,
    ENGAGEMENT_TURNS,
}


LABEL_SOURCE_UNKNOWN = 0
LABEL_SOURCE_HEURISTIC_AUTO = 1
LABEL_SOURCE_MANUAL_OVERRIDE = 2
LABEL_SOURCE_IMPORTED = 3

LABEL_SOURCE_NAMES = {
    LABEL_SOURCE_UNKNOWN: "unknown",
    LABEL_SOURCE_HEURISTIC_AUTO: "heuristic_auto",
    LABEL_SOURCE_MANUAL_OVERRIDE: "manual_override",
    LABEL_SOURCE_IMPORTED: "imported",
}

LABEL_REVIEW_UNREVIEWED = 0
LABEL_REVIEW_CONFIRMED = 1
LABEL_REVIEW_CORRECTED = 2
LABEL_REVIEW_MANUAL = 3

LABEL_REVIEW_STATUS_NAMES = {
    LABEL_REVIEW_UNREVIEWED: "unreviewed",
    LABEL_REVIEW_CONFIRMED: "confirmed",
    LABEL_REVIEW_CORRECTED: "corrected",
    LABEL_REVIEW_MANUAL: "manual",
}
LABEL_REVIEW_STATUS_IDS = {
    name: status_id
    for status_id, name in LABEL_REVIEW_STATUS_NAMES.items()
}

HUMAN_CONFIDENCE_UNSET = ""
HUMAN_CONFIDENCE_HIGH = "high"
HUMAN_CONFIDENCE_MEDIUM = "medium"
HUMAN_CONFIDENCE_LOW = "low"
HUMAN_CONFIDENCE_LEVELS = (
    HUMAN_CONFIDENCE_HIGH,
    HUMAN_CONFIDENCE_MEDIUM,
    HUMAN_CONFIDENCE_LOW,
)
DEFAULT_HUMAN_CONFIDENCE_WEIGHTS = {
    HUMAN_CONFIDENCE_HIGH: 0.9,
    HUMAN_CONFIDENCE_MEDIUM: 0.5,
    HUMAN_CONFIDENCE_LOW: 0.1,
}


LEGACY_LABEL_NAMES = {
    0: "Chatter",
    1: "Stable",
    2: "Transition",
    3: "Air Cut",
    4: "Entry/Exit",
    5: "Spindle Off",
}


LABEL_METRIC_TRACK_STABILITY = "stability"
LABEL_METRIC_TRACK_PROCESS = "process"
LABEL_METRIC_TRACK_LEGACY = "legacy"

LABEL_METRIC_TRACKS = (
    LABEL_METRIC_TRACK_STABILITY,
    LABEL_METRIC_TRACK_PROCESS,
)
LABEL_METRIC_TRACK_DISPLAY_NAMES = {
    LABEL_METRIC_TRACK_STABILITY: "Stability State",
    LABEL_METRIC_TRACK_PROCESS: "Process State",
    LABEL_METRIC_TRACK_LEGACY: "Legacy Label",
}
STABILITY_METRIC_LABEL_IDS = (
    STABILITY_STABLE,
    STABILITY_CHATTER,
    STABILITY_TRANSITION,
)
PROCESS_METRIC_LABEL_IDS = (
    ENGAGEMENT_OUTSIDE_MATERIAL,
    ENGAGEMENT_SPINDLE_OFF,
    ENGAGEMENT_SPINDLE_STARTUP_POST,
    ENGAGEMENT_MATERIAL_ENTRY,
    ENGAGEMENT_MATERIAL_EXIT,
    ENGAGEMENT_UNKNOWN_CUTTING,
    ENGAGEMENT_STEADY,
    ENGAGEMENT_VARYING,
    ENGAGEMENT_TURNS,
)
LEGACY_METRIC_LABEL_IDS = tuple(LEGACY_LABEL_NAMES.keys())
LEGACY_METRIC_ID_BY_TRACK_LABEL = {
    (LABEL_METRIC_TRACK_STABILITY, STABILITY_CHATTER): 0,
    (LABEL_METRIC_TRACK_STABILITY, STABILITY_STABLE): 1,
    (LABEL_METRIC_TRACK_STABILITY, STABILITY_TRANSITION): 2,
    (LABEL_METRIC_TRACK_PROCESS, ENGAGEMENT_OUTSIDE_MATERIAL): 3,
    (LABEL_METRIC_TRACK_PROCESS, ENGAGEMENT_MATERIAL_ENTRY_EXIT): 4,
    (LABEL_METRIC_TRACK_PROCESS, ENGAGEMENT_MATERIAL_ENTRY): 4,
    (LABEL_METRIC_TRACK_PROCESS, ENGAGEMENT_MATERIAL_EXIT): 4,
    (LABEL_METRIC_TRACK_PROCESS, ENGAGEMENT_SPINDLE_OFF): 5,
    (LABEL_METRIC_TRACK_PROCESS, ENGAGEMENT_SPINDLE_STARTUP_POST): 5,
}


def normalize_label_metric_track(track: str | None) -> str:
    """Normalize track identifiers used by file-level label metrics."""

    text = str(track or "").strip().lower()
    if text in {"engagement", "process", LABEL_METRIC_TRACK_PROCESS}:
        return LABEL_METRIC_TRACK_PROCESS
    if text in {"stability", LABEL_METRIC_TRACK_STABILITY}:
        return LABEL_METRIC_TRACK_STABILITY
    if text in {"legacy", "flat", LABEL_METRIC_TRACK_LEGACY}:
        return LABEL_METRIC_TRACK_LEGACY
    return LABEL_METRIC_TRACK_STABILITY


def label_metric_track_display_name(track: str | None) -> str:
    normalized = normalize_label_metric_track(track)
    return LABEL_METRIC_TRACK_DISPLAY_NAMES.get(normalized, str(normalized).title())


def label_metric_options(track: str | None) -> tuple[tuple[int, str], ...]:
    normalized = normalize_label_metric_track(track)
    if normalized == LABEL_METRIC_TRACK_PROCESS:
        return tuple((int(label_id), ENGAGEMENT_LABELS[int(label_id)]) for label_id in PROCESS_METRIC_LABEL_IDS)
    if normalized == LABEL_METRIC_TRACK_LEGACY:
        return tuple((int(label_id), LEGACY_LABEL_NAMES[int(label_id)]) for label_id in LEGACY_METRIC_LABEL_IDS)
    return tuple((int(label_id), STABILITY_LABELS[int(label_id)]) for label_id in STABILITY_METRIC_LABEL_IDS)


def label_metric_key(track: str | None, label_id: int) -> str:
    """Return the stable dictionary key for one track-aware metric label."""

    normalized = normalize_label_metric_track(track)
    if normalized == LABEL_METRIC_TRACK_LEGACY:
        return str(int(label_id))
    return f"{normalized}:{int(label_id)}"


def parse_label_metric_key(value) -> tuple[str, int] | None:
    """Parse a legacy or track-aware metric key into ``(track, label_id)``."""

    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    if ":" in text:
        track_text, label_text = text.split(":", 1)
        try:
            return normalize_label_metric_track(track_text), int(label_text)
        except (TypeError, ValueError):
            return None
    try:
        return LABEL_METRIC_TRACK_LEGACY, int(text)
    except (TypeError, ValueError):
        return None


def label_metric_display_name(track: str | None, label_id: int) -> str:
    normalized = normalize_label_metric_track(track)
    try:
        label_id = int(label_id)
    except (TypeError, ValueError):
        return "Unknown"
    if normalized == LABEL_METRIC_TRACK_PROCESS:
        return ENGAGEMENT_LABELS.get(label_id, f"Process Label {label_id}")
    if normalized == LABEL_METRIC_TRACK_LEGACY:
        return LEGACY_LABEL_NAMES.get(label_id, f"Label {label_id}")
    return STABILITY_LABELS.get(label_id, f"Stability Label {label_id}")


def legacy_label_metric_key_for_track_label(track: str | None, label_id: int) -> str | None:
    legacy_id = LEGACY_METRIC_ID_BY_TRACK_LABEL.get((normalize_label_metric_track(track), int(label_id)))
    return str(legacy_id) if legacy_id is not None else None


def default_label_metric_stat_keys(*, include_legacy: bool = True) -> tuple[str, ...]:
    keys: list[str] = []
    if include_legacy:
        keys.extend(str(label_id) for label_id in LEGACY_METRIC_LABEL_IDS)
    for track in LABEL_METRIC_TRACKS:
        keys.extend(label_metric_key(track, label_id) for label_id, _name in label_metric_options(track))
    return tuple(keys)


DEFAULT_LABEL_METRIC_STAT_KEYS = default_label_metric_stat_keys()


@dataclass
class LabelTracks:
    """Container for the current two-track label representation.

    All arrays describe the same sample axis. Engagement captures process
    context, stability captures chatter state, and the parallel metadata arrays
    preserve confidence, source, review state, and human-confidence information.
    """

    engagement: np.ndarray
    engagement_confidence: np.ndarray
    engagement_source: np.ndarray
    stability: np.ndarray
    stability_confidence: np.ndarray
    stability_source: np.ndarray
    engagement_review_status: np.ndarray | None = None
    engagement_human_confidence: np.ndarray | None = None
    stability_review_status: np.ndarray | None = None
    stability_human_confidence: np.ndarray | None = None


def label_source_family(source_id: int | None) -> str:
    """Return the coarse reliability family for a source identifier."""

    text = str(source_id or "").strip().lower()
    if text in {"auto", "auto_only", "heuristic_auto", "algorithm"}:
        return "auto"
    if text in {"human", "manual", "manual_override"}:
        return "human"
    if text in {"imported", "legacy"}:
        return "imported"
    if text in {"unknown", ""}:
        return "unknown"
    try:
        source = int(source_id)
    except (TypeError, ValueError):
        return "unknown"
    if source == LABEL_SOURCE_HEURISTIC_AUTO:
        return "auto"
    if source == LABEL_SOURCE_MANUAL_OVERRIDE:
        return "human"
    if source == LABEL_SOURCE_IMPORTED:
        return "imported"
    return "unknown"


def default_review_status_for_source(source_id: int | None, *, has_label: bool = True) -> int:
    """Choose the initial review status for labels from a given source."""

    if not has_label:
        return LABEL_REVIEW_UNREVIEWED
    family = label_source_family(source_id)
    if family == "auto":
        return LABEL_REVIEW_UNREVIEWED
    if family == "human":
        return LABEL_REVIEW_MANUAL
    if family == "imported":
        return LABEL_REVIEW_MANUAL
    return LABEL_REVIEW_UNREVIEWED


def normalize_human_confidence_level(value) -> str:
    """Normalize UI and legacy confidence words to the stored level names."""

    text = str(value or "").strip().lower()
    aliases = {
        "sure": HUMAN_CONFIDENCE_HIGH,
        "sicher": HUMAN_CONFIDENCE_HIGH,
        "certain": HUMAN_CONFIDENCE_HIGH,
        "uncertain": HUMAN_CONFIDENCE_MEDIUM,
        "unsicher": HUMAN_CONFIDENCE_MEDIUM,
        "medium": HUMAN_CONFIDENCE_MEDIUM,
        "very uncertain": HUMAN_CONFIDENCE_LOW,
        "sehr unsicher": HUMAN_CONFIDENCE_LOW,
        "low": HUMAN_CONFIDENCE_LOW,
    }
    normalized = aliases.get(text, text)
    return normalized if normalized in HUMAN_CONFIDENCE_LEVELS else HUMAN_CONFIDENCE_UNSET


def human_confidence_level_from_weight(value) -> str:
    """Map a numeric legacy weight to the nearest human-confidence level."""

    try:
        weight = float(value)
    except (TypeError, ValueError):
        return HUMAN_CONFIDENCE_UNSET
    if weight >= 0.75:
        return HUMAN_CONFIDENCE_HIGH
    if weight >= 0.25:
        return HUMAN_CONFIDENCE_MEDIUM
    if weight > 0.0:
        return HUMAN_CONFIDENCE_LOW
    return HUMAN_CONFIDENCE_UNSET


def is_cutting_engagement(label_id: int | None) -> bool:
    """Return whether an engagement label describes material cutting."""

    try:
        return int(label_id) in CUTTING_ENGAGEMENT_LABELS
    except (TypeError, ValueError):
        return False


def is_stability_labelable_engagement(label_id: int | None) -> bool:
    """Return whether stability labels can be edited for an engagement label."""

    try:
        normalized = int(label_id)
    except (TypeError, ValueError):
        return False
    return normalized == ENGAGEMENT_UNKNOWN or normalized in CUTTING_ENGAGEMENT_LABELS


def stability_labelable_engagement_mask(engagement) -> np.ndarray:
    """Return samples where stability labels may be edited."""

    engagement_arr = np.asarray(engagement, dtype=int)
    return (
        np.isin(engagement_arr, list(CUTTING_ENGAGEMENT_LABELS))
        | (engagement_arr == ENGAGEMENT_UNKNOWN)
    )


def unreviewed_auto_label_mask(
    labels,
    source,
    review_status,
    *,
    invalid_label_ids=(),
) -> np.ndarray:
    """Return labeled samples that still contain an unreviewed auto proposal."""

    labels_arr = np.asarray(labels, dtype=int).ravel()
    source_arr = np.asarray(source, dtype=int).ravel()
    review_arr = np.asarray(review_status, dtype=int).ravel()
    n = min(labels_arr.size, source_arr.size, review_arr.size)
    mask = np.zeros(n, dtype=bool)
    if n <= 0:
        return mask
    mask[:] = (
        (source_arr[:n] == LABEL_SOURCE_HEURISTIC_AUTO)
        & (review_arr[:n] == LABEL_REVIEW_UNREVIEWED)
    )
    invalid_ids = tuple(int(label_id) for label_id in invalid_label_ids)
    if invalid_ids:
        mask &= ~np.isin(labels_arr[:n], invalid_ids)
    return mask


def empty_label_tracks(n_samples: int) -> LabelTracks:
    """Create an unlabeled two-track structure for a fixed sample count."""

    n = max(0, int(n_samples))
    return LabelTracks(
        engagement=np.full(n, ENGAGEMENT_UNKNOWN, dtype=int),
        engagement_confidence=np.zeros(n, dtype=float),
        engagement_source=np.full(n, LABEL_SOURCE_UNKNOWN, dtype=np.int8),
        engagement_review_status=np.full(n, LABEL_REVIEW_UNREVIEWED, dtype=np.int8),
        engagement_human_confidence=np.full(n, HUMAN_CONFIDENCE_UNSET, dtype="<U8"),
        stability=np.full(n, STABILITY_NA, dtype=int),
        stability_confidence=np.zeros(n, dtype=float),
        stability_source=np.full(n, LABEL_SOURCE_UNKNOWN, dtype=np.int8),
        stability_review_status=np.full(n, LABEL_REVIEW_UNREVIEWED, dtype=np.int8),
        stability_human_confidence=np.full(n, HUMAN_CONFIDENCE_UNSET, dtype="<U8"),
    )


def migrate_legacy_labels_to_tracks(
    labels,
    confidence,
    *,
    source: int = LABEL_SOURCE_IMPORTED,
) -> LabelTracks:
    """Convert the historical flat label axis into engagement and stability.

    The legacy labels mixed process context and chatter state in one array. The
    migration preserves compatible semantics while assigning all generated
    samples to the same metadata source.
    """

    labels_arr = np.asarray(labels, dtype=int).ravel()
    n = int(labels_arr.size)
    if confidence is None:
        confidence_arr = np.ones(n, dtype=float)
    else:
        confidence_arr = np.asarray(confidence, dtype=float).ravel()
        if confidence_arr.size != n:
            confidence_arr = np.ones(n, dtype=float)

    tracks = empty_label_tracks(n)
    tracks.engagement_source[:] = int(source)
    tracks.stability_source[:] = int(source)
    review_status = default_review_status_for_source(source)
    tracks.engagement_review_status[:] = review_status
    tracks.stability_review_status[:] = review_status
    if source == LABEL_SOURCE_HEURISTIC_AUTO:
        tracks.engagement_human_confidence[:] = HUMAN_CONFIDENCE_UNSET
        tracks.stability_human_confidence[:] = HUMAN_CONFIDENCE_UNSET
    else:
        for level_value in np.unique(confidence_arr):
            level = human_confidence_level_from_weight(level_value)
            tracks.engagement_human_confidence[confidence_arr == level_value] = level
            tracks.stability_human_confidence[confidence_arr == level_value] = level

    valid_conf = np.asarray(confidence_arr, dtype=float)

    stability_mask = np.isin(
        labels_arr,
        [STABILITY_CHATTER, STABILITY_STABLE, STABILITY_TRANSITION],
    )
    tracks.engagement[stability_mask] = ENGAGEMENT_UNKNOWN_CUTTING
    tracks.engagement_confidence[stability_mask] = valid_conf[stability_mask]
    tracks.stability[stability_mask] = labels_arr[stability_mask]
    tracks.stability_confidence[stability_mask] = valid_conf[stability_mask]

    air_mask = labels_arr == 3
    tracks.engagement[air_mask] = ENGAGEMENT_OUTSIDE_MATERIAL
    tracks.engagement_confidence[air_mask] = valid_conf[air_mask]
    tracks.stability[air_mask] = STABILITY_NA
    tracks.stability_confidence[air_mask] = 0.0

    entry_exit_mask = labels_arr == 4
    tracks.engagement[entry_exit_mask] = ENGAGEMENT_MATERIAL_ENTRY_EXIT
    tracks.engagement_confidence[entry_exit_mask] = valid_conf[entry_exit_mask]
    tracks.stability[entry_exit_mask] = STABILITY_NA
    tracks.stability_confidence[entry_exit_mask] = 0.0

    spindle_off_mask = labels_arr == 5
    tracks.engagement[spindle_off_mask] = ENGAGEMENT_SPINDLE_OFF
    tracks.engagement_confidence[spindle_off_mask] = valid_conf[spindle_off_mask]
    tracks.stability[spindle_off_mask] = STABILITY_NA
    tracks.stability_confidence[spindle_off_mask] = 0.0

    unlabeled_mask = labels_arr == UNLABELED_LABEL_ID
    tracks.engagement[unlabeled_mask] = ENGAGEMENT_UNKNOWN
    tracks.engagement_confidence[unlabeled_mask] = 0.0
    tracks.engagement_source[unlabeled_mask] = LABEL_SOURCE_UNKNOWN
    tracks.stability[unlabeled_mask] = STABILITY_NA
    tracks.stability_confidence[unlabeled_mask] = 0.0
    tracks.stability_source[unlabeled_mask] = LABEL_SOURCE_UNKNOWN

    enforce_track_constraints(tracks)
    return tracks


def migrate_track_aware_ml_labels_to_tracks(
    labels,
    confidence,
    *,
    source: int = LABEL_SOURCE_HEURISTIC_AUTO,
) -> LabelTracks:
    """Map the ML six-class target into complete process/stability tracks.

    Target IDs are 0=Chatter, 1=Stable, 2=Transition, 3=Air Cut,
    4=Entry, 5=Spindle Off, and 6=Exit.
    """

    labels_arr = np.asarray(labels, dtype=int).ravel()
    n = int(labels_arr.size)
    confidence_arr = np.asarray(confidence, dtype=float).ravel()
    if confidence_arr.size != n:
        confidence_arr = np.ones(n, dtype=float)

    tracks = empty_label_tracks(n)
    tracks.engagement_source[:] = int(source)
    tracks.stability_source[:] = int(source)
    review_status = default_review_status_for_source(source)
    tracks.engagement_review_status[:] = review_status
    tracks.stability_review_status[:] = review_status

    stability_mask = np.isin(
        labels_arr,
        [STABILITY_CHATTER, STABILITY_STABLE, STABILITY_TRANSITION],
    )
    tracks.engagement[stability_mask] = ENGAGEMENT_UNKNOWN_CUTTING
    tracks.engagement_confidence[stability_mask] = confidence_arr[stability_mask]
    tracks.stability[stability_mask] = labels_arr[stability_mask]
    tracks.stability_confidence[stability_mask] = confidence_arr[stability_mask]

    air_mask = labels_arr == 3
    tracks.engagement[air_mask] = ENGAGEMENT_OUTSIDE_MATERIAL
    tracks.engagement_confidence[air_mask] = confidence_arr[air_mask]

    entry_mask = labels_arr == 4
    tracks.engagement[entry_mask] = ENGAGEMENT_MATERIAL_ENTRY
    tracks.engagement_confidence[entry_mask] = confidence_arr[entry_mask]
    tracks.stability[entry_mask] = STABILITY_TRANSITION
    tracks.stability_confidence[entry_mask] = confidence_arr[entry_mask]

    spindle_mask = labels_arr == 5
    tracks.engagement[spindle_mask] = ENGAGEMENT_SPINDLE_OFF
    tracks.engagement_confidence[spindle_mask] = confidence_arr[spindle_mask]

    exit_mask = labels_arr == 6
    tracks.engagement[exit_mask] = ENGAGEMENT_MATERIAL_EXIT
    tracks.engagement_confidence[exit_mask] = confidence_arr[exit_mask]
    tracks.stability[exit_mask] = STABILITY_TRANSITION
    tracks.stability_confidence[exit_mask] = confidence_arr[exit_mask]

    tracks.engagement_human_confidence[:] = HUMAN_CONFIDENCE_UNSET
    tracks.stability_human_confidence[:] = HUMAN_CONFIDENCE_UNSET
    enforce_track_constraints(tracks)
    return tracks


def _is_entry_exit_boundary_label(label_id: int | None) -> bool:
    try:
        label = int(label_id)
    except (TypeError, ValueError):
        return False
    return label in ENTRY_EXIT_BOUNDARY_ENGAGEMENT_LABELS


def _nearest_entry_exit_boundary_distance(labels: np.ndarray, index: int, step: int) -> int | None:
    distance = 0
    cursor = int(index)
    while 0 <= cursor < labels.size:
        distance += 1
        label = int(labels[cursor])
        if _is_entry_exit_boundary_label(label):
            return distance
        if label != ENGAGEMENT_MATERIAL_ENTRY_EXIT:
            return None
        cursor += int(step)
    return None


def resolve_material_entry_exit_labels(engagement) -> None:
    """Resolve legacy combined entry/exit labels into entry or exit in place."""

    labels = np.asarray(engagement)
    if labels.size <= 0:
        return

    n = int(labels.size)
    idx = 0
    while idx < n:
        if int(labels[idx]) != ENGAGEMENT_MATERIAL_ENTRY_EXIT:
            idx += 1
            continue

        start = idx
        while idx < n and int(labels[idx]) == ENGAGEMENT_MATERIAL_ENTRY_EXIT:
            idx += 1
        end = idx
        length = end - start

        left_is_boundary = start == 0 or _is_entry_exit_boundary_label(int(labels[start - 1]))
        right_is_boundary = end >= n or _is_entry_exit_boundary_label(int(labels[end]))

        if left_is_boundary and right_is_boundary:
            if length == 1:
                labels[start:end] = ENGAGEMENT_MATERIAL_ENTRY
            else:
                midpoint = start + max(1, length // 2)
                labels[start:midpoint] = ENGAGEMENT_MATERIAL_ENTRY
                labels[midpoint:end] = ENGAGEMENT_MATERIAL_EXIT
        elif left_is_boundary:
            labels[start:end] = ENGAGEMENT_MATERIAL_ENTRY
        elif right_is_boundary:
            labels[start:end] = ENGAGEMENT_MATERIAL_EXIT
        else:
            left_distance = _nearest_entry_exit_boundary_distance(labels, start - 1, -1)
            right_distance = _nearest_entry_exit_boundary_distance(labels, end, 1)
            if right_distance is not None and (
                left_distance is None or right_distance < left_distance
            ):
                labels[start:end] = ENGAGEMENT_MATERIAL_EXIT
            else:
                labels[start:end] = ENGAGEMENT_MATERIAL_ENTRY


def compose_legacy_labels_from_tracks(tracks: LabelTracks) -> tuple[np.ndarray, np.ndarray]:
    """Build the flat compatibility label axis from two-track labels."""

    engagement = np.asarray(tracks.engagement, dtype=int)
    engagement_conf = np.asarray(tracks.engagement_confidence, dtype=float)
    stability = np.asarray(tracks.stability, dtype=int)
    stability_conf = np.asarray(tracks.stability_confidence, dtype=float)
    n = min(engagement.size, engagement_conf.size, stability.size, stability_conf.size)

    labels = np.full(n, UNLABELED_LABEL_ID, dtype=int)
    confidence = np.zeros(n, dtype=float)

    stability_mask = np.isin(
        stability[:n],
        [STABILITY_CHATTER, STABILITY_STABLE, STABILITY_TRANSITION],
    )
    labels[stability_mask] = stability[:n][stability_mask]
    confidence[stability_mask] = stability_conf[:n][stability_mask]

    unset_mask = labels == UNLABELED_LABEL_ID
    engagement_slice = engagement[:n]
    engagement_conf_slice = engagement_conf[:n]

    outside_mask = unset_mask & (engagement_slice == ENGAGEMENT_OUTSIDE_MATERIAL)
    labels[outside_mask] = 3
    confidence[outside_mask] = engagement_conf_slice[outside_mask]

    entry_exit_mask = unset_mask & np.isin(
        engagement_slice,
        [ENGAGEMENT_MATERIAL_ENTRY_EXIT, ENGAGEMENT_MATERIAL_ENTRY, ENGAGEMENT_MATERIAL_EXIT],
    )
    labels[entry_exit_mask] = 4
    confidence[entry_exit_mask] = engagement_conf_slice[entry_exit_mask]

    spindle_mask = unset_mask & np.isin(
        engagement_slice,
        [ENGAGEMENT_SPINDLE_OFF, ENGAGEMENT_SPINDLE_STARTUP_POST],
    )
    labels[spindle_mask] = 5
    confidence[spindle_mask] = engagement_conf_slice[spindle_mask]

    return labels, confidence


def enforce_track_constraints(tracks: LabelTracks) -> None:
    """Apply schema invariants in place.

    Non-cutting engagement clears stability metadata. Unknown engagement clears
    engagement metadata. Call this before saving or when arrays were assembled
    from partially trusted sources.
    """

    n = min(
        tracks.engagement.size,
        tracks.engagement_confidence.size,
        tracks.engagement_source.size,
        tracks.stability.size,
        tracks.stability_confidence.size,
        tracks.stability_source.size,
    )
    if n <= 0:
        return

    engagement_view = tracks.engagement[:n]
    resolve_material_entry_exit_labels(engagement_view)
    engagement_conf_view = tracks.engagement_confidence[:n]
    engagement_source_view = tracks.engagement_source[:n]
    engagement_review_view = (
        tracks.engagement_review_status[:n]
        if tracks.engagement_review_status is not None
        else None
    )
    engagement_human_conf_view = (
        tracks.engagement_human_confidence[:n]
        if tracks.engagement_human_confidence is not None
        else None
    )
    stability_view = tracks.stability[:n]
    stability_conf_view = tracks.stability_confidence[:n]
    stability_source_view = tracks.stability_source[:n]
    stability_review_view = (
        tracks.stability_review_status[:n]
        if tracks.stability_review_status is not None
        else None
    )
    stability_human_conf_view = (
        tracks.stability_human_confidence[:n]
        if tracks.stability_human_confidence is not None
        else None
    )

    cutting_mask = np.isin(engagement_view, list(CUTTING_ENGAGEMENT_LABELS))
    outside_cut = ~cutting_mask
    stability_view[outside_cut] = STABILITY_NA
    stability_conf_view[outside_cut] = 0.0
    stability_source_view[outside_cut] = LABEL_SOURCE_UNKNOWN
    if stability_review_view is not None:
        stability_review_view[outside_cut] = LABEL_REVIEW_UNREVIEWED
    if stability_human_conf_view is not None:
        stability_human_conf_view[outside_cut] = HUMAN_CONFIDENCE_UNSET

    unknown_conf_mask = engagement_view == ENGAGEMENT_UNKNOWN
    engagement_conf_view[unknown_conf_mask] = 0.0
    engagement_source_view[unknown_conf_mask] = LABEL_SOURCE_UNKNOWN
    if engagement_review_view is not None:
        engagement_review_view[unknown_conf_mask] = LABEL_REVIEW_UNREVIEWED
    if engagement_human_conf_view is not None:
        engagement_human_conf_view[unknown_conf_mask] = HUMAN_CONFIDENCE_UNSET


def tracks_from_arrays(
    *,
    engagement,
    engagement_confidence,
    engagement_source=None,
    engagement_review_status=None,
    engagement_human_confidence=None,
    stability,
    stability_confidence,
    stability_source=None,
    stability_review_status=None,
    stability_human_confidence=None,
    n_samples: int,
) -> LabelTracks:
    """Build constrained label tracks from partial or differently sized arrays."""

    tracks = empty_label_tracks(n_samples)

    def _copy(dst: np.ndarray, src, dtype) -> None:
        if src is None:
            return
        arr = np.asarray(src, dtype=dtype).ravel()
        n = min(dst.size, arr.size)
        if n > 0:
            dst[:n] = arr[:n]

    _copy(tracks.engagement, engagement, int)
    _copy(tracks.engagement_confidence, engagement_confidence, float)
    _copy(tracks.engagement_source, engagement_source, np.int8)
    _copy(tracks.engagement_review_status, engagement_review_status, np.int8)
    _copy(tracks.engagement_human_confidence, engagement_human_confidence, "<U8")
    _copy(tracks.stability, stability, int)
    _copy(tracks.stability_confidence, stability_confidence, float)
    _copy(tracks.stability_source, stability_source, np.int8)
    _copy(tracks.stability_review_status, stability_review_status, np.int8)
    _copy(tracks.stability_human_confidence, stability_human_confidence, "<U8")
    enforce_track_constraints(tracks)
    return tracks
