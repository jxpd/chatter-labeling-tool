# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Which engagement states the labelling UI still offers."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from labeling_tool.label_schema import (  # noqa: E402
    ENGAGEMENT_LABELS,
    ENGAGEMENT_MATERIAL_ENTRY_EXIT,
    ENGAGEMENT_SPINDLE_STARTUP_POST,
    ENGAGEMENT_STEADY,
    ENGAGEMENT_TURNS,
    ENGAGEMENT_VARYING,
    NON_SELECTABLE_ENGAGEMENT_LABELS,
)


def test_retired_states_are_no_longer_offered() -> None:
    assert NON_SELECTABLE_ENGAGEMENT_LABELS == {
        ENGAGEMENT_MATERIAL_ENTRY_EXIT,
        ENGAGEMENT_SPINDLE_STARTUP_POST,
        ENGAGEMENT_TURNS,
    }


def test_the_states_actually_used_stay_offered() -> None:
    """Every state the project's own label sets contain must remain available."""

    used = {
        "Outside Material",
        "Spindle Off",
        "Material Entry",
        "Material Exit",
        "Unknown Cutting",
        "Steady Engagement",
        "Varying Engagement",
    }
    offered = {
        name
        for label_id, name in ENGAGEMENT_LABELS.items()
        if label_id not in NON_SELECTABLE_ENGAGEMENT_LABELS
    }

    assert used <= offered


def test_retired_states_remain_readable() -> None:
    """Removing them from the picker must not remove them from the schema.

    Imported or foreign label sets may still carry these codes and have to keep
    rendering with their own name and colour.
    """

    for label_id in NON_SELECTABLE_ENGAGEMENT_LABELS:
        assert label_id in ENGAGEMENT_LABELS
        assert ENGAGEMENT_LABELS[label_id]


def test_turning_is_covered_by_varying_engagement() -> None:
    """The retired turning state is redundant with an offered one."""

    assert ENGAGEMENT_TURNS in NON_SELECTABLE_ENGAGEMENT_LABELS
    assert ENGAGEMENT_VARYING not in NON_SELECTABLE_ENGAGEMENT_LABELS
    assert ENGAGEMENT_STEADY not in NON_SELECTABLE_ENGAGEMENT_LABELS
