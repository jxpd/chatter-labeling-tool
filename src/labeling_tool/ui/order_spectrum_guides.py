# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Shared guide definitions for order-spectrum plots."""

from __future__ import annotations

import math

from labeling_tool.ui.constants import (
    FFT_SPINDLE_GUIDE_COLOR,
    FFT_TOOTH_GUIDE_COLOR,
)


def build_order_axis_guides(*, num_teeth: int, max_order: float) -> list[dict]:
    """Return compact guide groups for an order-spectrum x-axis.

    Order 1 is the spindle rotation order ``f_rot``.  Tooth passing ``fz`` is
    therefore at order ``num_teeth``.
    """

    try:
        upper_order = float(max_order)
    except (TypeError, ValueError):
        return []
    if not math.isfinite(upper_order) or upper_order <= 0.0:
        return []

    groups: list[dict] = []

    def add_group(
        *,
        legend_label: str,
        color: str,
        state_key: str,
        guides: list[dict],
        checked: bool,
    ) -> None:
        visible_guides = [
            guide
            for guide in guides
            if 0.0 < float(guide.get("center", 0.0) or 0.0) <= upper_order
        ]
        if not visible_guides:
            return
        groups.append(
            {
                "guides": visible_guides,
                "legend_label": legend_label,
                "legend_color": color,
                "state_key": state_key,
                "checked": bool(checked),
            }
        )

    add_group(
        legend_label="f_rot",
        color=FFT_SPINDLE_GUIDE_COLOR,
        state_key="order_spindle_base",
        guides=[
            {
                "center": 1.0,
                "label": "f_rot",
                "color": FFT_SPINDLE_GUIDE_COLOR,
            }
        ],
        checked=True,
    )

    max_integer_order = int(math.floor(upper_order))
    add_group(
        legend_label="xf_rot",
        color=FFT_SPINDLE_GUIDE_COLOR,
        state_key="order_spindle_multiples",
        guides=[
            {
                "center": float(order),
                "label": f"{order}x",
                "color": FFT_SPINDLE_GUIDE_COLOR,
            }
            for order in range(2, max_integer_order + 1)
        ],
        checked=False,
    )

    tooth_count = int(num_teeth or 0)
    if tooth_count <= 1:
        return groups

    add_group(
        legend_label="fz",
        color=FFT_TOOTH_GUIDE_COLOR,
        state_key="order_tooth_base",
        guides=[
            {
                "center": float(tooth_count),
                "label": "fz",
                "color": FFT_TOOTH_GUIDE_COLOR,
            }
        ],
        checked=True,
    )

    max_tooth_harmonic = int(math.floor(upper_order / float(tooth_count)))
    add_group(
        legend_label="xfz",
        color=FFT_TOOTH_GUIDE_COLOR,
        state_key="order_tooth_multiples",
        guides=[
            {
                "center": float(tooth_count * harmonic),
                "label": f"{harmonic}x",
                "color": FFT_TOOTH_GUIDE_COLOR,
            }
            for harmonic in range(2, max_tooth_harmonic + 1)
        ],
        checked=True,
    )

    return groups
