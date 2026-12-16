# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Shared constants for unlabeled work ranges."""

from __future__ import annotations


UNLABELED_LABEL_ID = -1
UNLABELED_LABEL_NAME = "Unlabeled"


def is_unlabeled_label(label_id: int | None) -> bool:
    try:
        return int(label_id) == UNLABELED_LABEL_ID
    except (TypeError, ValueError):
        return False
