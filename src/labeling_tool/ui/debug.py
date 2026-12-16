# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Lightweight debug helpers for the Qt UI."""

from __future__ import annotations

import os
import time


_DEBUG_ENABLED = os.getenv("LABEL_TOOL_QT_DEBUG", "off").strip().lower() in {"1", "true", "yes", "on"}
_CATEGORY_FILTER = {
    part.strip().lower()
    for part in os.getenv("LABEL_TOOL_QT_DEBUG_CATEGORIES", "").split(",")
    if part.strip()
}
_LAST_LOGGED: dict[tuple[str, str], float] = {}


def qt_debug_enabled(category: str | None = None) -> bool:
    if not _DEBUG_ENABLED:
        return False
    if category is None or not _CATEGORY_FILTER:
        return True
    return category.strip().lower() in _CATEGORY_FILTER


def qt_debug(category: str, message: str, *, throttle_key: str | None = None, min_interval_s: float = 0.0) -> None:
    if not qt_debug_enabled(category):
        return
    key = (category.strip().lower(), throttle_key or message)
    now = time.monotonic()
    if min_interval_s > 0.0:
        previous = _LAST_LOGGED.get(key, 0.0)
        if (now - previous) < min_interval_s:
            return
    _LAST_LOGGED[key] = now
    print(f"[QT_DEBUG:{category}] {message}")
