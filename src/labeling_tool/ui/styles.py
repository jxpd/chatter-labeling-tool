# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Central style helpers for the native Qt UI."""

from __future__ import annotations

from PySide6 import QtGui, QtWidgets

from labeling_tool.ui.constants import (
    WARNING_HIGHLIGHT_BACKGROUND_COLOR,
    WARNING_HIGHLIGHT_TEXT_COLOR,
    WARNING_TEXT_COLOR,
)


def warning_label_stylesheet(*, highlight: bool = False, bold: bool = False, padding_px: int = 0) -> str:
    parts = [
        f"color: {WARNING_HIGHLIGHT_TEXT_COLOR if highlight else WARNING_TEXT_COLOR};",
    ]
    if highlight:
        parts.append(f"background-color: {WARNING_HIGHLIGHT_BACKGROUND_COLOR};")
    if padding_px > 0:
        parts.append(f"padding: {int(padding_px)}px;")
    if bold:
        parts.append("font-weight: 600;")
    return " ".join(parts)


def apply_warning_item_style(
    item: QtWidgets.QTableWidgetItem,
    *,
    highlight: bool = True,
) -> QtWidgets.QTableWidgetItem:
    if item is None:
        return item

    text_color = WARNING_HIGHLIGHT_TEXT_COLOR if highlight else WARNING_TEXT_COLOR
    item.setForeground(QtGui.QBrush(QtGui.QColor(text_color)))
    if highlight:
        item.setBackground(QtGui.QBrush(QtGui.QColor(WARNING_HIGHLIGHT_BACKGROUND_COLOR)))
    return item
