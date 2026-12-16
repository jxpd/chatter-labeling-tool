# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Help page for the Qt UI."""

from __future__ import annotations

from PySide6 import QtCore, QtGui, QtWidgets

from labeling_tool.ui.constants import (
    HELP_LINKS,
    PAGE_TITLE_STYLE_LARGE,
    SECONDARY_TEXT_COLOR,
)


HELP_SECTIONS = [
    (
        "Labeling",
        [
            ("1", "Stability: Stable", "Stable cut."),
            ("2", "Stability: Transition", "Transition in chatter state."),
            ("3", "Stability: Chatter", "Chatter / instability."),
            ("Shift+1", "Process: Outside", "No material contact."),
            ("Shift+2", "Process: Entry", "Tool enters material."),
            ("Shift+3", "Process: Exit", "Tool exits material."),
            ("Shift+4", "Process: Unknown Cutting", "Cutting is active, context still unclear."),
            ("Shift+5", "Process: Steady", "Steady process state."),
            ("Shift+6", "Process: Varying", "Varying process state."),
            ("Shift+7", "Process: Spindle Off", "Spindle is stopped."),
            ("Arrow Up", "Confidence Up", "Move to the next higher confidence level."),
            ("Arrow Down", "Confidence Down", "Move to the next lower confidence level."),
            ("T", "Track Toggle", "Switch between stability and process track mode."),
            ("C", "Confirm Auto Label", "Confirm unreviewed auto labels in the current selection with the selected confidence."),
        ],
    ),
    (
        "Navigation",
        [
            ("Left/Right Arrows", "Batch or Free", "Batch mode: previous/next. Free mode: expand selection by one revolution."),
            ("Alt+L/R", "Snap Boundaries", "Jump to the previous or next label boundary."),
            ("Ctrl/Cmd+L/R", "Range Edge", "Jump to the beginning or end."),
            (
                "Shift+L/R",
                "Batch Extend / Shrink",
                "Batch mode: select or deselect the neighboring batch. Free mode: shrink by one revolution.",
            ),
            (
                "Shift+Alt+L/R",
                "Label Boundary",
                "Batch mode: extend to the next active-track label boundary. Free mode: shrink to a label boundary.",
            ),
            (
                "Shift+Ctrl/Cmd+L/R",
                "File Boundary",
                "Batch mode: select from the current batch through the file start/end. Free mode: shrink to one revolution.",
            ),
            ("M", "Mode Toggle", "Switch between batch and free mode."),
            ("A", "Alternate Range", "Save the alternate batch or alternate interval for the current mode, or swap with it."),
            ("N", "Next Uncertain", "Jump to the most uncertain unreviewed auto-labeled segment."),
            (
                "Right-click Overview",
                "Review Auto Label",
                "Highlight open auto proposals or confirm them with an explicit human confidence.",
            ),
        ],
    ),
    (
        "Selection",
        [
            ("Ctrl/Cmd+A", "Full Range", "Select all."),
            (
                "Click in Free Mode",
                "Set Boundary",
                "Set a free boundary and deselect the previous interval; click a seconds badge for its exact boundary.",
            ),
            (
                "Shift+Click",
                "Batch Span / Extend",
                "Batch mode: select the contiguous batch span. Free mode: extend the selection.",
            ),
            (
                "Ctrl/Cmd+Click",
                "Multiple Batches / Segment",
                "Batch mode: toggle individual batches. Free mode: select the current boundary segment.",
            ),
            ("Tab / F2", "Field Switch", "Switch between start and end fields."),
            ("Enter", "Apply Interval", "Apply the typed start/end interval."),
            ("Esc", "Reset", "Reset selection to the beginning."),
            ("Ctrl/Cmd+Del", "Clear Interval Field", "Clear the active input field."),
        ],
    ),
    (
        "File",
        [
            ("Ctrl/Cmd+S", "Save", "Save the current label state of the open file."),
        ],
    ),
    (
        "Undo / Redo",
        [
            ("Ctrl/Cmd+Z", "Undo", "Undo the last change."),
            ("Ctrl/Cmd+Shift+Z", "Redo", "Redo."),
            ("Ctrl/Cmd+Y", "Redo", "Alternative redo shortcut."),
        ],
    ),
    (
        "View",
        [
            ("F", "Focus Zoom", "Switch directly to rectangle zoom."),
            ("P", "Pan", "Switch directly to pan."),
            ("X/Y/Z", "Dashboard Axis", "Show only this axis in the dashboard overview and detail plots."),
            ("U", "Full Zoom Persistence", "Keep spectrogram full zoom and toggle FFT/orbit full zoom persistence."),
            ("Shift+U", "Spectrogram Full Zoom", "Toggle full spectrogram zoom persistence only."),
            ("H", "Home", "Reset view."),
            ("L", "Zoom to selection", "Batch +-10 % / Free +-50 %."),
            ("S", "Snap", "Snap to active-track boundaries or select the current label section, depending on Settings."),
            ("B", "Boundary Mode", "Toggle confidence boundaries on or off."),
            ("I", "Statistics", "Show segment statistics, or comparison statistics on the Comparison page."),
        ],
    ),
]


class HelpPage(QtWidgets.QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)

        title = QtWidgets.QLabel("Help")
        title.setStyleSheet(PAGE_TITLE_STYLE_LARGE)
        layout.addWidget(title)

        workflow_box = QtWidgets.QGroupBox("Recommended Labeling Workflow")
        workflow_layout = QtWidgets.QVBoxLayout(workflow_box)
        workflow_steps = QtWidgets.QLabel(
            "1. Label process state continuously in Free Mode.\n"
            "2. Add stability labels only for active cutting ranges.\n"
            "3. Set confidence before applying labels when uncertainty changes.\n"
            "4. Review uncertain auto labels, then save."
        )
        workflow_steps.setWordWrap(True)
        workflow_layout.addWidget(workflow_steps)
        workflow_note = QtWidgets.QLabel(
            "The optional Entry/Exit transition auto-fill can be enabled in Settings."
        )
        workflow_note.setWordWrap(True)
        workflow_note.setStyleSheet(f"color: {SECONDARY_TEXT_COLOR};")
        workflow_layout.addWidget(workflow_note)
        layout.addWidget(workflow_box)

        hint = QtWidgets.QLabel(
            "The most important shortcuts are grouped by topic. "
            "The table is read-only and provides a compact overview."
        )
        hint.setWordWrap(True)
        hint.setStyleSheet(f"color: {SECONDARY_TEXT_COLOR};")
        layout.addWidget(hint)

        self.table = QtWidgets.QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["Key", "Function", "Description"])
        self.table.verticalHeader().setVisible(False)
        self.table.setAlternatingRowColors(True)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.NoSelection)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.setFocusPolicy(QtCore.Qt.NoFocus)
        self.table.setWordWrap(True)
        self.table.setMinimumWidth(0)
        self.table.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(0, QtWidgets.QHeaderView.ResizeToContents)
        header.setSectionResizeMode(1, QtWidgets.QHeaderView.ResizeToContents)
        header.setSectionResizeMode(2, QtWidgets.QHeaderView.Stretch)
        layout.addWidget(self.table, stretch=1)

        self._populate_table()

        links_box = QtWidgets.QGroupBox("Additional Links")
        links_box.setSizePolicy(QtWidgets.QSizePolicy.Preferred, QtWidgets.QSizePolicy.Maximum)
        links_layout = QtWidgets.QVBoxLayout(links_box)
        for label, url, description in HELP_LINKS:
            button = QtWidgets.QPushButton(label)
            button.setSizePolicy(QtWidgets.QSizePolicy.Maximum, QtWidgets.QSizePolicy.Fixed)
            button.clicked.connect(lambda _checked=False, current=url: QtGui.QDesktopServices.openUrl(QtCore.QUrl(current)))
            links_layout.addWidget(button, alignment=QtCore.Qt.AlignLeft)

            desc = QtWidgets.QLabel(description)
            desc.setStyleSheet(f"color: {SECONDARY_TEXT_COLOR};")
            links_layout.addWidget(desc)
        layout.addWidget(links_box)

    def _populate_table(self) -> None:
        for section_title, rows in HELP_SECTIONS:
            self._append_section_row(section_title)
            for shortcut, action, description in rows:
                self._append_entry_row(shortcut, action, description)
        self.table.resizeRowsToContents()

    def _append_section_row(self, title: str) -> None:
        row = self.table.rowCount()
        self.table.insertRow(row)
        self.table.setSpan(row, 0, 1, 3)
        item = QtWidgets.QTableWidgetItem(title)
        font = item.font()
        font.setBold(True)
        item.setFont(font)
        item.setFlags(QtCore.Qt.ItemIsEnabled)
        item.setBackground(QtGui.QColor("#ececec"))
        self.table.setItem(row, 0, item)
        self.table.setRowHeight(row, 28)

    def _append_entry_row(self, shortcut: str, action: str, description: str) -> None:
        row = self.table.rowCount()
        self.table.insertRow(row)
        self.table.setItem(row, 0, self._make_item(shortcut))
        self.table.setItem(row, 1, self._make_item(action))
        self.table.setItem(row, 2, self._make_item(description))

    @staticmethod
    def _make_item(text: str) -> QtWidgets.QTableWidgetItem:
        item = QtWidgets.QTableWidgetItem(str(text))
        item.setFlags(QtCore.Qt.ItemIsEnabled)
        item.setTextAlignment(QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter)
        return item
