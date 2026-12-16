# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Project landing page for selecting a measurement project."""

from __future__ import annotations

from pathlib import Path

from PySide6 import QtCore, QtGui, QtWidgets

from labeling_tool.services.project_service import ProjectInfo


class ProjectsPage(QtWidgets.QWidget):
    """Start page that lets the user choose the active measurement project."""

    projectActivated = QtCore.Signal(str)
    projectCreateRequested = QtCore.Signal(str)
    projectRenameRequested = QtCore.Signal(str, str)
    projectArchiveRequested = QtCore.Signal(str)
    workingDirectoryChangeRequested = QtCore.Signal(str)
    refreshRequested = QtCore.Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._projects: list[ProjectInfo] = []
        self._active_project_key: str | None = None
        self._data_dir = ""
        self._build_ui()

    def _build_ui(self) -> None:
        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(8)

        title_row = QtWidgets.QHBoxLayout()
        title = QtWidgets.QLabel("Projects")
        title.setStyleSheet("font-weight: 700; font-size: 16px;")
        title_row.addWidget(title)
        title_row.addStretch(1)

        self.refresh_button = QtWidgets.QPushButton("Refresh")
        self.refresh_button.clicked.connect(self.refreshRequested.emit)
        title_row.addWidget(self.refresh_button)

        self.new_project_button = QtWidgets.QPushButton("New Project")
        self.new_project_button.clicked.connect(self._request_new_project)
        title_row.addWidget(self.new_project_button)
        root.addLayout(title_row)

        directory_row = QtWidgets.QHBoxLayout()
        directory_row.addWidget(QtWidgets.QLabel("Measurement Data Root"))
        self.directory_edit = QtWidgets.QLineEdit()
        self.directory_edit.setReadOnly(True)
        directory_row.addWidget(self.directory_edit, stretch=1)
        self.choose_directory_button = QtWidgets.QPushButton("Choose ...")
        self.choose_directory_button.clicked.connect(self._choose_working_directory)
        directory_row.addWidget(self.choose_directory_button)
        self.open_directory_button = QtWidgets.QPushButton("Open")
        self.open_directory_button.clicked.connect(self._open_data_root)
        directory_row.addWidget(self.open_directory_button)
        root.addLayout(directory_row)

        self.table = QtWidgets.QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Project", "Measurements", "Machines", "Folder"])
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.setAlternatingRowColors(True)
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.itemDoubleClicked.connect(lambda _item: self._open_selected_project())
        self.table.itemSelectionChanged.connect(self._update_buttons)
        root.addWidget(self.table, stretch=1)

        action_row = QtWidgets.QHBoxLayout()
        self.active_label = QtWidgets.QLabel("No project selected.")
        action_row.addWidget(self.active_label, stretch=1)
        self.open_project_button = QtWidgets.QPushButton("Open Project")
        self.open_project_button.clicked.connect(self._open_selected_project)
        action_row.addWidget(self.open_project_button)
        self.rename_project_button = QtWidgets.QPushButton("Rename Project")
        self.rename_project_button.clicked.connect(self._request_rename_project)
        action_row.addWidget(self.rename_project_button)
        self.archive_project_button = QtWidgets.QPushButton("Archive Project")
        self.archive_project_button.clicked.connect(self._request_archive_project)
        action_row.addWidget(self.archive_project_button)
        root.addLayout(action_row)
        self._update_buttons()

    def set_context(
        self,
        *,
        projects: list[ProjectInfo],
        active_project_key: str | None,
        data_dir: str,
    ) -> None:
        self._projects = list(projects or [])
        self._active_project_key = str(active_project_key or "") or None
        self._data_dir = str(data_dir or "")
        self.directory_edit.setText(self._data_dir)
        self.directory_edit.setToolTip(self._data_dir)
        self._populate_table()

    def _populate_table(self) -> None:
        self.table.setSortingEnabled(False)
        self.table.setRowCount(len(self._projects))
        selected_row = 0
        for row, project in enumerate(self._projects):
            values = [
                project.display_name,
                str(project.file_count),
                str(project.machine_count),
                project.path,
            ]
            for column, value in enumerate(values):
                item = QtWidgets.QTableWidgetItem(value)
                if column in (1, 2):
                    item.setTextAlignment(QtCore.Qt.AlignCenter)
                if column == 0:
                    item.setData(QtCore.Qt.UserRole, project.key)
                if project.key == self._active_project_key:
                    font = item.font()
                    font.setBold(True)
                    item.setFont(font)
                    selected_row = row
                self.table.setItem(row, column, item)
        self.table.resizeColumnsToContents()
        self.table.setSortingEnabled(True)
        if self._projects:
            self.table.selectRow(selected_row)
        self._update_active_label()
        self._update_buttons()

    def _selected_project_key(self) -> str | None:
        rows = self.table.selectionModel().selectedRows()
        if not rows:
            return None
        item = self.table.item(rows[0].row(), 0)
        if item is None:
            return None
        value = item.data(QtCore.Qt.UserRole)
        return str(value or "") or None

    def _selected_project(self) -> ProjectInfo | None:
        key = self._selected_project_key()
        for project in self._projects:
            if project.key == key:
                return project
        return None

    def _update_active_label(self) -> None:
        active = next(
            (project for project in self._projects if project.key == self._active_project_key),
            None,
        )
        if active is None:
            self.active_label.setText("No project selected.")
            return
        self.active_label.setText(
            f"Active project: {active.display_name} "
            f"({active.file_count} measurements, {active.machine_count} machines)"
        )

    def _update_buttons(self) -> None:
        selected_project = self._selected_project()
        has_selection = selected_project is not None
        self.open_project_button.setEnabled(has_selection)
        self.rename_project_button.setEnabled(has_selection)
        self.archive_project_button.setEnabled(has_selection)
        self.open_directory_button.setEnabled(bool(self._data_dir))

    def _request_new_project(self) -> None:
        name, accepted = QtWidgets.QInputDialog.getText(
            self,
            "New Project",
            "Project name:",
        )
        if not accepted:
            return
        name = str(name or "").strip()
        if not name:
            QtWidgets.QMessageBox.warning(self, "Invalid Project Name", "Project name must not be empty.")
            return
        self.projectCreateRequested.emit(name)

    def _open_selected_project(self) -> None:
        key = self._selected_project_key()
        if key:
            self.projectActivated.emit(key)

    def _request_rename_project(self) -> None:
        project = self._selected_project()
        if project is None:
            return
        name, accepted = QtWidgets.QInputDialog.getText(
            self,
            "Rename Project",
            "New project name:",
            text=project.display_name,
        )
        if not accepted:
            return
        name = str(name or "").strip()
        if not name:
            QtWidgets.QMessageBox.warning(self, "Invalid Project Name", "Project name must not be empty.")
            return
        self.projectRenameRequested.emit(project.key, name)

    def _request_archive_project(self) -> None:
        project = self._selected_project()
        if project is None:
            return
        self.projectArchiveRequested.emit(project.key)

    def _choose_working_directory(self) -> None:
        start_dir = self._data_dir or str(Path.home())
        selected_dir = QtWidgets.QFileDialog.getExistingDirectory(
            self,
            "Choose Measurement Data Root",
            start_dir,
            QtWidgets.QFileDialog.ShowDirsOnly | QtWidgets.QFileDialog.DontResolveSymlinks,
        )
        if selected_dir:
            self.workingDirectoryChangeRequested.emit(selected_dir)

    def _open_data_root(self) -> None:
        if not self._data_dir:
            return
        QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(self._data_dir))
