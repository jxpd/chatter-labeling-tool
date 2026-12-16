# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Explicit sample-rate confirmation for unresolved ML training inputs."""

from __future__ import annotations

from PySide6 import QtCore, QtWidgets

from labeling_tool.services.ml_workbench_service import (
    SAMPLE_RATE_PERSISTENCE_MACHINE_DEFAULT,
    SAMPLE_RATE_PERSISTENCE_RUN,
    TrainingSampleRateResolution,
    UnresolvedSampleRateGroup,
    build_training_sample_rate_resolution,
)


class TrainingSampleRateDialog(QtWidgets.QDialog):
    """Review editable per-machine fallbacks before starting ML training."""

    def __init__(
        self,
        groups: tuple[UnresolvedSampleRateGroup, ...],
        parent=None,
    ) -> None:
        super().__init__(parent)
        if not groups:
            raise ValueError(
                "TrainingSampleRateDialog requires at least one unresolved group."
            )
        self._groups = tuple(groups)
        self._rows: list[
            tuple[
                UnresolvedSampleRateGroup,
                QtWidgets.QDoubleSpinBox,
                QtWidgets.QComboBox,
            ]
        ] = []

        self.setWindowTitle("Confirm Training Sample Rates")
        self.setWindowModality(QtCore.Qt.WindowModal)
        self.resize(820, 360)

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(12)

        explanation = QtWidgets.QLabel(
            "The selected training data contain measurements without a "
            "resolvable sample rate. Review the proposed value for every "
            "machine. The value is used only when no file-specific, annotation, "
            "or existing machine value is available."
        )
        explanation.setWordWrap(True)
        layout.addWidget(explanation)

        table = QtWidgets.QTableWidget(len(groups), 4, self)
        table.setHorizontalHeaderLabels(
            (
                "Machine",
                "Affected training inputs",
                "Sample rate (Hz)",
                "Persistence",
            )
        )
        table.verticalHeader().setVisible(False)
        table.setSelectionMode(QtWidgets.QAbstractItemView.NoSelection)
        table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        table.setAlternatingRowColors(True)
        table.horizontalHeader().setSectionResizeMode(
            0,
            QtWidgets.QHeaderView.ResizeToContents,
        )
        table.horizontalHeader().setSectionResizeMode(
            1,
            QtWidgets.QHeaderView.Stretch,
        )
        table.horizontalHeader().setSectionResizeMode(
            2,
            QtWidgets.QHeaderView.ResizeToContents,
        )
        table.horizontalHeader().setSectionResizeMode(
            3,
            QtWidgets.QHeaderView.ResizeToContents,
        )

        for row, group in enumerate(groups):
            machine_item = QtWidgets.QTableWidgetItem(group.machine_name)
            machine_item.setToolTip(
                f"Stable machine key: {group.machine_slug or 'unresolved'}"
            )
            table.setItem(row, 0, machine_item)

            affected_item = QtWidgets.QTableWidgetItem(
                f"{group.selected_label_sets} label set(s), "
                f"{group.unique_measurements} measurement(s)"
            )
            affected_item.setToolTip(
                f"Proposal source: {group.suggestion_source}\n\n"
                + "\n".join(group.label_files)
            )
            table.setItem(row, 1, affected_item)

            sample_rate_spin = QtWidgets.QDoubleSpinBox(table)
            sample_rate_spin.setObjectName(
                f"sampleRateSpin_{group.machine_slug or 'unknown'}"
            )
            sample_rate_spin.setDecimals(6)
            sample_rate_spin.setRange(0.0, 1_000_000_000.0)
            sample_rate_spin.setSpecialValueText("Enter sample rate")
            sample_rate_spin.setSingleStep(100.0)
            sample_rate_spin.setValue(group.suggested_sample_rate_hz or 0.0)
            sample_rate_spin.setSuffix(" Hz")
            sample_rate_spin.setToolTip(
                "Editable proposal. Its original value and source are retained "
                "in the training manifest."
            )
            table.setCellWidget(row, 2, sample_rate_spin)

            persistence_combo = QtWidgets.QComboBox(table)
            persistence_combo.setObjectName(
                f"sampleRatePersistence_{group.machine_slug or 'unknown'}"
            )
            persistence_combo.addItem(
                "This training run only",
                SAMPLE_RATE_PERSISTENCE_RUN,
            )
            if group.machine_slug:
                persistence_combo.addItem(
                    "Save as machine default",
                    SAMPLE_RATE_PERSISTENCE_MACHINE_DEFAULT,
                )
            persistence_combo.setToolTip(
                "A machine default is written to the user-specific "
                "machine_defaults.json configuration and reused in future runs."
            )
            table.setCellWidget(row, 3, persistence_combo)
            self._rows.append(
                (group, sample_rate_spin, persistence_combo)
            )

        table.resizeRowsToContents()
        layout.addWidget(table, stretch=1)

        source_note = QtWidgets.QLabel(
            "A proposal may come from one consistent rate already resolved for "
            "the selected machine or from the measurement-metadata default. "
            "Confirmation records the entered value, proposal source, "
            "persistence choice, and confirmation time in the request and "
            "model dataset manifest."
        )
        source_note.setWordWrap(True)
        layout.addWidget(source_note)

        self.confirmation_checkbox = QtWidgets.QCheckBox(
            "I have reviewed every sample rate and explicitly confirm these "
            "values for training.",
            self,
        )
        self.confirmation_checkbox.setObjectName(
            "trainingSampleRateConfirmation"
        )
        layout.addWidget(self.confirmation_checkbox)

        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.Cancel,
            parent=self,
        )
        self.confirm_button = buttons.addButton(
            "Confirm and Continue",
            QtWidgets.QDialogButtonBox.AcceptRole,
        )
        self.confirm_button.setEnabled(False)
        self.confirmation_checkbox.toggled.connect(self._update_confirmation)
        for _group, sample_rate_spin, _persistence in self._rows:
            sample_rate_spin.valueChanged.connect(self._update_confirmation)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _update_confirmation(self) -> None:
        self.confirm_button.setEnabled(
            self.confirmation_checkbox.isChecked()
            and all(spin.value() > 0 for _group, spin, _persistence in self._rows)
        )

    def confirmed_resolutions(
        self,
    ) -> tuple[TrainingSampleRateResolution, ...]:
        """Return validated confirmations represented by the current controls."""

        if not self.confirmation_checkbox.isChecked():
            raise ValueError(
                "The sample-rate values have not been explicitly confirmed."
            )
        return tuple(
            build_training_sample_rate_resolution(
                group,
                sample_rate_hz=sample_rate_spin.value(),
                persistence=str(persistence_combo.currentData()),
            )
            for group, sample_rate_spin, persistence_combo in self._rows
        )


__all__ = ["TrainingSampleRateDialog"]
