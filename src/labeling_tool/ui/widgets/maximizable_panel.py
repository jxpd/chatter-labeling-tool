# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Reusable panel container for maximizable plot widgets."""

from __future__ import annotations

from PySide6 import QtCore, QtWidgets


class _DetachedPanelDialog(QtWidgets.QDialog):
    def __init__(self, panel: "MaximizablePanel"):
        super().__init__(panel.window(), QtCore.Qt.Window)
        self._panel = panel
        self.setModal(False)

    def closeEvent(self, event) -> None:  # noqa: N802
        if self._panel is not None:
            self._panel._restore_from_detached_window(close_window=False)
        super().closeEvent(event)


class MaximizablePanel(QtWidgets.QFrame):
    """Show a widget in the layout and temporarily detach it when maximized."""

    detachedChanged = QtCore.Signal(bool)

    def __init__(self, content_widget: QtWidgets.QWidget | None = None, *, title: str = "", parent=None):
        super().__init__(parent)
        self._panel_title = str(title or "").strip()
        self._content_widget: QtWidgets.QWidget | None = None
        self._header_control: QtWidgets.QWidget | None = None
        self._detached_header_widget: QtWidgets.QWidget | None = None
        self._detached_header_origin: tuple[
            QtWidgets.QBoxLayout,
            QtWidgets.QWidget,
            int,
            int,
            QtCore.Qt.Alignment,
        ] | None = None
        self._detached_dialog: _DetachedPanelDialog | None = None
        self._restoring = False

        self.setFrameShape(QtWidgets.QFrame.NoFrame)
        self.setMinimumWidth(0)
        self.setMinimumHeight(0)
        self.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)

        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(4)

        self._header_widget = QtWidgets.QWidget(self)
        self._header_layout = QtWidgets.QHBoxLayout(self._header_widget)
        self._header_layout.setContentsMargins(0, 0, 0, 0)
        self._header_layout.setSpacing(4)
        self._title_label = QtWidgets.QLabel(self._panel_title, self._header_widget)
        self._title_label.setStyleSheet("font-size: 11px; color: #666666;")
        self._title_label.setVisible(bool(self._panel_title))
        self._header_layout.addWidget(self._title_label)
        self._header_layout.addStretch(1)
        self._toggle_button = QtWidgets.QToolButton(self._header_widget)
        self._toggle_button.setAutoRaise(True)
        self._toggle_button.setText("⤢")
        self._toggle_button.setToolTip("Maximize plot")
        self._toggle_button.clicked.connect(self.toggle_detached)
        self._header_layout.addWidget(self._toggle_button)
        root.addWidget(self._header_widget)
        self._header_widget.hide()

        self._stack = QtWidgets.QStackedWidget(self)
        root.addWidget(self._stack, stretch=1)

        self._content_host = QtWidgets.QWidget(self._stack)
        self._content_layout = QtWidgets.QVBoxLayout(self._content_host)
        self._content_layout.setContentsMargins(0, 0, 0, 0)
        self._content_layout.setSpacing(0)
        self._stack.addWidget(self._content_host)

        self._placeholder = QtWidgets.QWidget(self._stack)
        placeholder_layout = QtWidgets.QVBoxLayout(self._placeholder)
        placeholder_layout.setContentsMargins(12, 12, 12, 12)
        placeholder_layout.setSpacing(8)
        placeholder_layout.addStretch(1)
        self._placeholder_label = QtWidgets.QLabel("Plot is open in a separate window.", self._placeholder)
        self._placeholder_label.setAlignment(QtCore.Qt.AlignCenter)
        self._placeholder_label.setStyleSheet("color: #666666;")
        placeholder_layout.addWidget(self._placeholder_label)
        self._restore_button = QtWidgets.QPushButton("Minimize", self._placeholder)
        self._restore_button.clicked.connect(self.restore)
        placeholder_layout.addWidget(self._restore_button, alignment=QtCore.Qt.AlignHCenter)
        placeholder_layout.addStretch(1)
        self._stack.addWidget(self._placeholder)
        self._stack.setCurrentWidget(self._content_host)

        if content_widget is not None:
            self.set_content_widget(content_widget)

    def set_panel_title(self, title: str) -> None:
        self._panel_title = str(title or "").strip()
        self._title_label.setText(self._panel_title)
        self._title_label.setVisible(
            self._header_control is None and bool(self._panel_title)
        )
        if self._detached_dialog is not None:
            self._detached_dialog.setWindowTitle(self._window_title())

    def set_header_visible(self, visible: bool) -> None:
        self._header_widget.setVisible(bool(visible))

    def set_header_control(self, widget: QtWidgets.QWidget | None) -> None:
        """Replace the visible title with an interactive leading control.

        The textual panel title remains available for detached-window and
        export names.  A caller may move the control elsewhere temporarily and
        restore it later without rebuilding the panel.
        """

        if widget is self._header_control:
            return
        if self._header_control is not None:
            self._header_layout.removeWidget(self._header_control)
        self._header_control = widget
        if widget is not None:
            widget.setParent(self._header_widget)
            self._header_layout.insertWidget(0, widget)
        self._title_label.setVisible(widget is None and bool(self._panel_title))

    def release_header_control(self) -> QtWidgets.QWidget | None:
        """Detach and return the current leading control, if any."""

        widget = self._header_control
        if widget is None:
            return None
        self._header_layout.removeWidget(widget)
        self._header_control = None
        widget.setParent(None)
        self._title_label.setVisible(bool(self._panel_title))
        return widget

    def header_control(self) -> QtWidgets.QWidget | None:
        return self._header_control

    def set_detached_header_widget(self, widget: QtWidgets.QWidget | None) -> None:
        """Move an existing toolbar above the content only while detached."""

        if self.is_detached():
            raise RuntimeError("Detached header cannot be changed while the panel is detached.")
        self._detached_header_widget = widget

    def detached_header_widget(self) -> QtWidgets.QWidget | None:
        return self._detached_header_widget

    def set_content_widget(self, widget: QtWidgets.QWidget) -> None:
        if self._content_widget is widget:
            return
        if self._content_widget is not None:
            self._content_widget.setParent(None)
        self._content_widget = widget
        widget.setParent(self._content_host)
        self._content_layout.addWidget(widget)
        self._stack.setCurrentWidget(self._content_host)

    def content_widget(self) -> QtWidgets.QWidget | None:
        return self._content_widget

    def is_detached(self) -> bool:
        return self._detached_dialog is not None and self._detached_dialog.isVisible()

    def toggle_detached(self) -> None:
        if self.is_detached():
            self.restore()
        else:
            self.detach_and_maximize()

    def add_toggle_action(self, menu: QtWidgets.QMenu):
        """Add the canonical detach/restore action to a context menu."""

        action = menu.addAction("Minimize" if self.is_detached() else "Maximize in Window")
        action.triggered.connect(self.toggle_detached)
        return action

    def _attach_owner_shortcuts(self, dialog: QtWidgets.QWidget) -> None:
        owner = self.parentWidget()
        while owner is not None:
            attach_shortcuts = getattr(owner, "attach_detached_shortcuts", None)
            if callable(attach_shortcuts):
                attach_shortcuts(dialog)
                return
            owner = owner.parentWidget()

    def _move_detached_header_to_dialog(
        self,
        dialog: QtWidgets.QWidget,
        dialog_layout: QtWidgets.QVBoxLayout,
    ) -> None:
        widget = self._detached_header_widget
        if widget is None:
            return
        parent = widget.parentWidget()
        origin_layout = parent.layout() if parent is not None else None
        if not isinstance(origin_layout, QtWidgets.QBoxLayout):
            return
        index = origin_layout.indexOf(widget)
        if index < 0:
            return
        item = origin_layout.itemAt(index)
        alignment = item.alignment() if item is not None else QtCore.Qt.Alignment()
        stretch = int(origin_layout.stretch(index))
        self._detached_header_origin = (origin_layout, parent, index, stretch, alignment)
        origin_layout.removeWidget(widget)
        widget.setParent(dialog)
        dialog_layout.addWidget(widget)
        widget.show()

    def _restore_detached_header(self, dialog_layout: QtWidgets.QLayout | None) -> None:
        widget = self._detached_header_widget
        origin = self._detached_header_origin
        self._detached_header_origin = None
        if widget is None or origin is None:
            return
        if dialog_layout is not None:
            dialog_layout.removeWidget(widget)
        origin_layout, parent, index, stretch, alignment = origin
        widget.setParent(parent)
        origin_layout.insertWidget(index, widget, stretch, alignment)
        widget.show()

    def detach_and_maximize(self) -> None:
        if self._content_widget is None or self.is_detached():
            return
        dialog = _DetachedPanelDialog(self)
        dialog.setWindowTitle(self._window_title())
        dialog.setAttribute(QtCore.Qt.WA_DeleteOnClose, False)
        dialog.setMinimumSize(640, 480)
        layout = QtWidgets.QVBoxLayout(dialog)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        self._move_detached_header_to_dialog(dialog, layout)
        self._content_layout.removeWidget(self._content_widget)
        self._content_widget.setParent(dialog)
        layout.addWidget(self._content_widget)
        self._detached_dialog = dialog
        self._attach_owner_shortcuts(dialog)
        self._stack.setCurrentWidget(self._placeholder)
        self._toggle_button.setText("↩")
        self._toggle_button.setToolTip("Plot minimieren")
        self.hide()
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()
        dialog.showMaximized()
        self.detachedChanged.emit(True)

    def restore(self) -> None:
        self._restore_from_detached_window(close_window=True)

    def _restore_from_detached_window(self, *, close_window: bool) -> None:
        if self._restoring:
            return
        dialog = self._detached_dialog
        if dialog is None or self._content_widget is None:
            return
        self._restoring = True
        try:
            layout = dialog.layout()
            if layout is not None:
                layout.removeWidget(self._content_widget)
            self._restore_detached_header(layout)
            self._content_widget.setParent(self._content_host)
            self._content_layout.addWidget(self._content_widget)
            self._stack.setCurrentWidget(self._content_host)
            self._toggle_button.setText("⤢")
            self._toggle_button.setToolTip("Maximize plot")
            self._detached_dialog = None
            self.show()
            if close_window:
                dialog.close()
        finally:
            self._restoring = False
        self.detachedChanged.emit(False)

    def _window_title(self) -> str:
        if self._panel_title:
            return self._panel_title
        if self._content_widget is not None:
            try:
                title = self._content_widget.windowTitle()
                if title:
                    return str(title)
            except Exception:
                pass
        return "Plot"

    def closeEvent(self, event) -> None:  # noqa: N802
        if self._detached_dialog is not None:
            try:
                self._detached_dialog.close()
            except Exception:
                pass
        super().closeEvent(event)
