# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Media page for the native Qt UI."""

from __future__ import annotations

import os

from PySide6 import QtCore, QtGui, QtWidgets

try:
    from PySide6 import QtMultimedia, QtMultimediaWidgets

    HAVE_QT_MULTIMEDIA = True
except Exception:  # pragma: no cover - optional runtime dependency
    QtMultimedia = None
    QtMultimediaWidgets = None
    HAVE_QT_MULTIMEDIA = False

from labeling_tool.ui.constants import MEDIA_PREVIEW_STYLE, PAGE_TITLE_STYLE


MEDIA_EXTENSIONS = {
    "image": [".jpg", ".jpeg", ".png", ".bmp"],
    "video": [".mp4", ".avi", ".mov", ".mkv"],
    "audio": [".wav", ".mp3", ".m4a"],
}


def find_media_files(file_path: str) -> dict[str, list[str]]:
    base_path = os.path.splitext(file_path)[0]
    directory = os.path.dirname(file_path)
    basename = os.path.basename(base_path)
    found_media = {"image": [], "video": [], "audio": []}

    for category, extensions in MEDIA_EXTENSIONS.items():
        for extension in extensions:
            candidate = base_path + extension
            if os.path.exists(candidate):
                found_media[category].append(candidate)

    media_dir = os.path.join(directory, "media")
    if os.path.exists(media_dir):
        for filename in os.listdir(media_dir):
            if not filename.startswith(basename):
                continue
            full_path = os.path.join(media_dir, filename)
            _, extension = os.path.splitext(filename)
            for category, extensions in MEDIA_EXTENSIONS.items():
                if extension.lower() in extensions:
                    found_media[category].append(full_path)

    for category in found_media:
        found_media[category] = sorted(set(found_media[category]))
    return found_media


class MediaPage(QtWidgets.QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.file_path: str | None = None
        self._current_pixmap: QtGui.QPixmap | None = None
        self._current_preview_path: str | None = None
        self._current_tree_selection_path: str | None = None
        self._media_player = None
        self._audio_output = None
        self._slider_is_syncing = False
        self._build_ui()
        self._setup_media_preview()

    def _build_ui(self) -> None:
        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(8)

        self.title_label = QtWidgets.QLabel("Media")
        self.title_label.setStyleSheet(PAGE_TITLE_STYLE)
        root.addWidget(self.title_label)

        splitter = QtWidgets.QSplitter(QtCore.Qt.Horizontal)

        left_widget = QtWidgets.QWidget()
        left_layout = QtWidgets.QVBoxLayout(left_widget)
        left_layout.setContentsMargins(0, 0, 0, 0)

        self.media_tree = QtWidgets.QTreeWidget()
        self.media_tree.setHeaderLabels(["Type", "File"])
        self.media_tree.itemSelectionChanged.connect(self._on_selection_changed)
        self.media_tree.itemDoubleClicked.connect(self._open_selected_item)
        left_layout.addWidget(self.media_tree, stretch=1)

        self.open_button = QtWidgets.QPushButton("Open Selected File")
        self.open_button.clicked.connect(self._open_selected_item)
        self.open_button.setEnabled(False)
        left_layout.addWidget(self.open_button)

        splitter.addWidget(left_widget)

        right_widget = QtWidgets.QWidget()
        right_layout = QtWidgets.QVBoxLayout(right_widget)
        right_layout.setContentsMargins(0, 0, 0, 0)

        self.preview_stack = QtWidgets.QStackedWidget()

        self.preview_label = QtWidgets.QLabel("No preview available.")
        self.preview_label.setAlignment(QtCore.Qt.AlignCenter)
        self.preview_label.setMinimumSize(420, 320)
        self.preview_label.setStyleSheet(MEDIA_PREVIEW_STYLE)
        self.preview_stack.addWidget(self.preview_label)

        self.media_preview_widget = QtWidgets.QWidget()
        self.media_preview_widget.setStyleSheet(MEDIA_PREVIEW_STYLE)
        media_layout = QtWidgets.QVBoxLayout(self.media_preview_widget)
        media_layout.setContentsMargins(10, 10, 10, 10)
        media_layout.setSpacing(8)

        self.media_status_label = QtWidgets.QLabel("No multimedia preview available.")
        self.media_status_label.setAlignment(QtCore.Qt.AlignCenter)
        self.media_status_label.setWordWrap(True)
        media_layout.addWidget(self.media_status_label)

        self.audio_hint_label = QtWidgets.QLabel("Audio Preview")
        self.audio_hint_label.setAlignment(QtCore.Qt.AlignCenter)
        self.audio_hint_label.hide()
        media_layout.addWidget(self.audio_hint_label)

        if HAVE_QT_MULTIMEDIA:
            self.video_widget = QtMultimediaWidgets.QVideoWidget()
            self.video_widget.setMinimumSize(420, 260)
            self.video_widget.setStyleSheet("background:#111; border:1px solid #ddd;")
        else:
            self.video_widget = QtWidgets.QLabel(
                "QtMultimedia is not available.\nPlease open video/audio externally."
            )
            self.video_widget.setAlignment(QtCore.Qt.AlignCenter)
            self.video_widget.setMinimumSize(420, 260)
            self.video_widget.setStyleSheet("background:#f5f5f5; border:1px solid #ddd;")
        media_layout.addWidget(self.video_widget, stretch=1)

        controls = QtWidgets.QHBoxLayout()
        controls.setSpacing(8)
        self.play_button = QtWidgets.QPushButton("Play")
        self.play_button.setEnabled(False)
        self.play_button.clicked.connect(self._toggle_playback)
        controls.addWidget(self.play_button)

        self.position_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.position_slider.setRange(0, 0)
        self.position_slider.setEnabled(False)
        self.position_slider.sliderMoved.connect(self._seek_media)
        controls.addWidget(self.position_slider, stretch=1)

        self.time_label = QtWidgets.QLabel("00:00 / --:--")
        controls.addWidget(self.time_label)
        media_layout.addLayout(controls)

        self.preview_stack.addWidget(self.media_preview_widget)
        right_layout.addWidget(self.preview_stack, stretch=1)

        self.info_edit = QtWidgets.QPlainTextEdit()
        self.info_edit.setReadOnly(True)
        right_layout.addWidget(self.info_edit, stretch=1)

        splitter.addWidget(right_widget)
        splitter.setSizes([420, 760])
        root.addWidget(splitter, stretch=1)

    def set_file_path(self, file_path: str | None) -> None:
        previous_selection = None
        if file_path and self.file_path and os.path.abspath(file_path) == os.path.abspath(self.file_path):
            previous_selection = self._current_media_path_from_tree() or self._current_tree_selection_path

        self.file_path = file_path
        if not file_path:
            self.title_label.setText("Media")
            self.media_tree.clear()
            self._clear_preview("No file loaded.")
            self.info_edit.setPlainText("")
            self.open_button.setEnabled(False)
            self._current_tree_selection_path = None
            return

        self.title_label.setText(f"Media for: {os.path.basename(file_path)}")
        media = find_media_files(file_path)
        self._populate_media_tree(media, selected_path=previous_selection)

    def refresh(self) -> None:
        self.set_file_path(self.file_path)

    def _populate_media_tree(self, media: dict[str, list[str]], selected_path: str | None = None) -> None:
        self.media_tree.clear()
        self._current_tree_selection_path = None
        self.open_button.setEnabled(False)

        if not any(media.values()):
            self._clear_preview("No associated media found.")
            self.info_edit.setPlainText(
                "No associated media found.\n(Expected: same filename or media/ subfolder)"
            )
            return

        type_labels = {"video": "Video", "audio": "Audio", "image": "Image"}
        selected_item: QtWidgets.QTreeWidgetItem | None = None
        for category in ("video", "audio", "image"):
            files = media.get(category, [])
            if not files:
                continue
            root_item = QtWidgets.QTreeWidgetItem([type_labels[category], ""])
            root_item.setFlags(root_item.flags() & ~QtCore.Qt.ItemIsSelectable)
            self.media_tree.addTopLevelItem(root_item)
            for path in files:
                child = QtWidgets.QTreeWidgetItem(["", os.path.basename(path)])
                child.setData(0, QtCore.Qt.UserRole, path)
                child.setData(0, QtCore.Qt.UserRole + 1, category)
                root_item.addChild(child)
                if selected_path and os.path.abspath(path) == os.path.abspath(selected_path):
                    selected_item = child
            root_item.setExpanded(True)

        if selected_item is not None:
            self.media_tree.setCurrentItem(selected_item)
        else:
            self._clear_preview("Select a media item to load a preview.")
            self.info_edit.setPlainText(
                "Media found.\nSelect an item to load the preview."
            )

    def _setup_media_preview(self) -> None:
        if not HAVE_QT_MULTIMEDIA:
            self.media_status_label.setText(
                "QtMultimedia is not available.\nPlease open video/audio externally."
            )
            return

        self._audio_output = QtMultimedia.QAudioOutput(self)
        self._media_player = QtMultimedia.QMediaPlayer(self)
        self._audio_output.setVolume(1.0)
        self._media_player.setAudioOutput(self._audio_output)
        self._media_player.setVideoOutput(self.video_widget)
        self._media_player.durationChanged.connect(self._on_duration_changed)
        self._media_player.positionChanged.connect(self._on_position_changed)
        self._media_player.playbackStateChanged.connect(self._on_playback_state_changed)
        self._media_player.errorOccurred.connect(self._on_media_error)

    def _current_media_path_from_tree(self) -> str | None:
        current = self.media_tree.currentItem()
        if current is None:
            return None
        return current.data(0, QtCore.Qt.UserRole)

    def _on_selection_changed(self) -> None:
        path = self._current_media_path_from_tree()
        self._current_tree_selection_path = path
        self.open_button.setEnabled(bool(path))
        self._update_preview(path)

    def _open_selected_item(self, item=None, _column: int = 0) -> None:
        current = item if isinstance(item, QtWidgets.QTreeWidgetItem) else self.media_tree.currentItem()
        if current is None:
            return
        path = current.data(0, QtCore.Qt.UserRole)
        if not path:
            return
        QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(path))
        self._update_preview(path)

    def _update_preview(self, path: str | None) -> None:
        if not path:
            self._clear_preview("No preview available.")
            self.info_edit.clear()
            return

        ext = os.path.splitext(path)[1].lower()
        kind = self._media_kind_for_path(path)
        preview_mode = "Open Externally"
        if kind == "image":
            preview_mode = "Interne Imagevorschau"
        elif kind in {"video", "audio"} and HAVE_QT_MULTIMEDIA:
            preview_mode = "Internal Multimedia Preview + External Open"
        self.info_edit.setPlainText(
            "\n".join(
                [
                    f"File: {os.path.basename(path)}",
                    f"Path: {path}",
                    f"Size: {os.path.getsize(path)} Bytes" if os.path.exists(path) else "Size: -",
                    f"Type: {ext}",
                    f"Preview: {preview_mode}",
                ]
            )
        )

        if self._current_preview_path and os.path.abspath(path) == os.path.abspath(self._current_preview_path):
            if kind == "image" and self._current_pixmap is not None:
                return
            if kind in {"video", "audio"}:
                return

        if ext in MEDIA_EXTENSIONS["image"]:
            pixmap = QtGui.QPixmap(path)
            if pixmap.isNull():
                self._clear_preview("Image could not be loaded.")
                return
            self._stop_media_preview(reset_source=True)
            self._current_preview_path = path
            self._current_pixmap = pixmap
            self._apply_scaled_pixmap()
            return

        if kind in {"video", "audio"}:
            self._show_media_preview(path, kind)
            return

        self._clear_preview("No preview available.")

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._apply_scaled_pixmap()

    def _apply_scaled_pixmap(self) -> None:
        if self._current_pixmap is None:
            return
        scaled = self._current_pixmap.scaled(
            self.preview_label.size(),
            QtCore.Qt.KeepAspectRatio,
            QtCore.Qt.SmoothTransformation,
        )
        self.preview_stack.setCurrentWidget(self.preview_label)
        self.preview_label.setPixmap(scaled)

    def _clear_preview(self, text: str) -> None:
        self._stop_media_preview(reset_source=True)
        self._current_preview_path = None
        self._current_pixmap = None
        self.preview_stack.setCurrentWidget(self.preview_label)
        self.preview_label.setPixmap(QtGui.QPixmap())
        self.preview_label.setText(text)
        self.media_status_label.setText(text)
        self.audio_hint_label.hide()
        self.video_widget.show()
        self.play_button.setEnabled(False)
        self.play_button.setText("Play")
        self.position_slider.setEnabled(False)
        self.position_slider.setRange(0, 0)
        self.position_slider.setValue(0)
        self.time_label.setText("00:00 / --:--")

    def _media_kind_for_path(self, path: str) -> str | None:
        ext = os.path.splitext(path)[1].lower()
        for kind, extensions in MEDIA_EXTENSIONS.items():
            if ext in extensions:
                return kind
        return None

    def _show_media_preview(self, path: str, kind: str) -> None:
        self._current_pixmap = None
        self._current_preview_path = path

        if not HAVE_QT_MULTIMEDIA or self._media_player is None:
            if kind == "video":
                self._clear_preview("Video found.\nOpen externally via double-click or button.")
            else:
                self._clear_preview("Audio found.\nOpen externally via double-click or button.")
            return

        self.preview_stack.setCurrentWidget(self.media_preview_widget)
        self.audio_hint_label.setVisible(kind == "audio")
        self.video_widget.setVisible(kind == "video")
        self.media_status_label.setText(
            "Video preview loaded. Start with Play."
            if kind == "video"
            else "Audio preview loaded. Start with Play."
        )
        self.play_button.setEnabled(True)
        self.position_slider.setEnabled(True)
        self.play_button.setText("Play")
        self.position_slider.setRange(0, 0)
        self.position_slider.setValue(0)
        self.time_label.setText("00:00 / --:--")

        self._stop_media_preview(reset_source=False)
        self._media_player.setSource(QtCore.QUrl.fromLocalFile(path))
        self._media_player.pause()

    def _stop_media_preview(self, *, reset_source: bool) -> None:
        if self._media_player is None:
            return
        self._media_player.stop()
        if reset_source:
            self._media_player.setSource(QtCore.QUrl())

    def _toggle_playback(self) -> None:
        if self._media_player is None:
            return
        if self._media_player.playbackState() == QtMultimedia.QMediaPlayer.PlayingState:
            self._media_player.pause()
        else:
            self._media_player.play()

    def _seek_media(self, value: int) -> None:
        if self._media_player is None:
            return
        self._media_player.setPosition(int(value))

    def _on_duration_changed(self, duration_ms: int) -> None:
        self.position_slider.setRange(0, max(0, int(duration_ms)))
        self._update_time_label(self._media_player.position() if self._media_player else 0, duration_ms)

    def _on_position_changed(self, position_ms: int) -> None:
        if self._slider_is_syncing:
            return
        self._slider_is_syncing = True
        self.position_slider.setValue(int(position_ms))
        self._slider_is_syncing = False
        duration_ms = self._media_player.duration() if self._media_player is not None else 0
        self._update_time_label(position_ms, duration_ms)

    def _on_playback_state_changed(self, state) -> None:
        if not HAVE_QT_MULTIMEDIA:
            return
        is_playing = state == QtMultimedia.QMediaPlayer.PlayingState
        self.play_button.setText("Pause" if is_playing else "Play")

    def _on_media_error(self, _error, error_text: str) -> None:
        if not error_text:
            error_text = "Multimedia preview could not be loaded."
        self.media_status_label.setText(
            f"{error_text}\nOpen externally via double-click or button."
        )
        self.play_button.setEnabled(False)
        self.position_slider.setEnabled(False)

    def _update_time_label(self, position_ms: int, duration_ms: int) -> None:
        self.time_label.setText(
            f"{self._format_time(position_ms)} / {self._format_time(duration_ms) if duration_ms > 0 else '--:--'}"
        )

    @staticmethod
    def _format_time(milliseconds: int) -> str:
        total_seconds = max(0, int(milliseconds // 1000))
        minutes, seconds = divmod(total_seconds, 60)
        hours, minutes = divmod(minutes, 60)
        if hours > 0:
            return f"{hours:02d}:{minutes:02d}:{seconds:02d}"
        return f"{minutes:02d}:{seconds:02d}"
