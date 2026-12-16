# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Orbit widget based on PyQtGraph."""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtOpenGL, QtWidgets

from labeling_tool.core.data_utils import get_revolution_ranges_from_bisection
from labeling_tool.core.metric_engine import (
    _center_orbit_components,
    _fourier_smooth_trajectory,
)
from labeling_tool.runtime_config import (
    get_plot_legend_selections,
    is_plot_legend_selection_persistence_enabled,
    set_plot_legend_selection,
    set_plot_legend_selections,
)
from labeling_tool.services.signal_processing_service import (
    apply_signal_processing,
    apply_signal_processing_to_domain,
    prepare_legacy_orbit_signal,
)
from labeling_tool.ui.constants import (
    ORBIT_3D_LINE_WIDTH,
    ORBIT_AVG_LINE_COLOR,
    ORBIT_AVG_LINE_WIDTH,
    ORBIT_CENTER_MARKER_COLOR,
    ORBIT_CENTER_MARKER_LEGEND_COLOR,
    ORBIT_CENTER_MARKER_LEGEND_TEXT,
    ORBIT_CENTER_MARKER_SIZE,
    ORBIT_CENTER_MARKER_WIDTH,
    ORBIT_END_MARKER_LEGEND_COLOR,
    ORBIT_END_MARKER_LEGEND_TEXT,
    ORBIT_END_MARKER_PEN_COLOR,
    ORBIT_END_MARKER_PEN_WIDTH,
    ORBIT_END_MARKER_SIZE,
    ORBIT_FAST_BIG_SELECTION_REVS,
    ORBIT_FAST_BIG_SELECTION_SAMPLES,
    ORBIT_FAST_MAX_POINTS_PER_REV,
    ORBIT_FAST_MAX_RENDER_REVS,
    ORBIT_RAW_LINE_COLOR,
    ORBIT_RAW_LINE_WIDTH,
    ORBIT_REVOLUTION_COLORS,
    ORBIT_REVOLUTION_LINE_WIDTH,
    ORBIT_SELECTION_END_MARKER_COLOR,
    ORBIT_SELECTION_END_MARKER_LEGEND_COLOR,
    ORBIT_SELECTION_END_MARKER_LEGEND_TEXT,
    ORBIT_SELECTION_MARKER_PEN_COLOR,
    ORBIT_SELECTION_MARKER_PEN_WIDTH,
    ORBIT_SELECTION_MARKER_SIZE,
    ORBIT_SELECTION_START_MARKER_COLOR,
    ORBIT_SELECTION_START_MARKER_LEGEND_COLOR,
    ORBIT_SELECTION_START_MARKER_LEGEND_TEXT,
    ORBIT_SMOOTH_LINE_COLOR,
    ORBIT_SMOOTH_LINE_WIDTH,
    ORBIT_START_MARKER_PEN_COLOR,
    ORBIT_START_MARKER_PEN_WIDTH,
    ORBIT_START_MARKER_SIZE,
    ORBIT_START_TRIANGLE_LEGEND_COLOR,
    ORBIT_START_TRIANGLE_LEGEND_TEXT,
    ORBIT_SYNC_MARKER_COLOR,
    ORBIT_SYNC_MARKER_PEN_COLOR,
    ORBIT_SYNC_MARKER_PEN_WIDTH,
    ORBIT_SYNC_MARKER_SIZE,
    OVERLAY_LEGEND_HEADER_SPACING,
    OVERLAY_LEGEND_LAYOUT_MARGINS,
    OVERLAY_LEGEND_LAYOUT_SPACING,
    OVERLAY_LEGEND_PANEL_BACKGROUND_RGBA,
    OVERLAY_LEGEND_PANEL_BORDER_RADIUS_PX,
    OVERLAY_LEGEND_PANEL_BORDER_RGBA,
    OVERLAY_LEGEND_ROW_SPACING,
    OVERLAY_LEGEND_SWATCH_BORDER_RGBA,
    OVERLAY_LEGEND_TEXT_COLOR,
    PLACEHOLDER_TEXT_COLOR,
    PLOT_GRID_ALPHA,
)
from labeling_tool.ui.debug import qt_debug
from labeling_tool.ui.plot_title_utils import (
    append_title_details,
)
from labeling_tool.ui.widgets.plot_utils import downsample_uniform
from labeling_tool.ui.widgets.tracking_plot_widget import TrackingPlotWidget


def _clamp_render_revolution_ranges(
    ranges,
    *,
    signal_length: int,
    min_segment_len: int,
) -> list[tuple[int, int]]:
    clamped: list[tuple[int, int]] = []
    n_samples = int(max(0, signal_length))
    for seg_start, seg_end in ranges or []:
        start = max(0, min(int(seg_start), n_samples))
        end = max(start, min(int(seg_end), n_samples))
        if end - start > int(min_segment_len):
            clamped.append((start, end))
    return clamped


def _orbit_revolution_ranges_for_render(
    bisection,
    *,
    signal_length: int,
    min_segment_len: int,
    resolved_rev_ranges=None,
) -> list[tuple[int, int]]:
    local_ranges = get_revolution_ranges_from_bisection(
        bisection,
        signal_length=int(signal_length),
        min_length=int(min_segment_len) + 1,
        include_terminal=False,
    )
    local_ranges = _clamp_render_revolution_ranges(
        local_ranges,
        signal_length=int(signal_length),
        min_segment_len=int(min_segment_len),
    )
    resolved_ranges = _clamp_render_revolution_ranges(
        resolved_rev_ranges or [],
        signal_length=int(signal_length),
        min_segment_len=int(min_segment_len),
    )
    if resolved_ranges and len(resolved_ranges) > len(local_ranges):
        return resolved_ranges
    return local_ranges or resolved_ranges


def _should_apply_periodic_regression(enabled: bool, bisection) -> bool:
    return bool(enabled) and int(np.count_nonzero(np.asarray(bisection, dtype=int).ravel())) >= 2


def _average_orbit_trajectory(
    rev_x_list: list[np.ndarray],
    rev_y_list: list[np.ndarray],
    rev_z_list: list[np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    if len(rev_x_list) < 2 or len(rev_y_list) < 2:
        return None
    target_len = int(np.median([len(rev) for rev in rev_x_list]))
    if target_len <= 5:
        return None
    target_phase = np.linspace(0, 1, target_len)

    def _interp_stack(revolutions: list[np.ndarray]) -> np.ndarray:
        return np.array([
            np.interp(target_phase, np.linspace(0, 1, len(rev)), rev)
            for rev in revolutions
        ])

    avg_x = np.mean(_interp_stack(rev_x_list), axis=0)
    avg_y = np.mean(_interp_stack(rev_y_list), axis=0)
    if rev_z_list is None:
        return avg_x, avg_y
    if len(rev_z_list) < 2:
        return None
    avg_z = np.mean(_interp_stack(rev_z_list), axis=0)
    return avg_x, avg_y, avg_z


try:
    import pyqtgraph.opengl as gl
    from pyqtgraph.opengl.GLViewWidget import GLViewMixin

    GL_AVAILABLE = True
    GL_IMPORT_ERROR = None
except Exception as exc:
    gl = None
    GLViewMixin = None
    GL_AVAILABLE = False
    GL_IMPORT_ERROR = f"{type(exc).__name__}: {exc}"


if GL_AVAILABLE:
    class _OrbitGLWindow(GLViewMixin, QtOpenGL.QOpenGLWindow):
        def __init__(self):
            super().__init__()
else:
    class _OrbitGLWindow(QtOpenGL.QOpenGLWindow):
        def __init__(self):
            super().__init__()


class _Orbit3DLegendWidget(QtWidgets.QFrame):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("orbit3dLegendPanel")
        self.setStyleSheet(
            f"""
            QFrame#orbit3dLegendPanel {{
                background: rgba({OVERLAY_LEGEND_PANEL_BACKGROUND_RGBA[0]}, {OVERLAY_LEGEND_PANEL_BACKGROUND_RGBA[1]}, {OVERLAY_LEGEND_PANEL_BACKGROUND_RGBA[2]}, {OVERLAY_LEGEND_PANEL_BACKGROUND_RGBA[3]});
                border: 1px solid rgba({OVERLAY_LEGEND_PANEL_BORDER_RGBA[0]}, {OVERLAY_LEGEND_PANEL_BORDER_RGBA[1]}, {OVERLAY_LEGEND_PANEL_BORDER_RGBA[2]}, {OVERLAY_LEGEND_PANEL_BORDER_RGBA[3]});
                border-radius: {OVERLAY_LEGEND_PANEL_BORDER_RADIUS_PX}px;
            }}
            """
        )
        self.setSizePolicy(QtWidgets.QSizePolicy.Fixed, QtWidgets.QSizePolicy.MinimumExpanding)

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(*OVERLAY_LEGEND_LAYOUT_MARGINS)
        layout.setSpacing(OVERLAY_LEGEND_LAYOUT_SPACING)

        header = QtWidgets.QWidget(self)
        header_layout = QtWidgets.QHBoxLayout(header)
        header_layout.setContentsMargins(0, 0, 0, 0)
        header_layout.setSpacing(OVERLAY_LEGEND_HEADER_SPACING)
        title = QtWidgets.QLabel("Legend", header)
        title.setStyleSheet(f"color: {OVERLAY_LEGEND_TEXT_COLOR}; background: transparent; font-weight: 600;")
        header_layout.addWidget(title)
        header_layout.addStretch(1)
        layout.addWidget(header)

        self._info_label = QtWidgets.QLabel(self)
        self._info_label.setWordWrap(True)
        self._info_label.setStyleSheet(f"color: {OVERLAY_LEGEND_TEXT_COLOR}; background: transparent;")
        self._info_label.hide()
        layout.addWidget(self._info_label)

        self._entries_widget = QtWidgets.QWidget(self)
        self._entries_layout = QtWidgets.QVBoxLayout(self._entries_widget)
        self._entries_layout.setContentsMargins(0, 0, 0, 0)
        self._entries_layout.setSpacing(OVERLAY_LEGEND_ROW_SPACING)
        layout.addWidget(self._entries_widget)
        layout.addStretch(1)
        self._entries: list[dict] = []
        self._info_text: str | None = None
        self._checked_state: dict[str, bool] = {}
        self._config_key: str | None = None
        self.hide()

    def _clear_entries(self) -> None:
        while self._entries_layout.count():
            item = self._entries_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()

    def set_entries(self, entries: list[dict], *, info_text: str | None = None) -> None:
        persisted_state = (
            get_plot_legend_selections(self._config_key)
            if self._config_key and is_plot_legend_selection_persistence_enabled()
            else {}
        )
        normalized_entries: list[dict] = []
        for entry in entries:
            current = dict(entry)
            state_key = str(current.get("state_key") or current.get("label", "") or "")
            default_checked = bool(current.get("_default_checked", current.get("checked", True)))
            current["_state_key"] = state_key
            current["_default_checked"] = default_checked
            current["checked"] = self._resolved_entry_state(
                state_key,
                default_checked,
                persisted_state,
            )
            normalized_entries.append(current)
        self._entries = normalized_entries
        self._info_text = info_text
        self._clear_entries()
        normalized_info = str(info_text).strip() if info_text else ""
        if normalized_info:
            self._info_label.setText(normalized_info)
            self._info_label.show()
        else:
            self._info_label.clear()
            self._info_label.hide()

        for entry in self._entries:
            row = QtWidgets.QWidget(self._entries_widget)
            row_layout = QtWidgets.QHBoxLayout(row)
            row_layout.setContentsMargins(0, 0, 0, 0)
            row_layout.setSpacing(OVERLAY_LEGEND_LAYOUT_SPACING)

            swatch = QtWidgets.QLabel(str(entry.get("swatch_text", "") or ""), row)
            swatch.setAlignment(QtCore.Qt.AlignCenter)
            swatch.setFixedSize(18, 18)
            swatch_color = pg.mkColor(entry.get("color", "#555555"))
            swatch.setStyleSheet(
                "border: 1px solid rgba({r}, {g}, {b}, {a});"
                "border-radius: 4px;"
                "background: rgba({br}, {bg}, {bb}, 24);"
                "color: {text};"
                "font-weight: 600;".format(
                    r=OVERLAY_LEGEND_SWATCH_BORDER_RGBA[0],
                    g=OVERLAY_LEGEND_SWATCH_BORDER_RGBA[1],
                    b=OVERLAY_LEGEND_SWATCH_BORDER_RGBA[2],
                    a=OVERLAY_LEGEND_SWATCH_BORDER_RGBA[3],
                    br=swatch_color.red(),
                    bg=swatch_color.green(),
                    bb=swatch_color.blue(),
                    text=swatch_color.name(),
                )
            )
            row_layout.addWidget(swatch)

            callback = entry.get("callback")
            if callable(callback):
                toggle = QtWidgets.QCheckBox(str(entry.get("label", "")), row)
                toggle.setChecked(bool(entry.get("checked", True)))
                toggle.setStyleSheet(f"color: {OVERLAY_LEGEND_TEXT_COLOR}; background: transparent;")
                toggle.toggled.connect(
                    lambda visible, current=entry: self._handle_entry_toggled(current, visible)
                )
                row_layout.addWidget(toggle, 1)
                self._handle_entry_toggled(entry, toggle.isChecked(), persist=False)
            else:
                label = QtWidgets.QLabel(str(entry.get("label", "")), row)
                label.setWordWrap(True)
                label.setStyleSheet(f"color: {OVERLAY_LEGEND_TEXT_COLOR}; background: transparent;")
                row_layout.addWidget(label, 1)

            self._entries_layout.addWidget(row)

        self.setVisible(bool(self._entries) or bool(normalized_info))

    def set_config_key(self, key: str | None) -> None:
        normalized = str(key or "").strip()
        self._config_key = normalized or None

    def reset_state(self) -> None:
        self._checked_state.clear()

    def restore_defaults(self) -> None:
        entries = list(self._entries)
        info_text = self._info_text
        self._checked_state.clear()
        if entries:
            self.set_entries(entries, info_text=info_text)

    def persist_state(self) -> None:
        if not self._config_key or not is_plot_legend_selection_persistence_enabled():
            return
        set_plot_legend_selections(self._config_key, self._checked_state)

    def _resolved_entry_state(
        self,
        state_key: str,
        default: bool,
        persisted_state: dict[str, bool],
    ) -> bool:
        if not state_key:
            return bool(default)
        if state_key in self._checked_state:
            return bool(self._checked_state[state_key])
        return bool(persisted_state.get(state_key, default))

    def _handle_entry_toggled(
        self,
        entry: dict,
        visible: bool,
        *,
        persist: bool = True,
    ) -> None:
        state_key = str(entry.get("_state_key", "") or "")
        if state_key:
            self._checked_state[state_key] = bool(visible)
            if (
                persist
                and self._config_key
                and is_plot_legend_selection_persistence_enabled()
            ):
                set_plot_legend_selection(self._config_key, state_key, visible)
        callback = entry.get("callback")
        if callable(callback):
            callback(bool(visible))


class _Orbit3DWidget(QtWidgets.QWidget):
    customContextMenuRequested = QtCore.Signal(QtCore.QPoint)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._view = _OrbitGLWindow()

        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        self._container = QtWidgets.QWidget.createWindowContainer(self._view, self)
        self._container.setMinimumWidth(0)
        self._container.setMinimumHeight(0)
        self._container.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)
        self._container.setFocusPolicy(QtCore.Qt.StrongFocus)
        self._container.setContextMenuPolicy(QtCore.Qt.CustomContextMenu)
        self._container.customContextMenuRequested.connect(self.customContextMenuRequested.emit)
        layout.addWidget(self._container, 1)

        self._legend_widget = _Orbit3DLegendWidget(self)
        layout.addWidget(self._legend_widget)

    @property
    def opts(self):
        return self._view.opts

    def mapToGlobal(self, pos: QtCore.QPoint):  # noqa: N802
        return self._container.mapToGlobal(pos)

    def set_legend_entries(self, entries: list[dict], *, info_text: str | None = None) -> None:
        self._legend_widget.set_entries(entries, info_text=info_text)

    def set_legend_config_key(self, key: str | None) -> None:
        self._legend_widget.set_config_key(key)

    def reset_legend_state(self) -> None:
        self._legend_widget.reset_state()

    def restore_legend_defaults(self) -> None:
        self._legend_widget.restore_defaults()

    def persist_legend_state(self) -> None:
        self._legend_widget.persist_state()

    def addItem(self, item) -> None:  # noqa: N802
        self._view.addItem(item)

    def removeItem(self, item) -> None:  # noqa: N802
        self._view.removeItem(item)

    def setBackgroundColor(self, *args, **kwargs) -> None:  # noqa: N802
        self._view.setBackgroundColor(*args, **kwargs)

    def setCameraPosition(self, *args, **kwargs) -> None:  # noqa: N802
        self._view.setCameraPosition(*args, **kwargs)

    def update(self) -> None:  # noqa: N802
        self._view.update()
        self._container.update()
        super().update()

    def isValid(self) -> bool:  # noqa: N802
        try:
            return bool(self._view.isValid())
        except Exception:
            return False

    def makeCurrent(self) -> None:  # noqa: N802
        self._view.makeCurrent()

    def doneCurrent(self) -> None:  # noqa: N802
        self._view.doneCurrent()


class OrbitWidget(QtWidgets.QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.dimension_mode = "2d"
        self.correction_mode = "centerofmass"
        self.quality_mode = "fast"
        self._maximizable_panel = None
        self._last_document_id: int | None = None
        self._last_render_mode: str | None = None
        self._last_3d_fit_state: dict[str, float | tuple[float, float, float]] | None = None
        self._view_content_state = "empty"
        self._deferred_preserved_2d_view: tuple[tuple[float, float], tuple[float, float]] | None = None
        self._deferred_preserved_3d_camera: dict[str, float | tuple[float, float, float]] | None = None
        self._orbit_items_2d: dict[str, list] = {}
        self._orbit_items_3d: dict[str, list] = {}
        self._sync_marker_data: dict[str, object] | None = None
        self._sync_marker_time_s: float | None = None
        self._sync_marker_2d = None
        self._sync_marker_3d = None
        self._context_menu_builders: list[object] = []
        # Optional custom signal-processing spec. Default None -> apply_signal_processing
        # uses the standard pipeline. The Signal Pipeline explorer sets this so the
        # orbit reflects the user's edited pipeline.
        self._processing_spec = None
        self._processing_domain: str | None = None
        # Per-revolution drift correction (periodic regression). On by default to
        # match historical behaviour; the explorer can toggle it via a pipeline node.
        self._periodic_regression_enabled = True
        self._legend_config_key = "orbit_plot"

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.setMinimumWidth(0)
        self.setMinimumHeight(0)
        self.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)

        self.stack = QtWidgets.QStackedWidget()
        layout.addWidget(self.stack)
        qt_debug(
            "orbit-ui",
            (
                f"OrbitWidget init(gl_available={GL_AVAILABLE}, "
                f"gl_import_error={GL_IMPORT_ERROR}, platform={QtWidgets.QApplication.platformName() if QtWidgets.QApplication.instance() else 'n/a'})"
            ),
            throttle_key="orbit-widget-init",
            min_interval_s=0.0,
        )

        self.plot_2d = TrackingPlotWidget()
        self._configure_2d_plot()
        self.stack.addWidget(self.plot_2d)

        if GL_AVAILABLE:
            self.plot_3d = _Orbit3DWidget()
            self._configure_3d_plot()
            self.stack.addWidget(self.plot_3d)
        else:
            self.plot_3d = QtWidgets.QLabel("3D Orbit: PyOpenGL missing")
            self.plot_3d.setAlignment(QtCore.Qt.AlignCenter)
            self.stack.addWidget(self.plot_3d)

    def is_3d_available(self) -> bool:
        return GL_AVAILABLE

    def _configure_2d_plot(self) -> None:
        self.plot_2d.setObjectName("orbit_plot")
        self.plot_2d.set_legend_config_key(self._legend_config_key)
        self.plot_2d.setLabel("bottom", "X", units="m")
        self.plot_2d.setLabel("left", "Y", units="m")
        self.plot_2d.setAspectLocked(True)
        self.plot_2d.set_coordinate_formatter(
            lambda x, y: f"x={pg.siFormat(x, suffix='m', precision=3)}, y={pg.siFormat(y, suffix='m', precision=3)}"
        )

    def _configure_3d_plot(self) -> None:
        self.plot_3d.set_legend_config_key(f"{self._legend_config_key}.3d")
        self.plot_3d.setBackgroundColor("w")
        self.plot_3d.opts["fov"] = 60
        self.plot_3d.opts["distance"] = 1.0
        self.plot_3d.opts["elevation"] = 22.0
        self.plot_3d.opts["azimuth"] = 38.0
        self.grid_3d = gl.GLGridItem(color=(110, 110, 110, 70))
        self.axis_3d = gl.GLAxisItem()
        self.plot_3d.addItem(self.grid_3d)
        self.plot_3d.addItem(self.axis_3d)
        self.plot_3d.setContextMenuPolicy(QtCore.Qt.CustomContextMenu)
        self.plot_3d.customContextMenuRequested.connect(self._show_3d_context_menu)
        self._apply_3d_fit_state(
            {
                "center": (0.0, 0.0, 0.0),
                "distance": 1.0,
                "grid_span": 1.0,
                "grid_spacing": 0.125,
                "axis_span": 1.0,
                "elevation": 22.0,
                "azimuth": 38.0,
                "fov": 60.0,
            }
        )

    def set_dimension_mode(self, mode: str) -> None:
        requested_mode = "3d" if mode == "3d" else "2d"
        if requested_mode == "3d" and not GL_AVAILABLE:
            requested_mode = "2d"
        self.dimension_mode = requested_mode
        self.stack.setCurrentIndex(1 if self.dimension_mode == "3d" else 0)
        qt_debug(
            "orbit-ui",
            (
                f"set_dimension_mode(requested={mode}, effective={self.dimension_mode}, "
                f"gl_available={GL_AVAILABLE}, current_index={self.stack.currentIndex()}, "
                f"plot3d_type={type(self.plot_3d).__name__})"
            ),
            throttle_key="set-dimension-mode",
            min_interval_s=0.0,
        )
        self._render_synced_time_marker()
        if self.dimension_mode == "3d" and GL_AVAILABLE:
            self._refresh_3d_widget()
            QtCore.QTimer.singleShot(0, self._refresh_3d_widget)

    def sizeHint(self):  # noqa: N802
        return QtCore.QSize(360, 300)

    def set_correction_mode(self, mode: str) -> None:
        self.correction_mode = mode

    def set_processing_spec(self, spec) -> None:
        """Set a custom signal-processing spec (None restores the standard pipeline)."""
        self._processing_spec = spec

    def set_processing_domain(self, domain: str | None) -> None:
        """Set a target processing domain for custom preview pipelines."""
        self._processing_domain = None if domain is None else str(domain)

    def set_periodic_regression_enabled(self, enabled: bool) -> None:
        """Enable/disable per-revolution drift correction (periodic regression)."""
        self._periodic_regression_enabled = bool(enabled)

    def set_quality_mode(self, mode: str) -> None:
        self.quality_mode = mode

    def set_maximizable_panel(self, panel) -> None:
        self._maximizable_panel = panel
        self.plot_2d.set_maximizable_panel(panel)

    def set_legend_config_key(self, key: str | None) -> None:
        normalized = str(key or "").strip()
        self._legend_config_key = normalized or "orbit_plot"
        self.plot_2d.set_legend_config_key(self._legend_config_key)
        if GL_AVAILABLE:
            self.plot_3d.set_legend_config_key(f"{self._legend_config_key}.3d")

    def reset_3d_legend_state(self) -> None:
        if GL_AVAILABLE:
            self.plot_3d.reset_legend_state()

    def restore_3d_legend_defaults(self) -> None:
        if GL_AVAILABLE:
            self.plot_3d.restore_legend_defaults()

    def persist_3d_legend_state(self) -> None:
        if GL_AVAILABLE:
            self.plot_3d.persist_legend_state()

    def add_context_menu_builder(self, builder) -> None:
        if not callable(builder) or builder in self._context_menu_builders:
            return
        self._context_menu_builders.append(builder)
        self.plot_2d.add_context_menu_builder(builder)

    def set_zoom_mode(self, mode: str) -> None:
        if self.dimension_mode == "2d":
            self.plot_2d.set_mouse_mode(mode)

    def reset_view(self) -> None:
        if self.dimension_mode == "2d":
            self.plot_2d.reset_view()
            return
        if GL_AVAILABLE and self._last_3d_fit_state is not None:
            self._apply_3d_fit_state(self._last_3d_fit_state)
            self._refresh_3d_widget()

    def show_deferred_state(
        self,
        title: str = "Orbit paused",
        *,
        action_text: str | None = None,
        action_callback=None,
        secondary_action_text: str | None = None,
        secondary_action_callback=None,
    ) -> None:
        self._remember_rendered_view_before_deferred_state()
        self._clear_items()
        self._view_content_state = "deferred"
        self.plot_2d.setTitle(title)
        self.plot_2d.setLabel("bottom", "")
        self.plot_2d.setLabel("left", "")
        self.plot_2d.setAspectLocked(False)
        self.plot_2d.setXRange(0.0, 1.0, padding=0.0)
        self.plot_2d.setYRange(0.0, 1.0, padding=0.0)
        self.plot_2d.enableAutoRange(axis="x", enable=False)
        self.plot_2d.enableAutoRange(axis="y", enable=False)
        placeholder_text = (
            "Large Selection\nLoad details manually"
            if title == "Orbit paused"
            else str(title)
        )
        placeholder = pg.TextItem(
            placeholder_text,
            color=PLACEHOLDER_TEXT_COLOR,
            anchor=(0.5, 0.5),
        )
        placeholder.setPos(0.5, 0.5)
        self.plot_2d.addItem(placeholder)
        if action_text and callable(action_callback):
            self.plot_2d.set_center_action(action_text, action_callback)
        if secondary_action_text and callable(secondary_action_callback):
            self.plot_2d.set_secondary_center_action(secondary_action_text, secondary_action_callback)
        if GL_AVAILABLE:
            self.plot_3d.set_legend_entries([], info_text=placeholder_text.replace("\n", " | "))

    def has_sync_marker_data(self) -> bool:
        return self._sync_marker_data is not None

    def _clear_items(self) -> None:
        self._remove_synced_time_marker_items()
        self._sync_marker_data = None
        self.plot_2d.clear_plot()
        self.plot_2d.showGrid(x=True, y=True, alpha=PLOT_GRID_ALPHA)
        self.plot_2d.setLabel("bottom", "X", units="m")
        self.plot_2d.setLabel("left", "Y", units="m")
        self.plot_2d.setAspectLocked(True)
        self._orbit_items_2d = {}

        if GL_AVAILABLE:
            for items in self._orbit_items_3d.values():
                for item in items:
                    try:
                        self.plot_3d.removeItem(item)
                    except Exception:
                        pass
            self._orbit_items_3d = {}
            self.plot_3d.set_legend_entries([], info_text=None)

    def _remove_synced_time_marker_items(self) -> None:
        if self._sync_marker_2d is not None:
            try:
                self.plot_2d.removeItem(self._sync_marker_2d)
            except Exception:
                pass
            self._sync_marker_2d = None
        if GL_AVAILABLE and self._sync_marker_3d is not None:
            try:
                self.plot_3d.removeItem(self._sync_marker_3d)
            except Exception:
                pass
            self._sync_marker_3d = None

    def set_synced_time_marker(self, time_s: float, *, label: str | None = None) -> None:
        try:
            time_value = float(time_s)
        except (TypeError, ValueError):
            self.clear_synced_time_marker()
            return
        if not np.isfinite(time_value):
            self.clear_synced_time_marker()
            return
        self._sync_marker_time_s = time_value
        self._render_synced_time_marker(label=label)

    def clear_synced_time_marker(self) -> None:
        self._sync_marker_time_s = None
        self._remove_synced_time_marker_items()

    def _set_sync_marker_data(
        self,
        *,
        times_s: np.ndarray,
        x_values: np.ndarray,
        y_values: np.ndarray,
        z_values: np.ndarray | None = None,
        scene: dict[str, object] | None = None,
    ) -> None:
        times = np.asarray(times_s, dtype=float).ravel()
        x_arr = np.asarray(x_values, dtype=float).ravel()
        y_arr = np.asarray(y_values, dtype=float).ravel()
        n = min(len(times), len(x_arr), len(y_arr))
        if z_values is None:
            z_arr = np.zeros(n, dtype=float)
        else:
            z_arr = np.asarray(z_values, dtype=float).ravel()
            n = min(n, len(z_arr))
        if n <= 0:
            self._sync_marker_data = None
            self._remove_synced_time_marker_items()
            return

        times = times[:n]
        x_arr = x_arr[:n]
        y_arr = y_arr[:n]
        z_arr = z_arr[:n]
        valid = np.isfinite(times) & np.isfinite(x_arr) & np.isfinite(y_arr) & np.isfinite(z_arr)
        if not np.any(valid):
            self._sync_marker_data = None
            self._remove_synced_time_marker_items()
            return

        order = np.argsort(times[valid])
        self._sync_marker_data = {
            "times": times[valid][order],
            "x": x_arr[valid][order],
            "y": y_arr[valid][order],
            "z": z_arr[valid][order],
            "scene": scene,
        }
        self._render_synced_time_marker()

    def _interpolate_synced_marker_position(self, time_s: float) -> tuple[float, float, float] | None:
        data = self._sync_marker_data
        if not data:
            return None
        times = np.asarray(data.get("times"), dtype=float)
        x_arr = np.asarray(data.get("x"), dtype=float)
        y_arr = np.asarray(data.get("y"), dtype=float)
        z_arr = np.asarray(data.get("z"), dtype=float)
        if len(times) == 0 or len(x_arr) == 0 or len(y_arr) == 0 or len(z_arr) == 0:
            return None
        if time_s < float(times[0]) or time_s > float(times[-1]):
            return None

        hi = int(np.searchsorted(times, float(time_s), side="left"))
        if hi <= 0:
            return float(x_arr[0]), float(y_arr[0]), float(z_arr[0])
        if hi >= len(times):
            return float(x_arr[-1]), float(y_arr[-1]), float(z_arr[-1])

        lo = hi - 1
        t0 = float(times[lo])
        t1 = float(times[hi])
        if t1 <= t0:
            return float(x_arr[hi]), float(y_arr[hi]), float(z_arr[hi])
        alpha = float(np.clip((float(time_s) - t0) / (t1 - t0), 0.0, 1.0))
        x_val = float(x_arr[lo] + alpha * (x_arr[hi] - x_arr[lo]))
        y_val = float(y_arr[lo] + alpha * (y_arr[hi] - y_arr[lo]))
        z_val = float(z_arr[lo] + alpha * (z_arr[hi] - z_arr[lo]))
        return x_val, y_val, z_val

    def _render_synced_time_marker(self, *, label: str | None = None) -> None:
        if self._sync_marker_time_s is None:
            self._remove_synced_time_marker_items()
            return

        point = self._interpolate_synced_marker_position(float(self._sync_marker_time_s))
        if point is None:
            self._remove_synced_time_marker_items()
            return

        x_val, y_val, z_val = point
        if self.dimension_mode == "3d" and GL_AVAILABLE:
            if self._sync_marker_2d is not None:
                try:
                    self.plot_2d.removeItem(self._sync_marker_2d)
                except Exception:
                    pass
                self._sync_marker_2d = None
            scene = self._sync_marker_data.get("scene") if self._sync_marker_data else None
            if isinstance(scene, dict):
                sx, sy, sz = self._scale_3d_points(
                    np.asarray([x_val], dtype=float),
                    np.asarray([y_val], dtype=float),
                    np.asarray([z_val], dtype=float),
                    scene,
                )
                x_val, y_val, z_val = float(sx[0]), float(sy[0]), float(sz[0])
            if self._sync_marker_3d is not None:
                try:
                    self.plot_3d.removeItem(self._sync_marker_3d)
                except Exception:
                    pass
                self._sync_marker_3d = None
            self._sync_marker_3d = self._add_3d_marker(
                x_val,
                y_val,
                z_val,
                ORBIT_SYNC_MARKER_COLOR,
                size=ORBIT_SYNC_MARKER_SIZE,
                bucket="sync_marker",
            )
            self._refresh_3d_widget()
            return

        if self._sync_marker_3d is not None and GL_AVAILABLE:
            try:
                self.plot_3d.removeItem(self._sync_marker_3d)
            except Exception:
                pass
            self._sync_marker_3d = None
        if self._sync_marker_2d is None:
            self._sync_marker_2d = pg.ScatterPlotItem(
                [x_val],
                [y_val],
                symbol="o",
                size=ORBIT_SYNC_MARKER_SIZE,
                pen=pg.mkPen(ORBIT_SYNC_MARKER_PEN_COLOR, width=ORBIT_SYNC_MARKER_PEN_WIDTH),
                brush=pg.mkBrush(ORBIT_SYNC_MARKER_COLOR),
            )
            self.plot_2d.addItem(self._sync_marker_2d, ignoreBounds=True)
            self.plot_2d.mark_internal_item(self._sync_marker_2d)
        else:
            self._sync_marker_2d.setData([x_val], [y_val])
        self._sync_marker_2d.setToolTip(label or f"t={float(self._sync_marker_time_s):.4f}s")
        self.plot_2d.viewport().update()

    def _build_sync_marker_series(
        self,
        *,
        start_idx: int,
        fs: float,
        pos_x: np.ndarray,
        pos_y: np.ndarray,
        pos_z: np.ndarray | None,
        rev_ranges: list[tuple[int, int]] | None = None,
        apply_correction: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        x_source = np.asarray(pos_x, dtype=float).ravel()
        y_source = np.asarray(pos_y, dtype=float).ravel()
        z_source = (
            np.asarray(pos_z, dtype=float).ravel()
            if pos_z is not None
            else np.zeros(min(len(x_source), len(y_source)), dtype=float)
        )
        n_source = min(len(x_source), len(y_source), len(z_source))
        x_source = x_source[:n_source]
        y_source = y_source[:n_source]
        z_source = z_source[:n_source]
        if n_source <= 0 or fs <= 0:
            empty = np.array([], dtype=float)
            return empty, empty, empty, empty

        ranges = rev_ranges or [(0, n_source - 1)]
        time_parts: list[np.ndarray] = []
        x_parts: list[np.ndarray] = []
        y_parts: list[np.ndarray] = []
        z_parts: list[np.ndarray] = []

        for seg_start, seg_end in ranges:
            local_start = max(0, int(seg_start))
            local_end = min(n_source, int(seg_end) + 1)
            if local_end <= local_start:
                continue
            x_part = x_source[local_start:local_end]
            y_part = y_source[local_start:local_end]
            z_part = z_source[local_start:local_end]
            if apply_correction and self.correction_mode == "centerofmass":
                x_part, y_part, z_part, _centers = _center_orbit_components(x_part, y_part, z_part)
            sample_idx = int(start_idx) + np.arange(local_start, local_end, dtype=float)
            time_parts.append(sample_idx / float(fs))
            x_parts.append(np.asarray(x_part, dtype=float))
            y_parts.append(np.asarray(y_part, dtype=float))
            z_parts.append(np.asarray(z_part, dtype=float))

        if not time_parts:
            empty = np.array([], dtype=float)
            return empty, empty, empty, empty
        return (
            np.concatenate(time_parts),
            np.concatenate(x_parts),
            np.concatenate(y_parts),
            np.concatenate(z_parts),
        )

    def _decimate_segment(self, x, y, z=None):
        n = len(x)
        if n <= ORBIT_FAST_MAX_POINTS_PER_REV:
            return x, y, z
        if z is not None:
            x_dec, y_dec, z_dec = downsample_uniform(
                x,
                y,
                z,
                target_points=ORBIT_FAST_MAX_POINTS_PER_REV,
            )
            return x_dec, y_dec, z_dec
        x_dec, y_dec = downsample_uniform(
            x,
            y,
            target_points=ORBIT_FAST_MAX_POINTS_PER_REV,
        )
        return x_dec, y_dec, None

    def _select_render_indices(self, num_revs: int, total_samples: int) -> tuple[list[int], set[int]]:
        if num_revs <= 0:
            return [], set()

        label_idx = np.linspace(0, num_revs - 1, min(num_revs, 4), dtype=int)
        label_set = set(int(v) for v in label_idx.tolist())
        if self.quality_mode != "fast":
            return list(range(num_revs)), label_set

        big_selection = (
            int(total_samples) >= ORBIT_FAST_BIG_SELECTION_SAMPLES
            or int(num_revs) >= ORBIT_FAST_BIG_SELECTION_REVS
        )
        if big_selection:
            return sorted(label_set), label_set

        max_render = min(num_revs, ORBIT_FAST_MAX_RENDER_REVS)
        if num_revs <= max_render:
            render_idx = list(range(num_revs))
        else:
            render_idx = np.linspace(0, num_revs - 1, max_render, dtype=int).tolist()
        render_idx = sorted(set(int(v) for v in render_idx) | label_set)
        return render_idx, label_set

    @staticmethod
    def _set_revolution_group_visible(
        visible: bool,
        states: tuple[dict[str, object], ...],
        *,
        start_state: dict[str, bool],
        end_state: dict[str, bool],
        selection_start_state: dict[str, bool],
        selection_end_state: dict[str, bool],
    ) -> None:
        visible = bool(visible)
        for state in states:
            line_visibility = state.get("line_visibility")
            if isinstance(line_visibility, dict):
                line_visibility["value"] = visible
            item = state.get("item")
            if item is not None and hasattr(item, "setVisible"):
                item.setVisible(visible)
            start_marker = state.get("start_marker")
            if start_marker is not None and hasattr(start_marker, "setVisible"):
                start_marker.setVisible(visible and bool(start_state["value"]))
            end_marker = state.get("end_marker")
            if end_marker is not None and hasattr(end_marker, "setVisible"):
                end_marker.setVisible(visible and bool(end_state["value"]))
            selection_start = state.get("selection_start")
            if selection_start is not None and hasattr(selection_start, "setVisible"):
                selection_start.setVisible(visible and bool(selection_start_state["value"]))
            selection_end = state.get("selection_end")
            if selection_end is not None and hasattr(selection_end, "setVisible"):
                selection_end.setVisible(visible and bool(selection_end_state["value"]))

    def _append_revolution_group_legend_entries(
        self,
        legend_entries: list[dict],
        *,
        label_set: set[int],
        total_revs: int,
        rendered_states: list[dict[str, object]],
        start_state: dict[str, bool],
        end_state: dict[str, bool],
        selection_start_state: dict[str, bool],
        selection_end_state: dict[str, bool],
    ) -> None:
        if not rendered_states:
            return
        states_by_index = {
            int(state["index"]): state
            for state in rendered_states
            if "index" in state
        }
        label_indices = [
            int(index)
            for index in sorted(label_set)
            if int(index) in states_by_index
        ]
        for position, label_index in enumerate(label_indices):
            next_label_index = (
                label_indices[position + 1]
                if position + 1 < len(label_indices)
                else int(total_revs)
            )
            group_states = [
                state
                for state in rendered_states
                if label_index <= int(state.get("index", -1)) < next_label_index
            ]
            if not group_states:
                continue
            color = str(
                states_by_index[label_index].get(
                    "color",
                    ORBIT_REVOLUTION_COLORS[label_index % len(ORBIT_REVOLUTION_COLORS)],
                )
            )
            legend_entries.append(
                {
                    "label": f"rev. {label_index + 1}",
                    "color": color,
                    "checked": True,
                    "callback": (
                        lambda visible,
                        states=tuple(group_states),
                        start_state=start_state,
                        end_state=end_state,
                        selection_start_state=selection_start_state,
                        selection_end_state=selection_end_state: self._set_revolution_group_visible(
                            bool(visible),
                            states,
                            start_state=start_state,
                            end_state=end_state,
                            selection_start_state=selection_start_state,
                            selection_end_state=selection_end_state,
                        )
                    ),
                }
            )

    def _create_start_direction_marker(self, rev_px, rev_py, color_hex: str):
        if len(rev_px) < 1 or len(rev_py) < 1:
            return None
        marker = pg.ScatterPlotItem(
            [float(rev_px[0])],
            [float(rev_py[0])],
            symbol="o",
            size=max(float(ORBIT_START_MARKER_SIZE), 4.0),
            pen=pg.mkPen(ORBIT_START_MARKER_PEN_COLOR, width=ORBIT_START_MARKER_PEN_WIDTH),
            brush=pg.mkBrush(color_hex),
            # One name for all of them, so a figure gets one legend entry and
            # one switch for "the start markers" rather than one per revolution.
            name="Start",
        )
        return marker

    def _create_end_marker(self, rev_px, rev_py, color_hex: str):
        if len(rev_px) < 1 or len(rev_py) < 1:
            return None
        marker = pg.ScatterPlotItem(
            [float(rev_px[-1])],
            [float(rev_py[-1])],
            symbol="s",
            size=max(float(ORBIT_END_MARKER_SIZE) + 1.0, 4.0),
            pen=pg.mkPen(ORBIT_END_MARKER_PEN_COLOR, width=ORBIT_END_MARKER_PEN_WIDTH),
            brush=pg.mkBrush(color_hex),
            name="End",
        )
        return marker

    def _create_point_marker(
        self,
        x_value: float,
        y_value: float,
        *,
        symbol: str,
        color_hex: str,
        size: float | None = None,
        name: str | None = None,
    ):
        marker = pg.ScatterPlotItem(
            [float(x_value)],
            [float(y_value)],
            symbol=str(symbol),
            size=max(float(size if size is not None else ORBIT_SELECTION_MARKER_SIZE), 4.0),
            pen=pg.mkPen(ORBIT_SELECTION_MARKER_PEN_COLOR, width=ORBIT_SELECTION_MARKER_PEN_WIDTH),
            brush=pg.mkBrush(color_hex),
            name=name,
        )
        return marker

    def _estimate_bisection(self, n_samples: int, fs: float, rpm: float | None) -> np.ndarray:
        bisection = np.zeros(n_samples, dtype=int)
        rpm_value = float(rpm or 0.0)
        if rpm_value <= 0:
            if n_samples > 0:
                bisection[0] = 1
            return bisection
        samples_per_rev = int(fs * 60 / rpm_value)
        if samples_per_rev <= 5:
            if n_samples > 0:
                bisection[0] = 1
            return bisection
        bisection[::samples_per_rev] = 1
        return bisection

    def _get_document_bisection(self, document) -> np.ndarray:
        n_samples = len(document.signal_x)
        full_bisection = document.batch_plan.get("full_bisection")
        if full_bisection is None:
            return self._estimate_bisection(n_samples, document.fs, document.rpm)
        bisection = np.asarray(full_bisection, dtype=int).ravel()
        if len(bisection) < n_samples:
            return self._estimate_bisection(n_samples, document.fs, document.rpm)
        return bisection[:n_samples]

    def _get_document_revolution_ranges(self, document, *, min_segment_len: int) -> list[tuple[int, int]]:
        bisection = self._get_document_bisection(document)
        rev_ranges = get_revolution_ranges_from_bisection(
            bisection,
            signal_length=len(document.signal_x),
            min_length=int(min_segment_len) + 1,
            include_terminal=False,
        )
        return [(int(start), int(end)) for start, end in rev_ranges if (int(end) - int(start)) > int(min_segment_len)]

    def _resolve_orbit_window(self, document, selection: tuple[int, int], *, min_segment_len: int) -> dict[str, object]:
        total_samples = len(document.signal_x)
        selection_start = max(0, min(int(selection[0]), max(0, total_samples - 1)))
        selection_end = max(selection_start + 1, min(int(selection[1]), total_samples))
        full_rev_ranges = self._get_document_revolution_ranges(document, min_segment_len=min_segment_len)
        local_rev_ranges = [
            (int(rev_start - selection_start), int(rev_end - selection_start))
            for rev_start, rev_end in full_rev_ranges
            if rev_start >= selection_start and rev_end <= selection_end
        ]
        if local_rev_ranges:
            return {
                "orbit_start": selection_start,
                "orbit_end": selection_end,
                "resolved_rev_ranges": local_rev_ranges,
                "selection_start_marker_idx": None,
                "selection_end_marker_idx": None,
                "fallback_used": False,
            }
        if not full_rev_ranges:
            return {
                "orbit_start": selection_start,
                "orbit_end": selection_end,
                "resolved_rev_ranges": [],
                "selection_start_marker_idx": None,
                "selection_end_marker_idx": None,
                "fallback_used": False,
            }

        selection_mid = 0.5 * (selection_start + selection_end)

        def _score(rev_range: tuple[int, int]) -> tuple[float, float, float]:
            rev_start, rev_end = rev_range
            rev_mid = 0.5 * (rev_start + rev_end)
            contains_mid = 0.0 if rev_start <= selection_mid < rev_end else 1.0
            dist_mid = abs(rev_mid - selection_mid)
            overlap = max(0, min(rev_end, selection_end) - max(rev_start, selection_start))
            return (contains_mid, dist_mid, -float(overlap))

        orbit_start, orbit_end = min(full_rev_ranges, key=_score)
        orbit_len = max(1, int(orbit_end - orbit_start))
        selected_subset = selection_start > orbit_start or selection_end < orbit_end
        start_marker_idx = (
            int(selection_start - orbit_start)
            if selected_subset and orbit_start <= selection_start < orbit_end
            else None
        )
        end_marker_source_idx = selection_end - 1
        end_marker_idx = (
            int(end_marker_source_idx - orbit_start)
            if selected_subset and orbit_start <= end_marker_source_idx < orbit_end
            else None
        )
        return {
            "orbit_start": int(orbit_start),
            "orbit_end": int(orbit_end),
            "resolved_rev_ranges": [(0, orbit_len)],
            "selection_start_marker_idx": start_marker_idx,
            "selection_end_marker_idx": end_marker_idx,
            "fallback_used": True,
        }

    def _capture_2d_view(self) -> tuple[tuple[float, float], tuple[float, float]] | None:
        try:
            x_range, y_range = self.plot_2d.viewRange()
        except Exception:
            return None
        if len(x_range) != 2 or len(y_range) != 2:
            return None
        return (
            (float(x_range[0]), float(x_range[1])),
            (float(y_range[0]), float(y_range[1])),
        )

    def _apply_2d_view(self, view_range: tuple[tuple[float, float], tuple[float, float]] | None) -> bool:
        if view_range is None:
            return False
        (x0, x1), (y0, y1) = view_range
        if not all(np.isfinite([x0, x1, y0, y1])):
            return False
        if x1 <= x0 or y1 <= y0:
            return False
        self.plot_2d.setXRange(float(x0), float(x1), padding=0.0)
        self.plot_2d.setYRange(float(y0), float(y1), padding=0.0)
        self.plot_2d.enableAutoRange(axis="x", enable=False)
        self.plot_2d.enableAutoRange(axis="y", enable=False)
        return True

    def _remember_rendered_view_before_deferred_state(self) -> None:
        if self._view_content_state != "rendered":
            return
        if self.dimension_mode == "3d":
            camera_state = self._capture_3d_camera()
            if camera_state is not None:
                self._deferred_preserved_3d_camera = camera_state
            return
        view_range = self._capture_2d_view()
        if view_range is not None:
            self._deferred_preserved_2d_view = view_range

    def _previous_2d_view_for_preserve(self) -> tuple[tuple[float, float], tuple[float, float]] | None:
        if self._view_content_state == "rendered":
            return self._capture_2d_view()
        return self._deferred_preserved_2d_view

    def _previous_3d_camera_for_preserve(self) -> dict[str, float | tuple[float, float, float]] | None:
        if self._view_content_state == "rendered":
            return self._capture_3d_camera()
        return self._deferred_preserved_3d_camera

    def _mark_rendered_view(self) -> None:
        self._view_content_state = "rendered"
        self._deferred_preserved_2d_view = None
        self._deferred_preserved_3d_camera = None

    def _capture_3d_camera(self) -> dict[str, float | tuple[float, float, float]] | None:
        if not GL_AVAILABLE:
            return None
        try:
            center = self.plot_3d.opts.get("center")
            distance = float(self.plot_3d.opts.get("distance", 0.0))
            elevation = float(self.plot_3d.opts.get("elevation", 22.0))
            azimuth = float(self.plot_3d.opts.get("azimuth", 38.0))
            fov = float(self.plot_3d.opts.get("fov", 60.0))
            if center is None:
                return None
            return {
                "center": (float(center.x()), float(center.y()), float(center.z())),
                "distance": distance,
                "elevation": elevation,
                "azimuth": azimuth,
                "fov": fov,
            }
        except Exception:
            return None

    def _apply_3d_camera(self, camera_state: dict[str, float | tuple[float, float, float]] | None) -> bool:
        if not GL_AVAILABLE or camera_state is None:
            return False
        center_values = camera_state.get("center")
        if not isinstance(center_values, tuple) or len(center_values) != 3:
            return False
        try:
            center = QtGui.QVector3D(*[float(v) for v in center_values])
            self.plot_3d.opts["fov"] = float(camera_state.get("fov", 60.0))
            self.plot_3d.setCameraPosition(
                pos=center,
                distance=float(camera_state.get("distance", 1.0)),
                elevation=float(camera_state.get("elevation", 22.0)),
                azimuth=float(camera_state.get("azimuth", 38.0)),
            )
            self._refresh_3d_widget()
            return True
        except Exception:
            return False

    def _show_3d_context_menu(self, pos: QtCore.QPoint) -> None:
        menu = QtWidgets.QMenu(self.plot_3d)
        if self._maximizable_panel is not None:
            self._maximizable_panel.add_toggle_action(menu)
            menu.addSeparator()
        reset_action = menu.addAction("Reset View")
        reset_action.triggered.connect(self.reset_view)
        menu.addSeparator()
        for builder in self._context_menu_builders:
            builder(menu)
        menu.exec(self.plot_3d.mapToGlobal(pos))

    def _refresh_3d_widget(self) -> None:
        if not GL_AVAILABLE:
            return
        try:
            if self.plot_3d.isValid():
                self.plot_3d.makeCurrent()
                self.plot_3d.doneCurrent()
        except Exception:
            pass
        try:
            self.plot_3d.update()
        except Exception:
            pass
        qt_debug(
            "orbit-ui",
            (
                f"refresh_3d_widget(valid={getattr(self.plot_3d, 'isValid', lambda: False)()}, "
                f"visible={self.plot_3d.isVisible()}, size={self.plot_3d.width()}x{self.plot_3d.height()})"
            ),
            throttle_key="refresh-3d",
            min_interval_s=0.0,
        )

    def _mk_gl_rgba(self, color_spec, alpha: float = 1.0) -> np.ndarray:
        color = pg.mkColor(color_spec)
        return np.array(
            [color.redF(), color.greenF(), color.blueF(), float(np.clip(alpha, 0.0, 1.0))],
            dtype=np.float32,
        )

    def _build_3d_scene(self, x, y, z) -> dict[str, object] | None:
        x = np.asarray(x, dtype=float).ravel()
        y = np.asarray(y, dtype=float).ravel()
        z = np.asarray(z, dtype=float).ravel()
        if len(x) == 0 or len(y) == 0 or len(z) == 0:
            return None

        min_x, max_x = float(np.min(x)), float(np.max(x))
        min_y, max_y = float(np.min(y)), float(np.max(y))
        min_z, max_z = float(np.min(z)), float(np.max(z))
        center = (
            0.5 * (min_x + max_x),
            0.5 * (min_y + max_y),
            0.5 * (min_z + max_z),
        )
        spans = (
            max(max_x - min_x, 1e-12),
            max(max_y - min_y, 1e-12),
            max(max_z - min_z, 1e-12),
        )
        max_span = max(spans)
        target_span = 3.0
        scale_factor = target_span / max_span
        scaled_spans = tuple(float(span * scale_factor) for span in spans)
        xy_span = max(scaled_spans[0], scaled_spans[1], 1.0)
        scene_span = max(max(scaled_spans), 1.0)

        return {
            "center": center,
            "scale_factor": float(scale_factor),
            "fit_state": {
                "center": (0.0, 0.0, 0.0),
                "distance": max(scene_span * 2.8, 6.0),
                "grid_span": max(xy_span * 1.25, 1.6),
                "grid_spacing": max(max(xy_span * 1.25, 1.6) / 8.0, 0.08),
                "axis_span": max(scene_span * 1.2, 1.2),
                "elevation": 22.0,
                "azimuth": 38.0,
                "fov": 60.0,
            },
            "raw_spans": spans,
            "scaled_spans": scaled_spans,
        }

    def _scale_3d_points(self, x, y, z, scene: dict[str, object]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        cx, cy, cz = [float(v) for v in scene.get("center", (0.0, 0.0, 0.0))]
        scale_factor = float(scene.get("scale_factor", 1.0))
        sx = (np.asarray(x, dtype=float) - cx) * scale_factor
        sy = (np.asarray(y, dtype=float) - cy) * scale_factor
        sz = (np.asarray(z, dtype=float) - cz) * scale_factor
        return sx, sy, sz

    def _scene_info_text(self, scene: dict[str, object], *, has_z_signal: bool) -> str:
        scale_factor = float(scene.get("scale_factor", 1.0))
        raw_spans = scene.get("raw_spans", (0.0, 0.0, 0.0))
        if not isinstance(raw_spans, tuple) or len(raw_spans) != 3:
            raw_spans = (0.0, 0.0, 0.0)
        z_label = "Z Signal" if has_z_signal else "Z=0"
        return (
            f"Display scaled x{scale_factor:.2e}\n"
            f"X span: {pg.siFormat(float(raw_spans[0]), suffix='m', precision=3)}\n"
            f"Y span: {pg.siFormat(float(raw_spans[1]), suffix='m', precision=3)}\n"
            f"{z_label}: {pg.siFormat(float(raw_spans[2]), suffix='m', precision=3)}"
        )

    def _add_3d_line(self, x, y, z, color_spec, *, width: float, bucket: str):
        if not GL_AVAILABLE:
            return None
        pts = np.column_stack((x, y, z)).astype(np.float32, copy=False)
        if pts.size == 0:
            return None
        color = np.repeat(
            self._mk_gl_rgba(color_spec, alpha=0.95)[None, :],
            repeats=len(pts),
            axis=0,
        ).astype(np.float32, copy=False)
        line = gl.GLLinePlotItem(
            pos=pts,
            color=color,
            width=float(width),
            antialias=False,
            mode="line_strip",
            glOptions="opaque",
        )
        line.setDepthValue(10)
        self.plot_3d.addItem(line)
        self._orbit_items_3d.setdefault(bucket, []).append(line)
        return line

    def _add_3d_marker(self, x: float, y: float, z: float, color_spec, *, size: float, bucket: str):
        if not GL_AVAILABLE:
            return None
        scatter = gl.GLScatterPlotItem(
            pos=np.array([[x, y, z]], dtype=np.float32),
            color=np.array([self._mk_gl_rgba(color_spec, alpha=1.0)], dtype=np.float32),
            size=max(float(size), 4.0),
            glOptions="opaque",
        )
        scatter.setDepthValue(20)
        self.plot_3d.addItem(scatter)
        self._orbit_items_3d.setdefault(bucket, []).append(scatter)
        return scatter

    def _apply_3d_fit_state(self, fit_state: dict[str, float | tuple[float, float, float]]) -> None:
        if not GL_AVAILABLE:
            return
        center_values = fit_state.get("center")
        if not isinstance(center_values, tuple) or len(center_values) != 3:
            return
        cx, cy, cz = [float(v) for v in center_values]
        center = QtGui.QVector3D(cx, cy, cz)
        grid_span = max(float(fit_state.get("grid_span", 1.0)), 1e-9)
        grid_spacing = max(float(fit_state.get("grid_spacing", grid_span / 8.0)), 1e-12)
        axis_span = max(float(fit_state.get("axis_span", grid_span)), 1e-9)

        self.grid_3d.resetTransform()
        self.grid_3d.setSize(x=grid_span, y=grid_span, z=1.0)
        self.grid_3d.setSpacing(x=grid_spacing, y=grid_spacing, z=1.0)
        self.grid_3d.translate(cx, cy, cz)

        self.axis_3d.resetTransform()
        self.axis_3d.setSize(x=axis_span, y=axis_span, z=axis_span)
        self.axis_3d.translate(cx - axis_span * 0.5, cy - axis_span * 0.5, cz - axis_span * 0.5)

        self.plot_3d.opts["fov"] = float(fit_state.get("fov", 60.0))
        self.plot_3d.setCameraPosition(
            pos=center,
            distance=max(float(fit_state.get("distance", 1.0)), 1e-9),
            elevation=float(fit_state.get("elevation", 22.0)),
            azimuth=float(fit_state.get("azimuth", 38.0)),
        )
        self._last_3d_fit_state = dict(fit_state)

    def _fit_3d_scene(self, scene: dict[str, object] | None) -> None:
        if not GL_AVAILABLE or scene is None:
            return
        fit_state = scene.get("fit_state")
        if not isinstance(fit_state, dict):
            return
        self._apply_3d_fit_state(fit_state)
        self._refresh_3d_widget()

    def update_plot(self, document, selection: tuple[int, int], *, preserve_view: bool = False) -> None:
        previous_2d_view = None
        previous_3d_camera = None
        if (
            preserve_view
            and document is not None
            and self._last_document_id == id(document)
            and self._last_render_mode == self.dimension_mode
        ):
            if self.dimension_mode == "3d":
                previous_3d_camera = self._previous_3d_camera_for_preserve()
            else:
                previous_2d_view = self._previous_2d_view_for_preserve()

        self._clear_items()
        self._view_content_state = "empty"
        self.set_dimension_mode(self.dimension_mode)
        render_3d = self.dimension_mode == "3d" and GL_AVAILABLE
        qt_debug(
            "orbit-ui",
            (
                f"update_plot(selection={selection}, preserve_view={preserve_view}, "
                f"mode={self.dimension_mode}, render_3d={render_3d}, "
                f"document_has_y={document is not None and document.signal_y is not None}, "
                f"document_has_z={document is not None and document.signal_z is not None})"
            ),
            throttle_key="update-plot-enter",
            min_interval_s=0.0,
        )

        if document is None:
            self.plot_2d.setTitle("Orbit")
            self._last_document_id = None
            self._last_render_mode = self.dimension_mode
            return
        if document.signal_y is None:
            self.plot_2d.setTitle("Orbit: no Y signal")
            self._last_document_id = id(document)
            self._last_render_mode = self.dimension_mode
            return

        min_segment_len = 10
        orbit_window = self._resolve_orbit_window(document, selection, min_segment_len=min_segment_len)
        start_idx = int(orbit_window["orbit_start"])
        end_idx = int(orbit_window["orbit_end"])
        selection_start_marker_idx = orbit_window.get("selection_start_marker_idx")
        selection_end_marker_idx = orbit_window.get("selection_end_marker_idx")
        fallback_used = bool(orbit_window.get("fallback_used"))
        resolved_rev_ranges = [
            (int(seg_start), int(seg_end))
            for seg_start, seg_end in orbit_window.get("resolved_rev_ranges", [])
            if int(seg_end) > int(seg_start)
        ]

        seg_x = np.asarray(document.signal_x[start_idx:end_idx], dtype=float)
        seg_y = np.asarray(document.signal_y[start_idx:end_idx], dtype=float)
        seg_z = (
            np.asarray(document.signal_z[start_idx:end_idx], dtype=float)
            if document.signal_z is not None
            else None
        )
        if len(seg_x) < 32 or len(seg_y) < 32:
            self.plot_2d.setTitle("Orbit: Selection too short")
            self._last_document_id = id(document)
            self._last_render_mode = self.dimension_mode
            return

        # Honour a custom pipeline if one was set (Process Signal explorer); an
        # invalid spec (e.g. cutoff >= Nyquist) is reported instead of crashing.
        try:
            if self._processing_domain:
                pos_x = apply_signal_processing_to_domain(
                    seg_x,
                    document.fs,
                    self._processing_domain,
                    self._processing_spec,
                )
                pos_y = apply_signal_processing_to_domain(
                    seg_y,
                    document.fs,
                    self._processing_domain,
                    self._processing_spec,
                )
                pos_z = (
                    apply_signal_processing_to_domain(
                        seg_z,
                        document.fs,
                        self._processing_domain,
                        self._processing_spec,
                    )
                    if seg_z is not None
                    else None
                )
                if pos_x is None or pos_y is None:
                    raise ValueError(f"pipeline does not produce {self._processing_domain}")
            else:
                pos_x = apply_signal_processing(seg_x, document.fs, self._processing_spec)
                pos_y = apply_signal_processing(seg_y, document.fs, self._processing_spec)
                pos_z = apply_signal_processing(seg_z, document.fs, self._processing_spec) if seg_z is not None else None
        except ValueError as exc:
            self.plot_2d.setTitle(f"Orbit: invalid processing ({exc})")
            self._last_document_id = id(document)
            self._last_render_mode = self.dimension_mode
            return

        bisection = document.batch_plan.get("full_bisection")
        if bisection is not None:
            bisection = np.asarray(bisection)[start_idx:end_idx]
            if len(bisection) != len(pos_x):
                bisection = self._estimate_bisection(len(pos_x), document.fs, document.rpm)
        else:
            bisection = self._estimate_bisection(len(pos_x), document.fs, document.rpm)

        bisection = np.asarray(bisection, dtype=int).ravel()

        if _should_apply_periodic_regression(self._periodic_regression_enabled, bisection):
            pos_x, orbit_bisection = prepare_legacy_orbit_signal(pos_x, bisection)
            pos_y, _ = prepare_legacy_orbit_signal(pos_y, bisection)
            if pos_z is not None:
                pos_z, _ = prepare_legacy_orbit_signal(pos_z, bisection)
            bisection = orbit_bisection

        curr_len = min(len(pos_x), len(pos_y), len(bisection))
        if pos_z is not None:
            curr_len = min(curr_len, len(pos_z))
        pos_x = pos_x[:curr_len]
        pos_y = pos_y[:curr_len]
        bisection = bisection[:curr_len]
        if pos_z is not None:
            pos_z = pos_z[:curr_len]

        if render_3d and pos_z is None:
            pos_z = np.zeros_like(pos_x)
            qt_debug(
                "orbit-ui",
                "3D requested without signal_z; using zeros for z-axis.",
                throttle_key="z-fallback",
                min_interval_s=0.0,
            )

        rev_ranges = _orbit_revolution_ranges_for_render(
            bisection,
            signal_length=len(pos_x),
            min_segment_len=min_segment_len,
            resolved_rev_ranges=resolved_rev_ranges,
        )
        qt_debug(
            "orbit",
            f"selection={selection}, revs={len(rev_ranges)}, quality={self.quality_mode}, mode={self.dimension_mode}",
            throttle_key="update",
            min_interval_s=0.2,
        )
        qt_debug(
            "orbit-ui",
            f"orbit data prepared(samples={len(pos_x)}, revs={len(rev_ranges)})",
            throttle_key="prepared",
            min_interval_s=0.0,
        )
        marker_times, marker_x, marker_y, marker_z = self._build_sync_marker_series(
            start_idx=start_idx,
            fs=float(document.fs),
            pos_x=pos_x,
            pos_y=pos_y,
            pos_z=pos_z,
            rev_ranges=rev_ranges,
            apply_correction=True,
        )

        if not rev_ranges:
            marker_times, marker_x, marker_y, marker_z = self._build_sync_marker_series(
                start_idx=start_idx,
                fs=float(document.fs),
                pos_x=pos_x,
                pos_y=pos_y,
                pos_z=pos_z,
                apply_correction=bool(render_3d and self.correction_mode == "centerofmass"),
            )
            if render_3d:
                raw_x = pos_x.copy()
                raw_y = pos_y.copy()
                raw_z = pos_z.copy() if pos_z is not None else np.zeros_like(raw_x)
                if self.correction_mode == "centerofmass":
                    raw_x, raw_y, raw_z, _centers = _center_orbit_components(raw_x, raw_y, raw_z)
                if self.quality_mode == "fast":
                    raw_x, raw_y, raw_z = self._decimate_segment(raw_x, raw_y, raw_z)
                scene = self._build_3d_scene(raw_x, raw_y, raw_z)
                if scene is not None:
                    scene_x, scene_y, scene_z = self._scale_3d_points(raw_x, raw_y, raw_z, scene)
                    raw_line = self._add_3d_line(
                        scene_x,
                        scene_y,
                        scene_z,
                        ORBIT_RAW_LINE_COLOR,
                        width=ORBIT_3D_LINE_WIDTH,
                        bucket="raw",
                    )
                    start_marker = None
                    end_marker = None
                    if len(scene_x) > 0:
                        start_marker = self._add_3d_marker(
                            float(scene_x[0]),
                            float(scene_y[0]),
                            float(scene_z[0]),
                            ORBIT_START_TRIANGLE_LEGEND_COLOR,
                            size=ORBIT_START_MARKER_SIZE,
                            bucket="startpoints",
                        )
                        end_marker = self._add_3d_marker(
                            float(scene_x[-1]),
                            float(scene_y[-1]),
                            float(scene_z[-1]),
                            ORBIT_END_MARKER_LEGEND_COLOR,
                            size=ORBIT_END_MARKER_SIZE,
                            bucket="endpoints",
                        )
                    legend_entries = []
                    if raw_line is not None:
                        legend_entries.append(
                            {
                                "label": "Raw",
                                "color": ORBIT_RAW_LINE_COLOR,
                                "checked": True,
                                "callback": lambda visible, item=raw_line: item.setVisible(bool(visible)),
                            }
                        )
                    if start_marker is not None:
                        legend_entries.append(
                            {
                                "label": "Start",
                                "color": ORBIT_START_TRIANGLE_LEGEND_COLOR,
                                "swatch_text": ORBIT_START_TRIANGLE_LEGEND_TEXT,
                                "checked": True,
                                "callback": lambda visible, item=start_marker: item.setVisible(bool(visible)),
                            }
                        )
                    if end_marker is not None:
                        legend_entries.append(
                            {
                                "label": "End",
                                "color": ORBIT_END_MARKER_LEGEND_COLOR,
                                "swatch_text": ORBIT_END_MARKER_LEGEND_TEXT,
                                "checked": True,
                                "callback": lambda visible, item=end_marker: item.setVisible(bool(visible)),
                            }
                        )
                    self.plot_3d.set_legend_entries(
                        legend_entries,
                        info_text=self._scene_info_text(scene, has_z_signal=document.signal_z is not None),
                    )
                    self._fit_3d_scene(scene)
                self._set_sync_marker_data(
                    times_s=marker_times,
                    x_values=marker_x,
                    y_values=marker_y,
                    z_values=marker_z,
                    scene=scene,
                )
                if scene is not None and previous_3d_camera is not None:
                    self._apply_3d_camera(previous_3d_camera)
                self._refresh_3d_widget()
            else:
                self.plot_2d.plot(pos_x, pos_y, pen=pg.mkPen(ORBIT_RAW_LINE_COLOR, width=ORBIT_RAW_LINE_WIDTH))
                self.plot_2d.setTitle(
                    append_title_details("Orbit", "Raw")
                )
                self._set_sync_marker_data(
                    times_s=marker_times,
                    x_values=marker_x,
                    y_values=marker_y,
                    z_values=marker_z,
                    scene=None,
                )
                if not self._apply_2d_view(previous_2d_view):
                    self.plot_2d.reset_view()
            self._mark_rendered_view()
            self._last_document_id = id(document)
            self._last_render_mode = self.dimension_mode
            return

        render_segments_3d: list[dict[str, object]] = []
        render_start_states_3d: list[dict[str, object]] = []
        render_end_states_3d: list[dict[str, object]] = []
        start_markers_visible_3d = {"value": True}
        end_markers_visible_3d = {"value": True}

        render_indices, label_set = self._select_render_indices(len(rev_ranges), len(pos_x))
        qt_debug(
            "orbit-ui",
            (
                f"render selection prepared(render_indices={len(render_indices)}, "
                f"label_count={len(label_set)}, quality={self.quality_mode})"
            ),
            throttle_key="render-selection",
            min_interval_s=0.0,
        )
        rev_px_list: list[np.ndarray] = []
        rev_py_list: list[np.ndarray] = []
        rev_pz_list: list[np.ndarray] = []
        legend_entries: list[dict] = []
        rendered_revolution_states_2d: list[dict[str, object]] = []
        start_marker_items: list[object] = []
        start_marker_states: list[dict[str, object]] = []
        start_markers_visible = {"value": True}
        end_marker_items: list[object] = []
        end_marker_states: list[dict[str, object]] = []
        end_markers_visible = {"value": True}
        selection_start_marker_items: list[object] = []
        selection_start_marker_states: list[dict[str, object]] = []
        selection_start_markers_visible = {"value": True}
        selection_end_marker_items: list[object] = []
        selection_end_marker_states: list[dict[str, object]] = []
        selection_end_markers_visible = {"value": True}
        all_x_3d: list[np.ndarray] = []
        all_y_3d: list[np.ndarray] = []
        all_z_3d: list[np.ndarray] = []

        for i in render_indices:
            seg_start, seg_end = rev_ranges[i]
            display_end = min(seg_end + 1, len(pos_x))
            rev_px = pos_x[seg_start:display_end]
            rev_py = pos_y[seg_start:display_end]
            rev_pz = (
                pos_z[seg_start:display_end]
                if pos_z is not None
                else np.zeros_like(rev_px)
            )
            if len(rev_px) == 0:
                continue

            if self.correction_mode == "centerofmass":
                rev_px, rev_py, rev_pz, _centers = _center_orbit_components(rev_px, rev_py, rev_pz)

            marker_px = rev_px
            marker_py = rev_py
            marker_pz = rev_pz

            rev_px_list.append(np.asarray(rev_px, dtype=float).copy())
            rev_py_list.append(np.asarray(rev_py, dtype=float).copy())
            rev_pz_list.append(np.asarray(rev_pz, dtype=float).copy())
            if self.quality_mode == "fast":
                rev_px, rev_py, rev_pz = self._decimate_segment(rev_px, rev_py, rev_pz)

            label = f"rev. {i + 1}" if i in label_set else None
            color_hex = ORBIT_REVOLUTION_COLORS[i % len(ORBIT_REVOLUTION_COLORS)]

            if render_3d:
                render_segments_3d.append(
                    {
                        "index": int(i),
                        "x": np.asarray(rev_px, dtype=float),
                        "y": np.asarray(rev_py, dtype=float),
                        "z": np.asarray(rev_pz, dtype=float),
                        "marker_x": np.asarray(marker_px, dtype=float),
                        "marker_y": np.asarray(marker_py, dtype=float),
                        "marker_z": np.asarray(marker_pz, dtype=float),
                        "color": color_hex,
                        "label": label,
                    }
                )
                all_x_3d.append(np.asarray(rev_px, dtype=float))
                all_y_3d.append(np.asarray(rev_py, dtype=float))
                all_z_3d.append(np.asarray(rev_pz, dtype=float))
            else:
                line = self.plot_2d.plot(
                    rev_px,
                    rev_py,
                    pen=pg.mkPen(color_hex, width=ORBIT_REVOLUTION_LINE_WIDTH),
                    # Named even where the on-screen legend groups revolutions
                    # under one entry: a figure export has no groups to fall
                    # back on and would find a nameless curve.
                    name=label or f"rev. {i + 1}",
                )
                marker = self._create_start_direction_marker(marker_px, marker_py, color_hex)
                end_marker = self._create_end_marker(rev_px, rev_py, color_hex)
                for item in (marker, end_marker):
                    if item is not None:
                        item._export_group = f"rev. {i + 1}"
                selection_start_marker = None
                selection_end_marker = None
                if selection_start_marker_idx is not None and seg_start <= int(selection_start_marker_idx) < len(marker_px):
                    local_idx = int(selection_start_marker_idx) - seg_start
                    if 0 <= local_idx < len(marker_px) and 0 <= local_idx < len(marker_py):
                        selection_start_marker = self._create_point_marker(
                            marker_px[local_idx],
                            marker_py[local_idx],
                            symbol="t",
                            color_hex=ORBIT_SELECTION_START_MARKER_COLOR,
                            name="Selection start",
                        )
                if selection_end_marker_idx is not None and seg_start <= int(selection_end_marker_idx) < len(marker_px):
                    local_idx = int(selection_end_marker_idx) - seg_start
                    if 0 <= local_idx < len(marker_px) and 0 <= local_idx < len(marker_py):
                        selection_end_marker = self._create_point_marker(
                            marker_px[local_idx],
                            marker_py[local_idx],
                            symbol="d",
                            color_hex=ORBIT_SELECTION_END_MARKER_COLOR,
                            name="Selection end",
                        )
                if marker is not None:
                    self.plot_2d.addItem(marker, ignoreBounds=True)
                if end_marker is not None:
                    self.plot_2d.addItem(end_marker, ignoreBounds=True)
                if selection_start_marker is not None:
                    self.plot_2d.addItem(selection_start_marker, ignoreBounds=True)
                if selection_end_marker is not None:
                    self.plot_2d.addItem(selection_end_marker, ignoreBounds=True)
                line_visibility = {"value": True}
                self._orbit_items_2d.setdefault("revolutions", []).append(line)
                if marker is not None:
                    self._orbit_items_2d.setdefault("startpoints", []).append(marker)
                    start_marker_items.append(marker)
                    start_marker_states.append(
                        {
                            "marker": marker,
                            "line_visibility": line_visibility,
                        }
                    )
                if end_marker is not None:
                    self._orbit_items_2d.setdefault("endpoints", []).append(end_marker)
                    end_marker_items.append(end_marker)
                    end_marker_states.append(
                        {
                            "marker": end_marker,
                            "line_visibility": line_visibility,
                        }
                    )
                if selection_start_marker is not None:
                    self._orbit_items_2d.setdefault("selection_startpoints", []).append(selection_start_marker)
                    selection_start_marker_items.append(selection_start_marker)
                    selection_start_marker_states.append(
                        {
                            "marker": selection_start_marker,
                            "line_visibility": line_visibility,
                        }
                    )
                if selection_end_marker is not None:
                    self._orbit_items_2d.setdefault("selection_endpoints", []).append(selection_end_marker)
                    selection_end_marker_items.append(selection_end_marker)
                    selection_end_marker_states.append(
                        {
                            "marker": selection_end_marker,
                            "line_visibility": line_visibility,
                        }
                    )

                rendered_revolution_states_2d.append(
                    {
                        "index": int(i),
                        "item": line,
                        "color": color_hex,
                        "line_visibility": line_visibility,
                        "start_marker": marker,
                        "end_marker": end_marker,
                        "selection_start": selection_start_marker,
                        "selection_end": selection_end_marker,
                    }
                )

        if not render_3d:
            self._append_revolution_group_legend_entries(
                legend_entries,
                label_set=label_set,
                total_revs=len(rev_ranges),
                rendered_states=rendered_revolution_states_2d,
                start_state=start_markers_visible,
                end_state=end_markers_visible,
                selection_start_state=selection_start_markers_visible,
                selection_end_state=selection_end_markers_visible,
            )

        average_2d = _average_orbit_trajectory(rev_px_list, rev_py_list)
        if average_2d is not None and not render_3d:
            avg_px, avg_py = average_2d
            avg_line = self.plot_2d.plot(
                avg_px,
                avg_py,
                pen=pg.mkPen(ORBIT_AVG_LINE_COLOR, width=ORBIT_AVG_LINE_WIDTH),
            )
            self._orbit_items_2d.setdefault("avg", []).append(avg_line)
            legend_entries.append(
                {
                    "label": "Average",
                    "color": ORBIT_AVG_LINE_COLOR,
                    "checked": True,
                    "callback": lambda visible, item=avg_line: item.setVisible(bool(visible)),
                }
            )
            try:
                smooth_px, smooth_py = _fourier_smooth_trajectory(avg_px, avg_py, max_harmonics=5)
                smooth_line = self.plot_2d.plot(
                    smooth_px,
                    smooth_py,
                    pen=pg.mkPen(
                        ORBIT_SMOOTH_LINE_COLOR,
                        width=ORBIT_SMOOTH_LINE_WIDTH,
                        style=QtCore.Qt.DashLine,
                    ),
                )
                self._orbit_items_2d.setdefault("smooth", []).append(smooth_line)
                legend_entries.append(
                    {
                        "label": "Smooth",
                        "color": ORBIT_SMOOTH_LINE_COLOR,
                        "checked": False,
                        "callback": lambda visible, item=smooth_line: item.setVisible(bool(visible)),
                    }
                )
            except Exception:
                pass

        if start_marker_items:
            legend_entries.append(
                {
                    "label": "Start",
                    "color": ORBIT_START_TRIANGLE_LEGEND_COLOR,
                    "swatch_text": ORBIT_START_TRIANGLE_LEGEND_TEXT,
                    "checked": True,
                    "callback": lambda visible, marker_states=tuple(start_marker_states), start_state=start_markers_visible: (
                        start_state.__setitem__("value", bool(visible)),
                        [
                            marker_state["marker"].setVisible(
                                bool(visible) and bool(marker_state["line_visibility"]["value"])
                            )
                            for marker_state in marker_states
                        ]
                    ),
                }
            )

        if end_marker_items:
            legend_entries.append(
                {
                    "label": "End",
                    "color": ORBIT_END_MARKER_LEGEND_COLOR,
                    "swatch_text": ORBIT_END_MARKER_LEGEND_TEXT,
                    "checked": True,
                    "callback": lambda visible, marker_states=tuple(end_marker_states), end_state=end_markers_visible: (
                        end_state.__setitem__("value", bool(visible)),
                        [
                            marker_state["marker"].setVisible(
                                bool(visible) and bool(marker_state["line_visibility"]["value"])
                            )
                            for marker_state in marker_states
                        ]
                    ),
                }
            )


        if selection_start_marker_items:
            legend_entries.append(
                {
                    "label": "Selection-Start",
                    "color": ORBIT_SELECTION_START_MARKER_LEGEND_COLOR,
                    "swatch_text": ORBIT_SELECTION_START_MARKER_LEGEND_TEXT,
                    "checked": True,
                    "callback": lambda visible, marker_states=tuple(selection_start_marker_states), start_state=selection_start_markers_visible: (
                        start_state.__setitem__("value", bool(visible)),
                        [
                            marker_state["marker"].setVisible(
                                bool(visible) and bool(marker_state["line_visibility"]["value"])
                            )
                            for marker_state in marker_states
                        ]
                    ),
                }
            )

        if selection_end_marker_items:
            legend_entries.append(
                {
                    "label": "Selection-End",
                    "color": ORBIT_SELECTION_END_MARKER_LEGEND_COLOR,
                    "swatch_text": ORBIT_SELECTION_END_MARKER_LEGEND_TEXT,
                    "checked": True,
                    "callback": lambda visible, marker_states=tuple(selection_end_marker_states), end_state=selection_end_markers_visible: (
                        end_state.__setitem__("value", bool(visible)),
                        [
                            marker_state["marker"].setVisible(
                                bool(visible) and bool(marker_state["line_visibility"]["value"])
                            )
                            for marker_state in marker_states
                        ]
                    ),
                }
            )


        if self.correction_mode == "centerofmass" and not render_3d:
            center = self.plot_2d.plot(
                [0.0],
                [0.0],
                pen=None,
                symbol="x",
                symbolSize=ORBIT_CENTER_MARKER_SIZE,
                symbolPen=pg.mkPen(ORBIT_CENTER_MARKER_COLOR, width=ORBIT_CENTER_MARKER_WIDTH),
            )
            self._orbit_items_2d.setdefault("center", []).append(center)
            legend_entries.append(
                {
                    "label": "Center of mass",
                    "color": ORBIT_CENTER_MARKER_LEGEND_COLOR,
                    "swatch_text": ORBIT_CENTER_MARKER_LEGEND_TEXT,
                    "checked": True,
                    "callback": lambda visible, item=center: item.setVisible(bool(visible)),
                }
            )

        if render_3d:
            scene = self._build_3d_scene(
                np.concatenate(all_x_3d) if all_x_3d else np.array([], dtype=float),
                np.concatenate(all_y_3d) if all_y_3d else np.array([], dtype=float),
                np.concatenate(all_z_3d) if all_z_3d else np.array([], dtype=float),
            )
            selection_start_states_3d: list[dict[str, object]] = []
            selection_end_states_3d: list[dict[str, object]] = []
            selection_start_visible_3d = {"value": True}
            selection_end_visible_3d = {"value": True}
            rendered_revolution_states_3d: list[dict[str, object]] = []
            for segment in render_segments_3d:
                if scene is None:
                    continue
                scene_x, scene_y, scene_z = self._scale_3d_points(segment["x"], segment["y"], segment["z"], scene)
                line_item = self._add_3d_line(
                    scene_x,
                    scene_y,
                    scene_z,
                    segment["color"],
                    width=ORBIT_3D_LINE_WIDTH,
                    bucket="revolutions",
                )
                line_visibility = {"value": True}
                marker_x, marker_y, marker_z = self._scale_3d_points(
                    segment["marker_x"],
                    segment["marker_y"],
                    segment["marker_z"],
                    scene,
                )
                start_item = None
                end_item = None
                selection_start_item = None
                selection_end_item = None
                if len(marker_x) > 0:
                    start_item = self._add_3d_marker(
                        float(marker_x[0]),
                        float(marker_y[0]),
                        float(marker_z[0]),
                        ORBIT_START_TRIANGLE_LEGEND_COLOR,
                        size=ORBIT_START_MARKER_SIZE,
                        bucket="startpoints",
                    )
                    render_start_states_3d.append(
                        {
                            "marker": start_item,
                            "line_visibility": line_visibility,
                        }
                    )
                    end_item = self._add_3d_marker(
                        float(scene_x[-1]),
                        float(scene_y[-1]),
                        float(scene_z[-1]),
                        ORBIT_END_MARKER_LEGEND_COLOR,
                        size=ORBIT_END_MARKER_SIZE,
                        bucket="endpoints",
                    )
                    render_end_states_3d.append(
                        {
                            "marker": end_item,
                            "line_visibility": line_visibility,
                        }
                    )
                    if selection_start_marker_idx is not None and 0 <= int(selection_start_marker_idx) < len(segment["marker_x"]):
                        sel_idx = int(selection_start_marker_idx)
                        selection_start_scene_x, selection_start_scene_y, selection_start_scene_z = self._scale_3d_points(
                            np.asarray([segment["marker_x"][sel_idx]], dtype=float),
                            np.asarray([segment["marker_y"][sel_idx]], dtype=float),
                            np.asarray([segment["marker_z"][sel_idx]], dtype=float),
                            scene,
                        )
                        selection_start_item = self._add_3d_marker(
                            float(selection_start_scene_x[0]),
                            float(selection_start_scene_y[0]),
                            float(selection_start_scene_z[0]),
                            ORBIT_SELECTION_START_MARKER_COLOR,
                            size=ORBIT_SELECTION_MARKER_SIZE,
                            bucket="selection_startpoints",
                        )
                        selection_start_states_3d.append(
                            {
                                "marker": selection_start_item,
                                "line_visibility": line_visibility,
                            }
                        )
                    if selection_end_marker_idx is not None and 0 <= int(selection_end_marker_idx) < len(segment["marker_x"]):
                        sel_idx = int(selection_end_marker_idx)
                        selection_end_scene_x, selection_end_scene_y, selection_end_scene_z = self._scale_3d_points(
                            np.asarray([segment["marker_x"][sel_idx]], dtype=float),
                            np.asarray([segment["marker_y"][sel_idx]], dtype=float),
                            np.asarray([segment["marker_z"][sel_idx]], dtype=float),
                            scene,
                        )
                        selection_end_item = self._add_3d_marker(
                            float(selection_end_scene_x[0]),
                            float(selection_end_scene_y[0]),
                            float(selection_end_scene_z[0]),
                            ORBIT_SELECTION_END_MARKER_COLOR,
                            size=ORBIT_SELECTION_MARKER_SIZE,
                            bucket="selection_endpoints",
                        )
                        selection_end_states_3d.append(
                            {
                                "marker": selection_end_item,
                                "line_visibility": line_visibility,
                            }
                        )
                if line_item is not None:
                    rendered_revolution_states_3d.append(
                        {
                            "index": int(segment.get("index", -1)),
                            "item": line_item,
                            "color": segment["color"],
                            "line_visibility": line_visibility,
                            "start_marker": start_item,
                            "end_marker": end_item,
                            "selection_start": selection_start_item,
                            "selection_end": selection_end_item,
                        }
                    )
            self._append_revolution_group_legend_entries(
                legend_entries,
                label_set=label_set,
                total_revs=len(rev_ranges),
                rendered_states=rendered_revolution_states_3d,
                start_state=start_markers_visible_3d,
                end_state=end_markers_visible_3d,
                selection_start_state=selection_start_visible_3d,
                selection_end_state=selection_end_visible_3d,
            )
            average_3d = _average_orbit_trajectory(rev_px_list, rev_py_list, rev_pz_list)
            if scene is not None and average_3d is not None:
                avg_x, avg_y, avg_z = average_3d
                scene_avg_x, scene_avg_y, scene_avg_z = self._scale_3d_points(
                    avg_x,
                    avg_y,
                    avg_z,
                    scene,
                )
                avg_item = self._add_3d_line(
                    scene_avg_x,
                    scene_avg_y,
                    scene_avg_z,
                    ORBIT_AVG_LINE_COLOR,
                    width=ORBIT_AVG_LINE_WIDTH,
                    bucket="avg",
                )
                if avg_item is not None:
                    legend_entries.append(
                        {
                            "label": "Average",
                            "color": ORBIT_AVG_LINE_COLOR,
                            "checked": True,
                            "callback": lambda visible, item=avg_item: item.setVisible(bool(visible)),
                        }
                    )
            if render_start_states_3d:
                legend_entries.append(
                    {
                        "label": "Start",
                        "color": ORBIT_START_TRIANGLE_LEGEND_COLOR,
                        "swatch_text": ORBIT_START_TRIANGLE_LEGEND_TEXT,
                        "checked": True,
                        "callback": lambda visible, marker_states=tuple(render_start_states_3d), start_state=start_markers_visible_3d: (
                            start_state.__setitem__("value", bool(visible)),
                            [
                                marker_state["marker"].setVisible(
                                    bool(visible) and bool(marker_state["line_visibility"]["value"])
                                )
                                for marker_state in marker_states
                            ]
                        ),
                    }
                )
            if render_end_states_3d:
                legend_entries.append(
                    {
                        "label": "End",
                        "color": ORBIT_END_MARKER_LEGEND_COLOR,
                        "swatch_text": ORBIT_END_MARKER_LEGEND_TEXT,
                        "checked": True,
                        "callback": lambda visible, marker_states=tuple(render_end_states_3d), end_state=end_markers_visible_3d: (
                            end_state.__setitem__("value", bool(visible)),
                            [
                                marker_state["marker"].setVisible(
                                    bool(visible) and bool(marker_state["line_visibility"]["value"])
                                )
                                for marker_state in marker_states
                            ]
                        ),
                    }
                )
            if selection_start_states_3d:
                legend_entries.append(
                    {
                        "label": "Selection-Start",
                        "color": ORBIT_SELECTION_START_MARKER_LEGEND_COLOR,
                        "swatch_text": ORBIT_SELECTION_START_MARKER_LEGEND_TEXT,
                        "checked": True,
                        "callback": lambda visible, marker_states=tuple(selection_start_states_3d), start_state=selection_start_visible_3d: (
                            start_state.__setitem__("value", bool(visible)),
                            [
                                marker_state["marker"].setVisible(
                                    bool(visible) and bool(marker_state["line_visibility"]["value"])
                                )
                                for marker_state in marker_states
                            ]
                        ),
                    }
                )
            if selection_end_states_3d:
                legend_entries.append(
                    {
                        "label": "Selection-End",
                        "color": ORBIT_SELECTION_END_MARKER_LEGEND_COLOR,
                        "swatch_text": ORBIT_SELECTION_END_MARKER_LEGEND_TEXT,
                        "checked": True,
                        "callback": lambda visible, marker_states=tuple(selection_end_states_3d), end_state=selection_end_visible_3d: (
                            end_state.__setitem__("value", bool(visible)),
                            [
                                marker_state["marker"].setVisible(
                                    bool(visible) and bool(marker_state["line_visibility"]["value"])
                                )
                                for marker_state in marker_states
                            ]
                        ),
                    }
                )
            self.plot_3d.set_legend_entries(
                legend_entries,
                info_text=self._scene_info_text(scene, has_z_signal=document.signal_z is not None) if scene is not None else None,
            )
            self._set_sync_marker_data(
                times_s=marker_times,
                x_values=marker_x,
                y_values=marker_y,
                z_values=marker_z,
                scene=scene,
            )
            if scene is not None:
                self._fit_3d_scene(scene)
                if previous_3d_camera is not None:
                    self._apply_3d_camera(previous_3d_camera)
                qt_debug(
                    "orbit-ui",
                    (
                        f"3D scene updated(lines={len(self._orbit_items_3d.get('revolutions', []))}, "
                        f"starts={len(self._orbit_items_3d.get('startpoints', []))}, "
                        f"ends={len(self._orbit_items_3d.get('endpoints', []))}, "
                        f"camera_distance={self.plot_3d.opts.get('distance')}, "
                        f"scale_factor={scene.get('scale_factor')})"
                    ),
                    throttle_key="3d-updated",
                    min_interval_s=0.0,
                )
            self._refresh_3d_widget()
        else:
            if fallback_used and len(rev_ranges) == 1 and selection_start_marker_idx is not None and selection_end_marker_idx is not None:
                self.plot_2d.setTitle(
                    append_title_details(
                        "Orbit",
                        "1 rev around selection",
                    )
                )
            elif self.quality_mode == "fast":
                self.plot_2d.setTitle(
                    append_title_details(
                        "Orbit",
                        f"{len(render_indices)}/{len(rev_ranges)} rev.",
                    )
                )
            else:
                self.plot_2d.setTitle(
                    append_title_details(
                        "Orbit",
                        f"{len(rev_ranges)} rev.",
                    )
                )
            self.plot_2d.set_overlay_legend(legend_entries)
            self._set_sync_marker_data(
                times_s=marker_times,
                x_values=marker_x,
                y_values=marker_y,
                z_values=marker_z,
                scene=None,
            )
            if not self._apply_2d_view(previous_2d_view):
                self.plot_2d.reset_view()
            self.plot_2d.viewport().update()

        self._mark_rendered_view()
        self._last_document_id = id(document)
        self._last_render_mode = self.dimension_mode
