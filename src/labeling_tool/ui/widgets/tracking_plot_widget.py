# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""PlotWidget with crosshair, coordinate, and overlay legend display."""

from __future__ import annotations

from contextlib import contextmanager
import json
import os
import pathlib
import re

import numpy as np
import pyqtgraph as pg
from pyqtgraph.exporters import ImageExporter
from PySide6 import QtCore, QtGui, QtSvg, QtWidgets

from labeling_tool.runtime_config import (
    get_plot_export_ask_for_location,
    get_plot_export_dir,
    get_plot_legend_selections,
    get_plot_legend_visibility,
    is_plot_legend_selection_persistence_enabled,
    set_plot_legend_selection,
    set_plot_legend_selections,
    set_plot_legend_visibility,
)
from labeling_tool.ui.constants import (
    COORDINATE_TEXT_BORDER_RGBA,
    COORDINATE_TEXT_COLOR,
    COORDINATE_TEXT_FILL_RGBA,
    CROSSHAIR_COLOR,
    CROSSHAIR_DOT_BRUSH_COLOR,
    CROSSHAIR_DOT_PEN_COLOR,
    CROSSHAIR_DOT_PEN_WIDTH,
    CROSSHAIR_DOT_SIZE,
    CROSSHAIR_WIDTH,
    EXPORT_LEGEND_BORDER_WIDTH,
    EXPORT_LEGEND_CROSS_PEN_WIDTH,
    EXPORT_LEGEND_CROSS_SIZE,
    EXPORT_LEGEND_FRAME_ENABLED,
    EXPORT_LEGEND_HORIZONTAL_SPACING,
    EXPORT_LEGEND_OFFSET,
    EXPORT_LEGEND_SAMPLE_LINE_WIDTH,
    EXPORT_LEGEND_SAMPLE_PEN_COLOR,
    EXPORT_LEGEND_SAMPLE_PEN_WIDTH,
    EXPORT_LEGEND_SCATTER_SIZE,
    EXPORT_LEGEND_TEXT_SIZE,
    EXPORT_LEGEND_VERTICAL_SPACING,
    EXPORT_PNG_HIGHRES_SCALE,
    EXPORT_WITH_LEGEND_SUFFIX,
    OVERLAY_LEGEND_HEADER_SPACING,
    OVERLAY_LEGEND_LINE_SWATCH_SIZE,
    OVERLAY_LEGEND_LAYOUT_MARGINS,
    OVERLAY_LEGEND_LAYOUT_SPACING,
    OVERLAY_LEGEND_MAX_HEIGHT_RATIO,
    OVERLAY_LEGEND_MAX_WIDTH_RATIO,
    OVERLAY_LEGEND_MIN_SCROLL_HEIGHT,
    OVERLAY_LEGEND_ROW_SPACING,
    OVERLAY_LEGEND_MIN_LABEL_WIDTH,
    OVERLAY_LEGEND_PANEL_BACKGROUND_RGBA,
    OVERLAY_LEGEND_PANEL_BORDER_RADIUS_PX,
    OVERLAY_LEGEND_PANEL_BORDER_RGBA,
    OVERLAY_LEGEND_SWATCH_MIN_WIDTH,
    OVERLAY_LEGEND_SWATCH_BORDER_RGBA,
    OVERLAY_LEGEND_SWATCH_DEFAULT_COLOR,
    OVERLAY_LEGEND_TEXT_COLOR,
    PLOT_BACKGROUND_COLOR,
    PLOT_GRID_ALPHA,
)

# Qt reports its default UI font as the alias "Sans Serif", which no SVG
# renderer resolves; it then falls back to a serif face. A generic CSS stack
# keeps exported labels sans-serif in browsers, Inkscape, and LaTeX toolchains.
EXPORT_SVG_FONT_STACK = "Helvetica, Arial, sans-serif"
from labeling_tool.ui.debug import qt_debug


class _DraggableLegendPanel(QtWidgets.QFrame):
    def __init__(self, owner):
        super().__init__(owner.viewport())
        self._owner = owner
        self._drag_origin: QtCore.QPoint | None = None
        self._start_pos: QtCore.QPoint | None = None

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == QtCore.Qt.LeftButton:
            self._drag_origin = event.globalPosition().toPoint()
            self._start_pos = self.pos()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if self._drag_origin is not None and self._start_pos is not None:
            delta = event.globalPosition().toPoint() - self._drag_origin
            self._owner._set_legend_custom_pos(self._start_pos + delta)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        self._drag_origin = None
        self._start_pos = None
        super().mouseReleaseEvent(event)


class TrackingPlotWidget(pg.PlotWidget):
    cursorMoved = QtCore.Signal(float, float)
    cursorLeft = QtCore.Signal()
    _last_export_dir: str | None = None

    def __init__(self, *args, **kwargs):
        mouse_rate_limit_hz = float(kwargs.pop("mouse_rate_limit_hz", 60.0) or 60.0)
        super().__init__(*args, **kwargs)
        self.setBackground(PLOT_BACKGROUND_COLOR)
        self.showGrid(x=True, y=True, alpha=PLOT_GRID_ALPHA)
        self.setMenuEnabled(False)
        self.setContextMenuPolicy(QtCore.Qt.CustomContextMenu)
        self.customContextMenuRequested.connect(self._show_plot_context_menu)
        self.setMinimumWidth(0)
        self.setMinimumHeight(0)
        self.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)
        self.setMouseTracking(True)
        self.viewport().setMouseTracking(True)
        self._export_name_hint: str | None = None
        self._export_file_name: str | None = None
        self._figure_data_provider = None
        self._external_internal_items: list[object] = []
        self._maximizable_panel = None
        self._mouse_pixel_key: tuple[int, int] | None = None
        self._sync_cursor_pixel_x: int | None = None

        self._coord_formatter = lambda x, y: f"x={x:.4f}, y={y:.4f}"
        self._mouse_proxy = pg.SignalProxy(
            self.scene().sigMouseMoved,
            rateLimit=max(1.0, mouse_rate_limit_hz),
            slot=self._on_mouse_moved,
        )

        crosshair_pen = pg.mkPen(CROSSHAIR_COLOR, width=CROSSHAIR_WIDTH, style=QtCore.Qt.DashLine)
        self._crosshair_v = pg.InfiniteLine(angle=90, movable=False, pen=crosshair_pen)
        self._crosshair_h = pg.InfiniteLine(angle=0, movable=False, pen=crosshair_pen)
        self._crosshair_dot = pg.ScatterPlotItem(
            [0.0],
            [0.0],
            pen=pg.mkPen(CROSSHAIR_DOT_PEN_COLOR, width=CROSSHAIR_DOT_PEN_WIDTH),
            brush=pg.mkBrush(CROSSHAIR_DOT_BRUSH_COLOR),
            size=CROSSHAIR_DOT_SIZE,
        )
        self._coord_text = pg.TextItem(
            anchor=(1, 0),
            color=COORDINATE_TEXT_COLOR,
            fill=pg.mkBrush(*COORDINATE_TEXT_FILL_RGBA),
            border=pg.mkPen(*COORDINATE_TEXT_BORDER_RGBA),
        )
        crosshair_z = 1_000_000
        self._crosshair_v.setZValue(crosshair_z)
        self._crosshair_h.setZValue(crosshair_z)
        self._crosshair_dot.setZValue(crosshair_z + 1)
        self._coord_text.setZValue(crosshair_z + 1)
        self.addItem(self._crosshair_v, ignoreBounds=True)
        self.addItem(self._crosshair_h, ignoreBounds=True)
        self.addItem(self._crosshair_dot, ignoreBounds=True)
        self.addItem(self._coord_text, ignoreBounds=True)
        self._set_tracking_visible(False)
        sync_pen = pg.mkPen(CROSSHAIR_COLOR, width=max(CROSSHAIR_WIDTH - 0.2, 0.8), style=QtCore.Qt.DotLine)
        self._sync_cursor_v = pg.InfiniteLine(angle=90, movable=False, pen=sync_pen)
        self._sync_cursor_text = pg.TextItem(
            anchor=(0, 0),
            color=COORDINATE_TEXT_COLOR,
            fill=pg.mkBrush(*COORDINATE_TEXT_FILL_RGBA),
            border=pg.mkPen(*COORDINATE_TEXT_BORDER_RGBA),
        )
        self._sync_cursor_v.setZValue(crosshair_z - 1)
        self._sync_cursor_text.setZValue(crosshair_z)
        self.addItem(self._sync_cursor_v, ignoreBounds=True)
        self.addItem(self._sync_cursor_text, ignoreBounds=True)
        self.clear_synced_time_cursor()

        self._legend_panel = _DraggableLegendPanel(self)
        self._legend_panel.setObjectName("overlayLegendPanel")
        self._legend_panel.setStyleSheet(
            f"""
            QFrame#overlayLegendPanel {{
                background: rgba({OVERLAY_LEGEND_PANEL_BACKGROUND_RGBA[0]}, {OVERLAY_LEGEND_PANEL_BACKGROUND_RGBA[1]}, {OVERLAY_LEGEND_PANEL_BACKGROUND_RGBA[2]}, {OVERLAY_LEGEND_PANEL_BACKGROUND_RGBA[3]});
                border: 1px solid rgba({OVERLAY_LEGEND_PANEL_BORDER_RGBA[0]}, {OVERLAY_LEGEND_PANEL_BORDER_RGBA[1]}, {OVERLAY_LEGEND_PANEL_BORDER_RGBA[2]}, {OVERLAY_LEGEND_PANEL_BORDER_RGBA[3]});
                border-radius: {OVERLAY_LEGEND_PANEL_BORDER_RADIUS_PX}px;
            }}
            """
        )
        self._legend_panel.setAutoFillBackground(True)
        self._legend_panel.setSizePolicy(QtWidgets.QSizePolicy.Fixed, QtWidgets.QSizePolicy.Fixed)
        self._legend_panel.hide()
        self._legend_layout = QtWidgets.QVBoxLayout(self._legend_panel)
        self._legend_layout.setContentsMargins(*OVERLAY_LEGEND_LAYOUT_MARGINS)
        self._legend_layout.setSpacing(OVERLAY_LEGEND_LAYOUT_SPACING)
        self._legend_header = QtWidgets.QWidget(self._legend_panel)
        self._legend_header_layout = QtWidgets.QHBoxLayout(self._legend_header)
        self._legend_header_layout.setContentsMargins(0, 0, 0, 0)
        self._legend_header_layout.setSpacing(OVERLAY_LEGEND_HEADER_SPACING)
        self._legend_title = QtWidgets.QLabel("Legend", self._legend_header)
        self._legend_title.setStyleSheet(f"color: {OVERLAY_LEGEND_TEXT_COLOR}; background: transparent;")
        self._legend_header_layout.addWidget(self._legend_title)
        self._legend_header_layout.addStretch(1)
        self._legend_toggle_button = QtWidgets.QToolButton(self._legend_header)
        self._legend_toggle_button.setAutoRaise(True)
        self._legend_toggle_button.setText("▾")
        self._legend_toggle_button.setCursor(QtCore.Qt.PointingHandCursor)
        self._legend_toggle_button.clicked.connect(self._toggle_legend_minimized)
        self._legend_header_layout.addWidget(self._legend_toggle_button)
        self._legend_layout.addWidget(self._legend_header)
        self._legend_scroll_area = QtWidgets.QScrollArea(self._legend_panel)
        self._legend_scroll_area.setFrameShape(QtWidgets.QFrame.NoFrame)
        self._legend_scroll_area.setWidgetResizable(True)
        self._legend_scroll_area.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAsNeeded)
        self._legend_scroll_area.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarAsNeeded)
        self._legend_entries_widget = QtWidgets.QWidget(self._legend_scroll_area)
        self._legend_entries_layout = QtWidgets.QVBoxLayout(self._legend_entries_widget)
        self._legend_entries_layout.setContentsMargins(0, 0, 0, 0)
        self._legend_entries_layout.setSpacing(OVERLAY_LEGEND_LAYOUT_SPACING)
        self._legend_scroll_area.setWidget(self._legend_entries_widget)
        self._legend_layout.addWidget(self._legend_scroll_area)
        self._legend_entries = []
        self._legend_checked_state: dict[str, bool] = {}
        self._legend_custom_pos: QtCore.QPoint | None = None
        self._legend_minimized = False
        self._legend_enabled = True
        self._legend_config_key: str | None = None
        self._context_menu_builders: list[object] = []
        self._reset_view_handler = None
        self._center_action_callback = None
        self._center_action_button = QtWidgets.QPushButton(self.viewport())
        self._center_action_button.setCursor(QtCore.Qt.PointingHandCursor)
        self._center_action_button.hide()
        self._center_action_button.clicked.connect(self._trigger_center_action)
        self._secondary_center_action_callback = None
        self._secondary_center_action_button = QtWidgets.QPushButton(self.viewport())
        self._secondary_center_action_button.setCursor(QtCore.Qt.PointingHandCursor)
        self._secondary_center_action_button.hide()
        self._secondary_center_action_button.clicked.connect(self._trigger_secondary_center_action)

    def set_export_name_hint(self, name: str | None) -> None:
        self._export_name_hint = str(name).strip() if name else None

    def set_export_file_name(self, file_name: str | None) -> None:
        self._export_file_name = os.path.basename(str(file_name).strip()) if file_name else None

    def mark_internal_item(self, item) -> None:
        """Declare an item a display aid rather than plotted data.

        The crosshair and the coordinate readout are known here; a cursor that
        an owning widget adds to this plot is not, and would otherwise be
        exported as if it were a measured series.
        """

        if item is not None:
            self._external_internal_items.append(item)

    def set_figure_data_provider(self, provider) -> None:
        """Let an owning widget contribute to this plot's figure export.

        A plot drawn by something other than curves -- a spectrogram image, for
        instance -- lives in a widget that merely *contains* this one, so it
        cannot override ``figure_data``. The provider is called only when an
        export actually happens, never on the render path.
        """

        self._figure_data_provider = provider if callable(provider) else None

    def set_maximizable_panel(self, panel) -> None:
        self._maximizable_panel = panel

    def add_context_menu_builder(self, builder) -> None:
        if callable(builder) and builder not in self._context_menu_builders:
            self._context_menu_builders.append(builder)

    def set_reset_view_handler(self, handler) -> None:
        self._reset_view_handler = handler if callable(handler) else None

    def set_legend_config_key(self, key: str | None, *, default: bool = True) -> None:
        normalized = str(key or "").strip()
        self._legend_config_key = normalized or None
        if self._legend_config_key:
            self._legend_enabled = get_plot_legend_visibility(
                self._legend_config_key,
                default=default,
            )
        else:
            self._legend_enabled = bool(default)
        self._apply_legend_visibility_state()

    def _trigger_reset_view(self) -> None:
        if callable(self._reset_view_handler):
            self._reset_view_handler()
            return
        self.reset_view()

    def _default_export_basename(self) -> str:
        candidates = [
            self._export_name_hint,
            self.objectName(),
        ]
        try:
            title_html = self.plotItem.titleLabel.text
        except Exception:
            title_html = ""
        if title_html:
            title_plain = re.sub(r"<[^>]+>", "", str(title_html))
            candidates.append(title_plain)
        candidates.append(self.__class__.__name__)

        for candidate in candidates:
            if not candidate:
                continue
            normalized = re.sub(r"\s+", "_", str(candidate).strip())
            normalized = re.sub(r"[^A-Za-z0-9._-]+", "_", normalized)
            normalized = normalized.strip("._-")
            if normalized:
                if self._export_file_name:
                    file_part = re.sub(r"\s+", "_", str(self._export_file_name).strip())
                    file_part = re.sub(r"[^A-Za-z0-9._-]+", "_", file_part)
                    file_part = file_part.strip("._-")
                    if file_part:
                        return f"{normalized}_{file_part}"
                return normalized
        return "plot"

    def _default_export_dir(self) -> str:
        """Folder an export starts in, falling back to the user's home."""

        configured = get_plot_export_dir()
        if configured:
            return configured
        return os.path.expanduser("~")

    def _resolve_export_path(self, title: str, default_path: str, file_filter: str) -> str:
        """Return the path to write to, asking the user when configured to.

        With the dialog switched off the file is written straight into the
        configured folder. The folder is created if missing, because an export
        that silently does nothing would be worse than one extra directory.
        """

        if get_plot_export_ask_for_location():
            file_path, _ = QtWidgets.QFileDialog.getSaveFileName(
                self,
                title,
                default_path,
                file_filter,
            )
            return file_path
        directory = os.path.dirname(default_path)
        try:
            os.makedirs(directory, exist_ok=True)
        except OSError:
            return ""
        return default_path

    def _show_plot_context_menu(self, pos: QtCore.QPoint) -> None:
        self._build_plot_context_menu().exec(self.mapToGlobal(pos))

    def add_export_menu(self, menu: QtWidgets.QMenu) -> QtWidgets.QMenu:
        """Attach the plot's Export submenu to ``menu`` and return it.

        Separate from the context menu so a plot whose right-click is taken
        over by another interaction -- the labeling overview, for instance --
        can still offer its exports from whichever menu it does show.
        """

        export_menu = menu.addMenu("Export")

        export_png = export_menu.addAction("Export as PNG ...")
        export_png.triggered.connect(lambda: self._export_as_png(scale=1.0))

        export_png_hires = export_menu.addAction("Export as High-Resolution PNG ...")
        export_png_hires.triggered.connect(lambda: self._export_as_png(scale=EXPORT_PNG_HIGHRES_SCALE))

        export_svg = export_menu.addAction("Export as SVG ...")
        export_svg.triggered.connect(self._export_as_svg)

        export_pdf = export_menu.addAction("Export as PDF ...")
        export_pdf.triggered.connect(self._export_as_pdf)

        export_menu.addSeparator()

        export_png_with_legend = export_menu.addAction("Export as PNG (including legend) ...")
        export_png_with_legend.triggered.connect(lambda: self._export_as_png(scale=1.0, include_legend=True))

        export_png_with_legend_hires = export_menu.addAction(
            "Export as high-resolution PNG (including legend) ..."
        )
        export_png_with_legend_hires.triggered.connect(
            lambda: self._export_as_png(scale=EXPORT_PNG_HIGHRES_SCALE, include_legend=True)
        )

        export_svg_with_legend = export_menu.addAction("Export as SVG (including legend) ...")
        export_svg_with_legend.triggered.connect(lambda: self._export_as_svg(include_legend=True))

        export_pdf_with_legend = export_menu.addAction("Export as PDF (including legend) ...")
        export_pdf_with_legend.triggered.connect(lambda: self._export_as_pdf(include_legend=True))

        export_menu.addSeparator()

        export_figure_data = export_menu.addAction("Export Figure Data (JSON) ...")
        export_figure_data.triggered.connect(self._export_figure_data)

        return export_menu

    def _build_plot_context_menu(self) -> QtWidgets.QMenu:
        """Assemble the context menu without showing it.

        Kept separate from ``_show_plot_context_menu`` so the entries can be
        inspected without entering the modal event loop that ``exec`` starts.
        """

        menu = QtWidgets.QMenu(self)
        if self._maximizable_panel is not None:
            self._maximizable_panel.add_toggle_action(menu)
            menu.addSeparator()
        reset_view_action = menu.addAction("Reset View")
        reset_view_action.triggered.connect(self._trigger_reset_view)
        menu.addSeparator()
        for builder in self._context_menu_builders:
            builder(menu)
        if self._context_menu_builders:
            menu.addSeparator()
        toggle_legend_action = menu.addAction("Show Legend")
        toggle_legend_action.setCheckable(True)
        toggle_legend_action.setChecked(bool(self._legend_enabled))
        toggle_legend_action.setEnabled(bool(self._legend_entries))
        toggle_legend_action.toggled.connect(self.set_legend_enabled)

        menu.addSeparator()
        self.add_export_menu(menu)

        return menu

    def _internal_plot_items(self) -> set:
        """Ids of the overlay items this widget adds itself.

        Crosshair, coordinate readout, and synced cursor are display aids, not
        plotted data. pyqtgraph keeps them out of ``listDataItems`` today, but
        pinning them here keeps a figure export free of them either way.
        """

        items = (
            self._crosshair_v,
            self._crosshair_h,
            self._crosshair_dot,
            self._coord_text,
            self._sync_cursor_v,
            self._sync_cursor_text,
            *self._external_internal_items,
        )
        return {id(item) for item in items if item is not None}

    def _axis_description(self, axis_name: str) -> dict:
        try:
            axis = self.plotItem.getAxis(axis_name)
        except Exception:
            return {"label": "", "unit": ""}
        return {
            "label": str(getattr(axis, "labelText", "") or ""),
            "unit": str(getattr(axis, "labelUnits", "") or ""),
        }

    def _plain_title(self) -> str:
        try:
            title_html = self.plotItem.titleLabel.text
        except Exception:
            return ""
        if not title_html:
            return ""
        return re.sub(r"<[^>]+>", "", str(title_html)).strip()

    @staticmethod
    def _series_color(item) -> str:
        """The colour of a series, taken from whatever actually draws it.

        A scatter plot draws with a symbol brush and no pen at all, so reading
        the pen alone reported the default grey for every class and a figure
        built from that export lost the very distinction it was made to show.
        """

        if not TrackingPlotWidget._series_has_line(item):
            brush_color = TrackingPlotWidget._symbol_color(item)
            if brush_color:
                return brush_color
        try:
            pen = pg.mkPen(item.opts.get("pen"))
            return str(pen.color().name())
        except Exception:
            return ""

    @staticmethod
    def _is_scatter(item) -> bool:
        """A scatter item draws markers only, and its pen outlines them.

        Reading that pen as a line colour turned every orbit marker black in the
        export, whatever colour it actually had.
        """

        return isinstance(item, pg.ScatterPlotItem)

    @staticmethod
    def _series_has_line(item) -> bool:
        if TrackingPlotWidget._is_scatter(item):
            return False
        try:
            pen = item.opts.get("pen")
        except Exception:
            return True
        if pen is None:
            return False
        try:
            return pg.mkPen(pen).style() != QtCore.Qt.NoPen
        except Exception:
            return True

    @staticmethod
    def _symbol_color(item) -> str:
        keys = ("brush", "pen") if TrackingPlotWidget._is_scatter(item) else ("symbolBrush", "symbolPen")
        for key in keys:
            try:
                value = item.opts.get(key)
            except Exception:
                continue
            if value is None:
                continue
            try:
                color = pg.mkBrush(value).color() if "rush" in key else pg.mkPen(value).color()
                return str(color.name())
            except Exception:
                continue
        return ""

    @staticmethod
    def _series_draw_style(item) -> dict:
        """How the series is drawn: as a line, as markers, or as both.

        Without this a renderer has to guess, and guessing "line" turns a cloud
        of measurement points into a scribble.
        """

        has_line = TrackingPlotWidget._series_has_line(item)
        scatter = TrackingPlotWidget._is_scatter(item)
        symbol = None
        size = None
        opacity = None
        try:
            symbol = item.opts.get("symbol")
            size = item.opts.get("size" if scatter else "symbolSize")
            brush = item.opts.get("brush" if scatter else "symbolBrush")
            if brush is not None:
                opacity = pg.mkBrush(brush).color().alphaF()
        except Exception:
            pass
        if scatter:
            symbol = symbol or "o"
        has_marker = bool(symbol)
        if has_line and has_marker:
            draw = "line+markers"
        elif has_marker:
            draw = "markers"
        else:
            draw = "line"
        style = {"draw": draw}
        if has_marker:
            # The shape carries meaning in the orbit: a circle starts a
            # revolution, a square ends it, a triangle marks the selection.
            style["marker"] = str(symbol)
            if size is not None:
                style["marker_size"] = float(size)
            if opacity is not None:
                style["opacity"] = round(float(opacity), 4)
        return style

    def _legend_visibility_by_label(self) -> dict:
        visibility = {}
        for entry in self._legend_entries:
            label = str(entry.get("label", "") or "")
            if label:
                visibility[label] = self._legend_entry_visible_for_export(entry)
        return visibility

    def figure_data(self) -> dict:
        """Return the plotted series plus axis metadata, ready to re-render.

        The point is a publication figure that is regenerated from data rather
        than screen-grabbed: a rendering step outside the application owns the
        typography, the size, and the language, while this widget owns the
        numbers. Subclasses that draw something other than curves -- an image,
        for instance -- override this and add their own payload.
        """

        internal = self._internal_plot_items()
        legend_visibility = self._legend_visibility_by_label()
        series = []
        for item in self.plotItem.listDataItems():
            if id(item) in internal:
                continue
            try:
                x_values, y_values = item.getData()
            except Exception:
                continue
            if x_values is None or y_values is None:
                continue
            try:
                name = item.name()
            except Exception:
                name = None
            label = str(name or "")
            entry = {
                "name": label,
                "color": self._series_color(item),
                "visible": bool(legend_visibility.get(label, True)),
                "x": [float(value) for value in x_values],
                "y": [float(value) for value in y_values],
            }
            entry.update(self._series_draw_style(item))
            # A marker belongs to the curve it marks: switching that curve off
            # in a figure has to take its markers with it.
            group = str(getattr(item, "_export_group", "") or "")
            if group:
                entry["group"] = group
            series.append(entry)

        try:
            x_range, y_range = self.getViewBox().viewRange()
        except Exception:
            x_range, y_range = ([0.0, 0.0], [0.0, 0.0])

        payload = {
            "name": self._default_export_basename(),
            "title": self._plain_title(),
            "source_file": self._export_file_name or "",
            "widget": self.__class__.__name__,
            "x_axis": self._axis_description("bottom"),
            "y_axis": self._axis_description("left"),
            "view_range": {
                "x": [float(x_range[0]), float(x_range[1])],
                "y": [float(y_range[0]), float(y_range[1])],
            },
            "series": series,
        }

        if self._figure_data_provider is not None:
            contributed = self._figure_data_provider()
            if contributed:
                payload.update(contributed)
        return payload

    def _export_figure_data(self) -> None:
        default_path = os.path.join(
            self._default_export_dir(),
            f"{self._default_export_basename()}.figure.json",
        )
        file_path = self._resolve_export_path(
            "Export Figure Data",
            default_path,
            "Figure data (*.json)",
        )
        if not file_path:
            return
        if not file_path.lower().endswith(".json"):
            file_path = f"{file_path}.json"
        try:
            payload = self.figure_data()
            arrays = payload.pop("arrays", None)
            if arrays:
                # A spectrogram is a million numbers; as JSON that is tens of
                # megabytes of decimal text. The bulk goes into a compressed
                # sidecar and the JSON keeps only the reference to it.
                sidecar = f"{os.path.splitext(file_path)[0]}.npz"
                np.savez_compressed(sidecar, **arrays)
                payload["arrays"] = {
                    "file": os.path.basename(sidecar),
                    "keys": sorted(arrays),
                }
            with open(file_path, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, ensure_ascii=False, indent=2)
        except Exception as exc:
            QtWidgets.QMessageBox.warning(
                self,
                "Export Failed",
                f"Figure data could not be exported:\n{file_path}\n\n{exc}",
            )
            return
        self._last_export_dir = os.path.dirname(file_path)

    def _export_target_item(self):
        return self.plotItem

    def legend_state_for(self, state_key: str, *, default: bool = True) -> bool:
        """Whether the overlay group behind ``state_key`` is switched on here.

        A figure export asks this so that the rendered figure can start from what
        the plot is actually showing rather than from a fresh default.
        """

        key = str(state_key or "")
        if key and key in self._legend_checked_state:
            return bool(self._legend_checked_state[key])
        return bool(default)

    def _legend_entry_visible_for_export(self, entry: dict) -> bool:
        state_key = str(entry.get("_state_key", "") or "")
        if state_key:
            return bool(self._legend_checked_state.get(state_key, entry.get("checked", True)))
        return bool(entry.get("checked", True))

    def _create_export_legend_sample(self, entry: dict):
        color = entry.get("color", OVERLAY_LEGEND_SWATCH_DEFAULT_COLOR)
        swatch_text = str(entry.get("swatch_text", "") or "")
        if swatch_text == "●":
            return pg.ScatterPlotItem(
                [0.0],
                [0.0],
                symbol="o",
                size=EXPORT_LEGEND_SCATTER_SIZE,
                pen=pg.mkPen(EXPORT_LEGEND_SAMPLE_PEN_COLOR, width=EXPORT_LEGEND_SAMPLE_PEN_WIDTH),
                brush=pg.mkBrush(color),
            )
        if swatch_text == "■":
            return pg.ScatterPlotItem(
                [0.0],
                [0.0],
                symbol="s",
                size=EXPORT_LEGEND_SCATTER_SIZE,
                pen=pg.mkPen(EXPORT_LEGEND_SAMPLE_PEN_COLOR, width=EXPORT_LEGEND_SAMPLE_PEN_WIDTH),
                brush=pg.mkBrush(color),
            )
        if swatch_text in {"✕", "x", "X"}:
            return pg.ScatterPlotItem(
                [0.0],
                [0.0],
                symbol="x",
                size=EXPORT_LEGEND_CROSS_SIZE,
                pen=pg.mkPen(color, width=EXPORT_LEGEND_CROSS_PEN_WIDTH),
                brush=pg.mkBrush(color),
            )
        return pg.PlotDataItem(
            [0.0, 1.0],
            [0.0, 0.0],
            pen=pg.mkPen(color, width=EXPORT_LEGEND_SAMPLE_LINE_WIDTH),
        )

    @contextmanager
    def _temporary_export_legend(self, *, include_legend: bool):
        legend = None
        sample_items = []
        if include_legend:
            visible_entries = [
                entry for entry in self._legend_entries if self._legend_entry_visible_for_export(entry)
            ]
            if visible_entries:
                legend = pg.LegendItem(
                    offset=EXPORT_LEGEND_OFFSET,
                    horSpacing=EXPORT_LEGEND_HORIZONTAL_SPACING,
                    verSpacing=EXPORT_LEGEND_VERTICAL_SPACING,
                    pen=pg.mkPen(
                        OVERLAY_LEGEND_PANEL_BORDER_RGBA[0],
                        OVERLAY_LEGEND_PANEL_BORDER_RGBA[1],
                        OVERLAY_LEGEND_PANEL_BORDER_RGBA[2],
                        OVERLAY_LEGEND_PANEL_BORDER_RGBA[3],
                        width=EXPORT_LEGEND_BORDER_WIDTH,
                    ),
                    brush=pg.mkBrush(*OVERLAY_LEGEND_PANEL_BACKGROUND_RGBA),
                    labelTextColor=OVERLAY_LEGEND_TEXT_COLOR,
                    labelTextSize=EXPORT_LEGEND_TEXT_SIZE,
                    frame=EXPORT_LEGEND_FRAME_ENABLED,
                )
                legend.setParentItem(self.plotItem)
                legend.setZValue(1_000_010)
                legend.setOffset(EXPORT_LEGEND_OFFSET)
                for entry in visible_entries:
                    sample = self._create_export_legend_sample(entry)
                    sample_items.append(sample)
                    legend.addItem(sample, str(entry.get("label", "")))
                legend._export_sample_items = sample_items
        try:
            yield
        finally:
            if legend is not None:
                try:
                    legend.setParentItem(None)
                except Exception:
                    pass

    def _configure_image_exporter(self, exporter: ImageExporter, *, scale: float = 1.0) -> None:
        try:
            rect = self._export_target_item().sceneBoundingRect()
        except Exception:
            rect = None
        if rect is None:
            return
        try:
            params = exporter.parameters()
            params["width"] = max(1, int(round(rect.width() * max(float(scale), 0.1))))
        except Exception:
            pass

    def _paint_export(self, device) -> None:
        """Render the plot onto a paint device at its on-screen size.

        pyqtgraph's SVG exporter post-processes Qt's output with a regular
        expression that assumes every path token is an ``x,y`` pair. Qt emits
        commands without a coordinate pair -- ``Z`` closes a subpath, ``H`` and
        ``V`` carry a single value -- and the exporter then fails with "not
        enough values to unpack". Painting through Qt's own writers avoids that
        parsing step entirely and keeps the output vectorial.
        """

        item = self._export_target_item()
        source = item.sceneBoundingRect()
        painter = QtGui.QPainter()
        if not painter.begin(device):
            raise RuntimeError("Export device could not be opened for painting.")
        try:
            painter.setRenderHint(QtGui.QPainter.Antialiasing, True)
            painter.setRenderHint(QtGui.QPainter.TextAntialiasing, True)
            self.scene().render(
                painter,
                QtCore.QRectF(0.0, 0.0, source.width(), source.height()),
                source,
            )
        finally:
            painter.end()

    def _export_size(self) -> QtCore.QSize:
        source = self._export_target_item().sceneBoundingRect()
        return QtCore.QSize(
            max(1, int(round(source.width()))),
            max(1, int(round(source.height()))),
        )

    @staticmethod
    def _resolve_svg_font_families(file_path: str) -> None:
        """Replace Qt's font aliases with names an SVG renderer knows.

        Qt reports its default UI font as the alias "Sans Serif", which is not a
        real family name. SVG renderers cannot resolve it and fall back to their
        own default, which is usually a serif face -- so an exported plot looks
        different from the one on screen. Writing a generic CSS font stack keeps
        the exported text sans-serif everywhere.
        """

        try:
            content = pathlib.Path(file_path).read_text(encoding="utf-8")
        except OSError:
            return
        replaced = content.replace(
            'font-family="Sans Serif"',
            f'font-family="{EXPORT_SVG_FONT_STACK}"',
        ).replace(
            'font-family="MS Shell Dlg 2"',
            f'font-family="{EXPORT_SVG_FONT_STACK}"',
        )
        if replaced != content:
            try:
                pathlib.Path(file_path).write_text(replaced, encoding="utf-8")
            except OSError:
                return

    def _export_as_png(self, *, scale: float = 1.0, include_legend: bool = False) -> None:
        suffix = EXPORT_WITH_LEGEND_SUFFIX if include_legend else ""
        default_path = os.path.join(self._default_export_dir(), f"{self._default_export_basename()}{suffix}.png")
        file_path = self._resolve_export_path(
            "Export Plot as PNG" if not include_legend else "Export Plot as PNG (including legend)",
            default_path,
            "PNG-Image (*.png)",
        )
        if not file_path:
            return
        if not file_path.lower().endswith(".png"):
            file_path = f"{file_path}.png"
        try:
            with self._temporary_export_legend(include_legend=include_legend):
                exporter = ImageExporter(self._export_target_item())
                self._configure_image_exporter(exporter, scale=scale)
                exporter.export(file_path)
        except Exception as exc:
            QtWidgets.QMessageBox.warning(
                self,
                "Export Failed",
                (
                    f"PNG could not be exported:\n{file_path}\n\n{exc}"
                    if not include_legend
                    else f"PNG with legend could not be exported:\n{file_path}\n\n{exc}"
                ),
            )
            return
        self._last_export_dir = os.path.dirname(file_path)

    def _export_as_svg(self, *, include_legend: bool = False) -> None:
        suffix = EXPORT_WITH_LEGEND_SUFFIX if include_legend else ""
        default_path = os.path.join(self._default_export_dir(), f"{self._default_export_basename()}{suffix}.svg")
        file_path = self._resolve_export_path(
            "Export Plot as SVG" if not include_legend else "Export Plot as SVG (including legend)",
            default_path,
            "SVG vector (*.svg)",
        )
        if not file_path:
            return
        if not file_path.lower().endswith(".svg"):
            file_path = f"{file_path}.svg"
        try:
            with self._temporary_export_legend(include_legend=include_legend):
                size = self._export_size()
                generator = QtSvg.QSvgGenerator()
                generator.setFileName(file_path)
                generator.setSize(size)
                generator.setViewBox(QtCore.QRect(QtCore.QPoint(0, 0), size))
                generator.setTitle(self._default_export_basename())
                self._paint_export(generator)
            self._resolve_svg_font_families(file_path)
        except Exception as exc:
            QtWidgets.QMessageBox.warning(
                self,
                "Export Failed",
                (
                    f"SVG could not be exported:\n{file_path}\n\n{exc}"
                    if not include_legend
                    else f"SVG with legend could not be exported:\n{file_path}\n\n{exc}"
                ),
            )
            return
        self._last_export_dir = os.path.dirname(file_path)

    def _export_as_pdf(self, *, include_legend: bool = False) -> None:
        suffix = EXPORT_WITH_LEGEND_SUFFIX if include_legend else ""
        default_path = os.path.join(self._default_export_dir(), f"{self._default_export_basename()}{suffix}.pdf")
        file_path = self._resolve_export_path(
            "Export Plot as PDF" if not include_legend else "Export Plot as PDF (including legend)",
            default_path,
            "PDF vector (*.pdf)",
        )
        if not file_path:
            return
        if not file_path.lower().endswith(".pdf"):
            file_path = f"{file_path}.pdf"

        try:
            with self._temporary_export_legend(include_legend=include_legend):
                size = self._export_size()
                # Painting straight onto the PDF writer replaces the previous
                # detour through a temporary SVG, which inherited the same
                # parsing failure that broke the SVG export.
                pdf_writer = QtGui.QPdfWriter(file_path)
                pdf_writer.setResolution(72)
                pdf_writer.setPageMargins(QtCore.QMarginsF(0, 0, 0, 0))
                pdf_writer.setPageSize(
                    QtGui.QPageSize(
                        QtCore.QSizeF(size.width(), size.height()),
                        QtGui.QPageSize.Point,
                        "plot-export",
                    )
                )
                pdf_writer.setTitle(self._default_export_basename())
                self._paint_export(pdf_writer)
        except Exception as exc:
            QtWidgets.QMessageBox.warning(
                self,
                "Export Failed",
                (
                    f"PDF could not be exported:\n{file_path}\n\n{exc}"
                    if not include_legend
                    else f"PDF with legend could not be exported:\n{file_path}\n\n{exc}"
                ),
            )
            return
        self._last_export_dir = os.path.dirname(file_path)

    def set_coordinate_formatter(self, formatter) -> None:
        self._coord_formatter = formatter

    def sizeHint(self):  # noqa: N802
        return QtCore.QSize(360, 240)

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        if hasattr(self, "_legend_panel"):
            self._reposition_legend_panel()
        if hasattr(self, "_center_action_button"):
            self._reposition_center_action_button()

    def set_center_action(self, text: str, callback, *, tooltip: str | None = None) -> None:
        label = str(text or "").strip()
        self._center_action_callback = callback if callable(callback) and label else None
        if self._center_action_callback is None:
            self.clear_center_action()
            return
        self._center_action_button.setText(label)
        self._center_action_button.setToolTip(str(tooltip or ""))
        self._center_action_button.adjustSize()
        self._center_action_button.show()
        self._center_action_button.raise_()
        self._reposition_center_action_button()

    def set_secondary_center_action(self, text: str, callback, *, tooltip: str | None = None) -> None:
        label = str(text or "").strip()
        self._secondary_center_action_callback = callback if callable(callback) and label else None
        if self._secondary_center_action_callback is None:
            self.clear_secondary_center_action()
            return
        self._secondary_center_action_button.setText(label)
        self._secondary_center_action_button.setToolTip(str(tooltip or ""))
        self._secondary_center_action_button.adjustSize()
        self._secondary_center_action_button.show()
        self._secondary_center_action_button.raise_()
        self._reposition_center_action_button()

    def clear_center_action(self) -> None:
        self._center_action_callback = None
        if hasattr(self, "_center_action_button"):
            self._center_action_button.hide()
        self.clear_secondary_center_action()

    def clear_secondary_center_action(self) -> None:
        self._secondary_center_action_callback = None
        if hasattr(self, "_secondary_center_action_button"):
            self._secondary_center_action_button.hide()

    def _trigger_center_action(self) -> None:
        callback = self._center_action_callback
        if callable(callback):
            callback()

    def _trigger_secondary_center_action(self) -> None:
        callback = self._secondary_center_action_callback
        if callable(callback):
            callback()

    def _reposition_center_action_button(self) -> None:
        primary_visible = self._center_action_button.isVisible()
        secondary_visible = (
            hasattr(self, "_secondary_center_action_button")
            and self._secondary_center_action_button.isVisible()
        )
        if not primary_visible and not secondary_visible:
            return
        viewport = self.viewport()
        center_y = max(0, viewport.height() // 2 + 34)
        if primary_visible:
            self._center_action_button.adjustSize()
            x = max(0, (viewport.width() - self._center_action_button.width()) // 2)
            self._center_action_button.move(x, center_y)
            center_y += self._center_action_button.height() + 6
        if secondary_visible:
            self._secondary_center_action_button.adjustSize()
            x = max(0, (viewport.width() - self._secondary_center_action_button.width()) // 2)
            self._secondary_center_action_button.move(x, center_y)

    def set_mouse_mode(self, mode: str) -> None:
        vb_mode = pg.ViewBox.RectMode if mode == "rect" else pg.ViewBox.PanMode
        self.plotItem.vb.setMouseMode(vb_mode)

    def reset_view(self) -> None:
        self.enableAutoRange(axis="x", enable=True)
        self.enableAutoRange(axis="y", enable=True)
        self.autoRange()

    def set_overlay_legend(self, entries: list[dict]) -> None:
        persisted_state = (
            get_plot_legend_selections(self._legend_config_key)
            if self._legend_config_key and is_plot_legend_selection_persistence_enabled()
            else {}
        )
        normalized_entries = []
        for entry in entries:
            current = dict(entry)
            state_key = str(current.get("state_key") or current.get("label", "") or "")
            current["_state_key"] = state_key
            default_checked = bool(current.get("_default_checked", current.get("checked", True)))
            current["_default_checked"] = default_checked
            current["checked"] = self._resolved_legend_entry_state(
                state_key,
                default_checked,
                persisted_state,
            )
            normalized_entries.append(current)
        self._legend_entries = normalized_entries
        self._clear_legend_widgets()

        if not self._legend_entries:
            self._legend_panel.hide()
            self._legend_panel.resize(0, 0)
            return

        for entry in self._legend_entries:
            row = QtWidgets.QWidget(self._legend_entries_widget)
            row_layout = QtWidgets.QHBoxLayout(row)
            row_layout.setContentsMargins(0, 0, 0, 0)
            row_layout.setSpacing(OVERLAY_LEGEND_ROW_SPACING)

            swatch_text = str(entry.get("swatch_text", "") or "")
            if swatch_text:
                swatch = QtWidgets.QLabel(swatch_text, row)
                swatch.setAlignment(QtCore.Qt.AlignCenter)
                swatch.setMinimumWidth(OVERLAY_LEGEND_SWATCH_MIN_WIDTH)
                swatch.setStyleSheet(
                    f"color: {entry.get('color', OVERLAY_LEGEND_SWATCH_DEFAULT_COLOR)}; background: transparent;"
                )
                row_layout.addWidget(swatch, alignment=QtCore.Qt.AlignVCenter)
            else:
                swatch = QtWidgets.QFrame(row)
                swatch.setFixedSize(*OVERLAY_LEGEND_LINE_SWATCH_SIZE)
                swatch.setStyleSheet(
                    (
                        f"background: {entry.get('color', OVERLAY_LEGEND_SWATCH_DEFAULT_COLOR)}; "
                        f"border: 1px solid rgba({OVERLAY_LEGEND_SWATCH_BORDER_RGBA[0]}, {OVERLAY_LEGEND_SWATCH_BORDER_RGBA[1]}, {OVERLAY_LEGEND_SWATCH_BORDER_RGBA[2]}, {OVERLAY_LEGEND_SWATCH_BORDER_RGBA[3]});"
                    )
                )
                row_layout.addWidget(swatch, alignment=QtCore.Qt.AlignVCenter)

            checkbox = QtWidgets.QCheckBox(row)
            checkbox.setStyleSheet(f"QCheckBox {{ color: {OVERLAY_LEGEND_TEXT_COLOR}; }}")
            checkbox.setChecked(bool(entry.get("checked", True)))
            checkbox.setFocusPolicy(QtCore.Qt.NoFocus)
            checkbox.toggled.connect(lambda checked, current=entry: self._handle_legend_entry_toggled(current, checked))
            row_layout.addWidget(checkbox)
            label_text = entry.get("label", "")
            label = QtWidgets.QLabel(label_text, row)
            label.setStyleSheet(f"color: {OVERLAY_LEGEND_TEXT_COLOR}; background: transparent;")
            label.setWordWrap(True)
            label.setMinimumWidth(OVERLAY_LEGEND_MIN_LABEL_WIDTH)
            row_layout.addWidget(label)
            row_layout.addStretch(1)
            row.adjustSize()
            row.show()
            self._legend_entries_layout.addWidget(row)
            self._handle_legend_entry_toggled(entry, checkbox.isChecked(), persist=False)

        self._apply_legend_minimized_state()
        self._apply_legend_visibility_state()
        qt_debug(
            "legend",
            (
                f"{self.objectName() or self.__class__.__name__}: entries={len(self._legend_entries)}, "
                f"labels={[entry.get('label', '') for entry in self._legend_entries]}, "
                f"size={self._legend_panel.width()}x{self._legend_panel.height()}"
            ),
            throttle_key=f"legend-{self.objectName() or self.__class__.__name__}",
            min_interval_s=0.2,
        )
        if self._legend_panel.isVisible():
            self._reposition_legend_panel()
            self.viewport().update()

    def set_legend_enabled(self, enabled: bool) -> None:
        self._legend_enabled = bool(enabled)
        if self._legend_config_key:
            self._legend_enabled = set_plot_legend_visibility(
                self._legend_config_key,
                self._legend_enabled,
            )
        self._apply_legend_visibility_state()

    def _apply_legend_visibility_state(self) -> None:
        has_entries = bool(self._legend_entries)
        should_show = bool(self._legend_enabled and has_entries)
        self._legend_panel.setVisible(should_show)
        if should_show:
            self._legend_panel.raise_()
            self._legend_panel.updateGeometry()
            self._legend_panel.update()

    def reset_overlay_legend_state(self) -> None:
        self._legend_checked_state.clear()

    def restore_overlay_legend_defaults(self) -> None:
        entries = list(self._legend_entries)
        self._legend_checked_state.clear()
        if entries:
            self.set_overlay_legend(entries)

    def persist_overlay_legend_state(self) -> None:
        if not self._legend_config_key or not is_plot_legend_selection_persistence_enabled():
            return
        set_plot_legend_selections(self._legend_config_key, self._legend_checked_state)

    def _resolved_legend_entry_state(
        self,
        state_key: str,
        default: bool,
        persisted_state: dict[str, bool],
    ) -> bool:
        if not state_key:
            return bool(default)
        if state_key in self._legend_checked_state:
            return bool(self._legend_checked_state[state_key])
        return bool(persisted_state.get(state_key, default))

    def _handle_legend_entry_toggled(
        self,
        entry: dict,
        checked: bool,
        *,
        persist: bool = True,
    ) -> None:
        state_key = str(entry.get("_state_key", "") or "")
        if state_key:
            self._legend_checked_state[state_key] = bool(checked)
            if (
                persist
                and self._legend_config_key
                and is_plot_legend_selection_persistence_enabled()
            ):
                set_plot_legend_selection(self._legend_config_key, state_key, checked)
        callback = entry.get("callback", lambda _checked: None)
        callback(bool(checked))

    def _toggle_legend_minimized(self) -> None:
        self._legend_minimized = not self._legend_minimized
        self._apply_legend_minimized_state()

    def _apply_legend_minimized_state(self) -> None:
        self._legend_scroll_area.setVisible(not self._legend_minimized)
        self._legend_toggle_button.setText("▸" if self._legend_minimized else "▾")
        self._update_legend_panel_size()
        if self._legend_panel.isVisible():
            self._reposition_legend_panel()
            self.viewport().update()

    def _set_tracking_visible(self, visible: bool) -> None:
        if not visible:
            self._mouse_pixel_key = None
        self._crosshair_v.setVisible(visible)
        self._crosshair_h.setVisible(visible)
        self._crosshair_dot.setVisible(visible)
        self._coord_text.setVisible(visible)

    def leaveEvent(self, event) -> None:  # noqa: N802
        self._set_tracking_visible(False)
        self.cursorLeft.emit()
        super().leaveEvent(event)

    def clear(self) -> None:
        self.clear_plot()

    def clear_plot(self, *, clear_legend: bool = True) -> None:
        if clear_legend:
            self.set_overlay_legend([])
        self.plotItem.clear()
        self._restore_tracking_items()
        self._set_tracking_visible(False)
        self.clear_center_action()
        self.clear_synced_time_cursor()
        if not clear_legend:
            self._reposition_legend_panel()

    def _on_mouse_moved(self, event) -> None:
        if not event:
            self._set_tracking_visible(False)
            return
        pos = event[0]
        if not self.plotItem.sceneBoundingRect().contains(pos):
            self._set_tracking_visible(False)
            return

        local_pos = self.mapFromScene(pos)
        pixel_key = (int(local_pos.x()), int(local_pos.y()))
        if pixel_key == self._mouse_pixel_key:
            return
        self._mouse_pixel_key = pixel_key

        mouse_point = self.plotItem.vb.mapSceneToView(pos)
        x_val = float(mouse_point.x())
        y_val = float(mouse_point.y())
        qt_debug(
            "crosshair",
            f"{self.objectName() or self.__class__.__name__}: x={x_val:.4f}, y={y_val:.4f}",
            throttle_key=self.objectName() or self.__class__.__name__,
            min_interval_s=0.4,
        )

        self._crosshair_v.setPos(x_val)
        self._crosshair_h.setPos(y_val)
        self._crosshair_dot.setData([x_val], [y_val])

        x_range, y_range = self.viewRange()
        if x_range and y_range:
            x_pos = float(x_range[1]) - 0.01 * max(1e-9, float(x_range[1]) - float(x_range[0]))
            y_pos = float(y_range[1]) - 0.02 * max(1e-9, float(y_range[1]) - float(y_range[0]))
            self._coord_text.setPos(x_pos, y_pos)
        self._coord_text.setText(self._coord_formatter(x_val, y_val))
        self._set_tracking_visible(True)
        self.cursorMoved.emit(x_val, y_val)

    def set_synced_time_cursor(self, x_value: float, *, label: str | None = None) -> None:
        x_val = float(x_value)
        scene_pos = self.plotItem.vb.mapViewToScene(pg.Point(x_val, 0.0))
        pixel_x = int(self.mapFromScene(scene_pos).x())
        if pixel_x == self._sync_cursor_pixel_x:
            return
        self._sync_cursor_pixel_x = pixel_x
        self._sync_cursor_v.setPos(x_val)
        self._sync_cursor_v.setVisible(True)
        x_range, y_range = self.viewRange()
        if x_range and y_range:
            x_span = max(1e-9, float(x_range[1]) - float(x_range[0]))
            y_span = max(1e-9, float(y_range[1]) - float(y_range[0]))
            x_pos = x_val + 0.01 * x_span
            x_pos = min(x_pos, float(x_range[1]) - 0.12 * x_span)
            x_pos = max(float(x_range[0]), x_pos)
            y_pos = float(y_range[1]) - 0.08 * y_span
            self._sync_cursor_text.setPos(x_pos, y_pos)
        self._sync_cursor_text.setText(label or f"t={x_val:.4f}s")
        self._sync_cursor_text.setVisible(True)

    def clear_synced_time_cursor(self) -> None:
        self._sync_cursor_pixel_x = None
        self._sync_cursor_v.setVisible(False)
        self._sync_cursor_text.setVisible(False)

    def _set_legend_custom_pos(self, pos: QtCore.QPoint) -> None:
        self._legend_custom_pos = QtCore.QPoint(pos)
        self._reposition_legend_panel()

    def _reposition_legend_panel(self) -> None:
        if not hasattr(self, "_legend_panel") or not self._legend_panel.isVisible():
            return
        viewport = self.viewport()
        if self._legend_panel.parentWidget() is not viewport:
            was_visible = self._legend_panel.isVisible()
            self._legend_panel.setParent(viewport)
            if was_visible:
                self._legend_panel.show()
        margin = 10
        size = self._legend_panel.size()
        if not size.isValid() or size.isEmpty():
            size = self._legend_panel.sizeHint()
        if self._legend_custom_pos is None:
            #x_pos = max(margin, viewport.width() - size.width() - margin) # place on the right by default
            x_pos = margin # place on the left by default
            y_pos = margin # place on the top by default
        else:
            x_pos = self._legend_custom_pos.x()
            y_pos = self._legend_custom_pos.y()
        x_pos = max(margin, min(x_pos, max(margin, viewport.width() - size.width() - margin)))
        y_pos = max(margin, min(y_pos, max(margin, viewport.height() - size.height() - margin)))
        self._legend_panel.move(x_pos, y_pos)

    def _compute_legend_size(self) -> QtCore.QSize:
        self._apply_legend_scroll_limits()
        self._legend_layout.activate()
        self._legend_entries_layout.activate()
        panel_size = self._legend_panel.sizeHint()
        viewport = self.viewport()
        viewport_width = max(int(viewport.width()), self.sizeHint().width())
        viewport_height = max(int(viewport.height()), self.sizeHint().height())
        max_width = max(220, int(round(viewport_width * OVERLAY_LEGEND_MAX_WIDTH_RATIO)))
        max_height = max(OVERLAY_LEGEND_MIN_SCROLL_HEIGHT, int(round(viewport_height * OVERLAY_LEGEND_MAX_HEIGHT_RATIO)))
        return QtCore.QSize(
            min(panel_size.width(), max_width),
            min(panel_size.height(), max_height),
        )

    def _update_legend_panel_size(self) -> None:
        legend_size = self._compute_legend_size()
        self._legend_panel.setFixedSize(legend_size)

    def _apply_legend_scroll_limits(self) -> None:
        viewport = self.viewport()
        viewport_width = max(int(viewport.width()), self.sizeHint().width())
        viewport_height = max(int(viewport.height()), self.sizeHint().height())
        max_panel_width = max(220, int(round(viewport_width * OVERLAY_LEGEND_MAX_WIDTH_RATIO)))
        max_panel_height = max(OVERLAY_LEGEND_MIN_SCROLL_HEIGHT, int(round(viewport_height * OVERLAY_LEGEND_MAX_HEIGHT_RATIO)))
        margins = self._legend_layout.contentsMargins()
        available_width = max(140, max_panel_width - margins.left() - margins.right())
        header_height = self._legend_header.sizeHint().height()
        available_height = max_panel_height - margins.top() - margins.bottom() - header_height
        if not self._legend_minimized:
            available_height -= self._legend_layout.spacing()
        scroll_height = 0 if self._legend_minimized else max(OVERLAY_LEGEND_MIN_SCROLL_HEIGHT, available_height)
        self._legend_scroll_area.setMaximumWidth(available_width)
        self._legend_scroll_area.setMaximumHeight(scroll_height)

    def _clear_legend_widgets(self) -> None:
        while self._legend_entries_layout.count():
            item = self._legend_entries_layout.takeAt(0)
            widget = item.widget()
            if widget is None:
                continue
            widget.hide()
            widget.setParent(None)
            widget.deleteLater()

    def _restore_tracking_items(self) -> None:
        tracking_items = (
            self._crosshair_v,
            self._crosshair_h,
            self._crosshair_dot,
            self._coord_text,
            self._sync_cursor_v,
            self._sync_cursor_text,
        )
        for item in tracking_items:
            if item.scene() is None:
                self.plotItem.addItem(item, ignoreBounds=True)
