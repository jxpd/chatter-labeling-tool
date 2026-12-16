# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Shared UI constants for the native PyQtGraph UI."""

# External help links on the help page.
HELP_LINKS = [
    ("Machining vibrations", "https://en.wikipedia.org/wiki/Machining_vibrations", "Wikipedia"),
]

# Typography for page titles.
# `PAGE_TITLE_STYLE` is used for normal subpages.
# `PAGE_TITLE_STYLE_LARGE` is used for prominent pages such as Info, Help, and Diagnostics.
PAGE_TITLE_STYLE = "font-weight: 700; font-size: 15px;"
PAGE_TITLE_STYLE_LARGE = "font-weight: 700; font-size: 16px;"

# General text colors for notes, placeholders, and warnings.
PLACEHOLDER_TEXT_COLOR = "#444444"
INFO_HINT_TEXT_COLOR = "#555555"
SECONDARY_TEXT_COLOR = "#666666"
WARNING_TEXT_COLOR = "#b04040"
WARNING_HIGHLIGHT_BACKGROUND_COLOR = "#ffe3bf"
WARNING_HIGHLIGHT_TEXT_COLOR = "#000000"

# Preview styling on the media page.
MEDIA_PREVIEW_STYLE = "background-color: #f5f5f5; border: 1px solid #dddddd;"

# Color palette for domain labels in the overview and selection dialogs.
LABEL_COLOR_ALPHA = 80 # Alpha value (0-255) for semitransparent label colors in the overview.
LABEL_COLOR_MAP = {
    0: ("#d64545", "Chatter"),
    1: ("#2f8f46", "Stable"),
    2: ("#d1a000", "Transition"),
    3: ("#5aa9e6", "Air Cut"),
    4: ("#355cde", "Entry/Exit"),
    5: ("#8a8a8a", "Spindle Off"),
}

# Display of confidence levels in combo boxes and status labels.
CONFIDENCE_LEVELS = [
    ("C", 0.9),
    ("UC", 0.5),
    ("VUC", 0.1),
]
HUMAN_CONFIDENCE_LEVEL_LABELS = {
    "high": "C",
    "medium": "UC",
    "low": "VUC",
}
CONFIDENCE_LEVEL_FULL_LABELS = {
    "C": "Certain",
    "UC": "Uncertain",
    "VUC": "Very uncertain",
}
CONFIDENCE_COMBO_TOOLTIP = (
    "Annotator confidence: C = Certain, UC = Uncertain, VUC = Very uncertain. "
    "Numeric training weights are configured in Settings."
)
CONFIDENCE_COLORS = (
    "#15803d",
    "#d99a00",
    "#d02020",
)
CONFIDENCE_COLOR_FALLBACK = "#666666"


def format_confidence_level_label(label: str, value: float | None = None, *, include_weight: bool = False) -> str:
    """Return the visible text for a human confidence level."""
    short_label = str(label)
    full_label = CONFIDENCE_LEVEL_FULL_LABELS.get(short_label, short_label)
    display_label = f"{full_label} ({short_label})" if full_label != short_label else short_label
    if include_weight and value is not None:
        return f"{display_label} ({float(value):.1f})"
    return display_label


def confidence_level_tooltip(label: str, value: float | None = None) -> str:
    full_label = CONFIDENCE_LEVEL_FULL_LABELS.get(str(label), str(label))
    if value is None:
        return full_label
    return f"{label}: {full_label} ({float(value):.1f})"


def confidence_color_for_label(label: str | None, *, default: str = CONFIDENCE_COLOR_FALLBACK) -> str:
    lookup = {
        str(level_label).upper(): color
        for (level_label, _value), color in zip(CONFIDENCE_LEVELS, CONFIDENCE_COLORS)
    }
    return lookup.get(str(label or "").strip().upper(), default)


def confidence_color_for_human_level(
    level: str | None,
    *,
    default: str = CONFIDENCE_COLOR_FALLBACK,
) -> str:
    label = HUMAN_CONFIDENCE_LEVEL_LABELS.get(str(level or "").strip().lower())
    return confidence_color_for_label(label, default=default)


def confidence_color_for_value(
    value: float | None,
    *,
    default: str = CONFIDENCE_COLOR_FALLBACK,
) -> str:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return default
    configured = sorted(
        (
            (float(level_value), color)
            for (_label, level_value), color in zip(CONFIDENCE_LEVELS, CONFIDENCE_COLORS)
        ),
        reverse=True,
    )
    if not configured:
        return default
    for index, (level_value, color) in enumerate(configured):
        if index == len(configured) - 1:
            return color
        next_value = configured[index + 1][0]
        if numeric >= (level_value + next_value) / 2.0:
            return color
    return configured[-1][1]


def format_human_confidence_level(level: str | None) -> str:
    normalized = str(level or "").strip().lower()
    return HUMAN_CONFIDENCE_LEVEL_LABELS.get(normalized, "-")


def format_confidence_value(value: float | None, *, human_level: str | None = None) -> str:
    """Format a stored confidence value without exposing policy weights as annotation text."""
    human_text = format_human_confidence_level(human_level)
    if human_text != "-":
        return human_text
    if value is None:
        return "-"
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return "-"
    return f"{numeric:.2f}"

# Default colors for the three sensor signals.
AXIS_COLORS = {
    "x": "#313131",
    "y": "#1f77b4",
    "z": "#ff7f0e",
}

# Labels for FFT domains.
FFT_DOMAIN_LABELS = {
    "acceleration": ("Accel.", "m/s^2"),
    "velocity": ("Vel.", "m/s"),
    "displacement": ("Disp.", "m"),
}

# Base styling for plot background, grid, and neutral lines.
PLOT_BACKGROUND_COLOR = "w"
PLOT_GRID_ALPHA = 0.18
DETAIL_SIGNAL_COLOR = "#222222"
DETAIL_SIGNAL_LINE_WIDTH = 2 # Affects Acceleration and FFT Plots in the analysis page.
FFT_SIGNAL_COLOR = "#333333"
ANALYSIS_FFT_SIGNAL_LINE_WIDTH = 2
FFT_WIDGET_SIGNAL_LINE_WIDTH = 1.5
FFT_REFERENCE_SIGNAL_COLOR = "#1f5cff"
FFT_REFERENCE_SIGNAL_LINE_WIDTH = 3

# Shared colors and widths for harmonic and FRF notes.
GUIDE_REGION_ALPHA = 24
GUIDE_INFO_TEXT_COLOR = "#355cde"
GUIDE_INFO_TEXT_X = 5.0
GUIDE_INFO_TEXT_Y_FACTOR = 0.96
FRF_GUIDE_COLOR = "#2f8f46"
FRF_GUIDE_LINE_WIDTH = 1.0
TRANSPARENT_RGBA = (0, 0, 0, 0)
DEFAULT_FREQUENCY_XMAX_HZ = 2500.0
FFT_TOOTH_GUIDE_COLOR = "#355cde"
FFT_SPINDLE_GUIDE_COLOR = "#c27a00"
SPECTROGRAM_TOOTH_GUIDE_COLOR = "#d64545"
SPECTROGRAM_SPINDLE_GUIDE_COLOR = "#ff00ff"

# Styling for crosshair and coordinate display in TrackingPlotWidget.
CROSSHAIR_COLOR = "#202020"
CROSSHAIR_WIDTH = 1.35
CROSSHAIR_DOT_PEN_COLOR = "#111111"
CROSSHAIR_DOT_PEN_WIDTH = 0.8
CROSSHAIR_DOT_BRUSH_COLOR = "#d64545"
CROSSHAIR_DOT_SIZE = 5
COORDINATE_TEXT_COLOR = "#222222"
COORDINATE_TEXT_FILL_RGBA = (255, 255, 255, 205)
COORDINATE_TEXT_BORDER_RGBA = (170, 170, 170, 160)
SYNCED_TIME_CURSOR_COLOR = "#202020"
SYNCED_TIME_CURSOR_WIDTH = 1.0
TIMELINE_VIEWPORT_RIGHT_PAD = 4

# Shared N/A and automatic-review hatch styling.
LABEL_HATCH_SPACING_PX = 24
LABEL_HATCH_LINE_WIDTH_PX = 1.5
STABILITY_NA_HATCH_COLOR = "#242424"
STABILITY_NA_HATCH_RISING = False
STABILITY_NA_HATCH_BOUNDARY_COLOR = "#404040"
STABILITY_NA_HATCH_BOUNDARY_WIDTH_PX = 1.0
UNREVIEWED_AUTO_HATCH_COLOR = "#b83200"
UNREVIEWED_AUTO_HATCH_RISING = True
UNREVIEWED_AUTO_HATCH_BOUNDARY_COLOR = "#9f2d00"
UNREVIEWED_AUTO_HATCH_BOUNDARY_WIDTH_PX = 1.5

# Overlay legend: panel, text, and color swatch.
OVERLAY_LEGEND_PANEL_BACKGROUND_RGBA = (255, 255, 255, 195)
OVERLAY_LEGEND_PANEL_BORDER_RGBA = (120, 120, 120, 95)
OVERLAY_LEGEND_PANEL_BORDER_RADIUS_PX = 7
OVERLAY_LEGEND_LAYOUT_MARGINS = (8, 6, 8, 6)
OVERLAY_LEGEND_LAYOUT_SPACING = 4
OVERLAY_LEGEND_HEADER_SPACING = 6
OVERLAY_LEGEND_ROW_SPACING = 6
OVERLAY_LEGEND_TEXT_COLOR = "#222222"
OVERLAY_LEGEND_SWATCH_DEFAULT_COLOR = "#555555"
OVERLAY_LEGEND_SWATCH_BORDER_RGBA = (0, 0, 0, 35)
OVERLAY_LEGEND_MIN_LABEL_WIDTH = 48
OVERLAY_LEGEND_SWATCH_MIN_WIDTH = 18
OVERLAY_LEGEND_LINE_SWATCH_SIZE = (18, 4)
OVERLAY_LEGEND_LABEL_EXTRA_WIDTH = 6
OVERLAY_LEGEND_MAX_WIDTH_RATIO = 0.42
OVERLAY_LEGEND_MAX_HEIGHT_RATIO = 0.60
OVERLAY_LEGEND_MIN_SCROLL_HEIGHT = 72

# Plot export: shared defaults for file endings, scales, and export legend.
EXPORT_WITH_LEGEND_SUFFIX = "_with_legend"
EXPORT_PNG_HIGHRES_SCALE = 3.0
EXPORT_LEGEND_OFFSET = (10, 10)
EXPORT_LEGEND_HORIZONTAL_SPACING = 5
EXPORT_LEGEND_VERTICAL_SPACING = 0
EXPORT_LEGEND_TEXT_SIZE = "9pt"
EXPORT_LEGEND_FRAME_ENABLED = True
EXPORT_LEGEND_BORDER_WIDTH = 1.0
EXPORT_LEGEND_SAMPLE_LINE_WIDTH = 2.0
EXPORT_LEGEND_SAMPLE_PEN_COLOR = "#000000"
EXPORT_LEGEND_SAMPLE_PEN_WIDTH = 0.8
EXPORT_LEGEND_SCATTER_SIZE = 8
EXPORT_LEGEND_CROSS_SIZE = 9
EXPORT_LEGEND_CROSS_PEN_WIDTH = 1.2

# Overview plot: selection range and text overlays.
OVERVIEW_MIN_HEIGHT = 260
OVERVIEW_AXIS_LINE_WIDTH = 1.15
OVERVIEW_SELECTION_COLOR = "#d64545"
OVERVIEW_SELECTION_BRUSH_ALPHA = 55
OVERVIEW_SELECTION_REGION_WIDTH = 1.8
OVERVIEW_SELECTION_BOUNDARY_WIDTH = 2.2
OVERVIEW_TRANSITION_LINE_COMBINED_RGBA = (0, 0, 0)
OVERVIEW_TRANSITION_LINE_COMBINED_WIDTH = 1.6
OVERVIEW_TRANSITION_LINE_LABEL_RGBA = (25, 25, 25)
OVERVIEW_TRANSITION_LINE_LABEL_WIDTH = 1.35
OVERVIEW_TRANSITION_LINE_CONF_RGBA = (85, 85, 85)
OVERVIEW_TRANSITION_LINE_CONF_WIDTH = 1.15
OVERVIEW_TRANSITION_BADGE_FONT_SIZE = 9
OVERVIEW_TRANSITION_BADGE_PADDING = (6, 2)
OVERVIEW_TRANSITION_BADGE_RADIUS_PX = 3
OVERVIEW_TRANSITION_BADGE_TEXT_COLOR = "#151515"
OVERVIEW_TRANSITION_BADGE_BACKGROUND_RGBA = (255, 255, 255, 215)
OVERVIEW_TRANSITION_BADGE_BORDER_RGBA = (120, 120, 120, 95)
OVERVIEW_TRANSITION_BADGE_ANGLE_DEG = -45.0
OVERVIEW_TRANSITION_BAND_BASE_HEIGHT = 26
OVERVIEW_TRANSITION_BAND_EXTRA_PADDING = 8
OVERVIEW_ANNOTATION_TOP_MARGIN = 4
OVERVIEW_ANNOTATION_BOTTOM_MARGIN = 4
OVERVIEW_CONFIDENCE_BADGE_BORDER_RADIUS_PX = 4
OVERVIEW_CONFIDENCE_BADGE_HORIZONTAL_PADDING = 6
OVERVIEW_CONFIDENCE_BADGE_VERTICAL_PADDING = 1

# Spectrogram and FFT: upper frequency limit and line widths.
OVERVIEW_TARGET_POINTS = 5000
MAX_SPECTROGRAM_FREQ_HZ = 2500.0
SPECTROGRAM_GUIDE_LINE_WIDTH = 1.8

# Orbit plot: render limits, colors, and marker styling.
MAX_ORBIT_POINTS = 12000
ORBIT_FAST_BIG_SELECTION_SAMPLES = 200000
ORBIT_FAST_BIG_SELECTION_REVS = 60
ORBIT_FAST_MAX_RENDER_REVS = 24
ORBIT_FAST_MAX_POINTS_PER_REV = 800
ORBIT_REVOLUTION_COLORS = (
    "#b22222",
    "#006d77",
    "#1d4ed8",
    "#2f8f46",
    "#b45309",
    "#6d28d9",
    "#9f1239",
    "#0f766e",
)
ORBIT_RAW_LINE_COLOR = "#2a6fdd"
ORBIT_RAW_LINE_WIDTH = 1.2
ORBIT_3D_LINE_WIDTH = 1
ORBIT_REVOLUTION_LINE_WIDTH = 1.8
# Start marker in the orbit:
# `ORBIT_START_MARKER_SIZE` is currently only a general marker base value
# and has little influence on the drawn triangle geometry.
# `ORBIT_START_TRIANGLE_HEAD_LEN` controls the triangle length along the
# movement direction in pixels.
# `ORBIT_START_TRIANGLE_HEAD_WIDTH` controls the half width perpendicular to the
# movement direction in pixels.
# Adjust both values together for even size changes.
# Only `HEAD_LEN` makes the triangle longer/shorter; only `HEAD_WIDTH` makes it
# sharper or blunter.
ORBIT_START_MARKER_SIZE = 7
ORBIT_START_MARKER_PEN_COLOR = "#000000"
ORBIT_START_MARKER_PEN_WIDTH = 0.5
ORBIT_START_TRIANGLE_HEAD_LEN = 8
ORBIT_START_TRIANGLE_HEAD_WIDTH = 4
ORBIT_START_TRIANGLE_BRUSH_COLOR = "#111111"
ORBIT_START_TRIANGLE_LEGEND_COLOR = "#111111"
ORBIT_START_TRIANGLE_LEGEND_TEXT = "●"
ORBIT_END_MARKER_SIZE = 4
ORBIT_END_MARKER_PEN_COLOR = "#000000"
ORBIT_END_MARKER_PEN_WIDTH = 0.5
ORBIT_END_MARKER_LEGEND_COLOR = "#111111"
ORBIT_END_MARKER_LEGEND_TEXT = "■"
ORBIT_SELECTION_MARKER_SIZE = 7
ORBIT_SELECTION_MARKER_PEN_COLOR = "#000000"
ORBIT_SELECTION_MARKER_PEN_WIDTH = 0.5
ORBIT_SELECTION_START_MARKER_COLOR = "#d64545"
ORBIT_SELECTION_START_MARKER_LEGEND_COLOR = "#d64545"
ORBIT_SELECTION_START_MARKER_LEGEND_TEXT = "▲"
ORBIT_SELECTION_END_MARKER_COLOR = "#355cde"
ORBIT_SELECTION_END_MARKER_LEGEND_COLOR = "#355cde"
ORBIT_SELECTION_END_MARKER_LEGEND_TEXT = "◆"
ORBIT_SYNC_MARKER_COLOR = "#00a6a6"
ORBIT_SYNC_MARKER_PEN_COLOR = "#111111"
ORBIT_SYNC_MARKER_PEN_WIDTH = 0.9
ORBIT_SYNC_MARKER_SIZE = 10
ORBIT_AVG_LINE_COLOR = "#ff9d00"
ORBIT_AVG_LINE_WIDTH = 3
ORBIT_SMOOTH_LINE_COLOR = "#ff00ff"
ORBIT_SMOOTH_LINE_WIDTH = 2.0
ORBIT_CENTER_MARKER_COLOR = "#ff0000"
ORBIT_CENTER_MARKER_SIZE = 10
ORBIT_CENTER_MARKER_WIDTH = 1.5
ORBIT_CENTER_MARKER_LEGEND_COLOR = "#ff0000"
ORBIT_CENTER_MARKER_LEGEND_TEXT = "✕"
