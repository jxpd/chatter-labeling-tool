# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Performance and selection helpers for the native Qt UI."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Callable

from labeling_tool.runtime_config import get_runtime_value
from labeling_tool.ui.debug import qt_debug


QT_TIMING_ENABLED_KEY = "qt_timing_enabled"
QT_TIMING_ENABLED_ENV = "LABEL_TOOL_QT_TIMING"
QT_TIMING_STATUS_THRESHOLD_KEY = "qt_timing_status_threshold_ms"
QT_TIMING_STATUS_THRESHOLD_ENV = "LABEL_TOOL_QT_TIMING_STATUS_THRESHOLD_MS"
SELECTION_WARNING_SAMPLE_LIMIT_KEY = "qt_selection_warning_sample_limit"
SELECTION_WARNING_SAMPLE_LIMIT_ENV = "LABEL_TOOL_QT_SELECTION_WARNING_SAMPLE_LIMIT"
SELECTION_WARNING_POINT_LIMIT_KEY = "qt_selection_warning_point_limit"
SELECTION_WARNING_POINT_LIMIT_ENV = "LABEL_TOOL_QT_SELECTION_WARNING_POINT_LIMIT"
DETAIL_DEFER_SAMPLE_LIMIT_KEY = "qt_detail_defer_sample_limit"
DETAIL_DEFER_SAMPLE_LIMIT_ENV = "LABEL_TOOL_QT_DETAIL_DEFER_SAMPLE_LIMIT"
DETAIL_DEFER_POINT_LIMIT_KEY = "qt_detail_defer_point_limit"
DETAIL_DEFER_POINT_LIMIT_ENV = "LABEL_TOOL_QT_DETAIL_DEFER_POINT_LIMIT"
DETAIL_DEFER_HIGH_FS_THRESHOLD_KEY = "qt_detail_defer_high_fs_threshold_hz"
DETAIL_DEFER_HIGH_FS_THRESHOLD_ENV = "LABEL_TOOL_QT_DETAIL_DEFER_HIGH_FS_THRESHOLD_HZ"
DETAIL_DEFER_HIGH_FS_DURATION_KEY = "qt_detail_defer_high_fs_duration_s"
DETAIL_DEFER_HIGH_FS_DURATION_ENV = "LABEL_TOOL_QT_DETAIL_DEFER_HIGH_FS_DURATION_S"

DEFAULT_QT_TIMING_ENABLED = True
DEFAULT_QT_TIMING_STATUS_THRESHOLD_MS = 175.0
DEFAULT_SELECTION_WARNING_SAMPLE_LIMIT = 400_000
DEFAULT_SELECTION_WARNING_POINT_LIMIT = 1_500_000
DEFAULT_DETAIL_DEFER_SAMPLE_LIMIT = 200_000
DEFAULT_DETAIL_DEFER_POINT_LIMIT = 800_000
DEFAULT_DETAIL_DEFER_HIGH_FS_THRESHOLD_HZ = 20_000.0
DEFAULT_DETAIL_DEFER_HIGH_FS_DURATION_S = 3.0


def _coerce_bool(value, default: bool) -> bool:
    if value in (None, ""):
        return bool(default)
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on", "yes"}


def _coerce_float(value, default: float, *, minimum: float) -> float:
    try:
        parsed = float(value)
    except Exception:
        parsed = float(default)
    return max(float(minimum), float(parsed))


def _coerce_int(value, default: int, *, minimum: int) -> int:
    try:
        parsed = int(value)
    except Exception:
        parsed = int(default)
    return max(int(minimum), int(parsed))


def get_qt_timing_enabled() -> bool:
    return _coerce_bool(
        get_runtime_value(
            QT_TIMING_ENABLED_KEY,
            env=QT_TIMING_ENABLED_ENV,
            default=DEFAULT_QT_TIMING_ENABLED,
        ),
        DEFAULT_QT_TIMING_ENABLED,
    )


def get_qt_timing_status_threshold_ms() -> float:
    return _coerce_float(
        get_runtime_value(
            QT_TIMING_STATUS_THRESHOLD_KEY,
            env=QT_TIMING_STATUS_THRESHOLD_ENV,
            default=DEFAULT_QT_TIMING_STATUS_THRESHOLD_MS,
        ),
        DEFAULT_QT_TIMING_STATUS_THRESHOLD_MS,
        minimum=0.0,
    )


def get_selection_warning_sample_limit() -> int:
    return _coerce_int(
        get_runtime_value(
            SELECTION_WARNING_SAMPLE_LIMIT_KEY,
            env=SELECTION_WARNING_SAMPLE_LIMIT_ENV,
            default=DEFAULT_SELECTION_WARNING_SAMPLE_LIMIT,
        ),
        DEFAULT_SELECTION_WARNING_SAMPLE_LIMIT,
        minimum=1,
    )


def get_selection_warning_point_limit() -> int:
    return _coerce_int(
        get_runtime_value(
            SELECTION_WARNING_POINT_LIMIT_KEY,
            env=SELECTION_WARNING_POINT_LIMIT_ENV,
            default=DEFAULT_SELECTION_WARNING_POINT_LIMIT,
        ),
        DEFAULT_SELECTION_WARNING_POINT_LIMIT,
        minimum=1,
    )


def get_detail_defer_sample_limit() -> int:
    return _coerce_int(
        get_runtime_value(
            DETAIL_DEFER_SAMPLE_LIMIT_KEY,
            env=DETAIL_DEFER_SAMPLE_LIMIT_ENV,
            default=DEFAULT_DETAIL_DEFER_SAMPLE_LIMIT,
        ),
        DEFAULT_DETAIL_DEFER_SAMPLE_LIMIT,
        minimum=1,
    )


def get_detail_defer_point_limit() -> int:
    return _coerce_int(
        get_runtime_value(
            DETAIL_DEFER_POINT_LIMIT_KEY,
            env=DETAIL_DEFER_POINT_LIMIT_ENV,
            default=DEFAULT_DETAIL_DEFER_POINT_LIMIT,
        ),
        DEFAULT_DETAIL_DEFER_POINT_LIMIT,
        minimum=1,
    )


def get_detail_defer_high_fs_threshold_hz() -> float:
    return _coerce_float(
        get_runtime_value(
            DETAIL_DEFER_HIGH_FS_THRESHOLD_KEY,
            env=DETAIL_DEFER_HIGH_FS_THRESHOLD_ENV,
            default=DEFAULT_DETAIL_DEFER_HIGH_FS_THRESHOLD_HZ,
        ),
        DEFAULT_DETAIL_DEFER_HIGH_FS_THRESHOLD_HZ,
        minimum=0.0,
    )


def get_detail_defer_high_fs_duration_s() -> float:
    return _coerce_float(
        get_runtime_value(
            DETAIL_DEFER_HIGH_FS_DURATION_KEY,
            env=DETAIL_DEFER_HIGH_FS_DURATION_ENV,
            default=DEFAULT_DETAIL_DEFER_HIGH_FS_DURATION_S,
        ),
        DEFAULT_DETAIL_DEFER_HIGH_FS_DURATION_S,
        minimum=0.0,
    )


def format_count(value: int) -> str:
    return f"{int(max(0, value)):,}".replace(",", ".")


def format_elapsed_ms(elapsed_ms: float) -> str:
    elapsed_ms = max(0.0, float(elapsed_ms))
    if elapsed_ms >= 1000.0:
        return f"{elapsed_ms / 1000.0:.2f} s"
    if elapsed_ms >= 100.0:
        return f"{elapsed_ms:.0f} ms"
    return f"{elapsed_ms:.1f} ms"


def format_duration_s(duration_s: float) -> str:
    duration_s = max(0.0, float(duration_s))
    if duration_s >= 60.0:
        minutes = int(duration_s // 60.0)
        seconds = duration_s - (minutes * 60.0)
        return f"{minutes:d} min {seconds:.1f} s"
    if duration_s >= 1.0:
        return f"{duration_s:.2f} s"
    return f"{duration_s * 1000.0:.0f} ms"


def format_timing_message(label: str, elapsed_ms: float, *, detail: str | None = None) -> str:
    message = f"{label} took {format_elapsed_ms(elapsed_ms)}"
    if detail:
        return f"{message} | {detail}"
    return message


@dataclass(frozen=True)
class SelectionLoadEstimate:
    sample_count: int
    estimated_points: int
    duration_s: float


def build_selection_load_estimate(
    sample_count: int,
    *,
    fs: float,
    plot_factor: int,
) -> SelectionLoadEstimate:
    normalized_samples = max(0, int(sample_count))
    normalized_plot_factor = max(1, int(plot_factor))
    normalized_fs = float(fs) if fs not in (None, 0) else 0.0
    duration_s = (normalized_samples / normalized_fs) if normalized_fs > 0.0 else 0.0
    estimated_points = max(normalized_samples, normalized_samples * normalized_plot_factor)
    return SelectionLoadEstimate(
        sample_count=normalized_samples,
        estimated_points=int(estimated_points),
        duration_s=float(duration_s),
    )


def selection_requires_confirmation(estimate: SelectionLoadEstimate) -> bool:
    return bool(
        estimate.sample_count >= get_selection_warning_sample_limit()
        or estimate.estimated_points >= get_selection_warning_point_limit()
    )


def should_defer_detail_refresh(
    estimate: SelectionLoadEstimate,
    *,
    fs: float,
) -> bool:
    normalized_fs = max(0.0, float(fs or 0.0))
    if estimate.sample_count >= get_detail_defer_sample_limit():
        return True
    if estimate.estimated_points >= get_detail_defer_point_limit():
        return True
    return bool(
        normalized_fs >= get_detail_defer_high_fs_threshold_hz()
        and estimate.duration_s >= get_detail_defer_high_fs_duration_s()
    )


def build_selection_warning_text(
    *,
    context_label: str,
    estimate: SelectionLoadEstimate,
) -> str:
    return (
        f"Context: {context_label}\n"
        f"Samples: {format_count(estimate.sample_count)}\n"
        f"Estimated plot data points: {format_count(estimate.estimated_points)}\n"
        f"Signal duration: {format_duration_s(estimate.duration_s)}\n\n"
        "The selection is unusually large and may briefly block the UI.\n"
        "Continue anyway?"
    )


class UiOperationTimer:
    """Small context manager for runtime measurements in the Qt UI."""

    def __init__(
        self,
        label: str,
        *,
        detail: str | None = None,
        status_sink: Callable[[str], None] | None = None,
        report_to_status: bool = False,
        status_threshold_ms: float | None = None,
        debug_category: str = "perf",
    ) -> None:
        self.label = str(label or "").strip() or "Qt-Operation"
        self.detail = str(detail).strip() if detail else None
        self.status_sink = status_sink
        self.report_to_status = bool(report_to_status)
        self.status_threshold_ms = (
            get_qt_timing_status_threshold_ms()
            if status_threshold_ms is None
            else max(0.0, float(status_threshold_ms))
        )
        self.debug_category = str(debug_category or "perf")
        self.elapsed_ms = 0.0
        self._started_at = 0.0

    def __enter__(self) -> UiOperationTimer:
        self._started_at = time.perf_counter()
        return self

    def __exit__(self, exc_type, _exc, _tb) -> bool:
        self.elapsed_ms = max(0.0, (time.perf_counter() - self._started_at) * 1000.0)
        message = format_timing_message(self.label, self.elapsed_ms, detail=self.detail)
        if exc_type is not None:
            message = f"{message} | Errors: {exc_type.__name__}"
        qt_debug(self.debug_category, message)
        if (
            exc_type is None
            and self.report_to_status
            and self.status_sink is not None
            and get_qt_timing_enabled()
            and self.elapsed_ms >= self.status_threshold_ms
        ):
            self.status_sink(message)
        return False
