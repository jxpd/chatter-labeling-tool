# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Regression tests for compact, batched harmonic-guide rendering."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

PROJECT_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from PySide6 import QtWidgets

from labeling_tool.services.frequency_guide_service import (
    build_frequency_axis_guides,
    build_spectrogram_guides,
)
from labeling_tool.ui.widgets.fft_widget import FFTWidget
from labeling_tool.ui.widgets.harmonic_guide_layer import (
    BatchedAxisGuideItem,
    MAX_HARMONIC_LABELS_PER_GROUP,
    build_batched_track_geometry,
)
from labeling_tool.ui.widgets.spectrogram_widget import (
    SpectrogramWidget,
)


def _app() -> QtWidgets.QApplication:
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _dynamic_profile(*, count: int = 1_000, rotation_hz: float = 25.0) -> dict:
    rotation = rotation_hz + 0.5 * np.sin(np.linspace(0.0, 12.0, count))
    return {
        "center_samples": np.arange(count, dtype=int),
        "center_times_s": np.linspace(0.0, count / rotation_hz, count),
        "rotation_hz": rotation,
        "tooth_hz": rotation * 4.0,
        "smoothing_window_revolutions": 5,
    }


def _group_by_state_key(result: dict) -> dict[str, dict]:
    return {
        str(group.get("state_key")): group
        for group in result.get("groups", [])
    }


def test_dynamic_fft_guide_statistics_are_scaled_from_base_profile() -> None:
    profile = _dynamic_profile(count=80, rotation_hz=50.0)
    result = build_frequency_axis_guides(
        profile,
        rpm=3_000.0,
        num_teeth=4,
        start=0,
        end=80,
        total_samples=80,
        max_freq=2_500.0,
    )
    groups = _group_by_state_key(result)
    third_harmonic = groups["fft_spindle_multiples"]["guides"][1]
    base = np.asarray(profile["rotation_hz"], dtype=float)

    assert third_harmonic["label"] == "3x"
    assert np.isclose(third_harmonic["low"], np.min(base) * 3.0)
    assert np.isclose(third_harmonic["high"], np.max(base) * 3.0)
    assert np.isclose(third_harmonic["center"], np.median(base) * 3.0)


def test_spectrogram_guide_service_keeps_one_compact_base_profile() -> None:
    profile = _dynamic_profile(count=2_000, rotation_hz=25.0)
    result = build_spectrogram_guides(
        profile,
        rpm=1_500.0,
        num_teeth=4,
        max_freq=25_000.0,
        visible_time_range=(0.0, 20.0),
    )
    groups = _group_by_state_key(result)
    spindle_multiples = groups["spectrogram_spindle_multiples"]
    batch = spindle_multiples["track_batch"]

    assert "tracks" not in spindle_multiples
    assert batch["base_freqs"] is profile["rotation_hz"]
    assert batch["times"] is profile["center_times_s"]
    assert int(batch["orders"][0]) == 2
    assert int(batch["orders"][-1]) > 900


def test_spectrogram_geometry_draws_every_visible_harmonic_order() -> None:
    result = build_spectrogram_guides(
        None,
        rpm=1_500.0,
        num_teeth=4,
        max_freq=25_000.0,
        visible_time_range=(0.0, 10.0),
    )
    group = _group_by_state_key(result)["spectrogram_spindle_multiples"]
    expected_orders = np.asarray(group["track_batch"]["orders"], dtype=int)

    x_values, y_values, labels = build_batched_track_geometry(
        group,
        start_s=0.0,
        end_s=10.0,
        max_freq_hz=25_000.0,
        target_points=800,
        visible_frequency_range=(0.0, 25_000.0),
        label_side="left",
    )

    assert np.count_nonzero(np.isnan(x_values)) == expected_orders.size
    assert np.unique(y_values[np.isfinite(y_values)]).size == expected_orders.size
    assert np.isclose(np.nanmin(y_values), 50.0)
    assert np.isclose(np.nanmax(y_values), 25_000.0)
    assert labels
    assert all(label.anchor == (0.0, 0.5) for label in labels)
    assert all(np.isclose(label.y, int(label.text.removesuffix("x")) * 25.0) for label in labels)


def test_dynamic_spectrogram_labels_stay_on_visible_track_points() -> None:
    result = build_spectrogram_guides(
        _dynamic_profile(count=1_000, rotation_hz=25.0),
        rpm=1_500.0,
        num_teeth=4,
        max_freq=2_500.0,
        visible_time_range=(5.0, 10.0),
    )
    group = _group_by_state_key(result)["spectrogram_spindle_multiples"]

    for label_side, expected_anchor in (("left", (0.0, 0.5)), ("right", (1.0, 0.5))):
        x_values, y_values, labels = build_batched_track_geometry(
            group,
            start_s=5.0,
            end_s=10.0,
            max_freq_hz=2_500.0,
            target_points=400,
            visible_frequency_range=(0.0, 2_500.0),
            label_side=label_side,
        )
        track_points = {
            (round(float(x), 8), round(float(y), 8))
            for x, y in zip(x_values, y_values, strict=True)
            if np.isfinite(x) and np.isfinite(y)
        }

        assert labels
        assert all(5.0 <= label.x <= 10.0 for label in labels)
        assert all(label.anchor == expected_anchor for label in labels)
        assert all(
            (round(float(label.x), 8), round(float(label.y), 8)) in track_points
            for label in labels
        )


class _GuideDocument:
    def __init__(self) -> None:
        self.fs = 50_000.0
        self.rpm = 1_500.0
        self.num_teeth = 4
        self.signal_x = np.random.default_rng(4).normal(size=2_000)
        self.total_duration_s = 40.0
        self.tooth_frequency_profile = None
        self.smoothed_tooth_frequency_profile = _dynamic_profile(
            count=len(self.signal_x),
            rotation_hz=25.0,
        )
        self.metadata = {"machine": "Unknown"}
        self.batch_plan = {}

    def get_axis_signal(self, axis: str):
        return self.signal_x if str(axis).lower() == "x" else None


def _enable_all_harmonic_groups(plot, prefix: str) -> None:
    plot._legend_checked_state.update(
        {
            f"{prefix}_spindle_base": True,
            f"{prefix}_spindle_multiples": True,
            f"{prefix}_tooth_base": True,
            f"{prefix}_tooth_multiples": True,
        }
    )


def test_spectrogram_batches_and_reuses_harmonic_groups() -> None:
    app = _app()
    document = _GuideDocument()
    widget = SpectrogramWidget()
    widget.resize(900, 500)
    widget.set_document(document, refresh=False)
    widget.plot.setXRange(0.0, document.total_duration_s, padding=0.0)
    widget.plot.setYRange(0.0, document.fs / 2.0, padding=0.0)
    _enable_all_harmonic_groups(widget.plot, "spectrogram")

    widget._draw_frequency_guides(0.0, document.total_duration_s)
    app.processEvents()
    first_geometry_ids = {
        state_key: id(layer.geometry_item)
        for state_key, layer in widget._frequency_guide_layers.items()
    }
    first_scene_item_count = len(widget.plot.scene().items())

    widget._draw_frequency_guides(0.0, document.total_duration_s)
    app.processEvents()

    assert len(widget._frequency_guide_layers) == 4
    assert {
        state_key: id(layer.geometry_item)
        for state_key, layer in widget._frequency_guide_layers.items()
    } == first_geometry_ids
    assert len(widget.plot.scene().items()) == first_scene_item_count
    assert first_scene_item_count < 160
    assert sum(
        layer._active_label_count for layer in widget._frequency_guide_layers.values()
    ) <= 4 * MAX_HARMONIC_LABELS_PER_GROUP
    widget.close()


def test_fft_prerenders_and_reuses_one_axis_item_per_harmonic_group(monkeypatch) -> None:
    app = _app()
    document = _GuideDocument()
    widget = FFTWidget()
    widget.resize(900, 500)
    _enable_all_harmonic_groups(widget, "fft")

    widget.update_plot(
        document,
        "x",
        (0, len(document.signal_x)),
        fft_domain="acceleration",
        fft_scale="linear",
    )
    app.processEvents()
    first_geometry_ids = {
        state_key: id(layer.geometry_item)
        for state_key, layer in widget._frequency_guide_layers.items()
    }

    widget.update_plot(
        document,
        "x",
        (0, len(document.signal_x)),
        fft_domain="acceleration",
        fft_scale="linear",
    )
    app.processEvents()

    assert len(widget._frequency_guide_layers) == 4
    assert all(
        isinstance(layer.geometry_item, BatchedAxisGuideItem)
        for layer in widget._frequency_guide_layers.values()
    )
    assert {
        state_key: id(layer.geometry_item)
        for state_key, layer in widget._frequency_guide_layers.items()
    } == first_geometry_ids
    assert len(widget.scene().items()) < 160
    assert sum(
        layer._active_label_count for layer in widget._frequency_guide_layers.values()
    ) <= 4 * (MAX_HARMONIC_LABELS_PER_GROUP + 1)
    widget.close()
