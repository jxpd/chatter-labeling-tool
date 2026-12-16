# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Tests for the learned run-time estimate shown during training."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from labeling_tool.ml import run_time_estimation as rte  # noqa: E402


@pytest.fixture(autouse=True)
def _isolated_store(monkeypatch):
    """Keep the tests off the user's real calibration file."""

    store: dict = {}
    monkeypatch.setattr(rte, "_store", lambda: dict(store))
    monkeypatch.setattr(
        rte,
        "save_config_json",
        lambda _name, payload: store.update(payload),
    )
    return store


def test_estimates_start_from_defaults_before_any_run(_isolated_store) -> None:
    seconds = rte.estimate_total_seconds("Example Mill One", 100_000)

    assert seconds > 0.0
    # Defaults plus margin, not a wild guess.
    assert 200.0 < seconds < 1_000.0


def test_a_recorded_run_replaces_the_default(_isolated_store) -> None:
    rte.record_phase_duration(
        "Example Mill One",
        rte.PHASE_EXTRACTION,
        seconds=600.0,
        windows=400_000,
    )
    rates = rte.load_machine_rates("Example Mill One")

    assert rates[rte.PHASE_EXTRACTION] == pytest.approx(600.0 / 400_000)
    assert _isolated_store["example_mill_one"]["runs_recorded"] == 1


def test_a_single_slow_run_moves_the_rate_only_partly(_isolated_store) -> None:
    """One loaded machine must not distort every later estimate."""

    for _ in range(1):
        rte.record_phase_duration(
            "Example Mill One",
            rte.PHASE_EXTRACTION,
            seconds=400.0,
            windows=400_000,
        )
    first = rte.load_machine_rates("Example Mill One")[rte.PHASE_EXTRACTION]
    rte.record_phase_duration(
        "Example Mill One",
        rte.PHASE_EXTRACTION,
        seconds=4_000.0,
        windows=400_000,
    )
    second = rte.load_machine_rates("Example Mill One")[rte.PHASE_EXTRACTION]

    assert first < second < 10.0 * first


def test_machines_are_calibrated_separately(_isolated_store) -> None:
    rte.record_phase_duration(
        "Example Mill One",
        rte.PHASE_EXTRACTION,
        seconds=400.0,
        windows=400_000,
    )

    assert rte.load_machine_rates("Example Mill Three")[rte.PHASE_EXTRACTION] == (
        rte._DEFAULT_RATES[rte.PHASE_EXTRACTION]
    )


def test_equal_public_aliases_are_calibrated_per_project(
    _isolated_store,
) -> None:
    rte.record_phase_duration(
        "Machine A",
        rte.PHASE_EXTRACTION,
        seconds=400.0,
        windows=400_000,
        project_key="Public Benchmark",
    )

    scoped = rte.load_machine_rates("public-benchmark/machine_a")
    other_project = rte.load_machine_rates(
        "Machine A",
        project_key="Other Benchmark",
    )

    assert scoped[rte.PHASE_EXTRACTION] == pytest.approx(400.0 / 400_000)
    assert other_project[rte.PHASE_EXTRACTION] == (
        rte._DEFAULT_RATES[rte.PHASE_EXTRACTION]
    )
    assert "public-benchmark/machine_a" in _isolated_store


def test_estimates_are_conservative(_isolated_store) -> None:
    """An announced time must not undercut the measured one."""

    windows = 400_000
    rte.record_phase_duration(
        "Example Mill One", rte.PHASE_EXTRACTION, seconds=580.0, windows=windows
    )
    rte.record_phase_duration(
        "Example Mill One", rte.PHASE_MODELLING, seconds=530.0, windows=windows
    )

    announced = rte.estimate_total_seconds("Example Mill One", windows)

    assert announced > 580.0 + 530.0
    assert announced == pytest.approx((580.0 + 530.0) * rte.CONSERVATIVE_MARGIN)


def test_remaining_time_uses_the_speed_of_the_current_run(_isolated_store) -> None:
    """A machine that is slower today must not keep promising yesterday's time."""

    rte.record_phase_duration(
        "Example Mill One", rte.PHASE_EXTRACTION, seconds=100.0, windows=100_000
    )
    slow = rte.estimate_remaining_seconds(
        "Example Mill One",
        windows_done=10_000,
        expected_windows=100_000,
        extraction_seconds_so_far=100.0,  # ten times the recorded rate
    )
    normal = rte.estimate_remaining_seconds(
        "Example Mill One",
        windows_done=10_000,
        expected_windows=100_000,
        extraction_seconds_so_far=10.0,
    )

    assert slow > normal


def test_finished_extraction_leaves_only_the_modelling_phase(
    _isolated_store,
) -> None:
    remaining = rte.estimate_remaining_seconds(
        "Example Mill One",
        windows_done=100_000,
        expected_windows=100_000,
        extraction_seconds_so_far=150.0,
        extraction_finished=True,
    )

    assert remaining == pytest.approx(
        rte._DEFAULT_RATES[rte.PHASE_MODELLING] * 100_000 * rte.CONSERVATIVE_MARGIN
    )


@pytest.mark.parametrize(
    "seconds,expected",
    [
        (0.0, "1s"),
        (45.0, "45s"),
        (61.0, "2 min"),
        (600.0, "10 min"),
        (5_400.0, "1 h 30 min"),
        (None, "unknown"),
    ],
)
def test_durations_are_rounded_up_for_reading(seconds, expected) -> None:
    assert rte.format_duration(seconds) == expected
