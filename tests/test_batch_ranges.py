# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Batch-range construction regression tests."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from labeling_tool.core.data_utils import (
    _build_batch_ranges_from_angles,
    build_angle_batch_plan,
    build_tooth_frequency_profile_from_angles,
    calculate_angle_bisection_points,
    get_revolution_ranges_from_bisection,
    interpolate_tooth_frequency_profile,
    smooth_tooth_frequency_profile,
)


def _reference_revolution_start_batch_ranges(angles, revolutions):
    wrapped = np.asarray(angles, dtype=float).ravel()
    revolution_starts = []
    for index in range(len(wrapped) - 1):
        if wrapped[index + 1] < wrapped[index]:
            revolution_starts.append(index + 1)
    if not revolution_starts:
        return [], 0

    first_revolution_start = int(revolution_starts[0])
    try:
        revolutions_int = int(revolutions)
        is_integral = float(revolutions) == float(revolutions_int)
    except (TypeError, ValueError, OverflowError):
        revolutions_int = 0
        is_integral = False

    split_points = []
    if is_integral and revolutions_int > 0:
        split_points = revolution_starts[revolutions_int::revolutions_int]
    boundaries = [first_revolution_start, *split_points, len(wrapped)]
    ranges = [
        (int(start), int(end))
        for start, end in zip(boundaries[:-1], boundaries[1:])
        if end > start
    ]
    return ranges, first_revolution_start


def test_encoder_batch_ranges_include_final_signal_sample() -> None:
    angles = np.mod(np.arange(23, dtype=float) * 90.0, 360.0)

    ranges, data_cut_length = _build_batch_ranges_from_angles(
        angles,
        number_of_revolutions_per_batch=2,
    )

    assert data_cut_length == 4
    assert ranges[0][0] == data_cut_length
    assert ranges[-1][1] == len(angles)
    assert all(left[1] == right[0] for left, right in zip(ranges, ranges[1:]))
    assert sum(end - start for start, end in ranges) == len(angles) - data_cut_length


def test_vectorized_batch_ranges_match_legacy_edge_cases() -> None:
    angle_sets = (
        np.asarray([], dtype=float),
        np.asarray([1.0, 2.0, 3.0]),
        np.mod(np.arange(53, dtype=float) * 73.0, 360.0),
        np.asarray([350.0, 2.0, 20.0, np.nan, 340.0, 1.0, 5.0]),
    )
    for angles in angle_sets:
        for revolutions in (1, 2, 4, 2.0, 2.5, -1):
            assert _build_batch_ranges_from_angles(
                angles,
                number_of_revolutions_per_batch=revolutions,
            ) == _reference_revolution_start_batch_ranges(angles, revolutions)


def test_invalid_zero_batch_size_returns_one_safe_remainder_range() -> None:
    angles = np.mod(np.arange(53, dtype=float) * 73.0, 360.0)

    ranges, first_revolution_start = _build_batch_ranges_from_angles(
        angles,
        number_of_revolutions_per_batch=0,
    )

    assert ranges == [(first_revolution_start, len(angles))]


def test_encoder_batches_align_with_bisection_revolution_starts() -> None:
    angles = np.tile(np.arange(360, dtype=float), 10)

    ranges, data_cut_length = _build_batch_ranges_from_angles(
        angles,
        number_of_revolutions_per_batch=4,
    )
    bisection = calculate_angle_bisection_points(angles)

    assert data_cut_length == 360
    assert ranges[0] == (360, 1800)
    local_bisection = bisection[ranges[0][0] : ranges[0][1]]
    assert np.flatnonzero(local_bisection).tolist() == [0, 360, 720, 1080]

    document_revolutions = get_revolution_ranges_from_bisection(
        bisection,
        signal_length=len(angles),
        min_length=2,
        include_terminal=False,
    )
    local_render_revolutions = [
        (start - ranges[0][0], end - ranges[0][0])
        for start, end in document_revolutions
        if start >= ranges[0][0] and end <= ranges[0][1]
    ]
    assert local_render_revolutions == [
        (0, 360),
        (360, 720),
        (720, 1080),
        (1080, 1440),
    ]


def test_encoder_plan_splits_trailing_stationary_and_zero_padded_section() -> None:
    fs = 1_000.0
    rotating_samples = 4_000
    stationary_samples = 1_000
    padding_samples = 1_000
    rotating_encoder = np.arange(rotating_samples, dtype=float) * 3.6
    encoder = np.concatenate(
        (
            rotating_encoder,
            np.full(stationary_samples, rotating_encoder[-1]),
            np.zeros(padding_samples, dtype=float),
        )
    )
    data = np.column_stack((encoder, np.zeros((encoder.size, 3), dtype=float)))

    plan = build_angle_batch_plan(
        data,
        "Test Machine",
        "stopped.mat",
        fs,
        sensor_factor=1.0,
        number_of_revolutions_per_batch=4,
    )

    expected_stall_start = rotating_samples - 1
    assert plan["terminal_encoder_stall_start"] == expected_stall_start
    assert plan["batch_ranges"][-1] == (expected_stall_start, encoder.size)
    assert plan["batch_ranges"][-2][1] == expected_stall_start
    assert all(
        left[1] == right[0]
        for left, right in zip(plan["batch_ranges"], plan["batch_ranges"][1:])
    )

    profile = build_tooth_frequency_profile_from_angles(
        plan["wrapped_angles"],
        fs,
        num_teeth=3,
        terminal_stall_start_sample=plan["terminal_encoder_stall_start"],
    )
    smoothed_profile = smooth_tooth_frequency_profile(profile, smooth_revolutions=4)
    coast_down_midpoint = (
        float(smoothed_profile["center_samples"][-1]) + float(expected_stall_start)
    ) / 2.0
    rpm_values = interpolate_tooth_frequency_profile(
        smoothed_profile,
        "rotation_hz",
        np.asarray(
            [
                coast_down_midpoint,
                expected_stall_start - 1,
                expected_stall_start,
                encoder.size - 1,
            ],
            dtype=float,
        ),
        fs=fs,
        out_of_profile_hz=0.0,
    ) * 60.0

    assert profile["support_end_sample_exclusive"] == expected_stall_start
    assert profile["rev_ends"][-1] < rotating_samples + stationary_samples
    assert rpm_values[0] > rpm_values[1] > 0.0
    assert np.allclose(rpm_values[2:], 0.0)


def test_encoder_plan_does_not_split_continuously_rotating_tail() -> None:
    fs = 1_000.0
    encoder = np.arange(6_000, dtype=float) * 3.6
    data = np.column_stack((encoder, np.zeros((encoder.size, 3), dtype=float)))

    plan = build_angle_batch_plan(
        data,
        "Test Machine",
        "rotating.mat",
        fs,
        sensor_factor=1.0,
        number_of_revolutions_per_batch=4,
    )

    assert plan["terminal_encoder_stall_start"] is None
    assert plan["batch_ranges"][-1][1] == encoder.size


def test_encoder_plan_supports_decreasing_encoder_counts() -> None:
    fs = 1_000.0
    rotating_samples = 4_000
    rotating_encoder = -np.arange(rotating_samples, dtype=float) * 3.6
    encoder = np.concatenate(
        (
            rotating_encoder,
            np.full(1_000, rotating_encoder[-1]),
            np.zeros(1_000, dtype=float),
        )
    )
    data = np.column_stack((encoder, np.zeros((encoder.size, 3), dtype=float)))

    plan = build_angle_batch_plan(
        data,
        "Test Machine",
        "reverse.mat",
        fs,
        sensor_factor=1.0,
        number_of_revolutions_per_batch=4,
    )

    expected_stall_start = rotating_samples - 1
    assert plan["terminal_encoder_stall_start"] == expected_stall_start
    assert plan["batch_ranges"][-1] == (expected_stall_start, encoder.size)

    profile = build_tooth_frequency_profile_from_angles(
        plan["wrapped_angles"],
        fs,
        num_teeth=3,
        terminal_stall_start_sample=plan["terminal_encoder_stall_start"],
    )
    assert profile["rotation_hz"].size > 20
    assert np.all(profile["rotation_direction"] == -1)
    assert np.allclose(profile["rotation_hz"], 10.0, atol=1e-9)


def test_encoder_plan_preserves_reversal_before_terminal_stop() -> None:
    fs = 1_000.0
    step = 3.6
    forward_samples = 2_200
    reverse_samples = 1_800
    stationary_samples = 500
    padding_samples = 1_000
    forward_encoder = np.arange(forward_samples, dtype=float) * step
    reverse_encoder = forward_encoder[-1] - (
        np.arange(1, reverse_samples + 1, dtype=float) * step
    )
    encoder = np.concatenate(
        (
            forward_encoder,
            reverse_encoder,
            np.full(stationary_samples, reverse_encoder[-1]),
            np.zeros(padding_samples, dtype=float),
        )
    )
    data = np.column_stack((encoder, np.zeros((encoder.size, 3), dtype=float)))

    plan = build_angle_batch_plan(
        data,
        "Test Machine",
        "forward-reverse-stop.mat",
        fs,
        sensor_factor=1.0,
        number_of_revolutions_per_batch=4,
    )

    expected_stall_start = forward_samples + reverse_samples - 1
    assert plan["terminal_encoder_stall_start"] == expected_stall_start
    assert plan["batch_ranges"][-1] == (expected_stall_start, encoder.size)
    assert np.count_nonzero(plan["full_bisection"][expected_stall_start:]) == 0

    wrapped = np.asarray(plan["wrapped_angles"], dtype=float)
    reverse_revolution_starts = np.flatnonzero(np.diff(wrapped) > 180.0) + 1
    first_reverse_revolution = int(
        reverse_revolution_starts[reverse_revolution_starts >= forward_samples][0]
    )
    batch_boundaries = {
        int(boundary)
        for batch_range in plan["batch_ranges"]
        for boundary in batch_range
    }
    assert forward_samples in batch_boundaries
    assert first_reverse_revolution in batch_boundaries

    profile = build_tooth_frequency_profile_from_angles(
        wrapped,
        fs,
        num_teeth=3,
        terminal_stall_start_sample=plan["terminal_encoder_stall_start"],
    )
    assert np.any(profile["rotation_direction"] == 1)
    assert np.any(profile["rotation_direction"] == -1)
    assert np.allclose(profile["rotation_hz"], 10.0, atol=1e-9)
    assert np.max(profile["rev_lengths"]) < 101.0
    assert profile["direction_change_samples"].tolist() == [forward_samples]

    reversal_rpm = interpolate_tooth_frequency_profile(
        profile,
        "rotation_hz",
        np.asarray([forward_samples - 50, forward_samples, forward_samples + 50]),
        fs=fs,
        out_of_profile_hz=0.0,
    ) * 60.0
    assert reversal_rpm[0] > reversal_rpm[1]
    assert reversal_rpm[2] > reversal_rpm[1]
    assert reversal_rpm[1] == 0.0


def test_encoder_plan_does_not_treat_active_reversal_as_terminal_stall() -> None:
    fs = 1_000.0
    step = 3.6
    forward_encoder = np.arange(2_200, dtype=float) * step
    reverse_encoder = forward_encoder[-1] - (
        np.arange(1, 1_800 + 1, dtype=float) * step
    )
    encoder = np.concatenate((forward_encoder, reverse_encoder))
    data = np.column_stack((encoder, np.zeros((encoder.size, 3), dtype=float)))

    plan = build_angle_batch_plan(
        data,
        "Test Machine",
        "active-reversal.mat",
        fs,
        sensor_factor=1.0,
        number_of_revolutions_per_batch=4,
    )

    assert plan["terminal_encoder_stall_start"] is None
    assert plan["batch_ranges"][-1][1] == encoder.size


def test_vectorized_bisection_detects_crossings_across_block_boundary() -> None:
    angles = np.mod(np.arange(1_000_007, dtype=float) * 17.3, 360.0)
    angles[500_000] = np.nan
    expected = np.zeros(angles.size, dtype=int)
    angle_differences = np.diff(angles)
    expected[np.flatnonzero(np.abs(angle_differences) > 180.0) + 1] = 1

    assert np.array_equal(calculate_angle_bisection_points(angles), expected)


def test_vectorized_frequency_profile_matches_scalar_wrap_interpolation() -> None:
    fs = 50_000.0
    angles = np.mod(np.arange(25_000, dtype=float) * 0.37, 360.0)
    scalar_wraps = []
    for index in range(angles.size - 1):
        current = float(angles[index])
        following = float(angles[index + 1])
        if following >= current:
            continue
        span = following + 360.0 - current
        fraction = 1.0 if span <= 1e-12 else np.clip((360.0 - current) / span, 0.0, 1.0)
        scalar_wraps.append(float(index) + float(fraction))

    profile = build_tooth_frequency_profile_from_angles(angles, fs, num_teeth=4)

    assert np.allclose(profile["wrap_samples"], scalar_wraps)
    assert np.all(profile["wrap_directions"] == 1)
    assert np.all(profile["rotation_direction"] == 1)
    assert np.allclose(profile["rev_lengths"], np.diff(scalar_wraps))
