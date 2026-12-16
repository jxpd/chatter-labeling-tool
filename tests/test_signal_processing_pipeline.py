# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Tests for the configurable ``apply_signal_processing`` pipeline.

The key guarantee is that the standard position spec reproduces the historical
hardcoded acceleration->position chain (the former ``process_signal``) exactly,
so collapsing every caller onto ``apply_signal_processing`` causes no behavioural
change to orbit display or to metric/ML features.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import cumulative_trapezoid
from scipy.signal import detrend

PROJECT_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from labeling_tool.core.signal_processing import (
    DETREND_TYPE_OPTIONS,
    FILTER_TYPE_OPTIONS,
    INTEGRATION_METHOD_OPTIONS,
    STANDARD_POSITION_PIPELINE_SPEC,
    apply_signal_processing,
    apply_signal_processing_domains,
    apply_signal_processing_to_domain,
    describe_pipeline_step,
    highpass_filter,
    orbit_correction_flags,
    position_pipeline_spec,
)


def _reference_standard_pipeline(acc, fs, cutoff_freq=0):
    """Frozen copy of the historical ``process_signal`` chain.

    The standard spec must keep reproducing this exactly; if someone changes the
    spec or the op implementations, these tests fail loudly.
    """
    dt = 1 / fs
    acc = detrend(acc, type="constant")
    vel = cumulative_trapezoid(acc, dx=dt, initial=0)
    vel = detrend(vel, type="linear")
    vel = detrend(vel, type="constant")
    pos = cumulative_trapezoid(vel, dx=dt, initial=0)
    pos = detrend(pos, type="linear")
    pos = detrend(pos, type="constant")
    if cutoff_freq > 0:
        pos = highpass_filter(pos, cutoff_freq, fs, order=6)
    pos = detrend(pos, type="linear")
    return pos


def _make_signal(n: int = 4096, fs: float = 5120.0) -> np.ndarray:
    """A non-trivial signal with DC offset, drift, tones, and noise."""
    t = np.arange(n) / fs
    rng = np.random.default_rng(42)
    return (
        np.sin(2.0 * np.pi * 120.0 * t)
        + 0.5 * np.sin(2.0 * np.pi * 300.0 * t)
        + 0.2 * rng.standard_normal(n)
        + 3.0                      # DC offset
        + 0.001 * np.arange(n)     # linear drift
    )


def test_standard_spec_matches_reference_pipeline() -> None:
    fs = 5120.0
    signal = _make_signal(fs=fs)
    expected = _reference_standard_pipeline(signal, fs, cutoff_freq=0)
    actual = apply_signal_processing(signal, fs, STANDARD_POSITION_PIPELINE_SPEC)
    np.testing.assert_array_equal(actual, expected)


def test_default_spec_is_the_standard_pipeline() -> None:
    """Calling without a spec applies the standard position pipeline."""
    fs = 5120.0
    signal = _make_signal(fs=fs)
    expected = _reference_standard_pipeline(signal, fs, cutoff_freq=0)
    actual = apply_signal_processing(signal, fs)
    np.testing.assert_array_equal(actual, expected)


def test_standard_spec_has_disabled_filters_before_each_integration_and_after_position() -> None:
    spec = position_pipeline_spec()
    filter_indices = [
        index for index, step in enumerate(spec)
        if str(step.get("op", "")).lower() == "filter"
    ]

    assert filter_indices == [1, 5, 9]
    assert [bool(spec[index].get("enabled", True)) for index in filter_indices] == [False, False, False]


@pytest.mark.parametrize("cutoff_hz", [10.0, 50.0, 200.0])
def test_position_spec_with_cutoff_matches_reference(cutoff_hz: float) -> None:
    fs = 5120.0
    signal = _make_signal(fs=fs)
    expected = _reference_standard_pipeline(signal, fs, cutoff_freq=cutoff_hz)
    actual = apply_signal_processing(signal, fs, position_pipeline_spec(cutoff_hz=cutoff_hz))
    np.testing.assert_array_equal(actual, expected)


def test_input_is_not_mutated() -> None:
    fs = 5120.0
    signal = _make_signal(fs=fs)
    original = signal.copy()
    apply_signal_processing(signal, fs)
    np.testing.assert_array_equal(signal, original)


def test_pipeline_preserves_sample_count() -> None:
    fs = 5120.0
    signal = _make_signal(fs=fs)
    out = apply_signal_processing(signal, fs, position_pipeline_spec(cutoff_hz=50.0))
    assert out.shape == (signal.size,)


def test_disabled_step_is_skipped() -> None:
    fs = 5120.0
    signal = _make_signal(fs=fs)
    detrend_only = apply_signal_processing(
        signal, fs, [{"op": "detrend", "params": {"type": "constant"}}]
    )
    with_disabled_integrate = apply_signal_processing(
        signal,
        fs,
        [
            {"op": "detrend", "params": {"type": "constant"}},
            {"op": "integrate", "params": {"method": "trapezoidal"}, "enabled": False},
        ],
    )
    np.testing.assert_array_equal(detrend_only, with_disabled_integrate)


def test_unknown_op_raises() -> None:
    with pytest.raises(ValueError):
        apply_signal_processing(np.zeros(16), 5120.0, [{"op": "bogus"}])


def test_unknown_detrend_type_raises() -> None:
    with pytest.raises(ValueError):
        apply_signal_processing(
            np.zeros(16), 5120.0, [{"op": "detrend", "params": {"type": "cubic"}}]
        )


def test_empty_signal_returns_empty() -> None:
    out = apply_signal_processing(np.zeros(0), 5120.0)
    assert out.size == 0


def test_orbit_correction_nodes_are_noops_for_the_1d_chain() -> None:
    signal = _make_signal()
    base = apply_signal_processing(signal, 5120.0, [{"op": "detrend", "params": {"type": "linear"}}])
    with_corrections = apply_signal_processing(
        signal,
        5120.0,
        [
            {"op": "detrend", "params": {"type": "linear"}},
            {"op": "periodic_regression", "enabled": True},
            {"op": "center_correction", "enabled": True},
        ],
    )
    np.testing.assert_array_equal(base, with_corrections)


def test_orbit_correction_flags() -> None:
    # The standard spec enables both corrections.
    assert orbit_correction_flags(position_pipeline_spec()) == {
        "periodic_regression": True,
        "center_correction": True,
    }
    # Disabled nodes are reported; absent nodes default to True (orbit's old behaviour).
    assert orbit_correction_flags([{"op": "periodic_regression", "enabled": False}]) == {
        "periodic_regression": False,
        "center_correction": True,
    }


def test_describe_orbit_correction_nodes() -> None:
    assert describe_pipeline_step({"op": "periodic_regression", "enabled": True}) == "Periodic regression"
    assert (
        describe_pipeline_step({"op": "center_correction", "enabled": False})
        == "Center-point correction - off"
    )


def test_domains_split_at_integrations() -> None:
    fs = 5120.0
    signal = _make_signal(fs=fs)
    domains = apply_signal_processing_domains(signal, fs, position_pipeline_spec())
    # The standard chain has two integrations -> three domains.
    assert list(domains.keys()) == ["acceleration", "velocity", "position"]
    # "acceleration" is the input after the leading detrend, before any integral.
    expected_acc = detrend(signal, type="constant")
    np.testing.assert_array_equal(domains["acceleration"], expected_acc)
    # The final domain equals the full pipeline output.
    np.testing.assert_array_equal(domains["position"], apply_signal_processing(signal, fs))


def test_target_domain_stops_before_later_invalid_steps() -> None:
    fs = 5120.0
    signal = _make_signal(fs=fs)
    spec = [
        {"op": "detrend", "params": {"type": "constant"}},
        {"op": "integrate", "params": {"method": "trapezoidal"}},
        {"op": "detrend", "params": {"type": "linear"}},
        {"op": "integrate", "params": {"method": "trapezoidal"}},
        {"op": "filter", "params": {"btype": "bandpass", "cutoff_hz": 500.0, "cutoff_hi_hz": 50.0}},
    ]

    velocity = apply_signal_processing_to_domain(signal, fs, "velocity", spec)
    domains = apply_signal_processing_domains(signal, fs, spec[:4])

    assert velocity is not None
    np.testing.assert_array_equal(velocity, domains["velocity"])
    with pytest.raises(ValueError):
        apply_signal_processing(signal, fs, spec)


def test_target_domain_is_none_when_pipeline_does_not_produce_it() -> None:
    fs = 5120.0
    signal = _make_signal(fs=fs)
    one_integration_spec = [
        {"op": "detrend", "params": {"type": "constant"}},
        {"op": "integrate", "params": {"method": "trapezoidal"}},
    ]

    assert apply_signal_processing_to_domain(signal, fs, "velocity", one_integration_spec) is not None
    assert apply_signal_processing_to_domain(signal, fs, "position", one_integration_spec) is None


def test_domains_without_integration_has_only_acceleration() -> None:
    signal = _make_signal()
    domains = apply_signal_processing_domains(
        signal, 5120.0, [{"op": "detrend", "params": {"type": "linear"}}]
    )
    assert list(domains.keys()) == ["acceleration"]


def test_frequency_integration_preserves_length_and_is_finite() -> None:
    fs = 5120.0
    signal = _make_signal(fs=fs)
    out = apply_signal_processing(signal, fs, [{"op": "integrate", "params": {"method": "frequency"}}])
    assert out.shape == (signal.size,)
    assert np.all(np.isfinite(out))


def test_frequency_integration_of_sine_matches_analytic() -> None:
    # Integrating sin(2π f t) once -> -1/(2π f) · cos(2π f t).
    fs, freq, n = 2000.0, 50.0, 4000
    t = np.arange(n) / fs
    acc = np.sin(2.0 * np.pi * freq * t)
    vel = apply_signal_processing(acc, fs, [{"op": "integrate", "params": {"method": "frequency"}}])
    expected = -1.0 / (2.0 * np.pi * freq) * np.cos(2.0 * np.pi * freq * t)
    np.testing.assert_allclose(vel[100:-100], expected[100:-100], atol=1e-4)


def test_polynomial_2_detrend_removes_quadratic_baseline() -> None:
    x_axis = np.linspace(-1.0, 1.0, 256)
    signal = 4.0 * x_axis**2 - 2.0 * x_axis + 3.0

    out = apply_signal_processing(signal, 5120.0, [{"op": "detrend", "params": {"type": "polynomial_2"}}])

    np.testing.assert_allclose(out, np.zeros_like(out), atol=1e-12)


def test_moving_average_detrend_removes_constant_baseline() -> None:
    signal = np.full(256, 5.0)

    out = apply_signal_processing(
        signal,
        5120.0,
        [{"op": "detrend", "params": {"type": "moving_average", "window_s": 0.01}}],
    )

    np.testing.assert_allclose(out, np.zeros_like(out), atol=1e-12)


def test_leaky_integration_bounds_constant_offset_drift() -> None:
    fs = 1000.0
    signal = np.ones(10_000)

    trapezoidal = apply_signal_processing(signal, fs, [{"op": "integrate", "params": {"method": "trapezoidal"}}])
    leaky = apply_signal_processing(signal, fs, [{"op": "integrate", "params": {"method": "leaky", "tau_s": 0.5}}])

    assert trapezoidal[-1] > 9.0
    assert 0.0 < leaky[-1] < 0.55


def test_filter_types_run_and_highpass_matches_legacy_helper() -> None:
    fs = 5120.0
    signal = _make_signal(fs=fs)
    # All band types run.
    apply_signal_processing(signal, fs, [{"op": "filter", "params": {"btype": "lowpass", "cutoff_hz": 500.0}}])
    apply_signal_processing(
        signal, fs, [{"op": "filter", "params": {"btype": "bandpass", "cutoff_hz": 50.0, "cutoff_hi_hz": 500.0}}]
    )
    # High-pass via the generalized op equals the legacy helper (bit-exact).
    via_filter = apply_signal_processing(
        signal, fs, [{"op": "filter", "params": {"btype": "highpass", "cutoff_hz": 80.0, "order": 6}}]
    )
    np.testing.assert_array_equal(via_filter, highpass_filter(signal, 80.0, fs, order=6))


def test_bandpass_with_invalid_band_raises() -> None:
    with pytest.raises(ValueError):
        apply_signal_processing(
            np.zeros(64),
            5120.0,
            [{"op": "filter", "params": {"btype": "bandpass", "cutoff_hz": 500.0, "cutoff_hi_hz": 50.0}}],
        )


def test_describe_pipeline_step_labels() -> None:
    assert describe_pipeline_step({"op": "detrend", "params": {"type": "linear"}}) == "Detrend (linear)"
    assert (
        describe_pipeline_step({"op": "integrate", "params": {"method": "frequency"}})
        == "Integrate (frequency, low cut 0 Hz)"
    )
    assert (
        describe_pipeline_step({"op": "integrate", "params": {"method": "leaky", "tau_s": 0.5}})
        == "Integrate (leaky, tau 0.5 s)"
    )
    assert (
        describe_pipeline_step({"op": "detrend", "params": {"type": "moving_average", "window_s": 0.25}})
        == "Detrend (moving average, 0.25 s)"
    )
    assert (
        describe_pipeline_step(
            {"op": "filter", "params": {"btype": "highpass", "cutoff_hz": 50.0, "order": 6}, "enabled": False}
        )
        == "High-pass (50 Hz, order 6) - off"
    )
    assert (
        describe_pipeline_step(
            {"op": "filter", "params": {"btype": "bandpass", "cutoff_hz": 50.0, "cutoff_hi_hz": 500.0, "order": 4}}
        )
        == "Band-pass (50–500 Hz, order 4)"
    )
    assert (
        describe_pipeline_step({"op": "filter", "params": {"btype": "lowpass", "cutoff_hz": 500.0, "order": 4}})
        == "Low-pass (500 Hz, order 4)"
    )


def test_catalog_values_are_accepted_by_the_engine() -> None:
    """Every option the editor offers must actually run through the engine."""
    signal = _make_signal()
    for detrend_type in DETREND_TYPE_OPTIONS:
        apply_signal_processing(signal, 5120.0, [{"op": "detrend", "params": {"type": detrend_type}}])
    for method in INTEGRATION_METHOD_OPTIONS:
        apply_signal_processing(signal, 5120.0, [{"op": "integrate", "params": {"method": method}}])
    for btype in FILTER_TYPE_OPTIONS:
        params = {"btype": btype, "cutoff_hz": 50.0, "cutoff_hi_hz": 500.0, "order": 4}
        apply_signal_processing(signal, 5120.0, [{"op": "filter", "params": params}])
