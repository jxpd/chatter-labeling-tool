# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

import numpy as np
from scipy.signal import detrend, butter, sosfilt
from scipy.integrate import cumulative_trapezoid
from scipy.fft import irfft, rfft, rfftfreq

def calculate_fft(signal, fs, domain='acceleration'):
    """
    Compute the FFT using the historical labeling-tool convention.
    Normalization with 2/N, positive frequencies only.

    Parameters:
        signal: input signal (acceleration)
        fs: sampling rate in Hz
        domain: 'acceleration' (default), 'velocity', or 'displacement'
                - velocity: converts acceleration to velocity in the frequency domain
                - displacement: converts acceleration to displacement in the frequency domain
    """
    N = len(signal)
    # Input acceleration signals are real. ``rfft`` computes only the positive
    # half that the historical implementation retained after a full complex
    # FFT, preserving the same bin count and normalization.
    y_fft = 2.0 / N * np.abs(rfft(signal))[: N // 2]
    x_fft = rfftfreq(N, 1 / fs)[: N // 2]

    if domain == 'velocity':
        # Conversion: V = A / (2*pi*f)
        # For the DC component (f=0), amplitude remains 0 to avoid division by 0.
        omega = 2.0 * np.pi * np.maximum(x_fft, 1e-10)  # Avoid division by 0.
        y_fft = y_fft / omega
        y_fft[0] = 0  # Set DC component to 0.

    elif domain == 'displacement':
        # Conversion: D = A / (2*pi*f)^2
        omega_sq = (2.0 * np.pi * np.maximum(x_fft, 1e-10)) ** 2
        y_fft = y_fft / omega_sq
        y_fft[0] = 0  # Set DC component to 0.

    return x_fft, y_fft


def calculate_order_spectrum(
    signal,
    revolution_positions,
    *,
    points_per_revolution=None,
    min_points_per_revolution=8,
    max_points_per_revolution=2048,
):
    """
    Compute an order spectrum from samples with known revolution positions.

    ``revolution_positions`` is the independent variable in revolutions, not in
    seconds.  A value of 3.25 means "one quarter turn after the third completed
    revolution".  The signal is interpolated onto a uniform angle grid before the
    FFT, so the returned x-axis is order: 1.0 is once per spindle revolution,
    4.0 is four events per revolution, and so on.
    """
    values = np.asarray(signal, dtype=float).ravel()
    revolutions = np.asarray(revolution_positions, dtype=float).ravel()
    empty_meta = {
        "points_per_revolution": 0,
        "source_samples_per_revolution": 0.0,
        "total_revolutions": 0.0,
        "order_resolution": 0.0,
        "uniform_samples": 0,
    }
    if values.size < 4 or revolutions.size != values.size:
        return np.zeros(0, dtype=float), np.zeros(0, dtype=float), empty_meta

    finite = np.isfinite(values) & np.isfinite(revolutions)
    if np.count_nonzero(finite) < 4:
        return np.zeros(0, dtype=float), np.zeros(0, dtype=float), empty_meta
    values = values[finite]
    revolutions = revolutions[finite]
    if revolutions[-1] < revolutions[0]:
        revolutions = -revolutions
    revolutions = revolutions - revolutions[0]

    increasing = np.zeros(revolutions.size, dtype=bool)
    last_revolution = -np.inf
    for index, revolution in enumerate(revolutions):
        if float(revolution) <= last_revolution + 1e-12:
            continue
        increasing[index] = True
        last_revolution = float(revolution)
    values = values[increasing]
    revolutions = revolutions[increasing]
    if values.size < 4:
        return np.zeros(0, dtype=float), np.zeros(0, dtype=float), empty_meta

    total_revolutions = float(revolutions[-1] - revolutions[0])
    if total_revolutions <= 0.0:
        return np.zeros(0, dtype=float), np.zeros(0, dtype=float), empty_meta

    revolution_steps = np.diff(revolutions)
    positive_steps = revolution_steps[revolution_steps > 1e-12]
    if positive_steps.size == 0:
        return np.zeros(0, dtype=float), np.zeros(0, dtype=float), empty_meta
    average_points_per_revolution = float((values.size - 1) / total_revolutions)
    median_points_per_revolution = float(1.0 / np.median(positive_steps))
    source_points_per_revolution = min(
        average_points_per_revolution,
        median_points_per_revolution,
    )
    if source_points_per_revolution < float(min_points_per_revolution):
        meta = dict(empty_meta)
        meta["source_samples_per_revolution"] = source_points_per_revolution
        meta["total_revolutions"] = total_revolutions
        return np.zeros(0, dtype=float), np.zeros(0, dtype=float), meta

    if points_per_revolution is None:
        resolved_points_per_revolution = int(np.floor(source_points_per_revolution))
    else:
        resolved_points_per_revolution = int(points_per_revolution)
    resolved_points_per_revolution = max(
        int(min_points_per_revolution),
        min(int(max_points_per_revolution), resolved_points_per_revolution),
    )

    uniform_samples = int(np.floor(total_revolutions * resolved_points_per_revolution))
    if uniform_samples < 16:
        meta = dict(empty_meta)
        meta.update(
            {
                "points_per_revolution": resolved_points_per_revolution,
                "source_samples_per_revolution": source_points_per_revolution,
                "total_revolutions": total_revolutions,
                "uniform_samples": uniform_samples,
            }
        )
        return np.zeros(0, dtype=float), np.zeros(0, dtype=float), meta

    uniform_revolutions = (
        revolutions[0]
        + np.arange(uniform_samples, dtype=float) / float(resolved_points_per_revolution)
    )
    resampled = np.interp(uniform_revolutions, revolutions, values)
    resampled = detrend(resampled, type='constant')
    window = np.hanning(uniform_samples)
    correction = float(np.mean(window)) if np.any(window) else 1.0
    if correction <= 1e-12:
        correction = 1.0
    spectrum = rfft(resampled * window)
    amplitudes = (2.0 / float(uniform_samples)) * np.abs(spectrum) / correction
    orders = rfftfreq(
        uniform_samples,
        d=1.0 / float(resolved_points_per_revolution),
    )
    orders = np.asarray(orders, dtype=float)
    amplitudes = np.asarray(amplitudes, dtype=float)
    if amplitudes.size > 0:
        amplitudes[0] = 0.0

    order_resolution = float(orders[1] - orders[0]) if orders.size > 1 else 0.0
    metadata = {
        "points_per_revolution": resolved_points_per_revolution,
        "source_samples_per_revolution": source_points_per_revolution,
        "total_revolutions": total_revolutions,
        "order_resolution": order_resolution,
        "uniform_samples": uniform_samples,
    }
    return orders, amplitudes, metadata


def calculate_real_cepstrum(signal, fs, max_quefrency_s=None):
    """
    Compute the real cepstrum of a 1D signal.

    The return value is in the quefrency domain (seconds) and is based on
    ``IFFT(log(|FFT(x)|))``. The input signal is detrended to mean 0 and smoothed
    with a Hann window first to reduce leakage effects.
    """
    values = np.asarray(signal, dtype=float).ravel()
    if values.size < 4 or fs is None or fs <= 0:
        return np.zeros(0, dtype=float), np.zeros(0, dtype=float)

    values = detrend(values, type='constant')
    window = np.hanning(values.size)
    if window.size == values.size and np.any(window):
        values = values * window

    spectrum = rfft(values)
    log_magnitude = np.log(np.maximum(np.abs(spectrum), 1e-12))
    cepstrum = irfft(log_magnitude, n=values.size)
    quefrency_s = np.arange(values.size, dtype=float) / float(fs)

    max_index = values.size // 2
    if max_quefrency_s is not None and max_quefrency_s > 0:
        max_index = min(max_index, int(float(max_quefrency_s) * float(fs)) + 1)

    quefrency_s = quefrency_s[:max_index]
    cepstrum = np.asarray(cepstrum[:max_index], dtype=float)
    if cepstrum.size > 0:
        cepstrum[0] = 0.0
    return quefrency_s, cepstrum


def highpass_filter(data, cutoff, fs, order=6):
    """Butterworth Hochpassfilter (SOS)."""
    if cutoff <= 0:
        return data
    sos = butter(order, cutoff, fs=fs, btype='highpass', output='sos')
    return sosfilt(sos, data)

# Pipeline steps preserve sample count so processed signals and labels stay aligned.


def _moving_average_baseline(values, window_samples: int):
    window = int(max(3, window_samples))
    if window % 2 == 0:
        window += 1
    if values.size <= 1:
        return values.copy()
    window = min(window, values.size if values.size % 2 == 1 else values.size - 1)
    window = max(1, window)
    if window <= 1:
        return values.copy()
    pad = window // 2
    padded = np.pad(values, (pad, pad), mode="edge")
    cumulative = np.cumsum(np.insert(padded, 0, 0.0))
    return (cumulative[window:] - cumulative[:-window]) / float(window)


def _pipeline_op_detrend(signal, fs, params):
    params = params or {}
    detrend_type = str((params or {}).get("type", "constant")).lower()
    if detrend_type in ("none", "off", ""):
        return signal
    values = np.asarray(signal, dtype=float).ravel()
    if detrend_type in ("constant", "linear"):
        return detrend(values, type=detrend_type)
    if detrend_type in ("polynomial_2", "poly2", "quadratic"):
        if values.size < 3:
            return detrend(values, type="constant")
        x_axis = np.linspace(-1.0, 1.0, values.size, dtype=float)
        coeffs = np.polyfit(x_axis, values, deg=2)
        return values - np.polyval(coeffs, x_axis)
    if detrend_type in ("moving_average", "moving-average", "ma"):
        if fs is None or fs <= 0:
            raise ValueError("moving-average detrend needs a positive sampling rate")
        window_s = float(params.get("window_s", params.get("window", 0.1)) or 0.1)
        if window_s <= 0:
            raise ValueError("moving-average detrend needs window_s > 0")
        baseline = _moving_average_baseline(values, int(round(window_s * float(fs))))
        return values - baseline
    raise ValueError(f"Unknown detrend type: {detrend_type!r}")


def _frequency_domain_integrate(signal, fs, cutoff_hz=0.0):
    """Integrate once in the frequency domain (divide by jω; DC set to 0).

    This is the drift-robust counterpart to time-domain integration: the low
    frequencies that time integration accumulates into drift are divided down (and
    the DC bin is zeroed) instead. ``cutoff_hz`` optionally zeroes all content
    below that frequency to suppress residual drift. Length-preserving via
    rfft/irfft.
    """
    values = np.asarray(signal, dtype=float).ravel()
    n = values.size
    if n == 0 or fs is None or fs <= 0:
        return values.copy()
    spectrum = rfft(values)
    freqs = rfftfreq(n, d=1.0 / float(fs))
    integrated = np.zeros_like(spectrum)
    nonzero = freqs > 0
    integrated[nonzero] = spectrum[nonzero] / (2j * np.pi * freqs[nonzero])
    cutoff = float(cutoff_hz or 0.0)
    if cutoff > 0:
        integrated[freqs < cutoff] = 0
    return irfft(integrated, n=n)


def _pipeline_op_integrate(signal, fs, params):
    params = params or {}
    method = str(params.get("method", "trapezoidal")).lower()
    dt = 1.0 / float(fs) if fs else 0.0
    if method in ("trapezoidal", "trapezoid", "trapz"):
        return cumulative_trapezoid(signal, dx=dt, initial=0)
    if method in ("rectangular", "rect", "cumsum"):
        return np.cumsum(np.asarray(signal, dtype=float)) * dt
    if method in ("frequency", "spectral", "freq"):
        return _frequency_domain_integrate(signal, fs, cutoff_hz=params.get("cutoff_hz", 0.0))
    if method in ("leaky", "damped"):
        values = np.asarray(signal, dtype=float).ravel()
        if values.size == 0:
            return values.copy()
        if fs is None or fs <= 0:
            raise ValueError("leaky integration needs a positive sampling rate")
        tau_s = float(params.get("tau_s", params.get("time_constant_s", 1.0)) or 1.0)
        if tau_s <= 0:
            raise ValueError("leaky integration needs tau_s > 0")
        dt = 1.0 / float(fs)
        decay = float(np.exp(-dt / tau_s))
        out = np.zeros_like(values, dtype=float)
        for idx in range(1, values.size):
            trapezoid_area = 0.5 * (values[idx - 1] + values[idx]) * dt
            out[idx] = decay * out[idx - 1] + trapezoid_area
        return out
    raise ValueError(f"Unknown integration method: {method!r}")


def butterworth_filter(data, fs, btype="highpass", cutoffs=0.0, order=6):
    """Apply a Butterworth filter (SOS, single pass).

    ``cutoffs`` is the cutoff in Hz for high/low-pass, or a ``(low, high)`` pair
    for band-pass. A non-positive low-side cutoff is treated as a no-op (returns
    the data unchanged), matching the legacy ``highpass_filter``; an invalid
    band-pass band raises ``ValueError`` so the UI can surface it.
    """
    btype = str(btype).lower()
    if btype in ("highpass", "lowpass"):
        cutoff = float(cutoffs if np.isscalar(cutoffs) else cutoffs[0])
        if cutoff <= 0:
            return data
        sos = butter(int(order), cutoff, fs=fs, btype=btype, output="sos")
        return sosfilt(sos, data)
    if btype == "bandpass":
        low, high = float(cutoffs[0]), float(cutoffs[1])
        if low <= 0 or high <= 0 or high <= low:
            raise ValueError("band-pass needs 0 < low cutoff < high cutoff")
        sos = butter(int(order), [low, high], fs=fs, btype="bandpass", output="sos")
        return sosfilt(sos, data)
    raise ValueError(f"Unknown filter type: {btype!r}")


def _pipeline_op_filter(signal, fs, params):
    params = params or {}
    btype = str(params.get("btype", "highpass")).lower()
    order = int(params.get("order", 6))
    low = float(params.get("cutoff_hz", params.get("cutoff", 0.0)) or 0.0)
    high = float(params.get("cutoff_hi_hz", 0.0) or 0.0)
    if btype in ("highpass", "hp", "lowpass", "lp"):
        canonical = "highpass" if btype in ("highpass", "hp") else "lowpass"
        return butterworth_filter(signal, fs, canonical, low, order)
    if btype in ("bandpass", "bp"):
        return butterworth_filter(signal, fs, "bandpass", (low, high), order)
    raise ValueError(f"Unknown filter type: {btype!r}")


def _pipeline_op_identity(signal, fs, params):
    # Orbit-stage corrections (periodic regression, center-point correction) act on
    # the 2-D orbit using revolution structure, not the 1-D chain, so they are no-ops
    # here and are honoured by the orbit renderer instead (see orbit_correction_flags).
    return signal


# Orbit-only correction nodes. They appear in the pipeline (so the user can toggle
# them) but do nothing to the 1-D acceleration->position signal.
ORBIT_CORRECTION_OPS = ("periodic_regression", "center_correction")

PIPELINE_OPS = {
    "detrend": _pipeline_op_detrend,
    "integrate": _pipeline_op_integrate,
    "filter": _pipeline_op_filter,
    "highpass": _pipeline_op_filter,  # backward-compatible alias (btype defaults to highpass)
    "periodic_regression": _pipeline_op_identity,
    "center_correction": _pipeline_op_identity,
}


def orbit_correction_flags(spec=None):
    """Return ``{op: enabled}`` for the orbit-stage correction nodes in a spec.

    Defaults to ``True`` (the orbit's historical behaviour) when a node is absent.
    """
    if spec is None:
        spec = STANDARD_POSITION_PIPELINE_SPEC
    flags = {op: True for op in ORBIT_CORRECTION_OPS}
    for step in spec or []:
        op = str(step.get("op", "")).lower()
        if op in flags:
            flags[op] = bool(step.get("enabled", True))
    return flags


def position_pipeline_spec(cutoff_hz=0.0, order=6):
    """Return the standard acceleration->position pipeline spec.

    With ``cutoff_hz <= 0`` the optional high-pass node is disabled; this is the
    canonical processing applied when ``apply_signal_processing`` is called
    without a spec. A positive cutoff enables the high-pass node.
    """
    cutoff = float(cutoff_hz or 0.0)
    def disabled_filter_step():
        return {
            "op": "filter",
            "params": {"btype": "highpass", "cutoff_hz": 0.0, "cutoff_hi_hz": 0.0, "order": int(order)},
            "enabled": False,
        }

    return [
        {"op": "detrend", "params": {"type": "constant"}},
        disabled_filter_step(),
        {"op": "integrate", "params": {"method": "trapezoidal"}},
        {"op": "detrend", "params": {"type": "linear"}},
        {"op": "detrend", "params": {"type": "constant"}},
        disabled_filter_step(),
        {"op": "integrate", "params": {"method": "trapezoidal"}},
        {"op": "detrend", "params": {"type": "linear"}},
        {"op": "detrend", "params": {"type": "constant"}},
        {
            "op": "filter",
            "params": {"btype": "highpass", "cutoff_hz": cutoff, "cutoff_hi_hz": 0.0, "order": int(order)},
            "enabled": cutoff > 0,
        },
        {"op": "detrend", "params": {"type": "linear"}},
        # Orbit-stage corrections: no-ops for the 1-D chain, honoured by the orbit
        # view. Default on to match the orbit's historical behaviour.
        {"op": "periodic_regression", "params": {}, "enabled": True},
        {"op": "center_correction", "params": {}, "enabled": True},
    ]


# Raw acceleration is shown untouched today, so its standard spec is empty.
STANDARD_ACCELERATION_PIPELINE_SPEC: list = []
# The standard / canonical signal processing: acc -> position, used by metric and
# ML features, the orbit display, and (as the default) ``apply_signal_processing``.
STANDARD_POSITION_PIPELINE_SPEC = position_pipeline_spec()


def apply_signal_processing(signal, fs, spec=None):
    """Apply an ordered, length-preserving signal-processing pipeline.

    ``spec`` is a list of ``{"op", "params", "enabled"}`` step dicts (see
    ``position_pipeline_spec``). When ``spec`` is ``None`` the standard position
    pipeline (``STANDARD_POSITION_PIPELINE_SPEC``) is applied -- this is the
    project's canonical signal processing. The input array is never mutated and
    the sample count is preserved by every supported op.
    """
    if spec is None:
        spec = STANDARD_POSITION_PIPELINE_SPEC
    values = np.asarray(signal, dtype=float).ravel()
    if values.size == 0:
        return values.copy()
    for step in spec or []:
        if not isinstance(step, dict):
            raise ValueError(f"Pipeline step must be a dict, got {type(step).__name__}")
        if not step.get("enabled", True):
            continue
        op_name = str(step.get("op", ""))
        op = PIPELINE_OPS.get(op_name)
        if op is None:
            raise ValueError(f"Unknown signal-processing op: {op_name!r}")
        result = op(values, float(fs), step.get("params") or {})
        values = np.asarray(result, dtype=float).ravel()
    return values


# Domain labels in integration order: acceleration -> velocity -> position.
_PIPELINE_DOMAIN_LABELS = ("acceleration", "velocity", "position")


def _pipeline_domain_label(index: int) -> str:
    if 0 <= index < len(_PIPELINE_DOMAIN_LABELS):
        return _PIPELINE_DOMAIN_LABELS[index]
    return f"stage {index + 1}"


def _pipeline_domain_index(domain: str) -> int:
    normalized = str(domain or "").strip().lower()
    if normalized in _PIPELINE_DOMAIN_LABELS:
        return _PIPELINE_DOMAIN_LABELS.index(normalized)
    if normalized.startswith("stage "):
        try:
            return max(0, int(normalized.split(" ", 1)[1]) - 1)
        except (TypeError, ValueError):
            pass
    raise ValueError(f"Unknown signal-processing domain: {domain!r}")


def apply_signal_processing_to_domain(signal, fs, target_domain: str, spec=None):
    """Run the pipeline only until ``target_domain`` is available.

    Domain boundaries match ``apply_signal_processing_domains``:
    ``acceleration`` is the signal before the first integration, ``velocity`` before
    the second integration, and ``position`` after the second integration plus its
    following cleanup steps. Returns ``None`` when the spec does not produce the
    requested domain.
    """
    if spec is None:
        spec = STANDARD_POSITION_PIPELINE_SPEC
    target_index = _pipeline_domain_index(target_domain)
    values = np.asarray(signal, dtype=float).ravel()
    if values.size == 0:
        return values.copy() if target_index == 0 else None

    domain_index = 0
    for step in spec or []:
        if not isinstance(step, dict):
            raise ValueError(f"Pipeline step must be a dict, got {type(step).__name__}")
        if not step.get("enabled", True):
            continue
        op_name = str(step.get("op", "")).lower()
        op = PIPELINE_OPS.get(op_name)
        if op is None:
            raise ValueError(f"Unknown signal-processing op: {op_name!r}")
        if op_name == "integrate":
            if domain_index == target_index:
                return values.copy()
            domain_index += 1
        values = np.asarray(op(values, float(fs), step.get("params") or {}), dtype=float).ravel()

    if domain_index == target_index:
        return values
    return None


def apply_signal_processing_domains(signal, fs, spec=None):
    """Run the pipeline, capturing the signal at each integration boundary.

    The chain is split at every *applied* ``integrate`` step. Returns an ordered
    dict mapping a domain label to the signal at the end of that domain:
    ``"acceleration"`` is the input after the steps before the first integration
    (e.g. detrended acceleration), ``"velocity"`` after the first integration's
    steps, ``"position"`` after the second, and ``"stage N"`` beyond that. With no
    integration the only entry is ``"acceleration"``. Disabled steps are skipped,
    so a disabled integrate creates no boundary. The input is never mutated, and
    the final entry always equals ``apply_signal_processing(signal, fs, spec)``.
    """
    if spec is None:
        spec = STANDARD_POSITION_PIPELINE_SPEC
    values = np.asarray(signal, dtype=float).ravel()
    domains: dict[str, np.ndarray] = {}
    if values.size == 0:
        domains[_pipeline_domain_label(0)] = values.copy()
        return domains

    domain_index = 0
    for step in spec or []:
        if not isinstance(step, dict):
            raise ValueError(f"Pipeline step must be a dict, got {type(step).__name__}")
        if not step.get("enabled", True):
            continue
        op_name = str(step.get("op", ""))
        op = PIPELINE_OPS.get(op_name)
        if op is None:
            raise ValueError(f"Unknown signal-processing op: {op_name!r}")
        if op_name == "integrate":
            # Close the current domain with the signal as it stands *before* this
            # integration, then move into the next domain.
            domains[_pipeline_domain_label(domain_index)] = values.copy()
            domain_index += 1
        values = np.asarray(op(values, float(fs), step.get("params") or {}), dtype=float).ravel()
    domains[_pipeline_domain_label(domain_index)] = values
    return domains


# The pipeline editor offers these values accepted by the matching operations.
DETREND_TYPE_OPTIONS = ("none", "constant", "linear", "polynomial_2", "moving_average")
INTEGRATION_METHOD_OPTIONS = ("trapezoidal", "rectangular", "frequency", "leaky")
FILTER_TYPE_OPTIONS = ("highpass", "lowpass", "bandpass")


def describe_pipeline_step(step):
    """Return a short, human-readable label for one pipeline step.

    Used by the editor diagram so each node reads clearly, e.g.
    ``"Detrend (linear)"`` or ``"High-pass (50 Hz, order 6)"``. A disabled step
    is suffixed with ``" - off"``.
    """
    if not isinstance(step, dict):
        return str(step)
    op = str(step.get("op", "")).lower()
    params = step.get("params") or {}
    if op == "detrend":
        detrend_type = str(params.get("type", "constant")).lower()
        if detrend_type == "moving_average":
            label = f"Detrend (moving average, {float(params.get('window_s', 0.1) or 0.1):g} s)"
        elif detrend_type == "polynomial_2":
            label = "Detrend (polynomial 2)"
        else:
            label = f"Detrend ({detrend_type})"
    elif op == "integrate":
        method = str(params.get("method", "trapezoidal")).lower()
        if method == "frequency":
            cutoff = float(params.get("cutoff_hz", 0.0) or 0.0)
            label = f"Integrate (frequency, low cut {cutoff:g} Hz)"
        elif method == "leaky":
            tau = float(params.get("tau_s", params.get("time_constant_s", 1.0)) or 1.0)
            label = f"Integrate (leaky, tau {tau:g} s)"
        else:
            label = f"Integrate ({method})"
    elif op in ("filter", "highpass"):
        btype = str(params.get("btype", "highpass")).lower() if op == "filter" else "highpass"
        order = int(params.get("order", 6))
        low = float(params.get("cutoff_hz", params.get("cutoff", 0.0)) or 0.0)
        if btype == "bandpass":
            high = float(params.get("cutoff_hi_hz", 0.0) or 0.0)
            label = f"Band-pass ({low:g}–{high:g} Hz, order {order})"
        elif btype == "lowpass":
            label = f"Low-pass ({low:g} Hz, order {order})"
        else:
            label = f"High-pass ({low:g} Hz, order {order})"
    elif op == "periodic_regression":
        label = "Periodic regression"
    elif op == "center_correction":
        label = "Center-point correction"
    else:
        label = op or "step"
    if not step.get("enabled", True):
        label += " - off"
    return label


def get_indices(values, reference_value):
    """
    Find indices where the reference_value occurs (for bisection points).
    Matches the historical helper behavior, optimized for NumPy.
    """
    return np.where(values == reference_value)[0]

def extrapolate_last_gradient(values):
    """
    Extend a 1D signal by exactly one end value using linear continuation.

    The last step size `values[-1] - values[-2]` is derived from the final two
    signal values. The appended value continues that step once:

        new_value = values[-1] + (values[-1] - values[-2])

    Purpose:
    In legacy orbit preparation, the signal is extended at the end by an
    extrapolated point so the artificially closed final revolution has a matching
    endpoint.

    Examples:
        [10, 13] -> [10, 13, 16]
        [2, 5, 9] -> [2, 5, 9, 13]
    """
    arr = np.asarray(values, dtype=float).ravel()
    if arr.size == 0:
        return arr.copy()
    if arr.size == 1:
        return np.append(arr, arr[-1])
    last_difference = arr[-1] - arr[-2]
    return np.append(arr, arr[-1] + last_difference)

def shift_bisection_points_forward(bisection_points):
    """
    Rotate a local binary bisection array so the first detected revolution
    boundary is at index 0.

    Leading zeros before the first 1 are moved to the end; the array length is
    unchanged.

    Purpose:
    A local excerpt may start in the middle of a revolution. For subsequent
    legacy orbit preparation and periodic regression, the excerpt is reordered so
    it starts at a detected revolution boundary.

    Example:
    [0, 0, 1, 0, 0, 1, 0] -> [1, 0, 0, 1, 0, 0, 0]
    """

    bisection = np.asarray(bisection_points, dtype=int).ravel()
    if bisection.size == 0:
        return bisection.copy()

    relevant_indices = get_indices(bisection, 1)
    if len(relevant_indices) == 0:
        return bisection.copy()

    first_one_index = int(relevant_indices[0])
    if first_one_index <= 0:
        return bisection.copy()

    before_first_one = bisection[:first_one_index]
    after_first_one = bisection[first_one_index:]
    zero_count = int(np.count_nonzero(before_first_one == 0))
    before_first_one = before_first_one[before_first_one != 0]
    return np.concatenate([before_first_one, after_first_one, np.zeros(zero_count, dtype=int)])

def periodic_regression(pos, bisection_points):
    """
    Correct linear drift within each complete revolution.

    For each interval between two consecutive bisection points, the connection
    between start and end value is interpreted as linear drift. This linear
    component is subtracted from the signal within the respective revolution.

    Result:
    Each complete revolution is realigned relative to its own start and end
    level. This usually closes orbit loops better and allows multiple revolutions
    to overlay more stably.

    Important:
    The correction only operates on complete revolutions, meaning at least two
    bisection points must be present.
    """
    pos = np.asarray(pos, dtype=float).ravel()
    bisection = np.asarray(bisection_points, dtype=int).ravel()
    n_samples = min(len(pos), len(bisection))
    pos = pos[:n_samples]
    bisection = bisection[:n_samples]
    cleaned_pos = []

    relevant_indices = get_indices(bisection, 1)
    if len(relevant_indices) < 2:
        return pos.copy()

    for i in range(len(relevant_indices) - 1):
        start = int(relevant_indices[i])
        end = int(relevant_indices[i + 1])
        if start < 0 or end <= start or end >= len(pos):
            continue

        relevant_interval = pos[start : end + 1]
        if len(relevant_interval) <= 1:
            continue

        linear_gradient = (pos[end] - pos[start]) / len(pos[start:end])
        offset = pos[start]

        if cleaned_pos:
            cleaned_pos = cleaned_pos[:-1]
        for pos_index, current_pos in enumerate(relevant_interval):
            new_pos = current_pos - (linear_gradient * pos_index + offset)
            cleaned_pos.append(new_pos)

    if not cleaned_pos:
        return pos.copy()
    return np.asarray(cleaned_pos, dtype=float)

def prepare_legacy_orbit_signal(pos, bisection_points):
    """
    Prepare a local position signal for legacy orbit display.

    The function mirrors the old orbit preparation and runs
    four steps:

    1. The local bisection array is rotated so the excerpt starts at a detected
       revolution boundary.
    2. The position signal is extended at the end by an extrapolated point.
    3. An additional bisection point is appended artificially at the end so the
       final revolution is locally closed.
    4. Based on that, periodic regression removes linear drift within complete
       revolutions.

    Purpose:
    The resulting revolution trajectories overlay more cleanly in the orbit
    display because local integration and drift artifacts are reduced.

    Note:
    If fewer than two bisection points are present, revolution-wise drift
    correction is not possible. In that case, signal and bisection are returned
    unchanged.
    """
    pos_arr = np.asarray(pos, dtype=float).ravel()
    bisection = np.asarray(bisection_points, dtype=int).ravel()
    n_samples = min(len(pos_arr), len(bisection))
    pos_arr = pos_arr[:n_samples]
    bisection = bisection[:n_samples]

    if n_samples < 2 or len(get_indices(bisection, 1)) < 2:
        return pos_arr.copy(), bisection.copy()

    prepared_bisection = shift_bisection_points_forward(bisection)
    prepared_pos = extrapolate_last_gradient(pos_arr)
    prepared_bisection = np.append(prepared_bisection, 1).astype(int, copy=False)

    corrected_pos = periodic_regression(prepared_pos, prepared_bisection)
    corrected_pos = np.asarray(corrected_pos, dtype=float).ravel()
    n_out = min(len(corrected_pos), len(prepared_bisection))
    return corrected_pos[:n_out], prepared_bisection[:n_out]
