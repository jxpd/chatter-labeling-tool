# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Orchestrate model-backed prelabeling and encoder-based spindle-off detection."""

from dataclasses import dataclass
import os
from typing import Callable

import numpy as np

from labeling_tool.ml.model_registry import (
    resolve_model_path_for_machine,
)
from labeling_tool.runtime_config import (
    get_runtime_value,
    set_runtime_value,
)


DETECTION_MODE_CONFIG_KEY = "auto_label_mode"
DETECTION_MODE_OFF = "OFF"
DETECTION_MODE_ML = "ML"

_DETECTION_MODE_SPECS = {
    DETECTION_MODE_OFF: {
        "display_name": "Off",
        "live_source_id": None,
    },
    DETECTION_MODE_ML: {
        "display_name": "ML",
        "live_source_id": "live:ml_default",
    },
}
_LIVE_SOURCE_TO_DETECTION_MODE = {
    spec["live_source_id"]: mode
    for mode, spec in _DETECTION_MODE_SPECS.items()
    if spec["live_source_id"]
}


def _normalize_detection_mode(value: str | None) -> str:
    text = str(value or "").strip()
    if text.upper().startswith(DETECTION_MODE_ML):
        return DETECTION_MODE_ML
    # Retired settings and unrecognized values must leave prelabeling disabled.
    return _LIVE_SOURCE_TO_DETECTION_MODE.get(text, DETECTION_MODE_OFF)


def list_detection_mode_options() -> list[tuple[str, str]]:
    return [
        (mode, str(spec["display_name"]))
        for mode, spec in _DETECTION_MODE_SPECS.items()
    ]


def get_detection_mode() -> str:
    raw = get_runtime_value(DETECTION_MODE_CONFIG_KEY)
    if raw in (None, ""):
        raw = os.getenv("LABEL_TOOL_DETECTION_MODE", DETECTION_MODE_OFF)
    return _normalize_detection_mode(str(raw))


def set_detection_mode(mode: str) -> str:
    normalized = _normalize_detection_mode(mode)
    set_runtime_value(DETECTION_MODE_CONFIG_KEY, normalized)
    global DETECTION_MODE
    DETECTION_MODE = normalized
    return normalized


def get_detection_mode_display_name(mode: str | None = None) -> str:
    normalized = _normalize_detection_mode(mode or get_detection_mode())
    return str(_DETECTION_MODE_SPECS[normalized]["display_name"])


def get_detection_mode_live_source_id(mode: str | None = None) -> str | None:
    normalized = _normalize_detection_mode(mode or get_detection_mode())
    live_source_id = _DETECTION_MODE_SPECS[normalized]["live_source_id"]
    return None if live_source_id is None else str(live_source_id)


DETECTION_MODE = get_detection_mode()

ML_INFERENCE_MODE = os.getenv("LABEL_TOOL_ML_INFERENCE_MODE", "").strip().lower() or "auto"

ProgressCallback = Callable[[str], None]
CancelCallback = Callable[[], bool]


def _emit_progress(progress_callback: ProgressCallback | None, message: str) -> None:
    if progress_callback is None:
        return
    progress_callback(str(message))


def _raise_if_cancelled(cancel_callback: CancelCallback | None) -> None:
    if cancel_callback is not None and bool(cancel_callback()):
        raise InterruptedError("Auto prelabeling canceled by user.")


class MLModelUnavailableError(RuntimeError):
    """Raised when neither a usable machine model nor a global model can be resolved."""

    def __init__(self, reason: str) -> None:
        super().__init__(
            f"No usable ML model is available. {reason} "
            "Select a compatible model in Settings > Training > Active Model."
        )


@dataclass
class ProposalResult:
    labels: np.ndarray
    proba: np.ndarray | None = None
    proba_classes: np.ndarray | None = None
    model_id: str | None = None
    mode: str | None = None
    prediction_scope: str | None = None
    metadata: dict | None = None


SPINDLE_OFF_LABEL = 5
SPINDLE_OFF_WINDOW_SEC = 0.10
SPINDLE_OFF_MIN_DURATION_SEC = 0.25
SPINDLE_OFF_ACTIVITY_FRACTION = 0.15
SPINDLE_OFF_MIN_STEP_DEG = 0.005


def generate_proposals(
    signal,
    fs,
    rpm,
    num_teeth,
    machine_name,
    signal_y=None,
    signal_z=None,
    encoder_angles=None,
    encoder_source=None,
    tooth_frequency_profile=None,
    batch_ranges=None,
    mode: str | None = None,
    project_key: str | None = None,
    progress_callback: ProgressCallback | None = None,
    cancel_callback: CancelCallback | None = None,
):
    """Return the hard labels of a model-backed proposal."""
    return generate_proposal_result(
        signal,
        fs,
        rpm,
        num_teeth,
        machine_name,
        signal_y=signal_y,
        signal_z=signal_z,
        encoder_angles=encoder_angles,
        encoder_source=encoder_source,
        tooth_frequency_profile=tooth_frequency_profile,
        batch_ranges=batch_ranges,
        mode=mode,
        project_key=project_key,
        progress_callback=progress_callback,
        cancel_callback=cancel_callback,
    ).labels


def generate_proposal_result(
    signal,
    fs,
    rpm,
    num_teeth,
    machine_name,
    signal_y=None,
    signal_z=None,
    encoder_angles=None,
    encoder_source=None,
    tooth_frequency_profile=None,
    batch_ranges=None,
    mode: str | None = None,
    project_key: str | None = None,
    progress_callback: ProgressCallback | None = None,
    cancel_callback: CancelCallback | None = None,
) -> ProposalResult:
    """
    Generate automatic label proposals plus optional calibrated probabilities.

    The unused ``batch_ranges`` argument is retained for existing callers.
    """
    detection_mode = _normalize_detection_mode(mode or get_detection_mode())
    _raise_if_cancelled(cancel_callback)

    if detection_mode != DETECTION_MODE_ML:
        raise ValueError("Auto prelabeling is off.")

    resolved_model = resolve_model_path_for_machine(
        machine_name,
        **({"project_key": project_key} if project_key else {}),
    )
    model_path = resolved_model.path
    if not model_path:
        raise MLModelUnavailableError(resolved_model.reason)

    from labeling_tool.ml.labeling_ml import predict_labels_ml

    print(f"\n=== STARTING ANALYSIS [{detection_mode}] ===")
    print(f"   Machine: {machine_name} | RPM: {rpm} | Teeth: {num_teeth}")
    print(f"   [INFO] ML inference mode: {ML_INFERENCE_MODE}")
    print(f"   [INFO] ML model path: {model_path}")
    print(f"   [INFO] ML model resolution: {resolved_model.reason}")
    _emit_progress(progress_callback, "Running ML model ...")
    _raise_if_cancelled(cancel_callback)
    result = predict_labels_ml(
        signal,
        fs,
        rpm,
        model_path=model_path,
        signal_y=signal_y,
        signal_z=signal_z,
        num_teeth=num_teeth,
        machine_name=machine_name,
        **({"project_key": project_key} if project_key else {}),
        encoder_angles=encoder_angles,
        encoder_source=encoder_source,
        tooth_frequency_profile=tooth_frequency_profile,
        return_details=True,
        progress_callback=progress_callback,
        cancel_callback=cancel_callback,
    )
    _raise_if_cancelled(cancel_callback)
    labels = np.asarray(result.get("labels"), dtype=int)
    _emit_progress(progress_callback, "Applying spindle-off override ...")
    labels = apply_spindle_off_override(
        labels,
        fs,
        encoder_angles=encoder_angles,
        encoder_source=encoder_source,
    )
    return ProposalResult(
        labels=np.asarray(labels, dtype=int),
        proba=result.get("proba"),
        proba_classes=result.get("proba_classes"),
        model_id=result.get("model_id") or model_path,
        mode=detection_mode,
        prediction_scope=f"{result.get('prediction_scope')}:{resolved_model.scope}",
        metadata={
            "algorithm": str(result.get("model_type") or "trained_ml_model"),
            "model_path": model_path,
            "model_scope": resolved_model.scope,
            "effective_rpm": result.get("effective_rpm"),
            "rpm_source": result.get("rpm_source"),
            "window_samples": result.get("window_samples"),
            "step_samples": result.get("step_samples"),
            "postprocessing": result.get("postprocessing"),
            "runtime_performance": result.get("runtime_performance"),
        },
    )


def _encoder_source_is_real(encoder_source) -> bool:
    source = str(encoder_source or "").strip().lower()
    return source.startswith("encoder")


def _wrapped_angle_step_magnitude_deg(angles: np.ndarray) -> np.ndarray:
    diffs = np.diff(np.asarray(angles, dtype=float).ravel())
    return np.abs((diffs + 180.0) % 360.0 - 180.0)


def _keep_true_runs_at_least(mask: np.ndarray, min_len: int) -> np.ndarray:
    values = np.asarray(mask, dtype=bool).copy()
    if values.size == 0 or min_len <= 1:
        return values

    start = None
    for idx, flag in enumerate(values):
        if flag and start is None:
            start = idx
        elif not flag and start is not None:
            if idx - start < min_len:
                values[start:idx] = False
            start = None
    if start is not None and values.size - start < min_len:
        values[start:] = False
    return values


def detect_spindle_off_mask(
    fs: float,
    *,
    encoder_angles=None,
    encoder_source=None,
    n_samples: int | None = None,
) -> np.ndarray | None:
    if not _encoder_source_is_real(encoder_source):
        return None
    if encoder_angles is None or fs is None or fs <= 0:
        return None

    angles = np.asarray(encoder_angles, dtype=float).ravel()
    if angles.size < 8:
        return None

    if n_samples is None:
        n_samples = int(angles.size)
    n_samples = int(max(0, min(int(n_samples), int(angles.size))))
    if n_samples < 8:
        return None

    angles = angles[:n_samples]
    step_deg = _wrapped_angle_step_magnitude_deg(angles)
    if step_deg.size < 4:
        return None

    win = max(8, int(round(float(fs) * SPINDLE_OFF_WINDOW_SEC)))
    n_windows = int(np.ceil(step_deg.size / win))
    if n_windows < 2:
        return None

    meds = np.empty(n_windows, dtype=float)
    for idx in range(n_windows):
        start = idx * win
        end = min(step_deg.size, start + win)
        meds[idx] = float(np.median(step_deg[start:end]))

    p95 = float(np.percentile(meds, 95))
    activity_threshold = max(SPINDLE_OFF_MIN_STEP_DEG, p95 * SPINDLE_OFF_ACTIVITY_FRACTION)
    off_windows = meds <= activity_threshold

    min_windows = max(
        1,
        int(round(SPINDLE_OFF_MIN_DURATION_SEC / max(SPINDLE_OFF_WINDOW_SEC, 1e-9))),
    )
    off_windows = _keep_true_runs_at_least(off_windows, min_windows)
    if not np.any(off_windows):
        return np.zeros(n_samples, dtype=bool)

    sample_mask = np.zeros(n_samples, dtype=bool)
    for idx, is_off in enumerate(off_windows):
        if not is_off:
            continue
        start = idx * win
        end = min(n_samples, (idx + 1) * win + 1)
        sample_mask[start:end] = True
    return sample_mask


def apply_spindle_off_override(
    labels,
    fs: float,
    *,
    encoder_angles=None,
    encoder_source=None,
):
    labels_arr = np.asarray(labels, dtype=int).copy()
    mask = detect_spindle_off_mask(
        fs,
        encoder_angles=encoder_angles,
        encoder_source=encoder_source,
        n_samples=len(labels_arr),
    )
    if mask is None or not np.any(mask):
        return labels_arr

    labels_arr[mask] = SPINDLE_OFF_LABEL
    print(f"   [ENCODER] Spindle off detected: {int(np.sum(mask))} samples")
    return labels_arr
