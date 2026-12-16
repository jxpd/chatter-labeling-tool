# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Per-model sequence-decoding overrides stored beside the model bundle.

The bundle pickle stays byte-identical, so hash-based approval/trust is
preserved (see ``ml/model_gate.py``); the adjustable post-processing lives in a
``<model>.postproc.json`` sidecar and is applied to the model config at
inference time. This lets a trained model's temporal decoding be tuned or
disabled retroactively without retraining -- e.g. turning decoding off so short
Entry/Exit runs are no longer smoothed away.
"""

from __future__ import annotations

import json
import os
from typing import Any, Mapping, Optional

from labeling_tool.atomic_io import atomic_write_json

# The config fields a user may override. All are ``MLConfig.seq_*`` decoding
# settings; feature-window geometry is deliberately not overridable (it would
# invalidate the trained features).
OVERRIDE_KEYS: tuple[str, ...] = (
    "seq_decode_enabled",
    "seq_decode_mode",
    "seq_proba_smooth_windows",
    "seq_min_run_windows",
    "seq_use_strict_rules",
    "seq_boundary_snap",
)

_SCHEMA_VERSION = 1


def postproc_override_path(model_path: str) -> str:
    """Sidecar path for ``model_path`` (``<model>.postproc.json``)."""

    return f"{os.fspath(model_path)}.postproc.json"


def load_postproc_override(model_path: str) -> Optional[dict]:
    """Return the stored override dict for a model, or ``None`` if unset/unreadable."""

    path = postproc_override_path(model_path)
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError):
        return None
    override = data.get("override") if isinstance(data, dict) else None
    if not isinstance(override, dict):
        return None
    return {key: override[key] for key in OVERRIDE_KEYS if key in override}


def save_postproc_override(
    model_path: str,
    override: Optional[Mapping[str, Any]],
) -> None:
    """Persist an override sidecar, or delete it when the override is empty.

    Never touches the model pickle, so the approval hash stays valid.
    """

    path = postproc_override_path(model_path)
    clean = (
        {key: override[key] for key in OVERRIDE_KEYS if key in override}
        if override
        else {}
    )
    if not clean:
        if os.path.exists(path):
            os.remove(path)
        return
    atomic_write_json(
        path,
        {"schema": _SCHEMA_VERSION, "override": clean},
        sort_keys=True,
    )


def apply_postproc_override_to_cfg(cfg: Any, override: Optional[Mapping[str, Any]]) -> Any:
    """Apply an override dict onto a config's ``seq_*`` fields in place."""

    if not override:
        return cfg
    for key in OVERRIDE_KEYS:
        if key in override and hasattr(cfg, key):
            setattr(cfg, key, override[key])
    return cfg


def apply_postproc_override_for_model(cfg: Any, model_path: Optional[str]) -> Any:
    """Load the sidecar override for ``model_path`` and apply it to ``cfg``."""

    if not model_path:
        return cfg
    return apply_postproc_override_to_cfg(cfg, load_postproc_override(model_path))


def format_postprocessing_details(
    details: Mapping[str, Any] | None,
    *,
    separator: str = "; ",
) -> str:
    """Format effective inference parameters without hiding their config keys."""

    if not isinstance(details, Mapping) or not details:
        return "Not recorded"
    ordered_keys = (
        "source",
        "seq_decode_enabled",
        "seq_decode_mode",
        "seq_proba_smooth_windows",
        "seq_min_run_windows",
        "seq_min_run_duration_ms",
        "seq_stay_bias",
        "seq_use_strict_rules",
        "seq_transition_prior_blend",
        "seq_entry_exit_context_radius",
        "seq_boundary_snap",
        "hierarchical_cutting_threshold",
        "paint_alignment",
        "step_duration_ms",
    )
    parts: list[str] = []
    for key in ordered_keys:
        if key not in details or details[key] is None:
            continue
        value = details[key]
        if isinstance(value, bool):
            value = "true" if value else "false"
        elif isinstance(value, float):
            value = f"{value:.6g}"
        parts.append(f"{key}={value}")
    return separator.join(parts) if parts else "Not recorded"


def short_postprocessing_name(details: Mapping[str, Any] | None) -> str:
    """Return a compact lane label for effective temporal post-processing."""

    if not isinstance(details, Mapping) or not details:
        return "post-processing unknown"
    if not bool(details.get("seq_decode_enabled")):
        mode_text = "decoding off"
    else:
        mode_text = str(details.get("seq_decode_mode") or "decoding")
    parts = [mode_text]
    if details.get("seq_proba_smooth_windows") is not None:
        parts.append(f"smooth {details['seq_proba_smooth_windows']}")
    if details.get("seq_min_run_windows") is not None:
        parts.append(f"min-run {details['seq_min_run_windows']}")
    parts.append(
        "snap on" if bool(details.get("seq_boundary_snap")) else "snap off"
    )
    return ", ".join(parts)


__all__ = [
    "OVERRIDE_KEYS",
    "postproc_override_path",
    "load_postproc_override",
    "save_postproc_override",
    "apply_postproc_override_to_cfg",
    "apply_postproc_override_for_model",
    "format_postprocessing_details",
    "short_postprocessing_name",
]
