# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Tests for per-model sequence post-processing overrides (sidecar)."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from labeling_tool.ml.labeling_ml import MLConfig
from labeling_tool.ml.postprocessing_override import (
    apply_postproc_override_for_model,
    apply_postproc_override_to_cfg,
    format_postprocessing_details,
    load_postproc_override,
    postproc_override_path,
    save_postproc_override,
)


def _make_model(tmp_path: Path) -> Path:
    model = tmp_path / "model.pkl"
    model.write_bytes(b"pretend-model-bytes")
    return model


def test_override_round_trip_and_drops_unknown_keys(tmp_path: Path) -> None:
    model = _make_model(tmp_path)
    save_postproc_override(
        str(model),
        {"seq_decode_mode": "off", "seq_proba_smooth_windows": 1, "not_a_key": 9},
    )

    override = load_postproc_override(str(model))
    assert override == {"seq_decode_mode": "off", "seq_proba_smooth_windows": 1}
    assert postproc_override_path(str(model)).endswith("model.pkl.postproc.json")


def test_saving_override_never_touches_the_model_file(tmp_path: Path) -> None:
    model = _make_model(tmp_path)
    before = hashlib.sha256(model.read_bytes()).hexdigest()

    save_postproc_override(str(model), {"seq_decode_mode": "off"})

    after = hashlib.sha256(model.read_bytes()).hexdigest()
    assert before == after  # hash-based approval stays valid


def test_empty_override_clears_the_sidecar(tmp_path: Path) -> None:
    model = _make_model(tmp_path)
    save_postproc_override(str(model), {"seq_decode_mode": "off"})
    assert load_postproc_override(str(model)) is not None

    save_postproc_override(str(model), {})
    assert load_postproc_override(str(model)) is None
    assert not Path(postproc_override_path(str(model))).exists()


def test_apply_override_rewrites_only_seq_fields(tmp_path: Path) -> None:
    cfg = MLConfig(seq_decode_mode="viterbi", seq_proba_smooth_windows=3, window_revs=4.0)
    apply_postproc_override_to_cfg(
        cfg, {"seq_decode_mode": "off", "seq_proba_smooth_windows": 1}
    )
    assert cfg.seq_decode_mode == "off"
    assert cfg.seq_proba_smooth_windows == 1
    assert cfg.window_revs == 4.0  # window geometry is not overridable


def test_apply_for_model_uses_the_sidecar(tmp_path: Path) -> None:
    model = _make_model(tmp_path)
    save_postproc_override(str(model), {"seq_min_run_windows": 5})

    cfg = MLConfig(seq_min_run_windows=2)
    apply_postproc_override_for_model(cfg, str(model))
    assert cfg.seq_min_run_windows == 5

    # No model / no sidecar leaves cfg untouched.
    cfg2 = MLConfig(seq_min_run_windows=2)
    apply_postproc_override_for_model(cfg2, None)
    assert cfg2.seq_min_run_windows == 2


def test_effective_postprocessing_format_keeps_exact_parameter_names() -> None:
    text = format_postprocessing_details(
        {
            "source": "model_sidecar_override",
            "seq_decode_enabled": True,
            "seq_decode_mode": "viterbi",
            "seq_proba_smooth_windows": 3,
            "seq_min_run_windows": 2,
            "seq_use_strict_rules": False,
            "seq_boundary_snap": True,
            "paint_alignment": "center",
        }
    )

    assert "source=model_sidecar_override" in text
    assert "seq_decode_enabled=true" in text
    assert "seq_min_run_windows=2" in text
    assert "seq_boundary_snap=true" in text
