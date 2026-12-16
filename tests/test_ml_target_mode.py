# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Tests for ML target modes."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from labeling_tool.ml.labeling_ml import (
    AIR_CUT_LABEL,
    ENTRY_LABEL,
    EXIT_LABEL,
    TARGET_MODE_HIERARCHICAL_2PLUS3,
    TARGET_MODE_LEGACY_MULTICLASS,
    TARGET_MODE_STABILITY_ONLY,
    TARGET_MODE_TRACK_AWARE_MULTICLASS,
    MLConfig,
    _apply_prediction_scope_gate,
    _apply_prediction_scope_probabilities,
    _architecture_comparison_metrics,
    _compute_metrics,
    _engagement_gate_enabled,
    _effective_postprocessing_details,
    _flat_entry_exit_policy_keep_indices,
    _label_names_for_target_mode,
    _minimum_run_windows_for_step,
    _normalize_transition_target,
    _policy_stability_label_ids,
    _refine_entry_exit_boundaries,
    _resolve_sequence_settings,
    _stability_class_ids_for_policy,
    _target_mode_keep_indices,
    apply_transition_policy_to_labels,
    hierarchical_evaluation_truth,
    build_hierarchical_engagement_targets,
    build_legacy_multiclass_training_targets,
    build_track_aware_training_targets,
    compose_hierarchical_predictions,
    compose_hierarchical_probabilities,
    decode_hierarchical_predictions,
    normalize_target_mode,
)
from labeling_tool.label_schema import (
    ENGAGEMENT_MATERIAL_ENTRY,
    ENGAGEMENT_MATERIAL_EXIT,
    ENGAGEMENT_OUTSIDE_MATERIAL,
    ENGAGEMENT_UNKNOWN_CUTTING,
    STABILITY_CHATTER,
    STABILITY_STABLE,
    STABILITY_TRANSITION,
    empty_label_tracks,
    migrate_track_aware_ml_labels_to_tracks,
)


def test_stability_only_target_keeps_only_three_stability_classes() -> None:
    labels = np.array([0, 1, 2, 3, 4, 5, 2], dtype=int)

    indices = _target_mode_keep_indices(labels, TARGET_MODE_STABILITY_ONLY)

    assert indices.tolist() == [0, 1, 2, 6]
    assert labels[indices].tolist() == [0, 1, 2, 2]


def test_legacy_target_keeps_all_classes() -> None:
    labels = np.array([0, 1, 2, 3, 4, 5], dtype=int)

    indices = _target_mode_keep_indices(labels, TARGET_MODE_LEGACY_MULTICLASS)

    assert indices.tolist() == list(range(labels.size))


def test_legacy_target_names_merged_process_boundary_class() -> None:
    assert _label_names_for_target_mode(TARGET_MODE_LEGACY_MULTICLASS)[
        ENTRY_LABEL
    ] == "Entry / Exit"
    assert _label_names_for_target_mode(TARGET_MODE_TRACK_AWARE_MULTICLASS)[
        ENTRY_LABEL
    ] == "Entry"


def test_hierarchical_target_keeps_air_cut_cutting_and_entry_exit() -> None:
    labels = np.array([0, 1, 2, 3, 4, 5, 6], dtype=int)

    indices = _target_mode_keep_indices(
        labels,
        TARGET_MODE_HIERARCHICAL_2PLUS3,
    )

    assert labels[indices].tolist() == [0, 1, 2, 3, 4, 6]


def test_transition_policy_stability_class_ids() -> None:
    assert _policy_stability_label_ids(MLConfig(transition_target="transition")) == [0, 1, 2]
    assert _policy_stability_label_ids(MLConfig(transition_target="stable")) == [0, 1]
    assert _policy_stability_label_ids(MLConfig(transition_target="unstable")) == [0, 1]
    assert _policy_stability_label_ids(MLConfig(transition_target="discard")) == [0, 1]
    # Unknown values fall back to the default "transition".
    assert _normalize_transition_target(MLConfig(transition_target="bogus")) == "transition"


def test_transition_policy_remap_relabels_transition_only() -> None:
    labels = np.array([0, 1, 2, 3, 2], dtype=int)
    assert apply_transition_policy_to_labels(
        labels, MLConfig(transition_target="stable")
    ).tolist() == [0, 1, 1, 3, 1]
    assert apply_transition_policy_to_labels(
        labels, MLConfig(transition_target="unstable")
    ).tolist() == [0, 1, 0, 3, 0]
    # "transition"/"discard" never rewrite values (discard is handled via ids).
    for keep in ("transition", "discard"):
        assert apply_transition_policy_to_labels(
            labels, MLConfig(transition_target=keep)
        ).tolist() == labels.tolist()


def test_hierarchical_evaluation_truth_applies_transition_policy() -> None:
    labels = np.array([STABILITY_STABLE, STABILITY_TRANSITION, ENTRY_LABEL, EXIT_LABEL], dtype=int)
    # Default: Entry/Exit fold into Transition.
    assert hierarchical_evaluation_truth(labels).tolist() == [1, 2, 2, 2]
    # "stable": genuine Transition AND folded Entry/Exit all become Stable.
    assert hierarchical_evaluation_truth(
        labels, MLConfig(transition_target="stable")
    ).tolist() == [1, 1, 1, 1]


def test_hierarchical_evaluation_truth_entry_exit_discard() -> None:
    labels = np.array([STABILITY_STABLE, ENTRY_LABEL, EXIT_LABEL, STABILITY_CHATTER], dtype=int)
    # Default (include): Entry/Exit fold into Transition for the four-class view.
    assert hierarchical_evaluation_truth(
        labels, MLConfig(entry_exit_stability="include")
    ).tolist() == [1, 2, 2, 0]
    # Discard: Entry/Exit keep their process class -> outside the stability ids
    # ([0,1,2]) -> excluded from the stability/combined metrics.
    assert hierarchical_evaluation_truth(
        labels, MLConfig(entry_exit_stability="discard")
    ).tolist() == [1, ENTRY_LABEL, EXIT_LABEL, 0]


def test_architecture_comparison_maps_flat_boundaries_to_transition() -> None:
    truth = np.array(
        [AIR_CUT_LABEL, ENTRY_LABEL, STABILITY_STABLE, STABILITY_CHATTER,
         STABILITY_TRANSITION, EXIT_LABEL],
        dtype=int,
    )
    predictions = np.array(
        [AIR_CUT_LABEL, ENTRY_LABEL, STABILITY_CHATTER, STABILITY_CHATTER,
         STABILITY_STABLE, EXIT_LABEL],
        dtype=int,
    )

    comparison = _architecture_comparison_metrics(
        truth,
        predictions,
        MLConfig(
            transition_target="transition",
            entry_exit_stability="include",
        ),
    )

    assert comparison["combined_operational"]["label_ids"] == [0, 1, 2, 3]
    assert comparison["combined_operational"]["scored_windows"] == 6
    assert comparison["engagement"]["accuracy"] == 1.0
    assert comparison["stability_on_cutting"]["scored_windows"] == 5


def test_architecture_comparison_honours_discard_policies() -> None:
    truth = np.array(
        [AIR_CUT_LABEL, ENTRY_LABEL, EXIT_LABEL, STABILITY_TRANSITION,
         STABILITY_CHATTER, STABILITY_STABLE],
        dtype=int,
    )
    predictions = np.array(
        [AIR_CUT_LABEL, STABILITY_TRANSITION, STABILITY_TRANSITION,
         STABILITY_CHATTER, STABILITY_CHATTER, STABILITY_STABLE],
        dtype=int,
    )

    comparison = _architecture_comparison_metrics(
        truth,
        predictions,
        MLConfig(
            transition_target="discard",
            entry_exit_stability="discard",
        ),
    )

    combined = comparison["combined_operational"]
    assert combined["label_ids"] == [0, 1, 3]
    assert combined["scored_windows"] == 3
    assert combined["excluded_truth_classes"] == {2: 1, 4: 1, 6: 1}
    assert comparison["engagement"]["accuracy"] == 1.0
    assert comparison["stability_on_cutting"]["scored_windows"] == 2


def test_compute_metrics_accuracy_excludes_out_of_scope_labels() -> None:
    # Truth has a discarded Transition (2) that the model can never predict.
    y_true = np.array([1, 1, 2, 0], dtype=int)
    y_pred = np.array([1, 1, 0, 0], dtype=int)
    metrics = _compute_metrics(y_true, y_pred, label_ids=[0, 1])
    # Only the three in-scope windows count -> all correct -> accuracy 1.0,
    # instead of 0.75 if the excluded Transition window were counted wrong.
    assert metrics["accuracy"] == 1.0
    assert metrics["total_windows"] == 4
    assert metrics["scored_windows"] == 3
    assert metrics["excluded_windows"] == 1
    assert metrics["excluded_truth_classes"] == {2: 1}


def test_hierarchical_engagement_targets_map_all_cutting_states() -> None:
    labels = np.array([3, 0, 1, 2, 4, 6], dtype=int)

    targets = build_hierarchical_engagement_targets(labels)

    assert targets.tolist() == [0, 1, 1, 1, 1, 1]


def test_hierarchical_predictions_combine_binary_and_stability_models() -> None:
    combined = compose_hierarchical_predictions(
        np.array([0, 1, 1, 0], dtype=int),
        np.array([0, 1, 2, 0], dtype=int),
    )

    assert combined.tolist() == [3, 1, 2, 3]


def test_hierarchical_decoding_can_return_raw_window_predictions() -> None:
    combined, _probabilities, _classes, engagement = (
        decode_hierarchical_predictions(
            engagement_predictions=np.array([0, 1, 0], dtype=int),
            engagement_probabilities=np.array(
                [
                    [0.9, 0.1],
                    [0.1, 0.9],
                    [0.9, 0.1],
                ],
                dtype=float,
            ),
            engagement_classes=np.array([0, 1], dtype=int),
            stability_predictions=np.array([0, 1, 2], dtype=int),
            stability_probabilities=np.array(
                [
                    [0.1, 0.8, 0.1],
                    [0.8, 0.1, 0.1],
                    [0.1, 0.8, 0.1],
                ],
                dtype=float,
            ),
            stability_classes=np.array([0, 1, 2], dtype=int),
            bundle={"prediction_scope": TARGET_MODE_HIERARCHICAL_2PLUS3},
            cfg=MLConfig(
                target_mode=TARGET_MODE_HIERARCHICAL_2PLUS3,
                seq_decode_enabled=False,
                seq_decode_mode="off",
            ),
            step_duration_ms=5.0,
        )
    )

    assert engagement.tolist() == [0, 1, 0]
    assert combined.tolist() == [AIR_CUT_LABEL, 1, AIR_CUT_LABEL]


def test_minimum_run_duration_rounds_up_to_effective_hops() -> None:
    cfg = MLConfig(
        seq_min_run_windows=2,
        seq_min_run_duration_ms=12.0,
    )

    assert _minimum_run_windows_for_step(cfg, 5.0) == 3
    assert _minimum_run_windows_for_step(cfg, None) == 2


def test_hierarchical_probabilities_form_four_class_distribution() -> None:
    probabilities, classes = compose_hierarchical_probabilities(
        np.array([[0.8, 0.2], [0.1, 0.9]], dtype=float),
        np.array([0, 1], dtype=int),
        np.array([[0.6, 0.3, 0.1], [0.2, 0.7, 0.1]], dtype=float),
        np.array([0, 1, 2], dtype=int),
    )

    assert classes.tolist() == [0, 1, 2, 3]
    assert np.allclose(np.sum(probabilities, axis=1), 1.0)
    assert int(np.argmax(probabilities[0])) == 3
    assert int(np.argmax(probabilities[1])) == 1


def test_stability_only_inference_reapplies_air_cut_gate_after_sequence_decode() -> None:
    decoded = np.array([1, 1, 2, 0], dtype=int)
    engaged = np.array([False, True, True, False], dtype=bool)

    result = _apply_prediction_scope_gate(
        decoded,
        engaged,
        TARGET_MODE_STABILITY_ONLY,
    )

    assert result.tolist() == [AIR_CUT_LABEL, 1, 2, AIR_CUT_LABEL]


def test_target_mode_normalization_is_backward_compatible() -> None:
    assert normalize_target_mode(None) == TARGET_MODE_LEGACY_MULTICLASS
    assert normalize_target_mode("three_class") == TARGET_MODE_STABILITY_ONLY
    assert normalize_target_mode("six_class") == TARGET_MODE_TRACK_AWARE_MULTICLASS
    assert (
        normalize_target_mode("2+3")
        == TARGET_MODE_HIERARCHICAL_2PLUS3
    )


def test_engagement_gate_only_overrides_stability_only_models(
    monkeypatch,
) -> None:
    monkeypatch.delenv("LABEL_TOOL_ML_ENGAGEMENT_GATE_DISABLE", raising=False)

    assert _engagement_gate_enabled(
        MLConfig(target_mode=TARGET_MODE_STABILITY_ONLY, apply_engagement_gate=True)
    )
    assert not _engagement_gate_enabled(
        MLConfig(
            target_mode=TARGET_MODE_TRACK_AWARE_MULTICLASS,
            apply_engagement_gate=True,
        )
    )
    assert not _engagement_gate_enabled(
        MLConfig(target_mode=TARGET_MODE_LEGACY_MULTICLASS, apply_engagement_gate=True)
    )
    assert not _engagement_gate_enabled(
        MLConfig(
            target_mode=TARGET_MODE_HIERARCHICAL_2PLUS3,
            apply_engagement_gate=True,
        )
    )


def test_sequence_postprocessing_honors_supported_target_configuration(
    monkeypatch,
) -> None:
    for name in (
        "LABEL_TOOL_ML_SEQ_DECODE",
        "LABEL_TOOL_ML_SEQ_MODE",
        "LABEL_TOOL_ML_STRICT_RULES",
        "LABEL_TOOL_ML_BOUNDARY_SNAP",
    ):
        monkeypatch.delenv(name, raising=False)

    track_aware = _resolve_sequence_settings(
        MLConfig(
            target_mode=TARGET_MODE_TRACK_AWARE_MULTICLASS,
            seq_decode_enabled=True,
            seq_decode_mode="viterbi",
            seq_use_strict_rules=True,
            seq_boundary_snap=True,
        )
    )
    stability_only = _resolve_sequence_settings(
        MLConfig(
            target_mode=TARGET_MODE_STABILITY_ONLY,
            seq_decode_enabled=True,
            seq_decode_mode="viterbi",
            seq_use_strict_rules=True,
            seq_boundary_snap=True,
        )
    )

    assert track_aware["enabled"] is True
    assert track_aware["mode"] == "viterbi"
    assert track_aware["strict_rules"] is True
    assert track_aware["boundary_snap"] is True
    assert stability_only["enabled"] is True
    assert stability_only["mode"] == "viterbi"
    assert stability_only["strict_rules"] is True
    assert stability_only["boundary_snap"] is True


def test_boundary_refinement_snaps_direct_engagement_entry_and_exit() -> None:
    fs = 1_000.0
    signal = np.zeros(5_000, dtype=float)
    signal[1_200:2_800] = 10.0
    coarse_labels = np.full(signal.size, AIR_CUT_LABEL, dtype=int)
    coarse_labels[1_120:2_880] = STABILITY_STABLE

    refined = _refine_entry_exit_boundaries(
        labels=coarse_labels,
        signal=signal,
        fs=fs,
        rpm=6_000.0,
        step_samples=10,
        boundary_calibration=None,
        separate_entry_exit=False,
    )

    entry = (
        np.flatnonzero(
            (refined[1:] != AIR_CUT_LABEL)
            & (refined[:-1] == AIR_CUT_LABEL)
        )
        + 1
    )
    exit_ = (
        np.flatnonzero(
            (refined[1:] == AIR_CUT_LABEL)
            & (refined[:-1] != AIR_CUT_LABEL)
        )
        + 1
    )
    assert entry.tolist() == [1_196]
    assert exit_.tolist() == [2_797]
    assert abs(int(entry[0]) - 1_200) <= 5
    assert abs(int(exit_[0]) - 2_800) <= 5


def test_hierarchical_boundary_refinement_remains_effective_in_raw_mode() -> None:
    details = _effective_postprocessing_details(
        MLConfig(
            target_mode=TARGET_MODE_HIERARCHICAL_2PLUS3,
            seq_decode_enabled=False,
            seq_decode_mode="off",
            seq_proba_smooth_windows=5,
            seq_min_run_windows=7,
            seq_use_strict_rules=True,
            seq_boundary_snap=True,
        ),
        source="runtime_cfg_override",
        step_duration_ms=5.0,
        paint_alignment="center",
    )

    assert details["seq_decode_enabled"] is False
    assert details["seq_proba_smooth_windows"] == 1
    assert details["seq_min_run_windows"] == 1
    assert details["seq_use_strict_rules"] is False
    assert details["seq_boundary_snap"] is True


def test_stability_only_probabilities_include_gate_air_cut_class() -> None:
    probabilities = np.array(
        [
            [0.1, 0.8, 0.1],
            [0.2, 0.7, 0.1],
        ],
        dtype=float,
    )
    classes = np.array([0, 1, 2], dtype=int)

    result, result_classes = _apply_prediction_scope_probabilities(
        probabilities,
        classes,
        np.array([False, True], dtype=bool),
        TARGET_MODE_STABILITY_ONLY,
    )

    assert result_classes.tolist() == [0, 1, 2, AIR_CUT_LABEL]
    assert int(np.argmax(result[0])) == 3
    assert result[1, 3] == 0.0


def test_track_aware_targets_keep_entry_and_exit_despite_stability_labels() -> None:
    tracks = empty_label_tracks(6)
    tracks.engagement[:] = [
        ENGAGEMENT_OUTSIDE_MATERIAL,
        ENGAGEMENT_MATERIAL_ENTRY,
        ENGAGEMENT_UNKNOWN_CUTTING,
        ENGAGEMENT_UNKNOWN_CUTTING,
        ENGAGEMENT_UNKNOWN_CUTTING,
        ENGAGEMENT_MATERIAL_EXIT,
    ]
    tracks.engagement_confidence[:] = 0.8
    tracks.stability[:] = [
        -1,
        STABILITY_TRANSITION,
        STABILITY_STABLE,
        STABILITY_CHATTER,
        STABILITY_TRANSITION,
        STABILITY_TRANSITION,
    ]
    tracks.stability_confidence[:] = 0.9

    labels, confidence = build_track_aware_training_targets(tracks)

    assert labels.tolist() == [3, 4, 1, 0, 2, EXIT_LABEL]
    assert confidence.tolist() == [0.8, 0.8, 0.9, 0.9, 0.9, 0.8]


def test_legacy_multiclass_targets_merge_entry_and_exit_into_fifth_class() -> None:
    tracks = empty_label_tracks(6)
    tracks.engagement[:] = [
        ENGAGEMENT_OUTSIDE_MATERIAL,
        ENGAGEMENT_MATERIAL_ENTRY,
        ENGAGEMENT_UNKNOWN_CUTTING,
        ENGAGEMENT_UNKNOWN_CUTTING,
        ENGAGEMENT_UNKNOWN_CUTTING,
        ENGAGEMENT_MATERIAL_EXIT,
    ]
    tracks.engagement_confidence[:] = 0.8
    tracks.stability[:] = [
        -1,
        STABILITY_TRANSITION,
        STABILITY_STABLE,
        STABILITY_CHATTER,
        STABILITY_TRANSITION,
        STABILITY_TRANSITION,
    ]
    tracks.stability_confidence[:] = 0.9

    labels, confidence = build_legacy_multiclass_training_targets(tracks)

    assert labels.tolist() == [3, 4, 1, 0, 2, 4]
    assert confidence.tolist() == [0.8, 0.8, 0.9, 0.9, 0.9, 0.8]


def test_flat_comparison_discards_process_boundaries_independent_of_stability() -> None:
    tracks = empty_label_tracks(6)
    tracks.engagement[:] = [
        ENGAGEMENT_OUTSIDE_MATERIAL,
        ENGAGEMENT_MATERIAL_ENTRY,
        ENGAGEMENT_UNKNOWN_CUTTING,
        ENGAGEMENT_UNKNOWN_CUTTING,
        ENGAGEMENT_UNKNOWN_CUTTING,
        ENGAGEMENT_MATERIAL_EXIT,
    ]
    tracks.engagement_confidence[:] = 0.8
    # Boundary stability is intentionally inconsistent: Entry is Stable,
    # Exit is Chatter. The process track must still exclude both boundaries.
    tracks.stability[:] = [
        -1,
        STABILITY_STABLE,
        STABILITY_STABLE,
        STABILITY_CHATTER,
        STABILITY_TRANSITION,
        STABILITY_CHATTER,
    ]
    tracks.stability_confidence[:] = 0.9
    labels, _confidence = build_legacy_multiclass_training_targets(tracks)
    assert labels.tolist() == [3, 4, 1, 0, 2, 4]

    discarded = _flat_entry_exit_policy_keep_indices(
        labels,
        MLConfig(
            target_mode=TARGET_MODE_LEGACY_MULTICLASS,
            entry_exit_stability="discard",
        ),
    )
    included = _flat_entry_exit_policy_keep_indices(
        labels,
        MLConfig(
            target_mode=TARGET_MODE_LEGACY_MULTICLASS,
            entry_exit_stability="include",
        ),
    )
    hierarchical = _flat_entry_exit_policy_keep_indices(
        labels,
        MLConfig(
            target_mode=TARGET_MODE_HIERARCHICAL_2PLUS3,
            entry_exit_stability="discard",
        ),
    )

    assert labels[discarded].tolist() == [3, 1, 0, 2]
    assert included.tolist() == list(range(labels.size))
    assert hierarchical.tolist() == list(range(labels.size))


def test_track_aware_predictions_fill_both_tracks() -> None:
    tracks = migrate_track_aware_ml_labels_to_tracks(
        np.array([3, 4, 1, 0, 2, EXIT_LABEL], dtype=int),
        np.full(6, 0.75, dtype=float),
    )

    assert tracks.engagement.tolist() == [
        ENGAGEMENT_OUTSIDE_MATERIAL,
        ENGAGEMENT_MATERIAL_ENTRY,
        ENGAGEMENT_UNKNOWN_CUTTING,
        ENGAGEMENT_UNKNOWN_CUTTING,
        ENGAGEMENT_UNKNOWN_CUTTING,
        ENGAGEMENT_MATERIAL_EXIT,
    ]
    assert tracks.stability.tolist() == [
        -1,
        STABILITY_TRANSITION,
        STABILITY_STABLE,
        STABILITY_CHATTER,
        STABILITY_TRANSITION,
        STABILITY_TRANSITION,
    ]
