# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Contract tests for the ordered release feature schema."""

from labeling_tool.ml.feature_catalog import (
    PRELABEL_FEATURE_NAMES,
    get_feature_category,
    get_feature_display_name,
)

EXPECTED_FEATURE_NAMES = (
    "rms",
    "spec_entropy",
    "entropy_permutation",
    "order_tpf_harm_energy_ratio",
    "axis_corr_xy",
    "axis_corr_xz",
    "axis_corr_yz",
    "acc_y_rms",
    "acc_z_rms",
    "order_tpf_energy_ratio",
    "ptp",
)


def test_prelabeling_schema_matches_demonstrator_input_order() -> None:
    assert PRELABEL_FEATURE_NAMES == EXPECTED_FEATURE_NAMES


def test_grouping_and_primary_axis_labels() -> None:
    assert get_feature_category("rms") == "amplitude"
    assert get_feature_category("axis_corr_xz") == "correlation"
    assert get_feature_category("spec_entropy") == "entropy"
    assert get_feature_category("order_tpf_energy_ratio") == "order"
    assert get_feature_display_name("ptp") == "acc_x_peak_to_peak"
    assert get_feature_display_name("rms", primary_axis="yz") == "acc_yz_combined_rms"
    assert get_feature_display_name("axis_corr_xy") == "acc_xy_correlation"
