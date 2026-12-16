# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Conservative file-condition compatibility tests."""

from __future__ import annotations

from labeling_tool.services.file_similarity_service import (
    build_file_condition_signature,
    compare_file_conditions,
)


def _signature(
    name: str,
    *,
    machine: str = "Machine A",
    rpm: float | None = 6000.0,
    rpm_source: str | None = "Filename",
    num_teeth: int | None = 4,
    ap: float | None = 1.0,
):
    metadata = {
        "machine": machine,
        "rpm": rpm,
        "rpm_source": rpm_source,
        "num_teeth": num_teeth,
        "ap": ap,
        "ap_source": "Filename" if ap is not None else None,
    }
    return build_file_condition_signature(
        name,
        machine_name=machine,
        metadata=metadata,
        scan_entry={"rpm": rpm, "num_teeth": num_teeth},
    )


def test_file_compatibility_excludes_known_condition_conflicts() -> None:
    anchor = _signature("anchor.mat")

    assert compare_file_conditions(anchor, _signature("close.mat", rpm=6200.0)).compatible

    rpm_conflict = compare_file_conditions(anchor, _signature("fast.mat", rpm=7200.0))
    assert rpm_conflict.compatible is False
    assert rpm_conflict.conflicting_fields == ("rpm",)

    machine_conflict = compare_file_conditions(
        anchor,
        _signature("other.mat", machine="Machine B"),
    )
    assert machine_conflict.compatible is False
    assert "machine" in machine_conflict.conflicting_fields


def test_missing_optional_metadata_weakens_evidence_without_inventing_mismatch() -> None:
    anchor = _signature("anchor.mat")
    candidate = _signature(
        "incomplete.mat",
        rpm=None,
        rpm_source=None,
        num_teeth=None,
        ap=None,
    )

    result = compare_file_conditions(anchor, candidate)

    assert result.compatible is True
    assert result.grade == "machine_only"
    assert result.matched_fields == ("machine",)
    assert set(result.missing_fields) == {"rpm", "num_teeth", "axial_depth"}


def test_machine_default_rpm_is_not_used_as_similarity_evidence() -> None:
    anchor = _signature("anchor.mat", rpm_source="Machine default")
    candidate = _signature("candidate.mat", rpm_source="Machine default")

    result = compare_file_conditions(anchor, candidate)

    assert result.compatible is True
    assert "rpm" in result.missing_fields
    assert "rpm" not in result.matched_fields


def test_encoder_rpm_takes_priority_over_nominal_metadata() -> None:
    signature = build_file_condition_signature(
        "encoder.mat",
        machine_name="Machine A",
        metadata={"rpm": 6000.0, "rpm_source": "Machine default"},
        scan_entry={
            "rpm": 6000.0,
            "rpm_encoder_ok": True,
            "rpm_encoder_mean": 6425.0,
            "num_teeth": 4,
        },
    )

    assert signature.rpm == 6425.0
    assert signature.rpm_source == "Encoder estimate"
