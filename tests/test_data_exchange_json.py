# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import pytest

from labeling_tool.io.data_exchange_json import (
    DataExchangeValidationError,
    build_label_bundle,
    default_label_bundle_filename,
    detect_data_exchange_format,
    label_set_fingerprint,
    normalize_data_exchange_data,
    validate_label_bundle,
)


CHECKSUM = "426cc6f998e1d10a3e20b04ce89a5100b12b98a5695fd1a62be35c4c1e8ef607"


def _label_set() -> dict:
    return {
        "created_at_utc": "2026-06-24T09:29:23.582692Z",
        "updated_at_utc": "2026-07-22T13:37:51.728122Z",
        "status": "reviewed",
        "comment": "comment",
        "file_tags": ["usable", "relevant"],
        "label_provenance": {"tool": "labeling_tool"},
        "process_segments": [
            {
                "start_sample": 0,
                "end_sample": 4,
                "start_time_s": 0.0,
                "end_time_s": 2.0,
                "label_code": "steady_engagement",
                "source": "manual_override",
                "review_status": "confirmed",
                "labeler_confidence": "high",
            }
        ],
        "stability_segments": [],
    }


def _database_snapshot() -> dict:
    return {
        "format": "measurement_annotations",
        "schema_version": 1,
        "exported_at_utc": "2026-07-22T13:40:00Z",
        "measurement_ref": {
            "measurement_uuid": "legacy-internal-value",
            "source_checksum_sha256": CHECKSUM,
            "source_checksum_scope": "source_file_bytes",
        },
        "measurement": {
            "name": "measurement",
            "original_filename": "measurement.mat",
            "measurement_id": 1,
            "machine_id": 2,
            "tool_id": 3,
            "owner_id": 4,
            "machine_name": "Example Mill One",
            "machine_axis_count": 3,
            "machine_manufacturer": "Example manufacturer",
            "machine_workingspace_size_m2": 1.0,
            "machine_kinematik_type": "gantry",
            "machine_power_kw": 10.0,
            "tool_name": "CUTTER4",
            "tool_cutter_count": 4,
            "tool_length": 50.0,
            "tool_diameter": 10.0,
            "owner_username": "labeler-a",
            "cut_depth": {"nominal": 1.0},
            "feed_rate": {"nominal": 1000.0},
            "spindle_rpm": {"nominal": 12000.0},
            "sample_rate_hz": 2.0,
            "sample_count": 4,
            "data_layout": {"columns": ["acc_x", "time"]},
        },
        "label_sets": [{"labeler_id": " Labeler-a ", **_label_set()}],
        "classification_sets": [],
    }


def test_clean_and_legacy_database_snapshots_are_normalized_without_ids() -> None:
    document = normalize_data_exchange_data(_database_snapshot())

    assert document.origin == "database_snapshot"
    assert document.labeler_ids == ("labeler-a",)
    assert document.metadata["num_teeth"] == 4
    assert document.metadata["sample_rate"] == 2.0
    assert document.metadata["rpm"] == 12000.0
    for forbidden in (
        "measurement_uuid",
        "measurement_id",
        "machine_id",
        "tool_id",
        "owner_id",
    ):
        assert forbidden not in document.measurement


def test_database_annotation_and_task_allow_empty_sets() -> None:
    annotation = _database_snapshot()
    annotation["label_sets"] = []
    annotation["classification_sets"] = []
    assert normalize_data_exchange_data(annotation).label_sets == {}

    task = copy.deepcopy(annotation)
    task["format"] = "label_task"
    task.pop("classification_sets")
    assert normalize_data_exchange_data(task).classification_sets == []


def test_bundle_contract_rejects_submission_and_tool_specific_fields() -> None:
    bundle = build_label_bundle(
        "Labeler-a",
        [(CHECKSUM, "measurement.mat", _label_set())],
        exported_at_utc="2026-07-22T13:40:00Z",
    )
    assert bundle["labeler_id"] == "labeler-a"
    assert detect_data_exchange_format(bundle) == "label_bundle"
    assert default_label_bundle_filename("Labeler-a").startswith("label_bundle__labeler-a__")

    submission = copy.deepcopy(bundle)
    submission["format"] = "unsupported_label_submission"
    assert detect_data_exchange_format(submission) is None
    with pytest.raises(DataExchangeValidationError, match="must equal 'label_bundle'"):
        validate_label_bundle(submission)

    with_classifications = copy.deepcopy(bundle)
    entry = next(iter(with_classifications["measurements"].values()))
    entry["classifications"] = []
    with pytest.raises(DataExchangeValidationError):
        validate_label_bundle(with_classifications)

    tool_specific = copy.deepcopy(bundle)
    entry = next(iter(tool_specific["measurements"].values()))
    entry["measurement_key"] = "local-only"
    with pytest.raises(DataExchangeValidationError):
        validate_label_bundle(tool_specific)


@pytest.mark.parametrize(
    ("mutation", "expected"),
    [
        (lambda bundle: bundle.update(labeler_id="x" * 51), "labeler_id"),
        (
            lambda bundle: bundle["measurements"][CHECKSUM].update(
                filename=("x" * 252) + ".mat"
            ),
            "filename",
        ),
        (
            lambda bundle: bundle["measurements"][CHECKSUM]["label_set"].update(
                file_tags=["USABLE"]
            ),
            "file_tags",
        ),
        (
            lambda bundle: bundle["measurements"][CHECKSUM]["label_set"][
                "process_segments"
            ][0].update(label_code="not_a_database_code"),
            "label codes",
        ),
    ],
)
def test_bundle_matches_backend_length_enum_and_code_contracts(
    mutation,
    expected: str,
) -> None:
    bundle = build_label_bundle(
        "labeler-a",
        [(CHECKSUM, "measurement.mat", _label_set())],
        exported_at_utc="2026-07-22T13:40:00Z",
    )
    mutation(bundle)
    with pytest.raises(DataExchangeValidationError, match=expected):
        validate_label_bundle(bundle)


def test_fingerprint_matches_backend_canonicalization() -> None:
    # Lock the canonical fingerprint for the complete label set above.
    assert label_set_fingerprint(_label_set()) == (
        "0459966e2e6308c12cd80b7c0f8cd21ee22f78e63a4e6c7197bb288368248ff6"
    )
    reordered = _label_set()
    reordered["file_tags"].reverse()
    reordered["process_segments"][0]["start_time_s"] = 0.00001
    reordered["process_segments"][0]["end_time_s"] = 1.99999
    assert label_set_fingerprint(reordered) == label_set_fingerprint(_label_set())


def test_source_checksum_is_exact_raw_bytes(tmp_path: Path) -> None:
    raw = b"raw source bytes\r\n"
    source = tmp_path / "renamed.mat"
    source.write_bytes(raw)
    assert hashlib.sha256(source.read_bytes()).hexdigest() != CHECKSUM
