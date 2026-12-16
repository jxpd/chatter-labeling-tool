# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path

import pytest

from labeling_tool.io.data_exchange_json import (
    DataExchangeValidationError,
    build_label_bundle,
    label_set_fingerprint,
    read_data_exchange_json,
)
from labeling_tool.io.label_bundle_io import (
    build_bundle_from_preflight,
    commit_label_bundle_import,
    plan_label_bundle_import,
    preflight_label_bundle_export,
)
from labeling_tool.io.label_errors import LabelLoadStatus
from labeling_tool.io.label_io import (
    load_label_tracks_for_measurement,
)
from tests.test_data_exchange_json import (
    _database_snapshot,
)


def _project_file(root: Path, *, name: str = "renamed.mat", raw: bytes = b"raw") -> Path:
    path = root / "measurement_data" / "project" / "Machine A" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    return path


def _write_snapshot(path: Path, raw: bytes, *, comment: str = "comment") -> dict:
    payload = _database_snapshot()
    payload["measurement_ref"]["source_checksum_sha256"] = hashlib.sha256(raw).hexdigest()
    payload["measurement"]["machine_name"] = "Machine A"
    payload["measurement"]["sample_count"] = len(raw)
    payload["measurement"]["sample_rate_hz"] = 2.0
    payload["label_sets"][0]["comment"] = comment
    for label_set in payload["label_sets"]:
        for track in ("process_segments", "stability_segments"):
            for segment in label_set[track]:
                segment["end_sample"] = len(raw)
                segment["end_time_s"] = len(raw) / 2.0
    path.write_text(json.dumps(payload), encoding="utf-8")
    return payload


def test_database_snapshot_resolves_by_hash_and_is_never_overwritten(tmp_path: Path) -> None:
    raw = b"1234"
    source = _project_file(tmp_path, raw=raw)
    labels = tmp_path / "labels"
    labels.mkdir()
    snapshot_path = labels / "downloaded.json"
    original = _write_snapshot(snapshot_path, raw)

    result = load_label_tracks_for_measurement(
        str(source),
        "Machine A",
        len(raw),
        2.0,
        output_dir=str(labels),
        labeler_id="labeler-a",
        data_dir=str(tmp_path / "measurement_data"),
    )

    assert result.status is LabelLoadStatus.LOADED
    assert result.path == str(snapshot_path)
    assert result.target_path != result.path
    assert result.tracks is not None
    assert json.loads(snapshot_path.read_text(encoding="utf-8")) == original


def test_conflicting_snapshots_block_instead_of_choosing_alphabetically(tmp_path: Path) -> None:
    raw = b"1234"
    source = _project_file(tmp_path, raw=raw)
    labels = tmp_path / "labels"
    labels.mkdir()
    _write_snapshot(labels / "a.json", raw, comment="first")
    _write_snapshot(labels / "b.json", raw, comment="different")

    result = load_label_tracks_for_measurement(
        str(source),
        "Machine A",
        len(raw),
        2.0,
        output_dir=str(labels),
        labeler_id="labeler-a",
        data_dir=str(tmp_path / "measurement_data"),
    )

    assert result.status is LabelLoadStatus.AMBIGUOUS
    assert len(result.candidates) == 2
    assert {candidate["comment"] for candidate in result.candidates} == {
        "first",
        "different",
    }


def test_snapshot_without_active_person_opens_empty_tracks(tmp_path: Path) -> None:
    raw = b"1234"
    source = _project_file(tmp_path, raw=raw)
    labels = tmp_path / "labels"
    labels.mkdir()
    snapshot_path = labels / "downloaded.json"
    snapshot = _write_snapshot(snapshot_path, raw)
    snapshot["label_sets"][0]["labeler_id"] = "labeler-b"
    snapshot_path.write_text(json.dumps(snapshot), encoding="utf-8")

    result = load_label_tracks_for_measurement(
        str(source),
        "Machine A",
        len(raw),
        2.0,
        output_dir=str(labels),
        labeler_id="labeler-a",
        data_dir=str(tmp_path / "measurement_data"),
    )

    assert result.status is LabelLoadStatus.LOADED
    assert result.tracks is not None
    assert result.target_path != result.path
    assert set(result.tracks.engagement) == {-1}
    assert set(result.tracks.stability) == {-1}


def test_snapshot_to_bundle_to_native_roundtrip_preserves_contract(tmp_path: Path) -> None:
    raw = b"1234"
    source = _project_file(tmp_path / "source", raw=raw)
    source_data = tmp_path / "source" / "measurement_data"
    source_labels = tmp_path / "source-labels"
    source_labels.mkdir()
    snapshot_path = source_labels / "downloaded.json"
    snapshot = _write_snapshot(snapshot_path, raw)
    snapshot["classification_sets"] = [
        {
            "classification_set_key": "model-run",
            "model_key": "model",
            "status": "prediction",
            "created_at_utc": "2026-07-22T13:35:00Z",
            "process_segments": [],
            "stability_segments": [],
        }
    ]
    snapshot_path.write_text(json.dumps(snapshot), encoding="utf-8")

    preflight = preflight_label_bundle_export(
        [str(source)],
        labeler_id="labeler-a",
        output_dir=str(source_labels),
        data_dir=str(source_data),
    )
    bundle = build_bundle_from_preflight(preflight)
    entry = next(iter(bundle["measurements"].values()))
    assert "classification_sets" not in bundle
    assert "measurement_key" not in json.dumps(bundle)
    assert "start_time_utc" not in json.dumps(bundle)

    target = _project_file(tmp_path / "target", name="renamed-again.mat", raw=raw)
    target_data = tmp_path / "target" / "measurement_data"
    target_labels = tmp_path / "target-labels"
    target_labels.mkdir()
    target_snapshot = target_labels / "metadata.json"
    target_snapshot.write_text(json.dumps(snapshot), encoding="utf-8")
    snapshot_before = target_snapshot.read_bytes()

    plan = plan_label_bundle_import(
        bundle,
        [str(target)],
        output_dir=str(target_labels),
        data_dir=str(target_data),
    )
    assert plan.valid
    assert [action.action for action in plan.actions] == ["noop"]

    # Remove the target-person set from the metadata snapshot: import now inserts
    # a native file while keeping the immutable snapshot and classifications.
    metadata_only = copy.deepcopy(snapshot)
    metadata_only["label_sets"] = []
    target_snapshot.write_text(json.dumps(metadata_only), encoding="utf-8")
    snapshot_before = target_snapshot.read_bytes()
    plan = plan_label_bundle_import(
        bundle,
        [str(target)],
        output_dir=str(target_labels),
        data_dir=str(target_data),
    )
    assert plan.valid
    assert [action.action for action in plan.actions] == ["insert"]
    summary = commit_label_bundle_import(plan)
    assert summary["inserted"] == 1
    assert target_snapshot.read_bytes() == snapshot_before

    native_path = Path(plan.actions[0].target_annotation_path)
    native = read_data_exchange_json(native_path)
    assert native.origin == "native"
    assert native.labeler_ids == ("labeler-a",)
    assert len(native.classification_sets) == 1
    assert label_set_fingerprint(native.label_sets["labeler-a"]) == label_set_fingerprint(
        entry["label_set"]
    )


def test_import_conflict_requires_replace_or_discard(tmp_path: Path) -> None:
    raw = b"1234"
    source = _project_file(tmp_path, raw=raw)
    data_dir = tmp_path / "measurement_data"
    labels = tmp_path / "labels"
    labels.mkdir()
    snapshot_path = labels / "existing.json"
    _write_snapshot(snapshot_path, raw, comment="local")

    incoming = _database_snapshot()["label_sets"][0]
    incoming["comment"] = "incoming"
    checksum = hashlib.sha256(raw).hexdigest()
    bundle = build_label_bundle("labeler-a", [(checksum, "source.mat", incoming)])
    blocked = plan_label_bundle_import(
        bundle,
        [str(source)],
        output_dir=str(labels),
        data_dir=str(data_dir),
    )
    assert not blocked.valid
    assert blocked.actions[0].action == "conflict"

    discarded = plan_label_bundle_import(
        bundle,
        [str(source)],
        output_dir=str(labels),
        data_dir=str(data_dir),
        conflict_resolutions={checksum: "discard"},
    )
    assert discarded.valid
    assert discarded.actions[0].action == "discard"

    replaced = plan_label_bundle_import(
        bundle,
        [str(source)],
        output_dir=str(labels),
        data_dir=str(data_dir),
        conflict_resolutions={checksum: "replace"},
    )
    assert replaced.valid
    assert replaced.actions[0].action == "replace"
    summary = commit_label_bundle_import(replaced)
    assert summary["replaced"] == 1
    native = read_data_exchange_json(replaced.actions[0].target_annotation_path)
    assert native.label_sets["labeler-a"]["comment"] == "incoming"
    assert json.loads(snapshot_path.read_text(encoding="utf-8"))["label_sets"][0][
        "comment"
    ] == "local"


def test_bundle_import_preserves_other_labelers_in_one_aggregate_file(
    tmp_path: Path,
) -> None:
    raw = b"1234"
    source = _project_file(tmp_path, raw=raw)
    data_dir = tmp_path / "measurement_data"
    labels = tmp_path / "labels"
    checksum = hashlib.sha256(raw).hexdigest()

    labeler_b_set = copy.deepcopy(_database_snapshot()["label_sets"][0])
    labeler_b_set["comment"] = "labeler-b remains"
    labeler_b_bundle = build_label_bundle("labeler-b", [(checksum, source.name, labeler_b_set)])
    labeler_b_plan = plan_label_bundle_import(
        labeler_b_bundle,
        [str(source)],
        output_dir=str(labels),
        data_dir=str(data_dir),
    )
    assert labeler_b_plan.valid
    commit_label_bundle_import(labeler_b_plan)

    labeler_a_set = copy.deepcopy(_database_snapshot()["label_sets"][0])
    labeler_a_set["comment"] = "labeler-a imported"
    labeler_a_bundle = build_label_bundle("labeler-a", [(checksum, source.name, labeler_a_set)])
    labeler_a_plan = plan_label_bundle_import(
        labeler_a_bundle,
        [str(source)],
        output_dir=str(labels),
        data_dir=str(data_dir),
    )
    assert labeler_a_plan.valid
    assert labeler_a_plan.actions[0].target_annotation_path == labeler_b_plan.actions[0].target_annotation_path
    commit_label_bundle_import(labeler_a_plan)

    aggregate = read_data_exchange_json(labeler_a_plan.actions[0].target_annotation_path)
    assert aggregate.labeler_ids == ("labeler-a", "labeler-b")
    assert aggregate.label_sets["labeler-a"]["comment"] == "labeler-a imported"
    assert aggregate.label_sets["labeler-b"]["comment"] == "labeler-b remains"
    assert len(list(labels.glob("measurement_annotation_*.json"))) == 1

def test_duplicate_source_bytes_require_explicit_export_and_import_choices(
    tmp_path: Path,
) -> None:
    raw = b"1234"
    first = _project_file(tmp_path / "first", name="one.mat", raw=raw)
    second = _project_file(tmp_path / "second", name="two.mat", raw=raw)
    labels = tmp_path / "labels"
    labels.mkdir()
    _write_snapshot(labels / "downloaded.json", raw)
    checksum = hashlib.sha256(raw).hexdigest()

    preflight = preflight_label_bundle_export(
        [str(first), str(second)],
        labeler_id="labeler-a",
        output_dir=str(labels),
        data_dir=str(tmp_path),
    )
    assert checksum in preflight.duplicate_hashes
    with pytest.raises(DataExchangeValidationError, match="Exactly one"):
        build_bundle_from_preflight(preflight)
    bundle = build_bundle_from_preflight(
        preflight,
        selected_file_by_hash={checksum: str(first)},
    )
    assert len(bundle["measurements"]) == 1

    blocked = plan_label_bundle_import(
        bundle,
        [str(first), str(second)],
        output_dir=str(tmp_path / "new-labels"),
        data_dir=str(tmp_path),
    )
    assert not blocked.valid
    assert blocked.actions[0].action == "duplicate_target"
    chosen = plan_label_bundle_import(
        bundle,
        [str(first), str(second)],
        output_dir=str(tmp_path / "new-labels"),
        data_dir=str(tmp_path),
        target_file_by_hash={checksum: str(second)},
    )
    assert chosen.valid
    assert chosen.actions[0].target_file_path == str(second.resolve())


def test_bundle_entry_missing_from_project_is_reported_without_writing(
    tmp_path: Path,
) -> None:
    bundle = build_label_bundle(
        "labeler-a",
        [("f" * 64, "missing.mat", _database_snapshot()["label_sets"][0])],
    )
    plan = plan_label_bundle_import(
        bundle,
        [],
        output_dir=str(tmp_path / "labels"),
        data_dir=str(tmp_path),
    )
    assert plan.valid
    assert plan.actions[0].action == "missing"
    assert plan.actions[0].bundle_filename == "missing.mat"
    assert plan.actions[0].checksum == "f" * 64
    assert commit_label_bundle_import(plan)["missing"] == 1
    assert not (tmp_path / "labels").exists()


def test_bundle_import_rolls_back_already_replaced_files_on_write_error(
    tmp_path: Path,
    monkeypatch,
) -> None:
    first = _project_file(tmp_path / "first", name="one.mat", raw=b"1234")
    second = _project_file(tmp_path / "second", name="two.mat", raw=b"5678")
    bundle = build_label_bundle(
        "labeler-a",
        [
            (hashlib.sha256(path.read_bytes()).hexdigest(), path.name, _database_snapshot()["label_sets"][0])
            for path in (first, second)
        ],
    )
    label_dir = tmp_path / "labels"
    plan = plan_label_bundle_import(
        bundle,
        [str(first), str(second)],
        output_dir=str(label_dir),
        data_dir=str(tmp_path),
    )
    assert plan.valid
    targets = [Path(action.target_annotation_path) for action in plan.actions]
    real_replace = os.replace

    def fail_second_staged_replace(source, target):
        if str(source).endswith(".bundle-import.tmp") and Path(target) == targets[1]:
            raise OSError("simulated second replacement failure")
        return real_replace(source, target)

    monkeypatch.setattr(
        "labeling_tool.io.label_bundle_io.os.replace",
        fail_second_staged_replace,
    )
    with pytest.raises(OSError, match="simulated"):
        commit_label_bundle_import(plan)
    assert not targets[0].exists()
    assert not targets[1].exists()
    assert not list(label_dir.glob("*.bundle-import.tmp"))
