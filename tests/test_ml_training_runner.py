# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Tests for the ML runner protocol and Qt-side parser."""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from labeling_tool.ml import training_runner  # noqa: E402
from labeling_tool.ml.training_runner import (  # noqa: E402
    EXIT_CANCELLED,
    EXIT_ERROR,
    JsonlEmitter,
    RunnerCancelled,
    main,
)
from labeling_tool.services.ml_workbench_service import (  # noqa: E402
    TrainingDataAudit,
    UnresolvedSampleRateGroup,
    WorkbenchValidationError,
    build_training_request,
)
from labeling_tool.ui.ml_runner_process import (  # noqa: E402
    MlRunnerProcess,
)


def test_jsonl_emitter_writes_structured_progress_and_result() -> None:
    output = io.StringIO()
    emitter = JsonlEmitter(output=output, heartbeat_interval=60.0)

    emitter.progress("training", "Loading data", 0.25)
    emitter.emit("result", model_path="/tmp/model.pkl")

    events = [json.loads(line) for line in output.getvalue().splitlines()]
    assert events[0] == {
        "fraction": 0.25,
        "message": "Loading data",
        "stage": "training",
        "type": "progress",
    }
    assert events[1]["type"] == "result"


def test_qt_parser_discards_logs_and_emits_protocol_events() -> None:
    controller = MlRunnerProcess()
    progress_events: list[tuple[str, str, object]] = []
    results: list[dict] = []
    logs: list[str] = []
    controller.progress.connect(
        lambda stage, message, fraction: progress_events.append(
            (stage, message, fraction)
        )
    )
    controller.result.connect(results.append)
    controller.logMessage.connect(logs.append)

    controller.consume_stdout_text(
        "legacy diagnostic\n"
        '{"type":"progress","stage":"analysis","message":"running","fraction":0.5}\n'
        '{"type":"result","output_path":"importance.csv"}\n'
    )

    assert progress_events == [("analysis", "running", 0.5)]
    assert results[0]["output_path"] == "importance.csv"
    assert logs == ["legacy diagnostic"]


def test_runner_returns_structured_error_for_unknown_operation(
    tmp_path: Path,
    capsys,
) -> None:
    request_path = tmp_path / "request.json"
    request_path.write_text(
        json.dumps({"schema_version": 1, "operation": "unknown"}),
        encoding="utf-8",
    )

    exit_code = main([str(request_path)])

    captured = capsys.readouterr()
    events = [
        json.loads(line)
        for line in captured.out.splitlines()
        if line.strip()
    ]
    assert exit_code == EXIT_ERROR
    assert events[-1]["type"] == "error"
    assert "Unsupported ML runner operation" in events[-1]["message"]


def test_runner_uses_cancelled_exit_code_and_event(
    tmp_path: Path,
    capsys,
    monkeypatch,
) -> None:
    request_path = tmp_path / "request.json"
    request_path.write_text(
        json.dumps({"schema_version": 1, "operation": "train"}),
        encoding="utf-8",
    )

    def cancel_run(*_args, **_kwargs):
        raise RunnerCancelled("cancelled by test")

    monkeypatch.setattr(training_runner, "run_payload", cancel_run)

    exit_code = main([str(request_path)])

    captured = capsys.readouterr()
    events = [
        json.loads(line)
        for line in captured.out.splitlines()
        if line.strip()
    ]
    assert exit_code == EXIT_CANCELLED
    assert events[-1]["type"] == "cancelled"


def test_process_controller_request_file_is_removed_after_cleanup(
    tmp_path: Path,
) -> None:
    controller = MlRunnerProcess()
    request_path = tmp_path / "request.json"
    request_path.write_text("{}", encoding="utf-8")
    controller._request_path = str(request_path)

    controller._cleanup_request_file()

    assert not request_path.exists()
    assert controller._request_path is None


def test_materialized_snapshot_filters_machine_and_limits_after_filtering(
    tmp_path: Path,
) -> None:
    labels_dir = tmp_path / "labels"
    labels_dir.mkdir()
    for index, machine in enumerate(
        ("Machine B", "Machine A", "Machine A"),
        start=1,
    ):
        (labels_dir / f"{index}.json").write_text(
            json.dumps(
                {
                    "measurement": {
                        "machine_name": machine,
                        "relative_source_path": (
                            f"Project/{machine}/{index}.mat"
                        ),
                    }
                }
            ),
            encoding="utf-8",
        )

    with training_runner._materialized_label_snapshot(
        str(labels_dir),
        limit_files=1,
        machine_scope="machine_a",
    ) as (snapshot_dir, manifest):
        snapshot_names = sorted(
            path.name for path in Path(snapshot_dir).glob("*.json")
        )

    assert snapshot_names == ["2.json"]
    assert [entry["name"] for entry in manifest] == ["2.json"]
    assert manifest[0]["machine_slug"] == "machine_a"


def test_materialized_snapshot_separates_equal_aliases_by_project(
    tmp_path: Path,
) -> None:
    labels_dir = tmp_path / "labels"
    labels_dir.mkdir()
    for index, project in enumerate(("Project A", "Project B"), start=1):
        (labels_dir / f"{index}.json").write_text(
            json.dumps(
                {
                    "measurement": {
                        "machine_name": "Machine A",
                        "relative_source_path": (
                            f"{project}/Machine A/{index}.mat"
                        ),
                    }
                }
            ),
            encoding="utf-8",
        )

    with training_runner._materialized_label_snapshot(
        str(labels_dir),
        limit_files=None,
        machine_scope="project-a/machine_a",
    ) as (snapshot_dir, manifest):
        snapshot_names = sorted(
            path.name for path in Path(snapshot_dir).glob("*.json")
        )

    assert snapshot_names == ["1.json"]
    assert manifest[0]["project_machine_scope"] == "project-a/machine_a"


def test_runner_refuses_training_when_sample_rate_is_still_unconfirmed(
    tmp_path: Path,
    monkeypatch,
) -> None:
    labels_dir = tmp_path / "labels"
    data_dir = tmp_path / "data"
    labels_dir.mkdir()
    data_dir.mkdir()
    (labels_dir / "label.json").write_text(
        json.dumps(
            {
                "measurement": {
                    "machine_name": "Example Mill One",
                    "relative_source_path": (
                        "Project/Example Mill One/measurement.mat"
                    ),
                }
            }
        ),
        encoding="utf-8",
    )
    request = build_training_request(
        labels_dir=str(labels_dir),
        data_dir=str(data_dir),
        model_path=str(tmp_path / "model.pkl"),
        target_mode="stability_only",
        run_analysis_after_training=False,
    )
    group = UnresolvedSampleRateGroup(
        machine_slug="example_mill_one",
        machine_name="Example Mill One",
        selected_label_sets=1,
        unique_measurements=1,
        label_files=("label.json",),
        suggested_sample_rate_hz=5_120.0,
        suggestion_source="measurement_metadata_default",
    )
    monkeypatch.setattr(
        training_runner,
        "audit_training_data",
        lambda _request: TrainingDataAudit(
            machine_scope="global",
            machine_scopes=(),
            scanned_label_files=1,
            matched_label_files=1,
            estimated_windows=0,
            class_window_counts={},
            class_file_counts={},
            warnings=("Sample rate confirmation required.",),
            unresolved_sample_rate_groups=(group,),
        ),
    )
    monkeypatch.setattr(
        training_runner,
        "run_training",
        lambda *_args, **_kwargs: pytest.fail(
            "Training must not run before sample-rate confirmation."
        ),
    )

    with pytest.raises(
        WorkbenchValidationError,
        match="explicit confirmation.*Example Mill One",
    ):
        training_runner._run_training_request(
            request,
            original_payload=request.to_payload(),
            emitter=JsonlEmitter(output=io.StringIO()),
        )


def test_materialized_snapshot_combines_selected_machines(
    tmp_path: Path,
) -> None:
    labels_dir = tmp_path / "labels"
    labels_dir.mkdir()
    for index, machine in enumerate(
        ("Machine B", "Machine C", "Machine A"),
        start=1,
    ):
        (labels_dir / f"{index}.json").write_text(
            json.dumps(
                {
                    "measurement": {
                        "machine_name": machine,
                        "relative_source_path": (
                            f"Project/{machine}/{index}.mat"
                        ),
                    }
                }
            ),
            encoding="utf-8",
        )

    with training_runner._materialized_label_snapshot(
        str(labels_dir),
        limit_files=None,
        machine_scope="multiple",
        machine_scopes=("machine_a", "machine_b"),
    ) as (snapshot_dir, manifest):
        snapshot_names = sorted(
            path.name for path in Path(snapshot_dir).glob("*.json")
        )

    assert snapshot_names == ["1.json", "3.json"]
    assert [entry["machine_slug"] for entry in manifest] == [
        "machine_b",
        "machine_a",
    ]


def test_materialized_snapshot_filters_tags_and_projects_labelers(
    tmp_path: Path,
) -> None:
    labels_dir = tmp_path / "labels"
    labels_dir.mkdir()
    (labels_dir / "shared.json").write_text(
        json.dumps(
            {
                "measurement": {
                    "machine_name": "Machine A",
                    "relative_source_path": "Project/Machine A/shared.mat",
                },
                "label_sets": [
                    {
                        "labeler_id": "labeler-a",
                        "file_tags": ["relevant", "usable"],
                    },
                    {
                        "labeler_id": "labeler-b",
                        "file_tags": ["relevant", "usable"],
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    (labels_dir / "excluded.json").write_text(
        json.dumps(
            {
                "measurement": {
                    "machine_name": "Machine A",
                    "relative_source_path": "Project/Machine A/excluded.mat",
                },
                "label_sets": [
                    {
                        "labeler_id": "labeler-a",
                        "file_tags": ["irrelevant", "usable"],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    with training_runner._materialized_label_snapshot(
        str(labels_dir),
        limit_files=None,
        machine_scope="global",
        file_eligibility="relevant_and_usable",
        labeler_ids=("labeler-a", "labeler-b"),
    ) as (snapshot_dir, manifest):
        snapshots = sorted(Path(snapshot_dir).glob("*.json"))
        projected_labelers = [
            json.loads(path.read_text(encoding="utf-8"))["label_sets"][0][
                "labeler_id"
            ]
            for path in snapshots
        ]

    assert projected_labelers == ["labeler-a", "labeler-b"]
    assert [entry["labeler_id"] for entry in manifest] == [
        "labeler-a",
        "labeler-b",
    ]
    assert all(
        entry["file_tags"] == ["relevant", "usable"]
        for entry in manifest
    )
