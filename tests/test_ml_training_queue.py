# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Tests for the persistent unattended ML training queue."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from labeling_tool.ml.training_queue import (
    QUEUE_STATUS_CANCELLED,
    QUEUE_STATUS_COMPLETED,
    QUEUE_STATUS_FAILED,
    QUEUE_STATUS_INTERRUPTED,
    QUEUE_STATUS_QUEUED,
    QUEUE_STATUS_RUNNING,
    TrainingQueueError,
    TrainingQueueStore,
)


def _request(model_path: Path) -> dict[str, object]:
    return {
        "schema_version": 1,
        "operation": "train",
        "model_path": str(model_path),
        "model_type": "rf_only",
        "target_mode": "stability_only",
        "config": {"selected_feature_names": ["rms", "zcr"]},
    }


def _add(store: TrainingQueueStore, model_path: Path):
    return store.add(
        display_name=model_path.stem,
        request_payload=_request(model_path),
        audit_signature=f"audit:{model_path.name}",
        audit_summary={"estimated_windows": 120},
    )


def test_queue_persists_requests_and_state_transitions(tmp_path: Path) -> None:
    queue_path = tmp_path / "queue.json"
    store = TrainingQueueStore(queue_path)
    first = _add(store, tmp_path / "first.pkl")
    second = _add(store, tmp_path / "second.pkl")

    assert store.next_queued() == first
    running = store.mark_running(first.item_id)
    assert running.status == QUEUE_STATUS_RUNNING
    assert running.attempts == 1
    completed = store.mark_completed(
        first.item_id,
        result_summary={"model_path": first.model_path, "macro_f1": 0.91},
    )

    restored = TrainingQueueStore(queue_path)
    restored.load()

    assert restored.items[0].status == QUEUE_STATUS_COMPLETED
    assert restored.items[0].result_summary == {
        "model_path": first.model_path,
        "macro_f1": 0.91,
    }
    assert restored.next_queued().item_id == second.item_id
    assert completed.finished_at_utc


def test_queue_recovers_a_running_item_as_interrupted(tmp_path: Path) -> None:
    queue_path = tmp_path / "queue.json"
    store = TrainingQueueStore(queue_path)
    item = _add(store, tmp_path / "model.pkl")
    store.mark_running(item.item_id)

    restored = TrainingQueueStore(queue_path)
    restored.load()

    assert restored.items[0].status == QUEUE_STATUS_INTERRUPTED
    assert "application closed" in restored.items[0].error_message.lower()
    persisted = json.loads(queue_path.read_text(encoding="utf-8"))
    assert persisted["items"][0]["status"] == QUEUE_STATUS_INTERRUPTED


def test_queue_retries_failures_without_changing_the_request(tmp_path: Path) -> None:
    store = TrainingQueueStore(tmp_path / "queue.json")
    item = _add(store, tmp_path / "model.pkl")
    original_request = dict(item.request_payload)
    store.mark_running(item.item_id)
    failed = store.mark_failed(item.item_id, "Synthetic failure")

    assert failed.status == QUEUE_STATUS_FAILED
    queued = store.requeue(item.item_id)

    assert queued.status == QUEUE_STATUS_QUEUED
    assert queued.request_payload == original_request
    assert queued.attempts == 1


def test_cancelled_item_can_be_retried_without_starting_later_items(
    tmp_path: Path,
) -> None:
    store = TrainingQueueStore(tmp_path / "queue.json")
    first = _add(store, tmp_path / "first.pkl")
    second = _add(store, tmp_path / "second.pkl")
    store.mark_running(first.item_id)

    cancelled = store.mark_cancelled(first.item_id)

    assert cancelled.status == QUEUE_STATUS_CANCELLED
    assert store.next_queued().item_id == second.item_id
    assert store.requeue(first.item_id).status == QUEUE_STATUS_QUEUED


def test_queue_rejects_duplicate_output_paths(tmp_path: Path) -> None:
    store = TrainingQueueStore(tmp_path / "queue.json")
    model_path = tmp_path / "model.pkl"
    _add(store, model_path)

    with pytest.raises(TrainingQueueError, match="already uses"):
        _add(store, model_path)


def test_queue_rejects_duplicate_output_paths_from_persisted_data(
    tmp_path: Path,
) -> None:
    queue_path = tmp_path / "queue.json"
    store = TrainingQueueStore(queue_path)
    first = _add(store, tmp_path / "model.pkl")
    payload = json.loads(queue_path.read_text(encoding="utf-8"))
    duplicate = dict(first.to_payload())
    duplicate["item_id"] = "different-id"
    payload["items"].append(duplicate)
    queue_path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(TrainingQueueError, match="duplicate model output"):
        TrainingQueueStore(queue_path).load()


def test_clear_finished_keeps_pending_items(tmp_path: Path) -> None:
    store = TrainingQueueStore(tmp_path / "queue.json")
    completed = _add(store, tmp_path / "completed.pkl")
    queued = _add(store, tmp_path / "queued.pkl")
    store.mark_running(completed.item_id)
    store.mark_completed(completed.item_id, result_summary={})

    assert store.clear_finished() == 1
    assert [item.item_id for item in store.items] == [queued.item_id]


def test_queue_rejects_malformed_persistence(tmp_path: Path) -> None:
    queue_path = tmp_path / "queue.json"
    queue_path.write_text('{"schema_version": 1, "items": [42]}', encoding="utf-8")

    with pytest.raises(TrainingQueueError, match="non-object"):
        TrainingQueueStore(queue_path).load()
