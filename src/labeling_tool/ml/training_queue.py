# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Persistent queue state for unattended, sequential ML training runs.

The queue deliberately contains fully serialized :class:`TrainingRequest`
payloads. Changing the GUI after an item was added therefore cannot silently
change that queued experiment. Execution remains a UI concern; this module is
Qt-free so persistence and state transitions can be tested independently.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Any, Mapping
from uuid import uuid4

from labeling_tool import runtime_config
from labeling_tool.atomic_io import atomic_write_json


TRAINING_QUEUE_SCHEMA_VERSION = 1
TRAINING_QUEUE_ENV = "LABEL_TOOL_ML_TRAINING_QUEUE"

QUEUE_STATUS_QUEUED = "queued"
QUEUE_STATUS_RUNNING = "running"
QUEUE_STATUS_COMPLETED = "completed"
QUEUE_STATUS_FAILED = "failed"
QUEUE_STATUS_CANCELLED = "cancelled"
QUEUE_STATUS_INTERRUPTED = "interrupted"

QUEUE_STATUSES = frozenset(
    {
        QUEUE_STATUS_QUEUED,
        QUEUE_STATUS_RUNNING,
        QUEUE_STATUS_COMPLETED,
        QUEUE_STATUS_FAILED,
        QUEUE_STATUS_CANCELLED,
        QUEUE_STATUS_INTERRUPTED,
    }
)
QUEUE_RETRYABLE_STATUSES = frozenset(
    {
        QUEUE_STATUS_FAILED,
        QUEUE_STATUS_CANCELLED,
        QUEUE_STATUS_INTERRUPTED,
    }
)
QUEUE_FINISHED_STATUSES = frozenset(
    {
        QUEUE_STATUS_COMPLETED,
        *QUEUE_RETRYABLE_STATUSES,
    }
)


class TrainingQueueError(RuntimeError):
    """Raised when queue data or a requested state transition is invalid."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _normalized_model_path(path: str | os.PathLike[str]) -> str:
    return os.path.normcase(os.path.abspath(os.path.expanduser(str(path))))


def default_training_queue_path() -> Path:
    """Return the per-user queue path, isolated with runtime settings in tests."""

    explicit = os.getenv(TRAINING_QUEUE_ENV)
    if explicit:
        return Path(explicit).expanduser().resolve(strict=False)
    return runtime_config.RUNTIME_CONFIG_PATH.with_name(
        "ml_training_queue.json"
    ).resolve(strict=False)


@dataclass(frozen=True)
class TrainingQueueItem:
    """One immutable request plus mutable-by-replacement execution metadata."""

    item_id: str
    display_name: str
    created_at_utc: str
    request_payload: Mapping[str, Any]
    audit_signature: str
    audit_summary: Mapping[str, Any]
    status: str = QUEUE_STATUS_QUEUED
    attempts: int = 0
    started_at_utc: str | None = None
    finished_at_utc: str | None = None
    error_message: str | None = None
    result_summary: Mapping[str, Any] | None = None

    @property
    def model_path(self) -> str:
        return str(self.request_payload.get("model_path") or "")

    def to_payload(self) -> dict[str, Any]:
        return {
            "item_id": self.item_id,
            "display_name": self.display_name,
            "created_at_utc": self.created_at_utc,
            "request_payload": dict(self.request_payload),
            "audit_signature": self.audit_signature,
            "audit_summary": dict(self.audit_summary),
            "status": self.status,
            "attempts": self.attempts,
            "started_at_utc": self.started_at_utc,
            "finished_at_utc": self.finished_at_utc,
            "error_message": self.error_message,
            "result_summary": (
                dict(self.result_summary)
                if self.result_summary is not None
                else None
            ),
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "TrainingQueueItem":
        item_id = str(payload.get("item_id") or "").strip()
        display_name = str(payload.get("display_name") or "").strip()
        created_at_utc = str(payload.get("created_at_utc") or "").strip()
        request_payload = payload.get("request_payload")
        audit_signature = str(payload.get("audit_signature") or "").strip()
        audit_summary = payload.get("audit_summary")
        status = str(payload.get("status") or "").strip().lower()
        if not item_id or not display_name or not created_at_utc:
            raise TrainingQueueError("A queue item is missing its identity metadata.")
        if not isinstance(request_payload, Mapping):
            raise TrainingQueueError(
                f"Queue item {item_id} contains no training request."
            )
        if str(request_payload.get("operation") or "train") != "train":
            raise TrainingQueueError(
                f"Queue item {item_id} is not a training request."
            )
        if not str(request_payload.get("model_path") or "").strip():
            raise TrainingQueueError(
                f"Queue item {item_id} contains no model output path."
            )
        if not audit_signature:
            raise TrainingQueueError(
                f"Queue item {item_id} contains no audit signature."
            )
        if not isinstance(audit_summary, Mapping):
            raise TrainingQueueError(
                f"Queue item {item_id} contains no audit summary."
            )
        if status not in QUEUE_STATUSES:
            raise TrainingQueueError(
                f"Queue item {item_id} has an unknown status: {status!r}."
            )
        result_summary = payload.get("result_summary")
        if result_summary is not None and not isinstance(result_summary, Mapping):
            raise TrainingQueueError(
                f"Queue item {item_id} has an invalid result summary."
            )
        try:
            attempts = max(0, int(payload.get("attempts") or 0))
        except (TypeError, ValueError) as exc:
            raise TrainingQueueError(
                f"Queue item {item_id} has an invalid attempt count."
            ) from exc
        return cls(
            item_id=item_id,
            display_name=display_name,
            created_at_utc=created_at_utc,
            request_payload=dict(request_payload),
            audit_signature=audit_signature,
            audit_summary=dict(audit_summary),
            status=status,
            attempts=attempts,
            started_at_utc=(
                str(payload.get("started_at_utc"))
                if payload.get("started_at_utc")
                else None
            ),
            finished_at_utc=(
                str(payload.get("finished_at_utc"))
                if payload.get("finished_at_utc")
                else None
            ),
            error_message=(
                str(payload.get("error_message"))
                if payload.get("error_message")
                else None
            ),
            result_summary=(
                dict(result_summary) if result_summary is not None else None
            ),
        )


class TrainingQueueStore:
    """Load, validate, and atomically persist ordered training requests."""

    def __init__(self, path: str | os.PathLike[str] | None = None) -> None:
        self.path = Path(path or default_training_queue_path()).expanduser().resolve(
            strict=False
        )
        self._items: list[TrainingQueueItem] = []

    @property
    def items(self) -> tuple[TrainingQueueItem, ...]:
        return tuple(self._items)

    def load(self) -> tuple[TrainingQueueItem, ...]:
        """Load the queue and mark a former in-process run as interrupted."""

        if not self.path.exists():
            self._items = []
            return self.items
        try:
            with self.path.open("r", encoding="utf-8") as handle:
                payload = json.load(handle)
        except (OSError, ValueError) as exc:
            raise TrainingQueueError(
                f"Training queue could not be read from {self.path}: {exc}"
            ) from exc
        if not isinstance(payload, Mapping):
            raise TrainingQueueError("Training queue root must be a JSON object.")
        try:
            schema_version = int(payload.get("schema_version") or 0)
        except (TypeError, ValueError) as exc:
            raise TrainingQueueError(
                "Training queue schema version must be an integer."
            ) from exc
        if schema_version != TRAINING_QUEUE_SCHEMA_VERSION:
            raise TrainingQueueError(
                "Unsupported training queue schema version: "
                f"{schema_version}."
            )
        raw_items = payload.get("items")
        if not isinstance(raw_items, list):
            raise TrainingQueueError("Training queue must contain an items list.")
        items = [
            TrainingQueueItem.from_payload(item)
            for item in raw_items
            if isinstance(item, Mapping)
        ]
        if len(items) != len(raw_items):
            raise TrainingQueueError("Training queue contains a non-object item.")
        item_ids = [item.item_id for item in items]
        if len(item_ids) != len(set(item_ids)):
            raise TrainingQueueError("Training queue contains duplicate item IDs.")
        model_paths = [
            _normalized_model_path(item.model_path)
            for item in items
        ]
        if len(model_paths) != len(set(model_paths)):
            raise TrainingQueueError(
                "Training queue contains duplicate model output paths."
            )

        recovered = False
        recovered_items: list[TrainingQueueItem] = []
        for item in items:
            if item.status == QUEUE_STATUS_RUNNING:
                recovered = True
                item = replace(
                    item,
                    status=QUEUE_STATUS_INTERRUPTED,
                    finished_at_utc=_utc_now(),
                    error_message=(
                        "The application closed while this training run was active."
                    ),
                )
            recovered_items.append(item)
        if recovered:
            self._persist_items(recovered_items)
        self._items = recovered_items
        return self.items

    def add(
        self,
        *,
        display_name: str,
        request_payload: Mapping[str, Any],
        audit_signature: str,
        audit_summary: Mapping[str, Any],
    ) -> TrainingQueueItem:
        """Append one audited snapshot, rejecting ambiguous output collisions."""

        raw_model_path = str(request_payload.get("model_path") or "").strip()
        if not raw_model_path:
            raise TrainingQueueError("The queued request has no model output path.")
        model_path = _normalized_model_path(raw_model_path)
        for existing in self._items:
            if _normalized_model_path(existing.model_path) == model_path:
                raise TrainingQueueError(
                    "A queue item already uses this model output path. Remove it "
                    "or choose a different output before adding the run again."
                )
        item = TrainingQueueItem(
            item_id=uuid4().hex,
            display_name=str(display_name or Path(model_path).stem).strip(),
            created_at_utc=_utc_now(),
            request_payload=dict(request_payload),
            audit_signature=str(audit_signature),
            audit_summary=dict(audit_summary),
        )
        # Validate the exact payload we are about to persist.
        TrainingQueueItem.from_payload(item.to_payload())
        updated_items = [*self._items, item]
        self._persist_items(updated_items)
        self._items = updated_items
        return item

    def next_queued(self) -> TrainingQueueItem | None:
        return next(
            (
                item
                for item in self._items
                if item.status == QUEUE_STATUS_QUEUED
            ),
            None,
        )

    def get(self, item_id: str) -> TrainingQueueItem:
        for item in self._items:
            if item.item_id == item_id:
                return item
        raise TrainingQueueError(f"Unknown training queue item: {item_id}")

    def mark_running(self, item_id: str) -> TrainingQueueItem:
        item = self.get(item_id)
        if item.status != QUEUE_STATUS_QUEUED:
            raise TrainingQueueError(
                f"Only queued items can start, not {item.status}."
            )
        return self._replace_item(
            replace(
                item,
                status=QUEUE_STATUS_RUNNING,
                attempts=item.attempts + 1,
                started_at_utc=_utc_now(),
                finished_at_utc=None,
                error_message=None,
                result_summary=None,
            )
        )

    def mark_completed(
        self,
        item_id: str,
        *,
        result_summary: Mapping[str, Any],
    ) -> TrainingQueueItem:
        return self._finish_running_item(
            item_id,
            status=QUEUE_STATUS_COMPLETED,
            result_summary=dict(result_summary),
        )

    def mark_failed(self, item_id: str, message: str) -> TrainingQueueItem:
        return self._finish_running_item(
            item_id,
            status=QUEUE_STATUS_FAILED,
            error_message=str(message or "Training failed."),
        )

    def mark_cancelled(
        self,
        item_id: str,
        message: str = "Cancelled by user.",
    ) -> TrainingQueueItem:
        return self._finish_running_item(
            item_id,
            status=QUEUE_STATUS_CANCELLED,
            error_message=message,
        )

    def mark_interrupted(self, item_id: str, message: str) -> TrainingQueueItem:
        return self._finish_running_item(
            item_id,
            status=QUEUE_STATUS_INTERRUPTED,
            error_message=message,
        )

    def requeue(self, item_id: str) -> TrainingQueueItem:
        item = self.get(item_id)
        if item.status not in QUEUE_RETRYABLE_STATUSES:
            raise TrainingQueueError(
                "Only failed, cancelled, or interrupted items can be queued again."
            )
        return self._replace_item(
            replace(
                item,
                status=QUEUE_STATUS_QUEUED,
                started_at_utc=None,
                finished_at_utc=None,
                error_message=None,
                result_summary=None,
            )
        )

    def remove(self, item_id: str) -> None:
        item = self.get(item_id)
        if item.status == QUEUE_STATUS_RUNNING:
            raise TrainingQueueError("A running queue item cannot be removed.")
        updated_items = [
            value for value in self._items if value.item_id != item_id
        ]
        self._persist_items(updated_items)
        self._items = updated_items

    def clear_finished(self) -> int:
        before = len(self._items)
        updated_items = [
            item
            for item in self._items
            if item.status not in QUEUE_FINISHED_STATUSES
        ]
        removed = before - len(updated_items)
        if removed:
            self._persist_items(updated_items)
            self._items = updated_items
        return removed

    def _finish_running_item(
        self,
        item_id: str,
        *,
        status: str,
        error_message: str | None = None,
        result_summary: Mapping[str, Any] | None = None,
    ) -> TrainingQueueItem:
        item = self.get(item_id)
        if item.status != QUEUE_STATUS_RUNNING:
            raise TrainingQueueError(
                f"Only a running item can finish, not {item.status}."
            )
        return self._replace_item(
            replace(
                item,
                status=status,
                finished_at_utc=_utc_now(),
                error_message=error_message,
                result_summary=result_summary,
            )
        )

    def _replace_item(self, replacement: TrainingQueueItem) -> TrainingQueueItem:
        updated_items = [
            replacement if item.item_id == replacement.item_id else item
            for item in self._items
        ]
        self._persist_items(updated_items)
        self._items = updated_items
        return replacement

    def _persist_items(self, items: list[TrainingQueueItem]) -> None:
        atomic_write_json(
            self.path,
            {
                "schema_version": TRAINING_QUEUE_SCHEMA_VERSION,
                "items": [item.to_payload() for item in items],
            },
            sort_keys=True,
            backup=True,
        )


__all__ = [
    "QUEUE_FINISHED_STATUSES",
    "QUEUE_RETRYABLE_STATUSES",
    "QUEUE_STATUS_CANCELLED",
    "QUEUE_STATUS_COMPLETED",
    "QUEUE_STATUS_FAILED",
    "QUEUE_STATUS_INTERRUPTED",
    "QUEUE_STATUS_QUEUED",
    "QUEUE_STATUS_RUNNING",
    "TrainingQueueError",
    "TrainingQueueItem",
    "TrainingQueueStore",
    "default_training_queue_path",
]
