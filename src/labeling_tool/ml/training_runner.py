# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Out-of-process runner for ML training and permutation importance.

The runner accepts one JSON request path and writes a JSON-lines protocol to
stdout. Computational code is redirected to stderr so the protocol remains
machine-readable even when legacy ML functions print diagnostic messages.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager, redirect_stdout
from dataclasses import replace
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import sys
import tempfile
import threading
import traceback
from typing import Any, Iterator, Mapping, Sequence

from labeling_tool import __version__
from labeling_tool.atomic_io import (
    atomic_write_bytes,
    atomic_write_json,
)
from labeling_tool.ml.model_reporting import (
    write_model_evaluation_reports,
)
from labeling_tool.ml.workbench_analysis import (
    compare_candidate_to_global_baseline,
)
from labeling_tool.ml.model_gate import (
    collect_runtime_versions,
)
from labeling_tool.ml.training_selection import (
    FILE_ELIGIBILITY_ALL,
    normalize_file_eligibility,
    normalize_training_labeler_ids,
    select_training_label_sets,
)
from labeling_tool.services.ml_workbench_service import (
    PermutationImportanceRequest,
    TrainingRequest,
    WorkbenchValidationError,
    audit_training_data,
    build_permutation_importance_request,
    read_bundle_split_manifest,
    run_permutation_importance,
    run_training,
    write_run_record,
)
from labeling_tool.services.machine_identity import (
    annotation_machine_scope,
    annotation_machine_name,
    annotation_matches_machine_scopes,
    machine_slug,
    normalize_machine_scopes,
)


EXIT_SUCCESS = 0
EXIT_ERROR = 1
EXIT_CANCELLED = 2
HEARTBEAT_INTERVAL_SECONDS = 30.0


class RunnerCancelled(Exception):
    """Raised after the parent requests graceful process termination."""


class JsonlEmitter:
    """Thread-safe JSONL event writer with a repeating progress heartbeat."""

    def __init__(
        self,
        *,
        output=None,
        heartbeat_interval: float = HEARTBEAT_INTERVAL_SECONDS,
    ) -> None:
        self._output = output or sys.stdout
        self._heartbeat_interval = max(0.05, float(heartbeat_interval))
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._heartbeat_thread: threading.Thread | None = None
        self._last_progress: dict[str, Any] = {
            "type": "progress",
            "stage": "starting",
            "message": "Starting ML runner ...",
            "fraction": None,
        }

    def emit(self, event_type: str, **payload: Any) -> None:
        event = {"type": str(event_type), **payload}
        if event_type == "progress":
            self._last_progress = dict(event)
        encoded = json.dumps(
            event,
            ensure_ascii=False,
            sort_keys=True,
            default=str,
        )
        with self._lock:
            self._output.write(encoded + "\n")
            self._output.flush()

    def progress(
        self,
        stage: str,
        message: str,
        fraction: float | None,
    ) -> None:
        self.emit(
            "progress",
            stage=str(stage),
            message=str(message),
            fraction=None if fraction is None else float(fraction),
        )

    def start_heartbeat(self) -> None:
        if self._heartbeat_thread is not None:
            return

        def heartbeat_loop() -> None:
            while not self._stop_event.wait(self._heartbeat_interval):
                event = dict(self._last_progress)
                event["heartbeat"] = True
                self.emit(
                    "progress",
                    stage=event.get("stage", "running"),
                    message=event.get("message", "ML operation is still running ..."),
                    fraction=event.get("fraction"),
                    heartbeat=True,
                )

        self._heartbeat_thread = threading.Thread(
            target=heartbeat_loop,
            name="ml-runner-heartbeat",
            daemon=True,
        )
        self._heartbeat_thread.start()

    def stop_heartbeat(self) -> None:
        self._stop_event.set()
        thread = self._heartbeat_thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=min(1.0, self._heartbeat_interval))


def _load_request_payload(path: str) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError("ML runner request must be a JSON object.")
    return payload


@contextmanager
def _materialized_label_snapshot(
    labels_dir: str,
    *,
    limit_files: int | None,
    machine_scope: str,
    machine_scopes: tuple[str, ...] = (),
    file_eligibility: str = FILE_ELIGIBILITY_ALL,
    labeler_ids: tuple[str, ...] = (),
) -> Iterator[tuple[str, list[dict[str, Any]]]]:
    """Read each selected original once into an immutable run snapshot."""

    selected_scopes = normalize_machine_scopes(
        machine_scopes,
        legacy_scope=machine_scope,
    )
    selected_scope_set = set(selected_scopes)
    normalized_file_eligibility = normalize_file_eligibility(
        file_eligibility
    )
    normalized_labeler_ids = normalize_training_labeler_ids(labeler_ids)
    with tempfile.TemporaryDirectory(prefix="label-tool-ml-snapshot-") as directory:
        manifest: list[dict[str, Any]] = []
        source_paths = [
            os.path.join(labels_dir, name)
            for name in sorted(os.listdir(labels_dir))
            if name.lower().endswith(".json")
            and name.lower() != "scan_cache.json"
        ]
        for source_path in source_paths:
            if limit_files is not None and len(manifest) >= limit_files:
                break
            name = os.path.basename(source_path)
            if not os.path.isfile(source_path):
                continue
            before_stat = os.stat(source_path)
            with open(source_path, "rb") as handle:
                payload = handle.read()
            after_stat = os.stat(source_path)
            if (
                len(payload) != int(before_stat.st_size)
                or int(after_stat.st_size) != int(before_stat.st_size)
                or int(after_stat.st_mtime_ns)
                != int(before_stat.st_mtime_ns)
            ):
                raise RuntimeError(
                    f"Label file changed while the run was starting: {source_path}"
                )
            try:
                document = json.loads(payload.decode("utf-8"))
            except (UnicodeDecodeError, ValueError):
                if (
                    not selected_scope_set
                    and normalized_file_eligibility
                    == FILE_ELIGIBILITY_ALL
                    and not normalized_labeler_ids
                ):
                    atomic_write_bytes(
                        os.path.join(directory, name),
                        payload,
                    )
                    manifest.append(
                        {
                            "path": os.path.abspath(source_path),
                            "name": name,
                            "snapshot_name": name,
                            "mtime_ns": int(before_stat.st_mtime_ns),
                            "size": int(before_stat.st_size),
                            "machine_slug": None,
                            "project_machine_scope": None,
                            "labeler_id": None,
                            "file_tags": [],
                        }
                    )
                continue
            if not isinstance(document, dict):
                continue
            if (
                selected_scope_set
                and not annotation_matches_machine_scopes(
                    document,
                    selected_scopes,
                )
            ):
                continue
            selections, _exclusion_reason = select_training_label_sets(
                document,
                file_eligibility=normalized_file_eligibility,
                labeler_ids=normalized_labeler_ids,
            )
            raw_label_sets = document.get("label_sets")
            needs_projection = (
                isinstance(raw_label_sets, list)
                and len(raw_label_sets) > 1
            )
            for selection in selections:
                if (
                    limit_files is not None
                    and len(manifest) >= limit_files
                ):
                    break
                snapshot_name = name
                snapshot_payload = payload
                if needs_projection:
                    suffix = selection.labeler_id or "legacy"
                    snapshot_name = (
                        f"{Path(name).stem}__training-{suffix}.json"
                    )
                    projected_document = dict(document)
                    projected_document["label_sets"] = [
                        dict(selection.label_set)
                    ]
                    snapshot_payload = json.dumps(
                        projected_document,
                        ensure_ascii=False,
                        sort_keys=True,
                    ).encode("utf-8")
                atomic_write_bytes(
                    os.path.join(directory, snapshot_name),
                    snapshot_payload,
                )
                manifest.append(
                    {
                        "path": os.path.abspath(source_path),
                        "name": name,
                        "snapshot_name": snapshot_name,
                        "mtime_ns": int(before_stat.st_mtime_ns),
                        "size": int(before_stat.st_size),
                            "machine_slug": (
                                machine_slug(
                                    annotation_machine_name(document)
                                )
                                or None
                            ),
                            "project_machine_scope": (
                                annotation_machine_scope(document) or None
                            ),
                        "labeler_id": selection.labeler_id or None,
                        "file_tags": list(selection.file_tags),
                    }
                )
            if limit_files is not None and len(manifest) >= limit_files:
                break
        if not manifest:
            scope_text = (
                "all machines"
                if not selected_scopes
                else "machines " + ", ".join(selected_scopes)
            )
            raise RuntimeError(
                f"No label sets matched the training scope {scope_text}."
            )
        yield directory, manifest


def _analysis_requests_after_training(
    request: TrainingRequest,
    *,
    labels_dir: str,
) -> list[PermutationImportanceRequest]:
    components: tuple[str | None, ...]
    if request.target_mode == "hierarchical_2plus3":
        components = ("engagement", "stability")
    else:
        components = (None,)
    requests: list[PermutationImportanceRequest] = []
    for component in components:
        component_suffix = f".{component}" if component else ""
        output_path = (
            f"{request.model_path}{component_suffix}."
            "permutation_importance.balanced_accuracy-f1_macro.csv"
        )
        requests.append(
            build_permutation_importance_request(
                model_path=request.model_path,
                labels_dir=labels_dir,
                data_dir=request.data_dir,
                output_path=output_path,
                hierarchical_component=component,
                evaluation_mode="test",
            )
        )
    return requests


def _run_training_request(
    request: TrainingRequest,
    *,
    original_payload: Mapping[str, Any],
    emitter: JsonlEmitter,
) -> dict[str, Any]:
    with _materialized_label_snapshot(
        request.labels_dir,
        limit_files=request.limit_files,
        machine_scope=request.machine_scope,
        machine_scopes=request.machine_scopes,
        file_eligibility=request.file_eligibility,
        labeler_ids=request.labeler_ids,
    ) as (snapshot_directory, label_manifest):
        emitter.progress(
            "snapshot",
            f"Captured {len(label_manifest)} label sets for this run.",
            1.0,
        )
        snapshot_request = replace(
            request,
            labels_dir=snapshot_directory,
            # The snapshot already applies the limit.
            limit_files=None,
        )
        audit = audit_training_data(snapshot_request)
        if audit.unresolved_sample_rate_groups:
            machines = ", ".join(
                group.machine_name
                for group in audit.unresolved_sample_rate_groups
            )
            raise WorkbenchValidationError(
                "Training requires explicit confirmation of unresolved "
                f"sample rates for: {machines}. Return to the ML preflight "
                "and review each proposed value."
            )
        training_result = run_training(
            snapshot_request,
            progress_callback=emitter.progress,
        )
        baseline_comparison: dict[str, Any] = {}
        if normalize_machine_scopes(
            request.machine_scopes,
            legacy_scope=request.machine_scope,
        ):
            try:
                baseline_comparison = compare_candidate_to_global_baseline(
                    candidate_model_path=request.model_path,
                    global_model_path=request.global_baseline_path,
                    labels_dir=snapshot_directory,
                    data_dir=request.data_dir,
                    progress_callback=emitter.progress,
                )
            except Exception as exc:
                baseline_comparison = {
                    "status": "unavailable",
                    "reason": str(exc),
                }
        training_result = replace(
            training_result,
            dataset_audit=audit.to_payload(),
            baseline_comparison=baseline_comparison,
        )
        analysis_results: list[dict[str, Any]] = []
        if request.run_analysis_after_training:
            for analysis_request in _analysis_requests_after_training(
                request,
                labels_dir=snapshot_directory,
            ):
                result = run_permutation_importance(
                    analysis_request,
                    progress_callback=emitter.progress,
                )
                analysis_results.append(result.to_payload())
            try:
                write_model_evaluation_reports(request.model_path)
            except Exception as exc:
                emitter.progress(
                    "reporting",
                    f"Analysis finished, but the combined report could not be refreshed: {exc}",
                    None,
                )

    result_payload = {
        **training_result.to_payload(),
        "analysis_results": analysis_results,
    }
    split_manifest = read_bundle_split_manifest(request.model_path)
    run_record_path = write_run_record(
        model_path=request.model_path,
        request_payload=original_payload,
        label_snapshot=label_manifest,
        result_payload=result_payload,
        split_manifest=split_manifest,
    )
    result_payload["run_record_path"] = run_record_path
    return result_payload


def _run_analysis_request(
    request: PermutationImportanceRequest,
    *,
    original_payload: Mapping[str, Any],
    emitter: JsonlEmitter,
) -> dict[str, Any]:
    with _materialized_label_snapshot(
        request.labels_dir,
        limit_files=request.limit_files,
        machine_scope=request.machine_scope,
        machine_scopes=request.machine_scopes,
    ) as (snapshot_directory, label_manifest):
        emitter.progress(
            "snapshot",
            f"Captured {len(label_manifest)} label sets for this analysis.",
            1.0,
        )
        snapshot_request = replace(
            request,
            labels_dir=snapshot_directory,
            limit_files=None,
        )
        result = run_permutation_importance(
            snapshot_request,
            progress_callback=emitter.progress,
        )
    try:
        report_kwargs = (
            {}
            if request.hierarchical_component
            else {"permutation_path": request.output_path}
        )
        write_model_evaluation_reports(request.model_path, **report_kwargs)
    except Exception as exc:
        emitter.progress(
            "reporting",
            f"Importance CSV was written, but the model report could not be refreshed: {exc}",
            None,
        )
    result_payload = result.to_payload()
    run_record_path = request.output_path + ".run.json"
    atomic_write_json(
        run_record_path,
        {
            "run_record_schema_version": 1,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "app_version": __version__,
            "runtime_versions": collect_runtime_versions(),
            "request": dict(original_payload),
            "label_snapshot": [dict(entry) for entry in label_manifest],
            "split_manifest": read_bundle_split_manifest(request.model_path),
            "result": result_payload,
        },
        sort_keys=True,
    )
    result_payload["run_record_path"] = run_record_path
    return result_payload


def run_payload(
    payload: Mapping[str, Any],
    *,
    emitter: JsonlEmitter,
) -> dict[str, Any]:
    operation = str(payload.get("operation") or "")
    if operation == "train":
        request = TrainingRequest.from_payload(payload)
        return _run_training_request(
            request,
            original_payload=payload,
            emitter=emitter,
        )
    if operation == "permutation_importance":
        request = PermutationImportanceRequest.from_payload(payload)
        return _run_analysis_request(
            request,
            original_payload=payload,
            emitter=emitter,
        )
    raise ValueError(f"Unsupported ML runner operation: {operation or '-'}")


def _install_cancel_signal_handlers() -> dict[int, Any]:
    def handle_cancel(_signum, _frame) -> None:
        raise RunnerCancelled("ML operation cancelled.")

    previous_handlers: dict[int, Any] = {}
    for signal_name in ("SIGTERM", "SIGINT"):
        signal_value = getattr(signal, signal_name, None)
        if signal_value is not None:
            previous_handlers[int(signal_value)] = signal.getsignal(signal_value)
            signal.signal(signal_value, handle_cancel)
    return previous_handlers


def _restore_signal_handlers(previous_handlers: Mapping[int, Any]) -> None:
    for signal_value, handler in previous_handlers.items():
        signal.signal(signal_value, handler)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request_path", help="Path to a JSON ML request")
    args = parser.parse_args(argv)

    emitter = JsonlEmitter()
    previous_signal_handlers = _install_cancel_signal_handlers()
    emitter.start_heartbeat()
    try:
        payload = _load_request_payload(args.request_path)
        # All legacy diagnostic output goes to stderr. Only JsonlEmitter writes
        # to stdout, keeping the GUI protocol deterministic.
        with redirect_stdout(sys.stderr):
            result = run_payload(payload, emitter=emitter)
        emitter.emit("result", **result)
        return EXIT_SUCCESS
    except (RunnerCancelled, KeyboardInterrupt) as exc:
        emitter.emit("cancelled", message=str(exc) or "ML operation cancelled.")
        return EXIT_CANCELLED
    except Exception as exc:
        emitter.emit(
            "error",
            message=str(exc),
            traceback=traceback.format_exc(),
        )
        return EXIT_ERROR
    finally:
        emitter.stop_heartbeat()
        _restore_signal_handlers(previous_signal_handlers)


if __name__ == "__main__":
    raise SystemExit(main())
