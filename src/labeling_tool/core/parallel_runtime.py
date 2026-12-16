# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Bounded thread parallelism for independent signal-analysis tasks."""

from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
import os
from typing import Callable, Iterable, TypeVar


COMPUTE_THREADS_ENV = "LABEL_TOOL_COMPUTE_THREADS"
# Opt in to extra workers on systems where the workload benefits from them.
DEFAULT_MAX_COMPUTE_THREADS = 1
_POLL_INTERVAL_S = 0.05
_T = TypeVar("_T")
_R = TypeVar("_R")


def resolve_compute_threads(
    max_workers: int | None = None,
    *,
    task_count: int | None = None,
) -> int:
    """Resolve a bounded worker count from an explicit value or the environment."""

    if max_workers is None:
        raw_value = os.getenv(COMPUTE_THREADS_ENV)
        if raw_value not in (None, ""):
            try:
                max_workers = int(raw_value)
            except (TypeError, ValueError):
                max_workers = None
    if max_workers is None:
        cpu_count = max(1, int(os.cpu_count() or 1))
        max_workers = min(DEFAULT_MAX_COMPUTE_THREADS, cpu_count)
    resolved = max(1, int(max_workers))
    if task_count is not None:
        resolved = min(resolved, max(1, int(task_count)))
    return resolved


def _cancel_requested(callback: Callable[[], bool] | None) -> bool:
    return bool(callback is not None and callback())


def parallel_map_ordered(
    function: Callable[[_T], _R],
    items: Iterable[_T],
    *,
    max_workers: int | None = None,
    cancel_callback: Callable[[], bool] | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
    thread_name_prefix: str = "label-tool-compute",
) -> list[_R]:
    """Evaluate independent items concurrently and return input-order results.

    Cancellation is polled while waiting for futures.  Completed results are
    stored by input position so parallel completion order never changes the
    numerical result layout expected by ML windows and metric timelines.
    """

    item_list = list(items)
    total = len(item_list)
    if total == 0:
        return []
    workers = resolve_compute_threads(max_workers, task_count=total)
    if workers <= 1:
        results: list[_R] = []
        for completed, item in enumerate(item_list, start=1):
            if _cancel_requested(cancel_callback):
                raise InterruptedError("Computation canceled by user.")
            results.append(function(item))
            if progress_callback is not None:
                progress_callback(completed, total)
        return results

    results_by_index: list[_R | None] = [None] * total
    executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix=thread_name_prefix)
    futures: dict[Future[_R], int] = {}
    try:
        futures = {
            executor.submit(function, item): index
            for index, item in enumerate(item_list)
        }
        pending = set(futures)
        completed = 0
        while pending:
            if _cancel_requested(cancel_callback):
                for future in pending:
                    future.cancel()
                raise InterruptedError("Computation canceled by user.")
            done, pending = wait(
                pending,
                timeout=_POLL_INTERVAL_S,
                return_when=FIRST_COMPLETED,
            )
            for future in done:
                results_by_index[futures[future]] = future.result()
                completed += 1
                if progress_callback is not None:
                    progress_callback(completed, total)
    except BaseException:
        for future in futures:
            future.cancel()
        raise
    finally:
        executor.shutdown(wait=True, cancel_futures=True)

    return [result for result in results_by_index]  # type: ignore[misc]
