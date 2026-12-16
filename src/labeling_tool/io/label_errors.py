# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Typed errors and the load-status model for annotation label files.

These types make every saved-label outcome explicit. Loaders must never map
an unreadable, unsupported, or mismatched label file to "no labels": that
silently discards user work and invites overwriting a recoverable file.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any


class AnnotationFileError(Exception):
    """Base class for annotation label file problems tied to one path."""

    def __init__(self, path: str, message: str) -> None:
        super().__init__(f"{message} ({path})")
        self.path = str(path)
        self.message = str(message)


class AnnotationParseError(AnnotationFileError):
    """The file is unreadable, not JSON, or structurally not a valid annotation."""


class UnsupportedAnnotationSchemaError(AnnotationFileError):
    """The file is an annotation JSON, but its schema version is not supported."""

    def __init__(self, path: str, message: str, *, found_version: Any = None) -> None:
        super().__init__(path, message)
        self.found_version = found_version


class AnnotationSourceMismatchError(AnnotationFileError):
    """The annotation belongs to a different version of the measurement file."""


class AnnotationOverwriteError(AnnotationFileError):
    """Saving would overwrite an invalid or foreign annotation file."""


class LabelLoadStatus(StrEnum):
    """Outcome classes for resolving saved labels of one measurement."""

    LOADED = "loaded"
    MISSING = "missing"
    CORRUPT = "corrupt"
    UNSUPPORTED_SCHEMA = "unsupported_schema"
    SOURCE_MISMATCH = "source_mismatch"
    LENGTH_MISMATCH = "length_mismatch"
    AMBIGUOUS = "ambiguous"


@dataclass(frozen=True)
class LabelLoadResult:
    """Outcome of resolving and loading saved labels for one measurement.

    ``path`` is the label file that was inspected (for ``MISSING`` the
    canonical path that did not exist). ``target_path`` is where a save for
    this measurement would be written; for ``SOURCE_MISMATCH`` it diverges
    from ``path`` so the mismatched file cannot be overwritten.
    """

    status: LabelLoadStatus
    tracks: Any | None
    path: str
    target_path: str
    backup_path: str | None = None
    error: str | None = None
    expected_n_samples: int | None = None
    candidates: tuple[dict[str, Any], ...] = ()

    @property
    def blocks_loading(self) -> bool:
        """Whether the saved-label state must be resolved before normal use."""

        return self.status not in (LabelLoadStatus.LOADED, LabelLoadStatus.MISSING)


class LabelLoadError(Exception):
    """Raised when a measurement must not open because its saved labels are unusable.

    Carries the :class:`LabelLoadResult` so recovery flows can offer
    restore/quarantine choices without re-resolving the file.
    """

    def __init__(self, result: LabelLoadResult, message: str) -> None:
        super().__init__(message)
        self.result = result
