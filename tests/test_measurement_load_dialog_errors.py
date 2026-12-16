# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""The load dialog must preserve typed errors across the worker thread."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest import mock

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from PySide6 import QtWidgets

from labeling_tool.io.label_errors import (
    LabelLoadError,
    LabelLoadResult,
    LabelLoadStatus,
)
from labeling_tool.ui.dialogs import (
    measurement_load_dialog as mld,
)


@pytest.fixture(scope="module")
def qt_app():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    yield app


def test_label_load_error_survives_worker_thread(qt_app) -> None:
    result = LabelLoadResult(
        status=LabelLoadStatus.CORRUPT,
        tracks=None,
        path="/labels/x.json",
        target_path="/labels/x.json",
        error="boom",
    )

    def fake_loader(file_path, **kwargs):
        raise LabelLoadError(result, "saved labels unusable")

    with mock.patch(
        "labeling_tool.ui.document_loader.load_measurement_document",
        side_effect=fake_loader,
    ):
        with pytest.raises(LabelLoadError) as exc_info:
            mld.run_measurement_load_dialog(
                None, "/fake/file.mat", data_dir=None, output_dir=None
            )

    assert exc_info.value.result.status is LabelLoadStatus.CORRUPT
    assert exc_info.value.result.path == "/labels/x.json"


def test_untyped_error_is_still_raised(qt_app) -> None:
    def fake_loader(file_path, **kwargs):
        raise RuntimeError("plain failure")

    with mock.patch(
        "labeling_tool.ui.document_loader.load_measurement_document",
        side_effect=fake_loader,
    ):
        with pytest.raises(RuntimeError, match="plain failure"):
            mld.run_measurement_load_dialog(
                None, "/fake/file.mat", data_dir=None, output_dir=None
            )


def test_load_anyway_flag_reaches_the_loader(qt_app) -> None:
    captured: dict = {}

    def fake_loader(file_path, **kwargs):
        captured.update(kwargs)
        return object()

    with mock.patch(
        "labeling_tool.ui.document_loader.load_measurement_document",
        side_effect=fake_loader,
    ):
        document = mld.run_measurement_load_dialog(
            None,
            "/fake/file.mat",
            data_dir=None,
            output_dir=None,
            allow_length_mismatch=True,
        )

    assert document is not None
    assert captured.get("allow_length_mismatch") is True


def test_temporary_metadata_reaches_the_loader(qt_app) -> None:
    captured: dict = {}

    def fake_loader(file_path, **kwargs):
        captured.update(kwargs)
        return object()

    with mock.patch(
        "labeling_tool.ui.document_loader.load_measurement_document",
        side_effect=fake_loader,
    ):
        mld.run_measurement_load_dialog(
            None,
            "/fake/file.mat",
            data_dir=None,
            output_dir=None,
            metadata_overrides={"rpm": 2400.0},
        )

    assert captured.get("metadata_overrides") == {"rpm": 2400.0}
