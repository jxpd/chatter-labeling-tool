# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Tests for the developer-only raw Label JSON page."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

PROJECT_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from PySide6 import QtWidgets

from labeling_tool.runtime_config import build_measurement_identity
from labeling_tool.ui.main_window import PyQtLabelingMainWindow
from labeling_tool.ui.pages import label_json_page
from labeling_tool.ui.pages.label_json_page import LabelJsonPage


def _app() -> QtWidgets.QApplication:
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _tab_labels(window: PyQtLabelingMainWindow) -> list[str]:
    return [window.tabs.tabText(index) for index in range(window.tabs.count())]


def test_label_json_page_shows_exact_current_file_content(
    tmp_path: Path,
    monkeypatch,
) -> None:
    _app()
    data_dir = tmp_path / "measurement_data"
    measurement_path = data_dir / "Project A" / "Machine A" / "measurement.mat"
    measurement_path.parent.mkdir(parents=True)
    measurement_path.write_bytes(b"measurement bytes")
    export_dir = tmp_path / "labels"
    export_dir.mkdir()

    identity = build_measurement_identity(
        str(measurement_path),
        "Machine A",
        data_dir=str(data_dir),
    )
    label_path = export_dir / f"label_{identity['measurement_key']}__user-two.json"
    payload = {
        "schema_version": "2026-07-12",
        "label_model": "process_stability",
        "project_key": identity["project_key"],
        "measurement": {
            "measurement_key": identity["measurement_key"],
            "relative_source_path": identity["relative_path"],
            "source_checksum_sha256": hashlib.sha256(
                measurement_path.read_bytes()
            ).hexdigest(),
            "source_checksum_scope": "source_file_bytes",
        },
        "label_sets": [
            {
                "labeler_id": "user-two",
                "process_segments": [],
                "stability_segments": [],
            }
        ],
    }
    raw_text = json.dumps(payload, indent=4, ensure_ascii=False) + "\n"
    label_path.write_text(raw_text, encoding="utf-8")
    monkeypatch.setattr(label_json_page, "get_default_labeler_id", lambda: "user-two")

    page = LabelJsonPage()
    page.set_context(
        document=SimpleNamespace(
            file_path=str(measurement_path),
            metadata={"machine": "Machine A"},
        ),
        data_dir=str(data_dir),
        export_dir=str(export_dir),
    )

    assert page.text.toPlainText() == raw_text
    assert page.path_label.text() == str(label_path)
    assert "Raw saved label" in page.status_label.text()
    assert page.copy_button.isEnabled()
    assert page.open_file_button.isEnabled()
    page.close()


def test_label_json_tabs_are_visible_only_in_developer_mode(
    tmp_path: Path,
    monkeypatch,
) -> None:
    app = _app()
    data_dir = tmp_path / "measurement_data"
    measurement_path = data_dir / "Project A" / "Machine A" / "measurement.mat"
    measurement_path.parent.mkdir(parents=True)
    measurement_path.touch()
    monkeypatch.setenv("LABEL_TOOL_EXPORT_DIR", str(tmp_path / "labels"))
    monkeypatch.setenv("LABEL_TOOL_DEVELOPER_MODE", "0")

    window = PyQtLabelingMainWindow(str(data_dir))
    app.processEvents()
    assert "Diagnostics" not in _tab_labels(window)
    assert "Label JSON" not in _tab_labels(window)
    assert "ML" not in _tab_labels(window)

    monkeypatch.setenv("LABEL_TOOL_DEVELOPER_MODE", "1")
    window._sync_developer_tab()
    app.processEvents()
    labels = _tab_labels(window)
    assert labels.index("Label JSON") == labels.index("Diagnostics") + 1
    assert labels.index("ML") == labels.index("Label JSON") + 1

    window.tabs.setCurrentWidget(window.label_json_page)
    monkeypatch.setenv("LABEL_TOOL_DEVELOPER_MODE", "0")
    window._sync_developer_tab()
    app.processEvents()
    assert "Diagnostics" not in _tab_labels(window)
    assert "Label JSON" not in _tab_labels(window)
    assert "ML" not in _tab_labels(window)
    assert window.tabs.currentWidget() is window.settings_page
    window.close()
