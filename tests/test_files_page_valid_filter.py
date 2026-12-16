# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Files page visibility tests."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["LABEL_TOOL_SHOW_VALID_FILES_ONLY"] = "0"

PROJECT_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from PySide6 import QtCore, QtGui, QtTest, QtWidgets

from labeling_tool.io.label_io import build_label_json_path
from labeling_tool.label_schema import ENGAGEMENT_MATERIAL_ENTRY
from labeling_tool import runtime_config
from labeling_tool.runtime_config import set_default_labeler_id
from labeling_tool.services.file_scan_service import (
    build_scan_entry,
    build_file_scan_popup_lines,
    calculate_sampling_observability,
    get_sampling_observability_for_scan_entry,
    is_scan_entry_too_short,
    scan_cache_key,
)
from labeling_tool.services import file_scan_service as scan_service
from labeling_tool.services.project_service import ProjectInfo
from labeling_tool.ui.pages.diagnostics_page import DiagnosticsPage
from labeling_tool.ui.pages.files_page import (
    COMMENT_COLUMN_INDEX,
    DURATION_COLUMN_INDEX,
    FILES_PAGE_COLUMN_VISIBILITY_CONFIG_KEY,
    LABEL_AGREEMENT_COLUMN_INDEX,
    LABEL_DISAGREEMENT_COLUMN_INDEX,
    LABEL_COLUMN_INDEX,
    OPTIONAL_COLUMN_DEFAULT_VISIBILITY,
    ROW_MARKER_COLUMN_INDEX,
    ROW_MARKER_COLUMN_PADDING_PX,
    TAGS_COLUMN_INDEX,
    FILE_SET_ALL,
    FILE_SET_REFERENCES,
    FILE_SET_SIMILAR,
    FILE_SET_SIMILAR_LABELED,
    FilesPage,
    FilesStatisticsView,
)
from labeling_tool.ui.pages import files_page as files_page_module
from labeling_tool.services.label_source_engine import (
    LABEL_AGREEMENT_STABILITY_SCOPE_ALL,
    LABEL_AGREEMENT_STABILITY_SCOPE_ENGAGED_BOTH,
    LABEL_AGREEMENT_TRACK_BOTH,
    LABEL_AGREEMENT_TRACK_STABILITY,
    LABEL_AGREEMENT_TRANSITION_AS_IS,
    LABEL_AGREEMENT_TRANSITION_EXCLUDE,
    SAVED_LABEL_SOURCE_ID,
    find_label_source_path_for_file,
)


def _app() -> QtWidgets.QApplication:
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _visible_filenames(page: FilesPage) -> list[str]:
    return [
        page.table.item(row, 1).text()
        for row in range(page.table.rowCount())
        if page.table.item(row, 1) is not None
    ]


def _row_markers(page: FilesPage) -> list[str]:
    return [
        page.table.item(row, 0).text()
        for row in range(page.table.rowCount())
        if page.table.item(row, 0) is not None
    ]


def test_data_exchange_menu_uses_native_platform_push_button() -> None:
    _app()
    page = FilesPage()

    assert isinstance(page.data_exchange_button, QtWidgets.QPushButton)
    assert page.data_exchange_button.menu() is page.data_exchange_menu
    assert page.data_exchange_button.styleSheet() == ""
    page.close()


def test_current_file_index_updates_without_rebuilding_file_table(
    tmp_path: Path,
    monkeypatch,
) -> None:
    _app()
    file_paths = [tmp_path / "a.mat", tmp_path / "b.mat"]
    for path in file_paths:
        path.touch()
    machine_cache = {
        scan_cache_key(str(path)): "TestMachine"
        for path in file_paths
    }
    page = FilesPage()
    page.set_context(
        file_list=[str(path) for path in file_paths],
        current_index=0,
        metadata_cache={},
        machine_cache=machine_cache,
        label_stats_cache={},
        file_status_cache={},
        export_dir=str(tmp_path / "labels"),
        data_dir=str(tmp_path),
    )

    def fail_full_refresh() -> None:
        raise AssertionError("set_current_index must not rebuild all file rows")

    monkeypatch.setattr(page, "refresh", fail_full_refresh)
    page.set_current_index(1)

    rows_by_index = {
        int(page.table.item(row, ROW_MARKER_COLUMN_INDEX).data(QtCore.Qt.UserRole)): row
        for row in range(page.table.rowCount())
    }
    old_row = rows_by_index[0]
    current_row = rows_by_index[1]
    assert page.current_index == 1
    assert page._selected_original_index() == 1
    assert page.table.item(old_row, ROW_MARKER_COLUMN_INDEX).text() != "▶"
    assert page.table.item(current_row, ROW_MARKER_COLUMN_INDEX).text() == "▶"
    assert page.table.item(old_row, 1).font().bold() is False
    assert page.table.item(current_row, 1).font().bold() is True
    assert (
        page.table.item(current_row, 1).background().color()
        == QtGui.QColor("#ccffcc")
    )
    page.close()


def test_label_source_path_resolves_saved_json_and_ignores_csv_labels(tmp_path: Path) -> None:
    measurement = tmp_path / "measurement.mat"
    measurement.touch()
    labels_dir = tmp_path / "labels"
    labels_dir.mkdir()
    set_default_labeler_id("tester")
    saved_path = Path(
        build_label_json_path(
            str(measurement),
            "TestMachine",
            output_dir=str(labels_dir),
            labeler_id="tester",
            data_dir=str(tmp_path),
        )
    )
    saved_path.write_text("{}", encoding="utf-8")
    imported_path = tmp_path / "hand_made_measurement.csv"
    imported_path.write_text("1\n", encoding="utf-8")

    assert find_label_source_path_for_file(
        str(measurement),
        "TestMachine",
        SAVED_LABEL_SOURCE_ID,
        output_dir=str(labels_dir),
        data_dir=str(tmp_path),
    ) == str(saved_path.resolve())
    assert find_label_source_path_for_file(
        str(measurement),
        "TestMachine",
        "imported:hand_made",
    ) is None


def test_file_context_menu_reveals_available_label_file(tmp_path: Path, monkeypatch) -> None:
    _app()
    measurement = tmp_path / "measurement.mat"
    label_path = tmp_path / "label_measurement.json"
    measurement.touch()
    label_path.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(
        files_page_module,
        "find_label_source_path_for_file",
        lambda *_args, **_kwargs: str(label_path),
    )
    page = FilesPage()
    revealed: list[str] = []
    monkeypatch.setattr(page, "_show_file_in_folder", revealed.append)

    menu = page._build_file_context_menu(
        file_index=0,
        file_path=str(measurement),
        machine_name="TestMachine",
        column=LABEL_COLUMN_INDEX,
    )
    actions = {action.text(): action for action in menu.actions() if action.text()}

    assert "Show Label in Folder" in actions
    actions["Show Label in Folder"].trigger()
    assert revealed == [str(label_path)]

    monkeypatch.setattr(
        files_page_module,
        "find_label_source_path_for_file",
        lambda *_args, **_kwargs: None,
    )
    page._clear_file_page_caches()
    unavailable_menu = page._build_file_context_menu(
        file_index=0,
        file_path=str(measurement),
        machine_name="TestMachine",
        column=LABEL_COLUMN_INDEX,
    )
    assert "Show Label in Folder" not in {
        action.text() for action in unavailable_menu.actions()
    }
    page.close()


def test_files_page_can_hide_too_short_scan_entries(tmp_path: Path) -> None:
    _app()
    file_paths = [
        tmp_path / "valid.mat",
        tmp_path / "short.mat",
        tmp_path / "metadata_short.mat",
        tmp_path / "unscanned.mat",
        tmp_path / "error.mat",
    ]
    for path in file_paths:
        path.touch()

    file_status_cache = {
        scan_cache_key(str(file_paths[0])): {
            "status": "valid",
            "duration": 1.0,
            "batches": 2,
        },
        scan_cache_key(str(file_paths[1])): {
            "status": "short",
            "duration": 0.1,
            "batches": 1,
        },
        scan_cache_key(str(file_paths[2])): {
            "status": "metadata_missing",
            "duration": 0.1,
            "batches": 1,
            "too_short": True,
            "missing_metadata": ["RPM"],
        },
        scan_cache_key(str(file_paths[4])): {
            "status": "error",
            "duration": 0.0,
            "batches": 0,
            "error": "test",
        },
    }
    machine_cache = {scan_cache_key(str(path)): "TestMachine" for path in file_paths}

    page = FilesPage()
    page.set_context(
        file_list=[str(path) for path in file_paths],
        current_index=0,
        metadata_cache={},
        machine_cache=machine_cache,
        label_stats_cache={},
        file_status_cache=file_status_cache,
        export_dir=str(tmp_path / "labels"),
        data_dir=str(tmp_path),
    )

    assert _visible_filenames(page) == [
        "error.mat",
        "metadata_short.mat",
        "short.mat",
        "unscanned.mat",
        "valid.mat",
    ]
    assert FilesPage._computed_tags_for_entry(
        file_status_cache[scan_cache_key(str(file_paths[2]))],
        False,
        None,
    ) == ["short"]

    page.set_show_valid_files_only(True)

    assert _visible_filenames(page) == [
        "error.mat",
        "unscanned.mat",
        "valid.mat",
    ]
    page.close()


def test_scan_entry_missing_nominal_rpm_keeps_duration_and_short_classification(
    tmp_path: Path,
    monkeypatch,
) -> None:
    measurement = tmp_path / "missing_rpm.mat"
    measurement.touch()
    data = np.zeros((10, 4), dtype=float)

    monkeypatch.setattr(scan_service, "load_data_safe", lambda *_args, **_kwargs: data)
    monkeypatch.setattr(
        scan_service,
        "parse_metadata_from_filename",
        lambda _path: {"machine": "TestMachine"},
    )
    monkeypatch.setattr(scan_service, "get_sample_rate", lambda *_args, **_kwargs: 100.0)
    monkeypatch.setattr(scan_service, "get_spindle_speed", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(scan_service, "get_number_of_teeth", lambda *_args, **_kwargs: 4)
    monkeypatch.setattr(scan_service, "get_sensor_factor", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(scan_service, "has_usable_encoder_signal", lambda *_args, **_kwargs: False)
    monkeypatch.setattr(
        scan_service,
        "get_cached_label_stats",
        lambda *_args, **_kwargs: {"exists": False},
    )
    monkeypatch.setattr(scan_service, "MIN_VALID_BATCHES", 2)

    entry = build_scan_entry(
        str(measurement),
        metadata_cache={},
        machine_cache={},
        label_stats_cache={},
        output_dir=str(tmp_path / "labels"),
        data_dir=str(tmp_path),
    )

    assert entry["status"] == "short"
    assert is_scan_entry_too_short(entry)
    assert entry["duration"] == 0.1
    assert entry["batches"] == 1
    assert entry["too_short"] is True
    assert entry["metadata_missing"] is True
    assert entry["missing_metadata"] == ["RPM"]


def test_files_page_row_markers_follow_visible_sort_order(tmp_path: Path) -> None:
    app = _app()
    file_paths = [
        tmp_path / "slow.mat",
        tmp_path / "current.mat",
        tmp_path / "fast.mat",
    ]
    for path in file_paths:
        path.touch()

    file_status_cache = {
        scan_cache_key(str(file_paths[0])): {
            "status": "valid",
            "duration": 30.0,
            "batches": 1,
        },
        scan_cache_key(str(file_paths[1])): {
            "status": "valid",
            "duration": 20.0,
            "batches": 1,
        },
        scan_cache_key(str(file_paths[2])): {
            "status": "valid",
            "duration": 10.0,
            "batches": 1,
        },
    }
    machine_cache = {scan_cache_key(str(path)): "TestMachine" for path in file_paths}

    page = FilesPage()
    page.set_context(
        file_list=[str(path) for path in file_paths],
        current_index=1,
        metadata_cache={},
        machine_cache=machine_cache,
        label_stats_cache={},
        file_status_cache=file_status_cache,
        export_dir=str(tmp_path / "labels"),
        data_dir=str(tmp_path),
    )

    assert _visible_filenames(page) == [
        "current.mat",
        "fast.mat",
        "slow.mat",
    ]
    assert _row_markers(page) == ["▶", "2", "3"]

    page.table.sortItems(DURATION_COLUMN_INDEX, QtCore.Qt.AscendingOrder)
    app.processEvents()

    assert _visible_filenames(page) == [
        "fast.mat",
        "current.mat",
        "slow.mat",
    ]
    assert _row_markers(page) == ["1", "▶", "3"]
    page.close()


def test_files_page_row_marker_column_fits_three_digit_counts(tmp_path: Path) -> None:
    _app()
    file_paths = []
    file_status_cache = {}
    for index in range(120):
        path = tmp_path / f"file_{index:03d}.mat"
        path.touch()
        file_paths.append(path)
        file_status_cache[scan_cache_key(str(path))] = {
            "status": "valid",
            "duration": float(index + 1),
            "batches": 1,
        }
    machine_cache = {scan_cache_key(str(path)): "TestMachine" for path in file_paths}

    page = FilesPage()
    page.set_context(
        file_list=[str(path) for path in file_paths],
        current_index=119,
        metadata_cache={},
        machine_cache=machine_cache,
        label_stats_cache={},
        file_status_cache=file_status_cache,
        export_dir=str(tmp_path / "labels"),
        data_dir=str(tmp_path),
    )

    metrics = page.table.fontMetrics()
    required_width = metrics.horizontalAdvance("999") + ROW_MARKER_COLUMN_PADDING_PX
    assert page.table.columnWidth(0) >= required_width
    assert _row_markers(page)[-1] == "▶"
    page.close()


def test_files_page_column_width_can_be_dragged_and_survives_refresh(tmp_path: Path) -> None:
    app = _app()
    file_path = tmp_path / "measurement_with_a_descriptive_filename.mat"
    file_path.touch()
    file_status_cache = {
        scan_cache_key(str(file_path)): {
            "status": "valid",
            "duration": 1.0,
            "batches": 1,
        },
    }
    machine_cache = {scan_cache_key(str(file_path)): "TestMachine"}

    page = FilesPage()
    page.resize(1200, 700)
    page.set_context(
        file_list=[str(file_path)],
        current_index=0,
        metadata_cache={},
        machine_cache=machine_cache,
        label_stats_cache={},
        file_status_cache=file_status_cache,
        export_dir=str(tmp_path / "labels"),
        data_dir=str(tmp_path),
    )
    page.show()
    app.processEvents()

    header = page.table.horizontalHeader()
    file_column = 1
    assert header.sectionResizeMode(file_column) == QtWidgets.QHeaderView.Interactive
    assert not header.stretchLastSection()

    initial_width = header.sectionSize(file_column)
    drag_distance = 80
    boundary_x = header.sectionViewportPosition(file_column) + initial_width
    drag_start = QtCore.QPoint(boundary_x, header.height() // 2)
    drag_end = QtCore.QPoint(boundary_x + drag_distance, header.height() // 2)
    QtTest.QTest.mouseMove(header.viewport(), drag_start)
    QtTest.QTest.mousePress(
        header.viewport(),
        QtCore.Qt.LeftButton,
        QtCore.Qt.NoModifier,
        drag_start,
    )
    QtTest.QTest.mouseMove(header.viewport(), drag_end, delay=20)
    QtTest.QTest.mouseRelease(
        header.viewport(),
        QtCore.Qt.LeftButton,
        QtCore.Qt.NoModifier,
        drag_end,
    )
    app.processEvents()

    dragged_width = header.sectionSize(file_column)
    assert dragged_width == initial_width + drag_distance

    page.refresh()
    app.processEvents()

    assert header.sectionSize(file_column) == dragged_width
    page.close()


def test_files_page_initial_columns_fit_then_manual_expansion_can_overflow(
    tmp_path: Path,
) -> None:
    app = _app()
    file_path = tmp_path / (
        "measurement_with_an_intentionally_long_filename_for_initial_width_fitting.mat"
    )
    file_path.touch()
    file_status_cache = {
        scan_cache_key(str(file_path)): {
            "status": "valid",
            "duration": 123.456,
            "batches": 12,
        },
    }
    machine_cache = {
        scan_cache_key(str(file_path)): "Machine with a descriptive display name",
    }

    page = FilesPage()
    page.resize(760, 600)
    page.set_context(
        file_list=[str(file_path)],
        current_index=0,
        metadata_cache={},
        machine_cache=machine_cache,
        label_stats_cache={},
        file_status_cache=file_status_cache,
        export_dir=str(tmp_path / "labels"),
        data_dir=str(tmp_path),
    )
    page.show()
    app.processEvents()
    app.processEvents()

    header = page.table.horizontalHeader()
    viewport_width = page.table.viewport().width()
    assert page._initial_column_fit_complete is True
    assert header.length() <= viewport_width
    assert page.table.horizontalScrollBar().maximum() == 0

    file_column = 1
    expanded_width = page.table.columnWidth(file_column) + viewport_width // 2
    page.table.setColumnWidth(file_column, expanded_width)
    app.processEvents()

    assert header.length() > viewport_width
    assert page.table.horizontalScrollBar().maximum() > 0

    page.refresh()
    app.processEvents()

    assert page.table.columnWidth(file_column) == expanded_width
    assert page.table.horizontalScrollBar().maximum() > 0
    page.close()

    restarted_page = FilesPage()
    restarted_page.resize(760, 600)
    restarted_page.set_context(
        file_list=[str(file_path)],
        current_index=0,
        metadata_cache={},
        machine_cache=machine_cache,
        label_stats_cache={},
        file_status_cache=file_status_cache,
        export_dir=str(tmp_path / "labels"),
        data_dir=str(tmp_path),
    )
    restarted_page.show()
    app.processEvents()
    app.processEvents()

    assert (
        restarted_page.table.horizontalHeader().length()
        <= restarted_page.table.viewport().width()
    )
    assert restarted_page.table.horizontalScrollBar().maximum() == 0
    restarted_page.close()


def test_files_page_has_no_project_filter(tmp_path: Path) -> None:
    _app()
    file_paths = [
        tmp_path / "project-a" / "Machine A" / "a.mat",
        tmp_path / "project-b" / "Machine A" / "b.mat",
    ]
    for path in file_paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()

    file_status_cache = {
        scan_cache_key(str(path)): {
            "status": "valid",
            "duration": 1.0,
            "batches": 1,
            "len": 5120,
            "fs": 5120.0,
            "rpm": 3000.0,
            "num_teeth": 4,
        }
        for path in file_paths
    }
    machine_cache = {scan_cache_key(str(path)): "Machine A" for path in file_paths}

    page = FilesPage()
    page.set_context(
        file_list=[str(path) for path in file_paths],
        current_index=0,
        metadata_cache={},
        machine_cache=machine_cache,
        label_stats_cache={},
        file_status_cache=file_status_cache,
        export_dir=str(tmp_path / "labels"),
        data_dir=str(tmp_path),
    )

    assert not hasattr(page, "project_combo")
    assert _visible_filenames(page) == ["a.mat", "b.mat"]
    page.close()


def test_files_page_column_visibility_defaults_and_optional_toggle(tmp_path: Path) -> None:
    _app()
    file_path = tmp_path / "file.mat"
    file_path.touch()
    file_status_cache = {
        scan_cache_key(str(file_path)): {
            "status": "valid",
            "duration": 1.0,
            "batches": 1,
        },
    }
    machine_cache = {scan_cache_key(str(file_path)): "TestMachine"}

    page = FilesPage()
    page.set_context(
        file_list=[str(file_path)],
        current_index=0,
        metadata_cache={},
        machine_cache=machine_cache,
        label_stats_cache={},
        file_status_cache=file_status_cache,
        export_dir=str(tmp_path / "labels"),
        data_dir=str(tmp_path),
    )

    assert not page.table.isColumnHidden(DURATION_COLUMN_INDEX)
    assert not page.table.isColumnHidden(LABEL_COLUMN_INDEX)
    assert not page.table.isColumnHidden(TAGS_COLUMN_INDEX)
    assert page.table.isColumnHidden(COMMENT_COLUMN_INDEX)

    page._set_optional_column_visible(COMMENT_COLUMN_INDEX, True)

    assert not page.table.isColumnHidden(COMMENT_COLUMN_INDEX)
    page.close()


def test_files_page_column_visibility_survives_new_page_session(tmp_path: Path) -> None:
    _app()
    first_page = FilesPage()
    first_page._set_optional_column_visible(COMMENT_COLUMN_INDEX, True)
    first_page._set_optional_column_visible(TAGS_COLUMN_INDEX, False)
    first_page.close()

    persisted = json.loads(runtime_config.RUNTIME_CONFIG_PATH.read_text(encoding="utf-8"))
    saved_visibility = persisted[FILES_PAGE_COLUMN_VISIBILITY_CONFIG_KEY]
    assert saved_visibility["comment"] is True
    assert saved_visibility["tags"] is False

    second_page = FilesPage()
    assert not second_page.table.isColumnHidden(COMMENT_COLUMN_INDEX)
    assert second_page.table.isColumnHidden(TAGS_COLUMN_INDEX)
    second_page.close()


def test_files_page_header_menu_resets_columns_to_defaults(tmp_path: Path) -> None:
    app = _app()
    file_path = tmp_path / "measurement_with_a_descriptive_filename.mat"
    file_path.touch()
    file_status_cache = {
        scan_cache_key(str(file_path)): {
            "status": "valid",
            "duration": 123.456,
            "batches": 12,
        },
    }
    machine_cache = {
        scan_cache_key(str(file_path)): "Machine with a descriptive display name",
    }

    page = FilesPage()
    page.resize(760, 600)
    page.set_context(
        file_list=[str(file_path)],
        current_index=0,
        metadata_cache={},
        machine_cache=machine_cache,
        label_stats_cache={},
        file_status_cache=file_status_cache,
        export_dir=str(tmp_path / "labels"),
        data_dir=str(tmp_path),
    )
    page.show()
    app.processEvents()
    app.processEvents()

    page._set_optional_column_visible(COMMENT_COLUMN_INDEX, True)
    page._set_optional_column_visible(TAGS_COLUMN_INDEX, False)
    file_column = 1
    page.table.setColumnWidth(
        file_column,
        page.table.columnWidth(file_column) + page.table.viewport().width(),
    )
    app.processEvents()
    assert page.table.horizontalScrollBar().maximum() > 0

    menu = QtWidgets.QMenu(page)
    columns_menu = page._add_column_visibility_context_actions(menu)
    reset_action = next(
        action
        for action in columns_menu.actions()
        if action.text() == "Reset Columns to Default"
    )
    reset_action.trigger()
    app.processEvents()
    app.processEvents()

    for column, visible_by_default in OPTIONAL_COLUMN_DEFAULT_VISIBILITY.items():
        assert page.table.isColumnHidden(column) is not visible_by_default
    persisted = json.loads(runtime_config.RUNTIME_CONFIG_PATH.read_text(encoding="utf-8"))
    saved_visibility = persisted[FILES_PAGE_COLUMN_VISIBILITY_CONFIG_KEY]
    assert saved_visibility == {
        "status": True,
        "batches": False,
        "tags": True,
        "comment": False,
        "rpm_change": False,
        "nominal_rpm_change": False,
        "average_confidence": False,
        "class_distribution": False,
        "label_agreement": False,
    }
    assert page._initial_column_fit_complete is True
    assert page.table.horizontalHeader().length() <= page.table.viewport().width()
    assert page.table.horizontalScrollBar().maximum() == 0
    assert page.table.horizontalScrollBar().value() == 0
    page.close()


def test_files_page_supports_multi_selection_for_statistics_context_menu(tmp_path: Path) -> None:
    _app()
    file_paths = [tmp_path / f"file_{index}.mat" for index in range(3)]
    for path in file_paths:
        path.touch()
    file_status_cache = {
        scan_cache_key(str(path)): {
            "status": "valid",
            "duration": 1.0,
            "batches": 1,
            "len": 5120,
            "fs": 5120.0,
            "rpm": 3000.0,
            "num_teeth": 4,
        }
        for path in file_paths
    }
    machine_cache = {scan_cache_key(str(path)): "TestMachine" for path in file_paths}

    page = FilesPage()
    page.set_context(
        file_list=[str(path) for path in file_paths],
        current_index=0,
        metadata_cache={},
        machine_cache=machine_cache,
        label_stats_cache={},
        file_status_cache=file_status_cache,
        export_dir=str(tmp_path / "labels"),
        data_dir=str(tmp_path),
    )

    assert page.table.selectionMode() == QtWidgets.QAbstractItemView.ExtendedSelection
    page.table.selectAll()
    indices = page._selected_original_indices()

    assert indices == [0, 1, 2]
    markdown = page.files_statistics_markdown()
    sections = FilesStatisticsView.sections_from_markdown(markdown)
    assert "# Selected File Set" in markdown
    assert sections[0]["title"] == "Selected File Set"
    assert [section["title"] for section in sections[0]["sections"]] == [
        "Summary",
        "Label Statistics",
        "Sampling Observability",
    ]

    menu = page._build_file_context_menu(
        file_index=0,
        file_path=str(file_paths[0]),
        machine_name="TestMachine",
        column=TAGS_COLUMN_INDEX,
        selected_indices=indices,
    )
    assert "Set Tags for 3 Files..." in {action.text() for action in menu.actions()}
    page.close()


def test_files_page_label_agreement_column_requires_two_sources_and_forwards_options(
    tmp_path: Path,
    monkeypatch,
) -> None:
    _app()
    file_path = tmp_path / "file.mat"
    file_path.touch()
    file_status_cache = {
        scan_cache_key(str(file_path)): {
            "status": "valid",
            "duration": 1.0,
            "batches": 1,
            "len": 100,
            "fs": 1000.0,
        },
    }
    machine_cache = {scan_cache_key(str(file_path)): "TestMachine"}
    calls: list[tuple[str, str, dict]] = []
    discovery_calls: list[list[tuple[str, str]]] = []

    def fake_agreement(_file_path, _machine, source_a, source_b, **kwargs):
        calls.append((source_a, source_b, kwargs))
        return {
            "exists": True,
            "agreement_pct": 87.5,
            "agreement_count": 7,
            "sample_count": 8,
            "process_agreement_count": 7,
            "process_sample_count": 8,
            "stability_agreement_count": 3,
            "stability_sample_count": 4,
            "excluded_transition_count": 0,
        }

    monkeypatch.setattr(files_page_module, "get_file_label_source_agreement", fake_agreement)
    monkeypatch.setattr(
        files_page_module,
        "list_saved_labeler_ids_for_files",
        lambda contexts, **_kwargs: (
            discovery_calls.append(list(contexts))
            or ["other-labeler-for-test", "reviewer"]
        ),
    )

    page = FilesPage()
    page.set_context(
        file_list=[str(file_path)],
        current_index=0,
        metadata_cache={},
        machine_cache=machine_cache,
        label_stats_cache={},
        file_status_cache=file_status_cache,
        export_dir=str(tmp_path / "labels"),
        data_dir=str(tmp_path),
    )

    assert LABEL_DISAGREEMENT_COLUMN_INDEX == LABEL_AGREEMENT_COLUMN_INDEX
    assert page.table.horizontalHeaderItem(LABEL_AGREEMENT_COLUMN_INDEX).text() == "Label agreement"

    page._set_optional_column_visible(LABEL_AGREEMENT_COLUMN_INDEX, True)
    assert page.table.item(0, LABEL_AGREEMENT_COLUMN_INDEX).text() == ""
    assert calls == []

    page._set_agreement_source("a", SAVED_LABEL_SOURCE_ID)
    assert page.table.item(0, LABEL_AGREEMENT_COLUMN_INDEX).text() == ""
    assert calls == []

    page._set_agreement_source("b", "saved:reviewer")
    assert page.table.item(0, LABEL_AGREEMENT_COLUMN_INDEX).text() == "87.5%"
    assert len(calls) == 1
    assert calls[-1][0:2] == (SAVED_LABEL_SOURCE_ID, "saved:reviewer")
    assert calls[-1][2]["track"] == LABEL_AGREEMENT_TRACK_BOTH
    assert calls[-1][2]["stability_scope"] == LABEL_AGREEMENT_STABILITY_SCOPE_ENGAGED_BOTH
    assert calls[-1][2]["transition_mode"] == LABEL_AGREEMENT_TRANSITION_AS_IS
    assert "Stability component: 3/4" in page.table.item(0, LABEL_AGREEMENT_COLUMN_INDEX).toolTip()

    page._set_agreement_track(LABEL_AGREEMENT_TRACK_STABILITY)
    page._set_agreement_stability_scope(LABEL_AGREEMENT_STABILITY_SCOPE_ALL)
    page._set_agreement_transition_mode(LABEL_AGREEMENT_TRANSITION_EXCLUDE)
    assert len(calls) == 4
    assert calls[-1][2]["track"] == LABEL_AGREEMENT_TRACK_STABILITY
    assert calls[-1][2]["stability_scope"] == LABEL_AGREEMENT_STABILITY_SCOPE_ALL
    assert calls[-1][2]["transition_mode"] == LABEL_AGREEMENT_TRANSITION_EXCLUDE

    menu = QtWidgets.QMenu(page)
    agreement_menu = page._add_agreement_source_context_actions(menu)
    submenu_titles = {action.text() for action in agreement_menu.actions() if action.menu() is not None}
    assert submenu_titles == {
        "Source A",
        "Source B",
        "Track",
        "Stability Scope",
        "Transition Handling",
    }
    track_menu = agreement_menu._managed_submenus["Track"]
    assert next(action.text() for action in track_menu.actions() if action.isChecked()) == "Stability"
    source_a_menu = agreement_menu._managed_submenus["Source A"]
    source_a_labels = {action.text() for action in source_a_menu.actions()}
    assert "Saved Labels (other-labeler-for-test)" in source_a_labels
    assert "Manual Label" not in source_a_labels
    assert discovery_calls == [[(str(file_path), "TestMachine")]]
    explicit_action = next(
        action
        for action in source_a_menu.actions()
        if action.text() == "Saved Labels (other-labeler-for-test)"
    )
    explicit_action.trigger()
    assert page._agreement_source_a_id == "saved:other-labeler-for-test"
    assert calls[-1][0:2] == ("saved:other-labeler-for-test", "saved:reviewer")

    second_menu = QtWidgets.QMenu(page)
    page._add_agreement_source_context_actions(second_menu)
    assert len(discovery_calls) == 1
    page.close()


def test_files_page_bulk_tag_dialog_excludes_opposite_tags(tmp_path: Path, monkeypatch) -> None:
    _app()
    file_path = tmp_path / "file.mat"
    file_path.touch()
    label_path = tmp_path / "label.json"
    label_path.write_text("{}", encoding="utf-8")
    file_status_cache = {
        scan_cache_key(str(file_path)): {
            "status": "valid",
            "duration": 1.0,
            "batches": 1,
        },
    }
    machine_cache = {scan_cache_key(str(file_path)): "TestMachine"}
    saved_tags: list[list[str]] = []

    monkeypatch.setattr(
        FilesPage,
        "_annotation_metadata_for_file",
        lambda _self, _file_path, _machine: {
            "path": str(label_path),
            "manual_tags": [],
            "has_comment": False,
            "comment": "",
        },
    )
    monkeypatch.setattr(
        files_page_module,
        "update_file_tags_in_annotation_json",
        lambda _path, tags, **_kwargs: saved_tags.append(list(tags)) or list(tags),
    )

    original_exec = QtWidgets.QDialog.exec

    def fake_exec(dialog):
        checkboxes = {checkbox.text().lower(): checkbox for checkbox in dialog.findChildren(QtWidgets.QCheckBox)}
        checkboxes["relevant"].setChecked(True)
        checkboxes["irrelevant"].setChecked(True)
        checkboxes["usable"].setChecked(True)
        checkboxes["unusable"].setChecked(True)
        return QtWidgets.QDialog.Accepted

    monkeypatch.setattr(QtWidgets.QDialog, "exec", fake_exec)

    page = FilesPage()
    page.set_context(
        file_list=[str(file_path)],
        current_index=0,
        metadata_cache={},
        machine_cache=machine_cache,
        label_stats_cache={},
        file_status_cache=file_status_cache,
        export_dir=str(tmp_path / "labels"),
        data_dir=str(tmp_path),
    )
    page._set_tags_for_file_indices([0])

    assert saved_tags == [["irrelevant", "unusable"]]
    monkeypatch.setattr(QtWidgets.QDialog, "exec", original_exec)
    page.close()


def test_files_page_refresh_button_clears_label_source_cache(tmp_path: Path, monkeypatch) -> None:
    _app()
    set_default_labeler_id("tester")
    file_path = tmp_path / "file.mat"
    file_path.touch()
    label_path = tmp_path / "file__tester.json"
    label_path.write_text("{}", encoding="utf-8")
    file_status_cache = {
        scan_cache_key(str(file_path)): {
            "status": "valid",
            "duration": 1.0,
            "batches": 1,
        },
    }
    machine_cache = {scan_cache_key(str(file_path)): "TestMachine"}
    calls = {"paths": 0}

    def fake_find(*_args, **_kwargs):
        calls["paths"] += 1
        return str(label_path)

    monkeypatch.setattr(files_page_module, "find_label_source_path_for_file", fake_find)

    page = FilesPage()
    page.set_context(
        file_list=[str(file_path)],
        current_index=0,
        metadata_cache={},
        machine_cache=machine_cache,
        label_stats_cache={},
        file_status_cache=file_status_cache,
        export_dir=str(tmp_path / "labels"),
        data_dir=str(tmp_path),
    )
    assert calls["paths"] == 1

    page.refresh()
    assert calls["paths"] == 1

    page._refresh_from_button()
    assert calls["paths"] == 2
    page.close()


def test_files_page_uses_scan_checksum_and_skips_directory_fallback(
    tmp_path: Path,
    monkeypatch,
) -> None:
    _app()
    measurement = tmp_path / "Public" / "Machine A" / "file.mat"
    measurement.parent.mkdir(parents=True)
    measurement.touch()
    checksum = "a" * 64
    captured_kwargs: list[dict] = []

    def fake_find(*_args, **kwargs):
        captured_kwargs.append(dict(kwargs))
        return None

    monkeypatch.setattr(files_page_module, "find_label_source_path_for_file", fake_find)
    page = FilesPage()
    page.set_context(
        file_list=[str(measurement)],
        current_index=0,
        metadata_cache={},
        machine_cache={scan_cache_key(str(measurement)): "Machine A"},
        label_stats_cache={},
        file_status_cache={
            scan_cache_key(str(measurement)): {
                "status": "valid",
                "source_sha256": checksum,
            }
        },
        export_dir=str(tmp_path / "labels"),
        data_dir=str(tmp_path),
    )

    assert captured_kwargs
    assert captured_kwargs[0]["source_sha256"] == checksum
    assert captured_kwargs[0]["allow_checksum_fallback"] is False
    page.close()


def test_files_page_reuses_caches_for_an_unchanged_context(
    tmp_path: Path,
    monkeypatch,
) -> None:
    _app()
    measurement = tmp_path / "Public" / "Machine A" / "file.mat"
    measurement.parent.mkdir(parents=True)
    measurement.touch()
    page = FilesPage()
    monkeypatch.setattr(page, "refresh", lambda: None)
    monkeypatch.setattr(page, "_refresh_machine_filter", lambda: None)
    context = {
        "file_list": [str(measurement)],
        "current_index": 0,
        "metadata_cache": {},
        "machine_cache": {},
        "label_stats_cache": {},
        "file_status_cache": {
            scan_cache_key(str(measurement)): {"source_sha256": "d" * 64}
        },
        "export_dir": str(tmp_path / "labels-a"),
        "data_dir": str(tmp_path),
    }
    page.set_context(**context)
    page._label_source_path_cache[("sentinel",)] = "cached.json"
    page._file_annotation_meta_cache[("sentinel",)] = {"comment": "cached"}
    page._saved_labeler_ids_cache = ("labeler-a",)

    page.set_context(**context)

    assert page._label_source_path_cache[("sentinel",)] == "cached.json"
    assert page._file_annotation_meta_cache[("sentinel",)]["comment"] == "cached"
    assert page._saved_labeler_ids_cache == ("labeler-a",)

    page.set_context(
        **{
            **context,
            "file_status_cache": {},
            "export_dir": str(tmp_path / "labels-b"),
        }
    )

    assert page._label_source_path_cache == {}
    assert page._file_annotation_meta_cache == {}
    assert page._saved_labeler_ids_cache is None
    assert page._source_sha256_for_file(str(measurement)) == "d" * 64
    page.close()


def test_annotation_metadata_cache_is_scoped_to_the_active_labeler(
    tmp_path: Path,
    monkeypatch,
) -> None:
    _app()
    measurement = tmp_path / "file.mat"
    annotation = tmp_path / "measurement_annotation.json"
    measurement.touch()
    annotation.write_text("{}", encoding="utf-8")
    requested_labelers: list[tuple[str, str | None]] = []

    monkeypatch.setattr(
        files_page_module,
        "find_label_source_path_for_file",
        lambda *_args, **_kwargs: str(annotation),
    )

    def fake_tags(_path, *, labeler_id=None):
        requested_labelers.append(("tags", labeler_id))
        return ["reference"] if labeler_id == "labeler-a" else ["unusable"]

    def fake_comment(_path, *, labeler_id=None):
        requested_labelers.append(("comment", labeler_id))
        return str(labeler_id or "")

    monkeypatch.setattr(files_page_module, "load_file_tags_from_annotation_json", fake_tags)
    monkeypatch.setattr(files_page_module, "load_label_comment_from_annotation_json", fake_comment)
    page = FilesPage()
    page._export_dir = str(tmp_path)
    page._data_dir = str(tmp_path)

    set_default_labeler_id("labeler-a")
    labeler_a = page._annotation_metadata_for_file(str(measurement), "Machine A")
    set_default_labeler_id("labeler-b")
    labeler_b = page._annotation_metadata_for_file(str(measurement), "Machine A")

    assert labeler_a["manual_tags"] == ["reference"]
    assert labeler_a["comment"] == "labeler-a"
    assert labeler_b["manual_tags"] == ["unusable"]
    assert labeler_b["comment"] == "labeler-b"
    assert requested_labelers == [
        ("tags", "labeler-a"),
        ("comment", "labeler-a"),
        ("tags", "labeler-b"),
        ("comment", "labeler-b"),
    ]
    page.close()


def test_files_page_filters_by_comment_and_file_tags(tmp_path: Path, monkeypatch) -> None:
    _app()
    file_paths = [
        tmp_path / "commented.mat",
        tmp_path / "no_comment.mat",
        tmp_path / "short.mat",
    ]
    for path in file_paths:
        path.touch()

    file_status_cache = {
        scan_cache_key(str(file_paths[0])): {
            "status": "valid",
            "duration": 1.0,
            "batches": 1,
        },
        scan_cache_key(str(file_paths[1])): {
            "status": "valid",
            "duration": 1.0,
            "batches": 1,
        },
        scan_cache_key(str(file_paths[2])): {
            "status": "short",
            "duration": 0.1,
            "batches": 1,
        },
    }
    machine_cache = {scan_cache_key(str(path)): "TestMachine" for path in file_paths}

    annotation_meta_by_name = {
        "commented.mat": {
            "manual_tags": ["relevant", "usable"],
            "has_comment": True,
            "comment": "Useful reference file.",
        },
        "no_comment.mat": {"manual_tags": ["irrelevant"], "has_comment": False, "comment": ""},
        "short.mat": {"manual_tags": ["unusable"], "has_comment": False, "comment": ""},
    }

    monkeypatch.setattr(
        FilesPage,
        "_annotation_metadata_for_file",
        lambda _self, file_path, _machine: annotation_meta_by_name[os.path.basename(file_path)],
    )
    monkeypatch.setattr(
        FilesPage,
        "_find_label_source_path_cached",
        lambda _self, file_path, *_args, **_kwargs: (
            None if os.path.basename(file_path) == "no_comment.mat" else str(tmp_path / "labels.json")
        ),
    )

    page = FilesPage()
    page.set_context(
        file_list=[str(path) for path in file_paths],
        current_index=0,
        metadata_cache={},
        machine_cache=machine_cache,
        label_stats_cache={},
        file_status_cache=file_status_cache,
        export_dir=str(tmp_path / "labels"),
        data_dir=str(tmp_path),
    )

    assert page.table.item(0, TAGS_COLUMN_INDEX).text() == "relevant, usable"
    assert page.table.item(0, COMMENT_COLUMN_INDEX).text() == "Yes"

    page.tag_filter_combo.setCurrentIndex(page.tag_filter_combo.findData("computed:has comment"))
    assert _visible_filenames(page) == ["commented.mat"]

    page.tag_filter_combo.setCurrentIndex(page.tag_filter_combo.findData("manual:usable"))
    assert _visible_filenames(page) == ["commented.mat"]

    page.tag_filter_combo.setCurrentIndex(page.tag_filter_combo.findData("computed:short"))
    assert _visible_filenames(page) == ["short.mat"]

    page.tag_filter_combo.setCurrentIndex(page.tag_filter_combo.findData(""))
    page.table.selectRow(0)
    markdown = page.files_statistics_markdown()
    sections = FilesStatisticsView.sections_from_markdown(markdown)

    assert "# Metadata" in markdown
    assert "Tags: relevant, usable" in markdown
    assert "Comment: Useful reference file." in markdown
    assert "## Label sets available" in markdown
    assert sections[0]["title"] == "Selected File"
    assert sections[0]["sections"][0]["title"] == "Metadata"
    assert sections[0]["sections"][0]["expanded"] is True
    page.close()


def test_files_page_supports_all_similarity_and_reference_file_sets(
    tmp_path: Path,
    monkeypatch,
) -> None:
    _app()
    file_specs = [
        ("anchor.mat", "Machine A", 6000.0, 1.0, []),
        ("similar_reference.mat", "Machine A", 6120.0, 1.05, ["reference"]),
        ("similar_unlabeled.mat", "Machine A", None, None, []),
        ("rpm_conflict_reference.mat", "Machine A", 7600.0, 1.0, ["reference"]),
        ("other_machine_reference.mat", "Machine B", 6000.0, 1.0, ["reference"]),
    ]
    file_paths = [tmp_path / name for name, *_rest in file_specs]
    for path in file_paths:
        path.touch()

    metadata_cache = {}
    machine_cache = {}
    file_status_cache = {}
    tags_by_name = {}
    for path, (_name, machine, rpm, ap, tags) in zip(file_paths, file_specs):
        key = scan_cache_key(str(path))
        metadata_cache[key] = {
            "machine": machine,
            "machine_source": "Directory",
            "rpm": rpm,
            "rpm_source": "Filename" if rpm is not None else None,
            "num_teeth": 4,
            "ap": ap,
            "ap_source": "Filename" if ap is not None else None,
        }
        machine_cache[key] = machine
        file_status_cache[key] = {
            "status": "valid",
            "duration": 1.0,
            "batches": 2,
            "rpm": rpm,
            "num_teeth": 4,
        }
        tags_by_name[path.name] = tags

    monkeypatch.setattr(
        FilesPage,
        "_annotation_metadata_for_file",
        lambda _self, file_path, _machine: {
            "manual_tags": tags_by_name[os.path.basename(file_path)],
            "has_comment": False,
            "comment": "",
        },
    )
    monkeypatch.setattr(
        FilesPage,
        "_get_file_label_stats",
        lambda _self, file_path, _machine, _entry: {
            "exists": os.path.basename(file_path) == "similar_reference.mat"
        },
    )

    page = FilesPage()
    page.set_context(
        file_list=[str(path) for path in file_paths],
        current_index=0,
        metadata_cache=metadata_cache,
        machine_cache=machine_cache,
        label_stats_cache={},
        file_status_cache=file_status_cache,
        export_dir=str(tmp_path / "labels"),
        data_dir=str(tmp_path),
    )

    assert page.file_set_mode == FILE_SET_ALL
    assert len(_visible_filenames(page)) == 5

    assert page.set_file_set_mode(FILE_SET_SIMILAR, anchor_index=0)
    assert _visible_filenames(page) == [
        "anchor.mat",
        "similar_reference.mat",
        "similar_unlabeled.mat",
    ]
    assert page.similarity_anchor_path == str(file_paths[0].resolve())
    assert "verified 2, partial 1, machine only 0" in page.summary_label.text()
    assert "Matched: machine, RPM, tooth count" in page.table.item(0, 1).toolTip()
    assert page.adjacent_visible_file_index(0, 1) == 1
    assert page.adjacent_visible_file_index(2, 1) == 2

    assert page.set_file_set_mode(FILE_SET_SIMILAR_LABELED)
    assert _visible_filenames(page) == ["similar_reference.mat"]
    assert page.adjacent_visible_file_index(0, 1) == 1
    assert page.adjacent_visible_file_index(1, 1) == 1

    assert page.set_file_set_mode(FILE_SET_REFERENCES)
    assert _visible_filenames(page) == [
        "other_machine_reference.mat",
        "rpm_conflict_reference.mat",
        "similar_reference.mat",
    ]

    assert page.set_file_set_mode(FILE_SET_ALL)
    assert len(_visible_filenames(page)) == 5
    page.close()


def test_files_page_metric_labels_follow_central_track_schema() -> None:
    _app()
    page = FilesPage()

    assert page._selected_metric_track() == "stability"
    stability_labels = [
        page.label_metric_label_combo.itemText(index)
        for index in range(page.label_metric_label_combo.count())
    ]
    assert stability_labels == ["Stable", "Chatter", "Stability Transition"]

    page._set_metric_track("process")
    process_labels = [
        page.label_metric_label_combo.itemText(index)
        for index in range(page.label_metric_label_combo.count())
    ]

    assert "Material Entry" in process_labels
    assert "Material Exit" in process_labels
    assert "Material Entry/Exit" not in process_labels

    page._set_metric_label(ENGAGEMENT_MATERIAL_ENTRY)
    stats = {
        "exists": True,
        "avg_confidence": 0.8,
        "label_share_pct": {"process:4": 12.5},
        "label_avg_confidence": {"process:4": 0.7},
    }

    assert page._selected_metric_label_key() == "process:4"
    assert page._extract_metric_values(stats) == (0.8, 12.5, 0.7)
    page._set_avg_conf_metric_mode("class")
    page._update_metric_column_headers()
    assert page.table.horizontalHeaderItem(11).text() == "Avg. Conf."
    assert page.table.horizontalHeaderItem(12).text() == "Class Distribution"
    page.close()


def test_sampling_observability_metrics_use_spindle_and_tooth_density() -> None:
    metrics = calculate_sampling_observability(fs=20_000.0, rpm=52_800.0, num_teeth=4)

    assert metrics["samples_per_revolution"] == 20_000.0 * 60.0 / 52_800.0
    assert metrics["samples_per_tooth"] == (20_000.0 * 60.0 / 52_800.0) / 4.0
    assert metrics["nyquist_hz"] == 10_000.0


def test_sampling_observability_does_not_invent_teeth_for_legacy_scan_entries(tmp_path: Path) -> None:
    file_path = tmp_path / "legacy.mat"
    file_path.touch()
    entry = {
        "status": "valid",
        "fs": 51_200.0,
        "rpm": 3_000.0,
        # Older scan-cache entries do not contain the new sampling fields.
    }

    metrics = get_sampling_observability_for_scan_entry(
        str(file_path),
        "Unknown",
        entry,
    )

    assert metrics["samples_per_revolution"] == 1024.0
    assert metrics["samples_per_tooth"] is None
    assert metrics["nyquist_hz"] == 25_600.0


def test_file_scan_popup_handles_null_label_duration(tmp_path: Path) -> None:
    file_path = tmp_path / "002_chatter_reviewer_ggf_raus.mat"
    file_path.touch()
    entry = {
        "machine": "TestMachine",
        "status": "valid",
        "len": 100,
        "duration": 1.0,
        "fs": 1000.0,
        "rpm": None,
        "batches": 2,
        "label_stats": {
            "exists": True,
            "segments": 1,
            "total_duration_s": None,
            "avg_confidence": None,
            "label_share_pct": {"1": None},
        },
    }

    lines = build_file_scan_popup_lines(
        str(file_path),
        entry,
        label_stats_cache={},
        label_map={1: ("stable", "Stable")},
    )

    assert "Total segment duration: -" in lines
    assert any(line.strip().startswith("Stable") for line in lines)


def test_diagnostics_reports_active_project_and_optional_measurement_values(tmp_path: Path) -> None:
    _app()
    page = DiagnosticsPage()
    data_dir = tmp_path / "measurements"
    project_dir = data_dir / "Example"
    file_path = str(project_dir / "Machine" / "example.csv")
    unscanned_path = str(project_dir / "Machine" / "unscanned.mat")
    workspace = tmp_path / "labels"
    annotation_dir = workspace / "projects" / "example-id" / "annotations"
    file_status_cache = {
        scan_cache_key(file_path): {"status": "valid"},
        scan_cache_key(str(data_dir / "Other" / "Machine" / "old.mat")): {"status": "error"},
    }
    page.set_context(
        data_dir=str(data_dir),
        label_workspace_dir=str(workspace),
        project=ProjectInfo("example", "Example", str(project_dir), 2, 1, "example-id"),
        export_dir=str(annotation_dir),
        file_list=[file_path, unscanned_path],
        current_index=0,
        cache_file=str(annotation_dir / "scan_cache.json"),
        file_status_cache=file_status_cache,
        document=SimpleNamespace(
            file_path=file_path,
            metadata={"machine": "Machine", "fs_source": "CSV timestamps"},
            batch_plan={"source": "encoder", "batch_ranges": [(0, 2)]},
            signal_x=[0.0, 1.0],
            total_duration_s=0.2,
            fs=10.0,
            rpm=None,
            num_teeth=4,
            label_json_path=None,
            dirty=False,
            current_label_origin={},
            auto_model_id=None,
            load_warning={"title": "Auto prelabeling unavailable", "message": "No compatible model."},
        ),
    )
    fields = {
        label: value.strip()
        for label, _, value in (
            line.partition(":") for line in page.text.toPlainText().splitlines() if ":" in line
        )
    }

    assert fields["Active project"] == "Example"
    assert fields["Label workspace"] == str(workspace)
    assert fields["Project annotations"] == str(annotation_dir)
    assert fields["Cached scans"] == "1 of 2"
    assert fields["Cached scan results"] == "1 valid, 0 too short, 0 errors, 0 need review"
    assert fields["Format"] == "CSV"
    assert fields["Signal axes"] == "X"
    assert fields["Sample rate"] == "10.000 Hz (CSV timestamps)"
    assert fields["Nominal RPM"] == "-"
    assert fields["Batch angle basis"] == "Measured spindle angle (encoder)"
    assert fields["Batches"] == "1"
    assert fields["Details"] == "No compatible model."

    file_status_cache[scan_cache_key(unscanned_path)] = {"status": "metadata_missing"}
    page.refresh_button.click()

    assert "2 of 2" in page.text.toPlainText()
    assert "1 need review" in page.text.toPlainText()
    page.close()


def test_files_page_visible_statistics_include_sampling_observability(tmp_path: Path) -> None:
    _app()
    file_paths = [
        tmp_path / "file_a.mat",
        tmp_path / "file_b.mat",
    ]
    for path in file_paths:
        path.touch()

    file_status_cache = {
        scan_cache_key(str(file_paths[0])): {
            "status": "valid",
            "duration": 1.0,
            "batches": 2,
            "fs": 20_000.0,
            "rpm": 52_800.0,
            "num_teeth": 4,
        },
        scan_cache_key(str(file_paths[1])): {
            "status": "valid",
            "duration": 1.0,
            "batches": 2,
            "fs": 51_200.0,
            "rpm": 3_000.0,
            "num_teeth": 4,
        },
    }
    machine_cache = {scan_cache_key(str(path)): "TestMachine" for path in file_paths}

    page = FilesPage()
    page.set_context(
        file_list=[str(path) for path in file_paths],
        current_index=0,
        metadata_cache={},
        machine_cache=machine_cache,
        label_stats_cache={},
        file_status_cache=file_status_cache,
        export_dir=str(tmp_path / "labels"),
        data_dir=str(tmp_path),
    )

    sampling = page._summarize_visible_label_stats()["sampling_observability"]

    assert sampling["samples_per_revolution"]["count"] == 2
    assert sampling["samples_per_tooth"]["count"] == 2
    assert sampling["nyquist_hz"]["min"] == 10_000.0
    assert sampling["nyquist_hz"]["max"] == 25_600.0
    page.close()
