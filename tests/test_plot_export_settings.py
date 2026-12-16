# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Where a plot export is written, and whether it asks first."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from labeling_tool import runtime_config  # noqa: E402


@pytest.fixture(autouse=True)
def _isolated_runtime(monkeypatch):
    values: dict = {}
    monkeypatch.setattr(
        runtime_config,
        "get_runtime_value",
        lambda key, *, env=None, default=None: values.get(key, default),
    )
    monkeypatch.setattr(
        runtime_config,
        "set_runtime_value",
        lambda key, value: (
            values.pop(key, None) if value in (None, "") else values.__setitem__(key, value)
        ),
    )
    return values


def test_exports_default_to_the_download_folder() -> None:
    assert Path(runtime_config.get_plot_export_dir()).name == "Downloads"


def test_a_configured_folder_replaces_the_default(tmp_path: Path) -> None:
    stored = runtime_config.set_plot_export_dir(tmp_path)

    assert stored == str(tmp_path.resolve())
    assert runtime_config.get_plot_export_dir() == str(tmp_path.resolve())


def test_clearing_the_folder_restores_the_download_default(tmp_path: Path) -> None:
    runtime_config.set_plot_export_dir(tmp_path)

    runtime_config.set_plot_export_dir(None)

    assert Path(runtime_config.get_plot_export_dir()).name == "Downloads"


def test_the_save_dialog_is_on_by_default() -> None:
    """Writing a file without saying where would be easy to miss."""

    assert runtime_config.get_plot_export_ask_for_location() is True


def test_the_save_dialog_can_be_switched_off() -> None:
    runtime_config.set_plot_export_ask_for_location(False)

    assert runtime_config.get_plot_export_ask_for_location() is False


@pytest.mark.parametrize(
    "stored,expected",
    [(True, True), (False, False), ("false", False), ("0", False), ("yes", True)],
)
def test_stored_values_are_read_as_booleans(_isolated_runtime, stored, expected) -> None:
    """A hand-edited runtime config may hold a string rather than a boolean."""

    _isolated_runtime["plot_export_ask_for_location"] = stored

    assert runtime_config.get_plot_export_ask_for_location() is expected


def test_writing_without_a_dialog_creates_the_target_folder(tmp_path, monkeypatch) -> None:
    """With the dialog off the export must not fail on a missing folder."""

    from labeling_tool.ui.widgets import tracking_plot_widget as tpw

    monkeypatch.setattr(tpw, "get_plot_export_ask_for_location", lambda: False)
    target = tmp_path / "not-created-yet"
    default_path = str(target / "plot.png")

    resolved = tpw.TrackingPlotWidget._resolve_export_path(
        object(), "Export", default_path, "PNG (*.png)"
    )

    assert resolved == default_path
    assert os.path.isdir(target)


def test_vector_exports_do_not_use_the_fragile_svg_parser() -> None:
    """pyqtgraph's SVG exporter fails on paths Qt legitimately emits.

    Its post-processing assumes every token of a path's ``d`` attribute is an
    ``x,y`` pair and raises "not enough values to unpack" on ``Z``, ``H``, or
    ``V``. Both vector exports must therefore paint through Qt's own writers.
    """

    source = (
        Path(__file__).resolve().parents[1]
        / "src/labeling_tool/ui/widgets/tracking_plot_widget.py"
    ).read_text()

    assert "SVGExporter" not in source
    assert "QSvgGenerator" in source
    assert "QPdfWriter" in source


@pytest.mark.parametrize("suffix", [".svg", ".pdf", ".png"])
def test_a_scatter_plot_exports_in_every_format(tmp_path, monkeypatch, suffix) -> None:
    """The ML feature scatter is the plot the vector export used to fail on."""

    pytest.importorskip("pyqtgraph")
    import numpy as np
    import pyqtgraph as pg
    from PySide6 import QtWidgets

    from labeling_tool.ui.widgets import tracking_plot_widget as tpw

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    monkeypatch.setattr(tpw, "get_plot_export_ask_for_location", lambda: False)
    monkeypatch.setattr(tpw, "get_plot_export_dir", lambda: str(tmp_path))

    widget = tpw.TrackingPlotWidget()
    widget.set_export_name_hint("ML Feature Scatter")
    rng = np.random.default_rng(0)
    for color in ("#4c9be8", "#e8734c"):
        widget.plot(
            rng.standard_normal(200),
            rng.standard_normal(200),
            pen=None,
            symbol="o",
            symbolSize=5,
            symbolBrush=pg.mkBrush(color + "88"),
            symbolPen=None,
        )
    widget.resize(600, 400)
    app.processEvents()

    {".svg": widget._export_as_svg, ".pdf": widget._export_as_pdf, ".png": widget._export_as_png}[
        suffix
    ]()

    written = list(tmp_path.glob(f"*{suffix}"))
    assert written, f"no {suffix} file was written"
    assert written[0].stat().st_size > 0
