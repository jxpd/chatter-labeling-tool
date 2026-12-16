# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Startup script for the native Qt/PyQtGraph UI."""

from __future__ import annotations

import glob
import logging
import multiprocessing
import os
import subprocess
import sys
from pathlib import Path


def _prepare_frozen_multiprocessing() -> None:
    try:
        multiprocessing.freeze_support()
    except Exception:
        pass


_prepare_frozen_multiprocessing()

from PySide6 import QtCore, QtGui, QtWidgets

if __package__ in (None, ""):
    PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))
    SOURCE_ROOT = os.path.dirname(PACKAGE_DIR)
    if SOURCE_ROOT not in sys.path:
        sys.path.insert(0, SOURCE_ROOT)

from labeling_tool.runtime_config import (
    PACKAGE_DIR as LABELING_TOOL_PACKAGE_DIR,
    ensure_dataset_manifest,
    find_existing_data_dir,
    get_configured_data_dir,
    get_dataset_dirname,
    get_dataset_root_validation_error,
    get_default_labeler_id,
    get_recommended_data_dir,
    is_project_machine_measurement_path,
    set_default_labeler_id,
    set_runtime_value,
)
from labeling_tool.io.csv_import import is_likely_measurement_csv_path
from labeling_tool.app_logging import (
    get_latest_log_path,
    install_qt_message_logging,
    setup_app_logging,
)
from labeling_tool.ui.debug import qt_debug

logger = logging.getLogger(__name__)


def _has_supported_measurements(data_dir: str) -> bool:
    if not os.path.isdir(data_dir):
        return False
    for path in glob.iglob(os.path.join(data_dir, "**", "*.mat"), recursive=True):
        if is_project_machine_measurement_path(path, data_dir=data_dir):
            return True
    for path in glob.iglob(os.path.join(data_dir, "**", "*.csv"), recursive=True):
        if is_likely_measurement_csv_path(path) and is_project_machine_measurement_path(
            path,
            data_dir=data_dir,
        ):
            return True
    return False


def _supported_measurement_hint() -> str:
    dataset_dirname = get_dataset_dirname()
    return (
        "Supported measurement files are:\n"
        "- MATLAB files (*.mat)\n"
        "- CSV measurement files with configurable import mappings (*.csv)\n\n"
        f"Place measurement files inside {dataset_dirname}/, grouped as "
        "<project>/<machine>/<measurement>.\n"
        f"Recommended canonical data root: {dataset_dirname}/"
    )


def _activate_window(window: QtWidgets.QWidget) -> None:
    app = QtWidgets.QApplication.instance()
    if not window.isVisible():
        window.show()
    dialog_window = window.windowHandle()
    if dialog_window is not None:
        dialog_window.requestActivate()
    window.raise_()
    window.activateWindow()
    app.setActiveWindow(window)
    app.processEvents()
    if sys.platform == "darwin":
        script = (
            'tell application "System Events" '
            f'to set frontmost of first process whose unix id is {os.getpid()} to true'
        )
        try:
            subprocess.run(
                ["osascript", "-e", script],
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except OSError:
            pass
        app.processEvents()
        window.raise_()
        window.activateWindow()


def _create_startup_splash() -> QtWidgets.QSplashScreen:
    pixmap = QtGui.QPixmap(560, 220)
    pixmap.fill(QtGui.QColor("#10202f"))
    painter = QtGui.QPainter(pixmap)
    painter.setRenderHint(QtGui.QPainter.Antialiasing)
    painter.fillRect(0, 0, 560, 220, QtGui.QColor("#10202f"))
    painter.setPen(QtGui.QColor("#eaf4ff"))
    title_font = QtGui.QFont()
    title_font.setPointSize(22)
    title_font.setBold(True)
    painter.setFont(title_font)
    painter.drawText(QtCore.QRect(28, 34, 504, 44), QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter, "Labeling Tool")
    painter.setPen(QtGui.QColor("#8fb7d9"))
    subtitle_font = QtGui.QFont()
    subtitle_font.setPointSize(10)
    painter.setFont(subtitle_font)
    painter.drawText(
        QtCore.QRect(30, 78, 500, 28),
        QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter,
        "Initializing measurements, labels, and ML components ...",
    )
    painter.setPen(QtGui.QColor("#2c7fb8"))
    painter.setBrush(QtGui.QColor("#2c7fb8"))
    painter.drawRoundedRect(30, 136, 500, 4, 2, 2)
    painter.end()
    return QtWidgets.QSplashScreen(pixmap)


def _update_splash(splash: QtWidgets.QSplashScreen | None, message: str) -> None:
    if splash is None:
        return
    splash.showMessage(
        str(message),
        QtCore.Qt.AlignLeft | QtCore.Qt.AlignBottom,
        QtGui.QColor("#ffffff"),
    )
    app = QtWidgets.QApplication.instance()
    if app is not None:
        app.processEvents()


def _browse_for_data_dir(parent: QtWidgets.QWidget, start_dir: str) -> str | None:
    _activate_window(parent)
    options = QtWidgets.QFileDialog.Options()
    options |= QtWidgets.QFileDialog.ShowDirsOnly
    options |= QtWidgets.QFileDialog.DontResolveSymlinks
    selected = QtWidgets.QFileDialog.getExistingDirectory(
        parent,
        "Choose Measurement Data Root",
        start_dir,
        options,
    )
    return selected or None


def _startup_data_dir_decision_dialog(
    *,
    title: str,
    text: str,
    start_dir: str,
    recommended_dir: str,
    recommended_exists: bool,
) -> str | None:
    dialog = QtWidgets.QDialog(None)
    dialog.setWindowTitle(title)
    dialog.setModal(True)
    dialog.setWindowFlag(QtCore.Qt.WindowStaysOnTopHint, True)

    layout = QtWidgets.QVBoxLayout(dialog)
    info_label = QtWidgets.QLabel(text)
    info_label.setWordWrap(True)
    layout.addWidget(info_label)

    button_box = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Cancel)
    choose_button = button_box.addButton("Choose Folder ...", QtWidgets.QDialogButtonBox.ActionRole)
    recommended_label = "Use Recommended Folder" if recommended_exists else "Create Recommended Folder"
    recommended_button = button_box.addButton(recommended_label, QtWidgets.QDialogButtonBox.AcceptRole)
    button_box.button(QtWidgets.QDialogButtonBox.Cancel).setText("Cancel")
    layout.addWidget(button_box)

    result: dict[str, str | None] = {"value": None}

    def _choose_existing() -> None:
        selected_dir = _browse_for_data_dir(dialog, start_dir)
        if not selected_dir:
            return
        result["value"] = os.path.abspath(os.path.expanduser(selected_dir))
        dialog.done(2)

    def _use_recommended() -> None:
        normalized_dir = os.path.abspath(os.path.expanduser(recommended_dir))
        if not os.path.isdir(normalized_dir):
            try:
                os.makedirs(normalized_dir, exist_ok=True)
            except OSError as exc:
                QtWidgets.QMessageBox.warning(
                    dialog,
                    "Folder Could Not Be Created",
                    f"The recommended measurement data root could not be created:\n{normalized_dir}\n\n{exc}",
                )
                return
        ensure_dataset_manifest(normalized_dir)
        result["value"] = normalized_dir
        dialog.accept()

    choose_button.clicked.connect(_choose_existing)
    recommended_button.clicked.connect(_use_recommended)
    button_box.rejected.connect(dialog.reject)

    _activate_window(dialog)
    outcome = dialog.exec()
    if outcome in (QtWidgets.QDialog.Accepted, 2):
        return result["value"]
    return None


def _prompt_for_startup_data_dir() -> str | None:
    configured_dir = get_configured_data_dir()
    recommended_dir = os.path.abspath(os.path.expanduser(get_recommended_data_dir()))

    if configured_dir:
        configured_dir = os.path.abspath(os.path.expanduser(configured_dir))
        configured_error = get_dataset_root_validation_error(configured_dir, allow_create=True)
        if configured_error is None:
            ensure_dataset_manifest(configured_dir)
            return configured_dir

    existing_dir = find_existing_data_dir()
    if existing_dir:
        ensure_dataset_manifest(existing_dir)
        set_runtime_value("data_dir", existing_dir)
        return existing_dir

    # On first start the app folder may not exist, but Documents usually does.
    start_dir = next(
        (str(parent) for parent in Path(recommended_dir).parents if os.path.isdir(parent)),
        str(Path.home()),
    )

    if configured_dir and os.path.isdir(configured_dir):
        title = "No Measurement Files Found"
        text = (
            "The currently configured measurement data root exists, but contains no "
            "supported measurement files.\n\n"
            f"Current Root: {configured_dir}\n"
            f"Recommended Root: {recommended_dir}\n\n"
            f"{_supported_measurement_hint()}\n\n"
            "Choose an existing folder or use the recommended folder."
        )
    elif configured_dir:
        title = "Measurement Data Root Not Found"
        text = (
            "The currently configured measurement data root was not found.\n"
            f"Current Root: {configured_dir}\n"
            f"Recommended Root: {recommended_dir}\n\n"
            f"{_supported_measurement_hint()}\n\n"
            "Choose an existing folder or create the recommended folder."
        )
    elif os.path.isdir(recommended_dir):
        title = "No Measurement Files Found"
        text = (
            "The recommended measurement data root was found, but does not yet contain any "
            "supported measurement files.\n\n"
            f"Recommended Root: {recommended_dir}\n\n"
            f"{_supported_measurement_hint()}\n\n"
            "Use this folder or choose another existing root."
        )
    else:
        title = "Measurement Data Root Not Found"
        text = (
            "The recommended measurement data root has not been found yet.\n"
            f"Recommended Root: {recommended_dir}\n\n"
            f"{_supported_measurement_hint()}\n\n"
            "Create the recommended folder or choose an existing folder."
        )

    while True:
        selected_dir = _startup_data_dir_decision_dialog(
            title=title,
            text=text,
            start_dir=start_dir,
            recommended_dir=recommended_dir,
            recommended_exists=os.path.isdir(recommended_dir),
        )
        if not selected_dir:
            return None

        selected_dir = os.path.abspath(os.path.expanduser(selected_dir))
        root_error = get_dataset_root_validation_error(selected_dir, allow_create=True)
        if root_error:
            QtWidgets.QMessageBox.warning(
                None,
                "Invalid Measurement Data Root",
                root_error,
            )
            start_dir = os.path.dirname(selected_dir) or start_dir
            title = "Invalid Measurement Data Root"
            text = (
                f"{root_error}\n\n"
                f"Recommended Root: {recommended_dir}\n\n"
                "Please choose a valid measurement data root "
                "or create the recommended folder."
            )
            continue
        ensure_dataset_manifest(selected_dir)
        set_runtime_value("data_dir", selected_dir)
        return selected_dir


def _prompt_for_labeler_id() -> str | None:
    current_labeler_id = get_default_labeler_id()
    if current_labeler_id:
        return current_labeler_id

    while True:
        dialog = QtWidgets.QInputDialog()
        dialog.setWindowTitle("Set Labeler ID")
        dialog.setLabelText(
            "Choose an ID for your label sets.\n\n"
            "It selects your saved label set and prevents "
            "different local users from silently overwriting the same saved labels.\n\n"
            "Examples: labeler-1, labeler-2."
        )
        dialog.setTextValue(current_labeler_id or "")
        dialog.setOkButtonText("Save")
        dialog.setCancelButtonText("Cancel")
        dialog.resize(520, dialog.sizeHint().height())
        _activate_window(dialog)
        if dialog.exec() != QtWidgets.QDialog.Accepted:
            return None

        try:
            return set_default_labeler_id(dialog.textValue())
        except ValueError:
            QtWidgets.QMessageBox.warning(
                None,
                "Invalid Labeler ID",
                "Please enter a non-empty labeler ID.",
            )


def _configure_default_opengl_format() -> None:
    fmt = QtGui.QSurfaceFormat()
    fmt.setRenderableType(QtGui.QSurfaceFormat.OpenGL)
    fmt.setDepthBufferSize(24)
    fmt.setStencilBufferSize(8)
    fmt.setAlphaBufferSize(8)
    fmt.setSwapBehavior(QtGui.QSurfaceFormat.DoubleBuffer)
    fmt.setSamples(4)
    QtGui.QSurfaceFormat.setDefaultFormat(fmt)
    qt_debug(
        "orbit-ui",
        (
            "default OpenGL format configured("
            f"depth={fmt.depthBufferSize()}, stencil={fmt.stencilBufferSize()}, "
            f"alpha={fmt.alphaBufferSize()}, samples={fmt.samples()})"
        ),
        throttle_key="opengl-format",
        min_interval_s=0.0,
    )


def _set_application_icon(app: QtWidgets.QApplication) -> bool:
    """Load the icon from the package in both source and frozen builds."""
    icon_path = LABELING_TOOL_PACKAGE_DIR / "assets" / "labeling_tool.png"
    pixmap = QtGui.QPixmap(str(icon_path))
    if pixmap.isNull():
        logger.warning("Could not load application icon: %s", icon_path)
        return False
    app.setWindowIcon(QtGui.QIcon(pixmap))
    return True


def _run_smoke_test() -> int:
    """Non-interactive startup check for CI and packaged builds.

    Loads the icon and model manifest and instantiates the main pages offscreen
    so a broken build fails with a non-zero exit code.
    """

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    log_path = setup_app_logging()
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    if not _set_application_icon(app):
        print("SMOKE_ERROR application icon could not be loaded", file=sys.stderr)
        return 1
    from labeling_tool.ml.model_gate import load_model_manifest
    from labeling_tool.ui.pages.analysis_page import AnalysisPage
    from labeling_tool.ui.pages.comparison_page import ComparisonPage
    from labeling_tool.ui.pages.dashboard_page import DashboardPage
    from labeling_tool.ui.pages.ml_page import MlPage
    from labeling_tool.ui.pages.settings_page import SettingsPage

    pages = [
        DashboardPage(),
        AnalysisPage(),
        ComparisonPage(),
        SettingsPage(),
        MlPage(),
    ]
    page_names = [type(page).__name__ for page in pages]
    approved_models = len(load_model_manifest())
    message = (
        f"SMOKE_OK pages={page_names} approved_models={approved_models} "
        f"qt={QtCore.qVersion()} log={log_path}"
    )
    print(message)
    logger.info(message)
    del app
    return 0


def main() -> int:
    if "--ml-runner" in sys.argv[1:]:
        argument_index = sys.argv.index("--ml-runner")
        try:
            request_path = sys.argv[argument_index + 1]
        except IndexError:
            print("--ml-runner requires a request path.", file=sys.stderr)
            return 1
        from labeling_tool.ml.training_runner import (
            main as run_ml_request,
        )

        return run_ml_request([request_path])
    if "--smoke-test" in sys.argv[1:]:
        return _run_smoke_test()
    log_path = setup_app_logging()
    logger.info("Starting Qt labeling tool log_path=%s", log_path)
    QtCore.QCoreApplication.setAttribute(QtCore.Qt.ApplicationAttribute.AA_ShareOpenGLContexts, True)
    qt_debug(
        "orbit-ui",
        "Qt attribute AA_ShareOpenGLContexts enabled.",
        throttle_key="share-opengl-contexts",
        min_interval_s=0.0,
    )
    _configure_default_opengl_format()
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    install_qt_message_logging()
    _set_application_icon(app)
    splash = _create_startup_splash()
    splash.show()
    _update_splash(splash, "Starting UI ...")
    qt_debug(
        "orbit-ui",
        (
            f"QApplication created(platform={app.platformName()}, "
            f"qt_version={QtCore.qVersion()})"
        ),
        throttle_key="app-created",
        min_interval_s=0.0,
    )
    logger.info("QApplication ready platform=%s qt_version=%s", app.platformName(), QtCore.qVersion())
    _update_splash(splash, "Checking measurement data root ...")
    data_dir = _prompt_for_startup_data_dir()
    if not data_dir:
        logger.info("Startup canceled before data root selection")
        splash.close()
        return 0
    logger.info("Using data_dir=%s", data_dir)
    _update_splash(splash, "Checking labeler ID ...")
    if _prompt_for_labeler_id() is None:
        logger.info("Startup canceled before labeler id selection")
        splash.close()
        return 0
    _update_splash(splash, "Loading main window ...")
    from labeling_tool.ui.main_window import PyQtLabelingMainWindow

    window = PyQtLabelingMainWindow(data_dir)
    _update_splash(splash, "Opening application ...")
    window.show()
    splash.finish(window)
    logger.info("Main window shown latest_log=%s", get_latest_log_path())
    _warn_about_user_config_overrides(window)
    return app.exec()


def _warn_about_user_config_overrides(window: QtWidgets.QWidget) -> None:
    """Surface unreadable user config files instead of silently using defaults."""

    from labeling_tool.core.data_utils import (
        get_user_config_load_warnings,
    )
    from labeling_tool.runtime_config import (
        get_runtime_config_load_warnings,
    )

    warnings = get_runtime_config_load_warnings() + get_user_config_load_warnings()
    if not warnings:
        return
    QtWidgets.QMessageBox.warning(
        window,
        "Configuration Warning",
        "\n\n".join(warnings),
    )


if __name__ == "__main__":
    raise SystemExit(main())
