# -*- mode: python ; coding: utf-8 -*-
# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""PyInstaller spec for the native Qt labeling tool."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_submodules


_spec_path = Path(globals().get("SPEC") or (Path(globals().get("SPECPATH", ".")) / "labeling_tool.spec"))
SPEC_DIR = _spec_path.resolve().parent
PROJECT_DIR = SPEC_DIR.parent
SOURCE_DIR = PROJECT_DIR / "src"
PACKAGE_DIR = SOURCE_DIR / "labeling_tool"
ENTRY_SCRIPT = PACKAGE_DIR / "app.py"

PACKAGE_INIT: dict[str, object] = {}
exec((PACKAGE_DIR / "__init__.py").read_text(encoding="utf-8"), PACKAGE_INIT)
APP_VERSION = str(PACKAGE_INIT.get("__version__", "0.0.0"))
APP_VERSION_PARTS = [int(part) for part in APP_VERSION.split(".")]
if len(APP_VERSION_PARTS) != 4:
    raise ValueError(f"Expected YYYY.MM.DD.NN application version, got {APP_VERSION!r}")
APP_YEAR, APP_MONTH, APP_DAY, APP_SEQUENCE = APP_VERSION_PARTS
MACOS_SHORT_VERSION = f"{APP_YEAR}.{APP_MONTH}.{APP_DAY}"
MACOS_BUILD_VERSION = f"{APP_YEAR:04d}{APP_MONTH:02d}{APP_DAY:02d}.{APP_SEQUENCE}"

APP_NAME = os.environ.get("LABEL_TOOL_APP_NAME", "LabelingTool").strip() or "LabelingTool"
BUNDLE_ID = os.environ.get("LABEL_TOOL_BUNDLE_ID", "org.labelingtool.app").strip() or "org.labelingtool.app"
ICON_PATH_RAW = os.environ.get("LABEL_TOOL_BUILD_ICON", "").strip()
if ICON_PATH_RAW:
    ICON_PATH = str(Path(ICON_PATH_RAW).expanduser().resolve(strict=False))
elif sys.platform == "darwin":
    ICON_PATH = str(SPEC_DIR / "icons" / "labeling_tool.icns")
elif sys.platform == "win32":
    ICON_PATH = str(SPEC_DIR / "icons" / "labeling_tool.ico")
else:
    ICON_PATH = None
INCLUDE_ML = os.environ.get("LABEL_TOOL_BUILD_INCLUDE_ML", "1").strip().lower() not in {
    "0",
    "false",
    "no",
    "off",
}
TARGET_ARCH_RAW = os.environ.get("LABEL_TOOL_BUILD_TARGET_ARCH", "").strip()
TARGET_ARCH = TARGET_ARCH_RAW if TARGET_ARCH_RAW in {"x86_64", "arm64", "universal2"} else None


def _collect_package_datas() -> list[tuple[str, str]]:
    datas = [(str(PACKAGE_DIR / "assets" / "labeling_tool.png"), "labeling_tool/assets")]

    if INCLUDE_ML:
        # Include only models approved in the manifest.
        import json

        model_dir = PACKAGE_DIR / "ml" / "models"
        manifest_path = model_dir / "model_manifest.json"
        if not manifest_path.exists():
            print(
                "WARNING: no model manifest found; the build will contain no "
                "ML models. Approve models with tools/maintenance/approve_model.py."
            )
        else:
            datas.append(
                (str(manifest_path), "labeling_tool/ml/models")
            )
            approved = json.loads(manifest_path.read_text(encoding="utf-8")).get("models", {})
            for name in sorted(approved):
                path = model_dir / str(name)
                if not path.is_file():
                    print(f"WARNING: approved model missing from build: {name}")
                    continue
                datas.append((str(path), "labeling_tool/ml/models"))

    return datas


hiddenimports = [
    "PySide6.QtSvg",
    "PySide6.QtOpenGL",
    "PySide6.QtMultimedia",
    "PySide6.QtMultimediaWidgets",
    "pyqtgraph.exporters",
    "pyqtgraph.opengl",
    "pyqtgraph.opengl.GLViewWidget",
]

if INCLUDE_ML:
    hiddenimports.extend(
        [
            "labeling_tool.ml",
            "labeling_tool.ml.labeling_ml",
            "labeling_tool.ml.training_runner",
            "labeling_tool.ml.workbench_analysis",
            "labeling_tool.services.ml_workbench_service",
        ]
    )
    hiddenimports.extend(collect_submodules("sklearn"))
    hiddenimports.extend(collect_submodules("joblib"))
    hiddenimports.extend(collect_submodules("threadpoolctl"))


a = Analysis(
    [str(ENTRY_SCRIPT)],
    pathex=[str(SOURCE_DIR)],
    binaries=[],
    datas=_collect_package_datas(),
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        "numpy.tests",
        "scipy.tests",
        "pytest",
        "tkinter",
    ],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name=APP_NAME,
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    icon=ICON_PATH,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=TARGET_ARCH,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name=APP_NAME,
)

if sys.platform == "darwin":
    app = BUNDLE(
        coll,
        name=f"{APP_NAME}.app",
        icon=ICON_PATH,
        bundle_identifier=BUNDLE_ID,
        info_plist={
            "CFBundleDisplayName": APP_NAME,
            "CFBundleName": APP_NAME,
            "CFBundleShortVersionString": MACOS_SHORT_VERSION,
            "CFBundleVersion": MACOS_BUILD_VERSION,
            "NSHighResolutionCapable": "True",
        },
    )
