#!/usr/bin/env python3
# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Meta build script for macOS and Windows packaging."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
MACOS_SCRIPT = SCRIPT_DIR / "build_macos.sh"
WINDOWS_SCRIPT = SCRIPT_DIR / "build_windows.ps1"


def detect_host_platform() -> str:
    if sys.platform == "darwin":
        return "macos"
    if os.name == "nt":
        return "windows"
    return "unsupported"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Cross-platform build launcher for the labeling tool. "
            "Selects the native platform script and starts the build."
        )
    )
    parser.add_argument(
        "--target",
        choices=("auto", "macos", "windows"),
        default="auto",
        help="Target platform. 'auto' uses the current host.",
    )
    parser.add_argument(
        "--core",
        action="store_true",
        help="Core build without ML models or ML dependencies.",
    )
    parser.add_argument(
        "--with-ml",
        action="store_true",
        help="Build with ML support. This is the default unless --core is set.",
    )
    parser.add_argument(
        "--no-dmg",
        action="store_true",
        help="macOS only: do not create a DMG.",
    )
    parser.add_argument(
        "--icon",
        default="",
        help="Path to an .icns or .ico file.",
    )
    parser.add_argument(
        "--python",
        dest="python_bin",
        default=sys.executable or "python3",
        help="Python interpreter used by the native build script.",
    )
    parser.add_argument(
        "--arch",
        "--target-arch",
        dest="arch",
        choices=("auto", "native", "arm64", "x86_64", "universal2"),
        default="auto",
        help="macOS only: target architecture for the build.",
    )
    parser.add_argument(
        "--app-name",
        default="LabelingTool",
        help="Application display name.",
    )
    parser.add_argument(
        "--bundle-id",
        default="org.labelingtool.app",
        help="macOS bundle identifier and general build metadata identifier.",
    )
    return parser


def resolve_target(target: str) -> str:
    host = detect_host_platform()
    if target == "auto":
        return host
    return target


def validate_target(target: str) -> None:
    host = detect_host_platform()
    if host == "unsupported":
        raise SystemExit(
            "The build launcher currently supports only macOS and Windows."
        )
    if target != host:
        raise SystemExit(
            "Cross-building is not supported. "
            f"Current host: {host}; requested target: {target}."
        )


def _base_env(args: argparse.Namespace) -> dict[str, str]:
    env = os.environ.copy()
    env["LABEL_TOOL_APP_NAME"] = args.app_name
    env["LABEL_TOOL_BUNDLE_ID"] = args.bundle_id
    env["LABEL_TOOL_BUILD_ICON"] = args.icon
    env["LABEL_TOOL_BUILD_INCLUDE_ML"] = "0" if args.core else "1"
    env["LABEL_TOOL_BUILD_TARGET_ARCH"] = args.arch
    env["PYTHON_BIN"] = args.python_bin
    return env


def _run(cmd: list[str], *, env: dict[str, str]) -> int:
    print("Running:", " ".join(cmd), flush=True)
    completed = subprocess.run(cmd, cwd=str(SCRIPT_DIR), env=env)
    return int(completed.returncode)


def run_macos(args: argparse.Namespace) -> int:
    env = _base_env(args)
    cmd = ["bash", str(MACOS_SCRIPT)]
    if getattr(args, "no_user_args", False):
        return _run(cmd, env=env)
    if args.core:
        cmd.append("--core")
    elif args.with_ml:
        cmd.append("--with-ml")
    if args.no_dmg:
        cmd.append("--no-dmg")
    if args.icon:
        cmd.extend(["--icon", args.icon])
    if args.arch != "auto":
        cmd.extend(["--arch", args.arch])
    if getattr(args, "python_was_supplied", False) and args.python_bin:
        cmd.extend(["--python", args.python_bin])
    return _run(cmd, env=env)


def _find_powershell() -> str:
    for candidate in ("pwsh", "powershell"):
        resolved = shutil.which(candidate)
        if resolved:
            return resolved
    raise SystemExit(
        "No PowerShell interpreter was found. "
        "Install 'pwsh' or make 'powershell' available on PATH."
    )


def run_windows(args: argparse.Namespace) -> int:
    env = _base_env(args)
    powershell = _find_powershell()
    cmd = [
        powershell,
        "-ExecutionPolicy",
        "Bypass",
        "-File",
        str(WINDOWS_SCRIPT),
        "-PythonExe",
        args.python_bin,
        "-AppName",
        args.app_name,
        "-BundleId",
        args.bundle_id,
    ]
    if args.core:
        cmd.append("-Core")
    elif args.with_ml:
        cmd.append("-WithML")
    if args.icon:
        cmd.extend(["-IconPath", args.icon])
    if args.no_dmg:
        print("Note: --no-dmg has no effect on Windows.")
    if args.arch != "auto":
        print("Note: --arch has no effect on Windows.")
    return _run(cmd, env=env)


def main() -> int:
    parser = build_parser()
    raw_args = sys.argv[1:]
    args = parser.parse_args(raw_args)
    args.no_user_args = len(raw_args) == 0
    args.python_was_supplied = any(
        arg == "--python" or arg.startswith("--python=") for arg in raw_args
    )
    if args.core and args.with_ml:
        parser.error("--core and --with-ml are mutually exclusive.")

    target = resolve_target(args.target)
    validate_target(target)

    if target == "macos":
        return run_macos(args)
    if target == "windows":
        return run_windows(args)
    raise SystemExit(f"Unknown target platform: {target}")


if __name__ == "__main__":
    raise SystemExit(main())
