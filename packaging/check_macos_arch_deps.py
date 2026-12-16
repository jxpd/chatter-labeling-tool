#!/usr/bin/env python3
# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Preflight checks for macOS packaging dependency architectures."""

from __future__ import annotations

import argparse
import importlib
import platform
import subprocess
import sys
from pathlib import Path


CORE_IMPORTS = [
    ("PyInstaller", "PyInstaller"),
    ("numpy", "numpy"),
    ("scipy", "scipy"),
    ("pandas", "pandas"),
    ("PySide6", "PySide6"),
    ("shiboken6", "shiboken6"),
    ("pyqtgraph", "pyqtgraph"),
    ("OpenGL", "PyOpenGL"),
]

ML_IMPORTS = [
    ("sklearn", "scikit-learn"),
    ("joblib", "joblib"),
    ("threadpoolctl", "threadpoolctl"),
]

SCAN_EXTENSIONS = {".so", ".dylib"}
MAX_REPORTED_BINARIES = 40


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Validate that macOS packaging dependencies can be imported and "
            "that native binaries contain the requested architecture slice."
        )
    )
    parser.add_argument(
        "--arch",
        choices=("auto", "arm64", "x86_64", "universal2"),
        default="auto",
        help="Requested macOS target architecture.",
    )
    parser.add_argument(
        "--with-ml",
        action="store_true",
        help="Also check ML dependencies.",
    )
    return parser.parse_args()


def _module_root(module_name: str) -> Path | None:
    module = importlib.import_module(module_name)
    raw_file = getattr(module, "__file__", None)
    if not raw_file:
        return None
    path = Path(raw_file).resolve()
    if path.name == "__init__.py":
        return path.parent
    return path


def _lipo_archs(path: Path) -> set[str]:
    try:
        completed = subprocess.run(
            ["lipo", "-archs", str(path)],
            check=True,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
    except (OSError, subprocess.CalledProcessError):
        return set()
    return set(completed.stdout.strip().split())


def _iter_native_binaries(root: Path) -> list[Path]:
    if root.is_file():
        return [root] if root.suffix in SCAN_EXTENSIONS else []
    if not root.is_dir():
        return []
    return [
        path
        for path in root.rglob("*")
        if path.is_file() and path.suffix in SCAN_EXTENSIONS
    ]


def _missing_arches(archs: set[str], target_arch: str) -> set[str]:
    if target_arch == "universal2":
        return {"arm64", "x86_64"} - archs
    if target_arch in {"arm64", "x86_64"}:
        return {target_arch} - archs
    return set()


def _format_path(path: Path) -> str:
    try:
        return str(path.relative_to(Path.cwd()))
    except ValueError:
        return str(path)


def _exception_summary(exc: BaseException) -> str:
    parts: list[str] = []
    current: BaseException | None = exc
    seen: set[int] = set()

    while current is not None and id(current) not in seen:
        seen.add(id(current))
        text = str(current).strip()
        if text and text not in parts:
            parts.append(text)
        current = current.__cause__ or current.__context__

    return " | Cause: ".join(parts) if parts else repr(exc)


def main() -> int:
    args = _parse_args()
    target_arch = args.arch
    if target_arch == "auto":
        target_arch = platform.machine()

    imports = list(CORE_IMPORTS)
    if args.with_ml:
        imports.extend(ML_IMPORTS)

    missing_packages: list[tuple[str, str, str]] = []
    roots: list[tuple[str, Path]] = []

    for module_name, package_name in imports:
        try:
            root = _module_root(module_name)
        except Exception as exc:
            missing_packages.append((module_name, package_name, _exception_summary(exc)))
            continue
        if root is not None and module_name != "PyInstaller":
            roots.append((package_name, root))

    incompatible: list[tuple[Path, set[str], set[str]]] = []
    seen_paths: set[Path] = set()

    for _package_name, root in roots:
        for binary in _iter_native_binaries(root):
            if binary in seen_paths:
                continue
            seen_paths.add(binary)
            archs = _lipo_archs(binary)
            if not archs:
                continue
            missing = _missing_arches(archs, target_arch)
            if missing:
                incompatible.append((binary, archs, missing))

    if not missing_packages and not incompatible:
        print(f"macOS dependency architecture preflight OK: {target_arch}")
        return 0

    print(f"macOS dependency architecture preflight failed: {target_arch}", file=sys.stderr)

    if missing_packages:
        print("", file=sys.stderr)
        print("Packages that could not be imported:", file=sys.stderr)
        for module_name, package_name, error in missing_packages:
            print(f"  - {package_name} ({module_name}): {error}", file=sys.stderr)

    if incompatible:
        print("", file=sys.stderr)
        print("Native binaries missing a required architecture slice:", file=sys.stderr)
        for binary, archs, missing in incompatible[:MAX_REPORTED_BINARIES]:
            arch_list = " ".join(sorted(archs)) or "unknown"
            missing_list = " ".join(sorted(missing))
            print(
                f"  - {_format_path(binary)}: present={arch_list}; missing={missing_list}",
                file=sys.stderr,
            )
        remaining = len(incompatible) - MAX_REPORTED_BINARIES
        if remaining > 0:
            print(f"  ... {remaining} more binaries", file=sys.stderr)

    print("", file=sys.stderr)
    if target_arch == "universal2":
        print(
            "Note: a universal2 build requires every native wheel to contain "
            "both arm64 and x86_64 slices. pip commonly installs arm64-only "
            "wheels on Apple Silicon; major packages such as numpy, scipy, "
            "pandas, and scikit-learn currently do not publish universal2 "
            "wheels for Python 3.13.",
            file=sys.stderr,
        )
        print(
            "Practical alternative: create separate arm64 and x86_64 builds.",
            file=sys.stderr,
        )
    else:
        print(
            f"Note: every native wheel must contain a {target_arch} slice for "
            f"a {target_arch} build. Prefer a separate virtual environment "
            "whose packages were installed under that architecture.",
            file=sys.stderr,
        )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
