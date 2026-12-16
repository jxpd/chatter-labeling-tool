#!/usr/bin/env python3
# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Validate and update the Labeling Tool CalVer release number."""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path
import re


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
INIT_PATH = Path("src/labeling_tool/__init__.py")
PYPROJECT_PATH = Path("pyproject.toml")
UV_LOCK_PATH = Path("uv.lock")
CALVER_PATTERN = re.compile(
    r"^(?P<year>\d{4})\.(?P<month>\d{2})\.(?P<day>\d{2})\.(?P<sequence>\d{2})$"
)
INIT_VERSION_PATTERN = re.compile(r'(?m)^__version__\s*=\s*"([^"]+)"\s*$')
PYPROJECT_VERSION_PATTERN = re.compile(
    r'(?m)^(?P<prefix>version\s*=\s*)"(?P<version>[^"]+)"\s*$'
)
UV_LOCK_VERSION_PATTERN = re.compile(
    r'(?ms)(?P<prefix>\[\[package\]\]\nname = "labeling-tool"\nversion = ")'
    r'(?P<version>[^"]+)(?P<suffix>")'
)


def parse_calver(value: str) -> tuple[int, int, int, int]:
    """Validate ``YYYY.MM.DD.NN`` and return sortable integer components."""

    match = CALVER_PATTERN.fullmatch(str(value or "").strip())
    if match is None:
        raise ValueError("Version must use YYYY.MM.DD.NN, for example 2026.07.08.01.")
    year = int(match.group("year"))
    month = int(match.group("month"))
    day = int(match.group("day"))
    sequence = int(match.group("sequence"))
    date(year, month, day)
    if sequence < 1:
        raise ValueError("The daily release sequence must start at 01.")
    return year, month, day, sequence


def artifact_version(value: str) -> str:
    """Return the ISO-style version used in lexically sortable filenames."""

    year, month, day, sequence = parse_calver(value)
    return f"{year:04d}-{month:02d}-{day:02d}.{sequence:02d}"


def normalized_package_version(value: str) -> str:
    """Return the PEP 440-normalized form written by package lock tools."""

    year, month, day, sequence = parse_calver(value)
    return f"{year}.{month}.{day}.{sequence}"


def read_versions(root: Path = PACKAGE_ROOT) -> tuple[str, str]:
    init_text = (root / INIT_PATH).read_text(encoding="utf-8")
    pyproject_text = (root / PYPROJECT_PATH).read_text(encoding="utf-8")
    init_match = INIT_VERSION_PATTERN.search(init_text)
    pyproject_match = PYPROJECT_VERSION_PATTERN.search(pyproject_text)
    if init_match is None or pyproject_match is None:
        raise RuntimeError("Could not locate both application version declarations.")
    return init_match.group(1), pyproject_match.group("version")


def read_lock_version(root: Path = PACKAGE_ROOT) -> str:
    lock_text = (root / UV_LOCK_PATH).read_text(encoding="utf-8")
    lock_match = UV_LOCK_VERSION_PATTERN.search(lock_text)
    if lock_match is None:
        raise RuntimeError("Could not locate the project version in uv.lock.")
    return lock_match.group("version")


def check_versions(root: Path = PACKAGE_ROOT) -> str:
    init_version, project_version = read_versions(root)
    if init_version != project_version:
        raise ValueError(
            f"Version mismatch: __init__.py={init_version}, pyproject.toml={project_version}"
        )
    parse_calver(init_version)
    expected_lock_version = normalized_package_version(init_version)
    lock_version = read_lock_version(root)
    if lock_version != expected_lock_version:
        raise ValueError(
            f"Version mismatch: uv.lock={lock_version}, expected={expected_lock_version}"
        )
    return init_version


def update_versions(version: str, root: Path = PACKAGE_ROOT) -> None:
    next_version_parts = parse_calver(version)
    current_version = check_versions(root)
    if next_version_parts <= parse_calver(current_version):
        raise ValueError(
            f"New version {version} must be newer than current version {current_version}."
        )
    init_path = root / INIT_PATH
    pyproject_path = root / PYPROJECT_PATH
    lock_path = root / UV_LOCK_PATH
    init_text = init_path.read_text(encoding="utf-8")
    pyproject_text = pyproject_path.read_text(encoding="utf-8")
    lock_text = lock_path.read_text(encoding="utf-8")
    next_init = INIT_VERSION_PATTERN.sub(f'__version__ = "{version}"', init_text, count=1)
    next_pyproject = PYPROJECT_VERSION_PATTERN.sub(
        lambda match: f'{match.group("prefix")}"{version}"',
        pyproject_text,
        count=1,
    )
    next_lock = UV_LOCK_VERSION_PATTERN.sub(
        lambda match: (
            f'{match.group("prefix")}{normalized_package_version(version)}'
            f'{match.group("suffix")}'
        ),
        lock_text,
        count=1,
    )
    init_path.write_text(next_init, encoding="utf-8")
    pyproject_path.write_text(next_pyproject, encoding="utf-8")
    lock_path.write_text(next_lock, encoding="utf-8")
    check_versions(root)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Check or update the Labeling Tool YYYY.MM.DD.NN version."
    )
    parser.add_argument("version", nargs="?", help="New version in YYYY.MM.DD.NN format.")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Only verify format and equality of both version declarations.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.check and args.version:
        raise SystemExit("--check cannot be combined with a new version.")
    if args.check or not args.version:
        version = check_versions()
        print(f"Version OK: {version}")
        return 0

    update_versions(args.version)
    print(f"Version updated: {args.version}")
    print(f"Git tag: v{args.version}")
    print(f"Artifact version: {artifact_version(args.version)}")
    print("Next: run all tests, commit, tag, then build from the tag.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
