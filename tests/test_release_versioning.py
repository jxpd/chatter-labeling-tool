# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Release-version invariants for the Labeling Tool."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from labeling_tool import __version__
from tools.release import (
    artifact_version,
    check_versions,
    normalized_package_version,
    parse_calver,
    read_lock_version,
    read_versions,
    update_versions,
)


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


def test_current_release_version_is_synchronized_and_valid() -> None:
    assert __version__ == "2026.12.16.01"
    assert check_versions(PACKAGE_ROOT) == __version__
    assert read_versions(PACKAGE_ROOT) == (__version__, __version__)
    assert read_lock_version(PACKAGE_ROOT) == "2026.12.16.1"


def test_calver_is_sortable_and_formats_artifact_date() -> None:
    assert parse_calver("2026.07.08.01") == (2026, 7, 8, 1)
    assert artifact_version("2026.07.08.01") == "2026-07-08.01"
    assert normalized_package_version("2026.07.08.01") == "2026.7.8.1"
    assert "2026-07-08.09" < "2026-07-08.10" < "2026-07-09.01"


@pytest.mark.parametrize(
    "version",
    ["2026.7.08.01", "2026.07.8.01", "2026.07.08.00", "2026.02.30.01", "v2026.07.08.01"],
)
def test_invalid_release_versions_are_rejected(version: str) -> None:
    with pytest.raises(ValueError):
        parse_calver(version)


def test_release_update_changes_both_version_sources(tmp_path: Path) -> None:
    package_dir = tmp_path / "src" / "labeling_tool"
    package_dir.mkdir(parents=True)
    (package_dir / "__init__.py").write_text(
        '__version__ = "2026.07.08.01"\n',
        encoding="utf-8",
    )
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "labeling-tool"\nversion = "2026.07.08.01"\n',
        encoding="utf-8",
    )
    (tmp_path / "uv.lock").write_text(
        'version = 1\n\n[[package]]\nname = "labeling-tool"\nversion = "2026.7.8.1"\n',
        encoding="utf-8",
    )

    update_versions("2026.07.08.02", tmp_path)

    assert read_versions(tmp_path) == ("2026.07.08.02", "2026.07.08.02")
    assert read_lock_version(tmp_path) == "2026.7.8.2"

    with pytest.raises(ValueError, match="must be newer"):
        update_versions("2026.07.08.02", tmp_path)
