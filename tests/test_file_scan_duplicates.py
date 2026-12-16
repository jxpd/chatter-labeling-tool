# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Tests for content-hash duplicate detection in the file scan."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from labeling_tool.io.annotation_json import compute_file_sha256
from labeling_tool.services.file_scan_service import (
    duplicate_hashes,
    find_duplicate_groups,
)


def test_duplicate_hashes_returns_only_shared_content() -> None:
    cache = {
        "/data/a.mat": {"source_sha256": "AAA"},
        "/data/copy_of_a.mat": {"source_sha256": "AAA"},
        "/data/b.mat": {"source_sha256": "BBB"},
        "/data/unreadable.mat": {"status": "error"},  # no hash
    }
    assert duplicate_hashes(cache) == {"AAA"}


def test_find_duplicate_groups_maps_hash_to_paths() -> None:
    cache = {
        "/data/a.mat": {"source_sha256": "AAA"},
        "/data/copy_of_a.mat": {"source_sha256": "AAA"},
        "/data/b.mat": {"source_sha256": "BBB"},
    }
    groups = find_duplicate_groups(cache)
    assert set(groups) == {"AAA"}
    assert set(groups["AAA"]) == {"/data/a.mat", "/data/copy_of_a.mat"}


def test_identical_files_share_a_hash_and_are_flagged(tmp_path: Path) -> None:
    labeled = tmp_path / "n_2800_ap_1.7.mat"
    labeled.write_bytes(b"identical-measurement-bytes")
    duplicate = tmp_path / "convSLD_n_2800_ap_1.7.mat"  # renamed copy, same bytes
    duplicate.write_bytes(b"identical-measurement-bytes")
    other = tmp_path / "different.mat"
    other.write_bytes(b"other-bytes")

    digest = compute_file_sha256(str(labeled))
    assert digest == compute_file_sha256(str(duplicate))
    assert digest != compute_file_sha256(str(other))

    cache = {
        str(labeled): {"source_sha256": digest},
        str(duplicate): {"source_sha256": digest},
        str(other): {"source_sha256": compute_file_sha256(str(other))},
    }
    assert duplicate_hashes(cache) == {digest}
