# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Global pytest isolation for user-owned application state."""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from labeling_tool import runtime_config


def pytest_configure(config: pytest.Config) -> None:
    """Redirect the runtime-config path away from the real user file for the
    entire pytest process, permanently.

    A per-test fixture alone is not enough: a Qt widget built during a test can
    start a QTimer whose deferred ``_save_form_state`` fires on the event loop
    *after* that test's teardown (during a later test, at session teardown, or
    at interpreter shutdown). If any teardown has restored the real
    ``RUNTIME_CONFIG_PATH`` by then, that late write clobbers the user's real
    settings (observed: the ML page wiping the file down to ``ml_page_*`` keys).

    Setting the module global and the ``LABEL_TOOL_RUNTIME_CONFIG`` env var
    (inherited by subprocesses) here -- once, before collection, and never
    restoring them -- means no code path in the test process can ever reach the
    real file. The per-test fixture below still redirects to a fresh file for
    hermeticity; its monkeypatch simply restores to this isolated baseline.
    """

    isolated = Path(tempfile.mkdtemp(prefix="labeltool-pytest-")) / "runtime_settings.json"
    os.environ["LABEL_TOOL_RUNTIME_CONFIG"] = str(isolated)
    runtime_config.RUNTIME_CONFIG_PATH = isolated
    runtime_config._RUNTIME_CONFIG = {}


@pytest.fixture(autouse=True)
def isolate_runtime_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Prevent tests and their subprocesses from changing real user settings."""

    settings_path = tmp_path / "runtime_settings.json"
    monkeypatch.setenv("LABEL_TOOL_RUNTIME_CONFIG", str(settings_path))
    monkeypatch.setattr(runtime_config, "RUNTIME_CONFIG_PATH", settings_path)
    # A deterministic test identity replaces the real user's labeler setting;
    # tests that exercise missing/changed identities override this explicitly.
    monkeypatch.setattr(runtime_config, "_RUNTIME_CONFIG", {"labeler_id": "pytest"})
    monkeypatch.setattr(runtime_config, "_RUNTIME_CONFIG_LOAD_WARNINGS", [])
    yield
