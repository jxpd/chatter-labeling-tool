# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Tests for algorithm-neutral optional extension discovery and resolution."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from labeling_tool.extensions.api import (
    BooleanExtensionSetting,
    ExtensionDefinition,
    LiveLabelSourceOutput,
    LiveLabelSourceProvider,
)
from labeling_tool.extensions import registry
from labeling_tool.services.label_source_engine import (
    list_label_sources,
    resolve_label_source,
)


@pytest.fixture(autouse=True)
def _isolated_registry(monkeypatch):
    """Keep installed developer extensions out of public core tests."""

    registry._reset_extension_registry_for_tests()
    monkeypatch.delenv(registry.EXTENSION_MODULES_ENV, raising=False)
    monkeypatch.setattr(registry, "_entry_points", lambda: ())
    yield
    registry._reset_extension_registry_for_tests()


def _document(tmp_path: Path) -> SimpleNamespace:
    file_path = tmp_path / "measurement.mat"
    file_path.touch()
    labels = np.array([1, 1, 0, 0], dtype=int)
    return SimpleNamespace(
        file_path=str(file_path),
        data_dir=str(tmp_path),
        label_export_dir=str(tmp_path / "labels"),
        metadata={"machine": "Test Machine"},
        signal_x=np.zeros(len(labels), dtype=float),
        signal_y=None,
        signal_z=None,
        fs=1000.0,
        rpm=6000.0,
        num_teeth=4,
        labels=labels,
        confidence=np.ones(len(labels), dtype=float),
        label_source_cache={},
    )


def _definition(*, enabled: bool = True) -> ExtensionDefinition:
    def resolve(document, *, cancel_callback=None):
        if cancel_callback is not None and cancel_callback():
            raise RuntimeError("Cancelled")
        labels = np.full(len(document.signal_x), 2, dtype=int)
        return LiveLabelSourceOutput(
            labels=labels,
            confidence=np.full(len(labels), 0.75, dtype=float),
            meta={"algorithm": "example_v1"},
        )

    return ExtensionDefinition(
        extension_id="example-private-method",
        display_name="Example Private Method",
        version="1.2.3",
        boolean_settings=(
            BooleanExtensionSetting(
                key="enabled",
                label="Enable validation source",
                default=False,
            ),
        ),
        live_label_sources=(
            LiveLabelSourceProvider(
                key="example_method_v1",
                display_name="Example Method",
                method_family="example",
                resolver=resolve,
                version="1.2.3",
                can_apply=False,
                editable_preview=False,
                is_enabled=lambda: enabled,
            ),
        ),
    )


def test_registered_extension_is_resolved_without_core_imports(tmp_path: Path) -> None:
    registry.register_extension(_definition())
    document = _document(tmp_path)

    descriptors = {
        descriptor.source_id: descriptor
        for descriptor in list_label_sources(document)
    }
    descriptor = descriptors["live:example_method_v1"]
    result = resolve_label_source(
        document,
        "live:example_method_v1",
        force_refresh=True,
    )

    assert descriptor.display_name == "Example Method"
    assert descriptor.version == "1.2.3"
    assert descriptor.can_apply is False
    assert descriptor.editable_preview is False
    assert result.labels.tolist() == [2, 2, 2, 2]
    assert result.confidence.tolist() == [0.75, 0.75, 0.75, 0.75]
    assert result.meta == {"algorithm": "example_v1"}


def test_disabled_extension_source_is_absent_but_setting_remains_visible(
    tmp_path: Path,
) -> None:
    registry.register_extension(_definition(enabled=False))
    document = _document(tmp_path)

    source_ids = {source.source_id for source in list_label_sources(document)}
    settings = registry.iter_boolean_extension_settings()

    assert "live:example_method_v1" not in source_ids
    assert [(extension.extension_id, setting.key) for extension, setting in settings] == [
        ("example-private-method", "enabled")
    ]
    with pytest.raises(KeyError):
        resolve_label_source(
            document,
            "live:example_method_v1",
            force_refresh=True,
        )


def test_extension_ids_and_provider_keys_must_be_unique() -> None:
    definition = _definition()
    registry.register_extension(definition)

    conflicting = ExtensionDefinition(
        extension_id="second-extension",
        display_name="Second Extension",
        version="1.0.0",
        live_label_sources=definition.live_label_sources,
    )
    with pytest.raises(ValueError, match="globally unique"):
        registry.register_extension(conflicting)
