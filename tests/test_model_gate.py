# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Trust- and version-gate tests for pickled model bundles."""

from __future__ import annotations

import pickle
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from labeling_tool.ml import model_gate
from labeling_tool.ml.feature_catalog import PRELABEL_FEATURE_NAMES
from labeling_tool.ml.model_gate import (
    ModelCompatibilityError,
    ModelTrustError,
    add_model_to_manifest,
    check_bundle_compatibility,
    collect_runtime_versions,
    get_bundle_compatibility_warnings,
    is_model_trusted,
    load_model_manifest,
    remove_model_from_manifest,
    verify_model_trusted,
)


@pytest.fixture(autouse=True)
def _no_developer_mode(monkeypatch):
    monkeypatch.setattr(model_gate, "is_developer_mode", lambda: False)


def _write_bundle(path: Path, bundle: dict) -> str:
    path.write_bytes(pickle.dumps(bundle))
    return str(path)


def test_collect_runtime_versions_reports_required_keys() -> None:
    versions = collect_runtime_versions()
    assert versions["python"]
    assert versions["numpy"]
    assert "scikit_learn" in versions


def test_unapproved_model_is_refused(tmp_path: Path) -> None:
    model_path = _write_bundle(tmp_path / "model.pkl", {"model": "x"})

    assert not is_model_trusted(model_path, str(tmp_path))
    with pytest.raises(ModelTrustError, match="approved-model manifest"):
        verify_model_trusted(model_path, str(tmp_path))


def test_approved_model_passes_trust_check(tmp_path: Path) -> None:
    model_path = _write_bundle(tmp_path / "model.pkl", {"model": "x"})
    add_model_to_manifest(model_path, str(tmp_path))

    assert is_model_trusted(model_path, str(tmp_path))
    verify_model_trusted(model_path, str(tmp_path))


def test_tampered_model_loses_trust(tmp_path: Path) -> None:
    model_path = _write_bundle(tmp_path / "model.pkl", {"model": "x"})
    add_model_to_manifest(model_path, str(tmp_path))
    Path(model_path).write_bytes(pickle.dumps({"model": "tampered"}))

    assert not is_model_trusted(model_path, str(tmp_path))
    with pytest.raises(ModelTrustError):
        verify_model_trusted(model_path, str(tmp_path))


def test_trust_is_hash_based_not_path_based(tmp_path: Path) -> None:
    model_path = _write_bundle(tmp_path / "model.pkl", {"model": "x"})
    add_model_to_manifest(model_path, str(tmp_path))
    copied = tmp_path / "copied-elsewhere.pkl"
    copied.write_bytes(Path(model_path).read_bytes())

    assert is_model_trusted(str(copied), str(tmp_path))


def test_developer_mode_bypasses_trust(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(model_gate, "is_developer_mode", lambda: True)
    model_path = _write_bundle(tmp_path / "model.pkl", {"model": "x"})

    verify_model_trusted(model_path, str(tmp_path))


def test_matching_versions_pass_compatibility_check(tmp_path: Path) -> None:
    bundle = {"feature_names": list(PRELABEL_FEATURE_NAMES), "runtime_versions": collect_runtime_versions()}
    check_bundle_compatibility(bundle, "model.pkl")


def test_missing_version_info_is_rejected() -> None:
    with pytest.raises(ModelCompatibilityError, match="no runtime version"):
        check_bundle_compatibility({"feature_names": list(PRELABEL_FEATURE_NAMES)}, "model.pkl")


def test_sklearn_minor_mismatch_is_rejected() -> None:
    versions = dict(collect_runtime_versions())
    versions["scikit_learn"] = "0.1.0"
    with pytest.raises(ModelCompatibilityError, match="scikit-learn mismatch"):
        check_bundle_compatibility({"feature_names": list(PRELABEL_FEATURE_NAMES), "runtime_versions": versions}, "model.pkl")


def test_numpy_major_mismatch_is_rejected() -> None:
    versions = dict(collect_runtime_versions())
    versions["numpy"] = "99.0.0"
    with pytest.raises(ModelCompatibilityError, match="NumPy major-version"):
        check_bundle_compatibility({"feature_names": list(PRELABEL_FEATURE_NAMES), "runtime_versions": versions}, "model.pkl")


def test_python_version_mismatch_is_non_blocking_and_reported() -> None:
    versions = dict(collect_runtime_versions())
    versions["python"] = "1.2.3"
    bundle = {"feature_names": list(PRELABEL_FEATURE_NAMES), "runtime_versions": versions}

    check_bundle_compatibility(
        bundle,
        "model.pkl",
        allow_developer_override=False,
    )

    warnings = get_bundle_compatibility_warnings(bundle)
    assert len(warnings) == 1
    assert "does not block loading" in warnings[0]


def test_developer_mode_downgrades_version_mismatch(monkeypatch) -> None:
    monkeypatch.setattr(model_gate, "is_developer_mode", lambda: True)
    check_bundle_compatibility({"feature_names": list(PRELABEL_FEATURE_NAMES)}, "model.pkl")


def test_manifest_roundtrip(tmp_path: Path) -> None:
    first = _write_bundle(tmp_path / "a.pkl", {"model": "a"})
    second = _write_bundle(tmp_path / "b.pkl", {"model": "b"})
    add_model_to_manifest(first, str(tmp_path))
    add_model_to_manifest(second, str(tmp_path))

    manifest = load_model_manifest(str(tmp_path))
    assert set(manifest) == {"a.pkl", "b.pkl"}
    assert all(len(digest) == 64 for digest in manifest.values())


def test_revocation_removes_every_entry_with_the_same_hash(tmp_path: Path) -> None:
    model_path = _write_bundle(tmp_path / "a.pkl", {"model": "a"})
    copied_path = tmp_path / "copy.pkl"
    copied_path.write_bytes(Path(model_path).read_bytes())
    add_model_to_manifest(model_path, str(tmp_path))
    add_model_to_manifest(str(copied_path), str(tmp_path))

    remove_model_from_manifest(model_path, str(tmp_path))

    assert load_model_manifest(str(tmp_path)) == {}


def test_strict_compatibility_disallows_developer_override(
    monkeypatch,
) -> None:
    monkeypatch.setattr(model_gate, "is_developer_mode", lambda: True)

    with pytest.raises(ModelCompatibilityError):
        check_bundle_compatibility(
            {"model": "x"},
            "model.pkl",
            allow_developer_override=False,
        )


def test_load_model_enforces_gate_end_to_end(tmp_path: Path, monkeypatch) -> None:
    from labeling_tool.ml import labeling_ml

    monkeypatch.setattr(model_gate, "_default_models_dir", lambda: str(tmp_path))

    bundle = {"model": "x", "feature_names": list(PRELABEL_FEATURE_NAMES), "runtime_versions": collect_runtime_versions()}
    model_path = _write_bundle(tmp_path / "model.pkl", bundle)

    with pytest.raises(ModelTrustError):
        labeling_ml.load_model(model_path)

    add_model_to_manifest(model_path, str(tmp_path))
    loaded = labeling_ml.load_model(model_path)
    assert loaded["model"] == "x"

    stale = {"model": "y", "feature_names": list(PRELABEL_FEATURE_NAMES), "runtime_versions": {**collect_runtime_versions(), "scikit_learn": "0.1.0"}}
    stale_path = _write_bundle(tmp_path / "stale.pkl", stale)
    add_model_to_manifest(stale_path, str(tmp_path))
    with pytest.raises(ModelCompatibilityError):
        labeling_ml.load_model(stale_path)


@pytest.mark.parametrize("names", [["rms", "zcr"], list(reversed(PRELABEL_FEATURE_NAMES))])
def test_developer_mode_still_rejects_an_unsupported_feature_schema(monkeypatch, names) -> None:
    monkeypatch.setattr(model_gate, "is_developer_mode", lambda: True)
    bundle = {"feature_names": names, "runtime_versions": collect_runtime_versions()}

    with pytest.raises(ModelCompatibilityError, match="Feature schema mismatch"):
        check_bundle_compatibility(bundle, "model.pkl")
