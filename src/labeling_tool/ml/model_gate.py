# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Trust and version gate for pickled ML model bundles.

Pickle executes arbitrary code on load, and sklearn estimators silently
change behavior across versions. This module enforces two checks before a
model is used for inference:

* **Trust:** the file's SHA-256 must appear in the approved-model manifest
  (``ml/models/model_manifest.json``). Developer mode bypasses this with a
  logged warning so model development stays possible.
* **Compatibility:** models use the ordered prelabeling feature schema.
  scikit-learn ``major.minor`` and the NumPy major version
  must match. Python-version differences are reported but deliberately do not
  block loading; the serialized estimator/library formats are the stronger
  compatibility boundary.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import platform
from typing import Any

from labeling_tool.atomic_io import atomic_write_json
from labeling_tool.ml.feature_catalog import PRELABEL_FEATURE_NAMES
from labeling_tool.runtime_config import is_developer_mode

logger = logging.getLogger(__name__)

MODEL_MANIFEST_FILENAME = "model_manifest.json"


class ModelGateError(Exception):
    """Base class for refused model loads."""


class ModelTrustError(ModelGateError):
    """The model file is not in the approved-model manifest."""


class ModelCompatibilityError(ModelGateError):
    """The model uses an unsupported feature schema or library version."""


def _default_models_dir() -> str:
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")


def get_model_manifest_path(models_dir: str | None = None) -> str:
    return os.path.join(models_dir or _default_models_dir(), MODEL_MANIFEST_FILENAME)


def collect_runtime_versions() -> dict[str, str | None]:
    """Return the library versions that determine bundle compatibility."""

    import numpy

    try:
        import sklearn

        sklearn_version: str | None = str(sklearn.__version__)
    except Exception:
        sklearn_version = None
    return {
        "python": platform.python_version(),
        "numpy": str(numpy.__version__),
        "scikit_learn": sklearn_version,
    }


def compute_model_sha256(model_path: str, *, chunk_size: int = 8 * 1024 * 1024) -> str:
    hasher = hashlib.sha256()
    with open(model_path, "rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def load_model_manifest(models_dir: str | None = None) -> dict[str, str]:
    """Return the approved models as ``{filename: sha256}``."""

    manifest_path = get_model_manifest_path(models_dir)
    if not os.path.exists(manifest_path):
        return {}
    try:
        with open(manifest_path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError) as exc:
        logger.error("Model manifest is unreadable: %s (%s)", manifest_path, exc)
        return {}
    models = data.get("models") if isinstance(data, dict) else None
    if not isinstance(models, dict):
        return {}
    return {str(name): str(digest).lower() for name, digest in models.items()}


def add_model_to_manifest(model_path: str, models_dir: str | None = None) -> str:
    """Approve a model file by recording its SHA-256 in the manifest."""

    manifest_path = get_model_manifest_path(models_dir)
    models = load_model_manifest(models_dir)
    models[os.path.basename(model_path)] = compute_model_sha256(model_path)
    atomic_write_json(manifest_path, {"models": dict(sorted(models.items()))}, sort_keys=True)
    return manifest_path


def is_model_trusted(model_path: str, models_dir: str | None = None) -> bool:
    """Whether the file's hash appears in the approved-model manifest.

    Trust is hash-based, not name-based, so an approved model stays trusted
    when copied elsewhere and a tampered file is refused even at the
    approved path.
    """

    approved_hashes = set(load_model_manifest(models_dir).values())
    if not approved_hashes:
        return False
    try:
        return compute_model_sha256(model_path) in approved_hashes
    except OSError:
        return False


def verify_model_trusted(model_path: str, models_dir: str | None = None) -> None:
    """Refuse unapproved model files before they are unpickled.

    Raises :class:`ModelTrustError` unless the file is manifest-approved or
    developer mode is enabled (logged as a warning).
    """

    if is_model_trusted(model_path, models_dir):
        return
    if is_developer_mode():
        logger.warning(
            "Loading unapproved model in developer mode: %s", model_path
        )
        return
    raise ModelTrustError(
        f"Model file is not in the approved-model manifest: {model_path}\n"
        "Approve it with tools/maintenance/approve_model.py or enable "
        "developer mode for model development."
    )


def _major_minor(version: Any) -> str | None:
    text = str(version or "").strip()
    if not text:
        return None
    parts = text.split(".")
    if len(parts) < 2:
        return text
    return f"{parts[0]}.{parts[1]}"


def _major(version: Any) -> str | None:
    text = str(version or "").strip()
    return text.split(".")[0] if text else None


def get_bundle_compatibility_problems(bundle: dict) -> list[str]:
    """Return deterministic runtime-compatibility problems for ``bundle``.

    This check deliberately does not inspect developer mode. Callers such as
    the ML Workbench need to *display* incompatibility even while developer
    mode allows an expert to inspect the bundle.
    """

    stored = bundle.get("runtime_versions")
    current = collect_runtime_versions()

    problems: list[str] = []
    if not isinstance(stored, dict):
        problems.append(
            "The model bundle stores no runtime version information "
            "(trained before the version gate was introduced)."
        )
    else:
        stored_sklearn = _major_minor(stored.get("scikit_learn"))
        current_sklearn = _major_minor(current.get("scikit_learn"))
        if stored_sklearn and not current_sklearn:
            problems.append(
                f"scikit-learn mismatch: model trained with "
                f"{stored.get('scikit_learn')}, runtime has no scikit-learn."
            )
        elif stored_sklearn and current_sklearn and stored_sklearn != current_sklearn:
            problems.append(
                f"scikit-learn mismatch: model trained with "
                f"{stored.get('scikit_learn')}, runtime has "
                f"{current.get('scikit_learn')}."
            )
        stored_numpy = _major(stored.get("numpy"))
        current_numpy = _major(current.get("numpy"))
        if stored_numpy and current_numpy and stored_numpy != current_numpy:
            problems.append(
                f"NumPy major-version mismatch: model trained with "
                f"{stored.get('numpy')}, runtime has {current.get('numpy')}."
            )
    if not _has_supported_features(bundle):
        problems.append(
            "Feature schema mismatch: an ordered 11-feature prelabeling model is required."
        )
    return problems


def _has_supported_features(bundle: dict) -> bool:
    names = bundle.get("feature_names")
    return isinstance(names, (list, tuple)) and tuple(names) == PRELABEL_FEATURE_NAMES


def get_bundle_compatibility_warnings(bundle: dict) -> list[str]:
    """Return non-blocking version differences worth showing to the user."""

    stored = bundle.get("runtime_versions")
    if not isinstance(stored, dict):
        return []
    current = collect_runtime_versions()
    stored_python = _major_minor(stored.get("python"))
    current_python = _major_minor(current.get("python"))
    if (
        stored_python
        and current_python
        and stored_python != current_python
    ):
        message = (
            "Python version differs: model trained with "
            f"{stored.get('python')}, runtime uses {current.get('python')}. "
            "This is informational and does not block loading."
        )
        logger.warning(message)
        return [message]
    return []


def check_bundle_compatibility(
    bundle: dict,
    model_path: str,
    *,
    allow_developer_override: bool = True,
) -> None:
    """Check the ordered input schema and the training-time library versions.

    Developer mode permits library version differences for inspection. The
    feature schema must match in every mode. Approval and activation also
    require compatible library versions.
    """

    problems = get_bundle_compatibility_problems(bundle)

    if not problems:
        return
    message = (
        f"Model is not compatible with this runtime: {model_path}\n"
        + "\n".join(problems)
        + "\nRetrain the model in this environment or run a matching build."
    )
    if allow_developer_override and is_developer_mode() and _has_supported_features(bundle):
        logger.warning("Developer mode override for incompatible model: %s", message)
        return
    raise ModelCompatibilityError(message)


def remove_model_from_manifest(
    model_path: str,
    models_dir: str | None = None,
) -> str:
    """Revoke every manifest entry that approves ``model_path``'s hash.

    Trust is hash-based rather than path-based. Removing only the basename
    would therefore leave the same bytes approved if another manifest key
    referenced the digest.
    """

    manifest_path = get_model_manifest_path(models_dir)
    target_hash = compute_model_sha256(model_path)
    models = load_model_manifest(models_dir)
    remaining = {
        name: digest
        for name, digest in models.items()
        if str(digest).lower() != target_hash.lower()
    }
    atomic_write_json(
        manifest_path,
        {"models": dict(sorted(remaining.items()))},
        sort_keys=True,
    )
    return manifest_path
