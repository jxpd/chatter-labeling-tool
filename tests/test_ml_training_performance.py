# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Tests for the run-time saving in the training path.

A training run extracts every window once, and the analysis that follows it
rebuilds exactly the same windows from exactly the same label files. Handing the
training result to the analysis cache removes that second extraction, which is
the single largest avoidable cost of a run. What must not change is the data: a
cached run has to produce the arrays a rebuild would have produced.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from labeling_tool.ml import workbench_analysis  # noqa: E402
from labeling_tool.core.feature_quantization import (  # noqa: E402
    quantize_feature_values,
)
from labeling_tool.ml.feature_catalog import (  # noqa: E402
    PRELABEL_FEATURE_NAMES,
)
from labeling_tool.ml.labeling_ml import (  # noqa: E402
    MLConfig,
    _publish_analysis_dataset_cache,
    extract_feature_matrix,
)
from labeling_tool.ml.workbench_analysis import (  # noqa: E402
    analysis_dataset_cache_location,
    load_analysis_dataset_cache,
)


def _extraction_config() -> MLConfig:
    return MLConfig(
        axis="x",
        window_revs=1.0,
        min_window_samples=64,
        max_window_samples=256,
        step_ratio=0.5,
        target_step_duration_ms=None,
        selected_feature_names=list(PRELABEL_FEATURE_NAMES),
    )


def _signal(n: int = 4_000) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(11)
    t = np.arange(n) / 5_120.0
    base = np.sin(2.0 * np.pi * 150.0 * t) + 0.2 * rng.standard_normal(n)
    return base, base * 0.7 + 0.05 * rng.standard_normal(n), base * 0.4


def _label_file(directory: Path, name: str, payload: str = "{}") -> Path:
    path = directory / name
    path.write_text(payload, encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# The property the shared cache depends on
# ---------------------------------------------------------------------------


def test_feature_extraction_is_reproducible() -> None:
    """Two extractions of one signal must agree bit for bit.

    Reusing a training run's windows for the analysis is only sound because the
    extraction is deterministic. This guards that premise: the serial path is
    what the pipeline runs, and it must stay reproducible.
    """

    signal, signal_y, signal_z = _signal()
    kwargs = dict(
        signal=signal,
        fs=5_120.0,
        rpm=3_000.0,
        cfg=_extraction_config(),
        axis_signal_x=signal,
        axis_signal_y=signal_y,
        axis_signal_z=signal_z,
        num_teeth=3,
    )

    first_matrix, first_windows = extract_feature_matrix(**kwargs)
    second_matrix, second_windows = extract_feature_matrix(**kwargs)

    assert first_matrix.shape[0] > 1
    assert first_windows == second_windows
    assert np.array_equal(first_matrix, second_matrix)


# ---------------------------------------------------------------------------
# Cache address and payload
# ---------------------------------------------------------------------------


def test_cache_address_matches_the_rebuild_address(tmp_path: Path) -> None:
    """Training must write to the address the analysis will read from."""

    labels_dir = tmp_path / "labels"
    labels_dir.mkdir()
    _label_file(labels_dir, "a.json")
    cfg = _extraction_config()

    published_path, published_metadata = analysis_dataset_cache_location(
        labels_dir=str(labels_dir),
        data_dir=str(tmp_path),
        cfg=cfg,
        feature_names=list(PRELABEL_FEATURE_NAMES),
        trained_label_ids=[0, 1, 3],
        limit_files=None,
        sample_rate_resolutions=(),
    )
    rebuild_metadata = workbench_analysis._analysis_cache_metadata(
        str(labels_dir),
        str(tmp_path),
        cfg,
        list(PRELABEL_FEATURE_NAMES),
        [0, 1, 3],
        None,
        (),
    )

    assert published_metadata == rebuild_metadata
    assert published_path == workbench_analysis._analysis_cache_path(
        rebuild_metadata
    )


def test_a_changed_label_file_changes_the_cache_address(tmp_path: Path) -> None:
    """Editing a label must not let a run reuse the previous windows."""

    labels_dir = tmp_path / "labels"
    labels_dir.mkdir()
    label_path = _label_file(labels_dir, "a.json", '{"v": 1}')
    location = lambda: analysis_dataset_cache_location(  # noqa: E731
        labels_dir=str(labels_dir),
        data_dir=str(tmp_path),
        cfg=_extraction_config(),
        feature_names=list(PRELABEL_FEATURE_NAMES),
        trained_label_ids=[0, 1],
        limit_files=None,
        sample_rate_resolutions=(),
    )[0]

    before = location()
    label_path.write_text('{"v": 2}', encoding="utf-8")

    assert location() != before


def test_published_cache_is_read_back_unchanged(tmp_path: Path) -> None:
    labels_dir = tmp_path / "labels"
    labels_dir.mkdir()
    _label_file(labels_dir, "a.json")
    cfg = _extraction_config()
    rng = np.random.default_rng(5)
    X = rng.standard_normal((40, len(PRELABEL_FEATURE_NAMES)))
    y = rng.integers(0, 3, size=40)
    groups = np.array([f"/data/m{index % 4}.mat" for index in range(40)])
    label_sources = np.zeros(40, dtype=np.int16)
    review_statuses = np.zeros(40, dtype=np.int8)

    monkey_path, _metadata = analysis_dataset_cache_location(
        labels_dir=str(labels_dir),
        data_dir=str(tmp_path),
        cfg=cfg,
        feature_names=list(PRELABEL_FEATURE_NAMES),
        trained_label_ids=[0, 1, 2],
        limit_files=None,
        sample_rate_resolutions=(),
    )
    _publish_analysis_dataset_cache(
        labels_dir=str(labels_dir),
        data_dir=str(tmp_path),
        cfg=cfg,
        feature_names=list(PRELABEL_FEATURE_NAMES),
        trained_label_ids=[0, 1, 2],
        limit_files=None,
        sample_rate_resolutions=(),
        X=X,
        y=y,
        groups=groups,
        label_sources=label_sources,
        review_statuses=review_statuses,
    )

    try:
        cached = load_analysis_dataset_cache(monkey_path)
        assert cached is not None
        cached_X, cached_y, cached_groups, cached_sources, cached_reviews, summary = (
            cached
        )
        assert np.array_equal(cached_X, X)
        assert np.array_equal(cached_y, y)
        assert np.array_equal(cached_groups, groups)
        assert np.array_equal(cached_sources, label_sources)
        assert np.array_equal(cached_reviews, review_statuses)
        assert summary["source"] == "training_run"
        assert summary["windows"] == 40
    finally:
        Path(monkey_path).unlink(missing_ok=True)


def test_an_existing_cache_is_never_overwritten(tmp_path: Path) -> None:
    """A rebuild that already ran stays authoritative for its address."""

    labels_dir = tmp_path / "labels"
    labels_dir.mkdir()
    _label_file(labels_dir, "a.json")
    cfg = _extraction_config()
    publish = lambda values: _publish_analysis_dataset_cache(  # noqa: E731
        labels_dir=str(labels_dir),
        data_dir=str(tmp_path),
        cfg=cfg,
        feature_names=list(PRELABEL_FEATURE_NAMES),
        trained_label_ids=[0, 1],
        limit_files=None,
        sample_rate_resolutions=(),
        X=values,
        y=np.zeros(values.shape[0], dtype=int),
        groups=np.array(["/data/a.mat"] * values.shape[0]),
        label_sources=np.zeros(values.shape[0], dtype=np.int16),
        review_statuses=np.zeros(values.shape[0], dtype=np.int8),
    )
    cache_path, _metadata = analysis_dataset_cache_location(
        labels_dir=str(labels_dir),
        data_dir=str(tmp_path),
        cfg=cfg,
        feature_names=list(PRELABEL_FEATURE_NAMES),
        trained_label_ids=[0, 1],
        limit_files=None,
        sample_rate_resolutions=(),
    )

    first = np.ones((6, len(PRELABEL_FEATURE_NAMES)))
    publish(first)
    try:
        publish(np.zeros((6, len(PRELABEL_FEATURE_NAMES))))
        cached = load_analysis_dataset_cache(cache_path)
        assert cached is not None
        assert np.array_equal(cached[0], first)
    finally:
        Path(cache_path).unlink(missing_ok=True)


def test_a_failure_never_breaks_a_finished_run(tmp_path: Path, capsys) -> None:
    """The model is already saved when the cache is written."""

    _publish_analysis_dataset_cache(
        labels_dir=str(tmp_path / "does-not-exist"),
        data_dir=str(tmp_path),
        cfg=_extraction_config(),
        feature_names=list(PRELABEL_FEATURE_NAMES),
        trained_label_ids=[0],
        limit_files=None,
        sample_rate_resolutions=(),
        X=np.zeros((2, 5)),
        y=np.zeros(2, dtype=int),
        groups=np.array(["/data/a.mat"] * 2),
        label_sources=np.zeros(2, dtype=np.int16),
        review_statuses=np.zeros(2, dtype=np.int8),
    )

    assert "cache not written" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# Reproducibility of the extraction itself
# ---------------------------------------------------------------------------


def test_feature_values_are_snapped_to_reproducible_digits() -> None:
    """The FFT backend's last bit follows buffer alignment, so it is dropped."""

    noisy = np.array([[1.0 + 1e-16, 2.5e-7 * (1.0 - 2e-16), 0.0, -3.25]])
    clean = np.array([[1.0, 2.5e-7, 0.0, -3.25]])

    assert np.array_equal(
        quantize_feature_values(noisy),
        quantize_feature_values(clean),
    )
    # Nothing that carries meaning is touched: twelve significant digits are
    # four orders of magnitude above the noise and far beyond sensor precision.
    assert quantize_feature_values(np.array([1.234567890123456])) == pytest.approx(
        1.23456789012, rel=1e-15
    )
    assert np.array_equal(
        quantize_feature_values(np.array([0.0, np.inf, np.nan]))[:2],
        np.array([0.0, np.inf]),
    )


def test_the_training_loop_uses_quantized_features() -> None:
    """Training extracts window by window, the analysis rebuild does not.

    Both must agree, otherwise the cache a run publishes would not match what a
    later rebuild produces. Quantizing inside ``extract_features`` is what keeps
    the two paths on the same values.
    """

    from labeling_tool.ml.feature_extraction import extract_features

    rng = np.random.default_rng(4)
    segment = rng.standard_normal(128)
    values = extract_features(
        segment,
        5_120.0,
        3_000.0,
    )

    assert np.array_equal(values, quantize_feature_values(values))


# ---------------------------------------------------------------------------
# Vectorized permutation entropy
# ---------------------------------------------------------------------------


def _permutation_entropy_reference(
    signal: np.ndarray,
    order: int = 3,
    delay: int = 1,
    max_len: int = 2048,
) -> float:
    """The per-position loop the vectorized implementation replaced."""

    import math

    from labeling_tool.core.metrics.entropy_metrics import _safe_float

    x = np.asarray(signal, dtype=float)
    if len(x) > max_len:
        x = x[:max_len]
    n = len(x) - (order - 1) * delay
    if n <= 8:
        return 0.0
    counts: dict[tuple, int] = {}
    for i in range(n):
        key = tuple(
            np.argsort(x[i : i + order * delay : delay], kind="mergesort").tolist()
        )
        counts[key] = counts.get(key, 0) + 1
    p = np.array(list(counts.values()), dtype=float)
    p /= np.sum(p) + 1e-12
    pe = -np.sum(p * np.log2(p + 1e-12))
    return _safe_float(pe / math.log2(math.factorial(order)), default=0.0)


@pytest.mark.parametrize("order,delay", [(3, 1), (2, 1), (4, 1), (3, 2), (5, 3)])
def test_permutation_entropy_matches_the_loop_bit_for_bit(order, delay) -> None:
    """Sorting all embedding vectors at once must not move a single bit.

    The previous implementation summed the pattern counts in dictionary
    insertion order. Floating-point addition is not associative, so the
    vectorized version restores that order instead of the sorted one.
    """

    from labeling_tool.core.metrics.entropy_metrics import permutation_entropy

    rng = np.random.default_rng(2)
    cases = [rng.standard_normal(512) for _ in range(40)]
    cases += [
        np.zeros(512),
        np.arange(512.0),
        np.repeat([1.0, 2.0], 256),
        rng.standard_normal(3_000),
    ]

    for case in cases:
        assert permutation_entropy(case, order=order, delay=delay) == (
            _permutation_entropy_reference(case, order=order, delay=delay)
        )


def test_permutation_entropy_keeps_its_degenerate_answers() -> None:
    from labeling_tool.core.metrics.entropy_metrics import permutation_entropy

    assert permutation_entropy(np.ones(4)) == 0.0
    assert permutation_entropy(np.arange(9.0)) == 0.0
    assert permutation_entropy(np.array([])) == 0.0
