# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Save behavior for measurements screened out with file-level tags."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from labeling_tool.io import label_io
from labeling_tool.io.annotation_json import (
    load_label_tracks_from_annotation_json,
)
from labeling_tool.label_schema import (
    ENGAGEMENT_OUTSIDE_MATERIAL,
    ENGAGEMENT_UNKNOWN,
    STABILITY_NA,
    compose_legacy_labels_from_tracks,
    empty_label_tracks,
)
from labeling_tool.ui import document_loader
from labeling_tool.ui.document_loader import (
    MeasurementDocument,
    allows_incomplete_label_save,
    save_measurement_document,
    validate_measurement_document_for_save,
)


def _force_test_labeler(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep annotation filenames independent of the user's runtime settings."""

    real_save = label_io.save_label_tracks_for_measurement

    def _save_as_test_labeler(*args, **kwargs):
        kwargs["labeler_id"] = "screening-test"
        return real_save(*args, **kwargs)

    monkeypatch.setattr(
        document_loader,
        "save_label_tracks_for_measurement",
        _save_as_test_labeler,
    )


def _screening_document(
    tmp_path: Path,
    *,
    file_tags: list[str],
    comment: str = "",
) -> MeasurementDocument:
    data_root = tmp_path / "measurement_data"
    measurement_path = data_root / "screening-project" / "Test Machine" / "measurement.mat"
    measurement_path.parent.mkdir(parents=True)
    measurement_path.write_bytes(b"synthetic measurement bytes")

    n_samples = 8
    tracks = empty_label_tracks(n_samples)
    legacy_labels, legacy_confidence = compose_legacy_labels_from_tracks(tracks)
    return MeasurementDocument(
        file_path=str(measurement_path),
        data_dir=str(data_root),
        signal_x=np.zeros(n_samples, dtype=float),
        signal_y=None,
        signal_z=None,
        fs=1000.0,
        rpm=6000.0,
        num_teeth=4,
        metadata={
            "machine": "Test Machine",
            "sample_rate_source": "test",
            "rpm_source": "test",
        },
        batch_plan={"batch_ranges": [], "source": "test"},
        tooth_frequency_profile={},
        labels=legacy_labels,
        confidence=legacy_confidence,
        engagement_labels=tracks.engagement,
        engagement_confidence=tracks.engagement_confidence,
        engagement_source=tracks.engagement_source,
        engagement_review_status=tracks.engagement_review_status,
        engagement_human_confidence=tracks.engagement_human_confidence,
        stability_labels=tracks.stability,
        stability_confidence=tracks.stability_confidence,
        stability_source=tracks.stability_source,
        stability_review_status=tracks.stability_review_status,
        stability_human_confidence=tracks.stability_human_confidence,
        label_comment=comment,
        file_tags=file_tags,
    )


@pytest.mark.parametrize("screening_tag", ["irrelevant", "unusable"])
def test_screening_tag_allows_incomplete_label_validation(
    tmp_path: Path,
    screening_tag: str,
) -> None:
    document = _screening_document(tmp_path, file_tags=[screening_tag])

    assert allows_incomplete_label_save(document) is True
    validate_measurement_document_for_save(document)


def test_regular_file_still_requires_complete_labels(tmp_path: Path) -> None:
    document = _screening_document(tmp_path, file_tags=["relevant", "usable"])

    assert allows_incomplete_label_save(document) is False
    with pytest.raises(ValueError, match="process track is not fully labeled"):
        validate_measurement_document_for_save(document)


def test_screened_out_save_persists_tags_comment_and_sparse_segments(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document = _screening_document(
        tmp_path,
        file_tags=["irrelevant", "usable"],
        comment="Wrong experiment; retain only for traceability.",
    )
    document.engagement_labels[:2] = ENGAGEMENT_OUTSIDE_MATERIAL

    _force_test_labeler(monkeypatch)

    output_dir = tmp_path / "annotations"
    save_measurement_document(document, output_dir=str(output_dir))

    saved_path = Path(document.label_json_path or "")
    with saved_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    label_set = payload["label_sets"][0]
    assert label_set["status"] == "screened_out"
    assert label_set["file_tags"] == ["irrelevant", "usable"]
    assert label_set["comment"] == "Wrong experiment; retain only for traceability."
    assert [
        (segment["start_sample"], segment["end_sample"], segment["label_code"])
        for segment in label_set["process_segments"]
    ] == [(0, 2, "outside_material")]
    assert label_set["stability_segments"] == []

    loaded = load_label_tracks_from_annotation_json(
        str(saved_path),
        len(document.signal_x),
        document.fs,
        labeler_id="screening-test",
    )
    assert loaded.engagement.tolist() == [
        ENGAGEMENT_OUTSIDE_MATERIAL,
        ENGAGEMENT_OUTSIDE_MATERIAL,
        ENGAGEMENT_UNKNOWN,
        ENGAGEMENT_UNKNOWN,
        ENGAGEMENT_UNKNOWN,
        ENGAGEMENT_UNKNOWN,
        ENGAGEMENT_UNKNOWN,
        ENGAGEMENT_UNKNOWN,
    ]
    assert loaded.stability.tolist() == [STABILITY_NA] * len(document.signal_x)
    assert document.metadata["label_status"] == "screened_out"
    assert document.dirty is False


def test_entirely_unlabeled_screened_out_file_writes_no_segments(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document = _screening_document(tmp_path, file_tags=["unusable"])

    _force_test_labeler(monkeypatch)

    save_measurement_document(document, output_dir=str(tmp_path / "annotations"))

    with Path(document.label_json_path or "").open("r", encoding="utf-8") as handle:
        label_set = json.load(handle)["label_sets"][0]

    assert label_set["process_segments"] == []
    assert label_set["stability_segments"] == []
