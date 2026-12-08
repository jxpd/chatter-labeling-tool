# Annotation JSON

The tool saves annotations per measurement. A Label Bundle exchanges one
labeler's annotations across several measurements. Both formats associate the
labels with a SHA-256 checksum of the original measurement file.

## Tracks and intervals

- `process_segments` describe what the machine is doing. Common codes are
  `spindle_off`, `outside_material`, `material_entry`, `material_exit`,
  `unknown_cutting`, `steady_engagement`, and `varying_engagement`.
- `stability_segments` describe cut stability using `stable`, `chatter`, and
  `stability_transition`. Samples outside cutting have no stability label
  (`not_applicable`).

`start_sample` is inclusive and `end_sample` is exclusive on the zero-based
sample axis. `start_time_s` and `end_time_s` are relative to sample zero.

For human annotations, `source` records the origin and `review_status`
records whether the label has been reviewed. `labeler_confidence`, when set,
is `low`, `medium`, or `high`. Saving a proposal leaves its review status
unchanged. A user can explicitly confirm it or correct its label.

## Measurement annotations

The project label workspace stores one
`measurement_annotation_<sha256>.json` per source file. Each file can hold
multiple label sets, identified by `labeler_id`. Current exports use
`schema_version: "2026-07-12"` and `label_model: "process_stability"`.

| Field | Content |
| --- | --- |
| `project_key` | Project key from the measurement folder hierarchy. |
| `measurement` | File identity, relative path, checksum, sample count, `sample_rate_hz.nominal`, and available measurement metadata. |
| `label_sets` | Labeler ID, timestamps, status, comment, file tags, and the two tracks. |
| `classification_sets` | Optional model predictions with their own `classification_confidence`. |
| `exported_at_utc` | Export timestamp. |

`measurement.time_origin_utc` is the origin of the UTC segment times.
If `time_origin_utc_is_synthetic` is true, the origin is a placeholder rather
than a recorded measurement time. Use the sample bounds to align segments
with the original signal.

The `irrelevant` and `unusable` file tags allow incomplete annotations.
Omitted process intervals load as `unknown` and omitted stability intervals
load as `not_applicable`.

## Label Bundle

Use **Export Selected Labels** and **Import Label Bundle** on **Files**.
The exchange format uses `format: "label_bundle"` and `schema_version: 1`.
The top-level `labeler_id` applies to every entry. `measurements` maps source
SHA-256 checksums to entries containing `filename` and `label_set`. A label
set includes its process and stability segments, comment, and file tags.

Use the same measurement bytes on export and import. The checksum lets the
tool match files across different folder structures.
