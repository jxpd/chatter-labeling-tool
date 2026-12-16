# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Build a fixed test split for comparing runs on different label sets.

The split uses measurements that pass the selected file-tag policy for every
labeler. All measurements in an operating-condition group stay together to
avoid leakage between training and test data.

Run with ``uv run --locked python tools/maintenance/build_shared_test_split.py``
from the project directory.
"""

import collections
import glob
import json
import os
import sys
from datetime import datetime, timezone

if __package__ in (None, ""):
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    PROJECT_DIR = os.path.dirname(os.path.dirname(SCRIPT_DIR))
    SOURCE_ROOT = os.path.join(PROJECT_DIR, "src")
    if SOURCE_ROOT not in sys.path:
        sys.path.insert(0, SOURCE_ROOT)

from labeling_tool.ml.labeling_ml import (  # noqa: E402
    _operating_condition_group,
    normalize_test_split_key,
)
from labeling_tool.ml.training_selection import (  # noqa: E402
    FILE_ELIGIBILITY_ALL,
    FILE_ELIGIBILITY_RELEVANT,
    FILE_ELIGIBILITY_RELEVANT_AND_USABLE,
    FILE_ELIGIBILITY_USABLE,
    file_tags_match_eligibility,
)
from labeling_tool.services.ml_workbench_service import (  # noqa: E402
    FIXED_TEST_SPLIT_VERSION,
)

ANNOTATION_GLOB = "measurement_annotation_*.json"


def ask_text(question, default):
    answer = input(f"{question}\n  [{default}]: ").strip()
    return answer or default


def ask_yes_no(question, default=True):
    suffix = "[Y/n]" if default else "[y/N]"
    while True:
        answer = input(f"{question} {suffix}: ").strip().lower()
        if not answer:
            return default
        if answer in ("y", "yes"):
            return True
        if answer in ("n", "no"):
            return False


def ask_choices(question, options, default_all=True):
    """Let the user pick a subset of ``options`` by number."""

    print(f"\n{question}")
    for index, (value, hint) in enumerate(options, start=1):
        print(f"  {index}) {value}  -  {hint}")
    default_text = "all" if default_all else "none"
    raw = input(f"  Enter comma-separated numbers [{default_text}]: ").strip()
    if not raw:
        return [value for value, _ in options] if default_all else []
    chosen = []
    for token in raw.replace(" ", "").split(","):
        if not token.isdigit():
            continue
        index = int(token)
        if 1 <= index <= len(options):
            chosen.append(options[index - 1][0])
    return list(dict.fromkeys(chosen))


def _nominal(container):
    if isinstance(container, dict):
        return container.get("nominal")
    return container


def read_annotations(directory, file_eligibility):
    """Return per-labeler measurement sets plus each measurement's family.

    A label set only counts for its labeler when its own file tags satisfy
    ``file_eligibility``. The training run applies the same policy, so a
    measurement that fails it would never reach that run and must not be pinned.
    """

    labeler_measurements = collections.defaultdict(set)
    family_of = {}
    machine_of = {}
    for path in sorted(glob.glob(os.path.join(directory, ANNOTATION_GLOB))):
        try:
            with open(path, "r", encoding="utf-8") as handle:
                document = json.load(handle)
        except (OSError, ValueError):
            continue
        measurement = document.get("measurement")
        if not isinstance(measurement, dict):
            continue
        key = normalize_test_split_key(
            measurement.get("relative_source_path") or ""
        )
        if not key:
            continue
        machine = str(measurement.get("machine_name") or "")
        family_of[key] = _operating_condition_group(
            machine=machine,
            nominal_rpm=_nominal(measurement.get("spindle_rpm")),
            effective_rpm=None,
            axial_depth_mm=_nominal(measurement.get("cut_depth_mm")),
        )
        machine_of[key] = machine
        for label_set in document.get("label_sets") or []:
            if not isinstance(label_set, dict):
                continue
            labeler = str(label_set.get("labeler_id") or "").strip().lower()
            if not labeler:
                continue
            if not file_tags_match_eligibility(
                label_set.get("file_tags"),
                file_eligibility,
            ):
                continue
            labeler_measurements[labeler].add(key)
    return labeler_measurements, family_of, machine_of


def closed_families(shared, union, family_of):
    """Return the families whose annotated members are all shared."""

    members = collections.defaultdict(set)
    for key in union:
        members[family_of[key]].add(key)
    families = sorted(
        family
        for family in {family_of[key] for key in shared}
        if members[family] <= shared
    )
    return families, {key for family in families for key in members[family]}


def main():
    print("=" * 78)
    print("Shared test split")
    print("=" * 78)

    annotations_dir = ask_text(
        "Directory containing the exported annotations",
        os.getcwd(),
    )
    if not os.path.isdir(annotations_dir):
        print(f"Error: directory does not exist: {annotations_dir}")
        return 1

    eligibility_options = [
        (FILE_ELIGIBILITY_RELEVANT_AND_USABLE, "default on the ML page"),
        (FILE_ELIGIBILITY_RELEVANT, "require the 'relevant' tag"),
        (FILE_ELIGIBILITY_USABLE, "require the 'usable' tag"),
        (FILE_ELIGIBILITY_ALL, "allow all tags"),
    ]
    chosen_eligibility = ask_choices(
        "Which file eligibility policy will the runs use?",
        eligibility_options,
        default_all=False,
    )
    file_eligibility = (
        chosen_eligibility[0]
        if chosen_eligibility
        else FILE_ELIGIBILITY_RELEVANT_AND_USABLE
    )
    print(f"  -> {file_eligibility}")

    labeler_measurements, family_of, machine_of = read_annotations(
        annotations_dir,
        file_eligibility,
    )
    if not labeler_measurements:
        print("Error: no annotations with a labeler ID were found.")
        return 1

    labeler_options = [
        (
            labeler,
            f"{len(measurements)} measurements",
        )
        for labeler, measurements in sorted(
            labeler_measurements.items(),
            key=lambda item: -len(item[1]),
        )
    ]
    labelers = ask_choices(
        "Which labelers should be compared?",
        labeler_options,
    )
    if len(labelers) < 2:
        print("Error: select at least two labelers.")
        return 1

    shared_all = set.intersection(
        *[labeler_measurements[labeler] for labeler in labelers]
    )
    union_all = set.union(
        *[labeler_measurements[labeler] for labeler in labelers]
    )
    machine_options = [
        (
            machine,
            f"{sum(1 for k in shared_all if machine_of[k] == machine)} "
            "shared measurements",
        )
        for machine in sorted({machine_of[key] for key in union_all})
    ]
    machines = ask_choices(
        "Which machines should be included in the test split?",
        machine_options,
    )
    if not machines:
        print("Error: select at least one machine.")
        return 1

    machine_set = set(machines)
    shared = {key for key in shared_all if machine_of[key] in machine_set}
    union = {key for key in union_all if machine_of[key] in machine_set}
    families, measurements = closed_families(shared, union, family_of)

    print("\n" + "-" * 78)
    print("Preview")
    print("-" * 78)
    print(f"  Labelers:                 {', '.join(labelers)}")
    print(f"  File eligibility:        {file_eligibility}")
    print(f"  Labeled by everyone:      {len(shared)} measurements")
    print(f"  Complete condition groups: {len(families)}")
    print(f"  Selected for testing:     {len(measurements)} measurements")
    per_machine = collections.Counter(machine_of[key] for key in measurements)
    for machine in sorted(per_machine):
        pool = sum(1 for key in union if machine_of[key] == machine)
        share = 100.0 * per_machine[machine] / max(pool, 1)
        print(
            f"    {machine:<22}{per_machine[machine]:>4} of {pool:>4} "
            f"({share:.0f} % of available measurements)"
        )
    dropped = len(shared) - len(measurements & shared)
    if dropped > 0:
        print(
            f"\n  Excluded {dropped} shared measurements from incomplete "
            "operating-condition groups."
        )

    if not measurements:
        print("\nNo shared test split is possible.")
        return 1
    if len(measurements) < 10:
        print(
            f"\n  Warning: the test split contains only {len(measurements)} "
            "measurements. Interpret the metrics with care."
        )

    if not ask_yes_no("\nWrite the split file?", default=True):
        print("Canceled.")
        return 0

    suggested = "test_split_" + "_".join(sorted(labelers)) + ".json"
    output_path = ask_text(
        "Output file",
        os.path.abspath(suggested),
    )
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    if os.path.exists(output_path) and not ask_yes_no(
        f"{output_path} already exists. Overwrite it?",
        default=False,
    ):
        print("Canceled.")
        return 0

    payload = {
        "version": FIXED_TEST_SPLIT_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_annotations_dir": os.path.abspath(annotations_dir),
        "file_eligibility": file_eligibility,
        "labelers": sorted(labelers),
        "machines": sorted(machines),
        "operating_condition_families": families,
        "measurements": sorted(measurements),
    }
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
        handle.write("\n")

    print(f"\nWrote {output_path}")
    print("\nSelect this file under 'Shared test split' on the ML page for each run.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
