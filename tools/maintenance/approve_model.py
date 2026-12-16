# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Approve ML model files for production use.

Records the SHA-256 of one or more model bundles in
``ml/models/model_manifest.json``. Only manifest-approved models are loaded
for inference, listed in the model picker, and bundled by the packaging
build; unapproved files require developer mode.

Usage:
    python3 -m tools.maintenance.approve_model \\
        path/to/model.pkl [more.pkl ...]
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

SOURCE_ROOT = Path(__file__).resolve().parents[2] / "src"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from labeling_tool.ml.model_gate import (  # noqa: E402
    add_model_to_manifest,
    compute_model_sha256,
    load_model_manifest,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="*", help="Model .pkl files to approve.")
    parser.add_argument(
        "--list",
        action="store_true",
        help="Show the current manifest instead of approving files.",
    )
    args = parser.parse_args(argv)

    if args.list or not args.models:
        manifest = load_model_manifest()
        if not manifest:
            print("No approved models in the manifest.")
        for name, digest in sorted(manifest.items()):
            print(f"{digest}  {name}")
        return 0

    for raw_path in args.models:
        model_path = os.path.abspath(os.path.expanduser(raw_path))
        if not os.path.isfile(model_path):
            print(f"ERROR: not a file: {model_path}", file=sys.stderr)
            return 2
        manifest_path = add_model_to_manifest(model_path)
        print(f"Approved {os.path.basename(model_path)} "
              f"({compute_model_sha256(model_path)[:12]}...) in {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
