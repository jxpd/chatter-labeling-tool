# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Module entry point for ``python -m labeling_tool``."""

from labeling_tool.app import main


if __name__ == "__main__":
    raise SystemExit(main())
