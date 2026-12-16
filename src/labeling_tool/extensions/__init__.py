# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Public extension contracts and discovery for optional private components."""

from labeling_tool.extensions.api import (
    BooleanExtensionSetting,
    ExtensionDefinition,
    LiveLabelSourceOutput,
    LiveLabelSourceProvider,
)
from labeling_tool.extensions.registry import (
    get_extension,
    iter_boolean_extension_settings,
    iter_extensions,
    iter_live_label_source_providers,
    register_extension,
)

__all__ = [
    "BooleanExtensionSetting",
    "ExtensionDefinition",
    "LiveLabelSourceOutput",
    "LiveLabelSourceProvider",
    "get_extension",
    "iter_boolean_extension_settings",
    "iter_extensions",
    "iter_live_label_source_providers",
    "register_extension",
]
