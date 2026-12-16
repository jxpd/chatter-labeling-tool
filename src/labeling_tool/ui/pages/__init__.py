# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

"""Pages for the native Qt UI."""

from .dashboard_page import DashboardPage
from .projects_page import ProjectsPage
from .metric_timeline_page import MetricTimelinePage
from .analysis_page import AnalysisPage
from .comparison_page import ComparisonPage
from .files_page import FilesPage
from .help_page import HelpPage
from .info_page import InfoPage
from .media_page import MediaPage
from .signal_pipeline_page import SignalPipelinePage
from .diagnostics_page import DiagnosticsPage
from .label_json_page import LabelJsonPage
from .ml_page import MlPage

__all__ = [
    "DashboardPage",
    "ProjectsPage",
    "MetricTimelinePage",
    "AnalysisPage",
    "ComparisonPage",
    "FilesPage",
    "HelpPage",
    "InfoPage",
    "MediaPage",
    "SignalPipelinePage",
    "DiagnosticsPage",
    "LabelJsonPage",
    "MlPage",
]
