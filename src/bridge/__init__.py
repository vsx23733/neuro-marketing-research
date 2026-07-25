"""
Stage 5 -- the bridge: classifier probabilities -> Gap Report.

Consumes the per-window probabilities written by evaluate.py and produces
ad-level (and per-viewer) emotional gaps, the hand-off object for the LLM
recommendation stage. numpy + pandas only; no deep-learning framework.
"""

from .gap import (
    AdGapReport, ad_frame, build_reports, load_axis, save_reports,
    trial_level_accuracy, viewer_frame, window_frame,
)

__all__ = [
    "AdGapReport", "build_reports", "save_reports",
    "window_frame", "viewer_frame", "ad_frame", "load_axis",
    "trial_level_accuracy",
]
