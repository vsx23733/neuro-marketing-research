"""
Ad (video) metadata for the LLM stage.

The LLM never sees the video -- it reasons from a text description plus the
numeric gap report. For the DEAP demo the "ads" are the 40 music-video clips,
whose real metadata (artist, title, mood tag, YouTube link, highlight timing,
and the crowd-sourced online V/A ratings) lives in Metadata/video_list.xlsx.

Trial -> video mapping: the DEAP preprocessed .dat files store trials in
Experiment_id order, so trial_id (0-based) maps to Experiment_id = trial_id + 1.
This is the standard mapping for the preprocessed set; if you ever use the
original (non-reordered) recordings you would need each participant's
presentation order instead.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from typing import List, Optional

import pandas as pd

from ..config import VIDEO_LIST_XLSX


@dataclass
class AdSegment:
    start_s: float
    end_s: float
    label: str = ""


@dataclass
class AdMetadata:
    """External description of an ad. Everything the LLM knows about the video."""
    trial_id: int
    title: str = ""
    artist: str = ""
    mood_tag: str = ""
    duration_s: float = 60.0
    highlight_start_s: Optional[float] = None
    youtube_link: str = ""
    # Crowd-sourced online ratings (NOT the EEG participant's own rating) --
    # context for the LLM on how a general audience perceived the clip.
    online_avg_valence: Optional[float] = None
    online_avg_arousal: Optional[float] = None
    segments: List[AdSegment] = field(default_factory=list)
    free_text: str = ""

    def to_text(self) -> str:
        lines = [f"Trial/video id   : {self.trial_id}"]
        if self.title:            lines.append(f"Title            : {self.title}")
        if self.artist:           lines.append(f"Artist           : {self.artist}")
        if self.mood_tag:         lines.append(f"Mood tag (last.fm): {self.mood_tag}")
        lines.append(f"Duration         : {self.duration_s:g} s")
        if self.highlight_start_s is not None:
            lines.append(f"Emotional highlight starts around : {self.highlight_start_s:g} s")
        if self.youtube_link:     lines.append(f"Source           : {self.youtube_link}")
        if self.online_avg_valence is not None:
            lines.append(f"Crowd online rating (1-9): Valence {self.online_avg_valence:.1f}, "
                         f"Arousal {self.online_avg_arousal:.1f}")
        if self.segments:
            lines.append("Segments :")
            for s in self.segments:
                lines.append(f"  {s.start_s:5.1f}s - {s.end_s:5.1f}s : {s.label}")
        if self.free_text:
            lines += ["Notes :", f"  {self.free_text}"]
        return "\n".join(lines)


@lru_cache(maxsize=1)
def _video_table() -> Optional[pd.DataFrame]:
    if not VIDEO_LIST_XLSX.exists():
        return None
    df = pd.read_excel(VIDEO_LIST_XLSX)
    df = df[df["Experiment_id"].notna()].copy()
    df["Experiment_id"] = df["Experiment_id"].astype(int)
    return df.set_index("Experiment_id")


def load_ad_metadata(trial_id: int, duration_s: float = 60.0) -> AdMetadata:
    """Build AdMetadata for a DEAP trial from video_list.xlsx.

    Falls back to a bare record (just the id) if the spreadsheet is missing or
    the trial isn't found, so the pipeline still runs without the metadata file.
    """
    table = _video_table()
    exp_id = trial_id + 1
    if table is None or exp_id not in table.index:
        return AdMetadata(trial_id=trial_id, duration_s=duration_s,
                          free_text="(no external metadata available)")

    r = table.loc[exp_id]
    def _get(col, default=None):
        return r[col] if col in r and pd.notna(r[col]) else default

    return AdMetadata(
        trial_id=trial_id,
        title=str(_get("Title", "")),
        artist=str(_get("Artist", "")),
        mood_tag=str(_get("Lastfm_tag", "")),
        duration_s=duration_s,
        highlight_start_s=_get("Highlight_start"),
        youtube_link=str(_get("Youtube_link", "")),
        online_avg_valence=_get("AVG_Valence"),
        online_avg_arousal=_get("AVG_Arousal"),
    )
