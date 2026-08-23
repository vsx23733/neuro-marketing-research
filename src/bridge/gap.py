"""
The bridge -- classifier probabilities -> Gap Report.

Methodology (Axel's design)
---------------------------
Each axis is predicted as an ``n_levels``-class problem over the DEAP 1..9
scale (equal-width bins; default 9 levels). For every 2-second window the model
emits a probability for each level. For a chosen **target level** ``c`` the
per-window gap is::

    gap = 1 - P(level = c)

and the ad-level gap is the mean of that over every window of the ad. Because
the mean is linear, ``mean(1 - P(c))`` equals ``1 - mean(P(c))``.

Example (Axel's): true Arousal level = "8", the model's argmax is "9", but it
put only 0.05 of its probability on "8" -> window gap = 1 - 0.05 = 0.95. The
argmax is irrelevant; only the probability mass on the target level matters.

Target level
------------
By default the target is the DEAP **ground-truth** level for that (subject,
trial): the binned self-report. So the gap measures how much probability the
model concentrates on the level the viewer actually reported, averaged across
the whole ad. Defined only where a ground-truth label exists (i.e. DEAP). For a
novel ad, pass an explicit target level per axis via ``target``
(e.g. ``{"Valence": 7, "Arousal": 8}``).

Two aggregation levels:

* **viewer** -- one gap per (subject, trial): mean over that viewing's windows.
* **ad**     -- one gap per trial: mean over viewers, the between-viewer sd, and
  the mean ground-truth level (where on the 1..9 scale the ad sits).

Input is the ``proba_<axis>_<split>.npz`` files written by ``evaluate.py``,
each holding the full ``(n_windows, n_levels)`` softmax matrix. numpy + pandas
only; no deep-learning framework.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Union

import numpy as np
import pandas as pd

from ..config import REPORTS_PATH

TargetSpec = Union[str, Dict[str, int]]     # "ground_truth" | {"Valence": 7, "Arousal": 8}


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def probability_path(axis: str, split_mode: str, reports_dir: Path = REPORTS_PATH) -> Path:
    return Path(reports_dir) / f"proba_{axis.lower()}_{split_mode}.npz"


def load_axis(axis: str, split_mode: str, reports_dir: Path = REPORTS_PATH) -> dict:
    """Load one axis's saved probability matrix. Returns proba, y_true, meta."""
    path = probability_path(axis, split_mode, reports_dir)
    if not path.exists():
        raise FileNotFoundError(
            f"No saved probabilities at {path}. Train the {axis} model on the "
            f"'{split_mode}' split first (its evaluation writes this file)."
        )
    with np.load(path) as d:
        if "proba" not in d.files:
            raise KeyError(
                f"{path} predates the multi-level pipeline (no 'proba' matrix). "
                "Re-run evaluation with the current code."
            )
        if "meta" not in d.files:
            raise KeyError(
                f"{path} has no 'meta' array. Re-run training with "
                "prepare_dataset(with_meta=True), which stores window provenance."
            )
        return {
            "proba": d["proba"].astype(np.float64),      # (n, n_levels)
            "y_true": d["y_true"].astype(int),           # (n,)
            "meta": d["meta"],
        }


# --------------------------------------------------------------------------- #
# Window-level gaps
# --------------------------------------------------------------------------- #
def _p_target_level(proba: np.ndarray, target_level: np.ndarray) -> np.ndarray:
    """P(level = target) per row, gathering the target column for each window."""
    rows = np.arange(len(proba))
    return proba[rows, np.asarray(target_level, int)]


def _resolve_target_level(axis: str, y_true: np.ndarray, n_levels: int, target: TargetSpec) -> np.ndarray:
    if isinstance(target, str):
        if target == "ground_truth":
            return y_true.astype(int)
        raise ValueError(f"Unknown target {target!r}; use 'ground_truth' or a dict.")
    if axis not in target:
        raise KeyError(f"target dict is missing axis {axis!r}: {target}")
    lvl = int(target[axis])
    if not 0 <= lvl < n_levels:
        raise ValueError(f"target[{axis!r}]={lvl} out of range for {n_levels} levels")
    return np.full(len(y_true), lvl, dtype=int)


def window_frame(
    split_mode: str,
    target: TargetSpec = "ground_truth",
    reports_dir: Path = REPORTS_PATH,
) -> pd.DataFrame:
    """Per-window table with gap_V and gap_A, aligned across the two axes."""
    v = load_axis("Valence", split_mode, reports_dir)
    a = load_axis("Arousal", split_mode, reports_dir)

    key = [0, 1, 2]                                   # subject_id, trial_id, window_id
    if v["meta"].shape != a["meta"].shape or not np.array_equal(
        v["meta"][:, key], a["meta"][:, key]
    ):
        raise ValueError(
            "The Valence and Arousal probability files describe different "
            "windows or window orders. Both must come from the same split/run."
        )

    meta = v["meta"]
    n_levels_v, n_levels_a = v["proba"].shape[1], a["proba"].shape[1]

    tgt_v = _resolve_target_level("Valence", v["y_true"], n_levels_v, target)
    tgt_a = _resolve_target_level("Arousal", a["y_true"], n_levels_a, target)

    p_true_v = _p_target_level(v["proba"], tgt_v)
    p_true_a = _p_target_level(a["proba"], tgt_a)

    df = pd.DataFrame({
        "subject_id": meta[:, 0].astype(int),
        "trial_id": meta[:, 1].astype(int),
        "window_id": meta[:, 2].astype(int),
        "true_level_V": v["y_true"].astype(int),
        "true_level_A": a["y_true"].astype(int),
        "pred_level_V": v["proba"].argmax(axis=1).astype(int),
        "pred_level_A": a["proba"].argmax(axis=1).astype(int),
        "gap_V": 1.0 - p_true_v,
        "gap_A": 1.0 - p_true_a,
    })
    df.attrs["n_levels_V"] = n_levels_v
    df.attrs["n_levels_A"] = n_levels_a
    return df


# --------------------------------------------------------------------------- #
# Aggregation
# --------------------------------------------------------------------------- #
def trial_level_accuracy(
    split_mode: str,
    reports_dir: Path = REPORTS_PATH,
) -> dict:
    """Accuracy after aggregating each ad's windows into ONE prediction.

    Per-window prediction on DEAP is very noisy (~52-55%). But the product only
    ever cares about the ad as a whole -- the Gap Report averages the per-window
    probability vector over every window of a viewing (mean is linear, the same
    trick as the gap itself). So the honest "product" accuracy is measured the
    same way: mean the softmax vector across a (subject, trial)'s windows, take
    the argmax of that mean vector, and compare to the viewer's true level.
    Averaging ~488 windows cancels most of the per-window noise, so this number
    is typically much higher than the per-window accuracy.

    Returns per-axis accuracy plus the count of (subject, trial) units.
    """
    def _acc(axis: str) -> float:
        d = load_axis(axis, split_mode, reports_dir)
        subj = d["meta"][:, 0].astype(int)
        trial = d["meta"][:, 1].astype(int)
        mean_proba = pd.DataFrame(d["proba"]).groupby([subj, trial]).mean()
        true_level = pd.Series(d["y_true"]).groupby([subj, trial]).first()
        pred = mean_proba.to_numpy().argmax(axis=1)
        return float((pred == true_level.to_numpy()).mean())

    v = load_axis("Valence", split_mode, reports_dir)
    n_units = len({(s, t) for s, t in zip(v["meta"][:, 0], v["meta"][:, 1])})
    return {
        "Valence": round(_acc("Valence"), 4),
        "Arousal": round(_acc("Arousal"), 4),
        "n_trials": int(n_units),
        "note": "prediction = argmax of the mean per-(subject,trial) softmax over windows",
    }


def viewer_frame(windows: pd.DataFrame) -> pd.DataFrame:
    """Level 1 -- one row per (subject, trial): mean gap over that viewing."""
    return windows.groupby(["subject_id", "trial_id"], as_index=False).agg(
        gap_V=("gap_V", "mean"),
        gap_A=("gap_A", "mean"),
        true_level_V=("true_level_V", "first"),
        true_level_A=("true_level_A", "first"),
        mean_pred_level_V=("pred_level_V", "mean"),
        mean_pred_level_A=("pred_level_A", "mean"),
        n_windows=("window_id", "count"),
    )


def ad_frame(viewers: pd.DataFrame) -> pd.DataFrame:
    """Level 2 -- one row per trial: mean over viewers + dispersion + scale position."""
    def _agg(group: pd.DataFrame) -> pd.Series:
        return pd.Series({
            "gap_V": group["gap_V"].mean(),
            "gap_A": group["gap_A"].mean(),
            "gap_V_std": group["gap_V"].std(ddof=0),
            "gap_A_std": group["gap_A"].std(ddof=0),
            # where the ad sits on the scale (mean ground-truth level across viewers)
            "mean_true_level_V": group["true_level_V"].mean(),
            "mean_true_level_A": group["true_level_A"].mean(),
            "std_true_level_V": group["true_level_V"].std(ddof=0),
            "std_true_level_A": group["true_level_A"].std(ddof=0),
            "n_viewers": len(group),
        })

    return viewers.groupby("trial_id").apply(_agg, include_groups=False).reset_index()


# --------------------------------------------------------------------------- #
# Report object
# --------------------------------------------------------------------------- #
@dataclass
class AdGapReport:
    """Ad-level Gap Report -- the hand-off object for the LLM stage."""
    trial_id: int
    split_mode: str
    target: str
    n_levels_V: int
    n_levels_A: int

    gap_V: float
    gap_A: float
    gap_V_std: float
    gap_A_std: float

    mean_true_level_V: float
    mean_true_level_A: float
    std_true_level_V: float
    std_true_level_A: float
    n_viewers: int

    viewers: List[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    def summary_line(self) -> str:
        return (
            f"ad {self.trial_id:>2}  "
            f"gap_V {self.gap_V:.3f}±{self.gap_V_std:.3f}  "
            f"gap_A {self.gap_A:.3f}±{self.gap_A_std:.3f}  "
            f"| true level (0-idx) V={self.mean_true_level_V:.1f} A={self.mean_true_level_A:.1f}  "
            f"| n={self.n_viewers}"
        )

    # --- canonical, deterministic labels (source of truth for the LLM stage) ---
    def direction_word(self, axis: str) -> str:
        """'positive'/'negative'/'mixed' (Valence) or 'high'/'low'/'mixed' (Arousal)."""
        mean = self.mean_true_level_V if axis == "V" else self.mean_true_level_A
        n = self.n_levels_V if axis == "V" else self.n_levels_A
        hi, lo = ("positive", "negative") if axis == "V" else ("high", "low")
        if n == 2:
            if mean >= 0.60:
                return hi
            if mean <= 0.40:
                return lo
            return "mixed"
        mid = (n - 1) / 2.0
        if mean >= mid * 1.15:
            return hi
        if mean <= mid * 0.85:
            return lo
        return "mixed"

    def confirmation_word(self, axis: str) -> str:
        """'strong'/'moderate'/'weak'/'negligible', from the gap vs chance."""
        gap = self.gap_V if axis == "V" else self.gap_A
        n = self.n_levels_V if axis == "V" else self.n_levels_A
        chance_gap = 1.0 - 1.0 / n
        if chance_gap <= 0:
            return "n/a"
        frac = (chance_gap - gap) / chance_gap
        if frac >= 0.50:
            return "strong"
        if frac >= 0.25:
            return "moderate"
        if frac >= 0.10:
            return "weak"
        return "negligible"

    @staticmethod
    def _confirmation_label(gap: float, n_levels: int) -> str:
        """Translate a gap magnitude into an explicit confirmation strength.

        Anchored to chance: for n_levels classes, a model with no signal scores
        P(true) = 1/n_levels, i.e. a gap of (1 - 1/n_levels). We report how far
        BELOW that chance gap this ad sits, so the LLM doesn't have to infer
        'is 0.42 strong or weak?' (it guessed 'strong' for a near-chance 0.42).
        """
        chance_gap = 1.0 - 1.0 / n_levels
        if chance_gap <= 0:
            return "n/a"
        frac = (chance_gap - gap) / chance_gap        # 0 = at chance, 1 = perfect
        if frac >= 0.50:
            label = "STRONG"
        elif frac >= 0.25:
            label = "MODERATE"
        elif frac >= 0.10:
            label = "WEAK"
        else:
            label = "NEGLIGIBLE (at/near chance)"
        return f"{label} confirmation (chance gap ~{chance_gap:.2f})"

    @staticmethod
    def _reported_line(axis: str, mean_level: float, n_levels: int,
                       high_word: str, low_word: str) -> str:
        """Unambiguous phrasing of where the audience sat on an axis.

        For binary, mean_level is the fraction of viewers in the High class, so
        we state it as a percentage AND a direction -- otherwise 'level 0.20'
        gets misread as 'a high level' by the LLM (it did, on ad 2)."""
        if n_levels == 2:
            pct_high = 100.0 * mean_level
            if mean_level >= 0.6:
                lean = f"mostly HIGH ({high_word})"
            elif mean_level <= 0.4:
                lean = f"mostly LOW ({low_word})"
            else:
                lean = "split audience (no clear majority)"
            return (f"{axis}: {pct_high:.0f}% of viewers rated HIGH ({high_word}) "
                    f"-> {lean}")
        # multi-level: report the mean level on its 0..(n-1) scale, with ends named
        return (f"{axis}: mean reported level {mean_level:.2f} on 0..{n_levels - 1} "
                f"(0 = {low_word}, {n_levels - 1} = {high_word})")

    def to_report_text(self) -> str:
        """Human/LLM-readable block. This is what the LLM stage will embed."""
        tgt = ("the viewer's reported (ground-truth) level"
               if self.target == "ground_truth" else f"a fixed target ({self.target})")
        lines = [
            f"EMOTIONAL GAP REPORT -- ad {self.trial_id}  (split: {self.split_mode})",
            f"Axes predicted as {self.n_levels_V}-level (Valence) and "
            f"{self.n_levels_A}-level (Arousal) tasks over the 1-9 scale.",
            f"Target level per axis: {tgt}.",
            f"Gap = 1 - P(target level), averaged over the whole ad. "
            f"0 = the model puts all its probability on the target throughout; "
            f"1 = it never does.",
            "",
            f"  Valence gap : {self.gap_V:.3f}  (sd {self.gap_V_std:.3f})  "
            f"-> {self._confirmation_label(self.gap_V, self.n_levels_V)}",
            f"  Arousal gap : {self.gap_A:.3f}  (sd {self.gap_A_std:.3f})  "
            f"-> {self._confirmation_label(self.gap_A, self.n_levels_A)}",
            "",
            "  WHAT THE VIEWERS REPORTED (ground truth):",
            "    " + self._reported_line("Valence", self.mean_true_level_V,
                                         self.n_levels_V, "positive", "negative"),
            "    " + self._reported_line("Arousal", self.mean_true_level_A,
                                         self.n_levels_A, "high energy", "low energy / calm"),
            f"  viewers analysed : {self.n_viewers}",
        ]
        weaker = "Arousal" if self.gap_A > self.gap_V else "Valence"
        lines += ["", f"  Weaker axis (larger gap): {weaker}."]
        return "\n".join(lines)


def build_reports(
    split_mode: str,
    target: TargetSpec = "ground_truth",
    reports_dir: Path = REPORTS_PATH,
    include_viewers: bool = True,
) -> List[AdGapReport]:
    """Full bridge: saved probabilities -> list of ad-level Gap Reports."""
    windows = window_frame(split_mode, target, reports_dir)
    n_v, n_a = windows.attrs["n_levels_V"], windows.attrs["n_levels_A"]
    viewers = viewer_frame(windows)
    ads = ad_frame(viewers)

    target_str = target if isinstance(target, str) else json.dumps(target, sort_keys=True)

    reports: List[AdGapReport] = []
    for _, row in ads.iterrows():
        trial = int(row["trial_id"])
        vr = []
        if include_viewers:
            sub = viewers[viewers["trial_id"] == trial]
            vr = [{
                "subject_id": int(r.subject_id),
                "gap_V": float(r.gap_V), "gap_A": float(r.gap_A),
                "true_level_V": int(r.true_level_V), "true_level_A": int(r.true_level_A),
                "n_windows": int(r.n_windows),
            } for r in sub.itertuples()]
        reports.append(AdGapReport(
            trial_id=trial, split_mode=split_mode, target=target_str,
            n_levels_V=n_v, n_levels_A=n_a,
            gap_V=float(row["gap_V"]), gap_A=float(row["gap_A"]),
            gap_V_std=float(row["gap_V_std"]), gap_A_std=float(row["gap_A_std"]),
            mean_true_level_V=float(row["mean_true_level_V"]),
            mean_true_level_A=float(row["mean_true_level_A"]),
            std_true_level_V=float(row["std_true_level_V"]),
            std_true_level_A=float(row["std_true_level_A"]),
            n_viewers=int(row["n_viewers"]), viewers=vr,
        ))
    return reports


# --------------------------------------------------------------------------- #
# Persistence
# --------------------------------------------------------------------------- #
def save_reports(
    reports: List[AdGapReport],
    split_mode: str,
    reports_dir: Path = REPORTS_PATH,
) -> Dict[str, Path]:
    """Write the ad-level table (CSV) and the full reports (JSON)."""
    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)

    rows = [{k: val for k, val in r.to_dict().items() if k != "viewers"} for r in reports]
    csv_path = reports_dir / f"gap_ads_{split_mode}.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    json_path = reports_dir / f"gap_reports_{split_mode}.json"
    json_path.write_text(
        json.dumps([r.to_dict() for r in reports], indent=2), encoding="utf-8"
    )
    return {"csv": csv_path, "json": json_path}
