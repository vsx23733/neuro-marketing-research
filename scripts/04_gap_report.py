"""
Step 4 -- the bridge: build Gap Reports from the trained models' probabilities.

    python scripts/04_gap_report.py --split subject
    python scripts/04_gap_report.py --split repo --target high-high

Reads Data/REPORTS/proba_valence_<split>.npz and proba_arousal_<split>.npz
(written when you train each model on that split) and produces:

    Data/REPORTS/gap_ads_<split>.csv        one row per ad
    Data/REPORTS/gap_reports_<split>.json   full reports incl. per-viewer

Gap = 1 - P(target class), averaged over the whole ad, for Valence and Arousal
separately, at two levels (per viewer, per ad). Default target is the DEAP
ground-truth class; --target high-high / low-low / high-low override it with a
fixed intended target (for a hypothetical ad with no self-report).

Prerequisite: train both axes on the split first, e.g.
    python scripts/03_train_all.py --split subject
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config
from src.bridge.gap import build_reports, save_reports, trial_level_accuracy
from src.utils import banner


def _parse_target(s: str):
    if s == "ground-truth":
        return "ground_truth"
    # explicit target levels, 0-indexed: "V<level>-A<level>", e.g. V8-A8
    try:
        vpart, apart = s.split("-")
        return {"Valence": int(vpart.lstrip("Vv")), "Arousal": int(apart.lstrip("Aa"))}
    except (ValueError, KeyError):
        raise SystemExit(
            f"Bad --target {s!r}. Use 'ground-truth' or 'V<level>-A<level>' with "
            "0-indexed levels, e.g. V8-A8 for the top level of a 9-level model."
        )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", choices=list(config.SPLIT_MODES), default="subject")
    p.add_argument("--target", default="ground-truth",
                   help="'ground-truth' (default) or fixed levels like V8-A8 (0-indexed)")
    p.add_argument("--no-viewers", action="store_true",
                   help="omit the per-viewer breakdown from the JSON")
    a = p.parse_args()

    config.ensure_dirs()
    target = _parse_target(a.target)

    print(banner(f"GAP REPORT  split={a.split}  target={a.target}"))
    reports = build_reports(a.split, target=target, include_viewers=not a.no_viewers)

    if not reports:
        raise SystemExit("No ads found -- were both models trained on this split?")

    # Trial-level accuracy: the honest "product" number, aggregating each ad's
    # windows into one prediction (much less noisy than per-window).
    if a.target == "ground-truth":
        tla = trial_level_accuracy(a.split)
        print(f"  TRIAL-LEVEL ACCURACY ({tla['n_trials']} viewings, majority vote over windows)")
        print(f"    Valence {tla['Valence']:.4f}   Arousal {tla['Arousal']:.4f}")
        print("    (compare to your per-window val accuracy -- aggregation removes noise)\n")

    print(f"  {len(reports)} ads\n")
    for r in sorted(reports, key=lambda r: max(r.gap_V, r.gap_A), reverse=True):
        print("  " + r.summary_line())

    mean_v = sum(r.gap_V for r in reports) / len(reports)
    mean_a = sum(r.gap_A for r in reports) / len(reports)
    print(f"\n  mean over ads:  gap_V {mean_v:.3f}   gap_A {mean_a:.3f}")

    paths = save_reports(reports, a.split)
    print(f"\n  -> {paths['csv']}")
    print(f"  -> {paths['json']}")
    print("\nNext: the LLM stage consumes gap_reports_<split>.json + ad metadata.")


if __name__ == "__main__":
    main()
