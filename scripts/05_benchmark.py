"""
Step 5 (optional) -- benchmark architectures per axis.

Trains every (architecture x target) combination on one split and prints a
comparison table, so you can pick the best model for each axis.

    # quick ranking first (subsample + few epochs) -- minutes, not hours
    python scripts/05_benchmark.py --split trial --binary-mode subject_median \
        --subsample 20000 --epochs 15 --patience 5

    # full benchmark
    python scripts/05_benchmark.py --split trial --binary-mode subject_median \
        --epochs 40 --patience 8

Artifacts are written under an arch-suffixed tag
(e.g. lstm_valence_trial_mlp.pt, proba_valence_trial_cnn.npz) so nothing
overwrites the canonical proba_<axis>_<split>.npz that the Gap Report reads.

After you decide, retrain the winner per axis WITHOUT this script so it writes
the canonical files, e.g.:
    python -m src.train --target Valence --split trial --arch cnn  ...
    python -m src.train --target Arousal --split trial --arch lstm ...
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config
from src.train import train
from src.utils import banner


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", choices=list(config.SPLIT_MODES), default="trial")
    p.add_argument("--archs", nargs="+", choices=["lstm", "mlp", "cnn"],
                   default=["lstm", "mlp", "cnn"])
    p.add_argument("--targets", nargs="+", choices=list(config.TARGETS),
                   default=list(config.TARGETS))
    p.add_argument("--levels", type=int, default=config.N_LEVELS, dest="n_levels")
    p.add_argument("--binary-mode", choices=["fixed", "subject_median"],
                   default="subject_median", dest="binary_mode")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--lr", type=float, default=5e-4, dest="learning_rate")
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--class-weight", action="store_true")
    p.add_argument("--subsample", type=int, default=None,
                   help="cap training windows for a fast ranking pass")
    p.add_argument("--amp", action="store_true")
    a = p.parse_args()

    config.ensure_dirs()
    rows = []

    for target in a.targets:
        for arch in a.archs:
            print(banner(f"BENCHMARK  {target} / {arch} / {a.split}"))
            tag = f"{target.lower()}_{a.split}_{arch}"
            metrics = train(
                target=target, split_mode=a.split, n_levels=a.n_levels,
                binary_mode=a.binary_mode, arch=arch,
                epochs=a.epochs, batch_size=a.batch_size,
                learning_rate=a.learning_rate, dropout=a.dropout,
                patience=a.patience, use_class_weight=a.class_weight,
                subsample=a.subsample, amp=a.amp, tag=tag, verbose=1,
            )
            rows.append({
                "target": target, "arch": arch, "split": a.split,
                "accuracy": metrics["accuracy"],
                "baseline": metrics["majority_baseline"],
                "lift": metrics["accuracy_over_baseline"],
                "macro_f1": metrics["macro_f1"],
                "n_classes_predicted": metrics.get("n_classes_predicted"),
            })

    # ---- comparison table ----
    print(banner("BENCHMARK RESULTS"))
    print(f"  {'target':<9}{'arch':<6}{'acc':>8}{'baseline':>10}{'lift':>9}{'macroF1':>9}")
    for target in a.targets:
        best = max((r for r in rows if r["target"] == target), key=lambda r: r["lift"])
        for r in rows:
            if r["target"] != target:
                continue
            star = "  <- best" if r is best else ""
            print(f"  {r['target']:<9}{r['arch']:<6}{r['accuracy']:>8.4f}"
                  f"{r['baseline']:>10.4f}{r['lift']:>+9.4f}{r['macro_f1']:>9.4f}{star}")

    out = Path(config.REPORTS_PATH) / f"benchmark_{a.split}.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f"\n  table -> {out}")
    print("\n  Winner per axis is starred. Retrain each winner WITHOUT --tag/benchmark")
    print("  so it writes the canonical proba_<axis>_<split>.npz the Gap Report uses:")
    for target in a.targets:
        best = max((r for r in rows if r["target"] == target), key=lambda r: r["lift"])
        print(f"    python -m src.train --target {target} --split {a.split} "
              f"--arch {best['arch']} --binary-mode {a.binary_mode} "
              f"--dropout {a.dropout} --lr {a.learning_rate:g} "
              f"--epochs {a.epochs} --patience {a.patience}")


if __name__ == "__main__":
    main()
