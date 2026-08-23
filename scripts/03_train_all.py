"""
Step 3 -- train both classifiers (Valence and Arousal) and collect results.

    python scripts/03_train_all.py --split repo
    python scripts/03_train_all.py --split repo --smoke        # 2-minute sanity run
    python scripts/03_train_all.py --split all --epochs 30

Trains one independent binary model per affective axis, then writes a combined
results table to Data/REPORTS/results_table.csv comparing every
(target, split) pair against its majority-class baseline.

Runtime warning: the default is the paper's setup -- 624,640 windows, batch
256, 200 epochs, ~2,300 steps per epoch, on a 787k-parameter recurrent stack
unrolled over 160 timesteps. That is a GPU job. On CPU, start with --smoke,
then scale up via --epochs and --subsample, or re-extract with a larger
--step-size.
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


def write_results_table(rows: list[dict], path: Path) -> None:
    if not rows:
        return
    cols = ["target", "split_mode", "n", "accuracy", "majority_baseline",
            "accuracy_over_baseline", "macro_f1", "f1_high", "f1_low",
            "positive_rate_true", "positive_rate_pred"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"\n  results table -> {path}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", choices=list(config.SPLIT_MODES) + ["all"], default="repo")
    p.add_argument("--targets", nargs="+", choices=list(config.TARGETS),
                   default=list(config.TARGETS))
    p.add_argument("--levels", type=int, default=config.N_LEVELS, dest="n_levels",
                   help="number of rating classes; 2 = High/Low (default), 9 = fine-grained")
    p.add_argument("--binary-mode", choices=["fixed", "subject_median"], default="fixed",
                   dest="binary_mode",
                   help="binary split (levels=2): fixed threshold 5, or per-subject median (~50/50)")
    p.add_argument("--arch", choices=["lstm", "mlp", "cnn", "tabicl"], default="lstm",
                   help="architecture for BOTH axes; for a per-axis choice run `python -m src.train` twice")
    p.add_argument("--epochs", type=int, default=config.EPOCHS)
    p.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    p.add_argument("--lr", type=float, default=1e-3, dest="learning_rate")
    p.add_argument("--dropout", type=float, default=None,
                   help="single dropout for all layers; default = reference 0.6/.../0.4. Try 0.2-0.3.")
    p.add_argument("--subsample", type=int, default=None)
    p.add_argument("--patience", type=int, default=None)
    p.add_argument("--class-weight", action="store_true")
    p.add_argument("--amp", action="store_true", help="mixed precision (CUDA only)")
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--smoke", action="store_true", help="20k windows, 2 epochs")
    p.add_argument("--quiet", action="store_true")
    a = p.parse_args()

    if a.smoke:
        a.subsample, a.epochs = 20_000, 2
        print("  [smoke] 20,000 training windows, 2 epochs per model")

    config.ensure_dirs()
    splits = list(config.SPLIT_MODES) if a.split == "all" else [a.split]

    rows = []
    for split_mode in splits:
        for target in a.targets:
            metrics = train(
                target=target, split_mode=split_mode, n_levels=a.n_levels,
                binary_mode=a.binary_mode, arch=a.arch,
                epochs=a.epochs, batch_size=a.batch_size,
                learning_rate=a.learning_rate,
                subsample=a.subsample, patience=a.patience,
                use_class_weight=a.class_weight,
                dropout=a.dropout, amp=a.amp, num_workers=a.workers,
                verbose=0 if a.quiet else 1,
            )
            rows.append(metrics)

    print(banner("SUMMARY"))
    print(f"  {'target':<9} {'split':<9} {'acc':>8} {'baseline':>9} {'lift':>8} {'macroF1':>8}")
    for r in rows:
        print(f"  {r['target']:<9} {r['split_mode']:<9} {r['accuracy']:>8.4f} "
              f"{r['majority_baseline']:>9.4f} {r['accuracy_over_baseline']:>+8.4f} "
              f"{r['macro_f1']:>8.4f}")

    write_results_table(rows, Path(config.REPORTS_PATH) / "results_table.csv")


if __name__ == "__main__":
    main()
