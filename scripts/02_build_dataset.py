"""
Step 2 -- pool the per-subject feature caches into train/test arrays.

    python scripts/02_build_dataset.py                    # all three splits
    python scripts/02_build_dataset.py --split repo
    python scripts/02_build_dataset.py --split subject --overwrite

Splits:
  repo      every 4th window -> test. Reproduces the paper. Leaks: adjacent
            windows overlap 93.75%, so test windows overlap ~75% with training
            windows from the same trial and subject.
  trial     whole videos held out.
  subject   whole participants held out. The honest number.

Writes Data/DATASET/<split>/{data,label,meta}_{training,testing}.npy plus a
meta.json recording class balance and what was held out.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config
from src.preprocessing.build_dataset import build_dataset
from src.utils import banner, timer


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", choices=list(config.SPLIT_MODES) + ["all"], default="all")
    p.add_argument("--subjects", type=int, nargs="+", default=None)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--quiet", action="store_true", help="suppress the per-subject lines")
    a = p.parse_args()

    config.ensure_dirs()
    modes = list(config.SPLIT_MODES) if a.split == "all" else [a.split]

    for mode in modes:
        print(banner(f"BUILD SPLIT: {mode}"))
        with timer(f"build {mode}"):
            build_dataset(
                subject_ids=a.subjects,
                split_mode=mode,
                overwrite=a.overwrite,
                verbose=not a.quiet,
            )

    print("\nNext:  python scripts/03_train_all.py --split repo")


if __name__ == "__main__":
    main()
