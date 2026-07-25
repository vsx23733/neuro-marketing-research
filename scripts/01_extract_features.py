"""
Step 1 -- extract FFT band-power features from the raw DEAP .dat files.

    python scripts/01_extract_features.py
    python scripts/01_extract_features.py --overwrite
    python scripts/01_extract_features.py --subjects 1 2 3 --step-size 128

Writes one Data/FEATURES/Participant_NN.npz per subject (~11 MB each, ~350 MB
total at the default step size). Safe to interrupt and re-run: finished
subjects are skipped unless --overwrite is given.

Runtime is a few minutes for all 32 subjects. Memory stays under ~500 MB.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config
from src.preprocessing.fft_features import extract_all
from src.utils import timer


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--subjects", type=int, nargs="+", default=None,
                   help="subject numbers to process (default: all 32)")
    p.add_argument("--overwrite", action="store_true", help="re-extract even if cached")
    p.add_argument("--window-size", type=int, default=config.WINDOW_SIZE)
    p.add_argument("--step-size", type=int, default=config.STEP_SIZE,
                   help="samples between window starts; 16 = the paper's 0.125 s. "
                        "Raise to 128 for an ~8x smaller dataset when iterating.")
    p.add_argument("--drop-baseline", action="store_true",
                   help="skip the 3 s pre-stimulus period (the reference does not)")
    p.add_argument("--binarisation", choices=["fixed", "subject_median"],
                   default=config.BINARISATION)
    a = p.parse_args()

    config.ensure_dirs()

    n_win = config.windows_per_trial(a.window_size, a.step_size,
                                     config.N_SAMPLES_PER_TRIAL, a.drop_baseline)
    subjects = a.subjects or list(range(1, config.N_SUBJECTS + 1))
    print(config.describe())
    print(f" requested         : {len(subjects)} subjects")
    print(f" windows / trial   : {n_win}   -> {len(subjects) * config.N_TRIALS * n_win:,} total")
    print(f" raw data          : {config.RAW_DATA_PATH}")
    print(f" output            : {config.FEATURES_PATH}\n")

    if not config.RAW_DATA_PATH.exists():
        raise SystemExit(
            f"Raw DEAP data not found at {config.RAW_DATA_PATH}\n"
            "Expected s01.dat .. s32.dat from the 'preprocessed_python' download."
        )

    with timer(f"feature extraction ({len(subjects)} subjects)"):
        extract_all(
            subject_ids=subjects,
            overwrite=a.overwrite,
            window_size=a.window_size,
            step_size=a.step_size,
            drop_baseline=a.drop_baseline,
            binarisation=a.binarisation,
        )

    print("\nNext:  python scripts/02_build_dataset.py")


if __name__ == "__main__":
    main()
