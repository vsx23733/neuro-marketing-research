"""
Single source of truth for the whole pipeline: paths, signal constants,
electrode/band definitions, label semantics, split settings.

Every other module imports from here. Nothing else is allowed to redeclare
WINDOW_SIZE, STEP_SIZE, BANDS or the label column order.

Based on Mozartuss/DEAP-Emotion-Recognition (Balic, Kleybolte & Maertin, 2022)
with documented deviations -- see DEVIATIONS below.
"""

from __future__ import annotations

import os
from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DATA_PATH = PROJECT_ROOT / "deap-dataset" / "data_preprocessed_python"
METADATA_PATH = PROJECT_ROOT / "deap-dataset" / "Metadata"

DATA_DIR = PROJECT_ROOT / "Data"
FEATURES_PATH = DATA_DIR / "FEATURES"          # per-participant .npz
DATASET_PATH = DATA_DIR / "DATASET"            # assembled train/test splits
MODELS_PATH = DATA_DIR / "MODELS"              # trained .keras models
HISTORY_PATH = DATA_DIR / "HISTORY"            # training histories + curves
REPORTS_PATH = DATA_DIR / "REPORTS"            # metrics tables, figures

_ALL_OUTPUT_DIRS = (
    DATA_DIR, FEATURES_PATH, DATASET_PATH, MODELS_PATH, HISTORY_PATH, REPORTS_PATH,
)


def ensure_dirs() -> None:
    """Create every output directory. Called explicitly by scripts, never on import."""
    for d in _ALL_OUTPUT_DIRS:
        d.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------------------------- #
# Signal constants
# --------------------------------------------------------------------------- #
SAMPLE_RATE = 128            # Hz, DEAP "preprocessed_python" is downsampled to 128
N_SUBJECTS = 32
N_TRIALS = 40
N_SAMPLES_PER_TRIAL = 8064   # 63 s @ 128 Hz = 3 s pre-stimulus baseline + 60 s stimulus

BASELINE_SEC = 3
BASELINE_SAMPLES = BASELINE_SEC * SAMPLE_RATE          # 384

WINDOW_SIZE = 256            # samples = 2.00 s   (repo value)
STEP_SIZE = 16               # samples = 0.125 s  (repo value) -> 488 windows/trial

# Set True to skip the 3 s pre-stimulus baseline. The reference repo does NOT do
# this: it starts windowing at sample 0, so roughly the first 24 windows of every
# trial contain only pre-stimulus signal while still carrying that trial's
# post-hoc Valence/Arousal rating. Keep False to reproduce the paper.
DROP_BASELINE = False

# --------------------------------------------------------------------------- #
# Electrodes and frequency bands
# --------------------------------------------------------------------------- #
DEAP_ELECTRODES = [
    "Fp1", "AF3", "F3", "F7", "FC5", "FC1", "C3", "T7", "CP5", "CP1", "P3", "P7",
    "PO3", "O1", "Oz", "Pz", "Fp2", "AF4", "Fz", "F4", "F8", "FC6", "FC2", "Cz",
    "C4", "T8", "CP6", "CP2", "P4", "P8", "PO4", "O2",
]
N_CHANNELS = len(DEAP_ELECTRODES)               # 32

# Band edges, as passed to pyeeg.bin_power in the reference repo:
#   band=[4, 8, 12, 16, 25, 45]  ->  5 bands
#
# NOTE: the repo's README advertises Delta 1-4 / Theta 4-8 / Alpha 8-14 /
# Beta 14-31 / Gamma 31-50. The *code* does not do that. There is no Delta band
# and the edges differ. Utils/Constants.py in the repo agrees with the code
# (FREQUENCIES = Theta, Alpha, LowerBeta, UpperBeta, Gamma), so the README is
# simply wrong. We follow the code.
BAND_EDGES = [4, 8, 12, 16, 25, 45]
BAND_NAMES = ["Theta", "Alpha", "LowerBeta", "UpperBeta", "Gamma"]
N_BANDS = len(BAND_NAMES)                       # 5

N_FEATURES = N_CHANNELS * N_BANDS               # 160

# Feature vector layout is channel-major: for each channel, its 5 bands in order.
FEATURE_NAMES = [
    f"{electrode}_{band}"
    for electrode in DEAP_ELECTRODES
    for band in BAND_NAMES
]
assert len(FEATURE_NAMES) == N_FEATURES

# --------------------------------------------------------------------------- #
# Labels
# --------------------------------------------------------------------------- #
# DEAP's labels array is (40, 4) with this column order. This is the single most
# important constant in the file: the reference repo stores columns [0, 1] =
# [Valence, Arousal] during feature extraction, then reads them back in
# LSTMModel/PrepareDataset.py as arousal=col0, valence=col1 -- swapped. Their
# published "92.17% Arousal / 94.46% Valence" therefore have the two axes
# exchanged. We fix it here and address the axes by name everywhere.
LABEL_NAMES = ["Valence", "Arousal", "Dominance", "Liking"]
LABEL_INDEX = {name: i for i, name in enumerate(LABEL_NAMES)}

VALENCE = "Valence"
AROUSAL = "Arousal"
TARGETS = (VALENCE, AROUSAL)                    # the two models we train

# Binarisation of the 1-9 self-report scale into High/Low.
#   "fixed"       -> rating >= BINARY_THRESHOLD  (repo behaviour)
#   "subject_median" -> rating >= that subject's own median for that axis
#
# "fixed" is what the paper uses and is required to reproduce it. Be aware it is
# heavily imbalanced on DEAP: subject-dependent rating bias means the positive
# rate is far from 50%, so a majority-class predictor already scores well.
BINARY_THRESHOLD = 5.0
BINARISATION = "fixed"

# ---------------------------------------------------------------- rating levels
# Number of discrete classes each axis is predicted as.
#
# DEFAULT = 2 (High/Low), the reference encoding: class = 1 if rating >= 5 else 0
# (see BINARISATION above). This was rolled back to from a 9-level experiment:
# 9 equal-width bins spread the softmax mass so thin that top-1 accuracy
# collapsed and the Gap Report saturated near 1. Binary concentrates the
# probability on two classes, giving usable accuracy AND a discriminative gap.
#
# The 9-level path is kept and still works via --levels 9 (or N_LEVELS = 9):
# it bins the continuous [1, 9] scale into N_LEVELS equal slices, derived from
# the stored continuous ratings, so switching level count needs no
# re-extraction. But 2 is the default because it is what performs.
N_LEVELS = 2
RATING_MIN = 1.0
RATING_MAX = 9.0
LEVEL_SCHEME = "equal_width"        # only equal_width is implemented (for N_LEVELS > 2)

# --------------------------------------------------------------------------- #
# Splits
# --------------------------------------------------------------------------- #
# "repo"    : every 4th window -> test. This is BuildDataset.py's `i % 4 == 0`.
#             Adjacent windows overlap 93.75% (2 s window, 0.125 s step), so each
#             test window shares ~75% of its samples with training windows from
#             the same trial and subject. This is the split behind the paper's
#             92-94%. Reproduced for comparison, not to be reported as honest.
# "trial"   : whole trials (videos) held out. No window from a test trial ever
#             appears in training. Same subjects on both sides.
# "subject" : whole subjects held out. Generalisation to an unseen viewer -- the
#             realistic deployment condition for ad testing.
SPLIT_MODES = ("repo", "trial", "subject")
DEFAULT_SPLIT = "repo"

TEST_FRACTION = 0.25
RANDOM_SEED = 42

# Subjects reserved for the test set under SPLIT_MODE="subject" (8/32 = 25%).
# Fixed rather than random so results are comparable across runs.
HELD_OUT_SUBJECTS = (3, 8, 13, 18, 22, 26, 29, 32)

# Trials reserved for the test set under SPLIT_MODE="trial" (10/40 = 25%).
HELD_OUT_TRIALS = (2, 6, 10, 14, 18, 21, 25, 29, 33, 37)

# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
EPOCHS = 200                 # repo value
BATCH_SIZE = 256             # repo value
LEARNING_RATE = 1e-3         # Keras Adam default, matches repo's optimizer="adam"

# --------------------------------------------------------------------------- #
# TabICL (in-context tabular learner) -- the benchmark's cross-split winner for
# Valence. It is an in-context model, so its attention tensors grow with the
# support set: the training set MUST be capped. We fit on a stratified subsample
# of at most TABICL_MAX_TRAIN_SAMPLES, then predict on ALL test windows in
# batches (unlike the benchmark, which also caps the test set -- we need every
# window scored so the Gap Report can aggregate every ad).
TABICL_USE_CUDA = True
TABICL_MAX_TRAIN_SAMPLES = 10_000
TABICL_PREDICT_BATCH = 2_000

# --------------------------------------------------------------------------- #
# LLM advisor (Stage 6) -- local Ollama
# --------------------------------------------------------------------------- #
# The advisor takes the name/host as config, not a hardcoded dependency. Start
# the server with `ollama serve` and pull a chat model, e.g. `ollama pull llama3.1`.
OLLAMA_HOST = "http://localhost:11434"
OLLAMA_MODEL = "llama3.1"
OLLAMA_TEMPERATURE = 0.4

VIDEO_LIST_XLSX = METADATA_PATH / "video_list.xlsx"

# --------------------------------------------------------------------------- #
# Derived helpers
# --------------------------------------------------------------------------- #
def windows_per_trial(
    window_size: int = WINDOW_SIZE,
    step_size: int = STEP_SIZE,
    n_samples: int = N_SAMPLES_PER_TRIAL,
    drop_baseline: bool = DROP_BASELINE,
) -> int:
    """Number of windows the extractor produces for one trial.

    Replicates the reference loop `while start + window_size < data.shape[1]`
    exactly -- note the strict `<`, which drops the one window that would end
    precisely on the last sample. With the repo defaults this yields 488.
    """
    start = BASELINE_SAMPLES if drop_baseline else 0
    count = 0
    while start + window_size < n_samples:
        count += 1
        start += step_size
    return count


WINDOWS_PER_TRIAL = windows_per_trial()          # 488 with repo defaults


def subject_id_to_filename(subject_id: int) -> str:
    """1 -> 's01.dat'"""
    return f"s{subject_id:02d}.dat"


def describe() -> str:
    """Human-readable summary of the active configuration."""
    total = N_SUBJECTS * N_TRIALS * WINDOWS_PER_TRIAL
    return "\n".join([
        "=" * 62,
        " PIPELINE CONFIGURATION",
        "=" * 62,
        f" raw data          : {RAW_DATA_PATH}",
        f" sample rate       : {SAMPLE_RATE} Hz",
        f" window            : {WINDOW_SIZE} samples ({WINDOW_SIZE / SAMPLE_RATE:.2f} s)",
        f" step              : {STEP_SIZE} samples ({STEP_SIZE / SAMPLE_RATE:.3f} s)",
        f" overlap           : {100 * (1 - STEP_SIZE / WINDOW_SIZE):.2f}%",
        f" drop baseline     : {DROP_BASELINE}",
        f" windows / trial   : {WINDOWS_PER_TRIAL}",
        f" channels x bands  : {N_CHANNELS} x {N_BANDS} = {N_FEATURES} features",
        f" bands             : {', '.join(f'{n}({BAND_EDGES[i]}-{BAND_EDGES[i + 1]}Hz)' for i, n in enumerate(BAND_NAMES))}",
        f" binarisation      : {BINARISATION} (threshold {BINARY_THRESHOLD})",
        f" total windows     : {total:,}",
        "=" * 62,
    ])


if __name__ == "__main__":
    print(describe())
