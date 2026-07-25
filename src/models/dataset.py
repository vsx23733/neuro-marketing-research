"""
Stage 3 -- turn an assembled split into tensors the LSTM can consume.

This is the corrected counterpart of ``LSTMModel/PrepareDataset.py``. Three
substantive fixes over the reference, all of which change reported numbers:

1.  **Label swap (correctness bug).**
    ``PreProcessing/FFT.py`` stores ``subject["labels"][i][:2]``, and DEAP's
    column order is ``[Valence, Arousal, Dominance, Liking]`` -- so column 0 is
    Valence and column 1 is Arousal. The reference then reads them back as::

        y_train_arousal = np.ravel(y_train[:, [0]])   # actually Valence
        y_train_valence = np.ravel(y_train[:, [1]])   # actually Arousal

    The two axes are exchanged. The published "92.17% Arousal / 94.46% Valence"
    are therefore mislabelled and should read 92.17% *Valence* / 94.46%
    *Arousal*. We address columns by name via ``config.LABEL_INDEX``.

2.  **Scaler refit on test (leakage).**
    The reference calls ``scaler.fit_transform(x_test)``, fitting a second,
    independent scaler on the test set. We fit once on train and ``transform``
    the test set.

3.  **Class balance is reported, not assumed.**
    A fixed threshold of 5 on DEAP's 1-9 scale does not give balanced classes.
    ``describe_balance`` prints the majority-class rate so accuracy can be read
    against the right baseline rather than against 50%.

The reference's ``normalize()`` -> ``StandardScaler()`` chain is preserved (row
L2 normalisation followed by per-feature standardisation). It is unusual, but
it is what the architecture was tuned against; ``l2_normalize=False`` disables
the first step if you want to test its effect.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
from sklearn.preprocessing import StandardScaler, normalize

from ..config import (
    DATASET_PATH, LABEL_INDEX, N_LEVELS, RATING_MAX, RATING_MIN, TARGETS,
)
from ..preprocessing.build_dataset import load_split, load_split_info

# Column order inside the saved binary label arrays (see build_dataset.py).
LABEL_COLUMNS = ["Valence", "Arousal"]
LABEL_COLUMN_INDEX = {name: i for i, name in enumerate(LABEL_COLUMNS)}

# Column index of each axis's CONTINUOUS rating inside the meta array
# (meta columns: subject_id, trial_id, window_id, Valence, Arousal, Dominance, Liking).
META_CONT_INDEX = {"Valence": 3, "Arousal": 4}


def discretise_equal_width(
    ratings: np.ndarray, n_levels: int = N_LEVELS,
    lo: float = RATING_MIN, hi: float = RATING_MAX,
) -> np.ndarray:
    """Continuous 1..9 ratings -> integer level in ``0 .. n_levels-1``.

    Equal-width bins over ``[lo, hi]``: level = floor((r - lo) / (hi - lo) * n).
    The top edge maps into the last bin rather than overflowing. Ratings that
    stray slightly outside [lo, hi] are clipped, so no window is ever unlabelled.

    n_levels=2 reproduces a fixed threshold at the midpoint (5.0), i.e. the
    reference's High/Low split.
    """
    if n_levels < 2:
        raise ValueError(f"n_levels must be >= 2, got {n_levels}")
    r = np.asarray(ratings, dtype=np.float64)
    frac = (r - lo) / (hi - lo)
    level = np.floor(frac * n_levels).astype(int)
    return np.clip(level, 0, n_levels - 1)


def level_edges(n_levels: int = N_LEVELS, lo: float = RATING_MIN, hi: float = RATING_MAX) -> np.ndarray:
    """The n_levels+1 bin edges, for display."""
    return np.linspace(lo, hi, n_levels + 1)


def binarise_from_continuous(
    ratings: np.ndarray,
    subject_ids: np.ndarray,
    mode: str = "fixed",
    threshold: float = 5.0,
) -> np.ndarray:
    """Continuous 1..9 ratings -> High(1)/Low(0).

    mode="fixed"           rating >= threshold (5). The reference encoding.
                           Heavily imbalanced on DEAP (~81% Low on Valence),
                           which lets a model win by always predicting Low.
    mode="subject_median"  rating >= that subject's OWN median. Each viewer is
                           split ~50/50 around their personal midpoint, which
                           removes the between-subject rating bias and the
                           majority-class shortcut. Leak-free: every subject's
                           threshold is computed only from that subject's own
                           labels, so it works identically on held-out subjects.
    """
    r = np.asarray(ratings, dtype=np.float64)
    if mode == "fixed":
        return (r >= threshold).astype(int)
    if mode == "subject_median":
        out = np.zeros(len(r), dtype=int)
        subj = np.asarray(subject_ids)
        for s in np.unique(subj):
            m = subj == s
            out[m] = (r[m] >= np.median(r[m])).astype(int)
        return out
    raise ValueError(f"Unknown binary mode {mode!r}; use 'fixed' or 'subject_median'.")


@dataclass
class PreparedData:
    """Everything the training loop needs, plus what evaluation needs afterwards."""
    x_train: np.ndarray          # (n, 160, 1) float32
    y_train: np.ndarray          # (n, 2)      one-hot
    x_test: np.ndarray
    y_test: np.ndarray
    scaler: StandardScaler
    target: str                  # "Valence" or "Arousal"
    split_mode: str
    n_levels: int = 2
    meta_train: Optional[np.ndarray] = None
    meta_test: Optional[np.ndarray] = None

    @property
    def n_classes(self) -> int:
        return self.n_levels

    @property
    def input_shape(self) -> Tuple[int, int]:
        return self.x_train.shape[1], self.x_train.shape[2]

    @property
    def y_train_int(self) -> np.ndarray:
        return self.y_train.argmax(axis=1)

    @property
    def y_test_int(self) -> np.ndarray:
        return self.y_test.argmax(axis=1)


def to_categorical(y: np.ndarray, n_classes: int = 2) -> np.ndarray:
    """One-hot encode an integer label vector, without importing Keras."""
    y = np.asarray(y, dtype=np.int64).ravel()
    out = np.zeros((y.size, n_classes), dtype=np.float32)
    out[np.arange(y.size), y] = 1.0
    return out


def describe_balance(
    y_train: np.ndarray, y_test: np.ndarray, target: str, n_levels: int = 2,
) -> str:
    """Class distribution + majority-class baseline -- the bar accuracy must clear.

    Generalised to any number of levels: reports the per-level counts and the
    majority-class rate (predicting the single most frequent level). At 9 levels
    on DEAP this baseline is what a naive model gets for free, and is the honest
    reference point -- not 1/n_levels.
    """
    tr = np.bincount(np.asarray(y_train, int).ravel(), minlength=n_levels)
    te = np.bincount(np.asarray(y_test, int).ravel(), minlength=n_levels)
    base_tr = tr.max() / max(tr.sum(), 1)
    base_te = te.max() / max(te.sum(), 1)
    tr_pct = " ".join(f"{100 * c / max(tr.sum(), 1):.0f}" for c in tr)
    te_pct = " ".join(f"{100 * c / max(te.sum(), 1):.0f}" for c in te)
    return (
        f"  {target}: {n_levels} levels, train class % [{tr_pct}]\n"
        f"  {target}: {n_levels} levels, test  class % [{te_pct}]\n"
        f"  {target}: majority-class baseline  train {base_tr:.1%}  test {base_te:.1%}"
        f"  <- beat this, not {1 / n_levels:.0%}"
    )


def prepare_dataset(
    target: str = "Valence",
    split_mode: str = "repo",
    n_levels: int = N_LEVELS,
    binary_mode: str = "fixed",
    base: Path = DATASET_PATH,
    l2_normalize: bool = True,
    with_meta: bool = False,
    subsample: Optional[int] = None,
    seed: int = 42,
    verbose: bool = True,
) -> PreparedData:
    """Load a split and prepare it for one affective axis, as an ``n_levels``-class task.

    Parameters
    ----------
    target
        ``"Valence"`` or ``"Arousal"``. Selected by name, never by column index.
    split_mode
        ``"repo"``, ``"trial"`` or ``"subject"`` -- see build_dataset.py.
    n_levels
        Number of discrete classes. 2 = the reference's High/Low binary task,
        taken from the stored binary labels. >2 = equal-width bins of the [1, 9]
        scale, derived here from the continuous ratings carried in ``meta`` --
        so switching level count needs no re-extraction or rebuild.
    l2_normalize
        Apply the reference's row-wise L2 normalisation before standardisation.
    subsample
        If set, randomly keep at most this many training windows (smoke tests).
    """
    if target not in TARGETS:
        raise ValueError(f"target must be one of {TARGETS}, got {target!r}")

    # Labels are derived from the continuous ratings carried in meta, so meta is
    # always needed. This lets binary use either a fixed threshold or a
    # per-subject median without any re-extraction.
    x_train, y_train_bin, meta_train, x_test, y_test_bin, meta_test = load_split(
        split_mode, base, mmap=True, with_meta=True
    )

    # --- build the integer target vector, addressing the axis BY NAME ---------
    mcol = META_CONT_INDEX[target]                             # continuous rating column
    if n_levels == 2:
        y_train_int = binarise_from_continuous(
            meta_train[:, mcol], meta_train[:, 0], binary_mode)
        y_test_int = binarise_from_continuous(
            meta_test[:, mcol], meta_test[:, 0], binary_mode)
    else:
        y_train_int = discretise_equal_width(meta_train[:, mcol], n_levels)
        y_test_int = discretise_equal_width(meta_test[:, mcol], n_levels)

    x_train = np.asarray(x_train, dtype=np.float32)
    x_test = np.asarray(x_test, dtype=np.float32)

    if subsample is not None and subsample < len(x_train):
        rng = np.random.default_rng(seed)
        keep = rng.choice(len(x_train), size=subsample, replace=False)
        keep.sort()
        x_train, y_train_int = x_train[keep], y_train_int[keep]
        if meta_train is not None:
            meta_train = meta_train[keep]

    if verbose:
        info = load_split_info(split_mode, base)
        print(f"\n  split '{split_mode}'  train {x_train.shape}  test {x_test.shape}  "
              f"({n_levels} levels)")
        if info.get("leakage_warning"):
            print(f"  !! {info['leakage_warning']}")
        print(describe_balance(y_train_int, y_test_int, target, n_levels))

    # --- scaling: fit on train only -----------------------------------------
    if l2_normalize:
        x_train = normalize(x_train)
        x_test = normalize(x_test)

    scaler = StandardScaler()
    x_train = scaler.fit_transform(x_train).astype(np.float32)
    x_test = scaler.transform(x_test).astype(np.float32)      # transform, NOT fit_transform

    x_train = x_train.reshape(x_train.shape[0], x_train.shape[1], 1)
    x_test = x_test.reshape(x_test.shape[0], x_test.shape[1], 1)

    return PreparedData(
        x_train=x_train,
        y_train=to_categorical(y_train_int, n_levels),
        x_test=x_test,
        y_test=to_categorical(y_test_int, n_levels),
        scaler=scaler,
        target=target,
        split_mode=split_mode,
        n_levels=n_levels,
        meta_train=meta_train if with_meta else None,
        meta_test=meta_test if with_meta else None,
    )


def compute_class_weight(y_int: np.ndarray, n_classes: int = 2) -> dict:
    """Inverse-frequency class weights over ``n_classes`` levels.

    Not used by default -- the reference trains unweighted. Useful at higher
    level counts, where equal-width bins on DEAP leave the extreme levels
    sparsely populated. Empty classes get weight 0 (they contribute no loss).
    """
    y_int = np.asarray(y_int).ravel()
    counts = np.bincount(y_int, minlength=n_classes).astype(np.float64)
    total = counts.sum()
    with np.errstate(divide="ignore"):
        w = np.where(counts > 0, total / (n_classes * counts), 0.0)
    return {int(i): float(w[i]) for i in range(n_classes)}
