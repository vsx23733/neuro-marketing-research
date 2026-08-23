"""
Non-gradient, scikit-learn-style classifiers for the pipeline.

Currently: TabICL (tabular in-context learner), the benchmark's cross-split
winner for Valence. TabICL exposes the standard ``fit`` / ``predict_proba``
interface, so it slots in wherever a probability output is needed -- but it is an
in-context model, so the support (training) set must be capped, and prediction is
batched.

Install:  pip install tabicl
(A GPU is strongly recommended; it falls back to CPU.)
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from ..config import TABICL_MAX_TRAIN_SAMPLES, TABICL_PREDICT_BATCH, TABICL_USE_CUDA


def build_tabicl(seed: int = 42):
    """Construct a TabICLClassifier with the benchmark's settings.

    Imported lazily so the rest of the pipeline does not require `tabicl`.
    """
    try:
        import torch
        from tabicl import TabICLClassifier
    except ImportError as e:  # pragma: no cover
        raise ImportError(
            "TabICL is not installed. Run `pip install tabicl` (a CUDA GPU is "
            "recommended). It is only needed for --arch tabicl."
        ) from e

    device = "cuda" if (TABICL_USE_CUDA and torch.cuda.is_available()) else "cpu"
    return TabICLClassifier(
        device=device,
        use_amp="auto",
        offload_mode="auto",
        kv_cache=True,
        batch_size=4,
        random_state=seed,
    )


def stratified_subsample(y: np.ndarray, max_n: int, seed: int = 42) -> np.ndarray:
    """Indices of a class-balanced subsample of size <= max_n. Preserves class ratio."""
    y = np.asarray(y).ravel()
    if max_n is None or len(y) <= max_n:
        return np.arange(len(y))
    rng = np.random.default_rng(seed)
    classes, counts = np.unique(y, return_counts=True)
    take = np.floor(max_n * counts / counts.sum()).astype(int)
    take = np.maximum(take, 1)
    idx = []
    for c, k in zip(classes, take):
        pool = np.where(y == c)[0]
        idx.append(rng.choice(pool, size=min(k, len(pool)), replace=False))
    out = np.concatenate(idx)
    rng.shuffle(out)
    return np.sort(out[:max_n])


def predict_proba_batched(model, X: np.ndarray, batch: int = TABICL_PREDICT_BATCH) -> np.ndarray:
    """predict_proba over all of X in chunks (TabICL memory grows with test size).

    Guarantees a probability for EVERY row, so the Gap Report can score every ad.
    """
    X = np.ascontiguousarray(X)
    parts = [model.predict_proba(X[i:i + batch]) for i in range(0, len(X), batch)]
    return np.concatenate(parts, axis=0).astype(np.float32)


def fit_tabicl(
    x_train: np.ndarray,
    y_train: np.ndarray,
    max_train: int = TABICL_MAX_TRAIN_SAMPLES,
    seed: int = 42,
    verbose: bool = True,
):
    """Fit TabICL on a stratified cap of the training set. Returns the model."""
    idx = stratified_subsample(y_train, max_train, seed)
    if verbose:
        print(f"  TabICL: fitting on {len(idx):,} / {len(y_train):,} windows "
              f"(stratified cap {max_train:,})")
    model = build_tabicl(seed)
    model.fit(x_train[idx], y_train[idx])
    return model
