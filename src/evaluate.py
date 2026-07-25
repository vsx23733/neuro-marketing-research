"""
Stage 4 -- evaluation, for any number of rating levels.

Reports accuracy against the majority-class baseline, not as a bare percentage:
at 9 equal-width levels on DEAP the classes are very imbalanced (the middle of
the scale dominates), so a constant predictor already scores well and 1/9 is
the wrong reference point. Alongside accuracy we give macro-F1, top-2/top-3
accuracy (informative when there are many ordered levels), and the confusion
matrix.

Also dumps the full per-window probability matrix. The Gap Report stage needs
P(true level) per window -- the probability the model assigned to the viewer's
actual level -- which requires the whole softmax vector, not just one column.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np

from .config import REPORTS_PATH


def majority_baseline(y_int: np.ndarray, n_classes: int) -> float:
    counts = np.bincount(np.asarray(y_int, int).ravel(), minlength=n_classes)
    return float(counts.max() / max(counts.sum(), 1))


def confusion(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> np.ndarray:
    """k x k counts, rows = true class, cols = predicted class."""
    y_true = np.asarray(y_true).ravel().astype(int)
    y_pred = np.asarray(y_pred).ravel().astype(int)
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(cm, (y_true, y_pred), 1)
    return cm


def _per_class_f1(cm: np.ndarray) -> np.ndarray:
    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    with np.errstate(divide="ignore", invalid="ignore"):
        prec = np.where(tp + fp > 0, tp / (tp + fp), 0.0)
        rec = np.where(tp + fn > 0, tp / (tp + fn), 0.0)
        f1 = np.where(prec + rec > 0, 2 * prec * rec / (prec + rec), 0.0)
    return f1


def _top_k_accuracy(y_true: np.ndarray, proba: np.ndarray, k: int) -> float:
    if proba.shape[1] <= k:
        return 1.0
    topk = np.argpartition(-proba, kth=k - 1, axis=1)[:, :k]
    return float(np.mean([yt in row for yt, row in zip(y_true, topk)]))


def classification_metrics(y_true: np.ndarray, proba: np.ndarray) -> dict:
    """Accuracy, macro-F1, per-class F1, majority baseline, top-k, confusion.

    ``proba`` is ``(n_samples, n_classes)``; the number of classes is read from
    it, so this works for 2 or 9 levels unchanged.
    """
    y_true = np.asarray(y_true).ravel().astype(int)
    proba = np.asarray(proba)
    n_classes = proba.shape[1]
    y_pred = proba.argmax(axis=1)

    cm = confusion(y_true, y_pred, n_classes)
    f1 = _per_class_f1(cm)
    acc = float((y_pred == y_true).mean())
    base = majority_baseline(y_true, n_classes)

    metrics = {
        "n_classes": int(n_classes),
        "accuracy": round(acc, 4),
        "majority_baseline": round(base, 4),
        "accuracy_over_baseline": round(acc - base, 4),
        "chance": round(1.0 / n_classes, 4),
        "macro_f1": round(float(f1.mean()), 4),
        "per_class_f1": [round(float(x), 4) for x in f1],
        "confusion_matrix": cm.tolist(),
        "n": int(len(y_true)),
        "n_classes_predicted": int(len(np.unique(y_pred))),
    }
    if n_classes > 2:
        metrics["top2_accuracy"] = round(_top_k_accuracy(y_true, proba, 2), 4)
        metrics["top3_accuracy"] = round(_top_k_accuracy(y_true, proba, 3), 4)
    else:  # keep the binary-friendly names for the reproduction case
        metrics["f1_low"] = round(float(f1[0]), 4)
        metrics["f1_high"] = round(float(f1[1]), 4)
    return metrics


def format_metrics(m: dict, target: str, split_mode: str) -> str:
    lines = [
        f"  target        : {target}",
        f"  split         : {split_mode}",
        f"  levels        : {m['n_classes']}",
        f"  n test        : {m['n']:,}",
        f"  accuracy      : {m['accuracy']:.4f}",
        f"  baseline      : {m['majority_baseline']:.4f}  (predict majority class)",
        f"  chance        : {m['chance']:.4f}  (1 / levels)",
        f"  lift          : {m['accuracy_over_baseline']:+.4f}",
        f"  macro F1      : {m['macro_f1']:.4f}",
    ]
    if "top2_accuracy" in m:
        lines.append(f"  top-2 / top-3 : {m['top2_accuracy']:.4f} / {m['top3_accuracy']:.4f}")
    if m["accuracy_over_baseline"] <= 0.01:
        lines.append("  !! at or below the majority-class baseline")
    if m["n_classes_predicted"] == 1:
        lines.append("  !! model collapsed to a single class")
    elif m["n_classes_predicted"] < m["n_classes"]:
        lines.append(f"  !! only {m['n_classes_predicted']}/{m['n_classes']} classes ever predicted "
                     "(sparse levels -- expected with equal-width bins on DEAP)")
    return "\n".join(lines)


def evaluate_predictions(
    proba: np.ndarray,
    prepared,
    save_probabilities: bool = True,
    reports_dir: Path = REPORTS_PATH,
    tag: Optional[str] = None,
) -> dict:
    """Score an already-computed probability matrix against the test labels.

    Takes probabilities, not a model, so this module imports numpy only and
    works for PyTorch, Keras or a scikit-learn baseline alike.

    ``proba`` is ``(n_samples, n_classes)``.
    """
    tag = tag or f"{prepared.target.lower()}_{prepared.split_mode}"
    proba = np.asarray(proba, dtype=np.float32)
    y_true = prepared.y_test_int.astype(np.int16)

    metrics = classification_metrics(y_true, proba)
    metrics["target"] = prepared.target
    metrics["split_mode"] = prepared.split_mode

    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / f"metrics_{tag}.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )

    if save_probabilities:
        # Full softmax matrix per window (float16 keeps it small), plus the
        # true level and window provenance. The Gap Report reads P(true level)
        # from this = proba[row, y_true[row]].
        payload = {
            "proba": proba.astype(np.float16),
            "y_true": y_true,
            "n_classes": np.int64(proba.shape[1]),
        }
        if prepared.meta_test is not None:
            payload["meta"] = prepared.meta_test
        np.savez_compressed(reports_dir / f"proba_{tag}.npz", **payload)

    print(format_metrics(metrics, prepared.target, prepared.split_mode))
    return metrics


def evaluate_model(
    model,
    prepared,
    save_probabilities: bool = True,
    reports_dir: Path = REPORTS_PATH,
    batch_size: int = 512,
    tag: Optional[str] = None,
    device=None,
) -> dict:
    """Convenience wrapper: run the model over the test set, then score it."""
    from .models.lstm import predict_proba

    proba = predict_proba(model, prepared.x_test, device=device, batch_size=batch_size)
    return evaluate_predictions(
        proba, prepared,
        save_probabilities=save_probabilities, reports_dir=reports_dir, tag=tag,
    )
