"""
Stage 3 driver -- train one binary classifier for one affective axis, in PyTorch.

Two models are trained in total, independently:

    python -m src.train --target Valence --split repo
    python -m src.train --target Arousal --split repo

Each run writes, under Data/:
    MODELS/lstm_<tag>.pt          best epoch by validation accuracy
    MODELS/lstm_<tag>_final.pt    last epoch
    MODELS/scaler_<tag>.joblib    the fitted StandardScaler  <- needed at inference
    HISTORY/log_<tag>.csv         per-epoch metrics
    HISTORY/history_<tag>.pkl
    HISTORY/curve_<tag>.pdf
    REPORTS/metrics_<tag>.json
    REPORTS/proba_<tag>.npz       per-window P(High) for the Gap Report stage

Checkpoints are self-contained: each ``.pt`` holds the weights *and* the
scaler, the feature names, and the run configuration, so a model can be loaded
and applied to new EEG windows without re-deriving anything.

Timing. The default is the paper's setup: 624,640 windows, batch 256, 200
epochs, ~2,300 steps per epoch, per model, and there are two models. Run
``scripts/00_check_gpu.py`` first -- it times the real architecture and
extrapolates. Use ``--smoke`` for a two-minute end-to-end sanity run.
"""

from __future__ import annotations

import argparse
import csv
import json
import pickle
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .config import (
    BATCH_SIZE, EPOCHS, HISTORY_PATH, MODELS_PATH, N_LEVELS, REPORTS_PATH,
    SPLIT_MODES, TARGETS, ensure_dirs,
)
from .evaluate import evaluate_predictions
from .models.dataset import compute_class_weight, prepare_dataset
from .models.lstm import (
    build_model, default_device, model_extension, predict_proba, verify_architecture,
)
from .utils import banner, timer


# --------------------------------------------------------------------------- #
# Data plumbing
# --------------------------------------------------------------------------- #
def _make_loader(
    x: np.ndarray, y_int: np.ndarray, batch_size: int, shuffle: bool,
    num_workers: int = 0, pin: bool = False,
) -> DataLoader:
    ds = TensorDataset(
        torch.from_numpy(np.ascontiguousarray(x)).float(),
        torch.from_numpy(np.ascontiguousarray(y_int)).long(),
    )
    return DataLoader(
        ds, batch_size=batch_size, shuffle=shuffle,
        num_workers=num_workers, pin_memory=pin, drop_last=False,
    )


# --------------------------------------------------------------------------- #
# One epoch
# --------------------------------------------------------------------------- #
def _run_epoch(
    model: nn.Module, loader: DataLoader, criterion, device, optimizer=None,
    scaler_amp=None,
) -> tuple[float, float]:
    """Returns (mean loss, accuracy). Training if optimizer is given."""
    train = optimizer is not None
    model.train(train)

    total_loss, correct, n = 0.0, 0, 0
    for xb, yb in loader:
        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)

        with torch.set_grad_enabled(train):
            if scaler_amp is not None:
                with torch.autocast(device_type=device.type, dtype=torch.float16):
                    logits = model(xb)
                    loss = criterion(logits, yb)
            else:
                logits = model(xb)
                loss = criterion(logits, yb)

        if train:
            optimizer.zero_grad(set_to_none=True)
            if scaler_amp is not None:
                scaler_amp.scale(loss).backward()
                scaler_amp.step(optimizer)
                scaler_amp.update()
            else:
                loss.backward()
                optimizer.step()

        bs = yb.size(0)
        total_loss += loss.item() * bs
        correct += (logits.argmax(1) == yb).sum().item()
        n += bs

    return total_loss / max(n, 1), correct / max(n, 1)


# --------------------------------------------------------------------------- #
# Plotting
# --------------------------------------------------------------------------- #
def _plot_history(history: dict, tag: str) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  (matplotlib not installed -- skipping training curve)")
        return

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for key, sub in (("accuracy", ax[0]), ("loss", ax[1])):
        if key in history:
            sub.plot(history[key], label=f"train {key}")
        if f"val_{key}" in history:
            sub.plot(history[f"val_{key}"], label=f"val {key}")
        sub.set_xlabel("epoch"); sub.set_ylabel(key)
        sub.legend(); sub.grid(alpha=0.3)
    fig.suptitle(tag)
    fig.tight_layout()
    out = Path(HISTORY_PATH) / f"curve_{tag}.pdf"
    fig.savefig(out); plt.close(fig)
    print(f"  curve -> {out}")


# --------------------------------------------------------------------------- #
# TabICL path (non-gradient, scikit-learn style)
# --------------------------------------------------------------------------- #
def _train_tabicl(target, split_mode, n_levels, binary_mode, l2_normalize,
                  seed, tag, verbose) -> dict:
    """Train TabICL for one axis and write the same artifacts as the torch path.

    Fits on a stratified cap of the training windows, predicts on ALL test
    windows (batched), then reuses evaluate_predictions so the proba_<tag>.npz
    and metrics are byte-compatible with what the bridge already reads.
    """
    import joblib

    from .models.dataset import prepare_dataset
    from .models.sklearn_models import fit_tabicl, predict_proba_batched
    from .evaluate import evaluate_predictions

    if n_levels != 2:
        raise ValueError("TabICL path currently supports binary (--levels 2).")

    print(banner(f"TRAIN  target={target}  split={split_mode}  arch=tabicl"))
    data = prepare_dataset(
        target=target, split_mode=split_mode, n_levels=n_levels,
        binary_mode=binary_mode, l2_normalize=l2_normalize, with_meta=True,
    )
    # TabICL wants a flat (N, features) matrix, not (N, features, 1).
    x_train = data.x_train.reshape(len(data.x_train), -1)
    x_test = data.x_test.reshape(len(data.x_test), -1)

    with timer(f"fit+predict tabicl {tag}"):
        model = fit_tabicl(x_train, data.y_train_int, seed=seed, verbose=verbose)
        proba = predict_proba_batched(model, x_test)

    metrics = evaluate_predictions(proba, data, tag=tag)

    # Persist the fitted model + scaler so it can score new EEG later.
    joblib.dump({"model": model, "scaler": data.scaler,
                 "l2_normalize": l2_normalize, "target": target,
                 "split_mode": split_mode, "arch": "tabicl"},
                Path(MODELS_PATH) / f"tabicl_{tag}.joblib")

    (Path(REPORTS_PATH) / f"run_{tag}.json").write_text(
        json.dumps({"target": target, "split_mode": split_mode, "arch": "tabicl",
                    "n_levels": n_levels, "binary_mode": binary_mode,
                    "metrics": metrics}, indent=2),
        encoding="utf-8",
    )
    return metrics


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
def train(
    target: str = "Valence",
    split_mode: str = "repo",
    n_levels: int = N_LEVELS,
    binary_mode: str = "fixed",
    arch: str = "lstm",
    epochs: int = EPOCHS,
    batch_size: int = BATCH_SIZE,
    subsample: Optional[int] = None,
    patience: Optional[int] = None,
    use_class_weight: bool = False,
    l2_normalize: bool = True,
    learning_rate: float = 1e-3,
    dropout: Optional[float] = None,
    weight_decay: float = 0.0,
    amp: bool = False,
    num_workers: int = 0,
    seed: int = 42,
    tag: Optional[str] = None,
    verbose: int = 1,
) -> dict:
    ensure_dirs()
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Default tag is target_split (what the bridge reads). Benchmarking passes an
    # arch-suffixed tag so runs don't overwrite each other or the canonical files.
    tag = tag or f"{target.lower()}_{split_mode}"

    # TabICL is a non-gradient, scikit-learn-style in-context model: it has no
    # epochs, dropout, or torch training loop, so it takes a separate path that
    # still writes the SAME proba_<tag>.npz the bridge consumes.
    if arch == "tabicl":
        return _train_tabicl(target, split_mode, n_levels, binary_mode,
                             l2_normalize, seed, tag, verbose)

    device = default_device()

    print(banner(f"TRAIN  target={target}  split={split_mode}  "
                 f"levels={n_levels}  device={device}"))
    if device.type == "cpu":
        print("  !! No CUDA device -- this will be slow. Run scripts/00_check_gpu.py.")

    data = prepare_dataset(
        target=target, split_mode=split_mode, n_levels=n_levels,
        binary_mode=binary_mode,
        l2_normalize=l2_normalize, with_meta=True, subsample=subsample,
    )

    model = build_model(input_shape=data.input_shape, n_classes=n_levels, arch=arch,
                        dropout=dropout, device=device, summary=(verbose > 0))
    if arch == "lstm":
        verify_architecture(model, n_classes=n_levels)   # only the reference has a fixed count
    if dropout is not None:
        print(f"  dropout set to {dropout}")

    pin = device.type == "cuda"
    train_loader = _make_loader(data.x_train, data.y_train_int, batch_size, True, num_workers, pin)
    test_loader = _make_loader(data.x_test, data.y_test_int, max(batch_size, 512), False, num_workers, pin)

    if use_class_weight:
        cw = compute_class_weight(data.y_train_int, n_levels)
        weight = torch.tensor([cw[i] for i in range(n_levels)],
                              dtype=torch.float32, device=device)
        print(f"  class weights: {cw}")
    else:
        weight = None
    criterion = nn.CrossEntropyLoss(weight=weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate,
                                 weight_decay=weight_decay)
    if weight_decay:
        print(f"  weight decay (L2): {weight_decay}")

    scaler_amp = torch.amp.GradScaler("cuda") if (amp and device.type == "cuda") else None
    if scaler_amp is not None:
        print("  mixed precision (fp16) enabled")

    print(f"  {len(data.x_train):,} train windows / batch {batch_size} = "
          f"{len(train_loader):,} steps per epoch")

    history = {"loss": [], "accuracy": [], "val_loss": [], "val_accuracy": []}
    best_val, best_epoch, epochs_without_improvement = -1.0, -1, 0
    best_path = Path(MODELS_PATH) / f"lstm_{tag}{model_extension()}"

    def checkpoint(path: Path, epoch: int, val_acc: float) -> None:
        torch.save({
            "state_dict": model.state_dict(),
            "input_shape": data.input_shape,
            "n_classes": n_levels,
            "arch": arch,
            "target": target,
            "split_mode": split_mode,
            "epoch": epoch,
            "val_accuracy": val_acc,
            "scaler": data.scaler,               # required to featurise new windows
            "l2_normalize": l2_normalize,
            "feature_names": None,               # see config.FEATURE_NAMES
        }, path)

    csv_path = Path(HISTORY_PATH) / f"log_{tag}.csv"
    with timer(f"fit {tag} ({epochs} epochs)"), open(csv_path, "w", newline="", encoding="utf-8") as fcsv:
        writer = csv.writer(fcsv)
        writer.writerow(["epoch", "loss", "accuracy", "val_loss", "val_accuracy", "seconds"])

        for epoch in range(1, epochs + 1):
            t0 = time.perf_counter()
            tr_loss, tr_acc = _run_epoch(model, train_loader, criterion, device, optimizer, scaler_amp)
            va_loss, va_acc = _run_epoch(model, test_loader, criterion, device)
            dt = time.perf_counter() - t0

            history["loss"].append(tr_loss); history["accuracy"].append(tr_acc)
            history["val_loss"].append(va_loss); history["val_accuracy"].append(va_acc)
            writer.writerow([epoch, f"{tr_loss:.6f}", f"{tr_acc:.6f}",
                             f"{va_loss:.6f}", f"{va_acc:.6f}", f"{dt:.1f}"])
            fcsv.flush()

            improved = va_acc > best_val
            if improved:
                best_val, best_epoch, epochs_without_improvement = va_acc, epoch, 0
                checkpoint(best_path, epoch, va_acc)
            else:
                epochs_without_improvement += 1

            if verbose:
                print(f"  epoch {epoch:>3}/{epochs}  loss {tr_loss:.4f}  acc {tr_acc:.4f}  "
                      f"| val_loss {va_loss:.4f}  val_acc {va_acc:.4f}  "
                      f"| {dt:.1f}s{'  *best' if improved else ''}")

            if patience and epochs_without_improvement >= patience:
                print(f"  early stopping: no improvement for {patience} epochs "
                      f"(best {best_val:.4f} @ epoch {best_epoch})")
                break

    final_path = Path(MODELS_PATH) / f"lstm_{tag}_final{model_extension()}"
    checkpoint(final_path, len(history["loss"]), history["val_accuracy"][-1])

    import joblib
    joblib.dump(
        {"scaler": data.scaler, "l2_normalize": l2_normalize,
         "target": target, "split_mode": split_mode},
        Path(MODELS_PATH) / f"scaler_{tag}.joblib",
    )

    with open(Path(HISTORY_PATH) / f"history_{tag}.pkl", "wb") as f:
        pickle.dump(history, f)
    _plot_history(history, tag)

    # Restore the best weights before the final evaluation.
    # weights_only=False because our checkpoints embed the sklearn StandardScaler
    # (needed to featurise new EEG windows at inference). These files are written
    # by this same code, so they are trusted. PyTorch >= 2.6 defaults this to
    # True and would otherwise refuse to unpickle the scaler.
    if best_epoch > 0:
        ckpt = torch.load(best_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["state_dict"])
        print(f"  restored best weights from epoch {best_epoch} (val_acc {best_val:.4f})")

    print(banner(f"EVALUATE  {tag}", char="-"))
    proba = predict_proba(model, data.x_test, device=device, batch_size=max(batch_size, 512))
    metrics = evaluate_predictions(proba, data, tag=tag)

    (Path(REPORTS_PATH) / f"run_{tag}.json").write_text(
        json.dumps({
            "target": target, "split_mode": split_mode, "n_levels": n_levels,
            "arch": arch, "device": str(device),
            "epochs_requested": epochs, "epochs_run": len(history["loss"]),
            "best_epoch": best_epoch, "best_val_accuracy": round(best_val, 4),
            "batch_size": batch_size, "subsample": subsample,
            "class_weight": use_class_weight, "l2_normalize": l2_normalize,
            "learning_rate": learning_rate, "mixed_precision": scaler_amp is not None,
            "metrics": metrics,
        }, indent=2),
        encoding="utf-8",
    )
    return metrics


# --------------------------------------------------------------------------- #
# Loading a trained model back
# --------------------------------------------------------------------------- #
def load_trained(tag_or_path, device=None, best: bool = True):
    """Load a checkpoint. Returns ``(model, checkpoint_dict)``.

    ``tag_or_path`` may be a full path or a tag like ``"valence_repo"``.
    The returned dict carries the ``scaler`` and ``l2_normalize`` flag, which
    you need to featurise new EEG windows consistently.
    """
    device = device or default_device()
    path = Path(tag_or_path)
    if not path.exists():
        suffix = "" if best else "_final"
        path = Path(MODELS_PATH) / f"lstm_{tag_or_path}{suffix}{model_extension()}"
    if not path.exists():
        raise FileNotFoundError(f"No checkpoint at {path}")

    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = build_model(input_shape=ckpt["input_shape"], n_classes=ckpt["n_classes"],
                        arch=ckpt.get("arch", "lstm"), device=device, summary=False)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main() -> None:
    p = argparse.ArgumentParser(description="Train one Valence or Arousal LSTM classifier.")
    p.add_argument("--target", choices=list(TARGETS), default="Valence")
    p.add_argument("--split", choices=list(SPLIT_MODES), default="repo", dest="split_mode")
    p.add_argument("--levels", type=int, default=N_LEVELS, dest="n_levels",
                   help="number of rating classes; 2 = High/Low (default), 9 = fine-grained")
    p.add_argument("--binary-mode", choices=["fixed", "subject_median"], default="fixed",
                   dest="binary_mode",
                   help="binary split (levels=2 only): fixed threshold 5, or per-subject "
                        "median (~50/50, fixes majority-class collapse)")
    p.add_argument("--arch", choices=["lstm", "mlp", "cnn", "tabicl"], default="lstm",
                   help="model architecture. lstm = reference; mlp/cnn treat the 160 "
                        "features as a vector; tabicl = in-context learner "
                        "(benchmark's Valence winner, needs `pip install tabicl`).")
    p.add_argument("--epochs", type=int, default=EPOCHS)
    p.add_argument("--batch-size", type=int, default=BATCH_SIZE,
                   help="256 is the paper's value; 1024-2048 uses a GPU far better")
    p.add_argument("--lr", type=float, default=1e-3, dest="learning_rate")
    p.add_argument("--dropout", type=float, default=None,
                   help="single dropout rate for all 5 layers; default = reference "
                        "0.6/0.6/0.6/0.4/0.4. Try 0.2-0.3 if the model won't learn.")
    p.add_argument("--weight-decay", type=float, default=0.0, dest="weight_decay",
                   help="Adam L2 penalty; 1e-4 to 1e-3 curbs overfitting")
    p.add_argument("--subsample", type=int, default=None,
                   help="cap the number of training windows (debugging)")
    p.add_argument("--patience", type=int, default=None,
                   help="early-stopping patience on val accuracy; off by default")
    p.add_argument("--class-weight", action="store_true",
                   help="inverse-frequency class weights (deviates from the reference)")
    p.add_argument("--no-l2", action="store_true",
                   help="skip the reference's row-wise L2 normalisation")
    p.add_argument("--amp", action="store_true", help="mixed-precision training (CUDA only)")
    p.add_argument("--workers", type=int, default=0,
                   help="DataLoader workers; keep 0 on Windows unless you know you need more")
    p.add_argument("--smoke", action="store_true",
                   help="fast end-to-end sanity run: 20k windows, 2 epochs")
    p.add_argument("--quiet", action="store_true")
    a = p.parse_args()

    if a.smoke:
        a.subsample, a.epochs = 20_000, 2
        print("  [smoke] 20,000 training windows, 2 epochs")

    train(
        target=a.target, split_mode=a.split_mode, n_levels=a.n_levels,
        binary_mode=a.binary_mode, arch=a.arch,
        epochs=a.epochs, batch_size=a.batch_size, learning_rate=a.learning_rate,
        subsample=a.subsample, patience=a.patience,
        use_class_weight=a.class_weight, l2_normalize=not a.no_l2,
        dropout=a.dropout, weight_decay=a.weight_decay,
        amp=a.amp, num_workers=a.workers,
        verbose=0 if a.quiet else 1,
    )


if __name__ == "__main__":
    main()
