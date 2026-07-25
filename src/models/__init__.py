"""
Stage 3: LSTM classifiers for Valence and Arousal.

``build_model`` is exposed lazily so that importing the data-preparation half of
this package does not drag in PyTorch. Feature extraction, dataset assembly and
evaluation all work with numpy + scikit-learn alone; only training and
inference need torch.
"""

from .dataset import PreparedData, compute_class_weight, describe_balance, prepare_dataset

__all__ = [
    "PreparedData", "prepare_dataset", "describe_balance", "compute_class_weight",
    "build_model",
]


def __getattr__(name):
    if name == "build_model":
        from .lstm import build_model
        return build_model
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
