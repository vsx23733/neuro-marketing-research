"""
The reference LSTM architecture, in PyTorch.

Ported layer-for-layer from ``LSTMModel/Model.py`` in
Mozartuss/DEAP-Emotion-Recognition (itself a modified Acharya et al. 2021
network). PyTorch rather than TensorFlow for one practical reason: TensorFlow
dropped native-Windows GPU support after 2.10, while PyTorch ships CUDA wheels
for Windows. See DEVIATIONS.md section 5.

A note on the input shape, because it surprises people reading the code: the
160-dimensional feature vector is fed as a *sequence of 160 timesteps with one
feature each*. Those 160 numbers are 32 electrodes x 5 bands measured over the
same 2-second window -- they are not a time series, and the order the LSTM
walks along is channel-major electrode order, which carries no temporal
meaning. This is what the published architecture does and we reproduce it, but
it is the main reason the model is far larger and slower than the task needs.

Parameter count
---------------
789,298 here vs 786,610 in Keras. The 2,688 difference is entirely structural
and not a porting error: ``torch.nn.LSTM`` carries two bias vectors per gate
(``b_ih`` and ``b_hh``) where Keras carries one. Their sum plays exactly the
role of Keras's single bias, so the two networks are functionally equivalent --
PyTorch's is simply redundantly parameterised. The difference is
``4 * hidden_size`` per LSTM direction:

    bi-LSTM(1 -> 128)   2 x 512  = 1024
    LSTM(256 -> 256)              1024
    LSTM(256 -> 64)                256
    LSTM(64  -> 64)                256
    LSTM(64  -> 32)                128
                                 ------
                                  2688

``verify_architecture()`` asserts this exactly, so a genuine mistake in layer
sizes would be caught rather than absorbed into the discrepancy.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import torch
from torch import nn

from ..config import N_FEATURES

# Keras reference (2-class), from the published model summary.
KERAS_REFERENCE_PARAMS = 786_610
# Redundant second bias vectors in torch.nn.LSTM, see module docstring.
EXPECTED_BIAS_SURPLUS = 2_688
EXPECTED_TORCH_PARAMS = KERAS_REFERENCE_PARAMS + EXPECTED_BIAS_SURPLUS      # 789,298 @ 2 classes

# Everything except the final Dense(16 -> n_classes) layer is fixed. The head
# adds (16 * n_classes + n_classes) = 17 * n_classes parameters.
_PARAMS_WITHOUT_HEAD = EXPECTED_TORCH_PARAMS - (16 * 2 + 2)                 # 789,264


def expected_torch_params(n_classes: int) -> int:
    """Total parameter count for a given number of output classes."""
    return _PARAMS_WITHOUT_HEAD + (16 * n_classes + n_classes)


class FFTLSTM(nn.Module):
    """Bidirectional-then-stacked LSTM classifier, 2-class output.

    Emits raw logits. Pair with ``nn.CrossEntropyLoss`` (which applies the
    log-softmax internally); the reference's explicit softmax + categorical
    cross-entropy is mathematically the same but less numerically stable.
    Use :func:`predict_proba` when you need probabilities.
    """

    # Reference dropout rates, layer by layer (Mozartuss/Model.py).
    REFERENCE_DROPOUT = (0.6, 0.6, 0.6, 0.4, 0.4)

    def __init__(
        self, input_features: int = 1, n_classes: int = 2,
        dropout: Optional[float] = None,
    ) -> None:
        """``dropout``: if None, use the reference rates (0.6/0.6/0.6/0.4/0.4).
        If a float, use that single rate for all five dropout layers. The
        reference rates are extreme for a 5-layer recurrent stack and prevent
        the model from learning on a leak-free split; ~0.2-0.3 is a sane start.
        Dropout carries no parameters, so this never changes the param count.
        """
        super().__init__()
        d = list(self.REFERENCE_DROPOUT) if dropout is None else [dropout] * 5

        # Keras: Bidirectional(LSTM(128, return_sequences=True)) -> (B, T, 256)
        self.lstm1 = nn.LSTM(input_features, 128, batch_first=True, bidirectional=True)
        self.drop1 = nn.Dropout(d[0])

        self.lstm2 = nn.LSTM(256, 256, batch_first=True)
        self.drop2 = nn.Dropout(d[1])

        self.lstm3 = nn.LSTM(256, 64, batch_first=True)
        self.drop3 = nn.Dropout(d[2])

        self.lstm4 = nn.LSTM(64, 64, batch_first=True)
        self.drop4 = nn.Dropout(d[3])

        # Keras: LSTM(32) with return_sequences=False -> take the final step.
        self.lstm5 = nn.LSTM(64, 32, batch_first=True)
        self.drop5 = nn.Dropout(d[4])

        self.fc1 = nn.Linear(32, 16)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(16, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, timesteps, features) -> logits (batch, n_classes)."""
        x, _ = self.lstm1(x)
        x = self.drop1(x)
        x, _ = self.lstm2(x)
        x = self.drop2(x)
        x, _ = self.lstm3(x)
        x = self.drop3(x)
        x, _ = self.lstm4(x)
        x = self.drop4(x)
        x, _ = self.lstm5(x)
        x = x[:, -1, :]                     # last timestep == Keras return_sequences=False
        x = self.drop5(x)
        x = self.relu(self.fc1(x))
        return self.fc2(x)


ARCHITECTURES = ("lstm", "mlp", "cnn")


def build_model(
    input_shape: Tuple[int, int] = (N_FEATURES, 1),
    n_classes: int = 2,
    arch: str = "lstm",
    dropout: Optional[float] = None,
    device: Optional[torch.device] = None,
    summary: bool = True,
) -> nn.Module:
    """Build a model and move it to ``device`` (auto-selects CUDA if present).

    ``arch``:
      "lstm" -- the reference bidirectional-LSTM stack (default).
      "mlp"  -- feed-forward over the flat 160-vector (see models/nets.py).
      "cnn"  -- 1-D CNN over the (band, electrode) structure.

    The LSTM ignores ``dropout=None`` -> reference rates; MLP/CNN default to 0.3.
    """
    n_features = input_shape[1]
    if arch == "lstm":
        model: nn.Module = FFTLSTM(input_features=n_features, n_classes=n_classes, dropout=dropout)
    elif arch == "mlp":
        from .nets import MLP
        model = MLP(in_features=input_shape[0] * n_features, n_classes=n_classes,
                    dropout=0.3 if dropout is None else dropout)
    elif arch == "cnn":
        from .nets import CNN1D
        model = CNN1D(n_classes=n_classes, dropout=0.3 if dropout is None else dropout)
    else:
        raise ValueError(f"Unknown arch {arch!r}; expected one of {ARCHITECTURES}")

    device = device or default_device()
    model = model.to(device)
    if summary:
        n = count_parameters(model)
        if arch == "lstm":
            print(model_summary(model, input_shape))
        else:
            print(f"  arch={arch}  parameters={n:,}")
    return model


def default_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def count_parameters(model: nn.Module, trainable_only: bool = True) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)


def model_summary(model: nn.Module, input_shape: Tuple[int, int]) -> str:
    lines = [
        "-" * 66,
        f" FFTLSTM   input (batch, {input_shape[0]}, {input_shape[1]})",
        "-" * 66,
    ]
    for name, module in model.named_children():
        n = sum(p.numel() for p in module.parameters())
        if n or isinstance(module, (nn.Dropout, nn.ReLU)):
            lines.append(f"  {name:<8} {module.__class__.__name__:<10} {n:>10,} params")
    total = count_parameters(model)
    lines += ["-" * 66, f"  total {total:>50,}"]
    if total == EXPECTED_TORCH_PARAMS:                    # 2-class: compare to paper
        lines.append(
            f"  keras reference {KERAS_REFERENCE_PARAMS:>40,}  "
            f"(+{EXPECTED_BIAS_SURPLUS:,} redundant torch biases)"
        )
    lines.append("-" * 66)
    return "\n".join(lines)


def verify_architecture(model: Optional[nn.Module] = None, n_classes: int = 2) -> int:
    """Assert the port matches the published architecture. Returns the count.

    Guards against silent layer-size mistakes: only the final Dense head scales
    with ``n_classes``, and only the known double-bias surplus separates us from
    the Keras reference. Anything else is a real error.
    """
    model = model if model is not None else FFTLSTM(n_classes=n_classes)
    total = count_parameters(model)
    expected = expected_torch_params(n_classes)
    if total != expected:
        raise AssertionError(
            f"Architecture mismatch: {total:,} parameters, expected "
            f"{expected:,} for {n_classes} classes "
            f"(base {_PARAMS_WITHOUT_HEAD:,} + head {16 * n_classes + n_classes:,}). "
            "A layer size has drifted from the reference."
        )
    return total


@torch.no_grad()
def predict_proba(
    model: nn.Module,
    x: np.ndarray,
    device: Optional[torch.device] = None,
    batch_size: int = 512,
) -> np.ndarray:
    """Softmax probabilities, shape ``(n, n_classes)``.

    Column 1 is P(High) -- the quantity the downstream Gap Report consumes.
    """
    device = device or default_device()
    model.eval().to(device)
    out = []
    for start in range(0, len(x), batch_size):
        batch = torch.from_numpy(np.ascontiguousarray(x[start:start + batch_size]))
        logits = model(batch.to(device, non_blocking=True).float())
        out.append(torch.softmax(logits, dim=1).cpu().numpy())
    return np.concatenate(out, axis=0).astype(np.float32)


def model_extension() -> str:
    """Checkpoint file extension. PyTorch convention."""
    return ".pt"
