"""
Alternative architectures to the reference LSTM.

The 160-dimensional feature vector is 32 electrodes x 5 bands measured over one
2-second window -- a *feature vector*, not a time series. Feeding it to a deep
LSTM as "160 timesteps of 1 feature" (what the reference does) is an awkward fit
and, on a leak-free split, the deep recurrent stack fails to even fit the
training set for the harder Valence axis.

These two nets treat the 160 numbers as what they are:

* ``MLP``   -- a plain feed-forward net over the flat 160-vector. The natural
              baseline for a feature vector; trains fast and actually fits.
* ``CNN1D`` -- a 1-D conv that respects the (band, electrode) structure: the 5
              bands become input channels, the 32 electrodes the spatial axis,
              so filters look for patterns across electrodes within/among bands.

Both take input shaped ``(batch, 160, 1)`` -- identical to the LSTM -- so the
training loop, ``predict_proba`` and the checkpoint format are unchanged. Both
expose a ``dropout`` argument with the same meaning as the LSTM's.
"""

from __future__ import annotations

from typing import Sequence

import torch
from torch import nn

from ..config import N_BANDS, N_CHANNELS, N_FEATURES


class MLP(nn.Module):
    """Feed-forward classifier over the flat 160-feature vector."""

    def __init__(
        self,
        in_features: int = N_FEATURES,
        n_classes: int = 2,
        hidden: Sequence[int] = (256, 128, 64),
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        prev = in_features
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, n_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.reshape(x.size(0), -1)            # (B, 160, 1) -> (B, 160)
        return self.net(x)


class CNN1D(nn.Module):
    """1-D CNN over the (band, electrode) structure of the feature vector.

    The flat vector is channel-major -- ``[ch0_b0..ch0_b4, ch1_b0..]`` -- so it
    reshapes to ``(electrodes=32, bands=5)`` and transposes to ``(bands=5,
    electrodes=32)``: 5 input channels, length-32 spatial axis over electrodes.
    """

    def __init__(
        self,
        n_classes: int = 2,
        dropout: float = 0.3,
        n_channels: int = N_CHANNELS,
        n_bands: int = N_BANDS,
        widths: Sequence[int] = (32, 64),
    ) -> None:
        super().__init__()
        self.n_channels = n_channels
        self.n_bands = n_bands

        conv: list[nn.Module] = []
        prev = n_bands
        for w in widths:
            conv += [
                nn.Conv1d(prev, w, kernel_size=3, padding=1),
                nn.BatchNorm1d(w), nn.ReLU(), nn.Dropout(dropout),
            ]
            prev = w
        conv.append(nn.AdaptiveAvgPool1d(1))
        self.conv = nn.Sequential(*conv)
        self.fc = nn.Linear(prev, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = x.size(0)
        x = x.reshape(b, self.n_channels, self.n_bands).transpose(1, 2)   # (B, 5, 32)
        x = self.conv(x).squeeze(-1)                                       # (B, prev)
        return self.fc(x)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
