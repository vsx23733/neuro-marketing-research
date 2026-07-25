"""
Architecture and preprocessing regression tests.

    python -m pytest tests/ -v
    python tests/test_architecture.py          # also runs standalone

The parameter-count tests exist because the PyTorch port must stay faithful to
the published Keras architecture. PyTorch's LSTM carries a redundant second
bias vector per gate, so the counts cannot match exactly -- these tests pin the
difference to precisely that, so a real mistake in a layer size cannot hide
inside it.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import BAND_EDGES, N_FEATURES, SAMPLE_RATE, WINDOWS_PER_TRIAL
from src.preprocessing.bandpower import band_bin_indices, bin_power

KERAS_PUBLISHED_PARAMS = 786_610
EXPECTED_BIAS_SURPLUS = 2_688


# --------------------------------------------------------------------------- #
# Parameter counts, computed analytically (no torch needed)
# --------------------------------------------------------------------------- #
def _torch_lstm_params(inp: int, hid: int, bidirectional: bool = False) -> int:
    """W_ih + W_hh + b_ih + b_hh, per direction."""
    per_direction = 4 * hid * inp + 4 * hid * hid + 4 * hid + 4 * hid
    return per_direction * (2 if bidirectional else 1)


def _keras_lstm_params(inp: int, hid: int, bidirectional: bool = False) -> int:
    """Keras carries a single bias vector."""
    per_direction = 4 * ((inp + hid) * hid + hid)
    return per_direction * (2 if bidirectional else 1)


LAYERS = [(1, 128, True), (256, 256, False), (256, 64, False), (64, 64, False), (64, 32, False)]
DENSE = (32 * 16 + 16) + (16 * 2 + 2)


def test_keras_reference_matches_published_summary():
    total = sum(_keras_lstm_params(*layer) for layer in LAYERS) + DENSE
    assert total == KERAS_PUBLISHED_PARAMS


def test_bias_surplus_is_exactly_the_known_difference():
    torch_total = sum(_torch_lstm_params(*layer) for layer in LAYERS) + DENSE
    keras_total = sum(_keras_lstm_params(*layer) for layer in LAYERS) + DENSE
    assert torch_total - keras_total == EXPECTED_BIAS_SURPLUS


# --------------------------------------------------------------------------- #
# The same thing, against the real module.
#
# Only the torch-dependent tests are skipped when torch is missing -- a
# module-level importorskip would silently skip the analytic and preprocessing
# tests too, which is exactly the kind of false green we are trying to avoid.
# --------------------------------------------------------------------------- #
try:
    import torch
    HAS_TORCH = True
except ImportError:                                       # pragma: no cover
    torch = None
    HAS_TORCH = False

requires_torch = pytest.mark.skipif(not HAS_TORCH, reason="PyTorch not installed")


@requires_torch
def test_model_parameter_count_binary():
    from src.models.lstm import EXPECTED_TORCH_PARAMS, FFTLSTM, count_parameters

    assert count_parameters(FFTLSTM(n_classes=2)) == EXPECTED_TORCH_PARAMS
    assert EXPECTED_TORCH_PARAMS == KERAS_PUBLISHED_PARAMS + EXPECTED_BIAS_SURPLUS


@requires_torch
@pytest.mark.parametrize("n_classes", [2, 3, 5, 9])
def test_parameter_count_scales_with_head(n_classes):
    """Only the final Dense(16 -> n) head scales; everything else is fixed."""
    from src.models.lstm import FFTLSTM, count_parameters, expected_torch_params

    total = count_parameters(FFTLSTM(n_classes=n_classes))
    assert total == expected_torch_params(n_classes)
    # head is 16*n + n; base is the same for every n
    base = total - (16 * n_classes + n_classes)
    assert base == 789_264


@requires_torch
@pytest.mark.parametrize("n_classes", [2, 9])
def test_verify_architecture_passes(n_classes):
    from src.models.lstm import verify_architecture
    verify_architecture(n_classes=n_classes)


@requires_torch
def test_verify_architecture_catches_drift():
    """A wrong layer size must fail, not be absorbed into the head arithmetic."""
    from src.models.lstm import FFTLSTM, verify_architecture

    broken = FFTLSTM(n_classes=9)
    broken.lstm3 = torch.nn.LSTM(256, 128, batch_first=True)      # was 64
    with pytest.raises(AssertionError):
        verify_architecture(broken, n_classes=9)


@requires_torch
@pytest.mark.parametrize("n_classes", [2, 9])
def test_forward_shape(n_classes):
    from src.models.lstm import FFTLSTM

    model = FFTLSTM(n_classes=n_classes).eval()
    x = torch.randn(4, N_FEATURES, 1)
    with torch.no_grad():
        logits = model(x)
    assert logits.shape == (4, n_classes)
    assert torch.isfinite(logits).all()


@requires_torch
@pytest.mark.parametrize("n_classes", [2, 9])
def test_predict_proba_is_a_distribution(n_classes):
    from src.models.lstm import FFTLSTM, predict_proba

    model = FFTLSTM(n_classes=n_classes).eval()
    x = np.random.randn(16, N_FEATURES, 1).astype(np.float32)
    proba = predict_proba(model, x, device=torch.device("cpu"), batch_size=8)
    assert proba.shape == (16, n_classes)
    assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-5)
    assert (proba >= 0).all() and (proba <= 1).all()


# --------------------------------------------------------------------------- #
# Preprocessing regressions (no torch needed)
# --------------------------------------------------------------------------- #
def _pyeeg_bin_power_reference(X, Band, Fs):
    """Verbatim transcription of pyeeg 0.4.4 bin_power."""
    C = np.abs(np.fft.fft(X))
    Power = np.zeros(len(Band) - 1)
    for i in range(len(Band) - 1):
        F, NF = float(Band[i]), float(Band[i + 1])
        Power[i] = sum(C[int(np.floor(F / Fs * len(X))): int(np.floor(NF / Fs * len(X)))])
    return Power


def test_bin_power_matches_pyeeg():
    rng = np.random.default_rng(0)
    for _ in range(50):
        x = rng.normal(0, 50, 256)
        ref = _pyeeg_bin_power_reference(x, BAND_EDGES, SAMPLE_RATE)
        ours = bin_power(x, BAND_EDGES, SAMPLE_RATE)
        assert np.allclose(ref, ours, rtol=1e-12, atol=0)


def test_band_bin_indices_match_reference_convention():
    # 256-sample window at 128 Hz -> bin index = Hz * 2
    assert band_bin_indices(BAND_EDGES, 256, SAMPLE_RATE) == [
        (8, 16), (16, 24), (24, 32), (32, 50), (50, 90)
    ]


def test_shapes_match_published_tensor():
    assert WINDOWS_PER_TRIAL == 488
    assert N_FEATURES == 160
    assert 32 * 40 * WINDOWS_PER_TRIAL == 624_640


# --------------------------------------------------------------------------- #
# Discretisation of the 1-9 scale (no torch needed)
# --------------------------------------------------------------------------- #
def test_discretise_range_and_bounds():
    from src.models.dataset import discretise_equal_width

    r = np.array([1.0, 1.29, 5.0, 8.15, 9.0])
    lv = discretise_equal_width(r, n_levels=9)
    assert lv.min() >= 0 and lv.max() <= 8
    assert lv[0] == 0          # bottom of scale -> level 0
    assert lv[-1] == 8         # top of scale -> last level (no overflow)


def test_discretise_two_levels_is_midpoint_split():
    from src.models.dataset import discretise_equal_width

    r = np.array([4.99, 5.0, 5.01])
    lv = discretise_equal_width(r, n_levels=2)
    assert lv.tolist() == [0, 1, 1]          # split at 5.0, matching threshold=5


def test_gap_formula_matches_axel_example():
    """true level 8, P(8)=0.05 -> gap 0.95. The argmax is irrelevant."""
    from src.bridge.gap import _p_target_level

    proba = np.zeros((1, 9))
    proba[0, 8] = 0.05
    proba[0, 7] = 0.60          # argmax elsewhere -- must not matter
    proba[0] += (1 - proba[0].sum()) / 9
    p_true = _p_target_level(proba, np.array([8]))
    gap = 1 - p_true[0]
    assert abs(p_true[0] - (0.05 + (1 - 0.65) / 9)) < 1e-9
    assert gap > 0.9


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
