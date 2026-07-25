"""Stage 1-2: raw DEAP signals -> band-power features -> assembled train/test sets."""

from .bandpower import bin_power, band_bin_indices
from .fft_features import (
    extract_all, extract_subject, extract_trial_features, load_raw_subject,
    load_subject_features, binarise,
)
from .build_dataset import build_dataset, make_test_mask, load_split

__all__ = [
    "bin_power", "band_bin_indices",
    "extract_all", "extract_subject", "extract_trial_features",
    "load_raw_subject", "load_subject_features", "binarise",
    "build_dataset", "make_test_mask", "load_split",
]
