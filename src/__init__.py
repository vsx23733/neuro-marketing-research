"""
EEG emotion-recognition pipeline (DEAP -> Valence / Arousal classifiers).

Front half of the AI-CLINIC project: preprocessing, FFT band-power feature
extraction, and two binary LSTM classifiers (one per affective axis).

Adapted from Mozartuss/DEAP-Emotion-Recognition (Balic, Kleybolte & Maertin,
2022, doi:10.1007/978-3-031-05409-9_23). See DEVIATIONS.md for the list of
corrections applied to the reference implementation.
"""

__version__ = "0.1.0"
