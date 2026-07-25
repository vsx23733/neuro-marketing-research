# Deviations from the reference implementation

Reference: [Mozartuss/DEAP-Emotion-Recognition](https://github.com/Mozartuss/DEAP-Emotion-Recognition)
— Balic, S., Kleybolte, L., & Märtin, C. (2022). *A Swarm Intelligence Approach:
Combination of Different EEG-Channel Optimization Techniques to Enhance Emotion
Recognition.* HCII 2022, pp. 303–317. doi:10.1007/978-3-031-05409-9_23

This file records every place where our implementation departs from that code,
and why. Anything not listed here is a faithful port.

---

## 1. Corrections (these change reported numbers)

### 1.1 Valence and Arousal were swapped — **correctness bug**

`PreProcessing/FFT.py` stores the first two label columns:

```python
labels = subject["labels"][i][:2]
```

DEAP's `labels` array has column order `[Valence, Arousal, Dominance, Liking]`,
so column 0 is **Valence** and column 1 is **Arousal**.
`LSTMModel/PrepareDataset.py` then reads them back the other way round:

```python
y_train_arousal = np.ravel(y_train[:, [0]])   # ← this is Valence
y_train_valence = np.ravel(y_train[:, [1]])   # ← this is Arousal
```

**Consequence.** Every accuracy in the reference README has its axis label
exchanged. The reported *"92.17% Arousal / 94.46% Valence"* should read
**92.17% Valence / 94.46% Arousal**. The same applies to the PCA, mRMR, PSO,
GWO and CS results.

**Our fix.** Axes are addressed by name through `config.LABEL_INDEX` and
`models/dataset.py::LABEL_COLUMN_INDEX`; no code indexes a label column by a
bare integer. `tests/` includes a regression check that the Valence and Arousal
target vectors are not identical.

*If you cite the paper's numbers, cite them with the axes corrected, and say
why.*

### 1.2 The scaler was refit on the test set — **leakage**

`LSTMModel/PrepareDataset.py`:

```python
scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)
x_test  = scaler.fit_transform(x_test)     # refits on test
```

The second call discards the training statistics and fits a fresh scaler on the
test set, so test features are standardised using information from the test set
itself.

**Our fix.** Fit once on train, `transform` the test set. Verified: after
scaling, train mean/std is 0.000/1.000 while test is 0.129/1.177 — the test set
is no longer forced to zero mean and unit variance, which is the expected
signature of a correctly applied scaler.

### 1.3 `pyeeg` dependency removed

The reference calls `pyeeg.bin_power` once per channel per window. `pyeeg` is
unmaintained and does not install cleanly on current Python.

**Our fix.** `src/preprocessing/bandpower.py` reimplements `bin_power` in numpy
and vectorises it over all channels and windows at once.

**Verified numerically identical:** max relative error `6.26e-16` (float64
round-off) against a verbatim transcription of pyeeg 0.4.4 over 200 random
windows, and `5.5e-08` against the naive per-channel loop on real DEAP data
(that residual is our deliberate float32 cast of the output).

Speed: the batched implementation is roughly **8× faster** end to end (~1.5 min
vs ~12 min of pure FFT work across 32 subjects).

---

## 2. Additions (the reference has no equivalent)

### 2.1 Two extra split modes

The reference has exactly one split, in `PreProcessing/BuildDataset.py`:

```python
if i % 4 == 0:
    x_test.append(...)
else:
    x_train.append(...)
```

Every 4th window goes to test. With a 256-sample window and a 16-sample step,
consecutive windows share **93.75%** of their raw samples, so each test window
overlaps roughly **75%** with training windows drawn from the same trial and
the same participant. This is the split that produces the published 92–94%.

We keep it as `split_mode="repo"` for reproduction, and add:

| mode | held out | measures |
|---|---|---|
| `repo` | every 4th window | reproduction only — not a generalisation estimate |
| `trial` | whole videos | generalisation to an unseen stimulus, known viewer |
| `subject` | whole participants | generalisation to an **unseen viewer** — the deployment case |

`build_dataset.py::assert_no_leak` raises if a grouped split ever places a group
on both sides. Verified on 5 subjects: `trial` → 0/40 trials shared,
`subject` → 0 subjects shared.

### 2.2 Metrics reported against the majority-class baseline

The reference reports bare accuracy. With `BINARISATION="fixed"` (threshold 5 on
the 1–9 scale) DEAP's classes are **not** balanced — on the first five subjects
the High-Valence rate is 25.5% and High-Arousal 18.0%, so a constant "predict
Low" classifier already scores 74.5% / 82.0%.

`src/evaluate.py` therefore reports accuracy, the majority-class baseline, the
lift over it, macro F1, per-class F1, and the confusion matrix, and flags runs
where the model collapsed to a single class.

### 2.3 Continuous ratings and provenance retained

The reference stores only the binarised `[Valence, Arousal]` pair. We also keep,
per window: `subject_id`, `trial_id`, `window_id`, and all four raw ratings
`[Valence, Arousal, Dominance, Liking]`.

Reason: the downstream Gap Report stage needs continuous ratings and needs to
know which viewer and which video each window came from. Recomputing that later
would mean re-reading 3 GB of raw data.

### 2.4 Per-window probabilities persisted

`evaluate.py` writes `Data/REPORTS/proba_<target>_<split>.npz` containing
`P(High)` for every test window alongside its metadata. This is the interface the
bridge stage consumes — it needs soft probabilities, not hard labels.

### 2.5 Configuration centralised

The reference spreads `window_size`, `step_size` and the band edges across
`main.py` and `PreProcessing/FFT.py`, where they can drift apart. All of it now
lives in `src/config.py`, and nothing else is permitted to redeclare them.

---

## 3. Documented but **not** changed

These are preserved to stay faithful to the published architecture. Each is a
config flag if you want to test its effect.

### 3.1 The README's frequency bands are wrong; the code's are used

The reference README claims Delta 1–4, Theta 4–8, Alpha 8–14, Beta 14–31,
Gamma 31–50 Hz. The actual call is:

```python
band=[4, 8, 12, 16, 25, 45]
```

→ Theta 4–8, Alpha 8–12, LowerBeta 12–16, UpperBeta 16–25, Gamma 25–45.
**There is no Delta band.** `Utils/Constants.py` (`FREQUENCIES = ["Theta",
"Alpha", "LowerBeta", "UpperBeta", "Gamma"]`) agrees with the code, so the
README is simply out of date. We follow the code: 32 channels × 5 bands = 160
features.

### 3.2 `bin_power` sums magnitudes, not power

pyeeg's `bin_power` sums `abs(fft(x))` over each band's DFT bins. There is no
squaring, no window function, no Welch averaging, and no normalisation by
sample rate or window length. Despite the name it is not power in the physical
sense. Kept identical — changing it would silently alter the features the
architecture was tuned on.

### 3.3 The 3-second pre-stimulus baseline is not removed

DEAP trials are 63 s: 3 s pre-stimulus baseline + 60 s stimulus. The reference
starts windowing at sample 0, so roughly the first 24 windows of every trial
contain only pre-stimulus signal while still carrying that trial's *post-hoc*
Valence/Arousal rating — the participant had not yet seen the video.

Flag: `config.DROP_BASELINE` (default `False` to match the reference).

### 3.4 The off-by-one in the window loop

The reference loop is `while start + window_size < data.shape[1]` — a strict
`<`, which discards the one window ending exactly on the final sample. This is
what makes the count 488 rather than 489. Reproduced deliberately, so tensor
shapes match the published `(32, 40, 488, 32, 5)`.

### 3.5 Row-wise L2 normalisation followed by standardisation

`PrepareDataset.py` applies `sklearn.preprocessing.normalize` (per-sample L2)
and *then* `StandardScaler` (per-feature). Unusual, but it is what the model was
tuned against. Flag: `l2_normalize` (default `True`).

### 3.6b Framework: PyTorch instead of TensorFlow

See section 5 below. The architecture is unchanged; only the framework differs.

### 3.6 A 160-dim feature vector is fed as a 160-step sequence

`input_shape=(160, 1)` — the LSTM walks along the feature axis, treating
"32 channels × 5 bands measured over the same 2-second window" as if it were
160 timesteps. The traversal order is channel-major electrode order, which
carries no temporal meaning.

This is the reference architecture and we reproduce it exactly (parameter count
verified: **786,610**, matching the published summary). It is, however, the main
reason the model is far larger and slower than the task requires, and worth a
sentence in any write-up.

### 3.7 Fixed threshold of 5 for binarisation

Kept as default because the paper requires it. `config.BINARISATION =
"subject_median"` switches to a per-participant median split, which removes
individual scale bias and lands near 50/50 — better science, but a deviation.

---

## 6. Modelling change: 9-level classification instead of binary

The reference predicts each axis as **binary** High/Low (threshold 5). We
predict each axis as a **9-class** problem: the continuous 1–9 self-report scale
binned into 9 equal-width levels.

**Why.** The downstream Gap Report is defined as `gap = 1 − P(true level)` — the
probability the model assigns to the level the viewer actually reported. That
needs a probability *per level*, which a binary head cannot give. (Example: true
Arousal level ≈ 8, model's argmax is 9, but it put only 0.05 on level 8 →
gap = 0.95. Only the mass on the target level matters, not the argmax.)

**Binning.** DEAP ratings are continuous floats, so "9 levels" means bins.
`discretise_equal_width` cuts [1, 9] into 9 equal slices (data-independent,
reproducible). `--levels 2` reduces to a split at 5.0, i.e. the reference's
binary task, so the paper is still reproducible from the same code.

**No re-extraction.** The discrete label is derived from the continuous ratings
already stored with every window, so changing `--levels` touches only training.

**Consequences, both inherent to DEAP and surfaced by the tooling, not hidden:**

* Equal-width bins on mid-clustered ratings leave the extreme levels sparse
  (≈ 31/21/12/11/10/3/6/3/2 % for Valence on 5 subjects). The evaluator flags
  when the model never predicts some levels.
* 9-way top-1 accuracy on noisy self-report is low. Evaluation reports accuracy
  against the **majority-class baseline** (not 1/9), plus top-2/top-3 accuracy
  and macro-F1.
* Because top-1 is low, `P(true level)` is small for most windows, so gaps sit
  high (≈ 0.6–0.9) across ads. The gap is still *relative* — some ads/viewers
  score better than others — but it is less sharply discriminative than a binary
  gap would be. This was a known trade-off of choosing 9 levels.

The parameter count scales only in the final head: `expected_torch_params(n) =
789,264 + 17·n`. For 9 classes that is 789,417; for 2, 789,298.
`verify_architecture(n_classes=n)` checks it and runs at the start of training.

---

## 5. Framework change: TensorFlow → PyTorch

The reference is TensorFlow/Keras. This implementation uses PyTorch. The
architecture, layer sizes, dropout rates, optimiser and loss are unchanged.

**Why.** TensorFlow dropped native-Windows GPU support after version 2.10, and
its current Windows wheels are CPU-only for every supported Python version.
PyTorch ships CUDA wheels for Windows. Since the training job is
624,640 windows × 200 epochs × 2 models, running on CPU was not viable, and the
alternatives were worse: WSL2 adds an OS boundary to the workflow, and pinning
`tensorflow==2.10.1` freezes the whole stack on Python 3.10 with numpy 1.23.

Keras 3's PyTorch backend was considered and rejected: the Keras `LSTM` docs
state the fused cuDNN kernel is used *"when using the TensorFlow backend"*, so
the torch backend would give CUDA without the fused kernel — the worst of both.
`torch.nn.LSTM` dispatches to cuDNN automatically.

### 5.1 Parameter count: 789,298 vs 786,610

`torch.nn.LSTM` carries **two** bias vectors per gate (`b_ih` and `b_hh`) where
Keras carries one. Their sum plays exactly the role of Keras's single bias, so
the networks are functionally equivalent — PyTorch's is redundantly
parameterised. The surplus is `4 × hidden_size` per direction:

| layer | surplus |
|---|---|
| bi-LSTM(1 → 128) | 1,024 |
| LSTM(256 → 256) | 1,024 |
| LSTM(256 → 64) | 256 |
| LSTM(64 → 64) | 256 |
| LSTM(64 → 32) | 128 |
| **total** | **2,688** |

786,610 + 2,688 = 789,298. `verify_architecture()` asserts this exactly and is
called at the start of every training run, so a genuine layer-size mistake
fails loudly instead of hiding inside the discrepancy.
`tests/test_architecture.py::test_verify_architecture_catches_drift` proves the
guard actually fires.

### 5.2 Logits instead of an explicit softmax

The reference ends with `Dense(2) → Activation("softmax")` and
`categorical_crossentropy`. We emit raw logits and use `nn.CrossEntropyLoss`,
which applies log-softmax internally. Mathematically identical, numerically
more stable. `predict_proba()` applies the softmax when probabilities are
needed.

### 5.3 Additions the reference has no equivalent for

* **Scaler persistence.** Every checkpoint embeds the fitted `StandardScaler`
  and the `l2_normalize` flag, and a standalone `scaler_<tag>.joblib` is written
  alongside. Without this a trained model cannot be applied to new EEG windows:
  refitting a scaler on different data silently changes the features and makes
  the model's probabilities meaningless. The reference discards its scaler.
* **Best-epoch restoration.** The best checkpoint by validation accuracy is
  reloaded before the final evaluation. The reference evaluates whatever the
  last epoch produced, which with dropout 0.6 is not necessarily the best model.
* **Mixed precision** (`--amp`) and a configurable learning rate.

---

## 4. Verification performed

| check | result |
|---|---|
| `bin_power` vs pyeeg 0.4.4, 200 random windows | max rel. err `6.26e-16` |
| batched extraction vs naive per-channel loop, real DEAP trial | max rel. err `5.49e-08` (float32 cast) |
| windows per trial | 488 ✓ matches published shape |
| feature dimension | 160 ✓ (32 channels × 5 bands) |
| total windows, 32 subjects | 624,640 ✓ matches published |
| `trial` split — trials shared between train and test | 0 / 40 ✓ |
| `subject` split — subjects shared between train and test | 0 ✓ |
| scaler not refit on test | train 0.000/1.000, test 0.129/1.177 ✓ |
| Valence targets ≠ Arousal targets (label-swap regression) | ✓ |
| Keras reference parameter count, computed analytically | 786,610 ✓ matches published summary |
| PyTorch parameter count = Keras + known bias surplus (2 classes) | 789,298 = 786,610 + 2,688 ✓ |
| per-layer bias surplus = 4 × hidden × directions | ✓ all five layers |
| parameter count scales as 789,264 + 17·n_classes | ✓ tested n = 2, 3, 5, 9 |
| 9-level label = equal-width bin of continuous rating | ✓ matches manual discretise on real data |
| binary path == 2-level equal-width (split at 5) | ✓ |
| gap = 1 − P(true level) on Axel's example (P(8)=0.05 → 0.95) | ✓ |
| full 9-class bridge: window → viewer → ad aggregation | ✓ on synthetic probabilities |
| multiclass metrics (top-2/3, macro-F1, sparse-class flag) | ✓ |

Not yet verified: end-to-end training convergence, and the parameter count
against a live `nn.Module` rather than the analytic formula. PyTorch could not
be installed in the development sandbox (2 CPU / 3 GB, no GPU, and the wheel
download stalled), so the torch-dependent tests in
`tests/test_architecture.py` were written but not executed.

First two things to run on your machine:

```powershell
python scripts/00_check_gpu.py          # GPU visible + timing extrapolation
python -m pytest tests/ -v              # includes the live parameter-count test
python scripts/03_train_all.py --split repo --smoke
```
