# Methodology

Full technical description of the AI-CLINIC pipeline: from raw DEAP EEG to a
structured, LLM-generated emotional diagnosis of an advertisement. This document
is the reference for the accompanying scientific paper; it states every design
choice, the exact formulas, and the honest limitations.

---

## 1. Problem statement and contribution

Neuromarketing measures consumers' neural response to stimuli (ads, packaging).
EEG-based emotion recognition on the Valence/Arousal axes is well established, as
is the use of those axes to characterise ad response. What is **not**
established, to our knowledge, is a closed pipeline that (a) turns a
per-window emotion classifier into a compact **probabilistic gap measurement**
between the neural signal and the viewer's reported affect, and (b) hands that
structured measurement to a large language model to produce an interpretable
diagnosis and creative recommendations.

The **Gap Report** is the central contribution: a deterministic intermediate
representation that separates *facts we can compute* (which emotion, how strongly
the EEG confirms it, how consistent across viewers) from *interpretation we
delegate to the LLM* (what it means, what to change). This separation is what
makes the system reliable even with a small local model.

---

## 2. Dataset

DEAP (Koelstra et al., 2012), "preprocessed_python" version:

- 32 participants, each watching **40 one-minute music-video clips**.
- Per clip: 40 channels (32 EEG + 8 peripheral) × 8064 samples = 63 s at 128 Hz
  (3 s pre-stimulus baseline + 60 s stimulus).
- Per (participant, clip): one self-reported rating on **Valence, Arousal,
  Dominance, Liking**, each a continuous value on a 1–9 SAM scale.

We use the 32 EEG channels and the Valence/Arousal ratings. Video metadata
(artist, title, last.fm mood tag, YouTube link, highlight onset, crowd-sourced
online V/A ratings) comes from `Metadata/video_list.xlsx`, keyed by
`Experiment_id = trial_id + 1`.

---

## 3. Feature extraction (Stage 1)

Following the reference architecture, EEG is turned into band-power features per
sliding window.

**Windowing.** A 256-sample (2 s) window slides in 16-sample (0.125 s) steps
across each 8064-sample trial. The loop condition `start + window < n_samples`
(strict `<`) yields exactly **488 windows per trial**, matching the published
tensor. The 3 s pre-stimulus baseline is *not* removed by default (the reference
does not remove it); `DROP_BASELINE` is a config flag.

**Band power.** For each window and each of the 32 channels, we compute power in
five bands — Theta (4–8 Hz), Alpha (8–12), Lower-Beta (12–16), Upper-Beta
(16–25), Gamma (25–45) — with a dependency-free reimplementation of
`pyeeg.bin_power`: the FFT magnitude spectrum summed over each band's DFT bins
(floor-based bin edges, exclusive upper edge). This is not physical power (no
windowing, no PSD normalisation); it is kept bit-identical to the reference so
the architecture sees the same inputs. Verified against a verbatim pyeeg
transcription to a maximum relative error of **6.3 × 10⁻¹⁶** over 200 random
windows, and against a naïve per-channel loop on real DEAP data to 5.5 × 10⁻⁸
(a deliberate float32 cast).

**Feature vector.** Channel-major concatenation gives **160 features per window**
(32 channels × 5 bands). Total tensor across all subjects: 32 × 40 × 488 = **624,640
windows × 160**.

**Labels stored per window.** Each window inherits its clip's binary/level label
plus the four continuous ratings and its provenance (subject, trial, window
index). The single per-clip rating is broadcast to all 488 windows — i.e. we
assume the reported emotion is constant across the 60 s clip. This is a known
limitation of DEAP (one rating per clip) and a source of per-window label noise;
it is the reason trial-level aggregation (§7) recovers a much cleaner signal.

---

## 4. Label encoding

DEAP ratings are continuous. Two encodings are supported, derived from the stored
continuous ratings at training time (so switching needs no re-extraction):

- **Binary (default).** `High ⟺ rating ≥ threshold`.
  - `fixed`: threshold = 5 (the reference). Heavily imbalanced on DEAP.
  - `subject_median`: threshold = that subject's own median across their 40
    clips. Yields ~50/50 classes and removes between-subject rating bias.
    Leak-free — each subject's threshold uses only their own labels, so it
    applies identically to held-out subjects.
- **N-level.** Equal-width bins over [1, 9]; `gap = 1 − P(exact level)` is then
  defined per level. Top-1 accuracy is near chance at 9 levels (ratings cluster
  mid-scale, extreme bins are nearly empty), so binary is the default.

---

## 5. Splits and leakage (Stage 2)

The single most important methodological point. Three splits:

| split | held out for test | interpretation |
|---|---|---|
| `repo` | every 4th window (`i % 4 == 0`) | the reference's split — **leaks** |
| `trial` | 10 whole videos (all subjects) | known viewer, unseen video |
| `subject` | 8 whole participants (all videos) | unseen viewer |

With a 2 s window sliding 0.125 s, **adjacent windows share 93.75 % of their raw
samples**. The `repo` split therefore places near-duplicate windows — from the
same clip and the same subject — on both sides of the train/test boundary. This
is the mechanism behind the reference's reported 92–94 %. `build_dataset.py`
asserts group-disjointness for the `trial` and `subject` splits (verified: 0
shared groups); `repo` is retained only to reproduce the paper.

We additionally fix a leakage bug in the reference's evaluation: it calls
`scaler.fit_transform(x_test)`, refitting the standardiser on the test set. We
fit on train and `transform` test.

---

## 6. Classification (Stage 3)

Two independent binary classifiers, one per axis (a Valence model and an Arousal
model), trained separately. Input `(160, 1)`; output a 2-way softmax.

**Architectures.** Three are available:
- `lstm` — the reference bidirectional-then-stacked LSTM (789,298 parameters in
  PyTorch = the Keras 786,610 plus torch's redundant second bias vector per LSTM
  gate; asserted exactly by `verify_architecture`). It treats the 160-vector as
  160 timesteps, which is architecturally inappropriate for a feature vector and,
  on a leak-free split, fails to fit the Valence training data at all.
- `mlp` — a feed-forward net over the flat 160-vector (BatchNorm + ReLU +
  dropout). Trains properly; wins Valence in our benchmark.
- `cnn` — a 1-D CNN over the (5 bands, 32 electrodes) structure.

**Correctness fix.** The reference swaps the axes: it stores labels as
`[Valence, Arousal]` but reads them back as `[Arousal, Valence]`, so its
published "92.17 % Arousal / 94.46 % Valence" are mislabelled. We address axes by
name throughout.

**Training.** Adam, cross-entropy (integer targets), configurable dropout (the
reference 0.6/0.6/0.6/0.4/0.4 is too aggressive for a leak-free split — 0.2–0.3
is used), optional class weights, optional weight decay, early stopping on
validation accuracy with best-epoch restoration, optional mixed precision.
Checkpoints embed the fitted scaler so a model is directly applicable to new EEG.

**Framework.** PyTorch, not TensorFlow: native-Windows TF is CPU-only after 2.10,
whereas PyTorch ships CUDA wheels for Windows, and `torch.nn.LSTM` uses the fused
cuDNN kernel (Keras 3's torch backend does not).

**Evaluation.** Accuracy is always reported next to the **majority-class
baseline** (not 1/n), with macro-F1, per-class F1, and — for >2 levels —
top-2/top-3 accuracy. Runs that collapse to a single class are flagged. The full
per-window softmax matrix is persisted for the bridge.

---

## 7. The Gap Report (Stage 5) — core methodology

### 7.1 Definition

Notation: axis ∈ {Valence, Arousal}; `s` = subject; `t` = video; `w` = window;
`N₍ₛ,ₜ₎` = windows in viewing (s,t); `Mₜ` = viewers of video t; `c₍ₛ,ₜ₎` = the
target class (default: the viewer's ground-truth class).

**Per window.** `p_w = P(class = c₍ₛ,ₜ₎ | window w)` — the probability mass the
model places on the target class (for binary with the ground-truth target,
`p_w = P(High)` if the viewer is High, else `1 − P(High)`). The window gap is
`g_w = 1 − p_w`.

**Per viewer (Level 1).**
```
gap₍ₛ,ₜ₎ = (1/N₍ₛ,ₜ₎) Σ_w g_w = 1 − mean_w(p_w)
```
(the mean is linear, so averaging the gaps equals `1 − mean(p)`).

**Per ad (Level 2).**
```
gap_t     = (1/Mₜ) Σ_s gap₍ₛ,ₜ₎           gap_t_std = std_s(gap₍ₛ,ₜ₎)
```

The result per ad, per axis, is a number in [0, 1]: 0 = the model concentrates
all probability on the reported class throughout, for every viewer; 1 = it never
does.

### 7.2 The (subject × video) matrix

Aggregation is not a choice between "per subject" and "per video" — the atomic
unit is a **viewing (s, t)**, one cell of a 32 × 40 matrix. The ad-level report
collapses the subject dimension (average down each video's column) because the
deliverable is per-ad; the subject dimension survives as the between-viewer
standard deviation (audience consistency). Under `trial` split, the test set is
10 videos × 32 subjects, giving 10 ad-level gaps, each averaged over ~32 viewers.

### 7.3 Trial-level accuracy

Per-window classification is noisy (~52–55 %), largely because one clip rating is
broadcast to 488 windows (§3). Aggregating each viewing's windows into one
prediction by majority vote cancels most of this noise, and the resulting
**trial-level accuracy** is materially higher — and is the correct operating
metric, since every downstream product decision is per-ad.

### 7.4 Deterministic labels

From the gap and the reported-class distribution, the report computes, in code:

- **direction** — positive/negative (Valence) or high/low (Arousal), from the
  fraction of viewers in the High class;
- **confirmation strength** — strong/moderate/weak/negligible, from the gap
  relative to the chance gap `1 − 1/n_levels` (binary chance gap = 0.5).

These are facts, not opinions; they are the source of truth handed to the LLM.

---

## 8. The LLM advisor (Stage 6)

### 8.1 Inputs

1. The ad's Gap Report (rendered as unambiguous text: explicit direction and
   confirmation labels, not raw numbers the model must interpret).
2. A reviewed **Valence/Arousal reference** (Russell circumplex; EEG correlates;
   the explicit caveat that arousal is decoded more reliably than valence).
3. The **real video metadata** (artist, title, mood tag, highlight onset, crowd
   ratings). The classifier never saw this; the LLM uses it for grounding.
4. A configurable **campaign objective** (default: maximise engagement = high
   arousal + positive valence) that defines the direction of recommendations.

### 8.2 Output

Strict JSON: overall assessment; per-axis diagnosis (direction, confirmation,
interpretation); audience consistency; key observations; 2–5 recommendations
(target axis, direction, creative lever, concrete action, numeric rationale);
reliability caveat. A tolerant parser never fails on malformed output — issues
accumulate as warnings.

### 8.3 Fact-pinning

The LLM is instructed to transcribe (not re-derive) the direction and
confirmation. Regardless, Stage 6 **overwrites** those two fields per axis with
the deterministic values from §7.4, logging any disagreement. This confines the
LLM to interpretation and creative reasoning — where it adds value — and makes
the factual content of the diagnosis independent of the model's reliability.
This design was validated empirically: an 8B local model (llama3.1) repeatedly
mis-read "arousal level 0.20" as "high" and a near-chance gap as "strong
confirmation"; hardening the report text fixed the direction, and fact-pinning
guarantees the rest.

---

## 9. Limitations

- **Decoding ceiling.** Leak-free, subject/trial-independent per-window
  classification on DEAP is ~52–55 %. The reference's 92 % is a leakage artefact.
  Trial-level aggregation lifts the operating number but does not change the
  underlying signal quality.
- **Valence.** Weaker than arousal, sometimes at chance; a known property of EEG,
  not a pipeline defect. All valence conclusions are caveated.
- **Ground-truth target.** The default gap needs a self-reported label, so it is
  defined only on labelled data (DEAP). A novel ad with no rating requires an
  explicit target class (supported) rather than the ground-truth default.
- **Constant-emotion assumption.** One rating per 60 s clip is broadcast to all
  windows; within-clip emotional dynamics are not labelled.
- **LLM prose.** Only the structured fields are pinned; the free-text
  interpretation remains the model's and can occasionally drift from the numbers.
  The JSON structured fields are the authoritative output.

---

## 10. Reproducibility

Fixed seeds; fixed held-out subject/trial lists; a single `config.py` as the
source of truth for every constant; `requirements.txt` with a frozen version
block; deterministic feature extraction (verified numerically); unit tests for
the numeric core. `Data/` is fully regenerable from the raw `.dat` files.
