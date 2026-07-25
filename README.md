# AI CLINIC — EEG emotion recognition → LLM ad diagnosis

A complete pipeline that reads a viewer's EEG while they watch a video, decides
whether the clip was **pleasant (Valence)** and **energising (Arousal)**,
measures how well the brain signal confirms what the viewer reported, and hands
that measurement to a local LLM which produces a structured **emotional
diagnosis and creative recommendations** for the ad.

```
raw EEG ─▶ FFT band-power features ─▶ 2 classifiers (Valence, Arousal)
        ─▶ Gap Report (deterministic facts) ─▶ local LLM ─▶ JSON diagnosis + advice
```

Built on the [DEAP dataset](https://www.eecs.qmul.ac.uk/mmv/datasets/deap/) and
adapted from [Mozartuss/DEAP-Emotion-Recognition](https://github.com/Mozartuss/DEAP-Emotion-Recognition)
(Balic, Kleybolte & Märtin, HCII 2022). **[`DEVIATIONS.md`](DEVIATIONS.md)**
records every correction and deliberate change relative to that reference
(including two correctness bugs found in it). **[`METHODOLOGY.md`](METHODOLOGY.md)**
is the full technical write-up.

---

## Pipeline

```
deap-dataset/data_preprocessed_python/sNN.dat     32 subjects × 40 videos × 40 ch × 8064 samples
        │
        ├─ 1. FFT band-power extraction                  src/preprocessing/fft_features.py
        │     2 s window, 0.125 s step  →  488 windows/video
        │     32 channels × 5 bands     →  160 features            624,640 × 160
        │
        ├─ 2. Pool + split                               src/preprocessing/build_dataset.py
        │     repo │ trial │ subject   (leak-safe grouping)
        │
        ├─ 3. Two independent classifiers (PyTorch)      src/models/  ·  src/train.py
        │     Valence and Arousal, High/Low by default (--levels 9 for fine-grained)
        │     architectures: lstm (reference) │ mlp │ cnn
        │
        ├─ 4. Evaluation + per-window probabilities      src/evaluate.py
        │     accuracy vs majority baseline, macro-F1     → Data/REPORTS/proba_<axis>_<split>.npz
        │
        ├─ 5. The bridge → Gap Report                    src/bridge/gap.py
        │     gap = 1 − P(reported class), averaged over the ad, per axis
        │     window → (viewer, ad) → ad ; + trial-level accuracy
        │                                                  → Data/REPORTS/gap_reports_<split>.json
        │
        └─ 6. LLM advisor (local Ollama)                 src/advisor/  ·  scripts/06_diagnose.py
              gap report + Valence/Arousal reference + real video metadata
              factual fields pinned deterministically; LLM does interpretation + advice
                                                          → Data/REPORTS/diagnosis_<split>_ad<NN>.json
```

---

## Setup

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip

# PyTorch WITH CUDA -- pick the cu### tag for your driver at
# https://pytorch.org/get-started/locally/  (install this FIRST)
pip install torch --index-url https://download.pytorch.org/whl/cu128

pip install -r requirements.txt
```

The default PyPI torch wheel is CPU-only on Windows, so install the CUDA build
first. The DEAP files are already under `deap-dataset/data_preprocessed_python/`.
For the LLM stage: install [Ollama](https://ollama.com), then `ollama pull llama3.1`.

---

## Running the full pipeline

```powershell
# 0. confirm the GPU is visible + get a timing estimate  (catches silent CPU fallback)
python scripts/00_check_gpu.py

# 1. features  (~5 min, ~350 MB)     2. splits  (~1 min)
python scripts/01_extract_features.py
python scripts/02_build_dataset.py

# 3. train both classifiers -- recommended honest config
python -m src.train --target Valence --split trial --arch mlp  --binary-mode subject_median --dropout 0.3 --lr 5e-4 --batch-size 512 --epochs 60 --patience 10
python -m src.train --target Arousal --split trial --arch lstm --binary-mode subject_median --dropout 0.2 --lr 5e-4 --batch-size 512 --epochs 40 --patience 8

# 4./5. Gap Report (also prints trial-level accuracy -- the "product" number)
python scripts/04_gap_report.py --split trial

# 6. LLM diagnosis + recommendations  (Ollama running locally)
python scripts/06_diagnose.py --split trial --trial 2
python scripts/06_diagnose.py --split trial --all
```

Optional architecture benchmark (LSTM vs MLP vs CNN, per axis), fast pass:

```powershell
python scripts/05_benchmark.py --split trial --binary-mode subject_median --subsample 20000 --epochs 15 --patience 5
```

Reproduce the reference paper's (leaky) numbers instead:
`python scripts/03_train_all.py --split repo --levels 2 --binary-mode fixed`.

---

## Key design decisions (and why)

### The three splits — how honest is the number?

| mode | held out | measures | typical acc |
|---|---|---|---|
| `repo` | every 4th window | **reproduction only** — adjacent windows overlap 93.75%, so test windows leak ~75% into training | 92–94% (inflated) |
| `trial` | whole videos | known viewer, **unseen video** (calibrated ad testing) | ~52–55% per-window |
| `subject` | whole participants | **unseen viewer** (cold ad testing) | ~50–55% per-window |

The `repo` split is the one behind the reference's 92%. It leaks. Report `trial`
or `subject` for anything honest, and read accuracy against the **majority-class
baseline**, never against 50%.

### Per-window vs trial-level accuracy

Per-window prediction on DEAP is intrinsically noisy (~52–55%). But the product
only cares about the ad as a whole, and the Gap Report already averages over all
488 windows of a viewing. `scripts/04_gap_report.py` therefore also prints
**trial-level accuracy** — aggregate each ad's windows into one prediction by
majority vote — which cancels most of the noise and is materially higher. That is
the number to report as the system's operating accuracy.

### Binary by default; `subject_median` to avoid collapse

Each axis is a binary **High/Low** classifier by default. `--levels 9` switches
to a 9-class task over the 1–9 scale (needed if you want `P(exact level)`), but
top-1 accuracy collapses toward chance there, so 2 levels is the default.

The label threshold matters: `--binary-mode fixed` (rating ≥ 5) leaves DEAP
badly imbalanced (some subjects rate ~90% below 5), and the model collapses to
predicting the majority class. `--binary-mode subject_median` splits each
subject at **their own median rating** across their 40 videos → ~50/50 classes,
no collapse, and it removes between-subject rating bias. Use it.

### Architectures: the LSTM is not always right

The 160-feature vector is 32 electrodes × 5 bands over one window — a *feature
vector*, not a time series. The reference feeds it to a 5-layer LSTM as "160
timesteps"; on a leak-free split this fails to even fit the training set for
Valence. `--arch mlp` and `--arch cnn` treat the 160 numbers as features and
train far better. Benchmark per axis (`scripts/05_benchmark.py`); in practice
MLP wins Valence, LSTM/MLP are close on Arousal.

### Valence is harder than Arousal (this is real, not a bug)

Arousal is a broadband cortical-activation signal (beta/gamma power, alpha
desynchronisation) — strong and decodable. Valence relies on subtle frontal
alpha asymmetry — weak and localised, and notoriously hard to decode from EEG.
Expect Arousal to learn and Valence to lag. The pipeline surfaces this honestly
and the LLM prompt forbids over-confident valence claims.

---

## The Gap Report (Stage 5)

For a chosen **target class** `c` (default: the viewer's own reported class),
each 2-second window yields `P(class = c)`. The gap is

```
gap = 1 − P(reported class),  averaged over the whole ad
```

`gap → 0` = the EEG confirms the reported emotion throughout; `gap → 1` = it
never does. Aggregated at two levels: per **(viewer, video)** then per **video**
(mean over the ~32 viewers, plus the between-viewer standard deviation =
audience consistency). See [`METHODOLOGY.md`](METHODOLOGY.md) for the full
formulation and the (subject × video) matrix view.

The report also states, deterministically, each axis's **direction**
(positive/negative, high/low) and **confirmation strength** (strong/moderate/
weak/negligible, anchored to chance). These facts are computed in code — the LLM
is told to transcribe them, and Stage 6 overwrites them with the computed values
regardless, so no LLM error can corrupt them.

---

## The LLM advisor (Stage 6)

A local Ollama model receives three things: the Gap Report for the ad, a
reviewed reference on what Valence/Arousal mean and their EEG correlates, and the
**real video metadata** (artist, title, mood tag, highlight timing, crowd
ratings) loaded from `Metadata/video_list.xlsx`. It returns strict JSON:

- **diagnosis** — direction and confirmation per axis (pinned to the computed
  values), overall assessment, audience consistency, observations;
- **recommendations** — 2–5 concrete creative changes toward a configurable
  campaign objective (default: maximise engagement), each with a lever
  (pacing/music/cut/narrative/visual/voiceover), an action, and a numeric
  rationale.

The model name is a flag (`--model`), the objective is a flag (`--objective`).
Only the interpretation and advice come from the LLM; every factual field is
deterministic, so the system is reliable even with a small local model.

---

## Layout

```
src/
  config.py                  single source of truth — paths, bands, window/step, levels, Ollama
  utils.py
  preprocessing/
    bandpower.py             pyeeg.bin_power reimplemented (verified to 6e-16)
    fft_features.py          raw .dat → per-subject features .npz
    build_dataset.py         pooling + the three splits + leak assertions
  models/
    dataset.py               scaling, discretisation, per-axis targets, subject-median split
    lstm.py                  reference LSTM + build_model dispatch + predict_proba
    nets.py                  MLP and CNN alternatives
  train.py                   trains one axis; load_trained() for inference
  evaluate.py                metrics vs baseline (2 or N classes) + saved probabilities
  bridge/
    gap.py                   probabilities → Gap Report + trial-level accuracy
  advisor/
    metadata.py              AdMetadata + loader from video_list.xlsx
    va_reference.py          Valence/Arousal reference text (reviewed constant)
    prompt_builder.py        (system, user) prompt — diagnosis + recommendations
    ollama_client.py         local Ollama call (stdlib urllib)
    diagnosis.py             tolerant JSON parse + dataclasses + persistence
scripts/
  00_check_gpu.py  01_extract_features.py  02_build_dataset.py
  03_train_all.py  04_gap_report.py  05_benchmark.py  06_diagnose.py
tests/
  test_architecture.py       parameter counts, bin_power vs pyeeg, discretisation, gap formula
Data/                        generated — FEATURES, DATASET, MODELS, HISTORY, REPORTS
```

Checkpoints are self-contained: each `.pt` embeds the weights **and** the fitted
`StandardScaler`, so a model applies to new EEG windows without re-deriving
anything (`src.train.load_trained("valence_trial")`). `Data/` is fully
regenerable.

---

## Testing

```powershell
python -m pytest tests/ -v
```

Verifies the `bin_power` reimplementation against pyeeg (max rel. err 6e-16), the
parameter counts, the equal-width discretisation, and the gap formula on the
worked example. Some tests need PyTorch; they skip cleanly without it.

---

## References

- Koelstra et al. (2012), *DEAP: A Database for Emotion Analysis using
  Physiological Signals*, IEEE T-AFFC.
- Balic, Kleybolte & Märtin (2022), *A Swarm Intelligence Approach…*, HCII.
- Russell (1980), *A Circumplex Model of Affect*, J. Personality & Social Psych.
- Davidson (1992), frontal EEG asymmetry and approach/withdrawal emotion.
