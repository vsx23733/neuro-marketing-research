# Design decision: why we did not integrate an EEG foundation model

This document records, for the report and for future maintainers, why the
pipeline keeps hand-crafted FFT band-power features and a selected classifier
instead of an EEG foundation model (LaBraM, EEGPT, BIOT, NeuroGPT, CBraMod, or a
multi-dataset emotional-EEG pretraining), even though such a model could in
principle improve the Valence and Arousal decoding that feeds the Gap Report.
The choice was deliberate. It was not an oversight.

## Summary

We evaluated the idea and deferred it to future work. The reasons fall into four
categories: the size of the pipeline change required, an unfavourable effort to
result ratio, a loss of reproducibility and self-containedness, and a conflict
with the fairness contract of the benchmark. Each is detailed below.

## What was considered

An EEG foundation model is a network pretrained in a self-supervised way on large
volumes of unlabelled EEG. Instead of computing band powers by hand, one feeds
raw or lightly processed EEG to the pretrained encoder and reads a learned
representation, then attaches a small classification head. The motivation is that
a learned representation can carry signal that the fixed five-band summary
discards, and the expected benefit is largest on Valence, the axis our results
show is hardest to decode.

## Where it would plug in

The pipeline has six stages: (1) feature extraction, (2) split, (3)
classification, (4) evaluation, (5) Gap Report, (6) LLM advisor. A foundation
model replaces stages 1 to 3, that is, it replaces the entire shared
representation and the classifier that consumes it. Stages 4 to 6, including the
Gap Report and the LLM, would stay the same. So the change is not additive. It
removes and rebuilds the front half of the system.

## Reason 1: the pipeline change is large and touches the shared contract

The 160-dimensional band-power vector is not just a feature choice. It is the
contract shared between the two repositories: the benchmark and the marketing
pipeline consume the exact same representation, which is what lets a benchmarked
model drop into the pipeline unchanged. Replacing it with a foundation-model
embedding breaks that contract and, with it, the "one authoritative
representation" design that the whole project rests on.

Concretely, an integration would require:

* New input preprocessing to match the pretraining specification of the chosen
  model: channel montage, resampling, per-channel normalization, and often a
  fixed input length that differs from our 2 second windows.
* Channel handling for the mismatch between DEAP (32 EEG channels) and the montage
  the model was pretrained on. Foundation models expect a specific electrode set,
  and DEAP does not necessarily match it.
* A new, heavy dependency stack: the model library plus multi-gigabyte pretrained
  weights, on top of PyTorch.
* A different training loop (feature extraction with a frozen backbone, or
  fine-tuning) that does not resemble the current scikit-learn and light-PyTorch
  path.

## Reason 2: the effort to result ratio is unfavourable

The cost is high and the expected gain is small.

Cost. Extracting embeddings or fine-tuning a foundation model over 624,640 windows
requires a serious GPU and significant time. Our current front half runs in
minutes on a modest machine and does not need a GPU at all for feature extraction.

Expected gain. The realistic accuracy improvement on a leak-free DEAP evaluation is
modest. Many high numbers reported for foundation models on DEAP come from the same
window-level leakage this project exposes, so they do not transfer to the honest
subject-independent or trial-independent setting we use. Subject-independent
Valence in particular stays hard even with pretraining. A plausible gain is a few
points of accuracy, not a qualitative jump.

Why a few points do not change the product. The value of this pipeline is the
interface, that is, the Gap Report and the fact-pinning that make the LLM
diagnosis reliable, not the raw classifier accuracy. On the ads we analysed, the
gaps sit near the chance gap and the confirmation is reported as weak or
negligible. A few points of extra Valence accuracy would not move most ads out of
the near-chance regime, so the qualitative diagnosis and the recommendations would
look the same. The effort would buy a marginally better number, not a materially
better product.

| Factor | Hand-crafted band power (current) | EEG foundation model |
| --- | --- | --- |
| Front-half runtime | Minutes, CPU is enough | Hours, GPU required |
| Extra dependencies | None beyond numpy and scipy | Model library plus GB of weights |
| Preprocessing rework | None | New montage, resampling, normalization |
| Expected leak-free gain | Baseline | A few points, mostly on Valence |
| Effect on the diagnosis | Baseline | Small, most ads stay near chance |

## Reason 3: reproducibility and self-containedness

The current pipeline is fully reproducible from the raw DEAP files. Feature
extraction is deterministic and numerically verified against the reference
implementation to a relative error of 6.3e-16. The only weights that exist are the
ones we train, and they are small. A foundation model introduces external
pretrained weights whose availability, licensing, and versioning are outside our
control, plus a heavier and more version-fragile dependency chain. This weakens
the "regenerable end to end from raw files" property that the reproducibility
section of the paper relies on.

## Reason 4: it would break the fairness of the benchmark

The benchmark's entire purpose is a controlled comparison in which every model
sees the identical representation, so that any difference is attributable to the
model and not to the features. A foundation-model encoder is a different
representation, not a fair candidate under that protocol. Comparing it to the
other eight models would be comparing across representations, which is a separate
study with its own controls, not a drop-in addition.

## Related decision: continuous Valence and Arousal regression and the centroid bridge

The same conversation raised a second idea: turning the gap into a geometric
distance between the measured emotion and a desired target in the Valence and
Arousal plane. This needs a continuous estimate of the felt emotion, that is,
regression rather than the High and Low classification we use. We did not adopt it
for two reasons. First, it changes the task and, like the foundation model, the
shared representation and the benchmark contract. Second, the cheaper alternative
that stays inside classification, the centroid bridge, reduces mathematically to
one minus the probability of the target class when the target is the High
centroid, so it adds no new signal for a high engagement objective. It would only
help when the campaign target is not the extreme corner of the scale, which was
not our primary case.

## What we did instead

We benchmarked eight models over the single shared representation and selected the
most robust per axis under leak-free evaluation, namely a tabular in-context
learner for Valence and a feed-forward network for Arousal. The Gap Report and the
fact-pinning deliver the actionable value regardless of the modest classifier
ceiling, which is where the contribution of the project actually lies.

## When it would be worth revisiting

The foundation-model path becomes worthwhile if any of the following holds:

* A specific accuracy threshold is required by a stakeholder, and a few points
  matter.
* GPU budget and time are available for a dedicated study rather than a drop-in.
* The work is framed as a separate representation study with its own controls,
  reported alongside the current benchmark rather than mixed into it.

A cheaper improvement should be tried first: reintroducing the peripheral channels
that were discarded, in particular GSR and BVP, which correlate strongly with
arousal and require no pretrained model. This is listed in the future work of the
paper together with the foundation-model encoders.

## Conclusion

Not integrating an EEG foundation model was a considered trade-off. The change
would rebuild the front half of the pipeline, break the shared representation
contract with the benchmark, add heavy dependencies and GPU cost, and reduce
reproducibility, all for a modest accuracy gain that would not change the
qualitative diagnosis. The project therefore keeps the verified, reproducible
band-power representation and records the foundation-model direction as explicit
future work.
