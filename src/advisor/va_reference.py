"""
The affective-science context handed to the LLM so it interprets the numbers
correctly rather than guessing what Valence and Arousal mean.

Kept as a reviewed constant (not model-generated) so the grounding is stable
and accurate. Sourced from Russell's circumplex model and the standard EEG
correlates (Davidson frontal alpha asymmetry for valence; broadband
beta/gamma activation and alpha desynchronisation for arousal).
"""

VA_REFERENCE = """\
AFFECTIVE DIMENSIONS (Russell's circumplex model)

Valence -- how pleasant/unpleasant the emotion is.
  Low  = negative, unpleasant (sadness, anger, disgust).
  High = positive, pleasant (joy, contentment).
  EEG correlate: frontal alpha asymmetry (relatively more left-frontal
  activity = approach/positive; more right-frontal = withdrawal/negative).
  This is a subtle, spatially specific signal and is HARDER to decode from EEG.

Arousal -- the intensity of activation / energy.
  Low  = calm, relaxed, sleepy.
  High = excited, alert, tense, stimulated.
  EEG correlate: broadband cortical activation -- increased beta/gamma power and
  alpha desynchronisation. A stronger, more diffuse signal, and EASIER to decode
  from EEG (and better correlated with peripheral signals like skin conductance).

Their combination places any emotion in a 2-D plane:
  high valence + high arousal = joyful, excited
  high valence + low arousal  = calm, content
  low  valence + high arousal = angry, anxious
  low  valence + low arousal  = sad, bored

Practical caveat for interpretation: because arousal is decoded from EEG far
more reliably than valence, treat an arousal reading as more trustworthy than a
valence reading of the same nominal confidence."""


GAP_EXPLANATION = """\
HOW TO READ THE GAP

Each 2-second window of the ad yields, per axis, the model's probability that
the viewer is in the class they actually reported (the ground truth). The gap is
  gap = 1 - P(reported class), averaged over the whole ad.
  gap near 0 : the EEG confirms the reported emotion throughout -> the neural
               signal strongly and consistently carries that emotion.
  gap near 1 : the EEG rarely confirms it -> the reported emotion is weakly or
               inconsistently reflected in the brain signal (or it varied a lot
               across the clip).
The between-viewer standard deviation says how consistent this is across the
audience: small = the ad affects everyone similarly; large = it polarises."""
