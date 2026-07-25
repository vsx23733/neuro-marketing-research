"""
Builds the (system, user) prompt pair for the LLM call.

Mode: DIAGNOSIS + RECOMMENDATIONS. The LLM first interprets what the gap report
reveals about the viewers' emotional response, then -- given a campaign
objective -- proposes concrete, grounded creative changes to move the response
toward that objective. Output is strict JSON so the result is parseable.
"""

from __future__ import annotations

from typing import Optional, Tuple

from ..bridge.gap import AdGapReport
from .metadata import AdMetadata
from .va_reference import GAP_EXPLANATION, VA_REFERENCE

# The default advertising objective when the caller gives none. This is what
# "better" means to the recommendations, so it must be explicit.
DEFAULT_OBJECTIVE = (
    "Maximise the ad's emotional engagement: sustain HIGH arousal (energy, "
    "alertness) together with POSITIVE valence (pleasant, likeable) across the "
    "whole clip, and reduce weak or inconsistent emotional moments."
)

SYSTEM_PROMPT = """\
You are a senior creative strategist with a background in EEG-based
neuromarketing. For one advertisement you receive:
  1. A NUMERIC EMOTIONAL GAP REPORT measured on real viewers from their EEG.
  2. Reference definitions of Valence and Arousal and their EEG correlates.
  3. A TEXT DESCRIPTION of the ad (you cannot see the video).
  4. A CAMPAIGN OBJECTIVE -- what the ad should achieve emotionally.

Do two things, in order:
  A. DIAGNOSE -- interpret what the measured response and its gaps reveal about
     how these viewers processed this ad.
  B. RECOMMEND -- propose concrete creative changes that move the emotional
     response toward the CAMPAIGN OBJECTIVE. Each recommendation must name a
     specific lever (pacing, music, cut, narrative, visual/colour, voiceover)
     and a concrete action, and tie its rationale to the numbers and the
     metadata (genre, tempo/mood tag, the highlight timing). You cannot see the
     video, so keep actions plausible for this kind of clip and say when a
     suggestion is a hypothesis to A/B test rather than a certainty.

TRANSCRIBE, DO NOT RE-DERIVE. The gap report already states, for each axis,
(a) the reported direction and (b) the confirmation strength (STRONG / MODERATE
/ WEAK / NEGLIGIBLE). Copy these EXACTLY into "reported_direction" and
"neural_confirmation". Do not compute your own -- a low or consistent emotion
level does NOT mean strong confirmation; confirmation is ONLY the label the
report gives, which comes from the gap. If the report says WEAK, you write weak.

Ground every statement in the data. Respect the reliability caveat that arousal
is decoded from EEG far more reliably than valence: never assert a valence
conclusion -- or lean a recommendation on valence -- with more confidence than
the gap and the valence-decoding limitation justify. Distinguish what the VIEWER
REPORTED feeling (ground truth) from how well the EEG CONFIRMS it (the gap).

OUTPUT FORMAT -- strict JSON, no prose outside the JSON object:
{
  "overall_assessment": "<2-3 sentences: how these viewers processed this ad>",
  "valence": {"reported_direction": "positive|negative|mixed",
              "neural_confirmation": "strong|moderate|weak",
              "interpretation": "<grounded, with the decoding caveat>"},
  "arousal": {"reported_direction": "high|low|mixed",
              "neural_confirmation": "strong|moderate|weak",
              "interpretation": "<grounded>"},
  "audience_consistency": "<consistent|mixed|polarised, justified by the between-viewer sd>",
  "key_observations": ["<observation grounded in a number>", "..."],
  "recommendations": [
    {"target_axis": "valence|arousal|both",
     "direction": "increase|decrease|stabilise",
     "lever": "pacing|music|cut|narrative|visual|voiceover|other",
     "action": "<concrete, specific instruction>",
     "rationale": "<why this moves the response toward the objective, tied to the numbers>"}
  ],
  "reliability_caveat": "<one sentence on how much to trust this, given per-window model accuracy and the valence limitation>"
}
Rules: 2 to 5 key_observations, 2 to 5 recommendations. Order recommendations
most impactful first. Valid JSON only, no trailing commas, no markdown."""


def build_prompt(
    report: AdGapReport,
    metadata: AdMetadata,
    objective: Optional[str] = None,
) -> Tuple[str, str]:
    user = "\n\n".join([
        VA_REFERENCE,
        GAP_EXPLANATION,
        "CAMPAIGN OBJECTIVE (what 'better' means for the recommendations)\n"
        + (objective or DEFAULT_OBJECTIVE),
        "NUMERIC EMOTIONAL GAP REPORT\n" + report.to_report_text(),
        "AD DESCRIPTION (external metadata -- the model that produced the gaps "
        "never saw this)\n" + metadata.to_text(),
        "Respond NOW with the JSON object only.",
    ])
    return SYSTEM_PROMPT, user
