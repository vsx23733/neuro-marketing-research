"""
Stage 6 -- the LLM advisor.

Turns an ad's Gap Report + the Valence/Arousal reference + the video metadata
into a structured, JSON diagnostic interpretation via a local Ollama model.
"""

from .diagnosis import Diagnosis, parse_diagnosis, save_diagnosis
from .metadata import AdMetadata, load_ad_metadata
from .ollama_client import OllamaClient, OllamaConfig, OllamaError
from .prompt_builder import build_prompt

__all__ = [
    "AdMetadata", "load_ad_metadata",
    "build_prompt",
    "OllamaClient", "OllamaConfig", "OllamaError",
    "Diagnosis", "parse_diagnosis", "save_diagnosis",
    "diagnose_ad",
]


def diagnose_ad(report, metadata, cfg=None, model=None, objective=None):
    """One-shot: build the prompt, call Ollama, parse, then pin the factual fields.

    The reported direction and confirmation strength are computed deterministically
    from the gap report, so we OVERWRITE whatever the LLM wrote for those two
    fields with the canonical values. This makes them correct regardless of the
    model (small local models mis-read them), and confines the LLM's role to what
    it is actually for: interpretation and recommendations. Any disagreement is
    logged as a parse warning so you can see how often the model slips.
    """
    client = OllamaClient(cfg)
    system, user = build_prompt(report, metadata, objective=objective)
    raw = client.chat(system, user, model=model)
    diag = parse_diagnosis(raw, report.trial_id, report.split_mode,
                           model or client.cfg.model)

    for axis, obj in (("V", diag.valence), ("A", diag.arousal)):
        canon_dir = report.direction_word(axis)
        canon_conf = report.confirmation_word(axis)
        name = "Valence" if axis == "V" else "Arousal"
        if obj.reported_direction and obj.reported_direction.lower() != canon_dir:
            diag.parse_warnings.append(
                f"{name} direction '{obj.reported_direction}' from LLM overridden "
                f"to '{canon_dir}' (computed).")
        if obj.neural_confirmation and obj.neural_confirmation.lower() != canon_conf:
            diag.parse_warnings.append(
                f"{name} confirmation '{obj.neural_confirmation}' from LLM overridden "
                f"to '{canon_conf}' (computed).")
        obj.reported_direction = canon_dir
        obj.neural_confirmation = canon_conf

    return diag
