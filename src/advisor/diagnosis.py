"""
Tolerant parsing of the LLM's JSON diagnosis + persistence.

Never raises on malformed model output: problems accumulate in
``parse_warnings`` so a bad generation is visible, not fatal.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..config import REPORTS_PATH

_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


@dataclass
class AxisDiagnosis:
    reported_direction: str = ""
    neural_confirmation: str = ""
    interpretation: str = ""


@dataclass
class Recommendation:
    target_axis: str = ""       # valence | arousal | both
    direction: str = ""         # increase | decrease | stabilise
    lever: str = ""             # pacing | music | cut | narrative | visual | voiceover | other
    action: str = ""
    rationale: str = ""


@dataclass
class Diagnosis:
    trial_id: int
    split_mode: str
    model: str
    overall_assessment: str = ""
    valence: AxisDiagnosis = field(default_factory=AxisDiagnosis)
    arousal: AxisDiagnosis = field(default_factory=AxisDiagnosis)
    audience_consistency: str = ""
    key_observations: List[str] = field(default_factory=list)
    recommendations: List[Recommendation] = field(default_factory=list)
    reliability_caveat: str = ""
    parse_warnings: List[str] = field(default_factory=list)
    raw_text: str = ""

    def to_dict(self) -> dict:
        d = asdict(self)
        d.pop("raw_text", None)
        return d

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)

    def to_text(self) -> str:
        lines = [
            f"EMOTIONAL DIAGNOSIS -- ad {self.trial_id} (split {self.split_mode}, model {self.model})",
            "",
            "OVERALL", f"  {self.overall_assessment}",
            "",
            f"VALENCE  [{self.valence.reported_direction} | neural confirmation: {self.valence.neural_confirmation}]",
            f"  {self.valence.interpretation}",
            f"AROUSAL  [{self.arousal.reported_direction} | neural confirmation: {self.arousal.neural_confirmation}]",
            f"  {self.arousal.interpretation}",
            "",
            f"AUDIENCE CONSISTENCY: {self.audience_consistency}",
        ]
        if self.key_observations:
            lines += ["", "KEY OBSERVATIONS"] + [f"  - {o}" for o in self.key_observations]
        if self.recommendations:
            lines += ["", "RECOMMENDATIONS"]
            for i, r in enumerate(self.recommendations, 1):
                head = f"  {i}. [{r.target_axis} {r.direction} | {r.lever}] {r.action}"
                lines.append(head)
                if r.rationale:
                    lines.append(f"       -> {r.rationale}")
        if self.reliability_caveat:
            lines += ["", "RELIABILITY", f"  {self.reliability_caveat}"]
        if self.parse_warnings:
            lines += ["", "PARSE WARNINGS"] + [f"  - {w}" for w in self.parse_warnings]
        return "\n".join(lines)


def _extract_json(text: str) -> Optional[dict]:
    if not text:
        return None
    candidates = [text.strip(), *[m.strip() for m in _FENCE.findall(text)]]
    first, last = text.find("{"), text.rfind("}")
    if first != -1 and last > first:
        candidates.append(text[first:last + 1])
    for c in candidates:
        try:
            obj = json.loads(c)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    return None


def _s(v: Any) -> str:
    return "" if v is None else str(v).strip()


def _axis(obj: Any) -> AxisDiagnosis:
    if not isinstance(obj, dict):
        return AxisDiagnosis()
    return AxisDiagnosis(
        reported_direction=_s(obj.get("reported_direction")),
        neural_confirmation=_s(obj.get("neural_confirmation")),
        interpretation=_s(obj.get("interpretation")),
    )


def parse_diagnosis(text: str, trial_id: int, split_mode: str, model: str) -> Diagnosis:
    d = Diagnosis(trial_id=trial_id, split_mode=split_mode, model=model, raw_text=text or "")
    obj = _extract_json(text)
    if obj is None:
        d.parse_warnings.append("Could not extract a JSON object from the LLM output.")
        return d

    d.overall_assessment = _s(obj.get("overall_assessment"))
    d.valence = _axis(obj.get("valence"))
    d.arousal = _axis(obj.get("arousal"))
    d.audience_consistency = _s(obj.get("audience_consistency"))
    d.reliability_caveat = _s(obj.get("reliability_caveat"))

    obs = obj.get("key_observations")
    if isinstance(obs, list):
        d.key_observations = [_s(o) for o in obs if _s(o)]
    elif obs:
        d.key_observations = [_s(obs)]
        d.parse_warnings.append("key_observations was not a list; coerced.")

    recs = obj.get("recommendations")
    if isinstance(recs, list):
        for item in recs:
            if not isinstance(item, dict):
                d.parse_warnings.append("a recommendation was not an object; dropped.")
                continue
            action = _s(item.get("action"))
            if not action:
                d.parse_warnings.append("a recommendation had no action; dropped.")
                continue
            d.recommendations.append(Recommendation(
                target_axis=_s(item.get("target_axis")),
                direction=_s(item.get("direction")),
                lever=_s(item.get("lever")),
                action=action,
                rationale=_s(item.get("rationale")),
            ))
    elif recs:
        d.parse_warnings.append("recommendations was not a list.")

    if not d.overall_assessment:
        d.parse_warnings.append("overall_assessment missing.")
    if not d.recommendations:
        d.parse_warnings.append("no recommendations produced.")
    return d


def save_diagnosis(d: Diagnosis, reports_dir: Path = REPORTS_PATH) -> Dict[str, Path]:
    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    stem = f"diagnosis_{d.split_mode}_ad{d.trial_id:02d}"
    json_path = reports_dir / f"{stem}.json"
    txt_path = reports_dir / f"{stem}.txt"
    json_path.write_text(d.to_json(), encoding="utf-8")
    txt_path.write_text(d.to_text(), encoding="utf-8")
    return {"json": json_path, "txt": txt_path}
