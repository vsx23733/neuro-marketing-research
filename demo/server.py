"""
AI-CLINIC live demo -- FastAPI backend.

Everything up to the Gap Report is loaded once at startup from the already-
saved model outputs (Data/REPORTS/proba_*_trial.npz, metrics_*.json) -- it is
"live" in the sense of being real numbers from the trained pipeline, but it
costs no compute per click. The LLM advisor stage is genuinely live: each
request opens a real streaming call to a local Ollama server and forwards the
model's tokens to the browser as they are generated, then applies the same
fact-pinning the paper describes and reports exactly what was corrected.

Run:
    ollama serve                                  (separate terminal)
    uvicorn demo.server:app --reload --port 8000
Then open http://localhost:8000
"""

from __future__ import annotations

import json
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles

from src import config
from src.advisor import build_prompt, load_ad_metadata, parse_diagnosis
from src.advisor.ollama_client import OllamaClient, OllamaConfig
from src.bridge.gap import build_reports, window_frame

SPLIT = "trial"
STATIC_DIR = Path(__file__).resolve().parent / "static"

_reports: dict = {}
_metrics: dict = {}
_windows = None  # per-window DataFrame (gap_V/gap_A per subject/trial/window), cached at startup


def _load_metrics() -> None:
    for axis in ("valence", "arousal"):
        path = config.REPORTS_PATH / f"metrics_{axis}_{SPLIT}.json"
        _metrics[axis] = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not config.REPORTS_PATH.exists():
        raise RuntimeError(
            f"{config.REPORTS_PATH} not found. Train both axes on the '{SPLIT}' "
            f"split and run scripts/04_gap_report.py --split {SPLIT} first."
        )
    global _windows
    for r in build_reports(SPLIT, target="ground_truth"):
        _reports[r.trial_id] = r
    _windows = window_frame(SPLIT, "ground_truth")
    _load_metrics()
    yield


app = FastAPI(title="AI-CLINIC Live Demo", lifespan=lifespan)


def _num(x) -> Optional[float]:
    """metadata.xlsx numeric columns come back as numpy scalars (e.g. numpy.int64),
    which some jsonable_encoder versions don't know how to serialise -- normalise
    to a plain Python float (or None)."""
    return None if x is None else float(x)


def _report_summary(r) -> dict:
    return {
        "trial_id": r.trial_id,
        "gap_V": round(r.gap_V, 4), "gap_A": round(r.gap_A, 4),
        "gap_V_std": round(r.gap_V_std, 4), "gap_A_std": round(r.gap_A_std, 4),
        "direction_V": r.direction_word("V"), "direction_A": r.direction_word("A"),
        "confirmation_V": r.confirmation_word("V"), "confirmation_A": r.confirmation_word("A"),
        "n_viewers": r.n_viewers,
    }


def _sample_trace(trial_id: int, r) -> dict:
    """One representative viewer's per-window trace, for visualising the
    mean-over-windows step (gap_{s,t} = 1 - mean_w p_w) the Gap Report actually
    computes, instead of just showing its final number."""
    viewers = sorted(r.viewers, key=lambda v: abs(
        (v["gap_V"] + v["gap_A"]) / 2 - (r.gap_V + r.gap_A) / 2))
    subject_id = viewers[0]["subject_id"]
    sub = (_windows[(_windows["trial_id"] == trial_id) & (_windows["subject_id"] == subject_id)]
           .sort_values("window_id"))
    return {
        "subject_id": subject_id,
        "n_windows": int(len(sub)),
        "p_true_V": (1.0 - sub["gap_V"]).round(4).tolist(),
        "p_true_A": (1.0 - sub["gap_A"]).round(4).tolist(),
        "gap_V": round(float(1.0 - (1.0 - sub["gap_V"]).mean()), 4),
        "gap_A": round(float(1.0 - (1.0 - sub["gap_A"]).mean()), 4),
    }


def _prompt_sizes(r, meta) -> dict:
    """Character counts of the actual prompt this ad would send to the LLM,
    so the LLM-advisor stage's trace shows real sizes, not guessed ones."""
    system, user = build_prompt(r, meta)
    return {
        "model": config.OLLAMA_MODEL,
        "system_chars": len(system),
        "user_chars": len(user),
    }


def _get_report(trial_id: int):
    if trial_id not in _reports:
        raise HTTPException(404, f"ad {trial_id} is not in the held-out '{SPLIT}' split. "
                                  f"Choices: {sorted(_reports)}")
    return _reports[trial_id]


@app.get("/api/ads")
def list_ads():
    out = []
    for tid in sorted(_reports):
        meta = load_ad_metadata(tid)
        out.append({
            "trial_id": tid,
            "title": meta.title, "artist": meta.artist, "mood_tag": meta.mood_tag,
            **_report_summary(_reports[tid]),
        })
    return out


@app.get("/api/ads/{trial_id}")
def ad_detail(trial_id: int):
    r = _get_report(trial_id)
    meta = load_ad_metadata(trial_id)
    return {
        "trial_id": trial_id,
        "metadata": {
            "title": meta.title, "artist": meta.artist, "mood_tag": meta.mood_tag,
            "duration_s": float(meta.duration_s),
            "highlight_start_s": _num(meta.highlight_start_s),
            "youtube_link": meta.youtube_link,
            "online_avg_valence": _num(meta.online_avg_valence),
            "online_avg_arousal": _num(meta.online_avg_arousal),
        },
        "stages": {
            "feature_extraction": {
                "window_size_samples": config.WINDOW_SIZE,
                "step_size_samples": config.STEP_SIZE,
                "window_s": round(config.WINDOW_SIZE / 128, 3),
                "step_s": round(config.STEP_SIZE / 128, 3),
                "n_windows_per_trial": 488,
                "n_channels": config.N_CHANNELS,
                "n_bands": config.N_BANDS,
                "feature_dim": config.N_CHANNELS * config.N_BANDS,
            },
            "split": {
                "mode": SPLIT,
                "held_out_trials": list(config.HELD_OUT_TRIALS),
                "n_subjects": config.N_SUBJECTS,
                "n_trials": config.N_TRIALS,
                "description": "known viewer, unseen video (calibrated ad testing)",
            },
            "classifier": {
                "valence_model": "TabICL",
                "arousal_model": "feature_mlp",
                "valence_per_window_acc": _metrics.get("valence", {}).get("accuracy"),
                "arousal_per_window_acc": _metrics.get("arousal", {}).get("accuracy"),
                "valence_baseline": _metrics.get("valence", {}).get("majority_baseline"),
                "arousal_baseline": _metrics.get("arousal", {}).get("majority_baseline"),
                "sample_trace": _sample_trace(trial_id, r),
            },
            "gap_report": {
                **_report_summary(r),
                "viewers": sorted(
                    [{"subject_id": v["subject_id"], "gap_V": round(v["gap_V"], 4),
                      "gap_A": round(v["gap_A"], 4)} for v in r.viewers],
                    key=lambda v: v["subject_id"],
                ),
            },
            "llm": _prompt_sizes(r, meta),
        },
    }


@app.get("/api/ollama/status")
def ollama_status():
    client = OllamaClient()
    online = client.ping()
    return {
        "online": online, "model": config.OLLAMA_MODEL, "host": config.OLLAMA_HOST,
        "models": client.list_models() if online else [],
    }


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@app.get("/api/ads/{trial_id}/diagnose")
def diagnose(trial_id: int, model: Optional[str] = None, objective: Optional[str] = None):
    report = _get_report(trial_id)
    meta = load_ad_metadata(trial_id)
    cfg = OllamaConfig(model=model or config.OLLAMA_MODEL)
    client = OllamaClient(cfg)

    def gen():
        if not client.ping():
            yield _sse("error", {"message":
                f"Cannot reach Ollama at {cfg.host}. Start it with `ollama serve` first."})
            return

        system, user = build_prompt(report, meta, objective=objective)
        yield _sse("status", {"stage": "generating", "model": cfg.model})

        chunks: list = []
        try:
            for piece in client.chat_stream(system, user, model=cfg.model):
                chunks.append(piece)
                yield _sse("delta", {"text": piece})
        except Exception as e:
            yield _sse("error", {"message": str(e)})
            return

        raw = "".join(chunks)
        diag = parse_diagnosis(raw, trial_id, SPLIT, cfg.model)

        # Fact-pinning: capture what the LLM said BEFORE overwriting, so the
        # frontend can show exactly what was corrected (this is the paper's
        # central claim, made visible).
        corrections = []
        for axis, obj in (("V", diag.valence), ("A", diag.arousal)):
            canon_dir = report.direction_word(axis)
            canon_conf = report.confirmation_word(axis)
            name = "Valence" if axis == "V" else "Arousal"
            if obj.reported_direction and obj.reported_direction.lower() != canon_dir:
                corrections.append({"axis": name, "field": "direction",
                                     "llm_said": obj.reported_direction, "computed": canon_dir})
            if obj.neural_confirmation and obj.neural_confirmation.lower() != canon_conf:
                corrections.append({"axis": name, "field": "confirmation",
                                     "llm_said": obj.neural_confirmation, "computed": canon_conf})
            obj.reported_direction = canon_dir
            obj.neural_confirmation = canon_conf

        yield _sse("final", {
            "diagnosis": diag.to_dict(),
            "corrections": corrections,
            "parse_warnings": diag.parse_warnings,
        })

    return StreamingResponse(gen(), media_type="text/event-stream",
                              headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")
