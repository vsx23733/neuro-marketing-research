"""
Step 6 -- LLM diagnosis of an ad's emotional gap report (local Ollama).

    # one ad
    python scripts/06_diagnose.py --split trial --trial 2
    # every ad in the split
    python scripts/06_diagnose.py --split trial --all
    # a different local model
    python scripts/06_diagnose.py --split trial --trial 2 --model mistral

Prerequisites:
    ollama serve                 (server running)
    ollama pull llama3.1         (or set --model to whatever you have)
    python scripts/04_gap_report.py --split trial   (gap reports must exist)

Writes, per ad:
    Data/REPORTS/diagnosis_<split>_ad<NN>.json   structured diagnosis
    Data/REPORTS/diagnosis_<split>_ad<NN>.txt    readable version
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config
from src.advisor import diagnose_ad, load_ad_metadata, save_diagnosis
from src.advisor.ollama_client import OllamaClient, OllamaConfig
from src.bridge.gap import build_reports
from src.utils import banner


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", choices=list(config.SPLIT_MODES), default="trial")
    p.add_argument("--trial", type=int, default=None, help="trial/ad id to diagnose")
    p.add_argument("--all", action="store_true", help="diagnose every ad in the split")
    p.add_argument("--model", default=config.OLLAMA_MODEL)
    p.add_argument("--temperature", type=float, default=config.OLLAMA_TEMPERATURE)
    p.add_argument("--objective", default=None,
                   help="campaign objective the recommendations optimise toward. "
                        "Default: maximise engagement (high arousal + positive valence).")
    a = p.parse_args()

    if not a.all and a.trial is None:
        raise SystemExit("Give --trial <id> or --all.")

    cfg = OllamaConfig(model=a.model, temperature=a.temperature)
    client = OllamaClient(cfg)
    if not client.ping():
        raise SystemExit(
            f"Cannot reach Ollama at {cfg.host}. Start it with `ollama serve`, "
            f"and make sure `{a.model}` is pulled (`ollama pull {a.model}`).")
    if a.model not in client.list_models():
        print(f"  warning: '{a.model}' not in local models {client.list_models()} -- "
              "Ollama may pull it on first use.")

    reports = build_reports(a.split, target="ground_truth")
    by_trial = {r.trial_id: r for r in reports}
    if not reports:
        raise SystemExit("No gap reports found -- run scripts/04_gap_report.py first.")

    targets = sorted(by_trial) if a.all else [a.trial]
    for tid in targets:
        if tid not in by_trial:
            print(f"  ad {tid}: no gap report, skipping")
            continue
        print(banner(f"DIAGNOSE ad {tid}  (split {a.split}, model {a.model})"))
        report = by_trial[tid]
        metadata = load_ad_metadata(tid)
        print(f"  {metadata.artist} - {metadata.title}" if metadata.title else f"  ad {tid}")
        diag = diagnose_ad(report, metadata, cfg=cfg, model=a.model, objective=a.objective)
        paths = save_diagnosis(diag)
        print(diag.to_text())
        print(f"\n  -> {paths['json']}")
        if diag.parse_warnings:
            print(f"  !! parse warnings: {diag.parse_warnings}")

    print("\nDone.")


if __name__ == "__main__":
    main()
