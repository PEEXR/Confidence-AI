"""Rerun the Qwen2.5-0.5B/1.5B-Instruct CoT tiers (C1-C3) with a 4096-token answer cap.

Reuses prod500's frozen question bank (auto-copied into confidence_out/prod500_recap/data
by seed_from_base_run at import). The "data" stage is dropped so the bank is read, never rebuilt
(its manifest lists all six tiers, which would not match ONLY_TIERS and trigger a rebuild).
"""
from dataclasses import replace
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from confidence_pipeline import CFG, JUDGE, run_pipeline

RECAP_CFG = replace(
    CFG,
    ONLY_MODELS=("qwen2.5-0.5b-instruct", "qwen2.5-1.5b-instruct"),
    ONLY_TIERS=("C1", "C2", "C3"),
    STAGES=tuple(s for s in CFG.STAGES if s != "data"),
)

if __name__ == "__main__":
    print(f"run {RECAP_CFG.RUN_NAME}  config {RECAP_CFG.hash()}")
    run_pipeline(RECAP_CFG, JUDGE)
