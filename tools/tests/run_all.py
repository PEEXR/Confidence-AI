#!/usr/bin/env python3
"""Run every audit-repair test. Exit non-zero if any fails.

    python tools/tests/run_all.py

Needs numpy, pandas, scipy, scikit-learn, statsmodels, torch (CPU is fine) and
math_verify. Each test targets a specific finding of the August 2026 code audit
(audit_docs/AUDIT.md in git history, commit dc3101d).
"""
import subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TESTS = [
    ("test_tap.py", "AUDIT finding 1 — activation tap reads the last PROMPT token"),
    ("test_logprobs.py", "AUDIT finding 3 — sequence log-probs, against a real generate()"),
    ("test_entropy.py", "AUDIT finding 3 — math clustering, weighting, entropy normalisation"),
    ("test_analysis.py", "AUDIT findings 2, 4, 6, 7, 8, 9 — verbal axis, H2/H3, gates, grid"),
    ("test_config.py", "reasoning extension Phase 0 — seeding guard, inert fields, MODEL_EXEC"),
    ("test_graders.py", "reasoning extension Phase 1 — math grader hardening, tier set"),
    ("test_thinking.py", "reasoning extension Phase 2 — thinking toggles, split_thinking, registry"),
    ("test_vllm_backend.py", "reasoning extension Phase 3a — vLLM backend, budget forcing, visible-span logprobs, sample[0] EXTRACT, process separation"),
    ("test_dual_tap.py", "reasoning extension Phase 3b - VLM decoder resolution, dual-tap positions + extraction, per-tap labels/guards/p0, Gate 5.1"),
    ("test_analysis_modes.py", "reasoning extension Phase 4a - analysis keyed on (model, tier, thinking_mode), H1 complete-case, H3 pairs, contamination flag, regression covariates"),
    ("test_h5.py", "reasoning extension Phase 4b - H5 thinking effect (paired cluster bootstrap, Holm, sensitivities), H4 on post_think, fig7/fig8, t15-t17, Gate 5 block, repetition-loop heuristic"),
    ("test_off_nocot.py", "PLAN_v4 3.4 third arm off_nocot - prompt identity with on, tier/model filters, off semantics (vLLM, split, taps), Gate 5 pairs, H5 decomposition, t16b/fig9"),
    ("test_integration_fixes.py", "first end-to-end CPU run - EXTRA_MODEL_SPECS handshake to child processes, SMOKE entropy minimum"),
    ("test_parse_fallback.py", "PLAN_v4 3.4 bare-answer parse fallback - answer-only variants, parse_mode in graded rows, t17 bare_rate"),
    ("test_5a_tools.py", "reasoning extension Phase 5A - GPU tooling CPU logic: bench projection arithmetic, parity metrics + boundaries, CLI/worker commands"),
    ("test_base_stop.py", "PLAN_v4 3.4 base/PT stop rule - stop strings on PT only, id/logprob trimming, finish_reason, parse on trimmed text"),
]
fails = []

# The .ipynb is what runs on molab/Kaggle. An unsynced repo runs the OLD code
# while the diff shows the new — silent and expensive, so it is gated here.
print("\n=== notebook sync — confidence_pipeline.ipynb matches the .py", flush=True)
if subprocess.run([sys.executable, str(HERE.parent / "sync_notebook.py"), "--check"],
                  cwd=HERE.parents[1]).returncode != 0:
    fails.append("notebook sync")

for name, what in TESTS:
    print(f"\n=== {name} — {what}", flush=True)
    r = subprocess.run([sys.executable, str(HERE / name)], cwd=HERE.parents[1])
    if r.returncode != 0:
        fails.append(name)
print("\n" + "=" * 70)
n_checks = len(TESTS) + 1
print(f"{n_checks - len(fails)}/{n_checks} checks passed")
if fails:
    print("FAILED:", ", ".join(fails))
sys.exit(1 if fails else 0)
