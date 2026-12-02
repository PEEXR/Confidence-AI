# Phase 5A runbook (Molab, 1x RTX PRO 6000 Blackwell 96 GB)

Spec: `docs/extensions_instructions_for_claude_agent.md` section 3 and Phase 5A; `docs/PLAN_v4.md` sections 3.3, 4, 7, 9.
Hard stop: do not start the full N=500 run until the five checks below pass and the results are reviewed.

## 0. Layout

Two notebooks, two SEPARATE GPU sessions. One GPU does not hold two 27-31B bf16 models (about 56-62 GB of weights each) plus KV cache at `VLLM_GPU_MEM_UTIL=0.90`, so never run A and B on the same card at the same time.

| Notebook | Models | Modes |
|---|---|---|
| A (Qwen) | `qwen3.5-0.8b`, `qwen3.5-27b`, `qwen3.8-27b` (5A subset) | off + on (+ off_nocot on C-tiers) |
| B (Gemma 4) | `gemma4-12b-it`, `gemma4-31b-it`; `gemma4-12b-pt`, `gemma4-31b-pt` | it: off + on (+ off_nocot on C-tiers); pt: off only |

Disk: about 60 GB per 27-31B checkpoint in the HF cache (A about 130 GB with both 27B; B about 105 GB with 31B-it plus the 12B and PT checkpoints). Put `HF_HOME` on the big volume, not on the output volume. The pipeline keeps its cache in `./hf_cache` on Molab. Free about 50 GB for activations and raw output on each session.
VRAM: expect 85-90 GB device-wide in vLLM (it takes 90% of the card by design). The HF extract/parity step needs about 60 GB for a 27-31B model.

All commands run from the repo root in a shell. Molab notebooks are marimo, which has no `!` shell lines: use the marimo terminal, or run each command from a cell with `subprocess.run(cmd, shell=True)`. Install the pipeline into its own venv (e.g. `uv venv /tmp/ca-venv --python 3.12`) so vLLM's pinned torch cannot replace the notebook kernel's torch. Every python call uses `PYTHONUTF8=1`.

## 1. Environment (each session)

Shortcut: `tools/molab_bootstrap.sh <hf repo ids...>` does all of this (clone, venv with the pinned versions below, FlashInfer kernels from FlashInfer's own index, parallel weight downloads) and is safe to re-run. About 8 minutes on Molab for the three 27-31B checkpoints (~600 MB/s). Molab deletes files over 1 GB at shutdown and stops notebooks idle for 90 minutes (12 hours max), so weights are re-downloaded each session and outputs must be copied off the box before it stops.

```bash
git clone -b feat/reasoning-extension https://github.com/PEEXR/Confidence-AI.git && cd Confidence-AI
export CODE_SHA=$(git rev-parse HEAD)          # pipeline records it in provenance; do not skip
echo $CODE_SHA                                  # paste this in your report
export HF_TOKEN=hf_xxx                          # optional: none of the 10 repos was gated in Dec 2026, but a token avoids download rate limits
pip install "vllm==<PIN-ME>"                    # PIN: the vLLM release that supports Qwen3.5/3.8 + Gemma 4 on Blackwell; write the version down
pip install "transformers>=5.15" accelerate flash-linear-attention causal-conv1d
# Verified on Molab (Dec 2026): vllm 0.34.0 / torch 2.14.0+cu130 / transformers 5.22.2 / fla 0.6.0.
# causal-conv1d did not build from source there (sm_120); transformers then uses its torch
# fallback for the Qwen short convolution - correct, slower HF extraction only.
```

Verify (all four lines must print without error):

```bash
PYTHONUTF8=1 python -c "import vllm, transformers, torch; print(vllm.__version__, transformers.__version__, torch.__version__, torch.cuda.get_device_name(0))"
PYTHONUTF8=1 python -c "import fla; print('fla ok', fla.__version__)"
PYTHONUTF8=1 python -c "import causal_conv1d; print('causal_conv1d ok')"
PYTHONUTF8=1 python -c "from causal_conv1d import causal_conv1d_fn; from fla.ops.gated_delta_rule import chunk_gated_delta_rule; print('kernels import ok')"
```

If `fla` or `causal_conv1d` fails to import, the Qwen HF prefill falls back to a slow path (transformers warns "fast path is not available"). Stop and fix; do not continue (check 1 requires this).
Record `pip freeze | grep -iE "vllm|transformers|torch|flash|fla|causal"` for the report.

Config overrides are passed as JSON, no file edits needed. Define once per shell:

```bash
export RUN=pilot5a
cfg() { echo "{\"RUN_NAME\":\"$RUN\",$1}"; }   # usage: CONFIDENCE_CFG_JSON=$(cfg '"N_PILOT":50') ...
# All six tiers (no ONLY_TIERS): Gate 5's pre_think identity is only testable on R1-R3, and R rows cost ~7 tokens.
# Never change the tier set after section 2: the bank manifest records it, and a mismatch rebuilds the bank.
```

## 2. Freeze the question bank (once, before anything else)

Run in notebook A only:

```bash
CONFIDENCE_CFG_JSON=$(cfg '"N_PER_CELL":100,"N_PILOT":50,"N_AGREEMENT":50,"N_MANUAL_CHECK":50') \
  PYTHONUTF8=1 python confidence_pipeline.py --phase data
sha256sum confidence_out/$RUN/data/question_bank.json
```

Copy `confidence_out/$RUN/data/` into notebook B's session at the same path and compare `sha256sum`. Do not rebuild it in B. Every later command in A and B uses the same `RUN` and the same N_* values.

## 3. Check 1 - smoke (5 questions/cell) and kernel check

Per notebook, its own models. Smoke uses a separate run name so it cannot touch the pilot bank:

```bash
# A
CONFIDENCE_CFG_JSON='{"RUN_NAME":"smoke5a","N_PILOT":5,"N_PER_CELL":5,"N_AGREEMENT":5,"N_MANUAL_CHECK":5,"N_SAMPLES":3,"N_BOOTSTRAP":200,"ONLY_TIERS":["C3","C4"],"ONLY_MODELS":["qwen3.5-0.8b","qwen3.5-27b"],"COMMIT_CELLS_OUTSIDE_BAND":true,"USE_NLI_FALLBACK":false}' \
  PYTHONUTF8=1 python confidence_pipeline.py 2>&1 | tee smoke5a_A.log
# B: same, with "ONLY_MODELS":["gemma4-12b-it","gemma4-31b-it"] and tee smoke5a_B.log
```

Pass when the run finishes, and in `confidence_out/smoke5a/`: raw gens exist for `on` and `off`, `activations/*__pre_think.npz` and `*__post_think.npz` exist (for Gemma `off`, a missing tap is recorded, not an error), no `Traceback` in the log, and a second identical launch resumes without regenerating (checkpoint resume: the log shows `todo=0`). Check Gemma `on` raw text contains the channel tokens (`skip_special_tokens=False`): `grep -c "<|channel>" confidence_out/smoke5a/raw/sample/gemma4-31b-it/on/*.jsonl`.

## 4. Check 2 - vLLM vs HF logprob parity

Each model gets two fresh processes (vLLM, then HF). Pass rule: per-token MAE <= 0.05 nats and sequence-mean Spearman >= 0.99, normal and forced rows each.

```bash
# A
PYTHONUTF8=1 python tools/parity_check.py --run-name $RUN --models qwen3.5-0.8b --out confidence_out/$RUN/parity_A
# B
PYTHONUTF8=1 python tools/parity_check.py --run-name $RUN --models gemma4-12b-it --out confidence_out/$RUN/parity_B
```

Output: `parity_X/parity.json` (and per-model `vllm_rows.json` / `hf_rows.json`). The script exits 1 on FAIL and prints per-group MAE/rho. Also run it for `qwen3.5-27b` / `gemma4-31b-it` if time allows (add `--models ... --out .../parity_A_27b`). If the bank is missing it falls back to built-in questions and says nothing; use the run's bank.

## 5. Check 3 - throughput and thinking-budget benchmark

Needs the frozen bank (section 2). Takes the most GPU time: per model it runs thinking-on at 2048 and 4096 plus an off reference, 20 items x 10 samples per tier.

```bash
# A
PYTHONUTF8=1 python tools/bench_throughput.py --run-name $RUN --models qwen3.5-27b qwen3.8-27b \
  --budgets 2048 4096 --tiers C3 C4 --n-items 20 --n-samples 10 --out confidence_out/$RUN/bench_A
# B
PYTHONUTF8=1 python tools/bench_throughput.py --run-name $RUN --models gemma4-31b-it \
  --budgets 2048 4096 --tiers C3 C4 --n-items 20 --n-samples 10 --out confidence_out/$RUN/bench_B
```

Output: `bench.json`, `bench.md` (tok/s, forced_close_rate, answer_truncated_rate, loop rate, thinking-token mean/median/p95, close-found rate, peak VRAM, GPU-hour projection with its assumptions). Add `R1` to `--tiers` if you want a measured retrieval family; otherwise retrieval is an upper-bound assumption (stated in `bench.md`). Adjust `--c-pass-frac` once check 4 shows the real Format C pass share.

## 6. Check 4 - N=50 pilot (all six tiers)

`N_PILOT=50` on all six tiers (C3/C4 carry the cost; R1-R3 are needed for Gate 5 identity), `MAX_THINKING_TOKENS=4096` (the default; re-run only if check 3 shows 4096 is budget-dominated). Full pipeline per notebook, then merge for the analysis pass.

```bash
# A  (use "ONLY_MODELS":["qwen3.5-0.8b","qwen3.5-2b","qwen3.5-4b","qwen3.5-9b","qwen3.5-27b","qwen3.8-27b"] for the small-model guard check; 5A minimum is the 27B pair + 0.8b)
CONFIDENCE_CFG_JSON=$(cfg '"N_PER_CELL":100,"N_PILOT":50,"N_AGREEMENT":50,"N_MANUAL_CHECK":50,"MAX_THINKING_TOKENS":4096,"ONLY_MODELS":["qwen3.5-0.8b","qwen3.5-27b","qwen3.8-27b"],"STAGES":["pilot","verbal","forced","sample","extract"]') \
  PYTHONUTF8=1 python confidence_pipeline.py 2>&1 | tee pilot5a_A.log
# B  (same, "ONLY_MODELS":["gemma4-12b-it","gemma4-31b-it"], log pilot5a_B.log)
```

(`PHASE` defaults to `all`: generation and extraction each run in their own child process.)
Then copy B's `confidence_out/$RUN/{raw,activations,derived}` into A's session (same paths; filenames are disjoint per model/tier/mode) and run the analysis once:

```bash
CONFIDENCE_CFG_JSON=$(cfg '"N_PER_CELL":100,"N_PILOT":50,"N_AGREEMENT":50,"N_MANUAL_CHECK":50,"STAGES":["grade","entropy","probe","calibrate","stats","figures","tables","report"]') \
  PYTHONUTF8=1 python confidence_pipeline.py --phase analysis 2>&1 | tee pilot5a_analysis.log
```

Read from `confidence_out/$RUN/tables/t17_pilot_summary.csv`: accuracy and `in_band` of the 27B/31B cells in 25-80%, which small-model cells tripped the class-balance guard (`n_class_balance_skips`), `p0_auroc_pre_think` / `p0_auroc_post_think` within |AUROC-0.5| <= 0.10 on every VLM checkpoint, forced_close/answer_truncated/loop rates. With 100 items per cell the probe may skip cells for size (`derived/probe_skipped.json`); report that rather than raising N silently.
Gate 1 pre-check: fill 50 rows of `tables/gate1_manual_check_sheet.csv` across C3/C4 (grade by hand: correct / incorrect / grader-wrong) and report the disagreement count.
Logprob parity columns in t17 stay NaN (pipeline does not read parity.json yet); the numbers come from `parity.json`.

## 7. Check 5 - Gate 4 verbal degeneracy on Gemma 4 PT (notebook B, thinking off)

```bash
CONFIDENCE_CFG_JSON=$(cfg '"N_PER_CELL":100,"N_PILOT":50,"N_AGREEMENT":50,"ONLY_MODELS":["gemma4-12b-pt","gemma4-31b-pt"],"STAGES":["pilot","verbal"],"PHASE":"gen"') \
  PYTHONUTF8=1 python confidence_pipeline.py --phase gen 2>&1 | tee gate4_pt.log
PYTHONUTF8=1 python - <<'PY'
import json, glob, collections
for m in ("gemma4-12b-pt", "gemma4-31b-pt"):
    c = collections.Counter()
    for f in glob.glob(f"confidence_out/pilot5a/raw/verbal/{m}/off/*.jsonl"):
        for line in open(f, encoding="utf-8"):
            r = json.loads(line)
            if r["variant"] == "B" and isinstance(r.get("parsed"), dict) and r["parsed"].get("bucket") is not None:
                c[r["parsed"]["bucket"]] += 1
    print(m, "distinct Format-B buckets:", len(c), dict(c), "PASS" if len(c) >= 3 else "FAIL (< MIN_DISTINCT_VERBAL=3)")
PY
```

## 8. Send back for the go/no-go review

From notebook A's merged `confidence_out/pilot5a/` (plus B's items):

1. `tables/t17_pilot_summary.csv` (and `.tex` if present)
2. `gate5_thinking_pipeline` block: `python -c "import json;print(json.dumps(json.load(open('confidence_out/pilot5a/meta/final_report.json'))['gate5_thinking_pipeline'],indent=1))"`, and `derived/gate5_pre_think_identity.json`
3. `bench_A/bench.json`, `bench_A/bench.md`, `bench_B/bench.json`, `bench_B/bench.md`
4. `parity_A/parity.json`, `parity_B/parity.json`
5. Logs: `smoke5a_A.log`, `smoke5a_B.log`, `pilot5a_A.log`, `pilot5a_B.log`, `pilot5a_analysis.log`, `gate4_pt.log`, and `confidence_out/pilot5a/logs/events.jsonl`
6. The Gate 4 PT distinct-bucket printout, the Gate 1 hand-check count, `$CODE_SHA`, and the `pip freeze` line
7. `tables/gate1_manual_check_sheet.csv` after your 50 rows are filled

Do not edit `docs/PLAN_v4.md` or the `[5A]` Config knobs (`MAX_THINKING_TOKENS`, `GATE5_*`); they are frozen after review.
