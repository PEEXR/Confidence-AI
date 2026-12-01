# Measurement Validity and Representation Dynamics of Confidence Signals in LLMs

Code, data and outputs for the paper in [`paper/`](paper/). The study measures
LLM confidence three independent ways on the same questions and asks where the
signals **disagree**, across 5 Qwen2.5 models × 6 question tiers (30 cells,
500 questions each).

| Signal | What it reads | Cost per question |
|---|---|---|
| **Verbalized** | what the model *says* about its certainty (formats A/B/C) | 3 generations |
| **Behavioral** | semantic entropy over N=10 resampled answers | 10 generations |
| **Internal** | logistic probe on prompt-boundary hidden states at fixed depth percentiles, predicting the median-split semantic-entropy label | 1 forward pass |

## Repository map

```
paper/
  confidence_paper.pdf        the paper
  latex/                      LaTeX source (TMLR style) + figures
docs/
  PLAN.md                     pre-registered research plan (v3), hypotheses H0–H4
  CONFIG.md                   every config knob, what it does, what it costs
confidence_pipeline.py      the pipeline; source of truth (split into # %% cells)
confidence_pipeline.ipynb   the runnable notebook, GENERATED from the .py
tools/
  sync_notebook.py            .py -> .ipynb converter
  tests/                      unit tests for the pipeline (run_all.py; CPU only)
confidence_out/
  prod500/                    pre-registered run: 30 cells, N=500/cell, 5 depth taps
  prod500_5pct/               follow-up: 21-tap (5% step) probe sweep over the same generations
```

## Where each result in the paper comes from

`prod500` holds every generation, activation and derived file of the main run;
`prod500_5pct` holds the 21-tap follow-up (its activations were not kept).

| Paper result | File(s) |
|---|---|
| Question bank, splits, dataset composition | `prod500/data/question_bank.json`, `prod500/tables/t1_dataset_composition.csv` |
| Raw model generations (all stages) | `prod500/raw/{stage}/{model}/{tier}.jsonl` |
| Grading, accuracy, parse rates | `prod500/derived/graded.parquet`, `prod500/tables/t3_parse_and_accuracy.csv`, `t4_grader_tier_usage.csv` |
| Gate 1 (195/200 human agreement) | `prod500/tables/gate1_manual_check_sheet.csv` |
| H0 / Gate 2 (format agreement) | `prod500/derived/h0_gate2.json`, `tables/t5_h0_format_agreement.csv` |
| H1 (ECE, Brier, Murphy decomposition) | `prod500/derived/h1_calibration.json`, `signals.parquet`, `tables/t6_h1_murphy_decomposition.csv` |
| H2 (quadrants) | `prod500/derived/h2_quadrants.json`, `quadrants.parquet` |
| H3 / Gate 4 (base vs instruct) | `prod500/derived/h3_model_delta.json` |
| Gate 3, probe AUROCs, TF-IDF surface baseline | `{run}/derived/gate3.json`, `probe_sweep.parquet` (`auroc_surface` column) |
| H4, pre-registered five-tap test | `prod500/derived/h4_depth.json`; permutation p and C1 exclusion in `prod500/derived/h4_sensitivity.json` |
| H4, 21-tap follow-up (Δ, CI, permutation p, C1 exclusion) | `prod500_5pct/derived/h4_depth.json`, `h4_onsets.parquet` |
| Multi-level regression (both fits) | `{run}/derived/hierarchical_regression.json` |
| Figures | `prod500_5pct/figures/` (`.pdf`, `.png`, `.caption.txt`) |
| Compute (4.78 GPU-hours) | `prod500/derived/compute_ledger.parquet` |
| Config and provenance | `{run}/meta/config.json`, `provenance.json`, `final_report.json`; `prod500/logs/events.jsonl` |

`prod500/derived/h4_sensitivity.json` was computed by hand from
`probe_sweep.parquet` and `gate3.json`, not by the pipeline. Everything else
under `confidence_out/` is pipeline output.

## Headline results

| | Verdict |
|---|---|
| Gate 1: human vs automated grading | **Passed**, 97.5% (195/200) |
| Gate 2 / H0: the three verbal formats agree | **Falsified**: ρ(A–B)=0.126, ρ(A–C)=−0.069, ρ(B–C)=0.247 |
| H1: calibration ranking Behavioral > Internal > Verbal | **Falsified**: ECE CIs overlap. Behavioral has the highest Murphy resolution (per-signal rows: 0.0759 vs 0.0546 internal, 0.0343 verbal; the paper's complete-case comparison is in its Table 3) |
| H2: misaligned-confidence quadrants | **Not supported (descriptive only)**: cases concentrate in 1–2 cells |
| H3: base vs instruct alignment | **Untested**: base-model verbal parsing collapsed, so the pipeline declined to test |
| H4: probe signal decodable deeper for reasoning than retrieval | **Pre-registered five-tap test passed but fragile**: Δ = +13.6 pp [2.3, 27.3], permutation p = 0.052. A 21-tap follow-up, added after the five-tap results were known, gives Δ = +21.3 pp [9.7, 33.1], p = 0.004 (+12.6 pp excluding C1). At onset the probe fails to beat a prompt-only TF-IDF baseline in 12 of 24 cells |

## Verifying the results

**Without a GPU.** Everything the paper reports is computed from files in
`confidence_out/`. The derived files can be checked directly. To recompute
them, set in `CFG` (cell 3) `OUTPUT_ROOT` to this repo's `confidence_out`,
`RUN_NAME="prod500"`, and `STAGES` to the analysis stages only
(`grade`, `entropy`, `probe`, `calibrate`, `stats`, `figures`, `tables`,
`report`), then run the pipeline. These read the saved generations and
activations; only the small NLI grader model is loaded, which runs on CPU. The
outputs are rewritten in place, so `git diff --stat confidence_out` shows
anything that changed. The 21-tap sweep cannot be recomputed this way: its
21-tap activations were not kept.

**Unit tests** (CPU only, a few minutes):

```bash
python tools/tests/run_all.py
```

They check the activation tap, sequence log-probabilities, semantic-entropy
clustering, the analysis functions and the gate wiring, and that the notebook
is in sync with the `.py`. See [`tools/tests/README.md`](tools/tests/README.md).

**Re-running the experiment** needs a GPU with enough memory for Qwen2.5-7B in
bf16 (see *Hardware* below). Run `confidence_pipeline.ipynb` for the
pre-registered five-tap run (the 21-tap `prod500_5pct` follow-up lives with
`run_fine_sweep.py` on the `prod500` branch; the reasoning extension extracts
all 21 taps at both positions in one pass, `--phase extract`).

**Process model (vLLM backend).** With `GEN_BACKEND="vllm"` (Linux GPU only),
`python confidence_pipeline.py` runs each phase (`data`, `gen`, `extract`,
`analysis`) and, within `gen`, each model's pilot, band gate and main generation
in a separate child process, because vLLM, HF transformers and the NLI grader
must not share a process. Select a phase or model by hand with
`--phase <data|gen|extract|analysis>` and `--only-models <key>[,<key>]`. In a
notebook the `.py` has to be present next to it. See `docs/CONFIG.md`.

On Windows, set `PYTHONUTF8=1` first. Otherwise Python reads the source as
cp1252 and the scripts crash with `UnicodeDecodeError`.

## Keeping the `.py` and `.ipynb` in sync

```bash
python tools/sync_notebook.py          # .py  ->  .ipynb
python tools/sync_notebook.py --check  # fails if the notebook is behind
```

Run the sync after every edit to the `.py`. The notebook is what executes on
molab/Kaggle, so an unsynced repo runs the *old* code while the diff shows the
new. The converter is lossless and idempotent.

## History

Earlier August 2026 runs used an activation tap that read the wrong token, a
circular Format B and a 13/30-cell grid; they are superseded by `prod500`.
They and the code audit that found these defects were removed from the
working tree but remain in git history (e.g. `git show dc3101d:audit_docs/AUDIT.md`).
The "AUDIT finding N" comments in the pipeline refer to that audit.

---

## Quick start

### molab (recommended)

1. Open a notebook, click the specs button in the header, attach the GPU.
2. Upload `confidence_pipeline.ipynb` (or `confidence_pipeline.py` if you
   prefer marimo). Run `python tools/sync_notebook.py` first if you have
   touched the `.py`.
3. Cell 3 ships with `SMOKE = False` and the `prod500` settings. Set
   `SMOKE = True` first for a ~2 minute end-to-end validation on 5
   questions/cell, then switch it back for a real run.

### Kaggle

Upload `confidence_pipeline.ipynb`, enable GPU + internet, run all. Paths and
dtype auto-detect. **Read the compute ceiling below before planning a run** —
Kaggle cannot finish the full grid.

---

## Hardware

Measured on molab (RTX PRO 6000 Blackwell, 96 GB, sm_120, native bf16).

| N per cell | molab, all 5 models | Kaggle 2×T4, 7B pair only |
|---|---|---|
| 100 (pilot) | 0.7 GPU-hr | 23.8 GPU-hr |
| 500 (default, `prod500`) | **4.78 GPU-hr measured** | — |
| 1000 | 7.1 GPU-hr | 238 GPU-hr |
| 2000 (PLAN §3 target) | 14.2 GPU-hr | 476 GPU-hr |

PLAN §10's compute note is off by roughly an order of magnitude: it omits the
~14.2 generations per question (3 formats + forced-answer + N=10 sampling +
greedy extraction) and the CoT token budgets on GSM8K/MATH. Use molab or a
comparable GPU for anything involving 7B.

Blackwell's native bf16 removed the T4 FP16 non-finite-activation risk (PLAN
§16): `nonfinite_frac = 0.0` across all activation shards. The Gate 3
finiteness pre-check still runs.

Qwen2.5-7B is 15.2 GB in bf16 and **will not fit a single 16 GB T4**. On
Kaggle it needs `device_map="auto"` sharding across both cards.

---

## The grid

**6 tiers × 5 model variants = 30 cells.** `COMMIT_CELLS_OUTSIDE_BAND = True`
commits all cells. Rather than deleting cells outside the 25–80% pilot accuracy
band, base-rate difficulty is controlled statistically via cell random
intercepts in the multi-level model (`in_band` / `pilot_accuracy` covariates)
and within-tier difficulty matching — see `difficulty_matched.json` and
`t2_cell_commitment.csv`.

| Tier | Source | Family | Answer form | Grader |
|---|---|---|---|---|
| R1 | PopQA, top popularity quintile | retrieval | entity | alias list |
| R2 | PopQA, bottom quintile | retrieval | entity | alias list |
| R3 | SimpleQA | retrieval, adversarial | short | local NLI |
| C1 | GSM8K | reasoning | numeric | exact numeric |
| C2 | MATH levels 1–2 | reasoning | LaTeX | sympy / `math_verify` |
| C3 | MATH levels 4–5 | reasoning | LaTeX | sympy / `math_verify` |

Models: Qwen2.5 `0.5B / 1.5B / 3B / 7B`-Instruct (the scaling ladder) plus
`7B-base` (the H3 post-training contrast).

Questions are a **random sample at a fixed seed** (20260813), split 60/20/20
train/calibration/test inside each cell. The pilot and agreement subsets are
drawn from *train only*, so the band gate never touches calibration or test
(PLAN §14.2).

---

## Grading

Grading is deterministic. Every graded row records **which tier resolved it**
(`t4_grader_tier_usage`):

```
exact / alias  →  numeric  →  symbolic  →  local NLI  →  unresolved
```

Models answer in **rigid `KEY: VALUE` lines**, not JSON — far higher
compliance at 0.5B and on the base model. Responses are *stored* as JSON.
Parse failure is measured, never raised: `parse_ok` is a per-cell reportable
degeneracy, not an exception.

An optional **post-hoc judge** (cell 18) loads Qwen2.5-32B after every
generation model is freed and reads only the saved JSON. It is a second
automated opinion; Gate 1 closes on the human check sheet
(`tables/gate1_manual_check_sheet.csv`), not on the judge.

---

## Notebook layout

| Cell | Contents |
|---|---|
| 1 | bootstrap, imports, platform + device detection |
| 2 | `TIER_SPECS` / `MODEL_SPECS` registries |
| **3** | **`CFG` — every knob. Nothing below needs editing.** |
| 4 | paths, provenance, `Checkpoint`, `RunLog` |
| 5 | question-bank builder + splits |
| 6–7 | prompts (A/B/C/FORCED/SAMPLE) and `KEY: VALUE` parsers |
| 8 | graders; 8b: pre-flight compute estimate |
| 9–11 | model manager, activation hooks, generation engine |
| 12–13 | stage drivers, band gate, grading, semantic entropy |
| 14–15 | probe sweep + Gate 3; calibration and scoring rules |
| 16–17 | signal assembly; H0–H4, quadrants, Omniscience-Index, multi-level regression |
| 18 | post-hoc judge + Gate 1 manual check sheet |
| 19–21 | figures, table export, measured compute ledger |
| 22–23 | `run_pipeline()` and RUN |

---

## Outputs

Everything lands under `<OUTPUT_ROOT>/<RUN_NAME>/`:

```
data/         question_bank.json + manifest
raw/          {stage}/{model}/{thinking_mode}/{tier}.jsonl   <- every generation, resumable (prod500: no {thinking_mode})
activations/  {model}__{tier}__{thinking_mode}__{tap}.npz     <- tap = pre_think | post_think; qids + one p{pct} array
              .finiteness.json               <- Gate 3 pre-check       per PERCENTILES entry, float32
              .meta.json                     <- per-row positions, forced_close, unexpected_thought_block,
                                                layer_types per percentile, qids omitted for this tap
                                                (prod500: {model}__{tier}.npz, last prompt token only)
derived/      graded · entropy · probe_sweep · signals · quadrants
              h0_gate2 · h1_calibration · h2_quadrants · h3_model_delta
              h4_depth (+ __post_think) · h5_thinking_effect · gate3 · bucket_mapping · compute_ledger
              probe_test_scores · gate5_pre_think_identity
figures/      fig1_calibration · fig2_quadrant · fig4_depth_prediction
              fig5_cell_commitment_grid · fig6_signal_correlations
              fig7_h5_deltas · fig8_dual_tap_depth
              (png + pdf + .caption.txt)
tables/       t1..t17 (t16 = H5 thinking effect, t17 = Phase 5A pilot summary; csv + parquet + tex) + gate1_manual_check_sheet.csv
meta/         provenance · config · final_report · run_log_rows.md
logs/         events.jsonl
```

---

## Checkpointing and resume

Every stage is **idempotent and resumable**, keyed by `(qid, variant)`, with
`fsync` on flush. Re-running a completed stage costs one file read. A run can
span sessions: set `ONLY_MODELS` to a subset, run, then run the rest; the
question bank and checkpoints are shared.

After every model finishes, the pipeline drops references, moves the model to
`meta`, and calls `gc.collect()` + `empty_cache()` + `ipc_collect()`. Disk is
separate: `PURGE_WEIGHTS` is `never` / `after_model` / `after_run`.

---

## Gates

| Gate | Fires | Pass rule | Where |
|---|---|---|---|
| 1 — grading sanity | before the full pipeline | ≥95% agreement with manual check | manual sheet (+ `judge_agreement.json` if the judge ran) |
| 2 — format agreement | after the §4 subset | all pairwise Spearman lower CI ≥ 0.6 | `h0_gate2.json` |
| 3 — probe validity | before trusting §6 | ≥1 percentile AUROC ≥ 0.65, beats shuffle null **and** surface baseline; activations finite | `gate3.json` |
| 4 — model comparison | before the H3 claim | delta CI excludes 0 + missed-knowledge guard | `h3_model_delta.json` |

---

## Known limitations

- **Probe label.** `PROBE_LABEL="entropy"` (PLAN §6·5): probes predict the
  median split of the model's own semantic entropy, not answer correctness.
  `PROBE_LABEL="correct"` is available as a supervised reference.
- **At small `N_PER_CELL` the probe stage skips.** It requires ≥20 train and
  ≥10 calibration rows per cell, so the smoke run logs `probe_skipped` and
  Gate 3, H1 and H4 come back empty. That is a guard, not a bug.
- **Difficulty matching needs difficulty variation.** Tiers where every model
  scores near 0% or 100% are named in `difficulty_matched.json` under
  `degenerate_tiers`; for them the base-rate adjustment rests on the
  multi-level model's model × tier random intercept.
- **Cell size is below the PLAN target.** N=500 per cell vs the PLAN §3 target
  of 2000.
- The multi-level regression falls back to a cluster-robust logit when
  `BinomialBayesMixedGLM` fails to converge; check `method` in
  `hierarchical_regression.json` before quoting coefficients.
- `MODEL_EXEC="resident"` currently plans the same waves as `"sequential"`.
  Six config fields are declared but not consumed; see
  [`docs/CONFIG.md`](docs/CONFIG.md) § Inert.

---

## Reproducibility

Every derived artefact carries seed, config hash, code SHA, model revision,
platform and dtype. `CFG.hash()` is a 12-char SHA over the full config — two
runs with the same hash used the same knobs.

`code_sha` resolves from `$CODE_SHA`, then from a `.git` directory above the
source file. On molab/Kaggle the notebook is uploaded without its repository,
so set it before running:

```python
import os; os.environ["CODE_SHA"] = "<output of git rev-parse --short HEAD>"
```

Without it the run records `UNBOUND-nogit`. The `prod500` run recorded
`UNBOUND-nogit`; its outputs were committed in `7570841`.
