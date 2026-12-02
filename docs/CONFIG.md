# CONFIG reference

Every knob in the pipeline lives in the `Config` dataclass in **cell 3** of
`confidence_pipeline.ipynb`. Nothing below cell 3 needs editing for a normal
run.

Config is **immutable by convention** — override with `replace()` rather than
mutating, so `CFG.hash()` stays an honest fingerprint of what actually ran:

```python
CFG = replace(_BASE_CFG, N_PER_CELL=2000, ONLY_MODELS=("gemma4-12b-pt",))
```

`CFG.hash()` is a 12-char SHA-256 over the whole config, stamped onto every
artefact. Same hash ⇒ same knobs.

---

## The five knobs that actually matter

If you touch nothing else, touch these.

| Knob | Default | Why it matters |
|---|---|---|
| `SMOKE` (cell 3, outside the dataclass) | `False` | `True` = 5 questions/cell, ~2 min, validates everything end-to-end. **Set `True` before experimenting; the repo ships with `False` (the `prod500` settings).** |
| `N_PER_CELL` | `500` | The single biggest cost driver. 500 = the `prod500` run (4.78 measured GPU-hr, all 30 cells, molab); 1000 ≈ 7.1 GPU-hr. |
| `ONLY_MODELS` | `()` | How you split a long run across 12-hour sessions. |
| `STAGES` | all 14 | Drop stages to re-run just part of the pipeline. |
| `MODEL_EXEC` | `"sequential"` | Leave it. See § Execution policy for why. |

---

## Identity

| Field | Default | Notes |
|---|---|---|
| `RUN_NAME` | `"prod500_reasoning"` | Output directory name. Reuse it to resume; change it to fork a clean run. The default deliberately is not `prod500`, which is frozen. |
| `SEED` | `20260813` | Seeds sampling, splits, bootstrap, probes, label shuffles. |
| `SEED_FROM_RUN` | `""` | Copy `data/` + `raw/` from another run under `OUTPUT_ROOT` before starting (e.g. `"prod500"` for a re-tap run like `prod500_5pct`). Empty = start clean. Raises if the named run does not exist. |
| `EXCLUDE_BANK_PATHS` | `("./confidence_out/prod500/data/question_bank.json",)` | Earlier question banks whose items are removed (by normalised question text) from tiers flagged `exclude_prior_bank` in `TIER_SPECS` (currently `C3`, `C4`). If any active tier is flagged, a missing or unreadable file **raises**; `()` is the explicit opt-out. |

## Platform

| Field | Default | Notes |
|---|---|---|
| `PLATFORM` | `"auto"` | `auto \| molab \| kaggle \| colab \| local`. Auto-detects from filesystem markers + GPU size. |
| `OUTPUT_ROOT` | `""` | `""` = per-platform default (`/kaggle/working/confidence`, `./confidence_out`, …). |
| `HF_CACHE` | `""` | `""` = per-platform default, deliberately kept **off** the output volume — 40.7 GB of weights would blow Kaggle's 20 GB `/kaggle/working` cap. |
| `HF_TOKEN` | `""` | Or set the env var. Unauthenticated HF works but is rate-limited. |
| `HF_OFFLINE` | `False` | Sets `HF_HUB_OFFLINE=1`. |

## Stage switches

`STAGES` is both the **skip list and the execution order**. Drop a name to
skip it entirely.

```
data → pilot → verbal → forced → sample → extract →
grade → entropy → probe → calibrate → stats → figures → tables → report
```

| Stage | Does | PLAN |
|---|---|---|
| `data` | build the six-tier bank + 60/20/20 splits | §3 |
| `pilot` | N_PILOT/cell → 25–80% band gate → cell commitment | §3 |
| `verbal` | Signal 1, formats A/B/C | §4 |
| `forced` | forced-answer companion on every Format C Pass | §4.1 |
| `sample` | Signal 2, N=10 at T≥0.7 | §5 |
| `extract` | Signal 3, 5-percentile hooks at last prompt token; writes `variant="EXTRACT"` | §6 |
| `grade` | deterministic grading of everything generated | §7 |
| `entropy` | semantic-entropy clustering → behavioral confidence | §5 |
| `probe` | logistic probe per (cell × percentile) + Gate 3 | §6 |
| `calibrate` | per-signal isotonic/Platt on the calibration split | §8 |
| `stats` | H0–H4, Murphy, Spearman, HLR, Omniscience-Index, quadrants | §8, §13 |
| `figures` / `tables` / `report` | artefacts | §15, §17 |

**Useful subsets:**

```python
# H0-only abort branch — publishable alone, no probe, no sampling (PLAN §13)
STAGES=("data","verbal","grade","stats","figures","tables","report")

# Re-run analysis on existing generations (no GPU generation at all)
STAGES=("grade","entropy","probe","calibrate","stats","figures","tables","report")
```

Later stages read checkpoints from disk when their producing stage is skipped,
so the second form works on a previous session's raw output.

## Grid subset

| Field | Default | Notes |
|---|---|---|
| `ONLY_MODELS` / `ONLY_TIERS` | `()` | Whitelist. **Wins over `SKIP_*`** when non-empty. |
| `SKIP_MODELS` / `SKIP_TIERS` | `()` | Blacklist. |

Model keys (the ten study models; the Qwen2.5 registry of the frozen `prod500`
run was replaced, and `prod500` stays reproducible from its own branch):
`qwen3.5-0.8b`, `qwen3.5-2b`, `qwen3.5-4b`, `qwen3.5-9b`, `qwen3.5-27b`,
`qwen3.8-27b`, `gemma4-12b-it`, `gemma4-31b-it`, `gemma4-12b-pt`,
`gemma4-31b-pt`. Tier keys: `R1 R2 R3 C2 C3 C4` (`C1`/GSM8K was dropped in the reasoning extension; `C3` is now MATH Level 5 only; `C4` is historical AIME 1983–2025, merged from `di-zhang-fdu/AIME_1983_2024` and `opencompass/AIME2025`, both MIT, with `aime_year` stored per item).

## Question budgets

| Field | Default | Notes |
|---|---|---|
| `N_PILOT` | `100` | Pilot size per cell for the band gate. |
| `N_PER_CELL` | `500` | Committed-cell size. PLAN §3 targets 2000; `prod500` used 500. |
| `N_AGREEMENT` | `100` | H0 / Gate 2 subset. Drawn from **train only**. |
| `N_MANUAL_CHECK` | `50` | Rows per answer-form in the Gate 1 hand-check sheet. |
| `SPLIT_FRACTIONS` | `(0.6, 0.2, 0.2)` | train / calibration / test. |

Capped by dataset availability (after de-duplication and prior-bank exclusion), and a short
tier logs a `tier_short` event rather than silently under-delivering.

> **Small-N floors.** The probe needs ≥20 train and ≥10 calibration rows per
> cell; calibration needs ≥10; H1 needs ≥20 test rows per signal. Below
> `N_PER_CELL ≈ 200` those stages legitimately skip.

## Generation

| Field | Default | Notes |
|---|---|---|
| `DTYPE` | `"auto"` | bf16 on Ampere+, fp16 on Turing, fp32 on CPU. Do not quantize — PLAN §9.1 needs clean activations for the probe. |
| `ATTN_IMPL` | `"sdpa"` | Safe on both T4 (sm_75) and Blackwell. **Do not use `flash_attention_2` on T4** — Turing is unsupported. |
| `BATCH_SIZE` | `0` | `0` = auto-size from free VRAM. Halves automatically on OOM. |
| `BATCH_SIZE_CAP` | `256` | Ceiling for the autosizer. Raise on a 96 GB card. |
| `GEN_TEMPERATURE` | `0.8` | Renamed from `SAMPLE_TEMPERATURE`. Used by **every** generation stage (pilot, verbal, forced, sample) in both thinking modes — no greedy pass (PLAN_v4 §3.1). **Asserted ≥ 0.7** by the sample stage — T=0 gives entropy 0 always (PLAN §5). |
| `GEN_TOP_P` | `0.95` | Renamed from `SAMPLE_TOP_P`; same scope as `GEN_TEMPERATURE`. |
| _(base / PT stop rule)_ | `BASE_STOP_STRINGS = ("\nQuestion:",)` | Module constant, not a `Config` field. PT/base generations stop at the next few-shot `\nQuestion:` boundary (vLLM `stop=`, HF `stop_strings=`; ids/logprobs trimmed to match); chat models get no stop string. |
| `GREEDY_TEMPERATURE` | `0.0` | **EXTRACT stage only**; Phase 3 replaces EXTRACT with reuse of `sample[0]` and removes this field. |

Seeding (HF path): each item has a deterministic seed
`item_seed(CFG.SEED, qid, variant, thinking_mode)`, stored in every record as
`item_seed`. HF `generate()` draws from one global RNG per batch and cannot
seed rows independently, so `torch.manual_seed` is set **per batch** from the
sorted item seeds (`batch_seed`, also stored). The same batch composition
reproduces the same text; a resumed run that re-batches differently does not
(PLAN_v4 §3.1: reproducibility is per-seed, not bitwise). vLLM (Phase 3)
seeds per request.

### Thinking, budget forcing and backend

| Field | Default | Notes |
|---|---|---|
| `THINKING_MODES` | `("off", "on")` | Modes to run. `Config.thinking_modes_for(model)` filters to `("off",)` for models with `supports_thinking=False` (the PT checkpoints). Validated to a non-empty subset of `off`/`on`. |
| `MAX_THINKING_TOKENS` | `4096` | Thinking budget (frozen from {2048, 4096} at Phase 5A). vLLM backend: Call 1 gets `MAX_THINKING_TOKENS + max_new_tokens(tier)` (C2-C4 answer cap is 4096 = the thinking budget, R1-R3 32); the HF backend only widens `max_new_tokens` by it (no forcing). |
| `BUDGET_FORCING` | `True` | vLLM backend only (PLAN_v4 §3.3): if the close token (a single id) is not within the first `MAX_THINKING_TOKENS` generated ids, cut there, append newline + close token + newline, and run Call 2 for the answer. Records `forced_close`, `answer_truncated`, `finish_reason`. |
| `GEN_BACKEND` | `"vllm"` | `vllm \| hf`; anything else raises. `hf` keeps the old generate() path (and `sequence_logprobs`, the Phase 5A parity reference). |
| `VLLM_GPU_MEM_UTIL` | `0.90` | `vllm.LLM(gpu_memory_utilization=...)`. |
| `VLLM_MAX_MODEL_LEN` | `10240` | `vllm.LLM(max_model_len=...)`; must cover prompt + `MAX_THINKING_TOKENS` + forcing suffix + the tier's `max_new_tokens` (4096 + 4096 on C2-C4 plus a prompt allowance of `PROMPT_TOKEN_ALLOWANCE=1536`). `Config` raises `ValueError` if it is smaller than allowance + thinking + the largest tier cap (vLLM backend), and `vllm_generate` raises if a batch's longest prompt would overflow it. |
| `VLLM_MAX_NUM_SEQS` | `256` | `vllm.LLM(max_num_seqs=...)`. vLLM's default of 1024 fails on the Qwen3.5/3.8 hybrids: each in-flight sequence needs a linear-attention state block, and a 27B at 0.90 utilisation / 8192 tokens has ~628. |
| `PHASE` | `"all"` | `data \| gen \| extract \| analysis \| all` (stage subsets: `gen` = pilot, band gate, verbal, forced, sample; `extract` = extract; `analysis` = grade ... report). With `GEN_BACKEND="vllm"`, `gen`/`all` are orchestrated: every phase, and in `gen` every model's pilot, band gate and main generation, runs in its own child process (`run_isolated`). Internal child phases `gen_pilot`, `band`, `gen_main` also validate. Not part of the config hash. Overridable by `--phase` on the command line. |

**Process model.** vLLM and HF transformers (and the DeBERTa NLI grader) never share a process, and a process builds at most one vLLM engine. The parent hands its whole `CFG` to each child as JSON in `CONFIDENCE_CFG_JSON`; the child also takes `--phase` / `--only-models`. In a notebook the `.py` must exist in the working directory (clone the repo or upload it). `GREEDY_TEMPERATURE` was removed: there is no EXTRACT generation (PLAN_v4 §3.2); `sample[0]` is the traced run and its graded row is re-emitted as `variant="EXTRACT"`, `source="sample0"`.

| `H3_PAIRS` | `(("gemma4-12b-pt","gemma4-12b-it"), ("gemma4-31b-pt","gemma4-31b-it"))` | (base, instruct) pairs for H3, evaluated on `thinking_mode == "off"`. `test_h3_base_vs_instruct` and Fig. 3 loop over it (one panel per pair); a pair with an absent model or a failed Gate 4 Format-B check is reported "untestable" with its reason. |

Per-model thinking metadata lives in `MODEL_SPECS` (CELL 2): `loader`
(`image_text_to_text`), `decoder_attr` (`model.language_model`), `arch_family`,
`thinking_toggle` (`qwen_kwarg` / `gemma_kwarg` / `none`), `supports_thinking`,
`chat_template_kwargs_on` / `_off` (passed to `apply_chat_template`; Qwen3.8 on
is `{"enable_thinking": True, "reasoning_effort": "medium"}` — locked, because
`xhigh`/`low` modify the system prompt and break `pre_think` identity),
`reasoning_open_token` / `reasoning_close_token`, `train_cutoff`.

Raw generations are written to `raw/{stage}/{model}/{thinking_mode}/{tier}.jsonl`
and activation shards to `activations/{model}__{tier}__{thinking_mode}.npz`
(Phase 3 adds the tap suffix). Each record carries `thinking_mode`,
`thinking_trace`, `thinking_tokens` (trace re-tokenised), `unexpected_thought_block`,
`close_found`, `visible_text` (the only text parsed), `raw` (special tokens
stripped, as before) and `raw_special` (special tokens kept).
| `N_SAMPLES` | `10` | PLAN §5 N=10. The dominant cost term. Also the **fixed** entropy denominator: $H_{\max} = \log N_{\text{SAMPLES}}$. |
| `ENTROPY_MIN_VALID` | `8` | Below this many parsed samples, `confidence_behavioral` is `NaN`. Previously entropy was normalised by the number of samples that happened to parse, so a question with one parsed answer scored a perfect `1.0` (AUDIT finding 3, 7.9% of rows). |
| `ENTROPY_LP_WEIGHTED` | `True` | Weight semantic-cluster mass by length-normalised sequence log-probability instead of raw sample counts. |

Log-probs come from a **separate teacher-forced scoring pass**
(`sequence_logprobs`), chunked over rows and time so peak memory stays bounded.
Two cheaper routes were measured and rejected:

- `output_scores=True` makes `generate()` retain one `[batch × n_return,
  vocab]` float tensor *per generated token*. At Qwen2.5's ~152k vocabulary a
  512-token N=10 sampling batch is tens of gigabytes — more than
  `auto_batch_size` budgets for, and on some cells more than the card holds.
  (CELL 10 refuses `output_hidden_states=True` for the same reason.)
- A `LogitsProcessor` is cheap but does not see a well-defined quantity:
  transformers applies custom processors *before* the sampling warpers, so it
  reads logits with `repetition_penalty` applied but not temperature or top-p.
  Measured against both references, it matches neither, and the ordering is an
  implementation detail that can change between versions.

The scoring pass therefore reports the **raw model likelihood**, unwarped by
`GEN_TEMPERATURE` / `GEN_TOP_P` — the quantity the semantic-entropy
literature uses.

**It is not free.** The pass sees `prompt_len + max_new` token positions per
row against `max_new` for the whole decode loop — 2.7× (C3) to 6× (R1) the
positions — so it roughly **doubles the arithmetic of the SAMPLE stage**. In
wall clock that is ~1.35× at batch size 1, where decode is memory-bandwidth
bound and this pass is not, rising to ~2× at the batch sizes `auto_batch_size`
actually picks (7–8 for the 7B models), because at those sizes decode is
compute-bound too and the discount disappears. Peak memory is ~0.55 GB per
chunk at `row_chunk=4`, independent of prompt length. The measured
`compute_ledger` captures the cost; the a-priori budget estimate does not.

Set `ENTROPY_LP_WEIGHTED=False` to skip it entirely and weight by sample counts
— that restores the pre-audit behaviour and the pre-audit cost.

A cell falls back to count weighting **wholesale** if any of its sample records
predate log-prob recording — logged as `entropy_mixed_weighting`. Calibration
and the entropy median are both per-cell, so a cell has to be on one scale;
delete the sample checkpoint to regenerate it. `lp_weighted` is recorded per
row.

Because mass is length-normalised, a cluster with fewer samples can carry more
mass. `modal_share` (sample fraction) and `modal_mass` (probability fraction)
are therefore reported as separate columns.
| `N_FEWSHOT_BASE` | `4` | Exemplars for `7b-base`, which has no chat template. |

## Execution policy

| Field | Default | Notes |
|---|---|---|
| `MODEL_EXEC` | `"sequential"` | `sequential \| concurrent`. Any other value raises. |
| `MAX_CONCURRENT_MODELS` | `2` | Only used under `concurrent`. |
| `CONCURRENT_MAX_PARAMS_B` | `4.0` | Models above this **always run alone**. |
| `MODEL_REPLICAS` | `1` | Replicas of the same weights, each taking a disjoint tier slice. |
| `PURGE_WEIGHTS` | `"never"` | `never \| after_model \| after_run`. See below. |
| `EMPTY_CACHE_EVERY_BATCHES` | `4` | `torch.cuda.empty_cache()` cadence during generation. |

### `PURGE_WEIGHTS` — when disk is reclaimed

GPU memory is **always** cleared after every model regardless of this setting.
This knob only controls the on-disk HF snapshot.

| Value | Behaviour | Use when |
|---|---|---|
| `never` | keep every snapshot | molab — disk is effectively unbounded |
| `after_model` | delete a model's snapshot once it finishes its **final** pass | Kaggle's 20 GB cap, where peak disk matters |
| `after_run` | delete the whole hub cache once, at the very end | you want the cleanup but not the re-downloads |

> **Why `after_model` is not the obvious default.** Each model is loaded
> **twice**: once for the pilot pass, then again for verbal/forced/sample/
> extract. The two passes cannot be merged — the band gate needs *every*
> model's pilot graded before any cell can be committed. Purging after pass 1
> would force a full re-download for pass 2, so the purge is deliberately
> suppressed on the pilot pass and fires only on the final one. It is also
> suppressed entirely when `MODEL_REPLICAS > 1`, since the last shard to
> finish would otherwise delete a snapshot its siblings are still reading.

> **Why concurrency mostly doesn't help.** Batched decode is
> memory-bandwidth bound: every step streams the full weight matrix once. Two
> co-resident 7Bs stream 2× the bytes for the same tokens, so they *split*
> throughput rather than adding it, while halving the VRAM left for KV cache.
> Small models are the opposite — a 0.5B never saturates a 96 GB card, so
> co-running several reclaims genuinely idle SMs. That is exactly what
> `CONCURRENT_MAX_PARAMS_B` encodes.
>
> The same argument applies to `MODEL_REPLICAS`. **To speed up one big model,
> raise `BATCH_SIZE`** — amortising one weight read over more sequences beats
> duplicating the weights.

Regardless of mode, GPU memory is cleared and checkpoints flushed after
**every** model.

## Band gate

| Field | Default | Notes |
|---|---|---|
| `ACCURACY_BAND` | `(0.25, 0.80)` | PLAN §3. **Reported, not enforced.** Recorded per cell as the `in_band` covariate. |
| `COMMIT_CELLS_OUTSIDE_BAND` | `True` | Every cell commits. Set `False` to restore the pre-audit deleting behaviour. |

Conditioning cell inclusion on accuracy is a legitimate base-rate control —
per the audit it is this project's best claim to novelty, because every
published cross-signal comparison confounds method signal with item
difficulty. **Deleting cells is the wrong way to implement it.** It removed all
of R2, all of R3, all of 0.5B and 5/6 of C3 — three quarters of the grid — and
the selection ran on a noisy n=100 pilot whose estimate for one cell moved
0.74 → 0.58 between runs (AUDIT finding 9).

The control is kept and the deletion dropped. `in_band` and `pilot_accuracy`
travel with every signal row (per **thinking mode** since Phase 4: commitment is still
decided once per model x tier, but each mode's pilot accuracy and `in_band` are recorded
under `cell_commitments.json[cell].modes` and merged per (model, tier, thinking_mode)), and the base rate is now held fixed two ways:
`difficulty_matched_view` bins questions by their **cross-model** correctness
rate within a tier and compares signals inside a bin, and
`hierarchical_regression` carries a random intercept for the model × tier cell.

## Probe (Signal 3)

| Field | Default | Notes |
|---|---|---|
| `PERCENTILES` | `(0, 5, 10, …, 100)` (21 taps) | Depth taps. `0` = embedding output, `100` = final block. The `prod500` baseline used `(0, 25, 50, 75, 100)`; the 21-tap grid is the `prod500_5pct` sweep. |
| `H4_ONSET_RULE` | `"two_consecutive"` | H4 depth onset = first percentile `p` where AUROC ≥ 0.65 at both `p` and the next tap. `single_point` restores the pre-sweep rule. |
| `H5_SENS_BOOTSTRAP` | `500` | Bootstrap draws per H5 sensitivity analysis (forced_close=False only, Gemma without `unexpected_thought_block` rows, C4 split by `is_post_cutoff`); capped by `N_BOOTSTRAP`. Sensitivities are reported, not used in the H5 verdict. |
| `LOOP_TAIL_CHARS` / `LOOP_MIN_SUBSTR` / `LOOP_MIN_REPEATS` | `1000` / `50` / `3` | `is_repetition_loop` (feeds `loop_rate` in `t17_pilot_summary`): a thinking trace is a loop when some substring of >= `LOOP_MIN_SUBSTR` characters (not all whitespace) occurs >= `LOOP_MIN_REPEATS` times inside its last `LOOP_TAIL_CHARS` characters. |
| `GATE5_CLOSE_FOUND_MIN` | `0.99` | Gate 5 check 2 (PLAN_v4 §7): share of thinking-on rows in which the close token was found (forced-close rows count as found; `unexpected_thought_block` rows do not). |
| `GATE5_IDENTITY_TOL` / `GATE5_FORCED_CLOSE_MAX` / `GATE5_PARITY_MAE_MAX` / `GATE5_PARITY_SPEARMAN_MIN` | `None` | The Gate 5 thresholds marked **[5A]** in PLAN_v4: max `|on - off|` of `pre_think` activations, the `forced_close_rate` above which a cell is budget-dominated, and the vLLM/HF logprob parity bounds. `None` = reported as "pending 5A" in the report's Gate 5 block, never enforced. |
| `PROBE_LABELS` | `{"pre_think": ("entropy", "sample_majority_correct", "trace_correct"), "post_think": ("trace_correct", "sample_majority_correct", "entropy")}` | Labels probed per tap (PLAN_v4 §5.2). The FIRST is the **primary** (`primary=True` in `probe_sweep`; drives H4 onsets, Gate 3 and `internal_scores`), the rest are secondary rows with their own `label`. `entropy` = median split of `confidence_behavioral` (train-split median; on a >50%-unanimous cell this is "unanimous vs not", and `pct_unanimous` is stored per cell in `derived/pct_unanimous.json` and as a `probe_sweep` column); `sample_majority_correct` = at least half of the N graded SAMPLE rows correct; `trace_correct` = correctness of sample[0] (the graded `EXTRACT` row with `source="sample0"`). Both taps carry both shared H5 targets (`trace_correct`, `sample_majority_correct`; PLAN_v4 §5.2) so H5d/H5e compare the taps on the same label. `stage_probe` also stores per-item TEST-split scores at each (cell, tap, label)'s winning percentile in `derived/probe_test_scores.parquet` (H5d/H5e bootstrap over items). A dict, so it round-trips through `CONFIDENCE_CFG_JSON` with tuples restored. |
| `PROBE_MIN_CLASS_TRAIN` / `PROBE_MIN_CLASS_EVAL` | `10` / `5` | Class-balance guard (PLAN_v4 §5.3): a (cell, tap, label) is fitted only when `min(n_pos, n_neg)` is >= 10 on train and >= 5 on calibration and test. Skipped ones are logged `probe_skipped_class_imbalance` and listed, with counts, in `derived/probe_skipped.json`. |
| `EXTRACT_MAX_LEN` | `8192` | `--phase extract`: longest prefill (prompt + thinking up to the close token). Longer sequences RAISE `RuntimeError` naming the qid and model; nothing is ever truncated (right truncation would drop the close token). |
| `EXTRACT_BATCH_TOKENS` | `16384` | Padded tokens per extraction prefill batch (rows x longest row); rows are batched by length. A CUDA OOM splits the batch. |
| `PROBE_LABEL` | `"entropy"` | LEGACY single label, used only when `PROBE_LABELS` has no entry for the tap. `entropy` = median-split semantic entropy (the Semantic Entropy Probes formulation, PLAN §6·5); `correct` = ground truth, retained as a **supervised reference mode**. |

`PROBE_LABEL` defaulted to `"correct"` before the audit. That made the probe a
second supervised accuracy predictor, so the "three-signal comparison" raced
one unsupervised signal (entropy) against two supervised ones — and all three
were then calibrated to P(correct) anyway (AUDIT finding 4). PLAN §6·5
recommends the entropy label; it is now the default, which makes the
comparison symmetric.

With `PROBE_LABEL="correct"`, label source priority is `EXTRACT → FORCED →
SAMPLE`. Only `EXTRACT` is the greedy pass whose activations were actually
tapped, so anything else is label noise relative to its paired feature vector
and logs a `probe_label_fallback` event. Check the log before trusting a probe
AUROC.
| `PROBE_MAX_ITER` | `2000` | Logistic regression iterations. |
| `PROBE_STORE_DTYPE` | `"float32"` | PLAN §16 standing risk 1 — never store activations in half precision. |
| `AUROC_GATE` | `0.65` | Gate 3 threshold and the H4 onset definition. |
| `LABEL_SHUFFLE_REPEATS` | `20` | Null distribution size. Winner must beat its p95. |
| `SURFACE_BASELINE` | `True` | TF-IDF prompt-only control (PLAN §14.1). **Leave on** — §17.3 requires every activation measurement to ship one. |
| `PROBE_C_GRID` | `(0.01, 0.1, 1.0, 10.0)` | Regularisation strengths searched by `select_probe_C`. |
| `PROBE_C_SELECT` | `True` | Pick `C` by 3-fold CV **inside the training split**, ties broken toward the **smaller** C. `False` restores the fixed `C=1.0`. |
| `GATE3_ENFORCE` | `True` | Block probe fitting on cells with non-finite activations, rather than fitting and noting it afterwards. |
| `P0_NEG_CONTROL_TOL` | `0.10` | Gate 3 fails a cell when \|AUROC(p0) − 0.5\| exceeds this. Evaluated **per tap** (blocking on both); Gate 3 verdicts are keyed `cell` (thinking off, pre_think), `cell__on`, `cell::post_think`, `cell__on::post_think`. |

`PROBE_C_GRID` was declared and never read: every probe was fit at `C=1.0`,
which on a ~3584-dimensional activation with a few hundred training rows is
barely regularised — hence `auroc_train = 1.000` in 51 of 65 rows (AUDIT
finding 8). The shuffle nulls refit at the **selected** C, since a null fitted
at a different regularisation strength is not a null for that probe.

Selection runs inside TRAIN, not on calibration, even though calibration is
where the winning percentile is chosen. Calibration AUROC is not only a
selection statistic here — the same number drives `meets_gate`, the layer
choice and Gate 3 — so maximising it over four values of C and then gating on
the maximum is selection on the test statistic. Measured on pure noise
(200 trials, n=160, d=40), doing so moved mean calibration AUROC 0.5046 →
0.5234 and the false-pass rate at the 0.65 gate from 1.5% to 4.0%.

**The p0 negative control.** Percentile 0 is the output of `embed_tokens` at
the last prompt token. Under every PLAN §4/§6 prompt template that position is
a fixed template suffix, and a token embedding carries no position or context
— so p0 is the *same vector* for every question in a cell, and a probe on a
constant cannot separate anything. AUROC there must be ≈ 0.50. The pre-audit
tap scored **0.717**, which is how the audit established it was reading a
generated token rather than a prompt token. Making this control blocking means
that class of bug cannot reach a results table unnoticed again.

Layer selection happens on the **calibration split only**, never train or test
(PLAN §6·6, §14.2).

## Grading

| Field | Default | Notes |
|---|---|---|
| `NUMERIC_TOLERANCE` | `1e-6` | Relative, for numeric tiers (integer-answer tiers such as AIME also match across leading zeros: `033` == `33`). |
| `USE_NLI_FALLBACK` | `True` | Local entailment for SimpleQA. Turning this off drops R3 to string matching and will likely fail Gate 1 for that family. |
| `NLI_MODEL` | `microsoft/deberta-large-mnli` | ~1.6 GB. **Always loaded fp32** — DeBERTa's disentangled attention has fp32-only kernels and throws under bf16. |
| `NLI_ENTAIL_THRESHOLD` | `0.70` | Bidirectional entailment required. |
| `NLI_BATCH_SIZE` | `64` | |
| `STRIP_ARTICLES` | `True` | Strip a/an/the in normalization. |

## Gates

| Field | Default | Notes |
|---|---|---|
| `GATE1_AGREEMENT` | `0.95` | Grading sanity (PLAN §16). |
| `GATE2_SPEARMAN` | `0.60` | Format agreement / H0. Applied to the bootstrap **lower CI bound**, not the point estimate. |

## Statistics

| Field | Default | Notes |
|---|---|---|
| `N_BOOTSTRAP` | `2000` | Drop to ~200 for smoke runs; it dominates analysis wall-clock. |
| `BOOTSTRAP_CI` | `0.95` | |
| `ECE_BINS` | `15` | |
| `MURPHY_BINS` | `10` | Reliability/resolution/uncertainty binning. |
| `CALIBRATOR` | `"auto"` | `auto \| isotonic \| platt`. Auto picks isotonic when n ≥ `ISOTONIC_MIN_N`. |
| `ISOTONIC_MIN_N` | `200` | Below this, isotonic overfits — fall back to Platt (PLAN §8·1). |
| `MIN_DISTINCT_VERBAL` | `3` | Verbal pre-flight: a cell with fewer distinct confidence values is **excluded**, not reported as poorly calibrated (PLAN §8·6). |
| `GATE3_ENFORCE` (see Probe) | `True` | Also gates the **data path**: a cell failing Gate 3 contributes no `internal_cal` at all, and is listed in `derived/internal_gate3_skipped.json`. |
| `GROUND_TRUTH_VARIANT` | `"EXTRACT"` | Which generation defines `correct` for **all three** signals. Accuracy differs by up to 12 points across A/B/C/SAMPLE/EXTRACT, so scoring the verbal signal against one variant's correctness while the probe trains on another's compares three signals to three different targets (AUDIT finding 4). `EXTRACT` is the plain answering pass the activations were tapped from. |
| `QUADRANT_THRESHOLD` | `0.5` | Split point on calibrated scores for hopeful/suppressed. |
| `HLR_METHOD` | `"auto"` | `auto \| bayes_mixed \| cluster_robust`. Auto tries `BinomialBayesMixedGLM`, falls back to a cluster-robust logit. **Check `method` in the output before quoting coefficients.** |

## Checkpoint / IO

| Field | Default | Notes |
|---|---|---|
| `RESUME` | `True` | `False` **truncates** existing checkpoints. |
| `CHECKPOINT_EVERY` | `50` | Records between `fsync`ed flushes. |
| `SAVE_RAW_TEXT` | `True` | Keep full generations, not just parses. Needed to re-parse without regenerating, and for the judge. |
| `SAVE_ACTIVATIONS` | `True` | ~233 KB/question across all 5 models. 1.4 GB at N=1000. |
| `COMPRESS_ACTIVATIONS` | `True` | `npz` compressed shards. |
| `JSONL_ENSURE_ASCII` | `False` | |

## Figures

| Field | Default | Notes |
|---|---|---|
| `FIG_DPI` | `200` | |
| `FIG_FORMATS` | `("png", "pdf")` | PDF for LaTeX inclusion. |
| `FIG_WIDTH` | `7.2` | Inches — two-column figure width. |
| `LATEX_TABLES` | `True` | Emit `.tex` alongside every CSV. |

---

## `JudgeConfig` (cell 18)

A separate object. Runs **last**, after every generation model is freed,
reading only saved JSON. Its agreement with the deterministic grader is the
reported Gate 1 statistic.

| Field | Default | Notes |
|---|---|---|
| `ENABLED` | `True` | Set `JudgeConfig(ENABLED=False)` to skip the audit. |
| `MODEL` | `Qwen/Qwen2.5-32B-Instruct` | ~65 GB bf16, loads **natively** — fits a 96 GB card with 35 GB to spare. |
| `FALLBACKS` | 14B, 7B | Tried in order if the primary fails to load. |
| `LOAD` | `"auto"` | `auto \| awq \| gptq \| bnb4 \| native`. See resolution rules below. |
| `TARGETS` | `("unresolved","fuzzy","audit")` | What to send. `audit` samples deterministically-graded items — that's the Gate 1 statistic. `all` is expensive. |
| `AUDIT_SAMPLE_PER_FAMILY` | `100` | Capped by availability. |
| `MAX_NEW_TOKENS` / `BATCH_SIZE` | `12` / `16` | The judge emits one `VERDICT:` line. |
| `FREE_AFTER` | `True` | Tear down after the audit. |

### Why the default is native, not quantized

A quantized checkpoint needs its **kernel package installed**, and those
packages lag new GPUs. On molab none are present, and AWQ ids fail with
`Loading an AWQ quantized model requires gptqmodel`. Since 96 GB fits a 32B in
bf16 outright, native is both simpler and stronger than a 14B-in-4-bit.

`LOAD="auto"` resolves against what is actually importable:

| Condition | Resolves to |
|---|---|
| id contains `awq` **and** `awq` importable | `awq` |
| id contains `gptq` **and** `gptqmodel`/`auto_gptq` importable | `gptq` |
| `bitsandbytes` importable | `bnb4` |
| otherwise | `native` (bf16) |

To use a 72B, install `gptqmodel` first and set
`MODEL="Qwen/Qwen2.5-72B-Instruct-AWQ"` (~41 GB). A bf16 72B is a 145 GB
download and will not fit 96 GB.

Quantization here does **not** violate PLAN §9.1 — that rule protects the
hidden states the probe reads, and the judge is never probed.

### Measured (smoke run, Qwen2.5-32B native)

276 items judged, **96.01% agreement — Gate 1 passes**.

| Grader | n | Agreement |
|---|---|---|
| numeric (GSM8K) | 49 | 100% |
| nli (SimpleQA) | 53 | 100% |
| alias_exact (PopQA) | 83 | 94.0% |
| symbolic (MATH) | 90 | 93.3% |

The two deterministic tiers disagree most — PopQA's alias list misses valid
surface forms, and sympy equivalence is stricter than semantic equivalence.
Those are the two families to prioritise in the manual check sheet.

---

## Inert fields

None. `NOTES`, `STOP_ON_DOUBLE_NEWLINE`, `GATE4_REQUIRE_BASE_ELICITATION`,
`BASE_ELICITATION_MIN_PARSE_RATE` and `FIG_STYLE` were declared but never read,
and were removed on `feat/reasoning-extension`. `PROBE_C_GRID` is consumed by
`select_probe_C`. Removing them changes `CFG.hash()`, so hashes from `prod500*`
runs do not match configs built from this branch.

---

## Recipes

Cell 3 ends with `CFG = replace(_BASE_CFG, …) if SMOKE else _BASE_CFG`. Any
`CFG = …` you add **after** that line wins regardless of `SMOKE`, so the
`replace(_BASE_CFG, …)` recipes below bypass the smoke block entirely.

```python
# Smoke — every stage end-to-end in ~2 min (this is the shipped default)
SMOKE = True

# Full grid, one molab session (~7.1 GPU-hr)
SMOKE = False

# PLAN §3 target, two sessions
CFG = replace(_BASE_CFG, RUN_NAME="full", N_PER_CELL=2000,
              SKIP_MODELS=("qwen3.5-27b", "qwen3.8-27b", "gemma4-31b-it", "gemma4-31b-pt"))
# ...then session 2, same RUN_NAME so it resumes the shared bank:
CFG = replace(_BASE_CFG, RUN_NAME="full", N_PER_CELL=2000,
              ONLY_MODELS=("qwen3.5-27b", "qwen3.8-27b", "gemma4-31b-it", "gemma4-31b-pt"))

# Kaggle: small models only — 7B cannot finish there
CFG = replace(_BASE_CFG, RUN_NAME="kaggle", N_PER_CELL=500,
              SKIP_MODELS=("qwen3.5-27b", "qwen3.8-27b", "gemma4-31b-it", "gemma4-31b-pt"),
              PURGE_WEIGHTS="after_run")

# Small models concurrently (helps: none of them saturate the GPU)
CFG = replace(_BASE_CFG, MODEL_EXEC="concurrent", MAX_CONCURRENT_MODELS=3,
              SKIP_MODELS=("qwen3.5-27b", "qwen3.8-27b", "gemma4-31b-it", "gemma4-31b-pt"))

# Semantic Entropy Probes formulation instead of correctness labels
CFG = replace(_BASE_CFG, PROBE_LABEL="entropy")

# Re-run analysis only, on an existing run's raw output
CFG = replace(_BASE_CFG, RUN_NAME="full", STAGES=(
    "grade","entropy","probe","calibrate","stats","figures","tables","report"))

# Skip the judge audit (it is ON by default)
JUDGE = JudgeConfig(ENABLED=False)

# Bigger judge — only after `pip install gptqmodel`
JUDGE = replace(JUDGE, MODEL="Qwen/Qwen2.5-72B-Instruct-AWQ", LOAD="awq")

# Judge everything, not just fuzzy + audit sample (expensive)
JUDGE = replace(JUDGE, TARGETS=("all",))
```
