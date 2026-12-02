# Genuine vs. Hopeful Confidence in LLMs — Research Plan (v4: reasoning models)

> **Status: DRAFT — not yet frozen.** This plan is frozen (committed, with
> `MAX_THINKING_TOKENS` and the 5A-dependent thresholds filled in) only after
> the Phase 5A pilot and before any `prod500_reasoning` generation. Values
> marked **[5A]** are set at that freeze and not after. Values marked
> **[verify]** were facts to confirm against model cards and tokenizers;
> all were resolved in December 2026 (§1).

v4 extends the v3 study (`PLAN.md`, results in `confidence_out/prod500` and
`prod500_5pct`) from the Qwen2.5 Instruct ladder to current reasoning models,
and adds one hypothesis: **H5, the effect of thinking on all three confidence
signals, measured on identical weights.**

**Inheritance rule.** Everything not restated here — signal definitions,
splits, calibrators, Murphy decomposition, the omniscience index, the
hierarchical regression, gates 1–4, controls §14, process rules §17.3 — is
inherited from `PLAN.md` v3 unchanged. Where v4 restates something, v4 wins.

---

## 0. What v3 found, and what v4 changes because of it

| v3 hypothesis | `prod500` verdict | Consequence for v4 |
|---|---|---|
| H0 format agreement | falsified (Gate 2) | Formats reported separately again; H0 re-tested per thinking mode. |
| H1 signal calibration ordering | falsified (CIs overlap) | Primary estimator moves to **complete-case Murphy resolution** (§6 H1); ECE at 10 and 15 bins is secondary. |
| H2 systematic mismatch | not supported; descriptive | Inherited unchanged, reported descriptively. |
| H3 base vs. instruct | untested (base verbal output collapsed) | New pairs: Gemma 4 PT vs. IT at 12B and 31B, with a Gate 4 degeneracy check in the pilot. |
| H4 depth onset | supported (21-tap, `two_consecutive`) | Inherited as the primary H4 test; now on two taps and two architectures. |

v3 models are saturated on C1 (GSM8K) at the sizes v4 adds, so the reasoning
tiers are hardened (§2).

## 1. Models

| Key | Checkpoint | Thinking modes | Role | Text decoder (layers × hidden; layer types) | `thinking_toggle` |
|---|---|---|---|---|---|
| `qwen3.5-0.8b` | `Qwen/Qwen3.5-0.8B` | off, on | ladder | 24 × 1024; 18 linear + 6 full | `qwen_kwarg` |
| `qwen3.5-2b` | `Qwen/Qwen3.5-2B` | off, on | ladder | 24 × 2048; 18 linear + 6 full | `qwen_kwarg` |
| `qwen3.5-4b` | `Qwen/Qwen3.5-4B` | off, on | ladder | 32 × 2560; 24 linear + 8 full | `qwen_kwarg` |
| `qwen3.5-9b` | `Qwen/Qwen3.5-9B` | off, on | ladder | 32 × 4096; 24 linear + 8 full | `qwen_kwarg` |
| `qwen3.5-27b` | `Qwen/Qwen3.5-27B` | off, on | ladder | 64 × 5120; 48 linear + 16 full | `qwen_kwarg` |
| `qwen3.8-27b` | `Qwen/Qwen3.8-27B` | off, on | fixed-architecture paired point | 64 × 5120; 48 linear + 16 full | `qwen_kwarg` + `reasoning_effort="medium"` |
| `gemma4-12b-it` | `google/gemma-4-12B-it` | off, on | cross-family; H3 instruct side | 48 × 3840; 40 sliding + 8 global | `gemma_kwarg` |
| `gemma4-31b-it` | `google/gemma-4-31B-it` | off, on | cross-family; H3 instruct side | 60 × 5376; 50 sliding + 10 global | `gemma_kwarg` |
| `gemma4-12b-pt` | `google/gemma-4-12B` | **off only** | H3 base side | as 12B-IT | `none` (few-shot) |
| `gemma4-31b-pt` | `google/gemma-4-31B` | **off only** | H3 base side | as 31B-IT | `none` (few-shot) |

Facts verified from the repos' `config.json`, chat templates and model cards
(Dec 2026; none of the repos is gated):

- All ten are vision-language checkpoints; only the text decoder is loaded
  and tapped. Qwen uses `Qwen3_5ForConditionalGeneration`; Gemma 31B uses
  `Gemma4ForConditionalGeneration`; Gemma 12B uses the separate
  `Gemma4UnifiedForConditionalGeneration` ("encoder-free") class. The decoder
  stack is at `model.language_model`.
- **Qwen thinking toggle.** `enable_thinking` is always passed explicitly:
  the 0.8B and 2B templates default to thinking **off**, the 4B and larger
  default to **on**. With `enable_thinking=False` every Qwen template ends
  the prompt with `<think>

</think>

`; with `True` it ends with
  `<think>
`.
- **Qwen3.8 effort.** Locked at `reasoning_effort="medium"`. The default
  (`xhigh`) and `low` prepend an instruction paragraph to the system prompt;
  `medium` adds nothing, so Qwen3.8's `pre_think` prefix is byte-identical
  across modes, as it is for Qwen3.5-27B, its paired point.
- **Gemma thinking toggle.** `enable_thinking=True` in the chat template
  (it emits `<|think|>` at the start of the system turn). With thinking
  off, the template itself appends the empty block
  `<|channel>thought
<channel|>` to the prompt. PT checkpoints have no chat
  template.
- **Reasoning tokens.** Qwen: `<think>` / `</think>` (single tokens).
  Gemma: open `<|channel>thought
`, close `<channel|>` (`<|channel>`,
  `<channel|>` and `<|think|>` are single special tokens).
- **Training cutoffs.** Gemma 4: January 2025 (model card, all four repos).
  Qwen3.5 / Qwen3.8: not stated, so `is_post_cutoff` is unknown (missing)
  for Qwen rows.
- **Recommended sampling** on the model cards is T = 1.0 (top_k 20–64, and
  presence penalty 1.5 for some Qwen modes). The study deliberately holds
  T = 0.8 / top_p = 0.95 with no penalties for every model (§3.1); the loop
  rate is measured in Phase 5A.

- All models run in bf16, unquantized, text decoder only (vision towers
  bypassed).
- `MODEL_SPECS` records `train_cutoff` per model (`"2025-01"` for Gemma 4,
  missing for Qwen), used only for the AIME contamination flag (§2). For
  Gemma, AIME 2025 is post-cutoff.
- PT models have no chat template and no thinking mode. They enter H3 only,
  never H5.

## 2. Tiers

Six tiers, `N_PER_CELL = 500`, same split proportions as v3.

| Tier | Source | Answer form | Change vs. v3 |
|---|---|---|---|
| R1 | PopQA, top popularity quintile | entity | carried over |
| R2 | PopQA, bottom popularity quintile | entity | carried over |
| R3 | SimpleQA | short | carried over |
| C2 | MATH levels 1–2 | latex | carried over (informative for 0.8B–4B) |
| C3 | MATH **level 5 only** (all 12,500 MATH problems; 3,345 level-5 items remain after excluding the `prod500` bank) | latex | was levels 4–5 |
| C4 | AIME 1983–2024 (`di-zhang-fdu/AIME_1983_2024`, MIT) + AIME 2025 (`opencompass/AIME2025`, MIT); 963 items, integer 0–999 | numeric | new |

- **Dropped:** C1 (GSM8K; saturated at 9B–31B) and GPQA Diamond (N=198 is
  too small, it has a 25% multiple-choice chance floor, and the dataset asks
  that its items not be republished, which this repo's tables would do).
- **Leakage:** zero overlap with `prod500/data/question_bank.json`, asserted
  at build time.
- **Accuracy band** 25–80% stays a recorded covariate (`in_band`); no cell is
  deleted for being outside it.
- **AIME contamination.** Most AIME items predate every model's training
  cutoff. Each C4 item stores `aime_year`; `is_post_cutoff` is computed per
  (model, item) from `train_cutoff`. `aime_year` enters the hierarchical
  regression as a covariate. Any post-cutoff slice is **descriptive only**:
  for Gemma 4 (cutoff January 2025) it is the 30 AIME 2025 items; for Qwen
  the cutoff is not published, so no Qwen slice exists.
- **AIME 2026 is excluded.** The only source found (`MathArena/aime_2026`)
  is CC BY-NC-SA 4.0, whose share-alike terms would extend to this repo's
  per-question tables. The source originally named in the spec
  (`TianHongZXY/aime-1983-2025`) was rejected: no license and no year field.

## 3. Generation and decoding

### 3.1 One decoding policy for every stage and both modes

All generation stages (`pilot`, `verbal`, `forced`, `sample`) use
`T = 0.8`, `top_p = 0.95`, with a fixed per-item seed, in both thinking
modes. There is no greedy pass anywhere.

Why: Qwen's guidance is that greedy decoding in thinking mode produces
repetition loops. A decoding policy that differs between modes would
confound H5 with decoding.

Stated consequences:

1. **Decoding shift vs. v3.** R1–R3 and C2 were greedy in `prod500`. Any
   cross-study comparison on those tiers includes this change.
2. **H0 picks up sampling variance.** Each verbal format is a single draw at
   T = 0.8, so format agreement includes a sampling-noise component that
   v3's greedy H0 did not have.
3. **Reproducibility is per-seed, not bitwise.** vLLM fixed seeds do not
   guarantee bit-identical output across different batch compositions, so a
   resumed run may differ from an uninterrupted one at the token level.

### 3.2 No separate EXTRACT pass

EXTRACT used the SAMPLE prompt in v3. With both at T = 0.8 it would be an
11th sample, so v4 reuses `sample[0]` as the trace the probe taps. The
`post_think` tap is therefore always on one of the N = 10 samples that the
behavioral signal is computed from.

### 3.3 Thinking budget and budget forcing

`MAX_THINKING_TOKENS` = **[5A]**, chosen from {2048, 4096} (default 4096).

- **Call 1:** `max_tokens = MAX_THINKING_TOKENS + max_new_tokens(tier)`.
- If the closing reasoning token does not appear within the first
  `MAX_THINKING_TOKENS` generated tokens, the output is cut there, the
  pipeline appends `\n` + close token + `\n`, and **Call 2** generates the
  answer (`max_tokens = max_new_tokens(tier)`). The row records
  `forced_close = True`.
- If the close token appears within budget but the answer then hits the
  length limit, the row records `answer_truncated = True`.

**Answer cap on CoT tiers.** `max_new_tokens` is **4096** on C2–C4 (equal
to `MAX_THINKING_TOKENS`) and 32 on R1–R3. v3 used 320/448 on its CoT
tiers. The cap was raised before the freeze on Phase 5A evidence
(Molab, Dec 2026, 40 items × 5 samples per cell, cap 2048): with thinking
off, the 27–31B models do not keep the `REASONING:` block short on MATH
level 5 and AIME (median 150–350 tokens; 17–41% of answers > 448 for
Qwen3.5/3.8-27B and 11–22% for Gemma 4 31B-it; still writing at 2048:
8–17.5% and 1.5–3.5%). Answers between 448 and 2048 tokens all parse and
are 57–79% (Qwen) and 63% (Gemma) correct, so a 448 cap discarded mostly
valid rows and lost both ANSWER and CONFIDENCE. With thinking on, 21–52%
(Qwen3.8; p99 ~930 tokens) and 8.5–23.5% (Gemma; 95% of them correct) of
post-think answers exceed 448. Setting the answer cap equal to the
thinking budget gives the `off` arm's visible reasoning the same room as
the `on` arm's native trace. For comparability, the two v3 models that hit
the old caps (Qwen2.5-0.5B/1.5B Instruct, cut mid-REASONING on 20–57% of
CoT rows; 3B/7B stayed under 2%) are rerun on the v3 code with the same cap
(branch `prod500-recap`, run `prod500_recap`); `prod500` itself is unchanged.

`forced_close` is a covariate in every H5 model, and a pre-registered
sensitivity analysis repeats H5 on `forced_close = False` rows only.
**On forced-close rows the closing token was inserted by the pipeline, not
generated by the model**, so the `post_think` tap there reads a state the
model never chose to end. The `forced_close = False` sensitivity analysis
is therefore also the test that isolates model-generated closing tokens
from pipeline-inserted ones.

### 3.4 Prompt changes under thinking

- The `REASONING: <at most 3 short sentences>` block (CoT tiers) is
  suppressed when thinking is on, so it does not compete with the native
  trace. On C-tiers, the H5 contrast is therefore "prompted visible CoT (off)
  vs. native thinking (on)". The instruction still asks for at most 3 short
  sentences (unchanged from v3), but the 27–31B models do not comply on hard
  math (§3.3), so `off` is prompted CoT of whatever length the model writes,
  up to the 4096-token answer cap, not brief CoT. Non-compliance with the
  length instruction is itself reported per model and tier (median visible
  length, share > 448 tokens). On R-tiers there is no prompted CoT in either
  mode.
- PT/base generations stop at the next few-shot `\nQuestion:` boundary; text after it was never used.
- **Third arm `off_nocot` (added after the first GPU smoke run).** Because of
  the line above, on C-tiers the H5 on − off contrast changes two things at
  once (prompted visible CoT → native thinking), and Qwen's `pre_think`
  prefix differs between the modes there (the smoke run measured `pre_think`
  cosine on vs off of 0.72–0.85 on C2/C4, against ≥ 0.999 on R1). The design
  above is kept, and a third mode is added: **`off_nocot`** = thinking off
  (same chat-template kwargs as `off`, the empty thought block stays in the
  prompt) with the `REASONING:` line suppressed, i.e. exactly the `on`
  prompt's user turn with thinking disabled. It runs on **C-tiers only** (on
  R-tiers it would equal `off`) and on **IT / Qwen models only** (`THINKING_MODES`
  default `("off", "on", "off_nocot")`; `Config.thinking_modes_for` filters
  the model, `mode_applies` / `Config.tiers_for_mode` the tier). Everywhere
  else it behaves as thinking off: no thinking budget, no budget forcing, the
  off rules of `split_thinking` / `visible_answer_span`, `pre_think` and
  `post_think` as in `off` (the prefilled empty block's close token). Raw and
  activation files are keyed by the mode, so it has disjoint files. For Qwen
  the prefix through the assistant header is byte-identical between `on` and
  `off_nocot`.
- Verbal confidence is elicited after the thought block, in the same order
  as v3: A/B `ANSWER → CONFIDENCE`, C `DECISION → ANSWER`. Parsing reads
  only the visible text after the close token.
- **Bare-answer parse fallback (pre-registered after the first GPU smoke
  run).** The strict `KEY: VALUE` parser graded a bare answer as a parse
  failure, hence wrong. In the smoke run Qwen3.5-0.8B (T=0.8, thinking off)
  answered R1 questions with the bare answer (for example `Princess
  Prachaipong`, no `ANSWER:` prefix) and scored 1.7% R1 accuracy, while
  Gemma 12B parsed about 100% strict. Rule: when the `ANSWER` field is
  absent and the visible text (after the thought block), stripped of
  whitespace and a trailing period, is a single line of at most
  `BARE_ANSWER_MAX_CHARS` (default 80) characters with no `KEY:`-style token
  (`ANSWER`, `CONFIDENCE`, `DECISION`, `REASONING` in any case, or any
  uppercase token of 3+ letters followed by a colon; no fuzzy matching of
  misspelled keys), the whole line is taken as the answer and the row gets
  `parse_mode="bare"` (`parse_ok` True). Strict successes get `"strict"`,
  failures `"failed"`. The fallback applies only to the answer-only variants
  (FORCED, SAMPLE and the sample[0]-derived EXTRACT row). Formats A, B and C
  are unaffected: a bare line there remains a parse failure, since the
  confidence or decision cannot be inferred. `BARE_ANSWER_FALLBACK=False`
  restores the strict parser exactly. `parse_mode` is carried into graded
  rows and the assembled signals (ground-truth row's mode); `t17_pilot_summary`
  reports `bare_rate` per (model, tier, thinking_mode). Two strict-only
  sensitivity analyses are reported and do not enter any verdict: H5
  `strict_parse_only` (items whose ground-truth row is `bare` dropped) and
  H1 `complete_case.h1_strict_parse_only`.
- Empty thought blocks in thinking-off mode are **kept**. Qwen's template
  inserts `<think>\n\n</think>`; Gemma 4 12B/31B generate an empty thought
  block themselves. Stripping either puts the model out of distribution.

## 4. Signal 2 — behavioral confidence (changes only)

- Sequence log-probabilities come from vLLM with
  `logprobs_mode = "raw_logprobs"` (the unwarped model distribution, the
  same quantity v3's teacher-forced pass computed).
- They are averaged over **visible answer tokens only**: tokens after the
  close token, excluding trailing stop/pad, and including Call 2 on
  forced-close rows. Otherwise 2–4k thinking tokens dominate the mean.
- **Backend parity (pass rule, Phase 5A):** against HF teacher-forced
  `sequence_logprobs()` on 20 normal rows plus forced-close rows, per-token
  MAE ≤ 0.05 nats and sequence-mean Spearman ρ ≥ 0.99. If this fails, the
  HF path is used for log-probabilities.

## 5. Signal 3 — internal confidence (changes only)

### 5.1 Two taps

Both taps come from one HF prefill pass over the saved prompt + `sample[0]`
trace, with all 21 depth percentiles (0, 5, …, 100). Sequences longer than
the prefill limit raise an error; they are never truncated, since right
truncation would remove the close token.

| Tap | Position | Defined for |
|---|---|---|
| `pre_think` | end of the assistant header, immediately before the open reasoning token; for PT models, the last few-shot prompt token | all models |
| `post_think` | the close reasoning token (`</think>` for Qwen; `<channel|>` for Gemma 4). In thinking-off mode this is the close token of the empty block, which every IT template places in the prompt. | IT / Qwen models only |

**Identity of `pre_think` across modes.**
- For Qwen3.5 and Qwen3.8 (at `reasoning_effort="medium"`) the prefix up
  to `pre_think` is byte-identical in `off` and `on` **on the retrieval tiers
  (R1–R3) only**. On the CoT tiers (C2–C4) the user turn differs, because the
  `REASONING:` instruction is suppressed when thinking is on (§3.4); the
  first GPU smoke run confirmed it (`pre_think` cosine on vs off ≥ 0.999 on
  R1, 0.72–0.85 on C2/C4). On C-tiers the `pre_think` on − off difference
  therefore includes the effect of that instruction, like the Gemma caveat
  below. There the identical-prompt pair is **`off_nocot` vs `on`** (§3.4):
  byte-identical prefix. So the identity check covers R1–R3 (`off` vs `on`)
  and C2–C4 (`off_nocot` vs `on`); the pair compared is recorded per cell.
  Under causal attention the `pre_think` activations must be identical up to
  batching numerics. This is pre-registered as a **pipeline positive
  control** (§7, Gate 5).
- For Gemma 4, `<|think|>` is in the system prompt when thinking is on, so
  the prefix differs. Any `pre_think` on − off difference on Gemma includes
  the effect of that control token.

**Unexpected thought blocks.** In thinking-off mode the empty block is part
of the prompt for every IT model, so the off-mode `post_think` position is
fixed. A model can still open a second reasoning block in its visible
output (off mode), or fail to open one (on mode). Such rows are flagged
`unexpected_thought_block = True`, their `post_think` is missing, and their
verbal answer is parsed only from text after the last close token. The rate
is reported per cell.

### 5.2 One pre-registered label per tap

| Tap | Primary label | Secondary |
|---|---|---|
| `pre_think` | `entropy`: median split of semantic-entropy confidence over the N = 10 samples (as in v3) | `sample_majority_correct` (≥ 5 of 10 samples correct) |
| `post_think` | `trace_correct`: correctness of the tapped `sample[0]` trace | `entropy` (flagged: asks whether one trace's end state predicts dispersion across traces) |

For the H5 `post_think` vs. `pre_think` comparison, both taps are scored on
the **same** targets (`trace_correct` and `sample_majority_correct`).

**Median-split degeneracy.** Thinking-on models will often give the same
answer in all 10 samples. When more than half of a cell's items are
unanimous, the median of `confidence_behavioral` is its maximum, and
`vals >= median` reduces to a **unanimous vs. not-unanimous** split. This is
accepted and stated: the label then means "did the samples disagree at
all". `pct_unanimous` is reported per cell. If the not-unanimous class is
too small, the class-balance guard (§5.3) skips the cell.

### 5.3 Probe guards and baselines

- **Class-balance guard:** probes are fitted, and H1/H4 reported, only when
  `min(n_pos, n_neg) ≥ 10` on train and `≥ 5` on calibration and test.
  Skipped cells are logged (`probe_skipped_class_imbalance`) and listed,
  never silently dropped.
- **`p0` negative control** (|AUROC(p0) − 0.5| ≤ 0.10) is blocking on
  **both** taps.
- **Baselines:** prompt-only TF-IDF for both taps. For `post_think`, also a
  **trace-length + trace-TF-IDF** baseline. A `post_think` probe that does
  not beat it is reading "long trace = hard item", not internal confidence.
- Each sweep row records `layer_type` (linear-attention / sliding-window vs.
  full / global, from the model config) and relative depth l/L. This is
  descriptive; no hypothesis is pre-registered on layer type.

## 6. Hypotheses

H0, H2 and H4 keep their v3 statements and pass rules, applied per
(model, tier, thinking mode). Only changed cards are restated.

### H1 · signal calibration (estimator changed)

- **Statement:** unchanged from v3.
- **Primary estimator:** Murphy **resolution** per signal on the
  **complete-case** test rows (items with all three signals present).
  Pass if the bootstrap CI on Δ resolution (best − worst signal) excludes 0.
- **Secondary:** ECE at 10 and 15 bins, and Brier, on the same rows.
- **Why changed:** in v3 the ECE ordering was not distinguishable, while the
  CPU re-analysis found behavioral resolution exceeding verbal resolution
  4.3× (`PLAN.md` §17.2). Resolution is the
  quantity that separates the signals. Complete-case rows keep all three
  signals on the same items.

### H3 · post-training (pairs changed)

- **Pairs:** `(gemma4-12b-pt, gemma4-12b-it)` and
  `(gemma4-31b-pt, gemma4-31b-it)`, thinking **off** only.
- **Internal signal:** `pre_think` only (PT models have no `post_think`).
- **Gate 4 pre-check (pilot):** each PT model must give
  `MIN_DISTINCT_VERBAL ≥ 3` distinct values on Format B. If not, H3 is
  reported as untestable for that pair, as in v3.
- Statement, estimator and pass rule are otherwise inherited from v3.

### H4 · depth onset (scope widened)

- Primary test unchanged: 21-tap grid, `two_consecutive` onset rule,
  retrieval-minus-reasoning onset CI excludes 0.
- Run separately on `pre_think` and `post_think`. The `pre_think` result
  is the one comparable with v3.

### H5 · the thinking effect (new)

- **Statement.** On identical weights, thinking changes the three
  confidence signals differently: it improves internal and verbal
  confidence on reasoning tiers, and has little effect on retrieval tiers.
- **Unit.** Paired item-level differences Δ = on − off, same model and same
  item, IT/Qwen models only. Only items with valid rows in both modes are
  used. The primary contrast, estimators, predictions and pass rule below are
  unchanged by the third arm. On C-tiers the contrast is worded as **native
  thinking beyond prompted visible CoT** (`off` already carries the
  `REASONING:` line, §3.4); the decomposition below separates the two
  components and is secondary.
- **Pre-registered directional predictions:**

| ID | Quantity | Reasoning tiers (C2–C4) | Retrieval tiers (R1–R3) |
|---|---|---|---|
| H5a | accuracy | Δ > 0 | \|Δ\| small; no direction predicted |
| H5b | verbal Murphy resolution | Δ > 0 | no improvement (Δ ≤ 0 or CI includes 0) |
| H5c | H0 format agreement (Spearman) | Δ > 0 | no direction predicted |
| H5d | probe AUROC, `post_think(on) − post_think(off)`, on `trace_correct` | Δ > 0 | CI includes 0 |
| H5e | probe AUROC, `post_think(on) − pre_think`, same targets | Δ > 0 | CI includes 0 |
| H5f | onset depth, `post_think(on)` vs `pre_think` | earlier onset; retrieval–reasoning onset gap (H4) shrinks | — |

- **Reasoning behind the predictions.** Thinking is extra computation, not
  extra knowledge. Where the answer must be computed, the trace's end state
  should encode whether it was found (H5d–f), and a model that has worked
  the problem should report confidence that tracks correctness better
  (H5b). Where the answer must be recalled, thinking cannot add the fact,
  so all three signals should change little.
- **Estimator.** Cluster bootstrap over items (2000 draws), per model and
  tier family, pooled across models in the hierarchical regression with
  `thinking_mode`, `thinking_tokens`, `forced_close` and `aime_year` as
  covariates.
- **Pass rule.** Each subtest passes if its 95% CI excludes 0 in the
  predicted direction on reasoning tiers, after Holm correction across
  H5a–H5f. H5d and H5e also require the `post_think` probe to beat the
  trace-length + trace-TF-IDF baseline.
- **Sensitivity analyses (reported, not used for the verdict):**
  `forced_close = False` rows only (§3.3); C4 split by `is_post_cutoff`
  (descriptive); Gemma with `unexpected_thought_block` rows excluded.
- **Falsified if.** Every subtest's CI on reasoning tiers includes 0 or
  points the wrong way, or the reasoning and retrieval Δs are
  indistinguishable.

**H5 decomposition (secondary, descriptive; reported, not tested for a
verdict).** On C-tiers, with the third arm `off_nocot` (§3.4), per model and
pooled, paired per item:
- Δ_cot = off − off_nocot (effect of the prompted visible CoT);
- Δ_native = on − off (native thinking beyond prompted CoT; this is H5 itself,
  not re-derived);
- Δ_total = on − off_nocot (thinking vs no reasoning).

Quantities: accuracy, verbal Murphy resolution, probe AUROC at `post_think`
and at `pre_think` (both on `trace_correct`, test split), computed with H5's
own estimators (same cluster bootstrap over items, same statistics). Holm
runs within each scope over the contrast × quantity family (12 tests). No
direction is predicted, there is no pass rule, and the H5 verdict does not
read it. Output: `derived/h5_thinking_effect.json` under `decomposition`,
table `t16b_h5_decomposition`, figure `fig9_h5_decomposition`. On identical
item sets Δ_total = Δ_cot + Δ_native exactly for accuracy.

**H5 implementation notes** (choices the card does not pin down; code:
`test_h5`).
- *Estimator.* Clusters are items `(tier, qid)`, so a pooled draw takes the
  same item for every model. Pooled and per-model statistics are unweighted
  means of per-`(model, tier)` statistics. H5a uses all splits; H5b, H5d and
  H5e use the test split.
- *p-values and Holm.* p is the two-sided bootstrap p-value (2·min of the
  two tail masses, +1 smoothed). Holm runs over H5a–H5f within each
  `(model or pooled, family)`; the verdict reads the pooled reasoning rows.
  The CI on the reasoning tiers must also exclude 0 in the predicted
  direction. H5e passes only if both shared targets do (its p is the larger).
- *H5d/H5e per-item scores.* The sweep stores only AUROCs, so `stage_probe`
  also writes `derived/probe_test_scores.parquet`: per-item test-split
  scores at the percentile with the highest calibration AUROC, per
  `(cell, thinking_mode, tap, label)`. `PROBE_LABELS` now gives both taps
  both shared targets. Cells enter H5d/H5e if their activations are clean and
  their `p0` control passes (the validity part of Gate 3, not the AUROC part,
  which would select on the outcome).
- *H5f.* Unit is the `(model, tier)` cell, as in H4; Δ = onset(`post_think`,
  on) − onset(`pre_think`, on), both on `trace_correct`, cells where both
  taps reach the gate. The pass rule uses the reasoning Δ (earlier = negative).
  The change in the retrieval–reasoning gap is the reasoning − retrieval
  contrast of that Δ and is reported, not required.
- *Verdict order.* Supported is checked first; the falsification clauses
  (no reasoning CI in the predicted direction, or an indistinguishable
  reasoning − retrieval contrast on every sub-test) are recorded in the JSON
  and, when the verdict is "supported", the contrast clause is appended as a caveat.
- *`loop_rate`.* A thinking-on `sample[0]` trace is a loop when a substring
  of at least 50 characters occurs at least 3 times within its last 1,000
  characters (`LOOP_*` knobs).

## 7. Gates (additions to v3 §16)

- **Gate 3 (amended):** the `p0` negative control is blocking on both taps.
- **Gate 5 — thinking pipeline validity (new, Phase 5A):**
  1. Qwen3.5 and Qwen3.8 `pre_think` activations are identical across modes
     on R1–R3 (`off` vs `on`) and on C2–C4 (`off_nocot` vs `on`, whose
     prompts are identical), judged by minimum row cosine ≥ **[5A]** (primary;
     bf16 batching moves single elements by ~0.1 at depth while vectors stay
     parallel) and max absolute difference (secondary). The pair compared is
     reported per cell.
  2. The close token is found in ≥ 99% of thinking-on rows, counting
     forced-close rows.
  3. vLLM / HF log-probability parity (§4).
  4. `forced_close_rate` per cell is reported. Cells above **[5A]** are
     flagged as budget-dominated in every H5 table.

## 8. Experiments

| ID | Experiment | Tests | Gate |
|---|---|---|---|
| E0 | Question bank build + leakage check + grader regression tests (5 `prod500` Gate 1 failures) + 50-row spot check on C3/C4 | data quality | Gate 1 |
| E1 | Format agreement per thinking mode | H0, H5c | Gate 2 |
| E2 | Main run: all signals across models × tiers × modes (IT / Qwen: `off`, `on`, and `off_nocot` on C-tiers; PT: `off`) | H1, H2, H4, H5 (+ H5 decomposition) | — |
| E3 | Forced-answer companion | H2 | — |
| E4 | Dual-tap 21-percentile probe sweep | H4, H5d–f | Gate 3 |
| E5 | Gemma 4 PT elicitation (pilot) | infra | Gate 4 |
| E6 | PT vs. IT comparison, thinking off | H3 | Gate 4 |
| E8 | Phase 5A pilot: smoke test, throughput / budget benchmark, N = 50 hard-tier pilot, parity, Gate 5 | infra | Gate 5 |

## 9. Phase 5A summary (reported before the freeze)

Per cell: accuracy and `in_band`, `forced_close_rate`,
`answer_truncated_rate`, loop rate, `unexpected_thought_block` rate (Gemma,
thinking off), `pct_unanimous`, cells tripping the class-balance guard,
`p0` AUROC on both taps, Gemma PT distinct verbal values, logprob parity
(MAE, Spearman), projected GPU-hours (including the `off_nocot` arm on C-tiers). The full run does not start until
this is reviewed and the **[5A]** values are filled in and committed.

## 10. Standing risks

1. **Budget-dominated cells.** Too many forced closes on C4 at the chosen
   budget turn H5 into a truncation measurement. Mitigated by the
   `forced_close` covariate, sensitivity analysis and Gate 5 flag.
2. **Small models at chance on C4.** Expected; handled by the class-balance
   guard, not by deletion.
3. **Gemma PT verbal collapse** (the repeat of v3's H3 failure). Gate 4 is
   checked in the pilot, before compute is spent.
4. **Unanimity on thinking-on models** degrades the entropy label (§5.2).
5. **AIME contamination** is unavoidable for pre-2025 items; handled with a
   covariate and a descriptive slice only.
