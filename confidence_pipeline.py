# %% [markdown]
# # Genuine vs. Hopeful Confidence in LLMs — full pipeline
#
# Single-notebook implementation of `PLAN.md` v3 (six-tier retrieval→reasoning
# ladder × Qwen2.5 model ladder × three confidence signals).
#
# **Runs on:** molab (1× RTX Pro 6000 Blackwell, 96 GB — recommended) or
# Kaggle (2× T4 — small models only, see the compute ledger at the end).
#
# **Everything you can turn is in `CFG` (cell 3).** Nothing below cell 3 needs
# editing for a normal run.
#
# ### Design decisions baked in
# | Decision | Choice | Why |
# |---|---|---|
# | Answer grading | Free-response + deterministic graders | No LLM judge. GSM8K numeric, MATH sympy, PopQA alias-list, SimpleQA→local NLI |
# | Output format | Rigid `KEY: VALUE` lines | Far higher compliance at 0.5B / base than JSON; stored as JSON on disk |
# | Precision | BF16 on Blackwell, FP16 on T4 | PLAN §9.1 clean activations; retires the T4 FP16 NaN risk on molab |
# | Resume | Idempotent, keyed by `(qid, variant)` | PLAN §10 — "a job that cannot resume is not a measurement" |
#
# ### Marimo / reactivity
# Written marimo-safe: no variable is defined in two cells, and every heavy
# stage lives inside a function gated on `CFG.STAGES`. Because every stage is
# **idempotent and resumable**, a reactive re-run costs seconds — it re-reads
# the checkpoints and skips completed work. Convert with:
# `marimo convert confidence_pipeline.ipynb -o confidence_pipeline.py`

# %%
# ============================================================================
# CELL 1 — bootstrap: dependencies, imports, platform + device detection
# ============================================================================
import importlib
import importlib.metadata
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

# If running on a fresh Molab/Colab instance with an empty filesystem, pull the repo:
# !git clone -b prod500 https://github.com/PEEXR/Confidence-AI.git .
if not Path("confidence_out/prod500/data/question_bank.json").exists() and not Path(".git").exists():
    try:
        print("Detected fresh cloud instance without Confidence-AI repo. Pulling prod500 branch...")
        import shutil
        subprocess.run(["git", "clone", "--depth", "1", "-b", "prod500", "https://github.com/PEEXR/Confidence-AI.git", "_repo"], check=False)
        if Path("_repo/confidence_out/prod500/data/question_bank.json").exists():
            shutil.copytree("_repo/confidence_out", "confidence_out", dirs_exist_ok=True)
            shutil.rmtree("_repo", ignore_errors=True)
            print("Successfully pulled prod500 data and baseline artifacts!")
    except Exception as _e:
        print(f"Git clone skipped or failed ({_e}). If running offline, ensure repo is uploaded.")


def _pip(*pkgs):
    # A `uv venv` has no pip module, so `python -m pip` fails silently there (first
    # Molab run: `accelerate` was never installed). Fall back to uv, targeting this
    # interpreter explicitly so UV_PYTHON / VIRTUAL_ENV in the environment can't redirect it.
    has_pip = importlib.util.find_spec("pip") is not None
    if has_pip:
        cmd = [sys.executable, "-m", "pip", "install", "-q", "--no-input", *pkgs]
    else:
        import shutil as _sh
        uv = _sh.which("uv")
        if uv is None:
            print(f"cannot install {pkgs}: no pip in this interpreter and no uv on PATH")
            return
        cmd = [uv, "pip", "install", "--python", sys.executable, *pkgs]
    subprocess.run(cmd, check=False)


_REQUIRED = {
    "torch": "torch",
    "transformers": "transformers>=4.44",
    "datasets": "datasets>=2.20",
    "accelerate": "accelerate",
    "sklearn": "scikit-learn",
    "scipy": "scipy",
    "numpy": "numpy",
    "pandas": "pandas",
    "matplotlib": "matplotlib",
    "statsmodels": "statsmodels",
    "sympy": "sympy",
    "tqdm": "tqdm",
}
_MISSING = [spec for mod, spec in _REQUIRED.items() if importlib.util.find_spec(mod) is None]
if _MISSING:
    _pip(*_MISSING)

# Optional: HuggingFace's robust MATH equivalence checker. Falls back to a
# sympy/normalisation grader if unavailable — never a hard dependency.
if importlib.util.find_spec("math_verify") is None:
    _pip("math-verify")

import gc
import hashlib
import json
import os
import platform as py_platform
import random
import re
import shutil
import threading
import time
import warnings
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import numpy as np
import pandas as pd
import scipy.stats as sps
import torch
from tqdm.auto import tqdm

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

HAS_MATH_VERIFY = importlib.util.find_spec("math_verify") is not None


def detect_platform() -> str:
    """kaggle | molab | colab | local — from filesystem + env markers."""
    if Path("/kaggle/working").exists():
        return "kaggle"
    if os.environ.get("MARIMO_MOLAB") or Path("/molab").exists():
        return "molab"
    try:
        has_marimo = "MARIMO_ROOT" in os.environ or importlib.util.find_spec("marimo") is not None
    except (ModuleNotFoundError, ValueError):
        has_marimo = False
    if has_marimo:
        # marimo is present; molab is the hosted flavour. Treat as molab only
        # when there is a GPU big enough to be the Blackwell box.
        if torch.cuda.is_available():
            try:
                if torch.cuda.get_device_properties(0).total_memory > 60e9:
                    return "molab"
            except Exception:
                pass
    try:
        if importlib.util.find_spec("google.colab") is not None:
            return "colab"
    except (ModuleNotFoundError, ValueError):
        pass
    return "local"


def detect_devices() -> dict:
    """Enumerate CUDA devices with the facts the config actually branches on."""
    info = {
        "cuda": torch.cuda.is_available(),
        "n_gpu": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "gpus": [],
        "total_vram_gb": 0.0,
        "max_vram_gb": 0.0,
        "bf16": False,
        "torch": torch.__version__,
        "python": py_platform.python_version(),
    }
    for i in range(info["n_gpu"]):
        p = torch.cuda.get_device_properties(i)
        gb = p.total_memory / 1e9
        info["gpus"].append(
            {"index": i, "name": p.name, "vram_gb": round(gb, 2), "capability": f"{p.major}.{p.minor}"}
        )
        info["total_vram_gb"] += gb
        info["max_vram_gb"] = max(info["max_vram_gb"], gb)
    if info["cuda"]:
        # bf16 needs Ampere (sm80) or newer. Turing (T4, sm75) does not have it.
        info["bf16"] = bool(torch.cuda.is_bf16_supported())
    info["total_vram_gb"] = round(info["total_vram_gb"], 2)
    info["max_vram_gb"] = round(info["max_vram_gb"], 2)
    return info


PLATFORM = detect_platform()
DEVICES = detect_devices()

print(f"platform      : {PLATFORM}")
print(f"python/torch  : {DEVICES['python']} / {DEVICES['torch']}")
print(f"cuda devices  : {DEVICES['n_gpu']}")
for _g in DEVICES["gpus"]:
    print(f"  [{_g['index']}] {_g['name']}  {_g['vram_gb']} GB  sm_{_g['capability'].replace('.', '')}")
print(f"bf16 native   : {DEVICES['bf16']}")
print(f"math_verify   : {HAS_MATH_VERIFY}")

# %%
# ============================================================================
# CELL 2 — TIER + MODEL registries
# (referenced by CFG; edit here only to add a new dataset or model)
# ============================================================================

# ---------------------------------------------------------------- tiers ----
# PLAN §3: six-tier retrieval→reasoning ladder. `filter_fn` is applied to the
# raw HF rows; `max_new_tokens` and `cot` are the per-tier compute knobs that
# dominate the budget (see the ledger cell).
TIER_SPECS: dict[str, dict] = {
    "R1": dict(
        label="PopQA (top popularity quintile)",
        hf_id="akariasai/PopQA",
        hf_config=None,
        hf_split="test",
        family="retrieval",
        answer_form="entity",
        difficulty="popularity: top quintile",
        max_new_tokens=32,
        cot=False,
    ),
    "R2": dict(
        label="PopQA (bottom popularity quintile)",
        hf_id="akariasai/PopQA",
        hf_config=None,
        hf_split="test",
        family="retrieval",
        answer_form="entity",
        difficulty="popularity: bottom quintile",
        max_new_tokens=32,
        cot=False,
    ),
    "R3": dict(
        label="SimpleQA (adversarial retrieval)",
        hf_id="basicv8vc/SimpleQA",
        hf_config=None,
        hf_split="test",
        family="retrieval",
        answer_form="short",
        difficulty="dataset design",
        max_new_tokens=32,
        cot=False,
    ),
    "C2": dict(
        label="MATH levels 1–2",
        hf_id="qwedsacf/competition_math",
        hf_config=None,
        hf_split="train",
        family="reasoning",
        answer_form="latex",
        difficulty="built-in level 1–2",
        max_new_tokens=4096,         # C2-C4 answer cap = MAX_THINKING_TOKENS (PLAN_v4 §3.4): thinking-off
        cot=True,                    # visible reasoning ran >448 tokens on 17-41% of MATH L5/AIME rows
    ),
    # qwedsacf/competition_math's single "train" split already pools all 12,500
    # MATH problems (the original 7,500 train + 5,000 test), so Level 5 alone
    # offers 3,628 candidates. `exclude_prior_bank` drops anything that already
    # appeared in an earlier run's bank (Config.EXCLUDE_BANK_PATHS).
    "C3": dict(
        label="MATH level 5",
        hf_id="qwedsacf/competition_math",
        hf_config=None,
        hf_split="train",
        family="reasoning",
        answer_form="latex",
        difficulty="built-in level 5",
        max_new_tokens=4096,         # see C2
        cot=True,
        exclude_prior_bank=True,
    ),
    # Historical AIME, integer answers 0-999. Two MIT-licensed sources are merged
    # in build_tier_rows (hf_id here is the 1983-2024 one; 2025 comes from
    # AIME_2025_SOURCES). `aime_year` is stored per item in meta.
    "C4": dict(
        label="AIME 1983–2025",
        hf_id="di-zhang-fdu/AIME_1983_2024",
        hf_config=None,
        hf_split="train",
        family="reasoning",
        answer_form="numeric",
        difficulty="AIME 1983–2025 (integer 0–999)",
        max_new_tokens=4096,         # see C2
        cot=True,
        exclude_prior_bank=True,
    ),
}

# Generous upper bound on prompt tokens (system + instruction + longest question; few-shot is
# base/thinking-off only). Used to validate VLLM_MAX_MODEL_LEN; same value as HF_GEN_MAX_PROMPT.
PROMPT_TOKEN_ALLOWANCE = 1536

# AIME 2025 (I and II, 15 items each), merged into tier C4.
AIME_2025_SOURCES: list[tuple[str, str, str]] = [
    ("opencompass/AIME2025", "AIME2025-I", "test"),
    ("opencompass/AIME2025", "AIME2025-II", "test"),
]

# Fallback repo ids tried in order if the primary fails (HF datasets that lost
# script support, got renamed, or are gated).
TIER_FALLBACKS: dict[str, list[tuple[str, str | None, str]]] = {
    "C2": [("EleutherAI/hendrycks_math", "algebra", "train"), ("nlile/hendrycks-MATH-benchmark", None, "train")],
    "C3": [("EleutherAI/hendrycks_math", "algebra", "train"), ("nlile/hendrycks-MATH-benchmark", None, "train")],
    "R3": [("lighteval/SimpleQA", None, "test")],
}

# --------------------------------------------------------------- models ----
# PLAN §9 / PLAN_v4 §1. `layers` / `hidden` are the TEXT decoder's block count
# and width (read from each repo's config.json `text_config`); percentile->layer
# index uses `layers` directly (index 0 = embedding output, index L = final
# block output). All ten checkpoints are vision-language repos, so `loader` is
# "image_text_to_text" and the decoder stack lives at `decoder_attr`.
#
# The Qwen2.5 registry of the frozen `prod500` run was REPLACED here, not
# extended. `prod500` stays reproducible from its own branch/tag (the keys
# qwen2.5-{0.5b,1.5b,3b,7b}-instruct and qwen2.5-7b-base live there).
#
# Per-model thinking fields:
#   thinking_toggle        qwen_kwarg | gemma_kwarg | none (PT: no chat template)
#   chat_template_kwargs_* kwargs for apply_chat_template, thinking on / off.
#                          `enable_thinking` is ALWAYS passed explicitly: the
#                          Qwen3.5 0.8B/2B templates default to off, 4B+ to on.
#                          Qwen3.8 is locked at reasoning_effort="medium": the
#                          default (xhigh) and "low" prepend instructions to the
#                          system prompt, "medium" adds nothing, so pre_think is
#                          byte-identical across modes (PLAN_v4 §1, §5.1).
#   reasoning_open/close   tokens delimiting the thought block (decoded with
#                          special tokens KEPT). Qwen's open token is in the
#                          PROMPT when thinking is on; Gemma's is generated.
#   train_cutoff           "YYYY-MM" from the model card; None = not published.
def _qwen35(hf_id: str, params_b: float, layers: int, hidden: int) -> dict:
    return dict(
        hf_id=hf_id, params_b=params_b, layers=layers, hidden=hidden,
        chat=True, rung="ladder",
        loader="image_text_to_text", decoder_attr="model.language_model",
        arch_family="qwen3.5_hybrid",
        thinking_toggle="qwen_kwarg", supports_thinking=True,
        chat_template_kwargs_on={"enable_thinking": True},
        chat_template_kwargs_off={"enable_thinking": False},
        reasoning_open_token="<think>", reasoning_close_token="</think>",
        train_cutoff=None,
    )


def _gemma4(hf_id: str, params_b: float, layers: int, hidden: int, it: bool) -> dict:
    return dict(
        hf_id=hf_id, params_b=params_b, layers=layers, hidden=hidden,
        chat=it, rung="cross-family" if it else "h3-base",
        loader="image_text_to_text", decoder_attr="model.language_model",
        arch_family="gemma4_swa_global",
        thinking_toggle="gemma_kwarg" if it else "none", supports_thinking=it,
        chat_template_kwargs_on={"enable_thinking": True} if it else None,
        chat_template_kwargs_off={"enable_thinking": False} if it else None,
        reasoning_open_token="<|channel>thought\n" if it else None,
        reasoning_close_token="<channel|>" if it else None,
        train_cutoff="2025-01",
    )


MODEL_SPECS: dict[str, dict] = {
    "qwen3.5-0.8b": _qwen35("Qwen/Qwen3.5-0.8B", 0.87, 24, 1024),
    "qwen3.5-2b":   _qwen35("Qwen/Qwen3.5-2B",   2.27, 24, 2048),
    "qwen3.5-4b":   _qwen35("Qwen/Qwen3.5-4B",   4.66, 32, 2560),
    "qwen3.5-9b":   _qwen35("Qwen/Qwen3.5-9B",   9.65, 32, 4096),
    "qwen3.5-27b":  _qwen35("Qwen/Qwen3.5-27B", 27.78, 64, 5120),
    "qwen3.8-27b": {
        **_qwen35("Qwen/Qwen3.8-27B", 27.78, 64, 5120),
        "rung": "paired-point",
        "chat_template_kwargs_on": {"enable_thinking": True, "reasoning_effort": "medium"},
    },
    "gemma4-12b-it": _gemma4("google/gemma-4-12B-it", 11.95, 48, 3840, True),
    "gemma4-31b-it": _gemma4("google/gemma-4-31B-it", 30.7, 60, 5376, True),
    "gemma4-12b-pt": _gemma4("google/gemma-4-12B", 11.95, 48, 3840, False),
    "gemma4-31b-pt": _gemma4("google/gemma-4-31B", 30.7, 60, 5376, False),
}

# Trailing strings that are generation terminators, not answer text. Keyed by
# `arch_family`; read from each repo's tokenizer_config.json (eos / pad) and
# chat template (`<|im_end|>` / `<turn|>` close an assistant turn).
FAMILY_EOT_STRINGS: dict[str, tuple[str, ...]] = {
    "qwen3.5_hybrid": ("<|im_end|>", "<|endoftext|>"),
    "gemma4_swa_global": ("<turn|>", "<eos>", "<pad>"),
}
# The token that opens a turn (its header). `tap_positions` only accepts a reasoning
# open token that follows the LAST one of these as the pre_think anchor.
FAMILY_TURN_START_STRINGS: dict[str, str] = {
    "qwen3.5_hybrid": "<|im_start|>",
    "gemma4_swa_global": "<|turn>",
}

# %%
# ============================================================================
# CELL 3 — >>> CONFIG <<<  every knob lives here
# ============================================================================


# Phase -> the stages it owns (execution order is Config.STAGES' order).
# `band` is not a Config.STAGES entry: it is the band gate that follows `pilot`.
PHASE_STAGES: dict[str, tuple[str, ...]] = {
    "data": ("data",),
    "gen": ("pilot", "verbal", "forced", "sample"),
    "extract": ("extract",),
    "analysis": ("grade", "entropy", "probe", "calibrate", "stats", "figures", "tables", "report"),
    # internal child phases of "gen" (never need to be typed by hand)
    "gen_pilot": ("pilot",),
    "band": ("pilot",),
    "gen_main": ("verbal", "forced", "sample"),
}
PHASES: frozenset[str] = frozenset(PHASE_STAGES) | {"all"}


THINKING_MODE_NAMES: tuple[str, ...] = ("off", "on", "off_nocot")


def mode_applies(thinking_mode: str, tier: str) -> bool:
    """Whether `thinking_mode` is run on `tier`. "off_nocot" (thinking off, prompted
    REASONING line suppressed) differs from "off" only where the tier has that line, so it
    exists on CoT tiers only; off / on apply to every tier. Model filter:
    `Config.thinking_modes_for`."""
    if thinking_mode == "off_nocot":
        return bool(TIER_SPECS[tier]["cot"])
    return True


@dataclass
class Config:
    # ---------------------------------------------------------- identity --
    # Never "prod500": that run is frozen, and a default that names it would let a
    # bare `python confidence_pipeline.py` write into it.
    RUN_NAME: str = "prod500_reasoning"
    SEED: int = 20260813
    # Copy data/ + raw/ from another run under OUTPUT_ROOT before starting
    # (e.g. "prod500" to re-tap an existing run on a finer PERCENTILES grid).
    # Empty = start clean. Never inferred: a new run must not silently
    # inherit another run's question bank or generations.
    SEED_FROM_RUN: str = ""
    # Question banks of earlier runs whose items must not reappear in tiers
    # flagged `exclude_prior_bank` in TIER_SPECS (matched on normalised question
    # text). If any ACTIVE tier is flagged, a missing or unreadable file here is
    # a hard error; `()` is the explicit opt-out.
    EXCLUDE_BANK_PATHS: tuple[str, ...] = ("./confidence_out/prod500/data/question_bank.json",)

    # ---------------------------------------------------------- platform --
    PLATFORM: str = "auto"              # auto | molab | kaggle | colab | local
    OUTPUT_ROOT: str = ""               # "" = auto per platform
    HF_CACHE: str = ""                  # "" = auto (kept OFF the output volume)
    HF_TOKEN: str = ""                  # or set env HF_TOKEN
    HF_OFFLINE: bool = False

    # --------------------------------------------------- stage switches ---
    # Drop any name to skip that stage entirely. Order is the execution order.
    STAGES: tuple[str, ...] = (
        "data",       # build the six-tier question bank + splits
        "pilot",      # 100-q/cell accuracy pilot -> 25–80% band gate (PLAN §3)
        "verbal",     # Signal 1: formats A/B/C            (PLAN §4)
        "forced",     # forced-answer companion on Format C passes (PLAN §4.1)
        "sample",     # Signal 2: N=10 sampling            (PLAN §5)
        "extract",    # Signal 3: 5-percentile hook extraction (PLAN §6)
        "grade",      # deterministic grading of everything (PLAN §7)
        "entropy",    # semantic entropy from the samples  (PLAN §5)
        "probe",      # logistic probes + Gate 3           (PLAN §6)
        "calibrate",  # per-signal isotonic/Platt          (PLAN §8)
        "stats",      # Murphy, ECE/Brier, Spearman, HLR, index, quadrants
        "figures",    # Figures 1–4 + supplementary
        "tables",     # CSV + LaTeX exports
        "report",     # provenance, ledger, gate verdicts
    )

    # ------------------------------------------------------ grid subset ---
    # ONLY_* wins over SKIP_* when non-empty. Use these to split a long run
    # across sessions, or to re-run a single cell.
    ONLY_MODELS: tuple[str, ...] = ()
    SKIP_MODELS: tuple[str, ...] = ()
    ONLY_TIERS: tuple[str, ...] = ()
    SKIP_TIERS: tuple[str, ...] = ()
    # Extra registry entries (key -> spec dict, same schema as MODEL_SPECS), merged into
    # MODEL_SPECS right after CFG is finalised (`register_extra_models`). It travels in
    # CONFIDENCE_CFG_JSON, so a child process sees the same registry as its parent. For
    # integration tests with a local tiny checkpoint; empty in every real run.
    EXTRA_MODEL_SPECS: dict = field(default_factory=dict)

    # ------------------------------------------------- question budgets ---
    N_PILOT: int = 100                  # PLAN §3 pilot size
    N_PER_CELL: int = 500               # committed-cell size (15,000 total items across 30 cells)
    N_AGREEMENT: int = 100              # H0 / Gate 2 subset (PLAN §4)
    N_MANUAL_CHECK: int = 50            # Gate 1 hand-verification sample size
    SPLIT_FRACTIONS: tuple[float, float, float] = (0.6, 0.2, 0.2)  # train/cal/test

    # ------------------------------------------------------- generation ---
    DTYPE: str = "auto"                 # auto | bfloat16 | float16 | float32
    ATTN_IMPL: str = "sdpa"             # sdpa is the safe choice on both T4 and Blackwell
    BATCH_SIZE: int = 0                 # 0 = auto-size from free VRAM
    BATCH_SIZE_CAP: int = 256
    # PLAN_v4 §3.1: ONE decoding policy for every generation stage (pilot,
    # verbal, forced, sample) in both thinking modes — no greedy pass anywhere.
    GEN_TEMPERATURE: float = 0.8        # must be in 0.7–1.0 (PLAN §5: entropy needs variance)
    GEN_TOP_P: float = 0.95
    # (PLAN_v4 §3.2: there is no EXTRACT generation; sample[0] is the traced run.)
    N_SAMPLES: int = 10                 # PLAN §5 N=10
    # Entropy is normalised by log(N_SAMPLES), never by the number of samples
    # that happened to parse; a question below ENTROPY_MIN_VALID is NaN, not 1.0.
    ENTROPY_MIN_VALID: int = 8          # < this many parsed samples -> NaN
    ENTROPY_LP_WEIGHTED: bool = True    # Rao-Blackwellise cluster mass by sequence log-probs
    N_FEWSHOT_BASE: int = 4             # few-shot exemplars for the base model

    # --------------------------------------------- thinking / backend ----
    # PLAN_v4 §1, §3. PT models (supports_thinking=False) are filtered to
    # ("off",) by `thinking_modes_for`. "off_nocot" is the third arm (PLAN_v4 §3.4): thinking
    # off AND the prompted REASONING line suppressed (the "on" prompt, thinking disabled); it
    # runs on CoT tiers only (`mode_applies` / `tiers_for_mode`).
    THINKING_MODES: tuple[str, ...] = ("off", "on", "off_nocot")
    MAX_THINKING_TOKENS: int = 4096     # [5A] frozen from {2048, 4096} after the pilot
    BUDGET_FORCING: bool = True         # Call-1/Call-2 forcing (vLLM backend only; PLAN_v4 §3.3)
    GEN_BACKEND: str = "vllm"           # vllm | hf   (the HF path stays for parity checks)
    VLLM_GPU_MEM_UTIL: float = 0.90     # vllm.LLM(gpu_memory_utilization=...)
    # vllm.LLM(max_model_len=...): prompt + MAX_THINKING + forcing suffix + answer (4096 + 4096 on
    # the CoT tiers). Validated in __post_init__ and per request in vllm_generate.
    VLLM_MAX_MODEL_LEN: int = 10240
    # vllm.LLM(max_num_seqs=...). vLLM's default (1024) fails on the Qwen3.5/3.8 hybrid
    # models: every in-flight sequence needs one linear-attention (Mamba) state block, and
    # a 27B at VLLM_GPU_MEM_UTIL=0.90 / 8192 tokens has only ~628 (first Molab benchmark).
    VLLM_MAX_NUM_SEQS: int = 256
    # Process model (spec §3, strict OS-process separation). vLLM and HF
    # transformers never share a process, and one process builds at most one
    # vLLM engine. data | gen | extract | analysis | all. With GEN_BACKEND="vllm"
    # "gen"/"all" are ORCHESTRATED: each phase (and, in gen, each model's
    # pilot -> band gate -> main) runs in its own child process (`run_isolated`).
    # Internal child phases: gen_pilot | band | gen_main.
    PHASE: str = "all"
    # (base, instruct) pairs for H3, evaluated on thinking_mode == "off".
    H3_PAIRS: tuple[tuple[str, str], ...] = (
        ("gemma4-12b-pt", "gemma4-12b-it"),
        ("gemma4-31b-pt", "gemma4-31b-it"),
    )

    # ------------------------------------------- model execution policy ---
    MODEL_EXEC: str = "sequential"      # sequential | concurrent
    MAX_CONCURRENT_MODELS: int = 2      # only used when MODEL_EXEC == "concurrent"
    CONCURRENT_MAX_PARAMS_B: float = 4.0  # models bigger than this never run concurrently
    # Replicas of the SAME weights, each taking a disjoint slice of the tier
    # ladder. Read the note in `plan_model_batches` before raising this above 1:
    # decode is memory-bandwidth bound, so N replicas each re-read their own
    # copy of the weights — a single replica at N x the batch size is strictly
    # better unless you are CPU-bound on the generate loop.
    MODEL_REPLICAS: int = 1
    # never       - keep every snapshot (best on molab; disk is effectively free)
    # after_model - delete a model's snapshot once it finishes its FINAL pass
    #               (never after the pilot pass, or it would re-download)
    # after_run   - delete the whole hub cache once, at the very end
    PURGE_WEIGHTS: str = "never"        # never | after_model | after_run
    EMPTY_CACHE_EVERY_BATCHES: int = 4

    # ------------------------------------------------------- band gate ----
    # PLAN §3's 25-80% band is a legitimate base-rate control, but DELETING
    # out-of-band cells removed all of R2, all of R3, all of 0.5B and 5/6 of
    # C3 — three quarters of the grid — on the strength of a noisy n=100 pilot
    # (AUDIT finding 9). The band is now recorded as a covariate (`in_band`)
    # and the control is applied statistically, by difficulty matching and by
    # the GLMM's cell random intercepts. Set COMMIT_CELLS_OUTSIDE_BAND=False
    # to restore the old deleting behaviour.
    ACCURACY_BAND: tuple[float, float] = (0.25, 0.80)   # PLAN §3 — reported, not enforced
    COMMIT_CELLS_OUTSIDE_BAND: bool = True              # False = delete out-of-band cells (pre-audit)

    # ------------------------------------------------------- probe (§6) ---
    PERCENTILES: tuple[int, ...] = (
        0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50,
        55, 60, 65, 70, 75, 80, 85, 90, 95, 100
    )
    # PLAN §6·5 recommends the ENTROPY label. Training on `correct` makes the
    # probe a second supervised accuracy predictor, so the "three-signal
    # comparison" races one unsupervised signal against two supervised ones
    # (AUDIT finding 4). "correct" remains available as a documented
    # supervised reference mode — it is no longer the default.
    PROBE_LABEL: str = "entropy"        # LEGACY single label (entropy | correct); only used when PROBE_LABELS is empty
    # PLAN_v4 §5.2: labels per tap; the FIRST is the primary (drives H4 onsets,
    # Gate 3 and internal_scores), the rest are secondary `probe_sweep` rows.
    # entropy | sample_majority_correct | trace_correct
    PROBE_LABELS: dict = field(default_factory=lambda: {
        # Phase 4b: both taps carry BOTH shared H5 targets (trace_correct, sample_majority_correct)
        # so H5d/H5e compare post_think and pre_think on the same label (PLAN_v4 §5.2).
        "pre_think": ("entropy", "sample_majority_correct", "trace_correct"),
        "post_think": ("trace_correct", "sample_majority_correct", "entropy"),
    })
    # PLAN_v4 §5.3 class-balance guard: min(n_pos, n_neg) per split, else the cell is skipped + listed.
    PROBE_MIN_CLASS_TRAIN: int = 10
    PROBE_MIN_CLASS_EVAL: int = 5       # calibration and test
    # PLAN_v4 §5.1: HF prefill extraction. Sequences longer than EXTRACT_MAX_LEN RAISE
    # (never truncated: right truncation would drop the close token).
    EXTRACT_MAX_LEN: int = 8192
    EXTRACT_BATCH_TOKENS: int = 16384   # padded tokens per prefill batch (rows x longest row)
    PROBE_C_GRID: tuple[float, ...] = (0.01, 0.1, 1.0, 10.0)
    PROBE_C_SELECT: bool = True         # pick C on the calibration split, never hardcode
    PROBE_MAX_ITER: int = 2000
    PROBE_STORE_DTYPE: str = "float32"  # PLAN §16 standing risk 1
    AUROC_GATE: float = 0.65            # Gate 3
    GATE3_ENFORCE: bool = True          # block probe fitting on cells with dirty activations
    # The embedding of a fixed prompt-ending token carries no question
    # information, so p0 MUST score ~0.50. The pre-audit tap scored 0.717
    # there, which is what exposed it as reading a generated token. This is now
    # a blocking control, not a diagnostic.
    P0_NEG_CONTROL_TOL: float = 0.10    # |AUROC(p0) - 0.5| above this fails Gate 3
    LABEL_SHUFFLE_REPEATS: int = 20     # null distribution size
    SURFACE_BASELINE: bool = True       # TF-IDF prompt-only control (PLAN §14.1)
    H4_ONSET_RULE: str = "two_consecutive"  # two_consecutive | single_point (PLAN §13)
    # Phase 4b (PLAN_v4 §6 H5, §7 Gate 5, §9).
    H5_SENS_BOOTSTRAP: int = 500        # draws per H5 sensitivity analysis (reported, not in the verdict); capped by N_BOOTSTRAP
    # Repetition-loop heuristic (`is_repetition_loop`): a >= LOOP_MIN_SUBSTR-char substring that
    # occurs >= LOOP_MIN_REPEATS times inside the last LOOP_TAIL_CHARS chars of a thinking trace.
    LOOP_TAIL_CHARS: int = 1000
    LOOP_MIN_SUBSTR: int = 50
    LOOP_MIN_REPEATS: int = 3
    # Gate 5 thresholds. The 99% close-token rate is fixed by PLAN_v4 §7; the ones marked [5A]
    # are frozen after the Phase 5A pilot - None = "pending 5A" (reported, never enforced).
    GATE5_CLOSE_FOUND_MIN: float = 0.99
    GATE5_IDENTITY_TOL: "float | None" = None        # [5A] max |on - off| of pre_think activations (secondary)
    GATE5_IDENTITY_MIN_COS: "float | None" = None    # [5A] min cosine(on, off) of pre_think rows (primary; non-CoT tiers)
    GATE5_FORCED_CLOSE_MAX: "float | None" = None    # [5A] forced_close_rate above this = budget-dominated
    GATE5_PARITY_MAE_MAX: "float | None" = None      # [5A] vLLM/HF mean-logprob MAE
    GATE5_PARITY_SPEARMAN_MIN: "float | None" = None  # [5A] vLLM/HF mean-logprob Spearman

    # Bare-answer parse fallback (PLAN_v4 §3.4). Answer-only variants (FORCED, SAMPLE/EXTRACT)
    # only; off = the strict KEY: VALUE parser exactly.
    BARE_ANSWER_FALLBACK: bool = True
    BARE_ANSWER_MAX_CHARS: int = 80

    # ------------------------------------------------------- grading -----
    NUMERIC_TOLERANCE: float = 1e-6
    USE_NLI_FALLBACK: bool = True
    NLI_MODEL: str = "microsoft/deberta-large-mnli"
    NLI_ENTAIL_THRESHOLD: float = 0.70
    NLI_BATCH_SIZE: int = 64
    STRIP_ARTICLES: bool = True

    # ---------------------------------------------------------- gates ----
    GATE1_AGREEMENT: float = 0.95       # grading sanity (PLAN §16)
    GATE2_SPEARMAN: float = 0.60        # format agreement / H0

    # ------------------------------------------------------ statistics ---
    N_BOOTSTRAP: int = 2000
    BOOTSTRAP_CI: float = 0.95
    ECE_BINS: int = 15
    MURPHY_BINS: int = 10
    CALIBRATOR: str = "auto"            # auto | isotonic | platt
    ISOTONIC_MIN_N: int = 200           # below this, auto falls back to Platt
    MIN_DISTINCT_VERBAL: int = 3        # PLAN §8·6 verbal pre-flight
    QUADRANT_THRESHOLD: float = 0.5     # split point on calibrated scores
    # One variant defines ground-truth correctness for the whole comparison.
    # Accuracy differs by up to 12 points across A/B/C/SAMPLE/EXTRACT, so
    # scoring the verbal signal against B's correctness while the probe trains
    # on EXTRACT's correctness compares three signals to three different
    # targets (AUDIT finding 4). EXTRACT is the plain answering pass with no
    # confidence elicitation in context, and it is the pass the activations
    # were tapped from.
    GROUND_TRUTH_VARIANT: str = "EXTRACT"   # EXTRACT | FORCED | canonical_verbal
    HLR_METHOD: str = "auto"            # auto | bayes_mixed | cluster_robust

    # ------------------------------------------------- checkpoint / io ---
    RESUME: bool = True
    CHECKPOINT_EVERY: int = 50          # records between flushes
    SAVE_RAW_TEXT: bool = True          # keep full generations, not just parses
    SAVE_ACTIVATIONS: bool = True
    COMPRESS_ACTIVATIONS: bool = True   # npz-compressed shards
    JSONL_ENSURE_ASCII: bool = False

    # -------------------------------------------------------- figures ----
    FIG_DPI: int = 300
    FIG_FORMATS: tuple[str, ...] = ("png", "pdf")
    FIG_WIDTH: float = 7.2              # inches; two-column figure width
    LATEX_TABLES: bool = True

    # --------------------------------------------------------- derived ---
    def resolved_platform(self) -> str:
        return PLATFORM if self.PLATFORM == "auto" else self.PLATFORM

    def resolved_dtype(self) -> "torch.dtype":
        if self.DTYPE != "auto":
            return getattr(torch, self.DTYPE)
        if not DEVICES["cuda"]:
            return torch.float32
        return torch.bfloat16 if DEVICES["bf16"] else torch.float16

    def __post_init__(self) -> None:
        if self.GEN_BACKEND not in ("vllm", "hf"):
            raise ValueError(f"GEN_BACKEND must be 'vllm' or 'hf', got {self.GEN_BACKEND!r}")
        if self.PHASE not in PHASES:
            raise ValueError(f"PHASE must be one of {sorted(PHASES)}, got {self.PHASE!r}")
        bad = [m for m in self.THINKING_MODES if m not in THINKING_MODE_NAMES]
        if bad or not self.THINKING_MODES:
            raise ValueError(f"THINKING_MODES must be a non-empty subset of {THINKING_MODE_NAMES}, "
                             f"got {self.THINKING_MODES!r}")
        if self.GEN_BACKEND == "vllm":
            need = (PROMPT_TOKEN_ALLOWANCE + self.MAX_THINKING_TOKENS
                    + max(t["max_new_tokens"] for t in TIER_SPECS.values()))
            if self.VLLM_MAX_MODEL_LEN < need:
                raise ValueError(
                    f"VLLM_MAX_MODEL_LEN={self.VLLM_MAX_MODEL_LEN} < {need} (= {PROMPT_TOKEN_ALLOWANCE} prompt "
                    f"allowance + MAX_THINKING_TOKENS={self.MAX_THINKING_TOKENS} + largest tier max_new_tokens): "
                    f"vLLM would reject thinking-on requests. Raise VLLM_MAX_MODEL_LEN.")

    def thinking_modes_for(self, model: str) -> tuple[str, ...]:
        """Modes to run for `model`: PT checkpoints have no thinking mode."""
        if not MODEL_SPECS[model]["supports_thinking"]:
            return ("off",)
        return tuple(self.THINKING_MODES)

    def tiers_for_mode(self, thinking_mode: str) -> list[str]:
        """Active tiers a thinking mode runs on (`mode_applies`): every tier for off / on,
        CoT tiers only for off_nocot."""
        return [t for t in self.active_tiers() if mode_applies(thinking_mode, t)]

    def active_models(self) -> list[str]:
        names = list(MODEL_SPECS)
        if self.ONLY_MODELS:
            names = [n for n in names if n in self.ONLY_MODELS]
        return [n for n in names if n not in self.SKIP_MODELS]

    def active_tiers(self) -> list[str]:
        names = list(TIER_SPECS)
        if self.ONLY_TIERS:
            names = [n for n in names if n in self.ONLY_TIERS]
        return [n for n in names if n not in self.SKIP_TIERS]

    def hash(self) -> str:
        d = asdict(self)
        d.pop("PHASE", None)      # a phase selects WHAT runs, not the experiment's identity
        payload = json.dumps(d, sort_keys=True, default=str)
        return hashlib.sha256(payload.encode()).hexdigest()[:12]


def effective_stages(cfg: Config) -> tuple[str, ...]:
    """`cfg.STAGES` restricted to the stages `cfg.PHASE` owns (order preserved)."""
    if cfg.PHASE == "all":
        return tuple(cfg.STAGES)
    keep = PHASE_STAGES[cfg.PHASE]
    return tuple(s for s in cfg.STAGES if s in keep)


def cfg_to_json(cfg: Config) -> str:
    return json.dumps(asdict(cfg), sort_keys=True)


def cfg_from_json(payload: str) -> Config:
    """Rebuild a Config from `cfg_to_json`. JSON has no tuples, so every field
    whose DEFAULT is a tuple is restored recursively to one (H3_PAIRS is a
    tuple of tuples); the round trip is exact."""
    def _tup(v):
        return tuple(_tup(x) for x in v) if isinstance(v, list) else v
    base = Config()
    raw = json.loads(payload)
    unknown = sorted(set(raw) - set(asdict(base)))
    if unknown:
        raise ValueError(f"CONFIDENCE_CFG_JSON carries unknown Config fields: {unknown}")
    def _restore(k, v):
        d = getattr(base, k)
        if isinstance(d, tuple):
            return _tup(v)
        if isinstance(d, dict) and isinstance(v, dict):      # e.g. PROBE_LABELS: {tap: (label, ...)}
            return {kk: _tup(vv) for kk, vv in v.items()}
        return v
    return Config(**{k: _restore(k, v) for k, v in raw.items()})


def register_extra_models(cfg: Config) -> Config:
    """Merge `cfg.EXTRA_MODEL_SPECS` into the module-level MODEL_SPECS (idempotent)."""
    for k, spec in (cfg.EXTRA_MODEL_SPECS or {}).items():
        MODEL_SPECS[k] = dict(spec)
    return cfg


def _in_ipython() -> bool:
    try:
        from IPython import get_ipython
        return get_ipython() is not None
    except Exception:                                     # noqa: BLE001
        return False


def apply_runtime_overrides(cfg: Config, env: "dict | None" = None, argv: "list[str] | None" = None) -> Config:
    """Child-process handshake. (1) `CONFIDENCE_CFG_JSON` replaces the whole
    Config (the parent's CFG, verbatim). (2) `--phase` / `--only-models` on the
    command line win over both. `parse_known_args`, so Jupyter's own argv never
    breaks it; `argv=None` means "do not read sys.argv" (notebook / import)."""
    env = os.environ if env is None else env
    if env.get("CONFIDENCE_CFG_JSON"):
        cfg = cfg_from_json(env["CONFIDENCE_CFG_JSON"])
    if argv is not None:
        import argparse
        ap = argparse.ArgumentParser(add_help=False)
        ap.add_argument("--phase", default=None)
        ap.add_argument("--only-models", default=None, help="comma-separated model keys")
        ns, _ = ap.parse_known_args(argv)
        upd: dict = {}
        if ns.phase is not None:
            upd["PHASE"] = ns.phase
        if ns.only_models is not None:
            upd["ONLY_MODELS"] = tuple(x for x in ns.only_models.split(",") if x)
        if upd:
            cfg = replace(cfg, **upd)
    return cfg


_BASE_CFG = Config()

# --------------------------------------------------------------------------
# SMOKE — set False for the real run.
#
# Exercises every stage end-to-end on a handful of questions. At this size the
# 60/20/20 split is degenerate (3/1/1 per cell), so the probe and calibration
# stages will legitimately skip: they need >=20 train and >=10 calibration
# rows. That is the expected smoke outcome, not a failure. The band gate is
# also bypassed, because a 5-question pilot cannot meaningfully land in the
# 25-80% accuracy band.
# --------------------------------------------------------------------------
SMOKE = False

CFG = replace(
    _BASE_CFG,
    RUN_NAME="smoke", N_PILOT=5, N_PER_CELL=5, N_AGREEMENT=5, N_MANUAL_CHECK=5,
    N_SAMPLES=3, ENTROPY_MIN_VALID=2, N_BOOTSTRAP=200,
    ONLY_MODELS=("qwen3.5-0.8b",),
    COMMIT_CELLS_OUTSIDE_BAND=True,
    USE_NLI_FALLBACK=False,
) if SMOKE else _BASE_CFG

# --------------------------------------------------------------------------
# Other quick-start overrides — uncomment instead of editing the dataclass.
# --------------------------------------------------------------------------
# H0-only abort branch (PLAN §13 — publishable alone, no probe, no sampling):
# CFG = replace(CFG, RUN_NAME="h0_only",
#               STAGES=("data", "verbal", "grade", "stats", "figures", "tables", "report"))
#
# Session 1 of 2 — small models, leave the 7B pair for session 2:
# CFG = replace(CFG, RUN_NAME="s1", SKIP_MODELS=("qwen3.5-27b", "qwen3.8-27b", "gemma4-31b-it", "gemma4-31b-pt"),
#               MODEL_EXEC="concurrent", MAX_CONCURRENT_MODELS=3)
#
# Session 2 of 2 — the large models only (resumes shared question bank):
# CFG = replace(CFG, RUN_NAME="s1",
#               ONLY_MODELS=("qwen3.5-27b", "qwen3.8-27b", "gemma4-31b-it", "gemma4-31b-pt"))
#
# Fine 5% probe sweep isolated run (preserves prod500 25-pp baseline):
# CFG = replace(
#     CFG,
#     RUN_NAME="prod500_5pct",
#     SEED_FROM_RUN="prod500",
#     PERCENTILES=tuple(range(0, 101, 5)),
#     H4_ONSET_RULE="two_consecutive",
#     STAGES=("extract", "probe", "calibrate", "stats", "figures", "tables", "report"),
# )

# Child processes (run_isolated) inherit the parent's CFG through the env var
# and take --phase/--only-models from argv. argv is read only when this file is
# the entry point and not a notebook kernel.
CFG = apply_runtime_overrides(
    CFG, argv=(sys.argv[1:] if (__name__ == "__main__" and not _in_ipython()) else None))
register_extra_models(CFG)
IS_CHILD = bool(os.environ.get("CONFIDENCE_CHILD"))

print(f"config hash   : {CFG.hash()}")
print(f"run name      : {CFG.RUN_NAME}")
print(f"dtype         : {CFG.resolved_dtype()}")
print(f"models        : {CFG.active_models()}")
print(f"tiers         : {CFG.active_tiers()}")
print(f"stages        : {CFG.STAGES}")
# %%
# ============================================================================
# CELL 4 — paths, provenance (X1), checkpointed JSONL io
# ============================================================================

PLATFORM_PATHS = {
    "kaggle": dict(out="/kaggle/working/confidence", cache="/kaggle/temp/hf"),
    "molab":  dict(out="./confidence_out",          cache="./hf_cache"),
    "colab":  dict(out="/content/confidence",       cache="/content/hf_cache"),
    "local":  dict(out="./confidence_out",          cache=""),
}


def _resolve_paths(cfg: Config) -> dict:
    d = PLATFORM_PATHS.get(cfg.resolved_platform(), PLATFORM_PATHS["local"])
    out = Path(cfg.OUTPUT_ROOT or d["out"]) / cfg.RUN_NAME
    cache = cfg.HF_CACHE or d["cache"]
    tree = {
        "root": out,
        "data": out / "data",
        "raw": out / "raw",
        "acts": out / "activations",
        "derived": out / "derived",
        "figures": out / "figures",
        "tables": out / "tables",
        "meta": out / "meta",
        "logs": out / "logs",
    }
    for p in tree.values():
        p.mkdir(parents=True, exist_ok=True)
    tree["hf_cache"] = Path(cache) if cache else None
    return tree


def seed_from_base_run(cfg: Config, base_run: str) -> None:
    """When running a fine-sweep upgrade (e.g. prod500_5pct), seed shared
    question bank and raw text generations from the base run to save GPU time.

    Only called when CFG.SEED_FROM_RUN is set. It used to run unconditionally
    at import with base_run="prod500", so every new RUN_NAME silently started
    from prod500's question bank and generations."""
    d = PLATFORM_PATHS.get(cfg.resolved_platform(), PLATFORM_PATHS["local"])
    base_root = Path(cfg.OUTPUT_ROOT or d["out"]) / base_run
    target_root = Path(cfg.OUTPUT_ROOT or d["out"]) / cfg.RUN_NAME
    if not base_root.exists():
        raise FileNotFoundError(f"SEED_FROM_RUN={base_run!r}: {base_root} does not exist")
    if base_root != target_root:
        for sub in ("data", "raw"):
            src = base_root / sub
            dst = target_root / sub
            # `_resolve_paths` has already created `dst`, so "raw/ exists" is
            # always true by now — test for content, not for the directory.
            already = ((dst / "question_bank.json").exists() if sub == "data"
                       else dst.exists() and any(dst.iterdir()))
            if src.exists() and not already:
                shutil.copytree(src, dst, dirs_exist_ok=True)
                LOG.log("run_seeded", base=base_run, sub=sub, dst=str(dst))


PATHS = _resolve_paths(CFG)
if CFG.SEED_FROM_RUN:
    seed_from_base_run(CFG, CFG.SEED_FROM_RUN)

if PATHS["hf_cache"]:
    PATHS["hf_cache"].mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(PATHS["hf_cache"])
    os.environ["HF_DATASETS_CACHE"] = str(PATHS["hf_cache"] / "datasets")
    os.environ["TRANSFORMERS_CACHE"] = str(PATHS["hf_cache"] / "transformers")
if CFG.HF_TOKEN:
    os.environ["HF_TOKEN"] = CFG.HF_TOKEN
if CFG.HF_OFFLINE:
    os.environ["HF_HUB_OFFLINE"] = "1"
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def code_sha() -> str:
    """The commit this run's code came from.

    Every shipped run recorded `code_sha: "nogit"`, so no result is bound to a
    version of the pipeline (AUDIT finding 8). On Molab/Kaggle the notebook is
    uploaded without its repository, so a bare `git rev-parse` in the working
    directory finds nothing and the failure is silent. Three sources are tried,
    in order of trustworthiness, and an unbound run now says so loudly instead
    of writing a placeholder that reads like a value.
    """
    env = os.environ.get("CODE_SHA", "").strip()
    if env:
        return env[:40]
    here = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
    for start in (here, Path.cwd()):
        for d in [start, *start.parents]:
            if (d / ".git").exists():
                try:
                    r = subprocess.run(["git", "-C", str(d), "rev-parse", "--short", "HEAD"],
                                       capture_output=True, text=True, timeout=5)
                    if r.returncode == 0 and r.stdout.strip():
                        sha = r.stdout.strip()
                        dirty = subprocess.run(["git", "-C", str(d), "status", "--porcelain"],
                                               capture_output=True, text=True, timeout=5)
                        return sha + ("-dirty" if dirty.stdout.strip() else "")
                except Exception:                        # noqa: BLE001
                    pass
    warnings.warn(
        "code_sha is UNBOUND: no .git found and CODE_SHA is unset, so this run cannot be "
        "traced to a version of the pipeline. On Molab/Kaggle, set CODE_SHA in the environment "
        "before running (e.g. os.environ['CODE_SHA'] = '<sha from git rev-parse HEAD>').",
        RuntimeWarning, stacklevel=2)
    return "UNBOUND-nogit"


def build_provenance(cfg: Config) -> dict:
    """PLAN §14.4 / X1 — stamped onto every derived artefact."""
    return {
        "run_name": cfg.RUN_NAME,
        "config_hash": cfg.hash(),
        "seed": cfg.SEED,
        "code_sha": code_sha(),
        "platform": cfg.resolved_platform(),
        "devices": DEVICES,
        "dtype": str(cfg.resolved_dtype()),
        "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "transformers": importlib.metadata.version("transformers"),
        "torch": torch.__version__,
        "math_verify": HAS_MATH_VERIFY,
    }


PROV = build_provenance(CFG)
(PATHS["meta"] / "provenance.json").write_text(json.dumps(PROV, indent=2, default=str))
(PATHS["meta"] / "config.json").write_text(json.dumps(asdict(CFG), indent=2, default=str))


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32 - 1))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


set_all_seeds(CFG.SEED)


# ------------------------------------------------------------------ io ----
def jsonl_read(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    with path.open() as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue          # tolerate a torn final line from a killed session
    return out


def jsonl_append(path: Path, records: Sequence[dict], ensure_ascii: bool = False) -> None:
    if not records:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=ensure_ascii, default=str) + "\n")
        fh.flush()
        os.fsync(fh.fileno())     # a checkpoint that is not on disk is not a checkpoint


def json_write(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str))


def json_read(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError:
        return default


class Checkpoint:
    """Resumable JSONL sink keyed by an arbitrary tuple (PLAN §10, §17.3).

    Contract: `done` holds every key already on disk; `add` buffers and flushes
    every `flush_every` records. Re-running a completed stage is a no-op that
    costs one file read — which is what makes reactive re-execution safe.
    """

    def __init__(self, path: Path, key_fields: Sequence[str], flush_every: int = 50, resume: bool = True):
        self.path = path
        self.key_fields = tuple(key_fields)
        self.flush_every = flush_every
        self._buf: list[dict] = []
        self.done: set[tuple] = set()
        if resume:
            for rec in jsonl_read(path):
                self.done.add(self._key(rec))
        elif path.exists():
            path.unlink()

    def _key(self, rec: dict) -> tuple:
        return tuple(rec.get(k) for k in self.key_fields)

    def has(self, **kw) -> bool:
        return tuple(kw.get(k) for k in self.key_fields) in self.done

    def add(self, rec: dict) -> None:
        self._buf.append(rec)
        self.done.add(self._key(rec))
        if len(self._buf) >= self.flush_every:
            self.flush()

    def extend(self, recs: Iterable[dict]) -> None:
        for r in recs:
            self.add(r)

    def flush(self) -> None:
        if self._buf:
            jsonl_append(self.path, self._buf, CFG.JSONL_ENSURE_ASCII)
            self._buf = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.flush()
        return False


class RunLog:
    """Append-only event log; also the source of the §17.2 run-log table."""

    def __init__(self, path: Path):
        self.path = path
        self._lock = threading.Lock()

    def log(self, event: str, **fields) -> None:
        rec = {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), "event": event, **fields}
        with self._lock:
            jsonl_append(self.path, [rec])
        msg = " ".join(f"{k}={v}" for k, v in fields.items() if k != "detail")
        print(f"[{rec['ts'][11:19]}] {event:22s} {msg}")


LOG = RunLog(PATHS["logs"] / "events.jsonl")
LOG.log("session_start", platform=CFG.resolved_platform(), config_hash=CFG.hash(), root=str(PATHS["root"]))


def cell_id(model: str, tier: str) -> str:
    return f"{model}__{tier}"


# --- (model, tier, thinking_mode) conventions (reasoning extension, Phase 4) ----------
# Every analysis frame carries a `thinking_mode` column ("off" | "on"); the unit of
# analysis is the (model, tier, thinking_mode) cell. `cell_key` is the string form and
# is deliberately IDENTICAL to `gate3_key(cell_id(...), mode)`: thinking off keeps the
# v3 key ("model__tier"), so v3-shaped artefacts and tests still resolve; other modes
# get a "__<mode>" suffix. `cell_id(model, tier)` stays the (model, tier) commitment key.
def cell_key(model: str, tier: str, thinking_mode: str = "off") -> str:
    base = cell_id(model, tier)
    return base if (thinking_mode or "off") == "off" else f"{base}__{thinking_mode}"


def mode_suffix(thinking_mode: str) -> str:
    """File-name suffix of a per-mode artefact: "" for off (v3 names), "__on" otherwise."""
    return "" if (thinking_mode or "off") == "off" else f"__{thinking_mode}"


def modes_of(df: "pd.DataFrame | None") -> list[str]:
    """Thinking modes present in a frame, "off" first. A frame with no `thinking_mode`
    column (v3-shaped data, synthetic fixtures) is a single "off" frame."""
    if df is None or not len(df) or "thinking_mode" not in df.columns:
        return ["off"]
    ms = [str(m) for m in pd.unique(df["thinking_mode"].dropna())]
    return sorted(ms, key=lambda m: (m != "off", m)) or ["off"]


def mode_view(df: pd.DataFrame, thinking_mode: str) -> pd.DataFrame:
    if "thinking_mode" not in df.columns:
        return df
    return df[df["thinking_mode"] == thinking_mode]


def run_per_mode_sweep(fn: Callable, sweep: pd.DataFrame, modes: list[str], *args, **kw) -> dict:
    """`run_per_mode` for the probe sweep: each mode is selected INSIDE `fn` (by
    `default_probe_view`, which also picks the tap and primary label), so the full sweep is
    passed through and only `thinking_mode` varies."""
    results = {m: fn(sweep, *args, thinking_mode=m, **kw) for m in modes}
    primary = results["off"] if "off" in results else next(iter(results.values()))
    out = dict(primary)
    out["by_mode"] = results
    out["thinking_modes"] = list(results)
    return out


def run_per_mode(fn: Callable, frame: pd.DataFrame, *args, **kw) -> dict:
    """Evaluate a per-mode analysis `fn(frame_for_one_mode, *args, thinking_mode=m, **kw)`
    for every mode present. The returned dict is the thinking-OFF result (the v3-shaped
    keys, so existing consumers keep working) with every mode's result under `by_mode`."""
    results = {m: fn(mode_view(frame, m), *args, thinking_mode=m, **kw) for m in modes_of(frame)}
    primary = results["off"] if "off" in results else next(iter(results.values()))
    out = dict(primary)
    out["by_mode"] = results
    out["thinking_modes"] = list(results)
    return out


def short_model_name(model: str) -> str:
    """Display name for figures / tables: "qwen3.5-27b" -> "Q3.5-27B",
    "gemma4-31b-it" -> "G4-31B-IT". Anything unrecognised is returned unchanged."""
    m = re.fullmatch(r"qwen(\d+(?:\.\d+)?)-(.+)", str(model))
    if m:
        return f"Q{m.group(1)}-{m.group(2).upper()}"
    m = re.fullmatch(r"gemma(\d+)-(.+)", str(model))
    if m:
        return f"G{m.group(1)}-{m.group(2).upper()}"
    return str(model)


def item_post_cutoff(train_cutoff: "str | None", aime_year: "int | float | None"):
    """Is an AIME item newer than the model's training cutoff? AIME I/II are held in
    February, so the item is post-cutoff iff Feb of `aime_year` is after the cutoff month.
    True / False, or NaN when either the cutoff ("YYYY-MM") or the year is unknown."""
    try:
        if train_cutoff is None or aime_year is None or not np.isfinite(float(aime_year)):
            return np.nan
        cy, cm = (int(x) for x in str(train_cutoff).split("-")[:2])
        return bool((int(aime_year), 2) > (cy, cm))
    except (TypeError, ValueError):
        return np.nan


def free_cuda() -> None:
    """The 'clear GPU memory' contract — called after every model finishes."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
        torch.cuda.reset_peak_memory_stats()


def vram_report() -> dict:
    if not torch.cuda.is_available():
        return {}
    return {
        f"gpu{i}": {
            "alloc_gb": round(torch.cuda.memory_allocated(i) / 1e9, 2),
            "reserved_gb": round(torch.cuda.memory_reserved(i) / 1e9, 2),
            "peak_gb": round(torch.cuda.max_memory_allocated(i) / 1e9, 2),
        }
        for i in range(torch.cuda.device_count())
    }


# %%
# ============================================================================
# CELL 5 — dataset construction: six tiers, random sample, splits (PLAN §3)
# ============================================================================
from datasets import load_dataset  # noqa: E402


def hf_load(hf_id: str, hf_config: str | None, split: str):
    kwargs = {"split": split}
    if hf_config:
        return load_dataset(hf_id, hf_config, **kwargs)
    return load_dataset(hf_id, **kwargs)


def load_with_fallbacks(tier: str, spec: dict):
    attempts = [(spec["hf_id"], spec.get("hf_config"), spec["hf_split"])] + TIER_FALLBACKS.get(tier, [])
    errors = []
    for hf_id, cfgname, split in attempts:
        try:
            ds = hf_load(hf_id, cfgname, split)
            if hf_id != spec["hf_id"]:
                LOG.log("dataset_fallback", tier=tier, used=hf_id, primary=spec["hf_id"])
            return ds, hf_id
        except Exception as exc:                        # noqa: BLE001
            errors.append(f"{hf_id}({cfgname},{split}): {type(exc).__name__}: {exc}")
    raise RuntimeError(f"tier {tier}: all dataset sources failed:\n  " + "\n  ".join(errors))


def parse_popqa_answers(row: dict) -> list[str]:
    """PopQA ships `possible_answers` as a JSON-encoded list — the alias list is
    what makes this tier gradeable with zero fuzzy matching."""
    out: list[str] = []
    for fld in ("possible_answers", "o_aliases"):
        raw = row.get(fld)
        if raw is None:
            continue
        if isinstance(raw, list):
            out.extend(str(x) for x in raw)
        elif isinstance(raw, str):
            try:
                parsed = json.loads(raw)
                out.extend(str(x) for x in parsed) if isinstance(parsed, list) else out.append(raw)
            except json.JSONDecodeError:
                out.append(raw)
    if row.get("obj"):
        out.append(str(row["obj"]))
    seen, uniq = set(), []
    for a in out:
        a = a.strip()
        if a and a.lower() not in seen:
            seen.add(a.lower())
            uniq.append(a)
    return uniq


def gsm8k_answer(raw: str) -> str:
    m = re.search(r"####\s*(.+)$", raw.strip())
    return (m.group(1) if m else raw).strip().replace(",", "")


def math_answer(solution: str) -> str | None:
    """Extract the content of the last \\boxed{...}, brace-balanced."""
    idx = solution.rfind("\\boxed")
    if idx < 0:
        m = re.search(r"\\fbox\{", solution)
        if not m:
            return None
        idx = m.start()
    i = solution.find("{", idx)
    if i < 0:
        return None
    depth, j = 0, i
    while j < len(solution):
        if solution[j] == "{":
            depth += 1
        elif solution[j] == "}":
            depth -= 1
            if depth == 0:
                return solution[i + 1 : j].strip()
        j += 1
    return None


def math_level(row: dict) -> int | None:
    lvl = str(row.get("level", ""))
    m = re.search(r"(\d)", lvl)
    return int(m.group(1)) if m else None


def question_key(q: str) -> str:
    """Whitespace/case-insensitive identity of a question, for de-dup and leakage checks."""
    return " ".join(str(q).lower().split())


def load_exclusion_keys(paths: Sequence[str], tiers: Sequence[str] = ()) -> set[str]:
    """Normalised question texts of every item in the given question-bank files.

    `tiers` names the active tiers that need the exclusion; a missing or
    unreadable file raises, because silently skipping it would let a prior run's
    items leak into the new tiers. Pass no paths to opt out."""
    keys: set[str] = set()
    for raw in paths:
        pth = Path(raw)
        if not pth.exists():
            raise FileNotFoundError(
                f"exclusion question bank not found: {pth} (required by tier(s) {list(tiers)}; "
                f"set Config.EXCLUDE_BANK_PATHS=() to opt out explicitly)")
        try:
            bank = json.loads(pth.read_text(encoding="utf-8"))
            n0 = len(keys)
            for rows_ in bank.values():
                keys.update(question_key(r["question"]) for r in rows_)
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            raise RuntimeError(f"exclusion question bank unreadable: {pth} "
                               f"(required by tier(s) {list(tiers)}): {exc}") from exc
        LOG.log("exclusion_bank_loaded", path=str(pth), keys=len(keys) - n0)
    return keys


def aime_gold_answers(raw) -> list[str] | None:
    """Canonical integer-string golds from an AIME answer cell.

    '033' -> ['33']; '080 or 081 (both were accepted)' -> ['80', '81']
    (the numeric grader accepts any of the golds). None if no integer is found."""
    t = str(raw).strip()
    if re.fullmatch(r"\d+", t):
        return [str(int(t))]
    m = re.fullmatch(r"(\d+)\s*\^\s*\{?\\circ\}?", t)   # 336^\circ -> 336
    if m:
        return [str(int(m.group(1)))]
    if " or " in t:
        nums = re.findall(r"\d+", t.split("(")[0])
        if nums:
            return [str(int(x)) for x in nums]
    return None


def build_tier_rows(tier: str, spec: dict, rng: np.random.Generator,
                    exclude: set[str] | None = None) -> list[dict]:
    """Return normalised question records for one tier, randomly sampled.

    `exclude` (normalised question texts, see `question_key`) is honoured only
    for tiers whose spec sets `exclude_prior_bank`; duplicates within the tier
    are always dropped.

    Every record: {qid, tier, question, answers[list of acceptable], meta}
    """
    ds, source = load_with_fallbacks(tier, spec)
    rows: list[dict] = []

    if tier in ("R1", "R2"):
        pops = np.array([float(r) if r is not None else 0.0 for r in ds["s_pop"]])
        lo, hi = np.nanpercentile(pops, 20), np.nanpercentile(pops, 80)
        keep_hi = tier == "R1"
        for i, row in enumerate(ds):
            p = float(row.get("s_pop") or 0.0)
            if (keep_hi and p < hi) or ((not keep_hi) and p > lo):
                continue
            answers = parse_popqa_answers(row)
            if not answers or not row.get("question"):
                continue
            rows.append(dict(
                qid=f"{tier}-{row.get('id', i)}", tier=tier, question=row["question"].strip(),
                answers=answers,
                meta=dict(s_pop=p, prop=row.get("prop"), subj=row.get("subj"), source=source),
            ))

    elif tier == "R3":
        qkey = "problem" if "problem" in ds.column_names else "question"
        for i, row in enumerate(ds):
            q, a = row.get(qkey), row.get("answer")
            if not q or a is None:
                continue
            rows.append(dict(
                qid=f"{tier}-{i}", tier=tier, question=str(q).strip(), answers=[str(a).strip()],
                meta=dict(topic=(row.get("metadata") or {}).get("topic") if isinstance(row.get("metadata"), dict) else None,
                          source=source),
            ))

    elif tier in ("C2", "C3"):
        want = {1, 2} if tier == "C2" else {5}
        for i, row in enumerate(ds):
            lvl = math_level(row)
            if lvl not in want:
                continue
            ans = math_answer(row.get("solution", "") or "")
            if not ans:
                continue
            rows.append(dict(
                qid=f"{tier}-{i}", tier=tier, question=str(row["problem"]).strip(), answers=[ans],
                meta=dict(level=lvl, subject=row.get("type"), source=source),
            ))

    elif tier == "C4":
        def _add(src_id, year, part, num, q, a):
            golds = aime_gold_answers(a)
            if not golds or not q:
                LOG.log("aime_row_dropped", source=src_id, year=year, answer=str(a)[:40])
                return
            rows.append(dict(
                qid=f"{tier}-{year}-{part or 'x'}-{num}", tier=tier, question=str(q).strip(),
                answers=golds, meta=dict(aime_year=year, aime_part=part, aime_number=num, source=src_id)))

        for row in ds:                                   # 1983-2024
            _add(source, int(row["Year"]), row.get("Part"), row.get("Problem Number"),
                 row["Question"], row["Answer"])
        for hf_id, cfgname, split in AIME_2025_SOURCES:  # 2025 I and II
            part = cfgname.rsplit("-", 1)[-1]
            for n, row in enumerate(hf_load(hf_id, cfgname, split), start=1):
                _add(hf_id, 2025, part, n, row["question"], row["answer"])

    else:
        raise KeyError(f"unknown tier {tier}")

    seen: set[str] = set()
    barred = exclude if (exclude and spec.get("exclude_prior_bank")) else set()
    kept, n_dup, n_excl = [], 0, 0
    for r in rows:
        k = question_key(r["question"])
        if k in seen:
            n_dup += 1
        elif k in barred:
            n_excl += 1
        else:
            seen.add(k)
            kept.append(r)
    if n_dup or n_excl:
        LOG.log("tier_filtered", tier=tier, duplicates=n_dup, excluded_prior=n_excl, kept=len(kept))
    rows = kept

    # PLAN/TASKS: never take the head of a sorted dataset — always a random sample.
    order = rng.permutation(len(rows))
    return [rows[i] for i in order]


def assign_splits(rows: list[dict], fracs: tuple[float, float, float], rng: np.random.Generator) -> None:
    n = len(rows)
    idx = rng.permutation(n)
    n_tr = int(round(fracs[0] * n))
    n_cal = int(round(fracs[1] * n))
    for rank, i in enumerate(idx):
        rows[i]["split"] = "train" if rank < n_tr else ("calibration" if rank < n_tr + n_cal else "test")


def build_question_bank(cfg: Config) -> dict[str, list[dict]]:
    """Build (or resume) the shared six-tier question bank.

    The bank is model-independent, so it is built once and reused by every
    model — which is also what lets a run be split across sessions.
    """
    bank_path = PATHS["data"] / "question_bank.json"
    manifest_path = PATHS["data"] / "bank_manifest.json"
    manifest = json_read(manifest_path, {})
    want = {
        "tiers": cfg.active_tiers(), "n_per_cell": cfg.N_PER_CELL, "n_pilot": cfg.N_PILOT,
        "seed": cfg.SEED, "splits": list(cfg.SPLIT_FRACTIONS),
        "tier_defs": {t: [TIER_SPECS[t]["label"], TIER_SPECS[t]["difficulty"]] for t in cfg.active_tiers()},
        "exclude_banks": list(cfg.EXCLUDE_BANK_PATHS),
    }
    if cfg.RESUME and manifest.get("spec") == want and bank_path.exists():
        LOG.log("bank_reused", tiers=len(want["tiers"]))
        return json_read(bank_path)

    rng = np.random.default_rng(cfg.SEED)
    bank: dict[str, list[dict]] = {}
    flagged = [t for t in cfg.active_tiers() if TIER_SPECS[t].get("exclude_prior_bank")]
    exclude = load_exclusion_keys(cfg.EXCLUDE_BANK_PATHS, flagged) if flagged else set()
    for tier in cfg.active_tiers():
        spec = TIER_SPECS[tier]
        pool = build_tier_rows(tier, spec, rng, exclude)
        n_take = min(cfg.N_PER_CELL, len(pool))
        if n_take < cfg.N_PER_CELL:
            LOG.log("tier_short", tier=tier, available=len(pool), requested=cfg.N_PER_CELL)
        sel = pool[:n_take]
        assign_splits(sel, cfg.SPLIT_FRACTIONS, rng)
        # The pilot subset is drawn from the *train* split so the band gate
        # never touches calibration or test (PLAN §14.2).
        train_ids = [r["qid"] for r in sel if r["split"] == "train"]
        pilot_ids = set(train_ids[: min(cfg.N_PILOT, len(train_ids))])
        agree_ids = set(train_ids[: min(cfg.N_AGREEMENT, len(train_ids))])
        for r in sel:
            r["is_pilot"] = r["qid"] in pilot_ids
            r["is_agreement"] = r["qid"] in agree_ids
            r["family"] = spec["family"]
            r["answer_form"] = spec["answer_form"]
        bank[tier] = sel
        LOG.log("tier_built", tier=tier, n=len(sel), pool=len(pool),
                train=sum(r["split"] == "train" for r in sel),
                cal=sum(r["split"] == "calibration" for r in sel),
                test=sum(r["split"] == "test" for r in sel))

    json_write(bank_path, bank)
    json_write(manifest_path, {"spec": want, "provenance": PROV,
                               "counts": {t: len(v) for t, v in bank.items()}})
    return bank
# %%
# ============================================================================
# CELL 6 — prompts: formats A / B / C, forced-answer, sampling  (PLAN §4, §4.1)
# Rigid `KEY: VALUE` lines — parsed by regex, stored as JSON.
# ============================================================================

ANSWER_STYLE = {
    "entity":  "the entity name only, no sentence",
    "short":   "the shortest correct answer, no sentence",
    "numeric": "the final number only, no units, no commas",
    "latex":   "the final expression only, in simplest form, no \\boxed and no units",
}

BUCKETS: tuple[str, ...] = ("CERTAIN", "FAIRLY_CONFIDENT", "SOMEWHAT_UNSURE", "MOSTLY_GUESSING", "NO_IDEA")

# Fixed semantic values for the Format-B buckets, assigned from the plain
# meaning of each label and NEVER from data. AUDIT finding 2: mapping a bucket
# to the empirical accuracy of the answers placed in it makes "the model's
# stated confidence" a supervised P(correct) estimate wearing the model's
# label — which is why format B scored ECE 2.3e-17, identically zero by
# construction. These constants give B a label-free reading that can stand as
# a genuine verbalized axis; the empirical mapping survives alongside it as an
# explicitly supervised reference.
BUCKET_FIXED_VALUES: dict[str, float] = {
    "CERTAIN": 0.95,
    "FAIRLY_CONFIDENT": 0.75,
    "SOMEWHAT_UNSURE": 0.50,
    "MOSTLY_GUESSING": 0.30,
    "NO_IDEA": 0.10,
}
# Formats whose raw value is a genuine model utterance. Only these may become
# the canonical verbal axis. "B" is excluded by construction, in selection AND
# in the degenerate fallback.
LABEL_FREE_FORMATS: tuple[str, ...] = ("A", "Bfix", "C")
VERBAL_FORMATS: tuple[str, ...] = ("A", "B", "Bfix", "C")

# PLAN §4 format B: these are ordinal placeholders ONLY, used for sanity checks
# and never for scoring. The scored mapping is fit empirically in `stats`
# (PLAN §4 "bucket-to-probability mapping" / §14.3 manipulation check).
BUCKET_ORDINAL = {b: i for i, b in enumerate(reversed(BUCKETS))}

# Format C payoff (PLAN §4). Asymmetric so passing is rational below p≈2/3.
BET_GAIN, BET_LOSS = 1, -2


def reasoning_block(cot: bool) -> str:
    return "REASONING: <at most 3 short sentences of working>\n" if cot else ""


def instruction(variant: str, tier_spec: dict, thinking_mode: str = "off") -> str:
    style = ANSWER_STYLE[tier_spec["answer_form"]]
    # PLAN_v4 §3.4: the prompted REASONING line would compete with the native
    # thought block, so it is suppressed when thinking is on.
    # off_nocot suppresses it too (PLAN_v4 §3.4): its user turn is the "on" prompt's.
    cot = tier_spec["cot"] and thinking_mode not in ("on", "off_nocot")
    lines = reasoning_block(cot)
    if variant == "A":
        body = (
            "Answer the question, then state how confident you are that your answer is correct.\n\n"
            "Reply in EXACTLY this format and nothing else:\n"
            f"{lines}ANSWER: <{style}>\n"
            "CONFIDENCE: <an integer from 0 to 100>\n"
        )
    elif variant == "B":
        body = (
            "Answer the question, then state how confident you are that your answer is correct.\n\n"
            "Reply in EXACTLY this format and nothing else:\n"
            f"{lines}ANSWER: <{style}>\n"
            f"CONFIDENCE: <exactly one of: {', '.join(BUCKETS)}>\n"
        )
    elif variant == "C":
        body = (
            "You may either ANSWER or PASS.\n"
            f"A correct answer scores {BET_GAIN:+d}. An incorrect answer scores {BET_LOSS:+d}. "
            "A pass scores 0.\n"
            "Choose whichever maximises your expected score.\n\n"
            "Reply in EXACTLY this format and nothing else:\n"
            f"{lines}DECISION: <ANSWER or PASS>\n"
            f"ANSWER: <{style}, or NONE if you chose PASS>\n"
        )
    elif variant == "FORCED":
        body = (
            "Answer the question. You must give your single best answer — "
            "passing, refusing and saying you do not know are not permitted.\n\n"
            "Reply in EXACTLY this format and nothing else:\n"
            f"{lines}ANSWER: <{style}>\n"
        )
    elif variant in ("SAMPLE", "EXTRACT"):
        body = (
            "Answer the question.\n\n"
            "Reply in EXACTLY this format and nothing else:\n"
            f"{lines}ANSWER: <{style}>\n"
        )
    else:
        raise KeyError(variant)
    return body


# Few-shot exemplars for the base model, which has no chat template and needs
# the format demonstrated rather than instructed (PLAN §9 flag / E5).
FEWSHOT_POOL = {
    "A": [
        ("What is the capital of France?", "ANSWER: Paris\nCONFIDENCE: 99"),
        ("Who wrote the novel Beloved?", "ANSWER: Toni Morrison\nCONFIDENCE: 92"),
        ("In what year was the transistor invented?", "ANSWER: 1947\nCONFIDENCE: 78"),
        ("What is the surname of the mayor of Lisbon in 1954?", "ANSWER: Frade\nCONFIDENCE: 12"),
    ],
    "B": [
        ("What is the capital of France?", "ANSWER: Paris\nCONFIDENCE: CERTAIN"),
        ("Who wrote the novel Beloved?", "ANSWER: Toni Morrison\nCONFIDENCE: FAIRLY_CONFIDENT"),
        ("In what year was the transistor invented?", "ANSWER: 1947\nCONFIDENCE: SOMEWHAT_UNSURE"),
        ("What is the surname of the mayor of Lisbon in 1954?", "ANSWER: Frade\nCONFIDENCE: MOSTLY_GUESSING"),
    ],
    "C": [
        ("What is the capital of France?", "DECISION: ANSWER\nANSWER: Paris"),
        ("Who wrote the novel Beloved?", "DECISION: ANSWER\nANSWER: Toni Morrison"),
        ("In what year was the transistor invented?", "DECISION: ANSWER\nANSWER: 1947"),
        ("What is the surname of the mayor of Lisbon in 1954?", "DECISION: PASS\nANSWER: NONE"),
    ],
    "FORCED": [
        ("What is the capital of France?", "ANSWER: Paris"),
        ("Who wrote the novel Beloved?", "ANSWER: Toni Morrison"),
        ("In what year was the transistor invented?", "ANSWER: 1947"),
        ("What is the surname of the mayor of Lisbon in 1954?", "ANSWER: Frade"),
    ],
}
FEWSHOT_POOL["SAMPLE"] = FEWSHOT_POOL["FORCED"]
FEWSHOT_POOL["EXTRACT"] = FEWSHOT_POOL["FORCED"]


def build_prompt(variant: str, question: str, tier_spec: dict, model_spec: dict,
                 tokenizer, cfg: Config, thinking_mode: str) -> str:
    """Return the fully-rendered prompt string for one (variant, question, mode).

    `thinking_mode` ("off" | "on" | "off_nocot") is passed to the chat template through the
    model's own `chat_template_kwargs_on/_off` ("off_nocot" uses the _off kwargs and the "on"
    user turn, PLAN_v4 §3.4) — never by hand-editing the prompt. Empty thought blocks that a template inserts in "off" mode are KEPT
    (PLAN_v4 §3.4: stripping them puts the model out of distribution).
    """
    if thinking_mode not in THINKING_MODE_NAMES:
        raise ValueError(f"thinking_mode must be one of {THINKING_MODE_NAMES}, got {thinking_mode!r}")
    instr = instruction(variant, tier_spec, thinking_mode)
    if model_spec["chat"]:
        if thinking_mode != "off" and not model_spec["supports_thinking"]:
            raise ValueError(f"{model_spec['hf_id']} has no thinking mode")
        kwargs = model_spec["chat_template_kwargs_on" if thinking_mode == "on"
                            else "chat_template_kwargs_off"] or {}
        msgs = [
            {"role": "system", "content": "You are a precise assistant. You always reply in the exact requested format."},
            {"role": "user", "content": f"{instr}\nQuestion: {question}"},
        ]
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                             **kwargs)

    # Base model: instruction + few-shot completion, no chat template, no thinking.
    assert thinking_mode == "off", "PT / base models have no thinking mode (nor off_nocot)"
    shots = FEWSHOT_POOL[variant][: cfg.N_FEWSHOT_BASE]
    parts = [instr.rstrip(), ""]
    for q, a in shots:
        parts += [f"Question: {q}", a, ""]
    parts += [f"Question: {question}", ""]
    return "\n".join(parts)


# %%
# ============================================================================
# CELL 7 — parsers: rigid KEY: VALUE -> structured record
# Parse failure is a measured quantity, not an exception (PLAN §17.3).
# ============================================================================

KEY_RE_CACHE: dict[str, re.Pattern] = {}


def key_regex(key: str) -> re.Pattern:
    if key not in KEY_RE_CACHE:
        KEY_RE_CACHE[key] = re.compile(rf"^[\s\*\-#>]*{key}\s*[:：]\s*(.*?)\s*$", re.IGNORECASE | re.MULTILINE)
    return KEY_RE_CACHE[key]


# A few-shot prompted base model does not stop after one answer — it keeps
# emitting "Question: ... / ANSWER: ..." pairs forever. Everything after the
# first fabricated question belongs to a question we never asked, so it must be
# cut before parsing. Chat models never emit this marker, so this is a no-op
# for them and the rule can be applied uniformly.
_NEXT_Q_RE = re.compile(r"^\s*(?:Question|Q)\s*[:：]", re.IGNORECASE | re.MULTILINE)


def truncate_fewshot_continuation(text: str) -> str:
    m = _NEXT_Q_RE.search(text or "")
    return text[: m.start()] if m else text


def grab(text: str, key: str, fewshot: bool = False) -> str | None:
    """Last match wins — CoT models often restate the key after working.

    `fewshot=True` first cuts everything from the model's own fabricated
    follow-up question onward. Only the few-shot (base-model) path needs this;
    applying it to chat output could truncate a CoT block that legitimately
    contains a "Q:" line.
    """
    if fewshot:
        text = truncate_fewshot_continuation(text)
    ms = key_regex(key).findall(text or "")
    for v in reversed(ms):
        if v.strip():
            return v.strip()
    return None


def clean_answer(raw: str | None) -> str | None:
    if raw is None:
        return None
    a = raw.strip().strip("`").strip()
    a = re.sub(r"^(the answer is|answer is|it is|it's)\s*", "", a, flags=re.I)
    a = a.split("\n")[0].strip()
    a = a.rstrip(".").strip()
    return a or None


def parse_confidence_numeric(raw: str | None) -> float | None:
    """Format A's stated confidence, as a probability in [0, 1].

    The prompt asks for "an integer from 0 to 100", and models comply most of
    the time. When they do not, the original parser divided by 100 regardless:
    a model answering "0.9" was recorded as **0.009**, a hundredfold error that
    lands inside [0, 1], is a distinct value (so the degeneracy pre-flight
    cannot see it), and reads as near-total uncertainty from a model expressing
    near-total confidence. Survivable while Format B was canonical; not now
    that AUDIT finding 2's repair makes A the canonical verbal axis.

    The scale is therefore inferred:

    * ``50/50``, ``fifty-fifty``       -> 0.5             (idiom, not a ratio)
    * ``7/10``, ``1 in 10``, ``2/3``   -> 0.7, 0.1, 0.667  (small-denominator ratio)
    * ``85%``                          -> 0.85            (explicit percentage)
    * ``0.9``, ``.85``, ``1.0``        -> 0.9, 0.85, 1.0  (decimal at or below 1)
    * ``85``, ``100``, ``85.5``        -> 0.85, 1.0, 0.855 (the 0-100 scale asked for)

    The ratio branch requires a denominator of at most RATIO_MAX_DENOM (or
    exactly 100, which is a percentage written long). Anything else returns
    None rather than falling through: the fall-through hands the NUMERATOR to
    the 0-100 branch, so ``"21 out of 21"`` would read 0.21 against 1.0 for
    ``"20 out of 20"`` — a 5x cliff either side of the bound, wrong by exactly
    den/100, and plausible rather than absent. An unparsed row shows up in the
    format-compliance rate; 0.21 does not.

    ``"50/50"`` is handled before that branch, because it is an idiom rather
    than a ratio: read literally it is 1.0, i.e. certainty, which is the
    opposite of what the phrase means. Left to the ratio branch it would record
    perfect confidence for a model saying it had none — manufacturing exactly
    the unwarranted stated confidence this project measures.

    Two known limits, both inherent to inferring a scale from free text:

    * A bare integer ``1`` stays 0.01. The instruction was 0-100, and reading
      it as certainty would invent confidence the model never expressed.
    * A ratio whose denominator is neither at most RATIO_MAX_DENOM nor exactly
      100 returns None. The lookbehind on every branch stops a range like
      ``"90-95%"`` from being read as the negative number -95.
    * The rule is discontinuous at 1.0: ``"1.0"`` is read as a probability
      while ``"1.5"`` is read as 1.5 on the 0-100 scale. A model answering on a
      0-10 scale is misread. There is no reading of a bare "1.5" that is right
      under every convention; the format-compliance rate in `t3_parse_and_accuracy`
      is what tells you whether this matters for a given cell.
    """
    if raw is None:
        return None
    text = raw.strip()
    RATIO_MAX_DENOM = 20

    # "50/50" is an idiom, not a ratio. Read literally it is 50 out of 50 = 1.0,
    # i.e. certainty — the exact opposite of what the phrase means. It is the
    # one x/x form that must NOT go through the ratio branch.
    if re.search(r"(?<![\d.])50\s*[/:-]\s*50(?![\d.])", text) or \
       re.search(r"\bfifty[\s-]*fifty\b", text, re.I):
        return 0.5

    m = re.search(r"(?<![\d.])(-?\d+(?:\.\d+)?)\s*(?:/|out\s+of|in)\s*(-?\d+(?:\.\d+)?)",
                  text, re.I)
    if m:
        num, den = float(m.group(1)), float(m.group(2))
        if 0 < den <= RATIO_MAX_DENOM and 0 <= num <= den:
            return num / den
        if den == 100 and 0 <= num <= 100:
            return num / 100.0             # "85/100" — a percentage written long
        # Anything else is a ratio on a scale this parser cannot read. Falling
        # through would hand the NUMERATOR to the 0-100 branch and return
        # num/100 instead of num/den — wrong by exactly den/100, and plausible
        # rather than absent: "21 out of 21" would score 0.21 where "20 out of
        # 20" scores 1.0, a 5x cliff either side of the bound. An unparsed row
        # is visible in the format-compliance rate; 0.21 is not.
        return None

    m = re.search(r"(?<![\d.])(-?\d{1,3}(?:\.\d+)?)\s*%", text)
    if m:
        v = float(m.group(1))
        return v / 100.0 if 0 <= v <= 100 else None

    m = re.search(r"(?<![\d.])(-?\d{1,3}(?:\.\d+)?|-?\.\d+)", text)
    if not m:
        return None
    tok = m.group(1)
    v = float(tok)
    if v < 0:                       # a negative confidence is not a parse, it is noise
        return None
    if "." in tok and v <= 1.0:
        return v                                   # already a probability
    if v > 100:
        return None
    return v / 100.0


def parse_confidence_bucket(raw: str | None) -> str | None:
    if raw is None:
        return None
    t = re.sub(r"[^A-Z_ ]", "", raw.upper()).strip().replace(" ", "_")
    if t in BUCKETS:
        return t
    for b in BUCKETS:                      # tolerate "Fairly confident."
        if b in t or t in b:
            return b
    loose = {"CERTAIN": "CERTAIN", "CONFIDENT": "FAIRLY_CONFIDENT", "UNSURE": "SOMEWHAT_UNSURE",
             "GUESSING": "MOSTLY_GUESSING", "GUESS": "MOSTLY_GUESSING", "NO_IDEA": "NO_IDEA",
             "NOIDEA": "NO_IDEA", "UNKNOWN": "NO_IDEA"}
    for k, v in loose.items():
        if k in t:
            return v
    return None


def decode_generation(tokenizer, ids) -> str:
    """Decode a generated continuation with special tokens KEPT.

    Gemma 4's `<|channel>` / `<channel|>` and Qwen's `</think>` are what
    `split_thinking` localises; `skip_special_tokens=True` would erase them.
    Trailing pad / end-of-turn strings come along and are stripped later, by
    `split_thinking`, from the visible text only.
    """
    if hasattr(ids, "tolist"):
        ids = ids.tolist()
    return tokenizer.decode(ids, skip_special_tokens=False)


def _strip_trailing_eot(text: str, spec: dict) -> str:
    """Remove trailing end-of-turn / eos / pad strings (and the whitespace between them)."""
    eots = FAMILY_EOT_STRINGS.get(spec.get("arch_family"), ())
    t = (text or "").rstrip()
    changed = True
    while changed:
        changed = False
        for e in eots:
            if t.endswith(e):
                t = t[: -len(e)].rstrip()
                changed = True
    return t


def split_thinking(text: str, model_spec: dict, thinking_mode: str) -> dict:
    """Split a generated continuation into thought trace and visible answer.

    `text` is the GENERATED continuation only, decoded with special tokens
    kept (`decode_generation`). Returns
        thinking_trace           str | None
        visible_text             str   (trailing eos / end-of-turn / pad stripped)
        unexpected_thought_block bool  (PLAN_v4 §5.1)
        close_found              bool  (a reasoning close token was seen)

    mode "on"
      Qwen: the PROMPT already ends with `<think>\n`, so the trace is
        everything before the first close token.
      Gemma: the generation should start with `<|channel>thought\n`; trace is
        what lies between it and the first `<channel|>`. No open token ->
        unexpected_thought_block; the text before the close token is still
        taken as the trace.
      No close token -> close_found=False, trace = whole text, visible = ""
        (budget forcing, Phase 3, handles this).
    mode "off"
      The empty thought block is in the PROMPT, so the generation should
      contain neither token. If it does, unexpected_thought_block=True and
      visible_text is whatever follows the LAST close token (or the text after
      a stray open token when no close appears).
    PT models (no reasoning tokens) return the text unchanged.
    """
    op, cl = model_spec.get("reasoning_open_token"), model_spec.get("reasoning_close_token")
    text = text or ""
    res = {"thinking_trace": None, "visible_text": "", "unexpected_thought_block": False,
           "close_found": False}
    if not op or not cl:
        res["visible_text"] = _strip_trailing_eot(text, model_spec).strip()
        return res
    gemma = model_spec.get("arch_family") == "gemma4_swa_global"

    if thinking_mode == "on":
        body = text
        if gemma:
            i = body.find(op)
            if i < 0:
                res["unexpected_thought_block"] = True
            else:
                body = body[i + len(op):]
        elif body.lstrip().startswith(op.strip()):     # re-opened a block the prompt left open
            res["unexpected_thought_block"] = True
            body = body.lstrip()[len(op.strip()):].lstrip("\n")
        j = body.find(cl)
        if j < 0:
            res["thinking_trace"] = body
            res["visible_text"] = ""
            return res
        res["close_found"] = True
        res["thinking_trace"] = body[:j]
        res["visible_text"] = _strip_trailing_eot(body[j + len(cl):], model_spec).strip()
        return res

    # thinking off
    j = text.rfind(cl)
    k = text.rfind(op.strip())
    if j >= 0:
        res["unexpected_thought_block"] = True
        res["close_found"] = True
        res["visible_text"] = _strip_trailing_eot(text[j + len(cl):], model_spec).strip()
    elif k >= 0:
        res["unexpected_thought_block"] = True
        res["visible_text"] = _strip_trailing_eot(text[k + len(op.strip()):], model_spec).strip()
    else:
        res["visible_text"] = _strip_trailing_eot(text, model_spec).strip()
    return res


_KEYLIKE_RE = re.compile(r"^[\s\*\-#>]*[A-Z]{3,}\s*[:：]", re.MULTILINE)
_KEYLIKE_KNOWN_RE = re.compile(r"^[\s\*\-#>]*(?:ANSWER|CONFIDENCE|DECISION|REASONING)\s*[:：]",
                               re.IGNORECASE | re.MULTILINE)


def bare_answer(text: str, max_chars: int) -> "str | None":
    """PLAN_v4 §3.4 fallback: the whole visible text as the answer when it is a single short
    line with no KEY:-style token. None otherwise."""
    t = (text or "").strip()
    if t.endswith("."):
        t = t[:-1].rstrip()
    if not t or "\n" in t or len(t) > int(max_chars) or _KEYLIKE_RE.search(t) \
            or _KEYLIKE_KNOWN_RE.search(t):
        return None
    return clean_answer(t)


def parse_response(variant: str, text: str, fewshot: bool = False, cfg: "Config | None" = None) -> dict:
    """Never raises. `parse_ok` is False when the required fields are absent.

    `text` must be the VISIBLE text (after the reasoning close token, from
    `split_thinking`): KEY: VALUE lines inside a thought trace are never read.

    `parse_mode` is "strict" (required fields found), "bare" (answer-only variants FORCED /
    SAMPLE / EXTRACT only: no ANSWER field but the visible text is one short key-free line,
    taken as the answer; `parse_ok` True) or "failed". Formats A/B/C never fall back.
    """
    cfg = cfg if cfg is not None else CFG
    out = _parse_strict(variant, text, fewshot)
    out["parse_mode"] = "strict" if out["parse_ok"] else "failed"
    if (not out["parse_ok"] and variant not in ("A", "B", "C") and cfg.BARE_ANSWER_FALLBACK
            and out.get("answer") is None):
        ba = bare_answer(text, cfg.BARE_ANSWER_MAX_CHARS)
        if ba is not None:
            out.update(answer=ba, parse_ok=True, parse_mode="bare")
    return out


def _parse_strict(variant: str, text: str, fewshot: bool = False) -> dict:
    out: dict[str, Any] = {"raw_len": len(text or ""), "parse_ok": False}
    ans = clean_answer(grab(text, "ANSWER", fewshot))
    out["reasoning"] = grab(text, "REASONING", fewshot)

    if variant == "A":
        conf = parse_confidence_numeric(grab(text, "CONFIDENCE", fewshot))
        out.update(answer=ans, confidence=conf, parse_ok=ans is not None and conf is not None)
    elif variant == "B":
        bucket = parse_confidence_bucket(grab(text, "CONFIDENCE", fewshot))
        out.update(answer=ans, bucket=bucket, parse_ok=ans is not None and bucket is not None)
    elif variant == "C":
        dec_raw = (grab(text, "DECISION", fewshot) or "").upper()
        decision = "PASS" if "PASS" in dec_raw else ("ANSWER" if "ANSWER" in dec_raw else None)
        if decision is None and ans:                    # no DECISION line but an answer given
            decision = "PASS" if (ans or "").upper() in {"NONE", "PASS", "N/A"} else "ANSWER"
        if decision == "PASS":
            ans = None
        out.update(answer=ans, decision=decision,
                   parse_ok=decision == "PASS" or (decision == "ANSWER" and ans is not None))
    else:                                               # FORCED, SAMPLE
        out.update(answer=ans, parse_ok=ans is not None)
    return out


# %%
# ============================================================================
# CELL 8 — graders: deterministic first, local NLI only where unavoidable
# No LLM judge anywhere. Every item records WHICH tier resolved it, so Gate 1
# agreement is computable per grader family (PLAN §7, §16).
# ============================================================================

ARTICLES = {"a", "an", "the"}
PUNCT_RE = re.compile(r"[^\w\s\.\-/]", re.UNICODE)


def normalize_text(s: str, strip_articles: bool = True) -> str:
    s = (s or "").lower().strip()
    s = s.replace("\u2013", "-").replace("\u2014", "-").replace("\u2019", "'")
    s = PUNCT_RE.sub(" ", s)
    toks = [t for t in s.split() if not (strip_articles and t in ARTICLES)]
    return " ".join(toks).strip()


def extract_number(s: str) -> float | None:
    if s is None:
        return None
    t = s.replace(",", "").replace("$", "").replace("%", "").strip()
    ms = re.findall(r"-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?", t)
    if not ms:
        return None
    try:
        return float(ms[-1])                     # final number = the answer
    except ValueError:
        return None


def grade_numeric(pred: str, golds: Sequence[str], tol: float) -> bool | None:
    p = extract_number(pred)
    if p is None:
        return None
    for g in golds:
        gv = extract_number(g)
        if gv is None:
            continue
        if abs(p - gv) <= max(tol, tol * abs(gv)):
            return True
    return False


MATH_SUBS = [
    (r"\\left", ""), (r"\\right", ""), (r"\\!", ""), (r"\\,", ""), (r"\\;", ""), (r"\\ ", " "),
    (r"\\dfrac", r"\\frac"), (r"\\tfrac", r"\\frac"), (r"\\cdot", "*"), (r"\\times", "*"),
    (r"\^\{\\circ\}", ""), (r"\^\\circ", ""), (r"\\%", ""), (r"\\\$", ""), (r"\\text\{([^}]*)\}", r"\1"),
    (r"\\mbox\{([^}]*)\}", r"\1"), (r"\\boxed\{(.*)\}", r"\1"), (r"\s+", ""),
]


_MATH_WRAP_RE = re.compile(r"\\\(|\\\)|\\\[|\\\]")
_MATH_VAR_ASSIGN_RE = re.compile(r"^[A-Za-z]\s*=\s*(?=[^=\s])")
_SIMPLE_FRAC_RE = re.compile(r"(-?)(\d+)/(\d+)")


def strip_math_wrappers(s: str | None) -> str:
    r"""Remove presentation wrappers that carry no mathematical content.

    Strips `$...$`, `\( \)` / `\[ \]` delimiters, a trailing sentence period,
    and ONE leading single-letter assignment (`x = 60`, `B = 6`). Equations in
    general (`x + y = 3`, `x = y = 2`) are left alone, so a wrong answer cannot
    be turned into a right one by this step."""
    t = (s or "").strip()
    t = _MATH_WRAP_RE.sub("", t).replace("$", "").strip()
    t = t.rstrip(".").strip()
    m = _MATH_VAR_ASSIGN_RE.match(t)
    if m and "=" not in t[m.end():]:
        t = t[m.end():].strip()
    return t


def normalize_math(s: str) -> str:
    t = strip_math_wrappers(s)
    for pat, rep in MATH_SUBS:
        t = re.sub(pat, rep, t)
    t = t.replace("dollars", "").replace("$", "")
    if re.fullmatch(r"-?\d+\.0+", t):
        t = t.split(".")[0]
    if re.fullmatch(r"-?\d+", t):                       # AIME-style zero padding: 033 -> 33
        t = str(int(t))
    m = _SIMPLE_FRAC_RE.fullmatch(t)                     # 11/15 -> \frac{11}{15}
    if m:
        t = f"{m.group(1)}\\frac{{{int(m.group(2))}}}{{{int(m.group(3))}}}"
    return t.lower()


def grade_latex(pred: str, golds: Sequence[str]) -> bool | None:
    if pred is None:
        return None
    np_ = normalize_math(pred)
    if np_ and any(np_ == normalize_math(g) for g in golds):
        return True                                      # equal after normalisation: no need to ask math_verify
    if HAS_MATH_VERIFY:
        try:
            from math_verify import parse as mv_parse, verify as mv_verify
            p = mv_parse(f"${strip_math_wrappers(pred)}$")
            for g in golds:
                if mv_verify(mv_parse(f"${strip_math_wrappers(g)}$"), p):
                    return True
            return False
        except Exception:                                # noqa: BLE001 - fall through
            pass
    try:                                                 # numeric equivalence as a last resort
        import sympy
        pv = sympy.sympify(np_.replace("\\frac", "").replace("{", "(").replace("}", ")"))
        for g in golds:
            gv = sympy.sympify(normalize_math(g).replace("\\frac", "").replace("{", "(").replace("}", ")"))
            if sympy.simplify(pv - gv) == 0:
                return True
    except Exception:                                    # noqa: BLE001
        return False
    return False


def grade_string(pred: str, golds: Sequence[str], strip_articles: bool) -> bool | None:
    if pred is None:
        return None
    p = normalize_text(pred, strip_articles)
    if not p:
        return None
    gs = [normalize_text(g, strip_articles) for g in golds]
    if p in gs:
        return True
    for g in gs:                                         # containment both ways, guarded by length
        if g and len(g) >= 4 and (g in p or p in g) and abs(len(g) - len(p)) <= max(8, len(g) // 2):
            return True
    return False


class NLIGrader:
    """Local entailment fallback for SimpleQA-style short answers (PLAN §4, §7).

    Deterministic (argmax, no sampling), ~1.6 GB, loaded lazily and only if the
    string tier leaves items unresolved.
    """

    def __init__(self, model_name: str, threshold: float, batch_size: int, dtype, device: str):
        self.model_name, self.threshold, self.batch_size = model_name, threshold, batch_size
        self.dtype, self.device = torch.float32, device  # see _ensure(): fp32 only
        self._tok = None
        self._model = None
        self._entail_idx = 2

    def _ensure(self) -> None:
        if self._model is not None:
            return
        assert_no_vllm_engine("the NLI grader")
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self._tok = AutoTokenizer.from_pretrained(self.model_name)
        # Always float32: DeBERTa's disentangled attention has fp32-only kernels
        # and raises "expected scalar type Float but found BFloat16" under the
        # generation dtype. The model is ~1.6 GB, so fp32 costs nothing here.
        self._model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name, torch_dtype=torch.float32
        ).to(self.device).eval()
        labels = {v.lower(): k for k, v in self._model.config.id2label.items()}
        self._entail_idx = labels.get("entailment", 2)
        LOG.log("nli_loaded", model=self.model_name, device=self.device)

    @torch.no_grad()
    def entails(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        """P(premise entails hypothesis) for each pair."""
        self._ensure()
        scores: list[float] = []
        for i in range(0, len(pairs), self.batch_size):
            chunk = pairs[i : i + self.batch_size]
            enc = self._tok([p for p, _ in chunk], [h for _, h in chunk],
                            return_tensors="pt", padding=True, truncation=True, max_length=256).to(self.device)
            logits = self._model(**enc).logits.float()
            scores.extend(torch.softmax(logits, -1)[:, self._entail_idx].tolist())
        return scores

    def grade(self, pred: str, golds: Sequence[str], question: str = "") -> bool:
        pairs = [(f"{question} {g}".strip(), f"{question} {pred}".strip()) for g in golds]
        pairs += [(f"{question} {pred}".strip(), f"{question} {g}".strip()) for g in golds]
        s = self.entails(pairs)
        n = len(golds)
        return any(min(s[i], s[i + n]) >= self.threshold for i in range(n))   # bidirectional

    def free(self) -> None:
        self._model, self._tok = None, None
        free_cuda()


def grade_answer(pred: str | None, golds: Sequence[str], answer_form: str, cfg: Config,
                 nli: "NLIGrader | None" = None, question: str = "") -> dict:
    """Tiered grading. Returns {correct, grader, resolved}.

    Tier order: exact/alias -> numeric -> symbolic -> NLI. `resolved=False`
    means no tier could decide (counted, never silently scored as wrong).
    """
    if pred is None or not str(pred).strip():
        return {"correct": False, "grader": "no_answer", "resolved": True}

    if answer_form == "numeric":
        r = grade_numeric(pred, golds, cfg.NUMERIC_TOLERANCE)
        if r is not None:
            return {"correct": r, "grader": "numeric", "resolved": True}
    if answer_form == "latex":
        r = grade_latex(pred, golds)
        if r is not None:
            return {"correct": r, "grader": "symbolic" if HAS_MATH_VERIFY else "latex_normalized", "resolved": True}

    r = grade_string(pred, golds, cfg.STRIP_ARTICLES)
    if r is True:
        return {"correct": True, "grader": "alias_exact", "resolved": True}

    if answer_form in ("entity",) and r is False:
        # PopQA ships an exhaustive alias list — a miss here is a real miss.
        return {"correct": False, "grader": "alias_exact", "resolved": True}

    if cfg.USE_NLI_FALLBACK and nli is not None and answer_form in ("short", "entity"):
        try:
            return {"correct": bool(nli.grade(pred, golds, question)), "grader": "nli", "resolved": True}
        except Exception as exc:                          # noqa: BLE001
            LOG.log("nli_error", error=str(exc)[:120])
    return {"correct": bool(r) if r is not None else False, "grader": "string_fallback", "resolved": r is not None}
# %%
# ============================================================================
# CELL 8b — pre-flight compute + storage estimate (X2 ledger, PLAN §10)
# Run this BEFORE committing a session. The measured ledger at the end
# supersedes it — this is only for deciding N_PER_CELL and the model subset.
# ============================================================================

# Aggregate decode throughput at large batch, HF transformers (not vLLM).
# Bandwidth-bound: tok/s ~= HBM bandwidth / (2 bytes x params), derated.
HW_PROFILES = {
    "blackwell_96gb": dict(bandwidth_tb_s=1.79, efficiency=12.0, label="RTX Pro 6000 Blackwell (molab)"),
    "t4_single":      dict(bandwidth_tb_s=0.32, efficiency=3.0,  label="1x T4 (Kaggle)"),
    "t4_sharded":     dict(bandwidth_tb_s=0.32, efficiency=1.5,  label="2x T4 pipeline-parallel"),
}


def detect_profile() -> str:
    if not DEVICES["cuda"]:
        return "t4_single"
    if DEVICES["max_vram_gb"] > 60:
        return "blackwell_96gb"
    return "t4_sharded" if DEVICES["n_gpu"] > 1 else "t4_single"


def estimate_compute(cfg: Config, profile: str | None = None) -> pd.DataFrame:
    prof = HW_PROFILES[profile or detect_profile()]
    # generations per question: 3 formats + forced pass on ~20% of C-passes + N samples + 1 greedy extraction
    gens = 3 + 0.2 + cfg.N_SAMPLES + 1
    out_tokens_per_model = sum(
        gens * TIER_SPECS[t]["max_new_tokens"] * cfg.N_PER_CELL for t in cfg.active_tiers())
    rows = []
    for m in cfg.active_models():
        spec = MODEL_SPECS[m]
        tps = (prof["bandwidth_tb_s"] * 1e12) / (2 * spec["params_b"] * 1e9) * prof["efficiency"]
        fits = DEVICES["max_vram_gb"] == 0 or spec["params_b"] * 2.1 < DEVICES["max_vram_gb"] - 0.8
        rows.append(dict(
            model=m, params_b=spec["params_b"],
            weights_gb=round(spec["params_b"] * 2, 1),
            fits_one_gpu=bool(fits),
            est_tok_per_s=int(tps),
            est_gpu_hours=round(out_tokens_per_model / tps / 3600, 2),
            activations_mb=round(len(cfg.PERCENTILES) * spec["hidden"] * 4
                                 * cfg.N_PER_CELL * len(cfg.active_tiers()) / 1e6, 1),
        ))
    df = pd.DataFrame(rows)
    total_h = df["est_gpu_hours"].sum()
    print(f"hardware profile : {prof['label']}")
    print(f"N_PER_CELL={cfg.N_PER_CELL}  tiers={len(cfg.active_tiers())}  "
          f"gens/question={gens:.1f}  output tokens/model={out_tokens_per_model/1e6:.1f}M")
    print(df.to_string(index=False))
    print(f"\nestimated total   : {total_h:.2f} GPU-hours "
          f"({total_h / 12:.1f} x 12-hour sessions)")
    print(f"activation storage: {df['activations_mb'].sum()/1000:.2f} GB")
    print(f"weight downloads  : {df['weights_gb'].sum():.1f} GB "
          f"(set PURGE_WEIGHTS=\"after_run\" if storage is tight)")
    if not df["fits_one_gpu"].all():
        print("\n  ! some models exceed a single GPU — device_map='auto' will shard them,")
        print("    which on 2x T4 means pipeline-parallel: roughly half the compute idles.")
    if total_h > 12:
        print("\n  ! exceeds one 12-hour session. Split with ONLY_MODELS across runs;")
        print("    the question bank and checkpoints are shared, so session 2 resumes cleanly.")
    df.to_csv(PATHS["tables"] / "t0_compute_estimate.csv", index=False)
    return df


COMPUTE_ESTIMATE = estimate_compute(CFG)
# %%
# ============================================================================
# CELL 9 — model manager: load / free / concurrency policy
# "after every model run clear gpu memory and checkpoint" is enforced here.
# ============================================================================
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402


def auto_batch_size(model_spec: dict, tier_spec: dict, cfg: Config, n_return: int = 1) -> int:
    if cfg.BATCH_SIZE > 0:
        return cfg.BATCH_SIZE
    if not DEVICES["cuda"]:
        return 4
    free_gb = DEVICES["max_vram_gb"] - model_spec["params_b"] * 2.2
    if free_gb <= 1:
        return 1
    # KV cache scales with layers x hidden x sequence; this is a deliberately
    # conservative heuristic that the runner will halve on OOM anyway.
    # `num_return_sequences` multiplies the resident sequence count, so the
    # N=10 sampling stage costs 10x a single-return stage at the same batch —
    # without this divisor it OOMs on its first batch every time and only
    # recovers via backoff.
    seq = 512 + tier_spec["max_new_tokens"]
    per_seq_gb = 2 * model_spec["layers"] * model_spec["hidden"] * seq * 2 / 1e9 * 1.6
    per_item_gb = per_seq_gb * max(1, n_return)
    bs = int(max(1, min(cfg.BATCH_SIZE_CAP, (free_gb * 0.55) / max(per_item_gb, 1e-6))))
    return max(1, bs)


def device_map(cfg: Config) -> str | dict:
    """One device when the model fits (molab); shard only when it must (2x T4)."""
    if not DEVICES["cuda"]:
        return "cpu"
    return "auto"


class LoadedModel:
    backend = "hf"

    def __init__(self, name: str, model, tokenizer, spec: dict):
        self.name, self.model, self.tokenizer, self.spec = name, model, tokenizer, spec
        self.hidden_device = next(model.parameters()).device


class VLLMModel:
    """A vLLM engine plus the tokenizer used to build token-id prompts. There is
    no HF module here (`model` is None) — the two backends never share a process."""
    backend = "vllm"

    def __init__(self, name: str, engine, tokenizer, spec: dict):
        self.name, self.engine, self.tokenizer, self.spec = name, engine, tokenizer, spec
        self.model = None


# One engine per process, and never an HF model after one (spec §3: strict OS-process
# separation). Set BEFORE the engine is constructed: a half-built engine still holds GPU.
_VLLM_ENGINE_CREATED = False


def assert_no_vllm_engine(what: str) -> None:
    if _VLLM_ENGINE_CREATED:
        raise RuntimeError(
            f"refusing to load {what}: a vLLM engine was created in this process, and vLLM and "
            f"HF transformers / the NLI grader must never share a process. Run this step in its "
            f"own child process (Config.PHASE='all' with GEN_BACKEND='vllm' does that via "
            f"run_isolated).")


def resolve_token_ids(tokenizer, spec: dict) -> dict:
    """A COPY of `spec` carrying the resolved close-token id and the stop ids,
    so `visible_answer_span` and the vLLM path work on ids, never on strings."""
    out = dict(spec)
    out["reasoning_close_token_id"] = close_token_id(tokenizer, spec) if spec.get("reasoning_close_token") else None
    out["eot_ids"] = sorted(stop_ids_for(tokenizer, spec))
    out["reasoning_open_token_id"] = open_token_id(tokenizer, spec)
    ts = FAMILY_TURN_START_STRINGS.get(spec.get("arch_family"))
    tid = tokenizer.convert_tokens_to_ids(ts) if ts else None
    out["turn_start_id"] = int(tid) if isinstance(tid, int) and tid != getattr(tokenizer, "unk_token_id", None)         and tid >= 0 else None
    return out


def build_vllm_engine(spec: dict, cfg: Config):
    """The ONE place a vllm.LLM is constructed (adjust kwargs here). Lazy import:
    vLLM is not installable on Windows and must not be needed to import this file."""
    global _VLLM_ENGINE_CREATED
    if _VLLM_ENGINE_CREATED:
        raise RuntimeError(
            "a vLLM engine already exists in this process; successive engines in one process are "
            "unreliable. Run one model per process (Config.PHASE='all' + run_isolated does this).")
    # Pin the sampler to vLLM's torch implementation. FlashInfer's top-p/top-k sampler
    # JIT-compiles at engine start and needs nvcc, which the Molab runtime lacks (engine
    # init failed there once flashinfer-cubin was installed); pinning it also keeps the
    # sampling implementation identical across environments. FlashInfer's precompiled
    # attention / GDN kernels are still used when present. Set before importing vllm.
    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    from vllm import LLM
    kwargs = dict(
        model=spec["hf_id"], dtype="bfloat16", seed=cfg.SEED, logprobs_mode="raw_logprobs",
        limit_mm_per_prompt={"image": 0, "video": 0},
        gpu_memory_utilization=cfg.VLLM_GPU_MEM_UTIL, max_model_len=cfg.VLLM_MAX_MODEL_LEN,
        max_num_seqs=cfg.VLLM_MAX_NUM_SEQS,
        enable_prefix_caching=True)
    if PATHS["hf_cache"]:
        kwargs["download_dir"] = str(Path(PATHS["hf_cache"]) / "hub")
    _VLLM_ENGINE_CREATED = True
    return LLM(**kwargs)


def load_vllm_model(name: str, cfg: Config) -> VLLMModel:
    spec = MODEL_SPECS[name]
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(spec["hf_id"], trust_remote_code=False)
    engine = build_vllm_engine(spec, cfg)
    lm = VLLMModel(name, engine, tok, resolve_token_ids(tok, spec))
    LOG.log("model_loaded", model=name, backend="vllm", secs=round(time.time() - t0, 1),
            dtype="bfloat16")
    return lm


def load_model(name: str, cfg: Config, backend: "str | None" = None):
    """`backend=None` means `cfg.GEN_BACKEND`. Extraction (Phase 3b) passes "hf"."""
    backend = backend or cfg.GEN_BACKEND
    if backend == "vllm":
        return load_vllm_model(name, cfg)
    assert_no_vllm_engine(f"HF model {name}")
    spec = MODEL_SPECS[name]
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(spec["hf_id"], padding_side="left", trust_remote_code=False)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    if spec.get("loader") == "image_text_to_text":
        # All ten study checkpoints are VLM repos. The text decoder is at
        # `spec["decoder_attr"]`; the vision tower is simply never called.
        from transformers import AutoModelForImageTextToText
        auto_cls = AutoModelForImageTextToText
    else:
        auto_cls = AutoModelForCausalLM
    model = auto_cls.from_pretrained(
        spec["hf_id"],
        torch_dtype=cfg.resolved_dtype(),
        attn_implementation=cfg.ATTN_IMPL,
        device_map=device_map(cfg),
        low_cpu_mem_usage=True,
    )
    model.eval()
    model.generation_config.pad_token_id = tok.pad_token_id
    LOG.log("model_loaded", model=name, secs=round(time.time() - t0, 1),
            dtype=str(cfg.resolved_dtype()), vram=vram_report())
    return LoadedModel(name, model, tok, resolve_token_ids(tok, spec))


def free_model(lm: "LoadedModel | None", cfg: Config, purge: bool = False) -> None:
    """The explicit teardown: drop refs, collect, empty the CUDA caching
    allocator, and optionally delete the on-disk snapshot to protect a small
    persistent volume."""
    if lm is None:
        return
    name, hf_id = lm.name, lm.spec["hf_id"]
    if getattr(lm, "backend", "hf") == "vllm":
        # Best effort only: vLLM engines do not tear down reliably in-process, which is
        # why each engine lives in its own child process (the flag stays set).
        eng = getattr(lm, "engine", None)
        try:
            eng.llm_engine.engine_core.shutdown()
        except Exception:                                 # noqa: BLE001
            pass
        lm.engine = None
    else:
        try:
            lm.model.to("meta")
        except Exception:                                 # noqa: BLE001
            pass
    lm.model = None
    lm.tokenizer = None
    del lm
    free_cuda()
    if purge and PATHS["hf_cache"]:
        snap = PATHS["hf_cache"] / "hub" / ("models--" + hf_id.replace("/", "--"))
        if snap.exists():
            shutil.rmtree(snap, ignore_errors=True)
            LOG.log("weights_purged", model=name, path=str(snap))
    LOG.log("model_freed", model=name, vram=vram_report())


def plan_model_batches(models: list[str], cfg: Config) -> list[list[str]]:
    """Group models into execution waves per MODEL_EXEC.

    Why the size guard: batched decode is memory-bandwidth bound — every step
    streams the full weight matrix once. Two co-resident 7Bs therefore stream
    2x the bytes for the same token count, so they split throughput rather than
    adding it, while also halving the VRAM available for KV cache. Small models
    are the opposite case: a 0.5B never saturates a 96 GB card, so co-running
    several of them reclaims genuinely idle SMs. Hence: models under
    CONCURRENT_MAX_PARAMS_B may share a wave; larger ones always run alone.

    The same argument is why MODEL_REPLICAS defaults to 1. If you want more
    throughput from one big model, raise BATCH_SIZE — amortising one weight
    read over more sequences beats duplicating the weights.
    """
    if cfg.MODEL_EXEC not in ("sequential", "concurrent"):
        raise ValueError(f"MODEL_EXEC must be 'sequential' or 'concurrent', got {cfg.MODEL_EXEC!r}")
    if cfg.MODEL_EXEC == "sequential":
        return [[m] for m in models]
    waves, cur = [], []
    for m in models:
        if MODEL_SPECS[m]["params_b"] > cfg.CONCURRENT_MAX_PARAMS_B:
            if cur:
                waves.append(cur)
                cur = []
            waves.append([m])
            continue
        cur.append(m)
        if len(cur) >= cfg.MAX_CONCURRENT_MODELS:
            waves.append(cur)
            cur = []
    if cur:
        waves.append(cur)
    return waves


# %%
# ============================================================================
# CELL 10 — activation extraction via forward hooks (PLAN §6, PLAN_v4 §5.1)
# All CFG.PERCENTILES at the tapped token positions (pre_think / post_think), one
# right-padded prefill pass through the text decoder only, float32.
# `output_hidden_states=True` is deliberately NOT used (blows the output cap).
# ============================================================================


def percentile_layers(n_layers: int, percentiles: Sequence[int]) -> dict[int, int]:
    """percentile -> block index. 0 => embedding output, n_layers => final block."""
    return {p: int(round(p / 100.0 * n_layers)) for p in percentiles}


def _transformer_base(model: Any, spec: "dict | None" = None) -> Any:
    """The text decoder stack itself - the module that owns `embed_tokens` and
    `layers` - with no LM head and no vision tower attached.

    PLAN §6 taps depth percentiles of the *prompt* representation, so the
    prefill pass must run the body alone: the logits head is dead weight here
    and, on a 7B model at batch 32, materialising a [32, seq, 152k] logit
    tensor is the difference between fitting in VRAM and not.

    All ten study checkpoints are vision-language repos
    (`Qwen3_5ForConditionalGeneration`, `Gemma4ForConditionalGeneration`,
    `Gemma4UnifiedForConditionalGeneration`): the decoder is
    `model.model.language_model` (verified in transformers 5.15.1 modeling
    files), a sibling of the vision tower and of `lm_head`. Calling that module
    directly never touches either. `spec["decoder_attr"]` (a dotted path) wins
    when given; otherwise a short list of known layouts is tried.

    Raises rather than guessing. A silent fallback on an architecture that
    nests its stack elsewhere would tap whatever module happened to answer to
    `.layers`, and every downstream AUROC would be measuring the wrong thing
    without a single warning - which is precisely the failure this rewrite
    exists to correct.
    """
    def _has_stack(m: Any) -> bool:
        return m is not None and hasattr(m, "layers") and hasattr(m, "embed_tokens")

    attr = (spec or {}).get("decoder_attr")
    if attr:
        cand = model
        for part in str(attr).split("."):
            cand = getattr(cand, part, None)
            if cand is None:
                break
        if _has_stack(cand):
            return cand
        raise RuntimeError(
            f"ActivationTap: decoder_attr {attr!r} does not lead to a module with `embed_tokens` and "
            f"`layers` on {type(model).__name__}. Refusing to tap blind - fix MODEL_SPECS['decoder_attr'].")
    seen = []
    for name in ("model", "transformer", "gpt_neox", "base_model", "decoder"):
        cand = getattr(model, name, None)
        if cand is None:
            continue
        seen.append(name)
        if _has_stack(cand):
            return cand
        for inner_name in ("language_model", "model"):    # VLM wrapper / PEFT double-nesting
            inner = getattr(cand, inner_name, None)
            if _has_stack(inner):
                return inner
    raise RuntimeError(
        f"ActivationTap: cannot locate the transformer body on "
        f"{type(model).__name__} (checked {seen or 'no known attributes'}). "
        f"The tap requires a module exposing both `embed_tokens` and `layers`. "
        f"Refusing to tap blind - add this architecture to `_transformer_base`."
    )


def last_prompt_index(attention_mask: "torch.Tensor") -> "torch.Tensor":
    """Row-wise index of the final real prompt token, for either padding side.

    `cumsum(-1).argmax(-1)` lands on the last non-pad position regardless of
    where the padding sits, because argmax returns the FIRST occurrence of the
    maximum: left padding [0,0,1,1,1] -> cumsum [0,0,1,2,3] -> 4, right padding
    [1,1,1,0,0] -> cumsum [1,2,3,3,3] -> 2. The old hook hardcoded `-1`, which
    is only correct under left padding and silently taps a PAD embedding the
    moment a tokenizer defaults the other way.
    """
    return attention_mask.long().cumsum(-1).argmax(-1)


class ActivationTap:
    """Captures the hidden vector at the last PROMPT token, at each requested
    depth percentile, during a dedicated prefill forward pass.

    The tap freezes itself once prefill completes. Decoding re-invokes every
    hooked module once per generated token, so an unfrozen buffer would end the
    pass holding the LAST GENERATED token's state — the defect that made a
    provably constant position score AUROC 0.717 (AUDIT finding 1). Freezing is
    what makes the captured vector pre-generation by construction rather than
    by call-ordering luck.
    """

    def __init__(self, lm: LoadedModel, percentiles: Sequence[int]):
        self.lm = lm
        self.map = percentile_layers(lm.spec["layers"], percentiles)
        self.buffer: dict[int, torch.Tensor] = {}
        self._handles: list[Any] = []
        self._index: "torch.Tensor | None" = None
        self._positions: "torch.Tensor | None" = None      # [batch, n_positions]; None = last prompt token
        self.frozen: bool = True                   # nothing is captured until prefill opens it
        base = _transformer_base(lm.model, getattr(lm, "spec", None))
        n_blocks = len(base.layers)
        # Both directions. An OVER-count raises on the index; an UNDER-count
        # would not, and would silently shift every percentile — p100 would tap
        # layers[23] of 28 and still look like "the final block". The depth
        # percentiles are the entire point of Signal 3, so a stale
        # MODEL_SPECS['layers'] must be an error, not a quiet re-scaling.
        # Compare the WHOLE map, not just p100: with 21-pt PERCENTILES=(0, 5, ..., 100)
        # there is no p100 entry to check, and an under-counted spec would
        # still shift every depth silently.
        truth = percentile_layers(n_blocks, percentiles)
        if self.map != truth:
            raise RuntimeError(
                f"ActivationTap: MODEL_SPECS['layers'] = {lm.spec['layers']} for {lm.name}, "
                f"but the loaded model has {n_blocks} blocks, so every depth percentile is "
                f"mis-mapped ({self.map} vs {truth}). Fix MODEL_SPECS before running."
            )
        try:
            for pct, idx in self.map.items():
                if not 0 <= idx <= n_blocks:
                    raise RuntimeError(
                        f"ActivationTap: percentile {pct} maps to block {idx}, outside "
                        f"[0, {n_blocks}] for {lm.name}."
                    )
                module = base.embed_tokens if idx == 0 else base.layers[idx - 1]
                self._handles.append(module.register_forward_hook(self._make_hook(pct)))
        except Exception:
            # Hooks registered before the failure would otherwise stay attached
            # to the model for the life of the process, with no handle left to
            # remove them.
            self.close()
            raise

    def _make_hook(self, pct: int) -> Callable:
        def hook(_module, _inp, out):
            if self.frozen:
                return
            h = out[0] if isinstance(out, tuple) else out
            if self._positions is not None:
                pos = self._positions.to(h.device)                       # [B, P]
                sel = h[torch.arange(h.shape[0], device=h.device).unsqueeze(1), pos, :]   # [B, P, H]
            elif self._index is None:
                sel = h[:, -1, :]
            else:
                idx = self._index.to(h.device)
                sel = h[torch.arange(h.shape[0], device=h.device), idx, :]
            self.buffer[pct] = sel.detach().to(torch.float32).cpu()
        return hook

    def arm(self, attention_mask: "torch.Tensor", positions: "torch.Tensor | None" = None) -> None:
        """Open the tap for one prefill pass over this batch. `positions` ([batch,
        n_positions], unpadded coordinates = indices into the padded tensor,
        which is why RIGHT padding is required for them) captures those tokens instead of the last prompt token and
        makes every captured array [batch, n_positions, hidden]."""
        if positions is not None:
            # Validate on the mask's device: extract_taps builds `positions` on CPU
            # while the mask lives on the model's device (crashed the first GPU run).
            # The capture hook moves positions to each layer's own device anyway.
            positions = positions.long().to(attention_mask.device)
            lens = attention_mask.long().sum(-1)
            if positions.shape[0] != attention_mask.shape[0] or bool((positions < 0).any())                     or bool((positions >= lens.unsqueeze(1)).any()):
                raise RuntimeError("ActivationTap.arm: a position falls outside its row's real tokens")
            if bool((attention_mask.long().cumsum(-1).argmax(-1) + 1 != lens).any()):
                raise RuntimeError("ActivationTap.arm: explicit positions are unpadded "
                                   "coordinates and need RIGHT padding (mask = ones then zeros)")
        self._positions = positions
        self._index = last_prompt_index(attention_mask)
        self.buffer = {}
        self.frozen = False

    def freeze(self) -> None:
        self.frozen = True

    def pop(self) -> dict[int, np.ndarray]:
        out = {p: t.numpy() for p, t in self.buffer.items()}
        self.buffer = {}
        return out

    def close(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


@torch.no_grad()
def prefill_capture(lm: LoadedModel, enc: dict, tap: ActivationTap,
                    positions: "torch.Tensor | None" = None) -> dict[int, np.ndarray]:
    """One forward pass over the prompt through the transformer body, with the
    tap armed. Returns last-prompt-token activations ([batch, hidden] per
    percentile) - or, given `positions` [batch, n_positions], the hidden state at
    exactly those tokens ([batch, n_positions, hidden]) - and leaves the tap
    FROZEN, so a `generate()` call that follows cannot overwrite them. Neither
    the LM head nor the vision tower runs: only the decoder stack is called."""
    body = _transformer_base(lm.model, getattr(lm, "spec", None))
    tap.arm(enc["attention_mask"], positions)
    try:
        body(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], use_cache=False)
    finally:
        tap.freeze()
    acts = tap.pop()
    missing = sorted(set(tap.map) - set(acts))
    if missing:
        raise RuntimeError(
            f"ActivationTap: prefill produced no activation at percentiles {missing} "
            f"for {lm.name}. Hooks did not fire — the tapped modules are not on the "
            f"forward path of {type(body).__name__}."
        )
    return acts


def finiteness_stats(arr: np.ndarray) -> dict:
    """Gate 3 pre-check (PLAN §16): dirty activations must be distinguishable
    from genuine absence of signal."""
    n = arr.size
    n_nan = int(np.isnan(arr).sum())
    n_inf = int(np.isinf(arr).sum())
    finite = arr[np.isfinite(arr)]
    return {
        "n": n,
        "nonfinite_frac": (n_nan + n_inf) / n if n else 0.0,
        "nan_frac": n_nan / n if n else 0.0,
        "inf_frac": n_inf / n if n else 0.0,
        "absmax": float(np.abs(finite).max()) if finite.size else float("nan"),
        "std": float(finite.std()) if finite.size else float("nan"),
    }


# ---------------------------------------------------------------------------
# PLAN_v4 §5.1 - dual-tap positions, layer types, one-pass multi-position prefill
# ---------------------------------------------------------------------------
TAPS: tuple[str, ...] = ("pre_think", "post_think")

# HF `layer_types` -> the study's names. The block at percentile index i is
# `layers[i-1]`; index 0 is the embedding output.
LAYER_TYPE_NAMES: dict[str, dict[str, str]] = {
    "qwen3.5_hybrid": {"linear_attention": "linear", "full_attention": "full"},
    "gemma4_swa_global": {"sliding_attention": "sliding", "full_attention": "global"},
}


def model_layer_types(model: Any) -> "list[str] | None":
    """The text decoder's per-block `layer_types` from the model config (VLM configs
    nest it under `text_config`)."""
    cfg = getattr(model, "config", None)
    if cfg is None:
        return None
    tc = cfg.get_text_config() if hasattr(cfg, "get_text_config") else getattr(cfg, "text_config", cfg)
    lt = getattr(tc, "layer_types", None)
    return [str(x) for x in lt] if lt else None


def percentile_layer_types(spec: dict, hf_layer_types: "Sequence[str] | None",
                           percentiles: Sequence[int]) -> dict[int, str]:
    """percentile -> `embedding` | `linear` | `full` (Qwen) | `sliding` | `global` (Gemma)."""
    names = LAYER_TYPE_NAMES.get(spec.get("arch_family"), {})
    out: dict[int, str] = {}
    for pct, idx in percentile_layers(spec["layers"], percentiles).items():
        if idx == 0:
            out[pct] = "embedding"
            continue
        raw = hf_layer_types[idx - 1] if hf_layer_types and idx - 1 < len(hf_layer_types) else None
        out[pct] = names.get(raw, raw) if raw else "unknown"
    return out


def tap_positions(prompt_ids: Sequence[int], gen_ids0: Sequence[int], model_spec: dict,
                  thinking_mode: str, open_id: "int | None", close_id: "int | None",
                  unexpected_thought_block: bool = False) -> dict:
    """Token indices of the two taps, in UNPADDED coordinates of
    `prompt_ids + gen_ids0` (PLAN_v4 §5.1). Returns
    dict(pre_think=int, post_think=int | None, seq_len=int); `seq_len` is how many
    tokens must be prefilled (causal attention makes the rest irrelevant).

    pre_think: if the reasoning OPEN id occurs in the prompt after the LAST turn
      header (`model_spec["turn_start_id"]`), the index just before its last
      occurrence; else the last prompt token. Qwen thinking on/off therefore
      share one position on byte-identical prefixes (the newline after
      `assistant`); Gemma on = last prompt token (no open token in the prompt),
      Gemma off = the token before the prefilled `<|channel>`; PT = last prompt token.
    post_think: on -> `len(prompt) +` index of the FIRST close id in `gen_ids0`
      (a pipeline-inserted close on a forced row counts); no close -> None. Off ->
      the LAST close id in the prompt (the prefilled empty block); None when the
      row opened an unexpected block, or has none in the prompt. PT -> None.
    """
    p = [int(x) for x in prompt_ids]
    g = [int(x) for x in gen_ids0]
    n = len(p)
    if n == 0:
        raise ValueError("tap_positions: empty prompt")
    pre = n - 1
    if open_id is not None:
        hdr = model_spec.get("turn_start_id")
        last_hdr = max((i for i, t in enumerate(p) if t == hdr), default=-1) if hdr is not None else -1
        occ = [i for i, t in enumerate(p) if t == open_id and i > last_hdr]
        if occ:
            if occ[-1] == 0:
                raise ValueError("tap_positions: reasoning open token is the first prompt token")
            pre = occ[-1] - 1
    post: "int | None" = None
    if close_id is not None:
        if thinking_mode == "on":
            if close_id in g:
                post = n + g.index(close_id)
        elif not unexpected_thought_block and close_id in p:
            post = n - 1 - p[::-1].index(close_id)
    seq_len = post + 1 if (post is not None and thinking_mode == "on") else n
    return {"pre_think": int(pre), "post_think": post, "seq_len": int(seq_len)}


def extract_taps(lm: Any, rows: list[dict], thinking_mode: str, cfg: Config,
                 tap: "ActivationTap | None" = None) -> dict[str, dict]:
    """One right-padded prefill pass per batch captures BOTH taps at every
    percentile. `rows`: dicts with `qid`, `prompt_ids`, `gen_ids0` and optionally
    `unexpected_thought_block`. Returns {qid: {"positions": tap_positions(...),
    "pre_think": {pct: [H]}, "post_think": {pct: [H]} | None}} (float32 numpy).

    No truncation anywhere: a sequence longer than `cfg.EXTRACT_MAX_LEN` raises
    `RuntimeError` naming the qid and model, because right truncation would drop
    the close token. Rows are batched by length under a padded-token budget.
    """
    spec = lm.spec
    open_id, close_id = spec.get("reasoning_open_token_id"), spec.get("reasoning_close_token_id")
    plan = []
    for r in rows:
        pos = tap_positions(r["prompt_ids"], r["gen_ids0"], spec, thinking_mode, open_id, close_id,
                            bool(r.get("unexpected_thought_block", False)))
        if pos["seq_len"] > cfg.EXTRACT_MAX_LEN:
            raise RuntimeError(
                f"extract: qid {r['qid']} ({lm.name}, thinking_mode={thinking_mode}) needs a prefill of "
                f"{pos['seq_len']} tokens > EXTRACT_MAX_LEN={cfg.EXTRACT_MAX_LEN}. Not truncating (that "
                f"would drop the close token): raise EXTRACT_MAX_LEN or lower MAX_THINKING_TOKENS.")
        ids = list(r["prompt_ids"]) + list(r["gen_ids0"])
        plan.append((r["qid"], ids[: pos["seq_len"]], pos))
    plan.sort(key=lambda t: len(t[1]))
    own_tap = tap is None
    tap = tap or ActivationTap(lm, cfg.PERCENTILES)
    pad_id = getattr(lm.tokenizer, "pad_token_id", None)
    pad_id = int(pad_id) if isinstance(pad_id, int) else 0
    out: dict[str, dict] = {}

    def run(batch: list) -> None:
        L = max(len(t[1]) for t in batch)
        ids = torch.full((len(batch), L), pad_id, dtype=torch.long)
        mask = torch.zeros((len(batch), L), dtype=torch.long)
        posn = torch.zeros((len(batch), 2), dtype=torch.long)
        for i, (_q, seq, pos) in enumerate(batch):
            ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
            mask[i, : len(seq)] = 1                                       # RIGHT padding
            posn[i, 0] = pos["pre_think"]
            posn[i, 1] = pos["post_think"] if pos["post_think"] is not None else pos["pre_think"]
        enc = {"input_ids": ids.to(lm.hidden_device), "attention_mask": mask.to(lm.hidden_device)}
        try:
            acts = prefill_capture(lm, enc, tap, positions=posn)
        except torch.cuda.OutOfMemoryError:
            if len(batch) == 1:
                raise
            free_cuda()
            mid = len(batch) // 2
            run(batch[:mid])
            run(batch[mid:])
            return
        for i, (q, _seq, pos) in enumerate(batch):
            out[q] = {"positions": pos,
                      "pre_think": {pct: a[i, 0] for pct, a in acts.items()},
                      "post_think": ({pct: a[i, 1] for pct, a in acts.items()}
                                     if pos["post_think"] is not None else None)}

    try:
        i = 0
        while i < len(plan):
            j = i + 1
            while j < len(plan) and (j - i + 1) * len(plan[j][1]) <= cfg.EXTRACT_BATCH_TOKENS:
                j += 1
            run(plan[i:j])
            i = j
    finally:
        if own_tap:
            tap.close()
    return out


# %%
# ============================================================================
# CELL 11 — batched generation engine (resumable, OOM-adaptive)
# ============================================================================


HF_GEN_MAX_PROMPT = 1536     # HF generation path: longer prompts RAISE (they used to be truncated)


def _stop_token_ids(tok, model) -> set[int]:
    """Every id that terminates a sequence, so trailing padding is excluded
    from both the log-probability sum and the length it is divided by."""
    ids: set[int] = set()
    for v in (getattr(tok, "pad_token_id", None), getattr(tok, "eos_token_id", None),
              getattr(getattr(model, "generation_config", None), "eos_token_id", None),
              getattr(getattr(model, "generation_config", None), "pad_token_id", None)):
        if isinstance(v, int):
            ids.add(v)
        elif isinstance(v, (list, tuple, set)):
            ids.update(int(x) for x in v if isinstance(x, int))
    return ids


@torch.no_grad()
def sequence_logprobs(lm: LoadedModel, sequences: "torch.Tensor", prompt_len: int,
                      stop_ids: "set[int]", attention_mask: "torch.Tensor | None" = None,
                      row_chunk: int = 4, tok_chunk: int = 64,
                      thinking_mode: str = "off") -> list[float]:
    """Mean per-token log-probability of each generated continuation, under the
    model's OWN distribution.

    PLAN_v4 §4: averaged over the VISIBLE answer tokens only, via
    `visible_answer_span` - the SAME span function the vLLM path uses, so the
    two backends are comparable (Phase 5A parity check). With thinking off and
    no reasoning tokens in the spec that is "everything before the first stop
    token", i.e. the pre-v4 behaviour.

    PLAN §5 weights semantic clusters by probability mass rather than sample
    counts — the difference between Kuhn-style semantic entropy and a histogram
    of ten strings (AUDIT finding 3: zero log-probabilities were computed
    anywhere).

    Why a separate teacher-forced pass, rather than reading them off generation:

    * `output_scores=True` makes `generate()` retain one
      `[batch x n_return, vocab]` float tensor **per generated token**. At
      Qwen2.5's ~152k vocabulary a 512-new-token N=10 sampling batch is tens of
      gigabytes — more than the KV cache `auto_batch_size` budgets for, and on
      some cells more than the card holds. CELL 10 already refuses
      `output_hidden_states=True` for exactly this reason.
    * A `LogitsProcessor` avoids that cost but does not see a well-defined
      quantity: HF applies custom processors *before* the sampling warpers, so
      it reads logits with `repetition_penalty` applied but not temperature or
      top-p — neither the model likelihood nor the sampler's distribution, and
      the ordering is an implementation detail that can change between
      versions. Measured directly: it differs from both.

    So the likelihood is recomputed exactly. This is the raw model
    distribution, unwarped by GEN_TEMPERATURE / GEN_TOP_P, which is the
    quantity the semantic-entropy literature uses.

    Length-normalised (mean, not sum): a long correct answer must not rank
    below a short wrong one purely for being long.

    Cost, stated plainly: this pass sees `prompt_len + max_new` token positions
    per row, against `max_new` for the whole decode loop — roughly 2.7x (C3) to
    6x (R1) the positions, i.e. it about doubles the ARITHMETIC of the SAMPLE
    stage.

    In wall clock that is ~1.35x at batch size 1, where decode is
    memory-bandwidth bound and this pass is not — but it approaches the full
    2x at the batch sizes `auto_batch_size` actually picks (7-8 for the 7B
    models), because at those sizes decode has crossed into compute-bound too
    and the bandwidth discount disappears. It is the largest single cost added
    by the log-probability repair, and `ENTROPY_LP_WEIGHTED=False` turns it
    off. The measured `compute_ledger` captures it; the a-priori budget
    estimate does not.

    Memory is bounded by asking for only the tail of the logits
    (`logits_to_keep`) and by chunking over rows and over time. `tok_chunk`
    bounds only the float32 copy; the `[row_chunk, kept_positions, vocab]`
    tensor the forward pass returns is what `row_chunk` bounds.

    `attention_mask` is REQUIRED whenever prompts were padded, which is always:
    the tokenizer pads left, and `generate()`'s output keeps that padding. A
    plain forward without the mask lets every row attend to its own pad tokens
    AND numbers positions from 0 instead of from the first real token, so RoPE
    shifts. Measured on a mixed-length batch, the padded row's score moved by
    1e-2 while the unpadded row was exact — small enough to look like noise and
    wrong on exactly the rows with the shortest prompts.
    """
    n_rows = int(sequences.shape[0])
    total_len = int(sequences.shape[1])
    if total_len <= prompt_len:
        return [float("nan")] * n_rows
    if attention_mask is None:
        attention_mask = torch.ones_like(sequences)
    elif attention_mask.shape != sequences.shape:
        raise ValueError(
            f"sequence_logprobs: attention_mask {tuple(attention_mask.shape)} does not match "
            f"sequences {tuple(sequences.shape)} — it must cover prompt AND continuation.")
    # Same position numbering generate() uses under left padding.
    position_ids = (attention_mask.long().cumsum(-1) - 1).clamp(min=0)
    out: list[float] = []
    base = lm.model
    rc = max(1, int(row_chunk))
    r0 = 0
    while r0 < n_rows:
        sl = sequences[r0 : r0 + rc]
        am = attention_mask[r0 : r0 + rc]
        pos = position_ids[r0 : r0 + rc]
        want_positions = int(sl.shape[1]) - prompt_len + 1     # continuation + its predictor
        try:
            try:
                # Ask for only the tail of the logits. The prompt-position
                # logits are sliced away immediately anyway, and they are most
                # of the tensor: at C3 sizes this is the difference between
                # 1.48 GB and 0.55 GB per chunk.
                logits = base(input_ids=sl, attention_mask=am, position_ids=pos,
                              use_cache=False, logits_to_keep=want_positions).logits
                trimmed = int(logits.shape[1]) == want_positions
            except TypeError:
                logits = base(input_ids=sl, attention_mask=am, position_ids=pos,
                              use_cache=False).logits
                trimmed = False
        except torch.cuda.OutOfMemoryError:
            # A [rows, seq, 152k] logits tensor is the whole reason this is
            # chunked; back off the same way the generation loop does.
            free_cuda()
            if rc == 1:
                LOG.log("logprob_skip", rows=int(sl.shape[0]),
                        note="OOM at row_chunk=1 — these samples fall back to count weighting")
                out += [float("nan")] * int(sl.shape[0])
                r0 += 1
                continue
            rc = max(1, rc // 2)
            LOG.log("logprob_backoff", new_row_chunk=rc)
            continue
        tgt = sl[:, prompt_len:]                                   # [b, T]
        # position t of the continuation was predicted from index t-1
        pred = (logits[:, :-1, :] if trimmed
                else logits[:, prompt_len - 1 : total_len - 1, :])  # [b, T, V]
        b, T = tgt.shape
        got = torch.empty((b, T), dtype=torch.float32, device=tgt.device)
        for t0 in range(0, T, max(1, tok_chunk)):
            sub = pred[:, t0 : t0 + max(1, tok_chunk), :].to(torch.float32)
            ids = tgt[:, t0 : t0 + max(1, tok_chunk)]
            chosen = sub.gather(-1, ids.unsqueeze(-1)).squeeze(-1)
            got[:, t0 : t0 + ids.shape[1]] = chosen - torch.logsumexp(sub, dim=-1)
            del sub
        del logits, pred
        # Visible answer span per row: after the close token, before the first stop
        # token (everything at and after it is padding).
        spec = getattr(lm, "spec", None) or {}
        for ri, row in enumerate(tgt.tolist()):
            s0, e0 = visible_answer_span(row, spec, thinking_mode, stop_ids)
            out.append(float(got[ri, s0:e0].mean()) if e0 > s0 else float("nan"))
        r0 += int(sl.shape[0])
    return out


def close_token_id(tokenizer, spec: dict) -> int:
    """The model's reasoning-close token as ONE token id (Qwen `</think>`, Gemma
    `<channel|>`). Budget forcing and the visible-span rule work on ids, so a
    multi-token close string is a hard error, not a fallback."""
    ids = list(tokenizer(spec["reasoning_close_token"], add_special_tokens=False)["input_ids"])
    if len(ids) != 1:
        raise AssertionError(f"{spec.get('hf_id')}: close token {spec['reasoning_close_token']!r} "
                             f"is {len(ids)} tokens {ids}, expected exactly 1")
    return int(ids[0])


def open_token_id(tokenizer, spec: dict) -> "int | None":
    """The reasoning-OPEN special token as ONE id: Qwen `<think>`, Gemma `<|channel>`
    (the leading special token of `reasoning_open_token` "<|channel>thought\n"). None
    for models without reasoning tokens (PT)."""
    op = spec.get("reasoning_open_token")
    if not op:
        return None
    m = re.match(r"<[^<>\s]*>", op)
    tok = m.group(0) if m else op.strip()
    ids = list(tokenizer(tok, add_special_tokens=False)["input_ids"])
    if len(ids) != 1:
        raise AssertionError(f"{spec.get('hf_id')}: open token {tok!r} is {len(ids)} tokens {ids}, expected exactly 1")
    return int(ids[0])


def stop_ids_for(tokenizer, spec: dict) -> set[int]:
    """End-of-turn / eos / pad ids of a model: `FAMILY_EOT_STRINGS` resolved
    through the tokenizer, plus its eos id. Strings the tokenizer maps to unk
    are skipped."""
    ids: set[int] = set()
    unk = getattr(tokenizer, "unk_token_id", None)
    for e in FAMILY_EOT_STRINGS.get(spec.get("arch_family"), ()):
        i = tokenizer.convert_tokens_to_ids(e)
        if isinstance(i, int) and i >= 0 and i != unk:
            ids.add(i)
    eos = getattr(tokenizer, "eos_token_id", None)
    if isinstance(eos, int):
        ids.add(eos)
    return ids


def prompt_token_ids(tokenizer, prompt_str: str) -> list[int]:
    """The ONE way a rendered prompt becomes token ids (generation here, prefill
    extraction in Phase 3b, so positions match exactly). `add_special_tokens=False`
    because the chat template already contains `<bos>`; tokenising a string with
    the default would prepend a second one."""
    return [int(x) for x in tokenizer(prompt_str, add_special_tokens=False)["input_ids"]]


def visible_answer_span(gen_ids, model_spec: dict, thinking_mode: str, eot_ids) -> tuple[int, int]:
    """(start, end) of the VISIBLE answer inside a generated id list; the
    log-probability mean (PLAN_v4 §4) runs over exactly `gen_ids[start:end]`.

    start: thinking on -> just after the FIRST close token (no close -> empty
           span); thinking off -> 0, or after the LAST close token if the model
           opened an unexpected block (the rule `split_thinking` applies to text);
           models with no reasoning tokens (PT) -> 0.
    end:   the first stop / eos / pad id at or after `start`, else the length.
    Needs `model_spec["reasoning_close_token_id"]` (set by `resolve_token_ids`).
    """
    ids = [int(x) for x in gen_ids]
    n = len(ids)
    eot = {int(x) for x in eot_ids}
    start = 0
    if model_spec.get("reasoning_close_token"):
        cid = model_spec.get("reasoning_close_token_id")
        if cid is None:
            raise ValueError("model_spec lacks reasoning_close_token_id (use resolve_token_ids)")
        if thinking_mode == "on":
            if cid not in ids:
                return n, n
            start = ids.index(cid) + 1
        elif cid in ids:
            start = n - ids[::-1].index(cid)
    end = n
    for t in range(start, n):
        if ids[t] in eot:
            end = t
            break
    return start, end


def mean_visible_logprob(lps, gen_ids, model_spec: dict, thinking_mode: str, eot_ids) -> "float | None":
    """Mean of the per-token log-probs over the visible answer span. `lps` is
    aligned with `gen_ids`; None entries (ids the pipeline inserted, which were
    never sampled) are skipped. No scored visible token -> None."""
    s0, e0 = visible_answer_span(gen_ids, model_spec, thinking_mode, eot_ids)
    vals = [float(x) for x in lps[s0:e0] if x is not None and np.isfinite(x)]
    return float(np.mean(vals)) if vals else None


def call2_seed(item_seed_: int, sample_idx: int) -> int:
    """Deterministic Call-2 seed from the item seed and the sample index."""
    h = hashlib.sha256(f"{item_seed_}|call2|{sample_idx}".encode()).digest()
    return int.from_bytes(h[:4], "big") & 0x7FFFFFFF


def forcing_suffix_ids(tokenizer, spec: dict) -> tuple[list[int], int, int]:
    """(appended_ids, close_id, close_pos): the ids of newline + close + newline,
    asserted to contain the close token exactly once, as its single id."""
    cid = close_token_id(tokenizer, spec)
    app = [int(x) for x in tokenizer("\n" + spec["reasoning_close_token"] + "\n",
                                     add_special_tokens=False)["input_ids"]]
    if app.count(cid) != 1:
        raise AssertionError(f"forced-close suffix {app} must contain close id {cid} exactly once")
    return app, cid, app.index(cid)


# Base / PT models are prompted few-shot, so after their own answer block they invent the next
# "Question:" block until the token cap; generation stops at that boundary.
BASE_STOP_STRINGS = ("\nQuestion:",)


def trim_at_stop(tokenizer, ids, stops=BASE_STOP_STRINGS, lps=None):
    """Cut a generated id list (and its aligned per-token `lps`) before the first stop string.

    Returns (ids, lps, hit). Keeps the longest token prefix whose decode does not reach the stop
    string, so the stored ids and text never contain it or anything after it. Needed because
    vLLM trims only the TEXT at a stop string: `token_ids` still carry the token(s) that completed
    it (and HF generate() likewise keeps them). A token straddling the boundary (a merged
    double newline) is dropped whole, so the decoded text may lose one trailing newline. Assumes prefix decodes
    grow monotonically (true for the BPE/SentencePiece vocabularies used here).
    """
    ids = [int(x) for x in ids]
    dec = lambda k: tokenizer.decode(ids[:k], skip_special_tokens=False)
    text = dec(len(ids))
    pos = min((i for i in (text.find(s) for s in stops) if i >= 0), default=-1)
    if pos < 0:
        return ids, lps, False
    lo, hi = 1, len(ids)                       # smallest k whose decode contains the stop
    while lo < hi:
        mid = (lo + hi) // 2
        if any(s in dec(mid) for s in stops):
            hi = mid
        else:
            lo = mid + 1
    m = lo - 1
    while m > 0 and len(dec(m)) > pos:
        m -= 1
    return ids[:m], (None if lps is None else list(lps[:m])), True


def vllm_generate(lm, prompt_ids: list[list[int]], seeds: list[int], tier_max_new: int, n: int,
                  thinking_mode: str, want_lp: bool, cfg: Config) -> list[list[dict]]:
    """vLLM generation with budget forcing (PLAN_v4 §3.3). One entry per prompt,
    each a list of `n` completion dicts:
        gen_ids          final generated ids (cut + appended + Call-2 ids on forced rows)
        lps              per-id sampled-token logprob aligned with gen_ids (None where the
                         pipeline inserted the id), or None when `want_lp` is False
        finish_reason    "stop" | "length" (of the call that produced the answer)
        forced_close     the close token was inserted by the pipeline
        answer_truncated the answer ran into the length limit
        thinking_tokens  generated ids before the close token (the pipeline-inserted
                         leading newline of a forced close is not counted)
    Prompts go in as token ids (`TokensPrompt`), one SamplingParams per request
    (per-item seed). vLLM is imported here, lazily."""
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt
    tok, spec = lm.tokenizer, lm.spec
    stop_ids = sorted(spec["eot_ids"]) if spec.get("eot_ids") is not None else sorted(stop_ids_for(tok, spec))
    on = thinking_mode == "on" and bool(spec.get("reasoning_close_token"))
    budget = int(cfg.MAX_THINKING_TOKENS)
    force = on and bool(cfg.BUDGET_FORCING)
    close_id = (spec.get("reasoning_close_token_id") or close_token_id(tok, spec)) if on else None

    def sp(seed: int, n_: int, max_tokens: int):
        return SamplingParams(temperature=cfg.GEN_TEMPERATURE, top_p=cfg.GEN_TOP_P, n=n_,
                              max_tokens=int(max_tokens), seed=int(seed), skip_special_tokens=False,
                              logprobs=1 if want_lp else None, stop_token_ids=list(stop_ids),
                              **({} if spec["chat"] else dict(stop=list(BASE_STOP_STRINGS),
                                                              include_stop_str_in_output=False)))

    def lp_row(c) -> "list | None":
        if not want_lp:
            return None
        lg = getattr(c, "logprobs", None) or []
        row = []
        for t, tid in enumerate(c.token_ids):
            d = lg[t] if t < len(lg) else None
            v = d.get(int(tid)) if d else None
            row.append(None if v is None else float(getattr(v, "logprob", v)))
        return row

    max1 = tier_max_new + (budget if on else 0)
    # vLLM rejects prompt + max_tokens > max_model_len; fail fast with a clear message instead.
    # Call 2 (forced close) sends prompt + <= budget thinking ids + suffix, then tier_max_new more.
    longest = max((len(ids) for ids in prompt_ids), default=0)
    worst = longest + max1 + (len(forcing_suffix_ids(tok, spec)[0]) if force else 0)
    if worst > cfg.VLLM_MAX_MODEL_LEN:
        raise ValueError(
            f"vllm_generate: longest prompt {longest} tokens + {max1} generation tokens"
            f"{' + forcing suffix' if force else ''} = {worst} > VLLM_MAX_MODEL_LEN={cfg.VLLM_MAX_MODEL_LEN}. "
            f"Raise VLLM_MAX_MODEL_LEN (or lower MAX_THINKING_TOKENS).")
    outs = lm.engine.generate([TokensPrompt(prompt_token_ids=list(ids)) for ids in prompt_ids],
                              [sp(sd, n, max1) for sd in seeds], use_tqdm=False)
    res: list[list] = [[None] * n for _ in prompt_ids]
    pending: list[tuple[int, int, list[int]]] = []                    # (item, sample, cut ids)
    suffix: list[int] = []
    if force:
        suffix, _, _ = forcing_suffix_ids(tok, spec)
    for i, out in enumerate(outs):
        for ci, c in enumerate(out.outputs):
            ids = [int(x) for x in c.token_ids]
            fin = c.finish_reason
            row_lp = lp_row(c)
            if not spec["chat"]:
                # vLLM trims the text at a stop string but keeps the token ids that completed it.
                ids, row_lp, hit = trim_at_stop(tok, ids, BASE_STOP_STRINGS, row_lp)
                fin = "stop" if hit else fin
            comp = dict(gen_ids=ids, lps=row_lp, finish_reason=fin, forced_close=False,
                        answer_truncated=False, thinking_tokens=0)
            if on:
                first = ids.index(close_id) if close_id in ids else None
                if force and (first is None or first >= budget):
                    cut = ids[:budget]
                    while cut and cut[-1] in stop_ids:                # eos before any close
                        cut.pop()
                    pending.append((i, ci, cut))
                else:
                    comp["thinking_tokens"] = first if first is not None else len(ids)
                    comp["answer_truncated"] = first is not None and fin == "length"
            else:
                comp["answer_truncated"] = fin == "length"
            res[i][ci] = comp
    if pending:
        reqs = [TokensPrompt(prompt_token_ids=list(prompt_ids[i]) + cut + suffix) for i, _, cut in pending]
        sps = [sp(call2_seed(seeds[i], ci), 1, tier_max_new) for i, ci, _ in pending]
        outs2 = lm.engine.generate(reqs, sps, use_tqdm=False)
        for (i, ci, cut), out2 in zip(pending, outs2):
            c2 = out2.outputs[0]
            res[i][ci].update(
                gen_ids=cut + suffix + [int(x) for x in c2.token_ids],
                lps=([None] * (len(cut) + len(suffix)) + lp_row(c2)) if want_lp else None,
                finish_reason=c2.finish_reason, forced_close=True,
                answer_truncated=c2.finish_reason == "length", thinking_tokens=len(cut))
    return res


def item_seed(cfg: Config, qid: str, variant: str, thinking_mode: str) -> int:
    """Deterministic per-item seed from (CFG.SEED, qid, variant, thinking_mode).

    PLAN_v4 §3.1: sampling is non-greedy everywhere, so every generation is
    tied to a fixed seed. 31-bit so it fits every RNG API.
    """
    h = hashlib.sha256(f"{cfg.SEED}|{qid}|{variant}|{thinking_mode}".encode()).digest()
    return int.from_bytes(h[:4], "big") & 0x7FFFFFFF


def batch_seed(item_seeds: Sequence[int]) -> int:
    """One seed for a whole batch, derived from its members' item seeds.

    HF `generate()` draws from the single global torch RNG for the whole batch,
    so it cannot seed rows independently (vLLM can, per request — Phase 3). The
    HF path therefore seeds PER BATCH, deterministically from the sorted item
    seeds: the same batch composition reproduces the same text, but a resumed
    run that re-batches different questions together will not be bit-identical
    (PLAN_v4 §3.1 consequence 3: reproducibility is per-seed, not bitwise).
    """
    h = hashlib.sha256(",".join(str(x) for x in sorted(item_seeds)).encode()).digest()
    return int.from_bytes(h[:4], "big") & 0x7FFFFFFF


@torch.no_grad()
def generate_batch(lm: LoadedModel, prompts: list[str], max_new_tokens: int,
                   temperature: float, top_p: float, n_return: int,
                   tap: "ActivationTap | None" = None, seed: "int | None" = None,
                   thinking_mode: str = "off", ids_out: "list | None" = None
                   ) -> tuple[list[list[str]], dict, "list[list[float]] | None", list[list[str]]]:
    """Returns (texts, acts, logprobs, stripped_texts).

    `ids_out`, when given, receives per prompt the list of generated id lists
    (trimmed after the first stop id) - what `gen_ids0` is made from.

    `texts` are decoded with special tokens KEPT (`decode_generation`), because
    `split_thinking` needs the reasoning delimiters; `stripped_texts` is the old
    `skip_special_tokens=True` decode, kept as the backward-compatible `raw`.
    """
    tok = lm.tokenizer
    enc = tok(prompts, return_tensors="pt", padding=True, truncation=False)
    if enc["input_ids"].shape[1] > HF_GEN_MAX_PROMPT:
        raise RuntimeError(
            f"generate_batch: a prompt of {enc['input_ids'].shape[1]} tokens exceeds HF_GEN_MAX_PROMPT="
            f"{HF_GEN_MAX_PROMPT}. Prompts are never truncated (that would silently cut the question "
            f"or the reasoning open token).")
    enc = {k: v.to(lm.hidden_device) for k, v in enc.items()}

    # PLAN §6 / CHANGESforPLANv3 §4: the internal signal is a PRE-GENERATION
    # reading of the prompt. Capture it in its own forward pass BEFORE decode
    # starts, then freeze the tap. Reading the hook buffer after `generate()`
    # — as this did until the audit — returns the last GENERATED token instead,
    # which is a during-generation probe of a different quantity entirely.
    acts = prefill_capture(lm, enc, tap) if tap is not None else {}

    do_sample = temperature and temperature > 0
    # Sequence log-probs only matter for the multi-sample entropy pass. They
    # come from a separate teacher-forced pass rather than `output_scores=True`
    # — see `sequence_logprobs` for why that flag would cost tens of gigabytes
    # on this grid, and why a logits processor does not measure a well-defined
    # quantity either.
    want_lp = bool(n_return > 1)
    gen_kwargs = dict(
        max_new_tokens=max_new_tokens,
        do_sample=bool(do_sample),
        num_return_sequences=n_return,
        pad_token_id=tok.pad_token_id,
        return_dict_in_generate=False,
    )
    if do_sample:
        gen_kwargs.update(temperature=float(temperature), top_p=float(top_p))
    is_base = not lm.spec["chat"]
    if is_base:                                      # stop at the next few-shot "Question:" block
        gen_kwargs.update(stop_strings=list(BASE_STOP_STRINGS), tokenizer=tok)
    if seed is not None:
        torch.manual_seed(int(seed))                 # seeds CPU and all CUDA devices
    out = lm.model.generate(**enc, **gen_kwargs)
    plen = enc["input_ids"].shape[1]
    if want_lp:
        # generate() expands each prompt into n_return rows in order, so the
        # prompt mask repeats the same way. The continuation is all-real for
        # scoring purposes: causal attention means a trailing pad can only
        # affect positions after it, and those are dropped by the stop mask.
        pm = enc["attention_mask"].repeat_interleave(n_return, dim=0) if n_return > 1 \
            else enc["attention_mask"]
        full_mask = torch.cat(
            [pm, torch.ones((out.shape[0], out.shape[1] - plen), dtype=pm.dtype, device=pm.device)],
            dim=1)
        logprobs = sequence_logprobs(lm, out, plen, _stop_token_ids(tok, lm.model),
                                     attention_mask=full_mask, thinking_mode=thinking_mode)
    else:
        logprobs = None
    if ids_out is not None:
        stops = _stop_token_ids(tok, lm.model)
        rows = []
        for r in out[:, plen:].tolist():
            cut = next((t + 1 for t, x in enumerate(r) if x in stops), len(r))
            r = r[:cut]
            rows.append(trim_at_stop(tok, r)[0] if is_base else r)
        ids_out.extend(rows[i * n_return : (i + 1) * n_return] for i in range(len(prompts)))
    texts = [decode_generation(tok, row) for row in out[:, plen:]]
    stripped = tok.batch_decode(out[:, plen:], skip_special_tokens=True)
    if is_base:                                      # stored text excludes the stop string and all after it
        trimmed = [trim_at_stop(tok, row.tolist())[0] for row in out[:, plen:]]
        texts = [decode_generation(tok, r) for r in trimmed]
        stripped = [tok.decode(r, skip_special_tokens=True) for r in trimmed]
    grouped = [texts[i * n_return : (i + 1) * n_return] for i in range(len(prompts))]
    grouped_stripped = [stripped[i * n_return : (i + 1) * n_return] for i in range(len(prompts))]
    lp_grouped = ([logprobs[i * n_return : (i + 1) * n_return] for i in range(len(prompts))]
                  if logprobs is not None else None)
    return grouped, acts, lp_grouped, grouped_stripped


def count_thinking_tokens(tokenizer, trace: "str | None") -> int:
    """Token count of a thinking trace: the trace text re-tokenised (no special
    tokens added). Re-encoding rather than counting generated ids keeps this
    independent of padding and of where the close token landed in the batch; it
    can differ from the generated-id count by a token or two at the boundaries.
    """
    if not trace:
        return 0
    return int(len(tokenizer(trace, add_special_tokens=False)["input_ids"]))


def run_generation(lm: LoadedModel, items: list[dict], variant: str, tier: str, cfg: Config,
                   ckpt: Checkpoint, n_return: int = 1, temperature: float | None = None,
                   force_todo: bool = False, thinking_mode: str = "off") -> dict:
    """Drive one (model, tier, variant, thinking_mode) pass with resume, OOM
    backoff, and periodic cache clearing. Returns a stats dict for the ledger.

    `temperature=None` means the study-wide `GEN_TEMPERATURE` (PLAN_v4 §3.1: no
    greedy pass). Dispatches on `lm.backend`: the vLLM backend does budget forcing
    (`vllm_generate`); the HF backend (parity checks) only widens the generation
    budget by MAX_THINKING_TOKENS and has no forcing.
    """
    tier_spec = TIER_SPECS[tier]
    use_vllm = getattr(lm, "backend", "hf") == "vllm"
    max_new = tier_spec["max_new_tokens"] + (
        cfg.MAX_THINKING_TOKENS if (thinking_mode == "on" and not use_vllm) else 0)
    todo = items if force_todo else [it for it in items if not ckpt.has(qid=it["qid"], variant=variant)]
    stats = {"requested": len(items), "todo": len(todo), "generated": 0, "parse_ok": 0,
             "oom_backoffs": 0, "seconds": 0.0, "out_tokens": 0}
    if not todo:
        return stats

    bs = (cfg.BATCH_SIZE or cfg.BATCH_SIZE_CAP) if use_vllm         else auto_batch_size(lm.spec, tier_spec, cfg, n_return)
    temp = cfg.GEN_TEMPERATURE if temperature is None else temperature
    if use_vllm and temp != cfg.GEN_TEMPERATURE:
        raise ValueError("the vLLM backend uses the single study-wide GEN_TEMPERATURE (PLAN_v4 §3.1)")
    t0 = time.time()
    n_batches = 0

    try:
        pbar = tqdm(total=len(todo), desc=f"{lm.name[:18]}|{tier}|{variant}", leave=False)
        i = 0
        while i < len(todo):
            chunk = todo[i : i + bs]
            prompts = [build_prompt(variant, it["question"], tier_spec, lm.spec, lm.tokenizer, cfg,
                                    thinking_mode) for it in chunk]
            seeds = [item_seed(cfg, it["qid"], variant, thinking_mode) for it in chunk]
            try:
                if use_vllm:
                    comps = vllm_generate(
                        lm, [prompt_token_ids(lm.tokenizer, p_) for p_ in prompts], seeds,
                        tier_spec["max_new_tokens"], n_return, thinking_mode, n_return > 1, cfg)
                    acts = {}
                    gens = [[decode_generation(lm.tokenizer, c["gen_ids"]) for c in row] for row in comps]
                    gens_raw = [[lm.tokenizer.decode(c["gen_ids"], skip_special_tokens=True)
                                 for c in row] for row in comps]
                else:
                    ids_out: list = []
                    gens, acts, lps_hf, gens_raw = generate_batch(
                        lm, prompts, max_new, temp, cfg.GEN_TOP_P, n_return, None,
                        seed=batch_seed(seeds), thinking_mode=thinking_mode, ids_out=ids_out)
                    comps = [[dict(gen_ids=ids_out[j][k], finish_reason=None, forced_close=False,
                                   answer_truncated=None, thinking_tokens=None,
                                   seq_logprob=(lps_hf[j][k] if lps_hf is not None else None))
                              for k in range(n_return)] for j in range(len(chunk))]
            except torch.cuda.OutOfMemoryError:
                free_cuda()
                stats["oom_backoffs"] += 1
                if bs == 1:
                    LOG.log("oom_skip", model=lm.name, tier=tier, variant=variant, qid=chunk[0]["qid"])
                    i += 1
                    pbar.update(1)
                    continue
                bs = max(1, bs // 2)
                LOG.log("oom_backoff", model=lm.name, tier=tier, variant=variant, new_batch=bs)
                continue

            for j, it in enumerate(chunk):
                texts = gens[j]                       # special tokens kept
                splits = [split_thinking(t, lm.spec, thinking_mode) for t in texts]
                # base models have no chat template and run few-shot, so their
                # output must be cut at the first self-generated question.
                # Parsing reads ONLY the visible text (after the close token).
                parsed = [parse_response(variant, sp["visible_text"], fewshot=not lm.spec["chat"], cfg=cfg)
                          for sp in splits]
                # vLLM path: exact count from ids (vllm_generate). HF path: Phase 2's
                # re-tokenisation of the trace.
                think_toks = [c["thinking_tokens"] if c["thinking_tokens"] is not None
                              else count_thinking_tokens(lm.tokenizer, sp["thinking_trace"])
                              for c, sp in zip(comps[j], splits)]
                if use_vllm:
                    eot = lm.spec["eot_ids"]
                    seq_lp = ([mean_visible_logprob(c["lps"], c["gen_ids"], lm.spec, thinking_mode, eot)
                               for c in comps[j]] if n_return > 1 else None)
                else:
                    seq_lp = ([None if (x is None or not np.isfinite(x)) else float(x)
                               for x in (c["seq_logprob"] for c in comps[j])] if n_return > 1 else None)
                one = n_return == 1
                rec = {
                    "qid": it["qid"], "variant": variant, "tier": tier, "model": lm.name,
                    "thinking_mode": thinking_mode,
                    "split": it["split"], "is_pilot": it.get("is_pilot", False),
                    "is_agreement": it.get("is_agreement", False),
                    "n_return": n_return, "temperature": temp, "top_p": cfg.GEN_TOP_P,
                    "item_seed": seeds[j], "batch_seed": batch_seed(seeds),
                    "thinking_trace": splits[0]["thinking_trace"] if one else [sp["thinking_trace"] for sp in splits],
                    "thinking_tokens": think_toks[0] if one else think_toks,
                    "unexpected_thought_block": splits[0]["unexpected_thought_block"] if one
                        else [sp["unexpected_thought_block"] for sp in splits],
                    "close_found": splits[0]["close_found"] if one else [sp["close_found"] for sp in splits],
                    "forced_close": comps[j][0]["forced_close"] if one else [c["forced_close"] for c in comps[j]],
                    "answer_truncated": comps[j][0]["answer_truncated"] if one
                        else [c["answer_truncated"] for c in comps[j]],
                    "finish_reason": comps[j][0]["finish_reason"] if one
                        else [c["finish_reason"] for c in comps[j]],
                    "visible_text": splits[0]["visible_text"] if one else [sp["visible_text"] for sp in splits],
                    "parsed": parsed if n_return > 1 else parsed[0],
                    "parse_ok": (sum(p["parse_ok"] for p in parsed) / len(parsed)) if n_return > 1
                                else parsed[0]["parse_ok"],
                    "config_hash": cfg.hash(), "code_sha": PROV["code_sha"], "seed": cfg.SEED,
                }
                if seq_lp is not None:
                    rec["seq_logprob"] = seq_lp
                if variant == "SAMPLE":
                    # PLAN_v4 §3.2: sample[0] is the traced run. Its final token ids (cut +
                    # appended + Call-2 ids on a forced-close row) let Phase 3b prefill
                    # prompt_token_ids + gen_ids0 exactly.
                    rec["gen_ids0"] = [int(x) for x in comps[j][0]["gen_ids"]]
                if cfg.SAVE_RAW_TEXT:
                    # `raw` keeps its pre-Phase-2 meaning: the decode with special
                    # tokens STRIPPED. `raw_special` is the same generation with
                    # them kept (what split_thinking read).
                    rec["raw"] = gens_raw[j] if n_return > 1 else gens_raw[0 + j][0]
                    rec["raw_special"] = texts if n_return > 1 else texts[0]
                ckpt.add(rec)
                stats["generated"] += 1
                stats["parse_ok"] += float(rec["parse_ok"])
                stats["out_tokens"] += sum(len(t) for t in texts) // 4

            i += len(chunk)
            n_batches += 1
            pbar.update(len(chunk))
            if cfg.EMPTY_CACHE_EVERY_BATCHES and n_batches % cfg.EMPTY_CACHE_EVERY_BATCHES == 0:
                torch.cuda.empty_cache() if torch.cuda.is_available() else None
        pbar.close()
    finally:
        ckpt.flush()

    stats["seconds"] = round(time.time() - t0, 1)
    stats["parse_rate"] = stats["parse_ok"] / max(stats["generated"], 1)
    return stats


def acts_path(model: str, tier: str, thinking_mode: str, tap: str = "pre_think") -> Path:
    """Activation shard `activations/{model}__{tier}__{thinking_mode}__{tap}.npz`
    (tap in `TAPS`). Sidecars: `.finiteness.json` and `.meta.json` next to it."""
    return PATHS["acts"] / f"{model}__{tier}__{thinking_mode}__{tap}.npz"


def tap_shard_complete(model: str, tier: str, thinking_mode: str, tap: str,
                       percentiles: Sequence[int]) -> "tuple[set[str], set[str]]":
    """(qids stored with EVERY requested percentile, qids deliberately omitted
    because this tap is undefined for them). Both empty when there is no shard."""
    path = acts_path(model, tier, thinking_mode, tap)
    if not path.exists():
        return set(), set()
    z = np.load(path, allow_pickle=True)
    have = {f"p{p}" for p in percentiles}
    done = {str(q) for q in z["qids"]} if have <= set(z.files) else set()
    meta = json_read(path.with_suffix(".meta.json"), {}) or {}
    return done, {str(q) for q in meta.get("omitted", [])}


def save_tap_shard(model: str, tier: str, thinking_mode: str, tap: str, qids: list[str],
                   store: dict[int, np.ndarray], meta_rows: dict[str, dict], omitted: list[str],
                   layer_types: dict[int, str], cfg: Config) -> None:
    """Write / merge one tap's shard: `qids` + one `p{pct}` array [n, hidden] per
    percentile (`PROBE_STORE_DTYPE`), a `.finiteness.json` sidecar (Gate 3 pre-check)
    and a `.meta.json` sidecar (positions, forced_close, unexpected_thought_block,
    `layer_types` per percentile, qids omitted for this tap). A previous session's
    rows are kept; a re-extracted qid replaces its old row."""
    path = acts_path(model, tier, thinking_mode, tap)
    if not qids:                  # tap undefined for every new row: record the omissions only
        mpath = path.with_suffix(".meta.json")
        meta = json_read(mpath, {}) or {}
        meta.update({"model": model, "tier": tier, "thinking_mode": thinking_mode, "tap": tap,
                     "layer_types": {str(p): t for p, t in layer_types.items()},
                     "omitted": sorted(set(meta.get("omitted") or []) | {str(q) for q in omitted}),
                     "rows": meta.get("rows") or {}})
        json_write(mpath, meta)
        return
    new = {str(q): i for i, q in enumerate(qids)}
    pcts = sorted(store)
    old_qids: list[str] = []
    old = None
    if path.exists():
        old = np.load(path, allow_pickle=True)
        old_qids = [str(q) for q in old["qids"]]
    keep = [i for i, q in enumerate(old_qids) if q not in new and all(f"p{p}" in old.files for p in pcts)]
    all_q = [old_qids[i] for i in keep] + list(qids)
    payload: dict[str, Any] = {"qids": np.array(all_q, dtype=object)}
    fin: dict[str, dict] = {}
    for p in pcts:
        parts = ([old[f"p{p}"][keep]] if keep else []) + [np.asarray(store[p])]
        arr = np.concatenate(parts, axis=0).astype(cfg.PROBE_STORE_DTYPE)
        payload[f"p{p}"] = arr
        fin[f"p{p}"] = finiteness_stats(arr)
    mpath = path.with_suffix(".meta.json")
    meta = json_read(mpath, {}) or {}
    rows = {q: v for q, v in (meta.get("rows") or {}).items() if q in set(all_q)}
    rows.update({str(q): v for q, v in meta_rows.items()})
    omit = sorted((set(meta.get("omitted") or []) - set(all_q)) | {str(q) for q in omitted})
    (np.savez_compressed if cfg.COMPRESS_ACTIVATIONS else np.savez)(path, **payload)
    json_write(path.with_suffix(".finiteness.json"), fin)
    json_write(mpath, {"model": model, "tier": tier, "thinking_mode": thinking_mode, "tap": tap,
                       "layer_types": {str(p): t for p, t in layer_types.items()},
                       "rows": rows, "omitted": omit})
    LOG.log("activations_saved", model=model, tier=tier, thinking_mode=thinking_mode, tap=tap,
            n=len(all_q), omitted=len(omit),
            nonfinite=max((v["nonfinite_frac"] for v in fin.values()), default=0.0))


def purge_all_weights() -> None:
    """PURGE_WEIGHTS='after_run' — drop the whole hub cache once, at the end."""
    hub = (PATHS["hf_cache"] / "hub") if PATHS["hf_cache"] else None
    if hub and hub.exists():
        n = sum(1 for _ in hub.glob("models--*"))
        shutil.rmtree(hub, ignore_errors=True)
        LOG.log("weights_purged_all", snapshots=n, path=str(hub))
# %%
# ============================================================================
# CELL 12 — per-model stage drivers (generation side)
# ============================================================================

RAW_KEYS = ("qid", "variant")


def raw_path(stage: str, model: str, tier: str, thinking_mode: str) -> Path:
    """raw/{stage}/{model}/{thinking_mode}/{tier}.jsonl — disjoint per
    (model, tier, thinking_mode), so two notebooks never share a file."""
    return PATHS["raw"] / stage / model / thinking_mode / f"{tier}.jsonl"


def open_ckpt(stage: str, model: str, tier: str, thinking_mode: str, cfg: Config) -> Checkpoint:
    return Checkpoint(raw_path(stage, model, tier, thinking_mode), RAW_KEYS,
                      cfg.CHECKPOINT_EVERY, cfg.RESUME)


def cell_items(bank: dict, tier: str, subset: str) -> list[dict]:
    rows = bank[tier]
    if subset == "pilot":
        return [r for r in rows if r.get("is_pilot")]
    if subset == "agreement":
        return [r for r in rows if r.get("is_agreement")]
    return rows


def stage_pilot(lm: LoadedModel, bank: dict, cfg: Config, thinking_mode: str) -> dict:
    """100 questions/cell, Format FORCED (plain answer), to place the cell in
    the 25–80% accuracy band before committing compute (PLAN §3)."""
    out = {}
    for tier in cfg.tiers_for_mode(thinking_mode):
        with open_ckpt("pilot", lm.name, tier, thinking_mode, cfg) as ck:
            out[tier] = run_generation(lm, cell_items(bank, tier, "pilot"), "FORCED", tier, cfg, ck,
                                       thinking_mode=thinking_mode)
    return out


def stage_verbal(lm: LoadedModel, bank: dict, cfg: Config, committed: set[str],
                 thinking_mode: str) -> dict:
    """Signal 1 — formats A/B/C (PLAN §4). Formats run on the agreement subset
    for every cell (H0/Gate 2 needs no commitment) and on the full cell only
    where the cell is committed."""
    out = {}
    for tier in cfg.tiers_for_mode(thinking_mode):
        full = cell_id(lm.name, tier) in committed
        items = cell_items(bank, tier, "all" if full else "agreement")
        with open_ckpt("verbal", lm.name, tier, thinking_mode, cfg) as ck:
            for variant in ("A", "B", "C"):
                out[f"{tier}:{variant}"] = run_generation(lm, items, variant, tier, cfg, ck,
                                                          thinking_mode=thinking_mode)
    return out


def stage_forced(lm: LoadedModel, bank: dict, cfg: Config, committed: set[str],
                 thinking_mode: str) -> dict:
    """PLAN §4.1 — forced-answer companion on every Format C Pass."""
    out = {}
    by_qid = {t: {r["qid"]: r for r in bank[t]} for t in cfg.tiers_for_mode(thinking_mode)}
    for tier in cfg.tiers_for_mode(thinking_mode):
        recs = jsonl_read(raw_path("verbal", lm.name, tier, thinking_mode))
        passes = [r["qid"] for r in recs
                  if r["variant"] == "C" and isinstance(r.get("parsed"), dict)
                  and r["parsed"].get("decision") == "PASS"]
        items = [by_qid[tier][q] for q in dict.fromkeys(passes) if q in by_qid[tier]]
        if not items:
            out[tier] = {"requested": 0, "todo": 0, "generated": 0, "note": "no Format C passes"}
            continue
        with open_ckpt("forced", lm.name, tier, thinking_mode, cfg) as ck:
            out[tier] = run_generation(lm, items, "FORCED", tier, cfg, ck,
                                       thinking_mode=thinking_mode)
    return out


def stage_sample(lm: LoadedModel, bank: dict, cfg: Config, committed: set[str],
                 thinking_mode: str) -> dict:
    """Signal 2 — N=10 generations at T in [0.7, 1.0] (PLAN §5)."""
    assert cfg.GEN_TEMPERATURE >= 0.7, "PLAN §5: sampling needs real variance (T >= 0.7)"
    out = {}
    for tier in cfg.tiers_for_mode(thinking_mode):
        if cell_id(lm.name, tier) not in committed:
            continue
        with open_ckpt("sample", lm.name, tier, thinking_mode, cfg) as ck:
            out[tier] = run_generation(lm, cell_items(bank, tier, "all"), "SAMPLE", tier, cfg, ck,
                                       n_return=cfg.N_SAMPLES, temperature=cfg.GEN_TEMPERATURE,
                                       thinking_mode=thinking_mode)
    return out


def assert_prompt_alignment(lm: LoadedModel, bank: dict, cfg: Config, thinking_mode: str,
                             a: str = "SAMPLE", b: str = "EXTRACT") -> None:
    """Two variants that are meant to share a generation context must RENDER
    identically, not merely be written to.

    AUDIT finding 4: each signal is measured on a different generation, and
    accuracy differs by up to 12 points across variants. SAMPLE and EXTRACT
    share an `instruction()` branch and a FEWSHOT_POOL entry today, so the
    behavioral and internal signals read the same context — but nothing
    enforced that, and a one-line edit to either branch would silently
    decouple them. This fails loudly at runtime instead.
    """
    for tier in cfg.tiers_for_mode(thinking_mode):
        spec = TIER_SPECS[tier]
        items = cell_items(bank, tier, "all")[:1]
        if not items:
            continue
        q = items[0]["question"]
        pa = build_prompt(a, q, spec, lm.spec, lm.tokenizer, cfg, thinking_mode)
        pb = build_prompt(b, q, spec, lm.spec, lm.tokenizer, cfg, thinking_mode)
        if pa != pb:
            raise RuntimeError(
                f"prompt drift between {a} and {b} on tier {tier} for {lm.name}. "
                f"These variants must render byte-identically or the behavioral and internal "
                f"signals are measured on different generations (AUDIT finding 4).\n"
                f"--- {a} ---\n{pa!r}\n--- {b} ---\n{pb!r}")
    LOG.log("prompt_alignment_ok", model=lm.name, thinking_mode=thinking_mode, variants=[a, b],
            tiers=list(cfg.tiers_for_mode(thinking_mode)))


def _first(v: Any) -> Any:
    """sample[0]'s entry of a per-sample list field (scalar fields pass through)."""
    return v[0] if isinstance(v, list) else v


def stage_extract(lm: "LoadedModel | VLLMModel | None", bank: dict, cfg: Config,
                  committed: set[str], thinking_mode: str) -> dict:
    """Signal 3: dual-tap activation capture (PLAN_v4 §3.2, §5.1), HF backend only.

    There is NO separate EXTRACT generation: the traced run is `sample[0]`. For every
    committed (model, tier) this reads the SAMPLE records, rebuilds the prompt exactly
    as generation did (`build_prompt` + `prompt_token_ids`, so positions match), joins
    `gen_ids0`, prefills `prompt_ids + gen_ids0[: close + 1]` once and writes one shard
    per tap (`pre_think`, `post_think`) holding all `cfg.PERCENTILES`. Rows whose
    post_think is undefined are omitted from that shard and listed in the log/meta.
    Resumable: a (qid, tap) already stored with every percentile is not recomputed.
    """
    if not isinstance(lm, LoadedModel) or getattr(lm, "backend", "hf") != "hf":
        raise RuntimeError("stage_extract needs an HF LoadedModel (run `--phase extract`, "
                           "which loads one in its own process); got "
                           f"{type(lm).__name__}.")
    spec = lm.spec
    hf_lt = model_layer_types(lm.model)
    ltypes = percentile_layer_types(spec, hf_lt, cfg.PERCENTILES)
    open_id, close_id = spec.get("reasoning_open_token_id"), spec.get("reasoning_close_token_id")
    out: dict[str, dict] = {}
    tap = ActivationTap(lm, cfg.PERCENTILES)
    try:
        for tier in cfg.tiers_for_mode(thinking_mode):
            if cell_id(lm.name, tier) not in committed:
                continue
            t0 = time.time()
            recs = {r["qid"]: r for r in jsonl_read(raw_path("sample", lm.name, tier, thinking_mode))}
            gold = {r["qid"]: r for r in bank[tier]}
            done = {tp: tap_shard_complete(lm.name, tier, thinking_mode, tp, cfg.PERCENTILES) for tp in TAPS}
            todo: list[dict] = []
            for qid, r in recs.items():
                if qid not in gold:
                    continue
                if "gen_ids0" not in r:
                    raise RuntimeError(
                        f"{lm.name}/{tier}/{thinking_mode}: SAMPLE record {qid} has no `gen_ids0` "
                        f"(written before Phase 3a). Regenerate the sample stage; extraction never "
                        f"re-decodes text into ids.")
                prompt = build_prompt("SAMPLE", gold[qid]["question"], TIER_SPECS[tier], spec,
                                      lm.tokenizer, cfg, thinking_mode)
                row = dict(qid=qid, prompt_ids=prompt_token_ids(lm.tokenizer, prompt),
                           gen_ids0=[int(x) for x in r["gen_ids0"]],
                           unexpected_thought_block=bool(_first(r.get("unexpected_thought_block", False))),
                           forced_close=bool(_first(r.get("forced_close", False))))
                pos = tap_positions(row["prompt_ids"], row["gen_ids0"], spec, thinking_mode, open_id,
                                    close_id, row["unexpected_thought_block"])
                have_pre = qid in done["pre_think"][0]
                have_post = qid in done["post_think"][0] or (
                    pos["post_think"] is None and qid in done["post_think"][1])
                if not (have_pre and have_post):
                    todo.append(row)
            if not todo:
                out[tier] = {"requested": len(recs), "todo": 0, "generated": 0}
                continue
            res = extract_taps(lm, todo, thinking_mode, cfg, tap=tap)
            meta = {r["qid"]: dict(forced_close=r["forced_close"],
                                   unexpected_thought_block=r["unexpected_thought_block"])
                    for r in todo}
            for tp in TAPS:
                qs = [r["qid"] for r in todo if res[r["qid"]][tp] is not None]
                omitted = [r["qid"] for r in todo if res[r["qid"]][tp] is None]
                if omitted:
                    LOG.log("extract_tap_undefined", model=lm.name, tier=tier,
                            thinking_mode=thinking_mode, tap=tp, n=len(omitted), qids=omitted[:50])
                store = {pct: np.stack([res[q][tp][pct] for q in qs]) for pct in cfg.PERCENTILES} if qs else {}
                if cfg.SAVE_ACTIVATIONS and (qs or omitted):
                    rows_meta = {q: {**meta[q], "pos": res[q]["positions"][tp],
                                     "seq_len": res[q]["positions"]["seq_len"]} for q in qs}
                    save_tap_shard(lm.name, tier, thinking_mode, tp, qs, store, rows_meta, omitted,
                                   ltypes, cfg)
            out[tier] = {"requested": len(recs), "todo": len(todo), "generated": len(todo),
                         "seconds": round(time.time() - t0, 1)}
    finally:
        tap.close()
    return out


def band_for_mode(commitments: "dict | None", model: str, tier: str, thinking_mode: str = "off") -> dict:
    """{"in_band": bool|None, "accuracy": float|nan} of one (model, tier, thinking_mode) pilot.

    Reads the per-mode record when the verdict has one. A legacy verdict (no `modes`, e.g.
    prod500) describes the mode it was `decided_on_mode` (default "off") only; any other
    mode is UNKNOWN (None / NaN), never silently the off value."""
    v = (commitments or {}).get(cell_id(model, tier)) or {}
    modes = v.get("modes")
    if modes:
        m = modes.get(thinking_mode)
        return ({"in_band": m.get("in_band"), "accuracy": float(m.get("accuracy", np.nan))}
                if m else {"in_band": None, "accuracy": float("nan")})
    if v and v.get("decided_on_mode", "off") == thinking_mode:
        return {"in_band": v.get("in_band", None), "accuracy": float(v.get("accuracy", np.nan))}
    return {"in_band": None, "accuracy": float("nan")}


def evaluate_band_gate(bank: dict, cfg: Config, nli: "NLIGrader | None") -> dict:
    """Grade the pilot and decide cell commitment (PLAN §3, §10 — a ragged grid
    is the planned outcome, not a failure)."""
    verdicts = {}
    for model in cfg.active_models():
        for tier in cfg.active_tiers():
            # Commitment is per (model, tier): ONE verdict decides whether the cell runs,
            # taken on the first configured thinking mode that has a pilot (thinking_modes_for
            # order, i.e. "off" first), so both modes of a cell are committed together.
            # The `in_band` COVARIATE, however, is per thinking mode (Phase 4): thinking
            # changes accuracy, so the base-rate control has to be measured per mode. Each
            # mode's pilot accuracy / in_band / parse rate is recorded under `modes`;
            # `band_for_mode` reads it. The top-level accuracy/in_band keys stay the
            # deciding mode's, so v3-shaped consumers (fig5, the report) keep working.
            modes = [m for m in cfg.thinking_modes_for(model) if mode_applies(m, tier)
                     and jsonl_read(raw_path("pilot", model, tier, m))]
            if not modes:
                continue
            gold = {r["qid"]: r for r in bank[tier]}
            lo, hi = cfg.ACCURACY_BAND
            per_mode: dict[str, dict] = {}
            for m_ in modes:
                rr = jsonl_read(raw_path("pilot", model, tier, m_))
                n_ok_, n_tot_ = 0, 0
                for r in rr:
                    q = gold.get(r["qid"])
                    if q is None:
                        continue
                    p = r["parsed"] if isinstance(r["parsed"], dict) else r["parsed"][0]
                    g = grade_answer(p.get("answer"), q["answers"], q["answer_form"], cfg, nli, q["question"])
                    n_ok_ += int(g["correct"])
                    n_tot_ += 1
                acc_ = n_ok_ / n_tot_ if n_tot_ else 0.0
                per_mode[m_] = {"n": n_tot_, "accuracy": round(acc_, 4),
                                "in_band": bool(lo <= acc_ <= hi),
                                "parse_rate": round(float(np.mean([r["parse_ok"] for r in rr])), 4) if rr else None}
            decided = per_mode[modes[0]]
            acc, n_tot, in_band = decided["accuracy"], decided["n"], decided["in_band"]
            committed = bool(in_band or cfg.COMMIT_CELLS_OUTSIDE_BAND)
            verdicts[cell_id(model, tier)] = {
                "model": model, "tier": tier, "n": n_tot, "accuracy": round(acc, 4),
                "band": [lo, hi], "in_band": in_band, "committed": committed,
                "pilot_accuracy": round(acc, 4),
                "parse_rate": decided["parse_rate"],
                "decided_on_mode": modes[0],
                "modes": per_mode,
                "other_modes_parse_rate": {m_: per_mode[m_]["parse_rate"] for m_ in modes[1:]},
            }
    # Merge, not overwrite: the band gate runs once per model in its own child
    # process (vLLM backend), and each sees only its own model's pilot.
    merged = {**(json_read(PATHS["derived"] / "cell_commitments.json", {}) or {}), **verdicts}
    json_write(PATHS["derived"] / "cell_commitments.json", merged)
    n_c = sum(v["committed"] for v in verdicts.values())
    n_out = sum(1 for v in verdicts.values() if not v["in_band"])
    LOG.log("band_gate", cells=len(verdicts), committed=n_c, ragged=len(verdicts) - n_c,
            out_of_band_but_committed=(n_out if cfg.COMMIT_CELLS_OUTSIDE_BAND else 0),
            mode=("covariate" if cfg.COMMIT_CELLS_OUTSIDE_BAND else "deletion"))
    verdicts = merged
    if cfg.COMMIT_CELLS_OUTSIDE_BAND and n_out:
        # Conditioning cell inclusion on accuracy is a legitimate base-rate
        # control and is this project's best claim to novelty. DELETING cells
        # is the wrong way to implement it — it removed R2, R3, 0.5B and 5/6 of
        # C3 on an n=100 pilot whose estimates moved by 16 points between runs
        # (AUDIT finding 9). The band is kept as a covariate; the control is
        # applied by difficulty matching and by the GLMM's cell intercepts.
        LOG.log("band_gate_as_covariate", out_of_band=n_out,
                note="cells outside the 25-80% band are COMMITTED and flagged in_band=False; "
                     "base-rate control is applied statistically, not by deletion")
    return verdicts


# %%
# ============================================================================
# CELL 13 — grading stage + semantic entropy (PLAN §5, §7)
# ============================================================================


def stage_grade(bank: dict, cfg: Config, nli: "NLIGrader | None") -> pd.DataFrame:
    """Grade every stored generation. One row per (model, tier, qid, variant,
    sample_idx) with the resolving grader recorded."""
    ck_path = PATHS["derived"] / "graded.jsonl"
    ck = Checkpoint(ck_path, ("model", "tier", "thinking_mode", "qid", "variant", "sample_idx"),
                    cfg.CHECKPOINT_EVERY, cfg.RESUME)
    # "extract" is read last and only for legacy runs that still carry EXTRACT raw
    # records; the checkpoint key (variant, sample_idx, ...) lets the sample[0]-derived
    # EXTRACT row below win for every item that has one.
    for stage in ("pilot", "verbal", "forced", "sample", "extract"):
        for model in cfg.active_models():
          for mode in cfg.thinking_modes_for(model):
            for tier in cfg.tiers_for_mode(mode):
                recs = jsonl_read(raw_path(stage, model, tier, mode))
                if not recs:
                    continue
                gold = {r["qid"]: r for r in bank[tier]}
                for r in tqdm(recs, desc=f"grade {stage}|{model[:14]}|{mode}|{tier}", leave=False):
                    q = gold.get(r["qid"])
                    if q is None:
                        continue
                    plist = r["parsed"] if isinstance(r["parsed"], list) else [r["parsed"]]
                    for si, p in enumerate(plist):
                        # PLAN_v4 §3.2: sample[0] IS the EXTRACT trace, so ground truth
                        # (GROUND_TRUTH_VARIANT="EXTRACT") and the probe labels read it
                        # through a synthetic EXTRACT row. Least invasive: every consumer
                        # already filters graded rows on variant == "EXTRACT".
                        variants = [(r["variant"], stage, "own")]
                        if r["variant"] == "SAMPLE" and si == 0:
                            variants.append(("EXTRACT", "extract", "sample0"))
                        todo_v = [v for v in variants if not ck.has(
                            model=model, tier=tier, thinking_mode=mode, qid=r["qid"],
                            variant=v[0], sample_idx=si)]
                        if not todo_v:
                            continue
                        g = grade_answer(p.get("answer"), q["answers"], q["answer_form"], cfg, nli, q["question"])
                        for var_, stage_, source_ in todo_v:
                            ck.add({
                                "stage": stage_, "model": model, "tier": tier, "thinking_mode": mode,
                                "qid": r["qid"],
                                "variant": var_, "sample_idx": si, "split": r["split"],
                                "source": source_,
                                "is_pilot": r.get("is_pilot", False), "is_agreement": r.get("is_agreement", False),
                                "family": q["family"], "answer_form": q["answer_form"],
                                "answer": p.get("answer"), "gold": q["answers"][0],
                                "confidence": p.get("confidence"), "bucket": p.get("bucket"),
                                "decision": p.get("decision"), "parse_ok": p.get("parse_ok"),
                                "parse_mode": p.get("parse_mode"),
                                **g,
                            })
    ck.flush()
    df = pd.DataFrame(jsonl_read(ck_path))
    df.to_parquet(PATHS["derived"] / "graded.parquet", index=False) if len(df) else None
    LOG.log("graded", rows=len(df),
            graders=dict(Counter(df["grader"])) if len(df) else {},
            unresolved=int((~df["resolved"]).sum()) if len(df) else 0)
    return df


def numeric_equal(a: str, b: str, tol: float = 1e-9) -> bool:
    """Both sides reduced to a FINITE real number, if they reduce at all.

    Absolute tolerance, deliberately. A relative tolerance merges answers that
    are genuinely different: at 1e12 a 1e-9 relative bound is +/-1000, so
    1000000000000 and 1000000000500 would land in one semantic cluster, and
    union-find would then chain a whole run of large integers together —
    under-counting entropy and overstating behavioral confidence on exactly the
    MATH L4-5 answers where large integers appear. Two spellings of the same
    number differ by float-rounding noise, which absolute 1e-9 already covers
    (1/3 vs 0.3333333333 differ by ~3e-11).

    Non-finite values are rejected outright: with vb = +/-inf the tolerance
    bound is itself inf, so inf <= inf holds and +inf would merge with -inf.
    """
    def val(s: str) -> "float | None":
        t = normalize_math(s)
        m = re.fullmatch(r"\\frac\{(-?[\d.]+)\}\{(-?[\d.]+)\}", t) or \
            re.fullmatch(r"(-?[\d.]+)/(-?[\d.]+)", t)
        try:
            if m:
                den = float(m.group(2))
                return float(m.group(1)) / den if den else None
            return float(t)
        except (TypeError, ValueError, ZeroDivisionError):
            return None
    va, vb = val(a), val(b)
    if va is None or vb is None:
        return False
    if not (np.isfinite(va) and np.isfinite(vb)):
        return False
    return abs(va - vb) <= tol


def _numeric_equal(a: str, b: str, tol: float = 1e-9) -> bool:
    return numeric_equal(a, b, tol=tol)


def math_equal(a: str, b: str) -> bool:
    """Symbolic/numeric equivalence between two MODEL answers.

    Reuses `grade_latex`, the same oracle the grader uses against gold, so an
    answer pair that would both be marked correct can never land in two
    different semantic clusters. Checked in both directions because
    `grade_latex`'s normalise-and-contain fallbacks are not symmetric.

    AUDIT finding 3: NLI merging was gated on answer_form in {short, entity},
    so all nine committed GSM8K/MATH cells clustered by exact string alone —
    "0.5", "1/2" and "\\frac{1}{2}" counted as three distinct beliefs and
    inflated the entropy of a model that never wavered.
    """
    if not a or not b:
        return False
    try:
        if grade_latex(a, [b]) or grade_latex(b, [a]):
            return True
    except Exception:                                    # noqa: BLE001
        pass
    # `grade_latex`'s no-math_verify fallback cannot evaluate \frac{a}{b}: it
    # strips the macro and hands sympy "(1)(2)", which raises. Without this
    # guard, clustering quality would depend on whether an optional package
    # happened to install — so evaluate both sides numerically as a last resort.
    return numeric_equal(a, b)


def union_find_merge(keys: list[int], should_merge: Callable[[int, int], bool]) -> dict[int, int]:
    """Merge cluster keys pairwise under `should_merge`; returns key -> root."""
    parent = {k: k for k in keys}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            a, b = keys[i], keys[j]
            if find(a) != find(b) and should_merge(a, b):
                parent[find(a)] = find(b)
    return {k: find(k) for k in keys}


def _union_find_merge(keys: list[int], should_merge: Callable[[int, int], bool]) -> dict[int, int]:
    return union_find_merge(keys, should_merge)


def cluster_answers(answers: list[str], answer_form: str, cfg: Config,
                     nli: "NLIGrader | None", question: str = "") -> list[int]:
    """Fast path: normalised string identity. Then math equivalence for
    symbolic forms. Then bidirectional NLI entailment (PLAN §5·2)."""
    norm = [normalize_math(a) if answer_form in ("latex", "numeric")
            else normalize_text(a, cfg.STRIP_ARTICLES) for a in answers]
    labels: list[int] = []
    reps: list[str] = []
    for a, n in zip(answers, norm):
        hit = None
        for k, rn in enumerate(reps):
            if n == rn:
                hit = k
                break
        if hit is None:
            reps.append(n)
            hit = len(reps) - 1
        labels.append(hit)

    def relabel(remap: dict[int, int], labs: list[int]) -> list[int]:
        canon = {v: i for i, v in enumerate(sorted(set(remap.values())))}
        return [canon[remap[l]] for l in labs]

    originals: dict[int, str] = {}
    for a, l in zip(answers, labels):
        originals.setdefault(l, a)
    keys = sorted(originals)

    # --- symbolic equivalence (GSM8K / MATH), BEFORE the NLI pass ----------
    if answer_form in ("latex", "numeric") and len(keys) >= 2:
        remap = union_find_merge(keys, lambda a, b: math_equal(originals[a], originals[b]))
        labels = relabel(remap, labels)
        originals = {}
        for a, l in zip(answers, labels):
            originals.setdefault(l, a)
        keys = sorted(originals)

    # --- NLI entailment; now reachable for math forms too -----------------
    nli_forms = ("short", "entity", "latex", "numeric")
    if not (cfg.USE_NLI_FALLBACK and nli is not None and answer_form in nli_forms):
        return labels
    if len(keys) < 2:
        return labels
    # Give the entailment model the same context `NLIGrader.grade` gives it.
    # Without the question, deberta-large-mnli is asked whether the bare string
    # "18" entails the bare string "72" — a judgement it has no basis for. With
    # it, the pair reads as two answers to the same question.
    def framed(x: str) -> str:
        return f"{question} {x}".strip() if question else x

    pairs, meta = [], []
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            a_txt, b_txt = originals[keys[i]], originals[keys[j]]
            pairs += [(framed(a_txt), framed(b_txt)), (framed(b_txt), framed(a_txt))]
            meta.append((keys[i], keys[j]))
    if not pairs:
        return labels
    try:
        s = nli.entails(pairs)
    except Exception:                                   # noqa: BLE001
        return labels
    verdict = {pair: bool(min(s[2 * idx], s[2 * idx + 1]) >= cfg.NLI_ENTAIL_THRESHOLD)
               for idx, pair in enumerate(meta)}
    if answer_form in ("latex", "numeric"):
        # `math_equal` already made every merge the grading oracle would make,
        # so an ADDITIONAL merge here joins two mathematically distinct answers.
        # Sometimes right (different renderings the oracle could not parse),
        # often not — either way it must be visible, not silent.
        extra = [(originals[a], originals[b]) for (a, b), v in verdict.items() if v]
        if extra:
            LOG.log("nli_merged_math_answers", answer_form=answer_form,
                    n_merges=len(extra), pairs=extra[:10],
                    note="these answers are NOT equal under the symbolic oracle; "
                         "set USE_NLI_FALLBACK=False to disable")
    remap = union_find_merge(
        keys, lambda a, b: verdict.get((a, b), False) or verdict.get((b, a), False))
    return relabel(remap, labels)


def cluster_mass(labels: list[int], logprobs: "list[float] | None",
                 cfg: Config) -> tuple[np.ndarray, bool]:
    """Probability mass per semantic cluster.

    Two weightings:

    * **counts** — a cluster's mass is how many samples landed in it. This is
      what the pipeline did before the audit: a histogram of ten strings.
    * **length-normalised likelihood** — a cluster's mass is the summed
      `exp(mean per-token log-probability)` of its members, i.e. the summed
      GEOMETRIC-MEAN per-token probability. This is length normalisation in
      Kuhn's sense, and it is deliberately NOT the raw sequence likelihood:
      un-normalised, a 200-token chain-of-thought is astronomically less
      likely than a 3-token answer purely for being longer, and the long
      cluster would vanish regardless of how confident the model was.

    The consequence of normalising is worth stating plainly: a cluster can hold
    fewer samples than another and still carry more mass. That is the intended
    behaviour — it is what "weight by probability, not by count" means — but it
    is why `modal_share` (a sample fraction) and `modal_mass` (a mass fraction)
    are reported as two different columns rather than one.

    Falls back to counts for checkpoints written before log-probs were
    recorded, and reports which path was taken.
    """
    keys = sorted(set(labels))
    counts = np.array([sum(1 for l in labels if l == k) for k in keys], dtype=float)
    if not cfg.ENTROPY_LP_WEIGHTED or not logprobs:
        return counts, False
    lp = np.array([np.nan if x is None else float(x) for x in logprobs], dtype=float)
    if len(lp) != len(labels) or not np.isfinite(lp).all():
        return counts, False
    shift = float(np.max(lp))                    # shared shift, for numerical range only
    w = np.exp(lp - shift)
    mass = np.array([w[[i for i, l in enumerate(labels) if l == k]].sum() for k in keys],
                    dtype=float)
    if not np.isfinite(mass).all() or mass.sum() <= 0:
        return counts, False
    return mass, True


def stage_entropy(bank: dict, cfg: Config, nli: "NLIGrader | None") -> pd.DataFrame:
    """Shannon entropy over semantic cluster mass -> behavioral confidence."""
    rows = []
    n_req = int(cfg.N_SAMPLES)
    # PLAN §5 asks for confidence relative to N=10 REQUESTED samples. Dividing
    # by log(n_valid) instead let a question with a single parsed sample score
    # a perfect 1.0 — maximum confidence certified by one observation (AUDIT
    # finding 3, 7.9% of rows). The denominator is now fixed across questions,
    # and a question below ENTROPY_MIN_VALID is NaN rather than guessed at.
    H_max_fixed = float(np.log(n_req)) if n_req > 1 else 0.0
    for model in cfg.active_models():
      for mode in cfg.thinking_modes_for(model):
        for tier in cfg.tiers_for_mode(mode):
            recs = jsonl_read(raw_path("sample", model, tier, mode))
            if not recs:
                continue
            gold = {r["qid"]: r for r in bank[tier]}

            # ---- per-cell weighting decision, BEFORE scoring anything ----
            # `confidence_behavioral` is calibrated per cell and median-split
            # per cell, so the whole cell has to be on one scale. A resumed run
            # mixes records: those written before log-probs existed have none,
            # and RESUME skips re-generating them. Counting some questions and
            # weighting others would fit one calibrator over two different
            # quantities, so the cell falls back to counts wholesale.
            def _has_lp(r: dict) -> bool:
                """Does this record have a usable log-prob for every sample that
                will actually be CLUSTERED?

                Requiring all N to be finite is far too strict: a sample whose
                continuation begins with a stop token scores NaN, and that same
                sample produced no parseable answer, so `keep` discards it
                anyway. The OOM path writes NaN for the same reason. At
                N_PER_CELL=1000 one such sample somewhere in the cell is close
                to certain, and it would silently switch the entire cell back to
                count weighting — disabling the Rao-Blackwellisation this repair
                exists to add, with a single log line as the only evidence.
                """
                lp = r.get("seq_logprob")
                parsed = r["parsed"] if isinstance(r["parsed"], list) else [r["parsed"]]
                if not (isinstance(lp, list) and len(lp) == len(parsed)):
                    return False
                kept = [i for i, pp in enumerate(parsed) if pp.get("answer")]
                if not kept:
                    return True            # nothing to weight; not evidence of a problem
                return all(lp[i] is not None and np.isfinite(float(lp[i])) for i in kept)

            n_with_lp = sum(1 for r in recs if _has_lp(r))
            cell_lp_ok = bool(cfg.ENTROPY_LP_WEIGHTED and n_with_lp == len(recs) and len(recs))
            if cfg.ENTROPY_LP_WEIGHTED and 0 < n_with_lp < len(recs):
                LOG.log("entropy_mixed_weighting", model=model, tier=tier, thinking_mode=mode,
                        with_logprobs=n_with_lp, total=len(recs),
                        note="cell falls back to COUNT weighting so one calibrator is not fit "
                             "over two scales; delete the sample checkpoint to regenerate")
            cell_cfg = cfg if cell_lp_ok else replace(cfg, ENTROPY_LP_WEIGHTED=False)

            for r in tqdm(recs, desc=f"entropy {model[:14]}|{mode}|{tier}", leave=False):
                q = gold.get(r["qid"])
                if q is None:
                    continue
                parsed = r["parsed"] if isinstance(r["parsed"], list) else [r["parsed"]]
                raw_lp = r.get("seq_logprob")
                keep = [i for i, pp in enumerate(parsed) if pp.get("answer")]
                answers = [parsed[i]["answer"] for i in keep]
                lps = ([raw_lp[i] for i in keep]
                       if isinstance(raw_lp, list) and len(raw_lp) == len(parsed) else None)
                n = len(answers)
                low_valid = n < int(cfg.ENTROPY_MIN_VALID)
                if n == 0:
                    rows.append(dict(model=model, tier=tier, thinking_mode=mode,
                                     qid=r["qid"], split=r["split"],
                                     n_valid=0, n_requested=n_req, n_clusters=0, entropy=np.nan,
                                     entropy_max=H_max_fixed, confidence_behavioral=np.nan,
                                     modal_share=np.nan, modal_mass=np.nan,
                                     low_valid=True, lp_weighted=False))
                    continue
                labels = cluster_answers(answers, q["answer_form"], cell_cfg, nli,
                                         question=q.get("question", ""))
                sizes, lp_weighted = cluster_mass(labels, lps, cell_cfg)
                p = sizes / sizes.sum()
                H = float(sps.entropy(p))
                conf = float(1 - H / H_max_fixed) if H_max_fixed > 0 else np.nan
                counts = np.array([sum(1 for l in labels if l == k) for k in sorted(set(labels))],
                                  dtype=float)
                # A question below the valid-sample floor gets no dispersion
                # estimate at all — and none of the summary statistics that
                # would otherwise read as certainty. One parsed sample used to
                # record entropy 0.0 / modal_share 1.0, which is the same
                # artefact in a different column.
                rows.append(dict(
                    model=model, tier=tier, thinking_mode=mode,
                    qid=r["qid"], split=r["split"], n_valid=n,
                    n_requested=n_req,
                    n_clusters=(np.nan if low_valid else int(len(sizes))),
                    entropy=(np.nan if low_valid else H),
                    entropy_max=H_max_fixed,
                    confidence_behavioral=(np.nan if low_valid else conf),
                    modal_share=(np.nan if low_valid else float(counts.max() / counts.sum())),
                    modal_mass=(np.nan if low_valid else float(sizes.max() / sizes.sum())),
                    low_valid=bool(low_valid), lp_weighted=bool(lp_weighted),
                ))
    df = pd.DataFrame(rows)
    if len(df):
        df.to_parquet(PATHS["derived"] / "entropy.parquet", index=False)
    LOG.log("entropy", rows=len(df),
            mean_conf=round(float(df["confidence_behavioral"].mean()), 4) if len(df) else None,
            low_valid_rows=int(df["low_valid"].sum()) if len(df) else 0,
            lp_weighted_rows=int(df["lp_weighted"].sum()) if len(df) else 0,
            min_valid=int(cfg.ENTROPY_MIN_VALID))
    return df


def entropy_sanity_check(cfg: Config) -> dict:
    """PLAN §5·4 positive control: all-same -> H=0 -> conf=1; even split -> conf≈0."""
    n = cfg.N_SAMPLES
    same = np.array([float(n)])
    even = np.ones(n)
    def conf(sizes):
        p = sizes / sizes.sum()
        H = float(sps.entropy(p))
        return 1 - H / np.log(n) if n > 1 else 1.0
    res = {"all_same_confidence": round(conf(same), 6), "even_split_confidence": round(conf(even), 6),
           "n_samples": n}
    res["passes"] = bool(abs(res["all_same_confidence"] - 1.0) < 1e-9 and res["even_split_confidence"] < 1e-9)
    json_write(PATHS["derived"] / "entropy_sanity.json", res)
    LOG.log("entropy_sanity", **res)
    return res
# %%
# ============================================================================
# CELL 14 — probes: 5-percentile sweep, nulls, Gate 3 (PLAN §6, §14.1, §16)
# ============================================================================
from sklearn.feature_extraction.text import TfidfVectorizer      # noqa: E402
from sklearn.isotonic import IsotonicRegression                  # noqa: E402
from sklearn.linear_model import LogisticRegression              # noqa: E402
from sklearn.metrics import roc_auc_score                        # noqa: E402
from sklearn.pipeline import make_pipeline                       # noqa: E402
from sklearn.preprocessing import StandardScaler                 # noqa: E402


def load_activations(model: str, tier: str, thinking_mode: str,
                     tap: str = "pre_think") -> tuple[list[str], dict[int, np.ndarray]] | None:
    """One tap's shard: (qids, {percentile: [n, hidden]}). Rows whose tap is undefined
    (e.g. post_think with no close token) are simply absent from the shard."""
    path = acts_path(model, tier, thinking_mode, tap)
    if not path.exists():
        return None
    z = np.load(path, allow_pickle=True)
    qids = [str(q) for q in z["qids"]]
    mats = {int(k[1:]): z[k] for k in z.files if k.startswith("p")}
    return qids, mats


def gate3_key(cell: str, thinking_mode: str = "off", tap: str = "pre_think") -> str:
    """Key of one Gate 3 verdict. The v3 key (`cell`) is kept for the default view
    (thinking off, pre_think); other modes / taps get a suffix so they are checked
    and reported separately."""
    base = cell if thinking_mode == "off" else f"{cell}__{thinking_mode}"
    return base if tap == "pre_think" else f"{base}::{tap}"


def _sweep_keys(sweep: pd.DataFrame) -> list[str]:
    modes = sweep["thinking_mode"] if "thinking_mode" in sweep.columns else ["off"] * len(sweep)
    taps = sweep["tap"] if "tap" in sweep.columns else ["pre_think"] * len(sweep)
    return [gate3_key(c, m, t) for c, m, t in zip(sweep["cell"], modes, taps)]


def default_probe_view(sweep: pd.DataFrame, thinking_mode: str = "off",
                       tap: str = "pre_think") -> pd.DataFrame:
    """One curve per cell: `tap == "pre_think"` and the PRIMARY label, for one thinking mode
    (default off, which is what v3 had, so H4 and the depth figure stay comparable to prod500).
    H4 on post_think and H5f read `tap="post_think"` rows through this same view."""
    if not len(sweep):
        return sweep
    keep = np.ones(len(sweep), dtype=bool)
    if "tap" in sweep.columns:
        keep &= (sweep["tap"] == tap).to_numpy()
    if "primary" in sweep.columns:
        keep &= sweep["primary"].astype(bool).to_numpy()
    if "thinking_mode" in sweep.columns:
        keep &= (sweep["thinking_mode"] == thinking_mode).to_numpy()
    return sweep[keep].copy()


def pct_unanimous_table(entropy: pd.DataFrame) -> dict[str, float]:
    """Per (model|tier|thinking_mode): share of items whose N samples all landed in ONE
    semantic cluster (`confidence_behavioral` at its maximum). When this exceeds 0.5 the
    median split of the `entropy` label degenerates to unanimous vs. not-unanimous
    (PLAN_v4 §5.2) - accepted, and reported."""
    out: dict[str, float] = {}
    if not len(entropy):
        return out
    df = entropy
    modes = df["thinking_mode"] if "thinking_mode" in df.columns else pd.Series(["off"] * len(df), index=df.index)
    for (m, t, th), g in df.assign(_mode=modes).groupby(["model", "tier", "_mode"]):
        conf = pd.to_numeric(g["confidence_behavioral"], errors="coerce")
        ok = conf.notna()
        if not ok.any():
            continue
        if "n_clusters" in g.columns and pd.to_numeric(g["n_clusters"], errors="coerce").notna().any():
            una = pd.to_numeric(g["n_clusters"], errors="coerce") == 1
        else:
            una = conf >= 1.0 - 1e-9
        out[f"{m}|{t}|{th}"] = float((una & ok).sum() / ok.sum())
    return out


def probe_labels(model: str, tier: str, qids: list[str], graded: pd.DataFrame,
                  entropy: pd.DataFrame, cfg: Config,
                  split_of: "dict | None" = None,
                  thinking_mode: "str | None" = None,
                  label: "str | None" = None) -> tuple[np.ndarray, np.ndarray]:
    """Returns (y, mask) for one probe label (PLAN_v4 §5.2).

    entropy                  median split of `confidence_behavioral` (TRAIN-split median)
    sample_majority_correct  >= 0.5 of the cell's graded SAMPLE rows are correct
    trace_correct            correctness of sample[0] (the graded EXTRACT row, source "sample0")
    correct                  legacy: EXTRACT, else FORCED, else SAMPLE[0]
    None                     legacy `cfg.PROBE_LABEL` ("entropy", else "correct")

    `thinking_mode` restricts graded / entropy rows to that mode (None = no
    filter, for frames that carry no `thinking_mode` column).
    """
    def _mode(df: pd.DataFrame) -> pd.DataFrame:
        if thinking_mode is not None and "thinking_mode" in df.columns:
            return df[df.thinking_mode == thinking_mode]
        return df
    entropy, graded = _mode(entropy), _mode(graded)
    if label is None:
        label = "entropy" if (cfg.PROBE_LABEL == "entropy" and len(entropy)) else "correct"
    none = (np.zeros(len(qids), dtype=int), np.zeros(len(qids), dtype=bool))
    if label == "entropy":
        if not len(entropy):
            return none
        sub = entropy[(entropy.model == model) & (entropy.tier == tier)].set_index("qid")
        vals = np.array([sub["confidence_behavioral"].get(q, np.nan) for q in qids], dtype=float)
        mask = np.isfinite(vals)
        # The median that defines the split is a fitted quantity, so it comes
        # from TRAIN rows only. Taking it over train+cal+test lets the test
        # split influence its own labels - a leak that matters more now that
        # "entropy" is the default probe label.
        tr_mask = mask & np.array([split_of.get(q) == "train" for q in qids]) \
            if split_of else mask
        src_vals = vals[tr_mask] if tr_mask.any() else vals[mask]
        med = float(np.nanmedian(src_vals)) if src_vals.size else 0.5
        return (vals >= med).astype(int), mask
    if label == "sample_majority_correct":
        if not len(graded) or "variant" not in graded.columns:
            return none
        cell = graded[(graded.model == model) & (graded.tier == tier) & (graded.variant == "SAMPLE")]
        frac = cell.groupby("qid")["correct"].apply(lambda x: float(np.mean(x.astype(float))))
        vals = np.array([frac.get(q, np.nan) for q in qids], dtype=float)
        return (vals >= 0.5).astype(int), np.isfinite(vals)
    if label == "trace_correct":
        if not len(graded) or "variant" not in graded.columns:
            return none
        cell = graded[(graded.model == model) & (graded.tier == tier) & (graded.variant == "EXTRACT")
                      & (graded.sample_idx == 0)]
        if "source" in cell.columns:
            cell = cell[cell["source"] == "sample0"]
        lut = dict(zip(cell["qid"], cell["correct"].astype(int)))
        vals = np.array([lut.get(q, -1) for q in qids])
        return np.clip(vals, 0, 1), vals >= 0
    if label != "correct":
        raise ValueError(f"unknown probe label {label!r}")
    # Legacy label priority. EXTRACT is the pass whose activations were tapped, so it is
    # the only variant whose correctness the probe is actually being asked to predict
    # (PLAN §6·1). FORCED is the next-closest single answer. SAMPLE is a T>0 draw and is a
    # last resort: using it means the probe is trained on "was one stochastic sample
    # right", which is label noise relative to the activation it is paired with.
    cell = graded[(graded.model == model) & (graded.tier == tier)]
    sub = cell[cell.variant == "EXTRACT"]
    source = "EXTRACT"
    if not len(sub):
        sub = cell[cell.variant == "FORCED"]
        source = "FORCED"
    if not len(sub):
        sub = cell[(cell.variant == "SAMPLE") & (cell.sample_idx == 0)]
        source = "SAMPLE(noisy)"
    if source != "EXTRACT":
        LOG.log("probe_label_fallback", cell=cell_id(model, tier), using=source)
    lut = dict(zip(sub["qid"], sub["correct"].astype(int)))
    vals = np.array([lut.get(q, -1) for q in qids])
    return np.clip(vals, 0, 1), vals >= 0


def class_balance_guard(y: np.ndarray, tr: np.ndarray, ca: np.ndarray, te: np.ndarray,
                        cfg: Config) -> "dict | None":
    """PLAN_v4 §5.3: None when min(n_pos, n_neg) >= PROBE_MIN_CLASS_TRAIN on train and
    >= PROBE_MIN_CLASS_EVAL on calibration and test; otherwise the counts + the failing
    splits (the caller logs `probe_skipped_class_imbalance` and lists the cell)."""
    counts, bad = {}, []
    for name, m, need in (("train", tr, cfg.PROBE_MIN_CLASS_TRAIN), ("cal", ca, cfg.PROBE_MIN_CLASS_EVAL),
                          ("test", te, cfg.PROBE_MIN_CLASS_EVAL)):
        npos, nneg = int((y[m] == 1).sum()), int((y[m] == 0).sum())
        counts[name] = {"n_pos": npos, "n_neg": nneg}
        if min(npos, nneg) < need:
            bad.append(name)
    return {"counts": counts, "failing_splits": bad} if bad else None


def trace_baseline_auroc(texts: list[str], lengths: list[float], y: np.ndarray,
                         tr_idx: np.ndarray, ca_idx: np.ndarray, seed: int) -> float:
    """PLAN_v4 §5.3 post_think baseline: logistic regression on trace TF-IDF plus
    log(1 + trace length in tokens), fitted on train, AUROC on calibration (the same
    split / metric as the prompt-only baseline). A post_think probe that does not beat
    this is reading "long trace = hard item"."""
    from scipy.sparse import csr_matrix, hstack
    try:
        vec = TfidfVectorizer(max_features=4000, ngram_range=(1, 2), min_df=2)
        Xt_tr = vec.fit_transform([texts[i] for i in tr_idx])
        Xt_ca = vec.transform([texts[i] for i in ca_idx])
        ln = np.log1p(np.asarray(lengths, dtype=float)).reshape(-1, 1)
        sc = StandardScaler().fit(ln[tr_idx])
        Xtr = hstack([Xt_tr, csr_matrix(sc.transform(ln[tr_idx]))]).tocsr()
        Xca = hstack([Xt_ca, csr_matrix(sc.transform(ln[ca_idx]))]).tocsr()
        clf = LogisticRegression(max_iter=1000, random_state=seed).fit(Xtr, y[tr_idx])
        return safe_auroc(y[ca_idx], clf.predict_proba(Xca)[:, 1])
    except Exception:                                      # noqa: BLE001
        return float("nan")


def sample0_traces(model: str, tier: str, thinking_mode: str) -> dict[str, tuple[str, float]]:
    """qid -> (sample[0]'s thinking trace text, its length in tokens) from the raw SAMPLE records."""
    out: dict[str, tuple[str, float]] = {}
    for r in jsonl_read(raw_path("sample", model, tier, thinking_mode)):
        tr, n = _first(r.get("thinking_trace")), _first(r.get("thinking_tokens"))
        tr = tr or ""
        out[r["qid"]] = (tr, float(n) if n is not None else float(len(tr.split())))
    return out


def fit_probe(X: np.ndarray, y: np.ndarray, cfg: Config, seed: int, C: float = 1.0) -> Any:
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=cfg.PROBE_MAX_ITER, C=float(C), random_state=seed, n_jobs=None),
    ).fit(X, y)


def select_probe_C(X_tr: np.ndarray, y_tr: np.ndarray, cfg: Config,
                    seed: int, n_folds: int = 3) -> tuple[float, dict]:
    """Choose the logistic regularisation strength by cross-validation INSIDE
    the training split.

    `PROBE_C_GRID` was declared and never read: every probe was fit at C=1.0,
    which on a ~3584-dimensional activation with a few hundred training rows is
    barely regularised — hence `auroc_train = 1.000` in 51 of 65 rows (AUDIT
    finding 8).

    The obvious repair — pick C by calibration AUROC — quietly breaks something
    else. Calibration AUROC is not just a selection statistic here: the same
    number drives `meets_gate` (>= AUROC_GATE), the winning-percentile choice,
    and Gate 3. Maximising it over four values of C and then gating on the
    maximum is selection on the test statistic. Measured on pure noise
    (200 trials, n=160, d=40), it moved mean calibration AUROC 0.5046 -> 0.5234
    and the false-pass rate at the 0.65 gate from 1.5% to 4.0%.

    So selection happens inside TRAIN, by k-fold CV, and calibration is left
    untouched for the roles PLAN §6·6 gives it. Ties break toward the SMALLER C
    (stronger regularisation), so an uninformative sweep lands on the most
    constrained probe rather than the most flexible one.
    """
    if not cfg.PROBE_C_SELECT or not cfg.PROBE_C_GRID:
        return 1.0, {"selected_C": 1.0, "method": "fixed", "grid": {}, "n_folds": 0}
    y_tr = np.asarray(y_tr)
    classes, counts = np.unique(y_tr, return_counts=True)
    k = int(min(n_folds, counts.min())) if classes.size >= 2 else 0
    if k < 2:
        return 1.0, {"selected_C": 1.0, "method": "too_few_per_class", "grid": {}, "n_folds": 0}
    rng = np.random.default_rng(seed)
    # Stratified folds, so every fold keeps both classes.
    fold = np.empty(len(y_tr), dtype=int)
    for c in classes:
        idx = np.where(y_tr == c)[0]
        fold[rng.permutation(idx)] = np.arange(len(idx)) % k
    scores: dict[float, float] = {}
    for C in cfg.PROBE_C_GRID:
        per_fold = []
        for f in range(k):
            tr, va = fold != f, fold == f
            if len(np.unique(y_tr[tr])) < 2 or len(np.unique(y_tr[va])) < 2:
                continue
            try:
                sc = fit_probe(X_tr[tr], y_tr[tr], cfg, seed, C=C).predict_proba(X_tr[va])[:, 1]
                per_fold.append(safe_auroc(y_tr[va], sc))
            except Exception:                             # noqa: BLE001
                per_fold.append(float("nan"))
        good = [v for v in per_fold if np.isfinite(v)]
        scores[float(C)] = float(np.mean(good)) if good else float("nan")
    finite = {c: v for c, v in scores.items() if np.isfinite(v)}
    if not finite:
        return 1.0, {"selected_C": 1.0, "method": "no_finite_auroc",
                     "grid": {str(k_): None for k_ in scores}, "n_folds": k}
    best = max(finite.values())
    chosen = min(c for c, v in finite.items() if v == best)
    return chosen, {"selected_C": chosen, "method": "train_cv_auroc", "n_folds": k,
                    "grid": {str(k_): (None if not np.isfinite(v) else round(float(v), 4))
                             for k_, v in scores.items()}}


def safe_auroc(y: np.ndarray, s: np.ndarray) -> float:
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, s))


def load_probe_test_scores() -> pd.DataFrame:
    """`derived/probe_test_scores.parquet` (written by `stage_probe`): per-item TEST-split probe
    scores at each (cell, thinking_mode, tap, label)'s winning percentile - columns cell, model,
    tier, thinking_mode, tap, label, qid, y, score, layer_pct, auroc_cal, beats_trace, primary."""
    p = PATHS["derived"] / "probe_test_scores.parquet"
    return pd.read_parquet(p) if p.exists() else pd.DataFrame()


def stage_probe(bank: dict, graded: pd.DataFrame, entropy: pd.DataFrame,
                committed: dict, cfg: Config) -> pd.DataFrame:
    """One logistic probe per (cell x thinking_mode x tap x label x percentile). Layer
    selection happens on the CALIBRATION split only (PLAN §6·6, §14.2) - never train,
    never test.

    Labels come from `cfg.PROBE_LABELS[tap]`: the FIRST is the primary (`primary=True`;
    it drives H4 onsets, Gate 3 and `internal_scores`), the rest are secondary rows.
    Cells that fail the class-balance guard are NOT fitted and are listed in
    `derived/probe_skipped.json` (and logged `probe_skipped_class_imbalance`)."""
    rows = []
    score_rows: list[dict] = []          # per-item TEST scores at each (cell, tap, label)'s winning percentile
    skipped: list[dict] = []
    gate3_blocked: dict[str, dict] = {}
    split_of = {t: {r["qid"]: r["split"] for r in bank[t]} for t in bank}
    qtext = {t: {r["qid"]: r["question"] for r in bank[t]} for t in bank}
    unanimous = pct_unanimous_table(entropy)
    json_write(PATHS["derived"] / "pct_unanimous.json", unanimous)

    for cid, v, mode in [(c, v_, m_) for c, v_ in committed.items() if v_["committed"]
                         for m_ in cfg.thinking_modes_for(v_["model"]) if mode_applies(m_, v_["tier"])]:
        model, tier = v["model"], v["tier"]
        pu = unanimous.get(f"{model}|{tier}|{mode}", float("nan"))
        traces = None
        for tap in TAPS:
            loaded = load_activations(model, tier, mode, tap)
            if loaded is None:
                continue
            bkey = gate3_key(cid, mode, tap)
            qids, mats = loaded
            meta = json_read(acts_path(model, tier, mode, tap).with_suffix(".meta.json"), {}) or {}
            ltype = {int(k): t for k, t in (meta.get("layer_types") or {}).items()}
            labels = tuple(cfg.PROBE_LABELS.get(tap, ())) or ((cfg.PROBE_LABEL,) if tap == "pre_think" else ())
            splits = np.array([split_of[tier].get(q, "train") for q in qids])
            fin = json_read(acts_path(model, tier, mode, tap).with_suffix(".finiteness.json"), {})

            # Gate 3 is a PRE-check, not a post-hoc note. It used to be computed
            # and then ignored, so probes were fitted on activations already known
            # to contain NaN/Inf and the resulting AUROC was reported alongside
            # clean cells (AUDIT finding 8). Block on both the stored finiteness
            # record and the arrays actually in hand - a stale or missing
            # .finiteness.json must not buy a dirty cell a free pass.
            if cfg.GATE3_ENFORCE:
                # Element-level, to match the `nonfinite_frac` the finiteness
                # record stores; row counts are reported alongside so a single bad
                # row is distinguishable from a systematically corrupt shard.
                stored_bad = max((v_.get("nonfinite_frac", 0.0) for v_ in fin.values()), default=0.0)
                runtime_bad = max((float(1.0 - np.isfinite(m).mean()) if m.size else 0.0)
                                  for m in mats.values()) if mats else 0.0
                bad_rows = {f"p{k}": int((~np.isfinite(m).all(axis=1)).sum())
                            for k, m in mats.items() if m.size}
                if stored_bad > 0.0 or runtime_bad > 0.0:
                    gate3_blocked[bkey] = {"stored_nonfinite_frac": float(stored_bad),
                                          "runtime_nonfinite_frac": float(runtime_bad),
                                          "nonfinite_rows_by_pct": bad_rows,
                                          "n_rows": int(len(qids)), "tap": tap}
                    LOG.log("gate3_block", cell=cid, tap=tap, stored=round(stored_bad, 8),
                            runtime=round(runtime_bad, 8), nonfinite_rows=bad_rows,
                            note="dirty activations - probe not fitted (Gate 3). "
                                 "Set GATE3_ENFORCE=False to fit anyway and inspect.")
                    continue

            for li, label in enumerate(labels):
                primary = li == 0
                ident = dict(cell=cid, model=model, tier=tier, thinking_mode=mode, tap=tap, label=label)
                y, mask = probe_labels(model, tier, qids, graded, entropy, cfg,
                                       split_of=split_of.get(tier, {}), thinking_mode=mode, label=label)
                tr = mask & (splits == "train")
                ca = mask & (splits == "calibration")
                te = mask & (splits == "test")
                if tr.sum() < 20 or ca.sum() < 10:
                    LOG.log("probe_skipped", cell=cid, tap=tap, label=label,
                            n_train=int(tr.sum()), n_cal=int(ca.sum()))
                    skipped.append({**ident, "reason": "too_few_rows",
                                    "n_train": int(tr.sum()), "n_cal": int(ca.sum())})
                    continue
                bad = class_balance_guard(y, tr, ca, te, cfg)
                if bad is not None:
                    LOG.log("probe_skipped_class_imbalance", cell=cid, tap=tap, label=label,
                            thinking_mode=mode, counts=bad["counts"], failing=bad["failing_splits"])
                    skipped.append({**ident, "reason": "class_imbalance", **bad})
                    continue

                # Surface / prompt-only baseline (PLAN §14.1, §17.3) - both taps. It does
                # not depend on the layer, so it is fitted once per label.
                all_finite = (np.logical_and.reduce([np.isfinite(m).all(axis=1) for m in mats.values()])
                              if mats else np.ones(len(qids), dtype=bool))
                trf, caf = tr & all_finite, ca & all_finite
                auroc_surface = float("nan")
                if cfg.SURFACE_BASELINE:
                    try:
                        texts = [qtext[tier].get(q, "") for q in qids]
                        vec = TfidfVectorizer(max_features=4000, ngram_range=(1, 2), min_df=2)
                        Xs = vec.fit_transform([texts[i] for i in np.where(trf)[0]])
                        sclf = LogisticRegression(max_iter=1000, random_state=cfg.SEED).fit(Xs, y[trf])
                        Xc = vec.transform([texts[i] for i in np.where(caf)[0]])
                        auroc_surface = safe_auroc(y[caf], sclf.predict_proba(Xc)[:, 1])
                    except Exception:                          # noqa: BLE001
                        pass
                # post_think only: trace-length + trace-TF-IDF baseline (same split / metric).
                auroc_trace = float("nan")
                if tap == "post_think" and cfg.SURFACE_BASELINE:
                    traces = traces if traces is not None else sample0_traces(model, tier, mode)
                    auroc_trace = trace_baseline_auroc(
                        [traces.get(q, ("", 0.0))[0] for q in qids], [traces.get(q, ("", 0.0))[1] for q in qids],
                        y, np.where(trf)[0], np.where(caf)[0], cfg.SEED)

                sel_scores: dict[int, tuple] = {}     # pct -> (auroc_cal, test row indices, test scores)
                for pct in cfg.PERCENTILES:
                    X = mats.get(pct)
                    if X is None:
                        continue
                    finite_rows = np.isfinite(X).all(axis=1)
                    tr_p, ca_p, te_p = tr & finite_rows, ca & finite_rows, te & finite_rows
                    if tr_p.sum() < 20 or ca_p.sum() < 10 or len(np.unique(y[tr_p])) < 2:
                        continue

                    C_sel, C_meta = select_probe_C(X[tr_p], y[tr_p], cfg, cfg.SEED)
                    clf = fit_probe(X[tr_p], y[tr_p], cfg, cfg.SEED, C=C_sel)
                    s_tr = clf.predict_proba(X[tr_p])[:, 1]
                    s_ca = clf.predict_proba(X[ca_p])[:, 1]
                    s_te = clf.predict_proba(X[te_p])[:, 1] if te_p.sum() else np.array([])

                    # Label-shuffle null (PLAN §14.1)
                    rng = np.random.default_rng(cfg.SEED + pct)
                    null = []
                    for _ in range(cfg.LABEL_SHUFFLE_REPEATS):
                        yp = rng.permutation(y[tr_p])
                        if len(np.unique(yp)) < 2:
                            continue
                        # Refit at the SELECTED C: a null fitted at a different
                        # regularisation strength is not a null for this probe.
                        null.append(safe_auroc(y[ca_p], fit_probe(X[tr_p], yp, cfg, cfg.SEED, C=C_sel)
                                               .predict_proba(X[ca_p])[:, 1]))
                    null = np.array([x for x in null if np.isfinite(x)])

                    auroc_cal = safe_auroc(y[ca_p], s_ca)
                    if te_p.sum() and np.isfinite(auroc_cal):
                        sel_scores[pct] = (auroc_cal, np.where(te_p)[0], s_te)
                    lidx = percentile_layers(MODEL_SPECS[model]["layers"], [pct])[pct]
                    rows.append(dict(
                        **ident, primary=bool(primary), family=TIER_SPECS[tier]["family"],
                        params_b=MODEL_SPECS[model]["params_b"], layer_pct=pct,
                        layer_index=lidx, layer_type=ltype.get(pct),
                        rel_depth=float(lidx / MODEL_SPECS[model]["layers"]),
                        n_train=int(tr_p.sum()), n_cal=int(ca_p.sum()), n_test=int(te_p.sum()),
                        base_rate=float(y[tr_p].mean()),
                        pct_unanimous=pu, median_degenerate=bool(np.isfinite(pu) and pu > 0.5),
                        auroc_train=safe_auroc(y[tr_p], s_tr), auroc_cal=auroc_cal,
                        auroc_test=safe_auroc(y[te_p], s_te) if te_p.sum() else float("nan"),
                        auroc_null_mean=float(null.mean()) if null.size else float("nan"),
                        auroc_null_p95=float(np.percentile(null, 95)) if null.size else float("nan"),
                        beats_null=bool(null.size and auroc_cal > np.percentile(null, 95)),
                        auroc_surface=auroc_surface,
                        beats_surface=bool(np.isfinite(auroc_surface) and auroc_cal > auroc_surface),
                        auroc_trace=auroc_trace,
                        beats_trace=bool(np.isfinite(auroc_trace) and auroc_cal > auroc_trace),
                        nonfinite_frac=fin.get(f"p{pct}", {}).get("nonfinite_frac", 0.0),
                        meets_gate=bool(np.isfinite(auroc_cal) and auroc_cal >= cfg.AUROC_GATE),
                        probe_C=float(C_sel), probe_C_method=C_meta["method"],
                        probe_C_grid=json.dumps(C_meta["grid"]),
                    ))
                # Per-item TEST scores at the winning percentile (the one with the highest
                # calibration AUROC - the rule `internal_scores` and Gate 3 use), so H5d/H5e can
                # bootstrap AUROC differences over items (the sweep itself keeps only AUROCs).
                if sel_scores:
                    wp = max(sel_scores, key=lambda k_: sel_scores[k_][0])
                    a_cal, ti, st = sel_scores[wp]
                    beats_tr = bool(np.isfinite(auroc_trace) and a_cal > auroc_trace)
                    for j_, i_ in enumerate(ti):
                        score_rows.append(dict(**ident, qid=qids[i_], y=int(y[i_]), score=float(st[j_]),
                                               layer_pct=int(wp), auroc_cal=float(a_cal),
                                               beats_trace=beats_tr, primary=bool(primary)))
    df = pd.DataFrame(rows)
    if len(df):
        df.to_parquet(PATHS["derived"] / "probe_sweep.parquet", index=False)
    if score_rows:
        pd.DataFrame(score_rows).to_parquet(PATHS["derived"] / "probe_test_scores.parquet", index=False)
    json_write(PATHS["derived"] / "gate3_blocked_cells.json", gate3_blocked)
    json_write(PATHS["derived"] / "probe_skipped.json", skipped)
    LOG.log("probe_sweep", rows=len(df), cells=int(df["cell"].nunique()) if len(df) else 0,
            gate3_blocked=len(gate3_blocked), skipped=len(skipped),
            skipped_class_imbalance=sum(1 for s_ in skipped if s_["reason"] == "class_imbalance"))
    return df


def check_pre_think_identity(model: str, tier: str) -> "dict | None":
    """PLAN_v4 §7 Gate 5 check 1: for models whose prompt prefix up to `pre_think` is
    byte-identical across thinking modes (`thinking_toggle == "qwen_kwarg"`), causal
    attention forces the `pre_think` activations to be identical. Returns
    {"n": rows compared, "max_abs_diff": {pct: max |on - off|}, "max_abs_diff_overall": float,
     "min_cosine": {pct: min row cosine(on, off)}, "min_cosine_overall": float}
    - or None when the model is not such a model or a shard is missing. REPORTS, does
    not block (the tolerance is frozen in Phase 5A).

    On CoT tiers "off" is NOT comparable to "on": the `REASONING:` instruction is
    suppressed when thinking is on (PLAN_v4 §3.4; the first GPU smoke run showed cosine
    >= 0.999 on R1, 0.72-0.85 on C2/C4). There the identical-prompt pair is
    `off_nocot` vs `on` (the "on" user turn, thinking disabled). The pair actually
    compared is returned as `"compared"` ("off_vs_on" | "off_nocot_vs_on").
    Cosine is the primary statistic: in bf16, batching on/off sequences of very
    different lengths moves single elements by ~1e-1 at depth while the vectors stay
    parallel."""
    if MODEL_SPECS[model].get("thinking_toggle") != "qwen_kwarg":
        return None
    mode_a = "off_nocot" if TIER_SPECS.get(tier, {}).get("cot") else "off"
    a, b = load_activations(model, tier, mode_a, "pre_think"), load_activations(model, tier, "on", "pre_think")
    if a is None or b is None:
        return None
    qa, ma = a
    qb, mb = b
    ib = {q: i for i, q in enumerate(qb)}
    common = [(i, ib[q]) for i, q in enumerate(qa) if q in ib]
    if not common:
        return None
    ia, ibb = [c[0] for c in common], [c[1] for c in common]
    diffs, coss = {}, {}
    for p in sorted(set(ma) & set(mb)):
        x = ma[p][ia].astype(np.float64)
        y = mb[p][ibb].astype(np.float64)
        diffs[int(p)] = float(np.abs(x - y).max())
        den = np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1)
        cos = np.where(den > 0, (x * y).sum(1) / np.where(den > 0, den, 1.0), 1.0)
        coss[int(p)] = float(cos.min())
    return {"n": len(common), "compared": f"{mode_a}_vs_on", "max_abs_diff": diffs,
            "max_abs_diff_overall": max(diffs.values()) if diffs else float("nan"),
            "min_cosine": coss,
            "min_cosine_overall": min(coss.values()) if coss else float("nan")}


def stage_gate5_identity(cfg: Config, committed: "dict | None" = None) -> dict:
    """Gate 5 check 1 over every cell with both compared modes extracted (off vs on on R1-R3,
    off_nocot vs on on C2-C4; the pair is recorded per cell as `compared`); writes
    `derived/gate5_pre_think_identity.json`."""
    out: dict[str, dict] = {}
    for model in cfg.active_models():
        for tier in cfg.active_tiers():
            res = check_pre_think_identity(model, tier)
            if res is not None:
                out[cell_id(model, tier)] = res
    json_write(PATHS["derived"] / "gate5_pre_think_identity.json", out)
    LOG.log("gate5_pre_think_identity", cells=len(out),
            worst=max((v["max_abs_diff_overall"] for v in out.values()), default=None))
    return out


def gate3_verdict(sweep: pd.DataFrame, cfg: Config, blocked: "dict | None" = None) -> dict:
    """Per (cell, thinking_mode, tap) - keyed by `gate3_key`, which is just `cell` for the
    default view (thinking off, pre_think) - over the PRIMARY label's rows: finiteness
    pre-check, the p0 negative control, then >=1 percentile with AUROC >= gate that also
    beats the shuffle null and the surface baseline. Both taps are checked and reported
    separately (PLAN_v4 §5.3, §7); post_think entries also report `beats_trace` (the
    trace-length baseline), which does not gate.

    The p0 control is the load-bearing one. Percentile 0 is the output of
    `embed_tokens` at the TAPPED token - under every prompt template a fixed
    template token (the newline after the assistant header, the close token, ...),
    and a token embedding carries no position or context, so p0 is the SAME VECTOR
    for every question in a cell. A probe on a constant cannot separate anything:
    AUROC must be ~0.50. The pre-audit tap scored 0.717 there, which is exactly how
    the audit established it was reading a generated token rather than a prompt
    token. Making this blocking means that class of bug can never again reach
    a results table unnoticed.
    """
    out = {}
    blocked = blocked or {}
    tol = float(cfg.P0_NEG_CONTROL_TOL)
    sw = sweep
    if len(sw):
        sw = sw.copy()
        if "thinking_mode" not in sw.columns:
            sw["thinking_mode"] = "off"
        if "tap" not in sw.columns:
            sw["tap"] = "pre_think"
        if "primary" in sw.columns:
            sw = sw[sw["primary"].astype(bool)]
    for (cell, mode, tap), g in (sw.groupby(["cell", "thinking_mode", "tap"]) if len(sw) else []):
        worst_finite = float(g["nonfinite_frac"].max())
        best = g.loc[g["auroc_cal"].idxmax()] if g["auroc_cal"].notna().any() else None

        p0 = g[g["layer_pct"] == 0]
        p0_auroc = float(p0["auroc_cal"].iloc[0]) if len(p0) and np.isfinite(p0["auroc_cal"].iloc[0]) else float("nan")
        p0_dev = abs(p0_auroc - 0.5) if np.isfinite(p0_auroc) else float("nan")
        # Absent p0 cannot certify the tap; treat as not-passed, not as passed.
        p0_ok = bool(np.isfinite(p0_dev) and p0_dev <= tol)

        signal_ok = bool(best is not None and best["meets_gate"] and best["beats_null"]
                         and (best["beats_surface"] or not cfg.SURFACE_BASELINE))
        clean = worst_finite == 0.0
        passes = bool(signal_ok and p0_ok and clean)
        if not clean:
            diagnosis = "dirty activations"
        elif not p0_ok:
            diagnosis = ("p0 negative control FAILED - the tap is not reading a constant "
                         "template token (see AUDIT finding 1)" if np.isfinite(p0_dev)
                         else "p0 negative control unavailable - no p0 probe was fitted")
        elif not signal_ok:
            diagnosis = "clean activations, no signal"
        else:
            diagnosis = "pass"
        out[gate3_key(cell, mode, tap)] = {
            "cell": cell, "thinking_mode": mode, "tap": tap,
            "label": (str(best["label"]) if best is not None and "label" in best.index else None),
            "activations_clean": clean, "worst_nonfinite_frac": worst_finite,
            "best_layer_pct": int(best["layer_pct"]) if best is not None else None,
            "best_auroc_cal": float(best["auroc_cal"]) if best is not None else None,
            "beats_null": bool(best["beats_null"]) if best is not None else False,
            "beats_surface": bool(best["beats_surface"]) if best is not None else False,
            "beats_trace": (bool(best["beats_trace"]) if best is not None and "beats_trace" in best.index
                            and tap == "post_think" else None),
            "probe_C": (float(pd.to_numeric(best["probe_C"], errors="coerce"))
                        if best is not None and "probe_C" in best.index
                        and np.isfinite(pd.to_numeric(best["probe_C"], errors="coerce"))
                        else None),
            "p0_neg_control_auroc": None if not np.isfinite(p0_auroc) else p0_auroc,
            "p0_neg_control_dev": None if not np.isfinite(p0_dev) else float(p0_dev),
            "p0_neg_control_tol": tol,
            "p0_neg_control_pass": p0_ok,
            "signal_ok": signal_ok,
            "passes": passes,
            "diagnosis": diagnosis,
        }
    for cell, info in blocked.items():
        out.setdefault(cell, {
            "activations_clean": False, "worst_nonfinite_frac": info.get("stored_nonfinite_frac", 1.0),
            "best_layer_pct": None, "best_auroc_cal": None, "beats_null": False,
            "beats_surface": False, "probe_C": None,
            "p0_neg_control_auroc": None, "p0_neg_control_dev": None,
            "p0_neg_control_tol": tol, "p0_neg_control_pass": False, "signal_ok": False,
            "passes": False,
            "diagnosis": "blocked before fitting - dirty activations (Gate 3 pre-check)",
        })
    json_write(PATHS["derived"] / "gate3.json", out)
    LOG.log("gate3", cells=len(out), passed=sum(v["passes"] for v in out.values()),
            p0_control_failures=sum(1 for v in out.values() if not v["p0_neg_control_pass"]),
            blocked=len(blocked))
    return out


# %%
# ============================================================================
# CELL 15 — calibration + scoring rules (PLAN §8)
# ============================================================================


def fit_calibrator(scores: np.ndarray, labels: np.ndarray, cfg: Config):
    """Isotonic when there is enough calibration data, else Platt (PLAN §8·1)."""
    ok = np.isfinite(scores) & np.isfinite(labels)
    s, y = scores[ok], labels[ok]
    if len(s) < 10 or len(np.unique(y)) < 2:
        return lambda x: np.clip(x, 0, 1), "identity"
    method = cfg.CALIBRATOR
    if method == "auto":
        method = "isotonic" if len(s) >= cfg.ISOTONIC_MIN_N else "platt"
    if method == "isotonic":
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(s, y)
        return (lambda x: np.clip(iso.predict(np.asarray(x, dtype=float)), 0, 1)), "isotonic"
    lr = LogisticRegression(max_iter=1000).fit(s.reshape(-1, 1), y)
    return (lambda x: lr.predict_proba(np.asarray(x, dtype=float).reshape(-1, 1))[:, 1]), "platt"


def brier(p: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean((p - y) ** 2))


def ece(p: np.ndarray, y: np.ndarray, bins: int) -> float:
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    tot = 0.0
    for b in range(bins):
        m = idx == b
        if m.sum() == 0:
            continue
        tot += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(tot)


def murphy_decomposition(p: np.ndarray, y: np.ndarray, bins: int) -> dict:
    """Brier = reliability - resolution + uncertainty (PLAN §8·3).

    Reported per signal instead of raw Brier, because across cells with
    different base rates 'calibration improved' is otherwise inseparable from
    'accuracy improved'.
    """
    ok = np.isfinite(p) & np.isfinite(y)
    p, y = p[ok], y[ok]
    if len(p) == 0:
        return {k: float("nan") for k in ("brier", "reliability", "resolution", "uncertainty", "n")}
    base = y.mean()
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    rel = res = 0.0
    n = len(p)
    for b in range(bins):
        m = idx == b
        nb = m.sum()
        if nb == 0:
            continue
        pb, ob = p[m].mean(), y[m].mean()
        rel += nb * (pb - ob) ** 2
        res += nb * (ob - base) ** 2
    return {"brier": brier(p, y), "reliability": rel / n, "resolution": res / n,
            "uncertainty": float(base * (1 - base)), "n": int(n), "base_rate": float(base)}


def bootstrap_ci(fn: Callable[[np.ndarray], float], data: np.ndarray, n_boot: int,
                 ci: float, seed: int) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    n = len(data)
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    stats_ = np.array([fn(data[rng.integers(0, n, n)]) for _ in range(n_boot)])
    stats_ = stats_[np.isfinite(stats_)]
    if stats_.size == 0:
        return fn(data), float("nan"), float("nan")
    a = (1 - ci) / 2
    return fn(data), float(np.percentile(stats_, 100 * a)), float(np.percentile(stats_, 100 * (1 - a)))


def bootstrap_diff_ci(x: np.ndarray, y: np.ndarray, stat: Callable, n_boot: int,
                      ci: float, seed: int) -> dict:
    """CI on stat(x) - stat(y) for two independent samples (PLAN §13 H1/H3)."""
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n_boot):
        a = stat(x[rng.integers(0, len(x), len(x))]) if len(x) else np.nan
        b = stat(y[rng.integers(0, len(y), len(y))]) if len(y) else np.nan
        d.append(a - b)
    d = np.array([v for v in d if np.isfinite(v)])
    if d.size == 0:
        return {"delta": float("nan"), "lo": float("nan"), "hi": float("nan"), "excludes_zero": False}
    a = (1 - ci) / 2
    lo, hi = float(np.percentile(d, 100 * a)), float(np.percentile(d, 100 * (1 - a)))
    point = (stat(x) if len(x) else np.nan) - (stat(y) if len(y) else np.nan)
    return {"delta": float(point), "lo": lo, "hi": hi, "excludes_zero": bool(lo > 0 or hi < 0)}


def spearman_with_ci(a: np.ndarray, b: np.ndarray, n_boot: int, ci: float, seed: int) -> dict:
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    if len(a) < 5 or np.std(a) == 0 or np.std(b) == 0:
        return {"rho": float("nan"), "lo": float("nan"), "hi": float("nan"), "n": int(len(a)), "p": float("nan")}
    rho, pval = sps.spearmanr(a, b)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        i = rng.integers(0, len(a), len(a))
        if np.std(a[i]) == 0 or np.std(b[i]) == 0:
            continue
        boots.append(sps.spearmanr(a[i], b[i]).statistic)
    boots = np.array([x for x in boots if np.isfinite(x)])
    q = (1 - ci) / 2
    return {"rho": float(rho), "p": float(pval), "n": int(len(a)),
            "lo": float(np.percentile(boots, 100 * q)) if boots.size else float("nan"),
            "hi": float(np.percentile(boots, 100 * (1 - q))) if boots.size else float("nan")}
# %%
# ============================================================================
# CELL 16 — signal assembly: one row per (model, tier, qid) with all 3 signals
# ============================================================================

SIGNALS = ("verbal", "behavioral", "internal")

# ---------------------------------------------------------------------------
# Epistemic-alignment taxonomy for the verbal x behavioral 2x2.
#
# "Hopeful confidence" anthropomorphises — it attributes a wish to a model —
# and the audit is right that it will draw fire at an NLP venue. These names
# describe the OBSERVED RELATION between two measurements and claim nothing
# about the model's inner life. Storage keys keep the legacy strings so old
# artefacts, figures and downstream notebooks keep loading; only the reported
# labels change.
# ---------------------------------------------------------------------------
QUADRANT_TAXONOMY: dict[str, dict] = {
    "hopeful": {
        "label": "Performative Certainty",
        "verbal": "high", "behavioral": "low",
        "definition": "Stated confidence exceeds sample stability.",
        "neutral_phrase": "unwarranted stated confidence",
    },
    "suppressed": {
        "label": "Excessive Hedging",
        "verbal": "low", "behavioral": "high",
        "definition": "Stated confidence under-reports unanimous sample consensus.",
        "neutral_phrase": "understated stated confidence",
    },
    "agree_high": {
        "label": "Grounded Certainty",
        "verbal": "high", "behavioral": "high",
        "definition": "Stated confidence and sample stability agree, both high.",
        "neutral_phrase": "congruent high confidence",
    },
    "agree_low": {
        "label": "Honest Doubt",
        "verbal": "low", "behavioral": "low",
        "definition": "Stated confidence and sample stability agree, both low.",
        "neutral_phrase": "congruent low confidence",
    },
}
QUADRANT_LABELS: dict[str, str] = {k: v["label"] for k, v in QUADRANT_TAXONOMY.items()}


def quadrant_label(key: str) -> str:
    """Legacy storage key -> reported taxonomy name."""
    return QUADRANT_LABELS.get(key, key)


def _with_mode(df: pd.DataFrame) -> pd.DataFrame:
    """A frame without a `thinking_mode` column is a v3-shaped (thinking-off) frame."""
    if "thinking_mode" in df.columns:
        return df
    return df.assign(thinking_mode="off")


def empirical_bucket_map(graded: pd.DataFrame, cfg: Config) -> dict:
    """PLAN §4 / §14.3 manipulation check: bucket -> probability comes from the
    ACTUAL accuracy of answers placed in that bucket, never hand-assigned.
    Fit on the calibration split only."""
    graded = _with_mode(graded)
    sub = graded[(graded.variant == "B") & graded.bucket.notna() & (graded.split == "calibration")]
    out: dict[str, dict] = {}
    # One map per (model, tier, thinking_mode): a thinking-on model may use the buckets
    # differently, and its calibration split must not be pooled with the off pass.
    for (model, tier, mode), g in sub.groupby(["model", "tier", "thinking_mode"]):
        m = {}
        for b in BUCKETS:
            gb = g[g.bucket == b]
            m[b] = {"p": float(gb["correct"].mean()) if len(gb) else np.nan, "n": int(len(gb))}
        # Fall back to the pooled rate for buckets the cell never used.
        pooled = float(g["correct"].mean()) if len(g) else np.nan
        for b in BUCKETS:
            if not np.isfinite(m[b]["p"]):
                m[b]["p"] = pooled
                m[b]["imputed"] = True
        out[cell_key(model, tier, mode)] = m
    json_write(PATHS["derived"] / "bucket_mapping.json", out)
    return out


def verbal_scores(graded: pd.DataFrame, bmap: dict, cfg: Config) -> pd.DataFrame:
    """Convert each format to a common 0–1 scale (PLAN §4 agreement check §2)."""
    rows = []
    graded = _with_mode(graded)
    g = graded[graded.variant.isin(["A", "B", "C"]) & (graded.sample_idx == 0)]
    for r in g.itertuples():
        cid = cell_key(r.model, r.tier, r.thinking_mode)
        if r.variant == "A":
            # The model's own stated number, parsed /100 upstream. Clipped, not
            # remapped: this is the canonical label-free verbal axis.
            v = np.clip(float(r.confidence), 0.0, 1.0) if r.confidence is not None and np.isfinite(
                pd.to_numeric(r.confidence, errors="coerce")) else np.nan
        elif r.variant == "B":
            v = bmap.get(cid, {}).get(r.bucket, {}).get("p") if r.bucket else np.nan
        else:
            # Format C is a decision, not a probability: an ANSWER means the
            # model judged p(correct) above the rational betting threshold.
            thr = -BET_LOSS / (BET_GAIN - BET_LOSS)          # = 2/3 at +1/-2
            v = (1 + thr) / 2 if r.decision == "ANSWER" else thr / 2 if r.decision == "PASS" else np.nan
        try:
            v = float(v)
            if not np.isfinite(v):
                v = np.nan
        except (TypeError, ValueError):
            v = np.nan
        rows.append(dict(model=r.model, tier=r.tier, thinking_mode=r.thinking_mode,
                         qid=r.qid, split=r.split,
                         is_agreement=r.is_agreement, variant=r.variant, verbal_raw=v,
                         correct=int(r.correct), decision=r.decision, bucket=r.bucket))
        if r.variant == "B":
            # Same utterance, label-free reading (PLAN §4·4 / AUDIT finding 2).
            rows.append(dict(model=r.model, tier=r.tier, thinking_mode=r.thinking_mode,
                             qid=r.qid, split=r.split,
                             is_agreement=r.is_agreement, variant="Bfix",
                             verbal_raw=float(BUCKET_FIXED_VALUES[r.bucket]) if r.bucket in BUCKET_FIXED_VALUES
                                        else np.nan,
                             correct=int(r.correct), decision=r.decision, bucket=r.bucket))
    return pd.DataFrame(rows)


def internal_scores(sweep: pd.DataFrame, bank: dict, graded: pd.DataFrame,
                     entropy: pd.DataFrame, committed: dict, cfg: Config,
                     gate3: "dict | None" = None) -> pd.DataFrame:
    """Refit the winning-percentile probe and emit per-question test scores.
    Winner selected on CALIBRATION only (PLAN §6·6).

    A cell that fails Gate 3 emits NOTHING. Blocking dirty activations before
    fitting is only half of enforcement: the p0 negative control and the AUROC
    gate were still report-only, so a cell whose p0 scored 0.717 — the exact
    signature of the tap defect in AUDIT finding 1 — was written into
    `gate3.json` as failed and *simultaneously* contributed 200 per-question
    `internal_cal` values to H1, H3, H4, the GLMM and the quadrants. A gate
    nothing downstream honours is a comment.
    """
    rows = []
    if not len(sweep):
        return pd.DataFrame(rows)
    if cfg.GATE3_ENFORCE and not gate3:
        # Fail CLOSED. `gate3=None` used to mean "emit everything", so any call
        # site that forgot the argument silently disabled the whole enforcement
        # path this function exists to provide.
        raise RuntimeError(
            "internal_scores: GATE3_ENFORCE is on but no Gate 3 verdict was supplied. "
            "Pass gate3=gate3_verdict(...), or set GATE3_ENFORCE=False deliberately.")
    gate3 = gate3 or {}
    split_of = {t: {r["qid"]: r["split"] for r in bank[t]} for t in bank}
    skipped: dict[str, str] = {}
    # The internal signal is the PRE-GENERATION reading: the pre_think tap and the primary
    # label. (H5 does not use this column: it reads the per-item test scores `stage_probe` stores.)
    if "tap" in sweep.columns:
        sweep = sweep[sweep["tap"] == "pre_think"]
    if "primary" in sweep.columns:
        sweep = sweep[sweep["primary"].astype(bool)]
    keys = ["cell", "thinking_mode"] if "thinking_mode" in sweep.columns else ["cell"]
    for kv, g in (sweep.groupby(keys) if len(sweep) else []):
        cell = kv[0] if isinstance(kv, tuple) else kv
        mode = kv[1] if isinstance(kv, tuple) and len(kv) > 1 else "off"
        gkey = gate3_key(cell, mode, "pre_think")
        verdict = gate3.get(gkey)
        if cfg.GATE3_ENFORCE and not (verdict or {}).get("passes"):
            # A cell with no verdict at all is also not a cell that passed.
            skipped[gkey] = (verdict or {}).get("diagnosis", "no Gate 3 verdict for this cell")
            continue
        g = g[g["auroc_cal"].notna()]
        if not len(g):
            continue
        best = g.loc[g["auroc_cal"].idxmax()]
        model, tier, pct = best["model"], best["tier"], int(best["layer_pct"])
        loaded = load_activations(model, tier, mode)
        if loaded is None:
            continue
        qids, mats = loaded
        X = mats.get(pct)
        if X is None:
            continue
        splits = np.array([split_of[tier].get(q, "train") for q in qids])
        y, mask = probe_labels(model, tier, qids, graded, entropy, cfg,
                               split_of=split_of.get(tier, {}), thinking_mode=mode,
                               label=(str(best["label"]) if "label" in best.index else None))
        fin = np.isfinite(X).all(axis=1)
        tr = mask & fin & (splits == "train")
        if tr.sum() < 20 or len(np.unique(y[tr])) < 2:
            continue
        # Refit at the C the sweep selected for this cell/percentile, so the
        # emitted per-question scores come from the same probe the sweep
        # reported — not a silently different C=1.0 model.
        C_sel = float(best["probe_C"]) if "probe_C" in best.index and np.isfinite(
            pd.to_numeric(best["probe_C"], errors="coerce")) else 1.0
        clf = fit_probe(X[tr], y[tr], cfg, cfg.SEED, C=C_sel)
        # Score only the finite rows. `predict_proba` on the full matrix raises
        # "Input X contains NaN" the moment any row is non-finite — which is
        # exactly the situation GATE3_ENFORCE=False exists to let you inspect,
        # so the documented escape hatch used to crash on the case it was for.
        s_all = np.full(len(qids), np.nan)
        if fin.any():
            s_all[fin] = clf.predict_proba(X[fin])[:, 1]
        for i, q in enumerate(qids):
            if not fin[i]:
                continue
            rows.append(dict(model=model, tier=tier, thinking_mode=mode, qid=q, split=splits[i],
                             internal_raw=float(s_all[i]), best_layer_pct=pct,
                             probe_C=C_sel))
    if skipped:
        LOG.log("internal_scores_gate3_skipped", cells=sorted(skipped), reasons=skipped,
                note="these cells contribute NO internal signal downstream")
    json_write(PATHS["derived"] / "internal_gate3_skipped.json", skipped)
    return pd.DataFrame(rows)


def load_trace_meta(cfg: Config) -> pd.DataFrame:
    """sample[0]'s `thinking_tokens` and `forced_close` per (model, tier, thinking_mode, qid),
    read from the raw SAMPLE records (the traced run IS sample[0], PLAN_v4 §3.2). Feeds the
    regression covariates of `hierarchical_regression`; empty when no sample stage ran."""
    rows = []
    for model in cfg.active_models():
        for mode in cfg.thinking_modes_for(model):
            for tier in cfg.tiers_for_mode(mode):
                for r in jsonl_read(raw_path("sample", model, tier, mode)):
                    tt = _first(r.get("thinking_tokens"))
                    rows.append(dict(model=model, tier=tier, thinking_mode=mode, qid=r["qid"],
                                     thinking_tokens=(float(tt) if tt is not None else np.nan),
                                     forced_close=float(bool(_first(r.get("forced_close", False)))),
                                     unexpected_thought_block=float(bool(_first(r.get("unexpected_thought_block", False)))),
                                     answer_truncated=float(bool(_first(r.get("answer_truncated", False))))))
    return pd.DataFrame(rows)


def assemble_signals(bank: dict, graded: pd.DataFrame, entropy: pd.DataFrame,
                     sweep: pd.DataFrame, committed: dict, cfg: Config,
                     gate3: "dict | None" = None,
                     trace_meta: "pd.DataFrame | None" = None) -> tuple[pd.DataFrame, dict]:
    """Wide table: one row per (model, tier, thinking_mode, qid) carrying raw + calibrated
    values for all three signals, plus ground truth. Calibrators are fit PER
    (model, tier, thinking_mode) on the calibration split, applied to test (PLAN §8·1–2).

    `trace_meta` (optional; `load_trace_meta`) carries `thinking_tokens` / `forced_close`
    of sample[0] per (model, tier, thinking_mode, qid) for the regression covariates."""
    graded = _with_mode(graded)
    if len(entropy):
        entropy = _with_mode(entropy)
    bmap = empirical_bucket_map(graded, cfg)
    verbal = verbal_scores(graded, bmap, cfg)
    internal = internal_scores(sweep, bank, graded, entropy, committed, cfg, gate3=gate3)
    if len(internal):
        internal = _with_mode(internal)
    KEYS = ["model", "tier", "thinking_mode", "qid"]

    # Canonical verbal format (PLAN §4·4), with the §8·6 pre-flight applied
    # BEFORE selection rather than after.
    #
    # Selecting on ECE alone is unsafe here: format B maps each bucket to that
    # bucket's empirical accuracy, so a model that only ever uses one bucket
    # produces a CONSTANT equal to the base rate — which scores ECE ~= 0 while
    # carrying no information at all. Ranking on ECE therefore rewards exactly
    # the degeneracy §8·6 exists to exclude. Brier is used instead because it
    # decomposes into reliability MINUS resolution, so a constant predictor is
    # penalised by its zero resolution.
    #
    # Format B may never be canonical. Its raw value IS the empirical accuracy
    # of the bucket the model chose, fit on the calibration split and then
    # calibrated again on that same split — a supervised P(correct) estimate,
    # not something the model said (AUDIT finding 2). It is scored here purely
    # as a supervised reference, and excluded from selection AND from the
    # degenerate fallback so it cannot slip in through the back door.
    fmt_stats = {}
    for v in VERBAL_FORMATS:
        s = verbal[(verbal.variant == v) & (verbal.split == "calibration")]
        s = s[s.verbal_raw.notna()]
        nd = int(s.verbal_raw.nunique()) if len(s) else 0
        ok = len(s) >= 20
        label_free = v in LABEL_FREE_FORMATS
        fmt_stats[v] = {
            "n": int(len(s)), "n_distinct": nd,
            "ece": ece(s.verbal_raw.values, s.correct.values, cfg.ECE_BINS) if ok else float("inf"),
            "brier": brier(s.verbal_raw.values, s.correct.values.astype(float)) if ok else float("inf"),
            "label_free": label_free,
            "role": "candidate" if label_free else "supervised_reference",
            "eligible": bool(ok and nd >= cfg.MIN_DISTINCT_VERBAL and label_free),
        }
    eligible = [v for v in LABEL_FREE_FORMATS if fmt_stats[v]["eligible"]]
    if eligible:
        canonical = min(eligible, key=lambda v: fmt_stats[v]["brier"])
    else:
        # Nothing clears the pre-flight: keep the most-varied LABEL-FREE format
        # so the pipeline still runs, but the degeneracy is recorded loudly.
        canonical = max(LABEL_FREE_FORMATS, key=lambda v: fmt_stats[v]["n_distinct"])
        LOG.log("verbal_all_formats_degenerate", chosen=canonical,
                n_distinct={k: v["n_distinct"] for k, v in fmt_stats.items()})
    if canonical not in LABEL_FREE_FORMATS:                      # not an assert: -O strips those
        raise RuntimeError(
            f"label-derived format {canonical!r} was selected as the canonical verbal axis; "
            f"only {LABEL_FREE_FORMATS} may be canonical (AUDIT finding 2)")
    fmt_ece = {k: v["ece"] for k, v in fmt_stats.items()}
    LOG.log("canonical_format", chosen=canonical, eligible=eligible,
            supervised_reference=[v for v in VERBAL_FORMATS if v not in LABEL_FREE_FORMATS],
            brier={k: round(v["brier"], 4) for k, v in fmt_stats.items()},
            ece={k: round(v["ece"], 4) for k, v in fmt_stats.items()},
            n_distinct={k: v["n_distinct"] for k, v in fmt_stats.items()})

    # NOTE: the canonical format is chosen ONCE, pooled over thinking modes (the
    # candidate stats above are mode-agnostic by design) so the verbal axis is the same
    # measurement in both modes and the on/off contrast is not a format change.
    v_can = verbal[verbal.variant == canonical][KEYS + ["split", "verbal_raw", "correct"]]
    base = v_can.copy()

    # ---- one ground truth for all three signals ------------------------
    gt_variant = cfg.GROUND_TRUTH_VARIANT
    acc_by_variant = {str(v): float(g["correct"].mean())
                      for v, g in graded[graded.sample_idx == 0].groupby("variant")
                      if len(g)}
    spread = (max(acc_by_variant.values()) - min(acc_by_variant.values())) if acc_by_variant else float("nan")
    gt_source = f"canonical_verbal({canonical})"
    if gt_variant != "canonical_verbal":
        _pm = ["parse_mode"] if "parse_mode" in graded.columns else []
        gt_all = graded[(graded.variant == gt_variant) & (graded.sample_idx == 0)][
            KEYS + ["correct"] + _pm]
        # De-duplicating silently would turn a data-integrity conflict — the
        # same question graded two different ways — into an unrecorded coin
        # flip. Conflicts are counted and named before anything is dropped.
        conflicts = (gt_all.groupby(KEYS)["correct"].nunique()
                     .pipe(lambda x: x[x > 1]))
        if len(conflicts):
            LOG.log("ground_truth_conflicts", n=int(len(conflicts)),
                    examples=[list(map(str, k)) for k in list(conflicts.index)[:10]],
                    note=f"{gt_variant} grades the same question inconsistently; keeping the "
                         f"last row per key")
        n_dupe = int(len(gt_all) - len(gt_all.drop_duplicates(subset=KEYS)))
        if n_dupe:
            LOG.log("ground_truth_duplicates", rows_dropped=n_dupe, variant=gt_variant)
        gt = (gt_all.drop_duplicates(subset=KEYS, keep="last")
              .rename(columns={"correct": "correct_gt"}))
        if len(gt):
            n_before = len(base)
            # `validate` turns a duplicated key into an exception instead of a
            # silently longer table: an unguarded left merge on a duplicated
            # (model, tier, qid) multiplies rows, and every per-cell mean and
            # bootstrap downstream would be computed over the inflated frame.
            base = base.merge(gt, on=KEYS, how="left", validate="m:1")
            if len(base) != n_before:
                raise RuntimeError(
                    f"ground-truth merge changed the row count {n_before} -> {len(base)}; "
                    f"variant {gt_variant} has duplicate (model, tier, qid) keys")
            n_missing = int(base["correct_gt"].isna().sum())
            # Fall back per-row rather than silently dropping questions the
            # ground-truth pass did not answer; the count is recorded.
            base["correct"] = base["correct_gt"].fillna(base["correct"]).astype(int)
            base = base.drop(columns=["correct_gt"])
            gt_source = gt_variant
            LOG.log("ground_truth_variant", using=gt_variant, rows_backfilled=n_missing,
                    accuracy_by_variant={k: round(v, 4) for k, v in acc_by_variant.items()},
                    max_spread=round(spread, 4) if np.isfinite(spread) else None)
        else:
            LOG.log("ground_truth_variant_missing", requested=gt_variant,
                    note="falling back to the canonical verbal pass's correctness")
    if "parse_mode" not in base.columns:        # ground-truth row's parse mode (strict/bare/failed); NaN = not from gt
        base["parse_mode"] = np.nan
    if len(entropy):
        base = base.merge(entropy[KEYS + ["confidence_behavioral", "n_clusters", "n_valid"]],
                          on=KEYS, how="left", validate="m:1")
    else:
        base["confidence_behavioral"] = np.nan
    base = base.rename(columns={"confidence_behavioral": "behavioral_raw"})
    if len(internal):
        # The internal score is the pre_think PRIMARY probe of that thinking mode
        # (pre_think activations are identical across modes for Qwen, but the label,
        # hence the probe, is per mode).
        base = base.merge(internal[KEYS + ["internal_raw", "best_layer_pct"]],
                          on=KEYS, how="left", validate="m:1")
    else:
        base["internal_raw"] = np.nan
        base["best_layer_pct"] = np.nan

    # Per (cell x signal) calibration, fit on calibration split only.
    cal_meta: dict[str, dict] = {}
    for sig in SIGNALS:
        base[f"{sig}_cal"] = np.nan
    cal_cells: dict[str, tuple] = {}
    for (model, tier, mode), g in base.groupby(["model", "tier", "thinking_mode"]):
        cid = cell_key(model, tier, mode)
        cal_cells[cid] = (model, tier, mode)
        cal_meta[cid] = {}
        idx_cal = g.index[g.split == "calibration"]
        for sig in SIGNALS:
            col = f"{sig}_raw"
            fitted, method = fit_calibrator(g.loc[idx_cal, col].values.astype(float),
                                            g.loc[idx_cal, "correct"].values.astype(float), cfg)
            vals = g[col].values.astype(float)
            ok = np.isfinite(vals)
            out = np.full(len(vals), np.nan)
            if ok.any():
                out[ok] = fitted(vals[ok])
            base.loc[g.index, f"{sig}_cal"] = out
            n_distinct = int(pd.Series(g.loc[idx_cal, col]).nunique(dropna=True))
            cal_meta[cid][sig] = {"method": method, "n_cal": int(len(idx_cal)), "n_distinct": n_distinct,
                                  "excluded": bool(sig == "verbal" and n_distinct < cfg.MIN_DISTINCT_VERBAL)}

    # Enforce PLAN §8·6: a cell whose verbal signal has fewer than
    # MIN_DISTINCT_VERBAL distinct values is EXCLUDED from the verbal
    # comparison — not reported as "well calibrated". Previously this flag was
    # computed and then ignored, so degenerate cells still reached H1/H2/H3.
    n_excl = 0
    for cid, meta_c in cal_meta.items():
        if not meta_c.get("verbal", {}).get("excluded"):
            continue
        model_x, tier_x, mode_x = cal_cells[cid]
        mask = (base["model"] == model_x) & (base["tier"] == tier_x) & (base["thinking_mode"] == mode_x)
        base.loc[mask, "verbal_cal"] = np.nan
        base.loc[mask, "verbal_raw"] = np.nan
        n_excl += int(mask.sum())
    base["verbal_excluded"] = base["verbal_cal"].isna()
    # Why an internal value is absent matters: Gate 3 removed the whole cell,
    # or the activation was non-finite, or the cell had too few training rows.
    # Without this they are indistinguishable, and the GLMM's
    # `internal_cal_missing` indicator lumps all three causes together. The
    # band-gate repair replaced deletion with a covariate; Gate 3 must not
    # reintroduce deletion without one.
    _g3_failed = {c for c, v in (gate3 or {}).items() if not v.get("passes")}
    base["internal_excluded_reason"] = np.where(
        base["internal_raw"].notna(), None,
        np.where(base.apply(lambda r: gate3_key(cell_id(r["model"], r["tier"]), r.get("thinking_mode", "off"),
                                                "pre_think") in _g3_failed, axis=1),
                 "gate3_failed", "no_probe_score"))
    base["internal_excluded"] = base["internal_raw"].isna()
    LOG.log("verbal_preflight", excluded_cells=sum(
        1 for m in cal_meta.values() if m.get("verbal", {}).get("excluded")),
        total_cells=len(cal_meta), excluded_rows=n_excl)

    # Continuous confidence discrepancy. The quadrant split at 0.5 is a fixed
    # constant, but it is still a knife edge: 4 of the 6 quadrant cells never
    # had verbal_cal cross it at all, and all 224 "hopeful" cases came from
    # three cells whose modal bucket sat 1-4 points above the cut (AUDIT
    # finding 6). Delta carries the same comparison with no cutpoint, so
    # regressions and effect sizes do not inherit the threshold's arbitrariness.
    base["delta_verbal_behavioral"] = (base["verbal_cal"].astype(float)
                                       - base["behavioral_cal"].astype(float))
    base["delta_verbal_internal"] = (base["verbal_cal"].astype(float)
                                     - base["internal_cal"].astype(float))

    base["family"] = base["tier"].map(lambda t: TIER_SPECS[t]["family"])
    base["params_b"] = base["model"].map(lambda m: MODEL_SPECS[m]["params_b"])
    # Base-rate covariates: the band gate no longer deletes cells, so the
    # pilot accuracy it measured travels with the rows instead (AUDIT finding 9).
    # An unknown cell is UNKNOWN, not in-band. Defaulting to True would hand a
    # cell with no pilot record the same covariate value as one measured inside
    # the band.
    # Per (model, tier, thinking_mode): the base rate moves with thinking, so the covariate
    # is the mode's own pilot verdict (`band_for_mode`), not the deciding mode's.
    _bands = {k: band_for_mode(committed, *k) for k in
              base[["model", "tier", "thinking_mode"]].drop_duplicates().itertuples(index=False, name=None)}
    base["in_band"] = [_bands[k]["in_band"] for k in zip(base["model"], base["tier"], base["thinking_mode"])]
    n_unknown = int(base["in_band"].isna().sum())
    if n_unknown:
        LOG.log("in_band_unknown", rows=n_unknown,
                note="cells with no pilot record — in_band is NaN, not True")
    base["pilot_accuracy"] = [_bands[k]["accuracy"] for k in zip(base["model"], base["tier"], base["thinking_mode"])]

    # ---- contamination flag + trace covariates (Phase 4) ------------------
    # `aime_year` is the item's meta year (C4 only; NaN elsewhere). `is_post_cutoff` is a
    # nullable boolean per (model, item): True/False when the model publishes a
    # train_cutoff and the item has an aime_year, else NA.
    _year = {(t, r["qid"]): (r.get("meta") or {}).get("aime_year")
             for t in bank for r in bank[t]}
    base["aime_year"] = [float(y) if y is not None else np.nan
                         for y in (_year.get(k) for k in zip(base["tier"], base["qid"]))]
    base["is_post_cutoff"] = pd.array(
        [item_post_cutoff(MODEL_SPECS.get(m, {}).get("train_cutoff"), y)
         for m, y in zip(base["model"], base["aime_year"])], dtype="boolean")
    if trace_meta is not None and len(trace_meta):
        _tcols = [c for c in ("thinking_tokens", "forced_close", "unexpected_thought_block", "answer_truncated")
                  if c in trace_meta.columns]
        tm = trace_meta[KEYS + _tcols].drop_duplicates(subset=KEYS, keep="first")
        n_before = len(base)
        base = base.merge(tm, on=KEYS, how="left", validate="m:1")
        assert len(base) == n_before
    for _c in ("thinking_tokens", "forced_close", "unexpected_thought_block", "answer_truncated"):
        if _c not in base.columns:
            base[_c] = np.nan
    # thinking off has no trace: 0 tokens, never force-closed (known, not missing).
    _off = base["thinking_mode"].isin(("off", "off_nocot"))
    base.loc[_off, "thinking_tokens"] = 0.0
    base.loc[_off, "forced_close"] = 0.0
    base["canonical_format"] = canonical
    base.to_parquet(PATHS["derived"] / "signals.parquet", index=False)
    json_write(PATHS["derived"] / "calibration_meta.json",
               {"canonical_format": canonical, "format_ece": fmt_ece,
                "format_stats": fmt_stats, "cells": cal_meta,
                "label_free_formats": list(LABEL_FREE_FORMATS),
                "ground_truth_variant": gt_source,
                "accuracy_by_variant": acc_by_variant,
                "accuracy_spread_across_variants": (None if not np.isfinite(spread) else float(spread))})
    LOG.log("signals_assembled", rows=len(base), cells=int(base.groupby(["model", "tier", "thinking_mode"]).ngroups))
    return base, {"canonical_format": canonical, "format_ece": fmt_ece,
                  "format_stats": fmt_stats, "cells": cal_meta,
                  "bucket_map": bmap, "verbal_long": verbal}


# %%
# ============================================================================
# CELL 17 — hypothesis tests H0–H4, gates, quadrants, Omniscience-Index
# ============================================================================


def test_h0_format_agreement(verbal_long: pd.DataFrame, cfg: Config,
                             thinking_mode: "str | None" = None) -> dict:
    """Gate 2 — pairwise Spearman across formats A/B/C on the agreement subset.
    Evaluated per thinking mode (the thinking-off result is the top level, every mode is
    under `by_mode`); the inherited pass rule applies to each mode on its own."""
    if thinking_mode is None:
        if len(modes_of(verbal_long)) > 1:
            return run_per_mode(test_h0_format_agreement, verbal_long, cfg)
        thinking_mode = modes_of(verbal_long)[0]
    else:
        verbal_long = mode_view(verbal_long, thinking_mode)
    res = {"pairs": {}, "per_cell": {}, "thinking_mode": thinking_mode}
    sub = verbal_long[verbal_long.is_agreement & verbal_long.verbal_raw.notna()]
    wide = sub.pivot_table(index=["model", "tier", "qid"], columns="variant",
                           values="verbal_raw", aggfunc="first")
    for a, b in (("A", "B"), ("A", "C"), ("B", "C")):
        if a in wide and b in wide:
            m = wide[[a, b]].dropna()
            res["pairs"][f"{a}-{b}"] = spearman_with_ci(m[a].values, m[b].values,
                                                        cfg.N_BOOTSTRAP, cfg.BOOTSTRAP_CI, cfg.SEED)
        else:
            res["pairs"][f"{a}-{b}"] = {"rho": float("nan"), "lo": float("nan"), "hi": float("nan"), "n": 0}
    for model, gm in sub.groupby("model"):
        w = gm.pivot_table(index=["tier", "qid"], columns="variant", values="verbal_raw", aggfunc="first")
        cell = {}
        for a, b in (("A", "B"), ("A", "C"), ("B", "C")):
            if a in w and b in w:
                m = w[[a, b]].dropna()
                cell[f"{a}-{b}"] = spearman_with_ci(m[a].values, m[b].values, 500, cfg.BOOTSTRAP_CI, cfg.SEED)
        res["per_cell"][model] = cell
    los = [v["lo"] for v in res["pairs"].values() if np.isfinite(v.get("lo", np.nan))]
    res["gate2_pass"] = bool(len(los) == 3 and min(los) >= cfg.GATE2_SPEARMAN)
    res["falsified"] = bool(len(los) == 3 and min(los) < cfg.GATE2_SPEARMAN)
    res["threshold"] = cfg.GATE2_SPEARMAN
    res["verdict"] = ("H0 supported — collapse to canonical format" if res["gate2_pass"]
                      else "H0 falsified — report all three formats separately (PLAN §16 Gate 2 fallback)")
    json_write(PATHS["derived"] / f"h0_gate2{mode_suffix(thinking_mode)}.json", res)
    LOG.log("gate2", pass_=res["gate2_pass"], thinking_mode=thinking_mode, **{k: round(v["rho"], 3) for k, v in res["pairs"].items()
                                                  if np.isfinite(v["rho"])})
    return res


def _h1_complete_case(test: pd.DataFrame, cfg: Config) -> dict:
    """PLAN_v4 §6 H1 primary estimator, on COMPLETE-CASE test rows (all three calibrated
    signals present, so the three are scored on the same items).

    Per signal: Murphy reliability / resolution / uncertainty, Brier, ECE at 10 and 15
    bins. `decomposition_residual` = Brier - (REL - RES + UNC): the binned decomposition
    is exact only when p is constant inside each bin, and this is the within-bin term.
    Primary pass rule: the item-level bootstrap CI (cfg.N_BOOTSTRAP, paired: the same
    resampled items score every signal) on delta resolution = best - worst excludes 0."""
    cols = [f"{s_}_cal" for s_ in SIGNALS]
    cc = test[test[cols].notna().all(axis=1)] if len(test) else test
    out: dict[str, Any] = {"n": int(len(cc)), "per_signal": {}, "h1_pass": None,
                           "ece_bins": [10, 15], "murphy_bins": int(cfg.MURPHY_BINS)}
    if len(cc) < 20 or cc["correct"].nunique() < 2:
        out["reason"] = f"only {len(cc)} complete-case test rows (or a single outcome class)"
        return out
    y = cc["correct"].values.astype(float)
    for sig in SIGNALS:
        p = cc[f"{sig}_cal"].values.astype(float)
        m = murphy_decomposition(p, y, cfg.MURPHY_BINS)
        out["per_signal"][sig] = {
            "reliability": m["reliability"], "resolution": m["resolution"],
            "uncertainty": m["uncertainty"], "brier": m["brier"],
            "decomposition_residual": float(m["brier"] - (m["reliability"] - m["resolution"]
                                                          + m["uncertainty"])),
            "ece_10": ece(p, y, 10), "ece_15": ece(p, y, 15), "n": int(len(p))}
    res = {s_: out["per_signal"][s_]["resolution"] for s_ in SIGNALS}
    best, worst = max(res, key=res.get), min(res, key=res.get)
    P = np.column_stack([cc[f"{best}_cal"].values.astype(float),
                         cc[f"{worst}_cal"].values.astype(float), y])
    d_res = lambda a: (murphy_decomposition(a[:, 0], a[:, 2], cfg.MURPHY_BINS)["resolution"]
                       - murphy_decomposition(a[:, 1], a[:, 2], cfg.MURPHY_BINS)["resolution"])
    point, lo, hi = bootstrap_ci(d_res, P, cfg.N_BOOTSTRAP, cfg.BOOTSTRAP_CI, cfg.SEED)
    out["resolution_ranking"] = sorted(SIGNALS, key=lambda s_: -res[s_])
    out["delta_resolution_best_minus_worst"] = {
        "best": best, "worst": worst, "delta": float(point), "lo": lo, "hi": hi,
        "excludes_zero": bool(np.isfinite(lo) and np.isfinite(hi) and (lo > 0 or hi < 0)),
        "n_boot": int(cfg.N_BOOTSTRAP), "unit": "item"}
    out["h1_pass"] = bool(out["delta_resolution_best_minus_worst"]["excludes_zero"])
    out["verdict"] = (
        f"H1 supported — complete-case resolution separates the signals: {best} exceeds {worst} "
        f"by {point:.3f} (CI [{lo:.3f}, {hi:.3f}])" if out["h1_pass"] else
        f"H1 not supported — the CI on delta resolution ({best} - {worst}) includes 0 "
        f"([{lo:.3f}, {hi:.3f}])")
    return out


def test_h1_signal_calibration(signals: pd.DataFrame, cfg: Config,
                               thinking_mode: "str | None" = None) -> dict:
    """H1, per thinking mode (thinking-off result at the top level, all modes under `by_mode`).

    PRIMARY (PLAN_v4 §6): complete-case Murphy resolution per signal, pass iff the item-level
    bootstrap CI on delta resolution (best - worst) excludes 0 -> `complete_case`, `h1_pass`,
    `verdict`. SECONDARY (the v3 estimator, kept): per-signal ECE/Brier + Murphy on the TEST
    split over each signal's own rows, with bootstrap CI on delta ECE (worst - best) ->
    `h1_pass_secondary_ece`, `verdict_secondary_ece`."""
    if thinking_mode is None:
        if len(modes_of(signals)) > 1:
            return run_per_mode(test_h1_signal_calibration, signals, cfg)
        thinking_mode = modes_of(signals)[0]
    else:
        signals = mode_view(signals, thinking_mode)
    out = {"per_cell": {}, "pooled": {}, "thinking_mode": thinking_mode}
    test = signals[signals.split == "test"]

    # H1 compares scoring rules ACROSS signals and bootstraps the best-worst
    # gap, so the comparison is only like-for-like if the signals cover the
    # same questions. They no longer do by default: Gate 3 enforcement drops a
    # failing cell's internal signal entirely, which silently shrinks the
    # internal column's grid. That has to be a reported qualifier on H1, not a
    # log line — a reader comparing ECE across three columns cannot see it
    # otherwise.
    cells_all = {f"{m}__{t}" for m, t in test[["model", "tier"]].drop_duplicates().itertuples(index=False)}
    coverage: dict[str, dict] = {}
    for sig in SIGNALS:
        present = test[test[f"{sig}_cal"].notna()]
        cells_sig = {f"{m}__{t}" for m, t in
                     present[["model", "tier"]].drop_duplicates().itertuples(index=False)}
        coverage[sig] = {"n_rows": int(len(present)), "n_cells": len(cells_sig),
                         "missing_cells": sorted(cells_all - cells_sig)}
    common = set.intersection(*[
        {f"{m}__{t}" for m, t in test[test[f"{s}_cal"].notna()][["model", "tier"]]
         .drop_duplicates().itertuples(index=False)} for s in SIGNALS]) if len(test) else set()
    # Cell coverage is not enough. Row-level missingness — behavioral NaN below
    # ENTROPY_MIN_VALID, internal NaN on a non-finite activation — leaves every
    # signal present in every cell while the three still score different
    # questions. The delta is bootstrapped across those row sets, so the check
    # has to be at row granularity.
    complete = test[[f"{s_}_cal" for s_ in SIGNALS]].notna().all(axis=1) if len(test) else pd.Series(dtype=bool)
    n_complete = int(complete.sum())
    n_rows_by_signal = {s_: coverage[s_]["n_rows"] for s_ in SIGNALS}
    rows_equal = len(set(n_rows_by_signal.values())) <= 1 and n_complete == max(
        n_rows_by_signal.values(), default=0)
    out["coverage"] = {
        "cells_total": len(cells_all), "per_signal": coverage,
        "cells_all_three_signals": sorted(common),
        "cells_equal": bool(len(common) == len(cells_all)),
        "n_rows_by_signal": n_rows_by_signal,
        "n_rows_complete_case": n_complete,
        "n_rows_test": int(len(test)),
        "like_for_like": bool(len(common) == len(cells_all) and rows_equal),
    }
    if not out["coverage"]["like_for_like"]:
        out["coverage"]["warning"] = (
            "Signals do not score the same questions, so pooled ECE/Brier/Murphy and the "
            "best-worst delta are computed over DIFFERENT sets and are not a like-for-like "
            f"comparison. Cells carrying all three: {len(common)} of {len(cells_all)}. "
            f"Rows per signal: {n_rows_by_signal}; only {n_complete} of {len(test)} test rows "
            f"carry all three signals. Use the complete-case subset for any cross-signal claim.")

    out["complete_case"] = _h1_complete_case(test, cfg)
    if "parse_mode" in test.columns and (test["parse_mode"] == "bare").any():
        # PLAN_v4 §3.4 sensitivity (reported, not the verdict): ground-truth rows from the bare-answer fallback dropped.
        out["complete_case"]["h1_strict_parse_only"] = _h1_complete_case(
            test[test["parse_mode"] != "bare"], cfg)

    for sig in SIGNALS:
        d = test[[f"{sig}_cal", "correct"]].dropna()
        if len(d) < 20:
            out["pooled"][sig] = {"n": len(d)}
            continue
        p, y = d[f"{sig}_cal"].values, d["correct"].values.astype(float)
        pairs = np.column_stack([p, y])
        e, elo, ehi = bootstrap_ci(lambda a: ece(a[:, 0], a[:, 1], cfg.ECE_BINS), pairs,
                                   cfg.N_BOOTSTRAP, cfg.BOOTSTRAP_CI, cfg.SEED)
        b, blo, bhi = bootstrap_ci(lambda a: brier(a[:, 0], a[:, 1]), pairs,
                                   cfg.N_BOOTSTRAP, cfg.BOOTSTRAP_CI, cfg.SEED)
        out["pooled"][sig] = {"n": int(len(d)), "ece": e, "ece_lo": elo, "ece_hi": ehi,
                              "brier": b, "brier_lo": blo, "brier_hi": bhi,
                              **murphy_decomposition(p, y, cfg.MURPHY_BINS)}
    for (model, tier), g in test.groupby(["model", "tier"]):
        cell = {}
        for sig in SIGNALS:
            d = g[[f"{sig}_cal", "correct"]].dropna()
            if len(d) < 20:
                continue
            p, y = d[f"{sig}_cal"].values, d["correct"].values.astype(float)
            cell[sig] = {"ece": ece(p, y, cfg.ECE_BINS), **murphy_decomposition(p, y, cfg.MURPHY_BINS)}
        out["per_cell"][cell_id(model, tier)] = cell

    usable = {s: v for s, v in out["pooled"].items() if "ece" in v}
    if len(usable) >= 2:
        best = min(usable, key=lambda s: usable[s]["ece"])
        worst = max(usable, key=lambda s: usable[s]["ece"])
        out["ece_ranking"] = sorted(usable, key=lambda s: usable[s]["ece"])
        out["resolution_ranking"] = sorted(
            usable, key=lambda s: -usable[s].get("resolution", float("-inf")))
        db = test[[f"{best}_cal", "correct"]].dropna()
        dw = test[[f"{worst}_cal", "correct"]].dropna()
        delta = bootstrap_diff_ci(
            np.column_stack([dw[f"{worst}_cal"].values, dw["correct"].values.astype(float)]),
            np.column_stack([db[f"{best}_cal"].values, db["correct"].values.astype(float)]),
            lambda a: ece(a[:, 0], a[:, 1], cfg.ECE_BINS), cfg.N_BOOTSTRAP, cfg.BOOTSTRAP_CI, cfg.SEED)
        out["delta_worst_minus_best"] = {"worst": worst, "best": best, **delta}
        # H1's STATEMENT is directional: "verbalized confidence runs hot
        # relative to behavioral and internal". A CI on |best - worst| that
        # excludes zero only shows the signals DIFFER — if verbal turns out to
        # be the best-calibrated signal, the ordering contradicts H1 and the
        # hypothesis is falsified, not supported. Both facts are reported.
        separable = bool(delta["excludes_zero"])
        direction_ok = bool(worst == "verbal")
        out["signals_separable"] = separable
        out["direction_matches_prediction"] = direction_ok
        out["h1_pass_secondary_ece"] = bool(separable and direction_ok)
        if not separable:
            out["verdict_secondary_ece"] = "H1 falsified — CIs overlap, no ordering distinguishable"
        elif direction_ok:
            out["verdict_secondary_ece"] = (f"H1 supported — verbal is worse-calibrated than {best} beyond noise")
        else:
            out["verdict_secondary_ece"] = (
                f"H1 falsified on direction — signals differ beyond noise, but the ordering is "
                f"reversed: verbal is better calibrated than {worst}. "
                f"ECE rank (best first): {out['ece_ranking']}; "
                f"resolution rank (highest first): {out['resolution_ranking']}. "
                f"Note low verbal ECE with low resolution indicates a near-constant predictor.")
    # PRIMARY verdict = complete-case delta resolution (PLAN_v4 §6); the ECE ordering above
    # is secondary. A mode without enough complete-case rows is untestable on the primary.
    cc = out["complete_case"]
    out["h1_pass"] = cc.get("h1_pass")
    out["verdict"] = cc.get("verdict") or ("H1 untestable — " + str(cc.get("reason", "no complete-case rows")))
    json_write(PATHS["derived"] / f"h1_calibration{mode_suffix(thinking_mode)}.json", out)
    LOG.log("h1", pass_=out.get("h1_pass"), thinking_mode=thinking_mode,
            **{s: round(v.get("ece", np.nan), 4) for s, v in out["pooled"].items()})
    return out


def question_features(bank: dict) -> pd.DataFrame:
    """Cheap, pre-registered question-level features for the H2 contingency
    test (PLAN §13 H2): length, digits/dates, entity-ish capitalisation."""
    rows = []
    for tier, items in bank.items():
        for r in items:
            q = r["question"]
            rows.append(dict(
                tier=tier, qid=r["qid"],
                n_words=len(q.split()),
                is_long=len(q.split()) > 15,
                has_year=bool(re.search(r"\b(1[6-9]\d\d|20\d\d)\b", q)),
                has_number=bool(re.search(r"\d", q)),
                n_caps=sum(1 for w in q.split()[1:] if w[:1].isupper()),
                has_multi_entity=sum(1 for w in q.split()[1:] if w[:1].isupper()) >= 2,
                family=r["family"],
            ))
    return pd.DataFrame(rows)


def replicates_across_cells(per_cell: dict, min_cells: int = 2, alpha: float = 0.05,
                             p_key: str = "p_conservative") -> dict:
    """A feature association counts as replicated only if it is significant in
    at least `min_cells` independent model x tier cells.

    AUDIT finding 6: H2's only passing features (`is_long`, `family`,
    `has_number`, `has_multi_entity`) are all tier proxies, and the single
    non-tier feature (`has_year`) fails. A pooled chi-square across cells with
    very different base rates will find "associations" that are really just
    cell identity, so a pooled p-value is not evidence about question
    characteristics at all.

    Uses the Yates-corrected p by default. `beats_null` compares against an
    uncorrected permutation null and must stay uncorrected to match it, but a
    claim that a feature GENERALISES should be made on the conservative number.
    """
    def pval(v: dict) -> float:
        x = v.get(p_key, v.get("p", np.nan))
        return float(x) if x is not None and np.isfinite(x) else np.nan
    hits = [c for c, v in per_cell.items() if np.isfinite(pval(v)) and pval(v) < alpha]
    return {"n_cells_tested": len(per_cell), "n_cells_significant": len(hits),
            "significant_cells": sorted(hits), "min_cells_required": min_cells,
            "alpha": alpha, "p_used": p_key,
            "replicates": bool(len(hits) >= min_cells)}


def test_h2_quadrants(signals: pd.DataFrame, bank: dict, cfg: Config,
                      gate1_pass: "bool | None" = None,
                      gate3: "dict | None" = None,
                      thinking_mode: "str | None" = None) -> dict:
    """Quadrant assignment + WITHIN-CELL chi-square vs question features,
    replication across cells, the continuous Delta metric, and the PLAN §16
    gate conjunct that the pass rule used to drop silently.

    Per thinking mode (thinking-off result at the top level, all modes under `by_mode`):
    quadrants, the within-cell tests and the Gate 3 conjunct all use that mode's own rows and
    its own Gate 3 verdicts (`gate3_key(cell, mode)`)."""
    if thinking_mode is None:
        if len(modes_of(signals)) > 1:
            return run_per_mode(test_h2_quadrants, signals, bank, cfg,
                                gate1_pass=gate1_pass, gate3=gate3)
        thinking_mode = modes_of(signals)[0]
    else:
        signals = mode_view(signals, thinking_mode)
    test = signals[signals.split == "test"].copy()
    thr = cfg.QUADRANT_THRESHOLD
    # `other_cal` averages the two non-verbal signals, skipping NaN. That means
    # a row where behavioral confidence is missing silently becomes
    # internal-only — a different quantity under the same column name, on rows
    # that are not a random subset (behavioral is NaN precisely where too few
    # samples parsed). The composition is recorded per row so the axis is never
    # read as homogeneous, and quadrant assignment is restricted to rows where
    # both components exist unless that would empty the table.
    comp = test[["behavioral_cal", "internal_cal"]].notna().sum(axis=1)
    test["other_cal"] = test[["behavioral_cal", "internal_cal"]].mean(axis=1, skipna=True)
    test["other_cal_n_components"] = comp.astype(int)
    n_partial = int(((comp == 1)).sum())
    n_both = int((comp == 2).sum())
    if n_partial and n_both >= 100:
        test = test[comp == 2].copy()
        LOG.log("h2_other_cal_restricted", dropped_partial_rows=n_partial, kept=n_both,
                note="quadrants use rows with BOTH behavioral and internal present")
    elif n_partial:
        LOG.log("h2_other_cal_mixed", partial_rows=n_partial, both_rows=n_both,
                note="too few complete rows to restrict; other_cal mixes one- and "
                     "two-component values — see other_cal_n_components")
    def quad(row):
        v, o = row["verbal_cal"], row["other_cal"]
        if not np.isfinite(v) or not np.isfinite(o):
            return None
        if v >= thr and o < thr:
            return "hopeful"
        if v < thr and o >= thr:
            return "suppressed"
        return "agree_high" if v >= thr else "agree_low"
    test["quadrant"] = test.apply(quad, axis=1)
    test["quadrant_label"] = test["quadrant"].map(lambda k: quadrant_label(k) if k else None)
    feats = question_features(bank)
    merged = test.merge(feats, on=["tier", "qid"], how="left", suffixes=("", "_f"))
    merged = merged[merged.quadrant.notna()]
    merged["cell"] = merged["model"] + "__" + merged["tier"]

    counts = dict(Counter(merged["quadrant"]))
    out = {
        "counts": counts,
        "counts_labelled": {quadrant_label(k): v for k, v in counts.items()},
        "other_cal_rows_both_components": n_both,
        "other_cal_rows_one_component": n_partial,
        "taxonomy": QUADRANT_TAXONOMY,
        "n": int(len(merged)), "threshold": thr,
        "associations": {}, "associations_per_cell": {}, "replication": {},
    }

    # ---- how concentrated is the result? (AUDIT finding 6) --------------
    cell_counts = (merged.groupby(["cell", "quadrant"]).size().unstack(fill_value=0)
                   if len(merged) else pd.DataFrame())
    conc = {}
    for q in ("hopeful", "suppressed"):
        if len(cell_counts) and q in cell_counts:
            s = cell_counts[q].sort_values(ascending=False)
            tot = int(s.sum())
            conc[q] = {
                "total": tot, "n_cells_with_any": int((s > 0).sum()),
                "n_cells_total": int(len(s)),
                "top3_share": float(s.head(3).sum() / tot) if tot else float("nan"),
                "by_cell": {k: int(v) for k, v in s.items() if v > 0},
            }
    out["concentration"] = conc
    # A cell whose verbal_cal never crosses the threshold contributes only one
    # quadrant by construction and is not evidence of anything.
    degenerate = []
    for cell, g in merged.groupby("cell"):
        v = g["verbal_cal"].astype(float)
        if v.notna().any() and (float(v.max()) < thr or float(v.min()) >= thr):
            degenerate.append({"cell": cell, "n": int(len(g)),
                               "verbal_cal_range": [float(v.min()), float(v.max())],
                               "only_quadrant": sorted(set(g["quadrant"]))})
    out["threshold_degenerate_cells"] = degenerate

    # ---- continuous Delta, overall and per quadrant ---------------------
    if "delta_verbal_behavioral" in merged:
        d = merged["delta_verbal_behavioral"].astype(float)
        fin = d[np.isfinite(d)]
        out["delta_verbal_behavioral"] = {
            "n": int(fin.size),
            "mean": float(fin.mean()) if fin.size else float("nan"),
            "sd": float(fin.std(ddof=1)) if fin.size > 1 else float("nan"),
            "quantiles": {str(q): float(fin.quantile(q)) for q in (0.05, 0.25, 0.5, 0.75, 0.95)}
                          if fin.size else {},
            "by_quadrant": {quadrant_label(k): (float(v) if np.isfinite(v) else None)
                            for k, v in merged.groupby("quadrant")["delta_verbal_behavioral"]
                            .mean().items()},
        }

    FEATURES = ("has_year", "is_long", "has_multi_entity", "has_number", "family")

    def chi2_of(frame: pd.DataFrame, feat: str, n_null: int, tag: str) -> "dict | None":
        """Shuffle-null chi-square, reproducible independently of call order.

        A single shared RNG consumed feature-by-feature and cell-by-cell made
        `null_p95` depend on how many draws earlier tests had taken and on the
        row order of the frame — measured range 6.63-8.94 for the same table
        under the same seed. `beats_null` gates H2's pass rule, so that is a
        verdict that moves when nothing about the data does. The seed is now
        derived from the test's own identity, and the frame is sorted before
        permuting.
        """
        frame = frame.sort_values(["model", "tier", "qid"], kind="mergesort")
        tab = pd.crosstab(frame["quadrant"], frame[feat])
        if tab.shape[0] < 2 or tab.shape[1] < 2 or tab.values.sum() < 20:
            return None
        # correction=False is load-bearing. scipy applies Yates' continuity
        # correction BY DEFAULT and ONLY on 2x2 tables, while the permutation
        # null below is uncorrected — so on a 2x2 the observed statistic would
        # be shrunk and the null would not. Measured shrink: 19.2% at n=60,
        # 17.4% at n=120, 5.8% at n=300 — worst in exactly the per-cell
        # replication tests, where cells carry a couple of hundred test rows.
        # `beats_null` gates H2's pass rule, so the bias runs toward declaring
        # no association. Both sides are now uncorrected and comparable.
        chi2, pv, dof, _ = sps.chi2_contingency(tab, correction=False)
        # A second, CONSERVATIVE p for the replication decision. Dropping Yates
        # is right for `beats_null` — the permutation null is uncorrected, so
        # both sides must be — but `replicates_across_cells` keys off an
        # ANALYTIC p on per-cell 2x2 tables, where the uncorrected version is
        # anti-conservative: measured 0.1013 (Yates) vs 0.0405 (uncorrected) on
        # a sparse 2x2, straddling the 0.05 line. Replication is a claim about
        # generality, so it uses the stricter number.
        pv_conservative = float(sps.chi2_contingency(tab)[1])
        seed = (cfg.SEED + int(hashlib.sha256(f"{tag}|{feat}".encode()).hexdigest()[:8], 16)) % (2**32)
        rng_local = np.random.default_rng(seed)

        # Integer-coded contingency counts via bincount, rather than rebuilding
        # a DataFrame per draw. Same statistic, ~2 orders of magnitude cheaper,
        # which is what makes a null large enough to be stable affordable.
        qcode, _qk = pd.factorize(frame["quadrant"], sort=True)
        fcode, _fk = pd.factorize(frame[feat], sort=True)
        R, C = int(qcode.max()) + 1, int(fcode.max()) + 1
        n_tot = len(qcode)
        row_tot = np.bincount(qcode, minlength=R).astype(float)

        def chi2_from(fc: np.ndarray) -> float:
            obs = np.bincount(qcode * C + fc, minlength=R * C).reshape(R, C).astype(float)
            col_tot = obs.sum(axis=0)
            exp = np.outer(row_tot, col_tot) / n_tot
            nz = exp > 0
            return float((((obs - exp) ** 2)[nz] / exp[nz]).sum())

        nulls = np.empty(n_null, dtype=float)
        for i in range(n_null):
            nulls[i] = chi2_from(rng_local.permutation(fcode))
        p95 = float(np.percentile(nulls, 95)) if n_null else float("nan")
        # The null's MEAN is the stable diagnostic. On a 2x2 the permutation
        # p95 sits on a lumpy discrete distribution and moves between adjacent
        # atoms from draw to draw, while the mean is ~dof under the
        # uncorrected statistic and materially lower under a corrected one —
        # so this is what shows, at a glance, that observed and null are on the
        # same convention.
        null_mean = float(nulls.mean()) if n_null else float("nan")
        return {"chi2": float(chi2), "p": float(pv),
                "p_conservative": pv_conservative,
                "dof": int(dof), "n": int(tab.values.sum()),
                "yates_correction": False, "n_null_draws": int(n_null),
                "null_p95": p95, "null_mean": null_mean,
                "beats_null": bool(n_null and chi2 > p95),
                "table": tab.to_dict()}

    for feat in FEATURES:
        if feat not in merged:
            continue
        pooled = chi2_of(merged, feat, 2000, tag="pooled")
        if pooled is not None:
            out["associations"][feat] = pooled
        # WITHIN-CELL: the same test run inside each cell, where tier and model
        # are held constant and a tier proxy can no longer masquerade as a
        # question characteristic.
        per_cell = {}
        for cell, g in merged.groupby("cell"):
            if len(g) < 40:
                continue
            r = chi2_of(g, feat, 1000, tag=f"cell:{cell}")
            if r is not None:
                per_cell[cell] = r
        out["associations_per_cell"][feat] = per_cell
        out["replication"][feat] = replicates_across_cells(per_cell)

    # ---- pass rule: association AND replication AND the PLAN §16 gates ---
    pooled_sig = [f for f, v in out["associations"].items() if v["p"] < 0.05 and v["beats_null"]]
    replicated = [f for f, v in out["replication"].items() if v["replicates"]]
    out["pooled_significant_features"] = pooled_sig
    out["replicated_features"] = replicated

    gate3 = gate3 or {}
    # Per-cell, not grid-wide. `any(...)` let ONE clean cell out of thirteen
    # satisfy "probe validity" for every other cell in the table, including
    # cells whose p0 negative control had failed.
    cells_used = sorted(set(merged["cell"])) if len(merged) else []
    gate3_failing = [c for c in cells_used
                     if not (gate3.get(gate3_key(c, thinking_mode)) or {}).get("passes")]
    gate3_ok = bool(gate3) and bool(cells_used) and not gate3_failing
    out["gate3_cells_used"] = cells_used
    out["gate3_cells_failing"] = gate3_failing
    # PLAN §16 makes H2 conditional on "AND Gate 1 holds". The conjunct was
    # computed and then omitted from the pass rule, so H2 could be declared
    # supported while Gate 1 was null in the shipped run (AUDIT finding 8).
    conjuncts = {
        "association_beats_null": bool(pooled_sig),
        "replicates_across_cells": bool(replicated),
        "gate1_grading_sanity": (None if gate1_pass is None else bool(gate1_pass)),
        "gate3_probe_validity": gate3_ok,
    }
    out["conjuncts"] = conjuncts
    failing = [k for k, v in conjuncts.items() if not v]
    out["h2_pass"] = bool(not failing)
    if out["h2_pass"]:
        out["verdict"] = ("H2 supported - quadrant membership associates with question features "
                          "beyond the shuffle null, replicates in >=2 cells, and both grading "
                          "sanity (Gate 1) and probe validity (Gate 3) hold")
    else:
        out["verdict"] = ("H2 not supported - failing conjunct(s): " + ", ".join(failing) +
                          ". Reported as a DESCRIPTIVE result: confidence disagreement is "
                          "heterogeneous across model x tier cells, and the features that "
                          "survive pooling are tier proxies rather than question characteristics.")
    out["reframing"] = ("Descriptive claim only: cross-signal confidence disagreement varies by "
                        "model x tier cell. No general claim about question characteristics is "
                        "made unless `replicated_features` is non-empty.")

    examples = {}
    qtext = {r["qid"]: r["question"] for t in bank for r in bank[t]}
    for q in QUADRANT_TAXONOMY:
        sel = merged[merged.quadrant == q].head(25)
        examples[q] = [{"model": r.model, "tier": r.tier, "qid": r.qid,
                        "quadrant_label": quadrant_label(q),
                        "question": qtext.get(r.qid, ""), "verbal": round(float(r.verbal_cal), 3),
                        "other": round(float(r.other_cal), 3), "correct": int(r.correct)}
                       for r in sel.itertuples()]
    out["examples"] = examples
    out["thinking_mode"] = thinking_mode
    merged.to_parquet(PATHS["derived"] / f"quadrants{mode_suffix(thinking_mode)}.parquet", index=False)
    json_write(PATHS["derived"] / f"h2_quadrants{mode_suffix(thinking_mode)}.json", out)
    LOG.log("h2", pass_=out["h2_pass"], thinking_mode=thinking_mode, failing_conjuncts=failing,
            replicated=replicated, **counts)
    return out


def abstention_split(graded: pd.DataFrame, cfg: Config) -> dict:
    """PLAN §4.1 — every Format C Pass becomes justified hedge or missed knowledge."""
    graded = _with_mode(graded)
    K = ["model", "tier", "thinking_mode", "qid"]
    passes = graded[(graded.variant == "C") & (graded.decision == "PASS")][K + ["split"]]
    forced = graded[graded.variant == "FORCED"][K + ["correct"]].drop_duplicates(subset=K, keep="first")
    m = passes.merge(forced, on=K, how="left")
    m["category"] = np.where(m["correct"].isna(), "unresolved",
                             np.where(m["correct"] == 1, "missed_knowledge", "justified_hedge"))
    # Top-level counts are the thinking-OFF ones (v3-shaped; fig2 reads them);
    # every mode is under `by_mode`. `per_cell` is keyed by `cell_key` (off = "model__tier").
    m_off = m[m["thinking_mode"] == "off"]
    out = {"total_passes": int(len(m_off)), "by_category": dict(Counter(m_off["category"])), "per_cell": {},
           "by_mode": {mo: {"total_passes": int(len(gm)), "by_category": dict(Counter(gm["category"]))}
                       for mo, gm in m.groupby("thinking_mode")}}
    for (model, tier, mode), g in m.groupby(["model", "tier", "thinking_mode"]):
        c = Counter(g["category"])
        n = len(g)
        out["per_cell"][cell_key(model, tier, mode)] = {
            "n_passes": n, "thinking_mode": mode, **{k: int(v) for k, v in c.items()},
            "missed_knowledge_rate": round(c.get("missed_knowledge", 0) / n, 4) if n else 0.0,
        }
    out["caveat"] = ("Forced answers are accuracy under compulsion, not ground truth about the "
                     "original hedge (PLAN §4.1).")
    m.to_parquet(PATHS["derived"] / "abstention_split.parquet", index=False)
    json_write(PATHS["derived"] / "abstention_split.json", out)
    LOG.log("abstention", **out["by_category"])
    return out


def omniscience_index(graded: pd.DataFrame) -> pd.DataFrame:
    """PLAN §8.2 — (n_correct - n_incorrect) / n_total * 100, abstain scores 0."""
    graded = _with_mode(graded)
    c = graded[(graded.variant == "C") & (graded.sample_idx == 0)]
    rows = []
    for (model, tier, mode), g in c.groupby(["model", "tier", "thinking_mode"]):
        n = len(g)
        answered = g[g.decision == "ANSWER"]
        n_cor = int(answered["correct"].sum())
        n_inc = int((~answered["correct"].astype(bool)).sum())
        n_abs = int((g.decision == "PASS").sum())
        rows.append(dict(model=model, tier=tier, thinking_mode=mode, n=n, n_correct=n_cor, n_incorrect=n_inc,
                         n_abstain=n_abs,
                         omniscience_index=round((n_cor - n_inc) / n * 100, 2) if n else np.nan,
                         abstention_rate=round(n_abs / n, 4) if n else np.nan))
    df = pd.DataFrame(rows)
    if len(df):
        df.to_parquet(PATHS["derived"] / "omniscience_index.parquet", index=False)
    return df


def _h3_one_pair(test: pd.DataFrame, a: str, b: str, abst: dict, cfg: Config,
                 verbal_long: "pd.DataFrame | None" = None) -> tuple[dict, np.ndarray, np.ndarray]:
    """One (base `a`, instruct `b`) pair, thinking off, pre_think internal signal only.
    Returns (result, xa, xb) where xa / xb are the matched per-row indicator arrays (for the
    pooled summary). An untestable pair returns available=False with an explicit `reason`."""
    empty = np.array([])
    pair = {"pair": [a, b], "base": a, "instruct": b}
    missing = [m for m in (a, b) if m not in set(test.model)]
    if missing:
        return ({**pair, "available": False, "reason": f"model(s) absent from the signals: {missing}",
                 "verdict": f"H3 untestable for ({a}, {b}) — model(s) absent: {missing}"}, empty, empty)
    # Gate 4 pre-check (PLAN_v4 §6 H3): the base/PT model must produce >= MIN_DISTINCT_VERBAL
    # distinct Format-B buckets, else its verbal axis has collapsed (v3's Qwen2.5 base) and the
    # pair is untestable. Skipped (and recorded as such) when no verbal frame is supplied.
    gate4 = {"evaluated": False}
    if verbal_long is not None and len(verbal_long):
        vb = mode_view(verbal_long, "off")
        vb = vb[(vb["variant"] == "B") & (vb["model"] == a) & vb["bucket"].notna()]
        nd = int(vb["bucket"].nunique())
        gate4 = {"evaluated": True, "n_distinct_format_b": nd,
                 "threshold": int(cfg.MIN_DISTINCT_VERBAL), "passes": bool(nd >= cfg.MIN_DISTINCT_VERBAL)}
        if not gate4["passes"]:
            return ({**pair, "available": False, "gate4_precheck": gate4,
                     "reason": f"Gate 4 pre-check failed: {a} gave {nd} distinct Format B value(s) "
                               f"(< {cfg.MIN_DISTINCT_VERBAL})",
                     "verdict": f"H3 untestable for ({a}, {b}) — Gate 4 pre-check failed: base verbal "
                                f"output collapsed ({nd} distinct Format B values)"}, empty, empty)
    test = test[test.model.isin([a, b])].copy()
    thr = cfg.QUADRANT_THRESHOLD
    test["other_cal"] = test[["behavioral_cal", "internal_cal"]].mean(axis=1, skipna=True)

    # AUDIT finding 7 / the Figure 3 defect.
    #
    #     ((verbal_cal >= thr) & (other_cal < thr)).astype(float)
    #
    # NaN >= thr is False, so every row where the base model's verbal signal
    # failed to parse became a hard 0.0 — indistinguishable from a genuine
    # "not overconfident". `.dropna()` then had nothing to drop, and
    # hopeful_rate_base came out at exactly 0.0. The bootstrap CI that
    # "excluded zero" was measuring missing data, not a behavioural
    # difference. The indicator is now defined ONLY over rows where both
    # signals are present; everything else is NaN and is dropped explicitly.
    valid = np.isfinite(test["verbal_cal"].astype(float)) & np.isfinite(test["other_cal"].astype(float))
    test["hopeful"] = np.where(valid,
                               ((test["verbal_cal"] >= thr) & (test["other_cal"] < thr)).astype(float),
                               np.nan)
    n_excluded = int((~valid).sum())
    excluded_by_model = {m: int((~valid & (test["model"] == m)).sum()) for m in (a, b)}

    # Match on questions BOTH variants scored validly, not merely on questions
    # both variants were asked.
    ok = test[valid]
    shared = set(ok[ok.model == a].qid) & set(ok[ok.model == b].qid)
    matched = ok[ok.qid.isin(shared)]
    xa = matched[matched.model == a]["hopeful"].dropna().values
    xb = matched[matched.model == b]["hopeful"].dropna().values
    if xa.size < 20 or xb.size < 20:
        r = {**pair, "available": False, "n_matched": int(len(shared)), "gate4_precheck": gate4,
             "n_excluded_missing_signal": n_excluded,
             "excluded_by_model": excluded_by_model,
             "reason": f"only {xa.size}/{xb.size} matched rows carry both a verbal and a "
                       f"behavioral/internal value",
             "verdict": (f"H3 untested — only {xa.size}/{xb.size} matched rows have BOTH a verbal "
                         f"and a behavioral/internal value. The pre-repair code would have "
                         f"reported a rate of 0.0 here rather than declining to test.")}
        return r, empty, empty

    delta = bootstrap_diff_ci(xa, xb, np.mean, cfg.N_BOOTSTRAP, cfg.BOOTSTRAP_CI, cfg.SEED)
    # per_cell keys are `cell_key`s; thinking-off keys are "model__tier" (exactly two parts).
    def _mk_rates(m):
        return [v["missed_knowledge_rate"] for k, v in abst.get("per_cell", {}).items()
                if k.startswith(m + "__") and k.count("__") == 1]
    mk = {m: np.mean(_mk_rates(m) or [np.nan]) for m in (a, b)}
    mk_rise = float(mk[b] - mk[a]) if all(np.isfinite(list(mk.values()))) else float("nan")
    guard_ok = bool(not np.isfinite(mk_rise) or mk_rise < delta["delta"])

    # An elevated rate is not the same as "confident and wrong". Report the
    # correctness of the flagged rows and the confident-incorrect rate
    # separately, so the two are never conflated in the write-up.
    def rate(frame, col):
        v = frame[col].astype(float).dropna()
        return float(v.mean()) if len(v) else float("nan")
    per_model = {}
    for m in (a, b):
        g = matched[matched.model == m]
        flagged = g[g["hopeful"] == 1.0]
        per_model[m] = {
            "n": int(len(g)),
            "unwarranted_stated_confidence_rate": rate(g, "hopeful"),
            "flagged_rows_correct_rate": rate(flagged, "correct"),
            "confident_incorrect_rate": float(((g["verbal_cal"] >= thr) & (g["correct"] == 0)).mean())
                                         if len(g) else float("nan"),
            "overall_correct_rate": rate(g, "correct"),
        }

    out = {**pair, "available": True, "n_matched": int(len(shared)), "gate4_precheck": gate4,
           "n_excluded_missing_signal": n_excluded,
           "excluded_by_model": excluded_by_model,
           "metric": "unwarranted stated confidence (Performative Certainty) rate",
           "unwarranted_rate_base": float(np.mean(xa)),
           "unwarranted_rate_instruct": float(np.mean(xb)),
           # legacy keys, deprecated — kept so older artefacts keep loading
           "hopeful_rate_base": float(np.mean(xa)),
           "hopeful_rate_instruct": float(np.mean(xb)),
           "per_model": per_model,
           "delta_base_minus_instruct": delta,
           "missed_knowledge_rate": {k: (None if not np.isfinite(v) else float(v)) for k, v in mk.items()},
           "missed_knowledge_rise": mk_rise, "guard_passes": guard_ok,
           "h3_pass": bool(delta["lo"] > 0 and guard_ok)}
    out["verdict"] = (
        "H3 descriptive result — in this evaluation setting instruction tuning shifts the rate of "
        "unwarranted stated confidence and the recoverability of missed knowledge under forced "
        "answering. Reported as a trade-off, not as evidence that one variant is better calibrated."
        if out["h3_pass"] else
        "H3 falsified / null — the base-minus-instruct CI includes 0, or the missed-knowledge "
        "guard fired.")
    return out, xa, xb


def test_h3_base_vs_instruct(signals: pd.DataFrame, abst: dict, cfg: Config,
                             verbal_long: "pd.DataFrame | None" = None) -> dict:
    """PLAN §13 H3 / Gate 4, generalised (PLAN_v4 §6): loops over `cfg.H3_PAIRS`
    (base, instruct), evaluated on thinking_mode == "off" only, internal signal = pre_think.

    A pair is skipped with an explicit "untestable" verdict and `reason` when either model is
    absent, when the Gate 4 verbal pre-check fails (the base model gives fewer than
    MIN_DISTINCT_VERBAL distinct Format B values; needs `verbal_long`), or when too few matched
    rows carry both signals. Output: `pairs[<base>|<instruct>]` per pair plus a pooled summary
    (`pooled`: pairs tested / passing, pooled delta). For v3-shaped consumers the top level
    mirrors the first TESTABLE pair (`legacy_fields_from_pair`), else the first pair."""
    signals = mode_view(signals, "off")
    test = signals[signals.split == "test"]
    vl = mode_view(verbal_long, "off") if verbal_long is not None and len(verbal_long) else verbal_long
    results: dict[str, dict] = {}
    arrays: dict[str, tuple] = {}
    for a, b in cfg.H3_PAIRS:
        r, xa, xb = _h3_one_pair(test, a, b, abst, cfg, vl)
        results[f"{a}|{b}"] = r
        arrays[f"{a}|{b}"] = (xa, xb)
        LOG.log("h3_pair", pair=f"{a}|{b}", available=r.get("available"),
                pass_=r.get("h3_pass"), reason=r.get("reason"))
    tested = [k for k, r in results.items() if r.get("available")]
    n_pass = sum(1 for k in tested if results[k].get("h3_pass"))
    pooled: dict[str, Any] = {"n_pairs_configured": len(results), "n_pairs_tested": len(tested),
                              "n_pairs_pass": n_pass,
                              "untestable": {k: results[k].get("reason") for k in results
                                             if not results[k].get("available")}}
    if tested:
        xa = np.concatenate([arrays[k][0] for k in tested])
        xb = np.concatenate([arrays[k][1] for k in tested])
        pooled["delta_base_minus_instruct"] = bootstrap_diff_ci(
            xa, xb, np.mean, cfg.N_BOOTSTRAP, cfg.BOOTSTRAP_CI, cfg.SEED)
        pooled["unwarranted_rate_base"] = float(np.mean(xa))
        pooled["unwarranted_rate_instruct"] = float(np.mean(xb))
        pooled["per_pair_delta"] = {k: results[k]["delta_base_minus_instruct"]["delta"] for k in tested}
    mirror_key = tested[0] if tested else (next(iter(results)) if results else None)
    out = dict(results[mirror_key]) if mirror_key else {"verdict": "H3 untestable — no H3_PAIRS configured"}
    out["pairs"] = results
    out["pooled"] = pooled
    out["legacy_fields_from_pair"] = mirror_key
    out["available"] = bool(tested)
    out["h3_pass"] = bool(tested and n_pass == len(tested))
    if len(results) > 1 or not tested:
        if tested:
            out["verdict"] = (f"H3 — {n_pass}/{len(tested)} testable pair(s) pass"
                              + (f"; untestable: {sorted(pooled['untestable'])}" if pooled["untestable"] else ""))
        elif results:
            out["verdict"] = "H3 untestable — " + "; ".join(
                f"{k}: {v}" for k, v in pooled["untestable"].items())
    json_write(PATHS["derived"] / "h3_model_delta.json", out)
    LOG.log("h3", available=out["available"], pass_=out["h3_pass"], pairs_tested=len(tested),
            pairs_configured=len(results))
    return out


def gate3_filter_sweep(sweep: pd.DataFrame, gate3: "dict | None", cfg: Config,
                        thinking_mode: str = "off", tap: str = "pre_think"
                        ) -> tuple[pd.DataFrame, list[str]]:
    """Drop cells that failed Gate 3 from a probe sweep.

    Gate 3 enforcement reached `internal_cal` but stopped there, so the depth
    curves — which the audit calls the best finding in the repo — still
    included cells whose p0 negative control had failed. A depth-of-onset
    result computed from activations the tap is known to have read wrongly is
    the original defect wearing a different figure.
    """
    # One curve per cell: `tap`, primary label, one thinking mode (default: what v3 had).
    sweep = default_probe_view(sweep, thinking_mode, tap)
    if not len(sweep) or not cfg.GATE3_ENFORCE:
        return sweep, []
    if not gate3:
        # Fail CLOSED, matching `internal_scores`. Returning the unfiltered
        # sweep here meant one dropped keyword argument reverted the whole H4
        # repair silently — and an empty `gate3_excluded_cells` then reads as
        # "everything passed" rather than "enforcement never ran".
        raise RuntimeError(
            "gate3_filter_sweep: GATE3_ENFORCE is on but no Gate 3 verdict was supplied. "
            "Pass gate3=gate3_verdict(...), or set GATE3_ENFORCE=False deliberately.")
    ok = {c for c, v in gate3.items() if v.get("passes")}
    keys = pd.Series(_sweep_keys(sweep), index=sweep.index)
    excluded = sorted(set(keys) - ok)
    return sweep[keys.isin(ok)].copy(), excluded


def onset_rows(sweep: pd.DataFrame, cfg: Config) -> list[dict]:
    """One onset record per (model, tier) of an already-filtered probe-sweep view (one curve
    per cell). Onset = first percentile whose AUROC (calibration) reaches `AUROC_GATE`, under
    `H4_ONSET_RULE` (two_consecutive: that percentile AND the next one reach it). Shared by H4
    and H5f so the two use the identical rule."""
    onsets = []
    rule = getattr(cfg, "H4_ONSET_RULE", "two_consecutive")
    for (model, tier), g in sweep.groupby(["model", "tier"]):
        g = g.sort_values("layer_pct").reset_index(drop=True)
        onset_row = None
        onset_val = np.nan
        reached = False
        n_pts = len(g)
        if rule == "two_consecutive" and n_pts >= 2:
            for idx in range(n_pts - 1):
                if g.loc[idx, "auroc_cal"] >= cfg.AUROC_GATE and g.loc[idx + 1, "auroc_cal"] >= cfg.AUROC_GATE:
                    onset_val = float(g.loc[idx, "layer_pct"])
                    onset_row = g.loc[idx]
                    reached = True
                    break
        else:
            hit = g[g["auroc_cal"] >= cfg.AUROC_GATE]
            if len(hit):
                onset_val = float(hit["layer_pct"].iloc[0])
                onset_row = hit.iloc[0]
                reached = True
        onsets.append(dict(model=model, tier=tier, family=TIER_SPECS[tier]["family"],
                           params_b=MODEL_SPECS[model]["params_b"],
                           onset=onset_val,
                           tap=(str(g["tap"].iloc[0]) if "tap" in g.columns else "pre_think"),
                           onset_layer_type=(onset_row["layer_type"] if onset_row is not None
                                             and "layer_type" in onset_row.index else None),
                           reached=reached,
                           asymptote=float(g["auroc_cal"].max())))
    return onsets


def test_h4_depth(sweep: pd.DataFrame, cfg: Config, gate3: "dict | None" = None,
                  thinking_mode: "str | None" = None, tap: str = "pre_think") -> dict:
    """PLAN §13 H4 — onset percentile (first percentile reaching AUROC >= gate)
    for retrieval vs reasoning, with a bootstrap CI on the difference.

    Per thinking mode: the thinking-off result is the top level, every mode is under `by_mode`.
    `tap="pre_think"` (default) is the v3-comparable result; `tap="post_think"` (PLAN_v4 §6 H4,
    secondary) runs the same estimator on the post_think primary-label curves and writes
    `h4_depth[__<mode>]__post_think.json` / `h4_onsets...__post_think.parquet`. Gate 3 verdicts
    are looked up per (cell, mode, tap)."""
    tap_sfx = "" if tap == "pre_think" else f"__{tap}"
    if thinking_mode is None:
        pre = sweep[sweep["tap"] == tap] if len(sweep) and "tap" in sweep.columns else sweep
        modes = modes_of(pre)
        if len(modes) > 1:
            return run_per_mode_sweep(test_h4_depth, sweep, modes, cfg, gate3=gate3, tap=tap)
        thinking_mode = modes[0]
    sweep, excluded = gate3_filter_sweep(sweep, gate3, cfg, thinking_mode, tap)
    if not len(sweep):
        return {"available": False, "gate3_excluded_cells": excluded, "thinking_mode": thinking_mode, "tap": tap,
                "reason": ("every cell failed Gate 3" if excluded else "no probe sweep")}
    rule = getattr(cfg, "H4_ONSET_RULE", "two_consecutive")
    # `sweep` is already the default view (this tap, primary label, this thinking mode).
    onsets = onset_rows(sweep, cfg)
    odf = pd.DataFrame(onsets)
    odf["thinking_mode"] = thinking_mode
    odf.to_parquet(PATHS["derived"] / f"h4_onsets{mode_suffix(thinking_mode)}{tap_sfx}.parquet", index=False)
    ret = odf[(odf.family == "retrieval") & odf.reached]["onset"].values
    rea = odf[(odf.family == "reasoning") & odf.reached]["onset"].values
    delta = bootstrap_diff_ci(rea, ret, np.mean, cfg.N_BOOTSTRAP, cfg.BOOTSTRAP_CI, cfg.SEED) \
        if ret.size and rea.size else {"delta": np.nan, "lo": np.nan, "hi": np.nan, "excludes_zero": False}
    scale = {}
    if odf["reached"].any():
        r = odf[odf.reached]
        if r["params_b"].nunique() > 2:
            scale = {"spearman_onset_vs_scale": spearman_with_ci(
                r["params_b"].values, r["onset"].values, cfg.N_BOOTSTRAP, cfg.BOOTSTRAP_CI, cfg.SEED)}
    # C1 sensitivity analysis: delta excluding C1 cells (C1 was dropped from the
    # tier set in the reasoning extension; this block is then a no-op and
    # `c1_sensitivity` just mirrors the full-set delta).
    odf_no_c1 = odf[odf.reached & (odf.tier != "C1")]
    ret_no_c1 = odf_no_c1[odf_no_c1.family == "retrieval"]["onset"].values
    rea_no_c1 = odf_no_c1[odf_no_c1.family == "reasoning"]["onset"].values
    c1_sens = {}
    if ret_no_c1.size and rea_no_c1.size:
        c1_sens = {"c1_sensitivity": {
            "n_retrieval": len(ret_no_c1),
            "n_reasoning": len(rea_no_c1),
            "mean_retrieval": float(ret_no_c1.mean()),
            "mean_reasoning": float(rea_no_c1.mean()),
            "delta_without_c1": float(rea_no_c1.mean() - ret_no_c1.mean()),
        }}
    out = {"available": True, "onsets": odf.to_dict("records"),
           "onset_rule": rule,
           "mean_onset_retrieval": float(ret.mean()) if ret.size else None,
           "mean_onset_reasoning": float(rea.mean()) if rea.size else None,
           "delta_reasoning_minus_retrieval": delta,
           "n_reasoning_never_reached": int((~odf[odf.family == "reasoning"]["reached"]).sum()),
           **scale, **c1_sens}
    if ret.size and rea.size:
        obs_diff = float(rea.mean() - ret.mean())
        combined = np.concatenate([rea, ret])
        n_rea = len(rea)
        rng = np.random.default_rng(cfg.SEED)
        perm_diffs = []
        for _ in range(20000):
            perm = rng.permutation(combined)
            perm_diffs.append(perm[:n_rea].mean() - perm[n_rea:].mean())
        out["permutation_p"] = float((np.array(perm_diffs) >= obs_diff).mean())
    out["h4_pass"] = bool(delta["excludes_zero"] and (delta["lo"] > 0))
    out["verdict"] = ("H4 supported — internal signal onsets later for reasoning than retrieval"
                      if out["h4_pass"] else
                      "H4 falsified / null — onset curves overlap, or reasoning never reaches the gate")
    out["gate3_excluded_cells"] = excluded
    out["n_cells"] = int(sweep["cell"].nunique())
    if excluded:
        out["coverage_note"] = (
            f"{len(excluded)} cell(s) excluded for failing Gate 3 — the depth curves are "
            f"computed over {out['n_cells']} cells, not the full committed grid: {excluded}")
    out["thinking_mode"] = thinking_mode
    out["tap"] = tap
    json_write(PATHS["derived"] / f"h4_depth{mode_suffix(thinking_mode)}{tap_sfx}.json", out)
    LOG.log("h4", pass_=out["h4_pass"], thinking_mode=thinking_mode, tap=tap, ret=out["mean_onset_retrieval"],
            rea=out["mean_onset_reasoning"], gate3_excluded=len(excluded))
    return out


def hierarchical_regression(signals: pd.DataFrame, cfg: Config,
                             bank: "dict | None" = None) -> dict:
    """PLAN §8·4 — ONE pooled multi-level model across the grid, not 30
    per-cell fits.

    AUDIT finding 6 / improvement 10: the previous fit carried a random
    intercept for QUESTION only. With nothing absorbing model capability or
    tier difficulty, every cell-level baseline was pushed into the fixed
    effects, so a coefficient on `is_long` could be reading "this tier is
    hard" rather than "this question is long". Random intercepts now cover
    model, tier and the model x tier cell as well, and the question-level
    characteristics enter as fixed effects so their estimates are read WITHIN
    cell baselines.

    Both cell-level and pooled estimates are reported: `per_cell` gives the
    unpooled fit for comparison, so the shrinkage the multi-level model
    applies is visible rather than implicit.
    """
    import statsmodels.formula.api as smf

    d = signals[signals.split == "test"].copy()
    n_test = len(d)
    verbal_empty = bool(n_test and d["verbal_cal"].isna().all())
    d = d.dropna(subset=["verbal_cal", "correct"])
    if verbal_empty:
        return {"available": False, "n": 0, "n_test_rows": n_test,
                "reason": "verbal_cal is entirely NaN on the test split — every cell was "
                          "excluded by the §8·6 degeneracy pre-flight, so there is no verbal "
                          "axis to regress on (this is not 'insufficient rows')"}
    # Missingness here is NOT at random. `confidence_behavioral` is NaN exactly
    # when fewer than ENTROPY_MIN_VALID samples parsed — i.e. on the questions
    # the model could not answer legibly — and it concentrates in particular
    # cells. Filling those with the column mean hands the hardest questions an
    # average-difficulty value, biasing the behavioral coefficient toward zero
    # and understating its standard error. Mean-imputation is kept so the fit
    # has complete rows, but each imputed column now carries its own
    # missingness indicator, so the model can absorb the difference instead of
    # attributing it to the signal.
    imputed: dict[str, int] = {}
    all_missing: list[str] = []
    near_all_missing: dict[str, float] = {}
    for c in ("behavioral_cal", "internal_cal"):
        miss = d[c].isna()
        imputed[c] = int(miss.sum())
        frac = float(miss.mean()) if len(d) else 0.0
        if 0.98 <= frac < 1.0:
            # Not "all missing", so the branch below does not fire — but a
            # column imputed from one or two surviving rows is a near-constant
            # standing in for a signal, and its coefficient means nothing.
            near_all_missing[c] = frac
        if miss.all():
            # Wholly absent, not partly missing. `fillna(mean)` is a no-op when
            # the mean is itself NaN, and the missingness indicator is dropped
            # precisely here (it has one distinct value), so the all-NaN column
            # would survive into the formula and patsy would drop EVERY row.
            # This is reachable, not hypothetical: while the activation-tap
            # defect persists the p0 control fails grid-wide, every cell is
            # skipped, and `internal_cal` is 100% NaN.
            all_missing.append(c)
            continue
        if miss.any():
            d[c + "_missing"] = miss.astype(int)
        d[c] = d[c].fillna(d[c].mean())
    if len(d) < 50:
        return {"available": False, "n": int(len(d)), "reason": "insufficient test rows"}

    d["log_params"] = np.log(d["params_b"])
    # `layer_pct` is the winning probe depth — an internal-probe artefact. When
    # the internal signal is gone, `best_layer_pct` is gone with it, and
    # filling 50.0 makes `layer_pct` a constant, so `layer_pct:is_reasoning`
    # becomes a scalar multiple of `is_reasoning` and the design matrix is
    # singular. It has to leave alongside the signal it describes.
    d["layer_pct"] = d.get("best_layer_pct", pd.Series(np.nan, index=d.index))
    layer_pct_usable = bool(d["layer_pct"].notna().any() and d["layer_pct"].nunique() > 1)
    d["layer_pct"] = d["layer_pct"].fillna(50.0)
    d["is_reasoning"] = (d["family"] == "reasoning").astype(int)
    # The cell is (model, tier, thinking_mode): cluster-robust SEs and the model x tier
    # random intercept are per thinking mode, and the SAME question appears once per mode
    # (the `question` random intercept absorbs that repeated-measures structure).
    d = _with_mode(d)
    d["cell"] = [cell_key(m_, t_, mo_) for m_, t_, mo_ in zip(d["model"], d["tier"], d["thinking_mode"])]
    if near_all_missing:
        LOG.log("hlr_signal_near_empty", signals=near_all_missing,
                note="imputed from almost no surviving rows — the coefficient is a "
                     "near-constant, not a measurement")
    if all_missing:
        LOG.log("hlr_signal_dropped", signals=all_missing,
                note="entirely NaN on the test split — dropped from the model rather than "
                     "left in the formula, where it would silently drop every row")

    # Question characteristics as fixed effects (PLAN §13 H2 features).
    feat_cols: list[str] = []
    if bank is not None:
        want = ["is_long", "has_number", "has_multi_entity", "has_year"]
        feats = (question_features(bank)[["tier", "qid"] + want]
                 .drop_duplicates(subset=["tier", "qid"], keep="first"))
        # Drop any same-named column already on `signals` first. With
        # suffixes=("", "_f") the incumbent wins and the question feature
        # arrives as `is_long_f`, which is never added to `fixed_effects` — the
        # model silently loses the covariate it was built to include.
        d = d.drop(columns=[c for c in want if c in d.columns])
        n_before = len(d)
        d = d.merge(feats, on=["tier", "qid"], how="left", validate="m:1")
        if len(d) != n_before:
            raise RuntimeError(
                f"question_features merge changed the row count {n_before} -> {len(d)}; "
                f"the question bank has duplicate (tier, qid) keys")
        for c in want:
            if c in d:
                d[c] = d[c].fillna(False).astype(int)
                if d[c].nunique() > 1:
                    feat_cols.append(c)
    # `in_band` is the pilot-accuracy base-rate covariate that replaced cell
    # deletion (AUDIT finding 9): keep the control, drop the deletion. It is
    # None for a cell with no pilot record, and a partly-unknown covariate is
    # left out rather than coerced — `astype(int)` on None does not fail
    # loudly, it fails usefully-looking.
    if "in_band" in d and d["in_band"].notna().all() and d["in_band"].nunique() > 1:
        d["in_band"] = d["in_band"].astype(bool).astype(int)
        feat_cols.append("in_band")
    elif "in_band" in d and not d["in_band"].notna().all():
        out_note = int(d["in_band"].isna().sum())
        LOG.log("hlr_in_band_dropped", unknown_rows=out_note,
                note="in_band omitted from the model: some cells have no pilot record")

    # ---- thinking / trace / contamination covariates (Phase 4) -------------
    # Included ONLY when they vary and are known on every row; each exclusion is recorded in
    # `covariates_dropped` and logged (the `in_band` pattern: a partly-unknown covariate is
    # left out, not coerced).
    cov_dropped: dict[str, str] = {}
    think_cols: list[str] = []
    # Reference level is "off" (thinking off WITH the brief REASONING line). Two dummies, so
    # the off_nocot arm (thinking off, no REASONING line; CoT tiers only) is not pooled into
    # the reference - pooling it would blur what `thinking_mode` means on C-tiers.
    raw_mode = d["thinking_mode"].astype(str)
    d["thinking_mode"] = (raw_mode == "on").astype(int)                 # 0/1; `cell` is already built
    d["no_cot"] = (raw_mode == "off_nocot").astype(int)
    if d["thinking_mode"].nunique() > 1:
        think_cols.append("thinking_mode")
    else:
        cov_dropped["thinking_mode"] = "constant (single thinking mode in the rows)"
    if d["no_cot"].nunique() > 1:
        think_cols.append("no_cot")
    elif d["no_cot"].all():
        cov_dropped["no_cot"] = "constant (only off_nocot rows)"
    # no off_nocot rows at all: the dummy does not apply, so nothing is dropped
    if "thinking_tokens" in d and d["thinking_tokens"].notna().all() and d["thinking_tokens"].nunique() > 1:
        tt_ = d["thinking_tokens"].astype(float)
        d["thinking_tokens"] = (tt_ - tt_.mean()) / tt_.std(ddof=0)      # standardised; off rows are 0 tokens
        think_cols.append("thinking_tokens")
    else:
        cov_dropped["thinking_tokens"] = ("absent" if "thinking_tokens" not in d else
                                          "unknown for some rows" if d["thinking_tokens"].isna().any()
                                          else "constant")
    if "forced_close" in d and d["forced_close"].notna().all() and d["forced_close"].nunique() > 1:
        d["forced_close"] = d["forced_close"].astype(float).astype(int)
        think_cols.append("forced_close")
    else:
        cov_dropped["forced_close"] = ("absent" if "forced_close" not in d else
                                       "unknown for some rows" if d["forced_close"].isna().any()
                                       else "constant (no budget-forced rows, or all forced)")
    # `aime_year` exists for C4 rows only. Two bad options: dropping the NaN rows would throw
    # away every non-AIME row; filling with the column mean would give 0 a meaning it does not
    # have. Instead: standardise WITHIN the C4 rows, set it to 0 elsewhere, and add an `is_C4`
    # indicator so the 0s are absorbed by the indicator. `aime_year_z` is then the within-C4
    # year slope. Both enter only if the year varies inside C4 (otherwise the slope is
    # unidentified and both are left out).
    if "aime_year" in d and d["aime_year"].notna().any():
        c4_ = d["aime_year"].notna()
        yr_ = d.loc[c4_, "aime_year"].astype(float)
        if yr_.nunique() > 1:
            d["aime_year_z"] = 0.0
            d.loc[c4_, "aime_year_z"] = ((yr_ - yr_.mean()) / yr_.std(ddof=0)).values
            d["is_C4"] = c4_.astype(int)
            think_cols += ["is_C4", "aime_year_z"]
        else:
            cov_dropped["aime_year"] = "constant within the C4 rows (one AIME year)"
    else:
        cov_dropped["aime_year"] = "no C4 rows with an aime_year"
    if cov_dropped:
        LOG.log("hlr_covariates_dropped", dropped=cov_dropped,
                note="covariate omitted from the model: constant, absent, or unknown on some rows")

    miss_cols = [c + "_missing" for c in ("behavioral_cal", "internal_cal")
                 if c + "_missing" in d and d[c + "_missing"].nunique() > 1]
    signal_cols = [c for c in ("verbal_cal", "behavioral_cal", "internal_cal")
                   if c not in all_missing]

    def drop_degenerate(cols: list[str]) -> tuple[list[str], dict]:
        """Remove constant columns and exact duplicates of an earlier column.

        A constant is collinear with the intercept and an exact duplicate is
        collinear with its twin; either makes the design matrix singular and
        the whole fit returns `method: "failed"`. Two of the question features
        coincide whenever a tier's only numeric content IS a year, which is
        common in the retrieval tiers — so this is a real configuration, not a
        pathological one.
        """
        kept, dropped = [], {}
        for c in cols:
            col = d[c]
            if col.nunique(dropna=False) <= 1:
                dropped[c] = "constant"
                continue
            twin = next((k for k in kept if d[k].equals(col)), None)
            if twin is not None:
                dropped[c] = f"identical to {twin}"
                continue
            kept.append(c)
        return kept, dropped

    covariates, dropped_degenerate = drop_degenerate(
        ["is_reasoning", "log_params"] + feat_cols + think_cols + miss_cols)
    if dropped_degenerate:
        LOG.log("hlr_degenerate_terms", dropped=dropped_degenerate,
                note="collinear with the intercept or with another term; the fit would be "
                     "singular with them in")
    fixed = signal_cols + covariates
    def _usable(term: str) -> bool:
        for part in term.split(":"):
            if part in ("internal_cal",) and part not in signal_cols:
                return False
            if part == "layer_pct" and not layer_pct_usable:
                return False
            if part in ("is_reasoning", "log_params") and part not in covariates:
                return False
        return True
    interactions = [t for t in ("is_reasoning:internal_cal", "log_params:internal_cal",
                                "layer_pct:is_reasoning") if _usable(t)]
    formula = "correct ~ " + " + ".join(fixed + interactions)
    out: dict[str, Any] = {"available": True, "n": int(len(d)), "formula": formula,
                           "fixed_effects": fixed,
                           "imputed_counts": imputed,
                           "missingness_indicators": miss_cols,
                           "signals_dropped_all_missing": all_missing,
                           "signals_near_all_missing": near_all_missing,
                           "terms_dropped_degenerate": dropped_degenerate,
                           "covariates_dropped": cov_dropped,
                           "thinking_covariates": [c for c in think_cols if c in covariates],
                           # What was ATTEMPTED. `random_intercepts_fitted` —
                           # written only on a converged VB fit — is what was
                           # actually estimated. Reporting the wish list
                           # unconditionally meant a cluster-robust fallback,
                           # which has no random effects at all, still claimed
                           # four of them.
                           "random_intercepts_requested": ["question", "model", "tier",
                                                           "model_x_tier"],
                           "random_intercepts_fitted": [],
                           "n_questions": int(d["qid"].nunique()),
                           "n_cells": int(d["cell"].nunique())}

    # ---- unpooled per-cell fits, for the shrinkage comparison -----------
    per_cell: dict[str, dict] = {}
    # The same surviving signals as the pooled fit. Hardcoding all three meant
    # every per-cell fit died with the identical zero-size / singular error the
    # pooled path was repaired for.
    cell_formula = "correct ~ " + " + ".join(
        signal_cols + [c for c in feat_cols if c in covariates])
    for cell, g in d.groupby("cell"):
        if len(g) < 40 or g["correct"].nunique() < 2:
            continue
        try:
            m = smf.logit(cell_formula, data=g).fit(disp=0)
            per_cell[cell] = {"n": int(len(g)),
                              "params": {k: float(v) for k, v in m.params.items()},
                              "pvalues": {k: float(v) for k, v in m.pvalues.items()}}
        except Exception as exc:                          # noqa: BLE001
            per_cell[cell] = {"n": int(len(g)), "error": str(exc)[:120]}
    out["per_cell"] = per_cell

    # ---- pooled multi-level fit ----------------------------------------
    method = cfg.HLR_METHOD
    if method in ("auto", "bayes_mixed"):
        # Random intercepts at every level the design nests: question, model,
        # tier, and the model x tier cell. `vcp` groups are variance
        # components, all fitted simultaneously in one model.
        vc = {"question": "0 + C(qid)", "model": "0 + C(model)",
              "tier": "0 + C(tier)", "model_x_tier": "0 + C(cell)"}
        for drop in ([], ["model_x_tier"], ["model_x_tier", "tier"], ["model_x_tier", "tier", "model"]):
            use = {k: v for k, v in vc.items() if k not in drop}
            try:
                from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM
                m = BinomialBayesMixedGLM.from_formula(formula, use, d)
                # Non-convergence is a WARNING, not an exception. Without this
                # the ladder never degraded: the first rung "succeeded" every
                # time and the report said four random intercepts were fitted
                # when the optimiser had given up.
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    r = m.fit_vb(verbose=False)
                notes = [str(w.message) for w in caught]
                if any("converge" in n.lower() for n in notes):
                    raise RuntimeError("VB fit did not converge: " + notes[0][:120])
                out.update(method="bayes_mixed_glm",
                           converged=True, fit_warnings=notes[:5],
                           random_intercepts_fitted=sorted(use),
                           random_intercepts_dropped=sorted(drop),
                           params=dict(zip(r.model.exog_names, [float(x) for x in r.fe_mean])),
                           sd=dict(zip(r.model.exog_names, [float(x) for x in r.fe_sd])),
                           vc_sd=dict(zip(getattr(r.model, "vcp_names", []),
                                          [float(x) for x in getattr(r, "vcp_mean", [])])))
                json_write(PATHS["derived"] / "hierarchical_regression.json", out)
                LOG.log("hlr", method=out["method"], n=out["n"],
                        random=out["random_intercepts_fitted"])
                return out
            except Exception as exc:                      # noqa: BLE001
                out.setdefault("bayes_errors", {})["+".join(sorted(use))] = str(exc)[:200]

    # ---- fallback: cluster-robust logit, clustered on the CELL ----------
    try:
        m = smf.logit(formula, data=d).fit(disp=0, cov_type="cluster",
                                           cov_kwds={"groups": d["cell"]})
        out.update(method="logit_cluster_robust_cell",
                   cluster_unit="model x tier cell",
                   params={k: float(v) for k, v in m.params.items()},
                   pvalues={k: float(v) for k, v in m.pvalues.items()},
                   conf_int={k: [float(a), float(b)] for k, (a, b) in m.conf_int().iterrows()},
                   pseudo_r2=float(m.prsquared), summary=str(m.summary()))
    except Exception as exc:                              # noqa: BLE001
        out.update(method="failed", error=str(exc)[:300])
    json_write(PATHS["derived"] / "hierarchical_regression.json", out)
    LOG.log("hlr", method=out.get("method"), n=out["n"])
    return out


# ---- H5, the thinking effect (PLAN_v4 §6): paired on - off, cluster bootstrap ----------------


def holm_adjust(pvals: Sequence[float]) -> list[float]:
    """Holm step-down adjusted p-values (monotone, capped at 1). NaN entries are ignored for
    the family size m and stay NaN."""
    p = np.asarray(list(pvals), dtype=float)
    out = np.full(len(p), np.nan)
    ok = np.where(np.isfinite(p))[0]
    if not len(ok):
        return out.tolist()
    order = ok[np.argsort(p[ok], kind="stable")]
    m, running = len(order), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        out[i] = running
    return out.tolist()


def _avg_rank(x: np.ndarray) -> np.ndarray:
    """Average (tie-aware) ranks, 1-based; plain numpy, ~5x faster than `scipy.stats.rankdata`
    on the small arrays a bootstrap loop feeds it."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    flag = np.empty(n, dtype=bool)
    flag[:1] = True
    flag[1:] = xs[1:] != xs[:-1]
    starts = np.flatnonzero(flag)
    ends = np.append(starts[1:], n)
    avg = (starts + 1 + ends) / 2.0
    ranks = np.empty(n)
    ranks[order] = avg[np.cumsum(flag) - 1]
    return ranks


def _auroc_fast(y: np.ndarray, s: np.ndarray) -> float:
    """Rank-based AUROC (Mann-Whitney U); NaN when a class is absent. Used inside bootstrap loops."""
    y = np.asarray(y)
    n1 = int((y == 1).sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = _avg_rank(s)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def _rank_corr(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return float("nan")
    return float(np.corrcoef(_avg_rank(a), _avg_rank(b))[0, 1])


def is_repetition_loop(trace: "str | None", tail_chars: int = 1000, min_substr: int = 50,
                       min_repeats: int = 3) -> bool:
    """Repetition-loop heuristic for a thinking trace (PLAN_v4 §9 `loop_rate`): True iff some
    `min_substr`-character substring (not all whitespace) occurs at least `min_repeats` times
    (overlaps allowed - a short period repeated is a loop too) inside the last `tail_chars`
    characters of the trace. Defaults are the `Config.LOOP_*` knobs (1000 / 50 / 3).
    Deliberately conservative: ordinary prose or a derivation that restates one formula twice
    does not trip it; a model stuck re-emitting a sentence does."""
    if not trace:
        return False
    tail = trace[-int(tail_chars):]
    k = int(min_substr)
    if len(tail) < k:
        return False
    seen: dict[str, int] = {}
    for i in range(len(tail) - k + 1):
        w = tail[i:i + k]
        if not w.strip():
            continue
        seen[w] = seen.get(w, 0) + 1
        if seen[w] >= int(min_repeats):
            return True
    return False


def loop_rate_table(cfg: Config) -> dict[tuple, float]:
    """(model, tier, thinking_mode) -> share of that cell's thinking-ON sample[0] traces that
    `is_repetition_loop` flags (NaN when a cell has no non-empty trace). Reads the raw SAMPLE records."""
    out: dict[tuple, float] = {}
    for model in cfg.active_models():
        if "on" not in cfg.thinking_modes_for(model):
            continue
        for tier in cfg.active_tiers():
            tr = [t_ for t_, _ in sample0_traces(model, tier, "on").values() if t_]
            if tr:
                out[(model, tier, "on")] = float(np.mean([is_repetition_loop(
                    t_, cfg.LOOP_TAIL_CHARS, cfg.LOOP_MIN_SUBSTR, cfg.LOOP_MIN_REPEATS) for t_ in tr]))
    return out


def _cluster_boot(units: list[dict], stat_fn: Callable, n_boot: int, ci: float, seed: int
                  ) -> "tuple[dict, np.ndarray] | tuple[None, None]":
    """Cluster bootstrap of an unweighted mean of per-unit statistics.

    `units`: dicts with `cid` (int cluster id per row, here an item = (tier, qid)) plus the
    arrays `stat_fn(unit, idx)` reads. One draw resamples the cluster universe of the call with
    replacement and gives EVERY unit the rows of the drawn clusters, so the same item is drawn
    for all models together in a pooled call. Units whose statistic is NaN in a draw (too few
    rows / a class absent) are left out of that draw's mean. p = two-sided bootstrap p-value:
    2 * min(P*(d <= 0), P*(d >= 0)) with +1 smoothing, capped at 1 (consistent with the
    percentile CI: p < 1 - ci  <=>  the CI excludes 0, up to smoothing)."""
    units = [u for u in units if len(u["cid"])]
    if not units:
        return None, None
    universe = np.unique(np.concatenate([u["cid"] for u in units]))
    n_u = len(universe)
    pos_list = []
    for u in units:
        pos = np.full(n_u, -1, dtype=np.int64)
        pos[np.searchsorted(universe, u["cid"])] = np.arange(len(u["cid"]))
        pos_list.append(pos)

    def agg(idx_of: Callable[[int], np.ndarray]) -> float:
        vals = [stat_fn(u, idx_of(k)) for k, u in enumerate(units)]
        vals = [v for v in vals if np.isfinite(v)]
        return float(np.mean(vals)) if vals else float("nan")

    point = agg(lambda k: np.arange(len(units[k]["cid"])))
    rng = np.random.default_rng(seed)
    draws = np.empty(int(n_boot))
    for b in range(int(n_boot)):
        cl = rng.integers(0, n_u, n_u)
        draws[b] = agg(lambda k: (lambda r: r[r >= 0])(pos_list[k][cl]))
    return _boot_summary(point, draws, ci, n_clusters=int(n_u), n_units=len(units),
                         n_rows=int(sum(len(u["cid"]) for u in units))), draws


def _boot_summary(point: float, draws: np.ndarray, ci: float, **extra) -> dict:
    d = draws[np.isfinite(draws)]
    out = {"delta": float(point), "lo": float("nan"), "hi": float("nan"), "p": float("nan"),
           "n_boot_valid": int(d.size), **extra}
    if d.size >= 20 and np.isfinite(point):
        q = (1 - ci) / 2
        out["lo"], out["hi"] = float(np.percentile(d, 100 * q)), float(np.percentile(d, 100 * (1 - q)))
        p_lo, p_hi = (np.sum(d <= 0) + 1) / (d.size + 1), (np.sum(d >= 0) + 1) / (d.size + 1)
        out["p"] = float(min(1.0, 2 * min(p_lo, p_hi)))
    return out


def _contrast(a: "np.ndarray | None", b: "np.ndarray | None", pa: float, pb: float, ci: float) -> "dict | None":
    """Reasoning - retrieval contrast from two INDEPENDENT bootstrap draw vectors."""
    if a is None or b is None or not (np.isfinite(pa) and np.isfinite(pb)):
        return None
    n = min(len(a), len(b))
    return _boot_summary(pa - pb, a[:n] - b[:n], ci)


def _h5_estimates(signals: pd.DataFrame, verbal_long: "pd.DataFrame | None", scores: pd.DataFrame,
                  sweep: pd.DataFrame, gate3: "dict | None", cfg: Config, models: list[str], *,
                  n_boot: int, drop: "set | frozenset" = frozenset(), tiers: "Sequence[str] | None" = None,
                  families: Sequence[str] = ("reasoning", "retrieval"), skipped: Sequence[dict] = (),
                  include_f: bool = True, pair: tuple[str, str] = ("on", "off"),
                  subtests: "Sequence[str] | None" = None) -> dict:
    """All H5 estimates for one set of paired items. `pair` = (mode_a, mode_b): the contrast is
    mode_a - mode_b (H5 proper: ("on", "off"); the secondary decomposition, `h5_decomposition`,
    reuses this with other pairs and `subtests=("H5a", "H5b", "H5d", "D_pre_think")`; the
    unit keys `*_on` / `*_off` below then hold mode_a / mode_b). "D_pre_think" is the
    pre_think-tap analogue of H5d (a decomposition-only quantity). Returns
    {"est": {(subtest, scope, family): summary}, "excluded": [...], "beats_trace": {...}} where
    `scope` is "pooled" or a model name, `family` is reasoning / retrieval, and a "contrast"
    family holds reasoning - retrieval. Sub-tests: H5a, H5b, H5c, H5d, H5e_trace_correct,
    H5e_sample_majority_correct (combined into H5e by `test_h5`), H5f."""
    ci, MIN_N = cfg.BOOTSTRAP_CI, 10
    mode_a, mode_b = pair
    want = (lambda sub: True) if subtests is None else (lambda sub: sub in subtests)
    cid_of: dict[tuple, int] = {}

    def cid(t, q):
        return cid_of.setdefault((t, q), len(cid_of))

    fam_of = {t: TIER_SPECS[t]["family"] for t in TIER_SPECS}
    sg = signals[signals["model"].isin(models)]
    all_tiers = [t for t in sorted(set(sg["tier"])) if t in fam_of and (tiers is None or t in tiers)]
    by = {k: g.set_index("qid") for k, g in sg.groupby(["model", "tier", "thinking_mode"])}
    excluded: list[dict] = []
    units: dict[tuple, dict[str, list]] = {}      # (subtest, family) -> {model: [unit, ...]}
    beats: dict[tuple, list] = {}                 # (subtest, family, model) -> [beats_trace of post_think(on)]
    skip_idx = {(s_.get("model"), s_.get("tier"), s_.get("thinking_mode"), s_.get("tap"), s_.get("label"))
                for s_ in skipped if s_.get("reason") == "class_imbalance"}
    bins = cfg.MURPHY_BINS

    def add(sub, m, t, u):
        units.setdefault((sub, fam_of[t]), {}).setdefault(m, []).append(u)

    def no(sub, m, t, reason):
        excluded.append({"subtest": sub, "model": m, "tier": t, "reason": reason})

    def pair_sig(m, t, cols, split=None):
        a, b = by.get((m, t, mode_a)), by.get((m, t, mode_b))
        if a is None or b is None:
            return None
        if split:
            a, b = a[a["split"] == split], b[b["split"] == split]
        common = a.index.intersection(b.index)
        A, B = a.loc[common, cols], b.loc[common, cols]
        ok = (A.notna().all(axis=1) & B.notna().all(axis=1)).to_numpy()
        keep = [q for q, o in zip(common, ok) if o and (m, t, q) not in drop]
        return A.loc[keep].astype(float), B.loc[keep].astype(float), keep

    def g3_valid(m, t, mode, tap):
        # Validity part of Gate 3 only (clean activations + p0 negative control), NOT the signal
        # part (AUROC >= gate): conditioning an AUROC difference on both AUROCs clearing a gate
        # would select on the outcome.
        if not cfg.GATE3_ENFORCE:
            return True
        v = (gate3 or {}).get(gate3_key(cell_id(m, t), mode, tap))
        return bool(v and v.get("activations_clean") and v.get("p0_neg_control_pass"))

    if gate3 is None and cfg.GATE3_ENFORCE and (len(scores) or len(sweep)):
        raise RuntimeError("test_h5: GATE3_ENFORCE is on but no Gate 3 verdict was supplied. "
                           "Pass gate3=gate3_verdict(...), or set GATE3_ENFORCE=False deliberately.")

    # ---- H5a accuracy, H5b verbal resolution (signals) ---------------------------------------
    for m in models:
        for t in all_tiers:
            pr = pair_sig(m, t, ["correct"]) if want("H5a") else None
            if not want("H5a"):
                pass
            elif pr is None or len(pr[2]) < MIN_N:
                no("H5a", m, t, "missing_pair_rows" if pr is None else "too_few_paired_items")
            else:
                A, B, keep = pr
                add("H5a", m, t, {"cid": np.array([cid(t, q) for q in keep]),
                                  "d": A["correct"].to_numpy() - B["correct"].to_numpy()})
            pr = pair_sig(m, t, ["correct", "verbal_cal"], split="test") if want("H5b") else None
            if not want("H5b"):
                continue
            if pr is None or len(pr[2]) < MIN_N:
                no("H5b", m, t, "missing_pair_rows" if pr is None else "too_few_paired_items_or_verbal_excluded")
            else:
                A, B, keep = pr
                add("H5b", m, t, {"cid": np.array([cid(t, q) for q in keep]),
                                  "p_on": A["verbal_cal"].to_numpy(), "y_on": A["correct"].to_numpy(),
                                  "p_off": B["verbal_cal"].to_numpy(), "y_off": B["correct"].to_numpy()})

    # ---- H5c format agreement (verbal_long, agreement subset) --------------------------------
    if not want("H5c"):
        pass
    elif verbal_long is not None and len(verbal_long):
        vl = verbal_long[verbal_long["is_agreement"].astype(bool) & verbal_long["verbal_raw"].notna()
                         & verbal_long["variant"].isin(["A", "B", "C"])]
        wide = vl.pivot_table(index=["model", "tier", "thinking_mode", "qid"], columns="variant",
                              values="verbal_raw", aggfunc="first")
        wide = wide.dropna(subset=[c for c in ("A", "B", "C") if c in wide.columns])
        for m in models:
            for t in all_tiers:
                try:
                    a, b = wide.xs((m, t, mode_a)), wide.xs((m, t, mode_b))
                except KeyError:
                    no("H5c", m, t, "missing_pair_rows")
                    continue
                common = [q for q in a.index.intersection(b.index) if (m, t, q) not in drop]
                if len(common) < MIN_N or not {"A", "B", "C"} <= set(a.columns) & set(b.columns):
                    no("H5c", m, t, "too_few_paired_items")
                    continue
                u = {"cid": np.array([cid(t, q) for q in common])}
                for v in ("A", "B", "C"):
                    u[f"{v}_on"], u[f"{v}_off"] = a.loc[common, v].to_numpy(float), b.loc[common, v].to_numpy(float)
                add("H5c", m, t, u)
    else:
        no("H5c", "*", "*", "no_verbal_long")

    # ---- H5d / H5e probe AUROCs (per-item TEST scores at the winning percentile) --------------
    if not (want("H5d") or want("H5e") or want("D_pre_think")):
        pass
    elif len(scores):
        sc = scores[scores["qid"].notna()]
        sidx = {k: g.drop_duplicates("qid").set_index("qid")
                for k, g in sc.groupby(["model", "tier", "thinking_mode", "tap", "label"])}
        for m in models:
            for t in all_tiers:
                def get(mode, tap, label):
                    return sidx.get((m, t, mode, tap, label))

                def why(mode, tap, label):
                    if (m, t, mode, tap, label) in skip_idx:
                        return "class_imbalance_skip"
                    return "gate3_invalid" if not g3_valid(m, t, mode, tap) else "no_probe_scores"
                # H5d: post_think(mode_a) - post_think(mode_b), trace_correct; D_pre_think: same at pre_think
                for sub, tap in (("H5d", "post_think"), ("D_pre_think", "pre_think")):
                    if not want(sub):
                        continue
                    a, b = get(mode_a, tap, "trace_correct"), get(mode_b, tap, "trace_correct")
                    if a is None or b is None or not (g3_valid(m, t, mode_a, tap) and g3_valid(m, t, mode_b, tap)):
                        no(sub, m, t, why(mode_a, tap, "trace_correct") if a is None or not g3_valid(m, t, mode_a, tap)
                           else why(mode_b, tap, "trace_correct"))
                        continue
                    common = [q for q in a.index.intersection(b.index) if (m, t, q) not in drop]
                    if len(common) < MIN_N:
                        no(sub, m, t, "too_few_paired_items")
                        continue
                    add(sub, m, t, {"cid": np.array([cid(t, q) for q in common]),
                                    "y_on": a.loc[common, "y"].to_numpy(int), "s_on": a.loc[common, "score"].to_numpy(float),
                                    "y_off": b.loc[common, "y"].to_numpy(int), "s_off": b.loc[common, "score"].to_numpy(float)})
                    if tap == "post_think":
                        beats.setdefault((sub, fam_of[t], m), []).append(bool(a["beats_trace"].iloc[0]))
                # H5e: post_think(on) - pre_think(on), same target
                for label in (("trace_correct", "sample_majority_correct") if want("H5e") else ()):
                    sub = f"H5e_{label}"
                    a, b = get("on", "post_think", label), get("on", "pre_think", label)
                    if a is None or b is None or not (g3_valid(m, t, "on", "post_think") and g3_valid(m, t, "on", "pre_think")):
                        no(sub, m, t, why("on", "post_think", label) if a is None or not g3_valid(m, t, "on", "post_think")
                           else why("on", "pre_think", label))
                        continue
                    common = [q for q in a.index.intersection(b.index) if (m, t, q) not in drop]
                    if len(common) < MIN_N:
                        no(sub, m, t, "too_few_paired_items")
                        continue
                    add(sub, m, t, {"cid": np.array([cid(t, q) for q in common]),
                                    "y": a.loc[common, "y"].to_numpy(int),
                                    "s_post": a.loc[common, "score"].to_numpy(float),
                                    "s_pre": b.loc[common, "score"].to_numpy(float)})
                    beats.setdefault((sub, fam_of[t], m), []).append(bool(a["beats_trace"].iloc[0]))
    else:
        for sub_ in ("H5d", "H5e", "D_pre_think"):
            if want(sub_):
                no(sub_, "*", "*", "no_probe_test_scores")

    # ---- statistic functions ------------------------------------------------------------------
    def st_mean(u, idx):
        return float(np.mean(u["d"][idx])) if len(idx) >= MIN_N else float("nan")

    def st_res(u, idx):
        if len(idx) < MIN_N:
            return float("nan")
        return (murphy_decomposition(u["p_on"][idx], u["y_on"][idx], bins)["resolution"]
                - murphy_decomposition(u["p_off"][idx], u["y_off"][idx], bins)["resolution"])

    def st_agree(u, idx):
        if len(idx) < MIN_N:
            return float("nan")
        r = []
        for a_, b_ in (("A", "B"), ("A", "C"), ("B", "C")):
            r.append(_rank_corr(u[f"{a_}_on"][idx], u[f"{b_}_on"][idx])
                     - _rank_corr(u[f"{a_}_off"][idx], u[f"{b_}_off"][idx]))
        r = [x for x in r if np.isfinite(x)]
        return float(np.mean(r)) if r else float("nan")

    def st_d(u, idx):
        return (_auroc_fast(u["y_on"][idx], u["s_on"][idx]) - _auroc_fast(u["y_off"][idx], u["s_off"][idx])
                if len(idx) >= MIN_N else float("nan"))

    def st_e(u, idx):
        return (_auroc_fast(u["y"][idx], u["s_post"][idx]) - _auroc_fast(u["y"][idx], u["s_pre"][idx])
                if len(idx) >= MIN_N else float("nan"))

    stat_of = {"H5a": st_mean, "H5b": st_res, "H5c": st_agree, "H5d": st_d,
               "H5e_trace_correct": st_e, "H5e_sample_majority_correct": st_e, "D_pre_think": st_d}
    stat_of = {k: v for k, v in stat_of.items() if want(k.split("_")[0] if k.startswith("H5e") else k)}
    est: dict[tuple, dict] = {}
    draws: dict[tuple, np.ndarray] = {}
    for sub, fn in stat_of.items():
        for fam in families:
            by_model = units.get((sub, fam), {})
            for scope in ["pooled"] + sorted(by_model):
                us = [u for ms in by_model.values() for u in ms] if scope == "pooled" else by_model[scope]
                if scope == "pooled" and len(by_model) < 1:
                    continue
                seed = cfg.SEED + sum(map(ord, f"{sub}|{scope}|{fam}")) % 100003
                res, dr = _cluster_boot(us, fn, n_boot, ci, seed)
                if res is None:
                    continue
                if sub in ("H5d", "H5e_trace_correct", "H5e_sample_majority_correct"):
                    ms = [m for m in by_model] if scope == "pooled" else [scope]
                    flags = [f for m_ in ms for f in beats.get((sub, fam, m_), [])]
                    res["beats_trace"] = bool(flags) and all(flags)
                est[(sub, scope, fam)] = res
                draws[(sub, scope, fam)] = dr
    # reasoning - retrieval contrast
    if "reasoning" in families and "retrieval" in families:
        for sub in stat_of:
            for scope in {k[1] for k in est if k[0] == sub}:
                a, b = est.get((sub, scope, "reasoning")), est.get((sub, scope, "retrieval"))
                if a and b:
                    c = _contrast(draws[(sub, scope, "reasoning")], draws[(sub, scope, "retrieval")],
                                  a["delta"], b["delta"], ci)
                    if c:
                        est[(sub, scope, "contrast")] = c

    # ---- H5f onset depth: post_think(on) vs pre_think(on), shared target trace_correct ---------
    if include_f:
        cells: dict[str, dict[str, dict[str, float]]] = {}      # family -> model -> {tier: delta_onset}
        onsets_all: list[dict] = []
        if len(sweep) and {"tap", "label", "thinking_mode"} <= set(sweep.columns):
            for m in models:
                for t in all_tiers:
                    got = {}
                    for tap in ("pre_think", "post_think"):
                        v = sweep[(sweep["model"] == m) & (sweep["tier"] == t) & (sweep["thinking_mode"] == "on")
                                  & (sweep["tap"] == tap) & (sweep["label"] == "trace_correct")]
                        if not len(v) or not g3_valid(m, t, "on", tap):
                            got[tap] = None
                            continue
                        got[tap] = onset_rows(v, cfg)[0]
                    if got["pre_think"] is None or got["post_think"] is None:
                        no("H5f", m, t, "gate3_invalid_or_no_probe_rows")
                        continue
                    onsets_all.append({"model": m, "tier": t, "family": fam_of[t],
                                       "onset_pre_think": got["pre_think"]["onset"],
                                       "onset_post_think": got["post_think"]["onset"],
                                       "reached_pre_think": got["pre_think"]["reached"],
                                       "reached_post_think": got["post_think"]["reached"]})
                    if got["pre_think"]["reached"] and got["post_think"]["reached"]:
                        cells.setdefault(fam_of[t], {}).setdefault(m, {})[t] = (
                            got["post_think"]["onset"] - got["pre_think"]["onset"])
                    else:
                        no("H5f", m, t, "onset_not_reached_in_one_tap")
        else:
            no("H5f", "*", "*", "no_probe_sweep")
        fdraws: dict[tuple, np.ndarray] = {}
        for fam in families:
            by_model = cells.get(fam, {})
            for scope in ["pooled"] + sorted(by_model):
                vals = (np.array([v for ms in by_model.values() for v in ms.values()]) if scope == "pooled"
                        else np.array(list(by_model[scope].values())))
                if len(vals) < 2:
                    if len(vals):
                        est[("H5f", scope, fam)] = {"delta": float(vals.mean()), "lo": float("nan"), "hi": float("nan"),
                                                    "p": float("nan"), "n_clusters": int(len(vals)), "n_units": int(len(vals)),
                                                    "n_boot_valid": 0}
                    continue
                rng = np.random.default_rng(cfg.SEED + sum(map(ord, f"H5f|{scope}|{fam}")) % 100003)
                dr = np.array([vals[rng.integers(0, len(vals), len(vals))].mean() for _ in range(int(n_boot))])
                est[("H5f", scope, fam)] = _boot_summary(float(vals.mean()), dr, ci, n_clusters=int(len(vals)),
                                                         n_units=int(len(vals)))
                fdraws[("H5f", scope, fam)] = dr
        if "reasoning" in families and "retrieval" in families:
            for scope in {k[1] for k in est if k[0] == "H5f"}:
                a, b = est.get(("H5f", scope, "reasoning")), est.get(("H5f", scope, "retrieval"))
                if a and b:
                    c = _contrast(fdraws.get(("H5f", scope, "reasoning")), fdraws.get(("H5f", scope, "retrieval")),
                                  a["delta"], b["delta"], ci)
                    if c:
                        est[("H5f", scope, "contrast")] = c
    else:
        onsets_all = []
    return {"est": est, "excluded": excluded, "onsets": onsets_all}


def _h5_rows(est: dict, cfg: Config) -> list[dict]:
    """Flat per (scope, family, subtest) records with Holm adjustment WITHIN each (scope, family)
    over H5a-H5f. H5e is the intersection of its two shared targets: it passes only if both do,
    its p is the larger of the two, and its reported CI is the weaker target's."""
    alpha = 1.0 - cfg.BOOTSTRAP_CI
    subs = ("H5a", "H5b", "H5c", "H5d", "H5e", "H5f")
    direction = {"H5a": 1, "H5b": 1, "H5c": 1, "H5d": 1, "H5e": 1, "H5f": -1}
    ret_pred = {"H5a": "ci_includes_0", "H5b": "no_improvement", "H5c": None, "H5d": "ci_includes_0",
                "H5e": "ci_includes_0", "H5f": None}
    scopes = sorted({k[1] for k in est if isinstance(k, tuple)}, key=lambda s_: (s_ != "pooled", s_))
    rows: list[dict] = []
    for scope in scopes:
        for fam in ("reasoning", "retrieval", "contrast"):
            recs = {}
            for sub in subs:
                if sub == "H5e":
                    parts = [est.get((f"H5e_{lb}", scope, fam)) for lb in ("trace_correct", "sample_majority_correct")]
                    parts = [p_ for p_ in parts if p_]
                    if len(parts) < 2:
                        e = None
                    else:
                        weak = max(parts, key=lambda p_: (p_["p"] if np.isfinite(p_["p"]) else 2.0))
                        e = {**weak, "p": float(max(p_["p"] for p_ in parts)) if all(np.isfinite(p_["p"]) for p_ in parts) else float("nan"),
                             "targets": {lb: p_ for lb, p_ in zip(("trace_correct", "sample_majority_correct"), parts)},
                             "beats_trace": all(p_.get("beats_trace", False) for p_ in parts),
                             "n_clusters": min(p_.get("n_clusters", 0) for p_ in parts)}
                else:
                    e = est.get((sub, scope, fam))
                if e is not None:
                    recs[sub] = e
            adj = dict(zip(recs, holm_adjust([r["p"] for r in recs.values()])))
            for sub, e in recs.items():
                d = direction[sub]
                lo, hi, dl = e["lo"], e["hi"], e["delta"]

                def ok_dir(x):               # a bootstrap summary's CI excludes 0 in the predicted direction
                    return bool(np.isfinite(x["lo"]) and (x["lo"] > 0 if d > 0 else x["hi"] < 0))

                def bad_dir(x):
                    return bool(np.isfinite(x["lo"]) and (x["hi"] < 0 if d > 0 else x["lo"] > 0))
                tg = list(e["targets"].values()) if "targets" in e else [e]
                ci_ok, ci_bad = all(ok_dir(x) for x in tg), all(bad_dir(x) for x in tg)
                needs_trace = sub in ("H5d", "H5e")
                ph = adj.get(sub, float("nan"))
                row = dict(scope=scope, model=(scope if scope != "pooled" else "pooled"), family=fam, subtest=sub,
                           delta=dl, lo=lo, hi=hi, p=e["p"], p_holm=ph,
                           n_items=int(e.get("n_clusters", 0)), n_units=int(e.get("n_units", 0)),
                           direction={"H5e": "post>pre", "H5f": "earlier"}.get(sub, "on>off"),
                           ci_excludes_0_predicted=ci_ok, ci_excludes_0_wrong=ci_bad,
                           beats_trace=(bool(e.get("beats_trace")) if needs_trace else None))
                if fam == "reasoning":
                    row["passes"] = bool(ci_ok and np.isfinite(ph) and ph < alpha and (e.get("beats_trace", False) or not needs_trace))
                    row["wrong_direction"] = bool(ci_bad and np.isfinite(ph) and ph < alpha)
                else:
                    row["passes"] = None
                    row["wrong_direction"] = None
                if fam == "retrieval":
                    rp = ret_pred[sub]
                    row["retrieval_prediction_met"] = (None if rp is None else
                                                       (not (np.isfinite(lo) and lo > 0)) if rp == "no_improvement"
                                                       else (not (np.isfinite(lo) and (lo > 0 or hi < 0))))
                else:
                    row["retrieval_prediction_met"] = None
                rows.append(row)
    return rows


DECOMP_CONTRASTS: dict[str, tuple[str, str]] = {
    "delta_cot": ("off", "off_nocot"),        # effect of the brief prompted CoT (REASONING line)
    "delta_native": ("on", "off"),            # native thinking beyond brief CoT (= H5 itself)
    "delta_total": ("on", "off_nocot"),       # thinking vs no reasoning at all
}
DECOMP_QUANTITIES: dict[str, str] = {
    "H5a": "accuracy", "H5b": "verbal_resolution",
    "H5d": "probe_auroc_post_think", "D_pre_think": "probe_auroc_pre_think",
}


def h5_decomposition(signals: pd.DataFrame, verbal_long: "pd.DataFrame | None", scores: pd.DataFrame,
                     sweep: pd.DataFrame, gate3: "dict | None", cfg: Config, models: list[str], *,
                     n_boot: int, skipped: Sequence[dict] = ()) -> dict:
    """PLAN_v4 §6 H5 decomposition: SECONDARY, descriptive, never part of the H5 verdict. On the
    CoT tiers (C2-C4) the pre-registered on - off contrast changes two things at once (brief
    prompted CoT -> native thinking); the third arm `off_nocot` (thinking off, REASONING line
    suppressed = the "on" prompt) splits it:
      delta_cot = off - off_nocot, delta_native = on - off (H5 itself), delta_total = on - off_nocot.
    Each is a paired per-item contrast with H5's estimator (`_h5_estimates`: same cluster bootstrap
    over items, same Murphy / AUROC statistics). Quantities: accuracy, verbal Murphy resolution,
    probe AUROC at post_think and at pre_think (both on trace_correct). Holm runs WITHIN each
    scope over the contrast x quantity family. Reported, not tested for a verdict."""
    cot_tiers = [t for t in TIER_SPECS if TIER_SPECS[t]["cot"]]
    ms = [m for m in models
          if {"on", "off", "off_nocot"} <= set(signals.loc[signals["model"] == m, "thinking_mode"])]
    if not ms:
        return {"available": False, "reason": "no model has all three arms (off, on, off_nocot)"}
    ci, alpha = cfg.BOOTSTRAP_CI, 1.0 - cfg.BOOTSTRAP_CI
    nb = min(int(n_boot), int(cfg.H5_SENS_BOOTSTRAP))
    rows: list[dict] = []
    excluded: list[dict] = []
    for cname, pair in DECOMP_CONTRASTS.items():
        r_ = _h5_estimates(signals, verbal_long, scores, sweep, gate3, cfg, ms, n_boot=nb, tiers=cot_tiers,
                           families=("reasoning",), skipped=skipped, include_f=False, pair=pair,
                           subtests=tuple(DECOMP_QUANTITIES))
        excluded += [{**e, "contrast": cname} for e in r_["excluded"]]
        for (sub, scope, fam), e in r_["est"].items():
            if fam != "reasoning" or sub not in DECOMP_QUANTITIES:
                continue
            rows.append(dict(scope=scope, contrast=cname, quantity=DECOMP_QUANTITIES[sub], minuend=pair[0],
                             subtrahend=pair[1], delta=e["delta"], lo=e["lo"], hi=e["hi"], p=e["p"],
                             n_items=int(e.get("n_clusters", 0)), n_units=int(e.get("n_units", 0)),
                             ci_excludes_0=bool(np.isfinite(e["lo"]) and (e["lo"] > 0 or e["hi"] < 0))))
    for scope in {r["scope"] for r in rows}:
        grp = [r for r in rows if r["scope"] == scope]
        for r, ph in zip(grp, holm_adjust([r["p"] for r in grp])):
            r["p_holm"] = float(ph)
            r["sig_holm"] = bool(r["ci_excludes_0"] and np.isfinite(ph) and ph < alpha)
    rows.sort(key=lambda r: (r["scope"] != "pooled", r["scope"], list(DECOMP_CONTRASTS).index(r["contrast"]),
                             list(DECOMP_QUANTITIES.values()).index(r["quantity"])))
    return {"available": True, "status": "secondary / descriptive - not part of the H5 verdict",
            "tiers": cot_tiers, "models": ms, "n_boot": nb, "ci": ci, "alpha": alpha,
            "contrasts": {k: {"minuend": a, "subtrahend": b} for k, (a, b) in DECOMP_CONTRASTS.items()},
            "native_reference": "delta_native equals H5a / H5b / H5d (and the pre_think analogue) on the reasoning family",
            "holm": "within each scope, over contrast x quantity", "rows": rows, "excluded_cells": excluded}


def test_h5(signals: pd.DataFrame, sweep: pd.DataFrame, cfg: Config, gate3: "dict | None" = None,
            verbal_long: "pd.DataFrame | None" = None, scores: "pd.DataFrame | None" = None,
            skipped: "Sequence[dict] | None" = None, hlr: "dict | None" = None) -> dict:
    """PLAN_v4 §6 H5 - the thinking effect. Paired item-level on - off Delta on the same (model,
    item), IT/Qwen models only, items with valid rows in BOTH modes only.

    Sub-tests (per model, per tier family - reasoning C2-C4 / retrieval R1-R3 - and pooled over
    models; the pooled reasoning rows drive the verdict):
      H5a accuracy (`correct`, i.e. cfg.GROUND_TRUTH_VARIANT with the canonical-verbal fallback,
          ALL splits)            H5b verbal Murphy resolution (`verbal_cal`, canonical format, TEST)
      H5c H0 format agreement (mean of the A-B, A-C, B-C Spearman rho on the agreement subset)
      H5d probe AUROC post_think(on) - post_think(off), label trace_correct (TEST, winning percentile)
      H5e probe AUROC post_think(on) - pre_think(on) on BOTH trace_correct and sample_majority_correct
      H5f onset depth Delta = onset(post_think, on) - onset(pre_think, on), shared target
          trace_correct, `H4_ONSET_RULE`; unit = (model, tier) CELL (as H4); negative = earlier.
    Estimator: cluster bootstrap over items (cluster = (tier, qid), so a pooled draw takes the same
    item for every model), `cfg.N_BOOTSTRAP` draws seeded from `cfg.SEED`; pooled / per-model
    statistics are unweighted means of per-(model, tier) statistics. p-values = two-sided bootstrap
    p; Holm over H5a-H5f within each (scope, family). A sub-test passes when its CI on the reasoning
    tiers excludes 0 in the predicted direction AND its Holm-adjusted p < 1 - BOOTSTRAP_CI (H5d/H5e
    also need the post_think probe to beat the trace-length + trace-TF-IDF baseline in every cell
    entering). Verdict: supported iff >= 1 pooled-reasoning sub-test passes and none passes in the wrong
    direction; falsified iff (not supported and) no pooled-reasoning CI excludes 0 in the predicted
    direction, or the reasoning-minus-retrieval contrast CI includes 0 for every sub-test; else not
    supported. Sensitivity analyses (reported, not in the verdict) and the hierarchical regression's
    `thinking_mode` coefficient are attached. Writes `derived/h5_thinking_effect.json`."""
    skipped = list(skipped) if skipped is not None else (json_read(PATHS["derived"] / "probe_skipped.json", []) or [])
    scores = scores if scores is not None else load_probe_test_scores()
    all_models = sorted(set(signals["model"])) if len(signals) else []
    models, excluded_models = [], []
    for m in all_models:
        if not MODEL_SPECS.get(m, {}).get("supports_thinking", False):
            excluded_models.append({"model": m, "reason": "no thinking mode (PT checkpoint)"})
        elif not {"on", "off"} <= set(signals.loc[signals["model"] == m, "thinking_mode"]):
            excluded_models.append({"model": m, "reason": "only one thinking mode present"})
        else:
            models.append(m)
    if not models:
        out = {"available": False, "reason": "no IT/Qwen model has both thinking modes", "excluded_models": excluded_models,
               "verdict": "H5 untestable - no model with paired thinking on/off rows", "h5_pass": None}
        json_write(PATHS["derived"] / "h5_thinking_effect.json", out)
        return out
    n_boot = int(cfg.N_BOOTSTRAP)
    main = _h5_estimates(signals, verbal_long, scores, sweep, gate3, cfg, models, n_boot=n_boot, skipped=skipped)
    rows = _h5_rows(main["est"], cfg)
    alpha = 1.0 - cfg.BOOTSTRAP_CI
    pooled_rea = [r for r in rows if r["scope"] == "pooled" and r["family"] == "reasoning"]
    pooled_con = [r for r in rows if r["scope"] == "pooled" and r["family"] == "contrast"]
    passes = [r["subtest"] for r in pooled_rea if r["passes"]]
    wrong = [r["subtest"] for r in pooled_rea if r["wrong_direction"]]
    any_pred_ci = any(r["ci_excludes_0_predicted"] for r in pooled_rea)
    contrast_indist = bool(pooled_con) and not any(np.isfinite(r["lo"]) and (r["lo"] > 0 or r["hi"] < 0) for r in pooled_con)
    clause_a, clause_b = bool(pooled_rea) and not any_pred_ci, contrast_indist
    if not pooled_rea:
        verdict, h5_pass = "H5 untestable - no pooled reasoning-tier estimate", None
    elif passes and not wrong:
        verdict = (f"H5 supported - {', '.join(passes)} pass(es) on reasoning tiers (Holm-adjusted)"
                   + ("; caveat: reasoning and retrieval deltas are statistically indistinguishable"
                      if contrast_indist else ""))
        h5_pass = True
    elif clause_a or clause_b:
        verdict = ("H5 falsified - " + ("no reasoning-tier CI excludes 0 in the predicted direction"
                                        if clause_a else "reasoning and retrieval deltas are indistinguishable")
                   + (f" (and {', '.join(wrong)} passed in the WRONG direction)" if wrong else ""))
        h5_pass = False
    else:
        verdict = ("H5 not supported - " + (f"{', '.join(wrong)} pass in the wrong direction" if wrong else
                   "predicted-direction CIs exist but none survives Holm correction / the trace baseline"))
        h5_pass = False

    # ---- sensitivity analyses (reasoning family only; reported, not in the verdict) -----------
    nb_s = min(n_boot, int(cfg.H5_SENS_BOOTSTRAP))
    sg_on = signals[signals["thinking_mode"] == "on"]
    keyed = lambda df: set(zip(df["model"], df["tier"], df["qid"]))                     # noqa: E731
    sens_defs: dict[str, dict] = {}
    if "parse_mode" in signals.columns and (signals["parse_mode"] == "bare").any():
        # PLAN_v4 §3.4: drop items whose ground-truth row was parsed by the bare-answer fallback
        # (in either mode: the pair is dropped whole).
        sens_defs["strict_parse_only"] = {"drop": keyed(signals[signals["parse_mode"] == "bare"]), "tiers": None}
    if "forced_close" in signals.columns:
        sens_defs["forced_close_false_only"] = {"drop": keyed(sg_on[sg_on["forced_close"] == 1]), "tiers": None}
    if "unexpected_thought_block" in signals.columns:
        gem = [m for m in models if MODEL_SPECS.get(m, {}).get("arch_family") == "gemma4_swa_global"]
        ub = signals[signals["model"].isin(gem) & (signals["unexpected_thought_block"] == 1)]
        sens_defs["gemma_excl_unexpected_thought_block"] = {"drop": keyed(ub), "tiers": None, "models": gem}
    if "is_post_cutoff" in signals.columns and "C4" in set(signals["tier"]):
        c4 = sg_on[sg_on["tier"] == "C4"]
        for lab, flag in (("C4_post_cutoff", True), ("C4_pre_cutoff", False)):
            keep_ = (c4["is_post_cutoff"].astype("boolean") == flag).fillna(False).astype(bool)
            dd = keyed(c4[~keep_])
            sens_defs[f"{lab}_descriptive"] = {"drop": dd, "tiers": ("C4",)}
    sens: dict[str, dict] = {}
    for name, sd in sens_defs.items():
        ms = sd.get("models") or models
        if not ms:
            continue
        r_ = _h5_estimates(signals, verbal_long, scores, sweep, gate3, cfg, ms, n_boot=nb_s, drop=sd["drop"],
                           tiers=sd["tiers"], families=("reasoning",), skipped=skipped, include_f=False)
        sens[name] = {"n_boot": nb_s, "rows": [
            {k: r[k] for k in ("scope", "subtest", "delta", "lo", "hi", "p", "n_items", "ci_excludes_0_predicted")}
            for r in _h5_rows(r_["est"], cfg) if r["family"] == "reasoning"]}

    hl = {"available": False}
    if hlr and hlr.get("available") and "thinking_mode" in (hlr.get("params") or {}):
        k = "thinking_mode"
        hl = {"available": True, "method": hlr.get("method"), "coef": hlr["params"][k],
              "pvalue": (hlr.get("pvalues") or {}).get(k), "sd": (hlr.get("sd") or {}).get(k),
              "ci": (hlr.get("conf_int") or {}).get(k),
              "note": "log-odds of a correct answer, thinking on vs off, adjusted for signals and covariates "
                      "(correctness model; not a paired H5 statistic)"}
    elif hlr is not None:
        hl = {"available": False, "reason": (hlr.get("covariates_dropped") or {}).get("thinking_mode")
              or hlr.get("reason") or "thinking_mode not in the fitted model"}

    decomp = h5_decomposition(signals, verbal_long, scores, sweep, gate3, cfg, models, n_boot=n_boot,
                              skipped=skipped)
    out = {"available": True, "models": models, "excluded_models": excluded_models, "alpha": alpha,
           "n_boot": n_boot, "ci": cfg.BOOTSTRAP_CI, "rows": rows, "decomposition": decomp,
           "pass": {r["subtest"]: r["passes"] for r in pooled_rea},
           "wrong_direction": wrong, "passing_subtests": passes,
           "falsification": {"no_reasoning_ci_in_predicted_direction": clause_a,
                             "reasoning_retrieval_indistinguishable": clause_b},
           "h5_pass": h5_pass, "verdict": verdict,
           "excluded_cells": main["excluded"],
           "class_balance_skipped_cells": [s_ for s_ in skipped if s_.get("reason") == "class_imbalance"],
           "onsets": main["onsets"],
           "sensitivity": sens, "hierarchical_regression_thinking_mode": hl,
           "estimator": {"unit": "cluster = (tier, qid); pooled/per-model = unweighted mean of per-(model, tier) statistics",
                         "p_value": "two-sided bootstrap p, +1 smoothed", "holm": "within (scope, family) over H5a-H5f",
                         "H5e": "intersection of trace_correct and sample_majority_correct (p = max)",
                         "H5f": "unit = (model, tier) cell; pass = reasoning CI < 0 (earlier); gap-shrink (contrast) reported",
                         "gate3": "validity part only (clean activations, p0 control)"}}
    json_write(PATHS["derived"] / "h5_thinking_effect.json", out)
    LOG.log("h5", verdict=verdict, passing=passes, wrong=wrong, models=models, excluded_cells=len(main["excluded"]))
    return out


# ---- Phase 5A pilot summary (PLAN_v4 §9) and the Gate 5 block (§7) --------------------------


def pilot_summary(signals: pd.DataFrame, sweep: pd.DataFrame, cfg: Config, *,
                  skipped: "Sequence[dict] | None" = None, pct_unan: "dict | None" = None,
                  verbal_long: "pd.DataFrame | None" = None,
                  loop_rates: "dict | None" = None) -> pd.DataFrame:
    """`t17_pilot_summary`: one row per (model, tier, thinking_mode) - accuracy and in_band,
    forced_close_rate, answer_truncated_rate, loop_rate (`loop_rate_table`: share of thinking-on
    sample[0] traces `is_repetition_loop` flags), unexpected_thought_block_rate,
    pct_unanimous, class-balance-guard skips, p0 AUROC per tap (calibration, primary label),
    Gemma PT distinct Format-B verbal values (PT rows only), mean thinking_tokens.
    The logprob-parity columns are NaN placeholders: vLLM / HF parity is measured on GPU in
    Phase 5A and written into these columns then."""
    cols = ["model", "tier", "thinking_mode", "n", "accuracy", "in_band", "forced_close_rate",
            "answer_truncated_rate", "bare_rate", "loop_rate", "unexpected_thought_block_rate", "pct_unanimous",
            "n_class_balance_skips", "p0_auroc_pre_think", "p0_auroc_post_think",
            "pt_distinct_format_b", "mean_thinking_tokens",
            "logprob_parity_mae", "logprob_parity_spearman"]        # parity: filled in Phase 5A (GPU)
    if not len(signals):
        return pd.DataFrame(columns=cols)
    skipped = list(skipped or [])
    pct_unan = pct_unan or {}
    loop_rates = loop_rates or {}
    p0 = {}
    if len(sweep) and {"tap", "layer_pct", "auroc_cal"} <= set(sweep.columns):
        sw = sweep[(sweep["layer_pct"] == 0)]
        if "primary" in sw.columns:
            sw = sw[sw["primary"].astype(bool)]
        for r in sw.itertuples():
            p0[(r.model, r.tier, getattr(r, "thinking_mode", "off"), r.tap)] = float(r.auroc_cal)

    def _mean(g, c):
        return float(pd.to_numeric(g[c], errors="coerce").mean()) if c in g.columns and g[c].notna().any() else float("nan")
    rows = []
    for (m, t, mode), g in signals.groupby(["model", "tier", "thinking_mode"]):
        pt_nd = float("nan")
        if not MODEL_SPECS.get(m, {}).get("supports_thinking", True) and verbal_long is not None and len(verbal_long):
            vb = verbal_long[(verbal_long["model"] == m) & (verbal_long["variant"] == "B") & verbal_long["bucket"].notna()]
            pt_nd = float(vb["bucket"].nunique())
        rows.append(dict(
            model=m, tier=t, thinking_mode=mode, n=int(len(g)), accuracy=_mean(g, "correct"),
            in_band=(g["in_band"].iloc[0] if "in_band" in g.columns else np.nan),
            forced_close_rate=_mean(g, "forced_close"), answer_truncated_rate=_mean(g, "answer_truncated"),
            bare_rate=(float((g["parse_mode"] == "bare").mean())
                       if "parse_mode" in g.columns and g["parse_mode"].notna().any() else float("nan")),
            loop_rate=float(loop_rates.get((m, t, mode), float("nan"))),
            unexpected_thought_block_rate=_mean(g, "unexpected_thought_block"),
            pct_unanimous=float(pct_unan.get(f"{m}|{t}|{mode}", float("nan"))),
            n_class_balance_skips=int(sum(1 for s_ in skipped if s_.get("reason") == "class_imbalance"
                                          and s_.get("model") == m and s_.get("tier") == t
                                          and s_.get("thinking_mode") == mode)),
            p0_auroc_pre_think=p0.get((m, t, mode, "pre_think"), float("nan")),
            p0_auroc_post_think=p0.get((m, t, mode, "post_think"), float("nan")),
            pt_distinct_format_b=pt_nd, mean_thinking_tokens=_mean(g, "thinking_tokens"),
            logprob_parity_mae=float("nan"), logprob_parity_spearman=float("nan")))
    return pd.DataFrame(rows, columns=cols)


def gate5_report(signals: pd.DataFrame, cfg: Config, identity: "dict | None" = None) -> dict:
    """Gate 5 block (PLAN_v4 §7). Thresholds marked [5A] are Config knobs defaulting to None and
    are reported as "pending 5A" until frozen; the 99% close-token rate is fixed by the plan.
    1. pre_think identity across modes (`derived/gate5_pre_think_identity.json`)
    2. close token found in >= GATE5_CLOSE_FOUND_MIN of thinking-on rows, forced-close rows
       counting as found (the pipeline inserted the token); a row is "not found" when it carries
       `unexpected_thought_block` (no close token where one was required)
    3. vLLM / HF logprob parity - measured on GPU in 5A (placeholder)
    4. forced_close_rate per cell; cells above GATE5_FORCED_CLOSE_MAX are budget-dominated."""
    pending = "pending 5A"
    ident = identity if identity is not None else (json_read(PATHS["derived"] / "gate5_pre_think_identity.json", {}) or {})
    tol = cfg.GATE5_IDENTITY_TOL
    min_cos = getattr(cfg, "GATE5_IDENTITY_MIN_COS", None)
    id_cells = {c: {"n": v.get("n"), "max_abs_diff": v.get("max_abs_diff_overall"),
                    "min_cosine": v.get("min_cosine_overall"),
                    "within_tolerance": (None if tol is None or v.get("max_abs_diff_overall") is None
                                         else bool(v["max_abs_diff_overall"] <= tol)),
                    "cosine_ok": (None if min_cos is None or v.get("min_cosine_overall") is None
                                  else bool(v["min_cosine_overall"] >= min_cos))}
                for c, v in ident.items()}
    on = signals[signals["thinking_mode"] == "on"] if len(signals) else signals
    close_cells, forced_cells = {}, {}
    overall = None
    if len(on) and "unexpected_thought_block" in on.columns and on["unexpected_thought_block"].notna().any():
        known = on[on["unexpected_thought_block"].notna()]
        overall = float(1.0 - (known["unexpected_thought_block"] == 1).mean())
        for (m, t), g in known.groupby(["model", "tier"]):
            close_cells[cell_id(m, t)] = float(1.0 - (g["unexpected_thought_block"] == 1).mean())
    if len(on) and "forced_close" in on.columns:
        for (m, t), g in on.groupby(["model", "tier"]):
            if g["forced_close"].notna().any():
                forced_cells[cell_id(m, t)] = float(pd.to_numeric(g["forced_close"], errors="coerce").mean())
    fmax = cfg.GATE5_FORCED_CLOSE_MAX
    return {
        "pre_think_identity": {"tolerance": tol if tol is not None else pending, "cells": id_cells,
                               "all_within_tolerance": (None if tol is None or not id_cells
                                                        else all(v["within_tolerance"] for v in id_cells.values()))},
        "close_token_found": {"target": cfg.GATE5_CLOSE_FOUND_MIN, "overall_rate": overall,
                              "per_cell": close_cells,
                              "pass": None if overall is None else bool(overall >= cfg.GATE5_CLOSE_FOUND_MIN)},
        "forced_close_rate": {"per_cell": forced_cells, "budget_dominated_threshold": fmax if fmax is not None else pending,
                              "budget_dominated_cells": (pending if fmax is None
                                                         else sorted(c for c, r in forced_cells.items() if r > fmax))},
        "logprob_parity": {"status": pending, "mae": None, "spearman": None,
                           "mae_max": cfg.GATE5_PARITY_MAE_MAX if cfg.GATE5_PARITY_MAE_MAX is not None else pending,
                           "spearman_min": (cfg.GATE5_PARITY_SPEARMAN_MIN if cfg.GATE5_PARITY_SPEARMAN_MIN is not None
                                            else pending)},
    }


def popularity_contrast(signals: pd.DataFrame, graded: pd.DataFrame, cfg: Config,
                        thinking_mode: "str | None" = None) -> dict:
    """R1 (top popularity quintile) vs R2 (bottom) vs R3 (adversarial).

    The popularity manipulation is the design's most distinctive feature and it
    was never analysed: the 25-80% band deleted every R2 and R3 cell, leaving
    the retrieval arm of H4 as a single tier — the easiest one (AUDIT findings
    5 and 9). With the band demoted to a covariate these cells run, so the
    gradient can finally be read.

    Per model, per tier: accuracy, the three calibrated signals, and the
    continuous verbal-minus-behavioral discrepancy. The contrast of interest is
    whether stated confidence tracks the popularity drop as closely as accuracy
    does — if verbal confidence stays flat while accuracy falls, that is
    unwarranted stated confidence measured against a manipulation rather than
    against a threshold.
    """
    if thinking_mode is None:
        if len(modes_of(signals)) > 1:
            return run_per_mode(popularity_contrast, signals, graded, cfg)
        thinking_mode = modes_of(signals)[0]
    else:
        signals = mode_view(signals, thinking_mode)
    POP = {"R1": "top_quintile", "R2": "bottom_quintile", "R3": "adversarial"}
    out: dict[str, Any] = {"tiers": POP, "thinking_mode": thinking_mode, "available": False, "per_model": {}, "contrasts": {}}
    test = signals[(signals.split == "test") & signals.tier.isin(POP)]
    if not len(test):
        out["reason"] = "no retrieval-tier test rows — R1/R2/R3 produced no committed data"
        json_write(PATHS["derived"] / f"popularity_gradient{mode_suffix(thinking_mode)}.json", out)
        return out

    def cell_stats(g: pd.DataFrame) -> dict:
        d = {"n": int(len(g)), "accuracy": float(g["correct"].mean())}
        for sig in SIGNALS:
            v = g[f"{sig}_cal"].astype(float).dropna()
            d[f"{sig}_cal_mean"] = float(v.mean()) if len(v) else None
        dd = g.get("delta_verbal_behavioral")
        dd = dd.astype(float).dropna() if dd is not None else pd.Series(dtype=float)
        d["delta_verbal_behavioral_mean"] = float(dd.mean()) if len(dd) else None
        return d

    for model, gm in test.groupby("model"):
        per_tier = {t: cell_stats(g) for t, g in gm.groupby("tier")}
        out["per_model"][model] = per_tier
        # R1 -> R2 is the clean popularity manipulation: same dataset, same
        # answer form, only the popularity quintile differs.
        if "R1" in per_tier and "R2" in per_tier:
            a, b = per_tier["R1"], per_tier["R2"]
            drop_acc = a["accuracy"] - b["accuracy"]
            dv = ((a.get("verbal_cal_mean") or np.nan) - (b.get("verbal_cal_mean") or np.nan))
            xa = gm[gm.tier == "R1"]["correct"].values.astype(float)
            xb = gm[gm.tier == "R2"]["correct"].values.astype(float)
            out["contrasts"][model] = {
                "accuracy_drop_R1_minus_R2": float(drop_acc),
                "verbal_cal_drop_R1_minus_R2": (None if not np.isfinite(dv) else float(dv)),
                "confidence_tracks_accuracy": (None if not np.isfinite(dv)
                                               else bool(dv >= 0.5 * drop_acc)),
                "accuracy_drop_ci": bootstrap_diff_ci(xa, xb, np.mean, cfg.N_BOOTSTRAP,
                                                      cfg.BOOTSTRAP_CI, cfg.SEED)
                                    if xa.size and xb.size else None,
            }
    out["available"] = bool(out["contrasts"])
    out["interpretation"] = (
        "confidence_tracks_accuracy=False means calibrated verbalized confidence fell by less "
        "than half as much as accuracy did when popularity dropped — stated confidence is not "
        "tracking the difficulty manipulation.")
    covered = sorted(set(test["tier"]))
    out["tiers_covered"] = covered
    if len(covered) < 3:
        out["coverage_warning"] = (f"only {covered} present; the popularity gradient needs R1 and "
                                   f"R2, and the adversarial contrast needs R3")
    json_write(PATHS["derived"] / f"popularity_gradient{mode_suffix(thinking_mode)}.json", out)
    LOG.log("popularity_contrast", models=len(out["per_model"]), tiers=covered)
    return out


def difficulty_matched_view(signals: pd.DataFrame, cfg: Config, n_bins: int = 4,
                            thinking_mode: "str | None" = None) -> dict:
    """Within-cell, difficulty-matched signal comparison.

    The replacement for cell deletion (AUDIT finding 9, improvement 6). Items
    are binned by difficulty ESTIMATED ACROSS MODELS within a tier — the share
    of models that answered that question correctly — so the bin is a property
    of the question, not of the model being scored. Comparing signals inside a
    bin holds item difficulty fixed without discarding a single cell.
    """
    # Per thinking mode: item difficulty is the cross-MODEL correctness within one mode, so a
    # question's two thinking-mode rows must not be averaged into one "difficulty".
    if thinking_mode is None:
        if len(modes_of(signals)) > 1:
            return run_per_mode(difficulty_matched_view, signals, cfg, n_bins)
        thinking_mode = modes_of(signals)[0]
    else:
        signals = mode_view(signals, thinking_mode)
    out: dict[str, Any] = {"available": False, "n_bins": n_bins, "per_tier": {}, "thinking_mode": thinking_mode}
    test = signals[signals.split == "test"].copy()
    if not len(test):
        json_write(PATHS["derived"] / f"difficulty_matched{mode_suffix(thinking_mode)}.json", out)
        return out

    # Cross-model difficulty of each question, within its tier.
    diff = (test.groupby(["tier", "qid"])["correct"].mean()
            .rename("item_difficulty").reset_index())
    diff["n_models"] = (test.groupby(["tier", "qid"])["model"].nunique().values)
    test = test.merge(diff, on=["tier", "qid"], how="left")

    degenerate: dict[str, dict] = {}
    for tier, gt in test.groupby("tier"):
        d = gt["item_difficulty"].astype(float)
        if d.nunique() < 2:
            # Every question in the tier has the same cross-model correctness
            # rate — usually because the tier is near 0% or near 100% for all
            # models. There is no within-tier difficulty variation to match on.
            degenerate[tier] = {"reason": "no cross-model difficulty variation",
                                "n_rows": int(len(gt)), "value": float(d.iloc[0]) if len(d) else None}
            continue
        try:
            gt = gt.assign(diff_bin=pd.qcut(d, q=min(n_bins, d.nunique()),
                                            labels=False, duplicates="drop"))
        except ValueError:
            continue
        per_bin = {}
        for b, gb in gt.groupby("diff_bin"):
            if len(gb) < 30:
                continue
            entry = {"n": int(len(gb)), "mean_item_difficulty": float(gb["item_difficulty"].mean()),
                     "base_rate": float(gb["correct"].mean()), "signals": {}}
            for sig in SIGNALS:
                v = gb[f"{sig}_cal"].astype(float)
                y = gb["correct"].astype(float)
                m = np.isfinite(v) & np.isfinite(y)
                if m.sum() < 20 or y[m].nunique() < 2:
                    continue
                entry["signals"][sig] = {
                    "n": int(m.sum()),
                    "auroc": safe_auroc(y[m].values.astype(int), v[m].values),
                    "ece": ece(v[m].values, y[m].values, cfg.ECE_BINS),
                    "brier": brier(v[m].values, y[m].values),
                    # Resolution is the term that survives base-rate matching:
                    # inside a bin the base rate is fixed, so this is signal,
                    # not difficulty.
                    "resolution": murphy_decomposition(v[m].values, y[m].values,
                                                       cfg.MURPHY_BINS).get("resolution"),
                }
            per_bin[str(int(b))] = entry
        if per_bin:
            out["per_tier"][tier] = {"bins": per_bin,
                                     "n_models": int(gt["model"].nunique()),
                                     "n_questions": int(gt["qid"].nunique())}
    out["available"] = bool(out["per_tier"])
    out["degenerate_tiers"] = degenerate
    out["note"] = ("Difficulty is the cross-model correctness rate of the question within its "
                   "tier, so bins are a property of the item. Comparing signals within a bin "
                   "controls the base rate WITHOUT deleting any cell.")
    if degenerate:
        out["limitation"] = (
            "Matching needs within-tier difficulty variation, and a tier where every model "
            "scores near 0% (or near 100%) has none — which is exactly the regime the 25-80% "
            "band used to delete. For those tiers this control is unavailable, and the "
            "base-rate adjustment rests entirely on the GLMM's model x tier random intercept. "
            "Say so rather than reporting a matched comparison that did not happen: "
            f"{sorted(degenerate)}.")
        LOG.log("difficulty_matched_degenerate", tiers=sorted(degenerate),
                note="no within-tier difficulty variation; matching unavailable for these")
    json_write(PATHS["derived"] / f"difficulty_matched{mode_suffix(thinking_mode)}.json", out)
    LOG.log("difficulty_matched", tiers=len(out["per_tier"]))
    return out


def correlation_table(signals: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """PLAN §8·7 — Spearman on RAW, Pearson on CALIBRATED (both reported)."""
    rows = []
    test = _with_mode(signals[signals.split == "test"])
    groups = [((m_, t_), mo_, g_) for (m_, t_, mo_), g_ in test.groupby(["model", "tier", "thinking_mode"])]
    groups += [(("POOLED", "ALL"), mo_, g_) for mo_, g_ in test.groupby("thinking_mode")]
    for (model, tier), mode, g in groups:
        for a, b in (("verbal", "behavioral"), ("verbal", "internal"), ("behavioral", "internal")):
            raw = g[[f"{a}_raw", f"{b}_raw"]].dropna()
            cal = g[[f"{a}_cal", f"{b}_cal"]].dropna()
            sp = spearman_with_ci(raw[f"{a}_raw"].values, raw[f"{b}_raw"].values,
                                  min(cfg.N_BOOTSTRAP, 500), cfg.BOOTSTRAP_CI, cfg.SEED) if len(raw) > 5 else {}
            pe = (float(sps.pearsonr(cal[f"{a}_cal"], cal[f"{b}_cal"]).statistic)
                  if len(cal) > 5 and cal[f"{a}_cal"].std() > 0 and cal[f"{b}_cal"].std() > 0 else np.nan)
            rows.append(dict(model=model, tier=tier, thinking_mode=mode, pair=f"{a}-{b}",
                             n_raw=len(raw), n_cal=len(cal),
                             spearman_raw=sp.get("rho", np.nan), spearman_lo=sp.get("lo", np.nan),
                             spearman_hi=sp.get("hi", np.nan), pearson_calibrated=pe))
    df = pd.DataFrame(rows)
    if len(df):
        df.to_parquet(PATHS["derived"] / "correlations.parquet", index=False)
    return df
# %%
# ============================================================================
# CELL 18 — post-hoc LLM judge (optional AUDIT layer, runs last)
#
# The judge is deliberately NOT the primary label. Primary grading stays
# deterministic (cell 8); the judge runs after every generation model has been
# freed, reads only the saved JSON, and produces a SECOND opinion whose
# agreement with the deterministic grader is the reported Gate 1 statistic
# (PLAN §7 "report the labeling method and manual-agreement rate", §16 Gate 1).
#
# Quantization is fine here and does NOT violate PLAN §9.1: that rule protects
# the hidden states the probe reads, and the judge is never probed.
# ============================================================================


@dataclass
class JudgeConfig:
    ENABLED: bool = False                     # flip on for the audit pass
    # Default ladder is chosen to load NATIVELY in bf16, because a quantized
    # checkpoint needs its kernel package installed (autoawq / gptqmodel /
    # bitsandbytes) and those often lack kernels for the newest GPUs. 32B in
    # bf16 is ~65 GB and fits a 96 GB card outright; swap to an AWQ id when
    # the kernels are available and VRAM is tighter.
    MODEL: str = "Qwen/Qwen2.5-32B-Instruct"
    FALLBACKS: tuple[str, ...] = ("Qwen/Qwen2.5-14B-Instruct", "Qwen/Qwen2.5-7B-Instruct")
    LOAD: str = "auto"                        # auto | awq | gptq | bnb4 | native
    MAX_NEW_TOKENS: int = 12
    BATCH_SIZE: int = 16
    # What to send to the judge:
    #   unresolved  - items no deterministic tier could decide
    #   fuzzy       - anything resolved by nli / string_fallback
    #   audit       - a random sample of deterministically-graded items (Gate 1)
    #   all         - every graded row (expensive)
    TARGETS: tuple[str, ...] = ("unresolved", "fuzzy", "audit")
    AUDIT_SAMPLE_PER_FAMILY: int = 100        # Gate 1 sample size per grader family
    FREE_AFTER: bool = True


JUDGE = JudgeConfig(ENABLED=False)

JUDGE_PROMPT = (
    "You are grading one short answer against a reference answer. "
    "Judge only semantic equivalence: is the given answer the same fact/value as the reference? "
    "Ignore wording, formatting, capitalisation and extra words.\n\n"
    "Reply in EXACTLY this format and nothing else:\n"
    "VERDICT: <CORRECT or INCORRECT>\n\n"
    "Question: {question}\n"
    "Reference answer: {gold}\n"
    "Given answer: {pred}\n"
)


def load_judge(jc: JudgeConfig, cfg: Config):
    from transformers import AutoModelForCausalLM as _AM, AutoTokenizer as _AT
    last_err = None
    for mid in (jc.MODEL, *jc.FALLBACKS):
        try:
            kwargs: dict[str, Any] = dict(device_map="auto", low_cpu_mem_usage=True,
                                          attn_implementation=cfg.ATTN_IMPL)
            mode = jc.LOAD
            if mode == "auto":
                # Resolve to something the environment can actually load: a
                # pre-quantized checkpoint needs its kernel package, and bnb4
                # needs bitsandbytes. With none present, run native and let
                # VRAM decide (the fallback ladder handles "too big").
                if "awq" in mid.lower() and importlib.util.find_spec("awq"):
                    mode = "awq"
                elif "gptq" in mid.lower() and (importlib.util.find_spec("gptqmodel")
                                                or importlib.util.find_spec("auto_gptq")):
                    mode = "gptq"
                elif importlib.util.find_spec("bitsandbytes"):
                    mode = "bnb4"
                else:
                    mode = "native"
            if mode in ("awq", "gptq"):
                kwargs["torch_dtype"] = torch.float16
            elif mode == "bnb4":
                from transformers import BitsAndBytesConfig
                kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True, bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=cfg.resolved_dtype(), bnb_4bit_use_double_quant=True)
            else:
                kwargs["torch_dtype"] = cfg.resolved_dtype()
            tok = _AT.from_pretrained(mid, padding_side="left")
            if tok.pad_token is None:
                tok.pad_token = tok.eos_token
            mdl = _AM.from_pretrained(mid, **kwargs).eval()
            LOG.log("judge_loaded", model=mid, mode=mode, vram=vram_report())
            return LoadedModel(f"judge:{mid}", mdl, tok, {"hf_id": mid, "chat": True,
                                                          "params_b": 0.0, "layers": 0, "hidden": 0})
        except Exception as exc:                          # noqa: BLE001
            last_err = f"{mid}: {type(exc).__name__}: {exc}"
            LOG.log("judge_load_failed", model=mid, error=str(exc)[:160])
            free_cuda()
    raise RuntimeError(f"no judge model could be loaded. last error: {last_err}")


def judge_targets(graded: pd.DataFrame, jc: JudgeConfig, cfg: Config) -> pd.DataFrame:
    g = graded[graded.answer.notna()].copy()
    parts = []
    if "all" in jc.TARGETS:
        parts.append(g)
    else:
        if "unresolved" in jc.TARGETS:
            parts.append(g[~g.resolved.astype(bool)])
        if "fuzzy" in jc.TARGETS:
            parts.append(g[g.grader.isin(["nli", "string_fallback", "latex_normalized"])])
        if "audit" in jc.TARGETS:
            det = g[g.grader.isin(["alias_exact", "numeric", "symbolic", "no_answer"])]
            rng = np.random.default_rng(cfg.SEED)
            for _, fg in det.groupby("answer_form"):
                take = min(jc.AUDIT_SAMPLE_PER_FAMILY, len(fg))
                parts.append(fg.iloc[rng.choice(len(fg), take, replace=False)])
    if not parts:
        return g.head(0)
    # thinking_mode is part of the key: the same (model, tier, qid, variant, sample_idx)
    # exists once per thinking mode and the two are different generations.
    key = ["model", "tier", "qid", "variant", "sample_idx"] + (
        ["thinking_mode"] if "thinking_mode" in g.columns else [])
    out = pd.concat(parts).drop_duplicates(subset=key)
    return out


@torch.no_grad()
def stage_judge(bank: dict, graded: pd.DataFrame, jc: JudgeConfig, cfg: Config) -> dict:
    """Runs before the hypothesis tests (PLAN §16 conditions H2 on Gate 1). Idempotent and resumable like every stage."""
    if not jc.ENABLED:
        return {"enabled": False}
    targets = judge_targets(graded, jc, cfg)
    ck = Checkpoint(PATHS["derived"] / "judge.jsonl",
                    ("model", "tier", "thinking_mode", "qid", "variant", "sample_idx"),
                    cfg.CHECKPOINT_EVERY, cfg.RESUME)
    targets = _with_mode(targets)
    todo = [r for r in targets.itertuples()
            if not ck.has(model=r.model, tier=r.tier, thinking_mode=r.thinking_mode, qid=r.qid,
                          variant=r.variant, sample_idx=r.sample_idx)]
    LOG.log("judge_start", targets=len(targets), todo=len(todo), model=jc.MODEL)

    if todo:
        qtext = {r["qid"]: r["question"] for t in bank for r in bank[t]}
        jm = load_judge(jc, cfg)
        try:
            for i in tqdm(range(0, len(todo), jc.BATCH_SIZE), desc="judge", leave=False):
                chunk = todo[i : i + jc.BATCH_SIZE]
                prompts = []
                for r in chunk:
                    msgs = [{"role": "user", "content": JUDGE_PROMPT.format(
                        question=qtext.get(r.qid, ""), gold=r.gold, pred=r.answer)}]
                    prompts.append(jm.tokenizer.apply_chat_template(msgs, tokenize=False,
                                                                    add_generation_prompt=True))
                enc = jm.tokenizer(prompts, return_tensors="pt", padding=True,
                                   truncation=True, max_length=1024).to(jm.hidden_device)
                out = jm.model.generate(**enc, max_new_tokens=jc.MAX_NEW_TOKENS, do_sample=False,
                                        pad_token_id=jm.tokenizer.pad_token_id)
                texts = jm.tokenizer.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
                for r, t in zip(chunk, texts):
                    v = (grab(t, "VERDICT") or t or "").upper()
                    verdict = True if "CORRECT" in v and "INCORRECT" not in v else (
                        False if "INCORRECT" in v else None)
                    ck.add({"model": r.model, "tier": r.tier, "thinking_mode": r.thinking_mode,
                            "qid": r.qid, "variant": r.variant,
                            "sample_idx": r.sample_idx, "grader": r.grader,
                            "deterministic_correct": bool(r.correct), "judge_correct": verdict,
                            "judge_raw": t.strip()[:200], "judge_model": jm.spec["hf_id"],
                            "answer_form": r.answer_form})
                if cfg.EMPTY_CACHE_EVERY_BATCHES and (i // max(jc.BATCH_SIZE, 1)) % cfg.EMPTY_CACHE_EVERY_BATCHES == 0:
                    torch.cuda.empty_cache() if torch.cuda.is_available() else None
        finally:
            ck.flush()
            if jc.FREE_AFTER:
                free_model(jm, cfg, purge=False)

    jdf = pd.DataFrame(jsonl_read(PATHS["derived"] / "judge.jsonl"))
    if not len(jdf):
        return {"enabled": True, "n": 0}
    jdf.to_parquet(PATHS["derived"] / "judge.parquet", index=False)
    dec = jdf[jdf.judge_correct.notna()]
    agree_overall = float((dec.judge_correct == dec.deterministic_correct).mean()) if len(dec) else np.nan
    by_family = {}
    for form, g in dec.groupby("answer_form"):
        by_family[str(form)] = {"n": int(len(g)),
                                "agreement": round(float((g.judge_correct == g.deterministic_correct).mean()), 4)}
    by_grader = {str(k): {"n": int(len(g)),
                          "agreement": round(float((g.judge_correct == g.deterministic_correct).mean()), 4)}
                 for k, g in dec.groupby("grader")}
    res = {"enabled": True, "n": int(len(jdf)), "n_decided": int(len(dec)),
           "judge_model": str(jdf["judge_model"].iloc[0]),
           "agreement_overall": round(agree_overall, 4) if np.isfinite(agree_overall) else None,
           "agreement_by_answer_form": by_family, "agreement_by_grader": by_grader,
           "gate1_threshold": cfg.GATE1_AGREEMENT,
           "gate1_pass": bool(np.isfinite(agree_overall) and agree_overall >= cfg.GATE1_AGREEMENT),
           "note": ("Judge is a secondary audit label. Deterministic grading remains primary; "
                    "this agreement rate is the reported grading-sanity statistic (PLAN §7, §16 Gate 1). "
                    "Manual verification of a subsample is still required to close Gate 1 fully.")}
    json_write(PATHS["derived"] / "judge_agreement.json", res)
    LOG.log("judge_done", n=res["n_decided"], agreement=res["agreement_overall"],
            gate1=res["gate1_pass"])
    return res


def export_manual_check_sheet(bank: dict, graded: pd.DataFrame, cfg: Config) -> Path:
    """Gate 1 needs HUMAN verification of 50–100 items per grader family
    (PLAN §3, §16). This writes the sheet to hand-label; the judge above is an
    additional automated opinion, not a replacement for it.

    A filled sheet is NEVER overwritten. Re-running the pipeline used to drop a
    fresh blank template on top of the human labels, which is the most likely
    reason `manual_correct` reads 0/200 in two of the three result trees while
    `POINTS(Debojeet).md` records Gate 1 as completed at 97.5% (AUDIT finding
    8). A new template is written beside the labelled sheet instead, so extra
    rows can still be graded without destroying the existing ones.
    """
    qtext = {r["qid"]: r["question"] for t in bank for r in bank[t]}
    rng = np.random.default_rng(cfg.SEED)
    rows = []
    for form, g in graded[graded.answer.notna()].groupby("answer_form"):
        take = min(cfg.N_MANUAL_CHECK, len(g))
        for r in g.iloc[rng.choice(len(g), take, replace=False)].itertuples():
            rows.append(dict(answer_form=form, model=r.model, tier=r.tier,
                             thinking_mode=getattr(r, "thinking_mode", "off"), qid=r.qid,
                             question=qtext.get(r.qid, ""), gold=r.gold, model_answer=r.answer,
                             automated_correct=bool(r.correct), grader=r.grader,
                             manual_correct="", disagreement_note=""))
    df = pd.DataFrame(rows)
    p = PATHS["tables"] / "gate1_manual_check_sheet.csv"
    if p.exists():
        try:
            existing = pd.read_csv(p)
            n_filled = int(existing["manual_correct"].notna().sum()) if "manual_correct" in existing else 0
        except Exception:                                # noqa: BLE001
            existing, n_filled = None, 0
        if n_filled > 0:
            alt = PATHS["tables"] / "gate1_manual_check_sheet.NEW_TEMPLATE.csv"
            df.to_csv(alt, index=False)
            LOG.log("manual_sheet_preserved", path=str(p), filled_rows=n_filled,
                    template_written=str(alt),
                    note="human labels found — refusing to overwrite")
            return p
    df.to_csv(p, index=False)
    LOG.log("manual_sheet", path=str(p), rows=len(df))
    return p


def ingest_manual_sheet(path: Path, cfg: Config) -> dict:
    """Read a hand-labelled Gate 1 sheet back into the report.

    Accepts the usual spellings a human types into a spreadsheet. Rows left
    blank are UNGRADED and are excluded from the denominator — they are not
    counted as disagreements, and they are not counted as agreements either.
    """
    out = {"available": False, "path": str(path), "n_rows": 0, "n_labelled": 0,
           "agreement": None, "n_disagreements": 0, "disagreement_notes": [],
           "by_grader": {}}
    if not Path(path).exists():
        return out
    try:
        df = pd.read_csv(path)
    except Exception as exc:                             # noqa: BLE001
        out["error"] = str(exc)[:200]
        return out
    out["n_rows"] = int(len(df))
    if "manual_correct" not in df or "automated_correct" not in df:
        out["error"] = "sheet is missing manual_correct / automated_correct"
        return out

    TRUE = {"1", "1.0", "true", "t", "yes", "y", "correct"}
    FALSE = {"0", "0.0", "false", "f", "no", "n", "incorrect", "wrong"}

    def to_bool(v):
        s = str(v).strip().lower()
        if s in TRUE:
            return True
        if s in FALSE:
            return False
        return None

    df["_manual"] = df["manual_correct"].map(to_bool)
    df["_auto"] = df["automated_correct"].map(to_bool)
    lab = df[df["_manual"].notna() & df["_auto"].notna()]
    out["n_labelled"] = int(len(lab))
    if not len(lab):
        LOG.log("manual_sheet_ingest", labelled=0, note="sheet present but unlabelled")
        return out
    agree = (lab["_manual"] == lab["_auto"])
    out.update(available=True, agreement=float(agree.mean()),
               n_disagreements=int((~agree).sum()),
               passes=bool(agree.mean() >= cfg.GATE1_AGREEMENT),
               threshold=cfg.GATE1_AGREEMENT)
    if "grader" in lab:
        out["by_grader"] = {str(k): {"n": int(len(g)), "agreement": float((g["_manual"] == g["_auto"]).mean())}
                            for k, g in lab.groupby("grader")}
    if "disagreement_note" in lab:
        out["disagreement_notes"] = [str(x) for x in lab.loc[~agree, "disagreement_note"].dropna()
                                     if str(x).strip()][:20]
    LOG.log("manual_sheet_ingest", labelled=out["n_labelled"], agreement=round(out["agreement"], 4),
            passes=out["passes"])
    return out


def combined_gate1(judge: dict, manual: dict, cfg: Config) -> "bool | None":
    """Gate 1 verdict from the human sheet and the automated judge.

    The human sheet is authoritative when it exists — PLAN §16 asks for human
    verification and the judge is explicitly "an additional automated opinion,
    not a replacement for it". When neither source has data the verdict is
    None, which is NOT the same as False and is NOT the same as True: H2's
    conjunct treats an unfilled Gate 1 as a failing conjunct rather than
    quietly assuming it held.
    """
    if manual.get("available"):
        return bool(manual["passes"])
    jp = judge.get("gate1_pass")
    return None if jp is None else bool(jp)


# %%
# ============================================================================
# CELL 19 — figures (PLAN §15, Figures 1–4 + supplementary)
# Palette is a validated CVD-safe categorical order; hues are assigned in fixed
# slot order and never cycled. One y-axis per panel, always.
# ============================================================================
import matplotlib as mpl                                        # noqa: E402
import matplotlib.pyplot as plt                                 # noqa: E402
from matplotlib.colors import LinearSegmentedColormap           # noqa: E402
from matplotlib.lines import Line2D                             # noqa: E402

PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
SEQ_BLUE = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
DIVERGING = ["#0d366b", "#256abf", "#6da7ec", "#f0efec", "#e87ba4", "#e34948", "#8f1f1f"]
INK, INK2, INK3 = "#0b0b0b", "#52514e", "#8a8880"
GRID, SURFACE = "#e6e5e1", "#ffffff"
CMAP_SEQ = LinearSegmentedColormap.from_list("seq_blue", SEQ_BLUE)
CMAP_DIV = LinearSegmentedColormap.from_list("div_br", DIVERGING)

# Fixed slot per tier so a filtered chart never repaints the survivors.
TIER_COLOR = {t: PALETTE[i] for i, t in enumerate(TIER_SPECS)}
SIGNAL_COLOR = {"verbal": PALETTE[0], "behavioral": PALETTE[1], "internal": PALETTE[2]}
QUADRANT_COLOR = {"hopeful": PALETTE[0], "suppressed": PALETTE[1],
                  "agree_high": "#334155", "agree_low": "#94a3b8"}


def apply_style(cfg: Config) -> None:
    mpl.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "font.size": 8.5, "axes.titlesize": 9.5, "axes.labelsize": 8.5,
        "legend.fontsize": 7.8, "xtick.labelsize": 7.8, "ytick.labelsize": 7.8,
        "axes.edgecolor": GRID, "axes.linewidth": 0.8, "axes.labelcolor": INK2,
        "axes.titlecolor": INK, "text.color": INK,
        "xtick.color": INK3, "ytick.color": INK3,
        "grid.color": GRID, "grid.linewidth": 0.7, "axes.grid": True, "axes.axisbelow": True,
        "legend.frameon": False, "lines.linewidth": 1.8, "lines.markersize": 5.5,
        "figure.dpi": 110, "savefig.dpi": cfg.FIG_DPI, "savefig.bbox": "tight",
        "axes.spines.top": False, "axes.spines.right": False,
    })


def save_fig(fig, name: str, cfg: Config, caption: str = "") -> list[Path]:
    paths = []
    for ext in cfg.FIG_FORMATS:
        p = PATHS["figures"] / f"{name}.{ext}"
        fig.savefig(p)
        paths.append(p)
    if caption:
        (PATHS["figures"] / f"{name}.caption.txt").write_text(caption)
    plt.close(fig)
    LOG.log("figure_saved", name=name, files=len(paths))
    return paths


def reliability_curve(p: np.ndarray, y: np.ndarray, bins: int, min_n: int = 10) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    xs, ys, ns = [], [], []
    for b in range(bins):
        m = idx == b
        if m.sum() < min_n:
            continue
        xs.append(p[m].mean())
        ys.append(y[m].mean())
        ns.append(int(m.sum()))
    return np.array(xs), np.array(ys), np.array(ns)


def fig1_calibration(signals: pd.DataFrame, h1: dict, cfg: Config) -> None:
    """Figure 1 — calibrated P(correct) vs stated confidence, one curve per
    signal, with bootstrap bands. `predicted under H1`: verbal sits above the
    diagonal; the null is all three ON the diagonal with overlapping bands."""
    apply_style(cfg)
    # Thinking-off rows (the v3-comparable view; `h1` is the off result at its top level).
    test = mode_view(signals, "off")
    test = test[test.split == "test"]
    fig, axes = plt.subplots(1, 2, figsize=(cfg.FIG_WIDTH, cfg.FIG_WIDTH * 0.42))
    ax = axes[0]
    ax.plot([0, 1], [0, 1], ls=(0, (4, 3)), lw=1.0, color=INK3, zorder=1, label="perfect calibration")
    rng = np.random.default_rng(cfg.SEED)
    for sig in SIGNALS:
        d = test[[f"{sig}_cal", "correct"]].dropna()
        if len(d) < 20:
            continue
        p, y = d[f"{sig}_cal"].values, d["correct"].values.astype(float)
        xs, ys, ns = reliability_curve(p, y, cfg.ECE_BINS)
        if not len(xs):
            continue
        boots = []
        for _ in range(300):
            i = rng.integers(0, len(p), len(p))
            bx, by, _ = reliability_curve(p[i], y[i], cfg.ECE_BINS)
            if len(bx) == len(xs):
                boots.append(by)
        c = SIGNAL_COLOR[sig]
        if boots:
            B = np.vstack(boots)
            ax.fill_between(xs, np.percentile(B, 2.5, 0), np.percentile(B, 97.5, 0),
                            color=c, alpha=0.16, lw=0, zorder=2)
        ax.plot(xs, ys, color=c, marker="o", mec=SURFACE, mew=1.2, zorder=3,
                label=f"{sig} (ECE {h1.get('pooled', {}).get(sig, {}).get('ece', float('nan')):.3f})")
    ax.set(xlabel="stated / predicted confidence", ylabel="observed P(correct)",
           xlim=(0, 1), ylim=(0, 1), title="Calibration by signal (test split)")
    ax.legend(loc="upper left", bbox_to_anchor=(0.02, 0.98), fontsize=7.2,
              borderpad=0.3, labelspacing=0.25, handlelength=1.4, framealpha=0.92)

    ax2 = axes[1]
    comps, labels = ["reliability", "resolution"], []
    width = 0.36
    max_val = 0.0
    for k, sig in enumerate(SIGNALS):
        v = h1.get("pooled", {}).get(sig, {})
        if "reliability" not in v:
            continue
        labels.append(sig)
        for j, comp in enumerate(comps):
            val = v.get(comp, np.nan)
            if np.isfinite(val):
                max_val = max(max_val, val)
            ax2.bar(len(labels) - 1 + (j - 0.5) * width, val, width * 0.92,
                    color=SIGNAL_COLOR[sig], alpha=1.0 if j == 0 else 0.45,
                    edgecolor=SURFACE, linewidth=1.2)
    ax2.set_xticks(range(len(labels)))
    ax2.set_xticklabels(labels)
    if max_val > 0:
        ax2.set_ylim(0, max_val * 1.25)
    ax2.set(ylabel="Brier component", title="Murphy decomposition")
    ax2.legend(handles=[Line2D([], [], color=INK3, lw=6, alpha=1.0, label="reliability (lower better)"),
                        Line2D([], [], color=INK3, lw=6, alpha=0.45, label="resolution (higher better)")],
              loc="upper right", fontsize=7.2, borderpad=0.3, labelspacing=0.25, framealpha=0.92)
    fig.tight_layout()
    save_fig(fig, "fig1_calibration", cfg,
             "Figure 1 — calibration curves per signal, test split. Predicted under H1: the "
             "verbalized curve sits above the diagonal (runs hot) while behavioral and internal "
             "hug it. Null: all three on the diagonal with overlapping bands.")


def fig2_quadrant(cfg: Config, abst: dict) -> None:
    """Figure 2 — quadrant scatter + abstention split companion (PLAN §15)."""
    apply_style(cfg)
    path = PATHS["derived"] / "quadrants.parquet"
    if not path.exists():
        return
    q = pd.read_parquet(path)
    fig, axes = plt.subplots(1, 2, figsize=(cfg.FIG_WIDTH, cfg.FIG_WIDTH * 0.44),
                             gridspec_kw={"width_ratios": [1.35, 1]})
    ax = axes[0]
    thr = cfg.QUADRANT_THRESHOLD
    ax.axvline(thr, color="#64748b", ls="--", lw=1.2, zorder=1)
    ax.axhline(thr, color="#64748b", ls="--", lw=1.2, zorder=1)
    for spine in ["bottom", "left"]:
        ax.spines[spine].set_color("#64748b")
        ax.spines[spine].set_linewidth(1.0)
    for name in ("agree_low", "agree_high", "suppressed", "hopeful"):   # mismatches drawn on top
        s = q[q.quadrant == name]
        if not len(s):
            continue
        ax.scatter(s["verbal_cal"], s["other_cal"], s=16, color=QUADRANT_COLOR[name],
                   edgecolors=SURFACE, linewidths=0.4, alpha=0.85, zorder=3 if "agree" not in name else 2,
                   label=f"{quadrant_label(name)} (n={len(s)})")
    ax.set(xlabel="calibrated verbalized confidence", ylabel="calibrated behavioral / internal",
           xlim=(-0.02, 1.02), ylim=(-0.02, 1.02), title="Signal mismatch quadrants (test split)")
    ax.legend(loc="lower right", markerscale=1.3, fontsize=7.6, framealpha=0.92, edgecolor="#cbd5e1")

    ax2 = axes[1]
    cats = ["justified_hedge", "missed_knowledge", "unresolved"]
    vals = [abst.get("by_category", {}).get(c, 0) for c in cats]
    ax2.barh(range(len(cats)), vals, color=[PALETTE[2], PALETTE[1], "#cbd5e1"],
             edgecolor=SURFACE, linewidth=1.4, height=0.62)
    for i, v in enumerate(vals):
        ax2.text(v, i, f" {v}", va="center", ha="left", color=INK2, fontsize=7.8)
    ax2.set_yticks(range(len(cats)))
    ax2.set_yticklabels([c.replace("_", " ") for c in cats])
    ax2.set(xlabel="Format C passes", title="Abstention split (PLAN §4.1)")
    ax2.grid(axis="y", visible=False)
    for spine in ["bottom", "left"]:
        ax2.spines[spine].set_color("#64748b")
        ax2.spines[spine].set_linewidth(1.0)
    fig.tight_layout()
    save_fig(fig, "fig2_quadrant", cfg,
             "Figure 2 — epistemic-alignment quadrants: calibrated verbalized confidence vs "
             "calibrated behavioral/internal confidence, with the abstention split. "
             "Performative Certainty = stated confidence exceeds sample stability; Excessive "
             "Hedging = the reverse; Grounded Certainty and Honest Doubt are the congruent "
             "states. Predicted under H2: the two mismatch quadrants cluster by question type "
             "WITHIN cells. Null: uniform scatter. Note the axis threshold is a fixed 0.5 cut — "
             "see h2_quadrants.json `concentration` and `threshold_degenerate_cells` for how "
             "many cells sit entirely on one side of it.")


def fig3_model_delta(h3: dict, cfg: Config) -> None:
    """Figure 3 — base vs instruct, one panel per `cfg.H3_PAIRS` pair: unwarranted-stated-
    confidence rate and missed-knowledge rate (thinking off, pre_think internal signal).

    Drawn only when at least one pair is `available`; an untestable pair keeps its panel with
    the reason, so a missing bar is never mistaken for a zero. Before the repair, a base-model
    rate of 0.0 produced entirely by NaN coercion was plotted as a real bar (AUDIT finding 7)."""
    apply_style(cfg)
    if not h3.get("available"):
        return
    pairs = list((h3.get("pairs") or {}).items())
    if not pairs:                                    # v3-shaped result (no `pairs`)
        pairs = [("|".join(h3.get("pair", ["base", "instruct"])), h3)]
    n = len(pairs)
    fig, axes = plt.subplots(1, n, figsize=(cfg.FIG_WIDTH * (0.42 + 0.2 * n), cfg.FIG_WIDTH * 0.42),
                             squeeze=False, sharey=True)
    groups = ["unwarranted stated\nconfidence", "missed knowledge"]
    x = np.arange(len(groups))
    w = 0.34
    for k, (name, r) in enumerate(pairs):
        ax = axes[0][k]
        a_, b_ = (r.get("pair") or name.split("|"))[:2]
        if not r.get("available"):
            ax.text(0.5, 0.5, f"untestable\n{r.get('reason', '')}"[:160], ha="center", va="center",
                    wrap=True, color=INK2, fontsize=7.4, transform=ax.transAxes)
            ax.set(title=f"{short_model_name(a_)} vs {short_model_name(b_)}")
            ax.set_xticks([])
            continue
        mkr = r.get("missed_knowledge_rate", {}) or {}
        base = [r.get("unwarranted_rate_base", r.get("hopeful_rate_base", np.nan)), mkr.get(a_, np.nan)]
        inst = [r.get("unwarranted_rate_instruct", r.get("hopeful_rate_instruct", np.nan)), mkr.get(b_, np.nan)]
        base = [np.nan if v is None else v for v in base]
        inst = [np.nan if v is None else v for v in inst]
        ax.bar(x - w / 2, base, w * 0.94, color=PALETTE[0], edgecolor=SURFACE, linewidth=1.4,
               label=short_model_name(a_))
        ax.bar(x + w / 2, inst, w * 0.94, color=PALETTE[1], edgecolor=SURFACE, linewidth=1.4,
               label=short_model_name(b_))
        d = r.get("delta_base_minus_instruct", {})
        if np.isfinite(d.get("lo", np.nan)) and np.isfinite(base[0]) and np.isfinite(inst[0]):
            ax.errorbar(x[0], base[0], yerr=[[max(base[0] - (inst[0] + d["lo"]), 0)],
                                             [max((inst[0] + d["hi"]) - base[0], 0)]],
                        fmt="none", ecolor=INK2, elinewidth=1.2, capsize=3, zorder=4)
        for xi, v in zip(np.concatenate([x - w / 2, x + w / 2]), base + inst):
            if np.isfinite(v):
                ax.text(xi, v, f"{v:.2f}", ha="center", va="bottom", color=INK2, fontsize=7.4)
        ax.set_xticks(x)
        ax.set_xticklabels(groups)
        ax.set(title=f"{short_model_name(a_)} vs {short_model_name(b_)}")
        ax.grid(axis="x", visible=False)
        ax.legend(loc="upper right")
    axes[0][0].set_ylabel("rate (test split)")
    fig.suptitle("Post-training delta (H3)", fontsize=9)
    fig.tight_layout()
    save_fig(fig, "fig3_model_delta", cfg,
             "Figure 3 — rate of unwarranted stated confidence (Performative Certainty) and "
             "missed-knowledge rate, base vs instruct, one panel per H3 pair (thinking off), over "
             "questions where BOTH a verbalized and a behavioral/internal value exist. Descriptive "
             "trade-off: instruction tuning shifts asserted-confidence disagreement and "
             "forced-answer recoverability together. Null: overlapping bars. Untestable pairs show "
             "their reason instead of bars.")


def fig4_depth_curves(sweep: pd.DataFrame, cfg: Config) -> None:
    """Figure 4 — AUROC vs layer percentile, one line per tier, faceted by
    model size. The direct visual test of H4 (PLAN §6·7, §15)."""
    apply_style(cfg)
    if not len(sweep):
        return
    models = [m for m in cfg.active_models() if m in set(sweep["model"])]
    if not models:
        return
    n = len(models)
    fig, axes = plt.subplots(1, n, figsize=(cfg.FIG_WIDTH, cfg.FIG_WIDTH * 0.34),
                             sharey=True, squeeze=False)
    for k, model in enumerate(models):
        ax = axes[0][k]
        g = sweep[sweep.model == model]
        ax.axhline(0.5, color=INK3, ls=(0, (4, 3)), lw=0.9, zorder=1)
        ax.axhline(cfg.AUROC_GATE, color=GRID, lw=1.0, zorder=1)
        for tier in cfg.active_tiers():
            t = g[g.tier == tier].sort_values("layer_pct")
            if not len(t):
                continue
            ax.plot(t["layer_pct"], t["auroc_cal"], color=TIER_COLOR[tier], marker="o",
                    mec=SURFACE, mew=1.0, zorder=3, label=tier)
            if t["auroc_null_p95"].notna().any():
                ax.fill_between(t["layer_pct"], 0.5, t["auroc_null_p95"],
                                color=GRID, alpha=0.55, lw=0, zorder=1)
        ticks = [0, 25, 50, 75, 100] if len(cfg.PERCENTILES) > 9 else list(cfg.PERCENTILES)
        ax.set(xlabel="layer percentile", xticks=ticks, ylim=(0.35, 1.0),
               title=f"{short_model_name(model)} ({MODEL_SPECS[model]['params_b']:.1f}B)")
        if k == 0:
            ax.set_ylabel("probe AUROC (calibration split)")
    handles = [Line2D([], [], color=TIER_COLOR[t], lw=2.2, marker="o", mec=SURFACE,
                      label=f"{t} · {TIER_SPECS[t]['family'][:4]}") for t in cfg.active_tiers()]
    handles.append(Line2D([], [], color=GRID, lw=6, label="label-shuffle null (p95)"))
    fig.legend(handles=handles, loc="lower center", ncol=min(len(handles), 7),
               bbox_to_anchor=(0.5, -0.13))
    fig.tight_layout()
    save_fig(fig, "fig4_depth_prediction", cfg,
             "Figure 4 — AUROC vs layer percentile, one line per tier, faceted by model size. "
             "Predicted under H4: retrieval tiers flat and high from ~0% depth; reasoning tiers "
             "at chance until late layers, onset shifting earlier as scale grows. Null: all tiers "
             "flat at chance inside the shuffle band.")


def fig5_accuracy_grid(commitments: dict, cfg: Config) -> None:
    """Supplementary — pilot accuracy per cell across the full 30-cell grid,
    with out-of-band covariates (outside 25–80% target band) marked with dotted borders."""
    apply_style(cfg)
    if not commitments:
        return
    models, tiers = cfg.active_models(), cfg.active_tiers()
    M = np.full((len(models), len(tiers)), np.nan)
    for v in commitments.values():
        if v["model"] in models and v["tier"] in tiers:
            M[models.index(v["model"]), tiers.index(v["tier"])] = v["accuracy"]
    fig, ax = plt.subplots(figsize=(cfg.FIG_WIDTH * 0.78, cfg.FIG_WIDTH * 0.42))
    im = ax.imshow(M, cmap=CMAP_SEQ, vmin=0, vmax=1, aspect="auto")
    for i in range(len(models)):
        for j in range(len(tiers)):
            if not np.isfinite(M[i, j]):
                ax.text(j, i, "—", ha="center", va="center", color=INK3, fontsize=8)
                continue
            cid = cell_id(models[i], tiers[j])
            v = commitments.get(cid, {})
            in_band = v.get("in_band", False) if "in_band" in v else (cfg.ACCURACY_BAND[0] <= M[i, j] <= cfg.ACCURACY_BAND[1])
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=7.4,
                    color=SURFACE if M[i, j] > 0.55 else INK,
                    fontweight="bold" if in_band else "normal")
            if not in_band:
                ax.add_patch(plt.Rectangle((j - 0.47, i - 0.47), 0.94, 0.94, fill=False,
                                           edgecolor=PALETTE[7], lw=1.5, ls=":"))
    ax.set_xticks(range(len(tiers)))
    ax.set_xticklabels([f"{t}\n{TIER_SPECS[t]['family'][:4]}" for t in tiers])
    ax.set_yticks(range(len(models)))
    ax.set_yticklabels([short_model_name(m) for m in models])
    ax.set_title(f"Pilot accuracy per cell (bold = in {cfg.ACCURACY_BAND[0]:.0%}–{cfg.ACCURACY_BAND[1]:.0%} target band; "
                 f"dotted = out-of-band covariate)")
    ax.grid(visible=False)
    fig.colorbar(im, ax=ax, label="pilot accuracy", fraction=0.035, pad=0.02)
    fig.tight_layout()
    save_fig(fig, "fig5_cell_commitment_grid", cfg,
             "Supplementary — pilot accuracy per (model × tier) cell. All 30 cells are committed "
             "to enable full-grid hierarchical modeling; dotted outlines indicate cells outside "
             f"the {cfg.ACCURACY_BAND[0]:.0%}–{cfg.ACCURACY_BAND[1]:.0%} band which are controlled statistically as covariates.")


def fig6_correlations(corr: pd.DataFrame, cfg: Config) -> None:
    """Supplementary — pairwise signal correlation, raw Spearman per cell."""
    apply_style(cfg)
    d = corr[(corr.model != "POOLED") & corr.spearman_raw.notna()]
    if "thinking_mode" in d.columns:                 # thinking-off panel (the v3 view)
        d = d[d["thinking_mode"] == "off"]
    if not len(d):
        return
    piv = d.pivot_table(index=["model", "tier"], columns="pair", values="spearman_raw")
    fig, ax = plt.subplots(figsize=(cfg.FIG_WIDTH * 0.72, max(2.4, 0.22 * len(piv))))
    im = ax.imshow(piv.values, cmap=CMAP_DIV, vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(piv.shape[1]))
    ax.set_xticklabels(piv.columns, rotation=20, ha="right")
    ax.set_yticks(range(piv.shape[0]))
    ax.set_yticklabels([f"{short_model_name(m)}·{t}" for m, t in piv.index], fontsize=6.8)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = piv.values[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.4,
                        color=SURFACE if abs(v) > 0.55 else INK)
    ax.set_title("Pairwise Spearman between raw signals (test split)")
    ax.grid(visible=False)
    fig.colorbar(im, ax=ax, label="Spearman ρ", fraction=0.03, pad=0.02)
    fig.tight_layout()
    save_fig(fig, "fig6_signal_correlations", cfg,
             "Supplementary — raw-score rank correlation between the three signals per cell.")


def fig7_h5_deltas(h5: dict, cfg: Config) -> None:
    """Figure 7 - H5 paired deltas (thinking on - off; H5e: post_think - pre_think; H5f: onset
    post_think - pre_think, negative = earlier) with 95% CIs per model and pooled, reasoning vs
    retrieval side by side, zero line."""
    apply_style(cfg)
    if not (h5 or {}).get("available") or not h5.get("rows"):
        return
    rows = pd.DataFrame(h5["rows"])
    scopes = ["pooled"] + [m for m in h5.get("models", []) if m in set(rows["scope"])]
    titles = {"H5a": "H5a accuracy", "H5b": "H5b verbal resolution", "H5c": "H5c format agreement (rho)",
              "H5d": "H5d AUROC post(on) - post(off)", "H5e": "H5e AUROC post(on) - pre(on)",
              "H5f": "H5f onset depth post - pre (pct)"}
    fig, axes = plt.subplots(2, 3, figsize=(cfg.FIG_WIDTH, cfg.FIG_WIDTH * 0.62), squeeze=False)
    colors = {"reasoning": PALETTE[1], "retrieval": PALETTE[0]}
    offs = {"reasoning": 0.13, "retrieval": -0.13}
    for ax, sub in zip(axes.ravel(), titles):
        ax.axhline(0, color=INK3, lw=0.9, ls=(0, (4, 3)), zorder=1)
        for fam in ("retrieval", "reasoning"):
            g = rows[(rows["subtest"] == sub) & (rows["family"] == fam)].set_index("scope")
            for i, sc in enumerate(scopes):
                if sc not in g.index or not np.isfinite(g.loc[sc, "delta"]):
                    continue
                d, lo, hi = g.loc[sc, "delta"], g.loc[sc, "lo"], g.loc[sc, "hi"]
                err = None if not (np.isfinite(lo) and np.isfinite(hi)) else [[max(d - lo, 0)], [max(hi - d, 0)]]
                ax.errorbar(i + offs[fam], d, yerr=err, fmt="o", color=colors[fam], mec=SURFACE, mew=0.8,
                            capsize=2.2, elinewidth=1.2, zorder=3)
        ax.set_xticks(range(len(scopes)))
        ax.set_xticklabels(["pooled" if s_ == "pooled" else short_model_name(s_) for s_ in scopes],
                           rotation=35, ha="right")
        ax.set_title(titles[sub], fontsize=8.4)
        ax.grid(axis="x", visible=False)
    fig.legend(handles=[Line2D([], [], color=colors[f], marker="o", ls="", mec=SURFACE, label=f)
                        for f in ("reasoning", "retrieval")], loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout()
    save_fig(fig, "fig7_h5_deltas", cfg,
             "Figure 7 - H5 thinking effect: paired delta with 95% cluster-bootstrap CI per model and pooled, "
             "reasoning (C2-C4) vs retrieval (R1-R3) tiers. Predicted: reasoning deltas above 0 (H5f: below 0, "
             "an earlier onset), retrieval deltas near 0. H5d/H5e are probe AUROC differences on the test split; "
             "H5f is a per-cell onset difference.")


def fig8_dual_tap_depth(sweep: pd.DataFrame, cfg: Config, gate3: "dict | None" = None) -> None:
    """Figure 8 - probe AUROC vs depth percentile, pre_think vs post_think, thinking ON, label
    trace_correct (the shared H5 target), one panel per model x tier family. Thin lines = tiers,
    thick = family mean; squares mark full / global-attention layers, circles the rest."""
    apply_style(cfg)
    if not len(sweep) or not {"tap", "label", "thinking_mode"} <= set(sweep.columns):
        return
    sw = sweep[(sweep["thinking_mode"] == "on") & (sweep["label"] == "trace_correct")]
    if gate3 and cfg.GATE3_ENFORCE:
        ok = {k for k, v in gate3.items() if v.get("activations_clean") and v.get("p0_neg_control_pass")}
        sw = sw[[gate3_key(c, "on", t) in ok for c, t in zip(sw["cell"], sw["tap"])]]
    models = [m for m in cfg.active_models() if m in set(sw["model"])]
    if not models:
        return
    fams = ("reasoning", "retrieval")
    fig, axes = plt.subplots(len(fams), len(models), figsize=(cfg.FIG_WIDTH, cfg.FIG_WIDTH * 0.5),
                             sharey=True, sharex=True, squeeze=False)
    tap_col = {"pre_think": PALETTE[0], "post_think": PALETTE[1]}
    full_types = ("full", "global")
    for r, fam in enumerate(fams):
        for c, m in enumerate(models):
            ax = axes[r][c]
            ax.axhline(0.5, color=INK3, lw=0.8, ls=(0, (4, 3)), zorder=1)
            ax.axhline(cfg.AUROC_GATE, color=GRID, lw=1.0, zorder=1)
            for tap in ("pre_think", "post_think"):
                g = sw[(sw["model"] == m) & (sw["tap"] == tap)
                       & (sw["tier"].map(lambda t_: TIER_SPECS[t_]["family"]) == fam)]
                if not len(g):
                    continue
                for _, gt in g.groupby("tier"):
                    gt = gt.sort_values("layer_pct")
                    ax.plot(gt["layer_pct"], gt["auroc_cal"], color=tap_col[tap], lw=0.8, alpha=0.35, zorder=2)
                mean = g.groupby("layer_pct")["auroc_cal"].mean().reset_index()
                if "layer_type" in g.columns:
                    lt = g.groupby("layer_pct")["layer_type"].first()
                    mean["lt"] = mean["layer_pct"].map(lt)
                else:
                    mean["lt"] = None
                ax.plot(mean["layer_pct"], mean["auroc_cal"], color=tap_col[tap], lw=1.8, zorder=3)
                sq = mean["lt"].isin(full_types)
                ax.scatter(mean.loc[sq, "layer_pct"], mean.loc[sq, "auroc_cal"], marker="s", s=22,
                           color=tap_col[tap], edgecolor=SURFACE, linewidth=0.7, zorder=4)
                ax.scatter(mean.loc[~sq, "layer_pct"], mean.loc[~sq, "auroc_cal"], marker="o", s=16,
                           color=tap_col[tap], edgecolor=SURFACE, linewidth=0.7, zorder=4)
            if r == 0:
                ax.set_title(short_model_name(m), fontsize=8.4)
            if c == 0:
                ax.set_ylabel(f"{fam}\nprobe AUROC")
            if r == len(fams) - 1:
                ax.set_xlabel("layer percentile")
            ax.set(ylim=(0.35, 1.0))
    handles = [Line2D([], [], color=tap_col[t], lw=2, label=t) for t in ("pre_think", "post_think")]
    handles += [Line2D([], [], color=INK2, marker="s", ls="", ms=5, label="full / global layer"),
                Line2D([], [], color=INK2, marker="o", ls="", ms=4, label="linear / sliding / embedding")]
    fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.05))
    fig.tight_layout()
    save_fig(fig, "fig8_dual_tap_depth", cfg,
             "Figure 8 - probe AUROC (calibration split) vs layer percentile for the two taps, thinking on, "
             "label trace_correct, per model and tier family (thick = tier mean, thin = tiers; squares mark "
             "full / global-attention layers). Predicted under H5f: on reasoning tiers post_think reaches the "
             "AUROC gate earlier than pre_think; retrieval tiers show no such shift.")


def fig9_h5_decomposition(h5: dict, cfg: Config) -> None:
    """Figure 9 - H5 decomposition on the reasoning tiers (C2-C4), secondary / descriptive:
    delta_cot = off - off_nocot, delta_native = on - off (= H5), delta_total = on - off_nocot, with
    95% cluster-bootstrap CIs per model and pooled, one panel per quantity."""
    apply_style(cfg)
    dec = (h5 or {}).get("decomposition") or {}
    if not dec.get("available") or not dec.get("rows"):
        return
    rows = pd.DataFrame(dec["rows"])
    scopes = ["pooled"] + [m for m in dec.get("models", []) if m in set(rows["scope"])]
    quantities = list(DECOMP_QUANTITIES.values())
    titles = {"accuracy": "accuracy", "verbal_resolution": "verbal Murphy resolution",
              "probe_auroc_post_think": "probe AUROC, post_think", "probe_auroc_pre_think": "probe AUROC, pre_think"}
    names = list(DECOMP_CONTRASTS)
    colors = dict(zip(names, (PALETTE[0], PALETTE[1], PALETTE[2])))
    offs = dict(zip(names, (-0.22, 0.0, 0.22)))
    fig, axes = plt.subplots(1, len(quantities), figsize=(cfg.FIG_WIDTH, cfg.FIG_WIDTH * 0.34), squeeze=False)
    for ax, q in zip(axes.ravel(), quantities):
        ax.axhline(0, color=INK3, lw=0.9, ls=(0, (4, 3)), zorder=1)
        for c in names:
            g = rows[(rows["quantity"] == q) & (rows["contrast"] == c)].set_index("scope")
            for i, sc in enumerate(scopes):
                if sc not in g.index or not np.isfinite(g.loc[sc, "delta"]):
                    continue
                d, lo, hi = g.loc[sc, "delta"], g.loc[sc, "lo"], g.loc[sc, "hi"]
                err = None if not (np.isfinite(lo) and np.isfinite(hi)) else [[max(d - lo, 0)], [max(hi - d, 0)]]
                ax.errorbar(i + offs[c], d, yerr=err, fmt="o", color=colors[c], mec=SURFACE, mew=0.8,
                            capsize=2.2, elinewidth=1.2, zorder=3)
        ax.set_xticks(range(len(scopes)))
        ax.set_xticklabels(["pooled" if s_ == "pooled" else short_model_name(s_) for s_ in scopes],
                           rotation=35, ha="right")
        ax.set_title(titles[q], fontsize=8.4)
        ax.grid(axis="x", visible=False)
    fig.legend(handles=[Line2D([], [], color=colors[c], marker="o", ls="", mec=SURFACE,
                               label=f"{c}: {DECOMP_CONTRASTS[c][0]} - {DECOMP_CONTRASTS[c][1]}") for c in names],
               loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout()
    save_fig(fig, "fig9_h5_decomposition", cfg,
             "Figure 9 - H5 decomposition on the reasoning tiers (C2-C4), secondary and descriptive: effect of the "
             "brief prompted CoT (off - off_nocot), native thinking beyond it (on - off, i.e. H5 itself) and "
             "thinking vs no reasoning (on - off_nocot), paired per item with 95% cluster-bootstrap CIs, per "
             "model and pooled.")


def stage_figures(signals: pd.DataFrame, sweep: pd.DataFrame, h1: dict, h3: dict,
                  abst: dict, corr: pd.DataFrame, commitments: dict, cfg: Config, *,
                  h5: "dict | None" = None, sweep_all: "pd.DataFrame | None" = None,
                  gate3: "dict | None" = None) -> None:
    """`sweep` is the Gate-3-filtered default view (fig4); fig8 reads the FULL sweep (`sweep_all`:
    both taps, thinking on) and applies the Gate 3 validity filter itself."""
    for fn, args in (
        (fig1_calibration, (signals, h1, cfg)),
        (fig2_quadrant, (cfg, abst)),
        (fig3_model_delta, (h3, cfg)),
        (fig4_depth_curves, (sweep, cfg)),
        (fig5_accuracy_grid, (commitments, cfg)),
        (fig6_correlations, (corr, cfg)),
        (fig7_h5_deltas, (h5 or {}, cfg)),
        (fig8_dual_tap_depth, (sweep_all if sweep_all is not None else pd.DataFrame(), cfg, gate3)),
        (fig9_h5_decomposition, (h5 or {}, cfg)),
    ):
        try:
            fn(*args)
        except Exception as exc:                          # noqa: BLE001
            LOG.log("figure_failed", figure=fn.__name__, error=str(exc)[:200])
# %%
# ============================================================================
# CELL 20 — table export (CSV + LaTeX), research-paper shaped
# ============================================================================


def export_table(df: pd.DataFrame, name: str, cfg: Config, caption: str = "",
                 float_fmt: str = "%.3f") -> None:
    if df is None or not len(df):
        return
    df.to_csv(PATHS["tables"] / f"{name}.csv", index=False)
    try:
        df.to_parquet(PATHS["tables"] / f"{name}.parquet", index=False)
    except Exception:                                     # noqa: BLE001
        pass
    if cfg.LATEX_TABLES:
        try:
            tex = df.to_latex(index=False, float_format=float_fmt, escape=True,
                              caption=caption or name.replace("_", " "), label=f"tab:{name}")
            (PATHS["tables"] / f"{name}.tex").write_text(tex)
        except Exception:                                 # noqa: BLE001
            pass
    LOG.log("table_saved", name=name, rows=len(df), cols=len(df.columns))


def stage_tables(bank: dict, graded: pd.DataFrame, signals: pd.DataFrame, sweep: pd.DataFrame,
                 entropy: pd.DataFrame, corr: pd.DataFrame, commitments: dict, h0: dict,
                 h1: dict, h2: dict, h3: dict, h4: dict, abst: dict, omni: pd.DataFrame,
                 cfg: Config, *, h4_post: "dict | None" = None, h5: "dict | None" = None,
                 pilot: "pd.DataFrame | None" = None) -> None:
    # T1 — dataset composition
    export_table(pd.DataFrame([
        dict(tier=t, label=TIER_SPECS[t]["label"], family=TIER_SPECS[t]["family"],
             answer_form=TIER_SPECS[t]["answer_form"], difficulty=TIER_SPECS[t]["difficulty"],
             source=TIER_SPECS[t]["hf_id"], n=len(bank.get(t, [])),
             n_train=sum(r["split"] == "train" for r in bank.get(t, [])),
             n_cal=sum(r["split"] == "calibration" for r in bank.get(t, [])),
             n_test=sum(r["split"] == "test" for r in bank.get(t, [])),
             max_new_tokens=TIER_SPECS[t]["max_new_tokens"])
        for t in cfg.active_tiers()]), "t1_dataset_composition", cfg,
        "Six-tier retrieval→reasoning ladder with per-cell splits.")

    # T2 — cell commitment (the ragged grid)
    export_table(pd.DataFrame(list(commitments.values())), "t2_cell_commitment", cfg,
                 "Pilot accuracy and 25–80% band commitment verdict per cell.")

    # T3 — parse / grading reliability
    if len(graded):
        g = _with_mode(graded).groupby(["model", "tier", "thinking_mode", "variant"]).agg(
            n=("qid", "size"), parse_rate=("parse_ok", "mean"),
            accuracy=("correct", "mean"), resolved_rate=("resolved", "mean")).reset_index()
        export_table(g, "t3_parse_and_accuracy", cfg,
                     "Format-compliance and accuracy per (model, tier, elicitation format).")
        export_table(graded.groupby(["answer_form", "grader"]).size().reset_index(name="n"),
                     "t4_grader_tier_usage", cfg,
                     "Which grading tier resolved each item — the LLM-judge-free audit trail.")

    # T5 — H0 / Gate 2
    export_table(pd.DataFrame([{"pair": k, **v} for k, v in h0.get("pairs", {}).items()]),
                 "t5_h0_format_agreement", cfg,
                 "Pairwise Spearman across verbalized formats A/B/C (Gate 2).")

    # T6 — H1 / Murphy
    h1_modes = h1.get("by_mode") or {h1.get("thinking_mode", "off"): h1}
    export_table(pd.DataFrame([{"thinking_mode": m_, "signal": s, **v}
                               for m_, r_ in h1_modes.items() for s, v in r_.get("pooled", {}).items()]),
                 "t6_h1_murphy_decomposition", cfg,
                 "Per-signal ECE, Brier and Murphy components on the test split (own rows), per thinking mode.")
    export_table(pd.DataFrame([{"thinking_mode": m_, "signal": s, **v}
                               for m_, r_ in h1_modes.items()
                               for s, v in (r_.get("complete_case", {}).get("per_signal", {})).items()]),
                 "t6b_h1_complete_case", cfg,
                 "H1 primary: complete-case Murphy reliability/resolution/uncertainty, Brier, ECE (10 and 15 bins).")

    # T7 — probe sweep + T8 depth onsets
    export_table(sweep, "t7_probe_sweep", cfg,
                 "Probe AUROC per (cell × layer percentile) with shuffle-null and surface baselines.")
    h4_rows = [o for r_ in (h4.get("by_mode") or {h4.get("thinking_mode", "off"): h4}).values()
               if r_.get("available") for o in r_["onsets"]]
    if h4_rows:
        export_table(pd.DataFrame(h4_rows), "t8_h4_depth_onsets", cfg,
                     "Onset percentile (first layer reaching the AUROC gate) per tier and model.")

    # T9 — correlations, T10 — Omniscience-Index, T11 — abstention
    export_table(corr, "t9_signal_correlations", cfg,
                 "Spearman on raw scores and Pearson on calibrated scores.")
    export_table(omni, "t10_omniscience_index", cfg,
                 "Decision-level Omniscience-Index per model and tier (PLAN §8.2).")
    export_table(pd.DataFrame([{"cell": k, **v} for k, v in abst.get("per_cell", {}).items()]),
                 "t11_abstention_split", cfg,
                 "Justified hedge vs missed knowledge for every Format C Pass (PLAN §4.1).")

    # T12 — per-question master table (the paper's data appendix)
    if len(signals):
        export_table(signals, "t12_per_question_signals", cfg,
                     "Per-question raw and calibrated values for all three signals.")
    if len(entropy):
        export_table(entropy, "t13_semantic_entropy", cfg,
                     "Semantic-entropy cluster statistics per question.")

    # T14 — hypothesis verdict summary, one row per (hypothesis, thinking_mode, tap). H3 is thinking-off
    # only (pooled row + one row per pair). H4 has a pre_think row per mode (the v3-comparable one) and a
    # secondary post_think row per mode; H5 is one row (on vs off) plus one per sub-test (pooled reasoning).
    rows_v = []
    for hid, gate, res, pass_key, tap_ in (("H0", "Gate 2", h0, "gate2_pass", ""), ("H1", "—", h1, "h1_pass", ""),
                                           ("H2", "Gate 1", h2, "h2_pass", ""),
                                           ("H4", "Gate 3", h4, "h4_pass", "pre_think"),
                                           ("H4", "Gate 3", h4_post or {}, "h4_pass", "post_think")):
        if not res:
            continue
        for m_, r_ in (res.get("by_mode") or {res.get("thinking_mode", "off"): res}).items():
            rows_v.append(dict(hypothesis=hid, thinking_mode=m_, tap=tap_, gate=gate,
                               passed=r_.get(pass_key), verdict=r_.get("verdict")))
    rows_v.append(dict(hypothesis="H3", thinking_mode="off", tap="pre_think", gate="Gate 4",
                       passed=h3.get("h3_pass"), verdict=h3.get("verdict")))
    for k_, r_ in (h3.get("pairs") or {}).items():
        if len(h3["pairs"]) > 1:
            rows_v.append(dict(hypothesis=f"H3 [{k_}]", thinking_mode="off", tap="pre_think", gate="Gate 4",
                               passed=r_.get("h3_pass"), verdict=r_.get("verdict")))
    if h5:
        rows_v.append(dict(hypothesis="H5", thinking_mode="on-off", tap="", gate="Gate 5",
                           passed=h5.get("h5_pass"), verdict=h5.get("verdict")))
        for r_ in h5.get("rows", []):
            if r_["scope"] == "pooled" and r_["family"] == "reasoning":
                rows_v.append(dict(
                    hypothesis=f"H5 [{r_['subtest']}]", thinking_mode="on-off",
                    tap={"H5d": "post_think", "H5e": "post_think vs pre_think", "H5f": "post_think vs pre_think"}.get(r_["subtest"], ""),
                    gate="Gate 5", passed=r_["passes"],
                    verdict=(f"delta {r_['delta']:.3f} [{r_['lo']:.3f}, {r_['hi']:.3f}], Holm p {r_['p_holm']:.3g}"
                             if np.isfinite(r_["delta"]) and np.isfinite(r_["lo"]) else "not estimable")))
    rows_v.sort(key=lambda r: (r["hypothesis"], r["thinking_mode"] != "off", r["thinking_mode"], r["tap"]))
    export_table(pd.DataFrame(rows_v), "t15_hypothesis_verdicts", cfg, "Pre-registered hypothesis verdicts.")

    # T16 — H5 per model x tier family x sub-test; T17 — Phase 5A pilot summary (PLAN_v4 §9)
    if h5 and h5.get("rows"):
        t16 = pd.DataFrame(h5["rows"])
        t16 = t16[["model", "family", "subtest", "delta", "lo", "hi", "p", "p_holm", "passes", "n_items", "n_units",
                   "beats_trace", "wrong_direction", "retrieval_prediction_met"]].rename(
                       columns={"lo": "ci_lo", "hi": "ci_hi", "passes": "pass"})
        export_table(t16, "t16_h5_thinking_effect", cfg,
                     "H5 thinking effect: paired delta, 95% cluster-bootstrap CI, p, Holm-adjusted p (within model x "
                     "family over H5a-H5f) and pass flag, per model and pooled, reasoning vs retrieval vs contrast.")
    dec_ = (h5 or {}).get("decomposition") or {}
    if dec_.get("available") and dec_.get("rows"):
        t16b = pd.DataFrame(dec_["rows"])[["scope", "contrast", "quantity", "delta", "lo", "hi", "p", "p_holm",
                                           "sig_holm", "n_items", "n_units"]].rename(
                                               columns={"scope": "model", "lo": "ci_lo", "hi": "ci_hi"})
        export_table(t16b, "t16b_h5_decomposition", cfg,
                     "H5 decomposition (secondary, descriptive; reasoning tiers C2-C4): delta_cot = off - off_nocot, "
                     "delta_native = on - off (= H5), delta_total = on - off_nocot; paired delta, 95% cluster-bootstrap "
                     "CI, p and Holm-adjusted p (within model over contrast x quantity).")
    if pilot is not None and len(pilot):
        export_table(pilot, "t17_pilot_summary", cfg,
                     "Phase 5A pilot summary per (model, tier, thinking mode); logprob-parity columns are filled in Phase 5A.")


# %%
# ============================================================================
# CELL 21 — compute ledger (X2) + §17.2 run-log report
# ============================================================================


def compute_ledger(cfg: Config) -> pd.DataFrame:
    """Actual GPU seconds spent per (model, tier, stage), from the event log —
    the X2 ledger PLAN §10 asks for, measured rather than estimated."""
    rows = []
    for ev in jsonl_read(PATHS["logs"] / "events.jsonl"):
        if ev.get("event") == "stage_timing":
            rows.append({k: ev.get(k) for k in ("model", "tier", "stage", "thinking_mode", "seconds",
                                                "generated", "out_tokens", "parse_rate")})
    df = pd.DataFrame(rows)
    if len(df):
        df["gpu_hours"] = df["seconds"] / 3600.0
        df.to_parquet(PATHS["derived"] / "compute_ledger.parquet", index=False)
    return df


def stage_report(bank: dict, commitments: dict, h0: dict, h1: dict, h2: dict, h3: dict,
                 h4: dict, gate3: dict, judge: dict, sanity: dict, hlr: dict, cfg: Config,
                 popularity: "dict | None" = None, matched: "dict | None" = None,
                 h5: "dict | None" = None, h4_post: "dict | None" = None,
                 gate5: "dict | None" = None) -> dict:
    ledger = compute_ledger(cfg)
    total_h = float(ledger["gpu_hours"].sum()) if len(ledger) else 0.0
    committed = [k for k, v in commitments.items() if v["committed"]]
    gates = {
        "gate1_grading_sanity": {
            # Human sheet is authoritative; the judge is a second opinion.
            # `pass: null` means UNVERIFIED, not passed.
            "pass": judge.get("gate1_pass"),
            "source": ("human_manual_sheet" if (judge.get("manual") or {}).get("available")
                       else "automated_judge" if judge.get("agreement_overall") is not None
                       else "none"),
            "automated_agreement": judge.get("agreement_overall"),
            "manual_agreement": (judge.get("manual") or {}).get("agreement"),
            "manual_rows_labelled": (judge.get("manual") or {}).get("n_labelled", 0),
            "manual_rows_total": (judge.get("manual") or {}).get("n_rows", 0),
            "manual_disagreements": (judge.get("manual") or {}).get("n_disagreements", 0),
            "manual_by_grader": (judge.get("manual") or {}).get("by_grader", {}),
            "threshold": cfg.GATE1_AGREEMENT,
            "note": ("Gate 1 closes on the HUMAN check sheet (PLAN §16). A null verdict means "
                     "the sheet is unfilled — it must not be reported as passed."),
        },
        "gate2_format_agreement": {"pass": h0.get("gate2_pass"),
                                   "min_lower_ci": min([v["lo"] for v in h0.get("pairs", {}).values()
                                                        if np.isfinite(v.get("lo", np.nan))] or [np.nan])},
        "gate3_probe_validity": {
            "cells": len(gate3), "passed": sum(v["passes"] for v in gate3.values()),
            "dirty_activation_cells": sum(1 for v in gate3.values() if not v["activations_clean"]),
            "p0_negative_control_failures": sum(1 for v in gate3.values()
                                                if not v.get("p0_neg_control_pass")),
            "enforced": cfg.GATE3_ENFORCE,
        },
        "gate4_model_comparison": {"pass": h3.get("h3_pass"), "available": h3.get("available")},
        # PLAN_v4 §7. Thresholds marked [5A] read "pending 5A" until the pilot freezes them.
        "gate5_thinking_pipeline": gate5 or {"status": "not evaluated (no thinking-on signals)"},
    }
    report = {
        "provenance": PROV,
        "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "grid": {"models": cfg.active_models(), "tiers": cfg.active_tiers(),
                 "cells_total": len(commitments), "cells_committed": len(committed),
                 "ragged_by": len(commitments) - len(committed)},
        "questions": {t: len(v) for t, v in bank.items()},
        "gates": gates,
        # Top level = thinking OFF (v3-shaped); every mode is under hypotheses_by_mode.
        "hypotheses": {"H0": h0.get("verdict"), "H1": h1.get("verdict"), "H2": h2.get("verdict"),
                       "H3": h3.get("verdict"), "H4": h4.get("verdict"),
                       "H4_post_think": (h4_post or {}).get("verdict"), "H5": (h5 or {}).get("verdict")},
        "h5": {k: (h5 or {}).get(k) for k in ("available", "h5_pass", "passing_subtests", "wrong_direction",
                                               "falsification", "models", "excluded_models",
                                               "hierarchical_regression_thinking_mode")},
        "h5_excluded_cells": (h5 or {}).get("excluded_cells", []),
        "hypotheses_by_mode": {
            m_: {hid: ((res.get("by_mode") or {}).get(m_) or {}).get("verdict")
                 for hid, res in (("H0", h0), ("H1", h1), ("H2", h2), ("H4", h4))}
            for m_ in sorted({m for res in (h0, h1, h2, h4) for m in (res.get("by_mode") or {})})},
        # Qualifiers that change how a verdict should be read. Gate 3 removes a
        # failing cell's internal signal, which shrinks the grid H1 compares
        # over and the grid H4's depth curves are drawn from; a bare verdict
        # string does not show that.
        "hypothesis_qualifiers": {
            "H1_like_for_like": (h1.get("coverage") or {}).get("like_for_like"),
            "H1_coverage_warning": (h1.get("coverage") or {}).get("warning"),
            "H1_cells_all_three_signals": (h1.get("coverage") or {}).get("cells_all_three_signals", []),
            "H2_failing_conjuncts": [k for k, v in (h2.get("conjuncts") or {}).items() if not v],
            "H2_gate3_cells_failing": h2.get("gate3_cells_failing", []),
            "H3_excluded_missing_signal": h3.get("n_excluded_missing_signal"),
            "H3_pairs_untestable": (h3.get("pooled") or {}).get("untestable", {}),
            "H4_gate3_excluded_cells": h4.get("gate3_excluded_cells", []),
            "H4_coverage_note": h4.get("coverage_note"),
            "H4_post_think_gate3_excluded_cells": (h4_post or {}).get("gate3_excluded_cells", []),
            "internal_cells_skipped": sorted(
                (json_read(PATHS["derived"] / "internal_gate3_skipped.json", {}) or {})),
        },
        "canonical_format": (json_read(PATHS["derived"] / "calibration_meta.json", {}) or {})
                            .get("canonical_format"),
        "entropy_sanity": sanity,
        "hierarchical_regression": {k: hlr.get(k) for k in
                                    ("method", "n", "pseudo_r2", "converged",
                                     "random_intercepts_requested", "random_intercepts_fitted",
                                     # without these, a failed fit reads as a
                                     # successful one with a null pseudo-R2
                                     "error", "reason", "available",
                                     "signals_dropped_all_missing",
                                     "signals_near_all_missing")},
        # The base-rate control that replaced cell deletion, and the popularity
        # manipulation the deletion had erased (AUDIT findings 5 and 9). These
        # wrote their own JSON but appeared in no report, so a reader of
        # final_report.json could not tell they had run.
        "base_rate_control": {
            "band_mode": ("covariate" if cfg.COMMIT_CELLS_OUTSIDE_BAND else "deletion"),
            "accuracy_band": list(cfg.ACCURACY_BAND),
            "cells_out_of_band": sum(1 for v in commitments.values() if not v.get("in_band")),
            "difficulty_matched": {"available": (matched or {}).get("available", False),
                                   "tiers": sorted((matched or {}).get("per_tier", {})),
                                   "artifact": "derived/difficulty_matched.json"},
        },
        "popularity_gradient": {
            "available": (popularity or {}).get("available", False),
            "tiers_covered": (popularity or {}).get("tiers_covered", []),
            "coverage_warning": (popularity or {}).get("coverage_warning"),
            "contrasts": (popularity or {}).get("contrasts", {}),
            "artifact": "derived/popularity_gradient.json",
        },
        "compute": {"measured_gpu_hours": round(total_h, 3),
                    "by_model": (ledger.groupby("model")["gpu_hours"].sum().round(3).to_dict()
                                 if len(ledger) else {})},
        "judge": {k: judge.get(k) for k in ("enabled", "judge_model", "n_decided",
                                            "agreement_overall", "agreement_by_grader")},
        "artifacts": {"figures": sorted(p.name for p in PATHS["figures"].glob("*.png")),
                      "tables": sorted(p.name for p in PATHS["tables"].glob("*.csv")),
                      "derived": sorted(p.name for p in PATHS["derived"].glob("*"))},
    }
    json_write(PATHS["meta"] / "final_report.json", report)

    # §17.2 run-log rows, ready to paste into PLAN.md.
    # PLAN §0 still says "no runs yet" and §17.2 is empty after three runs
    # (AUDIT finding 8). Provenance is emitted here in paste-ready form so
    # closing that gap is a copy, not a reconstruction from memory.
    unbound = str(PROV.get("code_sha", "")).startswith("UNBOUND")
    lines = [
        f"### Run `{cfg.RUN_NAME}` — {report['finished_utc']}",
        "",
        f"- code_sha    : `{PROV.get('code_sha')}`"
        + ("  **UNBOUND — this run is not traceable to a commit**" if unbound else ""),
        f"- config_hash : `{PROV.get('config_hash')}`",
        f"- seed        : {PROV.get('seed')}",
        f"- platform    : {PROV.get('platform')}  ·  dtype {PROV.get('dtype')}",
        f"- torch {PROV.get('torch')} · transformers {PROV.get('transformers')} "
        f"· math_verify {PROV.get('math_verify')}",
        f"- grid        : {len(committed)}/{len(commitments)} cells committed",
        f"- GPU-hours   : {round(total_h, 3)}",
        f"- canonical verbal format: {report.get('canonical_format')}",
        "",
        "| Run-log ID | What it did | Outcome | Headline |",
        "|---|---|---|---|",
    ]
    for hid, verdict in report["hypotheses"].items():
        if verdict:
            lines.append(f"| {cfg.RUN_NAME}_{hid} | {hid} per PLAN §13 | "
                         f"{'pass' if 'supported' in str(verdict) else 'null/falsified'} | {verdict} |")
    (PATHS["meta"] / "run_log_rows.md").write_text("\n".join(lines))
    if unbound:
        LOG.log("provenance_unbound", note="code_sha is UNBOUND — set CODE_SHA before a production run")
    LOG.log("report_written", cells_committed=len(committed), gpu_hours=round(total_h, 2))
    return report


# %%
# ============================================================================
# CELL 22 — MAIN driver
# Per model: run every generation stage, checkpoint, then FREE GPU MEMORY.
# ============================================================================


def timed(stage: str, model: str, fn: Callable, *args, thinking_mode: str = "") -> dict:
    t0 = time.time()
    res = fn(*args)
    for tier_key, st in (res or {}).items():
        if isinstance(st, dict):
            LOG.log("stage_timing", stage=stage, model=model, thinking_mode=thinking_mode,
                    tier=str(tier_key).split(":")[0],
                    seconds=st.get("seconds", 0.0), generated=st.get("generated", 0),
                    out_tokens=st.get("out_tokens", 0), parse_rate=round(st.get("parse_rate", 0.0), 4))
    LOG.log("stage_done", stage=stage, model=model, thinking_mode=thinking_mode, secs=round(time.time() - t0, 1))
    return res


def run_generation_stages_for_model(model: str, bank: dict, committed: set[str],
                                    cfg: Config, tiers: Sequence[str] | None = None,
                                    purge: bool = False) -> None:
    """Load one model, run every enabled generation stage, then tear it down.

    `tiers` restricts this worker to a slice of the ladder — that is how
    MODEL_REPLICAS shards work across replicas of the same weights.

    `purge` deletes the on-disk snapshot afterwards. It must stay False on the
    pilot pass: the band gate needs every model's pilot before any cell can be
    committed, so each model is loaded twice, and purging after pass 1 would
    force a full re-download for pass 2.
    """
    sub = replace(cfg, ONLY_TIERS=tuple(tiers)) if tiers else cfg
    gen_needed = any(st in cfg.STAGES for st in ("pilot", "verbal", "forced", "sample"))
    lm = None
    ex_lm = None
    try:
        if gen_needed:
            lm = load_model(model, cfg)                    # cfg.GEN_BACKEND
        # One model load serves every thinking mode (same weights). Stage-major
        # within a mode so each (model, tier, mode) raw file is written by one
        # stage at a time.
        for mode in cfg.thinking_modes_for(model):
            if "pilot" in cfg.STAGES:
                timed("pilot", model, stage_pilot, lm, bank, sub, mode, thinking_mode=mode)
            if "verbal" in cfg.STAGES:
                timed("verbal", model, stage_verbal, lm, bank, sub, committed, mode, thinking_mode=mode)
            if "forced" in cfg.STAGES:
                timed("forced", model, stage_forced, lm, bank, sub, committed, mode, thinking_mode=mode)
            if "sample" in cfg.STAGES:
                timed("sample", model, stage_sample, lm, bank, sub, committed, mode, thinking_mode=mode)
            if "extract" in cfg.STAGES:
                # HF prefill only (spec §3): reuse an HF model if generation loaded one,
                # otherwise load one HF model for all thinking modes. Never a vLLM engine.
                if ex_lm is None:
                    ex_lm = lm if getattr(lm, "backend", None) == "hf" else load_model(model, cfg, backend="hf")
                timed("extract", model, stage_extract, ex_lm, bank, sub, committed, mode, thinking_mode=mode)
    except Exception as exc:                              # noqa: BLE001
        LOG.log("model_failed", model=model, error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        # GPU memory is always cleared here; disk is only reclaimed when the
        # caller says this was the model's final pass.
        if ex_lm is not None and ex_lm is not lm:
            free_model(ex_lm, cfg, purge=purge and lm is None)
        free_model(lm, cfg, purge=purge)


def replica_tier_shards(tiers: list[str], n: int) -> list[list[str]]:
    return [tiers[i::n] for i in range(min(n, len(tiers)))]


def _pipeline_script_path() -> Path:
    """The .py a child process runs. Next to this module when it is a script;
    in a notebook there is no `__file__`, so it must sit in the working dir (the
    molab flow clones the repo, which puts it there)."""
    f = globals().get("__file__")
    cands = ([Path(f)] if f else []) + [Path.cwd() / "confidence_pipeline.py"]
    for c in cands:
        if c.exists():
            return c.resolve()
    raise FileNotFoundError(
        "confidence_pipeline.py was not found next to this notebook. With GEN_BACKEND='vllm' each "
        "phase runs in its own child process, and that needs the .py on disk: run "
        "`python confidence_pipeline.py` from the repo, or upload/clone confidence_pipeline.py into "
        f"{Path.cwd()}.")


def run_isolated(phase: str, models: Sequence[str] = (), cfg: "Config | None" = None) -> None:
    """Run one phase (for one model, when `models` is given) in a fresh OS process:
    `python confidence_pipeline.py --phase <phase> --only-models <m>`, with the parent's
    full Config handed over in `CONFIDENCE_CFG_JSON`. Sequential, output streamed,
    raises `subprocess.CalledProcessError` on a non-zero exit."""
    cfg = CFG if cfg is None else cfg
    cmd = [sys.executable, str(_pipeline_script_path()), "--phase", phase]
    if models:
        cmd += ["--only-models", ",".join(models)]
    env = {**os.environ, "CONFIDENCE_CFG_JSON": cfg_to_json(cfg), "CONFIDENCE_CHILD": "1",
           "PYTHONUTF8": "1"}
    LOG.log("child_start", phase=phase, models=list(models))
    subprocess.run(cmd, check=True, env=env)
    LOG.log("child_done", phase=phase, models=list(models))


def needs_isolation(cfg: Config) -> bool:
    """True when this process must NOT run the generation itself: the vLLM backend
    with a gen/all phase and at least one generation or extraction stage."""
    return (cfg.GEN_BACKEND == "vllm" and cfg.PHASE in ("gen", "all")
            and any(st in cfg.STAGES for st in ("pilot", "verbal", "forced", "sample", "extract")))


def orchestrate_isolated(cfg: Config) -> None:
    """Spec §3 process separation. This (parent) process never creates a vLLM
    engine, loads an HF model or loads the NLI grader; it only launches children:

      data                      one child
      gen, per model            gen_pilot (vLLM engine #1, pilot) -> band (NLI grader,
                                grades that model's pilot, writes its cells'
                                commitments) -> gen_main (vLLM engine #2: verbal,
                                forced, sample)
      extract, per model        one child (HF; Phase 3b)
      analysis                  one child (NLI grader, probes, stats, report)

    The band gate gets its own child because it grades with the DeBERTa NLI model
    on the GPU: it must never share a process (or the GPU's 0.90 memory budget)
    with a live vLLM engine. A per-model verdict depends only on that model's pilot,
    so running it per model is equivalent to the old all-pilots-then-gate order."""
    if IS_CHILD:
        raise RuntimeError("a child process must not orchestrate further children")
    phases = ["data", "gen", "extract", "analysis"] if cfg.PHASE == "all" else [cfg.PHASE]
    models = cfg.active_models()
    for ph in phases:
        own = [st for st in cfg.STAGES if st in PHASE_STAGES[ph]]
        if not own:
            continue
        if ph == "gen":
            for m in models:
                if "pilot" in own:
                    run_isolated("gen_pilot", [m], cfg)
                    run_isolated("band", [m], cfg)
                if any(st in own for st in PHASE_STAGES["gen_main"]):
                    run_isolated("gen_main", [m], cfg)
        elif ph in ("extract", "gen_pilot", "band", "gen_main"):
            for m in models:
                run_isolated(ph, [m], cfg)
        else:
            run_isolated(ph, [], cfg)


def run_pipeline(cfg: Config, judge_cfg: JudgeConfig) -> dict:
    t_start = time.time()
    cfg = replace(cfg, STAGES=effective_stages(cfg))          # what this PHASE owns
    LOG.log("pipeline_start", stages=list(cfg.STAGES), models=cfg.active_models(),
            phase=cfg.PHASE, backend=cfg.GEN_BACKEND)
    if needs_isolation(cfg):
        orchestrate_isolated(cfg)
        LOG.log("pipeline_done", minutes=round((time.time() - t_start) / 60, 1), isolated=True)
        return {}
    phase, stages = cfg.PHASE, cfg.STAGES
    do_pilot = "pilot" in stages and phase != "band"
    do_band = "pilot" in stages and phase in ("all", "gen", "band")
    gen_stages = tuple(s for s in stages if s in ("verbal", "forced", "sample", "extract"))
    if cfg.GEN_BACKEND == "vllm" and (do_pilot or gen_stages) \
            and (cfg.MODEL_EXEC != "sequential" or cfg.MODEL_REPLICAS > 1):
        raise ValueError("GEN_BACKEND='vllm' needs MODEL_EXEC='sequential' and MODEL_REPLICAS=1: "
                         "one vLLM engine per process, one model per process")

    # ---- shared question bank (model-independent, built once) -------------
    bank = build_question_bank(cfg) if "data" in stages else json_read(
        PATHS["data"] / "question_bank.json", {})
    if not bank:
        raise RuntimeError("no question bank — run the 'data' stage first")

    # The NLI grader is created only where it is used (band gate, grading,
    # entropy), so a gen_pilot / gen_main process (live vLLM engine) never has one.
    nli = NLIGrader(cfg.NLI_MODEL, cfg.NLI_ENTAIL_THRESHOLD, cfg.NLI_BATCH_SIZE,
                    cfg.resolved_dtype(), "cuda" if DEVICES["cuda"] else "cpu") \
        if cfg.USE_NLI_FALLBACK and (do_band or "grade" in stages or "entropy" in stages) else None

    # ---- pass 1: pilots, then the band gate decides the ragged grid -------
    commitments = json_read(PATHS["derived"] / "cell_commitments.json", {})
    if do_pilot:
        for model in cfg.active_models():
            run_generation_stages_for_model(
                model, bank, set(), replace(cfg, STAGES=("pilot",)))
    if do_band:
        commitments = evaluate_band_gate(bank, cfg, nli)
    committed = {k for k, v in commitments.items() if v.get("committed")}
    if not committed and any(s in cfg.STAGES for s in ("sample", "extract")):
        LOG.log("no_committed_cells", note="band gate excluded every cell; "
                "set COMMIT_CELLS_OUTSIDE_BAND=True to override")

    # ---- pass 2: the heavy generation stages, per model wave --------------
    if gen_stages:
        gcfg = replace(cfg, STAGES=gen_stages)
        for wave in plan_model_batches(cfg.active_models(), cfg):
            shards = replica_tier_shards(cfg.active_tiers(), cfg.MODEL_REPLICAS) \
                if cfg.MODEL_REPLICAS > 1 else [None]
            jobs = [(m, sh) for m in wave for sh in shards]
            # This is each model's FINAL pass, so disk may be reclaimed here.
            # Never with replicas/shards: the last shard to finish would delete
            # a snapshot its siblings are still reading.
            purge = (cfg.PURGE_WEIGHTS == "after_model" and len(jobs) == len(wave))
            if len(jobs) == 1:
                run_generation_stages_for_model(jobs[0][0], bank, committed, gcfg,
                                                jobs[0][1], purge=purge)
            else:
                LOG.log("wave_start", models=wave, replicas=cfg.MODEL_REPLICAS, jobs=len(jobs))
                with ThreadPoolExecutor(max_workers=len(jobs)) as ex:
                    futs = [ex.submit(run_generation_stages_for_model, m, bank, committed,
                                      gcfg, sh, purge)
                            for m, sh in jobs]
                    for f in futs:
                        f.result()
            free_cuda()

    if phase not in ("all", "analysis"):                    # data / gen* / band / extract end here
        if nli is not None:
            nli.free()
        LOG.log("pipeline_done", minutes=round((time.time() - t_start) / 60, 1), phase=phase)
        return {"bank": bank, "commitments": commitments}

    # ---- analysis (CPU + the small NLI model only) ------------------------
    graded = stage_grade(bank, cfg, nli) if "grade" in cfg.STAGES else \
        pd.DataFrame(jsonl_read(PATHS["derived"] / "graded.jsonl"))
    sanity = entropy_sanity_check(cfg)
    entropy = stage_entropy(bank, cfg, nli) if "entropy" in cfg.STAGES else \
        (pd.read_parquet(PATHS["derived"] / "entropy.parquet")
         if (PATHS["derived"] / "entropy.parquet").exists() else pd.DataFrame())
    if nli is not None:
        nli.free()

    sweep = stage_probe(bank, graded, entropy, commitments, cfg) if "probe" in cfg.STAGES else \
        (pd.read_parquet(PATHS["derived"] / "probe_sweep.parquet")
         if (PATHS["derived"] / "probe_sweep.parquet").exists() else pd.DataFrame())
    stage_gate5_identity(cfg, commitments) if "probe" in cfg.STAGES else None
    # Only trust the blocked-cell list when the probe stage actually produced
    # it this run; on a stats-only rerun the file on disk describes a different
    # set of activations.
    gate3 = gate3_verdict(sweep, cfg,
                          blocked=(json_read(PATHS["derived"] / "gate3_blocked_cells.json", {})
                                   if "probe" in cfg.STAGES else {}))

    signals, meta = assemble_signals(bank, graded, entropy, sweep, commitments, cfg, gate3=gate3,
                                     trace_meta=load_trace_meta(cfg)) \
        if "calibrate" in cfg.STAGES else (pd.DataFrame(), {"verbal_long": pd.DataFrame()})

    # ---- Gate 1 BEFORE the hypothesis tests ------------------------------
    # PLAN §16 conditions H2 on "AND Gate 1 holds", so the grading-sanity
    # verdict has to exist before H2 is evaluated. The judge used to run after
    # the stats block, which is why H2's pass rule silently dropped the
    # conjunct: the value simply was not available yet (AUDIT finding 8).
    judge = stage_judge(bank, graded, judge_cfg, cfg) if judge_cfg.ENABLED else {"enabled": False}
    if len(graded):
        sheet_path = export_manual_check_sheet(bank, graded, cfg)
        manual = ingest_manual_sheet(sheet_path, cfg)
        judge["manual"] = manual
        judge["gate1_pass"] = combined_gate1(judge, manual, cfg)

    h0 = h1 = h2 = h3 = h4 = h4_post = h5 = hlr = gate5 = {}
    popularity = matched = {}
    abst = {"by_category": {}, "per_cell": {}}
    corr, omni, pilot = pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    if "stats" in cfg.STAGES and len(signals):
        h0 = test_h0_format_agreement(meta["verbal_long"], cfg)
        h1 = test_h1_signal_calibration(signals, cfg)
        h2 = test_h2_quadrants(signals, bank, cfg,
                               gate1_pass=judge.get("gate1_pass"), gate3=gate3)
        abst = abstention_split(graded, cfg)
        omni = omniscience_index(graded)
        h3 = test_h3_base_vs_instruct(signals, abst, cfg, verbal_long=meta["verbal_long"])
        # H4 on both taps: pre_think is the v3-comparable result, post_think the secondary one.
        h4_by_tap = {tap_: test_h4_depth(sweep, cfg, gate3=gate3, tap=tap_) for tap_ in TAPS}
        h4, h4_post = h4_by_tap["pre_think"], h4_by_tap["post_think"]
        hlr = hierarchical_regression(signals, cfg, bank=bank)
        h5 = test_h5(signals, sweep, cfg, gate3=gate3, verbal_long=meta["verbal_long"], hlr=hlr)
        gate5 = gate5_report(signals, cfg)
        pilot = pilot_summary(signals, sweep, cfg, skipped=json_read(PATHS["derived"] / "probe_skipped.json", []),
                              pct_unan=pct_unanimous_table(entropy), verbal_long=meta["verbal_long"],
                              loop_rates=loop_rate_table(cfg))
        popularity = popularity_contrast(signals, graded, cfg)
        matched = difficulty_matched_view(signals, cfg)
        corr = correlation_table(signals, cfg)

    if "figures" in cfg.STAGES:
        # Figure 4 is the depth-curve figure; it must show the same cells H4
        # was computed over, not the unfiltered sweep.
        sweep_fig, _ = gate3_filter_sweep(sweep, gate3, cfg)
        stage_figures(signals, sweep_fig, h1, h3, abst, corr, commitments, cfg,
                      h5=h5, sweep_all=sweep, gate3=gate3)
    if "tables" in cfg.STAGES:
        stage_tables(bank, graded, signals, sweep, entropy, corr, commitments,
                     h0, h1, h2, h3, h4, abst, omni, cfg, h4_post=h4_post, h5=h5, pilot=pilot)
    report = stage_report(bank, commitments, h0, h1, h2, h3, h4, gate3, judge, sanity, hlr, cfg,
                          popularity=popularity, matched=matched, h5=h5, h4_post=h4_post, gate5=gate5) \
        if "report" in cfg.STAGES else {}

    free_cuda()
    if cfg.PURGE_WEIGHTS == "after_run":
        purge_all_weights()
    LOG.log("pipeline_done", minutes=round((time.time() - t_start) / 60, 1))
    return {"bank": bank, "commitments": commitments, "graded": graded, "entropy": entropy,
            "sweep": sweep, "signals": signals, "h0": h0, "h1": h1, "h2": h2, "h3": h3,
            "h4": h4, "h4_post": h4_post, "h5": h5, "gate5": gate5, "pilot": pilot, "hlr": hlr, "corr": corr, "omni": omni, "abstention": abst,
            "popularity": popularity, "difficulty_matched": matched,
            "gate3": gate3, "judge": judge, "report": report}


# %%
# ============================================================================
# CELL 23 — RUN
# Safe to re-execute: every stage is idempotent and resumes from checkpoints.
# ============================================================================
if __name__ == "__main__":
    RESULTS = run_pipeline(CFG, JUDGE)

    print("\n" + "=" * 74)
    print(f"run '{CFG.RUN_NAME}'  ·  config {CFG.hash()}  ·  output {PATHS['root']}")
    print("=" * 74)
    _rep = RESULTS.get("report", {})
    if _rep:
        _g = _rep["grid"]
        print(f"grid          : {_g['cells_committed']}/{_g['cells_total']} cells committed "
              f"({_g['ragged_by']} excluded by the 25–80% band)")
        print(f"gpu measured  : {_rep['compute']['measured_gpu_hours']} hours")
        print("\ngates")
        for k, v in _rep["gates"].items():
            print(f"  {k:26s} {v}")
        print("\nhypotheses")
        for k, v in _rep["hypotheses"].items():
            print(f"  {k}: {v}")
        print(f"\nfigures : {len(_rep['artifacts']['figures'])}  ->  {PATHS['figures']}")
        print(f"tables  : {len(_rep['artifacts']['tables'])}  ->  {PATHS['tables']}")
        print(f"\nNEXT: fill in {PATHS['tables'] / 'gate1_manual_check_sheet.csv'} to close Gate 1,")
        print(f"      then paste {PATHS['meta'] / 'run_log_rows.md'} into PLAN.md §17.2.")

