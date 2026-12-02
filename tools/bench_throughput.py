#!/usr/bin/env python3
"""Phase 5A check 3 - vLLM throughput / thinking-budget benchmark + GPU-hour projection.

Run on the GPU box (Molab), from the repo root, AFTER the question bank is frozen:

    PYTHONUTF8=1 python tools/bench_throughput.py --run-name pilot5a --out confidence_out/pilot5a/bench

One CHILD PROCESS per model (`--worker`): vLLM engines must not be re-created in one process, and a
dead engine must not take the other models' numbers with it. The parent never imports vllm, torch
or the pipeline; it only builds the worker commands, runs them one after another and aggregates
`worker_<model>.json` into `bench.json` + `bench.md`.

The pipeline is imported lazily, inside the worker, by `load_pipeline`: it hands the Config
overrides over in `CONFIDENCE_CFG_JSON` (a partial JSON is fine - missing fields take the Config
defaults) BEFORE `import confidence_pipeline`, exactly the child-process handshake `run_isolated`
uses. Nothing here edits the pipeline.

Pure helpers (no vllm / torch / pipeline needed, unit-tested in tools/tests/test_5a_tools.py):
`summarize_cell`, `parse_nvidia_smi`, `completions_per_tier`, `project_hours`, `build_worker_cmd`.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DEFAULT_MODELS = ["qwen3.5-27b", "qwen3.8-27b", "gemma4-31b-it"]
DEFAULT_BUDGETS = [2048, 4096]
DEFAULT_TIERS = ["C3", "C4"]


# --------------------------------------------------------------------------- pure helpers
def _nan_to_none(o):
    if isinstance(o, float) and not math.isfinite(o):
        return None
    if isinstance(o, dict):
        return {k: _nan_to_none(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_nan_to_none(v) for v in o]
    return o


def _rate(vals):
    vals = [bool(v) for v in vals if v is not None]
    return (sum(vals) / len(vals)) if vals else None


def _pct(vals, q):
    vals = sorted(float(v) for v in vals)
    if not vals:
        return None
    if len(vals) == 1:
        return vals[0]
    pos = (len(vals) - 1) * q / 100.0                 # linear interpolation (numpy default)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(vals) - 1)
    return vals[lo] + (vals[hi] - vals[lo]) * (pos - lo)


def summarize_cell(rows: list[dict], wall_s: float, thinking: bool) -> dict:
    """One (model, mode, budget, tier) cell from per-completion dicts
    {n_gen, thinking_tokens, forced_close, answer_truncated, close_found, loop}.
    `n_gen` is the length of the FINAL id list (cut + appended + Call-2 ids on a forced row):
    generated tokens the cut discarded are not counted, so tok/s is a slight under-estimate
    of raw decode speed on forced rows. The projection below is built on the same quantity,
    so the two stay consistent."""
    n = len(rows)
    gen = [int(r["n_gen"]) for r in rows]
    total = sum(gen)
    out = {
        "n_completions": n, "wall_s": float(wall_s), "gen_tokens": total,
        "tok_per_s": (total / wall_s) if wall_s > 0 else None,
        "mean_tokens": (total / n) if n else None,
        "sec_per_completion": (wall_s / n) if n else None,
        "answer_truncated_rate": _rate(r.get("answer_truncated") for r in rows),
    }
    if thinking:
        tt = [r["thinking_tokens"] for r in rows if r.get("thinking_tokens") is not None]
        out.update({
            "forced_close_rate": _rate(r.get("forced_close") for r in rows),
            "loop_rate": _rate(r.get("loop") for r in rows),
            "close_found_rate": _rate(r.get("close_found") for r in rows),
            # Gate 5.2 counts forced rows as found (the pipeline inserted the token).
            "close_found_incl_forced_rate": _rate(bool(r.get("close_found")) or bool(r.get("forced_close"))
                                                  for r in rows),
            "thinking_tokens_mean": (sum(tt) / len(tt)) if tt else None,
            "thinking_tokens_median": _pct(tt, 50),
            "thinking_tokens_p95": _pct(tt, 95),
        })
    return out


def parse_nvidia_smi(text: str) -> list[int]:
    """`nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits` -> MiB per GPU."""
    out = []
    for line in (text or "").splitlines():
        line = line.strip().split(" ")[0]
        if line.isdigit():
            out.append(int(line))
    return out


def completions_per_tier(p: dict) -> dict:
    """Generation requests per (model, thinking mode, tier) over the full run, from stage params
    `p` (n_pilot, n_agreement, n_per_cell, n_samples, verbal_formats, committed_frac, c_pass_frac).
      pilot   N_PILOT x 1 (FORCED format)
      verbal  items x len(formats); items = agreement subset for every cell + the rest of the cell
              only where committed (committed_frac of cells)
      forced  one FORCED completion per Format-C PASS (c_pass_frac of the verbal items)
      sample  committed cells only: N_PER_CELL x N_SAMPLES"""
    cf = float(p["committed_frac"])
    items_verbal = p["n_agreement"] + cf * max(p["n_per_cell"] - p["n_agreement"], 0)
    d = {
        "pilot": float(p["n_pilot"]),
        "verbal": items_verbal * len(p["verbal_formats"]),
        "forced": items_verbal * float(p["c_pass_frac"]),
        "sample": cf * p["n_per_cell"] * p["n_samples"],
    }
    d["total"] = sum(d.values())
    return d


def _agg(cells: list[dict]) -> dict:
    n = sum(c["n_completions"] for c in cells)
    w = sum(c["wall_s"] for c in cells)
    g = sum(c["gen_tokens"] for c in cells)
    return {"n": n, "wall_s": w, "tokens": g,
            "tok_per_s": (g / w) if w > 0 else None,
            "mean_tokens": (g / n) if n else None,
            "sec_per_completion": (w / n) if n else None}


def tier_has_mode(tier_params: dict, mode: str) -> bool:
    """Mirror of the pipeline's `mode_applies`: the third arm `off_nocot` runs on CoT tiers only
    (`tier_params["cot"]`, from `stage_params_from_pipeline`; a tier without the key is taken to be
    a CoT tier iff it is in the reasoning family); off / on run on every tier."""
    if mode != "off_nocot":
        return True
    return bool(tier_params.get("cot", tier_params.get("family") == "reasoning"))


def project_hours(cells: list[dict], params: dict, model: str, mode: str, budget) -> dict | None:
    """GPU-hours for one (model, mode, budget) over the whole grid.

    `cells` are the measured cells (dicts with model/mode/budget/tier/family + summarize_cell keys);
    `params["tiers"]` maps every tier of the grid to {"family", "max_new"}.
    tokens method (primary):  sum_tier completions(tier) x mean_tokens(family) / tok_per_s(pooled)
    wall method (check):      sum_tier completions(tier) x sec_per_completion(family)
    A family that was not benchmarked (e.g. retrieval when only C3/C4 ran) is filled in from the other
    family's mean, capped at that tier's hard limit (max_new + budget when thinking on) - an UPPER bound,
    flagged in `assumed_families`."""
    mine = [c for c in cells if c["model"] == model and c["mode"] == mode and c.get("budget") == budget]
    proxy = None
    if not mine and mode == "off_nocot":
        # Not benchmarked: the thinking-off cells are an upper bound (same decoding, but they still
        # carry the REASONING line that off_nocot drops).
        mine = [c for c in cells if c["model"] == model and c["mode"] == "off" and c.get("budget") is None]
        proxy = "off"
    if not mine:
        return None
    pooled = _agg(mine)
    if not pooled["tok_per_s"]:
        return None
    fams = {}
    for f in {c["family"] for c in mine}:
        fams[f] = _agg([c for c in mine if c["family"] == f])
    comps = completions_per_tier(params)["total"]
    hours_tok = hours_wall = 0.0
    assumed = set()
    per_tier = {}
    for t, ts in params["tiers"].items():
        if not tier_has_mode(ts, mode):
            continue
        f = ts["family"]
        cap = ts["max_new"] + (budget if (mode == "on" and budget) else 0)
        if f in fams:
            mt, spc = fams[f]["mean_tokens"], fams[f]["sec_per_completion"]
        else:
            other = max(fams.values(), key=lambda a: a["mean_tokens"])
            mt = min(other["mean_tokens"], cap)
            spc = mt / pooled["tok_per_s"]
            assumed.add(f)
        h_tok = comps * mt / pooled["tok_per_s"] / 3600.0
        h_wall = comps * spc / 3600.0
        hours_tok += h_tok
        hours_wall += h_wall
        per_tier[t] = {"completions": comps, "mean_tokens": mt, "hours_tokens": h_tok, "hours_wall": h_wall}
    return {"model": model, "mode": mode, "budget": budget, "tok_per_s": pooled["tok_per_s"],
            "hours_tokens": hours_tok, "hours_wall": hours_wall, "assumed_families": sorted(assumed),
            "per_tier": per_tier, "proxy_for": proxy}


def project_all(cells: list[dict], params: dict, models: list[str], supports_thinking: dict | None = None) -> list[dict]:
    """Per (model, budget): thinking-on hours + thinking-off hours (off is budget independent)."""
    supports_thinking = supports_thinking or {}
    budgets = sorted({c["budget"] for c in cells if c["mode"] == "on" and c.get("budget")})
    rows = []
    for m in models:
        off = project_hours(cells, params, m, "off", None)
        # third arm (CoT tiers only; thinking-capable models only, i.e. those with thinking-on cells)
        nocot = (project_hours(cells, params, m, "off_nocot", None)
                 if any(c["model"] == m and c["mode"] == "on" for c in cells) else None)
        for b in budgets or [None]:
            on = project_hours(cells, params, m, "on", b)
            if on is None and off is None:
                continue
            tot = ((on["hours_tokens"] if on else 0.0) + (off["hours_tokens"] if off else 0.0)
                   + (nocot["hours_tokens"] if nocot else 0.0))
            totw = ((on["hours_wall"] if on else 0.0) + (off["hours_wall"] if off else 0.0)
                    + (nocot["hours_wall"] if nocot else 0.0))
            rows.append({"model": m, "budget": b,
                         "hours_on": on["hours_tokens"] if on else None,
                         "hours_off": off["hours_tokens"] if off else None,
                         "hours_off_nocot": nocot["hours_tokens"] if nocot else None,
                         "off_nocot_proxy": bool(nocot and nocot.get("proxy_for")),
                         "hours_total": tot, "hours_total_wall_method": totw,
                         "assumed_families": sorted(set((on or {}).get("assumed_families", []))
                                                    | set((off or {}).get("assumed_families", [])))})
    return rows


def build_worker_cmd(args, model: str, python: str | None = None) -> list[str]:
    cmd = [python or sys.executable, str(Path(__file__).resolve()), "--worker", "--model", model,
           "--budgets", *[str(b) for b in args.budgets], "--tiers", *args.tiers,
           "--n-items", str(args.n_items), "--n-samples", str(args.n_samples),
           "--out", str(args.out), "--run-name", args.run_name]
    if args.bank:
        cmd += ["--bank", str(args.bank)]
    if args.no_off:
        cmd.append("--no-off")
    return cmd


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS))
    ap.add_argument("--budgets", nargs="+", type=int, default=list(DEFAULT_BUDGETS))
    ap.add_argument("--tiers", nargs="+", default=list(DEFAULT_TIERS), help="e.g. C3 C4 [R1]")
    ap.add_argument("--n-items", type=int, default=20)
    ap.add_argument("--n-samples", type=int, default=10)
    ap.add_argument("--out", default="confidence_out/pilot5a/bench")
    ap.add_argument("--run-name", default="pilot5a", help="run whose frozen data/question_bank.json is used")
    ap.add_argument("--bank", default=None, help="explicit question_bank.json (default <OUTPUT_ROOT>/<run>/data/...)")
    ap.add_argument("--no-off", action="store_true", help="skip the thinking=off reference runs")
    ap.add_argument("--committed-frac", type=float, default=1.0,
                    help="projection: share of cells that pass the band gate (1.0 = upper bound)")
    ap.add_argument("--c-pass-frac", type=float, default=0.5,
                    help="projection: share of Format-C answers that PASS (-> forced-answer companion)")
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--model", default=None, help=argparse.SUPPRESS)
    return ap


# --------------------------------------------------------------------------- pipeline access
def load_pipeline(overrides: dict):
    """Import confidence_pipeline with Config overrides, via the child-process handshake."""
    os.environ["CONFIDENCE_CFG_JSON"] = json.dumps(overrides)
    os.environ["PYTHONUTF8"] = "1"
    os.chdir(REPO)                                   # the pipeline's relative paths assume the repo root
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    import confidence_pipeline as P                  # noqa: PLC0415  (heavy; worker only)
    return P


class VramSampler(threading.Thread):
    """Polls nvidia-smi: vLLM's engine core is a separate process, so torch.cuda.max_memory_allocated
    in THIS process sees almost nothing. The true peak is the device-level `memory.used`."""

    def __init__(self, period: float = 2.0):
        super().__init__(daemon=True)
        self.period, self.peak, self._stop_evt = period, [], threading.Event()

    def snap(self) -> list[int]:
        try:
            r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True, timeout=10)
            return parse_nvidia_smi(r.stdout)
        except Exception:                            # noqa: BLE001
            return []

    def run(self):
        while not self._stop_evt.is_set():
            s = self.snap()
            if s:
                self.peak = [max(a, b) for a, b in zip(self.peak, s)] if self.peak else s
            self._stop_evt.wait(self.period)

    def stop(self) -> list[int]:
        self._stop_evt.set()
        self.join(timeout=5)
        return self.peak


# The throwaway-bank fallback shrinks these so the bank builds fast. The projection must still use the
# real run's sizes, or every projected hour comes out ~N_PER_CELL_default/50 = 10x too small.
FALLBACK_SIZE_FIELDS = ("N_PER_CELL", "N_PILOT", "N_AGREEMENT", "ONLY_TIERS")


def projection_cfg(P, cfg, fallback: bool):
    """cfg with the fallback's shrunken stage sizes reset to the pipeline's Config defaults."""
    if not fallback:
        return cfg
    from dataclasses import fields, replace
    defaults = {f.name: f.default for f in fields(P.Config) if f.name in FALLBACK_SIZE_FIELDS}
    return replace(cfg, **defaults)


def stage_params_from_pipeline(P, cfg, args) -> dict:
    import inspect
    fmts = ["A", "B", "C"]
    try:
        import re
        m = re.search(r"for variant in \(([^)]*)\)", inspect.getsource(P.stage_verbal))
        if m:
            fmts = [x.strip().strip("\"'") for x in m.group(1).split(",") if x.strip()]
    except Exception:                                # noqa: BLE001
        pass
    return {
        "n_pilot": cfg.N_PILOT, "n_agreement": cfg.N_AGREEMENT, "n_per_cell": cfg.N_PER_CELL,
        "n_samples": args.n_samples, "verbal_formats": fmts,
        "committed_frac": args.committed_frac, "c_pass_frac": args.c_pass_frac,
        "tiers": {t: {"family": P.TIER_SPECS[t]["family"], "max_new": P.TIER_SPECS[t]["max_new_tokens"],
                      "cot": bool(P.TIER_SPECS[t]["cot"])} for t in P.TIER_SPECS},
        "thinking_modes": list(cfg.THINKING_MODES),
        "n_cfg_tiers": len(cfg.active_tiers()),
    }


# --------------------------------------------------------------------------- worker (GPU)
def worker_main(args) -> int:
    from dataclasses import replace
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    root = os.environ.get("BENCH_OUTPUT_ROOT", "")
    bank_path = Path(args.bank) if args.bank else Path(root or "confidence_out") / args.run_name / "data" / "question_bank.json"
    bank_path = bank_path if bank_path.is_absolute() else REPO / bank_path
    run_name, fallback = args.run_name, False
    if not bank_path.exists():
        # No frozen bank: build C3/C4(/R1) rows into a SEPARATE run dir so the real run's bank is never touched.
        run_name, fallback = "bench5a_data", True
    over = {"RUN_NAME": run_name, "N_SAMPLES": args.n_samples}
    if root:
        over["OUTPUT_ROOT"] = root
    if fallback:
        over.update(ONLY_TIERS=list(args.tiers), N_PER_CELL=max(50, args.n_items), N_PILOT=10, N_AGREEMENT=10)
    P = load_pipeline(over)
    cfg0 = P.CFG
    if fallback:
        print(f"[bench] no bank at {bank_path}; building a throwaway bank under run {run_name}", flush=True)
        bank = P.build_question_bank(cfg0)
    else:
        bank = json.loads(bank_path.read_text(encoding="utf-8"))
    spec0 = P.MODEL_SPECS[args.model]
    result = {"model": args.model, "hf_id": spec0["hf_id"], "supports_thinking": spec0["supports_thinking"],
              "bank": str(bank_path), "bank_fallback": fallback, "cells": [], "n_items": args.n_items,
              "n_samples": args.n_samples, "budgets": args.budgets, "tiers": args.tiers,
              "stage_params": stage_params_from_pipeline(P, projection_cfg(P, cfg0, fallback), args),
              "error": None}
    sampler = VramSampler()
    try:
        sampler.snap()
        lm = P.load_model(args.model, cfg0, backend="vllm")
        result["vram_after_load_mib"] = sampler.snap()
        sampler.start()
        import torch
        modes = [("on", b) for b in args.budgets] if spec0["supports_thinking"] else []
        if (not args.no_off) or not modes:
            modes.append(("off", None))
        if spec0["supports_thinking"] and not args.no_off and "off_nocot" in cfg0.THINKING_MODES:
            modes.append(("off_nocot", None))       # third arm: CoT tiers only (below)
        for mode, budget in modes:
            cfg = replace(cfg0, MAX_THINKING_TOKENS=int(budget)) if budget else cfg0
            for tier in args.tiers:
                if not P.mode_applies(mode, tier):
                    continue
                items = bank[tier][: args.n_items]
                tspec = P.TIER_SPECS[tier]
                prompts = [P.build_prompt("SAMPLE", it["question"], tspec, lm.spec, lm.tokenizer, cfg, mode)
                           for it in items]
                ids = [P.prompt_token_ids(lm.tokenizer, p_) for p_ in prompts]
                seeds = [P.item_seed(cfg, it["qid"], "SAMPLE", mode) for it in items]
                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()
                t0 = time.time()
                comps = P.vllm_generate(lm, ids, seeds, tspec["max_new_tokens"], args.n_samples, mode,
                                        False, cfg)
                wall = time.time() - t0
                rows = []
                for row in comps:
                    for c in row:
                        text = P.decode_generation(lm.tokenizer, c["gen_ids"])
                        sp = P.split_thinking(text, lm.spec, mode)
                        trace = sp["thinking_trace"]
                        rows.append({
                            "n_gen": len(c["gen_ids"]), "thinking_tokens": c["thinking_tokens"] if mode == "on" else None,
                            "forced_close": c["forced_close"], "answer_truncated": c["answer_truncated"],
                            "close_found": bool(sp.get("close_found")),
                            "loop": bool(P.is_repetition_loop(trace, cfg.LOOP_TAIL_CHARS, cfg.LOOP_MIN_SUBSTR,
                                                              cfg.LOOP_MIN_REPEATS)) if mode == "on" else None})
                cell = summarize_cell(rows, wall, mode == "on")
                cell.update(model=args.model, mode=mode, budget=budget, tier=tier, family=tspec["family"],
                            n_items=len(items), n_samples=args.n_samples,
                            torch_peak_alloc_mib=(torch.cuda.max_memory_allocated() / 2**20
                                                  if torch.cuda.is_available() else None),
                            vram_used_mib_now=sampler.snap())
                result["cells"].append(cell)
                print(f"[bench] {args.model} {mode} budget={budget} {tier}: {cell['tok_per_s']:.0f} tok/s, "
                      f"{wall:.0f}s", flush=True)
                (out / f"worker_{args.model}.json").write_text(
                    json.dumps(_nan_to_none(result), indent=1), encoding="utf-8")
    except Exception as e:                           # noqa: BLE001
        import traceback
        result["error"] = f"{type(e).__name__}: {e}"
        traceback.print_exc()
    finally:
        result["vram_peak_mib_nvidia_smi"] = sampler.stop() if sampler.is_alive() else sampler.peak
        (out / f"worker_{args.model}.json").write_text(json.dumps(_nan_to_none(result), indent=1), encoding="utf-8")
    return 1 if result["error"] else 0


# --------------------------------------------------------------------------- parent
def _fmt(x, nd=2, pct=False):
    if x is None:
        return "-"
    return f"{100 * x:.1f}%" if pct else f"{x:.{nd}f}"


def render_markdown(cells: list[dict], proj: list[dict], assumptions: list[str], failed: list[str],
                    peaks: dict) -> str:
    L = ["# Phase 5A throughput benchmark", "",
         "| model | mode | budget | tier | tok/s | mean tok | think mean/med/p95 | forced | trunc | loop | close found (incl. forced) |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in cells:
        think = (f"{_fmt(c.get('thinking_tokens_mean'), 0)}/{_fmt(c.get('thinking_tokens_median'), 0)}/"
                 f"{_fmt(c.get('thinking_tokens_p95'), 0)}") if c["mode"] == "on" else "-"
        L.append(f"| {c['model']} | {c['mode']} | {c['budget'] or '-'} | {c['tier']} | {_fmt(c['tok_per_s'], 0)} | "
                 f"{_fmt(c['mean_tokens'], 0)} | {think} | {_fmt(c.get('forced_close_rate'), pct=True)} | "
                 f"{_fmt(c.get('answer_truncated_rate'), pct=True)} | {_fmt(c.get('loop_rate'), pct=True)} | "
                 f"{_fmt(c.get('close_found_rate'), pct=True)} ({_fmt(c.get('close_found_incl_forced_rate'), pct=True)}) |")
    L += ["", "## Peak VRAM (nvidia-smi, MiB, whole device)", ""]
    L += [f"- {m}: {v}" for m, v in peaks.items()] or ["- (none)"]
    L += ["", "## Projected GPU-hours, full run (benchmarked models only)", "",
          "| model | MAX_THINKING_TOKENS | hours on | hours off | hours off_nocot (C tiers) | total (tokens method) | total (wall method) | assumed families |",
          "|---|---|---|---|---|---|---|---|"]
    for r in proj:
        L.append(f"| {r['model']} | {r['budget'] or '-'} | {_fmt(r['hours_on'], 1)} | {_fmt(r['hours_off'], 1)} | "
                 f"{_fmt(r.get('hours_off_nocot'), 1)}{' (proxy: off)' if r.get('off_nocot_proxy') else ''} | "
                 f"{_fmt(r['hours_total'], 1)} | {_fmt(r['hours_total_wall_method'], 1)} | "
                 f"{','.join(r['assumed_families']) or '-'} |")
    for b in sorted({r["budget"] for r in proj if r["budget"]}):
        tot = sum(r["hours_total"] for r in proj if r["budget"] == b)
        L.append(f"| **sum of benchmarked models** | {b} | | | | **{tot:.1f}** | | |")
    L += ["", "## Assumptions", ""] + [f"- {a}" for a in assumptions]
    if failed:
        L += ["", "## Failed workers", ""] + [f"- {f}" for f in failed]
    return "\n".join(L) + "\n"


def aggregate(results: list[dict], args) -> tuple[dict, str]:
    cells = [c for r in results for c in r["cells"]]
    params = next((r["stage_params"] for r in results if r.get("stage_params")), None)
    failed = [f"{r['model']}: {r['error']}" for r in results if r.get("error")]
    proj = []
    if params and cells:
        params = dict(params, committed_frac=args.committed_frac, c_pass_frac=args.c_pass_frac)
        proj = project_all(cells, params, [r["model"] for r in results])
    comps = completions_per_tier(params) if params else {}
    assumptions = [
        "Completions per (model, mode, tier) are derived from the pipeline Config at run time: "
        + ", ".join(f"{k}={v:g}" for k, v in comps.items()) + ".",
        f"Stage multiplicities: pilot N_PILOT x1; verbal = (agreement subset + committed_frac x rest of cell) x "
        f"formats {params['verbal_formats'] if params else '?'}; forced = c_pass_frac x verbal items; "
        f"sample = committed_frac x N_PER_CELL x N_SAMPLES.",
        f"committed_frac={args.committed_frac} (1.0 = every cell passes the 25-80% band: upper bound); "
        f"c_pass_frac={args.c_pass_frac} is a GUESS (Format C PASS share) - re-set from the pilot.",
        "Tiers = all tiers in TIER_SPECS (6 expected), each charged the measured mean tokens/completion of its "
        "family (reasoning from the benchmarked C tiers; retrieval from R1 if benchmarked, else the reasoning mean "
        "capped at max_new (+ budget when thinking on): an upper bound for retrieval).",
        "Every stage is charged at the SAMPLE-stage throughput (n=N_SAMPLES x n_items concurrent requests). "
        "Small-batch stages (pilot) run slower per token, so the tokens method is mildly optimistic there; "
        "the wall method uses measured sec/completion and includes forcing overhead.",
        "tok/s counts FINAL generated ids; tokens that Call 1 generated beyond the budget cut are discarded and "
        "not counted (under-states raw decode speed on forced rows).",
        "Thinking-on and thinking-off are both run for every benchmarked model (PT checkpoints: off only, not benchmarked). "
        "The third arm off_nocot (thinking off, REASONING line suppressed; PLAN_v4 §3.4) runs on the CoT tiers only: "
        "its hours are charged on those tiers (n tiers with cot=True), at the measured off_nocot throughput, or at the "
        "thinking-off numbers (an upper bound, flagged 'proxy: off') when it was not benchmarked.",
        "Not included: the 7 other checkpoints (0.8B-12B, PT), HF extraction, grading/NLI, probes, model load time "
        "(add roughly 10-20% overhead).",
        "Peak VRAM is the device-level nvidia-smi peak (vLLM runs its engine in a separate process, so torch's "
        "allocator stats in the worker are ~0); it is dominated by VLLM_GPU_MEM_UTIL, not by need.",
    ]
    peaks = {r["model"]: r.get("vram_peak_mib_nvidia_smi") for r in results}
    doc = {"args": {k: v for k, v in vars(args).items()}, "stage_params": params, "completions": comps,
           "cells": cells, "projection": proj, "assumptions": assumptions, "failed": failed,
           "vram_peak_mib_nvidia_smi": peaks,
           "vram_after_load_mib": {r["model"]: r.get("vram_after_load_mib") for r in results}}
    return _nan_to_none(doc), render_markdown(cells, proj, assumptions, failed, peaks)


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.worker:
        return worker_main(args)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    results = []
    for m in args.models:
        print(f"\n=== bench worker: {m}", flush=True)
        rc = subprocess.run(build_worker_cmd(args, m), cwd=REPO, env={**os.environ, "PYTHONUTF8": "1"}).returncode
        f = out / f"worker_{m}.json"
        if f.exists():
            results.append(json.loads(f.read_text(encoding="utf-8")))
        else:
            results.append({"model": m, "cells": [], "error": f"worker exited {rc} without output"})
        if rc != 0 and not results[-1].get("error"):
            results[-1]["error"] = f"worker exited {rc}"
    doc, md = aggregate(results, args)
    (out / "bench.json").write_text(json.dumps(doc, indent=1), encoding="utf-8")
    (out / "bench.md").write_text(md, encoding="utf-8")
    print(md)
    print(f"wrote {out / 'bench.json'} and {out / 'bench.md'}")
    return 1 if doc["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
