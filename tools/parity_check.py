#!/usr/bin/env python3
"""Phase 5A check 2 - vLLM vs HF log-probability parity (PLAN_v4 section 4 pass rule).

Run on the GPU box, from the repo root:

    PYTHONUTF8=1 python tools/parity_check.py --out confidence_out/pilot5a/parity

Per model, TWO fresh child processes (vLLM and HF transformers never share a process):
  worker `vllm`: generate with vLLM, thinking on, `want_lp=True` (raw_logprobs = the model's own
                 distribution, un-warped by temperature / top-p). NORMAL rows: budget --normal-budget.
                 FORCED rows: the same prompts with MAX_THINKING_TOKENS=--forced-budget (tiny), so the
                 pipeline cuts the trace and inserts newline + close token + newline. Thinking-off rows
                 are kept as extra normal rows. Saves prompt ids, final gen ids, per-token vLLM logprobs.
  worker `hf`  : loads the HF model, teacher-forces the IDENTICAL prompt+gen ids and writes per-token
                 logprobs over the whole generation, the visible span (`visible_answer_span`) and the
                 pipeline's own `sequence_logprobs` mean for the same rows.
The parent compares them over the VISIBLE answer span only, separately for normal and forced rows:
  per-token MAE (nats) <= 0.05  AND  sequence-mean Spearman rho >= 0.99.

The pipeline is imported lazily inside the workers (`load_pipeline`: Config overrides through
CONFIDENCE_CFG_JSON, then `import confidence_pipeline`), as `run_isolated` does for its children.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MAE_MAX = 0.05
RHO_MIN = 0.99
DEFAULT_MODELS = ["qwen3.5-0.8b", "gemma4-12b-it"]

# Used only when no frozen question bank is available: plain reasoning questions rendered with the C3 tier.
BUILTIN_QUESTIONS = [
    "What is 17 * 24?", "Solve for x: 3x + 7 = 31.", "What is the sum of the first 20 positive integers?",
    "How many positive divisors does 72 have?", "What is the remainder when 2^20 is divided by 7?",
    "If f(x) = x^2 - 4x + 5, what is f(3)?", "What is the least common multiple of 12 and 18?",
    "A rectangle has perimeter 30 and length 9. What is its area?", "What is 15% of 240?",
    "Compute 7! / (5! * 2!).", "What is the greatest common divisor of 84 and 126?",
    "How many diagonals does a convex hexagon have?", "Simplify (x^2 - 9)/(x - 3) for x != 3.",
    "What is the 10th term of the arithmetic sequence 4, 7, 10, ...?", "What is log base 2 of 1024?",
    "How many ways can 4 distinct books be arranged on a shelf?", "What is the area of a circle with radius 5, in terms of pi?",
    "Solve x^2 - 5x + 6 = 0 and give the larger root.", "What is 0.125 as a fraction in lowest terms?",
    "What is the sum of the interior angles of a pentagon, in degrees?", "What is the square root of 196?",
    "What is 2^10 - 3^5?", "How many primes are there below 30?", "What is 1/3 + 1/6 as a fraction?",
]


# --------------------------------------------------------------------------- pure metrics
def _nan_to_none(o):
    if isinstance(o, float) and not math.isfinite(o):
        return None
    if isinstance(o, dict):
        return {k: _nan_to_none(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_nan_to_none(v) for v in o]
    return o


def _rank(x):
    """Average ranks (ties share the mean rank), no scipy needed."""
    order = sorted(range(len(x)), key=lambda i: x[i])
    ranks = [0.0] * len(x)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and x[order[j + 1]] == x[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return ranks


def spearman(a, b) -> float:
    """Spearman rho; NaN with < 3 points or a constant input."""
    if len(a) != len(b) or len(a) < 3:
        return float("nan")
    ra, rb = _rank(list(a)), _rank(list(b))
    ma, mb = sum(ra) / len(ra), sum(rb) / len(rb)
    cov = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    va = sum((x - ma) ** 2 for x in ra)
    vb = sum((y - mb) ** 2 for y in rb)
    return cov / math.sqrt(va * vb) if va > 0 and vb > 0 else float("nan")


def parity_metrics(rows: list[dict], mae_max: float = MAE_MAX, rho_min: float = RHO_MIN) -> dict:
    """`rows`: {"vllm": [per-token lp or None], "hf": [per-token lp]} already restricted to the visible
    span (equal length). Tokens whose vLLM lp is None (pipeline-inserted, never sampled) or non-finite
    are skipped. MAE is pooled over tokens; rho is over per-row means; pass uses `<=` / `>=` (boundary passes)."""
    diffs, vm, hm = [], [], []
    n_rows = 0
    for r in rows:
        v, h = r["vllm"], r["hf"]
        if len(v) != len(h):
            raise ValueError(f"span length mismatch: vllm {len(v)} vs hf {len(h)}")
        pairs = [(float(a), float(b)) for a, b in zip(v, h)
                 if a is not None and b is not None and math.isfinite(a) and math.isfinite(b)]
        if not pairs:
            continue
        n_rows += 1
        diffs += [abs(a - b) for a, b in pairs]
        vm.append(sum(a for a, _ in pairs) / len(pairs))
        hm.append(sum(b for _, b in pairs) / len(pairs))
    if not diffs:
        return {"n_rows": 0, "n_tokens": 0, "mae": None, "max_abs": None, "p95_abs": None,
                "spearman": None, "seq_mean_mae": None, "pass": False, "mae_pass": False, "rho_pass": False}
    ds = sorted(diffs)
    mae = sum(diffs) / len(diffs)
    rho = spearman(vm, hm)
    mae_ok = bool(mae <= mae_max)
    rho_ok = bool(math.isfinite(rho) and rho >= rho_min)
    return {"n_rows": n_rows, "n_tokens": len(diffs), "mae": mae, "max_abs": ds[-1],
            "p95_abs": ds[min(len(ds) - 1, int(math.ceil(0.95 * len(ds))) - 1)],
            "spearman": rho if math.isfinite(rho) else None,
            "seq_mean_mae": sum(abs(a - b) for a, b in zip(vm, hm)) / len(vm),
            "mae_pass": mae_ok, "rho_pass": rho_ok, "pass": bool(mae_ok and rho_ok),
            "thresholds": {"mae_max": mae_max, "spearman_min": rho_min}}


def evaluate_rows(gen_rows: list[dict], hf_rows: list[dict], mae_max=MAE_MAX, rho_min=RHO_MIN) -> dict:
    """Join worker outputs by row id and score the groups: normal (= on-unforced + off), normal_on,
    normal_off, forced. `gen_rows[i]`: id, group, vllm_lps (aligned with gen_ids);
    `hf_rows[i]`: id, hf_lps (aligned with gen_ids), span [s, e), pipeline_seq_mean."""
    hf = {r["id"]: r for r in hf_rows}
    groups: dict[str, list[dict]] = {"normal": [], "normal_on": [], "normal_off": [], "forced": []}
    seq_pipeline = {"normal": ([], []), "forced": ([], [])}
    for g in gen_rows:
        h = hf.get(g["id"])
        if h is None:
            continue
        s, e = h["span"]
        if e <= s:
            continue
        item = {"vllm": g["vllm_lps"][s:e], "hf": h["hf_lps"][s:e]}
        grp = g["group"]                              # normal_on | normal_off | forced
        groups[grp].append(item)
        if grp != "forced":
            groups["normal"].append(item)
        k = "forced" if grp == "forced" else "normal"
        vals = [x for x in g["vllm_lps"][s:e] if x is not None]
        if vals and h.get("pipeline_seq_mean") is not None:
            seq_pipeline[k][0].append(sum(vals) / len(vals))
            seq_pipeline[k][1].append(h["pipeline_seq_mean"])
    out = {k: parity_metrics(v, mae_max, rho_min) for k, v in groups.items()}
    for k, (a, b) in seq_pipeline.items():           # same rho, but against the pipeline's own sequence_logprobs
        rho = spearman(a, b)
        out[k]["spearman_vs_pipeline_sequence_logprobs"] = rho if math.isfinite(rho) else None
    out["pass"] = bool(out["normal"]["pass"] and out["forced"]["pass"])
    return out


def build_worker_cmd(args, which: str, model: str, python: str | None = None) -> list[str]:
    cmd = [python or sys.executable, str(Path(__file__).resolve()), "--worker", which, "--model", model,
           "--out", str(args.out), "--run-name", args.run_name, "--n-prompts", str(args.n_prompts),
           "--normal-budget", str(args.normal_budget), "--forced-budget", str(args.forced_budget),
           "--tier", args.tier]
    if args.bank:
        cmd += ["--bank", str(args.bank)]
    return cmd


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS))
    ap.add_argument("--out", default="confidence_out/pilot5a/parity")
    ap.add_argument("--run-name", default="pilot5a")
    ap.add_argument("--bank", default=None, help="question_bank.json (default: the run's; else built-in questions)")
    ap.add_argument("--tier", default="C3")
    ap.add_argument("--n-prompts", type=int, default=20, help="prompts per group (normal rows = 20 is the pass rule)")
    ap.add_argument("--normal-budget", type=int, default=4096)
    ap.add_argument("--forced-budget", type=int, default=64)
    ap.add_argument("--mae-max", type=float, default=MAE_MAX)
    ap.add_argument("--rho-min", type=float, default=RHO_MIN)
    ap.add_argument("--worker", choices=["vllm", "hf"], default=None, help=argparse.SUPPRESS)
    ap.add_argument("--model", default=None, help=argparse.SUPPRESS)
    return ap


# --------------------------------------------------------------------------- pipeline access
def load_pipeline(overrides: dict):
    os.environ["CONFIDENCE_CFG_JSON"] = json.dumps(overrides)
    os.environ["PYTHONUTF8"] = "1"
    os.chdir(REPO)
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    import confidence_pipeline as P                  # noqa: PLC0415  (heavy; workers only)
    return P


def _questions(args) -> list[dict]:
    root = os.environ.get("BENCH_OUTPUT_ROOT", "")
    bank = Path(args.bank) if args.bank else Path(root or "confidence_out") / args.run_name / "data" / "question_bank.json"
    bank = bank if bank.is_absolute() else REPO / bank
    if bank.exists():
        rows = json.loads(bank.read_text(encoding="utf-8")).get(args.tier, [])
        if len(rows) >= args.n_prompts:
            return [{"qid": r["qid"], "question": r["question"]} for r in rows[: args.n_prompts]]
    qs = (BUILTIN_QUESTIONS * 3)[: args.n_prompts]
    return [{"qid": f"builtin{i}", "question": q} for i, q in enumerate(qs)]


def teacher_forced_token_logprobs(model, prompt_ids: list[int], gen_ids: list[int], device=None,
                                  tok_chunk: int = 64) -> list[float]:
    """Per-token log p(gen_t | prompt, gen_<t) under the RAW model distribution (log-softmax in float32),
    one unpadded row. Same forward as `sequence_logprobs` (no padding, so no mask / position surgery)."""
    import torch
    seq = torch.tensor([list(prompt_ids) + list(gen_ids)], dtype=torch.long, device=device)
    plen, T = len(prompt_ids), len(gen_ids)
    if T == 0:
        return []
    with torch.no_grad():
        try:
            logits = model(input_ids=seq, use_cache=False, logits_to_keep=T + 1).logits
            pred = logits[:, :-1, :] if logits.shape[1] == T + 1 else logits[:, plen - 1: plen + T - 1, :]
        except TypeError:
            logits = model(input_ids=seq, use_cache=False).logits
            pred = logits[:, plen - 1: plen + T - 1, :]
        tgt = seq[:, plen:]
        got = torch.empty((1, T), dtype=torch.float32, device=tgt.device)
        for t0 in range(0, T, tok_chunk):
            sub = pred[:, t0: t0 + tok_chunk, :].to(torch.float32)
            ids = tgt[:, t0: t0 + tok_chunk]
            got[:, t0: t0 + ids.shape[1]] = (sub.gather(-1, ids.unsqueeze(-1)).squeeze(-1)
                                             - torch.logsumexp(sub, dim=-1))
    return [float(x) for x in got[0].tolist()]


# --------------------------------------------------------------------------- workers (GPU)
def worker_vllm(args) -> int:
    from dataclasses import replace
    out = Path(args.out) / args.model
    out.mkdir(parents=True, exist_ok=True)
    P = load_pipeline({"RUN_NAME": args.run_name})
    cfg0 = P.CFG
    qs = _questions(args)
    lm = P.load_model(args.model, cfg0, backend="vllm")
    tspec = P.TIER_SPECS[args.tier]
    rows, rid = [], 0
    plan = []
    if lm.spec["supports_thinking"]:
        plan += [("on", args.normal_budget, "normal_on"), ("on", args.forced_budget, "forced")]
    plan.append(("off", None, "normal_off"))
    for mode, budget, group in plan:
        cfg = replace(cfg0, MAX_THINKING_TOKENS=int(budget)) if budget else cfg0
        ids = [P.prompt_token_ids(lm.tokenizer, P.build_prompt("SAMPLE", q["question"], tspec, lm.spec,
                                                               lm.tokenizer, cfg, mode)) for q in qs]
        seeds = [P.item_seed(cfg, q["qid"], "SAMPLE", mode) for q in qs]
        comps = P.vllm_generate(lm, ids, seeds, tspec["max_new_tokens"], 1, mode, True, cfg)
        for q, pid, row in zip(qs, ids, comps):
            c = row[0]
            if group == "forced" and not c["forced_close"]:
                continue                              # budget 64 but the model closed itself: not a forced row
            if group == "normal_on" and c["forced_close"]:
                continue                              # not a normal row
            rows.append({"id": rid, "qid": q["qid"], "group": group, "mode": mode, "budget": budget,
                         "prompt_ids": pid, "gen_ids": c["gen_ids"], "vllm_lps": c["lps"],
                         "forced_close": c["forced_close"], "finish_reason": c["finish_reason"]})
            rid += 1
    (out / "vllm_rows.json").write_text(json.dumps(rows), encoding="utf-8")
    print(f"[parity] vllm worker {args.model}: " + ", ".join(
        f"{g}={sum(r['group'] == g for r in rows)}" for g in ("normal_on", "normal_off", "forced")), flush=True)
    return 0


def worker_hf(args) -> int:
    import torch
    out = Path(args.out) / args.model
    rows = json.loads((out / "vllm_rows.json").read_text(encoding="utf-8"))
    P = load_pipeline({"RUN_NAME": args.run_name})
    lm = P.load_model(args.model, P.CFG, backend="hf")
    eot = set(lm.spec["eot_ids"])
    res = []
    for r in rows:
        mode = r["mode"]
        lps = teacher_forced_token_logprobs(lm.model, r["prompt_ids"], r["gen_ids"], lm.hidden_device)
        s, e = P.visible_answer_span(r["gen_ids"], lm.spec, mode, eot)
        seq = torch.tensor([r["prompt_ids"] + r["gen_ids"]], device=lm.hidden_device)
        pm = P.sequence_logprobs(lm, seq, len(r["prompt_ids"]), eot, None, thinking_mode=mode)[0]
        res.append({"id": r["id"], "hf_lps": lps, "span": [s, e],
                    "pipeline_seq_mean": None if (pm is None or not math.isfinite(pm)) else float(pm)})
    (out / "hf_rows.json").write_text(json.dumps(res), encoding="utf-8")
    print(f"[parity] hf worker {args.model}: {len(res)} rows", flush=True)
    return 0


# --------------------------------------------------------------------------- parent
def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.worker:
        return {"vllm": worker_vllm, "hf": worker_hf}[args.worker](args)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "PYTHONUTF8": "1"}
    report: dict = {"thresholds": {"mae_max": args.mae_max, "spearman_min": args.rho_min},
                    "models": {}, "errors": {}}
    for m in args.models:
        for which in ("vllm", "hf"):                  # two fresh processes per model
            print(f"\n=== parity {which} worker: {m}", flush=True)
            rc = subprocess.run(build_worker_cmd(args, which, m), cwd=REPO, env=env).returncode
            if rc != 0:
                report["errors"][m] = f"{which} worker exited {rc}"
                break
        else:
            d = out / m
            gen = json.loads((d / "vllm_rows.json").read_text(encoding="utf-8"))
            hf = json.loads((d / "hf_rows.json").read_text(encoding="utf-8"))
            for g in gen:                             # keep parity.json small
                g.pop("prompt_ids", None)
            report["models"][m] = evaluate_rows(gen, hf, args.mae_max, args.rho_min)
    report["pass"] = bool(report["models"]) and not report["errors"] and all(v["pass"] for v in report["models"].values())
    (out / "parity.json").write_text(json.dumps(_nan_to_none(report), indent=1), encoding="utf-8")
    for m, v in report["models"].items():
        for g in ("normal", "forced"):
            x = v[g]
            print(f"{m:16s} {g:7s} rows={x['n_rows']:3d} tokens={x['n_tokens']:6d} MAE={x['mae']} "
                  f"rho={x['spearman']} -> {'PASS' if x['pass'] else 'FAIL'}")
    for m, e in report["errors"].items():
        print(f"{m}: ERROR {e}")
    print(f"PARITY {'PASS' if report['pass'] else 'FAIL'}  ({out / 'parity.json'})")
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
