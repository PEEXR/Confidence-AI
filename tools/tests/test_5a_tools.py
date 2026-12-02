"""Reasoning extension Phase 5A - GPU tooling, CPU-side logic only (no vllm, no GPU, no pipeline import):
tools/bench_throughput.py (projection arithmetic, cell summary, nvidia-smi parsing, CLI, worker command)
and tools/parity_check.py (parity metrics + pass/fail boundaries, teacher-forced logprobs on a fake model)."""
import importlib.util, math, sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[2]
fails = []


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + ("" if ok else f"  {detail}"))
    if not ok:
        fails.append(name)


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


B, PC = load("bench_throughput"), load("parity_check")
check("tool modules import without vllm / pipeline", "vllm" not in sys.modules and "confidence_pipeline" not in sys.modules)

# ---------------------------------------------------------------- bench: summaries
rows = [dict(n_gen=100, thinking_tokens=80, forced_close=False, answer_truncated=False, close_found=True, loop=False),
        dict(n_gen=300, thinking_tokens=200, forced_close=True, answer_truncated=True, close_found=False, loop=True),
        dict(n_gen=200, thinking_tokens=100, forced_close=False, answer_truncated=False, close_found=True, loop=False),
        dict(n_gen=400, thinking_tokens=300, forced_close=False, answer_truncated=False, close_found=False, loop=False)]
c = B.summarize_cell(rows, 10.0, True)
check("tok/s = total ids / wall", abs(c["tok_per_s"] - 100.0) < 1e-9 and c["gen_tokens"] == 1000)
check("rates", c["forced_close_rate"] == .25 and c["answer_truncated_rate"] == .25 and c["loop_rate"] == .25
      and c["close_found_rate"] == .5 and c["close_found_incl_forced_rate"] == .75)
check("thinking token stats", c["thinking_tokens_mean"] == 170 and c["thinking_tokens_median"] == 150
      and abs(c["thinking_tokens_p95"] - 285.0) < 1e-9, str(c))
check("off-mode cell has no thinking keys", "forced_close_rate" not in B.summarize_cell(rows, 10.0, False))
check("nvidia-smi parse", B.parse_nvidia_smi("81234\n 512 \nN/A\n") == [81234, 512])

# ---------------------------------------------------------------- bench: projection arithmetic
P = dict(n_pilot=50, n_agreement=100, n_per_cell=500, n_samples=10, verbal_formats=["A", "B", "C"],
         committed_frac=1.0, c_pass_frac=0.5,
         tiers={"R1": {"family": "retrieval", "max_new": 32}, "C3": {"family": "reasoning", "max_new": 448}})
d = B.completions_per_tier(P)
check("completions: pilot 50, verbal 1500, forced 250, sample 5000", d["pilot"] == 50 and d["verbal"] == 1500
      and d["forced"] == 250 and d["sample"] == 5000 and d["total"] == 6800, str(d))
d2 = B.completions_per_tier(dict(P, committed_frac=0.5))
check("committed_frac scales non-agreement items", d2["verbal"] == (100 + 0.5 * 400) * 3 and d2["sample"] == 2500, str(d2))


def cell(mode, budget, tier, fam, n, wall, toks):
    return dict(model="m", mode=mode, budget=budget, tier=tier, family=fam, n_completions=n, wall_s=wall,
                gen_tokens=toks, tok_per_s=toks / wall, mean_tokens=toks / n, sec_per_completion=wall / n)


cells = [cell("on", 4096, "C3", "reasoning", 200, 100.0, 200 * 3000)]            # 6000 tok/s, 3000 tok/compl
h = B.project_hours(cells, P, "m", "on", 4096)
want_c3 = 6800 * 3000 / 6000 / 3600
want_r1 = 6800 * min(3000, 32 + 4096) / 6000 / 3600            # retrieval assumed from reasoning, cap 4128
check("tokens-method hours (C3 measured + R1 assumed, capped)", abs(h["hours_tokens"] - (want_c3 + want_r1)) < 1e-9
      and h["assumed_families"] == ["retrieval"], str(h))
check("wall-method equals tokens-method when pooled == family", abs(h["hours_wall"] - h["hours_tokens"]) < 1e-9)
cells_off = [cell("off", None, "C3", "reasoning", 200, 10.0, 200 * 400)]
h_off = B.project_hours(cells_off, P, "m", "off", None)
want = 6800 * 400 / 8000 / 3600 + 6800 * min(400, 32) / 8000 / 3600           # R1 capped at max_new=32 when off
check("off-mode retrieval cap = max_new", abs(h_off["hours_tokens"] - want) < 1e-9, str(h_off))
check("unmeasured (model, mode, budget) -> None", B.project_hours(cells, P, "m", "on", 2048) is None)
both = B.project_all(cells + cells_off, P, ["m"])
# third arm (PLAN_v4 3.4): off_nocot is charged on CoT tiers only; unmeasured -> proxied by the thinking-off cells
h_nc = B.project_hours(cells_off, P, "m", "off_nocot", None)
want_nc = 6800 * 400 / 8000 / 3600                      # C3 only; R1 (non-CoT) is skipped
check("off_nocot projection: CoT tiers only, proxied by off when unmeasured",
      abs(h_nc["hours_tokens"] - want_nc) < 1e-9 and list(h_nc["per_tier"]) == ["C3"] and h_nc["proxy_for"] == "off", str(h_nc))
check("project_all totals on + off + off_nocot", len(both) == 1 and both[0]["off_nocot_proxy"] is True
      and abs(both[0]["hours_off_nocot"] - h_nc["hours_tokens"]) < 1e-9
      and abs(both[0]["hours_total"] - (h["hours_tokens"] + h_off["hours_tokens"] + h_nc["hours_tokens"])) < 1e-9)
cells_nc = cells_off + [cell("off_nocot", None, "C3", "reasoning", 200, 10.0, 200 * 300)]      # measured: 300 tok/compl at 6000 tok/s... 
h_nc2 = B.project_hours(cells_nc, P, "m", "off_nocot", None)
check("measured off_nocot cells are used (no proxy)", h_nc2["proxy_for"] is None and abs(h_nc2["hours_tokens"] - 6800 * 300 / 6000 / 3600) < 1e-9, str(h_nc2))
check("explicit tier cot flag wins over family", list(B.project_hours(cells_nc, dict(P, tiers={
      "R1": {"family": "retrieval", "max_new": 32, "cot": False}, "C3": {"family": "reasoning", "max_new": 448, "cot": True},
      "X": {"family": "reasoning", "max_new": 9, "cot": False}}), "m", "off_nocot", None)["per_tier"]) == ["C3"])
cells2 = cells + [cell("on", 4096, "R1", "retrieval", 200, 20.0, 200 * 1000)]
h2 = B.project_hours(cells2, P, "m", "on", 4096)
check("both families measured -> nothing assumed", h2["assumed_families"] == [])

# ---------------------------------------------------------------- bench: CLI + worker command
a = B.build_parser().parse_args([])
check("bench defaults", a.models == ["qwen3.5-27b", "qwen3.8-27b", "gemma4-31b-it"] and a.budgets == [2048, 4096]
      and a.tiers == ["C3", "C4"] and a.n_items == 20 and a.n_samples == 10)
a = B.build_parser().parse_args(["--models", "x", "--budgets", "128", "--tiers", "C3", "R1", "--n-items", "3",
                                 "--n-samples", "2", "--out", "o", "--no-off", "--bank", "b.json"])
cmd = B.build_worker_cmd(a, "x", python="py")
check("worker cmd", cmd[0] == "py" and "--worker" in cmd and cmd[cmd.index("--model") + 1] == "x"
      and cmd[cmd.index("--budgets") + 1:cmd.index("--budgets") + 2] == ["128"] and "--no-off" in cmd
      and cmd[cmd.index("--tiers") + 1:cmd.index("--tiers") + 3] == ["C3", "R1"] and cmd[cmd.index("--bank") + 1] == "b.json", str(cmd))
rt = B.build_parser().parse_args(cmd[2:])
check("worker cmd round-trips through the parser", rt.worker and rt.model == "x" and rt.budgets == [128] and rt.tiers == ["C3", "R1"])
doc, md = B.aggregate([dict(model="m", cells=cells + cells_off, stage_params=P, error=None, vram_peak_mib_nvidia_smi=[90000])], a)
check("aggregate writes projection + markdown", doc["projection"] and "Projected GPU-hours" in md and "Assumptions" in md)

# ---------------------------------------------------------------- bench: fallback bank must not shrink the projection
# Molab 5A: the gemma4-31b-it bench ran without --bank, built a throwaway bank with N_PER_CELL=50, and
# projected 685 completions per cell instead of 6850 (hours 10x too small).
import dataclasses as _dc, types as _types
@_dc.dataclass(frozen=True)
class _Cfg:
    N_PER_CELL: int = 500
    N_PILOT: int = 100
    N_AGREEMENT: int = 100
    ONLY_TIERS: tuple = ()
    N_SAMPLES: int = 10
_FP = _types.SimpleNamespace(Config=_Cfg)
_small = _Cfg(N_PER_CELL=50, N_PILOT=10, N_AGREEMENT=10, ONLY_TIERS=("C3",), N_SAMPLES=7)
_pc = B.projection_cfg(_FP, _small, True)
check("fallback: projection uses production stage sizes",
      (_pc.N_PER_CELL, _pc.N_PILOT, _pc.N_AGREEMENT, _pc.ONLY_TIERS) == (500, 100, 100, ()) and _pc.N_SAMPLES == 7, str(_pc))
check("no fallback: cfg passes through unchanged", B.projection_cfg(_FP, _small, False) is _small)

# ---------------------------------------------------------------- parity: metrics
check("spearman monotone = 1, reversed = -1, tie-safe",
      abs(PC.spearman([1, 2, 3, 4], [10, 20, 30, 40]) - 1) < 1e-12 and abs(PC.spearman([1, 2, 3], [3, 2, 1]) + 1) < 1e-12
      and math.isfinite(PC.spearman([1, 1, 2, 3], [1, 2, 2, 3])) and math.isnan(PC.spearman([1, 2], [1, 2])))


def mk(n_rows, tok_noise, spread=0.3):
    out = []
    for i in range(n_rows):
        base = -spread * i
        v = [base - 0.1 * t for t in range(5)]
        out.append({"vllm": v, "hf": [x + tok_noise * (1 if t % 2 else -1) for t, x in enumerate(v)]})
    return out


m = PC.parity_metrics(mk(20, 0.02))
check("clean synthetic parity passes", m["pass"] and abs(m["mae"] - 0.02) < 1e-9 and m["n_rows"] == 20 and m["n_tokens"] == 100, str(m))
check("MAE just above 0.05 fails; just below passes",
      PC.parity_metrics(mk(20, 0.0499))["mae_pass"] and not PC.parity_metrics(mk(20, 0.0501))["mae_pass"])
check("MAE exactly equal to threshold passes (<=)", PC.parity_metrics(mk(20, 0.25), mae_max=PC.parity_metrics(mk(20, 0.25))["mae"])["mae_pass"])
swap = mk(20, 0.0)
swap[3]["hf"], swap[4]["hf"] = swap[4]["hf"], swap[3]["hf"]
ms = PC.parity_metrics(swap)
check("one adjacent rank swap of 20 rows: rho in (0.99, 1) passes", ms["rho_pass"] and 0.99 < ms["spearman"] < 1, str(ms["spearman"]))
many = mk(20, 0.0)
for i in range(0, 20, 2):
    many[i]["hf"], many[i + 1]["hf"] = many[i + 1]["hf"], many[i]["hf"]
mm = PC.parity_metrics(many)
check("ten adjacent swaps: rho < 0.99 fails", not mm["rho_pass"] and not mm["pass"] and mm["spearman"] < 0.99, str(mm["spearman"]))
check("rho boundary is >=", PC.parity_metrics(many, rho_min=mm["spearman"])["rho_pass"])
check("None / non-finite vLLM entries skipped",
      PC.parity_metrics([{"vllm": [None, -1.0, float("nan"), -2.0], "hf": [0, -1.0, 0, -2.0]}] * 3)["mae"] == 0.0)
check("empty input -> fail, no crash", PC.parity_metrics([])["pass"] is False)
try:
    PC.parity_metrics([{"vllm": [0.0], "hf": [0.0, 1.0]}])
    check("length mismatch raises", False)
except ValueError:
    check("length mismatch raises", True)

# groups: normal vs forced scored separately; span restricts the tokens
gen, hf = [], []
for i in range(6):
    grp = "normal_on" if i < 3 else "forced"
    lp = [-0.5 * i - 0.1 * t for t in range(8)]
    gen.append({"id": i, "group": grp, "vllm_lps": [None] * 3 + lp[3:]})
    off = 0.0 if grp == "normal_on" else 0.3
    hf.append({"id": i, "hf_lps": [9.9] * 3 + [x + off for x in lp[3:]], "span": [3, 8], "pipeline_seq_mean": sum(lp[3:]) / 5})
ev = PC.evaluate_rows(gen, hf)
check("evaluate_rows: normal passes, forced (offset 0.3) fails, overall fails",
      ev["normal"]["pass"] and not ev["forced"]["pass"] and not ev["pass"] and abs(ev["forced"]["mae"] - 0.3) < 1e-9
      and ev["normal"]["n_tokens"] == 15, str({k: ev[k].get("mae") for k in ("normal", "forced")}))
check("pipeline sequence_logprobs cross-check column", ev["normal"]["spearman_vs_pipeline_sequence_logprobs"] is not None)
a = PC.build_parser().parse_args([])
check("parity defaults", a.models == ["qwen3.5-0.8b", "gemma4-12b-it"] and a.n_prompts == 20 and a.forced_budget == 64
      and PC.MAE_MAX == 0.05 and PC.RHO_MIN == 0.99)
pc = PC.build_worker_cmd(a, "hf", "qwen3.5-0.8b", python="py")
rt = PC.build_parser().parse_args(pc[2:])
check("parity worker cmd round-trips", rt.worker == "hf" and rt.model == "qwen3.5-0.8b" and rt.forced_budget == 64 and pc[0] == "py")

# ---------------------------------------------------------------- parity: teacher-forced logprobs on a fake LM
V = 11


class Out:
    def __init__(self, logits): self.logits = logits


class FakeLM(torch.nn.Module):
    """logits at position t depend only on the input id at t (a fixed table), so the reference is trivial."""
    def __init__(self):
        super().__init__()
        self.table = torch.randn(V, V, generator=torch.Generator().manual_seed(1))
    def forward(self, input_ids, use_cache=False, logits_to_keep=None):
        lg = self.table[input_ids]
        return Out(lg[:, -logits_to_keep:, :] if logits_to_keep else lg)


class FakeLMNoKeep(FakeLM):
    def forward(self, input_ids, use_cache=False):
        return Out(self.table[input_ids])


prompt, gen_ids = [3, 1, 4], [1, 5, 9, 2, 6]
ref = []
seq = prompt + gen_ids
for t, tok in enumerate(gen_ids):
    ref.append(float(torch.log_softmax(FakeLM().table[seq[len(prompt) + t - 1]].float(), -1)[tok]))
for cls in (FakeLM, FakeLMNoKeep):
    got = PC.teacher_forced_token_logprobs(cls(), prompt, gen_ids, tok_chunk=2)
    check(f"teacher_forced_token_logprobs matches reference ({cls.__name__}, chunked)",
          len(got) == 5 and max(abs(x - y) for x, y in zip(got, ref)) < 1e-6)
check("empty generation -> []", PC.teacher_forced_token_logprobs(FakeLM(), prompt, []) == [])

print("FAILURES:" if fails else "ALL 5A TOOL TESTS PASSED")
for f in fails:
    print("  -", f)
sys.exit(1 if fails else 0)
