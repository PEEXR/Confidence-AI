"""PLAN_v4 §3.4 third arm `off_nocot` (thinking off, REASONING line suppressed), CoT tiers only.

CPU only. Covered:
  1. Prompts: with the real Qwen chat-template fixtures, the off_nocot prompt is the "on" prompt's user
     turn rendered with the "off" template kwargs: byte-identical to `on` through the assistant header
     (so Qwen pre_think matches on C-tiers), plus the empty thought block; no REASONING line; equal to
     "off" on non-CoT tiers; Gemma gets the off template (no <|think|>).
  2. Config / filters: THINKING_MODES default, mode-name validation, thinking_modes_for (PT: off only),
     mode_applies / tiers_for_mode (CoT tiers only), stage_* skip non-CoT tiers without creating files.
  3. Off semantics: vLLM path (fake vllm) has no thinking budget and no budget forcing; split_thinking,
     visible_answer_span, tap_positions treat it as off; raw_path / acts_path are disjoint from off / on.
  4. Gate 5 identity compares off_nocot vs on on C-tiers (off vs on on R-tiers) and says which.
  5. H5 decomposition on synthetic paired data (Delta_total = Delta_cot + Delta_native for accuracy on
     identical item sets; signs on a constructed effect), the primary H5 rows unchanged by the third
     arm, t16b table and fig9 render.
"""
import contextlib
import json
import sys
import tempfile
import types
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
import jinja2, jinja2.ext, jinja2.nodes
from jinja2.sandbox import ImmutableSandboxedEnvironment
import harness
from harness import NS

FIX = Path(__file__).resolve().parent / "fixtures" / "chat_templates"
fails: list[str] = []


def check(name, cond, detail=""):
    if cond:
        print(f"  ok  {name}")
    else:
        fails.append(name)
        print(f"  FAIL {name} {detail}")


TMP = Path(tempfile.mkdtemp(prefix="nocot_"))


class _TmpPaths(dict):
    def __getitem__(self, k):
        p = TMP / k
        p.mkdir(parents=True, exist_ok=True)
        return p


NS["PATHS"] = _TmpPaths()
NS.update(mpl=mpl, plt=plt, Line2D=Line2D, LinearSegmentedColormap=LinearSegmentedColormap)
import ast
_WANT = {"PALETTE", "SEQ_BLUE", "DIVERGING", "INK", "INK2", "INK3", "GRID", "SURFACE", "CMAP_SEQ", "CMAP_DIV",
         "TIER_COLOR", "SIGNAL_COLOR", "QUADRANT_COLOR"}
for node in harness.tree.body:
    if isinstance(node, ast.Assign):
        names = {n.id for t in node.targets for n in ast.walk(t) if isinstance(n, ast.Name)}
        if names & _WANT:
            exec(compile(ast.Module([node], []), "<x>", "exec"), NS)

# the harness skips the Config dataclass (needs dataclass/field); load CELL 2..7 as test_thinking does
from dataclasses import asdict, dataclass, field
NS.update(dataclass=dataclass, field=field, asdict=asdict, os=__import__("os"), sys=sys, Iterable=__import__("typing").Iterable)
_a, _b = harness.SRC.index("# CELL 2 "), harness.SRC.index("# CELL 8 ")
_lo, _hi = harness.SRC[:_a].count(chr(10)) + 1, harness.SRC[:_b].count(chr(10)) + 1
for node in harness.tree.body:
    if _lo <= node.lineno < _hi and isinstance(node, (ast.Assign, ast.AnnAssign, ast.FunctionDef, ast.ClassDef)):
        try:
            exec(compile(ast.Module([node], []), "<x>", "exec"), NS)
        except Exception as e:                                   # noqa: BLE001
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                raise AssertionError(f"could not load {getattr(node, 'name', '?')}: {e}")
MODEL_SPECS, TIER_SPECS, Config = NS["MODEL_SPECS"], NS["TIER_SPECS"], NS["Config"]
mode_applies = NS["mode_applies"]
COT = [t for t in TIER_SPECS if TIER_SPECS[t]["cot"]]
NONCOT = [t for t in TIER_SPECS if not TIER_SPECS[t]["cot"]]


# ---------------------------------------------------------------- offline chat templates
def _raise(msg):
    raise jinja2.exceptions.TemplateError(msg)


class _Generation(jinja2.ext.Extension):
    tags = {"generation"}

    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(["name:endgeneration"], drop_needle=True)
        return jinja2.nodes.CallBlock(self.call_method("_pass", []), [], [], body).set_lineno(lineno)

    def _pass(self, caller):
        return caller()


def renderer(fixture):
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[_Generation])
    env.filters["tojson"] = lambda x, **k: json.dumps(x, ensure_ascii=False)
    env.globals["raise_exception"] = _raise
    env.globals["strftime_now"] = lambda fmt: "2026-01-01"
    tpl = env.from_string((FIX / fixture).read_text(encoding="utf-8"))
    return lambda messages, add_generation_prompt=True, **kw: tpl.render(
        messages=messages, add_generation_prompt=add_generation_prompt, bos_token="<bos>", eos_token="<eos>", **kw)


class FakeTok:
    def __init__(self, fixture):
        self.r = renderer(fixture)

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, **kw):
        return self.r(msgs, add_generation_prompt, **kw)


HDR = "<|im_start|>assistant\n"
cfg0 = Config()
build_prompt = NS["build_prompt"]

# ---------------------------------------------------------------- 1. prompts
print("1. prompts")
for key, fx in (("qwen3.5-0.8b", "qwen3.5-0.8b.jinja"), ("qwen3.5-9b", "qwen3.5-9b.jinja"),
                ("qwen3.8-27b", "qwen3.8-27b.jinja")):
    sp, tk = MODEL_SPECS[key], FakeTok(fx)
    n_p, n_bad = 0, 0
    for tier in COT:
        for variant in ("A", "B", "C", "FORCED", "SAMPLE"):
            on = build_prompt(variant, "Q?", TIER_SPECS[tier], sp, tk, cfg0, "on")
            off = build_prompt(variant, "Q?", TIER_SPECS[tier], sp, tk, cfg0, "off")
            nc = build_prompt(variant, "Q?", TIER_SPECS[tier], sp, tk, cfg0, "off_nocot")
            n_p += 1
            if not (nc[: nc.rindex(HDR) + len(HDR)] == on[: on.rindex(HDR) + len(HDR)]
                    and nc == on + "\n</think>\n\n" and "REASONING:" not in nc
                    and nc.endswith("<think>\n\n</think>\n\n") and "REASONING:" in off and nc != off):
                n_bad += 1
                print("   mismatch", key, tier, variant, repr(nc[-120:]))
    check(f"{key}: off_nocot prefix through the assistant header is byte-identical to on (all C tiers, variants)", n_p == len(COT) * 5 and n_bad == 0, (n_p, n_bad))
    r1 = TIER_SPECS["R1"]
    check(f"{key}: off_nocot == off on a non-CoT tier",
          build_prompt("A", "Q?", r1, sp, tk, cfg0, "off_nocot") == build_prompt("A", "Q?", r1, sp, tk, cfg0, "off"))
g, tg = MODEL_SPECS["gemma4-31b-it"], FakeTok("gemma-4-31b-it.jinja")
pg = build_prompt("A", "Q?", TIER_SPECS["C3"], g, tg, cfg0, "off_nocot")
check("gemma off_nocot: off template (no <|think|>, empty thought block), no REASONING line",
      "<|think|>" not in pg and pg.endswith("<|channel>thought\n<channel|>") and "REASONING:" not in pg, repr(pg[-80:]))
try:
    build_prompt("A", "Q?", TIER_SPECS["C3"], MODEL_SPECS["gemma4-12b-pt"], None, cfg0, "off_nocot")
    check("PT build_prompt rejects off_nocot", False)
except AssertionError:
    check("PT build_prompt rejects off_nocot", True)
try:
    build_prompt("A", "Q?", TIER_SPECS["C3"], MODEL_SPECS["qwen3.5-9b"], FakeTok("qwen3.5-9b.jinja"), cfg0, "nocot")
    check("unknown mode name rejected by build_prompt", False)
except ValueError:
    check("unknown mode name rejected by build_prompt", True)
check("instruction(): off_nocot drops REASONING like on; off keeps it",
      "REASONING" not in NS["instruction"]("A", TIER_SPECS["C2"], "off_nocot")
      and "REASONING" in NS["instruction"]("A", TIER_SPECS["C2"], "off"))

# ---------------------------------------------------------------- 2. config + filters
print("2. config, model / tier filters")
check("default THINKING_MODES", cfg0.THINKING_MODES == ("off", "on", "off_nocot"), cfg0.THINKING_MODES)
check("thinking_modes_for: IT/Qwen get all three, PT only off",
      cfg0.thinking_modes_for("qwen3.5-9b") == ("off", "on", "off_nocot")
      and cfg0.thinking_modes_for("gemma4-12b-it") == ("off", "on", "off_nocot")
      and cfg0.thinking_modes_for("gemma4-12b-pt") == ("off",))
check("mode_applies: off_nocot on CoT tiers only; off / on everywhere",
      all(mode_applies("off_nocot", t) for t in COT) and not any(mode_applies("off_nocot", t) for t in NONCOT)
      and all(mode_applies(m, t) for m in ("off", "on") for t in TIER_SPECS) and COT and NONCOT)
check("Config.tiers_for_mode", cfg0.tiers_for_mode("off_nocot") == COT and cfg0.tiers_for_mode("off") == cfg0.active_tiers()
      and replace(cfg0, ONLY_TIERS=("R1", "C2")).tiers_for_mode("off_nocot") == ["C2"])
for bad in (("off", "nocot"), ("on", "OFF_NOCOT"), ()):
    try:
        replace(cfg0, THINKING_MODES=bad)
        check(f"THINKING_MODES={bad!r} rejected", False)
    except ValueError:
        check(f"THINKING_MODES={bad!r} rejected", True)
check("explicit subsets still valid", replace(cfg0, THINKING_MODES=("off_nocot",)).THINKING_MODES == ("off_nocot",))

# stage_* run only the CoT tiers for off_nocot, create no files for the others
calls = []


@contextlib.contextmanager
def _ck(stage, model, tier, mode, cfg):
    calls.append((stage, tier, mode))
    yield None


NS["open_ckpt"] = _ck
NS["run_generation"] = lambda lm, items, variant, tier, cfg, ck, **kw: {"tier": tier, "mode": kw.get("thinking_mode")}
NS["cell_items"] = lambda bank, tier, which: [{"qid": "x"}]
NS["raw_path"] = lambda stage, model, tier, mode: TMP / "raw" / stage / model / mode / f"{tier}.jsonl"
NS["jsonl_read"] = lambda p: []
lm = types.SimpleNamespace(name="qwen3.5-9b")
cfgS = replace(cfg0, ONLY_MODELS=("qwen3.5-9b",))
bank = {t: [] for t in TIER_SPECS}
committed = {NS["cell_id"]("qwen3.5-9b", t) for t in TIER_SPECS}
out = NS["stage_pilot"](lm, bank, cfgS, "off_nocot")
check("stage_pilot(off_nocot) touches the CoT tiers only", sorted(out) == sorted(COT) and {c[1] for c in calls} == set(COT), (out, calls))
calls.clear()
NS["stage_verbal"](lm, bank, cfgS, committed, "off_nocot")
NS["stage_sample"](lm, bank, cfgS, committed, "off_nocot")
check("stage_verbal / stage_sample(off_nocot): CoT tiers only", {c[1] for c in calls} == set(COT), calls)
calls.clear()
NS["stage_pilot"](lm, bank, cfgS, "off")
check("stage_pilot(off) still runs every tier", {c[1] for c in calls} == set(TIER_SPECS))
check("no raw files created for non-CoT off_nocot cells", not (TMP / "raw").exists() or not list((TMP / "raw").rglob("*")))

# ---------------------------------------------------------------- 3. off semantics
print("3. off semantics")
check("raw_path / acts_path of off_nocot are disjoint from off and on (distinct file per mode)",
      len({str(harness.NS["acts_path"]("m", "C2", md, "pre_think")) for md in ("off", "on", "off_nocot")}) == 3)
src_raw = [n for n in harness.tree.body if getattr(n, "name", "") == "raw_path"][0]
ns2 = {"PATHS": {"raw": Path("/x/raw")}, "Path": Path}
exec(compile(ast.Module([src_raw], []), "<x>", "exec"), ns2)
check("raw_path keyed by mode: off_nocot != off != on",
      len({str(ns2["raw_path"]("sample", "m", "C2", md)) for md in ("off", "on", "off_nocot")}) == 3)
check("item_seed differs across the three modes",
      len({NS["item_seed"](cfg0, "q1", "SAMPLE", md) for md in ("off", "on", "off_nocot")}) == 3)

q = MODEL_SPECS["qwen3.5-9b"]
s_off = NS["split_thinking"]("ANSWER: 1<|im_end|><|endoftext|>", q, "off")
check("split_thinking(off_nocot) == split_thinking(off)", NS["split_thinking"]("ANSWER: 1<|im_end|><|endoftext|>", q, "off_nocot") == s_off
      and NS["split_thinking"]("<think>\n\n</think>\n\nANSWER: 1<|im_end|>", q, "off_nocot")["unexpected_thought_block"])
spec_t = dict(q, reasoning_close_token_id=9)
check("visible_answer_span(off_nocot) uses the off rule",
      NS["visible_answer_span"]([3, 4, 2], spec_t, "off_nocot", {2}) == (0, 2)
      and NS["visible_answer_span"]([1, 9, 2, 9, 3, 2], spec_t, "off_nocot", {2}) == NS["visible_answer_span"]([1, 9, 2, 9, 3, 2], spec_t, "off", {2}))
prompt = [5, 6, 7, 8, 9, 10]
spec_p = dict(q, turn_start_id=5)
tp_off = NS["tap_positions"](prompt, [40, 41, 2], spec_p, "off", 8, 9)
tp_nc = NS["tap_positions"](prompt, [40, 41, 2], spec_p, "off_nocot", 8, 9)
check("tap_positions(off_nocot) == off: post_think = prefilled close, seq_len = prompt length",
      tp_nc == tp_off and tp_nc["post_think"] == 4 and tp_nc["seq_len"] == len(prompt), (tp_nc, tp_off))
check("... and differs from on (generated close)",
      NS["tap_positions"](prompt, [40, 9, 2], spec_p, "on", 8, 9)["post_think"] == len(prompt) + 1)

# vLLM path with the fake vllm
class _Obj:
    def __init__(self, **kw): self.__dict__.update(kw)


class FakeLLM:
    def __init__(self):
        self.calls = []
        self.script = None

    def generate(self, prompts, sampling_params, use_tqdm=True):
        self.calls.append({"params": [dict(sp.__dict__) for sp in sampling_params]})
        res = []
        for p, sp in zip(prompts, sampling_params):
            outs = [_Obj(token_ids=list(ids), logprobs=None, finish_reason=fin, text="") for ids, fin in self.script(sp)]
            res.append(_Obj(outputs=outs))
        return res


vm = types.ModuleType("vllm")
vm.SamplingParams = lambda **kw: _Obj(**kw)
vi = types.ModuleType("vllm.inputs")
vi.TokensPrompt = lambda prompt_token_ids: {"prompt_token_ids": prompt_token_ids}
sys.modules["vllm"], sys.modules["vllm.inputs"] = vm, vi


class QTok:
    eos_token_id, pad_token_id, unk_token_id = 248046, 248044, None

    SPECIAL = {"<think>": 248068, "</think>": 248069, "<|im_end|>": 248046}

    def convert_tokens_to_ids(self, t):
        return self.SPECIAL.get(t)

    def __call__(self, text, add_special_tokens=False, **kw):
        import re as _re
        ids = []
        for part in _re.split("(" + "|".join(map(_re.escape, self.SPECIAL)) + ")", text):
            ids += [self.SPECIAL[part]] if part in self.SPECIAL else [198 if c == chr(10) else 1000 + ord(c) for c in part]
        return {"input_ids": ids}


spec_q = NS["resolve_token_ids"](QTok(), MODEL_SPECS["qwen3.5-0.8b"])
eng = FakeLLM()
lmv = types.SimpleNamespace(name="qwen3.5-0.8b", tokenizer=QTok(), spec=spec_q, engine=eng, backend="vllm", model=None)
LONG = list(range(30, 38))                      # no close token anywhere
eng.script = lambda sp: [(LONG, "length")] * sp.n
cfgV = replace(Config(), MAX_THINKING_TOKENS=6, N_SAMPLES=2, BUDGET_FORCING=True)
r = NS["vllm_generate"](lmv, [[5, 6, 7]], [11], 5, 1, "off_nocot", False, cfgV)[0][0]
check("off_nocot on vLLM: one call, max_tokens = tier max_new (no thinking budget), no forcing",
      len(eng.calls) == 1 and eng.calls[0]["params"][0]["max_tokens"] == 5 and not r["forced_close"]
      and r["thinking_tokens"] == 0, (eng.calls, r))
eng2 = FakeLLM()
lmv.engine = eng2
eng2.script = lambda sp: [(LONG, "length")] * sp.n
NS["vllm_generate"](lmv, [[5, 6, 7]], [11], 5, 1, "on", False, cfgV)
check("(control) the same script under 'on' gets the budget and a Call 2",
      eng2.calls[0]["params"][0]["max_tokens"] == 11 and len(eng2.calls) == 2)
# HF path widening
check("HF backend: no MAX_THINKING_TOKENS widening for off_nocot",
      "thinking_mode == \"on\" and not use_vllm" in harness.SRC)

# ---------------------------------------------------------------- 4. Gate 5 pairing
print("4. Gate 5 identity pairs")
asked = []
M = np.ones((3, 4))


def _la(model, tier, mode, tap):
    asked.append((tier, mode, tap))
    return (["a", "b", "c"], {0: M, 50: M * 2})


NS["load_activations"] = _la
idr_c = NS["check_pre_think_identity"]("qwen3.5-0.8b", "C2")
idr_r = NS["check_pre_think_identity"]("qwen3.5-0.8b", "R1")
check("C-tier compares off_nocot vs on", ("C2", "off_nocot", "pre_think") in asked and ("C2", "on", "pre_think") in asked
      and ("C2", "off", "pre_think") not in asked and idr_c and idr_c["compared"] == "off_nocot_vs_on", (asked, idr_c))
check("R-tier compares off vs on", ("R1", "off", "pre_think") in asked and ("R1", "on", "pre_think") in asked
      and idr_r and idr_r["compared"] == "off_vs_on", asked)
check("identical shards -> diff 0 and cosine 1 on both", idr_c["max_abs_diff_overall"] == 0 and idr_r["min_cosine_overall"] > 1 - 1e-12)
check("Gemma still not applicable", NS["check_pre_think_identity"]("gemma4-12b-it", "C2") is None)
NS["json_write"] = lambda p, o: None
res_g5 = NS["stage_gate5_identity"](replace(cfg0, ONLY_MODELS=("qwen3.5-0.8b",), ONLY_TIERS=("R1", "C2", "R2", "C3")))
check("stage_gate5_identity: one entry per cell with the pair recorded",
      {k: v["compared"] for k, v in res_g5.items()} == {"qwen3.5-0.8b__R1": "off_vs_on", "qwen3.5-0.8b__C2": "off_nocot_vs_on",
                                                       "qwen3.5-0.8b__R2": "off_vs_on", "qwen3.5-0.8b__C3": "off_nocot_vs_on"}, res_g5)

# ---------------------------------------------------------------- 5. H5 decomposition
print("5. H5 decomposition")
NS["json_write"] = harness.json_write
cell_id = NS["cell_id"]


class Cfg:
    SEED = 11; N_BOOTSTRAP = 400; H5_SENS_BOOTSTRAP = 200; BOOTSTRAP_CI = 0.95; MURPHY_BINS = 10
    GATE3_ENFORCE = False; AUROC_GATE = 0.65; H4_ONSET_RULE = "two_consecutive"
    LOOP_TAIL_CHARS = 1000; LOOP_MIN_SUBSTR = 50; LOOP_MIN_REPEATS = 3
    GATE5_CLOSE_FOUND_MIN = 0.99; GATE5_IDENTITY_TOL = None; GATE5_FORCED_CLOSE_MAX = None
    GATE5_PARITY_MAE_MAX = None; GATE5_PARITY_SPEARMAN_MIN = None
    FIG_DPI = 40; FIG_FORMATS = ("png",); FIG_WIDTH = 7.2; LATEX_TABLES = False

    def active_models(self):
        return ["qwen3.5-27b", "gemma4-12b-it"]

    def active_tiers(self):
        return []


cfg = Cfg()
MODELS = ["qwen3.5-27b", "gemma4-12b-it"]
TIERS = ["R1", "C2", "C4"]
N = 240
# accuracy by mode on C tiers: off_nocot 0.40, off 0.50, on 0.80 (cot +0.10, native +0.30, total +0.40)
P_ACC = {"off_nocot": 0.40, "off": 0.50, "on": 0.80}
# probe signal strength at each tap: post_think grows with reasoning, pre_think is weak everywhere except `off`
STRENGTH = {("off_nocot", "post_think"): 0.3, ("off", "post_think"): 0.7, ("on", "post_think"): 1.6,
            ("off_nocot", "pre_think"): 0.3, ("off", "pre_think"): 0.3, ("on", "pre_think"): 0.3}


def make(effect=True, seed=3):
    rng = np.random.default_rng(seed)
    sig, scr = [], []
    for m in MODELS:
        for t in TIERS:
            cot = TIER_SPECS[t]["cot"]
            modes = ("off", "on", "off_nocot") if cot else ("off", "on")
            u = {i: rng.random() for i in range(N)}
            ycache = {}
            for md in modes:
                for i in range(N):
                    qid = f"{t}-q{i}"
                    p = P_ACC[md] if (cot and effect) else 0.5
                    correct = int(u[i] < p)           # monotone coupling across modes: same item, nested correctness
                    informative = md == "on" or not cot or not effect
                    verbal = float(np.clip(0.5 + (0.6 * (correct - 0.5) if informative else 0.0) + rng.normal(0, 0.12), 0, 1))
                    sig.append(dict(model=m, tier=t, thinking_mode=md, qid=qid, split="test" if i >= 60 else "train",
                                    correct=correct, verbal_cal=verbal, forced_close=0.0, unexpected_thought_block=0.0,
                                    thinking_tokens=0.0, answer_truncated=0.0, in_band=True))
                    ycache[(md, qid)] = correct
                for tap in ("pre_think", "post_think"):
                    st = STRENGTH[(md, tap)] if (cot and effect) else 0.8
                    for i in range(60, N):
                        qid = f"{t}-q{i}"
                        y = ycache[(md, qid)]
                        scr.append(dict(cell=cell_id(m, t), model=m, tier=t, thinking_mode=md, tap=tap, label="trace_correct",
                                        qid=qid, y=y, score=float(st * (y - 0.5) + rng.normal()), layer_pct=75,
                                        auroc_cal=0.8, beats_trace=True, primary=True))
    return pd.DataFrame(sig), pd.DataFrame(scr)


signals, scores = make(True)
empty_sweep = pd.DataFrame()
dec = NS["h5_decomposition"](signals, None, scores, empty_sweep, None, cfg, MODELS, n_boot=400)
check("decomposition available, reasoning tiers only", dec["available"] and dec["tiers"] == COT, dec.get("reason"))
rows = pd.DataFrame(dec["rows"])
check("rows cover 3 contrasts x 4 quantities, pooled + per model",
      set(rows.contrast) == {"delta_cot", "delta_native", "delta_total"}
      and set(rows.quantity) == {"accuracy", "verbal_resolution", "probe_auroc_post_think", "probe_auroc_pre_think"}
      and set(rows.scope) == {"pooled", *MODELS}, rows[["scope", "contrast", "quantity"]].drop_duplicates().shape)


def d(scope, contrast, quantity):
    r = rows[(rows.scope == scope) & (rows.contrast == contrast) & (rows.quantity == quantity)]
    return r.iloc[0] if len(r) else None


for scope in ("pooled", *MODELS):
    c, n_, t_ = d(scope, "delta_cot", "accuracy"), d(scope, "delta_native", "accuracy"), d(scope, "delta_total", "accuracy")
    check(f"accuracy additivity on identical item sets ({scope}): total = cot + native",
          abs(t_.delta - (c.delta + n_.delta)) < 1e-12, (t_.delta, c.delta, n_.delta))
check("accuracy signs and magnitudes: cot ~ +0.10, native ~ +0.30, total ~ +0.40 with CIs excluding 0",
      all(abs(d("pooled", k, "accuracy").delta - v) < 0.06 and d("pooled", k, "accuracy").lo > 0
          for k, v in (("delta_cot", 0.10), ("delta_native", 0.30), ("delta_total", 0.40))),
      [d("pooled", k, "accuracy").to_dict() for k in ("delta_cot", "delta_native", "delta_total")])
check("post_think AUROC: native and total > 0 (CI above 0); cot > 0 (0.7 vs 0.3 strength)",
      d("pooled", "delta_native", "probe_auroc_post_think").lo > 0 and d("pooled", "delta_total", "probe_auroc_post_think").lo > 0
      and d("pooled", "delta_cot", "probe_auroc_post_think").delta > 0)
check("pre_think AUROC: nothing built in -> CIs cover 0", all(d("pooled", k, "probe_auroc_pre_think").lo <= 0 <= d("pooled", k, "probe_auroc_pre_think").hi
                                                          for k in ("delta_cot", "delta_native", "delta_total")))
check("verbal resolution: native > 0 (verbal informative only under 'on'); cot ~ 0 (both uninformative)",
      d("pooled", "delta_native", "verbal_resolution").lo > 0 and d("pooled", "delta_cot", "verbal_resolution").lo <= 0 <= d("pooled", "delta_cot", "verbal_resolution").hi,
      [d("pooled", k, "verbal_resolution").to_dict() for k in ("delta_native", "delta_cot")])
check("Holm within scope over the 12 tests: p_holm >= p, capped at 1",
      all(r.p_holm >= r.p - 1e-12 and r.p_holm <= 1 for r in rows.itertuples() if np.isfinite(r.p)))
check("sign convention: delta_cot = off - off_nocot, delta_native = on - off, delta_total = on - off_nocot",
      dec["contrasts"] == {"delta_cot": {"minuend": "off", "subtrahend": "off_nocot"},
                           "delta_native": {"minuend": "on", "subtrahend": "off"},
                           "delta_total": {"minuend": "on", "subtrahend": "off_nocot"}})
sig0, sc0 = make(False, 4)
dec0 = pd.DataFrame(NS["h5_decomposition"](sig0, None, sc0, empty_sweep, None, cfg, MODELS, n_boot=400)["rows"])
acc0 = dec0[(dec0.scope == "pooled") & (dec0.quantity == "accuracy")]
check("null construction: every accuracy contrast CI covers 0", ((acc0.lo <= 0) & (acc0.hi >= 0)).all(), acc0[["contrast", "delta", "lo", "hi"]].to_dict("records"))
none_dec = NS["h5_decomposition"](signals[signals.thinking_mode != "off_nocot"], None, scores, empty_sweep, None, cfg, MODELS, n_boot=100)
check("no off_nocot rows -> decomposition unavailable (not an error)", none_dec["available"] is False)

# integration: test_h5 keeps its primary contrast (on vs off), adds `decomposition`
vlong = pd.DataFrame(columns=["model", "tier", "thinking_mode", "qid", "variant", "is_agreement", "verbal_raw", "bucket"])
res3 = NS["test_h5"](signals, empty_sweep, cfg, gate3=None, verbal_long=vlong, scores=scores, skipped=[])
res2 = NS["test_h5"](signals[signals.thinking_mode != "off_nocot"], empty_sweep, cfg, gate3=None, verbal_long=vlong,
                     scores=scores[scores.thinking_mode != "off_nocot"], skipped=[])


def key_rows(res):
    return {(r["scope"], r["family"], r["subtest"]): (round(r["delta"], 12), round(r["lo"], 12) if np.isfinite(r["lo"]) else None,
                                                      round(r["p_holm"], 12) if np.isfinite(r["p_holm"]) else None)
            for r in res["rows"] if r["subtest"] in ("H5a", "H5b", "H5d", "H5e")}


check("H5 primary rows are identical with and without the third arm", key_rows(res3) == key_rows(res2))
check("H5 verdict and pass dict unchanged", res3["verdict"] == res2["verdict"] and res3["pass"] == res2["pass"])
check("H5 JSON carries the decomposition key", res3["decomposition"]["available"] and "decomposition" in res3
      and (TMP / "derived" / "h5_thinking_effect.json").exists())
check("delta_native (decomposition) equals the H5 reasoning rows for accuracy / verbal / post_think AUROC",
      all(abs(d_row["delta"] - next(r for r in res3["rows"] if r["scope"] == d_row["scope"] and r["family"] == "reasoning" and r["subtest"] == sub)["delta"]) < 1e-9
          for sub, q_ in (("H5a", "accuracy"), ("H5b", "verbal_resolution"), ("H5d", "probe_auroc_post_think"))
          for d_row in [r for r in res3["decomposition"]["rows"] if r["scope"] == "pooled" and r["contrast"] == "delta_native" and r["quantity"] == q_]))

# table + figure
NS["fig9_h5_decomposition"](res3, cfg)
check("fig9_h5_decomposition renders", "fig9_h5_decomposition.png" in {p.name for p in (TMP / "figures").glob("*")})
NS["fig9_h5_decomposition"]({}, cfg)                       # unavailable -> silently nothing
E = pd.DataFrame
NS["stage_tables"]({}, E(), E(), E(), E(), E(), {}, {}, {}, {}, {}, {}, {}, E(), cfg, h5=res3)
t16b = TMP / "tables" / "t16b_h5_decomposition.csv"
check("t16b_h5_decomposition exported with the contrast / quantity columns",
      t16b.exists() and {"model", "contrast", "quantity", "delta", "ci_lo", "ci_hi", "p_holm"} <= set(pd.read_csv(t16b).columns))

print("\nFAILURES:" if fails else "\nALL OFF_NOCOT TESTS PASSED")
for f_ in fails:
    print("  -", f_)
sys.exit(1 if fails else 0)
