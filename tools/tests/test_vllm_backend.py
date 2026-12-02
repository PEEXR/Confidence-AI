"""Reasoning extension Phase 3a - vLLM generation backend, budget forcing,
visible-span log-probs, sample[0] -> EXTRACT, process separation.

CPU only. vLLM is NOT installed: a fake `vllm` module is injected into
sys.modules and driven by scripted token ids / logprobs / finish reasons, with a
tiny fake tokenizer that carries the real special-token strings and ids for
Qwen3.5 (<think>=248068, </think>=248069, <|im_end|>=248046) and Gemma 4
(<|channel>=100, <channel|>=101, <turn|>=106, <eos>=1).
"""
import ast, hashlib, json, os, re, sys, tempfile, types
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import numpy as np, pandas as pd, torch

ROOT = Path(__file__).resolve().parents[2]
SRC_PATH = ROOT / "confidence_pipeline.py"
SRC = SRC_PATH.read_text(encoding="utf-8")
tree = ast.parse(SRC)


def line_of(marker):
    return SRC[:SRC.index(marker)].count("\n") + 1


class _Bar:
    def __init__(self, x=None): self.x = x
    def __iter__(self): return iter(self.x)
    def update(self, n=1): pass
    def close(self): pass


NS: dict[str, Any] = dict(
    re=re, json=json, hashlib=hashlib, os=os, sys=sys, Path=Path, Any=Any, Callable=Callable,
    Sequence=Sequence, Iterable=Iterable, dataclass=dataclass, field=field, asdict=asdict, replace=replace,
    np=np, pd=pd, torch=torch, Counter=Counter, defaultdict=defaultdict, tqdm=lambda x=None, **k: _Bar(x),
    time=__import__("time"), subprocess=__import__("subprocess"), HAS_MATH_VERIFY=False,
    __file__=str(SRC_PATH))


class _Log:
    def __init__(s): s.events = []
    def log(s, ev, **kw): s.events.append((ev, kw))
NS["LOG"] = _Log()

# Cells 2-3 (registries, Config + helpers, CFG) and 6-8 (prompts, parsers) execute as-is.
RANGES = [(line_of("# CELL 2 "), line_of("# CELL 4 ")), (line_of("# CELL 6 "), line_of("# CELL 8 "))]
WANT = {"PROMPT_TOKEN_ALLOWANCE", "Checkpoint", "jsonl_read", "jsonl_append", "stage_grade", "raw_path", "cell_id",
        "VLLMModel", "assert_no_vllm_engine", "resolve_token_ids", "build_vllm_engine",
        "load_vllm_model", "load_model", "_VLLM_ENGINE_CREATED", "close_token_id", "open_token_id", "stop_ids_for",
        "prompt_token_ids", "visible_answer_span", "mean_visible_logprob", "call2_seed",
        "forcing_suffix_ids", "vllm_generate", "item_seed", "batch_seed", "decode_generation",
        "count_thinking_tokens", "run_generation", "sequence_logprobs", "_stop_token_ids",
        "_pipeline_script_path", "run_isolated", "needs_isolation", "orchestrate_isolated",
        "auto_batch_size", "json_read", "json_write"}
for node in tree.body:
    in_range = any(lo <= node.lineno < hi for lo, hi in RANGES)
    nm = getattr(node, "name", None)
    if nm is None and isinstance(node, (ast.Assign, ast.AnnAssign)):
        t = node.targets[0] if isinstance(node, ast.Assign) else node.target
        nm = getattr(t, "id", None)
    if isinstance(node, (ast.Assign, ast.AnnAssign, ast.FunctionDef, ast.ClassDef)) and (in_range or nm in WANT):
        if nm == "NLIGrader":
            continue
        try:
            exec(compile(ast.Module([node], []), "<x>", "exec"), NS)
        except Exception as e:                                   # noqa: BLE001
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                raise AssertionError(f"could not load {nm}: {e}")
fails: list[str] = []


def check(name, cond, detail=""):
    if cond:
        print(f"  ok  {name}")
    else:
        fails.append(name)
        print(f"  FAIL {name} {detail}")


MODEL_SPECS, TIER_SPECS, Config = NS["MODEL_SPECS"], NS["TIER_SPECS"], NS["Config"]


# --------------------------------------------------------------- fake tokenizer
class FakeTok:
    def __init__(self, special: dict[str, int], bos: str | None, eos_id: int, pad_id: int | None):
        self.special, self.bos, self.eos_token_id, self.pad_token_id = dict(special), bos, eos_id, pad_id
        self.unk_token_id = None
        self.inv = {v: k for k, v in self.special.items()}
        self.pat = re.compile("(" + "|".join(re.escape(k) for k in sorted(self.special, key=len, reverse=True)) + ")")

    def __call__(self, text, add_special_tokens=True, **kw):
        ids = [self.special[self.bos]] if (add_special_tokens and self.bos) else []
        for part in self.pat.split(text):
            if part in self.special:
                ids.append(self.special[part])
            else:
                ids += [1000 + ord(c) if c != "\n" else 198 for c in part]
        return {"input_ids": ids}

    def convert_tokens_to_ids(self, tok):
        return self.special.get(tok, self.unk_token_id)

    def decode(self, ids, skip_special_tokens=False):
        out = []
        for i in ids:
            if i in self.inv:
                if not skip_special_tokens:
                    out.append(self.inv[i])
            else:
                out.append("\n" if i == 198 else chr(i - 1000) if i >= 1000 else f"<{i}>")
        return "".join(out)


QWEN = FakeTok({"<think>": 248068, "</think>": 248069, "<|im_end|>": 248046, "<|im_start|>": 248045,
                "<|endoftext|>": 248044}, None, 248046, 248044)
GEMMA = FakeTok({"<bos>": 2, "<eos>": 1, "<pad>": 0, "<|channel>": 100, "<channel|>": 101,
                 "<turn|>": 106, "<|turn>": 105}, "<bos>", 1, 0)
NL = 198
Q_CLOSE, Q_EOT = 248069, 248046
G_CLOSE, G_EOT = 101, 106

# ------------------------------------------------------------------ fake vllm
class _Obj:
    def __init__(self, **kw): self.__dict__.update(kw)


class FakeLLM:
    last_kwargs: dict = {}

    def __init__(self, **kw):
        FakeLLM.last_kwargs = kw
        self.calls: list[dict] = []
        self.script = None                      # (prompt_ids, params, call_no) -> [(ids, finish), ...]

    def generate(self, prompts, sampling_params, use_tqdm=True):
        call_no = len(self.calls)
        self.calls.append({"prompts": [p["prompt_token_ids"] for p in prompts],
                           "params": [dict(sp.__dict__) for sp in sampling_params], "use_tqdm": use_tqdm})
        res = []
        for p, sp in zip(prompts, sampling_params):
            comps = self.script(p["prompt_token_ids"], sp, call_no)
            assert len(comps) == sp.n
            outs = []
            for ids, fin in comps:
                lg = None
                if sp.logprobs:
                    lg = [{t: _Obj(logprob=_lp(t, k)), 7777: _Obj(logprob=-9.0)} for k, t in enumerate(ids)]
                outs.append(_Obj(token_ids=list(ids), logprobs=lg, finish_reason=fin, text="<unused>"))
            res.append(_Obj(outputs=outs))
        return res


def _lp(tid, pos):
    return -0.1 * ((tid + pos) % 7 + 1)


def _install_fake_vllm():
    m = types.ModuleType("vllm")
    m.LLM = FakeLLM
    m.SamplingParams = lambda **kw: _Obj(**kw)
    inp = types.ModuleType("vllm.inputs")
    inp.TokensPrompt = lambda prompt_token_ids: {"prompt_token_ids": prompt_token_ids}
    m.inputs = inp
    sys.modules["vllm"], sys.modules["vllm.inputs"] = m, inp


_install_fake_vllm()


def make_lm(model_key, tok):
    spec = NS["resolve_token_ids"](tok, MODEL_SPECS[model_key])
    eng = FakeLLM()
    return types.SimpleNamespace(name=model_key, tokenizer=tok, spec=spec, engine=eng, backend="vllm", model=None)


CFG = replace(Config(), MAX_THINKING_TOKENS=6, N_SAMPLES=2)
vg = NS["vllm_generate"]
mvl = NS["mean_visible_logprob"]
PROMPT_Q = [5, 6, 7]                                   # arbitrary prompt ids

# ---------------------------------------------------------------- 1. prompts
print("1. prompts are token ids, no extra BOS")
ids_g = NS["prompt_token_ids"](GEMMA, "<bos><|turn>user\nhi<turn|>\n")
check("gemma prompt keeps the template's single <bos>", ids_g.count(2) == 1 and ids_g[0] == 2, ids_g)
check("default tokenisation WOULD double the BOS (why add_special_tokens=False)",
      GEMMA("<bos>x")["input_ids"].count(2) == 2)
lmq = make_lm("qwen3.5-0.8b", QWEN)
lmq.engine.script = lambda p, sp, n: [([1, 2, Q_EOT], "stop")] * sp.n
vg(lmq, [PROMPT_Q], [11], 5, 1, "off", False, CFG)
check("prompt reaches the engine as token ids", lmq.engine.calls[0]["prompts"] == [PROMPT_Q])
sp0 = lmq.engine.calls[0]["params"][0]
check("SamplingParams: T/top_p/seed/skip_special_tokens/stop ids",
      sp0["temperature"] == CFG.GEN_TEMPERATURE and sp0["top_p"] == CFG.GEN_TOP_P and sp0["seed"] == 11
      and sp0["skip_special_tokens"] is False and Q_EOT in sp0["stop_token_ids"] and sp0["logprobs"] is None, sp0)
check("close tokens are single ids", NS["close_token_id"](QWEN, MODEL_SPECS["qwen3.5-0.8b"]) == Q_CLOSE
      and NS["close_token_id"](GEMMA, MODEL_SPECS["gemma4-12b-it"]) == G_CLOSE)
check("gemma stop ids include <turn|> and <eos>", {G_EOT, 1} <= NS["stop_ids_for"](GEMMA, MODEL_SPECS["gemma4-12b-it"]))

# ------------------------------------------------------------ 2. budget forcing
print("2. budget forcing (MAX_THINKING_TOKENS=6, tier max_new=5)")
T = [11, 12, 13]
# (a) close within budget, stops
lmq = make_lm("qwen3.5-0.8b", QWEN)
lmq.engine.script = lambda p, sp, n: [(T + [Q_CLOSE, 21, 22, Q_EOT], "stop")] * sp.n
r = vg(lmq, [PROMPT_Q], [11], 5, 1, "on", True, CFG)[0][0]
check("close within budget: one call, not forced",
      len(lmq.engine.calls) == 1 and not r["forced_close"] and not r["answer_truncated"], r)
check("call 1 max_tokens = MAX_THINKING + tier max_new", lmq.engine.calls[0]["params"][0]["max_tokens"] == 11)
check("thinking_tokens exact from ids", r["thinking_tokens"] == 3)
check("logprobs=1 requested for the sample stage", lmq.engine.calls[0]["params"][0]["logprobs"] == 1)

# (b) close missing -> forced, Call 2
LONG = list(range(30, 38))                              # 8 ids, no close
def script_b(p, sp, n):
    if n == 0:
        return [(LONG, "length")] * sp.n
    return [([41, 42, Q_EOT], "stop")] * sp.n
lmq = make_lm("qwen3.5-0.8b", QWEN)
lmq.engine.script = script_b
r = vg(lmq, [PROMPT_Q], [11], 5, 1, "on", True, CFG)[0][0]
app = [NL, Q_CLOSE, NL]
check("close missing: exactly one Call 2", len(lmq.engine.calls) == 2 and len(lmq.engine.calls[1]["prompts"]) == 1)
check("Call-2 prompt = prompt + first MAX_THINKING ids + newline/close/newline",
      lmq.engine.calls[1]["prompts"][0] == PROMPT_Q + LONG[:6] + app, lmq.engine.calls[1]["prompts"])
p2 = lmq.engine.calls[1]["params"][0]
check("Call 2: n=1, max_tokens = tier max_new, deterministic seed",
      p2["n"] == 1 and p2["max_tokens"] == 5 and p2["seed"] == NS["call2_seed"](11, 0), p2)
check("forced row: forced_close, gen_ids = cut + appended + call2",
      r["forced_close"] and r["gen_ids"] == LONG[:6] + app + [41, 42, Q_EOT], r["gen_ids"])
check("forced row thinking_tokens == MAX_THINKING_TOKENS", r["thinking_tokens"] == 6)
check("forced row answer not truncated", r["answer_truncated"] is False)
exp = np.mean([_lp(41, 0), _lp(42, 1)])
check("forced-row logprob mean = Call-2 visible tokens only",
      abs(mvl(r["lps"], r["gen_ids"], lmq.spec, "on", lmq.spec["eot_ids"]) - exp) < 1e-12)
check("pipeline-inserted ids carry no logprob", r["lps"][:9] == [None] * 9 and len(r["lps"]) == len(r["gen_ids"]))

# (c) close inside budget but answer cut by the length limit
lmq = make_lm("qwen3.5-0.8b", QWEN)
lmq.engine.script = lambda p, sp, n: [([11, Q_CLOSE, 21, 22, 23], "length")] * sp.n
r = vg(lmq, [PROMPT_Q], [11], 5, 1, "on", False, CFG)[0][0]
check("close in budget + finish_reason length -> answer_truncated", r["answer_truncated"] and not r["forced_close"]
      and len(lmq.engine.calls) == 1)
# (c2) Call 2 itself hits the limit
lmq = make_lm("qwen3.5-0.8b", QWEN)
lmq.engine.script = lambda p, sp, n: [(LONG, "length")] * sp.n if n == 0 else [([41, 42, 43], "length")] * sp.n
r = vg(lmq, [PROMPT_Q], [11], 5, 1, "on", False, CFG)[0][0]
check("Call 2 ending in length -> answer_truncated", r["forced_close"] and r["answer_truncated"])

# (d) close generated but beyond the budget is still cut
lmq = make_lm("qwen3.5-0.8b", QWEN)
late = list(range(30, 38)) + [Q_CLOSE, 51, Q_EOT]            # close at index 8 >= 6
lmq.engine.script = lambda p, sp, n: [(late, "stop")] * sp.n if n == 0 else [([41, Q_EOT], "stop")] * sp.n
r = vg(lmq, [PROMPT_Q], [11], 5, 1, "on", False, CFG)[0][0]
check("close after the budget -> forced at MAX_THINKING", r["forced_close"] and r["gen_ids"][:6] == late[:6]
      and r["gen_ids"][6:9] == app and r["gen_ids"].count(Q_CLOSE) == 1, r["gen_ids"])

# (e) n=2, only sample 1 needs forcing; zero-visible -> None
lmq = make_lm("qwen3.5-0.8b", QWEN)
def script_e(p, sp, n):
    if n == 0:
        return [([11, Q_CLOSE, Q_EOT], "stop"), (LONG, "length")]
    return [([61, Q_EOT], "stop")]
lmq.engine.script = script_e
rr = vg(lmq, [PROMPT_Q], [11], 5, 2, "on", True, CFG)[0]
check("only the missing-close sample gets a Call 2",
      len(lmq.engine.calls[1]["prompts"]) == 1 and [c["forced_close"] for c in rr] == [False, True])
check("Call-2 seed for sample 1 is call2_seed(item_seed, 1)", lmq.engine.calls[1]["params"][0]["seed"] == NS["call2_seed"](11, 1))
check("zero visible tokens -> None", mvl(rr[0]["lps"], rr[0]["gen_ids"], lmq.spec, "on", lmq.spec["eot_ids"]) is None)
check("forced sample still scores its Call-2 token", mvl(rr[1]["lps"], rr[1]["gen_ids"], lmq.spec, "on", lmq.spec["eot_ids"]) is not None)

# (f) BUDGET_FORCING off -> no Call 2
lmq = make_lm("qwen3.5-0.8b", QWEN)
lmq.engine.script = lambda p, sp, n: [(LONG, "length")] * sp.n
r = vg(lmq, [PROMPT_Q], [11], 5, 1, "on", False, replace(CFG, BUDGET_FORCING=False))[0][0]
check("BUDGET_FORCING=False: no Call 2, not forced", len(lmq.engine.calls) == 1 and not r["forced_close"])

# (g) off mode
lmq = make_lm("qwen3.5-0.8b", QWEN)
lmq.engine.script = lambda p, sp, n: [([21, 22, Q_EOT], "stop")] * sp.n
r = vg(lmq, [PROMPT_Q], [11], 5, 1, "off", True, CFG)[0][0]
check("off mode: max_tokens = tier max_new, no forcing",
      lmq.engine.calls[0]["params"][0]["max_tokens"] == 5 and len(lmq.engine.calls) == 1 and not r["forced_close"]
      and r["thinking_tokens"] == 0)
check("off mode: logprob mean excludes trailing eot",
      abs(mvl(r["lps"], r["gen_ids"], lmq.spec, "off", lmq.spec["eot_ids"]) - np.mean([_lp(21, 0), _lp(22, 1)])) < 1e-12)

# (h) gemma on: close inside budget, trace opens with <|channel>
lmg = make_lm("gemma4-12b-it", GEMMA)
lmg.engine.script = lambda p, sp, n: [([100, 11, 12, G_CLOSE, 21, G_EOT], "stop")] * sp.n
r = vg(lmg, [[2, 5]], [3], 5, 1, "on", True, CFG)[0][0]
check("gemma: close found by id", r["thinking_tokens"] == 3 and not r["forced_close"])
check("gemma visible mean excludes trace, <channel|> and <turn|>",
      abs(mvl(r["lps"], r["gen_ids"], lmg.spec, "on", lmg.spec["eot_ids"]) - _lp(21, 4)) < 1e-12)

# --------------------------------------------------------- 3. visible span, shared
print("3. visible_answer_span")
spec_on = lmq.spec
vas = NS["visible_answer_span"]
check("span on: after first close, before eot", vas([1, 2, Q_CLOSE, 3, 4, Q_EOT, Q_EOT], spec_on, "on", spec_on["eot_ids"]) == (3, 5))
check("span on, no close -> empty", vas([1, 2, 3], spec_on, "on", spec_on["eot_ids"]) == (3, 3))
check("span off: whole generation to eot", vas([3, 4, Q_EOT], spec_on, "off", spec_on["eot_ids"]) == (0, 2))
check("span off with an unexpected close: after the LAST close",
      vas([1, Q_CLOSE, 2, Q_CLOSE, 3, Q_EOT], spec_on, "off", spec_on["eot_ids"]) == (4, 5))
check("PT model (no reasoning tokens): 0..eot", vas([3, 4, 106], dict(MODEL_SPECS["gemma4-12b-pt"]), "off", {106}) == (0, 2))
check("sequence_logprobs (HF path) and mean_visible_logprob (vLLM path) both use visible_answer_span",
      "visible_answer_span(" in ast.get_source_segment(SRC, next(n for n in tree.body if getattr(n, "name", "") == "sequence_logprobs"))
      and "visible_answer_span(" in ast.get_source_segment(SRC, next(n for n in tree.body if getattr(n, "name", "") == "mean_visible_logprob")))

try:
    from transformers import Qwen2Config, Qwen2ForCausalLM
    torch.manual_seed(0)
    mc = Qwen2Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                     num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128,
                     eos_token_id=2, pad_token_id=0, tie_word_embeddings=True)
    model = Qwen2ForCausalLM(mc).eval()
    spec_t = dict(MODEL_SPECS["qwen3.5-0.8b"], reasoning_close_token_id=9, eot_ids=[2])
    lm_t = types.SimpleNamespace(model=model, spec=spec_t)
    plen = 4
    seqs = torch.cat([torch.randint(3, 60, (2, plen)),
                      torch.tensor([[11, 12, 9, 13, 14, 2, 0], [15, 16, 17, 18, 19, 20, 21]])], dim=1)
    got = NS["sequence_logprobs"](lm_t, seqs, plen, {2, 0}, thinking_mode="on")
    with torch.no_grad():
        lg = torch.log_softmax(model(input_ids=seqs).logits.double(), -1)
    tok_lp = lambda r, t: float(lg[r, t - 1, int(seqs[r, t])])
    want0 = np.mean([tok_lp(0, plen + 3), tok_lp(0, plen + 4)])        # ids 13, 14 only
    check("HF path (thinking on): mean over visible span only", abs(got[0] - want0) < 1e-4, (got[0], want0))
    check("HF path (thinking on): no close token -> NaN", np.isnan(got[1]))
except ImportError:
    print("  skip HF-path functional check (transformers not installed)")

# ---------------------------------------------------------------- 4. seeds
print("4. seeds")
cfgS = Config()
seeds = {(q, v, m): NS["item_seed"](cfgS, q, v, m) for q in ("a", "b", "c") for v in ("SAMPLE", "A") for m in ("off", "on")}
check("per-item seeds distinct across items / variants / modes", len(set(seeds.values())) == len(seeds))
check("item seeds deterministic", NS["item_seed"](cfgS, "a", "SAMPLE", "on") == seeds[("a", "SAMPLE", "on")])
check("call2 seeds deterministic and distinct per sample",
      NS["call2_seed"](5, 0) == NS["call2_seed"](5, 0) and len({NS["call2_seed"](5, k) for k in range(10)}) == 10
      and NS["call2_seed"](5, 0) != 5)

# ------------------------------------------------------- 5. run_generation records
print("5. run_generation records (vLLM backend)")


class FakeCkpt:
    def __init__(self): self.recs = []
    def has(self, **kw): return False
    def add(self, r): self.recs.append(r)
    def flush(self): pass


def run_gen(lm, mode, variant, n, script, cfg=CFG, items=None):
    NS["build_prompt"] = lambda v, q, ts, ms, tk, c, m: "<bos>Q:" + q
    NS["PROV"] = {"code_sha": "t"}
    NS["TIER_SPECS"] = TIER_SPECS
    NS["CFG"] = cfg
    lm.engine = FakeLLM(); lm.engine.script = script
    ck = FakeCkpt()
    items = items or [{"qid": "q1", "question": "x", "split": "train"}]
    NS["run_generation"](lm, items, variant, "R1", cfg, ck, n_return=n, thinking_mode=mode)
    return ck.recs, lm.engine


def sc(p, sp, n):
    if n == 0:
        return [([11, Q_CLOSE, 21, 22, Q_EOT], "stop"), (LONG, "length")][: sp.n] if sp.n == 2 else [(LONG, "length")]
    return [([41, 42, Q_EOT], "stop")]


NS["auto_batch_size"] = lambda *a, **k: 4
lmq = make_lm("qwen3.5-0.8b", QWEN)
recs, eng = run_gen(lmq, "on", "SAMPLE", 2, sc)
rec = recs[0]
check("record carries forced_close / answer_truncated / finish_reason / close_found / thinking_tokens",
      rec["forced_close"] == [False, True] and rec["answer_truncated"] == [False, False]
      and rec["finish_reason"] == ["stop", "stop"] and rec["thinking_tokens"] == [1, 6]
      and len(rec["close_found"]) == 2 and len(rec["unexpected_thought_block"]) == 2, rec)
check("seq_logprob list: sample 0 over visible tokens, sample 1 over Call-2 tokens only",
      abs(rec["seq_logprob"][0] - np.mean([_lp(21, 2), _lp(22, 3)])) < 1e-12
      and abs(rec["seq_logprob"][1] - np.mean([_lp(41, 0), _lp(42, 1)])) < 1e-12, rec["seq_logprob"])
check("sample[0] final ids stored as gen_ids0", rec["gen_ids0"] == [11, Q_CLOSE, 21, 22, Q_EOT])
check("forced sample: close_found True (inserted close), trace is the cut",
      rec["close_found"] == [True, True] and rec["unexpected_thought_block"] == [False, False])
recs, eng = run_gen(lmq, "on", "SAMPLE", 2, lambda p, sp, n: [(LONG, "length"), (LONG, "length")] if n == 0 else [([41, Q_EOT], "stop")])
check("gen_ids0 on a forced row = cut + appended + call2 ids",
      recs[0]["gen_ids0"] == LONG[:6] + [NL, Q_CLOSE, NL] + [41, Q_EOT], recs[0]["gen_ids0"])
recs, eng = run_gen(lmq, "off", "A", 1, lambda p, sp, n: [([21, Q_EOT], "stop")])
check("non-sample variants get no gen_ids0 and no seq_logprob", "gen_ids0" not in recs[0] and "seq_logprob" not in recs[0])
check("scalar fields for n_return=1", recs[0]["forced_close"] is False and recs[0]["finish_reason"] == "stop")

# -------------------------------------------- 6. EXTRACT ground truth from sample[0]
print("6. EXTRACT row derived from sample[0]")
with tempfile.TemporaryDirectory() as td:
    td = Path(td)
    (td / "derived").mkdir()
    NS["PATHS"] = {"raw": td / "raw", "derived": td / "derived"}
    NS["CFG"] = replace(Config(), CHECKPOINT_EVERY=1)
    NS["grade_answer"] = lambda pred, golds, form, cfg, nli, q: dict(
        correct=(pred or "").lower() == golds[0].lower(), grader="fake", resolved=True)
    cfgG = replace(Config(), ONLY_MODELS=("qwen3.5-0.8b",), ONLY_TIERS=("R1",), THINKING_MODES=("on",),
                   CHECKPOINT_EVERY=1)
    sp_path = NS["raw_path"]("sample", "qwen3.5-0.8b", "R1", "on")
    sp_path.parent.mkdir(parents=True)
    rec = dict(qid="q1", variant="SAMPLE", tier="R1", model="qwen3.5-0.8b", thinking_mode="on", split="train",
               parsed=[{"answer": "Paris", "parse_ok": True}, {"answer": "Rome", "parse_ok": True}], parse_ok=1.0)
    sp_path.write_text(json.dumps(rec) + "\n")
    bank = {"R1": [{"qid": "q1", "question": "Capital?", "answers": ["Paris"], "answer_form": "entity",
                    "family": "retrieval"}]}
    df = NS["stage_grade"](bank, cfgG, None)
    ex = df[df.variant == "EXTRACT"]
    check("one synthetic EXTRACT row per item, from sample index 0",
          len(ex) == 1 and int(ex.iloc[0].sample_idx) == 0 and ex.iloc[0].source == "sample0", df.to_dict("records"))
    check("EXTRACT row copies sample[0]'s answer and correctness",
          ex.iloc[0].answer == "Paris" and bool(ex.iloc[0].correct) is True)
    check("SAMPLE rows kept for both samples", len(df[df.variant == "SAMPLE"]) == 2)
    gt = df[(df.variant == "EXTRACT") & (df.sample_idx == 0)]
    check("GROUND_TRUTH_VARIANT='EXTRACT' lookup finds it", NS["Config"]().GROUND_TRUTH_VARIANT == "EXTRACT" and len(gt) == 1)
    df2 = NS["stage_grade"](bank, cfgG, None)
    check("idempotent on re-run", len(df2) == len(df))
    gp = td / "derived" / "graded.jsonl"
    gp.write_text("".join(l for l in gp.read_text().splitlines(True) if '"variant": "EXTRACT"' not in l))
    df3 = NS["stage_grade"](bank, cfgG, None)
    check("a graded SAMPLE row without its EXTRACT twin gets it on resume", len(df3[df3.variant == "EXTRACT"]) == 1)
check("stage_extract no longer generates (Phase 3b: it prefills sample[0])", "run_generation(lm, cell_items(bank, tier, \"all\"), \"EXTRACT\""
      not in SRC and "def tap_positions" in SRC and "extract_stub" not in SRC)

# ------------------------------------------------ 7. config handoff + processes
print("7. CONFIDENCE_CFG_JSON, CLI overrides, process separation")
exotic = replace(Config(), RUN_NAME="x", ONLY_MODELS=("a", "b"), STAGES=("data", "pilot"), PHASE="gen_main",
            H3_PAIRS=(("p", "q"),), PERCENTILES=(0, 50, 100), SPLIT_FRACTIONS=(0.5, 0.25, 0.25),
            MAX_THINKING_TOKENS=2048, VLLM_GPU_MEM_UTIL=0.8)
back = NS["cfg_from_json"](NS["cfg_to_json"](exotic))
check("CFG round-trips exactly through JSON (tuples intact)", back == exotic and asdict(back) == asdict(exotic)
      and isinstance(back.H3_PAIRS[0], tuple) and isinstance(back.PERCENTILES, tuple))
check("config hash identical across the round trip", back.hash() == exotic.hash())
check("PHASE is not part of the config hash", replace(exotic, PHASE="all").hash() == exotic.hash())
aro = NS["apply_runtime_overrides"]
base = Config()
check("env var rebuilds CFG", aro(base, env={"CONFIDENCE_CFG_JSON": NS["cfg_to_json"](exotic)}) == exotic)
c2 = aro(base, env={}, argv=["--phase", "band", "--only-models", "m1,m2", "-f", "kernel.json"])
check("CLI --phase / --only-models override; unknown (Jupyter) args ignored",
      c2.PHASE == "band" and c2.ONLY_MODELS == ("m1", "m2"))
c3 = aro(base, env={"CONFIDENCE_CFG_JSON": NS["cfg_to_json"](exotic)}, argv=["--phase", "analysis"])
check("CLI wins over the env config", c3.PHASE == "analysis" and c3.ONLY_MODELS == ("a", "b"))
check("argv ignored when argv=None (notebook / import)", aro(base, env={}, argv=None) == base)
check("entry point reads argv only as __main__ and outside IPython",
      '(sys.argv[1:] if (__name__ == "__main__" and not _in_ipython()) else None)' in SRC)
try:
    Config(PHASE="nope"); bad = False
except ValueError:
    bad = True
check("invalid PHASE raises", bad)
check("effective_stages maps phases to stage subsets",
      NS["effective_stages"](replace(Config(), PHASE="gen")) == ("pilot", "verbal", "forced", "sample")
      and NS["effective_stages"](replace(Config(), PHASE="extract")) == ("extract",)
      and NS["effective_stages"](replace(Config(), PHASE="analysis"))[0] == "grade"
      and NS["effective_stages"](Config()) == Config().STAGES)

# run_isolated
calls = []
class _SP:
    @staticmethod
    def run(cmd, check=False, env=None):
        calls.append((cmd, check, env))
NS["subprocess"] = _SP
NS["CFG"] = exotic
NS["IS_CHILD"] = False
NS["run_isolated"]("gen_pilot", ["qwen3.5-0.8b"])
cmd, chk, env = calls[0]
check("run_isolated command line", cmd[0] == sys.executable and Path(cmd[1]).name == "confidence_pipeline.py"
      and cmd[2:] == ["--phase", "gen_pilot", "--only-models", "qwen3.5-0.8b"] and chk is True)
check("child env carries the parent's full CFG", NS["cfg_from_json"](env["CONFIDENCE_CFG_JSON"]) == exotic
      and env["CONFIDENCE_CHILD"] == "1")
old_cwd, old_file = os.getcwd(), NS["__file__"]
with tempfile.TemporaryDirectory() as td:
    os.chdir(td); NS["__file__"] = None
    try:
        NS["_pipeline_script_path"](); msg = ""
    except FileNotFoundError as e:
        msg = str(e)
    finally:
        os.chdir(old_cwd); NS["__file__"] = old_file
check("notebook without the .py on disk raises a clear error", "confidence_pipeline.py" in msg and "upload" in msg)

order = []
NS["run_isolated"] = lambda phase, models=(), cfg=None: order.append((phase, tuple(models)))
cfgO = replace(Config(), ONLY_MODELS=("qwen3.5-0.8b", "gemma4-12b-pt"), GEN_BACKEND="vllm", PHASE="all")
check("vllm + all + gen stages needs isolation", NS["needs_isolation"](cfgO))
check("hf backend never isolates", not NS["needs_isolation"](replace(cfgO, GEN_BACKEND="hf")))
check("analysis-only STAGES run in-process even with vllm",
      not NS["needs_isolation"](replace(cfgO, STAGES=("grade", "entropy", "stats"))))
check("a gen_main child never orchestrates", not NS["needs_isolation"](replace(cfgO, PHASE="gen_main")))
NS["orchestrate_isolated"](cfgO)
check("orchestration: data, per-model pilot->band->main, per-model extract, analysis; engines never share a process with NLI",
      order == [("data", ()),
                ("gen_pilot", ("qwen3.5-0.8b",)), ("band", ("qwen3.5-0.8b",)), ("gen_main", ("qwen3.5-0.8b",)),
                ("gen_pilot", ("gemma4-12b-pt",)), ("band", ("gemma4-12b-pt",)), ("gen_main", ("gemma4-12b-pt",)),
                ("extract", ("qwen3.5-0.8b",)), ("extract", ("gemma4-12b-pt",)),
                ("analysis", ())], order)
NS["IS_CHILD"] = True
try:
    NS["orchestrate_isolated"](cfgO); bad = False
except RuntimeError:
    bad = True
check("a child process refuses to orchestrate", bad)
NS["IS_CHILD"] = False

# engine construction + guards
NS["PATHS"] = {"hf_cache": Path("/cache")}
NS["_VLLM_ENGINE_CREATED"] = False
NS["AutoTokenizer"] = types.SimpleNamespace(from_pretrained=lambda *a, **k: QWEN)
cfgE = replace(Config(), SEED=7, VLLM_GPU_MEM_UTIL=0.85, VLLM_MAX_MODEL_LEN=12288)
lm = NS["load_vllm_model"]("qwen3.5-0.8b", cfgE)
kw = FakeLLM.last_kwargs
check("engine kwargs", kw["model"] == "Qwen/Qwen3.5-0.8B" and kw["dtype"] == "bfloat16" and kw["seed"] == 7
      and kw["logprobs_mode"] == "raw_logprobs" and kw["limit_mm_per_prompt"] == {"image": 0, "video": 0}
      and kw["gpu_memory_utilization"] == 0.85 and kw["max_model_len"] == 12288
      and kw["max_num_seqs"] == 256   # vLLM default 1024 exceeded Qwen3.5-27B's Mamba cache on Molab
      and kw["enable_prefix_caching"] is True and kw["download_dir"].replace("\\", "/") == "/cache/hub", kw)
check("loaded spec carries resolved close id and stop ids",
      lm.spec["reasoning_close_token_id"] == Q_CLOSE and Q_EOT in lm.spec["eot_ids"])
check("module flag set once an engine exists", NS["_VLLM_ENGINE_CREATED"] is True)
try:
    NS["load_model"]("qwen3.5-0.8b", cfgE, backend="hf"); bad = False
except RuntimeError as e:
    bad = "vLLM engine" in str(e)
check("loading an HF model after a vLLM engine raises", bad)
try:
    NS["build_vllm_engine"](MODEL_SPECS["qwen3.5-0.8b"], cfgE); bad = False
except RuntimeError:
    bad = True
check("a second engine in one process raises", bad)
check("NLI grader load is guarded", "assert_no_vllm_engine(\"the NLI grader\")" in SRC)
check("vllm is only imported lazily", not re.search(r"^(import vllm|from vllm)", SRC, re.M))

# answer caps and context length (CoT answer cap = thinking budget; PLAN_v4 §3.4)
print("N. answer caps and VLLM_MAX_MODEL_LEN")
check("C2-C4 answer cap is 4096", all(TIER_SPECS[t]["max_new_tokens"] == 4096 for t in ("C2", "C3", "C4")))
check("R1-R3 answer cap stays 32", all(TIER_SPECS[t]["max_new_tokens"] == 32 for t in ("R1", "R2", "R3")))
cd = Config()
need = NS["PROMPT_TOKEN_ALLOWANCE"] + cd.MAX_THINKING_TOKENS + max(t["max_new_tokens"] for t in TIER_SPECS.values())
check("VLLM_MAX_MODEL_LEN covers prompt allowance + thinking + largest cap", cd.VLLM_MAX_MODEL_LEN >= need,
      (cd.VLLM_MAX_MODEL_LEN, need))
try:
    replace(Config(), VLLM_MAX_MODEL_LEN=8192); bad = False
except ValueError:
    bad = True
check("Config rejects a VLLM_MAX_MODEL_LEN too small for thinking-on", bad)
check("hf backend skips the context-length check", replace(Config(), GEN_BACKEND="hf", VLLM_MAX_MODEL_LEN=4096).GEN_BACKEND == "hf")
try:
    NS["vllm_generate"](lmq, [[1] * 4000], [1], 4096, 1, "on", False, cd); bad = False
except ValueError as e:
    bad = "VLLM_MAX_MODEL_LEN" in str(e)
check("vllm_generate fails fast when prompt + generation exceeds max_model_len", bad)

print()
if fails:
    print("FAILED:", ", ".join(fails))
    sys.exit(1)
print("test_vllm_backend: all checks passed")
