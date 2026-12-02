"""Base / PT stop rule (PLAN_v4 3.4): stop strings at the next few-shot \"Question:\" block.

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
        "auto_batch_size", "json_read", "json_write", "BASE_STOP_STRINGS", "trim_at_stop"}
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


class StraddleTok(FakeTok):
    """FakeTok plus one merged token (id 5000 = two newlines) that straddles the stop boundary."""
    def decode(self, ids, skip_special_tokens=False):
        return "".join("\n\n" if i == 5000 else FakeTok.decode(self, [i], skip_special_tokens) for i in ids)


TOK = StraddleTok(GEMMA.special, "<bos>", 1, 0)
enc = lambda s: [int(x) for x in TOK(s, add_special_tokens=False)["input_ids"]]
BASE_STOP_STRINGS, trim = NS["BASE_STOP_STRINGS"], NS["trim_at_stop"]

print("1. constant and few-shot layout")
check("BASE_STOP_STRINGS is ('\\nQuestion:',)", BASE_STOP_STRINGS == ("\nQuestion:",))
spec_pt = MODEL_SPECS["gemma4-12b-pt"]
pr = NS["build_prompt"]("SAMPLE", "Who?", next(iter(TIER_SPECS.values())), spec_pt, None, CFG, "off")
check("few-shot blocks are separated so the next block starts with newline + Question:",
      "\n\nQuestion:" in pr and pr.rstrip().rsplit("Question:", 1)[1].strip() == "Who?")
pool = NS["FEWSHOT_POOL"]
check("no few-shot answer block contains a stop string",
      all(s not in a for v in pool.values() for _, a in v for s in BASE_STOP_STRINGS))

print("2. trim_at_stop")
GOOD = enc("ANSWER: Paris\nCONFIDENCE: 90")
tail = enc("\nQuestion: next?\nANSWER: x")
ids = GOOD + tail
lps = [-0.1 * (k + 1) for k in range(len(ids))]
t_ids, t_lps, hit = trim(TOK, ids, lps=lps)
check("stop found, ids cut at the stop start", hit and t_ids == GOOD, TOK.decode(t_ids))
check("lps cut identically", t_lps == lps[:len(GOOD)] and len(t_lps) == len(t_ids))
check("stop string and later text absent", "Question" not in TOK.decode(t_ids))
n_ids, n_lps, hit = trim(TOK, GOOD, lps=lps[:len(GOOD)])
check("no stop: untouched, hit False", not hit and n_ids == GOOD and n_lps == lps[:len(GOOD)])
st = enc("ANSWER: A\nCONFIDENCE: 5") + [5000] + enc("Question: more")
t2, _, hit = trim(TOK, st)
check("straddling double-newline token dropped whole, nothing after kept",
      hit and "Question" not in TOK.decode(t2) and TOK.decode(t2).endswith("5"), TOK.decode(t2))
t3, _, hit = trim(TOK, enc("\nQuestion: only"))
check("stop at position 0 gives empty output", hit and t3 == [])

print("3. vllm_generate")


def make_lm(key, tok=TOK):
    spec = NS["resolve_token_ids"](tok, MODEL_SPECS[key])
    return types.SimpleNamespace(name=key, tokenizer=tok, spec=spec, engine=FakeLLM(), backend="vllm", model=None)


lm = make_lm("gemma4-12b-pt")
# vLLM keeps the ids that completed the stop string; finish_reason is "stop"
lm.engine.script = lambda p, sp, n: [(ids, "stop")] * sp.n
r = vg(lm, [[5, 6, 7]], [11], 64, 2, "off", True, CFG)[0]
sp0 = lm.engine.calls[0]["params"][0]
check("PT: stop strings passed, include_stop_str_in_output False",
      sp0.get("stop") == ["\nQuestion:"] and sp0.get("include_stop_str_in_output") is False, sp0)
check("PT: gen_ids trimmed, lps aligned", all(c["gen_ids"] == GOOD and len(c["lps"]) == len(GOOD) for c in r))
check("PT: finish stop, answer_truncated False",
      all(c["finish_reason"] == "stop" and not c["answer_truncated"] for c in r))
check("PT: visible span covers the whole trimmed output",
      NS["visible_answer_span"](r[0]["gen_ids"], lm.spec, "off", lm.spec["eot_ids"]) == (0, len(GOOD)))
check("PT: mean visible logprob over trimmed ids only",
      abs(NS["mean_visible_logprob"](r[0]["lps"], r[0]["gen_ids"], lm.spec, "off", lm.spec["eot_ids"])
          - np.mean([_lp(t, k) for k, t in enumerate(GOOD)])) < 1e-12)
lm.engine.script = lambda p, sp, n: [(GOOD, "length")] * sp.n
r = vg(lm, [[5, 6, 7]], [11], 64, 1, "off", False, CFG)[0][0]
check("PT: hitting the cap before any stop is still answer_truncated",
      r["answer_truncated"] and r["gen_ids"] == GOOD)

for key, tk in (("gemma4-12b-it", TOK), ("qwen3.5-0.8b", QWEN)):
    lmc = make_lm(key, tk)
    lmc.engine.script = lambda p, sp, n: [(ids, "stop")] * sp.n
    rc = vg(lmc, [[5, 6, 7]], [11], 64, 1, "off", False, CFG)[0][0]
    spc = lmc.engine.calls[0]["params"][0]
    check(f"chat {key}: no stop strings, ids untouched",
          "stop" not in spc and "include_stop_str_in_output" not in spc and rc["gen_ids"] == ids)

print("4. parse_response on trimmed text")
text = TOK.decode(t_ids)
p = NS["parse_response"]("A", text, fewshot=True, cfg=CFG)
check("ANSWER and CONFIDENCE extracted from trimmed PT text",
      p["parse_ok"] and p["answer"] == "Paris" and abs(p["confidence"] - 0.9) < 1e-9, p)

print()
if fails:
    print("FAILED:", ", ".join(fails))
    sys.exit(1)
print("test_base_stop: all checks passed")
