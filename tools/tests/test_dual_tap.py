"""Reasoning extension Phase 3b - dual-tap extraction (pre_think / post_think),
decoder resolution for the VLM checkpoints, per-tap probing, guards, Gate 5 check 1.

CPU only, no weights: tiny causal nn.Module fakes that mimic the nested VLM layout
(`model.model.language_model.{embed_tokens,layers}` + a dummy `visual` tower +
`lm_head`) and a fake tokenizer carrying the real special-token strings and ids
for Qwen3.5 (<think>=248068, </think>=248069, <|im_start|>/<|im_end|>=248045/248046)
and Gemma 4 (<|channel>=100, <channel|>=101, <|turn>=105, <turn|>=106).
"""
import ast, hashlib, json, math, os, re, sys, tempfile, time, types
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import numpy as np, pandas as pd, scipy.stats as sps, torch, torch.nn as nn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
SRC = (ROOT / "confidence_pipeline.py").read_text(encoding="utf-8")
tree = ast.parse(SRC)


def line_of(marker):
    return SRC[:SRC.index(marker)].count("\n") + 1


TMP = Path(tempfile.mkdtemp(prefix="dualtap_"))
for d in ("acts", "derived", "raw", "data", "meta"):
    (TMP / d).mkdir(exist_ok=True)


class _Log:
    def __init__(s): s.events = []
    def log(s, ev, **kw): s.events.append((ev, kw))


LOG = _Log()
NS: dict[str, Any] = dict(
    re=re, json=json, hashlib=hashlib, os=os, sys=sys, Path=Path, Any=Any, Callable=Callable,
    Sequence=Sequence, Iterable=Iterable, dataclass=dataclass, field=field, asdict=asdict, replace=replace,
    np=np, pd=pd, sps=sps, torch=torch, Counter=Counter, defaultdict=defaultdict, time=time,
    tqdm=lambda x=None, **k: x, HAS_MATH_VERIFY=False, LOG=LOG,
    TfidfVectorizer=TfidfVectorizer, LogisticRegression=LogisticRegression, roc_auc_score=roc_auc_score,
    make_pipeline=make_pipeline, StandardScaler=StandardScaler,
    PATHS={k: TMP / k for k in ("acts", "derived", "raw", "data", "meta")},
    free_cuda=lambda: None, __file__=str(ROOT / "confidence_pipeline.py"))

RANGES = [(line_of("# CELL 2 "), line_of("# CELL 4 ")), (line_of("# CELL 6 "), line_of("# CELL 8 "))]
WANT = {
    "json_read", "json_write", "jsonl_read", "cell_id", "raw_path", "_first",
    "percentile_layers", "_transformer_base", "last_prompt_index", "ActivationTap", "prefill_capture",
    "finiteness_stats", "TAPS", "LAYER_TYPE_NAMES", "model_layer_types", "percentile_layer_types",
    "tap_positions", "extract_taps", "LoadedModel", "resolve_token_ids", "close_token_id",
    "open_token_id", "stop_ids_for", "prompt_token_ids", "acts_path", "tap_shard_complete",
    "save_tap_shard", "stage_extract", "load_activations", "gate3_key", "_sweep_keys",
    "default_probe_view", "pct_unanimous_table", "probe_labels", "class_balance_guard",
    "trace_baseline_auroc", "sample0_traces", "fit_probe", "select_probe_C", "safe_auroc", "stage_probe",
    "check_pre_think_identity", "stage_gate5_identity", "gate3_verdict", "gate3_filter_sweep",
    "test_h4_depth", "onset_rows", "bootstrap_diff_ci", "spearman_with_ci", "internal_scores",
    "modes_of", "mode_view", "mode_suffix", "run_per_mode_sweep",
}
for node in tree.body:
    in_range = any(lo <= node.lineno < hi for lo, hi in RANGES)
    nm = getattr(node, "name", None)
    if nm is None and isinstance(node, (ast.Assign, ast.AnnAssign)):
        t = node.targets[0] if isinstance(node, ast.Assign) else node.target
        nm = getattr(t, "id", None)
    if isinstance(node, (ast.Assign, ast.AnnAssign, ast.FunctionDef, ast.ClassDef)) and (in_range or nm in WANT):
        try:
            exec(compile(ast.Module([node], []), "<x>", "exec"), NS)
        except Exception as e:                                   # noqa: BLE001
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                raise AssertionError(f"could not load {nm}: {e}")
missing = [n for n in WANT if n not in NS]
assert not missing, f"not found in pipeline: {missing}"

fails: list[str] = []


def check(name, cond, detail=""):
    if cond:
        print(f"  ok  {name}")
    else:
        fails.append(name)
        print(f"  FAIL {name} {detail}")


def raises(exc, fn, *a, **k):
    try:
        fn(*a, **k)
    except exc:
        return True
    except Exception as e:                                       # noqa: BLE001
        print("     (raised", type(e).__name__, e, ")")
        return False
    return False


MODEL_SPECS, TIER_SPECS, Config = NS["MODEL_SPECS"], NS["TIER_SPECS"], NS["Config"]
PCTS5 = (0, 25, 50, 75, 100)


# ------------------------------------------------------------- fake tokenizer
class FakeTok:
    def __init__(self, special, bos, eos_id, pad_id, family):
        self.special, self.bos, self.eos_token_id, self.pad_token_id = dict(special), bos, eos_id, pad_id
        self.unk_token_id = None
        self.family = family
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

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, **kw):
        think = bool(kw.get("enable_thinking"))
        if self.family == "qwen":
            s = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in msgs)
            return s + "<|im_start|>assistant\n" + ("<think>\n" if think else "<think>\n\n</think>\n\n")
        s = "<bos>" + "<|turn>system\n" + ("<|think|>" if think else "") + msgs[0]["content"] + "<turn|>\n"
        s += "".join(f"<|turn>{m['role']}\n{m['content']}<turn|>\n" for m in msgs[1:])
        return s + "<|turn>model\n" + ("" if think else "<|channel>thought\n<channel|>")


QWEN = FakeTok({"<think>": 248068, "</think>": 248069, "<|im_end|>": 248046, "<|im_start|>": 248045,
                "<|endoftext|>": 248044}, None, 248046, 248044, "qwen")
GEMMA = FakeTok({"<bos>": 2, "<eos>": 1, "<pad>": 0, "<|channel>": 100, "<channel|>": 101,
                 "<turn|>": 106, "<|turn>": 105, "<|think|>": 98}, "<bos>", 1, 0, "gemma")
Q_THINK, Q_CLOSE, Q_START, Q_END = 248068, 248069, 248045, 248046
G_OPEN, G_CLOSE, G_TURN, G_TURNEND, G_THINKTOK = 100, 101, 105, 106, 98
NL = 198


# ------------------------------------------------------------------ fake VLM
H = 16


class Blk(nn.Module):
    """Causal single-head attention (honours the key mask) + MLP. Output is a tuple
    (Qwen-style) or a bare tensor (Gemma-style) - the tap must cope with both."""

    def __init__(self, tuple_out):
        super().__init__()
        self.q, self.k, self.v, self.o = (nn.Linear(H, H) for _ in range(4))
        self.mlp = nn.Sequential(nn.Linear(H, H), nn.Tanh(), nn.Linear(H, H))
        self.tuple_out = tuple_out

    def forward(self, x, key_mask=None):
        B, T, _ = x.shape
        sc = self.q(x) @ self.k(x).transpose(-1, -2) / math.sqrt(H)
        allow = torch.tril(torch.ones(T, T, dtype=torch.bool))[None]
        if key_mask is not None:
            allow = allow & key_mask[:, None, :].bool()
        h = x + self.o(torch.softmax(sc.masked_fill(~allow, -1e9), -1) @ self.v(x))
        h = h + self.mlp(h)
        return (h,) if self.tuple_out else h


class Decoder(nn.Module):
    def __init__(self, vocab, n_layers, tuple_out):
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, H)
        self.pos = nn.Embedding(512, H)                      # absolute positions: padding must not move them
        self.layers = nn.ModuleList(Blk(tuple_out) for _ in range(n_layers))

    def forward(self, input_ids=None, attention_mask=None, use_cache=False, output_hidden_states=False, **kw):
        h = self.embed_tokens(input_ids)
        hs = [h]
        h = h + self.pos(torch.arange(input_ids.shape[1]))[None]
        for b in self.layers:
            out = b(h, key_mask=attention_mask)
            h = out[0] if isinstance(out, tuple) else out
            hs.append(h)
        return types.SimpleNamespace(last_hidden_state=h, hidden_states=hs if output_hidden_states else None)


class Inner(nn.Module):
    def __init__(self, vocab, n_layers, tuple_out):
        super().__init__()
        self.language_model = Decoder(vocab, n_layers, tuple_out)
        self.visual = nn.Linear(H, H)


class FakeVLM(nn.Module):
    n_layers = 4
    layer_types = None

    def __init__(self, vocab, tuple_out):
        super().__init__()
        self.model = Inner(vocab, self.n_layers, tuple_out)
        self.lm_head = nn.Linear(H, vocab)
        self.config = types.SimpleNamespace(text_config=types.SimpleNamespace(layer_types=self.layer_types))
        self.config.get_text_config = lambda: self.config.text_config
        self.calls = {"lm_head": 0, "visual": 0}
        self.lm_head.register_forward_hook(lambda *a: self.calls.__setitem__("lm_head", self.calls["lm_head"] + 1))
        self.model.visual.register_forward_hook(lambda *a: self.calls.__setitem__("visual", self.calls["visual"] + 1))


def make_fake(cls_name, vocab, tuple_out, layer_types):
    cls = type(cls_name, (FakeVLM,), {"layer_types": layer_types})
    torch.manual_seed(7)
    return cls(vocab, tuple_out).eval()


QWEN_LT = ["linear_attention", "linear_attention", "linear_attention", "full_attention"]
GEMMA_LT = ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"]


def spec_for(key, tok):
    sp = {**MODEL_SPECS[key], "layers": 4, "hidden": H}
    return NS["resolve_token_ids"](tok, sp)


def make_lm(key, cls_name, tok, vocab, tuple_out, lt):
    model = make_fake(cls_name, vocab, tuple_out, lt)
    return NS["LoadedModel"](key, model, tok, spec_for(key, tok)), model


# =============================================================== 1. decoder resolution
print("1. _transformer_base on the VLM layouts")
for cls_name, key, tok, vocab, tup, lt in [
        ("Qwen3_5ForConditionalGeneration", "qwen3.5-0.8b", QWEN, 248100, True, QWEN_LT),
        ("Gemma4ForConditionalGeneration", "gemma4-31b-it", GEMMA, 1300, False, GEMMA_LT),
        ("Gemma4UnifiedForConditionalGeneration", "gemma4-12b-it", GEMMA, 1300, False, GEMMA_LT)]:
    lm, model = make_lm(key, cls_name, tok, vocab, tup, lt)
    body = model.model.language_model
    check(f"{cls_name}: decoder_attr resolves model.model.language_model",
          NS["_transformer_base"](model, lm.spec) is body and lm.spec["decoder_attr"] == "model.language_model")
    check(f"{cls_name}: heuristic (no spec) finds the same module", NS["_transformer_base"](model) is body)
    tap = NS["ActivationTap"](lm, PCTS5)
    ids = torch.randint(3, 90, (3, 7))
    mask = torch.ones_like(ids)
    NS["prefill_capture"](lm, {"input_ids": ids, "attention_mask": mask}, tap,
                          positions=torch.tensor([[1, 3], [2, 4], [5, 6]]))
    tap.close()
    check(f"{cls_name}: LM head and vision tower never run", model.calls == {"lm_head": 0, "visual": 0}, model.calls)
bad = nn.Module()
bad.foo = Decoder(50, 2, True)
check("unknown layout raises RuntimeError (no guessing)", raises(RuntimeError, NS["_transformer_base"], bad))
check("decoder_attr that misses raises", raises(RuntimeError, NS["_transformer_base"], model,
                                                {"decoder_attr": "model.nope"}))
check("decoder_attr that lands on a non-decoder raises", raises(RuntimeError, NS["_transformer_base"], model,
                                                                {"decoder_attr": "model.visual"}))
lm_stale, model_stale = make_lm("gemma4-12b-it", "Gemma4UnifiedForConditionalGeneration", GEMMA, 1300, False, GEMMA_LT)
lm_stale.spec = {**lm_stale.spec, "layers": 5}
check("layer-count check still raises on a stale spec", raises(RuntimeError, NS["ActivationTap"], lm_stale, PCTS5))
check("only real mapped specs have decoder_attr (all 10)",
      all(v.get("decoder_attr") == "model.language_model" for v in MODEL_SPECS.values()))

# =============================================================== 2. tap_positions
print("2. tap_positions")
tp = NS["tap_positions"]
qs, qc = spec_for("qwen3.5-0.8b", QWEN), None
check("resolved ids: Qwen open/close/turn", (qs["reasoning_open_token_id"], qs["reasoning_close_token_id"],
                                              qs["turn_start_id"]) == (Q_THINK, Q_CLOSE, Q_START), qs)
gs = spec_for("gemma4-12b-it", GEMMA)
check("resolved ids: Gemma open/close/turn", (gs["reasoning_open_token_id"], gs["reasoning_close_token_id"],
                                               gs["turn_start_id"]) == (G_OPEN, G_CLOSE, G_TURN), gs)
ps = spec_for("gemma4-12b-pt", GEMMA)
check("PT spec has no reasoning ids", ps["reasoning_open_token_id"] is None and ps["reasoning_close_token_id"] is None)

# Qwen: earlier assistant turn contains <think> (must be ignored); same prefix for on / off
hist = [Q_START, 10, 11, Q_END, NL, Q_START, 20, 21, Q_END, NL, Q_START, 30, NL]      # ... assistant \n
q_on_p = hist + [Q_THINK, NL]
q_off_p = hist + [Q_THINK, NL, NL, Q_CLOSE, NL, NL]
qgen = [40, 41, Q_CLOSE, 50, 51, Q_END]
a = tp(q_on_p, qgen, qs, "on", Q_THINK, Q_CLOSE)
b = tp(q_off_p, [50, 51, Q_END], qs, "off", Q_THINK, Q_CLOSE)
check("Qwen on: pre = token before <think>; post = close in generation",
      a == {"pre_think": len(hist) - 1, "post_think": len(q_on_p) + 2, "seq_len": len(q_on_p) + 3}, a)
check("Qwen off: SAME pre index as on (byte-identical prefix); post = prefilled close",
      b["pre_think"] == a["pre_think"] and b["post_think"] == len(q_off_p) - 3 and b["seq_len"] == len(q_off_p), b)
stale = [Q_START, Q_THINK, 5, Q_END, NL] + [Q_START, 30, NL]
check("an open token BEFORE the last turn header is ignored -> last prompt token",
      tp(stale, [], qs, "on", Q_THINK, Q_CLOSE)["pre_think"] == len(stale) - 1)
# forced close: the pipeline-inserted close is just a close id in gen_ids0
f = tp(q_on_p, [40, 41, 42, Q_CLOSE, 60, Q_END], qs, "on", Q_THINK, Q_CLOSE)
check("forced-close row: post_think = the inserted close", f["post_think"] == len(q_on_p) + 3, f)
check("a second close later in the generation is ignored (FIRST close)",
      tp(q_on_p, [40, Q_CLOSE, 9, Q_CLOSE, Q_END], qs, "on", Q_THINK, Q_CLOSE)["post_think"] == len(q_on_p) + 1)
n = tp(q_on_p, [40, 41, 42], qs, "on", Q_THINK, Q_CLOSE)
check("no close in the generation -> post_think None, prefill the prompt only",
      n["post_think"] is None and n["seq_len"] == len(q_on_p) and n["pre_think"] == len(hist) - 1, n)
u = tp(q_off_p, [Q_THINK, 5, Q_CLOSE, 6, Q_END], qs, "off", Q_THINK, Q_CLOSE, unexpected_thought_block=True)
check("unexpected thought block in off mode -> post_think None", u["post_think"] is None and u["seq_len"] == len(q_off_p))

# Gemma
gh = [2, G_TURN, 10, G_TURNEND, NL, G_TURN, 20, 21, G_TURNEND, NL, G_TURN, 30, NL]
g_on_p = [2, G_TURN, 10, G_THINKTOK, 11, G_TURNEND, NL] + gh[5:]
g_off_p = gh + [G_OPEN, 31, NL, G_CLOSE]
ggen = [G_OPEN, 31, NL, 60, 61, G_CLOSE, 70, G_TURNEND]
a = tp(g_on_p, ggen, gs, "on", G_OPEN, G_CLOSE)
check("Gemma on: pre = last prompt token; post = close in generation",
      a == {"pre_think": len(g_on_p) - 1, "post_think": len(g_on_p) + 5, "seq_len": len(g_on_p) + 6}, a)
b = tp(g_off_p, [70, G_TURNEND], gs, "off", G_OPEN, G_CLOSE)
check("Gemma off: pre = token before the prefilled <|channel>; post = the prefilled close",
      b == {"pre_think": len(gh) - 1, "post_think": len(g_off_p) - 1, "seq_len": len(g_off_p)}, b)
check("Gemma off with an unexpected block -> post None",
      tp(g_off_p, [G_OPEN, 5, G_CLOSE, 7], gs, "off", G_OPEN, G_CLOSE, True)["post_think"] is None)
p = tp(g_on_p, [5, 6, 7], ps, "off", None, None)
check("PT: pre = last prompt token, no post", p == {"pre_think": len(g_on_p) - 1, "post_think": None, "seq_len": len(g_on_p)}, p)

# =============================================================== 3. extraction == manual forward
print("3. extracted vectors == hidden states at those positions (right padding, mixed lengths)")
cfgX = replace(Config(), PERCENTILES=tuple(range(0, 101, 5)))
check("default PERCENTILES is the 21-tap grid", len(Config().PERCENTILES) == 21)


def manual(model, ids, positions, pcts, n_layers=4):
    with torch.no_grad():
        out = model.model.language_model(input_ids=torch.tensor([ids]), attention_mask=torch.ones(1, len(ids), dtype=torch.long),
                                         output_hidden_states=True)
    pm = NS["percentile_layers"](n_layers, pcts)
    return {pct: np.stack([out.hidden_states[idx][0, p].numpy() for p in positions]) for pct, idx in pm.items()}


def rows_for(spec, mode, kind):
    rows = []
    for i in range(6):
        if kind == "qwen":
            body = [10 + i, 11, 12 + i, 13] * (1 + i % 3)
            pr = [Q_START, 5] + body + [Q_END, NL, Q_START, 30, NL] + ([Q_THINK, NL] if mode == "on" else [Q_THINK, NL, NL, Q_CLOSE, NL, NL])
            gen = [40 + k for k in range(2 + i * 2)] + [Q_CLOSE, 70, Q_END] if i != 4 else [41, 42, 43]
        else:
            body = [10 + i, 11, 12 + i, 13] * (1 + i % 3)
            pr = [2, G_TURN, 5] + body + [G_TURNEND, NL, G_TURN, 30, NL] + ([] if mode == "on" else [G_OPEN, 31, NL, G_CLOSE])
            gen = [G_OPEN, 31, NL] + [40 + k for k in range(2 + i * 2)] + [G_CLOSE, 70, G_TURNEND] if i != 4 else [G_OPEN, 41, 42]
        rows.append(dict(qid=f"q{i}", prompt_ids=pr, gen_ids0=gen, unexpected_thought_block=False))
    return rows


for kind, cls_name, key, tok, vocab, tup, lt in [
        ("qwen", "Qwen3_5ForConditionalGeneration", "qwen3.5-0.8b", QWEN, 248100, True, QWEN_LT),
        ("gemma", "Gemma4UnifiedForConditionalGeneration", "gemma4-12b-it", GEMMA, 1300, False, GEMMA_LT)]:
    lm, model = make_lm(key, cls_name, tok, vocab, tup, lt)
    for mode in ("on", "off"):
        rows = rows_for(lm.spec, mode, kind)
        res_one = NS["extract_taps"](lm, rows, mode, replace(cfgX, EXTRACT_BATCH_TOKENS=10**6))      # one big padded batch
        res_many = NS["extract_taps"](lm, rows, mode, replace(cfgX, EXTRACT_BATCH_TOKENS=40))        # many small batches
        ok_pre = ok_post = ok_same = True
        n_post = 0
        for r in rows:
            full = list(r["prompt_ids"]) + list(r["gen_ids0"])
            pos = res_one[r["qid"]]["positions"]
            ref_pre = manual(model, full[: pos["seq_len"]], [pos["pre_think"]], cfgX.PERCENTILES)
            for pct in cfgX.PERCENTILES:
                ok_pre &= bool(np.allclose(res_one[r["qid"]]["pre_think"][pct], ref_pre[pct][0], atol=1e-5))
                ok_same &= bool(np.allclose(res_one[r["qid"]]["pre_think"][pct], res_many[r["qid"]]["pre_think"][pct], atol=1e-5))
            if pos["post_think"] is None:
                ok_post &= res_one[r["qid"]]["post_think"] is None
            else:
                n_post += 1
                ref_post = manual(model, full[: pos["seq_len"]], [pos["post_think"]], cfgX.PERCENTILES)
                ok_post &= full[pos["post_think"]] == lm.spec["reasoning_close_token_id"]
                for pct in cfgX.PERCENTILES:
                    ok_post &= bool(np.allclose(res_one[r["qid"]]["post_think"][pct], ref_post[pct][0], atol=1e-5))
        check(f"{kind}/{mode}: pre_think vectors match a manual forward at every percentile", ok_pre)
        check(f"{kind}/{mode}: post_think vectors match (and sit on the close token); None rows stay None", ok_post,
              f"n_post={n_post}")
        check(f"{kind}/{mode}: batch composition / padding length does not change the vectors", ok_same)
        check(f"{kind}/{mode}: 21 percentiles x hidden captured, float32",
              len(res_one["q0"]["pre_think"]) == 21 and res_one["q0"]["pre_think"][0].dtype == np.float32
              and res_one["q0"]["pre_think"][0].shape == (H,))
    check(f"{kind}: extraction never ran the LM head or the vision tower", model.calls == {"lm_head": 0, "visual": 0})
    check(f"{kind}: row q4 (no close in the generation, on) has no post_think",
          NS["extract_taps"](lm, rows_for(lm.spec, "on", kind)[4:5], "on", cfgX)["q4"]["post_think"] is None)

# over-length -> RuntimeError naming qid + model, never a truncation
lm, model = make_lm("qwen3.5-0.8b", "Qwen3_5ForConditionalGeneration", QWEN, 248100, True, QWEN_LT)
rows = rows_for(lm.spec, "on", "qwen")
try:
    NS["extract_taps"](lm, rows, "on", replace(cfgX, EXTRACT_MAX_LEN=30))
    check("over-length sequence raises", False)
except RuntimeError as e:
    check("over-length sequence raises RuntimeError naming qid and model",
          "qwen3.5-0.8b" in str(e) and re.search(r"qid q\d", str(e)) is not None and "truncat" in str(e), str(e))
check("EXTRACT_MAX_LEN default is 8192", Config().EXTRACT_MAX_LEN == 8192)
check("no truncation=True left on the extraction / HF generation paths",
      "truncation=True, max_length=1536" not in SRC and "HF_GEN_MAX_PROMPT" in SRC)
check("right padding is enforced for explicit positions",
      raises(RuntimeError, NS["ActivationTap"](lm, PCTS5).arm, torch.tensor([[0, 1, 1]]), torch.tensor([[1]])))
tap_l = NS["ActivationTap"](lm, (0,))
ids = torch.tensor([[0, 0, 5, 6, 7], [0, 8, 9, 10, 11]])
mk = torch.tensor([[0, 0, 1, 1, 1], [0, 1, 1, 1, 1]])
a_left = NS["prefill_capture"](lm, {"input_ids": ids, "attention_mask": mk}, tap_l)
check("legacy last-prompt-token capture still works (left padding) and is [batch, hidden]", a_left[0].shape == (2, H))
tap_l.close()

# =============================================================== 4. layer types
print("4. layer_types per percentile")
ql = NS["percentile_layer_types"](spec_for("qwen3.5-0.8b", QWEN), QWEN_LT, PCTS5)
check("Qwen-like: embedding / linear / full", ql == {0: "embedding", 25: "linear", 50: "linear", 75: "linear", 100: "full"}, ql)
gl = NS["percentile_layer_types"](spec_for("gemma4-12b-it", GEMMA), GEMMA_LT, PCTS5)
check("Gemma-like: embedding / sliding / global", gl == {0: "embedding", 25: "sliding", 50: "sliding", 75: "sliding", 100: "global"}, gl)
m_q, _ = make_lm("qwen3.5-0.8b", "Qwen3_5ForConditionalGeneration", QWEN, 248100, True, QWEN_LT)
check("model_layer_types reads text_config.layer_types", NS["model_layer_types"](m_q.model) == QWEN_LT)
real = MODEL_SPECS["qwen3.5-0.8b"]
rl = NS["percentile_layer_types"](real, (["linear_attention"] * 3 + ["full_attention"]) * 6, (0, 100))
check("24-layer Qwen pattern: p100 is the final (full) block", rl == {0: "embedding", 100: "full"}, rl)

# =============================================================== 5. labels
print("5. label routing per tap, pct_unanimous, class-balance guard")
rng = np.random.default_rng(3)
Q = [f"x{i}" for i in range(40)]
split_of = {q: ("train" if i < 24 else "calibration" if i < 32 else "test") for i, q in enumerate(Q)}
g_rows = []
for i, q in enumerate(Q):
    n_ok = [0, 3, 4, 5, 6, 10][i % 6]
    for k in range(10):
        g_rows.append(dict(model="m", tier="R1", thinking_mode="on", qid=q, variant="SAMPLE", sample_idx=k,
                           correct=int(k < n_ok), source="own"))
    g_rows.append(dict(model="m", tier="R1", thinking_mode="on", qid=q, variant="EXTRACT", sample_idx=0,
                       correct=int(i % 3 == 0), source="sample0"))
    g_rows.append(dict(model="m", tier="R1", thinking_mode="on", qid=q, variant="EXTRACT", sample_idx=0,
                       correct=1, source="own"))                     # legacy EXTRACT row must be ignored
    g_rows.append(dict(model="m", tier="R1", thinking_mode="off", qid=q, variant="SAMPLE", sample_idx=0,
                       correct=0, source="own"))
graded = pd.DataFrame(g_rows)
ent_rows = []
for i, q in enumerate(Q):
    ncl = 1 if i % 5 < 3 else 3                                      # 60% unanimous
    ent_rows.append(dict(model="m", tier="R1", thinking_mode="on", qid=q, n_clusters=ncl,
                         confidence_behavioral=1.0 if ncl == 1 else 0.4 + 0.01 * i, low_valid=False))
    ent_rows.append(dict(model="m", tier="R1", thinking_mode="off", qid=q, n_clusters=2,
                         confidence_behavioral=0.5, low_valid=False))
entropy = pd.DataFrame(ent_rows)
cfgL = Config()
pl = NS["probe_labels"]
y, mk = pl("m", "R1", Q, graded, entropy, cfgL, split_of=split_of, thinking_mode="on", label="sample_majority_correct")
want = np.array([[0, 3, 4, 5, 6, 10][i % 6] / 10 >= 0.5 for i in range(40)])
check("sample_majority_correct = >= 0.5 of the N samples correct", mk.all() and (y == want).all(), y.tolist())
y, mk = pl("m", "R1", Q, graded, entropy, cfgL, split_of=split_of, thinking_mode="on", label="trace_correct")
check("trace_correct = the graded sample[0] EXTRACT row (legacy 'own' EXTRACT ignored)",
      mk.all() and (y == np.array([int(i % 3 == 0) for i in range(40)])).all())
y, mk = pl("m", "R1", Q, graded, entropy, cfgL, split_of=split_of, thinking_mode="on", label="entropy")
check("entropy label on a >50%-unanimous cell = unanimous vs not (median == max)",
      (y == np.array([int(i % 5 < 3) for i in range(40)])).all())
y, mk = pl("m", "R1", Q, graded, entropy, cfgL, split_of=split_of, thinking_mode="off", label="sample_majority_correct")
check("labels are filtered by thinking_mode", mk.all() and y.sum() == 0)
y, mk = pl("m", "R1", Q + ["zz"], graded, entropy, cfgL, split_of=split_of, thinking_mode="on", label="trace_correct")
check("an item with no graded row is masked out, not labelled 0", not mk[-1] and mk[:-1].all())
check("unknown label raises", raises(ValueError, pl, "m", "R1", Q, graded, entropy, cfgL, label="nope"))
y0, _ = pl("m", "R1", Q, graded, entropy, cfgL, split_of=split_of, thinking_mode="on")
y1, _ = pl("m", "R1", Q, graded, entropy, cfgL, split_of=split_of, thinking_mode="on", label="entropy")
check("label=None keeps the legacy PROBE_LABEL behaviour (entropy)", (y0 == y1).all())
pu = NS["pct_unanimous_table"](entropy)
check("pct_unanimous per (model|tier|thinking_mode)", abs(pu["m|R1|on"] - 0.6) < 1e-9 and pu["m|R1|off"] == 0.0, pu)
trm, cam, tem = (np.arange(60) < 36), (np.arange(60) >= 36) & (np.arange(60) < 48), np.arange(60) >= 48
yb = np.array([i % 2 for i in range(60)])
check("class guard passes a balanced cell", NS["class_balance_guard"](yb, trm, cam, tem, cfgL) is None)
y_rare = np.zeros(60, int)
y_rare[[0, 1, 2]] = 1
gd = NS["class_balance_guard"](y_rare, trm, cam, tem, cfgL)
check("class guard fires on < 10 minority in train, < 5 in cal/test, and reports counts",
      gd is not None and gd["failing_splits"] == ["train", "cal", "test"] and gd["counts"]["train"]["n_pos"] == 3, gd)
y_cal = yb.copy()
y_cal[36:48] = 0
y_cal[36] = 1
gd = NS["class_balance_guard"](y_cal, trm, cam, tem, cfgL)
check("class guard: only calibration fails when it has < 5 minority", gd is not None and gd["failing_splits"] == ["cal"], gd)

# =============================================================== 6. stage_probe end-to-end (synthetic shards)
print("6. stage_probe over both taps: labels, guard, p0 per tap, columns, baselines")
cfgP = replace(Config(), PERCENTILES=(0, 50, 100), LABEL_SHUFFLE_REPEATS=5, PROBE_C_GRID=(0.1, 1.0), N_SAMPLES=10)
model_k, tier_k, mode_k = "qwen3.5-0.8b", "R1", "on"
N = 160
qid_p = [f"p{i}" for i in range(N)]
split_p = ["train" if i < 90 else "calibration" if i < 125 else "test" for i in range(N)]
r2 = np.random.default_rng(11)
words = ["alpha", "beta", "gamma", "delta", "eps", "zeta", "eta", "theta"]
bank = {tier_k: [dict(qid=q, split=s, question="which " + " ".join(r2.choice(words, 4)), family="retrieval")
                 for q, s in zip(qid_p, split_p)]}
conf = r2.uniform(0.2, 1.0, N)                                        # not unanimous-heavy
trace_ok = r2.integers(0, 2, N)
maj_n = r2.integers(0, 11, N)
g2 = []
for i, q in enumerate(qid_p):
    for k in range(10):
        g2.append(dict(model=model_k, tier=tier_k, thinking_mode=mode_k, qid=q, variant="SAMPLE", sample_idx=k,
                       correct=int(k < maj_n[i]), source="own"))
    g2.append(dict(model=model_k, tier=tier_k, thinking_mode=mode_k, qid=q, variant="EXTRACT", sample_idx=0,
                   correct=int(trace_ok[i]), source="sample0"))
graded2 = pd.DataFrame(g2)
entropy2 = pd.DataFrame([dict(model=model_k, tier=tier_k, thinking_mode=mode_k, qid=q, n_clusters=2,
                              confidence_behavioral=float(conf[i]), low_valid=False) for i, q in enumerate(qid_p)])
tr_mask = np.array([s == "train" for s in split_p])
y_ent = (conf >= np.median(conf[tr_mask])).astype(int)
y_maj = (maj_n / 10 >= 0.5).astype(int)
y_tr = trace_ok


def shard(tap, signal_cols, leak_p0=None):
    store = {}
    for pct in cfgP.PERCENTILES:
        X = r2.normal(size=(N, 8)).astype(np.float32)
        if pct == 0:
            X[:] = 1.0 + 0.0 * X                                     # constant token embedding
            if leak_p0 is not None:
                X[:, 0] += 3.0 * leak_p0
        else:
            for col, lab in signal_cols.items():
                X[:, col] += 3.0 * (2 * lab - 1)
        store[pct] = X
    lt = NS["percentile_layer_types"](MODEL_SPECS[model_k], (["linear_attention"] * 3 + ["full_attention"]) * 6,
                                      cfgP.PERCENTILES)
    NS["save_tap_shard"](model_k, tier_k, mode_k, tap, qid_p, store,
                         {q: dict(forced_close=False, unexpected_thought_block=False, pos=1, seq_len=5) for q in qid_p},
                         [], lt, cfgP)


shard("pre_think", {0: y_ent, 1: y_maj})
shard("post_think", {0: y_tr, 1: y_ent}, leak_p0=y_tr)                # post_think p0 LEAKS the label
# traces: length tracks correctness
rp_p = NS["raw_path"]("sample", model_k, tier_k, mode_k)
rp_p.parent.mkdir(parents=True, exist_ok=True)
with open(rp_p, "w") as fh:
    for i, q in enumerate(qid_p):
        fh.write(json.dumps(dict(qid=q, variant="SAMPLE", thinking_trace=["step " * (3 + 40 * trace_ok[i]), "x"],
                                 thinking_tokens=[3 + 40 * int(trace_ok[i]), 1])) + "\n")
cell = NS["cell_id"](model_k, tier_k)
cfgP1 = replace(cfgP, THINKING_MODES=("on",))
sweep = NS["stage_probe"](bank, graded2, entropy2, {cell: dict(model=model_k, tier=tier_k, committed=True)}, cfgP1)
check("sweep has both taps and both label roles",
      set(sweep["tap"]) == {"pre_think", "post_think"} and set(sweep["label"]) == {
          "entropy", "sample_majority_correct", "trace_correct"}, sweep[["tap", "label"]].drop_duplicates().values.tolist())
prim = sweep[sweep.primary].groupby("tap")["label"].agg(lambda s: set(s)).to_dict()
check("primary label per tap: pre_think=entropy, post_think=trace_correct",
      prim == {"pre_think": {"entropy"}, "post_think": {"trace_correct"}}, prim)
for c in ("tap", "label", "primary", "layer_type", "rel_depth", "layer_index", "auroc_trace", "pct_unanimous"):
    check(f"probe_sweep has column {c}", c in sweep.columns)
sw50 = sweep[(sweep.layer_pct == 100)]
check("rel_depth = layer index / n_layers; layer_type from the shard metadata",
      (sw50.rel_depth == 1.0).all() and set(sw50.layer_type) == {"full"}
      and set(sweep[sweep.layer_pct == 0].layer_type) == {"embedding"}, sw50[["rel_depth", "layer_type"]].head(2))


def best(tap, label):
    g = sweep[(sweep.tap == tap) & (sweep.label == label) & (sweep.layer_pct > 0)]
    return g.auroc_cal.max()


check("pre_think: primary entropy and secondary sample_majority_correct are both learned",
      best("pre_think", "entropy") > 0.9 and best("pre_think", "sample_majority_correct") > 0.9)
check("post_think: trace_correct (primary) and entropy (secondary) are both learned",
      best("post_think", "trace_correct") > 0.9 and best("post_think", "entropy") > 0.9)
check("trace baseline exists for post_think only and sees the length signal",
      sweep[sweep.tap == "pre_think"].auroc_trace.isna().all()
      and (sweep[(sweep.tap == "post_think") & (sweep.label == "trace_correct")].auroc_trace > 0.65).all()
      and sweep[(sweep.tap == "post_think")].auroc_trace.notna().all(),
      sweep.groupby("tap").auroc_trace.mean().to_dict())
check("prompt-only surface baseline computed for both taps", sweep.auroc_surface.notna().all())
g3 = NS["gate3_verdict"](sweep, cfgP1)
k_pre = NS["gate3_key"](cell, "on", "pre_think")
k_post = NS["gate3_key"](cell, "on", "post_think")
check("gate3 keys: both taps present and separate", k_pre in g3 and k_post in g3 and k_pre != k_post, list(g3))
check("p0 control evaluated per tap: clean on pre_think, FAILS on post_think (leaky p0)",
      g3[k_pre]["p0_neg_control_pass"] is True and g3[k_post]["p0_neg_control_pass"] is False
      and g3[k_post]["p0_neg_control_auroc"] > 0.8, {k: (v["p0_neg_control_pass"], v["p0_neg_control_auroc"]) for k, v in g3.items()})
check("gate3 passes pre_think, blocks post_think", g3[k_pre]["passes"] and not g3[k_post]["passes"])
check("gate3 entries carry tap / label; post_think reports beats_trace",
      g3[k_post]["tap"] == "post_think" and g3[k_post]["label"] == "trace_correct" and g3[k_post]["beats_trace"] is not None
      and g3[k_pre]["beats_trace"] is None)
check("gate3 judges the PRIMARY label only (secondary rows never decide it)",
      g3[k_pre]["label"] == "entropy")
check("default key stays the bare cell for the v3 view", NS["gate3_key"]("c", "off", "pre_think") == "c")
view = NS["default_probe_view"](sweep)
check("default view = pre_think + primary (thinking 'on' here, so off-filter empties it)",
      len(view) == 0 and set(NS["default_probe_view"](sweep.assign(thinking_mode="off")).label) == {"entropy"})
sw_off = sweep.assign(thinking_mode="off")
v_off = NS["default_probe_view"](sw_off)
check("default view keeps one curve per cell", set(v_off.tap) == {"pre_think"} and v_off.primary.all()
      and v_off.groupby("cell").layer_pct.nunique().iloc[0] == 3)
sk = json.loads((TMP / "derived" / "probe_skipped.json").read_text())
check("no skips on the healthy cell", sk == [], sk)
check("pct_unanimous.json written", (TMP / "derived" / "pct_unanimous.json").exists())

# class-imbalance skip: a trace_correct label with 4 positives
graded3 = graded2.copy()
rare = set(qid_p[:4])
graded3.loc[(graded3.variant == "EXTRACT"), "correct"] = graded3.loc[(graded3.variant == "EXTRACT"), "qid"].isin(rare).astype(int)
LOG.events.clear()
sweep3 = NS["stage_probe"](bank, graded3, entropy2, {cell: dict(model=model_k, tier=tier_k, committed=True)}, cfgP1)
sk3 = json.loads((TMP / "derived" / "probe_skipped.json").read_text())
check("imbalanced trace_correct cell is skipped, logged and LISTED (not silently dropped)",
      any(s_["reason"] == "class_imbalance" and s_["label"] == "trace_correct" and s_["tap"] == "post_think" for s_ in sk3)
      and any(e == "probe_skipped_class_imbalance" for e, _ in LOG.events)
      and not ((sweep3.tap == "post_think") & (sweep3.label == "trace_correct")).any(), sk3)
check("the skip record carries the class counts", any("counts" in s_ and s_["counts"]["train"]["n_pos"] <= 4 for s_ in sk3))
check("the other labels of the cell are still fitted",
      ((sweep3.tap == "post_think") & (sweep3.label == "entropy")).any() and ((sweep3.tap == "pre_think")).any())

# downstream: H4 uses the default view and carries tap + onset layer type
sw_h4 = sw_off.assign(family="retrieval", params_b=1.0)
g3_h4 = NS["gate3_verdict"](sw_h4, replace(cfgP1, SURFACE_BASELINE=False))
cfgH = replace(cfgP1, GATE3_ENFORCE=False, SURFACE_BASELINE=False)
h4 = NS["test_h4_depth"](sw_h4, cfgH, gate3=g3_h4)
onsets = pd.read_parquet(TMP / "derived" / "h4_onsets.parquet")
check("h4_onsets has tap + onset_layer_type; one row per (model, tier) from pre_think primary",
      {"tap", "onset_layer_type"} <= set(onsets.columns) and len(onsets) == 1 and onsets.tap.iloc[0] == "pre_think", onsets.to_dict("records"))
filt, excl = NS["gate3_filter_sweep"](sw_h4, g3_h4, replace(cfgP1, SURFACE_BASELINE=False))
check("gate3_filter_sweep filters by per-tap key and returns only the default view",
      set(filt.tap) == {"pre_think"} and filt.primary.all() and isinstance(excl, list))
cfg_json_rt = replace(Config(), PROBE_LABELS={"pre_think": ("entropy",), "post_think": ("trace_correct", "entropy")})
for n_ in ("cfg_to_json", "cfg_from_json"):
    node = next(x for x in tree.body if getattr(x, "name", None) == n_)
    exec(compile(ast.Module([node], []), "<x>", "exec"), NS)
back = NS["cfg_from_json"](NS["cfg_to_json"](cfg_json_rt))
check("PROBE_LABELS dict round-trips through the config JSON with tuples intact; hash stable",
      back == cfg_json_rt and back.hash() == cfg_json_rt.hash() and isinstance(back.PROBE_LABELS["pre_think"], tuple))

# =============================================================== 7. stage_extract end to end + resume + Gate 5 identity
print("7. stage_extract (HF fake), resumability, shards, pre_think identity")
for d in ("acts", "derived", "raw"):
    for f in (TMP / d).rglob("*"):
        if f.is_file():
            f.unlink()
cfgE = replace(Config(), PERCENTILES=PCTS5, ONLY_TIERS=("R1",), ONLY_MODELS=("qwen3.5-0.8b",), THINKING_MODES=("off", "on"))


def sample_records(lm, mode, qids, bank_rows, unexpected_off=()):
    recs = []
    for i, q in enumerate(qids):
        prompt = NS["build_prompt"]("SAMPLE", bank_rows[q]["question"], TIER_SPECS["R1"], lm.spec, lm.tokenizer, cfgE, mode)
        if lm.name.startswith("qwen"):
            gen = [40 + i, 41, 42] + ([Q_CLOSE, 70 + i, Q_END] if mode == "on" else [70 + i, Q_END])
            if mode == "on" and i == 2:
                gen = [40, 41, 42]                                    # budget exhausted, no close at all
        else:
            gen = [G_OPEN, 41, 42, NL, 43] + ([G_CLOSE, 70 + i, G_TURNEND] if mode == "on" else [70 + i, G_TURNEND])
        bad = mode == "off" and q in unexpected_off
        if bad:
            gen = [G_OPEN, 41, G_CLOSE, 70, G_TURNEND] if not lm.name.startswith("qwen") else [Q_THINK, 5, Q_CLOSE, 6, Q_END]
        recs.append(dict(qid=q, variant="SAMPLE", gen_ids0=gen, n_return=10,
                         forced_close=[i == 1] + [False] * 9, unexpected_thought_block=[bad] + [False] * 9))
    return recs


for key, cls_name, tok, vocab, tup, lt in [
        ("qwen3.5-0.8b", "Qwen3_5ForConditionalGeneration", QWEN, 248100, True, QWEN_LT),
        ("gemma4-12b-it", "Gemma4UnifiedForConditionalGeneration", GEMMA, 1300, False, GEMMA_LT)]:
    lm, model = make_lm(key, cls_name, tok, vocab, tup, lt)
    qids = [f"e{i}" for i in range(5)]
    bank_e = {"R1": [dict(qid=q, split="train", question=f"what is {q}?") for q in qids]}
    brows = {r["qid"]: r for r in bank_e["R1"]}
    cellid = NS["cell_id"](key, "R1")
    cfgK = replace(cfgE, ONLY_MODELS=(key,))
    for mode in ("off", "on"):
        rp = NS["raw_path"]("sample", key, "R1", mode)
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text("".join(json.dumps(r) + "\n" for r in sample_records(lm, mode, qids, brows, unexpected_off={"e3"})))
        out = NS["stage_extract"](lm, bank_e, cfgK, {cellid}, mode)
        pre = NS["load_activations"](key, "R1", mode, "pre_think")
        post = NS["load_activations"](key, "R1", mode, "post_think")
        check(f"{key}/{mode}: pre_think shard holds every row and all percentiles",
              pre is not None and sorted(pre[0]) == qids and sorted(pre[1]) == list(PCTS5) and pre[1][0].shape == (5, H))
        want_missing = {"on": {"e2"} if key.startswith("qwen") else set(),
                        "off": {"e3"}}[mode]
        if key.startswith("gemma") and mode == "on":
            want_missing = set()
        got_missing = set(qids) - set(post[0]) if post else set(qids)
        check(f"{key}/{mode}: post_think omits exactly the undefined rows ({sorted(want_missing)})",
              got_missing == want_missing, f"got {sorted(got_missing)}")
        meta = json.loads(NS["acts_path"](key, "R1", mode, "post_think").with_suffix(".meta.json").read_text())
        check(f"{key}/{mode}: meta carries omitted qids, layer_types, forced_close, unexpected flag, positions",
              set(meta["omitted"]) == want_missing and "layer_types" in meta and meta["layer_types"]["0"] == "embedding"
              and meta["rows"][next(iter(meta["rows"]))].keys() >= {"forced_close", "unexpected_thought_block", "pos", "seq_len"}
              and (meta["rows"].get("e1", {}).get("forced_close", True) is True), meta["omitted"])
        want_lt = ("linear", "full") if key.startswith("qwen") else ("sliding", "global")
        check(f"{key}/{mode}: layer types normalised ({want_lt[0]} / {want_lt[1]})",
              set(meta["layer_types"].values()) == {"embedding", *want_lt}, meta["layer_types"])
        fin = json.loads(NS["acts_path"](key, "R1", mode, "pre_think").with_suffix(".finiteness.json").read_text())
        check(f"{key}/{mode}: finiteness sidecar per percentile", set(fin) == {f"p{p}" for p in PCTS5})
        # resume: nothing left to do, nothing rewritten
        mtime = NS["acts_path"](key, "R1", mode, "pre_think").stat().st_mtime_ns
        out2 = NS["stage_extract"](lm, bank_e, cfgK, {cellid}, mode)
        check(f"{key}/{mode}: second call is a no-op (resumable, complete shards skipped)",
              out2["R1"]["todo"] == 0 and NS["acts_path"](key, "R1", mode, "pre_think").stat().st_mtime_ns == mtime, out2)
    # shard extension on resume: add a record, only it is processed
    rp = NS["raw_path"]("sample", key, "R1", "on")
    bank_e["R1"].append(dict(qid="e9", split="train", question="what is e9?"))
    brows["e9"] = bank_e["R1"][-1]
    extra = sample_records(lm, "on", ["e9"], brows)
    rp.write_text(rp.read_text() + json.dumps(extra[0]) + "\n")
    out3 = NS["stage_extract"](lm, bank_e, cfgK, {cellid}, "on")
    pre = NS["load_activations"](key, "R1", "on", "pre_think")
    check(f"{key}: resume processes only the new row and merges it into the shard",
          out3["R1"]["todo"] == 1 and len(pre[0]) == 6 and "e9" in pre[0], out3)
    check(f"{key}: stage_extract refuses a non-HF model", raises(RuntimeError, NS["stage_extract"], None, bank_e, cfgK, {cellid}, "on"))
    check(f"{key}: HF extraction never ran lm_head / vision", model.calls == {"lm_head": 0, "visual": 0})

# Gate 5 check 1: Qwen pre_think identical across modes (same prefix), Gemma not applicable
lm_q, _ = make_lm("qwen3.5-0.8b", "Qwen3_5ForConditionalGeneration", QWEN, 248100, True, QWEN_LT)
idr = NS["check_pre_think_identity"]("qwen3.5-0.8b", "R1")
check("Gate 5.1: Qwen pre_think on-vs-off max |diff| ~ 0 at every percentile",
      idr is not None and idr["n"] == 5 and set(idr["max_abs_diff"]) == set(PCTS5) and idr["max_abs_diff_overall"] < 1e-5, idr)
check("Gate 5.1: min cosine reported and ~1 for identical prefixes",
      idr is not None and set(idr["min_cosine"]) == set(PCTS5) and idr["min_cosine_overall"] > 1 - 1e-9, idr)
check("Gate 5.1: C-tier cells are compared off_nocot-vs-on, so a cell without those shards is None (see test_off_nocot.py)",
      NS["check_pre_think_identity"]("qwen3.5-0.8b", "C2") is None)
check("Gate 5.1: not applicable to Gemma (control token in the system prompt)",
      NS["check_pre_think_identity"]("gemma4-12b-it", "R1") is None)
res = NS["stage_gate5_identity"](replace(cfgE, ONLY_MODELS=("qwen3.5-0.8b", "gemma4-12b-it")))
j = json.loads((TMP / "derived" / "gate5_pre_think_identity.json").read_text())
check("derived/gate5_pre_think_identity.json lists the Qwen cell only", list(j) == ["qwen3.5-0.8b__R1"], list(j))
# a corrupted off-mode shard must be CAUGHT by the check (it is not vacuous)
z = dict(np.load(NS["acts_path"]("qwen3.5-0.8b", "R1", "off", "pre_think"), allow_pickle=True))
z["p50"] = z["p50"] + 0.5
np.savez(NS["acts_path"]("qwen3.5-0.8b", "R1", "off", "pre_think"), **z)
idr2 = NS["check_pre_think_identity"]("qwen3.5-0.8b", "R1")
check("Gate 5.1 detects a perturbed percentile (0.5)", abs(idr2["max_abs_diff"][50] - 0.5) < 1e-4 and idr2["max_abs_diff"][0] < 1e-5, idr2)

print("\nFAILURES:" if fails else "\nALL DUAL-TAP TESTS PASSED")
for f_ in fails:
    print("  -", f_)
sys.exit(1 if fails else 0)
