"""Reasoning extension Phase 2 — thinking toggles, split_thinking, registry.

CPU only, no network, no model weights. Chat templates are rendered with
jinja2 from FIXTURE copies in tools/tests/fixtures/chat_templates/ (Qwen3.5
0.8B and 9B, Qwen3.8 27B: Apache-2.0; Gemma 4 31B-it: the repo's front-matter
license tag is `apache-2.0`, so its template is included too).

Covered:
  1. Qwen pre_think identity: off ends `<think>\\n\\n</think>\\n\\n`, on ends
     `<think>\\n`, prefix through `<|im_start|>assistant\\n` byte-identical.
     Qwen3.8 holds only at reasoning_effort="medium" (xhigh must break it).
  2. Gemma IT: off ends `<|channel>thought\\n<channel|>`; on puts `<|think|>`
     in the system turn; prefixes differ (documented caveat).
  3. split_thinking happy paths, missing close, unexpected blocks, eos
     stripping; parse_response reads only visible_text.
  4. reasoning_block suppressed when thinking is on.
  5. Config.thinking_modes_for, MODEL_SPECS keys / layer counts, GEN_BACKEND.
  6. raw_path / acts_path carry thinking_mode; seeds are deterministic.
"""
import ast, hashlib, json, re
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Sequence

import jinja2, jinja2.ext, jinja2.nodes
from jinja2.sandbox import ImmutableSandboxedEnvironment

ROOT = Path(__file__).resolve().parents[2]
SRC = (ROOT / "confidence_pipeline.py").read_text(encoding="utf-8")
FIX = Path(__file__).resolve().parent / "fixtures" / "chat_templates"

# ---- load CELL 2..CELL 7 plus the few Cell 11/12 helpers under test ---------
a, b = SRC.index("# CELL 2 "), SRC.index("# CELL 8 ")
lo, hi = SRC[:a].count("\n") + 1, SRC[:b].count("\n") + 1
tree = ast.parse(SRC)
NS: dict[str, Any] = dict(re=re, json=json, hashlib=hashlib, Path=Path, Any=Any, Callable=Callable,
                          Sequence=Sequence, dataclass=dataclass, field=field, asdict=asdict,
                          replace=replace)
WANT_FUNCS = {"item_seed", "batch_seed", "raw_path", "acts_path"}
for node in tree.body:
    in_range = lo <= node.lineno < hi
    if isinstance(node, (ast.Assign, ast.AnnAssign, ast.FunctionDef, ast.ClassDef)) and (
            in_range or (isinstance(node, ast.FunctionDef) and node.name in WANT_FUNCS)):
        try:
            exec(compile(ast.Module([node], []), "<x>", "exec"), NS)
        except Exception as e:                      # noqa: BLE001
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and in_range:
                raise AssertionError(f"could not load {getattr(node, 'name', '?')}: {e}")
NS["PATHS"] = {"raw": Path("/x/raw"), "acts": Path("/x/acts")}
MODEL_SPECS, TIER_SPECS, Config = NS["MODEL_SPECS"], NS["TIER_SPECS"], NS["Config"]
split_thinking, parse_response = NS["split_thinking"], NS["parse_response"]
build_prompt, instruction = NS["build_prompt"], NS["instruction"]


# ---- offline chat-template renderer (what transformers does, minus the tokenizer)
def _raise(msg):
    raise jinja2.exceptions.TemplateError(msg)


def _tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
    return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators,
                      sort_keys=sort_keys)


class _Generation(jinja2.ext.Extension):
    """Stand-in for transformers' `{% generation %}` tag: renders its body unchanged."""
    tags = {"generation"}

    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(["name:endgeneration"], drop_needle=True)
        return jinja2.nodes.CallBlock(self.call_method("_pass", []), [], [], body).set_lineno(lineno)

    def _pass(self, caller):
        return caller()


def renderer(fixture: str):
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[_Generation])
    env.filters["tojson"] = _tojson
    env.globals["raise_exception"] = _raise
    env.globals["strftime_now"] = lambda fmt: "2026-01-01"
    tpl = env.from_string((FIX / fixture).read_text(encoding="utf-8"))

    def render(messages, add_generation_prompt=True, **kw):
        return tpl.render(messages=messages, add_generation_prompt=add_generation_prompt,
                          bos_token="<bos>", eos_token="<eos>", **kw)
    return render


class FakeTok:
    def __init__(self, fixture):
        self.r = renderer(fixture)

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, **kw):
        assert tokenize is False
        return self.r(msgs, add_generation_prompt, **kw)

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": text.split()}


M = [{"role": "system", "content": "S"}, {"role": "user", "content": "Q"}]
HDR = "<|im_start|>assistant\n"

# ---- 1. Qwen pre_think identity ---------------------------------------------
for key, fx in (("qwen3.5-0.8b", "qwen3.5-0.8b.jinja"), ("qwen3.5-9b", "qwen3.5-9b.jinja"),
                ("qwen3.8-27b", "qwen3.8-27b.jinja")):
    sp, r = MODEL_SPECS[key], renderer(fx)
    off = r(M, **sp["chat_template_kwargs_off"])
    on = r(M, **sp["chat_template_kwargs_on"])
    assert off.endswith("<think>\n\n</think>\n\n"), (key, off[-60:])
    assert on.endswith("<think>\n") and not on.endswith("</think>\n\n"), (key, on[-60:])
    assert off[: off.rindex(HDR) + len(HDR)] == on[: on.rindex(HDR) + len(HDR)], \
        f"{key}: pre_think prefix differs between off and on"
    assert off == on + "\n</think>\n\n", key
    print(f"ok  1. {key}: off/on suffixes and byte-identical prefix")
r38 = renderer("qwen3.8-27b.jinja")
on_x = r38(M, enable_thinking=True, reasoning_effort="xhigh")
off_x = r38(M, **MODEL_SPECS["qwen3.8-27b"]["chat_template_kwargs_off"])
assert on_x[: on_x.rindex(HDR) + len(HDR)] != off_x[: off_x.rindex(HDR) + len(HDR)], \
    "Qwen3.8 at xhigh unexpectedly preserves pre_think identity: the locked 'medium' choice is unneeded"
print("ok  1. qwen3.8 xhigh breaks prefix identity (guards the locked medium)")

# ---- 2. Gemma IT -------------------------------------------------------------
g = MODEL_SPECS["gemma4-31b-it"]
rg = renderer("gemma-4-31b-it.jinja")
g_off, g_on = rg(M, **g["chat_template_kwargs_off"]), rg(M, **g["chat_template_kwargs_on"])
assert g_off.endswith("<|channel>thought\n<channel|>"), g_off[-60:]
assert "<|think|>" in g_on.split("<turn|>")[0] and "<|think|>" not in g_off, (g_on[:80], g_off[:80])
assert g_on.endswith("<|turn>model\n"), g_on[-40:]
hdr_g = "<|turn>model\n"
assert g_off[: g_off.rindex(hdr_g)] != g_on[: g_on.rindex(hdr_g)], "Gemma prefixes should differ"
print("ok  2. gemma-4 IT off/on templates; prefixes differ (documented caveat)")

# ---- 3. split_thinking ---------------------------------------------------------
q, ge = MODEL_SPECS["qwen3.5-9b"], MODEL_SPECS["gemma4-12b-it"]
s = split_thinking("Let me think.\n</think>\n\nANSWER: 42\nCONFIDENCE: 80<|im_end|>", q, "on")
assert s["thinking_trace"] == "Let me think.\n" and s["visible_text"] == "ANSWER: 42\nCONFIDENCE: 80"
assert s["close_found"] and not s["unexpected_thought_block"], s
s = split_thinking("<|channel>thought\nhmm<channel|>ANSWER: 5<turn|>", ge, "on")
assert s["thinking_trace"] == "hmm" and s["visible_text"] == "ANSWER: 5"
assert s["close_found"] and not s["unexpected_thought_block"], s
for spec, txt in ((q, "still thinking, ran out of budget"), (ge, "<|channel>thought\nstill thinking")):
    s = split_thinking(txt, spec, "on")
    assert s["close_found"] is False and s["visible_text"] == "" and s["thinking_trace"], s
s = split_thinking("<|channel>thought\nstill thinking", ge, "on")
assert s["thinking_trace"] == "still thinking"
s = split_thinking("ANSWER: 1<|im_end|><|endoftext|><|endoftext|>", q, "off")
assert s == {"thinking_trace": None, "visible_text": "ANSWER: 1", "unexpected_thought_block": False,
             "close_found": False}, s
s = split_thinking("ANSWER: 3<turn|><eos><pad><pad>", ge, "off")
assert s["visible_text"] == "ANSWER: 3" and not s["unexpected_thought_block"], s
s = split_thinking("<think>\n\n</think>\n\nANSWER: 1<|im_end|>", q, "off")        # unexpected block, off
assert s["unexpected_thought_block"] and s["visible_text"] == "ANSWER: 1", s
s = split_thinking("<|channel>thought\nx<channel|>ANSWER: 2<turn|>", ge, "off")
assert s["unexpected_thought_block"] and s["visible_text"] == "ANSWER: 2", s
s = split_thinking("<|channel>thoughtANSWER: 2<turn|>", ge, "off")                # open only
assert s["unexpected_thought_block"] and s["close_found"] is False, s
s = split_thinking("reasoning without opener<channel|>ANSWER: 7", ge, "on")      # on, no open (Gemma)
assert s["unexpected_thought_block"] and s["visible_text"] == "ANSWER: 7", s
pt = MODEL_SPECS["gemma4-12b-pt"]
s = split_thinking("ANSWER: 9\n<eos>", pt, "off")
assert s["visible_text"] == "ANSWER: 9" and s["thinking_trace"] is None, s
print("ok  3. split_thinking: happy paths, missing close, unexpected blocks, eos stripping")

# parse_response reads ONLY visible_text: the decoy lives in the trace
txt = "ANSWER: wrong\nCONFIDENCE: 99\n</think>\n\nANSWER: right<|im_end|>"
s = split_thinking(txt, q, "on")
p = parse_response("A", s["visible_text"])
assert p["answer"] == "right" and p["confidence"] is None and p["parse_ok"] is False, p
s = split_thinking("ANSWER: wrong\nCONFIDENCE: 99 (budget ran out)", q, "on")      # no close
p = parse_response("A", s["visible_text"])
assert p["answer"] is None and p["parse_ok"] is False, p
p = parse_response("A", split_thinking("ANSWER: wrong\n</think>ANSWER: ok\nCONFIDENCE: 70", q, "on")["visible_text"])
assert p["answer"] == "ok" and abs(p["confidence"] - 0.7) < 1e-9, p
print("ok  3. parse_response ignores decoys inside the thought trace")

# ---- build_prompt end to end (kwargs flow from MODEL_SPECS) ----------------------
c3 = TIER_SPECS["C3"]
cfg = Config()
tk = FakeTok("qwen3.5-9b.jinja")
p_off = build_prompt("A", "Q?", c3, q, tk, cfg, "off")
p_on = build_prompt("A", "Q?", c3, q, tk, cfg, "on")
assert p_off.endswith("<think>\n\n</think>\n\n") and p_on.endswith("<think>\n")
assert "REASONING:" in p_off and "REASONING:" not in p_on
assert "REASONING:" not in build_prompt("A", "Q?", TIER_SPECS["R1"], q, tk, cfg, "off")
tg = FakeTok("gemma-4-31b-it.jinja")
assert build_prompt("A", "Q?", c3, g, tg, cfg, "on").count("<|think|>") == 1
try:
    build_prompt("A", "Q?", c3, pt, None, cfg, "on")
    raise SystemExit("PT build_prompt accepted thinking_mode='on'")
except AssertionError:
    pass
pp = build_prompt("A", "Q?", c3, pt, None, cfg, "off")
assert pp.endswith("Question: Q?\n") and "<bos>" not in pp
print("ok  4. reasoning_block suppressed when on; PT few-shot path asserts off")

# ---- 5. registry + Config -----------------------------------------------------------
EXPECT = {  # (layers, hidden) of the TEXT decoder, from each repo's config.json text_config
    "qwen3.5-0.8b": (24, 1024), "qwen3.5-2b": (24, 2048), "qwen3.5-4b": (32, 2560),
    "qwen3.5-9b": (32, 4096), "qwen3.5-27b": (64, 5120), "qwen3.8-27b": (64, 5120),
    "gemma4-12b-it": (48, 3840), "gemma4-31b-it": (60, 5376),
    "gemma4-12b-pt": (48, 3840), "gemma4-31b-pt": (60, 5376),
}
assert set(MODEL_SPECS) == set(EXPECT), sorted(MODEL_SPECS)
for k, (L, H) in EXPECT.items():
    sp = MODEL_SPECS[k]
    assert (sp["layers"], sp["hidden"]) == (L, H), (k, sp["layers"], sp["hidden"])
    assert sp["loader"] == "image_text_to_text" and sp["decoder_attr"] == "model.language_model"
    pt_ = k.endswith("-pt")
    assert sp["supports_thinking"] is (not pt_), k
    if pt_:
        assert sp["thinking_toggle"] == "none" and sp["chat"] is False
        assert all(sp[f] is None for f in ("reasoning_open_token", "reasoning_close_token",
                                           "chat_template_kwargs_on", "chat_template_kwargs_off")), k
    else:
        assert sp["reasoning_open_token"] and sp["reasoning_close_token"] and sp["chat"], k
        assert sp["chat_template_kwargs_on"]["enable_thinking"] is True
        assert sp["chat_template_kwargs_off"]["enable_thinking"] is False
        assert sp["arch_family"] in NS["FAMILY_EOT_STRINGS"]
assert MODEL_SPECS["qwen3.8-27b"]["chat_template_kwargs_on"]["reasoning_effort"] == "medium"
assert "reasoning_effort" not in MODEL_SPECS["qwen3.5-27b"]["chat_template_kwargs_on"]
assert MODEL_SPECS["gemma4-12b-it"]["train_cutoff"] == "2025-01"
assert MODEL_SPECS["qwen3.5-9b"]["train_cutoff"] is None
assert [MODEL_SPECS[k]["rung"] for k in ("qwen3.5-9b", "qwen3.8-27b", "gemma4-31b-it", "gemma4-31b-pt")] \
    == ["ladder", "paired-point", "cross-family", "h3-base"]
assert all(MODEL_SPECS[k]["thinking_toggle"] == "qwen_kwarg" for k in EXPECT if k.startswith("qwen"))
assert MODEL_SPECS["gemma4-12b-it"]["thinking_toggle"] == "gemma_kwarg"

assert cfg.THINKING_MODES == ("off", "on", "off_nocot") and cfg.MAX_THINKING_TOKENS == 4096
assert cfg.BUDGET_FORCING is True and cfg.GEN_BACKEND == "vllm"
assert (cfg.GEN_TEMPERATURE, cfg.GEN_TOP_P) == (0.8, 0.95)
assert not hasattr(cfg, "SAMPLE_TEMPERATURE") and not hasattr(cfg, "SAMPLE_TOP_P")
assert cfg.H3_PAIRS == (("gemma4-12b-pt", "gemma4-12b-it"), ("gemma4-31b-pt", "gemma4-31b-it"))
for k in EXPECT:
    want = ("off",) if k.endswith("-pt") else ("off", "on", "off_nocot")
    assert cfg.thinking_modes_for(k) == want, k
assert replace(cfg, THINKING_MODES=("on",)).thinking_modes_for("gemma4-12b-pt") == ("off",)
for bad in ({"GEN_BACKEND": "tgi"}, {"THINKING_MODES": ("off", "maybe")}, {"THINKING_MODES": ("off", "nocot")}, {"THINKING_MODES": ()}):
    try:
        replace(cfg, **bad)
        raise SystemExit(f"Config accepted {bad}")
    except ValueError:
        pass
assert replace(cfg, GEN_BACKEND="hf").GEN_BACKEND == "hf"
print("ok  5. registry (10 keys, layers/hidden, tokens), Config knobs, thinking_modes_for")

# ---- 6. paths + seeds -----------------------------------------------------------------
assert NS["raw_path"]("sample", "m", "R1", "on") == Path("/x/raw/sample/m/on/R1.jsonl")
assert NS["raw_path"]("sample", "m", "R1", "off") != NS["raw_path"]("sample", "m", "R1", "on")
assert NS["acts_path"]("m", "R1", "on") == Path("/x/acts/m__R1__on__pre_think.npz")   # Phase 3b: per-tap shards
assert NS["acts_path"]("m", "R1", "on", "post_think") == Path("/x/acts/m__R1__on__post_think.npz")
s1 = NS["item_seed"](cfg, "q1", "SAMPLE", "on")
assert s1 == NS["item_seed"](cfg, "q1", "SAMPLE", "on") and 0 <= s1 < 2**31
assert len({NS["item_seed"](cfg, "q1", "SAMPLE", "on"), NS["item_seed"](cfg, "q1", "SAMPLE", "off"),
            NS["item_seed"](cfg, "q2", "SAMPLE", "on"), NS["item_seed"](cfg, "q1", "A", "on"),
            NS["item_seed"](replace(cfg, SEED=1), "q1", "SAMPLE", "on")}) == 5
assert NS["batch_seed"]([3, 1, 2]) == NS["batch_seed"]([1, 2, 3]) != NS["batch_seed"]([1, 2, 4])
print("ok  6. raw_path / acts_path carry thinking_mode; seeds deterministic")
print("test_thinking: all checks passed")
