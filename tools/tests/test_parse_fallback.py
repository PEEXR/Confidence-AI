"""Bare-answer parse fallback (PLAN_v4 section 3.4): flagged, answer-only variants only.

Covers parse_response (accept / reject cases, Formats A/B/C untouched, knob off = old
behaviour), parse_mode in graded rows (stage_grade) and bare_rate in t17 (pilot_summary).
"""
import sys, tempfile, json
from dataclasses import replace
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
import harness
from harness import NS

fails = []


def check(n, c, e=""):
    if not c:
        fails.append(f"{n} {e}")


import ast, dataclasses, hashlib, os
NS["os"] = os
from typing import Any, Callable, Sequence
NS.update(dataclass=dataclasses.dataclass, field=dataclasses.field, asdict=dataclasses.asdict, hashlib=hashlib)
_a, _b = harness.SRC.index("# CELL 2 "), harness.SRC.index("# CELL 8 ")
_lo, _hi = harness.SRC[:_a].count(chr(10)) + 1, harness.SRC[:_b].count(chr(10)) + 1
for node in harness.tree.body:
    if isinstance(node, (ast.Assign, ast.AnnAssign, ast.FunctionDef, ast.ClassDef)) and _lo <= node.lineno < _hi:
        try:
            exec(compile(ast.Module([node], []), "<x>", "exec"), NS)
        except Exception:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                raise
Config, parse = NS["Config"], NS["parse_response"]
CFG = Config()
NS["CFG"] = CFG
check("knob defaults", CFG.BARE_ANSWER_FALLBACK is True and CFG.BARE_ANSWER_MAX_CHARS == 80)

# --- accepted: single short line, answer-only variants ---------------------------------------
for v in ("SAMPLE", "FORCED", "EXTRACT"):
    p = parse(v, "Princess Prachaipong")
    check(f"{v} bare accepted", p["parse_ok"] is True and p["answer"] == "Princess Prachaipong"
          and p["parse_mode"] == "bare", p)
p = parse("SAMPLE", "  Fiji.  \n")
check("trailing period + whitespace stripped", p["answer"] == "Fiji" and p["parse_mode"] == "bare", p)
check("explicit cfg kwarg is honoured",
      parse("SAMPLE", "Fiji", cfg=replace(CFG, BARE_ANSWER_FALLBACK=False))["parse_mode"] == "failed")

# --- rejected --------------------------------------------------------------------------------
for label, txt in (("multi-line", "Fiji\nIt is an island nation"),
                   ("over-length", "x" * 81),
                   ("typo key token", "ANWER: Fiji"),
                   ("empty ANSWER key", "ANSWER:"),
                   ("empty text", ""),
                   ("lowercase known key", "confidence: 80")):
    p = parse("SAMPLE", txt)
    check(f"{label} stays failed", p["parse_ok"] is False and p["parse_mode"] == "failed", p)
check("exactly 80 chars accepted", parse("SAMPLE", "y" * 80)["parse_mode"] == "bare")
check("mixed-case non-key colon text accepted (only KEY-like tokens block)",
      parse("SAMPLE", "Mount Fuji: Japan")["parse_mode"] == "bare")

# --- Formats A/B/C never fall back -----------------------------------------------------------
for v in ("A", "B", "C"):
    p = parse(v, "Fiji")
    check(f"format {v} bare line still fails", p["parse_ok"] is False and p["parse_mode"] == "failed", p)

# --- strict unchanged ------------------------------------------------------------------------
p = parse("SAMPLE", "ANSWER: Fiji")
check("strict SAMPLE", p["parse_ok"] and p["answer"] == "Fiji" and p["parse_mode"] == "strict", p)
p = parse("A", "ANSWER: Fiji\nCONFIDENCE: 70")
check("strict A", p["parse_ok"] and p["confidence"] == 0.7 and p["parse_mode"] == "strict", p)
p = parse("SAMPLE", "Some reasoning\nANSWER: Fiji")
check("strict with preamble", p["parse_mode"] == "strict" and p["answer"] == "Fiji", p)

# --- knob off = old behaviour ----------------------------------------------------------------
NS["CFG"] = replace(CFG, BARE_ANSWER_FALLBACK=False)
p = parse("SAMPLE", "Fiji")
check("fallback off: failed, answer None", p["parse_ok"] is False and p["answer"] is None
      and p["parse_mode"] == "failed", p)
check("fallback off: strict still strict", parse("SAMPLE", "ANSWER: Fiji")["parse_mode"] == "strict")
NS["CFG"] = CFG

# --- parse_mode reaches graded rows ----------------------------------------------------------
tstate = Path(tempfile.mkdtemp(prefix="pf_"))
(tstate / "derived").mkdir()
NS.update(PATHS={"raw": tstate / "raw", "derived": tstate / "derived"})
NS["grade_answer"] = lambda pred, golds, form, cfg, nli, q: dict(
    correct=(pred or "").lower() == golds[0].lower(), grader="fake", resolved=True)
cfgG = replace(Config(), ONLY_MODELS=("qwen3.5-0.8b",), ONLY_TIERS=("R1",), THINKING_MODES=("off",), CHECKPOINT_EVERY=1)
NS["CFG"] = cfgG
for nm in ("Checkpoint", "jsonl_read", "jsonl_append"):
    pass
src_ns = {}
# Checkpoint / jsonl helpers are skipped by the lightweight harness; load them explicitly.
import ast
for node in harness.tree.body:
    if (isinstance(node, ast.ClassDef) and node.name == "Checkpoint") or (
            isinstance(node, ast.FunctionDef) and node.name in {"jsonl_read", "jsonl_append", "stage_grade", "raw_path"}):
        exec(compile(ast.Module([node], []), "<x>", "exec"), NS)
rp = NS["raw_path"]("sample", "qwen3.5-0.8b", "R1", "off")
rp.parent.mkdir(parents=True)
recs = []
for qid, txt in (("q1", "Paris"), ("q2", "ANSWER: Rome")):
    pr = parse("SAMPLE", txt)
    recs.append(dict(qid=qid, variant="SAMPLE", tier="R1", model="qwen3.5-0.8b", thinking_mode="off",
                     split="train", parsed=[pr], parse_ok=pr["parse_ok"]))
rp.write_text("".join(json.dumps(r) + "\n" for r in recs))
bank = {"R1": [dict(qid="q1", question="Capital?", answers=["Paris"], answer_form="entity", family="retrieval"),
               dict(qid="q2", question="Capital?", answers=["Rome"], answer_form="entity", family="retrieval")]}
df = NS["stage_grade"](bank, cfgG, None)
gt = df[df.variant == "EXTRACT"].set_index("qid")
check("graded rows carry parse_mode (SAMPLE + EXTRACT twin)",
      "parse_mode" in df.columns and set(df[df.variant == "SAMPLE"].parse_mode) == {"bare", "strict"}
      and gt.loc["q1", "parse_mode"] == "bare" and gt.loc["q2", "parse_mode"] == "strict", df.to_dict("records"))
check("bare answer is graded (no longer a parse failure)", bool(gt.loc["q1", "correct"]) is True)

# --- bare_rate in t17 -------------------------------------------------------------------------
sig = pd.DataFrame(dict(model="m", tier="R1", thinking_mode="off", qid=[f"q{i}" for i in range(4)],
                        correct=[1, 0, 1, 1], parse_mode=["bare", "bare", "strict", "strict"]))
pilot = NS["pilot_summary"](sig, pd.DataFrame(), Config())
check("t17 has bare_rate column", "bare_rate" in pilot.columns, list(pilot.columns))
check("t17 bare_rate = share of bare rows", abs(float(pilot["bare_rate"].iloc[0]) - 0.5) < 1e-9, pilot.to_dict("records"))
pilot2 = NS["pilot_summary"](sig.drop(columns="parse_mode"), pd.DataFrame(), Config())
check("t17 bare_rate NaN when parse_mode absent", np.isnan(pilot2["bare_rate"].iloc[0]))

if fails:
    print("FAIL")
    for f in fails:
        print(" -", f)
    sys.exit(1)
print("ok  test_parse_fallback: all checks passed")
