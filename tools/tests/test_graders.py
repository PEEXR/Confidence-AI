"""Grader hardening + tier-set regression tests (reasoning extension, Phase 1).

1. The five prod500 Gate-1 cases where the automated grader said wrong but a
   human said right (gate1_manual_check_sheet.csv) now grade correct.
2. AIME-style integer answers match across zero padding / trailing period /
   \boxed{}, and near-misses stay wrong.
3. The normalisation does not turn wrong answers into right ones.
4. TIER_SPECS is exactly the extension's tier set, no GSM8K tier."""
from pathlib import Path
from typing import Sequence
import ast, re, types, importlib.util

SRC = (Path(__file__).resolve().parents[2] / "confidence_pipeline.py").read_text(encoding="utf-8")
tree = ast.parse(SRC)

class _LOG:
    def log(self, ev, **kw): pass

FUNCS = {"normalize_text", "strip_math_wrappers", "normalize_math", "grade_latex",
         "extract_number", "grade_numeric", "grade_string", "grade_answer"}
ASSIGNS = {"ARTICLES", "PUNCT_RE", "MATH_SUBS", "_MATH_WRAP_RE", "_MATH_VAR_ASSIGN_RE",
           "_SIMPLE_FRAC_RE", "TIER_SPECS", "AIME_2025_SOURCES"}

def load(has_math_verify: bool) -> dict:
    ns = {"re": re, "Sequence": Sequence, "LOG": _LOG(), "NLIGrader": object,
          "HAS_MATH_VERIFY": has_math_verify}
    for node in tree.body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            tg = node.targets if isinstance(node, ast.Assign) else [node.target]
            if {getattr(t, "id", "") for t in tg} & ASSIGNS:
                exec(compile(ast.Module([node], []), "<x>", "exec"), ns)
        elif isinstance(node, ast.FunctionDef) and node.name in FUNCS:
            exec(compile(ast.Module([node], []), "<x>", "exec"), ns)
    return ns

CFG = types.SimpleNamespace(NUMERIC_TOLERANCE=1e-6, STRIP_ARTICLES=True, USE_NLI_FALLBACK=False)

# (gold, model answer) — the five prod500 Gate-1 disagreements
GATE1_POSITIVE = [
    (r"6", r"B = 6"),
    (r"87", r"\(87\)"),
    (r"\frac{11}{15}", r"11/15"),
    (r"60", r"x = 60"),
    (r"\dfrac{13}{204}", r"\(\frac{13}{204}\)"),
]
# Must stay wrong
LATEX_NEGATIVE = [
    (r"60", r"x = 61"),
    (r"\frac{11}{15}", r"11/16"),
    (r"87", r"\(88\)"),
    (r"60", r"x + y = 60"),          # an equation is not a bare value
    (r"60", r"x = y = 60"),          # only ONE leading assignment is stripped
    (r"\frac{13}{204}", r"\(\frac{13}{205}\)"),
    (r"6", r"B = 7"),
    (r"5", ""),
]

for mv in (False, True) if importlib.util.find_spec("math_verify") else (False,):
    ns = load(mv)
    grade = lambda pred, golds, form: ns["grade_answer"](pred, golds, form, CFG)["correct"]
    tag = f"[math_verify={mv}]"

    for gold, pred in GATE1_POSITIVE:
        assert grade(pred, [gold], "latex") is True, f"{tag} should be correct: gold={gold!r} pred={pred!r}"
    for gold, pred in LATEX_NEGATIVE:
        assert grade(pred, [gold], "latex") is False, f"{tag} should be wrong: gold={gold!r} pred={pred!r}"
    assert ns["grade_latex"](None, ["5"]) is None, f"{tag} None must stay ungraded"
    assert grade(None, ["5"], "latex") is False, f"{tag} None -> no_answer -> wrong"

    # AIME-style integers 000-999 (answer_form="numeric")
    for pred in ("033", "33", "033.", r"\boxed{033}", " 33 ", "$33$"):
        assert grade(pred, ["33"], "numeric") is True, f"{tag} AIME should match 33: {pred!r}"
    for pred in ("330", "3", "034", "", None):
        assert grade(pred, ["33"], "numeric") is False, f"{tag} AIME must not match 33: {pred!r}"
    # zero padding also normalises under the latex grader
    assert ns["normalize_math"]("033") == ns["normalize_math"]("33")
    assert ns["normalize_math"]("330") != ns["normalize_math"]("33")
    print(f"graders OK {tag}")

# ---- strip_math_wrappers is conservative -------------------------------
w = load(False)["strip_math_wrappers"]
assert w("x = 60") == "60" and w("B = 6") == "6"
assert w("x + y = 3") == "x + y = 3"
assert w("x = y = 2") == "x = y = 2"
assert w("f(x) = 3") == "f(x) = 3"
assert w("y=2x+1") == "2x+1"           # single var assignment, value kept intact
assert w(r"\(87\)") == "87" and w("33.") == "33"
assert w(None) == ""

# ---- AIME multi-gold row ('080 or 081 (both were accepted)') -----------
ns0 = load(False)
for gold_ok in ("80", "81", "080", "081."):
    assert ns0["grade_answer"](gold_ok, ["80", "81"], "numeric", CFG)["correct"] is True, gold_ok
assert ns0["grade_answer"]("82", ["80", "81"], "numeric", CFG)["correct"] is False

# ---- aime_gold_answers + exclusion loader (no downloads) -----------------
import tempfile, json
helper_ns = {"re": re, "Sequence": Sequence, "Path": Path, "json": json, "LOG": _LOG()}
for node in tree.body:
    if isinstance(node, ast.FunctionDef) and node.name in ("aime_gold_answers", "question_key", "load_exclusion_keys"):
        exec(compile(ast.Module([node], []), "<x>", "exec"), helper_ns)
ag = helper_ns["aime_gold_answers"]
assert ag("033") == ["33"] and ag("0") == ["0"] and ag("997") == ["997"]
assert ag("080 or 081 (both were accepted)") == ["80", "81"]
assert ag(r"336^\circ") == ["336"] and ag("") is None and ag("abc") is None

with tempfile.TemporaryDirectory() as td:
    missing = str(Path(td) / "nope" / "question_bank.json")
    try:
        helper_ns["load_exclusion_keys"]([missing], ["C3"])
        raise AssertionError("missing exclusion bank must raise")
    except FileNotFoundError as e:
        assert missing in str(e) and "C3" in str(e)
    bad = Path(td) / "bad.json"; bad.write_text("not json")
    try:
        helper_ns["load_exclusion_keys"]([str(bad)], ["C3"])
        raise AssertionError("unreadable exclusion bank must raise")
    except RuntimeError:
        pass
    good = Path(td) / "good.json"
    good.write_text(json.dumps({"C3": [{"question": "  What  IS x? "}]}))
    assert helper_ns["load_exclusion_keys"]([str(good)], ["C3"]) == {"what is x?"}
    assert helper_ns["load_exclusion_keys"]((), ["C3"]) == set()      # explicit opt-out

# ---- Config default is not the frozen run --------------------------------
cfg_cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Config")
fields = {n.target.id: n.value for n in cfg_cls.body if isinstance(n, ast.AnnAssign)}
assert ast.literal_eval(fields["RUN_NAME"]) == "prod500_reasoning"

# ---- tier set ------------------------------------------------------------
TIERS = ns0["TIER_SPECS"]
EXPECTED = ["R1", "R2", "R3", "C2", "C3", "C4"]
assert list(TIERS) == EXPECTED, f"tier set is {list(TIERS)}, expected {EXPECTED}"
assert "C1" not in TIERS, "GSM8K tier C1 must stay dropped"
assert TIERS["C3"]["difficulty"] == "built-in level 5" and TIERS["C3"].get("exclude_prior_bank") is True
assert TIERS["C4"]["answer_form"] == "numeric" and TIERS["C4"]["family"] == "reasoning"
assert TIERS["C4"]["cot"] is True and TIERS["C4"]["max_new_tokens"] == TIERS["C3"]["max_new_tokens"]
print("tier set OK:", list(TIERS))
print("ALL GRADER TESTS PASSED")
