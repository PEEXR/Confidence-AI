"""Config hygiene for the reasoning extension (Phase 0).

1. A new run never inherits another run's question bank or generations:
   seeding happens only when CFG.SEED_FROM_RUN names a source run, and a
   named run that does not exist is an error rather than a silent no-op.
2. Seeding copies raw/ even though _resolve_paths has already created an
   empty raw/ directory for the target run.
3. The removed inert fields stay removed, and MODEL_EXEC rejects values it
   does not implement (the old "resident" alias)."""
from pathlib import Path
import ast, json, shutil, tempfile, types

SRC = (Path(__file__).resolve().parents[2] / "confidence_pipeline.py").read_text(encoding="utf-8")
tree = ast.parse(SRC)

# ---- 1a. the import-time call is guarded by SEED_FROM_RUN --------------
calls = [n for n in tree.body
         if isinstance(n, ast.Expr) and isinstance(n.value, ast.Call)
         and getattr(n.value.func, "id", "") == "seed_from_base_run"]
assert not calls, "seed_from_base_run is called unconditionally at module level"
guarded = [n for n in tree.body if isinstance(n, ast.If)
           and "SEED_FROM_RUN" in ast.unparse(n.test)
           and "seed_from_base_run" in ast.unparse(n)]
assert len(guarded) == 1, "expected exactly one `if CFG.SEED_FROM_RUN:` guard around seeding"

# ---- 3. Config defaults ------------------------------------------------
cfg_cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Config")
fields = {n.target.id: n.value for n in cfg_cls.body if isinstance(n, ast.AnnAssign)}
assert ast.literal_eval(fields["SEED_FROM_RUN"]) == "", "SEED_FROM_RUN must default to empty"
for dead in ("NOTES", "STOP_ON_DOUBLE_NEWLINE", "GATE4_REQUIRE_BASE_ELICITATION",
             "BASE_ELICITATION_MIN_PARSE_RATE", "FIG_STYLE"):
    assert dead not in fields, f"inert field {dead} is back in Config"

# ---- load the functions under test -------------------------------------
class _LOG:
    def __init__(s): s.events = []
    def log(s, ev, **kw): s.events.append(ev)
ns = {"Path": Path, "shutil": shutil, "LOG": _LOG(), "Config": object,
      "MODEL_SPECS": {"small": {"params_b": 1.0}, "big": {"params_b": 27.0}},
      "PLATFORM_PATHS": {"local": {"out": "", "cache": ""}}}
for node in tree.body:
    if isinstance(node, ast.FunctionDef) and node.name in (
            "_resolve_paths", "seed_from_base_run", "plan_model_batches"):
        exec(compile(ast.Module([node], []), "<x>", "exec"), ns)

def cfg(**kw):
    base = dict(OUTPUT_ROOT="", RUN_NAME="new", HF_CACHE="", PLATFORM="local",
                MODEL_EXEC="sequential", MAX_CONCURRENT_MODELS=2, CONCURRENT_MAX_PARAMS_B=4.0)
    base.update(kw)
    c = types.SimpleNamespace(**base)
    c.resolved_platform = lambda: "local"
    return c

# ---- 1b/2. seeding behaviour -------------------------------------------
with tempfile.TemporaryDirectory() as tmp:
    src = Path(tmp) / "prod500"
    (src / "data").mkdir(parents=True)
    (src / "data" / "question_bank.json").write_text(json.dumps({"R1": []}))
    (src / "raw" / "sample" / "m").mkdir(parents=True)
    (src / "raw" / "sample" / "m" / "R1.jsonl").write_text("{}\n")

    c = cfg(OUTPUT_ROOT=tmp, RUN_NAME="new")
    ns["_resolve_paths"](c)                       # creates an EMPTY raw/ first, as at import
    assert (Path(tmp) / "new" / "raw").is_dir()
    ns["seed_from_base_run"](c, "prod500")
    assert (Path(tmp) / "new" / "data" / "question_bank.json").exists(), "question bank not seeded"
    assert (Path(tmp) / "new" / "raw" / "sample" / "m" / "R1.jsonl").exists(), \
        "raw/ not seeded: the pre-created empty raw/ directory blocked the copy"

    try:
        ns["seed_from_base_run"](cfg(OUTPUT_ROOT=tmp, RUN_NAME="other"), "no_such_run")
    except FileNotFoundError:
        pass
    else:
        raise AssertionError("seeding from a missing run must raise, not no-op")

# ---- 3b. MODEL_EXEC ----------------------------------------------------
plan = ns["plan_model_batches"]
assert plan(["small", "big"], cfg(MODEL_EXEC="sequential")) == [["small"], ["big"]]
assert plan(["small", "big"], cfg(MODEL_EXEC="concurrent")) == [["small"], ["big"]]
try:
    plan(["small"], cfg(MODEL_EXEC="resident"))
except ValueError:
    pass
else:
    raise AssertionError("MODEL_EXEC='resident' must raise now that the alias is removed")

print("ALL CONFIG TESTS PASSED")
