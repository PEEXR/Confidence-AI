"""Regression tests for bugs found by the first end-to-end CPU run (tiny random Qwen3.5 / Gemma 4).

Every check here is CPU-only and needs no download. Importing the pipeline in a subprocess is the
only way to test what child processes see (module-level state is rebuilt from the environment).
"""
import ast, json, os, subprocess, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = (ROOT / "confidence_pipeline.py").read_text(encoding="utf-8")
tree = ast.parse(SRC)
fails = []


def check(name, cond, detail=""):
    print(("  ok   " if cond else "  FAIL ") + name + ("" if cond else f"   {detail}"))
    if not cond:
        fails.append(name)


# ---- 1. EXTRA_MODEL_SPECS survives the child-process handshake ---------------------------------
print("1. runtime-registered models reach child processes via CONFIDENCE_CFG_JSON")
with tempfile.TemporaryDirectory() as td:
    payload = json.dumps({"RUN_NAME": "t_extra", "OUTPUT_ROOT": td,
                          "EXTRA_MODEL_SPECS": {"tiny-x": {"hf_id": "/nowhere", "params_b": 0.01, "layers": 4, "hidden": 64,
                                                           "supports_thinking": True}},
                          "ONLY_MODELS": ["tiny-x"]})
    code = ("import importlib.util, sys, json\n"
            "s = importlib.util.spec_from_file_location('cp', sys.argv[1]); m = importlib.util.module_from_spec(s)\n"
            "sys.modules['cp'] = m; s.loader.exec_module(m)\n"
            "print('RESULT', json.dumps({'in_specs': 'tiny-x' in m.MODEL_SPECS, 'active': m.CFG.active_models(),"
            " 'modes': list(m.CFG.thinking_modes_for('tiny-x')),"
            " 'rt': m.cfg_from_json(m.cfg_to_json(m.CFG)).EXTRA_MODEL_SPECS == m.CFG.EXTRA_MODEL_SPECS}))\n")
    env = {**os.environ, "CONFIDENCE_CFG_JSON": payload, "PYTHONUTF8": "1"}
    r = subprocess.run([sys.executable, "-c", code, str(ROOT / "confidence_pipeline.py")], env=env,
                       capture_output=True, text=True, cwd=ROOT)
    line = next((l for l in r.stdout.splitlines() if l.startswith("RESULT ")), None)
    check("child import registers EXTRA_MODEL_SPECS", line is not None, r.stderr[-800:])
    if line:
        res = json.loads(line[7:])
        check("extra model is in MODEL_SPECS and active_models()", res["in_specs"] and res["active"] == ["tiny-x"], res)
        check("thinking_modes_for works for the extra model", res["modes"] == ["off", "on"], res)
        check("EXTRA_MODEL_SPECS round-trips through cfg_to_json/cfg_from_json", res["rt"], res)

# ---- 2. the SMOKE preset must not make every entropy NaN ----------------------------------------
print("2. SMOKE preset: ENTROPY_MIN_VALID <= N_SAMPLES")
smoke_call = None
for n in tree.body:
    if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "CFG" and isinstance(n.value, ast.IfExp):
        smoke_call = n.value.body
kw = {k.arg: ast.literal_eval(k.value) for k in smoke_call.keywords if isinstance(k.value, ast.Constant)}
check("SMOKE sets ENTROPY_MIN_VALID <= N_SAMPLES", kw.get("ENTROPY_MIN_VALID", 8) <= kw["N_SAMPLES"], kw)

print("\n" + ("ALL PASSED" if not fails else "FAILED: " + ", ".join(fails)))
sys.exit(1 if fails else 0)
