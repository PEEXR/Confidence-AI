"""Phase 4b: H5 (the thinking effect), H4 on post_think, figures 7/8, t15/t16/t17, Gate 5 block.

Synthetic paired two-mode data where thinking-ON is constructed to help on the reasoning tiers
(accuracy, verbal resolution, format agreement, post_think probe AUROC, onset depth) and to do
nothing on the retrieval tiers; plus a null construction with no effect anywhere. Checks the sign
and CI of each sub-test, the Holm adjustment on a known p-vector, pairing (an item missing in one
mode is dropped), PT-model exclusion, the forced_close / unexpected_thought_block / post-cutoff
sensitivity filters, the trace-baseline requirement of H5d/H5e, is_repetition_loop, the t17
columns, H4 on post_think, Gate 5 reporting, and that figures 7 and 8 render (Agg, temp dir).
"""
import ast
import re
import sys
import tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
import harness
from harness import NS, WRITES

fails = []


def check(n, c, e=""):
    if not c:
        fails.append(f"{n} {e}")


# ---- all output goes to a temp dir (json, parquet, figures, tables) ------------------------------
TMP = Path(tempfile.mkdtemp(prefix="h5test_"))


class _TmpPaths(dict):
    def __getitem__(self, k):
        p = TMP / k
        p.mkdir(parents=True, exist_ok=True)
        return p


NS["PATHS"] = _TmpPaths()
# plotting names the figure functions read from module scope
NS.update(mpl=mpl, plt=plt, Line2D=Line2D, LinearSegmentedColormap=LinearSegmentedColormap)
_WANT = {"PALETTE", "SEQ_BLUE", "DIVERGING", "INK", "INK2", "INK3", "GRID", "SURFACE", "CMAP_SEQ", "CMAP_DIV",
         "TIER_COLOR", "SIGNAL_COLOR", "QUADRANT_COLOR"}
for node in harness.tree.body:
    if isinstance(node, ast.Assign):
        names = {n.id for t in node.targets for n in ast.walk(t) if isinstance(n, ast.Name)}
        if names & _WANT:
            exec(compile(ast.Module([node], []), "<x>", "exec"), NS)


class Cfg:
    SEED = 11; N_BOOTSTRAP = 600; H5_SENS_BOOTSTRAP = 150; BOOTSTRAP_CI = 0.95; MURPHY_BINS = 10
    GATE3_ENFORCE = True; AUROC_GATE = 0.65; H4_ONSET_RULE = "two_consecutive"
    LOOP_TAIL_CHARS = 1000; LOOP_MIN_SUBSTR = 50; LOOP_MIN_REPEATS = 3
    GATE5_CLOSE_FOUND_MIN = 0.99; GATE5_IDENTITY_TOL = None; GATE5_FORCED_CLOSE_MAX = None
    GATE5_PARITY_MAE_MAX = None; GATE5_PARITY_SPEARMAN_MIN = None
    FIG_DPI = 40; FIG_FORMATS = ("png",); FIG_WIDTH = 7.2; LATEX_TABLES = False

    def active_models(self):
        return ["qwen3.5-27b", "gemma4-12b-it"]

    def active_tiers(self):
        return []


cfg = Cfg()


class CfgSmall(Cfg):                  # structural checks that do not need p-value resolution
    N_BOOTSTRAP = 100; H5_SENS_BOOTSTRAP = 40


cfg_s = CfgSmall()

# ============ pure helpers ====================================================================
holm = NS["holm_adjust"]
got = holm([0.01, 0.04, 0.03, 0.005])
check("Holm on a known vector", np.allclose(got, [0.03, 0.06, 0.06, 0.02]), f"-> {got}")
got = holm([0.5, np.nan, 0.01])
check("Holm ignores NaN for m and keeps it NaN", np.isnan(got[1]) and np.allclose([got[0], got[2]], [0.5, 0.02]), f"-> {got}")
check("Holm is capped at 1 and monotone", max(holm([0.6, 0.7, 0.9])) == 1.0)

loop = NS["is_repetition_loop"]
rng0 = np.random.default_rng(0)
prose = " ".join("".join(rng0.choice(list("abcdefghijklmnopqrstuvwxyz"), int(rng0.integers(3, 9)))) for _ in range(400))
sentence = "Wait, let me recompute the sum of the first terms again from scratch. "
check("loop: a repeated sentence in the tail is a loop", loop("start " + sentence * 6))
check("loop: a short period repeated is a loop", loop("x" + "ab" * 600))
check("loop: ordinary non-repeating text is not", not loop(prose))
check("loop: a sentence repeated twice is not (< 3 repeats)", not loop(prose[:300] + sentence * 2 + prose[300:600]))
check("loop: only the TAIL counts (loop early, clean tail)", not loop(sentence * 8 + prose[:1500]))
check("loop: empty / None / short", not loop("") and not loop(None) and not loop("short"))
check("loop: whitespace padding is not a loop", not loop("a" + " " * 900 + "b"))
check("loop: thresholds are arguments", loop(sentence * 4, tail_chars=1000, min_substr=50, min_repeats=4)
      and not loop(sentence * 4, tail_chars=1000, min_substr=50, min_repeats=5))

# ============ synthetic paired data ===========================================================
MODELS = {"qwen3.5-27b": ("off", "on"), "gemma4-12b-it": ("off", "on"), "gemma4-12b-pt": ("off",)}
TIERS = ["R1", "R2", "C2", "C4"]
N = 200
FAM = {t: NS["TIER_SPECS"][t]["family"] for t in TIERS}
PCTS = [0, 25, 50, 75, 100]
cell_id = NS["cell_id"]


def make(effect: bool, seed: int):
    rng = np.random.default_rng(seed)
    sig, scr, vl, sw = [], [], [], []
    for m, modes in MODELS.items():
        for t in TIERS:
            fam = FAM[t]
            helped = fam == "reasoning" and effect
            ycache = {}
            for i in range(N):
                qid = f"{t}-q{i}"
                split = "test" if i >= 60 else "train"
                for mode in modes:
                    p_acc = (0.78 if (mode == "on" and fam == "reasoning" and effect) else 0.45) if fam == "reasoning" else 0.5
                    correct = int(rng.random() < p_acc)
                    # verbal confidence carries signal everywhere EXCEPT reasoning/off when the effect is built in
                    informative = fam == "retrieval" or mode == "on" or not effect
                    verbal = float(np.clip(0.5 + (0.6 * (correct - 0.5) if informative else 0.0) + rng.normal(0, 0.12), 0, 1))
                    sig.append(dict(model=m, tier=t, thinking_mode=mode, qid=qid, split=split, correct=correct,
                                    verbal_cal=verbal, forced_close=float(mode == "on" and rng.random() < 0.1),
                                    unexpected_thought_block=float(rng.random() < 0.02),
                                    is_post_cutoff=pd.NA if t != "C4" else bool(i % 2), thinking_tokens=100.0 * (mode == "on"),
                                    answer_truncated=0.0, in_band=True))
                    ycache[(mode, qid)] = correct
                    if i < 60:
                        u = rng.random()
                        sd = 0.05 if informative else 0.5
                        for v in "ABC":
                            vl.append(dict(model=m, tier=t, thinking_mode=mode, qid=qid, variant=v, is_agreement=True,
                                           verbal_raw=float(u + rng.normal(0, sd)), bucket=None))
            if m == "gemma4-12b-pt" and t == "R1":
                for i in range(40):
                    vl.append(dict(model=m, tier=t, thinking_mode="off", qid=f"{t}-q{i}", variant="B", is_agreement=False,
                                   verbal_raw=0.5, bucket=["CERTAIN", "NO_IDEA"][i % 2]))
            if "on" not in modes:
                continue
            # probe scores (TEST split) at a winning percentile, two labels, two taps
            strength = {k: 1.2 for k in (("on", "post_think"), ("off", "post_think"), ("on", "pre_think"))}
            if helped:                      # post_think(on) is strong, post_think(off) and pre_think(on) are weak
                strength = {("on", "post_think"): 1.6, ("off", "post_think"): 0.3, ("on", "pre_think"): 0.3}
            for label in ("trace_correct", "sample_majority_correct"):
                ys = {}
                for mode in ("on", "off"):
                    for i in range(60, N):
                        qid = f"{t}-q{i}"
                        y = ycache[(mode, qid)]
                        if label == "sample_majority_correct" and rng.random() < 0.1:
                            y = 1 - y
                        ys[(mode, qid)] = y
                for mode, tap in (("on", "post_think"), ("off", "post_think"), ("on", "pre_think")):
                    if label == "sample_majority_correct" and mode == "off":
                        continue
                    for i in range(60, N):
                        qid = f"{t}-q{i}"
                        y = ys[(mode, qid)]
                        scr.append(dict(cell=cell_id(m, t), model=m, tier=t, thinking_mode=mode, tap=tap, label=label,
                                        qid=qid, y=y, score=float(strength[(mode, tap)] * (y - 0.5) + rng.normal()),
                                        layer_pct=75, auroc_cal=0.8, beats_trace=True, primary=(label == "trace_correct")))
            # depth curves for H5f / fig8 / H4 post_think (thinking on and off)
            for mode in ("on", "off"):
                for tap in ("pre_think", "post_think"):
                    for label in ("trace_correct", "entropy"):
                        if tap == "post_think" and label == "entropy":
                            continue
                        if fam == "reasoning" and effect and tap == "pre_think" and mode == "on":
                            curve = [0.5, 0.5, 0.55, 0.7, 0.72]
                        elif fam == "reasoning" and effect and tap == "post_think" and mode == "on":
                            curve = [0.5, 0.7, 0.72, 0.75, 0.76]
                        else:
                            curve = [0.5, 0.7, 0.72, 0.75, 0.76]
                        for pc, a in zip(PCTS, curve):
                            sw.append(dict(cell=cell_id(m, t), model=m, tier=t, thinking_mode=mode, tap=tap, label=label,
                                           primary=(label == "trace_correct" if tap == "post_think" else label == "entropy"),
                                           layer_pct=pc, auroc_cal=a + 0.0, auroc_null_p95=0.55,
                                           layer_type="full" if pc in (25, 75) else "linear", nonfinite_frac=0.0))
    return pd.DataFrame(sig), pd.DataFrame(scr), pd.DataFrame(vl), pd.DataFrame(sw)


def g3_for(sweep):
    out = {}
    for c, m, tp in sweep[["cell", "thinking_mode", "tap"]].drop_duplicates().itertuples(index=False):
        out[NS["gate3_key"](c, m, tp)] = {"activations_clean": True, "p0_neg_control_pass": True, "passes": True}
    return out


signals, scores, vlong, sweep = make(True, 5)
gate3 = g3_for(sweep)


def rows_of(res, scope, fam, sub):
    r = [x for x in res["rows"] if x["scope"] == scope and x["family"] == fam and x["subtest"] == sub]
    return r[0] if r else None


HLR = {"available": True, "method": "bayes_mixed_glm", "params": {"thinking_mode": 0.4}, "sd": {"thinking_mode": 0.1}}
res = NS["test_h5"](signals, sweep, cfg, gate3=gate3, verbal_long=vlong, scores=scores, skipped=[], hlr=HLR)
check("H5 no strict_parse_only sensitivity without bare rows", "strict_parse_only" not in res["sensitivity"])
_sig_pm = signals.copy()
_sig_pm["parse_mode"] = np.where(np.arange(len(_sig_pm)) % 7 == 0, "bare", "strict")
_res_pm = NS["test_h5"](_sig_pm, sweep, cfg_s, gate3=gate3, verbal_long=vlong,
                        scores=scores, skipped=[], hlr=HLR)
check("H5 strict_parse_only sensitivity reported", "strict_parse_only" in _res_pm["sensitivity"]
      and len(_res_pm["sensitivity"]["strict_parse_only"]["rows"]) > 0, list(_res_pm["sensitivity"]))
check("H5 available", res.get("available"), f"-> {res.get('reason')}")
check("PT model excluded (no thinking mode)", any(e["model"] == "gemma4-12b-pt" for e in res["excluded_models"])
      and "gemma4-12b-pt" not in res["models"] and all(r["scope"] != "gemma4-12b-pt" for r in res["rows"]),
      f"-> {res['excluded_models']} / {res['models']}")
for sub in ("H5a", "H5b", "H5c", "H5d", "H5e"):
    r = rows_of(res, "pooled", "reasoning", sub)
    check(f"{sub} pooled reasoning: delta > 0 with a CI above 0", r is not None and r["delta"] > 0 and r["lo"] > 0,
          f"-> {r and (r['delta'], r['lo'], r['hi'])}")
    r2 = rows_of(res, "pooled", "retrieval", sub)
    check(f"{sub} pooled retrieval: CI covers 0 (no effect built in)", r2 is not None and r2["lo"] <= 0 <= r2["hi"],
          f"-> {r2 and (r2['delta'], r2['lo'], r2['hi'])}")
for sub in ("H5a", "H5b", "H5d", "H5e"):
    r = rows_of(res, "pooled", "reasoning", sub)
    check(f"{sub} passes after Holm", r["passes"] is True and r["p_holm"] < 0.05, f"-> {r}")
for m in ("qwen3.5-27b", "gemma4-12b-it"):
    r = rows_of(res, m, "reasoning", "H5a")
    check(f"H5a per model {m}: delta > 0", r is not None and r["lo"] > 0, f"-> {r}")
r5f = rows_of(res, "pooled", "reasoning", "H5f")
check("H5f: post_think onset is EARLIER on reasoning (delta < 0), CI below 0", r5f is not None and r5f["delta"] < 0 and r5f["hi"] < 0,
      f"-> {r5f and (r5f['delta'], r5f['lo'], r5f['hi'])}")
check("H5f: retrieval onset unchanged", abs(rows_of(res, "pooled", "retrieval", "H5f")["delta"]) < 1e-9)
con = rows_of(res, "pooled", "contrast", "H5f")
check("H5f gap contrast (reasoning - retrieval) is negative: the gap shrinks", con is not None and con["delta"] < 0)
check("verdict: supported", res["h5_pass"] is True and res["verdict"].startswith("H5 supported"), f"-> {res['verdict']}")
check("no sub-test passes in the wrong direction", res["wrong_direction"] == [], f"-> {res['wrong_direction']}")
check("derived/h5_thinking_effect.json written", (TMP / "derived" / "h5_thinking_effect.json").exists())
check("Holm is applied within (scope, family)", all(np.isfinite(r["p_holm"]) and r["p_holm"] >= r["p"] - 1e-12
                                                    for r in res["rows"] if np.isfinite(r["p"])))
check("sensitivities present", {"forced_close_false_only", "gemma_excl_unexpected_thought_block",
                                "C4_post_cutoff_descriptive", "C4_pre_cutoff_descriptive"} <= set(res["sensitivity"]),
      f"-> {sorted(res['sensitivity'])}")
check("hlr thinking_mode coefficient is reported alongside",
      res["hierarchical_regression_thinking_mode"]["available"] and res["hierarchical_regression_thinking_mode"]["coef"] == 0.4)
res_nh = NS["test_h5"](signals[signals.model == "qwen3.5-27b"], sweep, cfg_s, gate3=gate3, verbal_long=vlong, scores=scores,
                       skipped=[], hlr={"available": False, "reason": "x", "covariates_dropped": {"thinking_mode": "constant"}})
check("hlr without a thinking_mode term reports why", res_nh["hierarchical_regression_thinking_mode"] == {"available": False, "reason": "constant"})

# ---- the trace baseline gates H5d / H5e --------------------------------------------------------
sc_bad = scores.copy()
sc_bad.loc[(sc_bad.tap == "post_think") & (sc_bad.thinking_mode == "on") & (sc_bad.tier == "C2")
           & (sc_bad.model == "qwen3.5-27b"), "beats_trace"] = False
res_b = NS["test_h5"](signals, sweep, cfg_s, gate3=gate3, verbal_long=vlong, scores=sc_bad, skipped=[])
check("a cell that does not beat the trace baseline blocks H5d and H5e (pooled)",
      rows_of(res_b, "pooled", "reasoning", "H5d")["passes"] is False
      and rows_of(res_b, "pooled", "reasoning", "H5e")["passes"] is False
      and rows_of(res_b, "pooled", "reasoning", "H5d")["ci_excludes_0_predicted"] is True
      and rows_of(res_b, "pooled", "reasoning", "H5d")["beats_trace"] is False
      and rows_of(res_b, "gemma4-12b-it", "reasoning", "H5d")["beats_trace"] is True,
      f"-> {rows_of(res_b, 'pooled', 'reasoning', 'H5d')}")

# ---- pairing: an item with a row in one mode only is dropped ------------------------------------
sig_p = signals[~((signals.model == "qwen3.5-27b") & (signals.tier == "C2") & (signals.thinking_mode == "off")
                  & signals.qid.isin([f"C2-q{i}" for i in range(50)]))]
res_p = NS["test_h5"](sig_p, sweep, cfg_s, gate3=gate3, verbal_long=vlong, scores=scores, skipped=[])
n_full = rows_of(res_b, "qwen3.5-27b", "reasoning", "H5a")["n_items"]
n_pair = rows_of(res_p, "qwen3.5-27b", "reasoning", "H5a")["n_items"]
check("items missing in one mode are dropped from the pairing", n_full - n_pair == 50, f"-> {n_full} vs {n_pair}")
check("... and other models are untouched", rows_of(res_b, "gemma4-12b-it", "reasoning", "H5a")["n_items"]
      == rows_of(res_p, "gemma4-12b-it", "reasoning", "H5a")["n_items"])

# ---- sensitivity filters ------------------------------------------------------------------------
sig_f = signals.copy()
mask = (sig_f.model == "qwen3.5-27b") & (sig_f.tier == "C2") & (sig_f.thinking_mode == "on") & sig_f.qid.isin([f"C2-q{i}" for i in range(80)])
sig_f.loc[mask, "forced_close"] = 1.0
res_f = NS["test_h5"](sig_f, sweep, cfg_s, gate3=gate3, verbal_long=vlong, scores=scores, skipped=[])
base_n = {(r["scope"], r["subtest"]): r["n_items"] for r in res_f["sensitivity"]["forced_close_false_only"]["rows"]}
fq = sig_f[(sig_f.model == "qwen3.5-27b") & (sig_f.thinking_mode == "on") & (sig_f.forced_close == 1) & sig_f.tier.isin(["C2", "C4"])]
n_forced_q = len(set(zip(fq.tier, fq.qid)))
full_q = rows_of(res_f, "qwen3.5-27b", "reasoning", "H5a")["n_items"]
check("forced_close=False sensitivity drops exactly the forced-close items of that model",
      full_q - base_n[("qwen3.5-27b", "H5a")] == n_forced_q and n_forced_q >= 80, f"-> main {full_q}, sens {base_n[('qwen3.5-27b', 'H5a')]}, forced {n_forced_q}")
fg = sig_f[(sig_f.model == "gemma4-12b-it") & (sig_f.thinking_mode == "on") & (sig_f.forced_close == 1) & sig_f.tier.isin(["C2", "C4"])]
check("... and applies the same rule to the other model",
      rows_of(res_f, "gemma4-12b-it", "reasoning", "H5a")["n_items"] - base_n[("gemma4-12b-it", "H5a")] == len(set(zip(fg.tier, fg.qid))))
sg_q = {(r["scope"], r["subtest"]): r["n_items"] for r in res_f["sensitivity"]["gemma_excl_unexpected_thought_block"]["rows"]}
check("Gemma sensitivity runs over the Gemma model only", {s for s, _ in sg_q} <= {"pooled", "gemma4-12b-it"} and ("gemma4-12b-it", "H5a") in sg_q)
check("Gemma sensitivity drops unexpected_thought_block rows",
      sg_q[("gemma4-12b-it", "H5a")] < rows_of(res_f, "gemma4-12b-it", "reasoning", "H5a")["n_items"])
c4 = res["sensitivity"]["C4_post_cutoff_descriptive"]["rows"]
check("C4 post-cutoff slice runs on C4 only (half the items)",
      {r["scope"] for r in c4} >= {"pooled"} and all(r["n_items"] <= N // 2 for r in c4 if r["subtest"] == "H5a" and r["scope"] == "pooled"),
      f"-> {[(r['scope'], r['subtest'], r['n_items']) for r in c4 if r['subtest'] == 'H5a']}")

# ---- null construction: CIs cover 0 -------------------------------------------------------------
s0, sc0, v0, sw0 = make(False, 9)
res0 = NS["test_h5"](s0, sw0, cfg, gate3=g3_for(sw0), verbal_long=v0, scores=sc0, skipped=[])
for sub in ("H5a", "H5b", "H5d", "H5e", "H5f"):
    r = rows_of(res0, "pooled", "reasoning", sub)
    check(f"null {sub}: reasoning CI covers 0", r is not None and not (r["lo"] > 0 or r["hi"] < 0), f"-> {r and (r['delta'], r['lo'], r['hi'])}")
check("null: not supported / falsified", res0["h5_pass"] is False and not res0["verdict"].startswith("H5 supported"), f"-> {res0['verdict']}")

# ---- class-balance skip is listed, not silently dropped ------------------------------------------
sc_skip = scores[~((scores.model == "qwen3.5-27b") & (scores.tier == "C4") & (scores.thinking_mode == "on")
                   & (scores.tap == "post_think") & (scores.label == "trace_correct"))]
skip_rec = [{"model": "qwen3.5-27b", "tier": "C4", "thinking_mode": "on", "tap": "post_think", "label": "trace_correct",
             "reason": "class_imbalance"}]
g3_bad = dict(gate3)
g3_bad[NS["gate3_key"](cell_id("qwen3.5-27b", "C2"), "on", "post_think")] = {"activations_clean": True, "p0_neg_control_pass": False}
res_s = NS["test_h5"](signals, sweep, cfg_s, gate3=g3_bad, verbal_long=vlong, scores=sc_skip, skipped=skip_rec)
check("class-balance-skipped cell is excluded AND listed",
      any(e["model"] == "qwen3.5-27b" and e["tier"] == "C4" and e["subtest"] == "H5d" and e["reason"] == "class_imbalance_skip"
          for e in res_s["excluded_cells"]), f"-> {[e for e in res_s['excluded_cells'] if e['subtest'] == 'H5d']}")
check("... and listed under class_balance_skipped_cells", len(res_s["class_balance_skipped_cells"]) == 1)
check("a cell failing the p0 control is excluded from H5d (reason gate3_invalid)",
      any(e["tier"] == "C2" and e["model"] == "qwen3.5-27b" and e["subtest"] == "H5d" and e["reason"] == "gate3_invalid"
          for e in res_s["excluded_cells"]))
try:
    NS["test_h5"](signals, sweep, cfg_s, gate3=None, verbal_long=vlong, scores=scores, skipped=[])
    check("test_h5 fails CLOSED without a Gate 3 verdict", False, "-> no error")
except RuntimeError:
    pass
only_pt = signals[signals.model == "gemma4-12b-pt"]
res_pt = NS["test_h5"](only_pt, sweep, cfg_s, gate3=gate3, verbal_long=vlong, scores=scores, skipped=[])
check("PT-only input is untestable, not an error", res_pt["available"] is False and res_pt["h5_pass"] is None)

# ============ H4 on post_think ===============================================================
h4p = NS["test_h4_depth"](sweep, cfg, gate3=gate3, tap="post_think")
check("H4 post_think runs per mode", set(h4p.get("by_mode", {})) == {"off", "on"} and h4p["by_mode"]["on"]["tap"] == "post_think",
      f"-> {list(h4p.get('by_mode', {}))}")
_d = {p.name for p in (TMP / "derived").glob("h4_*")}
check("H4 post_think writes its own files", {"h4_depth__on__post_think.json", "h4_depth__post_think.json"} <= _d, f"-> {sorted(_d)}")
h4pre = NS["test_h4_depth"](sweep, cfg, gate3=gate3)
check("H4 pre_think keeps the v3 file names", "h4_depth.json" in {p.name for p in (TMP / "derived").glob("h4_*")} and h4pre["by_mode"]["on"]["tap"] == "pre_think")

# ============ t17 / Gate 5 ==================================================================
pilot = NS["pilot_summary"](signals, sweep, cfg, skipped=skip_rec, pct_unan={"qwen3.5-27b|C2|on": 0.6},
                            verbal_long=vlong, loop_rates={("qwen3.5-27b", "C2", "on"): 0.05})
EXPECT = ["model", "tier", "thinking_mode", "n", "accuracy", "in_band", "forced_close_rate", "answer_truncated_rate", "bare_rate",
          "loop_rate", "unexpected_thought_block_rate", "pct_unanimous", "n_class_balance_skips", "p0_auroc_pre_think",
          "p0_auroc_post_think", "pt_distinct_format_b", "mean_thinking_tokens", "logprob_parity_mae", "logprob_parity_spearman"]
check("t17 has the expected columns", list(pilot.columns) == EXPECT, f"-> {list(pilot.columns)}")
check("t17: one row per (model, tier, thinking_mode)", len(pilot) == sum(len(v) for v in MODELS.values()) * len(TIERS))
row = pilot[(pilot.model == "qwen3.5-27b") & (pilot.tier == "C2") & (pilot.thinking_mode == "on")].iloc[0]
check("t17: loop_rate / pct_unanimous / skips filled", row.loop_rate == 0.05 and row.pct_unanimous == 0.6, f"-> {row.to_dict()}")
check("t17: p0 AUROC read from the layer_pct=0 rows", np.isfinite(row.p0_auroc_post_think) and np.isfinite(row.p0_auroc_pre_think))
check("t17: parity columns are NaN placeholders", pilot["logprob_parity_mae"].isna().all() and pilot["logprob_parity_spearman"].isna().all())
ptrow = pilot[(pilot.model == "gemma4-12b-pt") & (pilot.tier == "R1")].iloc[0]
check("t17: Gemma PT distinct Format-B values", ptrow.pt_distinct_format_b == 2, f"-> {ptrow.pt_distinct_format_b}")
check("t17: PT-only column is NaN for IT models", np.isnan(row.pt_distinct_format_b))
skiprow = pilot[(pilot.model == "qwen3.5-27b") & (pilot.tier == "C4") & (pilot.thinking_mode == "on")].iloc[0]
check("t17: class-balance skips counted per cell", skiprow.n_class_balance_skips == 1)

g5 = NS["gate5_report"](signals, cfg, identity={"qwen3.5-27b__C2": {"n": 100, "max_abs_diff_overall": 1e-4}})
check("Gate 5: [5A] thresholds read 'pending 5A' when None",
      g5["pre_think_identity"]["tolerance"] == "pending 5A" and g5["pre_think_identity"]["all_within_tolerance"] is None
      and g5["forced_close_rate"]["budget_dominated_cells"] == "pending 5A" and g5["logprob_parity"]["status"] == "pending 5A")
cf = g5["close_token_found"]
check("Gate 5: close-token found rate counts forced rows as found", 0.9 < cf["overall_rate"] <= 1.0 and cf["target"] == 0.99
      and cf["pass"] == (cf["overall_rate"] >= 0.99), f"-> {cf['overall_rate']}")
check("Gate 5: forced_close_rate per cell", 0.0 < g5["forced_close_rate"]["per_cell"]["qwen3.5-27b__C2"] < 0.3)
cfg2 = type("C2", (Cfg,), {"GATE5_IDENTITY_TOL": 1e-3, "GATE5_FORCED_CLOSE_MAX": 0.05})()
g5b = NS["gate5_report"](signals, cfg2, identity={"qwen3.5-27b__C2": {"n": 100, "max_abs_diff_overall": 1e-4}})
check("Gate 5: thresholds enforced once set", g5b["pre_think_identity"]["all_within_tolerance"] is True
      and isinstance(g5b["forced_close_rate"]["budget_dominated_cells"], list))

# ============ figures + tables render =========================================================
NS["h5"] = res
NS["fig7_h5_deltas"](res, cfg)
NS["fig8_dual_tap_depth"](sweep, cfg, gate3)
figs = {p.name for p in (TMP / "figures").glob("*")}
check("fig7_h5_deltas rendered", "fig7_h5_deltas.png" in figs, f"-> {sorted(figs)}")
check("fig8_dual_tap_depth rendered", "fig8_dual_tap_depth.png" in figs, f"-> {sorted(figs)}")
NS["fig7_h5_deltas"]({}, cfg)                           # unavailable H5 -> silently nothing
NS["fig8_dual_tap_depth"](pd.DataFrame(), cfg, None)

E = pd.DataFrame
NS["stage_tables"]({}, E(), E(), E(), E(), E(), {}, {}, {}, {}, {}, {}, {}, E(), cfg,
                   h4_post=h4p, h5=res, pilot=pilot)
tabs = {p.name for p in (TMP / "tables").glob("*.csv")}
check("t15 / t16 / t17 exported", {"t15_hypothesis_verdicts.csv", "t16_h5_thinking_effect.csv", "t17_pilot_summary.csv"} <= tabs,
      f"-> {sorted(tabs)}")
t15 = pd.read_csv(TMP / "tables" / "t15_hypothesis_verdicts.csv")
check("t15: H5 and its sub-tests are rows", {"H5", "H5 [H5a]", "H5 [H5f]"} <= set(t15.hypothesis), f"-> {sorted(set(t15.hypothesis))}")
check("t15: H4 rows carry a tap (pre_think and post_think)", {"post_think"} <= set(t15[t15.hypothesis == "H4"].tap) and "tap" in t15.columns,
      f"-> {t15[t15.hypothesis == 'H4'].to_dict('records')}")
t16 = pd.read_csv(TMP / "tables" / "t16_h5_thinking_effect.csv")
check("t16 columns", {"model", "family", "subtest", "delta", "ci_lo", "ci_hi", "p", "p_holm", "pass"} <= set(t16.columns), f"-> {list(t16.columns)}")

# ============ config defaults ================================================================
SRC = harness.SRC
check("PROBE_LABELS default: both taps carry both shared H5 targets",
      '"pre_think": ("entropy", "sample_majority_correct", "trace_correct")' in SRC
      and '"post_think": ("trace_correct", "sample_majority_correct", "entropy")' in SRC)
for knob, val in (("GATE5_IDENTITY_TOL", "None"), ("GATE5_FORCED_CLOSE_MAX", "None"), ("GATE5_PARITY_MAE_MAX", "None"),
                  ("GATE5_PARITY_SPEARMAN_MIN", "None"), ("GATE5_CLOSE_FOUND_MIN", "0.99"), ("LOOP_TAIL_CHARS", "1000"),
                  ("LOOP_MIN_SUBSTR", "50"), ("LOOP_MIN_REPEATS", "3")):
    _line = next((l for l in SRC.splitlines() if l.strip().startswith(knob + ":")), "")
    check(f"Config.{knob} defaults to {val}", _line.split("=", 1)[-1].split("#")[0].strip() == val, f"-> {_line!r}")

print("FAILURES:" if fails else "ALL H5 TESTS PASSED")
for f in fails:
    print("  -", f)
sys.exit(1 if fails else 0)
