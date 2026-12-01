"""Phase 4a: the analysis is keyed on (model, tier, thinking_mode).

Synthetic two-mode data. Checks: joins do not multiply rows, per-mode H0/H1/H2/H4 results exist
for both modes, H1's complete-case Murphy decomposition adds up and its delta-resolution CI is
computed, H3 loops over pairs and marks a missing / collapsed pair untestable, display names, the
is_post_cutoff contamination flag, and the regression covariates (included / dropped).
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
from harness import NS, WRITES

fails = []


def check(n, c, e=""):
    if not c:
        fails.append(f"{n} {e}")


class Cfg:
    SEED = 7; QUADRANT_THRESHOLD = 0.5; N_BOOTSTRAP = 200; BOOTSTRAP_CI = 0.95
    ECE_BINS = 10; MURPHY_BINS = 10; GATE1_AGREEMENT = 0.95; HLR_METHOD = "cluster_robust"
    AUROC_GATE = 0.65; GATE3_ENFORCE = True; MIN_DISTINCT_VERBAL = 3
    CALIBRATOR = "auto"; ISOTONIC_MIN_N = 200; GROUND_TRUTH_VARIANT = "EXTRACT"
    GATE2_SPEARMAN = 0.5; H4_ONSET_RULE = "two_consecutive"
    H3_PAIRS = (("gemma4-12b-pt", "gemma4-12b-it"), ("gemma4-31b-pt", "gemma4-31b-it"))
    PERCENTILES = (0, 25, 50, 75, 100)


cfg = Cfg()
rng = np.random.default_rng(3)

# ============ display names ===============================================
sn = NS["short_model_name"]
for k, v in {"qwen3.5-27b": "Q3.5-27B", "qwen3.8-27b": "Q3.8-27B", "gemma4-31b-it": "G4-31B-IT",
             "gemma4-12b-pt": "G4-12B-PT", "qwen3.5-0.8b": "Q3.5-0.8B",
             "llama-3-8b": "llama-3-8b", "": ""}.items():
    check(f"short_model_name({k!r})", sn(k) == v, f"-> {sn(k)!r}")

# ============ cell_key / mode helpers ======================================
ck = NS["cell_key"]
check("cell_key off == cell_id (v3 key)", ck("m", "R1", "off") == NS["cell_id"]("m", "R1") == "m__R1")
check("cell_key on gets a suffix", ck("m", "R1", "on") == "m__R1__on")
check("cell_key == gate3_key", ck("m", "R1", "on") == NS["gate3_key"]("m__R1", "on"))
check("modes_of: no column -> ['off']", NS["modes_of"](pd.DataFrame({"a": [1]})) == ["off"])
check("modes_of: off first", NS["modes_of"](pd.DataFrame({"thinking_mode": ["on", "off", "on"]})) == ["off", "on"])

# ============ is_post_cutoff ===============================================
ipc = NS["item_post_cutoff"]
check("gemma cutoff 2025-01: AIME 2024 -> False", ipc("2025-01", 2024) is False)
check("gemma cutoff 2025-01: AIME 2025 -> True", ipc("2025-01", 2025) is True)
check("cutoff 2025-02: AIME 2025 (Feb) not after", ipc("2025-02", 2025) is False)
check("no published cutoff -> NaN", bool(np.isnan(ipc(None, 2025))))
check("no aime_year -> NaN", bool(np.isnan(ipc("2025-01", None))))
check("NaN aime_year -> NaN", bool(np.isnan(ipc("2025-01", float("nan")))))

# ============ band_for_mode ================================================
bfm = NS["band_for_mode"]
legacy = {"m__R1": {"model": "m", "tier": "R1", "in_band": True, "accuracy": 0.5}}
check("legacy verdict describes off", bfm(legacy, "m", "R1", "off") == {"in_band": True, "accuracy": 0.5})
check("legacy verdict is UNKNOWN for on", bfm(legacy, "m", "R1", "on")["in_band"] is None)
permode = {"m__R1": {"model": "m", "tier": "R1", "in_band": True, "accuracy": 0.5,
                     "modes": {"off": {"in_band": True, "accuracy": 0.5},
                               "on": {"in_band": False, "accuracy": 0.9}}}}
check("per-mode in_band differs", bfm(permode, "m", "R1", "off")["in_band"] is True
      and bfm(permode, "m", "R1", "on") == {"in_band": False, "accuracy": 0.9})
check("unknown cell -> None", bfm(permode, "zz", "R1", "off")["in_band"] is None)

# ============ assemble_signals with two modes: joins keep the row count ====
MODELS = {"gemma4-12b-it": ("off", "on"), "gemma4-12b-pt": ("off",), "qwen3.5-27b": ("off", "on")}
TIERS = ["R1", "C2", "C4"]
QN = 300
SPLIT = lambda i: "train" if i < 120 else "calibration" if i < 200 else "test"
bank = {t: [{"qid": f"{t}-q{i}", "split": SPLIT(i), "question": f"What about item {i} in 1969 ?" if i % 2 else "Who?",
             "family": NS["TIER_SPECS"][t]["family"], "answer_form": "entity",
             **({"meta": {"aime_year": 2024 if i % 2 else 2025}} if t == "C4" else {})}
        for i in range(QN)] for t in TIERS}
BUCKET_RATE = {"CERTAIN": 0.95, "FAIRLY_CONFIDENT": 0.75, "SOMEWHAT_UNSURE": 0.45, "NO_IDEA": 0.10}
g_rows, e_rows, tm_rows = [], [], []
for m, modes in MODELS.items():
    for mode in modes:
        for t in TIERS:
            for i in range(QN):
                qid = f"{t}-q{i}"
                b = list(BUCKET_RATE)[int(rng.integers(0, 4))]
                corr = int(rng.random() < BUCKET_RATE[b])
                base = dict(model=m, tier=t, thinking_mode=mode, qid=qid, split=SPLIT(i), sample_idx=0,
                            is_agreement=(i < 60), correct=corr, answer_form="entity", gold="x",
                            answer="x", grader="string")
                g_rows += [
                    {**base, "variant": "A", "confidence": float(rng.integers(0, 101)) / 100, "bucket": None, "decision": None},
                    {**base, "variant": "B", "confidence": None, "bucket": b, "decision": None},
                    {**base, "variant": "C", "confidence": None, "bucket": None,
                     "decision": "ANSWER" if rng.random() < 0.5 else "PASS"},
                    {**base, "variant": "EXTRACT", "confidence": None, "bucket": None, "decision": None},
                    {**base, "variant": "FORCED", "confidence": None, "bucket": None, "decision": None},
                ]
                e_rows.append(dict(model=m, tier=t, thinking_mode=mode, qid=qid, split=SPLIT(i),
                                   confidence_behavioral=float(rng.random()), n_clusters=2, n_valid=10))
                tm_rows.append(dict(model=m, tier=t, thinking_mode=mode, qid=qid,
                                    thinking_tokens=(0.0 if mode == "off" else float(rng.integers(100, 4000))),
                                    forced_close=float(mode == "on" and rng.random() < 0.2)))
graded, entropy, trace_meta = pd.DataFrame(g_rows), pd.DataFrame(e_rows), pd.DataFrame(tm_rows)
committed = {NS["cell_id"](m, t): {"model": m, "tier": t, "committed": True, "in_band": True, "accuracy": 0.5,
                                   "decided_on_mode": "off",
                                   "modes": {md: {"in_band": md == "off", "accuracy": 0.5 if md == "off" else 0.9}
                                             for md in modes}}
             for m, modes in MODELS.items() for t in TIERS}
signals, meta = NS["assemble_signals"](bank, graded, entropy, pd.DataFrame(), committed, cfg, gate3={},
                                       trace_meta=trace_meta)
n_expected = sum(len(modes) for modes in MODELS.values()) * len(TIERS) * QN
check("assemble keeps one row per (model, tier, thinking_mode, qid)", len(signals) == n_expected,
      f"-> {len(signals)} rows vs {n_expected} expected (a mode-less join key would multiply or collapse rows)")
check("no duplicate keys", not signals.duplicated(["model", "tier", "thinking_mode", "qid"]).any())
check("both modes present", set(signals.thinking_mode) == {"off", "on"})
check("PT model is off only", set(signals[signals.model == "gemma4-12b-pt"].thinking_mode) == {"off"})
check("behavioral joined per mode (no NaN)", signals["behavioral_raw"].notna().all(),
      f"-> {int(signals['behavioral_raw'].isna().sum())} NaN")
check("calibration meta has one entry per cell x mode",
      len(meta["cells"]) == sum(len(m_) for m_ in MODELS.values()) * len(TIERS)
      and "gemma4-12b-it__R1__on" in meta["cells"] and "gemma4-12b-it__R1" in meta["cells"],
      f"-> {sorted(meta['cells'])[:4]}")
check("bucket map per mode", "gemma4-12b-it__R1__on" in meta["bucket_map"] and "gemma4-12b-it__R1" in meta["bucket_map"])
# in_band is per MODE
ib = signals.groupby(["model", "thinking_mode"])["in_band"].agg(lambda s: set(s)).to_dict()
check("in_band per thinking mode", ib[("gemma4-12b-it", "off")] == {True} and ib[("gemma4-12b-it", "on")] == {False},
      f"-> {ib}")
pa = signals.groupby(["thinking_mode"])["pilot_accuracy"].first().to_dict()
check("pilot_accuracy per thinking mode", pa == {"off": 0.5, "on": 0.9}, f"-> {pa}")
# contamination flag
c4 = signals[signals.tier == "C4"]
gem = c4[c4.model == "gemma4-12b-it"]
check("is_post_cutoff: Gemma AIME 2024 False / 2025 True",
      bool((gem[gem.aime_year == 2024].is_post_cutoff == False).all())
      and bool((gem[gem.aime_year == 2025].is_post_cutoff == True).all()))
check("is_post_cutoff: Qwen (no cutoff) NA", bool(c4[c4.model == "qwen3.5-27b"].is_post_cutoff.isna().all()))
check("is_post_cutoff: non-C4 NA", bool(signals[signals.tier != "C4"].is_post_cutoff.isna().all()))
check("aime_year only on C4", bool(signals[signals.tier != "C4"].aime_year.isna().all()) and bool(c4.aime_year.notna().all()))
check("thinking_tokens 0 for off", bool((signals[signals.thinking_mode == "off"].thinking_tokens == 0).all()))
check("thinking_tokens varies for on", signals[signals.thinking_mode == "on"].thinking_tokens.nunique() > 10)
check("forced_close is 0/1", set(signals.forced_close.dropna().unique()) <= {0.0, 1.0})
# a v3-shaped (mode-less) frame still assembles as thinking off
sig_v3, _ = NS["assemble_signals"](bank, graded[graded.thinking_mode == "off"].drop(columns="thinking_mode"),
                                   entropy[entropy.thinking_mode == "off"].drop(columns="thinking_mode"),
                                   pd.DataFrame(), committed, cfg, gate3={})
check("mode-less inputs assemble as off", set(sig_v3.thinking_mode) == {"off"} and len(sig_v3) == len(signals[signals.thinking_mode == "off"]))

# abstention / omniscience keep the modes apart
abst = NS["abstention_split"](graded, cfg)
check("abstention per_cell keys: off = v3 key, on = suffixed",
      "gemma4-12b-it__R1" in abst["per_cell"] and "gemma4-12b-it__R1__on" in abst["per_cell"],
      f"-> {sorted(abst['per_cell'])[:4]}")
check("abstention top level is thinking-off only",
      abst["total_passes"] == abst["by_mode"]["off"]["total_passes"] and set(abst["by_mode"]) == {"off", "on"})
omni = NS["omniscience_index"](graded)
check("omniscience: one row per (model, tier, mode)", len(omni) == sum(len(m_) for m_ in MODELS.values()) * len(TIERS)
      and set(omni.thinking_mode) == {"off", "on"}, f"-> {len(omni)}")

# ============ synthetic analysis frame with real structure =================
def make_sig(informative_off=True):
    rows = []
    for m, modes in MODELS.items():
        for mode in modes:
            for t in TIERS:
                for i in range(QN):
                    if SPLIT(i) != "test":
                        continue
                    y = int(rng.random() < 0.5)
                    # discrete bin-centre values so the binned Murphy identity is exact
                    q = lambda x: float(np.floor(np.clip(x, 0, 0.999) * 10) / 10 + 0.05)
                    inf = (mode == "off" and informative_off)
                    internal = q((0.7 if y else 0.25) + rng.normal(0, 0.12)) if inf else q(rng.random())
                    rows.append(dict(model=m, tier=t, thinking_mode=mode, qid=f"{t}-q{i}", split="test",
                                     verbal_cal=q(rng.random()), behavioral_cal=q(rng.random()),
                                     internal_cal=internal, correct=y,
                                     family=NS["TIER_SPECS"][t]["family"],
                                     params_b=NS["MODEL_SPECS"][m]["params_b"], best_layer_pct=50.0,
                                     in_band=(mode == "off" or t != "R1"),
                                     thinking_tokens=(0.0 if mode == "off" else float(rng.integers(100, 4000))),
                                     forced_close=float(mode == "on" and rng.random() < 0.2),
                                     aime_year=((2024.0 if i % 2 else 2025.0) if t == "C4" else np.nan)))
    d = pd.DataFrame(rows)
    d["delta_verbal_behavioral"] = d["verbal_cal"] - d["behavioral_cal"]
    for s_ in ("verbal", "behavioral", "internal"):
        d[f"{s_}_raw"] = d[f"{s_}_cal"]
    return d


sig = make_sig()
n_before = len(sig)

# ============ H0 ===========================================================
h0 = NS["test_h0_format_agreement"](meta["verbal_long"], cfg)
check("H0 by_mode has both modes", set(h0.get("by_mode", {})) == {"off", "on"}, f"-> {list(h0)}")
check("H0 top level is the thinking-off result", h0.get("thinking_mode") == "off" and "gate2_pass" in h0)
check("H0 per-mode pairs computed", all(len(r["pairs"]) == 3 for r in h0["by_mode"].values()))

# ============ H1: per mode + complete-case ================================
h1 = NS["test_h1_signal_calibration"](sig, cfg)
check("H1 by_mode has both modes", set(h1.get("by_mode", {})) == {"off", "on"})
check("H1 top level is thinking off", h1["thinking_mode"] == "off")
for mode, r in h1["by_mode"].items():
    cc = r["complete_case"]
    check(f"H1[{mode}] complete-case n", cc["n"] == int(sig[sig.thinking_mode == mode].shape[0]),
          f"-> {cc['n']}")
    check(f"H1[{mode}] per-signal Murphy present", set(cc["per_signal"]) == {"verbal", "behavioral", "internal"})
    for s_, v in cc["per_signal"].items():
        check(f"H1[{mode}] {s_}: REL - RES + UNC == Brier",
              abs(v["brier"] - (v["reliability"] - v["resolution"] + v["uncertainty"])) < 1e-9
              and abs(v["decomposition_residual"]) < 1e-9, f"-> residual {v['decomposition_residual']}")
        check(f"H1[{mode}] {s_}: ECE at 10 and 15 bins", np.isfinite(v["ece_10"]) and np.isfinite(v["ece_15"]))
    d = cc["delta_resolution_best_minus_worst"]
    check(f"H1[{mode}] delta-resolution CI computed", np.isfinite(d["lo"]) and np.isfinite(d["hi"])
          and d["lo"] <= d["delta"] <= d["hi"] and d["n_boot"] == cfg.N_BOOTSTRAP and isinstance(d["excludes_zero"], bool),
          f"-> {d}")
    check(f"H1[{mode}] primary pass == CI excludes 0", r["h1_pass"] == d["excludes_zero"])
    check(f"H1[{mode}] secondary ECE result kept", "h1_pass_secondary_ece" in r or "ece_ranking" not in r,
          f"-> {sorted(r)[:12]}")
off_cc = h1["by_mode"]["off"]["complete_case"]["delta_resolution_best_minus_worst"]
check("H1[off] informative internal signal is the best by resolution and the CI excludes 0",
      off_cc["best"] == "internal" and off_cc["excludes_zero"] and h1["by_mode"]["off"]["h1_pass"] is True, f"-> {off_cc}")
D = NS["PATHS"]["derived"]
check("H1 file per mode written", (D / "h1_calibration.json").exists() and (D / "h1_calibration__on.json").exists())
# complete-case: knocking out ONE signal on some rows shrinks the common set
sig_nan = sig.copy()
sig_nan.loc[sig_nan.index[::4], "internal_cal"] = np.nan
h1n = NS["test_h1_signal_calibration"](sig_nan, cfg)
check("H1 complete-case drops rows missing any signal",
      all(r["complete_case"]["n"] == int(((sig_nan.thinking_mode == m_) & sig_nan.internal_cal.notna()).sum())
          for m_, r in h1n["by_mode"].items()))
check("H1 single-mode frame still returns a flat result", "by_mode" not in
      NS["test_h1_signal_calibration"](sig[sig.thinking_mode == "off"], cfg))
check("H1 input not mutated / rows preserved", len(sig) == n_before)
check("H1 no strict-parse sub-result without bare rows",
      all("h1_strict_parse_only" not in r["complete_case"] for r in h1["by_mode"].values()))
sig_pm = sig.copy()
sig_pm["parse_mode"] = np.where(np.arange(len(sig_pm)) % 5 == 0, "bare", "strict")
h1pm = NS["test_h1_signal_calibration"](sig_pm, cfg)
check("H1 h1_strict_parse_only drops bare ground-truth rows",
      all(r["complete_case"]["h1_strict_parse_only"]["n"] == int(((sig_pm.thinking_mode == m_) & (sig_pm.split == "test")
                                                                   & (sig_pm.parse_mode != "bare")).sum())
          for m_, r in h1pm["by_mode"].items()))

# ============ H2 ===========================================================
cells_off = sorted({NS["cell_id"](m, t) for m in MODELS for t in TIERS})
gate3_ok = {c: {"passes": True} for c in cells_off}
gate3_ok.update({f"{c}__on": {"passes": True} for c in cells_off})
h2 = NS["test_h2_quadrants"](sig, bank, cfg, gate1_pass=True, gate3=gate3_ok)
check("H2 by_mode has both modes", set(h2.get("by_mode", {})) == {"off", "on"})
check("H2 quadrants counted in each mode", all(r["n"] > 0 for r in h2["by_mode"].values()))
check("H2 per-mode Gate 3 keys honoured", all(r["gate3_cells_failing"] == [] for r in h2["by_mode"].values()),
      f"-> {[r['gate3_cells_failing'][:2] for r in h2['by_mode'].values()]}")
h2_off_only = NS["test_h2_quadrants"](sig, bank, cfg, gate1_pass=True,
                                      gate3={c: {"passes": True} for c in cells_off})
check("H2 on-mode cells fail when only the off Gate 3 keys passed",
      h2_off_only["by_mode"]["off"]["gate3_cells_failing"] == []
      and len(h2_off_only["by_mode"]["on"]["gate3_cells_failing"]) > 0)
check("H2 quadrants file per mode", (D / "h2_quadrants.json").exists() and (D / "h2_quadrants__on.json").exists()
      and (D / "quadrants__on.parquet").exists())

# ============ H4 ===========================================================
sw_rows = []
for m, modes in MODELS.items():
    for mode in modes:
        for t in TIERS:
            fam = NS["TIER_SPECS"][t]["family"]
            for pc in cfg.PERCENTILES:
                onset = 0 if fam == "retrieval" else (50 if mode == "off" else 25)
                sw_rows.append(dict(cell=NS["cell_id"](m, t), model=m, tier=t, thinking_mode=mode,
                                    tap="pre_think", primary=True, label="entropy", layer_pct=pc,
                                    auroc_cal=0.80 if pc >= onset else 0.52, family=fam,
                                    params_b=NS["MODEL_SPECS"][m]["params_b"], nonfinite_frac=0.0,
                                    auroc_null_p95=0.55, meets_gate=pc >= onset, beats_null=True,
                                    beats_surface=True, probe_C=1.0))
                if mode == "on":      # a post_think row must never leak into the pre_think H4
                    sw_rows.append({**sw_rows[-1], "tap": "post_think", "auroc_cal": 0.99})
sweep = pd.DataFrame(sw_rows)
g3_h4 = {NS["gate3_key"](NS["cell_id"](m, t), md): {"passes": True} for m, mm in MODELS.items() for md in mm for t in TIERS}
h4 = NS["test_h4_depth"](sweep, cfg, gate3=g3_h4)
check("H4 by_mode has both modes", set(h4.get("by_mode", {})) == {"off", "on"}, f"-> {list(h4)}")
check("H4 onsets per mode (cells x modes)",
      len(h4["by_mode"]["off"]["onsets"]) == len(MODELS) * len(TIERS)
      and len(h4["by_mode"]["on"]["onsets"]) == 2 * len(TIERS), f"-> {len(h4['by_mode']['on']['onsets'])}")
check("H4 pre_think only (post_think leak)", all(o["tap"] == "pre_think" for r in h4["by_mode"].values() for o in r["onsets"]))
check("H4 on-mode reasoning onset earlier (25 vs 50)",
      h4["by_mode"]["on"]["mean_onset_reasoning"] == 25.0 and h4["by_mode"]["off"]["mean_onset_reasoning"] == 50.0,
      f"-> {h4['by_mode']['on']['mean_onset_reasoning']}, {h4['by_mode']['off']['mean_onset_reasoning']}")
check("H4 Gate 3 per-mode: failing on-key excludes only the on cell",
      NS["test_h4_depth"](sweep, cfg, gate3={**g3_h4, "gemma4-12b-it__R1__on": {"passes": False}})
      ["by_mode"]["on"]["gate3_excluded_cells"] == ["gemma4-12b-it__R1__on"])

# ============ H3 over pairs ================================================
def h3_frame(extra_on=False, base_distinct=4):
    rows = []
    for m in ("gemma4-12b-pt", "gemma4-12b-it"):
        for t in ("R1", "C2"):
            for i in range(QN):
                if SPLIT(i) != "test":
                    continue
                v = rng.random(); o = rng.random()
                rows.append(dict(model=m, tier=t, thinking_mode="off", qid=f"{t}-q{i}", split="test",
                                 verbal_cal=v, behavioral_cal=o, internal_cal=rng.random(),
                                 correct=int(rng.random() < 0.5)))
    d = pd.DataFrame(rows)
    if extra_on:
        on = d[d.model == "gemma4-12b-it"].copy(); on["thinking_mode"] = "on"; on["verbal_cal"] = 0.99
        d = pd.concat([d, on], ignore_index=True)
    return d


h3sig = h3_frame(extra_on=True)
vl = pd.DataFrame([dict(model="gemma4-12b-pt", thinking_mode="off", variant="B", bucket=b)
                   for b in ["CERTAIN", "NO_IDEA", "FAIRLY_CONFIDENT", "SOMEWHAT_UNSURE"] * 5])
h3 = NS["test_h3_base_vs_instruct"](h3sig, {"per_cell": {}}, cfg, verbal_long=vl)
p1, p2 = "gemma4-12b-pt|gemma4-12b-it", "gemma4-31b-pt|gemma4-31b-it"
check("H3 loops over both pairs", set(h3["pairs"]) == {p1, p2}, f"-> {list(h3['pairs'])}")
check("H3 tests the present pair", h3["pairs"][p1]["available"] is True, f"-> {h3['pairs'][p1].get('reason')}")
check("H3 marks the absent pair untestable with a reason",
      h3["pairs"][p2]["available"] is False and "absent" in h3["pairs"][p2]["reason"]
      and "untestable" in h3["pairs"][p2]["verdict"], f"-> {h3['pairs'][p2]}")
check("H3 pooled summary", h3["pooled"]["n_pairs_tested"] == 1 and h3["pooled"]["n_pairs_configured"] == 2
      and p2 in h3["pooled"]["untestable"] and "delta_base_minus_instruct" in h3["pooled"])
off_only = h3sig[h3sig.thinking_mode == "off"]
h3_off = NS["test_h3_base_vs_instruct"](off_only, {"per_cell": {}}, cfg, verbal_long=vl)
check("H3 ignores thinking-on rows entirely",
      h3_off["pairs"][p1]["unwarranted_rate_instruct"] == h3["pairs"][p1]["unwarranted_rate_instruct"])
check("H3 top-level mirrors the tested pair (v3 keys)", h3["available"] is True and "hopeful_rate_base" in h3
      and h3["legacy_fields_from_pair"] == p1)
vl_bad = pd.DataFrame([dict(model="gemma4-12b-pt", thinking_mode="off", variant="B", bucket="CERTAIN")] * 30)
h3g = NS["test_h3_base_vs_instruct"](h3sig, {"per_cell": {}}, cfg, verbal_long=vl_bad)
check("H3 Gate 4 pre-check: collapsed base Format B -> untestable",
      h3g["pairs"][p1]["available"] is False and "Gate 4" in h3g["pairs"][p1]["reason"]
      and h3g["available"] is False and h3g["h3_pass"] is False, f"-> {h3g['pairs'][p1]}")

# ============ hierarchical regression covariates ===========================
hlr = NS["hierarchical_regression"](sig, cfg, bank=None)
check("HLR fits", hlr.get("available") is True and hlr.get("method") != "failed", f"-> {hlr.get('error') or hlr.get('reason')}")
fx = hlr.get("fixed_effects", [])
for c in ("thinking_mode", "thinking_tokens", "forced_close", "aime_year_z", "is_C4"):
    check(f"HLR includes {c}", c in fx, f"-> {fx}; dropped {hlr.get('covariates_dropped')}")
check("HLR no covariate dropped when all vary", hlr.get("covariates_dropped") == {}, f"-> {hlr.get('covariates_dropped')}")
check("HLR cell is (model, tier, mode)", hlr["n_cells"] == sum(len(m_) for m_ in MODELS.values()) * len(TIERS))
check("HLR in_band covariate (per mode) used", "in_band" in fx)
# off_nocot rows get their own dummy (reference = "off"), never pooled into thinking_mode=0
_nc = sig[(sig.thinking_mode == "off") & (sig.tier.str.startswith("C"))].copy()
if len(_nc):
    _nc["thinking_mode"] = "off_nocot"
    hnc = NS["hierarchical_regression"](pd.concat([sig, _nc], ignore_index=True), cfg, bank=None)
    check("HLR adds a no_cot dummy when off_nocot rows exist",
          "no_cot" in hnc.get("fixed_effects", []) and "thinking_mode" in hnc.get("fixed_effects", []),
          f"-> {hnc.get('fixed_effects')} {hnc.get('covariates_dropped')}")
check("HLR: no off_nocot rows -> no_cot neither used nor reported dropped",
      "no_cot" not in fx and "no_cot" not in (hlr.get("covariates_dropped") or {}))
# thinking-off-only data: the thinking covariates are constant and must be dropped + recorded
sig_off = sig[sig.thinking_mode == "off"].copy()
hoff = NS["hierarchical_regression"](sig_off, cfg, bank=None)
cd = hoff.get("covariates_dropped", {})
check("HLR drops constant thinking covariates", not any(c in hoff["fixed_effects"] for c in
      ("thinking_mode", "thinking_tokens", "forced_close")), f"-> {hoff['fixed_effects']}")
check("HLR records WHY they were dropped", {"thinking_mode", "thinking_tokens", "forced_close"} <= set(cd), f"-> {cd}")
check("HLR keeps aime_year when C4 has two years", "aime_year_z" in hoff["fixed_effects"])
# one AIME year only: slope unidentified -> both aime terms dropped and logged
sig_1y = sig.copy(); sig_1y["aime_year"] = np.where(sig_1y.tier == "C4", 2025.0, np.nan)
h1y = NS["hierarchical_regression"](sig_1y, cfg, bank=None)
check("HLR drops aime_year when it does not vary within C4",
      "aime_year_z" not in h1y["fixed_effects"] and "is_C4" not in h1y["fixed_effects"]
      and "aime_year" in h1y["covariates_dropped"], f"-> {h1y['fixed_effects']} {h1y['covariates_dropped']}")
# no C4 rows at all
h_noc4 = NS["hierarchical_regression"](sig[sig.tier != "C4"], cfg, bank=None)
check("HLR without C4 rows: no aime terms", "aime_year_z" not in h_noc4["fixed_effects"]
      and h_noc4["covariates_dropped"].get("aime_year"))
# unknown thinking_tokens on some rows -> left out, not coerced
sig_unk = sig.copy(); sig_unk.loc[sig_unk.index[:5], "thinking_tokens"] = np.nan
hu = NS["hierarchical_regression"](sig_unk, cfg, bank=None)
check("HLR leaves a partly-unknown covariate out",
      "thinking_tokens" not in hu["fixed_effects"] and "unknown" in hu["covariates_dropped"].get("thinking_tokens", ""),
      f"-> {hu['covariates_dropped']}")
# v3-shaped signals (no thinking_mode / trace columns at all) still fit
v3 = sig_off.drop(columns=["thinking_mode", "thinking_tokens", "forced_close", "aime_year"])
hv3 = NS["hierarchical_regression"](v3, cfg, bank=None)
check("HLR v3-shaped frame still fits", hv3.get("available") is True and hv3.get("method") != "failed",
      f"-> {hv3.get('error') or hv3.get('reason')}")

# ============ the other per-mode consumers =================================
corr = NS["correlation_table"](sig, cfg)
check("correlation table carries thinking_mode", {"off", "on"} <= set(corr.thinking_mode))
check("correlation pooled row per mode", len(corr[corr.model == "POOLED"]) == 2 * 3)
pop = NS["popularity_contrast"](sig.assign(tier=sig.tier.replace({"C2": "R2"})), pd.DataFrame(), cfg)
check("popularity per mode", set(pop.get("by_mode", {})) == {"off", "on"})
dm = NS["difficulty_matched_view"](sig, cfg)
check("difficulty-matched per mode", set(dm.get("by_mode", {})) == {"off", "on"})
check("input frame untouched by the analyses", len(sig) == n_before)

print("FAILURES:" if fails else "ALL ANALYSIS-MODES TESTS PASSED")
for f in fails:
    print("  -", f)
sys.exit(1 if fails else 0)
