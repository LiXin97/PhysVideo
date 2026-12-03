#!/usr/bin/env python3
"""EXP-091 readout (spec exp/queue/EXP-091.md sec. 4). Run ONLY after selection.json is committed (checks selection.sha256 against the file).
Held-out 64: human = annotator 1 (fit 1 / unfit 0; cant_tell excluded, count reported); model = selected setting, p_fit >= tau -> fit; model cant_tell (G / C answer) or missing p_fit counts as disagreement
(for GC the label is the p_fit mean >= tau; cant_tell answers of G / C are counted, not used). Agreement and Cohen kappa, task-free item bootstrap 10,000, default_rng(0), 95%.
QC 20: qc_right correct iff model fit, qc_wrong correct iff model unfit. 280 analysis clips: model label H_m (0/1) for all; partial Spearman rho(M, H_m | F_peak) (v3_plan sec. 4 formula; spline5 alongside) with the
task-clustered bootstrap of tools/exp003c/summary.py (cluster_boot, A1.boot_idx seed 0, 10,000); M, F_peak = EXP-003/pack_v1/clips.jsonl by item_code; measurer 'fit' = pass and measure_status ok.
Human answers are read for the held-out items only here (the calibration ones were read in select_calib.py)."""
import hashlib, importlib.util, json, math, os, sys
import numpy as np
PV = os.environ.get("SRM_REPO_ROOT", "<REPO_ROOT>"); CK = os.environ.get("SRM_RUNS_ROOT", "<RUNS_ROOT>"); OUT = f"{PV}/exp/results/EXP-091"
body = open(f"{OUT}/selection.json").read()
assert hashlib.sha256(body.encode()).hexdigest() == open(f"{OUT}/selection.sha256").read().strip(), "selection.json changed"
sel = json.loads(body); SET, TAU = sel["setting"], sel["tau"]
sp = json.load(open(f"{PV}/readouts/annot_h300_rules/d_model/split91.json"))
sys.argv = ["x"]; s = importlib.util.spec_from_file_location("sm", f"{PV}/tools/exp003c/summary.py"); SM = importlib.util.module_from_spec(s); s.loader.exec_module(SM)
raw = {"G": {}, "C": {}}
for k, fs in (("G", ["raw_G", "raw_G2"]), ("C", ["raw_C"])):
    for f in fs:
        for l in open(f"{CK}/EXP-091/{f}.jsonl"):
            x = json.loads(l)
            if x["parsed"]: raw[k].setdefault(x["item_code"], x["parsed"])
def pf(c):
    if SET == "GC": return (raw["G"][c]["p_fit"] + raw["C"][c]["p_fit"]) / 2 if c in raw["G"] and c in raw["C"] else None
    return raw[SET][c]["p_fit"] if c in raw[SET] else None
def ans_ct(c): return any(raw[k].get(c, {}).get("answer") == "cant_tell" for k in (("G", "C") if SET == "GC" else (SET,)))
def lab(c):
    p = pf(c); return None if p is None else int(p >= TAU)
L = {json.loads(l)["item_code"]: json.loads(l) for l in open(f"{PV}/exp/results/EXP-003c/h300_list.jsonl")}
HELD = set(sp["held_out"]); human = {}
for l in open(f"{CK}/ANNOT-returns/20261104/submissions.jsonl"):
    r = json.loads(l)
    if r["task"] == "h300v3" and r["annotator"] == 1 and r["item_code"] in HELD: human[r["item_code"]] = r["answer"][0]["answer"]
assert set(human) == HELD
rng = np.random.default_rng(0)
used = sorted(c for c in HELD if human[c] in ("fit", "unfit")); y = np.array([int(human[c] == "fit") for c in used])
pred = np.array([lab(c) if lab(c) is not None else 1 - yy for c, yy in zip(used, y)])   # missing p_fit = disagree
def kap(p, t):
    po = (p == t).mean(); pe = p.mean() * t.mean() + (1 - p.mean()) * (1 - t.mean()); return (po - pe) / (1 - pe) if pe < 1 else math.nan
idx = rng.integers(0, len(used), (10000, len(used))); ag = np.array([(pred[i] == y[i]).mean() for i in idx]); kk = np.array([kap(pred[i], y[i]) for i in idx]); kk = kk[~np.isnan(kk)]
held = {"n_held_out": len(HELD), "human_cant_tell_excluded": len(HELD) - len(used), "n_used": len(used), "human_fit_share": float(y.mean()),
        "agreement": float((pred == y).mean()), "agreement_ci95": [float(np.percentile(ag, 2.5)), float(np.percentile(ag, 97.5))],
        "kappa": float(kap(pred, y)), "kappa_ci95": [float(np.percentile(kk, 2.5)), float(np.percentile(kk, 97.5))], "n_nan_kappa_boot": int(10000 - len(kk)),
        "model_missing_p_fit": sum(pf(c) is None for c in used), "model_cant_tell_answers_in_used": sum(ans_ct(c) for c in used), "model_fit_share": float(np.mean([lab(c) for c in used if lab(c) is not None]))}
qc = [c for c in sp["qc"]]; qok = [(L[c]["role"] == "qc_right" and lab(c) == 1) or (L[c]["role"] == "qc_wrong" and lab(c) == 0) for c in qc]
qcr = {"n": len(qc), "correct": int(sum(qok)), "pass_14": bool(sum(qok) >= 14), "model_cant_tell_answers": sum(ans_ct(c) for c in qc)}
P = {json.loads(l)["item_code"]: json.loads(l) for l in open(f"{PV}/exp/results/EXP-003/pack_v1/clips.jsonl")}
ana = [c for c, r in L.items() if r["role"] == "analysis"]
rows = [{"item_code": c, "task_id": L[c]["task_id"], "M": P[c]["M"], "F_peak": P[c]["F_peak"], "H_m": lab(c), "meas_fit": int(bool(P[c]["pass"]) and P[c]["measure_status"] == "ok")} for c in ana]
with open(f"{OUT}/labels_all.jsonl", "w") as f:
    for c in sorted(set(ana) | set(sp["qc"])):
        f.write(json.dumps({"item_code": c, "role": L[c]["role"], "setting": SET, "tau": TAU, "p_fit": pf(c), "H_m": lab(c), "G": raw["G"].get(c), "C": raw["C"].get(c)}) + "\n")
used_rows = [r for r in rows if r["H_m"] is not None]
tri = SM.triple_block(used_rows, "H_m"); spl = SM.spline_block(used_rows, "H_m")
mr = [r for r in used_rows]
M = np.array([r["M"] for r in mr]); F = np.array([r["F_peak"] for r in mr]); H = np.array([r["H_m"] for r in mr]); mf = np.array([r["meas_fit"] for r in mr])
agm = {"n": len(mr), "agree": float((mf == H).mean()), "kappa": float(kap(H, mf)), "model_fit_share": float(H.mean()), "measurer_fit_share": float(mf.mean())}
res = {"setting": SET, "tau": TAU, "calib_kappa": sel["calib_kappa"], "selection_sha256": open(f"{OUT}/selection.sha256").read().strip(), "held_out": held, "qc20": qcr,
       "validity": {"n_analysis": len(ana), "n_with_label": len(used_rows), "partial_spearman_M_Hm_given_F": tri, "spline5_M_Hm_given_logF": spl, "rho_M_F": SM.pair_block(used_rows, "M", "F_peak")},
       "measurer_vs_model_label_all280": agm, "unreliable_flag": (not qcr["pass_14"])}
json.dump(res, open(f"{OUT}/readout_all.json.tmp", "w"), indent=1, default=float); os.replace(f"{OUT}/readout_all.json.tmp", f"{OUT}/readout_all.json")
json.dump(held, open(f"{OUT}/heldout_agreement.json", "w"), indent=1); json.dump(res["validity"] | {"measurer_vs_model": agm}, open(f"{OUT}/validity_model.json", "w"), indent=1, default=float)
print(json.dumps(res, indent=1, default=float)[:6000])
