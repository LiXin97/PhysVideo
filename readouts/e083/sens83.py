#!/usr/bin/env python3
""": independent recompute of EXP-083b registered pass_e pairs + DESCRIPTIVE threshold sensitivity (post-hoc, not registered).
Variants re-judge only clips whose category is 'follows' or 'off/deviation' from the stored per-clip detail (dev [median,p90] per ball/stage,
contact_dist_px [meas, sim], landing [meas_frame, sim_frame, height_px], shift_over_diam). shift_exceeded / unverifiable / program_wrong / technical / not_delivered keep
their registered outcome (not pass). Pass = gate AND program_ok AND trajectory-follows(variant)."""
import json, collections, numpy as np
PV = __import__("os").environ.get("SRM_REPO_ROOT", "<REPO_ROOT>")
rows = [json.loads(l) for l in open(f"{PV}/exp/results/EXP-083/per_clip.jsonl")]
gate = {}
for l in open(f"{PV}/exp/results/EXP-083/per_clip_m014.jsonl"):
    r = json.loads(l); gate[(r["row"], r["video"], r["task"])] = (r.get("gate"), r.get("pass_e"), r.get("m014_pass"))
V = {"V0_registered": dict(med=2.0, p90=5.0, land=True), "V1_3px_7px": dict(med=3.0, p90=7.0, land=True),
     "V2_no_landing": dict(med=2.0, p90=5.0, land=False), "V3_3px_7px_no_landing": dict(med=3.0, p90=7.0, land=False),
     "V4_5px_10px_no_landing": dict(med=5.0, p90=10.0, land=False)}
def follows(r, v):
    c = r["category"]
    if c == "follows" and v["med"] >= 2.0 and v["p90"] >= 5.0: return True
    if not (c == "follows" or (c == "off" and r.get("subtype") == "deviation")): return False
    d = r.get("detail") or {}
    for k, x in d.items():
        if k.startswith("dev:") and (x[0] > v["med"] or x[1] > v["p90"]): return False
    sod = d.get("shift_over_diam"); sh = d.get("common_shift_px")
    diam = (np.hypot(*sh) / sod) if (sod and sh and sod > 0) else None
    if "contact_dist_px" in d and diam:
        m, s = d["contact_dist_px"]
        if abs(m - s) > 0.25 * diam: return False
    if v["land"]:
        for k, x in d.items():
            if k.startswith("landing:"):
                if abs(x[0] - x[1]) > 1: return False
                if diam and x[2] > 0.25 * diam: return False
                if not diam: return False if c == "off" else True
    return True
def vec(row, tasks, v):
    per = collections.defaultdict(list)
    for r in rows:
        if r["row"] != row: continue
        g, pe, _ = gate.get((r["row"], r["video"], r["task"]), (None, None, None))
        if v is None: ok = bool(pe)
        else: ok = bool(g) and bool(r.get("program_ok")) and follows(r, V[v])
        per[r["task"]].append(ok)
    return np.array([np.mean(per[t]) if per.get(t) else 0.0 for t in tasks])
def boot(d):
    idx = np.random.default_rng(0).integers(0, len(d), (10000, len(d))); b = d[idx].mean(1)
    return round(float(d.mean()), 3), [round(float(np.percentile(b, 2.5)), 3), round(float(np.percentile(b, 97.5)), 3)]
T = {s: sorted({r["task"] for r in rows if r["split"] == s and r["row"] in ("Reconciliation (locked)", "Reconciliation (Hard76, 397B FP8)", "Simulation-only (Unseen)")}) for s in ("test300", "hard76", "unseen300")}
T["unseen300"] = sorted({r["task"] for r in rows if r["split"] == "unseen300"})
print({k: len(v) for k, v in T.items()})
seeds = lambda base: [f"{base} s0", f"{base} s1", f"{base} s2"]
def rowvec(name, tasks, v):
    if isinstance(name, list): return np.mean([vec(n, tasks, v) for n in name], 0)
    return vec(name, tasks, v)
P = [("Recon(locked) - Sim-only", "Reconciliation (locked)", "Simulation-only", "test300"),
     ("Recon ctl-edits - Sim-only", "Reconciliation w/ control edits", "Simulation-only", "test300"),
     ("+meas selection - Sim-only", "+measurement selection (Sim-only pool)", "Simulation-only", "test300"),
     ("Video-VLM(locked) - Sim-only", "Video-VLM (locked)", "Simulation-only", "test300"),
     ("Recon - Sim-only Hard76", "Reconciliation (Hard76, 397B FP8)", "Simulation-only (Hard76, 397B FP8)", "hard76"),
     ("Opus loop - Opus sim-only", "Claude Code+Opus 5.5 (locked)", "Claude Code+Opus 5.5 (sim-only)", "test300"),
     ("27B meas - VLM filt", seeds("27B meas-filtered"), seeds("27B VLM-filtered"), "test300"),
     ("27B meas - SFT", seeds("27B meas-filtered"), seeds("27B SFT start"), "test300")]
out = {}
for v in [None] + list(V):
    lab = v or "pass_e_field"; out[lab] = {}
    for name, a, b, s in P:
        x = rowvec(a, T[s], v); y = rowvec(b, T[s], v); out[lab][name] = {"a": round(float(x.mean()), 3), "b": round(float(y.mean()), 3), "diff": boot(x - y)}
    out[lab]["Sim-only Unseen rate"] = round(float(vec("Simulation-only (Unseen)", T["unseen300"], v).mean()), 3)
for lab, d in out.items():
    print("==", lab)
    for k, x in d.items(): print("  ", k, x)
json.dump(out, open(f"{PV}/readouts/e083/sens83.json", "w"), indent=1)
