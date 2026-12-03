#!/usr/bin/env python3
""" 11-05: intervals asked for (D-394). Fixed denominators, missing = fail, task bootstrap 10,000, default_rng(0), 95% percentile."""
import json, collections, numpy as np
PV = __import__("os").environ.get("SRM_REPO_ROOT", "<REPO_ROOT>")
R = [json.loads(l) for l in open(f"{PV}/exp/results/EXP-083/per_clip_m014.jsonl")]
def boot(d):
    d = np.asarray(d, float); idx = np.random.default_rng(0).integers(0, len(d), (10000, len(d))); b = d[idx].mean(1)
    return [round(100 * float(d.mean()), 2), round(100 * float(np.percentile(b, 2.5)), 2), round(100 * float(np.percentile(b, 97.5)), 2), len(d)]
def per(row, key):
    m = collections.defaultdict(list)
    for r in R:
        if r["row"] == row: m[r["task"]].append(key(r))
    return m
out = {}
A, S = "Reconciliation (Hard76, 397B FP8)", "Simulation-only (Hard76, 397B FP8)"
tasks = sorted({r["task"] for r in R if r["row"] == A}); assert len(tasks) == 76, len(tasks)
for name, key in (("m014_pass", lambda r: bool(r["m014_pass"])), ("pass_e", lambda r: bool(r["pass_e"])), ("program_wrong", lambda r: r["category"] == "program_wrong")):
    a, s = per(A, key), per(S, key)
    x = np.array([np.mean(a[t]) if a.get(t) else 0.0 for t in tasks]); y = np.array([np.mean(s[t]) if s.get(t) else 0.0 for t in tasks])
    out[f"hard76_{name}"] = {"recon": round(100 * x.mean(), 2), "sim_only": round(100 * y.mean(), 2), "diff_ci": boot(x - y)}
# C2 sealed 40 (t43hs), R2 three seeds, verified with the F_meas legality rule (D-387: s0 C2-t43hs-0030 illegal -> fail)
t40 = sorted(t for t in tasks if "t43hs" in t); assert len(t40) == 40, len(t40)
seeds = []
for s in (0, 1, 2):
    m = per(f"27B R2 s{s} (Hard76)", lambda r: bool(r["pass_e"]))
    v = np.array([np.mean(m[t]) if m.get(t) else 0.0 for t in t40])
    if s == 0: v[t40.index("C2-t43hs-0030")] = 0.0
    seeds.append(v)
seeds = np.array(seeds); out["c2_seed_rates"] = [round(100 * float(v.mean()), 2) for v in seeds]
st = per("27B SFT start (Hard76)", lambda r: bool(r["pass_e"])); start = np.array([np.mean(st[t]) if st.get(t) else 0.0 for t in t40])
out["c2_start_e_on_40"] = round(100 * start.mean(), 2)
out["c2_verified_minus_start"] = boot(seeds.mean(0) - start)
json.dump(out, open(f"{PV}/readouts/textci_1105/ci_extra.json", "w"), indent=1); print(json.dumps(out))
