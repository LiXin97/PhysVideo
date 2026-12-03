#!/usr/bin/env python3
""": EXP-083b registered extras. (1) sensitivity registered in 083b sec.4: tasks whose clip is 'unverifiable' in either arm dropped (paired);
(2) headline-2 inputs: does program_wrong carry trajectory detail; trajectory-follows share regardless of program_ok / gate; (3) off decomposition."""
import json, collections, numpy as np
PV = __import__("os").environ.get("SRM_REPO_ROOT", "<REPO_ROOT>")
rows = [json.loads(l) for l in open(f"{PV}/exp/results/EXP-083/per_clip.jsonl")]
pe = {(r["row"], r["video"], r["task"]): r for r in map(json.loads, open(f"{PV}/exp/results/EXP-083/per_clip_m014.jsonl"))}
def boot(d):
    idx = np.random.default_rng(0).integers(0, len(d), (10000, len(d))); b = d[idx].mean(1)
    return round(float(d.mean()), 3), [round(float(np.percentile(b, 2.5)), 3), round(float(np.percentile(b, 97.5)), 3)], len(d)
def per(row):
    m = collections.defaultdict(list)
    for r in rows:
        if r["row"] == row: m[r["task"]].append(r)
    return m
tasks = {"test300": sorted({r["task"] for r in rows if r["row"] == "Reconciliation (locked)"}), "hard76": sorted({r["task"] for r in rows if r["row"] == "Reconciliation (Hard76, 397B FP8)"})}
P = [("Recon(locked) - Sim-only", "Reconciliation (locked)", "Simulation-only", "test300"),
     ("Recon ctl-edits - Sim-only", "Reconciliation w/ control edits", "Simulation-only", "test300"),
     ("+meas selection - Sim-only", "+measurement selection (Sim-only pool)", "Simulation-only", "test300"),
     ("Recon - Sim-only Hard76", "Reconciliation (Hard76, 397B FP8)", "Simulation-only (Hard76, 397B FP8)", "hard76"),
     ("Opus loop - Opus sim-only", "Claude Code+Opus 5.5 (locked)", "Claude Code+Opus 5.5 (sim-only)", "test300")]
print("(1) unverifiable-dropped sensitivity (registered):")
for name, a, b, s in P:
    A, B = per(a), per(b); keep = [t for t in tasks[s] if not any(r["category"] == "unverifiable" for r in A.get(t, []) + B.get(t, []))]
    x = np.array([np.mean([bool(pe[(a, r["video"], t)]["pass_e"]) for r in A[t]]) if A.get(t) else 0.0 for t in keep])
    y = np.array([np.mean([bool(pe[(b, r["video"], t)]["pass_e"]) for r in B[t]]) if B.get(t) else 0.0 for t in keep])
    print("  ", name, boot(x - y), "rates", round(x.mean(), 3), round(y.mean(), 3))
print("(2) program_wrong detail keys sample:")
pw = [r for r in rows if r["category"] == "program_wrong" and r["row"] == "Reconciliation (locked)"]
print("   n", len(pw), "with dev fields", sum(any(k.startswith("dev:") for k in (r.get("detail") or {})) for r in pw), "reasons sample", pw[0].get("reasons"), "keys", sorted(pw[0].keys()) if pw else None)
print("(3) off decomposition and follow-share (delivered clips, no gate, no program check where available):")
for row in ("Reconciliation (locked)", "Simulation-only", "Reconciliation (Hard76, 397B FP8)", "Simulation-only (Hard76, 397B FP8)", "Simulation-only (Unseen)"):
    rs = [r for r in rows if r["row"] == row and r["category"] != "not_delivered"]
    c = collections.Counter()
    for r in rs:
        if r["category"] != "off": c[r["category"]] += 1; continue
        if r.get("subtype") == "shift_exceeded": c["off:shift_exceeded"] += 1; continue
        land = any("landing" in s for s in (r.get("reasons") or [])); traj = any(("median" in s) or ("contact" in s) for s in (r.get("reasons") or []))
        c["off:landing_only" if land and not traj else "off:trajectory" if traj and not land else "off:both"] += 1
    n = len(rs); print("  ", row, "delivered", n, {k: f"{v} ({v/n:.1%})" for k, v in sorted(c.items())})
