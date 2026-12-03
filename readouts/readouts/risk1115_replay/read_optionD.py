#!/usr/bin/env python3
""" 2026-11-15: read option D -- Hard76 verified for the cap-5 simulation-only opponent AFTER measurement picking.

Inputs (both frozen, read-only):
  ours / sim-only-without-picking : exp/results/EXP-083/per_clip_hard76_bf16.jsonl  (rows 'Reconciliation' / 'Simulation-only', 397B bf16)
 opponent + measurement picking: exp/results/EXP-061/per_clip_r8_hard76_bf16.jsonl

Denominator is the fixed 76 tasks; a task missing from a file, or not delivered, counts as a failure.
CAVEAT carried with every number: R8's clips were measured with code, while run_e's gate is frozen at
(same m0.1.4.json byte-for-byte; measure.py/fits.py differ). Not a same-version comparison.

Paired task-level bootstrap, 10,000 resamples, 95%, the project's boot_ci (seed 0).
"""
import json, sys, collections
PV = __import__("os").environ.get("SRM_REPO_ROOT", "<REPO_ROOT>")
sys.path.insert(0, PV + "")
from srm.exp001 import boot_ci

jl = lambda p: [json.loads(l) for l in open(p) if l.strip()]
OURS = PV + "/exp/results/EXP-083/per_clip_hard76_bf16.jsonl"
R8 = PV + "/exp/results/EXP-061/per_clip_r8_hard76_bf16.jsonl"

rows = jl(OURS)
arms = {}
for r in rows:
    arms.setdefault(r["row"], {})[r["task"]] = r
r8 = {r["task"]: r for r in jl(R8)}

tasks = sorted(set(arms["Reconciliation (Hard76, 397B bf16)"]))
print(f"tasks (fixed denominator): {len(tasks)}")

def vec(d):
    return [1.0 if (d.get(t, {}).get("pass_e") is True) else 0.0 for t in tasks]

named = {
    "Ours (reconciliation)": vec(arms["Reconciliation (Hard76, 397B bf16)"]),
    "Sim-only, its own pick": vec(arms["Simulation-only (Hard76, 397B bf16)"]),
    "Sim-only + measurement picking (option D, cap 5)": vec(r8),
}
print("\nverified (pass_e) rates on the 76 hard tasks:")
for k, v in named.items():
    print(f"  {k:44s} {int(sum(v)):3d}/{len(v)} = {100*sum(v)/len(v):5.1f}%")

print("\npaired differences (ours minus the other arm), 95% bootstrap CI in points:")
o = named["Ours (reconciliation)"]
for k in ["Sim-only + measurement picking (option D, cap 5)", "Sim-only, its own pick"]:
    v = named[k]
    d = [100 * (a - b) for a, b in zip(o, v)]
    lo, hi = boot_ci(d)
    mean = sum(d) / len(d)
    win = sum(1 for x in d if x > 0); lose = sum(1 for x in d if x < 0)
    flag = "interval excludes 0" if (lo > 0 or hi < 0) else "interval includes 0 (not detected)"
    print(f"  ours - [{k}] = {mean:+5.1f} [{lo:+5.1f}, {hi:+5.1f}]  ours-only-pass {win}, other-only-pass {lose}  -> {flag}")

print("\nopponent's delivery categories (its own counts, R8):")
c = collections.Counter(r.get("category") for r in r8.values())
for k in sorted(c, key=str):
    print(f"  {k:16s} {c[k]:3d}")
print("\nreminder: R8 clips measured with <RUN_COMMIT>; run_e gate frozen at <RUN_COMMIT> -- different versions.")
