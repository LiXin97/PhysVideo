#!/usr/bin/env python3
""" 11-04: Z1 mechanism table (card §8 row 8). Delivered-clip category shares per arm/split from EXP-083 per_clip(_3).jsonl,
ungated, fixed denominator (300 / 76); rows missing from the file count as not delivered."""
import json, collections, os
R = (os.environ.get("SRM_REPO_ROOT", "<REPO_ROOT>") + "/exp/results/EXP-083")
want = {("Reconciliation (locked)", "test300"), ("Simulation-only", "test300"), ("+measurement selection (Sim-only pool)", "test300"),
        ("Reconciliation (Unseen)", "unseen300"), ("Simulation-only (Unseen)", "unseen300"), ("+measurement selection (Unseen)", "unseen300"),
        ("Reconciliation (Hard76, 397B FP8)", "hard76"), ("Simulation-only (Hard76, 397B FP8)", "hard76")}
cnt = collections.defaultdict(collections.Counter)
for fn in ("per_clip.jsonl", "per_clip_3.jsonl"):
    for l in open(f"{R}/{fn}"):
        r = json.loads(l); k = (r["row"], r.get("split"))
        if k in want: cnt[k]["not_delivered" if (r["category"] == "not_delivered" or not r.get("video")) else r["category"]] += 1
out = {}
for k in sorted(want):
    den = 76 if k[1] == "hard76" else 300; c = cnt[k]; c["not_delivered"] += den - sum(c.values())
    out[" | ".join(k)] = {"den": den, **{a: round(100 * b / den, 1) for a, b in sorted(c.items())}}
    print(k, out[" | ".join(k)])
json.dump(out, open("mech83.json.tmp", "w"), indent=1); os.replace("mech83.json.tmp", "mech83.json")
