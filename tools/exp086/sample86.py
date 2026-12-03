#!/usr/bin/env python3
"""EXP-086 sample (2026-11-04; spec exp/queue/EXP-086.md section 2). All 300 Unseen tasks (sorted task ids, as in EXP-085 panels85.py).
T2V clip per task = the clip with the highest EXP-052 vlm score among the 8 (errors dropped); ties broken by ONE stream numpy default_rng(86),
one draw per task in task order (rng.integers(0, n_tied), also when n_tied == 1, same as EXP-085); no scored clip at all -> clip 1, tied_top_n = 1.
Also lists, per task, whether the Recon (A_locked) delivered clip already has an m-alt-v2 reading in CK/EXP-052/offline/malt_*.jsonl.
Writes exp/results/EXP-086/sample.jsonl."""
import glob, json, os
import numpy as np
PV = os.environ.get("SRM_REPO_ROOT", "<REPO_ROOT>"); CK = (os.environ.get("SRM_RUNS_ROOT", "<RUNS_ROOT>") + "/EXP-052"); OUT = f"{PV}/exp/results/EXP-086"
picks = json.load(open(f"{PV}/exp/results/EXP-052/readout_052.json"))["picks"]; tasks = sorted(picks); assert len(tasks) == 300
rng = np.random.default_rng(86)
vl = {}
for l in open(f"{CK}/t2v/vlm_scores.jsonl"):
    r = json.loads(l); vl[r["video_id"]] = None if r.get("error") else r.get("vlm_score")
malt = {json.loads(l)["video_id"] for f in glob.glob(f"{CK}/offline/malt_*.jsonl") for l in open(f) if l.strip()}
rows = []
for t in tasks:
    vids = [f"{t}__t2v{k}" for k in range(1, 9)]; ok = [(v, vl.get(v)) for v in vids if vl.get(v) is not None]
    if ok:
        top = max(s for _, s in ok); tied = [v for v, s in ok if s == top]; v = tied[int(rng.integers(0, len(tied)))]
    else:
        tied = [vids[0]]; v = vids[0]
    rv = picks[t]["alocked"]
    rows.append({"task": t, "family": t.split("-")[0], "video_id": v, "tied_top_n": len(tied), "vlm_top": (max(s for _, s in ok) if ok else None),
                 "n_vlm_scored": len(ok), "recon_video_id": rv, "recon_malt_reading": bool(rv and rv in malt)})
os.makedirs(OUT, exist_ok=True)
with open(f"{OUT}/sample.jsonl.tmp", "w") as f:
    f.write(json.dumps({"_header": "EXP-086 sample, numpy default_rng(86), one stream in sorted-task order; see tools/exp086/sample86.py"}) + "\n")
    f.write("".join(json.dumps(r) + "\n" for r in rows))
os.replace(f"{OUT}/sample.jsonl.tmp", f"{OUT}/sample.jsonl")
print("rows", len(rows), "no vlm score at all", sum(1 for r in rows if r["n_vlm_scored"] == 0), "recon without m-alt reading", sum(1 for r in rows if not r["recon_malt_reading"]),
      "tied>1", sum(1 for r in rows if r["tied_top_n"] > 1))
