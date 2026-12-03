# tab4_floor_ceiling (2026-11-10): supp. tab:s-27b-test row "Filter: measured video, main pool" (rft31_meas_hard, "27B_trained" in
# exp/results/EXP-057/readout_20261103/tab4_27B.json; NOT R2). Same loader and S_drop convention as rows/extract27b.py (helper):
# earliest ok bill per task, score row by episode_id, clip index clip_index_readout.json, task dropped if any seed's delivered clip is
# missing; 3 seeds, weight 1/3. Writes rows/q27_trained__test300.jsonl (new key; existing keys untouched).
import sys, os, json
PV = os.environ.get("SRM_REPO_ROOT", "<REPO_ROOT>"); CK = os.environ.get("SRM_RUNS_ROOT", "<RUNS_ROOT>")
EXPD = f"{CK}/EXP-004"; E57 = f"{CK}/EXP-057"
sys.path.insert(0, f"{PV}")
from srm.consts import PRIMARY
from srm.tolerance import within
from decimal import Decimal, ROUND_HALF_UP
OUT = f"{PV}/readouts/tab4_floor_ceiling/rows"
jl = lambda p: [json.loads(l) for l in open(p) if l.strip()]
hu = lambda x: str(Decimal(repr(round(float(x), 9))).quantize(Decimal("0.1"), ROUND_HALF_UP))
CL = set(json.load(open(f"{E57}/clip_index_readout.json")))
RUNS = [f"e57-test300-rft31_meas_hard-s{k}-o{o}" for k, o in enumerate((0, 1000, 2000))]
_h = {}
hid = lambda t: _h.setdefault(t, json.load(open(f"{PV}/data/physspec/v1/hidden/{t.split('-')[1]}/{t}.json")))


def load(run):
    E = f"{EXPD}/{run}/episodes"; sc = {r["episode_id"]: r for r in jl(f"{EXPD}/{run}/scores.jsonl")}
    best = {}
    for e in sorted(os.listdir(E)):
        d = f"{E}/{e}"
        try:
            am = json.load(open(d + "/agent_meta.json")); bp = d + "/bill.json"
            if am.get("status") != "ok" or not os.path.exists(bp):
                continue
            m = os.path.getmtime(bp); b = json.load(open(bp))
        except Exception:
            continue
        t = b["task_id"]
        if t not in best or m < best[t][0]:
            best[t] = (m, e, b)
    rows = {}
    for t, (m, e, b) in best.items():
        s = sc[e]; fin = b.get("final") or {}
        vid = fin.get("video_id") if isinstance(fin, dict) else None
        rows[t] = {"s": s, "ep": e, "vid": vid, "run": run, "missing_clip": bool(s["delivered"] and (vid is None or vid not in CL))}
    return rows


runs = [load(r) for r in RUNS]
tasks = sorted(set(runs[0]) & set(runs[1]) & set(runs[2]))
assert len(tasks) == 300 and all(len(x) == 300 for x in runs), [len(x) for x in runs]
drop = {t for t in tasks if any(x[t]["missing_clip"] for x in runs)}
recs = []
for t in tasks:
    h = hid(t)
    for k, rr in enumerate(runs):
        r = rr[t]; s = r["s"]; pq = s.get("per_quantity") or {}
        per = {q: {"measured": (pq.get(q) or {}).get("measured"), "status": (pq.get(q) or {}).get("status", "missing"), "ref": h["key_quantities"][q]} for q in PRIMARY[h["phenomenon"]]}
        recs.append({"task_id": t, "seed": k, "weight": 1 / 3, "clip_id": r["vid"], "delivered": bool(s["delivered"] and not r["missing_clip"]), "clip_missing": r["missing_clip"],
                     "gate_pass": s.get("gate_pass"), "per_quantity": per, "pass_recorded": bool(s["pass"]), "verified_e": None, "episode_id": r["ep"], "run": r["run"],
                     "src": f"{EXPD}/{r['run']}/scores.jsonl", "s_drop": t not in drop, "versions": f"{s.get('measure_version')}|{s.get('gate_version')}"})
with open(f"{OUT}/q27_trained__test300.jsonl.tmp", "w") as f:
    f.write("".join(json.dumps(x) + "\n" for x in recs))
os.replace(f"{OUT}/q27_trained__test300.jsonl.tmp", f"{OUT}/q27_trained__test300.jsonl")
keep = [x for x in recs if x["s_drop"]]
n = len({x["task_id"] for x in keep})
bad = lambda x: (not x["delivered"]) or any(v["status"] != "ok" or v["measured"] is None for v in x["per_quantity"].values())
gated = sum(x["weight"] for x in keep if (not x["delivered"]) or (x["gate_pass"] and any(v["status"] != "ok" for v in x["per_quantity"].values())))
anyg = sum(x["weight"] for x in keep if bad(x))
nd = sum(x["weight"] for x in keep if not x["delivered"])
ps = sum(x["weight"] * x["pass_recorded"] for x in keep)
calls = sum(x["weight"] for x in keep)
print({"n_S_drop": n, "dropped": len(drop), "versions": sorted({x["versions"] for x in recs}), "pass": hu(100 * ps / n), "pass_raw": 100 * ps / n,
       "unmeas_gated": hu(100 * gated / n), "gated_cells": round(gated * 3), "unmeas_any": hu(100 * anyg / n), "any_cells": round(anyg * 3), "any_raw": 100 * anyg / n,
       "not_delivered_share": 100 * nd / n, "cells": 3 * n})
