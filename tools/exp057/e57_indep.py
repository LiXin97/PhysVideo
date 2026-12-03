#!/usr/bin/env python3
"""EXP-057 Tab. 4 Indep. column (11-03;: m-ind-v1.1 on the 240 single-event = non-C3 tasks of test 300, delivered clips, zero generator calls).
Pass rule = tools/exp075/e75_table.py classify() (031c): delivered AND clip present AND every PRIMARY quantity of the hidden phenomenon has status ok in the ruler reading AND bill.gate.pass (g0.1 of the delivered clip)
AND every primary quantity within the hidden tolerance (srm.tolerance.within). Not delivered / not measurable / gate fail => 0. Readings: CK/EXP-057/rulers/mind_*.jsonl keyed '<block>_p<k>::<episode video id>'.
Same task drop as Tab. 4 (S_drop): a task with a delivered-but-missing clip in ANY of the 3 passes of the block is left out of that block's Indep. rate (n reported). Blocks: 27B_start, 27B_trained, 27B_vlmA (the three scored with the ruler).
Also writes m-alt-v2 (malt_*.jsonl, all 300 tasks) with the same rule as a secondary reading. Episode choice = e57_readout.py (agent_meta.status ok + bill.json, EARLIEST bill.json mtime per task).
usage: python3 -I e57_indep.py OUT.json"""
import sys, os, json, glob, tarfile, collections
import numpy as np
PV = os.environ.get("SRM_REPO_ROOT", "<REPO_ROOT>"); CK = os.environ.get("SRM_RUNS_ROOT", "<RUNS_ROOT>"); E57 = f"{CK}/EXP-057"; EXPD = f"{CK}/EXP-004"
sys.path.insert(0, f"{PV}")
from srm.consts import PRIMARY  # noqa: E402
from srm.tolerance import within  # noqa: E402
BLOCKS = {"27B_start": [f"e57-test300-sft27_v0-o{o}" for o in (0, 1000, 2000)],
          "27B_trained": [f"e57-test300-rft31_meas_hard-s{k}-o{o}" for k, o in enumerate((0, 1000, 2000))],
          "27B_vlmA": [f"e57-test300-rft31d_vlm_hard_A-s{k}-o{o}" for k, o in enumerate((0, 1000, 2000))],
          "27B_sim": [f"e57-test300-rft31_sim_hard-s{k}-o{o}" for k, o in enumerate((0, 1000, 2000))],     # 11-04: simulator-filter baseline block (D-325 add. 2)
          "27B_R2": [f"e57-test300-r2-s{k}-o{o}" for k, o in enumerate((0, 1000, 2000))],                  # 11-04 (D-329)
          "9B_start": [f"e57-test300-sft9b_v0-o{o}" for o in (0, 1000, 2000)],                       # 11-03: 9B blocks added, rule unchanged
          "9B_trained": [f"e57-test300-rft31b_meas_hard-s{k}-o{o}" for k, o in enumerate((0, 1000, 2000))]}
jl = lambda p: [json.loads(l) for l in open(p) if l.strip()]  # noqa: E731
clips = set(json.load(open(os.environ.get("E57_CLIP_INDEX", f"{E57}/clip_index_readout.json"))))   # 11-04: E57_CLIP_INDEX = a rebuilt index (the frozen one predates the sim passes)
ruler = {"mind": {}, "malt": {}}
for inst in ruler:
    for f in sorted(glob.glob(f"{E57}/rulers/{inst}_c*_*.jsonl") + glob.glob(f"{E57}/rulers/{inst}_[0-9].jsonl") + glob.glob(f"{E57}/rulers/{inst}9b_*.jsonl") + glob.glob(f"{E57}/rulers/{inst}sim_*.jsonl") + glob.glob(f"{E57}/rulers/{inst}r2_*.jsonl")):
        for r in jl(f):
            ruler[inst][r["video_id"]] = r
print("readings", {k: len(v) for k, v in ruler.items()})


def hidden_of(t):
    return json.load(open(f"{PV}/data/physspec/v1/hidden/{t.split('-')[1]}/{t}.json"))


def classify(fin, reading, hid, gate, present, found):
    """-> (pass, delivered, measurable, cause). cause: pass | not_delivered | clip_missing | reading_not_found | reading_error | quantity_not_ok | gate_fail | out_of_tolerance"""
    prim = PRIMARY[hid["phenomenon"]]
    if not fin:
        return 0, False, False, "not_delivered"
    if not present:
        return 0, True, False, "clip_missing"
    if not found:
        return 0, True, False, "reading_not_found"
    q = (reading or {}).get("quantities") or {}
    if reading is None or reading.get("error"):
        return 0, True, False, "reading_error"
    if not all((q.get(n) or {}).get("status") == "ok" for n in prim):
        return 0, True, False, "quantity_not_ok"
    if not gate:
        return 0, True, False, "gate_fail"
    ok = int(all(within(n, q[n]["value"], hid["key_quantities"][n]) for n in prim))
    return ok, True, True, "pass" if ok else "out_of_tolerance"


def load(run):
    E = f"{EXPD}/{run}/episodes"; best = {}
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
    return best


res = {}; cache = {}; V = {}; TT = {}
for blk, runs in BLOCKS.items():
    per = {"mind": [], "malt": []}; miss = []
    for k, run in enumerate(runs):
        best = load(run); rows = {}
        for t, (m, e, b) in best.items():
            fin = b.get("final") if isinstance(b.get("final"), dict) else None; vid = fin.get("video_id") if fin else None
            present = bool(vid) and vid in clips; gate = bool((b.get("gate") or {}).get("pass"))
            if t not in cache:
                cache[t] = hidden_of(t)
            hid = cache[t]; fam = t.split("-")[0]
            rr = {"missing": bool(fin) and not present}
            for inst in ("mind", "malt"):
                if inst == "mind" and fam == "C3":
                    continue
                rd = ruler[inst].get(f"{blk}_p{k}::{vid}") if vid else None
                rr[inst] = classify(fin, rd, hid, gate, present, rd is not None)
            rows[t] = rr
        per_rows = rows
        for inst in per:
            per[inst].append(per_rows)
        miss.append({t for t, v in rows.items() if v["missing"]})
    tasks = sorted(per["malt"][0])
    drop = set().union(*miss)
    out = {"passes": len(runs), "tasks_dropped_missing_clip": len(drop & set(tasks))}
    for inst in ("mind", "malt"):
        ts = [t for t in tasks if t not in drop and (inst == "malt" or not t.startswith("C3"))]
        out[inst] = {"tasks": len(ts), "pass_mean_of_3": round(float(np.mean([[per[inst][i][t][inst][0] for t in ts] for i in range(len(runs))])), 4)}
        out[inst + "_per_pass"] = [round(float(np.mean([per[inst][i][t][inst][0] for t in ts])), 4) for i in range(len(runs))]
        out[inst + "_causes_per_pass"] = [dict(collections.Counter(per[inst][i][t][inst][3] for t in ts)) for i in range(len(runs))]
        V[(blk, inst)] = np.array([np.mean([per[inst][i][t][inst][0] for i in range(len(runs))]) if (t in ts) else np.nan for t in tasks]); TT[inst] = tasks
    res[blk] = out
NB = 10000
def boot(x, y):
    ok = ~(np.isnan(x) | np.isnan(y)); xs, ys = x[ok], y[ok]
    rng = np.random.default_rng(0); idx = rng.integers(0, len(xs), size=(NB, len(xs)))
    d = xs[idx].mean(1) - ys[idx].mean(1)
    return {"diff": round(float(xs.mean() - ys.mean()), 4), "ci95": [round(float(np.percentile(d, 2.5)), 6), round(float(np.percentile(d, 97.5)), 6)], "tasks": int(ok.sum())}
res["contrasts"] = {inst: {"trained_minus_start": boot(V[("27B_trained", inst)], V[("27B_start", inst)]), "trained_minus_vlmA": boot(V[("27B_trained", inst)], V[("27B_vlmA", inst)])} for inst in ("mind", "malt")}
res["contrasts_9B"] = {inst: {"trained_minus_start": boot(V[("9B_trained", inst)], V[("9B_start", inst)])} for inst in ("mind", "malt")}   # extra: same boot as the 27B contrasts
res["contrasts_sim"] = {inst: {"trained_minus_sim": boot(V[("27B_trained", inst)], V[("27B_sim", inst)])} for inst in ("mind", "malt") if ("27B_sim", inst) in V}   # extra (11-04)
res["contrasts_r2"] = {inst: {"R2_minus_trained": boot(V[("27B_R2", inst)], V[("27B_trained", inst)]), "R2_minus_start": boot(V[("27B_R2", inst)], V[("27B_start", inst)])} for inst in ("mind", "malt") if ("27B_R2", inst) in V}   # 11-04 (D-329)
json.dump(res, open(sys.argv[1] + ".tmp", "w"), indent=1); os.replace(sys.argv[1] + ".tmp", sys.argv[1]); print(json.dumps(res, indent=1))
