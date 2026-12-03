import sys
from common import *
PC = f"{PV}/exp/results/EXP-083/per_clip_m014.jsonl"
m = jl(PC)
WHY = {"program_wrong": "sim_misses_target", "off": "track_not_follow", "unverifiable": "untrackable"}
for key, st, row in (("q397_ours", "test300", "Reconciliation (locked)"), ("q397_sim", "test300", "Simulation-only"),
                     ("q397_ours", "unseen300", "Reconciliation (Unseen)"), ("q397_sim", "unseen300", "Simulation-only (Unseen)"), ("q397_ours", "subset100", "Reconciliation (locked)")):
    p = f"{OUTD}/{key}__{st}.jsonl"
    recs = jl(p)
    by = collections.defaultdict(list)
    for r in m:
        if r["row"] == row: by[r["task"]].append(r)
    stat = C()
    for r in recs:
        L = by.get(r["task_id"], [])
        r["verified_e"] = None; r["verified_e_why"] = None
        if not r["delivered"]:
            r["verified_e"] = False if L and all(not x.get("video") for x in L) or not L else None
            stat["not_delivered"] += 1
            continue
        if len(L) > 1:
            stat[f"n_clip_rows={len(L)}:episodes={[x.get('episode') for x in L]}"] += 1
            L = [x for x in L if x.get("episode") == r["clip_id"]]
        if len(L) != 1:
            stat[f"unmapped n={len(L)}"] += 1; continue
        x = L[0]
        if x.get("episode") != r["clip_id"]:
            stat["episode_mismatch"] += 1; r["verified_e"] = None
            r["verified_e_note"] = f"EXP-083 per-clip row is episode {x.get('episode')}, delivered clip is {r['clip_id']}: not mapped"
            continue
        if bool(x.get("m014_pass")) != bool(r["pass_recorded"]): stat["m014_flag_differs"] += 1
        r["verified_e"] = bool(x["pass_e"])
        if not x["pass_e"]:
            r["verified_e_why"] = WHY.get(x["category"]) if x["category"] != "follows" else None
            stat[f"false:{x['category']}:{'gate' if x['gate'] else 'nogate'}"] += 1
        else:
            stat["true"] += 1
        r["src"] = r["src"].split("; verified_e ")[0] + f"; verified_e {PC} row '{row}'"
    write(key, st, recs)
    nv = sum(r["verified_e"] is True for r in recs)
    print(key, st, "verified_e true", nv, "=", round(100 * nv / len(recs), 2), "null", sum(r["verified_e"] is None for r in recs), dict(stat), "why", dict(C(r["verified_e_why"] for r in recs if r["verified_e"] is False)))
