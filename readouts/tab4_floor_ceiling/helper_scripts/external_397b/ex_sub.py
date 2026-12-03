import sys
from common import *
T100 = sorted(l.strip().rsplit("/", 1)[-1].replace(".json", "") for l in open(f"{PV}/exp/queue/EXP-078_tasks.txt") if l.strip())
assert len(T100) == 100
# ---------- VideoCoCo subset100 (EXP-078 v1b)
D = f"{CK}/EXP-078/v1score"
b = {r["task"]: r for r in jl(f"{D}/per_task_v1b.jsonl")}
M = {}; G = {}
for f in sorted(glob.glob(f"{D}/scores/meas_[0-9]*.jsonl")):
    for r in jl(f): M.setdefault(r["video_id"], []).append(r)
for f in sorted(glob.glob(f"{D}/scores/gate_[0-9]*.jsonl")):
    for r in jl(f): G.setdefault(r["video_id"], []).append(r)
MR = {}; GR = {}
DR = f"{CK}/EXP-078/v1redo_score"
for f in sorted(glob.glob(f"{DR}/scores/meas_[0-9]*.jsonl")):
    for r in jl(f): MR.setdefault(r["video_id"], []).append(r)
for f in sorted(glob.glob(f"{DR}/scores/gate_[0-9]*.jsonl")):
    for r in jl(f): GR.setdefault(r["video_id"], []).append(r)
print("v1redo_score meas ids", len(MR), "gate ids", len(GR), sorted(MR)[:3])
print("v1score meas ids", len(M), "dup", sum(len(v) > 1 for v in M.values()), "gate ids", len(G), "ids sample", list(M)[:2])
recs = []
for t in T100:
    x = b[t]
    if not x["delivered"]:
        recs.append(rec(t, None, False, None, pq(t, None), bool(x["m014_pass"]), f"{D}/per_task_v1b.jsonl", x["m014_status"]))
    else:
        MM, GG, dd = (MR, GR, DR) if x.get("redo16") else (M, G, D)
        m = MM[t][-1]; g = GG.get(t, [None])[-1]
        if x.get("redo16") and t in M: print("redo task also in v1score", t)
        recs.append(rec(t, ("redo:" if x.get("redo16") else "") + t, True, (bool(g.get("pass")) if g else None), pq(t, m.get("quantities")), bool(x["m014_pass"]), f"{dd}/scores/meas_*.jsonl+gate_*.jsonl; flags {D}/per_task_v1b.jsonl", x["m014_status"]))
report("vococo", "subset100", recs, lambda r: r["status_src"].startswith("draft_fail") or r["status_src"] == "unmeasurable")
# ---------- PhysAgent subset100 (EXP-081b P1-b8, reading rs)
R = [r for r in jl(f"{PV}/exp/results/EXP-081b/table/per_task.jsonl") if r["arm"] == "P1-b8"]
Q = {}
for r in jl(f"{PV}/exp/results/EXP-081b/table/quantities.jsonl"):
    if r["ruler"] == "m014" and r["reading"] == "rs": Q.setdefault(r["video_id"], []).append(r)
print("081b m014 rs video ids", len(Q), "dup", sum(len(v) > 1 for v in Q.values()), "differing dups", sum(len({json.dumps(y['quantities'], sort_keys=True) for y in v}) > 1 for v in Q.values()))
recs = []
for x in sorted(R, key=lambda r: r["task"]):
    t = x["task"]; vid = f"{t}::seed{x['seed']}::rs"; q = Q.get(vid)
    if x["m014_rs"] == "crash_noclip" or q is None:
        recs.append(rec(t, None, False, None, pq(t, None), x["m014_rs"] == "pass", f"{PV}/exp/results/EXP-081b/table/per_task.jsonl", x["m014_rs"]))
    else:
        p = pq(t, q[-1]["quantities"])
        if x["m014_rs"] == "mask_reject_clip":
            for n in p: p[n]["status"] = "mask_rejected"
        recs.append(rec(t, vid, True, bool(x["gate_rs"]) if x["gate_rs"] is not None else None, p, x["m014_rs"] == "pass", f"{PV}/exp/results/EXP-081b/table/quantities.jsonl (m014 rs); flags per_task.jsonl P1-b8", x["m014_rs"]))
report("physagent", "subset100", recs, lambda r: r["status_src"] in ("crash_noclip", "unmeasurable", "mask_reject_clip"))
# ---------- 397B rows test300 (EXP-002 sim_only, EXP-032 restricted b8) and subset100
def from_scores(path, key, sets):
    sc = {r["task_id"]: r for r in jl(path)}
    assert len(sc) == 300
    out = {}
    for st, L in sets.items():
        recs = []
        for t in L:
            r = sc[t]
            pqq = pq(t, None)
            src_pq = r.get("per_quantity") or {}
            for n in pqq:
                s = src_pq.get(n) or {}
                pqq[n]["measured"] = s.get("measured"); pqq[n]["status"] = s.get("status") or "missing"
                if s.get("ref") is not None and abs(s["ref"] - pqq[n]["ref"]) > 1e-9: print("REF MISMATCH", t, n, s["ref"], pqq[n]["ref"])
            recs.append(rec(t, r.get("episode_id"), r.get("delivered", True), (bool(r["gate_pass"]) if r.get("gate_pass") is not None else None), pqq, bool(r["pass"]), path, None))
        out[st] = recs
    return out, sc
TEST = sorted(r["task_id"] for r in jl(f"{CK}/EXP-002/test-sim_only/scores.jsonl"))
o, sc = from_scores(f"{CK}/EXP-002/test-sim_only/scores.jsonl", "q397_sim", {"test300": TEST, "subset100": T100})
U = lambda r: (not r["delivered"]) or (bool(r["gate_pass"]) and any(v["status"] != "ok" for v in r["per_quantity"].values()))
U2 = lambda r: (not r["delivered"]) or any(v["status"] != "ok" for v in r["per_quantity"].values())
for st, recs in o.items():
    report("q397_sim", st, recs, U)
    print("   unmeas any-status (regardless of gate):", sum(U2(r) for r in recs))
o, sc = from_scores(f"{CK}/EXP-032/e32-test-restricted-b8/scores.jsonl", "q397_ours", {"test300": TEST, "subset100": T100})
for st, recs in o.items():
    report("q397_ours", st, recs, U)
    print("   unmeas any-status (regardless of gate):", sum(U2(r) for r in recs))
ex = json.load(open(f"{PV}/exp/results/EXP-002/test/arm_extras.json"))["failures"]["sim_only"]["counts"]
print("arm_extras sim_only failure counts", ex)
# ---------- 397B unseen300 (EXP-052 test3, readout52.py logic)
tasks = [json.loads(l)["task_id"] for l in open(f"{PV}/exp/results/EXP-052/tasks_final.jsonl")]
rows = [json.loads(l) for l in open(f"{CK}/EXP-052/test3/test3_r1.out") if l.startswith('{"task_id"')]
last = {}
for r in rows:
    if r.get("episode_id"): last[(r["task_id"], r["arm"])] = r["episode_id"]
sc3 = {r["episode_id"]: r for r in jl(f"{PV}/exp/results/EXP-052/scores_test3_r1.jsonl")}
RO = json.load(open(f"{PV}/exp/results/EXP-052/readout_052.json"))["per_task_pass"]
for arm, key, rk in (("simonly", "q397_sim", "sim_only"), ("alocked", "q397_ours", "A_locked")):
    recs = []
    for i, t in enumerate(tasks):
        e = last.get((t, arm)); r = sc3.get(e) if e else None
        assert RO["order"][i] == t
        if r is None:
            recs.append(rec(t, None, False, None, pq(t, None), bool(RO[rk][i]), f"{CK}/EXP-052/test3/test3_r1.out (no episode)", "no_episode"))
            continue
        pqq = pq(t, None)
        for n in pqq:
            s = (r.get("per_quantity") or {}).get(n) or {}
            pqq[n]["measured"] = s.get("measured"); pqq[n]["status"] = s.get("status") or "missing"
            if s.get("ref") is not None and abs(s["ref"] - pqq[n]["ref"]) > 1e-9: print("REF MISMATCH", t, n)
        if bool(r["pass"]) != bool(RO[rk][i]): print("FLAG MISMATCH readout vs scores", t, arm)
        recs.append(rec(t, e, r.get("delivered", True), (bool(r["gate_pass"]) if r.get("gate_pass") is not None else None), pqq, bool(RO[rk][i]),
                        f"{PV}/exp/results/EXP-052/scores_test3_r1.jsonl (last episode per {CK}/EXP-052/test3/test3_r1.out); flags readout_052.json per_task_pass.{rk}", None))
    report(key, "unseen300", recs, U)
    print("   unmeas any-status:", sum(U2(r) for r in recs))
# ---------- NEWTON subset100 (EXP-108)
R8 = json.load(open(f"{PV}/readouts/readouts/e108/read108.json"))
SD = f"{CK}/EXP-108/run/score/measure"
M = {}; G = {}
for f in sorted(glob.glob(f"{SD}/m014_rs_[0-9].jsonl")):
    for r in jl(f): M.setdefault(r["video_id"], []).append(r)
for f in sorted(glob.glob(f"{SD}/gate_rs_[0-9].jsonl")):
    for r in jl(f): G.setdefault(r["video_id"], []).append(r)
recs = []
for t in T100:
    s = R8["per_task"][t]
    if not s["clip"]:
        recs.append(rec(t, None, False, None, pq(t, None), s["m014"] == "pass", f"{PV}/readouts/readouts/e108/read108.json", "no_clip:" + str(s["no_clip_reason"])))
    else:
        vid = f"{t}::rs"; m = M[vid][0]; g = G.get(vid, [None])[0]
        recs.append(rec(t, vid, True, bool(g.get("pass")) if g else None, pq(t, m.get("quantities")), s["m014"] == "pass", f"{SD}/m014_rs_*.jsonl+gate_rs_*.jsonl; flags read108.json", s["m014"]))
report("newton", "subset100", recs, lambda r: r["status_src"].startswith("no_clip") or r["status_src"] == "unmeasurable")
