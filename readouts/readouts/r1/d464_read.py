#!/usr/bin/env python3
# 11-05: D-464 replay readout (post-hoc, not a confirmation). Rule written before any e of the replay was seen (D-464).
# Delivered program passes S1 -> unchanged; else deliver the last S1-passing clip of the episode; none -> fail. Fixed denominator 300.
import json, os, sys, collections, importlib.util, numpy as np
PV = os.environ.get("SRM_REPO_ROOT", "<REPO_ROOT>"); CK = (os.environ.get("SRM_RUNS_ROOT", "<RUNS_ROOT>") + "/EXP-088")
RD = f"{CK}/replay_d464"; OUT = f"{PV}/readouts/readouts/r1/d464_read.json"
jl = lambda p: [json.loads(l) for l in open(p) if l.strip()]
sys.path.insert(0, PV + ""); sys.argv = ["x"]
sp_ = importlib.util.spec_from_file_location("s88", f"{PV}/tools/exp088/select88.py"); S = importlib.util.module_from_spec(sp_); sp_.loader.exec_module(S)

def boot(x, y, B=10000):
    rng = np.random.default_rng(0); d = x - y; n = len(d); s = d[rng.integers(0, n, (B, n))].mean(1)
    return dict(a=round(x.mean() * 100, 2), b=round(y.mean() * 100, 2), diff=round(d.mean() * 100, 2), lo=round(float(np.percentile(s, 2.5)) * 100, 2), hi=round(float(np.percentile(s, 97.5)) * 100, 2), only_a=int(((x == 1) & (y == 0)).sum()), only_b=int(((x == 0) & (y == 1)).sum()))

PC = jl(f"{PV}/exp/results/EXP-083/per_clip_m014.jsonl")
V = json.load(open(f"{PV}/readouts/readouts/r1/vec.json")); T = V["test300"]["T"]; assert len(T) == 300 and len(set(T)) == 300
def by(row):
    g = {}
    for r in PC:
        if r["split"] == "test300" and r["row"] == row:
            assert r["task"] not in g, (row, r["task"]); g[r["task"]] = r
    return g
R, SO, SB = by("Reconciliation (locked)"), by("Simulation-only"), by("+measurement selection (Sim-only pool)")
def vec(g, f): return np.array([float(bool((g.get(t) or {}).get(f))) if (g.get(t) or {}).get("video") else 0.0 for t in T])

# How per_clip pass_e relates to raw e and the gate, so replay rows get the same treatment.
rel = collections.Counter((bool(r.get("pass_e_raw")), bool(r.get("gate")), bool(r.get("pass_e"))) for g in (R, SO, SB) for r in g.values() if r.get("video"))
print("per_clip (raw,gate)->pass_e", dict(rel))
print("per_clip m014_pass with gate False:", sum(1 for g in (R, SO, SB) for r in g.values() if r.get("video") and r.get("m014_pass") and not r.get("gate")))

S1 = jl(f"{RD}/s1_all.jsonl"); rows = jl(f"{RD}/rows.jsonl")
fin = {r["task"]: r for r in S1 if r["final"]}; assert len(fin) <= 300
need = json.load(open(f"{PV}/readouts/readouts/r1/prog_wrong_need.json"))
replaced = sorted(t for t, r in fin.items() if not r["s1"]); assert set(replaced) == set(need), set(replaced) ^ set(need)
assert all(R[t]["video"] == fin[t]["video"] for t in fin), "delivered clip mismatch"
print("tasks without a delivered clip:", [t for t in T if t not in fin], " replaced:", len(replaced))
byt = collections.defaultdict(list)
for r in rows: byt[r["task"]].append(r)
for t in byt: assert sum(r["is_last_S1_clip"] for r in byt[t]) == 1, t
# rows must be exactly the S1-passing clips of the replaced tasks
assert {r["video"] for r in rows} == {r["video"] for r in S1 if r["task"] in set(replaced) and r["s1"]}
# the last S1 clip must be the last in generation order
for t in byt: assert max(byt[t], key=lambda r: r["k"])["is_last_S1_clip"], t

def apply(pick):
    e, m, det = [], [], []
    for t in T:
        if t in pick or t in set(replaced):
            c = pick.get(t)
            if c is None: e.append(0.0); m.append(0.0); det.append((t, None, 0, 0, 0)); continue
            ee = bool(c["pass_e"]) and bool(c["gate"]); mm = bool(c["m014_pass"]) and bool(c["gate"])
            e.append(float(ee)); m.append(float(mm)); det.append((t, c["video"][-3:], int(c["gate"]), int(bool(c["pass_e"])), int(bool(c["m014_pass"]))))
        else:
            e.append(float(bool(R[t].get("pass_e"))) if t in R and R[t]["video"] else 0.0); m.append(float(bool(R[t].get("m014_pass"))) if t in R and R[t]["video"] else 0.0)
    return np.array(e), np.array(m), det

res = {}
re0, rm0 = vec(R, "pass_e"), vec(R, "m014_pass"); so_e, so_m = vec(SO, "pass_e"), vec(SO, "m014_pass"); sb_e, sb_m = vec(SB, "pass_e"), vec(SB, "m014_pass")
print("baseline e R/SO/SB", round(re0.mean() * 100, 2), round(so_e.mean() * 100, 2), round(sb_e.mean() * 100, 2), "m014 R/SO/SB", round(rm0.mean() * 100, 2), round(so_m.mean() * 100, 2), round(sb_m.mean() * 100, 2))

# Registered replay: last S1-passing clip.
last = {t: next((r for r in byt[t] if r["is_last_S1_clip"]), None) if t in byt else None for t in replaced}
e1, m1, det1 = apply(last)
res["replay_last"] = {"R'-R.e": boot(e1, re0), "R'-R.m": boot(m1, rm0), "R'-SO.e": boot(e1, so_e), "R'-SB.e": boot(e1, sb_e), "R'-SO.m": boot(m1, so_m), "R'-SB.m": boot(m1, sb_m), "R-SO.e (delivered, check)": boot(re0, so_e), "R-SB.e (delivered, check)": boot(re0, sb_e)}
res["replay_last_detail"] = det1

# Descriptive: S_best8_m rule among S1-passing clips. rows carry e only for the replaced tasks.
meta = {}
for r in S1: meta.setdefault(r["task"], []).append(r)
cache = {}
def state(ed):
    if ed not in cache: cache[ed] = json.load(open(ed + "/state.json"))
    return cache[ed]
pick21, changed = {}, []
for t, clips in meta.items():
    ok = [c for c in clips if c["s1"]]
    if not ok: continue
    st = state(ok[0]["episode_dir"]); vids = list(st["videos"]); VV = st["videos"]
    ms = {v: VV[v].get("measure") for v in vids}; gt = {v: VV[v].get("gate") for v in vids}
    cs = [S.cand(t, c["video"], vids.index(c["video"]), ms, gt) for c in ok]
    pk = S.pick_measure(cs)
    if t in set(replaced):
        pick21[t] = next(r for r in byt[t] if r["video"] == pk["video_id"])
    elif pk["video_id"] != fin[t]["video"]:
        changed.append((t, pk["video_id"]))
for t in replaced: pick21.setdefault(t, None)
e2, m2, det2 = apply(pick21)
res["desc_pick_in_21_only"] = {"e": boot(e2, re0), "m": boot(m2, rm0), "-SO.e": boot(e2, so_e), "-SB.e": boot(e2, sb_e)}
res["desc_pick_in_21_detail"] = det2
res["other_279_where_S1_pick_differs_from_delivered"] = len(changed)
# Per-task overlap on the 21: what the comparators do there.
sub = [T.index(t) for t in replaced]
res["on_21"] = dict(n=len(sub), R_e=int(re0[sub].sum()), Rprime_e=int(e1[sub].sum()), SO_e=int(so_e[sub].sum()), SB_e=int(sb_e[sub].sum()), R_m=int(rm0[sub].sum()), Rprime_m=int(m1[sub].sum()), gate_blocked_last=[d[0] for d in det1 if d[1] and not d[2]])
for k, v in res.items():
    if isinstance(v, dict):
        for kk, vv in v.items(): print(k, kk, vv)
    else: print(k, v if not isinstance(v, list) else len(v))
print("detail last:", det1)
json.dump(res, open(OUT + ".tmp", "w"), indent=1); os.replace(OUT + ".tmp", OUT)
