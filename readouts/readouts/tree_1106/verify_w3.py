#!/usr/bin/env python3
# 2026-11-06: the authors' item 1 from the tree report: recompute per task the numbers W3 would add, from raw files, not from the category labels already written.
# Pick: replayed from raw m0.1.4 and gate rows and the VISIBLE targets. Program: sim key_quantities against the hidden reference. Verified: frozen follow_e on raw tracks. Simulations: bill.n_sims, state, traj.
import collections, glob, hashlib, json, math, os, sys
import numpy as np
PV = os.environ.get("SRM_REPO_ROOT", "<REPO_ROOT>"); CK = os.environ.get("SRM_RUNS_ROOT", "<RUNS_ROOT>")
sys.path.insert(0, PV + ""); sys.path.insert(0, PV + "/tools/exp083")
from srm.consts import PRIMARY
from srm.tolerance import scaled_err, within
import follow_e as F
HERE = os.path.dirname(os.path.abspath(__file__))
jl = lambda f: [json.loads(l) for l in open(f) if l.strip()]
T = [os.path.basename(l.strip())[:-5] for l in open(PV + "/exp/results/EXP-089/t89hs_tasks.txt") if l.strip()]; assert len(T) == 100
S1, S2 = f"{CK}/EXP-093/stage1", f"{CK}/EXP-093/stage2"; RD = S2 + "/readout"
hid = lambda t: json.load(open(f"{PV}/data/physspec/v1/hidden/{t.split('-')[1]}/{t}.json"))
vis = lambda t: json.load(open(f"{PV}/data/physspec/v1/visible/{t.split('-')[1]}/{t}.json"))
def prog_ok(sim, t):
    h = hid(t); return all(within(q, (sim.get("key_quantities") or {}).get(q), h["key_quantities"][q]) for q in PRIMARY[h["phenomenon"]])
main = jl(PV + "/exp/results/EXP-089/per_clip_main.jsonl")
R = {r["task"]: r for r in main if r["row"].startswith("Reconciliation")}; S0 = {r["task"]: r for r in main if r["row"].startswith("Simulation-only")}
B = {r["task"]: r for r in jl(PV + "/exp/results/EXP-089/per_clip_sbest8.jsonl")}; P = {r["task"]: r for r in jl(PV + "/exp/results/EXP-093/per_clip_s2pick.jsonl")}
meas = {}; gate = {}
for f in glob.glob(RD + "/meas/out_*.jsonl"):
    for r in jl(f): meas[r["video_id"]] = r
for f in glob.glob(RD + "/gate/gate_*.jsonl"):
    for r in jl(f): gate[r["video_id"]] = r
plan = {p["task"]: p for p in jl(S2 + "/plan.jsonl")}; assert set(plan) == set(T)
rows = {}; bad = collections.Counter(); notes = []
for t in T:
    p = plan[t]; ep = p["episode_id"]; st2 = json.load(open(f"{S2}/episodes/{ep}/state.json")); st1 = json.load(open(f"{S1}/episodes/{ep}/state.json"))
    b1 = json.load(open(f"{S1}/episodes/{ep}/bill.json")); h = hid(t); tgt = {x["name"]: x["value"] for x in vis(t)["targets"]}; ph = h["phenomenon"]
    # 1. pick from raw rows and visible targets only
    byseed = {v["seed"]: (vid, v) for vid, v in st2["videos"].items()}; cand = []
    for k, s in enumerate(p["seeds"]):
        if s not in byseed: bad["seed without a render"] += 1; continue
        vid, _ = byseed[s]; q = (meas.get(vid) or {}).get("quantities") or {}; gok = bool((gate.get(vid) or {}).get("pass")); worst = 0.0; conf = 1.0
        for n in PRIMARY[ph]:
            qq = q.get(n) or {}; worst = max(worst, scaled_err(n, qq.get("value") if qq.get("status") == "ok" else None, tgt[n])); conf = min(conf, qq.get("confidence") or 0.0)
        cand.append((worst if gok else math.inf, -conf, k, vid))
    vid = min(cand)[3]
    if vid != P[t]["video"]: bad["pick differs from the written row"] += 1
    # 2. final program: stage 1 last_sim_id, all stage-2 renders on it
    sid = st1["last_sim_id"]; sids = {v["sim_id"] for v in st2["videos"].values()}
    if sids != {sid}: bad["stage-2 renders not all on the stage-1 final program"] += 1; notes.append((t, sid, sorted(sids)))
    if P[t]["sim_id"] != sid: bad["row sim_id differs from last_sim_id"] += 1
    sim = json.load(open(f"{S2}/episodes/{ep}/sims/{sid}.json")); sim1 = json.load(open(f"{S1}/episodes/{ep}/sims/{sid}.json"))
    if sim.get("key_quantities") != sim1.get("key_quantities"): bad["sim file differs stage 1 / stage 2"] += 1
    # 3. program, 4. verified from raw tracks
    ok = prog_ok(sim, t); m = meas.get(vid) or {}; cat = None; why = None
    if not ok: cat = "program_wrong"
    elif m.get("error") or not m.get("checks"): cat = "technical"; why = str(m.get("error"))[:120]
    elif not (m["checks"].get("window") and m.get("tracks_px")): cat = "unverifiable"
    else:
        trk = {}
        for r_, a in m["tracks_px"].items():
            a = np.array(a, float); a[:, 1] = -a[:, 1]; trk[r_] = a
        cat = F.judge(sim, trk, m["checks"]["window"])["verdict"]
    if cat != P[t]["category"]: bad["category differs from the written row"] += 1; notes.append((t, cat, P[t]["category"], why))
    # program of the other arms, from their own sim files
    arm = {}
    for name, D, dirs in (("recon", R, ("e089-restricted",)), ("simonly", S0, ("e089-sim_only", "e089-sim_only-rr1")), ("sbest8", B, ("e089-sim_only", "e089-sim_only-rr1"))):
        r = D[t]; d = next((f"{CK}/EXP-089/{x}/episodes/{r['episode']}" for x in dirs if os.path.isdir(f"{CK}/EXP-089/{x}/episodes/{r['episode']}")), None)
        arm[name] = {"ok": None, "n_sims": None}
        if d and r.get("sim_id") and os.path.exists(f"{d}/sims/{r['sim_id']}.json"):
            arm[name]["ok"] = prog_ok(json.load(open(f"{d}/sims/{r['sim_id']}.json")), t)
        if d and os.path.exists(f"{d}/bill.json"):
            arm[name]["n_sims"] = json.load(open(f"{d}/bill.json")).get("n_sims"); arm[name]["uniq"] = len(json.load(open(f"{d}/state.json"))["sims"])
    rows[t] = {"task": t, "episode": ep, "pick": vid, "sim": sid, "s_program_ok": bool(ok), "s_cat": cat, "s_n_sims_bill": b1.get("n_sims"), "s_n_sims_state": sum(x.get("n", 0) for x in st1["sims"].values()), "s_sims_unique": len(st1["sims"]), "s_end": b1.get("end_reason"), **{f"{a}_{k}": v for k, d in arm.items() for a, v in d.items()}, "note": why}
tj = collections.Counter(); tools = collections.Counter()
for f in glob.glob(S1 + "/traj/*.jsonl"):
    for l in open(f, errors="ignore"):
        try: r = json.loads(l)
        except Exception: continue
        tools[r.get("tool")] += 1
        if r.get("tool") == "t_sim": tj[r.get("episode_id")] += 1
for t in T: rows[t]["s_t_sim_traj"] = tj.get(rows[t]["episode"], 0)
with open(HERE + "/w3_per_task.jsonl.tmp", "w") as f:
    for t in T: f.write(json.dumps(rows[t]) + "\n")
os.replace(HERE + "/w3_per_task.jsonl.tmp", HERE + "/w3_per_task.jsonl")
c = collections.Counter(r["s_cat"] for r in rows.values())
print("follow_e sha256", hashlib.sha256(open(PV + "/tools/exp083/follow_e.py", "rb").read()).hexdigest()[:12])
print("mismatches against the written rows:", dict(bad) or "none"); print("notes", notes[:6])
print(f"S' + pick, 100 tasks, recomputed: {dict(c)}; wrong program {c['program_wrong']} (printed candidate 23.0); verified {c['follows']} (candidate 44.0); program ok {sum(r['s_program_ok'] for r in rows.values())}")
print("the non-standard rows:", [(t, rows[t]["s_cat"], rows[t]["note"]) for t in T if rows[t]["s_cat"] in ("technical", "unverifiable")])
for name, key in (("recon", "ok_recon"), ("simonly", "ok_simonly"), ("sbest8", "ok_sbest8")):
    v = [rows[t][key] for t in T]; print(f"{name}: program wrong {sum(x is False for x in v)}, no sim file {sum(x is None for x in v)}")
def stat(key):
    v = np.array([rows[t][key] for t in T if rows[t][key] is not None], float)
    return f"n {len(v)} mean {v.mean():.2f} median {np.median(v):.1f} max {int(v.max())}"
print("S' n_sims bill", stat("s_n_sims_bill")); print("S' n_sims state sum(n)", stat("s_n_sims_state")); print("S' unique sims", stat("s_sims_unique")); print("S' t_sim rows in traj", stat("s_t_sim_traj"))
print("per-task bill vs state differ:", sum(rows[t]["s_n_sims_bill"] != rows[t]["s_n_sims_state"] for t in T), "| bill vs traj differ:", sum(rows[t]["s_n_sims_bill"] != rows[t]["s_t_sim_traj"] for t in T), "| top tools", tools.most_common(6))
print("recon n_sims bill", stat("n_sims_recon"), "| unique", stat("uniq_recon")); print("sim-only n_sims bill", stat("n_sims_simonly"), "| unique", stat("uniq_simonly"), "| distribution", sorted(collections.Counter(rows[t]["n_sims_simonly"] for t in T).items(), key=str))
print("S' stopped by", collections.Counter(rows[t]["s_end"] for t in T).most_common())
f_ = np.array([rows[t]["s_cat"] == "follows" for t in T], float); r_ = np.array([bool(R[t]["pass_e"]) for t in T], float); b_ = np.array([bool(B[t]["pass_e"]) for t in T], float)
def boot(d):
    m = d[np.random.default_rng(0).integers(0, 100, (10000, 100))].mean(1) * 100
    return f"{d.mean() * 100:+.1f} [{np.percentile(m, 2.5):.1f}, {np.percentile(m, 97.5):.1f}]"
print("recon - S'+pick, verified", boot(r_ - f_), "(candidate -6.0 [-18.0, 6.0]) | S'+pick - S_best8, verified", boot(f_ - b_), "(candidate 20.0 [9.0, 31.0])")
# 76 tasks, the sentence W3 changes at sec. 4.2
H = jl(PV + "/exp/results/EXP-083/per_clip_hard76_bf16.jsonl"); out = {}
for row, dirs in (("Reconciliation (Hard76, 397B bf16)", ("c2sel-restricted", "t43hs-bf16-restricted")), ("Simulation-only (Hard76, 397B bf16)", ("c2sel-sim_only", "t43hs-bf16-sim_only"))):
    w = 0; ns = []; miss = 0; L = [r for r in H if r["row"] == row]; assert len(L) == 76
    for r in L:
        d = next((f"{CK}/EXP-061/{x}/episodes/{r['episode']}" for x in dirs if os.path.isdir(f"{CK}/EXP-061/{x}/episodes/{r['episode']}")), None)
        if not d: miss += 1; continue
        ns.append(json.load(open(d + "/bill.json")).get("n_sims"))
        if r.get("sim_id") and os.path.exists(f"{d}/sims/{r['sim_id']}.json"):
            w += not prog_ok(json.load(open(f"{d}/sims/{r['sim_id']}.json")), r["task"])
        else:
            miss += 1
    print(f"76 tasks {row}: program wrong {w} / 76 = {w / 0.76:.1f}; n_sims bill mean {np.mean(ns):.2f}; episodes or sims not found {miss}; row label says {sum(r.get('program_ok') is False for r in L)} wrong")
print("VERIFY_W3_DONE")
