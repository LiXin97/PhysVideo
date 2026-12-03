#!/usr/bin/env python3
# 2026-11-06: EXP-098 readout, spec section 3 (exp/queue/EXP-098.md, written before any output). Fixed denominator 76, task order of tasks_76.txt,
# paired bootstrap 10,000, default_rng(0), 95 %, reset per pair. Baselines: EXP-083 per_clip_hard76_bf16 (e), EXP-061 readout_20261105 (m0.1.4, recomputed by running its script).
import collections, contextlib, glob, io, json, os, runpy, sys, tempfile
import numpy as np
PV = os.environ.get("SRM_REPO_ROOT", "<REPO_ROOT>"); CK = os.environ.get("SRM_RUNS_ROOT", "<RUNS_ROOT>")
sys.path.insert(0, PV + ""); sys.path.insert(0, PV + "/tools/exp083")
from srm.consts import PRIMARY
from srm.tolerance import within
import follow_e as F
jl = lambda f: [json.loads(l) for l in open(f) if l.strip()]
paths = [l.strip() for l in open(CK + "/EXP-045t0/tasks_76.txt") if l.strip()]
T = [os.path.basename(p)[:-5] for p in paths]; assert len(T) == 76
VIS = dict(zip(T, paths)); HID = {t: p.replace("/visible/", "/hidden/") for t, p in VIS.items()}
base = collections.defaultdict(dict)
for r in jl(PV + "/exp/results/EXP-083/per_clip_hard76_bf16.jsonl"):
    base[r["row"]][r["task"]] = r
R = base["Reconciliation (Hard76, 397B bf16)"]; S0 = base["Simulation-only (Hard76, 397B bf16)"]
P = {r["task"]: r for r in jl(PV + "/exp/results/EXP-098/per_clip_s2pick.jsonl")}
C = jl(PV + "/exp/results/EXP-098/per_clip_p1_sprime.jsonl")
assert set(P) == set(T) and set(R) == set(T) and set(S0) == set(T) and len(C) == 608
def boot(x, y=None):
    d = np.array(x, float) - (np.array(y, float) if y is not None else 0)
    m = d[np.random.default_rng(0).integers(0, len(d), (10000, len(d)))].mean(1) * 100
    return round(float(d.mean() * 100), 2), [round(float(np.percentile(m, 2.5)), 2), round(float(np.percentile(m, 97.5)), 2)]
arr = lambda D, k="pass_e": np.array([bool(D[t].get(k)) for t in T], float)
eR, eP, eS = arr(R), arr(P), arr(S0)
print("e: Recon", int(eR.sum()), "S'+pick", int(eP.sum()), "Sim-only", int(eS.sum()))
print("MAIN e Recon - (S'+pick)", boot(eR, eP))
print("SEC e (S'+pick) - Sim-only", boot(eP, eS))
# m0.1.4: EXP-061 script as written
buf = io.StringIO(); tmp = tempfile.mkdtemp(dir=os.path.dirname(os.path.abspath(__file__))); sys.argv = ["e61", tmp]
with contextlib.redirect_stdout(buf):
    g = runpy.run_path(PV + "/tools/exp061/e61_readout_bf16.py")
ALL = list(g["ALL"]); TAB = g["TAB"]
for f in glob.glob(tmp + "/*"):
    os.remove(f)
os.rmdir(tmp)
ix = [ALL.index(t) for t in T]
mR = np.array(TAB["R9 (bf16)"]["p"], float)[ix]; m8 = np.array(TAB["R8 sim-only + measurement re-pick (bf16)"]["p"], float)[ix]; mS0 = np.array(TAB["R7 (bf16)"]["p"], float)[ix]
mP = arr(P, "pick_pass_quantities_gated")
print("m0.1.4+gate: Recon", int(mR.sum()), "S'+pick", int(mP.sum()), "S+m repick", int(m8.sum()), "Sim-only", int(mS0.sum()))
print("SEC m Recon - (S'+pick)", boot(mR, mP))
print("SEC m (S'+pick) - (Sim-only + m repick)", boot(mP, m8))
# describe
for name, sel in (("t43hs 40", [i for i, t in enumerate(T) if "t43hs" in t]), ("C2-sel 36", [i for i, t in enumerate(T) if "t43hs" not in t])):
    print(name, "n", len(sel), "e Recon", int(eR[sel].sum()), "S'", int(eP[sel].sum()), "Sim-only", int(eS[sel].sum()), "R-S'", boot(eR[sel], eP[sel]), "| m Recon", int(mR[sel].sum()), "S'", int(mP[sel].sum()), "R-S'", boot(mR[sel], mP[sel]))
for nm, D in (("Recon", R), ("S'+pick", P), ("Sim-only", S0)):
    c = collections.Counter(D[t]["category"] for t in T); po = sum(bool(D[t].get("program_ok")) for t in T); pe = sum(bool(D[t]["pass_e"]) for t in T)
    print(nm, dict(c), "program_ok", po, "follows|ok %.1f" % (100 * pe / max(po, 1)))
print("program_ok Recon - S'", boot(arr(R, "program_ok"), arr(P, "program_ok")), "S' - Sim-only", boot(arr(P, "program_ok"), arr(S0, "program_ok")))
both = [t for t in T if R[t].get("program_ok") and P[t].get("program_ok")]
print("both program ok", len(both), "follows R", sum(bool(R[t]["pass_e"]) for t in both), "S'", sum(bool(P[t]["pass_e"]) for t in both))
print("only R", sum(bool(R[t]["pass_e"]) and not P[t]["pass_e"] for t in T), "only S'", sum(bool(P[t]["pass_e"]) and not R[t]["pass_e"] for t in T), "both", sum(bool(P[t]["pass_e"]) and bool(R[t]["pass_e"]) for t in T))
plan = {r["task"]: r for r in jl(PV + "/exp/results/EXP-098/stage2_plan.jsonl")}
print("stage1 end x pass_e", collections.Counter((plan[t]["stage1_finished_by"], bool(P[t]["pass_e"])) for t in T))
ns = [plan[t]["stage1_n_sims"] for t in T]; print("S' n_sims mean %.2f median %.1f max %d" % (np.mean(ns), np.median(ns), max(ns)))
def state(ep):
    for pat in (f"{CK}/EXP-098/stage1/episodes/{ep}", f"{CK}/EXP-098/stage1b/episodes/{ep}", f"{CK}/EXP-061/*/episodes/{ep}"):
        g2 = glob.glob(pat + "/state.json")
        if g2:
            return json.load(open(g2[0])), os.path.dirname(g2[0])
    return None, None
for nm, D in (("Recon", R), ("Sim-only", S0)):
    s = [state(D[t]["episode"])[0] for t in T]; ok = [x for x in s if x]
    print(nm, "states", len(ok), "sims mean %.2f median %.1f calls mean %.2f" % (np.mean([len(x.get("sims") or {}) for x in ok]), np.median([len(x.get("sims") or {}) for x in ok]), np.mean([x.get("calls_used", 0) for x in ok])))
# sims done: right program within the first 7 sims (EXP-093 self check), hidden targets, same as run_e program half
def sim_right(t, sim):
    h = json.load(open(HID[t])); ph = h["phenomenon"]; kq = sim.get("key_quantities") or {}
    return all(n in kq and within(n, kq[n], h["key_quantities"][n]) for n in PRIMARY[ph])
def first7(D):
    n = mis = 0
    for t in T:
        s, d = state(D[t]["episode"])
        if not s:
            continue
        hit = False
        for sid in list(s.get("sims") or {})[:7]:
            try:
                sim = json.load(open(f"{d}/sims/{sid}.json"))
            except FileNotFoundError:
                continue
            hit = hit or sim_right(t, sim)
        n += hit
    return n
print("right program within first 7 sims: S'", first7(P), "Sim-only", first7(S0), "(EXP-093 self check: gap over 10 tasks needs a qualifier)")
# k curve on S' clips (S_best8_m rule replayed on the first k), e and m
cand = collections.defaultdict(list)
for r in jl(PV + "/exp/results/EXP-098/s2_candidates.jsonl"):
    cand[r["task"]].append(r)
byv = {c["video"]: c for c in C}; bad = 0
import math
for k in (1, 2, 4, 8):
    e_, m_ = [], []
    for t in T:
        cs = [x for x in sorted(cand[t], key=lambda x: x["k"]) if x["k"] < k and not x.get("n_missing")]
        if not cs:
            e_.append(0.0); m_.append(0.0); continue
        p = min(cs, key=lambda x: (x["sel"] if x["sel"] is not None else math.inf, -x["conf"], x["k"]))
        e_.append(float(bool(byv[p["vid"]]["pass_e"]))); m_.append(float(bool(p["pass_quantities_gated"])))
        if k == 8:
            bad += p["vid"] != P[t]["video"]
    print(f"S' pick k={k}: e {sum(e_):.0f} m {sum(m_):.0f}")
print("k=8 replay mismatch with delivered pick", bad)
print("any of 8 passes e", sum(any(bool(c["pass_e"]) for c in C if c["task"] == t) for t in T), "any m", sum(bool(P[t]["ideal_any_pass_gated"]) for t in T))
# thresholds on the picked clips
meas = {}
for f in glob.glob(CK + "/EXP-098/stage2/readout/meas/out_*.jsonl"):
    for r in jl(f):
        meas[r["video_id"]] = r
b = (F.TH["med_px"], F.TH["p90_px"])
for med, p90 in ((2, 5), (3, 7), (4, 10), (6, 15)):
    F.TH["med_px"], F.TH["p90_px"] = float(med), float(p90); n = 0
    for t in T:
        c = P[t]
        if not c.get("program_ok") or not c.get("video"):
            continue
        mm = meas.get(c["video"]); tp = (mm or {}).get("tracks_px"); win = c.get("window") or ((mm or {}).get("checks") or {}).get("window")
        if not tp or not win:
            continue
        sim = json.load(open(f"{CK}/EXP-098/stage2/episodes/{c['episode']}/sims/{c['sim_id']}.json"))
        n += F.judge(sim, {r: np.array(a, float) * [1, -1] for r, a in tp.items()}, win)["verdict"] == "follows"
    print(f"thresholds {med}/{p90} px on picked clips: follows {n}")
F.TH["med_px"], F.TH["p90_px"] = b
