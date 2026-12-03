#!/usr/bin/env python3
"""EXP-086 add. 1 scoring. Pass under m-ind-v1.1 = every PRIMARY quantity status ok AND within hidden tolerance AND g0.1 gate pass
(same convention as tools/exp052/sec52.py classify). Scope: 240 single-event tasks (P1-P5) of Unseen 300 (test3). Fixed denominator, unmeasurable/missing = fail.
T2V side: VLM-judge best-of-8 delivered clip from exp/results/EXP-086/sample.jsonl, reading from mind_t2v_unseen.jsonl, gate from CK/EXP-052/t2v/pool_scores/gate_*.
Recon side: A_locked delivered clip (readout_052 picks), existing EXP-052 m-ind reading CK/EXP-052/offline/mind_*.jsonl, gate from scores_test3_r1 (sec52 convention).
Paired diff Recon - T2V: task bootstrap 10,000, default_rng(0), percentile 95%. Also: unmeasurable share; dino n_candidates==0 vs EXP-085 Q1."""
import collections, glob, json, sys
import numpy as np
PV = __import__("os").environ.get("SRM_REPO_ROOT", "<REPO_ROOT>"); CK = (__import__("os").environ.get("SRM_RUNS_ROOT", "<RUNS_ROOT>") + "/EXP-052")
sys.path.insert(0, f"{PV}")
from srm.consts import PRIMARY
from srm.tolerance import within
jl = lambda p: [json.loads(l) for l in open(p) if l.strip()]
R = json.load(open(f"{PV}/exp/results/EXP-052/readout_052.json"))
tasks = [t for t in R["per_task_pass"]["order"] if t.split("-")[0] in ("P1", "P2", "P3", "P4", "P5")]
assert len(tasks) == 240
hid = {t: json.load(open(f"{PV}/data/physspec/v1/hidden/test3/{t}.json")) for t in tasks}
samp = {r["task"]: r for r in jl(f"{PV}/exp/results/EXP-086/sample.jsonl") if "task" in r}
t2v_read = {r["video_id"]: r for r in jl(f"{PV}/exp/results/EXP-086/mind_t2v_unseen.jsonl")}
tg = {r["video_id"]: r for f in glob.glob(f"{CK}/t2v/pool_scores/gate_*.jsonl") for r in jl(f)}
rec_read = {r["video_id"]: r for f in sorted(glob.glob(f"{CK}/offline/mind_*.jsonl")) for r in jl(f)}
sc = {r["episode_id"]: r for r in jl(f"{PV}/exp/results/EXP-052/scores_test3_r1.jsonl")}
fin = json.load(open(f"{PV}/exp/results/EXP-052/offline/final_episodes.json"))
def classify(rec, gate, t):
    if rec is None: return "missing_clip", False
    q = rec.get("quantities") or {}; prim = PRIMARY[hid[t]["phenomenon"]]
    if rec.get("error") or not all((q.get(n) or {}).get("status") == "ok" for n in prim): return "measure_fail", False
    if not gate: return "gate_fail", False
    kq = hid[t]["key_quantities"]
    return "measured", all(within(n, q[n]["value"], kq[n]) for n in prim)
out = {"spec": "exp/queue/EXP-086.md add. 1", "script": "readouts/exp086/score86.py", "per_task": {}}
X = {"recon": np.zeros(240), "t2v": np.zeros(240)}; cls = {"recon": {}, "t2v": {}}
for i, t in enumerate(tasks):
    vid = samp[t]["video_id"]; g = tg.get(vid); c, ok = classify(t2v_read.get(vid), None if g is None else bool(g["pass"]), t)
    cls["t2v"][t] = c; X["t2v"][i] = ok
    rv = R["picks"][t]["alocked"]
    if not rv: c2, ok2 = "no_clip", False
    else:
        e = (fin.get(f"{t}|alocked") or {}).get("episode_id"); s = sc.get(e)
        c2, ok2 = classify(rec_read.get(rv), None if s is None else bool(s["gate_pass"]), t)
    cls["recon"][t] = c2; X["recon"][i] = ok2
    out["per_task"][t] = {"t2v_vid": vid, "t2v": [c, bool(ok)], "recon_vid": rv, "recon": [c2, bool(ok2)]}
fam = lambda t: t.split("-")[0]
for arm in ("recon", "t2v"):
    tab = {}
    for f in ["ALL", "P1", "P2", "P3", "P4", "P5"]:
        ts = [t for t in tasks if f == "ALL" or fam(t) == f]; cnt = collections.Counter(cls[arm][t] for t in ts)
        tab[f] = {"n": len(ts), "pass": int(sum(X[arm][tasks.index(t)] for t in ts)), **dict(cnt)}
    out[arm] = {"pass_rate": float(X[arm].mean()), "table": tab}
d = X["recon"] - X["t2v"]; idx = np.random.default_rng(0).integers(0, 240, (10000, 240)); bs = d[idx].mean(1)
out["diff_recon_minus_t2v"] = {"diff": float(d.mean()), "boot95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}
p = out["t2v"]["pass_rate"]; D = out["diff_recon_minus_t2v"]
out["holds"] = bool(p <= 0.10 and D["diff"] >= 0.50 and D["boot95"][0] > 0)
# m0.1.4 comparison on same 240: T2V VLM pick unmeasurable under m0.1.4? (T2V_measure row of readout_052 is the measurement pick, not VLM pick; reported apart)
# detection: dino n_candidates == 0
z = [t for t in tasks if (t2v_read.get(samp[t]["video_id"]) or {}).get("dino", {}).get("n_candidates", -1) == 0]
lt = [t for t in tasks if 0 <= (t2v_read.get(samp[t]["video_id"]) or {}).get("dino", {}).get("n_candidates", -1) < (t2v_read.get(samp[t]["video_id"]) or {}).get("dino", {}).get("n_task_objects", 0)]
out["dino_zero_candidates"] = len(z); out["dino_fewer_than_task_objects"] = len(lt)
reasons = collections.Counter()
for t in tasks:
    if cls["t2v"][t] == "measure_fail":
        q = t2v_read[samp[t]["video_id"]].get("quantities") or {}
        rs = [str((q.get(n) or {}).get("reason", "")) for n in PRIMARY[hid[t]["phenomenon"]] if (q.get(n) or {}).get("status") != "ok"]
        reasons[(rs[0] if rs else str(t2v_read[samp[t]["video_id"]].get("error")))[:40]] += 1
out["t2v_fail_reasons_top"] = reasons.most_common(12)
# EXP-085 cross-check: T2V panels whose video_id is the same clip
key = json.load(open(f"{PV}/exp/results/EXP-085/key.json"))["codes"]
ans = {r["file"]: r for f in sorted(glob.glob(f"{PV}/readouts/exp085/out_batch*.jsonl")) for r in jl(f)}
s85 = {r["video_id"]: r for r in jl(f"{PV}/exp/results/EXP-085/sample.jsonl") if r.get("set") == "t2v"}
inv = {}
for code, v in key.items():
    vid = v["video_id"] if isinstance(v, dict) else v
    inv[vid] = code
xs = collections.Counter(); shows_vs_meas = collections.Counter()
for t in tasks:
    vid = samp[t]["video_id"]
    if vid not in s85 or vid not in inv: continue
    a = ans.get(inv[vid] + ".jpg") or ans.get(inv[vid])
    if a is None: continue
    dz = (t2v_read[vid].get("dino") or {}).get("n_candidates", -1) == 0
    xs[(a["Q1"], "dino0" if dz else "dino>0")] += 1
    show = a["Q1"] == "all_present" and a["Q2"] == "all_happen" and a["Q3"] == "in_frame"
    shows_vs_meas[("shows" if show else "not_shows", cls["t2v"][t], "pass" if out["per_task"][t]["t2v"][1] else "nopass")] += 1
out["exp085_overlap_Q1_x_dino"] = {f"{k[0]}|{k[1]}": v for k, v in xs.items()}
out["exp085_overlap_shows_x_mind"] = {"|".join(k): v for k, v in shows_vs_meas.items()}
json.dump(out, open(f"{PV}/readouts/exp086/score86.json.tmp_ra1", "w"), indent=1)
import os; os.replace(f"{PV}/readouts/exp086/score86.json.tmp_ra1", f"{PV}/readouts/exp086/score86.json")
print(json.dumps({k: v for k, v in out.items() if k != "per_task"}, indent=1))
