#!/usr/bin/env python3
"""EXP-073 inventory for EXP-052 (test3, 300 tasks, one episode per task and arm): units + clip sources, tied to the registered readouts.
Per-task pass: m0.1.4 (registered main) = exp/results/EXP-052/readout_052.json per_task_pass; m-ind-v1.1 (scope = the 240 single-event tasks) and m-alt-v2 (scope 300) = the
classification of tools/exp052/sec52.py read() (copied verbatim in logic; asserted below against readout_052_secondary.json pass rates).
Comparisons (spec section 1): H0 A_locked - sim_only, H1 A_locked - T2V x8 + measurement pick (row T2V_measure), H2 A_locked - S_best8_m. Delivered clip per row = readout_052.json picks[task].
Writes OUT/units_052.jsonl (a_clip/b_clip = video_id) and OUT/sources_052.jsonl.
usage: python3 -I inv052.py OUT_DIR   (venv_ctl python: needs numpy + srm)"""
import glob
import json
import os
import sys
import tarfile

import numpy as np

PV = os.environ.get("SRM_REPO_ROOT", "<REPO_ROOT>")
CK = (os.environ.get("SRM_RUNS_ROOT", "<RUNS_ROOT>") + "/EXP-052")
sys.path.insert(0, f"{PV}")
from srm.consts import PRIMARY  # noqa: E402
from srm.tolerance import within  # noqa: E402

ROWS = ["A_locked", "sim_only", "S_best8_m", "T2V_measure"]
KEY = {"A_locked": "alocked", "sim_only": "simonly", "S_best8_m": "s8", "T2V_measure": "t2v"}
jl = lambda p: [json.loads(l) for l in open(p) if l.strip()]
single = lambda t: t.split("-")[0] in ("P1", "P2", "P3", "P4", "P5")
out = sys.argv[1]
os.makedirs(out, exist_ok=True)
R = json.load(open(f"{PV}/exp/results/EXP-052/readout_052.json"))
S = json.load(open(f"{PV}/exp/results/EXP-052/readout_052_secondary.json"))
tasks = R["per_task_pass"]["order"]
P = {r: np.array(R["per_task_pass"][r]) for r in ROWS}
hid = {t: json.load(open(f"{PV}/data/physspec/v1/hidden/test3/{t}.json")) for t in tasks}
sc = {r["episode_id"]: r for r in jl(f"{PV}/exp/results/EXP-052/scores_test3_r1.jsonl")}
fin = json.load(open(f"{PV}/exp/results/EXP-052/offline/final_episodes.json"))
og = {r["video_id"]: r for f in glob.glob(f"{CK}/offline/gate_*.jsonl") for r in jl(f)}
tg = {r["video_id"]: r for f in glob.glob(f"{CK}/t2v/pool_scores/gate_*.jsonl") for r in jl(f)}
reads = {n: {r["video_id"]: r for f in sorted(glob.glob(f"{CK}/offline/{n}_*.jsonl")) for r in jl(f)} for n in ("mind", "malt")}


def clip_gate(row, t, vid):
    if row in ("A_locked", "sim_only"):
        e = (fin.get(f"{t}|{KEY[row]}") or {}).get("episode_id"); s = sc.get(e)
        return None if s is None else bool(s["gate_pass"])
    g = (og if row == "S_best8_m" else tg).get(vid)
    return None if g is None else bool(g["pass"])


def classify(inst, row, t):
    vid = R["picks"][t][KEY[row]]
    if not vid:
        return "no_clip", False
    if inst == "malt" and row == "T2V_measure":
        return "no_program", False
    rec = reads[inst].get(vid)
    if rec is None or str(rec.get("error", "")).lower().find("no such file") >= 0 or "not found" in str(rec.get("error", "")).lower():
        return "missing_clip", False
    q = rec.get("quantities") or {}
    prim = PRIMARY[hid[t]["phenomenon"]]
    if rec.get("error") or not all((q.get(n) or {}).get("status") == "ok" for n in prim):
        return "measure_fail", False
    g = clip_gate(row, t, vid)
    if not g:
        return "gate_fail", False
    kq = hid[t]["key_quantities"]
    return "measured", all(within(n, q[n]["value"], kq[n]) for n in prim)


PASS, SCOPE = {"m014": {r: {t: bool(P[r][i]) for i, t in enumerate(tasks)} for r in ROWS}}, {"m014": list(tasks)}
for inst, label, scope in (("mind", "m-ind-v1.1", [t for t in tasks if single(t)]), ("malt", "m-alt-v2", list(tasks))):
    PASS[inst] = {r: {t: classify(inst, r, t)[1] for t in scope} for r in ROWS}
    SCOPE[inst] = scope
    for r in ROWS:   # tie to the registered secondary readout
        got = sum(PASS[inst][r].values()) / len(scope)
        assert abs(got - S["instruments"][label]["pass_rate"][r]) < 1e-9, (inst, r, got, S["instruments"][label]["pass_rate"][r])
for r in ROWS:
    assert abs(sum(PASS["m014"][r].values()) / 300 - R["pass_rates"][{"A_locked": "A_locked", "sim_only": "sim_only", "S_best8_m": "S_best8_m", "T2V_measure": "T2V_x8_measure"}[r]]) < 1e-9, r
print("pass rates reproduce the registered readouts (m0.1.4 main, m-ind-v1.1, m-alt-v2)")
# clip sources
members = {}
for t in tasks:
    for r in ("A_locked", "sim_only"):
        f = fin.get(f"{t}|{KEY[r]}")
        if f:
            for v, base in f["videos"].items():
                members[v] = base
sim_tars = {}
for p in sorted(glob.glob(f"{CK}/sync/*/part_*.tar")):
    with tarfile.open(p) as tf:
        for m in tf:
            if m.isfile():
                sim_tars.setdefault(m.name, p)
t2v_tars = {}
for p in sorted(glob.glob(f"{CK}/t2v/t2v_*_videos.tar")):
    with tarfile.open(p) as tf:
        for m in tf:
            if m.isfile():
                t2v_tars.setdefault(os.path.basename(m.name)[:-4], (p, m.name))
src, units = {}, []
for t in tasks:
    for r in ROWS:
        v = R["picks"][t][KEY[r]]
        if v and v not in src:
            if r == "T2V_measure":
                p, mem = t2v_tars[v]
                src[v] = {"clip_id": v, "tar": p, "member": mem}
            else:
                base = members[v] if v in members else v + ".mp4"
                src[v] = {"clip_id": v, "tar": sim_tars.get(base), "member": base} if base in sim_tars else {"clip_id": v, "path": "/nonexistent/" + base, "unresolved": True}
with open(f"{out}/units_052.jsonl", "w") as f:
    for ctl, name in (("sim_only", "H0 A-simonly"), ("T2V_measure", "H1 A-T2Vx8meas"), ("S_best8_m", "H2 A-S8meas")):
        for inst in ("m014", "mind", "malt"):
            for t in SCOPE[inst]:
                va, vb = R["picks"][t]["alocked"], R["picks"][t][KEY[ctl]]
                f.write(json.dumps({"cmp": f"052:{name}:{inst}", "exp": "EXP-052", "task": t, "unit": 0, "a_pass": int(PASS[inst]["A_locked"][t]), "b_pass": int(PASS[inst][ctl][t]),
                                    "a_clip": va, "b_clip": vb, "a_reason": None if va else "no_clip", "b_reason": None if vb else "no_clip"}) + "\n")
open(f"{out}/sources_052.jsonl", "w").write("".join(json.dumps(r) + "\n" for r in src.values()))
print("clips", len(src), "unresolved", sum(1 for r in src.values() if r.get("unresolved")))
