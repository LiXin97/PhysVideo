import glob, json, os, sys, tarfile, importlib.util
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vo_common import *  # noqa
from collections import Counter, defaultdict
from math import inf
sys.path.insert(0, f"{PV}/paper/tools")
spec = importlib.util.spec_from_file_location("mmt", f"{PV}/paper/tools/make_main_table.py")
MMT = importlib.util.module_from_spec(spec); spec.loader.exec_module(MMT)
import exact_sel as X
HERE = os.path.dirname(os.path.abspath(__file__))
RES = f"{PV}/exp/results/EXP-002/test"
out = {}

# ---------------- T2V test300 ----------------
TD = f"{CK}/EXP-002/test/t2v"
tm, tg, dup = {}, {}, 0
for p in sorted(glob.glob(f"{TD}/t2v_*_out.tar")):
    tf = tarfile.open(p)
    for m in tf.getmembers():
        if not m.isfile() or not m.name.endswith(".jsonl"):
            continue
        base = os.path.basename(m.name)
        st = tm if base.startswith("meas_") else tg if base.startswith("gate_") else None
        if st is None:
            continue
        for l in tf.extractfile(m).read().decode().splitlines():
            if l.strip():
                r = json.loads(l)
                dup += r["video_id"] in st
                st[r["video_id"]] = r
print("t2v test tars: meas", len(tm), "gate", len(tg), "dup", dup, Counter(r.get("measure_version") for r in tm.values()), Counter(r.get("gate_version") for r in tg.values()))
clips = defaultdict(list)
for c in jl(f"{RES}/a1_t2v_clips.jsonl"):
    if c["present"]:
        clips[c["task_id"]].append(c)
assert len(clips) == 300 and all(len(v) == 16 for v in clips.values())
SRC_T = f"{TD}/t2v_<P>_out.tar meas_*/gate_* (m0.1.4/g0.1); pass_recorded/selection fields = {RES}/a1_t2v_clips.jsonl"


def rec_t2v(c, w):
    vid, t = c["video_id"], c["task_id"]
    g = tg.get(vid)
    return {"task_id": t, "weight": w, "clip_id": vid, "delivered": vid in tg,
            "gate_pass": (bool(g.get("pass")) if g is not None else None), "per_quantity": pq_of(t, tm.get(vid)),
            "pass_recorded": bool(c["pass"]), "verified_e": None, "verified_e_why": None, "src": SRC_T}


rows = {"t2v": [], "t2v_vlm": [], "t2v_wmr": []}
meas_flag_mis = 0
for t, cs in sorted(clips.items()):
    for key, rk in (("random", "t2v"), ("vlm", "t2v_vlm"), ("wmr", "t2v_wmr")):
        pr = [1 / 16] * 16 if key == "random" else MMT.probs(key, cs)
        assert abs(sum(pr) - 1) < 1e-9, (t, key, sum(pr))
        for p, c in zip(pr, cs):
            if p > 0:
                r = rec_t2v(c, p)
                if key != "random":
                    r["src"] += f"; weight = make_main_table.probs('{key}') exact P(selected) over all 8-subsets of 16"
                else:
                    r["src"] += "; weight = 1/16 (single sample = random candidate)"
                rows[rk].append(r)
                if key == "random":
                    meas_flag_mis += (not unmeas(r)) != bool(c["measurable"])
print("t2v measurable-flag mismatches vs a1 clips:", meas_flag_mis)
printed = {"t2v": ("1.1", "81.5"), "t2v_vlm": ("1.3", "77.3"), "t2v_wmr": ("1.4", "80.4")}
exact = {"t2v": X.pass_rate("t2v", "random"), "t2v_vlm": X.pass_rate("t2v", "vlm"), "t2v_wmr": X.pass_rate("t2v", "wmr")}
for k, rr in rows.items():
    write_rows(f"{OUTD}/{k}__test300.jsonl", rr)
    res = check(rr, 300, printed[k][0], printed[k][1], k + "__test300")
    res["exact_sel_value"] = exact[k]; res["exact_sel_match"] = abs(res["rate"] - exact[k]) < 1e-9
    out[k + "__test300"] = res

# ---------------- Controlled render test300 ----------------
C = f"{CK}/EXP-002/test/ctl"
m0 = {r["video_id"]: r for r in jl(f"{C}/meas_ctl.jsonl")}
g0 = {r["video_id"]: r for r in jl(f"{C}/gate_ctl.jsonl")}
print("ctl test: meas", len(m0), "gate", len(g0), Counter(r.get("measure_version") for r in m0.values()), Counter(r.get("gate_version") for r in g0.values()))
cc = defaultdict(list)
for c in jl(f"{RES}/a1_ctl_clips.jsonl"):
    if c["present"]:
        cc[c["task_id"]].append(c)
assert len(cc) == 300 and all(len(v) == 16 for v in cc.values())
# verified e (EXP-083 per_clip_m014, Controlled render (single sample)) joined via manifest_ctl alias
E83 = f"{PV}/exp/results/EXP-083/per_clip_m014.jsonl"
MAN = f"{PV}/exp/results/EXP-083/manifest_ctl.jsonl"
alias = {r["video"]: r for r in jl(MAN) if r["row"].startswith("Controlled render")}
ve = {}
for r in jl(E83):
    if r["row"] == "Controlled render (single sample)" and r["split"] == "test300":
        a = alias[r["video"]]
        assert a["task"] == r["task"]
        ve[a["alias"]] = (r, a)
print("verified-e clips joined:", len(ve))
WHY = {"program_wrong": "sim_misses_target", "off": "track_not_follow", "unverifiable": "untrackable"}
m014_mis = 0
rr = []
for t, cs in sorted(cc.items()):
    for c in cs:
        vid = c["video_id"]
        g = g0.get(vid)
        e, a = ve[vid]
        m014_mis += (bool(e["m014_pass"]) != bool(c["pass"])) + (bool(a["m014_pass"]) != bool(c["pass"]))
        why = None
        if not e["pass_e"]:
            why = WHY.get(e["category"], e["category"] if e["category"] != "follows" else "gate_fail")
        rr.append({"task_id": t, "weight": 1 / 16, "clip_id": vid, "delivered": vid in g0,
                   "gate_pass": (bool(g.get("pass")) if g is not None else None), "per_quantity": pq_of(t, m0.get(vid)),
                   "pass_recorded": bool(c["pass"]), "verified_e": bool(e["pass_e"]), "verified_e_why": why,
                   "src": f"{C}/meas_ctl.jsonl + gate_ctl.jsonl (m0.1.4/g0.1); pass_recorded = {RES}/a1_ctl_clips.jsonl; verified_e = {E83} pass_e (row 'Controlled render (single sample)', joined via {MAN} alias); weight 1/16"})
print("ctl m014_pass mismatches (EXP-083 per_clip/manifest vs a1_ctl_clips):", m014_mis)
write_rows(f"{OUTD}/ctl__test300.jsonl", rr)
res = check(rr, 300, "49.4", "27.1", "ctl__test300")
ve_rate = sum(r["weight"] * r["verified_e"] for r in rr) / 300
res["verified_e_rate"] = ve_rate; res["verified_e_printed_calc"] = pct(ve_rate); res["verified_e_printed"] = "47.4"
res["exact_sel_value"] = X.pass_rate("ctl", "random")
res["why_counts"] = dict(Counter(r["verified_e_why"] for r in rr if r["verified_e"] is False))
print(json.dumps({k: res[k] for k in ("verified_e_rate", "verified_e_printed_calc", "exact_sel_value", "why_counts")}))
out["ctl__test300"] = res

# ---------------- Controlled render unseen300 (EXP-106 cell 5) ----------------
spec = importlib.util.spec_from_file_location("a1", f"{PV}/tools/exp002/sel/a1_pool_readout.py")
A1 = importlib.util.module_from_spec(spec); spec.loader.exec_module(A1)
NS = type("N", (), dict(data=DATA, k=16, id_fmt="{t}__ctl{k}", missing="fail"))()
dirs = [f"{CK}/EXP-106/cell5/full/s0{i}" for i in range(3)]
meas, gate = {}, {}
for d in dirs:
    for r in jl(f"{d}/meas_ctl.jsonl"): meas[r["video_id"]] = r
    for r in jl(f"{d}/gate_ctl.jsonl"): gate[r["video_id"]] = r
print("ctl unseen: meas", len(meas), "gate", len(gate), Counter(r.get("measure_version") for r in meas.values()), Counter(r.get("gate_version") for r in gate.values()))
t3 = f"{CK}/EXP-052/tasks_test3_order.txt"
tasks = sorted({l.strip().rsplit("/", 1)[-1][:-5] for l in open(t3) if l.strip()})
rr = []
for t in tasks:
    cs = A1.candidates(NS, t, meas, gate, {}, {})
    assert len(cs) == 16
    for c in cs:
        vid = c["video_id"]; g = gate.get(vid)
        rr.append({"task_id": t, "weight": 1 / 16, "clip_id": vid, "delivered": vid in gate,
                   "gate_pass": (bool(g.get("pass")) if g is not None else None), "per_quantity": pq_of(t, meas.get(vid)),
                   "pass_recorded": bool(c["pass"]), "verified_e": None, "verified_e_why": None,
                   "src": f"{CK}/EXP-106/cell5/full/s0{{0,1,2}}/meas_ctl.jsonl + gate_ctl.jsonl (m0.1.4/g0.1, last dir wins); pass_recorded = a1_pool_readout.candidates() pass as used by readouts/readouts/e106_cell5/read_cell5.py (no stored pass flag); weight 1/16"})
write_rows(f"{OUTD}/ctl__unseen300.jsonl", rr)
out["ctl__unseen300"] = check(rr, 300, "49.7", None, "ctl__unseen300")
json.dump(out, open(f"{HERE}/res_test300_ctl.json", "w"), indent=1)
