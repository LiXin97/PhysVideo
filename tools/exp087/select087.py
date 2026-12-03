""" 11-04 (EXP-087 Z2, spec exp/queue/EXP-087.md sections 2-3): per task, from the Simulation-only 8-clip pool and the already-measured m0.1.4 + g0.1 rows of EVERY pool clip (no new measurement here):
  S_best_{c_i}_m : among pool clips with call index k+1 <= c_i (a missing clip keeps its slot, no back-fill), the S_best8_m rule (tools/exp052/readout52.py cand()/pick_measure(): lowest worst scaled error to the visible targets,
                   gate fail last, ties -> higher confidence, then lower k; pass uses 4-significant-digit rounding like the bill). c_i = 0 or empty prefix -> no clip.
  S-stop-m       : first clip in v01..v08 order with gate g0.1 pass and m0.1.4 within tolerance (cand['pass']); none -> the S_best8_m clip (c=8).
c_i = bill.calls_used of the Reconciliation (locked) delivered episode (cap 8); not delivered -> 8 (D-377 registration).
Self-checks: the c=8 pick == r3b measure_pick on test (EXP-024/r3/r3b_reselect_m014_offline.json) and its pass == EXP-052 per_task_pass S_best8_m on Unseen.
usage: python3 -I select087.py OUT.json    (needs scipy-free numpy only; CPU)"""
import sys, os, json, glob, math, importlib.util, collections
PV = os.environ.get("SRM_REPO_ROOT", "<REPO_ROOT>"); CK = os.environ.get("SRM_RUNS_ROOT", "<RUNS_ROOT>"); R83 = PV + "/exp/results/EXP-083/"
sys.path.insert(0, PV + "")
spec = importlib.util.spec_from_file_location("a1", f"{PV}/tools/exp002/sel/a1_pool_readout.py"); A1 = importlib.util.module_from_spec(spec); spec.loader.exec_module(A1)
jl = lambda p: [json.loads(l) for l in open(p) if l.strip()]
def r4(m):
    m = json.loads(json.dumps(m or {}))
    for q in (m.get("quantities") or {}).values():
        if isinstance(q.get("value"), (int, float)): q["value"] = float(f"{q['value']:.4g}")
    return m
def cand(t, vid, k, meas, gate):
    ns = type("N", (), dict(data=f"{PV}/data/physspec/v1", k=1, id_fmt=vid, missing="fail"))()
    c = A1.candidates(ns, t, {vid: meas.get(vid)}, {vid: gate.get(vid)}, {}, {})[0]
    cr = A1.candidates(ns, t, {vid: r4(meas.get(vid))}, {vid: gate.get(vid)}, {}, {})[0]
    c["pass"] = cr["pass"]; c["k"] = k; c["video_id"] = vid; return c
def pick(cs): return min(cs, key=lambda c: (c["sel_measure"], -c["conf"], c["k"])) if cs else None
out = sys.argv[1]
# ---------------- test300
om = {r["video_id"]: r for r in jl(CK + "/EXP-024/r3/r3_meas_m014.jsonl")}; og = {r["video_id"]: r for r in jl(CK + "/EXP-024/r3/r3_gate.jsonl")}
pools = {"test300": {}, "unseen300": {}}; recon = {"test300": {}, "unseen300": {}}
for d in sorted(glob.glob(CK + "/EXP-002/test-sim_only/episodes/*")):
    ep = os.path.basename(d); t = ep.rsplit("-sim_only-", 1)[0]; vs = list(json.load(open(d + "/state.json")).get("videos", {}))
    pools["test300"][t] = (ep, sorted(vs, key=lambda v: int(v.rsplit("-v", 1)[1])))
for l in open(R83 + "manifest_all.jsonl"):
    m = json.loads(l)
    if m["row"] == "Reconciliation (locked)":
        b = (m.get("episode_dir") or "") + "/bill.json"; recon["test300"][m["task"]] = (json.load(open(b))["calls_used"] if m.get("video") and os.path.exists(b) else None, m.get("episode"))
# ---------------- unseen
um = {}; ug = {}
for f in glob.glob(CK + "/EXP-052/offline/meas_m014_*.jsonl"):
    for r in jl(f): um[r["video_id"]] = r
for f in glob.glob(CK + "/EXP-052/offline/gate_*.jsonl"):
    for r in jl(f): ug[r["video_id"]] = r
fe = json.load(open(PV + "/exp/results/EXP-052/offline/final_episodes.json"))
for k, v in fe.items():
    t, arm = k.split("|")
    if arm == "simonly": pools["unseen300"][t] = (v["episode_id"], sorted(v["videos"], key=lambda x: int(x.rsplit("-v", 1)[1])))
for l in open(R83 + "manifest3.jsonl"):
    m = json.loads(l)
    if m["row"] == "Reconciliation (Unseen)":
        b = (m.get("episode_dir") or "") + "/bill.json"; recon["unseen300"][m["task"]] = (json.load(open(b))["calls_used"] if m.get("video") and os.path.exists(b) else None, m.get("episode"))
MEAS = {"test300": (om, og), "unseen300": (um, ug)}
r3b = json.load(open(PV + "/exp/results/EXP-024/r3/r3b_reselect_m014_offline.json"))["per_task"]
s8u = json.load(open(PV + "/exp/results/EXP-052/readout_052.json"))["per_task_pass"]; s8u = dict(zip(s8u["order"], s8u["S_best8_m"]))
res = {"rule": "EXP-087 spec 2-3", "tasks": {}}; chk = collections.Counter()
for sp, pool in pools.items():
    meas, gate = MEAS[sp]; res["tasks"][sp] = {}
    for t, (ep, vids) in sorted(pool.items()):
        if not vids: continue
        cs = [cand(t, v, int(v.rsplit("-v", 1)[1]) - 1, meas, gate) for v in vids]
        c_raw = recon[sp].get(t, (None, None))[0]; ci = 8 if c_raw is None else min(8, int(c_raw))
        pre = [c for c in cs if c["k"] + 1 <= ci]; pk = pick(pre); p8 = pick(cs)
        stop = next((c for c in cs if c["pass"]), None); stop_v = (stop or p8)["video_id"]; stop_calls = (stop["k"] + 1) if stop else 8
        if sp == "test300": chk["test_c8_pick_eq_r3b"] += int(p8["video_id"] == r3b[t]["measure_pick"]); chk["test_n"] += 1
        else: chk["unseen_c8_pass_eq_s8"] += int(bool(p8["pass"]) == bool(s8u.get(t))); chk["unseen_n"] += 1
        res["tasks"][sp][t] = {"episode": ep, "c_i": ci, "recon_calls_raw": c_raw, "n_pool": len(vids), "prefix_n": len(pre), "pick_ci": pk["video_id"] if pk else None, "pick_ci_pass": bool(pk and pk["pass"]),
                               "pick8": p8["video_id"], "stop": stop_v, "stop_calls": stop_calls, "stop_found": bool(stop)}
res["self_checks"] = dict(chk)
json.dump(res, open(out + ".tmp", "w"), indent=1); os.replace(out + ".tmp", out)
print(json.dumps(res["self_checks"]), {sp: len(v) for sp, v in res["tasks"].items()})
