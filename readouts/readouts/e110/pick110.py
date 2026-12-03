#!/usr/bin/env python3
"""pick110.py: the S+m pick of EXP-110 (spec exp/queue/EXP-110.md section 3)., 2026-11-12.

Per planner and task, among the pool clips listed in clips.jsonl, the S_best8_m rule of EXP-087 with c = 8:
lowest worst scaled error to the visible targets under m0.1.4, gate g0.1 fail last, ties -> higher confidence, then lower k;
the pass flag uses 4-significant-digit rounding. r4(), cand() and pick() below are copied verbatim from
tools/exp087/select087.py, which calls candidates of tools/exp002/sel/a1_pool_readout.py.

usage:
  python3 -I pick110.py --clips clips.jsonl --meas 'out/m014_*.jsonl' --gate 'out/gate_*.jsonl' --out picks.jsonl
      clips.jsonl: one row per pool clip {planner, task, video_id, delivered}; k is read from the '-vNN' suffix (k = NN - 1)
      picks.jsonl: one row per (planner, task) with a non-empty pool
  python3 -I pick110.py --selfcheck
      reproduces the stored measurement picks of the Qwen3.5-397B test pool (EXP-024 r3b) with this code; exits 1 on any mismatch
It prints counts only, never a pass rate.
"""
import sys, os, json, glob, math, importlib.util, collections, argparse, hashlib
PV = os.environ.get("SRM_REPO_ROOT", "<REPO_ROOT>"); CK = os.environ.get("SRM_RUNS_ROOT", "<RUNS_ROOT>")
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
kof = lambda v: int(v.rsplit("-v", 1)[1]) - 1
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]


def selfcheck():
    om = {r["video_id"]: r for r in jl(CK + "/EXP-024/r3/r3_meas_m014.jsonl")}; og = {r["video_id"]: r for r in jl(CK + "/EXP-024/r3/r3_gate.jsonl")}
    r3b = json.load(open(PV + "/exp/results/EXP-024/r3/r3b_reselect_m014_offline.json"))["per_task"]
    n = bad = 0
    for d in sorted(glob.glob(CK + "/EXP-002/test-sim_only/episodes/*")):
        ep = os.path.basename(d); t = ep.rsplit("-sim_only-", 1)[0]
        vids = sorted(json.load(open(d + "/state.json")).get("videos", {}), key=kof)
        if not vids or t not in r3b: continue
        p = pick([cand(t, v, kof(v), om, og) for v in vids]); n += 1
        if p["video_id"] != r3b[t]["measure_pick"]: bad += 1
    print(f"selfcheck: {n} tasks of the 397B test pool, {bad} picks differ from the stored measure_pick")
    sys.exit(1 if bad or n < 290 else 0)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--clips"); ap.add_argument("--meas"); ap.add_argument("--gate"); ap.add_argument("--out"); ap.add_argument("--selfcheck", action="store_true")
    a = ap.parse_args()
    if a.selfcheck: selfcheck()
    meas, gate = {}, {}
    for f in sorted(glob.glob(a.meas)):
        for r in jl(f): meas[r["video_id"]] = r
    for f in sorted(glob.glob(a.gate)):
        for r in jl(f): gate[r["video_id"]] = r
    pools = collections.defaultdict(list)
    for r in jl(a.clips): pools[(r["planner"], r["task"])].append(r)
    rows = []
    for (pl, t), cl in sorted(pools.items()):
        vids = sorted({c["video_id"] for c in cl}, key=kof)
        assert len(vids) == len(cl) <= 8, (pl, t, "duplicate or more than 8 clips")
        deliv = {c["video_id"] for c in cl if c.get("delivered")}
        p = pick([cand(t, v, kof(v), meas, gate) for v in vids])
        rows.append(dict(planner=pl, task=t, pool_size=len(vids), pool_videos=vids, picked_video_id=p["video_id"], picked_k=p["k"],
                         picked_is_delivered=p["video_id"] in deliv, sm_m014_pass=bool(p["pass"]), sm_gate_pass=bool(p["gate"]),
                         picked_has_meas_row=p["video_id"] in meas, picked_has_gate_row=p["video_id"] in gate))
    tmp = a.out + ".tmp"
    open(tmp, "w").write("".join(json.dumps(r) + "\n" for r in rows)); os.replace(tmp, a.out)
    n = collections.Counter(r["planner"] for r in rows)
    print("picks written:", dict(n), "| clips with meas rows", sum(1 for cl in pools.values() for c in cl if c["video_id"] in meas), "of", sum(len(v) for v in pools.values()),
          "| code sha16: pick110", sha(os.path.abspath(__file__)), "a1_pool_readout", sha(f"{PV}/tools/exp002/sel/a1_pool_readout.py"), "tolerance", sha(f"{PV}/srm/tolerance.py"))


if __name__ == "__main__":
    main()
