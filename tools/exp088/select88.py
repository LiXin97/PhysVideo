#!/usr/bin/env python3
""" 11-05 EXP-088 (R1): pick one clip per task from its candidate pool = c_i original renders (original episode state: m0.1.4 / g0.1 measure+gate) + the new renders (run episode state),
by the S_best8_m rule of EXP-052 (readout52.cand / pick_measure: smallest worst scaled error among g0.1-passing clips; ties -> higher confidence, then lower k; gate fail ranks last).
Pool order k = original renders in generation order, then new renders by k. Slots whose render failed stay empty (no substitute). Tasks with no delivery: no pick (fail).
usage: python3 select88.py --split test300 [--plan plan.jsonl|plan_smoke.jsonl] [--run run|run_smoke] -> CK/EXP-088/<split>/picks[_smoke].json"""
import argparse, importlib.util, json, math, os, sys
PV = os.environ.get("SRM_REPO_ROOT", "<REPO_ROOT>"); CK = os.environ.get("SRM_RUNS_ROOT", "<RUNS_ROOT>")
sys.path.insert(0, PV + "")
spec = importlib.util.spec_from_file_location("a1", f"{PV}/tools/exp002/sel/a1_pool_readout.py"); A1 = importlib.util.module_from_spec(spec); spec.loader.exec_module(A1)
def r4(m):
    m = json.loads(json.dumps(m or {}))
    for q in (m.get("quantities") or {}).values():
        if isinstance(q.get("value"), (int, float)): q["value"] = float(f"{q['value']:.4g}")
    return m
def cand(t, vid, k, meas, gate):
    ns = type("N", (), dict(data=f"{PV}/data/physspec/v1", k=1, id_fmt=vid, missing="fail"))()
    c = A1.candidates(ns, t, {vid: meas.get(vid)}, {vid: gate.get(vid)}, {}, {})[0]
    cr = A1.candidates(ns, t, {vid: r4(meas.get(vid))}, {vid: gate.get(vid)}, {}, {})[0]
    c["pass_unrounded"] = c["pass"]; c["pass"] = cr["pass"]; c["k"] = k; c["video_id"] = vid
    return c
def pick_measure(cs): return min(cs, key=lambda c: (c["sel_measure"], -c["conf"], c["k"])) if cs else None
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--split", required=True); ap.add_argument("--plan", default="plan.jsonl"); ap.add_argument("--run", default="run"); ap.add_argument("--exclude", default="", help="JSON {task: [video_id,...]} removed from the pool (D-383: original clip lost + re-render failed / sha mismatch); slot stays empty, k unchanged"); a = ap.parse_args()
    EXC = json.load(open(a.exclude)) if a.exclude and os.path.exists(a.exclude) else {}
    base = f"{CK}/EXP-088/{a.split}"; plan = [json.loads(l) for l in open(f"{base}/{a.plan}")]; out = {}
    for p in plan:
        t = p["task"]
        if p.get("why_no_new") == "not_delivered_or_no_program": out[t] = {"pick": None, "why": "not_delivered"}; continue
        ost = json.load(open(p["orig_episode_dir"] + "/state.json")); vids = list(ost["videos"]); V = dict(ost["videos"])
        if p["n_new"]:
            nst = json.load(open(f"{base}/{a.run}/episodes/{p['episode_id']}/state.json"))
            byseed = {v["seed"]: (vid, v) for vid, v in nst["videos"].items() if vid not in p["orig_videos"]}      # match by SEED: after retries / node-loss repairs the video id of a seed can differ from the planned one
            for n in p["new"]:
                if n["seed"] in byseed: vid, v = byseed[n["seed"]]; vids.append(vid); V[vid] = v
        meas = {v: V[v].get("measure") for v in vids}; gate = {v: V[v].get("gate") for v in vids}
        cs = [cand(t, v, k, meas, gate) for k, v in enumerate(vids) if v not in set(EXC.get(t, []))]; pk = pick_measure(cs)
        out[t] = {"pick": pk["video_id"], "src": "orig" if pk["video_id"] in ost["videos"] else "new", "is_delivered": pk["video_id"] == p["orig_final_video"], "k": pk["k"], "c_i": p["c_i"],
                  "n_new_planned": p["n_new"], "n_new_present": len(vids) - p["c_i"], "pool_size": len(cs), "excluded": EXC.get(t, []), "pass_m014_gated": bool(pk["pass"]), "gate": bool(pk["gate"]), "sel_measure": None if math.isinf(pk["sel_measure"]) else pk["sel_measure"],
                  "pool_pass_m014": [bool(c["pass"]) for c in cs]}
    o = f"{base}/picks{'_smoke' if a.run == 'run_smoke' else ''}.json"; json.dump(out, open(o + ".tmp", "w"), indent=0); os.replace(o + ".tmp", o)
    ok = [x for x in out.values() if x.get("pick")]
    print(a.split, "tasks", len(out), "picked", len(ok), "from new", sum(x["src"] == "new" for x in ok), "delivered kept", sum(x["is_delivered"] for x in ok), "m0.1.4 gated pass", sum(x["pass_m014_gated"] for x in ok))
