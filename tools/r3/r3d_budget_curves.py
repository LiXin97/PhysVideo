"""R3 efficiency curves (D-215 add. 2; rules registered before any computation; description only, not a verdict).
Data: the R3 item-2 batch -- A-locked b8 (CK/EXP-032/e32-test-restricted-b8, 300 tasks) and the EXP-002 test sim_only b8 pool (300 tasks x 8 clips,
offline m0.1.4 + g0.1 from r3_meas_m014.jsonl / r3_gate.jsonl). No new generation. Rulers: m0.1.4 on the 300 tasks, m-ind (m-ind-v1.1) on
the 240 single-event tasks.
Curve 1, b = 1..8 (fixed policy truncated at b, not a policy tuned for b):
  loop      first b renders of the A-locked episode: the first render whose in-loop m0.1.4 meets every VISIBLE target (and gate) stops the loop and is
            delivered (its call count); if none of the first b does, the arm's own end-of-budget rule picks among the first b (lowest worst scaled
            error to the visible targets, gate fail / unmeasurable last, ties -> higher confidence, then earlier; harness.best_measured). b = 8 must
            reproduce the delivered clip of every episode (self-check).
  selection the sim_only pool in seed order, first b clips, the same m0.1.4 measure-pick rule (official A1: sel_measure, -conf, k).
  pass      hidden-reference pass under m0.1.4 (values rounded to 4 significant digits like the bill) and under m-ind (gate AND every primary
            m-ind status ok and within tolerance; unmeasurable = fail). A task with no render fails.
  per b     task-paired bootstrap 10,000, default_rng(0).integers(0, n, (10000, n)), 95 % percentile interval: loop, selection, loop - selection.
Curve 2: pass vs actual mean calls: loop = mean calls used at each truncation (stop call or b, capped by the episode's own calls); selection x = b.
Modes: plan (CPU; delivered clip per b, parity checks, writes the clips lacking an m-ind reading) / curves (needs the m-ind records).
usage: python3 tools/r3/r3d_budget_curves.py plan|curves [--mind_extra CURVE_MIND.jsonl]
"""
import argparse, collections, json, math, os, sys
import numpy as np
PV = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [os.path.join(PV, "code")]
from srm.consts import PRIMARY  # noqa: E402
from srm.tolerance import scaled_err, within  # noqa: E402

CK = os.environ.get("SRM_RUNS_ROOT", "<RUNS_ROOT>")
AL = f"{CK}/EXP-032/e32-test-restricted-b8"; SIM = f"{CK}/EXP-002/test-sim_only"; R3 = f"{CK}/EXP-024/r3"
OUTD = f"{PV}/exp/results/EXP-024/r3"
BS = list(range(1, 9))


def jl(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def vnum(v):
    return int(v.rsplit("-v", 1)[1])


def r4(x):
    return float(f"{x:.4g}")


def clip_info(t, meas, gate, hid, vis):
    """candidate record of one clip (a1_pool_readout.candidates logic): pass vs hidden (rounded values), vs visible targets (selection / stop)."""
    q = (meas or {}).get("quantities") or {}
    g_ok = bool((gate or {}).get("pass"))
    tgt = {x["name"]: x["value"] for x in vis["targets"]}
    kq = hid["key_quantities"]
    ok_h = ok_t = True; worst = 0.0; conf = 1.0
    for n in PRIMARY[hid["phenomenon"]]:
        qq = q.get(n) or {}
        st = qq.get("status") == "ok"
        val = qq.get("value") if st else None
        vr = r4(val) if isinstance(val, (int, float)) else val
        ok_h = ok_h and st and within(n, vr, kq[n])
        ok_t = ok_t and st and within(n, val, tgt[n])
        worst = max(worst, scaled_err(n, val, tgt[n]))
        conf = min(conf, qq.get("confidence") or 0.0)
    return {"pass": bool(ok_h and g_ok), "tgt_ok": bool(ok_t and g_ok), "sel": worst if g_ok else math.inf, "conf": conf, "measured": meas is not None, "gate": g_ok}


def mind_ok(rec_q, gate_ok, hid):
    return bool(gate_ok and all((rec_q.get(n) or {}).get("status") == "ok" and within(n, rec_q[n]["value"], hid["key_quantities"][n]) for n in PRIMARY[hid["phenomenon"]]))


def loop_deliver(clips, b):
    """clips = ordered list of dicts (video_id + clip_info); returns (delivered clip or None, calls)."""
    sub = clips[:b]
    if not sub:
        return None, 0
    for i, c in enumerate(sub):
        if c["tgt_ok"]:
            return c, i + 1
    ms = [c for c in sub if c["measured"]]
    if not ms:
        return sub[-1], len(sub)
    return min(ms, key=lambda c: (c["sel"], -c["conf"], sub.index(c))), len(sub)


def load():
    sc = {r["task_id"]: r for r in jl(f"{AL}/scores.jsonl")}
    ss = {r["task_id"]: r for r in jl(f"{SIM}/scores.jsonl")}
    ts = sorted(sc)
    assert len(ts) == 300 and sorted(ss) == ts
    off_m = {r["video_id"]: r for r in jl(f"{R3}/r3_meas_m014.jsonl")}; off_g = {r["video_id"]: r for r in jl(f"{R3}/r3_gate.jsonl")}
    D = {}
    for t in ts:
        split = t.split("-")[1]
        hid = json.load(open(f"{PV}/data/physspec/v1/hidden/{split}/{t}.json")); vis = json.load(open(f"{PV}/data/physspec/v1/visible/{split}/{t}.json"))
        st = json.load(open(f"{AL}/episodes/{sc[t]['episode_id']}/state.json"))
        loop = []
        for v in sorted(st["videos"], key=vnum):
            c = clip_info(t, st["videos"][v].get("measure"), st["videos"][v].get("gate"), hid, vis); c["video_id"] = v; loop.append(c)
        sst = json.load(open(f"{SIM}/episodes/{ss[t]['episode_id']}/state.json"))
        pool = []
        for k, v in enumerate(sorted(sst["videos"], key=vnum)):
            c = clip_info(t, off_m.get(v), off_g.get(v), hid, vis); c["video_id"] = v; c["k"] = k; pool.append(c)
        D[t] = {"hid": hid, "vis": vis, "loop": loop, "pool": pool, "ep": sc[t]["episode_id"], "final": st.get("final_video_id"), "al_pass": bool(sc[t]["pass"]),
                "al_calls": sc[t]["calls_used"], "sim_ep": ss[t]["episode_id"], "phen": hid["phenomenon"]}
    return ts, D


def plan():
    ts, D = load()
    bad = []
    need = {}
    for t in ts:
        d = D[t]
        c8, n8 = loop_deliver(d["loop"], 8)
        if (c8 or {}).get("video_id") != d["final"] or bool(c8 and c8["pass"]) != d["al_pass"]:
            bad.append((t, (c8 or {}).get("video_id"), d["final"], bool(c8 and c8["pass"]), d["al_pass"]))
        for b in BS:
            c, _ = loop_deliver(d["loop"], b)
            if c is not None and t.startswith("P") and c["video_id"] != d["final"]:
                need[c["video_id"]] = {"task_id": t, "episode": d["ep"], "b": sorted({*need.get(c["video_id"], {}).get("b", []), b})}
    r = {"parity_bad": bad[:10], "n_parity_bad": len(bad), "p_tasks": sum(t.startswith("P") for t in ts),
         "loop_clips_needing_mind_beyond_delivered": len(need), "need": need,
         "episodes_calls": dict(collections.Counter(D[t]["al_calls"] for t in ts))}
    json.dump(r, open(f"{OUTD}/r3d_plan.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in r.items() if k != "need"}))
    if bad:
        sys.exit(3)


def ci(x, idx):
    x = np.asarray(x, float); m = x[idx].mean(1)
    return [round(float(np.percentile(m, 2.5)), 4), round(float(np.percentile(m, 97.5)), 4)]


def stat(x, idx):
    return {"mean": round(float(np.mean(x)), 4), "ci95": ci(x, idx)}


def curves(extra):
    from srm import measure_ind as MI
    ts, D = load()
    MI.load_cfg(f"{PV}/srm/m-ind-v1.1.json")        # P1-P5 estimators identical to the frozen version (v1.2 only added a C3 key)
    mrec = {}                                                    # video_id -> m-ind quantities
    for r in jl(f"{CK}/EXP-032/mind/mind_b8.jsonl"):
        if r.get("mind") and r["mind"].get("quantities"):
            mrec[r["video_id"]] = r["mind"]["quantities"]
    for r in jl(f"{R3}/r3_mind.jsonl"):
        mrec[r["video_id"]] = r["quantities"]
    if extra:
        for r in jl(extra):
            mrec[r["video_id"]] = MI.from_raw(r["raw"], r["task"] if isinstance(r["task"], dict) else json.load(open(r["task"])))["quantities"]
    P = [t for t in ts if t.startswith("P")]
    assert len(P) == 240
    missing = set()

    def ind(t, c):
        if c is None:
            return 0.0
        q = mrec.get(c["video_id"])
        if q is None:
            missing.add(c["video_id"]); return 0.0
        return float(mind_ok(q, c["gate"], D[t]["hid"]))
    L014 = {b: np.zeros(300) for b in BS}; S014 = {b: np.zeros(300) for b in BS}; CALLS = {b: np.zeros(300) for b in BS}
    LI = {b: np.zeros(240) for b in BS}; SI = {b: np.zeros(240) for b in BS}
    for i, t in enumerate(ts):
        d = D[t]
        for b in BS:
            c, n = loop_deliver(d["loop"], b)
            L014[b][i] = float(bool(c and c["pass"])); CALLS[b][i] = n
            sub = d["pool"][:b]
            pk = min(sub, key=lambda c_: (c_["sel"], -c_["conf"], c_["k"])) if sub else None
            S014[b][i] = float(bool(pk and pk["pass"]))
            if t in P:
                j = P.index(t); LI[b][j] = ind(t, c); SI[b][j] = ind(t, pk)
    if missing:
        json.dump(sorted(missing), open(f"{OUTD}/r3d_missing_mind.json", "w"))
        sys.exit(f"STOP: {len(missing)} clips lack an m-ind reading (see r3d_missing_mind.json)")
    i3, i2 = np.random.default_rng(0).integers(0, 300, size=(10000, 300)), np.random.default_rng(0).integers(0, 240, size=(10000, 240))
    res = {"item": "R3 efficiency curves (D-215 add. 2), description only", "code": "tools/r3/r3d_budget_curves.py", "n_boot": 10000, "boot_seed": 0,
           "rules": "fixed policy truncated at b (not a policy tuned for b); see the script docstring", "b8_parity": "loop delivery at b=8 reproduces the final video and pass of all 300 A-locked episodes (plan stage)",
           "m014_300": {}, "mind_240": {}, "curve2_calls": {}}
    sel8 = None
    for b in BS:
        res["m014_300"][b] = {"loop": stat(L014[b], i3), "selection": stat(S014[b], i3), "loop_minus_selection": stat(L014[b] - S014[b], i3)}
        res["mind_240"][b] = {"loop": stat(LI[b], i2), "selection": stat(SI[b], i2), "loop_minus_selection": stat(LI[b] - SI[b], i2)}
        res["curve2_calls"][b] = {"loop_mean_calls_300": round(float(CALLS[b].mean()), 3), "loop_mean_calls_240": round(float(CALLS[b][[ts.index(t) for t in P]].mean()), 3), "selection_calls": b}
    r8 = json.load(open(f"{OUTD}/r3b_reselect_m014_offline.json"))
    res["parity_vs_r3b"] = {"selection_b8_m014": res["m014_300"][8]["selection"]["mean"], "r3b_measure_selector": r8["sim_only_pass"]["measure"]["mean"],
                            "loop_b8_m014": res["m014_300"][8]["loop"]["mean"], "r3b_A_locked": r8["A_locked_pass"]["mean"]}
    json.dump(res, open(f"{OUTD}/r3_budget_curves.json.tmp", "w"), indent=1); os.replace(f"{OUTD}/r3_budget_curves.json.tmp", f"{OUTD}/r3_budget_curves.json")
    print(json.dumps({"parity_vs_r3b": res["parity_vs_r3b"], "b1": res["m014_300"][1], "b8": res["m014_300"][8], "mind_b8": res["mind_240"][8]}, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["plan", "curves"]); ap.add_argument("--mind_extra", default=None); a = ap.parse_args()
    plan() if a.mode == "plan" else curves(a.mind_extra)
