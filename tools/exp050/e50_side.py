"""EXP-050 side-by-side and secondary readings (spec rows 26-27; 10-23, 'zero render'). Report only, CPU.
1  Side by side: EXP-034 (Wan2.2-Fun-Control, same 150 test2 tasks) D_034 = A-locked('restricted') - sim_only delivered, and D_Cosmos (EXP-050), each under three rulers:
 m-alt-v2 (150 tasks), m-ind-v1.1 (P tasks 120), m0.1.4 + g0.1 (in-loop, 150 tasks); then the cross-generator difference D_Cosmos - D_034, task-paired bootstrap (10,000, seed 0).
   Unmeasurable share per arm per generator (any primary quantity of the ruler not 'ok'); a delivered clip with no reading (EXP-034 clips never synced) counts as a fail (D-139), is listed, and the
   difference is repeated without the tasks where either 034 arm has no reading. EXP-034 sim_only delivered clip = the D-199 v2 re-pick (3 episodes changed).
   EXP-049 K81 is not included (not finished).
2  Secondary: per arm mean generator calls (bill calls_used), the A-locked calls_used distribution, drift rate and guardrail refusals. Drift = the delivered clip's own simulation meets the hidden reference
   (every primary key quantity of sims/<sim_id>.json within tolerance of the reference) and the clip fails under the ruler; rate over all tasks and over the tasks whose simulation meets the reference.
3  Call-aligned (EXP-050): for each task n_t = the actual number of generator calls of the A-locked episode (bill calls_used); the sim_only episode takes its first n_t clips (call order = clip index v01, v02, ...), picks one with the
   m0.1.4 + g0.1 selector rule (offline readings), and that clip is scored by m-alt-v2 (and by m-ind on P tasks); D = A-locked - that pick, task-paired bootstrap.
usage: python3 tools/exp050/e50_side.py --out exp/results/EXP-050/e50_side.json"""
import argparse, collections, glob, json, math, os, re, sys
PV = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(PV, "tools", "d105")); sys.path.insert(0, os.path.join(PV, "code"))
import common as K  # noqa: E402
import numpy as np  # noqa: E402
from srm.consts import PRIMARY  # noqa: E402
from srm.tolerance import scaled_err, within  # noqa: E402

CK = os.environ.get("SRM_RUNS_ROOT", "<RUNS_ROOT>"); E = f"{CK}/EXP-050"; E34 = f"{CK}/EXP-034"
jl = lambda p: [json.loads(l) for l in open(p) if l.strip()]  # noqa: E731


def r4(q):
    q = json.loads(json.dumps(q or {}))
    for x in q.values():
        if isinstance(x.get("value"), (int, float)):
            x["value"] = float(f"{x['value']:.4g}")
    return q


def episodes(root):
    out = {}
    for p in sorted(glob.glob(f"{root}/episodes/*/state.json")):
        d = os.path.dirname(p)
        if os.path.exists(d + "/bill.json"):
            st = json.load(open(p)); st["_dir"] = d; st["_bill"] = json.load(open(d + "/bill.json")); out[st["task_id"]] = st
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
    swap = {x["episode"]: x["pick_v2"] for x in json.load(open(f"{CK}/EXP-007g/rescore_v2/simpick.json"))["sim034"]["episodes"] if x["changed"]}
    G = {"cosmos": {"sim_only": episodes(f"{E}/e50-test2-sim_only-b8"), "restricted": episodes(f"{E}/e50-test2-restricted-b8")},
         "wan034": {"sim_only": episodes(f"{E34}/e34-test2-sim_only-b8"), "restricted": episodes(f"{E34}/e34-test2-restricted-b8")}}
    ts = sorted(G["cosmos"]["sim_only"]); assert len(ts) == 150 and all(sorted(G[g][arm]) == ts for g in G for arm in G[g])
    malt = {"cosmos": {r["video_id"]: r for r in jl(f"{E}/rulers/malt_v2_e50.jsonl")}, "wan034": {r["video_id"]: r for r in jl(f"{E}/rulers/malt_v2_e34.jsonl")}}
    mind = {"cosmos": {r["video_id"]: r for r in jl(f"{os.environ.get('E50_MIND_DIR', E + '/rulers')}/mind_e50.jsonl")}, "wan034": {r["video_id"]: r for r in jl(f"{E34}/rulers/mind_e34.jsonl")}}
    for r in jl(f"{E34}/rulers/simpick_mind.jsonl"):
        mind["wan034"][r["video_id"].replace("sim_only_v2::", "sim_only::")] = r
    tab = {(r["arm"], r["task_id"]): r for r in jl(f"{PV}/exp/results/EXP-034/arm_table_v2.jsonl")}
    off_m = {}
    for f in sorted(glob.glob(f"{E}/offline/m014_*.jsonl")):
        for r in jl(f):
            off_m[r["video_id"]] = r
    off_g = {r["video_id"]: r for r in jl(f"{E}/offline/gate_final.jsonl")}

    def delivered(g, arm, t):
        st = G[g][arm][t]
        return swap.get(st["episode_id"]) if (g == "wan034" and arm == "sim_only" and st["episode_id"] in swap) else st["_bill"]["final"]["video_id"]

    def judge(R, g, arm, t, hid, vid):
        """-> dict(pass, meas, has) of the delivered clip under ruler R. EXP-034: gate and the m0.1.4 reading of the delivered clip come from arm_table_v2.jsonl (for the 3 sim_only episodes whose
        delivered clip changed under the D-199 v2 re-pick the old state.json holds no gate / measure of that clip)."""
        st = G[g][arm][t]; prim = PRIMARY[hid["phenomenon"]]; kq = hid["key_quantities"]; v = st["videos"][vid]
        gate = bool(tab[(arm, t)]["gate_pass"]) if g == "wan034" else bool((v.get("gate") or {}).get("pass"))
        if R == "m014":
            if g == "wan034":
                r = tab[(arm, t)]
                return {"pass": bool(r["pass"]), "meas": bool(r["all_quantities_ok"]), "has": True}
            q = r4((v.get("measure") or {}).get("quantities"))
        else:
            rec = (malt if R == "malt" else mind)[g].get(f"{arm}::{vid}")
            if rec is None:
                return {"pass": False, "meas": False, "has": False}
            q = rec.get("quantities") or {}
        ok = all((q.get(n) or {}).get("status") == "ok" for n in prim)
        return {"pass": bool(gate and ok and all(within(n, q[n]["value"], kq[n]) for n in prim)), "meas": ok, "has": True}

    hid = {t: json.load(open(f"{PV}/data/physspec/v1/hidden/test2/{t}.json")) for t in ts}
    P = [t for t in ts if t.startswith("P")]
    D = {}
    for g in G:
        for arm in ("restricted", "sim_only"):
            for R in ("m014", "malt", "mind"):
                for t in ts:
                    if R == "mind" and not t.startswith("P"):
                        continue
                    vid = delivered(g, arm, t); D[g, arm, R, t] = judge(R, g, arm, t, hid[t], vid)
    idx = {}
    bi = lambda n: idx.setdefault(n, K.A1.boot_idx(n))  # noqa: E731
    res = {"item": "EXP-050 spec rows 26-27 side-by-side / secondary / call-aligned", "code": "tools/exp050/e50_side.py", "n_boot": K.A1.NBOOT, "boot_seed": 0, "side_by_side": {}, "unmeasurable": {}}
    for R, tsel in (("malt", ts), ("mind", P), ("m014", ts)):
        v = lambda g, arm: np.array([float(D[g, arm, R, t]["pass"]) for t in tsel])  # noqa: E731
        ix = bi(len(tsel)); mc = lambda x: K.mean_ci(x, ix)  # noqa: E731
        dC, d34 = v("cosmos", "restricted") - v("cosmos", "sim_only"), v("wan034", "restricted") - v("wan034", "sim_only")
        has34 = np.array([D["wan034", "restricted", R, t]["has"] and D["wan034", "sim_only", R, t]["has"] for t in tsel])
        row = {"n_tasks": len(tsel), "pass": {f"{g}/{arm}": mc(v(g, arm)) for g in G for arm in ("restricted", "sim_only")},
               "D_Cosmos(A-locked - sim_only)": mc(dC), "D_034(A-locked - sim_only)": mc(d34), "D_Cosmos - D_034": mc(dC - d34), "n_tasks_034_arm_without_reading": int((~has34).sum())}
        if (~has34).any():
            ts2 = [t for t, h in zip(tsel, has34) if h]; ix2 = bi(len(ts2)); m2 = lambda x: K.mean_ci(x, ix2)  # noqa: E731
            vv = lambda g, arm: np.array([float(D[g, arm, R, t]["pass"]) for t in ts2])  # noqa: E731
            dC2, d342 = vv("cosmos", "restricted") - vv("cosmos", "sim_only"), vv("wan034", "restricted") - vv("wan034", "sim_only")
            row["without_tasks_lacking_034_reading"] = {"n_tasks": len(ts2), "D_Cosmos": m2(dC2), "D_034": m2(d342), "D_Cosmos - D_034": m2(dC2 - d342)}
        res["side_by_side"][R] = row
        res["unmeasurable"][R] = {f"{g}/{arm}": {"n": len(tsel), "unmeasurable_among_read": round(float(np.mean([not D[g, arm, R, t]["meas"] for t in tsel if D[g, arm, R, t]["has"]])), 4),
                                                "no_reading": int(sum(not D[g, arm, R, t]["has"] for t in tsel)),
                                                "unmeasurable_incl_no_reading": round(float(np.mean([not D[g, arm, R, t]["meas"] for t in tsel])), 4)} for g in G for arm in ("restricted", "sim_only")}
    # 2 secondary
    sec = {"calls": {}, "A_locked_calls_distribution": {}, "drift": {}, "guardrail": {}}
    for g in G:
        for arm in ("restricted", "sim_only"):
            c = [G[g][arm][t]["_bill"]["calls_used"] for t in ts]
            sec["calls"][f"{g}/{arm}"] = {"mean": round(float(np.mean(c)), 3), "sum": int(sum(c))}
        c = collections.Counter(G[g]["restricted"][t]["_bill"]["calls_used"] for t in ts)
        sec["A_locked_calls_distribution"][g] = {str(k): c.get(k, 0) for k in range(1, 9)}
        for arm in ("restricted", "sim_only"):
            for R, tsel in (("malt", ts), ("mind", P), ("m014", ts)):
                simok, dr = 0, 0
                for t in tsel:
                    vid = delivered(g, arm, t); st = G[g][arm][t]
                    sj = f"{st['_dir']}/sims/{st['videos'][vid]['sim_id']}.json"; kq = (json.load(open(sj)).get("key_quantities") or {}) if os.path.isfile(sj) else {}
                    sim_pass = all(n in kq and within(n, kq[n], hid[t]["key_quantities"][n]) for n in PRIMARY[hid[t]["phenomenon"]])
                    simok += sim_pass; dr += bool(sim_pass and not D[g, arm, R, t]["pass"])
                sec["drift"][f"{g}/{arm}/{R}"] = {"n_tasks": len(tsel), "sim_meets_reference": simok, "drift": dr, "rate_over_tasks": round(dr / len(tsel), 4), "rate_over_sim_meets": round(dr / simok, 4) if simok else None}
    for line in open(f"{E}/status.txt"):
        m = re.search(r"E50_DONE (\S+) rc=0 \(turns,rej,rate,attempts,refused,rate\)=(\S+) ", line)
        if m:
            tu, rj, rt, at, rf, rr = m.group(2).split(",")
            sec["guardrail"][m.group(1)] = {"turns": int(tu), "rejected_turns": int(rj), "render_attempts": int(at), "guardrail_refused": int(rf)}
    sec["guardrail"]["wan034"] = "not applicable (no guardrail in the Wan2.2-Fun-Control path)"
    res["secondary"] = sec
    # 3 call-aligned (EXP-050)
    Sg, Ag = G["cosmos"]["sim_only"], G["cosmos"]["restricted"]
    ns = type("N", (), {})(); ns.data = f"{PV}/data/physspec/v1"; ns.k = 1; ns.id_fmt = ""; ns.missing = "fail"
    ca = {R: {"A": [], "S_prefix_pick": [], "S_delivered": []} for R in ("malt", "mind")}; tl = {R: [] for R in ca}; nts = []
    for t in ts:
        a_st = Ag[t]; fv = a_st["_bill"]["final"]["video_id"]; n_t = a_st["_bill"]["calls_used"]; nts.append(n_t)    # the episode's actual number of generator calls (bill), not calls_used_at of the delivered clip
        st = Sg[t]; vids = sorted(st["videos"], key=lambda v: int(v.rsplit("-v", 1)[1])); pref = vids[:n_t]     # sim_only submits its renders as one batch (calls_used_at is the batch total), so call order = the clip index v01, v02, ...
        cands = []
        for k, v in enumerate(pref):
            ns.id_fmt = v
            c = K.A1.candidates(ns, t, {v: off_m.get(v)}, {v: off_g.get(v)}, {}, {})[0]; c["k"] = k; c["video_id"] = v; cands.append(c)
        pick = min(cands, key=lambda c: (c["sel_measure"], -c["conf"], c["k"])) if cands else None
        for R in ca:
            if R == "mind" and not t.startswith("P"):
                continue
            def score(vid, arm_st, arm):
                if vid is None:
                    return 0.0
                vv = arm_st["videos"][vid]
                gate = bool((off_g.get(vid) or {}).get("pass")) if (arm == "sim_only" and vid != arm_st.get("final_video_id")) else bool((vv.get("gate") or {}).get("pass"))
                rec = (malt if R == "malt" else mind)["cosmos"].get(f"{arm}::{vid}")
                if rec is None:
                    return 0.0
                q = rec.get("quantities") or {}; prim = PRIMARY[hid[t]["phenomenon"]]
                return float(gate and all((q.get(n) or {}).get("status") == "ok" and within(n, q[n]["value"], hid[t]["key_quantities"][n]) for n in prim))
            ca[R]["A"].append(score(fv, a_st, "restricted")); ca[R]["S_prefix_pick"].append(score(pick["video_id"] if pick else None, st, "sim_only"))
            ca[R]["S_delivered"].append(score(st.get("final_video_id"), st, "sim_only")); tl[R].append(t)
    res["call_aligned"] = {"n_t_distribution": {str(k): v for k, v in sorted(collections.Counter(nts).items())}, "mean_n_t": round(float(np.mean(nts)), 3),
                           "sim_only_mean_clips_available": round(float(np.mean([min(nt, len(Sg[t]["videos"])) for t, nt in zip(ts, nts)])), 3)}
    for R in ca:
        A_, S_, Dl_ = (np.array(ca[R][k]) for k in ("A", "S_prefix_pick", "S_delivered")); ix = bi(len(A_)); mc = lambda x: K.mean_ci(x, ix)  # noqa: E731
        res["call_aligned"][R] = {"n_tasks": len(A_), "A_locked": mc(A_), "sim_only_prefix_pick_m014": mc(S_), "sim_only_delivered": mc(Dl_), "D(A_locked - prefix pick)": mc(A_ - S_), "D(A_locked - delivered)": mc(A_ - Dl_)}
    K.wjson(a.out, res)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
