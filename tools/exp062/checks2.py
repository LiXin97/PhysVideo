#!/usr/bin/env python3
"""EXP-062 follow-up 2 (after the Codex strict-reading review): four zero-GPU checks on stored values. No estimates.

u of a clip = max over its required quantities of |measured - target| / ORIGINAL half-width (relative: 0.10 |ref|; bounce_height_ratio: 0.06);
unmeasured -> inf. u <= 1 passes originally, u <= 0.5 passes strict (same as margin.py). 'target' in items 1 and 4 = the hidden reference,
as in the scoring; in item 2 the STOP rule uses only the VISIBLE targets of the task (visible/<split>/<task>.json 'targets'), never the hidden reference.

1  tasks where recon_locked and sim_only_meas_sel both pass originally: paired u (max and per quantity) and the split
     (sim - target)/hw and (measured - sim)/hw per quantity (signed; mean / median / mean absolute).
     sim value, recon_locked   = key_quantities of sims/<sim_id>.json in the recon episode dir, sim_id of the DELIVERED clip (state.json videos[v].sim_id).
     sim value, sim_only_meas_sel = key_quantities of sims/<sim_id>.json in the EXP-002 test-sim_only episode dir, sim_id of the PICKED clip
       (r3b_reselect_m014_offline.json measure_pick -> state.json videos[v].sim_id); the pick's own program (the number of tasks whose 8 renders
       come from more than one program is reported).
     measured value: recon = scores.jsonl per_quantity.measured (bill, 4 significant digits); pick = r3_meas_m014.jsonl rounded to 4 significant digits.
2  sim-only 8-render pool, render in order and stop when measured, then the usual measurement pick over the 8 if no render satisfies the stop rule:
     (a) stop = every primary within the ORIGINAL tolerance of the visible target and gate (R3 loop_deliver logic); (b) stop = every primary within
     u <= 0.5 of the visible target and gate. Offline m0.1.4 + g0.1 readings of the pool (r3_meas_m014.jsonl / r3_gate.jsonl). Calls = position of the
     stopping render, else the number of renders of the task. Pass original / strict as in strict_curves.py; paired difference vs recon_locked b8
     (same tolerance on both sides), task bootstrap 10,000, default_rng(0), 95% percentile.
3  EXP-047e development arms (CK/EXP-047e/dev, 40 tasks): delivered clips re-judged with the independent-ruler readings (mind_dev_*.jsonl) under the
     original and the strict tolerance (the recorded 30/40 and 28/40 are arm 1 at m = 1.0 and m = 0.5, readout47e_dev.py rule).
4  rounding: u of the delivered / picked clips in [0.49, 0.51]; strict-Pass flips between 4-significant-digit values (the bills) and full-precision
     values (state.json measure of the episode; r3_meas_m014.jsonl); and the number of clips whose decision is undetermined under +/- half a unit
     of the 4th significant digit of each rounded measured value.
usage: python3 -I tools/exp062/checks2.py [--out exp/results/EXP-062/checks2.json]
"""
import argparse
import glob
import importlib.util
import json
import math
import os
import sys

sys.dont_write_bytecode = True
import numpy as np  # noqa: E402

PV = os.environ.get("SRM_REPO_ROOT", "<REPO_ROOT>")
_sp = importlib.util.spec_from_file_location("sc", f"{PV}/tools/exp062/strict_curves.py")
SC = importlib.util.module_from_spec(_sp)
_sp.loader.exec_module(SC)
SR, R = SC.SR, SC.R
from srm.consts import PRIMARY, TOLERANCE  # noqa: E402

CK, COLS = SR.CK, SR.COLS
EPS = 1e-12


def hw(q, ref):
    kind, tol = TOLERANCE[q]
    return tol if kind == "abs" else tol * abs(ref)


def r4(x):
    return float(f"{x:.4g}")


def stats(x):
    if not len(x):
        return {"n": 0}
    x = np.asarray(x, float)
    return {"n": int(len(x)), "mean": round(float(x.mean()), 4), "median": round(float(np.median(x)), 4), "mean_abs": round(float(np.abs(x).mean()), 4)}


def u_clip(phen, kq, qd, rnd=False):
    """max u and per-quantity u from {q: {value, status}}"""
    per, u = {}, 0.0
    for q in PRIMARY[phen]:
        d = (qd or {}).get(q) or {}
        v = d.get("value") if d.get("status") == "ok" else None
        if v is not None and rnd:
            v = r4(v)
        uq = INF if v is None or not math.isfinite(v) else abs(v - kq[q]) / hw(q, kq[q])
        per[q] = uq
        u = max(u, uq)
    return u, per


INF = float("inf")


# ------------------------------------------------------------------------------------------------ item 1
def item1(D, sc, ss):
    off = json.load(open(f"{PV}/exp/results/EXP-024/r3/r3b_reselect_m014_offline.json"))["per_task"]
    r3m = {r["video_id"]: r for r in SR.jl(f"{CK}/EXP-024/r3/r3_meas_m014.jsonl")}
    r3g = {r["video_id"]: r for r in SR.jl(f"{CK}/EXP-024/r3/r3_gate.jsonl")}
    recon_dir = f"{CK}/EXP-032/e32-test-restricted-b8/episodes"
    sim_dir = f"{CK}/EXP-002/test-sim_only/episodes"
    rows, miss = [], {"sim_file_missing_recon": 0, "sim_file_missing_pick": 0, "tasks_pool_multi_program": 0}
    n_rec = n_sel = 0
    for t in SR.ALL300:
        h = SR.hid(t); phen, kq = h["phenomenon"], h["key_quantities"]
        r = sc[t]
        po, _, dl = SR.bill_pass(r, 1.0)
        n_rec += int(po)
        p = off[t]
        ps = False
        if p["n_clips"] > 0:
            v = p["measure_pick"]
            q = json.loads(json.dumps((r3m.get(v) or {}).get("quantities") or {}))
            ps = bool((r3g.get(v) or {}).get("pass")) and all((q.get(n) or {}).get("status") == "ok" and SR.within_f(n, r4(q[n]["value"]), kq[n], 1.0) for n in PRIMARY[phen])
        n_sel += int(ps)
        if p["n_clips"] > 0:
            sst = json.load(open(f"{sim_dir}/{ss[t]['episode_id']}/state.json"))
            if len({x.get("sim_id") for x in sst["videos"].values()}) > 1:
                miss["tasks_pool_multi_program"] += 1
        if not (po and ps):
            continue
        st = json.load(open(f"{recon_dir}/{r['episode_id']}/state.json"))
        sid = st["videos"][st["final_video_id"]]["sim_id"]
        fr = f"{recon_dir}/{r['episode_id']}/sims/{sid}.json"
        sid2 = sst["videos"][p["measure_pick"]]["sim_id"]
        fs = f"{sim_dir}/{ss[t]['episode_id']}/sims/{sid2}.json"
        if not os.path.isfile(fr):
            miss["sim_file_missing_recon"] += 1; continue
        if not os.path.isfile(fs):
            miss["sim_file_missing_pick"] += 1; continue
        simr, sims_ = json.load(open(fr))["key_quantities"], json.load(open(fs))["key_quantities"]
        meas_r = {k: v["measured"] for k, v in r["per_quantity"].items()}
        qp = {n: (r3m[p["measure_pick"]]["quantities"].get(n) or {}).get("value") for n in PRIMARY[phen]}
        e = {"task": t, "phen": phen, "q": {}}
        for n in PRIMARY[phen]:
            h_ = hw(n, kq[n])
            e["q"][n] = {"rec": {"u": abs(meas_r[n] - kq[n]) / h_, "sim_t": (simr[n] - kq[n]) / h_, "m_s": (meas_r[n] - simr[n]) / h_},
                         "sel": {"u": abs(r4(qp[n]) - kq[n]) / h_, "sim_t": (sims_[n] - kq[n]) / h_, "m_s": (r4(qp[n]) - sims_[n]) / h_}}
        e["umax_rec"] = max(v["rec"]["u"] for v in e["q"].values()); e["umax_sel"] = max(v["sel"]["u"] for v in e["q"].values())
        rows.append(e)

    def pair(sub, key):
        d = np.array([key(e)[0] - key(e)[1] for e in sub])
        return {"n": len(d), "mean_u_recon_minus_sel": round(float(d.mean()), 4) if len(d) else None, "median_u_recon_minus_sel": round(float(np.median(d)), 4) if len(d) else None,
                "share_recon_smaller_u": round(float((d < 0).mean()), 4) if len(d) else None, "share_equal": round(float((d == 0).mean()), 4) if len(d) else None,
                "share_sel_smaller_u": round(float((d > 0).mean()), 4) if len(d) else None}
    out = {"n_recon_pass_orig": n_rec, "n_sel_pass_orig": n_sel, "n_both_pass_orig": len(rows) + miss["sim_file_missing_recon"] + miss["sim_file_missing_pick"],
           "n_used": len(rows), "missing": miss,
           "sim_value_fields": {"recon_locked": "sims/<sim_id>.json key_quantities of the delivered clip's sim_id (state.json videos[final_video_id].sim_id)",
                                "sim_only_meas_sel": "sims/<sim_id>.json key_quantities of the picked clip's sim_id in the EXP-002 test-sim_only episode"},
           "overall_umax": pair(rows, lambda e: (e["umax_rec"], e["umax_sel"])), "by_phenomenon_umax": {}, "by_phenomenon_quantity": {}, "by_quantity_pooled": {}}
    for p_ in COLS:
        sub = [e for e in rows if e["phen"] == p_]
        out["by_phenomenon_umax"][p_] = {**pair(sub, lambda e: (e["umax_rec"], e["umax_sel"])),
                                         "mean_umax_recon": round(float(np.mean([e["umax_rec"] for e in sub])), 4) if sub else None,
                                         "mean_umax_sel": round(float(np.mean([e["umax_sel"] for e in sub])), 4) if sub else None}
        for n in PRIMARY[sub[0]["phen"]] if sub else []:
            side = lambda s, f: [e["q"][n][s][f] for e in sub]      # noqa: E731
            out["by_phenomenon_quantity"][f"{p_}/{n}"] = {
                "paired_u": pair(sub, lambda e, n=n: (e["q"][n]["rec"]["u"], e["q"][n]["sel"]["u"])),
                "u_recon": stats(side("rec", "u")), "u_sel": stats(side("sel", "u")),
                "recon": {"sim_minus_target_over_hw": stats(side("rec", "sim_t")), "measured_minus_sim_over_hw": stats(side("rec", "m_s"))},
                "sel": {"sim_minus_target_over_hw": stats(side("sel", "sim_t")), "measured_minus_sim_over_hw": stats(side("sel", "m_s"))}}
    for n in sorted({n for e in rows for n in e["q"]}):
        sub = [e for e in rows if n in e["q"]]
        side = lambda s, f: [e["q"][n][s][f] for e in sub]          # noqa: E731
        out["by_quantity_pooled"][n] = {"paired_u": pair(sub, lambda e, n=n: (e["q"][n]["rec"]["u"], e["q"][n]["sel"]["u"])),
                                        "recon": {"sim_minus_target_over_hw": stats(side("rec", "sim_t")), "measured_minus_sim_over_hw": stats(side("rec", "m_s"))},
                                        "sel": {"sim_minus_target_over_hw": stats(side("sel", "sim_t")), "measured_minus_sim_over_hw": stats(side("sel", "m_s"))}}
    return out


# ------------------------------------------------------------------------------------------------ item 2
def item2(D, L_recon):
    r3m = {r["video_id"]: r for r in SR.jl(f"{CK}/EXP-024/r3/r3_meas_m014.jsonl")}
    idx = np.random.default_rng(0).integers(0, 300, size=(10000, 300))
    res = {"stop_rule_targets": "VISIBLE targets of the task (visible/<split>/<task>.json 'targets'); the hidden reference is used only to judge the pass of the delivered clip",
           "variants": {}}
    for name, f in (("a_stop_original_tolerance", 1.0), ("b_stop_u_le_0.5", 0.5)):
        po, ps, calls = np.zeros(300), np.zeros(300), np.zeros(300)
        n_stop = 0
        for i, t in enumerate(SR.ALL300):
            d = D[t]
            tgt = {x["name"]: x["value"] for x in d["vis"]["targets"]}
            pool = []
            for c in d["pool"]:
                q = (r3m.get(c["video_id"]) or {}).get("quantities") or {}
                ok = c["gate"]
                for n in PRIMARY[d["phen"]]:
                    qq = q.get(n) or {}
                    ok = ok and qq.get("status") == "ok" and SR.within_f(n, qq.get("value"), tgt[n], f)
                pool.append(dict(c, tgt_ok=bool(ok)))
            c, n = R.loop_deliver(pool, 8)
            po[i] = float(bool(c and c["pass"])); ps[i] = float(bool(c and c["pass_strict"])); calls[i] = n
            n_stop += int(any(x["tgt_ok"] for x in pool))
        v = {"mean_calls": round(float(calls.mean()), 3), "tasks_with_a_render_meeting_stop_rule": n_stop,
             "pass_original": SC.boot(po, idx), "pass_strict": SC.boot(ps, idx),
             "diff_vs_recon_locked_b8_original": SC.boot(po - L_recon["orig"][8], idx), "diff_vs_recon_locked_b8_strict": SC.boot(ps - L_recon["strict"][8], idx)}
        res["variants"][name] = v
    res["recon_locked_b8"] = {"pass_original": SC.boot(L_recon["orig"][8], idx), "pass_strict": SC.boot(L_recon["strict"][8], idx)}
    return res


# ------------------------------------------------------------------------------------------------ item 3
def item3():
    D = f"{CK}/EXP-047e/dev"
    tasks = sorted(json.load(open(f"{CK}/EXP-047/screen/admitted.json")))
    hid = {t: json.load(open(f"{PV}/data/physspec/exp047/hidden/t47/{t}.json")) for t in tasks}
    reads = {r["video_id"]: r for f in sorted(glob.glob(f"{D}/mind_dev_*.jsonl")) for r in SR.jl(f)}
    rec = json.load(open(f"{PV}/exp/results/EXP-047e/dev_readout_047e.json"))["per_m"]
    out = {}
    for m, run in ((1.0, "dev_m10"), (0.7, "dev_m07"), (0.5, "dev_m05")):
        B = {}
        for fpath in glob.glob(f"{CK}/EXP-047e/{run}/episodes/*/bill.json"):
            d = os.path.dirname(fpath)
            if os.path.exists(f"{d}/abandoned.json"):
                continue
            b = json.load(open(fpath)); B[(b["task_id"], b["arm"])] = b
        for arm, key in (("arm1", "w1"), ("arm5p", "multi2")):
            cls = {"no_clip": 0, "missing_clip": 0, "measure_fail": 0, "gate_fail": 0, "measured": 0}
            po = ps = 0
            ends = {}
            for t in tasks:
                b = B.get((t, key))
                if b is None or not (b.get("final") or {}).get("video_id"):
                    cls["no_clip"] += 1; continue
                r = reads.get(b["final"]["video_id"])
                if r is None:
                    cls["missing_clip"] += 1; continue
                q = r.get("quantities") or {}
                prim = PRIMARY[hid[t]["phenomenon"]]; kq = hid[t]["key_quantities"]
                if r.get("error") or not all((q.get(n) or {}).get("status") == "ok" for n in prim):
                    cls["measure_fail"] += 1; continue
                if not (b.get("gate") or {}).get("pass"):
                    cls["gate_fail"] += 1; continue
                cls["measured"] += 1
                po += int(all(SR.within_f(n, q[n]["value"], kq[n], 1.0) for n in prim))
                ps += int(all(SR.within_f(n, q[n]["value"], kq[n], 0.5) for n in prim))
            eps = [B[(t, key)] for t in tasks if (t, key) in B]
            for b in eps:
                ends[str(b.get("end_reason"))] = ends.get(str(b.get("end_reason")), 0) + 1
            calls = float(np.mean([b["calls_used"] for b in eps])) if eps else None
            rr = rec[str(m)][arm]
            out[f"m{m}_{arm}"] = {"episodes": len(eps), "pass_original_recomputed": po, "pass_original_recorded": rr["pass"], "match_pass": po == rr["pass"],
                                  "mean_calls_recomputed": round(calls, 4), "mean_calls_recorded": rr["mean_calls"], "match_calls": abs(calls - rr["mean_calls"]) < 1e-4,
                                  "pass_strict": ps, "strict_pass_share_of_40": round(ps / 40, 4), "end_reasons": ends,
                                  "share_agent_finish": round(ends.get("agent_finish", 0) / len(eps), 4),
                                  "episodes_lacking_per_quantity": cls["no_clip"] + cls["missing_clip"] + cls["measure_fail"], "classes": cls,
                                  "ruler": "independent ruler readings (mind_dev_*.jsonl; C3 m-ind-v1.2, P5 m-ind-v1.1) + loop gate g0.1, as readout47e_dev.py"}
    return out


# ------------------------------------------------------------------------------------------------ item 4
def item4(D, sc, ss):
    off = json.load(open(f"{PV}/exp/results/EXP-024/r3/r3b_reselect_m014_offline.json"))["per_task"]
    r3m = {r["video_id"]: r for r in SR.jl(f"{CK}/EXP-024/r3/r3_meas_m014.jsonl")}
    r3g = {r["video_id"]: r for r in SR.jl(f"{CK}/EXP-024/r3/r3_gate.jsonl")}
    recon_dir = f"{CK}/EXP-032/e32-test-restricted-b8/episodes"

    def decide(phen, kq, vals, f):       # vals {q: value or None}
        return all(v is not None and abs(v - kq[q]) <= hw(q, kq[q]) * f + EPS for q, v in vals.items())

    def analyse(items):
        o = {"n_deliveries": len(items), "u_in_0.49_0.51": 0, "flips_strict_4sig_vs_full": 0, "flips_orig_4sig_vs_full": 0,
             "strict_decision_undetermined_halfunit": 0, "strict_pass_best_case_halfunit": 0, "strict_pass_worst_case_halfunit": 0,
             "orig_decision_undetermined_halfunit": 0, "n_with_full_precision": 0, "flip_examples": []}
        for it in items:
            phen, kq, full, gate_ok, t = it["phen"], it["kq"], it["full"], it["gate"], it["task"]
            rnd = {q: (None if v is None else r4(v)) for q, v in full.items()}
            if None in rnd.values():
                continue
            u = max(abs(rnd[q] - kq[q]) / hw(q, kq[q]) for q in rnd)
            o["u_in_0.49_0.51"] += int(0.49 <= u <= 0.51)
            if full and None not in full.values():
                o["n_with_full_precision"] += 1
                for f, key in ((0.5, "flips_strict_4sig_vs_full"), (1.0, "flips_orig_4sig_vs_full")):
                    a_, b_ = decide(phen, kq, full, f) and gate_ok, decide(phen, kq, rnd, f) and gate_ok
                    if a_ != b_:
                        o[key] += 1
                        if len(o["flip_examples"]) < 6:
                            o["flip_examples"].append({"task": t, "tol_factor": f})
            for f, (kund, kbest, kworst) in ((0.5, ("strict_decision_undetermined_halfunit", "strict_pass_best_case_halfunit", "strict_pass_worst_case_halfunit")),
                                             (1.0, ("orig_decision_undetermined_halfunit", None, None))):
                best = worst = gate_ok
                for q, v in rnd.items():
                    h_ = 0.5 * 10 ** (math.floor(math.log10(abs(v))) - 3) if v != 0 else 0.0
                    lo = 0.0 if abs(v - kq[q]) <= h_ else abs(v - kq[q]) - h_
                    hi = abs(v - kq[q]) + h_
                    best = best and lo <= hw(q, kq[q]) * f + EPS
                    worst = worst and hi <= hw(q, kq[q]) * f + EPS
                o[kund] += int(best != worst)
                if kbest:
                    o[kbest] += int(best); o[kworst] += int(worst)
        return o
    rec_items, sel_items = [], []
    for t in SR.ALL300:
        h = SR.hid(t); phen, kq = h["phenomenon"], h["key_quantities"]
        r = sc[t]
        po, _, dl = SR.bill_pass(r, 1.0)
        if dl and r.get("per_quantity") and all(v["status"] == "ok" for v in r["per_quantity"].values()):
            st = json.load(open(f"{recon_dir}/{r['episode_id']}/state.json"))
            m = st["videos"][st["final_video_id"]].get("measure") or {}
            full = {n: ((m.get("quantities") or {}).get(n) or {}).get("value") for n in PRIMARY[phen]}
            rec_items.append({"task": t, "phen": phen, "kq": kq, "full": full, "gate": bool(r["gate_pass"])})
        p = off[t]
        if p["n_clips"] > 0:
            v = p["measure_pick"]
            q = (r3m.get(v) or {}).get("quantities") or {}
            if all((q.get(n) or {}).get("status") == "ok" for n in PRIMARY[phen]):
                sel_items.append({"task": t, "phen": phen, "kq": kq, "full": {n: q[n]["value"] for n in PRIMARY[phen]}, "gate": bool((r3g.get(v) or {}).get("pass"))})
    return {"method_full_vs_4sig": "strict decision (gate and all primaries within 0.5 x original half-width) from the full-precision measured value vs from the same value rounded to 4 significant digits",
            "method_halfunit": "for each rounded measured value m, the true value lies in [m - h, m + h], h = 0.5 x 10^(floor(log10|m|) - 3); best case = all quantities at their nearest point, worst case = at their farthest point; undetermined = best-case decision != worst-case decision",
            "scope": "deliveries with every primary measured (status ok); unmeasured / not delivered are fail under every precision",
            "recon_locked": {**analyse(rec_items), "full_precision_source": "state.json videos[final].measure (episode)"},
            "sim_only_meas_sel": {**analyse(sel_items), "full_precision_source": "r3_meas_m014.jsonl"}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=f"{PV}/exp/results/EXP-062/checks2.json")
    a = ap.parse_args()
    ts, D, sc_, ss_ = SC.load()
    sc = {r["task_id"]: r for r in SR.jl(f"{CK}/EXP-032/e32-test-restricted-b8/scores.jsonl")}
    ss = {r["task_id"]: r for r in SR.jl(f"{CK}/EXP-002/test-sim_only/scores.jsonl")}
    L = {tol: {8: np.array([float(bool((R.loop_deliver(D[t]["loop"], 8)[0] or {}).get("pass" if tol == "orig" else "pass_strict"))) for t in ts])} for tol in ("orig", "strict")}
    res = {"item1_recon_vs_meas_pick_both_pass": item1(D, sc, ss), "item2_sim_only_pool_stop_replay": item2(D, L), "item3_exp047e_dev": item3(),
           "item4_rounding": item4(D, sc, ss)}
    json.dump(res, open(a.out + ".tmp", "w"), indent=1, ensure_ascii=False, sort_keys=True, default=float)
    os.replace(a.out + ".tmp", a.out)
    i1 = res["item1_recon_vs_meas_pick_both_pass"]
    print("item1", i1["n_recon_pass_orig"], i1["n_sel_pass_orig"], i1["n_both_pass_orig"], i1["n_used"], i1["missing"], i1["overall_umax"])
    print("item2", json.dumps(res["item2_sim_only_pool_stop_replay"], indent=0)[:2500])
    for k, v in res["item3_exp047e_dev"].items():
        print("item3", k, v["pass_original_recomputed"], v["pass_original_recorded"], v["mean_calls_recomputed"], v["mean_calls_recorded"], v["pass_strict"], v["share_agent_finish"], v["episodes_lacking_per_quantity"])
    print("item4", json.dumps({k: v for k, v in res["item4_rounding"].items() if k in ("recon_locked", "sim_only_meas_sel")}, indent=0)[:2000])


if __name__ == "__main__":
    main()
