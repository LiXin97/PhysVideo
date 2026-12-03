#!/usr/bin/env python3
"""EXP-062 follow-up: margin analysis of delivered / selected clips. Stored per-quantity values only; no remeasure.

u of a clip = max over the task's required (primary) quantities of |measured - target| / (ORIGINAL tolerance half-width), i.e.
scaled_err / 0.10 (relative quantities: |m-ref|/|ref|/0.10; bounce_height_ratio: |m-ref|/0.06). u <= 1: passes at the original tolerance;
u <= 0.5: passes strict. Not measured (status != ok) => u = inf, never a pass.

1. Passing deliveries (original tolerance, same pass definition as strict_rows.py) of recon_locked, sim_only_meas_sel, sim_only, ctl_oracle_b8,
   astra: n_passing, median u, p75 u, share u > 0.5, overall and per phenomenon. Deterministic rows: one delivery per task, weight 1.
   ctl_oracle_b8: the oracle pick (measurement selector) of the 16-clip pool; the A1 Monte-Carlo replay of strict_rows.py (default_rng(20261010),
   200 draws of 8 per task) is used and each (task, draw) pick that passes is one observation of weight 1/200: n_passing = expected number of
   passing tasks, quantiles are weighted (smallest u whose cumulative weight >= q * total weight), share is weight-based.
2. recon_locked per episode: delivered clip == first clip of the episode (render order = -vNN suffix of state.json videos; also first MEASURED clip),
   mean calls_used overall and split by first-clip-delivered or not.
3. recon_locked: among the other clips rendered and measured in the episode (state.json videos[*].measure present), is there one with smaller u
   than the delivered clip; share, mean gap. u of every clip from the state measure rounded to 4 significant digits (bill precision), checked
   against the scores.jsonl per_quantity of the delivered clip.

usage: python3 -I tools/exp062/margin.py [--out exp/results/EXP-062/margin.json]
"""
import argparse
import importlib.util
import json
import math
import os
import sys

sys.dont_write_bytecode = True
import numpy as np  # noqa: E402

PV = os.environ.get("SRM_REPO_ROOT", "<REPO_ROOT>")
_sp = importlib.util.spec_from_file_location("sr", f"{PV}/tools/exp062/strict_rows.py")
SR = importlib.util.module_from_spec(_sp)
_sp.loader.exec_module(SR)
from srm.consts import PRIMARY  # noqa: E402
from srm.tolerance import scaled_err  # noqa: E402

CK, COLS, A1 = SR.CK, SR.COLS, SR.A1
INF = float("inf")


def u_of(phen, kq, qdict, rnd=False):
    """qdict: {name: {value, status}} (measure quantities) -> u (inf if any primary not ok)."""
    u = 0.0
    for q in PRIMARY[phen]:
        d = (qdict or {}).get(q) or {}
        v = d.get("value") if d.get("status") == "ok" else None
        if v is not None and rnd and isinstance(v, (int, float)):
            v = float(f"{v:.4g}")
        u = max(u, scaled_err(q, v, kq[q]) / 0.10)
    return u


def wq(vals, wts, q):
    o = sorted(zip(vals, wts))
    tot = sum(w for _, w in o)
    c = 0.0
    for v, w in o:
        c += w
        if c >= q * tot - 1e-12:
            return v
    return o[-1][0]


def summarize(obs):
    """obs: list of (u, weight, phenomenon) of passing deliveries."""
    def one(sub):
        if not sub:
            return {"n_passing": 0}
        u, w = [x[0] for x in sub], [x[1] for x in sub]
        tot = sum(w)
        return {"n_passing": round(tot, 4), "median_u": round(wq(u, w, 0.5), 4), "p75_u": round(wq(u, w, 0.75), 4),
                "share_u_gt_0.5": round(sum(wi for ui, wi in zip(u, w) if ui > 0.5) / tot, 4)}
    out = {"overall": one(obs)}
    out["per_phenomenon"] = {p: one([x for x in obs if x[2] == p]) for p in COLS}
    return out


def scores_obs(scores):
    obs = []
    for r in scores:
        t = r["task_id"]
        po, _, _ = SR.bill_pass(r, 1.0)
        if not po:
            continue
        h = SR.hid(t)
        pq = r["per_quantity"]
        u = u_of(h["phenomenon"], h["key_quantities"], {k: {"value": v["measured"], "status": v["status"]} for k, v in pq.items()})
        assert u <= 1 + 1e-9, (t, u)
        obs.append((u, 1.0, h["phenomenon"]))
    return obs


def ctl_obs():
    meas, gate, wmr, vlm, id_fmt, _ = SR.load_pool("ctl")
    ns = SR.NS(); ns.data, ns.k, ns.id_fmt, ns.missing = SR.DATA, 16, id_fmt, "drop"
    rng = np.random.default_rng(20261010)
    obs, pass_w = [], 0.0
    for t in SR.ALL300:
        C = SR.cands_with(1.0, ns, t, meas, gate, wmr, vlm)
        h = SR.hid(t)
        U = {c["video_id"]: u_of(h["phenomenon"], h["key_quantities"], (meas.get(c["video_id"]) or {}).get("quantities")) for c in C}
        for b in (4, 8, 16):
            if b >= len(C):
                continue
            for _ in range(200):
                idx = sorted(rng.choice(len(C), size=b, replace=False))
                if b != 8:
                    continue
                m = min((C[i] for i in idx), key=lambda c: (c["sel_measure"], -c["conf"], c["k"]))
                if m["pass"]:
                    u = U[m["video_id"]]
                    assert u <= 1 + 1e-9
                    obs.append((u, 1 / 200, h["phenomenon"]))
                    pass_w += 1 / 200
    return obs


def r3_obs():
    off = json.load(open(f"{PV}/exp/results/EXP-024/r3/r3b_reselect_m014_offline.json"))
    r3m = {r["video_id"]: r for r in SR.jl(f"{CK}/EXP-024/r3/r3_meas_m014.jsonl")}
    r3g = {r["video_id"]: r for r in SR.jl(f"{CK}/EXP-024/r3/r3_gate.jsonl")}
    obs = []
    for t in SR.ALL300:
        p = off["per_task"][t]
        if p["n_clips"] == 0:
            continue
        v = p["measure_pick"]
        h = SR.hid(t)
        q = (r3m.get(v) or {}).get("quantities") or {}
        qr = {n: {"value": (float(f"{d['value']:.4g}") if isinstance(d.get("value"), (int, float)) else d.get("value")), "status": d.get("status")} for n, d in q.items()}
        ok = all((qr.get(n) or {}).get("status") == "ok" and SR.within_f(n, qr[n]["value"], h["key_quantities"][n], 1.0) for n in PRIMARY[h["phenomenon"]])
        if ok and bool((r3g.get(v) or {}).get("pass")):
            u = u_of(h["phenomenon"], h["key_quantities"], qr)
            assert u <= 1 + 1e-9
            obs.append((u, 1.0, h["phenomenon"]))
    return obs


def recon_episodes(scores):
    base = f"{CK}/EXP-032/e32-test-restricted-b8/episodes"
    eps = []
    mism = 0
    for r in scores:
        t, ep = r["task_id"], r["episode_id"]
        st = json.load(open(f"{base}/{ep}/state.json"))
        h = SR.hid(t)
        vids = sorted(st["videos"], key=lambda v: int(v.rsplit("-v", 1)[1]))
        fin = st.get("final_video_id")
        U, G = {}, {}
        for v in vids:
            m = st["videos"][v].get("measure")
            if m:
                U[v] = u_of(h["phenomenon"], h["key_quantities"], m.get("quantities"), rnd=True)
                G[v] = bool((st["videos"][v].get("gate") or {}).get("pass"))
        pq = r.get("per_quantity")
        u_sc = u_of(h["phenomenon"], h["key_quantities"], {k: {"value": v["measured"], "status": v["status"]} for k, v in pq.items()}) if pq and r.get("delivered") else None
        if fin in U and u_sc is not None and not (u_sc == U[fin] or abs(u_sc - U[fin]) < 1e-9):
            mism += 1
        po, _, dl = SR.bill_pass(r, 1.0)
        eps.append({"task_id": t, "phen": h["phenomenon"], "calls": r["calls_used"], "delivered": dl, "pass": po, "fin": fin, "vids": vids, "U": U, "G": G,
                    "first_rendered": vids[0] if vids else None, "first_measured": next((v for v in vids if v in U), None), "u_scores": u_sc})
    return eps, mism


def part23(eps, mism):
    d = [e for e in eps if e["delivered"] and e["fin"]]
    def mean(x):
        return round(float(np.mean(x)), 4) if x else None
    out = {"n_episodes": len(eps), "n_delivered": len(d), "state_vs_scores_u_mismatch_delivered": mism}
    for lab, sub in (("all_delivered", d), ("delivered_passing_original", [e for e in d if e["pass"]])):
        fr = [e["fin"] == e["first_rendered"] for e in sub]
        fm = [e["fin"] == e["first_measured"] for e in sub]
        c1 = [e["calls"] for e, f in zip(sub, fr) if f]
        c0 = [e["calls"] for e, f in zip(sub, fr) if not f]
        out["part2_" + lab] = {"n": len(sub), "share_delivered_is_first_rendered": mean(fr), "share_delivered_is_first_measured": mean(fm),
                               "mean_calls_all": mean([e["calls"] for e in sub]), "n_first_delivered": len(c1), "mean_calls_first_delivered": mean(c1),
                               "n_not_first_delivered": len(c0), "mean_calls_not_first_delivered": mean(c0),
                               "episodes_with_exactly_one_clip_measured": sum(len(e["U"]) == 1 for e in sub)}
    def p3(sub, gate_only=False):
        rows = []
        for e in sub:
            if e["fin"] not in e["U"]:
                continue
            oth = [e["U"][v] for v in e["U"] if v != e["fin"] and (not gate_only or e["G"].get(v))]
            if not oth:
                continue
            ud = e["U"][e["fin"]]
            rows.append((ud, min(oth)))
        better = [(ud, mo) for ud, mo in rows if mo < ud]
        gaps = [ud - mo for ud, mo in better]
        both_fin = [(ud, mo) for ud, mo in rows if math.isfinite(ud) and math.isfinite(mo)]
        return {"n_episodes_with_other_measured_clip": len(rows), "n_with_smaller_u_other": len(better),
                "share_with_smaller_u_other": mean([1.0] * len(better) + [0.0] * (len(rows) - len(better))),
                "mean_gap_u_delivered_minus_best_other_among_those": mean(gaps),
                "median_gap_among_those": round(float(np.median(gaps)), 4) if gaps else None,
                "mean_signed_gap_all_with_both_finite": mean([ud - mo for ud, mo in both_fin]), "n_both_finite": len(both_fin)}
    out["part3_delivered_passing_original"] = p3([e for e in d if e["pass"]])
    out["part3_all_delivered_episodes"] = p3(d)
    out["part3_delivered_passing_original_other_clips_gate_pass_only"] = p3([e for e in d if e["pass"]], True)
    out["part3_all_delivered_other_clips_gate_pass_only"] = p3(d, True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=f"{PV}/exp/results/EXP-062/margin.json")
    a = ap.parse_args()
    sc = {
        "recon_locked": SR.jl(f"{CK}/EXP-032/e32-test-restricted-b8/scores.jsonl"),
        "sim_only": SR.jl(f"{CK}/EXP-002/test-sim_only/scores.jsonl"),
    }
    ep_of, S = {}, {}
    for run in ("e7g-astra-test", "e7g-astra-test2"):
        for r in SR.jl(f"{CK}/EXP-007g/{run}/demo_summary.jsonl"):
            if r["status"] == "ok":
                ep_of[r["task_id"]] = r["episode_id"]
        for r in SR.jl(f"{CK}/EXP-007g/{run}/scores.jsonl"):
            S[r["episode_id"]] = r
    sc["astra"] = [S[ep_of[t]] for t in SR.ALL300]
    part1 = {n: summarize(scores_obs(v)) for n, v in sc.items()}
    part1["sim_only_meas_sel"] = summarize(r3_obs())
    part1["ctl_oracle_b8"] = summarize(ctl_obs())
    part1["ctl_oracle_b8"]["aggregation"] = ("expected value over the A1 replay (default_rng(20261010), 200 draws of 8 per task): each passing (task, draw) "
                                              "oracle pick is an observation of weight 1/200; n_passing = expected passing tasks; weighted quantiles")
    eps, mism = recon_episodes(sc["recon_locked"])
    res = {"definition": "u = max over primaries of |m - ref| / original tolerance half-width; inf if unmeasured; pass originally iff u <= 1 (plus gate, delivered)",
           "part1_passing_deliveries": part1, "part2_part3_recon_locked": part23(eps, mism),
           "weighted_quantile": "smallest u whose cumulative weight >= q * total weight"}
    json.dump(res, open(a.out + ".tmp", "w"), indent=1, ensure_ascii=False, sort_keys=True, default=float)
    os.replace(a.out + ".tmp", a.out)
    for n, v in part1.items():
        o = v["overall"]
        print(n, o)
    print(json.dumps(res["part2_part3_recon_locked"], indent=0)[:3500])


if __name__ == "__main__":
    main()
