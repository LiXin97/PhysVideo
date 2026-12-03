#!/usr/bin/env python3
"""EXP-062 follow-up: the EXP-024 R3 item 2 efficiency curves (D-215 add. 2 / add. 4, tools/r3/r3d_budget_curves.py)
re-run with the SAME truncation procedure, once with the original tolerance and once with the strict tolerance (half-widths halved).

The R3 script is imported unchanged (never edited): its load() data, loop_deliver() truncation and the selection rule are reused; only the
hidden-reference pass of the delivered / picked clip is re-judged with strict tolerance. What the truncation does (as the R3 script):
  loop (recon_locked)  first b renders of the A-locked episode, in -vNN order; the first of them whose in-loop m0.1.4 meets every VISIBLE
                       target (and gate) stops the loop and is delivered, calls = its position; if none does, the arm's end-of-budget rule picks
                       among the first b (lowest worst scaled error to the visible targets, gate fail / unmeasurable last, ties -> higher confidence,
                       then earlier), calls = min(b, number of renders of the episode). The visible-target stop test is the agent's own rule and
                       keeps the ORIGINAL tolerance in both curves (tolerance-free policy; only the final pass judgment is strict).
  selection            sim-only pool (8 renders per task, seed order), first b clips, measurement pick (sel_measure, -conf, k); x = b (R3 convention;
                       the actual number of renders is min(b, pool size), reported too).
  pass                 hidden reference, m0.1.4 + g0.1, values rounded to 4 significant digits (bill precision); a task with no render fails.
  mean calls           loop: mean over the 300 episodes of the truncation's calls (above); selection: b.
  bootstrap            task-paired, default_rng(0).integers(0, 300, (10000, 300)), 2.5 / 97.5 percentiles, 4 decimals.
sim_only (the agent's own VLM-on-sim-render delivery) has no truncation in R3: the agent picks once at the end of its 8 renders and no per-prefix
pick is stored, so only its b = 8 point (delivered clip, actual mean calls) is reported.

usage: python3 -I tools/exp062/strict_curves.py [--out exp/results/EXP-062/strict_curves.json]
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


def _imp(name, path):
    sp = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


R = _imp("r3d", f"{PV}/tools/r3/r3d_budget_curves.py")      # unchanged R3 curve script (working copy; OVR empty = registered computation)
SR = _imp("sr", f"{PV}/tools/exp062/strict_rows.py")
assert not R.OVR
BS = R.BS
STRICT = 0.5


def strict_pass(meas, gate, hid):
    """clip_info's hidden-reference pass (rounded values, gate) with strict tolerance."""
    q = (meas or {}).get("quantities") or {}
    ok = bool((gate or {}).get("pass"))
    kq = hid["key_quantities"]
    for n in R.PRIMARY[hid["phenomenon"]]:
        qq = q.get(n) or {}
        st = qq.get("status") == "ok"
        val = qq.get("value") if st else None
        vr = R.r4(val) if isinstance(val, (int, float)) else val
        ok = ok and st and SR.within_f(n, vr, kq[n], STRICT)
    return bool(ok)


def load():
    """R.load() with a pass_strict on every clip (same objects / same clip_info call; strict pass computed from the same measure and gate)."""
    sc = {r["task_id"]: r for r in R.jl(f"{R.AL}/scores.jsonl")}
    ss = {r["task_id"]: r for r in R.jl(f"{R.SIM}/scores.jsonl")}
    ts = sorted(sc)
    off_m = {r["video_id"]: r for r in R.jl(f"{R.R3}/r3_meas_m014.jsonl")}
    off_g = {r["video_id"]: r for r in R.jl(f"{R.R3}/r3_gate.jsonl")}
    ts0, D0 = R.load()                     # the R3 loader itself, for an identity check of the clip records
    D = {}
    for t in ts:
        d0 = D0[t]
        hid = d0["hid"]
        st = json.load(open(f"{R.AL}/episodes/{sc[t]['episode_id']}/state.json"))
        loop = []
        for v in sorted(st["videos"], key=R.vnum):
            m, g = R.ovr(v, st["videos"][v].get("measure")), st["videos"][v].get("gate")
            c = R.clip_info(t, m, g, hid, d0["vis"]); c["video_id"] = v
            c["pass_strict"] = strict_pass(m, g, hid)
            loop.append(c)
        sst = json.load(open(f"{R.SIM}/episodes/{ss[t]['episode_id']}/state.json"))
        pool = []
        for k, v in enumerate(sorted(sst["videos"], key=R.vnum)):
            m, g = R.ovr(v, off_m.get(v)), off_g.get(v)
            c = R.clip_info(t, m, g, hid, d0["vis"]); c["video_id"] = v; c["k"] = k
            c["pass_strict"] = strict_pass(m, g, hid)
            pool.append(c)
        assert [{k: x for k, x in c.items() if k != "pass_strict"} for c in loop] == d0["loop"]
        assert [{k: x for k, x in c.items() if k != "pass_strict"} for c in pool] == d0["pool"]
        D[t] = dict(d0, loop=loop, pool=pool)
    return ts, D, sc, ss


def boot(x, idx):
    m = np.asarray(x, float)[idx].mean(1)
    return {"mean": round(float(np.mean(x)), 4), "ci95": [round(float(np.percentile(m, 2.5)), 4), round(float(np.percentile(m, 97.5)), 4)]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=f"{PV}/exp/results/EXP-062/strict_curves.json")
    a = ap.parse_args()
    ts, D, sc, ss = load()
    idx = np.random.default_rng(0).integers(0, 300, size=(10000, 300))
    L = {tol: {b: np.zeros(300) for b in BS} for tol in ("orig", "strict")}
    S = {tol: {b: np.zeros(300) for b in BS} for tol in ("orig", "strict")}
    RND = {tol: {b: np.zeros(300) for b in BS} for tol in ("orig", "strict")}     # extra: random clip of the first b (expected pass)
    CALLS, SELN = {b: np.zeros(300) for b in BS}, {b: np.zeros(300) for b in BS}
    for i, t in enumerate(ts):
        d = D[t]
        for b in BS:
            c, n = R.loop_deliver(d["loop"], b)
            L["orig"][b][i] = float(bool(c and c["pass"])); L["strict"][b][i] = float(bool(c and c["pass_strict"])); CALLS[b][i] = n
            sub = d["pool"][:b]
            pk = min(sub, key=lambda c_: (c_["sel"], -c_["conf"], c_["k"])) if sub else None
            S["orig"][b][i] = float(bool(pk and pk["pass"])); S["strict"][b][i] = float(bool(pk and pk["pass_strict"])); SELN[b][i] = len(sub)
            if sub:
                RND["orig"][b][i] = float(np.mean([c_["pass"] for c_ in sub])); RND["strict"][b][i] = float(np.mean([c_["pass_strict"] for c_ in sub]))

    # ---- validity: the original curves must equal exp/results/EXP-024/r3/r3_budget_curves.json exactly ----
    ref = json.load(open(f"{PV}/exp/results/EXP-024/r3/r3_budget_curves.json"))
    bad = []
    for b in BS:
        rb = ref["m014_300"][str(b)]
        for key, arr in (("loop", L["orig"][b]), ("selection", S["orig"][b]), ("loop_minus_selection", L["orig"][b] - S["orig"][b])):
            if boot(arr, idx) != rb[key]:
                bad.append((b, key, boot(arr, idx), rb[key]))
        if round(float(CALLS[b].mean()), 3) != ref["curve2_calls"][str(b)]["loop_mean_calls_300"]:
            bad.append((b, "calls", round(float(CALLS[b].mean()), 3), ref["curve2_calls"][str(b)]))
    reproduced = not bad

    # sim_only (agent's own delivery), b = 8 only
    so = SR.agent_row(SR.jl(f"{SR.CK}/EXP-002/test-sim_only/scores.jsonl"), None)
    so_calls = float(np.mean([r["calls_used"] for r in SR.jl(f"{SR.CK}/EXP-002/test-sim_only/scores.jsonl")]))
    assert np.array_equal(so["orig"], so["stored"])
    rows = {"recon_locked": {}, "sim_only_meas_sel": {}, "sim_only": {}, "sim_only_pool_random_first_b_extra": {}}
    for b in BS:
        for tol in ("orig", "strict"):
            rows["recon_locked"].setdefault(str(b), {})[tol] = {"pass": boot(L[tol][b], idx), "mean_calls": round(float(CALLS[b].mean()), 3)}
            rows["sim_only_meas_sel"].setdefault(str(b), {})[tol] = {"pass": boot(S[tol][b], idx), "calls_x_axis_R3": b,
                                                                      "mean_actual_renders": round(float(SELN[b].mean()), 3)}
            rows["sim_only_pool_random_first_b_extra"].setdefault(str(b), {})[tol] = {"pass": boot(RND[tol][b], idx), "calls_x_axis_R3": b}
    rows["sim_only"]["8"] = {"orig": {"pass": boot(so["orig"], idx), "mean_calls": round(so_calls, 3)},
                             "strict": {"pass": boot(so["strict"], idx), "mean_calls": round(so_calls, 3)},
                             "note": "agent's own delivered clip; b < 8 not defined (no per-prefix pick stored)"}
    # cross-check vs strict_rows.json (if present): b8 values
    sr = json.load(open(f"{PV}/exp/results/EXP-062/strict_rows.json"))["rows"]
    cross = {"recon_locked_b8_strict_vs_strict_rows": [rows["recon_locked"]["8"]["strict"]["pass"]["mean"], round(sr["recon_locked"]["strict_pass"], 4)],
             "sim_only_meas_sel_b8_strict_vs_strict_rows": [rows["sim_only_meas_sel"]["8"]["strict"]["pass"]["mean"], round(sr["sim_only_meas_sel"]["strict_pass"], 4)],
             "sim_only_b8_strict_vs_strict_rows": [rows["sim_only"]["8"]["strict"]["pass"]["mean"], round(sr["sim_only"]["strict_pass"], 4)]}
    contrasts = {}
    for tol in ("strict", "orig"):
        contrasts[tol] = {"recon_b8_minus_selection_b3": boot(L[tol][8] - S[tol][3], idx), "recon_b8_minus_selection_b8": boot(L[tol][8] - S[tol][8], idx)}
    git = {}
    res = {"item": "R3 item 2 efficiency curves re-run under original and strict tolerance (EXP-062 follow-up)",
           "r3_script": "tools/r3/r3d_budget_curves.py", "tolerance_strict": "primary pass half-widths halved (rel 0.10 -> 0.05, abs 0.06 -> 0.03)",
           "bootstrap": "task-paired, default_rng(0).integers(0, 300, (10000, 300)), 95% percentile", "original_curves_reproduced_exactly": reproduced,
           "reproduction_mismatches": bad, "rows": rows, "contrasts": contrasts, "cross_check_b8": cross}
    json.dump(res, open(a.out + ".tmp", "w"), indent=1, ensure_ascii=False, sort_keys=True, default=float)
    os.replace(a.out + ".tmp", a.out)
    print("reproduced:", reproduced, bad[:2])
    for r in ("recon_locked", "sim_only_meas_sel"):
        print(r)
        for b in BS:
            x = rows[r][str(b)]
            print(" b", b, "orig", x["orig"]["pass"]["mean"], "strict", x["strict"]["pass"]["mean"], x["orig"].get("mean_calls", x["orig"].get("mean_actual_renders")))
    print(json.dumps(contrasts)); print(cross)


if __name__ == "__main__":
    main()
