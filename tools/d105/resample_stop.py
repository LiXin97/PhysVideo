"""D-105 item 2 (report only; no generator calls): resampling baseline with measurement as the stop condition.
Per test task the 16 controlled clips (4 independently planned programs x 4 seeds) are "rendered" one at a time in a
given order until the stop rule fires or b clips are rendered (b = 4 / 8 / 16). Stop rule = the measure_seq auto-stop
(Episode.target_value()[0]): gate passes AND every primary quantity measured by m0.1.4 with status ok and within
tolerance of the VISIBLE target (common.py stop_vis). Calls = 1-based position of the stopping clip, else b.
Delivered clip when the rule fires = the stopping clip. When it never fires within b, D-105 does not say what is
delivered; three labeled variants are computed (none is chosen here):
  best  = the measure_seq deliverable rule on budget exhaustion (harness best_measured: lowest worst scaled error vs
          the visible targets, gate fail / unmeasurable last, ties -> higher confidence, then render order)
  last  = the last rendered clip
  none  = nothing delivered (fail)
Pass = A1 judging (m0.1.4 within tolerance of the hidden reference AND gate; common.py pass).
Orders: one numpy default_rng(20261010) stream over the 300 sorted test tasks, 200 rng.permutation(16) per task; b4 / b8
/ b16 are prefixes of the same 200 orders. "s1" variant: each of the same 200 orders stably sorted by S1 (EXP-007b sim
check error, inf = empty / missing sim) -> S1 ties (the 4 seeds of a program) broken by the random order = Monte-Carlo
expectation over tie orders. Per-task value = mean over the 200 orders.
Compared with the EXP-002 test measure_seq arms (b4 = test-measure_seq-b4, b8 = test-measure_seq, b16 =
test-measure_seq-b16; scores.jsonl pass and calls_used). Paired differences resample - measure_seq for pass rate and
calls, task bootstrap 10,000, seed 0 (A1.boot_idx). On all 300 test tasks and on the 240 single-phenomenon tasks (D-105
item 2 does not name the task set; both reported, labeled).
usage: python3 tools/d105/resample_stop.py --out exp/results/D-105"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as K  # noqa: E402

ARMS = {4: "measure_seq-b4", 8: "measure_seq", 16: "measure_seq-b16"}
ORDERS = ("random", "s1")
DELIV = ("best", "last", "none")


def walk(C, order, b):
    """(calls, stopped, pass of the delivered clip per variant) for rendering C[order[0]], C[order[1]], ..."""
    bb = min(b, len(order))
    for j in range(bb):
        c = C[order[j]]
        if c["stop_vis"]:
            p = float(c["pass"])
            return j + 1, True, {"best": p, "last": p, "none": p}
    rendered = [C[i] for i in order[:bb]]
    best = min(range(bb), key=lambda j: (rendered[j]["sel_measure"], -rendered[j]["conf"], j))
    return bb, False, {"best": float(rendered[best]["pass"]), "last": float(rendered[-1]["pass"]), "none": 0.0}


def arm_rows(arm):
    rows = {}
    n = 0
    for l in open(f"{K.C2}/test-{arm}/scores.jsonl"):
        if l.strip():
            r = json.loads(l)
            n += 1
            rows[r["task_id"]] = r
    return rows, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    tasks, keep, pools, checks = K.build_pool()
    checks["clips_vs_a1_ctl_clips"] = K.check_a1_clips(pools)
    allc = [c for C in pools.values() for c in C]
    checks["clip_stop_vis_vs_pass"] = {"stop_and_pass": sum(c["stop_vis"] and c["pass"] for c in allc),
                                       "stop_not_pass": sum(c["stop_vis"] and not c["pass"] for c in allc),
                                       "pass_not_stop": sum(c["pass"] and not c["stop_vis"] for c in allc),
                                       "neither": sum(not c["stop_vis"] and not c["pass"] for c in allc)}
    rng = np.random.default_rng(K.DRAW_SEED)
    rows = []
    for t in tasks:
        C = pools[t]
        perms = [rng.permutation(len(C)) for _ in range(K.DRAWS)]
        row = {"task_id": t, "phenomenon": C[0]["phenomenon"], "n_cands": len(C), "n_stop": sum(c["stop_vis"] for c in C)}
        for on in ORDERS:
            for b in K.BS:
                acc = {d: 0.0 for d in DELIV}
                calls = stops = 0.0
                for o in perms:
                    o = list(o) if on == "random" else sorted(o, key=lambda i: C[i]["s1"])
                    n, s, p = walk(C, o, b)
                    calls += n
                    stops += s
                    for d in DELIV:
                        acc[d] += p[d]
                row[f"{on}_b{b}"] = {"pass": {d: v / K.DRAWS for d, v in acc.items()}, "calls": calls / K.DRAWS,
                                     "stop_rate": stops / K.DRAWS}
        rows.append(row)
    arms = {}
    for b, arm in ARMS.items():
        R, n = arm_rows(arm)
        arms[b] = R
        checks[f"arm_{arm}"] = {"rows": n, "unique_tasks": len(R), "missing_tasks": sorted(set(tasks) - set(R)),
                                "not_delivered": sorted(t for t, r in R.items() if not r.get("delivered"))}
    AX = json.load(open(f"{K.PV}/exp/results/EXP-002/test/arm_extras.json"))["pass"]
    S6 = json.load(open(f"{K.PV}/exp/results/EXP-006c/summary.json"))["rule3_per_arm"]
    ks = set(keep)
    for b, arm in ARMS.items():
        p300 = round(float(np.mean([float(arms[b][t]["pass"]) for t in tasks])), 4)
        p240 = round(float(np.mean([float(arms[b][t]["pass"]) for t in keep])), 4)
        checks[f"arm_{arm}"].update({"pass_300": p300, "equals_arm_extras": p300 == AX[arm],
                                     "pass_240": p240, "equals_exp006c": p240 == S6[arm]["pass_m014"]})
    res = {"item": "D-105 item 2", "draws": K.DRAWS, "order_seed": K.DRAW_SEED, "n_boot": K.A1.NBOOT, "boot_seed": 0,
           "stop_rule": "gate pass AND all primary m0.1.4 status ok within tolerance of the visible target",
           "pass_rule": "A1: m0.1.4 within tolerance of the hidden reference AND gate",
           "delivery_when_no_stop": {"best": "harness best_measured (measure_seq rule)", "last": "last rendered clip",
                                     "none": "nothing delivered = fail"},
           "sign": "resample - measure_seq", "task_sets": {}, "checks": checks}
    for name, ts in (("all300", tasks), ("single240", keep)):
        R = [r for r in rows if r["task_id"] in set(ts)]
        idx = K.A1.boot_idx(len(R))
        out = {"n_tasks": len(R)}
        for b in K.BS:
            ap_ = [float(arms[b][r["task_id"]]["pass"]) for r in R]
            ac = [float(arms[b][r["task_id"]]["calls_used"]) for r in R]
            V = {"measure_seq": {"arm": ARMS[b], "pass": K.mean_ci(ap_, idx), "mean_calls": K.mean_ci(ac, idx)}}
            for on in ORDERS:
                k = f"{on}_b{b}"
                rc = [r[k]["calls"] for r in R]
                W = {"mean_calls": K.mean_ci(rc, idx),
                     "stop_rate": round(float(np.mean([r[k]["stop_rate"] for r in R])), 4),
                     "calls_diff": K.mean_ci(np.asarray(rc) - np.asarray(ac), idx), "pass": {}, "pass_diff": {}}
                for d in DELIV:
                    rp = [r[k]["pass"][d] for r in R]
                    W["pass"][d] = K.mean_ci(rp, idx)
                    W["pass_diff"][d] = K.mean_ci(np.asarray(rp) - np.asarray(ap_), idx)
                V[on] = W
            out[f"b{b}"] = V
        res["task_sets"][name] = out
    K.wjson(os.path.join(a.out, "resample_stop.json"), res)
    K.wlines(os.path.join(a.out, "resample_stop_tasks.jsonl"), rows)
    print(json.dumps(checks, indent=1))
    for name, out in res["task_sets"].items():
        for b in K.BS:
            V = out[f"b{b}"]
            print(name, f"b{b}", "measure_seq", V["measure_seq"]["pass"]["mean"], V["measure_seq"]["mean_calls"]["mean"])
            for on in ORDERS:
                W = V[on]
                print("   ", on, {d: (W["pass"][d]["mean"], W["pass_diff"][d]["mean"], W["pass_diff"][d]["ci95"]) for d in DELIV},
                      "calls", W["mean_calls"]["mean"], W["calls_diff"]["mean"], W["calls_diff"]["ci95"], "stop", W["stop_rate"])


if __name__ == "__main__":
    main()
