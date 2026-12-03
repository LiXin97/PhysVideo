"""EXP-039 part B (report only): the 2x2 verifier on the EXP-002 test controlled pool, b8, as an exact expectation over
all 12,870 8-subsets of each task's 16 candidates (each subset uses the official pick rules of tools/exp007b/readout.py
picks(); ties -> expected value over the tied set).
  measure clip + use target   = "measure" (A1 rule)
  no clip measure + target    = "S1" (sim check of the candidate's own program)
  no clip measure + no target = "vlm397" (A1 397B) and "vlm61" (EXP-007 GPT-6.1 low)
  measure clip + no target    = "fitq" (new): m0.1.4's stored fit quality of the phenomenon's motion model, the visible
                                targets unused (D-177 add. 32): checks.fit_r2 (freefall: vertical quadratic R^2; projectile:
                                min(vertical quadratic, horizontal linear) R^2; pendulum: damped-sinusoid R^2; collision:
                                min(pre / post linear R^2); collision_projectile: its composite fit_r2), bounce:
                                -CV([e1^2, e2^2]) (population sd / mean). Gate fail or unmeasurable -> last; higher wins;
                                ties uniform.
Judged by m0.1.4 (A1 pass) and m-ind-v1.1 (240 single-event tasks). Paired differences between the cells and the two
main effects ("use target" = mean of [measure - fitq, S1 - VLM]; "measure clip" = mean of [measure - S1, fitq - VLM]),
for each VLM; task bootstrap 10,000, seed 0 (A1.boot_idx).
usage: python3 tools/exp039/b_2x2.py --out exp/results/EXP-039
"""
import argparse
import itertools
import json
import math
import os
import sys

import numpy as np

PV = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(PV, "tools", "d105"))
import common as K  # noqa: E402

CELLS = ["measure", "S1", "vlm397", "vlm61", "fitq"]
FITQ_R2 = ("freefall", "projectile", "pendulum", "collision", "collision_projectile")


def fitq_score(c, rec):
    if not (c["measurable"] and c["gate"]):
        return -math.inf
    ph = c["phenomenon"]
    if ph == "bounce":
        s = (rec or {}).get("secondary") or {}
        if s.get("e1") is None or s.get("e2") is None:
            return -math.inf
        r = np.array([s["e1"] ** 2, s["e2"] ** 2])
        return -float(r.std() / r.mean())
    assert ph in FITQ_R2, ph
    v = ((rec or {}).get("checks") or {}).get("fit_r2")
    return -math.inf if v is None else float(v)


def task_values(C, with_mind):
    subsets = list(itertools.combinations(range(len(C)), 8))
    acc = {s: [0.0, 0.0] for s in CELLS + ["random"]}
    for idx in subsets:
        S = [C[i] for i in idx]
        P = K.R7.picks(S)
        fq = [c["fitq"] for c in S]
        P["fitq"] = [c for c, v in zip(S, fq) if v == max(fq)]
        for s in acc:
            T = P[s]
            acc[s][0] += float(np.mean([c["pass"] for c in T]))
            if with_mind:
                acc[s][1] += float(np.mean([bool(c["mind"]) for c in T]))
    n = len(subsets)
    return ({s: v[0] / n for s, v in acc.items()}, {s: v[1] / n for s, v in acc.items()} if with_mind else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    tasks, keep, pools, checks = K.build_pool()
    ks = set(keep)
    meas = K.R7.rd([K.INPUTS["meas_ctl"]])
    n_fitq_missing = 0
    for t in tasks:
        for c in pools[t]:
            c["fitq"] = fitq_score(c, meas.get(c["video_id"]))
            n_fitq_missing += c["measurable"] and c["gate"] and not math.isfinite(c["fitq"])
    checks["fitq_missing_on_measurable_gated"] = int(n_fitq_missing)
    rows = []
    for t in tasks:
        vm, vi = task_values(pools[t], t in ks)
        rows.append({"task_id": t, "phenomenon": pools[t][0]["phenomenon"], "single_event": t in ks, "m014": vm, "mind": vi})
    A1 = {json.loads(l)["task_id"]: json.loads(l) for l in open(os.path.join(a.out, "a1_mrand_tasks.jsonl"))}
    checks["enum_measure_vs_a1_exact_max_abs"] = max(abs(r["m014"]["measure"] - A1[r["task_id"]]["m014"]["measure"]) for r in rows)
    R = [r for r in rows if r["single_event"]]

    def block(rr, ruler):
        idx = K.A1.boot_idx(len(rr))
        out = {"pass": {s: K.mean_ci([r[ruler][s] for r in rr], idx) for s in CELLS + ["random"]}, "paired_diff": {}, "main_effects": {}}
        for s1, s2 in itertools.combinations(CELLS, 2):
            out["paired_diff"][f"{s1}-{s2}"] = K.mean_ci([r[ruler][s1] - r[ruler][s2] for r in rr], idx)
        for v in ("vlm397", "vlm61"):
            x = lambda r, s: r[ruler][s]  # noqa: E731
            out["main_effects"][v] = {
                "use_target": K.mean_ci([0.5 * ((x(r, "measure") - x(r, "fitq")) + (x(r, "S1") - x(r, v))) for r in rr], idx),
                "measure_clip": K.mean_ci([0.5 * ((x(r, "measure") - x(r, "S1")) + (x(r, "fitq") - x(r, v))) for r in rr], idx)}
        return out

    res = {"item": "EXP-039 B (2x2)", "b": 8, "expectation": "exact: all 12,870 8-subsets, exp007b picks() per subset",
           "fitq_definition": "D-177 add. 32 (stored m0.1.4 fit quality; see docstring)", "n_boot": K.A1.NBOOT, "boot_seed": 0,
           "all_300_m014": block(rows, "m014"), "single_240_m014": block(R, "m014"), "single_240_mind": block(R, "mind"),
           "checks": checks}
    K.wjson(os.path.join(a.out, "b_2x2.json"), res)
    K.wlines(os.path.join(a.out, "b_2x2_tasks.jsonl"), rows)
    for k in ("all_300_m014", "single_240_m014", "single_240_mind"):
        b = res[k]
        print(k, {s: v["mean"] for s, v in b["pass"].items()})
        print("   main", {v: {e: (m["mean"], m["ci95"]) for e, m in d.items()} for v, d in b["main_effects"].items()})
    print(json.dumps(checks))


if __name__ == "__main__":
    main()
