"""EXP-039 A3 bill calibration (report only, CPU): is the physics bill's confidence a calibrated predictor of independent
confirmation? EXP-032 test, A-locked b8 deliveries on the 240 single-event tasks.
  confidence = min over the target quantities of the delivered clip's bill (CK/EXP-032/e32-test-restricted-b8/episodes/<ep>/
               bill.json "quantities"[*]."confidence", the number the agent saw); a delivery with a null / missing confidence
               is not calibrated and is counted separately (D-179 add. 7).
  confirmation = m-ind-v1.1 also passes (exp/results/EXP-032/mind_006c/per_task_b8.json "A-locked-b8".mind) among the
               deliveries m0.1.4 passed (the bill_precision.py join: denominator = m0.1.4 pass).
  bins        = main: equal width [0, .2) [.2, .4) [.4, .6) [.6, .8) [.8, 1.0]; ECE = sum_b n_b / N |mean confidence_b -
               confirmation rate_b| (n_b = m0.1.4-passed deliveries in the bin). Sensitivity: five equal-count bins on the
               confidence order (ties by task id). Task bootstrap 10,000, seed 0 (A1.boot_idx(240)) for the ECE and for each
               bin rate (bins re-formed on every resample for the equal-count version; a bin with n_b = 0 skipped).
Checks: the 240 per-task m0.1.4 pass equals scores.jsonl pass; 204 m0.1.4 passes, 141 both, 146 m-ind passes
(exp/results/EXP-032/bill_precision/bill_precision_b8.json).
usage: python3 tools/exp039/a3_bill_calibration.py --out exp/results/EXP-039"""
import argparse
import json
import os
import sys

import numpy as np

PV = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(PV, "tools", "d105"))
import common as K  # noqa: E402

RUN = f"{K.CK}/EXP-032/e32-test-restricted-b8"
EDGES = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0000001]


def ece_width(conf, ok):
    tot, e, rows = len(conf), 0.0, []
    for i in range(5):
        m = (conf >= EDGES[i]) & (conf < EDGES[i + 1])
        n = int(m.sum())
        if n:
            mc, r = float(conf[m].mean()), float(ok[m].mean())
            e += n / tot * abs(mc - r)
            rows.append((i, n, mc, r))
        else:
            rows.append((i, 0, None, None))
    return e, rows


def ece_count(conf, ok, order):
    parts = np.array_split(order, 5)
    tot, e, rows = len(conf), 0.0, []
    for i, p in enumerate(parts):
        if len(p):
            mc, r = float(conf[p].mean()), float(ok[p].mean())
            e += len(p) / tot * abs(mc - r)
            rows.append((i, len(p), mc, r))
        else:
            rows.append((i, 0, None, None))
    return e, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    keep = K.task_ids(K.INPUTS["tasks_240"])
    sc = {r["task_id"]: r for r in map(json.loads, open(f"{RUN}/scores.jsonl"))}
    PM = json.load(open(f"{PV}/exp/results/EXP-032/mind_006c/per_task_b8.json"))["per_task"]
    ref = json.load(open(f"{PV}/exp/results/EXP-032/bill_precision/bill_precision_b8.json"))["arms"]["A-locked-b8"]
    tasks_in, conf, ok, null_conf, mism = [], [], [], [], 0
    for t in keep:
        s, pm = sc[t], PM[t]["A-locked-b8"]
        mism += bool(s["pass"]) != bool(pm["m014"])
        if not s["pass"]:
            continue
        b = json.load(open(f"{RUN}/episodes/{s['episode_id']}/bill.json"))
        cs = [q.get("confidence") for q in (b.get("quantities") or [])]
        if not cs or any(c is None for c in cs):
            null_conf.append(t)
            continue
        tasks_in.append(t)
        conf.append(min(cs))
        ok.append(float(pm["mind"]))
    conf, ok = np.array(conf), np.array(ok)
    n_m014 = int(sum(bool(sc[t]["pass"]) for t in keep))
    checks = {"m014_verdict_mismatch_scores_vs_per_task": int(mism), "n_m014_pass": n_m014, "n_m014_pass_ref": ref["n_m014_pass"],
              "n_both_in_calibration": int(ok.sum()), "n_both_ref": ref["n_both"],
              "ok": bool(mism == 0 and n_m014 == ref["n_m014_pass"] and int(ok.sum()) + 0 <= ref["n_both"])}
    if not checks["ok"]:
        print(json.dumps(checks))
        sys.exit(3)
    order = np.lexsort((np.array(tasks_in), conf))      # equal-count: by confidence, ties by task id
    e_w, rows_w = ece_width(conf, ok)
    e_c, rows_c = ece_count(conf, ok, order)
    # task bootstrap
    pos = {t: i for i, t in enumerate(tasks_in)}
    kidx = {t: i for i, t in enumerate(keep)}
    idx = K.A1.boot_idx(len(keep))
    tkeep = np.array([pos.get(t, -1) for t in keep])
    ew, ec, rw, rc = [], [], [[] for _ in range(5)], [[] for _ in range(5)]
    for b in idx:
        sel = tkeep[b]
        sel = sel[sel >= 0]
        if len(sel) == 0:
            continue
        c, o = conf[sel], ok[sel]
        e1, r1 = ece_width(c, o)
        o2 = np.lexsort((np.array(tasks_in)[sel], c))
        e2, r2 = ece_count(c, o, o2)
        ew.append(e1)
        ec.append(e2)
        for i in range(5):
            if r1[i][1]:
                rw[i].append(r1[i][3])
            if r2[i][1]:
                rc[i].append(r2[i][3])
    pc = lambda v: [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)] if v else None  # noqa: E731
    fmt = lambda rows, rr: [{"bin": i, "n": n, "mean_conf": None if mc is None else round(mc, 4),  # noqa: E731
                             "confirm_rate": None if r is None else round(r, 4), "confirm_rate_ci95": pc(rr[i])}
                            for i, n, mc, r in rows]
    res = {"item": "EXP-039 A3", "run": "EXP-032 e32-test-restricted-b8 (A-locked b8)", "n_tasks_240": len(keep),
           "n_m014_pass": n_m014, "n_in_calibration": len(tasks_in), "n_null_confidence_excluded": len(null_conf),
           "null_confidence_tasks": null_conf, "overall_confirm_rate": round(float(ok.mean()), 4),
           "mean_confidence": round(float(conf.mean()), 4),
           "ECE_equal_width_main": {"ece": round(e_w, 4), "ci95": pc(ew), "bins": fmt(rows_w, rw),
                                    "edges": [0, 0.2, 0.4, 0.6, 0.8, 1.0]},
           "ECE_equal_count_sensitivity": {"ece": round(e_c, 4), "ci95": pc(ec), "bins": fmt(rows_c, rc)},
           "n_boot": K.A1.NBOOT, "boot_seed": 0, "confidence_min_over_target_quantities": True, "checks": checks,
           "per_delivery": [{"task_id": t, "conf": round(float(c), 4), "mind_confirms": bool(o)} for t, c, o in zip(tasks_in, conf, ok)]}
    K.wjson(os.path.join(a.out, "a3_bill_calibration.json"), res)
    print(json.dumps({k: v for k, v in res.items() if k != "per_delivery"}, indent=1)[:3500])


if __name__ == "__main__":
    main()
