#!/usr/bin/env python3
"""EXP-052 secondary readouts (10-25; exp/queue/EXP-052.md section 4 "secondary readouts" items 1-2, D-221 add. 3). CPU only.
Reads exp/results/EXP-052/readout_052.json (picks and m0.1.4 per-task pass of readout52.py), the offline readings mind_*.jsonl (m-ind-v1.1) and malt_*.jsonl (m-alt-v2),
the g0.1 gate rows and the online scorer rows.
Rows (one clip per task each): A_locked = delivered clip of the final A-locked episode; sim_only = delivered clip of the final sim_only episode;
S_best8_m = pick of the m0.1.4 measurement rule on the 8 sim_only clips; T2V_measure = pick of the same rule on the 8 T2V clips (picks are the pre-registered
m0.1.4 + g0.1 picks of readout52.py; only the SCORING instrument is swapped, as the spec says "score the three above with m-ind instead").
Pass under instrument X (m-ind-v1.1 or m-alt-v2) = every PRIMARY quantity of the phenomenon status ok AND within the hidden tolerance AND g0.1 gate pass of that clip
(tools/both_pass/both_pass.py convention: ind_ok(...) and gate). m-ind scope = the 240 single-event tasks (P1-P5); m-alt scope = all 300 planned tasks. Denominator fixed.
Per (row, task) outcome class, mutually exclusive, first match wins:
  no_clip      no episode / no delivered clip / no pool (root_not_s1 tasks, fail)
  no_program   m-alt-v2 only, T2V row: a T2V clip has no simulator program, the second measurer does not apply (counted as not passed, shown apart)
  missing_clip a clip id exists but the clip file / reading row is absent (never remeasured)
  measure_fail the instrument returned an error or a PRIMARY quantity is not status ok ("unmeasurable")
  gate_fail    measured, but g0.1 says no
  measured     measured and gated; then pass / fail by tolerance
Both-instruments columns (D-221 add. 3): main = single-event tasks, m0.1.4 AND m-ind both pass the row's clip; second (supp) = all tasks, m0.1.4 AND m-alt-v2.
Differences are A-locked minus the other row, task-paired bootstrap 10,000 resamples seed 0, percentile 95% interval, exact two-sided McNemar (unadjusted; Holm over 3 shown, descriptive).
usage: mode items: python3 sec52.py items   -> CK/EXP-052/offline_items_malt.jsonl  (clips for the m-alt-v2 node stage)
       mode read : python sec52.py read [--out exp/results/EXP-052]"""
import argparse, collections, glob, json, os, sys
import numpy as np
from scipy.stats import binomtest

PV = os.environ.get("SRM_REPO_ROOT", "<REPO_ROOT>")
CK = (os.environ.get("SRM_RUNS_ROOT", "<RUNS_ROOT>") + "/EXP-052")
sys.path.insert(0, f"{PV}")
from srm.consts import PRIMARY  # noqa: E402
from srm.tolerance import within  # noqa: E402

ROWS = ["A_locked", "sim_only", "S_best8_m", "T2V_measure"]
KEY = {"A_locked": "alocked", "sim_only": "simonly", "S_best8_m": "s8", "T2V_measure": "t2v"}
jl = lambda p: [json.loads(l) for l in open(p) if l.strip()]
single = lambda t: t.split("-")[0] in ("P1", "P2", "P3", "P4", "P5")
family = lambda t: t.split("-")[0]


def items():
    R = json.load(open(f"{PV}/exp/results/EXP-052/readout_052.json"))
    fin = json.load(open(f"{PV}/exp/results/EXP-052/offline/final_episodes.json"))
    out, seen = [], set()
    for t, pk in R["picks"].items():
        for row in ROWS:
            vid = pk[KEY[row]]
            if not vid or vid in seen:
                continue
            seen.add(vid)
            if row == "T2V_measure":
                continue   # a T2V clip has no program (no scene): m-alt-v2 is not applicable, class no_program
            arm = "alocked" if row == "A_locked" else "simonly"
            e = fin[f"{t}|{arm}"]["episode_id"]
            sim_id = json.load(open(f"{CK}/test3_r1/episodes/{e}/state.json"))["videos"][vid]["sim_id"]
            out.append({"video_id": vid, "path": "/tmp/srm/r52/clips/" + fin[f"{t}|{arm}"]["videos"][vid], "task": f"{PV}/data/physspec/v1/visible/test3/{t}.json",
                        "scene": f"{CK}/test3_r1/episodes/{e}/sims/{sim_id}.json"})
    tmp = f"{CK}/offline_items_malt.jsonl.tmp"
    with open(tmp, "w") as f:
        f.write("".join(json.dumps(r) + "\n" for r in out))
    os.replace(tmp, f"{CK}/offline_items_malt.jsonl")
    print("items", len(out))


def mcnemar(a, b):
    n10 = int(((a == 1) & (b == 0)).sum()); n01 = int(((a == 0) & (b == 1)).sum()); n = n10 + n01
    return n10, n01, 1.0 if n == 0 else float(binomtest(min(n10, n01), n, 0.5, alternative="two-sided").pvalue)


def diffs(vec, ix, label):
    """A_locked minus each other row on task subset ix; vec = {row: 0/1 array over 300 tasks}."""
    n = len(ix); idx = np.random.default_rng(0).integers(0, n, (10000, n)); res = []
    for row in ROWS[1:]:
        x = vec["A_locked"][ix]; y = vec[row][ix]; d = x - y; bs = d[idx].mean(1); n10, n01, p = mcnemar(x, y)
        res.append({"name": f"{label}: A_locked - {row}", "A_locked_pass": float(x.mean()), "other_pass": float(y.mean()), "diff": float(d.mean()),
                    "boot95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], "A_only": n10, "other_only": n01, "mcnemar_p": p})
    order = np.argsort([r["mcnemar_p"] for r in res]); run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (3 - rank) * res[i]["mcnemar_p"])); res[i]["holm_p_within_3_descriptive"] = run
    return res


def read(out):
    R = json.load(open(f"{PV}/exp/results/EXP-052/readout_052.json"))
    tasks = R["per_task_pass"]["order"]; ti = {t: i for i, t in enumerate(tasks)}
    P = {r: np.array(R["per_task_pass"][r]) for r in ROWS}
    hid = {t: json.load(open(f"{PV}/data/physspec/v1/hidden/test3/{t}.json")) for t in tasks}
    sc = {r["episode_id"]: r for r in jl(f"{PV}/exp/results/EXP-052/scores_test3_r1.jsonl")}
    fin = json.load(open(f"{PV}/exp/results/EXP-052/offline/final_episodes.json"))
    og = {r["video_id"]: r for f in glob.glob(f"{CK}/offline/gate_*.jsonl") for r in jl(f)}
    tg = {r["video_id"]: r for f in glob.glob(f"{CK}/t2v/pool_scores/gate_*.jsonl") for r in jl(f)}
    reads = {}
    for name in ("mind", "malt"):
        reads[name] = {r["video_id"]: r for f in sorted(glob.glob(f"{CK}/offline/{name}_*.jsonl")) for r in jl(f)}

    def clip_gate(row, t, vid):
        if row in ("A_locked", "sim_only"):
            e = (fin.get(f"{t}|{KEY[row]}") or {}).get("episode_id"); s = sc.get(e)
            return None if s is None else bool(s["gate_pass"])
        g = (og if row == "S_best8_m" else tg).get(vid)
        return None if g is None else bool(g["pass"])

    def classify(inst, row, t):
        vid = R["picks"][t][KEY[row]]
        if not vid:
            return "no_clip", False
        if inst == "malt" and row == "T2V_measure":
            return "no_program", False
        rec = reads[inst].get(vid)
        if rec is None or str(rec.get("error", "")).lower().find("no such file") >= 0 or "not found" in str(rec.get("error", "")).lower():
            return "missing_clip", False
        q = rec.get("quantities") or {}
        prim = PRIMARY[hid[t]["phenomenon"]]
        if rec.get("error") or not all((q.get(n) or {}).get("status") == "ok" for n in prim):
            return "measure_fail", False
        g = clip_gate(row, t, vid)
        if not g:
            return "gate_fail", False
        kq = hid[t]["key_quantities"]
        return "measured", all(within(n, q[n]["value"], kq[n]) for n in prim)

    res = {"spec": "exp/queue/EXP-052.md section 4 secondary + D-221 add. 3", "script": "tools/exp052/sec52.py", "boot": {"n": 10000, "seed": 0}, "instruments": {}}
    both = {}
    for inst, label, scope in (("mind", "m-ind-v1.1", [t for t in tasks if single(t)]), ("malt", "m-alt-v2", list(tasks))):
        ix = np.array([ti[t] for t in scope])
        X = {r: np.zeros(300) for r in ROWS}; cls = {r: {} for r in ROWS}
        for r in ROWS:
            for t in scope:
                c, ok = classify(inst, r, t)
                cls[r][t] = c; X[r][ti[t]] = float(ok)
        tab = {}
        for r in ROWS:
            for fam in ["ALL"] + sorted({family(t) for t in scope}):
                ts = [t for t in scope if fam == "ALL" or family(t) == fam]
                cnt = collections.Counter(cls[r][t] for t in ts)
                tab[f"{r}|{fam}"] = {"n": len(ts), **{k: cnt.get(k, 0) for k in ("no_clip", "no_program", "missing_clip", "measure_fail", "gate_fail", "measured")},
                                     "pass": int(sum(X[r][ti[t]] for t in ts)), "unmeasurable_share": round((cnt.get("measure_fail", 0) + cnt.get("missing_clip", 0) + cnt.get("no_clip", 0) + cnt.get("no_program", 0)) / len(ts), 4)}
        bvec = {r: P[r] * X[r] for r in ROWS}
        res["instruments"][label] = {
            "scope_tasks": len(scope), "pass_rate": {r: float(X[r][ix].mean()) for r in ROWS}, "outcome_table": tab,
            "H0_H1_H2_under_instrument": diffs(X, ix, label),
            "both_with_m014": {"column": "main (single-event, m0.1.4 AND m-ind)" if inst == "mind" else "second/supp (all tasks, m0.1.4 AND m-alt-v2)",
                               "pass_rate": {r: float(bvec[r][ix].mean()) for r in ROWS}, "m014_pass_rate_same_scope": {r: float(P[r][ix].mean()) for r in ROWS},
                               "differences": diffs(bvec, ix, "both")}}
        res["instruments"][label]["missing_clip_ids"] = {r: [R["picks"][t][KEY[r]] for t in scope if cls[r][t] == "missing_clip"] for r in ROWS}
    res["s8_pool_sizes_not_8"] = R.get("s8_pool_sizes")
    res["readout_052_commit_of_picks"] = R.get("script_commit")
    tmp = f"{out}/readout_052_secondary.json.tmp"; json.dump(res, open(tmp, "w"), indent=1); os.replace(tmp, f"{out}/readout_052_secondary.json")
    for lab, v in res["instruments"].items():
        print(lab, "pass", {k: round(x, 4) for k, x in v["pass_rate"].items()})
        for d in v["H0_H1_H2_under_instrument"]:
            print("  ", d["name"], round(d["diff"], 4), [round(x, 3) for x in d["boot95"]], d["A_only"], d["other_only"], f"{d['mcnemar_p']:.2g}")
        print("  both", {k: round(x, 4) for k, x in v["both_with_m014"]["pass_rate"].items()})
        for d in v["both_with_m014"]["differences"]:
            print("  ", d["name"], round(d["diff"], 4), [round(x, 3) for x in d["boot95"]], d["A_only"], d["other_only"])
        for k in ("ALL",):
            print("  outcomes", {r: {kk: vv for kk, vv in v["outcome_table"][f"{r}|{k}"].items() if kk != "n"} for r in ROWS})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["items", "read"]); ap.add_argument("--out", default=f"{PV}/exp/results/EXP-052"); a = ap.parse_args()
    items() if a.mode == "items" else read(a.out)
