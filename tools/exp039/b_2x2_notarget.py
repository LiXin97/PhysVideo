"""EXP-039 part B, no-target VLM cell (report only; D-184 add. 2 / add. 5). Same pool, same exact b8 expectation (all 12,870
8-subsets of each task's 16 candidates, picks() of tools/exp007b/readout.py), same fitq as tools/exp039/b_2x2.py; the only
new thing is one more selector score: the 397B no-target VLM score of notarget_vlm_calls.jsonl (first row kept for the 3
duplicate ids). Unparsable score -> -inf (last), the same treatment as vlm397 in b_2x2 / A1; ties -> expectation over the
tied set. 240 single-event tasks only; m-ind-v1.1 (main) and m0.1.4.
2x2 (397B only): measure = measure clip + target; fitq = measure clip, no target; vlm397 = no clip measure + target;
vlm397nt = no clip measure, no target.
  use_target main effect  = mean[(measure - fitq), (vlm397 - vlm397nt)]
  measure_clip main effect = mean[(measure - vlm397), (fitq - vlm397nt)]
  interaction = (measure - fitq) - (vlm397 - vlm397nt)
Task bootstrap 10,000, seed 0 (A1.boot_idx). Also reports the unparsable rate and the tie rate of vlm397nt (vs vlm397).
usage: python3 tools/exp039/b_2x2_notarget.py --out exp/results/EXP-039
"""
import argparse
import hashlib
import itertools
import json
import math
import os
import sys

import numpy as np

PV = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(PV, "tools", "exp039"))
import b_2x2 as B  # noqa: E402  (also puts tools/d105 on sys.path and imports common as K)

K = B.K
CELLS = ["measure", "fitq", "vlm397", "vlm397nt", "S1", "random"]


def load_notarget(path):
    raw = open(path, "rb").read()
    first, n_rows, dup = {}, 0, []
    for l in raw.decode().splitlines():
        if not l.strip():
            continue
        r = json.loads(l)
        n_rows += 1
        if r["video_id"] in first:
            dup.append(r["video_id"])
        else:
            first[r["video_id"]] = r
    return first, {"rows": n_rows, "unique_ids": len(first), "duplicate_ids_first_kept": dup, "nul_bytes": raw.count(b"\0"),
                   "sha256_16": hashlib.sha256(raw).hexdigest()[:16]}


def task_values(C, with_mind):
    subsets = list(itertools.combinations(range(len(C)), 8))
    acc = {s: [0.0, 0.0] for s in CELLS}
    ties = {"vlm397nt": 0.0, "vlm397": 0.0}
    for idx in subsets:
        S = [C[i] for i in idx]
        P = K.R7.picks(S)
        fq = [c["fitq"] for c in S]
        P["fitq"] = [c for c, v in zip(S, fq) if v == max(fq)]
        nv = [c["vlm_nt"] if c["vlm_nt"] is not None else -math.inf for c in S]
        P["vlm397nt"] = [c for c, v in zip(S, nv) if v == max(nv)]
        for s in acc:
            T = P[s]
            acc[s][0] += float(np.mean([c["pass"] for c in T]))
            if with_mind:
                acc[s][1] += float(np.mean([bool(c["mind"]) for c in T]))
        for s in ties:
            ties[s] += float(len(P[s]) > 1)
    n = len(subsets)
    return ({s: v[0] / n for s, v in acc.items()}, {s: v[1] / n for s, v in acc.items()}, {s: v / n for s, v in ties.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--calls", default=None)
    a = ap.parse_args()
    calls = a.calls or os.path.join(a.out, "notarget_vlm_calls.jsonl")
    nt, nt_info = load_notarget(calls)
    tasks, keep, pools, checks = K.build_pool()
    meas = K.R7.rd([K.INPUTS["meas_ctl"]])
    rows, missing = [], 0
    for t in keep:
        for c in pools[t]:
            c["fitq"] = B.fitq_score(c, meas.get(c["video_id"]))
            r = nt.get(c["video_id"])
            missing += r is None
            c["vlm_nt"] = None if r is None else r.get("vlm_score")
    n_clips = sum(len(pools[t]) for t in keep)
    n_unparsable = sum(1 for t in keep for c in pools[t] if c["vlm_nt"] is None)
    n_vlm397_unparsable = sum(1 for t in keep for c in pools[t] if c["vlm_err"])   # A1 stores an unparsable reply as score 0 + error flag
    assert missing == 0, f"{missing} pool clips without a no-target score"
    for t in keep:
        vm, vi, tie = task_values(pools[t], True)
        rows.append({"task_id": t, "phenomenon": pools[t][0]["phenomenon"], "m014": vm, "mind": vi, "tie": tie})

    ref = {json.loads(l)["task_id"]: json.loads(l) for l in open(os.path.join(a.out, "b_2x2_tasks.jsonl"))}
    diff = {}
    for ruler in ("m014", "mind"):
        for s in ("measure", "fitq", "vlm397", "S1", "random"):
            diff[f"{ruler}.{s}"] = max(abs(r[ruler][s] - ref[r["task_id"]][ruler][s]) for r in rows)

    idx = K.A1.boot_idx(len(rows))

    def block(ruler):
        x = lambda r, s: r[ruler][s]  # noqa: E731
        te = lambda r: 0.5 * ((x(r, "measure") - x(r, "fitq")) + (x(r, "vlm397") - x(r, "vlm397nt")))  # noqa: E731
        me = lambda r: 0.5 * ((x(r, "measure") - x(r, "vlm397")) + (x(r, "fitq") - x(r, "vlm397nt")))  # noqa: E731
        ix = lambda r: (x(r, "measure") - x(r, "fitq")) - (x(r, "vlm397") - x(r, "vlm397nt"))  # noqa: E731
        out = {"pass": {s: K.mean_ci([x(r, s) for r in rows], idx) for s in CELLS},
               "use_target": K.mean_ci([te(r) for r in rows], idx),
               "measure_clip": K.mean_ci([me(r) for r in rows], idx),
               "interaction": K.mean_ci([ix(r) for r in rows], idx),
               "paired_diff": {f"{s1}-{s2}": K.mean_ci([x(r, s1) - x(r, s2) for r in rows], idx)
                               for s1, s2 in (("measure", "fitq"), ("vlm397", "vlm397nt"), ("measure", "vlm397"), ("fitq", "vlm397nt"),
                                              ("measure", "vlm397nt"))}}
        return out

    res = {"item": "EXP-039 B (2x2 with no-target VLM cell)", "b": 8, "n_tasks": len(rows), "n_clips": n_clips,
           "expectation": "exact: all 12,870 8-subsets, exp007b picks() per subset", "n_boot": K.A1.NBOOT, "boot_seed": 0,
           "notarget_file": nt_info,
           "unparsable": {"vlm397nt": n_unparsable, "vlm397nt_rate": n_unparsable / n_clips, "vlm397": n_vlm397_unparsable,
                          "vlm397_rate": n_vlm397_unparsable / n_clips,
                          "treatment": "vlm397nt: score None -> -inf (ranked last); vlm397: unparsable reply stored by A1 as score 0 + error flag (ranked last); not rerun"},
           "tie_rate_b8_subsets": {s: K.mean_ci([r["tie"][s] for r in rows], idx) for s in ("vlm397nt", "vlm397")},
           "mind": block("mind"), "m014": block("m014"),
           "check_vs_b_2x2_tasks_max_abs": diff, "pool_checks": checks}
    K.wjson(os.path.join(a.out, "b_2x2_notarget.json"), res)
    K.wlines(os.path.join(a.out, "b_2x2_notarget_tasks.jsonl"), rows)
    for k in ("mind", "m014"):
        b = res[k]
        print(k, {s: v["mean"] for s, v in b["pass"].items()})
        print("   use_target", b["use_target"], "measure_clip", b["measure_clip"], "interaction", b["interaction"])
    print("unparsable", res["unparsable"])
    print("tie", {s: v["mean"] for s, v in res["tie_rate_b8_subsets"].items()})
    print("check_max_abs", max(diff.values()), nt_info)


if __name__ == "__main__":
    main()
