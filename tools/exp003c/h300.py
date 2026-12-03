"""EXP-003c H300 list (spec exp/queue/EXP-003c.md "Samples"): 280 analysis clips + 20 QC from pack_v1, seed 4003.
Analysis: the 788 non-QC clips stratified by condition x phenomenon; quota per stratum proportional to its size
(largest remainder, ties by stratum key); within a stratum clips are drawn in a seeded random order and a task
already drawn in the same condition is skipped (<=1 clip per task per condition). QC: 10 of qc_right, 10 of
qc_wrong, seeded. Strata are visited in sorted order with one numpy Generator(seed). No score field is read.
usage: python3 h300.py --clips exp/results/EXP-003/pack_v1/clips.jsonl --seed 4003 --out exp/results/EXP-003c/h300_list.jsonl
"""
import argparse
import collections
import json
import os

import numpy as np

KEEP = ("video_id", "item_code", "task_id", "condition", "phenomenon", "composite", "tar", "member", "sha256")
QC = ("qc_right", "qc_wrong")


def alloc(sizes, n):
    tot = sum(sizes.values())
    raw = {k: n * v / tot for k, v in sizes.items()}
    q = {k: int(np.floor(r)) for k, r in raw.items()}
    rest = n - sum(q.values())
    for k in sorted(raw, key=lambda k: (-(raw[k] - q[k]), k))[:rest]:
        q[k] += 1
    return q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", required=True)
    ap.add_argument("--seed", type=int, default=4003)
    ap.add_argument("--n", type=int, default=280)
    ap.add_argument("--n_qc", type=int, default=10)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.clips) if l.strip()]
    rng = np.random.default_rng(a.seed)
    ana = [r for r in rows if r["condition"] not in QC]
    strata = collections.defaultdict(list)
    for r in ana:
        strata[(r["condition"], r["phenomenon"])].append(r)
    quota = alloc({k: len(v) for k, v in strata.items()}, a.n)
    out, used = [], collections.defaultdict(set)
    for key in sorted(strata):
        pool = sorted(strata[key], key=lambda r: r["video_id"])
        got = 0
        for i in rng.permutation(len(pool)):
            if got == quota[key]:
                break
            r = pool[i]
            if r["task_id"] in used[r["condition"]]:
                continue
            used[r["condition"]].add(r["task_id"])
            out.append(dict({k: r[k] for k in KEEP}, role="analysis", stratum="%s|%s" % key))
            got += 1
        if got < quota[key]:
            raise SystemExit("stratum %s: only %d distinct tasks for quota %d" % (key, got, quota[key]))
    for c in QC:
        pool = sorted([r for r in rows if r["condition"] == c], key=lambda r: r["video_id"])
        for i in sorted(rng.choice(len(pool), a.n_qc, replace=False)):
            out.append(dict({k: pool[i][k] for k in KEEP}, role=c, stratum=c))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    tmp = a.out + ".tmp"
    with open(tmp, "w") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, a.out)
    print(json.dumps({"n": len(out), "quota": {"%s|%s" % k: v for k, v in sorted(quota.items())},
                      "seed": a.seed, "out": a.out}, ensure_ascii=False))


if __name__ == "__main__":
    main()
