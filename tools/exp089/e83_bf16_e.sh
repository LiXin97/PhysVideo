#!/bin/bash
# EXP-083 Hard76 bf16 e (11-05, D-411): run_e (EXP-083b frozen, tools/exp083/run_e.py) on CK/EXP-083/bf16/manifest_bf16.jsonl with the m0.1.4 re-measurements remeasure_{main,rr}/out_*.jsonl
# -> exp/results/EXP-083/per_clip_hard76_bf16.jsonl (fields as per_clip.jsonl, program_ok included; rows "... (Hard76, 397B bf16)"). Fixed denominator 76; a delivered clip still without a measurement row is kept as technical (not dropped).
set -eu
PV="${SRM_REPO_ROOT:?}"; B="${SRM_RUNS_ROOT:?}"/EXP-083/bf16
cd $PV; tr=""; for f in $B/remeasure_*/out_*.jsonl; do tr="$tr $f"; done
python3 -I tools/exp083/run_e.py $B/manifest_bf16.jsonl exp/results/EXP-083/per_clip_hard76_bf16.jsonl $tr
python3 - <<'PY'
import json, collections
R = [json.loads(l) for l in open(__import__("os").environ["SRM_REPO_ROOT"] + "/exp/results/EXP-083/per_clip_hard76_bf16.jsonl")]
for row in sorted({r["row"] for r in R}):
    x = [r for r in R if r["row"] == row]
    print(row, len(x), "pass_e", sum(bool(r["pass_e"]) for r in x), round(100 * sum(bool(r["pass_e"]) for r in x) / 76, 1), collections.Counter(r["category"] for r in x).most_common(7))
PY
