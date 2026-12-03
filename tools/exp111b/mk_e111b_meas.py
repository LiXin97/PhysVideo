#!/usr/bin/env python3
""" 11-19: the 14 never-read T2V measurement rows asked for.

They are NOT a new measurement: the EXP-111 T2V stage measured all 160 clips of
part 1 on 11-12 (t2v_node111.sh, srm.measure, code, cfg m0.1.4.json)
and the rows have been inside CK/EXP-111/t2v/t2v_1_out.tar ever since. Only the
readout (read111.py / per_task111.py) kept the picked clip's row and dropped the
other seven per task. So the 14 rows come off exactly the ruler the pick was
measured with -- same process, same config file, same code tar.

Projection = per_task111.py:113-114 verbatim ({video_id, error, quantities, checks}).
`error` is synthesised by that projection: the raw rows carry no `error` key, so the
value is always None here.

Positive control: the same projection applied to the two picks must equal
readouts/readouts/e111/out/eligible.jsonl's t2v_meas as a whole object.

usage: python3 -I mk_e111b_meas.py <workdir-with-extracted-meas_1_*.jsonl> <outdir>
"""
import glob
import hashlib
import json
import os
import sys

PV = os.environ.get("SRM_REPO_ROOT", "<REPO_ROOT>")
CK = os.environ.get("SRM_RUNS_ROOT", "<RUNS_ROOT>")
WORK, OUT = sys.argv[1], sys.argv[2]
WANT = [f"SP3-show-0001__t2v{n}" for n in range(1, 9) if n != 5] + \
       [f"SP2-show-0002__t2v{n}" for n in range(1, 9) if n != 1]
PICKS = {"SP3-show-0001": "SP3-show-0001__t2v5", "SP2-show-0002": "SP2-show-0002__t2v1"}


def proj(pm):  # per_task111.py:113-114, literal
    return {"video_id": pm.get("video_id"), "error": pm.get("error"),
            "quantities": pm.get("quantities"), "checks": pm.get("checks")}


rows = []
for f in sorted(glob.glob(f"{WORK}/meas_1_*.jsonl")):
    rows += [json.loads(l) for l in open(f) if l.strip()]
ids = [r["video_id"] for r in rows]
assert len(rows) == 160, f"expected 160 rows in part 1, got {len(rows)}"
assert len(set(ids)) == 160, f"duplicate video_id in part 1: {len(set(ids))} distinct"
d = {r["video_id"]: r for r in rows}
assert all(v in d for v in WANT), [v for v in WANT if v not in d]

el = {r["task"]: r for r in map(json.loads, open(f"{PV}/readouts/readouts/e111/out/eligible.jsonl"))}
ctrl = []
for task, pick in PICKS.items():
    assert el[task]["t2v_pick"] == pick, (task, el[task]["t2v_pick"], pick)
    mine, theirs = proj(d[pick]), el[task]["t2v_meas"]
    same = json.dumps(mine, sort_keys=True) == json.dumps(theirs, sort_keys=True)
    assert same, f"control FAILED for {pick}: projection != eligible.jsonl t2v_meas"
    ctrl.append({"task": task, "pick": pick, "identical_to_eligible_t2v_meas": same,
                 "row": mine})
    print(f"control {pick}: projection == eligible.jsonl t2v_meas -> {same}")

os.makedirs(OUT, exist_ok=True)
with open(f"{OUT}/.meas.jsonl.tmp", "w") as f:
    for v in WANT:
        f.write(json.dumps(proj(d[v]), ensure_ascii=False) + "\n")
os.rename(f"{OUT}/.meas.jsonl.tmp", f"{OUT}/meas.jsonl")
with open(f"{OUT}/.picks_control.jsonl.tmp", "w") as f:
    for c in ctrl:
        f.write(json.dumps(c, ensure_ascii=False) + "\n")
os.rename(f"{OUT}/.picks_control.jsonl.tmp", f"{OUT}/picks_control.jsonl")

# one line per row so research can see at a glance which ones carry no number
print(f"\nwrote {len(WANT)} rows to {OUT}/meas.jsonl")
for v in WANT:
    q = proj(d[v])["quantities"] or {}
    print("  ", v, {k: (x.get("status"), x.get("value"), x.get("reason")) for k, x in q.items()})

for name, p in (("t2v_1_out.tar", f"{CK}/EXP-111/t2v/t2v_1_out.tar"),
                ("code_fb60a2a.tar", f"{CK}/svc/code_fb60a2a.tar"),
                ("m0.1.4.json", f"{PV}/srm/m0.1.4.json")):
    h = hashlib.sha256(open(p, "rb").read()).hexdigest()
    print(f"src {name} sha256 {h} mtime_utc {__import__('datetime').datetime.utcfromtimestamp(os.path.getmtime(p)).isoformat()}Z")
