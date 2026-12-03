#!/usr/bin/env python3
"""EXP-073 corrected-input addendum (request after independent recomputation): replace the three 047b arm1-strongA comparisons' units, which used the superseded strong control A
(readout_047b.json, A passes 125), by the corrected strongA_v2 units (A passes 127; D-248 / DECISIONS rule 4). A correction of the INPUT, no rule changed.
Frozen files are not edited. Writes into OUT (exp/results/EXP-073): inventory_units_sa2.jsonl.gz (new units, same row format as inventory_units), inventory_addendum_sa2.json (what was replaced, why,
sha256 of the corrected scoring files and new clips), and, to --eff, the effective units file (frozen units minus the superseded comparisons plus the new ones) that readout73.py reads.
usage: python3 -I apply_sa2.py --inv /tmp/e73/inv2 --out exp/results/EXP-073 --eff /tmp/e73/units_effective.jsonl"""
import argparse, glob, gzip, hashlib, json, os

PV = os.environ.get("SRM_REPO_ROOT", "<REPO_ROOT>"); CK = os.environ.get("SRM_RUNS_ROOT", "<RUNS_ROOT>")
ap = argparse.ArgumentParser(); ap.add_argument("--inv"); ap.add_argument("--out"); ap.add_argument("--eff"); a = ap.parse_args()
h = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
old_tab = {json.loads(l)["clip_id"]: json.loads(l) for l in open("/tmp/e73/clips_table.jsonl")}
new_tab = {json.loads(l)["clip_id"]: json.loads(l) for l in open(f"{a.inv}/clips_table_sa2.jsonl")}
miss = {}
if os.path.exists(f"{a.inv}/clips_missing_sa2.jsonl"):
    miss = {json.loads(l)["clip_id"]: json.loads(l)["reason"] for l in open(f"{a.inv}/clips_missing_sa2.jsonl") if l.strip()}
sha = {**old_tab, **new_tab}
SUPER = "047b:arm1-strongA:"
rows = []
for l in open(f"{a.inv}/units_047b_sa2.jsonl"):
    r = json.loads(l)
    for s in ("a", "b"):
        v = r[f"{s}_clip"]; r[f"{s}_vid"] = v; r[f"{s}_clip"] = sha[v]["sha256"] if v in sha else None
        if v and v not in sha:
            r[f"{s}_reason"] = "clip file unreadable: " + miss.get(v, "unknown")
    rows.append(r)
with gzip.open(f"{a.out}/inventory_units_sa2.jsonl.gz", "wt") as f:
    f.write("".join(json.dumps(r) + "\n" for r in rows))
frozen = [json.loads(l) for l in gzip.open(f"{a.out}/inventory_units.jsonl.gz", "rt")]
drop = [r for r in frozen if r["cmp"].startswith(SUPER)]
eff = [r for r in frozen if not r["cmp"].startswith(SUPER)] + rows
with open(a.eff, "w") as f:
    f.write("".join(json.dumps(r) + "\n" for r in eff))
oldsha = {r["a_clip"] for r in frozen if r["cmp"].startswith("047b")} | {r["b_clip"] for r in frozen if r["cmp"].startswith("047b")}
newclips = sorted({r["sha256"] for r in new_tab.values()} - {r["sha256"] for r in old_tab.values()})
sa = f"{CK}/EXP-047b/offline_sa"
files = sorted(glob.glob(f"{sa}/ep_clip_sa.json") + glob.glob(f"{sa}/agreement.json") + glob.glob(f"{sa}/mind_sa_*.jsonl") + glob.glob(f"{sa}/malt_sa_*.jsonl") + glob.glob(f"{sa}/online_sa_*.jsonl") + glob.glob(f"{sa}/gate_sa_*.jsonl"))
rep = [f"{PV}/exp/results/EXP-047b/strongA_v2/main/readout_047b.json", f"{PV}/exp/results/EXP-047b/strongA_v2/sa_replay.json", f"{PV}/exp/results/EXP-047b/strongA_v2/agreement.json"]
cnt = lambda rs, inst: sum(r["b_pass"] for r in rs if r["cmp"] == SUPER + inst)
add = {"added_by": "", "reason": "correction of INPUT (not of any rule): the frozen inventory used the superseded strong control A (readout_047b.json); asked for strongA_v2 per DECISIONS D-248 (<RUN_COMMIT> rule 4, commit <RUN_COMMIT>). Frozen files unchanged.",
       "replaced_comparisons": sorted({r["cmp"] for r in drop}), "units_replaced": len(drop), "units_new": len(rows),
       "A_pass_old": {i: cnt(drop, i) for i in ("mind", "malt", "online")}, "A_pass_new": {i: cnt(rows, i) for i in ("mind", "malt", "online")},
       "arm1_pass_unchanged": all(sum(r["a_pass"] for r in drop if r["cmp"] == SUPER + i) == sum(r["a_pass"] for r in rows if r["cmp"] == SUPER + i) for i in ("mind", "malt", "online")),
       "new_clip_sha256_flow_computed_before_readout": newclips, "clips_unreadable": sorted(miss),
       "scoring_files": {p.replace(CK, "CK").replace(PV, "PV"): h(p) for p in files + rep}}
json.dump(add, open(f"{a.out}/inventory_addendum_sa2.json", "w"), indent=1)
print(json.dumps({k: add[k] for k in ("units_replaced", "units_new", "A_pass_old", "A_pass_new", "arm1_pass_unchanged", "new_clip_sha256_flow_computed_before_readout", "clips_unreadable")}))
