"""D-218 (g) supplement: the EXP-043 sel300 two-ruler readout (analysis/e43_sel300_two_rulers.py, D-185 add. 15) with the second ruler replaced by the FROZEN m-alt-v2.
Same 300 Blender truth clips, same rows (stratum weights, truth values), same weighted stratified bootstrap (10,000, seed 0); only the 'malt' readings change (CK/EXP-043/truth/malt_v2_sel300.jsonl,
rel_signed = (value - truth) / truth). Writes exp/results/EXP-043/malt_v2_sel300_rows.jsonl and exp/results/EXP-043/e43_sel300_two_rulers_malt_v2.json; the v1 files are not touched.
Also: unmeasurable reasons (m-alt-v2 'reason' of the first primary quantity that is not ok).
usage: python3 tools/exp043/e43_sel300_malt_v2.py"""
import collections, json, os, re
PV = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CK = os.environ.get("SRM_RUNS_ROOT", "<RUNS_ROOT>")
rows = [json.loads(l) for l in open(f"{PV}/exp/results/EXP-043/malt_sel300_rows.jsonl")]
v2 = {json.loads(l)["video_id"]: json.loads(l) for l in open(f"{CK}/EXP-043/truth/malt_v2_sel300.jsonl")}
assert len(v2) == 300 and {r["task_id"] for r in rows} == set(v2)
reasons = collections.Counter(); out = []
for r in rows:
    m = v2[r["task_id"]]; q = m.get("quantities") or {}; nr = {}
    for name in ("struck_speed_ratio", "approach_speed_mps"):
        x = q.get(name) or {}; st = x.get("status", "missing"); val = x.get("value")
        nr[name] = {"value": val, "status": st, "rel_signed": ((val - r["truth"][name]) / r["truth"][name]) if (st == "ok" and val is not None) else None}
    first = next((q[n] for n in ("approach_speed_mps", "struck_speed_ratio") if (q.get(n) or {}).get("status") != "ok"), None)
    if first is not None:
        reasons[re.sub(r"\s+", " ", (first.get("reason") or "no reason"))[:60]] += 1
    out.append({**{k: v for k, v in r.items() if k not in ("malt", "malt_within5", "malt_checks", "malt_code")}, "malt": nr, "malt_code": "<RUN_COMMIT>", "malt_within5": all(x["rel_signed"] is not None and abs(x["rel_signed"]) <= 0.05 for x in nr.values())})
RO = f"{PV}/exp/results/EXP-043/malt_v2_sel300_rows.jsonl"
open(RO + ".tmp", "w").write("".join(json.dumps(x) + "\n" for x in out)); os.replace(RO + ".tmp", RO)
src = open(f"{PV}/analysis/e43_sel300_two_rulers.py").read()
src = src.replace('ROWS = (__import__("os").environ.get("SRM_REPO_ROOT", "<REPO_ROOT>") + \'/exp/results/EXP-043/malt_sel300_rows.jsonl\')', f"ROWS = '{RO}'")
src = src.replace('OUT = (__import__("os").environ.get("SRM_REPO_ROOT", "<REPO_ROOT>") + \'/analysis/e43_sel300_two_rulers_20261020.json\')', f"OUT = '{PV}/exp/results/EXP-043/e43_sel300_two_rulers_malt_v2.json'")
src = src.replace("'rows_commit': '<RUN_COMMIT>'", "'rows_commit': 'm-alt-v2 <RUN_COMMIT> (this script)'")
assert "malt_v2_sel300_rows" in src and "two_rulers_malt_v2" in src
exec(compile(src, "e43_sel300_two_rulers_v2", "exec"))
json.dump({"unmeasurable_reasons_m_alt_v2": dict(reasons)}, open(f"{PV}/exp/results/EXP-043/e43_sel300_malt_v2_reasons.json", "w"), indent=1)
print("reasons", dict(reasons))
