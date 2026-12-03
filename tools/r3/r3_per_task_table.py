"""R3 ②③ combined per-task table (D-202): one csv, rows = 300 sim_only tasks (part 2) + 200 hard200 tasks (part 3).
Reads exp/results/EXP-024/r3/r3b_reselect_m014_offline.json and r3c_hard200_rulers.json; writes exp/results/EXP-024/r3/r3_per_task_table.csv (atomic).
usage: python3 tools/r3/r3_per_task_table.py"""
import csv, json, os
PV = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); R = f"{PV}/exp/results/EXP-024/r3"
b = json.load(open(f"{R}/r3b_reselect_m014_offline.json")); c = json.load(open(f"{R}/r3c_hard200_rulers.json"))
rows = []
S = ["delivered_397B", "measure", "measure_ownsim", "vlm61", "random", "ideal"]
for t, i in sorted(b["per_task"].items()):
    r = {"part": "2_sim_only_b8", "task_id": t, "phenomenon": i["phenomenon"], "n_clips": i["n_clips"], "A_locked_pass": int(i["A_locked_pass"])}
    r.update({f"m014_{s}": round(i["values"][s], 4) for s in S})
    vm = i.get("values_mind")
    r.update({f"mind_{s}": (round(vm[s], 4) if vm else "") for s in S}); r["mind_A_locked"] = vm["A_locked"] if vm else ""
    rows.append(r)
for p in c["per_task"]:
    r = {"part": "3_hard200", "task_id": p["task_id"]}
    for arm in ("v0", "meas_hard", "sim_hard", "meas_mix"):
        a = p[arm]; r.update({f"{arm}_m014": a["m014"], f"{arm}_malt": a["malt"], f"{arm}_malt_measurable": a["malt_measurable"], f"{arm}_delivered": a["delivered"], f"{arm}_mind": "" if a["mind"] is None else a["mind"]})
    rows.append(r)
keys = []
for r in rows:
    for k in r:
        if k not in keys: keys.append(k)
with open(f"{R}/r3_per_task_table.csv.tmp", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
os.replace(f"{R}/r3_per_task_table.csv.tmp", f"{R}/r3_per_task_table.csv"); print(len(rows), "rows")
