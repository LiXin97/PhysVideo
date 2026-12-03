"""ANNOT-E2 training reference trajectories (10-22): for the 10 practice clips P11-P20 the m0.1.4 tracks (CK/EXP-024/r3/r3_meas_m014.jsonl, tracks_px; these clips
are m0.1.4-passed) sampled on every other frame (0, 2, ..., 80) in the click page's export format (centre rows: row_type center, item_code, object_id, frame, x_px, y_px (image
y downwards = -tracks_px y), visible Y/N); plus the measurer's pixel diameter per object (checks.diam_px) as a 'ruler_ref' row. Only for checking the clicking method after the
practice clicks; NOT a truth. Output exp/results/ANNOT-E2/training_ref/training_ref.jsonl (analysis only, not in the package).
usage: python3 tools/annot_e2/e2_training_ref.py"""
import json, math, os
PV = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
R3 = (os.environ.get("SRM_RUNS_ROOT", "<RUNS_ROOT>") + "/EXP-024/r3/r3_meas_m014.jsonl")
key = [json.loads(l) for l in open(f"{PV}/exp/results/ANNOT-E2/key.jsonl")]
prac = {k["video_id"]: k for k in key if k["group"] == "practice"}
rows, got = [], set()
for l in open(R3):
    r = json.loads(l)
    k = prac.get(r["video_id"])
    if not k:
        continue
    got.add(r["video_id"])
    tr = r.get("tracks_px") or {}
    for obj, pts in tr.items():
        for f in range(0, len(pts), 2):
            x, y = pts[f]
            ok = x is not None and y is not None and not (isinstance(x, float) and math.isnan(x))
            rows.append({"row_type": "center", "item_code": k["item_code"], "object_id": obj, "frame": f, "x_px": round(x, 2) if ok else "", "y_px": round(-y, 2) if ok else "", "visible": "Y" if ok else "N"})
    rows.append({"row_type": "ruler_ref", "item_code": k["item_code"], "diam_px": (r.get("checks") or {}).get("diam_px"), "measure_version": r.get("measure_version"),
                 "status": {n: q.get("status") for n, q in (r.get("quantities") or {}).items()}})
assert len(got) == 10, (len(got), set(prac) - got)
p = f"{PV}/exp/results/ANNOT-E2/training_ref/training_ref.jsonl"
open(p + ".tmp", "w").write("".join(json.dumps(x) + "\n" for x in rows)); os.replace(p + ".tmp", p)
print(len(rows), "rows", sorted(k["item_code"] for k in prac.values()))
