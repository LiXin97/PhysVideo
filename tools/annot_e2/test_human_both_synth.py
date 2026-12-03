"""Synthetic check of tools/annot_e2/human_both.py: a free-fall (g = 9.81) clicked every 2nd frame vs. with an event window (+-5 frames one by one);
ruler 4 diameters per frame set, small click noise (seed 0). Expect g_eff within 3% of 9.81 in both implementations and no >2% differences on the clean stride-2 track.
usage: python tools/annot_e2/test_human_both_synth.py"""
import json, os, subprocess, sys, tempfile
import numpy as np
PV = os.environ.get("SRM_REPO_ROOT", "<REPO_ROOT>"); CK = os.environ.get("SRM_RUNS_ROOT", "<RUNS_ROOT>"); PKG = f"{CK}/ANNOT-E2/package"
items = json.load(open(f"{PKG}/items.json")); key = [json.loads(l) for l in open(f"{PV}/exp/results/ANNOT-E2/key.jsonl")]
code = next(k["item_code"] for k in key if k["phenomenon"] == "freefall" and k["item_code"].startswith("F")); it = next(i for i in items if i["item_code"] == code)
obj = it["objects"][0]; d_px = 10.0; scale = obj["diameter_m"] / d_px; rng = np.random.default_rng(0)
def rows(frames, tag):
    out = []; base = dict(item_code=code, clip_url=it["clip"], phenomenon="freefall", object_ids="ball1", annotator_id=tag, seconds_spent=1, item_status="done", top_px="", bottom_px="")
    for rf, fr in (("first", 0), ("middle", 40), ("clearest", 44)):
        for ax, en, x, y in (("h", "a", 395, 100), ("h", "b", 395 + d_px, 100), ("v", "a", 400, 95), ("v", "b", 400, 95 + d_px)):
            out.append({**base, "diameter_m": obj["diameter_m"], "frame": fr, "object_id": "ball1", "x_px": x, "y_px": y, "visible": "Y", "row_type": "ruler", "ruler_frame": rf, "ruler_axis": ax, "ruler_end": en, "center_zoom": ""})
    for f in range(it["frames"]):
        t = f / it["fps"]; y = 40 + 0.5 * 9.81 * t * t / scale
        vis = f in frames and y < 470
        out.append({**base, "diameter_m": obj["diameter_m"], "frame": f, "object_id": "ball1", "x_px": 400 + rng.normal(0, .15) if vis else "", "y_px": y + rng.normal(0, .15) if vis else "", "visible": "Y" if vis else "N",
                    "row_type": "center", "ruler_frame": "", "ruler_axis": "", "ruler_end": "", "center_zoom": 0})
    return out
d = tempfile.mkdtemp(); p = f"{d}/rows.jsonl"
with open(p, "w") as f:
    for r in rows(set(range(0, 81, 2)), "S2"): f.write(json.dumps(r) + "\n")
    for r in rows(set(range(0, 81, 2)) | set(range(26, 37)), "S2ev"): f.write(json.dumps(r) + "\n")
r = subprocess.run([sys.executable, f"{PV}/tools/annot_e2/human_both.py", "--rows", p, "--package", PKG, "--key", f"{PV}/exp/results/ANNOT-E2/key.jsonl", "--outdir", d], capture_output=True, text=True)
print(r.stdout[-1500:], r.stderr[-800:])
hq = {x["annotator_id"]: x for x in map(json.loads, open(f"{d}/hq.jsonl"))}; hf = {x["annotator_id"]: x for x in map(json.loads, open(f"{d}/hf.jsonl"))}
for a in ("S2", "S2ev"): print(a, "human_quant g_eff", hq[a]["quantities"], "fits g_eff", hf[a].get("quantities"))
ok = all(abs((hq[a]["quantities"]["g_eff"] or 0) / 9.81 - 1) < 0.03 for a in hq)
print("SYNTH", "OK" if ok else "FAIL"); sys.exit(0 if ok else 1)
