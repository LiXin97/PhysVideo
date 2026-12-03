"""Task E (v0.7) readout driver: the same click rows through (1) tools/exp054/human_quant.py (MAIN, independent implementation) and (2) tools/annot_e/human_fit.py
(fits.py version), each in its own process (human_quant.py refuses to load next to srm.fits). Writes OUTDIR/hq.jsonl, OUTDIR/hf.jsonl and OUTDIR/diff.json:
every (annotator, item, quantity) where the two disagree, i.e. one version has the quantity and the other not, or relative difference > 2% (|a-b| / max(|b|, 1e-9), b = fits.py).
usage: python3 -I tools/annot_e2/human_both.py --rows A.jsonl ... --package CK/ANNOT-E2v7/package --key exp/results/ANNOT-E2v7/key.jsonl --outdir DIR"""
import argparse, collections, json, os, subprocess, sys
PV = os.environ.get("SRM_REPO_ROOT", "<REPO_ROOT>"); CK = os.environ.get("SRM_RUNS_ROOT", "<RUNS_ROOT>")
PY = f"{CK}/venv_ctl/bin/python"
ap = argparse.ArgumentParser(); ap.add_argument("--rows", nargs="+", required=True); ap.add_argument("--package", required=True); ap.add_argument("--key", required=True); ap.add_argument("--outdir", required=True)
ap.add_argument("--tol", type=float, default=0.02)
a = ap.parse_args(); os.makedirs(a.outdir, exist_ok=True)
items = {i["item_code"]: i for i in json.load(open(f"{a.package}/items.json"))}
with open(f"{a.outdir}/key_merged.jsonl", "w") as f:             # human_fit.py needs objects / frames / fps next to the key row
    for l in open(a.key):
        k = json.loads(l); i = items.get(k["item_code"])
        if i: f.write(json.dumps({**k, "objects": i["objects"], "frames": i["frames"], "fps": i["fps"], "split": k.get("split", "test2")}) + "\n")
r1 = subprocess.run([PY, "-I", f"{PV}/tools/annot_e2/human_quant_rows.py", "--rows", *a.rows, "--items", f"{a.package}/items.json", "--out", f"{a.outdir}/hq.jsonl"], capture_output=True, text=True)
r2 = subprocess.run([PY, f"{PV}/tools/annot_e/human_fit.py", "--rows", *a.rows, "--key", f"{a.outdir}/key_merged.jsonl", "--out", f"{a.outdir}/hf.jsonl"], capture_output=True, text=True)
print("human_quant:", r1.stdout.strip()[-300:], r1.stderr.strip()[-300:]); print("human_fit:", r2.stdout.strip()[-300:], r2.stderr.strip()[-300:])
hq = {(r["annotator_id"], r["item_code"]): r for r in map(json.loads, open(f"{a.outdir}/hq.jsonl"))}
hf = {(r["annotator_id"], r["item_code"]): r for r in map(json.loads, open(f"{a.outdir}/hf.jsonl"))}
diff, n = [], collections.Counter()
for k in sorted(set(hq) & set(hf)):
    x, y = hq[k], hf[k]
    if x.get("status") == "not_done" or y.get("status") == "not_done": continue
    for q in sorted(set(x.get("quantities", {})) | set(y.get("quantities", {}))):
        u, v = x["quantities"].get(q), y["quantities"].get(q); n["pairs"] += 1
        if (u is None) != (v is None): diff.append({"annotator_id": k[0], "item_code": k[1], "quantity": q, "human_quant": u, "fits": v, "why": "only one version measures it"}); continue
        if u is None: continue
        rel = abs(u - v) / max(abs(v), 1e-9)
        if rel > a.tol: diff.append({"annotator_id": k[0], "item_code": k[1], "quantity": q, "human_quant": u, "fits": v, "rel_diff": rel, "why": "relative difference > tol"})
json.dump({"tol": a.tol, "pairs": n["pairs"], "n_diff": len(diff), "diff": diff}, open(f"{a.outdir}/diff.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps({"pairs": n["pairs"], "n_diff": len(diff)}))
