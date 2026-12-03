"""Task E (v0.7) main readout: exported click rows (page tools/annot_e2/page, JSONL or CSV) -> physical quantities with the INDEPENDENT
implementation tools/exp054/human_quant.py. This script never imports srm.fits / measure* nor tools/annot_e/human_fit.py (human_quant.py asserts that
at import), so run it in its own process. The fits.py version of the same rows is tools/annot_e/human_fit.py (own process, same row files);
tools/annot_e2/human_both.py runs both and lists the pairs that differ by more than 2%.
Rows used: row_type ruler (rp: visible Y, ends a/b of axis h/v, diameters = |dx| or |dy|; ruler frames first / middle / clearest) and center (visible Y,
v = -y_px, frame index into the T-row array, NaN elsewhere); event / event_end rows are ignored here (they only decided which frames were clicked).
Items (objects, diameter_m, frames, fps) come from the package items.json; only item_status == done items are fitted.
usage: python3 -I human_quant_rows.py --rows A.jsonl [B.csv ...] --items PACKAGE/items.json --out OUT.jsonl"""
import argparse, collections, csv, json, math, os, sys
import numpy as np
PV = os.environ.get("SRM_REPO_ROOT", "<REPO_ROOT>")
sys.path.insert(0, f"{PV}/tools/exp054")
import human_quant as hq  # noqa: E402  (asserts that srm.fits / measure* are not imported)
num = lambda x: float(x) if x not in ("", None) else math.nan


def read_rows(paths):
    out = []
    for p in paths:
        if p.endswith(".csv"): out += list(csv.DictReader(open(p, encoding="utf-8")))
        else: out += [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
    return out


def diameters(rows):
    ends = collections.defaultdict(dict); out = collections.defaultdict(list)
    for r in rows:
        if r.get("row_type") == "ruler" and r["visible"] == "Y":
            ends[(r["object_id"], r["ruler_frame"], r["ruler_axis"])][r["ruler_end"]] = (num(r["x_px"]), num(r["y_px"]))
    for (o, _, ax), e in ends.items():
        if "a" in e and "b" in e: out[o].append(abs(e["b"][0] - e["a"][0]) if ax == "h" else abs(e["b"][1] - e["a"][1]))
    return out


def fit_item(it, rows):
    T, fps = it["frames"], it["fps"]; objs = [o["id"] for o in it["objects"]]
    tracks = {o: np.full((T, 2), np.nan) for o in objs}
    for r in rows:
        if r.get("row_type") == "center" and r["visible"] == "Y" and r["object_id"] in tracks:
            tracks[r["object_id"]][int(r["frame"])] = (num(r["x_px"]), -num(r["y_px"]))
    dm = diameters(rows)
    res = hq.quantities(it["phenomenon"], tracks, (T, fps), {o: list(dm.get(o, [])) for o in objs}, {o["id"]: o["diameter_m"] for o in it["objects"]})
    res["n_points"] = {o: int(np.isfinite(tracks[o][:, 0]).sum()) for o in objs}
    res["n_dense_pairs"] = {o: int((np.isfinite(tracks[o][:-1, 0]) & np.isfinite(tracks[o][1:, 0])).sum()) for o in objs}
    return res


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--rows", nargs="+", required=True); ap.add_argument("--items", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    items = {i["item_code"]: i for i in json.load(open(a.items))}
    by = collections.defaultdict(list)
    for r in read_rows(a.rows): by[(r["annotator_id"], r["item_code"])].append(r)
    out = []
    for (ann, code), rows in sorted(by.items()):
        if code not in items: continue
        if any(r.get("item_status") != "done" for r in rows): out.append({"annotator_id": ann, "item_code": code, "status": "not_done"}); continue
        res = fit_item(items[code], rows)
        out.append({"annotator_id": ann, "item_code": code, "phenomenon": items[code]["phenomenon"], "impl": "human_quant", **res})
    with open(a.out + ".tmp", "w") as f:
        for r in out: f.write(json.dumps(r, ensure_ascii=False, default=float) + "\n")
    os.replace(a.out + ".tmp", a.out)
    print(json.dumps({"items": len(out), "all_primary_ok": sum(all(s == "ok" for s in r.get("q_status", {"x": "n"}).values()) for r in out)}))


if __name__ == "__main__":
    main()
