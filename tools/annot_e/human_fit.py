"""ANNOT-E: physical quantities from human clicks (docs/ANNOTATION.md task E 'from the clicked track'), with the same
per-phenomenon fits as the measurer (srm/fits.py fit(); the fit is deterministic maths, no detection /
segmentation / tracking). Track convention as in measure.py: u = x_px, v = -y_px (up positive), NaN on frames without a
visible click. Roles = the task's object ids (ball1 / ball2 / bob), which are the fit roles.
Ruler (D-127 add. 3): per object, diameters clicked on 3 frames (first frame, middle frame, the clearest frame the
annotator picks), each frame horizontally (left / right end) and vertically (top / bottom end) -> up to 6 diameters;
ruler = their median; flag ruler_spread_flag when (max - min) / median > 0.10 (reported separately, never dropped).
scale = mean over objects of diameter_m / ruler_px (measure.py averages the per-object scales the same way);
diam = {object: ruler_px}. Rows of the first page version (top_px / bottom_px on frame 0) are still read (1 diameter).
Per key quantity, q_status = "ok" or "human_unmeasurable: <fit reason>" (D-127 add. 5 item 3: a quantity the fit cannot
produce from the clicks is "human-unmeasurable"; fits.py is frozen, D-130) or "no_ruler: ..." (no usable diameter).
Only items with item_status done are fitted; codes not in key.jsonl (practice items) are skipped. With --truth, anchors (group A, G1 Blender) are compared with the hidden
reference of their train task (the program the anchor was rendered from).
usage: python tools/annot_e/human_fit.py --rows A.jsonl [B.csv ...] --out OUT.jsonl [--truth]"""
import argparse
import collections
import csv
import json
import math
import os
import sys

import numpy as np

PV = os.environ.get("SRM_REPO_ROOT", "<REPO_ROOT>")
sys.path.insert(0, f"{PV}")
from srm import fits  # noqa: E402
from srm.consts import PRIMARY  # noqa: E402

KEY = f"{PV}/exp/results/ANNOT-E/key.jsonl"
SPREAD_FLAG = 0.10
# quantities converted to metres with the ruler (D-127 add. 3 / add. 4 item 2: "quantities that use the ruler"); all others are ruler-free
# (collision struck_speed_ratio uses the struck ball's ruler px only for the 0.15 * d2 "visibly moved" threshold)
RULER_Q = ("g_eff", "approach_speed_mps")
PHENS = ("freefall", "projectile", "bounce", "pendulum", "collision")


def read_rows(paths):
    out = []
    for p in paths:
        if p.endswith(".csv"):
            out += list(csv.DictReader(open(p, encoding="utf-8")))
        else:
            out += [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
    return out


def num(x):
    return float(x) if x not in ("", None) else math.nan


def ruler_of(diams):
    """diams: list of diameters in px (>0) -> (ruler px = median, relative spread, flag)."""
    d = [x for x in diams if x > 0]
    if not d:
        return None, None, None
    med = float(np.median(d))
    spread = (max(d) - min(d)) / med
    return med, spread, bool(spread > SPREAD_FLAG)


def diameters_from_rows(rows):
    """{object: [diameter px, ...]} from v2 ruler rows (row_type ruler) or v1 rows (top_px / bottom_px)."""
    ends = collections.defaultdict(dict)
    out = collections.defaultdict(list)
    for r in rows:
        if r.get("row_type") == "ruler":
            if r["visible"] == "Y":
                ends[(r["object_id"], r["ruler_frame"], r["ruler_axis"])][r["ruler_end"]] = (num(r["x_px"]), num(r["y_px"]))
        elif r.get("row_type") in (None, "") and r.get("top_px") not in ("", None):   # page v1
            out[r["object_id"]].append(num(r["bottom_px"]) - num(r["top_px"]))
    for (o, _, ax), e in ends.items():
        if "a" in e and "b" in e:
            out[o].append(abs(e["b"][0] - e["a"][0]) if ax == "h" else abs(e["b"][1] - e["a"][1]))
    return out


def fit_tracks(it, tracks, ruler_px):
    """tracks {object: (T, 2) [u, v]}; ruler_px {object: px} -> fit record."""
    objs = [o["id"] for o in it["objects"]]
    dia_m = {o["id"]: o["diameter_m"] for o in it["objects"]}
    bad = [o for o in objs if not (ruler_px.get(o) or 0) > 0]
    if bad:
        why = f"missing or non-positive ruler for {bad}"
        return {"status": "no_ruler", "reason": why, "quantities": {},
                "q_status": {n: f"no_ruler: {why}" for n in PRIMARY[it["phenomenon"]]}}
    scale = float(np.mean([dia_m[o] / ruler_px[o] for o in objs]))
    T, fps = it["frames"], it["fps"]
    res = fits.fit(it["phenomenon"], np.arange(T) / fps, tracks, scale=scale, diam={o: ruler_px[o] for o in objs}, fps=fps)
    q = {n: res["quantities"].get(n) for n in PRIMARY[it["phenomenon"]]} if res["status"] == "ok" else {}
    return {"status": res["status"], "reason": res.get("reason", ""), "quantities": q, "q_status": q_status(it, q, res),
            "scale_m_per_px": scale, "ruler_px": ruler_px, "r2": res.get("r2")}


def q_status(it, q, res):
    """per key quantity (D-127 add. 5 item 3): "ok", or "human_unmeasurable: <fit reason>" when the fit cannot produce it
    from the clicks (e.g. "rebound segment too short to fit", "apex not observed")."""
    why = res.get("reason") or res.get("status") or "not produced by the fit"
    return {n: "ok" if (q or {}).get(n) is not None else f"human_unmeasurable: {why}" for n in PRIMARY[it["phenomenon"]]}


def fit_item(it, rows):
    T = it["frames"]
    objs = [o["id"] for o in it["objects"]]
    tracks = {o: np.full((T, 2), np.nan) for o in objs}
    n_pts = collections.Counter()
    for r in rows:
        center = r.get("row_type") == "center" or (r.get("row_type") in (None, "") and r.get("top_px") in ("", None))
        if center and r["visible"] == "Y":
            tracks[r["object_id"]][int(r["frame"])] = (num(r["x_px"]), -num(r["y_px"]))
            n_pts[r["object_id"]] += 1
    dm = diameters_from_rows(rows)
    ruler, spread, flag = {}, {}, {}
    for o in objs:
        ruler[o], spread[o], flag[o] = ruler_of(dm.get(o, []))
    res = fit_tracks(it, tracks, ruler)
    res.update(n_points=dict(n_pts), n_diameters={o: len(dm.get(o, [])) for o in objs},
               ruler_spread={o: (None if s is None else round(s, 4)) for o, s in spread.items()},
               ruler_spread_flag=any(bool(f) for f in flag.values()))
    return res


def truth_of(it):
    return json.load(open(f"{PV}/data/physspec/v1/hidden/{it['split']}/{it['task_id']}.json"))["key_quantities"]


def rel_err(q, hk, phen):
    return {n: (None if (q or {}).get(n) is None or not hk[n] else abs(q[n] - hk[n]) / abs(hk[n])) for n in PRIMARY[phen]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--key", default=KEY)
    ap.add_argument("--truth", action="store_true")
    a = ap.parse_args()
    key = {r["item_code"]: r for r in map(json.loads, open(a.key))}
    by = collections.defaultdict(list)
    for r in read_rows(a.rows):
        by[(r["annotator_id"], r["item_code"])].append(r)
    out, within = [], []
    unknown = sorted({code for _, code in by if code not in key})
    if unknown:                                  # e.g. practice items (P05-P08) in the same export: not fitted here
        print(json.dumps({"skipped_codes_not_in_key": unknown}))
    for (ann, code), rows in sorted(by.items()):
        if code not in key:
            continue
        it = key[code]
        if any(r.get("item_status") != "done" for r in rows):
            out.append({"annotator_id": ann, "item_code": code, "status": "not_done"})
            continue
        res = {"annotator_id": ann, "item_code": code, "phenomenon": it["phenomenon"],
               "seconds_spent": num(rows[0].get("seconds_spent")), **fit_item(it, rows)}
        if a.truth and it["group"] == "A":
            hk = truth_of(it)
            err = rel_err(res.get("quantities"), hk, it["phenomenon"])
            res.update(truth=hk, rel_err=err)
            within += [e is not None and e <= 0.05 for e in err.values()]
        out.append(res)
    with open(a.out + ".tmp", "w") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False, default=float) + "\n")
    os.replace(a.out + ".tmp", a.out)
    print(json.dumps({"items": len(out), "fitted_ok": sum(r.get("status") == "ok" for r in out),
                      "ruler_spread_flagged": sum(bool(r.get("ruler_spread_flag")) for r in out),
                      "anchor_quantities": len(within), "anchor_within_5pct": sum(within)}))


if __name__ == "__main__":
    main()
