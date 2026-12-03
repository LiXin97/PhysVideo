"""ANNOT-E: simulated clicking on the 20 G1 anchors (D-127 add. 3: estimate the anchor QC pass rate of the ruler
protocols before any human data). Report only.
Truth clicks: the anchor's hidden program (data/physspec/v1/hidden/train/<task>.json "scene") is re-simulated
(srm.sim.simulate, the same simulator the Blender truth was rendered from) and projected with the scene camera
(srm.camera.project / sphere_px_diameter): per frame the true pixel centre and the true pixel diameter. Frames
0, 2, ..., 80; a centre is clicked only where the object's centre is inside the frame (else invisible). Checked against
the runner's own clicks on 3 anchors (tools/annot_e/selftest): see the printed projection check.
Protocols:
  v1  ruler = one vertical diameter on frame 0 (top + bottom click);
  v2  (D-127 add. 3) on 3 frames -- frame 0, the middle frame (40) and the clearest frame (proxy: the frame with the
      largest true diameter while fully inside the frame) -- a horizontal and a vertical diameter (2 clicks each);
      ruler = median of the 6 diameters, flag when (max - min) / median > 10%.
Click noise (research 2026-10-16): every ruler click off by 1 px along its axis (random sign; "sign"), or uniform in
[-1, 1] px ("unif"); centres + N(0, sigma^2) per coordinate, sigma in {0, 2}. 200 reps per setting, rng
default_rng(0). Pass = relative error to the hidden key quantity <= 5%; a quantity the fit cannot produce
(unmeasurable) counts as a fail.
Reference rows of D-127 add. 4 item 5 (appended AFTER the 9 original settings on the same rng stream, so the original
rows are bit-identical to the first version):
  v2_sign_s2_merged     merged truth = mean of the quantities derived from TWO independent noisy click sets (v2, sign,
                        sigma 2); a quantity missing in either set is missing in the merged value (qc.py --missing
                        strict, the default); "single_annotator" = the first set of each pair, same draws
  v2_sign_s1            centre sigma = 1 px
  v2_sign_s2_allframes  centres clicked on every frame 0..80 instead of 0, 2, ..., 80 (ruler unchanged)
"breakdown" (all settings): ruler-dependent (human_fit.RULER_Q) / ruler-free quantities x the five phenomena, each
cell = mean over its (anchor, quantity) cells of the pass rate, with n_cells.
Item codes are the batch codes (A01-A20, tools/annot_e/batch_order.py); anchor_meta carries item_code_v1.
--emit_rows DIR writes two synthetic annotators (S1 jsonl, S2 csv; v2 rows in the page's 19-column export format,
sign / sigma 2, rng default_rng(--emit_seed)) for testing human_fit.py / qc.py, and skips the simulation.
usage: python tools/annot_e/anchor_sim.py --out exp/results/ANNOT-E/anchor_sim.json
       python tools/annot_e/anchor_sim.py --emit_rows DIR"""
import argparse
import collections
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import human_fit as H  # noqa: E402
from srm import camera, sim  # noqa: E402

W, HGT = 832, 480
SCALE_Q = set(H.RULER_Q)                           # quantities that use the ruler
COLS = ["item_code", "clip_url", "phenomenon", "object_ids", "diameter_m", "frame", "object_id", "x_px", "y_px",
        "visible", "top_px", "bottom_px", "annotator_id", "seconds_spent", "item_status",
        "row_type", "ruler_frame", "ruler_axis", "ruler_end"]


def truth_tracks(it):
    h = json.load(open(f"{H.PV}/data/physspec/v1/hidden/{it['split']}/{it['task_id']}.json"))
    sc = h["scene"]
    out = sim.simulate(sc, h["phenomenon"])
    assert out["ok"], it["task_id"]
    cam = sc["camera"]
    tr = {}
    for o in it["objects"]:
        P = np.asarray(out["states"][o["id"]]["pos"], float)
        rad = next(x for x in sc["objects"] if x["id"] == o["id"])["size"]["radius"]
        uv, z = camera.project(P, cam)
        d = camera.sphere_px_diameter(P, rad, cam)
        inside = (z > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < HGT)
        full = inside & (uv[:, 0] - d / 2 >= 0) & (uv[:, 0] + d / 2 <= W) & (uv[:, 1] - d / 2 >= 0) & (uv[:, 1] + d / 2 <= HGT)
        tr[o["id"]] = {"uv": uv, "d": d, "inside": inside, "full": full}
    return tr


def noise_free(it, tr):
    """the 'truth' setting: true centres on frames 0, 2, ..., 80 where the centre is inside the frame, ruler = true
    diameter on frame 0 -> fit record. D-127 add. 5 item 1: an anchor is eligible only if every key quantity is produced."""
    tracks = {}
    for o in it["objects"]:
        t = tr[o["id"]]
        arr = np.full((it["frames"], 2), np.nan)
        for f in range(0, it["frames"], 2):
            if t["inside"][f]:
                arr[f] = (t["uv"][f][0], -t["uv"][f][1])
        tracks[o["id"]] = arr
    return H.fit_tracks(it, tracks, {o["id"]: float(tr[o["id"]]["d"][0]) for o in it["objects"]})


def eligible(it, tr):
    f_ = noise_free(it, tr)
    q = f_.get("quantities") or {}
    return f_["status"] == "ok" and all(q.get(n) is not None for n in H.PRIMARY[it["phenomenon"]]), f_


def clearest_of(t):
    full = np.where(t["full"][::2])[0] * 2
    return int(full[np.argmax(t["d"][full])]) if len(full) else 0


def simulate_once(it, tr, rng, proto, sigma, mode, stride=2):
    T = it["frames"]
    tracks, ruler, flag = {}, {}, False
    click = (lambda n: rng.choice([-1.0, 1.0], size=n)) if mode == "sign" else (lambda n: rng.uniform(-1, 1, size=n))
    for o in it["objects"]:
        t = tr[o["id"]]
        a = np.full((T, 2), np.nan)
        for f in range(0, T, stride):
            if t["inside"][f]:
                x, y = t["uv"][f] + (rng.normal(0, sigma, 2) if sigma else 0)
                a[f] = (x, -y)
        tracks[o["id"]] = a
        if proto == "v1":
            e = click(2)
            ruler[o["id"]] = t["d"][0] + e[1] - e[0]
        else:
            clearest = clearest_of(t)
            ds = []
            for f in (0, 40, clearest):
                if not t["inside"][f]:
                    continue
                e = click(4)
                ds += [t["d"][f] + e[1] - e[0], t["d"][f] + e[3] - e[2]]
            r, _, fl = H.ruler_of(ds)
            ruler[o["id"]], flag = r, flag or bool(fl)
    return H.fit_tracks(it, tracks, ruler), flag


def merge(fs):
    """mean of the derived quantities of several click sets; missing in any set -> missing (qc.py --missing strict)."""
    qs = [f.get("quantities") or {} for f in fs]
    out = {}
    for n in set().union(*qs):
        v = [q.get(n) for q in qs]
        out[n] = None if any(x is None for x in v) else float(np.mean(v))
    return {"quantities": out}


def cell(v):
    return {"share": round(float(np.mean(v)), 4), "n_cells": len(v)} if v else None


def breakdown(per_q, ph):
    """ruler / ruler_free / all x (all, five phenomena): mean pass rate over (anchor, quantity) cells."""
    cells = {k: float(np.mean(v)) for k, v in per_q.items()}
    out = {}
    for cls, keep in (("ruler", lambda n: n in SCALE_Q), ("ruler_free", lambda n: n not in SCALE_Q), ("all", lambda n: True)):
        c = {k: v for k, v in cells.items() if keep(k[1])}
        out[cls] = {"all": cell(list(c.values())), **{p: cell([v for (code, n), v in c.items() if ph[code] == p]) for p in H.PHENS}}
    return out


def emit_rows(key, trs, d, seed):
    """two synthetic annotators in the page's export format (v2 ruler, sign clicks, centre sigma 2, every other frame)."""
    rng = np.random.default_rng(seed)
    os.makedirs(d, exist_ok=True)
    for ann, ext in (("S1", "jsonl"), ("S2", "csv")):
        rows = []
        for it in key:
            T = it["frames"]
            base = {"item_code": it["item_code"], "clip_url": f"clips/{it['item_code']}.mp4", "phenomenon": it["phenomenon"],
                    "object_ids": ";".join(o["id"] for o in it["objects"]), "annotator_id": ann, "seconds_spent": 200,
                    "item_status": "done", "top_px": "", "bottom_px": ""}
            for o in it["objects"]:
                t = trs[it["item_code"]][o["id"]]
                for rf, f in (("first", 0), ("middle", 40), ("clearest", clearest_of(t))):
                    e = rng.choice([-1.0, 1.0], size=4)
                    (u, y), r = t["uv"][f], t["d"][f] / 2
                    pts = {("h", "a"): (u - r + e[0], y), ("h", "b"): (u + r + e[1], y),
                           ("v", "a"): (u, y - r + e[2]), ("v", "b"): (u, y + r + e[3])}
                    for (ax, en), (x_, y_) in pts.items():
                        vis = bool(t["inside"][f])
                        rows.append({**base, "diameter_m": o["diameter_m"], "frame": f, "object_id": o["id"],
                                     "x_px": round(float(x_), 1) if vis else "", "y_px": round(float(y_), 1) if vis else "",
                                     "visible": "Y" if vis else "N", "row_type": "ruler", "ruler_frame": rf,
                                     "ruler_axis": ax, "ruler_end": en})
            for f in range(0, T, 2):
                for o in it["objects"]:
                    t = trs[it["item_code"]][o["id"]]
                    vis = bool(t["inside"][f])
                    x_, y_ = t["uv"][f] + rng.normal(0, 2.0, 2)
                    rows.append({**base, "diameter_m": o["diameter_m"], "frame": f, "object_id": o["id"],
                                 "x_px": round(float(x_), 1) if vis else "", "y_px": round(float(y_), 1) if vis else "",
                                 "visible": "Y" if vis else "N", "row_type": "center", "ruler_frame": "", "ruler_axis": "",
                                 "ruler_end": ""})
        p = f"{d}/annotE_{ann}_sim.{ext}"
        with open(p, "w", encoding="utf-8", newline="") as f:
            if ext == "jsonl":
                f.writelines(json.dumps({c: r[c] for c in COLS}) + "\n" for r in rows)
            else:
                w = csv.DictWriter(f, fieldnames=COLS)
                w.writeheader()
                w.writerows(rows)
        print(json.dumps({"annotator": ann, "rows": len(rows), "file": p}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--emit_rows")
    ap.add_argument("--emit_seed", type=int, default=1)
    a = ap.parse_args()
    key = [r for r in map(json.loads, open(H.KEY)) if r["group"] == "A"]
    trs = {it["item_code"]: truth_tracks(it) for it in key}
    if a.emit_rows:
        emit_rows(key, trs, a.emit_rows, a.emit_seed)
        return
    v1 = {it.get("item_code_v1", it["item_code"]): it["item_code"] for it in key}    # selftest rows carry v1 codes

    # projection check against the runner's own clicks (tools/annot_e/selftest)
    sel = H.read_rows([f"{H.PV}/exp/results/ANNOT-E/selftest/selftest_rows.jsonl"])
    chk = {}
    for code in sorted({r["item_code"] for r in sel}):
        t = trs[v1[code]]["ball1"]
        dd = [np.hypot(float(r["x_px"]) - t["uv"][int(r["frame"])][0], float(r["y_px"]) - t["uv"][int(r["frame"])][1])
              for r in sel if r["item_code"] == code and r.get("top_px") in ("", None) and r["visible"] == "Y"]
        rr = [r for r in sel if r["item_code"] == code and r.get("top_px") not in ("", None)][0]
        chk[v1[code]] = {"item_code_v1": code, "centre_px_median_dist": round(float(np.median(dd)), 2), "centre_px_max_dist": round(float(np.max(dd)), 2),
                     "ruler_clicked_px": round(float(rr["bottom_px"]) - float(rr["top_px"]), 2),
                     "ruler_true_px_frame0": round(float(t["d"][0]), 2)}
    print("projection check", json.dumps(chk))

    rng = np.random.default_rng(0)
    res = {"projection_check": chk, "settings": {}, "anchors": {}, "breakdown": {}}
    ph = {it["item_code"]: it["phenomenon"] for it in key}
    settings = [("truth", "v1", 0.0, "none", 2, 1)] + [(f"{p}_{m}_s{int(s)}", p, s, m, 2, 1) for p in ("v1", "v2")
                                                       for m in ("sign", "unif") for s in (0.0, 2.0)]
    # D-127 add. 4 item 5 reference rows, appended after the original settings (same stream; originals unchanged)
    settings += [("v2_sign_s2_merged", "v2", 2.0, "sign", 2, 2), ("v2_sign_s1", "v2", 1.0, "sign", 2, 1),
                 ("v2_sign_s2_allframes", "v2", 2.0, "sign", 1, 1)]
    for name, proto, sigma, mode, stride, n_sets in settings:
        per_q = collections.defaultdict(list)          # (code, quantity) -> pass list
        per_q1 = collections.defaultdict(list)         # merged settings: the first click set alone
        flags = []
        for it in key:
            reps = 1 if mode == "none" else a.reps
            hk = H.truth_of(it)
            for _ in range(reps):
                if mode == "none":
                    f_, fl = noise_free(it, trs[it["item_code"]]), False
                elif n_sets == 1:
                    f_, fl = simulate_once(it, trs[it["item_code"]], rng, proto, sigma, mode, stride)
                else:
                    sets = [simulate_once(it, trs[it["item_code"]], rng, proto, sigma, mode, stride) for _ in range(n_sets)]
                    f_, fl = merge([x[0] for x in sets]), sets[0][1]
                    for n, e in H.rel_err(sets[0][0].get("quantities"), hk, it["phenomenon"]).items():
                        per_q1[(it["item_code"], n)].append(e is not None and e <= 0.05)
                flags.append(fl)
                for n, e in H.rel_err(f_.get("quantities"), hk, it["phenomenon"]).items():
                    per_q[(it["item_code"], n)].append(e is not None and e <= 0.05)
        anchors = {}
        for (code, n), v in per_q.items():
            anchors.setdefault(code, {})[n] = round(float(np.mean(v)), 3)
        allv = [np.mean(v) for v in per_q.values()]
        scale_v = {p: [np.mean(v) for (c, n), v in per_q.items() if n in SCALE_Q and ph[c] == p] for p in ("freefall", "collision")}
        other = [np.mean(v) for (c, n), v in per_q.items() if n not in SCALE_Q]
        res["settings"][name] = {
            "share_within_5pct_all_anchor_quantities": round(float(np.mean(allv)), 4),
            "share_within_5pct_ruler_quantities": {p: round(float(np.mean(v)), 4) for p, v in scale_v.items()},
            "share_within_5pct_other_quantities": round(float(np.mean(other)), 4),
            "ruler_spread_flag_rate": round(float(np.mean(flags)), 4)}
        res["anchors"][name] = anchors
        res["breakdown"][name] = breakdown(per_q, ph)
        if per_q1:
            res["breakdown"][name]["single_annotator"] = breakdown(per_q1, ph)
        print(name, json.dumps(res["settings"][name]))
    res["anchor_meta"] = {it["item_code"]: {"item_code_v1": it.get("item_code_v1"), "task_id": it["task_id"],
                                            "phenomenon": it["phenomenon"],
                                            "true_diameter_px_frame0": {o["id"]: round(float(trs[it["item_code"]][o["id"]]["d"][0]), 1)
                                                                        for o in it["objects"]}} for it in key}
    with open(a.out + ".tmp", "w") as f:
        json.dump(res, f, indent=1)
    os.replace(a.out + ".tmp", a.out)


if __name__ == "__main__":
    main()
