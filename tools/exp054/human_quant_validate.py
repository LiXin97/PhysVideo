"""EXP-054 section 6: anchor validation of tools/exp054/human_quant.py (the independent human-readout quantities).
Truth clicks come from tools/annot_e/anchor_sim.py (re-simulated hidden programs of the 20 G1 anchors A01-A21 without A11,
projected with the scene camera: per-frame true pixel centre and diameter). Noise = anchor_sim's 'v2' protocol with the
research 2026-10-16 settings, not tuned: ruler = 3 frames (0, 40, clearest) x (horizontal + vertical) diameters, every ruler
click off by 1 px along its axis with random sign, ruler px = median; centres + N(0, 2^2 px) per coordinate on frames
0, 2, ..., 80; default_rng(0) per setting, 200 reps. Pass = |q - hidden key| / |key| <= 5 % (the 90 % line of spec section 6);
also reported: within the consts tolerance (10 % rel, bounce_height_ratio 0.06 abs). A (anchor, quantity) cell = its pass rate
over reps; a share = mean over cells (anchor_sim.py's definition). Settings: noise_free (exact centres, true diameter),
v2_sign_s2 (one annotator), v2_sign_s2_merged (mean of two independent click sets; a quantity missing in either set is
missing, "single_annotator" = the first set). Each click set is also fed to srm/fits.py through human_fit (the
existing protocol) to report (a) its pass share on the same clicks and (b) how often the two implementations differ by > 2 %
(annotation task E: "independent simple fit vs fits.py, > 2 % listed separately").
Compound anchors A22-A26 (EXP-002/c3val Blender truth, collision_projectile, key = collision quantities) are reported apart
from the 90 % line. human_quant is imported BEFORE anchor_sim (which imports fits); a `python -I` subprocess checks that
human_quant alone loads none of the forbidden modules.
Click protocols (2026-10-26 follow-up): "baseline_stride2" = centres on frames 0, 2, ..., 80 only (the
numbers of the first version); "dense_events" (the main result) = every frame within +-5 frames of each event, every 2nd
frame elsewhere. Events come from the true simulated trajectory (srm.sim contact events, frame > 0): freefall = the
landing (first ground contact); projectile = the landing (first ground contact after launch); bounce = every ground contact;
collision / collision_projectile = the ball1-ball2 contact; pendulum = none. Ruler clicks are unchanged.
usage: python tools/exp054/human_quant_validate.py [--reps 200] [--out exp/results/EXP-054/human_quant_validation.json]"""
import argparse
import collections
import json
import os
import subprocess
import sys

import numpy as np

PV = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, f"{PV}")
sys.path.insert(0, f"{PV}/tools/exp054")
import human_quant as HQ  # noqa: E402  must come first (asserts fits is not loaded)

sys.path.insert(0, f"{PV}/tools/annot_e")
import anchor_sim as AS  # noqa: E402  (imports fits via human_fit: used only for click generation and the cross-check)
from srm.consts import PRIMARY  # noqa: E402
from srm.tolerance import within  # noqa: E402

H = AS.H
FORBIDDEN = ("srm.fits", "srm.measure", "srm.measure_ind", "srm.measure_alt")
PHENS = H.PHENS
COMPOUND_KEY = f"{PV}/exp/results/ANNOT-E2/key.jsonl"


def clean_import_selftest():
    code = (f"import sys; sys.path.insert(0, {PV + ''!r}); sys.path.insert(0, {PV + '/tools/exp054'!r}); import human_quant; "
            f"bad = [m for m in {FORBIDDEN!r} + ('scipy',) if m in sys.modules]; "
            f"assert not any(m.startswith('human_fit') for m in sys.modules); print(sorted(bad))")
    r = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True)
    bad = r.stdout.strip()
    return {"returncode": r.returncode, "forbidden_loaded": bad, "stderr": r.stderr[-300:], "pass": r.returncode == 0 and bad == "[]"}


def robustness_selftest():
    """odd inputs must give None + a reason, never an exception."""
    nan = np.full((81, 2), np.nan)
    few = nan.copy()
    few[:6:2] = [[100, 50], [101, 49], [102, 47]]
    ok_ruler = ({"ball1": 40.0, "ball2": 40.0, "bob": 40.0}, {"ball1": 0.4, "ball2": 0.4, "bob": 0.4})
    cases = {}
    for ph in ("freefall", "projectile", "bounce", "pendulum", "collision", "projectile_bounce", "collision_projectile", "ramp_box"):
        for name, trk in (("all_nan", {"ball1": nan, "ball2": nan, "bob": nan}), ("three_clicks", {"ball1": few, "ball2": few, "bob": few}),
                          ("missing_track", {}), ("bad_shape", {"ball1": np.zeros(5), "ball2": np.zeros(5), "bob": np.zeros(5)})):
            r = HQ.quantities(ph, trk, (81, 16), *ok_ruler)
            cases[f"{ph}/{name}"] = all(v is None for v in r["quantities"].values()) and all(s.startswith("human_unmeasurable") for s in r["q_status"].values())
        r = HQ.quantities(ph, {"ball1": few, "ball2": few, "bob": few}, (81, 16), {}, {})
        cases[f"{ph}/no_ruler"] = all(s.startswith("human_unmeasurable") for s in r["q_status"].values())
    return {"all_ok": all(cases.values()), "failed": [k for k, v in cases.items() if not v]}


# --------------------------------------------------------------------------------------------------------- click sets
def load_items():
    key = [r for r in map(json.loads, open(H.KEY)) if r["group"] == "A"]
    comp = []
    for r in map(json.loads, open(COMPOUND_KEY)):
        if r["group"] != "anchor_compound":
            continue
        vis = json.load(open(f"{PV}/data/physspec/v1/visible/{r['task_id'].split('-')[1]}/{r['task_id']}.json"))
        comp.append({"item_code": r["item_code"], "group": "anchor_compound", "task_id": r["task_id"], "split": r["task_id"].split("-")[1],
                     "phenomenon": r["phenomenon"], "frames": vis["render"]["frames"], "fps": vis["render"]["fps"],
                     "objects": [{"id": o["id"], "diameter_m": o["diameter_m"]} for o in vis["objects"]]})
    return key, comp


def event_frames(it):
    """true event frames of the clip from the simulator's contact events (frame > 0: contacts at frame 0 are resting contacts)."""
    from srm import sim
    h = json.load(open(f"{H.PV}/data/physspec/v1/hidden/{it['split']}/{it['task_id']}.json"))
    ev = [e for e in sim.simulate(h["scene"], h["phenomenon"])["events"] if e["type"] == "contact" and e["frame"] > 0]
    ph = it["phenomenon"]
    ground = sorted({e["frame"] for e in ev if "ground" in e["pair"] and "ball1" in e["pair"]})
    if ph == "freefall" or ph == "projectile":
        return ground[:1]
    if ph == "bounce":
        return ground
    if ph in ("collision", "collision_projectile"):
        return sorted({e["frame"] for e in ev if sorted(e["pair"]) == ["ball1", "ball2"]})
    return []


COLL_HW = 5      # half-width (frames) of the dense window around collision events; --coll_hw (10-26 trial: 10)


def click_frames(it, events, protocol):
    T = it["frames"]
    fr = set(range(0, T, 2))
    hw = COLL_HW if it["phenomenon"] in ("collision", "collision_projectile") else 5
    if protocol == "dense_events":
        for e in events:
            fr |= set(range(max(0, e - hw), min(T, e + hw + 1)))
    return sorted(fr)


def noise_free_set(it, tr, frames):
    tracks = {}
    for o in it["objects"]:
        t = tr[o["id"]]
        a = np.full((it["frames"], 2), np.nan)
        for f in frames:
            if t["inside"][f]:
                a[f] = (t["uv"][f][0], -t["uv"][f][1])
        tracks[o["id"]] = a
    return tracks, {o["id"]: float(tr[o["id"]]["d"][0]) for o in it["objects"]}


def noisy_set(it, tr, rng, frames, sigma=2.0):
    """anchor_sim.simulate_once, protocol v2 / mode 'sign' / stride 2, ruler = human_quant.ruler_px of the 6 diameters."""
    tracks, diam = {}, {}
    for o in it["objects"]:
        t = tr[o["id"]]
        a = np.full((it["frames"], 2), np.nan)
        for f in frames:
            if t["inside"][f]:
                x, y = t["uv"][f] + rng.normal(0, sigma, 2)
                a[f] = (x, -y)
        tracks[o["id"]] = a
        ds = []
        for f in (0, 40, AS.clearest_of(t)):
            if not t["inside"][f]:
                continue
            e = rng.choice([-1.0, 1.0], size=4)
            ds += [t["d"][f] + e[1] - e[0], t["d"][f] + e[3] - e[2]]
        diam[o["id"]] = HQ.ruler_px(ds)
    return tracks, diam


def read_both(it, tracks, diam):
    """(human_quant result, fits.py result through human_fit) on the same clicks."""
    dm = {o["id"]: o["diameter_m"] for o in it["objects"]}
    mine = HQ.quantities(it["phenomenon"], tracks, (it["frames"], it["fps"]), diam, dm)
    ref = H.fit_tracks(it, tracks, diam)
    return mine, ref


def merge(qs, names):
    return {n: (None if any(q.get(n) is None for q in qs) else float(np.mean([q[n] for q in qs]))) for n in names}


# ------------------------------------------------------------------------------------------------------------ scoring
def rel(q, ref):
    return None if q is None or not ref else abs(q - ref) / abs(ref)


def cell_mean(v):
    return float(np.mean(v))


def share(cells):
    return {"share": round(float(np.mean(list(cells.values()))), 4), "n_cells": len(cells),
            "frac_cells_ge90": round(float(np.mean([c >= 0.9 for c in cells.values()])), 4)} if cells else None


def breakdown(cells, ph):
    """cells {(code, q): value in [0, 1]} -> {ruler / ruler_free / all: {all, five phenomena}} of share (mean over cells)."""
    out = {}
    for cls, keep in (("ruler", lambda n: n in HQ.RULER_Q), ("ruler_free", lambda n: n not in HQ.RULER_Q), ("all", lambda n: True)):
        c = {k: v for k, v in cells.items() if keep(k[1])}
        out[cls] = {"all": share(c), **{p: share({k: v for k, v in c.items() if ph[k[0]] == p}) for p in PHENS if p in set(ph.values())}}
    return out


class Acc:
    """per (code, quantity) lists over reps."""

    def __init__(self):
        self.d = collections.defaultdict(lambda: collections.defaultdict(list))
        self.reasons = collections.defaultdict(collections.Counter)
        self.internal = 0

    def add(self, it, mine_q, mine_stat, ref_q, truth):
        ph = it["phenomenon"]
        for n in PRIMARY[ph]:
            m, r, tr = mine_q.get(n), ref_q.get(n), truth[n]
            e = rel(m, tr)
            c = self.d[(it["item_code"], n)]
            c["p5"].append(e is not None and e <= 0.05)
            c["tol"].append(m is not None and within(n, m, tr))
            c["fp5"].append(rel(r, tr) is not None and rel(r, tr) <= 0.05)
            c["unm"].append(m is None)
            c["diff2"].append((m is None) != (r is None) or (m is not None and rel(m, r) is not None and rel(m, r) > 0.02))
            if e is not None:
                c["err"].append(e)
            st = (mine_stat or {}).get(n, "ok")
            if st != "ok":
                self.reasons[(ph, n)][st] += 1
            if "internal" in st:
                self.internal += 1

    def summary(self, ph):
        out = {}
        for key in ("p5", "tol", "fp5", "unm", "diff2"):
            cells = {k: cell_mean(v[key]) for k, v in self.d.items()}
            out[{"p5": "pass_5pct_human_quant", "tol": "pass_within_consts_tolerance", "fp5": "pass_5pct_fits_py_same_clicks",
                 "unm": "unmeasurable_rate", "diff2": "differs_from_fits_py_gt2pct"}[key]] = breakdown(cells, ph)
        out["per_quantity"] = {}
        for n in sorted({k[1] for k in self.d}):
            ks = [k for k in self.d if k[1] == n]
            out["per_quantity"][n] = {"pass_5pct": round(float(np.mean([cell_mean(self.d[k]["p5"]) for k in ks])), 4),
                                      "pass_tol": round(float(np.mean([cell_mean(self.d[k]["tol"]) for k in ks])), 4),
                                      "unmeasurable": round(float(np.mean([cell_mean(self.d[k]["unm"]) for k in ks])), 4), "n_anchors": len(ks)}
        out["cells"] = {f"{c}/{n}": {"phenomenon": ph[c], "pass_5pct": round(cell_mean(v["p5"]), 3), "pass_tol": round(cell_mean(v["tol"]), 3),
                                     "fits_py_pass_5pct": round(cell_mean(v["fp5"]), 3), "unmeasurable": round(cell_mean(v["unm"]), 3),
                                     "median_rel_err": (round(float(np.median(v["err"])), 4) if v["err"] else None)}
                        for (c, n), v in sorted(self.d.items())}
        out["unmeasurable_reasons"] = {f"{p}/{n}": dict(c) for (p, n), c in sorted(self.reasons.items())}
        out["internal_errors"] = self.internal
        return out


def run_setting(name, items, trs, reps, n_sets, protocol, evs):
    rng = np.random.default_rng(0)
    acc, acc1 = Acc(), Acc()
    for it in items:
        tr, truth = trs[it["item_code"]], H.truth_of(it)
        frames = click_frames(it, evs[it["item_code"]], protocol)
        for _ in range(1 if name == "noise_free" else reps):
            if name == "noise_free":
                sets = [noise_free_set(it, tr, frames)]
            else:
                sets = [noisy_set(it, tr, rng, frames) for _ in range(n_sets)]
            res = [read_both(it, *s) for s in sets]
            names = PRIMARY[it["phenomenon"]]
            mq = merge([r[0]["quantities"] for r in res], names) if n_sets > 1 else res[0][0]["quantities"]
            ms = res[0][0]["q_status"] if n_sets == 1 else {n: ("ok" if mq[n] is not None else "missing in one set") for n in names}
            rq = merge([r[1].get("quantities") or {} for r in res], names) if n_sets > 1 else (res[0][1].get("quantities") or {})
            acc.add(it, mq, ms, rq, truth)
            if n_sets > 1:
                acc1.add(it, res[0][0]["quantities"], res[0][0]["q_status"], res[0][1].get("quantities") or {}, truth)
    ph = {it["item_code"]: it["phenomenon"] for it in items}
    out = acc.summary(ph)
    if n_sets > 1:
        out["single_annotator"] = {k: v for k, v in acc1.summary(ph).items() if k not in ("cells",)}
    return out


def headline(s, key="pass_5pct_human_quant"):
    b = s[key]
    f = lambda c, p: None if b[c].get(p) is None else b[c][p]["share"]  # noqa: E731
    return {"overall": f("all", "all"), "ruler_dependent": f("ruler", "all"), "ruler_free": f("ruler_free", "all"),
            **{p: f("all", p) for p in PHENS if b["all"].get(p) is not None}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--out", default=f"{PV}/exp/results/EXP-054/human_quant_validation.json")
    ap.add_argument("--coll_hw", type=int, default=5)
    ap.add_argument("--only_dense", action="store_true")
    a = ap.parse_args()
    global COLL_HW
    COLL_HW = a.coll_hw
    key, comp = load_items()
    res = {"meta": {"reps": a.reps, "rng": "numpy default_rng(0) per setting", "protocol": "anchor_sim v2 / sign / sigma 2",
                    "click_protocols": {"dense_events": "every frame within +-5 of each true event, every 2nd frame elsewhere (main)",
                                        "baseline_stride2": "frames 0, 2, ..., 80 only"},
                    "pass_rule": "|q - hidden key| / |key| <= 5 %", "line": 0.90, "n_anchors": len(key), "n_compound": len(comp),
                    "anchors": [k["item_code"] for k in key], "compound": [c["item_code"] for c in comp]},
           "selftest_clean_import": clean_import_selftest(), "selftest_robustness": robustness_selftest(),
           "settings": {}, "compound": {}, "baseline_stride2": {"settings": {}, "compound": {}}}
    print("clean import", json.dumps(res["selftest_clean_import"]), "robustness", json.dumps(res["selftest_robustness"]))
    trs = {it["item_code"]: AS.truth_tracks(it) for it in key + comp}
    evs = {it["item_code"]: event_frames(it) for it in key + comp}
    res["meta"]["event_frames"] = {k: v for k, v in evs.items()}
    for protocol, stores in (("dense_events", (res["settings"], res["compound"])),
                             ("baseline_stride2", (res["baseline_stride2"]["settings"], res["baseline_stride2"]["compound"]))):
        if a.only_dense and protocol != "dense_events":
            continue
        for group, items, store in (("G1 anchors", key, stores[0]), ("compound A22-A26", comp, stores[1])):
            for name, n_sets in (("noise_free", 1), ("v2_sign_s2", 1), ("v2_sign_s2_merged", 2)):
                s = run_setting(name, items, trs, a.reps, n_sets, protocol, evs)
                store[name] = s
                print(protocol, group, name, "pass5", json.dumps(headline(s)), "| within_tol", json.dumps(headline(s, "pass_within_consts_tolerance")),
                      "| fits.py same clicks", json.dumps(headline(s, "pass_5pct_fits_py_same_clicks")), "| internal", s["internal_errors"], flush=True)
    m = res["settings"]["v2_sign_s2_merged"]
    res["verdict"] = {"protocol": "dense_events", "merged_overall_pass_5pct": headline(m)["overall"], "line": 0.90,
                      "met": headline(m)["overall"] >= 0.90,
                      "merged_per_phenomenon": headline(m), "single_per_phenomenon": headline(res["settings"]["v2_sign_s2"]),
                      "merged_per_quantity": {n: v["pass_5pct"] for n, v in m["per_quantity"].items()},
                      "classes_below_90_merged": [p for p, v in headline(m).items() if v is not None and v < 0.90],
                      "cells_below_90_merged": {k: v["pass_5pct"] for k, v in m["cells"].items() if v["pass_5pct"] < 0.9},
                      "baseline_stride2_merged_overall": headline(res["baseline_stride2"]["settings"]["v2_sign_s2_merged"])["overall"] if res["baseline_stride2"]["settings"] else None,
                      "coll_hw": a.coll_hw,
                      "internal_errors_total": sum(s["internal_errors"] for g in (res["settings"], res["compound"]) for s in g.values())}
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out + ".tmp", "w") as f:
        json.dump(res, f, indent=1)
    os.replace(a.out + ".tmp", a.out)
    print("verdict", json.dumps(res["verdict"]))


if __name__ == "__main__":
    main()
