"""EXP-009 (D-093 / D-094) fps-parameter unit checks on CPU (needs pybullet + scipy: ~/venvs/srm_ctl311).
run: python -m tests.test_fps [--n_seeds 5] [--sigma 0.3]   (cwd = package root)

1. fits.nfr: identity at 16 fps; time-equivalent half-up rounding at 24 fps.
2. sim.simulate(fps=24, frames=121) key quantities == the 16 fps hidden references of the cal split (same physical
   trajectory sampled at k / 24): max relative difference <= 1e-4.
3. Same physical motion sampled natively at 16 fps (81 frames) and 24 fps (121 frames): each task's simulated object
   centres are projected with its camera (832x480), Gaussian centroid noise sigma px is added, and fits.fit runs at the
   clip's fps (scale = diameter_m / median projected diameter, as the measurer's ruler). Reported: G0/G1 rule
   (max rel err vs hidden reference <= 5 %) pass rates at 16 and 24, same-verdict share, and |q24 - q16| relative to
   the task tolerance. Pass: pass rates differ by <= 2 percentage points and the 24 fps rate >= 0.95 on the
   noise-free run (sigma 0).
4. gate.sample_index: default indices unchanged; fps=16 on 81 frames equals the default.

Checks 2 and 3 need the hidden reference tasks in data/physspec/v1/hidden/{cal,selpool}, which this package does not
include. Without them the script runs checks 1 and 4 only, prints which checks were skipped and exits with code 3.
"""
import argparse
import glob
import json
import math
import os
import sys

import numpy as np

from srm import fits, gate
from srm.camera import project, sphere_px_diameter
from srm.consts import PRIMARY
from srm.sim import default_roles, simulate
from srm.tolerance import scaled_err, within

DATA = os.path.join(os.path.dirname(__file__), "..", "data", "physspec", "v1", "hidden")


def tasks():
    out = sorted(glob.glob(os.path.join(DATA, "cal", "*.json")))
    out += sorted(glob.glob(os.path.join(DATA, "selpool", "C2-selpool-*.json")))[:40]
    out += sorted(glob.glob(os.path.join(DATA, "selpool", "C3-selpool-*.json")))[:40]
    return [json.load(open(p)) for p in out]


def px_tracks(h, sim, sigma, rng):
    sc = h["scene"]
    cam = sc["camera"]
    objs = {o["id"]: o for o in sc["objects"]}
    roles = default_roles(sc, h["phenomenon"])
    tr, dpx, dm = {}, {}, {}
    for r, oid in roles.items():
        P = np.asarray(sim["states"][oid]["pos"], float)
        uv, z = project(P, cam)
        rad = objs[oid]["size"]["radius"]
        d = sphere_px_diameter(P, rad, cam)
        t = np.c_[uv[:, 0], -uv[:, 1]] + (rng.normal(0, sigma, uv.shape) if sigma > 0 else 0.0)
        tr[r] = t
        dpx[r] = float(np.median(d))
        dm[r] = 2 * rad
    scale = float(np.mean([dm[r] / dpx[r] for r in roles]))
    return tr, scale, dpx


def run_synthetic(sigma, n_seeds):
    rows = []
    for h in tasks():
        phen = h["phenomenon"]
        s16 = simulate(h["scene"], phen)
        s24 = simulate(h["scene"], phen, fps=24, frames=121)
        for seed in range(n_seeds if sigma > 0 else 1):
            rng = np.random.default_rng(seed)
            row = {"task_id": h["task_id"], "phenomenon": phen, "seed": seed}
            for tag, sm, fps in (("16", s16, 16), ("24", s24, 24)):
                tr, scale, dpx = px_tracks(h, sm, sigma, rng)
                T = len(next(iter(tr.values())))
                res = fits.fit(phen, np.arange(T) / fps, tr, scale=scale, diam=dpx, fps=fps)
                q = {k: res["quantities"].get(k) for k in PRIMARY[phen]}
                ok = res["status"] == "ok" and all(v is not None for v in q.values())
                rel = max((abs(q[k] - h["key_quantities"][k]) / abs(h["key_quantities"][k]) if ok else math.inf)
                          for k in q)
                row[tag] = {"ok": ok, "pass": bool(ok and rel <= 0.05), "q": q, "r2": res["r2"]}
            both = row["16"]["ok"] and row["24"]["ok"]
            row["within"] = all(within(k, row["24"]["q"][k], row["16"]["q"][k]) for k in PRIMARY[phen]) if both else None
            row["diff"] = max(scaled_err(k, row["24"]["q"][k], row["16"]["q"][k]) for k in PRIMARY[phen]) if both else None
            rows.append(row)
    return rows


def summarise(rows):
    out = {}
    for ph in ["all"] + sorted({r["phenomenon"] for r in rows}):
        rr = rows if ph == "all" else [r for r in rows if r["phenomenon"] == ph]
        b = [r for r in rr if r["within"] is not None]
        out[ph] = {"n": len(rr), "pass16": round(np.mean([r["16"]["pass"] for r in rr]), 4),
                   "pass24": round(np.mean([r["24"]["pass"] for r in rr]), 4),
                   "same_verdict": round(np.mean([r["16"]["pass"] == r["24"]["pass"] for r in rr]), 4),
                   "q24_within_tol_of_q16": round(np.mean([r["within"] for r in b]), 4) if b else None,
                   "median_scaled_diff": round(float(np.median([r["diff"] for r in b])), 5) if b else None}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_seeds", type=int, default=5)
    ap.add_argument("--sigma", type=float, default=0.3)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    fails = []
    # 1
    assert all(fits.nfr(n, 16) == n for n in range(20)) and fits.nfr(12, 24) == 18 and fits.nfr(3, 24) == 5
    assert fits.nfr(1, 24) == 2 and fits.nfr(0, 24) == 0 and fits.nfr(8, 24.0) == 12
    # Checks 2 and 3 need the hidden reference tasks under DATA, which are not part of this package.
    # Without them both checks would compare nothing, so they are skipped and reported as skipped.
    n_tasks = len(tasks())
    skipped = [] if n_tasks else ["[2]", "[3]"]
    if skipped:
        print(f"SKIPPED (no hidden reference data under {os.path.normpath(DATA)}): checks [2] and [3] did not run")
    # 2
    worst = 0.0
    for h in (tasks()[:120] if not skipped else []):
        s24 = simulate(h["scene"], h["phenomenon"], fps=24, frames=121)
        for k, ref in h["key_quantities"].items():
            worst = max(worst, abs(s24["key_quantities"][k] - ref) / abs(ref))
    if not skipped:
        print(f"[2] sim fps=24 vs hidden 16 fps references ({min(n_tasks, 120)} tasks): max rel diff {worst:.2e}")
    if worst > 1e-4:
        fails.append("sim24")
    # 3
    res = {}
    for sigma, ns in (((0.0, 1), (a.sigma, a.n_seeds)) if not skipped else ()):
        rows = run_synthetic(sigma, ns)
        res[f"sigma_{sigma}"] = summarise(rows)
        s = res[f"sigma_{sigma}"]["all"]
        print(f"[3] sigma {sigma} px, {ns} seed(s), {s['n']} clip pairs: pass16 {s['pass16']} pass24 {s['pass24']} "
              f"same verdict {s['same_verdict']} q24 within tol of q16 {s['q24_within_tol_of_q16']}")
        for ph, v in res[f"sigma_{sigma}"].items():
            if ph != "all":
                print(f"      {ph:22s} {v}")
        if abs(s["pass16"] - s["pass24"]) > 0.02:
            fails.append(f"pass rate gap at sigma {sigma}")
        if sigma == 0.0 and s["pass24"] < 0.95:
            fails.append("noise-free 24 fps pass rate < 0.95")
    # 4
    d = gate.sample_index(81).tolist()
    assert d == np.linspace(0, 80, 16).round().astype(int).tolist() == gate.sample_index(81, fps=16).tolist()
    print(f"[4] gate default indices {d}; 24 fps / 121 frames {gate.sample_index(121, fps=24).tolist()}")
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)
    if fails:
        print("FAIL " + ", ".join(fails))
        sys.exit(1)
    if skipped:
        print("PARTIAL: checks [1] and [4] OK; SKIPPED (no hidden reference data): checks " + " and ".join(skipped))
        sys.exit(3)
    print("ALL OK")
    sys.exit(0)


if __name__ == "__main__":
    main()
