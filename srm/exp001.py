"""EXP-001 (G0 gate) helpers: task lists, job files, calibration, readouts. Readout rules follow
exp/queue/EXP-001.md exactly; nothing here is tuned on G1/G2 results.

Subcommands (all paths explicit; each writes one output file atomically):
  lists       --data D --out DIR                      D/G1/G2 from train-pool ids 0-39/40-99/100-159 per class; G1sel = selpool
  wan_jobs    --list L --assets A --out J [--steps 20] [--tag base] [--guidance 6.0]
  items       --list L --videos V --suffix _rgb.mp4 --data D --out I [--prefix '']
  calibrate   --meas M... --list L --data D --out CFG  rule fixed below (R² floors from D only)
  g1          --meas M... --list L --data D --out R    G0 criterion 1 (+ per-class)
  drift       --meas M... --gate G... --list L --data D --out R   G0 criterion 2
  g3_jobs     --drift R --meas M... --assets A --g2videos V --data D --out J
  g3          --meas M... --gate G... --jobs J --data D --out R    G0 criterion 3
"""
import argparse
import glob
import hashlib
import json
import os

import numpy as np

from .camera import project
from .consts import PRIMARY, TOLERANCE

PHEN = ["freefall", "projectile", "bounce", "pendulum", "collision"]
CODE = {"freefall": "P1", "projectile": "P2", "bounce": "P3", "pendulum": "P4", "collision": "P5"}
ROLES = {"freefall": ["ball1"], "projectile": ["ball1"], "bounce": ["ball1"], "pendulum": ["bob"],
         "collision": ["ball1", "ball2"]}


def wjson(path, obj):
    with open(path + ".tmp", "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(path + ".tmp", path)


def wlines(path, rows):
    with open(path + ".tmp", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    os.replace(path + ".tmp", path)


def hidden(data, tid):
    split = tid.split("-")[1]
    return json.load(open(os.path.join(data, "hidden", split, tid + ".json")))


def visible_path(data, tid):
    return os.path.join(data, "visible", tid.split("-")[1], tid + ".json")


def seed_of(tid, offset=0):
    return int(hashlib.sha1(tid.encode()).hexdigest()[:8], 16) % (2 ** 31) + offset


def read_jsonl(paths):
    rows = {}
    for p in paths:
        for fp in glob.glob(p):
            for l in open(fp):
                if l.strip():
                    r = json.loads(l)
                    rows[r["video_id"]] = r
    return rows


def rel_err(q, measured, ref):
    if measured is None:
        return float("inf")
    return abs(measured - ref) / abs(ref)


def within_tol(q, measured, ref):
    kind, tol = TOLERANCE[q]
    if measured is None:
        return False
    return (abs(measured - ref) <= tol) if kind == "abs" else (abs(measured - ref) / abs(ref) <= tol)


def boot_ci(x, n=10000, seed=0):
    x = np.asarray(x, float)
    if len(x) == 0:
        return [float("nan")] * 2
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


# ------------------------------------------------------------------------------------------------- lists
def cmd_lists(a):
    os.makedirs(a.out, exist_ok=True)
    out = {}
    for name, lo, hi in (("D", 0, 40), ("G1", 40, 100), ("G2", 100, 160)):
        out[name] = [f"{CODE[p]}-train-{i:04d}" for p in PHEN for i in range(lo, hi)]
    out["G1sel"] = [f"{CODE[p]}-selpool-{i:04d}" for p in PHEN for i in range(20)]
    for k, v in out.items():
        with open(os.path.join(a.out, f"{k}.txt"), "w") as f:
            f.write("\n".join(v) + "\n")
    print({k: len(v) for k, v in out.items()})


def ids(path):
    return [l.strip() for l in open(path) if l.strip()]


# ------------------------------------------------------------------------------------------------- jobs
def cmd_wan_jobs(a):
    rows = []
    for tid in ids(a.list):
        h = hidden(a.data, tid)
        rows.append({"job_id": f"{tid}__{a.tag}", "task_id": tid, "prompt": h["scene"]["prompt"], "seed": seed_of(tid),
                     "steps": a.steps, "guidance": a.guidance, "channel": "depth",
                     "control_video": os.path.join(a.assets, f"{tid}_depth.mp4"), "strength": 1.0, "step_window": [0, 1]})
    wlines(a.out, rows)
    print(len(rows), "jobs")


def cmd_items(a):
    rows = []
    for tid in ids(a.list):
        vid = f"{a.prefix}{tid}{a.suffix}"
        rows.append({"video_id": os.path.splitext(vid)[0], "path": os.path.join(a.videos, vid),
                     "task": visible_path(a.data, tid)})
    wlines(a.out, rows)
    print(len(rows), "items")


# ------------------------------------------------------------------------------------------------- readouts
def per_clip(meas, tid, data):
    """errors of every primary quantity of one measured clip against the hidden reference (simulated value)"""
    h = hidden(data, tid)
    ph = h["phenomenon"]
    rec = {"task_id": tid, "phenomenon": ph, "measured": {}, "ref": {}, "rel_err": {}, "status": "ok", "reason": ""}
    if meas is None or "error" in meas:
        rec["status"], rec["reason"] = "error", (meas or {}).get("error", "missing")
    for q in PRIMARY[ph]:
        ref = h["key_quantities"][q]
        mq = (meas or {}).get("quantities", {}).get(q, {})
        val = mq.get("value") if mq.get("status") == "ok" else None
        if mq.get("status") != "ok" and rec["status"] == "ok":
            rec["status"], rec["reason"] = "unmeasurable", mq.get("reason", "")
        rec["measured"][q], rec["ref"][q] = val, ref
        rec["rel_err"][q] = rel_err(q, val, ref)
        rec.setdefault("in_tol", {})[q] = within_tol(q, val, ref)
    rec["max_rel_err"] = max(rec["rel_err"].values())
    rec["confidence"] = min([(meas or {}).get("quantities", {}).get(q, {}).get("confidence", 0) or 0 for q in PRIMARY[ph]])
    rec["checks"] = (meas or {}).get("checks", {})
    rec["measure_version"] = (meas or {}).get("measure_version")
    return rec


def cmd_calibrate(a):
    """Pre-registered rule (written before D is measured, 2026-10-10, implementation side):
    - camera 2 px/frame, coverage 0.8, ruler CV 0.15 stay as in PLAN §3 (not tuned);
    - per-phenomenon R² floor = min(default floor, 2nd percentile of fit R² over D clips whose max relative error <= 5%),
      so that the floor never rejects more than ~2% of accurately measured truth clips;
    - DINO thresholds / prominence are only changed if detection fails on D (recorded in the cfg 'notes')."""
    from . import measure as M
    rows = read_jsonl(a.meas)
    tids = ids(a.list)
    recs = [per_clip(rows.get(f"{t}_rgb"), t, a.data) for t in tids]
    th = json.loads(json.dumps(M.THRESH))
    if a.px_offset is not None:
        th["px_offset"] = a.px_offset
    notes = []
    for ph in PHEN:
        good = [rows[f"{r['task_id']}_rgb"]["checks"].get("fit_r2") for r in recs
                if r["phenomenon"] == ph and r["status"] == "ok" and r["max_rel_err"] <= 0.05]
        good = [g for g in good if g is not None]
        if good:
            p2 = float(np.percentile(good, 2))
            new = min(th["r2"][ph], round(p2 - 1e-4, 4))
            if new != th["r2"][ph]:
                notes.append(f"r2[{ph}] {th['r2'][ph]} -> {new} (2nd pct of {len(good)} accurate D clips = {p2:.4f})")
            th["r2"][ph] = new
    stats = {ph: {"n": sum(r["phenomenon"] == ph for r in recs),
                  "le5": float(np.mean([r["max_rel_err"] <= 0.05 for r in recs if r["phenomenon"] == ph])),
                  "unmeasurable": int(sum(r["status"] != "ok" for r in recs if r["phenomenon"] == ph))} for ph in PHEN}
    wjson(a.out, {"version": a.version, "thresh": th, "notes": notes, "calibrated_on": "EXP-001 D (train ids 0-39/class)",
                  "D_stats_before_freeze": stats})
    print(json.dumps({"notes": notes, "D": stats}, indent=1))


def cmd_offset(a):
    """Pre-registered rule (D-015 B1, written before the r3 D set is measured): px_offset = median over every tracked
    object of every D clip measured with px_offset 0 of (measured median equivalent diameter - rendered-silhouette
    median equivalent diameter, from <assets>/<tid>_seg.npz via tools gt_diam.json). Clips without a measured diameter
    (detection failure) are skipped and counted."""
    rows = read_jsonl(a.meas)
    gt = json.load(open(a.gt_diam))
    diffs, skipped = [], 0
    for t in ids(a.list):
        r = rows.get(f"{t}_rgb") or {}
        dp = (r.get("checks") or {}).get("diam_px")
        if not dp:
            skipped += 1
            continue
        for role, v in dp.items():
            g = gt.get(t, {}).get(role)
            if g is not None and v == v:
                diffs.append(v - g)
    d = np.array(diffs)
    res = {"px_offset": round(float(np.median(d)), 3), "n_objects": len(d), "clips_skipped": skipped,
           "p10": round(float(np.percentile(d, 10)), 3), "p90": round(float(np.percentile(d, 90)), 3)}
    wjson(a.out, res)
    print(json.dumps(res))


def cmd_g1(a):
    rows = read_jsonl(a.meas)
    recs = [per_clip(rows.get(f"{t}_rgb"), t, a.data) for t in ids(a.list)]
    wlines(a.out + ".clips.jsonl", recs)
    ok = [r["max_rel_err"] <= 0.05 for r in recs]
    res = {"n": len(recs), "le5_rate": float(np.mean(ok)), "ci95": boot_ci(ok), "pass_rule": ">=0.90",
           "per_class": {}, "unmeasurable": int(sum(r["status"] != "ok" for r in recs))}
    for ph in PHEN:
        o = [r["max_rel_err"] <= 0.05 for r in recs if r["phenomenon"] == ph]
        res["per_class"][ph] = {"n": len(o), "le5_rate": float(np.mean(o)), "ci95": boot_ci(o),
                                "unmeasurable": int(sum(r["status"] != "ok" for r in recs if r["phenomenon"] == ph)),
                                "median_err": {q: float(np.median([r["rel_err"][q] for r in recs if r["phenomenon"] == ph
                                                                   and np.isfinite(r["rel_err"][q])] or [np.nan]))
                                               for q in PRIMARY[ph]}}
    res["pass"] = res["le5_rate"] >= 0.90
    wjson(a.out, res)
    print(json.dumps(res, indent=1))


def classify(rec):
    h_sp = {"peak_height_over_range", "bounce_height_ratio", "struck_speed_ratio"}
    bad = [q for q, ok in rec["in_tol"].items() if not ok]
    sp = [q for q in bad if q in h_sp]
    tm = [q for q in bad if q not in h_sp]
    return "both" if sp and tm else ("spatial_only" if sp else "time_or_scale_only")


def cmd_drift(a):
    rows = read_jsonl(a.meas)
    gates = read_jsonl(a.gate)
    recs = []
    for t in ids(a.list):
        vid = f"{t}__{a.tag}"
        r = per_clip(rows.get(vid), t, a.data)
        g = gates.get(vid, {})
        r["video_id"] = vid
        r["gate_pass"] = bool(g.get("pass"))
        r["drift"] = r["status"] == "ok" and r["gate_pass"] and not all(r["in_tol"].values())
        r["pass_vs_sim"] = r["status"] == "ok" and r["gate_pass"] and all(r["in_tol"].values())
        if r["drift"]:
            r["drift_kind"] = classify(r)
        recs.append(r)
    wlines(a.out + ".clips.jsonl", recs)
    d = [r["drift"] for r in recs]
    res = {"n": len(recs), "drift_rate": float(np.mean(d)), "ci95": boot_ci(d), "pass_rule": ">=0.20",
           "unmeasurable_rate": float(np.mean([r["status"] != "ok" for r in recs])),
           "gate_fail_rate": float(np.mean([not r["gate_pass"] for r in recs])),
           "pass_vs_sim_rate": float(np.mean([r["pass_vs_sim"] for r in recs])),
           "drift_kind": {k: sum(r.get("drift_kind") == k for r in recs) for k in ("spatial_only", "time_or_scale_only", "both")},
           "per_class": {ph: {"n": sum(r["phenomenon"] == ph for r in recs),
                              "drift_rate": float(np.mean([r["drift"] for r in recs if r["phenomenon"] == ph])),
                              "unmeasurable_rate": float(np.mean([r["status"] != "ok" for r in recs if r["phenomenon"] == ph])),
                              "gate_fail_rate": float(np.mean([not r["gate_pass"] for r in recs if r["phenomenon"] == ph]))}
                         for ph in PHEN},
           "confidence_median": float(np.median([r["confidence"] for r in recs]))}
    res["pass"] = res["drift_rate"] >= 0.20
    wjson(a.out, res)
    print(json.dumps(res, indent=1))


def deviation_frame(meas, h):
    """first frame where the measured track departs from the projected simulation by > 0.5 ball diameter"""
    cam = h["scene"]["camera"]
    from .sim import simulate
    sim = simulate(h["scene"], h["phenomenon"])
    worst = None
    dyn = [o for o in h["scene"]["objects"] if not o.get("static")]
    roles = ROLES[h["phenomenon"]]
    for role, o in zip(roles, dyn):
        P = np.array(sim["states"][o["id"]]["pos"])
        uv, z = project(P, cam)
        tr = np.array(meas["tracks_px"][role], float)
        diam = 2 * o["size"]["radius"] * (0.5 * 832 / np.tan(np.radians(cam["fov_deg"]) / 2)) / z
        d = np.hypot(tr[:, 0] - uv[:, 0], -tr[:, 1] - uv[:, 1])
        bad = np.where(np.isfinite(d) & (d > 0.5 * diam))[0]
        if len(bad):
            worst = bad[0] if worst is None else min(worst, bad[0])
    return int(worst) if worst is not None else None


def cmd_g3_jobs(a):
    drift = [json.loads(l) for l in open(a.drift + ".clips.jsonl") if l.strip()]
    drift = [r for r in drift if r["drift"]]
    rng = np.random.default_rng(a.seed)
    if len(drift) > 150:                      # stratified by phenomenon, proportional
        pick = []
        for ph in PHEN:
            cls = [r for r in drift if r["phenomenon"] == ph]
            k = int(round(150 * len(cls) / len(drift)))
            pick += [cls[i] for i in sorted(rng.choice(len(cls), min(k, len(cls)), replace=False))]
        drift = pick[:150]
    meas = read_jsonl(a.meas)
    rows, skipped = [], []
    for r in drift:
        tid = r["task_id"]
        h = hidden(a.data, tid)
        base = {"task_id": tid, "prompt": h["scene"]["prompt"], "steps": 20, "guidance": 6.0, "channel": "depth",
                "control_video": os.path.join(a.assets, f"{tid}_depth.mp4"), "strength": 1.0, "step_window": [0, 1],
                "seed": seed_of(tid)}
        rows.append({**base, "job_id": f"{tid}__adj1_strength", "adj": "strength", "strength": 1.5})
        rows.append({**base, "job_id": f"{tid}__adj2_edges", "adj": "edges", "channel": "edges",
                     "control_video": os.path.join(a.assets, f"{tid}_edges.mp4")})
        rows.append({**base, "job_id": f"{tid}__adj3_region", "adj": "region",
                     "region_mask": os.path.join(a.assets, f"{tid}_seg.npz"), "region_strength": 1.5})
        f_dev = deviation_frame(meas[r["video_id"]], h)
        if f_dev is None:
            skipped.append({"task_id": tid, "adj": "segment", "reason": "no deviation frame > 0.5 diameter"})
        else:
            rows.append({**base, "job_id": f"{tid}__adj4_segment", "adj": "segment", "segment": [max(0, f_dev - 4), 80],
                         "base_video": os.path.join(a.g2videos, f"{r['video_id']}.mp4"), "deviation_frame": f_dev})
        rows.append({**base, "job_id": f"{tid}__adj5_seed", "adj": "seed", "seed": seed_of(tid) + 1})
    wlines(a.out, rows)
    wlines(a.out + ".skipped.jsonl", skipped)
    print(len(drift), "drift segments ->", len(rows), "jobs;", len(skipped), "segment adjustments without deviation frame")


def cmd_g3(a):
    rows = read_jsonl(a.meas)
    gates = read_jsonl(a.gate)
    jobs = [json.loads(l) for l in open(a.jobs) if l.strip()]
    n_drift = len({j["task_id"] for j in jobs})
    recs = []
    for j in jobs:
        r = per_clip(rows.get(j["job_id"]), j["task_id"], a.data)
        r["adj"], r["video_id"] = j["adj"], j["job_id"]
        r["gate_pass"] = bool(gates.get(j["job_id"], {}).get("pass"))
        r["fixed"] = r["status"] == "ok" and r["gate_pass"] and all(r["in_tol"].values())
        recs.append(r)
    wlines(a.out + ".clips.jsonl", recs)
    res = {"n_drift_segments": n_drift, "pass_rule": "any adjustment fix rate >= 0.30", "per_adj": {}}
    for adj in ("strength", "edges", "region", "segment", "seed"):
        f = [r["fixed"] for r in recs if r["adj"] == adj]
        # denominator = all drift segments (segments where an adjustment could not be built count as not fixed)
        f_full = f + [False] * (n_drift - len(f))
        res["per_adj"][adj] = {"fix_rate": float(np.mean(f_full)) if n_drift else float("nan"), "ci95": boot_ci(f_full),
                               "n_rendered": len(f), "n_fixed": int(sum(f))}
    rates = {k: v["fix_rate"] for k, v in res["per_adj"].items()}
    res["pass"] = any(v >= 0.30 for v in rates.values())
    res["only_seed_passes"] = res["pass"] and all(v < 0.30 for k, v in rates.items() if k != "seed")
    res["small_sample"] = n_drift < 30
    wjson(a.out, res)
    print(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("lists"); p.add_argument("--data", required=True); p.add_argument("--out", required=True)
    p = sp.add_parser("wan_jobs"); p.add_argument("--list", required=True); p.add_argument("--assets", required=True)
    p.add_argument("--out", required=True); p.add_argument("--steps", type=int, default=20); p.add_argument("--tag", default="base")
    p.add_argument("--guidance", type=float, default=6.0); p.add_argument("--data", required=True)
    p = sp.add_parser("items"); p.add_argument("--list", required=True); p.add_argument("--videos", required=True)
    p.add_argument("--suffix", default="_rgb.mp4"); p.add_argument("--prefix", default=""); p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p = sp.add_parser("calibrate"); p.add_argument("--meas", nargs="+", required=True); p.add_argument("--list", required=True)
    p.add_argument("--data", required=True); p.add_argument("--out", required=True); p.add_argument("--version", default="m0.1")
    p.add_argument("--px_offset", type=float, default=None)
    p = sp.add_parser("offset"); p.add_argument("--meas", nargs="+", required=True); p.add_argument("--list", required=True)
    p.add_argument("--gt_diam", required=True); p.add_argument("--out", required=True)
    for nm in ("g1",):
        p = sp.add_parser(nm); p.add_argument("--meas", nargs="+", required=True); p.add_argument("--list", required=True)
        p.add_argument("--data", required=True); p.add_argument("--out", required=True)
    p = sp.add_parser("drift"); p.add_argument("--meas", nargs="+", required=True); p.add_argument("--gate", nargs="+", required=True)
    p.add_argument("--list", required=True); p.add_argument("--data", required=True); p.add_argument("--out", required=True)
    p.add_argument("--tag", default="base")
    p = sp.add_parser("g3_jobs"); p.add_argument("--drift", required=True); p.add_argument("--meas", nargs="+", required=True)
    p.add_argument("--assets", required=True); p.add_argument("--g2videos", required=True); p.add_argument("--data", required=True)
    p.add_argument("--out", required=True); p.add_argument("--seed", type=int, default=1)
    p = sp.add_parser("g3"); p.add_argument("--meas", nargs="+", required=True); p.add_argument("--gate", nargs="+", required=True)
    p.add_argument("--jobs", required=True); p.add_argument("--data", required=True); p.add_argument("--out", required=True)
    a = ap.parse_args()
    {"lists": cmd_lists, "wan_jobs": cmd_wan_jobs, "items": cmd_items, "calibrate": cmd_calibrate, "offset": cmd_offset, "g1": cmd_g1,
     "drift": cmd_drift, "g3_jobs": cmd_g3_jobs, "g3": cmd_g3}[a.cmd](a)


if __name__ == "__main__":
    main()
