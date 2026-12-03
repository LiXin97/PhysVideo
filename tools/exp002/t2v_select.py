"""EXP-002 pool readout (cal T2V pool; sel T2V / ctl pools): single-shot pass rate and the pass rate of three selectors
over each task's K candidates (VLM / WMReward-L / measurement), plus the ideal selector (any candidate passes).
--k K (default 8, the cal pool) and --id_fmt (default "{t}__t2v{k}"; sel ctl pool: "{t}__ctl{k}") pick the candidates;
a candidate with no gate / measure row counts as a failing, unmeasurable clip (reported under "missing").
pass (scorer rule, srm.scorer.score_bill): every primary quantity measured (status ok) and within tolerance of the
HIDDEN reference, and the gate passes.
selectors (they see no hidden reference):
  measure: lowest worst scaled error vs the VISIBLE targets; unmeasurable or gate fail rank last; ties -> higher
           confidence, then lower k (agents.harness.best_measured / Episode.target_value)
  wmr:     LOWEST WMReward-L score (surprise; registered rule, fixed 2026-11-03: was highest); ties -> lower k
  vlm:     highest selector_vlm score; ties -> lower k (agents.harness.make_vlm_selector)
usage: python3 t2v_select.py --meas M.jsonl... --gate G.jsonl... --wmr W.jsonl... --vlm V.jsonl --data DATA --out OUT.json
       [--k 16 --id_fmt "{t}__ctl{k}"]
"""
import argparse
import glob
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), "code"))
from srm.consts import PRIMARY  # noqa: E402
from srm import wmr_rule as WR  # noqa: E402  (WMReward: smallest score wins; WMR_RULE=max_legacy reproduces pre-11-03-fix results)
from srm.tolerance import scaled_err, within  # noqa: E402


def rd(paths, key="video_id"):
    out = {}
    for p in paths:
        for f in glob.glob(p):
            for l in open(f):
                if l.strip():
                    d = json.loads(l)
                    out[d[key]] = d
    return out


def boot(x, n=10000, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    m = rng.choice(x, size=(n, len(x)), replace=True).mean(1)
    return [round(float(np.percentile(m, 2.5)), 4), round(float(np.percentile(m, 97.5)), 4)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meas", nargs="+", required=True, help="later files override earlier ones (C1 re-measure last)")
    ap.add_argument("--gate", nargs="+", required=True)
    ap.add_argument("--wmr", nargs="+", required=True)
    ap.add_argument("--vlm", nargs="+", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=8, help="candidates per task (cal T2V pool 8; sel pools 16)")
    ap.add_argument("--id_fmt", default="{t}__t2v{k}", help='candidate id pattern, e.g. "{t}__ctl{k}"')
    a = ap.parse_args()
    meas, gate, wmr, vlm = {}, rd(a.gate), rd(a.wmr), rd(a.vlm)
    for p in a.meas:
        meas.update(rd([p]))
    tasks = sorted({v.rsplit("__", 1)[0] for v in gate})
    clips, per_task = [], []
    for t in tasks:
        split = t.split("-")[1]
        hid = json.load(open(os.path.join(a.data, "hidden", split, t + ".json")))
        vis = json.load(open(os.path.join(a.data, "visible", split, t + ".json")))
        phen, kq = hid["phenomenon"], hid["key_quantities"]
        tgt = {x["name"]: x["value"] for x in vis["targets"]}
        cands = []
        for k in range(a.k):
            vid = a.id_fmt.format(t=t, k=k)
            m, g = meas.get(vid) or {}, gate.get(vid) or {}
            q = m.get("quantities") or {}
            gate_ok = bool(g.get("pass"))
            ok_all, worst_t, conf = True, 0.0, 1.0
            for name in PRIMARY[phen]:
                qq = q.get(name) or {}
                val = qq.get("value") if qq.get("status") == "ok" else None
                ok_all = ok_all and qq.get("status") == "ok" and within(name, val, kq[name])
                worst_t = max(worst_t, scaled_err(name, val, tgt[name]))
                conf = min(conf, qq.get("confidence") or 0.0)
            passed = bool(ok_all and gate_ok)
            c = {"video_id": vid, "task_id": t, "phenomenon": phen, "k": k, "pass": passed, "gate": gate_ok,
                 "measurable": all((q.get(n) or {}).get("status") == "ok" for n in PRIMARY[phen]),
                 "meas_error": m.get("error"), "measure_version": m.get("measure_version"),
                 "sel_measure": worst_t if gate_ok else math.inf, "conf": conf,
                 "wmr": (wmr.get(vid) or {}).get("wmr_score"), "vlm": (vlm.get(vid) or {}).get("vlm_score")}
            cands.append(c)
            clips.append(c)
        pick = {
            "measure": min(cands, key=lambda c: (c["sel_measure"], -c["conf"], c["k"])),
            "wmr": max(cands, key=lambda c: WR.key(c["wmr"], c["k"])),
            "vlm": max(cands, key=lambda c: (c["vlm"] if c["vlm"] is not None else -math.inf, -c["k"])),
        }
        per_task.append({"task_id": t, "phenomenon": phen, "n_pass": sum(c["pass"] for c in cands),
                         "ideal": any(c["pass"] for c in cands),
                         **{f"{s}_pick": p["k"] for s, p in pick.items()}, **{f"{s}_pass": p["pass"] for s, p in pick.items()}})
    sel = ["vlm", "wmr", "measure"]
    res = {"n_tasks": len(per_task), "n_clips": len(clips), "k": a.k, "id_fmt": a.id_fmt,
           "single_shot_pass": round(float(np.mean([c["pass"] for c in clips])), 4),
           "single_shot_pass_ci_taskboot": boot([pt["n_pass"] / a.k for pt in per_task]),
           "measurable_rate": round(float(np.mean([c["measurable"] for c in clips])), 4),
           "gate_pass_rate": round(float(np.mean([c["gate"] for c in clips])), 4),
           "ideal_pass": round(float(np.mean([pt["ideal"] for pt in per_task])), 4), "ideal_ci": boot([pt["ideal"] for pt in per_task]),
           "selectors": {}, "paired_diff": {}, "per_phenomenon": {},
           "missing": {"gate": sum(1 for c in clips if c["video_id"] not in gate),
                       "meas": sum(1 for c in clips if c["measure_version"] is None), "wmr": sum(c["wmr"] is None for c in clips),
                       "vlm": sum(c["vlm"] is None for c in clips)},
           "measure_versions": {}}
    for c in clips:
        res["measure_versions"][str(c["measure_version"])] = res["measure_versions"].get(str(c["measure_version"]), 0) + 1
    for s in sel:
        x = [pt[f"{s}_pass"] for pt in per_task]
        res["selectors"][s] = {"pass": round(float(np.mean(x)), 4), "ci95": boot(x)}
    for i, s1 in enumerate(sel):
        for s2 in sel[i + 1:]:
            d = [int(pt[f"{s1}_pass"]) - int(pt[f"{s2}_pass"]) for pt in per_task]
            res["paired_diff"][f"{s1}-{s2}"] = {"mean": round(float(np.mean(d)), 4), "ci95": boot(d)}
    for ph in sorted({pt["phenomenon"] for pt in per_task}):
        P = [pt for pt in per_task if pt["phenomenon"] == ph]
        C = [c for c in clips if c["phenomenon"] == ph]
        res["per_phenomenon"][ph] = {"n_tasks": len(P), "single_shot": round(float(np.mean([c["pass"] for c in C])), 4),
                                     "measurable": round(float(np.mean([c["measurable"] for c in C])), 4),
                                     "ideal": round(float(np.mean([pt["ideal"] for pt in P])), 4),
                                     **{s: round(float(np.mean([pt[f"{s}_pass"] for pt in P])), 4) for s in sel}}
    json.dump(res, open(a.out, "w"), indent=1)
    with open(a.out.replace(".json", "_tasks.jsonl"), "w") as f:
        for pt in per_task:
            f.write(json.dumps(pt) + "\n")
    with open(a.out.replace(".json", "_clips.jsonl"), "w") as f:
        for c in clips:
            f.write(json.dumps({**c, "sel_measure": c["sel_measure"] if math.isfinite(c["sel_measure"]) else None}) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
