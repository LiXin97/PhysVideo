"""EXP-002 sel, A1 pool readout (computes only; the reading rules are in exp/queue/EXP-002.md and PROTOCOL).
Per clip the same rules as tools/exp002/t2v_select.py (pass vs the HIDDEN reference + gate; the selectors see visible
information only):
  measure  lowest worst scaled error vs the visible targets; unmeasurable / gate fail last; ties -> higher confidence,
           then lower k
  wmr      LOWEST WMReward-L score (surprise; registered rule, fixed 2026-11-03: was highest); ties -> lower k
  vlm      highest selector_vlm score; ties per spec "random among ties" -> expected pass over the tied set (--vlm_ties expected;
           'lowk' = t2v_select's rule)
  random   expected pass rate of the candidates (mean pass)
  ideal    any candidate passes
Budgets: for each b in --bs, --draws subsets of size b drawn without replacement per task (numpy default_rng(--draw_seed),
the same subsets for every selector), per-task value = mean over draws; b >= pool size = the full pool (one draw).
--prefix B... adds the deterministic "first B candidates" (k < B) variant (A1-② direct generation = prefix 1 of the
T2V pool; "T2V x8" = prefix 8 or draws 8 -- which one counts is research's call).
A candidate id in range with no gate row counts as a failing, unmeasurable clip (--missing fail) or is left out of the
pool (--missing drop); counts are reported either way.
Reported: per selector and budget the mean and task-bootstrap 95% CI (10,000 resamples, seed 0); paired differences
measure-vlm, measure-wmr, measure-random, vlm-wmr; ideal-gain recovery (measure-random)/(ideal-random) with its CI
(ratio of means per resample); per phenomenon and single (P*) vs composite (C*). Optional --arm NAME=scores.jsonl
(srm.scorer output of an agent arm in <run_dir>/scores.jsonl; several rows of one task -> the newest
non-abandoned episode by state.json t_end, counted in duplicate_rows) adds the arm's pass rate and paired
differences arm - <selector>@b for every budget variant.
usage: python3 a1_pool_readout.py --meas M... --gate G... --wmr W... --vlm V... --data data/physspec/v1 --k 16 \
         --id_fmt "{t}__ctl{k}" --bs 4 8 16 --draws 200 --draw_seed 20261011 --out OUT.json [--prefix 1 8] [--arm sim_only=S]
"""
import argparse
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(HERE))), "code"))
from t2v_select import rd  # noqa: E402
from srm.consts import PRIMARY  # noqa: E402
from srm import wmr_rule as WR  # noqa: E402  (WMReward: smallest score wins; WMR_RULE=max_legacy reproduces pre-11-03-fix results)
from srm.tolerance import scaled_err, within  # noqa: E402

SEL = ["measure", "vlm", "wmr", "random", "ideal"]
VLM_FAIL = "zero"
DIFFS = [("measure", "vlm"), ("measure", "wmr"), ("measure", "random"), ("vlm", "wmr")]
NBOOT = 10000


def candidates(a, t, meas, gate, wmr, vlm):
    split = t.split("-")[1]
    hid = json.load(open(os.path.join(a.data, "hidden", split, t + ".json")))
    vis = json.load(open(os.path.join(a.data, "visible", split, t + ".json")))
    phen, kq = hid["phenomenon"], hid["key_quantities"]
    tgt = {x["name"]: x["value"] for x in vis["targets"]}
    out = []
    for k in range(a.k):
        vid = a.id_fmt.format(t=t, k=k)
        present = vid in gate
        if not present and a.missing == "drop":
            continue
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
        out.append({"video_id": vid, "task_id": t, "phenomenon": phen, "k": k, "present": present,
                    "pass": bool(ok_all and gate_ok), "gate": gate_ok,
                    "measurable": all((q.get(n) or {}).get("status") == "ok" for n in PRIMARY[phen]),
                    "sel_measure": worst_t if gate_ok else math.inf, "conf": conf,
                    "wmr": (wmr.get(vid) or {}).get("wmr_score"), "vlm": (vlm.get(vid) or {}).get("vlm_score"),
                    "vlm_err": bool((vlm.get(vid) or {}).get("error"))})
    return out


def pick_values(S, vlm_ties):
    """pass value of each selector on candidate subset S (list of dicts)."""
    if not S:
        return {s: 0.0 for s in SEL}
    m = min(S, key=lambda c: (c["sel_measure"], -c["conf"], c["k"]))
    w = max(S, key=lambda c: WR.key(c["wmr"], c["k"]))
    vs = [c["vlm"] if c["vlm"] is not None else -math.inf for c in S]
    if VLM_FAIL == "tie":           # sensitivity (D-032): an unparsable reply is tied with the best parsed score
        ok = [v for c, v in zip(S, vs) if not c.get("vlm_err")]
        top = max(ok) if ok else -math.inf
        tied = [c for c, v in zip(S, vs) if c.get("vlm_err") or v == top]
        v_val = float(np.mean([c["pass"] for c in tied]))
        return {"measure": float(m["pass"]), "vlm": v_val, "wmr": float(w["pass"]),
                "random": float(np.mean([c["pass"] for c in S])), "ideal": float(any(c["pass"] for c in S))}
    if VLM_FAIL == "drop":          # selector v2 (D-199 add.): a missing score (vlm None) is not compared; all missing -> lowest k
        ok = [(c, v) for c, v in zip(S, vs) if c["vlm"] is not None]
        if ok:
            top = max(v for _, v in ok)
            v_val = float(np.mean([c["pass"] for c, v in ok if v == top]))
        else:
            v_val = float(min(S, key=lambda c: c["k"])["pass"])
        return {"measure": float(m["pass"]), "vlm": v_val, "wmr": float(w["pass"]),
                "random": float(np.mean([c["pass"] for c in S])), "ideal": float(any(c["pass"] for c in S))}
    top = max(vs)
    if vlm_ties == "expected":
        tied = [c for c, v in zip(S, vs) if v == top]
        v_val = float(np.mean([c["pass"] for c in tied]))
    else:
        v_val = float(max(S, key=lambda c: (c["vlm"] if c["vlm"] is not None else -math.inf, -c["k"]))["pass"])
    return {"measure": float(m["pass"]), "vlm": v_val, "wmr": float(w["pass"]),
            "random": float(np.mean([c["pass"] for c in S])), "ideal": float(any(c["pass"] for c in S))}


def boot_idx(n, seed=0):
    return np.random.default_rng(seed).integers(0, n, size=(NBOOT, n))


def ci(x, idx):
    x = np.asarray(x, float)
    m = x[idx].mean(1)
    return [round(float(np.percentile(m, 2.5)), 4), round(float(np.percentile(m, 97.5)), 4)]


def recovery(M, R, I, idx):
    M, R, I = (np.asarray(v, float) for v in (M, R, I))
    point = (M.mean() - R.mean()) / (I.mean() - R.mean()) if I.mean() != R.mean() else None
    num, den = M[idx].mean(1) - R[idx].mean(1), I[idx].mean(1) - R[idx].mean(1)
    ok = den > 0
    r = num[ok] / den[ok]
    return {"point": None if point is None else round(float(point), 4),
            "ci95": [round(float(np.percentile(r, 2.5)), 4), round(float(np.percentile(r, 97.5)), 4)] if ok.any() else None,
            "boot_den_le0": int((~ok).sum())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meas", nargs="+", required=True, help="later files override earlier ones")
    ap.add_argument("--gate", nargs="+", required=True)
    ap.add_argument("--wmr", nargs="+", required=True)
    ap.add_argument("--vlm", nargs="+", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--tasks", default=None, help="task list (visible json paths); default = tasks seen in --gate")
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--id_fmt", default="{t}__ctl{k}")
    ap.add_argument("--bs", type=int, nargs="+", default=[4, 8, 16])
    ap.add_argument("--prefix", type=int, nargs="*", default=[])
    ap.add_argument("--draws", type=int, default=200)
    ap.add_argument("--draw_seed", type=int, required=True, help="fixed before the run, recorded in LEDGER")
    ap.add_argument("--vlm_ties", choices=["expected", "lowk"], default="expected")
    ap.add_argument("--missing", choices=["fail", "drop"], default="fail")
    ap.add_argument("--vlm_fail", choices=["zero", "tie", "drop"], default="zero",
                    help="unparsable VLM reply: scored 0 (main), tied with the best parsed score (D-032 sensitivity) or missing = not compared (drop; selector v2)")
    ap.add_argument("--arm", action="append", default=[], help="NAME=scores.jsonl (srm.scorer)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    global VLM_FAIL
    VLM_FAIL = a.vlm_fail
    meas, gate, wmr, vlm = {}, rd(a.gate), rd(a.wmr), rd(a.vlm)
    for p in a.meas:
        meas.update(rd([p]))
    if a.tasks:
        tasks = sorted(json.load(open(l.strip()))["task_id"] for l in open(a.tasks) if l.strip())
    else:
        tasks = sorted({v.rsplit("__", 1)[0] for v in gate})
    rng = np.random.default_rng(a.draw_seed)
    variants = [(f"b{b}", "draws", b) for b in a.bs] + [(f"prefix{b}", "prefix", b) for b in a.prefix]
    per_task, clips = [], []
    for t in tasks:
        C = candidates(a, t, meas, gate, wmr, vlm)
        clips += C
        row = {"task_id": t, "phenomenon": C[0]["phenomenon"] if C else None, "composite": t.startswith("C"),
               "n_cands": len(C), "n_present": sum(c["present"] for c in C), "n_pass": sum(c["pass"] for c in C)}
        for name, kind, b in variants:
            if kind == "prefix":
                vals = pick_values([c for c in C if c["k"] < b], a.vlm_ties)
            elif b >= len(C):
                vals = pick_values(C, a.vlm_ties)
            else:
                acc = {s: 0.0 for s in SEL}
                for _ in range(a.draws):
                    S = [C[i] for i in sorted(rng.choice(len(C), size=b, replace=False))]
                    for s, v in pick_values(S, a.vlm_ties).items():
                        acc[s] += v
                vals = {s: v / a.draws for s, v in acc.items()}
            row[name] = vals
        per_task.append(row)
    arms = {}
    for spec in a.arm:
        nm, path = spec.split("=", 1)
        by_task = {}
        for l in open(path):
            if l.strip():
                r = json.loads(l)
                by_task.setdefault(r["task_id"], []).append(r)
        rows, dup = {}, 0
        for t, rs in by_task.items():
            if len(rs) > 1:             # several episodes of one task: keep the newest non-abandoned one (state t_end)
                dup += len(rs) - 1
                ep = os.path.join(os.path.dirname(os.path.abspath(path)), "episodes")

                def key(r):
                    d = os.path.join(ep, r["episode_id"])
                    st = os.path.join(d, "state.json")
                    if not os.path.exists(st):
                        sys.exit(f"--arm {nm}: duplicate rows for {t} and no {st} to resolve them")
                    return (not os.path.exists(os.path.join(d, "abandoned.json")), json.load(open(st)).get("t_end") or 0)
                rs = sorted(rs, key=key)
            rows[t] = rs[-1]
        arms[nm] = {"rows": rows, "dup": dup}
    idx = boot_idx(len(per_task))
    res = {"n_tasks": len(per_task), "k": a.k, "id_fmt": a.id_fmt, "draws": a.draws, "draw_seed": a.draw_seed,
           "vlm_ties": a.vlm_ties, "vlm_fail": a.vlm_fail, "missing_rule": a.missing, "n_boot": NBOOT,
           "n_clips": len(clips), "n_present": sum(c["present"] for c in clips),
           "tasks_short_pool": [pt["task_id"] for pt in per_task if pt["n_present"] < a.k],
           "single_shot_pass": round(float(np.mean([c["pass"] for c in clips])), 4) if clips else None,
           "measurable_rate": round(float(np.mean([c["measurable"] for c in clips if c["present"]])), 4) if clips else None,
           "gate_pass_rate": round(float(np.mean([c["gate"] for c in clips if c["present"]])), 4) if clips else None,
           "missing_scores": {"meas": sum(1 for c in clips if c["present"] and c["video_id"] not in meas),
                              "wmr": sum(1 for c in clips if c["present"] and c["wmr"] is None),
                              "vlm": sum(1 for c in clips if c["present"] and c["vlm"] is None)},
           "variants": {}, "arms": {}, "per_phenomenon": {}, "single_vs_composite": {}}
    for name, kind, b in variants:
        V = {"kind": kind, "b": b, "selectors": {}, "paired_diff": {}}
        for s in SEL:
            x = [pt[name][s] for pt in per_task]
            V["selectors"][s] = {"mean": round(float(np.mean(x)), 4), "ci95": ci(x, idx)}
        for s1, s2 in DIFFS:
            d = [pt[name][s1] - pt[name][s2] for pt in per_task]
            V["paired_diff"][f"{s1}-{s2}"] = {"mean": round(float(np.mean(d)), 4), "ci95": ci(d, idx)}
        V["recovery_measure"] = recovery([pt[name]["measure"] for pt in per_task], [pt[name]["random"] for pt in per_task],
                                         [pt[name]["ideal"] for pt in per_task], idx)
        res["variants"][name] = V
    for nm, A in arms.items():
        x = [float(bool((A["rows"].get(pt["task_id"]) or {}).get("pass"))) for pt in per_task]
        R = {"pass": round(float(np.mean(x)), 4), "ci95": ci(x, idx), "duplicate_rows": A["dup"],
             "missing_tasks": [pt["task_id"] for pt in per_task if pt["task_id"] not in A["rows"]], "vs": {}}
        for name, _, _ in variants:
            for s in SEL:
                d = [xi - pt[name][s] for xi, pt in zip(x, per_task)]
                R["vs"][f"{nm}-{s}@{name}"] = {"mean": round(float(np.mean(d)), 4), "ci95": ci(d, idx)}
        res["arms"][nm] = R

    def group(key_fn, out):
        for g in sorted({key_fn(pt) for pt in per_task}):
            P = [pt for pt in per_task if key_fn(pt) == g]
            out[str(g)] = {"n_tasks": len(P), **{name: {s: round(float(np.mean([pt[name][s] for pt in P])), 4)
                                                       for s in SEL} for name, _, _ in variants}}
    group(lambda pt: pt["phenomenon"], res["per_phenomenon"])
    group(lambda pt: "composite" if pt["composite"] else "single", res["single_vs_composite"])
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    with open(a.out.replace(".json", "_tasks.jsonl"), "w") as f:
        for pt in per_task:
            f.write(json.dumps(pt) + "\n")
    with open(a.out.replace(".json", "_clips.jsonl"), "w") as f:
        for c in clips:
            f.write(json.dumps({**c, "sel_measure": c["sel_measure"] if math.isfinite(c["sel_measure"]) else None}) + "\n")
    print(json.dumps({k: res[k] for k in ("n_tasks", "n_clips", "single_shot_pass")} |
                     {n: {s: v["mean"] for s, v in V["selectors"].items()} for n, V in res["variants"].items()}))


if __name__ == "__main__":
    main()
