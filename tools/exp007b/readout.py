"""EXP-007b readout (computes only; the reading rules are in exp/queue/EXP-007b.md, written before any scoring).
Same candidate pool, pass rule, subsets and bootstrap as A1 (tools/exp002/sel/a1_pool_readout.py: candidates(), the one
numpy default_rng(--draw_seed) stream over sorted tasks x variants, NBOOT 10,000 task bootstrap seed 0), plus:
  S1  sim check only: max over PRIMARY[phen] of tolerance.scaled_err(sim key quantity of the candidate's OWN program,
      visible target) -- the measure selector's formula with simulated instead of measured values; empty key_quantities
      or a missing quantity = inf ("simulation fails", D-086 1). Lowest wins; ties (the 4 seeds of one program) -> expected pass.
  S2  VLM vs the grey render of its own sim (s2_judge.py rows of --judge): highest score wins; ties -> expected pass;
      a row with error (unparsable after one retry / HTTP) is tied with the best parsed score (spec, D-032).
  S3  sort by (not all PRIMARY within tolerance of the visible target, S1 error, -S2): in-tolerance programs first, then
      by error, then by S2; ties (incl. S2 errors tied with the top S2 of the best S1 group) -> expected pass.
  measure / vlm397 (A1 397B, unparsable = 0 as A1's main readout) / vlm61 (EXP-007 6.1 at the chosen effort, unparsable
  = tie as EXP-007) / random / ideal as in A1.
Paired differences (spec readout 2): measure-S3 (main), measure-S1, measure-S2, S3-vlm397, S3-vlm61, S3-random; ideal-
gain recovery of S3 and of measure; per b, per phenomenon, single vs composite.
Report only (research 10-15): fail_decomposition per selector and b = expected share of picked clips that fail because
they are unmeasurable / measured but out of tolerance / within tolerance but gate fail (the three sum to 1 - pass).
Also writes sim_check_<split>.jsonl (S1 per clip) next to --out.
usage: python3 tools/exp007b/readout.py --split sel|test --judge MODEL --s2 judge_calls_<split>.jsonl --vlm61 SCORES.jsonl
         --out exp/results/EXP-007b/selector_<split>_<judge>.json"""
import argparse
import json
import math
import os
import sys

import numpy as np

PV = os.environ.get("SRM_REPO_ROOT", "<REPO_ROOT>")
C2 = (os.environ.get("SRM_RUNS_ROOT", "<RUNS_ROOT>") + "/EXP-002")
sys.path.insert(0, os.path.join(PV, "tools", "exp002", "sel"))
sys.path.insert(0, os.path.join(PV, "tools", "exp002"))
sys.path.insert(0, os.path.join(PV, "code"))
import a1_pool_readout as A1  # noqa: E402
from t2v_select import rd  # noqa: E402
from srm.consts import PRIMARY  # noqa: E402
from srm import wmr_rule as WR  # noqa: E402  (WMReward: smallest score wins; WMR_RULE=max_legacy reproduces pre-11-03-fix results)
from srm.tolerance import scaled_err, within  # noqa: E402

SEL = ["measure", "S1", "S2", "S3", "vlm397", "vlm61", "wmr", "random", "ideal"]
DIFFS = [("measure", "S3"), ("measure", "S1"), ("measure", "S2"), ("S3", "vlm397"), ("S3", "vlm61"), ("S3", "random")]


CATS = ("unmeasurable", "out_of_tolerance", "gate_fail_within_tol")


def fail_cat(c):
    """why a picked clip failed (research 10-15, report only): not measurable; measured but outside the tolerance of the
    hidden reference; measured within tolerance but the consistency gate failed."""
    if c["pass"]:
        return None
    if not c["measurable"]:
        return "unmeasurable"
    if not c["within_all"]:
        return "out_of_tolerance"
    return "gate_fail_within_tol"


def best_low(S, key):
    """the candidates of S with the best (lowest) key (ties -> expected over them)."""
    ks = [key(c) for c in S]
    best = min(ks)
    return [c for c, k in zip(S, ks) if k == best]


def tie_top(S, score, err):
    """highest score wins; err rows tie with the best parsed score; the tied set."""
    ok = [score(c) for c in S if not err(c) and score(c) is not None]
    top = max(ok) if ok else None
    return [c for c in S if err(c) or (score(c) is not None and score(c) == top)] or S


def picks(S):
    m = min(S, key=lambda c: (c["sel_measure"], -c["conf"], c["k"]))                 # A1 measure rule
    vs = [c["vlm"] if c["vlm"] is not None else -math.inf for c in S]                  # A1 397B: unparsable = 0 / -inf
    k3 = [(not c["s1_in"], c["s1"]) for c in S]
    g = [c for c, k in zip(S, k3) if k == min(k3)]                                       # S3: best (tier, S1) group, then S2
    return {"measure": [m], "S1": best_low(S, lambda c: c["s1"]),
            "S2": tie_top(S, lambda c: c["s2"], lambda c: c["s2_err"]),
            "S3": tie_top(g, lambda c: c["s2"], lambda c: c["s2_err"]),
            "vlm397": [c for c, v in zip(S, vs) if v == max(vs)],
            "vlm61": tie_top(S, lambda c: c["vlm61"], lambda c: c["vlm61_err"]),
            "wmr": [max(S, key=lambda c: WR.key(c["wmr"], c["k"]))],  # A1 WMReward-L rule
            "random": S}


def pick_values(S):
    """(pass value per selector, expected share of each failure class per selector) on candidate subset S."""
    if not S:
        return {s: 0.0 for s in SEL}, {s: {k: 0.0 for k in CATS} for s in SEL if s != "ideal"}
    vals, fails = {}, {}
    for s, T in picks(S).items():
        vals[s] = float(np.mean([c["pass"] for c in T]))
        fails[s] = {k: float(np.mean([fail_cat(c) == k for c in T])) for k in CATS}
    vals["ideal"] = float(any(c["pass"] for c in S))
    return vals, fails


def sim_check(split, items):
    """S1 per clip from the candidate's own sim record."""
    out = {}
    sims = {}
    for vid, it in items.items():
        t = vid.split("__")[0]
        p = f"{C2}/{split}-ctl/episodes/{t}-ctl_pool/sims/{it['sim_id']}.json"
        if p not in sims:
            sims[p] = json.load(open(p)) if os.path.isfile(p) else None
        out[vid] = {"sim_id": it["sim_id"], "found": sims[p] is not None,
                    "kq": (sims[p] or {}).get("key_quantities") or {}}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=["sel", "test"])
    ap.add_argument("--judge", required=True)
    ap.add_argument("--s2", required=True, help="s2_judge.py output (rows of other judges / trial rows are ignored)")
    ap.add_argument("--s2_version", default="v0")
    ap.add_argument("--vlm61", required=True, help="EXP-007 6.1 scores at the chosen effort (vlm61.py rows)")
    ap.add_argument("--data", default=os.path.join(PV, "data", "physspec", "v1"))
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--id_fmt", default="{t}__ctl{k}")
    ap.add_argument("--bs", type=int, nargs="+", default=[4, 8, 16])
    ap.add_argument("--draws", type=int, default=200)
    ap.add_argument("--draw_seed", type=int, default=20261010)
    ap.add_argument("--missing", choices=["fail", "drop"], default="drop")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    a.prefix = []
    D = f"{C2}/{a.split}/ctl"
    meas, gate, wmr, vlm = rd([f"{D}/meas_ctl.jsonl"]), rd([f"{D}/gate_ctl.jsonl"]), rd([f"{D}/wmrL_ctl.jsonl"]), rd([f"{D}/vlm_scores.jsonl"])
    items = {json.loads(l)["video_id"]: json.loads(l) for l in open(f"{D}/items.jsonl") if l.strip()}
    v61 = {}
    for l in open(a.vlm61):
        if l.strip():
            r = json.loads(l)
            v61[r["video_id"]] = r
    s2 = {}
    for l in open(a.s2):
        if l.strip():
            r = json.loads(l)
            if r.get("kind") == "formal" and r["judge"] == a.judge and r.get("version") == a.s2_version and r["split"] == a.split:
                s2[r["video_id"]] = r                      # later rows (a resumed error row's re-run) override earlier ones
    sc = sim_check(a.split, items)
    tasks = sorted(json.load(open(l.strip()))["task_id"] for l in open(f"{C2}/{a.split}/tasks_all.txt") if l.strip())
    rng = np.random.default_rng(a.draw_seed)
    variants = [(f"b{b}", b) for b in a.bs]
    per_task, clips, simrows = [], [], []
    for t in tasks:
        C = A1.candidates(a, t, meas, gate, wmr, vlm)
        split = t.split("-")[1]
        vis = json.load(open(os.path.join(a.data, "visible", split, t + ".json")))
        tgt = {x["name"]: x["value"] for x in vis["targets"]}
        hkq = json.load(open(os.path.join(a.data, "hidden", split, t + ".json")))["key_quantities"]
        for c in C:
            mq = (meas.get(c["video_id"]) or {}).get("quantities") or {}
            c["within_all"] = all((mq.get(n) or {}).get("status") == "ok" and within(n, (mq.get(n) or {}).get("value"), hkq[n])
                                  for n in PRIMARY[c["phenomenon"]])
            phen = c["phenomenon"]
            s = sc[c["video_id"]]
            kq = s["kq"]
            errs = [scaled_err(n, kq.get(n), tgt[n]) for n in PRIMARY[phen]]
            c["s1"] = max(errs) if kq else math.inf
            c["s1_in"] = bool(kq) and all(within(n, kq.get(n), tgt[n]) for n in PRIMARY[phen])
            c["sim_found"], c["sim_empty"] = s["found"], not kq
            r61 = v61.get(c["video_id"]) or {}
            c["vlm61"], c["vlm61_err"] = r61.get("vlm_score"), bool(r61.get("error")) or not r61
            r2 = s2.get(c["video_id"]) or {}
            c["s2"], c["s2_err"] = r2.get("s2_score"), bool(r2.get("error")) or not r2
            c["s2_missing"] = not r2
            simrows.append({"video_id": c["video_id"], "task_id": t, "sim_id": s["sim_id"], "sim_found": s["found"],
                            "sim_empty": not kq, "s1": c["s1"] if math.isfinite(c["s1"]) else None, "s1_in": c["s1_in"],
                            "sim_kq": {n: kq.get(n) for n in PRIMARY[phen]}, "target": {n: tgt[n] for n in PRIMARY[phen]}})
        clips += C
        row = {"task_id": t, "phenomenon": C[0]["phenomenon"] if C else None, "composite": t.startswith("C"),
               "n_cands": len(C), "n_pass": sum(c["pass"] for c in C)}
        for name, b in variants:
            if b >= len(C):
                vals, fails = pick_values(C)
            else:
                acc = {s: 0.0 for s in SEL}
                facc = {s: {k: 0.0 for k in CATS} for s in SEL if s != "ideal"}
                for _ in range(a.draws):
                    S = [C[i] for i in sorted(rng.choice(len(C), size=b, replace=False))]
                    v1, f1 = pick_values(S)
                    for s, v in v1.items():
                        acc[s] += v
                    for s, d in f1.items():
                        for k, v in d.items():
                            facc[s][k] += v
                vals = {s: v / a.draws for s, v in acc.items()}
                fails = {s: {k: v / a.draws for k, v in d.items()} for s, d in facc.items()}
            row[name] = vals
            row[name + "_fail"] = fails
        per_task.append(row)
    idx = A1.boot_idx(len(per_task))
    res = {"split": a.split, "judge": a.judge, "s2_version": a.s2_version, "n_tasks": len(per_task), "n_clips": len(clips),
           "draws": a.draws, "draw_seed": a.draw_seed, "missing_rule": a.missing, "n_boot": A1.NBOOT,
           "counts": {"sim_not_found": sum(not c["sim_found"] for c in clips), "sim_empty_kq": sum(c["sim_empty"] for c in clips),
                      "s1_in_tolerance": sum(c["s1_in"] for c in clips), "s2_missing": sum(c["s2_missing"] for c in clips),
                      "s2_error_rows": sum(c["s2_err"] and not c["s2_missing"] for c in clips),
                      "vlm61_missing_or_error": sum(c["vlm61_err"] for c in clips),
                      "vlm397_error": sum(c["vlm_err"] for c in clips)},
           "variants": {}, "per_phenomenon": {}, "single_vs_composite": {}}
    for name, b in variants:
        V = {"b": b, "selectors": {}, "paired_diff": {}}
        for s in SEL:
            x = [pt[name][s] for pt in per_task]
            V["selectors"][s] = {"mean": round(float(np.mean(x)), 4), "ci95": A1.ci(x, idx)}
        for s1, s2_ in DIFFS:
            d = [pt[name][s1] - pt[name][s2_] for pt in per_task]
            V["paired_diff"][f"{s1}-{s2_}"] = {"mean": round(float(np.mean(d)), 4), "ci95": A1.ci(d, idx)}
        V["fail_decomposition"] = {s: {"fail": round(1 - V["selectors"][s]["mean"], 4),
                                       **{k: round(float(np.mean([pt[name + "_fail"][s][k] for pt in per_task])), 4) for k in CATS}}
                                   for s in SEL if s != "ideal"}
        for s in ("S3", "measure"):
            V[f"recovery_{s}"] = A1.recovery([pt[name][s] for pt in per_task], [pt[name]["random"] for pt in per_task],
                                             [pt[name]["ideal"] for pt in per_task], idx)
        res["variants"][name] = V

    def group(key_fn, out):
        for g in sorted({key_fn(pt) for pt in per_task}):
            P = [pt for pt in per_task if key_fn(pt) == g]
            out[str(g)] = {"n_tasks": len(P), **{name: {s: round(float(np.mean([pt[name][s] for pt in P])), 4) for s in SEL}
                                                 for name, _ in variants}}
    group(lambda pt: pt["phenomenon"], res["per_phenomenon"])
    group(lambda pt: "composite" if pt["composite"] else "single", res["single_vs_composite"])
    if res["counts"]["s2_missing"] > 0:      # code review 2026-10-16 3.1: a missing S2 row is never read as a tie
        sys.exit(f"READOUT_STOP s2_missing={res['counts']['s2_missing']} (re-run s2_judge.py, it resumes)")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)

    def wr(path, text):                      # atomic outputs (review 3.1)
        with open(path + ".tmp", "w") as f:
            f.write(text)
        os.replace(path + ".tmp", path)
    wr(a.out, json.dumps(res, indent=1))
    wr(a.out.replace(".json", "_tasks.jsonl"), "".join(json.dumps(pt) + "\n" for pt in per_task))
    wr(os.path.join(os.path.dirname(os.path.abspath(a.out)), f"sim_check_{a.split}.jsonl"),
       "".join(json.dumps(r) + "\n" for r in simrows))
    print(json.dumps({"n_tasks": res["n_tasks"], "counts": res["counts"]} |
                     {n: {s: v["mean"] for s, v in V["selectors"].items()} for n, V in res["variants"].items()}))


if __name__ == "__main__":
    main()
