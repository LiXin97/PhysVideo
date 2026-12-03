#!/usr/bin/env python3
"""EXP-008 filters (control machine, mechanical; exp/queue/EXP-008.md "design", read before any evaluation):
  F-meas = rollouts.jsonl F_meas (common_ok AND f_meas), F-sim = F_sim (common_ok AND f_sim_raw) -- label.py
  F-vlm  = common_ok AND vlm_score >= tau; vlm_score from CK/EXP-008/<round>_fvlm/vlm_scores.jsonl (397B, A1 VLM selector,
           unparsable reply = 0 as A1's 397B rule); tau = the integer threshold whose F-vlm kept count is closest to the
           F-meas kept count (over all phenomena); ties -> the higher tau.
  equal counts: per phenomenon m = min(kept of the three filters); each filter's kept episodes of that phenomenon, sorted by
           (run, episode_id), are downsampled to m with random.Random(4008).sample; m < 10 is flagged.
Also reports keep rates and pairwise / triple overlaps (same episode kept by several filters) before downsampling.
usage: filters.py --rollouts exp/results/EXP-008/r1/rollouts.jsonl --vlm CK/EXP-008/r1_fvlm/vlm_scores.jsonl
                  --out exp/results/EXP-008/r1/filters.json   (+ kept_<filter>.jsonl next to it: the training sets)
Without --vlm (EXP-031, F-vlm deferred on 2026-10-17): only F-meas and F-sim, equalised per phenomenon
to m = min(meas, sim) with the same seed; the later F-vlm arm is downsampled to the same per-phenomenon counts.
EXP-008d (10-19; exp/queue/EXP-008d.md lines 5-10 / 34-40, 10-18 11:4xZ): --vlm61 adds the 4th filter
F-vlm61 = common_ok AND GPT-6.1-low score >= tau61 (own tau, same rule); equal counts take the min over all four filters;
--seed 4018 (spec line 40). Overlap also reports, for every pair, |A&B|/min, |A&B|/|F-sim| and Jaccard, overall and per phenomenon
(|A&B|/min). Without --vlm61 / --seed the output is unchanged (EXP-008 r1 regression).
"""
import argparse, collections, json, os, random

SEED = 4008


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollouts", required=True)
    ap.add_argument("--vlm", default=None, help="omit: F-meas / F-sim only (EXP-031)")
    ap.add_argument("--vlm61", default=None, help="EXP-008d 4th filter: GPT-6.1 scores (video_id / vlm_score / error)")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--m_override", default=None, help='JSON {phenomenon: m}: use these per-phenomenon sizes instead of the min over filters (EXP-008d F-vlm v2 rebuild, D-199: the original m, so all four arms keep 1,154)')
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.rollouts) if l.strip()]
    key = lambda r: f"{r['run']}__{r['episode_id']}"
    ok = [r for r in rows if r.get("common_ok")]
    n_meas = sum(1 for r in rows if r.get("F_meas"))

    def score(path, field):   # attach field / field_error to every row; tau as in the docstring
        vlm = {}
        for l in (open(path) if path else []):
            if l.strip():
                r = json.loads(l); vlm[r["video_id"]] = r
        for r in rows:
            v = vlm.get(key(r))
            r[field] = (v or {}).get("vlm_score") if r.get("common_ok") else None
            r[field.replace("_score", "_error")] = bool((v or {}).get("error")) if r.get("common_ok") else None
        cand = []
        for tau in range(0, 12):
            n = sum(1 for r in ok if (r[field] or 0) >= tau)
            cand.append((abs(n - n_meas), -tau, tau, n))
        return cand, [key(r) for r in ok if r[field] is None]

    cand, missing = score(a.vlm, "vlm_score")
    tau = min(cand)[2] if a.vlm else None
    kept = {"F-meas": [r for r in rows if r.get("F_meas")], "F-sim": [r for r in rows if r.get("F_sim")]}
    if a.vlm:
        kept["F-vlm"] = [r for r in ok if (r["vlm_score"] or 0) >= tau]
    if a.vlm61:
        cand61, missing61 = score(a.vlm61, "vlm61_score")
        tau61 = min(cand61)[2]
        kept["F-vlm61"] = [r for r in ok if (r["vlm61_score"] or 0) >= tau61]
    phens = sorted({r["phenomenon"] for r in rows})
    by = {f: collections.defaultdict(list) for f in kept}
    for f, L in kept.items():
        for r in L:
            by[f][r["phenomenon"]].append(r)
    mins = {p: min(len(by[f][p]) for f in kept) for p in phens}
    if a.m_override:
        mins = json.loads(a.m_override)
        assert set(mins) == set(phens) and all(mins[p] <= min(len(by[f][p]) for f in kept) for p in phens), "m_override exceeds a pool"
    sets = {f: set(map(key, L)) for f, L in kept.items()}
    final = {}
    for f in kept:
        out = []
        for p in phens:
            L = sorted(by[f][p], key=lambda r: (r["run"], r["episode_id"]))
            out += random.Random(a.seed).sample(L, mins[p])
        final[f] = sorted(out, key=lambda r: (r["phenomenon"], r["run"], r["episode_id"]))
    n_total = len(rows)
    ov = {"meas&sim": len(sets["F-meas"] & sets["F-sim"])}
    if a.vlm:
        ov.update({"meas&vlm": len(sets["F-meas"] & sets["F-vlm"]), "sim&vlm": len(sets["F-sim"] & sets["F-vlm"]),
                   "all_three": len(sets["F-meas"] & sets["F-sim"] & sets["F-vlm"])})
    if a.vlm61:
        ov["all_four"] = len(set.intersection(*sets.values()))
        fs = sorted(kept)
        pairs = [(x, y) for i, x in enumerate(fs) for y in fs[i + 1:]]
        rd = lambda n, d: round(n / d, 4) if d else None
        ov["pairwise"] = {f"{x}&{y}": {"n": len(sets[x] & sets[y]), "over_min": rd(len(sets[x] & sets[y]), min(len(sets[x]), len(sets[y]))),
                                        "over_sim": rd(len(sets[x] & sets[y]), len(sets["F-sim"])),
                                        "jaccard": rd(len(sets[x] & sets[y]), len(sets[x] | sets[y]))} for x, y in pairs}
        ps = {f: {p: set(map(key, by[f][p])) for p in phens} for f in kept}
        ov["pairwise_over_min_by_phenomenon"] = {f"{x}&{y}": {p: rd(len(ps[x][p] & ps[y][p]), min(len(ps[x][p]), len(ps[y][p])))
                                                              for p in phens} for x, y in pairs}
    res = {"filters": sorted(kept), "n_rollouts": n_total, "n_common_ok": len(ok), "vlm_scored": len(ok) - len(missing) if a.vlm else None, "vlm_missing": len(missing) if a.vlm else None,
           "vlm_parse_errors_as_0": sum(1 for r in ok if r["vlm_error"]) if a.vlm else None,
           "tau": tau, "tau_table": [{"tau": c[2], "F_vlm_kept": c[3], "abs_diff_to_F_meas": c[0]} for c in sorted(cand, key=lambda c: c[2])] if a.vlm else None,
           "kept_before_equalising": {f: len(L) for f, L in kept.items()},
           "keep_rate": {f: round(len(L) / n_total, 4) for f, L in kept.items()},
           "kept_by_phenomenon": {f: {p: len(by[f][p]) for p in phens} for f in kept},
           "equalised_per_phenomenon": mins, "equalised_total": sum(mins.values()),
           "phenomena_below_10": [p for p in phens if mins[p] < 10],
           "overlap": ov,
           "downsample": f"per phenomenon, kept episodes sorted by (run, episode_id), random.Random({a.seed}).sample(L, m)",
           "kept_files": {}}
    if a.vlm61:
        res.update({"tau_vlm61": tau61, "vlm61_scored": len(ok) - len(missing61), "vlm61_missing": len(missing61),
                    "vlm61_errors_as_0": sum(1 for r in ok if r["vlm61_error"]),
                    "tau_table_vlm61": [{"tau": c[2], "F_vlm61_kept": c[3], "abs_diff_to_F_meas": c[0]} for c in sorted(cand61, key=lambda c: c[2])]})
    d = os.path.dirname(os.path.abspath(a.out))
    for f, L in final.items():
        fn = os.path.join(d, f"kept_{f.replace('-', '_').lower()}.jsonl")
        with open(fn + ".tmp", "w") as fh:
            for r in L:
                o = {"run": r["run"], "episode_id": r["episode_id"], "task_id": r["task_id"],
                     "phenomenon": r["phenomenon"], "src": r["src"], "vlm_score": r.get("vlm_score")}
                if a.vlm61:
                    o["vlm61_score"] = r.get("vlm61_score")
                fh.write(json.dumps(o) + "\n")
        os.replace(fn + ".tmp", fn)
        res["kept_files"][f] = {"path": fn, "n": len(L)}
    json.dump(res, open(a.out + ".tmp", "w"), indent=1)
    os.replace(a.out + ".tmp", a.out)
    print(json.dumps({k: res[k] for k in ("tau", "tau_vlm61", "kept_before_equalising", "equalised_per_phenomenon", "equalised_total",
                                          "phenomena_below_10", "overlap", "vlm_missing", "vlm_parse_errors_as_0",
                                          "vlm61_missing", "vlm61_errors_as_0") if k in res}))


if __name__ == "__main__":
    main()
