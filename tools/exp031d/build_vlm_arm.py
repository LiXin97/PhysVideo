#!/usr/bin/env python3
"""EXP-031d vlm-hard-A training set (control machine; 10-22). Same pool, candidate order, boundary rule (c16 in [4,12], c = F_meas passes),
all-pass down-weighting (<= 10 %, Random(4008)) and per-task cap (2; all-pass 1) as tools/exp031d/build_train_031d.py; the filter is F-vlm
(tools/exp008/filters.py rule): common_ok AND bf16 v2 selector score >= tau, tau = the integer whose F-vlm kept count over the pool's candidate rollouts is
closest to the F-meas kept count (ties -> higher tau). Per task the passing rollouts are ordered by score DESCENDING (ties by rollout order k0..k7, j2000..).
Scores: CK/EXP-031/r1_fvlm/bf16 + CK/EXP-031d/supp_fvlm/{a,b} vlm_scores_bf16.v2final.jsonl (same endpoint class, thinking on, T=0, budget 8).
Equal counts: per phenomenon m = min(vlm kept, the already trained meas/sim counts in --ref_dir/kept_f_meas.jsonl) (Random(4008).sample over (run, episode_id) order).
usage: python3 tools/exp031d/build_vlm_arm.py --supp exp/results/EXP-031d/supp_all/rollouts.jsonl --ref_dir exp/results/EXP-031d/train --out DIR
"""
import argparse, collections, json, os, random, re, sys

PV = os.environ.get("SRM_REPO_ROOT", "<REPO_ROOT>")
CK = os.environ.get("SRM_RUNS_ROOT", "<RUNS_ROOT>")
SEED = 4008


def order_of(run):
    m = re.search(r"-k(\d)$", run)
    if m:
        return int(m.group(1))
    m = re.search(r"-j(\d+)$", run)
    return int(m.group(1)) if m else 10 ** 6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--r1", default=PV + "/exp/results/EXP-031/r1/rollouts.jsonl")
    ap.add_argument("--supp", required=True)
    ap.add_argument("--pool", default=PV + "/docs/passk/EXP-031_682A_pool.json")
    ap.add_argument("--scores", nargs="+", default=[CK + "/EXP-031/r1_fvlm/bf16/vlm_scores_bf16.v2final.jsonl",
                                                    CK + "/EXP-031d/supp_fvlm/a/vlm_scores_bf16.v2final.jsonl",
                                                    CK + "/EXP-031d/supp_fvlm/b/vlm_scores_bf16.v2final.jsonl"])
    ap.add_argument("--ref_dir", default=PV + "/exp/results/EXP-031d/train")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    pool = json.load(open(a.pool))["pool"]
    grp_of = {t: g for g, fam in pool.items() for ts in fam.values() for t in ts}
    rows = [json.loads(l) for l in open(a.r1) if l.strip()] + [json.loads(l) for l in open(a.supp) if l.strip()]
    key = lambda r: f"{r['run']}__{r['episode_id']}"
    sc = {}
    for p in a.scores:
        for l in open(p):
            if l.strip():
                r = json.loads(l); sc[r["video_id"]] = r
    by = collections.defaultdict(list)
    n_supp = collections.Counter()
    for r in rows:
        r["_ord"] = order_of(r["run"])
        if r["task_id"] in grp_of:
            by[r["task_id"]].append(r)
            if re.search(r"-j\d+$", r["run"]):
                n_supp[r["task_id"]] += 1
        v = sc.get(key(r))
        r["vlm_score"] = (v or {}).get("vlm_score") if r.get("common_ok") else None
    # candidate rollouts of the included tasks (same inclusion as the meas/sim arms)
    incl, info = {}, {}
    for t, L in sorted(by.items()):
        g = grp_of[t]; L.sort(key=lambda r: r["_ord"])
        c = sum(1 for r in L if r.get("F_meas"))
        if g == "boundary_c1_c7":
            if n_supp[t] < 8:
                sys.exit(f"boundary task {t}: {n_supp[t]}/8 supplement rollouts")
            if not (4 <= c <= 12):
                continue
        incl[t] = L
    cand_rows = [r for L in incl.values() for r in L]
    ok = [r for r in cand_rows if r.get("common_ok")]
    missing = [key(r) for r in ok if r["vlm_score"] is None]
    n_meas = sum(1 for r in cand_rows if r.get("F_meas"))
    table = []
    for tau in range(0, 12):
        n = sum(1 for r in ok if (r["vlm_score"] or 0) >= tau)
        table.append((abs(n - n_meas), -tau, tau, n))
    tau = min(table)[2]
    sel = {}
    for t, L in incl.items():
        g = grp_of[t]; cap = 1 if g == "allpass_c8" else 2
        cand = [r for r in L if r.get("common_ok") and (r["vlm_score"] or 0) >= tau]
        cand.sort(key=lambda r: (-(r["vlm_score"] or 0), r["_ord"]))
        sel[t] = cand[:cap]
    rng = random.Random(SEED)
    ap_tasks = sorted(t for t in sel if grp_of[t] == "allpass_c8" and sel[t])
    rest = sum(len(v) for t, v in sel.items() if grp_of[t] != "allpass_c8")
    keep_n = len(ap_tasks)
    while keep_n > 0 and keep_n > 0.10 * (rest + keep_n):
        keep_n -= 1
    chosen = set(rng.sample(ap_tasks, keep_n)) if ap_tasks else set()
    for t in ap_tasks:
        if t not in chosen:
            sel[t] = []
    pooled = collections.defaultdict(list)
    for L in sel.values():
        for r in L:
            pooled[r["phenomenon"]].append(r)
    ref = collections.Counter(json.loads(l)["phenomenon"] for l in open(a.ref_dir + "/kept_f_meas.jsonl") if l.strip())
    m = {p: min(len(pooled[p]), ref[p]) for p in sorted(set(pooled) | set(ref))}
    out = []
    for p in m:
        L = sorted(pooled[p], key=lambda r: (r["run"], r["episode_id"]))
        out += random.Random(SEED).sample(L, m[p])
    out.sort(key=lambda r: (r["phenomenon"], r["run"], r["episode_id"]))
    with open(os.path.join(a.out, "kept_f_vlm.jsonl"), "w") as fh:
        for r in out:
            fh.write(json.dumps({"run": r["run"], "episode_id": r["episode_id"], "task_id": r["task_id"], "phenomenon": r["phenomenon"],
                                 "group": grp_of[r["task_id"]], "src": r.get("src"), "vlm_score": r["vlm_score"]}) + "\n")
    meas_keys = {(json.loads(l)["run"], json.loads(l)["episode_id"]) for l in open(a.ref_dir + "/kept_f_meas.jsonl") if l.strip()}
    summ = {"seed": SEED, "tau": tau, "n_meas_candidates_passing": n_meas, "tau_table": [{"tau": c[2], "F_vlm_kept": c[3], "abs_diff": c[0]} for c in sorted(table, key=lambda c: c[2])],
            "candidate_rollouts": len(cand_rows), "common_ok": len(ok), "vlm_missing": len(missing),
            "vlm_error_or_zero": sum(1 for r in ok if not r["vlm_score"]),
            "selected_before_equalising": sum(len(v) for v in sel.values()), "ref_counts_meas": dict(ref), "m_per_phenomenon": m, "final": len(out),
            "per_group": dict(collections.Counter(grp_of[r["task_id"]] for r in out)),
            "overlap_with_meas": len({(r["run"], r["episode_id"]) for r in out} & meas_keys),
            "score_histogram": dict(sorted(collections.Counter(r["vlm_score"] for r in out).items()))}
    json.dump(summ, open(os.path.join(a.out, "build_summary_vlm.json"), "w"), indent=1, ensure_ascii=False)
    print(json.dumps(summ, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
