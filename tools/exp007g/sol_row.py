#!/usr/bin/env python3
"""EXP-007g Codex + GPT-6.1 sol restricted loop test300 row, m0.1.4 / g0.1 part (numbers only; 11-05, copy of astra_row.py).
300 test tasks = e7g-sol-test2, one ok episode per task (C3-test-0023: the capacity cli_error episode is not ok and not counted). Scores = a fresh srm.scorer
pass over the whole run dir (worktree code), because the run dir scores.jsonl (07:43Z) pre-dates the reruns of C3-test-0047 / C3-test-0048 / P2-test-0025 (void_infra, same episode ids).
Pair: sol - Reconciliation (EXP-032 b8), per-task pass, task bootstrap 10,000, seed 0. Invalid turns = turn_rejected rows in traj of the 300 chosen ids (voided and rerun attempts share an id: counts for those 5 episodes mix both).
usage: sol_row.py --out exp/results/EXP-007g/sol_row.json --scores CK/EXP-007g/sol_rows/scores_rescore_<ts>.jsonl
EXP-007g "readout": the Codex + GPT-6.1 sol restricted loop row (numbers only; 10-22).
300 test tasks = e7g-astra-test (C3-test-0000..0010, 10-19) + e7g-astra-test2 (the other 289), one ok episode per task
(P2-test-0046: the rerun episode, the first one was voided by D-178 add. 21). Scores = srm.scorer scores.jsonl of each run
(m0.1.4 / g0.1, pass = every primary within tolerance AND gate pass AND measurement ok; undelivered = fail).
Pair: astra - Reconciliation (EXP-032 b8, CK/EXP-032/e32-test-restricted-b8), per-task pass, task bootstrap 10,000, seed 0,
2.5 / 97.5 percentiles (tools/exp002/sel/a1_pool_readout.py boot_idx / ci). Invalid turns = turn_rejected rows of the 300 chosen episodes.
usage: sol_row.py --out exp/results/EXP-007g/astra_row.json [--mind PATH]   (--mind: m-ind records, adds the m-ind column)
"""
import argparse, collections, glob, importlib.util, json, os, sys
import numpy as np

PV = os.environ.get("SRM_REPO_ROOT", "<REPO_ROOT>")
CK = os.environ.get("SRM_RUNS_ROOT", "<RUNS_ROOT>")
RUNS = ("e7g-sol-test2",)
B8 = f"{CK}/EXP-032/e32-test-restricted-b8"
sp = importlib.util.spec_from_file_location("a1", f"{PV}/tools/exp002/sel/a1_pool_readout.py")
A1 = importlib.util.module_from_spec(sp); sp.loader.exec_module(A1)
assert A1.NBOOT == 10000


def jl(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--mind", default=None); ap.add_argument("--scores", required=True)
    a = ap.parse_args()
    tasks = sorted(json.loads(l)["task_id"] for l in open(f"{CK}/EXP-032/e32-test-restricted-b8/scores.jsonl") if l.strip())
    assert len(tasks) == 300 and len(set(tasks)) == 300
    ok = {}
    for run in RUNS:
        for r in jl(f"{CK}/EXP-007g/{run}/demo_summary.jsonl"):
            if r["status"] == "ok":
                assert r["task_id"] not in ok, r["task_id"]
                ok[r["task_id"]] = (run, r["episode_id"], r)
    assert set(ok) == set(tasks), (len(ok), sorted(set(tasks) - set(ok))[:5])
    S = {}
    for run in RUNS:
        for r in jl(a.scores):      # rescore of the whole run dir with worktree code (the run dir scores.jsonl pre-dates 3 reruns)
            S[r["episode_id"]] = r
    rows, rej, turns, s2, pools, nodes, vers = {}, 0, 0, [], collections.Counter(), collections.Counter(), collections.Counter()
    rejected_eps = {}
    for t in tasks:
        run, ep, r = ok[t]
        sc = S[ep]; d = f"{CK}/EXP-007g/{run}/episodes/{ep}"
        bill, st = json.load(open(d + "/bill.json")), json.load(open(d + "/state.json"))
        rows[t] = {"pass": float(bool(sc["pass"])), "delivered": bool(sc.get("delivered")), "calls": sc.get("calls_used"), "run": run,
                   "episode_id": ep, "end_reason": bill.get("end_reason"), "finished_by": bill.get("finished_by")}
        pools[(run, st.get("pool"))] += 1
        for v in st["videos"].values():
            nodes[v.get("node")] += 1
        vers[(bill.get("measure_version"), bill.get("gate_version"), bill.get("code_commit"))] += 1
    chosen = {r["episode_id"] for r in rows.values()}
    for f in glob.glob(f"{CK}/EXP-007g/e7g-sol-test2/traj/*.jsonl"):
        for l in open(f):
            try:
                j = json.loads(l)
            except ValueError:
                continue
            if j.get("episode_id") not in chosen:
                continue
            if j.get("tool") == "agent_turn":
                turns += 1
            elif j.get("tool") == "turn_rejected":
                rej += 1; rejected_eps[j["episode_id"]] = rejected_eps.get(j["episode_id"], 0) + 1
                if (j.get("result_summary") or {}).get("invalid_streak", 0) >= 2:
                    s2.append(j["episode_id"])
    B = {}
    for l in jl(B8 + "/scores.jsonl"):
        B[l["task_id"]] = float(bool(l["pass"]))
    assert set(B) == set(tasks)
    x = np.array([rows[t]["pass"] for t in tasks]); y = np.array([B[t] for t in tasks]); d = x - y
    idx = A1.boot_idx(300)
    pre = sorted({t.split("-")[0] for t in tasks})
    res = {"label": "EXP-007g GPT-6.1 sol + Ours (restricted loop) test300 row (numbers only)", "tasks": 300, "n_boot": A1.NBOOT, "seed": 0,
           "m014": {"pass": int(x.sum()), "rate": round(float(x.mean()), 4), "ci95": A1.ci(x, idx),
                    "delivered": sum(r["delivered"] for r in rows.values()),
                    "not_delivered": sorted(t for t, r in rows.items() if not r["delivered"]),
                    "mean_calls": round(float(np.mean([r["calls"] or 0 for r in rows.values()])), 3),
                    "per_prefix": {p: round(float(np.mean([rows[t]["pass"] for t in tasks if t.startswith(p + "-")])), 4) for p in pre},
                    "end_reason": dict(collections.Counter(str(r["end_reason"]) for r in rows.values()).most_common())},
           "invalid_turns": {"turns": turns, "rejected": rej, "rate": round(rej / turns, 4) if turns else None,
                             "episodes_with_rejection": len(rejected_eps), "episodes_streak2": sorted(set(s2)), "by_episode": rejected_eps},
           "pair_vs_reconciliation_b8": {"b8_run": B8, "rate_b8": round(float(y.mean()), 4), "diff": round(float(d.mean()), 4),
                                         "ci95": A1.ci(d, idx), "tasks_only_sol": int(((x == 1) & (y == 0)).sum()),
                                         "tasks_only_b8": int(((x == 0) & (y == 1)).sum())},
           "merge": {"runs": {r: sum(1 for v in rows.values() if v["run"] == r) for r in RUNS},
                     "pool_per_run": {f"{k[0]}|{k[1]}": v for k, v in pools.items()},
                     "render_nodes": dict(nodes), "versions(measure,gate,code)": {"|".join(map(str, k)): v for k, v in vers.items()}},
           "voided_reruns": "see void_infra/ in the run dir (5 episodes: C3-test-0047, C3-test-0048, P1-test-0012, P1-test-0014, P2-test-0025; rerun episodes carry the same ids)",
           "notes": ["sol starts from no root program (front-line rows, 007g handover; D-327 sol test row, run e7g-sol-test2, code <RUN_COMMIT>); Reconciliation b8 starts from the shared test roots "
                     "(asymmetry noted in codex_handover.md)"]}
    if a.mind:
        res["m_ind"] = "see --mind"  # filled by the m-ind step
    tmp = a.out + ".tmp"; json.dump(res, open(tmp, "w"), indent=1, ensure_ascii=False, sort_keys=True); os.replace(tmp, a.out)
    print(json.dumps({k: res[k] for k in ("m014", "invalid_turns", "pair_vs_reconciliation_b8")}, ensure_ascii=False)[:1800])


if __name__ == "__main__":
    main()
