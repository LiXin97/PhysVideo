#!/usr/bin/env python3
"""EXP-045 paper-protocol eval readout (11-03; control machine, read-only; exp/queue/EXP-045.md readout rule 4 last item, the authors' order (1)).
Setting: temperature 0, 20-step render, budget 8, ONE episode per task, 76 tasks (t43hs 40 + C2-sel 36), arms R2 seeds 0/1/2 and sft27_v0 (runs e45t0-*, sealed render-seed table sha16 488c7e05d9369631).
Input: label.py rollouts.jsonl of the four runs. Reports raw numbers, applies no verdict. Paired difference = per task (mean of the 3 R2 seeds) - (v0 episode); task bootstrap 10,000, numpy default_rng(0), 95 % percentile.
A run must have exactly one finished episode for each of the 76 tasks, otherwise the script stops.
usage: python3 -I tools/exp045/t0/e45t0_readout.py --labels DIR_WITH_rollouts.jsonl --out exp/results/EXP-045/t0/e45t0_readout.json"""
import argparse, json, sys
import numpy as np
PV = __import__("os").environ.get("SRM_REPO_ROOT", "<REPO_ROOT>"); R = f"{PV}/exp/results/EXP-045"
tid = lambda l: l.strip().rsplit("/", 1)[-1].removesuffix(".json")
H = [tid(l) for l in open(f"{R}/t43hs_tasks.txt") if l.strip()]; S = [tid(l) for l in open(f"{R}/c2sel36_tasks.txt") if l.strip()]
assert len(H) == 40 and len(S) == 36 and not set(H) & set(S)
T = H + S
ARMS = ["r2_s0", "r2_s1", "r2_s2", "sft27_v0"]
FIELDS = ("F_meas", "F_sim", "f_meas_raw", "f_sim_raw", "common_ok", "delivered", "gate_pass")


def load(path):
    seen, E = set(), {a: {} for a in ARMS}
    for l in open(path):
        if not l.strip(): continue
        r = json.loads(l)
        for a in ARMS:
            if r["run"] == f"e45t0-{a}":
                k = (r["run"], r["episode_id"])
                if k in seen: continue
                seen.add(k)
                if r["task_id"] in E[a]: sys.exit(f"STOP: {a} has two episodes for {r['task_id']}")
                E[a][r["task_id"]] = r
    for a in ARMS:
        miss = [t for t in T if t not in E[a]]; extra = [t for t in E[a] if t not in T]
        if miss or extra: sys.exit(f"STOP: {a} missing {len(miss)} tasks, {len(extra)} extra")
    return E


def boot(d, B=10000):
    rng = np.random.default_rng(0); d = np.asarray(d, float); n = len(d)
    ms = np.array([d[rng.integers(0, n, n)].mean() for _ in range(B)])
    return {"mean": round(float(d.mean()), 5), "lo": round(float(np.percentile(ms, 2.5)), 5), "hi": round(float(np.percentile(ms, 97.5)), 5), "n_tasks": n}


def vec(E, a, f, tasks): return np.array([1.0 if str(E[a][t][f]) == "True" else 0.0 for t in tasks])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--labels", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
    E = load(f"{a.labels}/rollouts.jsonl")
    sets = {"t43hs40": H, "c2sel36": S, "pooled76": T}
    res = {"spec": "exp/queue/EXP-045.md 读数规则 4 (paper-protocol eval); order (1) of research 11-03", "setting": "T=0, 20 steps, budget 8, 1 episode/task, 76 tasks", "bootstrap": "10,000, default_rng(0), task resample, 95 % percentile",
           "arms": {}, "paired": {}, "per_seed_vs_v0": {}}
    for arm in ARMS:
        res["arms"][arm] = {}
        for sn, ts in sets.items():
            row = {f: {"k": int(vec(E, arm, f, ts).sum()), "n": len(ts), "rate": round(float(vec(E, arm, f, ts).mean()), 5)} for f in FIELDS}
            row["mean_calls"] = round(float(np.mean([E[arm][t]["calls_used"] for t in ts])), 4)
            for ill in ("illegal_A", "illegal_B", "illegal_S"):
                row[ill + "_episodes"] = int(sum(E[arm][t][ill] > 0 for t in ts))
            row["f_meas_pass_but_f_sim_fail"] = int(sum(str(E[arm][t]["F_meas"]) == "True" and str(E[arm][t]["F_sim"]) != "True" for t in ts))
            res["arms"][arm][sn] = row
    for f in ("F_meas", "F_sim"):
        for sn, ts in sets.items():
            r2 = np.mean([vec(E, s, f, ts) for s in ARMS[:3]], axis=0); v0 = vec(E, "sft27_v0", f, ts)
            res["paired"][f"{f}.{sn}"] = {"R2_mean_of_3_seeds": round(float(r2.mean()), 5), "v0": round(float(v0.mean()), 5), "diff": boot(r2 - v0)}
            for s in ARMS[:3]:
                res["per_seed_vs_v0"][f"{f}.{sn}.{s}"] = boot(vec(E, s, f, ts) - v0)
    res["note"] = "raw numbers only; no verdict applied. v0 episodes: " + str(len(E["sft27_v0"]))
    tmp = a.out + ".tmp"; json.dump(res, open(tmp, "w"), indent=1); import os; os.replace(tmp, a.out)
    for sn in sets:
        p = res["paired"][f"F_meas.{sn}"]; print(sn, "F_meas R2", p["R2_mean_of_3_seeds"], "v0", p["v0"], "diff", p["diff"]["mean"], p["diff"]["lo"], p["diff"]["hi"])


if __name__ == "__main__": main()
