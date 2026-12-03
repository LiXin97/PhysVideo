#!/usr/bin/env python3
"""EXP-031e training sets (control machine, read-only on the screening run dirs; 10-26; exp/queue/EXP-031e.md "training": 'hard-pool tasks, per task the screening 8 rollouts that pass the arm's filter, at most 2 per task,
ties -> lower rollout index, equal weight per task; no t31 pool mixed in'). Pool = docs/passk/EXP-031e_hard_pool_frozen.json (225 tasks, sha16 eaafcdbb15316340); candidates = the 8 screening rollouts of each task
(label.py rows of runs e31e1b*/e31e2b*-sft27_v0-j60*: first segment 4 + second segment 4).
Per arm, per task: at most 2 filter-passing rollouts ordered by the ARM'S OWN score (tools/exp031d/build_train_031d.py): meas = F_meas rows, score = rollouts 'score' (smaller better); sim = F_sim rows,
score = max scaled error of the primary sim values vs the hidden reference (smaller better); ties by rollout order (screening run name, then request seed j). vlm arm: tools/exp031d/build_vlm_arm.py style, later.
Equal counts across arms per phenomenon: m = min(meas, sim), random.Random(4008).sample over rows sorted by (run, episode_id) (filters.py rule, as 031d).
Outputs OUT/kept_f_meas.jsonl, kept_f_sim.jsonl (run, episode_id, task_id, phenomenon, src = packed tar, vlm_score None), OUT/build_summary.json; with --pack: OUT/kept_031e_<arm>.tar per arm (transcript.json, agent_meta.json, thumbs/*;
tools/exp008/e8_sft_data.py reads tars only). usage (ctl venv): python3 tools/exp031e/build_train_031e.py --out CK/EXP-031e/train [--pack]"""
import argparse, collections, json, os, random, re, subprocess, sys, tarfile, tempfile

PV = os.environ.get("SRM_REPO_ROOT", "<REPO_ROOT>"); CK = os.environ.get("SRM_RUNS_ROOT", "<RUNS_ROOT>")
sys.path.insert(0, PV + "")
from srm import scorer  # noqa: E402
SEED = 4008


def order_of(run):
    m = re.search(r"e31e([12])b(\d)-.*-j(\d+)$", run)
    return (int(m.group(1)), int(m.group(2)), int(m.group(3))) if m else (9, 9, 10 ** 6)


def sim_score(row, ref):
    prim = scorer.PRIMARY[ref["phenomenon"]]
    return max(scorer.scaled_err(q, (row.get("sim") or {}).get(q), ref["key_quantities"][q]) for q in prim)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--pack", action="store_true")
    ap.add_argument("--pool", default=PV + "/docs/passk/EXP-031e_hard_pool_frozen.json"); ap.add_argument("--data", default=PV + "/data/physspec/v1")
    a = ap.parse_args()
    pool = json.load(open(a.pool)); tasks = {t["task_id"]: t for t in pool["tasks"]}; assert len(tasks) == 225
    tmp = tempfile.mkdtemp(prefix="b31e_", dir="/tmp")
    subprocess.run([sys.executable, PV + "/tools/exp008/label.py", "--runs", "e31e[12]b*-sft27_v0-j60*", "--ck", CK + "/EXP-004", "--out", tmp], check=True, capture_output=True)
    rows = [json.loads(l) for l in open(tmp + "/rollouts.jsonl") if l.strip()]
    by = collections.defaultdict(list)
    for r in rows:
        if r["task_id"] in tasks:
            r["_ord"] = order_of(r["run"]); by[r["task_id"]].append(r)
    bad = {t: len(v) for t, v in by.items() if len(v) != 8}
    miss = sorted(set(tasks) - set(by))
    if bad or miss:
        sys.exit(f"pool tasks without exactly 8 screening rollouts: {bad} missing {miss}")
    c_chk = {t: sum(1 for r in v if r["F_meas"]) for t, v in by.items()}
    refs = {t: scorer.hidden_ref(a.data, t) for t in tasks}
    sel = {"F-meas": {}, "F-sim": {}}
    for t, L in sorted(by.items()):
        L.sort(key=lambda r: r["_ord"])
        for flt, field in (("F-meas", "F_meas"), ("F-sim", "F_sim")):
            cand = [r for r in L if r.get(field)]
            key = (lambda r: (r.get("score") if r.get("score") is not None else float("inf"), r["_ord"])) if flt == "F-meas" else (lambda r: (sim_score(r, refs[t]), r["_ord"]))
            cand.sort(key=key); sel[flt][t] = cand[:2]
    pooled = {f: collections.defaultdict(list) for f in sel}
    for f in sel:
        for t, L in sel[f].items():
            for r in L: pooled[f][r["phenomenon"]].append(r)
    phens = sorted(set(pooled["F-meas"]) | set(pooled["F-sim"]))
    mins = {p: min(len(pooled[f][p]) for f in sel) for p in phens}
    final = {}
    for f in sel:
        out = []
        for p in phens:
            L = sorted(pooled[f][p], key=lambda r: (r["run"], r["episode_id"])); out += random.Random(SEED).sample(L, mins[p])
        final[f] = sorted(out, key=lambda r: (r["phenomenon"], r["run"], r["episode_id"]))
    os.makedirs(a.out, exist_ok=True)
    tar = lambda arm: f"{a.out}/kept_031e_{arm}.tar"  # noqa: E731
    for f, arm in (("F-meas", "meas"), ("F-sim", "sim")):
        with open(f"{a.out}/kept_f_{arm}.jsonl", "w") as fh:
            for r in final[f]:
                fh.write(json.dumps({"run": r["run"], "episode_id": r["episode_id"], "task_id": r["task_id"], "phenomenon": r["phenomenon"], "family": r["task_id"][:2], "src": tar(arm), "vlm_score": None}) + "\n")
        if a.pack:
            with tarfile.open(tar(arm) + ".tmp", "w") as tf:
                for r in final[f]:
                    d, e = r["src"], r["episode_id"]
                    for fn in ("transcript.json", "agent_meta.json"): tf.add(os.path.join(d, fn), arcname=f"{e}/{fn}")
                    for fn in sorted(os.listdir(os.path.join(d, "thumbs"))): tf.add(os.path.join(d, "thumbs", fn), arcname=f"{e}/thumbs/{fn}")
            os.replace(tar(arm) + ".tmp", tar(arm))
    summ = {"seed": SEED, "pool_tasks": len(tasks), "pool_sha16": pool.get("source_pool_sha256_16"), "rollouts_read": len(rows), "pool_rollouts": sum(len(v) for v in by.values()),
            "c_of_8_matches_pool_file": sum(1 for t in tasks if c_chk[t] == tasks[t]["c_of_8"]), "c_of_8_distribution": dict(collections.Counter(c_chk.values())),
            "per_arm_selected_before_equalising": {f: sum(len(v) for v in sel[f].values()) for f in sel}, "per_arm_after_equalising": {f: len(final[f]) for f in final},
            "per_phenomenon_m": mins, "per_family_after_equalising": {f: dict(collections.Counter(r["task_id"][:2] for r in final[f])) for f in final},
            "tasks_with_kept": {f: sum(1 for t in tasks if any(r["task_id"] == t for r in final[f])) for f in final},
            "overlap_meas_sim": len({(r["run"], r["episode_id"]) for r in final["F-meas"]} & {(r["run"], r["episode_id"]) for r in final["F-sim"]}), "packed": a.pack}
    json.dump(summ, open(f"{a.out}/build_summary.json", "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
