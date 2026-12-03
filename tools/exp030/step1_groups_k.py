"""EXP-030 step 1 (exp/queue/EXP-030.md, D-154: k and S_err exactly as EXP-019b / D-142 add. 1; copy of tools/exp019b/step1_groups_k.py with paths only changed; CPU only, 0 model / GPU / generator calls): is each pool program right?

Same k as EXP-019 (tools/exp019/step1_groups_k.py; srm.consts / srm.tolerance unchanged since then).
Reads ONLY the 030 controlled-pool plan output and the PhysSpec task files -- no agent episode, no measure_seq file:
  CK/EXP-030/ctl/programs.jsonl                                   800 programs: task_id, p (slot 0-3), sim_id, planner_episode_id
  CK/EXP-030/t30-ctl-plan/episodes/{planner_episode_id}/sims/{sim_id}.json   the program's sim record (key_quantities)
  data/physspec/v1/{visible,hidden}/t30/{t}.json                   phenomenon / hidden reference key_quantities
  CK/EXP-030/tasks_all.txt                                        the 200 tasks (absolute paths of the visible files)
A program is right <=> every primary quantity of the phenomenon (srm.consts.PRIMARY) taken from the sim record is within
tolerance (srm.tolerance.within) of the hidden reference. No video gate. Empty key_quantities / a missing primary = wrong
(D-142 add. 1: an empty value is a planning failure, k is still computed). k = right programs of the task (0-4).
Groups (spec, fixed): S_err = {k <= 2}; also k <= 1, k = 2, k >= 3, k = 4.
Stop (spec + D-142 add. 1, literal): "k cannot be computed" only for a missing program slot, a missing sim record or a failed
sim (record ok = false); more than 10 % of the 800 programs -> exit 3, report to research.
Extra reports (D-142 add. 1): programs with empty / missing-primary quantities split by phenomenon (compound / collision), and
the EXP-019 strict share (empty values also counted as "cannot compute").
usage: python3 tools/exp030/step1_groups_k.py --out exp/results/EXP-030/groups_k.json"""
import argparse
import collections
import hashlib
import json
import os
import subprocess
import sys

PV = os.environ.get("SRM_REPO_ROOT", "<REPO_ROOT>")
CK = (os.environ.get("SRM_RUNS_ROOT", "<RUNS_ROOT>") + "/EXP-030")
DATA = f"{PV}/data/physspec/v1"
PROGS = f"{CK}/ctl/programs.jsonl"
TASKS = f"{CK}/tasks_all.txt"
EPS = f"{CK}/t30-ctl-plan/episodes"
sys.path.insert(0, f"{PV}")
from srm.consts import PRIMARY  # noqa: E402
from srm.tolerance import within  # noqa: E402


def md5(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    tasks = sorted(json.load(open(l.strip()))["task_id"] for l in open(TASKS) if l.strip())
    progs_by = collections.defaultdict(dict)
    dup = []
    for l in open(PROGS):
        if l.strip():
            r = json.loads(l)
            if r["p"] in progs_by[r["task_id"]]:
                dup.append([r["task_id"], r["p"]])
            progs_by[r["task_id"]][r["p"]] = r
    rows, cnt, kq_mismatch = [], collections.Counter(), []
    for t in tasks:
        phen = json.load(open(f"{DATA}/visible/t30/{t}.json"))["phenomenon"]
        hkq = json.load(open(f"{DATA}/hidden/t30/{t}.json"))["key_quantities"]
        progs = []
        for s in range(4):
            pr = progs_by[t].get(s)
            sid = (pr or {}).get("sim_id")
            p = f"{EPS}/{pr['planner_episode_id']}/sims/{sid}.json" if pr and sid else None
            rec = json.load(open(p)) if p and os.path.isfile(p) else None
            kq = (rec or {}).get("key_quantities") or {}
            status = ("no_program" if pr is None else "absent" if rec is None else "sim_failed" if not rec.get("ok") else
                      "empty_kq" if not kq else "missing_primary" if any(kq.get(n) is None for n in PRIMARY[phen]) else "ok")
            cnt[status] += 1
            right = status == "ok" and all(within(n, kq.get(n), hkq[n]) for n in PRIMARY[phen])
            # programs.jsonl keeps kq rounded to 4 dp; the sim record (what EXP-019 read) is authoritative. Flag anything
            # beyond rounding, and any program whose verdict would flip on the rounded values.
            pkq = (pr or {}).get("key_quantities") or {}
            if rec is not None and (set(pkq) != set(kq) or any(
                    abs(pkq[n] - kq[n]) > 1e-3 * max(abs(kq[n]), 1e-9) for n in kq
                    if isinstance(kq[n], (int, float)) and isinstance(pkq.get(n), (int, float)))):
                kq_mismatch.append([t, s, sid])
            if status == "ok" and right != all(pkq.get(n) is not None and within(n, pkq.get(n), hkq[n]) for n in PRIMARY[phen]):
                cnt["verdict_flips_on_rounded_kq"] += 1
            progs.append({"slot": s, "sim_id": sid, "record": status, "right": right,
                          "sim": {n: kq.get(n) for n in PRIMARY[phen]}})
        rows.append({"task_id": t, "phenomenon": phen, "k": sum(p["right"] for p in progs),
                     "ref": {n: hkq[n] for n in PRIMARY[phen]}, "programs": progs})
    K = collections.Counter(r["k"] for r in rows)
    groups = {"S_err": [r["task_id"] for r in rows if r["k"] <= 2],
              "k<=1": [r["task_id"] for r in rows if r["k"] <= 1],
              "k=2": [r["task_id"] for r in rows if r["k"] == 2],
              "k>=3": [r["task_id"] for r in rows if r["k"] >= 3],
              "k=4": [r["task_id"] for r in rows if r["k"] == 4]}
    by_phen = {g: dict(sorted(collections.Counter(r["phenomenon"] for r in rows if r["task_id"] in set(ids)).items()))
               for g, ids in groups.items()}
    n_prog = 4 * len(rows)
    cannot = cnt["no_program"] + cnt["absent"] + cnt["sim_failed"]
    empty_by_phen = {ph: {st: sum(p["record"] == st for r in rows if r["phenomenon"] == ph for p in r["programs"])
                          for st in ("empty_kq", "missing_primary")} for ph in sorted({r["phenomenon"] for r in rows})}
    s_err_ids = set(groups["S_err"])
    commit = subprocess.run(["git", "-C", PV, "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    res = {"exp": "EXP-030", "part": "step 1", "script": "tools/exp030/step1_groups_k.py", "repo_head": commit,
           "rule": "program right <=> all PRIMARY[phenomenon] sim key_quantities within tolerance (srm.tolerance.within) "
                   "of the hidden reference; no video gate; empty kq / missing primary = wrong (same k as EXP-019)",
           "inputs_md5": {"programs": md5(PROGS), "tasks_all": md5(TASKS)},
           "n_tasks": len(rows), "n_programs": n_prog,
           "records": dict(sorted(cnt.items())),
           "cannot_compute": cannot, "cannot_compute_share": round(cannot / n_prog, 4),
           "strict_share_empty_counted": round((cannot + cnt["empty_kq"] + cnt["missing_primary"]) / n_prog, 4),
           "empty_by_phenomenon": empty_by_phen,
           "tasks_with_any_empty": sum(any(p["record"] in ("empty_kq", "missing_primary") for p in r["programs"]) for r in rows),
           "S_err_tasks_with_any_empty": sum(any(p["record"] in ("empty_kq", "missing_primary") for p in r["programs"])
                                             for r in rows if r["task_id"] in s_err_ids),
           "duplicate_slots": dup, "kq_mismatch_programs_vs_record": kq_mismatch,
           "k_counts": {str(k): K.get(k, 0) for k in range(5)},
           "k_counts_by_phenomenon": {p: {str(k): sum(r["k"] == k for r in rows if r["phenomenon"] == p) for k in range(5)}
                                      for p in sorted({r["phenomenon"] for r in rows})},
           "S_err_rule": "k<=2 (fixed by spec)",
           "group_sizes": {g: len(v) for g, v in groups.items()}, "group_phenomena": by_phen,
           "S_err_share": round(len(groups["S_err"]) / len(rows), 4),
           "groups": groups, "per_task": rows}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out + ".tmp", "w") as f:
        json.dump(res, f, indent=1)
    os.replace(a.out + ".tmp", a.out)
    print(json.dumps({k: v for k, v in res.items() if k not in ("groups", "per_task")}, indent=1))
    if dup:
        sys.exit(2)
    if cannot > 0.10 * n_prog:
        print(f"STOP: {cannot}/{n_prog} programs where k cannot be computed (> 10 %)")
        sys.exit(3)


if __name__ == "__main__":
    main()
