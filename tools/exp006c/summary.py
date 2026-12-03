"""EXP-006c readout (spec exp/queue/EXP-006c.md "readout rules", D-079): m-ind-v1.1 re-judging of the 240 test-set single-phenomenon
tasks (P1-P5; tasks_noC3.txt). Writes files only; prints structural checks, no pass rate.
Per arm (sim_only, vlm_video, measure_seq = b8, measure_seq-b4, measure_seq-b16) and task:
  m0.1.4 pass = EXP-002 test-<arm>/scores.jsonl "pass";
  m-ind pass  = delivered AND the same gate record (scores.jsonl gate_pass, not re-run) AND every primary quantity measured
                by m-ind with status ok and within the scorer tolerance of the hidden reference (unmeasurable = fail).
  Not delivered (sim_only P3-test-0004) = fail under both rulers, listed separately.
1. main: mean over the 240 tasks of m-ind pass(measure_seq) - pass(sim_only), task bootstrap 10,000 (numpy default_rng(0)
   integers(0, 240, (10000, 240)), the A1 boot_idx), 95% percentile interval.
2. the same paired difference under m0.1.4 on the same 240 tasks.
3. secondary (EXP-006 rule 2 on the 240): per-arm drop = m0.1.4 pass - m-ind pass and the paired drop difference
   measure_seq - sim_only with interval; per-arm agreement and Cohen kappa; b4 / b16 / vlm_video the same; the
   controlled-pool reference group (option a): A1's random stream replayed over all 300 tasks exactly as
   tools/exp006/ctl_ref.py (draw seed 20261010, 200 draws, b4 then b8 draws per task, b16 no draws), b8 m0.1.4 selector
   pick judged by both rulers, then restricted to the 240 tasks; single-clip pass rates of the 3,840 P1-P5 clips.
   b16 is also reported without P2-test-0008 / P5-test-0017 (re-rendered clips whose sha differs, D-060); the m-ind
   judgments of those 2 clips are listed.
usage: python3 tools/exp006c/summary.py --mind <RUNS_ROOT>/EXP-006c/mind_test_p15.jsonl --out exp/results/EXP-006c
"""
import argparse
import importlib.util
import json
import os
import sys

import numpy as np

PV = os.environ.get("SRM_REPO_ROOT", "<REPO_ROOT>")
C = (os.environ.get("SRM_RUNS_ROOT", "<RUNS_ROOT>") + "/EXP-002/test")
CK2 = (os.environ.get("SRM_RUNS_ROOT", "<RUNS_ROOT>") + "/EXP-002")
sys.path.insert(0, os.path.join(PV, "code"))
from srm.consts import PRIMARY  # noqa: E402
from srm.tolerance import within  # noqa: E402

sp = importlib.util.spec_from_file_location("a1", os.path.join(PV, "tools/exp002/sel/a1_pool_readout.py"))
A1 = importlib.util.module_from_spec(sp)
sp.loader.exec_module(A1)

ARMS = ("sim_only", "vlm_video", "measure_seq", "measure_seq-b4", "measure_seq-b16")
SHA_DIFF = ("P2-test-0008", "P5-test-0017")


def kq(t):
    return json.load(open(f"{PV}/data/physspec/v1/hidden/test/{t}.json"))["key_quantities"]


def ind_ok(rec, t, phen):
    if rec is None:
        return False
    q, ref = rec.get("quantities") or {}, kq(t)
    return all((q.get(n) or {}).get("status") == "ok" and within(n, q[n]["value"], ref[n]) for n in PRIMARY[phen])


def kappa(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    po = float(np.mean(x == y))
    pe = float(np.mean(x) * np.mean(y) + (1 - np.mean(x)) * (1 - np.mean(y)))
    return round((po - pe) / (1 - pe), 4) if pe < 1 else None


def paired(a, b, idx):
    d = np.asarray(a, float) - np.asarray(b, float)
    return {"mean": round(float(d.mean()), 4), "ci95": A1.ci(d, idx)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mind", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    keep = sorted(l.strip().rsplit("/", 1)[-1][:-5] for l in open(f"{C}/tasks_noC3.txt") if l.strip())  # json paths -> ids
    mind = {}
    for l in open(a.mind):
        r = json.loads(l)
        mind[r["video_id"]] = r
    items = {(r["task_id"], r["arm"]): r for r in map(json.loads, open(f"{PV}/exp/results/EXP-006/rescore_items.jsonl"))}
    per_task, checks = {t: {} for t in keep}, {"n_tasks": len(keep), "n_mind_records": len(mind)}
    not_delivered, missing_mind = [], []
    for arm in ARMS:
        sc = {r["task_id"]: r for r in map(json.loads, open(f"{CK2}/test-{arm}/scores.jsonl"))}
        for t in keep:
            s, it = sc[t], items[(t, arm)]
            phen = s["phenomenon"]
            if not s["delivered"] or not it.get("video_id"):
                not_delivered.append(dict(task_id=t, arm=arm, delivered=s["delivered"], video_id=it.get("video_id")))
                rec = None
            else:
                rec = mind.get(f"{arm}__{it['video_id']}")
                if rec is None:
                    missing_mind.append(dict(task_id=t, arm=arm, video_id=it["video_id"]))
            ip = bool(s["delivered"] and it.get("video_id") and s["gate_pass"] and ind_ok(rec, t, phen))
            per_task[t][arm] = {"m014": bool(s["pass"]), "mind": ip, "phenomenon": phen,
                                "mind_status": None if rec is None else {n: (rec.get("quantities", {}).get(n) or {}).get("status")
                                                                         for n in PRIMARY[phen]}}
    idx = A1.boot_idx(len(keep))
    col = lambda arm, k, ts=keep: [float(per_task[t][arm][k]) for t in ts]  # noqa: E731
    res = {"rule1_main_mind_measure_seq_minus_sim_only_b8": paired(col("measure_seq", "mind"), col("sim_only", "mind"), idx),
           "rule2_m014_measure_seq_minus_sim_only_b8": paired(col("measure_seq", "m014"), col("sim_only", "m014"), idx)}
    arms = {}
    for arm in ARMS:
        m, i = col(arm, "m014"), col(arm, "mind")
        arms[arm] = {"pass_m014": round(float(np.mean(m)), 4), "pass_mind": round(float(np.mean(i)), 4),
                     "drop": paired(m, i, idx), "agreement": round(float(np.mean(np.equal(m, i))), 4), "kappa": kappa(m, i)}
    res["rule3_per_arm"] = arms
    drop = lambda arm: np.asarray(col(arm, "m014")) - np.asarray(col(arm, "mind"))  # noqa: E731
    res["rule3_drop_diff_measure_seq_minus_sim_only"] = paired(drop("measure_seq"), drop("sim_only"), idx)
    ts16 = [t for t in keep if t not in SHA_DIFF]
    idx16 = A1.boot_idx(len(ts16))
    res["b16_without_sha_diff_tasks"] = {
        "n_tasks": len(ts16), "pass_m014": round(float(np.mean(col("measure_seq-b16", "m014", ts16))), 4),
        "pass_mind": round(float(np.mean(col("measure_seq-b16", "mind", ts16))), 4),
        "mind_b16_minus_sim_only": paired(col("measure_seq-b16", "mind", ts16), col("sim_only", "mind", ts16), idx16)}
    res["sha_diff_clips_mind"] = {t: per_task[t]["measure_seq-b16"] for t in SHA_DIFF}
    res["not_delivered"] = not_delivered
    checks["missing_mind_records_for_delivered"] = len(missing_mind)

    # controlled-pool reference group, option a (replay over 300 tasks, then restrict)
    args = argparse.Namespace(data=os.path.join(PV, "data/physspec/v1"), k=16, id_fmt="{t}__ctl{k}", missing="drop")
    meas, gate = A1.rd([f"{C}/ctl/meas_ctl.jsonl"]), A1.rd([f"{C}/ctl/gate_ctl.jsonl"])
    wmr, vlm = A1.rd([f"{C}/ctl/wmrL_ctl.jsonl"]), A1.rd([f"{C}/ctl/vlm_scores.jsonl"])
    tasks = sorted(json.load(open(l.strip()))["task_id"] for l in open(f"{C}/tasks_all.txt") if l.strip())
    rng = np.random.default_rng(20261010)
    rows, sm, si, nctl = [], [], [], 0
    for t in tasks:
        Cs = A1.candidates(args, t, meas, gate, wmr, vlm)
        mp = {c["video_id"]: bool(c["gate"] and ind_ok(mind.get(c["video_id"]), t, c["phenomenon"])) for c in Cs}
        if t in keep:
            sm += [float(c["pass"]) for c in Cs]
            si += [float(mp[c["video_id"]]) for c in Cs]
            nctl += sum(c["video_id"] in mind for c in Cs)
        row = {"task_id": t}
        for b in (4, 8, 16):
            if b >= len(Cs):
                continue
            am = ai = 0.0
            for _ in range(200):
                S = [Cs[i] for i in sorted(rng.choice(len(Cs), size=b, replace=False))]
                if b != 8:
                    continue
                m = min(S, key=lambda c: (c["sel_measure"], -c["conf"], c["k"]))
                am += float(m["pass"])
                ai += float(mp[m["video_id"]])
            if b == 8:
                row["b8_measure_m014"], row["b8_measure_mind"] = am / 200, ai / 200
        rows.append(row)
    checks["ctl_self_check_a1_b8_measure_300"] = round(float(np.mean([r["b8_measure_m014"] for r in rows])), 3) == 0.863
    checks["ctl_clips_p15"], checks["ctl_mind_records_p15"] = len(sm), nctl
    R = [r for r in rows if r["task_id"] in set(keep)]
    M, I = [r["b8_measure_m014"] for r in R], [r["b8_measure_mind"] for r in R]
    res["rule3_ctl_ref_b8_measure_pick"] = {"n_tasks": len(R), "pass_m014": round(float(np.mean(M)), 4),
                                            "pass_mind": round(float(np.mean(I)), 4), "drop": paired(M, I, idx)}
    res["rule3_ctl_single_clip"] = {"n_clips": len(sm), "pass_m014": round(float(np.mean(sm)), 4),
                                    "pass_mind": round(float(np.mean(si)), 4)}
    res["checks"] = checks
    os.makedirs(a.out, exist_ok=True)
    for name, obj in (("summary.json", res), ("per_task.json", {"per_task": per_task, "ctl_rows": R})):
        p = os.path.join(a.out, name)
        json.dump(obj, open(p + ".tmp", "w"), indent=1, ensure_ascii=False)
        os.replace(p + ".tmp", p)
    print(json.dumps(checks))


if __name__ == "__main__":
    main()
