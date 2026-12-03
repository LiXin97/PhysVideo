"""D-105 shared loader (report only; no model, GPU or generator calls).
Builds the EXP-002 test controlled pool (300 tasks x 16 clips) with every per-clip field the three D-105 re-analyses
need, using the existing modules imported by path so the rules are the same code:
  pass / gate / sel_measure / conf / wmr / vlm (397B)   tools/exp002/sel/a1_pool_readout.py candidates() (A1)
  within_all / s1 / s1_in / vlm61 / s2                  tools/exp007b/readout.py main() augmentation, re-created line
                                                        by line (it is inline in main()); sim_check() imported
  mind = gate AND m-ind-v1.1 ok within tolerance of the hidden reference
                                                        tools/exp006c/summary.py ind_ok() (as its controlled-pool
                                                        reference group); None outside the 240 P1-P5 tasks
  stop_vis = gate AND every primary status ok AND within tolerance of the VISIBLE target
                                                        = srm/tools_api.py Episode.target_value()[0], the
                                                        measure_seq auto-stop
The candidate pool uses A1's ctl readout settings (k 16, id_fmt {t}__ctl{k}, missing drop), as a1_ctl.json and
EXP-007b readout_wmr."""
import argparse
import hashlib
import importlib.util
import json
import math
import os
import sys

import numpy as np

PV = os.environ.get("SRM_REPO_ROOT", "<REPO_ROOT>")
CK = os.environ.get("SRM_RUNS_ROOT", "<RUNS_ROOT>")
C2 = f"{CK}/EXP-002"
D = f"{C2}/test/ctl"
DRAW_SEED = 20261010
DRAWS = 200
BS = (4, 8, 16)

INPUTS = {
    "meas_ctl": f"{D}/meas_ctl.jsonl", "gate_ctl": f"{D}/gate_ctl.jsonl", "wmrL_ctl": f"{D}/wmrL_ctl.jsonl",
    "vlm_scores_397b": f"{D}/vlm_scores.jsonl", "items_ctl": f"{D}/items.jsonl",
    "vlm61_low": f"{PV}/exp/results/EXP-007/test_scores_ctl.jsonl",
    "s2_judge_calls": f"{PV}/exp/results/EXP-007b/judge_calls_test.jsonl",
    "mind": f"{CK}/EXP-006c/mind_test_p15.jsonl",
    "tasks_all": f"{C2}/test/tasks_all.txt", "tasks_240": f"{C2}/test/tasks_noC3.txt",
}


def load(name, path):
    sp = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


R7 = load("d105_exp007b_readout", f"{PV}/tools/exp007b/readout.py")
A1 = R7.A1
S6 = load("d105_exp006c_summary", f"{PV}/tools/exp006c/summary.py")
from srm.consts import PRIMARY  # noqa: E402  (path inserted by the modules above)
from srm.tolerance import scaled_err, within  # noqa: E402


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def wjson(p, obj):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p + ".tmp", "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(p + ".tmp", p)


def wlines(p, rows):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p + ".tmp", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    os.replace(p + ".tmp", p)


def task_ids(path):
    return sorted(json.load(open(l.strip()))["task_id"] for l in open(path) if l.strip())


def load_mind():
    out = {}
    for l in open(INPUTS["mind"]):
        if l.strip():
            r = json.loads(l)
            out[r["video_id"]] = {"quantities": r.get("quantities")}   # only what ind_ok reads
    return out


def build_pool(mind=None):
    """returns tasks (sorted 300), keep (sorted 240), pools {task: [candidate dicts]}, checks."""
    a = argparse.Namespace(split="test", judge="gpt-6.1-sol", s2_version="v0", data=os.path.join(PV, "data", "physspec", "v1"),
                           k=16, id_fmt="{t}__ctl{k}", missing="drop", prefix=[])
    rd = R7.rd
    meas, gate, wmr, vlm = rd([INPUTS["meas_ctl"]]), rd([INPUTS["gate_ctl"]]), rd([INPUTS["wmrL_ctl"]]), rd([INPUTS["vlm_scores_397b"]])
    items = {json.loads(l)["video_id"]: json.loads(l) for l in open(INPUTS["items_ctl"]) if l.strip()}
    v61 = {}
    for l in open(INPUTS["vlm61_low"]):
        if l.strip():
            r = json.loads(l)
            v61[r["video_id"]] = r
    s2 = {}
    for l in open(INPUTS["s2_judge_calls"]):
        if l.strip():
            r = json.loads(l)
            if r.get("kind") == "formal" and r["judge"] == a.judge and r.get("version") == a.s2_version and r["split"] == a.split:
                s2[r["video_id"]] = r
    sc = R7.sim_check(a.split, items)
    tasks = task_ids(INPUTS["tasks_all"])
    keep = task_ids(INPUTS["tasks_240"])
    ks = set(keep)
    mind = load_mind() if mind is None else mind
    pools, n_mind_missing = {}, 0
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
            # D-105 additions
            c["stop_vis"] = bool(c["gate"]) and all((mq.get(n) or {}).get("status") == "ok"
                                                    and within(n, (mq.get(n) or {}).get("value"), tgt[n]) for n in PRIMARY[phen])
            if t in ks:
                rec = mind.get(c["video_id"])
                n_mind_missing += rec is None
                c["mind"] = bool(c["gate"] and S6.ind_ok(rec, t, phen))
            else:
                c["mind"] = None
        pools[t] = C
    checks = {"n_tasks": len(tasks), "n_tasks_240": len(keep), "n_clips": sum(len(C) for C in pools.values()),
              "n_clips_240": sum(len(pools[t]) for t in keep), "mind_records_missing_240": n_mind_missing,
              "keep_subset_of_all": ks <= set(tasks)}
    return tasks, keep, pools, checks


def check_sim_check(pools):
    """S1 per clip vs EXP-007b's own sim_check_test.jsonl (its output file; must agree exactly)."""
    ref = {json.loads(l)["video_id"]: json.loads(l) for l in open(f"{PV}/exp/results/EXP-007b/sim_check_test.jsonl") if l.strip()}
    bad = 0
    for C in pools.values():
        for c in C:
            r = ref.get(c["video_id"])
            s1 = c["s1"] if math.isfinite(c["s1"]) else None
            bad += r is None or r["s1"] != s1 or r["s1_in"] != c["s1_in"]
    return {"n_ref": len(ref), "mismatch": bad}


def check_a1_clips(pools):
    """pass / gate / sel_measure per clip vs EXP-002 test a1_ctl_clips.jsonl (A1's own clip dump)."""
    ref = {json.loads(l)["video_id"]: json.loads(l) for l in open(f"{PV}/exp/results/EXP-002/test/a1_ctl_clips.jsonl") if l.strip()}
    bad = 0
    for C in pools.values():
        for c in C:
            r = ref.get(c["video_id"])
            sm = c["sel_measure"] if math.isfinite(c["sel_measure"]) else None
            bad += r is None or r["pass"] != c["pass"] or r["gate"] != c["gate"] or r["sel_measure"] != sm
    return {"n_ref": len(ref), "mismatch": bad}


def mean_ci(x, idx):
    return {"mean": round(float(np.mean(x)), 4), "ci95": A1.ci(x, idx)}
