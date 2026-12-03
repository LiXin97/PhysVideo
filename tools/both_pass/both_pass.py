#!/usr/bin/env python3
"""Both-checker column for tab:main (D-221 add. 3, 2026-10-23). Rule written before any conjunction was computed:
 main column = single-event tasks (P1-P5): m0.1.4 AND m-ind-v1.1 both judge the DELIVERED clip as passed (vs the hidden reference, gate included as in each ruler's own
                 pass); unmeasurable / no clip / lost clip = not passed; denominator = all single-event tasks of the row.
 second column (supp only; m-alt-v2 = 'the second measurer') = ALL tasks: m0.1.4 AND m-alt-v2 both pass. Needs m-alt-v2 readings (stage 2; --malt FILE jsonl: video_id/row/task_id, status, values).
  row differences: paired by task, bootstrap 10,000, seed 0, 95 % interval (percentile).
Sources are adapters that return one per-clip table: rows = [{row, task_id, phenomenon, single, delivered, m014, mind, malt(None|bool), malt_measurable}].
  test300 (EXP-032 dir): exp/results/EXP-032/mind_006c_v2/per_task_b16_b4_b8_vlm_b8.json (m014 / mind per arm for the 240 single-event tasks) + EXP-024/r3 csv (sim-only + measurement selection);
  test2   (EXP-034 dir): exp/results/EXP-034/arm_table.jsonl (m0.1.4 pass) + CK/EXP-034/rulers/mind_e34.jsonl (m-ind readings of delivered single-event clips; pass computed vs hidden).
Pool rows (D-221 add. 4): Controlled render single sample / best of 8 (measurement = oracle) = EXPECTED both-pass over the pool exactly as the main-table pool reading (single sample: mean over the 16 clips;
best of 8: exact measure_probs of paper/tools/make_main_table.py, selector = m0.1.4 sel_measure / confidence / k, picked clip must pass m0.1.4 and m-ind); per-task expectations enter the paired bootstrap.
T2V pool rows have NO m-ind readings (never measured): reported as missing with their clip count, not computed.
Sensitivity (descriptive, D-199 supplement rule, D-221 add. 4): clips lost with a reclaimed node = 'missing': main rule counts them as not passed; also reported: tasks dropped from BOTH arms of a pair, missing = all not passed, missing = all passed.
Entry for the D-219 re-run (V1 / V2): --sources JSON file overriding the paths (keys per_task_json, r3_csv, arm_table, mind_jsonl, malt_jsonl) and --tag for the output names.
usage: python3 tools/both_pass/both_pass.py --set test300|test2 [--sources FILE] [--malt FILE] [--out DIR] [--tag TAG]"""
import argparse, collections, csv, json, os, sys

import numpy as np

PV = os.environ.get("SRM_REPO_ROOT", "<REPO_ROOT>")
CK = os.environ.get("SRM_RUNS_ROOT", "<RUNS_ROOT>")
sys.path.insert(0, f"{PV}")
from srm.consts import PRIMARY  # noqa: E402
from srm.tolerance import within  # noqa: E402

DEFAULTS = {
    "per_task_json": f"{PV}/exp/results/EXP-032/mind_006c_v2/per_task_b16_b4_b8_vlm_b8.json",
    "r3_csv": f"{PV}/exp/results/EXP-024/r3/r3_per_task_table.csv",
    "arm_table": f"{PV}/exp/results/EXP-034/arm_table_v2.jsonl",
    "simpick_mind": f"{CK}/EXP-034/rulers/simpick_mind.jsonl",
    "missing34": f"{PV}/exp/results/EXP-034/missing_delivered_clips.json",
    "ctl_clips": f"{PV}/exp/results/EXP-002/test/a1_ctl_clips.jsonl",
    "t2v_clips": f"{PV}/exp/results/EXP-002/test/a1_t2v_clips.jsonl",
    "mind_p15": f"{CK}/EXP-006c/mind_test_p15.jsonl",
    "hidden_test": f"{PV}/data/physspec/v1/hidden/test",
    "mind_jsonl": f"{CK}/EXP-034/rulers/mind_e34.jsonl",
    "hidden_data": f"{PV}/data/physspec/v1",
}
# row label -> source key (test300)
ROWS300 = [("Simulation-only", "sim_only"), ("+ measurement selection", "@r3"), ("Video-VLM (locked)", "vlm-locked-vlm_b8"), ("Reconciliation (locked)", "A-locked-b8"),
           ("w/ control edits (measure_seq)", "measure_seq"), ("Video-VLM, with control edits", "vlm_video"),
           ("Controlled render, single sample", "@ctl1"), ("Controlled render, best of 8 (oracle)", "@ctl8")]
ROWS2 = [("Simulation-only", "sim_only"), ("Video-VLM (locked)", "restricted_vlm_video"), ("Reconciliation (locked)", "restricted"), ("w/ control edits (measure_seq)", "measure_seq")]
LOSTKEY300 = {"Reconciliation (locked)": "A-locked-b8", "Video-VLM (locked)": "vlm-locked-vlm_b8"}


def single(task_id):
    return task_id.split("-")[0] in ("P1", "P2", "P3", "P4", "P5")


def ind_ok(rec, hidden, phen):
    if rec is None or rec.get("error"):
        return False
    q = rec.get("quantities") or {}
    return all((q.get(n) or {}).get("status") == "ok" and within(n, q[n]["value"], hidden[n]) for n in PRIMARY[phen])


def ctl_pool(S):
    """per-task expected m0.1.4 / m-ind / both for the controlled-render pool (240 single-event tasks), single sample and best of 8 (exact measure_probs)."""
    from math import comb, inf
    mind = {}
    for l in open(S["mind_p15"]):
        r = json.loads(l)
        mind[r["video_id"]] = r
    by = collections.defaultdict(list)
    for l in open(S["ctl_clips"]):
        c = json.loads(l)
        if c["present"] and single(c["task_id"]):
            by[c["task_id"]].append(c)
    out1, out8 = [], []
    for t in sorted(by):
        cs = sorted(by[t], key=lambda c: c["k"])
        hid = json.load(open(f"{S['hidden_test']}/{t}.json"))
        phen = cs[0]["phenomenon"]
        mp = [bool(c["gate"] and ind_ok(mind.get(c["video_id"]), hid["key_quantities"], hid["phenomenon"])) for c in cs]
        m14 = [bool(c["pass"]) for c in cs]
        n, k = len(cs), 8
        assert n >= k and n == 16, (t, n)
        order = sorted(range(n), key=lambda i: (inf if cs[i]["sel_measure"] is None else cs[i]["sel_measure"], -(cs[i].get("conf") or 0.0), cs[i]["k"]))
        pr = [0.0] * n
        for r, i in enumerate(order):
            pr[i] = comb(n - 1 - r, k - 1) / comb(n, k)
        out1.append({"task_id": t, "phenomenon": phen, "m014": float(np.mean(m14)), "mind": float(np.mean(mp)), "both": float(np.mean([a and b for a, b in zip(m14, mp)])), "n_clips": n,
                     "missing_mind": sum(c["video_id"] not in mind for c in cs)})
        out8.append({"task_id": t, "phenomenon": phen, "m014": sum(p * a for p, a in zip(pr, m14)), "mind": sum(p * b for p, b in zip(pr, mp)),
                     "both": sum(p * (a and b) for p, a, b in zip(pr, m14, mp)), "n_clips": n, "missing_mind": 0})
    return out1, out8


def src_test300(S):
    pt = json.load(open(S["per_task_json"]))["per_task"]
    lost = json.load(open(S["per_task_json"].replace("per_task_b16_b4_b8_vlm_b8", "summary_b16_b4_b8_vlm_b8")))["rule_c_drop_lost"]["lost_tasks"]
    out = []
    for label, key in ROWS300:
        if key.startswith("@ctl"):
            o1, o8 = ctl_pool(S)
            for r in (o1 if key == "@ctl1" else o8):
                out.append({"row": label, "task_id": r["task_id"], "phenomenon": r["phenomenon"], "single": True, "delivered": True, "m014": r["m014"], "mind": r["mind"], "both_expected": r["both"],
                            "missing": False, "pool": True})
            continue
        if key == "@r3":
            for r in csv.DictReader(open(S["r3_csv"])):
                if r["part"] != "2_sim_only_b8":
                    continue
                t = r["task_id"]
                if not single(t):
                    continue
                m = r["m014_measure"] != "" and float(r["m014_measure"]) >= 0.5
                i = r["mind_measure"] != "" and float(r["mind_measure"]) >= 0.5
                has = int(r["n_clips"] or 0) > 0
                out.append({"row": label, "task_id": t, "phenomenon": r["phenomenon"], "single": True, "delivered": has, "m014": bool(m), "mind": bool(i), "missing": not has})
            continue
        lostset = set(lost.get(LOSTKEY300.get(label, "@none"), []))
        for t, v in sorted(pt.items()):
            a = v.get(key)
            if a is None:
                out.append({"row": label, "task_id": t, "phenomenon": None, "single": True, "delivered": False, "m014": False, "mind": False, "missing": True})
                continue
            out.append({"row": label, "task_id": t, "phenomenon": a.get("phenomenon"), "single": True, "delivered": True, "m014": bool(a["m014"]), "mind": bool(a["mind"]), "missing": t in lostset})
    return out


def src_test2(S):
    rows = [json.loads(l) for l in open(S["arm_table"])]
    mind = {}
    for f, tag in ((S["mind_jsonl"], None), (S["simpick_mind"], "sim_only_v2")):
        for l in open(f):
            m = json.loads(l)
            arm, evid = m["video_id"].split("::")
            mind[(arm if tag is None else "sim_only", evid.rsplit("-v", 1)[0], tag is not None)] = m
    miss = {(a, t) for a, t, *_ in json.load(open(S["missing34"]))}
    out = []
    for label, arm in ROWS2:
        for r in rows:
            if r["arm"] != arm:
                continue
            t = r["task_id"]
            d = {"row": label, "task_id": t, "phenomenon": r["phenomenon"], "single": single(t), "delivered": bool(r["delivered"]), "m014": bool(r["pass"]), "mind": False,
                 "missing": (arm, t) in miss}
            if single(t) and r["delivered"]:
                m = mind.get((arm, r["episode_id"], bool(r.get("delivered_changed_v2")))) if r.get("delivered_changed_v2") else mind.get((arm, r["episode_id"], False))
                d["mind_reading_missing"] = m is None or bool(m.get("error"))
                if m is not None and not m.get("error"):
                    h = json.load(open(f"{S['hidden_data']}/hidden/{t.split('-')[1]}/{t}.json"))
                    d["mind"] = bool(ind_ok(m, h["key_quantities"], h["phenomenon"]) and r.get("gate_pass"))
            out.append(d)
    return out


def boot(x, B=10000, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(B, len(x)))
    m = x[idx].mean(1)
    return [round(float(np.percentile(m, 2.5)), 4), round(float(np.percentile(m, 97.5)), 4)]


def val(r, missing_as=None):
    """both-pass value of one clip row: pooled rows carry the expected value; a missing clip counts as missing_as (None = per the main rule: not passed)."""
    if r.get("missing") and missing_as is not None:
        return float(missing_as)
    return float(r["both_expected"]) if "both_expected" in r else float(bool(r["single"] and r["m014"] and r["mind"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True, choices=["test300", "test2"])
    ap.add_argument("--sources", default=None)
    ap.add_argument("--malt", default=None, help="jsonl of m-alt-v2 readings (stage 2): {row, task_id, malt_pass, malt_measurable}")
    ap.add_argument("--out", default=None)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    S = dict(DEFAULTS)
    if a.sources:
        S.update(json.load(open(a.sources)))
    out_dir = a.out or f"{PV}/exp/results/{'EXP-032' if a.set == 'test300' else 'EXP-034'}/both_pass"
    os.makedirs(out_dir, exist_ok=True)
    tab = src_test300(S) if a.set == "test300" else src_test2(S)
    malt = {}
    if a.malt:
        for l in open(a.malt):
            r = json.loads(l)
            malt[(r["row"], r["task_id"])] = r
    for r in tab:
        r["both_main"] = val(r)
        m = malt.get((r["row"], r["task_id"]))
        r["malt"] = None if m is None else bool(m["malt_pass"])
        r["both_second"] = None if m is None else bool(r["m014"] and m["malt_pass"])
    with open(f"{out_dir}/per_clip{a.tag}.jsonl.tmp", "w") as f:
        f.write("".join(json.dumps(r) + "\n" for r in tab))
    os.replace(f"{out_dir}/per_clip{a.tag}.jsonl.tmp", f"{out_dir}/per_clip{a.tag}.jsonl")
    labels = [l for l, _ in (ROWS300 if a.set == "test300" else ROWS2)]
    by = {l: {r["task_id"]: r for r in tab if r["row"] == l} for l in labels}
    res = {"set": a.set, "rule": "D-221 add. 3 / 4", "sources": {k: v for k, v in S.items()}, "rows": {}, "pairs_main": {}, "pairs_second": {}, "sensitivity": {"rows": {}, "pairs": {}}, "t2v_pool_rows": None}
    for l in labels:
        sing = [r for r in by[l].values() if r["single"]]
        res["rows"][l] = {"single_event_tasks": len(sing), "m014": round(float(np.mean([float(r["m014"]) for r in sing])), 4), "mind": round(float(np.mean([float(r["mind"]) for r in sing])), 4),
                          "both_main": round(float(np.mean([r["both_main"] for r in sing])), 4), "both_main_k": round(float(sum(r["both_main"] for r in sing)), 2),
                          "no_clip": int(sum(not r["delivered"] for r in sing)), "missing_clips": int(sum(bool(r.get("missing")) for r in sing)),
                          "delivered_without_mind_reading": int(sum(bool(r.get("mind_reading_missing")) for r in sing)), "pool_row": any(r.get("pool") for r in sing)}
        sens = {}
        for name, ma in (("missing_all_fail (= main)", 0.0), ("missing_all_pass", 1.0)):
            sens[name] = round(float(np.mean([val(r, ma) for r in sing])), 4)
        keep = [r for r in sing if not r.get("missing")]
        sens["missing_dropped"] = {"n": len(keep), "rate": round(float(np.mean([val(r, None) for r in keep])), 4)} if keep else None
        res["sensitivity"]["rows"][l] = sens
        if malt:
            allr = list(by[l].values())
            res["rows"][l]["second_all_tasks"] = len(allr)
            res["rows"][l]["both_second"] = None if any(r["both_second"] is None for r in allr) else round(float(np.mean([r["both_second"] for r in allr])), 4)
    for i, l1 in enumerate(labels):
        for l2 in labels[i + 1:]:
            ts = sorted(set(t for t, r in by[l1].items() if r["single"]) & set(by[l2]))
            d = np.array([val(by[l1][t]) - val(by[l2][t]) for t in ts])
            key = f"{l1} - {l2}"
            res["pairs_main"][key] = {"n": len(ts), "diff": round(float(d.mean()), 4), "ci95": boot(d)}
            pk = {"main (missing = not passed)": res["pairs_main"][key]}
            for name, ma in (("missing_all_pass", 1.0),):
                dd = np.array([val(by[l1][t], ma) - val(by[l2][t], ma) for t in ts])
                pk[name] = {"n": len(ts), "diff": round(float(dd.mean()), 4), "ci95": boot(dd)}
            tk = [t for t in ts if not by[l1][t].get("missing") and not by[l2][t].get("missing")]
            if tk:
                dd = np.array([val(by[l1][t]) - val(by[l2][t]) for t in tk])
                pk["tasks_missing_in_either_arm_dropped"] = {"n": len(tk), "diff": round(float(dd.mean()), 4), "ci95": boot(dd)}
            res["sensitivity"]["pairs"][key] = pk
            if malt:
                ts2 = sorted(set(by[l1]) & set(by[l2]))
                if all(by[l1][t]["both_second"] is not None and by[l2][t]["both_second"] is not None for t in ts2):
                    d2 = np.array([float(by[l1][t]["both_second"]) - float(by[l2][t]["both_second"]) for t in ts2])
                    res["pairs_second"][key] = {"n": len(ts2), "diff": round(float(d2.mean()), 4), "ci95": boot(d2)}
    if a.set == "test300":
        n = 0
        for l in open(S["t2v_clips"]):
            c = json.loads(l)
            n += bool(c["present"]) and single(c["task_id"])
        res["t2v_pool_rows"] = {"status": "not computed: no m-ind readings exist for the T2V pool clips", "single_event_clips_without_m_ind": n,
                                "rows": ["T2V, single sample", "T2V, best of 8 (VLM)", "T2V, best of 8 (WMReward)", "T2V, best of 8 (oracle)"]}
    else:
        res["t2v_pool_rows"] = {"status": "not computed: the test2 T2V pool clips are not in the repo (only the D-177 add. 40 numbers) and have no m-ind readings"}
    with open(f"{out_dir}/readout{a.tag}.json.tmp", "w") as f:
        json.dump(res, f, indent=1)
    os.replace(f"{out_dir}/readout{a.tag}.json.tmp", f"{out_dir}/readout{a.tag}.json")
    for l, v in res["rows"].items():
        print(a.set, l, {k: v[k] for k in ("single_event_tasks", "m014", "mind", "both_main", "missing_clips", "delivered_without_mind_reading")}, res["sensitivity"]["rows"][l])


if __name__ == "__main__":
    main()
