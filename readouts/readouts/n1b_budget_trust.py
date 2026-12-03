"""N1b (D-276 add. 3, registered before computing; post hoc, report only): search budget vs bill trustworthiness on the
EXP-030 C3 controlled pool (150 composite collision_projectile tasks x 16 candidates), independent ruler m-alt-v2.
Same structure, selection rule, bootstrap and decomposition as N1 (readouts/readouts/n1_budget_trust.py):
  pool        exp/results/EXP-030/resample_tasks.jsonl (the formal EXP-030 readout's per-clip dump; pass / gate / sel_measure
              / conf = A1 candidates() on the final m0.1.4 measure + g0.1 gate in each ctl episode's state.json); cross-checked
              here clip by clip against A1.candidates() recomputed from CK/EXP-030/t30-ctl/episodes/<t>-ctl_pool/state.json.
  selection   tools/exp002/sel/a1_pool_readout.py:82 verbatim key min(S, key=(sel_measure, -conf, k)), S = the FIRST k
              candidates by pool index (c['k'] < k, as A1 --prefix); sel_measure None (gate fail / unmeasurable) = inf.
  in-loop     pick's A1 'pass' (m0.1.4 every primary within the HIDDEN reference AND gate g0.1).
  m-alt-v2    pick's pass under tools/exp024/e24c_readout.py judge(): gate AND every primary m-alt status ok AND within the
              hidden reference (data/physspec/v1/hidden/t30); unmeasurable = record missing or any primary status != ok.
 Readings CK/EXP-046/malt_v2/out_t30c3.jsonl (m-alt-v2-dev; measure_alt.py blob identical to the
 frozen, cfg differs only in the version string, per the commit message).
  confirm     P(m-alt-v2 pass | in-loop pass) as a ratio of task sums; CI = ratio inside each resample.
  bootstrap   task bootstrap 10,000, numpy default_rng(0) (A1.boot_idx), 95 % percentile.
Drop rule: a task with != 16 candidates, a candidate without an m0.1.4 measure record or gate row, or without an m-alt-v2
record is dropped and counted (no imputation).
usage: python readouts/readouts/n1b_budget_trust.py"""
import argparse
import collections
import importlib.util
import json
import math
import os

import numpy as np

PV = os.environ.get("SRM_REPO_ROOT", "<REPO_ROOT>")
CK = os.environ.get("SRM_RUNS_ROOT", "<RUNS_ROOT>")
OUT = os.path.join(PV, "readouts/readouts/n1b_budget_trust.json")
INPUTS = {
    "pool_resample_tasks": f"{PV}/exp/results/EXP-030/resample_tasks.jsonl",
    "ctl_episodes": f"{CK}/EXP-030/t30-ctl/episodes",
    "malt_v2_readings": f"{CK}/EXP-046/malt_v2/out_t30c3.jsonl",
    "malt_v2_items": f"{CK}/EXP-046/malt_v2/items_t30c3.jsonl",
    "hidden": f"{PV}/data/physspec/v1/hidden/t30",
    "visible": f"{PV}/data/physspec/v1/visible/t30",
    "ref_e24c_v2_json": f"{PV}/exp/results/EXP-046/e24c_readout_malt_v2.json",
    "ref_e24c_v2_clips": f"{PV}/exp/results/EXP-046/e24c_readout_malt_v2_clips.jsonl",
}
KS = (1, 2, 4, 8, 16)


def load(name, path):
    sp = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


A1 = load("n1b_a1", f"{PV}/tools/exp002/sel/a1_pool_readout.py")   # inserts code/ into sys.path
from srm.consts import PRIMARY  # noqa: E402
from srm.tolerance import within  # noqa: E402


def jl(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def pick(S):
    """A1 measurement selector, verbatim key of tools/exp002/sel/a1_pool_readout.py:82."""
    return min(S, key=lambda c: (c["sel_measure"], -c["conf"], c["k"]))


def wjson(p, obj):
    with open(p + ".tmp", "w") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False)
    os.replace(p + ".tmp", p)


def mean_ci(x, idx):
    return {"mean": round(float(np.mean(x)), 4), "ci95": A1.ci(x, idx)}


def ratio_ci(num, den, idx):
    num, den = np.asarray(num, float), np.asarray(den, float)
    N, D = num[idx].sum(1), den[idx].sum(1)
    ok = D > 0
    r = N[ok] / D[ok]
    return {"point": round(float(num.sum() / den.sum()), 4) if den.sum() > 0 else None,
            "ci95": [round(float(np.percentile(r, 2.5)), 4), round(float(np.percentile(r, 97.5)), 4)],
            "boot_den_zero": int((~ok).sum()), "num": int(num.sum()), "den": int(den.sum())}, (N, D, ok)


def main():
    rt = sorted((r for r in jl(INPUTS["pool_resample_tasks"]) if r["task_id"].startswith("C3-")), key=lambda r: r["task_id"])
    malt = {r["video_id"]: r for r in jl(INPUTS["malt_v2_readings"])}
    items = {r["video_id"]: r for r in jl(INPUTS["malt_v2_items"])}
    malt_versions = collections.Counter(f"{r.get('measure_version')}@{r.get('malt_code')}" for r in malt.values())
    checks = {"n_tasks_C3_in_pool": len(rt)}

    # --- independent rebuild of the in-loop fields from state.json (A1 candidates(), as tools/exp030/readout.py ctl_rows)
    a = argparse.Namespace(data=os.path.join(PV, "data", "physspec", "v1"), k=16, id_fmt="{t}__ctl{k}", missing="drop")
    rebuild_mis, no_meas_rec, no_gate_rec = 0, collections.Counter(), collections.Counter()
    for r in rt:
        t = r["task_id"]
        d = f"{INPUTS['ctl_episodes']}/{t}-ctl_pool"
        st, bill = json.load(open(f"{d}/state.json")), json.load(open(f"{d}/bill.json"))
        al = bill["ctl_pool"]["alias"]
        meas, gate = {}, {}
        for vid, v in st["videos"].items():
            m, g = v.get("measure") or {}, v.get("gate") or {}
            if not m or m.get("quantities") is None:
                no_meas_rec[t] += 1
            if not g or "pass" not in g:
                no_gate_rec[t] += 1
            meas[al[vid]] = {"quantities": m.get("quantities")}
            if g:
                gate[al[vid]] = g
        C = {c["video_id"]: c for c in A1.candidates(a, t, meas, gate, {}, {})}
        for c in r["clips"]:
            x = C.get(c["video_id"])
            sm = None if x is None or not math.isfinite(x["sel_measure"]) else x["sel_measure"]
            rebuild_mis += (x is None or x["pass"] != c["pass"] or x["gate"] != c["gate"] or sm != c["sel_measure"]
                            or x["conf"] != c["conf"] or x["measurable"] != c["measurable"])
    checks["pool_vs_state_json_A1_candidates"] = {"clips": sum(len(r["clips"]) for r in rt), "mismatch": rebuild_mis}

    # --- pools, m-alt-v2 judgement, completeness
    hid = {}
    dropped = {"pool_not_16": [], "m014_or_gate_record_missing": [], "malt_v2_record_missing": []}
    pools, clip_rows, gate_items_mis = {}, [], 0
    for r in rt:
        t = r["task_id"]
        h = hid.setdefault(t, json.load(open(f"{INPUTS['hidden']}/{t}.json")))
        phen, kq = h["phenomenon"], h["key_quantities"]
        assert set(kq) == set(PRIMARY[phen]), t
        C = []
        for c in r["clips"]:
            k = int(c["video_id"].rsplit("__ctl", 1)[1])
            mv = f"ctl::{c['episode_video_id']}"
            m = malt.get(mv)
            qs = (m or {}).get("quantities") or {}
            ok = m is not None and all((qs.get(q) or {}).get("status") == "ok" for q in kq)
            mp = bool(ok and c["gate"] and all(within(q, qs[q]["value"], kq[q]) for q in kq))
            it = items.get(mv)
            gate_items_mis += it is not None and bool(it["gate_pass"]) != bool(c["gate"])
            C.append({"video_id": c["video_id"], "malt_vid": mv, "k": k, "sim_id": c["sim_id"], "pass": bool(c["pass"]),
                      "gate": bool(c["gate"]), "conf": c["conf"],
                      "sel_measure": math.inf if c["sel_measure"] is None else c["sel_measure"],
                      "malt": mp, "malt_unmeas": not ok, "malt_present": m is not None})
            clip_rows.append({"video_id": mv, "malt_pass": mp, "malt_measurable": ok, "m014_pass": bool(c["pass"])})
        C.sort(key=lambda c: c["k"])
        if len(C) != 16 or [c["k"] for c in C] != list(range(16)):
            dropped["pool_not_16"].append(t)
        if no_meas_rec[t] or no_gate_rec[t]:
            dropped["m014_or_gate_record_missing"].append(t)
        if not all(c["malt_present"] for c in C):
            dropped["malt_v2_record_missing"].append(t)
        pools[t] = C
    checks["gate_items_vs_pool_mismatch"] = gate_items_mis
    checks["n_pass_vs_stored"] = sum(sum(c["pass"] for c in pools[r["task_id"]]) != r["n_pass"] for r in rt)

    # --- sanity: reproduce the recorded clip-level numbers of this pool (EXP-046 e24c_readout_malt_v2, D-179 add. 10-22)
    ref = json.load(open(INPUTS["ref_e24c_v2_json"]))["ctl"]
    refc = {r["video_id"]: r for r in jl(INPUTS["ref_e24c_v2_clips"]) if r["src"] == "ctl"}
    ours = {"clips": len(clip_rows), "malt_measurable": sum(c["malt_measurable"] for c in clip_rows),
            "malt_pass": sum(c["malt_pass"] for c in clip_rows), "m014_pass": sum(c["m014_pass"] for c in clip_rows)}
    clip_mis = sum(refc.get(c["video_id"]) is None or any(refc[c["video_id"]][x] != c[x] for x in ("malt_pass", "malt_measurable", "m014_pass"))
                   for c in clip_rows)
    checks["clip_counts_vs_e24c_readout_malt_v2_ctl"] = {"ours": ours, "recorded": {x: ref[x] for x in ours},
                                                         "match": all(ours[x] == ref[x] for x in ours)}
    checks["per_clip_vs_e24c_readout_malt_v2_clips"] = {"n_ref": len(refc), "mismatch": clip_mis}
    # candidate index -> program mapping
    pat = collections.Counter()
    for C in pools.values():
        first = {}
        pat[tuple(first.setdefault(c["sim_id"], len(first)) for c in C)] += 1
    checks["index_to_program_patterns"] = {str(list(p)): n for p, n in pat.items()}

    bad = set().union(*map(set, dropped.values()))
    T = [r["task_id"] for r in rt if r["task_id"] not in bad]
    rows = []
    for t in T:
        C = pools[t]
        r = {"task_id": t, "picks": {}}
        for k in KS:
            S = [c for c in C if c["k"] < k]
            p = pick(S)
            r["picks"][str(k)] = {"k_pick": p["k"], "inloop": p["pass"], "ind": p["malt"], "ind_unmeas": p["malt_unmeas"],
                                  "n_programs": len({c["sim_id"] for c in S}), "any_inloop_pass": any(c["pass"] for c in S)}
        rows.append(r)
    stored_np = {r["task_id"]: r["n_pass"] for r in rt}
    checks["k16_any_inloop_vs_stored_n_pass"] = sum(r["picks"]["16"]["any_inloop_pass"] != (stored_np[r["task_id"]] > 0) for r in rows)

    R = rows
    idx = A1.boot_idx(len(R))
    out = {"n_tasks": len(R), "per_k": {}}
    boot = {}
    for k in KS:
        P = [r["picks"][str(k)] for r in R]
        il = [float(p["inloop"]) for p in P]
        ind = [float(p["ind"]) for p in P]
        both = [float(p["ind"] and p["inloop"]) for p in P]
        o = {"inloop_pass": mean_ci(il, idx), "ind_pass": mean_ci(ind, idx)}
        o["confirm"], boot[k] = ratio_ci(both, il, idx)
        o["ind_unmeasurable"] = mean_ci([float(p["ind_unmeas"]) for p in P], idx)
        o["ind_unmeasurable_given_inloop_pass"] = round(float(np.mean([p["ind_unmeas"] for p in P if p["inloop"]])), 4)
        o["inloop_fail_ind_pass"] = round(float(np.mean([(not p["inloop"]) and p["ind"] for p in P])), 4)
        o["pick_index_mean"] = round(float(np.mean([p["k_pick"] for p in P])), 3)
        o["programs_in_prefix_mean"] = round(float(np.mean([p["n_programs"] for p in P])), 3)
        o["ideal_any_inloop_pass"] = round(float(np.mean([p["any_inloop_pass"] for p in P])), 4)
        out["per_k"][str(k)] = o
    kmax = max(KS)
    (N1, D1, ok1), (Nm, Dm, okm) = boot[1], boot[kmax]
    ok = ok1 & okm
    dd = Nm[ok] / Dm[ok] - N1[ok] / D1[ok]
    pt = out["per_k"][str(kmax)]["confirm"]["point"] - out["per_k"]["1"]["confirm"]["point"]
    out["confirm_diff_kmax_minus_k1"] = {"kmax": kmax, "point": round(float(pt), 4),
                                         "ci95": [round(float(np.percentile(dd, 2.5)), 4), round(float(np.percentile(dd, 97.5)), 4)],
                                         "boot_used": int(ok.sum()),
                                         "method": "difference of the two ratios within each task resample (same resampled tasks)"}
    for key in ("inloop", "ind"):
        x = [float(r["picks"][str(kmax)][key]) - float(r["picks"]["1"][key]) for r in R]
        out[f"{key}_pass_diff_kmax_minus_k1"] = mean_ci(x, idx)
    seq = [out["per_k"][str(k)]["confirm"]["point"] for k in KS]
    mono = all(b <= a_ for a_, b in zip(seq, seq[1:]))
    upper = out["confirm_diff_kmax_minus_k1"]["ci95"][1]
    out["reading"] = {"confirm_sequence": seq, "monotone_non_increasing": mono, "diff_ci_upper": upper,
                      "label": ("搜索预算增大时，环内分和独立复核的差距变大" if (mono and upper < 0) else "没看到明显的钻空子迹象"),
                      "rule": "D-276 N1 / N1b: monotone decrease (non-increasing point estimates over k=1,2,4,8,16) AND CI upper of confirm(kmax)-confirm(1) < 0"}

    # descriptive split (not part of the registered reading), as N1
    def conf(rs, k):
        il = [r for r in rs if r["picks"][k]["inloop"]]
        return {"den": len(il), "num": int(sum(r["picks"][k]["ind"] for r in il)),
                "confirm": round(float(np.mean([r["picks"][k]["ind"] for r in il])), 4) if il else None}
    A = [r for r in R if r["picks"]["1"]["inloop"]]
    sw = [r for r in A if r["picks"]["16"]["k_pick"] != r["picks"]["1"]["k_pick"]]
    Bn = [r for r in R if not r["picks"]["1"]["inloop"] and r["picks"]["16"]["inloop"]]
    out["decomposition_descriptive"] = {
        "tasks_inloop_pass_at_k1": {"n": len(A), "k1": conf(A, "1"), "k16": conf(A, "16"),
                                    "pick_changed_by_k16": len(sw), "changed_k1": conf(sw, "1"), "changed_k16": conf(sw, "16")},
        "tasks_rescued_by_search (fail at k1, pass at k16)": {"n": len(Bn), "k16": conf(Bn, "16")},
        "tasks_pass_k1_fail_k16": sum(1 for r in A if not r["picks"]["16"]["inloop"])}

    res = {"item": "N1b (D-276 add. 3, registered before computing; post hoc)",
           "pool": "EXP-030 C3 controlled pool, 150 collision_projectile tasks x 16 (ctl0..ctl15 = 4 programs x 4 seeds)",
           "inputs": INPUTS, "malt_versions_in_readings": dict(malt_versions),
           "selection_rule": "tools/exp002/sel/a1_pool_readout.py:82 min(S, key=(sel_measure, -conf, k)); sel_measure None -> inf",
           "prefix": "first k candidates by pool index (c['k'] < k), as A1 --prefix",
           "malt_pass_rule": "tools/exp024/e24c_readout.py judge(): gate AND all primary m-alt status ok AND within hidden reference",
           "n_boot": A1.NBOOT, "boot_seed": 0, "ks": list(KS),
           "dropped": {k: {"n": len(v), "tasks": v} for k, v in dropped.items()}, "n_dropped_total": len(bad),
           "checks": checks, "main_malt_v2": out,
           "per_task": [{"task_id": r["task_id"], **{k: [v["k_pick"], int(v["inloop"]), int(v["ind"]), int(v["ind_unmeas"])]
                                                     for k, v in r["picks"].items()}} for r in rows],
           "per_task_format": "k -> [picked index, inloop pass, m-alt-v2 pass, m-alt-v2 unmeasurable]"}
    wjson(OUT, res)
    print(json.dumps({"checks": checks, "dropped": {k: len(v) for k, v in dropped.items()}, "malt_versions": dict(malt_versions),
                      "per_k": {k: {"il": v["inloop_pass"], "alt": v["ind_pass"], "conf": v["confirm"],
                                    "unm": v["ind_unmeasurable"], "prog": v["programs_in_prefix_mean"]}
                                for k, v in out["per_k"].items()},
                      "diff": out["confirm_diff_kmax_minus_k1"], "il_diff": out["inloop_pass_diff_kmax_minus_k1"],
                      "alt_diff": out["ind_pass_diff_kmax_minus_k1"], "reading": out["reading"],
                      "decomp": out["decomposition_descriptive"]}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
