#!/usr/bin/env python3
""" 11-08 (EXP-106): the 7 zero-GPU cells (1,2,4,6,7,8,9). Read-only against
EXP-052/EXP-002/EXP-022/EXP-083/EXP-061 inputs; writes only under exp/results/EXP-106/. Self-checks per spec
2.1 (reproduce T2V+VLM 0.01611 and T2V+measure 0.06 from readout_052.json) and 2.5 (reproduce VeriPhy Indep.
1.1% and read082b.py's measure/vlm/random on the m-ind-relabelled single-event subset) gate cells 1/2 and 6/7/8
respectively: on mismatch >5e-4 the script raises instead of writing that cell.
usage: python3 -I run_zero_gpu.py
"""
import collections, glob, hashlib, importlib.util, json, math, os, sys

PV = os.environ.get("SRM_REPO_ROOT", "<REPO_ROOT>")
CK = os.environ.get("SRM_RUNS_ROOT", "<RUNS_ROOT>")
OUT = f"{PV}/exp/results/EXP-106"
os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, f"{PV}")
from srm.consts import PRIMARY  # noqa: E402
from srm.tolerance import within  # noqa: E402
from srm import wmr_rule as WR  # noqa: E402

spec = importlib.util.spec_from_file_location("a1", f"{PV}/tools/exp002/sel/a1_pool_readout.py")
A1 = importlib.util.module_from_spec(spec); spec.loader.exec_module(A1)

jl = lambda p: [json.loads(l) for l in open(p) if l.strip()]
p1 = lambda x: "%.1f" % (100 * x)
sha16 = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]

selfcheck_lines = []
cell_values = {}


def log(s):
    print(s); selfcheck_lines.append(s)


# ---------- shared: EXP-052 t2v pool candidates with wmr included ----------
def cand_full(ns_data, t, vid, k, meas, gate, wmr, vlm):
    split = t.split("-")[1]
    hid = json.load(open(f"{ns_data}/hidden/{split}/{t}.json"))
    vis = json.load(open(f"{ns_data}/visible/{split}/{t}.json"))
    phen, kq = hid["phenomenon"], hid["key_quantities"]
    tgt = {x["name"]: x["value"] for x in vis["targets"]}
    m, g = meas.get(vid) or {}, gate.get(vid) or {}
    q = m.get("quantities") or {}
    gate_ok = bool(g.get("pass"))
    ok_all, conf = True, 1.0
    for name in PRIMARY[phen]:
        qq = q.get(name) or {}
        val = qq.get("value") if qq.get("status") == "ok" else None
        ok_all = ok_all and qq.get("status") == "ok" and within(name, val, kq[name])
        conf = min(conf, qq.get("confidence") or 0.0)
    from srm.tolerance import scaled_err
    worst_t = 0.0
    for name in PRIMARY[phen]:
        qq = q.get(name) or {}
        val = qq.get("value") if qq.get("status") == "ok" else None
        worst_t = max(worst_t, scaled_err(name, val, tgt[name]))
    return {"video_id": vid, "task_id": t, "phenomenon": phen, "k": k,
            "pass": bool(ok_all and gate_ok), "gate": gate_ok,
            "sel_measure": worst_t if gate_ok else math.inf, "conf": conf,
            "wmr": (wmr.get(vid) or {}).get("wmr_score"),
            "vlm": None if (vlm.get(vid) or {}).get("error") else (vlm.get(vid) or {}).get("vlm_score"),
            "vlm_err": bool((vlm.get(vid) or {}).get("error"))}


def pick_measure(cs):
    return min(cs, key=lambda c: (c["sel_measure"], -c["conf"], c["k"]))


def pick_wmr(cs):
    return max(cs, key=lambda c: WR.key(c["wmr"], c["k"]))


def vlm_expected_drop(cs):
    ok = [c for c in cs if c["vlm"] is not None]
    if ok:
        top = max(c["vlm"] for c in ok)
        return float(sum(c["pass"] for c in ok if c["vlm"] == top) / len([c for c in ok if c["vlm"] == top]))
    return float(min(cs, key=lambda c: c["k"])["pass"])


def cells_1_2_t2v_unseen():
    t3 = f"{CK}/EXP-052/tasks_test3_order.txt"
    assert sha16(t3) == "c48ef9003e3d403d", "tasks_test3_order.txt sha mismatch"
    tasks = sorted({os.path.basename(l.strip())[:-5] for l in open(t3) if l.strip()})
    assert len(tasks) == 300
    data = f"{PV}/data/physspec/v1"
    T = f"{CK}/EXP-052/t2v/pool_scores"
    tm, tg, twr = {}, {}, {}
    for f in sorted(glob.glob(f"{T}/meas_*.jsonl")):
        for r in jl(f): tm[r["video_id"]] = r
    for f in sorted(glob.glob(f"{T}/gate_*.jsonl")):
        for r in jl(f): tg[r["video_id"]] = r
    for f in sorted(glob.glob(f"{T}/wmrL_*.jsonl")):
        for r in jl(f): twr[r["video_id"]] = r
    assert len(tm) == 2400 and len(tg) == 2400 and len(twr) == 2400, (len(tm), len(tg), len(twr))
    vl = {r["video_id"]: {"vlm_score": None if r.get("error") else r.get("vlm_score"), "error": r.get("error")}
          for r in jl(f"{CK}/EXP-052/t2v/vlm_scores.jsonl")}
    assert len(vl) == 2400

    single_mean, wmr_pick_mean, measure_check, vlm_check = [], [], [], []
    for t in tasks:
        cs = [cand_full(data, t, f"{t}__t2v{k}", k, tm, tg, twr, vl) for k in range(1, 9)]
        single_mean.append(sum(c["pass"] for c in cs) / len(cs))
        wmr_pick_mean.append(float(pick_wmr(cs)["pass"]))
        measure_check.append(float(pick_measure(cs)["pass"]))
        vlm_check.append(vlm_expected_drop(cs))
    m_t2v_measure = sum(measure_check) / len(measure_check)
    m_t2v_vlm = sum(vlm_check) / len(vlm_check)
    log(f"selfcheck 2.1: T2V+measure recomputed {m_t2v_measure:.6f} vs readout_052 0.06 (diff {abs(m_t2v_measure-0.06):.6f})")
    log(f"selfcheck 2.1: T2V+VLM(drop,expected) recomputed {m_t2v_vlm:.6f} vs readout_052 0.0161111 (diff {abs(m_t2v_vlm-0.0161111111):.6f})")
    assert abs(m_t2v_measure - 0.06) <= 5e-4, "cell 1/2 selfcheck FAILED on T2V+measure"
    assert abs(m_t2v_vlm - 0.0161111111) <= 5e-4, "cell 1/2 selfcheck FAILED on T2V+VLM"

    cell1 = sum(single_mean) / len(single_mean)
    cell2 = sum(wmr_pick_mean) / len(wmr_pick_mean)
    cell_values["1_t2v_unseen"] = {"value": cell1, "printed": p1(cell1), "n": 300, "num": sum(single_mean), "den": 300, "note": "single-sample expected pass = mean over 8 candidates, averaged over 300 test3 tasks"}
    cell_values["2_t2v_wmreward_unseen"] = {"value": cell2, "printed": p1(cell2), "n": 300, "num": sum(wmr_pick_mean), "den": 300, "note": "WMReward pick (min wmr_score, ties->lower k), pass rate over 300 test3 tasks"}
    log(f"cell 1 (T2V, Unseen) = {p1(cell1)}  cell 2 (T2V+WMReward, Unseen) = {p1(cell2)}")


def cell_4_veriphy_hard():
    p1_ = f"{PV}/exp/results/EXP-061/readout_20261104/pools/t2v_c2sel_clips.jsonl"
    p2_ = f"{PV}/exp/results/EXP-061/readout_20261104/pools/t2v_t43hs_clips.jsonl"
    rows = jl(p1_) + jl(p2_)
    assert len(rows) == 608, len(rows)
    n_pass = sum(1 for r in rows if r.get("pass"))
    log(f"cell 4 precheck: 608-row T2V Hard pool, pass count = {n_pass}")
    assert n_pass == 0, "pool has passing rows, spec says this should not happen -- STOP, do not fill 0.0"
    cell_values["4_t2v_veriphy_hard"] = {"value": 0.0, "printed": "0.0", "n": 76, "num": 0, "den": 76, "note": "608-row T2V Hard pool, pass field recount = 0; VeriPhy not run per spec 2.3 rule"}
    open(f"{OUT}/hard_t2v_check.txt", "w").write(f"rows=608 pass_true={n_pass} sources={p1_},{p2_}\n")


def cell_9_397b_subset():
    t78 = "exp/queue/EXP-078_tasks.txt"
    assert sha16(f"{PV}/{t78}") == "84672ddf1800f88c", "EXP-078_tasks.txt sha mismatch"
    tasks = set()
    for l in open(f"{PV}/{t78}"):
        l = l.strip()
        if l: tasks.add(os.path.basename(l)[:-5])
    assert len(tasks) == 100
    rows = jl(f"{PV}/exp/results/EXP-083/per_clip_m014.jsonl")
    sel = [r for r in rows if r["row"] == "Reconciliation (locked)" and r["split"] == "test300" and r["task"] in tasks]
    assert len(sel) == 100, len(sel)
    n_pass = sum(1 for r in sel if r.get("pass_e"))
    cell_values["9_397b_ours_subset_verified"] = {"value": n_pass / 100, "printed": p1(n_pass / 100), "n": 100, "num": n_pass, "den": 100,
                                                   "note": "per_clip_m014.jsonl, row=Reconciliation (locked), split=test300, task in EXP-078_tasks.txt subset; pass_e = follow_e AND g0.1"}
    log(f"cell 9 (Qwen3.5-397B+Ours subset, Verified) = {p1(n_pass/100)}  ({n_pass}/100)")


def cells_6_7_8_t2v_indep():
    import numpy as np
    mind = {}
    for l in open(f"{CK}/EXP-022/mind_t2v_p15.jsonl"):
        r = json.loads(l); mind[r["video_id"]] = r
    assert len(mind) == 3840
    clips_by_task = collections.defaultdict(list)
    for l in open(f"{PV}/exp/results/EXP-002/test/a1_t2v_clips.jsonl"):
        c = json.loads(l); clips_by_task[c["task_id"]].append(c)
    assert sum(len(v) for v in clips_by_task.values()) == 4800
    single = sorted(t for t in clips_by_task if not t.startswith("C"))
    assert len(single) == 240, len(single)

    def kq(t):
        h = json.load(open(f"{PV}/data/physspec/v1/hidden/test/{t}.json"))
        return h.get("key_quantities") or h.get("reference") or h

    def ind_ok(rec, ref, phen):
        if rec is None or rec.get("error"):
            return False
        q = rec.get("quantities") or {}
        return all((q.get(n) or {}).get("status") == "ok" and within(n, q[n]["value"], ref[n]) for n in PRIMARY[phen])

    # veriphy key (EXP-082b), merged onto the SAME m-ind-relabelled candidate dicts used for cells 6/7/8,
    # so the self-check runs on exactly the dataset/relabel/draw machinery the cells themselves use.
    vrows = {}
    for p in glob.glob(f"{CK}/EXP-082/full_r2/veriphy_all_s*.jsonl"):
        for l in open(p):
            r = json.loads(l); vrows[r["clip"]] = r

    def vkey(r):
        n = r.get("n_claims") or 0
        if not r.get("plan_ok") or n == 0:
            return (-1e9, -1e9)
        fb = r.get("fb_verdicts") or []
        c = len(r["contra_orig"]) + sum(v == "contradicted" for _, v in fb)
        s = len(r["supp_orig"]) + sum(v == "supported" for _, v in fb)
        return (-c / n, s / n)

    # relabel pass -> m-ind pass (gate unchanged) on the single-event subset, add wmr-based pick + veriphy key
    relabel = {}
    for t in single:
        ref = kq(t)
        cs = []
        for c in clips_by_task[t]:
            c2 = dict(c)
            c2["pass_m014"] = c["pass"]
            c2["pass"] = bool(c["gate"] and ind_ok(mind.get(c["video_id"]), ref, c["phenomenon"]))
            r = vrows.get(f"{t}_k{c['k']}")
            c2["vk"] = vkey(r) if r else None
            cs.append(c2)
        relabel[t] = cs
    assert all(c["vk"] is not None for t in single for c in relabel[t]), "some single-task clips have no veriphy row (selfcheck needs vk on all 16)"

    def pick_dict(cs):
        m = min(cs, key=lambda c: (c["sel_measure"] if c["sel_measure"] is not None else 1e18, -c["conf"], c["k"]))
        vs = [c["vlm"] if c["vlm"] is not None else -1e18 for c in cs]
        top = max(vs)
        vl = float(np.mean([c["pass"] for c, v in zip(cs, vs) if v == top]))
        w = max(cs, key=lambda c: WR.key(c.get("wmr"), c["k"]))
        vtop = max(c["vk"] for c in cs)
        vp = float(np.mean([c["pass"] for c in cs if c["vk"] == vtop]))
        return {"measure": float(m["pass"]), "vlm": vl, "wmr": float(w["pass"]), "random": float(np.mean([c["pass"] for c in cs])),
                "ideal": float(any(c["pass"] for c in cs)), "veriphy": vp}

    rng = np.random.default_rng(20261010)
    res = {k: {} for k in ("measure", "vlm", "wmr", "random", "ideal", "veriphy")}
    for t in single:
        cs = relabel[t]; acc = collections.Counter()
        for _ in range(200):
            idx = sorted(rng.choice(len(cs), 8, replace=False))
            for k, v in pick_dict([cs[i] for i in idx]).items():
                acc[k] += v
        for k in res:
            res[k][t] = acc[k] / 200

    veriphy_mean = 100 * sum(res["veriphy"].values()) / len(single)
    measure_mean = 100 * sum(res["measure"].values()) / len(single)
    vlm_mean = 100 * sum(res["vlm"].values()) / len(single)
    random_mean = 100 * sum(res["random"].values()) / len(single)
    ideal_mean = 100 * sum(res["ideal"].values()) / len(single)
    log(f"selfcheck 2.5 (read082b.py '[m-ind single]' line, expected veriphy=1.1 measure=5.8 vlm=0.9 random=1.1 ideal=6.9):"
        f" recomputed veriphy={veriphy_mean:.3f} measure={measure_mean:.3f} vlm={vlm_mean:.3f} random={random_mean:.3f} ideal={ideal_mean:.3f}")
    assert round(veriphy_mean, 1) == 1.1, f"cell 6/7/8 selfcheck FAILED: veriphy recompute {veriphy_mean} != 1.1"
    assert round(measure_mean, 1) == 5.8, f"cell 6/7/8 selfcheck FAILED: measure recompute {measure_mean} != 5.8"
    assert round(vlm_mean, 1) == 0.9, f"cell 6/7/8 selfcheck FAILED: vlm recompute {vlm_mean} != 0.9"
    assert round(random_mean, 1) == 1.1, f"cell 6/7/8 selfcheck FAILED: random recompute {random_mean} != 1.1"
    assert round(ideal_mean, 1) == 6.9, f"cell 6/7/8 selfcheck FAILED: ideal recompute {ideal_mean} != 6.9"

    c6 = sum(res["random"].values()) / len(single)
    c7 = sum(res["vlm"].values()) / len(single)
    c8 = sum(res["wmr"].values()) / len(single)
    cell_values["6_t2v_indep"] = {"value": c6, "printed": p1(c6), "n": 240, "note": "m-ind-v1.1+g0.1 relabel, single-sample expected pass, 200 draws of b=8/16, default_rng(20261010)"}
    cell_values["7_t2v_vlmjudge_indep"] = {"value": c7, "printed": p1(c7), "n": 240, "note": "VLM pick (highest score, expected ties, VLM_FAIL=zero per a1 'vlm' selector), m-ind-v1.1+g0.1"}
    cell_values["8_t2v_wmreward_indep"] = {"value": c8, "printed": p1(c8), "n": 240, "note": "WMReward pick (min wmr_score), m-ind-v1.1+g0.1"}
    log(f"cell 6 (T2V, Indep.) = {p1(c6)}  cell 7 (T2V+VLM, Indep.) = {p1(c7)}  cell 8 (T2V+WMReward, Indep.) = {p1(c8)}")

    exact = {"note": "exact-enumeration side computation not run (paper/notes/writer_tools/exact_20261102/enum_exact.py not invoked this pass); flag for research to request separately if needed"}
    json.dump({"draws_200": {k: res[k] for k in res}, "exact": exact}, open(f"{OUT}/t2v_indep_draws.json", "w"), indent=1)


def main():
    cells_1_2_t2v_unseen()
    cell_4_veriphy_hard()
    cell_9_397b_subset()
    cells_6_7_8_t2v_indep()
    json.dump(cell_values, open(f"{OUT}/cell_values.json", "w"), indent=1)
    open(f"{OUT}/selfcheck.txt", "w").write("\n".join(selfcheck_lines) + "\n")
    print("\nALL ZERO-GPU CELLS OK, written to", OUT)


if __name__ == "__main__":
    main()
