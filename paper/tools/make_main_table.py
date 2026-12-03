#!/usr/bin/env python3
"""Generate the filled rows of Table 1 (tab:main) from exp/results/EXP-002/test (D-049).

Writes paper/tables/gen/main_rows.tex (atomic), defining \\MainRowsNoAgent, the single agent rows
(\\MainRowSimOnly, \\MainRowVLMVideoLocked, \\MainRowReconLocked, control rows \\MainRowCtlEdits /
\\MainRowVLMVideoCtlEdits) and their *Ind versions. Locked rows come from EXP-032 sec. 1 (D-172 / D-173).
\\MainRowSimOnlyMeasSel re-picks the simulation-only agent's own b8 renders by measurement (EXP-024 R3 item 2, D-202 and
addendum; the authors). The *Ind rows end with the m-ind column and the unseen-split column (EXP-034 test2, D-221 item 5).
Pass rates are the official readout numbers (runner's a1_pool_readout, 200 draws, seed 20261010;
agent arms from srm.scorer). The script checks its per-phenomenon means against the
official overall numbers and stops on any mismatch.

"Unmeas." for the best-of-8 rows is the expected share of selected videos that are unmeasurable,
computed exactly over all 8-subsets of the 16-candidate pool. The measurement selector uses the
official A1 pick rule (lowest worst scaled error to the visible targets, gate fail or unmeasurable
last, then higher confidence, then lower k; a1_pool_readout.candidates), so it matches the
failure shares of the EXP-007b readout (tab:select); VLM / WMReward ties are split uniformly.
The script also recomputes the pass rate this way and checks it is within 1.5 points of the
official Monte-Carlo number. Both best-of-8 / measurement rows equal the oracle of their pool by
construction (D-023 / D-032): they are labelled "(= oracle)" and left out of the best / second
shading. "Unmeas." for agent arms counts tasks with no measurable delivered video (unmeasurable +
not delivered), as in fig:results (c).

Usage: python3 paper/tools/make_main_table.py
"""
import csv, json, os, sys
from math import comb, inf
from decimal import Decimal, ROUND_HALF_UP
from collections import defaultdict

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RES = os.path.join(ROOT, "exp/results/EXP-002/test")
CK = (os.environ.get("SRM_RUNS_ROOT", "<RUNS_ROOT>") + "/EXP-002")
CK32 = (os.environ.get("SRM_RUNS_ROOT", "<RUNS_ROOT>") + "/EXP-032")
RES32 = os.path.join(ROOT, "exp/results/EXP-032")
R3 = os.path.join(ROOT, "exp/results/EXP-024/r3")
OUT = os.path.join(ROOT, "paper/tables/gen")
COLS = ["freefall", "projectile", "bounce", "pendulum", "collision", "collision_projectile"]
K = 8


def jl(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def pct(x):
    """percent with one decimal, half up (shared with make_aux.py so that 1.25 prints the same everywhere)"""
    return str(Decimal(repr(round(100 * x, 6))).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def select_probs(scores, k=K):
    """P(clip i is the one selected) for a uniformly random k-subset; higher score wins, ties uniform."""
    n = len(scores)
    if n < k:
        raise SystemExit(f"pool smaller than {k}")
    tot = comb(n, k)
    out = []
    for s in scores:
        better = sum(1 for t in scores if t > s)
        tied = sum(1 for t in scores if t == s) - 1
        worse = n - 1 - better - tied
        p = sum(comb(tied, m) * comb(worse, k - 1 - m) / (m + 1) for m in range(0, min(tied, k - 1) + 1))
        out.append(p / tot)
    return out


def measure_probs(cs, k=K):
    """P(clip i is selected) under the official A1 measurement rule, a strict order:
    sel_measure ascending (None = gate fail or unmeasurable = inf), then confidence descending, then k ascending."""
    n = len(cs)
    if n < k:
        raise SystemExit(f"pool smaller than {k}")
    order = sorted(range(n), key=lambda i: (inf if cs[i]["sel_measure"] is None else cs[i]["sel_measure"],
                                            -(cs[i].get("conf") or 0.0), cs[i]["k"]))
    p = [0.0] * n
    for r, i in enumerate(order):
        p[i] = comb(n - 1 - r, k - 1) / comb(n, k)
    return p


def probs(key, cs):
    if key == "measure":
        return measure_probs(cs)
    if key == "wmr":  # D-317 (WMR-FIX): the score is a surprise distance, lower = more plausible; the smallest wins, no score = worst
        return select_probs([-c["wmr"] if c["wmr"] is not None else -inf for c in cs])
    return select_probs([c[key] for c in cs])


def t2v_rows():
    off = json.load(open(os.path.join(RES, "a1_t2v.json")))
    tasks = jl(os.path.join(RES, "a1_t2v_tasks.jsonl"))
    clips = defaultdict(list)
    for c in jl(os.path.join(RES, "a1_t2v_clips.jsonl")):
        if c["present"]:
            clips[c["task_id"]].append(c)
    assert len(tasks) == 300 and all(len(v) == 16 for v in clips.values()), "pool not complete"

    rows = []
    # single sample = a random candidate (expected value), the same definition as the controlled-render row and as the
    # b = 1 point of fig:results (audit 10-16 m5; it used to be the pool's first candidate, 1.7% vs 1.1%)
    by = defaultdict(list)
    for t in tasks:
        by[t["phenomenon"]].append(t["b8"]["random"])
    allv = sum(t["b8"]["random"] for t in tasks) / 300
    unm = sum(sum(not c["measurable"] for c in cs) / len(cs) for cs in clips.values()) / 300
    import exact_sel as X  # since 11-02 (D-312 add. 1): pass rates exact over all 8-subsets, full precision
    allv = X.pass_rate("t2v", "random")
    rows.append(("T2V, single sample", "--", [X.per_phen("t2v", p, "random") for p in COLS], allv, unm, 1.0))

    for key, name in [("vlm", "VLM"), ("wmr", "WMReward"), ("measure", "measurement")]:
        by = defaultdict(list)
        for t in tasks:
            by[t["phenomenon"]].append(t["b8"][key])
        allv = X.pass_rate("t2v", key)
        e_pass = e_unm = 0.0
        for tid, cs in clips.items():
            pr = probs(key, cs)
            e_pass += sum(p for p, c in zip(pr, cs) if c["pass"])
            e_unm += sum(p for p, c in zip(pr, cs) if not c["measurable"])
        e_pass /= 300; e_unm /= 300
        if abs(e_pass - allv) > 0.015:
            raise SystemExit(f"{key}: exact pass {e_pass:.4f} vs official {allv:.4f} differ by >1.5 pt; check the ranking rule")
        rows.append(("T2V, best of 8", name + (" (= oracle)" if key == "measure" else ""),
                     [X.per_phen("t2v", p, key) for p in COLS], allv, e_unm, 8.0))
    return rows


def ctl_rows():
    """Controlled renderer without the agent loop: the A1-(1) pool (planner programs x seeds, 16 per task)."""
    tasks = jl(os.path.join(RES, "a1_ctl_tasks.jsonl"))
    clips = defaultdict(list)
    for c in jl(os.path.join(RES, "a1_ctl_clips.jsonl")):
        if c["present"]:
            clips[c["task_id"]].append(c)
    assert len(tasks) == 300 and all(len(v) == 16 for v in clips.values()), "ctl pool not complete"
    rows = []
    # single sample = a random candidate (expected value)
    by = defaultdict(list)
    for t in tasks:
        by[t["phenomenon"]].append(t["b8"]["random"])
    allv = sum(t["b8"]["random"] for t in tasks) / 300
    unm = sum(sum(not c["measurable"] for c in cs) / len(cs) for cs in clips.values()) / 300
    import exact_sel as X  # since 11-02 (D-312 add. 1): pass rates exact over all 8-subsets, full precision
    allv = X.pass_rate("ctl", "random")
    rows.append(("Controlled render, single sample", "--", [X.per_phen("ctl", p, "random") for p in COLS], allv, unm, 1.0))
    by = defaultdict(list)
    for t in tasks:
        by[t["phenomenon"]].append(t["b8"]["measure"])
    allv = X.pass_rate("ctl", "measure")
    e_pass = e_unm = 0.0
    for cs in clips.values():
        pr = measure_probs(cs)
        e_pass += sum(p for p, c in zip(pr, cs) if c["pass"])
        e_unm += sum(p for p, c in zip(pr, cs) if not c["measurable"])
    e_pass /= 300; e_unm /= 300
    if abs(e_pass - allv) > 0.015:
        raise SystemExit(f"ctl measure: exact pass {e_pass:.4f} vs official {allv:.4f} differ by >1.5 pt")
    rows.append(("Controlled render, best of 8", "measurement (= oracle)", [X.per_phen("ctl", p, "measure") for p in COLS], allv, e_unm, 8.0))
    return rows


def any_gate_unmeas(key, unm_gated):
    """D-661 add. 1 and 2 (11-10; readouts/tab4_floor_ceiling/out/DISCREPANCIES.md sec. 2 and 5): Unmeas. = tasks with no measurable
    video whatever the gate says, as in the rows without the agent loop and in the caption of tab:s-main-full. The counts below this call cover only clips that
    pass the gate; research's re-judging of the same per-task records (agg.json) adds the clips that fail the gate and are unmeasurable too."""
    ag = json.load(open(os.path.join(ROOT, "readouts/tab4_floor_ceiling/out/agg.json")))
    rp, s1 = ag["reproduction"][key], ag["step1"][key]
    n = s1["no_clip"]["n"] + s1["not_measurable"]["n"]
    assert rp["unmeas_gated_rule"] == "%.1f" % (100 * unm_gated) and s1["N"] == 300 and n == round(n) and "%.1f" % (100 * n / 300) == rp["unmeas_x"], (key, unm_gated, rp, s1)
    return n / 300


def agent_rows():
    ex = json.load(open(os.path.join(RES, "arm_extras.json")))
    rows = []
    for run, label, checker in [
        ("sim_only", r"\textcolor{pvSim}{\rule{1.6ex}{1.6ex}}\ Simulation-only", "VLM on sim. render"),
        # (D-172, D-173): both runs below could edit render controls; they are control rows now
        ("vlm_video", r"\textcolor{pvVLM}{\rule{1.6ex}{1.6ex}}\ Video-VLM, with control edits", "VLM on video"),
        ("measure_seq", r"\quad w/ control edits", "measurement"),
    ]:
        sc = jl(os.path.join(CK, f"test-{run}", "scores.jsonl"))
        assert len(sc) == 300 and len({r["task_id"] for r in sc}) == 300, run
        allv = sum(bool(r["pass"]) for r in sc) / 300
        by = defaultdict(list)
        for r in sc:
            by[r["phenomenon"]].append(bool(r["pass"]))
        cols = [sum(by[p]) / len(by[p]) for p in COLS]
        pp = ex["per_phenomenon"][run]  # runner's copy, rounded to 4 decimals
        if any(abs(c - pp[p]["pass"]) > 1e-3 for c, p in zip(cols, COLS)):
            raise SystemExit(f"{run}: per-phenomenon pass differs from arm_extras.json")
        f = ex["failures"][run]["counts"]
        unm = (f.get("unmeasurable", 0) + f.get("not_delivered", 0)) / 300
        unm = any_gate_unmeas({"sim_only": "q397_sim__test300", "vlm_video": "q397_vlmvideo_ctl__test300", "measure_seq": "q397_ctledits__test300"}[run], unm)  # 19.0 -> 20.0, 19.3 -> 21.3, 5.0 -> 5.3
        calls = sum(r["calls_used"] for r in sc) / 300
        rows.append((label, checker, cols, allv, unm, calls))
    return rows


def locked_rows():
    """Locked-control agent rows at b8 (EXP-032 sec. 1; render takes only a seed, prompts-a3-v1). Unmeas. = delivered,
    gate pass and some key quantity not ok, plus not delivered: the same classes as arm_extras.json (checked on the
    EXP-002 arms). Overall pass and mean calls are checked against exp/results/EXP-032/main/readout.json."""
    off = json.load(open(os.path.join(RES32, "main", "readout.json")))["arms"]
    rows = []
    for run, key, label, checker in [
        ("e32-test-restricted_vlm_video-b8", "vlm_b8", r"\textcolor{pvVLM}{\rule{1.6ex}{1.6ex}}\ Video-VLM", "VLM on video"),
        ("e32-test-restricted-b8", "b8", r"\textcolor{pvOurs}{\rule{1.6ex}{1.6ex}}\ Reconciliation", "measurement"),
    ]:
        sc = jl(os.path.join(CK32, run, "scores.jsonl"))
        assert len(sc) == 300 and len({r["task_id"] for r in sc}) == 300, run
        allv = sum(bool(r["pass"]) for r in sc) / 300
        if abs(allv - off[key]["rate"]) > 1e-3:
            raise SystemExit(f"{run}: pass {allv:.4f} differs from readout.json {off[key]['rate']}")
        by = defaultdict(list)
        for r in sc:
            by[r["phenomenon"]].append(bool(r["pass"]))
        cols = [sum(by[p]) / len(by[p]) for p in COLS]
        unm = sum((not r.get("delivered", True)) or (bool(r.get("gate_pass")) and (not r.get("per_quantity") or any(
            q.get("status") != "ok" for q in r["per_quantity"].values()))) for r in sc) / 300
        unm = any_gate_unmeas({"vlm_b8": "q397_vlmvideo__test300", "b8": "q397_ours__test300"}[key], unm)  # 21.3 -> 22.3; reconciliation 2.7 either way
        calls = sum(r["calls_used"] for r in sc) / 300
        if abs(calls - off[key]["mean_calls"]) > 2e-3:
            raise SystemExit(f"{run}: mean calls {calls:.3f} differs from readout.json {off[key]['mean_calls']}")
        rows.append((label, checker, cols, allv, unm, calls))
    return rows


def locked_ind():
    """m-ind pass on the 240 single-event tasks for the locked rows (EXP-032 mind_006c_v2). Clips lost with a reclaimed
    render node are not the method's failure: per rule c they are dropped from the denominator (Video-VLM locked: 11 of
    240; Reconciliation b8: none)."""
    s = json.load(open(os.path.join(RES32, "mind_006c_v2", "summary_b16_b4_b8_vlm_b8.json")))
    arm, lost = s["rule3_per_arm"], s["rule_c_drop_lost"]["lost_tasks"]
    out = []
    for key in ("vlm-locked-vlm_b8", "A-locked-b8"):
        k = arm[key]["pass_mind"] * 240
        assert abs(k - round(k)) < 0.05, (key, k)  # pass_mind is stored to 4 decimals
        out.append(round(k) / (240 - len(lost[key])))
    return out


def r3_measure_row(sim):
    """Simulation-only agent with its delivered video re-picked by measurement among its own b8 renders (R3 item 2, D-202
 addendum 10-21T15:54Z; row added per the authors). Pass per event and overall: r3_per_task_table.csv, part 2_sim_only_b8,
    m014_measure; Indep.: mind_measure on the 240 single-event tasks. Unmeas. = no render or an unmeasurable picked clip
    (r3b_reselect_m014_offline.json per_task, clips in k order). Calls = the simulation-only agent's own: re-picking adds no
    generator call. Overall, per-event, m-ind and calls are checked against r3b_reselect_m014_offline.json and the
    simulation-only row."""
    rows = [r for r in csv.DictReader(open(os.path.join(R3, "r3_per_task_table.csv"))) if r["part"] == "2_sim_only_b8"]
    off = json.load(open(os.path.join(R3, "r3b_reselect_m014_offline.json")))
    assert len(rows) == 300 and len({r["task_id"] for r in rows}) == 300, len(rows)
    by = defaultdict(list)
    for r in rows:
        by[r["phenomenon"]].append(float(r["m014_measure"]))
    cols = [sum(by[p]) / len(by[p]) for p in COLS]
    allv = sum(float(r["m014_measure"]) for r in rows) / 300
    if abs(allv - off["sim_only_pass"]["measure"]["mean"]) > 1e-3:
        raise SystemExit(f"r3 measure: pass {allv:.4f} differs from readout {off['sim_only_pass']['measure']['mean']}")
    if any(abs(c - off["by_phenomenon"][p]["measure"]) > 1e-3 for c, p in zip(cols, COLS)):
        raise SystemExit("r3 measure: per-event pass differs from readout")
    ind = [float(r["mind_measure"]) for r in rows if r["mind_measure"] != ""]
    assert len(ind) == 240, len(ind)
    iv = sum(ind) / 240
    if abs(iv - off["mind_240"]["sim_only"]["measure"]["mean"]) > 1e-3:
        raise SystemExit(f"r3 measure: m-ind {iv:.4f} differs from readout")
    unm = 0
    for t, p in off["per_task"].items():
        if p["n_clips"] == 0:
            unm += 1
            continue
        k = int(p["measure_pick"].rsplit("-v", 1)[1])
        assert 1 <= k <= p["n_clips"] == len(p["clip_measurable"]), (t, k)
        unm += not p["clip_measurable"][k - 1]
    calls = off["mean_calls"]["sim_only"]
    if abs(calls - sim[5]) > 2e-3:
        raise SystemExit(f"r3 measure: calls {calls} differ from the simulation-only row {sim[5]:.3f}")
    return (r"\quad + measurement selection", "measurement", cols, allv, unm / 300, calls), iv


def ind_values(a, b):
    """Independent-measurer pass (m-ind-v1.1 + gate) on the 240 single-event test tasks, per row of tab:main
    (EXP-006c summary.json, D-087 / D-105; mock review 10-16 item 3). T2V rows have no m-ind records: '--'."""
    s6 = json.load(open(os.path.join(ROOT, "exp/results/EXP-006c/summary.json")))
    arm = s6["rule3_per_arm"]
    out = []
    for label, checker, *_ in a:
        if label.startswith("T2V"):
            out.append(None)
        elif label == "Controlled render, single sample":  # exact (D-312 add. 1); EXP-006c had 200 draws
            import exact_sel as X
            assert abs(s6["rule3_ctl_single_clip"]["pass_mind"] - X.pass_rate("ctl_mind", "random")) < 1e-3
            out.append(X.pass_rate("ctl_mind", "random"))
        else:
            import exact_sel as X
            assert label == "Controlled render, best of 8" and "measurement" in checker, label
            assert abs(s6["rule3_ctl_ref_b8_measure_pick"]["pass_mind"] - X.pass_rate("ctl_mind", "measure")) < 5e-3
            out.append(X.pass_rate("ctl_mind", "measure"))
    for run, (label, *_) in zip(("sim_only", "vlm_video", "measure_seq"), b):
        out.append(arm[run]["pass_mind"])
    return out


def test2_values():
    """Pass rate (m0.1.4) on the unseen split: EXP-034 test2, 150 tasks with readout rules registered before the runs
 (D-177 addendum 40; confirmation column of tab:main, D-221 item 5, 10-23). Agent arms are recomputed from
    readouts/readouts/e034r/arm_table_v3.jsonl (D-538, D-537: arm_table_v2 with the 14 measure_seq episodes cut by
    infrastructure replaced by EXP-034r, 119 -> 128 / 150; the other three arms and 136 cells unchanged; sim_only = the v2
    re-picked delivered videos) and checked against the readout;
 the T2V rows come from exp/results/EXP-034/t2v_test2_tasks.jsonl (a1_pool_readout --k 8 --bs 8
    --prefix 1 --draws 1 --vlm_fail drop, v2 VLM raw scores, as D-177 addendum 40), checked against the readout. Single
    sample = a random candidate's expected pass (b8 random, 1.25%), the definition of the test column (t2v_rows), not the
    registered first clip (prefix1, 0.0%). Keys: (label, checker) of the row."""
    arm = defaultdict(list)
    for l in open(os.path.join(ROOT, "readouts/readouts/e034r/arm_table_v3.jsonl")):
        r = json.loads(l)
        arm[r["arm"]].append(float(r["pass"]))
    assert all(len(v) == 150 for v in arm.values()), {k: len(v) for k, v in arm.items()}
    p = {k: sum(v) / 150 for k, v in arm.items()}
    readout = {"restricted": 0.867, "measure_seq": 0.853, "sim_only": 0.607, "restricted_vlm_video": 0.493}
    assert all(abs(p[k] - v) < 5e-4 for k, v in readout.items()), p
    t2v = [json.loads(l)["b8"] for l in open(os.path.join(ROOT, "exp/results/EXP-034/wmrfix/t2v_test2_tasks_minrule.jsonl"))]  # D-317: registered WMReward pick
    assert len(t2v) == 150
    m = {k: sum(r[k] for r in t2v) / 150 for k in ("random", "vlm", "wmr", "measure")}
    assert all(abs(m[k] - v) < 5e-4 for k, v in {"random": 0.0125, "vlm": 0.0139, "wmr": 0.0, "measure": 0.0933}.items()), m
    return {("T2V, single sample", "--"): m["random"], ("T2V, best of 8", "VLM"): m["vlm"], ("T2V, best of 8", "WMReward"): m["wmr"],
            ("T2V, best of 8", "oracle"): m["measure"], "sim": p["sim_only"], "vlm_lk": p["restricted_vlm_video"],
            "rec_lk": p["restricted"], "rec_ctl": p["measure_seq"]}


def test3_values():
    """Pass rate (m0.1.4) on the second sealed split: EXP-052 test3, 300 tasks, registered comparison family with Holm
 correction, all three hold (D-239 addendum 1, 10-25: add a test3 column, b8 only). From
    exp/results/EXP-052/readout_052.json pass_rates; S_best8_m = the simulation-only agent's 8 renders re-picked by
    measurement (\\MainRowSimOnlyMeasSel); T2V x8 + measurement = the oracle row; T2V x8 + 397B VLM = the VLM row. T2V single sample,
    T2V WMReward and Controlled render come from EXP-106. Arms not run on test3 (control edits, Video-VLM) stay '--'."""
    d = json.load(open(os.path.join(ROOT, "exp/results/EXP-052/readout_052.json")))
    p = d["pass_rates"]
    assert d["tasks"] == 300 and all(f["holds"] for f in d["family"]), [f["name"] for f in d["family"]]
    readout = {"A_locked": 0.8633, "sim_only": 0.5667, "S_best8_m": 0.7567, "T2V_x8_measure": 0.06, "T2V_x8_vlm": 0.0161}
    assert all(abs(p[k] - v) < 5e-4 for k, v in readout.items()), p
    # EXP-106 cells (T2V single sample, T2V WMReward: cell_values.json; Controlled render: 11-09, read_cell5.py, 149 / 300, recomputed on 4,800 clips)
    c106 = json.load(open(os.path.join(ROOT, "exp/results/EXP-106/cell_values.json")))
    c5 = open(os.path.join(ROOT, "readouts/readouts/e106_cell5/read_cell5_out.txt")).read()
    assert "CELL 5 (Controlled render, Unseen): num 149.000000 / den 300 = 0.496667 -> printed 49.7" in c5, "cell 5 readout changed"
    return {("T2V, best of 8", "VLM"): p["T2V_x8_vlm"], ("T2V, best of 8", "oracle"): p["T2V_x8_measure"],
            ("T2V, single sample", "--"): c106["1_t2v_unseen"]["value"], ("T2V, best of 8", "WMReward"): c106["2_t2v_wmreward_unseen"]["value"],
            ("Controlled render, single sample", "--"): 149 / 300,
            "sim": p["sim_only"], "simm": p["S_best8_m"], "rec_lk": p["A_locked"]}


def t2_of(t2, row):
    """(test2, test3) cells of a generated T2V / controlled-render row; t2 = (test2_values(), test3_values())."""
    label, checker = row[0], row[1]
    key = (label, "oracle" if "(= oracle)" in checker else checker)
    return tuple(t.get(key) for t in t2)


def render(rows, rank, ind=None, norank=False, t2=None):
    lines = []
    for i, (label, checker, cols, allv, unm, calls) in enumerate(rows):
        cells = []
        for j, v in enumerate(cols + [allv]):
            s = pct(v)
            if "(= oracle)" in checker or norank:
                pass
            elif s == rank[j][0]:
                s = r"\best{" + s + "}"
            elif s == rank[j][1]:
                s = r"\second{" + s + "}"
            cells.append(s)
        tail = "" if ind is None else " & " + ("--" if ind[i] is None else pct(ind[i]))
        if t2 is not None:
            tail += "".join(" & " + ("--" if u is None else pct(u)) for u in t2[i])
        lines.append(f"    {label} & {checker} & " + " & ".join(cells) + f" & {pct(unm)} & {calls:.2f}{tail} \\\\")
    return "\n".join(lines) + "\n"


def render_ub(rows, ind=None, t2=None):
    """Upper-bound rows (best of 8 by our measurer = oracle of the pool, D-023 / D-032): not methods, never ranked; every
    cell wrapped in \\pvUB{} (defined in tables/main_results.tex as grey text), since a row spans several & cells."""
    names = {"T2V, best of 8": "T2V, best of 8 (oracle)",
             "Controlled render, best of 8": "Controlled render, best of 8 (oracle, 8 calls)"}
    lines = []
    for i, (label, checker, cols, allv, unm, calls) in enumerate(rows):
        cells = [names[label], "measurement"] + [pct(v) for v in cols + [allv]] + [pct(unm), f"{calls:.2f}"]
        if ind is not None:
            cells.append("--" if ind[i] is None else pct(ind[i]))
        if t2 is not None:
            cells += ["--" if u is None else pct(u) for u in t2[i]]
        lines.append("    " + " & ".join("\\pvUB{" + c + "}" for c in cells) + " \\\\")
    return "\n".join(lines) + "\n"


def write(path, text):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        f.write(text)
    os.replace(tmp, path)


def main():
    a, b, lk = t2v_rows() + ctl_rows(), agent_rows(), locked_rows()
    sim, vlm_ctl, rec_ctl = b  # sim_only, vlm_video (control edits), measure_seq (control edits)
    vlm_lk, rec_lk = lk        # EXP-032 locked rows: Video-VLM, Reconciliation (ours)
    simm, i_simm = r3_measure_row(sim)  # simulation-only agent, own renders re-picked by measurement
    # control rows (D-172) stay out of the best / second marks; the locked rows of EXP-032 join the ranking. The re-picked row is
    # unranked too: under m0.1.4 it is the oracle of the simulation-only pool (picked and scored by the same measurer)
    rank = []
    for j in range(len(COLS) + 1):
        vals = sorted({pct((r[2] + [r[3]])[j]) for r in a + [sim] + lk if "(= oracle)" not in r[1]}, key=float, reverse=True)
        rank.append((vals[0], vals[1] if len(vals) > 1 else None))
    ind = ind_values(a, b)
    ia, (i_sim, i_vlm, i_rec) = ind[:len(a)], ind[len(a):]
    i_vlm_lk, i_rec_lk = locked_ind()
    t2 = (test2_values(), test3_values())
    u = lambda k: tuple(t.get(k) for t in t2)  # (test2, test3) cells of an agent row
    os.makedirs(OUT, exist_ok=True)
    hdr = ("% GENERATED by paper/tools/make_main_table.py from exp/results/EXP-002/test, EXP-032 and EXP-024/r3 (D-049; rows split"
           " per D-172; locked rows D-173; re-picked row D-202; unseen columns EXP-034 test2, D-221, and EXP-052 test3, D-239). Do not edit.\n")

    def one(name, row, i, norank=False, u=(None, None)):
        # rows are wrapped in macros: \input cannot sit inside a tabular before \midrule; *Ind adds the m-ind and unseen columns
        return ("\\gdef\\" + name + "{%\n" + render([row], rank, norank=norank)
                + "}\n\\gdef\\" + name + "Ind{%\n" + render([row], rank, [i], norank=norank, t2=[u]) + "}\n")

    # upper bounds (= oracle rows) go to their own macro, shown grey in a separate "Upper bounds" group (W20, the authors 10-19)
    keep = [i for i, r in enumerate(a) if "(= oracle)" not in r[1]]
    ub = [i for i, r in enumerate(a) if "(= oracle)" in r[1]]
    a_na, ia_na = [a[i] for i in keep], [ia[i] for i in keep]
    a_ub, ia_ub = [a[i] for i in ub], [ia[i] for i in ub]
    assert len(a_ub) == 2, [r[0] for r in a_ub]
    write(os.path.join(OUT, "main_rows.tex"), hdr
          + "\\gdef\\MainRowsNoAgent{%\n" + render(a_na, rank) + "}\n"
          + "\\gdef\\MainRowsNoAgentInd{%\n" + render(a_na, rank, ia_na, t2=[t2_of(t2, r) for r in a_na]) + "}\n"
          + "\\gdef\\MainRowsUpperBound{%\n" + render_ub(a_ub) + "}\n"
          + "\\gdef\\MainRowsUpperBoundInd{%\n" + render_ub(a_ub, ia_ub, [t2_of(t2, r) for r in a_ub]) + "}\n"
          + one("MainRowSimOnly", sim, i_sim, u=u("sim"))
          + one("MainRowSimOnlyMeasSel", simm, i_simm, norank=True, u=u("simm"))
          + one("MainRowVLMVideoLocked", vlm_lk, i_vlm_lk, u=u("vlm_lk"))
          + one("MainRowReconLocked", rec_lk, i_rec_lk, u=u("rec_lk"))
          + one("MainRowCtlEdits", rec_ctl, i_rec, norank=True, u=u("rec_ctl"))
          + one("MainRowVLMVideoCtlEdits", vlm_ctl, i_vlm, norank=True))
    for r in a + b + lk + [simm]:
        print(f"{r[0][-22:]:>22} {r[1]:>18} all={pct(r[3])} unm={pct(r[4])} calls={r[5]:.2f}")
    print("ind locked: vlm", i_vlm_lk, "recon", i_rec_lk, "| ind re-picked", i_simm)


if __name__ == "__main__":
    main()
