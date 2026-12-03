"""EXP-019 readout (exp/queue/EXP-019.md; CPU only, 0 model / GPU / generator calls): a per-phenomenon paired intervals and
b step 2 subsets, reconciliation agent (EXP-002 test measure_seq b4 / b8 / b16) vs measure-and-stop resampling.

Resampling = D-105 item 2 unchanged: tools/d105/common.py build_pool() (the EXP-002 test controlled pool, 300 tasks x 16
clips, A1 pass / gate / sel_measure, stop_vis, m-ind) and tools/d105/resample_stop.py walk(), the same numpy
default_rng(20261010) stream (200 rng.permutation(16) per task over the 300 sorted test tasks), b4 / b8 / b16 prefixes of the
same orders, per-task value = mean over the 200 orders. Delivery when the stop never fires within b: D-105 left it open, all
three variants are reported (best = harness best_measured, the measure_seq exhaustion rule; last; none = fail); the
headline uses best. walk_idx() below returns the delivered clip so the m-ind verdict can be read; it is checked against
resample_stop.walk() on every draw, and the per-task m0.1.4 values against exp/results/D-105/resample_stop_tasks.jsonl
exactly (the "b8 = 86.2" reproduction; any mismatch -> exit 3, report to research).
Agent: CK/EXP-002/test-measure_seq{-b4,,-b16}/scores.jsonl (pass, calls_used), m-ind verdicts exp/results/EXP-006c/
per_task.json (240 single-phenomenon tasks). Controlled Best-of-8 (= oracle): exp/results/EXP-002/test/a1_ctl_tasks.jsonl
b8.measure; m-ind from exp/results/D-105/selectors_mind_tasks.jsonl b8.mind.measure. Per-class agent and Best-of-8 b8 pass
rates are checked against tab:main (paper/tables/gen/main_rows.tex) before any number is written.
Sign: agent - resample (D-105 printed resample - measure_seq). Bootstrap: A1.boot_idx(n) per class / group, 10,000, seed 0.
b step 2 groups are read from exp/results/EXP-019/groups_k.json (step 1, before this script read any
measure_seq file; its md5 must equal the committed blob).
usage: python3 tools/exp019/readout.py --out exp/results/EXP-019"""
import argparse
import collections
import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
from decimal import ROUND_HALF_UP, Decimal

import numpy as np

PV = os.environ.get("SRM_REPO_ROOT", "<REPO_ROOT>")
sys.path.insert(0, f"{PV}/tools/d105")
import common as K  # noqa: E402


def load(name, path):
    sp = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


RS = load("e19_resample_stop", f"{PV}/tools/d105/resample_stop.py")
from srm.consts import PRIMARY  # noqa: E402
from srm.tolerance import within  # noqa: E402

ARMS = RS.ARMS                                   # {4: measure_seq-b4, 8: measure_seq, 16: measure_seq-b16}
DELIV = RS.DELIV                                 # best, last, none
COLS = ["freefall", "projectile", "bounce", "pendulum", "collision", "collision_projectile"]   # = tab:main columns
CN = {"freefall": "落体", "projectile": "抛体", "bounce": "反弹", "pendulum": "摆", "collision": "碰撞",
      "collision_projectile": "两事件复合"}
GROUPS_COMMIT = "50800bb"


def walk_idx(C, order, b):
    """resample_stop.walk with the delivered clip index per variant (None = nothing delivered)."""
    bb = min(b, len(order))
    for j in range(bb):
        if C[order[j]]["stop_vis"]:
            i = order[j]
            return j + 1, True, {"best": i, "last": i, "none": i}
    best = min(range(bb), key=lambda j: (C[order[j]]["sel_measure"], -C[order[j]]["conf"], j))
    return bb, False, {"best": order[best], "last": order[bb - 1], "none": None}


def pct(x):
    """= paper/tools/make_main_table.py pct (one decimal, half up)"""
    return str(Decimal(repr(round(100 * float(x), 6))).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def tab_main_row(label):
    for l in open(f"{PV}/paper/tables/gen/main_rows.tex"):
        if l.strip().startswith(label):
            v = [re.sub(r"\\(best|second)\{([^}]*)\}", r"\2", x).strip() for x in l.split("&")[2:9]]
            return v
    raise SystemExit(f"tab:main row {label!r} not found")


def mc(x, idx):
    return K.mean_ci(x, idx)


def diff(a, b, idx):
    return K.mean_ci(np.asarray(a, float) - np.asarray(b, float), idx)


def verdict(ci):
    return ">0" if ci[0] > 0 else "<0" if ci[1] < 0 else "跨 0"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    checks = {}
    tasks, keep, pools, bchecks = K.build_pool()
    checks["pool"] = bchecks
    checks["clips_vs_a1_ctl_clips"] = K.check_a1_clips(pools)
    ks = set(keep)
    # ---- resampling, D-105 orders ----
    rng = np.random.default_rng(K.DRAW_SEED)
    R = {}
    n_walk_mismatch = 0
    for t in tasks:
        C = pools[t]
        perms = [rng.permutation(len(C)) for _ in range(K.DRAWS)]
        row = {}
        for b in K.BS:
            acc = {d: 0.0 for d in DELIV}
            accm = {d: 0.0 for d in DELIV}
            calls = stops = 0.0
            for o in perms:
                o = list(o)
                n, s, p = RS.walk(C, o, b)
                n2, s2, di = walk_idx(C, o, b)
                pp = {d: (0.0 if di[d] is None else float(C[di[d]]["pass"])) for d in DELIV}
                n_walk_mismatch += (n, s, p) != (n2, s2, pp)
                calls += n
                stops += s
                for d in DELIV:
                    acc[d] += p[d]
                    if t in ks:
                        accm[d] += 0.0 if di[d] is None else float(C[di[d]]["mind"])
            row[b] = {"pass": {d: v / K.DRAWS for d, v in acc.items()}, "calls": calls / K.DRAWS,
                      "stop_rate": stops / K.DRAWS,
                      "mind": {d: v / K.DRAWS for d, v in accm.items()} if t in ks else None}
        R[t] = row
    ref = {json.loads(l)["task_id"]: json.loads(l) for l in open(f"{PV}/exp/results/D-105/resample_stop_tasks.jsonl") if l.strip()}
    mism = [t for t in tasks for b in K.BS
            if R[t][b]["pass"] != ref[t][f"random_b{b}"]["pass"] or R[t][b]["calls"] != ref[t][f"random_b{b}"]["calls"]
            or R[t][b]["stop_rate"] != ref[t][f"random_b{b}"]["stop_rate"]]
    b8_all = float(np.mean([R[t][8]["pass"]["best"] for t in tasks]))
    checks["resample_reproduction"] = {"walk_idx_vs_walk_mismatch_draws": n_walk_mismatch,
                                       "per_task_vs_d105_tasks_jsonl_mismatch": len(mism), "first": mism[:5],
                                       "b8_best_300": round(b8_all, 4), "b8_pct": pct(b8_all)}
    # ---- agent ----
    A = {b: RS.arm_rows(arm)[0] for b, arm in ARMS.items()}
    for b, arm in ARMS.items():
        assert set(A[b]) == set(tasks) and all(A[b][t].get("delivered") is not None for t in tasks), arm
    P6 = json.load(open(f"{PV}/exp/results/EXP-006c/per_task.json"))["per_task"]
    checks["agent_m014_vs_exp006c"] = sum(bool(P6[t][ARMS[b]]["m014"]) != bool(A[b][t]["pass"]) for t in keep for b in K.BS)
    phen = {t: pools[t][0]["phenomenon"] for t in tasks}
    checks["phenomena"] = dict(collections.Counter(phen.values()))
    assert set(phen.values()) == set(COLS), checks["phenomena"]
    checks["agent_phen_vs_scores"] = sum(A[8][t]["phenomenon"] != phen[t] for t in tasks)
    bon = {json.loads(l)["task_id"]: json.loads(l)["b8"]["measure"] for l in open(f"{PV}/exp/results/EXP-002/test/a1_ctl_tasks.jsonl") if l.strip()}
    bonm = {}
    for l in open(f"{PV}/exp/results/D-105/selectors_mind_tasks.jsonl"):
        if l.strip():
            r = json.loads(l)
            if r["task_id"] in ks:
                bonm[r["task_id"]] = r["b8"]["mind"]["measure"]
    # tab:main per-class check
    ag8 = {p: np.mean([float(A[8][t]["pass"]) for t in tasks if phen[t] == p]) for p in COLS}
    bo8 = {p: np.mean([bon[t] for t in tasks if phen[t] == p]) for p in COLS}
    got_a = [pct(ag8[p]) for p in COLS] + [pct(np.mean([float(A[8][t]["pass"]) for t in tasks]))]
    got_b = [pct(bo8[p]) for p in COLS] + [pct(np.mean([bon[t] for t in tasks]))]
    want_a = tab_main_row(r"\textcolor{pvOurs}{\rule{1.6ex}{1.6ex}}\ Reconciliation & measurement")
    want_b = tab_main_row("Controlled render, best of 8 & measurement (= oracle)")
    checks["tab_main"] = {"agent": [got_a, want_a, got_a == want_a], "best_of_8": [got_b, want_b, got_b == want_b]}
    bad = (n_walk_mismatch or mism or checks["resample_reproduction"]["b8_pct"] != "86.2" or checks["agent_m014_vs_exp006c"]
           or checks["agent_phen_vs_scores"] or got_a != want_a or got_b != want_b or checks["clips_vs_a1_ctl_clips"]["mismatch"])
    if bad:
        print(json.dumps(checks, indent=1, default=str))
        print("STOP: reproduction / consistency check failed -- report to research")
        sys.exit(3)

    def block(ts, judge="m014"):
        """agent - resample at b4 / b8 / b16 (3 delivery variants), calls, b8 agent - Best-of-8, for one task set."""
        idx = K.A1.boot_idx(len(ts))
        out = {"n_tasks": len(ts)}
        for b in K.BS:
            if judge == "m014":
                ag = [float(A[b][t]["pass"]) for t in ts]
                rs = {d: [R[t][b]["pass"][d] for t in ts] for d in DELIV}
            else:
                ag = [float(P6[t][ARMS[b]]["mind"]) for t in ts]
                rs = {d: [R[t][b]["mind"][d] for t in ts] for d in DELIV}
            ac = [float(A[b][t]["calls_used"]) for t in ts]
            rc = [R[t][b]["calls"] for t in ts]
            V = {"agent": {"arm": ARMS[b], "pass": mc(ag, idx), "mean_calls": mc(ac, idx)},
                 "resample": {d: mc(rs[d], idx) for d in DELIV}, "resample_mean_calls": mc(rc, idx),
                 "agent_minus_resample": {d: diff(ag, rs[d], idx) for d in DELIV},
                 "calls_agent_minus_resample": diff(ac, rc, idx)}
            V["verdict_best"] = verdict(V["agent_minus_resample"]["best"]["ci95"])
            V["verdict_all_variants"] = {d: verdict(V["agent_minus_resample"][d]["ci95"]) for d in DELIV}
            if b == 8:
                bo = [bon[t] for t in ts] if judge == "m014" else [bonm[t] for t in ts]
                V["best_of_8"] = mc(bo, idx)
                V["agent_minus_best_of_8"] = diff(ag, bo, idx)
            out[f"b{b}"] = V
        return out

    # ---- a ----
    per = {"exp": "EXP-019", "part": "a", "sign": "agent - resample", "delivery_headline": "best",
           "order_seed": K.DRAW_SEED, "draws": K.DRAWS, "n_boot": K.A1.NBOOT, "boot_seed": 0,
           "note": "subgroup analysis, six classes, no multiplicity correction (spec)", "m014": {}, "mind": {}, "checks": checks}
    for p in COLS:
        per["m014"][p] = block([t for t in tasks if phen[t] == p])
    per["m014"]["all300"] = block(tasks)
    for p in COLS[:5]:
        per["mind"][p] = block([t for t in keep if phen[t] == p], "mind")
    per["mind"]["all240"] = block(keep, "mind")
    # ---- b step 2 ----
    gk_path = f"{PV}/exp/results/EXP-019/groups_k.json"
    blob = subprocess.run(["git", "-C", PV, "show", f"{GROUPS_COMMIT}:exp/results/EXP-019/groups_k.json"], capture_output=True).stdout
    checks["groups_k_md5_equals_commit"] = hashlib.md5(blob).hexdigest() == hashlib.md5(open(gk_path, "rb").read()).hexdigest()
    assert checks["groups_k_md5_equals_commit"], "groups_k.json differs from the step-1 commit"
    G = json.load(open(gk_path))
    sub = {"exp": "EXP-019", "part": "b step 2 (exploratory)", "S_err_rule": G["S_err_rule"], "sign": "agent - resample",
           "delivery_headline": "best", "groups": {}, "S_err_descriptive": {}}
    for g, ts in G["groups"].items():
        sub["groups"][g] = block(sorted(ts))
    hid = {r["task_id"]: r["ref"] for r in G["per_task"]}
    S = sorted(G["groups"]["S_err"])
    for b, arm in ARMS.items():
        E = f"{K.C2}/test-{arm}/episodes"
        rows = []
        for t in S:
            r = A[b][t]
            st = json.load(open(f"{E}/{r['episode_id']}/state.json"))
            sims = list(st["sims"])
            vids = list(st["videos"].values())
            fin = st.get("final_video_id")
            dsid = st["videos"][fin]["sim_id"] if fin else None
            kq = {}
            if dsid:
                fp = f"{E}/{r['episode_id']}/sims/{dsid}.json"
                kq = (json.load(open(fp)) if os.path.isfile(fp) else {}).get("key_quantities") or {}
                inline = (st["sims"].get(dsid) or {}).get("key_quantities") or {}
                checks.setdefault(f"delivered_kq_file_vs_inline_{arm}", 0)
                checks[f"delivered_kq_file_vs_inline_{arm}"] += kq != inline
            ph = phen[t]
            right = bool(dsid) and all(within(n, kq.get(n), hid[t][n]) for n in PRIMARY[ph])
            rows.append({"task_id": t, "phenomenon": ph, "pass": bool(r["pass"]), "delivered": bool(fin),
                         "first_sim": sims[0] if sims else None, "first_render_sim": vids[0]["sim_id"] if vids else None,
                         "delivered_sim": dsid, "n_programs": len(sims), "delivered_program_right": right})
        pas = [x for x in rows if x["pass"]]
        frac = lambda xs, f: {"n": sum(map(f, xs)), "of": len(xs), "share": round(sum(map(f, xs)) / len(xs), 4) if xs else None}
        sub["S_err_descriptive"][f"b{b}"] = {
            "agent_pass": frac(rows, lambda x: x["pass"]),
            "passed_delivered_differs_from_first_program": frac(pas, lambda x: x["delivered_sim"] != x["first_sim"]),
            "passed_delivered_differs_from_first_rendered_program": frac(pas, lambda x: x["delivered_sim"] != x["first_render_sim"]),
            "first_program_differs_from_first_rendered": frac(rows, lambda x: x["first_sim"] != x["first_render_sim"]),
            "delivered_program_right_all": frac(rows, lambda x: x["delivered_program_right"]),
            "delivered_program_right_among_passed": frac(pas, lambda x: x["delivered_program_right"]),
            "not_delivered": sum(not x["delivered"] for x in rows), "per_task": rows}
    sub["S_err_share_of_test"] = G["S_err_share_of_test"]
    sub["S_err_phenomena"] = G["group_phenomena"]["S_err"]
    sub["group_sizes"] = G["group_sizes"]
    sub["checks"] = {k: v for k, v in checks.items() if k.startswith(("delivered_kq", "groups_k"))}
    K.wjson(os.path.join(a.out, "per_phenomenon.json"), per)
    K.wjson(os.path.join(a.out, "subset.json"), sub)
    # ---- readout.md ----
    f3 = lambda m: f"{m['mean']:+.3f} [{m['ci95'][0]:+.3f}, {m['ci95'][1]:+.3f}]"
    p1 = lambda m: f"{100 * m['mean']:.1f}"
    L = ["# EXP-019 读数（tools/exp019/readout.py；规格 exp/queue/EXP-019.md <RUN_COMMIT>）", "",
         "符号 agent − 重采样；重采样 = D-105 补记第 2 条原代码和随机顺序（种子 20261010，每题 200 个顺序），按题配对 bootstrap "
         "10,000 次，种子 0。b 内一直不停时交什么：三种口径都算，表里是「交测得最好的」（= measure_seq 自己的用完预算交付规则），"
         "另两种见 json 的 verdict_all_variants。",
         f"复现：重采样 b8 = {checks['resample_reproduction']['b8_pct']}（逐题和 D-105 resample_stop_tasks.jsonl 完全一致）；"
         f"agent 和受控 Best-of-8 的分现象 b8 与 tab:main 一致（{' / '.join(want_a[:6])}；{' / '.join(want_b[:6])}）。", "",
         "## a：分现象（m0.1.4 + 一致性门槛，300 题；子组分析，六类未做多重比较校正）", ""]
    for b in K.BS:
        L += [f"### b{b}", "", "| 类 | 题数 | agent | 重采样 | agent − 重采样 [95%] | 读法 | 调用 agent / 重采样 |" +
              (" Best-of-8 | agent − Best-of-8 [95%] |" if b == 8 else ""),
              "|---|---|---|---|---|---|---|" + ("---|---|" if b == 8 else "")]
        for p in COLS + ["all300"]:
            V = per["m014"][p][f"b{b}"]
            name = CN.get(p, "全部")
            L.append(f"| {name} | {per['m014'][p]['n_tasks']} | {p1(V['agent']['pass'])} | {p1(V['resample']['best'])} | "
                     f"{f3(V['agent_minus_resample']['best'])} | {'打平' if V['verdict_best'] == '跨 0' else V['verdict_best']} | "
                     f"{V['agent']['mean_calls']['mean']:.2f} / {V['resample_mean_calls']['mean']:.2f} |" +
                     (f" {p1(V['best_of_8'])} | {f3(V['agent_minus_best_of_8'])} |" if b == 8 else ""))
        L.append("")
    L += ["事先定的写法（b8）："]
    for p in COLS:
        V = per["m014"][p]["b8"]
        d = V["agent_minus_resample"]["best"]
        s = {">0": f"在{CN[p]}类上，对账 agent 胜过测过就停的重采样 {f3(d)}（子组分析，六类未校正）",
             "<0": f"在{CN[p]}类上，对账 agent 不如测过就停的重采样 {f3(d)}（子组分析，六类未校正）",
             "跨 0": f"{CN[p]}类：打平 {f3(d)}（子组分析，六类未校正）"}[V["verdict_best"]]
        alt = {d_: v for d_, v in V["verdict_all_variants"].items() if v != V["verdict_best"]}
        L.append(f"- {s}" + (f"；其他交付口径读法不同：{alt}" if alt else ""))
    L += ["", "### m-ind-v1.1 版（240 道单现象题）", "",
          "| 类 | 题数 | b | agent | 重采样 | agent − 重采样 [95%] | 读法 | b8 Best-of-8 | agent − Best-of-8 |", "|---|---|---|---|---|---|---|---|---|"]
    for p in COLS[:5] + ["all240"]:
        for b in K.BS:
            V = per["mind"][p][f"b{b}"]
            L.append(f"| {CN.get(p, '全部单现象')} | {per['mind'][p]['n_tasks']} | {b} | {p1(V['agent']['pass'])} | "
                     f"{p1(V['resample']['best'])} | {f3(V['agent_minus_resample']['best'])} | "
                     f"{'打平' if V['verdict_best'] == '跨 0' else V['verdict_best']} | " +
                     (f"{p1(V['best_of_8'])} | {f3(V['agent_minus_best_of_8'])} |" if b == 8 else " | |"))
    alts = [(p, b, {d_: f"{v} {f3(per[j][p][f'b{b}']['agent_minus_resample'][d_])}" for d_, v in
                    per[j][p][f"b{b}"]["verdict_all_variants"].items()}, j)
            for j in ("m014", "mind") for p in per[j] for b in K.BS
            if len(set(per[j][p][f"b{b}"]["verdict_all_variants"].values())) > 1]
    L += ["", "交付口径（b 内一直不停时交什么）读法不同的格子：" + ("无" if not alts else "")]
    L += [f"- {'m-ind' if j == 'mind' else 'm0.1.4'} {CN.get(p, p)} b{b}：{v}" for p, b, v, j in alts]
    L += ["", f"## b：「规划常出错」子集（探索性；分组由候选池事先定，第 1 步 {GROUPS_COMMIT}）", "",
          f"S_err 规则 {G['S_err_rule']}（{{k≤1}} 只有 {G['n_k_le1']} 题 < 30，按规格改 {{k≤2}}）；S_err {len(S)} 题，"
          f"占测试集 {100 * G['S_err_share_of_test']:.1f}%，构成 {', '.join(f'{CN[k]} {v}' for k, v in G['group_phenomena']['S_err'].items())}。"
          "分组依据是候选池，和重采样基线的输入相关（k 小的题上重采样天然吃亏）。"
          f"缺量（仿真 key_quantities 为空，按「不对」计）：全测试集 {G['records']['tasks_with_any_missing']} 题 / "
          f"{G['records']['empty_kq']} 个程序，其中 S_err 里 "
          f"{sum(any(q['record'] != 'ok' for q in r['programs']) for r in G['per_task'] if r['task_id'] in set(S))} 题 / "
          f"{sum(q['record'] != 'ok' for r in G['per_task'] if r['task_id'] in set(S) for q in r['programs'])} 个程序。", "",
          "| 组 | 题数 | b | agent | 重采样 | agent − 重采样 [95%] | 读法 | 调用 agent / 重采样 |", "|---|---|---|---|---|---|---|---|"]
    for g in G["groups"]:
        for b in K.BS:
            V = sub["groups"][g][f"b{b}"]
            L.append(f"| {g} | {sub['groups'][g]['n_tasks']} | {b} | {p1(V['agent']['pass'])} | {p1(V['resample']['best'])} | "
                     f"{f3(V['agent_minus_resample']['best'])} | {'打平' if V['verdict_best'] == '跨 0' else V['verdict_best']} | "
                     f"{V['agent']['mean_calls']['mean']:.2f} / {V['resample_mean_calls']['mean']:.2f} |")
    D8 = sub["S_err_descriptive"]["b8"]
    V = sub["groups"]["S_err"]["b8"]
    d = V["agent_minus_resample"]["best"]
    L += ["", "S_err 描述（b8）：",
          f"- agent 通过 {D8['agent_pass']['n']}/{D8['agent_pass']['of']}；通过的题里交付程序和 agent 第一个程序（第一次仿真）不同："
          f"{D8['passed_delivered_differs_from_first_program']['n']}/{D8['passed_delivered_differs_from_first_program']['of']}；"
          f"和第一次渲染用的程序不同：{D8['passed_delivered_differs_from_first_rendered_program']['n']}/"
          f"{D8['passed_delivered_differs_from_first_rendered_program']['of']}（第一次仿真 ≠ 第一次渲染程序的题 "
          f"{D8['first_program_differs_from_first_rendered']['n']}/{D8['first_program_differs_from_first_rendered']['of']}）。",
          f"- agent 交付程序按第 1 步判据「对」：{D8['delivered_program_right_all']['n']}/{D8['delivered_program_right_all']['of']}"
          f"（通过的题里 {D8['delivered_program_right_among_passed']['n']}/{D8['delivered_program_right_among_passed']['of']}）；"
          f"没交付 {D8['not_delivered']}。", "", "事先定的写法（S_err b8）："]
    if V["verdict_best"] == ">0":
        L.append(f"- 在规划常出错的题上（探索性分析，分组事先由候选池定，不看 agent 结果），对账 agent 胜过测过就停的重采样 {f3(d)}："
                 f"改程序的循环在这里起作用。S_err 占测试集 {100 * G['S_err_share_of_test']:.1f}%。")
    else:
        L.append(f"- S_err b8 {'打平' if V['verdict_best'] == '跨 0' else '<0'}：{f3(d)}，S_err 占测试集 "
                 f"{100 * G['S_err_share_of_test']:.1f}%。按规格照写，由作者上报，附选项（研究定）。")
    alt = {d_: v for d_, v in V["verdict_all_variants"].items() if v != V["verdict_best"]}
    if alt:
        L.append(f"- 其他交付口径读法不同：{alt}")
    open(os.path.join(a.out, "readout.md.tmp"), "w").write("\n".join(L) + "\n")
    os.replace(os.path.join(a.out, "readout.md.tmp"), os.path.join(a.out, "readout.md"))
    print(json.dumps(checks, indent=1, default=str))
    print("\n".join(L))


if __name__ == "__main__":
    main()
