#!/usr/bin/env python3
"""EXP-032 post hoc description outside the spec (2026-10-18T08:3xZ; added after the A-locked b8 raw numbers were seen, descriptive only):
test set, b8, A-locked - measure-and-stop resampling. Resampling = EXP-019 (D-141 add. 1) unchanged: tools/d105/common.py
build_pool() + tools/d105/resample_stop.py walk() + tools/exp019/readout.py walk_idx(), numpy default_rng(20261010), 200
rng.permutation(16) per task over the 300 sorted test tasks, per-task value = mean over the 200 orders; delivery when the stop
never fires within b: best (headline) / last / none all reported. CPU only, 0 model / GPU / generator calls.
Agent = A-locked b8: CK/EXP-032/<run>/scores.jsonl (pass, calls_used); m-ind = exp/results/EXP-032/mind_006c/per_task_b8.json.
Subsets: S_err and k>=3 from exp/results/EXP-019/groups_k.json (md5 == step-1); also all 300 and per class.
Self-checks (exit 3 on any failure): resample per task == D-105 resample_stop_tasks.jsonl and b8 = 86.2; walk_idx == walk on
every draw; the same code with agent = free (EXP-002 measure_seq) reproduces EXP-019 per_phenomenon.json / subset.json b8
cells exactly; A-locked b8 pass rate == exp/results/EXP-032/main/readout.json; m-ind 146/240 == mind_006c summary.
Sign: A-locked - resample. Bootstrap A1.boot_idx(n) per set, 10,000, seed 0.
usage: python3 tools/exp032/e32_posthoc_resample.py --run e32-test-restricted-b8 --out exp/results/EXP-032/posthoc_resample
"""
import argparse
import hashlib
import importlib.util
import json
import os
import subprocess
import sys

import numpy as np

PV = os.environ.get("SRM_REPO_ROOT", "<REPO_ROOT>")
CK = os.environ.get("SRM_RUNS_ROOT", "<RUNS_ROOT>")


def load(name, path):
    sp = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


E19 = load("e19_readout", f"{PV}/tools/exp019/readout.py")   # K (d105 common), RS, walk_idx, mc, diff, verdict, pct, COLS, CN
K, RS = E19.K, E19.RS
DELIV, COLS, CN = E19.DELIV, E19.COLS, E19.CN
B = 8


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="e32-test-restricted-b8")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    checks = {}
    tasks, keep, pools, bchecks = K.build_pool()
    checks["pool"] = bchecks
    checks["clips_vs_a1_ctl_clips"] = K.check_a1_clips(pools)
    ks = set(keep)
    # ---- resampling: EXP-019 loop, verbatim ----
    rng = np.random.default_rng(K.DRAW_SEED)
    R, n_walk_mismatch = {}, 0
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
                n2, s2, di = E19.walk_idx(C, o, b)
                pp = {d: (0.0 if di[d] is None else float(C[di[d]]["pass"])) for d in DELIV}
                n_walk_mismatch += (n, s, p) != (n2, s2, pp)
                calls += n
                stops += s
                for d in DELIV:
                    acc[d] += p[d]
                    if t in ks:
                        accm[d] += 0.0 if di[d] is None else float(C[di[d]]["mind"])
            row[b] = {"pass": {d: v / K.DRAWS for d, v in acc.items()}, "calls": calls / K.DRAWS, "stop_rate": stops / K.DRAWS,
                      "mind": {d: v / K.DRAWS for d, v in accm.items()} if t in ks else None}
        R[t] = row
    ref = {json.loads(l)["task_id"]: json.loads(l) for l in open(f"{PV}/exp/results/D-105/resample_stop_tasks.jsonl") if l.strip()}
    mism = [t for t in tasks for b in K.BS
            if R[t][b]["pass"] != ref[t][f"random_b{b}"]["pass"] or R[t][b]["calls"] != ref[t][f"random_b{b}"]["calls"]
            or R[t][b]["stop_rate"] != ref[t][f"random_b{b}"]["stop_rate"]]
    b8_all = float(np.mean([R[t][8]["pass"]["best"] for t in tasks]))
    checks["resample_reproduction"] = {"walk_idx_vs_walk_mismatch_draws": n_walk_mismatch,
                                       "per_task_vs_d105_tasks_jsonl_mismatch": len(mism), "b8_pct": E19.pct(b8_all)}
    phen = {t: pools[t][0]["phenomenon"] for t in tasks}
    # ---- groups (EXP-019 step 1) ----
    gk = f"{PV}/exp/results/EXP-019/groups_k.json"
    blob = subprocess.run(["git", "-C", PV, "show", f"{E19.GROUPS_COMMIT}:exp/results/EXP-019/groups_k.json"], capture_output=True).stdout
    checks["groups_k_md5_equals_commit"] = hashlib.md5(blob).hexdigest() == hashlib.md5(open(gk, "rb").read()).hexdigest()
    G = json.load(open(gk))
    # ---- agents ----
    sc = {r["task_id"]: r for r in map(json.loads, open(f"{CK}/EXP-032/{a.run}/scores.jsonl"))}
    assert set(sc) == set(tasks), "A-locked scores.jsonl does not cover the 300 test tasks"
    checks["alocked_phen_vs_pool"] = sum(sc[t]["phenomenon"] != phen[t] for t in tasks)
    PM = json.load(open(f"{PV}/exp/results/EXP-032/mind_006c/per_task_b8.json"))["per_task"]
    AL = {t: {"pass": float(sc[t]["pass"]), "calls": float(sc[t]["calls_used"]),
              "mind": float(PM[t]["A-locked-b8"]["mind"]) if t in ks else None} for t in tasks}
    ro = json.load(open(f"{PV}/exp/results/EXP-032/main/readout.json"))
    checks["alocked_b8_pass"] = round(float(np.mean([AL[t]["pass"] for t in tasks])), 4)
    checks["alocked_b8_mind_240"] = int(sum(AL[t]["mind"] for t in keep))
    fr = RS.arm_rows(RS.ARMS[8])[0]
    P6 = json.load(open(f"{PV}/exp/results/EXP-006c/per_task.json"))["per_task"]
    FREE = {t: {"pass": float(fr[t]["pass"]), "calls": float(fr[t]["calls_used"]),
                "mind": float(P6[t][RS.ARMS[8]]["mind"]) if t in ks else None} for t in tasks}

    def block(AG, ts, judge="pass"):
        idx = K.A1.boot_idx(len(ts))
        ag = [AG[t][judge] for t in ts]
        rs = {d: [R[t][B]["pass" if judge == "pass" else "mind"][d] for t in ts] for d in DELIV}
        ac, rc = [AG[t]["calls"] for t in ts], [R[t][B]["calls"] for t in ts]
        V = {"n_tasks": len(ts), "agent": E19.mc(ag, idx), "agent_mean_calls": E19.mc(ac, idx),
             "resample": {d: E19.mc(rs[d], idx) for d in DELIV}, "resample_mean_calls": E19.mc(rc, idx),
             "agent_minus_resample": {d: E19.diff(ag, rs[d], idx) for d in DELIV},
             "calls_agent_minus_resample": E19.diff(ac, rc, idx)}
        V["ci_position"] = {d: E19.verdict(V["agent_minus_resample"][d]["ci95"]) for d in DELIV}
        return V

    def sets():
        out = [("all300", tasks, "pass"), ("S_err", sorted(G["groups"]["S_err"]), "pass"),
               ("k>=3", sorted(G["groups"]["k>=3"]), "pass")]
        out += [(p, [t for t in tasks if phen[t] == p], "pass") for p in COLS]
        out += [("mind_all240", keep, "mind")] + [(f"mind_{p}", [t for t in keep if phen[t] == p], "mind") for p in COLS[:5]]
        return out

    res = {name: block(AL, ts, j) for name, ts, j in sets()}
    # free reproduces EXP-019's own b8 cells
    e19p = json.load(open(f"{PV}/exp/results/EXP-019/per_phenomenon.json"))
    e19s = json.load(open(f"{PV}/exp/results/EXP-019/subset.json"))
    want = {"all300": e19p["m014"]["all300"]["b8"], "S_err": e19s["groups"]["S_err"]["b8"], "k>=3": e19s["groups"]["k>=3"]["b8"],
            "mind_all240": e19p["mind"]["all240"]["b8"]}
    want.update({p: e19p["m014"][p]["b8"] for p in COLS})
    rep = {}
    for name, ts, j in sets():
        if name in want:
            got = block(FREE, ts, j)
            rep[name] = all(got["agent_minus_resample"][d] == want[name]["agent_minus_resample"][d] for d in DELIV)
    checks["free_reproduces_exp019_b8"] = rep
    bad = (n_walk_mismatch or mism or checks["resample_reproduction"]["b8_pct"] != "86.2" or not checks["groups_k_md5_equals_commit"]
           or checks["clips_vs_a1_ctl_clips"]["mismatch"] or checks["alocked_phen_vs_pool"] or not all(rep.values())
           or checks["alocked_b8_pass"] != 0.86 or checks["alocked_b8_mind_240"] != 146)
    if bad:
        print(json.dumps(checks, indent=1, default=str))
        print("STOP: reproduction / consistency check failed -- report to research")
        sys.exit(3)
    os.makedirs(a.out, exist_ok=True)
    obj = {"exp": "EXP-032", "label": "规格外，看过 b8 原始数以后才加的，只描述", "requested_by": "2026-10-18T08:3xZ",
           "agent_run": a.run, "budget": B, "sign": "A-locked - resample", "delivery_headline": "best",
           "order_seed": K.DRAW_SEED, "draws": K.DRAWS, "n_boot": K.A1.NBOOT, "boot_seed": 0, "S_err_rule": G["S_err_rule"],
           "sets": res, "checks": checks}
    K.wjson(os.path.join(a.out, "posthoc_resample.json"), obj)
    f3 = lambda m: f"{m['mean']:+.3f} [{m['ci95'][0]:+.3f}, {m['ci95'][1]:+.3f}]"  # noqa: E731
    p1 = lambda m: f"{100 * m['mean']:.1f}"  # noqa: E731
    L = ["# EXP-032 事后描述：A-locked b8 − 测过就停的重采样（规格外，看过 b8 原始数以后才加的，只描述）", "",
         "- 研究 2026-10-18T08:3xZ 要求；不是事先登记的读数，不下结论，只报数和区间位置。",
         "- 重采样 = EXP-019（D-141 补记 1）同一份池和口径：D-105 build_pool + resample_stop.walk，种子 20261010，每题 200 个随机顺序取期望；"
         "b 内一直不停时交「测得最好的」（表里），另两种交付口径见 json。按题配对 bootstrap 10,000 次，种子 0。",
         f"- 自检：重采样 b8 = {checks['resample_reproduction']['b8_pct']}（逐题和 D-105 一致）；同一代码把 agent 换成 free（EXP-002 measure_seq）"
         "逐格复现 EXP-019 的 b8 数；A-locked b8 = 0.860（同 main/readout.json），m-ind 146/240（同 mind_006c）。"
         f"S_err / k≥3 取自 EXP-019 groups_k.json（规则 {G['S_err_rule']}，第 1 步 commit {E19.GROUPS_COMMIT}）。", "",
         "| 集合 | 题数 | A-locked | 重采样 | A-locked − 重采样 [95%] | 区间位置 | 调用 A-locked / 重采样 |", "|---|---|---|---|---|---|---|"]
    for name, ts, j in sets():
        V = res[name]
        nm = CN.get(name, CN.get(name[5:], name) if name.startswith("mind_") else name)
        nm = ("m-ind " + nm) if j == "mind" else nm
        L.append(f"| {nm} | {V['n_tasks']} | {p1(V['agent'])} | {p1(V['resample']['best'])} | {f3(V['agent_minus_resample']['best'])} | "
                 f"{V['ci_position']['best']} | {V['agent_mean_calls']['mean']:.2f} / {V['resample_mean_calls']['mean']:.2f} |")
    alts = [(n, v) for n, v in ((n, res[n]["ci_position"]) for n in res) if len(set(v.values())) > 1]
    L += ["", "交付口径不同时区间位置不同的格子：" + ("无" if not alts else "")]
    L += [f"- {n}：{v}" for n, v in alts]
    L += ["", "分类和子集都是子组描述，未做多重比较校正。"]
    open(os.path.join(a.out, "readout.md.tmp"), "w").write("\n".join(L) + "\n")
    os.replace(os.path.join(a.out, "readout.md.tmp"), os.path.join(a.out, "readout.md"))
    print(json.dumps(checks, default=str))
    print("\n".join(L))


if __name__ == "__main__":
    main()
