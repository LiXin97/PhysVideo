#!/usr/bin/env python3
"""EXP-008 round-1 readout (runner, 10-16; exp/queue/EXP-008.md "readout rules" 1-4, D-117, D-105 item 4). Rules are the
spec's, written before any rollout; this script only applies them. Control machine, CPU only, read-only on the runs.

Arms (selection set, 180 tasks, budget 8, 20-step renders, 1,536 cap, shell):
  sft_v0    CK/EXP-004/e4e-sel180-sft_v0 (reused from EXP-004e: same shell commit, spec "evaluation")
  rft_meas / rft_sim / rft_vlm   CK/EXP-004/e8r1-sel180-rft_{meas,sim,vlm}
Per arm the loader of tools/exp004/e4e_readout.py (load_arm: newest non-abandoned scored episode per task, structural
checks, shell uniformity, per-turn counts) is imported by path, so pass / episode choice / shell checks are the same code
as the EXP-004e readout; this script re-derives the chosen episode ids with the same rule and asserts the same pass set.

  rule 1   RFT-meas - SFT v0, task-paired difference of the pass indicator over 180 tasks; bootstrap 10,000 task-paired
           resamples, numpy default_rng(0) fresh for every comparison, 95 % CI = 2.5 / 97.5 percentiles (e4e boot_ci
           with N_BOOT = 10,000). Sign of the interval only (>0 / spans 0 / <0); no interpretation here.
  rule 2   RFT-meas - RFT-sim, RFT-meas - RFT-vlm, same bootstrap. Write-up per D-117 item 2 (round 1): meas - sim is
           the noise floor of "nearly the same data trained twice"; meas - vlm is "measurement filter vs. almost no
           filter" (VLM score at tau = 1 barely filters). Rule 6's write-ups do not apply in round 1.
  rule 3   per arm: mean generator calls / task; illegal actions per agent turn with the label.py definitions
           (traj_flags: A = agent_turn rows with error; B = A or a turn_rejected other than the simulate-limit refusal;
           S = A or any turn_rejected; the same per-turn rates as rollouts.jsonl / label_summary and the spec's 30 % stop
           line), episodes with any S; truncation at 1,536 (e4e per_turn, cross-check); measurable = delivered AND every
           primary quantity's m0.1.4 status ok in scores.jsonl per_quantity, reported over all 180 and over delivered;
           pass rate per phenomenon (task prefix P1-P5, C2). Filters: keep rates and pairwise / triple overlaps before
           equalising (filters.json; denominators 4,800 rollouts and 3,992 common_ok), and overlaps of the equalised
           training sets (kept_f_*.jsonl, key run__episode_id).
  rule 4   P5 (collision) kept episodes of each filter: ratio = delivered program's simulated approach_speed_mps (the
           bill `sim` value, 4 significant figures, label.py source) / target. Target = the VISIBLE target (what the
           agent was asked for; data/physspec/v1/visible/train/<task>.json); the ratio to the hidden reference is
           reported next to it. Sets: before equalising (F-meas / F-sim flags of rollouts.jsonl; F-vlm = common_ok AND
           397B score >= tau from CK/EXP-008/r1_fvlm/vlm_scores.jsonl, filters.py rule) and the equalised training sets;
           all common_ok P5 episodes as the reference row. n, median, quartiles, mean, share within tolerance.
           struck_speed_ratio sim / target is reported the same way.
  D-117 4  the 16 rollout episodes that saw an infrastructure error (infra_visible_episodes.json) listed separately with
           the nan_source.json classification (program-caused / infrastructure / code defect); checked to be in no
           training set.
  D-105 4  (report only, tab:policy column) single-phenomenon tasks (P1-P5, 144 of 180):
           Program ok = delivered AND every primary quantity's bill `sim` value (4 significant figures, as label.py
           f_sim_raw) within tolerance.within of the VISIBLE target. Runner's choice, to be confirmed by research: bill
           value (not the full-precision state sim), visible target (D-105 wording "the simulation matches the visible target within tolerance"); the
           same against the hidden reference is kept in the json as program_ok_hidden.
 m-ind re-judge: delivered clip's m-ind-v1.1 readings, pass = gate pass AND every primary status ok
           AND within tolerance of the hidden reference (EXP-006c ind_ok). Read from --mind jsonl rows
           {arm, episode_id, mind_pass}; without them the column is "pending" with its coverage.

usage: python3 tools/exp008/e8_readout.py [--out exp/results/EXP-008/r1] [--mind M.jsonl ...]
writes OUT/eval_{sft_v0,rft_meas,rft_sim,rft_vlm}.jsonl (one row per task), OUT/e8_readout.json, OUT/e8_readout.md
(all atomic); prints a one-line JSON summary.
"""
import argparse
import collections
import glob
import importlib.util
import json
import os
import subprocess
import sys
import time

import numpy as np

REPO = os.environ.get("SRM_REPO_ROOT", "<REPO_ROOT>")
CK = os.environ.get("SRM_RUNS_ROOT", "<RUNS_ROOT>")
DATA = f"{REPO}/data/physspec/v1"
R1 = f"{REPO}/exp/results/EXP-008/r1"
ARMS = {"sft_v0": f"{CK}/EXP-004/e4e-sel180-sft_v0", "rft_meas": f"{CK}/EXP-004/e8r1-sel180-rft_meas",
        "rft_sim": f"{CK}/EXP-004/e8r1-sel180-rft_sim", "rft_vlm": f"{CK}/EXP-004/e8r1-sel180-rft_vlm"}
COMPARE = [("rule 1", "rft_meas", "sft_v0"), ("rule 2", "rft_meas", "rft_sim"), ("rule 2", "rft_meas", "rft_vlm")]
N_BOOT, SEED = 10000, 0
ROUND2_MIN = 0.03          # spec "conditionally pre-approved follow-up": point estimate RFT-meas - SFT v0 >= 0.03 -> round 2
SINGLE = ("P1", "P2", "P3", "P4", "P5")


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


E4E = load("e4e_readout", f"{REPO}/tools/exp004/e4e_readout.py")
E4E.N_BOOT = N_BOOT        # boot_ci reads the module global at call time; default_rng(SEED) stays fresh per call
LAB = load("e8_label", f"{REPO}/tools/exp008/label.py")       # puts REPO on sys.path
from srm.consts import PRIMARY  # noqa: E402
from srm.tolerance import within  # noqa: E402


def jl(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def atomic(path, text):
    with open(path + ".tmp", "w") as f:
        f.write(text)
    os.replace(path + ".tmp", path)


def visible(split, t):
    v = json.load(open(os.path.join(DATA, "visible", split, t + ".json")))
    return {x["name"]: x["value"] for x in v["targets"]}


def hidden(split, t):
    return json.load(open(os.path.join(DATA, "hidden", split, t + ".json")))["key_quantities"]


def episodes_of(run_dir, tasks, pass_e4e, mind):
    """per-task row of the chosen episode (e4e rule: newest non-abandoned scored episode dir)."""
    ep = {}
    for d in glob.glob(os.path.join(run_dir, "episodes", "*")):
        ep[os.path.basename(d)] = {"dir": d, "abandoned": os.path.exists(os.path.join(d, "abandoned.json")),
                                   "mtime": os.path.getmtime(d)}
    by = collections.defaultdict(list)
    for r in jl(os.path.join(run_dir, "scores.jsonl")):
        if r["episode_id"] in ep and not ep[r["episode_id"]]["abandoned"]:
            by[r["task_id"]].append(r)
    fl = LAB.traj_flags(run_dir)
    rows = []
    for t in tasks:
        if t not in by:
            continue
        r = max(by[t], key=lambda x: ep[x["episode_id"]]["mtime"])
        e = r["episode_id"]
        bill = json.load(open(os.path.join(ep[e]["dir"], "bill.json")))
        st = json.load(open(os.path.join(ep[e]["dir"], "state.json")))
        phen = r["phenomenon"]
        prim = PRIMARY[phen]
        pq = r.get("per_quantity") or {}
        sims = {q["name"]: q.get("sim") for q in bill.get("quantities", [])}
        f = fl.get(e) or {"turns": set(), "A": set(), "rej_sim": set(), "rej_oth": set()}
        fv = st.get("final_video_id")
        v = (st.get("videos") or {}).get(fv) or {} if fv else {}
        single = t.split("-")[0] in SINGLE
        vis, hid = visible("sel", t), hidden("sel", t)
        dl = bool(r.get("delivered"))
        m = mind.get(e)
        rows.append({
            "task_id": t, "episode_id": e, "prefix": t.split("-")[0], "phenomenon": phen, "pass": bool(r["pass"]),
            "delivered": dl, "gate_pass": r.get("gate_pass"), "calls_used": r.get("calls_used"),
            "measurable": dl and all((pq.get(q) or {}).get("status") == "ok" for q in prim),
            "turns": len(f["turns"]), "illegal_A": len(f["A"]), "illegal_B": len(f["A"] | f["rej_oth"]),
            "illegal_S": len(f["A"] | f["rej_oth"] | f["rej_sim"]), "sim_limit_refusals": len(f["rej_sim"]),
            "sim": {q: sims.get(q) for q in prim}, "visible_target": {q: vis.get(q) for q in prim},
            "program_ok_visible": (dl and all(sims.get(q) is not None and vis.get(q) is not None and within(q, sims[q], vis[q])
                                              for q in prim)) if single else None,
            "program_ok_hidden": (dl and all(sims.get(q) is not None and within(q, sims[q], hid[q]["value"] if isinstance(hid[q], dict) else hid[q])
                                             for q in prim)) if single else None,
            "video_id": fv if dl else None, "node": v.get("node") if dl else None,
            "video_sha256": ((v.get("measure") or {}).get("video_sha256")) if dl else None,
            "mind_pass": (m or {}).get("mind_pass") if single and dl else None,
            "mind_status": ("n/a" if not single else "not delivered" if not dl else "ok" if m else "pending")})
    got = {x["task_id"]: float(x["pass"]) for x in rows}
    if got != pass_e4e:
        sys.exit(f"{run_dir}: chosen-episode pass set differs from e4e load_arm")
    return rows


def rate(n, d):
    return round(n / d, 4) if d else None


def arm_summary(rows, A):
    turns = sum(r["turns"] for r in rows)
    dl = [r for r in rows if r["delivered"]]
    pref = collections.OrderedDict()
    for p in sorted({r["prefix"] for r in rows}):
        R = [r for r in rows if r["prefix"] == p]
        pref[p] = {"phenomenon": R[0]["phenomenon"], "n": len(R), "pass": sum(r["pass"] for r in R),
                   "rate": rate(sum(r["pass"] for r in R), len(R))}
    sg = [r for r in rows if r["prefix"] in SINGLE]
    sgd = [r for r in sg if r["delivered"]]
    mi = [r for r in sgd if r["mind_status"] == "ok"]
    return {"n": len(rows), "pass": sum(r["pass"] for r in rows), "rate": rate(sum(r["pass"] for r in rows), len(rows)),
            "mean_calls": round(float(np.mean([r["calls_used"] for r in rows])), 2),
            "delivered": len(dl), "measurable": sum(r["measurable"] for r in rows),
            "measurable_rate_all": rate(sum(r["measurable"] for r in rows), len(rows)),
            "measurable_rate_delivered": rate(sum(r["measurable"] for r in dl), len(dl)),
            "turns": turns, "illegal_A": sum(r["illegal_A"] for r in rows), "illegal_B": sum(r["illegal_B"] for r in rows),
            "illegal_S": sum(r["illegal_S"] for r in rows),
            "rate_A": rate(sum(r["illegal_A"] for r in rows), turns), "rate_B": rate(sum(r["illegal_B"] for r in rows), turns),
            "rate_S": rate(sum(r["illegal_S"] for r in rows), turns),
            "episodes_any_S": sum(r["illegal_S"] > 0 for r in rows),
            "sim_limit_refusals": sum(r["sim_limit_refusals"] for r in rows),
            "rate_sim_limit": rate(sum(r["sim_limit_refusals"] for r in rows), turns),
            "truncation": {k: A["per_turn"][k] for k in ("agent_turns", "truncated_turns", "truncation_rate",
                                                         "rejected_turns_d095", "rejected_rate_d095")},
            "per_prefix": pref,
            "single": {"n": len(sg), "pass": sum(r["pass"] for r in sg), "delivered": len(sgd),
                       "program_ok_visible": sum(bool(r["program_ok_visible"]) for r in sg),
                       "program_ok_hidden": sum(bool(r["program_ok_hidden"]) for r in sg),
                       "mind_measured": len(mi), "mind_pending": len(sgd) - len(mi),
                       "mind_pass": sum(bool(r["mind_pass"]) for r in mi) if mi else None},
            "structural_problems": A["structural"]["problems"], "shell": A["structural"]["shell"]}


def stats(x):
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], float)
    if not len(x):
        return {"n": 0}
    q = np.percentile(x, [25, 50, 75])
    return {"n": int(len(x)), "median": round(float(q[1]), 4), "q25": round(float(q[0]), 4), "q75": round(float(q[2]), 4),
            "mean": round(float(x.mean()), 4)}


def p5_rule4(rolls, kept_eq, tau):
    vlm = {r["video_id"]: r for r in jl(f"{CK}/EXP-008/r1_fvlm/vlm_scores.jsonl")}
    key = lambda r: f"{r['run']}__{r['episode_id']}"  # noqa: E731
    p5 = [r for r in rolls if r["prefix"] == "P5"]
    sets = {"common_ok (reference)": [r for r in p5 if r["common_ok"]],
            "F-meas before equalising": [r for r in p5 if r["F_meas"]],
            "F-sim before equalising": [r for r in p5 if r["F_sim"]],
            "F-vlm before equalising": [r for r in p5 if r["common_ok"] and ((vlm.get(key(r)) or {}).get("vlm_score") or 0) >= tau]}
    byk = {key(r): r for r in p5}
    for f, ks in kept_eq.items():
        sets[f"{f} equalised (training set)"] = [byk[k] for k in ks if k in byk]
    out, vis_cache = {}, {}
    for name, L in sets.items():
        res = {}
        for q in PRIMARY["collision"]:
            rv, rh, inv = [], [], []
            for r in L:
                t = r["task_id"]
                if t not in vis_cache:
                    vis_cache[t] = (visible("train", t), hidden("train", t))
                vis, hid = vis_cache[t]
                s = (r.get("sim") or {}).get(q)
                hv = hid[q]["value"] if isinstance(hid[q], dict) else hid[q]
                if s is None:
                    continue
                rv.append(s / vis[q])
                rh.append(s / hv)
                inv.append(within(q, s, vis[q]))
            res[q] = {"sim_over_visible_target": stats(rv), "sim_over_hidden_ref": stats(rh),
                      "within_tol_of_visible": rate(sum(inv), len(inv)), "n_episodes": len(L), "n_with_sim": len(rv)}
        out[name] = res
    return out


def ci_sign(c):
    return "n/a" if c is None else ">0" if c[0] > 0 else "<0" if c[1] < 0 else "spans 0"


def fci(c):
    return "n/a" if c is None else f"[{c[0]:+.4f}, {c[1]:+.4f}]"


def markdown(res):
    L = [f"# EXP-008 round 1 readout ({res['t_utc']})", "",
         f"- script `tools/exp008/e8_readout.py` @ `{res['script_commit']}`; bootstrap {N_BOOT:,} task-paired resamples, "
         f"numpy default_rng({SEED}) fresh per comparison; tasks `{res['tasks_file']}` ({res['n_tasks']}).",
         "- arms: " + "; ".join(f"{k} `{v}`" for k, v in ARMS.items()),
         f"- shell (all four arms): {res['shell_note']}", ""]
    L += ["## Rules 1-2 (180 tasks, paired)", "",
          "| rule | comparison | pass A | pass B | diff | net | 95% CI | CI sign | both / A only / B only / neither |",
          "|---|---|---|---|---|---|---|---|---|"]
    for c in res["comparisons"]:
        a = c["all180"]
        L.append(f"| {c['rule']} | {c['a']} - {c['b']} | {a['pass_arm']} | {a['pass_sft']} | {a['diff']:+.4f} | {a['diff_exact']} | "
                 f"{fci(a['ci95'])} | {ci_sign(a['ci95'])} | {a['table']['both_pass']} / {a['table']['arm_only']} / "
                 f"{a['table']['sft_only']} / {a['table']['both_fail']} |")
    m = res["comparisons"][0]["all180"]
    L += ["", f"- rule 1 (main): RFT-meas - SFT v0 = {m['diff']:+.4f}, 95% CI {fci(m['ci95'])} ({ci_sign(m['ci95'])}).",
          "- rule 2 write-up (D-117 item 2, round 1): RFT-meas - RFT-sim is reported as the noise floor of nearly the same "
          "data trained twice (training sets differ by 157 / 3,351 episodes); RFT-meas - RFT-vlm as measurement filter vs. "
          "almost no filter (397B at tau = 1 barely filters). Neither write-up of rule 6 applies in round 1.",
          f"- round 2 (spec 「条件预批准的后续」, point estimate >= {ROUND2_MIN}): **{'met' if res['round2_condition'] else 'not met'}** "
          f"({m['diff']:+.4f}).", "",
          "## Per phenomenon (report only)", "",
          "| prefix | phenomenon | n | " + " | ".join(ARMS) + " | " + " | ".join(f"{c['a']}-{c['b']} (CI)" for c in res["comparisons"]) + " |",
          "|---|---|---|" + "---|" * (len(ARMS) + len(res["comparisons"]))]
    a0 = res["arms"]["sft_v0"]["per_prefix"]
    for p in a0:
        L.append(f"| {p} | {a0[p]['phenomenon']} | {a0[p]['n']} | "
                 + " | ".join(f"{res['arms'][k]['per_prefix'][p]['pass']} ({res['arms'][k]['per_prefix'][p]['rate']:.3f})" for k in ARMS)
                 + " | " + " | ".join(f"{c['per_prefix'][p]['diff']:+.3f} {fci(c['per_prefix'][p]['ci95'])}" for c in res["comparisons"]) + " |")
    L += ["", "## Rule 3: per model", "",
          "| arm | pass | mean calls | delivered | measurable /180 | measurable /delivered | turns | illegal A / B / S per turn | "
          "sim-limit refusals / turn | eps any S | truncated at 1,536 | rejected (D-095) |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, a in res["arms"].items():
        tr = a["truncation"]
        L.append(f"| {k} | {a['pass']}/{a['n']} ({a['rate']:.3f}) | {a['mean_calls']} | {a['delivered']} | {a['measurable']} "
                 f"({a['measurable_rate_all']}) | {a['measurable_rate_delivered']} | {a['turns']} | {a['rate_A']} / {a['rate_B']} / "
                 f"{a['rate_S']} | {a['sim_limit_refusals']} ({a['rate_sim_limit']}) | {a['episodes_any_S']} | {tr['truncated_turns']} ({tr['truncation_rate']}) | "
                 f"{tr['rejected_turns_d095']} ({tr['rejected_rate_d095']}) |")
    f = res["filters"]
    L += ["", "- illegal A / B / S: label.py traj_flags definitions (same as rollouts.jsonl and the spec's 30 % stop line); "
          "turns = agent turns in traj; S includes the harness's simulate-limit refusals (counted separately in the next column; EXP-004e reported the same SFT v0 rate, rejected 1759 / 3072). measurable = delivered AND every primary m0.1.4 status ok.", "",
          "### Filters (round-1 rollouts)", "",
          f"- rollouts {f['n_rollouts']}, common_ok {f['n_common_ok']}, tau {f['tau']}.",
          "| filter | kept before equalising | / 4,800 | / common_ok | equalised |", "|---|---|---|---|---|"]
    for k in ("F-meas", "F-sim", "F-vlm"):
        n = f["kept_before_equalising"][k]
        L.append(f"| {k} | {n} | {rate(n, f['n_rollouts'])} | {rate(n, f['n_common_ok'])} | {f['equalised'][k]} |")
    L += ["", "| overlap | before equalising | equalised training sets |", "|---|---|---|"]
    for k in ("meas&sim", "meas&vlm", "sim&vlm", "all_three"):
        L.append(f"| {k} | {f['overlap_before'][k]} | {f['overlap_equalised'][k]} |")
    L += ["", "## Rule 4: P5 (collision) kept episodes, simulated value / target", "",
          "| set | quantity | n | sim / visible target: median [q25, q75] (mean) | sim / hidden ref: median [q25, q75] | within tol. of visible |",
          "|---|---|---|---|---|---|"]
    for name, d in res["p5_rule4"].items():
        for q, s in d.items():
            v, h = s["sim_over_visible_target"], s["sim_over_hidden_ref"]
            vs = f"{v['median']} [{v['q25']}, {v['q75']}] ({v['mean']})" if v.get("n") else "n/a"
            hs = f"{h['median']} [{h['q25']}, {h['q75']}]" if h.get("n") else "n/a"
            L.append(f"| {name} | {q} | {s['n_with_sim']}/{s['n_episodes']} | {vs} | {hs} | {s['within_tol_of_visible']} |")
    i = res["infra16"]
    L += ["", "## D-117 item 4: rollout episodes that saw an infrastructure error (not rerun, choice A)", "",
          f"- {i['n']} episodes: " + ", ".join(f"{k} {v}" for k, v in i["classes"].items())
          + f"; in a training set: {i['in_training_sets']} (all have common_ok false: {i['all_common_ok_false']}).", "",
          "## D-105 item 4 (report only; tab:policy column): single-phenomenon tasks (P1-P5)", "",
          "| arm | n | pass (m0.1.4) | delivered | Program ok (visible target) | Program ok (hidden ref, json only) | m-ind measured | m-ind pass |",
          "|---|---|---|---|---|---|---|---|"]
    for k, a in res["arms"].items():
        s = a["single"]
        mp = "pending" if s["mind_measured"] == 0 else f"{s['mind_pass']}/{s['mind_measured']}"
        L.append(f"| {k} | {s['n']} | {s['pass']} | {s['delivered']} | {s['program_ok_visible']} | {s['program_ok_hidden']} | "
                 f"{s['mind_measured']}/{s['delivered']} | {mp} |")
    L += ["", "- Program ok = delivered AND every primary bill `sim` value (4 significant figures, label.py source) within "
          "tolerance of the VISIBLE target. Runner's choice of bill value and visible target, to be confirmed by research.",
          "- m-ind: the delivered clips of PV8S3 (115) and of SFT v0 (PVE6C) were not kept; recovery renders (sha256-matched, "
          "D-117 addendum 2) then measure_ind <RUN_COMMIT> on every single-phenomenon delivered clip; this column is filled by a rerun "
          "with --mind.", ""]
    mp = res.get("mind_paired144") or {}
    if mp.get("comparisons"):
        L += ["### Paired differences on the single-phenomenon tasks, m-ind vs m0.1.4 (report only; 10-16)", "",
              f"- {mp['n_tasks']} tasks; per-task pass under m-ind = the delivered clip passes m-ind (gate pass AND m-ind "
              "readings within tolerance of the hidden reference), no delivered clip = 0; m0.1.4 column = the same tasks' "
              f"official pass. Bootstrap {res['n_boot']:,} task-paired resamples, default_rng({res['seed']}) fresh per comparison.", "",
              "| difference | m-ind: pass a / b | m-ind diff [95% CI] | m0.1.4: pass a / b | m0.1.4 diff [95% CI] |",
              "|---|---|---|---|---|"]
        for c in mp["comparisons"]:
            m, o = c["mind"], c["m014"]
            L.append(f"| {c['a']} − {c['b']} | {m['pass_arm']} / {m['pass_sft']} | {m['diff']:+.4f} {fci(m['ci95'])} | "
                     f"{o['pass_arm']} / {o['pass_sft']} | {o['diff']:+.4f} {fci(o['ci95'])} |")
        L.append("")
    elif mp:
        L += [f"- paired m-ind differences: pending (delivered single clips without an m-ind row: {mp.get('pending_clips')})", ""]
    L += ["## Structural checks", ""]
    for k, a in res["arms"].items():
        L.append(f"- {k}: {'; '.join(a['structural_problems']) or 'none'}")
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=R1)
    ap.add_argument("--tasks", default=f"{CK}/EXP-004/sel180_tasks.txt")
    ap.add_argument("--mind", action="append", default=[], help="jsonl rows {arm, episode_id, mind_pass}")
    a = ap.parse_args(argv)
    tasks = E4E.task_list(a.tasks)
    mind = collections.defaultdict(dict)
    for p in a.mind:
        for r in jl(p):
            mind[r["arm"]][r["episode_id"]] = r
    loaded, rows = {}, {}
    for k, d in ARMS.items():
        loaded[k] = E4E.load_arm([(d, None)], tasks)
        rows[k] = episodes_of(d, tasks, loaded[k]["pass"], mind.get(k, {}))
    shells = {k: {s: sorted(map(str, set(loaded[k]["structural"]["shell"][s]) - ({"None"} if s in E4E.NULL_OK else set())))
                  for s in E4E.SHELL_KEYS} for k in ARMS}
    ref = shells["sft_v0"]
    mismatch = [f"{k}.{s}: {shells[k][s]} vs sft_v0 {ref[s]}" for k in ARMS for s in E4E.SHELL_KEYS if shells[k][s] != ref[s]]
    comps = []
    for rule, x, y in COMPARE:
        c = {"rule": rule, "a": x, "b": y, "all180": E4E.paired(loaded[x], loaded[y], tasks), "per_prefix": {}}
        for p in sorted({t.split("-")[0] for t in tasks}):
            c["per_prefix"][p] = E4E.paired(loaded[x], loaded[y], [t for t in tasks if t.split("-")[0] == p])
        comps.append(c)
    # filters
    F = json.load(open(f"{R1}/filters.json"))
    key = lambda r: f"{r['run']}__{r['episode_id']}"  # noqa: E731
    kept = {f: [key(r) for r in jl(f"{R1}/kept_f_{f.split('-')[1]}.jsonl")] for f in ("F-meas", "F-sim", "F-vlm")}
    ks = {f: set(v) for f, v in kept.items()}
    filt = {"n_rollouts": F["n_rollouts"], "n_common_ok": F["n_common_ok"], "tau": F["tau"],
            "kept_before_equalising": F["kept_before_equalising"], "overlap_before": F["overlap"],
            "equalised": {f: len(v) for f, v in kept.items()},
            "overlap_equalised": {"meas&sim": len(ks["F-meas"] & ks["F-sim"]), "meas&vlm": len(ks["F-meas"] & ks["F-vlm"]),
                                  "sim&vlm": len(ks["F-sim"] & ks["F-vlm"]),
                                  "all_three": len(ks["F-meas"] & ks["F-sim"] & ks["F-vlm"])}}
    rolls = jl(f"{R1}/rollouts.jsonl")
    p5 = p5_rule4(rolls, kept, F["tau"])
    # D-117 item 4
    iv = json.load(open(f"{R1}/infra_visible_episodes.json"))
    ns = json.load(open(f"{R1}/nan_source.json"))["classification"]
    inf = [f"{run}__{e}" for run, v in iv.items() for e in v.get("episodes", {})]
    cls = collections.Counter(ns.get(k, "基础设施") for k in inf)
    cls.setdefault("代码缺陷", 0)
    rk = {key(r): r for r in rolls}
    infra = {"n": len(inf), "classes": dict(cls), "in_training_sets": sum(k in ks[f] for k in inf for f in ks),
             "all_common_ok_false": all(not (rk.get(k) or {}).get("common_ok") for k in inf), "episodes": inf}
    try:
        commit = subprocess.run(["git", "-C", REPO, "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                                timeout=30).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        commit = None
    arms = {k: arm_summary(rows[k], loaded[k]) for k in ARMS}
    # 10-16 01:4xZ (report only, CPU): the three COMPARE differences on the 144 single-phenomenon tasks with
    # per-task pass = delivered clip m-ind pass (mind_pass = episode gate pass AND m-ind ind_ok), not delivered = 0;
    # same bootstrap as the main readout (E4E.paired: N_BOOT resamples, default_rng(SEED) fresh per comparison), and the
    # m0.1.4 differences on the same 144 tasks next to them. Pending if any delivered single clip lacks an m-ind row.
    T144 = [t for t in tasks if t.split("-")[0] in SINGLE]
    mpass, mpend = {}, {}
    for k in ARMS:
        rr = {r["task_id"]: r for r in rows[k]}
        mpend[k] = sum(1 for t in T144 if t in rr and rr[t]["mind_status"] == "pending")
        mpass[k] = {"pass": {t: float(bool(rr[t]["delivered"] and rr[t]["mind_pass"])) for t in T144 if t in rr}}
    mind_paired = {"n_tasks": len(T144), "pending_clips": mpend, "comparisons": []}
    if not any(mpend.values()):
        for rule, x, y in COMPARE:
            mind_paired["comparisons"].append({"rule": rule, "a": x, "b": y, "mind": E4E.paired(mpass[x], mpass[y], T144),
                                               "m014": E4E.paired(loaded[x], loaded[y], T144)})
    main_c = comps[0]["all180"]
    res = {"t_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "script_commit": commit, "n_boot": N_BOOT,
           "seed": SEED, "tasks_file": a.tasks, "n_tasks": len(tasks), "arm_dirs": ARMS,
           "shell_note": "same commit / budget / steps / caps / measure + gate versions" if not mismatch
           else "MISMATCH: " + "; ".join(mismatch),
           "shell_mismatch": mismatch, "comparisons": comps, "round2_condition": bool(main_c["diff"] >= ROUND2_MIN),
           "arms": arms, "filters": filt, "p5_rule4": p5, "infra16": infra, "mind_files": a.mind,
           "mind_paired144": mind_paired}
    os.makedirs(a.out, exist_ok=True)
    for k in ARMS:
        atomic(os.path.join(a.out, f"eval_{k}.jsonl"), "".join(json.dumps(r) + "\n" for r in rows[k]))
    atomic(os.path.join(a.out, "e8_readout.json"), json.dumps(res, indent=1, ensure_ascii=False) + "\n")
    atomic(os.path.join(a.out, "e8_readout.md"), markdown(res))
    print(json.dumps({"main": {"diff": main_c["diff"], "ci95": main_c["ci95"]},
                      "meas_sim": comps[1]["all180"]["ci95"], "meas_vlm": comps[2]["all180"]["ci95"],
                      "pass": {k: arms[k]["pass"] for k in ARMS}, "round2": res["round2_condition"],
                      "shell_mismatch": len(mismatch), "out": a.out}, ensure_ascii=False))
    return res


if __name__ == "__main__":
    main()
