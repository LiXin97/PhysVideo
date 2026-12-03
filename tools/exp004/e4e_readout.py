#!/usr/bin/env python3
"""EXP-004e readout (runner, 10-15): the GRPO pilot v2 gate on all 180 selection tasks (exp/queue/EXP-004e.md; D-084 item 6,
D-076 add. 2, D-085, D-095 + addendum). Rules are the spec's, written before the run; this script only applies them.

Inputs: run dirs written by tools/exp004/pilot_debug/c_node.sh (run_qwen --arm restricted --budget 8 --steps 20
--max_tokens 1536 --length_invalid on, then srm.scorer): <run>/scores.jsonl, <run>/episodes/*/{bill,agent_meta}.json
(+ abandoned.json after a resume), <run>/traj/*.jsonl.

  pass         scores.jsonl "pass" (srm.scorer: every primary quantity within tolerance AND gate pass AND measurement
               status ok; not delivered / unmeasurable = fail). Same field as the C_SCORED line of c_node.sh.
  episode      per task the score row of the newest non-abandoned episode dir (the rule of run_qwen.find_episode);
               more than one score row per task is reported as a structural problem.
  gate         180 tasks, paired difference v2 step 40 - SFT v0 of the per-task pass indicator. Point estimate = net
               passes / n, compared exactly (Fraction): >= 1/20 AND the stop rule not triggered in 40 steps (--stop_rule,
               D-095 item 1) -> PASS; otherwise FAIL (spec rule 4 / D-084 item 3: no more GRPO knobs, A3 uses EXP-008).
               Only the step-40 arm (--v2) is gated; --ref arms (step 35, D-095 item 3; steps 20/30, D-076 add. 2) are
               curve references only.
  bootstrap    task-paired: idx = numpy default_rng(0).integers(0, n, size=(2000, n)), 95 % CI = 2.5 / 97.5 percentiles of
               the resampled mean differences (same idiom as tools/exp002/sel/a1_pool_readout.boot_idx/ci and
               tools/exp004/steps_check.py, but 2,000 resamples as EXP-004e / EXP-004d fix). A fresh default_rng(0) of the
               subset's own size for every subset.
  report-only  original 100-task subset (EXP-002/sel/tasks_all.txt; spec rule 2), the 180 without the 29 P4 tasks and the
               P4 subset (D-085), and per phenomenon (task-id prefix P1-P5, C2).
  per turn     agent turns = distinct (episode, turn) of traj agent_turn rows (harness-stepped turns);
               truncated = those whose result_summary carries overlong_tokens (run_qwen --length_invalid: finish_reason
               "length" at the 1,536 cap -> invalid turn). Cross-check: agent_meta usage length_capped / calls (calls also
               count the final reply of a context_limit episode, which the harness never steps). Rejected = distinct
               (episode, turn) of traj turn_rejected rows (D-095 item 2 definition: any harness-rejected action incl.
               truncation and broken JSON). Response length = usage completion_tokens / calls, in TOKENS (vLLM usage).
  structural   per arm: 180 tasks, no duplicate score rows, no task missing or extra, no unscored bill, no unfinished
               episode, no episode error (agent_meta status != ok or driver_error), and one value of the shell settings
               (max_tokens 1536 = turn_cap, budget 8, steps 20, prompts_tag, arm, code commit, measure / gate version;
               None versions of never-rendered episodes ignored) shared by both gate arms (EXP-004e: same shell). Any failure -> no gate verdict (numbers still written).

usage: python3 tools/exp004/e4e_readout.py --sft RUN_DIR --v2 ARM --stop_rule not_triggered|triggered --out DIR
           [--ref ARM ...] [--tasks sel180_tasks.txt] [--orig100 EXP-002/sel/tasks_all.txt]
ARM = RUN_DIR, or (10-14 inode outage, D-095 add. 2) R2_DIR@LISTS.json+R3_DIR: the clean_episodes of
exp/results/EXP-004/e4e_outage/lists_<arm>.json (frozen, before any r3 result) from R2_DIR, plus the rerun R3_DIR;
all checks then run on the merged arm (a task scored in both parts = duplicate; a kept episode without a score = problem).
writes DIR/e4e_readout.json and DIR/e4e_readout.md (atomic), prints a one-line JSON summary.
The voided run e4e-sel180-v2_s40 (D-095 addendum: 22 tasks on PVE6C, not read, not reported) is refused.
"""
import argparse
import collections
import glob
import json
import os
import subprocess
import sys
import time
from fractions import Fraction

import numpy as np

CK = os.environ.get("SRM_RUNS_ROOT", "<RUNS_ROOT>")
REPO = os.environ.get("SRM_REPO_ROOT", "<REPO_ROOT>")
N_BOOT, SEED = 2000, 0
GATE_MIN = Fraction(1, 20)
VOIDED = {"e4e-sel180-v2_s40"}
EXPECT = {"max_tokens": {1536}, "turn_cap": {1536}, "budget": {8}, "steps": {20}, "arm": {"restricted"}}
NULL_OK = {"measure_version", "gate_version"}   # None on episodes that never rendered (calls_used 0)
SHELL_KEYS = ("max_tokens", "turn_cap", "budget", "steps", "arm", "prompts_tag", "code_commit", "measure_version",
              "gate_version")


def task_list(path):
    ids = [os.path.basename(l.strip())[:-5] if l.strip().endswith(".json") else os.path.basename(l.strip())
           for l in open(path) if l.strip()]
    if len(set(ids)) != len(ids):
        sys.exit(f"duplicate task ids in {path}")
    return ids


def jload(p):
    try:
        return json.load(open(p))
    except (OSError, ValueError):
        return None


def parse_arm(spec):
    """'DIR' -> one part; 'R2DIR@LISTS.json+R3DIR' -> outage merge (10-14 18:01-18:26Z inode outage, D-095 add. 2):
    only the clean_episodes of LISTS.json from R2DIR, plus every episode of R3DIR (the rerun of LISTS rerun_tasks)."""
    if "+" not in spec:
        return [(spec, None)]
    base, add = spec.split("+", 1)
    r2, lists = base.split("@", 1)
    L = json.load(open(lists))
    return [(r2, set(L["clean_episodes"])), (add, None)]


def load_arm(parts, tasks):
    """per-task pass / calls of the chosen episode + per-turn counts + structural checks of one arm: a run dir, or
    (outage merge) the kept episodes of one run dir plus a rerun dir. Episodes / score rows outside a part's keep set
    are dropped before any check; a task scored in two parts is a duplicate (structural problem)."""
    ep, rows, kept_missing, dropped = {}, [], [], 0
    for run_dir, keep in parts:
        for e in glob.glob(os.path.join(run_dir, "episodes", "*")):
            if keep is not None and os.path.basename(e) not in keep:
                dropped += 1
                continue
            ep[os.path.basename(e)] = {"dir": e, "abandoned": os.path.exists(os.path.join(e, "abandoned.json")),
                                       "mtime": os.path.getmtime(e), "meta": jload(os.path.join(e, "agent_meta.json")),
                                       "bill": jload(os.path.join(e, "bill.json"))}
        sp = os.path.join(run_dir, "scores.jsonl")
        prow = [json.loads(l) for l in open(sp) if l.strip()] if os.path.exists(sp) else []
        if not prow:
            sys.exit(f"{run_dir}: scores.jsonl missing or empty; run srm.scorer first (c_node.sh does it after the driver)")
        if keep is not None:
            prow = [r for r in prow if r["episode_id"] in keep]
            kept_missing += sorted(keep - {r["episode_id"] for r in prow})
        rows += prow
    run_dir = " + ".join(d + ("" if k is None else f" [{len(k)} kept episodes]") for d, k in parts)
    by_task = collections.defaultdict(list)
    for r in rows:
        by_task[r["task_id"]].append(r)
    tset = set(tasks)
    chosen, only_abandoned = {}, []
    for t, rs in by_task.items():
        ok = [r for r in rs if r["episode_id"] in ep and not ep[r["episode_id"]]["abandoned"]]
        if ok:
            chosen[t] = max(ok, key=lambda r: ep[r["episode_id"]]["mtime"])
        else:
            only_abandoned.append(t)
    scored = {r["episode_id"] for r in rows}
    live = {k: v for k, v in ep.items() if not v["abandoned"]}
    unscored = sorted(k for k, v in live.items() if v["bill"] is not None and k not in scored)
    unfinished = sorted(k for k, v in live.items() if v["bill"] is None)
    errors, shell = [], collections.defaultdict(collections.Counter)
    for t, r in chosen.items():
        e = ep[r["episode_id"]]
        m, b = e["meta"] or {}, e["bill"] or {}
        if not e["meta"] or m.get("status") != "ok" or b.get("finished_by") == "harness:driver_error":
            errors.append({"episode_id": r["episode_id"], "status": (m.get("status") or "no agent_meta")[:200],
                           "finished_by": b.get("finished_by")})
        for k in ("max_tokens", "turn_cap", "steps", "arm", "prompts_tag"):
            shell[k][json.dumps(m.get(k))] += 1
        for k in ("budget", "code_commit", "measure_version", "gate_version"):
            shell[k][json.dumps(b.get(k))] += 1
    # traj: harness-stepped turns, truncated turns, rejected turns (deduped by (episode, turn) against resume replays)
    eids = {r["episode_id"] for r in chosen.values()}
    turns, over, rej, bad_lines, no_turn = set(), set(), set(), 0, 0
    per_ep_turns = collections.defaultdict(set)
    for f in [f for d, _ in parts for f in glob.glob(os.path.join(d, "traj", "*.jsonl"))]:
        for l in open(f, errors="replace"):
            try:
                x = json.loads(l)
            except ValueError:
                bad_lines += bool(l.strip())
                continue
            if x.get("episode_id") not in eids or x.get("tool") not in ("agent_turn", "turn_rejected"):
                continue
            rs = x.get("result_summary") or {}
            if rs.get("turn") is None:
                no_turn += 1
                continue
            key = (x["episode_id"], rs["turn"])
            if x["tool"] == "agent_turn":
                turns.add(key)
                per_ep_turns[x["episode_id"]].add(rs["turn"])
                if rs.get("overlong_tokens"):
                    over.add(key)
            else:
                rej.add(key)
    us = collections.Counter()
    ends = collections.Counter()
    turn_check = []   # report only: traj agent_turn rows per episode vs usage calls (silent append loss, 10-14 outage)
    for r in chosen.values():
        e = ep[r["episode_id"]]
        u = (e["meta"] or {}).get("usage") or {}
        for k in ("calls", "completion_tokens", "length_capped"):
            us[k] += int(u.get(k) or 0)
        fb = (e["bill"] or {}).get("finished_by") or "none"
        ends[fb] += 1
        tn = per_ep_turns.get(r["episode_id"], set())
        want = int(u.get("calls") or 0) - (fb == "harness:context_limit")
        if len(tn) != want or (tn and tn != set(range(1, max(tn) + 1))):
            turn_check.append({"episode_id": r["episode_id"], "traj_turns": len(tn), "max_turn": max(tn, default=0),
                               "usage_calls": int(u.get("calls") or 0), "finished_by": fb})
    in_list = {t: r for t, r in chosen.items() if t in tset}
    n_dup = sum(len(v) - 1 for v in by_task.values() if len(v) > 1)
    struct = {"n_tasks_scored": len(in_list), "expected": len(tasks),
              "duplicate_score_rows": n_dup, "duplicate_tasks": sorted(t for t, v in by_task.items() if len(v) > 1),
              "missing_tasks": sorted(tset - set(in_list)), "extra_tasks": sorted(set(chosen) - tset),
              "only_abandoned_score": sorted(only_abandoned), "unscored_bills": unscored,
              "unfinished_episodes": unfinished, "abandoned_episodes": sum(v["abandoned"] for v in ep.values()),
              "episode_errors": len(errors), "episode_error_list": errors[:20],
              "traj_bad_lines": bad_lines, "traj_turn_rows_without_turn": no_turn,
              "merge_dropped_episode_dirs": dropped, "merge_kept_not_scored": kept_missing,
              "traj_turn_check": {"episodes": len(chosen), "mismatched": len(turn_check), "list": turn_check[:30],
                                  "rule": "distinct traj agent_turn turns == usage calls (- 1 for context_limit) and "
                                          "contiguous 1..n; report only, not a gate condition"},
              "shell": {k: {json.loads(v): c for v, c in shell[k].items()} for k in SHELL_KEYS}}
    probs = []
    if struct["n_tasks_scored"] != len(tasks):
        probs.append(f"{struct['n_tasks_scored']}/{len(tasks)} tasks scored")
    for k in ("duplicate_tasks", "missing_tasks", "extra_tasks", "only_abandoned_score", "unscored_bills",
              "unfinished_episodes"):
        if struct[k]:
            probs.append(f"{k}={len(struct[k])}")
    if errors:
        probs.append(f"episode_errors={len(errors)}")
    if kept_missing:
        probs.append(f"merge_kept_not_scored={len(kept_missing)}")
    for k in SHELL_KEYS:
        vals = set(struct["shell"][k]) - ({None} if k in NULL_OK else set())
        if len(vals) != 1:
            probs.append(f"shell {k} not uniform: {sorted(map(str, vals))}")
        elif k in EXPECT and not vals <= EXPECT[k]:
            probs.append(f"shell {k}={vals.pop()} (spec {sorted(EXPECT[k])[0]})")
    struct["problems"] = probs
    n_turns = len(turns)
    calls_used = [int(in_list[t]["calls_used"]) for t in tasks if t in in_list]
    per_turn = {"agent_turns": n_turns, "truncated_turns": len(over),
                "truncation_rate": round(len(over) / n_turns, 4) if n_turns else None,
                "usage_calls": us["calls"], "usage_length_capped": us["length_capped"],
                "usage_truncation_rate": round(us["length_capped"] / us["calls"], 4) if us["calls"] else None,
                "truncation_sources_agree": len(over) == us["length_capped"],
                "rejected_turns_d095": len(rej), "rejected_rate_d095": round(len(rej) / n_turns, 4) if n_turns else None,
                "mean_completion_tokens_per_reply": round(us["completion_tokens"] / us["calls"], 1) if us["calls"] else None,
                "response_length_unit": "tokens (vLLM usage completion_tokens / LLM replies)",
                "mean_generator_calls_per_task": round(float(np.mean(calls_used)), 2) if calls_used else None,
                "delivered": sum(bool(in_list[t].get("delivered")) for t in in_list),
                "context_limit_episodes": ends.get("harness:context_limit", 0), "end_reasons": dict(ends)}
    passv = {t: float(bool(r["pass"])) for t, r in in_list.items()}
    phen = {t: r.get("phenomenon") for t, r in in_list.items()}
    return {"run_dir": run_dir, "pass": passv, "phenomenon": phen, "n_pass": int(sum(passv.values())),
            "per_turn": per_turn, "structural": struct}


def boot_ci(d):
    """task-paired bootstrap of the mean of d: default_rng(SEED), N_BOOT resamples, 2.5 / 97.5 percentiles."""
    d = np.asarray(d, float)
    if len(d) == 0:
        return None
    idx = np.random.default_rng(SEED).integers(0, len(d), size=(N_BOOT, len(d)))
    m = d[idx].mean(1)
    return [round(float(np.percentile(m, 2.5)), 4), round(float(np.percentile(m, 97.5)), 4)]


def paired(arm, base, tasks):
    T = [t for t in tasks if t in arm["pass"] and t in base["pass"]]
    a = [arm["pass"][t] for t in T]
    b = [base["pass"][t] for t in T]
    d = [x - y for x, y in zip(a, b)]
    net = int(round(sum(d)))
    return {"n": len(T), "pass_arm": int(sum(a)), "pass_sft": int(sum(b)),
            "rate_arm": round(sum(a) / len(T), 4) if T else None, "rate_sft": round(sum(b) / len(T), 4) if T else None,
            "net": net, "diff": round(net / len(T), 4) if T else None, "diff_exact": f"{net}/{len(T)}", "ci95": boot_ci(d),
            "table": {"both_pass": int(sum(x and y for x, y in zip(a, b))), "arm_only": int(sum(x and not y for x, y in zip(a, b))),
                      "sft_only": int(sum(y and not x for x, y in zip(a, b))),
                      "both_fail": int(sum(not x and not y for x, y in zip(a, b)))}}


def compare(arm, sft, tasks, orig100):
    pref = lambda t: t.split("-")[0]  # noqa: E731
    subsets = {"orig100 (spec rule 2)": [t for t in tasks if t in orig100],
               "sel180 minus P4 (D-085)": [t for t in tasks if pref(t) != "P4"],
               "P4 only (D-085)": [t for t in tasks if pref(t) == "P4"]}
    per_ph = {}
    for p in sorted({pref(t) for t in tasks}):
        T = [t for t in tasks if pref(t) == p]
        names = {sft["phenomenon"].get(t) for t in T} - {None}
        per_ph[p] = {"phenomenon": ",".join(sorted(names)), **paired(arm, sft, T)}
    return {"all180": paired(arm, sft, tasks), "subsets": {k: paired(arm, sft, v) for k, v in subsets.items()},
            "per_phenomenon": per_ph}


def fmt_ci(c):
    return "n/a" if c is None else f"[{c[0]:+.4f}, {c[1]:+.4f}]"


def markdown(res):
    L = [f"# EXP-004e readout ({res['t_utc']})", "",
         f"- script commit `{res['script_commit']}`; bootstrap {res['n_boot']} task-paired resamples, numpy default_rng({res['seed']});"
         f" tasks `{res['tasks_file']}` ({res['n_tasks']}).",
         f"- arms: SFT v0 `{res['arms']['sft']['run_dir']}`; v2 step 40 `{res['arms']['v2']['run_dir']}`"
         + "".join(f"; ref `{v['run_dir']}`" for k, v in res["arms"].items() if k not in ("sft", "v2")), ""]
    g = res["gate"]
    a = g["all180"]
    L += ["## 1. Gate (180 tasks; v2 step 40 - SFT v0)", "",
          "| arm | n | pass | rate |", "|---|---|---|---|",
          f"| SFT v0 | {a['n']} | {a['pass_sft']} | {a['rate_sft']:.4f} |",
          f"| v2 step 40 | {a['n']} | {a['pass_arm']} | {a['rate_arm']:.4f} |", "",
          "| paired diff | net | 95% CI | both / v2 only / SFT only / neither |", "|---|---|---|---|",
          f"| {a['diff']:+.4f} | {a['diff_exact']} | {fmt_ci(a['ci95'])} | {a['table']['both_pass']} / {a['table']['arm_only']} / "
          f"{a['table']['sft_only']} / {a['table']['both_fail']} |", "",
          f"- rule: point estimate >= 0.05 ({'yes' if g['point_ge_0.05'] else 'no'}) AND stop rule not triggered in 40 steps "
          f"(input: {g['stop_rule']}) -> **{g['verdict']}**", ""]
    L += ["## 2. Report-only subsets (not in the gate)", "",
          "| subset | n | pass v2 | pass SFT | diff | net | 95% CI |", "|---|---|---|---|---|---|---|"]
    for k, s in res["gate"]["subsets"].items():
        L.append(f"| {k} | {s['n']} | {s['pass_arm']} | {s['pass_sft']} | {s['diff']:+.4f} | {s['diff_exact']} | {fmt_ci(s['ci95'])} |")
    L += ["", "## 3. Per phenomenon (report only)", "",
          "| prefix | phenomenon | n | pass v2 | pass SFT | diff | 95% CI |", "|---|---|---|---|---|---|---|"]
    for p, s in res["gate"]["per_phenomenon"].items():
        L.append(f"| {p} | {s['phenomenon']} | {s['n']} | {s['pass_arm']} | {s['pass_sft']} | {s['diff']:+.4f} | {fmt_ci(s['ci95'])} |")
    if res["curve_refs"]:
        L += ["", "## Curve references (D-076 补记 2 / D-095 item 3: not the gate, not for checkpoint picking)", "",
              "| arm | n | pass | pass SFT | diff | 95% CI |", "|---|---|---|---|---|---|"]
        for k, c in res["curve_refs"].items():
            s = c["all180"]
            L.append(f"| {k} | {s['n']} | {s['pass_arm']} | {s['pass_sft']} | {s['diff']:+.4f} | {fmt_ci(s['ci95'])} |")
    L += ["", "## 4. Per arm (per turn; response length in tokens)", "",
          "| arm | agent turns | truncated at 1,536 | trunc. rate | usage capped/calls | rejected (D-095) | "
          "mean gen calls/task | mean tokens/reply | delivered | context_limit eps |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for k, v in res["arms"].items():
        p = v["per_turn"]
        L.append(f"| {k} | {p['agent_turns']} | {p['truncated_turns']} | {p['truncation_rate']} | "
                 f"{p['usage_length_capped']}/{p['usage_calls']} | {p['rejected_turns_d095']} ({p['rejected_rate_d095']}) | "
                 f"{p['mean_generator_calls_per_task']} | {p['mean_completion_tokens_per_reply']} | {p['delivered']} | "
                 f"{p['context_limit_episodes']} |")
    L += ["", "- truncated = harness-stepped turns recorded with overlong_tokens (run_qwen --length_invalid on); usage "
          "capped/calls is the cross-check (calls include the unstepped last reply of context_limit episodes).",
          "- tokens/reply = usage completion_tokens / LLM calls (vLLM token counts).", "",
          "## 5. Structural checks", "",
          "| arm | scored/expected | dup rows | missing | extra | unscored bills | unfinished | abandoned | episode errors | "
          "traj turns != calls (report only) | problems |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, v in res["arms"].items():
        s = v["structural"]
        L.append(f"| {k} | {s['n_tasks_scored']}/{s['expected']} | {s['duplicate_score_rows']} | {len(s['missing_tasks'])} | "
                 f"{len(s['extra_tasks'])} | {len(s['unscored_bills'])} | {len(s['unfinished_episodes'])} | "
                 f"{s['abandoned_episodes']} | {s['episode_errors']} | "
                 f"{s['traj_turn_check']['mismatched']}/{s['traj_turn_check']['episodes']} | {'; '.join(s['problems']) or 'none'} |")
    L += ["", "| setting | " + " | ".join(res["arms"]) + " |", "|---|" + "---|" * len(res["arms"])]
    for key in SHELL_KEYS:
        L.append(f"| {key} | " + " | ".join(", ".join(f"{x}" + (f" ({c})" if len(v['structural']['shell'][key]) > 1 else "")
                                                  for x, c in v["structural"]["shell"][key].items())
                                        for v in res["arms"].values()) + " |")
    L += ["", f"- gate arms same shell: {'yes' if not res['shell_mismatch'] else 'NO: ' + '; '.join(res['shell_mismatch'])}"]
    return "\n".join(L) + "\n"


def atomic(path, text):
    with open(path + ".tmp", "w") as f:
        f.write(text)
    os.replace(path + ".tmp", path)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sft", required=True, help="SFT v0 run dir (e.g. EXP-004/e4e-sel180-sft_v0)")
    ap.add_argument("--v2", required=True, help="v2 step-40 run dir (e.g. EXP-004/e4e-sel180r2-v2_s40)")
    ap.add_argument("--ref", action="append", default=[], help="curve-reference run dir(s), e.g. e4e-sel180r2-v2_s35")
    ap.add_argument("--stop_rule", required=True, choices=["not_triggered", "triggered"],
                    help="v2 stop rule status over 40 steps (D-095 item 1: not triggered)")
    ap.add_argument("--tasks", default=f"{CK}/EXP-004/sel180_tasks.txt")
    ap.add_argument("--orig100", default=f"{CK}/EXP-002/sel/tasks_all.txt")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    specs = {"sft": parse_arm(a.sft), "v2": parse_arm(a.v2)}
    for d in [d for sp in [a.sft, a.v2] + a.ref for d, _ in parse_arm(sp)]:
        if os.path.basename(os.path.normpath(d)) in VOIDED:
            sys.exit(f"refused: {d} is the voided partial v2 arm (D-095 补记)")
    tasks = task_list(a.tasks)
    orig100 = set(task_list(a.orig100))
    if not orig100 <= set(tasks):
        sys.exit("orig100 tasks not all in the task list")
    for d in a.ref:
        parts = parse_arm(d)
        lab = os.path.basename(os.path.normpath(parts[0][0])) + ("+r3" if len(parts) > 1 else "")
        specs[lab if lab not in specs else lab + f"_{len(specs)}"] = parts
    arms = {k: load_arm(p, tasks) for k, p in specs.items()}
    sft, v2 = arms["sft"], arms["v2"]
    gate = compare(v2, sft, tasks, orig100)
    a180 = gate["all180"]
    point_ok = a180["n"] > 0 and Fraction(a180["net"], a180["n"]) >= GATE_MIN
    sv = lambda arm, k: set(arm["structural"]["shell"][k]) - ({None} if k in NULL_OK else set())  # noqa: E731
    mismatch = [f"{k}: sft {sorted(map(str, sv(sft, k)))} vs v2 {sorted(map(str, sv(v2, k)))}"
                for k in SHELL_KEYS if sv(sft, k) != sv(v2, k)]
    probs = [f"sft: {p}" for p in sft["structural"]["problems"]] + [f"v2: {p}" for p in v2["structural"]["problems"]] \
        + [f"shell mismatch {m}" for m in mismatch]
    if probs:
        verdict = "NO VERDICT (structural: " + "; ".join(probs) + ")"
    elif point_ok and a.stop_rule == "not_triggered":
        verdict = "PASS (open formal GRPO)"
    else:
        verdict = ("FAIL (" + ", ".join(x for x, c in (("point estimate < 0.05", not point_ok),
                                                     ("stop rule triggered", a.stop_rule == "triggered")) if c)
                   + "; EXP-004e rule 4 / D-084 item 3: no more GRPO knobs, A3 uses EXP-008)")
    gate.update({"point_ge_0.05": bool(point_ok), "stop_rule": a.stop_rule, "verdict": verdict})
    try:
        commit = subprocess.run(["git", "-C", REPO, "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                                timeout=30).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        commit = None
    res = {"t_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "script_commit": commit, "n_boot": N_BOOT,
           "seed": SEED, "tasks_file": a.tasks, "n_tasks": len(tasks), "orig100_file": a.orig100,
           "gate": gate, "shell_mismatch": mismatch, "structural_problems": probs,
           "curve_refs": {k: compare(arms[k], sft, tasks, orig100) for k in arms if k not in ("sft", "v2")},
           "arms": {k: {"run_dir": v["run_dir"], "n_pass": v["n_pass"], "per_turn": v["per_turn"],
                        "structural": v["structural"]} for k, v in arms.items()}}
    os.makedirs(a.out, exist_ok=True)
    atomic(os.path.join(a.out, "e4e_readout.json"), json.dumps(res, indent=1) + "\n")
    atomic(os.path.join(a.out, "e4e_readout.md"), markdown(res))
    print(json.dumps({"verdict": verdict, "n": a180["n"], "pass_sft": a180["pass_sft"], "pass_v2": a180["pass_arm"],
                      "diff": a180["diff"], "ci95": a180["ci95"], "out": a.out}))
    return res


if __name__ == "__main__":
    main()
