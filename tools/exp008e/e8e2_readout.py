#!/usr/bin/env python3
"""EXP-008e2 readout (exp/queue/EXP-008e2.md "readout rules", numbers only; 10-17): the four 27B models of EXP-008e
round 1 on the 200 EXP-019b tasks (t19b split, CK/EXP-019b/tasks_all.txt), b8, m0.1.4 scorer rows (scores.jsonl of each run).
Loader / pairing / bootstrap = tools/exp004/e4e_readout.py load_arm / paired (task-paired bootstrap 10,000, default_rng(0)
fresh per comparison, 95 % = 2.5 / 97.5 percentiles), per-task rows / Program ok / illegal counts = tools/exp008/e8_readout.py
episodes_of / arm_summary with the visible / hidden targets read from the t19b split (they default to sel).
  main         rft27_meas - sft27_v0, all 200
  secondary    rft27_sim - sft27_v0, rft27_vlm - sft27_v0 (all 200); the same three differences on S_err (the 92 tasks of
 EXP-019b step 1, exp/results/EXP-019b/groups_k.json, md5 checked) and per prefix (C3 / P5);
               m-ind on the 50 P5 collision tasks (--mind rows {arm, episode_id, mind_pass}; not delivered / no row = fail,
               as D-139); Program ok, calls, illegal turns.
rft27_vlm (D-162): the 88 episodes of e8e2-hard200-rft27_vlm that ended before the PVRV reclaim (08:00:10Z) + the 112 tasks
rerun from scratch in e8e2-hard200-rft27_vlm-rr (split: exp/results/EXP-008e/hard200/rft27_vlm_rr112_split.json); the old
resumed results of those 112 are reported as a record only. --no_vlm reads the other three arms only.
D-162 add. 1 (10-17): rr was reclaimed too (PVRV 11:30:43Z); its 7 finished episodes are kept and the other 105
tasks rerun from scratch in e8e2-hard200-rft27_vlm-rr2 (split exp/results/EXP-008e/hard200/rft27_vlm_rr2_split.json); when
that split exists rft27_vlm = 88 (original run) + 7 (rr) + 105 (rr2); each further reclaim adds rft27_vlm_rr<i>_split.json
(rr2 reclaimed 13:54Z: 12 kept + 93 in rr3), chained in order. E8E2_SPLITS / E8E2_LAST_DIR override the split list and the
last run dir (self-test only).
Writes OUT/hard200_readout.json, OUT/eval_<arm>.jsonl (per-task rows, input of the m-ind step).
usage: python tools/exp008e/e8e2_readout.py [--out DIR] [--mind ROWS ...] [--no_vlm]
"""
import argparse
import collections
import hashlib
import importlib.util
import json
import os
import subprocess
import sys

REPO = os.environ.get("SRM_REPO_ROOT", "<REPO_ROOT>")
CK = os.environ.get("SRM_RUNS_ROOT", "<RUNS_ROOT>")
E = f"{CK}/EXP-004"
TASKS = f"{CK}/EXP-019b/tasks_all.txt"
GROUPS, GROUPS_COMMIT = f"{REPO}/exp/results/EXP-019b/groups_k.json", "a46a394"
SPLIT = f"{REPO}/exp/results/EXP-008e/hard200/rft27_vlm_rr112_split.json"
OLD_VLM, RR_VLM = f"{E}/e8e2-hard200-rft27_vlm", f"{E}/e8e2-hard200-rft27_vlm-rr"
SPLITS2 = (os.environ.get("E8E2_SPLITS") or ",".join(f"{REPO}/exp/results/EXP-008e/hard200/rft27_vlm_rr{i}_split.json" for i in range(2, 10))).split(",")
ONE = {k: f"{E}/e8e2-hard200-{k}" for k in ("sft27_v0", "rft27_meas", "rft27_sim")}
COMPARE = [("main", "rft27_meas", "sft27_v0"), ("secondary: sim", "rft27_sim", "sft27_v0"),
           ("secondary: vlm", "rft27_vlm", "sft27_v0")]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


E4E = load("e4e_readout", f"{REPO}/tools/exp004/e4e_readout.py")
E4E.N_BOOT = 10000
E8 = load("e8_readout", f"{REPO}/tools/exp008/e8_readout.py")
_vis, _hid = E8.visible, E8.hidden
E8.visible = lambda split, t: _vis("t19b", t)
E8.hidden = lambda split, t: _hid("t19b", t)


IS = load("infra_seen", f"{REPO}/tools/exp030/infra_seen.py")


def ep_end(d):
    """end reason of one episode = bill.json finished_by without its harness: / agent: prefix (no bill: driver_error when
    agent_meta status != ok, else no_bill); agent_meta status and usage."""
    b = json.load(open(f"{d}/bill.json")) if os.path.exists(f"{d}/bill.json") else {}
    am = json.load(open(f"{d}/agent_meta.json")) if os.path.exists(f"{d}/agent_meta.json") else {}
    end = (b.get("finished_by") or "").split(":", 1)[-1] or ("driver_error" if am.get("status") != "ok" else "no_bill")
    u = am.get("usage") or {}
    return {"end": end, "status": am.get("status"), "length_capped": u.get("length_capped") or 0,
            "max_prompt_tokens": u.get("max_prompt_tokens")}


def vlm_segments(parts, rows):
    """ 10-17 22:0xZ (description only, readout rules unchanged): rft27_vlm per D-162 segment (orig = the 88
    original-run episodes that ended before the 08:00:10Z reclaim, rr / rr2 / rr3 = kept or rerun episodes of each rerun)
    next to sft27_v0 on the same tasks: pass, delivered, turns, generator calls, end reasons (ep_end), length-capped
    episodes, and infra failures the agent saw (tools/exp030/infra_seen.py: episodes / distinct agent turns)."""
    dirs = [p[0] for p in parts["rft27_vlm"]]
    infra = {d: IS.check(d).get("episodes", {}) for d in dirs + [ONE["sft27_v0"]]}
    sft = {r["task_id"]: r for r in rows["sft27_v0"]}
    seg = collections.defaultdict(lambda: {"rft27_vlm": [], "sft27_v0": []})
    for r in rows["rft27_vlm"]:
        d = [x for x in dirs if os.path.isdir(f"{x}/episodes/{r['episode_id']}")]
        if len(d) != 1:
            sys.exit(f"STOP: {r['episode_id']} in {len(d)} rft27_vlm run dirs")
        name = os.path.basename(d[0]).replace("e8e2-hard200-rft27_vlm", "").lstrip("-") or "orig"
        for arm, row, rd in (("rft27_vlm", r, d[0]), ("sft27_v0", sft[r["task_id"]], ONE["sft27_v0"])):
            seg[name][arm].append({**row, **ep_end(f"{rd}/episodes/{row['episode_id']}"),
                                   "infra_turns": infra[rd].get(row["episode_id"], {}).get("n_turns", 0)})
    seg["all"] = {arm: [x for k in list(seg) for x in seg[k][arm]] for arm in ("rft27_vlm", "sft27_v0")}

    def stat(L):
        n = len(L)
        return {"n": n, "pass": sum(bool(x["pass"]) for x in L), "rate": round(sum(bool(x["pass"]) for x in L) / n, 4),
                "delivered": round(sum(bool(x["delivered"]) for x in L) / n, 4),
                "mean_turns": round(sum(x["turns"] or 0 for x in L) / n, 2),
                "mean_calls": round(sum(x["calls_used"] or 0 for x in L) / n, 2),
                "end": dict(collections.Counter(x["end"] for x in L).most_common()),
                "agent_status": dict(collections.Counter(str(x["status"]) for x in L)),
                "length_capped_episodes": sum(x["length_capped"] > 0 for x in L),
                "infra_seen_episodes": sum(x["infra_turns"] > 0 for x in L), "infra_seen_turns": sum(x["infra_turns"] for x in L)}
    order = ["orig", "rr", "rr2", "rr3", "all"]
    return {k: {"tasks": len(seg[k]["rft27_vlm"]), **{arm: stat(seg[k][arm]) for arm in ("rft27_vlm", "sft27_v0")}}
            for k in sorted(seg, key=lambda k: order.index(k) if k in order else 9)}


def atomic(path, text):
    with open(path + ".tmp", "w") as f:
        f.write(text)
    os.replace(path + ".tmp", path)


def md5(b):
    return hashlib.md5(b).hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=f"{REPO}/exp/results/EXP-008e/hard200")
    ap.add_argument("--mind", action="append", default=[])
    ap.add_argument("--no_vlm", action="store_true")
    a = ap.parse_args(argv)
    tasks = E4E.task_list(TASKS)
    checks = {"n_tasks": len(tasks)}
    g_ok = md5(open(GROUPS, "rb").read()) == md5(subprocess.run(["git", "-C", REPO, "show", f"{GROUPS_COMMIT}:exp/results/EXP-019b/groups_k.json"],
                                                                   capture_output=True).stdout)
    checks["groups_k_md5_equals_" + GROUPS_COMMIT] = g_ok
    S = sorted(json.load(open(GROUPS))["groups"]["S_err"])
    if len(tasks) != 200 or not g_ok or len(S) != 92 or not set(S) <= set(tasks):
        sys.exit(f"STOP: task list / groups check failed {checks}")
    mind = collections.defaultdict(dict)
    for p in a.mind:
        for r in E8.jl(p):
            mind[r["arm"]][r["episode_id"]] = r
    parts = {k: [(d, None)] for k, d in ONE.items()}
    vlm_info = None
    if not a.no_vlm:
        sp = json.load(open(SPLIT))
        keep = {x["episode_id"] for x in sp["kept_uninterrupted"]}
        t_aff = sorted(x["task_id"] for x in sp["affected"])
        t_keep = sorted(x["task_id"] for x in sp["kept_uninterrupted"])
        # D-162 add. 1: every further reclaim adds one split (rr2, rr3, ...): its source run's finished episodes are kept
        # (completion only), its affected tasks rerun from scratch in the next run; the last run is read whole
        vlm_parts, vlm_ts, rr2 = [(OLD_VLM, keep)], [t_keep], []
        src, cur, kept_rows = RR_VLM, t_aff, []
        for spf in SPLITS2:
            if not os.path.exists(spf):
                break
            sx = json.load(open(spf))
            kx = {x["episode_id"] for x in sx["kept_finished"]}
            t_kx, t_ax = sorted(x["task_id"] for x in sx["kept_finished"]), sorted(x["task_id"] for x in sx["affected"])
            kr = [r for r in E8.jl(f"{src}/scores.jsonl") if r["episode_id"] in kx]
            info = {"split": os.path.basename(spf), "rule": sx["rule"], "source_run": sx["source_run"], "kept_finished": len(kx),
                    "kept_scored": len(kr), "affected": len(t_ax),
                    "kept_and_affected_disjoint_cover_previous": set(t_kx).isdisjoint(t_ax) and set(t_kx) | set(t_ax) == set(cur)}
            rr2.append(info)
            if not (info["kept_and_affected_disjoint_cover_previous"] and len(kr) == len(kx)
                    and f"{E}/{sx['source_run']}" == src):
                sys.exit(f"STOP: rft27_vlm follow-up merge check failed {info}")
            vlm_parts.append((src, kx)); vlm_ts.append(t_kx); kept_rows += kr
            src, cur = f"{E}/{sx['rerun_run']}", t_ax
        if rr2 and os.environ.get("E8E2_LAST_DIR"):            # self-test: a stand-in for the last rerun dir
            src = os.environ["E8E2_LAST_DIR"]
        last_rows = E8.jl(f"{src}/scores.jsonl")
        if rr2:
            rr2.append({"last_run": src, "last_tasks": len(cur), "last_scored": len(last_rows),
                        "last_tasks_equal_affected": sorted(r["task_id"] for r in last_rows) == sorted(cur)})
            if not rr2[-1]["last_tasks_equal_affected"]:
                sys.exit(f"STOP: rft27_vlm last rerun check failed {rr2[-1]}")
        vlm_parts.append((src, None)); vlm_ts.append(sorted(cur))
        rr_rows = kept_rows + last_rows if rr2 else last_rows
        old_rows = {r["task_id"]: r for r in E8.jl(f"{OLD_VLM}/scores.jsonl")}
        vlm_info = {"rule": sp["rule"], "kept_episodes": len(keep), "rerun_tasks": len(t_aff),
                    "rerun_scored": len(rr_rows), "rerun_tasks_equal_affected": sorted(r["task_id"] for r in rr_rows) == t_aff,
                    "kept_and_rerun_disjoint_cover_200": set(t_keep).isdisjoint(t_aff) and set(t_keep) | set(t_aff) == set(tasks),
                    "old_resumed_record_only": {"n": len(t_aff), "pass": sum(bool(old_rows[t]["pass"]) for t in t_aff)}, "follow_up_reruns": rr2 or None}
        if not (vlm_info["rerun_tasks_equal_affected"] and vlm_info["kept_and_rerun_disjoint_cover_200"] and len(keep) == 88):
            sys.exit(f"STOP: rft27_vlm merge check failed {vlm_info}")
        parts["rft27_vlm"] = vlm_parts
    loaded = {k: E4E.load_arm(p, tasks) for k, p in parts.items()}
    rows = {}
    for k, p in parts.items():
        if len(p) == 1:
            rows[k] = E8.episodes_of(p[0][0], tasks, loaded[k]["pass"], mind.get(k, {}))
        else:
            rows[k] = []
            for (d, kp), ts in zip(p, vlm_ts):
                sub = E4E.load_arm([(d, kp)], ts)
                rows[k] += E8.episodes_of(d, ts, sub["pass"], mind.get(k, {})) if kp is None else \
                    [r for r in E8.episodes_of(d, ts, sub["pass"], mind.get(k, {})) if r["episode_id"] in kp]
            rows[k].sort(key=lambda r: r["task_id"])
            if {r["task_id"]: float(r["pass"]) for r in rows[k]} != {t: v for t, v in loaded[k]["pass"].items()}:
                sys.exit("STOP: rft27_vlm merged rows differ from load_arm")
    summ = {k: E8.arm_summary(rows[k], loaded[k]) for k in parts}
    shells = {k: {s: sorted(map(str, set(loaded[k]["structural"]["shell"][s]) - ({"None"} if s in E4E.NULL_OK else set())))
                  for s in E4E.SHELL_KEYS} for k in parts}
    mismatch = [f"{k}.{s}: {shells[k][s]} vs sft27_v0 {shells['sft27_v0'][s]}" for k in parts for s in E4E.SHELL_KEYS
                if shells[k][s] != shells["sft27_v0"][s]]
    arms = {}
    for k, L in loaded.items():
        pv = [L["pass"].get(t) for t in tasks]
        arms[k] = {"runs": [d + ("" if kp is None else f" [{len(kp)} kept episodes]") for d, kp in parts[k]],
                   "n": sum(x is not None for x in pv), "pass": sum(bool(x) for x in pv), "rate": round(sum(bool(x) for x in pv) / len(tasks), 4),
                   "mean_generator_calls_per_task": L["per_turn"].get("mean_generator_calls_per_task"),
                   "rejected_rate_d095": L["per_turn"].get("rejected_rate_d095"), "truncation_rate": L["per_turn"].get("truncation_rate")}
    P5 = [t for t in tasks if t.startswith("P5-")]
    comps = []
    for rule, x, y in COMPARE:
        if x not in loaded:
            comps.append({"rule": rule, "a": x, "b": y, "pending": "rft27_vlm rerun (D-162) not read (--no_vlm)"})
            continue
        c = {"rule": rule, "a": x, "b": y, "all200": E4E.paired(loaded[x], loaded[y], tasks),
             "S_err92": E4E.paired(loaded[x], loaded[y], S),
             "per_prefix": {p: E4E.paired(loaded[x], loaded[y], [t for t in tasks if t.startswith(p + "-")]) for p in ("C3", "P5")}}
        if mind.get(x) and mind.get(y):
            mp = {k: {"pass": {r["task_id"]: float(bool(r["mind_pass"])) for r in rows[k] if r["task_id"] in P5}} for k in (x, y)}
            c["mind_P5_50"] = E4E.paired(mp[x], mp[y], P5)
        comps.append(c)
    segs = vlm_segments(parts, rows) if "rft27_vlm" in parts else None
    res = {"label": "EXP-008e2 (27B round-1 models on the 200 EXP-019b tasks), numbers only", "tasks": len(tasks),
           "S_err_n": len(S), "arms": arms, "compare": comps, "rft27_vlm_d162": vlm_info, "shell_mismatch": mismatch,
           "arm_summary": summ, "mind_files": a.mind, "checks": checks, "rft27_vlm_segments": segs,
           "repo_head": subprocess.run(["git", "-C", REPO, "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()}
    os.makedirs(a.out, exist_ok=True)
    for k in parts:
        atomic(f"{a.out}/eval_{k}.jsonl", "".join(json.dumps(r, default=str) + "\n" for r in rows[k]))
    atomic(f"{a.out}/hard200_readout.json", json.dumps(res, indent=1, default=str) + "\n")
    print(json.dumps({"arms": arms, "compare": [{k: c.get(k) for k in ("rule", "a", "b", "all200", "S_err92", "per_prefix", "mind_P5_50", "pending")}
                                                for c in comps],
                      "single": {k: summ[k]["single"] for k in parts}, "rft27_vlm_d162": vlm_info, "shell_mismatch": mismatch,
                      "rft27_vlm_segments": segs}, default=str))


if __name__ == "__main__":
    main()
