#!/usr/bin/env python3
"""EXP-031b training pool, final (stage 2) + kept file for the single training arm meas-hard-A-9B (exp/queue/EXP-031b.md "training pool", D-232; 2026-10-24).
Inputs (read-only): exp/results/EXP-031b/rollouts_r8.jsonl (9B SFT v0 on t31, 8 rollouts j0..j7 per task, label.py rows: F_meas = common_ok AND scorer pass, src = unpacked episode dir),
exp/results/EXP-031b/boundary/rollouts_gate682.jsonl (the 8 fresh top-up rollouts j2000.. of the 79 boundary tasks, same F_meas definition).
Rules (spec): c = passes of the first 8. main c 2-6 | boundary c 1 or 7: kept when the 16 pass 4-12 | all-pass c 8: down-weighted so that it is <= 10 % of the training set | all-fail c 0: not trained, counted.
Per task at most 2 F_meas-passing rollouts, ties -> lower rollout index (r1 j0-7 first, then j2000+). Training set = 480 Codex demos + kept; the all-pass share is checked on two proxies
(episode count and transcript text characters, both over demos + kept); the all-pass tasks are taken in the order of sha1(task_id) until a proxy would exceed 10 %. No random draw.
Stop lines (spec "stop conditions") are computed and written to the json: single-rollout pass rate of the starting model on t31 (>0.80 or <0.05), illegal-action rate (>0.30), all-fail share (>0.30).
The kept episodes are packed (transcript.json, agent_meta.json, thumbs/*) into one tar because tools/exp008/e8_sft_data.py reads tars only.
Writes exp/results/EXP-031b/kept_f_meas.jsonl (rows run, episode_id, task_id, phenomenon, src, vlm_score) and docs/passk/EXP-031b_682A_pool_stage2.json.
usage: python3 build_kept031b.py [--pack]   (control machine; without --pack nothing is written under ckpts)"""
import argparse, collections, hashlib, json, os, tarfile

PV = os.environ.get("SRM_REPO_ROOT", "<REPO_ROOT>")
CK = os.environ.get("SRM_RUNS_ROOT", "<RUNS_ROOT>")
R1 = f"{PV}/exp/results/EXP-031b/rollouts_r8.jsonl"
BD = f"{PV}/exp/results/EXP-031b/boundary/rollouts_gate682.jsonl"
CODEX = f"{CK}/EXP-004/pilot_debug/sft_v0"
OUT_KEPT = f"{PV}/exp/results/EXP-031b/kept_f_meas.jsonl"
OUT_POOL = f"{PV}/docs/passk/EXP-031b_682A_pool_stage2.json"
TAR = f"{CK}/EXP-031b/kept_packed/kept_031b.tar"


def text_chars(msgs):
    n = 0
    for m in msgs:
        if isinstance(m["content"], str):
            n += len(m["content"])
        else:
            n += sum(len(x.get("text", "")) for x in m["content"] if x.get("type") == "text")
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", action="store_true")
    a = ap.parse_args()
    r1 = [json.loads(l) for l in open(R1) if l.strip()]
    bd = [json.loads(l) for l in open(BD) if l.strip()]
    rolls = collections.defaultdict(list)          # task -> [(order, run, episode_id, F_meas, phen)]
    phen, fam_of = {}, {}
    for r in r1:
        j = int(r["run"].rsplit("-j", 1)[1])
        rolls[r["task_id"]].append((j, r["run"], r["episode_id"], bool(r["F_meas"]), r["src"]))
        phen[r["task_id"]] = r["phenomenon"]
    brolls = collections.defaultdict(list)
    for r in bd:
        e = r["episode_id"]
        brolls[r["task_id"]].append((int(r["rollout_j"]), r["run"], e, bool(r["F_meas"]), f"{CK}/EXP-004/{r['run']}/episodes/{e}"))
    tasks = sorted(rolls)
    assert len(tasks) == 596 and all(len(rolls[t]) == 8 for t in tasks)
    c = {t: sum(x[3] for x in rolls[t]) for t in tasks}
    groups = {"main_c2_6": [], "boundary_c1_c7": [], "allpass_c8": [], "allfail_c0": []}
    for t in tasks:
        groups["main_c2_6" if 2 <= c[t] <= 6 else "boundary_c1_c7" if c[t] in (1, 7) else "allpass_c8" if c[t] == 8 else "allfail_c0"].append(t)
    assert set(brolls) == set(groups["boundary_c1_c7"]) and all(len(v) == 8 for v in brolls.values()), "boundary top-up incomplete"
    b_keep, b_drop = [], []
    for t in groups["boundary_c1_c7"]:
        c16 = c[t] + sum(x[3] for x in brolls[t])
        (b_keep if 4 <= c16 <= 12 else b_drop).append(t)
    # stop lines
    n = len(r1)
    stop = {"single_rollout_pass_F_meas": sum(bool(r["F_meas"]) for r in r1) / n,
            "single_rollout_pass_f_meas_raw": sum(bool(r["f_meas_raw"]) for r in r1) / n,
            "illegal_episode_rate_S": sum(1 for r in r1 if r.get("illegal_S", 0) > 0) / n,
            "illegal_turn_rate_S": sum(r.get("illegal_S", 0) for r in r1) / max(1, sum(r.get("turns", 0) for r in r1)),
            "allfail_share": len(groups["allfail_c0"]) / len(tasks)}
    stop["stop_difficulty"] = stop["single_rollout_pass_F_meas"] > 0.80 or stop["single_rollout_pass_F_meas"] < 0.05
    stop["stop_illegal"] = stop["illegal_turn_rate_S"] > 0.30   # rate_S as defined in tools/exp031/e31_label_chain.sh (per turn); the episode-level rate is descriptive
    stop["stop_allfail"] = stop["allfail_share"] > 0.30

    def picks(t):
        allr = sorted(rolls[t] + brolls.get(t, []))
        return [x for x in allr if x[3]][:2]
    main_ep = [(t, x) for t in groups["main_c2_6"] + b_keep for x in picks(t)]
    ap_order = sorted(groups["allpass_c8"], key=lambda t: hashlib.sha1(t.encode()).hexdigest())
    ap_ep = [(t, x) for t in ap_order for x in picks(t)]
    # proxies
    codex = []
    for f in sorted(os.listdir(CODEX)):
        if f.startswith("shard-") and f.endswith(".jsonl"):
            codex += [json.loads(l) for l in open(os.path.join(CODEX, f)) if l.strip()]

    def chars(x):
        return text_chars(json.load(open(os.path.join(x[4], "transcript.json"))))
    codex_ch = sum(text_chars(r["messages"]) for r in codex)
    base_n, base_ch = len(codex) + len(main_ep), codex_ch + sum(chars(x) for _, x in main_ep)
    ap_n, ap_ch, ap_sel = 0, 0, []
    for t, x in ap_ep:
        ch = chars(x)
        if (ap_n + 1) / (base_n + ap_n + 1) > 0.10 or (ap_ch + ch) / (base_ch + ap_ch + ch) > 0.10:
            break
        ap_n += 1; ap_ch += ch; ap_sel.append((t, x))
    kept = main_ep + ap_sel
    tasks_ap_used = sorted({t for t, _ in ap_sel})
    rows = []
    for t, x in kept:
        rows.append({"run": x[1], "episode_id": x[2], "task_id": t, "phenomenon": phen[t], "src": TAR, "vlm_score": None, "_dir": x[4]})
    summ = {"rule": "EXP-031b A on t31, 9B SFT v0; main c2-6, boundary c1/c7 kept when c16 in [4,12], all-pass <=10 % (episode-count and text-char proxies over demos + kept, tasks in sha1 order), all-fail not trained; <=2 F_meas-passing rollouts per task, lower index first",
            "stage": "stage2 (final)", "tasks": len(tasks), "groups": {k: len(v) for k, v in groups.items()},
            "boundary_kept": len(b_keep), "boundary_dropped_c16_out_of_4_12": len(b_drop),
            "kept_episodes": {"main_plus_boundary": len(main_ep), "allpass": len(ap_sel), "total": len(kept)},
            "allpass_tasks_available": len(groups["allpass_c8"]), "allpass_tasks_used": len(tasks_ap_used),
            "share_allpass": {"episodes": ap_n / (base_n + ap_n), "text_chars": ap_ch / (base_ch + ap_ch)},
            "codex_demos": len(codex), "training_rows_total": len(codex) + len(kept),
            "stop_lines": stop, "per_class_groups": {fam: {k: sum(1 for t in v if t.startswith(fam)) for k, v in groups.items()} for fam in ("C3", "P5")}}
    summ["task_lists"] = {"main_c2_6": groups["main_c2_6"], "boundary_kept": b_keep, "boundary_dropped": b_drop, "allpass_used": tasks_ap_used, "allfail_c0": groups["allfail_c0"]}
    if not a.pack:
        print(json.dumps({k: v for k, v in summ.items() if k != "task_lists"}, indent=1, ensure_ascii=False))
        return
    os.makedirs(os.path.dirname(TAR), exist_ok=True)
    tmp = TAR + ".tmp"
    with tarfile.open(tmp, "w") as tf:
        for r in rows:
            d, e = r["_dir"], r["episode_id"]
            for fn in ("transcript.json", "agent_meta.json"):
                tf.add(os.path.join(d, fn), arcname=f"{e}/{fn}")
            td = os.path.join(d, "thumbs")
            for f in sorted(os.listdir(td)):
                tf.add(os.path.join(td, f), arcname=f"{e}/thumbs/{f}")
    os.replace(tmp, TAR)
    with open(OUT_KEPT + ".tmp", "w") as f:
        for r in rows:
            f.write(json.dumps({k: v for k, v in r.items() if k != "_dir"}, ensure_ascii=False) + "\n")
    os.replace(OUT_KEPT + ".tmp", OUT_KEPT)
    summ["kept_sha256"] = hashlib.sha256(open(OUT_KEPT, "rb").read()).hexdigest()
    summ["tar"] = TAR
    with open(OUT_POOL + ".tmp", "w") as f:
        json.dump(summ, f, indent=1, ensure_ascii=False)
    os.replace(OUT_POOL + ".tmp", OUT_POOL)
    print(json.dumps({k: v for k, v in summ.items() if k != "task_lists"}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
