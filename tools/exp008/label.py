#!/usr/bin/env python3
"""EXP-008 labels (control machine, read-only on the runs; exp/queue/EXP-008.md, D-097, D-099): one row per finished
rollout episode of the round's run dirs (<RUNS_ROOT>/EXP-008/<run>, episodes packed in episodes_packed/*.tar or still
unpacked), written to OUT/rollouts.jsonl (atomic) + OUT/label_summary.json.
  delivered / gate_pass / f_meas   srm.scorer.score_bill(bill, hidden ref) delivered / gate_pass / pass (same
                                   definition as the scorer, 4-step render)
  f_sim_raw     every primary quantity's bill `sim` value (the delivered program's simulation, 4 significant figures as in
                the bill; D-099 item 3) within tolerance.within of the hidden reference; no video involved
  illegal       traj of the episode: A = agent_turn rows with error (cap-cut / broken JSON / unknown action); B = A or a
                turn_rejected row other than the simulate-limit refusal; S = A or any turn_rejected row (D-095 strict, D-097)
  common_ok     delivered AND gate_pass AND S == 0 AND agent_meta status ok (the requirement shared by all three filters)
  F-meas = common_ok AND f_meas;  F-sim = common_ok AND f_sim_raw;  F-vlm = common_ok AND vlm score >= tau (vlm_tau.py)
  grid          tar member / path of the final video's 16-frame grid (state.json videos[final].thumbnail) for F-vlm
One finished episode per (run, task) expected; more than one is listed under problems (no row dropped silently).
EXP-008d (D-125, run_qwen --no_measure; --ck .../EXP-008d): a measurement call is an agent_turn row with
  result_summary.measure_attempt = true and no error, and has no turn_rejected row, so A / B / S above never include it.
  Rows of no_measure episodes (state cfg no_measure) add no_measure / measure_attempts (traj count; a mismatch with
  state.json measure_attempts is listed under problems); the summary adds measure_attempt_* only when such rows exist.
  Rows of other episodes are unchanged.
usage: label.py --runs 'e8r1-k*' --out exp/results/EXP-008/r1 [--data data/physspec/v1] [--ck <RUNS_ROOT>/EXP-008d]
"""
import argparse, collections, glob, json, os, sys, tarfile

REPO = os.environ.get("SRM_REPO_ROOT", "<REPO_ROOT>")
CK = (os.environ.get("SRM_RUNS_ROOT", "<RUNS_ROOT>") + "/EXP-008")
SIM_LIMIT = "simulate calls between two renders"
sys.path.insert(0, os.path.join(REPO, "code"))
from srm import scorer  # noqa: E402
from srm.consts import PRIMARY  # noqa: E402
from srm.tolerance import within  # noqa: E402


def episodes(rd):
    """episode_id -> {"bill", "meta", "state", "src"}: unpacked dirs first, then every tar (a tar never holds a dir twice)."""
    out = {}
    for m in glob.glob(os.path.join(rd, "episodes", "*", "agent_meta.json")):
        d = os.path.dirname(m); e = os.path.basename(d)
        try:
            out[e] = {k: json.load(open(os.path.join(d, f + ".json"))) for k, f in (("bill", "bill"), ("meta", "agent_meta"),
                                                                                       ("state", "state"))}
            out[e]["src"] = d
        except (OSError, ValueError) as x:
            out[e] = {"error": str(x)[:200], "src": d}
    for t in sorted(glob.glob(os.path.join(rd, "episodes_packed", "*.tar"))):
        with tarfile.open(t) as tf:
            names = set(tf.getnames())
            for n in names:
                if not n.endswith("/agent_meta.json"):
                    continue
                e = n.split("/")[0]
                try:
                    out[e] = {k: json.load(tf.extractfile(f"{e}/{f}.json")) for k, f in (("bill", "bill"), ("meta", "agent_meta"),
                                                                                        ("state", "state"))}
                    out[e]["src"] = t
                except (KeyError, ValueError) as x:
                    out[e] = {"error": str(x)[:200], "src": t}
    return out


def traj_flags(rd):
    f = collections.defaultdict(lambda: {"turns": set(), "A": set(), "rej_sim": set(), "rej_oth": set(), "MA": set()})
    for p in glob.glob(os.path.join(rd, "traj", "*.jsonl")):
        for l in open(p, errors="replace"):
            try:
                x = json.loads(l)
            except ValueError:
                continue
            rs = x.get("result_summary") or {}
            t = rs.get("turn")
            if t is None:
                continue
            e, k = x.get("episode_id"), (t, x.get("resume_n", 0))
            if x.get("tool") == "agent_turn":
                f[e]["turns"].add(k)
                if x.get("error"):
                    f[e]["A"].add(k)
                if rs.get("measure_attempt"):      # EXP-008d: no error, no turn_rejected row -> not in A / B / S
                    f[e]["MA"].add(k)
            elif x.get("tool") == "turn_rejected":
                f[e]["rej_sim" if SIM_LIMIT in json.dumps(rs) + str(x.get("error") or "") else "rej_oth"].add(k)
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="e8r1-k*"); ap.add_argument("--out", required=True)
    ap.add_argument("--data", default=os.path.join(REPO, "data/physspec/v1"))
    ap.add_argument("--ck", default=CK, help="experiment dir holding the run dirs (EXP-008d: <RUNS_ROOT>/EXP-008d)")
    a = ap.parse_args()
    rows, problems, per_run = [], [], {}
    for rd in sorted(d for d in glob.glob(os.path.join(a.ck, a.runs)) if os.path.isdir(d)):
        run = os.path.basename(rd)
        eps, fl = episodes(rd), traj_flags(rd)
        seen = collections.Counter()
        for e, v in sorted(eps.items()):
            if "error" in v:
                problems.append(f"{run}/{e}: unreadable ({v['error']})"); continue
            b, m, s = v["bill"], v["meta"], v["state"]
            ref = scorer.hidden_ref(a.data, b["task_id"])
            sc = scorer.score_bill(b, ref)
            sims = {q["name"]: q.get("sim") for q in b.get("quantities", [])}
            prim = PRIMARY[ref["phenomenon"]]
            f_sim = bool(sc["delivered"] and all(sims.get(q) is not None and within(q, sims[q], ref["key_quantities"][q])
                                                  for q in prim))
            t = fl.get(e) or {"turns": set(), "A": set(), "rej_sim": set(), "rej_oth": set(), "MA": set()}
            A, B, S = len(t["A"]), len(t["A"] | t["rej_oth"]), len(t["A"] | t["rej_oth"] | t["rej_sim"])
            ok_meta = m.get("status") == "ok"
            common = bool(sc["delivered"] and sc["gate_pass"] and S == 0 and ok_meta)
            fin = (b.get("final") or {}).get("video_id")
            grid = ((s.get("videos") or {}).get(fin) or {}).get("thumbnail") if fin else None
            seen[b["task_id"]] += 1
            rows.append({"run": run, "episode_id": e, "task_id": b["task_id"], "phenomenon": ref["phenomenon"],
                         "prefix": b["task_id"].split("-")[0], "calls_used": b["calls_used"], "refunds": b.get("refunds"),
                         "n_sims": b.get("n_sims"), "finished_by": b.get("finished_by"), "agent_status": m.get("status"),
                         "turns": len(t["turns"]), "illegal_A": A, "illegal_B": B, "illegal_S": S, "sim_limit_refusals": len(t["rej_sim"]),
                         "delivered": sc["delivered"], "gate_pass": sc["gate_pass"], "f_meas_raw": sc["pass"], "f_sim_raw": f_sim,
                         "common_ok": common, "F_meas": common and sc["pass"], "F_sim": common and f_sim,
                         "sim": {q: sims.get(q) for q in prim}, "measured": {q: sc["per_quantity"][q]["measured"] for q in prim},
                         "score": sc["score"], "grid": grid, "src": v["src"], "code_commit": b.get("code_commit"),
                         "measure_version": b.get("measure_version"), "gate_version": b.get("gate_version")})
            if (s.get("cfg") or {}).get("no_measure"):
                rows[-1].update({"no_measure": True, "measure_attempts": len(t["MA"])})
                if len(t["MA"]) != s.get("measure_attempts", 0):
                    problems.append(f"{run}/{e}: measure_attempts traj {len(t['MA'])} != state {s.get('measure_attempts', 0)}")
        dup = sorted(k for k, c in seen.items() if c > 1)
        if dup:
            problems.append(f"{run}: {len(dup)} tasks with more than one finished episode: {dup[:10]}")
        per_run[run] = {"finished": len(eps), "tasks": len(seen), "dup_tasks": len(dup)}
    os.makedirs(a.out, exist_ok=True)
    p = os.path.join(a.out, "rollouts.jsonl")
    with open(p + ".tmp", "w") as f:
        f.write("".join(json.dumps(r) + "\n" for r in rows))
    os.replace(p + ".tmp", p)
    by = lambda key: {px: sum(r[key] for r in rows if r["prefix"] == px) for px in sorted({r["prefix"] for r in rows})}  # noqa: E731
    turns = sum(r["turns"] for r in rows)
    summ = {"n": len(rows), "per_run": per_run, "problems": problems,
            "common_ok": by("common_ok"), "F_meas": by("F_meas"), "F_sim": by("F_sim"),
            "delivered": sum(r["delivered"] for r in rows), "gate_pass": sum(r["gate_pass"] for r in rows),
            "any_illegal_S": sum(r["illegal_S"] > 0 for r in rows), "agent_not_ok": sum(r["agent_status"] != "ok" for r in rows),
            "turns": turns, "rate_A": round(sum(r["illegal_A"] for r in rows) / turns, 4) if turns else None,
            "rate_B": round(sum(r["illegal_B"] for r in rows) / turns, 4) if turns else None,
            "rate_S": round(sum(r["illegal_S"] for r in rows) / turns, 4) if turns else None}
    nm = [r for r in rows if r.get("no_measure")]
    if nm:          # EXP-008d: spec stop line = measure_attempt in > 30% of the episodes
        summ.update({"no_measure_episodes": len(nm), "measure_attempts_total": sum(r["measure_attempts"] for r in nm),
                     "measure_attempt_episodes": sum(r["measure_attempts"] > 0 for r in nm),
                     "measure_attempt_share": round(sum(r["measure_attempts"] > 0 for r in nm) / len(nm), 4)})
    p = os.path.join(a.out, "label_summary.json")
    with open(p + ".tmp", "w") as f:
        json.dump(summ, f, indent=1)
    os.replace(p + ".tmp", p)
    print(json.dumps({k: summ[k] for k in ("n", "common_ok", "F_meas", "F_sim", "rate_B", "rate_S", "problems")}))


if __name__ == "__main__":
    main()
