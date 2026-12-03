#!/usr/bin/env python3
"""Infra failures the agent saw (10-17 15:1xZ; description only, readout rules unchanged): tool returns in the
trajectory that carry an infrastructure failure (NoWorker / TimeoutError after all retries, refunded render "not charged",
"measurement / gate failed (infrastructure)", auto measure / gate after a render that failed -- the harness shows it as
measurement_error -- and "control assets could not be rendered"). Internal retries (*.infra_retry) are not seen by the agent
and are not counted. Per episode: returns, distinct (resume_n, agent turn) pairs, by tool. ctl has no agent: its rows are
counted for completeness only (the readout keeps them out of the no-resumed sensitivity).
usage: python3 tools/exp030/infra_seen.py [--out FILE] [NAME=RUN_DIR ...] (default: EXP-030 four arms)
"""
import collections
import glob
import json
import os
import re
import sys

CK = os.environ.get("SRM_RUNS_ROOT", "<RUNS_ROOT>")
DEFAULT = {"030 free": f"{CK}/EXP-030/t30-measure_seq", "030 locked": f"{CK}/EXP-030/t30-restricted",
           "030b attr": f"{CK}/EXP-030/t30-restricted_attr", "030 ctl": f"{CK}/EXP-030/t30-ctl"}
INFRA = re.compile(r"NoWorker|TimeoutError|not charged|\(infrastructure\)|control assets could not be rendered")
NOT_RETURNS = {"agent_turn", "turn_rejected", "resume", "job_reused"}


def check(rd):
    if not os.path.isdir(rd):
        return {"missing_run_dir": rd}
    rows = collections.defaultdict(list)
    for p in sorted(glob.glob(f"{rd}/traj/*.jsonl")):
        for l in open(p, errors="replace"):
            try:
                x = json.loads(l)
            except ValueError:
                continue
            if x.get("episode_id"):
                rows[x["episode_id"]].append(x)
    eps = {}
    for e, rs in rows.items():
        rs.sort(key=lambda x: (x.get("resume_n") or 0, x.get("step") or 0))
        turn, hits = 0, []
        for x in rs:
            t, s = x.get("tool") or "", x.get("result_summary")
            if t == "agent_turn" and isinstance(s, dict) and s.get("turn") is not None:
                turn = s["turn"]
            if t in NOT_RETURNS or t.endswith(".infra_retry"):
                continue
            txt = f"{x.get('error') or ''} {s.get('failed') or '' if isinstance(s, dict) else ''}".strip()
            if INFRA.search(txt):
                hits.append({"step": x.get("step"), "turn": turn, "resume_n": x.get("resume_n") or 0, "tool": t,
                             "auto": bool((x.get("args") or {}).get("auto")), "error": txt[:160]})
        if hits:
            eps[e] = {"task_id": rs[0].get("task_id"), "n_returns": len(hits),
                      "n_turns": len({(h["resume_n"], h["turn"]) for h in hits}),
                      "by_tool": dict(collections.Counter(h["tool"] + (".auto" if h["auto"] else "") for h in hits)),
                      "rows": hits}
    return {"run_dir": rd, "n_episodes_traj": len(rows), "n_episodes": len(eps),
            "n_returns": sum(v["n_returns"] for v in eps.values()), "n_turns": sum(v["n_turns"] for v in eps.values()),
            "tasks": dict(sorted((v["task_id"], v["n_turns"]) for v in eps.values())), "episodes": dict(sorted(eps.items()))}


if __name__ == "__main__":
    args, out = sys.argv[1:], None
    if args[:1] == ["--out"]:
        out, args = args[1], args[2:]
    runs = dict(a.split("=", 1) for a in args) or DEFAULT
    res = {nm: check(rd) for nm, rd in runs.items()}
    for nm, r in res.items():
        print(nm, {k: r.get(k) for k in ("n_episodes_traj", "n_episodes", "n_returns", "n_turns", "tasks", "missing_run_dir")})
    if out:
        with open(out + ".tmp", "w") as f:
            json.dump(res, f, indent=1)
        os.replace(out + ".tmp", out)
