"""EXP-036 / EXP-032 §3 in-loop t_measure diagnosis (zero GPU; 10-20 ask).
Reads the O-locked run tars (036: CK/EXP-036/local_sync/run_20261019T175007Z.tar, 032: CK/EXP-032/morph_local_sync/run_final_20261019T111342Z.tar)
and exp/results/EXP-036/score/clips.jsonl; writes exp/results/EXP-036/tmeasure_diag.json.
Per episode: the reconciliation message the agent saw (status / reason / checks), delivered clip (bill.final), pendulum length |pivot-init pos| vs radius."""
import glob, json, math, os, re, statistics as st, subprocess, sys, tempfile, collections
REPO = os.environ.get("SRM_REPO_ROOT", "<REPO_ROOT>")
CK = os.environ.get("SRM_RUNS_ROOT", "<RUNS_ROOT>")
TARS = {"036": CK + "/EXP-036/local_sync/run_20261019T175007Z.tar", "032": CK + "/EXP-032/morph_local_sync/run_final_20261019T111342Z.tar"}
RUN = {"036": "olocked-b8r2", "032": "morph009c-restricted-b8"}
norm = lambda r: None if r is None else re.sub(r"[-\d.]+", "#", r)[:90]


def load(tag, tmp):
    subprocess.run(["tar", "xf", TARS[tag], "-C", tmp, "--wildcards", "*/episodes/*/transcript.json", "*/episodes/*/bill.json", "*/episodes/*/task.json"], check=True)
    calls, deliv, L = [], {}, {}
    for d in sorted(glob.glob(tmp + "/EXP-*/*%s*/episodes/*" % RUN[tag])):
        tid = json.load(open(d + "/task.json"))["task_id"]
        b = json.load(open(d + "/bill.json")); fin = b.get("final") or {}; deliv[tid] = fin.get("video_id")
        sc = fin.get("scene")
        if "pendulum" in tid and sc:
            o = sc["objects"][0]; c = [c for c in sc["constraints"] if c["type"] == "pendulum"]
            L[tid] = [math.dist(c[0]["pivot"], o["init"]["pos"]), o["size"]["radius"]] if c else None
        for m in json.load(open(d + "/transcript.json")):
            if m["role"] != "user" or not isinstance(m["content"], list):
                continue
            for c in m["content"]:
                if c.get("type") == "text":
                    try: j = json.loads(c["text"])
                    except Exception: continue
                    for r in j.get("reconciliation", []):
                        calls.append(dict(task=tid, vid=j["video_id"], q=r["name"], status=r["status"], reason=r.get("reason"), sim=r.get("sim"),
                                          meas=r.get("measured"), r2=j["checks"].get("fit_r2"), diam_px=j["checks"].get("diam_px")))
    return calls, deliv, L


def main():
    out = {}
    off = {}
    for l in open(REPO + "/exp/results/EXP-036/score/clips.jsonl"):
        r = json.loads(l)
        if r["arm"] == "olocked": off[r["video_id"]] = r
    for tag in ("036", "032"):
        with tempfile.TemporaryDirectory() as tmp:
            calls, deliv, L = load(tag, tmp)
        pc = [c for c in calls if "pendulum" in c["task"]]
        o = {"pendulum_calls_seen_in_transcripts": len(pc), "ok": sum(c["status"] == "ok" for c in pc),
             "tasks_with_calls": len({c["task"] for c in pc}),
             "reasons": collections.Counter((c["status"], norm(c["reason"])) for c in pc).most_common(),
             "sim_period_s_median": st.median(c["sim"] for c in pc if c["sim"]),
             "pendulum_L_m": {"median": st.median(v[0] for v in L.values() if v), "min": min(v[0] for v in L.values() if v),
                               "L_lt_radius": sum(v[0] < v[1] for v in L.values() if v), "n": sum(1 for v in L.values() if v)}}
        o["reasons"] = [[list(k), n] for k, n in o["reasons"]]
        if tag == "036":
            rows = []
            for t, v in sorted(deliv.items()):
                if "pendulum" not in t or not v: continue
                inl = [c for c in calls if c["vid"] == v]; r = off["olocked--" + v]["m014"]
                rows.append({"task": t, "inloop": inl[0]["status"], "inloop_val": inl[0]["meas"], "offline": r["status"], "offline_val": r["value"],
                             "inloop_diam_px": (inl[0]["diam_px"] or {}).get("bob")})
            o["delivered_pendulum"] = rows
        out[tag] = o
    json.dump(out, open(REPO + "/exp/results/EXP-036/tmeasure_diag.json", "w"), indent=1)
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "delivered_pendulum"} for k, v in out.items()}, indent=1))


if __name__ == "__main__":
    main()
