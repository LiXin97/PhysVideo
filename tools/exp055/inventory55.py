"""EXP-055 inventory (10-28): classify every planned (task, arm) of the main run f1 (and extra runs) from rows_f1*.jsonl, bill.json and the synced clip tars.
Per (task, arm): canonical episode = the episode with outcome 'delivered' and a delivered clip present in the tars (latest bill.json mtime wins); else the latest episode.
status: ok (delivered, clip in tars) | lost_clip (delivered, clip file not in any tar: node lost it before sync) | infra (outcome infra_incomplete, no later delivered) |
        nodeliv (normal end without a deliverable clip: model / S1 failure, counts as fail) | none (no episode: pre failure (scene None) or first-cache failure).
usage: python3 tools/exp055/inventory55.py [--out exp/results/EXP-055/inventory.json]"""
import argparse, collections, glob, hashlib, json, os, re, tarfile
PV = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
E = (os.environ.get("SRM_RUNS_ROOT", "<RUNS_ROOT>") + "/EXP-055")
ARMS = ("alocked055", "s8stop")


def clips_in_tars(subdirs=("PV55R*",)):
    have = {}
    for sd in subdirs:
        for t in sorted(glob.glob(f"{E}/sync/{sd}/part_*.tar")):
            with tarfile.open(t) as tf:
                for m in tf:
                    if m.isfile():
                        have[os.path.basename(m.name)] = t
    return have


def inventory(run="f1", rows_path=None, have=None):
    have = have if have is not None else clips_in_tars()
    rows = collections.defaultdict(list)
    for l in open(rows_path or f"{E}/state/rows_{run}.jsonl"):
        try:
            r = json.loads(l)
        except ValueError:
            continue
        if r.get("episode_id"):
            rows[r["episode_id"]].append(r)
    eps = collections.defaultdict(list)
    for d in glob.glob(f"{E}/{run}/episodes/*/"):
        e = os.path.basename(d.rstrip("/")); m = re.match(r"(.+)-(alocked055|s8stop)-[0-9a-f]+$", e)
        if not m:
            continue
        bp = d + "bill.json"
        bill = json.load(open(bp)) if os.path.exists(bp) else None
        oc = [r.get("outcome") for r in rows.get(e, [])]
        eps[(m.group(1), m.group(2))].append({"episode_id": e, "bill": bill, "mt": os.path.getmtime(bp) if bill else 0, "outcome": oc[-1] if oc else None,
                                              "end_reason": (rows.get(e) or [{}])[-1].get("end_reason")})
    out = {}
    for k, L in eps.items():
        best = None
        for x in sorted(L, key=lambda x: x["mt"], reverse=True):
            f = (x["bill"] or {}).get("final")
            if f and os.path.basename(f["path"]) in have:
                best = (x, "ok"); break
        if best is None:
            for x in sorted(L, key=lambda x: x["mt"], reverse=True):
                f = (x["bill"] or {}).get("final")
                if f:
                    best = (x, "lost_clip"); break
        if best is None:
            x = sorted(L, key=lambda x: x["mt"], reverse=True)[0]
            best = (x, "infra" if x["outcome"] == "infra_incomplete" else "nodeliv" if x["bill"] else "infra")
        x, st = best
        f = (x["bill"] or {}).get("final") or {}
        out[f"{k[0]}|{k[1]}"] = {"task_id": k[0], "arm": k[1], "status": st, "episode_id": x["episode_id"], "outcome": x["outcome"], "end_reason": x["end_reason"],
                                 "n_episodes": len(L), "final_video_id": f.get("video_id"), "clip": os.path.basename(f["path"]) if f else None, "sim_id": f.get("sim_id")}
    return out


def prefix_check(t, have):
    """ 10-28: the common prefix of a task may be reused only if (1) the pre-repair trajectory (pre record + planner episode dir), (2) P* (pre scene = first-cache scene,
    sim file present) and (3) the common first video (cache record, clip in tars, sha256 of the mp4 = recorded render_sha256) are all present and consistent."""
    r = {"pre_trajectory": False, "p_star": False, "first_video": False, "detail": ""}
    pp, cp = f"{E}/state/pre/{t}.pre.json", f"{E}/state/cache/{t}.first.exp047.json"
    if not os.path.exists(pp):
        r["detail"] = "no pre record"; return r
    pre = json.load(open(pp)); pid = pre.get("planner_episode_id")
    r["pre_trajectory"] = bool(pid) and os.path.exists(f"{E}/f1-pre/episodes/{pid}/state.json")
    if pre.get("scene") is None:
        r["detail"] = "pre has no scene"; return r
    if not os.path.exists(cp):
        r["detail"] = "no cache record"; return r
    c = json.load(open(cp))
    try:
        same = json.loads(c["scene_key"]) == pre["scene"] and c.get("sim_id") == pre.get("sim_id")
    except (KeyError, ValueError):
        same = False
    r["p_star"] = bool(same) and os.path.exists(f"{E}/f1-pre/episodes/{pid}/sims/{pre.get('sim_id')}.json")
    base = os.path.basename((c.get("video") or {}).get("path", ""))
    if base in have:
        with tarfile.open(have[base]) as tf:
            mem = next(m for m in tf if m.isfile() and os.path.basename(m.name) == base)
            sha = hashlib.sha256(tf.extractfile(mem).read()).hexdigest()
        r["first_video"] = sha == (c.get("video") or {}).get("render_sha256")
        r["detail"] = "" if r["first_video"] else f"first video sha mismatch {sha[:12]} vs {str((c.get('video') or {}).get('render_sha256'))[:12]}"
    else:
        r["detail"] = "first video clip not in tars"
    return r


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out"); a = ap.parse_args()
    inv = inventory()
    tasks = [os.path.basename(l.strip())[:-5] for l in open(f"{E}/order_650.txt") if l.strip()]
    pre = {t: json.load(open(f"{E}/state/pre/{t}.pre.json")) for t in tasks if os.path.exists(f"{E}/state/pre/{t}.pre.json")}
    per_task = {}
    for t in tasks:
        sts = [inv.get(f"{t}|{a}", {"status": "none"})["status"] for a in ARMS]
        per_task[t] = {"pre_scene_none": pre.get(t, {}).get("scene") is None and not pre.get(t, {}).get("s1"), "arms": sts}
    cnt = collections.Counter(tuple(v["arms"]) for v in per_task.values())
    summ = {"arm_status": collections.Counter(v["status"] for v in inv.values()), "task_arm_pairs": {"/".join(k): n for k, n in cnt.items()},
            "pre_scene_none": sorted(t for t, v in per_task.items() if v["pre_scene_none"])}
    print(json.dumps({k: (dict(v) if isinstance(v, collections.Counter) else v) for k, v in summ.items()}, ensure_ascii=False, indent=1))
    rerun = sorted(t for t, v in per_task.items() if not v["pre_scene_none"] and any(s in ("lost_clip", "infra", "none") for s in v["arms"]))
    print("rerun candidates (infra / lost clip / first-cache failure):", len(rerun)); print(rerun)
    have = clips_in_tars()
    pref = {t: prefix_check(t, have) for t in rerun}
    for t in rerun:
        pref[t]["restart"] = "arms_only" if all(pref[t][k] for k in ("pre_trajectory", "p_star", "first_video")) else "from_prerepair"
    print("restart kinds:", dict(collections.Counter(v["restart"] for v in pref.values())))
    print("from_prerepair:", {t: v["detail"] for t, v in pref.items() if v["restart"] != "arms_only"})
    if a.out:
        json.dump({"summary": {k: (dict(v) if isinstance(v, collections.Counter) else v) for k, v in summ.items()}, "rerun": rerun, "common_prefix": pref, "per_task": per_task, "episodes": inv}, open(a.out + ".tmp", "w"), indent=1)
        os.replace(a.out + ".tmp", a.out)
