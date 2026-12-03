""" 11-04 (EXP-083b): the rows that need their delivered-clip list from existing readout files (Opus, +measurement selection, astra run 1,
397B Hard 76). Appends to manifest2.jsonl in the same schema as inventory.py. usage: python3 -I inventory2.py OUT_DIR"""
import json, glob, os, sys
PV = os.environ.get("SRM_REPO_ROOT", "<REPO_ROOT>"); CK = os.environ.get("SRM_RUNS_ROOT", "<RUNS_ROOT>"); OUT = sys.argv[1]
TR = set()
for f in [f"{CK}/EXP-024/r3/r3_meas_m014.jsonl"] + sorted(glob.glob(f"{CK}/EXP-052/offline/meas_m014_*.jsonl")) + [f"{CK}/EXP-007g/opus_pick/meas_m014.jsonl"]:
    for l in open(f):
        if '"tracks_px"' in l:
            d = json.loads(l)
            if d.get("tracks_px"): TR.add(d["video_id"])
IDX = {}
for f in (f"{CK}/EST-083_mp4_index.json", f"{CK}/EST-083_mp4_index2.json", f"{CK}/EST-083_mp4_index3.json", f"{CK}/EST-083_mp4_index4.json"):
    if os.path.exists(f): IDX.update({k: v for k, v in json.load(open(f))["idx"].items()})
EP = {}
for root in ("EXP-007g", "EXP-061", "EXP-002", "EXP-032"):
    for d in glob.glob(f"{CK}/{root}/*/episodes/*"): EP.setdefault(os.path.basename(d), d)
def line(row, split, task, ep, vid, sid=None):
    d = EP.get(ep); rec = {"row": row, "split": split, "task": task, "episode": ep, "episode_dir": d, "video": vid}
    if not vid: return rec
    if sid is None and d:
        try: sid = json.load(open(f"{d}/state.json"))["videos"][vid]["sim_id"]
        except Exception: sid = None
    sim_ok = bool(d and sid and os.path.exists(f"{d}/sims/{sid}.json"))
    rec.update({"sim_id": sid, "sim_json": sim_ok, "tracks_stored": vid in TR, "mp4_on_disk": vid in IDX, "mp4_src": (IDX.get(vid) or [None])[0]})
    return rec
out = open(f"{OUT}/manifest2.jsonl", "w"); cnt = {}
def put(rec): out.write(json.dumps(rec) + "\n"); cnt[rec["row"]] = cnt.get(rec["row"], 0) + 1
for key, label in (("opus_locked_row", "Claude Code+Opus 5.5 (locked)"), ("opus_simonly_row", "Claude Code+Opus 5.5 (sim-only)")):
    d = json.load(open(f"{PV}/exp/results/EXP-007g/{key}.json"))
    for task, v in d["per_task"].items():
        vid = v.get("video") if v.get("delivered", True) else None
        ep = v.get("episode") or (vid.rsplit("-v", 1)[0] if vid else None)      # opus_simonly_row has no episode key: episode id = video id without -vNN
        put(line(label, "test300", task, ep, vid))
sel = json.load(open(f"{PV}/exp/results/EXP-024/r3/r3b_reselect_m014_offline.json"))["per_task"]
simep = {}
for bp in glob.glob(f"{CK}/EXP-002/test-sim_only/episodes/*/bill.json"):
    b = json.load(open(bp)); simep[b["task_id"]] = (b["episode_id"], os.path.dirname(bp))
for task, v in sel.items():
    ep, d = simep.get(task, (None, None)); EP.setdefault(ep, d)
    pick = v.get("measure_pick")
    put(line("+measurement selection (Sim-only pool)", "test300", task, ep, pick))
for run in ("e7g-astra-test",):
    for bp in glob.glob(f"{CK}/EXP-007g/{run}/episodes/*/bill.json"):
        b = json.load(open(bp)); fin = b.get("final") or {}
        put(line("Codex+astra (run 1, 11 tasks)", "test300", b["task_id"], b["episode_id"], fin.get("video_id"), fin.get("sim_id")))
for f, label in (("c2sel-fp8-restricted", "Reconciliation (Hard76, 397B FP8)"), ("t43hs-restricted", "Reconciliation (Hard76, 397B FP8)"),
                 ("c2sel-fp8-sim_only", "Simulation-only (Hard76, 397B FP8)"), ("t43hs-sim_only", "Simulation-only (Hard76, 397B FP8)"),
                 ("c2sel-fp8-restricted_vlm_video", "Video-VLM locked (Hard76, 397B FP8)"), ("t43hs-restricted_vlm_video", "Video-VLM locked (Hard76, 397B FP8)")):
    for l in open(f"{PV}/readouts/readouts/e061_hard/rescore/{f}.jsonl"):
        r = json.loads(l); ep = r["episode_id"]; d = EP.get(ep)
        vid = sid = None
        if d and r.get("delivered", True):
            try:
                b = json.load(open(f"{d}/bill.json")); fin = b.get("final") or {}; vid, sid = fin.get("video_id"), fin.get("sim_id")
            except Exception: pass
        put(line(label, "hard76", r["task_id"], ep, vid, sid))
out.close(); print(cnt)
