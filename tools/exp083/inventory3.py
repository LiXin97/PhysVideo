""" 11-04 (EXP-083b, request): the two missing Unseen rows from EXP-052 test3: 'Reconciliation (Unseen)' = A_locked picks, '+measurement selection (Unseen)' = S_best8_m (s8).
Delivered clip ids: exp/results/EXP-052/readout_052.json picks[task]; episode of the A_locked clip: exp/results/EXP-052/offline/final_episodes.json['task|alocked'].
Writes manifest3.jsonl (same schema as manifest2). usage: python3 -I inventory3.py OUT_DIR"""
import json, glob, os, sys
PV = os.environ.get("SRM_REPO_ROOT", "<REPO_ROOT>"); CK = os.environ.get("SRM_RUNS_ROOT", "<RUNS_ROOT>"); OUT = sys.argv[1]
TR = set()
for f in sorted(glob.glob(f"{CK}/EXP-052/offline/meas_m014_*.jsonl")):
    for l in open(f):
        if '"tracks_px"' in l:
            d = json.loads(l)
            if d.get("tracks_px"): TR.add(d["video_id"])
IDX = {}
for f in (f"{CK}/EST-083_mp4_index.json", f"{CK}/EST-083_mp4_index2.json", f"{CK}/EST-083_mp4_index3.json", f"{CK}/EST-083_mp4_index4.json"):
    if os.path.exists(f): IDX.update(json.load(open(f))["idx"])
R = json.load(open(f"{PV}/exp/results/EXP-052/readout_052.json")); picks = R["picks"]
FE = json.load(open(f"{PV}/exp/results/EXP-052/offline/final_episodes.json"))
EP = {os.path.basename(d): d for d in glob.glob(f"{CK}/EXP-052/test3_r1/episodes/*")}
cnt = {}; out = open(f"{OUT}/manifest3.jsonl", "w")
def put(row, task, ep, vid):
    d = EP.get(ep); rec = {"row": row, "split": "unseen300", "task": task, "episode": ep, "episode_dir": d, "video": vid}
    if vid:
        sid = None
        try: sid = json.load(open(f"{d}/state.json"))["videos"][vid]["sim_id"]
        except Exception: pass
        rec.update({"sim_id": sid, "sim_json": bool(d and sid and os.path.exists(f"{d}/sims/{sid}.json")), "tracks_stored": vid in TR, "mp4_on_disk": vid in IDX, "mp4_src": (IDX.get(vid) or [None])[0]})
    out.write(json.dumps(rec) + "\n"); cnt[row] = cnt.get(row, 0) + 1
for task, p in sorted(picks.items()):
    a = p.get("alocked"); fe = FE.get(f"{task}|alocked")
    put("Reconciliation (Unseen)", task, fe["episode_id"] if fe else None, a if fe else None)
    s = p.get("s8")
    put("+measurement selection (Unseen)", task, s.rsplit("-v", 1)[0] if s else None, s)
out.close(); print(cnt, "tasks", len(picks))
for row in cnt:
    L = [json.loads(l) for l in open(f"{OUT}/manifest3.jsonl")]; L = [r for r in L if r["row"] == row]
    d = [r for r in L if r["video"]]
    print(row, "delivered", len(d), "sim json", sum(r["sim_json"] for r in d), "tracks stored", sum(r["tracks_stored"] for r in d), "mp4 on disk", sum(r["mp4_on_disk"] for r in d), "need GPU", sum((not r["tracks_stored"]) and r["mp4_on_disk"] for r in d), "missing both", sum((not r["tracks_stored"]) and not r["mp4_on_disk"] for r in d))
