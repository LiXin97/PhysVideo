#!/usr/bin/env python3
"""Candidates for the main-paper comparison figure (the authors PV group 11-09 12:57: examples that ordinary methods cannot do and ours does well, in the layout of Fig. S3).
Criteria written and committed before any candidate was listed or viewed (write the criteria first, keep them on file). Selection is by rule; only the last step (+ research: pick 3-4 of the 8 for legibility) is by eye and is hand-picking.

Tasks: the 100-task subset (exp/queue/EXP-078_tasks.txt), the only tasks that VideoCoCo and PhysAgent ran.
A task qualifies if all of these hold:
  Ours (Reconciliation locked, 397B, Wan2.2, b = 8; EXP-032 e32-test-restricted-b8): delivered, passes m0.1.4 + g0.1, passes Verified (EXP-083 row 'Reconciliation (locked)', pass_e);
    on single-event tasks also passes the independent measurer (mind_006c_v2, A-locked-b8). The delivered clip is on the shared disk.
  VideoCoCo (v1b): produced a video and does not pass m0.1.4 + g0.1.
  PhysAgent (P1-b8, reading rs): produced a video, its own mask check did not reject it, and it does not pass m0.1.4 + g0.1.
  T2V (EXP-002 test pool): none of the 16 samples passes m0.1.4 + g0.1. The row shows the VLM judge's pick of samples k = 0..7, lowest k on a tie (the rule of Fig. 1); never the worst sample.
Difficulty (the authors: 'our limits'): the first render did not meet the stop rule, so the loop had to repair it (calls_used >= 2). Tier 1: two-event tasks (C3). Tier 2: single-event.
Order inside a tier: more generator calls first, then task id. Take at most 2 tasks per event type, tier 1 first, until 8 candidates.
Output: candidates.jsonl with every cell's target, measured value and status; a 12-frame sheet per method and task. External clips use the frames the measurer read (PhysAgent: 16 fps, first 81 frames).
usage: python3 -I select.py"""
import collections, glob, json, os, subprocess, sys, tarfile, tempfile
PV = os.environ.get("SRM_REPO_ROOT", "<REPO_ROOT>")
CK = os.environ.get("SRM_RUNS_ROOT", "<RUNS_ROOT>")
OUT = f"{PV}/readouts/readouts/main_fig"
sys.path.insert(0, f"{PV}")
from srm.consts import PRIMARY  # noqa: E402
jl = lambda p: [json.loads(l) for l in open(p) if l.strip()]
T100 = sorted(l.strip().rsplit("/", 1)[-1].replace(".json", "") for l in open(f"{PV}/exp/queue/EXP-078_tasks.txt") if l.strip())
sc = {r["task_id"]: r for r in jl(f"{CK}/EXP-032/e32-test-restricted-b8/scores.jsonl")}
ver = {r["task"]: r for r in jl(f"{PV}/exp/results/EXP-083/per_clip_m014.jsonl") if r["row"] == "Reconciliation (locked)" and r["split"] == "test300"}
mind = json.load(open(f"{PV}/exp/results/EXP-032/mind_006c_v2/per_task_b16_b4_b8_vlm_b8.json"))["per_task"]
ST = f"{CK}/EXP-083/stage/clips.tar"
with tarfile.open(ST) as tf:
    STAGE = {os.path.basename(n)[:-4]: n for n in tf.getnames() if n.endswith(".mp4")}
vc = {r["task"]: r for r in jl(f"{CK}/EXP-078/v1score/per_task_v1b.jsonl")}
pa = {r["task"]: r for r in jl(f"{PV}/exp/results/EXP-081b/table/per_task.jsonl") if r["arm"] == "P1-b8"}
clips = collections.defaultdict(list)
for c in jl(f"{PV}/exp/results/EXP-002/test/a1_t2v_clips.jsonl"):
    if c["present"]:
        clips[c["task_id"]].append(c)
SINGLE = lambda t: not t.startswith("C3")
cand, drop = [], collections.Counter()
for t in T100:
    r = sc[t]
    st = json.load(open(f"{CK}/EXP-032/e32-test-restricted-b8/episodes/{r['episode_id']}/state.json"))
    fin = st.get("final_video_id")
    if not (r.get("delivered", True) and r["pass"] and r.get("gate_pass")):
        drop["ours not pass"] += 1; continue
    if not ver[t]["pass_e"]:
        drop["ours not Verified"] += 1; continue
    if SINGLE(t) and not mind.get(t, {}).get("A-locked-b8", {}).get("mind"):
        drop["ours not Indep."] += 1; continue
    if fin not in STAGE:
        drop["ours clip not on disk"] += 1; continue
    v, p = vc[t], pa[t]
    if v["m014_status"].startswith("draft_fail") or v.get("m014_pass"):
        drop["VideoCoCo no clip or passes"] += 1; continue
    if p["kind"] != "ok" or p.get("crash_class") or p.get("mask_rejected") or p["m014_rs"] == "pass":
        drop["PhysAgent no clip, rejected, or passes"] += 1; continue
    cs = sorted(clips[t], key=lambda c: c["k"]); assert len(cs) == 16
    if any(c["pass"] for c in cs):
        drop["a T2V sample passes"] += 1; continue
    if r["calls_used"] < 2:
        drop["first render already met the stop rule"] += 1; continue
    eight = [c for c in cs if c["k"] <= 7]
    top = max(c["vlm"] for c in eight if c["vlm"] is not None)
    pick = min((c for c in eight if c["vlm"] == top), key=lambda c: c["k"])
    cand.append(dict(task=t, phenomenon=r["phenomenon"], tier=1 if not SINGLE(t) else 2, calls=r["calls_used"], ours=fin, ours_episode=r["episode_id"], t2v=pick["video_id"], t2v_vlm=top, t2v_tied=sum(c["vlm"] == top for c in eight), pa_seed=p["seed"], vc_status=v["m014_status"], pa_status=p["m014_rs"]))
print("subset 100; qualifying", len(cand), "dropped", dict(drop))
cand.sort(key=lambda c: (c["tier"], -c["calls"], c["task"]))
chosen, n = [], collections.Counter()
for c in cand:
    if n[c["phenomenon"]] < 2 and len(chosen) < 8:
        chosen.append(c); n[c["phenomenon"]] += 1
print("candidates", len(chosen), dict(n))
# ---- measured values per cell
t2v_meas = {}
for f in glob.glob(sys.argv[1] + "/meas_*.jsonl"):
    for r in jl(f):
        t2v_meas[r["video_id"]] = r
vm = {r["video_id"]: r for f in glob.glob(f"{CK}/EXP-078/v1score/scores/meas_*.jsonl") + glob.glob(f"{CK}/EXP-078/v1redo_score/scores/meas_*.jsonl") for r in jl(f)}
pm = {}
for f in glob.glob(f"{CK}/EXP-081b/run/measure/m014_rs_*.jsonl") + glob.glob(f"{CK}/EXP-081b/run/measure_incr/m014_rs_*.jsonl"):
    for r in jl(f):
        pm[r["video_id"]] = r
def qs(rec, phen):
    out = {}
    for n_ in PRIMARY[phen]:
        q = (rec.get("quantities") or {}).get(n_) or {}
        out[n_] = dict(value=q.get("value"), status=q.get("status"), reason=q.get("reason") or "")
    return out
tmp = tempfile.mkdtemp(dir=OUT)
def sheet(src, dst, rs=False):
    p = src
    if rs:
        p = f"{tmp}/rs.mp4"
        subprocess.check_call(["ffmpeg", "-v", "error", "-y", "-i", src, "-an", "-vf", "scale=832:480,fps=16", "-frames:v", "81", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", p])
    nb = int(subprocess.check_output(["ffprobe", "-v", "error", "-count_packets", "-select_streams", "v:0", "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", p]).decode().strip().rstrip(","))
    idx = [round(i * (nb - 1) / 11) for i in range(12)]
    sel = "+".join(f"eq(n\\,{i})" for i in idx)
    subprocess.check_call(["ffmpeg", "-v", "error", "-y", "-i", p, "-vf", f"select={sel},scale=320:-2,tile=4x3:padding=4", "-frames:v", "1", "-vsync", "0", "-q:v", "3", dst])
T2V = {}
for t in sorted(glob.glob(f"{CK}/EXP-002/test/t2v/t2v_*_videos.tar")):
    with tarfile.open(t) as tf:
        for n_ in tf.getnames():
            if n_.endswith(".mp4"):
                T2V[os.path.basename(n_)[:-4]] = (t, n_)
def ex(a, n_):
    p = f"{tmp}/x.mp4"
    with tarfile.open(a) as tf, open(p, "wb") as g:
        g.write(tf.extractfile(n_).read())
    return p
redo = {r["task"] for r in vc.values() if r.get("redo16")}
with open(f"{OUT}/candidates.jsonl.tmp", "w") as f:
    for c in chosen:
        t, ph = c["task"], c["phenomenon"]
        vis = json.load(open(f"{PV}/data/physspec/v1/visible/test/{t}.json"))
        c["text"] = vis.get("text"); c["targets"] = {x["name"]: x["value"] for x in vis["targets"]}
        c["ours_q"] = {n_: dict(measured=q.get("measured"), status=q.get("status"), within=q.get("within")) for n_, q in sc[t]["per_quantity"].items()}
        c["t2v_q"] = qs(t2v_meas[c["t2v"]], ph); c["vc_q"] = qs(vm.get(t) or {}, ph); c["pa_q"] = qs(pm.get(f"{t}::seed{c['pa_seed']}::rs") or {}, ph)
        sheet(ex(ST, STAGE[c["ours"]]), f"{OUT}/sheets/{t}_ours.jpg")
        sheet(ex(*T2V[c["t2v"]]), f"{OUT}/sheets/{t}_t2v.jpg")
        sheet(f"{CK}/EXP-078/{'v1redo_score' if t in redo else 'v1score'}/clips/{t}.mp4", f"{OUT}/sheets/{t}_videococo.jpg")
        with tarfile.open(f"{CK}/EXP-081b/sync/{t}.tgz") as tf, open(f"{tmp}/p.mp4", "wb") as g:
            g.write(tf.extractfile(f"out/{t}/seed{c['pa_seed']}.mp4").read())
        sheet(f"{tmp}/p.mp4", f"{OUT}/sheets/{t}_physagent.jpg", rs=True)
        f.write(json.dumps(c, ensure_ascii=False) + "\n")
os.replace(f"{OUT}/candidates.jsonl.tmp", f"{OUT}/candidates.jsonl")
subprocess.call(["rm", "-rf", tmp])
