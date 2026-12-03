""" 11-04: EXP-083b per-clip computation. (i) program correct (sim key quantities vs hidden ref, TOLERANCE) and (ii)-(v) follow_e.judge on
measured tracks_px. Four fail classes kept as rows: program_wrong / off (+subtype) / unverifiable / technical (no clip, no sim json, export error,
re-measure mismatch). NOTHING is dropped silently. Thresholds frozen (FROZEN.txt). Reads hidden refs (allowed for evaluation), writes only flags.
usage: python3 -I run_e.py MANIFEST.jsonl OUT.jsonl TRACKS.jsonl [TRACKS.jsonl ...]
tracks jsonl rows: srm.measure output (video_id, tracks_px {role:[[x, -y]...]}, checks{window}, error?)."""
import sys, os, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
PV = os.environ.get("SRM_REPO_ROOT", "<REPO_ROOT>"); sys.path.insert(0, PV + "")
import follow_e as F
from srm.consts import PRIMARY
from srm.tolerance import within
man, out = sys.argv[1], sys.argv[2]
tracks = {}
for f in sys.argv[3:]:
    for l in open(f):
        l = l.strip()
        if not l: continue
        try: d = json.loads(l)
        except Exception: continue
        if d.get("video_id"): tracks[d["video_id"]] = d
def hidden(task):
    return json.load(open(f"{PV}/data/physspec/v1/hidden/{task.split('-')[1]}/{task}.json"))
BADSHA = set()
_sv = os.path.join(os.path.dirname(os.path.abspath(man)), "stage_verify.json")
if os.path.exists(_sv): BADSHA = {x["video"] for x in json.load(open(_sv)).get("mismatch", [])}
rows = 0
with open(out, "w") as fo:
    for l in open(man):
        m = json.loads(l); rec = {k: m.get(k) for k in ("row", "split", "task", "episode", "video", "sim_id")}
        def emit(cat, **kw):
            global rows
            rec.update({"category": cat, **kw}); fo.write(json.dumps(rec) + "\n"); rows += 1
        if not m.get("video"): emit("not_delivered", pass_e=False); continue
        if not m.get("sim_json"): emit("technical", pass_e=False, why="sim json missing"); continue
        try:
            sim = json.load(open(f"{m['episode_dir']}/sims/{m['sim_id']}.json")); ref = hidden(m["task"])
            kq = ref["key_quantities"]; prog_ok = all(within(q, (sim.get("key_quantities") or {}).get(q), kq[q]) for q in PRIMARY[ref["phenomenon"]])
        except Exception as e:
            emit("technical", pass_e=False, why=f"program check error {e!r}"); continue
        rec["program_ok"] = bool(prog_ok)
        if not prog_ok: emit("program_wrong", pass_e=False); continue
        t = tracks.get(m["video"])
        if m["video"] in BADSHA: emit("technical", pass_e=False, why="staged clip sha256 != recorded render_sha256 (D-359: kept as technical failure, not dropped)"); continue
        if t is None: emit("technical", pass_e=False, why="no measurement row (clip not re-measured / mp4 missing)"); continue
        if t.get("error") or not t.get("checks"): emit("technical", pass_e=False, why=f"measurement error {str(t.get('error'))[:120]}"); continue
        window = (t["checks"] or {}).get("window")
        if not window: emit("unverifiable", pass_e=False, why="measurer found no window"); continue
        tp = t.get("tracks_px")
        if not tp: emit("unverifiable", pass_e=False, why="no tracks"); continue
        trk = {}
        for r, a in tp.items():
            a = np.array(a, float); a[:, 1] = -a[:, 1]; trk[r] = a      # measurer v is UP -> image rows
        try: j = F.judge(sim, trk, window)
        except Exception as e: emit("technical", pass_e=False, why=f"judge error {e!r}"); continue
        cat = {"follows": "follows", "off": "off", "unverifiable": "unverifiable"}[j["verdict"]]
        emit(cat, pass_e=(cat == "follows"), subtype=j.get("subtype"), reasons=j["reasons"][:3], detail=j["detail"], window=window)
print("per_clip rows", rows)
