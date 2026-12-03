#!/usr/bin/env python3
"""Why are clips unmeasurable? (the authors 11-09 12:05.) Read-only; reuses the stored m0.1.4 records, no re-measurement.
Each row's count must reproduce the printed Tab. 4 Unmeas. cell (asserts below) before the breakdown is written.
A clip's category = the first category, in pipeline order, among the reasons of its non-ok primary quantities.
usage: python3 -I classify.py T2V_MEAS_DIR
Writes per_clip.jsonl (task, group, video, category, reasons) and prints the tables."""
import collections, glob, importlib.util, json, os, re, sys, tarfile
PV = os.environ.get("SRM_REPO_ROOT", "<REPO_ROOT>")
CK = os.environ.get("SRM_RUNS_ROOT", "<RUNS_ROOT>")
OUT = f"{PV}/readouts/readouts/unmeas_reasons"
sys.path.insert(0, f"{PV}")
from srm.consts import PRIMARY  # noqa: E402
jl = lambda p: [json.loads(l) for l in open(p) if l.strip()]

ORDER = ["no_clip", "mask_rejected", "object_not_found", "camera_moves", "object_lost", "event_absent", "event_too_short", "motion_law_misfit", "other"]
LABEL = {"no_clip": "No video produced", "mask_rejected": "Delivered after its own mask check rejected the scene",
         "object_not_found": "Requested objects not found", "camera_moves": "Camera moves", "object_lost": "Object lost while tracking",
         "event_absent": "Requested event does not occur", "event_too_short": "Event cut off or too short to read",
         "motion_law_misfit": "Motion does not follow the event's law", "other": "Other"}
RULES = [("object_not_found", r"found fewer than|no moving object|not detected|no candidate"),
         ("camera_moves", r"camera moving"),
         ("object_lost", r"object lost"),
         ("event_absent", r"no landing observed|no rise after launch|no collision detected|fewer than \S+ ground contacts|fewer than \S+ periods|second rebound apex not observed|non-positive rebound height"),
         ("event_too_short", r"too few frames|too few in-flight|segment too short|contact time not resolved"),
         ("motion_law_misfit", r"does not fit the expected motion|not parabolic|sinusoid fit failed")]


def cat_of_reason(s):
    for c, rx in RULES:
        if re.search(rx, str(s or "")):
            return c
    return "other"


def bad_reasons(rec, phen):
    qs = rec.get("quantities") or {}
    out = []
    for n in PRIMARY[phen]:
        q = qs.get(n) or {}
        if q.get("status") != "ok":
            out.append(str(q.get("reason") or q.get("status") or "missing"))
    return out


def classify(rec, phen):
    rs = bad_reasons(rec, phen)
    cats = {cat_of_reason(r) for r in rs}
    return next((c for c in ORDER if c in cats), None), rs


rows, per = collections.defaultdict(collections.Counter), []
def add(group, task, video, cat, reasons, weight=1.0):
    rows[group][cat] += weight
    per.append(dict(group=group, task=task, video=video, category=cat, reasons=reasons, weight=weight))


def need(name, got, want, tol=1e-6):
    assert abs(got - want) <= tol, f"{name}: got {got}, printed {want}"
    print(f"  check {name}: {got:g} = printed {want:g}")


# ---- the 100-task subset
T100 = sorted(l.strip().rsplit("/", 1)[-1].replace(".json", "") for l in open(f"{PV}/exp/queue/EXP-078_tasks.txt") if l.strip())
assert len(T100) == 100

# VideoCoCo (v1b): 12 no draft + 69 unmeasurable; redo16 tasks use the redo measurements
pt = jl(f"{CK}/EXP-078/v1score/per_task_v1b.jsonl")
m1 = {r["video_id"]: r for f in glob.glob(f"{CK}/EXP-078/v1score/scores/meas_*.jsonl") for r in jl(f)}
m2 = {r["video_id"]: r for f in glob.glob(f"{CK}/EXP-078/v1redo_score/scores/meas_*.jsonl") for r in jl(f)}
n_clip = 0
for r in pt:
    s, t = r["m014_status"], r["task"]
    if s.startswith("draft_fail"):
        add("VideoCoCo", t, None, "no_clip", [s])
    elif s == "unmeasurable":
        rec = (m2 if r.get("redo16") else m1)[t]
        c, rs = classify(rec, r["phenomenon"]); assert c, t
        add("VideoCoCo", t, t, c, rs); n_clip += 1
need("VideoCoCo unmeasurable+no draft", sum(rows["VideoCoCo"].values()), 81)
need("VideoCoCo no draft", rows["VideoCoCo"]["no_clip"], 12)

# PhysAgent P1-b8, main reading rs: 20 no clip + 10 mask rejected + 66 unmeasurable
meas = {}
for f in glob.glob(f"{CK}/EXP-081b/run/measure/m014_rs_*.jsonl") + glob.glob(f"{CK}/EXP-081b/run/measure_incr/m014_rs_*.jsonl"):
    for r in jl(f):
        meas[r["video_id"]] = r
for r in jl(f"{PV}/exp/results/EXP-081b/table/per_task.jsonl"):
    if r["arm"] != "P1-b8":
        continue
    t = r["task"]; vid = f"{t}::seed{r['seed']}::rs"
    if r["kind"] != "ok" and r["m014_rs"] in ("no_video", "crash", None) or r.get("crash_class"):
        add("PhysAgent", t, None, "no_clip", [str(r.get("crash_class") or r["kind"])])
    elif r.get("mask_rejected"):
        add("PhysAgent", t, vid, "mask_rejected", [str(r.get("m014_rs_as_measured"))])
    elif r["m014_rs"] == "unmeasurable":
        c, rs = classify(meas[vid], r["phenomenon"]); assert c, t
        add("PhysAgent", t, vid, c, rs)
need("PhysAgent total", sum(rows["PhysAgent"].values()), 96)
need("PhysAgent no clip", rows["PhysAgent"]["no_clip"], 20)
need("PhysAgent mask rejected", rows["PhysAgent"]["mask_rejected"], 10)

# VideoCoCo's own Blender draft (before its generator): same measurer, a clean synthetic render
dpt = jl(f"{CK}/EXP-078/v1draft/per_task_draft_v1b.jsonl")
dm1 = {r["video_id"]: r for f in glob.glob(f"{CK}/EXP-078/v1draft/scores/meas_*.jsonl") for r in jl(f)}
dm2 = {r["video_id"]: r for f in glob.glob(f"{CK}/EXP-078/v1redo_draft/scores/meas_*.jsonl") for r in jl(f)}
for r in dpt:
    s_, t = r["m014_status"], r["task"]
    if s_ == "unmeasurable":
        rec = dm1.get(t) or dm2.get(t)
        if r.get("redo16") and t in dm2:
            rec = dm2[t]
        c, rs = classify(rec, r["phenomenon"]); assert c, t
        add("VideoCoCo Blender draft", t, t, c, rs)
    elif s_.startswith("draft_fail"):
        add("VideoCoCo Blender draft", t, None, "no_clip", [s_])
need("VideoCoCo draft unmeasurable+no draft", sum(rows["VideoCoCo Blender draft"].values()), 84)

# Agent loops: last = delivered video; first = v01, before the loop can select anything
def state_of(ep_dir):
    return json.load(open(os.path.join(ep_dir, "state.json")))


def loop_row(group, run_dir, tasks, phen_of, printed=None):
    eps = {}
    for d in glob.glob(run_dir + "/episodes/*"):
        st = state_of(d)
        eps[st.get("task_id") or os.path.basename(d).split("-restricted")[0]] = st
    n_first_un = n_first = 0
    first = collections.Counter()
    for t in tasks:
        st = eps[t]; vs = st.get("videos") or {}
        phen = phen_of(t)
        if vs:
            k0 = sorted(vs)[0]
            c0, rs0 = classify(vs[k0].get("measure") or {}, phen); n_first += 1
            if c0:
                n_first_un += 1; first[c0] += 1; add(group + " | first render", t, k0, c0, rs0)
        fin = st.get("final_video_id")
        if not fin or fin not in vs:
            add(group, t, None, "no_clip", ["not delivered"]); continue
        c, rs = classify(vs[fin].get("measure") or {}, phen)
        if c:
            add(group, t, fin, c, rs)
    print(f"  {group}: delivered unmeasurable {sum(rows[group].values()):g} / {len(tasks)}; first render unmeasurable {n_first_un} / {n_first} = {100*n_first_un/max(n_first,1):.1f}% {dict(first)}")
    if printed is not None:
        need(group, sum(rows[group].values()), printed)


def phen_vis(t, split="test"):
    return json.load(open(f"{PV}/data/physspec/v1/hidden/{split}/{t}.json"))["phenomenon"]


loop_row("Ours on HY-OmniWeaving (100)", f"{CK}/EXP-078/e078-v3-pilot10", T100, phen_vis, 4)
sc32 = {r["task_id"]: r for r in jl(f"{CK}/EXP-032/e32-test-restricted-b8/scores.jsonl")}
loop_row("Ours on Wan2.2, same 100 (397B)", f"{CK}/EXP-032/e32-test-restricted-b8", T100, lambda t: sc32[t]["phenomenon"], 1)
T300 = sorted(sc32)
loop_row("Ours on Wan2.2, 300 (397B)", f"{CK}/EXP-032/e32-test-restricted-b8", T300, lambda t: sc32[t]["phenomenon"], 8)

# T2V pool (test split, 4,800 clips) and its VLM / WMReward picks (exact pick probabilities as in make_main_table.py)
m = {r["video_id"]: r for f in glob.glob(sys.argv[1] + "/meas_*.jsonl") for r in jl(f)}
assert len(m) == 4800
clips = collections.defaultdict(list)
for c in jl(f"{PV}/exp/results/EXP-002/test/a1_t2v_clips.jsonl"):
    if c["present"]:
        clips[c["task_id"]].append(c)
assert len(clips) == 300 and all(len(v) == 16 for v in clips.values())
sys.path.insert(0, f"{PV}/paper/tools")
spec = importlib.util.spec_from_file_location("mmt", f"{PV}/paper/tools/make_main_table.py")
MMT = importlib.util.module_from_spec(spec); spec.loader.exec_module(MMT)
for t, cs in clips.items():
    pr = {k: MMT.probs(k, cs) for k in ("vlm", "wmr")}
    for i, c in enumerate(cs):
        if c["measurable"]:
            continue
        k, rs = classify(m[c["video_id"]], c["phenomenon"]); assert k, c["video_id"]
        add("T2V (all samples)", t, c["video_id"], k, rs, 1 / 16)
        rows["T2V + VLM judge"][k] += pr["vlm"][i]
        rows["T2V + WMReward"][k] += pr["wmr"][i]
need("T2V %", 100 * sum(rows["T2V (all samples)"].values()) / 300, 81.5, 0.05)
need("T2V + VLM %", 100 * sum(rows["T2V + VLM judge"].values()) / 300, 77.3, 0.05)
need("T2V + WMReward %", 100 * sum(rows["T2V + WMReward"].values()) / 300, 80.4, 0.05)

# Controlled render, no agent (planner programs x seeds, 16 per task)
mc = {r["video_id"]: r for r in jl(f"{CK}/EXP-002/test/ctl/meas_ctl.jsonl")}
cc = collections.defaultdict(list)
for c in jl(f"{PV}/exp/results/EXP-002/test/a1_ctl_clips.jsonl"):
    if c["present"]:
        cc[c["task_id"]].append(c)
assert len(cc) == 300
for t, cs in cc.items():
    for c in cs:
        if not c["measurable"]:
            k, rs = classify(mc[c["video_id"]], c["phenomenon"]); assert k, c["video_id"]
            add("Controlled render (all samples)", t, c["video_id"], k, rs, 1 / 16)
need("Controlled render %", 100 * sum(rows["Controlled render (all samples)"].values()) / 300, 27.1, 0.05)

# Planner alone, simulation-only (delivered clip, Unmeas. rule of the printed rows: not delivered, or gate pass and some quantity not ok)
def so_row(name, rows_, printed):
    for t, r in rows_.items():
        if not r["delivered"]:
            add(name, t, None, "no_clip", ["not delivered"]); continue
        if not r["gate"]:
            continue
        k, rs = classify(r["measure"], r["phen"])
        if k:
            add(name, t, r["video"], k, rs)
    need(name, sum(rows[name].values()), printed)


rows0 = {}
for r in jl(f"{CK}/EXP-002/test-sim_only/scores.jsonl"):
    d = f"{CK}/EXP-002/test-sim_only/episodes/{r['episode_id']}"
    st = json.load(open(d + "/state.json")); fid = st.get("final_video_id")
    rows0[r["task_id"]] = dict(delivered=bool(r.get("delivered", True)) and bool(fid), gate=bool(r.get("gate_pass")), video=fid, phen=r["phenomenon"], measure=((st.get("videos") or {}).get(fid) or {}).get("measure") or {})
so_row("397B alone", rows0, 57)
for fam, printed in (("astra", 11), ("sol", 9), ("gemini", 17)):
    D7 = f"{CK}/EXP-007g/t300_score/{fam}"
    gm = {x["video_id"]: x for x in jl(D7 + "/gm_pool.jsonl")}
    S = {x["episode_id"]: x for x in jl(D7 + "/scores_rescore.jsonl")}
    rr = {}
    for m in jl(D7 + "/manifest.jsonl"):
        t = m["task"]
        if not m.get("video"):
            rr[t] = dict(delivered=False, gate=False, video=None, phen=sc32[t]["phenomenon"], measure={}); continue
        if m["first_clip"]:
            st = json.load(open(m["episode_dir"] + "/state.json")); me = st["videos"][m["video"]].get("measure") or {}; g = bool(S[m["episode"]].get("gate_pass"))
        else:
            x = gm.get(m["video"]) or {}; me = x.get("measure") or {}; g = bool((x.get("gate") or {}).get("pass"))
        rr[t] = dict(delivered=True, gate=g, video=m["video"], phen=sc32[t]["phenomenon"], measure=me)
    assert len(rr) == 300, (fam, len(rr))
    so_row(f"{fam} alone", rr, printed)

# ---- output
tmp = f"{OUT}/per_clip.jsonl.tmp"
with open(tmp, "w") as f:
    for r in per:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
os.replace(tmp, f"{OUT}/per_clip.jsonl")
print("\nCategory map (label <- measurer reason)")
for c, rx in RULES:
    print(f"  {LABEL[c]} <- {rx}")
print()
for g, ct in rows.items():
    tot = sum(ct.values())
    print(f"{g}: total {tot:.2f}")
    for c in ORDER:
        if ct[c]:
            print(f"    {LABEL[c]}: {ct[c]:.2f}  ({100*ct[c]/tot:.1f}% of its unmeasurable)")
other = collections.Counter(r for p in per if p["category"] == "other" for r in p["reasons"])
print("\n'other' reason strings:", other.most_common(12))
