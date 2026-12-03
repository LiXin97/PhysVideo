#!/usr/bin/env python3
"""Research's independent check of the teaser V1i picks (paper/notes/fig_teaser/D/V1i_selection.json, W169).
Everything is re-derived from the primary files; the selection file is only compared against at the end.
Primary: exp/results/EXP-052/readout_052.json (per_task_pass), CK/EXP-052/test3/test3_r1.out (delivered episode, as readout52.py),
exp/results/EXP-052/scores_test3_r1.jsonl (ours), CK/EXP-052/t2v/pool_scores/{meas,gate}_*.jsonl and vlm_scores.jsonl (T2V),
data/physspec/v1/{visible,hidden}/test3. Pass of a T2V clip = readout52.py `cand` (A1.candidates with r4 bill parity)."""
import glob, importlib.util, json, sys

PV = __import__("os").environ.get("SRM_REPO_ROOT", "<REPO_ROOT>")
CK = __import__("os").environ.get("SRM_RUNS_ROOT", "<RUNS_ROOT>")
sys.path.insert(0, f"{PV}")
from srm.consts import PRIMARY  # noqa: E402
from srm.tolerance import within  # noqa: E402
spec = importlib.util.spec_from_file_location("a1", f"{PV}/tools/exp002/sel/a1_pool_readout.py")
A1 = importlib.util.module_from_spec(spec); spec.loader.exec_module(A1)
jl = lambda p: [json.loads(l) for l in open(p) if l.strip()]


def r4(m):
    m = json.loads(json.dumps(m or {}))
    for q in (m.get("quantities") or {}).values():
        if isinstance(q.get("value"), (int, float)):
            q["value"] = float(f"{q['value']:.4g}")
    return m


def cand(t, vid, k, meas, gate):
    ns = type("N", (), dict(data=f"{PV}/data/physspec/v1", k=1, id_fmt=vid, missing="fail"))()
    return A1.candidates(ns, t, {vid: r4(meas.get(vid))}, {vid: gate.get(vid)}, {}, {})[0]


sel = json.load(open(sys.argv[1] if len(sys.argv) > 1 else f"{PV}/paper/notes/fig_teaser/D/V1i_selection.json"))
lu = sel["left_unchanged"]
lu = lu if isinstance(lu, list) else [lu]
items = sel["selected"] + lu
R = json.load(open(f"{PV}/exp/results/EXP-052/readout_052.json"))
ppt = R["per_task_pass"]; idx = {t: i for i, t in enumerate(ppt["order"])}
rows = [json.loads(l) for l in open(f"{CK}/EXP-052/test3/test3_r1.out") if l.startswith('{"task_id"')]
last = {}
for r in rows:
    if r.get("episode_id"):
        last[(r["task_id"], r["arm"])] = r["episode_id"]
sc = {r["episode_id"]: r for r in jl(f"{PV}/exp/results/EXP-052/scores_test3_r1.jsonl")}
T = f"{CK}/EXP-052/t2v/pool_scores"
meas, gate = {}, {}
for f in sorted(glob.glob(f"{T}/meas_*.jsonl")):
    for r in jl(f): meas[r["video_id"]] = r
for f in sorted(glob.glob(f"{T}/gate_*.jsonl")):
    for r in jl(f): gate[r["video_id"]] = r
vlm = {r["video_id"]: r for r in jl(f"{CK}/EXP-052/t2v/vlm_scores.jsonl")}
ev = {r["task"]: r for r in jl(f"{PV}/exp/results/EXP-083/per_clip_m014.jsonl") if r["row"] == "Reconciliation (Unseen)"}
assert len(ev) == 300, len(ev)

bad = 0
def chk(name, a, b, tol=1e-9):
    global bad
    ok = (abs(a - b) <= tol) if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) else a == b
    if not ok:
        bad += 1; print(f"   MISMATCH {name}: mine {a!r} vs file {b!r}")

for it in items:
    t = it["task"]; i = idx[t]
    A, Tm = ppt["A_locked"][i], ppt["T2V_measure"][i]
    vis = json.load(open(f"{PV}/data/physspec/v1/visible/test3/{t}.json")); hid = json.load(open(f"{PV}/data/physspec/v1/hidden/test3/{t}.json"))
    phen = hid["phenomenon"]; tgt = {x["name"]: x["value"] for x in vis["targets"]}
    e = last[(t, "alocked")]; s = sc[e]
    bill = json.load(open(f"{CK}/EXP-052/test3_r1/episodes/{e}/bill.json"))
    cs = [cand(t, f"{t}__t2v{k}", k, meas, gate) for k in range(1, 9)]
    npass = sum(bool(c["pass"]) for c in cs)
    v = {k: (vlm.get(f"{t}__t2v{k}") or {}) for k in range(1, 9)}
    sc8 = {k: (None if x.get("error") else x.get("vlm_score")) for k, x in v.items()}
    top = max(x for x in sc8.values() if x is not None)
    tied = [k for k, x in sc8.items() if x == top]
    pick = tied[0]; vid = f"{t}__t2v{pick}"
    pc = cs[pick - 1]
    print(f"{t} {phen}: A_locked {A} T2V_measure {Tm} | all-8 passes {npass} | VLM top {top} tied {tied} pick k{pick} pass {bool(pc['pass'])} gate {bool((gate.get(vid) or {}).get('pass'))} | ours {e} pass {s['pass']} gate {s['gate_pass']} calls {s['calls_used']} video {bill['final']['video_id']}")
    print(f"   reason/gate fields of pick: {str({k: (meas[vid].get(k)) for k in ('status','reason','error') if k in meas[vid]})[:200]}")
    chk("A_locked", A, it.get("A_locked", 1) if t != "P3-test3-0038" else it.get("A_locked", A)); chk("T2V_measure", Tm, it.get("T2V_measure", 0) if t != "P3-test3-0038" else it.get("T2V_measure", Tm))
    r83 = ev[t]
    print(f"   Verified (EXP-083 Reconciliation (Unseen)): pass_e {r83['pass_e']} cat {r83['category']} m014 {r83['m014_pass']} gate {r83['gate']} video {r83['video']}")
    if "verified" in it:
        chk("verified", bool(r83["pass_e"]), it["verified"]); chk("verified_category", r83["category"], it.get("verified_category"))
    if "prompt" in it:
        chk("prompt", vis.get("text") or vis.get("prompt"), it["prompt"])
    chk("t2v_clip", vid, it["t2v_clip"]); chk("vlm_score", top, it["vlm_score"])
    chk("vlm_tied", [f"t2v{k}" for k in tied], it["vlm_tied"]); chk("first_on_tie", len(tied) > 1, it["first_on_tie"])
    chk("ours_clip", bill["final"]["video_id"], it["ours_clip"]); chk("ours_pass", bool(s["pass"]), it["ours_pass"]); chk("ours_gate", bool(s["gate_pass"]), it["ours_gate"]); chk("ours_calls", s["calls_used"], it["ours_calls"])
    for name in PRIMARY[phen]:
        q = (meas[vid].get("quantities") or {}).get(name) or {}
        pq = s["per_quantity"][name]
        f = it["q"][name]
        print(f"   {name}: target {tgt.get(name)} hidden {hid['key_quantities'][name]:.4g} | ours {pq['measured']} status {pq['status']} within {pq['within']} | t2v value {q.get('value')} status {q.get('status')} reason {str(q.get('reason'))[:70]}")
        chk(f"{name}.target", tgt.get(name), f["target"]); chk(f"{name}.ours", pq["measured"], f["ours"]); chk(f"{name}.ours_within", bool(pq["within"]), f["ours_within"])
        chk(f"{name}.t2v_status", q.get("status"), f["t2v_status"])
        if f.get("t2v") is not None:
            chk(f"{name}.t2v", q.get("value"), f["t2v"])
        if q.get("status") == "ok":
            print(f"   {name}: t2v within tolerance of hidden? {within(name, q.get('value'), hid['key_quantities'][name])}")
print("MISMATCHES", bad, "over", len(items), "tasks")
