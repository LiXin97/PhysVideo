import collections, glob, json, os, sys
PV = os.environ.get("SRM_REPO_ROOT", "<REPO_ROOT>")
CK = os.environ.get("SRM_RUNS_ROOT", "<RUNS_ROOT>")
OUTD = f"{PV}/readouts/tab4_floor_ceiling/rows"
sys.path.insert(0, PV + "")
from srm.consts import PRIMARY
from srm.tolerance import within
jl = lambda p: [json.loads(l) for l in open(p) if l.strip()]
C = collections.Counter
_H = {}
def HID(t):
    if t not in _H:
        _H[t] = json.load(open(f"{PV}/data/physspec/v1/hidden/{t.split('-')[1]}/{t}.json"))
    return _H[t]
def pq(t, q, key="value"):
    h = HID(t); q = q or {}
    return {n: {"measured": (q.get(n) or {}).get(key), "status": (q.get(n) or {}).get("status") or "missing", "ref": h["key_quantities"][n]} for n in PRIMARY[h["phenomenon"]]}
def rejudge(r):
    return bool(r["delivered"] and r["gate_pass"] and all(v["status"] == "ok" for v in r["per_quantity"].values()) and all(within(q, v["measured"], v["ref"]) for q, v in r["per_quantity"].items()))
def derived(r):
    if not r["delivered"]: return "no_clip"
    if not all(v["status"] == "ok" for v in r["per_quantity"].values()): return "unmeasurable"
    if not r["gate_pass"]: return "gate_fail"
    return "pass" if rejudge(r) else "measure_fail"
def rec(t, clip_id, delivered, gate_pass, per_q, pass_rec, src, status_src=None, ve=None, vw=None, weight=1.0):
    return dict(task_id=t, weight=weight, clip_id=clip_id, delivered=bool(delivered), gate_pass=gate_pass, per_quantity=per_q, pass_recorded=pass_rec,
                verified_e=ve, verified_e_why=vw, src=src, status_src=status_src)
def write(key, st, recs):
    p = f"{OUTD}/{key}__{st}.jsonl"
    with open(p + ".tmp", "w") as f:
        for r in recs: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(p + ".tmp", p)
    return p
def report(key, st, recs, unmeas_fn=None):
    mis = [r["task_id"] for r in recs if rejudge(r) != r["pass_recorded"]]
    p = write(key, st, recs)
    un = sum(unmeas_fn(r) for r in recs) if unmeas_fn else None
    print(f"{key}__{st}: n={len(recs)} tasks={len({r['task_id'] for r in recs})} pass_recorded={sum(bool(r['pass_recorded']) for r in recs)} rejudge_x1={sum(rejudge(r) for r in recs)} mismatch={len(mis)} {mis[:5]} unmeas={un} derived={dict(C(derived(r) for r in recs))} src_status={dict(C(r['status_src'] for r in recs))}")
    return p
