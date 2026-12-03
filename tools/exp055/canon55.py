"""EXP-055 canonical episodes (10-28): one episode per (task, arm) for the 650 planned tasks, from the main run f1, replaced by the rerun f2 (state_rr1) for the
tasks listed in rerun1_tasks (both arms voided and rerun, original records kept; 10-28), plus the extra-seed runs f1-r1 / f1-r2 (50-task subset).
Status per (task, arm): ok | lost_clip | infra | nodeliv | none  (inventory55.inventory) ; a task whose pre-repair has no scene is 'prefail' (both arms count as failed, stays in the denominator)."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import inventory55 as I  # noqa: E402
E = I.E


def tasks_650():
    return [os.path.basename(l.strip())[:-5] for l in open(f"{E}/order_650.txt") if l.strip()]


def canon_main(have=None):
    have = have if have is not None else I.clips_in_tars()
    inv1 = I.inventory("f1", f"{E}/state/rows_f1.jsonl", have)
    rr = set()
    for f in ("rerun1_armsonly_tasks.txt", "rerun1_full_tasks.txt"):
        rr |= {os.path.basename(l.strip())[:-5] for l in open(f"{E}/{f}") if l.strip()}
    inv2 = I.inventory("f2", f"{E}/state_rr1/rows_f2.jsonl", have) if os.path.exists(f"{E}/state_rr1/rows_f2.jsonl") else {}
    out = {}
    for t in tasks_650():
        pre = json.load(open(f"{E}/state/pre/{t}.pre.json")) if os.path.exists(f"{E}/state/pre/{t}.pre.json") else None
        for arm in I.ARMS:
            k = f"{t}|{arm}"
            if t in rr:
                r = dict(inv2.get(k, {"task_id": t, "arm": arm, "status": "pending"})); r["run"] = "f2"
                if r.get("status") not in ("ok", "nodeliv"):
                    r["status"] = r.get("status") if r.get("status") != "none" else "pending"
            elif pre is not None and pre.get("scene") is None and k not in inv1:
                r = {"task_id": t, "arm": arm, "status": "prefail", "run": "f1"}
            else:
                r = dict(inv1.get(k, {"task_id": t, "arm": arm, "status": "none"})); r["run"] = "f1"
            r["pre_j"] = (pre or {}).get("j") if pre else None
            r["pre_s1"] = bool((pre or {}).get("s1"))
            out[k] = r
    return out, rr


def canon_extra(have=None):
    have = have if have is not None else I.clips_in_tars()
    return {run: I.inventory(run, f"{E}/state/rows_{run}.jsonl", have) for run in ("f1-r1", "f1-r2")}
