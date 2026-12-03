"""Independent scorer (PLAN §1.6, §2.3, §2.5). A separate process: reads finished episodes' physics bills and the
HIDDEN references, writes scores.jsonl. No agent-side code imports this module (enforced by a test of the agent
code, which is not part of this package), and scores never go back into bills or agent context.

  pass  = every primary quantity's measured value within tolerance of the hidden reference
          AND gate pass AND measurement status ok (unmeasurable counts as fail, PROTOCOL §0.7)
  score = max over primaries of the scaled error e_rel (r: |m - ref| / 0.06 * 0.10); inf when not measurable

usage: python -m srm.scorer --run_dir <root>/<EXP>/<run_id> --data data/physspec/v1 [--out scores.jsonl]
Already-scored episodes in --out are skipped (append-only).
"""
import argparse
import glob
import json
import math
import os

from .consts import PRIMARY
from .tolerance import scaled_err, within


def hidden_ref(data, task_id):
    split = task_id.split("-")[1]
    h = json.load(open(os.path.join(data, "hidden", split, task_id + ".json")))
    return h


def score_bill(bill, ref):
    phen = ref["phenomenon"]
    kq = ref["key_quantities"]
    meas = {q["name"]: q for q in bill.get("quantities", [])}
    gate_ok = bool((bill.get("gate") or {}).get("pass"))
    per, errs, ok_all = {}, [], True
    for q in PRIMARY[phen]:
        m = meas.get(q, {})
        val = m.get("measured") if m.get("status") == "ok" else None
        e = scaled_err(q, val, kq[q])
        w = within(q, val, kq[q])
        per[q] = {"measured": m.get("measured"), "ref": kq[q], "status": m.get("status", "missing"), "e_rel": e,
                  "within": w}
        errs.append(e)
        ok_all = ok_all and w and m.get("status") == "ok"
    delivered = bill.get("final") is not None
    passed = bool(delivered and ok_all and gate_ok)
    score = max(errs) if errs and delivered else float("inf")
    return {"task_id": bill["task_id"], "episode_id": bill["episode_id"], "arm": bill["arm"], "budget": bill["budget"],
            "calls_used": bill["calls_used"], "pass": passed, "score": score if math.isfinite(score) else None,
            "gate_pass": gate_ok, "delivered": delivered, "per_quantity": {k: {**v, "e_rel": v["e_rel"] if math.isfinite(
                v["e_rel"]) else None} for k, v in per.items()},
            "measure_version": bill.get("measure_version"), "gate_version": bill.get("gate_version"),
            "gpu_s": bill.get("gpu_s"), "split": ref.get("split"), "phenomenon": phen}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--data", required=True, help="data/physspec/v1 (reads hidden/)")
    ap.add_argument("--out", default=None, help="default <run_dir>/scores.jsonl")
    a = ap.parse_args(argv)
    out = a.out or os.path.join(a.run_dir, "scores.jsonl")
    done = set()
    if os.path.exists(out):
        done = {json.loads(l)["episode_id"] for l in open(out) if l.strip()}
    rows = []
    for bp in sorted(glob.glob(os.path.join(a.run_dir, "episodes", "*", "bill.json"))):
        bill = json.load(open(bp))
        if bill["episode_id"] in done:
            continue
        rows.append(score_bill(bill, hidden_ref(a.data, bill["task_id"])))
    with open(out, "a") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    n_pass = sum(r["pass"] for r in rows)
    print(json.dumps({"scored": len(rows), "passed": n_pass, "out": out}))
    return rows


if __name__ == "__main__":
    main()
