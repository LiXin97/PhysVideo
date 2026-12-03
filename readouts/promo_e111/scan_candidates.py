#!/usr/bin/env python3
"""Rank the promo's first-segment candidates by the rule fixed in pick_rule.md BEFORE any clip was looked at.
Reads only eligible.jsonl (analysis side, already in the repo); opens no video and writes no video.
usage: python3 -I scan_candidates.py > candidates.txt
"""
import json

PV = __import__("os").environ.get("SRM_REPO_ROOT", "<REPO_ROOT>")
ELIG = PV + "/readouts/readouts/e111/out/eligible.jsonl"
WANT = {"shot1": ("bounce",), "shot2": ("projectile", "collision_projectile")}


def rel_gap(b):
    """|measured - prompt| / |prompt| over the bill's ok rows; the pick key for our own cell."""
    gaps = []
    for q in b:
        p, m = q.get("prompt"), q.get("measured")
        if isinstance(p, (int, float)) and isinstance(m, (int, float)) and p:
            gaps.append(abs(m - p) / abs(p))
    return (max(gaps) if gaps else None), gaps


def t2v_class(meas):
    """Evidence grade for a t2v clip's failure, per pick_rule.md. Returns (grade, label, evidence)."""
    qs = (meas or {}).get("quantities") or {}
    # A: a measured value that breaks physics or departs far from the prompt
    for name, q in qs.items():
        v, st = q.get("value"), q.get("status")
        if st and st != "unmeasurable" and isinstance(v, (int, float)):
            if name == "bounce_height_ratio" and v > 1.0:
                return "A", "bounces higher (energy grows)", "%s = %.3f > 1" % (name, v)
    # B: the measurer says unmeasurable and gives its own reason
    for name, q in qs.items():
        if q.get("status") == "unmeasurable" and q.get("reason"):
            return "B", "our measurer cannot read %s" % name, "%s: %s" % (name, q["reason"])
    if (meas or {}).get("error"):
        return "B", "measurer errored", str(meas["error"])[:60]
    return "C", "needs eyes (no measured violation)", "no quantity breaks physics; judge on the sheet"


rows = [json.loads(l) for l in open(ELIG)]
print("eligible rows: %d (eligible true: %d)" % (len(rows), sum(1 for r in rows if r.get("eligible"))))
for shot, phen in WANT.items():
    cands = [r for r in rows if r["phenomenon"] in phen]
    ranked = []
    for r in cands:
        worst, gaps = rel_gap(r.get("bill") or [])
        allok = all(q.get("status") == "ok" and q.get("self_verdict") == "pass" for q in (r.get("bill") or []))
        ranked.append((worst if worst is not None else 9e9, r, allok, len(gaps)))
    ranked.sort(key=lambda x: x[0])
    print("\n=== %s (phenomenon %s): %d candidates ===" % (shot, "/".join(phen), len(cands)))
    for worst, r, allok, n in ranked:
        g, lab, ev = t2v_class(r.get("t2v_meas"))
        print("  task %-16s ours=%-42s worst_gap=%s bill_rows=%d all_ok=%s | t2v %s: %s | %s"
              % (r["task"], str(r.get("ours_video"))[:42],
                 "n/a" if worst > 1e8 else "%.3f" % worst, n, allok, g, lab, ev[:70]))
