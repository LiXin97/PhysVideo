#!/usr/bin/env python3
"""[ 11-05: main_full.tex gained a StrictCell column after All, so Unmeas./Calls/Indep. are cells[10]/[11]/[12]; sim-only now has no lost picks (D-424 re-render)]
EXP-062 follow-up (D-299: strict column of the supplementary full table, all rows): the Opus rows of paper/tables/main_full.tex under strict tolerance.
Thin script on strict_rows.py (imported unchanged): same strict rule (primary half-widths halved), same bootstrap (task-paired, 10,000 draws, seed 0), same
conventions (unmeasured / lost / not delivered = fail, 300 tasks; m-ind 240 single-event tasks, lost clips = fail).

Rows found in main_full.tex (grep Opus): (1) 'Claude Code + Opus 5.5 | measurement' (locked), (2) '\\quad simulation only | VLM on sim. render' (Opus, cannot see the video).
No other Opus variant or budget is in the table (the 'GPT-6.1 planner' rows were dropped, not Opus).
Sources:
  locked   per-task episode ids: exp/results/EXP-007g/opus_locked_row.json per_task; per-quantity values: CK/EXP-007g/e7g-locked*/scores.jsonl (scorer rows, m0.1.4/g0.1).
  simonly  exp/results/EXP-007g/opus_simonly_row.json per_task 'pq' (measured, status, ref per quantity; delivered, gate) for the 295 tasks with a measurable pick;
           5 picked clips lost with their nodes (lost_tasks) have no values: counted as fail (the table's 239/300).
 m-ind CK/EXP-007g/mind_opus/mind_opus{locked,simonly}.jsonl (m-ind-v1.1); pass = delivered AND the stored gate AND all primaries ok and inside; no record = fail.
The ORIGINAL numbers (All, six per-event columns, Indep.) are recomputed from the same values and compared cell by cell with main_full.tex; a row with any
mismatch gets no strict number.
usage: python3 -I tools/exp062/strict_rows_opus.py [--out exp/results/EXP-062/strict_rows_opus.json]
"""
import argparse
import collections
import glob
import json
import os
import re
import sys

sys.dont_write_bytecode = True
import numpy as np  # noqa: E402

PV = os.environ.get("SRM_REPO_ROOT", "<REPO_ROOT>")
import importlib.util  # noqa: E402
_sp = importlib.util.spec_from_file_location("sr", f"{PV}/tools/exp062/strict_rows.py")
SR = importlib.util.module_from_spec(_sp)
_sp.loader.exec_module(SR)
A1, CK, COLS, ALL300, KEEP240 = SR.A1, SR.CK, SR.COLS, SR.ALL300, SR.KEEP240
M7 = f"{CK}/EXP-007g"


def printed_opus():
    out = {}
    for ln in open(f"{PV}/paper/tables/main_full.tex"):
        s = ln.strip()
        if s.startswith("Claude Code + Opus 5.5") or s.startswith(r"\quad simulation only"):
            cells = [c.strip() for c in s[:-2].split("&")]
            out["opus_locked" if s.startswith("Claude") else "opus_simonly"] = cells
    return out


def locked_scores():
    L = json.load(open(f"{PV}/exp/results/EXP-007g/opus_locked_row.json"))["per_task"]
    S = {}
    for f in glob.glob(f"{M7}/e7g-locked*/scores.jsonl"):
        if "smoke" in f:
            continue
        for l in open(f):
            if l.strip():
                r = json.loads(l); S[r["episode_id"]] = r
    return [S[L[t]["episode"]] for t in ALL300], L


def simonly_scores():
    d = json.load(open(f"{PV}/exp/results/EXP-007g/opus_simonly_row.json"))
    P, lost = d["per_task"], d["lost_tasks"]
    rows = []
    for t in ALL300:
        if t in P:
            p = P[t]
            rows.append({"task_id": t, "delivered": bool(p["delivered"]), "gate_pass": bool(p["gate"]), "per_quantity": p["pq"], "pass": bool(p["pass"]),
                         "calls_used": p["calls"]})
        else:
            assert t in lost, t
            rows.append({"task_id": t, "delivered": False, "gate_pass": False, "per_quantity": None, "pass": False, "calls_used": 0})
    return rows, lost


def mind_recs(arm):
    out = {}
    for r in SR.jl(f"{M7}/mind_opus/mind_opus{arm}.jsonl"):
        out[r["task_id"]] = {"quantities": (r.get("mind") or {}).get("quantities") or {}, "error": (r.get("mind") or {}).get("error")}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=f"{PV}/exp/results/EXP-062/strict_rows_opus.json")
    a = ap.parse_args()
    printed = printed_opus()
    assert set(printed) == {"opus_locked", "opus_simonly"}, printed.keys()
    idx300, idx240 = A1.boot_idx(300), A1.boot_idx(240)
    specs = {"opus_locked": (locked_scores()[0], mind_recs("locked"), []), }
    ss, lost_s = simonly_scores()
    specs["opus_simonly"] = (ss, mind_recs("simonly"), lost_s)
    rows, per_task = {}, {}
    for name, (sc, mrec, lost) in specs.items():
        r = SR.agent_row(sc, mrec, [])
        cells = printed[name]
        o = np.asarray(r["orig"], float); s = np.asarray(r["strict"], float)
        pp = {p: float(np.mean([v for v, q in zip(r["orig"], r["phen"]) if q == p])) for p in COLS}
        pp_s = {p: round(float(np.mean([v for v, q in zip(r["strict"], r["phen"]) if q == p])), 6) for p in COLS}
        cmp = {"per_event_recomputed": [SR.pct(pp[p]) for p in COLS], "per_event_printed": cells[2:8], "all_recomputed": SR.pct(float(o.mean())), "all_printed": cells[8]}
        mo, ms = np.asarray(r["mind"]["orig"], float), np.asarray(r["mind"]["strict"], float)
        cmp["indep_recomputed"] = SR.pct(float(mo.mean())); cmp["indep_printed"] = cells[12]
        calls = float(np.mean([x.get("calls_used") or 0 for x in sc if x["task_id"] not in lost]))   # table: rule c (lost tasks left out of the calls mean)
        n_unm = sum(1 for x in sc if x["delivered"] and x["gate_pass"] and (not x.get("per_quantity") or any(q["status"] != "ok" for q in x["per_quantity"].values())))
        n_nd = sum(1 for x in sc if not x["delivered"])
        cmp["unmeas_recomputed"] = SR.pct((n_unm + n_nd) / 300) if name == "opus_locked" else SR.pct(n_unm / 300)
        cmp["unmeas_printed"] = cells[9]; cmp["calls_recomputed_excluding_lost"] = round(calls, 3); cmp["calls_printed"] = cells[10]
        stored_ok = bool(np.array_equal(np.asarray([float(bool(x.get("pass"))) for x in sc]), o))
        gating = (cmp["per_event_recomputed"] == cmp["per_event_printed"] and cmp["all_recomputed"] == cmp["all_printed"] and cmp["indep_recomputed"] == cmp["indep_printed"]
                  and stored_ok)
        ent = {"table_row": cells[0] + " | " + cells[1], "original_matches_main_full": gating, "stored_pass_equals_recomputed": stored_ok, "comparison": cmp,
               "n_tasks": 300, "n_not_delivered_or_lost": n_nd, "n_delivered_unmeasurable_gate_ok": n_unm,
               "lost_tasks_counted_fail": lost, "mind_n": 240, "mind_lost_or_no_record_counted_fail": int(sum(1 for t in KEEP240 if mrec.get(t) is None))}
        if gating:
            ent.update(strict_pass=float(s.mean()), strict_pass_pct=SR.pct(float(s.mean())), strict_ci95=A1.ci(s, idx300), original_pass=float(o.mean()), strict_per_event=pp_s,
                       mind={"original": float(mo.mean()), "strict": float(ms.mean()), "strict_pct": SR.pct(float(ms.mean())), "strict_ci95": A1.ci(ms, idx240), "n": 240})
            per_task[name] = {"strict": s, "original": o, "mind_strict": ms, "mind_original": mo}
        else:
            ent["strict_pass"] = None
            ent["note"] = "NOT REPORTED: original numbers do not match main_full.tex cell by cell (see comparison)"
        rows[name] = ent

    # contrasts (report only): both sides must exist; recon_locked / sim_only from per_task_strict.json (strict_rows.py output)
    pts = json.load(open(f"{PV}/exp/results/EXP-062/per_task_strict.json"))
    ext = {"recon_locked": pts["recon_locked"], "sim_only": pts["sim_only"]}
    def get(n):
        if n in per_task:
            return per_task[n]["strict"], per_task[n]["original"], per_task[n]["mind_strict"], per_task[n]["mind_original"]
        e = ext[n]
        return np.asarray(e["strict"]), np.asarray(e["original"]), np.asarray(e["mind_fail240_strict"]), np.asarray(e["mind_fail240_original"])
    contrasts = {}
    for x, y in (("opus_locked", "recon_locked"), ("opus_locked", "opus_simonly"), ("opus_simonly", "recon_locked"), ("opus_simonly", "sim_only")):
        if (x in per_task or x in ext) and (y in per_task or y in ext):
            xs, xo, xm, xmo = get(x); ys, yo, ym, ymo = get(y)
            contrasts[f"{x}_minus_{y}"] = {
                "strict_300": {"mean": round(float((xs - ys).mean()), 6), "ci95": A1.ci(xs - ys, idx300)},
                "original_300": {"mean": round(float((xo - yo).mean()), 6), "ci95": A1.ci(xo - yo, idx300)},
                "mind_strict_240_lost_as_fail": {"mean": round(float((xm - ym).mean()), 6), "ci95": A1.ci(xm - ym, idx240)},
                "mind_original_240_lost_as_fail": {"mean": round(float((xmo - ymo).mean()), 6), "ci95": A1.ci(xmo - ymo, idx240)}}
        else:
            contrasts[f"{x}_minus_{y}"] = "not computed: one side missing"
    res = {"spec": "exp/queue/EXP-062.md + D-299 (strict column for all rows of the supplementary full table)", "strict_factor": 0.5, "measure_version": "m0.1.4", "gate_version": "g0.1",
           "ruler_mind": "m-ind-v1.1 <RUN_COMMIT>", "bootstrap": "task-paired, 10,000 draws, seed 0 (A1.boot_idx), 2.5/97.5 percentiles",
           "rows_in_main_full_tex": ["Claude Code + Opus 5.5 | measurement", "simulation only | VLM on sim. render (Opus)"],
           "other_opus_rows": "none in main_full.tex or the files it cites (EXP-007g opus_locked_row / opus_simonly_row / opus_mind_row)",
           "rows": rows, "contrasts": contrasts, "contrasts_note": "all with lost / undelivered counted as fail on 300 (m-ind 240); the 27B contrast needs the 057 rows (not present)"}
    json.dump(res, open(a.out + ".tmp", "w"), indent=1, ensure_ascii=False, sort_keys=True, default=float)
    os.replace(a.out + ".tmp", a.out)
    for n, e in rows.items():
        print(n, "match", e["original_matches_main_full"], e["comparison"], "strict", e.get("strict_pass_pct"), e.get("strict_ci95"), "mind", (e.get("mind") or {}).get("strict_pct"))
    print(json.dumps(contrasts))


if __name__ == "__main__":
    main()
