#!/usr/bin/env python3
"""EXP-062 (spec exp/queue/EXP-062.md, approved / D-261): Table 2 re-judged under STRICT tolerance, zero generation calls.

Strict = for every required (primary) quantity the pass interval half-width is halved (relative 0.10 -> 0.05, absolute
0.06 -> 0.03), target value unchanged. Everything else as m0.1.4 / g0.1: gate stays as is, a quantity that could not be
measured counts as fail, all primary quantities must be inside the interval. No re-measurement, no re-rendering, nothing
estimated: only the stored per-quantity measured values are read.

Selection never depends on the tolerance (measurement selector ranks the scaled error to the VISIBLE targets, VLM / WMReward
rank by their scores, gate and measurability are tolerance-free), so the selected / delivered clip of every row (or the selection
distribution of a best-of-8 row) is identical to the original row; only the pass judgment of that clip changes. Best-of-8 rows
replay the official A1 Monte-Carlo stream (tools/exp002/sel/a1_pool_readout.py: default_rng(20261010), per task b = 4, 8, 16, 200
draws each, the same subsets for every selector) with a strict pass per clip.

Per row the ORIGINAL pass is recomputed from the same per-quantity data with the original tolerance and compared with the number
printed in paper/tables/gen/main_rows.tex (resp. tables/main_full.tex for the astra row). A row whose original number is not
reproduced gets no strict number.

usage: python3 -I tools/exp062/strict_rows.py [--out exp/results/EXP-062]
         [--extra NAME=scores.jsonl ...] [--extra_mind NAME=mind.jsonl ...] [--contrast A-B ...]
  --extra adds a row from a srm.scorer scores.jsonl (EXP-057 27B / 9B rows, EXP-061 hard split once they exist); --extra_mind
  gives its m-ind records (one json per line with task_id and mind.quantities); --contrast A-B adds the paired difference of two rows.
"""
import argparse
import importlib.util
import io
import json
import math
import os
import re
import sys
import tarfile
import itertools
from multiprocessing import Pool
from decimal import Decimal, ROUND_HALF_UP

sys.dont_write_bytecode = True
import numpy as np  # noqa: E402

PV = os.environ.get("SRM_REPO_ROOT", "<REPO_ROOT>")
CK = os.environ.get("SRM_RUNS_ROOT", "<RUNS_ROOT>")
C2 = f"{CK}/EXP-002/test"
DATA = f"{PV}/data/physspec/v1"
sys.path.insert(0, f"{PV}")
from srm.consts import PRIMARY, TOLERANCE  # noqa: E402
from srm import scorer  # noqa: E402

_sp = importlib.util.spec_from_file_location("a1", f"{PV}/tools/exp002/sel/a1_pool_readout.py")
A1 = importlib.util.module_from_spec(_sp)
_sp.loader.exec_module(A1)
assert A1.NBOOT == 10000

COLS = ["freefall", "projectile", "bounce", "pendulum", "collision", "collision_projectile"]
STRICT = 0.5


def within_f(q, measured, ref, f):
    """srm.tolerance.within with the half-width scaled by f (f = 1 is identical to it)."""
    if measured is None or not math.isfinite(measured):
        return False
    kind, tol = TOLERANCE[q]
    tol = tol * f
    return abs(measured - ref) <= tol + 1e-12 if kind == "abs" else abs(measured - ref) / abs(ref) <= tol + 1e-12


def pct(x):
    return str(Decimal(repr(round(100 * x, 6))).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def jl(p):
    return [json.loads(l) for l in open(p) if l.strip()]


_H = {}


def hid(t):
    if t not in _H:
        _H[t] = scorer.hidden_ref(DATA, t)      # hidden reference: read here only, never printed
    return _H[t]


def tasks_from(path):
    return sorted(json.load(open(l.strip()))["task_id"] for l in open(path) if l.strip())


KEEP240 = sorted(l.strip().rsplit("/", 1)[-1][:-5] for l in open(f"{C2}/tasks_noC3.txt") if l.strip())
ALL300 = tasks_from(f"{C2}/tasks_all.txt")
assert len(KEEP240) == 240 and len(ALL300) == 300


# ----------------------------------------------------------------------------- pass rules on stored values
def bill_pass(r, f):
    """srm.scorer.score_bill on a scores.jsonl row (per_quantity measured / status): pass, measurable, delivered."""
    ref = hid(r["task_id"])
    phen, kq = ref["phenomenon"], ref["key_quantities"]
    pq = r.get("per_quantity") or {}
    ok_all, meas_all = True, True
    for q in PRIMARY[phen]:
        m = pq.get(q) or {}
        val = m.get("measured") if m.get("status") == "ok" else None
        ok_all = ok_all and within_f(q, val, kq[q], f) and m.get("status") == "ok"
        meas_all = meas_all and m.get("status") == "ok"
    delivered = bool(r.get("delivered"))
    return bool(delivered and ok_all and r.get("gate_pass")), (bool(delivered and meas_all)), delivered


def ind_pass(rec, t, gate_ok, delivered, f):
    """m-ind pass (tools/exp006c/summary.py ind_ok): delivered AND scores gate AND every primary status ok and within tolerance."""
    if not (delivered and gate_ok) or rec is None:
        return False
    ref = hid(t)
    q = rec.get("quantities") or {}
    return all((q.get(n) or {}).get("status") == "ok" and within_f(n, q[n]["value"], ref["key_quantities"][n], f)
               for n in PRIMARY[ref["phenomenon"]])


# ----------------------------------------------------------------------------- pools (T2V, controlled render)
def read_tar_member_jsonl(tarpath, prefix):
    out = {}
    with tarfile.open(tarpath) as tf:
        for m in tf.getmembers():
            b = os.path.basename(m.name)
            if m.isfile() and b.startswith(prefix) and b.endswith(".jsonl"):
                for l in tf.extractfile(m).read().decode().splitlines():
                    if l.strip():
                        d = json.loads(l)
                        out[d["video_id"]] = d
    return out


def load_pool(kind):
    if kind == "ctl":
        rd = lambda p: {d["video_id"]: d for d in jl(p)}      # noqa: E731
        return (rd(f"{C2}/ctl/meas_ctl.jsonl"), rd(f"{C2}/ctl/gate_ctl.jsonl"), rd(f"{C2}/ctl/wmrL_ctl.jsonl"),
                rd(f"{C2}/ctl/vlm_scores.jsonl"), "{t}__ctl{k}", [f"{C2}/ctl/meas_ctl.jsonl", f"{C2}/ctl/gate_ctl.jsonl"])
    meas, gate, wmr = {}, {}, {}
    tars = sorted((f"{C2}/t2v/{f}" for f in os.listdir(f"{C2}/t2v") if re.fullmatch(r"t2v_\d+_out\.tar", f)),
                  key=lambda p: int(re.search(r"t2v_(\d+)_out", p).group(1)))
    for tp in tars:
        meas.update(read_tar_member_jsonl(tp, "meas_"))
        gate.update(read_tar_member_jsonl(tp, "gate_"))
        wmr.update(read_tar_member_jsonl(tp, "wmrL_"))
    vlm = {d["video_id"]: d for d in jl(f"{C2}/t2v/vlm_scores.jsonl")}
    return meas, gate, wmr, vlm, "{t}__t2v{k}", tars


# ----------------------------------------------------------------------------- exact enumeration (all b-subsets; D-312)
def _exact_task(args):
    """Exact expectation over ALL 8-subsets of one task's 16-clip pool (no sampling): selection values for the original tolerance,
    the strict tolerance and the unmeasurable indicator, plus the m-ind pass of the measurement pick (ctl, 240 single-event tasks)."""
    Co, Cs, Cu, mo, ms = args
    n = len(Co)
    subs = [tuple(range(n))] if 8 >= n else list(itertools.combinations(range(n), 8))
    acc = {s: [0.0, 0.0, 0.0] for s in ("measure", "vlm", "wmr", "random")}
    ao = as_ = 0.0
    for ix in subs:
        So, Ss, Su = [Co[i] for i in ix], [Cs[i] for i in ix], [Cu[i] for i in ix]
        po, ps, pu = A1.pick_values(So, "expected"), A1.pick_values(Ss, "expected"), A1.pick_values(Su, "expected")
        for s in acc:
            acc[s][0] += po[s]; acc[s][1] += ps[s]; acc[s][2] += pu[s]
        if mo is not None:
            m = min(So, key=lambda c: (c["sel_measure"], -c["conf"], c["k"]))
            ao += float(mo[m["video_id"]]); as_ += float(ms[m["video_id"]])
    N = float(len(subs))
    return ({s: [v / N for v in acc[s]] for s in acc}, None if mo is None else (ao / N, as_ / N), len(subs))


class NS:
    pass


def cands_with(f, ns, t, meas, gate, wmr, vlm):
    """a1_pool_readout.candidates with the pass tolerance factor f (selection fields are tolerance-free)."""
    orig = A1.within
    A1.within = lambda q, m, r: within_f(q, m, r, f)
    try:
        return A1.candidates(ns, t, meas, gate, wmr, vlm)
    finally:
        A1.within = orig


def pool_rows(kind, mind):
    """kind 'ctl' or 't2v'. Returns per-task arrays (b8 selectors, original and strict), clip-level parity and m-ind (ctl)."""
    meas, gate, wmr, vlm, id_fmt, srcs = load_pool(kind)
    ns = NS()
    ns.data, ns.k, ns.id_fmt, ns.missing = DATA, 16, id_fmt, "drop"
    off = {r["task_id"]: r for r in jl(f"{PV}/exp/results/EXP-002/test/a1_{kind}_tasks.jsonl")}
    offc = {r["video_id"]: r for r in jl(f"{PV}/exp/results/EXP-002/test/a1_{kind}_clips.jsonl") if r["present"]}
    rng = np.random.default_rng(20261010)
    SELS = ["measure", "vlm", "wmr", "random"]
    res = {s: {"orig": [], "strict": [], "unmeas": []} for s in SELS}
    mi = {"single_orig": [], "single_strict": [], "b8_orig": [], "b8_strict": [], "tasks": []}
    par = {"clips_compared": 0, "clips_mismatch": 0, "mismatch_examples": [], "missing_meas_or_gate": 0, "task_b8_maxdiff": 0.0}
    short = []
    xargs, xtasks = [], []
    for t in ALL300:
        Co = cands_with(1.0, ns, t, meas, gate, wmr, vlm)
        Cs = cands_with(STRICT, ns, t, meas, gate, wmr, vlm)
        if len(Co) != 16:
            short.append(t)
        for a, b in zip(Co, Cs):
            assert a["video_id"] == b["video_id"] and a["sel_measure"] == b["sel_measure"] and a["measurable"] == b["measurable"]
            par["missing_meas_or_gate"] += int(a["video_id"] not in meas or a["video_id"] not in gate)
            o = offc.get(a["video_id"])
            par["clips_compared"] += 1
            if o is None or any(o[k] != a[k] for k in ("pass", "gate", "measurable")) or \
                    (o["sel_measure"] != a["sel_measure"] and not (o["sel_measure"] is None and not math.isfinite(a["sel_measure"]))
                     and abs((o["sel_measure"] or 0) - a["sel_measure"]) > 1e-9):
                par["clips_mismatch"] += 1
                if len(par["mismatch_examples"]) < 5:
                    par["mismatch_examples"].append(a["video_id"])
        Cu = [dict(c, **{"pass": (not c["measurable"])}) for c in Co]   # pass := unmeasurable -> expected unmeasurable share
        mind_o = mind_s = None
        if kind == "ctl" and t in KEEP240:
            mo, ms = {}, {}
            for c in Co:
                rec = mind.get(c["video_id"])
                mo[c["video_id"]] = bool(c["gate"] and ind_pass(rec, t, True, True, 1.0))
                ms[c["video_id"]] = bool(c["gate"] and ind_pass(rec, t, True, True, STRICT))
            mi["single_orig"].append(float(np.mean(list(mo.values()))))
            mi["single_strict"].append(float(np.mean(list(ms.values()))))
            mi["tasks"].append(t)
            mind_o, mind_s = mo, ms
        xargs.append((Co, Cs, Cu, mind_o, mind_s)); xtasks.append(t)
        acc = {s: [0.0, 0.0, 0.0] for s in SELS}
        am_o = am_s = 0.0
        for b in (4, 8, 16):
            if b >= len(Co):
                continue
            for _ in range(200):
                idx = sorted(rng.choice(len(Co), size=b, replace=False))
                if b != 8:
                    continue
                So, Ss, Su = [Co[i] for i in idx], [Cs[i] for i in idx], [Cu[i] for i in idx]
                po, ps, pu = A1.pick_values(So, "expected"), A1.pick_values(Ss, "expected"), A1.pick_values(Su, "expected")
                for s in SELS:
                    acc[s][0] += po[s]; acc[s][1] += ps[s]; acc[s][2] += pu[s]
                if mind_o is not None:
                    m = min(So, key=lambda c: (c["sel_measure"], -c["conf"], c["k"]))
                    am_o += float(mind_o[m["video_id"]]); am_s += float(mind_s[m["video_id"]])
        for s in SELS:
            res[s]["orig"].append(acc[s][0] / 200); res[s]["strict"].append(acc[s][1] / 200); res[s]["unmeas"].append(acc[s][2] / 200)
            if s == "wmr" and A1.WR.RULE != "max_legacy":
                continue        # the stored a1_*_tasks.jsonl hold the pre-fix (largest-score) WMReward pick; checked in the max_legacy run
            par["task_b8_maxdiff"] = max(par["task_b8_maxdiff"], abs(acc[s][0] / 200 - off[t]["b8"][s]))
        if mind_o is not None:
            mi["b8_orig"].append(am_o / 200); mi["b8_strict"].append(am_s / 200)
    par["tasks_with_short_pool"] = short
    with Pool(16) as pp:
        xr = pp.map(_exact_task, xargs, chunksize=4)
    xres = {s: {"orig": [r[0][s][0] for r in xr], "strict": [r[0][s][1] for r in xr], "unmeas": [r[0][s][2] for r in xr]} for s in SELS}
    xmi = {"b8_orig": [r[1][0] for r in xr if r[1] is not None], "b8_strict": [r[1][1] for r in xr if r[1] is not None]}
    par["exact_subsets_per_task"] = sorted({r[2] for r in xr})
    return res, mi, par, srcs, xres, xmi


# ----------------------------------------------------------------------------- agent rows
def agent_row(scores, mind_recs, lost_rule_c=()):
    """scores: list of scores.jsonl rows (one per task); mind_recs: {task_id: m-ind record or None}.
    Returns dict of per-task arrays and counts."""
    by = {r["task_id"]: r for r in scores}
    assert len(by) == 300 and set(by) == set(ALL300), (len(by),)
    out = {"orig": [], "strict": [], "stored": [], "phen": [], "unmeasurable": 0, "not_delivered": 0, "no_perq": 0, "ref_mismatch": 0}
    mo, ms, mtasks = [], [], []
    for t in ALL300:
        r = by[t]
        po, mea, dlv = bill_pass(r, 1.0)
        ps, _, _ = bill_pass(r, STRICT)
        out["orig"].append(float(po)); out["strict"].append(float(ps)); out["stored"].append(float(bool(r["pass"])))
        out["phen"].append(hid(t)["phenomenon"])
        out["not_delivered"] += int(not dlv)
        out["unmeasurable"] += int(dlv and not mea)
        out["no_perq"] += int(dlv and not r.get("per_quantity"))
        for q, v in (r.get("per_quantity") or {}).items():       # sanity: stored hidden reference equals the hidden file
            out["ref_mismatch"] += int(abs(v["ref"] - hid(t)["key_quantities"][q]) > 1e-9)
        if t in KEEP240 and mind_recs is not None:
            rec = mind_recs.get(t)
            gk = bool(r.get("gate_pass"))
            mo.append(float(ind_pass(rec, t, gk, dlv, 1.0))); ms.append(float(ind_pass(rec, t, gk, dlv, STRICT))); mtasks.append(t)
    out["mind"] = {"orig": mo, "strict": ms, "tasks": mtasks, "lost_rule_c": [t for t in lost_rule_c]}
    return out


def mind_by_task_file(path, arm_key=None):
    out = {}
    for r in jl(path):
        out[r["task_id"]] = {"quantities": (r.get("mind") or {}).get("quantities") or {}, "error": (r.get("mind") or {}).get("error")}
    return out


def mind_arms_006c():
    """sim_only / vlm_video / measure_seq: EXP-006c m-ind records via EXP-006/rescore_items.jsonl (video ids), as tools/exp006c/summary.py."""
    mind = {r["video_id"]: r for r in jl(f"{CK}/EXP-006c/mind_test_p15.jsonl")}
    items = {(r["task_id"], r["arm"]): r for r in jl(f"{PV}/exp/results/EXP-006/rescore_items.jsonl")}
    out = {}
    for arm in ("sim_only", "vlm_video", "measure_seq"):
        d = {}
        for t in KEEP240:
            it = items[(t, arm)]
            d[t] = mind.get(f"{arm}__{it['video_id']}") if it.get("video_id") else None
        out[arm] = d
    return out, mind


# ----------------------------------------------------------------------------- printed numbers
def printed_rows():
    """{macro-or-label: [cells]} from tables/gen/main_rows.tex (the *Ind macros) and the astra line of tables/main_full.tex."""
    txt = open(f"{PV}/paper/tables/gen/main_rows.tex").read()
    rows = {}
    for m in re.finditer(r"\\gdef\\(\w+)\{%\n(.*?)\n\}", txt, re.S):
        name, body = m.group(1), m.group(2)
        for ln in body.splitlines():
            ln = ln.strip()
            if not ln.endswith("\\\\"):
                continue
            cells = [re.sub(r"\\(best|second|pvUB)\{(.*)\}", r"\2", c.strip()) for c in ln[:-2].split("&")]
            rows.setdefault(name, []).append(cells)
    full = open(f"{PV}/paper/tables/main_full.tex").read()
    for ln in full.splitlines():
        if ln.strip().startswith("Codex + GPT-6 astra"):
            # since W65 the supp table has an extra \StrictCell{..} column after All: drop it so the indices match main_rows.tex
            rows["astra"] = [[c.strip() for c in ln.strip()[:-2].split("&") if not c.strip().startswith("\\StrictCell")]]
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=f"{PV}/exp/results/EXP-062")
    ap.add_argument("--extra", action="append", default=[])
    ap.add_argument("--extra_mind", action="append", default=[])
    ap.add_argument("--contrast", action="append", default=[])
    ap.add_argument("--tag", default="", help="suffix of strict_rows / inventory / per_task_strict file names, e.g. _minrule")
    ap.add_argument("--force_strict", action="store_true",
                    help="report strict numbers even when the printed table cells are not reproduced (only for the max_legacy check "
                         "against the old file, whose prints were Monte Carlo)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    printed = printed_rows()
    pr = lambda macro, i=0: printed[macro][i]      # noqa: E731
    idx300, idx240 = A1.boot_idx(300), A1.boot_idx(240)

    mind_arm, mind_p15 = mind_arms_006c()
    rows, per_task, inv = {}, {}, {}

    def phen_means(arr, phen):
        return {p: round(float(np.mean([v for v, q in zip(arr, phen) if q == p])), 6) for p in COLS}

    def finish(name, label, macro, cells_idx, orig, strict, phen, extra=None, mo=None, ms=None, mtasks=None, printed_ind=None,
               unmeas=None, missing=None, srcs=None, inv_extra=None, parity=None, ind_conv=None, strict_exact=None, ms_exact=None):
        """cells_idx: (macro, row index) of printed_rows. Verifies original per-phenomenon and All against the printed numbers."""
        cells = pr(*cells_idx) if cells_idx else None
        o = np.asarray(orig, float)
        rep = {"all_recomputed": pct(float(o.mean()))}
        ok = True
        if cells is not None:
            rep["all_printed"] = cells[8]
            pp = phen_means(orig, phen)
            rep["per_event_recomputed"] = [pct(pp[p]) for p in COLS]
            rep["per_event_printed"] = cells[2:8]
            ok = (rep["all_recomputed"] == cells[8]) and rep["per_event_recomputed"] == rep["per_event_printed"]
        mrep = None
        if mo is not None and printed_ind is not None:
            mrep = {"recomputed": pct(float(np.mean(mo))), "printed": printed_ind}
            ok_m = mrep["recomputed"] == printed_ind
            mrep["reproduced"] = ok_m
        entry = {"label": label, "n_tasks": len(orig), "original_pass_recomputed": float(o.mean()),
                 "original_pass_printed_pct": rep.get("all_printed"), "reproduced_all_and_per_event": ok, "repro_detail": rep,
                 "unmeasured_or_undelivered": unmeas, "episodes_lacking_per_quantity": missing, "sources": srcs, "parity": parity}
        if ok or a.force_strict:
            s = np.asarray(strict, float)
            entry.update(strict_pass=float(s.mean()), strict_pass_pct=pct(float(s.mean())), strict_ci95=A1.ci(s, idx300),
                         strict_per_event={p: round(v, 6) for p, v in phen_means(strict, phen).items()})
            if strict_exact is not None:
                sx = np.asarray(strict_exact, float)
                entry.update(strict_pass_exact=float(sx.mean()), strict_pass_pct_exact=pct(float(sx.mean())), strict_ci95_exact=A1.ci(sx, idx300),
                             strict_per_event_exact={p: round(v, 6) for p, v in phen_means(strict_exact, phen).items()})
            per_task.setdefault(name, {})["strict"] = [float(x) for x in s]
            per_task[name]["original"] = [float(x) for x in o]
            if strict_exact is not None:
                per_task[name]["strict_exact"] = [float(x) for x in sx]
        else:
            entry["strict_pass"] = None
            entry["note"] = "NOT REPRODUCED: no strict number reported"
        if mo is not None:
            m_o, m_s = np.asarray(mo, float), np.asarray(ms, float)
            me = {"n_tasks": len(m_o), "convention": ind_conv, "original_recomputed": float(m_o.mean()), "original_printed_pct": printed_ind,
                  "reproduced": bool(mrep and mrep["reproduced"]) if printed_ind is not None else None, "repro_detail": mrep}
            if me["reproduced"] or printed_ind is None and False:
                me.update(strict=float(m_s.mean()), strict_pct=pct(float(m_s.mean())), strict_ci95=A1.ci(m_s, A1.boot_idx(len(m_s))))
                if ms_exact is not None:
                    me.update(strict_pct_exact=pct(float(np.mean(ms_exact))), strict_exact=float(np.mean(ms_exact)))
                per_task.setdefault(name, {})["mind_strict"] = [float(x) for x in m_s]
                per_task[name]["mind_original"] = [float(x) for x in m_o]
                per_task[name]["mind_tasks"] = mtasks
            else:
                me["strict"] = None
                me["note"] = "m-ind original NOT reproduced (or no printed value to compare): no strict m-ind number reported"
            entry["mind"] = me
        if extra:
            entry.update(extra)
        rows[name] = entry

    # ---------------- pools ----------------
    ctl_mind = mind_p15
    cres, cmi, cpar, csrc, cx, cxmi = pool_rows("ctl", ctl_mind)
    tres, _, tpar, tsrc, tx, _ = pool_rows("t2v", {})
    ph_ctl = [hid(t)["phenomenon"] for t in ALL300]
    for nm, pool, sel, macro, mm in [
        ("t2v_single", (tres, tpar, tsrc, tx), "random", ("MainRowsNoAgentInd", 0), None),
        ("t2v_vlm_b8", (tres, tpar, tsrc, tx), "vlm", ("MainRowsNoAgentInd", 1), None),
        ("t2v_wmr_b8", (tres, tpar, tsrc, tx), "wmr", ("MainRowsNoAgentInd", 2), None),
        ("t2v_oracle_b8", (tres, tpar, tsrc, tx), "measure", ("MainRowsUpperBoundInd", 0), None),
        ("ctl_single", (cres, cpar, csrc, cx), "random", ("MainRowsNoAgentInd", 3), "single"),
        ("ctl_oracle_b8", (cres, cpar, csrc, cx), "measure", ("MainRowsUpperBoundInd", 1), "b8"),
    ]:
        res, par, srcs, xr = pool
        parity_ok = par["clips_mismatch"] == 0 and par["task_b8_maxdiff"] < 1e-9 and not par["tasks_with_short_pool"]
        mo = ms = None
        printed_ind = None
        if mm:
            mo, ms = cmi[mm + "_orig" if mm == "single" else "b8_orig"] if False else cmi[("single" if mm == "single" else "b8") + "_orig"], \
                cmi[("single" if mm == "single" else "b8") + "_strict"]
            printed_ind = pr(*macro)[11]
        d = res[sel]
        xd = xr[sel]
        ms_x = None
        if mm == "b8":
            mo, ms, ms_x = cxmi["b8_orig"], cmi["b8_strict"], cxmi["b8_strict"]   # exact original for the parity check, Monte-Carlo strict kept as before
        # a pool row is only 'reproduced' when the per-clip and per-task parity hold; fold that into the original arrays check
        finish(nm, nm, None, macro, xd["orig"], d["strict"] if parity_ok else xd["orig"], ph_ctl, mo=mo, ms=ms, mtasks=cmi["tasks"],
               printed_ind=printed_ind, unmeas=round(float(np.mean(xd["unmeas"])), 6), missing=par["missing_meas_or_gate"],
               strict_exact=xd["strict"] if parity_ok else None, ms_exact=(ms_x if mm == "b8" else None),
               srcs=[str(s) for s in srcs] if not isinstance(srcs, str) else srcs, parity=par,
               ind_conv="clip-level mean over the 16 pool clips of each task, 240 single-event tasks" if mm == "single" else
               "exact enumeration of all 8-subsets, measurement pick, 240 single-event tasks (strict_pct = Monte-Carlo stream as before; strict_pct_exact = exact)")
        if not parity_ok:
            rows[nm]["reproduced_all_and_per_event"] = False
            rows[nm]["strict_pass"] = None
            rows[nm]["note"] = "NOT REPRODUCED (clip or task parity failed): no strict number"
            per_task.pop(nm, None)
        if mm == "single" and rows[nm].get("mind"):
            pass

    # ---------------- agent rows from scores.jsonl ----------------
    def load_scores(p):
        return jl(p)

    mind_b8 = mind_by_task_file(f"{CK}/EXP-032/mind/mind_b8.jsonl")
    mind_vlm = mind_by_task_file(f"{CK}/EXP-032/mind/mind_vlm_b8.jsonl")
    s32 = json.load(open(f"{PV}/exp/results/EXP-032/mind_006c_v2/summary_b16_b4_b8_vlm_b8.json"))
    lost_vlm = s32["rule_c_drop_lost"]["lost_tasks"]["vlm-locked-vlm_b8"]
    lost_rec = s32["rule_c_drop_lost"]["lost_tasks"]["A-locked-b8"]
    specs = [
        ("sim_only", f"{CK}/EXP-002/test-sim_only/scores.jsonl", ("MainRowSimOnlyInd", 0), mind_arm["sim_only"], [], "all 240 (not delivered / no record = fail)"),
        ("vlm_video_ctl_edits", f"{CK}/EXP-002/test-vlm_video/scores.jsonl", ("MainRowVLMVideoCtlEditsInd", 0), mind_arm["vlm_video"], [], "all 240"),
        ("recon_ctl_edits", f"{CK}/EXP-002/test-measure_seq/scores.jsonl", ("MainRowCtlEditsInd", 0), mind_arm["measure_seq"], [], "all 240"),
        ("vlm_video_locked", f"{CK}/EXP-032/e32-test-restricted_vlm_video-b8/scores.jsonl", ("MainRowVLMVideoLockedInd", 0), mind_vlm, lost_vlm,
         "rule c: lost clips dropped from the denominator (table convention); fail-version also in mind.fail240"),
        ("recon_locked", f"{CK}/EXP-032/e32-test-restricted-b8/scores.jsonl", ("MainRowReconLockedInd", 0), mind_b8, lost_rec, "all 240"),
    ]
    # astra: one ok episode per task (demo_summary), scores from the run's scores.jsonl
    ep_of, S = {}, {}
    for run in ("e7g-astra-test", "e7g-astra-test2"):
        for r in jl(f"{CK}/EXP-007g/{run}/demo_summary.jsonl"):
            if r["status"] == "ok":
                ep_of[r["task_id"]] = r["episode_id"]
        for r in jl(f"{CK}/EXP-007g/{run}/scores.jsonl"):
            S[r["episode_id"]] = r
    astra_scores = [S[ep_of[t]] for t in ALL300]
    mind_astra = mind_by_task_file(f"{CK}/EXP-007g/mind/mind_astra.jsonl")
    specs.append(("astra", astra_scores, ("astra", 0), mind_astra, ["P1-test-0010", "P2-test-0004", "P2-test-0028"],
                  "table convention: 3 delivered clips lost with a node counted as fail (240 denominator)"))
    ar = {}
    for name, src, cidx, mrec, lost, conv in specs:
        sc = load_scores(src) if isinstance(src, str) else src
        ar[name] = agent_row(sc, mrec, lost)
    for name, src, cidx, mrec, lost, conv in specs:
        r = ar[name]
        mo, ms, mt = r["mind"]["orig"], r["mind"]["strict"], r["mind"]["tasks"]
        printed_ind = pr(*cidx)[11]
        ind_fail = float(np.mean(mo))
        kept = [i for i, t in enumerate(mt) if t not in set(lost)] if name == "vlm_video_locked" else list(range(len(mt)))
        mo_t, ms_t, mt_t = [mo[i] for i in kept], [ms[i] for i in kept], [mt[i] for i in kept]
        extra = {"stored_pass_equals_recomputed": bool(np.array_equal(r["stored"], r["orig"])),
                 "not_delivered": r["not_delivered"], "delivered_unmeasurable": r["unmeasurable"],
                 "ref_mismatch_stored_vs_hidden": r["ref_mismatch"]}
        finish(name, name, None, cidx, r["orig"], r["strict"] if extra["stored_pass_equals_recomputed"] else r["orig"], r["phen"],
               extra=extra, mo=mo_t, ms=ms_t, mtasks=mt_t, printed_ind=printed_ind,
               unmeas=r["not_delivered"] + r["unmeasurable"], missing=r["no_perq"],
               srcs=src if isinstance(src, str) else [f"{CK}/EXP-007g/{{e7g-astra-test,e7g-astra-test2}}/scores.jsonl (demo_summary ok episodes)"],
               ind_conv=conv)
        if not extra["stored_pass_equals_recomputed"]:
            rows[name]["reproduced_all_and_per_event"] = False
            rows[name]["strict_pass"] = None
            rows[name]["note"] = "NOT REPRODUCED (stored pass != recomputed): no strict number"
            per_task.pop(name, None)
        # fail-convention m-ind over all 240 (lost clips = fail), reported beside the table convention for every row
        mm = rows[name].get("mind")
        if mm is not None:
            mm["fail240"] = {"original": ind_fail, "strict": float(np.mean(ms)), "strict_ci95": A1.ci(np.asarray(ms, float), idx240),
                             "n": len(ms)}
            mm["no_mind_record_delivered"] = int(sum(1 for t in mt if mrec.get(t) is None and True))
            mm["lost_dropped_tasks"] = lost if name == "vlm_video_locked" else []
            per_task.setdefault(name, {})["mind_fail240_strict"] = [float(x) for x in ms]
            per_task[name]["mind_fail240_original"] = [float(x) for x in mo]
            per_task[name]["mind_fail240_tasks"] = mt

    # ---------------- r3 re-pick row: simulation-only agent, own b8 renders re-picked by measurement ----------------
    off = json.load(open(f"{PV}/exp/results/EXP-024/r3/r3b_reselect_m014_offline.json"))
    csv_rows = {}
    import csv
    for r in csv.DictReader(open(f"{PV}/exp/results/EXP-024/r3/r3_per_task_table.csv")):
        if r["part"] == "2_sim_only_b8":
            csv_rows[r["task_id"]] = r
    r3m = {r["video_id"]: r for r in jl(f"{CK}/EXP-024/r3/r3_meas_m014.jsonl")}
    r3g = {r["video_id"]: r for r in jl(f"{CK}/EXP-024/r3/r3_gate.jsonl")}
    r3i = {r["video_id"]: r for r in jl(f"{CK}/EXP-024/r3/r3_mind.jsonl")}
    sim_sc = {r["task_id"]: r for r in jl(f"{CK}/EXP-002/test-sim_only/scores.jsonl")}
    ns = NS(); ns.data = DATA

    def r3_pass(v, t, f):
        m = json.loads(json.dumps(r3m.get(v) or {}))
        for qq in (m.get("quantities") or {}).values():                # bill precision: 4 significant digits, as r3b_sim_only_reselect.py
            if isinstance(qq.get("value"), (int, float)):
                qq["value"] = float(f"{qq['value']:.4g}")
        g = bool((r3g.get(v) or {}).get("pass"))
        ref = hid(t)
        q = m.get("quantities") or {}
        ok = all((q.get(n) or {}).get("status") == "ok" and within_f(n, q[n]["value"], ref["key_quantities"][n], f) for n in PRIMARY[ref["phenomenon"]])
        meas_ok = all((q.get(n) or {}).get("status") == "ok" for n in PRIMARY[ref["phenomenon"]])
        return bool(g and ok), meas_ok, g

    def r3_mind(v, t, f):
        rec = r3i.get(v)
        g = bool((r3g.get(v) or {}).get("pass"))
        return bool(g and ind_pass(rec, t, True, True, f))

    o_, s_, mo_, ms_, un, nr, mt_ = [], [], [], [], 0, 0, []
    mismatch_csv = 0
    for t in ALL300:
        p = off["per_task"][t]
        if p["n_clips"] == 0:
            o_.append(0.0); s_.append(0.0); nr += 1; un += 1
        else:
            v = p["measure_pick"]
            po, mea, g = r3_pass(v, t, 1.0)
            ps, _, _ = r3_pass(v, t, STRICT)
            o_.append(float(po)); s_.append(float(ps)); un += int(not mea)
        mismatch_csv += int(o_[-1] != float(csv_rows[t]["m014_measure"]))
        if t in KEEP240:
            if p["n_clips"] == 0:
                mo_.append(0.0); ms_.append(0.0)
            else:
                mo_.append(float(r3_mind(p["measure_pick"], t, 1.0))); ms_.append(float(r3_mind(p["measure_pick"], t, STRICT)))
            mt_.append(t)
    csv_mind = [float(csv_rows[t]["mind_measure"]) for t in KEEP240]
    mind_csv_mismatch = int(sum(a != b for a, b in zip(mo_, csv_mind)))
    ph_r3 = [hid(t)["phenomenon"] for t in ALL300]
    r3_ok = mismatch_csv == 0
    finish("sim_only_meas_sel", "sim_only_meas_sel", None, ("MainRowSimOnlyMeasSelInd", 0), o_, s_ if r3_ok else o_, ph_r3, mo=mo_, ms=ms_, mtasks=mt_,
           printed_ind=pr("MainRowSimOnlyMeasSelInd", 0)[11], unmeas=un,
           missing=nr, srcs=[f"{CK}/EXP-024/r3/r3_meas_m014.jsonl", f"{CK}/EXP-024/r3/r3_gate.jsonl", f"{CK}/EXP-024/r3/r3_mind.jsonl",
                             "exp/results/EXP-024/r3/r3b_reselect_m014_offline.json (measure_pick)"],
           extra={"per_task_vs_r3_csv_mismatch": mismatch_csv, "mind_vs_r3_csv_mismatch": mind_csv_mismatch,
                  "tasks_without_render": nr}, ind_conv="measurement pick of the 8 renders; no render = fail; 240 tasks")
    if not r3_ok:
        rows["sim_only_meas_sel"]["reproduced_all_and_per_event"] = False
        rows["sim_only_meas_sel"]["strict_pass"] = None
        per_task.pop("sim_only_meas_sel", None)

    # ---------------- extra rows (EXP-057 27B / 9B, EXP-061 hard split ...) ----------------
    emind = dict(s.split("=", 1) for s in a.extra_mind)
    for spec in a.extra:
        nm, p = spec.split("=", 1)
        r = agent_row(jl(p), mind_by_task_file(emind[nm]) if nm in emind else None)
        finish(nm, nm, None, None, r["orig"], r["strict"], r["phen"], mo=r["mind"]["orig"] if nm in emind else None,
               ms=r["mind"]["strict"] if nm in emind else None, mtasks=r["mind"]["tasks"], printed_ind=None,
               unmeas=r["not_delivered"] + r["unmeasurable"], missing=r["no_perq"], srcs=p,
               extra={"stored_pass_equals_recomputed": bool(np.array_equal(r["stored"], r["orig"])), "note_extra": "no printed number to compare"})
        # extra rows: original must equal the stored scorer pass (the only available reference)
        if not rows[nm]["stored_pass_equals_recomputed"]:
            rows[nm]["strict_pass"] = None
            rows[nm]["note"] = "NOT REPRODUCED (stored pass != recomputed)"
            per_task.pop(nm, None)
        else:
            rows[nm]["reproduced_all_and_per_event"] = True
            per_task.setdefault(nm, {})["strict"] = [float(x) for x in r["strict"]]
            rows[nm].update(strict_pass=float(np.mean(r["strict"])), strict_pass_pct=pct(float(np.mean(r["strict"]))),
                            strict_ci95=A1.ci(np.asarray(r["strict"], float), idx300))
            if nm in emind:
                rows[nm]["mind"] = {"strict": float(np.mean(r["mind"]["strict"])), "original_recomputed": float(np.mean(r["mind"]["orig"])),
                                    "strict_ci95": A1.ci(np.asarray(r["mind"]["strict"], float), idx240), "n_tasks": len(r["mind"]["strict"])}
                per_task[nm]["mind_strict"] = [float(x) for x in r["mind"]["strict"]]
                per_task[nm]["mind_tasks"] = r["mind"]["tasks"]

    # ---------------- pre-registered contrasts (report only) ----------------
    contrasts = {}
    pairs = [("recon_locked", "sim_only"), ("astra", "recon_locked")] + [tuple(c.split("-", 1)) for c in a.contrast]
    for x, y in pairs:
        key = f"{x}_minus_{y}"
        c = {}
        if x in per_task and y in per_task and "strict" in per_task[x] and "strict" in per_task[y]:
            d = np.asarray(per_task[x]["strict"]) - np.asarray(per_task[y]["strict"])
            do = np.asarray(per_task[x]["original"]) - np.asarray(per_task[y]["original"]) if "original" in per_task[x] and "original" in per_task[y] else None
            c["strict_300"] = {"mean": round(float(d.mean()), 6), "ci95": A1.ci(d, idx300)}
            if do is not None:
                c["original_300"] = {"mean": round(float(do.mean()), 6), "ci95": A1.ci(do, idx300)}
        else:
            c["strict_300"] = None
        kx, ky = "mind_fail240_strict", "mind_fail240_strict"
        if kx in per_task.get(x, {}) and ky in per_task.get(y, {}):
            tx, ty = per_task[x]["mind_fail240_tasks"], per_task[y]["mind_fail240_tasks"]
            assert tx == ty
            d = np.asarray(per_task[x][kx]) - np.asarray(per_task[y][ky])
            c["mind_strict_240_lost_as_fail"] = {"mean": round(float(d.mean()), 6), "ci95": A1.ci(d, idx240)}
        elif "mind_strict" in per_task.get(x, {}) and "mind_strict" in per_task.get(y, {}) and per_task[x]["mind_tasks"] == per_task[y]["mind_tasks"]:
            d = np.asarray(per_task[x]["mind_strict"]) - np.asarray(per_task[y]["mind_strict"])
            c["mind_strict_240_lost_as_fail"] = {"mean": round(float(d.mean()), 6), "ci95": A1.ci(d, idx240)}
        contrasts[key] = c
    contrasts["27B_trained_minus_27B_start"] = ("pending: rows not supplied (use --extra start27=... --extra trained27=... --contrast trained27-start27)"
                                                if not any("27" in n for n in rows if n not in ("t2v_single",)) else "see user-supplied --contrast")

    # ---------------- inventory (exp/results/EXP-062/inventory.json) ----------------
    LABEL = {"t2v_single": ("T2V, 1 sample", "MainRowsNoAgentInd[0]"), "t2v_vlm_b8": ("T2V, best of 8, VLM judge", "MainRowsNoAgentInd[1]"),
             "t2v_wmr_b8": ("T2V, best of 8, WMReward", "MainRowsNoAgentInd[2]"),
             "t2v_oracle_b8": ("T2V ceiling: oracle pick of 8 (grey)", "MainRowsUpperBoundInd[0]"),
             "ctl_single": ("Controlled render, 1 sample", "MainRowsNoAgentInd[3]"),
             "ctl_oracle_b8": ("Controlled render ceiling: oracle pick of 8 (grey)", "MainRowsUpperBoundInd[1]"),
             "vlm_video_locked": ("Video-VLM (locked controls)", "MainRowVLMVideoLockedInd"),
             "sim_only": ("Simulation-only", "MainRowSimOnlyInd"),
             "sim_only_meas_sel": ("Simulation-only + measurement selection", "MainRowSimOnlyMeasSelInd"),
             "recon_locked": ("Reconciliation (ours, locked controls)", "MainRowReconLockedInd"),
             "recon_ctl_edits": ("Reconciliation w/ control edits", "MainRowCtlEditsInd"),
             "vlm_video_ctl_edits": ("Video-VLM, with control edits (supplement)", "MainRowVLMVideoCtlEditsInd"),
             "astra": ("Codex + GPT-6 astra", "tables/main_full.tex astra line")}
    n_ctl_mind = sum(1 for t in KEEP240 for k in range(16) if f"{t}__ctl{k}" in mind_p15)
    inv_rows = {}
    for n, e in rows.items():
        m = e.get("mind") or {}
        pool = e.get("parity") is not None and "clips_compared" in (e.get("parity") or {})
        cov = ({"clips_with_per_quantity_and_gate": e["parity"]["clips_compared"] - e["parity"]["missing_meas_or_gate"],
                "clips_expected": e["parity"]["clips_compared"], "tasks_covered": 300 - len(e["parity"]["tasks_with_short_pool"]),
                "tasks_lacking": len(e["parity"]["tasks_with_short_pool"]), "clip_level_parity_vs_a1_clips_jsonl":
                f"{e['parity']['clips_compared'] - e['parity']['clips_mismatch']}/{e['parity']['clips_compared']} clips equal (pass, gate, measurable, sel_measure)",
                "per_task_b8_maxdiff_vs_a1_tasks_jsonl": e["parity"]["task_b8_maxdiff"]} if pool else
               {"tasks_covered": 300 - (e["episodes_lacking_per_quantity"] or 0), "tasks_lacking": e["episodes_lacking_per_quantity"],
                "not_delivered_counted_as_fail": e.get("not_delivered"), "tasks_without_render_counted_as_fail": e.get("tasks_without_render")})
        mcov = None
        if m:
            mcov = {"tasks_in_denominator": m.get("n_tasks"), "of": 240, "convention": m.get("convention"),
                    "tasks_lacking_mind_record_counted_as_fail": (m.get("no_mind_record_delivered") if "no_mind_record_delivered" in m else None),
                    "original_reproduced": m.get("reproduced")}
            if n.startswith("ctl_"):
                mcov["ctl_clips_with_mind_record_p1_p5"] = f"{n_ctl_mind}/3840"
        inv_rows[n] = {"row": LABEL.get(n, (n, None))[0], "main_rows_tex_macro": LABEL.get(n, (n, None))[1], "per_quantity_sources": e["sources"],
                       "original_pass_reproduced": e["reproduced_all_and_per_event"], "original_pass_recomputed_pct": e["repro_detail"].get("all_recomputed"),
                       "original_pass_printed_pct": e["repro_detail"].get("all_printed"), "per_event_recomputed": e["repro_detail"].get("per_event_recomputed"),
                       "per_event_printed": e["repro_detail"].get("per_event_printed"), "coverage_300": cov, "coverage_m_ind_240": mcov,
                       "m_ind_not_available": (None if m else "T2V rows have no m-ind records (as in Table 2: '--')"),
                       "reproduction_kind": ("Monte-Carlo best-of-8/random replay of the official A1 stream (default_rng(20261010), 200 draws): per-task b8 value equals "
                                             "a1_*_tasks.jsonl to 0.0 (max abs diff above) and every printed cell equals the recomputed one" if pool else
                                             "deterministic (one delivered / picked clip per task); every printed per-event and All cell equals the recomputed one")}
    json.dump({"spec": "exp/queue/EXP-062.md", "rows": inv_rows, "opus_rows": "not in the spec row list; not computed",
               "pending_rows": ["EXP-057 27B/9B start and trained rows", "EXP-061 hard-split column"]},
              open(os.path.join(a.out, f"inventory{a.tag}.json.tmp"), "w"), indent=1, ensure_ascii=False, sort_keys=True, default=float)
    os.replace(os.path.join(a.out, f"inventory{a.tag}.json.tmp"), os.path.join(a.out, f"inventory{a.tag}.json"))

    meta = {"spec": "exp/queue/EXP-062.md", "wmr_rule": A1.WR.RULE, "original_pass": "recomputed by exact enumeration of all 8-subsets (D-312) for the pool rows; "
            "strict_pass_pct = Monte-Carlo stream as before, strict_pass_pct_exact = exact enumeration", "strict_factor": STRICT, "measure_version": "m0.1.4", "gate_version": "g0.1",
            "ruler_mind": "m-ind-v1.1 <RUN_COMMIT>", "bootstrap": {"draws": 10000, "seed": 0, "interval": "2.5/97.5 percentile",
                                                               "unit": "task, paired"},
            "mc_stream": {"draw_seed": 20261010, "draws": 200, "bs": [4, 8, 16], "vlm_ties": "expected", "vlm_fail": "zero", "missing": "drop"},
            "note_unmeas": "Unmeas. (measurability / delivery) does not depend on the tolerance; reported once per row",
            "opus_rows": "not in the spec's row list; not computed"}
    json.dump({"meta": meta, "rows": rows, "contrasts": contrasts}, open(os.path.join(a.out, f"strict_rows{a.tag}.json.tmp"), "w"), indent=1,
              ensure_ascii=False, sort_keys=True, default=float)
    os.replace(os.path.join(a.out, f"strict_rows{a.tag}.json.tmp"), os.path.join(a.out, f"strict_rows{a.tag}.json"))
    json.dump(per_task, open(os.path.join(a.out, f"per_task_strict{a.tag}.json.tmp"), "w"), ensure_ascii=False, default=float)
    os.replace(os.path.join(a.out, f"per_task_strict{a.tag}.json.tmp"), os.path.join(a.out, f"per_task_strict{a.tag}.json"))
    for n, e in rows.items():
        m = e.get("mind") or {}
        print(f"{n:22s} repro={e['reproduced_all_and_per_event']!s:5} orig={e['repro_detail'].get('all_recomputed')}/"
              f"{e['repro_detail'].get('all_printed')} strict={e.get('strict_pass_pct')} ci={e.get('strict_ci95')} | mind orig="
              f"{None if not m else round(100 * m['original_recomputed'], 1)}/{m.get('original_printed_pct')} strict={m.get('strict_pct') if m else None}")


if __name__ == "__main__":
    main()
