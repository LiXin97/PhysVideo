#!/usr/bin/env python3
"""H300 V3 pre-registered readout (written 2026-11-07, before any V3 answer was read by this script).

usage: python3 h300_v3_read.py --returns <dir|file> [<dir|file> ...] --mode structure|full [--out DIR]
         [--allow-missing-answered-at] [--cutoff ISO] [--count-incomplete-qc] [--extra-known-ver V ...]

  structure : counts only (rows kept/dropped, QC verdicts, coverage, double-rated, exclusions, path A/B).
              Never computes H, correlations, kappa, agreement or any statistic of analysis-clip answers.
  full      : structure + gate (a)(b), measurer-vs-human agreement / kappa, inter-rater kappa.
              Refuses to run on real data before the cutoff time (the fixed readout time); synthetic input
              (every row carries "_synthetic": true) is exempt so the code can be tested.

Rule sources (R = repo root; line numbers are of the files as of 2026-11-07):
  v3_plan  = R/readouts/annot_h300_rules/v3_plan.md  (sec. 4 readout; sec. 7 = D-395 add.)
  B        = R/readouts/annot_h300_rules/b_fallback/B_fallback_draft.md (sec. 3)
  D-xxx    = R/docs/DECISIONS.md
Every rule below names its source in a comment. Conflicts / flags are listed in README.md.
"""
import argparse
import datetime as dt
import hashlib
import json
import math
import os
import sys
from collections import Counter, defaultdict

import numpy as np

R = os.environ.get("SRM_REPO_ROOT", "<REPO_ROOT>")
LIST_PATH = R + "/exp/results/EXP-003c/h300_list.jsonl"                      # 300 clips, md5 18e51514538a3ccde58ce78e59865b43
LIST_MD5 = "18e51514538a3ccde58ce78e59865b43"                                # D-268 add. 30
ASSIGN_PATH = R + "/readouts/annot_h300_rules/v3b_assign.json"  # live dispatch v14 (D-395 add. 1); same 100 clips/rater as v3_assign.json
CLIPS_PATH = R + "/exp/results/EXP-003/pack_v1/clips.jsonl"                  # per-clip M (m0.1.4), F_peak, pass, measure_status (EXP-003 output; summary.py reads the same)

# ---------------------------------------------------------------- explicit constants (each with its source)
TASK_MAIN = "h300v3"                 # D-553 add. 2 / D-557 add. 2 last bullet: "task == h300v3"
TASK_PRACTICE = "h300v3_practice"    # practice rows: never in the readout (v3_plan sec. 3)
PAGE_VER_PREFIX = "h300-v3-"         # D-557 add. 2 last bullet; D-564 context
# page versions seen in the deploy table state/annot_deploy_table_20261106.md (D-557 add. 5: unseen version -> STOP)
OLD_VERS = {"h300-v3-7452557", "h300-v3-9a98653", "h300-v3-dd60658", "h300-v3-7ca808e"}   # live before 20:20:03 UTC+8 11-06
NEW_VERS = {"h300-v3-28e8824", "h300-v3-cb0d508",                                         # D-557 add. 4
            "h300-v3-d68d9bc", "h300-v3-239a625", "h300-v3-e2ef2b0",   # page versions of the annotation site accepted by this read; each was checked against the site's deploy record
            "h300-v3-35398c2",
            "h300-v3-5208397",
            "h300-v3-c683f31", "h300-v3-661a3e1",
            "h300-v3-8cfadaa", "h300-v3-5714774",
            "h300-v3-2ed6b35"}
PRACTICE_CHANGED_ITEM = "W0f7752"    # D-557: reference answer changed fit -> cant_tell
NEW_ANSWER_LIVE_UTC = dt.datetime(2026, 11, 6, 12, 20, 3, tzinfo=dt.timezone.utc)   # D-557 add. 2/3: judge by answered_at, with offset, never client_ts
MANUAL_PRACTICE_STATE = {"5": "old_seen_correction_time_unknown (D-553 add. 2; the authors have not given the forwarding time)"}
READOUT_UTC = dt.datetime(2026, 11, 11, 16, 0, 0, tzinfo=dt.timezone.utc)   # 2026-11-12 (D-590 moved it from 11-09, D-564). Paper reading if incomplete: --cutoff 2026-11-15T14:00:00Z (D-564, D-381 item 4)
QC_WRONG_EXCLUDE = 2                 # >=2 wrong of 6-7 QC clips -> rater's answers not in the readout (v3_plan sec. 4 "QC", D-268 add. 30, D-589)
ANSWERS = ("fit", "unfit", "cant_tell")
B_MIN_COVERED = 100                  # B sec. 3 "minimum amount": covered analysis clips < 100 -> gate not judged
B_MIN_DOUBLE = 40                    # B sec. 3: double-rated (cant_tell removed) < 40 -> inter-rater kappa not reported
KAPPA_LOW = 0.4                      # v3_plan sec. 4 "annotation quality": kappa < 0.4 -> note "gate judgement low confidence", still judged
NBOOT = 10000                        # EXP-003 rule 1 / v3_plan sec. 4 (a): task-clustered bootstrap, 10,000, 95%
EXPOSED7 = {"A2530ae", "Afe89b7", "A46117a", "A7e8d78", "A846398", "A956e7e", "Ae2957c"}   # D-268 add. 10; D-553/D-561: judge on all 20, also report without these
HARD11 = {"A9abdf2", "Ae2a2d9", "Aa2fd79", "A60d7e2", "A6640d5", "Af2b1a1", "Af7bb6c", "A1d91f7", "A6c468d", "A4ee32c", "A55ab7e"}   # D-557: report gate / kappa with and without
QC_SENSITIVE = {"A960446", "A876b31"}   # D-557 item 3: if a rater reaches the exclusion line with a cant_tell on these, report to the authors first


# ---------------------------------------------------------------- small utils
def atomic_write(path, text):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    if open(path).read() != text:
        raise OSError("read-back mismatch: " + path)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def parse_ts(s):
    """ISO 8601 -> aware UTC datetime. Returns (dt, reason): reason in {None,'missing','naive','unparseable'}.
    D-557 add. 3: parse the +08:00 offset; never compare naive times."""
    if s is None or s == "":
        return None, "missing"
    try:
        t = dt.datetime.fromisoformat(str(s).replace("Z", "+00:00"))
    except ValueError:
        return None, "unparseable"
    if t.tzinfo is None:
        return None, "naive"
    return t.astimezone(dt.timezone.utc), None


def extract_answer(r, item):
    a = r.get("answer")
    if isinstance(a, list):   # official export: [{item_code, answer, annotator_id, prompt_text, ...}]
        c = [e for e in a if isinstance(e, dict) and e.get("item_code") == item] or [e for e in a if isinstance(e, dict)]
        a = c[-1].get("answer") if c else None
    elif isinstance(a, dict):
        a = a.get("answer")
    return a.strip().lower() if isinstance(a, str) else None


def rater_of(r):
    for k in ("annotator", "annotator_id"):
        if r.get(k) not in (None, ""):
            return str(r[k]).strip()
    a = r.get("answer")
    if isinstance(a, list) and a and isinstance(a[0], dict) and a[0].get("annotator_id") not in (None, ""):
        return str(a[0]["annotator_id"]).strip()
    return None


# ---------------------------------------------------------------- inputs
def load_inputs():
    L = {}
    for l in open(LIST_PATH):
        if l.strip():
            r = json.loads(l)
            L[r["item_code"]] = r
    assert len(L) == 300, len(L)
    A = json.load(open(ASSIGN_PATH))
    return L, A


def expand_paths(paths):
    out = []
    for p in paths:
        if os.path.isdir(p):
            if os.path.exists(os.path.join(p, "submissions.jsonl")):
                out.append(os.path.join(p, "submissions.jsonl"))
            else:   # parent of day directories: take every day's submissions.jsonl in name order
                for d in sorted(os.listdir(p)):
                    q = os.path.join(p, d, "submissions.jsonl")
                    if os.path.exists(q):
                        out.append(q)
        else:
            out.append(p)
    return out


def load_rows(files):
    rows = []
    for si, f in enumerate(files):
        for ln, l in enumerate(open(f)):
            if l.strip():
                rows.append((si, ln, f, json.loads(l)))
    return rows


# ---------------------------------------------------------------- row filtering (structure only; answers are kept as codes, never aggregated here)
def classify(rows, L, A, args, cutoff):
    """Returns (kept, practice, drops, flags). kept: dict (rater,item)->rec for main rows after all filters and dedup.
    drops: Counter[(rater, reason)]; flags: list of strings."""
    raters_ok = set(A["annotators"])
    drops = Counter()
    flags = []
    cand = []        # main-task candidates after filters, before dedup
    practice = []    # practice rows (only timestamps used later)
    miss_ts_by_src = Counter()
    unknown_vers = Counter()
    ignored_other = Counter()
    for si, ln, f, r in rows:
        task = r.get("task")
        item = r.get("item_code")
        rater = rater_of(r)
        if task is not None and not str(task).startswith("h300v3"):
            ignored_other[str(task)] += 1          # pre-V3 h300 / h300_selftest / collchk1 / ... : not this readout
            continue
        is_practice = (task == TASK_PRACTICE) or (item not in L)
        if is_practice:
            # D-589: practice clips start with W and are not in h300_list; also any task==h300v3_practice row.
            if item is not None and item not in L and not str(item).startswith("W") and task != TASK_PRACTICE:
                drops[(rater, "item_not_in_list_nonpractice")] += 1
                flags.append("row with item_code %r not in h300_list and not W-prefixed (rater %s, %s)" % (item, rater, f))
            else:
                drops[(rater, "practice")] += 1
            if item == PRACTICE_CHANGED_ITEM:
                t, _ = parse_ts(r.get("answered_at"))
                t1, _ = parse_ts(r.get("first_at"))
                practice.append(dict(rater=rater, answered_at=t, first_at=t1, page_ver=r.get("page_ver"), si=si, ln=ln))
            continue
        if rater not in raters_ok:
            drops[(rater, "unknown_rater")] += 1
            continue
        ans = extract_answer(r, item)
        t, why = parse_ts(r.get("answered_at"))
        pv = r.get("page_ver")
        if why == "missing":       # source lacks answered_at (e.g. the rater-3 off-site export)  -- D-589, task brief
            miss_ts_by_src[f] += 1
            if not args.allow_missing_answered_at:
                drops[(rater, "missing_answered_at")] += 1
                continue
            pass
        elif why:
            drops[(rater, "answered_at_" + why)] += 1   # naive / unparseable: D-557 add. 3 needs the offset
            continue
        else:
            if task != TASK_MAIN:
                drops[(rater, "task_not_" + TASK_MAIN)] += 1
                continue
            if not (isinstance(pv, str) and pv.startswith(PAGE_VER_PREFIX)):
                drops[(rater, "bad_page_ver")] += 1       # D-557 add. 2 / D-553: V3 page only; older pages = before_v3
                continue
            if pv not in OLD_VERS | NEW_VERS | set(args.extra_known_ver):
                unknown_vers[pv] += 1                       # D-557 add. 5: unseen page_ver -> stop and report
            if t > cutoff:
                drops[(rater, "after_cutoff")] += 1
                continue
        if ans not in ANSWERS:
            drops[(rater, "bad_answer")] += 1
            continue
        cand.append(dict(rater=rater, item=item, ans=ans, t=t, si=si, ln=ln, src=f, missing_ts=(why == "missing"), pv=pv))
    # duplicates: one answer per (rater, clip).  Rule: the site export itself keeps "the latest answer per annotator x task x item"
    # (returns README; D-557 add. 5), so keep the row with the latest answered_at; a row without answered_at ranks below any row with
    # one; ties -> later file / later line.  Dropped rows are counted; pairs whose answers differ are counted too.
    best = {}
    ndup_diff = 0
    for c in cand:
        k = (c["rater"], c["item"])
        key = (c["t"] is not None, c["t"] or dt.datetime.min.replace(tzinfo=dt.timezone.utc), c["si"], c["ln"])
        if k not in best:
            best[k] = (key, c)
        else:
            old_key, old = best[k]
            win, lose = (c, old) if key > old_key else (old, c)
            best[k] = (max(key, old_key), win)
            drops[(c["rater"], "duplicate_superseded")] += 1
            if win["ans"] != lose["ans"]:
                ndup_diff += 1
    kept = {k: v[1] for k, v in best.items()}
    for k, v in sorted(miss_ts_by_src.items()):
        flags.append("source %s: %d rows lack answered_at -> %s" % (k, v, "KEPT (flagged; --allow-missing-answered-at)" if args.allow_missing_answered_at else "DROPPED (default)"))
    if unknown_vers:
        flags.append("STOP: unseen page_ver(s) %s (D-557 add. 5; add with --extra-known-ver after checking the deploy table)" % dict(unknown_vers))
    if ignored_other:
        flags.append("ignored non-V3 task rows: %s" % dict(ignored_other))
    return kept, practice, drops, flags, ndup_diff, bool(unknown_vers)


# ---------------------------------------------------------------- QC (counts only; QC clips are not analysis clips)
def qc_table(kept, L, A):
    out = {}
    for r in sorted(A["annotators"], key=int):
        assigned_qc = [c for c in A["annotators"][r] if L[c]["role"] != "analysis"]
        rows = [(c, kept.get((r, c))) for c in assigned_qc]
        ans = [(c, x["ans"]) for c, x in rows if x]
        wrong, wrong_clean = [], []
        for c, a in ans:
            ok = (a == "fit") if L[c]["role"] == "qc_right" else (a == "unfit")   # cant_tell = wrong (D-268 add. 31)
            if not ok:
                wrong.append((c, a))
        # also QC answers on clips not assigned to him (reassigned / extra) are counted
        for (rr, c), x in kept.items():
            if rr == r and c not in assigned_qc and L[c]["role"] != "analysis":
                ok = (x["ans"] == "fit") if L[c]["role"] == "qc_right" else (x["ans"] == "unfit")
                ans.append((c, x["ans"]))
                if not ok:
                    wrong.append((c, x["ans"]))
        clean = [(c, a) for c, a in ans if c not in EXPOSED7]
        wrong_clean = [(c, a) for c, a in wrong if c not in EXPOSED7]
        n_asg = len(assigned_qc)
        status = "excluded" if len(wrong) >= QC_WRONG_EXCLUDE else ("qc_incomplete" if len(ans) < n_asg else "pass")
        status_clean = "excluded" if len(wrong_clean) >= QC_WRONG_EXCLUDE else ("qc_incomplete" if len(clean) < n_asg - len(EXPOSED7 & set(assigned_qc)) else "pass")
        out[r] = dict(n_qc_assigned=n_asg, n_qc_answered=len(ans), n_wrong=len(wrong), wrong=sorted(wrong),
                      n_wrong_without_exposed7=len(wrong_clean), n_qc_without_exposed7=len(clean),
                      status=status, status_without_exposed7=status_clean,
                      sensitive_cant_tell=sorted(c for c, a in wrong if c in QC_SENSITIVE and a == "cant_tell"))
    return out


def counted_raters(qc, args):
    ok = set()
    for r, q in qc.items():
        if q["status"] == "pass" or (q["status"] == "qc_incomplete" and args.count_incomplete_qc):
            ok.add(r)
    return ok


# ---------------------------------------------------------------- per-clip structure
def clip_structure(kept, L, raters):
    """Per analysis clip: list of (rater, ans) from raters in `raters`."""
    per = {c: [] for c in L if L[c]["role"] == "analysis"}
    for (r, c), x in kept.items():
        if c in per and r in raters:
            per[c].append((r, x["ans"]))
    for c in per:
        per[c].sort(key=lambda t: int(t[0]))
    return per


def coverage(per):
    valid = {c: [(r, a) for r, a in v if a != "cant_tell"] for c, v in per.items()}
    return dict(
        n_analysis=len(per),
        clips_any_answer=sum(1 for v in per.values() if v),
        clips_ge2_raters_any_answer=sum(1 for v in per.values() if len({r for r, _ in v}) >= 2),
        covered=sum(1 for v in valid.values() if v),
        double_rated=sum(1 for v in valid.values() if len({r for r, _ in v}) >= 2),
        removed_for_cant_tell=sum(1 for c in per if per[c] and not valid[c]),
        cant_tell_answers=sum(1 for v in per.values() for _, a in v if a == "cant_tell"),
        clips_single_valid=sum(1 for v in valid.values() if len(v) == 1),
        clips_zero_raters=sum(1 for v in per.values() if not v),
    ), valid


def structure(args, L, A, rows, cutoff):
    kept, practice, drops, flags, ndup_diff, stop = classify(rows, L, A, args, cutoff)
    qc = qc_table(kept, L, A)
    raters = counted_raters(qc, args)
    per_all = clip_structure(kept, L, set(A["annotators"]))        # before exclusions
    per = clip_structure(kept, L, raters)
    cov_all, valid_all = coverage(per_all)
    cov, valid = coverage(per)
    lost = sum(1 for c in per if valid_all[c] and not valid[c])
    cov["clips_lost_due_to_exclusions"] = lost
    cov["covered_before_exclusions"] = cov_all["covered"]
    # sensitivity: if raters with incomplete QC were counted
    alt_r = {r for r, q in qc.items() if q["status"] in ("pass", "qc_incomplete")}
    cov_alt, _ = coverage(clip_structure(kept, L, alt_r))
    cov["covered_if_incomplete_qc_counted"] = cov_alt["covered"]
    cov["double_if_incomplete_qc_counted"] = cov_alt["double_rated"]
    # readout path (v3_plan sec. 4 / sec. 7 vs B)
    every2 = cov["clips_ge2_raters_any_answer"] == cov["n_analysis"]
    path = "A" if every2 else "B"
    path_note = ("every analysis clip has >=2 counted raters -> original v3_plan sec. 4" if every2 else
                 "not every analysis clip has 2 counted raters (%d clips with <2) -> fallback B" % (cov["n_analysis"] - cov["clips_ge2_raters_any_answer"]))
    judge_ok = (cov["covered"] >= B_MIN_COVERED) if path == "B" else True
    kappa_ok = (cov["double_rated"] >= B_MIN_DOUBLE) if path == "B" else True
    qc_diff = [r for r, q in qc.items() if q["status"] != q["status_without_exposed7"] and "incomplete" not in q["status"] + q["status_without_exposed7"]]
    if qc_diff:
        flags.append("REPORT TO the authors FIRST (D-561): QC verdict differs with vs without the 7 exposed QC clips for rater(s) %s" % qc_diff)
    for r, q in qc.items():
        if q["status"] == "excluded" and q["sensitive_cant_tell"]:
            flags.append("REPORT TO the authors FIRST (D-557 item 3): rater %s is at the exclusion line and has cant_tell on %s" % (r, q["sensitive_cant_tell"]))
    if any(q["status"] == "qc_incomplete" for q in qc.values()):
        flags.append("raters with incomplete QC are NOT counted (D-564 last bullet) unless --count-incomplete-qc: %s" % [r for r, q in qc.items() if q["status"] == "qc_incomplete"])
    # practice-clip visibility state per rater (timestamps only; D-557 add. 2-5, D-553 add. 2)
    pstate = {}
    for r in sorted(A["annotators"], key=int):
        p = [x for x in practice if x["rater"] == r]
        pstate[r] = practice_state(r, p)
    flags += [f for r, s in pstate.items() for f in s.get("flags", [])]
    per_rater = {}
    for r in sorted(A["annotators"], key=int):
        per_rater[r] = dict(kept=sum(1 for (rr, _) in kept if rr == r),
                            kept_analysis=sum(1 for (rr, c) in kept if rr == r and L[c]["role"] == "analysis"),
                            kept_qc=sum(1 for (rr, c) in kept if rr == r and L[c]["role"] != "analysis"),
                            counted_in_readout=r in raters,
                            dropped=dict(Counter({k[1]: v for k, v in drops.items() if k[0] == r})))
    unk = {k[0]: v for k, v in drops.items() if k[0] not in A["annotators"]}
    return dict(kept=kept, qc=qc, raters=sorted(raters, key=int), cov=cov, path=path, path_note=path_note,
                gate_judged=judge_ok, kappa_reportable=kappa_ok, per_rater=per_rater, pstate=pstate, flags=flags,
                n_dup_pairs_with_differing_answers=ndup_diff, stop=stop, per=per, valid=valid,
                drops_unassigned_rater=unk)


def practice_state(r, p):
    """D-553 add. 2 four states; D-557 add. 5 uses first_at as well as answered_at. Timestamps only, answers never read."""
    fl = []
    if r in MANUAL_PRACTICE_STATE:
        base = MANUAL_PRACTICE_STATE[r]
    else:
        base = None
    if not p:
        return dict(state=base or "no_%s_row_in_input" % PRACTICE_CHANGED_ITEM, flags=fl)
    x = p[-1]
    a, f = x["answered_at"], x["first_at"]
    if a is None:
        return dict(state=base or "unknown (no answered_at on the practice row)", flags=fl)
    new_ver = x["page_ver"] in NEW_VERS
    if a < NEW_ANSWER_LIVE_UTC:
        st = "saw_old_answer_not_corrected"
        if new_ver:
            fl.append("STOP (D-557 add. 4): rater %s practice row before 12:20:03Z but page_ver %s is a new-page version" % (r, x["page_ver"]))
    elif f is not None and f < NEW_ANSWER_LIVE_UTC:
        st = "saw_old_answer_then_corrected (first_at %s, answered_at %s)" % (f.isoformat(), a.isoformat())
    else:
        st = "saw_new_answer_only" + ("" if new_ver else " (old tab: new answer, no note; D-557 add. 2)")
    return dict(state=(base + " | data-derived: " + st) if base else st, flags=fl)


# ---------------------------------------------------------------- statistics (full mode only) -- copied from tools/exp003c/summary.py (same formulas)
def rankavg(x):
    _, inv, cnt = np.unique(np.asarray(x, float), return_inverse=True, return_counts=True)
    return ((np.cumsum(cnt) - cnt) + (cnt + 1) / 2.0)[inv]


def _pear(a, b):
    a, b = a - a.mean(), b - b.mean()
    d = math.sqrt(float((a * a).sum() * (b * b).sum()))
    return float((a * b).sum()) / d if d > 0 else math.nan


def _partial(rxy, rxz, ryz):
    d = (1 - rxz * rxz) * (1 - ryz * ryz)
    return (rxy - rxz * ryz) / math.sqrt(d) if d > 0 else math.nan


def st_triple(M, H, F):    # summary.py st_triple; partial Spearman rho(M,H|F) = EXP-003 rule 1 (a), v3_plan sec. 4 (a)
    rM, rH, rF = rankavg(M), rankavg(H), rankavg(F)
    mh, mf, hf = _pear(rM, rH), _pear(rM, rF), _pear(rH, rF)
    return {"rho_M_H": mh, "rho_M_F": mf, "rho_H_F": hf, "partial_M_H_given_F": _partial(mh, mf, hf)}


def ns_basis(u, kn):
    K = len(kn)
    with np.errstate(invalid="ignore", divide="ignore"):
        def d(k):
            return (np.maximum(u - kn[k], 0) ** 3 - np.maximum(u - kn[K - 1], 0) ** 3) / (kn[K - 1] - kn[k])
        dl = d(K - 2)
        return np.stack([np.ones_like(u), u] + [d(k) - dl for k in range(K - 2)], 1)


def st_spline(M, H, F):    # summary.py st_spline; PROTOCOL v3 / D-158 primary (a)
    if not (F > 0).all():
        return {"spline5_rho": math.nan}
    lx = np.log(F)
    kn = np.quantile(lx, [0, .2, .4, .6, .8, 1])
    span = kn[-1] - kn[0]
    if not span > 0:
        return {"spline5_rho": math.nan}
    X = ns_basis((lx - kn[0]) / span, (kn - kn[0]) / span)
    if not np.isfinite(X).all():
        return {"spline5_rho": math.nan}
    res = [y - X @ np.linalg.lstsq(X, y, rcond=None)[0] for y in (rankavg(M), rankavg(H))]
    return {"spline5_rho": _pear(res[0], res[1])}


def st_pair(X, Y):
    return {"rho": _pear(rankavg(X), rankavg(Y))}


def r4(x):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else round(float(x), 4)


def boot_idx(n, seed=0):   # = tools/exp002/sel/a1_pool_readout.py boot_idx with NBOOT=10000
    return np.random.default_rng(seed).integers(0, n, size=(NBOOT, n))


def cluster_boot(tids, fn, *cols, min_clips=5, min_tasks=3):   # summary.py cluster_boot
    tids = list(tids)
    tasks = sorted(set(tids))
    n, T = len(tids), len(tasks)
    if n < min_clips or T < min_tasks:
        return {"skipped": "n_clips=%d n_tasks=%d below minimum (%d, %d)" % (n, T, min_clips, min_tasks), "n_clips": n, "n_tasks": T}
    pos = {t: i for i, t in enumerate(tasks)}
    ti = np.array([pos[t] for t in tids])
    cols = [np.asarray(c, float) for c in cols]
    point = fn(*cols)
    keys = list(point)
    idx = boot_idx(T)
    B = np.full((len(idx), len(keys)), np.nan)
    ar = np.arange(n)
    for b in range(len(idx)):
        sel = np.repeat(ar, np.bincount(idx[b], minlength=T)[ti])
        r = fn(*(c[sel] for c in cols))
        B[b] = [r[k] for k in keys]
    out = {"n_clips": n, "n_tasks": T}
    for i, k in enumerate(keys):
        v = B[:, i][~np.isnan(B[:, i])]
        out[k] = {"point": r4(point[k]), "ci95": [r4(np.percentile(v, 2.5)), r4(np.percentile(v, 97.5))] if len(v) else None,
                  "n_nan_boot": int(len(B) - len(v))}
    return out


def kappa_bin(x, y):   # summary.py kappa_bin
    x, y = np.asarray(x, float), np.asarray(y, float)
    if not len(x):
        return None
    po = float(np.mean(x == y))
    pe = float(np.mean(x) * np.mean(y) + (1 - np.mean(x)) * (1 - np.mean(y)))
    return round((po - pe) / (1 - pe), 4) if pe < 1 else None


def load_clips():
    C = {}
    for l in open(CLIPS_PATH):
        if l.strip():
            r = json.loads(l)
            C[r["item_code"]] = r
    return C


def gate_block(rows):
    """rows: list of dict(task_id, M, H, F). Gate (a)(b) of v3_plan sec. 4."""
    t = [r["task_id"] for r in rows]
    M = np.array([r["M"] for r in rows], float)
    H = np.array([r["H"] for r in rows], float)
    F = np.array([r["F"] for r in rows], float)
    tri = cluster_boot(t, st_triple, M, H, F)
    spl = cluster_boot(t, st_spline, M, H, F)
    out = {"n_clips": len(rows), "partial_triple": tri, "spline5": spl}
    if "skipped" not in tri:
        p = tri["partial_M_H_given_F"]
        out["a_partial_pass"] = bool(p["point"] is not None and p["point"] > 0 and p["ci95"] and p["ci95"][0] > 0)   # >0 and CI excludes 0
    if "skipped" not in spl:
        s = spl["spline5_rho"]
        out["a_spline5_pass"] = bool(s["point"] is not None and s["point"] > 0 and s["ci95"] and s["ci95"][0] > 0)
    return out


def agreement(valid, C, L, exclude=frozenset()):
    """Measurer 'fit' = pack pass and measure_status ok (EXP-003 rule 3 / v3_plan sec. 4); human fit = all valid answers fit,
    unfit = all valid answers unfit; mixed listed separately, not in kappa."""
    n11 = n10 = n01 = n00 = mixed = 0
    x, y = [], []
    for c, v in valid.items():
        if not v or c in exclude:
            continue
        a = {ans for _, ans in v}
        if len(a) > 1:
            mixed += 1
            continue
        h = 1 if a == {"fit"} else 0
        m = 1 if (C[c]["pass"] is True and C[c].get("measure_status") == "ok") else 0
        x.append(h); y.append(m)
        n11 += h and m; n10 += h and not m; n01 += (not h) and m; n00 += (not h) and (not m)
    n = len(x)
    return dict(n=n, mixed_listed_separately=mixed, human_fit_measurer_fit=int(n11), human_fit_measurer_not=int(n10),
                human_unfit_measurer_fit=int(n01), human_unfit_measurer_not=int(n00),
                agreement_rate=r4((n11 + n00) / n) if n else None, cohen_kappa=kappa_bin(y, x) if n else None)


def interrater(valid, kept=None):
    """Cohen kappa on double-rated analysis clips (cant_tell removed). A clip with 3 or more valid answers contributes the two
    with the earliest answered_at (D-591: "with 3 or more, take the two with the earliest answered_at"); a row without answered_at ranks after
    any row with one, ties go to the lower rater id. The two raters of a clip are ordered by id. `kept` (classify's rows,
    keyed (rater, clip), field "t") is needed only when such a clip exists. Fixed 2026-11-10 before any readout (D-591 add. 3):
    the earlier code took the first two by rater id."""
    a, b = [], []
    n3 = 0
    for c, v in valid.items():
        d = {}
        for r, ans in v:
            d.setdefault(r, 1 if ans == "fit" else 0)
        rs = sorted(d, key=int)
        if len(rs) > 2:
            n3 += 1
            if kept is None:
                raise ValueError("a clip has 3 or more valid answers: the kept rows are needed for answered_at")

            def when(r, c=c):
                t = kept[(r, c)]["t"]
                return (t is None, t or dt.datetime.min.replace(tzinfo=dt.timezone.utc), int(r))
            rs = sorted(sorted(rs, key=when)[:2], key=int)
        if len(rs) >= 2:
            a.append(d[rs[0]]); b.append(d[rs[1]])
    n = len(a)
    k = kappa_bin(a, b) if n else None
    return dict(n_double=n, clips_with_3plus_valid=n3, cohen_kappa=k, raw_agreement=r4(float(np.mean(np.array(a) == np.array(b)))) if n else None,
                low_confidence=bool(k is not None and k < KAPPA_LOW))


def full(args, L, S, C):
    valid = S["valid"]
    rows = []
    for c, v in valid.items():
        if v:
            h = sum(1 for _, a in v if a == "fit") / len(v)         # v3_plan sec. 4: H = share of 'fit'; cant_tell dropped; single valid -> 0/1 (B sec. 3)
            rows.append(dict(item=c, task_id=L[c]["task_id"], M=C[c]["M"], H=h, F=C[c]["F_peak"]))
    out = {"path": S["path"], "n_H_clips": len(rows)}
    min_note = None
    if S["path"] == "B" and not S["gate_judged"]:
        out["gate"] = "NOT JUDGED (B: covered analysis clips %d < %d); descriptive only" % (S["cov"]["covered"], B_MIN_COVERED)
    g_all = gate_block(rows)
    g_no11 = gate_block([r for r in rows if r["item"] not in HARD11])    # D-557: with and without the 11 hard-to-see clips
    # (b): |rho(M,F)| < 0.5 on all 280 analysis clips (answer-free; D-158 / line 4585 of DECISIONS) and on the covered clips
    ana = [c for c in L if L[c]["role"] == "analysis"]
    b_all = cluster_boot([L[c]["task_id"] for c in ana], st_pair, [C[c]["M"] for c in ana], [C[c]["F_peak"] for c in ana])
    b_cov = cluster_boot([r["task_id"] for r in rows], st_pair, [r["M"] for r in rows], [r["F"] for r in rows])
    def bpass(b):
        return bool(b["rho"]["point"] is not None and abs(b["rho"]["point"]) < 0.5) if "skipped" not in b else None
    out["gate_all_covered"] = g_all
    out["gate_without_hard11"] = g_no11
    out["b_rho_M_F_280_analysis"] = b_all
    out["b_rho_M_F_covered"] = b_cov
    out["b_pass_280"] = bpass(b_all)
    out["b_pass_covered"] = bpass(b_cov)
    judged = not (S["path"] == "B" and not S["gate_judged"])
    if judged and "a_partial_pass" in g_all and out["b_pass_280"] is not None:
        out["gate_pass_v3plan_partial"] = bool(g_all["a_partial_pass"] and out["b_pass_280"])        # literal v3_plan sec. 4 (a)(b)
        if "a_spline5_pass" in g_all:
            out["gate_pass_protocol_v3_spline5"] = bool(g_all["a_spline5_pass"] and out["b_pass_280"])  # PROTOCOL v3 / D-158 (a)
            out["gate_definitions_diverge"] = out["gate_pass_v3plan_partial"] != out["gate_pass_protocol_v3_spline5"]
    out["agreement_all"] = agreement(valid, C, L)
    out["agreement_without_hard11"] = agreement(valid, C, L, HARD11)
    ir = interrater(valid, S["kept"])
    out["inter_rater_all_double"] = ir
    out["inter_rater_without_hard11"] = interrater({c: v for c, v in valid.items() if c not in HARD11}, S["kept"])
    if S["path"] == "B" and not S["kappa_reportable"]:
        out["inter_rater_reported"] = "not estimable (B: double-rated %d < %d)" % (S["cov"]["double_rated"], B_MIN_DOUBLE)
    else:
        out["inter_rater_reported"] = ir
    # D-557 item 2: cant_tell share per rater, by practice-visibility state (describe only)
    sh = {}
    for r in S["raters"]:
        n = sum(1 for (rr, c), x in S["kept"].items() if rr == r and L[c]["role"] == "analysis")
        k = sum(1 for (rr, c), x in S["kept"].items() if rr == r and L[c]["role"] == "analysis" and x["ans"] == "cant_tell")
        sh[r] = dict(state=S["pstate"][r]["state"], n_analysis_rows=n, n_cant_tell=k)
    out["cant_tell_by_rater_and_practice_state"] = sh
    return out


# ---------------------------------------------------------------- rendering
def render_structure(args, S, files, synthetic, cutoff):
    q = []
    q.append("H300 V3 readout, mode=structure, input=%s, cutoff=%s" % ("SYNTHETIC" if synthetic else "REAL", cutoff.isoformat()))
    for f in files:
        q.append("  file %s sha256=%s" % (f, sha256(f)[:16]))
    q.append("allow_missing_answered_at=%s count_incomplete_qc=%s" % (args.allow_missing_answered_at, args.count_incomplete_qc))
    q.append("rows kept (one per rater x clip): %d  | duplicate pairs with differing answers: %d" % (len(S["kept"]), S["n_dup_pairs_with_differing_answers"]))
    q.append("per rater: kept(analysis/qc) | counted | dropped reasons")
    for r, p in S["per_rater"].items():
        q.append("  rater %s: kept %d (%d/%d) | counted=%s | dropped %s" % (r, p["kept"], p["kept_analysis"], p["kept_qc"], "yes" if p["counted_in_readout"] else "NO", p["dropped"] or "{}"))
    if S["drops_unassigned_rater"]:
        q.append("  rows with unknown/missing rater id: %s" % S["drops_unassigned_rater"])
    q.append("QC per rater (qc_right->fit, qc_wrong->unfit, cant_tell=wrong; >=%d wrong -> excluded):" % QC_WRONG_EXCLUDE)
    for r, v in S["qc"].items():
        q.append("  rater %s: n QC answered %d/%d, n wrong %d, excluded %s%s | without the 7 exposed: %d wrong of %d -> %s | wrong clips %s" % (
            r, v["n_qc_answered"], v["n_qc_assigned"], v["n_wrong"], "YES" if v["status"] == "excluded" else "no",
            " (QC incomplete)" if v["status"] == "qc_incomplete" else "", v["n_wrong_without_exposed7"], v["n_qc_without_exposed7"],
            v["status_without_exposed7"], [c for c, _ in v["wrong"]]))
    c = S["cov"]
    q.append("coverage (analysis clips, after exclusions): n_analysis=%d  covered(>=1 valid non-cant_tell)=%d  double-rated(>=2 valid)=%d" % (c["n_analysis"], c["covered"], c["double_rated"]))
    q.append("  clips with >=2 counted raters (any answer)=%d  zero raters=%d  single valid=%d" % (c["clips_ge2_raters_any_answer"], c["clips_zero_raters"], c["clips_single_valid"]))
    q.append("  clips removed for cant_tell=%d (cant_tell answers=%d)  clips lost due to exclusions=%d  covered before exclusions=%d" % (c["removed_for_cant_tell"], c["cant_tell_answers"], c["clips_lost_due_to_exclusions"], c["covered_before_exclusions"]))
    q.append("  sensitivity, if incomplete-QC raters were counted: covered=%d double=%d" % (c["covered_if_incomplete_qc_counted"], c["double_if_incomplete_qc_counted"]))
    q.append("readout path: %s (%s)" % (S["path"], S["path_note"]))
    q.append("  B minimums: covered>=%d -> gate %s; double>=%d -> inter-rater kappa %s" % (B_MIN_COVERED, "judgeable" if S["gate_judged"] else "NOT judged", B_MIN_DOUBLE, "reportable" if S["kappa_reportable"] else "not estimable"))
    q.append("practice clip %s visibility state per rater (timestamps only):" % PRACTICE_CHANGED_ITEM)
    for r, v in S["pstate"].items():
        q.append("  rater %s: %s" % (r, v["state"]))
    q.append("flags:")
    for f in S["flags"] or ["(none)"]:
        q.append("  - " + f)
    return "\n".join(q) + "\n"


def render_full(res, S):
    def ci(b, k):
        v = b[k]
        return "%s [%s, %s]" % (v["point"], v["ci95"][0], v["ci95"][1]) if v["ci95"] else "%s [n/a]" % v["point"]
    g = res["gate_all_covered"]
    md = ["# H300 V3 readout (full)", "", "path %s; H clips %d; covered %d; double-rated %d" % (res["path"], res["n_H_clips"], S["cov"]["covered"], S["cov"]["double_rated"]), ""]
    if "gate" in res:
        md.append("**Gate: " + res["gate"] + "**\n")
    md.append("| statistic | all covered | without 11 hard clips |\n|---|---|---|")
    g2 = res["gate_without_hard11"]
    for name, key, blk in (("(a) partial Spearman rho(M,H|F) [v3_plan sec.4]", "partial_M_H_given_F", "partial_triple"), ("(a) spline5 rho(M,H|log F) [PROTOCOL v3]", "spline5_rho", "spline5")):
        md.append("| %s | %s (n=%s) | %s (n=%s) |" % (name, ci(g[blk], key) if "skipped" not in g[blk] else "skipped", g["n_clips"], ci(g2[blk], key) if "skipped" not in g2[blk] else "skipped", g2["n_clips"]))
    md.append("| (b) rho(M,F), 280 analysis clips | %s | - |" % (ci(res["b_rho_M_F_280_analysis"], "rho") if "skipped" not in res["b_rho_M_F_280_analysis"] else "skipped"))
    md.append("| (b) rho(M,F), covered clips | %s | - |" % (ci(res["b_rho_M_F_covered"], "rho") if "skipped" not in res["b_rho_M_F_covered"] else "skipped"))
    md.append("")
    for k in ("gate_pass_v3plan_partial", "gate_pass_protocol_v3_spline5", "gate_definitions_diverge"):
        if k in res:
            md.append("- %s: %s" % (k, res[k]))
    md.append("- (a)/(b) pass flags: a_partial=%s a_spline5=%s b_280=%s" % (g.get("a_partial_pass"), g.get("a_spline5_pass"), res["b_pass_280"]))
    md.append("")
    for nm in ("agreement_all", "agreement_without_hard11"):
        a = res[nm]
        md.append("- %s: n=%s mixed(separate)=%s agreement=%s kappa=%s 2x2(h_fit/m_fit,h_fit/m_not,h_unfit/m_fit,h_unfit/m_not)=%s,%s,%s,%s" % (
            nm, a["n"], a["mixed_listed_separately"], a["agreement_rate"], a["cohen_kappa"], a["human_fit_measurer_fit"], a["human_fit_measurer_not"], a["human_unfit_measurer_fit"], a["human_unfit_measurer_not"]))
    ir = res["inter_rater_reported"]
    md.append("- inter-rater: %s" % (ir if isinstance(ir, str) else "n_double=%s kappa=%s raw agreement=%s%s" % (ir["n_double"], ir["cohen_kappa"], ir["raw_agreement"], " -> note: gate judgement low confidence (kappa<0.4)" if ir["low_confidence"] else "")))
    md.append("- cant_tell by rater and practice state: " + json.dumps(res["cant_tell_by_rater_and_practice_state"], ensure_ascii=False))
    return "\n".join(md) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--returns", nargs="+", required=True)
    ap.add_argument("--mode", choices=("structure", "full"), required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--allow-missing-answered-at", action="store_true", help="keep rows whose source lacks answered_at (default: drop and count)")
    ap.add_argument("--cutoff", default=READOUT_UTC.isoformat(), help="answered_at must be <= this (aware ISO); default 11-12 00:00 UTC+8 (D-590)")
    ap.add_argument("--count-incomplete-qc", action="store_true", help="count raters whose QC is unfinished and has <2 wrong (default: not counted, D-564)")
    ap.add_argument("--extra-known-ver", nargs="*", default=[], help="page_ver values checked against the deploy table")
    args = ap.parse_args()
    cutoff, why = parse_ts(args.cutoff)
    if cutoff is None:
        sys.exit("bad --cutoff (%s)" % why)
    assert hashlib.md5(open(LIST_PATH, "rb").read()).hexdigest() == LIST_MD5, "h300_list.jsonl md5 changed"
    L, A = load_inputs()
    files = expand_paths(args.returns)
    rows = load_rows(files)
    synthetic = bool(rows) and all(r[3].get("_synthetic") is True for r in rows)
    if args.mode == "full" and not synthetic and dt.datetime.now(dt.timezone.utc) < cutoff:
        sys.exit("REFUSED: full mode on real data before the cutoff/readout time %s (pre-registration: nobody computes statistics earlier)." % cutoff.isoformat())
    S = structure(args, L, A, rows, cutoff)
    txt = render_structure(args, S, files, synthetic, cutoff)
    out = args.out or os.path.join(os.path.dirname(os.path.abspath(__file__)), "out_%s_%s" % (args.mode, dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")))
    os.makedirs(out, exist_ok=True)
    sj = {k: S[k] for k in ("raters", "cov", "path", "path_note", "gate_judged", "kappa_reportable", "per_rater", "pstate", "flags", "qc", "n_dup_pairs_with_differing_answers", "stop")}
    sj["input"] = "SYNTHETIC" if synthetic else "REAL"
    atomic_write(os.path.join(out, "structure.json"), json.dumps(sj, ensure_ascii=False, indent=1, default=str))
    atomic_write(os.path.join(out, "structure.txt"), txt)
    sys.stdout.write(txt)
    if S["stop"]:
        sys.stdout.write("STOP: unseen page_ver, see flags. Not continuing.\n")
        sys.exit(3)
    if args.mode == "full":
        C = load_clips()
        res = full(args, L, S, C)
        res["input"] = "SYNTHETIC" if synthetic else "REAL"
        atomic_write(os.path.join(out, "full.json"), json.dumps(res, ensure_ascii=False, indent=1, default=str))
        md = render_full(res, S)
        if synthetic:
            md = "**SYNTHETIC DATA, test only**\n\n" + md
        atomic_write(os.path.join(out, "full.md"), md)
        sys.stdout.write(md)
    print("out:", out)


if __name__ == "__main__":
    main()
