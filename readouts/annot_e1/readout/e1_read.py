#!/usr/bin/env python3
"""E1 blind two-arm human comparison: pre-registered readout (written 2026-11-11, before any E1 answer exists; adapted 2026-11-12 to
addenda 3 and 4, the "light" design, before research had seen any E1 answer (addendum 4: annotator 1 had already answered 47 clips
under the earlier list; they count like any other answer of annotator 1): one designated annotator per task judges every clip of it,
12 cross-check tasks get a second annotator, T2V anchors cancelled, annotators 1, 4, 6; the list is the addendum-4 file).

usage: python3 -I e1_read.py --returns <dir|file> [...] --mode structure|full --item-map ITEMS.jsonl --assign e1_assign_light.json --out DIR
         [--draw e1_draw.json] [--qc-map QC.jsonl] [--final-export] [--extra-known-ver V ...] [--m014 FILE] [--indep-measurer FILE]

  structure : counts only. Never computes or prints any score, answer distribution, agreement or statistic of answers.
  full      : spec sec. 5 + 6 as changed by addendum 3. On real data refuses unless every required item (item map minus the T2V
              items: 191) has a valid answer of its designated annotator (or --final-export on the last export), and refuses to
              run twice (read once). Synthetic input (every row has "_synthetic": true) is exempt.

Spec = docs/annotation/E1_BLIND_TWO_ARMS_v1_1111.md. "S5" / "S6" below = its sections 5 / 6; "A3" = its addendum 3, which replaces
S4, the scoring rule of S5, and parts of S6 (S5 page_ver / void / earliest-answer rules and the S6 primary algorithm are unchanged);
addendum 4 regenerates the list (new sha256) and keeps the A3 readout rules.
Only (annotator, item) combinations on the --assign list count: the designated annotator ("primary" in the list) feeds the readout,
the cross-check second annotator feeds inter-rater agreement and sensitivity (b) only.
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
DRAW_DEFAULT = R + "/readouts/annot_e1/draw/e1_draw.json"                # S2 (draw)
M014_DEFAULT = R + "/exp/results/EXP-083/per_clip_m014.jsonl"                          # S6 last descriptive bullet

# ------------------------------------------------------------------ constants (each with its spec section)
TASK_MAIN = "e1blind"                                  # S5; confirmed 2026-11-11T17:2xZ on the self-test export (ANNOT-returns/20261112, sha256 2427eabed203...): annotator 10's three main rows carry task "e1blind"
TASK_PRACTICE = ("e1blind_practice", "e1blind_selftest")   # S5 + addendum 1: practice (e1blind_practice) / self-test rows never enter the readout (task-name prefixes); the self-test export has one e1blind_practice row
PAGE_VERS = {"e1b-1"}   # S5: filled on 2026-11-11 before the page opens. The page stamps a fixed "e1b-1" that later deploys do not change; all four self-test rows carry it. Any other value -> exit 3
ANNOTATORS = {"1", "4", "6"}                           # A3 (replaces S4 / S5 "1, 5, 6"): only annotators 1, 4, 6 count; 5 no longer judges E1. The A3 two-rater fallback list (1, 6) is a subset and passes
N_CROSS = 12                                           # A3: 12 cross-check tasks (also in the 1 / 6 fallback: 2 directions x 6)
ASSIGN_SHA256_REG = "b5608b58c9b19111b2293b4d9cc620b05e63e6e2460cff40eff5b9d18d51da67"  # addendum 4 (replaces the A3 list 02e6d3c9...): registered sha256 of e1_assign_light.json; another file is flagged, not refused. Only the list's `tasks` (+ raters, draw_sha256, n_items_formal, n_cross_tasks) are read; the A4 extra fields are ignored
# S3 / S5: the three options. Keys = raw answer strings after strip().lower(); EDIT once the page's strings are known.
ANSWER_MAP = {
    "match": "agree", "agree": "agree", "consistent": "agree", "一致": "agree",            # addendum 1: verdict values match / mismatch / cant_tell
    "mismatch": "disagree", "disagree": "disagree", "inconsistent": "disagree", "不一致": "disagree",
    "cant_tell": "cant_tell", "cannot_tell": "cant_tell", "can't tell": "cant_tell", "看不出": "cant_tell",
}
NBOOT = 10000                                          # S6: task-paired bootstrap, 10,000 resamples
BOOT_SEED = 0                                          # S6: seed 0
CI_PCT = (2.5, 97.5)                                   # S6: percentile method, 95% (numpy 'linear' interpolation, unrounded)
MIN_COMPLETE_TASKS = 80                                # S6 + A3: fewer tasks whose clips all have a designated answer -> "not_completed"
LAST_EXPORT = "20261116"                               # S6 + A3: the latest export (11-16); --final-export on an incomplete export needs it in a returns path
ARMS = ("recon", "simonly", "both", "t2v")             # S7: item-map arm labels; A3: the map still carries the 20 T2V items, which are never required or scored
M014_ROWS = {"recon": "Reconciliation (Unseen)", "simonly": "Simulation-only (Unseen)"}   # S6 last descriptive bullet (EXP-083 rows)
M014_FIELDS = ("m014_pass", "pass_e")


# ------------------------------------------------------------------ small utils (conventions from h300_v3_read.py)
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
    """ISO 8601 -> (aware UTC datetime, reason); reason in {None,'missing','naive','unparseable'}."""
    if s is None or s == "":
        return None, "missing"
    try:
        t = dt.datetime.fromisoformat(str(s).replace("Z", "+00:00"))
    except ValueError:
        return None, "unparseable"
    if t.tzinfo is None:
        return None, "naive"
    return t.astimezone(dt.timezone.utc), None


def _val(e):
    """Addendum 1: the answer field is called 'verdict'; the export wraps it in 'answer'. Accept either name."""
    v = e.get("verdict")
    return v if v is not None else e.get("answer")


def extract_answer(r, item):
    a = r.get("answer")
    if isinstance(a, list):
        c = [e for e in a if isinstance(e, dict) and e.get("item_code") == item] or [e for e in a if isinstance(e, dict)]
        a = _val(c[-1]) if c else None
    elif isinstance(a, dict):
        a = _val(a)
    if a is None:
        a = r.get("verdict")
    return a.strip().lower() if isinstance(a, str) else None


def rater_of(r):
    for k in ("annotator", "annotator_id"):
        if r.get(k) not in (None, ""):
            return str(r[k]).strip()
    a = r.get("answer")
    if isinstance(a, list) and a and isinstance(a[0], dict) and a[0].get("annotator_id") not in (None, ""):
        return str(a[0]["annotator_id"]).strip()
    return None


def is_void(v):
    """S5: void = the site marked the answer void. None / False / 0 / '' / '0' / 'false' mean not void."""
    if v is None or v is False or v == 0 or v == "":
        return False
    if isinstance(v, str) and v.strip().lower() in ("0", "false", "no", "none", "null"):
        return False
    return True


def expand_paths(paths):
    out = []
    for p in paths:
        if os.path.isdir(p):
            if os.path.exists(os.path.join(p, "submissions.jsonl")):
                out.append(os.path.join(p, "submissions.jsonl"))
            else:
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


def die(code, msg):
    sys.stderr.write(msg.rstrip() + "\n")
    sys.stdout.flush()
    sys.exit(code)


# ------------------------------------------------------------------ draw + item map (S2, S7)
def load_draw(path):
    d = json.load(open(path))
    tasks = d["tasks"]
    if len({t["task"] for t in tasks}) != len(tasks):
        die(4, "draw: duplicate task ids")
    anc = {t["task"] for t in tasks if t.get("t2v_anchor")}
    if anc != set(d["anchors"]):
        die(4, "draw: anchors list differs from t2v_anchor flags")
    n_items = sum((1 if t["same_clip"] else 2) + (1 if t.get("t2v_anchor") else 0) for t in tasks)
    if n_items != d["n_items"]:
        die(4, "draw: n_items %s != computed %s" % (d["n_items"], n_items))
    return d


def load_item_map(path, draw):
    """Validate the item map against the draw (S2 same-clip / anchors, S3 same reference file, S7 fields). Exit 4 on any violation.
    Addendum 2: a task the draw marks same_clip=false MAY be listed as one 'both' item (two byte-identical files); it is then a
    same-clip task everywhere and goes into same_clip_overrides. The reverse (draw same_clip=true, two separate items) is an error.
    Returns (imap, tinfo, same_clip_overrides)."""
    rows = [json.loads(l) for l in open(path) if l.strip()]
    need = ("item_code", "task", "arm", "clip_sha256", "ref_sha256")
    imap, by_task = {}, defaultdict(lambda: defaultdict(list))
    for r in rows:
        for k in need:
            if r.get(k) in (None, ""):
                die(4, "item map: row missing %s: %s" % (k, r.get("item_code")))
        if r["arm"] not in ARMS:
            die(4, "item map: bad arm %r" % r["arm"])
        if r["item_code"] in imap:
            die(4, "item map: duplicate item_code %s" % r["item_code"])
        imap[r["item_code"]] = r
        by_task[r["task"]][r["arm"]].append(r["item_code"])
    dt_ = {t["task"]: t for t in draw["tasks"]}
    if set(by_task) != set(dt_):
        die(4, "item map: task set differs from the draw (extra %s, missing %s)" % (sorted(set(by_task) - set(dt_))[:3], sorted(set(dt_) - set(by_task))[:3]))
    tinfo, overrides = {}, []
    for t, d in dt_.items():
        a = by_task[t]
        want = {"both": 1} if d["same_clip"] else {"recon": 1, "simonly": 1}
        if d.get("t2v_anchor"):
            want["t2v"] = 1
        have = {k: len(v) for k, v in a.items()}
        same = bool(d["same_clip"])
        if have != want:
            alt = {"both": 1, **({"t2v": 1} if d.get("t2v_anchor") else {})}
            if (not d["same_clip"]) and have == alt:       # addendum 2: draw says two clips, the map says one 'both' item
                same = True
                overrides.append(t)
            else:
                die(4, "item map: task %s has arms %s, draw requires %s" % (t, have, want))
        if same:
            rc = sc = a["both"][0]
        else:
            rc, sc = a["recon"][0], a["simonly"][0]
            if imap[rc]["ref_sha256"] != imap[sc]["ref_sha256"]:
                die(4, "item map: task %s reference sha256 differs between the two arms (S3)" % t)   # S3 / S7 check
            if imap[rc]["clip_sha256"] == imap[sc]["clip_sha256"]:
                die(4, "item map: task %s two arms share one clip sha256 but the draw says different clips (S2)" % t)
        tinfo[t] = dict(recon=rc, simonly=sc, same_clip=same, t2v=(a["t2v"][0] if "t2v" in a else None), cls=d["cls"])
    overrides = sorted(overrides)
    if len(imap) != draw["n_items"] - len(overrides):
        die(4, "item map: %d items, draw says %d minus %d same-clip overrides (S2, addendum 2)" % (len(imap), draw["n_items"], len(overrides)))
    return imap, tinfo, overrides


# ------------------------------------------------------------------ assignment list (A3, A4)
def mixed_designated(tinfo, primary):
    """A3: tasks whose two clips have different designated annotators. A per-task list (one primary per task) cannot produce one;
    kept so that a later per-item reassignment is listed and also read without (S6 / A3)."""
    return sorted(t for t, d in tinfo.items() if not d["same_clip"] and primary.get(d["recon"]) != primary.get(d["simonly"]))


def load_assign(path, draw_path, draw, imap, tinfo):
    """A3 / A4 list {raters, draw_sha256, n_items_formal, n_cross_tasks, tasks: [{task, cls, n_items, primary, second}]}; other top-level
    fields are ignored. Required items = item map minus its T2V items (191 in the real map). Exit 4 on any violation.
    Returns dict(primary={item: annotator}, second={item: annotator} on the cross-check tasks, cross_tasks, cross_items, required, ...)."""
    try:
        a = json.load(open(path))
    except (OSError, ValueError) as e:
        die(4, "assign: cannot read %s (%s)" % (path, e))
    ent = a.get("tasks") if isinstance(a, dict) else None
    if not isinstance(ent, list):
        die(4, "assign: no tasks list")
    raters = [str(x) for x in a.get("raters") or []]
    if not raters or not set(raters) <= ANNOTATORS:
        die(4, "assign: raters %s are not a subset of the E1 annotators %s (A3)" % (raters, sorted(ANNOTATORS, key=int)))
    if a.get("draw_sha256") != sha256(draw_path):
        die(4, "assign: draw_sha256 differs from the --draw file")
    by = {}
    for e in ent:
        if e.get("task") in by:
            die(4, "assign: duplicate task %s" % e.get("task"))
        by[e.get("task")] = e
    dt_ = {t["task"]: t for t in draw["tasks"]}
    if set(by) != set(dt_):
        die(4, "assign: task set differs from the draw (extra %s, missing %s)" % (sorted(map(str, set(by) - set(dt_)))[:3], sorted(set(dt_) - set(by))[:3]))
    req = defaultdict(list)                      # A3: T2V anchors cancelled -> never required
    for i, r in imap.items():
        if r["arm"] != "t2v":
            req[r["task"]].append(i)
    primary, second, cross = {}, {}, []
    for t in sorted(by):
        e = by[t]
        p = None if e.get("primary") in (None, "") else str(e["primary"])
        s = None if e.get("second") in (None, "") else str(e["second"])
        if e.get("cls") != dt_[t]["cls"]:
            die(4, "assign: task %s class %r, the draw says %r" % (t, e.get("cls"), dt_[t]["cls"]))
        if p not in raters:
            die(4, "assign: task %s designated annotator %r not in raters %s" % (t, p, raters))
        if s is not None and (s not in raters or s == p):
            die(4, "assign: task %s second annotator %r not in raters or equal to the designated one" % (t, s))
        if e.get("n_items") != len(req[t]):
            die(4, "assign: task %s n_items %r but the item map has %d non-T2V items for it (A3)" % (t, e.get("n_items"), len(req[t])))
        for i in req[t]:
            primary[i] = p
            if s is not None:
                second[i] = s
        if s is not None:
            cross.append(t)
    if a.get("n_items_formal") != len(primary):
        die(4, "assign: n_items_formal %r != %d required items (item map minus T2V items, A3)" % (a.get("n_items_formal"), len(primary)))
    if len(cross) != N_CROSS or a.get("n_cross_tasks") != len(cross):
        die(4, "assign: %d cross-check tasks with a second annotator (header n_cross_tasks %r); A3 requires %d" % (len(cross), a.get("n_cross_tasks"), N_CROSS))
    sha = sha256(path)
    return dict(path=path, sha256=sha, registered=(sha == ASSIGN_SHA256_REG), raters=raters, primary=primary, second=second,
                cross_tasks=sorted(cross), cross_items=sorted(second), required=sorted(primary), mixed_primary_tasks=mixed_designated(tinfo, primary))


# ------------------------------------------------------------------ QC items (addendum 2): not in the item map, never in a score
QC_EXPECTED = {"match": "agree", "mismatch": "disagree"}


def load_qc_map(path, imap):
    """jsonl {item_code, expected: match|mismatch}. Codes must be disjoint from the item map. Exit 4 on any violation."""
    if not path:
        return None
    qc = {}
    for l in open(path):
        if not l.strip():
            continue
        r = json.loads(l)
        code = r.get("item_code")
        if code in (None, ""):
            die(4, "qc map: row without item_code")
        if code in qc:
            die(4, "qc map: duplicate item_code %s" % code)
        if r.get("expected") not in QC_EXPECTED:
            die(4, "qc map: item %s has unknown expected value %r (match or mismatch)" % (code, r.get("expected")))
        qc[code] = r["expected"]
    both = sorted(set(qc) & set(imap))
    if both:
        die(4, "qc map: %d item codes also in the item map, e.g. %s" % (len(both), both[:3]))
    return qc


# ------------------------------------------------------------------ row classification (S5 as changed by A3)
def assigned_role(asg, rater, item):
    """A3: 'primary' = the item's designated annotator, 'second' = its cross-check second annotator, None = not on the list."""
    if asg["primary"].get(item) == rater:
        return "primary"
    if asg["second"].get(item) == rater:
        return "second"
    return None


def classify(rows, imap, extra_vers, asg, qc=None):
    """Returns dict with: best[(rater, item)] = (t, si, ln, ans), the earliest valid answer of each (annotator, item) combination that
    is on the assignment list (A3), plus counters, drops, per-item drop reasons, flags, unknown_vers and the QC books.
    Filter order (each answer counted under the first reason that applies): practice / other task -> page_ver check (stop) -> void ->
    annotator not in {1,4,6} (row level) -> no item code -> QC item (own books) -> item not in map -> T2V item (A3) ->
    off the assignment list (A3) -> answered_at -> answer string -> later duplicate of the same annotator."""
    known = set(PAGE_VERS) | set(extra_vers)
    c = Counter()
    drops = Counter()                      # reason -> n   (main-task rows / expanded answers)
    item_drops = defaultdict(Counter)      # item -> reason -> n (designated annotator: plain; second annotator: 'second:' prefix; off_assignment)
    off_by, not_in_set_by = Counter(), Counter()   # A3: off-assignment answers per annotator; rows of annotators outside the set per id
    ignored_other, unknown_vers, unmapped = Counter(), Counter(), Counter()
    cand, cand_qc, qc_drops = [], [], Counter()
    for si, ln, f, r in rows:
        task = r.get("task")
        c["rows_total"] += 1
        if task is not None and str(task).startswith(TASK_PRACTICE):
            c["rows_practice_ignored"] += 1
            continue
        if task != TASK_MAIN:
            ignored_other[str(task)] += 1
            continue
        c["rows_main"] += 1
        if is_void(r.get("unassigned")):   # site's own top-level flag (same truthiness as void): counted only; the --assign list decides
            c["rows_main_unassigned_true"] += 1
        pv = r.get("page_ver")
        if pv not in known:
            unknown_vers[str(pv)] += 1      # S5: unregistered version -> stop (any main-task row, whatever else is wrong with it)
        if is_void(r.get("void")):
            drops["void"] += 1
            continue
        rater = rater_of(r)
        if rater not in ANNOTATORS:
            drops["annotator_not_in_set"] += 1
            not_in_set_by[str(rater)] += 1
            continue
        t, why = parse_ts(r.get("answered_at"))
        # one logical answer per item: per-entry when the answer is a list of dicts that carry item_code, else the row's item_code
        a = r.get("answer")
        if isinstance(a, list) and a and all(isinstance(e, dict) and e.get("item_code") for e in a):
            pairs = [(e["item_code"], extract_answer(r, e["item_code"])) for e in a]
        else:
            it = r.get("item_code")
            if it in (None, "") and isinstance(r.get("item_codes"), list) and len(r["item_codes"]) == 1:
                it = r["item_codes"][0]
            pairs = [(it, extract_answer(r, it))]
        for item, raw in pairs:
            if item in (None, ""):
                drops["no_item_code"] += 1
                continue
            if qc and item in qc:              # addendum 2: QC item; same filters, separate books, never in a score
                c["main_answers_on_qc_items"] += 1
                if why:
                    qc_drops["answered_at_" + why] += 1
                    continue
                qa = ANSWER_MAP.get(raw) if raw is not None else None
                if qa is None:
                    qc_drops["bad_answer"] += 1
                    continue
                cand_qc.append((t, si, ln, rater, item, qa))
                continue
            if item not in imap:
                drops["item_not_in_map"] += 1
                continue
            if imap[item]["arm"] == "t2v":      # A3: T2V anchors cancelled; answers on them enter no number, own reason
                drops["t2v_item_cancelled"] += 1
                continue
            role = assigned_role(asg, rater, item)
            if role is None:                   # A3: (annotator, item) not on the list -> enters no number, counted separately
                drops["off_assignment"] += 1
                off_by[rater] += 1
                item_drops[item]["off_assignment"] += 1
                continue
            pre = "" if role == "primary" else "second:"
            if why:
                drops["answered_at_" + why] += 1
                item_drops[item][pre + "answered_at_" + why] += 1
                continue
            ans = ANSWER_MAP.get(raw) if raw is not None else None
            if ans is None:
                drops["bad_answer"] += 1
                item_drops[item][pre + "bad_answer"] += 1
                unmapped[str(raw)[:30]] += 1
                continue
            cand.append((t, si, ln, rater, item, ans))
    # S5 (unchanged by A3): earliest valid answer per (annotator, item). Only assigned combinations reach this point.
    best = {}
    for t, si, ln, rater, item, ans in sorted(cand, key=lambda x: (x[0], x[1], x[2])):
        k = (rater, item)
        if k in best:
            drops["duplicate_later_same_annotator"] += 1
            item_drops[item][("" if assigned_role(asg, rater, item) == "primary" else "second:") + "duplicate_later_same_annotator"] += 1
        else:
            best[k] = (t, si, ln, ans)
    qc_best = {}                           # (annotator, QC item) -> earliest valid answer
    for t, si, ln, rater, item, ans in sorted(cand_qc, key=lambda x: (x[0], x[1], x[2])):
        if (rater, item) in qc_best:
            qc_drops["duplicate_later_same_annotator"] += 1
        else:
            qc_best[(rater, item)] = ans
    flags = []
    if qc is None:
        flags.append("no --qc-map given: QC items are not recognised, their rows count as item_not_in_map and the QC check is skipped")
    if ignored_other:
        flags.append("rows ignored (task is neither the main task nor a practice prefix): %s" % dict(ignored_other))
    if unmapped:
        flags.append("answer strings not in ANSWER_MAP (dropped; edit the map if these are real options): %s" % dict(unmapped.most_common(5)))
    if drops.get("item_not_in_map"):
        flags.append("%d main-task answers on item codes missing from the item map (dropped)" % drops["item_not_in_map"])
    if c.get("rows_main_unassigned_true"):
        flags.append("%d main-task rows carry the site flag unassigned=true (counted only; the --assign list decides which answers count)" % c["rows_main_unassigned_true"])
    return dict(best=best, drops=drops, item_drops=item_drops, off_by=dict(off_by), not_in_set_by=dict(not_in_set_by), counters=c, flags=flags,
                unknown_vers=dict(unknown_vers), qc=qc, qc_best=qc_best, qc_drops=dict(qc_drops))


def ans_of(C, asg, item, role="primary"):
    """A3: earliest valid answer of the item's designated annotator (role 'primary') or cross-check second annotator ('second'), else None."""
    r = asg[role].get(item)
    v = C["best"].get((r, item)) if r is not None else None
    return None if v is None else v[3]


# ------------------------------------------------------------------ structure mode (counts only)
def structure(C, imap, tinfo, asg, overrides=()):
    """Counts only. Wording avoids the readout words (the designated annotator = 'primary' in the list)."""
    req, cri = asg["required"], asg["cross_items"]
    done = [i for i in req if ans_of(C, asg, i, "primary") is not None]
    sec_done = [i for i in cri if ans_of(C, asg, i, "second") is not None]
    tasks_complete = [t for t, d in tinfo.items() if all(ans_of(C, asg, i, "primary") is not None for i in {d["recon"], d["simonly"]})]
    per_ann = {}
    for a in sorted(ANNOTATORS, key=int):
        per_ann[a] = dict(designated_items_assigned=sum(1 for i in req if asg["primary"][i] == a),
                          designated_items_answered=sum(1 for i in req if asg["primary"][i] == a and (a, i) in C["best"]),
                          second_items_assigned=sum(1 for i in cri if asg["second"][i] == a),
                          second_items_answered=sum(1 for i in cri if asg["second"][i] == a and (a, i) in C["best"]),
                          off_assignment_answers_dropped=C["off_by"].get(a, 0))
    qc_cnt = None
    if C["qc"] is not None:            # counts only: how many QC items each annotator answered validly, never whether right
        qc_cnt = {a: sum(1 for (r, _) in C["qc_best"] if r == a) for a in sorted(ANNOTATORS, key=int)}
    flags = list(C["flags"])
    if not asg["registered"]:
        flags.append("assignment list sha256 %s is not the registered one (addendum 4: %s)" % (asg["sha256"], ASSIGN_SHA256_REG))
    return dict(
        assignment=dict(path=asg["path"], sha256=asg["sha256"], registered=asg["registered"]),
        same_clip_overrides=list(overrides), qc_items_with_valid_answer=qc_cnt, qc_dropped_by_reason=dict(C["qc_drops"]),
        counters=dict(C["counters"]), dropped_by_reason=dict(C["drops"]), annotator_not_in_set_rows_by_id=dict(C["not_in_set_by"]),
        rows_main_unassigned_true=C["counters"].get("rows_main_unassigned_true", 0),
        items_required=len(req), items_with_designated_answer=len(done), all_items_complete=(len(done) == len(req)),
        tasks_total=len(tinfo), tasks_complete=len(tasks_complete),
        cross_tasks=len(asg["cross_tasks"]), cross_items=len(cri), cross_items_with_second_answer=len(sec_done),
        per_annotator=per_ann, tasks_mixed_designated=list(asg["mixed_primary_tasks"]), n_tasks_mixed_designated=len(asg["mixed_primary_tasks"]),
        flags=flags,
    )


def render_structure(S, files, synthetic):
    q = ["E1 readout, mode=structure, input=%s" % ("SYNTHETIC" if synthetic else "REAL")]
    for f in files:
        q.append("  file %s sha256=%s" % (f, sha256(f)[:16]))
    A = S["assignment"]
    q.append("  assignment list %s sha256=%s (registered in addendum 4: %s)" % (A["path"], A["sha256"], "yes" if A["registered"] else "NO"))
    c = S["counters"]
    q.append("rows total %d | practice ignored %d | main-task rows %d" % (c.get("rows_total", 0), c.get("rows_practice_ignored", 0), c.get("rows_main", 0)))
    q.append("main-task rows carrying the site flag unassigned=true: %d" % S["rows_main_unassigned_true"])
    q.append("main-task rows or answers dropped, by reason: %s" % (S["dropped_by_reason"] or "{}"))
    q.append("  off the assignment list: %d answers of annotators 1/4/6 on items not assigned to them (off_assignment) | %d rows of other annotators (annotator_not_in_set, by id %s) | %d answers on cancelled T2V items"
             % (S["dropped_by_reason"].get("off_assignment", 0), S["dropped_by_reason"].get("annotator_not_in_set", 0), S["annotator_not_in_set_rows_by_id"] or "{}", S["dropped_by_reason"].get("t2v_item_cancelled", 0)))
    q.append("same-clip tasks given as one item although the draw says two clips (%d): %s" % (len(S["same_clip_overrides"]), S["same_clip_overrides"]))
    if S["qc_items_with_valid_answer"] is not None:
        q.append("QC items: answers seen %d | dropped by reason %s" % (c.get("main_answers_on_qc_items", 0), S["qc_dropped_by_reason"] or "{}"))
        for a, n in S["qc_items_with_valid_answer"].items():
            q.append("  annotator %s: QC items with a valid answer %d" % (a, n))
    q.append("required items (item map minus T2V items): %d | items with a valid answer of their designated annotator: %d / %d | tasks with every clip answered by its designated annotator: %d / %d"
             % (S["items_required"], S["items_with_designated_answer"], S["items_required"], S["tasks_complete"], S["tasks_total"]))
    q.append("cross-check: %d tasks, %d items, items with a valid second-annotator answer: %d / %d" % (S["cross_tasks"], S["cross_items"], S["cross_items_with_second_answer"], S["cross_items"]))
    for a, v in S["per_annotator"].items():
        q.append("  annotator %s: designated for %d items, answered %d | second for %d items, answered %d | off-assignment answers dropped %d"
                 % (a, v["designated_items_assigned"], v["designated_items_answered"], v["second_items_assigned"], v["second_items_answered"], v["off_assignment_answers_dropped"]))
    q.append("tasks whose clips have different designated annotators (from the list): %d %s" % (S["n_tasks_mixed_designated"], S["tasks_mixed_designated"]))
    q.append("ALL ITEMS COMPLETE: %s" % ("yes" if S["all_items_complete"] else "no"))
    q.append("flags:")
    for f in S["flags"] or ["(none)"]:
        q.append("  - " + f)
    return "\n".join(q) + "\n"


# ------------------------------------------------------------------ scores (S5 as changed by A3) and statistics (S6 as changed by A3)
def item_score(ans):
    """A3 (replaces the S5 share of two answers): 1 if the answer is agree, else 0 (disagree and cant_tell both 0)."""
    return 1.0 if ans == "agree" else 0.0


def task_rows(C, tinfo, asg, variant, drop_same=False):
    """One row per task whose clips all have an answer in this variant.
    main = A3 primary readout (designated annotator); a = A3 sensitivity (a): a task leaves when its designated annotator answered
    cant_tell on any of its clips; b = A3 sensitivity (b): on the 12 cross-check tasks the second annotator's answers replace the
    designated ones (a cross-check task leaves when a clip has no valid second answer), other tasks as main."""
    cross = set(asg["cross_tasks"])
    out = []
    for t, d in tinfo.items():
        if drop_same and d["same_clip"]:
            continue
        role = "second" if (variant == "b" and t in cross) else "primary"
        ar, as_ = ans_of(C, asg, d["recon"], role), ans_of(C, asg, d["simonly"], role)
        if ar is None or as_ is None:
            continue
        if variant == "a" and "cant_tell" in (ar, as_):
            continue
        sr, ss = item_score(ar), item_score(as_)
        out.append(dict(task=t, cls=d["cls"], same_clip=d["same_clip"], cross=(t in cross), recon=sr, simonly=ss, diff=sr - ss,   # same clip: one item, both arms -> diff 0
                        rater_recon=asg[role][d["recon"]], rater_simonly=asg[role][d["simonly"]],
                        mixed_primary=(not d["same_clip"]) and asg["primary"][d["recon"]] != asg["primary"][d["simonly"]]))
    return out


def boot(d):
    """S6: task-paired bootstrap of the mean difference. detected iff the UNROUNDED lower bound > 0 (a bound of exactly 0 contains 0)."""
    d = np.asarray(d, float)
    n = len(d)
    if n == 0:
        return None
    idx = np.random.default_rng(BOOT_SEED).integers(0, n, size=(NBOOT, n))
    m = d[idx].mean(axis=1)
    lo, hi = (float(x) for x in np.percentile(m, CI_PCT))
    return dict(n_tasks=n, delta=float(d.mean()), ci_lo=lo, ci_hi=hi, detected=bool(lo > 0), contains_zero=bool(lo <= 0.0 <= hi))


def primary_block(rows):
    b = boot([r["diff"] for r in rows])
    if b is None:
        return None
    b["mean_recon"] = float(np.mean([r["recon"] for r in rows]))
    b["mean_simonly"] = float(np.mean([r["simonly"] for r in rows]))
    return b


def kappa_binary(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if not len(x):
        return None
    po = float(np.mean(x == y))
    pe = float(np.mean(x) * np.mean(y) + (1 - np.mean(x)) * (1 - np.mean(y)))
    return None if pe >= 1 else (po - pe) / (1 - pe)


def inter_rater(C, asg):
    """A3: only on the items of the 12 cross-check tasks; designated annotator (x) vs second annotator (y), agree vs other; an item
    enters when both have a valid answer. Pooled over the three pairs and by unordered pair ('1-4', ...); columns are by role
    (designated / second) in both, as A3 words it ("designated vs second")."""
    pairs = defaultdict(lambda: ([], []))
    allx, ally = [], []
    for item in asg["cross_items"]:
        p, s = ans_of(C, asg, item, "primary"), ans_of(C, asg, item, "second")
        if p is None or s is None:
            continue
        x, y = int(p == "agree"), int(s == "agree")
        k = "-".join(sorted((asg["primary"][item], asg["second"][item]), key=int))
        pairs[k][0].append(x)
        pairs[k][1].append(y)
        allx.append(x)
        ally.append(y)

    def blk(x, y):
        return dict(n_items=len(x), raw_agreement=(float(np.mean(np.array(x) == np.array(y))) if x else None), cohen_kappa=kappa_binary(x, y))
    return dict(n_cross_items=len(asg["cross_items"]), pooled=blk(allx, ally), by_pair={k: blk(*v) for k, v in sorted(pairs.items())})


def measurer_block(C, asg, tinfo, m014, indep):
    """S6 last descriptive bullet (unchanged by A3, item score now = the designated annotator's answer): mean item score among
    pass=True / pass=False, per arm and field, plus answer-level agreement (designated answers only). m014: {(row, task): rec}."""
    out = {}
    fields = list(M014_FIELDS) + (["indep_pass"] if indep is not None else [])
    for arm in ("recon", "simonly"):
        out[arm] = {}
        for fld in fields:
            buckets = {True: [], False: [], None: []}
            n_ans = n_hit = 0                  # answer level: designated answers of items with a known pass value
            for t, d in tinfo.items():
                a = ans_of(C, asg, d[arm], "primary")
                if a is None:
                    continue
                if fld == "indep_pass":
                    v = indep.get((arm, t))
                else:
                    rec = m014.get((M014_ROWS[arm], t))
                    v = None if rec is None else rec.get(fld)
                if v in (True, False):
                    n_ans += 1
                    n_hit += ((a == "agree") == v)
                buckets[v if v in (True, False) else None].append(item_score(a))
            out[arm][fld] = {"n_true": len(buckets[True]), "mean_score_true": (float(np.mean(buckets[True])) if buckets[True] else None),
                             "n_false": len(buckets[False]), "mean_score_false": (float(np.mean(buckets[False])) if buckets[False] else None),
                             "n_missing": len(buckets[None]),
                             "n_answers": n_ans, "answer_agreement_rate": (n_hit / n_ans if n_ans else None)}
    return out


def load_m014(path):
    m = {}
    for l in open(path):
        if l.strip():
            r = json.loads(l)
            if r.get("row") in M014_ROWS.values():
                m[(r["row"], r["task"])] = r
    return m


def load_indep(path):
    """OPTIONAL HOOK (independent measurer; not available yet). Expected jsonl rows: {"task":..., "arm":"recon"|"simonly", "pass": true|false}."""
    if not path:
        return None
    d = {}
    for l in open(path):
        if l.strip():
            r = json.loads(l)
            d[(r["arm"], r["task"])] = r.get("pass")
    return d


# ------------------------------------------------------------------ full mode
def strip_flags(o):
    if isinstance(o, dict):
        return {k: strip_flags(v) for k, v in o.items() if k not in ("detected", "contains_zero", "statement")}
    if isinstance(o, list):
        return [strip_flags(v) for v in o]
    return o


def full(C, imap, tinfo, draw, m014, indep, asg, S):
    out = {}
    prim = task_rows(C, tinfo, asg, "main")
    n_complete = len(prim)
    all_items_complete = S["all_items_complete"]
    status = "completed" if n_complete >= MIN_COMPLETE_TASKS else "not_completed"
    out["status"] = status
    out["all_items_complete"] = all_items_complete
    out["n_tasks_complete"] = n_complete
    out["n_tasks_in_draw"] = len(tinfo)
    out["incomplete_export_used"] = not all_items_complete
    out["same_clip_overrides"] = list(S["same_clip_overrides"])
    pb = primary_block(prim)
    if status == "completed":
        out["primary"] = pb
        out["primary"]["statement"] = "detected" if pb["detected"] else "not detected (interval contains 0 or lies below 0)"
    else:
        out["primary"] = None
        out["descriptive_only_not_a_readout"] = {k: v for k, v in pb.items() if k not in ("detected", "contains_zero")} if pb else None
        out["primary_statement"] = "NOT COMPLETED: fewer than %d tasks with every clip answered by its designated annotator; no detected / not-detected statement" % MIN_COMPLETE_TASKS
    # incomplete items (required items without a valid designated answer), with reasons
    inc = []
    for i in asg["required"]:
        if ans_of(C, asg, i, "primary") is None:
            rs = dict(C["item_drops"].get(i, {}))
            rs.setdefault("no_valid_designated_answer", 1)
            inc.append(dict(task=imap[i]["task"], arm=imap[i]["arm"], item=i, designated=asg["primary"][i], reasons=rs))
    out["incomplete_items"] = inc
    out["incomplete_tasks_for_primary"] = sorted({x["task"] for x in inc})
    out["per_task"] = prim
    out["item_table"] = [dict(item=i, task=imap[i]["task"], arm=imap[i]["arm"], primary=[asg["primary"][i], ans_of(C, asg, i, "primary")],
                              second=([asg["second"][i], ans_of(C, asg, i, "second")] if i in asg["second"] else None)) for i in asg["required"]]
    # A3: tasks whose two clips have different designated annotators (after a reassignment): kept, listed, and read without them
    mixed = [r["task"] for r in prim if r["mixed_primary"]]
    out["mixed_primary_tasks"] = mixed
    out["without_mixed_primary_tasks"] = primary_block([r for r in prim if not r["mixed_primary"]])
    # A3: answers off the list, T2V answers, and the site's unassigned flag are reported as counts
    out["dropped_by_reason"] = dict(C["drops"])
    out["off_assignment_by_annotator"] = dict(C["off_by"])
    out["annotator_not_in_set_rows_by_id"] = dict(C["not_in_set_by"])
    out["rows_main_unassigned_true"] = C["counters"].get("rows_main_unassigned_true", 0)
    out["assignment"] = S["assignment"]
    # descriptives (A3: no T2V block)
    desc = {}
    prim_by = {r["task"]: r for r in prim}
    cls = {}
    for r in prim:
        cls.setdefault(r["cls"], []).append(r["diff"])
    desc["delta_by_class"] = {k: dict(n_tasks=len(v), delta=float(np.mean(v))) for k, v in sorted(cls.items())}
    ct = {}
    for arm in ("recon", "simonly"):           # designated answers of the tasks in the primary readout (a same-clip item counts in both arms)
        ans = [ans_of(C, asg, tinfo[t][arm], "primary") for t in tinfo if t in prim_by]
        ct[arm] = dict(n_answers=len(ans), n_cant_tell=sum(a == "cant_tell" for a in ans), share=(sum(a == "cant_tell" for a in ans) / len(ans) if ans else None))
    desc["cant_tell_share"] = ct
    desc["inter_rater"] = inter_rater(C, asg)
    if C["qc"] is None:
        desc["qc"] = None
    else:       # addendum 2: informational only; never changes which answers count
        desc["qc"] = {a: dict(n_answered=sum(1 for (r, _) in C["qc_best"] if r == a),
                              n_correct=sum(1 for (r, it), v in C["qc_best"].items() if r == a and v == QC_EXPECTED[C["qc"][it]]))
                      for a in sorted(ANNOTATORS, key=int)}
    sens = {}                                  # A3 replaces S6 (a)-(c); the S6 "whatever each item has" variant is not carried over
    sens["a_drop_designated_cant_tell"] = primary_block(task_rows(C, tinfo, asg, "a"))
    rb = task_rows(C, tinfo, asg, "b")
    sens["b_cross_tasks_second_annotator"] = primary_block(rb)
    if sens["b_cross_tasks_second_annotator"] is not None:
        sens["b_cross_tasks_second_annotator"]["n_cross_tasks_used"] = sum(1 for r in rb if r["cross"])
    sens["c_without_same_clip_tasks"] = primary_block(task_rows(C, tinfo, asg, "main", drop_same=True))
    desc["sensitivities"] = sens
    desc["measurer_agreement"] = measurer_block(C, asg, tinfo, m014, indep)
    # video-id sanity vs EXP-083 (answer-free)
    vm = 0
    dt_ = {t["task"]: t for t in draw["tasks"]}
    for t, d in dt_.items():
        for arm, key in (("recon", "ours_video_id"), ("simonly", "simonly_video_id")):
            rec = m014.get((M014_ROWS[arm], t))
            if rec is not None and rec.get("video") not in (None, d[key]):
                vm += 1
    desc["m014_video_id_mismatches_vs_draw"] = vm
    out["descriptives"] = desc
    if status == "not_completed":      # S6: no detected / not-detected statement anywhere
        out = strip_flags(out)
    return out


def render_full(res, synthetic):
    def f(x, nd=4):
        return "n/a" if x is None else ("%.*f" % (nd, x))

    def line(name, b):
        if b is None:
            return "%s: no usable tasks" % name
        flag = (" detected=%s contains_zero=%s" % (b["detected"], b["contains_zero"])) if "detected" in b else ""
        return "%s: n=%d delta=%s CI[%s, %s]%s | mean recon=%s simonly=%s" % (
            name, b["n_tasks"], f(b["delta"]), f(b["ci_lo"]), f(b["ci_hi"]), flag, f(b.get("mean_recon")), f(b.get("mean_simonly")))
    q = []
    if synthetic:
        q.append("SYNTHETIC DATA, test only")
    A = res["assignment"]
    q.append("assignment list %s sha256=%s (registered in addendum 4: %s)" % (A["path"], A["sha256"], "yes" if A["registered"] else "NO"))
    q.append("E1 readout (full): status=%s | tasks with every clip answered by its designated annotator %d / %d | all required items complete=%s" % (res["status"], res["n_tasks_complete"], res["n_tasks_in_draw"], res["all_items_complete"]))
    if res["status"] == "completed":
        q.append(line("PRIMARY", res["primary"]))
        q.append("statement: " + res["primary"]["statement"])
    else:
        q.append(res["primary_statement"])
        q.append(line("descriptive only", res["descriptive_only_not_a_readout"]))
    q.append("incomplete items (%d), tasks affected: %s" % (len(res["incomplete_items"]), res["incomplete_tasks_for_primary"]))
    for x in res["incomplete_items"]:
        q.append("  %s %s %s designated=%s reasons=%s" % (x["task"], x["arm"], x["item"], x["designated"], x["reasons"]))
    q.append("dropped by reason: %s | off-assignment answers by annotator: %s | rows of annotators outside 1/4/6 by id: %s | main-task rows with unassigned=true: %d"
             % (res["dropped_by_reason"] or "{}", res["off_assignment_by_annotator"] or "{}", res["annotator_not_in_set_rows_by_id"] or "{}", res["rows_main_unassigned_true"]))
    q.append("tasks whose clips have different designated annotators (%d): %s" % (len(res["mixed_primary_tasks"]), res["mixed_primary_tasks"]))
    q.append(line("without those tasks", res["without_mixed_primary_tasks"]))
    d = res["descriptives"]
    q.append("delta by class: " + ", ".join("%s %s (n=%d)" % (k, f(v["delta"]), v["n_tasks"]) for k, v in d["delta_by_class"].items()))
    q.append("cant_tell share (designated answers): " + ", ".join("%s %s (%d/%d)" % (k, f(v["share"]), v["n_cant_tell"], v["n_answers"]) for k, v in d["cant_tell_share"].items()))
    q.append("same-clip tasks given as one item although the draw says two clips (%d): %s" % (len(res["same_clip_overrides"]), res["same_clip_overrides"]))
    ir = d["inter_rater"]
    q.append("inter-rater on the cross-check items (designated vs second, agree vs other), pooled: n=%d of %d raw=%s kappa=%s" % (ir["pooled"]["n_items"], ir["n_cross_items"], f(ir["pooled"]["raw_agreement"]), f(ir["pooled"]["cohen_kappa"])))
    for k, v in ir["by_pair"].items():
        q.append("  pair %s: n=%d raw=%s kappa=%s" % (k, v["n_items"], f(v["raw_agreement"]), f(v["cohen_kappa"])))
    if d["qc"] is None:
        q.append("QC check: skipped (no --qc-map)")
    else:
        for a, v in d["qc"].items():
            q.append("QC annotator %s: answered %d, correct %d" % (a, v["n_answered"], v["n_correct"]))
    for k, v in d["sensitivities"].items():
        q.append(line("sensitivity " + k, v) + (" | cross-check tasks used %d" % v["n_cross_tasks_used"] if v and "n_cross_tasks_used" in v else ""))
    for arm, fl in d["measurer_agreement"].items():
        for fld, v in fl.items():
            q.append("measurer %s %s: pass=True n=%d mean item score %s | pass=False n=%d mean %s | missing %d | answer-level agreement with pass: %s (n answers=%d)" % (arm, fld, v["n_true"], f(v["mean_score_true"]), v["n_false"], f(v["mean_score_false"]), v["n_missing"], f(v["answer_agreement_rate"]), v["n_answers"]))
    q.append("EXP-083 video id mismatches vs draw: %d" % d["m014_video_id_mismatches_vs_draw"])
    return "\n".join(q) + "\n"


# ------------------------------------------------------------------ guards for full mode on real data
def full_guard(synthetic, mixed_flags, all_complete, final_export, paths, out_dir, last_tag):
    """Returns None if allowed, else the refusal message."""
    if mixed_flags:
        return "REFUSED: some rows carry _synthetic=true and some do not; treat as real and fix the input."
    if synthetic:
        return None
    if not all_complete:
        if not final_export:
            return "REFUSED: full mode on real data needs every required item to have a valid answer of its designated annotator (or --final-export on the last export)."
        if not any(last_tag in p for p in paths):
            return "REFUSED: --final-export on an incomplete export, but no returns path contains the last-export tag %s." % last_tag
    for name in ("e1_full.json", "e1_full.txt", ".e1_full_read_once"):
        if os.path.exists(os.path.join(out_dir, name)):
            return "REFUSED: the formal readout already exists in %s (read once, S6)." % out_dir
    return None


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--returns", nargs="+", required=True)
    ap.add_argument("--mode", choices=("structure", "full"), required=True)
    ap.add_argument("--item-map", required=True)
    ap.add_argument("--assign", required=True, help="A3 / A4 assignment list (draw/e1_assign_light.json): designated and cross-check second annotator per task")
    ap.add_argument("--draw", default=DRAW_DEFAULT)
    ap.add_argument("--out", required=True)
    ap.add_argument("--final-export", action="store_true", help="allow a full read on an incomplete export (only the last export, S6)")
    ap.add_argument("--extra-known-ver", nargs="*", default=[], help="page_ver values checked against the deploy table (tests / until PAGE_VERS is filled)")
    ap.add_argument("--last-export-tag", default=LAST_EXPORT)
    ap.add_argument("--m014", default=M014_DEFAULT)
    ap.add_argument("--qc-map", default=None, help="OPTIONAL jsonl {item_code, expected: match|mismatch} of the QC items (not in the item map)")
    ap.add_argument("--indep-measurer", default=None, help="OPTIONAL HOOK: jsonl {task, arm, pass}; not available yet")
    args = ap.parse_args(argv)

    draw = load_draw(args.draw)
    imap, tinfo, overrides = load_item_map(args.item_map, draw)
    asg = load_assign(args.assign, args.draw, draw, imap, tinfo)
    qc = load_qc_map(args.qc_map, imap)
    files = expand_paths(args.returns)
    rows = load_rows(files)
    synthetic = bool(rows) and all(r[3].get("_synthetic") is True for r in rows)
    mixed_flags = any(r[3].get("_synthetic") is True for r in rows) and not synthetic
    C = classify(rows, imap, args.extra_known_ver, asg, qc)
    if C["unknown_vers"]:
        die(3, "STOP: unregistered page_ver on main-task rows %s. Check the deploy table, fill PAGE_VERS (or --extra-known-ver for tests). Nothing was read or written." % C["unknown_vers"])
    S = structure(C, imap, tinfo, asg, overrides)
    os.makedirs(args.out, exist_ok=True)
    if args.mode == "structure":
        txt = render_structure(S, files, synthetic)
        sj = dict(S, input="SYNTHETIC" if synthetic else "REAL", files={f: sha256(f) for f in files})
        atomic_write(os.path.join(args.out, "e1_structure.json"), json.dumps(sj, ensure_ascii=False, indent=1))
        atomic_write(os.path.join(args.out, "e1_structure.txt"), txt)
        sys.stdout.write(txt)
        return 0
    msg = full_guard(synthetic, mixed_flags, S["all_items_complete"], args.final_export, files, args.out, args.last_export_tag)
    if msg:
        die(2, msg)
    m014 = load_m014(args.m014)
    indep = load_indep(args.indep_measurer)
    res = full(C, imap, tinfo, draw, m014, indep, asg, S)
    res["input"] = "SYNTHETIC" if synthetic else "REAL"
    res["constants"] = dict(TASK_MAIN=TASK_MAIN, PAGE_VERS=sorted(PAGE_VERS), extra_known_ver=args.extra_known_ver, ANNOTATORS=sorted(ANNOTATORS), N_CROSS=N_CROSS,
                            ASSIGN_SHA256_REG=ASSIGN_SHA256_REG, NBOOT=NBOOT, BOOT_SEED=BOOT_SEED, MIN_COMPLETE_TASKS=MIN_COMPLETE_TASKS, LAST_EXPORT=LAST_EXPORT, final_export=args.final_export)
    res["input_sha256"] = {"draw": sha256(args.draw), "item_map": sha256(args.item_map), "assign": asg["sha256"], "qc_map": (sha256(args.qc_map) if args.qc_map else None), "m014": sha256(args.m014), "returns": {f: sha256(f) for f in files}}
    txt = render_full(res, synthetic)
    if not synthetic:
        with open(os.path.join(args.out, ".e1_full_read_once"), "x") as fh:     # exclusive create: a second real read is impossible
            fh.write(dt.datetime.now(dt.timezone.utc).isoformat() + "\n")
    atomic_write(os.path.join(args.out, "e1_full.json"), json.dumps(res, ensure_ascii=False, indent=1))
    atomic_write(os.path.join(args.out, "e1_full.txt"), txt)
    sys.stdout.write(txt)
    return 0


if __name__ == "__main__":
    sys.exit(main())
