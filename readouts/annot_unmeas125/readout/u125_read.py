#!/usr/bin/env python3
"""U125 human spot check: pre-registered single-read readout (research, 2026-11-10; written and committed before any U125 answer
was read, by this script or by anyone in research). Revised 11-10 after review state/codex/U125-reader/01.md, with the coordinator's
rulings (exploratory label; whitelist printing; lock + two phases + publish; format robustness).

Rule sources (R = repo root):
  README  = R/readouts/annot_unmeas125/README_analysis.md (with its 11-09 addendum: the second annotator may not be
            #5; pair by the annotator id in the returned rows, not by file name)
  D-619 add. 21 SUPERSEDES add. 11's pair = the main pair is MAIN_RATERS below: a fourth annotator (#4) + #6, approved by
 the authors on 2026-11-13 and written here
            before #4 had answered a single U125 row. #1 and #5 are both DESCRIPTIVE ONLY now. Any rater outside the pair is
            DESCRIPTIVE ONLY: counted and printed as distributions and raw agreement, never a kappa, a verdict or a conclusion,
            and never a reason to stop. Fallback (option B) if #4 is short of 125 at the 11-18 backstop: #6 alone, descriptive, no kappa.
  D-619 add. 11 = the earlier pair (#1 + #6), fixed 2026-11-13 before #1 had answered anything; kept here as the record.
  SHEETS  = R/readouts/readouts/unmeas_reasons/build_sheets.py lines 7-15 (how one rating is compared with the
            measurer's reason); verdict() below is analyze_ratings.py's function, copied unchanged (the test checks they agree)
  D-652   = R/docs/DECISIONS.md: accept page versions u125-239a625 and u125-e2ef2b0 only; answered_at before 2026-11-09
            (u125 opened) -> stop and ask
  TABLE   = R/readouts/readouts/unmeas_reasons/REPORT.md (the Sonnet table: group, n, confirmed, possibly too
            strict, unclear) and tables.py section E (the per-set answer table used here for the controls' base rate)

usage:
  U125_DRY=1 python3 -I u125_read.py --returns <ONE day directory holding submissions.jsonl | that jsonl file>
  python3 -I <CANON> --returns <same>                the single real read, only from the canonical path CANON below
  (U125_RETURNS=<path> may replace --returns; there is no default path and no date is ever picked for you)
  --fallback-single   the registered fallback B (README add. 2, D-619 add. 21 / 25): read FALLBACK_RATER ALONE, descriptive.
      NEVER implicit: without this flag an incomplete main pair stops the read, as before. With it the read still REFUSES
      unless the backstop BACKSTOP_AT has passed, FOURTH_RATER is named, and that rater is short of the 125 clips -- if the
      main pair is complete the fallback does not apply and the main read must be run. In this mode the readout carries no
      kappa, no two-human conclusion and no pass line; the other raters (including the short main-pair rater) are
      descriptive only. Same lock and same output names as the main read: whichever mode runs first consumes the one read.

U125_DRY=1 (or --dry): structure only. Prints files, row counts per annotator / page version / task, answered_at range,
  completeness per annotator, field names (a whitelist; other keys only counted) and the structural stops a real read would hit.
  Never evaluates an answer value; writes nothing, creates no lock.
Real read (single-read guard, as in readouts/e109b/read109b.py):
  - refused unless run from CANON, unless this file is tracked by git, committed and unmodified (prints the commit it reads
    under), and if the lock or any output exists in OUT_DIR;
  - before any row is parsed, creates OUT_DIR/u125_read.lock with O_EXCL (pid, UTC time, commit, sha256 of the returns file);
  - phase 1 (structure, no answer value evaluated): a stop removes the lock;
  - phase 2 (from the first evaluation of an answer value on): any stop or error keeps the lock; a re-read then needs a
    decision-log entry and removing the lock by hand. A successful read also keeps the lock (the record that the read happened);
  - outputs are written to temp names, then renamed (per-clip file first, summary last), before any outcome is printed:
      u125_per_clip.jsonl   one line per clip (125)
      u125_readout.json     summary; its presence (with the lock) marks a finished read
Exit codes: 0 done, 2 usage, 3 STOP (the returns break a rule), 4 REFUSED (path, git state, lock or output exists, pinned input
  changed), 5 error (nothing from the answers printed).
"""
import argparse
import datetime as dt
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from fractions import Fraction

PV = os.environ.get("SRM_REPO_ROOT", "<REPO_ROOT>")
CANON = (os.environ.get("SRM_REPO_ROOT", "<REPO_ROOT>") + "/readouts/annot_unmeas125/readout/u125_read.py")
OUT_DIR = (os.environ.get("SRM_REPO_ROOT", "<REPO_ROOT>") + "/readouts/annot_unmeas125/readout")
OUT_JSON = OUT_DIR + "/u125_readout.json"
OUT_CLIPS = OUT_DIR + "/u125_per_clip.jsonl"
LOCK = OUT_DIR + "/u125_read.lock"
A_DIR = PV + "/readouts/annot_unmeas125"
KEY_PATH = A_DIR + "/key/key.jsonl"                       # 125 clips + 3 practice; git-tracked
KEY_SHA256 = "50360002eacf3b4a19dfe92630e35f6ac40c0db7766d9c9e68006be38049b3db"
QUESTIONS_PATH = A_DIR + "/outbound/PV_U125/questions.json"   # the page's questions (build_pack.py); options checked if present
SON_DIR = PV + "/readouts/readouts/unmeas_reasons/ratings"
SONNET_FIRST = {"raw_r0.txt": "34739179a427a5e65f970e9ab147c9c6b0d5b2f3e026090c30ab3754a2635149",   # first round, 125 clips
                "raw_r1.txt": "360186671bf87ce4afd94375d38d7bec16ff40f22507c7bf377a96a1aa0fad71",   # (PhysAgent on the 8.1 s original)
                "raw_r2.txt": "2266a5a7ab7e4a4529803e1291ebf1da458d7bbedae8b34910b0bee056560770"}
SONNET_PA_RS = ("raw_pa_rs.txt", "324008952eff35c142c3f0a388b085c7758bfe0093ec36db26554b50a6c3adf0")  # PhysAgent 24, measurer's window

# ---------------------------------------------------------------- fixed rules (README, D-652)
UTC8 = dt.timezone(dt.timedelta(hours=8))
OPEN_AT = dt.datetime(2026, 11, 9, 13, 7, 22, tzinfo=UTC8)          # D-652: u125 opened on 11-09
ACCEPT_VERS = ("u125-239a625", "u125-e2ef2b0", "u125-35398c2", "u125-5208397", "u125-c683f31", "u125-661a3e1", "u125-2ed6b35", "u125-8cfadaa", "u125-5714774")   # page versions of the annotation site accepted by this read; each was checked against the site's deploy record
# D-619 add. 21 SUPERSEDES add. 11's pair: the authors chose on 2026-11-13
# option D =>
#   the main pair is "a newly assigned FOURTH annotator + #6"; #1's rows become DESCRIPTIVE ONLY, like #5's.
#   This is still pre-registered: it is written before the fourth annotator has answered anything at all.
# the authors names the person (from the E1b raters other than #1) and tells research; then set FOURTH_RATER to that
#   id as a string ("4", "10", ...), commit, and change nothing else. While it is None the real read STOPs
#   before the lock is created -- an unnamed main rater must never silently fall back to the old pair.
FOURTH_RATER = "4"         # the authors named #4 on 2026-11-13 (fastest of the existing raters on the one batch
#                            they all did, h300v3: median 13.9 s vs #6 17.2 s vs #5 24.0 s; no quality flag against him).
#                            Set before #4 had answered a single U125 row -- the U125 page had 0 rows of his, and the
#                            returns up to 2026-11-13T10:12:17Z contain none (checked).
MAIN_RATERS = (FOURTH_RATER or "FOURTH_RATER_UNSET", "6")   # was ("1", "6") under D-619 add. 11
#                            The two annotators of the main indicator. Anyone else in the returns is
#                            descriptive only -- no kappa, no verdict, no conclusion, and never a reason to stop.
# ---- the registered fallback B (README_analysis.md:22 add. 2, written 2026-11-13 before #4 had answered anything;
#      triggered 2026-11-18, D-619 add. 25): if the fourth rater is short of the 125 clips at the backstop, read #6 ALONE
#      and descriptively. Implemented 2026-11-19, after the backstop fired and while research was still blind to every
#      answer value (the 11-18 dry run evaluated none): the RULE predates the data, only the code is new.
FALLBACK_RATER = "6"       # the one rater fallback B reads; #6 answered all 125 by 2026-11-15 (dry run, D-619 add. 25)
BACKSTOP_AT = dt.datetime(2026, 11, 18, 15, 0, 0, tzinfo=dt.timezone.utc)   # wake key c_u125_cutoff_1118 (D-619 add. 10)
FALLBACK_MODE = "fallback_single_rater_yi"   # recorded in the lock and in meta; the main read records "main_pair"
Q_OPTIONS = {"objects_visible": ("yes", "partly", "no"),            # questions.json (build_pack.py Q)
             "event_occurs": ("yes", "no", "unclear"),
             "camera": ("static", "slight", "moving"),
             "readable": ("yes", "no", "unclear")}
QUESTIONS = tuple(Q_OPTIONS)
OPTION_WORDS = {v for o in Q_OPTIONS.values() for v in o}
NOTE_KEY = "note"
GROUPS = (("VideoCoCo", ("VideoCoCo_unmeasurable",)),               # README "report by group"
          ("PhysAgent", ("PhysAgent_unmeasurable",)),
          ("T2V", ("T2V_unmeasurable",)),
          ("Ours first render", ("Ours_first_unmeasurable_Wan", "Ours_first_unmeasurable_HY")))
CONTROL_SETS = ("control_T2V_measurable", "control_Ours_measurable")   # README: base rate
EXPECT_SETS = {"VideoCoCo_unmeasurable": 24, "PhysAgent_unmeasurable": 24, "T2V_unmeasurable": 36,
               "Ours_first_unmeasurable_Wan": 8, "Ours_first_unmeasurable_HY": 9,
               "control_T2V_measurable": 12, "control_Ours_measurable": 12}
NOT_COMPARED = "mask_rejected"                                     # README: PhysAgent's 3 mask-gate clips are not compared
N_MASK = 3
TABLE_E_SETS = (("Measured fine: T2V", ("control_T2V_measurable",)), ("Measured fine: ours", ("control_Ours_measurable",)),
                ("Ours first render, unmeasurable", ("Ours_first_unmeasurable_Wan", "Ours_first_unmeasurable_HY")),
                ("PhysAgent_unmeasurable", ("PhysAgent_unmeasurable",)), ("T2V_unmeasurable", ("T2V_unmeasurable",)),
                ("VideoCoCo_unmeasurable", ("VideoCoCo_unmeasurable",)))

# ---------------------------------------------------------------- return-format constants
# NOT confirmed against the u125 page code (no local copy of the site code was available). Sources: the
# export() of the annotation site (kind, annotator, task, item_code, answer, answered_at, first_at, page_ver,
# page_version, practice / void / unassigned marks; warm-ups stored as task "<task>_practice"), outbound/README.md ("returned fields"),
# and the H300 loader h300_v3_read.py. Dry mode prints what is actually there (whitelisted names only); fix these before committing.
SUBMISSIONS = "submissions.jsonl"        # one day's export: ANNOT-returns/<YYYYMMDD>/submissions.jsonl (cumulative snapshot)
PAGE_VER_KEYS = ("page_ver", "page_version")
PAGE_VER_PREFIX = "u125-"                # a row is a U125 row if its page version starts with this ...
TASK_PREFIX = "u125"                     # ... or its task does
TASK_MAIN = "u125"                       # UNCERTAIN (task name of the 125 clips)
TASK_PRACTICE = "u125_practice"          # UNCERTAIN (the annotation site stores warm-ups as "<task>_practice")
ANNOTATOR_KEYS = ("annotator", "annotator_id")   # row level; any copy inside the payload must equal it
KIND_ANSWER = "answer"                   # rows without "kind" are treated as answers
VOID_KINDS = ("record_void", "selftest_void")
STOP_MARKS = ("void", "voided_at", "void_why", "unassigned", "before_v3", "selftest", "gate", "pre_gate", "qc")   # at any level
# field names that may be printed (dry mode); any other key is only counted, and named only if it is not an answer option
KNOWN_KEYS = {"kind", "annotator", "annotator_id", "task", "item_code", "item_codes", "answer", "seconds", "seconds_spent", "seq",
              "answered_at", "first_at", "client_ts", "page_ver", "page_version", "chunk_id", "practice", "attempt", "group",
              "selftest_passed_at", "before_selftest", "prompt_text", "video_url", "status", "zoom_used", "created_at",
              "expires_at", "done_at", "until", "why", "at", NOTE_KEY, *QUESTIONS, *STOP_MARKS}
SAFE_LABEL = re.compile(r"[A-Za-z0-9_.:+\-]{1,64}")

SCRIPT = os.path.realpath(__file__)
LOCK_KEPT = ("lock kept: %s. A re-read needs a decision-log entry (docs/DECISIONS.md) and removing the lock by hand; check what "
             "exists in %s first." % (LOCK, OUT_DIR))


class Halt(Exception):
    def __init__(self, code, head, problems):
        super().__init__(head)
        self.code, self.head, self.problems = code, head, problems


def usage(msg):
    return Halt(2, "USAGE: " + msg, [])


# ---------------------------------------------------------------- the comparison rule (SHEETS; analyze_ratings.py, unchanged)
def verdict(cat, r):
    ov, ev, cam, rd = r["objects_visible"], r["event_occurs"], r["camera"], r["readable"]
    if cat == "object_not_found":
        return "confirmed" if ov in ("no", "partly") else "contradicted"
    if cat == "camera_moves":
        return "confirmed" if cam in ("moving", "slight") else "contradicted"
    if cat == "object_lost":
        return "contradicted" if rd == "yes" and ov == "yes" else "confirmed"
    if cat == "event_absent":
        return {"no": "confirmed", "yes": "contradicted"}.get(ev, "unclear")
    if cat == "event_too_short":
        return "contradicted" if ev == "yes" and rd == "yes" else "confirmed"
    if cat == "motion_law_misfit":
        return "looks fine to the eye" if ev == "yes" and rd == "yes" else "looks wrong to the eye"
    return "not compared"


# TABLE (REPORT.md): confirmed = confirmed + looks wrong to the eye; possibly too strict = contradicted + looks fine to the eye
BUCKET = {"confirmed": "confirmed", "looks wrong to the eye": "confirmed",
          "contradicted": "too_strict", "looks fine to the eye": "too_strict", "unclear": "unclear"}
CONCLUSIONS = ("confirmed", "possibly_too_strict", "split", "unclear")
BUCKETS = ("confirmed", "too_strict", "unclear")


def conclusion(ba, bb):
    """README: both confirm -> confirmed; both contradict / look fine -> possibly too strict; someone's answer makes it
    undecidable (a verdict 'unclear') -> unclear; otherwise the two differ -> split."""
    if "unclear" in (ba, bb):
        return "unclear"
    if ba == bb == "confirmed":
        return "confirmed"
    if ba == bb == "too_strict":
        return "possibly_too_strict"
    return "split"


def cohen_kappa(x, y, cats):
    """(p_o, kappa) as Fractions; kappa None when expected agreement is 1 (both raters used one and the same category)."""
    n = len(x)
    assert n == len(y) and n > 0
    assert set(x) | set(y) <= set(cats), "category outside the option set"
    po = Fraction(sum(a == b for a, b in zip(x, y)), n)
    cx, cy = Counter(x), Counter(y)
    pe = Fraction(sum(cx[c] * cy[c] for c in cats), n * n)
    if pe == 1:
        return po, None
    return po, (po - pe) / (1 - pe)


# ---------------------------------------------------------------- small utils
def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha256_file(p):
    with open(p, "rb") as f:
        return sha256_bytes(f.read())


def parse_ts(s):
    """ISO 8601 with offset -> aware datetime. (None, reason) with reason in missing / naive / unparseable."""
    if s is None or s == "":
        return None, "missing"
    if not isinstance(s, str):
        return None, "unparseable"
    try:
        t = dt.datetime.fromisoformat(s.replace("Z", "+00:00"))
    except ValueError:
        return None, "unparseable"
    if t.tzinfo is None:
        return None, "naive"
    return t, None


def utc8(t):
    return t.astimezone(UTC8).isoformat(timespec="seconds") if t else None


def rid_sort(ids):
    return sorted(ids, key=lambda s: (0, int(s), "") if s.isdigit() else (1, 0, s))


def safe_label(v):
    """A value from the export (kind, task, page version) that may be printed: short, plain and not an answer option."""
    if v is None:
        return "None"
    if isinstance(v, str) and SAFE_LABEL.fullmatch(v) and v.strip().lower() not in OPTION_WORDS:
        return v
    return "<other>"


def pct(n, d):
    return round(100.0 * n / d, 1) if d else None


class DuplicateKey(ValueError):
    pass


def no_dup_keys(pairs):
    d = {}
    for k, v in pairs:
        if k in d:
            raise DuplicateKey()
        d[k] = v
    return d


def walk(x, path="row"):
    """Every dict inside x (x included) with a printable path, iteratively; unknown key names become <unknown>."""
    out, stack = [], [(path, x)]
    while stack:
        p, v = stack.pop()
        if isinstance(v, dict):
            out.append((p, v))
            for k, w in v.items():
                if isinstance(w, (dict, list)):
                    stack.append(("%s.%s" % (p, k if k in KNOWN_KEYS else "<unknown>"), w))
        elif isinstance(v, list):
            for i, w in enumerate(v):
                if isinstance(w, (dict, list)):
                    stack.append(("%s[%d]" % (p, i), w))
    return out


def base_task(t):
    return re.sub(r"_practice$", "", str(t))


# ---------------------------------------------------------------- git (real read only)
def git_state(script=SCRIPT):
    """Facts about this file in git. Never raises; 'ok' says whether a real read may run."""
    def g(*a, cwd):
        p = subprocess.run(["git", "-C", cwd, *a], capture_output=True, text=True)
        return p.returncode, p.stdout.strip()
    st = {"ok": False, "why": None}
    rc, top = g("rev-parse", "--show-toplevel", cwd=os.path.dirname(script))
    if rc != 0 or not top:
        st["why"] = "not inside a git repository"
        return st
    top = os.path.realpath(top)
    rel = os.path.relpath(script, top)
    st["repo"], st["path"] = top, rel
    if g("ls-files", "--error-unmatch", "--", rel, cwd=top)[0] != 0:
        st["why"] = "not tracked by git"
        return st
    rc, porc = g("status", "--porcelain", "--", rel, cwd=top)
    if rc != 0 or porc:
        st["why"] = "has uncommitted changes (staged or not): %s" % (porc or "git status failed")
        return st
    rc1, head_blob = g("rev-parse", "HEAD:" + rel, cwd=top)
    rc2, work_blob = g("hash-object", "--", rel, cwd=top)
    if rc1 != 0 or rc2 != 0 or head_blob != work_blob:
        st["why"] = "working file differs from HEAD (blob %s vs %s)" % (work_blob[:12], head_blob[:12])
        return st
    st["head"] = g("rev-parse", "HEAD", cwd=top)[1]
    st["last_commit_of_file"] = g("log", "-1", "--format=%H", "--", rel, cwd=top)[1]
    st["blob"] = head_blob
    st["ok"] = True
    return st


# ---------------------------------------------------------------- fixed inputs
def load_key(path=KEY_PATH, sha=KEY_SHA256):
    if sha256_file(path) != sha:
        raise Halt(4, "REFUSED: answer key %s changed since this script was written (sha256 pin)" % path, [])
    rows = [json.loads(l) for l in open(path) if l.strip()]
    main = [r for r in rows if r.get("set") != "practice"]
    prac = [r for r in rows if r.get("set") == "practice"]
    assert len(main) == 125 and len(prac) == 3, (len(main), len(prac))
    codes = [r["item_code"] for r in rows]
    assert len(set(codes)) == 128 and len({r["id"] for r in rows}) == 128
    assert all(c.startswith("P") for c in (r["item_code"] for r in prac)) and not any(r["item_code"].startswith("P") for r in main)
    assert Counter(r["set"] for r in main) == Counter(EXPECT_SETS), Counter(r["set"] for r in main)
    assert sum(r["category"] == NOT_COMPARED for r in main) == N_MASK
    assert all(r["set"] == "PhysAgent_unmeasurable" for r in main if r["category"] == NOT_COMPARED)
    assert all((r["category"] == "measurable") == (r["set"] in CONTROL_SETS) for r in main)
    return {r["item_code"]: r for r in main}, {r["item_code"] for r in prac}


def check_questions(path=QUESTIONS_PATH):
    if not os.path.exists(path):
        return {"path": path, "present": False}
    q = json.load(open(path))
    opts = {x["id"]: tuple(x["options"]) for x in q["questions"] if x.get("options")}
    if opts != Q_OPTIONS:
        raise Halt(4, "REFUSED: questions.json options differ from the constants in this script", [])
    return {"path": path, "present": True, "sha256": sha256_file(path)}


def load_sonnet(key_main, son_dir=SON_DIR):
    """Two Sonnet versions, both reported: 'first_round' = raw_r*.txt (PhysAgent sheets from the 8.1 s original; the only one when
    README was written) and 'window' = first round with PhysAgent replaced by raw_pa_rs.txt (the measurer's window, the frames
    the humans see; the version in REPORT.md's table)."""
    def read(fn, sha):
        p = os.path.join(son_dir, fn)
        if sha256_file(p) != sha:
            raise Halt(4, "REFUSED: Sonnet ratings %s changed (sha256 pin)" % p, [])
        out = []
        for l in open(p):
            if l.strip().startswith("{"):
                out.append(json.loads(l))
        return out
    by_id = {k["id"]: k for k in key_main.values()}
    first = {}
    for fn, sha in SONNET_FIRST.items():
        for r in read(fn, sha):
            assert r["id"] not in first, r["id"]
            first[r["id"]] = r
    assert set(first) == set(by_id), "Sonnet first round does not cover the 125 clips"
    pa = {}
    for r in read(*SONNET_PA_RS):
        assert r["id"] not in pa
        pa[r["id"]] = r
    assert set(pa) == {i for i, k in by_id.items() if k["set"] == "PhysAgent_unmeasurable"}
    window = dict(first)
    window.update(pa)
    for v in (first, window):
        for r in v.values():
            assert all(r[q] in Q_OPTIONS[q] for q in QUESTIONS), r["id"]
    return {"window": window, "first_round": first}


# ---------------------------------------------------------------- returns
def resolve_returns(arg):
    env = os.environ.get("U125_RETURNS") or None
    if arg and env and os.path.realpath(arg) != os.path.realpath(env):
        raise usage("--returns and U125_RETURNS name different paths")
    p = arg or env
    if not p:
        raise usage("give the returns path (--returns or U125_RETURNS): one day's directory holding %s, or that file" % SUBMISSIONS)
    if os.path.isdir(p):
        f = os.path.join(p, SUBMISSIONS)
        if not os.path.isfile(f):
            n = sum(os.path.isfile(os.path.join(p, d, SUBMISSIONS)) for d in os.listdir(p))
            raise usage("%s holds no %s directly (%d subdirectories hold one). The export is a cumulative snapshot, so pass "
                        "exactly ONE day's directory or file; no date is picked for you" % (p, SUBMISSIONS, n))
        return os.path.realpath(f), sorted(os.listdir(p))
    if os.path.isfile(p):
        return os.path.realpath(p), sorted(os.listdir(os.path.dirname(os.path.realpath(p))))
    raise usage("returns path not found: %s" % p)


def rater_of(r):
    """Annotator id (a number, as str) from the row level. (id, problem)."""
    ids = {str(r[k]).strip() for k in ANNOTATOR_KEYS if r.get(k) not in (None, "")}
    if not ids:
        return None, "no_annotator"
    if len(ids) > 1:
        return None, "annotator_mismatch"
    x = ids.pop()
    if not x.isdigit():
        return None, "annotator_id_not_numeric"
    return x, None


def count_keys(dicts, known, unk):
    for d in dicts:
        for k in d:
            if k in KNOWN_KEYS:
                known[k] += 1
            else:
                unk["n"] += 1
                if isinstance(k, str) and SAFE_LABEL.fullmatch(k) and k.strip().lower() not in OPTION_WORDS:
                    unk.setdefault("names", set()).add(k)


def scan(data, path, key_main, practice_codes, pair=MAIN_RATERS):
    """Phase 1, one pass over the export bytes. Structure only: never evaluates an answer value. Returns (S, entries, problems)."""
    S = dict(file=path, sha256=sha256_bytes(data), n_lines=0, bad_json=0,
             other_rows=Counter(), other_rows_with_u125_code=0, u125_nonanswer=Counter(),
             u125_answer_rows=0, by_version=Counter(), by_task=Counter(), by_rater_main=Counter(), by_rater_practice=Counter(),
             practice_unmarked=Counter(), top_keys=Counter(), nested_keys=Counter(), unknown_top={"n": 0}, unknown_nested={"n": 0},
             payload_type=Counter(), locations=Counter(), marks=Counter(), first_ne_answered=Counter(), t_min=None, t_max=None)
    P = defaultdict(Counter)   # problem token -> Counter of detail labels (no answer value in any label)
    entries = defaultdict(list)
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        P["not_utf8"]["file"] += 1
        return S, entries, P
    all_codes = set(key_main) | practice_codes
    for ln, raw in enumerate(text.splitlines(), 1):
        if not raw.strip():
            continue
        S["n_lines"] += 1
        try:
            r = json.loads(raw, object_pairs_hook=no_dup_keys)
        except DuplicateKey:
            P["duplicate_json_key"]["lines"] += 1
            continue
        except (ValueError, RecursionError):
            r = None
        if not isinstance(r, dict):
            S["bad_json"] += 1
            P["bad_json_line"]["lines"] += 1
            continue
        task, kind = r.get("task"), r.get("kind")
        pvs = {r[k] for k in PAGE_VER_KEYS if k in r}
        is_u = any(isinstance(v, str) and v.startswith(PAGE_VER_PREFIX) for v in pvs) or \
            (isinstance(task, str) and task.startswith(TASK_PREFIX))
        if not is_u:
            S["other_rows"]["%s / %s" % (safe_label(kind), safe_label(task))] += 1
            if r.get("item_code") in all_codes:
                S["other_rows_with_u125_code"] += 1
            continue
        if kind not in (None, KIND_ANSWER):
            S["u125_nonanswer"][safe_label(kind)] += 1
            if kind in VOID_KINDS:
                P["void"]["%s line for task %s" % (safe_label(kind), safe_label(task))] += 1
            continue
        S["u125_answer_rows"] += 1
        D = walk(r)                       # the row and every dict inside it
        count_keys([r], S["top_keys"], S["unknown_top"])
        count_keys([d for _, d in D[1:]], S["nested_keys"], S["unknown_nested"])
        S["payload_type"][type(r.get("answer")).__name__] += 1
        pv = None
        if len(pvs) > 1:
            P["page_version_fields_differ"]["rows"] += 1
        elif pvs:
            pv = pvs.pop()
        S["by_version"][safe_label(pv)] += 1
        S["by_task"][safe_label(task)] += 1
        if pv not in ACCEPT_VERS:
            P["page_version"][safe_label(pv)] += 1
        if task not in (TASK_MAIN, TASK_PRACTICE):
            P["unknown_task"][safe_label(task)] += 1
        rater, why = rater_of(r)
        if why:
            P[why]["rows"] += 1
            rater = "?"
        t, why = parse_ts(r.get("answered_at"))
        if why:
            P["answered_at_" + why]["rater %s" % rater] += 1
        else:
            S["t_min"] = t if S["t_min"] is None or t < S["t_min"] else S["t_min"]
            S["t_max"] = t if S["t_max"] is None or t > S["t_max"] else S["t_max"]
            if pv in ACCEPT_VERS and t < OPEN_AT:
                P["answered_at_early"]["rater %s" % rater] += 1
        for _, d in D:                    # marks at every level of the row
            for m in STOP_MARKS:
                if d.get(m):
                    S["marks"][m] += 1
                    P["marker"]["%s (rater %s)" % (m, rater)] += 1
        code = r.get("item_code")
        for _, d in D[1:]:                # identity inside the payload must equal the row's
            for k in ANNOTATOR_KEYS:
                if k in d and str(d[k]).strip() != rater:
                    P["payload_identity_mismatch"]["annotator (rater %s)" % rater] += 1
            if "item_code" in d and d["item_code"] != code:
                P["payload_identity_mismatch"]["item_code (rater %s)" % rater] += 1
            if "task" in d and base_task(d["task"]) != base_task(task):
                P["payload_identity_mismatch"]["task (rater %s)" % rater] += 1
        pm = task == TASK_PRACTICE or any(bool(d.get("practice")) for _, d in D)
        if code in practice_codes:           # the key decides what is practice (README: 3 practice clips not counted)
            S["by_rater_practice"][rater] += 1
            if not pm:
                S["practice_unmarked"][rater] += 1
            continue
        if code not in key_main:
            P["unknown_item_code"]["rater %s" % rater] += 1
            continue
        if pm:
            P["practice_marker_on_main"]["rater %s" % rater] += 1
            continue
        S["by_rater_main"][rater] += 1
        f, _ = parse_ts(r.get("first_at"))
        if f is not None and t is not None and f != t:
            S["first_ne_answered"][rater] += 1
        copies = [(p, d) for p, d in D if any(q in d for q in QUESTIONS)]   # every place the answers sit
        S["locations"][" + ".join(sorted(p for p, _ in copies)) or "none"] += 1
        # D-619 add. 11: only a rater of the READING SET can stop the read on the shape of his rows. A descriptive-only
        # rater's broken row is dropped and counted later, in read_values -> bad_extra -> "rows_unusable" (an empty or
        # incomplete payload cannot pass its option check), so it is reported without blocking fallback B (Codex, D-619 add. 29).
        if not copies:
            if rater in pair:
                P["no_answer_fields"]["rater %s" % rater] += 1
        elif any(not all(q in d for q in QUESTIONS) for _, d in copies):
            if rater in pair:
                P["answer_copy_incomplete"]["rater %s" % rater] += 1
        entries[(rater, code)].append(dict(line=ln, copies=copies))
    # completeness (README: two annotators, each all 125, independently; any duplicate row stops, no tie-break)
    dup = Counter(r for (r, c), v in entries.items() if len(v) > 1)
    extra_dup = {}
    for r, n in dup.items():
        if r in pair:
            P["duplicate"]["rater %s: %d clips with more than one row" % (r, n)] += 1
        else:
            extra_dup[r] = n          # D-619 add. 11: a descriptive-only rater never stops the main read
    if P.get("page_version"):   # D-652: list counts per version, accepted ones too
        for v in ACCEPT_VERS:
            P["page_version"]["(accepted) %s" % v] += S["by_version"].get(v, 0)
    present = rid_sort({r for r, _ in entries})
    raters = [r for r in pair if r in present]                   # the reading set: the main pair, or fallback B's single rater
    extra = [r for r in present if r not in pair]                # descriptive only (D-619 add. 11)
    if len(raters) != len(pair):
        need = "both complete" if len(pair) == 2 else "it complete"
        for r in pair:
            P["annotator_count"]["main rater %s: %d main rows (the main pair %s is fixed; the read needs %s)"
                                 % (r, S["by_rater_main"].get(r, 0), "+".join(pair), need)] += 1
    for r in raters:                   # completeness of the main pair only; a third rater's gaps do not stop the read
        miss = sorted(c for c in key_main if (r, c) not in entries)
        if miss:
            P["missing_clip"]["rater %s: %d of 125 missing (%s%s)" % (r, len(miss), ", ".join(miss[:10]), " ..." if len(miss) > 10 else "")] += 1
    S["pair"] = tuple(pair)
    S["raters"] = raters
    S["extra_raters"] = extra
    S["extra_dup"] = extra_dup
    # distinct main clips per annotator (rows de-duplicated); the fallback's trigger is read from this, not from row counts
    S["main_clips_by_rater"] = {r: len({c for (rr, c) in entries if rr == r and c in key_main}) for r in present}
    S["extra_rows"] = {r: sum(1 for (rr, _) in entries if rr == r) for r in extra}
    S["practice_only_raters"] = rid_sort(set(S["by_rater_practice"]) - set(present))
    return S, entries, P


def read_values(entries, raters, extra=()):
    """Phase 2 starts here: the first evaluation of answer values. ans[rater][code] = {q: value, note}. The stop says only, per
    annotator OF THE MAIN PAIR, that at least one row is unusable (a value outside the options, or two copies in one row that
    differ); an unusable row of a descriptive-only rater is counted and dropped, and never stops the read (D-619 add. 11)."""
    norm = lambda s: s.strip().lower() if isinstance(s, str) else None
    ans = {r: {} for r in list(raters) + list(extra)}
    bad = set()
    bad_extra = Counter()
    for (r, c), v in entries.items():
        if r not in ans:
            continue
        if len(v) > 1 and r not in raters:
            # A descriptive rater's clip with more than one row is DROPPED, not resolved by taking the first row: the
            # export order must not decide what his distribution says (Codex, D-619 add. 29). A main rater's duplicate
            # already stops the read in phase 1, so this never silently decides anything for the reading set.
            continue
        copies = v[0]["copies"]
        vals = [{q: norm(d.get(q)) for q in QUESTIONS} for _, d in copies]
        notes = [d[NOTE_KEY] for _, d in copies if NOTE_KEY in d]
        if not vals or any(x != vals[0] for x in vals[1:]) or any(n != notes[0] for n in notes[1:]) or \
                any(vals[0][q] not in Q_OPTIONS[q] for q in QUESTIONS):
            if r in raters:
                bad.add(r)
            else:
                bad_extra[r] += 1
            continue
        x = vals[0]
        x[NOTE_KEY] = notes[0] if notes and isinstance(notes[0], str) else ""
        ans[r][c] = x
    lines = ["[answer_unusable] rater %s: at least one main row (a value outside the options, or copies in one row that differ)" % r
             for r in rid_sort(bad)]
    return ans, lines, dict(bad_extra)


def problem_lines(P):
    out = []
    for tok in sorted(P):
        for lab, n in sorted(P[tok].items()):
            out.append("[%s] %s: %d" % (tok, lab, n))
    return out


def fallback_refusals(now, n_fourth=None, n_clips=None, fourth=FOURTH_RATER):
    """Why the registered fallback B does NOT apply; an empty list means it does. Pure, so both sides of every gate can be
    tested with any clock: the backstop must have passed; the fourth annotator must be named (otherwise "the pair is short"
    is not a statement about anybody); and that annotator must be SHORT of the 125 clips -- a complete pair means the main
    read is the one to run, and fallback B must never become a way around it. The single rater's own completeness is not checked
    here: he is the only main rater of this read, so a gap of his stops it through [missing_clip], as for any main rater."""
    out = []
    if fourth is None:
        out.append("the fourth annotator of the main pair has never been named (FOURTH_RATER is None), so no one's "
                   "shortfall can trigger the fallback")
    if now < BACKSTOP_AT:
        out.append("the backstop %s has not passed yet (now %s); the fallback applies only from it on"
                   % (BACKSTOP_AT.isoformat(), now.isoformat(timespec="seconds")))
    if fourth is not None and n_fourth is not None and n_clips is not None and n_fourth >= n_clips:
        out.append("rater %s answered %d of the %d clips: the main pair is COMPLETE, so the fallback does not apply -- run "
                   "the main read, without --fallback-single" % (fourth, n_fourth, n_clips))
    return out


# ---------------------------------------------------------------- analysis (real read only)
def group_of(k):
    for g, sets in GROUPS:
        if k["set"] in sets:
            return g
    return {"control_T2V_measurable": "Control: T2V", "control_Ours_measurable": "Control: ours"}[k["set"]]


def analyse(key_main, raters, ans, sonnet, extra=(), extra_dup=None, bad_extra=None):
    """raters is the reading set: the main pair (two raters), or the single rater of the registered fallback B. With one
    rater everything that needs a SECOND reader is left out and nothing replaces it -- no kappa, no inter-rater table, no
    two-human conclusion per clip, no "both humans" column, no Sonnet-vs-conclusion crosstab, no pass line. What stays is
    exactly what fallback B registers: the four questions' distributions, the share that agrees with the measurer's reason BY
    GROUP, the 24 controls' base rate, and Sonnet vs the human per question -- each already computed per rater in the
    two-rater read, so the fallback subtracts and never recomputes. Two-rater output is unchanged, value for value."""
    single = len(raters) == 1
    A = raters[0]
    B = None if single else raters[1]
    order = sorted(key_main, key=lambda c: key_main[c]["id"])
    res = {"raters": raters}
    if single:
        res["mode"] = FALLBACK_MODE
        res["fallback_note"] = ("registered fallback B (README_analysis.md add. 2; D-619 add. 21 / 25): rater %s alone, "
                                "descriptive. The planned agreement of the main pair %s was NOT completed, so this readout "
                                "carries no kappa, no two-human conclusion and no pass line." % (A, "+".join(MAIN_RATERS)))
        res["answer_distribution_all_clips"] = {q: dict(sorted(Counter(ans[A][c][q] for c in order).items())) for q in QUESTIONS}
    else:
        # 1. inter-rater, all 125, categories as they are
        inter = {}
        for q in QUESTIONS:
            x = [ans[A][c][q] for c in order]
            y = [ans[B][c][q] for c in order]
            po, k = cohen_kappa(x, y, Q_OPTIONS[q])
            conf = {a: {b: sum(1 for u, v in zip(x, y) if u == a and v == b) for b in Q_OPTIONS[q]} for a in Q_OPTIONS[q]}
            inter[q] = dict(n=len(x), n_agree=sum(u == v for u, v in zip(x, y)), pct_agree=float(po * 100),
                            kappa=None if k is None else float(k), kappa_exact=None if k is None else str(k),
                            confusion_rows_rater=A, confusion_cols_rater=B, confusion=conf)
        res["inter_rater"] = inter
    # per clip
    clips = []
    for c in order:
        k = key_main[c]
        cat = k["category"]
        role = "control" if cat == "measurable" else "not_compared" if cat == NOT_COMPARED else "compared"
        rec = dict(id=k["id"], item_code=c, set=k["set"], readout_group=group_of(k), category=cat, reasons=k.get("reasons"),
                   role=role, answers={r: ans[r][c] for r in raters})
        if role == "compared":
            v = {r: verdict(cat, ans[r][c]) for r in raters}
            b = {r: BUCKET[v[r]] for r in raters}
            rec.update(verdict=v, bucket=b)
            if not single:
                rec["human_conclusion"] = conclusion(b[A], b[B])
        for sv, R in sonnet.items():
            s = {q: R[k["id"]][q] for q in QUESTIONS}
            d = dict(answers=s, note=R[k["id"]].get("note"))
            if role == "compared":
                d["verdict"] = verdict(cat, s)
                d["bucket"] = BUCKET[d["verdict"]]
            rec["sonnet_" + sv] = d
        clips.append(rec)
    res["_clips"] = clips
    # 2. versus the measurer, by group
    by = {}
    for g, sets in GROUPS:
        cs = [x for x in clips if x["set"] in sets]
        cmp_ = [x for x in cs if x["role"] == "compared"]
        row = dict(n_clips=len(cs), n_compared=len(cmp_), not_compared_ids=[x["id"] for x in cs if x["role"] == "not_compared"])
        if not single:
            row["two_humans"] = {k: sum(x["human_conclusion"] == k for x in cmp_) for k in CONCLUSIONS}
        row["per_rater"] = {r: {k: sum(x["bucket"][r] == k for x in cmp_) for k in BUCKETS} for r in raters}
        row["sonnet_window"] = {k: sum(x["sonnet_window"]["bucket"] == k for x in cmp_) for k in BUCKETS}
        row["sonnet_first_round"] = {k: sum(x["sonnet_first_round"]["bucket"] == k for x in cmp_) for k in BUCKETS}
        if not single:
            row["verdict_pairs"] = dict(Counter("%s | %s" % (x["verdict"][A], x["verdict"][B]) for x in cmp_))
            row["split_ids"] = [x["id"] for x in cmp_ if x["human_conclusion"] == "split"]
            row["unclear_ids"] = [x["id"] for x in cmp_ if x["human_conclusion"] == "unclear"]
            row["possibly_too_strict_ids"] = [x["id"] for x in cmp_ if x["human_conclusion"] == "possibly_too_strict"]
        bc = {}
        for s in sets:
            for cat in sorted({x["category"] for x in cmp_ if x["set"] == s}):
                cc = [x for x in cmp_ if x["set"] == s and x["category"] == cat]
                e = dict(n=len(cc))
                if not single:
                    e["two_humans"] = {k: sum(x["human_conclusion"] == k for x in cc) for k in CONCLUSIONS}
                e["per_rater"] = {r: dict(Counter(x["verdict"][r] for x in cc)) for r in raters}
                bc["%s / %s" % (s, cat)] = e
        row["by_set_and_reason"] = bc
        by[g] = row
    res["vs_measurer"] = by
    # 3. answers by set (tables.py section E), controls = base rate
    def tab_e(get, cs):
        n = len(cs)
        c = lambda f, a: sum(get(x)[f] == a for x in cs)
        return dict(n=n, event_yes=c("event_occurs", "yes"), event_no=c("event_occurs", "no"), event_unclear=c("event_occurs", "unclear"),
                    objects_all_visible=c("objects_visible", "yes"), readable_yes=c("readable", "yes"),
                    event_yes_and_readable_yes=sum(get(x)["event_occurs"] == "yes" and get(x)["readable"] == "yes" for x in cs))
    te = {}
    for lab, sets in TABLE_E_SETS:
        cs = [x for x in clips if x["set"] in sets]
        row = {"rater %s" % r: tab_e(lambda x, r=r: x["answers"][r], cs) for r in raters}
        row["sonnet_first_round"] = tab_e(lambda x: x["sonnet_first_round"]["answers"], cs)
        row["sonnet_window"] = tab_e(lambda x: x["sonnet_window"]["answers"], cs)
        if not single:
            row["both_humans_event_yes_and_readable_yes"] = sum(all(x["answers"][r]["event_occurs"] == "yes" and x["answers"][r]["readable"] == "yes"
                                                                    for r in raters) for x in cs)
        te[lab] = row
    res["answers_by_set"] = te
    dist = {}
    for s in sorted({x["set"] for x in clips}):
        cs = [x for x in clips if x["set"] == s]
        dist[s] = {"rater %s" % r: dict(sorted(Counter("%s=%s" % (q, x["answers"][r][q]) for x in cs for q in QUESTIONS).items())) for r in raters}
    res["answer_distribution_by_set"] = dist
    ctrl = [x for x in clips if x["role"] == "control"]
    res["controls_base_rate"] = dict(n=len(ctrl), table_e_rows=[l for l, s in TABLE_E_SETS if set(s) <= set(CONTROL_SETS)],
                                     all_24={"rater %s" % r: tab_e(lambda x, r=r: x["answers"][r], ctrl) for r in raters})
    if not single:
        res["controls_base_rate"]["all_24_both_humans_event_yes_and_readable_yes"] = sum(
            all(x["answers"][r]["event_occurs"] == "yes" and x["answers"][r]["readable"] == "yes" for r in raters) for x in ctrl)
    # 4. report only: Sonnet vs humans (README: per-question agreement); the verdict-bucket comparisons are exploratory
    cmp_all = [x for x in clips if x["role"] == "compared"]
    svh = {}
    for sv in ("window", "first_round"):
        k = "sonnet_" + sv
        d = {"per_question": {q: {"rater %s" % r: dict(n=len(clips), n_agree=sum(x[k]["answers"][q] == x["answers"][r][q] for x in clips))
                                  for r in raters} for q in QUESTIONS}}
        if not single:
            # The exploratory block stays out of the fallback: fallback B registers the PER-QUESTION agreement only, and an
            # "exploratory" label does not make a verdict-bucket agreement a registered result (Codex, D-619 add. 29).
            ex = {"label": "exploratory, report only (not in README_analysis.md)"}
            ex["bucket_vs_each_rater"] = {"rater %s" % r: dict(n=len(cmp_all), n_agree=sum(x[k]["bucket"] == x["bucket"][r] for x in cmp_all)) for r in raters}
            ex["crosstab_sonnet_bucket_x_two_human_conclusion"] = {b: {c: sum(x[k]["bucket"] == b and x["human_conclusion"] == c for x in cmp_all)
                                                                       for c in CONCLUSIONS} for b in BUCKETS}
            dfn = [x for x in cmp_all if x["human_conclusion"] in ("confirmed", "possibly_too_strict")]
            ex["vs_two_human_conclusion_where_both_agree"] = dict(
                definition="clips whose two-human conclusion is confirmed or possibly too strict; Sonnet agrees if its bucket is the same",
                n=len(dfn), n_agree=sum({"confirmed": "confirmed", "possibly_too_strict": "too_strict"}[x["human_conclusion"]] == x[k]["bucket"] for x in dfn))
            d["exploratory_report_only"] = ex
        svh[sv] = d
    res["sonnet_vs_humans_report_only"] = svh
    # 5. descriptive only: any rater outside the main pair (D-619 add. 11). No kappa, no verdict, no conclusion --
    #    these numbers must not be readable as a second main indicator.
    ex_r = [r for r in (extra or ()) if r in ans]
    dsc = {"label": "descriptive only -- not a main indicator; no kappa, no verdict, no conclusion (D-619 add. 11)"}
    if single:
        dsc["reading_rater"] = A      # fallback B: the short main-pair rater is in here too, like any other outside rater
    else:
        dsc["main_pair"] = [A, B]
    dsc["raters"] = ex_r
    for r in ex_r:
        own = {c: ans[r][c] for c in ans[r] if c in key_main}
        d = {"n_main_clips_answered": len(own),
             "answer_distribution": {q: dict(sorted(Counter(own[c][q] for c in own).items())) for q in QUESTIONS},
             "clips_with_more_than_one_row": (extra_dup or {}).get(r, 0), "rows_unusable": (bad_extra or {}).get(r, 0)}
        if d["clips_with_more_than_one_row"]:
            d["raw_agreement"] = None
            d["note"] = ("%d of this rater's clips carry more than one row; those clips are dropped whole -- the export order "
                         "must not decide which answer counts -- so the numbers above are the remaining clips and no agreement "
                         "is reported" % d["clips_with_more_than_one_row"])
        else:
            d["raw_agreement"] = {}
            for m in raters:
                over = sorted(c for c in own if c in ans.get(m, {}))
                d["raw_agreement"]["vs rater %s" % m] = dict(
                    n_overlap=len(over),
                    per_question={q: dict(n=len(over), n_agree=sum(own[c][q] == ans[m][c][q] for c in over),
                                          pct=(float(100.0 * sum(own[c][q] == ans[m][c][q] for c in over) / len(over))
                                               if over else None))
                                  for q in QUESTIONS})
        dsc["rater %s" % r] = d
    res["descriptive_third_party"] = dsc
    return res


# ---------------------------------------------------------------- printing
def keys_line(known, unk):
    names = sorted(unk.get("names", ()))
    return "%s | other keys: %d occurrences; names not in any option set: %s" % (dict(sorted(known.items())), unk["n"], names)


def print_dry(S, files, P, gst, ret, pair=MAIN_RATERS, fb_refusals=None):
    print("U125 readout -- DRY (structure only; no answer value is evaluated)")
    print("returns file: %s" % ret)
    print("files in its directory: %s" % ", ".join(safe_label(f) for f in files))
    print("lines: %d (not JSON: %d)" % (S["n_lines"], S["bad_json"]))
    print("non-U125 rows by kind / task: %s" % dict(sorted(S["other_rows"].items())))
    print("non-U125 rows carrying a U125 item code: %d" % S["other_rows_with_u125_code"])
    print("U125 non-answer lines by kind: %s" % dict(sorted(S["u125_nonanswer"].items())))
    print("U125 answer rows: %d" % S["u125_answer_rows"])
    print("  by page version: %s" % dict(sorted(S["by_version"].items())))
    print("  by task: %s" % dict(sorted(S["by_task"].items())))
    print("  answered_at range (UTC+8): %s -> %s" % (utc8(S["t_min"]), utc8(S["t_max"])))
    print("  row-level field names: %s" % keys_line(S["top_keys"], S["unknown_top"]))
    print("  field names inside the row (all levels): %s" % keys_line(S["nested_keys"], S["unknown_nested"]))
    print("  answer payload type: %s" % dict(sorted(S["payload_type"].items())))
    print("  where the four answers sit (main rows): %s" % dict(sorted(S["locations"].items())))
    print("  marks on rows (any level): %s" % dict(sorted(S["marks"].items())))
    print("completeness per annotator (main clips of 125; practice rows dropped):")
    for r in rid_sort(set(S["by_rater_main"]) | set(S["by_rater_practice"])):
        n = S["by_rater_main"].get(r, 0)
        print("  rater %s: main rows %d, practice rows %d (not marked practice %d), first_at != answered_at %d, distinct main clips %d"
              % (r, n, S["by_rater_practice"].get(r, 0), S["practice_unmarked"].get(r, 0), S["first_ne_answered"].get(r, 0),
                 S["main_clips_by_rater"].get(r, 0)))
    if tuple(pair) == tuple(MAIN_RATERS):
        print("main pair (fixed in the script): %s -> present %s | descriptive only: %s | practice only: %s"
              % ("+".join(MAIN_RATERS), S["raters"], S["extra_raters"], S["practice_only_raters"]))
    else:
        print("FALLBACK B requested: reading set %s (the main pair is %s) -> present %s | descriptive only: %s | practice only: %s"
              % ("+".join(pair), "+".join(MAIN_RATERS), S["raters"], S["extra_raters"], S["practice_only_raters"]))
        print("fallback B applies: %s" % ("yes" if not fb_refusals else
                                           "NO -- a real read would be REFUSED: " + "; ".join(fb_refusals)))
    print("real read: only from %s (this file: %s)" % (CANON, "yes" if SCRIPT == os.path.realpath(CANON) else "NO"))
    print("git: %s" % ("ok, HEAD %s" % gst["head"] if gst["ok"] else "real read would be REFUSED: %s" % gst["why"]))
    print("in %s: %s" % (OUT_DIR, ", ".join("%s %s" % (os.path.basename(p), "EXISTS" if os.path.exists(p) else "absent") for p in (LOCK, OUT_CLIPS, OUT_JSON))))
    lines = problem_lines(P)
    print("structural stops a real read would hit: %s" % ("none" if not lines else ""))
    for l in lines:
        print("  " + l)
    print("(answer values are evaluated only in the real read)")


def fmt_k(k):
    return "undefined" if k is None else "%.3f" % k


def print_descriptive(res, head):
    """Section 5, printed the same way in both modes: the raters outside the reading set."""
    d0 = res.get("descriptive_third_party") or {}
    if not d0.get("raters"):
        return
    print("\n5. Descriptive only -- NOT a main indicator, no kappa, no conclusion: %s" % head)
    for r in d0["raters"]:
        d = d0["rater %s" % r]
        print("   rater %s: %d of the 125 clips counted (clips with more than one row, dropped whole: %d; unusable rows: %d)"
              % (r, d["n_main_clips_answered"], d["clips_with_more_than_one_row"], d["rows_unusable"]))
        print("     answer distribution: %s" % json.dumps(d["answer_distribution"], sort_keys=True))
        if d["raw_agreement"] is None:
            print("     raw agreement: not reported (%s)" % d.get("note", ""))
        else:
            for m, v in d["raw_agreement"].items():
                print("     raw agreement %s on the %d clips both answered: %s"
                      % (m, v["n_overlap"], ", ".join("%s %d/%d" % (q, x["n_agree"], x["n"]) for q, x in v["per_question"].items())))


def print_written(meta):
    print("\nwritten before printing: %s (sha256 %s), %s (sha256 %s); lock kept: %s"
          % (OUT_CLIPS, meta["per_clip_sha256"][:16], OUT_JSON, meta["out_json_sha256"][:16], LOCK))


def print_real_single(res, meta):
    """The registered fallback B: one rater, descriptive. Every line that would read as a two-rater result is absent."""
    A = res["raters"][0]
    fb = meta.get("fallback") or {}
    n_clips = fb.get("n_clips", 125)
    print("REGISTERED FALLBACK B (README_analysis.md add. 2; D-619 add. 21 / 25): rater %s ALONE, descriptive." % A)
    print("The planned main pair %s was NOT completed: rater %s has %d of %d clips in the returns snapshot read here (checked"
          % ("+".join(meta.get("main_raters") or MAIN_RATERS), fb.get("fourth_rater"), fb.get("fourth_rater_clips_in_snapshot", 0),
             n_clips))
    print("%s; the backstop was %s, and his state AT it is the dry run recorded in D-619 add. 25, not this count)."
          % (fb.get("checked_at"), fb.get("backstop")))
    print("No Cohen kappa, no two-human conclusion, no verdict on the measurer, no pass line -- by the registered rule, not by choice here.")
    print("\n1. Answer distribution, all %d clips, rater %s" % (n_clips, A))
    print("| question | distribution |\n|---|---|")
    for q, d in res["answer_distribution_all_clips"].items():
        print("| %s | %s |" % (q, ", ".join("%s %d" % (k, v) for k, v in d.items())))
    print("\n2. Agreement with the measurer's REASON, by group -- rater %s alone (confirmed / possibly too strict / unclear)" % A)
    print("   What the three numbers are: his four answers mapped onto the measurer's stated reason by the rule fixed in")
    print("   build_sheets.py lines 7-15 BEFORE any sheet was looked at. They are not a verdict on the measurer, and the")
    print("   'confirmed %' column is the share of compared clips whose answers agree with the reason under that mapping.")
    print("   PhysAgent's %d mask-gate clips are not compared. For motion_law_misfit the rule itself says stills cannot settle" % N_MASK)
    print("   the motion law, so its 'possibly too strict' count is only an upper bound on pickiness, not a disagreement.")
    print("| group | n | rater %s | confirmed %% | Sonnet, PhysAgent on measurer window | Sonnet first round |\n|---|---|---|---|---|---|" % A)
    f = lambda c: "%d / %d / %d" % (c["confirmed"], c["too_strict"], c["unclear"])
    for g, d in res["vs_measurer"].items():
        lab = g + (" (%d mask-gate clips not compared)" % len(d["not_compared_ids"]) if d["not_compared_ids"] else "")
        c = d["per_rater"][A]
        print("| %s | %d | %s | %s |  %s | %s |" % (lab, d["n_compared"], f(c), pct(c["confirmed"], d["n_compared"]),
                                                    f(d["sonnet_window"]), f(d["sonnet_first_round"])))
    print("\n   By set and reason (rater %s's answers under the same pre-registered mapping, before they are bucketed):" % A)
    for g, d in res["vs_measurer"].items():
        for k, v in d["by_set_and_reason"].items():
            print("   %s: n %d  %s" % (k, v["n"], json.dumps(v["per_rater"][A], sort_keys=True)))
    print("\n3. Answers by set (tables.py section E); the two control rows are the base rate on clips the measurer reads fine")
    print("| set | who | n | event yes | no | unclear | objects all visible | readable yes | event yes and readable yes |\n|---|---|---|---|---|---|---|---|---|")
    for lab, row in res["answers_by_set"].items():
        for who in ["rater %s" % A, "sonnet_window", "sonnet_first_round"]:
            e = row[who]
            print("| %s | %s | %d | %d | %d | %d | %d | %d | %d |" % (lab, who, e["n"], e["event_yes"], e["event_no"], e["event_unclear"],
                                                                      e["objects_all_visible"], e["readable_yes"], e["event_yes_and_readable_yes"]))
    cb = res["controls_base_rate"]
    print("   base rate on the %d controls (rows %s): %s" % (cb["n"], ", ".join(cb["table_e_rows"]), json.dumps(cb["all_24"], sort_keys=True)))
    print("\n4. Report only: Sonnet vs the human, per question")
    for sv, d in res["sonnet_vs_humans_report_only"].items():
        print("   Sonnet %s, per question:" % sv)
        for q, v in d["per_question"].items():
            print("     %s: " % q + ", ".join("%s %d / %d" % (r, x["n_agree"], x["n"]) for r, x in v.items()))
    print("   (per-question agreement only -- fallback B registers nothing else here; no verdict-bucket agreement is reported)")
    print_descriptive(res, "every rater outside the reading set, rater %s of the planned pair among them" % fb.get("fourth_rater"))
    print_written(meta)


def print_real(res, meta):
    if len(res["raters"]) == 1:
        return print_real_single(res, meta)
    A, B = res["raters"]
    print("annotators paired by the id in the returned rows: rater %s, rater %s" % (A, B))
    print("\n1. Inter-rater, all 125 clips (categories as they are; unclear is a category)")
    print("| question | agree | % | Cohen kappa |\n|---|---|---|---|")
    for q, d in res["inter_rater"].items():
        print("| %s | %d / %d | %.1f | %s |" % (q, d["n_agree"], d["n"], d["pct_agree"], fmt_k(d["kappa"])))
    print("\n2. Versus the measurer (build_sheets.py rules). Two-human conclusion per clip:")
    print("| group | n | confirmed | possibly too strict | split | unclear |\n|---|---|---|---|---|---|")
    for g, d in res["vs_measurer"].items():
        t = d["two_humans"]
        n = d["n_compared"]
        lab = g + (" (%d mask-gate clips not compared)" % len(d["not_compared_ids"]) if d["not_compared_ids"] else "")
        print("| %s | %d | %d | %d (%s%%) | %d | %d |" % (lab, n, t["confirmed"], t["possibly_too_strict"], pct(t["possibly_too_strict"], n), t["split"], t["unclear"]))
    print("\n   Each rater alone, Sonnet's columns (confirmed / possibly too strict / unclear):")
    print("| group | n | rater %s | rater %s | Sonnet, PhysAgent on measurer window | Sonnet first round |\n|---|---|---|---|---|---|" % (A, B))
    for g, d in res["vs_measurer"].items():
        f = lambda c: "%d / %d / %d" % (c["confirmed"], c["too_strict"], c["unclear"])
        print("| %s | %d | %s | %s | %s | %s |" % (g, d["n_compared"], f(d["per_rater"][A]), f(d["per_rater"][B]), f(d["sonnet_window"]), f(d["sonnet_first_round"])))
    for g, d in res["vs_measurer"].items():
        print("   %s: split %s | unclear %s" % (g, d["split_ids"] or "-", d["unclear_ids"] or "-"))
    print("\n   By set and reason (two humans: confirmed / possibly too strict / split / unclear):")
    for g, d in res["vs_measurer"].items():
        for k, v in d["by_set_and_reason"].items():
            t = v["two_humans"]
            print("   %s: n %d  %d / %d / %d / %d" % (k, v["n"], t["confirmed"], t["possibly_too_strict"], t["split"], t["unclear"]))
    print("\n3. Answers by set (tables.py section E); the two control rows are the base rate on clips the measurer reads fine")
    print("| set | who | n | event yes | no | unclear | objects all visible | readable yes | event yes and readable yes |\n|---|---|---|---|---|---|---|---|---|")
    for lab, row in res["answers_by_set"].items():
        for who in ["rater %s" % A, "rater %s" % B, "sonnet_window", "sonnet_first_round"]:
            e = row[who]
            print("| %s | %s | %d | %d | %d | %d | %d | %d | %d |" % (lab, who, e["n"], e["event_yes"], e["event_no"], e["event_unclear"], e["objects_all_visible"], e["readable_yes"], e["event_yes_and_readable_yes"]))
        print("| %s | both humans | | | | | | | %d |" % (lab, row["both_humans_event_yes_and_readable_yes"]))
    print("\n4. Report only: Sonnet vs humans")
    for sv, d in res["sonnet_vs_humans_report_only"].items():
        print("   Sonnet %s, per question:" % sv)
        for q, v in d["per_question"].items():
            print("     %s: " % q + ", ".join("%s %d / %d" % (r, x["n_agree"], x["n"]) for r, x in v.items()))
        ex = d["exploratory_report_only"]
        print("     exploratory, report only: verdict bucket: " + ", ".join("%s %d / %d" % (r, x["n_agree"], x["n"]) for r, x in ex["bucket_vs_each_rater"].items()))
        w = ex["vs_two_human_conclusion_where_both_agree"]
        print("     exploratory, report only: vs two-human conclusion (where it is confirmed or possibly too strict): %d / %d" % (w["n_agree"], w["n"]))
        print("     exploratory, report only: crosstab Sonnet bucket x two-human conclusion: %s" % json.dumps(ex["crosstab_sonnet_bucket_x_two_human_conclusion"]))
    print_descriptive(res, "rater(s) outside the main pair %s+%s" % (A, B))
    print_written(meta)


# ---------------------------------------------------------------- real read: lock and publish
def make_lock(gst, ret, rsha, mode="main_pair"):
    try:
        fd = os.open(LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError:
        raise Halt(4, "REFUSED [lock_exists]: %s was created by another read" % LOCK, [])
    rec = dict(pid=os.getpid(), utc=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), script=SCRIPT,
               script_commit=gst["head"], script_file_commit=gst["last_commit_of_file"], returns_file=ret, returns_sha256=rsha,
               mode=mode)
    try:
        os.write(fd, (json.dumps(rec) + "\n").encode())
        os.fsync(fd)
        os.close(fd)
    except OSError as e:
        # The lock we just created must not outlive a failure to write it: nothing has been parsed, so a leftover lock
        # would present an unread readout as one in flight and block every later run (Codex, D-619 add. 29).
        try:
            os.close(fd)
        except OSError:
            pass
        try:
            os.remove(LOCK)
        except OSError:
            pass
        raise Halt(5, "ERROR: could not write the lock %s (%s: %s); nothing parsed, nothing written, and the lock this run "
                      "created was removed" % (LOCK, type(e).__name__, e), [])
    return rec


def publish(items):
    """items: [(final_path, text)], renamed in this order (per-clip first, summary last). Raises Halt(5) naming what exists."""
    tmps = []
    try:
        for final, text in items:
            fd, tmp = tempfile.mkstemp(dir=OUT_DIR, prefix=".u125_tmp_")
            tmps.append((tmp, final, text))
            with os.fdopen(fd, "w") as f:
                f.write(text)
                f.flush()
                os.fsync(f.fileno())
    except OSError as e:
        for tmp, _, _ in tmps:
            if os.path.exists(tmp):
                os.remove(tmp)
        raise Halt(5, "STOPPED: could not write the temp outputs (%s: %s); no output exists. %s" % (type(e).__name__, e, LOCK_KEPT), [])
    done = []
    for i, (tmp, final, text) in enumerate(tmps):
        try:
            if os.path.exists(final):
                raise FileExistsError(final)
            os.rename(tmp, final)
        except OSError as e:
            for t2, _, _ in tmps[i:]:
                if os.path.exists(t2):
                    os.remove(t2)
            rest = [f for _, f, _ in tmps[i:]]
            raise Halt(5, "STOPPED: publishing %s failed (%s: %s). Exists now: %s. Does not exist: %s. The read is NOT complete. %s"
                       % (final, type(e).__name__, e, done or "none", rest, LOCK_KEPT), [])
        done.append(final)
    for _, final, text in tmps:
        with open(final) as f:
            if f.read() != text:
                raise Halt(5, "STOPPED: read-back mismatch on %s. %s" % (final, LOCK_KEPT), [])


def real_read(ret, files, fallback=False, now=None):
    now = now or dt.datetime.now(dt.timezone.utc)
    pair = (FALLBACK_RATER,) if fallback else MAIN_RATERS
    here = SCRIPT
    if here != os.path.realpath(CANON):
        raise Halt(4, "REFUSED [not_canonical]: a real read runs only from %s, not %s" % (CANON, here), [])
    ex = [p for p in (LOCK, OUT_CLIPS, OUT_JSON) if os.path.exists(p)]
    if ex:
        raise Halt(4, "REFUSED [output_exists]: %s exist(s); this readout is read once" % ex, [])
    gst = git_state()
    if not gst["ok"]:
        raise Halt(4, "REFUSED [git]: %s: %s; commit it unmodified before the real read" % (SCRIPT, gst["why"]), [])
    print("U125 readout -- REAL, single read. Script %s read under commit %s (file last changed in %s, blob %s)"
          % (gst["path"], gst["head"], gst["last_commit_of_file"], gst["blob"][:12]))
    if fallback:                                  # fallback B's data-free gates, before load_key / make_lock: no lock is left behind
        pre = fallback_refusals(now)
        if pre:
            raise Halt(4, "REFUSED [fallback_not_applicable]: --fallback-single was given, but the registered fallback B does not "
                          "apply. Nothing parsed, nothing written, no lock created. Why:", pre)
        # No outcome word in this banner: it is printed before anything is parsed, and the dry/failure tests check that a run
        # which evaluated no answer value printed no outcome. What fallback B does and does not report is stated in print_real_single.
        print("mode: REGISTERED FALLBACK B -- reading rater %s ALONE, descriptively (the main pair is %s)"
              % (FALLBACK_RATER, "+".join(MAIN_RATERS)))
    elif FOURTH_RATER is None:                    # D-619 add. 21; before load_key / make_lock, so no lock is left behind
        raise Halt(3, "STOP: the fourth annotator of the main pair has not been named yet (D-619 add. 21). Set FOURTH_RATER "
                      "in %s to that annotator id and commit it, then read. Nothing parsed, nothing written, no lock created."
                   % CANON, [])
    key_main, prac = load_key()
    qinfo = check_questions()
    sonnet = load_sonnet(key_main)
    data = open(ret, "rb").read()                 # read once: the bytes hashed into the lock are the bytes parsed
    rsha = sha256_bytes(data)
    try:
        lock = make_lock(gst, ret, rsha, FALLBACK_MODE if fallback else "main_pair")   # before any row is parsed
    except OSError as e:
        raise Halt(5, "ERROR: could not create the lock %s (%s); nothing parsed, nothing written" % (LOCK, type(e).__name__), [])
    # ---- phase 1: structure only; a stop or error removes the lock. The lock line is printed INSIDE this block, so that a
    #      failing stdout (a closed pipe, a full disk) also removes the lock instead of leaving one behind (Codex, add. 29).
    try:
        print("lock: %s (returns sha256 %s)" % (LOCK, rsha[:16]))
        S, entries, P = scan(data, ret, key_main, prac, pair)
        if fallback:                              # the trigger, read from the rows: the named fourth rater must be SHORT
            why = fallback_refusals(now, S["main_clips_by_rater"].get(FOURTH_RATER, 0), len(key_main))
            if why:
                raise Halt(4, "REFUSED [fallback_not_applicable] (phase 1, no answer value evaluated): nothing written, lock "
                              "removed. Why:", why)
        if problem_lines(P):
            raise Halt(3, "STOP (phase 1, no answer value evaluated): the returns break a rule; nothing written, lock removed. Counts only:",
                       problem_lines(P))
    except BaseException as e:
        os.remove(LOCK)
        if isinstance(e, Halt):
            raise
        raise Halt(5, "ERROR in phase 1 (%s; no answer value evaluated); lock removed" % type(e).__name__, [])
    # ---- phase 2: from the first evaluation of an answer value on, the lock stays whatever happens
    try:
        ans, bad, bad_extra = read_values(entries, S["raters"], S["extra_raters"])
        if bad:
            raise Halt(3, "STOP (phase 2): answers unusable; nothing written. " + LOCK_KEPT, bad)
        res = analyse(key_main, S["raters"], ans, sonnet, S["extra_raters"], S["extra_dup"], bad_extra)
        clips = res.pop("_clips")
        per_clip_text = "".join(json.dumps(x, ensure_ascii=False, sort_keys=True) + "\n" for x in clips)
        rules = dict(conclusion="any verdict unclear -> unclear; both confirmed -> confirmed; both too strict -> possibly too strict; otherwise split",
                     buckets=BUCKET, comparison="build_sheets.py header; verdict() = analyze_ratings.py", pass_line=None)
        fb_meta = None
        if fallback:
            rules = dict(buckets=BUCKET, comparison="build_sheets.py header; verdict() = analyze_ratings.py", pass_line=None,
                         conclusion_not_defined="one rater: no two-human conclusion and no kappa exist, so none is reported (fallback B)")
            fb_meta = dict(mode=FALLBACK_MODE, rule="README_analysis.md:22 (add. 2, written 2026-11-13); D-619 add. 21 / 25",
                           reading_rater=FALLBACK_RATER, fourth_rater=FOURTH_RATER,
                           fourth_rater_clips_in_snapshot=S["main_clips_by_rater"].get(FOURTH_RATER, 0), n_clips=len(key_main),
                           counts_are="of the returns snapshot read here, not of the state at the backstop instant: this file is "
                                      "a cumulative export, so a row he added after the backstop (while still short of the 125) "
                                      "is counted here too. The state AT the backstop is the dry run recorded in D-619 add. 25.",
                           backstop=BACKSTOP_AT.isoformat(), checked_at=now.isoformat(timespec="seconds"),
                           not_completed="the planned two-rater agreement of the main pair %s" % "+".join(MAIN_RATERS))
        meta = dict(script=gst, lock=lock, readout_utc=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                    returns_file=ret, returns_sha256=rsha, returns_lines=S["n_lines"],
                    key=dict(path=KEY_PATH, sha256=KEY_SHA256), questions=qinfo,
                    sonnet=dict(dir=SON_DIR, first_round=SONNET_FIRST, physagent_window=dict([SONNET_PA_RS])),
                    readout_mode=FALLBACK_MODE if fallback else "main_pair", reading_raters=list(pair), fallback=fb_meta,
                    main_raters=list(MAIN_RATERS), descriptive_raters=S["extra_raters"],
                    descriptive_rows_by_rater=S["extra_rows"], descriptive_clips_with_more_than_one_row=S["extra_dup"],
                    descriptive_rows_unusable=bad_extra,
                    accepted_versions=ACCEPT_VERS, open_at=OPEN_AT.isoformat(), u125_rows_by_version=dict(S["by_version"]),
                    u125_rows_by_task=dict(S["by_task"]), answered_at_range=[utc8(S["t_min"]), utc8(S["t_max"])],
                    main_rows_by_rater=dict(S["by_rater_main"]), practice_rows_dropped_by_rater=dict(S["by_rater_practice"]),
                    practice_only_raters=S["practice_only_raters"], first_at_ne_answered_at_by_rater=dict(S["first_ne_answered"]),
                    rules=rules,
                    per_clip_file=OUT_CLIPS, per_clip_sha256=sha256_bytes(per_clip_text.encode()))
        text = json.dumps(dict(meta=meta, **res), ensure_ascii=False, indent=1) + "\n"
        publish([(OUT_CLIPS, per_clip_text), (OUT_JSON, text)])
        meta["out_json_sha256"] = sha256_bytes(text.encode())
    except Halt as h:
        raise
    except BaseException as e:
        raise Halt(5, "STOPPED in phase 2 (%s); nothing from the answers printed. %s" % (type(e).__name__, LOCK_KEPT), [])
    print_real(res, meta)
    return 0


# ---------------------------------------------------------------- main
def run(argv):
    ap = argparse.ArgumentParser(description="U125 single-read readout (see the module docstring)")
    ap.add_argument("--returns", help="one day's directory holding submissions.jsonl, or that file (or U125_RETURNS)")
    ap.add_argument("--dry", action="store_true", help="structure only (same as U125_DRY=1)")
    ap.add_argument("--fallback-single", action="store_true",
                    help="the registered fallback B: read FALLBACK_RATER alone, descriptively (see the module docstring). "
                         "Refused unless the backstop has passed and the fourth annotator is short of the 125 clips.")
    args = ap.parse_args(argv)
    dry = args.dry or os.environ.get("U125_DRY", "") not in ("", "0")
    ret, files = resolve_returns(args.returns)
    pair = (FALLBACK_RATER,) if args.fallback_single else MAIN_RATERS
    if dry:
        key_main, prac = load_key()
        S, entries, P = scan(open(ret, "rb").read(), ret, key_main, prac, pair)
        fb = (fallback_refusals(dt.datetime.now(dt.timezone.utc), S["main_clips_by_rater"].get(FOURTH_RATER, 0), len(key_main))
              if args.fallback_single else None)
        print_dry(S, files, P, git_state(), ret, pair, fb)
        return 0
    return real_read(ret, files, args.fallback_single)


def main(argv=None):
    try:
        return run(sys.argv[1:] if argv is None else argv)
    except Halt as h:
        print(h.head)
        for l in h.problems:
            print("  " + l)
        return h.code


if __name__ == "__main__":
    sys.exit(main())
