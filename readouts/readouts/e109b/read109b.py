#!/usr/bin/env python3
"""EXP-109b readout: the VideoCoCo row of Table 4 (100-task subset, Unseen 300, Hard 76) after its 52 no-clip tasks were rerun
with the wrapper's repair limit raised from 2 to 8. Drafted 2026-11-10 for research review, before any EXP-109b result exists;
revised the same day after the Codex review state/codex/EXP-109b-reader/01.md and the research rulings on it.

Binding rule: exp/queue/EXP-109b.md section 3 (cited as "spec 3"). Old readers whose numbers this merges into:
  subset100          readouts/readouts/e078/read078_v1.py  (MAIN row: per_task_v1b.jsonl, no draft = fail)
  unseen300, hard76  readouts/readouts/e109/readvc.py      (its saved per-task statuses in readvc.json)
Neither can be imported: readvc.py refuses at import when readvc.json exists (l.27-28) and runs its whole read at module level;
read078_v1.py reads its inputs and prints Ours numbers at module level. The few functions needed are copied, each with its
source lines. The pass rule itself is called: srm.consts.PRIMARY and srm.tolerance.within (as readvc.py l.29-31).
Ours (the paired difference) = the Table 4 row "Qwen3.5-397B + Ours" (paper/tables/gen/main_compact.tex): on the subset the arm
read078_v1.py pairs with (EXP-032 locked b8); on Unseen / Hard the Checker block's "+ Ours (reconciliation)" cells
(paper/tools/make_main_compact.py l.267): EXP-052 A_locked and the EXP-061 bf16 R9 set. See SRC below.

usage (python3 -I):
  E109B_DRY=1 <env> python3 -I read109b.py    structure only: rows, versions, terminal states, the void list, the Ours sources
                                              against Table 4; no VideoCoCo pass / fail evaluation, nothing written
  <env> python3 -I .../e109b/read109b.py | tee read109b_out.txt     the one real read per split, only from the canonical path,
                                              only when this file is committed and unmodified; refuses if read109b_<split>.json
                                              or read109b_<split>.lock exists
env, one set per split S in SUBSET100, UNSEEN300, HARD76:
  E109B_PT_<S>     the runner's per-task table for that split (tools/exp078/v1_score.py columns)
  E109B_SCORE_<S>  dir holding meas_[0-9]*.jsonl and gate_[0-9]*.jsonl (and mind_[0-9]*.jsonl for subset100); video_id = task id
  E109B_RUN_<S>    run dir with <task>/timing.json and the task's other files (error.json, gen_skip.json, plan.json, script.py,
                   script_repair.py, video.mp4, omniweaving_v1.mp4); one dir may serve all splits (spec 6)
and once:
  E109B_VOID       jsonl, one row per voided attempt: task, split, attempt (1-based), class (one of VOID_CLASSES), gen_calls (int >= 0),
                   log (an existing file; relative = next to the void list); required (an empty file means none)
  E109B_SPLITS     comma-separated, each of subset100,unseen300,hard76 at most once (default: all three)
  E109B_RULED      research's rulings for held (unlisted) classes only, per type or per task:
                   'type=method,type2=infra,task:<id>=method' (spec 3 third bullet); a task may be covered by one ruling only
locks: a real read creates read109b_<split>.lock (O_EXCL) holding the sha16 of every rerun input. A stop in the structure phase removes
it; from the first evaluation of rerun outcomes on, a stop or crash keeps it (a re-read then needs a DECISIONS entry and manual removal).
  E109B_SYNTHETIC_ROOT  tests only (test109b.py): old sources and outputs move under this root; outputs are flagged synthetic
exit: 0 done; 1 a stop (nothing computed, printed or written); 2 refused (wrong path, output or lock exists).
"""
import collections, glob, hashlib, json, os, re, subprocess, sys, time
import numpy as np

C = collections.Counter
SPLITS_ALL = ("subset100", "unseen300", "hard76")
PV_REAL = os.environ.get("SRM_REPO_ROOT", "<REPO_ROOT>")
CK_REAL = os.environ.get("SRM_RUNS_ROOT", "<RUNS_ROOT>")
CANON = f"{PV_REAL}/readouts/readouts/e109b/read109b.py"  # the only copy that may do a real read
OUTDIR_REAL = f"{PV_REAL}/readouts/readouts/e109b"       # fixed; not derived from where the script sits
ENV = os.environ.get
DRY = ENV("E109B_DRY") == "1"
SYNTH = ENV("E109B_SYNTHETIC_ROOT", "")
PV, CK, OUTDIR = (f"{SYNTH}/PV", f"{SYNTH}/CK", f"{SYNTH}/out") if SYNTH else (PV_REAL, CK_REAL, OUTDIR_REAL)

sys.dont_write_bytecode = True         # leave no .pyc next to shared code
sys.path.insert(0, PV_REAL + "")  # the pass-rule library is always the real one, synthetic or not
from srm.consts import PRIMARY  # noqa: E402
from srm.tolerance import within  # noqa: E402

E61 = f"{PV}/exp/results/EXP-061"
SRC = dict(
    tasks=f"{PV}/exp/queue/EXP-109b_tasks.txt",                                       # spec 1, frozen
    v1b=f"{CK}/EXP-078/v1score/per_task_v1b.jsonl",                                   # read078_v1.py l.8
    out078=f"{PV}/readouts/readouts/e078/read078_v1_out.txt",          # its saved output (real read: the copies must reproduce it)
    readvc=f"{PV}/readouts/readouts/e109/readvc.json",                 # readvc.py's saved read (l.276-279)
    inputs=f"{CK}/EXP-109/physagent/inputs/inputs.jsonl",                            # readvc.py l.47-49 (split of each task)
    hidden=f"{PV}/data/physspec/v1/hidden",                                           # readvc.py l.56, v1_score.py l.24
    # Ours, the Table 4 row "Qwen3.5-397B + Ours"
    tab4=f"{PV}/paper/tables/gen/main_compact.tex",                                   # generated Table 4 body (make_main_compact.py)
    tab4_hdr=f"{PV}/paper/tables/main_results.tex",                                   # its header row: the column names, in printed order
    ours_rec=f"{CK}/EXP-032/e32-test-restricted-b8/scores.jsonl",                     # subset m0.1.4: read078_v1.py l.12
    ours_ind=f"{PV}/exp/results/EXP-032/mind_006c_v2/per_task_b16_b4_b8_vlm_b8.json",  # subset m-ind: read078_v1.py l.13-16, arm A-locked-b8
    ours_unseen=f"{PV}/exp/results/EXP-052/readout_052.json",                        # per_task_pass A_locked (make_main_table.py l.336 rec_lk; tab4_delta.json rec.unseen src)
    ours_hard=[f"{E61}/readout_20261104/scores/c2sel-restricted.jsonl", f"{E61}/readout_20261105/scores/t43hs-bf16-restricted.jsonl"],    # bf16 R9 (tools/exp061/e61_readout_bf16.py l.58; hard76_paper.json _src, D-411)
    ours_hard_ref=[f"{E61}/readout_20261104/scores/c2sel-sim_only.jsonl", f"{E61}/readout_20261105/scores/t43hs-bf16-sim_only.jsonl"],  # bf16 R7: only to pin bf16 vs FP8 R9 (both 65.8)
    tab4_delta=f"{PV}/readouts/readouts/tab4_delta/tab4_delta.json",   # rec.hard: the gain computed on the bf16 vectors
)
PIN_FILES = dict(ours_rec=SRC["ours_rec"], ours_ind=SRC["ours_ind"], ours_unseen=SRC["ours_unseen"], ours_hard_c2=SRC["ours_hard"][0],
                 ours_hard_t43=SRC["ours_hard"][1], ours_hard_ref_c2=SRC["ours_hard_ref"][0], ours_hard_ref_t43=SRC["ours_hard_ref"][1],
                 v1b=SRC["v1b"], out078=SRC["out078"], readvc=SRC["readvc"], inputs=SRC["inputs"])
# sha256 of the Ours per-task sources and the old-row sources, computed 2026-11-10 from the files on disk (Codex 02 item 4). Not pinned:
# main_compact.tex, main_results.tex and tab4_delta.json, which change when Table 4 is regenerated; their cells are checked by value instead.
PIN_SHA256 = json.load(open(f"{SYNTH}/EXPECTED_SHA256.json")) if SYNTH else dict(
    ours_rec="6a884dfd5c556348a1cc63ad2c439fb03b9ebda3aae6cf750f89365ffc16461a",
    ours_ind="7eac1bfd2c76c85dea4918fb4c98c4c90702b99a90803503035f20e7fce3e4b3",
    ours_unseen="fd0e6c16f69df7dfb3f278c1313337a075c4c918e72fb3fe30d2430818ec638b",
    ours_hard_c2="32e024a0614148e506a45945c9010abc6c437ae49dff671119be70d2ef352526",
    ours_hard_t43="14f16ec49d5fe2eab1b141828661d4809a4833480a17605c96314cfd8369479a",
    ours_hard_ref_c2="f337c3695bf10f0b994bffaae78cbe17c5a554ad6ab8c5833f14d7dbf10639b2",
    ours_hard_ref_t43="9d2f45a416f3979ab1ef8eded48387a453d2df7a297009ca77d5b3f6765e0862",
    v1b="e0fba9534bb9f408f91ec972a9173061b0c9f07f4ebdfe1accde4c60450457d9",
    out078="0149339def616c0ae9ce6b3804596af10adf3c2dc67bb0aec26a30978be1f6e2",
    readvc="3f5e824f383cb6e5e098fe578181b99e35ff13026a15171876744ab88dc0fbae",
    inputs="218fcde62d43386c1852538117892915d84026b4bed8e6e2fdd2315f2a9c2fb1")
OLDSCORE = {  # where the old rows of this table row live
    "subset100": [f"{CK}/EXP-078/v1score/scores", f"{CK}/EXP-078/v1redo_score/scores"],
    "unseen300": [f"{CK}/EXP-109/score/first/scores", f"{CK}/EXP-109/score/r2/scores"],
    "hard76": [f"{CK}/EXP-109/score/first/scores", f"{CK}/EXP-109/score/r2/scores"],
}
SPEC_VERSION = {"meas": ("m0.1.4",), "gate": ("g0.1",), "mind": ("m-ind-v1.1", "f00ba03")}  # spec 3 (scoring); old rows must carry these too
TASKS_SHA16 = open(f"{SYNTH}/EXPECTED_TASKS_SHA16").read().strip() if SYNTH else "9289324d6cc5465e"  # spec 1

REQ = {"subset100": ("task", "delivered", "v1_fail_reason", "m014_pass", "m014_status", "mind_pass", "mind_status"),  # read078_v1.py l.33-43
       "unseen300": ("task", "delivered", "v1_fail_reason", "m014_status"),                                          # readvc.py l.195-210
       "hard76": ("task", "delivered", "v1_fail_reason", "m014_status")}
KINDS = {"subset100": ("meas", "gate", "mind"), "unseen300": ("meas", "gate"), "hard76": ("meas", "gate")}
VKEY = {"meas": ("measure_version",), "gate": ("gate_version",), "mind": ("measure_version", "commit")}
OWN_FILES = ("timing.json", "error.json", "gen_skip.json", "plan.json", "script.py", "script_repair.py", "edit_prompt.txt", "video.mp4", "omniweaving_v1.mp4")

# spec 3 first bullet: the method's own failures (fail, 0 calls, not rerun)
CAP = "repair cap reached (9 runs, under 100 frames)"
JSONX = "JSON re-ask exhausted"
TOUT = "script run over 3600 s"
METHOD = (CAP, JSONX, TOUT)
# spec 3 second bullet, the infra types this reader can see in a task's own files: the planner endpoint unreachable, timing out or
# answering 5xx (one()'s only network calls go to the planner, 109b wrapper l.41-51), and a shell exception in the self-check step
# after a >= 100-frame draft (script_repair.py is written only on that path, l.180). Machine loss, TASKSET_FATAL and lost syncs leave
# no terminal file and stop as "no terminal state". Listed types are fixed: they cannot be ruled.
SELFX = "self-check step exception after a >=100-frame draft"
NET = ("URLError", "HTTPError5xx", "ConnectionRefusedError", "ConnectionResetError", "ConnectionAbortedError", "ConnectionError",
       "RemoteDisconnected", "IncompleteRead", "TimeoutError", "timeout")
INFRA = tuple("error:" + x for x in NET) + (SELFX,)
# not named by spec 3, held for a ruling (the coordinator's two open holds): a clip whose draft came from a 9th run that wrote
# >= 100 frames but exited rc != 0 (run_failed is set, the frames stay, l.153-154, 170); a timeout on script_repair.py
CLIPX = "clip_after_rc_nonzero_9th_run"
TASK_RE = re.compile(r"^[A-Z][0-9]-[A-Za-z0-9]+-\d{4}$")
VOID_FIELDS = ("task", "split", "attempt", "class", "gen_calls", "log")
# the infra classes a voided attempt may carry (research 11-10, the same list goes to the runner)
VOID_CLASSES = ("node_lost", "taskset_fatal", "planner_endpoint", "gen_oom", "gen_model_missing", "gen_driver", "sync_lost", "selfcheck_exception_after_draft",
                "infra_no_bpy",  # D-656 addendum 22 (11-10): node without bpy, every C_run fails at import; ruled a fault under spec 3
                "operator_stop")  # D-656 addendum 23: an attempt ended by our own stop of the node, with no output; listed and its calls added, not counted toward the cap
CAP_EXEMPT = ("operator_stop",)  # classes that do not count toward spec 3's "at most 3 attempts" (D-656 addendum 23)
PHASE = [1]  # 1 = structure checks (a stop removes the locks); 2 = from the first evaluation of rerun outcomes on (locks are kept)

STOPS = []


def check(scope, name, ok, detail=None):
    """A failed check stops the read. detail is printed only on failure; callers pass counts for anything tied to a terminal state
    or a status, task ids only for pure structure (missing / extra rows, stray dirs), never row content."""
    print(f"  {'ok  ' if ok else 'STOP'} [{scope}] {name}" + (f" : {detail}" if not ok and detail is not None else ""))
    if not ok:
        STOPS.append(f"[{scope}] {name}")
    return bool(ok)


def jl(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def jload(p):
    """-> (object or None if absent, readable)"""
    if not os.path.exists(p):
        return None, True
    try:
        return json.load(open(p)), True
    except Exception:
        return None, False


def sha16(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]


def guarded(scope, fn, *a):
    """A crash while loading becomes a stop; only the exception's type is printed (never its text, which can carry row content)."""
    try:
        return fn(*a)
    except Exception as e:
        check(scope, f"loads without error ({type(e).__name__})", False)
        return None


f1 = lambda x: "%.1f" % (100 * x + 1e-9)  # one decimal, half-up, as make_tab4_delta.py l.9 (D-313)


# ---------------------------------------------------------------- copied from the old readers (cannot be imported)
def boot(x):
    # readvc.py l.226-232 (== read078_v1.py l.23-26 before its rounding). Fresh default_rng(0) per call, 10,000 resamples,
    # 95% percentile interval. Kept unrounded: spec 3 judges an endpoint on the unrounded value.
    x = np.asarray(x, float)
    rng = np.random.default_rng(0)
    n = len(x)
    m = x[rng.integers(0, n, (10000, n))].mean(1)
    lo, hi = np.percentile(m, [2.5, 97.5])
    return float(100 * x.mean()), float(100 * lo), float(100 * hi)


def paired(x):
    mean, lo, hi = boot(x)
    return dict(mean=mean, lo=lo, hi=hi, includes_0=bool(lo <= 0.0 <= hi))  # spec 3: an endpoint exactly 0 counts as including 0


def status_m014(delivered, skip_reason, meas, gate, hid):
    # readvc.py l.172-185, its globals (CLIP, SKIP, M, G, HID) passed in as arguments
    if not delivered:
        return "draft_fail:" + str(skip_reason or "no_outcome")
    if meas is None:
        return "no_row"
    q = meas.get("quantities") or {}
    N = PRIMARY[hid["phenomenon"]]
    if not all((q.get(n) or {}).get("status") == "ok" for n in N):
        return "unmeasurable"
    if not (gate or {}).get("pass"):
        return "gate_fail"
    return "pass" if all(within(n, q[n]["value"], hid["key_quantities"][n]) for n in N) else "measure_fail"


def status_mind(row, hid):
    # tools/exp078/v1_score.py l.18-21 (q_ok) and l.31-32 (i_st); copied because v1_score.py parses sys.argv at module level
    phen, kq = hid["phenomenon"], hid["key_quantities"]
    q = (row or {}).get("quantities") or {}
    ok = all((q.get(n) or {}).get("status") == "ok" and within(n, (q.get(n) or {}).get("value"), kq[n]) for n in PRIMARY[phen])
    mi = all((q.get(n) or {}).get("status") == "ok" for n in PRIMARY[phen])
    return "unmeasurable" if not mi else ("measure_fail" if not ok else "pass")


def block(L, st):
    # readvc.py l.235-250, without its Unmeas. categories. Unmeas. = no clip or unmeasurable clip; Calls = one generator call per
    # clip of the counted attempt, 0 without a clip (l.245-246; the calls invariant below guarantees calls == clips).
    x = [st[t] == "pass" for t in L]
    p, lo, hi = boot(x)
    n_un = sum(st[t].startswith("draft_fail") or st[t] == "unmeasurable" for t in L)
    n_clip = sum(not st[t].startswith("draft_fail") for t in L)
    return dict(n=len(L), pass_n=int(sum(x)), rate=p, lo=lo, hi=hi, unmeas_n=int(n_un), unmeas=100 * n_un / len(L),
                calls_mean=n_clip / len(L), status=dict(C(st[t] for t in L)))


def row100(src, T, SE, rec, ind):
    # read078_v1.py l.27-30 (row(): Ours minus VideoCoCo on the same tasks, m0.1.4 over the 100, m-ind over the 80 single-event),
    # plus the Unmeas. and Calls cells (same definitions as block() above, spec 3).
    rm = np.array([rec[t] for t in T], float)
    vm = np.array([bool(src[t]["m014_pass"]) for t in T], float)
    ri = np.array([ind[t] for t in SE], float)
    vi = np.array([bool(src[t]["mind_pass"]) for t in SE], float)
    un = sum(str(src[t]["m014_status"]).startswith("draft_fail") or src[t]["m014_status"] == "unmeasurable" for t in T)
    clips = sum(src[t]["delivered"] is True for t in T)
    return dict(n=len(T), pass_n=int(vm.sum()), pass_rate=float(100 * vm.mean()), indep_n_tasks=len(SE), indep_pass_n=int(vi.sum()),
                indep_rate=float(100 * vi.mean()), unmeas_n=int(un), unmeas=100 * un / len(T), calls_mean=clips / len(T),
                ours_m014_rate=float(100 * rm.mean()), ours_mind_rate=float(100 * ri.mean()),
                diff_m014=paired(rm - vm), diff_mind=paired(ri - vi), status=dict(C(str(src[t]["m014_status"]) for t in T)))


# ---------------------------------------------------------------- task list, rulings, void list
def load_list():
    sc = "list"
    raw = open(SRC["tasks"], "rb").read()
    sha = hashlib.sha256(raw).hexdigest()[:16]
    check(sc, f"task list sha256[:16] is the frozen {TASKS_SHA16} (spec 1)", sha == TASKS_SHA16, sha)
    rows = [l.split() for l in raw.decode().splitlines() if l.strip() and not l.lstrip().startswith("#")]
    check(sc, "two columns per line, split one of " + ",".join(SPLITS_ALL), all(len(r) == 2 and r[0] in SPLITS_ALL for r in rows))
    rows = [r for r in rows if len(r) == 2]
    allt = [t for _, t in rows]
    check(sc, "no task listed twice", len(allt) == len(set(allt)), sorted(t for t, n in C(allt).items() if n > 1))
    LIST = {s: [t for sp, t in rows if sp == s] for s in SPLITS_ALL}
    print(f"  [{sc}] {SRC['tasks']}: " + ", ".join(f"{s} {len(L)}" for s, L in LIST.items()) + f", total {len(allt)}")
    return LIST, set(allt), sha


def parse_ruled(s, ALL52):
    """Rulings apply to held (unlisted) types only, per type ('<type>=method|infra') or per task ('task:<id>=method|infra').
    A listed method or infra type cannot be ruled; a key cannot be given twice; a task ruling must name one of the 52.
    (Whether a task ruling names a held task, and whether a task is covered twice, is checked once the classes are known.)"""
    sc = "rulings"
    out, task, bad, dup, listed = {}, {}, [], [], []
    for item in [x for x in s.split(",") if x.strip()]:
        k, sep, v = item.rpartition("=")
        k, v = k.strip(), v.strip()
        if not sep or not k or v not in ("method", "infra"):
            bad.append(item)
        elif k in out or (k.startswith("task:") and k[5:] in task):
            dup.append(k)
        elif k.startswith("task:"):
            if k[5:] in ALL52:
                task[k[5:]] = v
            else:
                bad.append(item)
        elif k in METHOD or k in INFRA or k == "clip" or k.startswith("inconsistent:"):
            listed.append(k)
        else:
            out[k] = v
    check(sc, "E109B_RULED parses as type=method|infra or task:<one of the 52>=method|infra pairs", not bad, bad)
    check(sc, "no key ruled twice", not dup, dup)
    check(sc, "no ruling on a type spec 3 already lists (method or infra)", not listed, listed)
    print(f"  [{sc}] types {out}; tasks {task}")
    return out, task


def load_void(LIST, ALL52):
    """Voided attempts (spec 3 second bullet), handed in by the runner; required. Rows are structure, not outcomes."""
    sc = "void"
    p = ENV("E109B_VOID")
    if not check(sc, "E109B_VOID given and present (jsonl, one row per voided attempt; an empty file means none)", bool(p) and os.path.isfile(p)):
        return None
    rows = jl(p)
    split_of = {t: s for s, L in LIST.items() for t in L}
    miss = [i for i, r in enumerate(rows) if not (isinstance(r, dict) and all(k in r for k in VOID_FIELDS))]
    check(sc, "every void row has " + ", ".join(VOID_FIELDS), not miss, f"{len(miss)} row(s), line(s) {[i + 1 for i in miss[:8]]}")
    rows = [r for i, r in enumerate(rows) if i not in set(miss)]
    isint = lambda v: isinstance(v, int) and not isinstance(v, bool)
    badv = [r["task"] for r in rows if not (isint(r["attempt"]) and r["attempt"] >= 1 and isint(r["gen_calls"]) and r["gen_calls"] >= 0)]
    check(sc, "attempt is an int >= 1, gen_calls an int >= 0", not badv, sorted(map(str, badv))[:8])
    out = sorted({str(r["task"]) for r in rows if r["task"] not in ALL52})
    check(sc, "no void row names a task outside the 52", not out, out[:8])
    sm = sorted({r["task"] for r in rows if r["task"] in ALL52 and r["split"] != split_of[r["task"]]})
    check(sc, "each void row's split is its task's split in the task list", not sm, sm[:8])
    mc = sorted({str(r["task"]) for r in rows if r["class"] not in VOID_CLASSES})
    check(sc, "void class is one of " + ",".join(VOID_CLASSES), not mc, mc[:8])
    base = os.path.dirname(os.path.abspath(p))  # a relative log path is read against the void list's directory
    nolog = sorted({str(r["task"]) for r in rows if not (isinstance(r["log"], str) and r["log"].strip() and os.path.isfile(os.path.join(base, r["log"])))})
    check(sc, "void log is a non-empty string naming an existing file (relative paths: next to the void list)", not nolog, nolog[:8])
    by, capped = collections.defaultdict(list), collections.Counter()
    for r in rows:
        if r["task"] in ALL52 and isint(r["attempt"]):
            by[r["task"]].append(r["attempt"])
            capped[r["task"]] += r["class"] not in CAP_EXEMPT
    gap = sorted(t for t, a in by.items() if sorted(a) != list(range(1, len(a) + 1)))
    check(sc, "each task's voided attempts are numbered 1..k, no gap or repeat", not gap, gap[:8])
    over = sorted(t for t in by if capped[t] + 1 > 3)  # + the counted attempt
    check(sc, "no task has more than 3 attempts in all (voided + the counted one; spec 3 second bullet; operator_stop rows not counted, D-656 addendum 23)", not over, over[:8])
    print(f"  [{sc}] {p}: {len(rows)} voided attempt(s) over {len(by)} task(s)")
    return rows


def check_pins():
    """Ours per-task sources and old-row sources are the files hashed on 2026-11-10 (both modes)."""
    for k, p in PIN_FILES.items():
        got = hashlib.sha256(open(p, "rb").read()).hexdigest() if os.path.isfile(p) else "missing"
        check("pins", f"sha256 of {k} ({p}) is the pinned value (PIN_SHA256)", got == PIN_SHA256.get(k))


# ---------------------------------------------------------------- old side: structure (both modes)
def old_subset100(L):
    sc = "subset100/old"
    b = {r["task"]: r for r in jl(SRC["v1b"])}                                # read078_v1.py l.8
    T = sorted(b)
    SE = [t for t in T if not t.startswith("C3")]                             # read078_v1.py l.20
    check(sc, "per_task_v1b has 100 tasks, 80 of them single-event (read078_v1.py l.11, l.21)", len(T) == 100 and len(SE) == 80, (len(T), len(SE)))
    miss = sorted({c for r in b.values() for c in REQ["subset100"] if c not in r})
    check(sc, "per_task_v1b has the columns read here", not miss, miss)
    nod = {t for t in T if str(b[t]["m014_status"]).startswith("draft_fail")}
    check(sc, "no-clip rows are exactly the not-delivered rows", nod == {t for t in T if b[t]["delivered"] is not True})
    check(sc, "listed subset100 tasks are exactly the old no-clip tasks (spec 1)", set(L) == nod, f"{len(set(L) ^ nod)} differ")
    print(f"  info [{sc}] listed tasks all single-event, i.e. inside the 80 (spec 3 says so): {all(t in SE for t in L)}")
    return dict(T=T, SE=SE, b=b)


def old_vc(split, L, VC, IN):
    sc = f"{split}/old"
    PT = VC["per_task"]
    Ls = [t for t in sorted(PT) if IN[t]["split"] == split]                    # readvc.py l.45 (sorted) and l.49
    check(sc, f"readvc.json has the {split} tasks (readvc.py l.50)", len(Ls) == {"unseen300": 300, "hard76": 76}[split], len(Ls))
    st = {t: PT[t]["status"] for t in Ls}
    nod = {t for t in Ls if st[t].startswith("draft_fail")}
    check(sc, f"listed {split} tasks are exactly the old no-clip tasks (spec 1)", set(L) == nod, f"{len(set(L) ^ nod)} differ")
    return dict(L=Ls, st=st, saved={k: VC[split][k] for k in ("n", "pass_n", "rate", "lo", "hi", "unmeas_n", "unmeas", "calls_mean", "status")})


def old_versions(split):
    sc = f"{split}/old"
    for kind in KINDS[split]:
        files = [f for d in OLDSCORE[split] for f in sorted(glob.glob(f"{d}/{kind}_[0-9]*.jsonl"))]
        vs = {tuple(r.get(k) for k in VKEY[kind]) for f in files for r in jl(f)}
        check(sc, f"old {kind} rows ({len(files)} files) all carry the spec version {SPEC_VERSION[kind]}", bool(files) and vs == {SPEC_VERSION[kind]}, f"{len(vs)} distinct")


# ---------------------------------------------------------------- Ours, the Table 4 row "Qwen3.5-397B + Ours" (both modes; published numbers)
TAB4_COLS = {"Verified": "verified", "Indep.": "indep", "Hard": "hard", "Unseen": "unseen", "Pass": "pass", "Unmeas.": "unmeas", "Calls": "calls"}


def tab4_header():
    """Column keys of Table 4 in printed order, read from its header row (paper/tables/main_results.tex; the generated body has no
    header, and paper/tools/make_main_compact.py asserts that the body follows this row). None unless exactly one header row names
    exactly these seven columns after an empty cell and 'Method'. Cells are never taken by position: D-661 reordered the columns."""
    rows = [l for l in open(SRC["tab4_hdr"]) if re.match(r"\s*& Method &", l)]
    if len(rows) != 1:
        return None
    names = []
    for c in rows[0].split("\\\\")[0].split("&"):  # the row ends in "\\\\% comment": cut at the row end first
        c = re.sub(r"^\\multicolumn\{1\}\{c\}\{(.*)\}$", r"\1", c.strip())
        names.append(re.sub(r"\$\\(?:up|down)arrow\$", "", c).replace("\\ ", " ").strip())
    if names[:2] != ["", "Method"] or sorted(names[2:]) != sorted(TAB4_COLS):
        return None
    return [TAB4_COLS[n] for n in names[2:]]


def tab4_ours_row():
    """-> {column key: cell} of the one 'Qwen3.5-397B + Ours' row, each cell located by its column name, or a str saying what is
    wrong with the Table 4 source (counts only)."""
    cols = tab4_header()
    if cols is None:
        return "no single header row naming the seven columns"
    lines = [l.rstrip() for l in open(SRC["tab4"]) if "& Qwen3.5-397B + Ours &" in l]
    if len(lines) != 1:
        return f"{len(lines)} such rows"
    body = lines[0][:-2] if lines[0].endswith("\\\\") else lines[0]
    cells = [re.sub(r"\\Gg?\{[^}]*\}", "", c).strip() for c in body.split("&")]
    if len(cells) != 2 + len(cols):
        return f"{len(cells)} cells in the row, {2 + len(cols)} in the header"
    return dict(zip(cols, cells[2:]))


def by_task(files, key="task_id"):
    by = collections.defaultdict(list)
    for f in files:
        for r in jl(f):
            by[r[key]].append(r)
    return by


def ours_side(split, old, tab):
    """Per-task Ours vector on the split's tasks (sorted, the old readers' order) and its check against the Table 4 cell."""
    sc = f"ours/{split}"
    if not check(sc, f"Table 4 source has exactly one 'Qwen3.5-397B + Ours' row ({SRC['tab4']}), one cell per column named in the header row ({SRC['tab4_hdr']})",
                 isinstance(tab, dict), tab):
        return None
    if split == "subset100":
        T, SE = old["T"], old["SE"]
        rs = jl(SRC["ours_rec"])
        rec = {r["task_id"]: float(bool(r["pass"])) for r in rs}                                        # read078_v1.py l.12
        ind = {t: float(bool(v["A-locked-b8"]["mind"])) for t, v in json.load(open(SRC["ours_ind"]))["per_task"].items()}  # l.16
        check(sc, "m0.1.4 source: 300 unique rows covering the 100 (read078_v1.py l.12)", len(rs) == len(rec) == 300 and all(t in rec for t in T))
        check(sc, "m-ind source covers the 80 and is the Reconciliation arm (read078_v1.py l.17 assert)", sum(ind.values()) == 146 and all(t in ind for t in SE))
        if not all(t in rec for t in T) or not all(t in ind for t in SE):
            return None
        pm, pi = f1(np.mean([rec[t] for t in T])), f1(np.mean([ind[t] for t in SE]))
        check(sc, f"Ours Pass recomputed over the 100 = {pm}, Table 4 cell {tab['pass']}", pm == tab["pass"])
        check(sc, f"Ours Indep. recomputed over the 80 = {pi}, Table 4 cell {tab['indep']}", pi == tab["indep"])
        return dict(rec=rec, ind=ind)
    Ls = old["L"]
    if split == "unseen300":
        d = json.load(open(SRC["ours_unseen"]))["per_task_pass"]
        order, v = d["order"], d["A_locked"]
        ok = len(order) == len(v) == len(set(order)) == 300 and set(order) == set(Ls) and all(x in (0, 1, True, False) for x in v)
        check(sc, "EXP-052 per_task_pass A_locked: 300 unique tasks = the Unseen 300, values 0/1", ok)
        if not ok:
            return None
        ours = {t: float(bool(x)) for t, x in zip(order, v)}
    else:
        by, ref = by_task(SRC["ours_hard"]), by_task(SRC["ours_hard_ref"])
        ok = set(by) == set(Ls) and all(len(by[t]) == 1 for t in Ls) and set(ref) == set(Ls) and all(len(ref[t]) == 1 for t in Ls)
        check(sc, "EXP-061 bf16 R9 (and R7) rows: one per task, exactly the Hard 76 (as e61_readout_bf16.py per_task l.24-29)", ok)
        if not ok:
            return None
        ours = {t: float(bool(by[t][0]["pass"])) for t in Ls}
        r7 = np.mean([float(bool(ref[t][0]["pass"])) for t in Ls])
        D = json.load(open(SRC["tab4_delta"]))["rec"]["hard"]
        gain = round(100 * (np.mean(list(ours.values())) - r7), 2)
        # FP8 R9 gives 65.8 as well; only the bf16 pair reproduces the published Hard gain (row - ref, ref = bf16 R7 10.5)
        check(sc, f"Hard Ours is the bf16 R9 set: tab4_delta rec.hard row {D.get('row')} / ref {D.get('ref_value')} / paired mean {D.get('paired_mean_unrounded')} "
                  f"reproduce as {f1(np.mean(list(ours.values())))} / {f1(r7)} / {gain}",
              D.get("row") == f1(np.mean(list(ours.values()))) and D.get("ref_value") == f1(r7) and abs(float(D.get("paired_mean_unrounded", "nan")) - gain) < 0.006)
    cell = tab["unseen" if split == "unseen300" else "hard"]
    p = f1(np.mean([ours[t] for t in Ls]))
    check(sc, f"Ours pass recomputed over the {len(Ls)} = {p}, Table 4 cell {cell}", p == cell)
    return dict(ours=ours)


# ---------------------------------------------------------------- rerun side: structure (both modes)
def c_steps(tim, prefix):
    out = []
    for c in tim.get("calls") or []:
        m = re.fullmatch(prefix + r"(\d+)", str(c.get("step")))
        if m:
            out.append((int(m.group(1)), c))
    return sorted(out, key=lambda x: x[0])


def drafted(c):  # the wrapper's own end condition (tools/exp109/v1_plan_fix_dyncore_109b.py l.153)
    return c.get("rc") == 0 and (c.get("frames") or 0) >= 100


def steps_follow_wrapper(tim):
    # 109b wrapper l.148-161: C_run0..k with C_repair0..k-1, at most 9 runs, and only the last run may draft (the loop breaks there)
    runs = c_steps(tim, "C_run")
    ks, reps = [k for k, _ in runs], [k for k, _ in c_steps(tim, "C_repair")]
    good = [k for k, c in runs if drafted(c)]
    return 1 <= len(ks) <= 9 and ks == list(range(len(ks))) and reps == list(range(len(ks) - 1)) and good in ([], [ks[-1]])


def parses(txt):
    # the 109b wrapper's json_of() (l.117-120), copied: True if the planner reply would have parsed
    try:
        m = re.search(r"```json\n(.*?)```", txt, re.S)
        json.loads(m.group(1) if m else txt[txt.find("{"): txt.rfind("}") + 1])
        return True
    except Exception:
        return False


def err_type(err, own):
    """Type of a task that ended with error.json alone, from this task's own files only. error.json is {task, error: repr[:600], utc}
    (109b wrapper l.224); the stage is read off which of its own files exist; 'stage' / 'reasks' fields are used if the runner adds them."""
    e = str(err.get("error") or "")
    m = re.match(r"\s*<?([A-Za-z_][\w.]*)", e)   # 'Name(...)', or '<HTTPError 503: ...>' for urllib's HTTPError
    cls = (m.group(1) if m else "unparsed").rsplit(".", 1)[-1]
    if cls == "HTTPError":
        code = re.search(r"HTTPError:? (\d{3})", e)
        cls = "HTTPError" + ("5xx" if code and code.group(1)[0] == "5" else (code.group(1) if code else "unknown"))
    if cls == "JSONDecodeError":
        # Spec 3's method class needs three planner replies received and unparsable (the A_plan loop, l.135-139). A missing plan.json
        # alone does not prove it: chat() also json-decodes the HTTP body (l.48-49), so a non-JSON error body looks the same (Codex 02
        # item 1). Proof from the task's own files: explicit stage / reasks fields, or the three saved replies in error.json 'replies'
        # that the wrapper's json_of() cannot parse. The 109b wrapper writes neither (l.224), so without the runner adding them this
        # class is held. plan.json is written right after the loop (l.141), script.py at the first C_run (l.150).
        if own["plan.json"] or own["script.py"]:
            return "JSONDecodeError:after_plan"
        if "stage" in err or "reasks" in err:
            ok = err.get("stage") == "A_plan" and err.get("reasks") == 2
            return JSONX if ok else f"JSONDecodeError:stage={err.get('stage')},reasks={err.get('reasks')}"
        reps = err.get("replies")
        if isinstance(reps, list):
            return JSONX if len(reps) == 3 and all(isinstance(x, str) and not parses(x) for x in reps) else "json_error_replies_not_three_failures"
        return "json_error_unproven"
    if cls == "TimeoutExpired":  # subprocess timeout=3600 in run_pinned (l.151 C_run on script.py, l.181 D_rerun on script_repair.py)
        if "script_repair.py" in e:
            return "TimeoutExpired:D_rerun"            # open hold
        if re.search(r"/script\.py['\"]", e):
            return TOUT if own["script.py"] else "TimeoutExpired:no_script.py_in_dir"
        return "TimeoutExpired:script_unknown"
    if cls in NET:
        return "error:" + cls
    if own["script_repair.py"]:
        return SELFX
    return "error:" + cls


def terminal(t, rd, prow):
    """Terminal state of one listed task from its own files only (task item 3)."""
    d = f"{rd}/{t}"
    own = {f: os.path.exists(f"{d}/{f}") for f in OWN_FILES}
    tim, ok1 = jload(f"{d}/timing.json")
    err, ok2 = jload(f"{d}/error.json")
    skip, ok3 = jload(f"{d}/gen_skip.json")
    reason = str((skip or {}).get("reason") or (prow or {}).get("v1_fail_reason") or "none")
    # a generator call was made: the gray draft video is built right before it, and a failed generation leaves omniweaving_failed* (gen loop)
    gen = own["video.mp4"] or own["omniweaving_v1.mp4"] or str((skip or {}).get("reason", "")).startswith("omniweaving_failed")
    x = dict(timing=tim, error=err, skip=skip, own=own, gen=gen, stale_error=tim is not None and err is not None,
             readable=ok1 and ok2 and ok3, cls=None, drafted_at=None)
    delivered = (prow or {}).get("delivered") is True
    if tim is not None:  # timing.json wins: safe() retries an error-only task in the same dir and leaves the old error.json (l.219-224)
        runs = c_steps(tim, "C_run")
        good = [k for k, c in runs if drafted(c)]
        last = (runs[-1][1].get("frames") or 0) if runs else 0
        frames = max(last, int((skip or {}).get("frames") or 0))  # the frames dir is cleared before each run, so the last run's count is what is left
        nine = [k for k, _ in runs] == list(range(9)) and "run_failed" in tim  # run_failed is set at rep 8 and may be "" (l.154)
        x["drafted_at"] = good[0] if good else None  # = C_repair rounds before the draft
        if delivered:
            if good:
                x["cls"] = "clip"
            elif nine and last >= 100:
                x["cls"], x["drafted_at"] = CLIPX, 8
            else:
                x["cls"] = "inconsistent:clip without a drafted C_run in timing.json"
        elif gen:
            x["cls"] = "no_clip_after_gen_call:" + reason
        elif nine and not good and frames < 100 and (skip is None or skip.get("reason") == "draft_frames<100"):
            x["cls"] = CAP
        elif frames >= 100:
            x["cls"] = "no_clip_with_100plus_frames:" + reason   # not the cap (task item 3): held
        else:
            x["cls"] = "timing:no_draft_and_not_9_runs"
    elif err is not None:
        x["cls"] = "inconsistent:clip without timing.json" if delivered else err_type(err, own)
    return x


def held(cls):
    """A type spec 3 does not list: only these can be ruled."""
    return cls is not None and cls != "clip" and not cls.startswith("inconsistent:") and cls not in METHOD and cls not in INFRA


def kind_of(t, cls, RT, RK):
    if cls is None:
        return "none"
    if cls == "clip":
        return "clip"
    if cls.startswith("inconsistent:"):
        return "inconsistent"
    if cls in METHOD:
        return "method"
    if cls in INFRA:
        return "infra"
    rule = RK.get(t) or RT.get(cls)  # a task is covered by at most one ruling (checked in rerun_side)
    if cls == CLIPX:  # ruled method: the clip stands as the method's output and is scored like any clip
        return {"method": "clip"}.get(rule, rule or "unruled")
    return rule or "unruled"


def rerun_side(split, L, ALL52, RT, RK):
    sc = f"{split}/rerun"
    S = split.upper()
    pt, sd, rd = ENV(f"E109B_PT_{S}"), ENV(f"E109B_SCORE_{S}"), ENV(f"E109B_RUN_{S}")
    if not check(sc, f"rerun inputs given and present (E109B_PT_{S} file, E109B_SCORE_{S} dir, E109B_RUN_{S} dir)",
                 bool(pt and sd and rd) and os.path.isfile(pt) and os.path.isdir(sd) and os.path.isdir(rd)):
        return None
    Ls = set(L)
    # -- the runner's per-task table (task item 4: missing / twice / not in the list)
    rows = jl(pt)
    print(f"  [{sc}] per-task table {pt}: {len(rows)} rows; listed tasks {len(L)}")
    miss_cols = sorted({c for r in rows for c in REQ[split] if c not in r})
    check(sc, "per-task table has the columns the old readers consumed: " + ",".join(REQ[split]), not miss_cols, miss_cols)
    n = C(r.get("task") for r in rows)
    check(sc, "every listed task is in the rerun table", all(n[t] for t in L), sorted(t for t in L if not n[t]))
    check(sc, "no listed task in the rerun table twice", all(n[t] <= 1 for t in L), sorted(t for t in L if n[t] > 1))
    check(sc, "no rerun row for a task not in this split's list", all(t in Ls for t in n), sorted(str(t) for t in n if t not in Ls))
    if miss_cols:
        return None
    P = {r["task"]: r for r in rows if r.get("task") in Ls}
    check(sc, "delivered is true or false on every listed row", all(isinstance(P[t]["delivered"], bool) for t in P), f"{sum(not isinstance(P[t]['delivered'], bool) for t in P)} row(s)")
    clip = {t for t in P if P[t]["delivered"] is True}
    # -- score rows, counted per video_id here (v1_score.py's rd() would keep the last duplicate silently)
    R = {}
    for kind in KINDS[split]:
        files = sorted(glob.glob(f"{sd}/{kind}_[0-9]*.jsonl"))
        rr = [r for f in files for r in jl(f)]
        k = C(r.get("video_id") for r in rr)
        print(f"  [{sc}] {kind}: {len(files)} files, {len(rr)} rows")
        check(sc, f"{kind}: score files present when there are clips", bool(files) or not clip)
        check(sc, f"{kind}: exactly one row per rerun task with a clip (spec 3)", all(k[t] == 1 for t in clip), f"{sum(k[t] != 1 for t in clip)} task(s)")
        check(sc, f"{kind}: no row for a listed task without a clip", all(not k[t] for t in L if t not in clip), f"{sum(bool(k[t]) for t in L if t not in clip)} task(s)")
        check(sc, f"{kind}: no row for a task not in this split's list", all(v in Ls for v in k), sorted(str(v) for v in k if v not in Ls))
        nv = sum(tuple(r.get(x) for x in VKEY[kind]) != SPEC_VERSION[kind] for r in rr)
        check(sc, f"{kind}: every row carries the old rows' version {SPEC_VERSION[kind]}", nv == 0, f"{nv} row(s)")
        R[kind] = {r.get("video_id"): r for r in rr}
    # -- run dir: terminal state of each listed task, from its own files
    subs = sorted(d for d in os.listdir(rd) if os.path.isdir(f"{rd}/{d}"))
    stray = [d for d in subs if TASK_RE.match(d) and d not in ALL52]
    check(sc, "run dir holds no task dir outside the 52 (judged against all 52: the run dir may be shared, spec 6)", not stray, stray[:8])
    TS = {t: terminal(t, rd, P.get(t)) for t in L}
    K = {t: kind_of(t, TS[t]["cls"], RT, RK) for t in L}
    cnt = lambda f: sum(1 for t in L if f(t))
    check(sc, "task rulings name held tasks only (rulings apply to unlisted types)", not any(t in RK and not held(TS[t]["cls"]) for t in L),
          f"{cnt(lambda t: t in RK and not held(TS[t]['cls']))} ruling(s)")
    check(sc, "no task covered by both a task ruling and a type ruling", not any(t in RK and TS[t]["cls"] in RT for t in L),
          f"{cnt(lambda t: t in RK and TS[t]['cls'] in RT)} task(s)")
    check(sc, "timing.json / error.json / gen_skip.json readable", all(TS[t]["readable"] for t in L), f"{cnt(lambda t: not TS[t]['readable'])} task(s)")
    check(sc, "every listed task has a terminal state: timing.json, or error.json of a listed or ruled type (task item 4)", all(K[t] != "none" for t in L), f"{cnt(lambda t: K[t] == 'none')} task(s)")
    check(sc, "per-task delivered agrees with the run dir (a clip needs timing.json and a draft)", all(K[t] != "inconsistent" for t in L), f"{cnt(lambda t: K[t] == 'inconsistent')} task(s)")
    check(sc, "timing.json C_run/C_repair steps follow the 109b wrapper (runs 0..k, repairs 0..k-1, <= 9 runs, only the last drafts)",
          all(TS[t]["timing"] is None or steps_follow_wrapper(TS[t]["timing"]) for t in L), f"{cnt(lambda t: TS[t]['timing'] is not None and not steps_follow_wrapper(TS[t]['timing']))} task(s)")
    un = C(TS[t]["cls"] for t in L if K[t] == "unruled")
    for typ, c in sorted(un.items()):
        print(f"  [{sc}] UNRULED type {typ!r}: {c} task(s)")
    check(sc, "every type outside the listed classes is ruled in E109B_RULED (spec 3 third bullet, task item 5)", not un, dict(un))
    inf = C(TS[t]["cls"] for t in L if K[t] == "infra")
    check(sc, "no infra task (listed or ruled) present as a final row: void and rerun it (spec 3 second bullet)", not inf, dict(inf))
    # calls invariant: a counted task without a clip made no generator call, so Calls (one per clip) is the calls actually made
    check(sc, "calls invariant: no counted task without a clip shows a generator call (so calls == clips)", not any(K[t] == "method" and TS[t]["gen"] for t in L),
          f"{cnt(lambda t: K[t] == 'method' and TS[t]['gen'])} task(s)")
    exp = {t: (TS[t]["skip"] or {}).get("reason") or ("draft_frames<100" if TS[t]["timing"] is not None else "no output") for t in L}
    badr = cnt(lambda t: K[t] == "method" and t in P and P[t]["v1_fail_reason"] != exp[t])
    check(sc, "per-task v1_fail_reason agrees with the run dir (with timing.json: gen_skip reason or draft_frames<100; error.json only: no output, v1_score_prep.py l.22)", badr == 0, f"{badr} task(s)")
    print(f"  [{sc}] terminal states: {dict(sorted(C(TS[t]['cls'] for t in L).items()))}; stale error.json next to timing.json: {cnt(lambda t: TS[t]['stale_error'])}")
    return dict(P=P, R=R, TS=TS, K=K, pt=pt, sd=sd, rd=rd)


# ---------------------------------------------------------------- real read only: pass / fail evaluation before anything is computed
def reproduce_old(split, o, ou):
    """The copied functions must reproduce the old readers' saved rows (ok / STOP only)."""
    sc = f"{split}/old"
    if split == "subset100":
        r = row100(o["b"], o["T"], o["SE"], ou["rec"], ou["ind"])
        rx = re.compile(r"^MAIN v1b, no draft = fail: m0\.1\.4 n=(\d+) Recon (\S+) V1 (\S+) diff (\S+) \[(\S+), (\S+)\] \| m-ind n=(\d+) Recon (\S+) V1 (\S+) diff (\S+) \[(\S+), (\S+)\] \|")
        hits = [m.groups() for l in open(SRC["out078"]) for m in [rx.match(l)] if m]
        g = lambda v: float(f"{v:.1f}")  # read078_v1.py l.32 prints Recon / V1 with :.1f
        r1 = lambda v: round(v, 1)       # read078_v1.py l.26 rounds the difference and its interval with round(., 1)
        want = (r["n"], g(r["ours_m014_rate"]), g(r["pass_rate"]), r1(r["diff_m014"]["mean"]), r1(r["diff_m014"]["lo"]), r1(r["diff_m014"]["hi"]),
                r["indep_n_tasks"], g(r["ours_mind_rate"]), g(r["indep_rate"]), r1(r["diff_mind"]["mean"]), r1(r["diff_mind"]["lo"]), r1(r["diff_mind"]["hi"]))
        try:
            got = tuple(int(v) if i in (0, 6) else float(v) for i, v in enumerate(hits[0])) if len(hits) == 1 else None
        except ValueError:
            got = None
        check(sc, "copied row()/boot() reproduce read078_v1_out.txt's MAIN line", got == want)
    else:
        rep, old = block(o["L"], o["st"]), o["saved"]
        same = all(rep[k] == old.get(k) for k in ("n", "pass_n", "unmeas_n", "status")) and \
            all(abs(rep[k] - float(old.get(k, "nan"))) < 1e-9 for k in ("rate", "lo", "hi", "unmeas", "calls_mean"))
        check(sc, "readvc.json's saved row reproduces from its per-task statuses with the copied block()/boot()", same)


def reconcile(split, L, rr):
    """Statuses recomputed from the rerun rows must agree with the runner's table (as readvc.py l.205-206); counts only."""
    sc = f"{split}/rerun"
    P, R, TS = rr["P"], rr["R"], rr["TS"]
    RS, mism = {}, 0
    for t in L:
        p = P[t]
        hid = json.load(open(f"{SRC['hidden']}/{t.split('-')[1]}/{t}.json"))  # readvc.py l.56
        dl = p["delivered"] is True
        s = status_m014(dl, p["v1_fail_reason"], R["meas"].get(t), R["gate"].get(t), hid)
        RS[t] = s
        # no clip: any draft_fail* (v1_score.py l.27-28 writes draft_fail_pending_redo(write_still) for redo16 tasks; 2 listed subset tasks are redo16)
        ok = (p["m014_status"] == s) if dl else str(p["m014_status"]).startswith("draft_fail")
        if split == "subset100":
            ok = ok and bool(p["m014_pass"]) == (s == "pass")
            if dl:
                si = status_mind(R["mind"].get(t), hid)
                ok = ok and p["mind_status"] == si and bool(p["mind_pass"]) == (si == "pass")
            else:
                ok = ok and not p["mind_pass"]
        mism += not ok
    check(sc, "per-task statuses reconcile with a recomputation from the score rows (as readvc.py l.205-206)", mism == 0, f"{mism} task(s)")
    return RS


def reader_committed():
    # spec 3: the readout script is committed before the read (tracked, no local change)
    f = os.path.abspath(__file__)
    try:
        a = subprocess.run(["git", "-C", PV_REAL, "ls-files", "--error-unmatch", f], capture_output=True, text=True)
        b = subprocess.run(["git", "-C", PV_REAL, "status", "--porcelain", "--", f], capture_output=True, text=True)
        h = subprocess.run(["git", "-C", PV_REAL, "log", "-1", "--format=%H", "--", f], capture_output=True, text=True).stdout.strip()
        return a.returncode == 0 and b.returncode == 0 and not b.stdout.strip() and bool(h), h
    except Exception:
        return False, ""


# ---------------------------------------------------------------- outputs (real read only)
def dist(v):
    v = [float(x) for x in v if x is not None]
    if not v:
        return dict(n=0)
    q1, med, q3 = np.percentile(v, [25, 50, 75])
    return dict(n=len(v), median=float(med), q1=float(q1), q3=float(q3), max=float(max(v)), total=float(sum(v)))


def gen_rounds(rd, L, TS, K):
    """Generation rounds behind the counted clips, from the run dir (Codex 02 item 2). Calls itself stays one per clip of the counted
    attempt, as in the old row. The gen loop writes one manifest_round<N>.json per round into the run dir, listing its case_ids
    (vc_r2_gen_loop.py l.46); a failed generation leaves gen_skip.json 'omniweaving_failed*' in the task's dir."""
    counted = [t for t in L if K[t] == "clip"]
    mark = {t for t in counted if str((TS[t]["skip"] or {}).get("reason", "")).startswith("omniweaving_failed")}
    base = dict(counted_clips=len(counted), failed_round_marker_next_to_clip=len(mark))
    mans = sorted(glob.glob(f"{rd}/manifest_round*.json"))
    if not mans:
        return dict(base, manifests=0, note="the run dir has no manifest_round*.json: generation rounds per task cannot be told")
    n = C()
    try:
        for m in mans:
            for case in json.load(open(m)):
                n[case.get("case_id")] += 1
    except Exception as e:
        return dict(base, manifests=len(mans), note=f"manifest files unreadable ({type(e).__name__}): generation rounds per task cannot be told")
    unknown = sum(n[t] == 0 for t in counted)
    return dict(base, manifests=len(mans), tasks_more_than_one_round=sum(n[t] > 1 or t in mark for t in counted),
                rounds_total=None if unknown else sum(n[t] for t in counted), clips_without_a_manifest_entry=unknown,
                note="rounds counted from the manifest_round*.json files in the run dir (a dir reused by a voided attempt counts its rounds too)"
                     + ("; some clips have no manifest entry, so no total" if unknown else ""))


def lock_inputs(s, LIST):
    """sha16 of every rerun input of one split, written into its lock when it is created (Codex 02 item 3), so a re-read can be
    checked against the same inputs."""
    S = s.upper()
    pt, sd, rd = ENV(f"E109B_PT_{S}"), ENV(f"E109B_SCORE_{S}"), ENV(f"E109B_RUN_{S}")
    files = [pt, ENV("E109B_VOID")]
    if sd:
        files += [f for k in KINDS[s] for f in sorted(glob.glob(f"{sd}/{k}_[0-9]*.jsonl"))]
    if rd:
        files += sorted(glob.glob(f"{rd}/manifest_round*.json")) + [f"{rd}/{t}/{f}" for t in LIST[s] for f in OWN_FILES]
    out = {}
    for p in files:
        if p and os.path.isfile(p):
            try:
                out[p] = sha16(p)
            except OSError:
                out[p] = "unreadable"
    return out


def rerun_summary(split, L, rr, status_of, VOID):
    TS, K = rr["TS"], rr["K"]
    rep, per = C(), {}
    for t in L:
        x, tim = TS[t], TS[t]["timing"]
        if tim is None:
            rep["no timing.json: " + str(x["cls"])] += 1
        elif x["cls"] == CLIPX:
            rep["8, last run rc!=0"] += 1
        elif x["drafted_at"] is not None:
            rep[str(x["drafted_at"])] += 1
        else:
            rep["no draft after 9 runs" if x["cls"] == CAP else "no draft: " + str(x["cls"])] += 1
        calls = (tim or {}).get("calls") or []
        per[t] = dict(cls=x["cls"], kind=K[t], repairs_to_draft=x["drafted_at"],
                      llm_calls=sum("prompt_tokens" in c for c in calls) if tim else None,  # LLM calls carry token counts (l.51, l.194)
                      wall_s_total=(tim or {}).get("wall_s_total"), llm_wall_s=(tim or {}).get("llm_wall_s"),
                      stale_error_json=x["stale_error"], status=status_of(t))
    vs = [r for r in VOID if r["split"] == split]
    counted = sum(K[t] == "clip" for t in L)  # one generator call per clip of the counted attempt (calls invariant)
    return dict(terminal=dict(C(str(TS[t]["cls"]) for t in L)), repair_rounds_to_draft=dict(rep),
                no_clip_by_reason=dict(C(str(TS[t]["cls"]) for t in L if K[t] != "clip")),
                llm_calls=dist([per[t]["llm_calls"] for t in L]), wall_s=dist([per[t]["wall_s_total"] for t in L]), llm_wall_s=dist([per[t]["llm_wall_s"] for t in L]),
                generator_calls=dict(counted=counted, voided=sum(r["gen_calls"] for r in vs), total=counted + sum(r["gen_calls"] for r in vs),
                                     voided_attempts=len(vs), voided_by_class=dict(C(r["class"] for r in vs))),
                generation_rounds=gen_rounds(rr["rd"], L, TS, K), per_task=per)


def fmt_dist(d):
    return "n 0" if not d.get("n") else f"n {d['n']}, median {d['median']:.1f}, quartiles {d['q1']:.1f} to {d['q3']:.1f}, max {d['max']:.1f}, total {d['total']:.1f}"


def show_rerun(s, P):
    P(f"  rerun terminal states: {dict(sorted(s['terminal'].items()))}")
    P(f"  repair rounds before the draft (C_repair count; spec 3): {dict(sorted(s['repair_rounds_to_draft'].items()))}")
    P(f"  still without a clip, by reason: {dict(sorted(s['no_clip_by_reason'].items()))}")
    P(f"  LLM calls per task: {fmt_dist(s['llm_calls'])}")
    P(f"  wall-clock s per task: {fmt_dist(s['wall_s'])}; LLM wall s: {fmt_dist(s['llm_wall_s'])}")
    g = s["generator_calls"]
    P(f"  generator calls of these tasks: counted {g['counted']} + voided attempts {g['voided']} = {g['total']} ({g['voided_attempts']} voided attempt(s) {g['voided_by_class']})")
    P(f"  generation rounds behind the counted clips (Calls stays one per clip): {s['generation_rounds']}")
    P(f"  {'task':16s} {'class':48s} {'repairs':>7s} {'LLM calls':>9s} {'wall s':>9s}  status")
    for t, v in sorted(s["per_task"].items()):
        P(f"  {t:16s} {str(v['cls'])[:48]:48s} {str(v['repairs_to_draft']):>7s} {str(v['llm_calls']):>9s} {str(v['wall_s_total']):>9s}  {v['status']}")


def fmt_d(d):
    return f"{d['mean']:+.2f} pp (95% {d['lo']:+.2f} to {d['hi']:+.2f}, {'includes 0' if d['includes_0'] else 'excludes 0'})"


def write_json(path, obj):
    with open(path + ".tmp", "w") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    os.replace(path + ".tmp", path)


def phase1(splits, LIST, ALL52):
    """Phase 1: structure checks of every input, and (real read) the old rows reproduced by the copied functions. Nothing
    about the rerun's outcomes is evaluated here; a stop or crash in this phase removes the locks."""
    RT, RK = parse_ruled(ENV("E109B_RULED", ""), ALL52)
    guarded("pins", check_pins)
    VOID = guarded("void", load_void, LIST, ALL52)
    old, ours = {}, {}
    tab = guarded("tab4", tab4_ours_row)
    if "subset100" in splits:
        old["subset100"] = guarded("subset100/old", old_subset100, LIST["subset100"])
    vc_splits = [s for s in splits if s != "subset100"]
    if vc_splits:
        VC = guarded("readvc.json", lambda: json.load(open(SRC["readvc"])))
        IN = guarded("inputs.jsonl", lambda: {r["task"]: r for r in jl(SRC["inputs"])})
        if VC is not None and IN is not None:
            check("readvc.json", "per_task covers the 376 tasks of inputs.jsonl (readvc.py l.46-48)", set(VC["per_task"]) == set(IN) and len(IN) == 376, (len(VC["per_task"]), len(IN)))
            for s in vc_splits:
                old[s] = guarded(f"{s}/old", old_vc, s, LIST[s], VC, IN)
    for s in splits:
        guarded(f"{s}/old", old_versions, s)
        if old.get(s) is not None:
            ours[s] = guarded(f"ours/{s}", ours_side, s, old[s], tab)
    rr = {s: guarded(f"{s}/rerun", rerun_side, s, LIST[s], ALL52, RT, RK) for s in splits}
    seen = {x["cls"] for v in rr.values() if v for x in v["TS"].values()}
    if set(RT) - seen:
        print(f"  note: ruled type(s) not seen in this read: {sorted(set(RT) - seen)}")
    if set(RK) - {t for s in splits for t in LIST[s]}:
        print(f"  note: task ruling(s) for splits not read now: {sorted(set(RK) - {t for s in splits for t in LIST[s]})}")
    # phase 1 ends here: structure, and (real read) the old rows reproduced by the copied functions. A stop removes the locks.
    if not DRY and not STOPS:
        for s in splits:
            guarded(f"{s}/old", reproduce_old, s, old[s], ours[s])
    return RT, RK, VOID, old, ours, rr


def main():
    splits = [s.strip() for s in ENV("E109B_SPLITS", ",".join(SPLITS_ALL)).split(",") if s.strip()]
    if not splits or any(s not in SPLITS_ALL for s in splits) or len(splits) != len(set(splits)):
        print(f"STOPPED: E109B_SPLITS must name each of {','.join(SPLITS_ALL)} at most once: {splits}")
        sys.exit(1)
    if SYNTH:
        print(f"#### SYNTHETIC ROOT {SYNTH}: every old source and the outputs are fake test data ####")
    print(f"== EXP-109b readout ({'DRY: structure only, no VideoCoCo outcome evaluated, nothing written' if DRY else 'REAL READ'}); splits {splits}")
    outp = {s: f"{OUTDIR}/read109b_{s}.json" for s in splits}
    lockp = {s: f"{OUTDIR}/read109b_{s}.lock" for s in splits}
    made = []
    if not DRY:  # single-read guard, before any input is opened (task item 4)
        here = os.path.realpath(os.path.abspath(__file__))
        if here != os.path.realpath(CANON):
            print(f"refusing: a real read runs only from {CANON}, not {here}")
            sys.exit(2)
        ex = [p for s in splits for p in (outp[s], lockp[s]) if os.path.exists(p)]
        if ex:
            print(f"refusing: {ex} exist(s); each split is read once (spec 3)")
            sys.exit(2)
        if SYNTH:
            print("  [reader] synthetic root: git check skipped")
        else:
            ok, h = reader_committed()
            print(f"  [reader] git: tracked, committed, unmodified: {ok}; last commit {h or '-'}")
            if not ok:
                print("STOPPED: read109b.py must be committed and unmodified before the read (spec 3)")
                sys.exit(1)
    elif not SYNTH:
        ok, h = reader_committed()
        print(f"  [reader] git (information in a dry run): tracked, committed, unmodified: {ok}; last commit {h or '-'}")
    LIST, ALL52, list_sha = load_list()  # the frozen task list (not a rerun input): it names the run files each lock records
    if not DRY:
        for s in splits:  # O_EXCL: of two concurrent reads, only one gets past here
            try:
                fd = os.open(lockp[s], os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
            except FileExistsError:
                for p in made:
                    os.remove(p)
                print(f"refusing: {lockp[s]} was created by another read")
                sys.exit(2)
            made.append(lockp[s])
            os.write(fd, json.dumps(dict(pid=os.getpid(), utc=time.strftime("%FT%TZ", time.gmtime()), split=s, input_sha16=lock_inputs(s, LIST)), indent=1).encode())
            os.close(fd)
    try:
        RT, RK, VOID, old, ours, rr = phase1(splits, LIST, ALL52)
    except Exception as e:  # an unexpected crash before any rerun outcome is evaluated
        check("reader", f"structure phase runs without error ({type(e).__name__})", False)
    if STOPS:
        for p in made:
            os.remove(p)
        print(f"\nSTOPPED: {len(STOPS)} check(s) failed; nothing computed{'' if DRY else ' or written'}:")
        for x in STOPS:
            print("  -", x)
        sys.exit(1)
    if DRY:
        print("\nDRY: all structure checks passed; no VideoCoCo outcome evaluated or printed, nothing written.")
        sys.exit(0)
    # phase 2: rerun outcomes are evaluated from here on. Any stop or exception keeps the locks (Codex 02 item 3).
    PHASE[0] = 2
    keep = (f"lock files kept: {made}. A re-read needs an entry in docs/DECISIONS.md and manual removal of these lock files; "
            "each lock records the sha16 of every rerun input it was created with, to check a re-read against the same inputs.")
    RS = {s: guarded(f"{s}/rerun", reconcile, s, LIST[s], rr[s]) for s in splits}
    if STOPS:
        print(f"\nSTOPPED after rerun outcomes began to be evaluated: {len(STOPS)} check(s) failed, nothing written; " + keep)
        for x in STOPS:
            print("  -", x)
        sys.exit(1)
    try:
        read(splits, LIST, list_sha, (RT, RK), VOID, old, ours, rr, RS, outp)
    except Exception as e:
        print(f"\nSTOPPED during the read ({type(e).__name__}); " + keep)
        sys.exit(1)


def read(splits, LIST, list_sha, RULED, VOID, old, ours, rr, RS, outp):
    """The one real read (task item 6); each split's json is written before its lines are printed."""
    me = sha16(os.path.abspath(__file__))
    commit = "" if SYNTH else reader_committed()[1]
    for s in splits:
        L, R = LIST[s], rr[s]
        Lset = set(L)
        lines = []
        P = lines.append
        res = dict(split=s, synthetic=bool(SYNTH), utc=time.strftime("%FT%TZ", time.gmtime()), reader_sha16=me, reader_commit=commit,
                   task_list_sha16=list_sha, rulings=dict(types=RULED[0], tasks=RULED[1]), pins=PIN_SHA256, void=dict(path=ENV("E109B_VOID"), sha16=sha16(ENV("E109B_VOID"))),
                   rerun_inputs=dict(per_task=R["pt"], per_task_sha16=sha16(R["pt"]), score_dir=R["sd"], run_dir=R["rd"],
                                     score_files={os.path.basename(f): sha16(f) for k in KINDS[s] for f in sorted(glob.glob(f"{R['sd']}/{k}_[0-9]*.jsonl"))}))
        P(f"\n== {s}: VideoCoCo row, merged ({len(L)} rerun tasks replace their old rows; spec 3) next to the old row")
        if s == "subset100":
            o, ou = old[s], ours[s]
            NEW = {t: (R["P"][t] if t in Lset else o["b"][t]) for t in o["T"]}
            for tag, src in (("merged", NEW), ("old", o["b"])):
                r = row100(src, o["T"], o["SE"], ou["rec"], ou["ind"])
                res[tag] = r
                P(f"  {tag:6s} Pass {r['pass_n']}/{r['n']} = {r['pass_rate']:.2f}% | Indep. {r['indep_pass_n']}/{r['indep_n_tasks']} = {r['indep_rate']:.2f}% | "
                  f"Unmeas. {r['unmeas_n']}/{r['n']} = {r['unmeas']:.2f}% | Calls {r['calls_mean']:.3f}")
                P(f"         Ours minus VideoCoCo, task-paired: m0.1.4 (Ours {r['ours_m014_rate']:.2f}%) {fmt_d(r['diff_m014'])}; "
                  f"m-ind over {r['indep_n_tasks']} (Ours {r['ours_mind_rate']:.2f}%) {fmt_d(r['diff_mind'])}")
            res["ours_source"] = {"m014": SRC["ours_rec"], "mind": SRC["ours_ind"] + " A-locked-b8", "row": "Table 4 'Qwen3.5-397B + Ours' (read078_v1.py l.12-17)"}
            res["per_task_merged"] = {t: dict(source="rerun" if t in Lset else "old", delivered=NEW[t]["delivered"], m014_status=NEW[t]["m014_status"],
                                              mind_status=NEW[t]["mind_status"]) for t in o["T"]}
            status_of = lambda t: f"m014 {R['P'][t]['m014_status']} / m-ind {R['P'][t]['mind_status']}"
        else:
            o, ou = old[s], ours[s]["ours"]
            st = {t: (RS[s][t] if t in Lset else o["st"][t]) for t in o["L"]}
            ov = np.array([ou[t] for t in o["L"]], float)
            res["merged"], res["old"] = block(o["L"], st), dict(o["saved"])
            res["merged"]["ours_rate"] = res["old"]["ours_rate"] = float(100 * ov.mean())
            res["merged"]["diff_m014"] = paired(ov - np.array([st[t] == "pass" for t in o["L"]], float))
            res["old"]["diff_m014"] = paired(ov - np.array([o["st"][t] == "pass" for t in o["L"]], float))
            for tag in ("merged", "old"):
                r = res[tag]
                P(f"  {tag:6s} Pass {r['pass_n']}/{r['n']} = {r['rate']:.2f}% (95% {r['lo']:.2f} to {r['hi']:.2f}) | "
                  f"Unmeas. {r['unmeas_n']}/{r['n']} = {r['unmeas']:.2f}% | Calls {r['calls_mean']:.3f}")
                P(f"         Ours minus VideoCoCo, task-paired, m0.1.4 (Ours {r['ours_rate']:.2f}%): {fmt_d(r['diff_m014'])}")
            res["ours_source"] = SRC["ours_unseen"] + " per_task_pass A_locked" if s == "unseen300" else " + ".join(SRC["ours_hard"]) + " (bf16 R9)"
            res["per_task_merged"] = {t: dict(source="rerun" if t in Lset else "old", status=st[t]) for t in o["L"]}
            status_of = lambda t: RS[s][t]
        res["rerun"] = rerun_summary(s, L, R, status_of, VOID)
        show_rerun(res["rerun"], P)
        write_json(outp[s], res)
        print("\n".join(lines))
        print(f"  wrote {outp[s]}")


if __name__ == "__main__":
    main()
